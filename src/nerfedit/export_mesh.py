import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from nerfedit.data.dataset import rotation_between
from nerfedit.render import load_checkpoint, orbit_axis


@torch.no_grad()
def collect_points(scene, model, cam_opt, min_acc=0.95, chunk=16384, stride=1):
    pts, cols, dirs = [], [], []
    for img_id in range(0, len(scene), stride):
        c2w = scene.c2w[img_id:img_id + 1]
        embed = scene.embed_index[img_id:img_id + 1]
        if cam_opt is not None:
            c2w = cam_opt(c2w, embed)
        o, d, _ = scene.image_rays(img_id, c2w=c2w[0])
        out = model.render_rays(o, d, None, chunk=chunk)
        keep = out["acc"] > min_acc
        pts.append((o + d * out["depth"][:, None])[keep].cpu())
        cols.append(out["rgb"][keep].clamp(0, 1).cpu())
        dirs.append(d[keep].cpu())
    return torch.cat(pts).numpy(), torch.cat(cols).numpy(), torch.cat(dirs).numpy()


def ransac_plane(points, axis, threshold, iters=3000, max_angle_deg=30.0, seed=0):
    rng = np.random.default_rng(seed)
    best = (-1, None, None)
    cos_max = np.cos(np.radians(max_angle_deg))
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        if n @ axis < 0:
            n = -n
        if n @ axis < cos_max:
            continue
        count = int((np.abs((points - a) @ n) < threshold).sum())
        if count > best[0]:
            best = (count, n, float(a @ n))
    return best[1], best[2]


def isolate_object(points, colors, dirs, axis, crop_radius, plane_margin, cluster_eps):
    import open3d as o3d

    inside = np.linalg.norm(points, axis=1) < crop_radius
    points, colors, dirs = points[inside], colors[inside], dirs[inside]
    n, offset = ransac_plane(points, axis, threshold=plane_margin)
    info = {"points_in_crop": int(len(points))}
    if n is not None:
        above = points @ n > offset + plane_margin
        points, colors, dirs = points[above], colors[above], dirs[above]
        info["table_normal"] = n.tolist()
        info["table_offset"] = offset
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    labels = np.asarray(pcd.cluster_dbscan(eps=cluster_eps, min_points=20))
    if labels.max() >= 0:
        dist_axis = np.linalg.norm(points - np.outer(points @ axis, axis), axis=1)
        scores = []
        for lab in range(labels.max() + 1):
            m = labels == lab
            scores.append((m.sum() / (1e-3 + np.median(dist_axis[m])), lab))
        lab = max(scores)[1]
        m = labels == lab
        points, colors, dirs = points[m], colors[m], dirs[m]
    info["object_points"] = int(len(points))
    return points, colors, dirs, (n, offset), info


def poisson_mesh(points, colors, dirs, depth, density_quantile, voxel):
    import open3d as o3d

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.colors = o3d.utility.Vector3dVector(colors)
    pcd.normals = o3d.utility.Vector3dVector(dirs)
    if voxel > 0:
        pcd = pcd.voxel_down_sample(voxel)
    view = np.asarray(pcd.normals).copy()
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4 if voxel > 0 else 0.02, max_nn=30))
    normals = np.asarray(pcd.normals)
    flip = (normals * view).sum(1) > 0
    normals[flip] *= -1
    pcd.normals = o3d.utility.Vector3dVector(normals)
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    densities = np.asarray(densities)
    mesh.remove_vertices_by_mask(densities < np.quantile(densities, density_quantile))
    bbox = pcd.get_axis_aligned_bounding_box()
    bbox = bbox.scale(1.05, bbox.get_center())
    mesh = mesh.crop(bbox)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh, pcd


def to_blender_frame(geoms, axis, plane):
    rot = rotation_between(axis, np.array([0.0, 0.0, 1.0]))
    for g in geoms:
        g.rotate(rot, center=np.zeros(3))
    pts = np.asarray(geoms[0].vertices)
    shift = -np.array([pts[:, 0].mean(), pts[:, 1].mean(), pts[:, 2].min()])
    for g in geoms:
        g.translate(shift)
    return rot, shift


def main(argv=None):
    import open3d as o3d

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--downscale", type=float, default=4)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--min-acc", type=float, default=0.95)
    p.add_argument("--crop-radius", type=float, default=0.6)
    p.add_argument("--plane-margin", type=float, default=0.01)
    p.add_argument("--cluster-eps", type=float, default=0.02)
    p.add_argument("--voxel", type=float, default=0.003)
    p.add_argument("--poisson-depth", type=int, default=9)
    p.add_argument("--density-quantile", type=float, default=0.05)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    scene, model, cam_opt = load_checkpoint(args.ckpt, downscale=args.downscale, device=args.device)
    axis = orbit_axis(scene)
    points, colors, dirs = collect_points(scene, model, cam_opt, args.min_acc, stride=args.stride)
    print(f"rendered {len(points)} surface points in {time.time() - t0:.0f}s", flush=True)
    obj_pts, obj_cols, obj_dirs, plane, info = isolate_object(points, colors, dirs, axis, args.crop_radius, args.plane_margin, args.cluster_eps)
    print(f"object: {info}", flush=True)
    mesh, pcd = poisson_mesh(obj_pts, obj_cols, obj_dirs, args.poisson_depth, args.density_quantile, args.voxel)
    to_blender_frame([mesh, pcd], axis, plane)
    o3d.io.write_point_cloud(str(out / "object_points.ply"), pcd)
    o3d.io.write_triangle_mesh(str(out / "object_mesh.ply"), mesh, write_vertex_colors=True)
    o3d.io.write_triangle_mesh(str(out / "object_mesh.glb"), mesh)
    info.update(vertices=len(mesh.vertices), triangles=len(mesh.triangles), seconds=time.time() - t0, args=vars(args))
    (out / "export.json").write_text(json.dumps(info, indent=2))
    print(f"mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles -> {out}", flush=True)


if __name__ == "__main__":
    main()
