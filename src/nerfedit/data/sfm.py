import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pycolmap


def cam_from_world(image):
    pose = image.cam_from_world
    return pose() if callable(pose) else pose


def run_sfm(scene_dir, matcher="sequential", overlap=20, camera_model="OPENCV"):
    scene_dir = Path(scene_dir)
    images_dir = scene_dir / "images"
    work = scene_dir / "colmap"
    if work.exists():
        shutil.rmtree(work)
    sparse = work / "sparse"
    sparse.mkdir(parents=True)
    database = work / "database.db"

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = camera_model
    pycolmap.extract_features(database, images_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader)

    if matcher == "sequential":
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = overlap
        pairing.quadratic_overlap = True
        pycolmap.match_sequential(database, pairing_options=pairing)
    else:
        pycolmap.match_exhaustive(database)

    recs = pycolmap.incremental_mapping(database, images_dir, sparse)
    if not recs:
        raise RuntimeError("COLMAP registered no images")
    best_id = max(recs, key=lambda k: recs[k].num_reg_images())
    rec = recs[best_id]
    best_dir = sparse / str(best_id)

    undist = work / "undistorted"
    pycolmap.undistort_images(undist, best_dir, images_dir)
    rec_u = pycolmap.Reconstruction(undist / "sparse")

    num_images = len(list(images_dir.glob("*.jpg"))) + len(list(images_dir.glob("*.png")))
    stats = {
        "num_input_images": num_images,
        "num_registered": rec.num_reg_images(),
        "num_models": len(recs),
        "num_points3D": rec.num_points3D(),
        "mean_reprojection_error_px": rec.compute_mean_reprojection_error(),
        "mean_track_length": rec.compute_mean_track_length(),
    }
    write_transforms(rec_u, Path("colmap/undistorted/images"), scene_dir / "transforms.json")
    rec_u.export_PLY(str(scene_dir / "points3D.ply"))
    (scene_dir / "sfm.json").write_text(json.dumps(stats, indent=2))
    return stats


def write_transforms(rec, images_dir, out_path):
    gl_from_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    frames = []
    for image_id in sorted(rec.reg_image_ids(), key=lambda i: rec.image(i).name):
        image = rec.image(image_id)
        cam = image.camera if image.camera is not None else rec.camera(image.camera_id)
        w2c = np.eye(4)
        w2c[:3, :4] = cam_from_world(image).matrix()
        c2w = np.linalg.inv(w2c) @ gl_from_cv
        fx, fy, cx, cy = cam.params[:4] if cam.model_name == "PINHOLE" else (cam.params[0], cam.params[0], cam.params[1], cam.params[2])
        frames.append({
            "file_path": str(Path(images_dir) / image.name),
            "transform_matrix": c2w.tolist(),
            "fl_x": float(fx), "fl_y": float(fy), "cx": float(cx), "cy": float(cy),
            "w": int(cam.width), "h": int(cam.height),
        })
    points = np.array([p.xyz for p in rec.points3D.values()]) if rec.num_points3D() else np.zeros((0, 3))
    Path(out_path).write_text(json.dumps({
        "camera_convention": "opengl",
        "num_points3D": int(len(points)),
        "frames": frames,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene_dir")
    parser.add_argument("--matcher", default="sequential", choices=["sequential", "exhaustive"])
    parser.add_argument("--overlap", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(run_sfm(args.scene_dir, args.matcher, args.overlap), indent=2))


if __name__ == "__main__":
    main()
