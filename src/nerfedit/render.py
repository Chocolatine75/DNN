import argparse
import json
import math
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from nerfedit.data.dataset import Scene
from nerfedit.nerf.model import CameraOptimizer, NerfConfig, NerfModel
from nerfedit.utils import colorize_depth, pick_device, to_uint8


def load_checkpoint(ckpt_path, data=None, downscale=None, device=None):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ck["args"]
    device = pick_device(device)
    scene = Scene(data or args["data"], downscale=downscale or args["downscale"], test_every=args["test_every"], device=device)
    cfg = NerfConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in ck["cfg"].items()})
    model = NerfModel(len(scene.train_ids), cfg).to(device)
    if any(k.startswith("field.edit_") for k in ck["model"]):
        w = ck["model"]["field.edit_net.0.weight"]
        model.field.enable_edit(view_dependent=w.shape[1] > 32)
    model.load_state_dict(ck["model"])
    model.eval()
    cam_opt = None
    if ck.get("cam_opt") is not None:
        cam_opt = CameraOptimizer(len(scene.train_ids)).to(device)
        cam_opt.load_state_dict(ck["cam_opt"])
    return scene, model, cam_opt


def look_at(position, target, up=(0.0, 0.0, 1.0)):
    position = np.asarray(position, dtype=np.float64)
    z = np.asarray(target, dtype=np.float64) - position
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.concatenate([np.stack([x, y, z], 1), position[:, None]], 1)


def orbit_axis(scene):
    right = scene.c2w[:, :3, 0].cpu().numpy()
    _, vecs = np.linalg.eigh(right.T @ right)
    n = vecs[:, 0]
    cam_up = -scene.c2w[:, :3, 1].cpu().numpy().mean(0)
    if n @ cam_up < 0:
        n = -n
    return n


def orbit_poses(scene, n_frames, radius_scale=1.0, height_offset=0.0):
    centers = scene.c2w[:, :3, 3].cpu().numpy()
    n = orbit_axis(scene)
    heights = centers @ n
    radial = centers - heights[:, None] * n
    radius = np.linalg.norm(radial, axis=1).mean() * radius_scale
    height = heights.mean() + height_offset
    e1 = radial[0] / np.linalg.norm(radial[0])
    e2 = np.cross(n, e1)
    poses = []
    for i in range(n_frames):
        a = 2 * math.pi * i / n_frames
        pos = radius * (math.cos(a) * e1 + math.sin(a) * e2) + height * n
        poses.append(look_at(pos, [0.0, 0.0, 0.0], up=n))
    return np.stack(poses)


@torch.no_grad()
def render_pose(scene, model, c2w, chunk=16384):
    c2w = torch.as_tensor(c2w, dtype=torch.float32, device=scene.device)
    o, d, zscale = scene.image_rays(0, c2w=c2w)
    out = model.render_rays(o, d, None, chunk=chunk)
    h, w = scene.height, scene.width
    return {
        "rgb": out["rgb"].reshape(h, w, 3),
        "depth": (out["depth"] * zscale).reshape(h, w),
        "acc": out["acc"].reshape(h, w),
    }


def write_video(frames, path, fps):
    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=1) as w:
        for f in frames:
            w.append_data(f)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--downscale", type=float, default=2)
    p.add_argument("--radius-scale", type=float, default=1.0)
    p.add_argument("--height-offset", type=float, default=0.0)
    p.add_argument("--depth", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--path", default="orbit", choices=["orbit", "capture"])
    p.add_argument("--capture-stride", type=int, default=1)
    p.add_argument("--side-by-side", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    scene, model, cam_opt = load_checkpoint(args.ckpt, downscale=args.downscale, device=args.device)
    if args.path == "capture":
        c2w = scene.c2w
        if cam_opt is not None:
            c2w = cam_opt(c2w, scene.embed_index)
        poses = c2w.detach().cpu().numpy()[:: args.capture_stride]
    else:
        poses = orbit_poses(scene, args.frames, args.radius_scale, args.height_offset)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = out.with_suffix("")
    frames_dir.mkdir(exist_ok=True)
    frames = []
    t0 = time.time()
    for i, c2w in enumerate(poses):
        cached = frames_dir / f"{i:04d}.png"
        if cached.exists():
            frames.append(imageio.imread(cached))
            continue
        r = render_pose(scene, model, c2w, chunk=args.chunk)
        img = to_uint8(r["rgb"])
        if args.side_by_side and args.path == "capture":
            img = np.concatenate([scene.images[i * args.capture_stride].cpu().numpy(), img], 1)
        elif args.depth:
            img = np.concatenate([img, to_uint8(colorize_depth(r["depth"]))], 1)
        imageio.imwrite(cached, img)
        frames.append(img)
        if scene.device.type == "mps":
            torch.mps.empty_cache()
        print(f"frame {i + 1}/{len(poses)} {time.time() - t0:.0f}s", flush=True)
    write_video(frames, out, args.fps)
    (frames_dir / "poses.json").write_text(json.dumps(poses.tolist()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
