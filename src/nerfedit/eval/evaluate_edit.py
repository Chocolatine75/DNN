import argparse
import json
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F

from nerfedit.eval.metrics import Clip, clip_scores, depth_change, reprojection_error
from nerfedit.render import load_checkpoint
from nerfedit.train import Trainer
from nerfedit.utils import pick_device


@torch.no_grad()
def render_views(ckpt, views, downscale, device):
    scene, model, cam_opt = load_checkpoint(ckpt, downscale=downscale, device=device)
    trainer = Trainer(scene, model, cam_opt, device)
    out = {"rgb": [], "depth": [], "acc": [], "c2w": []}
    for i in views:
        r = trainer.render_view(i)
        out["rgb"].append(r["rgb"].clamp(0, 1))
        out["depth"].append(r["depth"])
        out["acc"].append(r["acc"])
        c2w = scene.c2w[i:i + 1]
        if cam_opt is not None:
            c2w = cam_opt(c2w, scene.embed_index[i:i + 1])
        out["c2w"].append(c2w[0])
    out["k"] = scene.intrinsics[0]
    out["names"] = [scene.names[i] for i in views]
    out["size"] = (scene.height, scene.width)
    return out


def load_image_dir(directory, names, size, device):
    imgs = []
    for n in names:
        path = Path(directory) / n.replace(".jpg", ".png")
        if not path.exists():
            return None
        x = torch.from_numpy(imageio.imread(path)[..., :3]).float().div(255).permute(2, 0, 1)[None]
        imgs.append(F.interpolate(x, size=size, mode="bilinear", align_corners=False)[0].permute(1, 2, 0).to(device))
    return imgs


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--orig", required=True)
    p.add_argument("--method", action="append", default=[], help="name=path/to/ckpt.pt")
    p.add_argument("--images", action="append", default=[], help="name=dir of 2D edited training images")
    p.add_argument("--timing", action="append", default=[], help="name=seconds")
    p.add_argument("--source-caption", required=True)
    p.add_argument("--target-caption", required=True)
    p.add_argument("--views", default="train")
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--downscale", type=float, default=4)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = pick_device(args.device)
    t0 = time.time()
    probe, _, _ = load_checkpoint(args.orig, downscale=args.downscale, device="cpu")
    ids = probe.train_ids if args.views == "train" else np.arange(len(probe))
    views = [int(i) for i in ids[:: args.stride]]
    pairs = list(zip(range(len(views) - 1), range(1, len(views))))

    base = render_views(args.orig, views, args.downscale, device)
    k = base["k"]
    clip = Clip(device)
    results = {}
    floor = reprojection_error(base["rgb"], base["depth"], base["acc"], base["c2w"], k, pairs)
    results["original"] = {**floor, **clip_scores(clip, base["rgb"], base["rgb"], args.source_caption, args.target_caption), "depth_relative_change": 0.0}
    print(f"original done {time.time() - t0:.0f}s", flush=True)

    for spec in args.images:
        name, directory = spec.split("=", 1)
        imgs = load_image_dir(directory, base["names"], base["size"], device)
        if imgs is None:
            print(f"{name}: missing images, skipped", flush=True)
            continue
        r = reprojection_error(imgs, base["depth"], base["acc"], base["c2w"], k, pairs)
        r.update(clip_scores(clip, base["rgb"], imgs, args.source_caption, args.target_caption))
        r["kind"] = "2d"
        results[name] = r
        print(f"{name} done {time.time() - t0:.0f}s", flush=True)

    for spec in args.method:
        name, ckpt = spec.split("=", 1)
        ed = render_views(ckpt, views, args.downscale, device)
        r = reprojection_error(ed["rgb"], ed["depth"], ed["acc"], ed["c2w"], k, pairs)
        r.update(clip_scores(clip, base["rgb"], ed["rgb"], args.source_caption, args.target_caption))
        r.update(depth_change(base["depth"], ed["depth"], base["acc"]))
        r["kind"] = "3d"
        results[name] = r
        strip = torch.cat([torch.cat([base["rgb"][j], ed["rgb"][j]], 0) for j in range(0, len(views), max(1, len(views) // 6))], 1)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(Path(args.out).with_name(f"{Path(args.out).stem}_{name}.jpg"), (strip.cpu().numpy() * 255).astype(np.uint8))
        print(f"{name} done {time.time() - t0:.0f}s", flush=True)

    for spec in args.timing:
        name, seconds = spec.split("=", 1)
        if name in results:
            results[name]["time_s"] = float(seconds)

    meta = {"views": views, "downscale": args.downscale, "source_caption": args.source_caption, "target_caption": args.target_caption}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    cols = ["clip_direction", "clip_target_similarity", "clip_direction_consistency", "reprojection_l1", "depth_relative_change", "time_s"]
    lines = ["| method | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.4f}" if isinstance(r.get(c), float) else "—" for c in cols) + " |")
    table = "\n".join(lines)
    Path(args.out).with_suffix(".md").write_text(table + "\n")
    print(table, flush=True)


if __name__ == "__main__":
    main()
