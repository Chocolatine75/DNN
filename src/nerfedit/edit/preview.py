import argparse
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from nerfedit.data.dataset import Scene
from nerfedit.edit.ip2p import InstructPix2Pix
from nerfedit.utils import pick_device, to_uint8


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--views", default="0,30,60,90")
    p.add_argument("--seeds", default="0,1")
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--image-guidance", type=float, default=1.5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--downscale", type=float, default=2)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = pick_device(args.device)
    scene = Scene(args.data, downscale=args.downscale, test_every=0, device="cpu")
    editor = InstructPix2Pix(device)
    views = [int(v) for v in args.views.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = [[scene.images[v].numpy() for v in views]]
    t0 = time.time()
    for seed in seeds:
        row = []
        for v in views:
            img = (scene.images[v].float() / 255).permute(2, 0, 1)[None].to(device)
            g = torch.Generator().manual_seed(seed)
            out = editor.edit(img, img, args.prompt, args.guidance, args.image_guidance, args.steps, from_noise=True, generator=g)
            row.append(to_uint8(out[0].permute(1, 2, 0)))
            print(f"seed {seed} view {v} {time.time() - t0:.0f}s", flush=True)
        rows.append(row)
    grid = np.concatenate([np.concatenate(r, 1) for r in rows], 0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(args.out, grid)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
