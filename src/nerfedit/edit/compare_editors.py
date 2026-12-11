import argparse
import gc
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from nerfedit.data.dataset import Scene
from nerfedit.edit.editors import make_editor


def load_views(data, views):
    scene = Scene(data, downscale=1, test_every=0, device="cpu")
    return [Image.fromarray(scene.images[v].numpy()) for v in views]


def label(img, text):
    img = img.copy()
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 22], fill=(0, 0, 0))
    d.text((6, 4), text, fill=(255, 255, 255))
    return img


def grid(rows):
    w, h = rows[0][0].size
    canvas = Image.new("RGB", (w * len(rows[0]), h * len(rows)))
    for r, row in enumerate(rows):
        for c, img in enumerate(row):
            canvas.paste(img, (c * w, r * h))
    return canvas


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--views", default="0,30,60,90")
    p.add_argument("--prompts", default="make it look like a Van Gogh painting|make the tube look like it is made of polished gold")
    p.add_argument("--editors", default="ip2p,qwen,kontext")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    views = [int(v) for v in args.views.split(",")]
    prompts = args.prompts.split("|")
    images = load_views(args.data, views)
    results, timing = {}, {}
    for name in args.editors.split(","):
        try:
            t0 = time.time()
            editor = make_editor(name, args.device)
            torch.cuda.synchronize()
            load = time.time() - t0
            t1 = time.time()
            results[name] = {pr: [editor.edit(img, pr, seed=args.seed) for img in images] for pr in prompts}
            torch.cuda.synchronize()
            timing[name] = {"load_s": load, "s_per_image": (time.time() - t1) / (len(images) * len(prompts))}
            print(f"{name}: load {load:.0f}s, {timing[name]['s_per_image']:.1f} s/image", flush=True)
        except Exception as e:
            print(f"{name} failed: {e}", flush=True)
            continue
        finally:
            editor = None
            gc.collect()
            torch.cuda.empty_cache()
        for k, prompt in enumerate(prompts):
            for v, img in zip(views, results[name][prompt]):
                img.save(out / f"{name}_{k}_{v:03d}.png")
    for k, prompt in enumerate(prompts):
        rows = [[label(i, f"original {v}") for v, i in zip(views, images)]]
        for name in results:
            rows.append([label(i, f"{name} {v}") for v, i in zip(views, results[name][prompt])])
        grid(rows).save(out / f"grid_{k}.jpg", quality=90)
    (out / "timing.json").write_text(json.dumps({"timing": timing, "prompts": prompts, "views": views}, indent=2))


if __name__ == "__main__":
    main()
