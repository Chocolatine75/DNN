import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from nerfedit.data.dataset import Scene

EDITORS = ("ip2p", "qwen", "kontext")


def load_views(data, views):
    scene = Scene(data, downscale=1, test_every=0, device="cpu")
    return [Image.fromarray(scene.images[v].numpy()) for v in views]


def run_ip2p(images, prompts, seed, device):
    from nerfedit.edit.ip2p import InstructPix2Pix

    editor = InstructPix2Pix(device)
    out = {}
    for prompt in prompts:
        row = []
        for img in images:
            x = torch.from_numpy(np.asarray(img)).float().div(255).permute(2, 0, 1)[None].to(device)
            g = torch.Generator().manual_seed(seed)
            y = editor.edit(x, x, prompt, from_noise=True, generator=g)
            row.append(Image.fromarray((y[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)))
        out[prompt] = row
    return out


def run_qwen(images, prompts, seed, device, steps):
    from diffusers import QwenImageEditPlusPipeline

    pipe = QwenImageEditPlusPipeline.from_pretrained("Qwen/Qwen-Image-Edit-2511", torch_dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)
    out = {}
    for prompt in prompts:
        row = []
        for img in images:
            g = torch.Generator(device=device).manual_seed(seed)
            res = pipe(image=[img], prompt=prompt, negative_prompt=" ", true_cfg_scale=4.0, num_inference_steps=steps, generator=g).images[0]
            row.append(res.resize(img.size))
        out[prompt] = row
    del pipe
    return out


def run_kontext(images, prompts, seed, device, steps):
    from diffusers import FluxKontextPipeline

    pipe = FluxKontextPipeline.from_pretrained("black-forest-labs/FLUX.1-Kontext-dev", torch_dtype=torch.bfloat16).to(device)
    pipe.set_progress_bar_config(disable=True)
    out = {}
    for prompt in prompts:
        row = []
        for img in images:
            g = torch.Generator(device=device).manual_seed(seed)
            res = pipe(image=img, prompt=prompt, guidance_scale=2.5, num_inference_steps=steps, generator=g).images[0]
            row.append(res.resize(img.size))
        out[prompt] = row
    del pipe
    return out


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
    p.add_argument("--steps", type=int, default=28)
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
        t0 = time.time()
        try:
            if name == "ip2p":
                results[name] = run_ip2p(images, prompts, args.seed, args.device)
            elif name == "qwen":
                results[name] = run_qwen(images, prompts, args.seed, args.device, args.steps)
            elif name == "kontext":
                results[name] = run_kontext(images, prompts, args.seed, args.device, args.steps)
        except Exception as e:
            print(f"{name} failed: {e}", flush=True)
            continue
        timing[name] = (time.time() - t0) / (len(images) * len(prompts))
        print(f"{name}: {timing[name]:.1f} s/image including load", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        for prompt in prompts:
            for v, img in zip(views, results[name][prompt]):
                img.save(out / f"{name}_{prompts.index(prompt)}_{v:03d}.png")
    for k, prompt in enumerate(prompts):
        rows = [[label(i, f"original {v}") for v, i in zip(views, images)]]
        for name in results:
            rows.append([label(i, f"{name} {v}") for v, i in zip(views, results[name][prompt])])
        grid(rows).save(out / f"grid_{k}.jpg", quality=90)
    (out / "timing.json").write_text(json.dumps({"seconds_per_image": timing, "prompts": prompts, "views": views}, indent=2))


if __name__ == "__main__":
    main()
