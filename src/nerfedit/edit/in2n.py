import argparse
import json
import random
import time
from pathlib import Path

import imageio.v2 as imageio
import torch

from nerfedit.edit.ip2p import InstructPix2Pix
from nerfedit.render import load_checkpoint
from nerfedit.train import Trainer, save_checkpoint
from nerfedit.utils import pick_device, seed_everything, sync, to_uint8


def lpips_loss_fn(net, weight):
    def fn(out, gt, patch):
        if patch is None or weight == 0:
            return {}
        a = out["rgb"].view(-1, patch, patch, 3).permute(0, 3, 1, 2) * 2 - 1
        b = gt.view(-1, patch, patch, 3).permute(0, 3, 1, 2) * 2 - 1
        return {"lpips": weight * net(a.clamp(-1, 1), b.clamp(-1, 1)).mean()}

    return fn


def edit_order(train_ids, mode, seed):
    ids = list(int(i) for i in train_ids)
    rng = random.Random(seed)
    while True:
        if mode == "random":
            rng.shuffle(ids)
        yield from ids


def save_dataset(scene, targets, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in scene.train_ids:
        imageio.imwrite(out_dir / scene.names[i].replace(".jpg", ".png"), to_uint8(targets[i]))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--mode", default="in2n", choices=["in2n", "perframe"])
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--rays", type=int, default=16384)
    p.add_argument("--patch", type=int, default=32)
    p.add_argument("--lpips", type=float, default=1.0)
    p.add_argument("--edit-every", type=int, default=10)
    p.add_argument("--order", default="sequential", choices=["sequential", "random"])
    p.add_argument("--t-min", type=float, default=0.02)
    p.add_argument("--t-max", type=float, default=0.98)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--image-guidance", type=float, default=1.5)
    p.add_argument("--diffusion-steps", type=int, default=20)
    p.add_argument("--freeze-appearance", action="store_true")
    p.add_argument("--downscale", type=float, default=2)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--snapshot-every", type=int, default=2500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    seed_everything(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "edit_args.json").write_text(json.dumps(vars(args), indent=2))

    scene, model, cam_opt = load_checkpoint(args.ckpt, downscale=args.downscale, device=device)
    base = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if args.freeze_appearance:
        model.field.appearance.weight.requires_grad_(False)
    trainer = Trainer(scene, model, cam_opt, device)
    editor = InstructPix2Pix(device)
    gen = torch.Generator().manual_seed(args.seed)

    originals = scene.images.float() / 255
    targets = originals.clone()

    def to_chw(img):
        return img.permute(2, 0, 1)[None]

    def edit_view(i, from_noise):
        if from_noise:
            render = to_chw(originals[i])
        else:
            render = to_chw(trainer.render_view(i)["rgb"].clamp(0, 1))
        edited = editor.edit(render, to_chw(originals[i]), args.prompt, args.guidance, args.image_guidance, args.diffusion_steps, (args.t_min, args.t_max), from_noise=from_noise, generator=gen)
        targets[i] = edited[0].permute(1, 2, 0).to(targets.dtype)

    t0 = time.time()
    if args.mode == "perframe":
        for k, i in enumerate(scene.train_ids):
            edit_view(int(i), from_noise=True)
            if k % 10 == 0:
                print(f"per-frame edit {k + 1}/{len(scene.train_ids)} {time.time() - t0:.0f}s", flush=True)
        save_dataset(scene, targets, out / "dataset_step0")

    lpips_fn = None
    if args.lpips > 0:
        import lpips

        net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        for prm in net.parameters():
            prm.requires_grad_(False)
        lpips_fn = lpips_loss_fn(net, args.lpips)

    order = edit_order(scene.train_ids, args.order, args.seed)
    log = open(out / "edit_log.jsonl", "a")
    patch = args.patch if args.lpips > 0 else None
    n_edits = 0
    for step in range(1, args.steps + 1):
        if args.mode == "in2n" and step % args.edit_every == 0:
            edit_view(next(order), from_noise=False)
            n_edits += 1
        losses = trainer.step(args.rays, targets=lambda ids, ys, xs: targets[ids, ys, xs], rgb_loss="l1", extra_loss=lpips_fn, patch=patch)
        if step % args.log_every == 0 or step == 1:
            sync(device)
            losses.update(step=step, edits=n_edits, time=time.time() - t0)
            log.write(json.dumps(losses) + "\n")
            log.flush()
            print(f"step {step} edits {n_edits} l1 {losses['rgb']:.4f} lpips {losses.get('lpips', 0):.4f} t {losses['time']:.0f}s", flush=True)
        if step % args.snapshot_every == 0 or step == args.steps:
            snap = out / "snapshots"
            snap.mkdir(exist_ok=True)
            for i in list(scene.train_ids)[:: max(1, len(scene.train_ids) // 4)][:4]:
                r = trainer.render_view(int(i))["rgb"]
                imageio.imwrite(snap / f"step{step:06d}_{scene.names[i].replace('.jpg', '.png')}", to_uint8(torch.cat([originals[i], targets[i], r.clamp(0, 1)], 1)))
            save_checkpoint(out / "ckpt.pt", trainer, argparse.Namespace(**base["args"]), model.cfg)
    save_dataset(scene, targets, out / "dataset_final")
    (out / "edit_summary.json").write_text(json.dumps({"seconds": time.time() - t0, "edits": n_edits, "steps": args.steps}, indent=2))
    print(f"done in {time.time() - t0:.0f}s, {n_edits} edits", flush=True)


if __name__ == "__main__":
    main()
