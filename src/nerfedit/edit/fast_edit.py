import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from nerfedit.edit.editors import make_editor, to_tensor
from nerfedit.edit.in2n import lpips_loss_fn
from nerfedit.render import load_checkpoint
from nerfedit.train import Trainer, save_checkpoint
from nerfedit.utils import pick_device, seed_everything, sync, to_uint8


def select_keyframes(scene, k):
    ids = [int(i) for i in scene.train_ids]
    centers = scene.c2w[ids, :3, 3].cpu().numpy()
    dirs = scene.c2w[ids, :3, 2].cpu().numpy()
    feats = np.concatenate([centers, dirs * np.linalg.norm(centers, axis=1).mean()], 1)
    chosen = [0]
    dist = np.linalg.norm(feats - feats[0], axis=1)
    while len(chosen) < min(k, len(ids)):
        nxt = int(dist.argmax())
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(feats - feats[nxt], axis=1))
    return sorted(ids[i] for i in chosen)


def freeze_except_edit(model, cam_opt):
    for name, prm in model.named_parameters():
        prm.requires_grad_(name.startswith("field.edit_"))
    if cam_opt is not None:
        for prm in cam_opt.parameters():
            prm.requires_grad_(False)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--editor", default="qwen-lightning-8")
    p.add_argument("--keyframes", type=int, default=12)
    p.add_argument("--view-dependent", action="store_true")
    p.add_argument("--delta-l1", type=float, default=0.01)
    p.add_argument("--delta-points", type=int, default=65536)
    p.add_argument("--reference", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--rays", type=int, default=16384)
    p.add_argument("--patch", type=int, default=32)
    p.add_argument("--lpips", type=float, default=1.0)
    p.add_argument("--downscale", type=float, default=1)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    seed_everything(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    (out / "keyframes").mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    timings = {}
    t0 = time.time()

    scene, model, cam_opt = load_checkpoint(args.ckpt, downscale=args.downscale, device=device)
    base = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.field.enable_edit(view_dependent=args.view_dependent)
    freeze_except_edit(model, cam_opt)
    keyframes = select_keyframes(scene, args.keyframes)
    timings["load_nerf"] = time.time() - t0

    t1 = time.time()
    editor = make_editor(args.editor, device)
    sync(device)
    timings["load_editor"] = time.time() - t1

    t2 = time.time()
    targets = scene.images.float() / 255
    reference = None
    for n, i in enumerate(keyframes):
        ref = reference if (args.reference and editor.supports_reference) else None
        edited = editor.edit(targets[i].cpu(), args.prompt, reference=ref, seed=args.seed)
        if reference is None:
            reference = edited
        targets[i] = to_tensor(edited).to(device)
        edited.save(out / "keyframes" / f"{n:02d}_{scene.names[i].replace('.jpg', '.png')}")
        print(f"keyframe {n + 1}/{len(keyframes)} (view {i}) {time.time() - t2:.0f}s", flush=True)
    sync(device)
    timings["edit_keyframes"] = time.time() - t2
    timings["seconds_per_keyframe"] = timings["edit_keyframes"] / len(keyframes)

    scene.train_ids_t = torch.tensor(keyframes, device=device)
    trainer = Trainer(scene, model, cam_opt, device)
    lpips_fn = None
    if args.lpips > 0:
        import lpips

        net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        for prm in net.parameters():
            prm.requires_grad_(False)
        lpips_fn = lpips_loss_fn(net, args.lpips)
    patch = args.patch if args.lpips > 0 else None

    def losses_fn(out, gt, patch_size):
        extra = lpips_fn(out, gt, patch_size) if lpips_fn is not None else {}
        if args.delta_l1 > 0:
            pts = (torch.rand(args.delta_points, 3, device=device) * 2 - 1) * 1.5
            extra["delta_l1"] = args.delta_l1 * model.field.edit_delta(pts).abs().mean()
        return extra

    t3 = time.time()
    log = open(out / "fit_log.jsonl", "a")
    for step in range(1, args.steps + 1):
        losses = trainer.step(args.rays, targets=lambda ids, ys, xs: targets[ids, ys, xs], rgb_loss="l1", extra_loss=losses_fn, patch=patch)
        if step % args.log_every == 0 or step == 1:
            sync(device)
            losses.update(step=step, time=time.time() - t3)
            log.write(json.dumps(losses) + "\n")
            log.flush()
            print(f"fit {step}/{args.steps} l1 {losses['rgb']:.4f} lpips {losses.get('lpips', 0):.4f} {losses['time']:.0f}s", flush=True)
    sync(device)
    timings["fit"] = time.time() - t3

    scene.train_ids_t = torch.tensor(scene.train_ids, device=device)
    save_checkpoint(out / "ckpt.pt", trainer, argparse.Namespace(**base["args"]), model.cfg)
    checks = [int(i) for i in scene.train_ids if int(i) not in keyframes][:: max(1, len(scene.train_ids) // 6)][:4]
    import imageio.v2 as imageio

    (out / "checks").mkdir(exist_ok=True)
    for i in checks:
        r = trainer.render_view(i)["rgb"]
        imageio.imwrite(out / "checks" / scene.names[i].replace(".jpg", ".png"), to_uint8(torch.cat([scene.images[i].float() / 255, r.clamp(0, 1)], 1)))
    timings["total"] = time.time() - t0
    timings["keyframe_ids"] = keyframes
    (out / "timings.json").write_text(json.dumps(timings, indent=2))
    print(json.dumps(timings), flush=True)


if __name__ == "__main__":
    main()
