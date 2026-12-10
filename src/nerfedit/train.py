import argparse
import dataclasses
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from nerfedit.data.dataset import Scene
from nerfedit.nerf.model import CameraOptimizer, NerfConfig, NerfModel
from nerfedit.utils import colorize_depth, pick_device, psnr, seed_everything, sync, to_uint8

PRESETS = {
    "full": {},
    "small": {"levels": 12, "log2_table": 17, "max_res": 1024, "proposal_samples": (128, 64), "nerf_samples": 32},
}


def exp_decay(lr0, lr1, steps):
    return lambda step: (lr1 / lr0) ** min(step / steps, 1.0)


class Trainer:
    def __init__(self, scene, model, cam_opt, device, lr=1e-2, lr_final=1e-4, decay_steps=200000):
        self.scene = scene
        self.model = model
        self.cam_opt = cam_opt
        self.device = device
        self.opt = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-15)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, exp_decay(lr, lr_final, decay_steps))
        self.cam_optim = None
        if cam_opt is not None:
            self.cam_optim = torch.optim.Adam(cam_opt.parameters(), lr=1e-3, eps=1e-15)
            self.cam_sched = torch.optim.lr_scheduler.LambdaLR(self.cam_optim, exp_decay(1e-3, 1e-4, 5000))

    def train_rays(self, img_ids, ys, xs):
        embed = self.scene.embed_index[img_ids]
        c2w = self.scene.c2w[img_ids]
        if self.cam_opt is not None:
            c2w = self.cam_opt(c2w, embed)
        o, d, _ = self.scene.rays(img_ids, ys, xs, c2w)
        return o, d, embed

    def step(self, n_rays, targets=None, rgb_loss="mse", extra_loss=None, patch=None):
        self.model.train()
        if patch is None:
            img_ids, ys, xs = self.scene.sample_rays(n_rays)
        else:
            img_ids, ys, xs = self.scene.sample_patches(n_rays // (patch * patch), patch)
        o, d, embed = self.train_rays(img_ids, ys, xs)
        out = self.model(o, d, embed)
        gt = self.scene.colors(img_ids, ys, xs) if targets is None else targets(img_ids, ys, xs)
        losses = {}
        if rgb_loss == "mse":
            losses["rgb"] = torch.mean((out["rgb"] - gt) ** 2)
        else:
            losses["rgb"] = torch.mean((out["rgb"] - gt).abs())
        losses.update(self.model.aux_losses(out))
        if extra_loss is not None:
            losses.update(extra_loss(out, gt, patch))
        total = sum(losses.values())
        self.opt.zero_grad(set_to_none=True)
        if self.cam_optim is not None:
            self.cam_optim.zero_grad(set_to_none=True)
        total.backward()
        self.opt.step()
        self.sched.step()
        if self.cam_optim is not None:
            self.cam_optim.step()
            self.cam_sched.step()
        self.model.step += 1
        with torch.no_grad():
            losses["psnr"] = torch.tensor(psnr(out["rgb"], gt))
        return {k: float(v.detach()) for k, v in losses.items()}

    @torch.no_grad()
    def render_view(self, img_id, chunk=8192, use_cam_opt=True):
        self.model.eval()
        scene = self.scene
        c2w = scene.c2w[img_id:img_id + 1]
        embed = scene.embed_index[img_id:img_id + 1]
        if self.cam_opt is not None and use_cam_opt:
            c2w = self.cam_opt(c2w, embed)
        o, d, zscale = scene.image_rays(img_id, c2w=c2w[0])
        e = embed.expand(o.shape[0])
        e = e if embed.item() >= 0 else None
        out = self.model.render_rays(o, d, e, chunk=chunk)
        h, w = scene.height, scene.width
        return {
            "rgb": out["rgb"].reshape(h, w, 3),
            "depth": (out["depth"] * zscale).reshape(h, w),
            "acc": out["acc"].reshape(h, w),
        }


def lpips_model(device):
    import lpips

    return lpips.LPIPS(net="alex", verbose=False).to(device).eval()


@torch.no_grad()
def evaluate(trainer, out_dir, step, lpips_net=None, max_views=None):
    from skimage.metrics import structural_similarity

    scene = trainer.scene
    ids = list(scene.test_ids)[:max_views] if max_views else list(scene.test_ids)
    rows = []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in ids:
        r = trainer.render_view(int(i))
        gt = scene.images[i].float() / 255
        pred = r["rgb"].clamp(0, 1)
        row = {"id": int(i), "name": scene.names[i], "psnr": psnr(pred, gt)}
        row["ssim"] = float(structural_similarity(gt.cpu().numpy(), pred.cpu().numpy(), channel_axis=-1, data_range=1.0))
        if lpips_net is not None:
            a = pred.permute(2, 0, 1)[None] * 2 - 1
            b = gt.permute(2, 0, 1)[None] * 2 - 1
            row["lpips"] = float(lpips_net(a, b))
        rows.append(row)
        depth = colorize_depth(r["depth"])
        panel = np.concatenate([to_uint8(gt), to_uint8(pred), to_uint8(depth)], 1)
        cv2.imwrite(str(out_dir / f"step{step:06d}_{scene.names[i]}"), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
    summary = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("id", "name")} if rows else {}
    return summary, rows


def save_checkpoint(path, trainer, args, cfg):
    torch.save({
        "model": trainer.model.state_dict(),
        "cam_opt": trainer.cam_opt.state_dict() if trainer.cam_opt is not None else None,
        "cfg": dataclasses.asdict(cfg),
        "args": vars(args),
    }, path)


def build(args, device):
    scene = Scene(args.data, downscale=args.downscale, test_every=args.test_every, device=device)
    cfg = NerfConfig(**PRESETS[args.preset])
    model = NerfModel(len(scene.train_ids), cfg).to(device)
    cam_opt = CameraOptimizer(len(scene.train_ids)).to(device) if args.camera_opt else None
    return scene, cfg, model, cam_opt


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--rays", type=int, default=4096)
    p.add_argument("--downscale", type=float, default=1)
    p.add_argument("--test-every", type=int, default=8)
    p.add_argument("--preset", default="full", choices=list(PRESETS))
    p.add_argument("--camera-opt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--eval-views", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    seed_everything(args.seed)
    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    scene, cfg, model, cam_opt = build(args, device)
    print(f"device={device} images={len(scene)} train={len(scene.train_ids)} test={len(scene.test_ids)} size={scene.width}x{scene.height}")
    trainer = Trainer(scene, model, cam_opt, device)
    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        losses = trainer.step(args.rays)
        if step % args.log_every == 0 or step == 1:
            sync(device)
            losses.update(step=step, time=time.time() - t0, lr=trainer.sched.get_last_lr()[0])
            log.write(json.dumps(losses) + "\n")
            log.flush()
            print(f"step {step} psnr {losses['psnr']:.2f} rgb {losses['rgb']:.5f} inter {losses['interlevel']:.4f} dist {losses['distortion']:.5f} t {losses['time']:.0f}s", flush=True)
        if step % args.eval_every == 0 and step != args.steps:
            summary, _ = evaluate(trainer, out / "renders", step, max_views=args.eval_views)
            print(f"eval step {step} {summary}", flush=True)
            save_checkpoint(out / "ckpt.pt", trainer, args, cfg)
    sync(device)
    train_time = time.time() - t0
    save_checkpoint(out / "ckpt.pt", trainer, args, cfg)
    summary, rows = evaluate(trainer, out / "renders", args.steps, lpips_net=lpips_model(device))
    summary["train_time_s"] = train_time
    summary["steps"] = args.steps
    (out / "eval.json").write_text(json.dumps({"summary": summary, "views": rows}, indent=2))
    print(f"final {summary}", flush=True)


if __name__ == "__main__":
    main()
