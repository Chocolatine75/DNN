from dataclasses import dataclass, field

import torch
from torch import nn

from nerfedit.nerf.field import DensityField, RadianceField
from nerfedit.nerf.sampling import (
    distortion_loss,
    interlevel_loss,
    pdf_bins,
    render_weights,
    s_to_t,
    uniform_bins,
)


@dataclass
class NerfConfig:
    near: float = 0.05
    far: float = 1000.0
    proposal_samples: tuple = (256, 96)
    nerf_samples: int = 48
    levels: int = 16
    log2_table: int = 19
    max_res: int = 2048
    hidden: int = 64
    appearance_dim: int = 32
    proposal_levels: int = 5
    proposal_log2_table: int = 17
    proposal_max_res: tuple = (128, 256)
    background: str = "last_sample"
    anneal_steps: int = 1000
    anneal_slope: float = 10.0
    interlevel_mult: float = 1.0
    distortion_mult: float = 0.002
    extra: dict = field(default_factory=dict)


def skew(v):
    z = torch.zeros_like(v[:, 0])
    return torch.stack([
        torch.stack([z, -v[:, 2], v[:, 1]], -1),
        torch.stack([v[:, 2], z, -v[:, 0]], -1),
        torch.stack([-v[:, 1], v[:, 0], z], -1),
    ], -2)


def so3_exp(w):
    theta = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)[..., None]
    k = skew(w)
    eye = torch.eye(3, device=w.device).expand(w.shape[0], 3, 3)
    return eye + torch.sin(theta) / theta * k + (1 - torch.cos(theta)) / theta ** 2 * (k @ k)


class CameraOptimizer(nn.Module):
    def __init__(self, num_images):
        super().__init__()
        self.delta = nn.Parameter(torch.zeros(num_images, 6))

    def forward(self, c2w, embed_ids):
        valid = embed_ids >= 0
        d = self.delta[embed_ids.clamp_min(0)] * valid[:, None]
        rot = so3_exp(d[:, :3])
        r = c2w[:, :3, :3]
        t = c2w[:, :3, 3]
        return torch.cat([r @ rot, (t + (r @ d[:, 3:, None]).squeeze(-1))[..., None]], -1)


class NerfModel(nn.Module):
    def __init__(self, num_train_images, cfg=None):
        super().__init__()
        self.cfg = cfg or NerfConfig()
        c = self.cfg
        self.field = RadianceField(num_train_images, levels=c.levels, log2_table=c.log2_table, max_res=c.max_res, hidden=c.hidden, appearance_dim=c.appearance_dim)
        self.proposals = nn.ModuleList([
            DensityField(levels=c.proposal_levels, log2_table=c.proposal_log2_table, max_res=r)
            for r in c.proposal_max_res
        ])
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def anneal(self):
        if not self.training:
            return 1.0
        x = min(self.step.item() / max(self.cfg.anneal_steps, 1), 1.0)
        b = self.cfg.anneal_slope
        return (b * x) / ((b - 1) * x + 1)

    def forward(self, origins, dirs, embed_ids=None, background=None):
        c = self.cfg
        n = origins.shape[0]
        near = torch.full((n, 1), c.near, device=origins.device)
        far = torch.full((n, 1), c.far, device=origins.device)
        jitter = self.training
        s = uniform_bins(n, c.proposal_samples[0], origins.device, jitter)
        weights = None
        prop_hist = []
        anneal = self.anneal()
        for i, net in enumerate(self.proposals):
            if weights is not None:
                s = pdf_bins(s, weights.detach() ** anneal, c.proposal_samples[i], jitter)
            t = s_to_t(s, near, far)
            mid = (t[:, 1:] + t[:, :-1]) / 2
            pts = origins[:, None] + dirs[:, None] * mid[..., None]
            sigma = net(pts.reshape(-1, 3)).reshape(n, -1)
            weights = render_weights(sigma, t)
            prop_hist.append((s, weights))
        s = pdf_bins(s, weights.detach() ** anneal, c.nerf_samples, jitter)
        t = s_to_t(s, near, far)
        mid = (t[:, 1:] + t[:, :-1]) / 2
        k = mid.shape[1]
        pts = origins[:, None] + dirs[:, None] * mid[..., None]
        d = dirs[:, None].expand(-1, k, -1)
        e = None if embed_ids is None else embed_ids[:, None].expand(-1, k).reshape(-1)
        sigma, rgb = self.field(pts.reshape(-1, 3), d.reshape(-1, 3), e)
        sigma = sigma.reshape(n, k)
        rgb = rgb.reshape(n, k, 3)
        w = render_weights(sigma, t)
        acc = w.sum(-1)
        color = (w[..., None] * rgb).sum(1)
        if c.background == "last_sample" and background is None:
            color = color + (1 - acc[:, None]) * rgb[:, -1]
        elif background is not None:
            color = color + (1 - acc[:, None]) * background
        depth = (w * mid).sum(-1) / acc.clamp_min(1e-6)
        return {"rgb": color, "depth": depth, "acc": acc, "weights": w, "s": s, "proposals": prop_hist}

    def aux_losses(self, out):
        c = self.cfg
        return {
            "interlevel": c.interlevel_mult * interlevel_loss(out["s"], out["weights"], out["proposals"]),
            "distortion": c.distortion_mult * distortion_loss(out["s"], out["weights"]),
        }

    @torch.no_grad()
    def render_rays(self, origins, dirs, embed_ids=None, chunk=8192):
        keys = ("rgb", "depth", "acc")
        outs = {k: [] for k in keys}
        for i in range(0, origins.shape[0], chunk):
            e = None if embed_ids is None else embed_ids[i:i + chunk]
            o = self.forward(origins[i:i + chunk], dirs[i:i + chunk], e)
            for k in keys:
                outs[k].append(o[k])
        return {k: torch.cat(v) for k, v in outs.items()}
