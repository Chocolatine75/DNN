import torch
from torch import nn

from nerfedit.nerf.encoding import HashGrid, spherical_harmonics


class TruncExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.exp(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * torch.exp(x.clamp(-15, 15))


def trunc_exp(x):
    return TruncExp.apply(x)


def contract(x):
    mag = x.abs().amax(-1, keepdim=True).clamp_min(1e-9)
    out = torch.where(mag <= 1, x, (2 - 1 / mag) * (x / mag))
    return (out + 2) / 4


def mlp(dims, out_act=None):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU(inplace=True))
    if out_act is not None:
        layers.append(out_act)
    return nn.Sequential(*layers)


class DensityField(nn.Module):
    def __init__(self, levels=5, log2_table=17, max_res=128, hidden=16):
        super().__init__()
        self.grid = HashGrid(levels=levels, features=2, log2_table=log2_table, base_res=16, max_res=max_res)
        self.net = mlp([self.grid.out_dim, hidden, 1])

    def forward(self, x):
        return trunc_exp(self.net(self.grid(contract(x))).squeeze(-1))


class RadianceField(nn.Module):
    def __init__(self, num_images, levels=16, log2_table=19, max_res=2048, hidden=64, geo_dim=15, appearance_dim=32):
        super().__init__()
        self.grid = HashGrid(levels=levels, features=2, log2_table=log2_table, base_res=16, max_res=max_res)
        self.density_net = mlp([self.grid.out_dim, hidden, 1 + geo_dim])
        self.appearance = nn.Embedding(num_images, appearance_dim)
        nn.init.normal_(self.appearance.weight, std=0.01)
        self.color_net = mlp([16 + geo_dim + appearance_dim, hidden, hidden, 3], nn.Sigmoid())

    def density(self, x):
        h = self.density_net(self.grid(contract(x)))
        return trunc_exp(h[..., 0]), h[..., 1:]

    def appearance_code(self, embed_ids, n):
        if embed_ids is None:
            return self.appearance.weight.mean(0, keepdim=True).expand(n, -1)
        mean = self.appearance.weight.mean(0, keepdim=True).expand(n, -1)
        valid = embed_ids >= 0
        return torch.where(valid[:, None], self.appearance(embed_ids.clamp_min(0)), mean)

    def enable_edit(self, levels=16, log2_table=18, max_res=2048, hidden=64, view_dependent=False):
        if hasattr(self, "edit_grid"):
            return
        device = self.grid.table.device
        self.edit_view_dependent = view_dependent
        self.edit_grid = HashGrid(levels=levels, features=2, log2_table=log2_table, base_res=16, max_res=max_res).to(device)
        self.edit_net = mlp([self.edit_grid.out_dim + (16 if view_dependent else 0), hidden, 3]).to(device)
        nn.init.zeros_(self.edit_net[-1].weight)
        nn.init.zeros_(self.edit_net[-1].bias)

    def edit_delta(self, x):
        feats = self.edit_grid(contract(x))
        if self.edit_view_dependent:
            feats = torch.cat([feats, torch.zeros(x.shape[0], 16, device=x.device)], -1)
        return self.edit_net(feats)

    def forward(self, x, d, embed_ids):
        sigma, geo = self.density(x)
        app = self.appearance_code(embed_ids, x.shape[0])
        sh = spherical_harmonics(d)
        rgb = self.color_net(torch.cat([sh, geo, app], -1))
        if hasattr(self, "edit_grid"):
            base = torch.logit(rgb.clamp(1e-4, 1 - 1e-4))
            feats = self.edit_grid(contract(x))
            if self.edit_view_dependent:
                feats = torch.cat([feats, sh], -1)
            delta = self.edit_net(feats)
            rgb = torch.sigmoid(base + delta)
        return sigma, rgb
