import math

import torch
from torch import nn

PRIMES = (1, 2654435761, 805459861)
CORNERS = torch.tensor([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)])


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, table, idx):
        ctx.save_for_backward(idx)
        ctx.shape = table.shape
        return table[idx]

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        grad = torch.zeros(ctx.shape, dtype=g.dtype, device=g.device)
        grad.index_add_(0, idx.reshape(-1), g.reshape(-1, ctx.shape[1]))
        return grad, None


class HashGrid(nn.Module):
    def __init__(self, levels=16, features=2, log2_table=19, base_res=16, max_res=2048):
        super().__init__()
        self.levels = levels
        self.features = features
        table = 2 ** log2_table
        growth = math.exp((math.log(max_res) - math.log(base_res)) / max(levels - 1, 1))
        resolutions, sizes, dense = [], [], []
        for level in range(levels):
            res = int(math.floor(base_res * growth ** level))
            full = (res + 1) ** 3
            resolutions.append(res)
            sizes.append(min(full, table))
            dense.append(full <= table)
        self.resolutions = resolutions
        self.sizes = sizes
        self.dense = dense
        self.offsets = [0]
        for s in sizes:
            self.offsets.append(self.offsets[-1] + s)
        self.table = nn.Parameter(torch.empty(self.offsets[-1], features).uniform_(-1e-4, 1e-4))
        self.register_buffer("corners", CORNERS.clone(), persistent=False)
        self.register_buffer("primes", torch.tensor(PRIMES, dtype=torch.int64), persistent=False)

    @property
    def out_dim(self):
        return self.levels * self.features

    def forward(self, x):
        x = x.clamp(0.0, 1.0)
        outs = []
        for level in range(self.levels):
            res = self.resolutions[level]
            pos = x * res
            p0 = pos.floor().long().clamp(max=res - 1)
            frac = pos - p0
            c = p0[:, None, :] + self.corners[None]
            if self.dense[level]:
                idx = c[..., 0] + c[..., 1] * (res + 1) + c[..., 2] * (res + 1) ** 2
            else:
                h = c * self.primes
                idx = (h[..., 0] ^ h[..., 1] ^ h[..., 2]) % self.sizes[level]
            emb = Gather.apply(self.table, self.offsets[level] + idx)
            wc = torch.where(self.corners[None].bool(), frac[:, None, :], 1 - frac[:, None, :])
            w = (wc[..., 0] * wc[..., 1] * wc[..., 2])[..., None]
            outs.append((emb * w).sum(1))
        return torch.cat(outs, -1)


def spherical_harmonics(d):
    x, y, z = d.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    return torch.stack([
        torch.full_like(x, 0.28209479177387814),
        -0.48860251190291987 * y,
        0.48860251190291987 * z,
        -0.48860251190291987 * x,
        1.0925484305920792 * x * y,
        -1.0925484305920792 * y * z,
        0.94617469575755997 * zz - 0.31539156525251999,
        -1.0925484305920792 * x * z,
        0.54627421529603959 * (xx - yy),
        0.59004358992664352 * y * (-3 * xx + yy),
        2.8906114426405538 * x * y * z,
        0.45704579946446572 * y * (1 - 5 * zz),
        0.3731763325901154 * z * (5 * zz - 3),
        0.45704579946446572 * x * (1 - 5 * zz),
        1.4453057213202769 * z * (xx - yy),
        0.59004358992664352 * x * (-xx + 3 * yy),
    ], -1)
