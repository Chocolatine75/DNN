import torch


def spacing_fn(t):
    return torch.where(t < 1, t / 2, 1 - 1 / (2 * t))


def spacing_inv(y):
    return torch.where(y < 0.5, 2 * y, 1 / (2 - 2 * y))


def s_to_t(s, near, far):
    g0, g1 = spacing_fn(near), spacing_fn(far)
    return spacing_inv(s * (g1 - g0) + g0)


def uniform_bins(n_rays, n_samples, device, jitter):
    s = torch.linspace(0, 1, n_samples + 1, device=device).expand(n_rays, -1)
    if jitter:
        step = 1.0 / n_samples
        offset = (torch.rand(n_rays, 1, device=device) - 0.5) * step
        s = (s + offset).clamp(0, 1)
        s = torch.cat([torch.zeros_like(s[:, :1]), s[:, 1:-1], torch.ones_like(s[:, :1])], -1)
    return s


def pdf_bins(s, weights, n_samples, jitter, padding=0.01, eps=1e-5):
    w = weights + padding
    w = w / w.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros_like(w[:, :1]), torch.cumsum(w, -1).clamp(max=1)], -1)
    n_edges = n_samples + 1
    if jitter:
        u = torch.linspace(0, 1 - 1 / n_edges, n_edges, device=s.device).expand(s.shape[0], -1)
        u = u + torch.rand(s.shape[0], 1, device=s.device) / n_edges
    else:
        u = torch.linspace(0, 1, n_edges, device=s.device).expand(s.shape[0], -1)
    u = u.contiguous()
    idx = torch.searchsorted(cdf, u, right=True)
    below = (idx - 1).clamp(0, cdf.shape[-1] - 1)
    above = idx.clamp(0, cdf.shape[-1] - 1)
    cdf_g0, cdf_g1 = cdf.gather(-1, below), cdf.gather(-1, above)
    s_g0, s_g1 = s.gather(-1, below), s.gather(-1, above)
    denom = (cdf_g1 - cdf_g0).clamp_min(eps)
    frac = ((u - cdf_g0) / denom).clamp(0, 1)
    out = s_g0 + frac * (s_g1 - s_g0)
    return torch.sort(out.detach(), -1).values


def render_weights(sigma, t):
    delta = t[:, 1:] - t[:, :-1]
    tau = sigma * delta
    trans = torch.exp(-torch.cat([torch.zeros_like(tau[:, :1]), torch.cumsum(tau[:, :-1], -1)], -1))
    alpha = 1 - torch.exp(-tau)
    return alpha * trans


def outer(t0, t1, y1):
    cy1 = torch.cat([torch.zeros_like(y1[:, :1]), torch.cumsum(y1, -1)], -1)
    k = y1.shape[-1] - 1
    lo = (torch.searchsorted(t1[:, :-1].contiguous(), t0[:, :-1].contiguous(), right=True) - 1).clamp(0, k)
    hi = torch.searchsorted(t1[:, 1:].contiguous(), t0[:, 1:].contiguous(), right=True).clamp(0, k)
    return torch.take_along_dim(cy1[:, 1:], hi, -1) - torch.take_along_dim(cy1[:, :-1], lo, -1)


def interlevel_loss(s_final, w_final, proposals, eps=1e-7):
    c = s_final.detach()
    w = w_final.detach()
    loss = 0.0
    for cp, wp in proposals:
        w_outer = outer(c, cp, wp)
        loss = loss + ((w - w_outer).clamp_min(0) ** 2 / (w + eps)).mean()
    return loss


def distortion_loss(s, w):
    mid = (s[:, 1:] + s[:, :-1]) / 2
    inter = (w[:, :, None] * w[:, None, :] * (mid[:, :, None] - mid[:, None, :]).abs()).sum((-1, -2))
    intra = (w ** 2 * (s[:, 1:] - s[:, :-1])).sum(-1) / 3
    return (inter + intra).mean()
