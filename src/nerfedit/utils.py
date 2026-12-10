import os
import random

import numpy as np
import torch


def pick_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def psnr(a, b):
    mse = torch.mean((a - b) ** 2)
    return float(-10 * torch.log10(mse.clamp_min(1e-10)))


def to_uint8(img):
    return (img.clamp(0, 1) * 255).round().byte().cpu().numpy()


def colorize_depth(depth, acc=None):
    import matplotlib

    d = 1.0 / depth.float().clamp_min(1e-3)
    lo, hi = torch.quantile(d.flatten()[:: max(1, d.numel() // 100000)], torch.tensor([0.02, 0.98], device=d.device))
    d = ((d - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
    rgb = torch.from_numpy(matplotlib.colormaps["turbo"](d.cpu().numpy())[..., :3]).float()
    if acc is not None:
        rgb = rgb * acc.cpu()[..., None]
    return rgb
