import json
from pathlib import Path

import cv2
import numpy as np
import torch

CV_FROM_GL = np.diag([1.0, -1.0, -1.0, 1.0])


def focus_point(c2w):
    origins = c2w[:, :3, 3]
    dirs = c2w[:, :3, 2]
    a = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, dirs):
        p = np.eye(3) - np.outer(d, d)
        a += p
        b += p @ o
    return np.linalg.solve(a, b)


def rotation_between(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-8:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1 / (1 + c))


def normalization(c2w):
    up = -c2w[:, :3, 1].mean(0)
    rot = rotation_between(up, np.array([0.0, 0.0, 1.0]))
    center = focus_point(c2w)
    t = np.eye(4)
    t[:3, :3] = rot
    t[:3, 3] = -rot @ center
    moved = t @ c2w
    scale = 1.0 / np.abs(moved[:, :3, 3]).max()
    return t, scale


def load_image(path, downscale):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if downscale > 1:
        h, w = img.shape[:2]
        img = cv2.resize(img, (round(w / downscale), round(h / downscale)), interpolation=cv2.INTER_AREA)
    return img


class Scene:
    def __init__(self, transforms_path, downscale=1, test_every=8, device="cpu"):
        transforms_path = Path(transforms_path)
        meta = json.loads(transforms_path.read_text())
        frames = sorted(meta["frames"], key=lambda f: f["file_path"])
        root = transforms_path.parent
        c2w_gl = np.array([f["transform_matrix"] for f in frames], dtype=np.float64)
        if meta.get("camera_convention", "opengl") == "opengl":
            c2w = c2w_gl @ CV_FROM_GL
        else:
            c2w = c2w_gl
        transform, self.scale = normalization(c2w)
        c2w = transform @ c2w
        c2w[:, :3, 3] *= self.scale
        self.world_from_input = np.diag([self.scale, self.scale, self.scale, 1.0]) @ transform
        images, intr = [], []
        for f in frames:
            path = Path(f["file_path"])
            if not path.is_absolute():
                path = root / path
            img = load_image(path, downscale)
            h, w = img.shape[:2]
            sx, sy = w / f.get("w", meta.get("w")), h / f.get("h", meta.get("h"))
            fx = f.get("fl_x", meta.get("fl_x")) * sx
            fy = f.get("fl_y", meta.get("fl_y")) * sy
            cx = f.get("cx", meta.get("cx")) * sx
            cy = f.get("cy", meta.get("cy")) * sy
            images.append(img)
            intr.append([fx, fy, cx, cy])
        shapes = {im.shape for im in images}
        if len(shapes) != 1:
            raise ValueError(f"images have different sizes: {shapes}")
        self.names = [Path(f["file_path"]).name for f in frames]
        self.height, self.width = images[0].shape[:2]
        self.device = torch.device(device)
        self.images = torch.from_numpy(np.stack(images)).to(self.device)
        self.c2w = torch.tensor(c2w[:, :3, :4], dtype=torch.float32, device=self.device)
        self.intrinsics = torch.tensor(intr, dtype=torch.float32, device=self.device)
        n = len(frames)
        idx = np.arange(n)
        if test_every > 0:
            self.test_ids = idx[idx % test_every == 0]
            self.train_ids = idx[idx % test_every != 0]
        else:
            self.test_ids = idx[:0]
            self.train_ids = idx
        self.train_ids_t = torch.tensor(self.train_ids, device=self.device)
        self.embed_index = torch.full((n,), -1, dtype=torch.long, device=self.device)
        self.embed_index[self.train_ids_t] = torch.arange(len(self.train_ids), device=self.device)

    def __len__(self):
        return self.images.shape[0]

    def rays(self, img_ids, ys, xs, c2w=None):
        k = self.intrinsics[img_ids]
        if c2w is None:
            c2w = self.c2w[img_ids]
        d_cam = torch.stack([
            (xs.float() + 0.5 - k[:, 2]) / k[:, 0],
            (ys.float() + 0.5 - k[:, 3]) / k[:, 1],
            torch.ones_like(xs, dtype=torch.float32),
        ], -1)
        d = torch.einsum("nij,nj->ni", c2w[:, :3, :3], d_cam)
        norm = d.norm(dim=-1, keepdim=True)
        return c2w[:, :3, 3], d / norm, 1.0 / norm.squeeze(-1)

    def sample_rays(self, n, generator=None):
        sel = torch.randint(self.train_ids_t.shape[0], (n,), device=self.device, generator=generator)
        img_ids = self.train_ids_t[sel]
        ys = torch.randint(self.height, (n,), device=self.device, generator=generator)
        xs = torch.randint(self.width, (n,), device=self.device, generator=generator)
        return img_ids, ys, xs

    def sample_patches(self, n_patches, size, generator=None):
        sel = torch.randint(self.train_ids_t.shape[0], (n_patches,), device=self.device, generator=generator)
        img_ids = self.train_ids_t[sel]
        y0 = torch.randint(self.height - size + 1, (n_patches,), device=self.device, generator=generator)
        x0 = torch.randint(self.width - size + 1, (n_patches,), device=self.device, generator=generator)
        dy, dx = torch.meshgrid(torch.arange(size, device=self.device), torch.arange(size, device=self.device), indexing="ij")
        ys = (y0[:, None, None] + dy).reshape(-1)
        xs = (x0[:, None, None] + dx).reshape(-1)
        img_ids = img_ids[:, None].expand(-1, size * size).reshape(-1)
        return img_ids, ys, xs

    def colors(self, img_ids, ys, xs):
        return self.images[img_ids, ys, xs].float() / 255.0

    def image_rays(self, img_id, c2w=None, intrinsics=None, height=None, width=None):
        h = height or self.height
        w = width or self.width
        ys, xs = torch.meshgrid(torch.arange(h, device=self.device), torch.arange(w, device=self.device), indexing="ij")
        ys, xs = ys.reshape(-1), xs.reshape(-1)
        ids = torch.full_like(ys, img_id)
        if c2w is not None:
            c2w = c2w.to(self.device).expand(ys.shape[0], 3, 4)
        if intrinsics is not None:
            saved = self.intrinsics
            self.intrinsics = intrinsics.to(self.device).expand(len(saved), 4)
            out = self.rays(ids, ys, xs, c2w)
            self.intrinsics = saved
            return out
        return self.rays(ids, ys, xs, c2w)
