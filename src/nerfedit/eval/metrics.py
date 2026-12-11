import torch
import torch.nn.functional as F


class Clip:
    def __init__(self, device, name="ViT-L-14", pretrained="openai"):
        import open_clip

        self.model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pretrained, device=device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(name)
        self.device = device
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def images(self, imgs):
        x = torch.stack([i.permute(2, 0, 1) for i in imgs]).to(self.device).float()
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False)
        f = self.model.encode_image((x - self.mean) / self.std)
        return F.normalize(f.float(), dim=-1)

    @torch.no_grad()
    def texts(self, texts):
        f = self.model.encode_text(self.tokenizer(texts).to(self.device))
        return F.normalize(f.float(), dim=-1)


def clip_scores(clip, orig, edited, source_caption, target_caption):
    eo, ee = clip.images(orig), clip.images(edited)
    to, tt = clip.texts([source_caption, target_caption])
    direction = F.cosine_similarity(ee - eo, (tt - to)[None], dim=-1)
    similarity = ee @ tt
    d_img_e = ee[1:] - ee[:-1]
    d_img_o = eo[1:] - eo[:-1]
    consistency = F.cosine_similarity(d_img_e, d_img_o, dim=-1)
    return {
        "clip_direction": float(direction.mean()),
        "clip_target_similarity": float(similarity.mean()),
        "clip_direction_consistency": float(consistency.mean()),
    }


def backproject(depth, k, c2w):
    h, w = depth.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=depth.device), torch.arange(w, device=depth.device), indexing="ij")
    x = (xs + 0.5 - k[2]) / k[0] * depth
    y = (ys + 0.5 - k[3]) / k[1] * depth
    pts = torch.stack([x, y, depth], -1)
    return pts @ c2w[:3, :3].T + c2w[:3, 3]


def warp(img_j, depth_j, pts_world, k, c2w_j, rel_tol=0.05):
    h, w = depth_j.shape
    pc = (pts_world - c2w_j[:3, 3]) @ c2w_j[:3, :3]
    z = pc[..., 2]
    u = k[0] * pc[..., 0] / z.clamp_min(1e-6) + k[2]
    v = k[1] * pc[..., 1] / z.clamp_min(1e-6) + k[3]
    grid = torch.stack([u / w * 2 - 1, v / h * 2 - 1], -1)[None]
    sampled = F.grid_sample(img_j.permute(2, 0, 1)[None], grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    dz = F.grid_sample(depth_j[None, None], grid, mode="nearest", align_corners=False)[0, 0]
    inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1) & (z > 0)
    visible = (dz - z).abs() < rel_tol * z
    return sampled, inside & visible


def reprojection_error(images, depths, accs, c2ws, k, pairs, min_acc=0.9):
    errs, fracs = [], []
    for a, b in pairs:
        pts = backproject(depths[a], k, c2ws[a])
        warped, valid = warp(images[b], depths[b], pts, k, c2ws[b])
        valid = valid & (accs[a] > min_acc)
        if valid.sum() < 100:
            continue
        errs.append(float((images[a] - warped).abs().mean(-1)[valid].mean()))
        fracs.append(float(valid.float().mean()))
    return {"reprojection_l1": sum(errs) / max(len(errs), 1), "reprojection_valid_fraction": sum(fracs) / max(len(fracs), 1), "reprojection_pairs": len(errs)}


def depth_change(depth_orig, depth_edit, acc_orig, min_acc=0.9):
    vals = []
    for do, de, ao in zip(depth_orig, depth_edit, acc_orig):
        m = ao > min_acc
        if m.any():
            vals.append(float(((de - do).abs() / do.clamp_min(1e-6))[m].median()))
    return {"depth_relative_change": sum(vals) / max(len(vals), 1)}
