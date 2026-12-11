import numpy as np
import torch

from nerfedit.data.dataset import focus_point, rotation_between
from nerfedit.nerf.encoding import HashGrid
from nerfedit.nerf.field import contract
from nerfedit.nerf.model import CameraOptimizer, so3_exp
from nerfedit.nerf.sampling import distortion_loss, interlevel_loss, pdf_bins, render_weights, s_to_t, spacing_fn, spacing_inv


def test_spacing_inverse():
    t = torch.tensor([0.05, 0.5, 1.0, 3.0, 100.0])
    assert torch.allclose(spacing_inv(spacing_fn(t)), t, rtol=1e-5)


def test_s_to_t_bounds():
    near, far = torch.tensor([[0.05]]), torch.tensor([[1000.0]])
    t = s_to_t(torch.tensor([[0.0, 1.0]]), near, far)
    assert torch.allclose(t, torch.tensor([[0.05, 1000.0]]), rtol=1e-4)


def test_contract_range():
    x = torch.randn(1000, 3) * 50
    y = contract(x)
    assert y.min() >= 0 and y.max() <= 1
    inner = torch.rand(10, 3) * 2 - 1
    assert torch.allclose(contract(inner), (inner + 2) / 4)


def test_hashgrid_dense_level_interpolates_vertices():
    g = HashGrid(levels=1, features=2, log2_table=19, base_res=8, max_res=8)
    assert g.dense[0]
    with torch.no_grad():
        g.table.copy_(torch.randn_like(g.table))
    ijk = torch.tensor([[1, 2, 3], [0, 0, 0], [7, 7, 7]])
    x = ijk.float() / 8
    idx = ijk[:, 0] + ijk[:, 1] * 9 + ijk[:, 2] * 81
    assert torch.allclose(g(x), g.table[idx], atol=1e-6)


def test_hashgrid_continuous():
    g = HashGrid(levels=4, log2_table=12, base_res=4, max_res=64)
    with torch.no_grad():
        g.table.copy_(torch.randn_like(g.table))
    x = torch.rand(100, 3) * 0.9
    assert (g(x + 1e-6) - g(x)).abs().max() < 1e-2


def test_hashgrid_gradients_flow():
    g = HashGrid(levels=3, log2_table=10, base_res=4, max_res=32)
    g(torch.rand(64, 3)).sum().backward()
    assert g.table.grad.abs().sum() > 0


def test_render_weights_opaque_surface():
    t = torch.linspace(0, 1, 11)[None]
    sigma = torch.zeros(1, 10)
    sigma[0, 5] = 1e4
    w = render_weights(sigma, t)
    assert torch.isclose(w.sum(), torch.tensor(1.0), atol=1e-4)
    assert w[0, 5] > 0.999


def test_pdf_bins_concentrate_on_mass():
    s = torch.linspace(0, 1, 65)[None]
    w = torch.zeros(1, 64)
    w[0, 20] = 1.0
    out = pdf_bins(s, w, 32, jitter=False, padding=0.0)
    assert (out[0, 1:] >= out[0, :-1]).all()
    inside = ((out >= s[0, 20]) & (out <= s[0, 21])).float().mean()
    assert inside > 0.9


def test_interlevel_zero_when_proposal_matches():
    s = torch.linspace(0, 1, 33)[None].repeat(4, 1)
    w = torch.softmax(torch.randn(4, 32), -1)
    assert interlevel_loss(s, w, [(s, w)]) < 1e-6
    assert interlevel_loss(s, w, [(s, torch.zeros_like(w))]) > 0


def test_distortion_prefers_compact():
    s = torch.linspace(0, 1, 33)[None]
    spread = torch.full((1, 32), 1 / 32)
    peak = torch.zeros(1, 32)
    peak[0, 10] = 1.0
    assert distortion_loss(s, peak) < distortion_loss(s, spread)


def test_so3_exp_is_rotation():
    r = so3_exp(torch.randn(5, 3))
    eye = torch.eye(3).expand(5, 3, 3)
    assert torch.allclose(r @ r.transpose(1, 2), eye, atol=1e-5)
    assert torch.allclose(torch.det(r), torch.ones(5), atol=1e-5)


def test_camera_optimizer_identity_at_init_and_for_test_views():
    opt = CameraOptimizer(3)
    c2w = torch.randn(4, 3, 4)
    with torch.no_grad():
        opt.delta.normal_()
    ids = torch.tensor([-1, -1, -1, -1])
    assert torch.allclose(opt(c2w, ids), c2w, atol=1e-6)


def test_focus_point_ring_of_cameras():
    c2w = []
    target = np.array([0.3, -0.2, 0.1])
    for a in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        o = target + 2 * np.array([np.cos(a), np.sin(a), 0.3])
        z = (target - o) / np.linalg.norm(target - o)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.eye(4)
        m[:3, :3] = np.stack([x, y, z], 1)
        m[:3, 3] = o
        c2w.append(m)
    assert np.allclose(focus_point(np.array(c2w)), target, atol=1e-6)


def test_rotation_between():
    a, b = np.array([1.0, 2, 3]), np.array([-1.0, 0.5, 0.2])
    r = rotation_between(a, b)
    assert np.allclose(r @ (a / np.linalg.norm(a)), b / np.linalg.norm(b), atol=1e-6)


def test_normalized_scene_has_orthonormal_rotations(tmp_path):
    import json

    import cv2

    from nerfedit.data.dataset import Scene

    frames = []
    for i, a in enumerate(np.linspace(0, 2 * np.pi, 6, endpoint=False)):
        o = np.array([5 * np.cos(a), 5 * np.sin(a), 2.0])
        z = -o / np.linalg.norm(o)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)
        m = np.eye(4)
        m[:3, :3] = np.stack([x, y, z], 1)
        m[:3, 3] = o
        gl = m @ np.diag([1.0, -1.0, -1.0, 1.0])
        cv2.imwrite(str(tmp_path / f"{i}.png"), np.zeros((8, 8, 3), np.uint8))
        frames.append({"file_path": f"{i}.png", "transform_matrix": gl.tolist(), "fl_x": 8, "fl_y": 8, "cx": 4, "cy": 4, "w": 8, "h": 8})
    (tmp_path / "transforms.json").write_text(json.dumps({"frames": frames}))
    s = Scene(tmp_path / "transforms.json", test_every=0)
    r = s.c2w[:, :3, :3]
    assert torch.allclose(r @ r.transpose(1, 2), torch.eye(3).expand(6, 3, 3), atol=1e-5)
    assert torch.allclose(s.c2w[:, :3, 3].abs().max(), torch.tensor(1.0))
    fwd, pos = s.c2w[:, :3, 2], s.c2w[:, :3, 3]
    assert torch.nn.functional.cosine_similarity(fwd, -pos).min() > 0.999


def test_edit_layer_starts_as_identity_and_only_it_trains():
    from nerfedit.edit.fast_edit import freeze_except_edit
    from nerfedit.nerf.field import RadianceField

    torch.manual_seed(0)
    f = RadianceField(4, levels=4, log2_table=12, max_res=64)
    x = torch.randn(32, 3) * 0.5
    d = torch.nn.functional.normalize(torch.randn(32, 3), dim=-1)
    ids = torch.zeros(32, dtype=torch.long)
    sigma0, rgb0 = f(x, d, ids)
    f.enable_edit(levels=4, log2_table=12, max_res=64)
    sigma1, rgb1 = f(x, d, ids)
    assert torch.allclose(sigma0, sigma1) and torch.allclose(rgb0, rgb1, atol=1e-5)

    class Wrap(torch.nn.Module):
        def __init__(self, field):
            super().__init__()
            self.field = field

    w = Wrap(f)
    freeze_except_edit(w, None)
    trainable = [n for n, p in w.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("field.edit_") for n in trainable)


def test_keyframes_are_spread():
    class S:
        pass

    s = S()
    angles = torch.linspace(0, 2 * np.pi, 40)
    pos = torch.stack([torch.cos(angles), torch.sin(angles), torch.zeros(40)], -1)
    c2w = torch.zeros(40, 3, 4)
    c2w[:, :3, 3] = pos
    c2w[:, :3, 2] = -pos
    s.c2w = c2w
    s.train_ids = np.arange(40)
    from nerfedit.edit.fast_edit import select_keyframes

    k = select_keyframes(s, 4)
    assert len(k) == 4
    a = sorted(float(angles[i]) for i in k)
    gaps = np.diff(a + [a[0] + 2 * np.pi])
    assert gaps.min() > 0.8


def test_reprojection_plane_two_cameras():
    from nerfedit.eval.metrics import reprojection_error

    h, w = 48, 64
    k = torch.tensor([60.0, 60.0, w / 2, h / 2])
    tex = torch.nn.functional.interpolate(torch.rand(1, 3, 12, 12), size=400, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)

    def render(cx):
        c2w = torch.eye(4)[:3]
        c2w[0, 3] = cx
        ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        z = torch.full((h, w), 2.0)
        X = (xs + 0.5 - k[2]) / k[0] * z + cx
        Y = (ys + 0.5 - k[3]) / k[1] * z
        u = ((X + 2) / 4 * 399).round().long().clamp(0, 399)
        v = ((Y + 2) / 4 * 399).round().long().clamp(0, 399)
        return tex[v, u], z, torch.ones(h, w), c2w

    a, b = render(0.0), render(0.05)
    r = reprojection_error([a[0], b[0]], [a[1], b[1]], [a[2], b[2]], [a[3], b[3]], k, [(0, 1)])
    noisy = reprojection_error([a[0], torch.rand_like(b[0])], [a[1], b[1]], [a[2], b[2]], [a[3], b[3]], k, [(0, 1)])
    assert r["reprojection_valid_fraction"] > 0.8
    assert r["reprojection_l1"] < 0.5 * noisy["reprojection_l1"]


def test_depth_change_zero_for_identical():
    from nerfedit.eval.metrics import depth_change

    d = [torch.rand(8, 8) + 1]
    assert depth_change(d, d, [torch.ones(8, 8)])["depth_relative_change"] == 0
