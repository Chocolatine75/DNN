# 002 — Estimating camera poses with COLMAP (pycolmap)

Status: Accepted
Date: 2026-12-10

## Context
A NeRF needs the pose and intrinsics of every image.
A video does not provide them.

## Options
1. **COLMAP** through `pycolmap` 4.2 installed with pip: SIFT, **sequential** matching suited to video, incremental reconstruction, then undistortion to PINHOLE cameras.
2. **VGGT and its variants**, feed-forward: fast, robust with little texture, but still slightly below COLMAP for dense view synthesis (VGGT-X, LoopMap, see [related work §4](../related-work.md)).
3. GLOMAP (global SfM): faster than incremental on large scenes, which is not our case.

## Decision
COLMAP through pycolmap by default. VGGT as a fallback if COLMAP fails on a capture: textureless object, reflections.

## Why
- It is the reproducible reference: every 3D editing paper uses it, so our numbers stay comparable with theirs.
- `pycolmap` installs with pip and runs on CPU, on the Mac as in the cloud, without building COLMAP.
- Sequential matching uses the video order: each frame is compared with its neighbours instead of testing every pair. For 150 frames that is about 150×20 pairs instead of 11,000.

## Consequences
- **Trap found on the Mac**: loading `pycolmap` and `torch` in the same process crashes Python, because of two copies of OpenMP (`OMP: Error #15`).
  → The SfM step runs in a **separate process** that never imports torch.
- Output format: `transforms.json` in nerfstudio format, with the OpenGL camera convention. Bonus: nerfacto can be trained on exactly the same data if we want a comparison.
- Scene normalization: we center on the point all cameras look at most (least squares on the optical axes), not on the mean camera position. For a video taken around an object, the object should be at the origin.
