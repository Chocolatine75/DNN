# 004 — Editing method: IN2N as reference, a per-frame baseline, and an improvement to choose

Status: Accepted
Date: 2026-12-10

## Context
The 2D editor (InstructPix2Pix) is not consistent from one view to another.
We need a method that produces a consistent edited NeRF, and a way to **prove** that the consistency comes from the method.

## Options
| | Method | Role in the project |
|---|---|---|
| A | **Per-frame**: edit each original image with InstructPix2Pix, then train a NeRF on them | Baseline. Shows the problem. |
| B | **IN2N (IDU)**: iterative dataset update, paper hyperparameters | Reference method. |
| C1 | **Depth-guided IDU**: project the edits of already edited views into the current view using the NeRF depth, to initialize or blend (idea from ViCA-NeRF and DATENeRF) | Possible improvement. Cheap, and directly tied to the blur problem. |
| C2 | **Joint key-view editing** with attention shared across views (idea from DGE), then direct training | Possible improvement. More ambitious. |
| C3 | **Modern DiT editor** (FLUX.1 Kontext or Qwen-Image-Edit) instead of InstructPix2Pix, multi-image | Possible improvement. Large quality margin, but costs VRAM (about 12 billion parameters). |

## Decision
- Implement **A and B first**, with a swappable editor behind an interface `edit(render, original, prompt, t) → image`.
- **Choose between C1, C2 and C3 after the first results of B**, depending on which defect dominates in practice: blur, inconsistency or edits that are too weak.

## Why
- Without A we cannot measure what 3D brings. Without B we cannot compare with the literature.
- Picking the improvement **before** seeing the defects on our own captures would be optimizing blind.
- The swappable editor makes C3 cheap to try.

## Starting settings for B (IN2N paper, confirmed in the official code, see [existing-code.md](../existing-code.md))
- t ~ U[0.02, 0.98], 20 DDIM steps spread over [0, T], s_T = 7.5, s_I = 1.5.
- Image conditioning = the **original** image. Noised input = the **current render**.
- 1 edited image every 10 steps (`edit_rate = 10`). Image order is sequential in the code, random according to the docs. Rays drawn from the whole dataset.
- 16,384 rays per batch as 32×32 patches. Loss L1 + LPIPS×1.0. 15,000 iterations.
- Editing resolution: max side ≈ 512 px. Beyond that, InstructPix2Pix runs out of memory and edits worse.
- Before any long run: **try the prompt in 2D on one view**. If InstructPix2Pix fails in 2D, 3D will fail too.

## Planned ablations
1. Appearance embedding **free or frozen** during editing (see the risk noted in [003](003-own-nerf.md)).
2. Range of t: [0.02, 0.98] vs narrower ranges. It controls the trade-off between edit strength and consistency.
3. LPIPS on or off. We expect it to improve sharpness.
4. Dataset update frequency (k).
5. Edit order: sequential (the official code) vs random (the docs). On a video, sequential order spreads the edit from neighbour to neighbour, which could help consistency or trap it in a local state.

## Consequences
- An IN2N edit is several thousand steps with a diffusion call every k steps. GPU time per scene must be measured before launching the ablations ([006](006-compute.md)).
- Edits must be **seeded** and saved to be reproducible.
