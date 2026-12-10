# Overview

## The problem

**Input:** a phone video of someone walking around an object, and a text instruction ("make it look like bronze").
**Output:** an edited 3D scene that can be rendered from any viewpoint, where the edit is **the same in every view** and **the geometry has not moved**.

The difficulty fits in one sentence: diffusion image editors (InstructPix2Pix and its successors) work on one image at a time.
If each frame is edited separately, each gets a slightly different version of the edit, and a NeRF trained on these inconsistent images becomes blurry or full of artifacts.
The whole point of the project is to **turn an inconsistent 2D editor into a consistent 3D edit**.

## The pipeline

```
video ──► sharp frames ──► camera poses ──► NeRF of the original scene
                            (SfM)            │
                                             ▼
        text instruction ──► diffusion-guided editing ──► edited NeRF ──► renders, video, mesh
                            (iterative dataset update)
                                             │
                                             ▼
                          evaluation: fidelity, consistency, preservation
```

| Step | Starting method | Decision |
|---|---|---|
| Video → frames | Keep the sharpest frame of each window (variance of the Laplacian) | [001](decisions/001-frame-extraction.md) |
| Frames → poses | COLMAP through pycolmap, sequential matching | [002](decisions/002-colmap-poses.md) |
| Reconstruction | Our own NeRF, in the spirit of nerfacto | [003](decisions/003-own-nerf.md) |
| Editing | Instruct-NeRF2NeRF (iterative dataset update), plus a per-frame baseline | [004](decisions/004-editing-method.md) |
| Evaluation | Four axes: fidelity, consistency, preservation, reconstruction quality | [005](decisions/005-evaluation.md) |
| Compute | Mac for development; Verda, Colab and Kaggle for training | [006](decisions/006-compute.md) |
| 3D object | Mesh export for Blender, as a bonus | [007](decisions/007-mesh-export.md) |
| Surface | NeuS-style SDF for the object + NeRF background, as a second bonus | [008](decisions/008-neus-surface.md) |

## What we want to show

Running Instruct-NeRF2NeRF is not enough: it is a 2023 result.
The project must answer a **measurable question**:

> **How much consistency does the 3D loop add compared with per-frame editing, and at what cost in fidelity and sharpness?**

We answer it with:
1. an **honest baseline**: edit each frame separately, then train a NeRF on the result;
2. the **reference method**: Instruct-NeRF2NeRF;
3. **ablations** on the choices that matter: noise range, frozen or free appearance embedding, LPIPS loss;
4. if time allows, a **targeted improvement** on the known weakness of the reference method (blur, see [related-work.md](related-work.md));
5. **metrics that separate the axes** instead of a single CLIP score, as EditBench3D recommends.

## Out of scope, for now

- Geometric edits: adding or moving an object. InstructPix2Pix cannot do them ([IN2N paper, Limitations](https://openaccess.thecvf.com/content/ICCV2023/papers/Haque_Instruct-NeRF2NeRF_Editing_3D_Scenes_with_Instructions_ICCV_2023_paper.pdf)).
- Gaussian Splatting. It has been the dominant direction since 2024, but the assignment and the course are about NeRFs. We mention it as future work, see [decisions/003](decisions/003-own-nerf.md).
