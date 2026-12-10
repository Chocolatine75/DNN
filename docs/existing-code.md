# Existing code on GitHub, and what we take from it

Search done on 2026-12-10 with `gh search repos`, then reading the code of the relevant repositories.

## 1. Official Instruct-NeRF2NeRF code — [ayaanzhaque/instruct-nerf2nerf](https://github.com/ayaanzhaque/instruct-nerf2nerf) (851 ★)

A five-file nerfstudio plugin. The core is in `in2n/in2n_pipeline.py` and `in2n/ip2p.py`.
The code reveals details **that are not in the paper**:

| Detail | Value in the code | What we do with it |
|---|---|---|
| Edit frequency | `edit_rate = 10` NeRF steps, `edit_count = 1` image each time | Same default |
| Order of edited images | `cycle(range(N))`, so **dataset order, no shuffling**, although the docs say "randomly ordered" | Ablation: sequential vs random order |
| Rays per batch | 16,384, drawn **as 32×32 patches** | Same value, adjusted to memory |
| Loss | L1 + LPIPS×1.0 on patches, plus nerfacto's interlevel and distortion losses | Same loss |
| Length | 15,000 iterations ("the edit often looks good around 10,000") | Starting point |
| Pose refinement | `CameraOptimizerConfig(mode="SO3xR3")`: poses are **refined during training** | Added to our NeRF, see [003](decisions/003-own-nerf.md) |
| Resolution | Max side ≈ 512 px, otherwise InstructPix2Pix runs out of memory **and edits worse** | Editing data at 512 px |
| Precision | InstructPix2Pix in fp32 for `in2n`, fp16 for `-small` and `-tiny` | Our implementation offers both |
| Noising | Trick: `scheduler.config.num_train_timesteps = T`, then 20 DDIM steps **spread over [0, T]** instead of [0, 1000] | We reproduce the behaviour **explicitly** (computing the timesteps) instead of mutating the scheduler config, which is fragile |
| Guidance | `uncond + s_T·(text − image) + s_I·(image − uncond)`, with 3 stacked CFG passes | Same formula |
| Metrics | `metrics/clip_metrics.py`: OpenAI CLIP **ViT-L/14**, direction similarity between `(image_0, image_1)` and `(text_0, text_1)` | Same CLIP model, so our numbers are comparable |
| README advice | Try the prompt **in 2D first** on one view: if InstructPix2Pix fails in 2D, 3D will fail too | Add a `preview-edit` command before any long run |

Data: the paper scenes (`bear`, `face`…) are on the Google Drive cited in the README of [randxie/instruct-nerf2nerf-gaussian-splatting](https://github.com/randxie/instruct-nerf2nerf-gaussian-splatting).

## 2. A very similar student project — [Aaryaman3/nerf2nerf-diffusion-quality](https://github.com/Aaryaman3/nerf2nerf-diffusion-quality)

Question: *does a better 2D editor give a better edited NeRF?* They compare InstructPix2Pix, SDXL-InstructPix2Pix and FLUX Kontext (4-bit, about 12 GB).

**Results:**
- FLUX Kontext gets the best CLIP score and keeps the object's structure. InstructPix2Pix turns the Lego into a "gold blob".
- Their fidelity metric is misleading: InstructPix2Pix scores best **because** its blurry edits are easy for the NeRF to fit. They say it themselves: "High fidelity to bad edits ≠ good editing".
- Iterating matters: 5 rounds are clearly better than one.

**Their limits, and so what we do better:**

| Them | Us |
|---|---|
| Synthetic Lego scene (from their homework 4) | A real phone video **and** the IN2N paper scenes |
| Render all views → edit them → fine-tune the color head only, in 5 rounds | The real IDU: continuous updates, whole NeRF trained |
| A single seed | At least 3 seeds, mean ± std |
| "MV-std", standard deviation across views: a crude consistency measure | Occlusion-aware reprojection error, plus MEt3R, plus CLIP Direction Consistency |
| No per-frame baseline | Baseline A: it is what measures the value of 3D |

**What we take:**
- their lesson about the metric trap;
- **a swappable editor**, which supports our option C3 in [004](decisions/004-editing-method.md): FLUX Kontext in 4-bit fits in 12 GB.

## 3. Pure-PyTorch hash grid — [cheind/pure-torch-ngp](https://github.com/cheind/pure-torch-ngp)

- Hybrid hash grid: **dense** for coarse levels (when the whole grid fits in the table), **hashed** for fine levels. The approach we planned.
- They measure their code as **about 10× slower** than the original CUDA one. This was the upper bound of our estimate in [003](decisions/003-own-nerf.md).
- They ship a Blender script that generates synthetic scenes in `transforms.json` format, useful if we want more realistic ground truth.

Other reference implementations: [ashawkey/torch-ngp](https://github.com/ashawkey/torch-ngp) (2.2k ★, with CUDA extensions), [yenchenlin/nerf-pytorch](https://github.com/yenchenlin/nerf-pytorch) (the original NeRF).

## 4. More consistent methods

| Repository | What it brings | Reusable? |
|---|---|---|
| [Dongjiahua/VICA-NeRF](https://github.com/Dongjiahua/VICA-NeRF) | Depth-based projection of edits, then refinement. Built on the IN2N code. | Useful reading for C1. Pinned to nerfstudio 1.0 and torch 2.0. |
| [ActiveVisionLab/gaussctrl](https://github.com/ActiveVisionLab/gaussctrl) (Oxford) | Joint editing of several views, depth control, latent alignment | Useful reading for C2. Note: SD 1.5 (`runwayml`) **is no longer available**, the checkpoint must be swapped. |
| [kuai-lab/cvpr25_EditSplat](https://github.com/kuai-lab/cvpr25_EditSplat) | Multi-view fusion and attention-guided optimization (3DGS) | For the 3DGS outlook |
| [gong-xuan/nerfstudio-en2n](https://github.com/gong-xuan/nerfstudio-en2n) | Efficient-NeRF2NeRF, unofficial | Reading only |
| [EricLee0224/awesome-nerf-editing](https://github.com/EricLee0224/awesome-nerf-editing) (507 ★) | Paper list on radiance field editing | To extend the related work |

**Common pattern:** all these repositories are pinned to nerfstudio 1.0, torch 2.0 or 2.1, CUDA 11.8 and Python 3.8.
This supports [003](decisions/003-own-nerf.md): we read their code for ideas, we do not build on it.

## 5. Availability checks

- `timbrooks/instruct-pix2pix` on Hugging Face: available (HTTP 200 on 2026-12-10).
- `runwayml/stable-diffusion-v1-5`: removed (according to the GaussCtrl note). We must not depend on it. IN2N only uses it for a constant and takes its DDIM scheduler from `CompVis/stable-diffusion-v1-4`.
