# 006 — Where we compute

Status: Accepted
Date: 2026-12-10

## Context
- Mac M5 with 32 GB: no CUDA, MPS only.
- Available: **Verda** (about €350 of credit), **Colab** and **Kaggle** (free T4 or P100, with a weekly hour cap).
- More than a month of project.

## Decision
| Use | Machine |
|---|---|
| Writing code, unit tests, COLMAP, short trainings, rendering videos and exports | **Mac** |
| Debugging on real scenes, short sessions | **Kaggle / Colab** |
| Full trainings, IN2N edits, multi-seed ablations, MEt3R, possibly C3 (DiT editor) | **Verda**, A100 or H100 |

## Why
- Verda credit is the scarce resource: we only spend it on code already validated elsewhere.
- The pure-PyTorch code ([003](003-own-nerf.md)) is the same everywhere: no Mac-specific version.

## Verda prices on 2026-12-10 (via Keenable and the Verda API; they change every week)
| GPU | On demand | Spot (about half price, can be interrupted) |
|---|---|---|
| H100 SXM5 80 GB | about $5.6/h | about $2.8/h |
| A100 SXM4 80 GB | about $2.6/h | about $1.3/h |

Sources: [gpucompare](https://gpucompare.com/providers/verda), [bestneoclouds](https://bestneoclouds.com/providers/verda), Verda API.

**Default choice: A100 80 GB.** Measured on an H100: at 4,096 rays per step our code is bound by kernel launches, not by the GPU (4× more rays cost only 1.5× more time). An H100 would cost twice as much without being twice as fast.
We take an H100 only if a measurement shows a speed-up larger than the price ratio, or to run FLUX Kontext (option C3).
Spot instances suit long ablation series, provided checkpoints are saved regularly.

## Consequences
- Measured cost: a full 30,000-step reconstruction takes 36 min on an H100 (≈ $3.4).
- A setup script for a fresh GPU machine: `scripts/setup_gpu.sh`.
- **Always delete the Verda instance** after a run, and save checkpoints and results off the instance.
