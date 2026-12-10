# 003 — Writing our own nerfacto-style NeRF instead of using nerfstudio

Status: Accepted
Date: 2026-12-10

## Context
We need a NeRF that reconstructs a real capture taken around an object (unbounded scene, varying exposure), fast enough to run tens of thousands of editing iterations.
The course provides a NeRF tutorial we can extend.

## Options
1. **nerfstudio / nerfacto** as is, with the `in2n` extension.
   - For: it is what the IN2N paper uses, and it is fast thanks to tiny-cuda-nn.
   - Against: dormant project (last release 2024-11, last commit 2025-07), pinned to torch 2.1.2 and CUDA 11.8, painful on 2026 GPUs. A black box during the defense. Does not run on a Mac.
2. **The tutorial NeRF** (MLP + positional encoding): too slow and not built for unbounded scenes. Hours per scene, and that is what gives blurry results.
3. **Our NeRF in pure PyTorch, reusing nerfacto's ideas**:
   - multiresolution hash grid (Instant-NGP);
   - scene contraction and proposal sampler with its losses (Mip-NeRF 360);
   - per-image appearance embedding;
   - if `tinycudann` is available on the GPU, use it for speed, otherwise stay in pure PyTorch.
4. **3D Gaussian Splatting** (gsplat): the dominant direction since 2024, faster, better at editing (EditBench3D measures +0.16 fidelity for 3DGS editors). But the assignment and the course are about NeRFs.

## Decision
Option 3. 3DGS is listed as future work, and possibly as a final comparison if time allows.

## Why
- **For the defense**: the professor is a researcher. We must be able to explain every loss term and every sampling choice. Writing the code is how we master them.
- **For editing**: we need fine control over the NeRF (freezing the appearance embedding, rendering depth, patch sampling for LPIPS). This is simpler in our code than inside nerfstudio's abstractions.
- **In practice**: pure PyTorch runs on the Mac's MPS for small tests, and on any NVIDIA GPU without compiling CUDA.
- **For quality**: nerfacto's ingredients are precisely what makes the difference on real captures. We do not lose the reference quality, we reproduce it.

## Consequences
- More code to write and debug: an **end-to-end test** is needed before trusting any real capture.
- The pure-PyTorch hash grid is slower than tiny-cuda-nn. After two profiling fixes, one step takes 0.08 s on an H100, see the [journal](../journal.md).
- Validation: compare our PSNR on a public scene with nerfacto's published numbers. If we are far off, there is a bug before we even talk about editing.
- **Pose refinement**: IN2N, through nerfacto, optimizes an SO(3)×R³ correction per camera during training (see [existing-code.md](../existing-code.md)). COLMAP poses from a phone video are never perfect. We add it, and we measure its effect on PSNR.
- Watch point for editing: **the appearance embedding can absorb inconsistencies between views**. Each image could keep "its own" version of the edit in its embedding, which would hide the inconsistency instead of resolving it. → Ablation planned in [004](004-editing-method.md).
