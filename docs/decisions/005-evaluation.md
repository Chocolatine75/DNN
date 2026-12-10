# 005 — Evaluation protocol: a multi-axis profile rather than a single CLIP score

Status: Accepted
Date: 2026-12-10

## Context
3D editing papers mostly report CLIP scores and a user study.
EditBench3D (2026) shows that prompt fidelity is barely correlated with consistency (Spearman 0.05) or with preservation (0.24).
A single score therefore hides the essential ([related work §5](../related-work.md)).

## Decision: four axes, each with precise metrics

| Axis | Question | Metric |
|---|---|---|
| **Reconstruction** | Is our original NeRF good? | PSNR, SSIM and LPIPS on held-out views (one in 8, the LLFF convention) |
| **Fidelity** | Did the requested edit happen? | CLIP Text-Image Direction Similarity (computed as in IN2N), plus CLIP similarity with the target text |
| **Consistency** | Is the edit the same from one view to another? | (a) CLIP Direction Consistency between neighbouring views (IN2N); (b) **reprojection error**: warp view k+1 into view k using depth and poses, handle occlusions, measure L1 and LPIPS on valid pixels; (c) **MEt3R** as a measure independent of our geometry |
| **Preservation** | Are the geometry and the rest of the scene intact? | Depth difference between the original and edited NeRF, normalized by the median. If an object mask is available: change of pixels outside the object (locality). |

Every method (A, B, ablations, C) is evaluated on **the same evaluation cameras**, chosen before running the methods, and with **the same prompts**.
For each edit we fix two captions in advance, one for the original scene and one for the edited scene, used by the CLIP direction metrics.

## Why these choices
- **Reprojection error and MEt3R together**: the reprojection error uses our NeRF's depth, so it could favour our own method. MEt3R estimates geometry independently with DUSt3R. If both agree, the result is solid.
- **Baseline A is measured on the same scale**: its 2D-edited images are warped using the original NeRF depth. This gives a **number for 2D inconsistency**, which we compare with B. It is the central result of the project.
- **Depth-based preservation** directly answers the "while keeping spatial consistency" of the assignment.

## Rigour
- Several seeds per configuration (at least 3): we report mean and standard deviation, not the best run.
- Several scenes and several prompts. We show failures, with a "failure cases" section in the report.
- A **no-edit control** ("change nothing" prompt) gives the floor for the consistency and preservation metrics.

## Consequences
- MEt3R adds DUSt3R and DINO as dependencies, so it runs on GPU. The other metrics also run on the Mac.
- The user study is optional, for the end, among classmates: forced choice between two results on pairs of videos.
