# 001 — Extracting frames from the video

Status: Accepted
Date: 2026-12-10

## Context
A 30 fps phone video gives thousands of highly redundant frames, many of them blurred by motion.
COLMAP and the NeRF want about 100 to 300 sharp frames that cover the object well.

## Options
1. **One frame every k frames**: simple, but keeps blurry frames.
2. **Sharpest frame of each window**: split the video into N windows and keep the frame with the highest variance of the Laplacian, a classic sharpness measure.
3. Selection by overlap between frames (optical flow): finer, more complex.

## Decision
Option 2, with N ≈ 150 by default. The longest side is capped at 1600 px.

## Why
Motion blur is the first cause of COLMAP failures and blurry NeRFs on phone captures.
Option 2 fixes it at negligible cost, while keeping uniform coverage in time, hence in space when walking around the object.

## Consequences
- We keep the **temporal order** of the frames. It is used by sequential matching ([002](002-colmap-poses.md)), smooth render paths, and consistency metrics between neighbouring views ([005](005-evaluation.md)).
- Measured on the first capture: median sharpness 211 for selected frames vs 157 for uniform sampling (+35%), see the [journal](../journal.md).
