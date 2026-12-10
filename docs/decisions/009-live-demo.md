# 009 — Live demo: video filmed at the start of the defense, edited 3D object by the end

Status: Accepted
Date: 2026-12-10

## Context
A NeRF is a per-scene optimization: every new video needs a new training. With the 2023 reference method (Instruct-NeRF2NeRF) the full pipeline takes hours, so the demo would be pre-recorded.
2026 work shows two ways to go faster ([related work §7](../related-work.md)):
- **feed-forward** models (AnySplat, Edit3r, VGGT-Edit, Steer3D) reconstruct and edit in seconds, but they output Gaussian splats, are someone else's pretrained model, and some take only two views;
- **fast per-scene optimization** (DGE 5 min, View Matters 4 min, 100Editor minute-scale) edits a few keyframes jointly with a multi-view-aware editor, then fits the 3D in minutes.

## Decision
Target a **live pipeline under 10 minutes** on a rented GPU: film the object at the start of the talk, run the pipeline while presenting, show the edited object at the end.

| Step | Budget | How |
|---|---|---|
| Upload | < 1 min | direct upload |
| Frames + poses | < 1 min | COLMAP; VGGT fallback |
| NeRF | 2–3 min | early stopping on held-out PSNR (it plateaus by 5k steps today), further speed work |
| Edit | 3–4 min | keyframes edited jointly by a DiT editor (FLUX.1 Kontext or Qwen-Image-Edit), then a short NeRF fit |
| Live viewer | throughout | browser viewer streaming renders while training and editing |

## Why
- It stays a NeRF project that we understand end to end, while using 2026 ideas for speed.
- "From 3 hours (IN2N) to ~5 minutes at equal or better consistency" is measurable: time becomes a fifth evaluation axis next to [005](005-evaluation.md).
- A live result is far more convincing than a pre-recorded video.

## Consequences
- J7 becomes "fast consistent editing", option C2/C3 of [004](004-editing-method.md); IN2N stays the slow reference in every table.
- Needs a browser viewer (e.g. viser) and a one-command pipeline.
- Risk: network, COLMAP failure on a rushed capture, GPU availability. Mitigation: rehearsals in the room, a reserved GPU, and a recorded backup demo.
- Feed-forward methods are cited and, if their code is available, run once as an external speed/quality reference.
