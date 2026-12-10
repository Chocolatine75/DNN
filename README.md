# Text-guided 3D editing from a phone video

From a short video of an object to a 3D scene (NeRF) whose texture or style can be changed with a text instruction, while staying consistent across viewpoints.

```
video ──► sharp frames ──► camera poses (COLMAP) ──► NeRF ──► text-guided editing ──► renders, metrics, mesh
```

Design choices and experiment notes live in [`docs/`](docs/README.md).

## Setup

```bash
uv sync
uv run pytest -q tests
```

On a fresh GPU machine: `bash scripts/setup_gpu.sh`.

## Usage

```bash
uv run python -c "from nerfedit.data.frames import extract_frames; extract_frames('video.mp4', 'data/scene')"
uv run python -m nerfedit.data.sfm data/scene
uv run python -m nerfedit.train --data data/scene/transforms.json --out runs/scene --steps 15000
uv run python -m nerfedit.render --ckpt runs/scene/ckpt.pt --out runs/scene/orbit.mp4
uv run python -m nerfedit.export_mesh --ckpt runs/scene/ckpt.pt --out runs/scene/mesh
```

## Status

| Milestone | State |
|---|---|
| Video → frames → poses | done |
| NeRF reconstruction | done (tube capture: test PSNR 26.5, SSIM 0.905, LPIPS 0.124) |
| Per-frame editing baseline | to do |
| Instruct-NeRF2NeRF editing | to do |
| Multi-axis evaluation and ablations | to do |

See [`docs/roadmap.md`](docs/roadmap.md).
