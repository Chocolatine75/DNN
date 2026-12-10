<div align="center">

# 🎨 Video → NeRF → *"make it look like a Van Gogh painting"*

**Text-guided 3D editing of a real object filmed with a phone, consistent from every viewpoint.**

![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-pure%2C%20no%20CUDA%20extensions-EE4C2C?logo=pytorch&logoColor=white)
![Diffusers](https://img.shields.io/badge/🤗%20diffusers-InstructPix2Pix-FFD21E)
![COLMAP](https://img.shields.io/badge/poses-COLMAP-5C6BC0)
![Runs on](https://img.shields.io/badge/runs%20on-Apple%20Silicon%20%7C%20CUDA-success)

</div>

---

## The problem in one picture

A diffusion editor works one image at a time. Ask it to paint the same object in Van Gogh's style from four viewpoints, and you get **four different paintings**:

<div align="center">
<img src="docs/assets/vangogh_2d.jpg" width="560">

<sub>Row 1: four frames of the input video. Rows 2–3: each frame edited independently by InstructPix2Pix (two seeds). One view gets a starry sky, the others do not, and the same view changes from seed to seed.</sub>
</div>

Train a 3D model on these images and it has to reconcile contradictions: blur, floaters, flicker.
**This project lifts the edit into 3D so that there is one object, one painting, seen from everywhere.**

## How it works

```mermaid
flowchart LR
    V[📱 phone video] --> F[sharpest frames]
    F --> C[COLMAP poses]
    C --> N[NeRF<br/>hash grid · proposal sampling]
    N --> E{text-guided editing}
    P["💬 'make it look like<br/>a Van Gogh painting'"] --> E
    E -->|baseline| A[edit every frame once<br/>then train]
    E -->|ours| B[iterative dataset update<br/>edit renders while training]
    A --> M[📊 fidelity · consistency · preservation]
    B --> M
    B --> O[🎬 orbit videos · 🧊 mesh for Blender]
```

| Stage | What we do | Why |
|---|---|---|
| **Frames** | Keep the sharpest frame of each window (variance of the Laplacian) | Motion blur is the first cause of failure on phone captures. **+35% median sharpness** vs uniform sampling. |
| **Poses** | COLMAP via `pycolmap`, sequential matching | Reproducible reference used by every 3D editing paper |
| **NeRF** | Our own nerfacto-style model in **pure PyTorch**: multiresolution hash grid, scene contraction, proposal networks, per-image appearance, pose refinement | Understand every line, run on a Mac *and* on any NVIDIA GPU, no pinned CUDA stack |
| **Editing** | InstructPix2Pix with explicit DDIM timesteps, in two modes: per-frame baseline and Instruct-NeRF2NeRF iterative dataset update | The baseline measures the problem; IN2N is the reference method |
| **Evaluation** | Four axes measured separately: reconstruction, prompt fidelity, multi-view consistency, geometry preservation | Prompt fidelity is barely correlated with consistency ([EditBench3D, 2026](https://arxiv.org/html/2609.14899)): one CLIP score hides the essential |

## Results so far

### 1. Reconstruction from a 17-second WhatsApp video

<div align="center">
<img src="docs/assets/reconstruction.jpg" width="640">

<sub>Held-out view, never seen in training. Left: real photo. Middle: our NeRF. Right: predicted depth (red = near).</sub>
</div>

| Held-out views | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Training |
|---|---|---|---|---|
| 16 views, 1 in 8 | **26.5 dB** | **0.905** | **0.124** | 36 min on one H100 |

### 2. A 3D object you can open in Blender

<div align="center">
<img src="docs/assets/mesh_blender_viewport.jpg" width="300">

<sub>Mesh extracted from the NeRF (rendered depth → point cloud → Poisson), with vertex colors.</sub>
</div>

Recognizable, but bumpy: a NeRF learns a soft density, not a surface. Planned fix: a NeuS-style signed distance field for the object ([decision 008](docs/decisions/008-neus-surface.md)).

### 3. Van Gogh in 3D

🚧 Per-frame baseline vs Instruct-NeRF2NeRF: training in progress. Orbit videos and the consistency table land here next.

## Engineering notes worth reading

- **×12 training speed-up from two lines.** Profiling showed 88% of the step time in the backward of `prod()` over the 3 trilinear weights (a scan kernel on a size-3 dimension), then 75% of the remainder in the sort-based backward of `table[idx]`. Explicit products and an `index_add_` backward took a step from 0.97 s to 0.08 s. [Journal](docs/journal.md)
- **Finding "up" in a handheld capture.** The mean camera up vector is biased by ~30° when you film looking down. Assuming the phone is held without roll (camera right vectors are horizontal) gives a well-conditioned estimate with 5° residual.
- **Failure cases are kept, not hidden.** Starting from a partially noised render, InstructPix2Pix sometimes paints *Van Gogh's face* on the tube, the "multi-face" failure noted in the IN2N paper:

<div align="center"><img src="docs/assets/face_artifact.jpg" width="420"><br><sub>Original · edited training target · current NeRF render</sub></div>

## Quick start

```bash
uv sync
uv run pytest -q tests
```

```bash
# 1. video → frames → poses
uv run python -c "from nerfedit.data.frames import extract_frames; extract_frames('video.mp4', 'data/scene')"
uv run python -m nerfedit.data.sfm data/scene

# 2. reconstruct
uv run python -m nerfedit.train --data data/scene/transforms.json --out runs/scene --steps 15000

# 3. try the prompt in 2D first
uv run python -m nerfedit.edit.preview --data data/scene/transforms.json --prompt "make it look like a Van Gogh painting" --out runs/preview.jpg

# 4. edit in 3D (ours) or per frame (baseline)
uv run python -m nerfedit.edit.in2n --ckpt runs/scene/ckpt.pt --out runs/scene_vangogh --prompt "make it look like a Van Gogh painting"
uv run python -m nerfedit.edit.in2n --ckpt runs/scene/ckpt.pt --out runs/scene_vangogh_pf --prompt "make it look like a Van Gogh painting" --mode perframe

# 5. look at it
uv run python -m nerfedit.render --ckpt runs/scene_vangogh/ckpt.pt --out runs/scene_vangogh/orbit.mp4
uv run python -m nerfedit.export_mesh --ckpt runs/scene_vangogh/ckpt.pt --out runs/scene_vangogh/mesh
/Applications/Blender.app/Contents/MacOS/Blender -b --python scripts/make_blend.py -- runs/scene_vangogh/mesh/object_mesh.glb runs/scene_vangogh/mesh/scene.blend
```

On a fresh GPU machine: `bash scripts/setup_gpu.sh`. Filming tips: [docs/capture.md](docs/capture.md).

## Repository map

```
src/nerfedit/
├── data/        frames.py · sfm.py · dataset.py      video → frames → poses → rays
├── nerf/        encoding.py · field.py · sampling.py · model.py
├── edit/        ip2p.py · in2n.py · preview.py       InstructPix2Pix, IDU loop, 2D preview
├── train.py     reconstruction + evaluation
├── render.py    orbit videos
└── export_mesh.py
docs/            decisions, journal, related work, roadmap
```

## Every choice is written down

| | |
|---|---|
| 🧭 [Overview](docs/00-overview.md) | the question the project answers |
| 📚 [Related work](docs/related-work.md) · [Existing code](docs/existing-code.md) | what exists, what we reuse, what we do better |
| ⚖️ [Decisions](docs/decisions/) | one file per choice: context, options, decision, consequences |
| 🧪 [Journal](docs/journal.md) | every experiment, failed ones included |
| 🗺️ [Roadmap](docs/roadmap.md) | milestones and exit criteria |

## Roadmap

- [x] Video → frames → COLMAP poses
- [x] Pure-PyTorch nerfacto-style NeRF (26.5 dB on held-out views)
- [x] Orbit rendering and mesh export to Blender
- [x] InstructPix2Pix editor and 2D prompt preview
- [ ] Per-frame baseline vs Instruct-NeRF2NeRF on the Van Gogh prompt
- [ ] Four-axis evaluation: CLIP direction, reprojection error, MEt3R, depth preservation
- [ ] Ablations over 3 seeds: frozen appearance, noise range, LPIPS, edit order
- [ ] Targeted improvement: depth-guided edits, joint multi-view editing, or a DiT editor
- [ ] Bonus: NeuS-style surface for clean meshes

## References

Instruct-NeRF2NeRF (Haque et al., ICCV 2023) · InstructPix2Pix (Brooks et al., CVPR 2023) · Instant-NGP (Müller et al., SIGGRAPH 2022) · Mip-NeRF 360 (Barron et al., CVPR 2022) · nerfstudio (Tancik et al., SIGGRAPH 2023) · NeuS (Wang et al., NeurIPS 2021) · MEt3R (Asim et al., CVPR 2025) · EditBench3D (2026). Full notes in [docs/related-work.md](docs/related-work.md).
