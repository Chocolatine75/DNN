# 007 — Exporting a 3D object (mesh) in addition to renders

Status: Accepted as a bonus (2026-12-10): done after M7 if time allows, dropped otherwise
Date: 2026-12-10

## Context
A NeRF is an **implicit** 3D scene: a network that gives density and color at every point in space. It can be rendered from any viewpoint, but it is not a file one opens in Blender or 3D-prints.
For the demo, "video → 3D object" speaks louder than a video of renders.

## Options
1. **Marching cubes on the density**: simple. But the surface is noisy, because NeRF density is not a real surface, and poorly seen or shiny areas leave holes or "clouds".
2. **Point cloud from rendered depth, then Poisson reconstruction** (what `ns-export poisson` does in nerfstudio): render depth and color from the training views, lift to 3D, keep the object, then reconstruct a closed surface. Cleaner than option 1.
3. Change representation (NeuS or 2DGS, designed for surfaces): better geometry, but off topic and more work.

## Decision
Option 2. The object is isolated with a crop around the origin, since the scene is centered on the point all cameras look at ([002](002-colmap-poses.md)), and the table plane is removed with RANSAC.
Export as `.ply` and `.glb` (per-vertex colors), **for the original and the edited object**.

## Consequences
- Extra dependency: Open3D (Poisson, clustering).
- Mesh quality depends on coverage: with the current video, which has no frames of the back, the mesh will have a hole behind. One more reason to refilm.
- The mesh is a **visual deliverable**, not the main metric: evaluation stays on the renders ([005](005-evaluation.md)).
