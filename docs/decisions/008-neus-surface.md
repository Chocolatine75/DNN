# 008 — NeuS-style surface for the object, NeRF for the background

Status: Proposed (bonus, after M6)
Date: 2026-12-10

## Context
The mesh extracted from our NeRF ([007](007-mesh-export.md)) is bumpy, keeps table fragments and blurs the label.
A NeRF learns a soft density, not a surface: expected depth averages along the ray, so the surface comes out noisy.

## Options
1. **Improve the NeRF export**: median depth instead of expected depth, texture baking from the photos. Cheap, limited gain.
2. **NeuS-style hybrid**: a signed distance field (SDF) for the object inside a bounding sphere, converted to density with NeuS's logistic formulation, and our existing NeRF for the background outside the sphere (the NeRF++ background of the original NeuS paper). Eikonal loss keeps the SDF a true distance. Mesh by marching cubes on the SDF zero level set.
3. 2D Gaussian Splatting: strong surfaces, but a different representation from the rest of the project.

## Decision
Option 2, as a bonus after the core results (M3–M6).

## Why
- The surface exists in the model, so the mesh is clean by construction instead of reconstructed from noisy points.
- It reuses our hash grid, sampler, contraction and training loop: only the foreground field changes (SDF instead of density).
- Normals from **numerical gradients** (finite differences), as recommended by Neuralangelo for hash grids, instead of second-order autograd.
- It enables an experiment on the assignment's core requirement: **freeze the geometry and edit appearance only**. Geometry is then preserved by construction, and can be compared with free NeRF editing on the preservation metric ([005](005-evaluation.md)).

## Consequences
- A second representation to implement and debug, estimated at 3 to 5 days. NeuS needs care: sphere initialization of the SDF, schedule of the surface sharpness, curvature or eikonal weights.
- The editing pipeline must stay representation-agnostic (render, depth, train step), so both models can be edited the same way.
- Sources to read before starting: NeuS (Wang et al., NeurIPS 2021), Neuralangelo (Li et al., CVPR 2023), NeuS2 / Instant-NSR for hash-grid SDFs.
