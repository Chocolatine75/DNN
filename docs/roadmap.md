# Roadmap

Each milestone has a **checkable exit criterion**. We do not move on until it is met.

| # | Milestone | Exit criterion |
|---|---|---|
| M0 | Documentation and initial decisions | This `docs/` folder exists, with decisions 001 to 007 reviewed by the team |
| M1 | Data: video → frames → poses → `transforms.json` | A real phone video gives poses. Cameras and the 3D point cloud are checked visually. |
| M2 | Our NeRF | PSNR rises steadily on a real capture; on a public scene, PSNR is in the range published for nerfacto |
| M3 | Baseline A (per-frame editing) | Video of the NeRF trained on independently edited images, with visible blur and artifacts |
| M4 | IN2N (B) | Visible and consistent edit on at least 2 scenes and 2 prompts |
| M5 | Evaluation | The four-axis metrics run on A and B; first A vs B table |
| M6 | Ablations | Appearance embedding, t range, LPIPS, k, edit order: at least 3 seeds each |
| M7 | Improvement (C1, C2 or C3) | Chosen after M4 and M5, implemented and measured against B |
| Bonus | 3D object export (.glb/.ply mesh), original and edited | The mesh of the object alone (no table, no background) opens in Blender or a web viewer, with its colors. Capped at half a day; dropped if time runs short at the end. |
| Bonus 2 | NeuS-style surface for the object + NeRF background ([008](decisions/008-neus-surface.md)) | Clean mesh by marching cubes on the SDF; experiment "geometry frozen, appearance edited" measured on the preservation axis |
| M8 | Defense (oral) | ~15 min slide deck built around the side-by-side orbit videos and one four-axis results table; recorded pipeline demo (training is hours long) with the mesh shown live in Blender; Q&A sheet with the expected questions and answers; short written report only if requested |

Status on 2026-12-10: M1 done (tube video: 125/150 frames registered). M2 done on the tube (test PSNR 26.5, SSIM 0.905, LPIPS 0.124); still to validate on a public scene. Next: M3 (per-frame baseline) and M4 (IN2N).
