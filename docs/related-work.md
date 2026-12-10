# Related work

Reading notes, search done with Keenable on 2026-12-10.
Every link must be checked before it is cited in the report.

## 1. The reference method: Instruct-NeRF2NeRF (IN2N, ICCV 2023)

Sources: [paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Haque_Instruct-NeRF2NeRF_Editing_3D_Scenes_with_Instructions_ICCV_2023_paper.pdf), [nerfstudio docs](https://docs.nerf.studio/en/latest/nerfology/methods/in2n.html)

**Iterative Dataset Update (IDU):**
1. Render the scene from the viewpoint of a training image.
2. Add noise to this render at a timestep t drawn in [t_min, t_max] = [0.02, 0.98].
3. InstructPix2Pix denoises the render in **20 steps**, conditioned on **the original unedited image** and on the text instruction.
4. The edited image replaces the original one in the dataset.
5. The NeRF keeps training on rays drawn from the **whole** dataset, so a mix of edited and not-yet-edited images.

Default guidance: s_T = 7.5 for text and s_I = 1.5 for the image. These two values set the edit strength; the paper uses values hand-tuned per scene.
NeRF backbone: **nerfacto**.

**Why it converges:** each edit starts from the *current* NeRF render, which is already an average of the previous edits.
The edits therefore end up agreeing on a single consistent version.
The docs present IDU as a variant of Score Distillation Sampling (SDS, the DreamFusion method).

**Known limits** (this is where we can contribute):
- **Slow**: many edit and training cycles are needed ([ViCA-NeRF](https://arxiv.org/html/2402.00864v1), [DATENeRF](https://arxiv.org/html/2404.04526)).
- **Blur**: averaging inconsistent edits wipes out high frequencies. ViCA-NeRF shows that InstructPix2Pix itself smooths its input ([ViCA-NeRF supplementary](https://arxiv.org/html/2402.00864v1)).
- **No large spatial edits**, and a risk of "double faces" when adding objects (IN2N paper).

## 2. How later work makes editing consistent

| Family | Idea | Examples |
|---|---|---|
| Depth and reprojection | Use the NeRF geometry to carry an edit from one view to the others | ViCA-NeRF, DATENeRF |
| Attention shared across views | Edit several views together by sharing attention, as in video editing | DGE (ECCV 2024), GaussCtrl, VcEdit |
| Consistency in noise or latents | Force the predicted noise or the latents to be geometrically consistent | SyncNoise, Efficient-NeRF2NeRF |
| Move to 3DGS | Explicit representation: region selection, local edits, fast rendering | GaussianEditor, EditSplat (CVPR 2025) |

- **DGE** ([arXiv 2404.18929](https://arxiv.org/pdf/2404.18929)): order the rendered views like a video, edit key views **together** with spatio-temporal attention, then **inject** their features into the other views through correspondences guided by the epipolar constraint. The 3D is then optimized directly, without an IDU loop.
- **Efficient-NeRF2NeRF**: enforces consistency on the latents using optical flow. According to SyncNoise this causes blur, because the enforced consistency averages the latents ([SyncNoise](https://arxiv.org/html/2406.17396)).
- **EditSplat**, comparing with IN2N, ViCA-NeRF and WatchYourSteps, finds NeRF methods less faithful to the prompt and blurrier ([CVPR 2025 supplementary](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Lee_EditSplat_Multi-View_Fusion_CVPR_2025_supplemental.pdf)).

## 3. Recent 2D editors

InstructPix2Pix (2023, U-Net) is still the standard editor in 3D editing papers.
DiT-based editors such as **FLUX.1 Kontext** and **Qwen-Image-Edit** are clearly better.
Their transformer also takes **several images at once with global attention**, which makes them a natural fit for multi-view editing ([Edit in 2D, Verify in 3D, 2026](https://arxiv.org/html/2603.03143)).
They are heavy, though: FLUX.1 Kontext has 12 billion parameters. Feasible on an 80 GB A100 or H100, not on a T4.
→ Candidate improvement, see [decisions/004](decisions/004-editing-method.md).

## 4. Camera poses

- **COLMAP** remains the reproducible reference.
- Feed-forward models (**VGGT**, MASt3R-SfM, π3) are getting close to COLMAP quality. VGGT-X closes much of the gap for novel-view synthesis ([arXiv 2509.25191](https://arxiv.org/html/2509.25191v2)), and LoopMap (Meta, December 2026) gets within 0.3 dB of COLMAP on Mip-NeRF 360 ([PDF](https://facebookresearch.github.io/loopmap/assets/loopmap.pdf)).
- Conclusion: COLMAP by default, VGGT as a fallback, see [decisions/002](decisions/002-colmap-poses.md).

## 5. Evaluation: what papers do, and what we should do

- **Standard practice**: *CLIP Text-Image Direction Similarity* and *CLIP Direction Consistency* (introduced by IN2N), plus a user study.
  - Direction formula: ΔI = E_I(I_edit) − E_I(I_source), ΔT = E_T(t_edit) − E_T(t_source), score = cos(ΔI, ΔT) ([2603.03143](https://arxiv.org/html/2603.03143)).
- **MEt3R** (CVPR 2025, [arXiv 2501.06336](https://arxiv.org/html/2501.06336v1)) measures multi-view consistency **without knowing the geometry**:
  - DUSt3R reconstructs the image pair, DINO+FeatUp features from one view are projected into the other, and cosine similarity is measured;
  - MEt3R = 1 − mean of the two similarities, in [0, 2], lower is better;
  - used by CoreEditor and 100Editor (CVPR 2026).
- **EditBench3D** ([arXiv 2609.14899](https://arxiv.org/html/2609.14899)): semantic fidelity is **barely correlated** with the other properties (Spearman 0.05 with consistency, 0.24 with preservation).
  Results should therefore be reported as a **multi-axis profile**: fidelity, locality, consistency, preservation.
  This is the core argument of our evaluation protocol, see [decisions/005](decisions/005-evaluation.md).

## 6. Software ecosystem

- **nerfstudio**: last release v1.1.5 on 2024-11-11, last commit on main on 2025-07-29. It is pinned to torch 2.1.2 and CUDA 11.8 ([hivebook](https://hivebook.wiki/wiki/nerfstudio-unified-framework-for-nerf-and-gaussian-splatting)).
  The team's activity has moved to **gsplat**. → A reason not to depend on it, see [decisions/003](decisions/003-own-nerf.md).
- **nerfacto**, nerfstudio's reference model: hash grid, proposal sampler with 2 passes of (256, 96) samples then 48 NeRF samples, scene contraction, per-image appearance embedding with the mean used at inference ([docs](https://docs.nerf.studio/en/latest/nerfology/methods/nerfacto.html), [code](https://raw.githubusercontent.com/nerfstudio-project/nerfstudio/main/nerfstudio/models/nerfacto.py)).

## 7. 2025–2026: fast and feed-forward editing (search of 2026-12-10)

Numbers below are the papers' own claims; code availability not yet checked.

| Method | Family | Input | Claimed time | Note |
|---|---|---|---|---|
| [AnySplat](https://3dgaussiansplattingcourse.com/anysplat-explained.html) | feed-forward reconstruction (3DGS) | unposed photos | 1.4 s for 32 views | matches per-scene 3DGS at 32–48 views; as an init + ~1k steps (~2 min) it beats both |
| [Edit3r](https://arxiv.org/pdf/2512.25071) (ECCV 2026) | feed-forward reconstruct + edit (3DGS) | 2 unposed views | 0.51 s per view vs 325–585 s for optimization baselines | only two views |
| [VGGT-Edit](https://arxiv.org/pdf/2605.15186) (2026) | feed-forward native 3D editing | multi-view | ~5 s per scene | 2–120× faster than 2D-lifting methods |
| [Steer3D](https://arxiv.org/html/2512.13678) (2025) | feed-forward text-steerable image-to-3D | image | 11.8 s | object-level |
| [JointEdit3D](https://arxiv.org/pdf/2606.13345) (2026) | feed-forward, RGB-geometry latent inpainting | video + one edited frame | — | edits appearance and geometry together |
| [View Matters](https://doi.org/10.48550/arxiv.2610.08179) (Oct 2026) | keyframe-guided optimization (3DGS) | posed views | 4 min | reports IN2N 28 min, DGE 5 min, EditSplat 7 min; best CLIP direction (0.256) |
| [100Editor](https://openaccess.thecvf.com/content/CVPR2026F/papers/Wu_100Editor_100_Views_per_Batch_and_Minute-Scale_View-Consistent_3D_Editing_CVPRF_2026_paper.pdf) (CVPR 2026) | batched multi-view editing | 100+ views per batch | minute-scale | uses MEt3R for consistency |
| [NaviCraft](https://arxiv.org/abs/2612.14469) (Dec 2026) | editing in a native 3D latent space | unposed views | — | very recent |

Takeaway: the field has moved from per-step dataset updates (IN2N, hours) to **keyframe or batched multi-view editing followed by a short fit** (minutes), and to **feed-forward models** (seconds). Our live demo targets the second regime with a NeRF we built ([decision 009](decisions/009-live-demo.md)).
