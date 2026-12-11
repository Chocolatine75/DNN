# Experiment journal

One entry per experiment, failed ones included.

```
## YYYY-MM-DD — short title
Machine:      Mac / Kaggle / Verda (GPU)
Command:      ...
Setup:        scene, prompt, seed, changed parameters
Result:       numbers + path to the renders
Conclusion:   what we learn, and which decision it confirms or challenges
```

## 2026-12-10 — Environment setup
Machine:     Mac M5, 32 GB
Result:      Python 3.12 project managed by uv. torch, diffusers, pycolmap 4.2.1, lpips and open-clip installed.
Conclusion:  `import pycolmap` in the same process as `import torch` crashes Python (`OMP: Error #15`, two copies of libomp).
             → SfM runs in a separate process (decision [002](decisions/002-colmap-poses.md)).

## 2026-12-10 — First M1 run on a real video (cream tube)
Machine:     Mac M5
Command:     `extract_frames(video, data/tube, 150)` then `python -m nerfedit.data.sfm data/tube`
Setup:       17.4 s WhatsApp video, 522 frames, 576×1024, about 1 Mbit/s; SIFT; sequential matching (overlap 20, quadratic); one OPENCV camera
Result:      - median sharpness (variance of the Laplacian): selected frames 211, uniform sampling 157 (+35%)
             - COLMAP: **125/150 frames registered**, 7,123 3D points, reprojection error 0.54 px, mean track length 6.4, in 25 s on CPU
             - lost frames: 93 to 117 (the whole **back** of the object), plus 9, 144 and 147; a second model with only 2 frames
Conclusion:  - Sharp-frame selection works (decision 001 confirmed).
             - The lost frames combine three problems: camera too close, object cut at the frame edge, plain table with no texture. SIFT has nothing to hold on to.
             - The 360° loop is not closed: the NeRF will have **no view of the back**. → Refilm (see capture.md).
             - The M1 pipeline works end to end on a real capture.

## 2026-12-10 — M2: first training on the Mac (small preset, 3,000 steps)
Machine:     Mac M5 (MPS)
Result:      0.43 s/step (small) and 0.85 s/step (full). After 1,000 steps: PSNR 30.0 on training views, **24.2 on held-out views**, SSIM 0.86. The RGB render is faithful.
Conclusion:  The NeRF converges, no fundamental bug. The depth map was unreadable (depth colored linearly, crushed by the far background) → we now color **inverse depth**.

## 2026-12-10 — M2: performance on H100 (Verda, 1H100.80S.30V, ~$5.6/h)
Machine:     H100 SXM5 80 GB, torch 2.15 + CUDA 13.2
Result:      First run: **0.97 s/step, as slow as the Mac**. The profiler shows two culprits:
             1. `wc.prod(-1)` (product of the 3 trilinear weights): its backward goes through `cumprod`, a scan kernel that is very slow on a size-3 dimension → **88% of the time**. Replaced by `wc[...,0]*wc[...,1]*wc[...,2]` → 0.135 s/step.
             2. The backward of `table[idx]` goes through `index_put_` with accumulation (sort-based) → 75% of the remaining time. Replaced by an autograd function that uses `index_add_` (atomic accumulation) → **0.080 s/step**.
             Total gain: ×12. 30,000 steps ≈ 40 min with 4,096 rays; 16,384 rays cost only 0.122 s/step (the GPU is underused at 4,096 rays, speed is bound by kernel launches).
Conclusion:  - At 4,096 rays the CPU launching kernels is the bottleneck, not the GPU → **an A100 should be almost as fast for half the price** (to be measured).
             - These two traps are a good "measure before optimizing" story for the report.

## 2026-12-10 — M2: full training of the tube on H100
Machine:     H100 SXM5 (Verda), instance deleted right after. Cost ≈ $4.7 (balance from $478.6 to $474.0).
Command:     `python -m nerfedit.train --data data/tube/transforms.json --out runs/tube_h100_full --steps 30000`
Setup:       full preset, 4,096 rays, pose refinement on, seed 0, 109 training views and 16 held-out views (one in 8)
Result:      - 30,000 steps in 36 min (0.072 s/step on average)
             - **16 held-out views: PSNR 26.54, SSIM 0.905, LPIPS 0.124** (worst view 21.9 dB for frame_00081, best 30.2 dB for frame_00049)
             - training PSNR ≈ 36.7: large gap with held-out views
             - depth: clean on the tube, noisy on the table (plain and shiny)
Conclusion:  - M2 is reached on a real capture. Still to check on a public scene, to compare with nerfacto numbers.
             - Careful: the intermediate evaluations (PSNR 27.9 at 5k and 10k) cover only 4 views and are not comparable with the final 16-view number.
             - Held-out PSNR plateaus from 5k steps: reconstruction can stop at 10–15k (≈ 15 min).
             - Train/test gap: test views get no pose correction and no own appearance code (we use the mean appearance). This is nerfstudio's standard protocol, but it must be stated in the report.

## 2026-12-10 — Scene normalization bug, and orbit rendering
Machine:     Mac M5
Result:      - Bug: the normalization scaled the camera **rotations** along with their positions (|forward| = 0.15 instead of 1). Training was unaffected, because ray directions are renormalized, but depth scales and orientation computations were wrong. Fixed (scale applied to translations only) and covered by a test.
             - The world "up" taken as the mean of camera up vectors is biased when the phone is pitched down. The orbit axis is now the normal of the plane fitted to the camera centers: camera heights are 2.4× more regular along it (std 0.066 vs 0.159).
             - The orbit render slowed from 11 to ~60 s/frame: memory pressure (MPS buffers are wired). Rendering with 4,096-ray chunks and emptying the MPS cache after each frame brought it back to 11 s/frame.
Conclusion:  The learned per-image pose corrections of the existing checkpoint were trained with scaled rotations; they are slightly off now. Retrain before relying on them.

## 2026-12-10 — Bonus: first mesh export of the tube
Machine:     Mac M5 (MPS)
Command:     `python -m nerfedit.export_mesh --ckpt runs/tube_h100_full/ckpt.pt --out runs/tube_h100_full/mesh`
Result:      - Rendering surface points from all 125 views at 1/4 resolution: 992k points in 5.6 min (now cached in `surface_points.npz`).
             - Attempt 1 (sphere crop + RANSAC table plane + DBSCAN): the "table" plane cut the tube in half → horizontal slab plus debris. The NeRF depth of the shiny table is too noisy for a dominant plane to stand out (≈ 6% inliers at best).
             - Up axis: the mean camera up is biased by the downward pitch (33° off), and the normal of the camera-path plane is biased because the path is not a level circle (19° off). Assuming the phone is held without roll (camera right vectors are horizontal) gives a well-conditioned estimate: residual roll 5.4° on average, mean pitch 44° down. Now used for the orbit and the export.
             - Attempt 2 (vertical cylinder of radius 0.2 around that axis + largest DBSCAN cluster + outlier removal + consistently oriented normals + Poisson depth 8): **recognizable tube**, label text and blue cap visible, 48k vertices. Poisson depth 9 crashes Open3D on macOS ("Failed to close loop").
Conclusion:  - Works without any object-specific cue (the white color was only used for diagnosis). The cylinder radius is the only hand-set parameter; wide or lying objects will need a larger `--radius`.
             - A few table fragments remain under the cap, and the back is approximate because the capture has no back views.
             - The orbit video was rendered with the old (biased) axis: re-render it.

## 2026-12-10 — First 2D test of the prompt "make it look like a Van Gogh painting"
Machine:     Mac M5 (MPS), InstructPix2Pix (`timbrooks/instruct-pix2pix`, fp16 weights loaded as fp32)
Command:     `python -m nerfedit.edit.preview --data data/tube/transforms.json --prompt "make it look like a Van Gogh painting" --views 0,30,60,90 --seeds 0,1`
Setup:       per-frame editing from pure noise (baseline A setting), s_T = 7.5, s_I = 1.5, 20 DDIM steps, 288×512
Result:      - 12 s per image on the Mac. Output: `runs/preview/vangogh_2d.jpg` (row 1 original, rows 2–3 seeds 0 and 1).
             - The edit works in 2D: yellow tube with brush strokes, blue-green swirling table, label turned into painted pseudo-letters.
             - It is **global**: the table and background are restyled too, not only the tube. Expected for a style prompt.
             - **Clear inconsistency across views**: view 90 gets a "Starry Night" sky with stars, views 0–60 a textured table; and the same view changes between seeds.
Conclusion:  The prompt passes the 2D test. The inconsistency the project is about is visible on 4 frames: good material for the baseline figure.

## 2026-12-10/11 — M3 + M4: per-frame baseline vs IN2N, prompt "make it look like a Van Gogh painting"
Machine:     A100 SXM4 80 GB (Verda), both runs in parallel on one GPU, unattended
Command:     `python -m nerfedit.edit.in2n --ckpt runs/tube_h100_full/ckpt.pt --prompt "make it look like a Van Gogh painting" --mode {in2n,perframe} --seed 0`
Setup:       both start from the same reconstruction; 15,000 steps, 16,384 rays as 32×32 patches, L1 + LPIPS (alex), editing at 280×498, s_T 7.5, s_I 1.5, t ∈ [0.02, 0.98], sequential edit order, appearance embedding free
Result:      - IN2N: 1,500 edits, 10,224 s (2.8 h); per-frame: 109 edits up front, 8,303 s (2.3 h). Shared GPU: about 0.85 and 0.55 s/step.
             - Unattended finish worked: watchdog rendered three orbits (original with the fixed up axis, per-frame, IN2N) and two meshes, archived 556 MB, and deleted the instance at 19:24 UTC. Total cost ≈ $7.5 (A100) + $0.2 (volume restore and CPU fetch).
             - Surprise: deleting an instance through the API without `volume_ids` **moves its OS volume to the trash** (96 h restore window), it does not keep it detached. Restored with `PUT /v1/volumes {"action": "restore"}`; `scripts/verda_fetch.py` then downloaded and deleted everything.
             - Side-by-side orbit: `runs/vangogh_compare.mp4` (original | per-frame | IN2N). Both edited scenes have a yellow tube on a green-yellow table. Per-frame keeps more brush-stroke texture on the table and pseudo-letters on the label; IN2N is more saturated and smoother on the table.
Conclusion:  Stills are not enough to decide which is more consistent: the difference has to be measured (M5 metrics) and seen in motion. IN2N's known oversaturation and loss of high frequencies are visible.

## 2026-12-11 — 2D editor comparison: InstructPix2Pix vs Qwen-Image-Edit-2511
Machine:     A100 80 GB (Verda, 200 GB disk, deleted with its disk after the run)
Command:     `python -m nerfedit.edit.compare_editors --data data/tube/transforms.json --out runs/editors --editors ip2p,qwen,kontext`
Setup:       4 views (0, 30, 60, 90) at full capture resolution, seed 0; prompts "make it look like a Van Gogh painting" and "make the tube look like it is made of polished gold"; Qwen 28 steps, true CFG 4.0
Result:      - **Gold**: InstructPix2Pix is chaotic (gold blobs on the table, one view barely edited, one view turned into a boat). Qwen-Image-Edit gives a photorealistic polished-gold tube, keeps the logo and label, leaves the table untouched, and looks consistent across the 4 views. Figure: `docs/assets/editors_gold.jpg`.
             - **Van Gogh**: InstructPix2Pix applies a global yellow-green filter, with a starry sky on one view only. Qwen keeps the tube photographic and turns the background into a consistent "Starry Night". To stylize the object itself, the prompt must say so.
             - Speed: InstructPix2Pix 3.7 s/image, Qwen 84 s/image (model loading included, 28 steps, A100).
             - FLUX.1 Kontext: 403, the fine-grained HF token lacks "read access to public gated repos". Not tested yet.
Conclusion:  - The "not impressive" result of the night came mostly from the 2023 editor, not from the 3D side. A 2025–2026 editor is the single biggest quality lever.
             - Object-local material edits ("polished gold") show the value of 3D best and become the flagship demo prompt.
             - Speed is the new bottleneck: measure Qwen on an H100 (expected ~3× faster than A100 for a large transformer), with a few-step distilled variant if one exists, and FLUX Kontext once the token is fixed.

## 2026-12-11 — H100 session: modern editors timing + first fast keyframe edit ("polished gold")
Machine:     H100 SXM5 80 GB (Verda, 250 GB disk, deleted with its disk after the session). Cost ≈ $4.
Setup:       `scripts/h100_session.sh`; fast edit = 6 keyframes (farthest-point on camera poses), Qwen-Image-Edit-2511 + Lightning LoRA 8 steps, frozen geometry, zero-initialized appearance hash grid trained 1,500 steps (16,384 rays, L1 + LPIPS)
Result:      - Editor speed on H100, per 561×997 image: **Qwen Lightning 4 steps 2.2 s**, Qwen Lightning 8 steps 4.1 s, FLUX.1 Kontext (28 steps) 10.9 s; vs Qwen 28 steps 84 s on A100 and InstructPix2Pix 3.7 s.
             - **Fast edit, whole pipeline after reconstruction: 155 s** (editor load 13 s, 6 keyframes 26 s, fit 105 s). IN2N took 2.8 h for the Van Gogh run.
             - Without reference: keyframes are view-correct and mutually consistent (gold tube, logo and label kept, table untouched). Held-out training views never edited render a convincing gold tube (`runs/gold_fast_noref_checks.jpg`).
             - **With reference image (Qwen multi-image): failure.** From the 3rd keyframe on, Qwen ignores the viewpoint of Picture 1 and copies the anchor view (frontal tube), once even pasting a second tube next to the original. The NeRF then fits contradictory targets: dark and glittery orbit.
             - Remaining artifacts: gold speckles floating on the table, and garbage in the orbit sectors the capture never covered (back of the tube).
             - Missing `peft` made the Lightning runs fail at first; added to the dependencies.
Conclusion:  - The 10-minute live demo is within reach: reconstruction (~6 min) + fast edit (~2.5 min).
             - Independent keyframe editing with a strong editor is already consistent enough; naive reference conditioning hurts. Ablation result to keep.
             - Next: four-axis metrics on per-frame / IN2N / fast edit, a new capture covering the back, and a cleaner fit (fewer floaters).

## 2026-12-11 — M5: first four-axis evaluation (Van Gogh runs, seed 0)
Machine:     Mac M5 (MPS), `python -m nerfedit.eval.evaluate_edit`
Setup:       55 training views (every 2nd, in capture order), 1/4 resolution; adjacent pairs for consistency; CLIP ViT-L/14 (OpenAI); captions "a photo of a white cream tube on a table" → "a Van Gogh painting of a cream tube on a table". Reprojection: warp view k+1 into view k with depth and poses, occlusion test at 5% relative depth, L1 on valid pixels (~21% of pixels valid).
Result:
| method | CLIP direction ↑ | CLIP target sim ↑ | CLIP dir. consistency ↑ | reprojection L1 ↓ | depth change ↓ | time |
|---|---|---|---|---|---|---|
| original NeRF (floor) | 0 | 0.207 | 1 | 0.029 | 0 | — |
| per-frame 2D edits (IP2P) | 0.220 | 0.286 | 0.043 | **0.111** | — | — |
| per-frame → NeRF | 0.174 | 0.271 | 0.027 | 0.068 | 3.2% | 2.3 h |
| IN2N | 0.077 | 0.237 | 0.076 | 0.069 | 3.3% | 2.8 h |
Conclusion:  - **Lifting to 3D cuts the cross-view inconsistency of the 2D edits by ~40%** (0.111 → 0.068; the unedited NeRF floor is 0.029). This is measured, not eyeballed.
             - On this run IN2N is **not** more consistent than the per-frame NeRF, and it edits much less (CLIP direction 0.077 vs 0.174): its averaging washes the style out. Single seed, single prompt: to be confirmed over seeds and prompts.
             - The IN2N "CLIP direction consistency" metric is low and noisy for every method (0.03–0.08); the reprojection error is the more discriminative consistency measure here.
             - Limits of this protocol: geometry-based reprojection uses each NeRF's own depth (it can favour 3D methods; MEt3R planned as an independent check); only ~21% of pixels pass the visibility test between neighbouring views at this stride.
