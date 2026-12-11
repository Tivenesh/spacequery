# SpaceQuery phase 1: LERF-OVS results

Ours = SAM 2.1 small masks lifted to a gsplat splat (10k steps), object embeddings from masked crops, relevancy rendered through the splat, then LangSplat's eval arithmetic (`vendor/langsplat_eval/evaluate_iou_loc.py`, commit d70edb86). Single level (LangSplat chooses among 3). Notes and caveats at the end.

Scenes run: ramen, figurines, teatime, waldo_kitchen. Overall = unweighted mean over scenes run (LangSplat's 'overall' is also a mean over 4 scenes).

## mIoU (%)

| Method | ramen | figurines | teatime | waldo_kitchen | mean (scenes run) |
|---|---|---|---|---|---|
| Ours, SigLIP 2 base-p16-224 | 35.2 | 39.9 | 55.9 | 25.4 | 39.1 |
| Ours, OpenCLIP ViT-B/16 laion2b (ablation) | 22.6 | 18.9 | 41.0 | 21.9 | 26.1 |
| Ours + context crops, SigLIP 2 | 23.9 | 39.9 | 42.4 | 24.4 | 32.7 |
| Ours + context crops, CLIP | 12.2 | 18.1 | 30.9 | 18.9 | 20.0 |
| LERF [Kerr et al. 2023], as quoted in LangSplat T1/T2 (published, unverified vs PDF) | 28.2 | 38.6 | 45.0 | 37.9 | 37.4 (their 4-scene mean) |
| LangSplat [Qin et al. 2024] T1/T2 (published, unverified vs PDF) | 51.2 | 44.7 | 65.1 | 44.5 | 51.4 (their 4-scene mean) |

## Localization accuracy (%)

| Method | ramen | figurines | teatime | waldo_kitchen | mean (scenes run) |
|---|---|---|---|---|---|
| Ours, SigLIP 2 base-p16-224 | 49.3 | 75.0 | 88.1 | 45.5 | 64.5 |
| Ours, OpenCLIP ViT-B/16 laion2b (ablation) | 52.1 | 69.6 | 83.1 | 63.6 | 67.1 |
| Ours + context crops, SigLIP 2 | 62.0 | 80.4 | 76.3 | 40.9 | 64.9 |
| Ours + context crops, CLIP | 56.3 | 71.4 | 86.4 | 63.6 | 69.5 |
| LERF [Kerr et al. 2023], as quoted in LangSplat T1/T2 (published, unverified vs PDF) | 62.0 | 75.0 | 84.8 | 72.7 | 73.6 (their 4-scene mean) |
| LangSplat [Qin et al. 2024] T1/T2 (published, unverified vs PDF) | 73.2 | 80.4 | 88.1 | 95.5 | 84.3 (their 4-scene mean) |

## Stage time and peak VRAM (per scene)

| scene | stage | wall s | peak VRAM alloc MiB | reserved MiB |
|---|---|---|---|---|
| ramen | splat | 665.5 | 926 | 1344 |
| ramen | masks | 161.8 | 2101 | 6724 |
| ramen | lift | 4.2 | 1524 | 2366 |
| ramen | embed_siglip2 | 10.8 | 758 | 788 |
| ramen | embed_clip | 10.2 | 369 | 792 |
| ramen | bench_siglip2 | 7.5 | 1012 | 1112 |
| ramen | bench_clip | 7.9 | 622 | 1116 |
| ramen | embed_siglip2_ctx | 26.0 | 796 | 836 |
| ramen | embed_clip_ctx | 29.5 | 404 | 842 |
| ramen | bench_siglip2_ctx | 9.2 | 1012 | 1112 |
| ramen | bench_clip_ctx | 16.7 | 622 | 1116 |
| figurines | splat | 664.4 | 700 | 1142 |
| figurines | masks | 239.1 | 2081 | 4946 |
| figurines | lift | 8.2 | 1459 | 2820 |
| figurines | embed_siglip2 | 25.7 | 758 | 788 |
| figurines | embed_clip | 24.7 | 369 | 792 |
| figurines | bench_siglip2 | 6.4 | 976 | 1036 |
| figurines | bench_clip | 5.7 | 587 | 1046 |
| figurines | embed_siglip2_ctx | 30.0 | 874 | 930 |
| figurines | embed_clip_ctx | 50.6 | 479 | 932 |
| figurines | bench_siglip2_ctx | 8.4 | 976 | 1036 |
| figurines | bench_clip_ctx | 6.6 | 587 | 1046 |
| teatime | splat | 747.1 | 1949 | 2904 |
| teatime | masks | 237.3 | 2155 | 6498 |
| teatime | lift | 6.4 | 2766 | 4160 |
| teatime | embed_siglip2 | 13.9 | 758 | 788 |
| teatime | embed_clip | 12.5 | 369 | 792 |
| teatime | bench_siglip2 | 6.1 | 1243 | 1324 |
| teatime | bench_clip | 6.1 | 846 | 1328 |
| teatime | embed_siglip2_ctx | 17.5 | 866 | 926 |
| teatime | embed_clip_ctx | 26.7 | 473 | 930 |
| teatime | bench_siglip2_ctx | 8.5 | 1243 | 1324 |
| teatime | bench_clip_ctx | 7.0 | 846 | 1328 |
| waldo_kitchen | splat | 858.0 | 1982 | 2972 |
| waldo_kitchen | masks | 254.3 | 2073 | 4796 |
| waldo_kitchen | lift | 9.3 | 2823 | 3432 |
| waldo_kitchen | embed_siglip2 | 31.2 | 758 | 788 |
| waldo_kitchen | embed_clip | 26.2 | 369 | 792 |
| waldo_kitchen | bench_siglip2 | 10.3 | 1170 | 1218 |
| waldo_kitchen | bench_clip | 3.8 | 776 | 1226 |
| waldo_kitchen | embed_siglip2_ctx | 27.9 | 871 | 932 |
| waldo_kitchen | embed_clip_ctx | 43.1 | 477 | 934 |
| waldo_kitchen | bench_siglip2_ctx | 6.1 | 1170 | 1218 |
| waldo_kitchen | bench_clip_ctx | 3.5 | 776 | 1226 |

## Failure diagnosis (oracle analysis, SigLIP 2 baseline; GT used only to analyse)

| scene | queries | mean IoU of best instance (oracle) | mean IoU of top-ranked instance | oracle instance ranked 1st | no instance with IoU>0.3 |
|---|---|---|---|---|---|
| ramen | 71 | 0.57 | 0.37 | 35% | 25% |
| figurines | 56 | 0.86 | 0.61 | 20% | 0% |
| teatime | 59 | 0.81 | 0.60 | 59% | 0% |
| waldo_kitchen | 22 | 0.54 | 0.25 | 36% | 18% |

## Method and deviations from LangSplat's protocol (read before comparing numbers)
- Eval code: metric arithmetic copied from `vendor/langsplat_eval/evaluate_iou_loc.py` (LangSplat repo commit d70edb86): 30x30 mean-filter blend, min-max normalisation, threshold 0.4, 7x7 majority smoothing (vectorised, checked identical to their `smooth` on random masks), IoU against union of GT polygons, localization = argmax of the smoothed map inside any GT box. Pooled over all (frame, query) pairs of a scene.
- Different from LangSplat: they decode 3 CLIP feature levels from a trained 512-D feature field and choose the level with the highest relevancy; ours is ONE level: per-object relevancy rendered through the splat (max over objects containing a Gaussian, alpha-blended). Relevancy uses the same LERF canonical phrases and softmax-pair formula, with temperature 10 for CLIP (LERF/LangSplat value) and the model's own learned logit scale for SigLIP 2 (chosen a priori, not tuned).
- RGB splat trained on all frames including the GT test frames (as LERF/LangSplat do); GT masks are never used by the pipeline. Language side is training-free (SAM 2.1 small automatic masks on ~every 2nd frame, lifted by depth-tested centre projection, merged greedily by Gaussian IoU>0.25).
- Single run, single seed, no hyper-parameter tuning on the benchmark. Hyper-parameters (10k steps, tau 0.25, erode 2, top-5 views, SAM points_per_side 32, thresholds) were fixed before any benchmark number was seen, except as stated below.
- Published numbers: LangSplat arXiv 2312.16084, Table 1 (localization accuracy) and Table 2 (IoU) for LERF-OVS, including the LERF column. Read from the arXiv HTML render via an automated page reader, NOT cross-checked against the PDF; treat as unverified until checked. LangSplat's own caption calls Table 2 'average IoU'. LERF numbers are as quoted inside the LangSplat paper, not from the LERF paper.
- Small eval sets: 22 to 71 queries per scene, 4 to 7 frames, so one query is 1.4 to 4.5 points. Differences of a few points are noise.

## Improvement attempt (negative result, default unchanged)
Evidence: oracle diagnosis (table above). The best lifted instance would give mean IoU .57/.54/.86/.81 (ramen/waldo/figurines/teatime) but the top-ranked instance gives .37/.25/.61/.60, so retrieval (the object embedding) loses more than instance quality; in ramen and waldo 25% and 18% of queries have no instance above IoU 0.3 (coverage: small parts such as the sake cup, noodles merged into the bowl contents).
Change tried (fixed a priori from OpenMask3D-style multi-level crops, no tuning): per view, average embeddings of the masked tight crop plus unmasked crops with +50% and +100% context ("ctx" variant, `sq.py embed --variant ctx`).
Result (SigLIP 2): mIoU 39.1 -> 32.7 (mean over 4 scenes), loc 64.5 -> 64.9; helps ramen loc (+12.7) and figurines loc (+5.4), hurts teatime (-13.5 mIoU, -11.8 loc). CLIP: mIoU 26.1 -> 20.0, loc 67.1 -> 69.5. Not adopted as default. Not tuned: this is the single configuration run.
Not attempted for lack of time: multi-scale (3-level) masks like LangSplat's (addresses the coverage gap), SAM 2 video propagation, per-query level selection.

## Failure analysis (look at the renders)
Renders: `benchmarks/renders/<scene>/<model>/<frame>_<query>.jpg`; panels are GT outline (green), relevancy map with argmax point, prediction (red) over GT.
- teatime good: `frame_00002_apple.jpg` (IoU .57, crisp). Semantic confusion: `frame_00002_stuffed_bear.jpg` also lights the white sheep (soft-toy semantics); `frame_00002_three_cookies.jpg` picks the cookie bag (IoU .01), instance of the plate cookies not separated from the plate.
- ramen: `frame_00024_wavy_noodles.jpg` (IoU 0): the instance containing the noodles is the whole bowl contents (pork, egg, naruto), so granularity is wrong; `frame_00006_sake_cup.jpg` (IoU 0): the small dark cup has no good instance/embedding and the water bottle at the edge wins.
- Small objects and sub-parts are the dominant failure; SigLIP 2 beats CLIP on mIoU in every scene but CLIP is competitive on localization in ramen and waldo_kitchen (more spread-out maps), so do not read the loc ordering as significant at these sample sizes.
