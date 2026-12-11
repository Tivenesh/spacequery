"""Aggregate data/<scene>/bench.json + report.json -> benchmarks/results.{md,json}. Run on host: python benchmarks/make_results.py"""
import json, sys
from pathlib import Path
R = Path(__file__).resolve().parent.parent
SCENES = ["ramen", "figurines", "teatime", "waldo_kitchen"]
# Published numbers: LangSplat (Qin et al., CVPR 2024, arXiv 2312.16084), Table 1 (localization acc %) and Table 2 (IoU %).
# Read via the arXiv HTML render (https://arxiv.org/html/2312.16084); NOT cross-checked against the PDF tables.
PUB = {
 "LERF [Kerr et al. 2023], as quoted in LangSplat T1/T2": dict(loc=dict(ramen=62.0, figurines=75.0, teatime=84.8, waldo_kitchen=72.7, overall=73.6),
                                                           iou=dict(ramen=28.2, figurines=38.6, teatime=45.0, waldo_kitchen=37.9, overall=37.4)),
 "LangSplat [Qin et al. 2024] T1/T2": dict(loc=dict(ramen=73.2, figurines=80.4, teatime=88.1, waldo_kitchen=95.5, overall=84.3),
                                           iou=dict(ramen=51.2, figurines=44.7, teatime=65.1, waldo_kitchen=44.5, overall=51.4)),
}

NOTES = """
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
"""
res, rep = {}, {}
for s in SCENES:
    f = R / "data" / s / "bench.json"
    if f.exists():
        d = json.loads(f.read_text())
        for m, v in d.items(): res.setdefault(m, {})[s] = v["summary"][s]
    f2 = R / "data" / s / "bench_siglip2_ctx+clip_ctx.json"
    if f2.exists():
        for m, v in json.loads(f2.read_text()).items(): res.setdefault(m, {})[s] = v["summary"][s]
    g = R / "data" / s / "report.json"
    if g.exists(): rep[s] = json.loads(g.read_text())
def mean(m, k):
    if m not in res: return float("nan")
    v = [res[m][s][k] for s in SCENES if s in res[m]]; return sum(v) / len(v) if v else float("nan")
done = [s for s in SCENES if all(s in res[m] for m in ("siglip2", "clip"))]
L = ["# SpaceQuery phase 1: LERF-OVS results", "",
     "Ours = SAM 2.1 small masks lifted to a gsplat splat (10k steps), object embeddings from masked crops, relevancy rendered through the splat, then LangSplat's eval arithmetic (`vendor/langsplat_eval/evaluate_iou_loc.py`, commit d70edb86). Single level (LangSplat chooses among 3). Notes and caveats at the end.", "",
     f"Scenes run: {', '.join(done)}. Overall = unweighted mean over scenes run (LangSplat's 'overall' is also a mean over 4 scenes).", ""]
for key, title in (("miou", "mIoU (%)"), ("loc_acc", "Localization accuracy (%)")):
    L += [f"## {title}", "", "| Method | " + " | ".join(SCENES) + " | mean (scenes run) |", "|---|" + "---|" * (len(SCENES) + 1)]
    for m, name in (("siglip2", "Ours, SigLIP 2 base-p16-224"), ("clip", "Ours, OpenCLIP ViT-B/16 laion2b (ablation)"),
                    ("siglip2_ctx", "Ours + context crops, SigLIP 2"), ("clip_ctx", "Ours + context crops, CLIP")):
        if m in res:
            L.append(f"| {name} | " + " | ".join(f"{res[m][s][key]:.1f}" if s in res[m] else "n/a" for s in SCENES) + f" | {mean(m, key):.1f} |")
    pk = "iou" if key == "miou" else "loc"
    for n, p in PUB.items():
        L.append(f"| {n} (published, unverified vs PDF) | " + " | ".join(f"{p[pk][s]:.1f}" for s in SCENES) + f" | {p[pk]['overall']:.1f} (their 4-scene mean) |")
    L.append("")
L += ["## Stage time and peak VRAM (per scene)", "", "| scene | stage | wall s | peak VRAM alloc MiB | reserved MiB |", "|---|---|---|---|---|"]
for s, r in rep.items():
    for st, v in r.items(): L.append(f"| {s} | {st} | {v['wall_s']} | {v['peak_vram_alloc_mib']} | {v['peak_vram_reserved_mib']} |")
L += [""]
L += ["## Failure diagnosis (oracle analysis, SigLIP 2 baseline; GT used only to analyse)", "",
      "| scene | queries | mean IoU of best instance (oracle) | mean IoU of top-ranked instance | oracle instance ranked 1st | no instance with IoU>0.3 |", "|---|---|---|---|---|---|"]
for s in SCENES:
    f = R / "data" / s / "diagnose_siglip2.json"
    if f.exists():
        d = json.loads(f.read_text())["summary"]
        L.append(f"| {s} | {d['n']} | {d['mean_oracle_iou']:.2f} | {d['mean_top_iou']:.2f} | {100*d['frac_oracle_rank0']:.0f}% | {100*d['frac_oracle_iou_lt_0_3']:.0f}% |")
L += [""]
(R / "benchmarks" / "results.md").write_text("\n".join(L) + NOTES)
(R / "benchmarks" / "results.json").write_text(json.dumps(dict(ours=res, published=PUB, report=rep), indent=1))
print("\n".join(L))
