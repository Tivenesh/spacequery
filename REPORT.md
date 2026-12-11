# SpaceQuery: technical report

Phone video of a room in, a searchable 3D scene out, and a small agent that answers spatial questions about it. This report covers what was built, what was measured, what is
weak, and what it costs to run. Budget was USD 0 end to end: one RTX 5060 laptop GPU (8 GB), a 3.8 GB Docker VM, free tiers only.

Contents: [1 Problem](#1-problem) · [2 Architecture](#2-architecture-and-trade-offs) · [3 Retrieval benchmark](#3-retrieval-benchmark-lerf-ovs) · [4 Ablation](#4-ablation) ·
[5 Agent evaluation](#5-agent-evaluation) · [6 A real scan, end to end](#6-a-real-scan-end-to-end) · [7 Cost and latency](#7-cost-and-latency-per-scan) · [8 Limitations](#8-limitations-and-next-steps)

## 1. Problem

Walk through a room with a phone, upload the video, then type "where is the apple?" or ask "is the sheep to the left of the bear?" and see the answer pinned in 3D with the source photos.
That needs four things that are usually separate research projects: camera poses from video, a renderable 3D model, object instances with language embeddings, and a reasoning layer
that does not make things up. The constraint that shaped every decision: **no training of language fields, no paid services, no cloud GPU**. Everything language-related is training-free
(SAM 2 masks lifted onto a Gaussian splat, SigLIP 2 embeddings of object crops), so a scan costs minutes of GPU, not hours of per-scene feature distillation.

## 2. Architecture and trade-offs

```mermaid
flowchart LR
  subgraph Browser["Browser (Next.js + three + Spark)"]
    UP[Upload] --> JP[Job page: live timeline over SSE]
    JP --> SV[Scene viewer: splat, search, Ask panel]
    OPS[/ops/]
  end
  UP -- "POST /scenes" --> API
  SV -- "POST /scenes/id/search" --> API
  SV -- "POST /scenes/id/ask (SSE)" --> API
  subgraph API["API (FastAPI, CPU)"]
    TXT["SigLIP 2 text tower"]
    AG["Agent loop + 7 deterministic tools"]
  end
  AG -- "tool calling" --> LLM["Ollama qwen3:8b (GPU, on demand)"]
  API -- "SQL" --> PG[("Postgres 17 + pgvector")]
  W["Worker (SKIP LOCKED claims, lease, retries)"] -- "events, metrics, index" --> PG
  W --> P["Pipeline container (GPU): ingest, poses (COLMAP), splat (gsplat), masks (SAM 2.1), lift, embed (SigLIP 2), export"]
  API -. OTLP .-> J[Jaeger]
  W -. OTLP .-> J
```

| Decision | Chosen | Why | Cost of the choice |
|---|---|---|---|
| Language field | Training-free: SAM 2.1 masks lifted to Gaussians, one SigLIP 2 vector per 3D object | No per-scene feature-field training; objects are first-class (boxes, crops, ids) so an agent can reason over them | Lower mIoU than LangSplat's learned 3-level field on small objects (section 3) |
| Embedding model | SigLIP 2 base (pinned revision), CLIP ViT-B/16 as ablation | Better than CLIP on every scene in mIoU (section 4) | 282 M-param text tower must run somewhere; it runs on the API CPU |
| Queue | Postgres `FOR UPDATE SKIP LOCKED` with lease, heartbeat, backoff, cooperative cancel | Job, events and scene status change in one transaction; no broker to run; durable | No push: workers poll once a second. Irrelevant at minutes per job, wrong at thousands of jobs per second |
| Vector search | pgvector, then LERF canonical-phrase relevancy re-score | One datastore; same relevancy arithmetic as the benchmark | Brute force over a few hundred objects per scene; no ANN index needed |
| Agent | Local LLM (qwen3:8b via Ollama) calling 7 deterministic tools; answers may only cite ids that appeared in tool results | Every statement is traceable to a tool result; the LLM never sees pixels or invents ids | The tools are the accuracy ceiling: counts and left/right are weak (section 5) |
| Poses | pycolmap on CPU, sequential matching first, exhaustive matching as a fallback | Works in the Docker VM without a GPU; the fallback fixed a real capture (section 6) | Exhaustive matching is O(n^2): capped at 250 frames, otherwise the job fails fast as "bad capture" |
| GPU sharing | One GPU, one consumer at a time: the Ask panel starts Ollama on demand, refuses while a scan holds the GPU, stops it after 10 idle minutes | 8 GB VRAM fits the pipeline (peak 2.8 GB) or the 8B model (6.2 GB), not both | A question during a scan gets a clear "GPU busy" message instead of an answer |
| Public demo | Static export, precomputed embeddings, recorded real agent runs | Free hosting, nothing to attack, no GPU needed | Search is limited to a fixed phrase vocabulary; the Ask panel is a replay |

Observability (verified in Jaeger on the compose `--profile full` stack: one trace with the `POST /scenes` request span from `sq-api` plus `job.run` and nine `stage.*` spans from `sq-worker`, 11 spans): OpenTelemetry spans from the API request through `job.run` and each `stage.*` share one trace id (stored on the job); JSON logs carry the ids; `/ops` aggregates stage durations,
GPU-seconds and peak VRAM from the same rows.

## 3. Retrieval benchmark (LERF-OVS)

Protocol: LangSplat's own evaluation arithmetic (vendored from LangSplat commit d70edb86: 30x30 blend, min-max, threshold 0.4, 7x7 majority smoothing, IoU against the union of GT polygons;
localization = argmax of the smoothed relevancy map inside a GT box), 4 scenes, 22 to 71 (frame, query) pairs per scene. Single run, single seed, **no tuning on the benchmark**: every hyper-parameter was fixed before a number was seen.

| mIoU (%) | ramen | figurines | teatime | waldo_kitchen | mean |
|---|---|---|---|---|---|
| **Ours, SigLIP 2 base** | 35.2 | 39.9 | 55.9 | 25.4 | **39.1** |
| LERF (as quoted in the LangSplat paper) | 28.2 | 38.6 | 45.0 | 37.9 | 37.4 |
| LangSplat (published) | 51.2 | 44.7 | 65.1 | 44.5 | 51.4 |

| Localization accuracy (%) | ramen | figurines | teatime | waldo_kitchen | mean |
|---|---|---|---|---|---|
| **Ours, SigLIP 2 base** | 49.3 | 75.0 | 88.1 | 45.5 | **64.5** |
| LERF (as quoted) | 62.0 | 75.0 | 84.8 | 72.7 | 73.6 |
| LangSplat (published) | 73.2 | 80.4 | 88.1 | 95.5 | 84.3 |

**Unverified baselines.** The LERF and LangSplat numbers were read from the arXiv HTML render of LangSplat (arXiv 2312.16084, Tables 1 and 2) by an automated page reader and were **not cross-checked against the PDF**.
The LERF column is as quoted inside the LangSplat paper, not from the LERF paper. Treat the comparison as indicative.

Reading: training-free lifting lands between LERF and LangSplat on mIoU (above LERF on 2 of 4 scenes, below LangSplat on all 4) and below both on localization in the harder scenes. An oracle analysis (GT used only to diagnose) shows the dominant loss is
*ranking* (the best lifted instance would score mIoU .57/.54/.86/.81 on ramen/waldo/figurines/teatime, the top-ranked one scores .37/.25/.61/.60), then instance coverage of small parts (the sake cup, noodles merged into the bowl contents).
With 22 to 71 queries per scene one query moves a scene by 1.4 to 4.5 points: differences of a few points are noise. Full method, deviations from LangSplat's protocol and per-scene renders: `benchmarks/results.md`, `benchmarks/renders/`.

## 4. Ablation

| mean over 4 scenes | mIoU | localization |
|---|---|---|
| SigLIP 2 base-p16-224, tight masked crops (default) | **39.1** | 64.5 |
| OpenCLIP ViT-B/16 laion2b, same pipeline | 26.1 | 67.1 |
| SigLIP 2 + context crops (masked + 50% + 100% unmasked context, mean) | 32.7 | 64.9 |
| CLIP + context crops | 20.0 | 69.5 |

- **SigLIP 2 vs CLIP**: SigLIP 2 wins mIoU in every scene (+13 points on average). CLIP is competitive on localization in ramen and waldo_kitchen, where its maps are more spread out; at these sample sizes the localization ordering is not significant.
- **Context crops** (an OpenMask3D-style idea, fixed a priori, one configuration, not tuned) is a **negative result**: it helps ramen and figurines localization (+12.7, +5.4) and hurts teatime (-13.5 mIoU). Not adopted.
- Not tried for lack of time: LangSplat-style multi-scale masks (addresses the coverage gap), SAM 2 video propagation, per-query level selection.

## 5. Agent evaluation

41 frozen questions over the 4 scenes (existence, absent, count, spatial, multi-hop), deterministic rubric, same LLM (qwen3:8b Q4_K_M, temperature 0) with and without tools. The question set was frozen before any run (sha256 467d0339...).
The "baseline" gets the 80 largest objects as text (id, zero-shot label guess, size, centre) in one prompt and no tools.

| | overall | existence | absent | count | spatial | multi-hop |
|---|---|---|---|---|---|---|
| **Agent (7 tools)** | **24/41 = 58%** (95% CI 43 to 72) | 10/10 | 5/9 | 1/8 | 7/10 | 1/4 |
| No-tools baseline | 16/41 = 39% (CI 26 to 54) | 6/10 | 9/9 | 1/8 | 0/10 | 0/4 |

Citation precision (cited objects checked against GT masks, independent of the agent): 84% (58 objects) vs 57%. Tool-call validity 81/81. Latency median 4.3 s, p90 14 s, 3.7 LLM calls and about 5.1 k tokens per question.
The baseline "wins" absent objects only because it answers "not found" to nearly everything (it also gets 0/10 spatial), so that column measures nothing.

Failure analysis (details in `benchmarks/agent-analysis.md`):
1. **False positives on absent objects** (banana, pizza, blue rubber duck, bathtub): SigLIP relevancy on a 2-view fragment exceeds the calibrated threshold (0.80, balanced accuracy 0.85); the LLM trusts `found: true`.
2. **Counting 1/8** is a tool problem, not an LLM problem: fragmented objects (a bear's head and body that do not overlap) are over-counted, retrieval misses are under-counted. This is why counts carry an "estimated" tag in the product.
3. **Left/right** depends on one reference photo and noisy boxes (one answer came back reversed); "on" and "near" held up. Also tagged "estimated".
4. **Multi-hop** needs names the scene does not have: `nearby` returns zero-shot labels from a fixed vocabulary, so "what is the apple next to" can name a neighbour wrongly.
One model, one run, n=41: the interval is wide. Two spatial answers state the right comparison without a yes/no token and are graded wrong by the strict rubric (counting them gives 26/41).

## 6. A real scan, end to end

Input: `teatime-walkthrough.mp4`, 147 frames at 960x710 made from the LERF teatime photos. Uploaded through the API into the real GPU worker (compose, `SQ_WORKER_MODE=real`, 3 GB container limit in a 3.8 GB VM); no replayed data; one attempt.
Result: scene `ready`, 226 objects indexed; "apple" returns the red apple (object 115, relevancy 0.98), "cookies" the cookie bag, a cookie and a second cookie; screenshots in `.evidence/phase4/real-*.png`.

What broke, and the fix:
- **pycolmap API drift**: `FeatureExtractionOptions` does not exist in pycolmap 3.12.6 (`SiftExtractionOptions`), paths must be `str`. Fixed.
- **Sequential matching registered 35 of 147 frames** (6 disconnected models): consecutive frames here have large baselines. The poses stage now keeps its COLMAP database between attempts and falls back to exhaustive matching (cap 250 frames) when sequential registers < 50%: **147/147 registered, 20,459 points**. If both fail the job fails fast as non-retryable `bad_input` ("capture is not reconstructable") instead of burning three retries.
- **Undistortion** to PINHOLE and the `src/images` / `src/sparse/0` layout the rest of the pipeline expects worked first time; the image directory swap is crash-safe on retry.
- **RAM**: no frame or resolution reduction was needed. The job finished inside the 3 GB container limit with no OOM kill (peak RSS was not sampled, so no number is claimed); the only OOM seen in the project was a build-time nvcc step in phase 1.
- **Ingest** upscaled 710 px sources to 1080 px; now `scale=-2:min(ih,1080)` and `fps=10` so a 10 fps source keeps all frames.

## 7. Cost and latency per scan

Real `/ops` rows for the run above (RTX 5060 Laptop, 8 GB), `.evidence/phase4/ops-after-real-run.json`:

| stage | wall s | GPU s | peak VRAM MiB |
|---|---|---|---|
| ingest | 5.9 | 0 | - |
| poses (CPU, COLMAP, exhaustive fallback) | 446.2 | 0 | - |
| splat (10k steps, 714,484 Gaussians, train-view PSNR 28.8 dB on 20 views) | 999.3 | 795.8 | 1233 |
| masks (SAM 2.1 small, 100 keyframes) | 275.0 | 254.3 | 2155 |
| lift | 22.6 | 10.8 | 1945 |
| embed (SigLIP 2) | 46.4 | 16.3 | 836 |
| export + preview + index | 3.6 + 4.0 + 2.6 | 0 | - |
| **total** | **1805.5 s (30.1 min)** | **1077.2** | **2155** |

- **Cost**: nothing was charged. At the public NVIDIA L4 list price used for the estimate ($0.000206/s on Modal, read 2026-12-11) the 1077 GPU-seconds would be **about $0.22 per scan**, plus CPU time for poses; the splat stage dominates (74% of GPU time). The splat wall time exceeds the trainer time by 203 s (image loading, PLY write).
- **Query latency**: search about 35 to 250 ms (CPU text tower + pgvector; first query after start ~1 s). Ask: 45 s for the first question including on-demand Ollama start and weight load, then about 2.4 to 2.6 s per question for 1 to 3 tool calls (qwen3:8b, 6.2 GB VRAM, so it cannot run while a scan holds the GPU).
- Caveats: one scan, so no percentiles; the phase-1 teatime numbers for the same stages were splat 747 s, masks 237 s (1.14 M Gaussians, run alone), i.e. the service adds overhead but not a different order of magnitude. `/ops` keeps fake-worker rows apart (labelled) and averages cost over real scans only.

## 8. Limitations and next steps

- Language quality is below LangSplat's learned field on small objects and in cluttered scenes (section 3); the cheapest next step is multi-scale masks and a better object-ranking head.
- The agent is weak at counting and left/right, and trusts a calibrated but imperfect "found" flag; a verification step that views the cited crops with a vision model would address false positives. All of it is one model, one run, 41 questions.
- Scale is arbitrary (COLMAP units); distances are only meaningful as fractions of scene diameter.
- Exhaustive-matching fallback is O(n^2) on CPU (about 4 minutes for 147 frames); a GPU SIFT build or retrieval-based pairs are needed beyond ~250 frames.
- One GPU, one consumer: Ask and scans exclude each other. Real multi-tenant use needs a second GPU or a hosted LLM (which breaks the zero-budget constraint).
- The public demo cannot embed arbitrary text (the SigLIP 2 text tower ONNX is 283 MB int8, over the budget); it ships precomputed embeddings for a fixed vocabulary and replays recorded runs.
- No auth, in-process rate limiter, single API replica.
