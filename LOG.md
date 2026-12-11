# SpaceQuery phase 1 log

Entries: date, what, command, result. No secrets.

## 2026-12-11
- Env check. `docker info`: 4107522048 B RAM, 4 CPU. `nvidia-smi`: RTX 5060 Laptop, 8151 MiB, driver 610.91. Host disk 178 GB free.
- Looked up the official LERF-OVS link in the LangSplat README (github.com/minghanqin/LangSplat, "Download Expanded LERF Dataset and COLMAP Data"): Google Drive file id 1QF1Po5p5DwTjFHu6tnTeYs_G0egMVmHt, served as `lerf_ovs.zip`, 745585683 bytes.
- Vendored LangSplat eval code (repo commit d70edb86df0fcbda19dc0d9739a3e5140a5e65fc) into `vendor/langsplat_eval/` (evaluate_iou_loc.py, utils.py, openclip_encoder.py, colormaps.py, eval.sh) via `curl` from raw.githubusercontent.com.
- Download dataset: `fetch_lerf_ovs.sh` (resumable curl, bounded retries) started in background.
- Base image pull `docker pull pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel`: first attempt failed with a CloudFront EOF (flaky network); retry loop started.
- Dataset download done: `./fetch_lerf_ovs.sh` -> `data/_download/lerf_ovs.zip`, 745585683 B, sha256 0cb250fce178e4e132faf56c9de00e058094ae36cf8d2b6deac0558b5e59374d (attempt 1, ~3 min). Extracted with `unzip -q -o ... -d data` into `data/lerf_ovs/{figurines,ramen,teatime,waldo_kitchen,label}`. Image counts: figurines 299, ramen 131, teatime 177, waldo_kitchen 187. GT frames/queries (frame,label pairs): figurines 4/56, teatime 6/59, ramen 7/71, waldo_kitchen 5/22 (counted from label JSON).
- Resolved model revisions via the HF API (pinned in `pipeline/sq/models.py`): sam2.1-hiera-small ee5bba1d, sam2.1-hiera-base-plus b7320756, siglip2-base-patch16-224 75de2d55, siglip2-so400m-patch14-384 e8e48729, laion CLIP ViT-B-16 7288da5a.
- Wrote pipeline code (`pipeline/sq/*.py`, `pipeline/sq.py`) and verified the vectorised `smooth()` equals LangSplat's `utils.smooth` on random masks (host python check, 2 shapes, exact equality).
- Docker Hub pull of the 8+ GB pytorch devel image keeps stalling on two large layers (CloudFront EOF / hangs). Multiple retry loops; `Already exists` layers accumulate between attempts.
- Base image pulled after many retries (layers resume between attempts). Starting `docker build -f pipeline/Dockerfile -t spacequery:phase1 .`
- Previous session ended mid-build (step 5 gsplat prebuild was running, pip layer cached OK, python 3.11). Resumed: rebuild.
- Build attempt 2 died in the build-time gsplat precompile step (buildkit 'rpc error: EOF', consistent with the 3.8 GB VM running out of memory under nvcc). Changed Dockerfile: no precompile; JIT at first run with MAX_JOBS=2, cache under /work/.cache/torch_extensions.
- Image built: `docker build -f pipeline/Dockerfile -t spacequery:phase1 .` rc=0 (after Docker engine crash recovered by itself). Added run.sh wrapper.
- STAGE 1 DONE. `./run.sh python pipeline/smoke_gsplat.py`: torch 2.8.0+cu128 reports arch_list incl. sm_120, device cap (12,0). gsplat 1.5.3 CUDA ext JIT-compiled (TORCH_CUDA_ARCH_LIST="8.6;8.9;12.0", MAX_JOBS=1) in 724.8 s (cached under .cache/torch_extensions). 150-step fit: loss 0.2706 -> 0.0035; forward+backward OK on the RTX 5060 Laptop. gsplat supports Blackwell here; no method swap needed. Log: data/_download/smoke.log.
- STAGE 3 teatime: `./run.sh python pipeline/sq.py splat teatime --steps 10000` -> 747 s, peak VRAM 1949 MiB alloc / 2904 reserved, 1,140,708 Gaussians, train-view PSNR 27.02 dB (20 views, training views; not held-out). Own trainer on gsplat 1.5.3 DefaultStrategy. Log logs/teatime_splat.log.
- STAGE 4 teatime: `sq.py masks teatime --sam small --max-kf 100` -> 89 keyframes (stride 2), SAM2.1-hiera-small auto masks (image mode), 237 s, peak VRAM 2155 MiB alloc / 6498 reserved.
- STAGE 5 teatime: `sq.py lift teatime` -> 569 candidate instances, 265 kept (>=2 views, >=30 Gaussians), 6.4 s, peak VRAM 2766 MiB alloc.
- STAGE 6 teatime: embed siglip2 (base-patch16-224) 13.9 s, 758 MiB; CLIP ViT-B/16 laion2b 12.5 s; 265 instances each.
- STAGE 7+bench teatime: export 265 objects; bench (59 queries) siglip2 mIoU 55.89 / loc 88.14; CLIP ablation mIoU 41.01 / loc 83.05. Inspected renders (apple, stuffed bear, three cookies): predictions are real; failures: 'three cookies' picks the bag of cookies, sheep lights up for 'stuffed bear'. Starting run_scene.sh for ramen, figurines, waldo_kitchen sequentially.
- ramen via run_scene.sh: 71 queries; siglip2 mIoU 35.23 / loc 49.30; CLIP mIoU 22.56 / loc 52.11 (below published LangSplat 51.2/73.2). Splat 529,248 Gaussians, train PSNR 26.53. Logs logs/ramen_*.log.
- figurines done (train PSNR 23.15, 385,932 Gaussians, splat 664 s). Session restarted; waldo_kitchen chain had not run, restarted via run_scene.sh.
- waldo_kitchen done: 22 queries; siglip2 mIoU 25.38 / loc 45.45; CLIP 21.91 / 63.64. All 4 baseline scenes complete. Next: oracle diagnosis (sq.py diagnose) of failures.
- DIAGNOSIS (sq.py diagnose, GT used only for analysis), siglip2: mean oracle-best-instance IoU vs IoU of top-ranked: ramen .57 vs .37 (oracle ranked 1st in 35%, no instance with IoU>0.3 in 25%); waldo .54 vs .25 (36%, 18%); figurines .86 vs .61 (20%, 0%); teatime .81 vs .60 (59%, 0%). Conclusion: dominant loss is retrieval/ranking (embedding of the object), second is instance coverage (ramen, waldo). Ramen renders: 'wavy noodles' fires on the whole bowl-contents blob; 'sake cup' fires on a bottle. Chosen improvement, fixed a priori from literature (OpenMask3D-style multi-level crops, not tuned): per-view embedding = mean of masked tight crop + unmasked +50% context crop + unmasked +100% context crop (variant ctx).
- ctx variant on teatime/figurines killed (rc=137, OOM from holding all crops); embed.py rewritten to encode per view (online mean). ramen ctx result (computed before the fix, same math): siglip2_ctx mIoU 23.88 / loc 61.97, clip_ctx 12.16 / 56.34.
- ctx variant (multi-level context crops) on all 4 scenes: SigLIP2 mIoU 39.1->32.7, loc 64.5->64.9 (mean); CLIP mIoU 26.1->20.0, loc 67.1->69.5. Negative on mIoU, not adopted. Single run, not tuned. results at benchmarks/results.{md,json}. Not tested: ingest (video) and poses stages (code written, LERF-OVS ships poses so skipped), objects.json query CLI covered via bench only.

## Phase 3 (spatial QA agent), 2026-12-11
- Env: `docker run -d --name sq-ollama --gpus all --network sq-net -p 127.0.0.1:11434:11434 -v sq-ollama:/root/.ollama ollama/ollama@sha256:8079c3b9ed3c...` (Ollama 0.40.21, sees RTX 5060, 8.0 GiB). Pulls via `logs/pull_models.sh` (retry loop, ~3 MB/s). Candidates: qwen3:8b, qwen2.5:7b-instruct.
- Built `agent/` (scene.py, tools.py, textenc.py, llm.py, loop.py, calibrate.py, eval/), 12 unit tests in `tests/agent/` (host python, fake encoder).
- GT citation matching: `agent/eval/gt_match.py` (GPU, 51 s): renders every object into each GT test view, stores object-pixels-inside-GT-mask fraction per category -> `benchmarks/agent-gt-match.json`.
- Frozen question set written (`agent/eval/make_questions.py`): 41 questions, sha256 467d0339... Ground truth by viewing LERF-OVS photos + GT polygons (evidence per question in the file).
- Threshold calibrated on data disjoint from the eval questions (`python -m agent.calibrate`): T=0.80, balanced acc 0.847 (TPR .851 / TNR .844) on 67 present GT labels vs 147 cross-scene absent labels. Text tower on CPU fp32 (temp 112.67).
- Probe seen BEFORE the first eval run (disclosed): real-scene `find("banana")` on teatime returns a confident false positive (2-view fragment, relevancy 0.94). Reaction: added `likely_labels` to find results + a prompt line to cross-check them; no threshold or question changes. Also rewrote relation 'on' (box-noise tolerant: contact + footprint overlap + centre above) after the duck/cube probe returned only near/behind.

## phase 2 (2026-12-11) - service wrapper, no GPU used
- Built under spacequery/: `common/sqcommon` (schema, Postgres queue, tracing, JSON logs, indexer), `api/sqapi` (FastAPI), `worker/sqworker` (fake + real stages), `app/` (Next 16 + Spark), `deploy/compose.yaml`, `scripts/`, `tests/`. Only phase-1-side addition: new file `pipeline/sq/poses_colmap.py` (undistorting poses stage, NOT run).
- Postgres 17 + pgvector via compose (`spacequery-db-1`, :55432). Queue = SKIP LOCKED + lease/heartbeat + backoff retries + cooperative cancel.
- Fake worker replays data/teatime (read-only). Added a CPU `preview` stage: <=300k Gaussians for the browser + first camera from the dataset's COLMAP poses.
- Text tower on CPU: SigLIP 2 text weights exported by `scripts/export_text_model.sh` (CPU container) to storage/models; rev 75de2d55 pinned. apple -> obj 110 (red apple crop, 0.99), cookies -> obj 2 (bag) / 12 (cookie), checked by eye.
- The command guard blocked a database-drop statement in a test fixture and a curl-into-python pipe; redesigned (persistent `sq_test` db emptied per test; `scripts/sqcli.py` instead of pipes).
- Windows quirk: importing pyarrow after torch access-violates; textenc imports pyarrow first.
- Tests: `pytest` 62 passed; `pytest tests/e2e` (Playwright, software WebGL, no GPU) passes: upload -> progress -> viewer -> apple/cookies highlight -> ops. Screenshots: .evidence/phase2/.
- L4 price: Modal list $0.000206/s (modal.com/pricing, read today) = $0.74/h; only for the "estimate" label.
- Jaeger image pull fails repeatedly (CloudFront EOF); compose references jaegertracing/all-in-one:1.76.0. Tracing verified with an in-memory exporter test (one trace: request -> job.run -> 9 stage spans), not seen in the Jaeger UI.
- Real mode and compose `--profile full` images (api, worker) written but NOT built or run.

### Switch the worker to real GPU mode
1. Wait until the benchmark agent releases the GPU.
2. `docker compose -f deploy/compose.yaml --profile full build worker` (FROM spacequery:phase1), uncomment the `deploy.resources` GPU block in the worker service, set `SQ_WORKER_MODE=real` (optional `SQ_SPLAT_STEPS`).
3. Stop the host fake worker; `docker compose -f deploy/compose.yaml --profile full up -d worker`. Scenes live in storage/scenes/<id> (mounted at /work/data so phase-1 code sees data/<scene_id>).
4. First real upload: a short, well-overlapped video. `poses_colmap.py` and the user-video path of `ingest` have never run end to end. Watch /jobs/<id> and /ops (mode=real rows).
- Eval run 1 aborted after 2 answers: qwen3:8b answered in prose (status no_submit, citations lost). Added a one-time nudge to call submit_answer in loop.py; restarted both runs from scratch (questions untouched). Model: qwen3:8b Q4_K_M (digest 500a1f067a9f), think=false, temp 0, num_ctx 8192, 100% GPU 6.2 GB.
- Nudge v1 produced literal 'submit_answer' text answers (5 answers, discarded). v2: after the nudge only submit_answer is offered; prose kept as fallback. Restarted again from scratch.
- Nudge v2 also failed (prose again). v3: when the model replies in prose after tool use, one extra JSON-constrained call (Ollama format schema) extracts {answer, citations}; status 'ok_json'. Restarted from scratch.
- EVAL DONE (qwen3:8b, think=false, T=0): agent 24/41 = 58% (CI 43-72%) vs no-tools baseline 16/41 = 39%. By type agent/baseline: existence 10/10 vs 6/10, absent 5/9 vs 9/9 (baseline says 'not found' to everything), count 1/8 vs 1/8, spatial 7/10 vs 0/10, multihop 1/4 vs 0/4. Citation precision 84% (58 objs) vs 57%. Tool-call validity 81/81. Latency median 4.3 s, p90 14 s, mean 3.7 LLM calls, ~5.1k tokens. Files: benchmarks/agent-results.{md,json}, agent-questions.json, agent-runs/*.jsonl, agent-analysis.md. Ollama container stopped afterwards (volume sq-ollama kept).

## Phase 4 (2026-12-11)
- Start. State: db, API(8100), next dev(3100), fake worker(--fake --fail splat:1) running; spacequery:phase1 image exists, jaeger image present. Plan A->B->C->D.
- A: ingest on real video OK: 147 frames (changed ingest.py: fps=10, no upscale beyond source height). scratch scene data/rr1, run_scratch.sh. Next: pycolmap poses test.
- B backend: api/sqapi/llm_ctl.py + POST /scenes/{id}/ask (SSE) + GET /llm/status, agent.Scene.load poses param, loop on_step; tests/test_ask.py 4 passed. A: pycolmap API fix (SiftExtractionOptions); first poses run 5m11s on 147 frames: only 35 registered (sequential matching) -> investigating
- A: poses_colmap fixed (SiftExtractionOptions, strings, resumable _colmap/, sequential then exhaustive fallback). Standalone test on the 147-frame video: sequential -> 6 models, best 35/147; exhaustive fallback -> 147/147 registered, 20459 points, total 6m15s (features reused). Undistort OK. Next: real worker run via API.
- A: REAL RUN started 2026-12-11 ~23:22 local: scene fa9c62fa-9f9a-4107-b130-4124d0b266a5 job 235fbe05-a32e-41e4-af3b-7596eea8fd4f (real worker in compose, GPU, mem 3g). Resumable: worker markers in storage/scenes/<id>/.stages; re-queue with POST /scenes/<id>/retry. Poll: curl localhost:8100/jobs/<job>
- C: scripts/pull_images.sh (retry loop). Jaeger image jaegertracing/all-in-one:1.76.0 is present locally and jaeger container runs (UI :16686). API restarted with OTEL endpoint + SQ_WORKER_MODE=real (hint).
- C: worker hardening: per-stage watchdog timeout (SQ_STAGE_TIMEOUT_S / SQ_TIMEOUT_<STAGE>_S; poses 5400, splat/masks 3600, ...), exit code 3 (poses: bad capture) -> non-retryable bad_input, glog noise filtered from timeline; 3 new tests pass. (Running worker container still has the old code; rebuild/restart after the run.)
- A: real job: ingest 6 s, poses done (23:22 -> 23:29, 147/147 via exhaustive fallback inside the worker); splat started 23:29:33
- A: real job: splat done 23:46 (stage wall 999 s, trainer 795.8 s, peak VRAM alloc 1233 MiB, 714,484 Gaussians, train-view PSNR 28.80 dB over 20 views). masks started 23:46:15. Poses wall 446 s.
- A: REAL JOB SUCCEEDED (1 attempt, no replayed data), 23:22:01 -> 23:52:09 = 30.1 min wall. Stage wall s: ingest 5.9, poses 446.2 (CPU, exhaustive fallback), splat 999.3 (trainer 795.8 s, VRAM 1233 MiB), masks 275.0 (254.3 gpu, VRAM 2155), lift 22.6 (VRAM 1945), embed 46.4 (VRAM 836), export 3.6, preview 4.0, index 2.6. Next: search apple/cookies screenshots, Ask (Ollama).
- A: search on the real scene (LOOKED at screenshots .evidence/phase4/real-*.png): apple -> obj 115 (0.984, red apple crop) and 3; cookies -> obj 1 (cookie bag), 9 (cookie), 194; sheep -> 0; 226 objects indexed.
- B: ask works end to end on the REAL scene with real qwen3:8b: curl first question 45 s incl. on-demand Ollama start; Playwright tests/e2e/test_ask_real.py passed (Q1 'Is there an apple' -> yes, obj 115 cited, 3 LLM calls 2.4 s; Q2 'How many cookies' -> 3 (count tool, estimated tag shown, cites objects 1 (bag), 9, 194)). Screenshots .evidence/phase4/ask-*.png (looked at: trace, answer, crop, estimated tag, pinned box). Ollama container stopped.
- A/ops: /ops after real run viewed (.evidence/phase4/real-3-ops.png): real scan 1077 GPU-s, 1805.5 s wall, est $0.22 (L4 list price). ops.py: cost average now uses real scans only when any exist (basis field). Apple pin shot mid fly-to under software WebGL (box visible in ask-1b).
- C: REPORT.md + README.md written. D: demo build ok (app/out 20 MB), desktop flow passed earlier, iphone fix in progress.
- D: demo e2e (tests/e2e/test_demo.py) PASSED on desktop Chromium and iPhone 13 WebKit; app/out 20 MB; screenshots .evidence/phase4/demo-*.png
- C: full e2e (test_flow, fake worker) 3 passed.
- C: compose --profile full: built api + worker images (rc 0), ran api+worker(fake, 768m)+db+jaeger: upload -> job succeeded -> search apple obj 110 0.989 -> ask returns clear llm_down error event (Ollama stopped). JAEGER: image present, pulled OK this time (scripts/pull_images.sh has the retry loop); one trace 57c8d8e8... in the Jaeger API holds spans from sq-api (POST /scenes) and sq-worker (job.run + 9 stage.*) = 11 spans.
- C: pytest 69 passed; e2e test_flow 3 passed; test_demo 2 passed (desktop Chromium + iPhone 13 WebKit); test_ask_real passed (real qwen3:8b).
- Demo build: cd app && npm.cmd run build:demo -> app/out (20 MB). NOT deployed.
