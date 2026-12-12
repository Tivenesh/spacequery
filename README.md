# SpaceQuery

**Phone video of a room in, a searchable 3D scene out, and an agent that answers spatial questions about it.** Upload a walkthrough, wait ~30 minutes on a laptop GPU, then type "apple" or ask
"how many cookies are there?" and see the answer pinned in 3D with the source photos.

**Live demo: https://spacequery.vercel.app** (static: two precomputed scenes, in-browser search over a fixed phrase vocabulary, recorded real agent runs). Technical report: [REPORT.md](REPORT.md).

![Search "cookies" in a scene reconstructed from an uploaded video](.evidence/phase4/real-2-search-cookies.png)
![Ask panel: tool trace, answer, estimated tag, cited object pinned in 3D](.evidence/phase4/ask-2b-answer.png)

## 60-second overview
- **Pipeline** (GPU, training-free language side): video → frames → COLMAP poses → 3D Gaussian splat (gsplat) → SAM 2.1 masks → lifted to 3D objects → SigLIP 2 embeddings → boxes/crops. Measured on LERF-OVS, see [REPORT.md](REPORT.md).
- **Service**: FastAPI + Postgres/pgvector queue and index, worker with leases/retries, OpenTelemetry traces, `/ops` page with real stage times and cost estimate.
- **Agent**: a local LLM (qwen3:8b via Ollama, started on demand) calls 7 deterministic scene tools; every answer cites object ids that appeared in tool results. Counts and left/right answers carry an "estimated" tag.
- **Real end-to-end run** (uploaded 147-frame video, no replayed data): 30.1 min wall, 1077 GPU-seconds, peak VRAM 2.2 GB, 226 objects indexed. Details in [REPORT.md](REPORT.md#6-a-real-scan-end-to-end).
- **Budget USD 0**: one RTX 5060 laptop GPU, free tools only.

Public static demo (no GPU, no LLM): `cd app && npm.cmd install && npm.cmd run build:demo` → `app/out/` (20 MB, two precomputed scenes; search runs in the browser, Ask replays recorded real agent runs).

Full write-up: **[REPORT.md](REPORT.md)** (architecture, benchmark vs LangSplat/LERF, ablation, agent eval, cost/latency, limitations).

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Browser (Next.js + three + Spark)"]
    UP[Home: upload] --> JP[Job page: live timeline]
    JP --> SV[Scene viewer: splat + search + boxes]
    OPS[/ops/]
  end
  UP -- "POST /scenes (multipart)" --> API
  JP -- "GET /jobs/{id}/events (SSE)" --> API
  SV -- "POST /scenes/{id}/search" --> API
  SV -- "GET /files/{id}/splat_web.ply, crops" --> API
  OPS -- "GET /ops/summary" --> API
  subgraph API["API (FastAPI, CPU)"]
    TXT["SigLIP 2 text tower (CPU)"]
  end
  API -- "SQL" --> PG[("Postgres 17 + pgvector\nscenes, jobs, job_events,\nobjects(vector 768), stage_metrics")]
  W["Worker(s)\nSELECT .. FOR UPDATE SKIP LOCKED"] -- "claim, heartbeat, events, metrics, index" --> PG
  W -- "stages" --> P["phase-1 pipeline (spacequery:phase1, GPU)\nor --fake: replay data/teatime"]
  W -- "files" --> FS[("storage/scenes/ID")]
  API -- "files" --> FS
  API -. "OTLP spans" .-> J[Jaeger]
  W -. "OTLP spans (same trace as the upload request)" .-> J
```

### Pipeline stages (worker)
`ingest → poses → splat → masks → lift → embed → export → preview → index`

| stage | does | GPU |
|---|---|---|
| ingest | video to sharp frames (phase-1 `sq.py ingest`) or copy the uploaded images | no |
| poses | COLMAP via pycolmap, then undistort to PINHOLE (`pipeline/sq/poses_colmap.py`, new file) | no (CPU SIFT) |
| splat, masks, lift, embed, export | phase-1 stages, unchanged, as subprocesses | yes |
| preview | keep ≤ 300 k Gaussians (seeded, opacity-weighted thinning) for the browser; derive a first camera from the capture's own COLMAP pose | no |
| index | `objects.json` into pgvector (replaces the scene's rows) | no |

Every stage is **idempotent**: a stage is skipped when its marker (`.stages/<name>.json`) and its output files both exist. A retry or a
second job for the same scene resumes instead of restarting. Metrics per stage: wall time, GPU-seconds, peak VRAM (read from phase 1's `report.json`).

### Queue: why Postgres and not Redis
- The job state, its events and the scene it belongs to change in **one transaction** (claim + event + scene status). With a separate broker you need an outbox or accept drift.
- `UPDATE … WHERE id = (SELECT … FOR UPDATE SKIP LOCKED LIMIT 1)` gives concurrent workers non-blocking, exactly-once claims (tested with 6 threads over 40 jobs).
- Durable by default; "what is queued, what ran, how long" are plain SQL, which is what `/ops` is built from.
- Cost: no push. Workers poll (1 s). At scan-processing rates (minutes per job) that is irrelevant; at thousands of jobs/s you would want LISTEN/NOTIFY or a real broker.

Semantics (`common/sqcommon/queue.py`): **lease** (`lease_expires_at`, renewed by a heartbeat thread; a dead worker's job becomes claimable again),
**retries** with exponential backoff (`run_after`), `max_attempts` then `failed`, **cooperative cancel** (`cancel_requested` seen on the next
heartbeat; queued jobs cancel immediately), and a worker that lost its lease writes nothing.

### Search
`POST /scenes/{id}/search {query, top_k, threshold}`: the SigLIP 2 **text tower** runs on the API's CPU (same checkpoint and revision as phase 1, pinned by `REVISION`; 282 M text parameters,
vision tower never loaded). pgvector returns the 40 nearest objects by cosine (`<=>`), then they are re-scored with phase 1's LERF
canonical-phrase relevancy (against "object / things / stuff / texture", temperature = the model's own logit scale, in float64 so it does not saturate)
and cut at `threshold` (default 0.5). Response includes box, centre, crops, cosine and relevancy.

### Observability
- **Tracing**: OpenTelemetry. One span per API request (`POST /scenes`, …) and the request's `traceparent` is stored on the job, so the worker's `job.run` span and its nine `stage.*` spans
  (with `duration_s`, `gpu_seconds`, `peak_vram_mib`) are **in the same trace** as the upload. Exported over OTLP/HTTP to Jaeger (`OTEL_EXPORTER_OTLP_ENDPOINT`); spans still exist without a collector so logs carry ids.
- **Logs**: one JSON object per line with `trace_id`, `span_id`, `job_id`, `stage`.
- **/ops**: jobs per hour, p50/p95/max stage duration by mode, GPU-seconds per scene, failure reasons (from `job_events`), queue depth. **Cost** = GPU-seconds × an NVIDIA L4 on-demand list price (`SQ_L4_USD_PER_HOUR`, default 0.74 = Modal list price $0.000206/s, read 2026-12-11);
  shown with an "estimate" tag. We are not charged anything. In fake mode, GPU-seconds and VRAM are replayed from the phase-1 teatime report and the page says so.

## Run it

```bash
cd spacequery
docker compose -f deploy/compose.yaml up -d db jaeger        # Postgres+pgvector :55432, Jaeger UI :16686 / OTLP :4318
scripts/export_text_model.sh                                  # once: copy the pinned SigLIP 2 snapshot out of the phase-1 HF cache (CPU container)
python -m venv --system-site-packages .venv && .venv/Scripts/python -m pip install sentencepiece==0.2.1 psycopg_pool python-multipart
scripts/dev_api.sh                                            # API  http://127.0.0.1:8100   (OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 to send traces)
scripts/dev_worker.sh                                         # fake worker (replays data/teatime, no GPU)
cd app && npm.cmd install && npm.cmd run dev                  # web http://localhost:3100
```
Open http://localhost:3100, drop any `.mp4` (fake mode ignores the content), watch the timeline, open the scene, search "apple" or "cookies".
Everything in compose (`--profile full`) also works: `docker compose -f deploy/compose.yaml --profile full up -d --build`.

### Fake worker
`--fake` (default) replays `data/teatime/` with delays equal to the phase-1 wall times × `SQ_FAKE_TIME_SCALE` (0.012, floor 0.4 s) so a whole job takes ~15 s. Fault injection for demos and tests:
`scripts/dev_worker.sh --fail splat:1` fails the splat stage on attempt 1 (then retry resumes from cache).

### Real (GPU) worker
```bash
docker compose -f deploy/compose.yaml --profile full build worker            # FROM spacequery:phase1 (pipeline/Dockerfile)
SQ_WORKER_MODE=real docker compose -f deploy/compose.yaml --profile full up -d worker   # GPU block is enabled in compose.yaml
curl -F "name=my room" -F "files=@walkthrough.mp4" http://127.0.0.1:8100/scenes           # or use the web UI
```
Stop Ollama while a scan runs (one 8 GB GPU): the Ask panel refuses with "GPU busy" during real jobs. Per-stage timeouts: `SQ_STAGE_TIMEOUT_S`, `SQ_TIMEOUT_<STAGE>_S`.

### Ask panel (agent)
`POST /scenes/{id}/ask {question}` streams SSE (`status`, `step` per tool call, then `answer` or `error`). The API starts the `sq-ollama` container on demand (`SQ_OLLAMA_CONTAINER`, `OLLAMA_URL`) and stops it after 10 idle minutes.

## Tests
```bash
.venv/Scripts/python -m pytest                       # 62 tests: queue, worker, API, search, tracing (needs `db` up)
.venv/Scripts/python -m pytest tests/e2e             # Playwright: upload → fake worker → progress → viewer → search → ops; screenshots in .evidence/phase2/
```

## Trade-offs and known limits
- **Preview splat**: the browser gets ≤ 300 k Gaussians (`splat_web.ply`), not the 1.1 M of the full scene. Boxes and search use the full-resolution object geometry, so they line up; fine detail does not.
- **Rate limit** is in-process memory (one API replica). Behind a proxy, key it on the trusted client IP; for several replicas, move it to Postgres or the gateway.
- **SSE by polling** (0.4 s) instead of LISTEN/NOTIFY: simpler and restart-proof, small constant DB load per open job page.
- **Relevancy threshold 0.5** is phase-1's setting; "no match" for out-of-scene words is decided by it. Large merged objects (a whole table) can still rank for generic words: it is the phase-1 lifting quality, not the service.
- Real worker path and `poses_colmap.py` now run end to end on a real upload (REPORT section 6). Limit: exhaustive-matching fallback is capped at 250 frames.
- Auth: none (local single-user). Upload size and type limits, magic-byte sniffing, server-chosen file names, CORS pinned to the web origin.
