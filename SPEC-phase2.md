# SpaceQuery phase 2 (+ phase 4 groundwork): upload → job queue → indexed scene → search UI

Budget USD 0. Everything runs locally with docker compose. Phase 1 code (`pipeline/`, image `spacequery:phase1`, outputs under `data/<scene>/`, including `objects.json`, `splat.ply` and `crops/`) is the engine. Do not modify the phase 1 stage logic; wrap it. Another agent is still running phase 1 benchmarks on the ONLY GPU: **do not run anything on the GPU** until told. Build and test everything with CPU, fakes or recorded outputs from `data/teatime/`.

## Architecture (each choice should be explainable in an interview)
- **db**: Postgres 17 + pgvector (local image `pgvector/pgvector:pg17` is already pulled). Tables: `scenes`, `jobs`, `job_events`, `objects` (vector column for embeddings, box, center, crops), `stage_metrics`.
- **queue**: Postgres-native job queue (`SELECT ... FOR UPDATE SKIP LOCKED`), with leases or heartbeats, retries with backoff, idempotent stages (each stage skips if its cached output exists), and cancellation. No Redis. Explain why in the README.
- **worker** (Python, runs inside `spacequery:phase1` with GPU in production): claims a job and runs the stages in order. Stages: ingest → poses (COLMAP via pycolmap for user video/images; implement it if phase 1 lacks it) → splat → masks → lift → embed → export → index into pgvector. It emits progress events per stage and records duration, peak VRAM and GPU-seconds. Provide `--fake` mode that replays `data/teatime/` outputs with realistic delays so the full flow can be tested with no GPU.
- **api** (FastAPI, CPU container):
  - `POST /scenes` (multipart video or images, with size and type limits);
  - `GET /scenes`, `GET /scenes/{id}`, and `GET /jobs/{id}/events` (SSE);
  - `POST /scenes/{id}/search {query}`: SigLIP 2 text tower on CPU, pinned to the same model and revision as phase 1, then pgvector cosine top-k with a threshold;
  - static file serving for splat and crops;
  - `/healthz`.
  Validate input, set CORS for the web origin only, and rate-limit uploads.
- **web** (`app/`, Next.js App Router + Tailwind + three + Spark + GSAP): pages are home (upload and recent scenes), job progress (live stage timeline over SSE), scene viewer (splat, object search with box highlight and pin, crops), and `/ops` (dashboard, below). Reuse the Tesseracq Labs look and components from `C:\BuildUrWeb\SuperSplat-AI\tesseracq3d\site\src` (fonts, LogoMark, header, preloader, tokens). Copy them, don't import across projects.
- **observability (phase 4 groundwork)**:
  - OpenTelemetry tracing: a span per API request and per job stage, exported to a local collector (Jaeger all-in-one container, free). Correlate trace ids in logs.
  - Structured JSON logs.
  - `/ops` page: jobs over time, stage duration percentiles, GPU-seconds per scene, failure reasons, and an "estimated cloud cost per scan" computed from GPU-seconds × a documented public L4 price. Label that figure as an estimate. We pay nothing.
- **compose**: `docker compose up` brings up db, api, worker (with GPU) and jaeger. Web runs with `npm run dev`, or as a compose service too.

## Tests (required evidence)
- pytest:
  - queue claim/lease/retry/cancel with concurrent workers;
  - idempotent stage skip;
  - API validation;
  - search against the fake-indexed teatime objects ("apple" and "cookies" should return sensible objects).
- e2e (Playwright): upload → fake worker → progress events → scene viewer renders → search shows a highlight. Take screenshots into `spacequery/.evidence/phase2/` and LOOK at them.
- A README section with an architecture diagram (mermaid) and the trade-offs.

## Rules
Work only under `C:\BuildUrWeb\SuperSplat-AI\spacequery\` (create `api/`, `worker/`, `app/`, `deploy/compose.yaml`, etc.). No paid services, no cloud accounts, no git push, and no system or WSL config changes. Pin versions. Do not use `curl ... | interpreter`. Log progress in `spacequery/LOG.md` under a "phase 2" heading. Be honest in the report.
