# SpaceQuery: finish (real GPU run + agent in the product + phase 4)

Budget USD 0. One shared GPU (RTX 5060, 8 GB): never run Ollama and the GPU pipeline at the same time. Read `LOG.md`, `README.md` and the phase 1–3 reports in `benchmarks/` first.

## A. Real GPU end-to-end (do first)
- Build the worker image (`docker compose -f deploy/compose.yaml --profile full build worker`). Enable the GPU block, then run the worker in real mode.
- Upload `.evidence/realrun/teatime-walkthrough.mp4` (147 frames, 960 px, made from the LERF teatime photos) through the web UI or API. It must go through ingest → poses (pycolmap, never run before) → splat → masks → lift → embed → export → preview → index with no replayed data.
- Fix what breaks: poses undistortion, RAM limits in the 3.8 GB Docker VM (lower the frame count or resolution if needed, and document it), and paths. Record real stage times and VRAM in `/ops`. Search the new scene ("apple", "cookies") and screenshot it. LOOK at the screenshots.

## B. Agent in the product
- API: `POST /scenes/{id}/ask {question}` calls `agent.answer()`, streams tool steps over SSE and returns the answer and citations. Make `Scene.load` work for uploaded scenes (poses from the scene's own COLMAP output).
- Web: an "Ask" panel in the scene viewer. It shows the chat, the live tool trace (collapsible), and cited objects pinned and highlighted in 3D with their crops. Counts and left/right answers carry an "estimated" tag, as recommended by the phase 3 eval. Start Ollama on demand. Show a clear status if Ollama is down.
- Test: pytest for the endpoint (with a fake LLM), and a Playwright run with the real qwen3:8b on teatime asking 2 questions. Take screenshots.

## C. Phase 4: hardening and write-up
- Hardening: run the full e2e again; build and smoke-test the compose `--profile full` stack; add the Jaeger pull with retry (if it still fails, say so; the in-memory exporter test stays). Upload limits, timeouts and the job-failure UX get one review pass.
- `REPORT.md`: a technical report for hiring managers. Sections:
  - problem, architecture (mermaid) and design trade-offs;
  - phase 1 benchmark table vs LangSplat/LERF, honest and with the unverified-baselines note;
  - ablation (SigLIP 2 vs CLIP, context crops);
  - agent eval table vs the no-tools baseline, plus failure analysis;
  - cost and latency per scan, from real `/ops` numbers;
  - limitations and next steps.
- `README.md`: a 60-second overview, a screenshot or GIF, run instructions and links to `REPORT.md`.

## D. Public demo (static, free, no GPU, no LLM at runtime)
- `app` gets a `DEMO` build mode that is a static export and ships 2 precomputed scenes (teatime and one more). Its search runs in the browser: load the SigLIP 2 text tower with transformers.js if an ONNX export exists, pinned. Otherwise ship precomputed query embeddings for a chip set and say so. The Ask panel replays REAL recorded agent runs from `benchmarks/agent-runs/` for a few questions, clearly labelled "recorded run, qwen3:8b on RTX 5060".
- Keep it under about 60 MB total. Use `.spz` or a compressed splat for the previews.
- Verify the built `out/` with Playwright on desktop Chromium and iPhone-size WebKit. **Do not deploy**: the main session will deploy after review.

## Rules
Work only under `spacequery/`. Do not git push, deploy, use paid services, change system or WSL settings, or use `curl ... | interpreter`. Log to `LOG.md` under a "phase 4" heading. Make runs resumable, because the session may restart. Report real numbers only.
