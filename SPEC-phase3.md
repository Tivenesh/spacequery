# SpaceQuery phase 3: a spatial question-answering agent, evaluated

Budget USD 0. The LLM runs locally through Ollama (the docker image `ollama/ollama` is already on this machine) on the RTX 5060 (8 GB). Pick a tool-calling model that fits in about 6 GB, e.g. `qwen3:8b` or `qwen2.5:7b-instruct` at q4. Measure, then document the choice. The phase 1 GPU work is finished, so the GPU is yours. Another agent is building phase 2 (`api/`, `worker/`, `app/`) on CPU; do not edit those folders.

## What to build (`spacequery/agent/`)
- **Scene index loader:** read phase 1 outputs (`data/<scene>/objects.json`: boxes, centers, embeddings; `splat.ply`; `crops/`). Search uses the SigLIP 2 text tower (same pinned model as phase 1), running on CPU or GPU.
- **Tools (pure Python, unit-tested, deterministic):**
  - `find(query, k)`: objects with relevancy scores;
  - `count(query)`: objects above threshold, deduplicated by 3D overlap;
  - `distance(a, b)` in scene units, with a note that units are arbitrary unless scale is calibrated;
  - `relation(a, b)`: on / near / left-of / above, using boxes and the scene up-axis estimated from the camera poses. Document how.
  - `describe(object_id)`: crops, plus an optional VLM caption only if a free local VLM fits; otherwise skip it.
  - `photos(object_id)`.
- **Agent loop:** Ollama tool calling with at most N steps. The answer must cite object ids, and every factual claim must come from a tool result. If it is not found, it says so. Output is structured JSON: `{answer, citations:[object_id], tool_trace}` so the UI can pin cited objects.
- **CLI:** `python -m agent ask <scene> "question"`. Also expose `answer(scene, question) -> dict` for phase 2's API to call later.

## Evaluation (required, honest)
- Write a graded question set of about 40 questions across the 4 LERF-OVS scenes (`data/lerf_ovs/`). Mix:
  - existence, including absent objects;
  - counting;
  - spatial relations;
  - multi-hop, e.g. "what is next to the red apple?".
- Ground truth is authored by LOOKING at the dataset images and the GT label JSONs. Record how each answer was established. Keep the set frozen before running the agent.
- Metrics:
  - answer accuracy, graded by a deterministic rubric (exact or normalized match for counts and yes/no, and required object mentions for open answers);
  - citation precision: cited objects really match;
  - tool-call validity rate;
  - latency per question;
  - tokens per question.
  Compare against a no-tools baseline (the LLM only gets the object list) to show what the tools add.
- Write `benchmarks/agent-results.md` + `.json` with failure analysis, and log to `LOG.md` under a "phase 3" heading.

## Rules
Pin versions and the model tag/digest. Make no paid calls. Do not change system/WSL settings, git push, or use `curl ... | interpreter`. Work only under `spacequery/` (`agent/`, `benchmarks/`, `tests/agent/`). Report the real numbers.
