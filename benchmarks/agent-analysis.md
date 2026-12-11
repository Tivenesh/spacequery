## Setup

- LLM: `qwen3:8b` (Ollama 0.40.21, Q4_K_M, id `500a1f067a9f`), `think=false`, temperature 0, seed 0, num_ctx 8192, 100% on the RTX 5060 (6.2 GB resident). Chosen because it is the strongest tool-calling model that fits ~6 GB; `qwen2.5:7b-instruct` was not compared (its pull ran at ~2.5 MB/s and was cancelled to get the eval done). One model, one run, n=41: the 95% CIs are wide, so differences of a few questions are noise.
- Text tower: SigLIP 2 base (same pinned revision as phase 1), CPU fp32. "Confident" threshold 0.80 calibrated on data disjoint from this set (balanced accuracy 0.85).
- Baseline: same LLM, no tools, one call; it gets the 80 largest objects as lines of `id, zero-shot label guess (fixed generic vocabulary), size, centre`.
- Loop changes made after seeing early runs (disclosed): qwen3 often answers in prose instead of calling `submit_answer`, so a prose reply triggers one extra JSON-constrained call (`status=ok_json`) to extract `{answer, citations}`. Three aborted runs (2, 5 and 1 answers) were discarded and the full set re-run from scratch; questions were never edited after freezing. `find` also gained `likely_labels` after I saw one probe result for an eval phrase (banana) - it did not help.
- Grading is a strict deterministic rubric. Two spatial answers (t08, f10) state the right comparison ("X is closer to A than to B") but contain no yes/no token, so they are marked wrong; counting them would give 26/41. I kept the strict score.

## What the numbers say

- Tools help most where the baseline has nothing to go on: existence of present objects (10/10 vs 6/10) and spatial relations (7/10 vs 0/10; the baseline said "not found" to nearly everything). The baseline wins only on absent objects (9/9) because it answers "not found" to everything, so that column is not a skill.
- Citation precision 84% (58 cited objects, checked against the LERF-OVS GT masks independently of the agent) vs 57% for the baseline. 0 invalid tool calls out of 81; 0 step-limit stops.

## Failure analysis (agent)

1. **False positives on absent objects (4 of 9 wrong: banana, pizza, blue rubber duck, bathtub).** SigLIP relevancy against a 2-view fragment of unrelated stuff exceeds 0.80 (banana: 0.94 on a 2-view box that is really a hand). Calibration TNR is only 0.84, so this is the expected rate. The LLM trusted `found: true` and ignored `likely_labels` (its own vocabulary tags also said "banana" for that fragment).
2. **Counting is the weakest skill (1/8).** Over-counts from fragmented objects (3 stuffed animals vs 2, 4 ducks vs 2, 2 fridges vs 1) and under-counts when the retrieval misses (0 pumpkins, 0 glasses of water). The 3D dedupe heuristic (box overlap) cannot merge a bear's head and body that do not overlap. The count and its objects are tool facts; the error is in the tool, not in the LLM.
3. **Relations on noisy boxes.** f11 (left/right from the reference photo) came back reversed. The up-axis comes from the mean camera orientation and boxes are 2-98 percentile boxes of segmentation fragments, so "on" worked for the cases tested (cookies on plate, duck on cube, bowl on plate) but left/right depends on the single reference camera.
4. **Multi-hop needs object names the scene does not have.** `nearby` returns objects with zero-shot labels from a fixed vocabulary; r09 got "spoon" (a wrong neighbour) and w10 ended with an unnamed id (364) because the vocabulary lacks "plate" ranking. f12 answered "hat" (a real neighbour, but not in my accepted set; arguably correct).
5. **Latency:** median 4.3 s, p90 14 s per question, mean 3.7 LLM calls, ~5.1k tokens (mostly prompt; the tool schema is ~1k tokens). The first question per scene pays model load. Baseline: 0.33 s median (single call, but it needs a ~4.9k token prompt).

## Limits

- 41 questions, one run, one model; CI 43-72%. No variance estimate across seeds (temperature 0).
- Absent-object ground truth is "not seen in ~30 sampled photos + GT frames"; counts depend on my reading of ambiguous items (halved eggs etc. were avoided).
- Scene units are arbitrary (COLMAP scale); `distance` reports a fraction of the scene diameter as a sanity aid only.
