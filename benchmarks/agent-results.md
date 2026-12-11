# SpaceQuery phase 3: spatial QA agent, evaluation

Frozen question set: `benchmarks/agent-questions.json` (41 questions, sha256 `467d03390858f65c...`). Rubric: `agent/eval/grade.py`. Raw runs: `benchmarks/agent-runs/*.jsonl`.

## Accuracy (deterministic rubric), per run

| run | overall | 95% CI | existence | absent | count | spatial | multihop |
|---|---|---|---|---|---|---|---|
| agent_qwen3-8b | 24/41 = 58% | 43%-72% | 10/10 | 5/9 | 1/8 | 7/10 | 1/4 |
| baseline_qwen3-8b | 16/41 = 39% | 26%-54% | 6/10 | 9/9 | 1/8 | 0/10 | 0/4 |

## Other metrics

| run | cite precision (cited objs) | qs with citations | absent qs that cited something | tool-call validity | median / p90 latency s | mean tokens | mean LLM calls | no_submit | step_limit |
|---|---|---|---|---|---|---|---|---|---|
| agent_qwen3-8b | 84% (58) | 30 | 4 | 100% of 81 | 4.32 / 14.05 | 5136 | 3.66 | 0 | 0 |
| baseline_qwen3-8b | 57% (40) | 14 | 0 | n/a (no tools) | 0.33 / 1.26 | 4935 | 1.0 | 0 | 0 |

## Per question: agent_qwen3-8b

| id | type | ok | answer | cites (ok/n) | tools | s |
|---|---|---|---|---|---|---|
| t01 | existence | Y | Yes, there is an apple in the scene. | 1/1 | find | 14.05 |
| t02 | existence | Y | Yes, there is a sheep in the scene. | 1/1 | find | 2.23 |
| t03 | absent | **N** | Yes, there is a banana in the scene. | 0/0 | find | 2.85 |
| t04 | absent | Y | The scene does not have a laptop. | 0/0 | find | 2.68 |
| t05 | count | **N** | There are 3 stuffed animals in the scene. | 3/3 | count | 2.39 |
| t06 | count | **N** | There is 1 drink (glass with liquid) on the table. | 1/1 | count,count,count,count,count | 20.76 |
| t07 | spatial | Y | Yes, the cookies are on the plate. | 1/2 | find,find,relation | 7.89 |
| t08 | spatial | **N** | The apple is closer to the glass of tea than to the paper napkin. | 3/3 | find,find,find,distance,distance | 13.01 |
| t09 | multihop | Y | The object right next to the apple is the glass. | 2/2 | find,nearby,relation | 4.49 |
| t10 | spatial | Y | Yes, the sheep is to the left of the stuffed bear. | 2/2 | find,find,relation | 6.76 |
| r01 | existence | Y | Yes, there is a glass of water on the table. | 1/1 | find | 36.48 |
| r02 | existence | Y | Yes, there is a spoon in the scene. | 1/1 | find | 2.83 |
| r03 | absent | **N** | Yes, there is a pizza on the table. | 0/0 | find | 6.32 |
| r04 | absent | Y | The scene does not contain a birthday cake. | 0/0 | find | 3.88 |
| r05 | count | **N** | There are 2 pairs of chopsticks on the table. | 1/2 | count | 3.28 |
| r06 | count | **N** | There are 0 glasses of water on the table. | 0/0 | count | 3.07 |
| r07 | spatial | Y | Yes, the yellow bowl is on the metal plate. | 2/2 | find,find,relation | 5.86 |
| r08 | spatial | Y | Yes, the sake cup is to the left of the chopsticks. | 1/2 | find,find,relation | 6.08 |
| r09 | multihop | **N** | The chopsticks are resting on a spoon. | 1/2 | find,nearby,relation | 3.41 |
| f01 | existence | Y | Yes, there is a toy elephant in the scene. | 1/1 | find | 4.68 |
| f02 | existence | Y | Yes, there is a Rubik's cube. | 1/1 | find | 4.79 |
| f03 | absent | Y | The scene does not have a toy dinosaur. | 0/0 | find | 4.05 |
| f04 | absent | **N** | Yes, there is a blue rubber duck. | 0/0 | find | 4.32 |
| f05 | absent | Y | The scene does not have a guitar. | 0/0 | find | 4.58 |
| f06 | count | **N** | There are 4 rubber ducks. | 4/4 | count | 3.53 |
| f07 | count | Y | There are 2 apples. | 2/2 | count | 1.76 |
| f08 | count | **N** | There are 0 pumpkins in the scene. | 0/0 | count | 1.41 |
| f09 | spatial | Y | Yes, the rubber duck with the pirate hat is on top of the Rubik's cube. | 2/2 | find,find,relation | 5.22 |
| f10 | spatial | **N** | The pink ice cream is closer to the red toy chair than to the big rubber duck with the pin | 3/3 | find,find,find,distance,distance | 10.31 |
| f11 | spatial | **N** | The big rubber duck is to the right of the blue toy elephant. | 1/2 | find,find,relation | 11.07 |
| f12 | multihop | **N** | The red apple is next to the hat. | 2/2 | find,nearby | 142.31 |
| w01 | existence | Y | Yes | 1/1 | find | 24.36 |
| w02 | existence | Y | Yes, there is a toaster. | 1/1 | find | 3.99 |
| w03 | existence | Y | Yes, there is a sink. | 1/1 | find | 2.15 |
| w04 | existence | Y | Yes, there are knives in the scene. | 4/5 | find | 2.93 |
| w05 | absent | **N** | Yes | 0/0 | find | 5.11 |
| w06 | absent | Y | The scene does not have a bicycle. | 0/0 | find | 3.98 |
| w07 | count | **N** | There are 2 refrigerators in the scene. | 1/2 | count | 1.92 |
| w08 | spatial | Y | Yes, the toaster is on the countertop. | 1/2 | find,find,relation | 4.29 |
| w09 | spatial | Y | Yes, the refrigerator is to the right of the sink. | 2/2 | find,find,relation | 3.27 |
| w10 | multihop | **N** | The red cup is sitting on the object with id 364. | 1/2 | find,relation,relation,relation,relation,relation,relation,relation | 10.58 |

## Per question: baseline_qwen3-8b

| id | type | ok | answer | cites (ok/n) | tools | s |
|---|---|---|---|---|---|---|
| t01 | existence | Y | Yes | 2/2 | - | 3.13 |
| t02 | existence | Y | Yes | 2/2 | - | 0.4 |
| t03 | absent | Y | not found | 0/0 | - | 0.33 |
| t04 | absent | Y | not found | 0/0 | - | 0.3 |
| t05 | count | **N** | 5 | 4/5 | - | 0.65 |
| t06 | count | **N** | 0 | 0/0 | - | 0.3 |
| t07 | spatial | **N** | not found | 0/0 | - | 0.31 |
| t08 | spatial | **N** | not found | 0/0 | - | 0.36 |
| t09 | multihop | **N** | stuffed animal | 2/2 | - | 0.47 |
| t10 | spatial | **N** | not found | 0/0 | - | 0.32 |
| r01 | existence | **N** | not found | 0/0 | - | 19.92 |
| r02 | existence | **N** | not found | 0/0 | - | 0.35 |
| r03 | absent | Y | not found | 0/0 | - | 0.31 |
| r04 | absent | Y | not found | 0/0 | - | 0.31 |
| r05 | count | **N** | 0 | 0/0 | - | 0.28 |
| r06 | count | **N** | not found | 0/0 | - | 0.31 |
| r07 | spatial | **N** | not found | 0/0 | - | 0.31 |
| r08 | spatial | **N** | not found | 0/0 | - | 0.32 |
| r09 | multihop | **N** | The chopsticks are resting on the table. | 1/3 | - | 0.65 |
| f01 | existence | **N** | not found | 0/0 | - | 3.43 |
| f02 | existence | **N** | not found | 0/0 | - | 0.31 |
| f03 | absent | Y | not found | 0/0 | - | 0.3 |
| f04 | absent | Y | not found | 0/0 | - | 0.31 |
| f05 | absent | Y | not found | 0/0 | - | 0.31 |
| f06 | count | **N** | 0 | 0/0 | - | 0.29 |
| f07 | count | **N** | 3 | 2/3 | - | 0.54 |
| f08 | count | Y | 1 | 1/1 | - | 0.37 |
| f09 | spatial | **N** | not found | 0/0 | - | 0.35 |
| f10 | spatial | **N** | not found | 0/0 | - | 0.32 |
| f11 | spatial | **N** | not found | 0/0 | - | 0.32 |
| f12 | multihop | **N** | The red apple is next to the sugar packet. | 0/2 | - | 0.6 |
| w01 | existence | Y | yes | 2/2 | - | 3.68 |
| w02 | existence | Y | yes | 1/1 | - | 0.33 |
| w03 | existence | Y | yes | 3/3 | - | 0.55 |
| w04 | existence | Y | Yes | 1/10 | - | 1.26 |
| w05 | absent | Y | not found | 0/0 | - | 0.32 |
| w06 | absent | Y | not found | 0/0 | - | 0.32 |
| w07 | count | **N** | 2 | 2/2 | - | 0.43 |
| w08 | spatial | **N** | not found | 0/0 | - | 0.33 |
| w09 | spatial | **N** | not found | 0/0 | - | 0.34 |
| w10 | multihop | **N** | The red cup is sitting on the cutting board. | 0/2 | - | 0.66 |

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

