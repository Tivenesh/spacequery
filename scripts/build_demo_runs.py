"""Recorded REAL agent runs (qwen3:8b on the RTX 5060, phase 3 eval) for the static demo's Ask panel: nothing is generated at runtime.
Writes app/public/demo/agent-runs.json  (only the two demo scenes; each run keeps its full tool trace and the eval's correct/incorrect grade)."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
runs = [json.loads(l) for l in open(ROOT / "benchmarks" / "agent-runs" / "agent_qwen3-8b.jsonl")]
qs = {q["question"]: q for q in json.load(open(ROOT / "benchmarks" / "agent-questions.json"))["questions"]} if isinstance(json.load(open(ROOT / "benchmarks" / "agent-questions.json")), dict) else {}
rows = {r["id"]: r for r in json.load(open(ROOT / "benchmarks" / "agent-results.json"))["runs"]["agent_qwen3-8b"]["rows"]}
out = []
for r in runs:
    if r["scene"] not in ("teatime", "figurines"):
        continue
    g = next((v for v in rows.values() if v["answer"] == r["answer"] and v["scene"] == r["scene"]), None)
    out.append({"id": g["id"] if g else None, "type": g["type"] if g else None, "scene": r["scene"], "question": r["question"], "answer": r["answer"],
                "citations": r["citations"], "tool_trace": r["tool_trace"], "status": r["status"], "model": r["model"], "usage": r["usage"],
                "graded_correct": g["correct"] if g else None})
dst = ROOT / "app" / "public" / "demo" / "agent-runs.json"
dst.write_text(json.dumps(out, separators=(",", ":")))
print(len(out), "runs,", dst.stat().st_size // 1024, "KB;", sum(1 for o in out if o["graded_correct"]), "graded correct")
