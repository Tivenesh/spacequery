"""Run the frozen question set. Usage (container): python -m agent.eval.run_eval --mode agent|baseline [--think] [--model M] [--out F]
Appends one JSON line per question to benchmarks/agent-runs/<out>.jsonl (resumable)."""
import argparse, json, sys, time
from pathlib import Path
from .. import llm, loop

HERE = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="agent"); ap.add_argument("--model", default=None); ap.add_argument("--think", action="store_true")
    ap.add_argument("--out", default=None); ap.add_argument("--only", default=None, help="comma-separated question ids")
    ap.add_argument("--questions", default=str(HERE / "benchmarks" / "agent-questions.json")); ap.add_argument("--max-steps", type=int, default=loop.MAX_STEPS)
    ap.add_argument("--num-ctx", type=int, default=8192)
    a = ap.parse_args()
    model = a.model or llm.MODEL
    out = HERE / "benchmarks" / "agent-runs" / f"{a.out or (a.mode + '_' + model.replace(':', '-') + ('_think' if a.think else ''))}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    Q = json.load(open(a.questions))
    if a.only: Q = [q for q in Q if q["id"] in a.only.split(",")]
    for scene in dict.fromkeys(q["scene"] for q in Q): loop.get_tools(scene)       # load encoder + index outside the timer
    t0 = time.time(); llm.chat([{"role": "user", "content": "hi"}], model=model, num_ctx=a.num_ctx); print(f"model warm-up {time.time()-t0:.1f}s", flush=True)
    for q in Q:
        if q["id"] in done: continue
        if a.mode == "agent": r = loop.answer(q["scene"], q["question"], model=model, think=a.think, max_steps=a.max_steps, num_ctx=a.num_ctx)
        else: r = loop.baseline(q["scene"], q["question"], model=model, num_ctx=a.num_ctx)
        r["id"] = q["id"]
        with open(out, "a") as f: f.write(json.dumps(r) + "\n")
        print(q["id"], f"{r['usage']['latency_s']}s", r["status"], "|", r["answer"][:100], r["citations"], flush=True)


if __name__ == "__main__":
    main()
