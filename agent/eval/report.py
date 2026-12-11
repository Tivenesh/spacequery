"""Build benchmarks/agent-results.{json,md} from benchmarks/agent-runs/*.jsonl (host python, no torch).
Usage: python -m agent.eval.report <run_name> [<run_name> ...]   (first = agent run, others compared)"""
import hashlib, json, math, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from .grade import grade_answer, citation_precision, first_number, yesno

HERE = Path(__file__).resolve().parents[2]
B = HERE / "benchmarks"


def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def load(name):
    return {r["id"]: r for r in map(json.loads, open(B / "agent-runs" / f"{name}.jsonl"))}


def evaluate(name, Q, match):
    runs = load(name); rows = []
    for q in Q:
        r = runs.get(q["id"])
        if r is None: continue
        ok = grade_answer(q, r["answer"])
        ok_c, n_c = citation_precision(q, r["citations"], match[q["scene"]]) if q["cite_categories"] else (0, 0)
        tr = r["tool_trace"]; tc = [t for t in tr if t["tool"] != "submit_answer"]
        rows.append(dict(id=q["id"], type=q["type"], scene=q["scene"], correct=bool(ok), cites=r["citations"], cite_ok=ok_c, cite_n=n_c,
                         absent_cites=len(r["citations"]) if q["type"] == "absent" else 0,
                         tool_calls=len(tc), tool_valid=sum(1 for t in tc if t["valid"]), status=r["status"],
                         ungrounded=len(r.get("ungrounded_citations", [])), latency=r["usage"]["latency_s"], tokens=r["usage"]["tokens"],
                         llm_calls=r["usage"]["llm_calls"], answer=r["answer"], question=q["question"], expected=q["expected"] if q["answer_kind"] != "open" else q["must_mention"],
                         tools_used=[t["tool"] for t in tc]))
    return rows


def summarize(rows):
    n = len(rows); k = sum(r["correct"] for r in rows); lo, hi = wilson(k, n)
    cn = sum(r["cite_n"] for r in rows); co = sum(r["cite_ok"] for r in rows)
    tc = sum(r["tool_calls"] for r in rows); tv = sum(r["tool_valid"] for r in rows)
    lat = np.array([r["latency"] for r in rows])
    return dict(n=n, correct=k, accuracy=round(k / n, 3) if n else None, ci95=[round(lo, 3), round(hi, 3)],
                cite_precision=round(co / cn, 3) if cn else None, cited_objects=cn,
                questions_with_citation=sum(1 for r in rows if r["cite_n"] > 0), tool_calls=tc, tool_validity=round(tv / tc, 3) if tc else None,
                absent_questions_with_citations=sum(1 for r in rows if r["absent_cites"] > 0), ungrounded_citations=sum(r["ungrounded"] for r in rows),
                latency_median_s=round(float(np.median(lat)), 2) if n else None, latency_p90_s=round(float(np.percentile(lat, 90)), 2) if n else None,
                latency_mean_s=round(float(lat.mean()), 2) if n else None,
                tokens_mean=round(float(np.mean([r["tokens"] for r in rows])), 0) if n else None, llm_calls_mean=round(float(np.mean([r["llm_calls"] for r in rows])), 2) if n else None,
                no_submit=sum(1 for r in rows if r["status"] == "no_submit"), step_limit=sum(1 for r in rows if r["status"] == "step_limit"))


def main(names):
    Q = json.load(open(B / "agent-questions.json"))
    match = json.load(open(B / "agent-gt-match.json"))
    res = {"questions_sha256": hashlib.sha256((B / "agent-questions.json").read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "n_questions": len(Q), "runs": {}}
    for name in names:
        rows = evaluate(name, Q, match)
        by = defaultdict(list)
        for r in rows: by[r["type"]].append(r)
        res["runs"][name] = dict(overall=summarize(rows), by_type={t: summarize(v) for t, v in by.items()},
                                 by_scene={s: summarize([r for r in rows if r["scene"] == s]) for s in dict.fromkeys(q["scene"] for q in Q)}, rows=rows)
    (B / "agent-results.json").write_text(json.dumps(res, indent=1))
    L = [f"# SpaceQuery phase 3: spatial QA agent, evaluation", "", f"Frozen question set: `benchmarks/agent-questions.json` ({len(Q)} questions, sha256 `{res['questions_sha256'][:16]}...`). Rubric: `agent/eval/grade.py`. Raw runs: `benchmarks/agent-runs/*.jsonl`.", ""]
    types = ["existence", "absent", "count", "spatial", "multihop"]
    L += ["## Accuracy (deterministic rubric), per run", "", "| run | overall | 95% CI | " + " | ".join(types) + " |", "|---|---|---|" + "---|" * len(types)]
    for name, r in res["runs"].items():
        o = r["overall"]; bt = r["by_type"]
        L.append(f"| {name} | {o['correct']}/{o['n']} = {o['accuracy']:.0%} | {o['ci95'][0]:.0%}-{o['ci95'][1]:.0%} | " + " | ".join(f"{bt[t]['correct']}/{bt[t]['n']}" if t in bt else "-" for t in types) + " |")
    L += ["", "## Other metrics", "", "| run | cite precision (cited objs) | qs with citations | absent qs that cited something | tool-call validity | median / p90 latency s | mean tokens | mean LLM calls | no_submit | step_limit |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["runs"].items():
        o = r["overall"]
        cp = f"{o['cite_precision']:.0%} ({o['cited_objects']})" if o["cite_precision"] is not None else "n/a"
        tv = f"{o['tool_validity']:.0%} of {o['tool_calls']}" if o["tool_validity"] is not None else "n/a (no tools)"
        L.append(f"| {name} | {cp} | {o['questions_with_citation']} | {o['absent_questions_with_citations']} | {tv} | {o['latency_median_s']} / {o['latency_p90_s']} | {int(o['tokens_mean'])} | {o['llm_calls_mean']} | {o['no_submit']} | {o['step_limit']} |")
    for name, r in res["runs"].items():
        L += ["", f"## Per question: {name}", "", "| id | type | ok | answer | cites (ok/n) | tools | s |", "|---|---|---|---|---|---|---|"]
        for x in r["rows"]:
            L.append(f"| {x['id']} | {x['type']} | {'Y' if x['correct'] else '**N**'} | {x['answer'][:90].replace('|', '/')} | {x['cite_ok']}/{x['cite_n']} | {','.join(x['tools_used']) or '-'} | {x['latency']} |")
    ana = B / "agent-analysis.md"
    if ana.exists(): L += ["", ana.read_text()]
    (B / "agent-results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main(sys.argv[1:])
