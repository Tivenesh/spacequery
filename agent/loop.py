"""Agent loop: Ollama tool calling, bounded steps, structured JSON output with citations and a tool trace."""
import json, time
from pathlib import Path
from . import llm
from .scene import Scene
from .tools import Tools, SCHEMAS, SUBMIT, THRESH

MAX_STEPS = 8
SYSTEM = """You answer questions about a 3D scene reconstructed from photos. The scene is a set of 3D objects that have numeric ids but NO names, so you must use the tools to learn what exists and where.
Rules:
- Every fact in your answer must come from tool results. Do not answer from general knowledge or guesses.
- To check whether something exists, call find(query). If found is false (no confident match), the object is not in the scene: say so. Also read likely_labels of the top result: if they clearly name a different kind of object than the query, the match is spurious, so treat it as not found.
- For 'how many', call count(query) and start the answer with the number it reports.
- For positions use relation(a, b) and distance(a, b) with object ids from find/count. For 'what is next to X', find X then call nearby(id).
- Cite the object ids that support your answer.
- When you are done, call submit_answer(answer, citations) once. Keep the answer to one or two short sentences. Say 'not found' when the scene has no match."""

SUBMIT_FMT = {"type": "object", "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "integer"}}}, "required": ["answer", "citations"]}
_cache = {}


def threshold():
    p = Path(__file__).with_name("threshold.json")
    return json.loads(p.read_text())["thresh"] if p.exists() else THRESH


def get_tools(scene, enc=None):
    if scene not in _cache:
        if enc is None:
            from .textenc import TextEncoder
            enc = _cache.setdefault("__enc__", TextEncoder())
        _cache[scene] = Tools(Scene.load(scene), enc, threshold())
    return _cache[scene]


def _ids_in(x, out):
    if isinstance(x, dict):
        for k, v in x.items():
            if k == "id" and isinstance(v, int): out.add(v)
            elif k in ("a", "b") and isinstance(v, int): out.add(v)
            else: _ids_in(v, out)
    elif isinstance(x, list):
        for v in x: _ids_in(v, out)


def _call(tools, name, args):
    """-> (valid, result). Valid = known tool, dict args, passes validation and executes."""
    fn = getattr(tools, name, None) if name in {s["function"]["name"] for s in SCHEMAS} else None
    if fn is None:
        return False, {"error": f"unknown tool {name!r}; available: {[s['function']['name'] for s in SCHEMAS]}"}
    if isinstance(args, str):
        try: args = json.loads(args)
        except Exception: return False, {"error": "arguments must be a JSON object"}
    if not isinstance(args, dict):
        return False, {"error": "arguments must be a JSON object"}
    try:
        return True, fn(**args)
    except (TypeError, ValueError, KeyError) as e:
        return False, {"error": str(e)}


def answer(scene, question, model=None, max_steps=MAX_STEPS, think=False, tools=None, enc=None, num_ctx=8192, on_step=None):
    """-> {answer, citations:[object_id], tool_trace, ...}. Citations are restricted to ids that appeared in tool results."""
    tools = tools or get_tools(scene, enc)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    trace, seen, usage = [], set(), {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0}
    t0 = time.time(); status, final, nudged, prose = "step_limit", None, False, ""
    for step in range(max_steps + 1):
        last = step == max_steps
        offered = [SUBMIT] if last else SCHEMAS + [SUBMIT]
        if last: msgs.append({"role": "user", "content": "Step budget used up. Call submit_answer now with what you have."})
        r = llm.chat(msgs, offered, model=model, think=think, num_ctx=num_ctx)
        usage["llm_calls"] += 1
        usage["prompt_tokens"] += r.get("prompt_eval_count", 0); usage["completion_tokens"] += r.get("eval_count", 0)
        m = r["message"]; msgs.append(m)
        calls = m.get("tool_calls") or []
        if not calls:
            if not last:                      # model replied in prose: get the structured submission via JSON-constrained output
                r2 = llm.chat(msgs + [{"role": "user", "content": "Return your final answer now as JSON: {\"answer\": short answer, \"citations\": [supporting object ids from the tool results]}."}],
                              None, model=model, fmt=SUBMIT_FMT, think=think, num_ctx=num_ctx)
                usage["llm_calls"] += 1; usage["prompt_tokens"] += r2.get("prompt_eval_count", 0); usage["completion_tokens"] += r2.get("eval_count", 0)
                try:
                    j = json.loads(r2["message"]["content"])
                    final = {"answer": str(j["answer"]).strip(), "citations": [int(x) for x in j.get("citations", []) if str(x).lstrip("-").isdigit()]}
                    status = "ok_json"; break
                except Exception:
                    pass
            prose = (m.get("content") or "").strip()
            final = {"answer": prose or (m.get("content") or "").strip(), "citations": []}; status = "no_submit"; break
        done = False
        for c in calls:
            name, args = c["function"]["name"], c["function"].get("arguments", {})
            if name == "submit_answer":
                ok = isinstance(args, dict) and isinstance(args.get("answer"), str)
                cits = args.get("citations", []) if ok else []
                cits = [int(x) for x in cits if isinstance(x, (int, float, str)) and str(x).lstrip("-").isdigit()] if isinstance(cits, list) else []
                final = {"answer": args["answer"].strip() if ok else str(args), "citations": cits}
                trace.append({"step": step, "tool": name, "args": args, "valid": ok}); status = "ok"; done = True
                if on_step: on_step(trace[-1])
                break
            valid, res = _call(tools, name, args)
            if valid: _ids_in(res, seen)
            trace.append({"step": step, "tool": name, "args": args, "valid": valid, "result": res})
            if on_step: on_step(trace[-1])
            msgs.append({"role": "tool", "tool_name": name, "content": json.dumps(res)})
        if done: break
    if final is None: final = {"answer": "not found (agent produced no answer)", "citations": []}
    cits = [c for c in dict.fromkeys(final["citations"]) if c in seen]
    return {"scene": scene, "question": question, "answer": final["answer"], "citations": cits,
            "ungrounded_citations": [c for c in final["citations"] if c not in seen],
            "tool_trace": trace, "status": status, "model": model or llm.MODEL,
            "usage": {**usage, "latency_s": round(time.time() - t0, 2),
                      "tokens": usage["prompt_tokens"] + usage["completion_tokens"]}}


BASELINE_SYSTEM = """You answer questions about a 3D scene. You are given the full object list below (id, rough label guess, size, position in arbitrary scene units). You have no tools. Answer only from this list; if the list does not clearly contain the thing asked about, say 'not found'. Reply as JSON: {"answer": str, "citations": [object ids]}."""


def baseline(scene, question, model=None, max_objects=80, enc=None, num_ctx=8192):
    """No-tools baseline: the LLM gets the object list (ids, zero-shot label guesses, boxes) in the prompt and answers once."""
    tools = get_tools(scene, enc); s = tools.s
    ks = sorted([i for i in range(len(s.ids)) if s.valid[i]], key=lambda i: -s.ngauss[i])[:max_objects]
    lines = []
    for k in ks:
        tg = tools._tag(k)
        lines.append(f"id={int(s.ids[k])} label~{tg[0]['label']}({tg[0]['score']}) or {tg[1]['label']}({tg[1]['score']}) "
                     f"size={[round(float(v), 2) for v in s.size(k)]} center={[round(float(v), 2) for v in s.center[k]]}")
    msgs = [{"role": "system", "content": BASELINE_SYSTEM + "\n\nOBJECTS:\n" + "\n".join(lines)},
            {"role": "user", "content": question}]
    schema = {"type": "object", "properties": {"answer": {"type": "string"}, "citations": {"type": "array", "items": {"type": "integer"}}},
              "required": ["answer", "citations"]}
    t0 = time.time(); r = llm.chat(msgs, model=model, fmt=schema, num_ctx=num_ctx)
    try: out = json.loads(r["message"]["content"])
    except Exception: out = {"answer": r["message"].get("content", ""), "citations": []}
    ids = set(int(x) for x in s.ids)
    cits = [c for c in out.get("citations", []) if isinstance(c, int) and c in ids]
    pt, ct = r.get("prompt_eval_count", 0), r.get("eval_count", 0)
    return {"scene": scene, "question": question, "answer": str(out.get("answer", "")), "citations": cits, "tool_trace": [],
            "status": "baseline", "model": model or llm.MODEL,
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "llm_calls": 1, "latency_s": round(time.time() - t0, 2), "tokens": pt + ct}}
