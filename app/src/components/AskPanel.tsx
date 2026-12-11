"use client";
/* eslint-disable @next/next/no-img-element */
import { FormEvent, useEffect, useRef, useState } from "react";
import { Btn } from "@/components/Btn";
import { assetUrl, type AskAnswer, type AskEvents, type AskObj, type TraceStep } from "@/lib/api";

type Turn = {
  id: number; q: string; status: string; steps: TraceStep[]; answer?: AskAnswer; error?: { kind: string; message: string }; done: boolean;
};
export type AskFn = (question: string, on: AskEvents, signal: AbortSignal) => Promise<void>;

const short = (x: unknown, n = 150) => { const s = JSON.stringify(x); return s.length > n ? s.slice(0, n) + "…" : s; };
export function summarize(t: TraceStep): string {
  const r = t.result as Record<string, unknown> | undefined;
  if (!r) return "";
  if ("error" in r) return String(r.error);
  if (t.tool === "find") { const rs = (r.results as { id: number; score: number }[]) ?? []; return `${r.found ? "found" : "no confident match"}; top ${rs.slice(0, 3).map((x) => `#${x.id} (${x.score})`).join(", ")}`; }
  if (t.tool === "count") return `count = ${r.count}`;
  if (t.tool === "relation") return String((r.a_relative_to_b as string[] | undefined)?.join(", "));
  if (t.tool === "distance") return `centres ${r.center_distance} apart, gap ${r.box_gap}`;
  if (t.tool === "nearby") return `${((r.nearby as unknown[]) ?? []).length} neighbours`;
  return short(r);
}

export function AskPanel({ ask, chips, banner, onCite, disabled, freeText = true }: {
  ask: AskFn; chips: string[]; banner?: string; disabled?: boolean; freeText?: boolean;
  onCite: (objs: AskObj[], selected: number | null, label: string) => void;
}) {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [sel, setSel] = useState<number | null>(null);
  const abort = useRef<AbortController | null>(null);
  const end = useRef<HTMLDivElement>(null);
  const n = useRef(0);
  useEffect(() => { end.current?.scrollIntoView({ block: "nearest" }); }, [turns]);
  useEffect(() => () => abort.current?.abort(), []);

  async function run(text: string) {
    const question = text.trim();
    if (!question || busy) return;
    setBusy(true); setQ(""); setSel(null);
    const id = ++n.current;
    const patch = (f: (t: Turn) => Turn) => setTurns((ts) => ts.map((t) => (t.id === id ? f(t) : t)));
    setTurns((ts) => [...ts, { id, q: question, status: "Sending…", steps: [], done: false }]);
    abort.current = new AbortController();
    try {
      await ask(question, {
        status: (s) => patch((t) => ({ ...t, status: s.message })),
        step: (s) => patch((t) => ({ ...t, steps: [...t.steps, s], status: `Called ${s.tool}…` })),
        answer: (a) => {
          patch((t) => ({ ...t, answer: a, done: true }));
          if (a.objects.length) { setSel(a.objects[0].obj_id); onCite(a.objects, a.objects[0].obj_id, `cited · object ${a.objects[0].obj_id}`); }
          else onCite([], null, "");
        },
        error: (e) => patch((t) => ({ ...t, error: e, done: true })),
      }, abort.current.signal);
    } finally {
      patch((t) => (t.done ? t : { ...t, done: true }));
      setBusy(false);
    }
  }
  const onSubmit = (e: FormEvent) => { e.preventDefault(); void run(q); };
  const cite = (a: AskAnswer, o: AskObj) => { setSel(o.obj_id); onCite(a.objects, o.obj_id, `cited · object ${o.obj_id}`); };

  return (
    <div className="sq-ask" data-testid="ask-panel">
      {banner && <p className="sq-banner t-small" data-testid="ask-banner">{banner}</p>}
      <div className="sq-chat" data-testid="chat" aria-live="polite">
        {turns.length === 0 && <p className="t-small" style={{ color: "var(--c-text-2)" }}>Ask about what is in the scene and where. The answer is built from tool calls over the indexed objects; every citation is pinned in 3D.</p>}
        {turns.map((t) => (
          <div key={t.id} className="sq-turn" data-testid="turn">
            <p className="sq-q" data-testid="ask-question">{t.q}</p>
            {!t.done && <p className="t-meta sq-status" data-testid="ask-status">{t.status}</p>}
            {t.steps.length > 0 && (
              <details className="sq-trace" open={!t.done} data-testid="trace">
                <summary className="t-meta">Tool trace · {t.steps.length} call{t.steps.length > 1 ? "s" : ""}</summary>
                <ol>
                  {t.steps.map((s, i) => (
                    <li key={i} data-testid="trace-step">
                      <code>{s.tool}({Object.values(s.args).map((v) => JSON.stringify(v)).join(", ")})</code>
                      <span className="t-meta">{s.valid ? summarize(s) : "invalid call"}</span>
                    </li>
                  ))}
                </ol>
              </details>
            )}
            {t.error && (
              <p role="alert" className="sq-err t-small" data-testid="ask-error" data-kind={t.error.kind}>
                {t.error.message}
                {(t.error.kind === "llm_down" || t.error.kind === "network" || t.error.kind === "busy" || t.error.kind === "gpu_busy") && (
                  <> <button type="button" className="sq-link" onClick={() => run(t.q)} disabled={busy}>Retry</button></>
                )}
              </p>
            )}
            {t.answer && (
              <div className="sq-answer" data-testid="ask-answer">
                <p>{t.answer.answer}</p>
                {t.answer.estimated.map((e) => (
                  <p key={e.kind} className="sq-est t-meta" data-testid="estimated-tag" data-kind={e.kind}><span className="tq-tag">estimated</span> {e.note}</p>
                ))}
                {t.answer.objects.length > 0 && (
                  <ul className="sq-cites">
                    {t.answer.objects.map((o) => (
                      <li key={o.obj_id}>
                        <button type="button" className="sq-hit" data-selected={o.obj_id === sel} data-testid="cite" data-obj={o.obj_id} onClick={() => cite(t.answer!, o)}>
                          {o.crops[0] ? <img src={assetUrl(o.crops[0])} alt="" width={64} height={64} /> : <span className="sq-nocrop" />}
                          <span className="sq-hit-main"><span className="t-meta">object {o.obj_id}</span><span className="t-meta" style={{ color: "var(--c-text-2)" }}>{o.n_views} views · {o.n_gaussians.toLocaleString()} gaussians</span></span>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
                <p className="t-meta" style={{ color: "var(--c-text-2)" }}>{t.answer.model} · {t.answer.usage.llm_calls} LLM calls · {t.answer.usage.latency_s.toFixed(1)} s</p>
              </div>
            )}
          </div>
        ))}
        <div ref={end} />
      </div>
      {freeText ? (
        <div className="sq-chips">
          {chips.map((c) => <button key={c} type="button" className="tq-chip t-meta" disabled={busy || disabled} onClick={() => run(c)}>{c}</button>)}
        </div>
      ) : (
        <div className="sq-qlist" data-testid="question-list">
          <p className="t-meta" style={{ color: "var(--c-text-2)", margin: 0 }}>Recorded questions</p>
          {chips.map((c) => <button key={c} type="button" className="sq-qbtn" data-testid="recorded-q" disabled={busy || disabled} onClick={() => run(c)}>{c}</button>)}
        </div>
      )}
      {freeText && <form onSubmit={onSubmit} className="sq-search">
        <input className="sq-input" aria-label="Ask a question" data-testid="ask-input" value={q} onChange={(e) => setQ(e.target.value)}
               placeholder="what is on the plate?" maxLength={300} autoComplete="off" disabled={disabled} />
        <Btn type="submit" size="sm" disabled={busy || disabled || !q.trim()} data-testid="ask-submit">{busy ? "…" : "Ask"}</Btn>
      </form>}
    </div>
  );
}
