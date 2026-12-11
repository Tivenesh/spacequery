"use client";
/* eslint-disable @next/next/no-img-element */
import Link from "@/components/AppLink";
import { useParams } from "next/navigation";
import { FormEvent, useEffect, useRef, useState } from "react";
import { Btn } from "@/components/Btn";
import { DEMO } from "@/lib/demo";
import { demoRuns, demoVocab, replayAsk } from "@/lib/demo-data";
import { AskPanel } from "@/components/AskPanel";
import { ApiError, askScene, assetUrl, getScene, search, type AskObj, type Hit, type SceneView, type SearchOut } from "@/lib/api";
import { report } from "@/lib/load-progress";
import type { SceneViewer } from "@/lib/viewer";

const CHIPS_BY_SCENE: Record<string, string[]> = { figurines: ["rubber duck", "rubik's cube", "toy elephant", "apple", "pirate hat"] };
const DEFAULT_CHIPS = ["apple", "cookies", "tea cup", "stuffed bear", "sheep"];
const ASK_CHIPS = ["Is there an apple?", "What is on the plate?", "How many cookies are there?"];

export default function ScenePage() {
  const { id } = useParams<{ id: string }>();
  const [scene, setScene] = useState<SceneView | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [q, setQ] = useState("");
  const [res, setRes] = useState<SearchOut | null>(null);
  const [sel, setSel] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState<"search" | "ask">("search");
  const [vocab, setVocab] = useState<string[]>([]);
  const [demoQs, setDemoQs] = useState<string[]>([]);
  const [load, setLoad] = useState(0);
  const [viewerReady, setViewerReady] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null);
  const label = useRef<HTMLDivElement>(null);
  const viewer = useRef<SceneViewer | null>(null);

  useEffect(() => {
    report("regions");
    getScene(id).then(setScene).catch((e) => setErr(e.message));
    if (DEMO) { demoVocab(id).then(setVocab).catch(() => {}); demoRuns(id).then((r) => setDemoQs(r.map((x) => x.question))).catch(() => {}); }
  }, [id]);

  useEffect(() => {
    if (!scene?.splat_url || !canvas.current) { if (scene) report("splat"); return; }
    let dead = false;
    import("@/lib/viewer").then(({ SceneViewer }) => {
      if (dead || !canvas.current) return;
      const v = new SceneViewer(canvas.current, assetUrl(scene.splat_url!), label.current, (f) => { setLoad(f); report("splat", f * 0.92); });
      viewer.current = v;
      if (scene.bounds) v.frame(scene.bounds.min, scene.bounds.max, scene.home);
      v.ready.then(() => { if (!dead) { report("splat"); setViewerReady(true); } });
      (window as unknown as { __sqViewer?: SceneViewer }).__sqViewer = v;       // debugging handle, also used by the e2e test
    });
    return () => { dead = true; viewer.current?.dispose(); viewer.current = null; setViewerReady(false); };
  }, [scene]);

  function pick(h: Hit, hits: Hit[], text: string) {
    setSel(h.obj_id);
    viewer.current?.showHits(hits, h.obj_id, `${text} · ${(h.relevancy * 100).toFixed(0)}%`);
  }

  function cite(objs: AskObj[], selected: number | null, label: string) {
    if (!objs.length) { viewer.current?.clear(); return; }
    const hits: Hit[] = objs.map((o) => ({ ...o, relevancy: 1, cosine: 1 }));
    viewer.current?.showHits(hits, selected, label);
  }

  async function run(text: string) {
    const t = text.trim();
    if (!t || busy) return;
    setBusy(true); setErr(null); setQ(t);
    try {
      const r = await search(id, t, 6, 0.5);
      setRes(r);
      if (r.results.length) pick(r.results[0], r.results, t);
      else { setSel(null); viewer.current?.clear(); }
    } catch (e) {
      setErr((e as ApiError).message);
    } finally { setBusy(false); }
  }
  const onSubmit = (e: FormEvent) => { e.preventDefault(); void run(q); };

  if (scene && scene.status !== "ready") {
    return (
      <main className="sq-page">
        <h1 className="t-h3">{scene.name}</h1>
        <p style={{ color: "var(--c-text-1)" }}>This scene is {scene.status}.</p>
        {scene.job && <Btn onClick={() => (location.href = `/jobs/${scene.job!.id}`)}>View job</Btn>}
      </main>
    );
  }

  return (
    <main className="sq-viewer" data-testid="scene-viewer">
      <div className="sq-canvas-wrap">
        <canvas ref={canvas} className="sq-canvas" data-testid="splat-canvas" data-ready={viewerReady} />
        <div ref={label} className="sq-pin-label" data-testid="pin-label" />
        {!viewerReady && scene?.splat_url && (
          <div className="sq-loading t-meta" data-testid="splat-loading">Loading splat {Math.round(load * 100)}%</div>
        )}
      </div>

      <aside className="sq-panel">
        <Link href="/" className="t-meta" style={{ color: "var(--c-text-2)" }}>← All scenes</Link>
        <h1 className="t-h3" style={{ fontSize: "1.5rem" }}>{scene?.name ?? "Scene"}</h1>
        <p className="t-meta" style={{ color: "var(--c-text-2)" }}>{scene ? `${scene.n_objects} indexed objects` : ""}</p>

        <div className="sq-tabs" role="tablist">
          <button role="tab" type="button" className="sq-tab" aria-selected={tab === "search"} data-testid="tab-search" onClick={() => setTab("search")}>Search</button>
          <button role="tab" type="button" className="sq-tab" aria-selected={tab === "ask"} data-testid="tab-ask" onClick={() => setTab("ask")}>Ask</button>
        </div>
        {tab === "ask" && (
          DEMO ? (
            <AskPanel ask={(q, on, signal) => replayAsk(id, q, on, signal)} chips={demoQs} onCite={cite} freeText={false}
                      banner="Recorded run, qwen3:8b on RTX 5060. These are real agent runs from the evaluation (tool calls and answers as they happened, including wrong ones); nothing is generated live in this demo." />
          ) : (
            <AskPanel ask={(q, on, signal) => askScene(id, q, on, signal)} chips={ASK_CHIPS} onCite={cite} />
          )
        )}
        {tab === "search" && (<>
        <form onSubmit={onSubmit} className="sq-search" role="search">
          <input className="sq-input" aria-label="Search objects" data-testid="search-input" value={q} onChange={(e) => setQ(e.target.value)}
                 placeholder={DEMO ? "pick a phrase: apple, cookies…" : "apple, cookies, a red cup…"} maxLength={200} autoComplete="off" list={DEMO ? "demo-vocab" : undefined} />
          {DEMO && <datalist id="demo-vocab">{vocab.map((v) => <option key={v} value={v} />)}</datalist>}
          <Btn type="submit" size="sm" disabled={busy || !q.trim()} data-testid="search-submit">{busy ? "…" : "Search"}</Btn>
        </form>
        <div className="sq-chips">
          {(CHIPS_BY_SCENE[id] ?? DEFAULT_CHIPS).map((c) => <button key={c} type="button" className="tq-chip t-meta" onClick={() => run(c)}>{c}</button>)}
        </div>
        {err && <p role="alert" data-testid="search-error" className="t-small" style={{ color: "var(--c-danger)" }}>{err}</p>}

        {res && (
          <div data-testid="results">
            <p className="t-meta" style={{ color: "var(--c-text-2)" }} data-testid="result-meta">
              {res.results.length ? `${res.results.length} match${res.results.length > 1 ? "es" : ""}` : "No match above the threshold"} · {res.took_ms.toFixed(0)} ms
            </p>
            <ul className="sq-hits">
              {res.results.map((h) => (
                <li key={h.obj_id}>
                  <button type="button" className="sq-hit" data-selected={h.obj_id === sel} data-testid="hit" data-obj={h.obj_id}
                          onClick={() => pick(h, res.results, res.query)}>
                    {h.crops[0] ? <img src={assetUrl(h.crops[0])} alt="" width={64} height={64} /> : <span className="sq-nocrop" />}
                    <span className="sq-hit-main">
                      <span className="t-meta">object {h.obj_id}</span>
                      <span className="sq-meter"><i style={{ width: `${Math.round(h.relevancy * 100)}%` }} /></span>
                      <span className="t-meta" style={{ color: "var(--c-text-2)" }}>{(h.relevancy * 100).toFixed(0)}% · {h.n_gaussians.toLocaleString()} gaussians</span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
        </>)}
        {tab === "search" && (
        <p className="t-meta" style={{ color: "var(--c-text-2)", marginTop: "auto" }}>
          {DEMO ? "Drag to orbit, ctrl + wheel to zoom. Search = cosine over precomputed SigLIP 2 embeddings, computed in this browser." : "Drag to orbit, ctrl + wheel to zoom. Text is embedded by SigLIP 2 on the API (CPU), matched in pgvector."}
        </p>
        )}
      </aside>
    </main>
  );
}
