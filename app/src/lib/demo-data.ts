import type { AskAnswer, AskEvents, AskObj, Hit, OpsSummary, SceneRow, SceneView, SearchOut, TraceStep } from "./api";

type DemoObj = { obj_id: number; n_gaussians: number; n_views: number; box_min: number[]; box_max: number[]; center: number[]; crop: string };
type DemoScene = {
  id: string; name: string; status: string; n_objects: number; splat_url: string; bounds: SceneView["bounds"]; home: SceneView["home"];
  gaussians: { source: number; shown: number }; temp: number; dim: number; revision: string; objects: DemoObj[]; vocab: string[];
  neg: string; emb: string; vocab_emb: string;
};
export type Run = {
  id: string | null; type: string | null; scene: string; question: string; answer: string; citations: number[]; tool_trace: TraceStep[];
  status: string; model: string; usage: AskAnswer["usage"]; graded_correct: boolean | null;
};
type Loaded = { meta: DemoScene; emb: Float32Array; neg: Float32Array; vocab: Map<string, Float32Array> };

const cache = new Map<string, Promise<Loaded>>();
let runs: Promise<Run[]> | null = null;

function f16(b64: string): Float32Array {
  const bin = atob(b64), u = new Uint16Array(bin.length / 2);
  for (let i = 0; i < u.length; i++) u[i] = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) {
    const h = u[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    out[i] = e === 0 ? s * 2 ** -14 * (m / 1024) : e === 31 ? (m ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + m / 1024);
  }
  return out;
}
const norm = (q: string) => q.trim().toLowerCase().replace(/\s+/g, " ");

function load(id: string): Promise<Loaded> {
  let p = cache.get(id);
  if (!p) {
    p = fetch(`/demo/${id}/scene.json`).then((r) => { if (!r.ok) throw new Error(`demo scene ${id} not found`); return r.json(); }).then((meta: DemoScene) => {
      const v = f16(meta.vocab_emb), vocab = new Map<string, Float32Array>();
      meta.vocab.forEach((w, i) => vocab.set(norm(w), v.subarray(i * meta.dim, (i + 1) * meta.dim)));
      return { meta, emb: f16(meta.emb), neg: f16(meta.neg), vocab };
    });
    cache.set(id, p);
  }
  return p;
}

export const demoListScenes = async (): Promise<SceneRow[]> =>
  (await (await fetch("/demo/index.json")).json()).map((s: { id: string; name: string; n_objects: number }) =>
    ({ id: s.id, name: s.name, source_kind: "images", status: "ready", n_objects: s.n_objects, created_at: "", job_id: null, job_status: null, current_stage: null, attempts: null }));
export const demoGetScene = async (id: string): Promise<SceneView> => {
  const { meta } = await load(id);
  return { id, name: meta.name, status: "ready", n_objects: meta.n_objects, splat_url: meta.splat_url, job: null, bounds: meta.bounds, home: meta.home };
};
export const demoVocab = async (id: string) => (await load(id)).meta.vocab;
export const demoOps = async (): Promise<OpsSummary> => (await fetch("/demo/ops.json")).json();

/** Same arithmetic as the API (sqapi.textenc.relevancy): LERF relevancy = min over canonical negatives of softmax(T * [pos, neg])[pos]. */
function relevancy(pos: number, neg: number[], T: number) {
  let r = 1;
  for (const n of neg) r = Math.min(r, 1 / (1 + Math.exp(Math.max(-700, Math.min(700, T * (n - pos))))));
  return r;
}

export async function demoSearch(id: string, query: string, top_k = 6, threshold = 0.5): Promise<SearchOut> {
  const t0 = performance.now(), L = await load(id), { meta, emb, neg, vocab } = L, d = meta.dim;
  const q = vocab.get(norm(query));
  if (!q) throw new Error("This static demo only knows a fixed vocabulary of phrases (their text embeddings are precomputed). Pick a suggestion or a chip; the full app embeds any text on the server.");
  const dot = (a: Float32Array, ao: number, b: Float32Array, bo: number) => { let s = 0; for (let i = 0; i < d; i++) s += a[ao + i] * b[bo + i]; return s; };
  const rows: Hit[] = [];
  for (let k = 0; k < meta.objects.length; k++) {
    const cos = dot(emb, k * d, q, 0), ns = [0, 1, 2, 3].map((j) => dot(emb, k * d, neg, j * d));
    const o = meta.objects[k], rel = relevancy(cos, ns, meta.temp);
    rows.push({ obj_id: o.obj_id, relevancy: +rel.toFixed(4), cosine: +cos.toFixed(4), n_gaussians: o.n_gaussians, n_views: o.n_views, box_min: o.box_min, box_max: o.box_max, center: o.center, crops: [o.crop] });
  }
  rows.sort((a, b) => b.relevancy - a.relevancy || b.cosine - a.cosine);
  return { query, model: "siglip2-base-patch16-224 (precomputed query embedding)", revision: meta.revision, threshold, results: rows.filter((r) => r.relevancy >= threshold).slice(0, top_k), took_ms: performance.now() - t0 };
}

export async function demoRuns(scene: string): Promise<Run[]> {
  runs ??= fetch("/demo/agent-runs.json").then((r) => r.json());
  return (await runs).filter((r) => r.scene === scene);
}

const sleep = (ms: number, s?: AbortSignal) => new Promise<void>((res) => { const t = setTimeout(res, ms); s?.addEventListener("abort", () => { clearTimeout(t); res(); }); });

/** Replays a recorded run: tool steps appear one by one (paced, not at the original latency), then the answer with its citations. */
export async function replayAsk(scene: string, question: string, on: AskEvents, signal: AbortSignal) {
  const run = (await demoRuns(scene)).find((r) => r.question === question);
  if (!run) { on.error?.({ kind: "demo", message: "The demo can only replay the recorded questions. Pick one of the suggestions." }); return; }
  const { meta } = await load(scene);
  on.status?.({ state: "replay", message: "Replaying a recorded run…" });
  for (const t of run.tool_trace) {
    await sleep(450, signal);
    if (signal.aborted) return;
    if (t.tool !== "submit_answer") on.step?.(t);
  }
  await sleep(350, signal);
  const objects: AskObj[] = run.citations.flatMap((c) => {
    const o = meta.objects.find((x) => x.obj_id === c);
    return o ? [{ obj_id: o.obj_id, n_gaussians: o.n_gaussians, n_views: o.n_views, box_min: o.box_min, box_max: o.box_max, center: o.center, crops: [o.crop] }] : [];
  });
  const estimated: AskAnswer["estimated"] = [];
  if (run.tool_trace.some((t) => t.tool === "count" && t.valid))
    estimated.push({ kind: "count", note: "Counts are estimates: fragmented objects can be over- or under-counted (agent eval: 1 of 8 counts correct)." });
  if (run.tool_trace.some((t) => t.tool === "relation" && JSON.stringify(t.result).match(/left-of|right-of|behind|in-front-of/)) && /\b(left|right|behind|in front)\b/i.test(run.question + run.answer))
    estimated.push({ kind: "left_right", note: "Left/right/behind depend on one reference photo and noisy boxes; treat as an estimate." });
  on.answer?.({ answer: run.answer, citations: run.citations, objects, status: run.status, model: run.model, usage: run.usage, estimated });
}
