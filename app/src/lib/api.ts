import { DEMO } from "./demo";
import * as demo from "./demo-data";
export const API = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8100";

export type SceneRow = {
  id: string; name: string; source_kind: "video" | "images"; status: string; n_objects: number; created_at: string;
  job_id: string | null; job_status: string | null; current_stage: string | null; attempts: number | null;
};
export type JobView = {
  id: string; scene_id: string; status: string; current_stage: string | null; attempts: number; max_attempts: number;
  error: string | null; error_kind: string | null; trace_id: string | null; cancel_requested: boolean;
  stages: { stage: string; outcome: string; attempt: number; mode: string; duration_s: number; gpu_seconds: number; peak_vram_mib: number }[];
  pipeline: string[];
};
export type SceneView = {
  id: string; name: string; status: string; n_objects: number; splat_url: string | null; job: JobView | null;
  bounds: { min: number[]; max: number[] } | null;
  home: { position: number[]; target: number[]; up: number[] } | null;
};
export type Hit = {
  obj_id: number; relevancy: number; cosine: number; n_gaussians: number; n_views: number;
  box_min: number[]; box_max: number[]; center: number[]; crops: string[];
};
export type SearchOut = { query: string; model: string; revision: string; threshold: number; results: Hit[]; took_ms: number };
export type JobEvent = { id: number; ts: string; kind: string; stage: string | null; message: string | null; data: Record<string, unknown> };

async function j<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(API + path, init);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail ?? msg; } catch { /* not json */ }
    throw new ApiError(r.status, typeof msg === "string" ? msg : JSON.stringify(msg), r.headers.get("retry-after"));
  }
  return r.json();
}
export class ApiError extends Error {
  constructor(public status: number, message: string, public retryAfter: string | null = null) { super(message); }
}

export const listScenes = () => (DEMO ? demo.demoListScenes() : j<SceneRow[]>("/scenes"));
export const getScene = (id: string) => (DEMO ? demo.demoGetScene(id) : j<SceneView>(`/scenes/${id}`));
export const getJob = (id: string) => j<JobView>(`/jobs/${id}`);
export const cancelJob = (id: string) => j<{ state: string }>(`/jobs/${id}/cancel`, { method: "POST" });
export const retryScene = (id: string) => j<{ job_id: string }>(`/scenes/${id}/retry`, { method: "POST" });
export const search = (sceneId: string, query: string, top_k = 5, threshold = 0.5) =>
  DEMO ? demo.demoSearch(sceneId, query, top_k, threshold) : j<SearchOut>(`/scenes/${sceneId}/search`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ query, top_k, threshold }) });
export const opsSummary = () => (DEMO ? demo.demoOps() : j<OpsSummary>("/ops/summary"));
export const assetUrl = (p: string) => (p.startsWith("http") || DEMO ? p : API + p);

/** XHR (not fetch) so the upload has real progress events. */
export function uploadScene(files: File[], name: string, onProgress: (f: number) => void): Promise<{ scene_id: string; job_id: string }> {
  return new Promise((resolve, reject) => {
    const fd = new FormData();
    if (name) fd.append("name", name);
    files.forEach((f) => fd.append("files", f, f.name));
    const x = new XMLHttpRequest();
    x.open("POST", API + "/scenes");
    x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    x.onerror = () => reject(new ApiError(0, "Could not reach the API"));
    x.onload = () => {
      let body: { detail?: unknown; scene_id?: string; job_id?: string } = {};
      try { body = JSON.parse(x.responseText); } catch { /* ignore */ }
      if (x.status === 201) resolve(body as { scene_id: string; job_id: string });
      else reject(new ApiError(x.status, typeof body.detail === "string" ? body.detail : x.statusText, x.getResponseHeader("retry-after")));
    };
    x.send(fd);
  });
}

export type OpsSummary = {
  totals: Record<string, number>;
  queue: { queued: number; running: number; oldest_queued_s: number | null };
  jobs_over_time: { bucket: string; succeeded: number; failed: number; cancelled: number; active: number }[];
  stage_percentiles: { stage: string; mode: string; n: number; p50: number; p95: number; max_s: number; gpu_p50: number; gpu_p95: number; peak_vram_mib: number }[];
  scenes: { scene_id: string; name: string; created_at: string; mode: string; gpu_seconds: number; wall_s: number; peak_vram_mib: number; est_cost_usd: number }[];
  failure_reasons: { kind: string; reason: string; outcome: string; n: number }[];
  failed_stages: { stage: string; n: number }[];
  cost: { l4_usd_per_hour: number; avg_gpu_seconds_per_scan: number; est_usd_per_scan: number; is_estimate: boolean; note: string };
};

// ---- Ask (agent) ---------------------------------------------------------------------------------------------------
export type TraceStep = { step: number; tool: string; args: Record<string, unknown>; valid: boolean; result?: unknown };
export type AskObj = { obj_id: number; n_gaussians: number; n_views: number; box_min: number[]; box_max: number[]; center: number[]; crops: string[] };
export type AskAnswer = {
  answer: string; citations: number[]; objects: AskObj[]; status: string; model: string;
  usage: { llm_calls: number; tokens: number; latency_s: number };
  estimated: { kind: string; note: string }[];
};
export type AskEvents = {
  status?: (s: { state: string; message: string }) => void;
  step?: (t: TraceStep) => void;
  answer?: (a: AskAnswer) => void;
  error?: (e: { kind: string; message: string }) => void;
};
export type LlmStatus = { up: boolean; model: string; model_present: boolean | null; can_start: boolean; gpu_busy: boolean };
export const llmStatus = () => j<LlmStatus>("/llm/status");

/** POST + Server-Sent Events over fetch (EventSource cannot POST). */
export async function askScene(sceneId: string, question: string, on: AskEvents, signal?: AbortSignal): Promise<void> {
  let r: Response;
  try {
    r = await fetch(`${API}/scenes/${sceneId}/ask`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ question }), signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") return;
    on.error?.({ kind: "network", message: "Could not reach the API." }); return;
  }
  if (!r.ok || !r.body) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail ?? msg; } catch { /* not json */ }
    on.error?.({ kind: "http", message: typeof msg === "string" ? msg : JSON.stringify(msg) }); return;
  }
  const rd = r.body.getReader(), dec = new TextDecoder();
  let buf = "", got = false;
  for (;;) {
    const { value, done } = await rd.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i: number;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      let ev = "message", data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) ev = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (!data) continue;
      const d = JSON.parse(data);
      if (ev === "answer" || ev === "error") got = true;
      (on as Record<string, ((x: unknown) => void) | undefined>)[ev]?.(d);
    }
  }
  if (!got) on.error?.({ kind: "network", message: "The connection closed before an answer arrived." });
}
