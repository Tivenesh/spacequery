"use client";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useMemo, useReducer, useState } from "react";
import { Btn, LinkBtn } from "@/components/Btn";
import { API, cancelJob, getJob, retryScene, type JobEvent, type JobView } from "@/lib/api";
import { useReady } from "@/lib/ready";

const DEFAULT_STAGES = ["ingest", "poses", "splat", "masks", "lift", "embed", "export", "index"];
const BLURB: Record<string, string> = {
  ingest: "Decode the video into sharp frames",
  poses: "COLMAP camera poses (undistorted)",
  splat: "Train the 3D Gaussian splat",
  masks: "SAM 2 instance masks on keyframes",
  lift: "Lift 2D masks onto Gaussians, merge across views",
  embed: "SigLIP 2 embedding per object",
  export: "Boxes, crops, objects.json",
  index: "Write objects + vectors into pgvector",
};

type St = { status: "pending" | "running" | "done" | "skipped" | "failed"; pct?: number; msg?: string; dur?: number; gpu?: number; vram?: number };
type State = {
  stages: Record<string, St>; seen: number; log: JobEvent[]; attempt: number; end: string | null; live: string | null;
  banner: { kind: "retry" | "failed"; text: string } | null;
};
const init = (): State => ({ stages: {}, seen: 0, log: [], attempt: 0, end: null, live: null, banner: null });

function reduce(s: State, ev: JobEvent | { kind: "end"; status: string; id: number }): State {
  if (ev.kind === "end") return { ...s, end: (ev as { status: string }).status };
  const e = ev as JobEvent;
  if (e.id <= s.seen) return s;                          // reconnect replays are idempotent
  const n: State = { ...s, seen: e.id, stages: { ...s.stages }, log: [...s.log.slice(-60), e] };
  const st = e.stage ? n.stages[e.stage] : undefined;
  switch (e.kind) {
    case "stage_started": n.stages[e.stage!] = { status: "running", pct: 0 }; n.banner = null; break;
    case "stage_progress": n.stages[e.stage!] = { ...st, status: "running", pct: (e.data.pct as number) ?? st?.pct, msg: e.message ?? undefined }; break;
    case "stage_finished": n.stages[e.stage!] = { status: "done", pct: 100, dur: e.data.duration_s as number, gpu: e.data.gpu_seconds as number, vram: e.data.peak_vram_mib as number }; break;
    case "stage_skipped": n.stages[e.stage!] = { status: "skipped", msg: "cached" }; break;
    case "job":
      if (e.message === "claimed") { n.attempt = (e.data.attempt as number) ?? n.attempt; n.live = "running"; }
      if (e.message === "retry scheduled") n.live = "queued";
      if (e.message === "retry scheduled") {
        for (const [k, v] of Object.entries(n.stages)) if (v.status === "running") n.stages[k] = { ...v, status: "failed" };
        n.banner = { kind: "retry", text: `Attempt ${e.data.attempt} failed (${String(e.data.error).slice(0, 120)}). Retrying in ${Number(e.data.in_s).toFixed(0)} s, finished stages are skipped.` };
      }
      if (e.message === "failed") {
        for (const [k, v] of Object.entries(n.stages)) if (v.status === "running") n.stages[k] = { ...v, status: "failed" };
        n.banner = { kind: "failed", text: String(e.data.error ?? "failed") };
      }
      break;
  }
  return n;
}

const ICON: Record<St["status"], string> = { pending: "○", running: "◐", done: "●", skipped: "↷", failed: "✕" };

export default function JobPage() {
  useReady();
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [job, setJob] = useState<JobView | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [s, dispatch] = useReducer(reduce, undefined, init);

  useEffect(() => {
    let alive = true;
    getJob(id).then((j) => alive && setJob(j)).catch((e) => alive && setErr(e.message));
    const es = new EventSource(`${API}/jobs/${id}/events`);
    const kinds = ["job", "stage_started", "stage_progress", "stage_finished", "stage_skipped"];
    kinds.forEach((k) => es.addEventListener(k, (m) => dispatch(JSON.parse((m as MessageEvent).data))));
    es.addEventListener("end", (m) => {
      dispatch({ kind: "end", id: 0, status: JSON.parse((m as MessageEvent).data).status });
      getJob(id).then((j) => alive && setJob(j));
      es.close();
    });
    return () => { alive = false; es.close(); };
  }, [id]);

  const stages = job?.pipeline ?? DEFAULT_STAGES;
  const status = s.end ?? s.live ?? job?.status ?? "queued";
  const done = stages.filter((k) => ["done", "skipped"].includes(s.stages[k]?.status)).length;
  const gpu = useMemo(() => Object.values(s.stages).reduce((a, x) => a + (x.gpu ?? 0), 0), [s.stages]);

  return (
    <main className="sq-page">
      <p className="t-meta tq-eyebrow" style={{ color: "var(--c-accent)" }}>Job {id.slice(0, 8)}</p>
      <h1 className="t-h3" data-testid="job-status">
        {status === "succeeded" ? "Scene ready" : status === "failed" ? "Job failed" : status === "cancelled" ? "Job cancelled" : status === "queued" ? "Waiting for a worker" : "Processing"}
      </h1>
      {err && <p role="alert" style={{ color: "var(--c-danger)" }}>{err}</p>}
      {s.banner && (
        <p role="status" className="sq-banner" data-kind={s.banner.kind} data-testid="job-banner">{s.banner.text}</p>
      )}

      <div className="sq-grid sq-grid--job">
        <ol className="sq-timeline" data-testid="timeline">
          {stages.map((k) => {
            const x = s.stages[k] ?? { status: "pending" as const };
            return (
              <li key={k} data-status={x.status} data-stage={k}>
                <span className="sq-dot" aria-hidden="true">{ICON[x.status]}</span>
                <div className="sq-stage-main">
                  <div className="sq-stage-head">
                    <strong>{k}</strong>
                    <span className="t-meta">{x.status}{x.status === "running" && x.pct ? ` ${x.pct}%` : ""}</span>
                  </div>
                  <span className="t-small" style={{ color: "var(--c-text-2)" }}>{BLURB[k]}</span>
                  {x.status === "running" && <div className="sq-bar sq-bar--thin"><i style={{ width: `${x.pct ?? 5}%` }} /></div>}
                  {x.status === "done" && (
                    <span className="t-meta" style={{ color: "var(--c-text-1)" }}>
                      {x.dur?.toFixed(1)} s{x.gpu ? ` · GPU ${x.gpu.toFixed(0)} s` : ""}{x.vram ? ` · ${x.vram} MiB VRAM` : ""}
                    </span>
                  )}
                </div>
              </li>
            );
          })}
        </ol>

        <aside className="sq-card">
          <h2 className="t-meta">Run</h2>
          <dl className="sq-dl">
            <dt>Status</dt><dd>{status}</dd>
            <dt>Attempt</dt><dd>{s.attempt || job?.attempts || 0} / {job?.max_attempts ?? 3}</dd>
            <dt>Stages</dt><dd>{done} / {stages.length}</dd>
            <dt>GPU seconds</dt><dd>{gpu ? gpu.toFixed(0) : "–"}</dd>
            {job?.trace_id && <><dt>Trace</dt><dd className="t-meta" title="OpenTelemetry trace id (Jaeger)">{job.trace_id.slice(0, 12)}…</dd></>}
          </dl>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap" }}>
            {status === "succeeded" && job && <LinkBtn href={`/scenes/${job.scene_id}`}>Open scene</LinkBtn>}
            {["queued", "running"].includes(status) && <Btn variant="outline" size="sm" onClick={() => cancelJob(id)} data-testid="cancel">Cancel</Btn>}
            {["failed", "cancelled"].includes(status) && job && (
              <Btn size="sm" onClick={async () => router.push(`/jobs/${(await retryScene(job.scene_id)).job_id}`)}>Retry (resumes from cache)</Btn>
            )}
          </div>
        </aside>
      </div>

      <details className="sq-card" style={{ marginTop: 24 }}>
        <summary className="t-meta">Event log ({s.log.length})</summary>
        <pre className="sq-log" data-testid="event-log">
          {s.log.map((e) => `${e.ts.slice(11, 23)}  ${e.kind.padEnd(14)} ${(e.stage ?? "").padEnd(7)} ${e.message ?? ""}`).join("\n")}
        </pre>
      </details>
    </main>
  );
}
