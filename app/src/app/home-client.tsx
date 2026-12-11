"use client";
import Link from "@/components/AppLink";
import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import { Btn } from "@/components/Btn";
import { DEMO } from "@/lib/demo";
import { ApiError, listScenes, uploadScene, type SceneRow } from "@/lib/api";
import { useReady } from "@/lib/ready";

const ACCEPT = ".mp4,.mov,.m4v,.webm,.mkv,.jpg,.jpeg,.png,video/*,image/*";
const fmtSize = (n: number) => (n > 2 ** 20 ? `${(n / 2 ** 20).toFixed(1)} MB` : `${Math.ceil(n / 1024)} KB`);

function StatusTag({ s }: { s: SceneRow }) {
  const label = s.status === "processing" ? `processing${s.current_stage ? ` · ${s.current_stage}` : ""}` : s.status;
  const color = s.status === "ready" ? "var(--c-accent)" : s.status === "failed" ? "var(--c-danger)" : "var(--c-text-1)";
  return <span className="tq-tag" style={{ color }} data-testid="scene-status">{label}</span>;
}

export default function Home() {
  useReady();
  const router = useRouter();
  const [files, setFiles] = useState<File[]>([]);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [pct, setPct] = useState(0);
  const [err, setErr] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const [scenes, setScenes] = useState<SceneRow[] | null>(null);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let alive = true;
    const tick = () => listScenes().then((s) => alive && setScenes(s)).catch(() => alive && setScenes((p) => p ?? []));
    tick();
    const t = setInterval(tick, 3000);
    return () => { alive = false; clearInterval(t); };
  }, []);

  const pick = useCallback((list: FileList | File[] | null) => {
    setErr(null);
    if (list) setFiles(Array.from(list));
  }, []);

  async function submit() {
    if (!files.length || busy) return;
    setBusy(true); setErr(null); setPct(0);
    try {
      const r = await uploadScene(files, name.trim(), setPct);
      router.push(`/jobs/${r.job_id}`);
    } catch (e) {
      const a = e as ApiError;
      setErr(a.status === 429 ? `Too many uploads. Try again in ${a.retryAfter ?? "a few"} s.` : a.message);
      setBusy(false);
    }
  }

  const total = files.reduce((a, f) => a + f.size, 0);
  return (
    <main className="sq-page">
      <section className="sq-hero">
        <p className="t-meta tq-eyebrow" style={{ color: "var(--c-accent)" }}>{DEMO ? "Static demo · precomputed scenes · no GPU, no LLM at runtime" : "Upload → queue → worker → index → search → ask"}</p>
        <h1 className="t-hero">Scan a room.<br />Search it in <span className="tq-hl">words</span>.</h1>
        <p className="t-lead" style={{ color: "var(--c-text-1)", maxWidth: "52ch" }}>
          {DEMO ? "Explore two reconstructed scenes: search for objects in words and see them pinned in 3D, or replay what the spatial-question agent answered."
                : "Drop a phone video or a set of photos. A worker builds a 3D Gaussian splat, lifts it into objects, and indexes them. Then type what you are looking for."}
        </p>
      </section>

      <section className="sq-grid">
        {DEMO ? (
          <div className="sq-card" data-testid="demo-card">
            <h2 className="t-meta">About this demo</h2>
            <p className="t-small" style={{ color: "var(--c-text-1)", margin: 0 }}>
              Two scenes from the LERF-OVS dataset, reconstructed and indexed by the SpaceQuery pipeline. Search runs in your browser over precomputed
              SigLIP 2 object embeddings (query phrases come from a fixed vocabulary). The Ask panel replays <strong>recorded</strong> runs of the real agent
              (qwen3:8b on an RTX 5060 laptop GPU); nothing is generated live. The full app takes an uploaded video, runs the GPU pipeline and answers any text.
            </p>
          </div>
        ) : (
        <div className="sq-card" data-testid="upload-card">
          <h2 className="t-meta">New scene</h2>
          <div
            className="sq-drop" data-drag={drag} role="button" tabIndex={0} aria-label="Choose a video or images"
            onClick={() => input.current?.click()}
            onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && input.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files); }}
          >
            <input ref={input} data-testid="file-input" type="file" multiple accept={ACCEPT} hidden onChange={(e) => pick(e.target.files)} />
            {files.length === 0 ? (
              <>
                <strong>Drop a video here</strong>
                <span className="t-small" style={{ color: "var(--c-text-2)" }}>or 3 to 400 photos. mp4, mov, webm, jpg, png.</span>
              </>
            ) : (
              <>
                <strong data-testid="picked">{files.length === 1 ? files[0].name : `${files.length} images`}</strong>
                <span className="t-small" style={{ color: "var(--c-text-2)" }}>{fmtSize(total)}</span>
              </>
            )}
          </div>
          <label className="t-meta" htmlFor="scene-name">Name (optional)</label>
          <input id="scene-name" className="sq-input" value={name} maxLength={80} onChange={(e) => setName(e.target.value)} placeholder="Kitchen, tea table…" />
          {busy && (
            <div className="sq-bar" role="progressbar" aria-valuenow={Math.round(pct * 100)} aria-valuemin={0} aria-valuemax={100}>
              <i style={{ width: `${Math.round(pct * 100)}%` }} />
            </div>
          )}
          {err && <p role="alert" className="t-small" style={{ color: "var(--c-danger)" }} data-testid="upload-error">{err}</p>}
          <Btn onClick={submit} disabled={!files.length || busy} data-testid="upload-submit">{busy ? `Uploading ${Math.round(pct * 100)}%` : "Upload and process"}</Btn>
        </div>
        )}

        <div className="sq-card">
          <h2 className="t-meta">{DEMO ? "Scenes" : "Recent scenes"}</h2>
          {scenes === null && <p className="t-small" style={{ color: "var(--c-text-2)" }}>Loading…</p>}
          {scenes?.length === 0 && <p className="t-small" style={{ color: "var(--c-text-2)" }}>Nothing yet. Upload your first scan.</p>}
          <ul className="sq-list" data-testid="scene-list">
            {scenes?.map((s) => (
              <li key={s.id}>
                <Link href={s.status === "ready" ? `/scenes/${s.id}` : s.job_id ? `/jobs/${s.job_id}` : `/scenes/${s.id}`} className="sq-row">
                  <span className="sq-row-name">{s.name}</span>
                  <span className="t-meta" style={{ color: "var(--c-text-2)" }}>{DEMO ? "LERF-OVS" : s.source_kind}{s.n_objects ? ` · ${s.n_objects} objects` : ""}</span>
                  <StatusTag s={s} />
                </Link>
              </li>
            ))}
          </ul>
        </div>
      </section>
    </main>
  );
}
