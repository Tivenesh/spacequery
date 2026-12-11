"use client";
import { useEffect, useState } from "react";
import { opsSummary, type OpsSummary } from "@/lib/api";
import { useReady } from "@/lib/ready";

const fmt = (n: number | null | undefined, d = 1) => (n == null ? "–" : n >= 100 ? n.toFixed(0) : n.toFixed(d));
const usd = (n: number) => (n < 0.01 ? `$${n.toFixed(4)}` : `$${n.toFixed(2)}`);

function Kpi({ label, value, sub, tag }: { label: string; value: string; sub?: string; tag?: string }) {
  return (
    <div className="sq-card sq-kpi">
      <span className="t-meta" style={{ color: "var(--c-text-2)" }}>{label}</span>
      <strong className="t-h3" data-testid={`kpi-${label.toLowerCase().replace(/\W+/g, "-")}`}>{value}</strong>
      {tag && <span className="tq-tag">{tag}</span>}
      {sub && <span className="t-small" style={{ color: "var(--c-text-2)" }}>{sub}</span>}
    </div>
  );
}

function JobsChart({ rows }: { rows: OpsSummary["jobs_over_time"] }) {
  if (!rows.length) return <p className="t-small" style={{ color: "var(--c-text-2)" }}>No jobs in the window.</p>;
  const W = 640, H = 150, pad = 22, bw = Math.min(40, (W - pad * 2) / rows.length - 4);
  const max = Math.max(1, ...rows.map((r) => r.succeeded + r.failed + r.cancelled + r.active));
  const col = { succeeded: "var(--c-accent)", failed: "var(--c-danger)", cancelled: "var(--c-text-2)", active: "var(--c-text-1)" } as const;
  return (
    <svg viewBox={`0 0 ${W} ${H + 24}`} role="img" aria-label="Jobs per hour" className="sq-chart">
      <line x1={pad} x2={W - pad} y1={H} y2={H} stroke="var(--c-rule)" />
      {rows.map((r, i) => {
        const x = pad + i * ((W - pad * 2) / rows.length) + 2;
        let y = H;
        return (
          <g key={r.bucket}>
            {(["succeeded", "active", "cancelled", "failed"] as const).map((k) => {
              const h = (r[k] / max) * (H - 10);
              y -= h;
              return h > 0 ? <rect key={k} x={x} y={y} width={bw} height={h} fill={col[k]}><title>{`${k}: ${r[k]}`}</title></rect> : null;
            })}
            <text x={x + bw / 2} y={H + 14} textAnchor="middle" fontSize="10" fill="var(--c-text-2)">{new Date(r.bucket).getHours()}h</text>
          </g>
        );
      })}
      <text x={pad} y={10} fontSize="10" fill="var(--c-text-2)">max {max} jobs / hour</text>
    </svg>
  );
}

export default function Ops() {
  useReady();
  const [d, setD] = useState<OpsSummary | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    let alive = true;
    const t = () => opsSummary().then((x) => alive && setD(x)).catch((e) => alive && setErr(e.message));
    t();
    const i = setInterval(t, 5000);
    return () => { alive = false; clearInterval(i); };
  }, []);

  if (err) return <main className="sq-page"><p role="alert" style={{ color: "var(--c-danger)" }}>{err}</p></main>;
  if (!d) return <main className="sq-page"><p className="t-meta">Loading…</p></main>;
  const maxP95 = Math.max(1, ...d.stage_percentiles.map((s) => s.p95));
  const maxGpu = Math.max(1, ...d.scenes.map((s) => s.gpu_seconds));
  const hasFake = d.stage_percentiles.some((s) => s.mode === "fake");

  return (
    <main className="sq-page" data-testid="ops">
      <p className="t-meta tq-eyebrow" style={{ color: "var(--c-accent)" }}>Operations</p>
      <h1 className="t-h3">Pipeline health</h1>
      {hasFake && (
        <p className="sq-banner" data-kind="retry" data-testid="fake-banner">
          Some data comes from the <b>fake worker</b>: its durations are replay delays, its GPU-seconds and VRAM are replayed from the
          phase-1 teatime measurements (RTX 5060 Laptop). Rows are labelled by mode.
        </p>
      )}

      <div className="sq-kpis">
        <Kpi label="Succeeded" value={String(d.totals.succeeded ?? 0)} />
        <Kpi label="Failed" value={String(d.totals.failed ?? 0)} sub={`${d.totals.cancelled ?? 0} cancelled`} />
        <Kpi label="Queue" value={`${d.queue.queued} / ${d.queue.running}`} sub={d.queue.oldest_queued_s != null ? `oldest waiting ${fmt(d.queue.oldest_queued_s)} s` : "queued / running"} />
        <Kpi label="Est. cost per scan" value={usd(d.cost.est_usd_per_scan)} tag="estimate" sub={`${fmt(d.cost.avg_gpu_seconds_per_scan, 0)} GPU-s × $${d.cost.l4_usd_per_hour.toFixed(2)}/h (L4)`} />
      </div>

      <section className="sq-card">
        <h2 className="t-meta">Jobs over time (last 48 h)</h2>
        <JobsChart rows={d.jobs_over_time} />
        <p className="t-meta" style={{ color: "var(--c-text-2)" }}>
          <span style={{ color: "var(--c-accent)" }}>■</span> succeeded &nbsp; <span style={{ color: "var(--c-danger)" }}>■</span> failed &nbsp;
          <span style={{ color: "var(--c-text-2)" }}>■</span> cancelled &nbsp; <span style={{ color: "var(--c-text-1)" }}>■</span> active
        </p>
      </section>

      <section className="sq-card">
        <h2 className="t-meta">Stage duration percentiles</h2>
        <table className="sq-table" data-testid="stage-table">
          <thead><tr><th>Stage</th><th>Mode</th><th>n</th><th>p50 s</th><th>p95 s</th><th></th><th>GPU p50 s</th><th>Peak VRAM</th></tr></thead>
          <tbody>
            {d.stage_percentiles.map((s) => (
              <tr key={s.stage + s.mode}>
                <td><b>{s.stage}</b></td>
                <td><span className="tq-tag" style={{ color: s.mode === "fake" ? "var(--c-text-1)" : "var(--c-accent)" }}>{s.mode}</span></td>
                <td>{s.n}</td><td>{fmt(s.p50)}</td><td>{fmt(s.p95)}</td>
                <td style={{ width: "28%" }}><div className="sq-meter"><i style={{ width: `${(s.p95 / maxP95) * 100}%` }} /></div></td>
                <td>{s.gpu_p50 ? fmt(s.gpu_p50) : "–"}</td><td>{s.peak_vram_mib ? `${s.peak_vram_mib} MiB` : "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="sq-card">
        <h2 className="t-meta">GPU-seconds per scene</h2>
        <ul className="sq-list">
          {d.scenes.length === 0 && <li className="t-small" style={{ color: "var(--c-text-2)" }}>No finished stages yet.</li>}
          {d.scenes.map((s) => (
            <li key={s.scene_id + s.mode} className="sq-gpu-row">
              <span className="sq-row-name">{s.name}</span>
              <span className="tq-tag">{s.mode}</span>
              <div className="sq-meter"><i style={{ width: `${(s.gpu_seconds / maxGpu) * 100}%` }} /></div>
              <span className="t-meta">{fmt(s.gpu_seconds, 0)} s</span>
              <span className="t-meta" style={{ color: "var(--c-text-2)" }}>≈ {usd(s.est_cost_usd)} (est.)</span>
            </li>
          ))}
        </ul>
      </section>

      <section className="sq-card">
        <h2 className="t-meta">Failure reasons</h2>
        {d.failure_reasons.length === 0 ? <p className="t-small" style={{ color: "var(--c-text-2)" }}>None recorded.</p> : (
          <table className="sq-table" data-testid="failure-table">
            <thead><tr><th>Kind</th><th>Outcome</th><th>n</th><th>Reason</th></tr></thead>
            <tbody>{d.failure_reasons.map((f, i) => <tr key={i}><td>{f.kind}</td><td>{f.outcome}</td><td>{f.n}</td><td className="t-small">{f.reason}</td></tr>)}</tbody>
          </table>
        )}
      </section>

      <p className="t-small" style={{ color: "var(--c-text-2)", maxWidth: "80ch" }}>
        <b>Estimate:</b> {d.cost.note} Traces: <a href="http://localhost:16686" target="_blank" rel="noreferrer" style={{ color: "var(--c-accent)" }}>Jaeger UI</a> (service <code>sq-api</code>, <code>sq-worker</code>).
      </p>
    </main>
  );
}
