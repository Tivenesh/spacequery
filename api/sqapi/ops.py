"""/ops data: everything is a SQL aggregate over jobs / stage_metrics. No separate metrics store."""

COST_NOTE = ("GPU-seconds x a public on-demand NVIDIA L4 list price (Modal, $0.000206/s). Nothing is actually charged; "
             "all runs here use a local GPU or the fake replay worker.")


def summary(conn, l4_usd_per_hour: float, hours: int = 48):
    q = lambda sql, *a: conn.execute(sql, a).fetchall()
    totals = {r["status"]: r["n"] for r in q("SELECT status, count(*) AS n FROM jobs GROUP BY status")}
    over_time = q("""
        SELECT date_trunc('hour', created_at) AS bucket,
               count(*) FILTER (WHERE status = 'succeeded') AS succeeded,
               count(*) FILTER (WHERE status = 'failed') AS failed,
               count(*) FILTER (WHERE status = 'cancelled') AS cancelled,
               count(*) FILTER (WHERE status IN ('queued','running')) AS active
        FROM jobs WHERE created_at > now() - make_interval(hours => %s) GROUP BY 1 ORDER BY 1""", hours)
    stage_pct = q("""
        SELECT stage, mode, count(*) AS n,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY duration_s) AS p50,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY duration_s) AS p95,
               max(duration_s) AS max_s,
               percentile_cont(0.5) WITHIN GROUP (ORDER BY gpu_seconds) AS gpu_p50,
               percentile_cont(0.95) WITHIN GROUP (ORDER BY gpu_seconds) AS gpu_p95,
               max(peak_vram_mib) AS peak_vram_mib
        FROM stage_metrics WHERE outcome = 'done' GROUP BY stage, mode""")
    order = ["ingest", "poses", "splat", "masks", "lift", "embed", "export", "preview", "index"]
    stage_pct.sort(key=lambda r: (order.index(r["stage"]) if r["stage"] in order else 99, r["mode"]))
    per_scene = q("""
        SELECT m.scene_id, s.name, s.created_at, m.mode, sum(m.gpu_seconds) AS gpu_seconds, sum(m.duration_s) AS wall_s,
               max(m.peak_vram_mib) AS peak_vram_mib
        FROM stage_metrics m JOIN scenes s ON s.id = m.scene_id WHERE m.outcome = 'done'
        GROUP BY m.scene_id, s.name, s.created_at, m.mode ORDER BY s.created_at DESC LIMIT 30""")
    for r in per_scene:
        r["est_cost_usd"] = r["gpu_seconds"] / 3600.0 * l4_usd_per_hour
    failures = q("""
        SELECT COALESCE(data->>'kind', 'unknown') AS kind, left(COALESCE(data->>'error', ''), 140) AS reason,
               CASE message WHEN 'failed' THEN 'gave up' ELSE 'retried' END AS outcome, count(*) AS n
        FROM job_events WHERE kind = 'job' AND message IN ('retry scheduled', 'failed') AND data ? 'error'
        GROUP BY 1, 2, 3 ORDER BY n DESC LIMIT 20""")
    failed_stages = q("SELECT stage, count(*) AS n FROM stage_metrics WHERE outcome = 'failed' GROUP BY stage ORDER BY n DESC")
    queue = conn.execute("""SELECT count(*) FILTER (WHERE status = 'queued') AS queued, count(*) FILTER (WHERE status = 'running') AS running,
                                   EXTRACT(EPOCH FROM now() - min(created_at) FILTER (WHERE status = 'queued')) AS oldest_queued_s FROM jobs""").fetchone()
    gpu_scenes = [r for r in per_scene if r["gpu_seconds"] > 0]
    real = [r for r in gpu_scenes if r["mode"] == "real"]
    basis = "real" if real else "fake-replay"           # the fake worker replays phase-1 numbers: never let them dilute a real measurement
    gpu_scenes = real or gpu_scenes
    avg = (sum(r["gpu_seconds"] for r in gpu_scenes) / len(gpu_scenes)) if gpu_scenes else 0.0
    return {
        "totals": totals, "queue": queue, "jobs_over_time": over_time, "stage_percentiles": stage_pct,
        "scenes": per_scene, "failure_reasons": failures, "failed_stages": failed_stages,
        "cost": {"l4_usd_per_hour": l4_usd_per_hour, "avg_gpu_seconds_per_scan": avg,
                 "est_usd_per_scan": avg / 3600.0 * l4_usd_per_hour, "is_estimate": True, "basis": basis, "n_scans": len(gpu_scenes),
                 "note": COST_NOTE + (f" Averaged over {len(gpu_scenes)} real scan(s)." if basis == "real" else " No real scan yet: averaged over replayed fake runs.")},
    }
