"""Postgres-native job queue.

Claim: UPDATE ... WHERE id = (SELECT ... FOR UPDATE SKIP LOCKED LIMIT 1). Concurrent workers never block each other and
never take the same row. A claim is a lease (lease_expires_at); the worker renews it from a heartbeat thread. A job
whose lease lapsed (worker killed) is claimable again until max_attempts is spent. Failure with attempts left goes back
to 'queued' with exponential backoff in run_after. Cancel: a queued job is cancelled at once; a running job gets
cancel_requested, which the worker sees on its next heartbeat and acknowledges.
"""
import json
from psycopg.types.json import Jsonb

STAGES = ["ingest", "poses", "splat", "masks", "lift", "embed", "export", "preview", "index"]
GPU_STAGES = {"splat", "masks", "lift", "embed"}      # stages that held the GPU in phase 1 (peak VRAM in report.json)
TERMINAL = ("succeeded", "failed", "cancelled")

_SCENE_SYNC = """
UPDATE scenes s SET status = CASE j.status WHEN 'queued' THEN 'queued' WHEN 'running' THEN 'processing'
                                 WHEN 'succeeded' THEN 'ready' WHEN 'failed' THEN 'failed' ELSE 'cancelled' END
FROM jobs j WHERE j.scene_id = s.id AND j.id = ANY(%s)
"""


def _sync(conn, job_ids):
    conn.execute(_SCENE_SYNC, (list(job_ids),))


def add_event(conn, job_id, kind, stage=None, message=None, data=None):
    conn.execute("INSERT INTO job_events (job_id, kind, stage, message, data) VALUES (%s,%s,%s,%s,%s)",
                 (job_id, kind, stage, message, Jsonb(data or {})))


def create_scene(conn, name, kind, n_inputs=0, input_bytes=0, meta=None):
    return conn.execute("INSERT INTO scenes (name, source_kind, n_inputs, input_bytes, meta) VALUES (%s,%s,%s,%s,%s) RETURNING id",
                        (name, kind, n_inputs, input_bytes, Jsonb(meta or {}))).fetchone()["id"]


def enqueue(conn, scene_id, max_attempts=3, traceparent=None, trace_id=None):
    jid = conn.execute("INSERT INTO jobs (scene_id, max_attempts, traceparent, trace_id) VALUES (%s,%s,%s,%s) RETURNING id",
                       (scene_id, max_attempts, traceparent, trace_id)).fetchone()["id"]
    add_event(conn, jid, "job", message="queued")
    _sync(conn, [jid])
    return jid


def reap_expired(conn):
    """Lease lapsed and nothing left to retry: close the job so it does not sit in 'running' forever."""
    with conn.transaction():
        rows = conn.execute("""
            UPDATE jobs SET status = CASE WHEN cancel_requested THEN 'cancelled' ELSE 'failed' END,
                   error = CASE WHEN cancel_requested THEN error ELSE 'lease expired with no attempts left (worker lost)' END,
                   error_kind = CASE WHEN cancel_requested THEN error_kind ELSE 'lease_expired' END,
                   finished_at = now(), locked_by = NULL
            WHERE status = 'running' AND lease_expires_at < now() AND (attempts >= max_attempts OR cancel_requested)
            RETURNING id, status""").fetchall()
        for r in rows:
            add_event(conn, r["id"], "job", message=r["status"] + " (lease expired)")
        if rows:
            _sync(conn, [r["id"] for r in rows])
    return len(rows)


def claim(conn, worker_id, lease_s=30):
    """Return the claimed job row (attempts already incremented) or None."""
    reap_expired(conn)
    with conn.transaction():
        row = conn.execute("""
            UPDATE jobs SET status = 'running', locked_by = %(w)s, lease_expires_at = now() + make_interval(secs => %(l)s),
                   attempts = attempts + 1, started_at = COALESCE(started_at, now()), error = NULL
            WHERE id = (
              SELECT id FROM jobs
              WHERE cancel_requested = false AND (
                    (status = 'queued' AND run_after <= now())
                 OR (status = 'running' AND lease_expires_at < now() AND attempts < max_attempts))
              ORDER BY run_after, created_at
              FOR UPDATE SKIP LOCKED LIMIT 1)
            RETURNING *""", {"w": worker_id, "l": lease_s}).fetchone()
        if row:
            add_event(conn, row["id"], "job", message="claimed", data={"worker": worker_id, "attempt": row["attempts"]})
            _sync(conn, [row["id"]])
    return row


def heartbeat(conn, job_id, worker_id, lease_s=30):
    """Renew the lease. Returns 'ok', 'cancel' (stop at the next safe point) or 'lost' (someone else owns it now)."""
    r = conn.execute("""UPDATE jobs SET lease_expires_at = now() + make_interval(secs => %s)
                        WHERE id = %s AND locked_by = %s AND status = 'running' RETURNING cancel_requested""",
                     (lease_s, job_id, worker_id)).fetchone()
    if r is None:
        return "lost"
    return "cancel" if r["cancel_requested"] else "ok"


def set_stage(conn, job_id, stage):
    conn.execute("UPDATE jobs SET current_stage = %s WHERE id = %s", (stage, job_id))


def complete(conn, job_id, worker_id):
    with conn.transaction():
        r = conn.execute("""UPDATE jobs SET status = 'succeeded', finished_at = now(), locked_by = NULL, current_stage = NULL
                            WHERE id = %s AND locked_by = %s AND status = 'running' RETURNING id""", (job_id, worker_id)).fetchone()
        if r:
            add_event(conn, job_id, "job", message="succeeded")
            _sync(conn, [job_id])
    return r is not None


def backoff_s(attempts, base, cap):
    return min(cap, base * 2 ** max(0, attempts - 1))


def fail(conn, job_id, worker_id, error, kind="error", retryable=True, base_s=5.0, cap_s=300.0):
    """Record a failed attempt. Returns 'retry' (requeued with backoff), 'failed' or 'lost'."""
    with conn.transaction():
        j = conn.execute("SELECT attempts, max_attempts FROM jobs WHERE id = %s AND locked_by = %s AND status = 'running' FOR UPDATE",
                         (job_id, worker_id)).fetchone()
        if j is None:
            return "lost"
        if retryable and j["attempts"] < j["max_attempts"]:
            wait = backoff_s(j["attempts"], base_s, cap_s)
            conn.execute("""UPDATE jobs SET status = 'queued', locked_by = NULL, lease_expires_at = NULL, error = %s, error_kind = %s,
                            run_after = now() + make_interval(secs => %s) WHERE id = %s""", (error[:2000], kind, wait, job_id))
            add_event(conn, job_id, "job", message="retry scheduled", data={"in_s": wait, "error": error[:300], "kind": kind, "attempt": j["attempts"]})
            out = "retry"
        else:
            conn.execute("""UPDATE jobs SET status = 'failed', locked_by = NULL, lease_expires_at = NULL, error = %s, error_kind = %s,
                            finished_at = now() WHERE id = %s""", (error[:2000], kind, job_id))
            add_event(conn, job_id, "job", message="failed", data={"error": error[:300], "kind": kind})
            out = "failed"
        _sync(conn, [job_id])
    return out


def cancel(conn, job_id):
    """Returns the resulting state: 'cancelled' (was queued), 'cancel_requested' (running), or the terminal status."""
    with conn.transaction():
        j = conn.execute("SELECT status FROM jobs WHERE id = %s FOR UPDATE", (job_id,)).fetchone()
        if j is None:
            return None
        if j["status"] == "queued":
            conn.execute("UPDATE jobs SET status = 'cancelled', finished_at = now(), cancel_requested = true WHERE id = %s", (job_id,))
            add_event(conn, job_id, "job", message="cancelled")
            _sync(conn, [job_id])
            return "cancelled"
        if j["status"] == "running":
            conn.execute("UPDATE jobs SET cancel_requested = true WHERE id = %s", (job_id,))
            add_event(conn, job_id, "job", message="cancel requested")
            return "cancel_requested"
        return j["status"]


def ack_cancel(conn, job_id, worker_id):
    with conn.transaction():
        r = conn.execute("""UPDATE jobs SET status = 'cancelled', finished_at = now(), locked_by = NULL, lease_expires_at = NULL
                            WHERE id = %s AND locked_by = %s AND status = 'running' RETURNING id""", (job_id, worker_id)).fetchone()
        if r:
            add_event(conn, job_id, "job", message="cancelled")
            _sync(conn, [job_id])
    return r is not None


def retry_scene(conn, scene_id, max_attempts=3, traceparent=None, trace_id=None):
    """New job for a scene whose last job failed or was cancelled. Stage caches make it resume, not restart."""
    return enqueue(conn, scene_id, max_attempts, traceparent, trace_id)


def record_metric(conn, job_id, scene_id, stage, outcome, attempt, mode, duration_s, gpu_seconds=0.0, peak_vram_mib=0):
    conn.execute("""INSERT INTO stage_metrics (job_id, scene_id, stage, outcome, attempt, mode, duration_s, gpu_seconds, peak_vram_mib)
                    VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                 (job_id, scene_id, stage, outcome, attempt, mode, duration_s, gpu_seconds, peak_vram_mib))
