"""Queue semantics against a real Postgres (pgvector image): claim, lease, retry/backoff, cancel, concurrent workers."""
import threading, time
from sqcommon import db, queue as Q


def mk(conn, n=1, max_attempts=3):
    out = []
    for i in range(n):
        sid = Q.create_scene(conn, f"s{i}", "video")
        out.append(Q.enqueue(conn, sid, max_attempts))
    return out


def status(conn, jid):
    return conn.execute("SELECT * FROM jobs WHERE id = %s", (jid,)).fetchone()


def test_claim_is_fifo_and_empty_returns_none(conn):
    a, b = mk(conn, 2)
    assert Q.claim(conn, "w1")["id"] == a
    assert Q.claim(conn, "w1")["id"] == b
    assert Q.claim(conn, "w1") is None
    j = status(conn, a)
    assert j["status"] == "running" and j["attempts"] == 1 and j["locked_by"] == "w1"
    assert conn.execute("SELECT status FROM scenes WHERE id = %s", (j["scene_id"],)).fetchone()["status"] == "processing"


def test_concurrent_workers_never_double_claim(dsn, conn):
    ids = set(mk(conn, 40))
    claimed, lock = [], threading.Lock()

    def worker(name):
        c = db.connect(dsn)
        while True:
            j = Q.claim(c, name)
            if not j:
                break
            with lock:
                claimed.append(j["id"])
            time.sleep(0.002)
            Q.complete(c, j["id"], name)
        c.close()

    ts = [threading.Thread(target=worker, args=(f"w{i}",)) for i in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(claimed) == 40 and set(claimed) == ids          # each job exactly once
    assert conn.execute("SELECT count(*) AS n FROM jobs WHERE status = 'succeeded'").fetchone()["n"] == 40


def test_lease_expiry_lets_another_worker_take_over(conn):
    (jid,) = mk(conn)
    assert Q.claim(conn, "dead", lease_s=0.2)["id"] == jid
    assert Q.claim(conn, "alive", lease_s=30) is None            # lease still valid
    time.sleep(0.35)
    j = Q.claim(conn, "alive", lease_s=30)
    assert j["id"] == jid and j["attempts"] == 2 and j["locked_by"] == "alive"
    assert Q.heartbeat(conn, jid, "dead") == "lost"             # the old owner learns it lost the lease
    assert Q.complete(conn, jid, "dead") is False
    assert Q.complete(conn, jid, "alive") is True


def test_lease_expiry_exhausts_attempts_then_fails(conn):
    (jid,) = mk(conn, max_attempts=2)
    for _ in range(2):
        assert Q.claim(conn, "w", lease_s=0.1)
        time.sleep(0.2)
    assert Q.claim(conn, "w") is None
    j = status(conn, jid)
    assert j["status"] == "failed" and j["error_kind"] == "lease_expired"


def test_heartbeat_extends_lease(conn):
    (jid,) = mk(conn)
    Q.claim(conn, "w", lease_s=0.3)
    for _ in range(4):
        time.sleep(0.15)
        assert Q.heartbeat(conn, jid, "w", lease_s=0.3) == "ok"
    assert Q.claim(conn, "other") is None                       # 0.6 s elapsed, lease kept alive


def test_retry_with_backoff_then_failure(conn):
    (jid,) = mk(conn, max_attempts=2)
    j = Q.claim(conn, "w")
    assert Q.fail(conn, jid, "w", "boom", "x", base_s=60) == "retry"
    s = status(conn, jid)
    assert s["status"] == "queued" and s["error"] == "boom" and s["locked_by"] is None
    assert Q.claim(conn, "w") is None                           # backoff: run_after is 60 s ahead
    conn.execute("UPDATE jobs SET run_after = now() WHERE id = %s", (jid,))
    assert Q.claim(conn, "w")["attempts"] == 2
    assert Q.fail(conn, jid, "w", "boom2", "x", base_s=60) == "failed"      # attempts spent
    assert status(conn, jid)["status"] == "failed"
    assert conn.execute("SELECT status FROM scenes WHERE id = %s", (j["scene_id"],)).fetchone()["status"] == "failed"


def test_backoff_doubles_and_caps():
    assert [Q.backoff_s(a, 5, 100) for a in (1, 2, 3, 4, 6)] == [5, 10, 20, 40, 100]


def test_non_retryable_failure_is_final(conn):
    (jid,) = mk(conn)
    Q.claim(conn, "w")
    assert Q.fail(conn, jid, "w", "bad input", "bad_input", retryable=False) == "failed"


def test_cancel_queued_is_immediate(conn):
    (jid,) = mk(conn)
    assert Q.cancel(conn, jid) == "cancelled"
    assert Q.claim(conn, "w") is None
    assert Q.cancel(conn, jid) == "cancelled"                   # idempotent on terminal state


def test_cancel_running_is_cooperative(conn):
    (jid,) = mk(conn)
    Q.claim(conn, "w")
    assert Q.cancel(conn, jid) == "cancel_requested"
    assert status(conn, jid)["status"] == "running"
    assert Q.heartbeat(conn, jid, "w") == "cancel"
    assert Q.ack_cancel(conn, jid, "w") is True
    s = status(conn, jid)
    assert s["status"] == "cancelled" and s["finished_at"] is not None


def test_retry_scene_creates_new_job_for_same_scene(conn):
    (jid,) = mk(conn)
    sid = status(conn, jid)["scene_id"]
    Q.cancel(conn, jid)
    j2 = Q.retry_scene(conn, sid)
    assert j2 != jid and status(conn, j2)["scene_id"] == sid
    assert conn.execute("SELECT status FROM scenes WHERE id = %s", (sid,)).fetchone()["status"] == "queued"


def test_events_are_ordered(conn):
    (jid,) = mk(conn)
    Q.claim(conn, "w")
    Q.complete(conn, jid, "w")
    msgs = [e["message"] for e in conn.execute("SELECT message FROM job_events WHERE job_id = %s ORDER BY id", (jid,))]
    assert msgs == ["queued", "claimed", "succeeded"]
