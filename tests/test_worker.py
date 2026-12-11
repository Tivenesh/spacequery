"""Worker + stages against Postgres, fake mode (replays data/teatime, no GPU): idempotent stage skip, retry resume, cancel."""
import threading, time
import pytest
from sqcommon import config, queue as Q
from sqworker.runner import Worker

pytestmark = pytest.mark.skipif(not (config.ROOT / "data" / "teatime" / "objects.json").exists(), reason="needs data/teatime outputs")


@pytest.fixture()
def settings(dsn, tmp_path):
    s = config.get()
    s.database_url, s.storage = dsn, tmp_path
    s.fake_time_scale, s.fake_min_s = 0.0, 0.02      # no artificial waiting
    s.backoff_base_s, s.lease_s = 0.0, 5.0
    return s


def new_job(conn, name="t"):
    sid = Q.create_scene(conn, name, "video")
    return sid, Q.enqueue(conn, sid)


def metrics(conn, jid):
    return conn.execute("SELECT stage, outcome FROM stage_metrics WHERE job_id = %s ORDER BY id", (jid,)).fetchall()


def test_full_fake_run_indexes_objects(conn, settings):
    sid, jid = new_job(conn)
    assert Worker(settings).run_once() == "ok"
    assert conn.execute("SELECT status FROM scenes WHERE id = %s", (sid,)).fetchone()["status"] == "ready"
    assert conn.execute("SELECT count(*) AS n FROM objects WHERE scene_id = %s", (sid,)).fetchone()["n"] == 265
    assert [m["outcome"] for m in metrics(conn, jid)] == ["done"] * len(Q.STAGES)
    assert (settings.scenes_dir / str(sid) / "splat.ply").exists()
    kinds = [e["kind"] for e in conn.execute("SELECT kind FROM job_events WHERE job_id = %s ORDER BY id", (jid,))]
    assert kinds.count("stage_started") == len(Q.STAGES) == kinds.count("stage_finished")


def test_second_job_for_same_scene_skips_every_stage(conn, settings):
    sid, j1 = new_job(conn)
    w = Worker(settings)
    w.run_once()
    j2 = Q.retry_scene(conn, sid)
    assert w.run_once() == "ok"
    assert [m["outcome"] for m in metrics(conn, j2)] == ["skipped"] * len(Q.STAGES)
    assert conn.execute("SELECT count(*) AS n FROM objects WHERE scene_id = %s", (sid,)).fetchone()["n"] == 265


def test_only_the_invalidated_stage_reruns(conn, settings):
    sid, j1 = new_job(conn)
    w = Worker(settings)
    w.run_once()
    (settings.scenes_dir / str(sid) / ".stages" / "embed.json").unlink()
    j2 = Q.retry_scene(conn, sid)
    w.run_once()
    got = {m["stage"]: m["outcome"] for m in metrics(conn, j2)}
    assert got["embed"] == "done" and [s for s, o in got.items() if o == "skipped"] == [s for s in got if s != "embed"]


def test_missing_output_invalidates_stage_even_with_marker(conn, settings):
    sid, _ = new_job(conn)
    w = Worker(settings)
    w.run_once()
    (settings.scenes_dir / str(sid) / "instances.npz").unlink()
    j2 = Q.retry_scene(conn, sid)
    w.run_once()
    assert {m["stage"]: m["outcome"] for m in metrics(conn, j2)}["lift"] == "done"


def test_failure_retries_and_resumes_from_cache(conn, settings):
    sid, jid = new_job(conn)
    w = Worker(settings, fail_plan={"lift": 1})
    assert w.run_once() == "retry"
    j = conn.execute("SELECT status, error_kind, attempts FROM jobs WHERE id = %s", (jid,)).fetchone()
    assert j["status"] == "queued" and j["error_kind"] == "injected"
    assert w.run_once() == "ok"
    rows = conn.execute("SELECT stage, outcome, attempt FROM stage_metrics WHERE job_id = %s ORDER BY id", (jid,)).fetchall()
    assert [(r["stage"], r["outcome"]) for r in rows if r["attempt"] == 1][-1] == ("lift", "failed")
    second = {r["stage"]: r["outcome"] for r in rows if r["attempt"] == 2}
    assert second["ingest"] == second["splat"] == second["masks"] == "skipped"          # resumed, not restarted
    assert second["lift"] == second["index"] == "done"


def test_failure_exhausts_attempts(conn, settings):
    sid, jid = new_job(conn)
    w = Worker(settings, fail_plan={"splat": 99})
    outcomes = [w.run_once() for _ in range(3)]
    assert outcomes == ["retry", "retry", "failed"]
    assert conn.execute("SELECT status FROM scenes WHERE id = %s", (sid,)).fetchone()["status"] == "failed"


def test_cancel_running_job(conn, dsn, settings):
    settings.fake_min_s = 1.5                       # make each stage long enough to cancel inside
    settings.lease_s = 0.6                          # heartbeat every 0.2 s sees the cancel quickly
    sid, jid = new_job(conn)
    w = Worker(settings)
    t = threading.Thread(target=w.run_once)
    t.start()
    for _ in range(100):
        if conn.execute("SELECT status FROM jobs WHERE id = %s", (jid,)).fetchone()["status"] == "running":
            break
        time.sleep(0.05)
    time.sleep(0.4)
    assert Q.cancel(conn, jid) == "cancel_requested"
    t.join(15)
    assert not t.is_alive()
    j = conn.execute("SELECT status FROM jobs WHERE id = %s", (jid,)).fetchone()
    assert j["status"] == "cancelled"
    assert conn.execute("SELECT status FROM scenes WHERE id = %s", (sid,)).fetchone()["status"] == "cancelled"
    assert any(m["outcome"] == "cancelled" for m in metrics(conn, jid))


def test_two_workers_share_a_backlog_without_overlap(conn, settings):
    jobs = [new_job(conn, f"s{i}")[1] for i in range(4)]
    ws = [Worker(settings, worker_id=f"w{i}") for i in range(2)]
    res = []

    def loop(w):
        while (r := w.run_once()) is not None:
            res.append(r)
    ts = [threading.Thread(target=loop, args=(w,)) for w in ws]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert res == ["ok"] * 4
    assert [r["attempts"] for r in conn.execute("SELECT attempts FROM jobs")] == [1] * 4
    assert {r["locked_by"] for r in conn.execute("SELECT locked_by FROM jobs")} == {None}
    assert len(jobs) == 4


# ---- real-mode subprocess runner: timeout and bad-input exit code (a stub sq.py stands in for the GPU pipeline) -------------
def _ctx(tmp_path, script):
    import types
    from sqworker import stages
    (tmp_path / "sq.py").write_text(script)
    s = types.SimpleNamespace(pipeline_dir=tmp_path)
    return stages, stages.Ctx(s, None, {}, {}, tmp_path, 1, lambda: None, lambda *a, **k: None, {})


def test_stage_timeout_kills_a_silent_hang(tmp_path, monkeypatch):
    stages, ctx = _ctx(tmp_path, "import time\ntime.sleep(60)\n")
    monkeypatch.setenv("SQ_STAGE_TIMEOUT_S", "1")
    t0 = time.time()
    with pytest.raises(stages.StageError) as e:
        stages._run_sq(ctx, "splat", ["splat", "x"])
    assert e.value.kind == "timeout" and not e.value.retryable and time.time() - t0 < 15


def test_bad_capture_exit_code_is_not_retryable(tmp_path):
    stages, ctx = _ctx(tmp_path, "import sys\nprint('poses: only 3 of 100 frames registered; capture is not reconstructable')\nsys.exit(3)\n")
    with pytest.raises(stages.StageError) as e:
        stages._run_sq(ctx, "poses", ["poses", "x"])
    assert e.value.kind == "bad_input" and not e.value.retryable and "not reconstructable" in str(e.value)


def test_crash_exit_code_is_retryable(tmp_path):
    stages, ctx = _ctx(tmp_path, "import sys\nsys.exit(1)\n")
    with pytest.raises(stages.StageError) as e:
        stages._run_sq(ctx, "splat", ["splat", "x"])
    assert e.value.kind == "subprocess" and e.value.retryable
