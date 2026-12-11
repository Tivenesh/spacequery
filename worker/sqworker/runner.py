import json, logging, os, socket, threading, time, uuid
from opentelemetry import context as otctx
from opentelemetry.trace import Status, StatusCode

from sqcommon import config, db, queue as Q, tracing
from sqcommon.logs import log
from .stages import Cancelled, Ctx, StageError, fake_stages, real_stages

L = logging.getLogger("sq.worker")


class Worker:
    def __init__(self, settings=None, worker_id=None, fail_plan=None, stages=None):
        self.s = settings or config.get()
        self.id = worker_id or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        self.fail_plan = fail_plan or {}
        self.stages = stages or (fake_stages() if self.s.fake else real_stages())
        self.mode = "fake" if self.s.fake else "real"
        self.conn = db.connect(self.s.database_url)

    # -- helpers ------------------------------------------------------------------------------------------------
    @staticmethod
    def _marker(ctx, stage):
        return ctx.scene_dir / ".stages" / f"{stage}.json"

    def _cached(self, ctx, st):
        m = self._marker(ctx, st.name)
        if not m.exists() or not all(p.exists() for p in st.outputs(ctx)):
            return False
        extra = getattr(st, "done_extra", None)
        return extra(ctx) if extra else True

    # -- loop ---------------------------------------------------------------------------------------------------
    def run_once(self):
        job = Q.claim(self.conn, self.id, self.s.lease_s)
        if not job:
            return None
        return self.process(job)

    def run_forever(self, poll_s=1.0):
        log(L, "worker started", worker=self.id, mode=self.mode)
        while True:
            try:
                if self.run_once() is None:
                    time.sleep(poll_s)
            except Exception:                      # DB blip: log and keep polling
                L.exception("worker loop error")
                time.sleep(poll_s * 3)
                try:
                    self.conn = db.connect(self.s.database_url)
                except Exception:
                    pass

    # -- one job ------------------------------------------------------------------------------------------------
    def process(self, job):
        jid, sid = job["id"], job["scene_id"]
        scene = self.conn.execute("SELECT * FROM scenes WHERE id = %s", (sid,)).fetchone()
        scene_dir = self.s.scenes_dir / str(sid)
        scene_dir.mkdir(parents=True, exist_ok=True)
        parent = tracing.context_from_traceparent(job["traceparent"])
        tok = otctx.attach(parent) if parent else None
        stop, state = threading.Event(), {"hb": "ok"}

        def hb_loop():                              # own connection: the main one is busy inside a stage
            c = db.connect(self.s.database_url)
            while not stop.wait(self.s.lease_s / 3):
                try:
                    r = Q.heartbeat(c, jid, self.id, self.s.lease_s)
                    if r != "ok":
                        state["hb"] = r
                except Exception:
                    L.exception("heartbeat failed")
            c.close()

        threading.Thread(target=hb_loop, daemon=True).start()
        span_cm = tracing.tracer("sq.worker").start_as_current_span("job.run", attributes={
            "job.id": str(jid), "scene.id": str(sid), "job.attempt": job["attempts"], "worker.id": self.id, "worker.mode": self.mode})
        span = span_cm.__enter__()
        log(L, "job claimed", job_id=str(jid), scene_id=str(sid), attempt=job["attempts"])

        def check_cancel():
            if state["hb"] == "cancel":
                raise Cancelled()
            if state["hb"] == "lost":
                raise Cancelled("lost")

        def emit(kind, stage, message, data=None):
            Q.add_event(self.conn, jid, kind, stage, message, data)

        ctx = Ctx(self.s, self.conn, job, scene, scene_dir, job["attempts"], check_cancel, emit, self.fail_plan)
        outcome = "ok"
        try:
            for st in self.stages:
                check_cancel()
                Q.set_stage(self.conn, jid, st.name)
                if self._cached(ctx, st):
                    emit("stage_skipped", st.name, "cached output found, skipping", {})
                    Q.record_metric(self.conn, jid, sid, st.name, "skipped", job["attempts"], self.mode, 0.0)
                    log(L, "stage skipped", job_id=str(jid), stage=st.name)
                    continue
                emit("stage_started", st.name, None, {"attempt": job["attempts"]})
                t0 = time.time()
                with tracing.tracer("sq.worker").start_as_current_span(f"stage.{st.name}", attributes={"stage": st.name, "job.id": str(jid)}) as sp:
                    try:
                        m = st.run(ctx)
                    except BaseException as e:
                        Q.record_metric(self.conn, jid, sid, st.name, "cancelled" if isinstance(e, Cancelled) else "failed",
                                        job["attempts"], self.mode, time.time() - t0)
                        raise
                    dur = time.time() - t0
                    sp.set_attribute("duration_s", dur)
                    sp.set_attribute("gpu_seconds", m.gpu_seconds)
                    sp.set_attribute("peak_vram_mib", m.peak_vram_mib)
                mk = self._marker(ctx, st.name)
                mk.parent.mkdir(parents=True, exist_ok=True)
                mk.write_text(json.dumps({"stage": st.name, "mode": self.mode, "at": time.time(), "job": str(jid)}))
                Q.record_metric(self.conn, jid, sid, st.name, "done", job["attempts"], self.mode, dur, m.gpu_seconds, m.peak_vram_mib)
                emit("stage_finished", st.name, None, {"duration_s": round(dur, 2), "gpu_seconds": m.gpu_seconds, "peak_vram_mib": m.peak_vram_mib})
                log(L, "stage done", job_id=str(jid), stage=st.name, duration_s=round(dur, 2))
            if not Q.complete(self.conn, jid, self.id):
                outcome = "lost"
        except Cancelled as e:
            if str(e) == "lost" or state["hb"] == "lost":
                outcome = "lost"                    # lease went to another worker: touch nothing
            else:
                Q.ack_cancel(self.conn, jid, self.id)
                outcome = "cancelled"
        except StageError as e:
            outcome = Q.fail(self.conn, jid, self.id, str(e), e.kind, e.retryable, self.s.backoff_base_s, self.s.backoff_cap_s)
            span.set_status(Status(StatusCode.ERROR, str(e)))
            log(L, "stage failed", job_id=str(jid), error=str(e), result=outcome)
        except Exception as e:                      # unexpected: still retryable up to max_attempts
            L.exception("job crashed")
            outcome = Q.fail(self.conn, jid, self.id, f"{type(e).__name__}: {e}", "crash", True, self.s.backoff_base_s, self.s.backoff_cap_s)
            span.set_status(Status(StatusCode.ERROR, str(e)))
        finally:
            stop.set()
            span.set_attribute("job.outcome", outcome)
            span_cm.__exit__(None, None, None)
            if tok:
                otctx.detach(tok)
        log(L, "job finished", job_id=str(jid), outcome=outcome)
        return outcome
