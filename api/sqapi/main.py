import asyncio, json, logging, re, shutil, threading, time, uuid
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from pydantic import BaseModel, Field

from sqcommon import config, db, logs, queue as Q, tracing
from sqcommon.logs import log
from . import ops
from .llm_ctl import LlmCtl
from .ratelimit import SlidingWindowLimiter
from .textenc import TextEncoder, relevancy

L = logging.getLogger("sq.api")
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
CROP_RE = re.compile(r"^inst\d{4}_\d\.jpg$")


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=200)
    top_k: int = Field(5, ge=1, le=20)
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=300)


_REL_WORDS = ("left-of", "right-of", "behind", "in-front-of")


def estimated_flags(trace, question, answer):
    """Phase 3 eval: counts (1/8 right) and left/right (reversed once) are the weak skills; flag them as estimates in the UI."""
    flags = []
    if any(t["tool"] == "count" and t.get("valid") for t in trace):
        flags.append({"kind": "count", "note": "Counts are estimates: fragmented objects can be over- or under-counted (agent eval: 1 of 8 counts correct)."})
    used_rel = any(t["tool"] == "relation" and t.get("valid") and any(w in json.dumps(t.get("result", {})) for w in _REL_WORDS) for t in trace)
    if used_rel and re.search(r"\b(left|right|behind|in front|in-front)\b", (question + " " + answer).lower()):
        flags.append({"kind": "left_right", "note": "Left/right/behind depend on one reference photo and noisy boxes; treat as an estimate."})
    return flags


def sniff(head: bytes, ext: str) -> bool:
    """Magic bytes must agree with the claimed extension (the extension alone is attacker-controlled)."""
    if ext in {".mp4", ".mov", ".m4v"}:
        return head[4:8] == b"ftyp"
    if ext in {".webm", ".mkv"}:
        return head[:4] == b"\x1a\x45\xdf\xa3"
    if ext in {".jpg", ".jpeg"}:
        return head[:3] == b"\xff\xd8\xff"
    if ext == ".png":
        return head[:8] == b"\x89PNG\r\n\x1a\n"
    return False


def create_app(settings=None, encoder=None, llm_ctl=None) -> FastAPI:
    s = settings or config.get()
    logs.setup()
    tracing.setup("sq-api", s.otlp_endpoint)
    limiter = SlidingWindowLimiter(s.rate_limit_uploads, s.rate_limit_window_s)
    st = {"enc": encoder, "enc_err": None, "tools": {}}
    llm = llm_ctl if llm_ctl is not None else LlmCtl()
    ask_limiter = SlidingWindowLimiter(s.rate_limit_asks, s.rate_limit_window_s)
    ask_gate = threading.Semaphore(1)                  # one LLM question at a time: one GPU, one model

    @asynccontextmanager
    async def lifespan(app):
        s.scenes_dir.mkdir(parents=True, exist_ok=True)
        s.uploads_dir.mkdir(parents=True, exist_ok=True)
        db.migrate(s.database_url)
        app.state.pool = ConnectionPool(s.database_url, min_size=1, max_size=10, open=True,
                                        kwargs={"autocommit": True, "row_factory": dict_row})
        if st["enc"] is None:
            def load():                                   # 2-3 s; do not block startup, /healthz reports readiness
                try:
                    st["enc"] = TextEncoder(s.text_model_dir, s.text_model_revision)
                    log(L, "text encoder ready", revision=st["enc"].revision, temp=st["enc"].temp)
                except Exception as e:
                    st["enc_err"] = str(e); L.exception("text encoder failed")
            threading.Thread(target=load, daemon=True).start()
        yield
        app.state.pool.close()

    app = FastAPI(title="SpaceQuery API", version="0.2.0", lifespan=lifespan)
    app.state.settings = s
    app.add_middleware(CORSMiddleware, allow_origins=s.web_origins, allow_methods=["GET", "POST"], allow_headers=["*"],
                       expose_headers=["Retry-After"], max_age=600)

    # ---- request span + JSON access log (pure ASGI so SSE streams are not buffered) -------------------------------
    class Trace:
        def __init__(self, app): self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                return await self.app(scope, receive, send)
            t0, code = time.time(), 500
            method, path = scope["method"], scope["path"]
            with tracing.tracer("sq.api").start_as_current_span(f"{method} {path}", attributes={"http.method": method, "http.target": path}) as sp:
                async def snd(msg):
                    nonlocal code
                    if msg["type"] == "http.response.start":
                        code = msg["status"]
                        msg.setdefault("headers", []).append((b"x-trace-id", format(sp.get_span_context().trace_id, "032x").encode()))
                    await send(msg)
                try:
                    await self.app(scope, receive, snd)
                finally:
                    route = scope.get("route")
                    if route is not None:
                        sp.update_name(f"{method} {route.path}")
                    sp.set_attribute("http.status_code", code)
                    if path != "/healthz":
                        log(L, "request", method=method, path=path, status=code, ms=round((time.time() - t0) * 1000, 1))
    app.add_middleware(Trace)

    def conn_ctx():
        return app.state.pool.connection()

    def get_scene_or_404(c, sid):
        if not UUID_RE.match(sid):
            raise HTTPException(404, "scene not found")
        r = c.execute("SELECT * FROM scenes WHERE id = %s", (sid,)).fetchone()
        if not r:
            raise HTTPException(404, "scene not found")
        return r

    # ---- health ---------------------------------------------------------------------------------------------------
    @app.get("/healthz")
    def healthz():
        with conn_ctx() as c:
            c.execute("SELECT 1")
        return {"ok": True, "db": True, "text_model": st["enc"] is not None, "text_model_error": st["enc_err"],
                "worker_mode_hint": "fake" if s.fake else "real"}

    # ---- upload -------------------------------------------------------------------------------------------------------
    @app.post("/scenes", status_code=201)
    async def create_scene(request: Request):
        ip = request.client.host if request.client else "?"
        ok, retry = limiter.check(ip)
        if not ok:
            return JSONResponse({"detail": "upload rate limit exceeded"}, status_code=429, headers={"Retry-After": str(retry)})
        cl = request.headers.get("content-length")
        if cl is None:
            raise HTTPException(411, "Content-Length required")
        if int(cl) > s.max_total_mb * 2**20:
            raise HTTPException(413, f"request larger than {s.max_total_mb} MB")
        ctype = request.headers.get("content-type", "")
        if not ctype.startswith("multipart/form-data"):
            raise HTTPException(415, "multipart/form-data required")
        try:
            form = await request.form(max_files=s.max_images + 1, max_fields=10)
        except Exception as e:
            raise HTTPException(400, f"bad multipart body: {type(e).__name__}")
        files = [v for _, v in form.multi_items() if hasattr(v, "filename") and v.filename]
        name = str(form.get("name") or "").strip()[:80]
        try:
            return await anyio.to_thread.run_sync(lambda: _store_upload(files, name))
        finally:
            await form.close()

    def _store_upload(files, name):
        if not files:
            raise HTTPException(400, "no files")
        exts = [Path(f.filename).suffix.lower() for f in files]
        bad = [e for e in exts if e not in VIDEO_EXT | IMAGE_EXT]
        if bad:
            raise HTTPException(415, f"unsupported file type {bad[0]!r}; allowed: video {sorted(VIDEO_EXT)}, images {sorted(IMAGE_EXT)}")
        is_video = exts[0] in VIDEO_EXT
        if any((e in VIDEO_EXT) != is_video for e in exts):
            raise HTTPException(400, "send either one video or a set of images, not both")
        if is_video and len(files) != 1:
            raise HTTPException(400, "send exactly one video")
        if not is_video and not (s.min_images <= len(files) <= s.max_images):
            raise HTTPException(400, f"send {s.min_images} to {s.max_images} images (got {len(files)})")
        cap = (s.max_video_mb if is_video else s.max_image_mb) * 2**20
        total = 0
        for f, e in zip(files, exts):
            f.file.seek(0, 2); size = f.file.tell(); f.file.seek(0)
            if size == 0:
                raise HTTPException(400, f"{f.filename!r} is empty")
            if size > cap:
                raise HTTPException(413, f"{f.filename!r} is {size // 2**20} MB; limit is {cap // 2**20} MB")
            if not sniff(f.file.read(16), e):
                raise HTTPException(415, f"{f.filename!r} content does not match its {e} extension")
            f.file.seek(0); total += size
        with conn_ctx() as c:
            tp, tid = tracing.current_traceparent()
            sid = Q.create_scene(c, name or Path(files[0].filename).stem[:80] or "untitled", "video" if is_video else "images",
                                 len(files), total, {"original_names": [Path(f.filename).name[:120] for f in files][:50]})
            up = s.uploads_dir / str(sid)
            up.mkdir(parents=True, exist_ok=True)
            try:
                for i, (f, e) in enumerate(zip(files, exts)):
                    with open(up / f"{i:05d}{e}", "wb") as out:    # server-chosen names: nothing from the client reaches the path
                        shutil.copyfileobj(f.file, out, 1 << 20)
            except Exception:
                shutil.rmtree(up, ignore_errors=True)
                c.execute("DELETE FROM scenes WHERE id = %s", (sid,))
                raise
            jid = Q.enqueue(c, sid, s.max_attempts, tp, tid)
        log(L, "scene created", scene_id=str(sid), job_id=str(jid), kind="video" if is_video else "images", bytes=total)
        return {"scene_id": str(sid), "job_id": str(jid), "trace_id": tid}

    # ---- read APIs ------------------------------------------------------------------------------------------------
    def _job_view(j):
        if not j:
            return None
        return {k: (str(v) if k in ("id", "scene_id") else v) for k, v in j.items() if k not in ("traceparent", "locked_by")}

    @app.get("/scenes")
    def list_scenes(limit: int = 30):
        limit = max(1, min(limit, 100))
        with conn_ctx() as c:
            rows = c.execute("""
                SELECT s.id, s.name, s.source_kind, s.status, s.n_objects, s.created_at,
                       j.id AS job_id, j.status AS job_status, j.current_stage, j.attempts
                FROM scenes s LEFT JOIN LATERAL (SELECT * FROM jobs WHERE scene_id = s.id ORDER BY created_at DESC LIMIT 1) j ON true
                ORDER BY s.created_at DESC LIMIT %s""", (limit,)).fetchall()
        return [{**r, "id": str(r["id"]), "job_id": str(r["job_id"]) if r["job_id"] else None} for r in rows]

    @app.get("/scenes/{sid}")
    def get_scene(sid: str):
        with conn_ctx() as c:
            sc = get_scene_or_404(c, sid)
            job = c.execute("SELECT * FROM jobs WHERE scene_id = %s ORDER BY created_at DESC LIMIT 1", (sid,)).fetchone()
            b = c.execute("""SELECT percentile_cont(0.02) WITHIN GROUP (ORDER BY center[1]) AS x0, percentile_cont(0.98) WITHIN GROUP (ORDER BY center[1]) AS x1,
                                    percentile_cont(0.02) WITHIN GROUP (ORDER BY center[2]) AS y0, percentile_cont(0.98) WITHIN GROUP (ORDER BY center[2]) AS y1,
                                    percentile_cont(0.02) WITHIN GROUP (ORDER BY center[3]) AS z0, percentile_cont(0.98) WITHIN GROUP (ORDER BY center[3]) AS z1
                             FROM objects WHERE scene_id = %s""", (sid,)).fetchone()
        ready = sc["status"] == "ready" and sc["splat_file"]
        return {**{k: v for k, v in sc.items() if k != "id"}, "id": str(sc["id"]), "job": _job_view(job),
                "splat_url": f"/files/{sid}/{sc['splat_file']}" if ready else None, "home": sc["meta"].get("home"),
                "bounds": {"min": [b["x0"], b["y0"], b["z0"]], "max": [b["x1"], b["y1"], b["z1"]]} if b and b["x0"] is not None else None}

    @app.get("/scenes/{sid}/objects")
    def list_objects(sid: str, limit: int = 50):
        with conn_ctx() as c:
            get_scene_or_404(c, sid)
            return c.execute("""SELECT obj_id, n_gaussians, n_views, box_min, box_max, center FROM objects
                                WHERE scene_id = %s ORDER BY n_gaussians DESC LIMIT %s""", (sid, max(1, min(limit, 500)))).fetchall()

    @app.get("/jobs/{jid}")
    def get_job(jid: str):
        if not UUID_RE.match(jid):
            raise HTTPException(404, "job not found")
        with conn_ctx() as c:
            j = c.execute("SELECT * FROM jobs WHERE id = %s", (jid,)).fetchone()
            if not j:
                raise HTTPException(404, "job not found")
            m = c.execute("""SELECT stage, outcome, attempt, mode, duration_s, gpu_seconds, peak_vram_mib FROM stage_metrics
                             WHERE job_id = %s ORDER BY id""", (jid,)).fetchall()
        return {**_job_view(j), "stages": m, "pipeline": Q.STAGES}

    @app.post("/jobs/{jid}/cancel")
    def cancel_job(jid: str):
        if not UUID_RE.match(jid):
            raise HTTPException(404, "job not found")
        with conn_ctx() as c:
            r = Q.cancel(c, jid)
        if r is None:
            raise HTTPException(404, "job not found")
        return {"state": r}

    @app.post("/scenes/{sid}/retry", status_code=201)
    def retry_scene(sid: str):
        with conn_ctx() as c:
            get_scene_or_404(c, sid)
            last = c.execute("SELECT status FROM jobs WHERE scene_id = %s ORDER BY created_at DESC LIMIT 1", (sid,)).fetchone()
            if last and last["status"] in ("queued", "running", "succeeded"):
                raise HTTPException(409, f"latest job is {last['status']}")
            tp, tid = tracing.current_traceparent()
            return {"job_id": str(Q.retry_scene(c, sid, s.max_attempts, tp, tid))}

    @app.get("/jobs/{jid}/events")
    async def job_events(jid: str, request: Request, after: int = 0):
        """Server-Sent Events. The worker writes rows to job_events; this polls them (0.4 s) and streams new ones, then a final
        `end` event when the job is terminal. Resume with ?after=<id> or the Last-Event-ID header. Polling beats
        LISTEN/NOTIFY here: no extra connection per client, survives API restarts, trivially testable."""
        if not UUID_RE.match(jid):
            raise HTTPException(404, "job not found")
        after = max(after, int(request.headers.get("last-event-id", 0) or 0))

        def fetch(last):
            with conn_ctx() as c:
                ev = c.execute("SELECT id, ts, kind, stage, message, data FROM job_events WHERE job_id = %s AND id > %s ORDER BY id LIMIT 200",
                               (jid, last)).fetchall()
                j = c.execute("SELECT status, current_stage, attempts, error FROM jobs WHERE id = %s", (jid,)).fetchone()
            return ev, j

        ev0, j0 = await anyio.to_thread.run_sync(fetch, after)
        if j0 is None:
            raise HTTPException(404, "job not found")

        async def gen():
            last, idle = after, 0
            ev, j = ev0, j0
            while True:
                for e in ev:
                    last = e["id"]
                    yield f"id: {e['id']}\nevent: {e['kind']}\ndata: {json.dumps({**e, 'ts': e['ts'].isoformat()}, default=str)}\n\n"
                if j["status"] in Q.TERMINAL and not ev:
                    yield f"event: end\ndata: {json.dumps(j)}\n\n"
                    return
                if await request.is_disconnected():
                    return
                idle = 0 if ev else idle + 1
                if idle and idle % 35 == 0:
                    yield ": keepalive\n\n"
                await asyncio.sleep(0.4)
                ev, j = await anyio.to_thread.run_sync(fetch, last)
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ---- search ---------------------------------------------------------------------------------------------------
    @app.post("/scenes/{sid}/search")
    def search(sid: str, body: SearchIn):
        enc = st["enc"]
        if enc is None:
            raise HTTPException(503, st["enc_err"] or "text model still loading")
        t0 = time.time()
        with tracing.tracer("sq.api").start_as_current_span("search.encode"):
            q = enc.encode([body.query])[0]
        qv = db.vec(q)
        negs = [db.vec(n) for n in enc.neg]
        pool = max(40, body.top_k * 4)
        with tracing.tracer("sq.api").start_as_current_span("search.pgvector") as sp, conn_ctx() as c:
            sc = get_scene_or_404(c, sid)
            if sc["status"] != "ready":
                raise HTTPException(409, f"scene is {sc['status']}, not searchable yet")
            rows = c.execute("""
                SELECT obj_id, n_gaussians, n_views, box_min, box_max, center, crops,
                       1 - (embedding <=> %s::vector) AS cos,
                       1 - (embedding <=> %s::vector) AS n0, 1 - (embedding <=> %s::vector) AS n1,
                       1 - (embedding <=> %s::vector) AS n2, 1 - (embedding <=> %s::vector) AS n3
                FROM objects WHERE scene_id = %s ORDER BY embedding <=> %s::vector LIMIT %s""",
                             (qv, *negs, sid, qv, pool)).fetchall()
            sp.set_attribute("candidates", len(rows))
        out = []
        for r in rows:
            rel = relevancy(r["cos"], [r["n0"], r["n1"], r["n2"], r["n3"]], enc.temp)
            out.append({"obj_id": r["obj_id"], "relevancy": round(rel, 4), "cosine": round(float(r["cos"]), 4),
                        "n_gaussians": r["n_gaussians"], "n_views": r["n_views"], "box_min": r["box_min"], "box_max": r["box_max"],
                        "center": r["center"], "crops": [f"/files/{sid}/crops/{n}" for n in r["crops"]]})
        out.sort(key=lambda x: (-x["relevancy"], -x["cosine"]))
        hits = [o for o in out if o["relevancy"] >= body.threshold][:body.top_k]
        return {"query": body.query, "model": "siglip2-base-patch16-224", "revision": enc.revision, "threshold": body.threshold,
                "results": hits, "took_ms": round((time.time() - t0) * 1000, 1)}

    # ---- agent (phase 3 tools + local LLM) --------------------------------------------------------------------------
    class _AgentEnc:                                       # adapts the API's text tower to what agent.tools expects
        def __init__(self, e): self.e, self.temp = e, e.temp
        def texts(self, strs): return self.e.encode(list(strs))

    def agent_tools(sid):
        from agent.loop import threshold
        from agent.scene import Scene
        from agent.tools import Tools
        root = s.scenes_dir / sid
        obj = root / "objects.json"
        key = obj.stat().st_mtime_ns
        hit = st["tools"].get(sid)
        if hit and hit[0] == key:
            return hit[1]
        own = root / "src" / "sparse" / "0" / "images.bin"
        poses = own if own.exists() else s.fake_colmap / "images.bin"      # fake-mode scenes replay the teatime poses
        tools = Tools(Scene.load(sid, data=s.scenes_dir, poses=poses), _AgentEnc(st["enc"]), threshold())
        st["tools"][sid] = (key, tools)
        return tools

    @app.get("/llm/status")
    def llm_status():
        with conn_ctx() as c:
            busy = c.execute("SELECT count(*) AS n FROM jobs WHERE status = 'running'").fetchone()["n"] > 0
        up = llm.up()
        return {"up": up, "model": llm.model, "model_present": llm.has_model() if up else None, "can_start": bool(llm.container),
                "gpu_busy": busy and not s.fake}

    @app.post("/scenes/{sid}/ask")
    async def ask(sid: str, body: AskIn, request: Request):
        """Server-Sent Events: `status` (llm starting), one `step` per tool call, then `answer` {answer, citations, objects, estimated, usage}
        or `error` {kind, message}. Errors are events (HTTP 200) once the stream starts so the UI can show them in the chat."""
        ip = request.client.host if request.client else "?"
        ok, retry = ask_limiter.check(ip)
        if not ok:
            return JSONResponse({"detail": "too many questions, slow down"}, status_code=429, headers={"Retry-After": str(retry)})
        with conn_ctx() as c:
            sc = get_scene_or_404(c, sid)
            if sc["status"] != "ready":
                raise HTTPException(409, f"scene is {sc['status']}, not ready yet")
            running = c.execute("SELECT count(*) AS n FROM jobs WHERE status = 'running'").fetchone()["n"] > 0
        if st["enc"] is None:
            raise HTTPException(503, st["enc_err"] or "text model still loading")
        if not (s.scenes_dir / sid / "objects.json").exists():
            raise HTTPException(409, "scene has no object index")
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        put = lambda kind, data: loop.call_soon_threadsafe(q.put_nowait, (kind, data))
        question = body.question.strip()

        def work():
            from agent.loop import answer as agent_answer
            with tracing.tracer("sq.api").start_as_current_span("ask") as sp:
                if running and not s.fake:
                    return put("error", {"kind": "gpu_busy", "message": "A scan is using the GPU right now. Ask again when it finishes."})
                if not llm.up():
                    put("status", {"state": "starting_llm", "message": "Starting the language model (a few seconds, first question loads the weights)..."})
                ok2, msg = llm.ensure()
                if not ok2:
                    return put("error", {"kind": "llm_down", "message": msg})
                if not llm.has_model():
                    return put("error", {"kind": "model_missing", "message": f"Model {llm.model} is not pulled on the LLM server."})
                put("status", {"state": "thinking", "message": "Working on it"})
                got = ask_gate.acquire(timeout=120)
                if not got:
                    return put("error", {"kind": "busy", "message": "Another question is running; try again in a moment."})
                try:
                    tools = agent_tools(sid)
                    r = agent_answer(sid, question, tools=tools, model=llm.model, on_step=lambda t: put("step", t))
                    llm.touch()
                    sp.set_attribute("llm_calls", r["usage"]["llm_calls"]); sp.set_attribute("tokens", r["usage"]["tokens"])
                    objs = []
                    if r["citations"]:
                        with conn_ctx() as c:
                            for o in c.execute("""SELECT obj_id, n_gaussians, n_views, box_min, box_max, center, crops FROM objects
                                                  WHERE scene_id = %s AND obj_id = ANY(%s)""", (sid, r["citations"])).fetchall():
                                objs.append({**o, "crops": [f"/files/{sid}/crops/{n}" for n in o["crops"]]})
                        order = {c: i for i, c in enumerate(r["citations"])}
                        objs.sort(key=lambda o: order[o["obj_id"]])
                    put("answer", {"answer": r["answer"], "citations": r["citations"], "objects": objs, "status": r["status"], "model": r["model"],
                                   "usage": r["usage"], "estimated": estimated_flags(r["tool_trace"], question, r["answer"])})
                except Exception as e:
                    L.exception("ask failed")
                    put("error", {"kind": "internal", "message": f"{type(e).__name__}: {str(e)[:200]}"})
                finally:
                    ask_gate.release()

        async def gen():
            t = threading.Thread(target=work, daemon=True); t.start()
            while True:
                try:
                    kind, data = await asyncio.wait_for(q.get(), timeout=15)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        return
                    yield ": keepalive\n\n"
                    continue
                yield f"event: {kind}\ndata: {json.dumps(data, default=str)}\n\n"
                if kind in ("answer", "error"):
                    return
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    # ---- files (explicit allow-list: splat + crops only) --------------------------------------------------------------
    @app.get("/files/{sid}/{name}")
    def splat(sid: str, name: str):
        if not UUID_RE.match(sid) or name not in ("splat.ply", "splat_web.ply"):
            raise HTTPException(404)
        p = s.scenes_dir / sid / name
        if not p.exists():
            raise HTTPException(404, "splat not available")
        return FileResponse(p, media_type="application/octet-stream", headers={"Cache-Control": "public, max-age=3600"})

    @app.get("/files/{sid}/crops/{name}")
    def crop(sid: str, name: str):
        if not UUID_RE.match(sid) or not CROP_RE.match(name):
            raise HTTPException(404)
        p = s.scenes_dir / sid / "crops" / name
        if not p.exists():
            raise HTTPException(404)
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})

    # ---- ops ------------------------------------------------------------------------------------------------------
    @app.get("/ops/summary")
    def ops_summary(hours: int = 48):
        with conn_ctx() as c:
            return ops.summary(c, s.l4_usd_per_hour, max(1, min(hours, 24 * 30)))

    return app
