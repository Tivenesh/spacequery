"""Stage implementations. Each stage has: name, outputs(ctx) -> paths that prove it ran, run(ctx) -> Metrics.
The runner skips a stage whose marker file and outputs both exist (idempotent resume after retry/crash)."""
import json, os, re, shutil, subprocess, sys, threading, time
from dataclasses import dataclass
from pathlib import Path

from sqcommon.indexer import index_scene


class Cancelled(Exception):
    pass


class StageError(Exception):
    def __init__(self, msg, retryable=True, kind="stage_error"):
        super().__init__(msg)
        self.retryable, self.kind = retryable, kind


@dataclass
class Metrics:
    gpu_seconds: float = 0.0
    peak_vram_mib: int = 0


@dataclass
class Ctx:
    s: object                    # Settings
    conn: object
    job: dict
    scene: dict
    scene_dir: Path
    attempt: int
    check_cancel: callable       # raises Cancelled
    emit: callable               # emit(kind, stage, message, data)
    fail_plan: dict


def _link_or_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)                     # same volume: instant, no extra disk for the 280 MB splat
    except OSError:
        shutil.copy2(src, dst)


# ---- fake mode: replay phase-1 outputs of one scene with realistic delays ---------------------------------------------
# Phase-1 wall seconds per stage on the RTX 5060 Laptop (data/teatime/report.json). ingest and poses were not measured in
# phase 1 (LERF-OVS ships poses); the numbers below are nominal CPU figures, labelled as such.
NOMINAL = {"ingest": (25.0, 0), "poses": (210.0, 0), "export": (3.0, 0), "index": (1.0, 0)}
REPORT_KEY = {"splat": "splat", "masks": "masks", "lift": "lift", "embed": "embed_siglip2"}


def _fake_report(s):
    p = s.fake_source / "report.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _sleep_with_progress(ctx: Ctx, stage: str, seconds: float, steps=5):
    t0 = time.time()
    steps = max(1, min(steps, int(seconds / 0.3)))
    for i in range(1, steps + 1):
        end = t0 + seconds * i / steps
        while time.time() < end:
            ctx.check_cancel()
            time.sleep(min(0.05, max(0.0, end - time.time())))
        if i < steps:
            ctx.emit("stage_progress", stage, f"{int(100 * i / steps)}%", {"pct": int(100 * i / steps)})


def _maybe_inject_failure(ctx: Ctx, stage: str):
    n = ctx.fail_plan.get(stage, 0)
    if ctx.attempt <= n:
        raise StageError(f"injected failure in {stage} (attempt {ctx.attempt}/{n})", retryable=True, kind="injected")


class FakeStage:
    def __init__(self, name, files=(), dirs=(), link=()):
        self.name, self.files, self.dirs, self.link = name, files, dirs, link

    def outputs(self, ctx):
        return [ctx.scene_dir / f for f in (*self.files, *self.link, *self.dirs)]

    def run(self, ctx: Ctx):
        rep = _fake_report(ctx.s)
        wall, vram = NOMINAL.get(self.name, (None, 0))
        gpu = 0.0
        if self.name in REPORT_KEY and REPORT_KEY[self.name] in rep:
            r = rep[REPORT_KEY[self.name]]
            wall, vram, gpu = r["wall_s"], r["peak_vram_alloc_mib"], r["wall_s"]
        delay = max(ctx.s.fake_min_s, (wall or 5.0) * ctx.s.fake_time_scale)
        _maybe_inject_failure(ctx, self.name)
        _sleep_with_progress(ctx, self.name, delay)
        src = ctx.s.fake_source
        for f in self.files:
            (ctx.scene_dir / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / f, ctx.scene_dir / f)
        for f in self.link:
            _link_or_copy(src / f, ctx.scene_dir / f)
        for d in self.dirs:
            shutil.copytree(src / d, ctx.scene_dir / d, dirs_exist_ok=True)
        # replayed figures: the phase-1 measurement stands in for GPU-seconds/VRAM (the fake run did not use the GPU)
        return Metrics(gpu_seconds=gpu, peak_vram_mib=int(vram))


class IndexStage:
    name = "index"

    def outputs(self, ctx):
        return [ctx.scene_dir / "objects.json"]

    def done_extra(self, ctx):
        r = ctx.conn.execute("SELECT count(*) AS n FROM objects WHERE scene_id = %s", (ctx.scene["id"],)).fetchone()
        return r["n"] > 0

    def run(self, ctx: Ctx):
        _maybe_inject_failure(ctx, "index")
        n = index_scene(ctx.conn, ctx.scene["id"], ctx.scene_dir)
        ctx.emit("stage_progress", "index", f"{n} objects indexed", {"objects": n})
        return Metrics()


class PreviewStage:
    """CPU only, both modes: keep the N most visible Gaussians so the browser can render the scene (a phone cannot draw 1.1 M)."""
    name = "preview"

    def outputs(self, ctx):
        return [ctx.scene_dir / "splat_web.ply"]

    def run(self, ctx: Ctx):
        from .plydecimate import decimate_ply
        _maybe_inject_failure(ctx, "preview")
        n_in, n_out = decimate_ply(ctx.scene_dir / "splat.ply", ctx.scene_dir / "splat_web.ply", ctx.s.preview_max)
        ctx.emit("stage_progress", "preview", f"{n_out:,} of {n_in:,} Gaussians kept", {"in": n_in, "out": n_out})
        self._home_camera(ctx)
        return Metrics()

    @staticmethod
    def _home_camera(ctx):
        """First camera for the viewer, from the capture's own COLMAP poses (stored in scenes.meta.home)."""
        import numpy as np
        from sqcommon.camera import home_camera
        from psycopg.types.json import Jsonb
        sparse = ctx.scene_dir / "src" / "sparse" / "0"
        if ctx.s.fake and not sparse.exists():
            sparse = ctx.s.fake_colmap                      # fake mode: poses shipped with the dataset being replayed
        rows = ctx.conn.execute("SELECT center FROM objects WHERE scene_id = %s", (ctx.scene["id"],)).fetchall()
        if not rows:                                        # index stage has not run yet: read the export instead
            import json
            rows = [{"center": o["center"]} for o in json.loads((ctx.scene_dir / "objects.json").read_text())["objects"]]
        home = home_camera(sparse, np.array([r["center"] for r in rows]))
        if home:
            ctx.conn.execute("UPDATE scenes SET meta = meta || %s WHERE id = %s", (Jsonb({"home": home}), ctx.scene["id"]))


def fake_stages():
    return [
        FakeStage("ingest"),                                              # nothing to copy; the marker is the output
        FakeStage("poses"),
        FakeStage("splat", link=("splat.ply",), files=("splat_metrics.txt",)),
        FakeStage("masks", files=("keyframes.txt",)),
        FakeStage("lift", files=("instances.npz", "instance_nodes.json")),
        FakeStage("embed", files=("embeddings_siglip2.npz",)),
        FakeStage("export", files=("objects.json", "report.json"), dirs=("crops",)),
        PreviewStage(),
        IndexStage(),
    ]


# ---- real mode: run the phase-1 pipeline (spacequery:phase1 image, GPU) -----------------------------------------------
IMG_EXT = {".jpg", ".jpeg", ".png"}


_GLOG = re.compile(r"^[IWEF]\d{8} ")
# per-stage wall-clock ceilings in seconds (a hung subprocess must not hold the GPU forever); override SQ_STAGE_TIMEOUT_S or SQ_TIMEOUT_<STAGE>_S
STAGE_TIMEOUT = {"ingest": 900, "poses": 5400, "splat": 3600, "masks": 3600, "lift": 900, "embed": 900, "export": 900}


def _run_sq(ctx: Ctx, stage: str, argv: list, module=False):
    """Run a pipeline CLI as a subprocess; stream stdout into throttled progress events; honour cancel by terminating."""
    env = dict(os.environ, SQ_WORK=os.environ.get("SQ_WORK", "/work"), PYTHONPATH=str(ctx.s.pipeline_dir), PYTHONUNBUFFERED="1")
    cmd = [sys.executable, "-m", argv[0], *argv[1:]] if module else [sys.executable, str(ctx.s.pipeline_dir / "sq.py"), *argv]
    p = subprocess.Popen(cmd, env=env, cwd=str(ctx.s.pipeline_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    last, tail = 0.0, []
    limit = float(os.environ.get(f"SQ_TIMEOUT_{stage.upper()}_S", os.environ.get("SQ_STAGE_TIMEOUT_S", STAGE_TIMEOUT.get(stage, 3600))))
    timed_out = threading.Event()                    # watchdog: fires even when the subprocess is silent
    def _kill():
        timed_out.set(); p.terminate()
    watchdog = threading.Timer(limit, _kill); watchdog.daemon = True; watchdog.start()
    try:
        for line in p.stdout:
            line = line.rstrip()
            tail = (tail + [line])[-20:]
            ctx.check_cancel()
            if time.time() - last > 2 and line and not _GLOG.match(line):       # COLMAP's glog lines are noise in the UI timeline
                last = time.time()
                ctx.emit("stage_progress", stage, line[:200], {})
        rc = p.wait()
    except Cancelled:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
        raise
    finally:
        watchdog.cancel()
    if timed_out.is_set():
        raise StageError(f"{stage} timed out after {int(limit)} s", retryable=False, kind="timeout")
    if rc == 3:       # pipeline's own "this input cannot be processed" code (poses_colmap.BAD_CAPTURE): retrying cannot help
        raise StageError(" | ".join(x for x in tail[-3:] if x.startswith(stage)) or f"{stage}: input not usable", retryable=False, kind="bad_input")
    if rc != 0:
        raise StageError(f"{stage} exited {rc}: " + " | ".join(tail[-5:]), retryable=True, kind="subprocess")


def _gpu_metrics(ctx, stage):
    p = ctx.scene_dir / "report.json"
    key = REPORT_KEY.get(stage)
    if key and p.exists():
        r = json.loads(p.read_text()).get(key)
        if r:
            return Metrics(gpu_seconds=float(r["wall_s"]), peak_vram_mib=int(r["peak_vram_alloc_mib"]))
    return Metrics()


class RealStage:
    def __init__(self, name):
        self.name = name

    def outputs(self, ctx):
        d = ctx.scene_dir
        return {"ingest": [d / "src" / "images"], "poses": [d / "src" / "sparse" / "0" / "cameras.bin"],
                "splat": [d / "splat.ply", d / "splat.pt"], "masks": [d / "keyframes.txt"],
                "lift": [d / "instances.npz"], "embed": [d / "embeddings_siglip2.npz"],
                "export": [d / "objects.json"]}[self.name]

    def run(self, ctx: Ctx):
        sc, sid = ctx.scene, str(ctx.scene["id"])
        up = ctx.s.uploads_dir / sid
        if self.name == "ingest":
            if sc["source_kind"] == "video":
                vids = [f for f in up.iterdir() if f.is_file()]
                _run_sq(ctx, "ingest", ["ingest", sid, "--video", str(vids[0])])
            else:
                out = ctx.scene_dir / "src" / "images"
                out.mkdir(parents=True, exist_ok=True)
                for i, f in enumerate(sorted(x for x in up.iterdir() if x.suffix.lower() in IMG_EXT)):
                    shutil.copy2(f, out / f"frame_{i + 1:05d}{f.suffix.lower()}")
            n = len(list((ctx.scene_dir / "src" / "images").glob("*")))
            if n < ctx.s.min_images:
                raise StageError(f"only {n} usable frames", retryable=False, kind="bad_input")
            return Metrics()
        if self.name == "poses":
            _run_sq(ctx, "poses", ["sq.poses_colmap", sid], module=True)
            return Metrics()
        args = {"splat": ["splat", sid, "--steps", os.environ.get("SQ_SPLAT_STEPS", "10000")],
                "masks": ["masks", sid, "--sam", "small", "--max-kf", "100"], "lift": ["lift", sid],
                "embed": ["embed", sid, "--models", "siglip2"], "export": ["export", sid, "--model", "siglip2"]}[self.name]
        _run_sq(ctx, self.name, args)
        return _gpu_metrics(ctx, self.name)


def real_stages():
    return [RealStage(n) for n in ("ingest", "poses", "splat", "masks", "lift", "embed", "export")] + [PreviewStage(), IndexStage()]
