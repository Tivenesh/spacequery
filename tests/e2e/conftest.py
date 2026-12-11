"""Brings up the stack for the browser test if it is not already running: Postgres must be up (compose), API :8100,
fake worker, Next dev server :3100. Everything this fixture starts is stopped at the end (by PID)."""
import os, subprocess, sys, time
from pathlib import Path
import httpx, pytest

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe") if (ROOT / ".venv").exists() else sys.executable
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(str(ROOT / d) for d in ("common", "api", "worker")), HF_HUB_OFFLINE="1",
           SQ_PREVIEW_MAX_GAUSSIANS="100000", SQ_RATE_UPLOADS="200", PYTHONUNBUFFERED="1")
EVIDENCE = ROOT / ".evidence" / "phase2"


def up(url):
    try:
        return httpx.get(url, timeout=2).status_code < 500
    except Exception:
        return False


@pytest.fixture(scope="session")
def stack():
    procs = []

    def start(cmd, cwd, log, env=ENV):
        f = open(ROOT / "logs" / log, "w")
        procs.append(subprocess.Popen(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT))
    (ROOT / "logs").mkdir(exist_ok=True)
    if not up("http://127.0.0.1:8100/healthz"):
        start([PY, "-m", "uvicorn", "sqapi.asgi:app", "--host", "127.0.0.1", "--port", "8100"], ROOT, "e2e_api.log")
        start([PY, "-m", "sqworker", "--fake"], ROOT, "e2e_worker.log")
    if not up("http://localhost:3100/"):
        start(["npm.cmd", "run", "dev"], ROOT / "app", "e2e_web.log")
    for _ in range(120):
        h = None
        try:
            h = httpx.get("http://127.0.0.1:8100/healthz", timeout=2).json()
        except Exception:
            pass
        if h and h.get("text_model") and up("http://localhost:3100/"):
            break
        time.sleep(1)
    else:
        pytest.fail("stack did not come up")
    yield
    for p in procs:                                     # npm/uvicorn spawn children: kill the tree
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)


@pytest.fixture(scope="session")
def evidence():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    return EVIDENCE
