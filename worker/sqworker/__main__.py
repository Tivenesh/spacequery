import argparse, os, signal, sys
from sqcommon import config, logs, tracing, db
from .runner import Worker


def main():
    ap = argparse.ArgumentParser(prog="sqworker")
    ap.add_argument("--fake", action="store_true", help="replay data/teatime outputs, no GPU (same as SQ_WORKER_MODE=fake)")
    ap.add_argument("--real", action="store_true", help="run the phase-1 pipeline (needs the GPU image)")
    ap.add_argument("--once", action="store_true", help="process at most one job, then exit")
    ap.add_argument("--fail", default=os.environ.get("SQ_FAKE_FAIL", ""), help="fault injection, e.g. splat:1 = fail splat on attempt 1")
    a = ap.parse_args()
    if a.fake:
        os.environ["SQ_WORKER_MODE"] = "fake"
    if a.real:
        os.environ["SQ_WORKER_MODE"] = "real"
    s = config.get()
    logs.setup()
    tracing.setup(os.environ.get("OTEL_SERVICE_NAME", "sq-worker"), s.otlp_endpoint)
    db.migrate(s.database_url)
    plan = {k: int(v) for k, v in (p.split(":") for p in a.fail.split(",") if p)}
    w = Worker(s, fail_plan=plan)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if a.once:
        w.run_once()
    else:
        w.run_forever()


if __name__ == "__main__":
    main()
