#!/bin/bash
# API on the host (CPU text tower). Needs `docker compose -f deploy/compose.yaml up -d db` first.
cd "$(dirname "$0")/.."
R="$(pwd -W)"; export PYTHONPATH="$R/common;$R/api;$R/worker;$R" HF_HUB_OFFLINE=1 SQ_RATE_UPLOADS="${SQ_RATE_UPLOADS:-200}"
exec .venv/Scripts/python -m uvicorn sqapi.asgi:app --host 127.0.0.1 --port 8100 "$@"
