#!/bin/bash
# Usage: ./run.sh <command...>   e.g. ./run.sh python pipeline/smoke_gsplat.py
# Mounts this folder at /work (code, data, caches). GPU via NVIDIA runtime.
cd "$(dirname "$0")"
MSYS_NO_PATHCONV=1 docker run --rm --gpus all --shm-size=1g -e MAX_JOBS="${MAX_JOBS:-1}" -v "$(pwd -W):/work" -w /work spacequery:phase1 "$@"
