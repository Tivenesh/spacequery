#!/bin/bash
# Fake-mode worker on the host (no GPU). Extra args go to sqworker, e.g. --fail splat:1
cd "$(dirname "$0")/.."
R="$(pwd -W)"; export PYTHONPATH="$R/common;$R/api;$R/worker"
exec .venv/Scripts/python -m sqworker --fake "$@"
