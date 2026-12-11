#!/bin/bash
# Usage: agent/run_agent.sh <command...>   e.g. agent/run_agent.sh python -m agent ask teatime "how many cookies?"
# Runs in the phase 1 image (torch+transformers, CPU is enough here), on the sq-net network next to the sq-ollama container.
cd "$(dirname "$0")/.."
MSYS_NO_PATHCONV=1 docker run --rm --network sq-net -e OLLAMA_URL=http://sq-ollama:11434 -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" \
  -e PYTHONUNBUFFERED=1 -v "$(pwd -W):/work" -w /work spacequery:phase1 "$@"
