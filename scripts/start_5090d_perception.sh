#!/usr/bin/env bash
# ==============================================================================
# Run this script ON YOUR RTX 5090D SERVER to launch Google X-Harness's official
# Grounding DINO + SAM 2 perception HTTP server on port 8765.
#
# Then on your local laptop (connected to SO-101), forward the port via SSH:
#   ssh -N -L 8765:127.0.0.1:8765 <your-5090d-user>@<your-5090d-host>
#
# Verify from local laptop:
#   curl -s -X POST http://127.0.0.1:8765/health -H "Content-Type: application/json" -d '{}'
# ==============================================================================
set -euo pipefail

WORKDIR="${HOME}/x-as-policies"
if [ ! -d "${WORKDIR}" ]; then
  git clone --depth 1 https://github.com/google-research/x-as-policies.git "${WORKDIR}"
fi
cd "${WORKDIR}"

if [ ! -d ".venv" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv --python 3.11
    uv pip install --python .venv/bin/python -e ".[perception]"
  else
    python3 -m venv .venv
    .venv/bin/pip install -U pip
    .venv/bin/pip install -e ".[perception]"
  fi
fi

echo "Starting X-Harness Grounding DINO + SAM 2 perception server on 127.0.0.1:8765 ..."
exec .venv/bin/python scripts/serve_perception.py --host 127.0.0.1 --port 8765
