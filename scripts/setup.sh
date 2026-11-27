#!/usr/bin/env bash
# SurgOS setup: Python venv + package (CPU only) + frontend build. Does not download models or datasets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python >= 3.10 required"'
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -e ".[server,dev]"
if command -v npm >/dev/null 2>&1; then
  (cd frontend && npm install --no-audit --no-fund && npm run build)
else
  echo "npm not found: skipping frontend build (API still works; UI needs Node >= 18)" >&2
fi
echo "SurgOS installed. Next: ./scripts/run_openh_eval.sh  (real data), then .venv/bin/surgos serve"
