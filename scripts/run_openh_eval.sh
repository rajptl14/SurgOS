#!/usr/bin/env bash
# End-to-end evaluation on REAL surgical data (NVIDIA Open-H, CMR Versius cholecystectomy), CPU only:
#   download -> NVIDIA data pipeline (exact Cosmos inputs) -> reference predictors -> SurgOS -> report.
# Episodes: configs/openh_episodes.txt (one episode from each of several different surgeries).
# Usage: scripts/run_openh_eval.sh
set -euo pipefail
cd "$(dirname "$0")/.."
LIST=configs/openh_episodes.txt
DS=data/open-h/Surgical/cmr_surgical/cholecystectomy
./scripts/fetch_openh_cholecystectomy.sh "$DS" "$LIST"
[ -f .venv-nvidia/UPSTREAM_REPO ] || ./scripts/setup_nvidia_cpu_env.sh
UPSTREAM=$(cat .venv-nvidia/UPSTREAM_REPO)
SURGOS_UPSTREAM_REPO="$UPSTREAM" PYTHONPATH="$UPSTREAM:$(pwd)/tools/nvidia_cpu_shim" \
  .venv-nvidia/bin/python tools/openh_extract.py "$DS" data/openh-clips --clips_per_episode 2 --episode_list "$LIST"
.venv/bin/surgos openh-bundles data/openh-clips --stats "$DS/meta/stats_cosmos-44D.json" --out workspace/imports/openh-cholecystectomy
.venv/bin/surgos --workspace workspace run configs/openh_cholecystectomy.yaml
RUN=$(ls -td workspace/runs/*/ | head -1)
.venv/bin/surgos baseline "$RUN"
.venv/bin/surgos report "$RUN"
echo "Done: $RUN  (view with: .venv/bin/surgos serve)"
