#!/usr/bin/env bash
# CPU-only environment for NVIDIA's Open-H data loader (used to extract real evaluation clips).
# Uses NVIDIA's pinned versions (uv.lock, cu128 extra) of torch/torchvision/av, CPU builds.
# Needs a checkout of NVIDIA-Medtech/Cosmos-H-Surgical-Simulator; clones the pinned commit if absent.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=b87686732c9e88ef1ddb117add3d6e067e8b8b60
UPSTREAM=${SURGOS_UPSTREAM_REPO:-}
if [ -z "$UPSTREAM" ]; then
  if [ -d ../cosmos_predict2 ]; then UPSTREAM=$(cd .. && pwd); else
    UPSTREAM=$(pwd)/third_party/Cosmos-H-Surgical-Simulator
    if [ ! -d "$UPSTREAM/cosmos_predict2" ]; then
      GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVIDIA-Medtech/Cosmos-H-Surgical-Simulator.git "$UPSTREAM"
      git -C "$UPSTREAM" checkout -q "$COMMIT"
    fi
  fi
fi
PY=${PYTHON:-python3.12}
[ -d .venv-nvidia ] || "$PY" -m venv .venv-nvidia
.venv-nvidia/bin/pip install -q --upgrade pip
.venv-nvidia/bin/pip install -q "torch==2.7.0" "torchvision==0.22.0" "av==16.0.1" "pandas==2.3.3" "pyarrow==22.0.0" \
  "albumentations==2.0.8" "einops==0.8.1" "numpy==2.2.6" opencv-python-headless scipy pydantic tqdm imageio loguru
echo "$UPSTREAM" > .venv-nvidia/UPSTREAM_REPO
echo "NVIDIA CPU environment ready (upstream: $UPSTREAM)"
