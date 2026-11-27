#!/usr/bin/env bash
# Download a fixed subset of NVIDIA's public Open-H dataset (CC BY 4.0): CMR Versius cholecystectomy,
# one episode from each of several DIFFERENT recorded surgeries (configs/openh_episodes.txt), plus the
# metadata NVIDIA's data loader requires.
# Source: https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment
# Usage: scripts/fetch_openh_cholecystectomy.sh [OUT_DIR] [EPISODE_LIST]
set -euo pipefail
OUT=${1:-data/open-h/Surgical/cmr_surgical/cholecystectomy}
LIST=${2:-configs/openh_episodes.txt}
BASE="https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment/resolve/main/Surgical/cmr_surgical/cholecystectomy"
fetch() {  # resumable; skips files already present
  local rel=$1; local dst="$OUT/$rel"
  mkdir -p "$(dirname "$dst")"
  if [ -s "$dst" ]; then return; fi
  curl -fsSL --retry 5 -C - -o "$dst.part" "$BASE/$rel" && mv "$dst.part" "$dst"
  echo "  $rel ($(du -h "$dst" | cut -f1))"
}
echo "Fetching metadata into $OUT"
for f in info.json episodes.jsonl tasks.jsonl modality-44D.json stats_cosmos-44D.json cmr_filter_cache_test_80d526196daa-28D.json; do
  fetch "meta/$f"
done
echo "Fetching episodes listed in $LIST"
grep -v '^#' "$LIST" | while read -r idx _rec; do
  [ -z "$idx" ] && continue
  chunk=$(printf "chunk-%03d" $((idx / 1000)))
  e=$(printf "episode_%06d" "$idx")
  fetch "data/$chunk/$e.parquet"
  fetch "videos/$chunk/observation.images.endoscope/$e.mp4"
done
echo "Done. Licence: CC BY 4.0 (NVIDIA Open-H). Cite the dataset when publishing results."
