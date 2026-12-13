#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${1:-/root/ffs_hbm/tierC}"
OUT_DIR="${2:-${APP_DIR}/outputs}"

python3 "${APP_DIR}/ffs_tierC_runtime.py" \
  --model-dir "${MODEL_DIR}" \
  --sample-dir "${APP_DIR}/samples" \
  --out "${OUT_DIR}" \
  --iters 8 \
  --warmup 5 \
  --repeat 30
