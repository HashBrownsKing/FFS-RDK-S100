#!/usr/bin/env bash
set -euo pipefail

TIER="${1:-tierC}"
FRAMES="${2:-100}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${SCRIPT_DIR}/${TIER}"

if [ ! -d "${TARGET_DIR}" ]; then
  echo "Usage: $0 [tierC|tierB|tierA] [frame_count=100]"
  exit 1
fi

echo "=== Verifying SHA256 checksums for ${TIER} ==="
(cd "${SCRIPT_DIR}" && grep "  ${TIER}/" SHA256SUMS.txt | sha256sum -c -)

echo "=== Running hrt_model_exec perf on ${TIER} (frames=${FRAMES}) ==="
for hbm in "${TARGET_DIR}"/*.hbm; do
  echo ""
  echo ">>>>> $(basename "${hbm}") <<<<<"
  hrt_model_exec perf --model_file "${hbm}" --frame_count "${FRAMES}" --thread_num 1 --core_id 0
done