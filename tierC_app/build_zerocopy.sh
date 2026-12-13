#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[Build] Compiling libffs_tierC_zc.so (C++17, -O3, UCP/DNN zero-copy)..."
g++ -O3 -std=c++17 -fPIC -shared \
  -I/usr/include -I/usr/include/hobot \
  "${APP_DIR}/ffs_tierC_zerocopy.cpp" \
  -L/usr/hobot/lib -Wl,-rpath,/usr/hobot/lib \
  -ldnn -lhbucp \
  -o "${APP_DIR}/libffs_tierC_zc.so"
ls -lh "${APP_DIR}/libffs_tierC_zc.so"
echo "[Build] SUCCESS!"
