#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SDK_ROOT="${1:-/root/rmsl321_sdk/RMSLSDK-1.0.9-linux-aarch64-ubuntu22-dfu}"

echo "[Build] Compiling librmsl321_cap.so against ${SDK_ROOT}..."
g++ -O3 -std=c++17 -fPIC -shared \
  -I"${SDK_ROOT}/include" \
  "${APP_DIR}/rmsl321_cap.cpp" \
  -L"${SDK_ROOT}/lib" -Wl,-rpath,"${SDK_ROOT}/lib" \
  -lrmsl_sdk \
  -o "${APP_DIR}/librmsl321_cap.so"
ls -lh "${APP_DIR}/librmsl321_cap.so"
echo "[Build] SUCCESS!"
