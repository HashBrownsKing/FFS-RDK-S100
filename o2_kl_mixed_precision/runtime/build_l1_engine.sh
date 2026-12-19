#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
g++ -O3 -std=c++17 -fPIC -shared -march=armv8.2-a+fp16+dotprod \
    -ffast-math -fno-finite-math-only \
    -I/usr/include -I/usr/include/hobot \
    "$SCRIPT_DIR/ffs_l1_engine.cpp" \
    -L/usr/hobot/lib -Wl,-rpath,/usr/hobot/lib \
    -ldnn -lhbucp -lpthread \
    -o "$SCRIPT_DIR/libffs_l1_engine.so"
ls -lh "$SCRIPT_DIR/libffs_l1_engine.so"
