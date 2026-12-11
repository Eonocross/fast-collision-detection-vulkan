#!/usr/bin/env bash
# Standalone issue #115 benchmark; the Suite v3 harness and oracle are unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT_DIR="${FCD_CUDA_OUT_DIR:-.build/cuda}"
if [[ ! -f "$OUT_DIR/libFastCollisionCUDA.so" ]]; then
    bash scripts/build_cuda.sh
fi
nvcc -std=c++17 -O3 --cudart shared -Wno-deprecated-gpu-targets \
    -Iinclude -Icuda/include -Icore/include -Icore/src \
    cuda/bench/rigid_deformable.cpp core/src/collision_mesh.cpp \
    -L"$OUT_DIR" -Xlinker -rpath,'$ORIGIN' -lFastCollisionCUDA \
    -o "$OUT_DIR/fcd-bench-rigid-deformable"
"$OUT_DIR/fcd-bench-rigid-deformable" "$@"
