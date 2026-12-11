#!/usr/bin/env bash
# Build and run the failure-mode characterization bench (Paper RFC #115 §2).
# It links against the CUDA backend built by scripts/build_cuda.sh and does not touch the
# Suite v3 scoreboard harness.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR="${FCD_CUDA_OUT_DIR:-.build/cuda}"
if [[ ! -f "$OUT_DIR/libFastCollisionCUDA.so" ]]; then
    bash scripts/build_cuda.sh
fi

nvcc -std=c++17 -O3 --cudart shared -Wno-deprecated-gpu-targets \
    -Iinclude -Icuda/include -Icore/include -Icore/src -Icuda/src -Icuda/bench \
    cuda/bench/failure_modes.cpp core/src/collision_mesh.cpp \
    -L"$OUT_DIR" -Xlinker -rpath,'$ORIGIN' -lFastCollisionCUDA \
    -o "$OUT_DIR/fcd-bench-failure-modes"

"$OUT_DIR/fcd-bench-failure-modes" "$@"
