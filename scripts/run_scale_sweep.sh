#!/usr/bin/env bash
# Build and run the mesh-scale sweep (RFC #114 §2): every backend on cloth from 4K to 512K vertices,
# with the edge length and query radius held fixed. It links against the library that
# scripts/build_cuda.sh builds and leaves the Suite v3 scoreboard alone.
#
#   scripts/run_scale_sweep.sh [--only shear,fold,shuffled] [--backends st-knn,bvh8] [--max-verts N]
#                              [--device D] [--json out.json]
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR="${FCD_CUDA_OUT_DIR:-.build/cuda}"
if [[ ! -f "$OUT_DIR/libFastCollisionCUDA.so" ]]; then
    bash scripts/build_cuda.sh
fi

nvcc -std=c++17 -O3 --cudart shared -Wno-deprecated-gpu-targets -Xcompiler -pthread \
    -Iinclude -Icuda/include -Icore/include -Icore/src -Icuda/src -Icuda/bench \
    cuda/bench/scale_sweep.cpp core/src/collision_mesh.cpp \
    -L"$OUT_DIR" -Xlinker -rpath,'$ORIGIN' -lFastCollisionCUDA \
    -o "$OUT_DIR/fcd-bench-scale-sweep"

"$OUT_DIR/fcd-bench-scale-sweep" "$@"
