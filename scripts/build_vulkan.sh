#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

cmake -S vulkan -B .build/vulkan -DCMAKE_BUILD_TYPE=Release
cmake --build .build/vulkan --config Release --parallel
