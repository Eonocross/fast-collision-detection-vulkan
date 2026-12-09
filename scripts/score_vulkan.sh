#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/build_vulkan.sh >/dev/null
if [ -x .build/vulkan/fcd-bench-vulkan ]; then
    .build/vulkan/fcd-bench-vulkan "$@"
else
    .build/vulkan/Release/fcd-bench-vulkan.exe "$@"
fi
