# Vulkan BVH8 Backend

Standalone Vulkan 1.1 exact BVH8 backend using FastCollision's shared topology, `bench/scenes.hpp`, and frozen CPU oracle (`cuda/bench/oracle.hpp`).

- `bvh8-vulkan (fp32)`: packed FP16 node bounds in a four-child layout, FP32 box tests, FP32 distance tests.
- `bvh8-vulkan (fp16)`: native FP16 box tests (`VK_KHR_shader_float16_int8` + `shaderFloat16`) with per-frame specialization for finite coordinates within `[-65504, 65504)` and automatic fallback outside that range.

## Build and Run

Requires CMake 3.20+, a C++17 compiler, and the Vulkan SDK (`glslc`).

```bash
bash scripts/score_vulkan.sh
```

Windows PowerShell:

```powershell
cmake -S vulkan -B .build/vulkan
cmake --build .build/vulkan --config Release
.build/vulkan/Release/fcd-bench-vulkan.exe
```

Optional flags: `--device <substr>`, `--shaders <dir>`, `--json <path>`, `--timing-only`, `--fp32-only`, `--fp16-only`.
