cmake_minimum_required(VERSION 3.20)
project(FastCollisionVulkan LANGUAGES CXX)

find_package(Vulkan REQUIRED COMPONENTS glslc)

set(kernel_dir "${CMAKE_CURRENT_BINARY_DIR}/shaders")
function(fcd_shader name source)
    add_custom_command(OUTPUT "${kernel_dir}/${name}.spv"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${kernel_dir}"
        COMMAND Vulkan::glslc -O --target-env=vulkan1.1 ${ARGN}
            "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${source}.comp" -o "${kernel_dir}/${name}.spv"
        DEPENDS "shaders/${source}.comp" shaders/common.glsl VERBATIM)
endfunction()
fcd_shader(refit refit)
fcd_shader(query_fp32 query)
fcd_shader(query_fp16 query -DFCD_NATIVE_FP16=1)
fcd_shader(query_fp16_pure query -DFCD_NATIVE_FP16=1 -DFCD_PURE_HALF_BOUNDS=1)
fcd_shader(query_fp32_subgroup query -DFCD_SUBGROUP_EMIT=1)
fcd_shader(query_fp16_subgroup query -DFCD_NATIVE_FP16=1 -DFCD_SUBGROUP_EMIT=1)
fcd_shader(query_fp16_subgroup_pure query -DFCD_NATIVE_FP16=1 -DFCD_SUBGROUP_EMIT=1 -DFCD_PURE_HALF_BOUNDS=1)
add_custom_target(fcd-vulkan-shaders DEPENDS "${kernel_dir}/refit.spv"
    "${kernel_dir}/query_fp32.spv" "${kernel_dir}/query_fp16.spv"
    "${kernel_dir}/query_fp16_pure.spv"
    "${kernel_dir}/query_fp32_subgroup.spv" "${kernel_dir}/query_fp16_subgroup.spv"
    "${kernel_dir}/query_fp16_subgroup_pure.spv")

add_executable(fcd-bench-vulkan bench.cpp ../core/src/fcd_core.cpp ../core/src/collision_mesh.cpp)
target_compile_features(fcd-bench-vulkan PRIVATE cxx_std_17)
target_include_directories(fcd-bench-vulkan PRIVATE ../bench ../cuda/bench ../core/include ../core/src ../Sources/FastCollision/Resources)
target_link_libraries(fcd-bench-vulkan PRIVATE Vulkan::Vulkan)
add_dependencies(fcd-bench-vulkan fcd-vulkan-shaders)
