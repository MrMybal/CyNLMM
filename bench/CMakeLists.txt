# Copyright (c) 2026 CyNLMM Contributors
# SPDX-License-Identifier: MIT

add_executable(cynlmm-bench cynlmm_bench.cpp)
target_link_libraries(cynlmm-bench PRIVATE cynlmm::bake)
if(TARGET cynlmm_vk)
    target_link_libraries(cynlmm-bench PRIVATE cynlmm::vk cynnl::vk_headless)
    target_compile_definitions(cynlmm-bench PRIVATE CYNLMM_BENCH_HAS_VULKAN=1)
else()
    target_compile_definitions(cynlmm-bench PRIVATE CYNLMM_BENCH_HAS_VULKAN=0)
endif()
cynlmm_configure_target(cynlmm-bench)
# Next to cynlmm-bake (build-dir root), as the CI and the README call it.
set_target_properties(cynlmm-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
