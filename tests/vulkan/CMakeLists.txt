# Copyright (c) 2026 CyNLMM Contributors
# SPDX-License-Identifier: MIT

add_executable(cynlmm-tests-vulkan
    ../cpu/main.cpp
    ../cpu/test_fixture.cpp
    vk_fixture.cpp
    test_vk_session.cpp
    test_vk_bake.cpp
)
target_include_directories(cynlmm-tests-vulkan PRIVATE "${PROJECT_SOURCE_DIR}/tests/cpu" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(cynlmm-tests-vulkan PRIVATE cynlmm::bake cynlmm::vk cynnl::vk_headless doctest::doctest)
cynlmm_configure_target(cynlmm-tests-vulkan)
add_test(NAME cynlmm-tests-vulkan COMMAND cynlmm-tests-vulkan)
set_tests_properties(cynlmm-tests-vulkan PROPERTIES TIMEOUT 1800)
