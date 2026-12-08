cmake_minimum_required(VERSION 3.23)

project(CyNLMM
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Learned Motion Matching - real-time character locomotion (Holden et al. 2020) on CyNNL 0.4.0 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNLMM_ENABLE_VULKAN       "Build the Vulkan 1.3/1.4 + Slang crowd runtime and GPU baker (cynlmm::vk)" ON)
option(CYNLMM_EMBED_SPIRV         "Embed the compiled SPIR-V of CyNLMM's kernels into cynlmm_vk"       ON)
option(CYNLMM_BUILD_TOOLS         "Build the cynlmm-bake command line tool"                            ${PROJECT_IS_TOP_LEVEL})
option(CYNLMM_BUILD_TESTS         "Build cynlmm-tests-cpu (and cynlmm-tests-vulkan with Vulkan)"       ${PROJECT_IS_TOP_LEVEL})
option(CYNLMM_BUILD_BENCHMARKS    "Build cynlmm-bench"                                                 ${PROJECT_IS_TOP_LEVEL})
option(CYNLMM_WARNINGS_AS_ERRORS  "Treat compiler warnings as errors on CyNLMM targets (/WX, -Werror)" OFF)
option(CYNLMM_INSTALL             "Generate install rules and the CyNLMM CMake package"                ${PROJECT_IS_TOP_LEVEL})
option(CYNLMM_USE_INSTALLED_CYNNL "Use find_package(CyNNL 0.4) instead of add_subdirectory(CYNNL_DIR)" OFF)

set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH
    "Unmodified CyNNL 0.4.0 source tree (used unless CYNLMM_USE_INSTALLED_CYNNL=ON)")

set(CYNLMM_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public"
    CACHE PATH "Directory of CyNLMM's public Slang modules (import cynlmm;)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

include(GNUInstallDirs)

# ---------------------------------------------------------------------------
# CyNNL 0.4.0: the only internal dependency (never modified)
# ---------------------------------------------------------------------------
if(NOT TARGET cynnl::core)
    if(CYNLMM_USE_INSTALLED_CYNNL)
        if(CYNLMM_ENABLE_VULKAN)
            find_package(CyNNL 0.4 CONFIG REQUIRED COMPONENTS core vk)
        else()
            find_package(CyNNL 0.4 CONFIG REQUIRED COMPONENTS core)
        endif()
        message(STATUS "CyNLMM: using CyNNL ${CyNNL_VERSION} from find_package")
    else()
        get_filename_component(_cynlmm_cynnl_abs "${CYNNL_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        if(NOT EXISTS "${_cynlmm_cynnl_abs}/include/cynnl/core/executor.hpp")
            message(FATAL_ERROR "CyNLMM needs CyNNL 0.4: set -DCYNNL_DIR=/path/to/CyNNL (got '${_cynlmm_cynnl_abs}') "
                                "or -DCYNLMM_USE_INSTALLED_CYNNL=ON")
        endif()
        set(CYNNL_ENABLE_VULKAN ${CYNLMM_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
        add_subdirectory("${_cynlmm_cynnl_abs}" "${CMAKE_BINARY_DIR}/_deps/cynnl" EXCLUDE_FROM_ALL)
        message(STATUS "CyNLMM: using CyNNL from ${_cynlmm_cynnl_abs}")
    endif()
endif()

if(CYNLMM_ENABLE_VULKAN AND NOT TARGET cynnl::vk)
    message(FATAL_ERROR "CYNLMM_ENABLE_VULKAN=ON needs the cynnl::vk target of CyNNL 0.4 (or pass -DCYNLMM_ENABLE_VULKAN=OFF)")
endif()

file(GLOB CYNLMM_PUBLIC_SLANG_DEPS CONFIGURE_DEPENDS "${CYNLMM_PUBLIC_SLANG_DIR}/*.slang")
list(SORT CYNLMM_PUBLIC_SLANG_DEPS)
set(CYNLMM_PUBLIC_SLANG_DEPS "${CYNLMM_PUBLIC_SLANG_DEPS}" CACHE INTERNAL "CyNLMM public Slang modules")
set_property(GLOBAL PROPERTY CYNLMM_PUBLIC_SLANG_DIR "${CYNLMM_PUBLIC_SLANG_DIR}")
set_property(GLOBAL PROPERTY CYNLMM_PUBLIC_SLANG_DEPS "${CYNLMM_PUBLIC_SLANG_DEPS}")

# ---------------------------------------------------------------------------
# Warning helper (PRIVATE: nothing leaks to consumers)
# ---------------------------------------------------------------------------
function(cynlmm_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus /utf-8)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNLMM_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNLMM_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# doctest (MIT, bundled with CyNNL)
# ---------------------------------------------------------------------------
if((CYNLMM_BUILD_TESTS) AND NOT TARGET doctest::doctest)
    if(EXISTS "${CYNNL_DIR}/third_party/doctest/doctest.h")
        add_library(cynlmm_doctest INTERFACE)
        target_include_directories(cynlmm_doctest SYSTEM INTERFACE "${CYNNL_DIR}/third_party")
        add_library(doctest::doctest ALIAS cynlmm_doctest)
    else()
        find_package(doctest REQUIRED)
    endif()
endif()

set(CYNLMM_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/include")
configure_file(include/cynlmm/version.hpp.in "${CYNLMM_GENERATED_INCLUDE_DIR}/cynlmm/version.hpp" @ONLY)

# ---------------------------------------------------------------------------
# cynlmm_core (ALIAS cynlmm::core): pure C++20, zero Vulkan, links cynnl::core
# ---------------------------------------------------------------------------
add_library(cynlmm_core STATIC
    src/core/math.cpp
    src/core/skeleton.cpp
    src/core/database.cpp
    src/core/features.cpp
    src/core/procedural.cpp
    src/core/bvh.cpp
    src/core/knn.cpp
    src/core/inertialization.cpp
    src/core/trajectory.cpp
    src/core/foot_lock.cpp
    src/core/asset.cpp
    src/core/cpu_session.cpp
    src/core/debug_export.cpp
)
add_library(cynlmm::core ALIAS cynlmm_core)
target_include_directories(cynlmm_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNLMM_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(cynlmm_core PUBLIC cxx_std_20)
target_link_libraries(cynlmm_core PUBLIC cynnl::core)
set_target_properties(cynlmm_core PROPERTIES
    EXPORT_NAME core
    DEBUG_POSTFIX d
    CYNLMM_PUBLIC_SLANG_DIR "${CYNLMM_PUBLIC_SLANG_DIR}"
)
cynlmm_configure_target(cynlmm_core)

# ---------------------------------------------------------------------------
# cynlmm_vk (ALIAS cynlmm::vk): Vulkan 1.3/1.4 + Slang, links cynlmm::core and cynnl::vk
# ---------------------------------------------------------------------------
if(CYNLMM_ENABLE_VULKAN)
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# cynlmm_bake (ALIAS cynlmm::bake): CPU baker (+ GPU stages when cynlmm::vk exists)
# ---------------------------------------------------------------------------
add_library(cynlmm_bake STATIC
    src/bake/mlp_trainer.cpp
    src/bake/baker.cpp
)
add_library(cynlmm::bake ALIAS cynlmm_bake)
target_include_directories(cynlmm_bake
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CYNLMM_GENERATED_INCLUDE_DIR}>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/bake"
)
target_compile_features(cynlmm_bake PUBLIC cxx_std_20)
target_link_libraries(cynlmm_bake PUBLIC cynlmm::core)
if(TARGET cynlmm_vk)
    target_sources(cynlmm_bake PRIVATE src/bake/gpu_supervised.cpp)
    target_link_libraries(cynlmm_bake PUBLIC cynlmm::vk)
    target_link_libraries(cynlmm_bake PRIVATE cynnl::vk_headless)
    target_compile_definitions(cynlmm_bake PUBLIC CYNLMM_HAS_VULKAN_BAKER=1)
else()
    target_compile_definitions(cynlmm_bake PUBLIC CYNLMM_HAS_VULKAN_BAKER=0)
endif()
set_target_properties(cynlmm_bake PROPERTIES EXPORT_NAME bake DEBUG_POSTFIX d)
cynlmm_configure_target(cynlmm_bake)

# ---------------------------------------------------------------------------
# cynlmm-bake CLI
# ---------------------------------------------------------------------------
if(CYNLMM_BUILD_TOOLS)
    add_executable(cynlmm-bake tools/cynlmm_bake_cli.cpp)
    target_link_libraries(cynlmm-bake PRIVATE cynlmm::bake)
    cynlmm_configure_target(cynlmm-bake)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CYNLMM_BUILD_TESTS)
    enable_testing()
    add_executable(cynlmm-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_fixture.cpp
        tests/cpu/test_math_rot6d.cpp
        tests/cpu/test_asset.cpp
        tests/cpu/test_inertialization.cpp
        tests/cpu/test_database.cpp
        tests/cpu/test_knn_bvh.cpp
        tests/cpu/test_networks.cpp
        tests/cpu/test_session.cpp
    )
    target_include_directories(cynlmm-tests-cpu PRIVATE tests/cpu)
    target_link_libraries(cynlmm-tests-cpu PRIVATE cynlmm::bake doctest::doctest)
    cynlmm_configure_target(cynlmm-tests-cpu)
    add_test(NAME cynlmm-tests-cpu COMMAND cynlmm-tests-cpu)
    set_tests_properties(cynlmm-tests-cpu PROPERTIES TIMEOUT 900)

    if(TARGET cynlmm_vk)
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks (CPU always; GPU crowd when cynlmm::vk exists)
# ---------------------------------------------------------------------------
if(CYNLMM_BUILD_BENCHMARKS)
    add_subdirectory(bench)
endif()

# ---------------------------------------------------------------------------
# Install / package (only with an installed CyNNL: an add_subdirectory CyNNL cannot be exported)
# ---------------------------------------------------------------------------
set(_cynlmm_can_export FALSE)
if(TARGET cynnl::core)
    get_target_property(_cynlmm_cynnl_aliased cynnl::core ALIASED_TARGET)
    if(NOT _cynlmm_cynnl_aliased)
        set(_cynlmm_can_export TRUE)
    endif()
endif()
if(CYNLMM_INSTALL AND _cynlmm_can_export)
    include(CMakePackageConfigHelpers)
    set(CYNLMM_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNLMM" CACHE STRING "")
    set(CYNLMM_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynlmm/slang" CACHE STRING "")
    set(_cynlmm_install_targets cynlmm_core cynlmm_bake)
    set(_cynlmm_cfg_vulkan FALSE)
    if(TARGET cynlmm_vk)
        set(_cynlmm_cfg_vulkan TRUE)
        list(APPEND _cynlmm_install_targets cynlmm_vk)
    endif()
    install(TARGETS ${_cynlmm_install_targets}
        EXPORT CyNLMMTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    if(TARGET cynlmm-bake)
        install(TARGETS cynlmm-bake RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    endif()
    install(DIRECTORY include/cynlmm DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" FILES_MATCHING PATTERN "*.hpp")
    install(FILES "${CYNLMM_GENERATED_INCLUDE_DIR}/cynlmm/version.hpp" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cynlmm")
    install(DIRECTORY "${CYNLMM_PUBLIC_SLANG_DIR}/" DESTINATION "${CYNLMM_INSTALL_SLANGDIR}" FILES_MATCHING PATTERN "*.slang")
    install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/cynlmm/licenses" RENAME CyNLMM-LICENSE)
    install(EXPORT CyNLMMTargets NAMESPACE cynlmm:: FILE CyNLMMTargets.cmake DESTINATION "${CYNLMM_INSTALL_CMAKEDIR}")
    configure_package_config_file(cmake/CyNLMMConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNLMMConfig.cmake"
        INSTALL_DESTINATION "${CYNLMM_INSTALL_CMAKEDIR}"
        PATH_VARS CYNLMM_INSTALL_SLANGDIR)
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNLMMConfigVersion.cmake"
        VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
    install(FILES "${PROJECT_BINARY_DIR}/CyNLMMConfig.cmake" "${PROJECT_BINARY_DIR}/CyNLMMConfigVersion.cmake"
        DESTINATION "${CYNLMM_INSTALL_CMAKEDIR}")
endif()
