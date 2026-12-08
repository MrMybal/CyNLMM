---
id: quickstart
title: Build and first asset
description: Compile the CPU tools and bake a procedural locomotion asset.
section: Guides
parent: overview
order: 1
revision: 1
previous: overview
next: baking
---

## Requirements {#requirements}

Use a C++20 compiler and CMake 3.23+ for explicit configure commands. The supplied version-6 CMake presets require CMake 3.25+. Existing build guidance targets MSVC 17.10+, GCC 12+ or Clang 16+. Obtain CyNNL 0.4.0 and keep it unmodified, normally as a sibling `../CyNNL` checkout. Vulkan and Slang are optional for a CPU-only build.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNLMM.git
cd CyNLMM
```

Select a CyNNL revision whose project version is 0.4.0; its current branch can evolve independently. For a different location, pass `-DCYNNL_DIR=/path/to/CyNNL` during configuration.

## Build the CPU tools {#build}

Run the following from a compiler-enabled shell. Ninja must be available for these presets; on Windows, use an x64 Visual Studio developer shell.

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

The executables are written under `build/cpu-release/`. The explicit equivalent, without presets, is:

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNLMM_ENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

For a Vulkan build use `vk-release` instead, with a Vulkan SDK 1.3+ and `slangc` available through CyNNL's tool discovery. The other build presets are `cpu-debug` and `vk-debug`; test presets are supplied for the release configurations.

## Bake and inspect {#first-asset}

```sh
./build/cpu-release/cynlmm-bake --preset tiny --backend cpu --out locomotion.cynlmm
./build/cpu-release/cynlmm-bench --quick --asset locomotion.cynlmm
```

On Windows the executable names end in `.exe`. The first command trains on the included procedural bank and writes an asset. It prints its size, memory ratio, reconstruction errors and bake duration. The second runs the short benchmark against that asset. It does not create a graphical viewport. Next, [load the asset in a CPU session](doc:cpu-runtime#create).

## CMake integration {#cmake}

The public targets are `cynlmm::core`, `cynlmm::bake` and, when enabled, `cynlmm::vk`. Add CyNLMM as a subdirectory and link only the targets required by your application:

```cmake
set(CYNLMM_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNLMM)
target_link_libraries(my_app PRIVATE cynlmm::core)
```

`CYNNL_DIR` selects a source tree. Alternatively, `CYNLMM_USE_INSTALLED_CYNNL=ON` uses `find_package(CyNNL 0.4 CONFIG)`. Installation/export rules for CyNLMM are generated only when consuming installed, imported CyNNL targets, to avoid exporting targets owned by a sibling source build.

| Option | Default | Effect |
| --- | --- | --- |
| `CYNLMM_ENABLE_VULKAN` | ON | Vulkan runtime and GPU baking stages. |
| `CYNLMM_EMBED_SPIRV` | ON | Embed kernel binaries; otherwise supply a `SpirvLibrary`. |
| `CYNLMM_BUILD_TOOLS` | Top-level build | Build `cynlmm-bake`. |
| `CYNLMM_BUILD_TESTS` | Top-level build | Build CPU tests and optional Vulkan tests. |
| `CYNLMM_BUILD_BENCHMARKS` | Top-level build | Build `cynlmm-bench`. |
| `CYNLMM_WARNINGS_AS_ERRORS` | OFF | Treat compiler warnings as errors. |
| `CYNLMM_INSTALL` | Top-level build | Enable eligible installation/export rules. |
| `CYNLMM_USE_INSTALLED_CYNNL` | OFF | Use an installed CyNNL package. |
