<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CyNLMM">Repository</a><br>
      <a href="https://github.com/MrMybal/CyNLMM/issues">Issues</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNLMM</strong><br>
      <sub>Cy Neural Learned Motion Matching</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>Source distribution</strong></p>
      <p><a href="https://github.com/MrMybal/CyNLMM/archive/refs/heads/main.zip"><strong>Download source</strong></a><br><sub>C++20 · CPU / optional Vulkan</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNLMM</h1>

Engine-independent C++20 locomotion using **Learned Motion Matching**, for developers integrating character animation into a game engine or native application. CyNNL 0.4.0 supplies inference and training; Vulkan and Slang provide the optional GPU crowd path.

> **0.1.0 · Source distribution**
>
> Build the library and command-line tools for your host. See the [version notes and documented limits](VERSION.md). No prebuilt binary package or graphical application is supplied here.

## How it works

An offline bake turns a procedural or BVH motion bank into a versioned `.cynlmm` asset. Three networks replace the resident animation bank and nearest-neighbour search:

| Network | Input → output | Runtime role |
| --- | --- | --- |
| Projector | 27 → 59 floats | Match desired motion to a motion state. |
| Stepper | 59 → 59 floats | Advance the state by a predicted delta. |
| Decompressor | 59 → 128 floats | Recover rotations, hip position, root velocity and contacts. |

The Compressor is used only during training. Runtime assets contain the other three networks, normalization data and a neutral 21-bone skeleton.

- **CPU characters:** fixed 60 Hz simulation, spring controller, inertialization, two-bone foot locking and world matrices through `CpuLmmSession`.
- **GPU crowds:** `VkLmmSession` records work into the host's Vulkan command buffer and exposes pose/matrix buffers for skinning. The host retains its device and queue. This path uses pose-space inertialization without the CPU foot-locking solver.
- **Offline tools:** procedural motion, BVH import/retargeting, CPU bake, GPU supervised stages, tiny/balanced presets and scenario OBJ/CSV export.
- **Integration:** host executor and allocator hooks through CyNNL, CMake targets and optional installed-package integration.

The original procedural-bank measurements show 152.8 KiB (`tiny`) and 525.1 KiB (`balanced`) assets, with memory ratios of 27.7× and 12.8× against the corresponding classic matcher. The recorded RTX 3090 tiny crowd tick was 0.55 ms GPU for 10,000 agents. These figures depend on dataset and hardware; the [manual explains the setup and comparisons](Documentation/Documentation.html#/en/performance).

---

## Installation

Obtain **CyNNL 0.4.0**, CMake and a C++20 compiler, then build from source. CPU-only use needs no Vulkan SDK, Slang, Python, PyTorch or CUDA.

The offline manual is [Documentation/Documentation.html](Documentation/Documentation.html#/en/overview). Clone the repository or extract the full source archive, then open that file in a browser. Keep its `DocData/` directory alongside it. GitHub's file viewer shows HTML source rather than running the reader.

## Source, build and required libraries

### Requirements

- CMake **3.25+ for the supplied presets**, or 3.23+ for explicit configure commands.
- C++20 compiler: existing build guidance targets MSVC 17.10+, GCC 12+ or Clang 16+.
- [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL), normally in `../CyNNL`, kept unmodified.
- Ninja for the presets; on Windows, use an x64 Visual Studio developer shell.
- Optional GPU build: Vulkan SDK 1.3+ and `slangc`, discovered through CyNNL. Inference backends depend on device/driver capabilities.

### Get the source

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNLMM.git
cd CyNLMM
```

Select a CyNNL revision with project version 0.4.0. For a different location, add `-DCYNNL_DIR=/path/to/CyNNL` when configuring.

### Build and run

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
./build/cpu-release/cynlmm-bake --preset tiny --backend cpu --out locomotion.cynlmm
./build/cpu-release/cynlmm-bench --quick --asset locomotion.cynlmm
```

On Windows executables use `.exe`. For GPU support use `vk-release`; `cpu-debug` and `vk-debug` are also available. Presets write to `build/<preset>/`.

<details>
<summary>Explicit configuration and library integration</summary>

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNLMM_ENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Link `cynlmm::core` for CPU sessions, `cynlmm::bake` for offline training and optionally `cynlmm::vk` for GPU crowds. `CYNLMM_USE_INSTALLED_CYNNL=ON` selects `find_package(CyNNL 0.4 CONFIG)`. CyNLMM installation/export rules require installed CyNNL targets. See the [build guide](Documentation/Documentation.html#/en/quickstart) and [CPU integration](Documentation/Documentation.html#/en/cpu-runtime).

The existing GitHub CPU workflow expects `CYNNL_REPO` and access to that dependency. Its compile steps depend on the CyNNL checkout; a skipped build is not a library validation.

</details>

---

## License

CyNLMM uses the [MIT license](LICENSE). Existing project and third-party copyright notices remain applicable.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](Documentation/DocData/assets/licenses/CyNNL.txt) | Required inference/training dependency. |
| [doctest](https://github.com/doctest/doctest) | [MIT](Documentation/DocData/assets/licenses/doctest.txt) | Test builds through CyNNL, or an installed doctest package. |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 OR MIT](Documentation/DocData/assets/licenses/Vulkan-Headers.txt) | Optional Vulkan build headers through CyNNL or the SDK. |
| [volk](https://github.com/zeux/volk) | [MIT](Documentation/DocData/assets/licenses/volk.txt) | Optional Vulkan loader through CyNNL. |
| [Slang](https://github.com/shader-slang/slang) | [MIT and component notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | Optional build-time shader compiler; retain the selected distribution's notices. |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Documentation generation and distributed reader; no C++ runtime dependency. |
| [marked](https://github.com/markedjs/marked), [PrismJS](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Documentation compilation, highlighting and bundling. |

This table indexes component terms. Preserve the complete notices from the exact dependency and SDK distributions used by your application; it does not replace them.

## References and links

- [English manual](Documentation/Documentation.html#/en/overview) · [Manuel en français](Documentation/Documentation.html#/fr/overview).
- [Version notes](VERSION.md) · [Source repository](https://github.com/MrMybal/CyNLMM) · [Issue tracker](https://github.com/MrMybal/CyNLMM/issues).
- Holden, Kanoun, Perepichka and Popa — *Learned Motion Matching*, SIGGRAPH 2020.
