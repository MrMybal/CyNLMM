# CyNLMM 0.1.0

[Français](VERSION.fr.md) · [README](README.md)

Status: **source distribution**. This describes the source snapshot, without assigning an Alpha, Beta or Stable designation. No prebuilt binary package is supplied with this publication.

## Included

- C++20 CPU runtime with a 21-bone skeleton, fixed 60 Hz locomotion, spring controller, inertialization and two-bone foot locking.
- Optional Vulkan crowd runtime on the host's device, with pose buffers and world matrices.
- CPU bake and optional GPU supervised training stages, procedural animation and BVH import, tiny/balanced presets.
- Version-1 `.cynlmm` assets with normalization, runtime networks and CRC32 validation.
- CMake integration, command-line bake/benchmark tools and CPU/Vulkan tests.
- English/French README and offline manual generated with **CyDoc library 0.2.0**. CyNLMM remains version 0.1.0.

## Limits and issue tracking

- CyNNL 0.4.0 is a separate required dependency. Vulkan and Slang are optional for CPU-only use.
- GPU baking leaves autoencoder and BPTT rollout stages on CPU. GPU runtime does not include CPU foot locking.
- The neutral skeleton has 21 bones; check retargeting quality on your BVH data.
- First GPU pipeline compilation can be slow; persistent pipeline caches reduce repeated startup work.
- Example benchmark figures depend on dataset, preset, driver and hardware. They are not platform-wide performance promises.
- The existing GitHub CPU workflow needs the `CYNNL_REPO` repository variable and access to that dependency; compilation steps are conditional on its checkout being present. A skipped build does not validate the library.
- This snapshot has no separate confirmed-bug list. Consult the [issue tracker](https://github.com/MrMybal/CyNLMM/issues); this does not imply that there are no bugs.

See the [manual](Documentation/Documentation.html#/en/overview) for integration details. Download the whole source archive or clone the repository to open the reader locally; GitHub's file viewer does not execute its HTML.
