---
id: overview
title: CyNLMM
description: Engine-independent learned motion matching for character locomotion.
section: Guides
order: 0
revision: 1
next: quickstart
---

## What CyNLMM does {#purpose}

CyNLMM 0.1.0 is a C++20 library for real-time character locomotion using Learned Motion Matching. It uses CyNNL 0.4.0 for neural inference and training. The CPU runtime needs no Vulkan; the optional crowd runtime records compute work into the host application's Vulkan command buffer.

An offline bake turns a motion bank into a `.cynlmm` asset. Three networks replace the resident motion bank and nearest-neighbour search at runtime:

| Network | Input → output | Purpose |
| --- | --- | --- |
| Projector | 27 → 59 floats | Map a motion query to a motion state. |
| Stepper | 59 → 59 floats | Predict the normalized state delta for the next tick. |
| Decompressor | 59 → 128 floats | Decode the state into a pose, root velocity and foot contacts. |

The state combines 27 matching features and a 32-dimensional latent. A Compressor is used during training only and is not included in the runtime asset.

```diagram
{"type":"flow","title":"From motion bank to runtime","description":"Bake once, then use the same trained asset in a CPU or Vulkan session.","nodes":[{"id":"bank","label":"Motion bank","x":0,"y":0},{"id":"bake","label":"Offline bake","x":220,"y":0},{"id":"asset","label":".cynlmm asset","x":440,"y":0},{"id":"runtime","label":"CPU or Vulkan session","x":660,"y":0}],"edges":[{"from":"bank","to":"bake"},{"from":"bake","to":"asset"},{"from":"asset","to":"runtime"}]}
```

## Choose a workflow {#workflows}

- [Build and bake a first asset](doc:quickstart).
- [Import BVH clips and choose training settings](doc:baking).
- [Animate gameplay characters on CPU](doc:cpu-runtime).
- [Drive a crowd on the host's Vulkan device](doc:gpu-runtime).
- [Understand coordinates, features and the asset format](doc:data-format).
- [Compare performance and export a scenario](doc:performance).
- [Diagnose common integration problems](doc:troubleshooting).

The CPU session includes inertialization and two-bone foot locking. The GPU path uses exponential pose-space inertialization and does not provide the CPU foot-locking solver.

## Distribution and references {#references}

This is the 0.1.0 source distribution. Build the library and command-line tools for your host; no graphical application or prebuilt binary package is supplied here. CyNLMM uses the [MIT license](https://github.com/MrMybal/CyNLMM/blob/main/LICENSE). Preserve the licenses of CyNNL and other components used in your build.

The algorithm is based on Holden, Kanoun, Perepichka and Popa, *Learned Motion Matching*, SIGGRAPH 2020. Source, version notes and issue tracking are available in the [CyNLMM repository](https://github.com/MrMybal/CyNLMM). Performance figures describe a particular procedural dataset and measurement setup, rather than a guarantee for other motion banks or hardware.
