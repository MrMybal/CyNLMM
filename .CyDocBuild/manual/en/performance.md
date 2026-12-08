---
id: performance
title: Performance and scenario exports
description: Interpret the example measurements and reproduce them with cynlmm-bench.
section: Reference
parent: overview
order: 6
revision: 1
previous: data-format
next: troubleshooting
---

## Measurement scope {#scope}

The recorded example measurements use the procedural bank, Windows 10, an RTX 3090, an AMD Radeon(TM) Graphics integrated GPU, a 24-thread CPU and MSVC 17.10 in Release. The scenario and bake preset affect both quality and timing. These figures are reference measurements, not universal performance targets.

```sh
cynlmm-bench --help
cynlmm-bench --quick --asset locomotion.cynlmm
cynlmm-bench --asset locomotion.cynlmm --device NVIDIA --agents 1000 --agents 10000 --csv results.csv --export-obj scenario.obj --export-csv scenario.csv
```

`--device` and `--agents` can be repeated. By default the Vulkan build measures available NVIDIA, AMD and Intel devices. `--quick` selects the short run. Keep timing comparisons at the same search interval and distinguish a search alone from a complete animation tick.

## Memory and reconstruction {#memory}

| Asset | Recorded bake | Reconstruction | After Projector | Asset size | Classic motion matching | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| `tiny` | CPU 36 s / GPU 32 s | 0.46° / 0.65 cm | 3.2° / 3.1 cm | 152.8 KiB | 4,236 KiB | 27.7× |
| `balanced` | GPU 467 s | 0.16° / 0.23 cm | 1.9° / 2.2 cm | 525.1 KiB | 6,695 KiB | 12.8× |

Classic matching counts the raw bank, features and KNN AABB structure. The tiny bank has 6,059 frames (101 s), with 3,491 + 745 KiB; balanced has 9,576 frames (160 s), with 5,517 + 1,177 KiB. Fixed-size networks can save more memory as the bank grows. GPU baking still includes CPU autoencoder and rollout stages.

## CPU latency {#cpu}

Single-thread search latency, in microseconds per query:

| Method | tiny | balanced |
| --- | --- | --- |
| Exact AABB KNN | 8.6 | 13.7 |
| Brute-force KNN | 47.7 | 79.6 |
| Projector | 5.0 | 23.5 |
| Projector + Decompressor | 11.8 | 53.2 |

Full `CpuLmmSession` ticks, search interval 10, 24 CPU threads:

| Characters | tiny µs/tick | tiny µs/character | balanced µs/tick | balanced µs/character |
| --- | --- | --- | --- | --- |
| 1 | 15 | 15 | 52 | 52 |
| 16 | 190–200 | 12 | 400 | 25 |
| 64 | 270–290 | 4.3–4.6 | 700 | 11 |

The full tick includes inference, controller, transition, forward kinematics and foot locking. The benchmark's KNN search column includes only the search, without pose retrieval, transitions or IK. The main advantage in this example is memory reduction with comparable latency, not a speedup for every configuration.

## GPU crowd latency {#gpu}

Recorded `VkLmmSession` ticks include forward kinematics and world matrices, with a search interval of 10 and CoopMat inference:

| Device | Agents | tiny GPU ms/tick | tiny wall ms | balanced GPU ms/tick | VRAM |
| --- | --- | --- | --- | --- | --- |
| RTX 3090 | 1,000 | 0.37 | 0.45 | 0.96 | 3.6 MiB |
| RTX 3090 | 10,000 | 0.55 | 0.65 | 1.16 | 36.5 MiB |
| AMD Radeon(TM) Graphics | 1,000 | 3.1 | 3.2 | 4.5 | 3.6 MiB |
| AMD Radeon(TM) Graphics | 10,000 | 28.8 | 29 | 43.1 | 36.5 MiB |

GPU time comes from timestamps between ticks in the same command buffer. Wall time includes synchronous submission and waiting. The recorded CPU/GPU parity comparison after 120 ticks had root difference below 0.1 cm and mean bone rotation difference below 0.015°, using the CPU parity configuration. First pipeline compilation is excluded from steady-state tick timings; [cache pipelines](doc:gpu-runtime#parity) to reduce repeated startup work.

## Scenario exports {#exports}

`--export-obj` exports the walk → turn → run → stop scenario as skeleton polylines, sampled every six frames. `--export-csv` records root position, yaw, velocity, hip height, contacts and foot locks per tick. `--csv` writes benchmark measurements as `section,name,value,unit`. Open the OBJ in a compatible 3D tool and the CSV in your analysis tool; these exports are not a built-in character renderer.
