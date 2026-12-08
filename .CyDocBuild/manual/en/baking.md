---
id: baking
title: Bake a motion bank
description: Import BVH animation, choose a preset and train the runtime networks.
section: Guides
parent: overview
order: 2
revision: 1
previous: quickstart
next: cpu-runtime
---

## Procedural bank or BVH {#input}

Without `--bvh`, `cynlmm-bake` uses its procedural 21-bone locomotion bank: walking, jogging, running, turns, strafing, stops and a randomized segment. Imported BVH clips are appended to that bank unless `--no-procedural` is supplied.

```sh
cynlmm-bake --preset tiny --backend cpu --bvh walk.bvh --bvh run.bvh --bvh-scale 0.01 --out mocap.cynlmm
cynlmm-bake --preset balanced --backend auto --bvh walk.bvh --no-procedural --out locomotion.cynlmm
```

Use `--bvh-scale` to convert source units to metres (default 0.01) and `--bvh-zup` for Z-up input. Retargeting maps common bone aliases, including `mixamorig:` prefixes, onto the neutral skeleton. Intermediate joints are folded into the mapped child. Inspect the result with your own clips; mapping names alone does not establish animation quality.

## Command-line options {#options}

| Option | Meaning |
| --- | --- |
| `--preset tiny\|balanced` | Network sizes and training budget; default `balanced`. |
| `--backend auto\|gpu\|cpu` | Backend for supervised stages; default `auto`. |
| `--device name` | Vulkan device-name substring filter. |
| `--bvh file` | BVH input; repeat for multiple clips. |
| `--bvh-scale value` | Source-unit to metre conversion. |
| `--bvh-zup` | Convert Z-up input. |
| `--no-procedural` | Use only imported BVH; requires at least one clip. |
| `--seed value` | Training seed; default 1234. |
| `--threads count` | CPU worker count; 0 means all. |
| `--out file` | Output asset; default `locomotion.cynlmm`. |
| `--quiet` | Suppress training progress. |
| `--help` | Display usage and version. |

An explicit `gpu` request needs the Vulkan-enabled build and a compatible device. `auto` selects a GPU when available. It does not move every training stage to the GPU.

## Training stages {#training}

The baker uses SiLU activations, Adam, EMA weights and a decaying learning rate. `BakeConfig::fromPreset` supplies the preset configuration; its public fields let C++ callers adjust the iteration counts, network shapes and loss weights.

1. Train Compressor and Decompressor together as an autoencoder, with pose, velocity, latent regularization and temporal smoothness losses. Fold latent normalization into the Decompressor, then refine it with supervised training.
2. Pretrain the Stepper on one-step deltas, then train multi-step BPTT rollouts with noisy starts and push-forward states.
3. Train the Projector against exact KNN matches using exact queries, noisy queries and mixed trajectories.
4. Evaluate reconstruction, rollout drift and memory use, and save the runtime networks and normalization data.

GPU baking accelerates supervised Decompressor refinement, Stepper pretraining and Projector training through CyNNL. The autoencoder and BPTT rollout stages stay on CPU because they need input gradients. These stages can dominate the total time for `balanced`.

| Preset | Runtime network shapes | Runtime parameters | Example asset size |
| --- | --- | --- | --- |
| `tiny` | All networks 64 × 2 hidden layers | 37,942 | About 153 KiB |
| `balanced` | Decompressor/Projector 128 × 3, Stepper 128 × 2 | 133,238 | About 525 KiB |

These sizes describe the included example bank. Use the actual serialized size and evaluation output for your asset. Keep the `.cynlmm` file with your application; the training-only Compressor and motion bank are not required by runtime sessions.

## C++ entry points {#api}

Include `cynlmm/bake/baker.hpp` and link `cynlmm::bake`. `bake(database, config, source)` accepts a prepared `MocapDatabase`; `bakeProcedural(config)` creates the built-in bank. Both return `Result<BakeOutput>`. Check `ok()` before accessing `value()`, then use `saveAsset(output.asset, path)` and check its returned `Status`.
