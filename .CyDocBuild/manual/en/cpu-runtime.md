---
id: cpu-runtime
title: CPU runtime
description: Load an asset, animate characters and read poses for gameplay or skinning.
section: Runtime
parent: overview
order: 3
revision: 1
previous: baking
next: gpu-runtime
---

## Create a session {#create}

Include `cynlmm/core/cpu_session.hpp` and link `cynlmm::core`. The following function creates one character and advances it once. In an application, retain the asset, session and character ID, then set the desired motion and update every frame.

```cpp
#include "cynlmm/core/cpu_session.hpp"
#include <memory>
#include <utility>

cynlmm::Status firstTick(const char* filename) {
    auto loaded = cynlmm::loadAsset(filename);
    if (!loaded.ok()) return loaded.status();
    auto asset = std::make_shared<const cynlmm::LmmAsset>(std::move(loaded.value()));
    auto created = cynlmm::CpuLmmSession::create(asset);
    if (!created.ok()) return created.status();
    auto session = std::move(created.value());
    auto added = session.addCharacter({0, 0, 0}, 0.0f);
    if (!added.ok()) return added.status();
    const auto id = added.value();
    auto status = session.setDesiredMotion(id, {{0, 0, 1}, 0.0f});
    if (!status.ok()) return status;
    return session.update(1.0f / 60.0f);
}
```

`CpuSessionDesc` defaults to 64 characters and a Projector search interval of 10 ticks. Searches are staggered across characters. Abrupt input changes can force a search when `forceSearchOnInputChange` is enabled. Check every returned `Status` or `Result` before using its output.

## Update and read poses {#poses}

`setDesiredMotion(id, motion)` takes a world-space planar velocity and facing yaw; the input persists. `update(dt)` accumulates time and performs fixed 60 Hz ticks, preserving the remainder. `tick()` advances exactly one tick.

Each tick runs Stepper, spring controller, scheduled Projector searches, Decompressor, inertialization, root motion, forward kinematics and foot locking. `pose(id)` returns a `CharacterPoseView` with local/world transforms, contacts, locked-foot flags and root velocity. Its spans refer to session-owned storage; consume or copy them before mutating or destroying the session.

`writeWorldMatrices(id, out3x4)` writes 21 row-major 3×4 world matrices: provide space for `kBoneCount * 12` floats. Apply your renderer's skinning conventions and inverse-bind transforms as needed; these are world matrices, not a complete renderer.

## Public controls {#controls}

| API / setting | Purpose |
| --- | --- |
| `resetCharacter(id, position, yaw)` | Teleport and initialize an idle state. |
| `requestSearch(id)` | Request a Projector search on the next tick. |
| `setTrajectoryOverride(id, optionalQuery)` | Bypass predicted trajectory with a root-space query; clear with `std::nullopt`. |
| `RootMode::AnimationDriven` | Use animation root motion. |
| `RootMode::SimulationAdjusted` | Pull root motion towards the spring simulation; default. |
| `state(id)` / `rawPose(id)` | Inspect normalized motion state and undecorated Decompressor output. |
| `simulation(id)` / `stats()` | Inspect controller state and tick/search counts. |

Valid character IDs come from `addCharacter`; do not pass arbitrary IDs to pose/state accessors. `maxCharacters` is the capacity chosen at creation.

## Host services and parity {#host}

Batched inference and per-character processing use `cynnl::parallelFor`. Install a host `IParallelExecutor` through `cynnl::setParallelExecutor`, or use CyNNL's pool. `cynnl::setHostAllocator` provides the allocation integration. A session is not thread-safe; separate sessions may run on different threads with appropriate host synchronization.

`gpuParityMode=true` selects the GPU-style arithmetic: exponential pose-space inertialization, no foot locking and no forced searches. Pair it with `CpuPrecisionMode::Fp16Emulated` for [GPU comparisons](doc:gpu-runtime#parity); it is not the normal CPU gameplay mode.
