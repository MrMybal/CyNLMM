---
id: gpu-runtime
title: Vulkan crowd runtime
description: Record crowd animation on the host device and consume GPU pose buffers.
section: Runtime
parent: cpu-runtime
order: 4
revision: 1
previous: cpu-runtime
next: data-format
---

## Host-owned Vulkan {#setup}

Include `cynlmm/vk/vk_session.hpp` and link `cynlmm::vk`. Build with `CYNLMM_ENABLE_VULKAN=ON`, a Vulkan SDK and Slang. CyNLMM does not create an application device. Wrap the host's device with CyNNL's `VkContext::create(ExternalVkContext{...})` and keep the context, device, queue and command pool alive while they are used.

The main creation signature is:

```cpp
static Result<VkLmmSession> create(
    const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
    std::shared_ptr<const LmmAsset> asset, const VkSessionDesc& desc = {});
```

Creation uploads network weights synchronously. Check the returned result, then call `addAgent(position, yaw)` for each agent and retain the returned IDs. `VkSessionDesc::maxAgents` defaults to 10,000. Use valid returned IDs for `setDesiredMotion` and check its status.

## Record a frame {#recording}

`recordTick(cmd)` records one fixed 60 Hz tick into the supplied command buffer. The host manages recording, submission, synchronization and resource lifetime. Accumulate frame time in your host and record the required number of ticks; do not make animation speed depend on rendering frame rate.

The sequence is Stepper → `lmm_integrate` → scheduled Projector → Decompressor → `lmm_finalize`. Finalization handles transitions, exponential pose-space inertialization, 6D rotation decoding, root motion, forward kinematics and optional world matrices. The GPU path does not run the CPU foot-locking solver.

Pending host data, including desired motion and newly added agents, are written using `vkCmdUpdateBuffer` at the next tick. Host setters can be used while earlier ticks are in flight, but the session itself is not thread-safe. Do not concurrently record or mutate one session from multiple host threads.

## Output buffers {#buffers}

| Accessor | Layout / role |
| --- | --- |
| `posesBuffer()` | One `GpuAgentPose` per agent: 96 floats, including root, hips, contacts, velocities and 21 local quaternions. |
| `worldMatricesBuffer()` | `[agentCount][21][12]` floats, row-major 3×4 world matrices when enabled. |
| `deviceBytes()` | Device memory attributed to the session. |
| `inferBackend()` | Selected CyNNL inference backend. |

Use the matrix buffer in the host's skinning pipeline. `recordTick` ends with a compute/transfer/host visibility barrier; add synchronization appropriate to your own rendering stages and queue transfers. `recordReadback` copies pose output to a `TRANSFER_DST` slice. Synchronous `tick`, `readPoses`, `readWorldMatrices` and `readStates` are convenient for tools and diagnostics, but waiting for GPU readback every frame defeats an asynchronous rendering workflow.

## Backend, startup and parity {#parity}

CyNNL selects among its available CoopMat, CoopVec and FP16 paths. Device capability and driver support determine the usable backend; Vulkan version alone is not sufficient. Supply a persistent `VkPipelineCache` through `VkSessionDesc::pipelineCache` or the external context to reuse pipeline compilation work. Initial compilation of `balanced` CoopMat networks took 130–160 seconds in the recorded setup; later session creation was under one second.

For numerical comparison, create a CPU session with `gpuParityMode=true` and `CpuPrecisionMode::Fp16Emulated`, matching the GPU session settings. Normal CPU mode includes different transition and foot-lock behavior. See [performance](doc:performance#gpu) for the recorded comparison scope.
