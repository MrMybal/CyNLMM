// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// VkLmmSession: Learned Motion Matching for crowds (1k - 10k+ agents) on Vulkan 1.3/1.4, on the
// host's device (cynnl::vk::VkContext from an ExternalVkContext: CyNLMM never creates a device).
//
// One 60 Hz tick is recorded into the HOST's command buffer (nothing submitted, nothing waited on):
//
//   Stepper   VkNetwork::recordInfer          s (N)            -> delta (N)
//   lmm_integrate                             s += delta ; spring controllers ; queries of the due
//                                             agents (i % interval == tick % interval, j = i / interval)
//   Projector VkNetwork::recordInfer          queries (M)      -> s_new (M)
//   Decompressor x2                           s (N), s_new (M) -> y (N), y_new (M)
//   lmm_finalize                              transitions + pose-space exponential inertialisation,
//                                             6D -> quaternions, root motion (+ adjustment towards the
//                                             simulation), output poses, world matrices (FK)
//
// The networks run on CyNNL's best inference backend of the device (CoopMat / CoopVec / FP16).
// CpuLmmSession with CpuSessionDesc::gpuParityMode = true (and CpuPrecisionMode::Fp16Emulated)
// runs exactly the same arithmetic on the CPU (parity tests).
//
// Host data (desired motion, new agents) is written with vkCmdUpdateBuffer at the start of the next
// recordTick, so the session's host API is safe while earlier ticks are in flight. A session is not
// thread-safe.

#pragma once

#include "cynlmm/core/asset.hpp"
#include "cynlmm/core/trajectory.hpp"
#include "cynlmm/core/types.hpp"
#include "cynlmm/vk/shader_source.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/context.hpp"

#include <memory>
#include <span>
#include <vector>

namespace cynlmm::vk {

struct VkSessionDesc {
    uint32_t maxAgents = 10000;
    uint32_t searchIntervalFrames = 10;   // Projector every N ticks per agent (staggered), 0 = never
    float inertializationHalflife = 0.10f;
    float rootAdjustHalflife = 0.20f;
    float maxSimulationDrift = 0.40f;
    TrajectorySettings trajectory{};
    cynnl::ExecutionBackend backend = cynnl::ExecutionBackend::Auto;
    bool worldMatrices = true;            // FK + 3x4 world matrices per bone (skinning)
    // Precision of the CPU Projector / Decompressor that initialise new agents (parity tests use
    // Fp16Emulated, like the GPU FP16 path).
    cynnl::CpuPrecisionMode initPrecision = cynnl::CpuPrecisionMode::Fp32;
    // Pipeline cache of the networks and kernels (VK_NULL_HANDLE = ExternalVkContext::pipelineCache):
    // sessions created with the same cache skip the (CoopMat) pipeline compilation.
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    // CyNLMM kernels when CYNLMM_EMBED_SPIRV=OFF (SpirvLibrary); nullptr = embedded copies.
    const IShaderBinarySource* shaderSource = nullptr;
};

// One agent of the output buffer (96 floats, see LMM_OUT_STRIDE in cynlmm.slang).
struct GpuAgentPose {
    float rootPosition[3];
    float rootYaw;
    float hipsPosition[3];          // root-relative
    float contacts[2];
    float rootVelocity[2];          // root frame (x, z), m/s
    float rootAngularVelocity;      // rad/s
    float localRotations[kBoneCount][4]; // (w, x, y, z); bone 0 = world root rotation
};
static_assert(sizeof(GpuAgentPose) == 96 * sizeof(float), "GpuAgentPose must mirror LMM_OUT_STRIDE");

class VkLmmSession {
public:
    VkLmmSession();
    ~VkLmmSession();
    VkLmmSession(VkLmmSession&&) noexcept;
    VkLmmSession& operator=(VkLmmSession&&) noexcept;
    VkLmmSession(const VkLmmSession&) = delete;
    VkLmmSession& operator=(const VkLmmSession&) = delete;

    // Creates the networks and buffers; `queue` / `pool` upload the weights once (synchronous).
    [[nodiscard]] static Result<VkLmmSession> create(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                                     std::shared_ptr<const LmmAsset> asset,
                                                     const VkSessionDesc& desc = {});

    // Host API (applied by the next recordTick).
    [[nodiscard]] Result<uint32_t> addAgent(const Vec3& position = {}, float yaw = 0.0f);
    [[nodiscard]] Status setDesiredMotion(uint32_t id, const DesiredMotion& motion);
    [[nodiscard]] uint32_t agentCount() const noexcept;
    [[nodiscard]] uint64_t tickCount() const noexcept;

    // Records one 60 Hz tick (pending host data first). Ends with a compute -> compute/transfer/host
    // barrier so the outputs can be read by later passes or copied.
    [[nodiscard]] Status recordTick(VkCommandBuffer cmd);
    // Copies the output poses ([agentCount][96] floats) into `dst` (TRANSFER_DST) + host barrier.
    [[nodiscard]] Status recordReadback(VkCommandBuffer cmd, cynnl::vk::BufferSlice dst) const;

    // Synchronous helpers (tests, tools, benchmarks).
    [[nodiscard]] Status tick(VkQueue queue, VkCommandPool pool, uint32_t ticks = 1);
    [[nodiscard]] Status readPoses(VkQueue queue, VkCommandPool pool, std::vector<GpuAgentPose>& out) const;
    [[nodiscard]] Status readWorldMatrices(VkQueue queue, VkCommandPool pool, std::vector<float>& out) const;
    [[nodiscard]] Status readStates(VkQueue queue, VkCommandPool pool, std::vector<float>& out) const;

    // Device buffers (for rendering: skinning straight from the world matrices).
    [[nodiscard]] cynnl::vk::BufferSlice posesBuffer() const noexcept;
    [[nodiscard]] cynnl::vk::BufferSlice worldMatricesBuffer() const noexcept; // [N][21][12] floats
    [[nodiscard]] uint64_t deviceBytes() const noexcept;
    [[nodiscard]] cynnl::ExecutionBackend inferBackend() const noexcept;
    [[nodiscard]] const VkSessionDesc& desc() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynlmm::vk
