// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/vk/vk_session.hpp"

#include "cynlmm/core/features.hpp"
#include "cynlmm/core/inertialization.hpp"
#include "cynlmm/core/math.hpp"

#include "cynnl/vk/compute_kernel.hpp"
#include "cynnl/vk/network.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace cynlmm::vk {

using cynnl::vk::BufferSlice;
using cynnl::vk::ComputeKernel;
using cynnl::vk::GpuBuffer;
using cynnl::vk::VkContext;
using cynnl::vk::VkNetwork;

namespace {

constexpr uint32_t kAgentStride = 16;
constexpr uint32_t kDesiredStride = 4;
constexpr uint32_t kOutStride = 96;
constexpr uint32_t kWorldStride = kBoneCount * 12u;
constexpr uint32_t kParamCount = 512;
constexpr uint32_t kParamFeatMean = 0, kParamFeatScale = 27, kParamPoseMean = 54, kParamPoseScale = 182,
                   kParamDeltaMean = 310, kParamDeltaScale = 369, kParamRest = 428, kParamParents = 491;
constexpr uint32_t kGroupSize = 64;

struct LmmCrowdPush {
    uint32_t agentCount;
    uint32_t dueCount;
    uint32_t interval;
    uint32_t phase;
    float dt;
    float decay;
    float velHalflife;
    float rotHalflife;
    float rootAdjustAlpha;
    float maxDrift;
    uint32_t writeWorld;
    uint32_t pad0;
};
static_assert(sizeof(LmmCrowdPush) == 48);

// Dirty range of a host mirror, in elements.
struct DirtyRange {
    uint32_t begin = UINT32_MAX, end = 0;
    void add(uint32_t b, uint32_t e) noexcept {
        begin = std::min(begin, b);
        end = std::max(end, e);
    }
    [[nodiscard]] bool empty() const noexcept { return begin >= end; }
    void clear() noexcept { *this = {}; }
};

Result<GpuBuffer> deviceBuffer(const VkContext& ctx, VkDeviceSize bytes) {
    return GpuBuffer::create(ctx, std::max<VkDeviceSize>(bytes, 16),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
}

// vkCmdUpdateBuffer in chunks of <= 65536 bytes.
void updateBuffer(const VkContext& ctx, VkCommandBuffer cmd, const GpuBuffer& dst, VkDeviceSize offset, const void* data,
                  VkDeviceSize bytes) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (bytes > 0) {
        const VkDeviceSize n = std::min<VkDeviceSize>(bytes, 65536);
        ctx.table().vkCmdUpdateBuffer(cmd, dst.handle(), offset, n, p);
        offset += n;
        p += n;
        bytes -= n;
    }
}

} // namespace

struct VkLmmSession::Impl {
    VkContext ctx;
    std::shared_ptr<const LmmAsset> asset;
    VkSessionDesc desc;
    VkNetwork stepper, projector, decompressor;
    ComputeKernel integrate, finalize;
    GpuBuffer params, states, deltas, agents, desired, queries, projOut, yCur, yNew, inert, poses, world;
    uint32_t count = 0;
    uint64_t ticks = 0;
    uint64_t bytes = 0;
    // Host mirrors (authoritative only for the dirty ranges / for `desired`).
    std::vector<float> hostAgents, hostStates, hostDesired;
    DirtyRange newAgents, dirtyDesired;
    cynnl::CpuInferWorkspace wsProj, wsDec;

    Result<std::span<const uint32_t>> spirv(const char* name) const {
        std::span<const uint32_t> w;
        if (desc.shaderSource) {
            w = desc.shaderSource->spirv(name);
        }
        if (w.empty()) {
            w = embeddedSpirv(name);
        }
        if (w.empty()) {
            return Status::error(StatusCode::Unsupported, std::string("VkLmmSession: no SPIR-V for ") + name +
                                                              " (CYNLMM_EMBED_SPIRV=OFF: pass a SpirvLibrary)");
        }
        return w;
    }

    Status addBuffer(GpuBuffer& b, VkDeviceSize sizeBytes) {
        auto r = deviceBuffer(ctx, sizeBytes);
        if (!r.ok()) {
            return r.status();
        }
        b = std::move(r.value());
        bytes += b.size();
        return Status::success();
    }

    LmmCrowdPush push(uint32_t dueCount, uint32_t phase) const {
        LmmCrowdPush p{};
        p.agentCount = count;
        p.dueCount = dueCount;
        p.interval = desc.searchIntervalFrames;
        p.phase = phase;
        p.dt = kFrameDt;
        p.decay = exponentialDecayFactor(desc.inertializationHalflife, kFrameDt);
        p.velHalflife = desc.trajectory.velocityHalflife;
        p.rotHalflife = desc.trajectory.rotationHalflife;
        p.rootAdjustAlpha = 1.0f - std::exp(-kLn2 * kFrameDt / std::max(desc.rootAdjustHalflife, 1e-4f));
        p.maxDrift = desc.maxSimulationDrift;
        p.writeWorld = desc.worldMatrices ? 1u : 0u;
        return p;
    }
};

VkLmmSession::VkLmmSession() = default;
VkLmmSession::~VkLmmSession() = default;
VkLmmSession::VkLmmSession(VkLmmSession&&) noexcept = default;
VkLmmSession& VkLmmSession::operator=(VkLmmSession&&) noexcept = default;

Result<VkLmmSession> VkLmmSession::create(const VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                          std::shared_ptr<const LmmAsset> asset, const VkSessionDesc& desc) {
    if (!ctx.valid() || !asset) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: invalid context or null asset");
    }
    if (auto st = asset->validate(); !st.ok()) {
        return st;
    }
    if (desc.maxAgents == 0 || desc.maxAgents > (1u << 22)) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: maxAgents must be in [1, 2^22]");
    }
    if (!(desc.inertializationHalflife > 0.0f) || !(desc.rootAdjustHalflife > 0.0f) || !(desc.maxSimulationDrift > 0.0f)) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: half-lives and drift must be > 0");
    }
    VkLmmSession s;
    s.impl_ = std::make_unique<Impl>();
    Impl& im = *s.impl_;
    im.ctx = ctx;
    im.asset = std::move(asset);
    im.desc = desc;
    const uint32_t n = desc.maxAgents;

    // Networks (inference only), weights uploaded once.
    auto makeNet = [&](const cynnl::CpuNetwork& cpu, VkNetwork& out) -> Status {
        cynnl::vk::VkNetworkCreateInfo ci;
        ci.config = cpu.config();
        ci.maxBatchSize = n;
        ci.maxInferBatchSize = n;
        ci.inferBackend = desc.backend;
        ci.enableTraining = false;
        ci.pipelineCache = desc.pipelineCache;
        auto r = VkNetwork::create(ctx, ci);
        if (!r.ok()) {
            return r.status();
        }
        out = std::move(r.value());
        return out.uploadFromCpu(queue, pool, cpu);
    };
    if (auto st = makeNet(im.asset->stepper, im.stepper); !st.ok()) return st;
    if (auto st = makeNet(im.asset->projector, im.projector); !st.ok()) return st;
    if (auto st = makeNet(im.asset->decompressor, im.decompressor); !st.ok()) return st;

    // Kernels.
    auto makeKernel = [&](const char* name, uint32_t buffers, ComputeKernel& out) -> Status {
        auto w = im.spirv(name);
        if (!w.ok()) {
            return w.status();
        }
        cynnl::vk::ComputeKernelDesc kd;
        kd.spirv = w.value();
        kd.entryPoint = "main";
        kd.storageBufferCount = buffers;
        kd.pushConstantBytes = sizeof(LmmCrowdPush);
        kd.pipelineCache = desc.pipelineCache;
        auto r = ComputeKernel::create(ctx, kd);
        if (!r.ok()) {
            return r.status();
        }
        out = std::move(r.value());
        return Status::success();
    };
    if (auto st = makeKernel("lmm_integrate", 6, im.integrate); !st.ok()) return st;
    if (auto st = makeKernel("lmm_finalize", 9, im.finalize); !st.ok()) return st;

    // Buffers.
    const VkDeviceSize f = sizeof(float);
    for (auto [buf, sz] : {std::pair{&im.params, VkDeviceSize{kParamCount} * f},
                           std::pair{&im.states, VkDeviceSize{n} * kStateDim * f},
                           std::pair{&im.deltas, VkDeviceSize{n} * kStateDim * f},
                           std::pair{&im.agents, VkDeviceSize{n} * kAgentStride * f},
                           std::pair{&im.desired, VkDeviceSize{n} * kDesiredStride * f},
                           std::pair{&im.queries, VkDeviceSize{n} * kFeatureDim * f},
                           std::pair{&im.projOut, VkDeviceSize{n} * kStateDim * f},
                           std::pair{&im.yCur, VkDeviceSize{n} * kPoseDim * f},
                           std::pair{&im.yNew, VkDeviceSize{n} * kPoseDim * f},
                           std::pair{&im.inert, VkDeviceSize{n} * kPoseDim * f},
                           std::pair{&im.poses, VkDeviceSize{n} * kOutStride * f},
                           std::pair{&im.world, VkDeviceSize{desc.worldMatrices ? n : 1u} * kWorldStride * f}}) {
        if (auto st = im.addBuffer(*buf, sz); !st.ok()) {
            return st;
        }
    }

    // Parameters: normalisations + skeleton.
    std::array<float, kParamCount> p{};
    const LmmAsset& a = *im.asset;
    std::copy(a.features.mean.begin(), a.features.mean.end(), p.begin() + kParamFeatMean);
    std::copy(a.features.scale.begin(), a.features.scale.end(), p.begin() + kParamFeatScale);
    std::copy(a.pose.mean.begin(), a.pose.mean.end(), p.begin() + kParamPoseMean);
    std::copy(a.pose.scale.begin(), a.pose.scale.end(), p.begin() + kParamPoseScale);
    std::copy(a.delta.mean.begin(), a.delta.mean.end(), p.begin() + kParamDeltaMean);
    std::copy(a.delta.scale.begin(), a.delta.scale.end(), p.begin() + kParamDeltaScale);
    for (uint32_t b = 0; b < kBoneCount; ++b) {
        p[kParamRest + b * 3 + 0] = a.skeleton.restOffsets[b].x;
        p[kParamRest + b * 3 + 1] = a.skeleton.restOffsets[b].y;
        p[kParamRest + b * 3 + 2] = a.skeleton.restOffsets[b].z;
        p[kParamParents + b] = static_cast<float>(std::max(0, a.skeleton.parents[b]));
    }
    if (auto st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            updateBuffer(ctx, cmd, im.params, 0, p.data(), sizeof(p));
            ctx.table().vkCmdFillBuffer(cmd, im.inert.handle(), 0, VK_WHOLE_SIZE, 0u);
            ctx.table().vkCmdFillBuffer(cmd, im.desired.handle(), 0, VK_WHOLE_SIZE, 0u);
            ctx.barrierTransferToCompute(cmd);
        });
        !st.ok()) {
        return st;
    }

    im.hostAgents.assign(static_cast<size_t>(n) * kAgentStride, 0.0f);
    im.hostStates.assign(static_cast<size_t>(n) * kStateDim, 0.0f);
    im.hostDesired.assign(static_cast<size_t>(n) * kDesiredStride, 0.0f);
    auto wp = cynnl::CpuInferWorkspace::create(a.projector, 1u);
    auto wd = cynnl::CpuInferWorkspace::create(a.decompressor, 1u);
    if (!wp.ok() || !wd.ok()) {
        return Status::error(StatusCode::OutOfRange, "VkLmmSession: cannot create CPU workspaces");
    }
    im.wsProj = std::move(wp.value());
    im.wsDec = std::move(wd.value());
    return s;
}

Result<uint32_t> VkLmmSession::addAgent(const Vec3& position, float yaw) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: not created");
    }
    Impl& im = *impl_;
    if (im.count >= im.desc.maxAgents) {
        return Status::error(StatusCode::OutOfRange, "VkLmmSession: maxAgents reached");
    }
    const uint32_t id = im.count;
    const LmmAsset& a = *im.asset;
    // Same initialisation as CpuLmmSession: idle query from the mean features, Projector.
    ControllerState sim;
    sim.position = Vec3{position.x, 0.0f, position.z};
    sim.yaw = wrapAngle(yaw);
    DesiredMotion d;
    d.facingYaw = sim.yaw;
    float raw[kFeatureDim];
    const float zeros[kFeatureDim] = {};
    a.features.denormalize(zeros, raw);
    writeTrajectoryFeatures(predictTrajectory(sim, d, im.desc.trajectory, sim.position, sim.yaw), raw);
    float q[kFeatureDim];
    a.features.normalize(raw, q);
    float* s = im.hostStates.data() + static_cast<size_t>(id) * kStateDim;
    if (auto st = a.projector.infer(q, {s, kStateDim}, 1u, im.wsProj, true, 0, im.desc.initPrecision); !st.ok()) {
        return st;
    }
    float* ag = im.hostAgents.data() + static_cast<size_t>(id) * kAgentStride;
    std::fill(ag, ag + kAgentStride, 0.0f);
    ag[0] = sim.position.x;
    ag[2] = sim.position.z;
    ag[3] = sim.yaw;
    ag[11] = sim.yaw;
    ag[12] = sim.position.x;
    ag[14] = sim.position.z;
    float* de = im.hostDesired.data() + static_cast<size_t>(id) * kDesiredStride;
    de[0] = 0.0f;
    de[1] = 0.0f;
    de[2] = sim.yaw;
    de[3] = 0.0f;
    im.newAgents.add(id, id + 1);
    im.dirtyDesired.add(id, id + 1);
    ++im.count;
    return id;
}

Status VkLmmSession::setDesiredMotion(uint32_t id, const DesiredMotion& m) {
    if (!impl_ || id >= impl_->count) {
        return Status::error(StatusCode::OutOfRange, "VkLmmSession: unknown agent");
    }
    float* de = impl_->hostDesired.data() + static_cast<size_t>(id) * kDesiredStride;
    de[0] = m.velocity.x;
    de[1] = m.velocity.z;
    de[2] = m.facingYaw;
    impl_->dirtyDesired.add(id, id + 1);
    return Status::success();
}

uint32_t VkLmmSession::agentCount() const noexcept { return impl_ ? impl_->count : 0u; }
uint64_t VkLmmSession::tickCount() const noexcept { return impl_ ? impl_->ticks : 0u; }

Status VkLmmSession::recordTick(VkCommandBuffer cmd) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: not created");
    }
    Impl& im = *impl_;
    const VkContext& ctx = im.ctx;
    const uint32_t n = im.count;
    const VkDeviceSize f = sizeof(float);
    // 0. Pending host data.
    bool uploaded = false;
    if (!im.newAgents.empty()) {
        const uint32_t b = im.newAgents.begin, e = im.newAgents.end;
        updateBuffer(ctx, cmd, im.agents, VkDeviceSize{b} * kAgentStride * f, im.hostAgents.data() + size_t{b} * kAgentStride,
                     VkDeviceSize{e - b} * kAgentStride * f);
        updateBuffer(ctx, cmd, im.states, VkDeviceSize{b} * kStateDim * f, im.hostStates.data() + size_t{b} * kStateDim,
                     VkDeviceSize{e - b} * kStateDim * f);
        ctx.table().vkCmdFillBuffer(cmd, im.inert.handle(), VkDeviceSize{b} * kPoseDim * f, VkDeviceSize{e - b} * kPoseDim * f, 0u);
        im.newAgents.clear();
        uploaded = true;
    }
    if (!im.dirtyDesired.empty()) {
        const uint32_t b = im.dirtyDesired.begin, e = im.dirtyDesired.end;
        updateBuffer(ctx, cmd, im.desired, VkDeviceSize{b} * kDesiredStride * f, im.hostDesired.data() + size_t{b} * kDesiredStride,
                     VkDeviceSize{e - b} * kDesiredStride * f);
        im.dirtyDesired.clear();
        uploaded = true;
    }
    if (uploaded) {
        ctx.barrierTransferToCompute(cmd);
    }
    if (n == 0) {
        ++im.ticks;
        return Status::success();
    }
    const uint32_t interval = im.desc.searchIntervalFrames;
    const uint32_t phase = interval ? static_cast<uint32_t>(im.ticks % interval) : 0u;
    const uint32_t m = (interval && phase < n) ? (n - 1u - phase) / interval + 1u : 0u;
    const LmmCrowdPush pc = im.push(m, phase);
    const uint64_t groups = (n + kGroupSize - 1u) / kGroupSize;

    // 1. Stepper.
    if (auto st = im.stepper.recordInfer(cmd, im.states.slice(0, VkDeviceSize{n} * kStateDim * f),
                                         im.deltas.slice(0, VkDeviceSize{n} * kStateDim * f), n);
        !st.ok()) {
        return st;
    }
    ctx.barrierComputeToCompute(cmd);
    // 2. Integrate + queries.
    {
        const BufferSlice b[6] = {im.states.slice(), im.deltas.slice(), im.agents.slice(),
                                  im.desired.slice(), im.queries.slice(), im.params.slice()};
        if (auto st = im.integrate.bind(cmd, b, &pc, sizeof(pc), nullptr, cynnl::vk::BindingHint::Static); !st.ok()) {
            return st;
        }
        im.integrate.dispatchLinear(cmd, groups);
    }
    // 3. Projector, 4. Decompressor x2 (each record* starts with its own entry barrier).
    if (m > 0) {
        if (auto st = im.projector.recordInfer(cmd, im.queries.slice(0, VkDeviceSize{m} * kFeatureDim * f),
                                               im.projOut.slice(0, VkDeviceSize{m} * kStateDim * f), m);
            !st.ok()) {
            return st;
        }
    }
    if (auto st = im.decompressor.recordInfer(cmd, im.states.slice(0, VkDeviceSize{n} * kStateDim * f),
                                              im.yCur.slice(0, VkDeviceSize{n} * kPoseDim * f), n);
        !st.ok()) {
        return st;
    }
    if (m > 0) {
        if (auto st = im.decompressor.recordInfer(cmd, im.projOut.slice(0, VkDeviceSize{m} * kStateDim * f),
                                                  im.yNew.slice(0, VkDeviceSize{m} * kPoseDim * f), m);
            !st.ok()) {
            return st;
        }
    }
    ctx.barrierComputeToCompute(cmd);
    // 5. Finalize.
    {
        const BufferSlice b[9] = {im.states.slice(), im.projOut.slice(), im.yCur.slice(), im.yNew.slice(), im.agents.slice(),
                                  im.inert.slice(),  im.poses.slice(),   im.world.slice(), im.params.slice()};
        if (auto st = im.finalize.bind(cmd, b, &pc, sizeof(pc), nullptr, cynnl::vk::BindingHint::Static); !st.ok()) {
            return st;
        }
        im.finalize.dispatchLinear(cmd, groups);
    }
    ctx.barrierAllComputeTransfer(cmd);
    ++im.ticks;
    return Status::success();
}

Status VkLmmSession::recordReadback(VkCommandBuffer cmd, BufferSlice dst) const {
    if (!impl_ || !dst.valid()) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: invalid readback");
    }
    const VkDeviceSize bytes = VkDeviceSize{impl_->count} * kOutStride * sizeof(float);
    if (dst.size < bytes) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: readback buffer too small");
    }
    if (bytes == 0) {
        return Status::success();
    }
    impl_->ctx.barrierComputeToTransfer(cmd);
    VkBufferCopy c{0, dst.offset, bytes};
    impl_->ctx.table().vkCmdCopyBuffer(cmd, impl_->poses.handle(), dst.buffer, 1, &c);
    impl_->ctx.barrierToHost(cmd);
    return Status::success();
}

Status VkLmmSession::tick(VkQueue queue, VkCommandPool pool, uint32_t ticks) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: not created");
    }
    Status err = Status::success();
    auto st = cynnl::vk::submitOneShot(impl_->ctx, queue, pool, [&](VkCommandBuffer cmd) {
        for (uint32_t t = 0; t < ticks && err.ok(); ++t) {
            err = recordTick(cmd);
        }
    });
    return err.ok() ? st : err;
}

namespace {

Status readBuffer(const VkContext& ctx, VkQueue queue, VkCommandPool pool, const GpuBuffer& src, VkDeviceSize bytes, void* dst) {
    if (bytes == 0) {
        return Status::success();
    }
    auto host = GpuBuffer::create(ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!host.ok()) {
        return host.status();
    }
    if (auto st = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
            ctx.barrierComputeToTransfer(cmd);
            VkBufferCopy c{0, 0, bytes};
            ctx.table().vkCmdCopyBuffer(cmd, src.handle(), host.value().handle(), 1, &c);
            ctx.barrierToHost(cmd);
        });
        !st.ok()) {
        return st;
    }
    return host.value().downloadHost(dst, bytes);
}

} // namespace

Status VkLmmSession::readPoses(VkQueue queue, VkCommandPool pool, std::vector<GpuAgentPose>& out) const {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: not created");
    }
    out.resize(impl_->count);
    return readBuffer(impl_->ctx, queue, pool, impl_->poses, VkDeviceSize{impl_->count} * sizeof(GpuAgentPose), out.data());
}

Status VkLmmSession::readWorldMatrices(VkQueue queue, VkCommandPool pool, std::vector<float>& out) const {
    if (!impl_ || !impl_->desc.worldMatrices) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: world matrices disabled");
    }
    out.resize(static_cast<size_t>(impl_->count) * kWorldStride);
    return readBuffer(impl_->ctx, queue, pool, impl_->world, out.size() * sizeof(float), out.data());
}

Status VkLmmSession::readStates(VkQueue queue, VkCommandPool pool, std::vector<float>& out) const {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "VkLmmSession: not created");
    }
    out.resize(static_cast<size_t>(impl_->count) * kStateDim);
    return readBuffer(impl_->ctx, queue, pool, impl_->states, out.size() * sizeof(float), out.data());
}

BufferSlice VkLmmSession::posesBuffer() const noexcept { return impl_ ? impl_->poses.slice() : BufferSlice{}; }
BufferSlice VkLmmSession::worldMatricesBuffer() const noexcept { return impl_ ? impl_->world.slice() : BufferSlice{}; }
uint64_t VkLmmSession::deviceBytes() const noexcept { return impl_ ? impl_->bytes : 0u; }
cynnl::ExecutionBackend VkLmmSession::inferBackend() const noexcept {
    return impl_ ? impl_->decompressor.activeInferBackend() : cynnl::ExecutionBackend::Auto;
}
const VkSessionDesc& VkLmmSession::desc() const noexcept { return impl_->desc; }

} // namespace cynlmm::vk
