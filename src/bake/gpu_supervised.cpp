// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// GPU backend of the supervised bake stages: the whole training set lives on the device, every
// step is GatherKernel (random batch, CyNNL's gatherIndex rule) + VkNetwork::recordTrainStepIndirect
// (CyNNL's FP16 / CoopMat training kernels), many steps per submission. The learning-rate schedule is
// applied in segments (one VkNetwork per segment: weights, EMA and step counters carry over through
// uploadFromCpu / downloadToCpu; Adam moments restart, a warm restart per segment).

#include "supervised.hpp"

#include "cynnl/vk/buffer.hpp"
#include "cynnl/vk/gather_kernel.hpp"
#include "cynnl/vk/headless_host.hpp"
#include "cynnl/vk/network.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>

namespace cynlmm::detail {

namespace {

using cynnl::vk::GpuBuffer;

Result<GpuBuffer> uploadPool(const cynnl::vk::HeadlessHost& host, std::span<const float> data) {
    const VkDeviceSize bytes = std::max<VkDeviceSize>(data.size_bytes(), 16);
    auto dev = GpuBuffer::create(host.ctx(), bytes,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!dev.ok()) {
        return dev.status();
    }
    auto stg = GpuBuffer::create(host.ctx(), bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!stg.ok()) {
        return stg.status();
    }
    if (auto st = stg.value().uploadHost(data.data(), data.size_bytes()); !st.ok()) {
        return st;
    }
    const auto& ctx = host.ctx();
    if (auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
            VkBufferCopy c{0, 0, data.size_bytes()};
            ctx.table().vkCmdCopyBuffer(cmd, stg.value().handle(), dev.value().handle(), 1, &c);
            ctx.barrierTransferToCompute(cmd);
        });
        !st.ok()) {
        return st;
    }
    return std::move(dev.value());
}

class GpuSupervisedBackend final : public ISupervisedBackend {
public:
    explicit GpuSupervisedBackend(std::unique_ptr<cynnl::vk::HeadlessHost> host, cynnl::vk::GatherKernel gather)
        : host_(std::move(host)), gather_(std::move(gather)) {
        // One pipeline cache for every VkNetwork of the bake: the learning-rate segments re-create
        // networks with identical kernels, the driver then skips the (CoopMat) pipeline compilation.
        const auto& ctx = host_->ctx();
        VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        if (ctx.table().vkCreatePipelineCache(ctx.device(), &pci, ctx.allocationCallbacks(), &cache_) != VK_SUCCESS) {
            cache_ = VK_NULL_HANDLE;
        }
    }
    ~GpuSupervisedBackend() override {
        if (cache_ != VK_NULL_HANDLE) {
            const auto& ctx = host_->ctx();
            ctx.table().vkDestroyPipelineCache(ctx.device(), cache_, ctx.allocationCallbacks());
        }
    }
    GpuSupervisedBackend(const GpuSupervisedBackend&) = delete;
    GpuSupervisedBackend& operator=(const GpuSupervisedBackend&) = delete;

    std::string name() const override { return "gpu:" + host_->ctx().capabilities().deviceName; }

    Result<float> train(const SupervisedJob& job) override {
        if (!job.network || job.count == 0) {
            return Status::error(StatusCode::InvalidArgument, "supervised (gpu): empty job");
        }
        cynnl::CpuNetwork& net = *job.network;
        const uint32_t inD = net.inputDim(), outD = net.outputDim();
        const uint32_t B = std::max(1u, std::min(job.batch, job.count));
        const auto& ctx = host_->ctx();
        auto poolIn = uploadPool(*host_, job.inputs.first(static_cast<size_t>(job.count) * inD));
        auto poolTgt = uploadPool(*host_, job.targets.first(static_cast<size_t>(job.count) * outD));
        if (!poolIn.ok()) return poolIn.status();
        if (!poolTgt.ok()) return poolTgt.status();
        const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        auto batchIn = GpuBuffer::create(ctx, VkDeviceSize{B} * inD * 4u, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto batchTgt = GpuBuffer::create(ctx, VkDeviceSize{B} * outD * 4u, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        auto countBuf = GpuBuffer::create(ctx, 256, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (!batchIn.ok()) return batchIn.status();
        if (!batchTgt.ok()) return batchTgt.status();
        if (!countBuf.ok()) return countBuf.status();

        const uint32_t segments = std::clamp(job.iterations / 250u, 1u, 8u);
        constexpr uint32_t kStepsPerSubmit = 64;
        std::vector<float> losses;
        uint32_t it = 0;
        for (uint32_t seg = 0; seg < segments; ++seg) {
            const uint32_t segBegin = job.iterations * seg / segments;
            const uint32_t segEnd = job.iterations * (seg + 1) / segments;
            if (segEnd <= segBegin) {
                continue;
            }
            cynnl::vk::VkNetworkCreateInfo ci;
            ci.config = net.config();
            ci.config.optimizer.learningRate =
                scheduledLearningRate(job.learningRate, job.finalLearningRate, (segBegin + segEnd) / 2u, job.iterations);
            ci.config.optimizer.encodingLearningRate = ci.config.optimizer.learningRate;
            ci.config.optimizer.lossScale = 128.0f; // FP16 gradients
            ci.config.optimizer.dynamicLossScale = true;
            ci.maxBatchSize = B;
            ci.maxInferBatchSize = B;
            ci.maxTrainBatchSize = B;
            ci.enableTraining = true;
            ci.pipelineCache = cache_;
            const auto tc0 = std::chrono::steady_clock::now();
            auto vr = cynnl::vk::VkNetwork::create(ctx, ci);
            createSeconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0).count();
            if (!vr.ok()) {
                return vr.status();
            }
            cynnl::vk::VkNetwork& vk = vr.value();
            lastBackend_ = vk.activeTrainBackend();
            for (auto& st : net.mlpOptimStates()) {
                st.currentLossScale = 128.0f;
            }
            if (auto st = vk.uploadFromCpu(host_->queue(), host_->commandPool(), net); !st.ok()) {
                return st;
            }
            while (it < segEnd) {
                const uint32_t steps = std::min(kStepsPerSubmit, segEnd - it);
                Status rec = Status::success();
                auto st = host_->submitAndWait([&](VkCommandBuffer cmd) {
                    for (uint32_t s = 0; s < steps && rec.ok(); ++s) {
                        cynnl::vk::GatherRecordInfo gi;
                        gi.poolInputs = poolIn.value().slice();
                        gi.poolTargets = poolTgt.value().slice();
                        gi.poolCount = job.count;
                        gi.batchSize = B;
                        gi.seed = job.seed * 0x9E3779B97F4A7C15ull + it + s;
                        gi.inputDim = inD;
                        gi.targetDim = outD;
                        gi.outInputs = batchIn.value().slice();
                        gi.outTargets = batchTgt.value().slice();
                        gi.outCount = countBuf.value().slice(0, 4);
                        rec = gather_.record(cmd, gi);
                        if (rec.ok()) {
                            rec = vk.recordTrainStepIndirect(cmd, batchIn.value().slice(), batchTgt.value().slice(),
                                                             countBuf.value().slice(0, 4), B);
                        }
                    }
                });
                if (!rec.ok()) return rec;
                if (!st.ok()) return st;
                it += steps;
                auto loss = vk.readLastLoss(host_->queue(), host_->commandPool());
                if (loss.ok()) {
                    losses.push_back(loss.value());
                }
                if (job.log && (it % 1024u < kStepsPerSubmit || it == job.iterations)) {
                    std::ostringstream o;
                    o << "  " << job.name << " (gpu) " << it << "/" << job.iterations << " loss "
                      << (losses.empty() ? 0.0f : losses.back());
                    job.log(o.str());
                }
            }
            if (auto st = vk.downloadToCpu(host_->queue(), host_->commandPool(), net); !st.ok()) {
                return st;
            }
        }
        if (job.log) {
            std::ostringstream o;
            o << "  " << job.name << " (gpu): network creation " << createSeconds_ << " s total, backend "
              << cynnl::executionBackendName(lastBackend_);
            job.log(o.str());
        }
        // EMA -> master, CPU loss scale back to 1 (CyNLMM's CPU trainers use unscaled gradients).
        net.mlpMasterParams() = net.mlpEmaParams();
        for (auto& st : net.mlpOptimStates()) {
            st.currentLossScale = 1.0f;
        }
        net.syncDerivedWeights();
        if (losses.empty()) {
            return 0.0f;
        }
        const size_t from = losses.size() - std::max<size_t>(1, losses.size() / 10);
        double s = 0.0;
        for (size_t i = from; i < losses.size(); ++i) {
            s += losses[i];
        }
        const float mean = static_cast<float>(s / static_cast<double>(losses.size() - from));
        if (!std::isfinite(mean)) {
            return Status::error(StatusCode::OutOfRange, std::string("supervised (gpu): ") + job.name + " diverged");
        }
        return mean;
    }

private:
    std::unique_ptr<cynnl::vk::HeadlessHost> host_;
    cynnl::vk::GatherKernel gather_;
    VkPipelineCache cache_ = VK_NULL_HANDLE;
    double createSeconds_ = 0.0;
    cynnl::ExecutionBackend lastBackend_ = cynnl::ExecutionBackend::Auto;
};

} // namespace

Result<std::unique_ptr<ISupervisedBackend>> createGpuSupervisedBackend(const std::string& deviceFilter) {
    cynnl::vk::HeadlessHostOptions o;
    o.deviceNameFilter = deviceFilter;
    auto host = cynnl::vk::HeadlessHost::create(o);
    if (!host.ok()) {
        return host.status();
    }
    auto gather = cynnl::vk::GatherKernel::create(host.value()->ctx());
    if (!gather.ok()) {
        return gather.status();
    }
    std::unique_ptr<ISupervisedBackend> b =
        std::make_unique<GpuSupervisedBackend>(std::move(host.value()), std::move(gather.value()));
    return b;
}

} // namespace cynlmm::detail
