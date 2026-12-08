// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "mlp_trainer.hpp"

#include "cynnl/core/optimizer.hpp"
#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>

namespace cynlmm::detail {

MlpTrainer::MlpTrainer(cynnl::CpuNetwork& net, uint32_t chunkGrain)
    : net_(&net), grain_(std::max(1u, chunkGrain)), params_(net.mlpParamsPerNetwork()) {
    grads_.assign(static_cast<size_t>(params_) * net.networkCount(), 0.0f);
    touched_.assign(net.networkCount(), 0u);
}

void MlpTrainer::forward(uint32_t slot, std::span<const float> in, std::span<float> out, uint32_t n, uint32_t netId) {
    if (slots_.size() <= slot) {
        slots_.resize(slot + 1u);
    }
    Slot& s = slots_[slot];
    const uint32_t inD = net_->inputDim(), outD = net_->outputDim();
    s.n = n;
    s.netId = netId;
    s.input.assign(in.begin(), in.begin() + static_cast<ptrdiff_t>(n) * inD);
    const uint32_t workers = std::max(1u, cynnl::parallelWorkerCount(n, grain_));
    const uint32_t chunk = (n + workers - 1u) / workers;
    const uint32_t used = n == 0 ? 0u : (n + chunk - 1u) / chunk;
    s.chunks.resize(used);
    for (uint32_t c = 0; c < used; ++c) {
        s.chunks[c].begin = c * chunk;
        s.chunks[c].end = std::min(n, (c + 1u) * chunk);
    }
    const auto& mlp = net_->mlp();
    const auto& params = net_->mlpMasterParams();
    const auto& qat = net_->config().qat;
    cynnl::parallelForWorkers(used, used, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t c = b; c < e; ++c) {
            Chunk& ch = s.chunks[c];
            const uint32_t cn = ch.end - ch.begin;
            mlp.forwardTrain({s.input.data() + static_cast<size_t>(ch.begin) * inD, static_cast<size_t>(cn) * inD}, params,
                             {out.data() + static_cast<size_t>(ch.begin) * outD, static_cast<size_t>(cn) * outD}, ch.cache,
                             cn, netId, qat);
        }
    });
}

void MlpTrainer::backward(uint32_t slot, std::span<const float> dOut, std::span<float> dIn) {
    Slot& s = slots_.at(slot);
    const uint32_t inD = net_->inputDim(), outD = net_->outputDim();
    const uint32_t used = static_cast<uint32_t>(s.chunks.size());
    if (chunkGrads_.size() < used) {
        chunkGrads_.resize(used);
    }
    const auto& mlp = net_->mlp();
    const auto& params = net_->mlpMasterParams();
    const auto& qat = net_->config().qat;
    cynnl::parallelForWorkers(used, used, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t c = b; c < e; ++c) {
            Chunk& ch = s.chunks[c];
            const uint32_t cn = ch.end - ch.begin;
            auto& g = chunkGrads_[c];
            g.assign(params_, 0.0f);
            std::span<float> din{};
            if (!dIn.empty()) {
                din = dIn.subspan(static_cast<size_t>(ch.begin) * inD, static_cast<size_t>(cn) * inD);
            }
            mlp.backwardNetwork({s.input.data() + static_cast<size_t>(ch.begin) * inD, static_cast<size_t>(cn) * inD},
                                params, ch.cache,
                                dOut.subspan(static_cast<size_t>(ch.begin) * outD, static_cast<size_t>(cn) * outD), g, din,
                                s.netId, qat);
        }
    });
    float* dst = grads_.data() + static_cast<size_t>(s.netId) * params_;
    for (uint32_t c = 0; c < used; ++c) {
        const float* g = chunkGrads_[c].data();
        for (uint32_t p = 0; p < params_; ++p) {
            dst[p] += g[p];
        }
    }
    touched_[s.netId] = 1u;
}

void MlpTrainer::zeroGrad() {
    std::fill(grads_.begin(), grads_.end(), 0.0f);
    std::fill(touched_.begin(), touched_.end(), 0u);
}

bool MlpTrainer::step(float lr, float clipNorm) {
    const auto& cfg = net_->config();
    bool ok = true;
    for (uint32_t id = 0; id < net_->networkCount(); ++id) {
        if (!touched_[id]) {
            continue;
        }
        std::span<float> g(grads_.data() + static_cast<size_t>(id) * params_, params_);
        if (!cynnl::allFinite(g)) {
            ok = false;
            continue;
        }
        if (clipNorm > 0.0f) {
            double n2 = 0.0;
            for (float v : g) {
                n2 += static_cast<double>(v) * v;
            }
            const float n = static_cast<float>(std::sqrt(n2));
            if (n > clipNorm) {
                const float k = clipNorm / n;
                for (float& v : g) {
                    v *= k;
                }
            }
        }
        auto& state = net_->mlpOptimStates()[id];
        std::span<float> p(net_->mlpMasterParams().data() + static_cast<size_t>(id) * params_, params_);
        if (cynnl::stepOptimizer(p, g, state, cfg.optimizer, lr, net_->mlp().weightDecayMask()) && cfg.ema.enabled) {
            std::span<float> ema(net_->mlpEmaParams().data() + static_cast<size_t>(id) * params_, params_);
            cynnl::updateEma(ema, p, cfg.ema, state.step);
        }
    }
    zeroGrad();
    return ok;
}

void MlpTrainer::inferMaster(std::span<const float> in, std::span<float> out, uint32_t n, uint32_t netId) const {
    const uint32_t inD = net_->inputDim(), outD = net_->outputDim();
    const auto& mlp = net_->mlp();
    const auto params = std::span<const float>(net_->mlpMasterParams()).subspan(static_cast<size_t>(netId) * params_, params_);
    cynnl::parallelFor(n, [&](uint32_t b, uint32_t e, uint32_t) {
        mlp.forwardNetwork(in.subspan(static_cast<size_t>(b) * inD, static_cast<size_t>(e - b) * inD), params,
                           out.subspan(static_cast<size_t>(b) * outD, static_cast<size_t>(e - b) * outD), e - b,
                           cynnl::CpuPrecisionMode::Fp32, nullptr, netId);
    }, 64u);
}

void MlpTrainer::finalizeEma() {
    if (net_->config().ema.enabled) {
        net_->mlpMasterParams() = net_->mlpEmaParams();
    } else {
        net_->mlpEmaParams() = net_->mlpMasterParams();
    }
    net_->syncDerivedWeights();
}

} // namespace cynlmm::detail
