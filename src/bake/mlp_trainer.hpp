// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Internal training helper of the baker, built only on CyNNL 0.4's public CPU API.
//
// CpuNetwork::trainStep* trains one network on one loss. Learned Motion Matching needs more:
// gradients that flow from one network into another (Compressor -> Decompressor autoencoder),
// through time (Stepper multi-step rollout) and custom losses. MlpTrainer exposes forward /
// backward with INPUT gradients (CpuMlp::forwardTrain / backwardNetwork) on the master weights of
// a CpuNetwork, accumulates parameter gradients and applies CyNNL's Adam step + EMA
// (stepOptimizer / updateEma). Batches are split into chunks run through cynnl::parallelFor (so
// the host executor is honoured); chunk gradients are summed in chunk order (deterministic for a
// given thread count).

#pragma once

#include "cynnl/core/mlp.hpp"
#include "cynnl/core/network.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace cynlmm::detail {

class MlpTrainer {
public:
    explicit MlpTrainer(cynnl::CpuNetwork& net, uint32_t chunkGrain = 32);

    [[nodiscard]] uint32_t inputDim() const noexcept { return net_->inputDim(); }
    [[nodiscard]] uint32_t outputDim() const noexcept { return net_->outputDim(); }

    // Forward of n samples on network `netId`, kept in `slot` for a later backward.
    void forward(uint32_t slot, std::span<const float> in, std::span<float> out, uint32_t n, uint32_t netId = 0);
    // Backward of `slot`: accumulates the parameter gradients of its network; writes the input
    // gradients to dIn when it is not empty.
    void backward(uint32_t slot, std::span<const float> dOut, std::span<float> dIn);

    // Adam step (+ EMA) of every network that received gradients, then clears them. Gradients are
    // clipped to `clipNorm` (global L2 per network, 0 = off). Returns false when they were not
    // finite (nothing changed).
    bool step(float learningRate, float clipNorm = 0.0f);
    void zeroGrad();

    // Inference with the master weights (training-time evaluation).
    void inferMaster(std::span<const float> in, std::span<float> out, uint32_t n, uint32_t netId = 0) const;
    // Copies the EMA weights into the master weights and re-derives the inference copies.
    void finalizeEma();

private:
    struct Chunk {
        uint32_t begin = 0, end = 0;
        cynnl::MlpForwardCache cache;
    };
    struct Slot {
        uint32_t n = 0;
        uint32_t netId = 0;
        std::vector<float> input;
        std::vector<Chunk> chunks;
    };

    cynnl::CpuNetwork* net_;
    uint32_t grain_;
    uint32_t params_;
    std::vector<Slot> slots_;
    std::vector<float> grads_;              // [networkCount][params]
    std::vector<std::vector<float>> chunkGrads_;
    std::vector<uint8_t> touched_;
};

} // namespace cynlmm::detail
