// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Internal: supervised (input -> target, mean squared error) training of one CyNNL network, the
// part of the bake that can run either on the CPU (MlpTrainer) or on a Vulkan device (VkNetwork +
// GatherKernel, see gpu_supervised.cpp when CYNLMM_HAS_VULKAN_BAKER).

#pragma once

#include "cynlmm/core/types.hpp"

#include "cynnl/core/network.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace cynlmm::detail {

struct SupervisedJob {
    const char* name = "";
    cynnl::CpuNetwork* network = nullptr;  // trained in place (EMA folded into master at the end)
    std::span<const float> inputs;         // [count][inputDim]
    std::span<const float> targets;        // [count][outputDim]
    uint32_t count = 0;
    uint32_t iterations = 0;
    uint32_t batch = 512;
    float learningRate = 1e-3f;            // exponential decay to finalLearningRate
    float finalLearningRate = 1e-4f;
    uint64_t seed = 1;
    std::function<void(const std::string&)> log;
};

// Returns the mean training loss of the last 5 % of the iterations (normalised space).
class ISupervisedBackend {
public:
    virtual ~ISupervisedBackend() = default;
    [[nodiscard]] virtual Result<float> train(const SupervisedJob& job) = 0;
    [[nodiscard]] virtual std::string name() const = 0;
};

[[nodiscard]] std::unique_ptr<ISupervisedBackend> createCpuSupervisedBackend();

#if CYNLMM_HAS_VULKAN_BAKER
// Fails (Unsupported / DeviceError) when no suitable Vulkan device exists.
[[nodiscard]] Result<std::unique_ptr<ISupervisedBackend>> createGpuSupervisedBackend(const std::string& deviceFilter);
#endif

// Learning rate of iteration `it` out of `count`: exponential interpolation lr0 -> lr1.
[[nodiscard]] float scheduledLearningRate(float lr0, float lr1, uint32_t it, uint32_t count) noexcept;

// Deterministic splitmix64 stream.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) noexcept : state(seed ^ 0x9E3779B97F4A7C15ull) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() noexcept { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }
    uint32_t below(uint32_t n) noexcept { return n ? static_cast<uint32_t>(next() % n) : 0u; }
    float normal() noexcept;
};

} // namespace cynlmm::detail
