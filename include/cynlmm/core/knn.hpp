// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Classic motion matching baseline: exact nearest neighbour (squared L2 in the normalised,
// weighted feature space) over every matchable frame, accelerated with two levels of axis-aligned
// bounding boxes (16 and 64 frames, as in Holden et al. 2020) that bound the cost of whole blocks.
// Used (1) by the baker to build the Projector's training pairs, (2) by the benchmarks as the
// reference "KNN motion matching" whose memory and latency LMM replaces.

#pragma once

#include "cynlmm/core/types.hpp"

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace cynlmm {

struct KnnMatch {
    uint32_t index = std::numeric_limits<uint32_t>::max();
    float cost = std::numeric_limits<float>::infinity();
    [[nodiscard]] bool valid() const noexcept { return index != std::numeric_limits<uint32_t>::max(); }
};

class KnnMatcher {
public:
    KnnMatcher() = default;

    // features: [count][dim] already normalised; matchable: optional per-frame flags (empty = all).
    [[nodiscard]] static Result<KnnMatcher> build(std::span<const float> features, uint32_t count, uint32_t dim,
                                                  std::span<const uint8_t> matchable = {});

    // Exact best match; frames whose cost cannot beat `bestCost` are skipped.
    [[nodiscard]] KnnMatch search(std::span<const float> query, float bestCost = std::numeric_limits<float>::infinity()) const noexcept;
    // Reference exhaustive search (no acceleration structure).
    [[nodiscard]] KnnMatch searchBruteForce(std::span<const float> query) const noexcept;

    [[nodiscard]] uint32_t count() const noexcept { return count_; }
    [[nodiscard]] uint32_t dim() const noexcept { return dim_; }
    [[nodiscard]] std::span<const float> feature(uint32_t i) const noexcept {
        return {features_.data() + static_cast<size_t>(i) * dim_, dim_};
    }
    // Resident bytes of the search structure (features + bounding boxes + flags).
    [[nodiscard]] uint64_t memoryBytes() const noexcept;

private:
    uint32_t count_ = 0;
    uint32_t dim_ = 0;
    std::vector<float> features_;
    std::vector<uint8_t> matchable_;
    std::vector<float> smallMin_, smallMax_, largeMin_, largeMax_;
};

} // namespace cynlmm
