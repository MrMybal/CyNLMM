// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/knn.hpp"

#include <algorithm>
#include <cmath>

namespace cynlmm {

namespace {

constexpr uint32_t kSmall = 16;
constexpr uint32_t kLarge = 64;

[[nodiscard]] float boxCost(const float* q, const float* mn, const float* mx, uint32_t dim) noexcept {
    float c = 0.0f;
    for (uint32_t d = 0; d < dim; ++d) {
        const float v = std::clamp(q[d], mn[d], mx[d]) - q[d];
        c += v * v;
    }
    return c;
}

} // namespace

Result<KnnMatcher> KnnMatcher::build(std::span<const float> features, uint32_t count, uint32_t dim,
                                     std::span<const uint8_t> matchable) {
    if (dim == 0 || dim > 256 || count == 0) {
        return Status::error(StatusCode::InvalidArgument, "KnnMatcher: empty database or invalid dimension");
    }
    if (features.size() < static_cast<size_t>(count) * dim || (!matchable.empty() && matchable.size() < count)) {
        return Status::error(StatusCode::InvalidArgument, "KnnMatcher: spans smaller than count * dim");
    }
    KnnMatcher m;
    m.count_ = count;
    m.dim_ = dim;
    m.features_.assign(features.begin(), features.begin() + static_cast<ptrdiff_t>(count) * dim);
    m.matchable_.assign(count, 1u);
    if (!matchable.empty()) {
        std::copy_n(matchable.begin(), count, m.matchable_.begin());
    }
    auto buildBoxes = [&](uint32_t size, std::vector<float>& mn, std::vector<float>& mx) {
        const uint32_t nb = (count + size - 1u) / size;
        mn.assign(static_cast<size_t>(nb) * dim, std::numeric_limits<float>::infinity());
        mx.assign(static_cast<size_t>(nb) * dim, -std::numeric_limits<float>::infinity());
        for (uint32_t i = 0; i < count; ++i) {
            if (!m.matchable_[i]) {
                continue;
            }
            const uint32_t b = i / size;
            const float* f = m.features_.data() + static_cast<size_t>(i) * dim;
            for (uint32_t d = 0; d < dim; ++d) {
                mn[static_cast<size_t>(b) * dim + d] = std::min(mn[static_cast<size_t>(b) * dim + d], f[d]);
                mx[static_cast<size_t>(b) * dim + d] = std::max(mx[static_cast<size_t>(b) * dim + d], f[d]);
            }
        }
    };
    buildBoxes(kSmall, m.smallMin_, m.smallMax_);
    buildBoxes(kLarge, m.largeMin_, m.largeMax_);
    return m;
}

KnnMatch KnnMatcher::search(std::span<const float> query, float bestCost) const noexcept {
    KnnMatch best;
    best.cost = bestCost;
    const float* q = query.data();
    const uint32_t nLarge = (count_ + kLarge - 1u) / kLarge;
    for (uint32_t L = 0; L < nLarge; ++L) {
        const float* mn = largeMin_.data() + static_cast<size_t>(L) * dim_;
        if (!(mn[0] <= largeMax_[static_cast<size_t>(L) * dim_])) {
            continue; // empty box (no matchable frame)
        }
        if (boxCost(q, mn, largeMax_.data() + static_cast<size_t>(L) * dim_, dim_) >= best.cost) {
            continue;
        }
        const uint32_t sBegin = L * (kLarge / kSmall);
        const uint32_t sEnd = std::min(sBegin + kLarge / kSmall, (count_ + kSmall - 1u) / kSmall);
        for (uint32_t S = sBegin; S < sEnd; ++S) {
            const float* smn = smallMin_.data() + static_cast<size_t>(S) * dim_;
            if (!(smn[0] <= smallMax_[static_cast<size_t>(S) * dim_])) {
                continue;
            }
            if (boxCost(q, smn, smallMax_.data() + static_cast<size_t>(S) * dim_, dim_) >= best.cost) {
                continue;
            }
            const uint32_t iEnd = std::min(count_, (S + 1u) * kSmall);
            for (uint32_t i = S * kSmall; i < iEnd; ++i) {
                if (!matchable_[i]) {
                    continue;
                }
                const float* f = features_.data() + static_cast<size_t>(i) * dim_;
                float c = 0.0f;
                for (uint32_t d = 0; d < dim_; ++d) {
                    const float v = f[d] - q[d];
                    c += v * v;
                    if (c >= best.cost) {
                        break;
                    }
                }
                if (c < best.cost) {
                    best.cost = c;
                    best.index = i;
                }
            }
        }
    }
    return best;
}

KnnMatch KnnMatcher::searchBruteForce(std::span<const float> query) const noexcept {
    KnnMatch best;
    for (uint32_t i = 0; i < count_; ++i) {
        if (!matchable_[i]) {
            continue;
        }
        const float* f = features_.data() + static_cast<size_t>(i) * dim_;
        float c = 0.0f;
        for (uint32_t d = 0; d < dim_; ++d) {
            const float v = f[d] - query[d];
            c += v * v;
        }
        if (c < best.cost) {
            best.cost = c;
            best.index = i;
        }
    }
    return best;
}

uint64_t KnnMatcher::memoryBytes() const noexcept {
    return (features_.size() + smallMin_.size() * 2u + largeMin_.size() * 2u) * sizeof(float) + matchable_.size();
}

} // namespace cynlmm
