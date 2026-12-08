// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Canonical motion-capture bank (offline / baking side): local transforms of every bone at 60 Hz,
// foot contacts and clip ranges. Produced by the procedural generator (procedural.hpp) or by the
// BVH importer (bvh.hpp); consumed by the feature extraction (features.hpp), the classic KNN
// motion matcher (knn.hpp) and the baker.

#pragma once

#include "cynlmm/core/math.hpp"
#include "cynlmm/core/skeleton.hpp"
#include "cynlmm/core/types.hpp"

#include <span>
#include <string>
#include <vector>

namespace cynlmm {

struct Clip {
    std::string name;
    uint32_t start = 0;
    uint32_t count = 0;
};

struct MocapDatabase {
    Skeleton skeleton;
    float frameRate = kFrameRate;
    uint32_t frameCount = 0;
    // [frame * boneCount + bone]. Bone 0 is the WORLD transform of the simulation bone (y = 0,
    // yaw-only rotation); every other bone is relative to its parent.
    std::vector<Vec3> localPositions;
    std::vector<Quat> localRotations;
    // [frame * 2 + side], side 0 = left, 1 = right; 1 while the foot is planted.
    std::vector<uint8_t> contacts;
    // Contiguous, non-overlapping clips covering [0, frameCount) in order.
    std::vector<Clip> clips;

    [[nodiscard]] uint32_t boneCount() const noexcept { return skeleton.boneCount(); }
    [[nodiscard]] std::span<const Vec3> framePositions(uint32_t f) const noexcept {
        return {localPositions.data() + static_cast<size_t>(f) * boneCount(), boneCount()};
    }
    [[nodiscard]] std::span<const Quat> frameRotations(uint32_t f) const noexcept {
        return {localRotations.data() + static_cast<size_t>(f) * boneCount(), boneCount()};
    }
    [[nodiscard]] Status validate() const;

    // Bytes of the raw animation a classic motion matcher keeps resident: every bone's local
    // position (3 floats) + rotation (4 floats) per frame, plus contacts.
    [[nodiscard]] uint64_t rawBytes() const noexcept {
        return static_cast<uint64_t>(frameCount) * boneCount() * (3u + 4u) * sizeof(float) +
               static_cast<uint64_t>(frameCount) * 2u;
    }

    // Appends `other` (same skeleton) as new clips.
    Status append(const MocapDatabase& other);
};

} // namespace cynlmm
