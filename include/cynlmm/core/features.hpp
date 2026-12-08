// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Locomotion feature vector x (27), pose vector y (128) and their normalisation. The layouts are
// documented in types.hpp. Everything here is shared by the baker (to build training data) and
// by the runtime sessions (to decode the Decompressor outputs and to build Projector queries).

#pragma once

#include "cynlmm/core/database.hpp"
#include "cynlmm/core/math.hpp"
#include "cynlmm/core/skeleton.hpp"
#include "cynlmm/core/types.hpp"

#include <array>
#include <span>
#include <vector>

namespace cynlmm {

// Per-group matching weights (feet position, feet velocity, hips velocity, trajectory position,
// trajectory direction), Holden et al. 2020 style.
struct FeatureWeights {
    float footPosition = 0.75f;
    float footVelocity = 1.0f;
    float hipsVelocity = 1.0f;
    float trajectoryPosition = 1.0f;
    float trajectoryDirection = 1.5f;
};

// Per-dimension affine normalisation: n = (v - mean) / scale.
struct Normalization {
    std::vector<float> mean;
    std::vector<float> scale;

    [[nodiscard]] uint32_t dim() const noexcept { return static_cast<uint32_t>(mean.size()); }
    void normalize(std::span<const float> raw, std::span<float> out) const noexcept;
    void denormalize(std::span<const float> norm, std::span<float> out) const noexcept;
    [[nodiscard]] bool valid(uint32_t expectedDim) const noexcept;
};

// Mean / standard deviation per dimension; scale = max(std, floor).
[[nodiscard]] Normalization computeNormalization(std::span<const float> data, uint32_t count, uint32_t dim,
                                                 float scaleFloor = 1e-3f);
// Matching-space normalisation of the features: every dimension of a group is divided by the
// group's mean standard deviation over the group weight (so the weighted L2 distance of
// normalised features is the motion-matching cost).
[[nodiscard]] Normalization computeFeatureNormalization(std::span<const float> features, uint32_t count,
                                                        const FeatureWeights& weights);

// Feature / pose data of a whole database (raw, not normalised).
struct FeatureDatabase {
    uint32_t frameCount = 0;
    std::vector<float> features;    // [frame][kFeatureDim]
    std::vector<float> poses;       // [frame][kPoseDim]
    std::vector<uint32_t> clipStart; // per frame: first frame of its clip
    std::vector<uint32_t> clipEnd;   // per frame: one past the last frame of its clip
    std::vector<uint8_t> matchable;  // per frame: 1 when the full trajectory window lies in the clip

    [[nodiscard]] std::span<const float> feature(uint32_t f) const noexcept {
        return {features.data() + static_cast<size_t>(f) * kFeatureDim, kFeatureDim};
    }
    [[nodiscard]] std::span<const float> pose(uint32_t f) const noexcept {
        return {poses.data() + static_cast<size_t>(f) * kPoseDim, kPoseDim};
    }
};

// Requires the neutral 21-bone topology (contacts from the database).
[[nodiscard]] Result<FeatureDatabase> buildFeatureDatabase(const MocapDatabase& db);

// ---------------------------------------------------------------------------------------------
// Pose vector y <-> transforms
// ---------------------------------------------------------------------------------------------
struct DecodedPose {
    std::array<Vec3, kBoneCount> localPositions{}; // bone 0 = identity (root-relative pose)
    std::array<Quat, kBoneCount> localRotations{};
    Vec3 rootVelocity{};      // root frame, m/s (y = 0)
    float rootAngularVelocity = 0.0f; // rad/s around +Y
    std::array<float, 2> contacts{};
};

// Encodes the root-relative pose of a frame (localRot[0] / localPos[0] are ignored).
void encodePose(std::span<const Vec3> localPositions, std::span<const Quat> localRotations,
                const Vec3& rootVelocity, float rootAngularVelocity, const std::array<float, 2>& contacts,
                std::span<float> y) noexcept;
// Decodes y (6D -> Gram-Schmidt -> quaternion). Non-hips bones take the skeleton's rest offsets.
void decodePose(const Skeleton& skel, std::span<const float> y, DecodedPose& out) noexcept;

// ---------------------------------------------------------------------------------------------
// Query trajectory (runtime): the desired future of the character, relative to its current root.
// ---------------------------------------------------------------------------------------------
struct TrajectoryQuery {
    std::array<Vec3, kTrajectorySamples> positions{};  // root frame (y ignored)
    std::array<Vec3, kTrajectorySamples> directions{}; // root frame, unit facing (y ignored)
};
// Replaces the trajectory part of a raw feature vector.
void writeTrajectoryFeatures(const TrajectoryQuery& q, std::span<float> features) noexcept;

} // namespace cynlmm
