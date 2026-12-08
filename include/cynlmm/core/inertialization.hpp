// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Inertialisation: when the Projector re-matches the character, the new pose is played at once and
// the jump is carried by an offset that decays to zero (no cross-fade, no added latency).
//
//   Damper  : per-bone offsets (scaled angle axis for rotations, vectors for the hips and the root
//             velocity) decayed by an exact critically damped spring (Holden's "dead blending" /
//             decaySpringDamper) with the given half-life.
//   Cubic   : the offset follows x0 (2u^3 - 3u^2 + 1), u = t / blendTime (Bollo's cubic
//             inertialisation with zero initial offset velocity): reaches exactly zero at blendTime.
//   PoseSpaceExponential : offsets on the raw 128-float pose vector, x *= exp(-ln2 dt / halflife).
//             Cheapest form; the GPU crowd path uses it and the CPU session mirrors it bit-for-bit
//             in parity mode.

#pragma once

#include "cynlmm/core/features.hpp"
#include "cynlmm/core/math.hpp"
#include "cynlmm/core/types.hpp"

#include <array>
#include <span>

namespace cynlmm {

enum class InertializationMode : uint8_t { Damper = 0, Cubic = 1, PoseSpaceExponential = 2 };

struct InertializationSettings {
    InertializationMode mode = InertializationMode::Damper;
    float halflife = 0.10f;  // Damper / PoseSpaceExponential (seconds)
    float blendTime = 0.25f; // Cubic (seconds)
};

[[nodiscard]] inline float cubicInertializationWeight(float t, float blendTime) noexcept {
    if (!(blendTime > 0.0f) || t >= blendTime) {
        return 0.0f;
    }
    const float u = t <= 0.0f ? 0.0f : t / blendTime;
    return 2.0f * u * u * u - 3.0f * u * u + 1.0f;
}

[[nodiscard]] inline float exponentialDecayFactor(float halflife, float dt) noexcept {
    return halflife > 0.0f ? std::exp(-kLn2 * dt / halflife) : 0.0f;
}

// Offsets on decoded poses (Damper / Cubic modes).
class PoseInertializer {
public:
    PoseInertializer() { reset(); }
    explicit PoseInertializer(const InertializationSettings& s) : settings_(s) { reset(); }

    void setSettings(const InertializationSettings& s) noexcept { settings_ = s; }
    [[nodiscard]] const InertializationSettings& settings() const noexcept { return settings_; }
    void reset() noexcept;

    // The animation jumps from `src` (what would have played) to `dst` (what plays now).
    void transition(const DecodedPose& src, const DecodedPose& dst) noexcept;
    // Decays the offsets by dt, then applies them to `pose` (the destination animation) in place.
    void update(DecodedPose& pose, float dt) noexcept;

    // Largest remaining rotation offset (radians), for tests and debugging.
    [[nodiscard]] float maxRotationOffset() const noexcept;

private:
    InertializationSettings settings_;
    std::array<Vec3, kBoneCount> rotOffset_{};   // scaled angle axis (cubic: initial offset)
    std::array<Vec3, kBoneCount> rotVel_{};
    Vec3 hipsOffset_{}, hipsVel_{};
    Vec3 rootVelOffset_{}, rootVelVel_{};
    float angVelOffset_ = 0.0f, angVelVel_ = 0.0f;
    // Cubic: offsets captured at the transition and time since.
    std::array<Vec3, kBoneCount> rotOffset0_{};
    Vec3 hipsOffset0_{}, rootVelOffset0_{};
    float angVelOffset0_ = 0.0f;
    float cubicTime_ = 1e9f;
};

// Offsets on the raw pose vector (PoseSpaceExponential mode, GPU crowd parity).
struct PoseVectorInertializer {
    std::array<float, kPoseDim> offset{};

    void reset() noexcept { offset.fill(0.0f); }
    void transition(std::span<const float> ySrc, std::span<const float> yDst) noexcept {
        for (uint32_t i = 0; i < kPoseDim; ++i) {
            offset[i] += ySrc[i] - yDst[i];
        }
    }
    // offset *= decay, then y += offset.
    void update(std::span<float> y, float decay) noexcept {
        for (uint32_t i = 0; i < kPoseDim; ++i) {
            offset[i] *= decay;
            y[i] += offset[i];
        }
    }
};

} // namespace cynlmm
