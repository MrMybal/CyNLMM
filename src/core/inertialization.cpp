// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/inertialization.hpp"

#include <algorithm>
#include <cmath>

namespace cynlmm {

void PoseInertializer::reset() noexcept {
    rotOffset_.fill(Vec3{});
    rotVel_.fill(Vec3{});
    rotOffset0_.fill(Vec3{});
    hipsOffset_ = hipsVel_ = hipsOffset0_ = Vec3{};
    rootVelOffset_ = rootVelVel_ = rootVelOffset0_ = Vec3{};
    angVelOffset_ = angVelVel_ = angVelOffset0_ = 0.0f;
    cubicTime_ = 1e9f;
}

void PoseInertializer::transition(const DecodedPose& src, const DecodedPose& dst) noexcept {
    // New offset = (current offset applied to src) relative to dst, so consecutive transitions
    // never pop: out = offset * dst == old offset * src at the transition instant.
    for (uint32_t b = 1; b < kBoneCount; ++b) {
        const Quat off = quatFromScaledAngleAxis(rotOffset_[b]);
        const Quat q = quatAbs(normalize((off * src.localRotations[b]) * conjugate(dst.localRotations[b])));
        rotOffset_[b] = quatToScaledAngleAxis(q);
    }
    hipsOffset_ = (hipsOffset_ + src.localPositions[BoneHips]) - dst.localPositions[BoneHips];
    rootVelOffset_ = (rootVelOffset_ + src.rootVelocity) - dst.rootVelocity;
    angVelOffset_ = (angVelOffset_ + src.rootAngularVelocity) - dst.rootAngularVelocity;
    rotOffset0_ = rotOffset_;
    hipsOffset0_ = hipsOffset_;
    rootVelOffset0_ = rootVelOffset_;
    angVelOffset0_ = angVelOffset_;
    cubicTime_ = 0.0f;
}

void PoseInertializer::update(DecodedPose& pose, float dt) noexcept {
    if (settings_.mode == InertializationMode::Cubic) {
        cubicTime_ += dt;
        const float w = cubicInertializationWeight(cubicTime_, settings_.blendTime);
        for (uint32_t b = 1; b < kBoneCount; ++b) {
            rotOffset_[b] = rotOffset0_[b] * w;
        }
        hipsOffset_ = hipsOffset0_ * w;
        rootVelOffset_ = rootVelOffset0_ * w;
        angVelOffset_ = angVelOffset0_ * w;
    } else {
        const float hl = std::max(settings_.halflife, 1e-4f);
        for (uint32_t b = 1; b < kBoneCount; ++b) {
            decaySpringDamper(rotOffset_[b], rotVel_[b], hl, dt);
        }
        decaySpringDamper(hipsOffset_, hipsVel_, hl, dt);
        decaySpringDamper(rootVelOffset_, rootVelVel_, hl, dt);
        decaySpringDamper(angVelOffset_, angVelVel_, hl, dt);
    }
    for (uint32_t b = 1; b < kBoneCount; ++b) {
        pose.localRotations[b] = normalize(quatFromScaledAngleAxis(rotOffset_[b]) * pose.localRotations[b]);
    }
    pose.localPositions[BoneHips] += hipsOffset_;
    pose.rootVelocity += rootVelOffset_;
    pose.rootVelocity.y = 0.0f;
    pose.rootAngularVelocity += angVelOffset_;
}

float PoseInertializer::maxRotationOffset() const noexcept {
    float m = 0.0f;
    for (const auto& v : rotOffset_) {
        m = std::max(m, length(v));
    }
    return m;
}

} // namespace cynlmm
