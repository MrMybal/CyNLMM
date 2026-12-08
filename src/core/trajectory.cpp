// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/trajectory.hpp"

namespace cynlmm {

void controllerUpdate(ControllerState& s, const DesiredMotion& d, const TrajectorySettings& t, float dt) noexcept {
    const Vec3 goal{d.velocity.x, 0.0f, d.velocity.z};
    springCharacterUpdate(s.position, s.velocity, s.acceleration, goal, t.velocityHalflife, dt);
    s.position.y = 0.0f;
    s.velocity.y = 0.0f;
    s.acceleration.y = 0.0f;
    springYawUpdate(s.yaw, s.angularVelocity, d.facingYaw, t.rotationHalflife, dt);
}

TrajectoryQuery predictTrajectory(const ControllerState& s, const DesiredMotion& d, const TrajectorySettings& t,
                                  const Vec3& refPosition, float refYaw) noexcept {
    TrajectoryQuery q;
    const Quat inv = conjugate(quatFromYaw(refYaw));
    for (uint32_t k = 0; k < kTrajectorySamples; ++k) {
        ControllerState f = s;
        controllerUpdate(f, d, t, static_cast<float>(kTrajectoryFrames[k]) * kFrameDt);
        Vec3 rel = rotate(inv, f.position - refPosition);
        rel.y = 0.0f;
        q.positions[k] = rel;
        q.directions[k] = rotate(inv, rotate(quatFromYaw(f.yaw), Vec3{0.0f, 0.0f, 1.0f}));
    }
    return q;
}

} // namespace cynlmm
