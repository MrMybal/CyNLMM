// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Spring trajectory controller (the "simulation" of the character): the host gives a desired
// planar velocity and facing; critically damped springs move a simulated root, and the same exact
// spring formulas predict where it will be at +0.2 s, +0.4 s and +0.6 s. That prediction, expressed
// in the simulated root frame, is the trajectory part of the Projector query. The character root
// (animation root motion) is pulled towards the simulation by the session (Holden 2020, "Code vs
// Data Driven Displacement"). Mirrored in shaders/public/cynlmm.slang.

#pragma once

#include "cynlmm/core/features.hpp"
#include "cynlmm/core/math.hpp"
#include "cynlmm/core/types.hpp"

namespace cynlmm {

struct TrajectorySettings {
    float velocityHalflife = 0.27f;
    float rotationHalflife = 0.27f;
};

struct ControllerState {
    Vec3 position{};     // y = 0
    Vec3 velocity{};
    Vec3 acceleration{};
    float yaw = 0.0f;
    float angularVelocity = 0.0f;
};

struct DesiredMotion {
    Vec3 velocity{};        // world, planar (y ignored), m/s
    float facingYaw = 0.0f; // world yaw the character should face (radians, around +Y, 0 = +Z)
};

void controllerUpdate(ControllerState& s, const DesiredMotion& d, const TrajectorySettings& t, float dt) noexcept;

// Future of the simulation at kTrajectoryFrames, expressed in the frame of the character root
// (refPosition, refYaw): any lag of the character behind its simulation is part of the query.
[[nodiscard]] TrajectoryQuery predictTrajectory(const ControllerState& s, const DesiredMotion& d,
                                                const TrajectorySettings& t, const Vec3& refPosition,
                                                float refYaw) noexcept;

} // namespace cynlmm
