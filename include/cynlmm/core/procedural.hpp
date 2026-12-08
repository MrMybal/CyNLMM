// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Built-in procedural locomotion bank (MIT, deterministic, no external data).
//
// A spring character controller (the same critically damped springs as the runtime trajectory
// controller) produces EXACT root motion from scripted commands. A gait generator then plants and
// swings the feet with real foot kinematics: stance feet are fixed in the world (zero sliding,
// contact = 1), swing feet follow a Raibert-style placement towards the predicted landing point
// with a height arc and toe-off / heel-strike pitch, idle feet take corrective steps after turns
// and stops. Legs are solved with analytic two-bone IK; hips bob, sway and lean; spine and head
// counter-rotate; arms swing against the legs.
//
// Clips: Idle, Walk, Jog, Run, Turn Left/Right (in place), Strafe (left / right / backward), Sudden
// Stop, Turn 180, plus a long randomised locomotion clip mixing all of them.

#pragma once

#include "cynlmm/core/database.hpp"
#include "cynlmm/core/types.hpp"

#include <cstdint>

namespace cynlmm {

struct ProceduralOptions {
    uint64_t seed = 1;
    // Seconds of randomised locomotion appended after the scripted clips (split into clips of
    // randomClipSeconds).
    float randomSeconds = 60.0f;
    float randomClipSeconds = 30.0f;
    bool includeScriptedClips = true;
    // Multiplies the duration of every scripted clip.
    float scriptedDurationScale = 1.0f;
    // Speeds (m/s) of the gaits.
    float walkSpeed = 1.4f;
    float jogSpeed = 3.0f;
    float runSpeed = 5.0f;
};

[[nodiscard]] Result<MocapDatabase> generateLocomotionDatabase(const ProceduralOptions& options = {});

} // namespace cynlmm
