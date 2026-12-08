// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Common types of CyNLMM. Error handling reuses CyNNL 0.4 (cynnl::Status / cynnl::Result<T>):
// no exception crosses the public API.
//
// Conventions (engine-neutral, documented once here):
//   * Units: metres and seconds. Right-handed frame, +Y up, the character faces +Z, its left is +X.
//     A host working in centimetres / Z-up converts at the boundary (see README, "Conventions").
//   * Animation rate: 60 Hz (kFrameRate). Sessions run fixed 60 Hz ticks internally.
//   * Quaternions are (w, x, y, z), unit length, active rotations, q * v * q^-1.
//   * Bone 0 is the "simulation bone" (root): on the ground (y = 0), yaw-only rotation, carrying the
//     root motion. Bone 1 is the hips; every other bone has a fixed rest offset from its parent.

#pragma once

#include "cynnl/core/types.hpp"

#include <cstdint>

namespace cynlmm {

using Status = cynnl::Status;
using StatusCode = cynnl::StatusCode;
template <typename T>
using Result = cynnl::Result<T>;

inline constexpr float kFrameRate = 60.0f;
inline constexpr float kFrameDt = 1.0f / 60.0f;

// Feature trajectory samples: +0.2 s, +0.4 s, +0.6 s at 60 Hz.
inline constexpr uint32_t kTrajectorySamples = 3;
inline constexpr uint32_t kTrajectoryFrames[kTrajectorySamples] = {12u, 24u, 36u};

// Matching feature vector x (27 floats, all expressed in the root frame of the current frame):
//   [ 0, 3) left foot position      [ 3, 6) right foot position
//   [ 6, 9) left foot velocity      [ 9,12) right foot velocity
//   [12,15) hips velocity
//   [15,21) future root positions (x, z) at +12, +24, +36 frames
//   [21,27) future root facing directions (x, z) at +12, +24, +36 frames
inline constexpr uint32_t kFeatureDim = 27;
inline constexpr uint32_t kFeatureLeftFootPos = 0;
inline constexpr uint32_t kFeatureRightFootPos = 3;
inline constexpr uint32_t kFeatureLeftFootVel = 6;
inline constexpr uint32_t kFeatureRightFootVel = 9;
inline constexpr uint32_t kFeatureHipsVel = 12;
inline constexpr uint32_t kFeatureTrajPos = 15;
inline constexpr uint32_t kFeatureTrajDir = 21;
inline constexpr uint32_t kFeatureGroupCount = 7;

// Latent vector z of the Learned Motion Matching networks.
inline constexpr uint32_t kLatentDim = 32;
// Stepper / Decompressor input: [x (27), z (32)] = 59 (<= 64, CyNNL's input limit).
inline constexpr uint32_t kStateDim = kFeatureDim + kLatentDim;

// Neutral skeleton: 21 bones (see skeleton.hpp).
inline constexpr uint32_t kBoneCount = 21;

// Pose vector y decoded by the Decompressor (128 floats, CyNNL's output limit):
//   [  0,120) local rotations of bones 1..20 in continuous 6D form (two first matrix columns)
//   [120,123) hips local position (root frame, metres)
//   [123,125) root linear velocity (x, z) in the root frame (m/s)
//   [125]     root angular velocity around +Y (rad/s)
//   [126,128) foot contact probability (left, right) in [0, 1]
inline constexpr uint32_t kPoseDim = 128;
inline constexpr uint32_t kPoseRot6d = 0;
inline constexpr uint32_t kPoseHipsPos = 120;
inline constexpr uint32_t kPoseRootVel = 123;
inline constexpr uint32_t kPoseRootAngVel = 125;
inline constexpr uint32_t kPoseContacts = 126;

} // namespace cynlmm
