// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Neutral 21-bone skeleton (metres, +Y up, facing +Z, left = +X) and forward kinematics.
//
//   0 Root (simulation bone)      7 LeftArm        14 LeftLeg
//   1 Hips                        8 LeftForeArm    15 LeftFoot
//   2 Spine                       9 LeftHand       16 LeftToe
//   3 Spine1                     10 RightShoulder  17 RightUpLeg
//   4 Head                       11 RightArm       18 RightLeg
//   5 LeftShoulder               12 RightForeArm   19 RightFoot
//   6 ... (see Bone enum)        13 RightHand      20 RightToe
//
// The rest pose has the arms hanging down, so arm swing is a rotation around the local X axis.

#pragma once

#include "cynlmm/core/math.hpp"
#include "cynlmm/core/types.hpp"

#include <array>
#include <span>
#include <string>
#include <vector>

namespace cynlmm {

enum Bone : uint32_t {
    BoneRoot = 0,
    BoneHips,
    BoneSpine,
    BoneSpine1,
    BoneHead,
    BoneLeftShoulder,
    BoneLeftArm,
    BoneLeftForeArm,
    BoneLeftHand,
    BoneRightShoulder,
    BoneRightArm,
    BoneRightForeArm,
    BoneRightHand,
    BoneLeftUpLeg,
    BoneLeftLeg,
    BoneLeftFoot,
    BoneLeftToe,
    BoneRightUpLeg,
    BoneRightLeg,
    BoneRightFoot,
    BoneRightToe,
};
static_assert(BoneRightToe + 1 == kBoneCount, "Bone enum must cover the 21 bones");

struct Skeleton {
    std::vector<std::string> names;
    std::vector<int32_t> parents;       // -1 for the root; parents[i] < i
    std::vector<Vec3> restOffsets;      // local translation from the parent in the rest pose

    [[nodiscard]] uint32_t boneCount() const noexcept { return static_cast<uint32_t>(parents.size()); }
    [[nodiscard]] int32_t find(std::string_view name) const noexcept;
    [[nodiscard]] Status validate() const;
};

// The skeleton every CyNLMM pose vector refers to.
[[nodiscard]] Skeleton makeNeutralSkeleton();

// Lengths used by the two-bone IK of the legs (thigh, shin) of a skeleton.
struct LegChain {
    uint32_t upLeg, leg, foot, toe;
};
inline constexpr LegChain kLeftLeg{BoneLeftUpLeg, BoneLeftLeg, BoneLeftFoot, BoneLeftToe};
inline constexpr LegChain kRightLeg{BoneRightUpLeg, BoneRightLeg, BoneRightFoot, BoneRightToe};

// Forward kinematics. localPos/localRot have one entry per bone (bone 0 = world transform of the
// root). Outputs world positions and rotations.
void forwardKinematics(const Skeleton& skel, std::span<const Vec3> localPos, std::span<const Quat> localRot,
                       std::span<Vec3> worldPos, std::span<Quat> worldRot) noexcept;

// Two-bone IK on a leg: sets the local rotations of upLeg and leg so that the ankle (foot bone
// origin) reaches `target` (world), the knee bending towards `kneeForward` (world, unit).
// worldPos/worldRot must hold a valid FK of the current pose; the function updates the chain's
// world transforms (upLeg, leg, foot, toe) in place and keeps the foot's WORLD rotation.
void solveTwoBoneLegIk(const Skeleton& skel, const LegChain& chain, const Vec3& target, const Vec3& kneeForward,
                       std::span<Vec3> localPos, std::span<Quat> localRot,
                       std::span<Vec3> worldPos, std::span<Quat> worldRot) noexcept;

} // namespace cynlmm
