// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/skeleton.hpp"

#include <algorithm>
#include <cmath>

namespace cynlmm {

int32_t Skeleton::find(std::string_view name) const noexcept {
    for (size_t i = 0; i < names.size(); ++i) {
        if (names[i] == name) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

Status Skeleton::validate() const {
    const size_t n = parents.size();
    if (n == 0 || n > 256) {
        return Status::error(StatusCode::InvalidArgument, "Skeleton: bone count must be in [1, 256]");
    }
    if (names.size() != n || restOffsets.size() != n) {
        return Status::error(StatusCode::InvalidArgument, "Skeleton: names / parents / restOffsets size mismatch");
    }
    if (parents[0] != -1) {
        return Status::error(StatusCode::InvalidArgument, "Skeleton: bone 0 must be the root (parent -1)");
    }
    for (size_t i = 1; i < n; ++i) {
        if (parents[i] < 0 || static_cast<size_t>(parents[i]) >= i) {
            return Status::error(StatusCode::InvalidArgument,
                                 "Skeleton: parents must precede their children (bone " + std::to_string(i) + ")");
        }
    }
    return Status::success();
}

Skeleton makeNeutralSkeleton() {
    Skeleton s;
    struct B {
        const char* name;
        int32_t parent;
        Vec3 offset;
    };
    // Hips 0.95 m above the ground; ankles at 0.05 m; arms hanging down.
    static constexpr B kBones[kBoneCount] = {
        {"Root", -1, {0.0f, 0.0f, 0.0f}},
        {"Hips", BoneRoot, {0.0f, 0.95f, 0.0f}},
        {"Spine", BoneHips, {0.0f, 0.10f, 0.0f}},
        {"Spine1", BoneSpine, {0.0f, 0.20f, 0.0f}},
        {"Head", BoneSpine1, {0.0f, 0.27f, 0.0f}},
        {"LeftShoulder", BoneSpine1, {0.05f, 0.18f, 0.0f}},
        {"LeftArm", BoneLeftShoulder, {0.13f, 0.0f, 0.0f}},
        {"LeftForeArm", BoneLeftArm, {0.0f, -0.28f, 0.0f}},
        {"LeftHand", BoneLeftForeArm, {0.0f, -0.26f, 0.0f}},
        {"RightShoulder", BoneSpine1, {-0.05f, 0.18f, 0.0f}},
        {"RightArm", BoneRightShoulder, {-0.13f, 0.0f, 0.0f}},
        {"RightForeArm", BoneRightArm, {0.0f, -0.28f, 0.0f}},
        {"RightHand", BoneRightForeArm, {0.0f, -0.26f, 0.0f}},
        {"LeftUpLeg", BoneHips, {0.09f, -0.05f, 0.0f}},
        {"LeftLeg", BoneLeftUpLeg, {0.0f, -0.43f, 0.0f}},
        {"LeftFoot", BoneLeftLeg, {0.0f, -0.42f, 0.0f}},
        {"LeftToe", BoneLeftFoot, {0.0f, -0.05f, 0.13f}},
        {"RightUpLeg", BoneHips, {-0.09f, -0.05f, 0.0f}},
        {"RightLeg", BoneRightUpLeg, {0.0f, -0.43f, 0.0f}},
        {"RightFoot", BoneRightLeg, {0.0f, -0.42f, 0.0f}},
        {"RightToe", BoneRightFoot, {0.0f, -0.05f, 0.13f}},
    };
    for (const auto& b : kBones) {
        s.names.emplace_back(b.name);
        s.parents.push_back(b.parent);
        s.restOffsets.push_back(b.offset);
    }
    return s;
}

void forwardKinematics(const Skeleton& skel, std::span<const Vec3> localPos, std::span<const Quat> localRot,
                       std::span<Vec3> worldPos, std::span<Quat> worldRot) noexcept {
    const uint32_t n = skel.boneCount();
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t p = skel.parents[i];
        if (p < 0) {
            worldPos[i] = localPos[i];
            worldRot[i] = localRot[i];
        } else {
            worldPos[i] = worldPos[p] + rotate(worldRot[p], localPos[i]);
            worldRot[i] = worldRot[p] * localRot[i];
        }
    }
}

namespace {

[[nodiscard]] float safeAcos(float x) noexcept { return std::acos(std::clamp(x, -1.0f, 1.0f)); }

} // namespace

void solveTwoBoneLegIk(const Skeleton& skel, const LegChain& chain, const Vec3& target, const Vec3& kneeForward,
                       std::span<Vec3> localPos, std::span<Quat> localRot,
                       std::span<Vec3> worldPos, std::span<Quat> worldRot) noexcept {
    const uint32_t ia = chain.upLeg, ib = chain.leg, ic = chain.foot, it = chain.toe;
    const Vec3 a = worldPos[ia], b = worldPos[ib], c = worldPos[ic];
    const Quat footWorld = worldRot[ic];

    const float lab = length(b - a);
    const float lcb = length(c - b);
    const float eps = 1e-4f;
    const float lat = std::clamp(length(target - a), eps, lab + lcb - eps);

    const Vec3 ca = normalize(c - a), ba = normalize(b - a), ab = normalize(a - b), cb = normalize(c - b);
    const Vec3 ta = normalize(target - a, ca);

    const float acAb0 = safeAcos(dot(ca, ba));
    const float baBc0 = safeAcos(dot(ab, cb));
    const float acAt0 = safeAcos(dot(ca, ta));
    const float acAb1 = safeAcos((lcb * lcb - lab * lab - lat * lat) / (-2.0f * lab * lat));
    const float baBc1 = safeAcos((lat * lat - lab * lab - lcb * lcb) / (-2.0f * lab * lcb));

    // Bend plane: the current one when the knee is bent, otherwise the knee hint.
    Vec3 axis0 = cross(c - a, b - a);
    if (length(axis0) < 1e-5f) {
        axis0 = cross(c - a, kneeForward);
    }
    axis0 = normalize(axis0, {1.0f, 0.0f, 0.0f});
    Vec3 axis1 = cross(c - a, target - a);
    const bool hasAxis1 = length(axis1) > 1e-7f;
    axis1 = normalize(axis1, axis0);

    const Quat aGr = worldRot[ia];
    const Quat bGr = worldRot[ib];
    Quat aLr = localRot[ia] * quatFromAxisAngle(inverseRotate(aGr, axis0), acAb1 - acAb0);
    if (hasAxis1) {
        aLr = aLr * quatFromAxisAngle(inverseRotate(aGr, axis1), acAt0);
    }
    const Quat bLr = localRot[ib] * quatFromAxisAngle(inverseRotate(bGr, axis0), baBc1 - baBc0);
    localRot[ia] = normalize(aLr);
    localRot[ib] = normalize(bLr);

    // Update the chain's world transforms; keep the foot's world rotation.
    const int32_t pa = skel.parents[ia];
    worldRot[ia] = worldRot[pa] * localRot[ia];
    worldPos[ia] = worldPos[pa] + rotate(worldRot[pa], localPos[ia]);
    worldRot[ib] = worldRot[ia] * localRot[ib];
    worldPos[ib] = worldPos[ia] + rotate(worldRot[ia], localPos[ib]);
    localRot[ic] = normalize(conjugate(worldRot[ib]) * footWorld);
    worldRot[ic] = worldRot[ib] * localRot[ic];
    worldPos[ic] = worldPos[ib] + rotate(worldRot[ib], localPos[ic]);
    worldRot[it] = worldRot[ic] * localRot[it];
    worldPos[it] = worldPos[ic] + rotate(worldRot[ic], localPos[it]);
}

} // namespace cynlmm
