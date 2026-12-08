// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Anti foot-sliding: foot locking driven by the contact probabilities the Decompressor predicts.
// When a foot's contact rises above `contactOn`, its ankle is pinned where it is in the world; a
// two-bone IK keeps it there while the contact lasts. It unlocks when the contact falls below
// `contactOff` or when the animated ankle drifts farther than `unlockRadius`; the IK target then
// returns to the animation through a decaying offset (no pop).

#pragma once

#include "cynlmm/core/math.hpp"
#include "cynlmm/core/skeleton.hpp"

#include <array>
#include <span>

namespace cynlmm {

struct FootLockSettings {
    bool enabled = true;
    float contactOn = 0.6f;
    float contactOff = 0.4f;
    float unlockRadius = 0.20f;   // metres
    float unlockHalflife = 0.05f; // seconds
};

class FootLocker {
public:
    void reset() noexcept;

    // worldPos/worldRot: FK of the current pose (root included). Adjusts the leg chains in place.
    void apply(const Skeleton& skel, const FootLockSettings& s, const std::array<float, 2>& contacts,
               std::span<Vec3> localPos, std::span<Quat> localRot, std::span<Vec3> worldPos,
               std::span<Quat> worldRot, float dt) noexcept;

    [[nodiscard]] bool locked(int side) const noexcept { return feet_[static_cast<size_t>(side)].locked; }
    [[nodiscard]] Vec3 lockPosition(int side) const noexcept { return feet_[static_cast<size_t>(side)].lockPos; }

private:
    struct Foot {
        bool locked = false;
        bool initialised = false;
        Vec3 lockPos{};
        Vec3 offset{}, offsetVel{};
    };
    std::array<Foot, 2> feet_{};
};

} // namespace cynlmm
