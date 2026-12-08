// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/foot_lock.hpp"

namespace cynlmm {

void FootLocker::reset() noexcept { feet_ = {}; }

void FootLocker::apply(const Skeleton& skel, const FootLockSettings& s, const std::array<float, 2>& contacts,
                       std::span<Vec3> localPos, std::span<Quat> localRot, std::span<Vec3> worldPos,
                       std::span<Quat> worldRot, float dt) noexcept {
    if (!s.enabled) {
        feet_ = {};
        return;
    }
    for (int side = 0; side < 2; ++side) {
        Foot& f = feet_[static_cast<size_t>(side)];
        const LegChain& c = side == 0 ? kLeftLeg : kRightLeg;
        const Vec3 anim = worldPos[c.foot];
        const float contact = contacts[static_cast<size_t>(side)];
        if (!f.initialised) {
            f.initialised = true;
            f.locked = false;
            f.offset = f.offsetVel = Vec3{};
        }
        if (!f.locked && contact > s.contactOn) {
            f.locked = true;
            f.lockPos = anim + f.offset; // lock where the foot is shown (continuity)
        } else if (f.locked && (contact < s.contactOff || length(anim - f.lockPos) > s.unlockRadius)) {
            f.locked = false;
            f.offset = f.lockPos - anim; // return to the animation from here
            f.offsetVel = Vec3{};
        }
        Vec3 target;
        if (f.locked) {
            target = f.lockPos;
        } else {
            decaySpringDamper(f.offset, f.offsetVel, s.unlockHalflife, dt);
            target = anim + f.offset;
        }
        if (length(target - anim) > 1e-5f) {
            const Vec3 kneeFwd = rotate(worldRot[c.upLeg], Vec3{0.0f, 0.0f, 1.0f});
            solveTwoBoneLegIk(skel, c, target, kneeFwd, localPos, localRot, worldPos, worldRot);
        }
    }
}

} // namespace cynlmm
