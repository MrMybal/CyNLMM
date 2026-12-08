// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/procedural.hpp"

#include "cynlmm/core/math.hpp"
#include "cynlmm/core/skeleton.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace cynlmm {

namespace {

constexpr float kAnkleHeight = 0.05f;
constexpr float kFootLateral = 0.10f;
constexpr float kMaxStanceReach = 0.55f; // planted foot distance from its rest target that forces a step
constexpr float kMinHipsHeight = 0.62f;
constexpr float kThigh = 0.43f;
constexpr float kShin = 0.42f;
constexpr float kVelocityHalflife = 0.27f;
constexpr float kRotationHalflife = 0.27f;

[[nodiscard]] float clamp01(float v) noexcept { return std::clamp(v, 0.0f, 1.0f); }
[[nodiscard]] float smoothstep(float e0, float e1, float x) noexcept {
    const float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
[[nodiscard]] float lerpf(float a, float b, float t) noexcept { return a + (b - a) * t; }
[[nodiscard]] Quat rotX(float a) noexcept { return quatFromAxisAngle({1.0f, 0.0f, 0.0f}, a); }
[[nodiscard]] Quat rotZ(float a) noexcept { return quatFromAxisAngle({0.0f, 0.0f, 1.0f}, a); }

// One scripted command: desired velocity in the facing frame and an absolute facing yaw.
struct Segment {
    float duration = 1.0f;
    Vec3 localVelocity{};
    float facingYaw = 0.0f;
};

struct ClipScript {
    std::string name;
    std::vector<Segment> segments;
};

// Frame with a world-space orientation built from a bone direction (-Y of the bone) and a hint
// for its local +Z axis.
[[nodiscard]] Quat aimDownY(const Vec3& boneDir, const Vec3& zHint) noexcept {
    const Vec3 y = normalize(-boneDir, {0.0f, 1.0f, 0.0f});
    Vec3 z = zHint - y * dot(zHint, y);
    z = normalize(z, std::fabs(y.z) < 0.9f ? normalize(cross({1.0f, 0.0f, 0.0f}, y)) : Vec3{1.0f, 0.0f, 0.0f});
    const Vec3 x = cross(y, z);
    Mat3 m;
    m.setCol(0, x);
    m.setCol(1, y);
    m.setCol(2, z);
    return mat3ToQuat(m);
}

struct FootState {
    bool stance = true;
    Vec3 pos{};          // ankle, world
    float yaw = 0.0f;    // world yaw of the foot
    Vec3 swingStart{};
    float swingStartYaw = 0.0f;
    float swingTime = 0.0f;
    float swingDuration = 0.4f;
    bool corrective = false;   // idle step towards a fixed rest target
    Vec3 fixedTarget{};
    float fixedTargetYaw = 0.0f;
    float pitch = 0.0f;
};

class GaitSimulator {
public:
    GaitSimulator(const Skeleton& skel, const ProceduralOptions& opt) : skel_(skel), opt_(opt) {}

    void reset(const Vec3& pos, float yaw) {
        simPos_ = pos;
        simVel_ = {};
        simAcc_ = {};
        yaw_ = yaw;
        angVel_ = 0.0f;
        phase_ = 0.0f;
        moveBlend_ = 0.0f;
        moving_ = false;
        armL_ = armR_ = 0.0f;
        for (int s = 0; s < 2; ++s) {
            feet_[s] = FootState{};
            feet_[s].pos = restFootTarget(s, simPos_, yaw_);
            feet_[s].yaw = yaw_;
        }
    }

    // Writes the pose of the current state (local transforms + contacts), then advances one frame.
    void step(const Segment& cmd, float dt, std::span<Vec3> lp, std::span<Quat> lr, uint8_t contacts[2]) {
        buildPose(lp, lr);
        contacts[0] = feet_[0].stance ? 1u : 0u;
        contacts[1] = feet_[1].stance ? 1u : 0u;
        advance(cmd, dt);
    }

private:
    [[nodiscard]] Vec3 restFootTarget(int side, const Vec3& rootPos, float rootYaw) const {
        const float lateral = side == 0 ? kFootLateral : -kFootLateral;
        Vec3 p = rootPos + rotate(quatFromYaw(rootYaw), Vec3{lateral, 0.0f, 0.0f});
        p.y = kAnkleHeight;
        return p;
    }

    [[nodiscard]] float speed() const noexcept { return std::sqrt(simVel_.x * simVel_.x + simVel_.z * simVel_.z); }
    [[nodiscard]] float runFactor() const noexcept {
        return smoothstep(opt_.walkSpeed, opt_.runSpeed, speed());
    }
    [[nodiscard]] float cycleHz() const noexcept {
        const float s = speed();
        if (s < opt_.walkSpeed) {
            return lerpf(0.75f, 0.92f, clamp01(s / opt_.walkSpeed));
        }
        return lerpf(0.92f, 1.5f, clamp01((s - opt_.walkSpeed) / (opt_.runSpeed - opt_.walkSpeed)));
    }
    [[nodiscard]] float duty() const noexcept {
        return lerpf(0.62f, 0.28f, smoothstep(1.6f, 4.0f, speed()));
    }

    void startSwing(int side, float duration, bool corrective, const Vec3& fixedTarget, float fixedYaw) {
        FootState& f = feet_[side];
        f.stance = false;
        f.swingStart = f.pos;
        f.swingStartYaw = f.yaw;
        f.swingTime = 0.0f;
        f.swingDuration = std::max(duration, 0.15f);
        f.corrective = corrective;
        f.fixedTarget = fixedTarget;
        f.fixedTargetYaw = fixedYaw;
    }

    void advance(const Segment& cmd, float dt) {
        // 1. Root motion: exact critically damped springs.
        const Vec3 velGoal = rotate(quatFromYaw(cmd.facingYaw), cmd.localVelocity);
        springCharacterUpdate(simPos_, simVel_, simAcc_, velGoal, kVelocityHalflife, dt);
        simPos_.y = 0.0f;
        simVel_.y = 0.0f;
        simAcc_.y = 0.0f;
        springYawUpdate(yaw_, angVel_, cmd.facingYaw, kRotationHalflife, dt);

        // 2. Gait clock.
        const float s = speed();
        const bool movingNow = s > 0.12f || std::fabs(angVel_) > 0.6f;
        if (movingNow && !moving_) {
            // Start with the foot that is farthest from where it should be.
            const float e0 = length(feet_[0].pos - restFootTarget(0, simPos_, yaw_));
            const float e1 = length(feet_[1].pos - restFootTarget(1, simPos_, yaw_));
            phase_ = (e0 >= e1) ? 0.98f : 0.48f;
        }
        moving_ = movingNow;
        moveBlend_ += ((moving_ ? 1.0f : 0.0f) - moveBlend_) * (1.0f - std::exp(-dt * kLn2 / 0.15f));

        const float hz = cycleHz();
        const float d = duty();
        const float swingDur = (1.0f - d) / hz;
        const float stanceDur = d / hz;
        if (moving_) {
            const float prev = phase_;
            phase_ += hz * dt;
            for (int side = 0; side < 2; ++side) {
                const float liftoff = side == 0 ? 0.0f : 0.5f;
                float a = prev, b = phase_;
                if (b >= 1.0f && liftoff < 0.5f) {
                    a -= 1.0f;
                    b -= 1.0f;
                }
                const bool crossed = (a < liftoff && b >= liftoff);
                // Walking keeps one foot on the ground; running (duty < 0.5) has flight phases.
                if (crossed && feet_[side].stance && (feet_[1 - side].stance || d < 0.5f)) {
                    startSwing(side, swingDur, false, {}, 0.0f);
                }
            }
            phase_ -= std::floor(phase_);
            // A planted foot left too far BEHIND the body (acceleration, sharp turn, sudden stop)
            // steps early; while walking, the swinging foot first lands so the gait never has
            // both feet in the air.
            int farSide = -1;
            float farDist2 = kMaxStanceReach * kMaxStanceReach;
            for (int side = 0; side < 2; ++side) {
                if (!feet_[side].stance) {
                    continue;
                }
                const Vec3 dp = feet_[side].pos - restFootTarget(side, simPos_, yaw_);
                const float d2 = dp.x * dp.x + dp.z * dp.z;
                const bool trailing = dp.x * simVel_.x + dp.z * simVel_.z <= 0.0f;
                if (trailing && d2 > farDist2) {
                    farDist2 = d2;
                    farSide = side;
                }
            }
            if (farSide >= 0) {
                FootState& o = feet_[1 - farSide];
                if (o.stance || d < 0.5f) {
                    startSwing(farSide, swingDur, false, {}, 0.0f);
                } else {
                    o.swingDuration = std::min(o.swingDuration, o.swingTime + 2.0f * dt);
                }
            }
        } else if (feet_[0].stance && feet_[1].stance) {
            // Idle: corrective steps after turns and stops.
            float worst = 0.0f;
            int worstSide = -1;
            for (int side = 0; side < 2; ++side) {
                const Vec3 rest = restFootTarget(side, simPos_, yaw_);
                const Vec3 dp = feet_[side].pos - rest;
                const float err = std::sqrt(dp.x * dp.x + dp.z * dp.z) + 0.15f * std::fabs(wrapAngle(feet_[side].yaw - yaw_));
                if (err > worst) {
                    worst = err;
                    worstSide = side;
                }
            }
            if (worstSide >= 0 && worst > 0.07f) {
                startSwing(worstSide, 0.36f, true, restFootTarget(worstSide, simPos_, yaw_), yaw_);
            }
        }

        // 3. Swing feet.
        for (int side = 0; side < 2; ++side) {
            FootState& f = feet_[side];
            if (f.stance) {
                f.pitch = 0.0f;
                continue;
            }
            f.swingTime += dt;
            const float u = clamp01(f.swingTime / f.swingDuration);
            Vec3 target;
            float targetYaw;
            if (f.corrective) {
                target = f.fixedTarget;
                targetYaw = f.fixedTargetYaw;
            } else {
                const float remaining = (1.0f - u) * f.swingDuration;
                const Vec3 landRoot = simPos_ + simVel_ * remaining;
                targetYaw = yaw_ + angVel_ * remaining;
                target = restFootTarget(side, landRoot, targetYaw) + simVel_ * (0.5f * stanceDur);
            }
            const float w = smoothstep(0.0f, 1.0f, u);
            const float lift = f.corrective ? 0.05f : lerpf(0.07f, 0.16f, runFactor());
            Vec3 p = lerp(f.swingStart, target, w);
            p.y = kAnkleHeight + lift * std::sin(kPi * u);
            f.pos = p;
            f.yaw = f.swingStartYaw + wrapAngle(targetYaw - f.swingStartYaw) * w;
            const float su = std::sin(kPi * u);
            f.pitch = 0.5f * (1.0f - u) * (1.0f - u) * (1.0f - u) - 0.3f * su * su * u;
            if (u >= 1.0f) {
                f.stance = true;
                f.pos = target;
                f.pos.y = kAnkleHeight;
                f.yaw = targetYaw;
                f.pitch = 0.0f;
            }
        }

        // 4. Arm swing follows the relative foot positions (smoothed).
        const float zl = inverseRotate(quatFromYaw(yaw_), feet_[0].pos - simPos_).z;
        const float zr = inverseRotate(quatFromYaw(yaw_), feet_[1].pos - simPos_).z;
        const float target = std::clamp(0.85f * (zl - zr), -0.65f, 0.65f) * moveBlend_;
        const float a = 1.0f - std::exp(-dt * kLn2 / 0.06f);
        armL_ += (target - armL_) * a;
        armR_ += (-target - armR_) * a;
        localAcc_ = inverseRotate(quatFromYaw(yaw_), simAcc_);
    }

    void buildPose(std::span<Vec3> lp, std::span<Quat> lr) {
        const uint32_t n = skel_.boneCount();
        for (uint32_t b = 0; b < n; ++b) {
            lp[b] = skel_.restOffsets[b];
            lr[b] = Quat{};
        }
        const Quat rootRot = quatFromYaw(yaw_);
        lp[BoneRoot] = simPos_;
        lr[BoneRoot] = rootRot;

        const float s = speed();
        const float rf = runFactor();
        const float twoPiPhase = 2.0f * kPi * phase_;
        const float walkF = 1.0f - rf;

        // Hips (world).
        const float pelvisYaw = 0.12f * std::sin(twoPiPhase) * moveBlend_ * (0.6f + 0.4f * walkF);
        const float lean = 0.03f + 0.035f * std::min(s, 6.0f) / 6.0f * 2.0f - 0.025f * std::clamp(localAcc_.z, -4.0f, 4.0f) / 4.0f;
        const float roll = 0.04f * std::sin(twoPiPhase) * moveBlend_ * walkF;
        const Quat hipsRot = rootRot * quatFromYaw(pelvisYaw) * rotX(lean) * rotZ(roll);
        const float bobAmp = lerpf(0.015f, 0.03f, rf) * moveBlend_;
        float hipsY = 0.935f - 0.05f * rf + bobAmp * std::cos(4.0f * kPi * phase_);
        const Vec3 sway = rotate(rootRot, Vec3{0.025f * std::sin(twoPiPhase) * moveBlend_ * walkF, 0.0f,
                                               0.015f * std::min(s, 5.0f) / 5.0f - 0.02f * std::clamp(localAcc_.z, -4.0f, 4.0f) / 4.0f});
        Vec3 hipsPos = simPos_ + sway;
        // Keep the planted feet reachable (knees nearly straight at most); swing feet are not
        // constrained (the leg IK straightens when a swing target is out of reach).
        const float reach = kThigh + kShin - 0.012f;
        for (int side = 0; side < 2; ++side) {
            if (!feet_[side].stance) {
                continue;
            }
            const Vec3 hipJointOff = rotate(hipsRot, skel_.restOffsets[side == 0 ? BoneLeftUpLeg : BoneRightUpLeg]);
            const Vec3 hj = Vec3{hipsPos.x, 0.0f, hipsPos.z} + hipJointOff;
            const float dx = feet_[side].pos.x - hj.x, dz = feet_[side].pos.z - hj.z;
            const float h2 = dx * dx + dz * dz;
            if (h2 < reach * reach) {
                const float maxJointY = feet_[side].pos.y + std::sqrt(reach * reach - h2);
                hipsY = std::min(hipsY, maxJointY - hipJointOff.y);
            }
        }
        hipsPos.y = std::max(hipsY, kMinHipsHeight);
        lp[BoneHips] = inverseRotate(rootRot, hipsPos - simPos_);
        lr[BoneHips] = normalize(conjugate(rootRot) * hipsRot);

        // Spine / head: counter-rotate the pelvis, keep the head looking along the root.
        lr[BoneSpine] = quatFromYaw(-0.6f * pelvisYaw) * rotX(-0.3f * lean);
        lr[BoneSpine1] = quatFromYaw(-0.5f * pelvisYaw) * rotX(-0.2f * lean);
        const Quat spine1World = hipsRot * lr[BoneSpine] * lr[BoneSpine1];
        lr[BoneHead] = normalize(conjugate(spine1World) * rootRot * rotX(0.05f));

        // Arms.
        const float elbowBase = 0.22f + 1.1f * rf;
        lr[BoneLeftArm] = rotZ(0.12f) * rotX(armL_);
        lr[BoneRightArm] = rotZ(-0.12f) * rotX(armR_);
        lr[BoneLeftForeArm] = rotX(-(elbowBase + 0.15f * std::max(0.0f, -armL_)));
        lr[BoneRightForeArm] = rotX(-(elbowBase + 0.15f * std::max(0.0f, -armR_)));

        // Legs: analytic two-bone IK towards the ankle targets.
        for (int side = 0; side < 2; ++side) {
            const LegChain& c = side == 0 ? kLeftLeg : kRightLeg;
            const FootState& f = feet_[side];
            const Vec3 hipJoint = hipsPos + rotate(hipsRot, skel_.restOffsets[c.upLeg]);
            Vec3 toAnkle = f.pos - hipJoint;
            float dist = length(toAnkle);
            const float maxD = kThigh + kShin - 1e-3f;
            const float minD = std::fabs(kThigh - kShin) + 1e-3f;
            const Vec3 u = normalize(toAnkle, {0.0f, -1.0f, 0.0f});
            dist = std::clamp(dist, minD, maxD);
            const Vec3 fwd = rotate(quatFromYaw(yaw_ + 0.5f * wrapAngle(f.yaw - yaw_)), Vec3{0.0f, 0.0f, 1.0f});
            Vec3 v = fwd - u * dot(fwd, u);
            v = normalize(v, {0.0f, 0.0f, 1.0f});
            const float cosA = std::clamp((kThigh * kThigh + dist * dist - kShin * kShin) / (2.0f * kThigh * dist), -1.0f, 1.0f);
            const float alpha = std::acos(cosA);
            const Vec3 knee = hipJoint + (u * std::cos(alpha) + v * std::sin(alpha)) * kThigh;
            const Vec3 ankle = hipJoint + u * dist;
            const Quat upWorld = aimDownY(knee - hipJoint, fwd);
            const Quat legWorld = aimDownY(ankle - knee, fwd);
            const Quat footWorld = quatFromYaw(f.yaw) * rotX(f.pitch);
            lr[c.upLeg] = normalize(conjugate(hipsRot) * upWorld);
            lr[c.leg] = normalize(conjugate(upWorld) * legWorld);
            lr[c.foot] = normalize(conjugate(legWorld) * footWorld);
            lr[c.toe] = rotX(f.pitch > 0.0f ? -0.8f * f.pitch : 0.0f);
        }
    }

    const Skeleton& skel_;
    ProceduralOptions opt_;
    Vec3 simPos_{}, simVel_{}, simAcc_{}, localAcc_{};
    float yaw_ = 0.0f, angVel_ = 0.0f;
    float phase_ = 0.0f;
    float moveBlend_ = 0.0f;
    bool moving_ = false;
    float armL_ = 0.0f, armR_ = 0.0f;
    std::array<FootState, 2> feet_{};
};

[[nodiscard]] Vec3 dirVel(float lateral, float forward, float speed) {
    return normalize(Vec3{lateral, 0.0f, forward}) * speed;
}

std::vector<ClipScript> scriptedClips(const ProceduralOptions& o) {
    const float k = std::max(o.scriptedDurationScale, 0.1f);
    const float w = o.walkSpeed, j = o.jogSpeed, r = o.runSpeed;
    const float q = 0.5f * kPi;
    std::vector<ClipScript> clips;
    clips.push_back({"Idle", {{4.0f * k, {}, 0.0f}, {2.0f * k, {}, 0.3f}, {2.0f * k, {}, 0.0f}}});
    clips.push_back({"Walk", {{0.5f * k, {}, 0.0f}, {3.0f * k, dirVel(0, 1, w), 0.0f}, {2.5f * k, dirVel(0, 1, w), 0.5f},
                              {2.5f * k, dirVel(0, 1, w), -0.4f}, {1.5f * k, {}, -0.4f}}});
    clips.push_back({"Jog", {{0.5f * k, {}, 0.0f}, {3.0f * k, dirVel(0, 1, j), 0.0f}, {2.5f * k, dirVel(0, 1, j), 0.6f},
                             {2.5f * k, dirVel(0, 1, j), -0.3f}, {1.5f * k, {}, -0.3f}}});
    clips.push_back({"Run", {{0.5f * k, {}, 0.0f}, {3.0f * k, dirVel(0, 1, r), 0.0f}, {2.5f * k, dirVel(0, 1, r), 0.5f},
                             {2.5f * k, dirVel(0, 1, r), -0.5f}, {1.5f * k, {}, -0.5f}}});
    clips.push_back({"TurnLeft", {{0.5f * k, {}, 0.0f}, {1.6f * k, {}, q}, {1.6f * k, {}, 2.0f * q}, {1.6f * k, {}, 3.0f * q},
                                  {1.6f * k, {}, 4.0f * q}, {1.0f * k, {}, 4.0f * q}}});
    clips.push_back({"TurnRight", {{0.5f * k, {}, 0.0f}, {1.6f * k, {}, -q}, {1.6f * k, {}, -2.0f * q}, {1.6f * k, {}, -3.0f * q},
                                   {1.6f * k, {}, -4.0f * q}, {1.0f * k, {}, -4.0f * q}}});
    clips.push_back({"Strafe", {{0.5f * k, {}, 0.0f}, {2.5f * k, dirVel(1, 0, w), 0.0f}, {2.5f * k, dirVel(-1, 0, w), 0.0f},
                                {2.5f * k, dirVel(0, -1, 0.8f * w), 0.0f}, {2.0f * k, dirVel(1, 0.3f, j), 0.0f},
                                {2.0f * k, dirVel(-1, 0.3f, j), 0.0f}, {1.5f * k, {}, 0.0f}}});
    clips.push_back({"SuddenStop", {{0.5f * k, {}, 0.0f}, {2.5f * k, dirVel(0, 1, r), 0.0f}, {1.5f * k, {}, 0.0f},
                                    {2.0f * k, dirVel(0, 1, j), 0.0f}, {1.5f * k, {}, 0.0f}, {2.0f * k, dirVel(0, 1, w), 0.0f},
                                    {1.5f * k, {}, 0.0f}, {2.5f * k, dirVel(0, 1, r), 0.8f}, {1.5f * k, {}, 0.8f}}});
    clips.push_back({"Turn180", {{0.5f * k, {}, 0.0f}, {2.0f * k, dirVel(0, 1, w), 0.0f}, {2.0f * k, dirVel(0, 1, w), kPi},
                                 {2.5f * k, dirVel(0, 1, r), kPi}, {2.0f * k, dirVel(0, 1, r), 0.0f}, {1.5f * k, {}, 0.0f},
                                 {2.0f * k, dirVel(0, 1, j), kPi}, {1.5f * k, {}, kPi}}});
    return clips;
}

ClipScript randomClip(cynnl::Rng& rng, const ProceduralOptions& o, float seconds, int index) {
    ClipScript c;
    c.name = "Random" + std::to_string(index);
    float t = 0.0f;
    float facing = rng.nextUniform(-kPi, kPi);
    c.segments.push_back({0.5f, {}, facing});
    t += 0.5f;
    while (t < seconds) {
        Segment s;
        s.duration = rng.nextUniform(0.8f, 3.0f);
        const float u = rng.nextUniform01();
        float speed;
        if (u < 0.15f) {
            speed = 0.0f;
        } else if (u < 0.50f) {
            speed = o.walkSpeed;
        } else if (u < 0.75f) {
            speed = o.jogSpeed;
        } else {
            speed = o.runSpeed;
        }
        speed *= rng.nextUniform(0.85f, 1.15f);
        const float d = rng.nextUniform01();
        Vec3 dir{0.0f, 0.0f, 1.0f};
        if (speed > 0.0f && speed < 1.2f * o.jogSpeed) {
            if (d < 0.10f) {
                dir = {1.0f, 0.0f, 0.0f};
            } else if (d < 0.20f) {
                dir = {-1.0f, 0.0f, 0.0f};
            } else if (d < 0.28f) {
                dir = {0.0f, 0.0f, -1.0f};
                speed = std::min(speed, 1.1f * o.walkSpeed);
            }
        }
        s.localVelocity = dir * speed;
        if (rng.nextUniform01() < 0.5f) {
            facing = wrapAngle(facing + rng.nextUniform(-kPi, kPi));
        } else {
            facing = wrapAngle(facing + rng.nextUniform(-0.3f, 0.3f));
        }
        s.facingYaw = facing;
        c.segments.push_back(s);
        t += s.duration;
    }
    // Unwrap the facing goals so the yaw spring always takes the short way consistently.
    return c;
}

} // namespace

Result<MocapDatabase> generateLocomotionDatabase(const ProceduralOptions& options) {
    if (!(options.walkSpeed > 0.0f) || !(options.jogSpeed > options.walkSpeed) || !(options.runSpeed > options.jogSpeed)) {
        return Status::error(StatusCode::InvalidArgument, "ProceduralOptions: speeds must satisfy 0 < walk < jog < run");
    }
    if (!(options.randomSeconds >= 0.0f) || !(options.randomClipSeconds >= 2.0f)) {
        return Status::error(StatusCode::InvalidArgument, "ProceduralOptions: invalid random clip durations");
    }
    MocapDatabase db;
    db.skeleton = makeNeutralSkeleton();
    db.frameRate = kFrameRate;

    std::vector<ClipScript> scripts;
    if (options.includeScriptedClips) {
        scripts = scriptedClips(options);
    }
    cynnl::Rng rng(options.seed * 0x9E3779B97F4A7C15ull + 17ull);
    float remaining = options.randomSeconds;
    int idx = 0;
    while (remaining > 1.0f) {
        const float len = std::min(remaining, options.randomClipSeconds);
        scripts.push_back(randomClip(rng, options, len, idx++));
        remaining -= len;
    }
    if (scripts.empty()) {
        return Status::error(StatusCode::InvalidArgument, "ProceduralOptions: no clip to generate");
    }

    GaitSimulator sim(db.skeleton, options);
    const uint32_t nb = kBoneCount;
    for (const auto& script : scripts) {
        uint32_t frames = 0;
        for (const auto& s : script.segments) {
            frames += static_cast<uint32_t>(std::lround(s.duration * kFrameRate));
        }
        if (frames < 64u) {
            continue;
        }
        const uint32_t start = db.frameCount;
        db.localPositions.resize(static_cast<size_t>(start + frames) * nb);
        db.localRotations.resize(static_cast<size_t>(start + frames) * nb);
        db.contacts.resize(static_cast<size_t>(start + frames) * 2u);
        const float startYaw = script.segments.front().facingYaw;
        sim.reset({0.0f, 0.0f, 0.0f}, startYaw);
        uint32_t f = 0;
        for (const auto& seg : script.segments) {
            const uint32_t n = static_cast<uint32_t>(std::lround(seg.duration * kFrameRate));
            for (uint32_t i = 0; i < n; ++i, ++f) {
                const size_t g = static_cast<size_t>(start + f);
                uint8_t c[2];
                sim.step(seg, kFrameDt, {db.localPositions.data() + g * nb, nb}, {db.localRotations.data() + g * nb, nb}, c);
                db.contacts[2 * g + 0] = c[0];
                db.contacts[2 * g + 1] = c[1];
            }
        }
        db.clips.push_back({script.name, start, frames});
        db.frameCount = start + frames;
    }
    if (auto st = db.validate(); !st.ok()) {
        return st;
    }
    return db;
}

} // namespace cynlmm
