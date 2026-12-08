// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "test_fixture.hpp"

#include "cynlmm/core/cpu_session.hpp"

#include "doctest/doctest.h"

#include <chrono>
#include <cmath>

using namespace cynlmm;

namespace {

bool finitePose(const CharacterPoseView& p) {
    for (uint32_t b = 0; b < kBoneCount; ++b) {
        const Vec3& v = p.worldPositions[b];
        if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
            return false;
        }
    }
    return std::isfinite(p.rootPosition.x) && std::isfinite(p.rootPosition.z);
}

struct PhaseResult {
    float speed = 0.0f;      // mean planar root speed over the last second
    float yaw = 0.0f;        // final root yaw
    Vec3 direction{};        // mean direction of travel over the last second
    float minHips = 1e9f, maxHips = -1e9f, minFoot = 1e9f;
};

PhaseResult runPhase(CpuLmmSession& s, uint32_t id, const DesiredMotion& d, float seconds) {
    REQUIRE(s.setDesiredMotion(id, d).ok());
    PhaseResult r;
    const int ticks = static_cast<int>(seconds * 60.0f);
    Vec3 mark{};
    for (int t = 0; t < ticks; ++t) {
        REQUIRE(s.tick().ok());
        const CharacterPoseView p = s.pose(id);
        REQUIRE(finitePose(p));
        if (t == ticks - 60) {
            mark = p.rootPosition;
        }
        r.minHips = std::min(r.minHips, p.worldPositions[BoneHips].y);
        r.maxHips = std::max(r.maxHips, p.worldPositions[BoneHips].y);
        r.minFoot = std::min({r.minFoot, p.worldPositions[BoneLeftFoot].y, p.worldPositions[BoneRightFoot].y});
    }
    const CharacterPoseView p = s.pose(id);
    const Vec3 d1 = p.rootPosition - mark;
    r.speed = std::sqrt(d1.x * d1.x + d1.z * d1.z);
    r.direction = normalize(Vec3{d1.x, 0.0f, d1.z}, Vec3{});
    r.yaw = yawOf(p.rootRotation);
    return r;
}

} // namespace

TEST_CASE("Session scenario: walk -> 180 turn -> run -> stop") {
    const auto& fx = test::fixture();
    auto sr = CpuLmmSession::create(fx.asset);
    REQUIRE(sr.ok());
    CpuLmmSession s = std::move(sr.value());
    auto idr = s.addCharacter({}, 0.0f);
    REQUIRE(idr.ok());
    const uint32_t id = idr.value();

    const PhaseResult idle = runPhase(s, id, {{0, 0, 0}, 0.0f}, 1.0f);
    const PhaseResult walk = runPhase(s, id, {{0, 0, 1.4f}, 0.0f}, 3.0f);
    const PhaseResult turn = runPhase(s, id, {{0, 0, -1.4f}, kPi}, 3.0f);
    const PhaseResult run = runPhase(s, id, {{0, 0, -5.0f}, kPi}, 3.0f);
    const PhaseResult stop = runPhase(s, id, {{0, 0, 0}, kPi}, 3.0f);
    MESSAGE("idle " << idle.speed << " m/s | walk " << walk.speed << " m/s dir z " << walk.direction.z << " | turn "
                    << turn.speed << " m/s yaw " << turn.yaw << " dir z " << turn.direction.z << " | run " << run.speed
                    << " m/s | stop " << stop.speed << " m/s");
    CHECK(idle.speed < 0.3f);
    CHECK(walk.speed == doctest::Approx(1.4f).epsilon(0.35));
    CHECK(walk.direction.z > 0.9f);
    CHECK(std::fabs(wrapAngle(turn.yaw - kPi)) < 0.5f);
    CHECK(turn.direction.z < -0.9f);
    CHECK(run.speed > 3.5f);
    CHECK(run.direction.z < -0.9f);
    CHECK(stop.speed < 0.3f);
    for (const PhaseResult* p : {&idle, &walk, &turn, &run, &stop}) {
        MESSAGE("hips [" << p->minHips << ", " << p->maxHips << "], lowest ankle " << p->minFoot);
        CHECK(p->minHips > 0.55f);
        CHECK(p->maxHips < 1.25f);
        CHECK(p->minFoot > -0.05f);
    }
    CHECK(s.stats().searches > 0);
    CHECK(s.stats().forcedSearches > 0);
    std::vector<float> m(static_cast<size_t>(kBoneCount) * 12u);
    s.writeWorldMatrices(id, m);
    for (float v : m) {
        CHECK(std::isfinite(v));
    }
}

TEST_CASE("Session: foot locking keeps planted feet fixed") {
    const auto& fx = test::fixture();
    CpuSessionDesc desc;
    desc.footLock.enabled = true;
    auto sr = CpuLmmSession::create(fx.asset, desc);
    REQUIRE(sr.ok());
    CpuLmmSession s = std::move(sr.value());
    const uint32_t id = s.addCharacter().value();
    REQUIRE(s.setDesiredMotion(id, {{0, 0, 1.4f}, 0.0f}).ok());
    Vec3 prev[2]{};
    bool prevLocked[2] = {false, false};
    double slide = 0.0;
    uint64_t lockedFrames = 0;
    for (int t = 0; t < 300; ++t) {
        REQUIRE(s.tick().ok());
        const auto p = s.pose(id);
        for (int side = 0; side < 2; ++side) {
            const Vec3 foot = p.worldPositions[side == 0 ? BoneLeftFoot : BoneRightFoot];
            if (p.footLocked[static_cast<size_t>(side)] && prevLocked[side]) {
                const Vec3 d = foot - prev[side];
                slide += std::sqrt(d.x * d.x + d.z * d.z);
                ++lockedFrames;
            }
            prev[side] = foot;
            prevLocked[side] = p.footLocked[static_cast<size_t>(side)];
        }
    }
    MESSAGE("locked foot-frames: " << lockedFrames << ", mean slide " << (lockedFrames ? 1000.0 * slide / lockedFrames : 0.0) << " mm");
    CHECK(lockedFrames > 60);
    CHECK(slide / std::max<uint64_t>(1, lockedFrames) < 0.003);
}

TEST_CASE("Session: determinism, many characters, GPU parity mode") {
    const auto& fx = test::fixture();
    auto runOne = [&](uint32_t characters, const CpuSessionDesc& desc, uint32_t ticks) {
        auto sr = CpuLmmSession::create(fx.asset, desc);
        REQUIRE(sr.ok());
        CpuLmmSession s = std::move(sr.value());
        for (uint32_t i = 0; i < characters; ++i) {
            const uint32_t id = s.addCharacter({static_cast<float>(i) * 2.0f, 0.0f, 0.0f}, 0.1f * i).value();
            const float a = 0.37f * static_cast<float>(i);
            REQUIRE(s.setDesiredMotion(id, {{std::sin(a) * 3.0f, 0.0f, std::cos(a) * 3.0f}, a}).ok());
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t t = 0; t < ticks; ++t) {
            REQUIRE(s.tick().ok());
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        for (uint32_t i = 0; i < characters; ++i) {
            REQUIRE(finitePose(s.pose(i)));
        }
        return std::pair{std::move(s), us / (static_cast<double>(ticks) * characters)};
    };
    CpuSessionDesc desc;
    desc.maxCharacters = 64;
    auto [a, usA] = runOne(16, desc, 120);
    auto [b, usB] = runOne(16, desc, 120);
    for (uint32_t i = 0; i < 16; ++i) {
        const auto pa = a.pose(i), pb = b.pose(i);
        for (uint32_t bone = 0; bone < kBoneCount; ++bone) {
            CHECK(pa.worldPositions[bone].x == pb.worldPositions[bone].x);
            CHECK(pa.worldPositions[bone].y == pb.worldPositions[bone].y);
        }
    }
    auto [c, usC] = runOne(64, desc, 120);
    MESSAGE("CPU session: " << usA << " us/character/tick (16), " << usC << " us/character/tick (64)");
    CpuSessionDesc parity;
    parity.gpuParityMode = true;
    parity.precision = cynnl::CpuPrecisionMode::Fp16Emulated;
    parity.inertialization.mode = InertializationMode::PoseSpaceExponential;
    auto [d, usD] = runOne(32, parity, 240);
    CHECK(d.stats().forcedSearches == 0);
    // Capacity is enforced.
    CpuSessionDesc small;
    small.maxCharacters = 2;
    auto sr = CpuLmmSession::create(fx.asset, small);
    REQUIRE(sr.ok());
    CHECK(sr.value().addCharacter().ok());
    CHECK(sr.value().addCharacter().ok());
    CHECK_FALSE(sr.value().addCharacter().ok());
    CHECK_FALSE(sr.value().setDesiredMotion(7, {}).ok());
}
