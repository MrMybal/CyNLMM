// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "test_fixture.hpp"

#include "cynlmm/core/features.hpp"
#include "cynlmm/core/inertialization.hpp"

#include "doctest/doctest.h"

#include <cmath>

using namespace cynlmm;

namespace {

bool finitePose(const DecodedPose& p) {
    for (uint32_t b = 0; b < kBoneCount; ++b) {
        const Quat& q = p.localRotations[b];
        const Vec3& v = p.localPositions[b];
        if (!std::isfinite(q.w) || !std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) ||
            !std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
            return false;
        }
        if (std::fabs(dot(q, q) - 1.0f) > 1e-3f) {
            return false;
        }
    }
    return std::isfinite(p.rootVelocity.x) && std::isfinite(p.rootVelocity.z) && std::isfinite(p.rootAngularVelocity);
}

DecodedPose decodeFrame(const FeatureDatabase& fdb, const Skeleton& skel, uint32_t f) {
    DecodedPose p;
    decodePose(skel, fdb.pose(f), p);
    return p;
}

} // namespace

TEST_CASE("Cubic inertialization weight") {
    CHECK(cubicInertializationWeight(0.0f, 0.25f) == doctest::Approx(1.0f));
    CHECK(cubicInertializationWeight(0.25f, 0.25f) == doctest::Approx(0.0f));
    CHECK(cubicInertializationWeight(0.125f, 0.25f) == doctest::Approx(0.5f));
    CHECK(cubicInertializationWeight(1.0f, 0.0f) == doctest::Approx(0.0f));
    float prev = 1.0f;
    for (int i = 1; i <= 20; ++i) {
        const float w = cubicInertializationWeight(0.25f * static_cast<float>(i) / 20.0f, 0.25f);
        CHECK(w <= prev + 1e-6f);
        prev = w;
    }
    CHECK(exponentialDecayFactor(0.1f, 0.1f) == doctest::Approx(0.5f));
}

TEST_CASE("Inertialization: no NaN and full decay on worst-case transitions (all modes)") {
    const MocapDatabase& db = test::proceduralBank();
    auto fdbR = buildFeatureDatabase(db);
    REQUIRE(fdbR.ok());
    const auto& fdb = fdbR.value();
    const uint32_t n = fdb.frameCount;
    for (auto mode : {InertializationMode::Damper, InertializationMode::Cubic}) {
        InertializationSettings s;
        s.mode = mode;
        PoseInertializer inert(s);
        uint32_t a = 17, b = n / 2;
        for (int jump = 0; jump < 40; ++jump) {
            a = (a * 7919u + 13u) % n;
            b = (b * 104729u + 7u) % n;
            const DecodedPose src = decodeFrame(fdb, db.skeleton, a);
            DecodedPose dst = decodeFrame(fdb, db.skeleton, b);
            inert.transition(src, dst);
            // A jump immediately followed by another one (worst case), then a few frames.
            for (int t = 0; t < 3; ++t) {
                DecodedPose p = decodeFrame(fdb, db.skeleton, std::min(n - 1, b + static_cast<uint32_t>(t)));
                inert.update(p, 1.0f / 60.0f);
                REQUIRE(finitePose(p));
            }
        }
        // Degenerate transition: identical poses, then a 180-degree flip of every bone.
        DecodedPose p0 = decodeFrame(fdb, db.skeleton, 0);
        DecodedPose flipped = p0;
        for (auto& q : flipped.localRotations) {
            q = q * Quat{0.0f, 0.0f, 1.0f, 0.0f};
        }
        inert.transition(p0, p0);
        inert.transition(p0, flipped);
        for (int t = 0; t < 180; ++t) {
            DecodedPose p = flipped;
            inert.update(p, 1.0f / 60.0f);
            REQUIRE(finitePose(p));
        }
        CHECK(inert.maxRotationOffset() < 1e-2f);
    }
    // Pose-vector (GPU crowd) inertializer.
    PoseVectorInertializer pv;
    pv.transition(fdb.pose(0), fdb.pose(n - 1));
    std::array<float, kPoseDim> y{};
    const float decay = exponentialDecayFactor(0.1f, 1.0f / 60.0f);
    for (int t = 0; t < 120; ++t) {
        std::copy(fdb.pose(n - 1).begin(), fdb.pose(n - 1).end(), y.begin());
        pv.update(y, decay);
        for (float v : y) {
            REQUIRE(std::isfinite(v));
        }
    }
    float maxOff = 0.0f;
    for (float v : pv.offset) {
        maxOff = std::max(maxOff, std::fabs(v));
    }
    CHECK(maxOff < 1e-3f);
}
