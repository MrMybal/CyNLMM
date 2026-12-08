// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "test_fixture.hpp"

#include "cynlmm/core/bvh.hpp"
#include "cynlmm/core/features.hpp"
#include "cynlmm/core/knn.hpp"

#include "doctest/doctest.h"

#include <cmath>
#include <random>

using namespace cynlmm;

TEST_CASE("KNN: accelerated search equals brute force") {
    const MocapDatabase& db = test::proceduralBank();
    auto fdbR = buildFeatureDatabase(db);
    REQUIRE(fdbR.ok());
    const auto& fdb = fdbR.value();
    const Normalization norm = computeFeatureNormalization(fdb.features, fdb.frameCount, FeatureWeights{});
    std::vector<float> xn(fdb.features.size());
    for (uint32_t f = 0; f < fdb.frameCount; ++f) {
        norm.normalize(fdb.feature(f), {xn.data() + static_cast<size_t>(f) * kFeatureDim, kFeatureDim});
    }
    auto m = KnnMatcher::build(xn, fdb.frameCount, kFeatureDim, fdb.matchable);
    REQUIRE(m.ok());
    const KnnMatcher& knn = m.value();
    CHECK(knn.memoryBytes() >= xn.size() * sizeof(float));
    std::mt19937 rng(5);
    std::normal_distribution<float> n(0.0f, 0.5f);
    for (int i = 0; i < 300; ++i) {
        const uint32_t f = static_cast<uint32_t>(rng() % fdb.frameCount);
        std::vector<float> q(xn.begin() + static_cast<ptrdiff_t>(f) * kFeatureDim,
                             xn.begin() + static_cast<ptrdiff_t>(f + 1) * kFeatureDim);
        for (float& v : q) {
            v += n(rng);
        }
        const KnnMatch a = knn.search(q), b = knn.searchBruteForce(q);
        REQUIRE(a.valid());
        CHECK(a.cost == doctest::Approx(b.cost).epsilon(1e-5));
        CHECK(fdb.matchable[a.index] == 1);
    }
    // Exact query on a matchable frame finds a zero-cost match.
    for (uint32_t f = 0; f < fdb.frameCount; f += 211) {
        if (fdb.matchable[f]) {
            const KnnMatch a = knn.search({xn.data() + static_cast<size_t>(f) * kFeatureDim, kFeatureDim});
            CHECK(a.cost < 1e-6f);
        }
    }
}

TEST_CASE("BVH: Euler ZXY conversions") {
    std::mt19937 rng(9);
    std::uniform_real_distribution<float> u(-80.0f, 80.0f);
    for (int i = 0; i < 300; ++i) {
        const Vec3 e{u(rng), u(rng) * 2.0f, u(rng) * 2.0f};
        const Quat q = eulerZXYDegreesToQuat(e);
        const Quat q2 = eulerZXYDegreesToQuat(quatToEulerZXYDegrees(q));
        CHECK(std::fabs(dot(q, q2)) == doctest::Approx(1.0f).epsilon(1e-4));
    }
}

TEST_CASE("BVH: export -> parse -> import round trip") {
    const MocapDatabase& db = test::proceduralBank();
    const Clip& clip = db.clips[1]; // Walk
    const uint32_t count = std::min(clip.count, 240u);
    auto text = exportBvh(db, clip.start, count);
    REQUIRE(text.ok());
    auto parsed = parseBvh(text.value());
    REQUIRE(parsed.ok());
    CHECK(parsed.value().frameCount == count);
    CHECK(parsed.value().joints.size() >= kBoneCount - 1);
    BvhImportOptions io;
    io.unitScale = 1.0f;
    auto imported = importBvhToDatabase(parsed.value(), io);
    REQUIRE(imported.ok());
    const MocapDatabase& back = imported.value();
    REQUIRE(back.validate().ok());
    REQUIRE(back.frameCount == count);
    // Local rotations of the body (bones 2..20) and the hips height survive the round trip.
    float worst = 0.0f;
    for (uint32_t f = 0; f < count; f += 7) {
        const auto a = db.frameRotations(clip.start + f);
        const auto b = back.frameRotations(f);
        for (uint32_t bone = BoneSpine; bone < kBoneCount; ++bone) {
            const float d = std::min(1.0f, std::fabs(dot(normalize(a[bone]), normalize(b[bone]))));
            worst = std::max(worst, 2.0f * std::acos(d));
        }
        CHECK(std::fabs(db.framePositions(clip.start + f)[BoneHips].y - back.framePositions(f)[BoneHips].y) < 1e-3f);
    }
    MESSAGE("worst bone rotation error after BVH round trip: " << worst * 180.0f / kPi << " deg");
    CHECK(worst < 0.02f);
    // Contacts detected from the kinematics broadly agree with the generator's.
    uint32_t agree = 0;
    for (uint32_t f = 0; f < count; ++f) {
        for (uint32_t s = 0; s < 2; ++s) {
            agree += db.contacts[(clip.start + f) * 2u + s] == back.contacts[f * 2u + s] ? 1u : 0u;
        }
    }
    CHECK(static_cast<float>(agree) / (2.0f * count) > 0.8f);
}

TEST_CASE("BVH: malformed files are rejected") {
    CHECK_FALSE(parseBvh("").ok());
    CHECK_FALSE(parseBvh("HIERARCHY\nROOT Hips\n{\nOFFSET 0 0\n").ok());
    CHECK_FALSE(parseBvh("HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n}\nMOTION\nFrames: 2\nFrame Time: 0.0333\n0 0 0\n").ok());
}
