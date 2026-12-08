// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "test_fixture.hpp"

#include "cynlmm/core/features.hpp"
#include "cynlmm/core/procedural.hpp"
#include "cynlmm/core/skeleton.hpp"

#include "doctest/doctest.h"

#include <cmath>
#include <cstring>
#include <set>
#include <string>

using namespace cynlmm;

namespace {

void worldPose(const MocapDatabase& db, uint32_t f, std::array<Vec3, kBoneCount>& wp, std::array<Quat, kBoneCount>& wr) {
    forwardKinematics(db.skeleton, db.framePositions(f), db.frameRotations(f), wp, wr);
}

const Clip* findClip(const MocapDatabase& db, const std::string& name) {
    for (const auto& c : db.clips) {
        if (c.name == name) {
            return &c;
        }
    }
    return nullptr;
}

} // namespace

TEST_CASE("Neutral skeleton") {
    const Skeleton s = makeNeutralSkeleton();
    CHECK(s.validate().ok());
    CHECK(s.boneCount() == kBoneCount);
    CHECK(s.find("LeftFoot") == static_cast<int32_t>(BoneLeftFoot));
    CHECK(s.parents[BoneLeftToe] == static_cast<int32_t>(BoneLeftFoot));
}

TEST_CASE("Procedural bank: clips, determinism, contacts") {
    const MocapDatabase& db = test::proceduralBank();
    REQUIRE(db.validate().ok());
    CHECK(db.boneCount() == kBoneCount);
    std::set<std::string> names;
    for (const auto& c : db.clips) {
        names.insert(c.name);
    }
    for (const char* n : {"Idle", "Walk", "Jog", "Run", "TurnLeft", "TurnRight", "Strafe", "SuddenStop", "Turn180"}) {
        CHECK_MESSAGE(names.count(n) == 1, n);
    }
    // Deterministic.
    auto cfg = bake::BakeConfig::fromPreset(bake::BakePreset::Tiny);
    auto again = generateLocomotionDatabase(cfg.procedural);
    REQUIRE(again.ok());
    CHECK(again.value().frameCount == db.frameCount);
    CHECK(std::memcmp(again.value().localRotations.data(), db.localRotations.data(),
                      db.localRotations.size() * sizeof(Quat)) == 0);
    // Both feet plant, both feet swing.
    uint64_t c[2] = {0, 0};
    for (uint32_t f = 0; f < db.frameCount; ++f) {
        c[0] += db.contacts[f * 2u];
        c[1] += db.contacts[f * 2u + 1u];
    }
    CHECK(c[0] > db.frameCount / 4);
    CHECK(c[1] > db.frameCount / 4);
    CHECK(c[0] < db.frameCount);
    CHECK(c[1] < db.frameCount);
}

TEST_CASE("Procedural bank: real foot kinematics (no sliding on contact, feet on the ground)") {
    const MocapDatabase& db = test::proceduralBank();
    std::array<Vec3, kBoneCount> wp0{}, wp1{};
    std::array<Quat, kBoneCount> wr0{}, wr1{};
    double slide = 0.0, maxSlide = 0.0;
    uint64_t samples = 0;
    float minAnkle = 1e9f, maxContactAnkle = -1e9f;
    for (const auto& clip : db.clips) {
        for (uint32_t f = clip.start; f + 1 < clip.start + clip.count; ++f) {
            worldPose(db, f, wp0, wr0);
            worldPose(db, f + 1, wp1, wr1);
            for (uint32_t side = 0; side < 2; ++side) {
                const uint32_t foot = side == 0 ? BoneLeftFoot : BoneRightFoot;
                minAnkle = std::min(minAnkle, wp0[foot].y);
                if (db.contacts[f * 2u + side] && db.contacts[(f + 1) * 2u + side]) {
                    const Vec3 d = wp1[foot] - wp0[foot];
                    const double s = std::sqrt(d.x * d.x + d.z * d.z);
                    slide += s;
                    maxSlide = std::max(maxSlide, s);
                    ++samples;
                    maxContactAnkle = std::max(maxContactAnkle, wp0[foot].y);
                }
            }
        }
    }
    REQUIRE(samples > 0);
    MESSAGE("mean contact slide " << 1000.0 * slide / static_cast<double>(samples) << " mm/frame, max " << 1000.0 * maxSlide << " mm");
    CHECK(slide / static_cast<double>(samples) < 0.002);  // < 2 mm per frame on average
    CHECK(maxSlide < 0.02);
    CHECK(minAnkle > 0.0f);                                // never below the ground
    CHECK(maxContactAnkle < 0.15f);                        // planted feet stay low
}

TEST_CASE("Procedural bank: root motion speeds match the gaits") {
    const MocapDatabase& db = test::proceduralBank();
    auto speedOf = [&](const char* name) {
        const Clip* c = findClip(db, name);
        REQUIRE(c != nullptr);
        float best = 0.0f;
        // Peak 1-second average speed in the clip.
        for (uint32_t f = c->start; f + 60 < c->start + c->count; f += 10) {
            const Vec3 d = db.framePositions(f + 60)[0] - db.framePositions(f)[0];
            best = std::max(best, std::sqrt(d.x * d.x + d.z * d.z));
        }
        return best;
    };
    const float walk = speedOf("Walk"), run = speedOf("Run"), idle = speedOf("Idle");
    MESSAGE("walk " << walk << " m/s, run " << run << " m/s, idle " << idle << " m/s");
    CHECK(walk == doctest::Approx(1.4f).epsilon(0.15));
    CHECK(run == doctest::Approx(5.0f).epsilon(0.15));
    CHECK(idle < 0.3f);
}

TEST_CASE("Feature database and pose encoding") {
    const MocapDatabase& db = test::proceduralBank();
    auto r = buildFeatureDatabase(db);
    REQUIRE(r.ok());
    const auto& fdb = r.value();
    CHECK(fdb.frameCount == db.frameCount);
    CHECK(fdb.features.size() == static_cast<size_t>(db.frameCount) * kFeatureDim);
    CHECK(fdb.poses.size() == static_cast<size_t>(db.frameCount) * kPoseDim);
    for (float v : fdb.features) {
        REQUIRE(std::isfinite(v));
    }
    uint32_t matchable = 0;
    for (uint32_t f = 0; f < fdb.frameCount; ++f) {
        matchable += fdb.matchable[f];
        CHECK(fdb.clipStart[f] <= f);
        CHECK(fdb.clipEnd[f] > f);
    }
    CHECK(matchable > fdb.frameCount / 2);
    // y round trip: decode(encode(frame)) == frame.
    float worst = 0.0f;
    for (uint32_t f = 0; f < db.frameCount; f += 97) {
        DecodedPose p;
        decodePose(db.skeleton, fdb.pose(f), p);
        const auto lr = db.frameRotations(f);
        for (uint32_t b = 1; b < kBoneCount; ++b) {
            const float d = std::min(1.0f, std::fabs(dot(normalize(lr[b]), p.localRotations[b])));
            worst = std::max(worst, 2.0f * std::acos(d));
        }
        const Vec3 hips = db.framePositions(f)[BoneHips];
        CHECK(length(hips - p.localPositions[BoneHips]) < 1e-4f);
    }
    CHECK(worst < 2e-3f);
    // Normalisations are finite and positive.
    const Normalization fn = computeFeatureNormalization(fdb.features, fdb.frameCount, FeatureWeights{});
    CHECK(fn.valid(kFeatureDim));
    for (float s : fn.scale) {
        CHECK(s > 0.0f);
    }
}
