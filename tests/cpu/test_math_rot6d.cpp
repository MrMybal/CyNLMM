// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/math.hpp"

#include "doctest/doctest.h"

#include <cmath>
#include <random>

using namespace cynlmm;

namespace {

Quat randomQuat(std::mt19937& rng) {
    std::normal_distribution<float> n(0.0f, 1.0f);
    return normalize(Quat{n(rng), n(rng), n(rng), n(rng)});
}

float quatAngle(const Quat& a, const Quat& b) {
    const float d = std::min(1.0f, std::fabs(dot(normalize(a), normalize(b))));
    return 2.0f * std::acos(d);
}

void checkOrthonormal(const Mat3& m) {
    // Rows/columns orthonormal and det = +1.
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k) {
                s += m.m[k][i] * m.m[k][j];
            }
            CHECK(s == doctest::Approx(i == j ? 1.0f : 0.0f).epsilon(1e-5).scale(1.0));
        }
    }
    const float det = m.m[0][0] * (m.m[1][1] * m.m[2][2] - m.m[1][2] * m.m[2][1]) -
                      m.m[0][1] * (m.m[1][0] * m.m[2][2] - m.m[1][2] * m.m[2][0]) +
                      m.m[0][2] * (m.m[1][0] * m.m[2][1] - m.m[1][1] * m.m[2][0]);
    CHECK(det == doctest::Approx(1.0f).epsilon(1e-5));
}

} // namespace

TEST_CASE("6D rotation: quaternion round trip") {
    std::mt19937 rng(7);
    float worst = 0.0f;
    for (int i = 0; i < 2000; ++i) {
        const Quat q = randomQuat(rng);
        float r6[6];
        rot6dFromQuat(q, r6);
        worst = std::max(worst, quatAngle(q, quatFromRot6d(r6)));
    }
    CHECK(worst < 1e-3f);
}

TEST_CASE("6D rotation: Gram-Schmidt gives orthonormal matrices for arbitrary network outputs") {
    std::mt19937 rng(11);
    std::normal_distribution<float> n(0.0f, 1.0f);
    for (int i = 0; i < 500; ++i) {
        float r6[6];
        for (float& v : r6) {
            v = n(rng) * 3.0f;
        }
        checkOrthonormal(mat3FromRot6d(r6));
    }
    // Noisy version of a valid rotation stays close to it.
    for (int i = 0; i < 200; ++i) {
        const Quat q = randomQuat(rng);
        float r6[6];
        rot6dFromQuat(q, r6);
        for (float& v : r6) {
            v += 0.01f * n(rng);
        }
        CHECK(quatAngle(q, quatFromRot6d(r6)) < 0.05f);
    }
    // Degenerate inputs (zero / colinear columns) still give a rotation.
    const float zeros[6] = {0, 0, 0, 0, 0, 0};
    checkOrthonormal(mat3FromRot6d(zeros));
    const float colinear[6] = {1, 2, 3, 2, 4, 6};
    checkOrthonormal(mat3FromRot6d(colinear));
}

TEST_CASE("Quaternion helpers") {
    std::mt19937 rng(3);
    for (int i = 0; i < 500; ++i) {
        const Quat q = randomQuat(rng);
        CHECK(quatAngle(q, quatFromScaledAngleAxis(quatToScaledAngleAxis(q))) < 1e-3f);
        CHECK(quatAngle(q, mat3ToQuat(quatToMat3(q))) < 1e-3f);
    }
    for (float yaw : {-3.0f, -1.0f, 0.0f, 0.5f, 2.5f}) {
        CHECK(yawOf(quatFromYaw(yaw)) == doctest::Approx(yaw).epsilon(1e-4));
    }
    CHECK(std::fabs(wrapAngle(3.0f * kPi)) == doctest::Approx(kPi).epsilon(1e-4));
    CHECK(wrapAngle(0.5f + 4.0f * kPi) == doctest::Approx(0.5f).epsilon(1e-4));
    const Vec3 a{1, 0, 0}, b{0, 0, 1};
    const Vec3 r = rotate(quatBetween(a, b), a);
    CHECK(r.z == doctest::Approx(1.0f).epsilon(1e-5));
}

TEST_CASE("Springs converge without overshoot blow-up") {
    Vec3 pos{}, vel{}, acc{};
    const Vec3 goal{0.0f, 0.0f, 3.0f};
    for (int i = 0; i < 300; ++i) {
        springCharacterUpdate(pos, vel, acc, goal, 0.27f, 1.0f / 60.0f);
    }
    CHECK(vel.z == doctest::Approx(3.0f).epsilon(1e-3));
    float yaw = 0.0f, w = 0.0f;
    for (int i = 0; i < 300; ++i) {
        springYawUpdate(yaw, w, kPi * 0.9f, 0.27f, 1.0f / 60.0f);
    }
    CHECK(yaw == doctest::Approx(kPi * 0.9f).epsilon(1e-3));
}
