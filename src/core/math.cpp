// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/math.hpp"

#include <algorithm>

namespace cynlmm {

Quat quatFromScaledAngleAxis(const Vec3& v) noexcept {
    const float angle = length(v);
    if (angle < 1e-8f) {
        return normalize(Quat{1.0f, 0.5f * v.x, 0.5f * v.y, 0.5f * v.z});
    }
    const float s = std::sin(0.5f * angle) / angle;
    return {std::cos(0.5f * angle), v.x * s, v.y * s, v.z * s};
}

Vec3 quatToScaledAngleAxis(const Quat& qIn) noexcept {
    const Quat q = quatAbs(normalize(qIn));
    const float sinHalf = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
    if (sinHalf < 1e-8f) {
        return {2.0f * q.x, 2.0f * q.y, 2.0f * q.z};
    }
    const float angle = 2.0f * std::atan2(sinHalf, q.w);
    const float k = angle / sinHalf;
    return {q.x * k, q.y * k, q.z * k};
}

Quat slerp(const Quat& a, const Quat& bIn, float t) noexcept {
    Quat b = bIn;
    float c = dot(a, b);
    if (c < 0.0f) {
        b = Quat{-b.w, -b.x, -b.y, -b.z};
        c = -c;
    }
    if (c > 0.9995f) {
        return normalize(Quat{a.w + (b.w - a.w) * t, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t,
                              a.z + (b.z - a.z) * t});
    }
    const float th = std::acos(std::clamp(c, -1.0f, 1.0f));
    const float s = std::sin(th);
    const float wa = std::sin((1.0f - t) * th) / s;
    const float wb = std::sin(t * th) / s;
    return {a.w * wa + b.w * wb, a.x * wa + b.x * wb, a.y * wa + b.y * wb, a.z * wa + b.z * wb};
}

Quat quatBetween(const Vec3& aIn, const Vec3& bIn) noexcept {
    const Vec3 a = normalize(aIn);
    const Vec3 b = normalize(bIn);
    const float c = dot(a, b);
    if (c < -0.999999f) {
        Vec3 axis = cross({1.0f, 0.0f, 0.0f}, a);
        if (length(axis) < 1e-6f) {
            axis = cross({0.0f, 1.0f, 0.0f}, a);
        }
        return quatFromAxisAngle(axis, kPi);
    }
    const Vec3 x = cross(a, b);
    return normalize(Quat{1.0f + c, x.x, x.y, x.z});
}

Mat3 quatToMat3(const Quat& q) noexcept {
    Mat3 r;
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    r.m[0][0] = 1.0f - 2.0f * (yy + zz);
    r.m[0][1] = 2.0f * (xy - wz);
    r.m[0][2] = 2.0f * (xz + wy);
    r.m[1][0] = 2.0f * (xy + wz);
    r.m[1][1] = 1.0f - 2.0f * (xx + zz);
    r.m[1][2] = 2.0f * (yz - wx);
    r.m[2][0] = 2.0f * (xz - wy);
    r.m[2][1] = 2.0f * (yz + wx);
    r.m[2][2] = 1.0f - 2.0f * (xx + yy);
    return r;
}

Quat mat3ToQuat(const Mat3& mt) noexcept {
    const auto& m = mt.m;
    const float trace = m[0][0] + m[1][1] + m[2][2];
    Quat q;
    if (trace > 0.0f) {
        const float s = 0.5f / std::sqrt(trace + 1.0f);
        q = {0.25f / s, (m[2][1] - m[1][2]) * s, (m[0][2] - m[2][0]) * s, (m[1][0] - m[0][1]) * s};
    } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
        const float s = 2.0f * std::sqrt(std::max(1e-12f, 1.0f + m[0][0] - m[1][1] - m[2][2]));
        q = {(m[2][1] - m[1][2]) / s, 0.25f * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s};
    } else if (m[1][1] > m[2][2]) {
        const float s = 2.0f * std::sqrt(std::max(1e-12f, 1.0f + m[1][1] - m[0][0] - m[2][2]));
        q = {(m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25f * s, (m[1][2] + m[2][1]) / s};
    } else {
        const float s = 2.0f * std::sqrt(std::max(1e-12f, 1.0f + m[2][2] - m[0][0] - m[1][1]));
        q = {(m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25f * s};
    }
    return quatAbs(normalize(q));
}

void rot6dFromQuat(const Quat& q, float out6[6]) noexcept {
    const Mat3 m = quatToMat3(q);
    out6[0] = m.m[0][0];
    out6[1] = m.m[1][0];
    out6[2] = m.m[2][0];
    out6[3] = m.m[0][1];
    out6[4] = m.m[1][1];
    out6[5] = m.m[2][1];
}

Mat3 mat3FromRot6d(const float in6[6]) noexcept {
    const Vec3 c0{in6[0], in6[1], in6[2]};
    const Vec3 c1{in6[3], in6[4], in6[5]};
    const Vec3 a = normalize(c0, {1.0f, 0.0f, 0.0f});
    Vec3 bRaw = c1 - a * dot(a, c1);
    // Degenerate second column (parallel to the first): pick any vector orthogonal to a.
    if (dot(bRaw, bRaw) < 1e-12f) {
        bRaw = std::fabs(a.y) < 0.9f ? cross(a, {0.0f, 1.0f, 0.0f}) : cross(a, {1.0f, 0.0f, 0.0f});
    }
    const Vec3 b = normalize(bRaw, {0.0f, 1.0f, 0.0f});
    const Vec3 c = cross(a, b);
    Mat3 m;
    m.setCol(0, a);
    m.setCol(1, b);
    m.setCol(2, c);
    return m;
}

Quat quatFromRot6d(const float in6[6]) noexcept { return mat3ToQuat(mat3FromRot6d(in6)); }

} // namespace cynlmm
