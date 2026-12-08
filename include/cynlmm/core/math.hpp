// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Small self-contained math kit (no engine types): Vec3, Quat (w, x, y, z), Mat3, continuous 6D
// rotations with Gram-Schmidt re-orthonormalisation, scaled-angle-axis maps and the critically
// damped springs used by inertialisation and the trajectory controller. The same formulas are
// mirrored in shaders/public/cynlmm.slang for the GPU crowd path.

#pragma once

#include <cmath>
#include <cstdint>

namespace cynlmm {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kLn2 = 0.69314718055994530942f;

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;

    constexpr Vec3() noexcept = default;
    constexpr Vec3(float x_, float y_, float z_) noexcept : x(x_), y(y_), z(z_) {}

    constexpr Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    constexpr Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    constexpr Vec3 operator-() const noexcept { return {-x, -y, -z}; }
    constexpr Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    constexpr Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
    constexpr Vec3& operator+=(const Vec3& o) noexcept { x += o.x; y += o.y; z += o.z; return *this; }
    constexpr Vec3& operator-=(const Vec3& o) noexcept { x -= o.x; y -= o.y; z -= o.z; return *this; }
    constexpr Vec3& operator*=(float s) noexcept { x *= s; y *= s; z *= s; return *this; }
};

[[nodiscard]] constexpr Vec3 operator*(float s, const Vec3& v) noexcept { return v * s; }
[[nodiscard]] constexpr float dot(const Vec3& a, const Vec3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] constexpr Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float length(const Vec3& v) noexcept { return std::sqrt(dot(v, v)); }
[[nodiscard]] inline Vec3 normalize(const Vec3& v, const Vec3& fallback = {0.0f, 0.0f, 1.0f}) noexcept {
    const float l = length(v);
    return l > 1e-8f ? v / l : fallback;
}
[[nodiscard]] constexpr Vec3 lerp(const Vec3& a, const Vec3& b, float t) noexcept { return a + (b - a) * t; }

struct Quat {
    float w = 1.0f, x = 0.0f, y = 0.0f, z = 0.0f;

    constexpr Quat() noexcept = default;
    constexpr Quat(float w_, float x_, float y_, float z_) noexcept : w(w_), x(x_), y(y_), z(z_) {}

    constexpr Quat operator*(const Quat& b) const noexcept {
        return {w * b.w - x * b.x - y * b.y - z * b.z,
                w * b.x + x * b.w + y * b.z - z * b.y,
                w * b.y - x * b.z + y * b.w + z * b.x,
                w * b.z + x * b.y - y * b.x + z * b.w};
    }
};

[[nodiscard]] constexpr Quat conjugate(const Quat& q) noexcept { return {q.w, -q.x, -q.y, -q.z}; }
[[nodiscard]] constexpr float dot(const Quat& a, const Quat& b) noexcept {
    return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] inline Quat normalize(const Quat& q) noexcept {
    const float l = std::sqrt(dot(q, q));
    return l > 1e-12f ? Quat{q.w / l, q.x / l, q.y / l, q.z / l} : Quat{};
}
// Same rotation, w >= 0 (shortest arc).
[[nodiscard]] constexpr Quat quatAbs(const Quat& q) noexcept { return q.w < 0.0f ? Quat{-q.w, -q.x, -q.y, -q.z} : q; }
[[nodiscard]] constexpr Vec3 rotate(const Quat& q, const Vec3& v) noexcept {
    const Vec3 u{q.x, q.y, q.z};
    const Vec3 t = cross(u, v) * 2.0f;
    return v + t * q.w + cross(u, t);
}
[[nodiscard]] constexpr Vec3 inverseRotate(const Quat& q, const Vec3& v) noexcept { return rotate(conjugate(q), v); }
[[nodiscard]] inline Quat quatFromAxisAngle(const Vec3& axis, float angle) noexcept {
    const Vec3 a = normalize(axis);
    const float s = std::sin(0.5f * angle);
    return {std::cos(0.5f * angle), a.x * s, a.y * s, a.z * s};
}
[[nodiscard]] inline Quat quatFromYaw(float yaw) noexcept { return {std::cos(0.5f * yaw), 0.0f, std::sin(0.5f * yaw), 0.0f}; }
// Yaw (rotation around +Y) of the rotated +Z axis.
[[nodiscard]] inline float yawOf(const Quat& q) noexcept {
    const Vec3 f = rotate(q, {0.0f, 0.0f, 1.0f});
    return std::atan2(f.x, f.z);
}
[[nodiscard]] inline float wrapAngle(float a) noexcept {
    a = std::fmod(a + kPi, 2.0f * kPi);
    if (a < 0.0f) {
        a += 2.0f * kPi;
    }
    return a - kPi;
}

// Exponential / logarithmic maps of the scaled angle axis (angle * axis, radians).
[[nodiscard]] Quat quatFromScaledAngleAxis(const Vec3& v) noexcept;
[[nodiscard]] Vec3 quatToScaledAngleAxis(const Quat& q) noexcept; // shortest arc
[[nodiscard]] Quat slerp(const Quat& a, const Quat& b, float t) noexcept;
// Rotation that takes unit vector a onto unit vector b (shortest arc).
[[nodiscard]] Quat quatBetween(const Vec3& a, const Vec3& b) noexcept;

// Row-major 3x3 matrix; columns are the images of the X, Y, Z axes.
struct Mat3 {
    float m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

    [[nodiscard]] constexpr Vec3 col(int c) const noexcept { return {m[0][c], m[1][c], m[2][c]}; }
    constexpr void setCol(int c, const Vec3& v) noexcept { m[0][c] = v.x; m[1][c] = v.y; m[2][c] = v.z; }
};
[[nodiscard]] Mat3 quatToMat3(const Quat& q) noexcept;
[[nodiscard]] Quat mat3ToQuat(const Mat3& m) noexcept; // m must be a rotation (w >= 0 returned)

// ---------------------------------------------------------------------------------------------
// Continuous 6D rotation representation (Zhou et al. 2019): the first two columns of the rotation
// matrix, (c0.x, c0.y, c0.z, c1.x, c1.y, c1.z). No discontinuity, unlike quaternions (q / -q).
// Decoding re-orthonormalises with Gram-Schmidt:
//     a = normalize(c0); b = normalize(c1 - dot(a, c1) a); c = cross(a, b)
// so ANY 6 numbers (network outputs) decode to an exact rotation (det = +1, R^T R = I).
// ---------------------------------------------------------------------------------------------
void rot6dFromQuat(const Quat& q, float out6[6]) noexcept;
[[nodiscard]] Mat3 mat3FromRot6d(const float in6[6]) noexcept;
[[nodiscard]] Quat quatFromRot6d(const float in6[6]) noexcept;

// ---------------------------------------------------------------------------------------------
// Critically damped springs (exact integration, "Spring-It-On", D. Holden 2021).
// ---------------------------------------------------------------------------------------------
[[nodiscard]] inline float halflifeToDamping(float halflife, float eps = 1e-5f) noexcept {
    return (4.0f * kLn2) / (halflife + eps);
}
[[nodiscard]] inline float fastNegExp(float x) noexcept { return std::exp(-x); }

// Spring with zero goal: x, v decay towards 0 in place (inertialisation offsets).
inline void decaySpringDamper(float& x, float& v, float halflife, float dt) noexcept {
    const float y = halflifeToDamping(halflife) * 0.5f;
    const float j1 = v + x * y;
    const float eydt = fastNegExp(y * dt);
    x = eydt * (x + j1 * dt);
    v = eydt * (v - j1 * y * dt);
}
inline void decaySpringDamper(Vec3& x, Vec3& v, float halflife, float dt) noexcept {
    const float y = halflifeToDamping(halflife) * 0.5f;
    const Vec3 j1 = v + x * y;
    const float eydt = fastNegExp(y * dt);
    x = (x + j1 * dt) * eydt;
    v = (v - j1 * (y * dt)) * eydt;
}

// Character-controller spring on a position (velocity goal), exact for any dt.
inline void springCharacterUpdate(Vec3& pos, Vec3& vel, Vec3& acc, const Vec3& velGoal, float halflife,
                                  float dt) noexcept {
    const float y = halflifeToDamping(halflife) * 0.5f;
    const Vec3 j0 = vel - velGoal;
    const Vec3 j1 = acc + j0 * y;
    const float eydt = fastNegExp(y * dt);
    pos = (((-j1) / (y * y)) + ((-j0 - j1 * dt) / y)) * eydt + (j1 / (y * y)) + (j0 / y) + velGoal * dt + pos;
    vel = (j0 + j1 * dt) * eydt + velGoal;
    acc = (acc - j1 * (y * dt)) * eydt;
}

// Yaw spring (critically damped towards goalYaw, shortest way), exact for any dt.
inline void springYawUpdate(float& yaw, float& angVel, float goalYaw, float halflife, float dt) noexcept {
    const float y = halflifeToDamping(halflife) * 0.5f;
    const float j0 = wrapAngle(yaw - goalYaw);
    const float j1 = angVel + j0 * y;
    const float eydt = fastNegExp(y * dt);
    yaw = wrapAngle(eydt * (j0 + j1 * dt) + goalYaw);
    angVel = eydt * (angVel - j1 * y * dt);
}

} // namespace cynlmm
