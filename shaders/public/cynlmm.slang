// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Public Slang module of CyNLMM (Cy Neural Learned Motion Matching) on CyNNL 0.4.
//
//   import cynlmm;
//
// Bit-for-bit mirrors (same operation order, FP32) of the C++ runtime math, so that the GPU crowd
// (VkLmmSession) and CpuLmmSession in gpuParityMode compute the same thing:
//   quaternions (w, x, y, z), 6D rotation -> Gram-Schmidt -> quaternion, critically damped springs
//   (character controller, yaw), trajectory prediction, root integration / adjustment.
// Units: metres, +Y up, characters face +Z, 60 Hz.

module cynlmm;

public static const float LMM_PI = 3.14159265358979323846;
public static const float LMM_LN2 = 0.69314718055994530942;

// Layout constants (include/cynlmm/core/types.hpp).
public static const uint LMM_FEATURE_DIM = 27u;
public static const uint LMM_FEATURE_TRAJ_POS = 15u;
public static const uint LMM_FEATURE_TRAJ_DIR = 21u;
public static const uint LMM_LATENT_DIM = 32u;
public static const uint LMM_STATE_DIM = 59u;
public static const uint LMM_BONE_COUNT = 21u;
public static const uint LMM_POSE_DIM = 128u;
public static const uint LMM_POSE_HIPS_POS = 120u;
public static const uint LMM_POSE_ROOT_VEL = 123u;
public static const uint LMM_POSE_ROOT_ANG_VEL = 125u;
public static const uint LMM_POSE_CONTACTS = 126u;

// GPU buffer layouts (include/cynlmm/vk/vk_session.hpp).
public static const uint LMM_AGENT_STRIDE = 16u;   // floats per agent record
public static const uint LMM_DESIRED_STRIDE = 4u;  // vel.x, vel.z, facingYaw, unused
public static const uint LMM_OUT_STRIDE = 96u;     // floats per output pose
public static const uint LMM_PARAM_FEAT_MEAN = 0u;
public static const uint LMM_PARAM_FEAT_SCALE = 27u;
public static const uint LMM_PARAM_POSE_MEAN = 54u;
public static const uint LMM_PARAM_POSE_SCALE = 182u;
public static const uint LMM_PARAM_DELTA_MEAN = 310u;
public static const uint LMM_PARAM_DELTA_SCALE = 369u;
public static const uint LMM_PARAM_REST_OFFSETS = 428u; // 21 x 3
public static const uint LMM_PARAM_PARENTS = 491u;      // 21 (as float, -1 for the root)
public static const uint LMM_PARAM_COUNT = 512u;

// ---------------------------------------------------------------------------------------------
// Quaternions: float4(w, x, y, z)
// ---------------------------------------------------------------------------------------------
public float lmmWrapAngle(float a) {
    a = fmod(a + LMM_PI, 2.0 * LMM_PI);
    if (a < 0.0) {
        a += 2.0 * LMM_PI;
    }
    return a - LMM_PI;
}

public float4 lmmQuatMul(float4 a, float4 b) {
    return float4(a.x * b.x - a.y * b.y - a.z * b.z - a.w * b.w,
                  a.x * b.y + a.y * b.x + a.z * b.w - a.w * b.z,
                  a.x * b.z - a.y * b.w + a.z * b.x + a.w * b.y,
                  a.x * b.w + a.y * b.z - a.z * b.y + a.w * b.x);
}

public float4 lmmQuatFromYaw(float yaw) {
    return float4(cos(0.5 * yaw), 0.0, sin(0.5 * yaw), 0.0);
}

public float3 lmmCross(float3 a, float3 b) {
    return float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

public float3 lmmRotate(float4 q, float3 v) {
    float3 u = float3(q.y, q.z, q.w);
    float3 t = lmmCross(u, v) * 2.0;
    return v + t * q.x + lmmCross(u, t);
}

public float3 lmmInverseRotate(float4 q, float3 v) {
    return lmmRotate(float4(q.x, -q.y, -q.z, -q.w), v);
}

public float3 lmmNormalize3(float3 v, float3 fallback) {
    float l = sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    return l > 1e-8 ? v / l : fallback;
}

public float4 lmmNormalizeQuat(float4 q) {
    float l = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    return l > 1e-12 ? q / l : float4(1.0, 0.0, 0.0, 0.0);
}

// Row-major 3x3 (m[r][c]) -> quaternion, w >= 0 (mat3ToQuat).
public float4 lmmMat3ToQuat(float3x3 m) {
    float trace = m[0][0] + m[1][1] + m[2][2];
    float4 q;
    if (trace > 0.0) {
        float s = 0.5 / sqrt(trace + 1.0);
        q = float4(0.25 / s, (m[2][1] - m[1][2]) * s, (m[0][2] - m[2][0]) * s, (m[1][0] - m[0][1]) * s);
    } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
        float s = 2.0 * sqrt(max(1e-12, 1.0 + m[0][0] - m[1][1] - m[2][2]));
        q = float4((m[2][1] - m[1][2]) / s, 0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s);
    } else if (m[1][1] > m[2][2]) {
        float s = 2.0 * sqrt(max(1e-12, 1.0 + m[1][1] - m[0][0] - m[2][2]));
        q = float4((m[0][2] - m[2][0]) / s, (m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s);
    } else {
        float s = 2.0 * sqrt(max(1e-12, 1.0 + m[2][2] - m[0][0] - m[1][1]));
        q = float4((m[1][0] - m[0][1]) / s, (m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s);
    }
    q = lmmNormalizeQuat(q);
    return q.x < 0.0 ? -q : q;
}

// 6D (first two columns) -> Gram-Schmidt -> quaternion (quatFromRot6d).
public float4 lmmQuatFromRot6d(float3 c0, float3 c1) {
    float3 a = lmmNormalize3(c0, float3(1.0, 0.0, 0.0));
    float3 bRaw = c1 - a * dot(a, c1);
    if (dot(bRaw, bRaw) < 1e-12) {
        bRaw = abs(a.y) < 0.9 ? lmmCross(a, float3(0.0, 1.0, 0.0)) : lmmCross(a, float3(1.0, 0.0, 0.0));
    }
    float3 b = lmmNormalize3(bRaw, float3(0.0, 1.0, 0.0));
    float3 c = lmmCross(a, b);
    float3x3 m = float3x3(a.x, b.x, c.x,
                          a.y, b.y, c.y,
                          a.z, b.z, c.z);
    return lmmMat3ToQuat(m);
}

public float3x3 lmmQuatToMat3(float4 q) {
    float xx = q.y * q.y, yy = q.z * q.z, zz = q.w * q.w;
    float xy = q.y * q.z, xz = q.y * q.w, yz = q.z * q.w;
    float wx = q.x * q.y, wy = q.x * q.z, wz = q.x * q.w;
    return float3x3(1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
                    2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
                    2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy));
}

// ---------------------------------------------------------------------------------------------
// Critically damped springs (math.hpp)
// ---------------------------------------------------------------------------------------------
public float lmmHalflifeToDamping(float halflife) {
    return (4.0 * LMM_LN2) / (halflife + 1e-5);
}

public struct LmmController {
    public float3 position;
    public float3 velocity;
    public float3 acceleration;
    public float yaw;
    public float angularVelocity;
};

public void lmmSpringCharacterUpdate(inout float3 pos, inout float3 vel, inout float3 acc, float3 velGoal,
                                     float halflife, float dt) {
    float y = lmmHalflifeToDamping(halflife) * 0.5;
    float3 j0 = vel - velGoal;
    float3 j1 = acc + j0 * y;
    float eydt = exp(-(y * dt));
    pos = (((-j1) / (y * y)) + ((-j0 - j1 * dt) / y)) * eydt + (j1 / (y * y)) + (j0 / y) + velGoal * dt + pos;
    vel = (j0 + j1 * dt) * eydt + velGoal;
    acc = (acc - j1 * (y * dt)) * eydt;
}

public void lmmSpringYawUpdate(inout float yaw, inout float angVel, float goalYaw, float halflife, float dt) {
    float y = lmmHalflifeToDamping(halflife) * 0.5;
    float j0 = lmmWrapAngle(yaw - goalYaw);
    float j1 = angVel + j0 * y;
    float eydt = exp(-(y * dt));
    yaw = lmmWrapAngle(eydt * (j0 + j1 * dt) + goalYaw);
    angVel = eydt * (angVel - j1 * y * dt);
}

public void lmmControllerUpdate(inout LmmController s, float2 desiredVelXZ, float desiredYaw,
                                float velHalflife, float rotHalflife, float dt) {
    float3 goal = float3(desiredVelXZ.x, 0.0, desiredVelXZ.y);
    lmmSpringCharacterUpdate(s.position, s.velocity, s.acceleration, goal, velHalflife, dt);
    s.position.y = 0.0;
    s.velocity.y = 0.0;
    s.acceleration.y = 0.0;
    lmmSpringYawUpdate(s.yaw, s.angularVelocity, desiredYaw, rotHalflife, dt);
}

// Writes the trajectory part (12 floats) of a RAW feature vector, relative to the root
// (refPosition, refYaw): predictTrajectory + writeTrajectoryFeatures.
public void lmmPredictTrajectory(LmmController s, float2 desiredVelXZ, float desiredYaw, float velHalflife,
                                 float rotHalflife, float3 refPosition, float refYaw, out float traj[12]) {
    float4 inv = lmmQuatFromYaw(refYaw);
    inv = float4(inv.x, -inv.y, -inv.z, -inv.w);
    traj = {};
    [ForceUnroll]
    for (uint k = 0u; k < 3u; ++k) {
        LmmController f = s;
        float frames = k == 0u ? 12.0 : (k == 1u ? 24.0 : 36.0);
        lmmControllerUpdate(f, desiredVelXZ, desiredYaw, velHalflife, rotHalflife, frames * (1.0 / 60.0));
        float3 rel = lmmRotate(inv, f.position - refPosition);
        float3 dir = lmmRotate(inv, lmmRotate(lmmQuatFromYaw(f.yaw), float3(0.0, 0.0, 1.0)));
        float3 d = lmmNormalize3(float3(dir.x, 0.0, dir.z), float3(0.0, 0.0, 1.0));
        traj[2u * k + 0u] = rel.x;
        traj[2u * k + 1u] = rel.z;
        traj[6u + 2u * k + 0u] = d.x;
        traj[6u + 2u * k + 1u] = d.z;
    }
}

// ---------------------------------------------------------------------------------------------
// Root motion (cpu_session.cpp)
// ---------------------------------------------------------------------------------------------
public void lmmIntegrateRoot(inout float3 pos, inout float yaw, float2 velLocalXZ, float angVel, float dt) {
    pos += lmmRotate(lmmQuatFromYaw(yaw), float3(velLocalXZ.x, 0.0, velLocalXZ.y)) * dt;
    pos.y = 0.0;
    yaw = lmmWrapAngle(yaw + angVel * dt);
}

public void lmmAdjustRoot(inout float3 pos, inout float yaw, inout float3 simPosition, float simYaw, float maxDrift,
                          float alpha) {
    float3 d = simPosition - pos;
    d.y = 0.0;
    float l = sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    if (l > maxDrift && l > 0.0) {
        simPosition = pos + d * (maxDrift / l);
    }
    pos += (simPosition - pos) * alpha;
    pos.y = 0.0;
    yaw = lmmWrapAngle(yaw + lmmWrapAngle(simYaw - yaw) * alpha);
}
