// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Crowd tick, part 2 (after the Decompressor inferences):
//   transition of the due agents (s <- Projector output, pose-space inertialisation offset),
//   offset decay, 6D -> quaternions, root motion integration + adjustment towards the simulation,
//   output pose and (optionally) world matrices.

import cynlmm;
#include "lmm_common.slang"

[[vk::push_constant]] ConstantBuffer<LmmCrowdPush> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gStates;   // [N][59]
[[vk::binding(1, 0)]] StructuredBuffer<float>   gProjOut;  // [M][59]
[[vk::binding(2, 0)]] StructuredBuffer<float>   gYCur;     // [N][128] Decompressor(s) (normalised)
[[vk::binding(3, 0)]] StructuredBuffer<float>   gYNew;     // [M][128] Decompressor(projected)
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gAgents;   // [N][16]
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gInert;    // [N][128] pose-space offsets
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gOut;      // [N][96]
[[vk::binding(7, 0)]] RWStructuredBuffer<float> gWorld;    // [N][21][12]
[[vk::binding(8, 0)]] StructuredBuffer<float>   gParams;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
    uint i = lmmThreadIndex(groupId, groupThreadId);
    if (i >= pc.agentCount) {
        return;
    }
    bool due = pc.interval != 0u && (i % pc.interval) == pc.phase && (i / pc.interval) < pc.dueCount;
    uint j = due ? i / pc.interval : 0u;
    uint yBase = i * LMM_POSE_DIM;
    uint nBase = j * LMM_POSE_DIM;
    float y[128];
    for (uint k = 0u; k < LMM_POSE_DIM; ++k) {
        float mean = gParams[LMM_PARAM_POSE_MEAN + k];
        float scale = gParams[LMM_PARAM_POSE_SCALE + k];
        float ys = gYCur[yBase + k] * scale + mean;
        float off = gInert[yBase + k];
        if (due) {
            float yd = gYNew[nBase + k] * scale + mean;
            off += ys - yd;
            ys = yd;
        }
        off *= pc.decay;
        gInert[yBase + k] = off;
        y[k] = ys + off;
    }
    if (due) {
        uint s = i * LMM_STATE_DIM, p = j * LMM_STATE_DIM;
        for (uint k = 0u; k < LMM_STATE_DIM; ++k) {
            gStates[s + k] = gProjOut[p + k];
        }
    }

    // Root motion.
    uint a = i * LMM_AGENT_STRIDE;
    float3 simPos = float3(gAgents[a + 0u], gAgents[a + 1u], gAgents[a + 2u]);
    float simYaw = gAgents[a + 3u];
    float rootYaw = gAgents[a + 11u];
    float3 rootPos = float3(gAgents[a + 12u], gAgents[a + 13u], gAgents[a + 14u]);
    float2 rootVel = float2(y[LMM_POSE_ROOT_VEL], y[LMM_POSE_ROOT_VEL + 1u]);
    float angVel = y[LMM_POSE_ROOT_ANG_VEL];
    lmmIntegrateRoot(rootPos, rootYaw, rootVel, angVel, pc.dt);
    lmmAdjustRoot(rootPos, rootYaw, simPos, simYaw, pc.maxDrift, pc.rootAdjustAlpha);
    gAgents[a + 0u] = simPos.x;
    gAgents[a + 1u] = simPos.y;
    gAgents[a + 2u] = simPos.z;
    gAgents[a + 11u] = rootYaw;
    gAgents[a + 12u] = rootPos.x;
    gAgents[a + 13u] = rootPos.y;
    gAgents[a + 14u] = rootPos.z;

    // Output pose.
    uint o = i * LMM_OUT_STRIDE;
    float3 hips = float3(y[LMM_POSE_HIPS_POS], y[LMM_POSE_HIPS_POS + 1u], y[LMM_POSE_HIPS_POS + 2u]);
    gOut[o + 0u] = rootPos.x;
    gOut[o + 1u] = rootPos.y;
    gOut[o + 2u] = rootPos.z;
    gOut[o + 3u] = rootYaw;
    gOut[o + 4u] = hips.x;
    gOut[o + 5u] = hips.y;
    gOut[o + 6u] = hips.z;
    gOut[o + 7u] = clamp(y[LMM_POSE_CONTACTS], 0.0, 1.0);
    gOut[o + 8u] = clamp(y[LMM_POSE_CONTACTS + 1u], 0.0, 1.0);
    gOut[o + 9u] = rootVel.x;
    gOut[o + 10u] = rootVel.y;
    gOut[o + 11u] = angVel;
    float4 rootRot = lmmQuatFromYaw(rootYaw);
    gOut[o + 12u] = rootRot.x;
    gOut[o + 13u] = rootRot.y;
    gOut[o + 14u] = rootRot.z;
    gOut[o + 15u] = rootRot.w;
    float3 wp[21];
    float4 wr[21];
    wp[0] = rootPos;
    wr[0] = rootRot;
    for (uint b = 1u; b < LMM_BONE_COUNT; ++b) {
        uint r = (b - 1u) * 6u;
        float4 q = lmmQuatFromRot6d(float3(y[r + 0u], y[r + 1u], y[r + 2u]), float3(y[r + 3u], y[r + 4u], y[r + 5u]));
        uint ob = o + 12u + b * 4u;
        gOut[ob + 0u] = q.x;
        gOut[ob + 1u] = q.y;
        gOut[ob + 2u] = q.z;
        gOut[ob + 3u] = q.w;
        if (pc.writeWorld != 0u) {
            uint parent = uint(gParams[LMM_PARAM_PARENTS + b]);
            float3 lp = b == 1u ? hips
                                : float3(gParams[LMM_PARAM_REST_OFFSETS + b * 3u], gParams[LMM_PARAM_REST_OFFSETS + b * 3u + 1u],
                                         gParams[LMM_PARAM_REST_OFFSETS + b * 3u + 2u]);
            wp[b] = wp[parent] + lmmRotate(wr[parent], lp);
            wr[b] = lmmQuatMul(wr[parent], q);
        }
    }
    if (pc.writeWorld != 0u) {
        uint wBase = i * LMM_BONE_COUNT * 12u;
        for (uint b = 0u; b < LMM_BONE_COUNT; ++b) {
            float3x3 m = lmmQuatToMat3(wr[b]);
            uint w = wBase + b * 12u;
            [ForceUnroll]
            for (uint r = 0u; r < 3u; ++r) {
                gWorld[w + r * 4u + 0u] = m[r][0];
                gWorld[w + r * 4u + 1u] = m[r][1];
                gWorld[w + r * 4u + 2u] = m[r][2];
                gWorld[w + r * 4u + 3u] = wp[b][r];
            }
        }
    }
}
