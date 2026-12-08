// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Crowd tick, part 1 (after the Stepper inference, before the Projector):
//   s <- s + Stepper(s) * sigma_delta + mu_delta ; spring controller ; queries of the due agents.
// Due agent i = j * interval + phase writes query j (dense, in increasing i order).

import cynlmm;
#include "lmm_common.slang"

[[vk::push_constant]] ConstantBuffer<LmmCrowdPush> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gStates;   // [N][59]
[[vk::binding(1, 0)]] StructuredBuffer<float>   gDeltas;   // [N][59] Stepper outputs
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gAgents;   // [N][16]
[[vk::binding(3, 0)]] StructuredBuffer<float>   gDesired;  // [N][4]
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gQueries;  // [M][27]
[[vk::binding(5, 0)]] StructuredBuffer<float>   gParams;   // LMM_PARAM_COUNT

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
    uint i = lmmThreadIndex(groupId, groupThreadId);
    if (i >= pc.agentCount) {
        return;
    }
    uint sBase = i * LMM_STATE_DIM;
    for (uint k = 0u; k < LMM_STATE_DIM; ++k) {
        gStates[sBase + k] += gDeltas[sBase + k] * gParams[LMM_PARAM_DELTA_SCALE + k] + gParams[LMM_PARAM_DELTA_MEAN + k];
    }

    uint a = i * LMM_AGENT_STRIDE;
    LmmController sim;
    sim.position = float3(gAgents[a + 0u], gAgents[a + 1u], gAgents[a + 2u]);
    sim.yaw = gAgents[a + 3u];
    sim.velocity = float3(gAgents[a + 4u], gAgents[a + 5u], gAgents[a + 6u]);
    sim.angularVelocity = gAgents[a + 7u];
    sim.acceleration = float3(gAgents[a + 8u], gAgents[a + 9u], gAgents[a + 10u]);
    float rootYaw = gAgents[a + 11u];
    float3 rootPos = float3(gAgents[a + 12u], gAgents[a + 13u], gAgents[a + 14u]);
    uint dsc = i * LMM_DESIRED_STRIDE;
    float2 desVel = float2(gDesired[dsc + 0u], gDesired[dsc + 1u]);
    float desYaw = gDesired[dsc + 2u];

    lmmControllerUpdate(sim, desVel, desYaw, pc.velHalflife, pc.rotHalflife, pc.dt);
    gAgents[a + 0u] = sim.position.x;
    gAgents[a + 1u] = sim.position.y;
    gAgents[a + 2u] = sim.position.z;
    gAgents[a + 3u] = sim.yaw;
    gAgents[a + 4u] = sim.velocity.x;
    gAgents[a + 5u] = sim.velocity.y;
    gAgents[a + 6u] = sim.velocity.z;
    gAgents[a + 7u] = sim.angularVelocity;
    gAgents[a + 8u] = sim.acceleration.x;
    gAgents[a + 9u] = sim.acceleration.y;
    gAgents[a + 10u] = sim.acceleration.z;

    if (pc.interval == 0u || (i % pc.interval) != pc.phase) {
        return;
    }
    uint j = i / pc.interval;
    if (j >= pc.dueCount) {
        return;
    }
    // Query = current features (denormalised) with the predicted trajectory, normalised again.
    float traj[12];
    lmmPredictTrajectory(sim, desVel, desYaw, pc.velHalflife, pc.rotHalflife, rootPos, rootYaw, traj);
    uint q = j * LMM_FEATURE_DIM;
    for (uint k = 0u; k < LMM_FEATURE_DIM; ++k) {
        float mean = gParams[LMM_PARAM_FEAT_MEAN + k];
        float scale = gParams[LMM_PARAM_FEAT_SCALE + k];
        float raw = k < LMM_FEATURE_TRAJ_POS ? gStates[sBase + k] * scale + mean : traj[k - LMM_FEATURE_TRAJ_POS];
        gQueries[q + k] = (raw - mean) / scale;
    }
}
