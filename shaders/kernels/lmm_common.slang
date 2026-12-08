// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Push constants shared by the crowd kernels (mirror of LmmCrowdPush in src/vk/vk_session.cpp).

struct LmmCrowdPush {
    uint agentCount;      // N
    uint dueCount;        // M (agents re-matched this tick)
    uint interval;        // search interval (0 = never)
    uint phase;           // tick % interval: agent i is due when i % interval == phase
    float dt;             // 1/60
    float decay;          // exp(-ln2 * dt / inertialisation half-life)
    float velHalflife;    // trajectory controller
    float rotHalflife;
    float rootAdjustAlpha;// 1 - exp(-ln2 * dt / rootAdjustHalflife)
    float maxDrift;       // metres
    uint writeWorld;      // 1: write the world matrices (3x4 per bone)
    uint pad0;
};

uint lmmThreadIndex(uint3 groupId, uint3 groupThreadId) {
    uint3 n = WorkgroupCount();
    return (groupId.y * n.x + groupId.x) * 64u + groupThreadId.x;
}
