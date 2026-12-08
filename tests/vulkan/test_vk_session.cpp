// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "test_fixture.hpp"
#include "vk_fixture.hpp"

#include "cynlmm/core/cpu_session.hpp"
#include "cynlmm/vk/vk_session.hpp"

#include "doctest/doctest.h"

#include <chrono>
#include <cmath>
#include <string>

using namespace cynlmm;

namespace {

DesiredMotion motionOf(uint32_t i, uint32_t phase) {
    const float a = 0.61f * static_cast<float>(i) + 1.3f * static_cast<float>(phase);
    const float speed = (i % 4u == 0u) ? 0.0f : (i % 4u == 1u ? 1.4f : (i % 4u == 2u ? 3.0f : 5.0f));
    return {{std::sin(a) * speed, 0.0f, std::cos(a) * speed}, a};
}

float quatAngleDeg(const Quat& a, const Quat& b) {
    const float d = std::min(1.0f, std::fabs(dot(normalize(a), normalize(b))));
    return 2.0f * std::acos(d) * 180.0f / kPi;
}

struct ParityStats {
    float maxRoot = 0.0f, maxYaw = 0.0f, meanBoneDeg = 0.0f, maxBoneDeg = 0.0f, maxWorld = 0.0f;
};

ParityStats compare(const CpuLmmSession& cpu, const std::vector<vk::GpuAgentPose>& gpu, const std::vector<float>& gpuWorld) {
    ParityStats s;
    double sum = 0.0;
    uint64_t cnt = 0;
    std::vector<float> m(kBoneCount * 12u);
    for (uint32_t i = 0; i < cpu.characterCount(); ++i) {
        const CharacterPoseView p = cpu.pose(i);
        const auto& g = gpu[i];
        const Vec3 d = p.rootPosition - Vec3{g.rootPosition[0], g.rootPosition[1], g.rootPosition[2]};
        s.maxRoot = std::max(s.maxRoot, length(d));
        s.maxYaw = std::max(s.maxYaw, std::fabs(wrapAngle(yawOf(p.rootRotation) - g.rootYaw)));
        for (uint32_t b = 1; b < kBoneCount; ++b) {
            const Quat q{g.localRotations[b][0], g.localRotations[b][1], g.localRotations[b][2], g.localRotations[b][3]};
            const float e = quatAngleDeg(p.localRotations[b], q);
            sum += e;
            ++cnt;
            s.maxBoneDeg = std::max(s.maxBoneDeg, e);
        }
        cpu.writeWorldMatrices(i, m);
        for (uint32_t k = 0; k < m.size(); ++k) {
            s.maxWorld = std::max(s.maxWorld, std::fabs(m[k] - gpuWorld[static_cast<size_t>(i) * m.size() + k]));
        }
    }
    s.meanBoneDeg = cnt ? static_cast<float>(sum / static_cast<double>(cnt)) : 0.0f;
    return s;
}

void runParity(cynnl::ExecutionBackend backend, float rootTol, float boneMeanTol) {
    auto* host = test::vkHost();
    if (!host) {
        MESSAGE("no Vulkan device: skipped");
        return;
    }
    const auto& fx = test::fixture();
    const uint32_t N = 96;
    CpuSessionDesc cd;
    cd.maxCharacters = N;
    cd.gpuParityMode = true;
    cd.precision = cynnl::CpuPrecisionMode::Fp16Emulated;
    cd.inertialization.mode = InertializationMode::PoseSpaceExponential;
    cd.footLock.enabled = false;
    auto cr = CpuLmmSession::create(fx.asset, cd);
    REQUIRE(cr.ok());
    CpuLmmSession cpu = std::move(cr.value());
    vk::VkSessionDesc gd;
    gd.maxAgents = N;
    gd.backend = backend;
    gd.initPrecision = cynnl::CpuPrecisionMode::Fp16Emulated;
    gd.searchIntervalFrames = cd.searchIntervalFrames;
    gd.inertializationHalflife = cd.inertialization.halflife;
    gd.rootAdjustHalflife = cd.rootAdjustHalflife;
    gd.maxSimulationDrift = cd.maxSimulationDrift;
    auto gr = vk::VkLmmSession::create(host->ctx(), host->queue(), host->commandPool(), fx.asset, gd);
    REQUIRE_MESSAGE(gr.ok(), gr.status().message);
    vk::VkLmmSession gpu = std::move(gr.value());
    MESSAGE("GPU inference backend: " << std::string(cynnl::executionBackendName(gpu.inferBackend())));
    for (uint32_t i = 0; i < N; ++i) {
        const Vec3 p{static_cast<float>(i % 12u) * 3.0f, 0.0f, static_cast<float>(i / 12u) * 3.0f};
        const float yaw = 0.3f * static_cast<float>(i);
        REQUIRE(cpu.addCharacter(p, yaw).ok());
        REQUIRE(gpu.addAgent(p, yaw).ok());
    }
    std::vector<vk::GpuAgentPose> poses;
    std::vector<float> world;
    for (uint32_t phase = 0; phase < 4; ++phase) {
        for (uint32_t i = 0; i < N; ++i) {
            const DesiredMotion m = motionOf(i, phase);
            REQUIRE(cpu.setDesiredMotion(i, m).ok());
            REQUIRE(gpu.setDesiredMotion(i, m).ok());
        }
        for (uint32_t t = 0; t < 30; ++t) {
            REQUIRE(cpu.tick().ok());
            REQUIRE(gpu.tick(host->queue(), host->commandPool()).ok());
            if (phase == 0 && t == 0) {
                REQUIRE(gpu.readPoses(host->queue(), host->commandPool(), poses).ok());
                REQUIRE(gpu.readWorldMatrices(host->queue(), host->commandPool(), world).ok());
                const ParityStats s = compare(cpu, poses, world);
                MESSAGE("tick 1: root " << s.maxRoot * 100.0f << " cm, yaw " << s.maxYaw << " rad, bones mean "
                                        << s.meanBoneDeg << " deg max " << s.maxBoneDeg << " deg, world " << s.maxWorld);
                CHECK(s.maxRoot < 0.01f);
                CHECK(s.meanBoneDeg < boneMeanTol);
                CHECK(s.maxWorld < 0.05f);
            }
        }
    }
    REQUIRE(gpu.readPoses(host->queue(), host->commandPool(), poses).ok());
    REQUIRE(gpu.readWorldMatrices(host->queue(), host->commandPool(), world).ok());
    const ParityStats s = compare(cpu, poses, world);
    MESSAGE("tick 120: root " << s.maxRoot * 100.0f << " cm, yaw " << s.maxYaw << " rad, bones mean " << s.meanBoneDeg
                              << " deg max " << s.maxBoneDeg << " deg, world " << s.maxWorld);
    CHECK(s.maxRoot < rootTol);
    CHECK(s.maxYaw < 0.1f);
    CHECK(s.meanBoneDeg < 2.0f * boneMeanTol);
    for (const auto& p : poses) {
        for (float v : p.rootPosition) {
            REQUIRE(std::isfinite(v));
        }
    }
}

} // namespace

TEST_CASE("VkLmmSession: CPU/GPU parity (FP16)") {
    runParity(cynnl::ExecutionBackend::GpuFp16, 0.05f, 1.0f);
}

TEST_CASE("VkLmmSession: CPU/GPU parity (best backend)") {
    runParity(cynnl::ExecutionBackend::Auto, 0.10f, 2.0f);
}

TEST_CASE("VkLmmSession: 10k-agent crowd") {
    auto* host = test::vkHost();
    if (!host) {
        MESSAGE("no Vulkan device: skipped");
        return;
    }
    const auto& fx = test::fixture();
    vk::VkSessionDesc gd;
    gd.maxAgents = 10000;
    auto gr = vk::VkLmmSession::create(host->ctx(), host->queue(), host->commandPool(), fx.asset, gd);
    REQUIRE(gr.ok());
    vk::VkLmmSession gpu = std::move(gr.value());
    for (uint32_t i = 0; i < gd.maxAgents; ++i) {
        REQUIRE(gpu.addAgent({static_cast<float>(i % 100u) * 2.0f, 0.0f, static_cast<float>(i / 100u) * 2.0f}, 0.0f).ok());
        REQUIRE(gpu.setDesiredMotion(i, motionOf(i, 0)).ok());
    }
    CHECK_FALSE(gpu.addAgent().ok());
    REQUIRE(gpu.tick(host->queue(), host->commandPool(), 10).ok()); // warm-up
    const auto t0 = std::chrono::steady_clock::now();
    REQUIRE(gpu.tick(host->queue(), host->commandPool(), 60).ok());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 60.0;
    std::vector<vk::GpuAgentPose> poses;
    REQUIRE(gpu.readPoses(host->queue(), host->commandPool(), poses).ok());
    REQUIRE(poses.size() == gd.maxAgents);
    uint32_t moving = 0;
    for (uint32_t i = 0; i < gd.maxAgents; ++i) {
        const auto& p = poses[i];
        REQUIRE(std::isfinite(p.rootPosition[0]));
        REQUIRE(std::isfinite(p.localRotations[5][0]));
        CHECK(p.hipsPosition[1] > 0.4f);
        CHECK(p.hipsPosition[1] < 1.3f);
        moving += (std::hypot(p.rootVelocity[0], p.rootVelocity[1]) > 0.5f) ? 1u : 0u;
    }
    MESSAGE("10k agents: " << ms << " ms/tick (wall clock incl. submit), " << gpu.deviceBytes() / (1024.0 * 1024.0)
                           << " MiB, backend " << std::string(cynnl::executionBackendName(gpu.inferBackend())) << ", moving " << moving);
    CHECK(moving > gd.maxAgents / 2);
}
