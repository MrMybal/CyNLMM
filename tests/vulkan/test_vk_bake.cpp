// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "test_fixture.hpp"
#include "vk_fixture.hpp"

#include "cynlmm/bake/baker.hpp"
#include "cynlmm/core/asset.hpp"

#include "doctest/doctest.h"

using namespace cynlmm;

TEST_CASE("GPU bake (tiny preset): quality and memory ratio") {
    if (!test::vkHost()) {
        MESSAGE("no Vulkan device: skipped");
        return;
    }
    const auto& fx = test::fixture();
    auto cfg = bake::BakeConfig::fromPreset(bake::BakePreset::Tiny);
    cfg.backend = bake::BakeBackend::Gpu;
    auto r = bake::bake(fx.db, cfg, "procedural");
    REQUIRE_MESSAGE(r.ok(), r.status().message);
    const auto& out = r.value();
    MESSAGE("backend " << out.backendUsed << ", " << out.asset.info.bakeSeconds << " s (CPU bake "
                       << fx.asset->info.bakeSeconds << " s): AE " << out.autoencoder.meanAngularErrorDeg << " deg / "
                       << out.autoencoder.meanPositionErrorCm << " cm, projected " << out.projected.meanAngularErrorDeg
                       << " deg / " << out.projected.meanPositionErrorCm << " cm, drift " << out.asset.info.maxStepperDrift);
    CHECK(out.backendUsed.rfind("gpu:", 0) == 0);
    CHECK(out.asset.info.backend == out.backendUsed);
    CHECK(out.autoencoder.meanAngularErrorDeg < 2.5f);
    CHECK(out.autoencoder.meanPositionErrorCm < 3.0f);
    CHECK(out.projected.meanAngularErrorDeg < 8.0f);
    CHECK(out.projected.meanPositionErrorCm < 8.0f);
    auto bytes = serializeAsset(out.asset);
    REQUIRE(bytes.ok());
    const double ratio = static_cast<double>(out.asset.info.knnBytes) / static_cast<double>(bytes.value().size());
    MESSAGE("memory: raw bank + KNN / .cynlmm = x" << ratio);
    CHECK(ratio >= 10.0);
    CHECK(ratio <= 50.0);
    auto back = deserializeAsset(bytes.value());
    REQUIRE(back.ok());
    CHECK(back.value().info.backend == out.backendUsed);
}
