// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "test_fixture.hpp"

#include "cynlmm/core/asset.hpp"


#include "doctest/doctest.h"

#include <cstring>
#include <filesystem>
#include <fstream>

using namespace cynlmm;

TEST_CASE(".cynlmm: serialisation round trip is bit exact") {
    const auto& fx = test::fixture();
    auto bytes = serializeAsset(*fx.asset);
    REQUIRE(bytes.ok());
    const auto& b = bytes.value();
    REQUIRE(b.size() > 64);
    CHECK(std::memcmp(b.data(), "CYNLMM\0\n", 8) == 0);
    CHECK(b.size() % 64 == 0);
    auto back = deserializeAsset(b);
    REQUIRE(back.ok());
    auto again = serializeAsset(back.value());
    REQUIRE(again.ok());
    CHECK(again.value() == b);
    CHECK(back.value().info.preset == "tiny");
    CHECK(back.value().info.frameCount == fx.asset->info.frameCount);
    CHECK(back.value().parameterCount() == fx.asset->parameterCount());
    // Same inference results.
    std::vector<float> s(kStateDim, 0.1f), y0(kPoseDim), y1(kPoseDim);
    fx.asset->decompressor.infer(s, y0, 1);
    back.value().decompressor.infer(s, y1, 1);
    CHECK(y0 == y1);
}

TEST_CASE(".cynlmm: CRC32 detects corruption anywhere") {
    const auto& fx = test::fixture();
    auto bytes = serializeAsset(*fx.asset);
    REQUIRE(bytes.ok());
    const std::vector<uint8_t> good = bytes.value();
    // Header byte.
    {
        auto bad = good;
        bad[12] ^= 0x01u;
        auto r = deserializeAsset(bad);
        CHECK_FALSE(r.ok());
    }
    // Header CRC field itself.
    {
        auto bad = good;
        bad[32] ^= 0x80u;
        auto r = deserializeAsset(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == cynnl::StatusCode::ChecksumMismatch);
    }
    // Payload bytes at several places (sections, network weights, info).
    for (size_t pos : {size_t(100), good.size() / 3, good.size() / 2, good.size() - 70}) {
        auto bad = good;
        bad[pos] ^= 0x10u;
        auto r = deserializeAsset(bad);
        CHECK_FALSE(r.ok());
        CHECK(r.status().code == cynnl::StatusCode::ChecksumMismatch);
    }
    // Truncated / empty / wrong magic.
    CHECK_FALSE(deserializeAsset(std::span<const uint8_t>(good.data(), good.size() - 64)).ok());
    CHECK_FALSE(deserializeAsset(std::span<const uint8_t>(good.data(), 10)).ok());
    CHECK_FALSE(deserializeAsset({}).ok());
    {
        auto bad = good;
        bad[0] = 'X';
        CHECK_FALSE(deserializeAsset(bad).ok());
    }
}

TEST_CASE(".cynlmm: save / load (atomic file write)") {
    const auto& fx = test::fixture();
    const auto path = std::filesystem::temp_directory_path() / "cynlmm_test_asset.cynlmm";
    REQUIRE(saveAsset(*fx.asset, path).ok());
    CHECK_FALSE(std::filesystem::exists(path.string() + ".tmp"));
    auto loaded = loadAsset(path);
    REQUIRE(loaded.ok());
    CHECK(loaded.value().validate().ok());
    CHECK(loaded.value().info.rawBankBytes == fx.asset->info.rawBankBytes);
    std::filesystem::remove(path);
    CHECK_FALSE(loadAsset(path).ok());
}

TEST_CASE(".cynlmm: networks fit the budget (< 2 MB) and validate topology") {
    const auto& fx = test::fixture();
    CHECK(fx.asset->validate().ok());
    CHECK(fx.asset->parameterCount() * sizeof(float) < 2u * 1024u * 1024u);
    CHECK(isDecompressorConfig(fx.asset->decompressor.config()));
    CHECK(isStepperConfig(fx.asset->stepper.config()));
    CHECK(isProjectorConfig(fx.asset->projector.config()));
    CHECK_FALSE(isStepperConfig(fx.asset->projector.config()));
}
