// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "test_fixture.hpp"

#include "cynlmm/core/asset.hpp"
#include "cynlmm/core/features.hpp"

#include "doctest/doctest.h"

#include <cmath>

using namespace cynlmm;

TEST_CASE("Decompressor reconstruction error (degrees / cm)") {
    const auto& fx = test::fixture();
    const auto& ae = fx.bake.autoencoder;
    const auto& pr = fx.bake.projected;
    MESSAGE("autoencoder: " << ae.meanAngularErrorDeg << " deg (p95 " << ae.p95AngularErrorDeg << "), "
                            << ae.meanPositionErrorCm << " cm (max " << ae.maxPositionErrorCm << "), contacts "
                            << ae.contactAccuracy << ", root vel " << ae.rootVelocityErrorMs << " m/s");
    MESSAGE("projector -> decompressor: " << pr.meanAngularErrorDeg << " deg, " << pr.meanPositionErrorCm << " cm");
    CHECK(ae.meanAngularErrorDeg < 2.5f);
    CHECK(ae.meanPositionErrorCm < 3.0f);
    CHECK(ae.contactAccuracy > 0.9f);
    CHECK(ae.rootVelocityErrorMs < 0.25f);
    CHECK(pr.meanAngularErrorDeg < 8.0f);
    CHECK(pr.meanPositionErrorCm < 8.0f);
    CHECK(fx.asset->info.meanAngularErrorDeg == doctest::Approx(ae.meanAngularErrorDeg));
}

TEST_CASE("Latent normalisation is folded into the Decompressor") {
    const auto& fx = test::fixture();
    // Normalised latents of the bank are ~N(0, 1) per dimension.
    const auto& z = fx.bake.latents;
    const uint32_t n = fx.bake.features.frameCount;
    REQUIRE(z.size() == static_cast<size_t>(n) * kLatentDim);
    for (uint32_t k = 0; k < kLatentDim; ++k) {
        double m = 0.0, v = 0.0;
        for (uint32_t f = 0; f < n; ++f) {
            m += z[static_cast<size_t>(f) * kLatentDim + k];
        }
        m /= n;
        for (uint32_t f = 0; f < n; ++f) {
            const double d = z[static_cast<size_t>(f) * kLatentDim + k] - m;
            v += d * d;
        }
        CHECK(std::fabs(m) < 1e-2);
        CHECK(std::sqrt(v / n) == doctest::Approx(1.0).epsilon(0.02));
    }
}

TEST_CASE("Stepper is stable over 300 frames without projection") {
    const auto& fx = test::fixture();
    const LmmAsset& a = *fx.asset;
    const uint32_t n = fx.bake.features.frameCount;
    const uint32_t W = 32;
    for (auto precision : {cynnl::CpuPrecisionMode::Fp32, cynnl::CpuPrecisionMode::Fp16Emulated}) {
        std::vector<float> s(static_cast<size_t>(W) * kStateDim), d(s.size()), y(static_cast<size_t>(W) * kPoseDim);
        const auto& fdb = fx.bake.features;
        for (uint32_t w = 0; w < W; ++w) {
            const uint32_t f = (w * 997u) % n;
            const float* x = fdb.features.data() + static_cast<size_t>(f) * kFeatureDim;
            a.features.normalize({x, kFeatureDim}, {s.data() + static_cast<size_t>(w) * kStateDim, kFeatureDim});
            std::copy_n(fx.bake.latents.data() + static_cast<size_t>(f) * kLatentDim, kLatentDim,
                        s.data() + static_cast<size_t>(w) * kStateDim + kFeatureDim);
        }
        float maxAbs = 0.0f;
        for (int t = 0; t < 300; ++t) {
            a.stepper.infer(s, d, W, true, precision, 0);
            for (uint32_t w = 0; w < W; ++w) {
                for (uint32_t k = 0; k < kStateDim; ++k) {
                    const size_t i = static_cast<size_t>(w) * kStateDim + k;
                    s[i] += d[i] * a.delta.scale[k] + a.delta.mean[k];
                    REQUIRE(std::isfinite(s[i]));
                    maxAbs = std::max(maxAbs, std::fabs(s[i]));
                }
            }
        }
        MESSAGE("max |s| after 300 free frames: " << maxAbs);
        CHECK(maxAbs < 12.0f);
        // The decoded poses stay valid skeletons.
        a.decompressor.infer(s, y, W, true, precision, 0);
        for (uint32_t w = 0; w < W; ++w) {
            std::array<float, kPoseDim> raw{};
            a.pose.denormalize({y.data() + static_cast<size_t>(w) * kPoseDim, kPoseDim}, raw);
            DecodedPose p;
            decodePose(a.skeleton, raw, p);
            CHECK(p.localPositions[1].y > 0.4f);
            CHECK(p.localPositions[1].y < 1.4f);
        }
    }
    MESSAGE("bake drift metric (RMS after 1 s vs bank): " << a.info.maxStepperDrift);
    CHECK(std::isfinite(a.info.maxStepperDrift));
}

TEST_CASE("Memory: .cynlmm vs raw bank + KNN (10x - 50x)") {
    const auto& fx = test::fixture();
    auto bytes = serializeAsset(*fx.asset);
    REQUIRE(bytes.ok());
    const double asset = static_cast<double>(bytes.value().size());
    const double knn = static_cast<double>(fx.asset->info.knnBytes);
    const double ratio = knn / asset;
    MESSAGE(".cynlmm " << asset / 1024.0 << " KiB, raw bank + KNN " << knn / 1024.0 << " KiB, ratio x" << ratio);
    CHECK(ratio >= 10.0);
    CHECK(ratio <= 50.0);
    CHECK(fx.asset->info.rawBankBytes == fx.db.rawBytes());
}
