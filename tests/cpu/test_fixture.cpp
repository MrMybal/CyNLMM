// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "test_fixture.hpp"

#include "cynlmm/core/procedural.hpp"

#include "doctest/doctest.h"

#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace cynlmm::test {

const MocapDatabase& proceduralBank() {
    static MocapDatabase db = [] {
        auto cfg = bake::BakeConfig::fromPreset(bake::BakePreset::Tiny);
        auto r = generateLocomotionDatabase(cfg.procedural);
        if (!r.ok()) {
            std::fprintf(stderr, "procedural bank failed: %s\n", r.status().message.c_str());
            std::abort();
        }
        return std::move(r.value());
    }();
    return db;
}

const Fixture& fixture() {
    static std::unique_ptr<Fixture> f;
    static std::once_flag once;
    std::call_once(once, [] {
        auto fx = std::make_unique<Fixture>();
        fx->db = proceduralBank();
        auto cfg = bake::BakeConfig::fromPreset(bake::BakePreset::Tiny);
        cfg.backend = bake::BakeBackend::Cpu;
        auto r = bake::bake(fx->db, cfg, "procedural");
        if (!r.ok()) {
            std::fprintf(stderr, "tiny bake failed: %s\n", r.status().message.c_str());
            std::abort();
        }
        fx->bake = std::move(r.value());
        fx->asset = std::make_shared<const LmmAsset>(std::move(fx->bake.asset));
        const auto& i = fx->asset->info;
        std::printf("[fixture] tiny bake %.1f s: AE %.2f deg / %.2f cm, projected %.2f deg / %.2f cm, drift %.3f\n",
                    i.bakeSeconds, fx->bake.autoencoder.meanAngularErrorDeg, fx->bake.autoencoder.meanPositionErrorCm,
                    fx->bake.projected.meanAngularErrorDeg, fx->bake.projected.meanPositionErrorCm, i.maxStepperDrift);
        f = std::move(fx);
    });
    return *f;
}

} // namespace cynlmm::test
