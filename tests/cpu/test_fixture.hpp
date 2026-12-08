// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Shared test data: the procedural bank and ONE "tiny" bake (CPU), built lazily on first use.

#pragma once

#include "cynlmm/bake/baker.hpp"
#include "cynlmm/core/asset.hpp"
#include "cynlmm/core/database.hpp"

#include <memory>

namespace cynlmm::test {

struct Fixture {
    MocapDatabase db;
    bake::BakeOutput bake;                  // asset moved out to `asset`
    std::shared_ptr<const LmmAsset> asset;
};

// Aborts the test run (FAIL) when the bake fails.
[[nodiscard]] const Fixture& fixture();
// Procedural bank only (fast, no training).
[[nodiscard]] const MocapDatabase& proceduralBank();

} // namespace cynlmm::test
