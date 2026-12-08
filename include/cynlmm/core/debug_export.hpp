// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Optional debug exports: skeletons as Wavefront .obj polylines (one object per frame, bones as
// line segments) and trajectories / metrics as .csv.

#pragma once

#include "cynlmm/core/math.hpp"
#include "cynlmm/core/skeleton.hpp"
#include "cynlmm/core/types.hpp"

#include <array>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace cynlmm {

using WorldPose = std::array<Vec3, kBoneCount>;

[[nodiscard]] Status exportSkeletonObj(const Skeleton& skel, std::span<const WorldPose> frames,
                                       const std::filesystem::path& path);

// rows: [rowCount][header.size()] values.
[[nodiscard]] Status exportCsv(const std::filesystem::path& path, std::span<const std::string> header,
                               std::span<const float> rows);

} // namespace cynlmm
