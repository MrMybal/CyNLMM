// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Light BVH (Biovision Hierarchy) reader / writer, written from the public format description.
//
//   parseBvh()            : text -> BvhClip (any hierarchy, any channel order, any frame time)
//   importBvhToDatabase() : BvhClip -> MocapDatabase on the neutral 21-bone skeleton
//                           (joints matched by name with common aliases and prefixes such as
//                           "mixamorig:"; joints in between are folded into their mapped child; rest
//                           directions are aligned (T-pose / A-pose), resampled to 60 Hz; the
//                           simulation bone is derived from the hips (ground projection + facing,
//                           optional smoothing); foot contacts from ankle height and speed)
//   exportBvh()           : one clip of a MocapDatabase -> BVH text (hips root, ZXY rotations)

#pragma once

#include "cynlmm/core/database.hpp"
#include "cynlmm/core/types.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace cynlmm {

enum class BvhChannel : uint8_t { Xposition, Yposition, Zposition, Xrotation, Yrotation, Zrotation };

struct BvhJoint {
    std::string name;
    int32_t parent = -1;
    Vec3 offset{};
    std::vector<BvhChannel> channels;
    uint32_t channelOffset = 0; // first value of this joint in a frame
    bool hasEndSite = false;
    Vec3 endSite{};
};

struct BvhClip {
    std::vector<BvhJoint> joints; // parents precede children
    uint32_t frameCount = 0;
    float frameTime = 1.0f / 60.0f;
    uint32_t channelCount = 0;
    std::vector<float> values;    // [frame][channelCount] (degrees for rotations)

    // Local transforms of a frame (positions include the offset; channel positions replace it).
    void frameTransforms(uint32_t frame, std::span<Vec3> localPos, std::span<Quat> localRot) const noexcept;
};

[[nodiscard]] Result<BvhClip> parseBvh(std::string_view text);
[[nodiscard]] Result<BvhClip> loadBvhFile(const std::filesystem::path& path);

struct BvhImportOptions {
    float unitScale = 1.0f;           // BVH units -> metres (0.01 for centimetres)
    bool zUp = false;                 // the BVH is Z-up (converted to Y-up)
    uint32_t rootSmoothingFrames = 0; // moving-average window of the derived simulation bone
    float contactHeight = 0.09f;      // ankle height (m) above the clip's lowest ankle for a contact
    float contactSpeed = 0.35f;       // ankle horizontal speed (m/s) below which a foot is planted
    std::string clipName = "bvh";
};

[[nodiscard]] Result<MocapDatabase> importBvhToDatabase(const BvhClip& bvh, const BvhImportOptions& options = {});

// Exports the clip [start, start + count) of a neutral-skeleton database.
[[nodiscard]] Result<std::string> exportBvh(const MocapDatabase& db, uint32_t start, uint32_t count);

// Euler helpers of the ZXY order (degrees) used by exportBvh.
[[nodiscard]] Vec3 quatToEulerZXYDegrees(const Quat& q) noexcept; // returns (x, y, z) angles
[[nodiscard]] Quat eulerZXYDegreesToQuat(const Vec3& xyz) noexcept;

} // namespace cynlmm
