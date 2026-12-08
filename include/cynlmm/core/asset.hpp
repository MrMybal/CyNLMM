// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// .cynlmm asset: everything a runtime session needs, nothing Vulkan.
//
// Binary layout (little-endian, every section 64-byte aligned, mirrors the .cynnl container):
//   header (64 bytes)
//     char     magic[8]        "CYNLMM\0\n"
//     uint32   formatVersion   kCynlmmFormatVersion (readers require equality)
//     uint32   flags           0
//     uint32   sectionCount
//     uint32   headerSize      64
//     uint64   totalFileSize
//     uint32   payloadCrc32    CRC32 of bytes [64, totalFileSize)
//     uint32   headerCrc32     CRC32 of bytes [0, 36)
//     uint8    reserved[24]    0
//   section table (sectionCount x 32 bytes): tag[4], flags, offset (u64), size (u64), crc32, reserved
//   sections:
//     SKEL  skeleton: boneCount, then per bone parent (i32), rest offset (3 f32), name (u32 len + bytes)
//     FEAT  layout constants: feature/latent/pose/state dims, trajectory frames, frame rate, weights
//     NORM  normalisations: features (27), latent (32), pose (128), stepper delta (59)
//     NDEC  Decompressor .cynnl  ([x^, z^] (59) -> y^ (128))
//     NSTP  Stepper .cynnl       ([x^, z^] (59) -> delta^ (59))
//     NPRJ  Projector .cynnl     (query x^ (27) -> [x^, z^] (59))
//     INFO  bake report, UTF-8 "key=value" lines
// CRC32 (IEEE 802.3, cynnl::crc32) protects the header, every section and the whole payload.

#pragma once

#include "cynlmm/core/features.hpp"
#include "cynlmm/core/skeleton.hpp"
#include "cynlmm/core/types.hpp"

#include "cynnl/core/network.hpp"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace cynlmm {

inline constexpr uint32_t kCynlmmFormatVersion = 1u;
inline constexpr uint64_t kCynlmmMaxFileSize = 256ull << 20;

struct BakeInfo {
    std::string preset;
    std::string backend;           // "cpu" / "gpu:<device>"
    std::string source;            // "procedural" / "bvh:<file>"
    uint32_t frameCount = 0;       // frames of the mocap bank
    uint64_t rawBankBytes = 0;     // MocapDatabase::rawBytes() of the bank
    uint64_t knnBytes = 0;         // resident bytes of classic MM (raw bank + KNN structure)
    float bakeSeconds = 0.0f;
    float decompressorLoss = 0.0f;
    float stepperLoss = 0.0f;
    float projectorLoss = 0.0f;
    float meanAngularErrorDeg = 0.0f;  // Decompressor reconstruction vs bank
    float meanPositionErrorCm = 0.0f;  // world joint positions, root-relative
    float maxStepperDrift = 0.0f;      // normalised state drift after a long rollout
};

struct LmmAsset {
    Skeleton skeleton;
    FeatureWeights weights;
    Normalization features; // kFeatureDim
    Normalization latent;   // kLatentDim
    Normalization pose;     // kPoseDim
    Normalization delta;    // kStateDim
    cynnl::CpuNetwork decompressor;
    cynnl::CpuNetwork stepper;
    cynnl::CpuNetwork projector;
    BakeInfo info;

    [[nodiscard]] Status validate() const;
    // Bytes of the serialised asset (what a runtime keeps resident besides its sessions).
    [[nodiscard]] uint64_t parameterCount() const noexcept;
};

[[nodiscard]] Result<std::vector<uint8_t>> serializeAsset(const LmmAsset& asset);
[[nodiscard]] Result<LmmAsset> deserializeAsset(std::span<const uint8_t> bytes);
// Atomic: writes "<path>.tmp" then renames it.
[[nodiscard]] Status saveAsset(const LmmAsset& asset, const std::filesystem::path& path);
[[nodiscard]] Result<LmmAsset> loadAsset(const std::filesystem::path& path);

// The network configurations a valid asset uses (topology checks).
[[nodiscard]] bool isDecompressorConfig(const cynnl::NetworkConfig& c) noexcept;
[[nodiscard]] bool isStepperConfig(const cynnl::NetworkConfig& c) noexcept;
[[nodiscard]] bool isProjectorConfig(const cynnl::NetworkConfig& c) noexcept;

} // namespace cynlmm
