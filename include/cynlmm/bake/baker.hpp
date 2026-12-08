// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// Offline baker: mocap bank -> .cynlmm (Learned Motion Matching, Holden et al. 2020), CyNNL 0.4 only.
//
//   1. Features x (27) and poses y (128) of every frame; matching-space normalisation.
//   2. Decompressor as the decoder of an autoencoder: Compressor(y) -> z (32, regularised: L2 +
//      temporal smoothness), Decompressor([x, z]) -> y; trained jointly (input gradients flow from
//      the Decompressor into the Compressor). The Compressor is a training-only pair of block
//      encoders (CyNNL inputs are <= 64 wide). The latent normalisation is then folded exactly
//      into the Decompressor's first layer.
//   3. Stepper: single-step pre-training on (s_t -> s_{t+1} - s_t), then a multi-step rollout loss
//      over `rolloutFrames` (8-16) frames, back-propagated through time, so long loops do not drift.
//   4. Projector: pairs (noisy query -> exact KNN match [x, z]) from the classic motion matcher.
//   5. Evaluation (reconstruction error in degrees / cm, rollout drift) written in BakeInfo.
//
// Backends: Cpu runs everything on cynnl::core. Gpu (cynlmm::vk + cynnl::vk) runs the supervised
// stages (Decompressor refinement, Stepper pre-training, Projector) as VkNetwork training on the
// device; the stages that need input gradients (autoencoder, rollout) stay on the CPU. Auto picks
// Gpu when a Vulkan device is available.

#pragma once

#include "cynlmm/core/asset.hpp"
#include "cynlmm/core/database.hpp"
#include "cynlmm/core/features.hpp"
#include "cynlmm/core/procedural.hpp"
#include "cynlmm/core/types.hpp"

#include <functional>
#include <string>
#include <vector>

namespace cynlmm::bake {

enum class BakeBackend : uint8_t { Auto = 0, Cpu = 1, Gpu = 2 };
enum class BakePreset : uint8_t { Tiny = 0, Balanced = 1 };

[[nodiscard]] const char* backendName(BakeBackend b) noexcept;
[[nodiscard]] const char* presetName(BakePreset p) noexcept;

struct NetworkShape {
    uint32_t hiddenWidth = 64;  // multiple of 16 in [16, 128]
    uint32_t hiddenLayers = 2;  // [1, 6]
};

struct BakeConfig {
    BakePreset preset = BakePreset::Balanced;
    BakeBackend backend = BakeBackend::Auto;
    std::string gpuDevice;          // substring of the Vulkan device name (empty = best)

    NetworkShape compressor{128, 2};
    NetworkShape decompressor{128, 3};
    NetworkShape stepper{128, 2};
    NetworkShape projector{128, 3};

    uint32_t autoencoderIterations = 12000;
    uint32_t autoencoderBatch = 512;     // frames (pairs of consecutive frames)
    uint32_t decompressorRefineIterations = 3000;
    uint32_t stepperPretrainIterations = 6000;
    uint32_t stepperRolloutIterations = 2500;
    uint32_t rolloutFrames = 16;         // 8..16
    uint32_t rolloutBatch = 128;         // windows
    float rolloutStartNoise = 0.15f;     // normalised-state noise on half of the rollout starts
    uint32_t rolloutWarmupFrames = 48;   // max free Stepper frames before a push-forward window
    uint32_t projectorPairs = 120000;
    uint32_t projectorIterations = 10000;
    uint32_t supervisedBatch = 512;
    float learningRate = 1e-3f;
    float finalLearningRate = 1e-4f;
    float latentL2 = 0.01f;
    float latentSmoothness = 0.1f;
    uint64_t seed = 1234;
    FeatureWeights weights{};

    ProceduralOptions procedural{};      // bank used by bakeProcedural()
    std::function<void(const std::string&)> log; // progress (optional)

    [[nodiscard]] static BakeConfig fromPreset(BakePreset preset);
};

struct ReconstructionReport {
    float meanAngularErrorDeg = 0.0f;  // mean over frames and bones 1..20 (local rotations)
    float p95AngularErrorDeg = 0.0f;
    float meanPositionErrorCm = 0.0f;  // root-relative world joint positions
    float maxPositionErrorCm = 0.0f;
    float contactAccuracy = 0.0f;      // predicted contact (> 0.5) == ground truth
    float rootVelocityErrorMs = 0.0f;  // m/s
};

struct BakeOutput {
    LmmAsset asset;
    FeatureDatabase features;          // raw x / y of the bank
    std::vector<float> latents;        // normalised z^ of every frame (kLatentDim each)
    ReconstructionReport autoencoder;  // Decompressor(x, Compressor(y)) vs bank
    ReconstructionReport projected;    // Decompressor(Projector(x)) vs bank
    std::string backendUsed;
};

[[nodiscard]] Result<BakeOutput> bake(const MocapDatabase& db, const BakeConfig& config, const std::string& source = "database");
[[nodiscard]] Result<BakeOutput> bakeProcedural(const BakeConfig& config);

// Decodes normalised states s = [x^, z^] with the asset's Decompressor and compares with the bank
// frames `frames` (ground truth from `db`).
[[nodiscard]] ReconstructionReport evaluateReconstruction(const LmmAsset& asset, const MocapDatabase& db,
                                                          std::span<const float> states, std::span<const uint32_t> frames);

} // namespace cynlmm::bake
