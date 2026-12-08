// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// CpuLmmSession: the main runtime path. Learned Motion Matching for 1..N characters on the CPU
// (cynnl::core), with bone transforms available at once for gameplay, IK and physics.
//
// One 60 Hz tick, for every character (batched over characters, in this order — the GPU crowd
// path, VkLmmSession, runs exactly the same steps):
//   1. Stepper      s <- s + denorm(Stepper(s))                       (advance in latent space)
//   2. Controller   spring simulation towards the desired velocity / facing
//   3. Search       characters due this tick (staggered: i % interval == tick % interval, plus
//                   forced searches on abrupt input changes) build a query = current features with
//                   the predicted trajectory; s_new = Projector(query)  (replaces the KNN search)
//   4. Decompress   y = Decompressor(s) (and y_new = Decompressor(s_new) for re-matched characters)
//   5. Transition   re-matched characters jump to s_new; the jump goes to the inertialiser
//   6. Pose         inertialisation, root motion integration (+ adjustment towards the simulation),
//                   forward kinematics, foot locking (two-bone IK on contacts)
//
// Threads: batched inference and per-character work run through cynnl::parallelFor, i.e. on the
// host's IParallelExecutor when one is installed (cynnl::setParallelExecutor), else on CyNNL's pool.
// A session is not thread-safe; several sessions may run concurrently on different threads.

#pragma once

#include "cynlmm/core/asset.hpp"
#include "cynlmm/core/features.hpp"
#include "cynlmm/core/foot_lock.hpp"
#include "cynlmm/core/inertialization.hpp"
#include "cynlmm/core/trajectory.hpp"
#include "cynlmm/core/types.hpp"

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace cynlmm {

enum class RootMode : uint8_t {
    AnimationDriven = 0,    // pure root motion of the animation
    SimulationAdjusted = 1, // root motion pulled towards the spring simulation (default)
};

struct CpuSessionDesc {
    uint32_t maxCharacters = 64;
    // Projector search every N ticks per character (staggered); 0 = never (pure Stepper rollout).
    uint32_t searchIntervalFrames = 10;
    // Forced search when the desired velocity or facing changes abruptly (not in parity mode).
    bool forceSearchOnInputChange = true;
    float velocityChangeThreshold = 0.75f; // m/s
    float facingChangeThreshold = 0.6f;    // rad
    InertializationSettings inertialization{};
    FootLockSettings footLock{};
    TrajectorySettings trajectory{};
    RootMode rootMode = RootMode::SimulationAdjusted;
    float rootAdjustHalflife = 0.20f; // seconds
    float maxSimulationDrift = 0.40f; // metres: the simulation is clamped around the character
    cynnl::CpuPrecisionMode precision = cynnl::CpuPrecisionMode::Fp32;
    // GPU crowd parity: pose-space exponential inertialisation, no foot locking, no forced search,
    // exactly the arithmetic of VkLmmSession (pair it with CpuPrecisionMode::Fp16Emulated).
    bool gpuParityMode = false;
};

struct CharacterPoseView {
    Vec3 rootPosition{};
    Quat rootRotation{};
    std::span<const Vec3> localPositions;  // kBoneCount (bone 0 = world root transform)
    std::span<const Quat> localRotations;
    std::span<const Vec3> worldPositions;
    std::span<const Quat> worldRotations;
    std::array<float, 2> contacts{};
    std::array<bool, 2> footLocked{};
    Vec3 rootVelocity{};       // root frame
    float rootAngularVelocity = 0.0f;
};

struct SessionStats {
    uint64_t ticks = 0;
    uint64_t searches = 0;
    uint64_t forcedSearches = 0;
};

class CpuLmmSession {
public:
    CpuLmmSession();
    ~CpuLmmSession();
    CpuLmmSession(CpuLmmSession&&) noexcept;
    CpuLmmSession& operator=(CpuLmmSession&&) noexcept;
    CpuLmmSession(const CpuLmmSession&) = delete;
    CpuLmmSession& operator=(const CpuLmmSession&) = delete;

    [[nodiscard]] static Result<CpuLmmSession> create(std::shared_ptr<const LmmAsset> asset,
                                                      const CpuSessionDesc& desc = {});

    // Adds a character standing at `position` (y ignored) facing `yaw`; returns its id.
    [[nodiscard]] Result<uint32_t> addCharacter(const Vec3& position = {}, float yaw = 0.0f);
    // Teleports a character and re-initialises its motion state (idle).
    [[nodiscard]] Status resetCharacter(uint32_t id, const Vec3& position, float yaw);

    // Desired planar velocity (world) and facing, typically from a gamepad. Persistent.
    [[nodiscard]] Status setDesiredMotion(uint32_t id, const DesiredMotion& motion);
    // Optional: bypass the spring controller and give the query trajectory directly (root frame).
    [[nodiscard]] Status setTrajectoryOverride(uint32_t id, const std::optional<TrajectoryQuery>& trajectory);
    // Requests a Projector search for a character at its next tick.
    [[nodiscard]] Status requestSearch(uint32_t id);

    // Advances by dt seconds in fixed 60 Hz ticks (the remainder is carried to the next call).
    [[nodiscard]] Status update(float dt);
    // Exactly one 60 Hz tick.
    [[nodiscard]] Status tick();

    [[nodiscard]] uint32_t characterCount() const noexcept;
    [[nodiscard]] CharacterPoseView pose(uint32_t id) const;
    [[nodiscard]] const ControllerState& simulation(uint32_t id) const;
    // Normalised motion state s = [x^, z^] (kStateDim) of a character.
    [[nodiscard]] std::span<const float> state(uint32_t id) const;
    // Current Decompressor output (raw, before inertialisation) of a character.
    [[nodiscard]] std::span<const float> rawPose(uint32_t id) const;
    // World matrices for skinning: 3x4 row-major per bone (12 floats), kBoneCount per character.
    void writeWorldMatrices(uint32_t id, std::span<float> out3x4) const;

    [[nodiscard]] const SessionStats& stats() const noexcept;
    [[nodiscard]] const CpuSessionDesc& desc() const noexcept;
    [[nodiscard]] const LmmAsset& asset() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cynlmm
