// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/cpu_session.hpp"

#include "cynlmm/core/skeleton.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cynlmm {

namespace {

struct Character {
    ControllerState sim{};
    DesiredMotion desired{};
    DesiredMotion lastDesired{};
    std::optional<TrajectoryQuery> trajectoryOverride;
    Vec3 rootPos{};
    float rootYaw = 0.0f;
    PoseInertializer inert;
    PoseVectorInertializer vinert;
    FootLocker feet;
    bool forceSearch = false;
    DecodedPose decoded{};
    std::array<Vec3, kBoneCount> lp{}, wp{};
    std::array<Quat, kBoneCount> lr{}, wr{};
};

// Shared with shaders/public/cynlmm.slang (cynlmmIntegrateRoot / cynlmmAdjustRoot).
void integrateRoot(Vec3& pos, float& yaw, const Vec3& velLocal, float angVel, float dt) noexcept {
    pos += rotate(quatFromYaw(yaw), Vec3{velLocal.x, 0.0f, velLocal.z}) * dt;
    pos.y = 0.0f;
    yaw = wrapAngle(yaw + angVel * dt);
}

void adjustRoot(Vec3& pos, float& yaw, ControllerState& sim, float maxDrift, float halflife, float dt) noexcept {
    Vec3 d = sim.position - pos;
    d.y = 0.0f;
    const float l = length(d);
    if (l > maxDrift && l > 0.0f) {
        sim.position = pos + d * (maxDrift / l);
    }
    const float a = 1.0f - std::exp(-kLn2 * dt / std::max(halflife, 1e-4f));
    pos += (sim.position - pos) * a;
    pos.y = 0.0f;
    yaw = wrapAngle(yaw + wrapAngle(sim.yaw - yaw) * a);
}

class WorkspacePool {
public:
    Status prepare(const cynnl::CpuNetwork& net, uint32_t maxBatch) {
        const uint32_t want = std::max(1u, cynnl::threadCount());
        if (ws_.size() == want && maxBatch_ == maxBatch) {
            return Status::success();
        }
        ws_.clear();
        for (uint32_t i = 0; i < want; ++i) {
            auto w = cynnl::CpuInferWorkspace::create(net, maxBatch);
            if (!w.ok()) {
                return w.status();
            }
            ws_.push_back(std::move(w).value());
        }
        maxBatch_ = maxBatch;
        return Status::success();
    }

    // Splits the batch over the parallel executor, one workspace per chunk.
    Status infer(const cynnl::CpuNetwork& net, const float* in, float* out, uint32_t n,
                 cynnl::CpuPrecisionMode mode) {
        if (n == 0) {
            return Status::success();
        }
        const uint32_t inD = net.inputDim(), outD = net.outputDim();
        const uint32_t workers = std::min<uint32_t>(cynnl::parallelWorkerCount(n, 4u), static_cast<uint32_t>(ws_.size()));
        std::vector<Status>& errs = errs_;
        errs.assign(std::max(1u, workers), Status::success());
        cynnl::parallelForWorkers(n, std::max(1u, workers), [&](uint32_t b, uint32_t e, uint32_t w) {
            errs[w] = net.infer({in + static_cast<size_t>(b) * inD, static_cast<size_t>(e - b) * inD},
                                {out + static_cast<size_t>(b) * outD, static_cast<size_t>(e - b) * outD}, e - b, ws_[w],
                                true, 0, mode);
        });
        for (const auto& st : errs) {
            if (!st.ok()) {
                return st;
            }
        }
        return Status::success();
    }

private:
    std::vector<cynnl::CpuInferWorkspace> ws_;
    std::vector<Status> errs_;
    uint32_t maxBatch_ = 0;
};

} // namespace

struct CpuLmmSession::Impl {
    std::shared_ptr<const LmmAsset> asset;
    CpuSessionDesc desc;
    SessionStats stats;
    uint32_t count = 0;
    float accumulator = 0.0f;
    std::vector<Character> chars;
    std::vector<float> states, deltas, yRaw, yNew, projIn, projOut;
    std::vector<uint32_t> due;
    std::vector<int32_t> dueSlot;
    WorkspacePool wsStep, wsProj, wsDec;

    [[nodiscard]] Status prepareWorkspaces() {
        const uint32_t m = desc.maxCharacters;
        if (auto st = wsStep.prepare(asset->stepper, m); !st.ok()) return st;
        if (auto st = wsProj.prepare(asset->projector, m); !st.ok()) return st;
        return wsDec.prepare(asset->decompressor, m);
    }

    [[nodiscard]] float* stateOf(uint32_t i) { return states.data() + static_cast<size_t>(i) * kStateDim; }

    // Projector query of a character (raw features of its current state + desired trajectory).
    void buildQuery(uint32_t i, float* outNorm) const {
        const Character& c = chars[i];
        const float* s = states.data() + static_cast<size_t>(i) * kStateDim;
        float raw[kFeatureDim];
        asset->features.denormalize({s, kFeatureDim}, raw);
        const TrajectoryQuery q = c.trajectoryOverride
                                      ? *c.trajectoryOverride
                                      : predictTrajectory(c.sim, c.desired, desc.trajectory, c.rootPos, c.rootYaw);
        writeTrajectoryFeatures(q, raw);
        asset->features.normalize(raw, {outNorm, kFeatureDim});
    }

    [[nodiscard]] Status initCharacter(uint32_t i, const Vec3& position, float yaw) {
        Character& c = chars[i];
        c = Character{};
        c.inert.setSettings(desc.inertialization);
        c.rootPos = Vec3{position.x, 0.0f, position.z};
        c.rootYaw = wrapAngle(yaw);
        c.sim.position = c.rootPos;
        c.sim.yaw = c.rootYaw;
        c.desired.facingYaw = c.rootYaw;
        c.lastDesired = c.desired;
        // Idle query from the mean pose features.
        float* s = stateOf(i);
        std::fill(s, s + kStateDim, 0.0f);
        float q[kFeatureDim];
        buildQuery(i, q);
        if (auto st = asset->projector.infer(q, {s, kStateDim}, 1u, wsProjSingle(), true, 0, desc.precision); !st.ok()) {
            return st;
        }
        float yn[kPoseDim];
        if (auto st = asset->decompressor.infer({s, kStateDim}, yn, 1u, wsDecSingle(), true, 0, desc.precision); !st.ok()) {
            return st;
        }
        float* y = yRaw.data() + static_cast<size_t>(i) * kPoseDim;
        asset->pose.denormalize(yn, {y, kPoseDim});
        finishPose(i, {y, kPoseDim}, 0.0f, false);
        return Status::success();
    }

    cynnl::CpuInferWorkspace singleProj, singleDec;
    cynnl::CpuInferWorkspace& wsProjSingle() { return singleProj; }
    cynnl::CpuInferWorkspace& wsDecSingle() { return singleDec; }

    // Pose output of one character from its (raw) Decompressor output after the transition.
    void finishPose(uint32_t i, std::span<const float> yIn, float dt, bool advanceRoot) {
        Character& c = chars[i];
        const Skeleton& skel = asset->skeleton;
        float y[kPoseDim];
        std::copy(yIn.begin(), yIn.end(), y);
        if (desc.gpuParityMode || desc.inertialization.mode == InertializationMode::PoseSpaceExponential) {
            c.vinert.update(y, exponentialDecayFactor(desc.inertialization.halflife, dt));
            decodePose(skel, y, c.decoded);
        } else {
            decodePose(skel, y, c.decoded);
            c.inert.update(c.decoded, dt);
        }
        if (advanceRoot) {
            integrateRoot(c.rootPos, c.rootYaw, c.decoded.rootVelocity, c.decoded.rootAngularVelocity, dt);
            if (desc.rootMode == RootMode::SimulationAdjusted) {
                adjustRoot(c.rootPos, c.rootYaw, c.sim, desc.maxSimulationDrift, desc.rootAdjustHalflife, dt);
            }
        }
        for (uint32_t b = 0; b < kBoneCount; ++b) {
            c.lp[b] = c.decoded.localPositions[b];
            c.lr[b] = c.decoded.localRotations[b];
        }
        c.lp[BoneRoot] = c.rootPos;
        c.lr[BoneRoot] = quatFromYaw(c.rootYaw);
        forwardKinematics(skel, c.lp, c.lr, c.wp, c.wr);
        if (!desc.gpuParityMode && desc.footLock.enabled) {
            if (advanceRoot) {
                c.feet.apply(skel, desc.footLock, c.decoded.contacts, c.lp, c.lr, c.wp, c.wr, dt);
            } else {
                c.feet.reset();
            }
        }
    }

    [[nodiscard]] Status tick() {
        const uint32_t n = count;
        const float dt = kFrameDt;
        if (n == 0) {
            ++stats.ticks;
            return Status::success();
        }
        // 1. Stepper.
        if (auto st = wsStep.infer(asset->stepper, states.data(), deltas.data(), n, desc.precision); !st.ok()) {
            return st;
        }
        const auto& dm = asset->delta.mean;
        const auto& ds = asset->delta.scale;
        for (uint32_t i = 0; i < n; ++i) {
            float* s = stateOf(i);
            const float* d = deltas.data() + static_cast<size_t>(i) * kStateDim;
            for (uint32_t k = 0; k < kStateDim; ++k) {
                s[k] += d[k] * ds[k] + dm[k];
            }
        }
        // 2. Controller and 3. search set.
        due.clear();
        const uint32_t interval = desc.searchIntervalFrames;
        for (uint32_t i = 0; i < n; ++i) {
            Character& c = chars[i];
            controllerUpdate(c.sim, c.desired, desc.trajectory, dt);
            bool isDue = interval > 0 && (i % interval) == static_cast<uint32_t>(stats.ticks % interval);
            if (!desc.gpuParityMode && c.forceSearch) {
                ++stats.forcedSearches;
                isDue = true;
            }
            c.forceSearch = false;
            dueSlot[i] = -1;
            if (isDue) {
                dueSlot[i] = static_cast<int32_t>(due.size());
                due.push_back(i);
            }
        }
        const uint32_t m = static_cast<uint32_t>(due.size());
        stats.searches += m;
        for (uint32_t j = 0; j < m; ++j) {
            buildQuery(due[j], projIn.data() + static_cast<size_t>(j) * kFeatureDim);
        }
        if (auto st = wsProj.infer(asset->projector, projIn.data(), projOut.data(), m, desc.precision); !st.ok()) {
            return st;
        }
        // 4. Decompress current states and re-matched states.
        if (auto st = wsDec.infer(asset->decompressor, states.data(), yRaw.data(), n, desc.precision); !st.ok()) {
            return st;
        }
        if (auto st = wsDec.infer(asset->decompressor, projOut.data(), yNew.data(), m, desc.precision); !st.ok()) {
            return st;
        }
        // 5-6. Transition, pose, root, FK, foot locking (per character, parallel).
        std::vector<float>& yr = yRaw;
        cynnl::parallelFor(n, [&](uint32_t b, uint32_t e, uint32_t) {
            for (uint32_t i = b; i < e; ++i) {
                Character& c = chars[i];
                float* y = yr.data() + static_cast<size_t>(i) * kPoseDim;
                float ys[kPoseDim];
                asset->pose.denormalize({y, kPoseDim}, ys);
                if (dueSlot[i] >= 0) {
                    const size_t j = static_cast<size_t>(dueSlot[i]);
                    float yd[kPoseDim];
                    asset->pose.denormalize({yNew.data() + j * kPoseDim, kPoseDim}, yd);
                    if (desc.gpuParityMode || desc.inertialization.mode == InertializationMode::PoseSpaceExponential) {
                        c.vinert.transition(ys, yd);
                    } else {
                        DecodedPose src, dst;
                        decodePose(asset->skeleton, ys, src);
                        decodePose(asset->skeleton, yd, dst);
                        c.inert.transition(src, dst);
                    }
                    std::copy(projOut.data() + j * kStateDim, projOut.data() + (j + 1) * kStateDim, stateOf(i));
                    std::copy(yd, yd + kPoseDim, ys);
                }
                std::copy(ys, ys + kPoseDim, y); // keep the raw (pre-inertialisation) pose
                finishPose(i, {ys, kPoseDim}, dt, true);
            }
        }, 4u);
        ++stats.ticks;
        return Status::success();
    }
};

CpuLmmSession::CpuLmmSession() = default;
CpuLmmSession::~CpuLmmSession() = default;
CpuLmmSession::CpuLmmSession(CpuLmmSession&&) noexcept = default;
CpuLmmSession& CpuLmmSession::operator=(CpuLmmSession&&) noexcept = default;

Result<CpuLmmSession> CpuLmmSession::create(std::shared_ptr<const LmmAsset> asset, const CpuSessionDesc& desc) {
    if (!asset) {
        return Status::error(StatusCode::InvalidArgument, "CpuLmmSession: null asset");
    }
    if (auto st = asset->validate(); !st.ok()) {
        return st;
    }
    if (desc.maxCharacters == 0 || desc.maxCharacters > (1u << 20)) {
        return Status::error(StatusCode::InvalidArgument, "CpuLmmSession: maxCharacters must be in [1, 2^20]");
    }
    if (!(desc.inertialization.halflife > 0.0f) || !(desc.rootAdjustHalflife > 0.0f) || !(desc.maxSimulationDrift > 0.0f)) {
        return Status::error(StatusCode::InvalidArgument, "CpuLmmSession: half-lives and drift must be > 0");
    }
    CpuLmmSession s;
    s.impl_ = std::make_unique<Impl>();
    Impl& im = *s.impl_;
    im.asset = std::move(asset);
    im.desc = desc;
    const size_t m = desc.maxCharacters;
    im.chars.resize(m);
    im.states.assign(m * kStateDim, 0.0f);
    im.deltas.assign(m * kStateDim, 0.0f);
    im.yRaw.assign(m * kPoseDim, 0.0f);
    im.yNew.assign(m * kPoseDim, 0.0f);
    im.projIn.assign(m * kFeatureDim, 0.0f);
    im.projOut.assign(m * kStateDim, 0.0f);
    im.dueSlot.assign(m, -1);
    im.due.reserve(m);
    if (auto st = im.prepareWorkspaces(); !st.ok()) {
        return st;
    }
    auto wp = cynnl::CpuInferWorkspace::create(im.asset->projector, 1u);
    auto wd = cynnl::CpuInferWorkspace::create(im.asset->decompressor, 1u);
    if (!wp.ok() || !wd.ok()) {
        return Status::error(StatusCode::OutOfRange, "CpuLmmSession: cannot create inference workspaces");
    }
    im.singleProj = std::move(wp).value();
    im.singleDec = std::move(wd).value();
    return s;
}

Result<uint32_t> CpuLmmSession::addCharacter(const Vec3& position, float yaw) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "CpuLmmSession: empty session");
    }
    if (impl_->count >= impl_->desc.maxCharacters) {
        return Status::error(StatusCode::OutOfRange, "CpuLmmSession: maxCharacters reached");
    }
    const uint32_t id = impl_->count;
    if (auto st = impl_->initCharacter(id, position, yaw); !st.ok()) {
        return st;
    }
    ++impl_->count;
    return id;
}

Status CpuLmmSession::resetCharacter(uint32_t id, const Vec3& position, float yaw) {
    if (!impl_ || id >= impl_->count) {
        return Status::error(StatusCode::OutOfRange, "CpuLmmSession: invalid character id");
    }
    return impl_->initCharacter(id, position, yaw);
}

Status CpuLmmSession::setDesiredMotion(uint32_t id, const DesiredMotion& motion) {
    if (!impl_ || id >= impl_->count) {
        return Status::error(StatusCode::OutOfRange, "CpuLmmSession: invalid character id");
    }
    if (!std::isfinite(motion.velocity.x) || !std::isfinite(motion.velocity.z) || !std::isfinite(motion.facingYaw)) {
        return Status::error(StatusCode::InvalidArgument, "CpuLmmSession: non-finite desired motion");
    }
    Character& c = impl_->chars[id];
    c.desired = motion;
    c.desired.velocity.y = 0.0f;
    c.desired.facingYaw = wrapAngle(motion.facingYaw);
    const auto& d = impl_->desc;
    if (d.forceSearchOnInputChange && !d.gpuParityMode) {
        const Vec3 dv = c.desired.velocity - c.lastDesired.velocity;
        if (length(dv) > d.velocityChangeThreshold ||
            std::fabs(wrapAngle(c.desired.facingYaw - c.lastDesired.facingYaw)) > d.facingChangeThreshold) {
            c.forceSearch = true;
            c.lastDesired = c.desired;
        }
    } else {
        c.lastDesired = c.desired;
    }
    return Status::success();
}

Status CpuLmmSession::setTrajectoryOverride(uint32_t id, const std::optional<TrajectoryQuery>& trajectory) {
    if (!impl_ || id >= impl_->count) {
        return Status::error(StatusCode::OutOfRange, "CpuLmmSession: invalid character id");
    }
    impl_->chars[id].trajectoryOverride = trajectory;
    return Status::success();
}

Status CpuLmmSession::requestSearch(uint32_t id) {
    if (!impl_ || id >= impl_->count) {
        return Status::error(StatusCode::OutOfRange, "CpuLmmSession: invalid character id");
    }
    impl_->chars[id].forceSearch = true;
    return Status::success();
}

Status CpuLmmSession::update(float dt) {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "CpuLmmSession: empty session");
    }
    if (!std::isfinite(dt) || dt < 0.0f || dt > 1.0f) {
        return Status::error(StatusCode::InvalidArgument, "CpuLmmSession: dt must be in [0, 1] s");
    }
    if (auto st = impl_->prepareWorkspaces(); !st.ok()) {
        return st;
    }
    impl_->accumulator += dt;
    while (impl_->accumulator >= kFrameDt * 0.999f) {
        impl_->accumulator -= kFrameDt;
        try {
            if (auto st = impl_->tick(); !st.ok()) {
                return st;
            }
        } catch (const std::exception& e) {
            return Status::error(StatusCode::OutOfRange, std::string("CpuLmmSession: ") + e.what());
        }
    }
    impl_->accumulator = std::max(impl_->accumulator, 0.0f);
    return Status::success();
}

Status CpuLmmSession::tick() {
    if (!impl_) {
        return Status::error(StatusCode::InvalidArgument, "CpuLmmSession: empty session");
    }
    if (auto st = impl_->prepareWorkspaces(); !st.ok()) {
        return st;
    }
    try {
        return impl_->tick();
    } catch (const std::exception& e) {
        return Status::error(StatusCode::OutOfRange, std::string("CpuLmmSession: ") + e.what());
    }
}

uint32_t CpuLmmSession::characterCount() const noexcept { return impl_ ? impl_->count : 0u; }

CharacterPoseView CpuLmmSession::pose(uint32_t id) const {
    CharacterPoseView v;
    if (!impl_ || id >= impl_->count) {
        return v;
    }
    const Character& c = impl_->chars[id];
    v.rootPosition = c.rootPos;
    v.rootRotation = quatFromYaw(c.rootYaw);
    v.localPositions = c.lp;
    v.localRotations = c.lr;
    v.worldPositions = c.wp;
    v.worldRotations = c.wr;
    v.contacts = c.decoded.contacts;
    v.footLocked = {c.feet.locked(0), c.feet.locked(1)};
    v.rootVelocity = c.decoded.rootVelocity;
    v.rootAngularVelocity = c.decoded.rootAngularVelocity;
    return v;
}

const ControllerState& CpuLmmSession::simulation(uint32_t id) const { return impl_->chars.at(id).sim; }

std::span<const float> CpuLmmSession::state(uint32_t id) const {
    return {impl_->states.data() + static_cast<size_t>(id) * kStateDim, kStateDim};
}

std::span<const float> CpuLmmSession::rawPose(uint32_t id) const {
    return {impl_->yRaw.data() + static_cast<size_t>(id) * kPoseDim, kPoseDim};
}

void CpuLmmSession::writeWorldMatrices(uint32_t id, std::span<float> out) const {
    if (!impl_ || id >= impl_->count || out.size() < static_cast<size_t>(kBoneCount) * 12u) {
        return;
    }
    const Character& c = impl_->chars[id];
    for (uint32_t b = 0; b < kBoneCount; ++b) {
        const Mat3 m = quatToMat3(c.wr[b]);
        float* o = out.data() + static_cast<size_t>(b) * 12u;
        const float t[3] = {c.wp[b].x, c.wp[b].y, c.wp[b].z};
        for (int r = 0; r < 3; ++r) {
            o[r * 4 + 0] = m.m[r][0];
            o[r * 4 + 1] = m.m[r][1];
            o[r * 4 + 2] = m.m[r][2];
            o[r * 4 + 3] = t[r];
        }
    }
}

const SessionStats& CpuLmmSession::stats() const noexcept { return impl_->stats; }
const CpuSessionDesc& CpuLmmSession::desc() const noexcept { return impl_->desc; }
const LmmAsset& CpuLmmSession::asset() const noexcept { return *impl_->asset; }

} // namespace cynlmm
