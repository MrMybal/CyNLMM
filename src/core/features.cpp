// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/features.hpp"

#include <algorithm>
#include <cmath>

namespace cynlmm {

void Normalization::normalize(std::span<const float> raw, std::span<float> out) const noexcept {
    const size_t d = mean.size();
    for (size_t i = 0; i < d; ++i) {
        out[i] = (raw[i] - mean[i]) / scale[i];
    }
}

void Normalization::denormalize(std::span<const float> norm, std::span<float> out) const noexcept {
    const size_t d = mean.size();
    for (size_t i = 0; i < d; ++i) {
        out[i] = norm[i] * scale[i] + mean[i];
    }
}

bool Normalization::valid(uint32_t expectedDim) const noexcept {
    if (mean.size() != expectedDim || scale.size() != expectedDim) {
        return false;
    }
    for (uint32_t i = 0; i < expectedDim; ++i) {
        if (!std::isfinite(mean[i]) || !std::isfinite(scale[i]) || !(scale[i] > 0.0f)) {
            return false;
        }
    }
    return true;
}

Normalization computeNormalization(std::span<const float> data, uint32_t count, uint32_t dim, float scaleFloor) {
    Normalization n;
    n.mean.assign(dim, 0.0f);
    n.scale.assign(dim, 1.0f);
    if (count == 0) {
        return n;
    }
    std::vector<double> sum(dim, 0.0), sq(dim, 0.0);
    for (uint32_t i = 0; i < count; ++i) {
        const float* r = data.data() + static_cast<size_t>(i) * dim;
        for (uint32_t d = 0; d < dim; ++d) {
            sum[d] += r[d];
        }
    }
    for (uint32_t d = 0; d < dim; ++d) {
        sum[d] /= count;
    }
    for (uint32_t i = 0; i < count; ++i) {
        const float* r = data.data() + static_cast<size_t>(i) * dim;
        for (uint32_t d = 0; d < dim; ++d) {
            const double v = r[d] - sum[d];
            sq[d] += v * v;
        }
    }
    for (uint32_t d = 0; d < dim; ++d) {
        n.mean[d] = static_cast<float>(sum[d]);
        n.scale[d] = std::max(static_cast<float>(std::sqrt(sq[d] / count)), scaleFloor);
    }
    return n;
}

Normalization computeFeatureNormalization(std::span<const float> features, uint32_t count,
                                          const FeatureWeights& w) {
    Normalization n = computeNormalization(features, count, kFeatureDim, 1e-6f);
    struct Group {
        uint32_t begin, end;
        float weight;
    };
    const Group groups[] = {
        {kFeatureLeftFootPos, kFeatureLeftFootPos + 6, w.footPosition},
        {kFeatureLeftFootVel, kFeatureLeftFootVel + 6, w.footVelocity},
        {kFeatureHipsVel, kFeatureHipsVel + 3, w.hipsVelocity},
        {kFeatureTrajPos, kFeatureTrajPos + 6, w.trajectoryPosition},
        {kFeatureTrajDir, kFeatureTrajDir + 6, w.trajectoryDirection},
    };
    for (const auto& g : groups) {
        float s = 0.0f;
        for (uint32_t d = g.begin; d < g.end; ++d) {
            s += n.scale[d];
        }
        s /= static_cast<float>(g.end - g.begin);
        const float groupScale = std::max(s, 1e-3f) / std::max(g.weight, 1e-6f);
        for (uint32_t d = g.begin; d < g.end; ++d) {
            n.scale[d] = groupScale;
        }
    }
    return n;
}

void encodePose(std::span<const Vec3> localPositions, std::span<const Quat> localRotations,
                const Vec3& rootVelocity, float rootAngularVelocity, const std::array<float, 2>& contacts,
                std::span<float> y) noexcept {
    for (uint32_t b = 1; b < kBoneCount; ++b) {
        rot6dFromQuat(localRotations[b], y.data() + kPoseRot6d + (b - 1u) * 6u);
    }
    y[kPoseHipsPos + 0] = localPositions[BoneHips].x;
    y[kPoseHipsPos + 1] = localPositions[BoneHips].y;
    y[kPoseHipsPos + 2] = localPositions[BoneHips].z;
    y[kPoseRootVel + 0] = rootVelocity.x;
    y[kPoseRootVel + 1] = rootVelocity.z;
    y[kPoseRootAngVel] = rootAngularVelocity;
    y[kPoseContacts + 0] = contacts[0];
    y[kPoseContacts + 1] = contacts[1];
}

void decodePose(const Skeleton& skel, std::span<const float> y, DecodedPose& out) noexcept {
    out.localPositions[0] = Vec3{};
    out.localRotations[0] = Quat{};
    for (uint32_t b = 1; b < kBoneCount; ++b) {
        out.localRotations[b] = quatFromRot6d(y.data() + kPoseRot6d + (b - 1u) * 6u);
        out.localPositions[b] = skel.restOffsets[b];
    }
    out.localPositions[BoneHips] = Vec3{y[kPoseHipsPos + 0], y[kPoseHipsPos + 1], y[kPoseHipsPos + 2]};
    out.rootVelocity = Vec3{y[kPoseRootVel + 0], 0.0f, y[kPoseRootVel + 1]};
    out.rootAngularVelocity = y[kPoseRootAngVel];
    out.contacts = {std::clamp(y[kPoseContacts + 0], 0.0f, 1.0f), std::clamp(y[kPoseContacts + 1], 0.0f, 1.0f)};
}

void writeTrajectoryFeatures(const TrajectoryQuery& q, std::span<float> f) noexcept {
    for (uint32_t k = 0; k < kTrajectorySamples; ++k) {
        f[kFeatureTrajPos + 2 * k + 0] = q.positions[k].x;
        f[kFeatureTrajPos + 2 * k + 1] = q.positions[k].z;
        const Vec3 d = normalize(Vec3{q.directions[k].x, 0.0f, q.directions[k].z});
        f[kFeatureTrajDir + 2 * k + 0] = d.x;
        f[kFeatureTrajDir + 2 * k + 1] = d.z;
    }
}

Result<FeatureDatabase> buildFeatureDatabase(const MocapDatabase& db) {
    if (auto st = db.validate(); !st.ok()) {
        return st;
    }
    if (db.boneCount() != kBoneCount) {
        return Status::error(StatusCode::InvalidArgument, "buildFeatureDatabase: the neutral 21-bone skeleton is required");
    }
    const uint32_t n = db.frameCount;
    const uint32_t nb = kBoneCount;
    const float fps = db.frameRate;
    FeatureDatabase out;
    out.frameCount = n;
    out.features.assign(static_cast<size_t>(n) * kFeatureDim, 0.0f);
    out.poses.assign(static_cast<size_t>(n) * kPoseDim, 0.0f);
    out.clipStart.resize(n);
    out.clipEnd.resize(n);
    out.matchable.assign(n, 0);

    // World positions of every frame (feet, hips), root transforms.
    std::vector<Vec3> wp(static_cast<size_t>(n) * nb);
    std::vector<Quat> wr(static_cast<size_t>(n) * nb);
    for (uint32_t f = 0; f < n; ++f) {
        forwardKinematics(db.skeleton, db.framePositions(f), db.frameRotations(f),
                          {wp.data() + static_cast<size_t>(f) * nb, nb}, {wr.data() + static_cast<size_t>(f) * nb, nb});
    }
    auto world = [&](uint32_t f, uint32_t b) -> const Vec3& { return wp[static_cast<size_t>(f) * nb + b]; };

    const uint32_t maxTraj = kTrajectoryFrames[kTrajectorySamples - 1];
    for (const auto& clip : db.clips) {
        const uint32_t s = clip.start, e = clip.start + clip.count;
        for (uint32_t f = s; f < e; ++f) {
            out.clipStart[f] = s;
            out.clipEnd[f] = e;
            out.matchable[f] = (f + maxTraj < e) ? 1u : 0u;

            const Vec3 rootPos = db.localPositions[static_cast<size_t>(f) * nb];
            const Quat rootRot = db.localRotations[static_cast<size_t>(f) * nb];
            float* x = out.features.data() + static_cast<size_t>(f) * kFeatureDim;

            const uint32_t fPrev = f > s ? f - 1u : f;
            const uint32_t fNext = f + 1u < e ? f + 1u : f;
            const float invSpan = fps / static_cast<float>(std::max(1u, fNext - fPrev));
            auto localPos = [&](uint32_t b) { return inverseRotate(rootRot, world(f, b) - rootPos); };
            auto localVel = [&](uint32_t b) {
                return inverseRotate(rootRot, (world(fNext, b) - world(fPrev, b)) * invSpan);
            };
            const Vec3 lfp = localPos(BoneLeftFoot), rfp = localPos(BoneRightFoot);
            const Vec3 lfv = localVel(BoneLeftFoot), rfv = localVel(BoneRightFoot);
            const Vec3 hv = localVel(BoneHips);
            const Vec3 vals[5] = {lfp, rfp, lfv, rfv, hv};
            for (uint32_t i = 0; i < 5; ++i) {
                x[3 * i + 0] = vals[i].x;
                x[3 * i + 1] = vals[i].y;
                x[3 * i + 2] = vals[i].z;
            }
            TrajectoryQuery q;
            for (uint32_t k = 0; k < kTrajectorySamples; ++k) {
                const uint32_t ft = std::min(f + kTrajectoryFrames[k], e - 1u);
                const Vec3 p = db.localPositions[static_cast<size_t>(ft) * nb];
                const Quat r = db.localRotations[static_cast<size_t>(ft) * nb];
                q.positions[k] = inverseRotate(rootRot, p - rootPos);
                q.directions[k] = inverseRotate(rootRot, rotate(r, Vec3{0.0f, 0.0f, 1.0f}));
            }
            writeTrajectoryFeatures(q, {x, kFeatureDim});

            // Pose vector: root motion by forward difference (the session integrates it forward).
            const uint32_t fa = f + 1u < e ? f : f - 1u;
            const Vec3 p0 = db.localPositions[static_cast<size_t>(fa) * nb];
            const Vec3 p1 = db.localPositions[static_cast<size_t>(fa + 1u) * nb];
            const Quat r0 = db.localRotations[static_cast<size_t>(fa) * nb];
            const Quat r1 = db.localRotations[static_cast<size_t>(fa + 1u) * nb];
            Vec3 rootVel = inverseRotate(r0, (p1 - p0) * fps);
            rootVel.y = 0.0f;
            const float angVel = wrapAngle(yawOf(r1) - yawOf(r0)) * fps;
            const std::array<float, 2> contacts = {static_cast<float>(db.contacts[2u * f + 0u]),
                                                   static_cast<float>(db.contacts[2u * f + 1u])};
            encodePose(db.framePositions(f), db.frameRotations(f), rootVel, angVel, contacts,
                       {out.poses.data() + static_cast<size_t>(f) * kPoseDim, kPoseDim});
        }
    }
    return out;
}

} // namespace cynlmm
