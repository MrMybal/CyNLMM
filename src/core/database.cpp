// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/database.hpp"

#include <cmath>

namespace cynlmm {

Status MocapDatabase::validate() const {
    if (auto st = skeleton.validate(); !st.ok()) {
        return st;
    }
    const size_t n = static_cast<size_t>(frameCount) * boneCount();
    if (localPositions.size() != n || localRotations.size() != n) {
        return Status::error(StatusCode::InvalidArgument, "MocapDatabase: transform arrays do not match frameCount");
    }
    if (contacts.size() != static_cast<size_t>(frameCount) * 2u) {
        return Status::error(StatusCode::InvalidArgument, "MocapDatabase: contacts must hold 2 flags per frame");
    }
    if (!(frameRate > 0.0f) || !std::isfinite(frameRate)) {
        return Status::error(StatusCode::InvalidArgument, "MocapDatabase: invalid frame rate");
    }
    uint32_t next = 0;
    for (const auto& c : clips) {
        if (c.start != next || c.count < 2u) {
            return Status::error(StatusCode::InvalidArgument,
                                 "MocapDatabase: clips must be contiguous, in order and hold >= 2 frames");
        }
        next += c.count;
    }
    if (next != frameCount) {
        return Status::error(StatusCode::InvalidArgument, "MocapDatabase: clips do not cover every frame");
    }
    for (size_t i = 0; i < n; ++i) {
        const Vec3& p = localPositions[i];
        const Quat& q = localRotations[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || !std::isfinite(q.w) ||
            !std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) {
            return Status::error(StatusCode::InvalidArgument, "MocapDatabase: non-finite transform");
        }
    }
    return Status::success();
}

Status MocapDatabase::append(const MocapDatabase& other) {
    if (frameCount == 0 && clips.empty()) {
        *this = other;
        return Status::success();
    }
    if (other.boneCount() != boneCount() || other.skeleton.parents != skeleton.parents) {
        return Status::error(StatusCode::InvalidArgument, "MocapDatabase::append: skeleton mismatch");
    }
    for (const auto& c : other.clips) {
        clips.push_back({c.name, c.start + frameCount, c.count});
    }
    localPositions.insert(localPositions.end(), other.localPositions.begin(), other.localPositions.end());
    localRotations.insert(localRotations.end(), other.localRotations.begin(), other.localRotations.end());
    contacts.insert(contacts.end(), other.contacts.begin(), other.contacts.end());
    frameCount += other.frameCount;
    return Status::success();
}

} // namespace cynlmm
