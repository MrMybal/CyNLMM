// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/debug_export.hpp"

#include <fstream>

namespace cynlmm {

Status exportSkeletonObj(const Skeleton& skel, std::span<const WorldPose> frames, const std::filesystem::path& path) {
    std::ofstream o(path, std::ios::trunc);
    if (!o) {
        return Status::error(StatusCode::IoError, "Cannot write " + path.string());
    }
    o << "# CyNLMM skeleton export: " << frames.size() << " frame(s), " << skel.boneCount() << " bones\n";
    uint64_t base = 1;
    for (size_t f = 0; f < frames.size(); ++f) {
        o << "o frame_" << f << "\n";
        for (uint32_t b = 0; b < kBoneCount; ++b) {
            const Vec3& p = frames[f][b];
            o << "v " << p.x << " " << p.y << " " << p.z << "\n";
        }
        for (uint32_t b = 1; b < kBoneCount; ++b) {
            o << "l " << (base + static_cast<uint64_t>(skel.parents[b])) << " " << (base + b) << "\n";
        }
        base += kBoneCount;
    }
    o.close();
    return o ? Status::success() : Status::error(StatusCode::IoError, "Write failed: " + path.string());
}

Status exportCsv(const std::filesystem::path& path, std::span<const std::string> header, std::span<const float> rows) {
    if (header.empty() || rows.size() % header.size() != 0) {
        return Status::error(StatusCode::InvalidArgument, "exportCsv: rows must be a multiple of the column count");
    }
    std::ofstream o(path, std::ios::trunc);
    if (!o) {
        return Status::error(StatusCode::IoError, "Cannot write " + path.string());
    }
    for (size_t c = 0; c < header.size(); ++c) {
        o << (c ? "," : "") << header[c];
    }
    o << "\n";
    o.precision(7);
    for (size_t i = 0; i < rows.size(); ++i) {
        o << rows[i] << (((i + 1) % header.size() == 0) ? "\n" : ",");
    }
    o.close();
    return o ? Status::success() : Status::error(StatusCode::IoError, "Write failed: " + path.string());
}

} // namespace cynlmm
