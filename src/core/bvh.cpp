// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/bvh.hpp"

#include "cynlmm/core/skeleton.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <sstream>

namespace cynlmm {

namespace {

constexpr float kDeg = kPi / 180.0f;

class Tokenizer {
public:
    explicit Tokenizer(std::string_view t) : t_(t) {}

    [[nodiscard]] bool next(std::string_view& out) {
        while (i_ < t_.size() && std::isspace(static_cast<unsigned char>(t_[i_]))) {
            ++i_;
        }
        if (i_ >= t_.size()) {
            return false;
        }
        if (t_[i_] == '{' || t_[i_] == '}') {
            out = t_.substr(i_, 1);
            ++i_;
            return true;
        }
        const size_t b = i_;
        while (i_ < t_.size() && !std::isspace(static_cast<unsigned char>(t_[i_])) && t_[i_] != '{' && t_[i_] != '}') {
            ++i_;
        }
        out = t_.substr(b, i_ - b);
        return true;
    }

    [[nodiscard]] bool number(float& v) {
        std::string_view s;
        if (!next(s)) {
            return false;
        }
        const char* b = s.data();
        const char* e = s.data() + s.size();
        if (b != e && *b == '+') {
            ++b;
        }
        auto r = std::from_chars(b, e, v);
        return r.ec == std::errc() && r.ptr == e && std::isfinite(v);
    }

private:
    std::string_view t_;
    size_t i_ = 0;
};

[[nodiscard]] Status bad(const std::string& m) { return Status::error(StatusCode::InvalidFormat, "BVH: " + m); }

[[nodiscard]] Quat axisRot(BvhChannel c, float degrees) noexcept {
    const float a = degrees * kDeg;
    switch (c) {
    case BvhChannel::Xrotation: return quatFromAxisAngle({1, 0, 0}, a);
    case BvhChannel::Yrotation: return quatFromAxisAngle({0, 1, 0}, a);
    case BvhChannel::Zrotation: return quatFromAxisAngle({0, 0, 1}, a);
    default: return {};
    }
}

[[nodiscard]] std::string canonicalName(std::string_view n) {
    const size_t colon = n.rfind(':');
    if (colon != std::string_view::npos) {
        n = n.substr(colon + 1);
    }
    std::string s;
    for (char ch : n) {
        if (ch != '_' && ch != ' ') {
            s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        }
    }
    return s;
}

// Accepted aliases of every neutral bone (lower case, no separators).
const std::array<std::vector<std::string>, kBoneCount>& aliases() {
    static const std::array<std::vector<std::string>, kBoneCount> a = {{
        {"root"},
        {"hips", "pelvis", "hip"},
        {"spine", "spine0", "abdomen"},
        {"spine1", "chest", "spine2"},
        {"head"},
        {"leftshoulder", "leftcollar", "lshoulder", "lcollar"},
        {"leftarm", "leftuparm", "lshldr", "luparm"},
        {"leftforearm", "leftlowarm", "lforearm"},
        {"lefthand", "lhand"},
        {"rightshoulder", "rightcollar", "rshoulder", "rcollar"},
        {"rightarm", "rightuparm", "rshldr", "ruparm"},
        {"rightforearm", "rightlowarm", "rforearm"},
        {"righthand", "rhand"},
        {"leftupleg", "lefthip", "leftthigh", "lthigh", "lhipjoint"},
        {"leftleg", "leftknee", "leftshin", "lshin"},
        {"leftfoot", "leftankle", "lfoot"},
        {"lefttoe", "lefttoebase", "lefttoes", "ltoe"},
        {"rightupleg", "righthip", "rightthigh", "rthigh", "rhipjoint"},
        {"rightleg", "rightknee", "rightshin", "rshin"},
        {"rightfoot", "rightankle", "rfoot"},
        {"righttoe", "righttoebase", "righttoes", "rtoe"},
    }};
    return a;
}

[[nodiscard]] Vec3 zUpToYUp(const Vec3& v) noexcept { return {v.x, v.z, -v.y}; }

} // namespace

void BvhClip::frameTransforms(uint32_t frame, std::span<Vec3> localPos, std::span<Quat> localRot) const noexcept {
    const float* v = values.data() + static_cast<size_t>(frame) * channelCount;
    for (size_t j = 0; j < joints.size(); ++j) {
        const BvhJoint& jt = joints[j];
        Vec3 p = jt.offset;
        Quat q;
        bool hasPos = false;
        Vec3 chPos{};
        for (size_t c = 0; c < jt.channels.size(); ++c) {
            const float x = v[jt.channelOffset + c];
            switch (jt.channels[c]) {
            case BvhChannel::Xposition: chPos.x = x; hasPos = true; break;
            case BvhChannel::Yposition: chPos.y = x; hasPos = true; break;
            case BvhChannel::Zposition: chPos.z = x; hasPos = true; break;
            default: q = q * axisRot(jt.channels[c], x); break;
            }
        }
        if (hasPos) {
            p = chPos;
        }
        localPos[j] = p;
        localRot[j] = normalize(q);
    }
}

Result<BvhClip> parseBvh(std::string_view text) {
    Tokenizer tk(text);
    std::string_view t;
    if (!tk.next(t) || t != "HIERARCHY") {
        return bad("missing HIERARCHY");
    }
    BvhClip clip;
    std::vector<int32_t> stack;
    int32_t current = -1;
    bool inEndSite = false;
    bool expectingBrace = false;
    while (tk.next(t)) {
        if (t == "ROOT" || t == "JOINT") {
            if (t == "ROOT" && !clip.joints.empty()) {
                return bad("several ROOT joints are not supported");
            }
            std::string_view name;
            if (!tk.next(name)) {
                return bad("joint without a name");
            }
            BvhJoint j;
            j.name = std::string(name);
            j.parent = current;
            clip.joints.push_back(std::move(j));
            if (clip.joints.size() > 1024) {
                return bad("too many joints");
            }
            current = static_cast<int32_t>(clip.joints.size() - 1);
            expectingBrace = true;
        } else if (t == "End") {
            std::string_view site;
            if (!tk.next(site) || site != "Site" || current < 0) {
                return bad("malformed End Site");
            }
            inEndSite = true;
            expectingBrace = true;
        } else if (t == "{") {
            if (!expectingBrace) {
                return bad("unexpected '{'");
            }
            expectingBrace = false;
            stack.push_back(inEndSite ? -2 : current);
        } else if (t == "}") {
            if (stack.empty()) {
                return bad("unbalanced '}'");
            }
            const int32_t top = stack.back();
            stack.pop_back();
            if (top == -2) {
                inEndSite = false;
            } else {
                current = clip.joints[static_cast<size_t>(top)].parent;
            }
            if (stack.empty()) {
                break;
            }
        } else if (t == "OFFSET") {
            Vec3 o;
            if (!tk.number(o.x) || !tk.number(o.y) || !tk.number(o.z) || current < 0) {
                return bad("malformed OFFSET");
            }
            if (inEndSite) {
                clip.joints[static_cast<size_t>(current)].hasEndSite = true;
                clip.joints[static_cast<size_t>(current)].endSite = o;
            } else {
                clip.joints[static_cast<size_t>(current)].offset = o;
            }
        } else if (t == "CHANNELS") {
            float nf = 0.0f;
            if (!tk.number(nf) || current < 0 || nf < 0.0f || nf > 6.0f || nf != std::floor(nf)) {
                return bad("malformed CHANNELS");
            }
            auto& j = clip.joints[static_cast<size_t>(current)];
            j.channelOffset = clip.channelCount;
            for (int c = 0; c < static_cast<int>(nf); ++c) {
                std::string_view ch;
                if (!tk.next(ch)) {
                    return bad("truncated CHANNELS");
                }
                static constexpr std::pair<std::string_view, BvhChannel> kMap[] = {
                    {"Xposition", BvhChannel::Xposition}, {"Yposition", BvhChannel::Yposition},
                    {"Zposition", BvhChannel::Zposition}, {"Xrotation", BvhChannel::Xrotation},
                    {"Yrotation", BvhChannel::Yrotation}, {"Zrotation", BvhChannel::Zrotation}};
                bool found = false;
                for (const auto& [k, v] : kMap) {
                    if (ch == k) {
                        j.channels.push_back(v);
                        found = true;
                    }
                }
                if (!found) {
                    return bad("unknown channel '" + std::string(ch) + "'");
                }
            }
            clip.channelCount += static_cast<uint32_t>(nf);
        } else {
            return bad("unexpected token '" + std::string(t) + "' in HIERARCHY");
        }
    }
    if (clip.joints.empty() || !stack.empty()) {
        return bad("empty or unterminated hierarchy");
    }
    if (!tk.next(t) || t != "MOTION") {
        return bad("missing MOTION");
    }
    std::string_view a, b;
    float frames = 0.0f;
    if (!tk.next(a) || a != "Frames:" || !tk.number(frames) || frames < 0.0f || frames > 1e7f) {
        return bad("malformed 'Frames:'");
    }
    if (!tk.next(a) || !tk.next(b) || a != "Frame" || b != "Time:" || !tk.number(clip.frameTime) ||
        !(clip.frameTime > 0.0f)) {
        return bad("malformed 'Frame Time:'");
    }
    clip.frameCount = static_cast<uint32_t>(frames);
    const size_t total = static_cast<size_t>(clip.frameCount) * clip.channelCount;
    if (total > (size_t{1} << 28)) {
        return bad("motion too large");
    }
    clip.values.resize(total);
    for (size_t i = 0; i < total; ++i) {
        if (!tk.number(clip.values[i])) {
            return bad("truncated or invalid MOTION data");
        }
    }
    return clip;
}

Result<BvhClip> loadBvhFile(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return Status::error(StatusCode::IoError, "Cannot open " + path.string());
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return parseBvh(ss.str());
}

Vec3 quatToEulerZXYDegrees(const Quat& q) noexcept {
    const Mat3 m = quatToMat3(q);
    const float x = std::asin(std::clamp(m.m[2][1], -1.0f, 1.0f));
    float y, z;
    if (std::fabs(m.m[2][1]) < 0.99999f) {
        y = std::atan2(-m.m[2][0], m.m[2][2]);
        z = std::atan2(-m.m[0][1], m.m[1][1]);
    } else {
        y = 0.0f;
        z = std::atan2(m.m[1][0], m.m[0][0]);
    }
    return {x / kDeg, y / kDeg, z / kDeg};
}

Quat eulerZXYDegreesToQuat(const Vec3& e) noexcept {
    return normalize(quatFromAxisAngle({0, 0, 1}, e.z * kDeg) * quatFromAxisAngle({1, 0, 0}, e.x * kDeg) *
                     quatFromAxisAngle({0, 1, 0}, e.y * kDeg));
}

Result<MocapDatabase> importBvhToDatabase(const BvhClip& bvh, const BvhImportOptions& opt) {
    if (bvh.joints.empty() || bvh.frameCount < 2) {
        return Status::error(StatusCode::InvalidArgument, "BVH import: at least one joint and two frames are needed");
    }
    if (!(opt.unitScale > 0.0f)) {
        return Status::error(StatusCode::InvalidArgument, "BVH import: unitScale must be > 0");
    }
    const Skeleton skel = makeNeutralSkeleton();
    const auto& al = aliases();
    // Map neutral bones (1..20) to BVH joints.
    std::array<int32_t, kBoneCount> map{};
    map.fill(-1);
    for (size_t j = 0; j < bvh.joints.size(); ++j) {
        const std::string c = canonicalName(bvh.joints[j].name);
        for (uint32_t b = 1; b < kBoneCount; ++b) {
            if (map[b] < 0 && std::find(al[b].begin(), al[b].end(), c) != al[b].end()) {
                map[b] = static_cast<int32_t>(j);
                break;
            }
        }
    }
    for (uint32_t b = 1; b < kBoneCount; ++b) {
        if (map[b] < 0) {
            return Status::error(StatusCode::InvalidArgument, "BVH import: no joint matches bone '" + skel.names[b] + "'");
        }
    }
    const size_t nj = bvh.joints.size();
    auto convert = [&](const Vec3& v) { return (opt.zUp ? zUpToYUp(v) : v) * opt.unitScale; };
    const Quat axisFix = opt.zUp ? quatFromAxisAngle({1, 0, 0}, -0.5f * kPi) : Quat{};

    // Rest directions (towards the first mapped child) to align T-pose / A-pose rests.
    std::vector<Vec3> bvhRestWorld(nj);
    for (size_t j = 0; j < nj; ++j) {
        const int32_t p = bvh.joints[j].parent;
        bvhRestWorld[j] = (p < 0 ? Vec3{} : bvhRestWorld[static_cast<size_t>(p)]) + convert(bvh.joints[j].offset);
    }
    std::array<Quat, kBoneCount> correction{};
    for (uint32_t b = 1; b < kBoneCount; ++b) {
        int32_t child = -1;
        for (uint32_t c = b + 1; c < kBoneCount; ++c) {
            if (skel.parents[c] == static_cast<int32_t>(b)) {
                child = static_cast<int32_t>(c);
                break;
            }
        }
        if (child < 0) {
            continue; // end bones keep their rest orientation
        }
        const Vec3 ourDir = skel.restOffsets[static_cast<size_t>(child)];
        const Vec3 bvhDir = bvhRestWorld[static_cast<size_t>(map[static_cast<size_t>(child)])] -
                            bvhRestWorld[static_cast<size_t>(map[b])];
        if (length(ourDir) > 1e-6f && length(bvhDir) > 1e-6f) {
            correction[b] = quatBetween(ourDir, bvhDir);
        }
    }

    // Resample to 60 Hz.
    const double duration = static_cast<double>(bvh.frameCount - 1) * bvh.frameTime;
    const uint32_t outFrames = static_cast<uint32_t>(std::floor(duration * kFrameRate)) + 1u;
    if (outFrames < 2) {
        return Status::error(StatusCode::InvalidArgument, "BVH import: clip shorter than two frames at 60 Hz");
    }
    std::vector<Vec3> lpA(nj), lpB(nj), wpos(nj);
    std::vector<Quat> lrA(nj), lrB(nj), wrot(nj);
    std::vector<Vec3> hipsWorld(outFrames);
    std::vector<Quat> worldRot(static_cast<size_t>(outFrames) * kBoneCount);
    std::vector<Vec3> ankle[2] = {std::vector<Vec3>(outFrames), std::vector<Vec3>(outFrames)};
    for (uint32_t f = 0; f < outFrames; ++f) {
        const double t = static_cast<double>(f) / kFrameRate / bvh.frameTime;
        const uint32_t i0 = std::min(static_cast<uint32_t>(std::floor(t)), bvh.frameCount - 1u);
        const uint32_t i1 = std::min(i0 + 1u, bvh.frameCount - 1u);
        const float a = static_cast<float>(t - i0);
        bvh.frameTransforms(i0, lpA, lrA);
        bvh.frameTransforms(i1, lpB, lrB);
        for (size_t j = 0; j < nj; ++j) {
            const Vec3 lp = convert(lerp(lpA[j], lpB[j], a));
            const Quat lr = slerp(lrA[j], lrB[j], a);
            const int32_t p = bvh.joints[j].parent;
            if (p < 0) {
                wpos[j] = lp;
                wrot[j] = axisFix * lr * conjugate(axisFix);
            } else {
                wpos[j] = wpos[static_cast<size_t>(p)] + rotate(wrot[static_cast<size_t>(p)], lp);
                wrot[j] = wrot[static_cast<size_t>(p)] * (axisFix * lr * conjugate(axisFix));
            }
        }
        for (uint32_t b = 1; b < kBoneCount; ++b) {
            worldRot[static_cast<size_t>(f) * kBoneCount + b] = normalize(wrot[static_cast<size_t>(map[b])] * correction[b]);
        }
        hipsWorld[f] = wpos[static_cast<size_t>(map[BoneHips])];
        ankle[0][f] = wpos[static_cast<size_t>(map[BoneLeftFoot])];
        ankle[1][f] = wpos[static_cast<size_t>(map[BoneRightFoot])];
    }

    // Simulation bone: hips on the ground, facing of the hips (optionally smoothed).
    std::vector<Vec3> rootPos(outFrames);
    std::vector<Vec3> rootDir(outFrames);
    for (uint32_t f = 0; f < outFrames; ++f) {
        rootPos[f] = {hipsWorld[f].x, 0.0f, hipsWorld[f].z};
        Vec3 d = rotate(worldRot[static_cast<size_t>(f) * kBoneCount + BoneHips], Vec3{0, 0, 1});
        d.y = 0.0f;
        rootDir[f] = normalize(d);
    }
    if (opt.rootSmoothingFrames > 1) {
        const int32_t h = static_cast<int32_t>(opt.rootSmoothingFrames / 2);
        std::vector<Vec3> sp(outFrames), sd(outFrames);
        for (int32_t f = 0; f < static_cast<int32_t>(outFrames); ++f) {
            Vec3 ap{}, ad{};
            int32_t n = 0;
            for (int32_t k = -h; k <= h; ++k) {
                const int32_t g = std::clamp(f + k, 0, static_cast<int32_t>(outFrames) - 1);
                ap += rootPos[static_cast<size_t>(g)];
                ad += rootDir[static_cast<size_t>(g)];
                ++n;
            }
            sp[static_cast<size_t>(f)] = ap / static_cast<float>(n);
            sd[static_cast<size_t>(f)] = normalize(ad);
        }
        rootPos = std::move(sp);
        rootDir = std::move(sd);
    }

    MocapDatabase db;
    db.skeleton = skel;
    db.frameCount = outFrames;
    db.localPositions.resize(static_cast<size_t>(outFrames) * kBoneCount);
    db.localRotations.resize(static_cast<size_t>(outFrames) * kBoneCount);
    db.contacts.assign(static_cast<size_t>(outFrames) * 2u, 0);
    for (uint32_t f = 0; f < outFrames; ++f) {
        const size_t base = static_cast<size_t>(f) * kBoneCount;
        const Quat rootRot = quatFromYaw(std::atan2(rootDir[f].x, rootDir[f].z));
        db.localPositions[base] = rootPos[f];
        db.localRotations[base] = rootRot;
        Quat parentWorld[kBoneCount];
        parentWorld[0] = rootRot;
        for (uint32_t b = 1; b < kBoneCount; ++b) {
            const Quat w = worldRot[base + b];
            parentWorld[b] = w;
            db.localRotations[base + b] = normalize(conjugate(parentWorld[skel.parents[b]]) * w);
            db.localPositions[base + b] = skel.restOffsets[b];
        }
        db.localPositions[base + BoneHips] = inverseRotate(rootRot, hipsWorld[f] - rootPos[f]);
    }
    // Contacts.
    for (int s = 0; s < 2; ++s) {
        float minY = 1e9f;
        for (uint32_t f = 0; f < outFrames; ++f) {
            minY = std::min(minY, ankle[s][f].y);
        }
        for (uint32_t f = 0; f < outFrames; ++f) {
            const uint32_t f0 = f > 0 ? f - 1 : f, f1 = f + 1 < outFrames ? f + 1 : f;
            Vec3 v = (ankle[s][f1] - ankle[s][f0]) * (kFrameRate / static_cast<float>(std::max(1u, f1 - f0)));
            v.y = 0.0f;
            const bool planted = (ankle[s][f].y - minY) < opt.contactHeight && length(v) < opt.contactSpeed;
            db.contacts[2u * f + static_cast<uint32_t>(s)] = planted ? 1u : 0u;
        }
    }
    db.clips.push_back({opt.clipName, 0, outFrames});
    if (auto st = db.validate(); !st.ok()) {
        return st;
    }
    return db;
}

Result<std::string> exportBvh(const MocapDatabase& db, uint32_t start, uint32_t count) {
    if (auto st = db.validate(); !st.ok()) {
        return st;
    }
    if (db.boneCount() != kBoneCount || count < 2 || start + count > db.frameCount) {
        return Status::error(StatusCode::InvalidArgument, "exportBvh: invalid range or skeleton");
    }
    const Skeleton& s = db.skeleton;
    std::ostringstream o;
    o << std::setprecision(7);
    o << "HIERARCHY\n";
    // Depth-first over bones 1..20 (children listed in index order).
    std::vector<std::vector<uint32_t>> children(kBoneCount);
    for (uint32_t b = 2; b < kBoneCount; ++b) {
        children[static_cast<size_t>(s.parents[b])].push_back(b);
    }
    std::vector<uint32_t> order;
    std::function<void(uint32_t, int)> emit = [&](uint32_t b, int depth) {
        const std::string ind(static_cast<size_t>(depth) * 2u, ' ');
        order.push_back(b);
        if (b == BoneHips) {
            o << "ROOT " << s.names[b] << "\n{\n";
            o << "  OFFSET 0 0 0\n  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n";
        } else {
            o << ind << "JOINT " << s.names[b] << "\n" << ind << "{\n";
            const Vec3& off = s.restOffsets[b];
            o << ind << "  OFFSET " << off.x << " " << off.y << " " << off.z << "\n";
            o << ind << "  CHANNELS 3 Zrotation Xrotation Yrotation\n";
        }
        const std::string ind2(static_cast<size_t>(depth + 1) * 2u, ' ');
        if (children[b].empty()) {
            o << ind2 << "End Site\n" << ind2 << "{\n" << ind2 << "  OFFSET 0 0.05 0\n" << ind2 << "}\n";
        }
        for (uint32_t c : children[b]) {
            emit(c, depth + 1);
        }
        o << (b == BoneHips ? std::string() : ind) << "}\n";
    };
    emit(BoneHips, 0);
    o << "MOTION\nFrames: " << count << "\nFrame Time: " << (1.0f / db.frameRate) << "\n";
    std::array<Vec3, kBoneCount> wp;
    std::array<Quat, kBoneCount> wr;
    for (uint32_t f = start; f < start + count; ++f) {
        forwardKinematics(s, db.framePositions(f), db.frameRotations(f), wp, wr);
        bool first = true;
        for (uint32_t b : order) {
            Quat q = db.frameRotations(f)[b];
            if (b == BoneHips) {
                q = wr[BoneHips];
                o << wp[BoneHips].x << " " << wp[BoneHips].y << " " << wp[BoneHips].z;
                first = false;
            }
            const Vec3 e = quatToEulerZXYDegrees(q);
            o << (first ? "" : " ") << e.z << " " << e.x << " " << e.y;
            first = false;
        }
        o << "\n";
    }
    return o.str();
}

} // namespace cynlmm
