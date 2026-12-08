// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/core/asset.hpp"

#include "cynnl/core/serializer.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace cynlmm {

static_assert(std::endian::native == std::endian::little, "CyNLMM assets require a little-endian host");

namespace {

constexpr char kMagic[8] = {'C', 'Y', 'N', 'L', 'M', 'M', '\0', '\n'};
constexpr uint64_t kAlign = 64;
constexpr uint32_t kHeaderSize = 64;
constexpr uint32_t kEntrySize = 32;

[[nodiscard]] Status fmt(const std::string& m) { return Status::error(StatusCode::InvalidFormat, ".cynlmm: " + m); }

class Writer {
public:
    template <typename T>
    void pod(const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        bytes.insert(bytes.end(), p, p + sizeof(T));
    }
    void floats(std::span<const float> v) {
        const auto* p = reinterpret_cast<const uint8_t*>(v.data());
        bytes.insert(bytes.end(), p, p + v.size_bytes());
    }
    void str(const std::string& s) {
        pod(static_cast<uint32_t>(s.size()));
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
    std::vector<uint8_t> bytes;
};

class Reader {
public:
    explicit Reader(std::span<const uint8_t> b) : b_(b) {}
    template <typename T>
    [[nodiscard]] bool pod(T& v) {
        if (b_.size() - o_ < sizeof(T)) {
            return false;
        }
        std::memcpy(&v, b_.data() + o_, sizeof(T));
        o_ += sizeof(T);
        return true;
    }
    [[nodiscard]] bool floats(std::vector<float>& v, uint32_t n) {
        if ((b_.size() - o_) / sizeof(float) < n) {
            return false;
        }
        v.resize(n);
        std::memcpy(v.data(), b_.data() + o_, static_cast<size_t>(n) * sizeof(float));
        o_ += static_cast<size_t>(n) * sizeof(float);
        return true;
    }
    [[nodiscard]] bool str(std::string& s, uint32_t maxLen) {
        uint32_t n = 0;
        if (!pod(n) || n > maxLen || b_.size() - o_ < n) {
            return false;
        }
        s.assign(reinterpret_cast<const char*>(b_.data() + o_), n);
        o_ += n;
        return true;
    }
    [[nodiscard]] bool done() const noexcept { return o_ == b_.size(); }

private:
    std::span<const uint8_t> b_;
    size_t o_ = 0;
};

struct Section {
    char tag[4];
    std::vector<uint8_t> data;
};

constexpr const char* kTags[] = {"SKEL", "FEAT", "NORM", "NDEC", "NSTP", "NPRJ", "INFO"};
constexpr size_t kTagCount = sizeof(kTags) / sizeof(kTags[0]);

[[nodiscard]] bool tagIs(const char t[4], const char* s) noexcept { return std::memcmp(t, s, 4) == 0; }

void writeNorm(Writer& w, const Normalization& n) {
    w.pod(n.dim());
    w.floats(n.mean);
    w.floats(n.scale);
}

[[nodiscard]] bool readNorm(Reader& r, Normalization& n, uint32_t expected) {
    uint32_t d = 0;
    return r.pod(d) && d == expected && r.floats(n.mean, d) && r.floats(n.scale, d) && n.valid(expected);
}

[[nodiscard]] bool isIdentityMlp(const cynnl::NetworkConfig& c, uint32_t in, uint32_t out) noexcept {
    return c.encoding.type == cynnl::EncodingType::Identity && c.encoding.inputDim == in && c.mlp.outputDim == out &&
           c.networkCount == 1u && c.mlp.outputActivation == cynnl::Activation::None;
}

std::string infoText(const BakeInfo& i) {
    std::ostringstream o;
    o.precision(9);
    o << "preset=" << i.preset << "\nbackend=" << i.backend << "\nsource=" << i.source << "\nframeCount=" << i.frameCount
      << "\nrawBankBytes=" << i.rawBankBytes << "\nknnBytes=" << i.knnBytes << "\nbakeSeconds=" << i.bakeSeconds
      << "\ndecompressorLoss=" << i.decompressorLoss << "\nstepperLoss=" << i.stepperLoss
      << "\nprojectorLoss=" << i.projectorLoss << "\nmeanAngularErrorDeg=" << i.meanAngularErrorDeg
      << "\nmeanPositionErrorCm=" << i.meanPositionErrorCm << "\nmaxStepperDrift=" << i.maxStepperDrift << "\n";
    return o.str();
}

void parseInfo(const std::string& text, BakeInfo& i) {
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string k = line.substr(0, eq), v = line.substr(eq + 1);
        auto f = [&](float& dst) { dst = std::strtof(v.c_str(), nullptr); };
        auto u64 = [&](uint64_t& dst) { dst = std::strtoull(v.c_str(), nullptr, 10); };
        if (k == "preset") i.preset = v;
        else if (k == "backend") i.backend = v;
        else if (k == "source") i.source = v;
        else if (k == "frameCount") i.frameCount = static_cast<uint32_t>(std::strtoul(v.c_str(), nullptr, 10));
        else if (k == "rawBankBytes") u64(i.rawBankBytes);
        else if (k == "knnBytes") u64(i.knnBytes);
        else if (k == "bakeSeconds") f(i.bakeSeconds);
        else if (k == "decompressorLoss") f(i.decompressorLoss);
        else if (k == "stepperLoss") f(i.stepperLoss);
        else if (k == "projectorLoss") f(i.projectorLoss);
        else if (k == "meanAngularErrorDeg") f(i.meanAngularErrorDeg);
        else if (k == "meanPositionErrorCm") f(i.meanPositionErrorCm);
        else if (k == "maxStepperDrift") f(i.maxStepperDrift);
    }
}

} // namespace

bool isDecompressorConfig(const cynnl::NetworkConfig& c) noexcept { return isIdentityMlp(c, kStateDim, kPoseDim); }
bool isStepperConfig(const cynnl::NetworkConfig& c) noexcept { return isIdentityMlp(c, kStateDim, kStateDim); }
bool isProjectorConfig(const cynnl::NetworkConfig& c) noexcept { return isIdentityMlp(c, kFeatureDim, kStateDim); }

Status LmmAsset::validate() const {
    if (auto st = skeleton.validate(); !st.ok()) {
        return st;
    }
    if (skeleton.boneCount() != kBoneCount) {
        return Status::error(StatusCode::InvalidArgument, "LmmAsset: the neutral 21-bone skeleton is required");
    }
    if (!features.valid(kFeatureDim) || !latent.valid(kLatentDim) || !pose.valid(kPoseDim) || !delta.valid(kStateDim)) {
        return Status::error(StatusCode::InvalidArgument, "LmmAsset: invalid normalisation");
    }
    if (!isDecompressorConfig(decompressor.config()) || !isStepperConfig(stepper.config()) ||
        !isProjectorConfig(projector.config())) {
        return Status::error(StatusCode::InvalidArgument, "LmmAsset: unexpected network topology");
    }
    return Status::success();
}

uint64_t LmmAsset::parameterCount() const noexcept {
    return static_cast<uint64_t>(decompressor.mlpParamsPerNetwork()) + stepper.mlpParamsPerNetwork() +
           projector.mlpParamsPerNetwork();
}

Result<std::vector<uint8_t>> serializeAsset(const LmmAsset& a) {
    if (auto st = a.validate(); !st.ok()) {
        return st;
    }
    std::vector<Section> sections;
    {
        Writer w;
        w.pod(a.skeleton.boneCount());
        for (uint32_t b = 0; b < a.skeleton.boneCount(); ++b) {
            w.pod(a.skeleton.parents[b]);
            w.pod(a.skeleton.restOffsets[b].x);
            w.pod(a.skeleton.restOffsets[b].y);
            w.pod(a.skeleton.restOffsets[b].z);
            w.str(a.skeleton.names[b]);
        }
        sections.push_back({{'S', 'K', 'E', 'L'}, std::move(w.bytes)});
    }
    {
        Writer w;
        w.pod(kFeatureDim);
        w.pod(kLatentDim);
        w.pod(kPoseDim);
        w.pod(kStateDim);
        w.pod(kTrajectorySamples);
        for (uint32_t k = 0; k < kTrajectorySamples; ++k) {
            w.pod(kTrajectoryFrames[k]);
        }
        w.pod(kFrameRate);
        w.pod(a.weights.footPosition);
        w.pod(a.weights.footVelocity);
        w.pod(a.weights.hipsVelocity);
        w.pod(a.weights.trajectoryPosition);
        w.pod(a.weights.trajectoryDirection);
        sections.push_back({{'F', 'E', 'A', 'T'}, std::move(w.bytes)});
    }
    {
        Writer w;
        writeNorm(w, a.features);
        writeNorm(w, a.latent);
        writeNorm(w, a.pose);
        writeNorm(w, a.delta);
        sections.push_back({{'N', 'O', 'R', 'M'}, std::move(w.bytes)});
    }
    const std::pair<const cynnl::CpuNetwork*, const char*> nets[] = {
        {&a.decompressor, "NDEC"}, {&a.stepper, "NSTP"}, {&a.projector, "NPRJ"}};
    for (const auto& [net, tag] : nets) {
        auto bytes = cynnl::serializeNetwork(*net, cynnl::SaveFlags::Fp32Weights);
        if (!bytes.ok()) {
            return bytes.status();
        }
        Section s{};
        std::memcpy(s.tag, tag, 4);
        s.data = std::move(bytes).value();
        sections.push_back(std::move(s));
    }
    {
        const std::string t = infoText(a.info);
        sections.push_back({{'I', 'N', 'F', 'O'}, std::vector<uint8_t>(t.begin(), t.end())});
    }

    const uint32_t count = static_cast<uint32_t>(sections.size());
    uint64_t offset = cynnl::alignUp64(kHeaderSize + static_cast<uint64_t>(count) * kEntrySize, kAlign);
    std::vector<uint64_t> offsets(count);
    for (uint32_t i = 0; i < count; ++i) {
        offsets[i] = offset;
        offset = cynnl::alignUp64(offset + sections[i].data.size(), kAlign);
    }
    std::vector<uint8_t> out(static_cast<size_t>(offset), 0);
    for (uint32_t i = 0; i < count; ++i) {
        uint8_t* e = out.data() + kHeaderSize + static_cast<size_t>(i) * kEntrySize;
        std::memcpy(e, sections[i].tag, 4);
        const uint32_t flags = 0, reserved = 0;
        const uint64_t size = sections[i].data.size();
        const uint32_t crc = cynnl::crc32(sections[i].data);
        std::memcpy(e + 4, &flags, 4);
        std::memcpy(e + 8, &offsets[i], 8);
        std::memcpy(e + 16, &size, 8);
        std::memcpy(e + 24, &crc, 4);
        std::memcpy(e + 28, &reserved, 4);
        std::memcpy(out.data() + offsets[i], sections[i].data.data(), sections[i].data.size());
    }
    uint8_t* h = out.data();
    std::memcpy(h, kMagic, 8);
    const uint32_t version = kCynlmmFormatVersion, hflags = 0, headerSize = kHeaderSize;
    const uint64_t total = out.size();
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &hflags, 4);
    std::memcpy(h + 16, &count, 4);
    std::memcpy(h + 20, &headerSize, 4);
    std::memcpy(h + 24, &total, 8);
    const uint32_t payloadCrc = cynnl::crc32(std::span<const uint8_t>(out).subspan(kHeaderSize));
    std::memcpy(h + 32, &payloadCrc, 4);
    const uint32_t headerCrc = cynnl::crc32(std::span<const uint8_t>(out).first(36));
    std::memcpy(h + 36, &headerCrc, 4);
    return out;
}

Result<LmmAsset> deserializeAsset(std::span<const uint8_t> bytes) {
    if (bytes.size() < kHeaderSize) {
        return fmt("truncated header");
    }
    if (std::memcmp(bytes.data(), kMagic, 8) != 0) {
        return fmt("bad magic");
    }
    uint32_t version, flags, count, headerSize, payloadCrc, headerCrc;
    uint64_t total;
    std::memcpy(&version, bytes.data() + 8, 4);
    std::memcpy(&flags, bytes.data() + 12, 4);
    std::memcpy(&count, bytes.data() + 16, 4);
    std::memcpy(&headerSize, bytes.data() + 20, 4);
    std::memcpy(&total, bytes.data() + 24, 8);
    std::memcpy(&payloadCrc, bytes.data() + 32, 4);
    std::memcpy(&headerCrc, bytes.data() + 36, 4);
    if (cynnl::crc32(bytes.first(36)) != headerCrc) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynlmm: header CRC32 mismatch");
    }
    if (version != kCynlmmFormatVersion) {
        return Status::error(StatusCode::Unsupported, ".cynlmm: unsupported format version " + std::to_string(version));
    }
    for (size_t i = 40; i < kHeaderSize; ++i) {
        if (bytes[i] != 0) {
            return fmt("non-zero reserved header bytes");
        }
    }
    if (flags != 0 || headerSize != kHeaderSize || total != bytes.size() || total > kCynlmmMaxFileSize ||
        count == 0 || count > 64) {
        return fmt("inconsistent header");
    }
    if (cynnl::crc32(bytes.subspan(kHeaderSize)) != payloadCrc) {
        return Status::error(StatusCode::ChecksumMismatch, ".cynlmm: payload CRC32 mismatch");
    }
    const uint64_t tableEnd = kHeaderSize + static_cast<uint64_t>(count) * kEntrySize;
    if (tableEnd > total) {
        return fmt("section table out of bounds");
    }
    std::span<const uint8_t> found[kTagCount];
    bool present[kTagCount] = {};
    uint64_t prevEnd = tableEnd;
    for (uint32_t i = 0; i < count; ++i) {
        const uint8_t* e = bytes.data() + kHeaderSize + static_cast<size_t>(i) * kEntrySize;
        char tag[4];
        uint32_t sflags, crc, reserved;
        uint64_t off, size;
        std::memcpy(tag, e, 4);
        std::memcpy(&sflags, e + 4, 4);
        std::memcpy(&off, e + 8, 8);
        std::memcpy(&size, e + 16, 8);
        std::memcpy(&crc, e + 24, 4);
        std::memcpy(&reserved, e + 28, 4);
        if (sflags != 0 || reserved != 0 || off % kAlign != 0 || off < prevEnd || off > total || size > total - off) {
            return fmt("invalid section entry");
        }
        prevEnd = off + size;
        size_t idx = kTagCount;
        for (size_t t = 0; t < kTagCount; ++t) {
            if (tagIs(tag, kTags[t])) {
                idx = t;
            }
        }
        if (idx == kTagCount) {
            return fmt("unknown section tag");
        }
        if (present[idx]) {
            return fmt("duplicate section");
        }
        const auto data = bytes.subspan(static_cast<size_t>(off), static_cast<size_t>(size));
        if (cynnl::crc32(data) != crc) {
            return Status::error(StatusCode::ChecksumMismatch, std::string(".cynlmm: CRC32 mismatch in section ") + kTags[idx]);
        }
        present[idx] = true;
        found[idx] = data;
    }
    for (size_t t = 0; t < kTagCount; ++t) {
        if (!present[t]) {
            return fmt(std::string("missing section ") + kTags[t]);
        }
    }

    LmmAsset a;
    {
        Reader r(found[0]);
        uint32_t n = 0;
        if (!r.pod(n) || n == 0 || n > 256) {
            return fmt("invalid SKEL");
        }
        for (uint32_t b = 0; b < n; ++b) {
            int32_t parent;
            Vec3 o;
            std::string name;
            if (!r.pod(parent) || !r.pod(o.x) || !r.pod(o.y) || !r.pod(o.z) || !r.str(name, 256)) {
                return fmt("truncated SKEL");
            }
            a.skeleton.parents.push_back(parent);
            a.skeleton.restOffsets.push_back(o);
            a.skeleton.names.push_back(std::move(name));
        }
        if (!r.done()) {
            return fmt("trailing bytes in SKEL");
        }
    }
    {
        Reader r(found[1]);
        uint32_t fd, ld, pd, sd, ts;
        if (!r.pod(fd) || !r.pod(ld) || !r.pod(pd) || !r.pod(sd) || !r.pod(ts) || fd != kFeatureDim ||
            ld != kLatentDim || pd != kPoseDim || sd != kStateDim || ts != kTrajectorySamples) {
            return fmt("FEAT layout differs from this build");
        }
        for (uint32_t k = 0; k < kTrajectorySamples; ++k) {
            uint32_t tf;
            if (!r.pod(tf) || tf != kTrajectoryFrames[k]) {
                return fmt("FEAT trajectory frames differ from this build");
            }
        }
        float fr;
        if (!r.pod(fr) || fr != kFrameRate || !r.pod(a.weights.footPosition) || !r.pod(a.weights.footVelocity) ||
            !r.pod(a.weights.hipsVelocity) || !r.pod(a.weights.trajectoryPosition) ||
            !r.pod(a.weights.trajectoryDirection) || !r.done()) {
            return fmt("invalid FEAT");
        }
    }
    {
        Reader r(found[2]);
        if (!readNorm(r, a.features, kFeatureDim) || !readNorm(r, a.latent, kLatentDim) || !readNorm(r, a.pose, kPoseDim) ||
            !readNorm(r, a.delta, kStateDim) || !r.done()) {
            return fmt("invalid NORM");
        }
    }
    cynnl::CpuNetwork* nets[3] = {&a.decompressor, &a.stepper, &a.projector};
    for (int i = 0; i < 3; ++i) {
        auto net = cynnl::deserializeNetwork(found[3 + i]);
        if (!net.ok()) {
            return net.status();
        }
        *nets[i] = std::move(net).value();
    }
    parseInfo(std::string(reinterpret_cast<const char*>(found[6].data()), found[6].size()), a.info);
    if (auto st = a.validate(); !st.ok()) {
        return Status::error(StatusCode::InvalidFormat, ".cynlmm: " + st.message);
    }
    return a;
}

Status saveAsset(const LmmAsset& asset, const std::filesystem::path& path) {
    auto bytes = serializeAsset(asset);
    if (!bytes.ok()) {
        return bytes.status();
    }
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            return Status::error(StatusCode::IoError, "Cannot write " + tmp.string());
        }
        f.write(reinterpret_cast<const char*>(bytes.value().data()), static_cast<std::streamsize>(bytes.value().size()));
        f.close();
        if (!f) {
            return Status::error(StatusCode::IoError, "Write failed: " + tmp.string());
        }
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(path, ec);
        std::filesystem::rename(tmp, path, ec);
        if (ec) {
            return Status::error(StatusCode::IoError, "Cannot rename " + tmp.string() + ": " + ec.message());
        }
    }
    return Status::success();
}

Result<LmmAsset> loadAsset(const std::filesystem::path& path) {
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec) {
        return Status::error(StatusCode::IoError, "Cannot open " + path.string());
    }
    if (size > kCynlmmMaxFileSize) {
        return Status::error(StatusCode::InvalidFormat, ".cynlmm: file too large");
    }
    std::ifstream f(path, std::ios::binary);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    if (!f || !f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size))) {
        return Status::error(StatusCode::IoError, "Cannot read " + path.string());
    }
    return deserializeAsset(bytes);
}

} // namespace cynlmm
