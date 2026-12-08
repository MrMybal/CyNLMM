// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// cynlmm-bake: mocap bank -> .cynlmm
//
//   cynlmm-bake [--preset tiny|balanced] [--backend auto|gpu|cpu] [--device <name>]
//               [--bvh <file.bvh> ...] [--bvh-scale <s>] [--bvh-zup] [--no-procedural]
//               [--seed <n>] [--threads <n>] [--out <file.cynlmm>] [--quiet]
//
// Without --bvh the built-in procedural locomotion bank is baked. With --bvh the files are
// imported (and appended to the procedural bank unless --no-procedural).

#include "cynlmm/bake/baker.hpp"
#include "cynlmm/core/asset.hpp"
#include "cynlmm/core/bvh.hpp"
#include "cynlmm/core/procedural.hpp"
#include "cynlmm/version.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

void usage() {
    std::printf(
        "cynlmm-bake %s - Learned Motion Matching baker (CyNNL)\n"
        "usage: cynlmm-bake [options]\n"
        "  --preset tiny|balanced   network sizes / iterations (default balanced)\n"
        "  --backend auto|gpu|cpu   device of the supervised stages (default auto)\n"
        "  --device <name>          Vulkan device name filter (substring)\n"
        "  --bvh <file>             BVH clip to import (repeatable)\n"
        "  --bvh-scale <s>          BVH units -> metres (default 0.01)\n"
        "  --bvh-zup                BVH files are Z-up\n"
        "  --no-procedural          do not include the procedural bank\n"
        "  --seed <n>               training seed (default 1234)\n"
        "  --threads <n>            CPU threads (0 = all)\n"
        "  --out <file>             output (default locomotion.cynlmm)\n"
        "  --quiet                  no progress output\n",
        CYNLMM_VERSION);
}

} // namespace

int main(int argc, char** argv) {
    std::string preset = "balanced", backend = "auto", device, out = "locomotion.cynlmm";
    std::vector<std::string> bvhFiles;
    float bvhScale = 0.01f;
    bool bvhZup = false, procedural = true, quiet = false;
    uint64_t seed = 1234;
    uint32_t threads = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--preset") preset = next("--preset");
        else if (a == "--backend") backend = next("--backend");
        else if (a == "--device") device = next("--device");
        else if (a == "--bvh") bvhFiles.emplace_back(next("--bvh"));
        else if (a == "--bvh-scale") bvhScale = std::strtof(next("--bvh-scale"), nullptr);
        else if (a == "--bvh-zup") bvhZup = true;
        else if (a == "--no-procedural") procedural = false;
        else if (a == "--seed") seed = std::strtoull(next("--seed"), nullptr, 10);
        else if (a == "--threads") threads = static_cast<uint32_t>(std::strtoul(next("--threads"), nullptr, 10));
        else if (a == "--out") out = next("--out");
        else if (a == "--quiet") quiet = true;
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else {
            std::fprintf(stderr, "error: unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }

    cynlmm::bake::BakePreset p;
    if (preset == "tiny") p = cynlmm::bake::BakePreset::Tiny;
    else if (preset == "balanced") p = cynlmm::bake::BakePreset::Balanced;
    else { std::fprintf(stderr, "error: --preset tiny|balanced\n"); return 2; }
    cynlmm::bake::BakeConfig cfg = cynlmm::bake::BakeConfig::fromPreset(p);
    if (backend == "auto") cfg.backend = cynlmm::bake::BakeBackend::Auto;
    else if (backend == "gpu") cfg.backend = cynlmm::bake::BakeBackend::Gpu;
    else if (backend == "cpu") cfg.backend = cynlmm::bake::BakeBackend::Cpu;
    else { std::fprintf(stderr, "error: --backend auto|gpu|cpu\n"); return 2; }
    cfg.gpuDevice = device;
    cfg.seed = seed;
    if (!quiet) {
        cfg.log = [](const std::string& s) { std::cout << s << std::endl; };
    }
    if (threads > 0) {
        cynnl::setThreadCount(threads);
    }
    if (!procedural && bvhFiles.empty()) {
        std::fprintf(stderr, "error: --no-procedural needs at least one --bvh\n");
        return 2;
    }

    cynlmm::MocapDatabase db;
    std::string source;
    if (procedural) {
        auto r = cynlmm::generateLocomotionDatabase(cfg.procedural);
        if (!r.ok()) {
            std::fprintf(stderr, "error: %s\n", r.status().message.c_str());
            return 1;
        }
        db = std::move(r.value());
        source = "procedural";
    }
    for (const auto& f : bvhFiles) {
        auto clip = cynlmm::loadBvhFile(f);
        if (!clip.ok()) {
            std::fprintf(stderr, "error: %s: %s\n", f.c_str(), clip.status().message.c_str());
            return 1;
        }
        cynlmm::BvhImportOptions io;
        io.unitScale = bvhScale;
        io.zUp = bvhZup;
        io.clipName = f;
        auto imported = cynlmm::importBvhToDatabase(clip.value(), io);
        if (!imported.ok()) {
            std::fprintf(stderr, "error: %s: %s\n", f.c_str(), imported.status().message.c_str());
            return 1;
        }
        if (db.frameCount == 0) {
            db = std::move(imported.value());
        } else if (auto st = db.append(imported.value()); !st.ok()) {
            std::fprintf(stderr, "error: %s: %s\n", f.c_str(), st.message.c_str());
            return 1;
        }
        source += (source.empty() ? "bvh:" : "+bvh:") + f;
    }

    auto baked = cynlmm::bake::bake(db, cfg, source);
    if (!baked.ok()) {
        std::fprintf(stderr, "error: bake failed: %s\n", baked.status().message.c_str());
        return 1;
    }
    const auto& asset = baked.value().asset;
    if (auto st = cynlmm::saveAsset(asset, out); !st.ok()) {
        std::fprintf(stderr, "error: %s\n", st.message.c_str());
        return 1;
    }
    auto bytes = cynlmm::serializeAsset(asset);
    const double assetBytes = bytes.ok() ? static_cast<double>(bytes.value().size()) : 0.0;
    std::printf("wrote %s: %.1f KiB (%llu parameters), raw bank %.1f KiB, KNN matcher %.1f KiB (x%.1f)\n", out.c_str(),
                assetBytes / 1024.0, static_cast<unsigned long long>(asset.parameterCount()),
                static_cast<double>(asset.info.rawBankBytes) / 1024.0, static_cast<double>(asset.info.knnBytes) / 1024.0,
                assetBytes > 0.0 ? static_cast<double>(asset.info.knnBytes) / assetBytes : 0.0);
    std::printf("reconstruction %.2f deg / %.2f cm, projected %.2f deg / %.2f cm, bake %.1f s (%s)\n",
                asset.info.meanAngularErrorDeg, asset.info.meanPositionErrorCm, baked.value().projected.meanAngularErrorDeg,
                baked.value().projected.meanPositionErrorCm, asset.info.bakeSeconds, asset.info.backend.c_str());
    return 0;
}
