// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT
//
// cynlmm-bench: Learned Motion Matching vs classic (KNN) motion matching.
//
//   cynlmm-bench [--quick] [--asset <file.cynlmm>] [--preset tiny|balanced] [--threads <n>]
//                [--no-gpu] [--device <filter> ...] [--agents <n> ...] [--csv <results.csv>]
//                [--export-obj <scenario.obj>] [--export-csv <scenario.csv>]
//
//   1. Memory      .cynlmm asset vs raw bank + KNN structure (what classic MM keeps resident)
//   2. Search      one query: KNN (AABB-accelerated / brute force) vs Projector (+ Decompressor)
//   3. CPU         CpuLmmSession, 1 / 16 / 64 characters: microseconds per tick and per character
//   4. GPU         VkLmmSession, 1k / 10k agents per Vulkan device: GPU time per tick (timestamps)
//                  and wall-clock time of a synchronous tick (submit + wait)
//   5. Export      walk -> 180 deg turn -> run -> stop scenario as .obj (skeletons) / .csv (root, contacts)
//
// Without --asset, a "tiny" asset is baked on the CPU first (about 30 s).

#include "cynlmm/bake/baker.hpp"
#include "cynlmm/core/asset.hpp"
#include "cynlmm/core/cpu_session.hpp"
#include "cynlmm/core/debug_export.hpp"
#include "cynlmm/core/features.hpp"
#include "cynlmm/core/knn.hpp"
#include "cynlmm/core/procedural.hpp"
#include "cynlmm/version.hpp"

#include "cynnl/core/network.hpp"
#include "cynnl/core/thread_pool.hpp"

#if CYNLMM_BENCH_HAS_VULKAN
#include "cynlmm/vk/vk_session.hpp"
#include "cynnl/vk/headless_host.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace cynlmm;
using Clock = std::chrono::steady_clock;

double secondsSince(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Row {
    std::string section, name, unit;
    double value = 0.0;
};

std::vector<Row> g_rows;

void record(const std::string& section, const std::string& name, double value, const std::string& unit) {
    g_rows.push_back({section, name, unit, value});
}

DesiredMotion motionOf(uint32_t i, uint32_t phase) {
    const float a = 0.61f * static_cast<float>(i) + 1.3f * static_cast<float>(phase);
    const uint32_t g = (i + phase) % 4u;
    const float speed = g == 0u ? 0.0f : (g == 1u ? 1.4f : (g == 2u ? 3.0f : 5.0f));
    return {{std::sin(a) * speed, 0.0f, std::cos(a) * speed}, a};
}

double percentile(std::vector<double> v, double p) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    const size_t k = std::min(v.size() - 1, static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5));
    return v[k];
}

// ---------------------------------------------------------------------------------------------
// Classic MM reference: the bank the asset was baked from, its features and the KNN structure.
// ---------------------------------------------------------------------------------------------
struct Reference {
    MocapDatabase db;
    FeatureDatabase fdb;
    std::vector<float> normalized; // [frame][kFeatureDim] in the asset's matching space
    KnnMatcher matcher;
};

Result<Reference> buildReference(const LmmAsset& asset) {
    const bake::BakePreset preset = asset.info.preset == "balanced" ? bake::BakePreset::Balanced : bake::BakePreset::Tiny;
    const bake::BakeConfig cfg = bake::BakeConfig::fromPreset(preset);
    if (asset.info.source != "procedural") {
        std::printf("note: asset source '%s': the classic-MM reference uses the procedural bank of preset %s\n",
                    asset.info.source.c_str(), bake::presetName(preset));
    }
    Reference ref;
    auto db = generateLocomotionDatabase(cfg.procedural);
    if (!db.ok()) {
        return db.status();
    }
    ref.db = std::move(db.value());
    auto fdb = buildFeatureDatabase(ref.db);
    if (!fdb.ok()) {
        return fdb.status();
    }
    ref.fdb = std::move(fdb.value());
    const uint32_t n = ref.fdb.frameCount;
    ref.normalized.resize(static_cast<size_t>(n) * kFeatureDim);
    for (uint32_t f = 0; f < n; ++f) {
        asset.features.normalize(ref.fdb.feature(f), {ref.normalized.data() + static_cast<size_t>(f) * kFeatureDim, kFeatureDim});
    }
    auto m = KnnMatcher::build(ref.normalized, n, kFeatureDim, ref.fdb.matchable);
    if (!m.ok()) {
        return m.status();
    }
    ref.matcher = std::move(m.value());
    return ref;
}

// ---------------------------------------------------------------------------------------------
// 1. Memory
// ---------------------------------------------------------------------------------------------
void benchMemory(const LmmAsset& asset, const Reference& ref) {
    auto bytes = serializeAsset(asset);
    const double assetKiB = bytes.ok() ? static_cast<double>(bytes.value().size()) / 1024.0 : 0.0;
    const double rawKiB = static_cast<double>(ref.db.rawBytes()) / 1024.0;
    const double knnKiB = static_cast<double>(ref.matcher.memoryBytes()) / 1024.0;
    const double classicKiB = rawKiB + knnKiB;
    std::printf("\n== 1. Memory (resident data) ==\n");
    std::printf("  bank                  %u frames (%.1f s at 60 Hz)\n", ref.fdb.frameCount,
                static_cast<double>(ref.fdb.frameCount) / 60.0);
    std::printf("  classic MM            %9.1f KiB  (raw bank %.1f KiB + KNN features/AABB %.1f KiB)\n", classicKiB,
                rawKiB, knnKiB);
    std::printf("  LMM .cynlmm asset     %9.1f KiB  (%llu parameters: Decompressor + Stepper + Projector)\n", assetKiB,
                static_cast<unsigned long long>(asset.parameterCount()));
    std::printf("  ratio                 x%.1f\n", assetKiB > 0.0 ? classicKiB / assetKiB : 0.0);
    record("memory", "classic_mm_kib", classicKiB, "KiB");
    record("memory", "lmm_asset_kib", assetKiB, "KiB");
    record("memory", "ratio", assetKiB > 0.0 ? classicKiB / assetKiB : 0.0, "x");
}

// ---------------------------------------------------------------------------------------------
// 2. One search: KNN vs Projector
// ---------------------------------------------------------------------------------------------
double g_knnSearchUs = 0.0;

Status benchSearch(const LmmAsset& asset, const Reference& ref, bool quick) {
    const uint32_t q = quick ? 400u : 4000u;
    std::mt19937 rng(7);
    std::normal_distribution<float> noise(0.0f, 0.35f);
    std::vector<uint32_t> candidates;
    for (uint32_t f = 0; f < ref.fdb.frameCount; ++f) {
        if (ref.fdb.matchable[f]) {
            candidates.push_back(f);
        }
    }
    if (candidates.empty()) {
        return Status::error(StatusCode::InvalidArgument, "bench: no matchable frame");
    }
    std::vector<float> queries(static_cast<size_t>(q) * kFeatureDim);
    for (uint32_t i = 0; i < q; ++i) {
        const uint32_t f = candidates[rng() % candidates.size()];
        for (uint32_t d = 0; d < kFeatureDim; ++d) {
            queries[static_cast<size_t>(i) * kFeatureDim + d] =
                ref.normalized[static_cast<size_t>(f) * kFeatureDim + d] + noise(rng);
        }
    }
    auto query = [&](uint32_t i) { return std::span<const float>(queries.data() + static_cast<size_t>(i) * kFeatureDim, kFeatureDim); };

    uint64_t sink = 0;
    auto t0 = Clock::now();
    for (uint32_t i = 0; i < q; ++i) {
        sink += ref.matcher.search(query(i)).index;
    }
    const double knnUs = secondsSince(t0) * 1e6 / q;
    const uint32_t qb = std::min(q, quick ? 100u : 400u);
    t0 = Clock::now();
    for (uint32_t i = 0; i < qb; ++i) {
        sink += ref.matcher.searchBruteForce(query(i)).index;
    }
    const double bruteUs = secondsSince(t0) * 1e6 / qb;

    auto wsP = cynnl::CpuInferWorkspace::create(asset.projector, 64);
    auto wsD = cynnl::CpuInferWorkspace::create(asset.decompressor, 64);
    if (!wsP.ok()) return wsP.status();
    if (!wsD.ok()) return wsD.status();
    float s[kStateDim];
    float y[kPoseDim];
    t0 = Clock::now();
    for (uint32_t i = 0; i < q; ++i) {
        if (auto st = asset.projector.infer(query(i), s, 1u, wsP.value(), true, 0); !st.ok()) return st;
    }
    const double projUs = secondsSince(t0) * 1e6 / q;
    t0 = Clock::now();
    for (uint32_t i = 0; i < q; ++i) {
        if (auto st = asset.projector.infer(query(i), s, 1u, wsP.value(), true, 0); !st.ok()) return st;
        if (auto st = asset.decompressor.infer(s, y, 1u, wsD.value(), true, 0); !st.ok()) return st;
    }
    const double projDecUs = secondsSince(t0) * 1e6 / q;
    std::vector<float> sb(64u * kStateDim);
    const uint32_t rounds = std::max(1u, q / 64u);
    t0 = Clock::now();
    for (uint32_t r = 0; r < rounds; ++r) {
        const size_t off = static_cast<size_t>((r * 64u) % (q - 63u)) * kFeatureDim;
        if (auto st = asset.projector.infer({queries.data() + off, 64u * kFeatureDim}, sb, 64u, wsP.value(), true, 0); !st.ok()) {
            return st;
        }
    }
    const double projBatchUs = secondsSince(t0) * 1e6 / (rounds * 64.0);
    g_knnSearchUs = knnUs;

    std::printf("\n== 2. One search (%u noisy queries, single thread) ==\n", q);
    std::printf("  KNN, AABB-accelerated (exact)    %8.2f us/query\n", knnUs);
    std::printf("  KNN, brute force                 %8.2f us/query\n", bruteUs);
    std::printf("  LMM Projector                    %8.2f us/query\n", projUs);
    std::printf("  LMM Projector + Decompressor     %8.2f us/query\n", projDecUs);
    std::printf("  LMM Projector, batch of 64       %8.2f us/query\n", projBatchUs);
    std::printf("  (checksum %llu)\n", static_cast<unsigned long long>(sink % 1000u));
    record("search", "knn_aabb_us", knnUs, "us");
    record("search", "knn_brute_us", bruteUs, "us");
    record("search", "projector_us", projUs, "us");
    record("search", "projector_decompressor_us", projDecUs, "us");
    record("search", "projector_batch64_us", projBatchUs, "us");
    return Status::success();
}

// ---------------------------------------------------------------------------------------------
// 3. CpuLmmSession latency
// ---------------------------------------------------------------------------------------------
Status benchCpuSessions(const std::shared_ptr<const LmmAsset>& asset, bool quick) {
    std::printf("\n== 3. CpuLmmSession (60 Hz ticks, search every 10 ticks, %u CPU threads) ==\n", cynnl::threadCount());
    std::printf("  %10s %12s %12s %12s %18s\n", "characters", "us/tick", "p99 us/tick", "us/char", "KNN search us/tick");
    const uint32_t ticks = quick ? 240u : 1800u;
    for (const uint32_t n : {1u, 16u, 64u}) {
        CpuSessionDesc d;
        d.maxCharacters = n;
        auto r = CpuLmmSession::create(asset, d);
        if (!r.ok()) {
            return r.status();
        }
        CpuLmmSession session = std::move(r.value());
        for (uint32_t i = 0; i < n; ++i) {
            auto id = session.addCharacter({static_cast<float>(i) * 2.0f, 0.0f, 0.0f}, 0.0f);
            if (!id.ok()) {
                return id.status();
            }
        }
        std::vector<double> samples;
        samples.reserve(ticks);
        for (uint32_t t = 0; t < 60u + ticks; ++t) {
            if (t % 90u == 0u) {
                for (uint32_t i = 0; i < n; ++i) {
                    if (auto st = session.setDesiredMotion(i, motionOf(i, t / 90u)); !st.ok()) {
                        return st;
                    }
                }
            }
            const auto t0 = Clock::now();
            if (auto st = session.tick(); !st.ok()) {
                return st;
            }
            if (t >= 60u) {
                samples.push_back(secondsSince(t0) * 1e6);
            }
        }
        const double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(samples.size());
        const double p99 = percentile(samples, 0.99);
        // Classic MM: the same staggered schedule (n / 10 searches per tick) costs at least this much
        // in KNN searches alone (no pose sampling, no inertialisation).
        const double knnTick = g_knnSearchUs * static_cast<double>(n) / 10.0;
        std::printf("  %10u %12.1f %12.1f %12.2f %18.1f\n", n, mean, p99, mean / n, knnTick);
        const std::string tag = std::to_string(n);
        record("cpu", "lmm_us_per_tick_" + tag, mean, "us");
        record("cpu", "lmm_p99_us_per_tick_" + tag, p99, "us");
        record("cpu", "lmm_us_per_char_" + tag, mean / n, "us");
        record("cpu", "knn_search_us_per_tick_" + tag, knnTick, "us");
    }
    return Status::success();
}

// ---------------------------------------------------------------------------------------------
// 4. VkLmmSession crowd
// ---------------------------------------------------------------------------------------------
#if CYNLMM_BENCH_HAS_VULKAN
Status benchGpuDevice(cynnl::vk::HeadlessHost& host, const std::shared_ptr<const LmmAsset>& asset,
                      const std::vector<uint32_t>& agentCounts, bool quick) {
    const auto& ctx = host.ctx();
    const std::string dev = ctx.capabilities().deviceName;
    const double periodNs = static_cast<double>(ctx.capabilities().timestampPeriodNs);
    const uint32_t ticks = quick ? 60u : 300u;
    VkQueryPool pool = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = ticks + 1u;
    if (ctx.table().vkCreateQueryPool(ctx.device(), &qi, ctx.allocationCallbacks(), &pool) != VK_SUCCESS) {
        pool = VK_NULL_HANDLE;
    }
    VkPipelineCache cache = VK_NULL_HANDLE;
    VkPipelineCacheCreateInfo pci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    if (ctx.table().vkCreatePipelineCache(ctx.device(), &pci, ctx.allocationCallbacks(), &cache) != VK_SUCCESS) {
        cache = VK_NULL_HANDLE;
    }
    std::printf("  %s\n", dev.c_str());
    std::printf("    %8s %10s %14s %14s %12s %10s %10s\n", "agents", "backend", "GPU ms/tick", "GPU us/agent",
                "wall ms/tick", "VRAM MiB", "create s");
    Status result = Status::success();
    for (const uint32_t n : agentCounts) {
        vk::VkSessionDesc d;
        d.maxAgents = n;
        d.pipelineCache = cache;
        const auto tc = Clock::now();
        auto r = vk::VkLmmSession::create(ctx, host.queue(), host.commandPool(), asset, d);
        const double createS = secondsSince(tc);
        if (!r.ok()) {
            result = r.status();
            break;
        }
        vk::VkLmmSession s = std::move(r.value());
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t side = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(n))));
            auto id = s.addAgent({static_cast<float>(i % side) * 2.0f, 0.0f, static_cast<float>(i / side) * 2.0f}, 0.0f);
            if (!id.ok()) {
                result = id.status();
                break;
            }
            (void)s.setDesiredMotion(id.value(), motionOf(i, 0));
        }
        if (!result.ok()) {
            break;
        }
        if (auto st = s.tick(host.queue(), host.commandPool(), 30); !st.ok()) { // warm-up
            result = st;
            break;
        }
        // GPU time: `ticks` ticks in one command buffer, a timestamp between every tick.
        double gpuMs = 0.0;
        if (pool != VK_NULL_HANDLE) {
            Status rec = Status::success();
            auto st = host.submitAndWait([&](VkCommandBuffer cmd) {
                ctx.table().vkCmdResetQueryPool(cmd, pool, 0, ticks + 1u);
                ctx.table().vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 0);
                for (uint32_t t = 0; t < ticks && rec.ok(); ++t) {
                    rec = s.recordTick(cmd);
                    ctx.table().vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, t + 1u);
                }
            });
            if (!rec.ok() || !st.ok()) {
                result = !rec.ok() ? rec : st;
                break;
            }
            std::vector<uint64_t> ts(ticks + 1u);
            if (ctx.table().vkGetQueryPoolResults(ctx.device(), pool, 0, ticks + 1u, ts.size() * sizeof(uint64_t),
                                                  ts.data(), sizeof(uint64_t),
                                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                std::vector<double> per(ticks);
                for (uint32_t t = 0; t < ticks; ++t) {
                    per[t] = static_cast<double>(ts[t + 1u] - ts[t]) * periodNs * 1e-6;
                }
                gpuMs = percentile(per, 0.5);
            }
        }
        // Wall clock of a synchronous tick (record + submit + wait), as a simple host would do it.
        const uint32_t wallTicks = quick ? 20u : 60u;
        const auto t0 = Clock::now();
        for (uint32_t t = 0; t < wallTicks; ++t) {
            if (t % 30u == 0u) {
                for (uint32_t i = 0; i < n; ++i) {
                    (void)s.setDesiredMotion(i, motionOf(i, 1u + t / 30u));
                }
            }
            if (auto st = s.tick(host.queue(), host.commandPool(), 1); !st.ok()) {
                result = st;
                break;
            }
        }
        if (!result.ok()) {
            break;
        }
        const double wallMs = secondsSince(t0) * 1e3 / wallTicks;
        std::vector<vk::GpuAgentPose> poses;
        if (auto st = s.readPoses(host.queue(), host.commandPool(), poses); !st.ok()) {
            result = st;
            break;
        }
        uint32_t finite = 0;
        for (const auto& p : poses) {
            finite += std::isfinite(p.rootPosition[0]) && std::isfinite(p.localRotations[kBoneCount - 1][0]) ? 1u : 0u;
        }
        const double mib = static_cast<double>(s.deviceBytes()) / (1024.0 * 1024.0);
        std::printf("    %8u %10s %14.3f %14.4f %12.3f %10.1f %10.2f%s\n", n, cynnl::executionBackendName(s.inferBackend()),
                    gpuMs, gpuMs * 1e3 / n, wallMs, mib, createS, finite == n ? "" : "  (NON-FINITE POSES)");
        const std::string tag = dev + "_" + std::to_string(n);
        record("gpu", "gpu_ms_per_tick_" + tag, gpuMs, "ms");
        record("gpu", "wall_ms_per_tick_" + tag, wallMs, "ms");
        record("gpu", "vram_mib_" + tag, mib, "MiB");
    }
    if (cache != VK_NULL_HANDLE) {
        ctx.table().vkDestroyPipelineCache(ctx.device(), cache, ctx.allocationCallbacks());
    }
    if (pool != VK_NULL_HANDLE) {
        ctx.table().vkDestroyQueryPool(ctx.device(), pool, ctx.allocationCallbacks());
    }
    return result;
}

void benchGpu(const std::shared_ptr<const LmmAsset>& asset, std::vector<std::string> filters,
              const std::vector<uint32_t>& agentCounts, bool quick) {
    std::printf("\n== 4. VkLmmSession crowd (search every 10 ticks, FK + world matrices) ==\n");
    const bool explicitFilters = !filters.empty();
    if (!explicitFilters) {
        filters = {"NVIDIA", "AMD", "Intel"};
    }
    std::vector<std::string> seen;
    for (const auto& f : filters) {
        cynnl::vk::HeadlessHostOptions o;
        o.deviceNameFilter = f;
        auto host = cynnl::vk::HeadlessHost::create(o);
        if (!host.ok()) {
            if (explicitFilters) {
                std::printf("  device '%s': %s\n", f.c_str(), host.status().message.c_str());
            }
            continue;
        }
        const std::string name = host.value()->ctx().capabilities().deviceName;
        if (std::find(seen.begin(), seen.end(), name) != seen.end()) {
            continue;
        }
        seen.push_back(name);
        if (auto st = benchGpuDevice(*host.value(), asset, agentCounts, quick); !st.ok()) {
            std::printf("    error: %s\n", st.message.c_str());
        }
    }
    if (seen.empty() && !explicitFilters) {
        cynnl::vk::HeadlessHostOptions o;
        auto host = cynnl::vk::HeadlessHost::create(o);
        if (!host.ok()) {
            std::printf("  no Vulkan device: %s\n", host.status().message.c_str());
            return;
        }
        if (auto st = benchGpuDevice(*host.value(), asset, agentCounts, quick); !st.ok()) {
            std::printf("    error: %s\n", st.message.c_str());
        }
    }
}
#endif

// ---------------------------------------------------------------------------------------------
// 5. Scenario export
// ---------------------------------------------------------------------------------------------
Status exportScenario(const std::shared_ptr<const LmmAsset>& asset, const std::string& objPath, const std::string& csvPath) {
    CpuSessionDesc d;
    d.maxCharacters = 1;
    auto r = CpuLmmSession::create(asset, d);
    if (!r.ok()) {
        return r.status();
    }
    CpuLmmSession session = std::move(r.value());
    if (auto id = session.addCharacter(); !id.ok()) {
        return id.status();
    }
    struct Phase {
        DesiredMotion motion;
        uint32_t ticks;
    };
    const Phase phases[] = {
        {{{0.0f, 0.0f, 1.4f}, 0.0f}, 150},        // walk +Z
        {{{0.0f, 0.0f, -1.4f}, kPi}, 150},        // 180 deg turn, walk back
        {{{0.0f, 0.0f, -5.0f}, kPi}, 150},        // run
        {{{0.0f, 0.0f, 0.0f}, kPi}, 120},         // stop
    };
    std::vector<WorldPose> frames;
    std::vector<float> rows;
    const std::vector<std::string> header = {"tick", "time_s", "phase", "root_x", "root_z", "yaw", "speed",
                                             "hips_y", "contact_l", "contact_r", "locked_l", "locked_r"};
    uint32_t tick = 0;
    for (uint32_t p = 0; p < 4u; ++p) {
        if (auto st = session.setDesiredMotion(0, phases[p].motion); !st.ok()) {
            return st;
        }
        for (uint32_t t = 0; t < phases[p].ticks; ++t, ++tick) {
            if (auto st = session.tick(); !st.ok()) {
                return st;
            }
            const CharacterPoseView v = session.pose(0);
            if (tick % 6u == 0u) {
                WorldPose wp{};
                std::copy(v.worldPositions.begin(), v.worldPositions.end(), wp.begin());
                frames.push_back(wp);
            }
            const float speed = std::hypot(v.rootVelocity.x, v.rootVelocity.z);
            const float row[] = {static_cast<float>(tick), static_cast<float>(tick) / 60.0f, static_cast<float>(p),
                                 v.rootPosition.x, v.rootPosition.z, yawOf(v.rootRotation), speed,
                                 v.worldPositions[1].y, v.contacts[0], v.contacts[1],
                                 v.footLocked[0] ? 1.0f : 0.0f, v.footLocked[1] ? 1.0f : 0.0f};
            rows.insert(rows.end(), std::begin(row), std::end(row));
        }
    }
    if (!objPath.empty()) {
        if (auto st = exportSkeletonObj(asset->skeleton, frames, objPath); !st.ok()) {
            return st;
        }
        std::printf("  wrote %s (%zu skeletons, every 6th tick)\n", objPath.c_str(), frames.size());
    }
    if (!csvPath.empty()) {
        if (auto st = exportCsv(csvPath, header, rows); !st.ok()) {
            return st;
        }
        std::printf("  wrote %s (%u ticks)\n", csvPath.c_str(), tick);
    }
    return Status::success();
}

void usage() {
    std::printf(
        "cynlmm-bench %s - Learned Motion Matching vs KNN motion matching\n"
        "usage: cynlmm-bench [options]\n"
        "  --quick                  short run (CI)\n"
        "  --asset <file>           .cynlmm to benchmark (default: bake a tiny asset on the CPU)\n"
        "  --preset tiny|balanced   preset baked when no --asset is given (default tiny)\n"
        "  --threads <n>            CPU threads (0 = all)\n"
        "  --no-gpu                 skip the Vulkan crowd benchmark\n"
        "  --device <filter>        Vulkan device name filter (repeatable; default NVIDIA, AMD, Intel)\n"
        "  --agents <n>             crowd size (repeatable; default 1000 and 10000, --quick: 1000)\n"
        "  --csv <file>             write every measurement as section,name,value,unit\n"
        "  --export-obj <file>      walk/turn/run/stop scenario skeletons (.obj)\n"
        "  --export-csv <file>      same scenario: root, speed, contacts per tick (.csv)\n",
        CYNLMM_VERSION);
}

} // namespace

int main(int argc, char** argv) {
    bool quick = false, gpu = true;
    std::string assetPath, preset = "tiny", csvPath, objOut, csvOut;
    std::vector<std::string> devices;
    std::vector<uint32_t> agents;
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
        if (a == "--quick") quick = true;
        else if (a == "--asset") assetPath = next("--asset");
        else if (a == "--preset") preset = next("--preset");
        else if (a == "--threads") threads = static_cast<uint32_t>(std::strtoul(next("--threads"), nullptr, 10));
        else if (a == "--no-gpu") gpu = false;
        else if (a == "--device") devices.emplace_back(next("--device"));
        else if (a == "--agents") agents.push_back(static_cast<uint32_t>(std::strtoul(next("--agents"), nullptr, 10)));
        else if (a == "--csv") csvPath = next("--csv");
        else if (a == "--export-obj") objOut = next("--export-obj");
        else if (a == "--export-csv") csvOut = next("--export-csv");
        else if (a == "-h" || a == "--help") { usage(); return 0; }
        else {
            std::fprintf(stderr, "error: unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (threads > 0) {
        cynnl::setThreadCount(threads);
    }
    if (agents.empty()) {
        agents = quick ? std::vector<uint32_t>{1000u} : std::vector<uint32_t>{1000u, 10000u};
    }

    std::printf("cynlmm-bench %s%s\n", CYNLMM_VERSION, quick ? " (quick)" : "");
    std::shared_ptr<const LmmAsset> asset;
    if (!assetPath.empty()) {
        auto r = loadAsset(assetPath);
        if (!r.ok()) {
            std::fprintf(stderr, "error: %s: %s\n", assetPath.c_str(), r.status().message.c_str());
            return 1;
        }
        asset = std::make_shared<const LmmAsset>(std::move(r.value()));
        std::printf("asset %s: preset %s, baked on %s in %.1f s\n", assetPath.c_str(), asset->info.preset.c_str(),
                    asset->info.backend.c_str(), static_cast<double>(asset->info.bakeSeconds));
    } else {
        bake::BakeConfig cfg = bake::BakeConfig::fromPreset(preset == "balanced" ? bake::BakePreset::Balanced : bake::BakePreset::Tiny);
        cfg.backend = bake::BakeBackend::Cpu;
        std::printf("baking a %s asset on the CPU (use --asset to skip)...\n", bake::presetName(cfg.preset));
        auto r = bake::bakeProcedural(cfg);
        if (!r.ok()) {
            std::fprintf(stderr, "error: bake failed: %s\n", r.status().message.c_str());
            return 1;
        }
        asset = std::make_shared<const LmmAsset>(std::move(r.value().asset));
    }
    std::printf("reconstruction %.2f deg / %.2f cm (Decompressor vs bank), stepper drift %.2f\n",
                static_cast<double>(asset->info.meanAngularErrorDeg), static_cast<double>(asset->info.meanPositionErrorCm),
                static_cast<double>(asset->info.maxStepperDrift));

    auto ref = buildReference(*asset);
    if (!ref.ok()) {
        std::fprintf(stderr, "error: reference bank: %s\n", ref.status().message.c_str());
        return 1;
    }
    benchMemory(*asset, ref.value());
    if (auto st = benchSearch(*asset, ref.value(), quick); !st.ok()) {
        std::fprintf(stderr, "error: search bench: %s\n", st.message.c_str());
        return 1;
    }
    if (auto st = benchCpuSessions(asset, quick); !st.ok()) {
        std::fprintf(stderr, "error: CPU session bench: %s\n", st.message.c_str());
        return 1;
    }
#if CYNLMM_BENCH_HAS_VULKAN
    if (gpu) {
        benchGpu(asset, devices, agents, quick);
    }
#else
    (void)gpu;
    std::printf("\n== 4. VkLmmSession crowd: not built (CYNLMM_ENABLE_VULKAN=OFF) ==\n");
#endif
    if (!objOut.empty() || !csvOut.empty()) {
        std::printf("\n== 5. Scenario export (walk -> 180 deg turn -> run -> stop) ==\n");
        if (auto st = exportScenario(asset, objOut, csvOut); !st.ok()) {
            std::fprintf(stderr, "error: export: %s\n", st.message.c_str());
            return 1;
        }
    }
    if (!csvPath.empty()) {
        std::ofstream f(csvPath);
        if (!f) {
            std::fprintf(stderr, "error: cannot write %s\n", csvPath.c_str());
            return 1;
        }
        f << "section,name,value,unit\n";
        for (const auto& r : g_rows) {
            f << r.section << ',' << r.name << ',' << r.value << ',' << r.unit << '\n';
        }
        std::printf("\nwrote %s (%zu measurements)\n", csvPath.c_str(), g_rows.size());
    }
    return 0;
}
