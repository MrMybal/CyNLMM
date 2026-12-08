// Copyright (c) 2026 CyNLMM Contributors
// SPDX-License-Identifier: MIT

#include "cynlmm/bake/baker.hpp"

#include "cynlmm/core/knn.hpp"
#include "cynlmm/core/math.hpp"
#include "cynlmm/core/skeleton.hpp"

#include "mlp_trainer.hpp"
#include "supervised.hpp"

#include "cynnl/core/thread_pool.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <numeric>
#include <sstream>

namespace cynlmm::bake {

using detail::MlpTrainer;
using detail::Rng;

const char* backendName(BakeBackend b) noexcept {
    switch (b) {
    case BakeBackend::Auto: return "auto";
    case BakeBackend::Cpu: return "cpu";
    case BakeBackend::Gpu: return "gpu";
    }
    return "unknown";
}

const char* presetName(BakePreset p) noexcept {
    switch (p) {
    case BakePreset::Tiny: return "tiny";
    case BakePreset::Balanced: return "balanced";
    }
    return "unknown";
}

BakeConfig BakeConfig::fromPreset(BakePreset preset) {
    BakeConfig c;
    c.preset = preset;
    if (preset == BakePreset::Tiny) {
        c.compressor = {64, 2};
        c.decompressor = {64, 2};
        c.stepper = {64, 2};
        c.projector = {64, 2};
        c.autoencoderIterations = 3000;
        c.autoencoderBatch = 256;
        c.decompressorRefineIterations = 800;
        c.stepperPretrainIterations = 1500;
        c.stepperRolloutIterations = 1200;
        c.rolloutFrames = 16;
        c.rolloutBatch = 64;
        c.projectorPairs = 30000;
        c.projectorIterations = 2500;
        c.supervisedBatch = 256;
        c.learningRate = 2e-3f;
        c.finalLearningRate = 2e-4f;
        c.procedural.scriptedDurationScale = 0.6f;
        c.procedural.randomSeconds = 40.0f;
        c.procedural.randomClipSeconds = 20.0f;
    }
    return c;
}

namespace {

void logLine(const BakeConfig& cfg, const std::string& s) {
    if (cfg.log) {
        cfg.log(s);
    }
}

Status checkShape(const NetworkShape& s, const char* what) {
    if (s.hiddenWidth < 16 || s.hiddenWidth > 128 || s.hiddenWidth % 16 != 0 || s.hiddenLayers < 1 || s.hiddenLayers > 6) {
        return Status::error(StatusCode::InvalidArgument,
                             std::string("bake: invalid ") + what + " shape (width: multiple of 16 in [16, 128], layers: [1, 6])");
    }
    return Status::success();
}

cynnl::NetworkConfig makeConfig(uint32_t in, uint32_t out, const NetworkShape& shape, uint64_t seed, float lr,
                                uint32_t networkCount = 1, float outputInitScale = 1.0f) {
    cynnl::NetworkConfig c;
    c.encoding = cynnl::EncodingConfig::makeIdentity(in);
    c.mlp.hiddenWidth = shape.hiddenWidth;
    c.mlp.hiddenLayers = shape.hiddenLayers;
    c.mlp.outputDim = out;
    c.mlp.hiddenActivation = cynnl::Activation::SiLU;
    c.mlp.outputActivation = cynnl::Activation::None;
    c.mlp.outputLayerInitScale = outputInitScale;
    c.loss = cynnl::LossType::L2;
    c.optimizer.type = cynnl::OptimizerType::Adam;
    c.optimizer.learningRate = lr;
    c.optimizer.encodingLearningRate = lr;
    c.optimizer.beta1 = 0.9f;
    c.optimizer.beta2 = 0.999f;
    c.optimizer.epsilon = 1e-8f;
    c.optimizer.weightDecay = 0.0f;
    c.optimizer.lossScale = 1.0f;
    c.optimizer.dynamicLossScale = false;
    c.ema.enabled = true;
    c.ema.decay = 0.995f;
    c.ema.biasCorrectedWarmup = true;
    c.networkCount = networkCount;
    c.seed = seed;
    return c;
}

// Restarts Adam (moments, step count) after a re-parameterisation of the weights.
void resetOptimizer(cynnl::CpuNetwork& net) {
    for (auto& st : net.mlpOptimStates()) {
        st.init(net.mlpParamsPerNetwork(), net.config().optimizer);
        st.currentLossScale = 1.0f;
    }
}

// Folds z = z^ * sigma + mu into the latent inputs [kFeatureDim, kStateDim) of the first layer,
// for the master and the EMA weights (the network then takes the normalised latent z^).
void foldLatentNormalization(cynnl::CpuNetwork& dec, const Normalization& latent) {
    const auto layer0 = dec.mlp().layers()[0];
    const bool bias = dec.config().mlp.useBias;
    for (auto* params : {&dec.mlpMasterParams(), &dec.mlpEmaParams()}) {
        float* p = params->data();
        for (uint32_t o = 0; o < layer0.outDim; ++o) {
            float* w = p + layer0.weightOffset + static_cast<size_t>(o) * layer0.inDim;
            double shift = 0.0;
            for (uint32_t k = 0; k < kLatentDim; ++k) {
                const uint32_t i = kFeatureDim + k;
                shift += static_cast<double>(w[i]) * latent.mean[k];
                w[i] *= latent.scale[k];
            }
            if (bias) {
                p[layer0.biasOffset + o] += static_cast<float>(shift);
            }
        }
    }
    dec.syncDerivedWeights();
    resetOptimizer(dec);
}

struct TrainingData {
    uint32_t n = 0;
    std::vector<float> xhat;    // [n][27]
    std::vector<float> yhat;    // [n][128]
    std::vector<float> states;  // [n][59] = [x^, z^] (after the autoencoder)
    std::vector<uint32_t> pairFrames;   // f with f + 1 in the same clip
};

double meanOf(const std::vector<float>& v, size_t from) {
    if (v.size() <= from) {
        return v.empty() ? 0.0 : v.back();
    }
    double s = 0.0;
    for (size_t i = from; i < v.size(); ++i) {
        s += v[i];
    }
    return s / static_cast<double>(v.size() - from);
}

size_t tailStart(size_t count) { return count - std::max<size_t>(1, count / 20); }

// ---------------------------------------------------------------------------------------------
// 2. Autoencoder: Compressor (2 block networks summed) + Decompressor.
// ---------------------------------------------------------------------------------------------
Result<float> trainAutoencoder(const BakeConfig& cfg, const TrainingData& td, cynnl::CpuNetwork& comp,
                               cynnl::CpuNetwork& dec, std::vector<float>& latentsRaw) {
    constexpr uint32_t kBlock = kPoseDim / 2; // 64
    MlpTrainer tc(comp), td_(dec);
    const uint32_t B = std::max(1u, std::min<uint32_t>(cfg.autoencoderBatch, static_cast<uint32_t>(td.pairFrames.size())));
    const uint32_t S = 2u * B;
    std::vector<float> blk0(static_cast<size_t>(S) * kBlock), blk1(blk0.size());
    std::vector<float> z0(static_cast<size_t>(S) * kLatentDim), z1(z0.size()), z(z0.size()), dz(z0.size());
    std::vector<float> decIn(static_cast<size_t>(S) * kStateDim), dDecIn(decIn.size());
    std::vector<float> yp(static_cast<size_t>(S) * kPoseDim), yt(yp.size()), dyp(yp.size());
    std::vector<uint32_t> frames(S);
    Rng rng(cfg.seed * 7919u + 11u);
    const float velWeight = 1.0f;
    const float invS = 1.0f / (static_cast<float>(S) * kPoseDim);
    const float invB = 1.0f / (static_cast<float>(B) * kPoseDim);
    const float invZ = 1.0f / (static_cast<float>(S) * kLatentDim);
    const float invBZ = 1.0f / (static_cast<float>(B) * kLatentDim);
    std::vector<float> losses;
    losses.reserve(cfg.autoencoderIterations);
    for (uint32_t it = 0; it < cfg.autoencoderIterations; ++it) {
        const float lr = detail::scheduledLearningRate(cfg.learningRate, cfg.finalLearningRate, it, cfg.autoencoderIterations);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t f = td.pairFrames[rng.below(static_cast<uint32_t>(td.pairFrames.size()))];
            frames[2 * b] = f;
            frames[2 * b + 1] = f + 1;
        }
        for (uint32_t s = 0; s < S; ++s) {
            const float* y = td.yhat.data() + static_cast<size_t>(frames[s]) * kPoseDim;
            std::copy(y, y + kBlock, blk0.data() + static_cast<size_t>(s) * kBlock);
            std::copy(y + kBlock, y + kPoseDim, blk1.data() + static_cast<size_t>(s) * kBlock);
            std::copy(y, y + kPoseDim, yt.data() + static_cast<size_t>(s) * kPoseDim);
        }
        tc.forward(0, blk0, z0, S, 0);
        tc.forward(1, blk1, z1, S, 1);
        for (size_t i = 0; i < z.size(); ++i) {
            z[i] = z0[i] + z1[i];
        }
        for (uint32_t s = 0; s < S; ++s) {
            float* d = decIn.data() + static_cast<size_t>(s) * kStateDim;
            const float* x = td.xhat.data() + static_cast<size_t>(frames[s]) * kFeatureDim;
            std::copy(x, x + kFeatureDim, d);
            std::copy(z.data() + static_cast<size_t>(s) * kLatentDim, z.data() + static_cast<size_t>(s + 1) * kLatentDim,
                      d + kFeatureDim);
        }
        td_.forward(0, decIn, yp, S, 0);
        // Pose reconstruction + pose velocity losses.
        double loss = 0.0;
        for (size_t i = 0; i < yp.size(); ++i) {
            const float e = yp[i] - yt[i];
            loss += static_cast<double>(e) * e * invS;
            dyp[i] = 2.0f * e * invS;
        }
        for (uint32_t b = 0; b < B; ++b) {
            const size_t a = static_cast<size_t>(2 * b) * kPoseDim, c = a + kPoseDim;
            for (uint32_t k = 0; k < kPoseDim; ++k) {
                const float dv = (yp[c + k] - yp[a + k]) - (yt[c + k] - yt[a + k]);
                loss += static_cast<double>(velWeight) * dv * dv * invB;
                const float g = 2.0f * velWeight * dv * invB;
                dyp[c + k] += g;
                dyp[a + k] -= g;
            }
        }
        td_.backward(0, dyp, dDecIn);
        // Latent regularisation: L2 + temporal smoothness.
        for (uint32_t s = 0; s < S; ++s) {
            for (uint32_t k = 0; k < kLatentDim; ++k) {
                const size_t i = static_cast<size_t>(s) * kLatentDim + k;
                loss += static_cast<double>(cfg.latentL2) * z[i] * z[i] * invZ;
                dz[i] = dDecIn[static_cast<size_t>(s) * kStateDim + kFeatureDim + k] + 2.0f * cfg.latentL2 * z[i] * invZ;
            }
        }
        for (uint32_t b = 0; b < B; ++b) {
            const size_t a = static_cast<size_t>(2 * b) * kLatentDim, c = a + kLatentDim;
            for (uint32_t k = 0; k < kLatentDim; ++k) {
                const float d = z[c + k] - z[a + k];
                loss += static_cast<double>(cfg.latentSmoothness) * d * d * invBZ;
                const float g = 2.0f * cfg.latentSmoothness * d * invBZ;
                dz[c + k] += g;
                dz[a + k] -= g;
            }
        }
        tc.backward(0, dz, {});
        tc.backward(1, dz, {});
        const bool okD = td_.step(lr);
        const bool okC = tc.step(lr);
        if (!okD || !okC || !std::isfinite(loss)) {
            return Status::error(StatusCode::OutOfRange, "bake: autoencoder diverged (non-finite gradients)");
        }
        losses.push_back(static_cast<float>(loss));
        if (cfg.log && (it % 500 == 0 || it + 1 == cfg.autoencoderIterations)) {
            std::ostringstream o;
            o << "  autoencoder " << it + 1 << "/" << cfg.autoencoderIterations << " loss " << loss;
            cfg.log(o.str());
        }
    }
    tc.finalizeEma();
    td_.finalizeEma();
    // Latents of every frame (EMA weights).
    const uint32_t n = td.n;
    std::vector<float> all0(static_cast<size_t>(n) * kBlock), all1(all0.size());
    for (uint32_t f = 0; f < n; ++f) {
        const float* y = td.yhat.data() + static_cast<size_t>(f) * kPoseDim;
        std::copy(y, y + kBlock, all0.data() + static_cast<size_t>(f) * kBlock);
        std::copy(y + kBlock, y + kPoseDim, all1.data() + static_cast<size_t>(f) * kBlock);
    }
    std::vector<float> l1(static_cast<size_t>(n) * kLatentDim);
    latentsRaw.assign(l1.size(), 0.0f);
    comp.infer(all0, latentsRaw, n, true, cynnl::CpuPrecisionMode::Fp32, 0);
    comp.infer(all1, l1, n, true, cynnl::CpuPrecisionMode::Fp32, 1);
    for (size_t i = 0; i < l1.size(); ++i) {
        latentsRaw[i] += l1[i];
    }
    return static_cast<float>(meanOf(losses, tailStart(losses.size())));
}

// ---------------------------------------------------------------------------------------------
// 3b. Stepper rollout (back-propagation through time).
// ---------------------------------------------------------------------------------------------
Result<float> trainStepperRollout(const BakeConfig& cfg, const TrainingData& td, const std::vector<uint32_t>& windows,
                                  const Normalization& delta, cynnl::CpuNetwork& stepper) {
    if (cfg.stepperRolloutIterations == 0 || windows.empty()) {
        return 0.0f;
    }
    const uint32_t T = std::clamp(cfg.rolloutFrames, 2u, 64u);
    const uint32_t W = std::max(1u, cfg.rolloutBatch);
    MlpTrainer tr(stepper);
    std::vector<std::vector<float>> st(T + 1, std::vector<float>(static_cast<size_t>(W) * kStateDim));
    std::vector<std::vector<float>> dOut(T, std::vector<float>(static_cast<size_t>(W) * kStateDim));
    std::vector<float> g(static_cast<size_t>(W) * kStateDim), dd(g.size()), dS(g.size());
    std::vector<uint32_t> start(W);
    Rng rng(cfg.seed * 104729u + 3u);
    const float velWeight = 1.0f;
    const float inv = 1.0f / (static_cast<float>(W) * kStateDim * T);
    const float lr0 = cfg.learningRate * 0.5f, lr1 = cfg.finalLearningRate * 0.5f;
    std::vector<float> losses;
    losses.reserve(cfg.stepperRolloutIterations);
    auto gt = [&](uint32_t w, uint32_t t) { return td.states.data() + static_cast<size_t>(start[w] + t) * kStateDim; };
    const uint32_t maxWarmup = cfg.rolloutWarmupFrames;
    std::vector<float> warmIn(static_cast<size_t>(W) * kStateDim), warmOut(warmIn.size());
    for (uint32_t it = 0; it < cfg.stepperRolloutIterations; ++it) {
        const float lr = detail::scheduledLearningRate(lr0, lr1, it, cfg.stepperRolloutIterations);
        // Push-forward: half of the iterations start from the Stepper's OWN state after `warm`
        // free frames (no gradient), so the 16-frame BPTT window teaches it to recover from its
        // own drift; the loss compares with the bank from frame `warm` on.
        const uint32_t warm = (maxWarmup > 0 && (it % 2u) == 1u) ? 1u + rng.below(maxWarmup) : 0u;
        for (uint32_t w = 0; w < W; ++w) {
            start[w] = windows[rng.below(static_cast<uint32_t>(windows.size()))];
            std::copy(gt(w, 0), gt(w, 0) + kStateDim, warmIn.data() + static_cast<size_t>(w) * kStateDim);
        }
        for (uint32_t t = 0; t < warm; ++t) {
            tr.inferMaster(warmIn, warmOut, W, 0);
            for (uint32_t w = 0; w < W; ++w) {
                const size_t o = static_cast<size_t>(w) * kStateDim;
                for (uint32_t k = 0; k < kStateDim; ++k) {
                    warmIn[o + k] += warmOut[o + k] * delta.scale[k] + delta.mean[k];
                }
            }
        }
        for (uint32_t w = 0; w < W; ++w) {
            start[w] += warm;
            std::copy_n(warmIn.data() + static_cast<size_t>(w) * kStateDim, kStateDim, st[0].data() + static_cast<size_t>(w) * kStateDim);
            // Perturbed start (half of the windows): the Stepper learns to return to the data
            // manifold instead of drifting away from it.
            if (warm == 0 && w % 2 == 1) {
                const float amp = cfg.rolloutStartNoise * rng.uniform();
                for (uint32_t k = 0; k < kStateDim; ++k) {
                    st[0][static_cast<size_t>(w) * kStateDim + k] += amp * rng.normal();
                }
            }
        }
        for (uint32_t t = 0; t < T; ++t) {
            tr.forward(t, st[t], dOut[t], W, 0);
            for (uint32_t w = 0; w < W; ++w) {
                const size_t o = static_cast<size_t>(w) * kStateDim;
                for (uint32_t k = 0; k < kStateDim; ++k) {
                    st[t + 1][o + k] = st[t][o + k] + dOut[t][o + k] * delta.scale[k] + delta.mean[k];
                }
            }
        }
        double loss = 0.0;
        std::fill(g.begin(), g.end(), 0.0f);
        for (uint32_t tt = T; tt-- > 0;) {
            // g = dL/ds_{tt+1} (future terms) + position loss of s_{tt+1}.
            for (uint32_t w = 0; w < W; ++w) {
                const size_t o = static_cast<size_t>(w) * kStateDim;
                const float* a = gt(w, tt);
                const float* b = gt(w, tt + 1);
                for (uint32_t k = 0; k < kStateDim; ++k) {
                    const float e = st[tt + 1][o + k] - b[k];
                    loss += static_cast<double>(e) * e * inv;
                    g[o + k] += 2.0f * e * inv;
                    const float v = (st[tt + 1][o + k] - st[tt][o + k]) - (b[k] - a[k]);
                    loss += static_cast<double>(velWeight) * v * v * inv;
                    dd[o + k] = (g[o + k] + 2.0f * velWeight * v * inv) * delta.scale[k];
                }
            }
            tr.backward(tt, dd, dS);
            for (size_t i = 0; i < g.size(); ++i) {
                g[i] += dS[i];
            }
        }
        if (!tr.step(lr) || !std::isfinite(loss)) {
            return Status::error(StatusCode::OutOfRange, "bake: stepper rollout diverged (non-finite gradients)");
        }
        losses.push_back(static_cast<float>(loss));
        if (cfg.log && (it % 250 == 0 || it + 1 == cfg.stepperRolloutIterations)) {
            std::ostringstream o;
            o << "  stepper rollout " << it + 1 << "/" << cfg.stepperRolloutIterations << " loss " << loss;
            cfg.log(o.str());
        }
    }
    tr.finalizeEma();
    return static_cast<float>(meanOf(losses, tailStart(losses.size())));
}

// Normalised RMS error after `frames` free Stepper steps, worst over up to 32 windows.
float measureStepperDrift(const LmmAsset& asset, const TrainingData& td, const FeatureDatabase& fdb, uint32_t frames) {
    std::vector<uint32_t> starts;
    for (uint32_t f = 0; f + frames < td.n; f += 37) {
        if (f + frames < fdb.clipEnd[f]) {
            starts.push_back(f);
        }
    }
    if (starts.empty()) {
        return 0.0f;
    }
    if (starts.size() > 32) {
        std::vector<uint32_t> pick;
        const size_t step = starts.size() / 32;
        for (size_t i = 0; i < 32; ++i) {
            pick.push_back(starts[i * step]);
        }
        starts.swap(pick);
    }
    const uint32_t W = static_cast<uint32_t>(starts.size());
    std::vector<float> s(static_cast<size_t>(W) * kStateDim), d(s.size());
    for (uint32_t w = 0; w < W; ++w) {
        std::copy_n(td.states.data() + static_cast<size_t>(starts[w]) * kStateDim, kStateDim, s.data() + static_cast<size_t>(w) * kStateDim);
    }
    for (uint32_t t = 0; t < frames; ++t) {
        asset.stepper.infer(s, d, W, true, cynnl::CpuPrecisionMode::Fp32, 0);
        for (uint32_t w = 0; w < W; ++w) {
            for (uint32_t k = 0; k < kStateDim; ++k) {
                const size_t i = static_cast<size_t>(w) * kStateDim + k;
                s[i] += d[i] * asset.delta.scale[k] + asset.delta.mean[k];
            }
        }
    }
    float worst = 0.0f;
    for (uint32_t w = 0; w < W; ++w) {
        const float* gt = td.states.data() + static_cast<size_t>(starts[w] + frames) * kStateDim;
        double e = 0.0;
        for (uint32_t k = 0; k < kStateDim; ++k) {
            const float v = s[static_cast<size_t>(w) * kStateDim + k] - gt[k];
            e += static_cast<double>(v) * v;
        }
        const float rms = static_cast<float>(std::sqrt(e / kStateDim));
        worst = std::isfinite(rms) ? std::max(worst, rms) : 1e30f;
    }
    return worst;
}

// ---------------------------------------------------------------------------------------------
// 4. Projector training pairs from the classic matcher.
// ---------------------------------------------------------------------------------------------
Status buildProjectorPairs(const BakeConfig& cfg, const TrainingData& td, const FeatureDatabase& fdb,
                           const KnnMatcher& matcher, std::vector<float>& queries, std::vector<float>& targets,
                           uint32_t& pairCount) {
    std::vector<uint32_t> matchable;
    for (uint32_t f = 0; f < td.n; ++f) {
        if (fdb.matchable[f]) {
            matchable.push_back(f);
        }
    }
    if (matchable.empty()) {
        return Status::error(StatusCode::InvalidArgument, "bake: the bank has no matchable frame (clips shorter than 0.6 s?)");
    }
    const uint32_t P = std::max(1u, cfg.projectorPairs);
    pairCount = P;
    queries.assign(static_cast<size_t>(P) * kFeatureDim, 0.0f);
    targets.assign(static_cast<size_t>(P) * kStateDim, 0.0f);
    const uint64_t seed = cfg.seed * 1299709u + 5u;
    const uint32_t M = static_cast<uint32_t>(matchable.size());
    cynnl::parallelFor(P, [&](uint32_t b, uint32_t e, uint32_t) {
        for (uint32_t i = b; i < e; ++i) {
            Rng rng(seed + 0x632BE59BD9B4E019ull * (i + 1ull));
            const uint32_t f = matchable[rng.below(M)];
            float* q = queries.data() + static_cast<size_t>(i) * kFeatureDim;
            std::copy_n(td.xhat.data() + static_cast<size_t>(f) * kFeatureDim, kFeatureDim, q);
            const float mode = rng.uniform();
            if (mode < 0.15f) {
                // Exact bank query.
            } else if (mode < 0.6f) {
                const float sigma = rng.uniform();
                const float amp = sigma * sigma;
                for (uint32_t k = 0; k < kFeatureDim; ++k) {
                    q[k] += amp * rng.normal();
                }
            } else {
                // Desired trajectory of another frame (what a controller asks for), blended.
                const uint32_t g = matchable[rng.below(M)];
                const float a = rng.uniform();
                const float* xg = td.xhat.data() + static_cast<size_t>(g) * kFeatureDim;
                for (uint32_t k = kFeatureTrajPos; k < kFeatureDim; ++k) {
                    q[k] = q[k] + a * (xg[k] - q[k]) + 0.1f * rng.uniform() * rng.normal();
                }
            }
            const KnnMatch m = matcher.search({q, kFeatureDim});
            const uint32_t k = m.valid() ? m.index : f;
            std::copy_n(td.states.data() + static_cast<size_t>(k) * kStateDim, kStateDim,
                        targets.data() + static_cast<size_t>(i) * kStateDim);
        }
    }, 256u);
    return Status::success();
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------------------------
ReconstructionReport evaluateReconstruction(const LmmAsset& asset, const MocapDatabase& db, std::span<const float> states,
                                            std::span<const uint32_t> frames) {
    ReconstructionReport r;
    const uint32_t n = static_cast<uint32_t>(frames.size());
    if (n == 0 || states.size() < static_cast<size_t>(n) * kStateDim || db.boneCount() != kBoneCount) {
        return r;
    }
    auto fdbR = buildFeatureDatabase(db);
    if (!fdbR.ok()) {
        return r;
    }
    const FeatureDatabase& fdb = fdbR.value();
    std::vector<float> yn(static_cast<size_t>(n) * kPoseDim);
    asset.decompressor.infer(states.first(static_cast<size_t>(n) * kStateDim), yn, n, true, cynnl::CpuPrecisionMode::Fp32, 0);

    struct Acc {
        double ang = 0.0, pos = 0.0, maxPos = 0.0, vel = 0.0;
        uint64_t contactsOk = 0;
        std::vector<float> angles;
    };
    const uint32_t workers = std::max(1u, cynnl::parallelWorkerCount(n, 64u));
    std::vector<Acc> acc(workers);
    cynnl::parallelForWorkers(n, workers, [&](uint32_t b, uint32_t e, uint32_t w) {
        Acc& a = acc[w];
        std::array<float, kPoseDim> y{};
        DecodedPose dp;
        std::array<Vec3, kBoneCount> gtLp{}, wpA{}, wpB{};
        std::array<Quat, kBoneCount> gtLr{}, wrA{}, wrB{};
        for (uint32_t i = b; i < e; ++i) {
            const uint32_t f = frames[i];
            asset.pose.denormalize({yn.data() + static_cast<size_t>(i) * kPoseDim, kPoseDim}, y);
            decodePose(asset.skeleton, y, dp);
            const auto lp = db.framePositions(f);
            const auto lr = db.frameRotations(f);
            std::copy(lp.begin(), lp.end(), gtLp.begin());
            std::copy(lr.begin(), lr.end(), gtLr.begin());
            gtLp[0] = Vec3{};
            gtLr[0] = Quat{};
            for (uint32_t bone = 1; bone < kBoneCount; ++bone) {
                const float d = std::min(1.0f, std::fabs(dot(normalize(gtLr[bone]), normalize(dp.localRotations[bone]))));
                const float deg = 2.0f * std::acos(d) * (180.0f / kPi);
                a.ang += deg;
                a.angles.push_back(deg);
            }
            forwardKinematics(asset.skeleton, gtLp, gtLr, wpA, wrA);
            forwardKinematics(asset.skeleton, dp.localPositions, dp.localRotations, wpB, wrB);
            for (uint32_t bone = 1; bone < kBoneCount; ++bone) {
                const double cm = 100.0 * length(wpA[bone] - wpB[bone]);
                a.pos += cm;
                a.maxPos = std::max(a.maxPos, cm);
            }
            const float* gy = fdb.poses.data() + static_cast<size_t>(f) * kPoseDim;
            for (uint32_t s = 0; s < 2; ++s) {
                a.contactsOk += ((dp.contacts[s] > 0.5f) == (db.contacts[static_cast<size_t>(f) * 2 + s] != 0)) ? 1u : 0u;
            }
            const float vx = dp.rootVelocity.x - gy[kPoseRootVel], vz = dp.rootVelocity.z - gy[kPoseRootVel + 1];
            a.vel += std::sqrt(vx * vx + vz * vz);
        }
    });
    Acc total;
    for (auto& a : acc) {
        total.ang += a.ang;
        total.pos += a.pos;
        total.maxPos = std::max(total.maxPos, a.maxPos);
        total.vel += a.vel;
        total.contactsOk += a.contactsOk;
        total.angles.insert(total.angles.end(), a.angles.begin(), a.angles.end());
    }
    const double joints = static_cast<double>(n) * (kBoneCount - 1);
    r.meanAngularErrorDeg = static_cast<float>(total.ang / joints);
    r.meanPositionErrorCm = static_cast<float>(total.pos / joints);
    r.maxPositionErrorCm = static_cast<float>(total.maxPos);
    r.contactAccuracy = static_cast<float>(static_cast<double>(total.contactsOk) / (2.0 * n));
    r.rootVelocityErrorMs = static_cast<float>(total.vel / n);
    if (!total.angles.empty()) {
        const size_t k = std::min(total.angles.size() - 1, static_cast<size_t>(0.95 * static_cast<double>(total.angles.size())));
        std::nth_element(total.angles.begin(), total.angles.begin() + static_cast<ptrdiff_t>(k), total.angles.end());
        r.p95AngularErrorDeg = total.angles[k];
    }
    return r;
}

// ---------------------------------------------------------------------------------------------
// bake
// ---------------------------------------------------------------------------------------------
Result<BakeOutput> bake(const MocapDatabase& db, const BakeConfig& cfgIn, const std::string& source) {
    const auto t0 = std::chrono::steady_clock::now();
    BakeConfig cfg = cfgIn;
    cfg.rolloutFrames = std::clamp(cfg.rolloutFrames, 2u, 64u);
    for (auto [shape, name] : {std::pair{&cfg.compressor, "compressor"}, std::pair{&cfg.decompressor, "decompressor"},
                               std::pair{&cfg.stepper, "stepper"}, std::pair{&cfg.projector, "projector"}}) {
        if (auto st = checkShape(*shape, name); !st.ok()) {
            return st;
        }
    }
    if (auto st = db.validate(); !st.ok()) {
        return st;
    }

    // Backend for the supervised stages.
    std::unique_ptr<detail::ISupervisedBackend> backend;
    if (cfg.backend == BakeBackend::Gpu || cfg.backend == BakeBackend::Auto) {
#if CYNLMM_HAS_VULKAN_BAKER
        auto gpu = detail::createGpuSupervisedBackend(cfg.gpuDevice);
        if (gpu.ok()) {
            backend = std::move(gpu.value());
        } else if (cfg.backend == BakeBackend::Gpu) {
            return gpu.status();
        } else {
            logLine(cfg, "GPU backend unavailable (" + gpu.status().message + "), using the CPU");
        }
#else
        if (cfg.backend == BakeBackend::Gpu) {
            return Status::error(StatusCode::Unsupported, "bake: built without Vulkan (CYNLMM_ENABLE_VULKAN=OFF)");
        }
#endif
    }
    if (!backend) {
        backend = detail::createCpuSupervisedBackend();
    }
    logLine(cfg, std::string("CyNLMM bake: preset ") + presetName(cfg.preset) + ", backend " + backend->name() + ", " +
                     std::to_string(db.frameCount) + " frames, " + std::to_string(cynnl::threadCount()) + " CPU threads");

    // 1. Features, poses and their normalisations.
    auto fdbR = buildFeatureDatabase(db);
    if (!fdbR.ok()) {
        return fdbR.status();
    }
    BakeOutput out;
    out.features = std::move(fdbR.value());
    const FeatureDatabase& fdb = out.features;
    const uint32_t n = fdb.frameCount;
    if (n < 64) {
        return Status::error(StatusCode::InvalidArgument, "bake: the bank needs at least 64 frames");
    }
    LmmAsset& asset = out.asset;
    asset.skeleton = db.skeleton;
    asset.weights = cfg.weights;
    asset.features = computeFeatureNormalization(fdb.features, n, cfg.weights);
    asset.pose = computeNormalization(fdb.poses, n, kPoseDim, 0.02f);

    TrainingData td;
    td.n = n;
    td.xhat.resize(static_cast<size_t>(n) * kFeatureDim);
    td.yhat.resize(static_cast<size_t>(n) * kPoseDim);
    for (uint32_t f = 0; f < n; ++f) {
        asset.features.normalize(fdb.feature(f), {td.xhat.data() + static_cast<size_t>(f) * kFeatureDim, kFeatureDim});
        asset.pose.normalize(fdb.pose(f), {td.yhat.data() + static_cast<size_t>(f) * kPoseDim, kPoseDim});
        if (f + 1 < fdb.clipEnd[f]) {
            td.pairFrames.push_back(f);
        }
    }
    if (td.pairFrames.empty()) {
        return Status::error(StatusCode::InvalidArgument, "bake: every clip has a single frame");
    }

    // 2. Autoencoder.
    auto compR = cynnl::CpuNetwork::create(makeConfig(kPoseDim / 2, kLatentDim, cfg.compressor, cfg.seed + 1, cfg.learningRate, 2));
    auto decR = cynnl::CpuNetwork::create(makeConfig(kStateDim, kPoseDim, cfg.decompressor, cfg.seed + 2, cfg.learningRate));
    if (!compR.ok()) {
        return compR.status();
    }
    if (!decR.ok()) {
        return decR.status();
    }
    cynnl::CpuNetwork comp = std::move(compR.value());
    asset.decompressor = std::move(decR.value());
    resetOptimizer(comp);
    resetOptimizer(asset.decompressor);
    logLine(cfg, "[1/4] autoencoder (Compressor + Decompressor)");
    std::vector<float> latentsRaw;
    auto aeR = trainAutoencoder(cfg, td, comp, asset.decompressor, latentsRaw);
    if (!aeR.ok()) {
        return aeR.status();
    }
    asset.latent = computeNormalization(latentsRaw, n, kLatentDim, 1e-3f);
    foldLatentNormalization(asset.decompressor, asset.latent);
    td.states.resize(static_cast<size_t>(n) * kStateDim);
    out.latents.resize(static_cast<size_t>(n) * kLatentDim);
    for (uint32_t f = 0; f < n; ++f) {
        float* s = td.states.data() + static_cast<size_t>(f) * kStateDim;
        std::copy_n(td.xhat.data() + static_cast<size_t>(f) * kFeatureDim, kFeatureDim, s);
        asset.latent.normalize({latentsRaw.data() + static_cast<size_t>(f) * kLatentDim, kLatentDim}, {s + kFeatureDim, kLatentDim});
        std::copy_n(s + kFeatureDim, kLatentDim, out.latents.data() + static_cast<size_t>(f) * kLatentDim);
    }
    float decLoss = aeR.value();
    if (cfg.decompressorRefineIterations > 0) {
        detail::SupervisedJob job;
        job.name = "decompressor refine";
        job.network = &asset.decompressor;
        job.inputs = td.states;
        job.targets = td.yhat;
        job.count = n;
        job.iterations = cfg.decompressorRefineIterations;
        job.batch = cfg.supervisedBatch;
        job.learningRate = cfg.finalLearningRate * 3.0f;
        job.finalLearningRate = cfg.finalLearningRate * 0.3f;
        job.seed = cfg.seed + 21;
        job.log = cfg.log;
        auto r = backend->train(job);
        if (!r.ok()) {
            return r.status();
        }
        decLoss = r.value();
    }

    // 3. Stepper.
    logLine(cfg, "[2/4] stepper (pre-training + rollout)");
    std::vector<float> deltas(td.pairFrames.size() * kStateDim);
    std::vector<float> stepIn(deltas.size());
    for (size_t i = 0; i < td.pairFrames.size(); ++i) {
        const float* a = td.states.data() + static_cast<size_t>(td.pairFrames[i]) * kStateDim;
        std::copy_n(a, kStateDim, stepIn.data() + i * kStateDim);
        for (uint32_t k = 0; k < kStateDim; ++k) {
            deltas[i * kStateDim + k] = a[kStateDim + k] - a[k];
        }
    }
    const uint32_t pairCount = static_cast<uint32_t>(td.pairFrames.size());
    asset.delta = computeNormalization(deltas, pairCount, kStateDim, 1e-4f);
    for (uint32_t i = 0; i < pairCount; ++i) {
        float* d = deltas.data() + static_cast<size_t>(i) * kStateDim;
        asset.delta.normalize({d, kStateDim}, {d, kStateDim});
    }
    auto stpR = cynnl::CpuNetwork::create(makeConfig(kStateDim, kStateDim, cfg.stepper, cfg.seed + 3, cfg.learningRate, 1, 0.5f));
    if (!stpR.ok()) {
        return stpR.status();
    }
    asset.stepper = std::move(stpR.value());
    resetOptimizer(asset.stepper);
    float stepLoss = 0.0f;
    if (cfg.stepperPretrainIterations > 0) {
        detail::SupervisedJob job;
        job.name = "stepper pre-training";
        job.network = &asset.stepper;
        job.inputs = stepIn;
        job.targets = deltas;
        job.count = pairCount;
        job.iterations = cfg.stepperPretrainIterations;
        job.batch = cfg.supervisedBatch;
        job.learningRate = cfg.learningRate;
        job.finalLearningRate = cfg.finalLearningRate;
        job.seed = cfg.seed + 31;
        job.log = cfg.log;
        auto r = backend->train(job);
        if (!r.ok()) {
            return r.status();
        }
        stepLoss = r.value();
    }
    std::vector<uint32_t> windows;
    for (uint32_t f = 0; f < n; ++f) {
        if (f + cfg.rolloutFrames + cfg.rolloutWarmupFrames < fdb.clipEnd[f]) {
            windows.push_back(f);
        }
    }
    resetOptimizer(asset.stepper);
    auto rollR = trainStepperRollout(cfg, td, windows, asset.delta, asset.stepper);
    if (!rollR.ok()) {
        return rollR.status();
    }
    if (cfg.stepperRolloutIterations > 0 && !windows.empty()) {
        stepLoss = rollR.value();
    }

    // 4. Projector on KNN pairs.
    logLine(cfg, "[3/4] projector (KNN pairs)");
    auto knnR = KnnMatcher::build(td.xhat, n, kFeatureDim, fdb.matchable);
    if (!knnR.ok()) {
        return knnR.status();
    }
    const KnnMatcher& matcher = knnR.value();
    std::vector<float> pq, pt;
    uint32_t projPairs = 0;
    if (auto st = buildProjectorPairs(cfg, td, fdb, matcher, pq, pt, projPairs); !st.ok()) {
        return st;
    }
    auto prjR = cynnl::CpuNetwork::create(makeConfig(kFeatureDim, kStateDim, cfg.projector, cfg.seed + 4, cfg.learningRate));
    if (!prjR.ok()) {
        return prjR.status();
    }
    asset.projector = std::move(prjR.value());
    resetOptimizer(asset.projector);
    float projLoss = 0.0f;
    {
        detail::SupervisedJob job;
        job.name = "projector";
        job.network = &asset.projector;
        job.inputs = pq;
        job.targets = pt;
        job.count = projPairs;
        job.iterations = cfg.projectorIterations;
        job.batch = cfg.supervisedBatch;
        job.learningRate = cfg.learningRate;
        job.finalLearningRate = cfg.finalLearningRate;
        job.seed = cfg.seed + 41;
        job.log = cfg.log;
        auto r = backend->train(job);
        if (!r.ok()) {
            return r.status();
        }
        projLoss = r.value();
    }

    // 5. Evaluation.
    logLine(cfg, "[4/4] evaluation");
    std::vector<uint32_t> evalFrames;
    const uint32_t stride = std::max(1u, n / 4000u);
    for (uint32_t f = 0; f < n; f += stride) {
        evalFrames.push_back(f);
    }
    std::vector<float> evalStates(evalFrames.size() * kStateDim);
    for (size_t i = 0; i < evalFrames.size(); ++i) {
        std::copy_n(td.states.data() + static_cast<size_t>(evalFrames[i]) * kStateDim, kStateDim, evalStates.data() + i * kStateDim);
    }
    out.autoencoder = evaluateReconstruction(asset, db, evalStates, evalFrames);
    std::vector<uint32_t> projFrames;
    for (uint32_t f = 0; f < n; f += stride) {
        if (fdb.matchable[f]) {
            projFrames.push_back(f);
        }
    }
    if (!projFrames.empty()) {
        std::vector<float> q(projFrames.size() * kFeatureDim), ps(projFrames.size() * kStateDim);
        for (size_t i = 0; i < projFrames.size(); ++i) {
            std::copy_n(td.xhat.data() + static_cast<size_t>(projFrames[i]) * kFeatureDim, kFeatureDim, q.data() + i * kFeatureDim);
        }
        asset.projector.infer(q, ps, static_cast<uint32_t>(projFrames.size()), true, cynnl::CpuPrecisionMode::Fp32, 0);
        out.projected = evaluateReconstruction(asset, db, ps, projFrames);
    }

    BakeInfo& info = asset.info;
    info.preset = presetName(cfg.preset);
    info.backend = backend->name();
    info.source = source;
    info.frameCount = n;
    info.rawBankBytes = db.rawBytes();
    info.knnBytes = db.rawBytes() + matcher.memoryBytes();
    info.decompressorLoss = decLoss;
    info.stepperLoss = stepLoss;
    info.projectorLoss = projLoss;
    info.meanAngularErrorDeg = out.autoencoder.meanAngularErrorDeg;
    info.meanPositionErrorCm = out.autoencoder.meanPositionErrorCm;
    info.maxStepperDrift = measureStepperDrift(asset, td, fdb, 60);
    info.bakeSeconds = std::chrono::duration<float>(std::chrono::steady_clock::now() - t0).count();
    out.backendUsed = backend->name();
    if (auto st = asset.validate(); !st.ok()) {
        return st;
    }
    {
        std::ostringstream o;
        o.precision(4);
        o << "done in " << info.bakeSeconds << " s: reconstruction " << info.meanAngularErrorDeg << " deg / "
          << info.meanPositionErrorCm << " cm, projected " << out.projected.meanAngularErrorDeg << " deg / "
          << out.projected.meanPositionErrorCm << " cm, stepper drift (1 s) " << info.maxStepperDrift << ", "
          << asset.parameterCount() << " parameters";
        logLine(cfg, o.str());
    }
    return out;
}

Result<BakeOutput> bakeProcedural(const BakeConfig& cfg) {
    auto db = generateLocomotionDatabase(cfg.procedural);
    if (!db.ok()) {
        return db.status();
    }
    return bake(db.value(), cfg, "procedural");
}

} // namespace cynlmm::bake

// ---------------------------------------------------------------------------------------------
// CPU supervised backend
// ---------------------------------------------------------------------------------------------
namespace cynlmm::detail {

float Rng::normal() noexcept {
    // Box-Muller (one value).
    float u1 = uniform();
    const float u2 = uniform();
    u1 = std::max(u1, 1e-7f);
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

float scheduledLearningRate(float lr0, float lr1, uint32_t it, uint32_t count) noexcept {
    if (count <= 1 || lr0 <= 0.0f || lr1 <= 0.0f) {
        return lr0;
    }
    const float t = static_cast<float>(it) / static_cast<float>(count - 1);
    return lr0 * std::pow(lr1 / lr0, t);
}

namespace {

class CpuSupervisedBackend final : public ISupervisedBackend {
public:
    Result<float> train(const SupervisedJob& job) override {
        if (!job.network || job.count == 0) {
            return Status::error(StatusCode::InvalidArgument, "supervised: empty job");
        }
        cynnl::CpuNetwork& net = *job.network;
        const uint32_t inD = net.inputDim(), outD = net.outputDim();
        if (job.inputs.size() < static_cast<size_t>(job.count) * inD || job.targets.size() < static_cast<size_t>(job.count) * outD) {
            return Status::error(StatusCode::InvalidArgument, "supervised: spans too small");
        }
        MlpTrainer tr(net);
        const uint32_t B = std::max(1u, std::min(job.batch, job.count));
        std::vector<float> in(static_cast<size_t>(B) * inD), tgt(static_cast<size_t>(B) * outD), out(tgt.size()), dOut(tgt.size());
        Rng rng(job.seed);
        const float inv = 1.0f / (static_cast<float>(B) * outD);
        std::vector<float> losses;
        losses.reserve(job.iterations);
        for (uint32_t it = 0; it < job.iterations; ++it) {
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t s = rng.below(job.count);
                std::copy_n(job.inputs.data() + static_cast<size_t>(s) * inD, inD, in.data() + static_cast<size_t>(b) * inD);
                std::copy_n(job.targets.data() + static_cast<size_t>(s) * outD, outD, tgt.data() + static_cast<size_t>(b) * outD);
            }
            tr.forward(0, in, out, B, 0);
            double loss = 0.0;
            for (size_t i = 0; i < out.size(); ++i) {
                const float e = out[i] - tgt[i];
                loss += static_cast<double>(e) * e * inv;
                dOut[i] = 2.0f * e * inv;
            }
            tr.backward(0, dOut, {});
            if (!tr.step(scheduledLearningRate(job.learningRate, job.finalLearningRate, it, job.iterations)) || !std::isfinite(loss)) {
                return Status::error(StatusCode::OutOfRange, std::string("supervised: ") + job.name + " diverged");
            }
            losses.push_back(static_cast<float>(loss));
            if (job.log && (it % 1000 == 0 || it + 1 == job.iterations)) {
                std::ostringstream o;
                o << "  " << job.name << " " << it + 1 << "/" << job.iterations << " loss " << loss;
                job.log(o.str());
            }
        }
        tr.finalizeEma();
        if (losses.empty()) {
            return 0.0f;
        }
        const size_t from = losses.size() - std::max<size_t>(1, losses.size() / 20);
        double s = 0.0;
        for (size_t i = from; i < losses.size(); ++i) {
            s += losses[i];
        }
        return static_cast<float>(s / static_cast<double>(losses.size() - from));
    }
    std::string name() const override { return "cpu"; }
};

} // namespace

std::unique_ptr<ISupervisedBackend> createCpuSupervisedBackend() { return std::make_unique<CpuSupervisedBackend>(); }

} // namespace cynlmm::detail
