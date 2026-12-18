// Standalone CPU attention experiment for TurboQuant KV codecs.
//
// Compares exact FP32 attention against the real host codec in
// gemma4_turboquant.cuh (turbo3 / turbo4, WHT rotation + Lloyd-Max) plus a
// signed symmetric per-head INT8 baseline. Everything is synthetic: the
// numbers characterize codec error under this protocol, never model quality.
//
// Build & run:
//   g++ -std=c++17 -O2 -Wall -Wextra engines/zako/tests/bench_turbo_kv.cpp
//       -o /tmp/zako-kv723/turbo/bench_turbo_kv && /tmp/zako-kv723/turbo/bench_turbo_kv
//
// Protocol:
//   - head_dim 256 and 512, seq 96, 6 toy layers, 3 deterministic seeds.
//   - K/V have channel-persistent outliers plus heavy-tailed elements.
//   - Two scenarios: independent K/V, and globally shared raw K == V.
//   - Query sharpness alternates per layer (peaked / mixed attention).
//   - Residual stack h_{l+1} = h_l + attn(beta_l * h_l); the quantized stack
//     evolves on its own state while per-layer metrics are teacher-forced at
//     the reference query.
//   - Softmax subtracts the row max; score and value reductions accumulate in
//     double so the reported error is codec error, not reduction noise.
//   - relErr is ||ref - est|| / ||ref|| pooled over layers, so it can exceed 1
//     on a layer whose reference output nearly cancels. The residual-stack
//     error is the primary end metric; TV/KL describe weight divergence.
//   - "boundary" protects the first and last (K,V) layer pairs with Q8 on both.
//
// The INT8 baseline is a plain per-head symmetric signed quantizer
// (scale = amax/127, fp16 scale + 2 B pad = d + 4 B/head). It is not WHT
// rotated and is not FP8; it is a genuine integer baseline.

#include "../csrc/gemma4/gemma4_turboquant.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace gemma4;

#define BENCH_CHECK(cond, msg)                                                         \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));      \
            std::exit(1);                                                              \
        }                                                                              \
    } while (0)

// ============================================================================
// Formats
// ============================================================================

enum class Fmt : uint8_t { Dense, Turbo4, Turbo3, Q8 };

static bool is_turbo(Fmt f) { return f == Fmt::Turbo4 || f == Fmt::Turbo3; }

// Bytes actually stored per head, matching the codec layout in the header.
template <int D>
constexpr size_t packed_bytes(Fmt f) {
    switch (f) {
        case Fmt::Dense:  return static_cast<size_t>(D) * sizeof(float);
        case Fmt::Turbo4: return TurboQuantConfig::head_bytes(KvFormat::TURBO4, D);
        case Fmt::Turbo3: return TurboQuantConfig::head_bytes(KvFormat::TURBO3, D);
        case Fmt::Q8:     return static_cast<size_t>(D) + 4;  // int8 codes + fp16 scale + 2 B pad
    }
    return 0;
}

// Footprint used in the memory column. The dense reference is reported as the
// bf16 KV baseline readers actually compare against, not its fp32 buffer.
template <int D>
constexpr size_t cache_bytes(Fmt f) {
    if (f == Fmt::Dense) return TurboQuantConfig::head_bytes(KvFormat::BF16, D);
    return packed_bytes<D>(f);
}

template <int D>
void quantize_head(Fmt f, const float* x, uint8_t* dst) {
    switch (f) {
        case Fmt::Dense:
            std::memcpy(dst, x, sizeof(float) * D);
            return;
        case Fmt::Turbo4:
            turbo_quantize_head_host<D, 4>(x, dst);
            return;
        case Fmt::Turbo3:
            turbo_quantize_head_host<D, 3>(x, dst);
            return;
        case Fmt::Q8: {
            float amax = 0.0f;
            for (int i = 0; i < D; ++i) amax = std::max(amax, std::fabs(x[i]));
            const uint16_t h = turbo_f32_to_fp16_bits_host(amax / 127.0f);
            const float scale = turbo_fp16_bits_to_f32_host(h);
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            int8_t* codes = reinterpret_cast<int8_t*>(dst);
            for (int i = 0; i < D; ++i) {
                long r = std::lround(static_cast<double>(x[i]) * inv);
                r = std::max(-127L, std::min(127L, r));
                codes[i] = static_cast<int8_t>(r);
            }
            std::memcpy(dst + D, &h, sizeof(uint16_t));
            dst[D + 2] = 0;
            dst[D + 3] = 0;
            return;
        }
    }
}

template <int D>
void dequantize_head(Fmt f, const uint8_t* src, float* dst) {
    switch (f) {
        case Fmt::Dense:
            std::memcpy(dst, src, sizeof(float) * D);
            return;
        case Fmt::Turbo4:
            turbo_dequantize_head_host<D, 4>(src, dst);  // rotated domain
            return;
        case Fmt::Turbo3:
            turbo_dequantize_head_host<D, 3>(src, dst);  // rotated domain
            return;
        case Fmt::Q8: {
            uint16_t h = 0;
            std::memcpy(&h, src + D, sizeof(uint16_t));
            const float scale = turbo_fp16_bits_to_f32_host(h);
            const int8_t* codes = reinterpret_cast<const int8_t*>(src);
            for (int i = 0; i < D; ++i) dst[i] = static_cast<float>(codes[i]) * scale;
            return;
        }
    }
}

// ============================================================================
// Metrics
// ============================================================================

static double rel_l2(const float* ref, const float* est, int n) {
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; ++i) {
        const double r = ref[i];
        const double e = r - est[i];
        num += e * e;
        den += r * r;
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

static void rel_l2_sq(const float* ref, const float* est, int n, double* err_sq, double* ref_sq) {
    for (int i = 0; i < n; ++i) {
        const double r = ref[i];
        const double e = r - est[i];
        *err_sq += e * e;
        *ref_sq += r * r;
    }
}

static double tv_dist(const std::vector<float>& p, const std::vector<float>& q) {
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) s += std::fabs(static_cast<double>(p[i]) - q[i]);
    return 0.5 * s;
}

static double kl_div(const std::vector<float>& p, const std::vector<float>& q) {
    double s = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] <= 0.0f) continue;
        s += static_cast<double>(p[i]) * std::log(static_cast<double>(p[i]) / std::max(static_cast<double>(q[i]), 1e-12));
    }
    return s;
}

template <typename Vec>
static bool all_finite(const Vec& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

// ============================================================================
// Synthetic trial data
// ============================================================================

template <int D>
struct LayerData {
    std::vector<std::vector<float>> K;
    std::vector<std::vector<float>> V;
};

template <int D>
struct Trial {
    std::vector<LayerData<D>> layers;
    std::vector<float> h0;
};

template <int D>
Trial<D> gen_trial(int seed, int nlayers, int seq, bool shared_kv) {
    std::mt19937 rng(static_cast<uint32_t>(0x5EED0000u + static_cast<uint32_t>(seed) * 1000u + D));
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    Trial<D> tr;
    tr.layers.resize(nlayers);
    for (int l = 0; l < nlayers; ++l) {
        LayerData<D>& ld = tr.layers[l];
        std::vector<float> ck(D, 1.0f), cv(D, 1.0f);
        const int n_out = std::max(2, D / 64);
        for (int j = 0; j < n_out; ++j) ck[rng() % D] = 4.0f + 6.0f * uni(rng);
        for (int j = 0; j < n_out; ++j) cv[rng() % D] = 4.0f + 6.0f * uni(rng);

        ld.K.assign(seq, std::vector<float>(D));
        ld.V.assign(seq, std::vector<float>(D));
        for (int t = 0; t < seq; ++t) {
            for (int i = 0; i < D; ++i) {
                float x = n01(rng) * 0.6f * ck[i];
                if ((rng() % 97) == 0) x *= 7.0f;
                float y = n01(rng) * 0.6f * cv[i];
                if ((rng() % 97) == 0) y *= 7.0f;
                ld.K[t][i] = x;
                ld.V[t][i] = shared_kv ? x : y;
            }
        }
    }
    tr.h0.resize(D);
    for (int i = 0; i < D; ++i) tr.h0[i] = n01(rng);
    return tr;
}

// ============================================================================
// Attention core
// ============================================================================

template <int D>
void attention(const float* q,
               const std::vector<std::vector<float>>& K,
               const std::vector<std::vector<float>>& V,
               bool k_turbo, bool v_turbo,
               float* out,
               std::vector<float>& w,
               double* wsum_dev) {
    const int L = static_cast<int>(K.size());
    constexpr double kScale = 1.0 / std::sqrt(static_cast<double>(D));

    std::vector<float> qk(q, q + D);
    if (k_turbo) turbo_rotate_forward_host<D>(qk.data());

    std::vector<double> s(L);
    double m = -std::numeric_limits<double>::infinity();
    for (int t = 0; t < L; ++t) {
        double d = 0.0;
        for (int i = 0; i < D; ++i) d += static_cast<double>(qk[i]) * K[t][i];
        s[t] = d * kScale;
        m = std::max(m, s[t]);
    }

    w.assign(L, 0.0f);
    double sum = 0.0;
    for (int t = 0; t < L; ++t) {
        const double e = std::exp(s[t] - m);
        w[t] = static_cast<float>(e);
        sum += e;
    }
    double wsum = 0.0;
    for (int t = 0; t < L; ++t) {
        w[t] = static_cast<float>(static_cast<double>(w[t]) / sum);
        wsum += w[t];
    }
    *wsum_dev = std::fabs(wsum - 1.0);

    std::vector<double> acc(D, 0.0);
    for (int t = 0; t < L; ++t) {
        const double wt = w[t];
        for (int i = 0; i < D; ++i) acc[i] += wt * V[t][i];
    }
    std::vector<float> accf(D);
    for (int i = 0; i < D; ++i) accf[i] = static_cast<float>(acc[i]);
    if (v_turbo) turbo_rotate_inverse_host<D>(accf.data());
    for (int i = 0; i < D; ++i) out[i] = accf[i];
}

template <int D>
struct PreparedKV {
    std::vector<std::vector<float>> K;
    std::vector<std::vector<float>> V;
    size_t bytes_per_token = 0;
};

template <int D>
PreparedKV<D> prepare(const LayerData<D>& ld, Fmt kf, Fmt vf) {
    PreparedKV<D> p;
    const int seq = static_cast<int>(ld.K.size());
    const size_t kb = packed_bytes<D>(kf);
    const size_t vb = packed_bytes<D>(vf);
    std::vector<uint8_t> buf(std::max(kb, vb));

    p.K.assign(seq, std::vector<float>(D));
    p.V.assign(seq, std::vector<float>(D));
    for (int t = 0; t < seq; ++t) {
        quantize_head<D>(kf, ld.K[t].data(), buf.data());
        dequantize_head<D>(kf, buf.data(), p.K[t].data());
    }
    for (int t = 0; t < seq; ++t) {
        quantize_head<D>(vf, ld.V[t].data(), buf.data());
        dequantize_head<D>(vf, buf.data(), p.V[t].data());
    }
    p.bytes_per_token = cache_bytes<D>(kf) + cache_bytes<D>(vf);
    return p;
}

// ============================================================================
// Configurations
// ============================================================================

struct Config {
    const char* name;
    Fmt k;
    Fmt v;
    bool protect_boundary;  // first and last (K,V) layer pairs use Q8 for both
};

static constexpr int kNumConfigs = 7;
static const Config kConfigs[kNumConfigs] = {
    {"dense",         Fmt::Dense,  Fmt::Dense,  false},
    {"t3K/t3V",       Fmt::Turbo3, Fmt::Turbo3, false},
    {"t4K/t4V",       Fmt::Turbo4, Fmt::Turbo4, false},
    {"t4K/t3V",       Fmt::Turbo4, Fmt::Turbo3, false},
    {"q8K/t3V",       Fmt::Q8,     Fmt::Turbo3, false},
    {"q8K/t3V+bnd",   Fmt::Q8,     Fmt::Turbo3, true},
    {"t3K/t3V+bnd",   Fmt::Turbo3, Fmt::Turbo3, true},
};

template <int D>
struct ConfigMetrics {
    std::vector<double> layer_rel;
    std::vector<double> tv;
    std::vector<double> kl;
    double final_rel = 0.0;
    double err_sq = 0.0;    // pooled over all layers: sqrt(err_sq / ref_sq)
    double ref_sq = 0.0;
    double kv_bytes = 0.0;  // mean K+V bytes per token per head over layers
};

template <int D>
ConfigMetrics<D> run_config(const Trial<D>& tr, const Config& cfg, bool* finite) {
    static const double kBeta[6] = {1.0, 3.5, 0.7, 2.5, 1.2, 4.0};
    const int nlayers = static_cast<int>(tr.layers.size());

    ConfigMetrics<D> res;
    std::vector<float> h_ref = tr.h0;
    std::vector<float> h_q = tr.h0;
    std::vector<float> qv(D), qref(D), out_ref(D), out_q(D), out_qr(D);
    std::vector<float> w_ref, w_q, w_qr;
    double dev = 0.0;
    double bytes_sum = 0.0;

    for (int l = 0; l < nlayers; ++l) {
        Fmt kf = cfg.k;
        Fmt vf = cfg.v;
        if (cfg.protect_boundary && (l == 0 || l == nlayers - 1)) {
            kf = Fmt::Q8;
            vf = Fmt::Q8;
        }
        const PreparedKV<D> pkv = prepare<D>(tr.layers[l], kf, vf);
        bytes_sum += static_cast<double>(pkv.bytes_per_token);
        const double beta = kBeta[l % 6];

        for (int i = 0; i < D; ++i) qref[i] = static_cast<float>(beta * h_ref[i]);

        attention<D>(qref.data(), tr.layers[l].K, tr.layers[l].V, false, false,
                     out_ref.data(), w_ref, &dev);
        if (dev > 1e-5 || !all_finite(out_ref) || !all_finite(w_ref)) *finite = false;
        for (int i = 0; i < D; ++i) h_ref[i] += out_ref[i];

        attention<D>(qref.data(), pkv.K, pkv.V, is_turbo(kf), is_turbo(vf),
                     out_qr.data(), w_qr, &dev);
        if (dev > 1e-5 || !all_finite(out_qr) || !all_finite(w_qr)) *finite = false;

        for (int i = 0; i < D; ++i) qv[i] = static_cast<float>(beta * h_q[i]);
        attention<D>(qv.data(), pkv.K, pkv.V, is_turbo(kf), is_turbo(vf),
                     out_q.data(), w_q, &dev);
        if (dev > 1e-5 || !all_finite(out_q) || !all_finite(w_q)) *finite = false;
        for (int i = 0; i < D; ++i) h_q[i] += out_q[i];

        res.layer_rel.push_back(rel_l2(out_ref.data(), out_qr.data(), D));
        rel_l2_sq(out_ref.data(), out_qr.data(), D, &res.err_sq, &res.ref_sq);
        res.tv.push_back(tv_dist(w_ref, w_qr));
        res.kl.push_back(kl_div(w_ref, w_qr));
    }

    res.final_rel = rel_l2(h_ref.data(), h_q.data(), D);
    res.kv_bytes = bytes_sum / nlayers;
    if (!all_finite(h_ref) || !all_finite(h_q)) *finite = false;
    return res;
}

// ============================================================================
// Aggregation and reporting
// ============================================================================

struct Summary {
    double pooled_rel = 0.0, max_rel = 0.0;
    double mean_tv = 0.0, max_tv = 0.0;
    double mean_kl = 0.0;
    double mean_final = 0.0, max_final = 0.0;
    double kv_bytes = 0.0;
};

// [dim index][scenario][config]
static Summary g_sum[2][2][kNumConfigs];

template <int D>
void run_dim(int dim_index, bool* finite) {
    constexpr int kLayers = 6;
    constexpr int kSeq = 96;
    constexpr int kSeeds = 3;

    std::printf("\n[memory d=%d] bytes per token per head (K or V): bf16=%zu fp8=%zu turbo4=%zu turbo3=%zu q8=%zu\n",
                D,
                TurboQuantConfig::head_bytes(KvFormat::BF16, D),
                TurboQuantConfig::head_bytes(KvFormat::FP8, D),
                TurboQuantConfig::head_bytes(KvFormat::TURBO4, D),
                TurboQuantConfig::head_bytes(KvFormat::TURBO3, D),
                packed_bytes<D>(Fmt::Q8));

    for (int scen = 0; scen < 2; ++scen) {
        const bool shared = scen == 1;
        std::printf("\n[d=%d %s K/V, seq=%d, layers=%d, seeds=%d]\n",
                    D, shared ? "shared raw K==V" : "independent", kSeq, kLayers, kSeeds);
        std::printf("%-14s %10s %10s %9s %9s %9s %10s %10s %10s\n",
                    "config", "relErr pool", "relErr max", "TV mean", "TV max", "KL mean",
                    "stack mean", "stack max", "KV B/tok");

        for (int c = 0; c < kNumConfigs; ++c) {
            Summary s;
            double sum_err_sq = 0.0, sum_ref_sq = 0.0;
            double sum_tv = 0.0, sum_kl = 0.0, sum_final = 0.0, sum_bytes = 0.0;
            int n_rel = 0, n_final = 0;
            for (int seed = 0; seed < kSeeds; ++seed) {
                const Trial<D> tr = gen_trial<D>(seed, kLayers, kSeq, shared);
                const ConfigMetrics<D> m = run_config<D>(tr, kConfigs[c], finite);
                sum_err_sq += m.err_sq;
                sum_ref_sq += m.ref_sq;
                for (size_t i = 0; i < m.layer_rel.size(); ++i) {
                    s.max_rel = std::max(s.max_rel, m.layer_rel[i]);
                    sum_tv += m.tv[i];
                    s.max_tv = std::max(s.max_tv, m.tv[i]);
                    sum_kl += m.kl[i];
                    ++n_rel;
                }
                sum_final += m.final_rel;
                s.max_final = std::max(s.max_final, m.final_rel);
                sum_bytes += m.kv_bytes;
                ++n_final;
            }
            s.pooled_rel = std::sqrt(sum_err_sq / std::max(sum_ref_sq, 1e-30));
            s.mean_tv = sum_tv / std::max(n_rel, 1);
            s.mean_kl = sum_kl / std::max(n_rel, 1);
            s.mean_final = sum_final / std::max(n_final, 1);
            s.kv_bytes = sum_bytes / std::max(n_final, 1);
            g_sum[dim_index][scen][c] = s;

            std::printf("%-14s %10.4f %10.4f %9.4f %9.4f %9.4f %10.4f %10.4f %10.0f\n",
                        kConfigs[c].name, s.pooled_rel, s.max_rel, s.mean_tv, s.max_tv,
                        s.mean_kl, s.mean_final, s.max_final, s.kv_bytes);
        }
    }
}

// ============================================================================
// Invariant / negative checks
// ============================================================================

template <int D>
void run_checks() {
    std::mt19937 rng(static_cast<uint32_t>(D) * 7u + 1u);
    std::normal_distribution<float> n01(0.0f, 1.0f);

    std::vector<float> x(D);
    for (int i = 0; i < D; ++i) x[i] = n01(rng) * ((i % 17 == 0) ? 9.0f : 1.0f);

    // Invariant: R^T R = I.
    std::vector<float> y = x;
    turbo_rotate_forward_host<D>(y.data());
    turbo_rotate_inverse_host<D>(y.data());
    double rt_err = 0.0;
    for (int i = 0; i < D; ++i) rt_err = std::max(rt_err, static_cast<double>(std::fabs(y[i] - x[i])));
    BENCH_CHECK(rt_err < 1e-5, "rotation round-trip must be identity");

    // Invariant: documented packed sizes agree with the header layout.
    BENCH_CHECK(packed_bytes<D>(Fmt::Turbo4) == TurboQuantConfig::head_bytes(KvFormat::TURBO4, D),
                "turbo4 packed size mismatch");
    BENCH_CHECK(packed_bytes<D>(Fmt::Turbo3) == TurboQuantConfig::head_bytes(KvFormat::TURBO3, D),
                "turbo3 packed size mismatch");

    // Dense path is a bit-exact passthrough.
    std::vector<uint8_t> dbuf(packed_bytes<D>(Fmt::Dense));
    std::vector<float> dback(D);
    quantize_head<D>(Fmt::Dense, x.data(), dbuf.data());
    dequantize_head<D>(Fmt::Dense, dbuf.data(), dback.data());
    BENCH_CHECK(std::memcmp(x.data(), dback.data(), sizeof(float) * D) == 0, "dense path must be exact");

    // Negative control: zeroing the fp16 scale must be far worse than the real
    // 3-bit codec, proving the error metric actually discriminates corruption.
    std::vector<uint8_t> p(packed_bytes<D>(Fmt::Turbo3));
    turbo_quantize_head_host<D, 3>(x.data(), p.data());
    auto head_err = [&](const uint8_t* codes) {
        std::vector<float> d(D);
        turbo_dequantize_head_host<D, 3>(codes, d.data());
        turbo_rotate_inverse_host<D>(d.data());
        return rel_l2(x.data(), d.data(), D);
    };
    const double clean = head_err(p.data());
    std::vector<uint8_t> bad = p;
    const size_t code_bytes = (static_cast<size_t>(D) * 3) / 8;
    bad[code_bytes] = 0;
    bad[code_bytes + 1] = 0;
    const double corrupted = head_err(bad.data());
    BENCH_CHECK(corrupted > clean && corrupted > 0.9,
                "corrupted codec must be worse than the real codec");

    // Negative/degenerate: zero vector must stay finite and exactly zero in Q8.
    std::vector<float> z(D, 0.0f), zback(D);
    std::vector<uint8_t> q8(packed_bytes<D>(Fmt::Q8));
    quantize_head<D>(Fmt::Q8, z.data(), q8.data());
    dequantize_head<D>(Fmt::Q8, q8.data(), zback.data());
    for (int i = 0; i < D; ++i) {
        BENCH_CHECK(std::isfinite(zback[i]) && zback[i] == 0.0f, "q8 zero vector must be exact zero");
    }

    std::printf("[checks d=%d] rotation_rt=%.2e turbo3_rel=%.4f corrupted_rel=%.4f q8_zero=ok\n",
                D, rt_err, clean, corrupted);
}

// ============================================================================
// Main
// ============================================================================

int main() {
    bool finite = true;
    std::printf("=== zako TurboQuant KV attention bench (CPU, synthetic) ===\n");
    std::printf("Synthetic KV only: these numbers characterize codec error under this protocol,\n");
    std::printf("not model quality.\n");

    run_dim<256>(0, &finite);
    run_dim<512>(1, &finite);

    std::printf("\n[checks]\n");
    run_checks<256>();
    run_checks<512>();

    BENCH_CHECK(finite, "non-finite output or softmax weights that do not sum to 1");

    for (int d = 0; d < 2; ++d) {
        for (int scen = 0; scen < 2; ++scen) {
            const Summary& dense = g_sum[d][scen][0];
            BENCH_CHECK(dense.pooled_rel < 1e-6 && dense.mean_final < 1e-6 && dense.mean_tv < 1e-6,
                        "dense reference must reproduce itself exactly");
            for (int c = 0; c < kNumConfigs; ++c) {
                BENCH_CHECK(g_sum[d][scen][c].mean_tv <= 1.0 + 1e-9, "TV distance must be in [0,1]");
                BENCH_CHECK(g_sum[d][scen][c].mean_kl >= -1e-9, "KL must be non-negative");
            }
            // Sanity that the experiment discriminates bit-width at all.
            BENCH_CHECK(g_sum[d][scen][2].mean_final < g_sum[d][scen][1].mean_final,
                        "turbo4 should beat turbo3 on residual-stack error");
        }
    }

    std::printf("\nALL TURBO KV BENCH CHECKS PASSED\n");
    return 0;
}
