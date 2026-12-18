// Separate CPU experiment: long-context retrieval quality of TurboQuant KV
// codecs with adaptive 3/4-bit precision and a QJL 1-bit residual sketch.
//
// Build & run (from engines/zako):
//   g++ -std=c++17 -O2 -Wall -Wextra tests/bench_kv_quality.cpp -o /tmp/zako_bench_kv_quality
//   /tmp/zako_bench_kv_quality
//
// Protocol:
//   - Synthetic KV only: the numbers characterize codec error under this
//     protocol, never model quality.
//   - d in {128, 256}, seq 512/384, 3 deterministic seeds, 4 planted needle
//     keys per seed at deterministic positions. Queries are 8 * unit(needle
//     direction); distractor K/V carry channel-persistent outliers and heavy
//     tails as in bench_turbo_kv.cpp.
//   - s = q.k / sqrt(d) uses the exact fp32 reference. Score error is
//     ||s_ref - s_est|| / ||s_ref|| pooled over queries; rank is the needle's
//     rank among all tokens and top1 is the retrieval hit rate.
//   - Adaptive precision: per head, 3-bit vs 4-bit is decided by a median
//     split of the measured 3-bit relative error (a 50% 4-bit budget), with a
//     1 B format tag. Bytes are the actual variable-size codes.
//   - QJL residual: after Turbo3, store sign(S r) (d bits) and the fp16
//     residual norm. With S_ij ~ N(0, 1) the score correction is
//       ||r|| * sqrt(pi/2) / d * <S q, sign(S r)>.
//     The raw correction is unbiased but has variance (pi/2) times the squared
//     residual dot, so it only pays off shrunk; the MMSE gain for an isotropic
//     residual is 2/pi. Both are measured.
//   - Asymmetric configs mix K/V formats as in bench_turbo_kv.cpp. V bytes are
//     counted even though the score metric only reads K.

#include "../csrc/gemma4/gemma4_turboquant.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

using namespace gemma4;

#define BENCH_CHECK(cond, msg)                                                    \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1);                                                         \
        }                                                                         \
    } while (0)

// ============================================================================
// Formats
// ============================================================================

enum class Fmt : uint8_t { Dense, Turbo4, Turbo3, Q8, Adaptive, Qjl3 };

struct Config {
    const char* name;
    Fmt k;
    Fmt v;
    float qjl_gain;  // 1 = raw QJL, 2/pi = MMSE shrinkage, 0 = no correction
};

static constexpr float kSqrtPiOverTwo = 1.2533141373155003f;
static constexpr float kQjlMmseGain = 2.0f / 3.14159265358979323846f;

static constexpr int kNumConfigs = 8;
static const Config kConfigs[kNumConfigs] = {
    {"dense",      Fmt::Dense,    Fmt::Dense,  0.0f},
    {"t3K/t3V",    Fmt::Turbo3,   Fmt::Turbo3, 0.0f},
    {"t4K/t4V",    Fmt::Turbo4,   Fmt::Turbo4, 0.0f},
    {"t4K/t3V",    Fmt::Turbo4,   Fmt::Turbo3, 0.0f},
    {"q8K/t3V",    Fmt::Q8,       Fmt::Turbo3, 0.0f},
    {"adaK/t3V",   Fmt::Adaptive, Fmt::Turbo3, 0.0f},
    {"qjl3K/t3V",  Fmt::Qjl3,     Fmt::Turbo3, 1.0f},
    {"qjl3mK/t3V", Fmt::Qjl3,     Fmt::Turbo3, kQjlMmseGain},
};

template <int D>
constexpr size_t head_bytes(Fmt f) {
    switch (f) {
        case Fmt::Dense:    return static_cast<size_t>(D) * sizeof(float);
        case Fmt::Turbo4:   return TurboQuantConfig::head_bytes(KvFormat::TURBO4, D);
        case Fmt::Turbo3:   return TurboQuantConfig::head_bytes(KvFormat::TURBO3, D);
        case Fmt::Q8:       return static_cast<size_t>(D) + 4;
        case Fmt::Adaptive: return 0;  // variable
        case Fmt::Qjl3:
            return TurboQuantConfig::head_bytes(KvFormat::TURBO3, D) + static_cast<size_t>(D) / 8 + 4;
    }
    return 0;
}

// ============================================================================
// Per-head encode / decode
// ============================================================================

template <int D>
size_t encode_head(Fmt f, const float* x, bool ada4, const float* S, uint8_t* dst) {
    static_assert(D % 8 == 0, "bit packing needs D % 8 == 0");
    switch (f) {
        case Fmt::Dense:
            std::memcpy(dst, x, sizeof(float) * D);
            return sizeof(float) * D;
        case Fmt::Turbo4:
            turbo_quantize_head_host<D, 4>(x, dst);
            return TurboQuantConfig::head_bytes(KvFormat::TURBO4, D);
        case Fmt::Turbo3:
            turbo_quantize_head_host<D, 3>(x, dst);
            return TurboQuantConfig::head_bytes(KvFormat::TURBO3, D);
        case Fmt::Q8: {
            float amax = 0.0f;
            for (int i = 0; i < D; ++i) amax = std::max(amax, std::fabs(x[i]));
            const uint16_t h = turbo_f32_to_fp16_bits_host(amax / 127.0f);
            const float scale = turbo_fp16_bits_to_f32_host(h);
            const float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
            int8_t* codes = reinterpret_cast<int8_t*>(dst);
            for (int i = 0; i < D; ++i) {
                long r = std::lround(static_cast<double>(x[i]) * inv);
                codes[i] = static_cast<int8_t>(std::max(-127L, std::min(127L, r)));
            }
            std::memcpy(dst + D, &h, sizeof(uint16_t));
            dst[D + 2] = 0;
            dst[D + 3] = 0;
            return static_cast<size_t>(D) + 4;
        }
        case Fmt::Adaptive: {
            const size_t b3 = TurboQuantConfig::head_bytes(KvFormat::TURBO3, D);
            const size_t b4 = TurboQuantConfig::head_bytes(KvFormat::TURBO4, D);
            dst[0] = ada4 ? 4 : 3;
            if (ada4) {
                turbo_quantize_head_host<D, 4>(x, dst + 1);
                return 1 + b4;
            }
            turbo_quantize_head_host<D, 3>(x, dst + 1);
            return 1 + b3;
        }
        case Fmt::Qjl3: {
            const size_t b3 = TurboQuantConfig::head_bytes(KvFormat::TURBO3, D);
            turbo_quantize_head_host<D, 3>(x, dst);

            float rot[D], hat[D], res[D];
            for (int i = 0; i < D; ++i) rot[i] = x[i];
            turbo_rotate_forward_host<D>(rot);
            turbo_dequantize_head_host<D, 3>(dst, hat);
            double sum_sq = 0.0;
            for (int i = 0; i < D; ++i) {
                res[i] = rot[i] - hat[i];
                sum_sq += static_cast<double>(res[i]) * res[i];
            }
            const uint16_t h = turbo_f32_to_fp16_bits_host(static_cast<float>(std::sqrt(sum_sq)));

            uint8_t* sketch = dst + b3;
            std::memset(sketch, 0, static_cast<size_t>(D) / 8);
            for (int i = 0; i < D; ++i) {
                double sr = 0.0;
                for (int j = 0; j < D; ++j) sr += static_cast<double>(S[i * D + j]) * res[j];
                if (sr >= 0.0) sketch[i >> 3] |= static_cast<uint8_t>(1u << (i & 7));
            }
            std::memcpy(sketch + D / 8, &h, sizeof(uint16_t));
            sketch[D / 8 + 2] = 0;
            sketch[D / 8 + 3] = 0;
            return b3 + static_cast<size_t>(D) / 8 + 4;
        }
    }
    return 0;
}

// Decodes back to the unrotated domain. Turbo stores rotated codes; the inverse
// rotation is exact, so this is the same dot product the fleet kernel forms in
// the rotated domain, just easier to mix with asymmetric formats.
template <int D>
void decode_head(Fmt f, const uint8_t* src, float* dst) {
    switch (f) {
        case Fmt::Dense:
            std::memcpy(dst, src, sizeof(float) * D);
            return;
        case Fmt::Turbo4:
            turbo_dequantize_head_host<D, 4>(src, dst);
            turbo_rotate_inverse_host<D>(dst);
            return;
        case Fmt::Turbo3:
        case Fmt::Qjl3:
            turbo_dequantize_head_host<D, 3>(src, dst);
            turbo_rotate_inverse_host<D>(dst);
            return;
        case Fmt::Q8: {
            uint16_t h = 0;
            std::memcpy(&h, src + D, sizeof(uint16_t));
            const float scale = turbo_fp16_bits_to_f32_host(h);
            const int8_t* codes = reinterpret_cast<const int8_t*>(src);
            for (int i = 0; i < D; ++i) dst[i] = static_cast<float>(codes[i]) * scale;
            return;
        }
        case Fmt::Adaptive:
            if (src[0] == 4) {
                turbo_dequantize_head_host<D, 4>(src + 1, dst);
            } else {
                turbo_dequantize_head_host<D, 3>(src + 1, dst);
            }
            turbo_rotate_inverse_host<D>(dst);
            return;
    }
}

// ============================================================================
// QJL residual correction
// ============================================================================

// S q, computed once per query (S is the dense d x d JL matrix).
template <int D>
void qjl_query(const float* q_rot, const float* S, std::vector<float>& sq) {
    sq.resize(D);
    for (int i = 0; i < D; ++i) {
        double acc = 0.0;
        for (int j = 0; j < D; ++j) acc += static_cast<double>(S[i * D + j]) * q_rot[j];
        sq[i] = static_cast<float>(acc);
    }
}

template <int D>
double qjl_score_correction(const uint8_t* raw, const std::vector<float>& sq) {
    const size_t base = TurboQuantConfig::head_bytes(KvFormat::TURBO3, D);
    const uint8_t* sketch = raw + base;
    uint16_t h = 0;
    std::memcpy(&h, sketch + D / 8, sizeof(uint16_t));
    const double norm = turbo_fp16_bits_to_f32_host(h);

    double dot = 0.0;
    for (int i = 0; i < D; ++i) {
        const double sign = ((sketch[i >> 3] >> (i & 7)) & 1u) ? 1.0 : -1.0;
        dot += static_cast<double>(sq[i]) * sign;
    }
    return norm * kSqrtPiOverTwo / static_cast<double>(D) * dot;
}

// ============================================================================
// Adaptive precision: median split of the 3-bit relative error
// ============================================================================

template <int D>
std::vector<char> median_split(const std::vector<std::vector<float>>& heads) {
    const int n = static_cast<int>(heads.size());
    std::vector<std::pair<double, int>> err(n);
    float rot[D], hat[D];
    for (int t = 0; t < n; ++t) {
        for (int i = 0; i < D; ++i) rot[i] = heads[t][i];
        turbo_rotate_forward_host<D>(rot);
        uint8_t codes[TurboQuantConfig::head_bytes(KvFormat::TURBO3, D)];
        turbo_quantize_head_host<D, 3>(rot, codes);
        turbo_dequantize_head_host<D, 3>(codes, hat);
        double num = 0.0, den = 0.0;
        for (int i = 0; i < D; ++i) {
            const double e = rot[i] - hat[i];
            num += e * e;
            den += static_cast<double>(rot[i]) * rot[i];
        }
        err[t] = {std::sqrt(num / std::max(den, 1e-30)), t};
    }
    std::sort(err.begin(), err.end());
    std::vector<char> use4(n, 0);
    for (int r = n / 2; r < n; ++r) use4[err[r].second] = 1;
    return use4;
}

// ============================================================================
// Prepared KV
// ============================================================================

template <int D>
struct Prepared {
    std::vector<std::vector<float>> K;        // decoded K
    std::vector<std::vector<uint8_t>> Kraw;   // QJL sketch lives here for Qjl3
    double bytes_per_token = 0.0;             // K + V, per head
};

template <int D>
Prepared<D> prepare(const std::vector<std::vector<float>>& K,
                    const std::vector<std::vector<float>>& V,
                    Fmt kf, Fmt vf, const float* S) {
    const int L = static_cast<int>(K.size());
    Prepared<D> p;
    p.K.assign(L, std::vector<float>(D));
    if (kf == Fmt::Qjl3) p.Kraw.assign(L, {});

    const std::vector<char> k_ada = (kf == Fmt::Adaptive) ? median_split<D>(K) : std::vector<char>();
    const std::vector<char> v_ada = (vf == Fmt::Adaptive) ? median_split<D>(V) : std::vector<char>();

    std::vector<uint8_t> buf(static_cast<size_t>(D) * 4 + 64);
    double bytes = 0.0;
    for (int t = 0; t < L; ++t) {
        const bool a4 = !k_ada.empty() && k_ada[t] != 0;
        const size_t kb = encode_head<D>(kf, K[t].data(), a4, S, buf.data());
        decode_head<D>(kf, buf.data(), p.K[t].data());
        if (kf == Fmt::Qjl3) p.Kraw[t] = std::vector<uint8_t>(buf.data(), buf.data() + kb);
        bytes += static_cast<double>(kb);
    }
    // V content is unused by the score metric, but its bytes are real.
    for (int t = 0; t < L; ++t) {
        const bool a4 = !v_ada.empty() && v_ada[t] != 0;
        bytes += static_cast<double>(encode_head<D>(vf, V[t].data(), a4, S, buf.data()));
    }
    p.bytes_per_token = bytes / L;
    return p;
}

// ============================================================================
// Deterministic long retrieval trial
// ============================================================================

template <int D>
struct RetrievalTrial {
    std::vector<std::vector<float>> K;
    std::vector<std::vector<float>> V;
    std::vector<std::vector<float>> queries;
    std::vector<int> needles;
};

template <int D>
RetrievalTrial<D> gen_retrieval(int seed, int seq, int n_needles) {
    std::mt19937 rng(static_cast<uint32_t>(0x5EED5EEDu + 7919u * static_cast<uint32_t>(seed) +
                                          static_cast<uint32_t>(D)));
    std::normal_distribution<float> n01(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    RetrievalTrial<D> tr;
    tr.K.assign(seq, std::vector<float>(D));
    tr.V.assign(seq, std::vector<float>(D));

    std::vector<float> ck(D, 1.0f), cv(D, 1.0f);
    const int n_out = std::max(2, D / 64);
    for (int j = 0; j < n_out; ++j) ck[rng() % D] = 4.0f + 6.0f * uni(rng);
    for (int j = 0; j < n_out; ++j) cv[rng() % D] = 4.0f + 6.0f * uni(rng);

    for (int t = 0; t < seq; ++t) {
        for (int i = 0; i < D; ++i) {
            float x = n01(rng) * 0.6f * ck[i];
            if ((rng() % 97) == 0) x *= 7.0f;
            float y = n01(rng) * 0.6f * cv[i];
            if ((rng() % 97) == 0) y *= 7.0f;
            tr.K[t][i] = x;
            tr.V[t][i] = y;
        }
    }

    tr.needles.resize(n_needles);
    tr.queries.assign(n_needles, std::vector<float>(D));
    const float sqrt_d = std::sqrt(static_cast<float>(D));
    for (int j = 0; j < n_needles; ++j) {
        int pos = (seq * (j + 1)) / (n_needles + 1) + static_cast<int>(rng() % 5) - 2;
        pos = std::max(1, std::min(seq - 2, pos));

        std::vector<float> dir(D);
        double nrm = 0.0;
        for (int i = 0; i < D; ++i) {
            dir[i] = n01(rng);
            nrm += static_cast<double>(dir[i]) * dir[i];
        }
        nrm = std::sqrt(nrm);
        for (int i = 0; i < D; ++i) dir[i] = static_cast<float>(dir[i] / nrm);

        for (int i = 0; i < D; ++i) {
            tr.K[pos][i] = dir[i] * 4.0f * sqrt_d + 0.1f * n01(rng);
            tr.V[pos][i] = 2.0f * n01(rng);
            tr.queries[j][i] = dir[i] * 8.0f;
        }
        tr.needles[j] = pos;
    }
    return tr;
}

// ============================================================================
// Scoring and metrics
// ============================================================================

template <int D>
void score_vector(const float* q,
                  const std::vector<std::vector<float>>& K,
                  const std::vector<std::vector<uint8_t>>* Kraw,
                  const float* S,
                  float qjl_gain,
                  std::vector<double>& s) {
    const int L = static_cast<int>(K.size());
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const bool qjl = (Kraw != nullptr);

    std::vector<float> q_rot, sq;
    if (qjl) {
        q_rot.assign(q, q + D);
        turbo_rotate_forward_host<D>(q_rot.data());
        qjl_query<D>(q_rot.data(), S, sq);
    }

    s.assign(L, 0.0);
    for (int t = 0; t < L; ++t) {
        double d = 0.0;
        for (int i = 0; i < D; ++i) d += static_cast<double>(q[i]) * K[t][i];
        if (qjl) d += static_cast<double>(qjl_gain) * qjl_score_correction<D>((*Kraw)[t].data(), sq);
        s[t] = d * scale;
    }
}

static int rank_of(const std::vector<double>& s, int idx) {
    int rank = 1;
    for (int t = 0; t < static_cast<int>(s.size()); ++t) {
        if (t != idx && s[t] > s[idx]) ++rank;
    }
    return rank;
}

struct Summary {
    double pooled_rel = 0.0;
    double mean_rank = 0.0;
    double top1 = 0.0;
    double bytes = 0.0;
};

// [dim index][config]
static Summary g_sum[2][kNumConfigs];

template <int D>
void run_dim(int dim_index) {
    constexpr int kSeq = (D == 128) ? 512 : 384;
    constexpr int kSeeds = 3;
    constexpr int kNeedles = 4;

    double err[kNumConfigs] = {};
    double ref[kNumConfigs] = {};
    double rank_sum[kNumConfigs] = {};
    double bytes[kNumConfigs] = {};
    int hits[kNumConfigs] = {};
    int nq[kNumConfigs] = {};

    for (int seed = 0; seed < kSeeds; ++seed) {
        const RetrievalTrial<D> tr = gen_retrieval<D>(seed, kSeq, kNeedles);

        // One deterministic dense JL matrix per (dim, seed).
        std::mt19937 rng(static_cast<uint32_t>(0x9E3779B9u + 104729u * static_cast<uint32_t>(seed) +
                                              static_cast<uint32_t>(D)));
        std::normal_distribution<float> n01(0.0f, 1.0f);
        std::vector<float> S(static_cast<size_t>(D) * D);
        for (float& v : S) v = n01(rng);

        std::vector<std::vector<double>> s_ref(kNeedles);
        for (int j = 0; j < kNeedles; ++j) {
            score_vector<D>(tr.queries[j].data(), tr.K, nullptr, S.data(), 0.0f, s_ref[j]);
        }

        for (int c = 0; c < kNumConfigs; ++c) {
            const Prepared<D> p = prepare<D>(tr.K, tr.V, kConfigs[c].k, kConfigs[c].v, S.data());
            bytes[c] += p.bytes_per_token;
            for (int j = 0; j < kNeedles; ++j) {
                std::vector<double> s_est;
                const bool qjl = kConfigs[c].k == Fmt::Qjl3;
                score_vector<D>(tr.queries[j].data(), p.K, qjl ? &p.Kraw : nullptr, S.data(),
                                kConfigs[c].qjl_gain, s_est);

                for (int t = 0; t < kSeq; ++t) {
                    const double e = s_ref[j][t] - s_est[t];
                    err[c] += e * e;
                    ref[c] += s_ref[j][t] * s_ref[j][t];
                }
                const int rk = rank_of(s_est, tr.needles[j]);
                rank_sum[c] += rk;
                hits[c] += (rk == 1) ? 1 : 0;
                ++nq[c];
            }
        }
    }

    std::printf("\n[memory d=%d] K or V bytes per token per head: bf16=%zu fp8=%zu turbo4=%zu "
                "turbo3=%zu q8=%zu qjl3=%zu\n",
                D,
                TurboQuantConfig::head_bytes(KvFormat::BF16, D),
                TurboQuantConfig::head_bytes(KvFormat::FP8, D),
                TurboQuantConfig::head_bytes(KvFormat::TURBO4, D),
                TurboQuantConfig::head_bytes(KvFormat::TURBO3, D),
                head_bytes<D>(Fmt::Q8), head_bytes<D>(Fmt::Qjl3));
    std::printf("\n[d=%d seq=%d seeds=%d needles/seed=%d]\n", D, kSeq, kSeeds, kNeedles);
    std::printf("%-12s %10s %10s %8s %10s\n", "config", "scoreRel", "rankAvg", "top1%", "KV B/tok");

    for (int c = 0; c < kNumConfigs; ++c) {
        Summary s;
        s.pooled_rel = std::sqrt(err[c] / std::max(ref[c], 1e-30));
        s.mean_rank = rank_sum[c] / std::max(nq[c], 1);
        s.top1 = 100.0 * hits[c] / std::max(nq[c], 1);
        s.bytes = bytes[c] / kSeeds;
        g_sum[dim_index][c] = s;
        std::printf("%-12s %10.4f %10.2f %8.1f %10.0f\n",
                    kConfigs[c].name, s.pooled_rel, s.mean_rank, s.top1, s.bytes);
    }
}

// ============================================================================
// Checks
// ============================================================================

static void run_checks() {
    for (int d = 0; d < 2; ++d) {
        const Summary* s = g_sum[d];
        BENCH_CHECK(s[0].pooled_rel < 1e-6, "dense reference must reproduce itself");
        BENCH_CHECK(s[0].top1 > 99.9, "dense retrieval must hit every needle");
        BENCH_CHECK(s[2].pooled_rel < s[1].pooled_rel, "turbo4 must beat turbo3 on score error");
        BENCH_CHECK(s[7].pooled_rel < s[1].pooled_rel,
                    "MMSE-shrunk QJL residual must improve turbo3 score error");
        BENCH_CHECK(s[6].bytes > s[1].bytes && s[7].bytes > s[1].bytes,
                    "QJL sketch must cost bytes");
        BENCH_CHECK(s[5].bytes > s[1].bytes && s[5].bytes < s[2].bytes,
                    "adaptive bytes must sit between 3-bit and 4-bit");
        for (int c = 0; c < kNumConfigs; ++c) {
            BENCH_CHECK(s[c].mean_rank >= 1.0, "rank must be at least 1");
            BENCH_CHECK(s[c].top1 >= 0.0 && s[c].top1 <= 100.0, "top1 must be a percentage");
        }
    }
}

// ============================================================================
// Main
// ============================================================================

int main() {
    std::printf("=== zako KV quality bench (CPU, synthetic long retrieval) ===\n");
    std::printf("Synthetic KV only: codec error under this protocol, not model quality.\n");

    run_dim<128>(0);
    run_dim<256>(1);
    run_checks();

    std::printf("\nALL KV QUALITY BENCH CHECKS PASSED\n");
    return 0;
}
