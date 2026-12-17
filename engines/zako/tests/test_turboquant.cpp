// Unit tests for Gemma 4 TurboQuant WHT-Rotated 3-bit / 4-bit KV Cache.
// Verifies:
//   1. FWHT + Rademacher sign-flip orthogonality (||R^T R x - x|| < 1e-5, <Rq, Rk> == <q, k>)
//   2. turbo4 (>0.99 cos_sim) & turbo3 (>0.97 cos_sim) round-trip SNR & cosine similarity
//      on both Gaussian and heavy-tailed/outlier activation vectors (d=256 and d=512)
//   3. End-to-end rotated attention (dot-product + softmax + weighted value aggregation)
//   4. Exact KV byte-per-token footprint math for 26B-A4B and dense 12B
//   5. KvFormat enum parsing / naming / predicates

#include "../csrc/gemma4/gemma4_turboquant.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace gemma4;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));    \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

static double dot_prod(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    return s;
}

static double cosine_sim(const float* a, const float* b, int n) {
    double d = dot_prod(a, b, n);
    double na = std::sqrt(dot_prod(a, a, n));
    double nb = std::sqrt(dot_prod(b, b, n));
    return (na > 0.0 && nb > 0.0) ? (d / (na * nb)) : 0.0;
}

static double snr_db(const float* ref, const float* est, int n) {
    double sig = 0.0, err = 0.0;
    for (int i = 0; i < n; ++i) {
        double r = ref[i];
        double e = ref[i] - est[i];
        sig += r * r;
        err += e * e;
    }
    return 10.0 * std::log10(sig / std::max(err, 1e-30));
}

template <int HEAD_DIM>
static void test_orthogonality() {
    std::mt19937 rng(12345 + HEAD_DIM);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    double max_roundtrip_err = 0.0;
    double max_inner_err     = 0.0;

    for (int trial = 0; trial < 64; ++trial) {
        std::vector<float> q(HEAD_DIM), k(HEAD_DIM);
        for (int i = 0; i < HEAD_DIM; ++i) {
            q[i] = dist(rng);
            k[i] = dist(rng);
        }
        // Inject heavy outliers on odd trials to verify exact orthogonality independent of distribution
        if (trial & 1) {
            q[trial % HEAD_DIM] *= 25.0f;
            k[(trial * 7) % HEAD_DIM] *= -18.0f;
        }

        double ref_ip = dot_prod(q.data(), k.data(), HEAD_DIM);

        std::vector<float> rq = q, rk = k;
        turbo_rotate_forward_host<HEAD_DIM>(rq.data());
        turbo_rotate_forward_host<HEAD_DIM>(rk.data());

        double rot_ip = dot_prod(rq.data(), rk.data(), HEAD_DIM);
        double denom = std::sqrt(dot_prod(q.data(), q.data(), HEAD_DIM) * dot_prod(k.data(), k.data(), HEAD_DIM));
        double ip_err = std::fabs(rot_ip - ref_ip) / std::max(1.0, denom);
        max_inner_err = std::max(max_inner_err, ip_err);

        std::vector<float> q_back = rq;
        turbo_rotate_inverse_host<HEAD_DIM>(q_back.data());
        for (int i = 0; i < HEAD_DIM; ++i) {
            max_roundtrip_err = std::max(max_roundtrip_err, static_cast<double>(std::fabs(q_back[i] - q[i])));
        }
    }

    std::printf("[orthogonality d=%d] max ||R^T R x - x||_inf = %.3e, max rel |<Rq,Rk>-<q,k>| = %.3e\n",
                HEAD_DIM, max_roundtrip_err, max_inner_err);
    CHECK(max_roundtrip_err < 1e-5, "FWHT round-trip error >= 1e-5");
    CHECK(max_inner_err < 1e-5, "FWHT inner-product error >= 1e-5");
}

template <int HEAD_DIM, int BITS>
static void test_quant_roundtrip(double min_cos, double min_snr_db) {
    constexpr KvFormat kFmt = (BITS == 4) ? KvFormat::TURBO4 : KvFormat::TURBO3;
    constexpr size_t kBytes = TurboQuantConfig::head_bytes(kFmt, HEAD_DIM);

    std::mt19937 rng(9001 + HEAD_DIM * 10 + BITS);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    double sum_cos_gauss = 0.0, sum_snr_gauss = 0.0;
    double sum_cos_outlier = 0.0, sum_snr_outlier = 0.0;
    const int kTrials = 128;

    for (int t = 0; t < kTrials; ++t) {
        // Case A: standard Gaussian
        std::vector<float> x(HEAD_DIM), xr(HEAD_DIM), y(HEAD_DIM);
        for (int i = 0; i < HEAD_DIM; ++i) x[i] = dist(rng) * 1.7f;
        std::vector<uint8_t> packed(kBytes, 0);
        turbo_quantize_head_host<HEAD_DIM, BITS>(x.data(), packed.data());
        turbo_dequantize_head_host<HEAD_DIM, BITS>(packed.data(), xr.data());
        y = xr;
        turbo_rotate_inverse_host<HEAD_DIM>(y.data());
        sum_cos_gauss += cosine_sim(x.data(), y.data(), HEAD_DIM);
        sum_snr_gauss += snr_db(x.data(), y.data(), HEAD_DIM);

        // Case B: heavy-tailed / channel-outlier KV vector (proves WHT spreads outliers)
        std::vector<float> xo(HEAD_DIM);
        for (int i = 0; i < HEAD_DIM; ++i) xo[i] = dist(rng) * 0.5f;
        xo[0] += 15.0f;
        xo[HEAD_DIM / 3] -= 12.0f;
        xo[HEAD_DIM - 1] += 10.0f;
        std::fill(packed.begin(), packed.end(), 0);
        turbo_quantize_head_host<HEAD_DIM, BITS>(xo.data(), packed.data());
        turbo_dequantize_head_host<HEAD_DIM, BITS>(packed.data(), xr.data());
        y = xr;
        turbo_rotate_inverse_host<HEAD_DIM>(y.data());
        sum_cos_outlier += cosine_sim(xo.data(), y.data(), HEAD_DIM);
        sum_snr_outlier += snr_db(xo.data(), y.data(), HEAD_DIM);
    }

    double avg_cos_g = sum_cos_gauss / kTrials;
    double avg_snr_g = sum_snr_gauss / kTrials;
    double avg_cos_o = sum_cos_outlier / kTrials;
    double avg_snr_o = sum_snr_outlier / kTrials;

    std::printf("[turbo%d d=%d (%zu B/head)] gauss: cos=%.5f SNR=%.2f dB | outlier: cos=%.5f SNR=%.2f dB\n",
                BITS, HEAD_DIM, kBytes, avg_cos_g, avg_snr_g, avg_cos_o, avg_snr_o);
    CHECK(avg_cos_g > min_cos, "Gaussian cosine similarity below threshold");
    CHECK(avg_cos_o > min_cos, "Outlier cosine similarity below threshold");
    CHECK(avg_snr_g > min_snr_db, "Gaussian SNR below threshold");
    CHECK(avg_snr_o > min_snr_db, "Outlier SNR below threshold");
}

template <int HEAD_DIM, int BITS>
static void test_rotated_attention(double min_cos) {
    constexpr KvFormat kFmt = (BITS == 4) ? KvFormat::TURBO4 : KvFormat::TURBO3;
    constexpr size_t kBytes = TurboQuantConfig::head_bytes(kFmt, HEAD_DIM);
    constexpr int kSeq = 64;

    std::mt19937 rng(4242 + HEAD_DIM + BITS);
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(HEAD_DIM)));

    std::vector<float> q(HEAD_DIM);
    for (int i = 0; i < HEAD_DIM; ++i) q[i] = dist(rng) * 3.0f;

    std::vector<std::vector<float>> K(kSeq, std::vector<float>(HEAD_DIM));
    std::vector<std::vector<float>> V(kSeq, std::vector<float>(HEAD_DIM));
    std::vector<std::vector<uint8_t>> K_pack(kSeq, std::vector<uint8_t>(kBytes));
    std::vector<std::vector<uint8_t>> V_pack(kSeq, std::vector<uint8_t>(kBytes));

    for (int t = 0; t < kSeq; ++t) {
        for (int i = 0; i < HEAD_DIM; ++i) {
            K[t][i] = dist(rng) * 3.0f;
            V[t][i] = dist(rng) * 2.0f;
        }
        turbo_quantize_head_host<HEAD_DIM, BITS>(K[t].data(), K_pack[t].data());
        turbo_quantize_head_host<HEAD_DIM, BITS>(V[t].data(), V_pack[t].data());
    }

    // Exact FP32 reference attention
    std::vector<double> scores_ref(kSeq);
    double max_s = -1e30;
    for (int t = 0; t < kSeq; ++t) {
        scores_ref[t] = dot_prod(q.data(), K[t].data(), HEAD_DIM);
        max_s = std::max(max_s, scores_ref[t]);
    }
    double sum_w = 0.0;
    for (int t = 0; t < kSeq; ++t) {
        scores_ref[t] = std::exp(scores_ref[t] - max_s);
        sum_w += scores_ref[t];
    }
    std::vector<float> out_ref(HEAD_DIM, 0.0f);
    for (int t = 0; t < kSeq; ++t) {
        double w = scores_ref[t] / sum_w;
        for (int i = 0; i < HEAD_DIM; ++i) out_ref[i] += static_cast<float>(w * V[t][i]);
    }

    // Rotated TurboQuant attention: rotate Q once, accumulate in rotated domain, inverse-rotate O once
    std::vector<float> q_rot = q;
    turbo_rotate_forward_host<HEAD_DIM>(q_rot.data());

    std::vector<double> scores_tq(kSeq);
    double max_tq = -1e30;
    std::vector<float> k_tmp(HEAD_DIM), v_tmp(HEAD_DIM);
    for (int t = 0; t < kSeq; ++t) {
        turbo_dequantize_head_host<HEAD_DIM, BITS>(K_pack[t].data(), k_tmp.data());
        scores_tq[t] = dot_prod(q_rot.data(), k_tmp.data(), HEAD_DIM);
        max_tq = std::max(max_tq, scores_tq[t]);
    }
    double sum_wtq = 0.0;
    for (int t = 0; t < kSeq; ++t) {
        scores_tq[t] = std::exp(scores_tq[t] - max_tq);
        sum_wtq += scores_tq[t];
    }
    std::vector<float> out_tq(HEAD_DIM, 0.0f);
    for (int t = 0; t < kSeq; ++t) {
        double w = scores_tq[t] / sum_wtq;
        turbo_dequantize_head_host<HEAD_DIM, BITS>(V_pack[t].data(), v_tmp.data());
        for (int i = 0; i < HEAD_DIM; ++i) out_tq[i] += static_cast<float>(w * v_tmp[i]);
    }
    turbo_rotate_inverse_host<HEAD_DIM>(out_tq.data());

    double cos = cosine_sim(out_ref.data(), out_tq.data(), HEAD_DIM);
    double snr = snr_db(out_ref.data(), out_tq.data(), HEAD_DIM);
    std::printf("[attn turbo%d d=%d seq=%d] out cos=%.5f SNR=%.2f dB\n", BITS, HEAD_DIM, kSeq, cos, snr);
    CHECK(cos > min_cos, "Rotated attention output cosine similarity below threshold");
}

static void test_footprint_and_enum() {
    // Enum parse/name checks
    KvFormat fmt = KvFormat::BF16;
    CHECK(parse_kv_format("fp8", fmt) && fmt == KvFormat::FP8 && !is_turbo_kv(fmt), "parse fp8");
    CHECK(parse_kv_format("bf16", fmt) && fmt == KvFormat::BF16 && !is_turbo_kv(fmt), "parse bf16");
    CHECK(parse_kv_format("turbo4", fmt) && fmt == KvFormat::TURBO4 && is_turbo_kv(fmt) && turbo_kv_bits(fmt) == 4, "parse turbo4");
    CHECK(parse_kv_format("turbo3", fmt) && fmt == KvFormat::TURBO3 && is_turbo_kv(fmt) && turbo_kv_bits(fmt) == 3, "parse turbo3");
    CHECK(!parse_kv_format("int4", fmt), "reject unsupported int4");

    // Per-head exact byte checks (4-byte aligned)
    CHECK(TurboQuantConfig::head_bytes(KvFormat::BF16,   256) == 512,  "bf16 d=256");
    CHECK(TurboQuantConfig::head_bytes(KvFormat::BF16,   512) == 1024, "bf16 d=512");
    CHECK(TurboQuantConfig::head_bytes(KvFormat::FP8,    256) == 256,  "fp8 d=256");
    CHECK(TurboQuantConfig::head_bytes(KvFormat::FP8,    512) == 512,  "fp8 d=512");
    CHECK(TurboQuantConfig::head_bytes(KvFormat::TURBO4, 256) == 132,  "turbo4 d=256");
    CHECK(TurboQuantConfig::head_bytes(KvFormat::TURBO4, 512) == 260,  "turbo4 d=512");
    CHECK(TurboQuantConfig::head_bytes(KvFormat::TURBO3, 256) == 100,  "turbo3 d=256");
    CHECK(TurboQuantConfig::head_bytes(KvFormat::TURBO3, 512) == 196,  "turbo3 d=512");

    // 26B-A4B: 25 sliding (n_kv=8, d=256) + 5 global (n_kv=2, d=512)
    auto bytes_26b_all = [](KvFormat f) {
        return static_cast<size_t>(25) * TurboQuantConfig::token_layer_kv_bytes(f, 8, 256)
             +  static_cast<size_t>(5) * TurboQuantConfig::token_layer_kv_bytes(f, 2, 512);
    };
    auto bytes_26b_global = [](KvFormat f) {
        return static_cast<size_t>(5) * TurboQuantConfig::token_layer_kv_bytes(f, 2, 512);
    };
    // 12B dense: 40 sliding (n_kv=8, d=256) + 8 global (n_kv=1, d=512)
    auto bytes_12b_all = [](KvFormat f) {
        return static_cast<size_t>(40) * TurboQuantConfig::token_layer_kv_bytes(f, 8, 256)
             +  static_cast<size_t>(8) * TurboQuantConfig::token_layer_kv_bytes(f, 1, 512);
    };
    auto bytes_12b_global = [](KvFormat f) {
        return static_cast<size_t>(8) * TurboQuantConfig::token_layer_kv_bytes(f, 1, 512);
    };

    CHECK(bytes_26b_all(KvFormat::BF16)     == 225280, "26B all bf16");
    CHECK(bytes_26b_all(KvFormat::FP8)      == 112640, "26B all fp8");
    CHECK(bytes_26b_all(KvFormat::TURBO4)   == 58000,  "26B all turbo4");
    CHECK(bytes_26b_all(KvFormat::TURBO3)   == 43920,  "26B all turbo3");
    CHECK(bytes_26b_global(KvFormat::FP8)   == 10240,  "26B global fp8");
    CHECK(bytes_26b_global(KvFormat::TURBO4)== 5200,   "26B global turbo4");
    CHECK(bytes_26b_global(KvFormat::TURBO3)== 3920,   "26B global turbo3");

    CHECK(bytes_12b_all(KvFormat::BF16)     == 344064, "12B all bf16");
    CHECK(bytes_12b_all(KvFormat::FP8)      == 172032, "12B all fp8");
    CHECK(bytes_12b_all(KvFormat::TURBO4)   == 88640,  "12B all turbo4");
    CHECK(bytes_12b_all(KvFormat::TURBO3)   == 67136,  "12B all turbo3");
    CHECK(bytes_12b_global(KvFormat::FP8)   == 8192,   "12B global fp8");
    CHECK(bytes_12b_global(KvFormat::TURBO4)== 4160,   "12B global turbo4");
    CHECK(bytes_12b_global(KvFormat::TURBO3)== 3136,   "12B global turbo3");

    std::printf("[footprint] 26B global B/tok: bf16=%zu fp8=%zu turbo4=%zu (-%.2f%% vs fp8) turbo3=%zu (-%.2f%% vs fp8)\n",
                bytes_26b_global(KvFormat::BF16), bytes_26b_global(KvFormat::FP8),
                bytes_26b_global(KvFormat::TURBO4),
                100.0 * (1.0 - double(bytes_26b_global(KvFormat::TURBO4)) / double(bytes_26b_global(KvFormat::FP8))),
                bytes_26b_global(KvFormat::TURBO3),
                100.0 * (1.0 - double(bytes_26b_global(KvFormat::TURBO3)) / double(bytes_26b_global(KvFormat::FP8))));
    std::printf("[footprint] 12B global B/tok: bf16=%zu fp8=%zu turbo4=%zu (-%.2f%% vs fp8) turbo3=%zu (-%.2f%% vs fp8)\n",
                bytes_12b_global(KvFormat::BF16), bytes_12b_global(KvFormat::FP8),
                bytes_12b_global(KvFormat::TURBO4),
                100.0 * (1.0 - double(bytes_12b_global(KvFormat::TURBO4)) / double(bytes_12b_global(KvFormat::FP8))),
                bytes_12b_global(KvFormat::TURBO3),
                100.0 * (1.0 - double(bytes_12b_global(KvFormat::TURBO3)) / double(bytes_12b_global(KvFormat::FP8))));
}

int main() {
    test_footprint_and_enum();
    test_orthogonality<256>();
    test_orthogonality<512>();
    test_quant_roundtrip<256, 4>(0.990, 19.0);
    test_quant_roundtrip<512, 4>(0.990, 19.0);
    test_quant_roundtrip<256, 3>(0.970, 13.5);
    test_quant_roundtrip<512, 3>(0.970, 13.5);
    test_rotated_attention<256, 4>(0.990);
    test_rotated_attention<512, 4>(0.990);
    test_rotated_attention<256, 3>(0.970);
    test_rotated_attention<512, 3>(0.970);
    std::printf("ALL TURBOQUANT TESTS PASSED\n");
    return 0;
}
