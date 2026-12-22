#include "gdn_state_quant.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

static void test_zero_and_outlier_isolation() {
    constexpr int H = 2, K = 128, V = 128;
    const size_t n = (size_t)H * K * V;
    std::vector<float> src(n, 0.0f), dst(n, 1.0f);
    std::vector<int8_t> q8(n, 0);
    std::vector<float> sc((size_t)H * V, 0.0f);

    // Value channel v=0 has a 1000x spike; v=1 has tiny values ~0.01; v=2 stays all zeros.
    for (int h = 0; h < H; ++h) {
        for (int k = 0; k < K; ++k) {
            const size_t base = ((size_t)h * K + k) * V;
            src[base + 0] = (k == 7) ? 1000.0f : -50.0f * std::sin((float)k);
            src[base + 1] = 0.01f * std::cos((float)(k + h));
            src[base + 2] = 0.0f;
            for (int v = 3; v < V; ++v) {
                const float scale = (v % 4 == 0) ? 10.0f : 0.25f;
                src[base + v] = scale * std::sin((float)(k * 13 + v * 7 + h));
            }
        }
    }

    zako::gdn_quantize_per_v_f32_to_q8(src.data(), q8.data(), sc.data(), H, K, V);
    zako::gdn_dequantize_per_v_q8_to_f32(q8.data(), sc.data(), dst.data(), H, K, V);

    double err_sq_norm = 0.0, ref_sq_norm = 0.0;
    double err_sq_all = 0.0, ref_sq_all = 0.0;
    for (int h = 0; h < H; ++h) {
        for (int k = 0; k < K; ++k) {
            const size_t base = ((size_t)h * K + k) * V;
            // v=2 must stay exact 0 with no NaN/Inf.
            assert(std::isfinite(dst[base + 2]) && dst[base + 2] == 0.0f);
            // v=1 must NOT be crushed by the 1000.0 outlier in v=0.
            const float err_v1 = std::fabs(dst[base + 1] - src[base + 1]);
            assert(err_v1 <= 0.01f / 127.0f * 0.51f + 1e-6f);
            for (int v = 0; v < V; ++v) {
                const float e = dst[base + v] - src[base + v];
                const float bound = 0.5001f * sc[(size_t)h * V + v] + 1e-5f;
                assert(std::fabs(e) <= bound);
                err_sq_all += (double)e * (double)e;
                ref_sq_all += (double)src[base + v] * (double)src[base + v];
                if (v >= 3) {
                    err_sq_norm += (double)e * (double)e;
                    ref_sq_norm += (double)src[base + v] * (double)src[base + v];
                }
            }
        }
    }
    const double rel_l2_norm = std::sqrt(err_sq_norm / ref_sq_norm);
    const double rel_l2_all = std::sqrt(err_sq_all / ref_sq_all);
    assert(rel_l2_norm < 0.005);
    assert(rel_l2_all < 0.03);
    std::printf("[PASS] test_gdn_state_quant (rel_l2_norm=%.6f, rel_l2_all=%.6f)\n", rel_l2_norm, rel_l2_all);
}

static void test_non_finite_guard() {
    constexpr int H = 1, K = 4, V = 2;
    const size_t n = (size_t)H * K * V;
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();

    std::vector<float> src = {
        qnan, qnan,
        pinf, pinf,
        ninf, ninf,
        12.7f, qnan,
    };
    std::vector<int8_t> q8(n, 7);
    std::vector<float> sc((size_t)H * V, -1.0f);
    std::vector<float> dst(n, -1.0f);

    zako::gdn_quantize_per_v_f32_to_q8(src.data(), q8.data(), sc.data(), H, K, V);
    zako::gdn_dequantize_per_v_q8_to_f32(q8.data(), sc.data(), dst.data(), H, K, V);

    assert(std::isfinite(sc[0]) && sc[0] > 0.0f);
    assert(q8[0 * V + 0] == 0 && q8[1 * V + 0] == 0 && q8[2 * V + 0] == 0);
    assert(q8[3 * V + 0] == 127);
    assert(std::fabs(dst[3 * V + 0] - 12.7f) <= 1e-4f);

    assert(sc[1] == 0.0f);
    for (int k = 0; k < K; ++k) {
        assert(q8[k * V + 1] == 0);
        assert(dst[k * V + 1] == 0.0f);
    }
    std::printf("[PASS] test_non_finite_guard\n");
}

int main() {
    test_zero_and_outlier_isolation();
    test_non_finite_guard();
    return 0;
}
