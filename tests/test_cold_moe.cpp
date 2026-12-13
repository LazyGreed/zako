#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "cpu_cold_moe.hpp"
#include "cpu_cold_lamq.hpp"
using namespace q4iq;

static uint16_t f32_to_fp16(float f) {
    return cpu_f32_to_fp16(f);
}

int main() {
    // 1. Bit-exact parity of cpu_dot_q4k_2rows_fixed<MT> (MT=1..4) vs generic fallback (M=5)
    constexpr int NB = 8;
    std::vector<CpuBlockQ4K> w0(NB), w1(NB);
    uint32_t rng = 0x12345678u;
    auto next_u8 = [&]() -> uint8_t {
        rng = rng * 1664525u + 1013904223u;
        return (uint8_t)(rng >> 24);
    };
    for (int i = 0; i < NB; ++i) {
        w0[i].d = f32_to_fp16(0.0125f * (i + 1));
        w0[i].dmin = f32_to_fp16(0.0075f * (i + 1));
        w1[i].d = f32_to_fp16(0.0150f * (i + 1));
        w1[i].dmin = f32_to_fp16(0.0050f * (i + 1));
        for (int j = 0; j < 12; ++j) { w0[i].scales[j] = next_u8(); w1[i].scales[j] = next_u8(); }
        for (int j = 0; j < 128; ++j) { w0[i].qs[j] = next_u8(); w1[i].qs[j] = next_u8(); }
    }
    alignas(64) int8_t xq_buf[5][64 * 32];
    alignas(64) float  xd_buf[5][64], xs_buf[5][64];
    const int8_t* xqs[5];
    const float*  xds[5];
    const float*  xss[5];
    for (int t = 0; t < 5; ++t) {
        xqs[t] = xq_buf[t]; xds[t] = xd_buf[t]; xss[t] = xs_buf[t];
        for (int b = 0; b < 64; ++b) {
            xd_buf[t][b] = 0.01f * (float)((t + 1) * (b % 7 + 1));
            xs_buf[t][b] = 0.5f * (float)((b % 5) - 2);
            for (int k = 0; k < 32; ++k) xq_buf[t][b * 32 + k] = (int8_t)((int)next_u8() - 128);
        }
    }
    float ref0[5], ref1[5];
    cpu_dot_q4k_2rows_fast(w0.data(), w1.data(), xqs, xds, xss, 5, NB, ref0, ref1);
    for (int M = 1; M <= 4; ++M) {
        float o0[4], o1[4];
        cpu_dot_q4k_2rows_fast(w0.data(), w1.data(), xqs, xds, xss, M, NB, o0, o1);
        for (int t = 0; t < M; ++t) {
            assert(std::memcmp(&o0[t], &ref0[t], sizeof(float)) == 0);
            assert(std::memcmp(&o1[t], &ref1[t], sizeof(float)) == 0);
        }
    }

    // 1b. Bit-exact parity of cpu_dot_q4k_4rows_fixed<1> and <2> vs cpu_dot_q4k_2rows_fast
    {
        float o4_1[4][1];
        cpu_dot_q4k_4rows_fixed<1>(w0.data(), w1.data(), w0.data(), w1.data(), xqs, xds, xss, NB, o4_1);
        assert(std::memcmp(&o4_1[0][0], &ref0[0], sizeof(float)) == 0);
        assert(std::memcmp(&o4_1[1][0], &ref1[0], sizeof(float)) == 0);
        assert(std::memcmp(&o4_1[2][0], &ref0[0], sizeof(float)) == 0);
        assert(std::memcmp(&o4_1[3][0], &ref1[0], sizeof(float)) == 0);
        float o4_2[4][2];
        cpu_dot_q4k_4rows_fixed<2>(w0.data(), w1.data(), w0.data(), w1.data(), xqs, xds, xss, NB, o4_2);
        for (int t = 0; t < 2; ++t) {
            assert(std::memcmp(&o4_2[0][t], &ref0[t], sizeof(float)) == 0);
            assert(std::memcmp(&o4_2[1][t], &ref1[t], sizeof(float)) == 0);
            assert(std::memcmp(&o4_2[2][t], &ref0[t], sizeof(float)) == 0);
            assert(std::memcmp(&o4_2[3][t], &ref1[t], sizeof(float)) == 0);
        }
    }

    // 2. Concurrent zero-barrier mode==1 stress test vs 1-thread reference
    const size_t gu_row_bytes = 8 * sizeof(CpuBlockQ4K);
    const size_t up_off = 512 * gu_row_bytes;
    const size_t dn_row_bytes = 2 * sizeof(CpuBlockQ4K);
    const size_t dn_off = 2 * up_off;
    const size_t exp_bytes = dn_off + 2048 * dn_row_bytes;

    std::vector<uint8_t> expert_blob(exp_bytes, 0);
    for (size_t i = 0; i < exp_bytes; i += 144) {
        CpuBlockQ4K* blk = reinterpret_cast<CpuBlockQ4K*>(expert_blob.data() + i);
        blk->d = f32_to_fp16(0.01f);
        blk->dmin = f32_to_fp16(0.002f);
        for (int j = 0; j < 12; ++j) blk->scales[j] = (uint8_t)((i + j) & 0x3F);
        for (int j = 0; j < 128; ++j) blk->qs[j] = (uint8_t)((i * 7 + j * 13) & 0xFF);
    }

    constexpr int B = 4;
    std::vector<CpuBlockQ8_1> h_x_q8(B * 64);
    for (int t = 0; t < B; ++t) {
        for (int b = 0; b < 64; ++b) {
            h_x_q8[t * 64 + b].d = f32_to_fp16(0.02f * (t + 1));
            h_x_q8[t * 64 + b].s = f32_to_fp16(0.1f * (float)(b % 3));
            for (int k = 0; k < 32; ++k) h_x_q8[t * 64 + b].qs[k] = (int8_t)(((t + b + k) % 15) - 7);
        }
    }

    for (int n_groups : {1, 2, 5, 11}) {
        std::vector<ColdExpGroup> groups(n_groups);
        int pi = 0;
        for (int g = 0; g < n_groups; ++g) {
            groups[g].host_base = expert_blob.data();
            groups[g].count = (g % 4) + 1;
            for (int t = 0; t < groups[g].count; ++t) {
                groups[g].jobs[t].tok = t;
                groups[g].jobs[t].packed_idx = pi++;
                groups[g].jobs[t].weight = 0.25f * (float)(t + 1);
            }
        }
        std::vector<float> ref_out((size_t)pi * 2048, 0.0f);
        std::vector<float> par_out((size_t)pi * 2048, 0.0f);

        // Reference: single-thread mode==0
        cpu_eval_cold_q4k_layer(groups.data(), n_groups, h_x_q8.data(), B,
                                gu_row_bytes, up_off, dn_row_bytes, dn_off, ref_out.data(), 1);
        // Stress 20 iterations with 12 threads (triggers zero-barrier mode==1 since n_groups < 12)
        for (int iter = 0; iter < 20; ++iter) {
            std::fill(par_out.begin(), par_out.end(), -999.0f);
            cpu_eval_cold_q4k_layer(groups.data(), n_groups, h_x_q8.data(), B,
                                    gu_row_bytes, up_off, dn_row_bytes, dn_off, par_out.data(), 12);
            for (size_t idx = 0; idx < ref_out.size(); ++idx) {
                assert(std::fabs(par_out[idx] - ref_out[idx]) < 1e-5f);
            }
        }
    }
    // 3. LAMQ FWHT involution & RTR3/RTR4 dot product parity
    {
        constexpr int N = 512;
        alignas(32) float orig[N], buf[N];
        for (int i = 0; i < N; ++i) {
            orig[i] = ((float)((int)next_u8() - 128)) * 0.03125f;
            buf[i] = orig[i];
        }
        cpu_fwht_pow2(buf, N);
        cpu_fwht_pow2(buf, N);
        for (int i = 0; i < N; ++i) {
            assert(std::fabs(buf[i] - orig[i]) < 1e-4f);
        }

        std::vector<float> lut(4096);
        for (int i = 0; i < 4096; ++i) lut[i] = ((float)(i - 2048)) * 0.001f;
        std::vector<uint32_t> row4(64), row3(48);
        for (auto& w : row4) w = ((uint32_t)next_u8() << 24) | ((uint32_t)next_u8() << 16) | ((uint32_t)next_u8() << 8) | next_u8();
        for (auto& w : row3) w = ((uint32_t)next_u8() << 24) | ((uint32_t)next_u8() << 16) | ((uint32_t)next_u8() << 8) | next_u8();

        double ref4 = 0.0, ref3 = 0.0;
        for (int p = 0; p < N; ++p) {
            int bp4 = p * 4, wi4 = bp4 >> 5, off4 = bp4 & 31;
            uint64_t w01_4 = (uint64_t)row4[wi4] | ((wi4 + 1 < 64) ? ((uint64_t)row4[wi4 + 1] << 32) : 0ULL);
            ref4 += (double)lut[(w01_4 >> off4) & 4095u] * (double)orig[p];

            int bp3 = p * 3, wi3 = bp3 >> 5, off3 = bp3 & 31;
            uint64_t w01_3 = (uint64_t)row3[wi3] | ((wi3 + 1 < 48) ? ((uint64_t)row3[wi3 + 1] << 32) : 0ULL);
            ref3 += (double)lut[(w01_3 >> off3) & 4095u] * (double)orig[p];
        }
        float got4 = cpu_dot_rtr_row_rev<4>(row4.data(), 64, orig, lut.data(), N);
        float got3 = cpu_dot_rtr_row_rev<3>(row3.data(), 48, orig, lut.data(), N);
        assert(std::fabs(got4 - (float)ref4) < 1e-3f);
        assert(std::fabs(got3 - (float)ref3) < 1e-3f);
    }

    std::printf("ALL COLD MOE REGRESSION TESTS PASSED (MT=1..4 bit-exact + zero-barrier mode==1 20x stress + LAMQ FWHT/RTR3/RTR4)\n");
    return 0;
}
