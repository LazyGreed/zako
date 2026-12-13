#pragma once
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstring>
#include "lamq_rtr_common.hpp"
#include "cpu_cold_moe.hpp"

namespace q4iq {

// Fast in-place normalized Sylvester Walsh-Hadamard transform (power-of-2 N >= 8, AVX2).
static inline void cpu_fwht_pow2(float* x, int n) {
    // Stage h = 1, 2, 4 in scalar/register
    for (int i = 0; i < n; i += 8) {
        float a0 = x[i+0], a1 = x[i+1], a2 = x[i+2], a3 = x[i+3];
        float a4 = x[i+4], a5 = x[i+5], a6 = x[i+6], a7 = x[i+7];
        // h = 1
        float b0 = a0+a1, b1 = a0-a1, b2 = a2+a3, b3 = a2-a3;
        float b4 = a4+a5, b5 = a4-a5, b6 = a6+a7, b7 = a6-a7;
        // h = 2
        float c0 = b0+b2, c1 = b1+b3, c2 = b0-b2, c3 = b1-b3;
        float c4 = b4+b6, c5 = b5+b7, c6 = b4-b6, c7 = b5-b7;
        // h = 4
        x[i+0] = c0+c4; x[i+1] = c1+c5; x[i+2] = c2+c6; x[i+3] = c3+c7;
        x[i+4] = c0-c4; x[i+5] = c1-c5; x[i+6] = c2-c6; x[i+7] = c3-c7;
    }
    // Stages h >= 8
    for (int h = 8; h < n; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < n; i += step) {
#if defined(__x86_64__) || defined(_M_X64)
            for (int j = 0; j < h; j += 8) {
                __m256 va = _mm256_loadu_ps(x + i + j);
                __m256 vb = _mm256_loadu_ps(x + i + j + h);
                _mm256_storeu_ps(x + i + j,     _mm256_add_ps(va, vb));
                _mm256_storeu_ps(x + i + j + h, _mm256_sub_ps(va, vb));
            }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
            for (int j = 0; j < h; j += 4) {
                float32x4_t va = vld1q_f32(x + i + j);
                float32x4_t vb = vld1q_f32(x + i + j + h);
                vst1q_f32(x + i + j,     vaddq_f32(va, vb));
                vst1q_f32(x + i + j + h, vsubq_f32(va, vb));
            }
#else
            for (int j = 0; j < h; ++j) {
                float va = x[i + j], vb = x[i + j + h];
                x[i + j]     = va + vb;
                x[i + j + h] = va - vb;
            }
#endif
        }
    }
    const float inv_s = 1.0f / std::sqrt((float)n);
#if defined(__x86_64__) || defined(_M_X64)
    const __m256 inv = _mm256_set1_ps(inv_s);
    for (int i = 0; i < n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), inv));
    }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
    const float32x4_t inv = vdupq_n_f32(inv_s);
    for (int i = 0; i < n; i += 4) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), inv));
    }
#else
    for (int i = 0; i < n; ++i) x[i] *= inv_s;
#endif
}

static inline void cpu_rht_in_signs_f32(const float* x, const float* s_in, float* out, int n) {
#if defined(__x86_64__) || defined(_M_X64)
    for (int i = 0; i < n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(s_in + i)));
    }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
    for (int i = 0; i < n; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vld1q_f32(x + i), vld1q_f32(s_in + i)));
    }
#else
    for (int i = 0; i < n; ++i) out[i] = x[i] * s_in[i];
#endif
    cpu_fwht_pow2(out, n);
}

static inline void cpu_rht_in_bits(const float* x, const uint8_t* s_bits, float* out, int n) {
    for (int i = 0; i < n; i += 8) {
        uint8_t b = s_bits[i >> 3];
        for (int k = 0; k < 8; ++k) {
            out[i + k] = ((b >> k) & 1u) ? x[i + k] : -x[i + k];
        }
    }
    cpu_fwht_pow2(out, n);
}

static inline void cpu_rht_out_bits(float* y, const uint8_t* s_bits, int n) {
    cpu_fwht_pow2(y, n);
    for (int i = 0; i < n; i += 8) {
        uint8_t b = s_bits[i >> 3];
        for (int k = 0; k < 8; ++k) {
            if (!((b >> k) & 1u)) y[i + k] = -y[i + k];
        }
    }
}


// Reversed-column dot product for rtr3 (k=3) or rtr4 (k=4) against pre-reversed x_rev[c] = xr[n - 1 - c].
// Because rtr_bit_offsets(n, k) = (n - 1 - c) * k, iterating p = 0..n-1 sequentially reads bit offset p*k
// and multiplies by x_rev[p]! Zero reverse indexing in the inner loop!
template <int K_BITS>
static inline float cpu_dot_rtr_row_rev(
    const uint32_t* __restrict__ row_u32,
    int wpr,
    const float* __restrict__ x_rev,
    const float* __restrict__ lut,
    int n
) {
#if defined(__x86_64__) || defined(_M_X64)
    __m256 acc = _mm256_setzero_ps();
    alignas(32) int32_t idx8[8];
    if constexpr (K_BITS == 4) {
        // Every 8 cols = 32 bits = 1 word! Wait: 12-bit state crosses word boundary on last 2 cols of each word.
        for (int p = 0; p < n; p += 8) {
            int wi = p >> 3; // (p * 4) >> 5
            uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < wpr) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
            idx8[0] = (int32_t)((w01 >>  0) & 4095u);
            idx8[1] = (int32_t)((w01 >>  4) & 4095u);
            idx8[2] = (int32_t)((w01 >>  8) & 4095u);
            idx8[3] = (int32_t)((w01 >> 12) & 4095u);
            idx8[4] = (int32_t)((w01 >> 16) & 4095u);
            idx8[5] = (int32_t)((w01 >> 20) & 4095u);
            idx8[6] = (int32_t)((w01 >> 24) & 4095u);
            idx8[7] = (int32_t)((w01 >> 28) & 4095u);
            __m256i vi = _mm256_load_si256((const __m256i*)idx8);
            __m256 vw  = _mm256_i32gather_ps(lut, vi, 4);
            __m256 vx  = _mm256_loadu_ps(x_rev + p);
            acc = _mm256_fmadd_ps(vw, vx, acc);
        }
    } else {
        // K_BITS == 3: every 8 cols = 24 bits! Bit offset bp = p * 3.
        for (int p = 0; p < n; p += 8) {
            int bp = p * 3;
            int wi = bp >> 5;
            int off = bp & 31;
            uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < wpr) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
            uint64_t bits = w01 >> off; // holds at least 33 bits (need 21 + 12 = 33 bits!)
            if (off > 31) bits = 0; // unreachable
            // If off > 31 - 1? Wait: w01 has 64 bits; off <= 31 -> 64 - off >= 33 bits!
            // Max bit needed for 8th elem (k=7): 7*3 + 12 = 33 bits! EXACTLY fits in 64 - off >= 33!
            idx8[0] = (int32_t)((bits >>  0) & 4095u);
            idx8[1] = (int32_t)((bits >>  3) & 4095u);
            idx8[2] = (int32_t)((bits >>  6) & 4095u);
            idx8[3] = (int32_t)((bits >>  9) & 4095u);
            idx8[4] = (int32_t)((bits >> 12) & 4095u);
            idx8[5] = (int32_t)((bits >> 15) & 4095u);
            idx8[6] = (int32_t)((bits >> 18) & 4095u);
            idx8[7] = (int32_t)((bits >> 21) & 4095u);
            __m256i vi = _mm256_load_si256((const __m256i*)idx8);
            __m256 vw  = _mm256_i32gather_ps(lut, vi, 4);
            __m256 vx  = _mm256_loadu_ps(x_rev + p);
            acc = _mm256_fmadd_ps(vw, vx, acc);
        }
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    if constexpr (K_BITS == 4) {
        for (int p = 0; p < n; p += 8) {
            const int wi = p >> 3;
            const uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < wpr) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
            const float w_lo[4] = {
                lut[(w01 >>  0) & 4095u], lut[(w01 >>  4) & 4095u],
                lut[(w01 >>  8) & 4095u], lut[(w01 >> 12) & 4095u]
            };
            const float w_hi[4] = {
                lut[(w01 >> 16) & 4095u], lut[(w01 >> 20) & 4095u],
                lut[(w01 >> 24) & 4095u], lut[(w01 >> 28) & 4095u]
            };
            acc0 = vfmaq_f32(acc0, vld1q_f32(w_lo), vld1q_f32(x_rev + p));
            acc1 = vfmaq_f32(acc1, vld1q_f32(w_hi), vld1q_f32(x_rev + p + 4));
        }
    } else {
        for (int p = 0; p < n; p += 8) {
            const int bp = p * 3;
            const int wi = bp >> 5;
            const int off = bp & 31;
            const uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < wpr) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
            const uint64_t bits = w01 >> off;
            const float w_lo[4] = {
                lut[(bits >>  0) & 4095u], lut[(bits >>  3) & 4095u],
                lut[(bits >>  6) & 4095u], lut[(bits >>  9) & 4095u]
            };
            const float w_hi[4] = {
                lut[(bits >> 12) & 4095u], lut[(bits >> 15) & 4095u],
                lut[(bits >> 18) & 4095u], lut[(bits >> 21) & 4095u]
            };
            acc0 = vfmaq_f32(acc0, vld1q_f32(w_lo), vld1q_f32(x_rev + p));
            acc1 = vfmaq_f32(acc1, vld1q_f32(w_hi), vld1q_f32(x_rev + p + 4));
        }
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float acc = 0.0f;
    if constexpr (K_BITS == 4) {
        for (int p = 0; p < n; p += 8) {
            const int wi = p >> 3;
            const uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < wpr) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
            for (int k = 0; k < 8; ++k) {
                acc = std::fmaf(lut[(w01 >> (k * 4)) & 4095u], x_rev[p + k], acc);
            }
        }
    } else {
        for (int p = 0; p < n; p += 8) {
            const int bp = p * 3;
            const int wi = bp >> 5;
            const int off = bp & 31;
            const uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < wpr) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
            const uint64_t bits = w01 >> off;
            for (int k = 0; k < 8; ++k) {
                acc = std::fmaf(lut[(bits >> (k * 3)) & 4095u], x_rev[p + k], acc);
            }
        }
    }
    return acc;
#endif
}

// Evaluate a single LAMQ expert for M tokens (M <= 16) given pre-rotated & reversed xr_gu_rev[t][2048].
static inline void cpu_eval_lamq_expert_single(
    const uint8_t* blob,
    const float* lut_rtr3,
    const float* lut_rtr4,
    const float* xr_gu_rev_all, // [B, 2048]
    const ColdExpGroup& grp,
    float* h_cold_packed        // [n_cold, 2048]
) {
    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const uint32_t* gu_codes  = reinterpret_cast<const uint32_t*>(blob + hdr->gu_codes_off);
    const uint16_t* gu_scales = reinterpret_cast<const uint16_t*>(blob + hdr->gu_scales_off);
    const uint8_t*  gu_sout   = blob + hdr->gu_sout_off;
    const uint32_t* dn_codes  = reinterpret_cast<const uint32_t*>(blob + hdr->dn_codes_off);
    const uint16_t* dn_scales = reinterpret_cast<const uint16_t*>(blob + hdr->dn_scales_off);
    const uint8_t*  dn_sin    = blob + hdr->dn_sin_off;
    const uint8_t*  dn_sout   = blob + hdr->dn_sout_off;

    const int gu_wpr = (hdr->gu_k == 3) ? 192 : 256;
    const int dn_wpr = (hdr->dn_k == 3) ? 48  : 64;
    const float* gu_lut = (hdr->gu_k == 3) ? lut_rtr3 : lut_rtr4;
    const float* dn_lut = (hdr->dn_k == 3) ? lut_rtr3 : lut_rtr4;

    alignas(32) float gu_y[1024];
    alignas(32) float mid[512];
    alignas(32) float xr_dn[512];
    alignas(32) float xr_dn_rev[512];
    alignas(32) float dn_y[2048];

    for (int m = 0; m < grp.count; ++m) {
        const int tok = grp.jobs[m].tok;
        const int pi  = grp.jobs[m].packed_idx;
        const float w = grp.jobs[m].weight;
        const float* xrev = xr_gu_rev_all + (size_t)tok * 2048;

        // 1. GU matvec [1024, 2048]
        if (hdr->gu_k == 3) {
            for (int r = 0; r < 1024; ++r) {
                gu_y[r] = cpu_dot_rtr_row_rev<3>(gu_codes + (size_t)r * gu_wpr, gu_wpr, xrev, gu_lut, 2048) * cpu_fp16_to_f32(gu_scales[r]);
            }
        } else {
            for (int r = 0; r < 1024; ++r) {
                gu_y[r] = cpu_dot_rtr_row_rev<4>(gu_codes + (size_t)r * gu_wpr, gu_wpr, xrev, gu_lut, 2048) * cpu_fp16_to_f32(gu_scales[r]);
            }
        }
        cpu_rht_out_bits(gu_y, gu_sout, 1024);

        // 2. SiLU(gate) * up
        for (int i = 0; i < 512; ++i) {
            float g = gu_y[i];
            float u = gu_y[512 + i];
            mid[i] = (g / (1.0f + std::exp(-g))) * u;
        }

        // 3. DN input rotation + reverse
        cpu_rht_in_bits(mid, dn_sin, xr_dn, 512);
        for (int p = 0; p < 512; ++p) xr_dn_rev[p] = xr_dn[511 - p];

        // 4. DN matvec [2048, 512]
        if (hdr->dn_k == 3) {
            for (int r = 0; r < 2048; ++r) {
                dn_y[r] = cpu_dot_rtr_row_rev<3>(dn_codes + (size_t)r * dn_wpr, dn_wpr, xr_dn_rev, dn_lut, 512) * cpu_fp16_to_f32(dn_scales[r]);
            }
        } else {
            for (int r = 0; r < 2048; ++r) {
                dn_y[r] = cpu_dot_rtr_row_rev<4>(dn_codes + (size_t)r * dn_wpr, dn_wpr, xr_dn_rev, dn_lut, 512) * cpu_fp16_to_f32(dn_scales[r]);
            }
        }
        cpu_rht_out_bits(dn_y, dn_sout, 2048);

        // 5. Scale by router weight -> h_cold_packed[pi]
        float* dst = h_cold_packed + (size_t)pi * 2048;
#if defined(__x86_64__) || defined(_M_X64)
        __m256 vw = _mm256_set1_ps(w);
        for (int r = 0; r < 2048; r += 8) {
            _mm256_storeu_ps(dst + r, _mm256_mul_ps(_mm256_loadu_ps(dn_y + r), vw));
        }
#elif (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
        float32x4_t vw = vdupq_n_f32(w);
        for (int r = 0; r < 2048; r += 4) {
            vst1q_f32(dst + r, vmulq_f32(vld1q_f32(dn_y + r), vw));
        }
#else
        for (int r = 0; r < 2048; ++r) dst[r] = dn_y[r] * w;
#endif
    }
}

// Parallel evaluation across 8 pinned cores via existing CpuColdPool::parallel_for!
static inline void cpu_eval_cold_lamq_layer(
    const ColdExpGroup* groups, int n_groups,
    const float* x_f32, int B, // [B, 2048]
    const float* gu_s_in,      // [2048]
    const float* lut_rtr3,
    const float* lut_rtr4,
    float* h_cold_packed,
    int n_threads
) {
    if (n_groups <= 0) return;
    alignas(32) float xr_gu_rev[16 * 2048];
    alignas(32) float tmp[2048];
    for (int t = 0; t < B; ++t) {
        cpu_rht_in_signs_f32(x_f32 + (size_t)t * 2048, gu_s_in, tmp, 2048);
        float* dst = xr_gu_rev + (size_t)t * 2048;
        for (int p = 0; p < 2048; ++p) dst[p] = tmp[2047 - p];
    }
    struct LamqCtx {
        const ColdExpGroup* groups;
        const float* lut3;
        const float* lut4;
        const float* xr_gu_rev;
        float* h_cold_packed;
    } ctx{groups, lut_rtr3, lut_rtr4, xr_gu_rev, h_cold_packed};
    auto work = [](int gi, void* p) {
        auto* c = reinterpret_cast<LamqCtx*>(p);
        cpu_eval_lamq_expert_single(c->groups[gi].host_base, c->lut3, c->lut4, c->xr_gu_rev, c->groups[gi], c->h_cold_packed);
    };
    cpu_parallel_for(n_groups, std::min(n_threads, n_groups), work, &ctx);
}

} // namespace q4iq
