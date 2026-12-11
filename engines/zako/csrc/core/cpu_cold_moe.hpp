#pragma once
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <thread>
#include <vector>
#include <fstream>
#include <sstream>
#include <set>
#include <string>
#include <errno.h>
#include "engine_contracts.hpp"

namespace q4iq {

static inline float cpu_fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline void cpu_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

struct CpuBlockQ4K {
    uint16_t d, dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct CpuBlockQ8_1 {
    uint16_t d, s;
    int8_t qs[32];
};

static inline int hsum_epi32_avx(__m256i v) {
    __m128i lo = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
    lo = _mm_add_epi32(lo, _mm_srli_si128(lo, 4));
    return _mm_cvtsi128_si32(lo);
}

static inline float hsum_ps_avx(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

// Fast Q4_K dot product using Intel i7-14700F AVX-VNNI (vpdpbusd) with pre-unpacked float x_d/x_s
static inline void cpu_dot_q4k_row_multi_fast(
    const CpuBlockQ4K* __restrict__ w,
    const int8_t* const* __restrict__ xqs,   // [M] -> [nb*8 * 32] contiguous int8
    const float* const* __restrict__ xds,    // [M] -> [nb*8] float d
    const float* const* __restrict__ xss,    // [M] -> [nb*8] float s
    int M,
    int nb,
    float* __restrict__ out
) {
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    const __m256i zero    = _mm256_setzero_si256();
#if !defined(__AVXVNNI__)
    const __m256i ones16  = _mm256_set1_epi16(1);
#endif
    for (int t = 0; t < M; ++t) out[t] = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d    = cpu_fp16_to_f32(w[i].d);
        const float dmin = cpu_fp16_to_f32(w[i].dmin);
        const uint8_t* sc_ptr = w[i].scales;
        const uint8_t* q = w[i].qs;

        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t sc0, m0, sc1, m1;
            cpu_get_scale_min_k4(chunk * 2,     sc_ptr, sc0, m0);
            cpu_get_scale_min_k4(chunk * 2 + 1, sc_ptr, sc1, m1);
            const float d_sc0 = d * (float)sc0, d_m0 = dmin * (float)m0;
            const float d_sc1 = d * (float)sc1, d_m1 = dmin * (float)m1;

            const __m256i qw = _mm256_loadu_si256((const __m256i*)(q + chunk * 32));
            const __m256i ql = _mm256_and_si256(qw, lowMask);
            const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qw, 4), lowMask);

            const int b0 = i * 8 + chunk * 2;
            const int b1 = b0 + 1;
            for (int t = 0; t < M; ++t) {
                __m256i xl = _mm256_loadu_si256((const __m256i*)(xqs[t] + b0 * 32));
                __m256i xh = _mm256_loadu_si256((const __m256i*)(xqs[t] + b1 * 32));
#if defined(__AVXVNNI__)
                __m256i s0 = _mm256_dpbusd_avx_epi32(zero, ql, xl);
                __m256i s1 = _mm256_dpbusd_avx_epi32(zero, qh, xh);
#else
                __m256i s0 = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, xl), ones16);
                __m256i s1 = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, xh), ones16);
#endif
                int sumi0 = hsum_epi32_avx(s0);
                int sumi1 = hsum_epi32_avx(s1);
                out[t] += (d_sc0 * xds[t][b0] * (float)sumi0 - d_m0 * xss[t][b0])
                        + (d_sc1 * xds[t][b1] * (float)sumi1 - d_m1 * xss[t][b1]);
            }
        }
    }
}


// Wave 104: Canonical Zero-Spill FP32-FMA AVX-VNNI Q4_K 2-Row Microkernel (single template for M in {1,2,3,4} + generic fallback)
template <int MT>
static inline void cpu_dot_q4k_2rows_fixed(
    const CpuBlockQ4K* __restrict__ w0,
    const CpuBlockQ4K* __restrict__ w1,
    const int8_t* const* __restrict__ xqs,
    const float* const* __restrict__ xds,
    const float* const* __restrict__ xss,
    int nb,
    float* __restrict__ out0,
    float* __restrict__ out1
) {
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    const __m256i zero    = _mm256_setzero_si256();
#if !defined(__AVXVNNI__)
    const __m256i ones16  = _mm256_set1_epi16(1);
#endif
    __m256 acc0[MT], acc1[MT];
    float  sub0[MT], sub1[MT];
    const int8_t* xqp[MT];
    const float*  xdp[MT];
    const float*  xsp[MT];
    for (int t = 0; t < MT; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
        sub0[t] = 0.0f;
        sub1[t] = 0.0f;
        xqp[t]  = xqs[t];
        xdp[t]  = xds[t];
        xsp[t]  = xss[t];
    }
    for (int i = 0; i < nb; ++i) {
        const float d0 = cpu_fp16_to_f32(w0[i].d), dm0 = cpu_fp16_to_f32(w0[i].dmin);
        const float d1 = cpu_fp16_to_f32(w1[i].d), dm1 = cpu_fp16_to_f32(w1[i].dmin);
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t s00, m00, s01, m01, s10, m10, s11, m11;
            cpu_get_scale_min_k4(chunk * 2,     w0[i].scales, s00, m00);
            cpu_get_scale_min_k4(chunk * 2 + 1, w0[i].scales, s01, m01);
            cpu_get_scale_min_k4(chunk * 2,     w1[i].scales, s10, m10);
            cpu_get_scale_min_k4(chunk * 2 + 1, w1[i].scales, s11, m11);
            const float ds00 = d0 * s00, mm00 = dm0 * m00, ds01 = d0 * s01, mm01 = dm0 * m01;
            const float ds10 = d1 * s10, mm10 = dm1 * m10, ds11 = d1 * s11, mm11 = dm1 * m11;
            const __m256i qw0 = _mm256_loadu_si256((const __m256i*)(w0[i].qs + chunk * 32));
            const __m256i qw1 = _mm256_loadu_si256((const __m256i*)(w1[i].qs + chunk * 32));
            const __m256i ql0 = _mm256_and_si256(qw0, lowMask);
            const __m256i qh0 = _mm256_and_si256(_mm256_srli_epi16(qw0, 4), lowMask);
            const __m256i ql1 = _mm256_and_si256(qw1, lowMask);
            const __m256i qh1 = _mm256_and_si256(_mm256_srli_epi16(qw1, 4), lowMask);
            const int b0 = i * 8 + chunk * 2;
            const int b1 = b0 + 1;
            for (int t = 0; t < MT; ++t) {
                const __m256i xl = _mm256_loadu_si256((const __m256i*)(xqp[t] + b0 * 32));
                const __m256i xh = _mm256_loadu_si256((const __m256i*)(xqp[t] + b1 * 32));
                const float xd0 = xdp[t][b0], xs0 = xsp[t][b0];
                const float xd1 = xdp[t][b1], xs1 = xsp[t][b1];
#if defined(__AVXVNNI__)
                __m256i p0l = _mm256_dpbusd_avx_epi32(zero, ql0, xl);
                __m256i p0h = _mm256_dpbusd_avx_epi32(zero, qh0, xh);
                __m256i p1l = _mm256_dpbusd_avx_epi32(zero, ql1, xl);
                __m256i p1h = _mm256_dpbusd_avx_epi32(zero, qh1, xh);
#else
                __m256i p0l = _mm256_madd_epi16(_mm256_maddubs_epi16(ql0, xl), ones16);
                __m256i p0h = _mm256_madd_epi16(_mm256_maddubs_epi16(qh0, xh), ones16);
                __m256i p1l = _mm256_madd_epi16(_mm256_maddubs_epi16(ql1, xl), ones16);
                __m256i p1h = _mm256_madd_epi16(_mm256_maddubs_epi16(qh1, xh), ones16);
#endif
                acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0l), _mm256_set1_ps(ds00 * xd0), acc0[t]);
                acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0h), _mm256_set1_ps(ds01 * xd1), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1l), _mm256_set1_ps(ds10 * xd0), acc1[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1h), _mm256_set1_ps(ds11 * xd1), acc1[t]);
                sub0[t] += mm00 * xs0 + mm01 * xs1;
                sub1[t] += mm10 * xs0 + mm11 * xs1;
            }
        }
    }
    for (int t = 0; t < MT; ++t) {
        out0[t] = hsum_ps_avx(acc0[t]) - sub0[t];
        out1[t] = hsum_ps_avx(acc1[t]) - sub1[t];
    }
}

static inline void cpu_dot_q4k_2rows_fast(
    const CpuBlockQ4K* __restrict__ w0,
    const CpuBlockQ4K* __restrict__ w1,
    const int8_t* const* __restrict__ xqs,
    const float* const* __restrict__ xds,
    const float* const* __restrict__ xss,
    int M,
    int nb,
    float* __restrict__ out0,
    float* __restrict__ out1
) {
    switch (M) {
        case 1: cpu_dot_q4k_2rows_fixed<1>(w0, w1, xqs, xds, xss, nb, out0, out1); return;
        case 2: cpu_dot_q4k_2rows_fixed<2>(w0, w1, xqs, xds, xss, nb, out0, out1); return;
        case 3: cpu_dot_q4k_2rows_fixed<3>(w0, w1, xqs, xds, xss, nb, out0, out1); return;
        case 4: cpu_dot_q4k_2rows_fixed<4>(w0, w1, xqs, xds, xss, nb, out0, out1); return;
        default: break;
    }
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    const __m256i zero    = _mm256_setzero_si256();
#if !defined(__AVXVNNI__)
    const __m256i ones16  = _mm256_set1_epi16(1);
#endif
    __m256 acc0[16], acc1[16];
    float  sub0[16], sub1[16];
    for (int t = 0; t < M; ++t) {
        acc0[t] = _mm256_setzero_ps();
        acc1[t] = _mm256_setzero_ps();
        sub0[t] = 0.0f;
        sub1[t] = 0.0f;
    }
    for (int i = 0; i < nb; ++i) {
        const float d0 = cpu_fp16_to_f32(w0[i].d), dm0 = cpu_fp16_to_f32(w0[i].dmin);
        const float d1 = cpu_fp16_to_f32(w1[i].d), dm1 = cpu_fp16_to_f32(w1[i].dmin);
        for (int chunk = 0; chunk < 4; ++chunk) {
            uint8_t s00, m00, s01, m01, s10, m10, s11, m11;
            cpu_get_scale_min_k4(chunk * 2,     w0[i].scales, s00, m00);
            cpu_get_scale_min_k4(chunk * 2 + 1, w0[i].scales, s01, m01);
            cpu_get_scale_min_k4(chunk * 2,     w1[i].scales, s10, m10);
            cpu_get_scale_min_k4(chunk * 2 + 1, w1[i].scales, s11, m11);
            const float ds00 = d0 * s00, mm00 = dm0 * m00, ds01 = d0 * s01, mm01 = dm0 * m01;
            const float ds10 = d1 * s10, mm10 = dm1 * m10, ds11 = d1 * s11, mm11 = dm1 * m11;
            const __m256i qw0 = _mm256_loadu_si256((const __m256i*)(w0[i].qs + chunk * 32));
            const __m256i qw1 = _mm256_loadu_si256((const __m256i*)(w1[i].qs + chunk * 32));
            const __m256i ql0 = _mm256_and_si256(qw0, lowMask);
            const __m256i qh0 = _mm256_and_si256(_mm256_srli_epi16(qw0, 4), lowMask);
            const __m256i ql1 = _mm256_and_si256(qw1, lowMask);
            const __m256i qh1 = _mm256_and_si256(_mm256_srli_epi16(qw1, 4), lowMask);
            const int b0 = i * 8 + chunk * 2;
            const int b1 = b0 + 1;
            for (int t = 0; t < M; ++t) {
                const __m256i xl = _mm256_loadu_si256((const __m256i*)(xqs[t] + b0 * 32));
                const __m256i xh = _mm256_loadu_si256((const __m256i*)(xqs[t] + b1 * 32));
                const float xd0 = xds[t][b0], xs0 = xss[t][b0];
                const float xd1 = xds[t][b1], xs1 = xss[t][b1];
#if defined(__AVXVNNI__)
                __m256i p0l = _mm256_dpbusd_avx_epi32(zero, ql0, xl);
                __m256i p0h = _mm256_dpbusd_avx_epi32(zero, qh0, xh);
                __m256i p1l = _mm256_dpbusd_avx_epi32(zero, ql1, xl);
                __m256i p1h = _mm256_dpbusd_avx_epi32(zero, qh1, xh);
#else
                __m256i p0l = _mm256_madd_epi16(_mm256_maddubs_epi16(ql0, xl), ones16);
                __m256i p0h = _mm256_madd_epi16(_mm256_maddubs_epi16(qh0, xh), ones16);
                __m256i p1l = _mm256_madd_epi16(_mm256_maddubs_epi16(ql1, xl), ones16);
                __m256i p1h = _mm256_madd_epi16(_mm256_maddubs_epi16(qh1, xh), ones16);
#endif
                acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0l), _mm256_set1_ps(ds00 * xd0), acc0[t]);
                acc0[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0h), _mm256_set1_ps(ds01 * xd1), acc0[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1l), _mm256_set1_ps(ds10 * xd0), acc1[t]);
                acc1[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1h), _mm256_set1_ps(ds11 * xd1), acc1[t]);
                sub0[t] += mm00 * xs0 + mm01 * xs1;
                sub1[t] += mm10 * xs0 + mm11 * xs1;
            }
        }
    }
    for (int t = 0; t < M; ++t) {
        out0[t] = hsum_ps_avx(acc0[t]) - sub0[t];
        out1[t] = hsum_ps_avx(acc1[t]) - sub1[t];
    }
}

// Wave 105: Canonical 4-Row Zero-Spill AVX-VNNI Microkernel (MT in {1, 2}; halves L1 x-loads & loop overhead on GU & DN!)
template <int MT>
static inline void cpu_dot_q4k_4rows_fixed(
    const CpuBlockQ4K* __restrict__ w0,
    const CpuBlockQ4K* __restrict__ w1,
    const CpuBlockQ4K* __restrict__ w2,
    const CpuBlockQ4K* __restrict__ w3,
    const int8_t* const* __restrict__ xqs,
    const float* const* __restrict__ xds,
    const float* const* __restrict__ xss,
    int nb,
    float out[4][MT]
) {
    const __m256i lowMask = _mm256_set1_epi8(0x0F);
    const __m256i zero    = _mm256_setzero_si256();
#if !defined(__AVXVNNI__)
    const __m256i ones16  = _mm256_set1_epi16(1);
#endif
    __m256 a0[MT], a1[MT], a2[MT], a3[MT];
    float  s0[MT], s1[MT], s2[MT], s3[MT];
    const int8_t* xqp[MT];
    const float*  xdp[MT];
    const float*  xsp[MT];
    for (int t = 0; t < MT; ++t) {
        a0[t] = _mm256_setzero_ps(); a1[t] = _mm256_setzero_ps();
        a2[t] = _mm256_setzero_ps(); a3[t] = _mm256_setzero_ps();
        s0[t] = 0.0f; s1[t] = 0.0f; s2[t] = 0.0f; s3[t] = 0.0f;
        xqp[t] = xqs[t]; xdp[t] = xds[t]; xsp[t] = xss[t];
    }

    for (int i = 0; i < nb; ++i) {
        const float d0 = cpu_fp16_to_f32(w0[i].d), dm0 = cpu_fp16_to_f32(w0[i].dmin);
        const float d1 = cpu_fp16_to_f32(w1[i].d), dm1 = cpu_fp16_to_f32(w1[i].dmin);
        const float d2 = cpu_fp16_to_f32(w2[i].d), dm2 = cpu_fp16_to_f32(w2[i].dmin);
        const float d3 = cpu_fp16_to_f32(w3[i].d), dm3 = cpu_fp16_to_f32(w3[i].dmin);
        for (int chunk = 0; chunk < 4; ++chunk) {
            const int b0 = i * 8 + chunk * 2;
            const int b1 = b0 + 1;
            __m256i xl[MT], xh[MT];
            float xd0[MT], xs0[MT], xd1[MT], xs1[MT];
            for (int t = 0; t < MT; ++t) {
                xl[t] = _mm256_loadu_si256((const __m256i*)(xqp[t] + b0 * 32));
                xh[t] = _mm256_loadu_si256((const __m256i*)(xqp[t] + b1 * 32));
                xd0[t] = xdp[t][b0]; xs0[t] = xsp[t][b0];
                xd1[t] = xdp[t][b1]; xs1[t] = xsp[t][b1];
            }
            auto accum_row = [&](const CpuBlockQ4K& wb, float d, float dm, __m256 acc[MT], float sub[MT]) {
                uint8_t sc0, mn0, sc1, mn1;
                cpu_get_scale_min_k4(chunk * 2,     wb.scales, sc0, mn0);
                cpu_get_scale_min_k4(chunk * 2 + 1, wb.scales, sc1, mn1);
                const float ds0 = d * sc0, mm0 = dm * mn0;
                const float ds1 = d * sc1, mm1 = dm * mn1;
                const __m256i qw = _mm256_loadu_si256((const __m256i*)(wb.qs + chunk * 32));
                const __m256i ql = _mm256_and_si256(qw, lowMask);
                const __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qw, 4), lowMask);
                for (int t = 0; t < MT; ++t) {
#if defined(__AVXVNNI__)
                    __m256i pl = _mm256_dpbusd_avx_epi32(zero, ql, xl[t]);
                    __m256i ph = _mm256_dpbusd_avx_epi32(zero, qh, xh[t]);
#else
                    __m256i pl = _mm256_madd_epi16(_mm256_maddubs_epi16(ql, xl[t]), ones16);
                    __m256i ph = _mm256_madd_epi16(_mm256_maddubs_epi16(qh, xh[t]), ones16);
#endif
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pl), _mm256_set1_ps(ds0 * xd0[t]), acc[t]);
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ph), _mm256_set1_ps(ds1 * xd1[t]), acc[t]);
                    sub[t] += mm0 * xs0[t] + mm1 * xs1[t];
                }
            };
            accum_row(w0[i], d0, dm0, a0, s0);
            accum_row(w1[i], d1, dm1, a1, s1);
            accum_row(w2[i], d2, dm2, a2, s2);
            accum_row(w3[i], d3, dm3, a3, s3);
        }
    }
    for (int t = 0; t < MT; ++t) {
        out[0][t] = hsum_ps_avx(a0[t]) - s0[t];
        out[1][t] = hsum_ps_avx(a1[t]) - s1[t];
        out[2][t] = hsum_ps_avx(a2[t]) - s2[t];
        out[3][t] = hsum_ps_avx(a3[t]) - s3[t];
    }
}

struct ColdSlotJob {
    int tok;
    int slot;
    int packed_idx; // direct index into h_cold_packed (zero post-memcpy!)
    float weight;
};

struct ColdExpGroup {
    int exp_id;
    const uint8_t* host_base;
    int count;
    ColdSlotJob jobs[16];
};

static inline void quantize_f32_512_to_q8(
    const float* __restrict__ src512,
    int8_t* __restrict__ dst_qs,
    float* __restrict__ dst_d,
    float* __restrict__ dst_s
) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < 16; ++b) {
        const float* src = src512 + b * 32;
        __m256 v0 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src));
        __m256 v1 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 8));
        __m256 v2 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 16));
        __m256 v3 = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + 24));
        __m256 vmax = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const __m256 vinv = _mm256_set1_ps(inv_d);
        const __m256i vmin = _mm256_set1_epi32(-127);
        const __m256i vmaxi = _mm256_set1_epi32(127);
        __m256i q0 = _mm256_min_epi32(vmaxi, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src),      vinv))));
        __m256i q1 = _mm256_min_epi32(vmaxi, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 8),  vinv))));
        __m256i q2 = _mm256_min_epi32(vmaxi, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 16), vinv))));
        __m256i q3 = _mm256_min_epi32(vmaxi, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(src + 24), vinv))));
        int sumq = hsum_epi32_avx(_mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3)));
        __m256i p01 = _mm256_packs_epi32(q0, q1);
        __m256i p23 = _mm256_packs_epi32(q2, q3);
        p01 = _mm256_permute4x64_epi64(p01, 0xD8);
        p23 = _mm256_permute4x64_epi64(p23, 0xD8);
        __m256i p8 = _mm256_packs_epi16(p01, p23);
        p8 = _mm256_permute4x64_epi64(p8, 0xD8);
        _mm256_storeu_si256((__m256i*)(dst_qs + b * 32), p8);
        // Match GPU block_q8_1 FP16 (half d, s) precision so CPU/GPU expert swaps preserve parity
        float d16 = cpu_fp16_to_f32(_cvtss_sh(d, 0));
        float s16 = cpu_fp16_to_f32(_cvtss_sh((float)sumq * d16, 0));
        dst_d[b] = d16;
        dst_s[b] = s16;
    }
}

// Persistent P-Core Pinned AVX-VNNI Worker Pool (strictly <= 12 threads, zero OpenMP barriers!)
class ColdMoeWorkerPool {
public:
    static constexpr int MAX_THREADS = 12;

    // Task state shared across workers
    const ColdExpGroup* groups = nullptr;
    int n_groups = 0;
    size_t gu_row_bytes = 0, up_off = 0, dn_row_bytes = 0, dn_off = 0;
    float* h_cold_packed = nullptr;
    int mode = 0;
    void (*custom_fn)(int, void*) = nullptr;
    void* custom_ctx = nullptr;
    int n_custom_items = 0; // 0 = fused per-group (n_groups >= n_threads), 1 = row-parallel phase 1 (GU+Q8), 2 = row-parallel phase 2 (DN)

    alignas(64) int8_t  x_qs[16][64 * 32];
    alignas(64) float   x_d[16][64];
    alignas(64) float   x_s[16][64];
    alignas(64) int8_t  inter_qs[128][16][16 * 32];
    alignas(64) float   inter_d[128][16][16];
    alignas(64) float   inter_s[128][16][16];
    alignas(64) float   gu_act[128][16][512];

    alignas(64) std::atomic<uint64_t> job_gen{0};
    alignas(64) std::atomic<int> done_cnt{0};
    alignas(64) std::atomic<int> next_item{0};
    alignas(64) std::atomic<int> next_item2{0};
    alignas(64) std::atomic<int> dn_ready_idx{0};
    alignas(64) std::atomic<int> dn_ready_groups[128];
    alignas(64) std::atomic<int> gu_rem[128];
    alignas(64) std::atomic<bool> shutdown_flag{false};

    int n_threads = 0;
    std::vector<std::thread> workers;

    std::vector<int> discovered_cpus;
    std::atomic<int> affinity_errors{0};
    std::atomic<int> affinity_verified{0};

    static std::vector<int> parse_cpu_list_str(const std::string& s) {
        std::vector<int> out;
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            auto dash = tok.find('-');
            if (dash != std::string::npos) {
                int lo = std::stoi(tok.substr(0, dash));
                int hi = std::stoi(tok.substr(dash + 1));
                for (int c = lo; c <= hi; ++c) out.push_back(c);
            } else {
                out.push_back(std::stoi(tok));
            }
        }
        return out;
    }

    static bool read_sysfs_line(const std::string& path, std::string& out) {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        std::getline(f, out);
        return !out.empty();
    }

    static const std::vector<int>& initial_allowed_cpus() {
        // Capture process-level allowed CPUs ONCE before tid=0 pins itself to a single core.
        static const std::vector<int> cached = []() {
            cpu_set_t allowed;
            CPU_ZERO(&allowed);
            std::vector<int> list;
            if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
                for (int c = 0; c < CPU_SETSIZE; ++c) {
                    if (CPU_ISSET(c, &allowed)) list.push_back(c);
                }
            }
            if (list.empty()) {
                int ncpu = (int)std::thread::hardware_concurrency();
                for (int c = 0; c < std::max(1, ncpu); ++c) list.push_back(c);
            }
            return list;
        }();
        return cached;
    }

    static std::vector<int> discover_physical_cpus(int need) {
        const std::vector<int>& allowed_list = initial_allowed_cpus();
        std::set<int> allowed_set(allowed_list.begin(), allowed_list.end());

        if (const char* env_list = std::getenv("BW_CPU_AFFINITY_LIST"); env_list && *env_list) {
            std::vector<int> custom;
            for (int c : parse_cpu_list_str(env_list)) {
                if (allowed_set.count(c)) custom.push_back(c);
            }
            if ((int)custom.size() >= need) {
                custom.resize(need);
                return custom;
            }
        }

        auto pick_unique_cores = [&](const std::vector<int>& candidates, std::vector<int>& dst, std::set<int>& used_cpus) {
            std::set<int> seen_core_ids;
            for (int c : candidates) {
                if (!allowed_set.count(c) || used_cpus.count(c)) continue;
                std::string cid_str;
                int cid = c;
                if (read_sysfs_line("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/core_id", cid_str)) {
                    try { cid = std::stoi(cid_str); } catch (...) { cid = c; }
                }
                if (seen_core_ids.insert(cid).second) {
                    dst.push_back(c);
                    used_cpus.insert(c);
                    if ((int)dst.size() >= need) return;
                }
            }
        };

        std::vector<int> selected;
        std::set<int> used;
        std::string pcore_s, ecore_s;
        if (read_sysfs_line("/sys/devices/cpu_core/cpus", pcore_s)) {
            pick_unique_cores(parse_cpu_list_str(pcore_s), selected, used);
        }
        if ((int)selected.size() < need && read_sysfs_line("/sys/devices/cpu_atom/cpus", ecore_s)) {
            pick_unique_cores(parse_cpu_list_str(ecore_s), selected, used);
        }
        if ((int)selected.size() < need) {
            pick_unique_cores(allowed_list, selected, used);
        }
        for (int c : allowed_list) {
            if ((int)selected.size() >= need) break;
            if (used.insert(c).second) selected.push_back(c);
        }
        return selected;
    }

    void pin_and_verify_thread(int tid) {
        if (tid < 0 || tid >= (int)discovered_cpus.size()) return;
        int target_cpu = discovered_cpus[tid];
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        CPU_SET(target_cpu, &cpuset);
        int rc = pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
        if (rc != 0) {
            affinity_errors.fetch_add(1, std::memory_order_relaxed);
            fprintf(stderr, "[cpu_cold] ERROR: pthread_setaffinity_np(tid=%d, cpu=%d) failed (rc=%d)\n", tid, target_cpu, rc);
            return;
        }
        cpu_set_t verify;
        CPU_ZERO(&verify);
        int grc = pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &verify);
        if (grc != 0 || !CPU_ISSET(target_cpu, &verify) || CPU_COUNT(&verify) != 1) {
            affinity_errors.fetch_add(1, std::memory_order_relaxed);
            fprintf(stderr, "[cpu_cold] ERROR: affinity verification failed for tid=%d target_cpu=%d (grc=%d count=%d)\n",
                    tid, target_cpu, grc, CPU_COUNT(&verify));
            return;
        }
        affinity_verified.fetch_add(1, std::memory_order_relaxed);
    }

    void init(int req_threads) {
        int clamped = std::max(1, std::min(MAX_THREADS, req_threads));
        // Persistent grow-only pool: never tear down & respawn pinned workers when a smaller item count arrives.
        if (n_threads >= clamped) return;
        stop();
        n_threads = clamped;
        discovered_cpus = discover_physical_cpus(n_threads);
        affinity_errors.store(0, std::memory_order_relaxed);
        affinity_verified.store(0, std::memory_order_relaxed);
        shutdown_flag.store(false, std::memory_order_relaxed);
        job_gen.store(0, std::memory_order_relaxed);
        pin_and_verify_thread(0);
        workers.reserve(n_threads - 1);
        for (int t = 1; t < n_threads; ++t) {
            workers.emplace_back([this, t]() {
                pin_and_verify_thread(t);
                uint64_t seen_gen = 0;
                while (true) {
                    int spins = 0;
                    uint64_t g;
                    while ((g = job_gen.load(std::memory_order_acquire)) == seen_gen) {
                        if (shutdown_flag.load(std::memory_order_relaxed)) return;
                        if (spins < 50000) {
                            _mm_pause();
                            ++spins;
                        } else {
                            std::this_thread::yield();
                        }
                    }
                    if (shutdown_flag.load(std::memory_order_relaxed)) return;
                    seen_gen = g;
                    run_worker(t);
                    done_cnt.fetch_add(1, std::memory_order_release);
                }
            });
        }
        for (int sp = 0; sp < 10000 && (affinity_verified.load() + affinity_errors.load()) < n_threads; ++sp) {
            std::this_thread::yield();
        }
        fprintf(stderr, "[cpu_cold] Topology pinned %d/%d threads (errors=%d) CPUs=[",
                affinity_verified.load(), n_threads, affinity_errors.load());
        for (size_t i = 0; i < discovered_cpus.size(); ++i) {
            fprintf(stderr, "%s%d", i ? "," : "", discovered_cpus[i]);
        }
        fprintf(stderr, "]\n");
    }

    void stop() {
        if (!workers.empty()) {
            shutdown_flag.store(true, std::memory_order_release);
            job_gen.fetch_add(1, std::memory_order_release);
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
            workers.clear();
        }
        n_threads = 0;
    }

    ~ColdMoeWorkerPool() { stop(); }

    // Wave 105: Canonical Gate+Up+SiLU range helper (shared by mode==0 and mode==1; 4-row MT in {1,2} + 2-row fallback)
    inline void run_gu_range(
        const ColdExpGroup& grp,
        const int8_t* const* xqs, const float* const* xds, const float* const* xss,
        int r0, int r_end,
        float dst_gu[16][512]
    ) const {
        const int M = grp.count;
        if (M == 1) {
            for (int r = r0; r < r_end; r += 2) {
                if (r + 2 < r_end) {
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + (size_t)(r + 2) * gu_row_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + up_off + (size_t)(r + 2) * gu_row_bytes), _MM_HINT_T0);
                }
                float d4[4][1];
                cpu_dot_q4k_4rows_fixed<1>(
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + (size_t)(r + 0) * gu_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + (size_t)(r + 1) * gu_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + up_off + (size_t)(r + 0) * gu_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + up_off + (size_t)(r + 1) * gu_row_bytes),
                    xqs, xds, xss, 8, d4);
                dst_gu[0][r + 0] = (d4[0][0] / (1.0f + expf(-d4[0][0]))) * d4[2][0];
                dst_gu[0][r + 1] = (d4[1][0] / (1.0f + expf(-d4[1][0]))) * d4[3][0];
            }
        } else if (M == 2) {
            for (int r = r0; r < r_end; r += 2) {
                if (r + 2 < r_end) {
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + (size_t)(r + 2) * gu_row_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + up_off + (size_t)(r + 2) * gu_row_bytes), _MM_HINT_T0);
                }
                float d4[4][2];
                cpu_dot_q4k_4rows_fixed<2>(
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + (size_t)(r + 0) * gu_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + (size_t)(r + 1) * gu_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + up_off + (size_t)(r + 0) * gu_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + up_off + (size_t)(r + 1) * gu_row_bytes),
                    xqs, xds, xss, 8, d4);
                for (int t = 0; t < 2; ++t) {
                    dst_gu[t][r + 0] = (d4[0][t] / (1.0f + expf(-d4[0][t]))) * d4[2][t];
                    dst_gu[t][r + 1] = (d4[1][t] / (1.0f + expf(-d4[1][t]))) * d4[3][t];
                }
            }
        } else {
            for (int r = r0; r < r_end; ++r) {
                if (r + 2 < r_end) {
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + (size_t)(r + 2) * gu_row_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + up_off + (size_t)(r + 2) * gu_row_bytes), _MM_HINT_T0);
                }
                float gv[16], uv[16];
                cpu_dot_q4k_2rows_fast(
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + (size_t)r * gu_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + up_off + (size_t)r * gu_row_bytes),
                    xqs, xds, xss, M, 8, gv, uv);
                for (int t = 0; t < M; ++t) {
                    dst_gu[t][r] = (gv[t] / (1.0f + expf(-gv[t]))) * uv[t];
                }
            }
        }
    }

    // Wave 105: Canonical Down-projection range helper (shared by mode==0 and mode==1; 4-row MT in {1,2} + 2-row fallback)
    inline void run_dn_range(
        const ColdExpGroup& grp,
        const int8_t* const* iqs, const float* const* ids, const float* const* iss,
        int r0, int r_end
    ) const {
        const int M = grp.count;
        if (M == 1) {
            const int pi = grp.jobs[0].packed_idx;
            const float w = grp.jobs[0].weight;
            float* dst_base = h_cold_packed + (size_t)pi * 2048;
            for (int r = r0; r < r_end; r += 4) {
                if (r + 4 < r_end) {
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + dn_off + (size_t)(r + 4) * dn_row_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + dn_off + (size_t)(r + 6) * dn_row_bytes), _MM_HINT_T0);
                }
                float d4[4][1];
                cpu_dot_q4k_4rows_fixed<1>(
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 0) * dn_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 1) * dn_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 2) * dn_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 3) * dn_row_bytes),
                    iqs, ids, iss, 2, d4);
                dst_base[r + 0] = d4[0][0] * w; dst_base[r + 1] = d4[1][0] * w;
                dst_base[r + 2] = d4[2][0] * w; dst_base[r + 3] = d4[3][0] * w;
            }
        } else if (M == 2) {
            const int pi0 = grp.jobs[0].packed_idx, pi1 = grp.jobs[1].packed_idx;
            const float w0 = grp.jobs[0].weight, w1 = grp.jobs[1].weight;
            float* dst0 = h_cold_packed + (size_t)pi0 * 2048;
            float* dst1 = h_cold_packed + (size_t)pi1 * 2048;
            for (int r = r0; r < r_end; r += 4) {
                if (r + 4 < r_end) {
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + dn_off + (size_t)(r + 4) * dn_row_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + dn_off + (size_t)(r + 6) * dn_row_bytes), _MM_HINT_T0);
                }
                float d4[4][2];
                cpu_dot_q4k_4rows_fixed<2>(
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 0) * dn_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 1) * dn_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 2) * dn_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 3) * dn_row_bytes),
                    iqs, ids, iss, 2, d4);
                dst0[r + 0] = d4[0][0] * w0; dst0[r + 1] = d4[1][0] * w0;
                dst0[r + 2] = d4[2][0] * w0; dst0[r + 3] = d4[3][0] * w0;
                dst1[r + 0] = d4[0][1] * w1; dst1[r + 1] = d4[1][1] * w1;
                dst1[r + 2] = d4[2][1] * w1; dst1[r + 3] = d4[3][1] * w1;
            }
        } else {
            for (int r = r0; r < r_end; r += 2) {
                if (r + 4 < r_end) {
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + dn_off + (size_t)(r + 4) * dn_row_bytes), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char*>(grp.host_base + dn_off + (size_t)(r + 5) * dn_row_bytes), _MM_HINT_T0);
                }
                float d0[16], d1[16];
                cpu_dot_q4k_2rows_fast(
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 0) * dn_row_bytes),
                    reinterpret_cast<const CpuBlockQ4K*>(grp.host_base + dn_off + (size_t)(r + 1) * dn_row_bytes),
                    iqs, ids, iss, M, 2, d0, d1);
                for (int t = 0; t < M; ++t) {
                    int pi = grp.jobs[t].packed_idx;
                    float w = grp.jobs[t].weight;
                    float* dst = h_cold_packed + (size_t)pi * 2048 + r;
                    dst[0] = d0[t] * w; dst[1] = d1[t] * w;
                }
            }
        }
    }

    void run_worker(int tid) {
        (void)tid;
        if (mode == 0) {
            alignas(64) float local_gu[16][512];
            alignas(64) int8_t local_iqs[16][512];
            alignas(64) float local_id[16][16];
            alignas(64) float local_is[16][16];
            while (true) {
                int g = next_item.fetch_add(1, std::memory_order_relaxed);
                if (g >= n_groups) break;
                const auto& grp = groups[g];
                const int M = grp.count;
                const int8_t* xqs[16];
                const float*  xds[16];
                const float*  xss[16];
                for (int t = 0; t < M; ++t) {
                    int tk = grp.jobs[t].tok;
                    xqs[t] = x_qs[tk]; xds[t] = x_d[tk]; xss[t] = x_s[tk];
                }
                run_gu_range(grp, xqs, xds, xss, 0, 512, local_gu);
                const int8_t* iqs[16];
                const float*  ids[16];
                const float*  iss[16];
                for (int t = 0; t < M; ++t) {
                    quantize_f32_512_to_q8(local_gu[t], local_iqs[t], local_id[t], local_is[t]);
                    iqs[t] = local_iqs[t]; ids[t] = local_id[t]; iss[t] = local_is[t];
                }
                run_dn_range(grp, iqs, ids, iss, 0, 2048);
            }
        } else if (mode == 3) {
            while (true) {
                int it = next_item.fetch_add(1, std::memory_order_relaxed);
                if (it >= n_custom_items) break;
                custom_fn(it, custom_ctx);
            }
        } else {
            const int total_gu_tiles = n_groups * 16;
            while (true) {
                int tile = next_item.fetch_add(1, std::memory_order_relaxed);
                if (tile >= total_gu_tiles) break;
                int g = tile >> 4;
                int r0 = (tile & 15) << 5;
                const auto& grp = groups[g];
                const int M = grp.count;
                const int8_t* xqs[16];
                const float*  xds[16];
                const float*  xss[16];
                for (int t = 0; t < M; ++t) {
                    int tk = grp.jobs[t].tok;
                    xqs[t] = x_qs[tk]; xds[t] = x_d[tk]; xss[t] = x_s[tk];
                }
                run_gu_range(grp, xqs, xds, xss, r0, r0 + 32, gu_act[g]);
                if (gu_rem[g].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    for (int t = 0; t < M; ++t) {
                        quantize_f32_512_to_q8(gu_act[g][t], inter_qs[g][t], inter_d[g][t], inter_s[g][t]);
                    }
                    int slot = dn_ready_idx.fetch_add(1, std::memory_order_relaxed);
                    dn_ready_groups[slot].store(g, std::memory_order_release);
                }
            }
            const int total_dn_tiles = n_groups * 16;
            while (true) {
                int tile = next_item2.fetch_add(1, std::memory_order_relaxed);
                if (tile >= total_dn_tiles) break;
                const int slot = tile >> 4;
                int g;
                while ((g = dn_ready_groups[slot].load(std::memory_order_acquire)) < 0) {
                    _mm_pause();
                }
                int r0 = (tile & 15) << 7;
                const auto& grp = groups[g];
                const int M = grp.count;
                const int8_t* iqs[16];
                const float*  ids[16];
                const float*  iss[16];
                for (int t = 0; t < M; ++t) {
                    iqs[t] = inter_qs[g][t]; ids[t] = inter_d[g][t]; iss[t] = inter_s[g][t];
                }
                run_dn_range(grp, iqs, ids, iss, r0, r0 + 128);
            }
        }
    }

    void dispatch(int m) {
        mode = m;
        next_item.store(0, std::memory_order_relaxed);
        done_cnt.store(0, std::memory_order_relaxed);
        job_gen.fetch_add(1, std::memory_order_release);
        run_worker(0);
        const int target = n_threads - 1;
        while (done_cnt.load(std::memory_order_acquire) < target) {
            _mm_pause();
        }
    }
};

static inline ColdMoeWorkerPool& get_cold_pool() {
    static ColdMoeWorkerPool pool;
    return pool;
}

static inline void cpu_eval_cold_q4k_layer(
    ColdExpGroup* groups, int n_groups,
    const CpuBlockQ8_1* h_x_q8, int B, // [B, 64]
    size_t gu_row_bytes, size_t up_off,
    size_t dn_row_bytes, size_t dn_off,
    float* h_cold_packed, // [n_cold, 2048]
    int n_threads = 12,
    const bw_contract::ColdSchedulePolicy& sched_policy = bw_contract::ColdSchedulePolicy{}
) {
    if (n_groups <= 0) return;
    auto& pool = get_cold_pool();
    pool.init(n_threads);

    // Wave 109: LPT ordering (heaviest M experts first) for heterogeneous 8P+4E load balance (bit-identical output)
    sched_policy.order_groups(groups, n_groups);

    // Pre-unpack input Q8_1 once per layer
    for (int t = 0; t < B; ++t) {
        for (int b = 0; b < 64; ++b) {
            const auto& blk = h_x_q8[t * 64 + b];
            pool.x_d[t][b] = cpu_fp16_to_f32(blk.d);
            pool.x_s[t][b] = cpu_fp16_to_f32(blk.s);
            memcpy(pool.x_qs[t] + b * 32, blk.qs, 32);
        }
    }

    pool.groups = groups;
    pool.n_groups = n_groups;
    pool.gu_row_bytes = gu_row_bytes;
    pool.up_off = up_off;
    pool.dn_row_bytes = dn_row_bytes;
    pool.dn_off = dn_off;
    pool.h_cold_packed = h_cold_packed;

    if (!sched_policy.use_pipelined_tiles(n_groups, pool.n_threads)) {
        // Legacy per-group path (1 thread or BW_COLD_SCHED_LPT=0 with n_groups >= n_threads)
        pool.dispatch(0);
    } else {
        // Wave 104/109: Zero-barrier pipelined dynamic tile work-stealing + parallel last-tile quantize!
        for (int g = 0; g < n_groups; ++g) {
            pool.gu_rem[g].store(16, std::memory_order_relaxed);
            pool.dn_ready_groups[g].store(-1, std::memory_order_relaxed);
        }
        pool.next_item2.store(0, std::memory_order_relaxed);
        pool.dn_ready_idx.store(0, std::memory_order_relaxed);
        pool.dispatch(1);
    }
}

// Wave 98: AVX2 per-token deterministic ascending-slot cold sum (eliminates k_scatter_cold_part8 + 4.4x less PCIe!)
static inline void cpu_reduce_cold_per_tok(
    const float* __restrict__ h_cold_part8,
    float* __restrict__ h_cold_tok_sum,
    const int tok_cold_pi[16][8],
    const int tok_cold_cnt[16],
    int B
) {
    for (int t = 0; t < B; ++t) {
        int cnt = tok_cold_cnt[t];
        if (cnt <= 0) continue;
        float* dst = h_cold_tok_sum + (size_t)t * 2048;
        const float* p0 = h_cold_part8 + (size_t)tok_cold_pi[t][0] * 2048;
        if (cnt == 1) {
            memcpy(dst, p0, 2048 * sizeof(float));
        } else {
            const float* ptrs[8];
            for (int c = 1; c < cnt; ++c) ptrs[c] = h_cold_part8 + (size_t)tok_cold_pi[t][c] * 2048;
            for (int j = 0; j < 2048; j += 8) {
                __m256 acc = _mm256_loadu_ps(p0 + j);
                for (int c = 1; c < cnt; ++c) {
                    acc = _mm256_add_ps(acc, _mm256_loadu_ps(ptrs[c] + j));
                }
                _mm256_storeu_ps(dst + j, acc);
            }
        }
    }
}

static inline void cpu_parallel_for(int n_items, int n_threads, void (*fn)(int, void*), void* ctx) {
    if (n_items <= 0) return;
    if (n_items == 1 || n_threads <= 1) {
        for (int i = 0; i < n_items; ++i) fn(i, ctx);
        return;
    }
    auto& pool = get_cold_pool();
    pool.init(n_threads);
    pool.custom_fn = fn;
    pool.custom_ctx = ctx;
    pool.n_custom_items = n_items;
    pool.dispatch(3);
}

} // namespace q4iq
