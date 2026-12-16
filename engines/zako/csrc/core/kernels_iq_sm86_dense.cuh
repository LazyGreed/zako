#pragma once
// High-throughput Ampere (sm_86 RTX 3090) + Ada (sm_89 RTX 4070/4090) + Blackwell (sm_120)
// CUDA kernels for Qwen4-35B-A3B GSQ-RCO / GGUF inference.
//
// Features:
//  - Multi-token (B_TOK = 1, 8) __dp4a() MMVQ across all 13 GGML quant formats (STACK: 0)
//  - Prefill (T >= 16) dequant-to-FP16 + native mma.sync.aligned.m16n8k16 FP16 Tensor Core GEMM
//  - Unified hot/cold UVA pointer-array MoE (100% VRAM on 24GB 3090 / 16GB; auto hot-VRAM + UVA RAM on 12GB 4070)
//  - Native sm_86/sm_89 INT8 Tensor Core (mma.sync.aligned.m16n8k32.s8) QSA Top-2048 Sparse Attention
//  - Lossless BF16 KV (<=64K), 8-bit INT8 KV (up to 512K on 3090 / 128K on 4070), Block-32 INT4 KV (up to 1M on 3090 / 256K on 4070)
//  - Zero-copy UVA IQ4_NL PLE n-gram lookup (11.52 GB host RAM)
//  - Fused zero-overhead --cvec refusal control vector projection

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include "model_format_iq.hpp"
#include "ggml_iq_common.cuh"

namespace q4iq {

__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// 1b. NATIVE sm_86/sm_89 INT8 TENSOR CORE MMQ FOR B = 2..8 (142 TOPS on 3090!)
//     Exact integer s8*s8 -> s32 dot product matching __dp4a() bit-for-bit!
//     Supports all 6 dense/DFlash2 formats: Q8_0, Q4_0, IQ4_XS, Q4_K, Q5_K, Q6_K.
// ============================================================================
template<int GTYPE>
__device__ __forceinline__ void load_row_s8tc_32(
    const uint8_t* __restrict__ rp, int blk, int gth,
    uint32_t& a_lo, uint32_t& a_hi, float& dw, float& dm
) {
    int kbx = blk >> 3;
    int sub8 = blk & 7;
    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        const block_q8_0* b = reinterpret_cast<const block_q8_0*>(rp) + blk;
        dw = __half2float(b->d); dm = 0.0f;
        a_lo = (uint32_t)get_int_b2(b->qs, gth);
        a_hi = (uint32_t)get_int_b2(b->qs, gth + 4);
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        const block_q4_0* b = reinterpret_cast<const block_q4_0*>(rp) + blk;
        dw = __half2float(b->d); dm = 8.0f * dw;
        uint32_t q = (uint32_t)get_int_b2(b->qs, gth);
        a_lo = (q >> 0) & 0x0F0F0F0Fu;
        a_hi = (q >> 4) & 0x0F0F0F0Fu;
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const block_iq4_xs* b = reinterpret_cast<const block_iq4_xs*>(rp) + kbx;
        int ls = ((b->scales_l[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F)
               | (((b->scales_h >> (2 * sub8)) & 0x03) << 4);
        dw = __half2float(b->d) * (float)(ls - 32); dm = 0.0f;
        int2 v = get_int_from_table_16(get_int_b4(b->qs, sub8 * 4 + gth));
        a_lo = (uint32_t)v.x;
        a_hi = (uint32_t)v.y;
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const block_q4_K* b = reinterpret_cast<const block_q4_K*>(rp) + kbx;
        int chunk = sub8 >> 1, shift = (sub8 & 1) * 4;
        uint8_t sc, m; get_scale_min_k4(sub8, b->scales, sc, m);
        float2 dm2 = __half22float2(b->dm);
        dw = dm2.x * (float)sc; dm = dm2.y * (float)m;
        const int* q4 = reinterpret_cast<const int*>(b->qs + chunk * 32);
        a_lo = ((uint32_t)q4[gth]     >> shift) & 0x0F0F0F0Fu;
        a_hi = ((uint32_t)q4[gth + 4] >> shift) & 0x0F0F0F0Fu;
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        const block_q5_K* b = reinterpret_cast<const block_q5_K*>(rp) + kbx;
        int chunk = sub8 >> 1, shift = (sub8 & 1) * 4;
        uint8_t sc, m; get_scale_min_k4(sub8, b->scales, sc, m);
        float2 dm2 = __half22float2(b->dm);
        dw = dm2.x * (float)sc; dm = dm2.y * (float)m;
        const uint32_t* ql = reinterpret_cast<const uint32_t*>(b->qs + chunk * 32);
        const uint32_t* qh = reinterpret_cast<const uint32_t*>(b->qh);
        a_lo = ((ql[gth]     >> shift) & 0x0F0F0F0Fu) | (((qh[gth]     >> sub8) << 4) & 0x10101010u);
        a_hi = ((ql[gth + 4] >> shift) & 0x0F0F0F0Fu) | (((qh[gth + 4] >> sub8) << 4) & 0x10101010u);
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        const block_q6_K* b = reinterpret_cast<const block_q6_K*>(rp) + kbx;
        int ip = sub8 >> 2, qg = sub8 & 3;
        int ql_off = 64 * ip + 32 * (qg & 1);
        int ql_sh  = (qg >= 2) ? 4 : 0;
        int qh_off = 32 * ip, qh_sh = 2 * qg;
        float d6 = __half2float(b->d);
        dw = d6 * (float)b->scales[2 * sub8 + 0];
        dm = d6 * (float)b->scales[2 * sub8 + 1];
        int ql0 = get_int_b2(b->ql + ql_off, gth),     qh0 = get_int_b2(b->qh + qh_off, gth);
        int ql1 = get_int_b2(b->ql + ql_off, gth + 4), qh1 = get_int_b2(b->qh + qh_off, gth + 4);
        a_lo = (uint32_t)__vsub4(((ql0 >> ql_sh) & 0x0F0F0F0F) | (((qh0 >> qh_sh) << 4) & 0x30303030), 0x20202020);
        a_hi = (uint32_t)__vsub4(((ql1 >> ql_sh) & 0x0F0F0F0F) | (((qh1 >> qh_sh) << 4) & 0x30303030), 0x20202020);
    }
}

template<int GTYPE>
__device__ __forceinline__ void mma_step_s8tc_32(
    const uint8_t* __restrict__ rp0, bool v0,
    const uint8_t* __restrict__ rp1, bool v1,
    const block_q8_1* __restrict__ X_q8, int x_stride, int active_B, int blk, int gid, int gth,
    float& acc0, float& acc1, float& acc2, float& acc3
) {
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if (v0) load_row_s8tc_32<GTYPE>(rp0, blk, gth, a0, a2, dw0, dm0);
    if (v1) load_row_s8tc_32<GTYPE>(rp1, blk, gth, a1, a3, dw1, dm1);

    uint32_t b0 = 0, b1 = 0;
    if (gid < active_B) {
        const block_q8_1* bx = X_q8 + (size_t)gid * x_stride + blk;
        b0 = (uint32_t)get_int_b4(bx->qs, gth);
        b1 = (uint32_t)get_int_b4(bx->qs, gth + 4);
    }
    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
    float2 ds0 = (t0 < active_B) ? __half22float2(X_q8[(size_t)t0 * x_stride + blk].ds) : make_float2(0.0f, 0.0f);
    float2 ds1 = (t1 < active_B) ? __half22float2(X_q8[(size_t)t1 * x_stride + blk].ds) : make_float2(0.0f, 0.0f);

    if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, 0u, 0u, b0, 0u);
        int h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        mma_m16n8k32_s8(h0, h1, h2, h3, 0u, 0u, a2, a3, 0u, b1);
        acc0 += ds0.x * (dw0 * (float)s0 + dm0 * (float)h0);
        acc1 += ds1.x * (dw0 * (float)s1 + dm0 * (float)h1);
        acc2 += ds0.x * (dw1 * (float)s2 + dm1 * (float)h2);
        acc3 += ds1.x * (dw1 * (float)s3 + dm1 * (float)h3);
    } else {
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
            acc0 += dw0 * ds0.x * (float)s0 - dm0 * ds0.y;
            acc1 += dw0 * ds1.x * (float)s1 - dm0 * ds1.y;
            acc2 += dw1 * ds0.x * (float)s2 - dm1 * ds0.y;
            acc3 += dw1 * ds1.x * (float)s3 - dm1 * ds1.y;
        } else {
            acc0 += dw0 * ds0.x * (float)s0;
            acc1 += dw0 * ds1.x * (float)s1;
            acc2 += dw1 * ds0.x * (float)s2;
            acc3 += dw1 * ds1.x * (float)s3;
        }
    }
}

template<int GTYPE, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmq_s8tc_b8_64r(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, size_t row_bytes, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int row0 = (blockIdx.x * 4 + wid) * 16;
    if (row0 >= N) return;

    int r0 = row0 + gid, r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    const uint8_t* rp0 = v0 ? (W + (size_t)r0 * row_bytes) : nullptr;
    const uint8_t* rp1 = v1 ? (W + (size_t)r1 * row_bytes) : nullptr;

    int n_blks = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = 0; blk < n_blks; ++blk) {
        mma_step_s8tc_32<GTYPE>(rp0, v0, rp1, v1, X_q8, n_blks, active_B, blk, gid, gth, acc0, acc1, acc2, acc3);
    }

    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
    if constexpr (OUT_F32) {
        float* yf = reinterpret_cast<float*>(Y);
        if (v0 && t0 < active_B) yf[(size_t)t0 * N + r0] = acc0;
        if (v0 && t1 < active_B) yf[(size_t)t1 * N + r0] = acc1;
        if (v1 && t0 < active_B) yf[(size_t)t0 * N + r1] = acc2;
        if (v1 && t1 < active_B) yf[(size_t)t1 * N + r1] = acc3;
    } else {
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(Y);
        if (v0 && t0 < active_B) yb[(size_t)t0 * N + r0] = __float2bfloat16(acc0);
        if (v0 && t1 < active_B) yb[(size_t)t1 * N + r0] = __float2bfloat16(acc1);
        if (v1 && t0 < active_B) yb[(size_t)t0 * N + r1] = __float2bfloat16(acc2);
        if (v1 && t1 < active_B) yb[(size_t)t1 * N + r1] = __float2bfloat16(acc3);
    }
}

template<int GTYPE, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmq_s8tc_b8_16r_sk4(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, size_t row_bytes, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int row0 = blockIdx.x * 16;
    if (row0 >= N) return;

    int r0 = row0 + gid, r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    const uint8_t* rp0 = v0 ? (W + (size_t)r0 * row_bytes) : nullptr;
    const uint8_t* rp1 = v1 ? (W + (size_t)r1 * row_bytes) : nullptr;

    int n_blks = K >> 5;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_step_s8tc_32<GTYPE>(rp0, v0, rp1, v1, X_q8, n_blks, active_B, blk, gid, gth, acc0, acc1, acc2, acc3);
    }

    __shared__ float sm[4][16][8];
    int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
    sm[wid][gid    ][t0] = acc0;
    sm[wid][gid    ][t1] = acc1;
    sm[wid][gid + 8][t0] = acc2;
    sm[wid][gid + 8][t1] = acc3;
    __syncthreads();

    int idx = threadIdx.x;
    int lr = idx >> 3;
    int t  = idx & 7;
    int gr = row0 + lr;
    if (gr < N && t < active_B) {
        float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)t * N + gr] = s;
        else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + gr] = __float2bfloat16(s);
    }
}

__global__ void __launch_bounds__(256) k_shared_gu_silu_q8_t1(
    const uint8_t* __restrict__ W_g,
    const uint8_t* __restrict__ W_u,
    const block_q8_1* __restrict__ X_q8,
    block_q8_1* __restrict__ out_q8,
    size_t row_bytes
) {
    int blk  = blockIdx.x;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;

    __shared__ block_q8_1 s_x[64];
    __shared__ float s_act[32];
    if (threadIdx.x < 64) s_x[threadIdx.x] = X_q8[threadIdx.x];
    __syncthreads();

    #pragma unroll
    for (int r = wid; r < 32; r += 8) {
        int row = blk * 32 + r;
        const uint8_t* gp = W_g + (size_t)row * row_bytes;
        const uint8_t* up = W_u + (size_t)row * row_bytes;
        float ag[1] = {0.0f}, au[1] = {0.0f};
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_q8_0<1>(gp, kbx, sub8, s_x, 64, ag);
            dot256_sub8_q8_0<1>(up, kbx, sub8, s_x, 64, au);
        }
        float g = warp_reduce_sum(ag[0]);
        float u = warp_reduce_sum(au[0]);
        if (lane == 0) s_act[r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
    }
    __syncthreads();

    if (wid == 0) {
        float v = s_act[lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

__global__ void __launch_bounds__(256) k_sh_gate_dot_f32(
    const float* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out
) {
    int b = blockIdx.x, tid = threadIdx.x;
    uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float4 w0 = reinterpret_cast<const float4*>(w)[tid * 2 + 0];
    float4 w1 = reinterpret_cast<const float4*>(w)[tid * 2 + 1];
    float2 f0 = __bfloat1622float2(x2[0]), f1 = __bfloat1622float2(x2[1]);
    float2 f2 = __bfloat1622float2(x2[2]), f3 = __bfloat1622float2(x2[3]);
    float dp = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y, fmaf(w0.z, f1.x, fmaf(w0.w, f1.y,
               fmaf(w1.x, f2.x, fmaf(w1.y, f2.y, fmaf(w1.z, f3.x, w1.w * f3.y)))))));
    dp = warp_reduce_sum(dp);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = dp;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) out[b] = v;
    }
}

// Wave 2b: Multi-Row SMEM-Cached X_q8 MMVQ for K == 2048 (B_TOK = 8)
// 100% BIT-EXACT identical to k_ggml_mmvq_32<GT, 1> (guaranteed 0-diff parity!)
template<int GTYPE, int B_TOK, int ROWS_PER_WARP, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmvq_32_k2048_sx(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, size_t row_bytes, int active_B
) {
    __shared__ block_q8_1 sX[B_TOK][64];
    for (int i = threadIdx.x; i < B_TOK * 64; i += 128) {
        int t = i >> 6;
        int b = i & 63;
        if (t < active_B) sX[t][b] = X_q8[(size_t)t * 64 + b];
    }
    __syncthreads();

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    int base_row = blockIdx.x * (4 * ROWS_PER_WARP) + wid;

    #pragma unroll
    for (int rr = 0; rr < ROWS_PER_WARP; ++rr) {
        int row = base_row + rr * 4;
        if (row >= N) return;
        const uint8_t* rp = W + (size_t)row * row_bytes;
        float acc[B_TOK];
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, &sX[0][0], 64, acc);
        }
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < B_TOK; ++t) {
                if (t < active_B) {
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                    else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

// ============================================================================
// 1. Multi-Token GGML MMVQ: Y[B_TOK, N] = W_ggml[N, K] @ X_q8[B_TOK, K/32]
//    Each warp (32 lanes) computes 1 output row across K (4 super-blocks/iter).
//    Block: 128 threads (4 warps = 4 output rows).
//    For K == 256 (1 sb) -> 8 lanes/row (16 rows/block).
//    For K == 512 (2 sb) -> 16 lanes/row (8 rows/block).
// ============================================================================
template<int GTYPE, int B_TOK, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmvq_32(
    const uint8_t* __restrict__ W,        // [N, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [B_TOK, K/32]
    void* __restrict__ Y,                 // [B_TOK, N] (BF16 or F32)
    int N, int K, size_t row_bytes, int active_B
) {
    int warp_id = threadIdx.x >> 5;
    int lane    = threadIdx.x & 31;
    int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const uint8_t* rp = W + (size_t)row * row_bytes;
    int n_sb = K >> 8;        // K / 256
    int x_stride_blk = K >> 5;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;     // 0..3

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;

    for (int kbx = sb0; kbx < n_sb; kbx += 4) {
        dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, X_q8, x_stride_blk, acc);
    }

    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

// Half-warp / quarter-warp variant for K == 256 (LANES_PER_ROW=8) or K == 512 (LANES_PER_ROW=16)
template<int GTYPE, int B_TOK, int LANES_PER_ROW, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_ggml_mmvq_subwarp(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, size_t row_bytes, int active_B
) {
    constexpr int ROWS_PER_BLK = 128 / LANES_PER_ROW;
    int local_row = threadIdx.x / LANES_PER_ROW;
    int lane      = threadIdx.x & (LANES_PER_ROW - 1);
    int row       = blockIdx.x * ROWS_PER_BLK + local_row;
    if (row >= N) return;

    const uint8_t* rp = W + (size_t)row * row_bytes;
    int x_stride_blk = K >> 5;
    int sub8 = lane & 7;
    int kbx  = lane >> 3; // 0 for K=256; 0..1 for K=512

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;
    dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, X_q8, x_stride_blk, acc);

    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        #pragma unroll
        for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
            acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], off);
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

// High-occupancy split-K variant for small N (e.g., hc_down_inj [260, 8192] on 82 SMs!)
// Grid: (N, 4), Block: (128 -> 4 warps = 1 warp handles K/16 super-blocks, reduced in SMEM)
// Actually simpler: Grid: (N), Block: (256 -> 8 warps = 32 super-blocks = K=8192 in 1 pass, 260 blocks = 3.2 waves on 3090!)
template<int GTYPE, int B_TOK, bool OUT_F32 = false>
__global__ void __launch_bounds__(256) k_ggml_mmvq_1row_256(
    const uint8_t* __restrict__ W,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, size_t row_bytes, int active_B
) {
    int row = blockIdx.x;
    if (row >= N) return;

    const uint8_t* rp = W + (size_t)row * row_bytes;
    int n_sb = K >> 8;
    int x_stride_blk = K >> 5;
    int sub8 = threadIdx.x & 7;
    int sb0  = threadIdx.x >> 3; // 0..31

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;

    for (int kbx = sb0; kbx < n_sb; kbx += 32) {
        dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, X_q8, x_stride_blk, acc);
    }

    __shared__ float smem[8][B_TOK];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0) smem[wid][t] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            float v = smem[lane][t];
            v += __shfl_xor_sync(0xFFu, v, 4);
            v += __shfl_xor_sync(0xFFu, v, 2);
            v += __shfl_xor_sync(0xFFu, v, 1);
            if (lane == 0 && t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = v;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// ============================================================================
// 2. BF16 & F32 Multi-Token MMV (for attn_k, attn_v, idx_qk, ssm_ba, router, ple)
//    Grid: (ceil(N/4)), Block: (128) -> 4 warps = 4 rows; vectorized uint4 loads!
// ============================================================================
template<int B_TOK, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_bf16_mmv(
    const __nv_bfloat16* __restrict__ W, // [N, K]
    const __nv_bfloat16* __restrict__ X, // [B_TOK, K]
    void* __restrict__ Y,                // [B_TOK, N]
    int N, int K, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    int k_vec = K >> 3; // K / 8 BF16s per uint4

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
        uint4 wv = wp[kv];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);

        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)t * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[t] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[t]));
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

template<int B_TOK, bool OUT_F32 = true>
__global__ void __launch_bounds__(128) k_f32_mmv(
    const float* __restrict__ W,         // [N, K]
    const __nv_bfloat16* __restrict__ X, // [B_TOK, K]
    void* __restrict__ Y,                // [B_TOK, N]
    int N, int K, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const float4* wp = reinterpret_cast<const float4*>(W + (size_t)row * K);
    int k_vec = K >> 2; // 4 floats per float4

    float acc[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
        float4 wv = wp[kv];
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                uint2 xv = reinterpret_cast<const uint2*>(X + (size_t)t * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(x2[0]);
                float2 x1 = __bfloat1622float2(x2[1]);
                acc[t] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[t]))));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            if (t < active_B) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(size_t)t * N + row] = acc[t];
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)t * N + row] = __float2bfloat16(acc[t]);
                }
            }
        }
    }
}

// ============================================================================
// 3. Prefill (T >= 16) Dequant-to-FP16 + Native Ampere/Ada FP16-TC GEMM
//    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// ============================================================================
template<int GTYPE>
__global__ void __launch_bounds__(128) k_dequant_mat_to_half(
    const uint8_t* __restrict__ W, // [N, row_bytes]
    half* __restrict__ out_f16,    // [N, K]
    int N, int K, size_t row_bytes
) {
    int n_sb = K >> 8;
    int total_sb = N * n_sb;
    int wid = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= total_sb) return;
    int row = wid / n_sb;
    int kbx = wid % n_sb;
    int lane = threadIdx.x & 31;
    dequant256_warp32_to_half<GTYPE>(W + (size_t)row * row_bytes, kbx, out_f16 + (size_t)row * K + kbx * 256, lane);
}

__global__ void __launch_bounds__(256) k_bf16_to_half(
    const __nv_bfloat16* __restrict__ src,
    half* __restrict__ dst,
    size_t n_elems
) {
    size_t i = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n_elems) {
        uint2 v = *reinterpret_cast<const uint2*>(src + i);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        half2 h0 = __floats2half2_rn(f0.x, f0.y);
        half2 h1 = __floats2half2_rn(f1.x, f1.y);
        uint2 o;
        reinterpret_cast<half2*>(&o)[0] = h0;
        reinterpret_cast<half2*>(&o)[1] = h1;
        *reinterpret_cast<uint2*>(dst + i) = o;
    } else {
        for (size_t j = i; j < n_elems && j < i + 4; ++j) {
            dst[j] = __float2half(__bfloat162float(src[j]));
        }
    }
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// High-throughput FP16-TC GEMM: C[M, N] = A_f16[M, K] @ B_f16[N, K]^T
// Tile: BM=64, BN=64, BK=32 | 4 warps (2x2 warp grid, each warp computes 32x32 via 2x4 m16n8k16)
template<bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_gemm_f16tc_nt(
    const half* __restrict__ A, // [M, K]
    const half* __restrict__ B, // [N, K]
    void* __restrict__ C,       // [M, N] (BF16 or F32)
    int M, int N, int K
) {
    constexpr int BM = 64, BN = 64, BK = 32;
    constexpr int SA_STRIDE = 40; // +8 half padding eliminates SMEM bank conflicts
    constexpr int SB_STRIDE = 40;

    __shared__ half sA[BM][SA_STRIDE];
    __shared__ half sB[BN][SB_STRIDE];

    int bm = blockIdx.y * BM;
    int bn = blockIdx.x * BN;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (wid >> 1) * 32; // 0 or 32
    int wn = (wid &  1) * 32; // 0 or 32
    int gid = lane >> 2;      // 0..7
    int gth = lane &  3;      // 0..3

    float acc[2][4][4]; // [2 M-tiles][4 N-tiles][4 mma elems]
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        #pragma unroll
        for (int in = 0; in < 4; ++in)
            acc[im][in][0] = acc[im][in][1] = acc[im][in][2] = acc[im][in][3] = 0.0f;

    for (int bk = 0; bk < K; bk += BK) {
        // Load sA[64][32] and sB[64][32]: 128 threads * 16 halfs (2x uint4) each = 2048 halfs!
        #pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int row = (tid >> 2) + rep * 32;
            int col = (tid & 3) * 8;
            int grA = bm + row;
            if (grA < M && bk + col < K) {
                *reinterpret_cast<uint4*>(&sA[row][col]) = *reinterpret_cast<const uint4*>(A + (size_t)grA * K + bk + col);
            } else {
                *reinterpret_cast<uint4*>(&sA[row][col]) = make_uint4(0, 0, 0, 0);
            }
            int grB = bn + row;
            if (grB < N && bk + col < K) {
                *reinterpret_cast<uint4*>(&sB[row][col]) = *reinterpret_cast<const uint4*>(B + (size_t)grB * K + bk + col);
            } else {
                *reinterpret_cast<uint4*>(&sB[row][col]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a_reg[2][4];
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                int r0 = wm + im * 16 + gid;
                int r1 = r0 + 8;
                int c0 = kk + gth * 2;
                int c1 = c0 + 8;
                a_reg[im][0] = *reinterpret_cast<const uint32_t*>(&sA[r0][c0]);
                a_reg[im][1] = *reinterpret_cast<const uint32_t*>(&sA[r1][c0]);
                a_reg[im][2] = *reinterpret_cast<const uint32_t*>(&sA[r0][c1]);
                a_reg[im][3] = *reinterpret_cast<const uint32_t*>(&sA[r1][c1]);
            }
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                int rn = wn + in * 8 + gid;
                int c0 = kk + gth * 2;
                int c1 = c0 + 8;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sB[rn][c0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sB[rn][c1]);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k16_f16(
                        acc[im][in][0], acc[im][in][1], acc[im][in][2], acc[im][in][3],
                        a_reg[im][0], a_reg[im][1], a_reg[im][2], a_reg[im][3], b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

    // Store C[M, N]
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        int r0 = bm + wm + im * 16 + gid;
        int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            int c0 = bn + wn + in * 8 + gth * 2;
            if (r0 < M && c0 + 1 < N) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(C)[(size_t)r0 * N + c0 + 0] = acc[im][in][0];
                    reinterpret_cast<float*>(C)[(size_t)r0 * N + c0 + 1] = acc[im][in][1];
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C) + (size_t)r0 * N + c0)
                        = __floats2bfloat162_rn(acc[im][in][0], acc[im][in][1]);
                }
            } else if (r0 < M && c0 < N) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(C)[(size_t)r0 * N + c0] = acc[im][in][0];
                else reinterpret_cast<__nv_bfloat16*>(C)[(size_t)r0 * N + c0] = __float2bfloat16(acc[im][in][0]);
            }
            if (r1 < M && c0 + 1 < N) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(C)[(size_t)r1 * N + c0 + 0] = acc[im][in][2];
                    reinterpret_cast<float*>(C)[(size_t)r1 * N + c0 + 1] = acc[im][in][3];
                } else {
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(C) + (size_t)r1 * N + c0)
                        = __floats2bfloat162_rn(acc[im][in][2], acc[im][in][3]);
                }
            } else if (r1 < M && c0 < N) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(C)[(size_t)r1 * N + c0] = acc[im][in][2];
                else reinterpret_cast<__nv_bfloat16*>(C)[(size_t)r1 * N + c0] = __float2bfloat16(acc[im][in][2]);
            }
        }
    }
}

} // namespace q4iq
