#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include "lamq_kernels_sm120.cuh"

namespace lamq {

#ifndef LAMQ_PACK_BF16X2_DEFINED
#define LAMQ_PACK_BF16X2_DEFINED
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    union { __nv_bfloat162 b2; uint32_t u; } cvt;
    cvt.b2 = __floats2bfloat162_rn(a, b);
    return cvt.u;
}
#endif

// ============================================================================
// E2M1 & E4M3fn exact lookup tables (device inline helpers)
// ============================================================================
__device__ __forceinline__ float decode_e2m1(uint32_t nib) {
    // 0..7: 0, 0.5, 1, 1.5, 2, 3, 4, 6; 8..15: negated
    static constexpr float TBL[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return TBL[nib & 15u];
}

__device__ __forceinline__ float decode_e4m3fn(uint8_t u) {
    uint32_t s = (u >> 7) & 1u;
    uint32_t e = (u >> 3) & 15u;
    uint32_t m = u & 7u;
    float val;
    if (e == 0) {
        val = ldexpf((float)m, -9); // m * 2^-9
    } else if (e == 15 && m == 7) {
        val = 0.0f; // NaN slot unused in valid scales
    } else {
        val = ldexpf(1.0f + (float)m * 0.125f, (int)e - 7);
    }
    return s ? -val : val;
}

// ============================================================================
// 1. Block-16 Hadamard input rotation for nvfp4r:
//    y_blk = (x_blk * s_blk) @ H_16.T  (normalized by 1/4)
//    x: [B, N] (bf16 or fp32), s_blk: [16] int8, y: [B, N] fp32
// ============================================================================
template <typename Tin, typename Tout = float>
__global__ void block16_rht_in_sm120_kernel(
    const Tin* __restrict__ x,
    const int8_t* __restrict__ s_blk, // [16]
    Tout* __restrict__ y,
    int B, int N
) {
    // Wave 2B: 1 thread per block-16 (128-bit vectorized loads/stores + in-register butterfly, zero shuffles)
    __shared__ float s_sign[16];
    if (threadIdx.x < 16) {
        s_sign[threadIdx.x] = static_cast<float>(s_blk[threadIdx.x]);
    }
    __syncthreads();

    int blk_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_blks = B * (N >> 4);
    if (blk_idx >= total_blks) return;

    int64_t base = static_cast<int64_t>(blk_idx) << 4;
    float v[16];
    if constexpr (sizeof(Tin) == 2) {
        const uint4* x4 = reinterpret_cast<const uint4*>(x + base);
        uint4 lo = x4[0];
        uint4 hi = x4[1];
        const __nv_bfloat162* b_lo = reinterpret_cast<const __nv_bfloat162*>(&lo);
        const __nv_bfloat162* b_hi = reinterpret_cast<const __nv_bfloat162*>(&hi);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b_lo[i]);
            float2 f1 = __bfloat1622float2(b_hi[i]);
            v[2 * i]         = f0.x * s_sign[2 * i];
            v[2 * i + 1]     = f0.y * s_sign[2 * i + 1];
            v[8 + 2 * i]     = f1.x * s_sign[8 + 2 * i];
            v[8 + 2 * i + 1] = f1.y * s_sign[8 + 2 * i + 1];
        }
    } else {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 f = x4[i];
            v[4 * i + 0] = f.x * s_sign[4 * i + 0];
            v[4 * i + 1] = f.y * s_sign[4 * i + 1];
            v[4 * i + 2] = f.z * s_sign[4 * i + 2];
            v[4 * i + 3] = f.w * s_sign[4 * i + 3];
        }
    }

    #pragma unroll
    for (int i = 0; i < 16; i += 2) {
        float a = v[i], b = v[i + 1];
        v[i] = a + b; v[i + 1] = a - b;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = v[i],     b0 = v[i + 2]; v[i]     = a0 + b0; v[i + 2] = a0 - b0;
        float a1 = v[i + 1], b1 = v[i + 3]; v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = v[i + j], b = v[i + j + 4];
            v[i + j] = a + b; v[i + j + 4] = a - b;
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = v[j], b = v[j + 8];
        v[j]     = (a + b) * 0.25f;
        v[j + 8] = (a - b) * 0.25f;
    }

    if constexpr (sizeof(Tout) == 2) {
        uint4 lo, hi;
        __nv_bfloat162* b_lo = reinterpret_cast<__nv_bfloat162*>(&lo);
        __nv_bfloat162* b_hi = reinterpret_cast<__nv_bfloat162*>(&hi);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            b_lo[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
            b_hi[i] = __floats2bfloat162_rn(v[8 + 2 * i], v[8 + 2 * i + 1]);
        }
        uint4* y4 = reinterpret_cast<uint4*>(y + base);
        y4[0] = lo;
        y4[1] = hi;
    } else {
        float4* y4 = reinterpret_cast<float4*>(y + base);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            y4[i] = make_float4(v[4 * i + 0], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
        }
    }
}

// ============================================================================
// 2. Dense nvfp4r GEMV (T=1, 4 warps/block, 1 row/warp):
//    codes: uint8[M, N/2] (low nib = even col, high nib = odd col)
//    block_scales: uint8[M, N/16] (e4m3fn)
//    outer: float[1]
// ============================================================================
__global__ void lamq_nvfp4r_gemv_sm120_kernel(
    const float* __restrict__ x_rot,         // [N]
    const uint8_t* __restrict__ codes,       // [M, N/2]
    const uint8_t* __restrict__ bscales,     // [M, N/16]
    const float* __restrict__ outer,         // [1]
    float* __restrict__ y,                   // [M]
    int M, int N
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    const uint8_t* crow = codes + (int64_t)row * (N >> 1);
    const uint8_t* srow = bscales + (int64_t)row * (N >> 4);
    int n_blks = N >> 4;
    float acc = 0.0f;

    // Each lane processes 16-element blocks strided by 32 (or 8 bytes per block)
    for (int blk = lane; blk < n_blks; blk += 32) {
        float sc = decode_e4m3fn(srow[blk]);
        const uint8_t* cb = crow + (blk << 3);
        const float* xb = x_rot + (blk << 4);
        float bacc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t b = cb[j];
            bacc = fmaf(decode_e2m1(b & 15u), xb[2 * j], bacc);
            bacc = fmaf(decode_e2m1(b >> 4),  xb[2 * j + 1], bacc);
        }
        acc = fmaf(bacc, sc, acc);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) y[row] = acc * outer[0];
}

// ============================================================================
// 3. Fast BF16 GEMV for small steering linears (T=1, 4 warps/block)
//    x: [N] (bf16 or fp32), W: [M, N] bf16 -> y: [M] (bf16 or fp32)
// ============================================================================
template <typename Tin, typename Tout>
__global__ void lamq_bf16_gemv_sm120_kernel(
    const Tin* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    Tout* __restrict__ y,
    int M, int N
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    const __nv_bfloat162* wrow2 = reinterpret_cast<const __nv_bfloat162*>(W + (int64_t)row * N);
    int n2 = N >> 1;
    float acc = 0.0f;
    if constexpr (sizeof(Tin) == 2) {
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(x);
        for (int i = lane; i < n2; i += 32) {
            float2 wv = __bfloat1622float2(wrow2[i]);
            float2 xv = __bfloat1622float2(x2[i]);
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
        }
    } else {
        const float2* x2 = reinterpret_cast<const float2*>(x);
        for (int i = lane; i < n2; i += 32) {
            float2 wv = __bfloat1622float2(wrow2[i]);
            float2 xv = x2[i];
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
        }
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) {
        if constexpr (sizeof(Tout) == 2) y[row] = __float2bfloat16(acc);
        else y[row] = acc;
    }
}

// ============================================================================
// 4. Batched Dequant-to-BF16 kernels for T > 1 prefill (feeds cublasGemmEx!)
// ============================================================================
__global__ void dequant_lm8_to_bf16_kernel(
    const uint8_t* __restrict__ codes, const __half* __restrict__ scales,
    const float* __restrict__ lut, __nv_bfloat16* __restrict__ out, int M, int N
) {
    // 8 elements per thread: 1x uint2 load + 1x 16-byte uint4 packed BF16 store
    __shared__ float s_lut[256];
    s_lut[threadIdx.x] = __ldg(&lut[threadIdx.x]);
    __syncthreads();
    int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = N >> 3;
    if (g >= (int64_t)M * n8) return;
    int row = (int)(g / n8);
    float sc = __half2float(__ldg(&scales[row]));
    const uint2 c2 = __ldg(&reinterpret_cast<const uint2*>(codes)[g]);
    uint32_t w0 = c2.x, w1 = c2.y;
    uint4 out4;
    out4.x = pack_bf16x2(s_lut[w0 & 255u] * sc,         s_lut[(w0 >> 8) & 255u] * sc);
    out4.y = pack_bf16x2(s_lut[(w0 >> 16) & 255u] * sc, s_lut[(w0 >> 24) & 255u] * sc);
    out4.z = pack_bf16x2(s_lut[w1 & 255u] * sc,         s_lut[(w1 >> 8) & 255u] * sc);
    out4.w = pack_bf16x2(s_lut[(w1 >> 16) & 255u] * sc, s_lut[(w1 >> 24) & 255u] * sc);
    reinterpret_cast<uint4*>(out)[g] = out4;
}

__global__ void dequant_lm6_to_bf16_kernel(
    const uint8_t* __restrict__ codes, const __half* __restrict__ scales,
    const float* __restrict__ lut, __nv_bfloat16* __restrict__ out, int M, int N
) {
    __shared__ float s_lut[64];
    if (threadIdx.x < 64) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();
    int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = N >> 2;
    if (g >= (int64_t)M * n4) return;
    int row = (int)(g / n4);
    int col4 = (int)(g % n4);
    float sc = __half2float(scales[row]);
    const uint8_t* p = codes + ((int64_t)row * n4 + col4) * 3;
    uint32_t w = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
    __nv_bfloat16* o = out + (int64_t)row * N + (col4 << 2);
    o[0] = __float2bfloat16(s_lut[w & 63u] * sc);
    o[1] = __float2bfloat16(s_lut[(w >> 6) & 63u] * sc);
    o[2] = __float2bfloat16(s_lut[(w >> 12) & 63u] * sc);
    o[3] = __float2bfloat16(s_lut[(w >> 18) & 63u] * sc);
}

__global__ void dequant_lm5_to_bf16_kernel(
    const uint32_t* __restrict__ codes, const __half* __restrict__ scales,
    const float* __restrict__ lut, __nv_bfloat16* __restrict__ out, int M, int N
) {
    // Row-wise coalesced LM5 dequant: Grid ((M + 31) / 32), Block 256 (8 warps, 4 rows/warp)
    // Early block-uniform exit also stays backward-compatible with legacy ((M*N+255)/256) grid!
    if (blockIdx.x * 32 >= M) return;
    __shared__ float s_lut[32];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = __ldg(&lut[threadIdx.x]);
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 32 + warp * 4;
    if (row0 >= M) return;
    int wpr = (N * 5 + 31) >> 5;

    if ((N & 7) == 0 && (((uintptr_t)out) & 15u) == 0) {
        int n8 = N >> 3;
        // 8 consecutive 5-bit codes = 40 bits; off0 in {0,8,16,24} -> off0 + 40 <= 64 (exact 2-word window!)
        const uint32_t bp0 = (uint32_t)lane * 40u;
        const uint32_t wi0 = bp0 >> 5;
        const uint32_t off0 = bp0 & 31u;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = row0 + r;
            if (row >= M) break;
            const uint32_t* crow = codes + (int64_t)row * wpr;
            float sc = __half2float(__ldg(&scales[row]));
            uint4* dst4 = reinterpret_cast<uint4*>(out + (int64_t)row * N);
            uint32_t wi = wi0;
            #pragma unroll 4
            for (int col8 = lane; col8 < n8; col8 += 32) {
                uint32_t w0 = __ldg(&crow[wi]);
                uint32_t w1 = (wi + 1u < (uint32_t)wpr) ? __ldg(&crow[wi + 1u]) : 0u;
                uint64_t win = (((uint64_t)w1 << 32) | (uint64_t)w0) >> off0;
                uint4 out4;
                out4.x = pack_bf16x2(s_lut[(uint32_t)(win) & 31u] * sc,         s_lut[(uint32_t)(win >> 5) & 31u] * sc);
                out4.y = pack_bf16x2(s_lut[(uint32_t)(win >> 10) & 31u] * sc,   s_lut[(uint32_t)(win >> 15) & 31u] * sc);
                out4.z = pack_bf16x2(s_lut[(uint32_t)(win >> 20) & 31u] * sc,   s_lut[(uint32_t)(win >> 25) & 31u] * sc);
                out4.w = pack_bf16x2(s_lut[(uint32_t)(win >> 30) & 31u] * sc,   s_lut[(uint32_t)(win >> 35) & 31u] * sc);
                dst4[col8] = out4;
                wi += 40u;
            }
        }
    } else {
        const uint32_t bp0 = (uint32_t)lane * 5u;
        const uint32_t wi0 = bp0 >> 5;
        const uint32_t off0 = bp0 & 31u;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = row0 + r;
            if (row >= M) break;
            const uint32_t* crow = codes + (int64_t)row * wpr;
            float sc = __half2float(__ldg(&scales[row]));
            __nv_bfloat16* dst = out + (int64_t)row * N;
            uint32_t wi = wi0;
            #pragma unroll 8
            for (int col = lane; col < N; col += 32) {
                uint32_t lo = __ldg(&crow[wi]);
                uint32_t hi = (wi + 1u < (uint32_t)wpr) ? __ldg(&crow[wi + 1u]) : 0u;
                uint32_t q = __funnelshift_r(lo, hi, off0) & 31u;
                dst[col] = __float2bfloat16(s_lut[q] * sc);
                wi += 5u;
            }
        }
    }
}

__global__ void dequant_lm4_to_bf16_kernel(
    const uint8_t* __restrict__ codes, const __half* __restrict__ scales,
    const float* __restrict__ lut, __nv_bfloat16* __restrict__ out, int M, int N
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int n2 = N >> 1;
    if (idx >= (int64_t)M * n2) return;
    int row = (int)(idx / n2);
    int col2 = (int)(idx % n2);
    float sc = __half2float(scales[row]);
    uint8_t b = codes[idx];
    __nv_bfloat16* o = out + (int64_t)row * N + (col2 << 1);
    o[0] = __float2bfloat16(s_lut[b & 15u] * sc);
    o[1] = __float2bfloat16(s_lut[(b >> 4) & 15u] * sc);
}

template <int KBITS>
__global__ void dequant_rtr_to_bf16_kernel(
    const uint32_t* __restrict__ codes, const __half* __restrict__ scales,
    const float* __restrict__ lut, __nv_bfloat16* __restrict__ out, int M, int N
) {
    // Coalesced row-wise RTR dequant: Grid ((M + 31) / 32), Block 256 (8 warps, 4 rows/warp)
    // Loop-invariant RTR indexing + 16-byte uint4 packed BF16 stores (KBITS in {2, 3, 4})
    __shared__ float s_lut[4096];
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = __ldg(&lut4[i]);
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 32 + warp * 4;
    if (row0 >= M) return;
    int wpr = (N * KBITS + 31) >> 5;

    if ((N & 7) == 0 && (((uintptr_t)out) & 15u) == 0) {
        int n8 = N >> 3;
        const uint32_t bp_lo0 = (lane < n8) ? (uint32_t)(N - 8 - (lane << 3)) * (uint32_t)KBITS : 0u;
        const uint32_t wi0 = bp_lo0 >> 5;
        const uint32_t off0 = bp_lo0 & 31u;
        constexpr uint32_t WI_STEP = (uint32_t)KBITS * 8u;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = row0 + r;
            if (row >= M) break;
            const uint32_t* crow = codes + (int64_t)row * wpr;
            float sc = __half2float(__ldg(&scales[row]));
            uint4* dst4 = reinterpret_cast<uint4*>(out + (int64_t)row * N);
            uint32_t wi = wi0;
            #pragma unroll 4
            for (int col8 = lane; col8 < n8; col8 += 32) {
                uint32_t w0 = __ldg(&crow[wi]);
                uint32_t w1 = (wi + 1u < (uint32_t)wpr) ? __ldg(&crow[wi + 1u]) : 0u;
                uint64_t win = (((uint64_t)w1 << 32) | (uint64_t)w0) >> off0;
                uint32_t st7 = (uint32_t)(win) & 0xFFFu;
                uint32_t st6 = (uint32_t)(win >> (1 * KBITS)) & 0xFFFu;
                uint32_t st5 = (uint32_t)(win >> (2 * KBITS)) & 0xFFFu;
                uint32_t st4 = (uint32_t)(win >> (3 * KBITS)) & 0xFFFu;
                uint32_t st3 = (uint32_t)(win >> (4 * KBITS)) & 0xFFFu;
                uint32_t st2 = (uint32_t)(win >> (5 * KBITS)) & 0xFFFu;
                uint32_t st1 = (uint32_t)(win >> (6 * KBITS)) & 0xFFFu;
                uint32_t st0 = (uint32_t)(win >> (7 * KBITS)) & 0xFFFu;
                uint4 out4;
                out4.x = pack_bf16x2(s_lut[st0] * sc, s_lut[st1] * sc);
                out4.y = pack_bf16x2(s_lut[st2] * sc, s_lut[st3] * sc);
                out4.z = pack_bf16x2(s_lut[st4] * sc, s_lut[st5] * sc);
                out4.w = pack_bf16x2(s_lut[st6] * sc, s_lut[st7] * sc);
                dst4[col8] = out4;
                wi -= WI_STEP;
            }
        }
    } else {
        const uint32_t bp0 = (lane < N) ? (uint32_t)(N - 1 - lane) * (uint32_t)KBITS : 0u;
        const uint32_t wi0 = bp0 >> 5;
        const uint32_t off0 = bp0 & 31u;
        constexpr uint32_t WI_STEP = (uint32_t)KBITS;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = row0 + r;
            if (row >= M) break;
            const uint32_t* crow = codes + (int64_t)row * wpr;
            float sc = __half2float(__ldg(&scales[row]));
            __nv_bfloat16* dst = out + (int64_t)row * N;
            uint32_t wi = wi0;
            #pragma unroll 8
            for (int col = lane; col < N; col += 32) {
                uint32_t lo = __ldg(&crow[wi]);
                uint32_t hi = (wi + 1u < (uint32_t)wpr) ? __ldg(&crow[wi + 1u]) : 0u;
                uint32_t st = __funnelshift_r(lo, hi, off0) & 0xFFFu;
                dst[col] = __float2bfloat16(s_lut[st] * sc);
                wi -= WI_STEP;
            }
        }
    }
}

__global__ void dequant_nvfp4r_to_bf16_kernel(
    const uint8_t* __restrict__ codes, const uint8_t* __restrict__ bscales,
    const float* __restrict__ outer, __nv_bfloat16* __restrict__ out, int M, int N
) {
    // Wave 16C: Vectorized 8-element uint4 packed BF16 stores (eliminates 64-bit div/mod)
    // Grid: ((M * (N >> 3) + 255) / 256), Block: 256
    int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = N >> 3;
    if (g >= (int64_t)M * n8) return;
    int row = (int)(g / n8);
    int col8 = (int)(g - (int64_t)row * n8);
    int blk = col8 >> 1; // 8 elems = half of 16-elem block
    float sc = decode_e4m3fn(__ldg(&bscales[(int64_t)row * (N >> 4) + blk])) * __ldg(&outer[0]);
    uint32_t w = __ldg(&reinterpret_cast<const uint32_t*>(codes)[g]);
    uint4 out4;
    out4.x = pack_bf16x2(decode_e2m1(w & 15u) * sc,         decode_e2m1((w >> 4) & 15u) * sc);
    out4.y = pack_bf16x2(decode_e2m1((w >> 8) & 15u) * sc,  decode_e2m1((w >> 12) & 15u) * sc);
    out4.z = pack_bf16x2(decode_e2m1((w >> 16) & 15u) * sc, decode_e2m1((w >> 20) & 15u) * sc);
    out4.w = pack_bf16x2(decode_e2m1((w >> 24) & 15u) * sc, decode_e2m1((w >> 28) & 15u) * sc);
    reinterpret_cast<uint4*>(out)[g] = out4;
}

// Cast fp32 <-> bf16 helper
__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}


template <int N, typename Tout = float>
__global__ void fwht_rht_bf16_in_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ signs,
    Tout* __restrict__ y,
    int rows
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float smem[N];
    const __nv_bfloat16* xr = x + (int64_t)r * N;
    Tout* yr = y + (int64_t)r * N;
    int lane = threadIdx.x & 31;
    // Stages 0..4 (len=1..16) in registers via warp shuffle (0 barriers, 0 smem!)
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = __bfloat162float(xr[i]) * (float)signs[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = (lane & d) ? (other - v) : (v + other);
        }
        smem[i] = v;
    }
    __syncthreads();
    for (int stage = 5; (1 << stage) < N; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        for (int p = threadIdx.x; p < (N >> 1); p += blockDim.x) {
            int blk = p >> stage;
            int off = p & mask;
            int i0 = (blk << (stage + 1)) | off;
            int i1 = i0 + len;
            float u = smem[i0], v = smem[i1];
            smem[i0] = u + v;
            smem[i1] = u - v;
        }
        __syncthreads();
    }
    float inv_sq = rsqrtf((float)N);
    if constexpr (sizeof(Tout) == 2) {
        for (int i = threadIdx.x; i < N; i += blockDim.x) yr[i] = __float2bfloat16(smem[i] * inv_sq);
    } else {
        for (int i = threadIdx.x; i < N; i += blockDim.x) yr[i] = smem[i] * inv_sq;
    }
}

inline void launch_fwht_rht_bf16_in(
    const __nv_bfloat16* x, const int8_t* signs, float* y, int rows, int N, cudaStream_t stream
) {
    dim3 grid(rows);
    switch (N) {
        case 256:  fwht_rht_bf16_in_sm120_kernel<256><<<grid, 256, 0, stream>>>(x, signs, y, rows); break;
        case 512:  fwht_rht_bf16_in_sm120_kernel<512><<<grid, 256, 0, stream>>>(x, signs, y, rows); break;
        case 1024: fwht_rht_bf16_in_sm120_kernel<1024><<<grid, 512, 0, stream>>>(x, signs, y, rows); break;
        case 2048: fwht_rht_bf16_in_sm120_kernel<2048><<<grid, 512, 0, stream>>>(x, signs, y, rows); break;
        case 4096: fwht_rht_bf16_in_sm120_kernel<4096><<<grid, 512, 0, stream>>>(x, signs, y, rows); break;
        case 8192: fwht_rht_bf16_in_sm120_kernel<8192><<<grid, 512, 0, stream>>>(x, signs, y, rows); break;
    }
}

inline void launch_fwht_rht_bf16_in_bf16(
    const __nv_bfloat16* x, const int8_t* signs, __nv_bfloat16* y, int rows, int N, cudaStream_t stream
) {
    dim3 grid(rows);
    switch (N) {
        case 256:  fwht_rht_bf16_in_sm120_kernel<256,  __nv_bfloat16><<<grid, 256, 0, stream>>>(x, signs, y, rows); break;
        case 512:  fwht_rht_bf16_in_sm120_kernel<512,  __nv_bfloat16><<<grid, 256, 0, stream>>>(x, signs, y, rows); break;
        case 1024: fwht_rht_bf16_in_sm120_kernel<1024, __nv_bfloat16><<<grid, 512, 0, stream>>>(x, signs, y, rows); break;
        case 2048: fwht_rht_bf16_in_sm120_kernel<2048, __nv_bfloat16><<<grid, 512, 0, stream>>>(x, signs, y, rows); break;
        case 4096: fwht_rht_bf16_in_sm120_kernel<4096, __nv_bfloat16><<<grid, 512, 0, stream>>>(x, signs, y, rows); break;
        case 8192: fwht_rht_bf16_in_sm120_kernel<8192, __nv_bfloat16><<<grid, 512, 0, stream>>>(x, signs, y, rows); break;
    }
}


// High-occupancy 1-row-per-block LM8 GEMV for wide-N small-M matrices (e.g. 256x8192, 512x2048)
// 128 threads/block -> 256 blocks saturate all 70 SMs on RTX 5070 Ti!
__global__ void lamq_lm8_gemv_wide_sm120_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    float* __restrict__ y,
    int M, int N
) {
    __shared__ float s_lut[256];
    __shared__ float s_red[4];
    for (int i = threadIdx.x; i < 256; i += 128) s_lut[i] = lut[i];
    __syncthreads();

    int row = blockIdx.x;
    if (row >= M) return;
    const uchar4* crow4 = reinterpret_cast<const uchar4*>(codes + (int64_t)row * N);
    const float4* xr4 = reinterpret_cast<const float4*>(x_rot);
    int n4 = N >> 2;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n4; i += 128) {
        uchar4 c = crow4[i];
        float4 xv = xr4[i];
        acc = fmaf(s_lut[c.x], xv.x, acc);
        acc = fmaf(s_lut[c.y], xv.y, acc);
        acc = fmaf(s_lut[c.z], xv.z, acc);
        acc = fmaf(s_lut[c.w], xv.w, acc);
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        y[row] = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * __half2float(scales[row]);
    }
}

// High-occupancy 1-row-per-block LM5 GEMV for wide-N small-M matrices (e.g. 256x8192)
__global__ void lamq_lm5_gemv_wide_sm120_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    float* __restrict__ y,
    int M, int N
) {
    __shared__ float s_lut[32];
    __shared__ float s_red[4];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int row = blockIdx.x;
    if (row >= M) return;
    int wpr = (N * 5 + 31) >> 5;
    const uint32_t* crow = codes + (int64_t)row * wpr;
    float acc = 0.0f;
    for (int col = threadIdx.x; col < N; col += 128) {
        uint32_t bp = (uint32_t)col * 5u;
        uint32_t wi = bp >> 5;
        uint32_t off = bp & 31u;
        uint32_t lo = crow[wi];
        uint32_t hi = (wi + 1 < (uint32_t)wpr) ? crow[wi + 1] : 0u;
        uint32_t q = __funnelshift_r(lo, hi, off) & 31u;
        acc = fmaf(s_lut[q], x_rot[col], acc);
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        y[row] = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * __half2float(scales[row]);
    }
}

// Fast 2-rows-per-warp (16 lanes/row, 8 rows/block) NVFP4R GEMV for N=256 (100% lane utilization!)
__global__ void lamq_nvfp4r_gemv_n256_sm120_kernel(
    const float* __restrict__ x_rot,         // [256]
    const uint8_t* __restrict__ codes,       // [M, 128]
    const uint8_t* __restrict__ bscales,     // [M, 16]
    const float* __restrict__ outer,         // [1]
    float* __restrict__ y,                   // [M]
    int M
) {
    __shared__ float s_x[256];
    for (int i = threadIdx.x; i < 256; i += 128) s_x[i] = x_rot[i];
    __syncthreads();

    int half_warp = threadIdx.x >> 4; // 0..7
    int blk = threadIdx.x & 15;       // 0..15 (1 block of 16 elements per lane!)
    int row = blockIdx.x * 8 + half_warp;
    if (row >= M) return;

    float sc = decode_e4m3fn(bscales[(int64_t)row * 16 + blk]);
    const uint8_t* cb = codes + (int64_t)row * 128 + (blk << 3);
    const float* xb = s_x + (blk << 4);
    float bacc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t b = cb[j];
        bacc = fmaf(decode_e2m1(b & 15u), xb[2 * j], bacc);
        bacc = fmaf(decode_e2m1(b >> 4),  xb[2 * j + 1], bacc);
    }
    float acc = bacc * sc;
    #pragma unroll
    for (int s = 8; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s, 16);
    if (blk == 0) y[row] = acc * outer[0];
}

// ============================================================================
// APX Phase 1: 2-Stage GPU Top-64 Kernel over VOCAB logits
// Eliminates full-vocab (~1 MiB) D2H copy per token; copies only K*8 <= 512 B.
// ============================================================================
static constexpr int kLamqTopKBlocks = 64;
static constexpr int kLamqTopKMax    = 64;

__device__ __forceinline__ bool lamq_topk_better(float v1, int32_t i1, float v2, int32_t i2) {
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

// Grid: (kLamqTopKBlocks, B), Block: 256
// Each block extracts the exact sorted top-K from its contiguous slice of N logits.
__global__ void lamq_topk64_stage1_kernel(
    const float* __restrict__ logits,     // [B, N]
    float*       __restrict__ stage_vals, // [B, kLamqTopKBlocks * K]
    int32_t*     __restrict__ stage_idxs, // [B, kLamqTopKBlocks * K]
    int N, int K)
{
    const int b    = blockIdx.y;
    const int blk  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float* row = logits + static_cast<int64_t>(b) * N;
    const int slice_len = (N + kLamqTopKBlocks - 1) / kLamqTopKBlocks;
    const int start = blk * slice_len;
    const int end   = min(N, start + slice_len);

    // Up to 20 registers/thread handles N up to 64 * 256 * 20 = 327,680 (Qwen4 vocab=248,320 -> 16/thread)
    constexpr int kMaxReg = 20;
    float   rv[kMaxReg];
    int32_t ri[kMaxReg];
    int count = 0;
    for (int idx = start + tid; idx < end && count < kMaxReg; idx += 256) {
        rv[count] = row[idx];
        ri[count] = idx;
        count++;
    }

    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_win_idx;

    const int64_t out_base = (static_cast<int64_t>(b) * kLamqTopKBlocks + blk) * K;
    for (int k = 0; k < K; ++k) {
        float   bv = -1e30f;
        int32_t bi = 0x7fffffff;
        int     bslot = -1;
        for (int r = 0; r < count; ++r) {
            if (lamq_topk_better(rv[r], ri[r], bv, bi)) {
                bv = rv[r];
                bi = ri[r];
                bslot = r;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (lamq_topk_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[wid] = bv;
            s_wi[wid] = bi;
        }
        __syncthreads();

        if (wid == 0) {
            float   fv = (lane < 8) ? s_wv[lane] : -1e30f;
            int32_t fi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_down_sync(0xffffffffu, fv, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, fi, off);
                if (lamq_topk_better(ov, oi, fv, fi)) {
                    fv = ov;
                    fi = oi;
                }
            }
            if (lane == 0) {
                stage_vals[out_base + k] = fv;
                stage_idxs[out_base + k] = fi;
                s_win_idx = fi;
            }
        }
        __syncthreads();

        if (bslot >= 0 && ri[bslot] == s_win_idx) {
            rv[bslot] = -1e30f;
            ri[bslot] = 0x7fffffff;
        }
    }
}

// Grid: (B), Block: 256
// Reduces kLamqTopKBlocks * K (<= 4096) candidates to exact sorted top-K per row.
__global__ void lamq_topk64_stage2_kernel(
    const float*   __restrict__ stage_vals, // [B, kLamqTopKBlocks * K]
    const int32_t* __restrict__ stage_idxs, // [B, kLamqTopKBlocks * K]
    float*         __restrict__ out_vals,   // [B, K]
    int32_t*       __restrict__ out_idxs,   // [B, K]
    int K)
{
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int M    = kLamqTopKBlocks * K; // <= 4096 -> <= 16 per thread

    const float*   sv = stage_vals + static_cast<int64_t>(b) * M;
    const int32_t* si = stage_idxs + static_cast<int64_t>(b) * M;

    constexpr int kMaxReg = 16;
    float   rv[kMaxReg];
    int32_t ri[kMaxReg];
    int count = 0;
    for (int idx = tid; idx < M && count < kMaxReg; idx += 256) {
        rv[count] = sv[idx];
        ri[count] = si[idx];
        count++;
    }

    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_win_idx;

    const int64_t out_base = static_cast<int64_t>(b) * K;
    for (int k = 0; k < K; ++k) {
        float   bv = -1e30f;
        int32_t bi = 0x7fffffff;
        int     bslot = -1;
        for (int r = 0; r < count; ++r) {
            if (lamq_topk_better(rv[r], ri[r], bv, bi)) {
                bv = rv[r];
                bi = ri[r];
                bslot = r;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (lamq_topk_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[wid] = bv;
            s_wi[wid] = bi;
        }
        __syncthreads();

        if (wid == 0) {
            float   fv = (lane < 8) ? s_wv[lane] : -1e30f;
            int32_t fi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_down_sync(0xffffffffu, fv, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, fi, off);
                if (lamq_topk_better(ov, oi, fv, fi)) {
                    fv = ov;
                    fi = oi;
                }
            }
            if (lane == 0) {
                out_vals[out_base + k] = fv;
                out_idxs[out_base + k] = fi;
                s_win_idx = fi;
            }
        }
        __syncthreads();

        if (bslot >= 0 && ri[bslot] == s_win_idx) {
            rv[bslot] = -1e30f;
            ri[bslot] = 0x7fffffff;
        }
    }
}

} // namespace lamq
