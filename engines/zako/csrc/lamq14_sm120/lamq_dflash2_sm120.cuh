#pragma once
#include "lamq_alloc_ledger.hpp"
#include "../include/dflash_active_vocab.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace lamq {

// ============================================================================
// PART A: Direct Batched T<=16 FP32-Exact LAMQ Dense & LM-Head GEMM Kernels
//   - Reads quantized weights ONCE for all T tokens (8x less DRAM traffic!)
//   - 100% bit-exact FP32 accumulation with T=1 GEMV (guaranteed 0-DIFF!)
//   - Optional row_map + out_stride for direct LM-Head scatter into [T, VOCAB]
// ============================================================================

template <typename Tout>
__device__ __forceinline__ Tout cast_f32_out(float v);
template <>
__device__ __forceinline__ float cast_f32_out<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 cast_f32_out<__nv_bfloat16>(float v) { return __float2bfloat16(v); }

// 1. Batched LM8 GEMM (T <= MAX_T, 4 warps/block, 1 row/warp, uint4 16-byte loads!)
template <typename Tout, int MAX_T>
__global__ void lamq_lm8_gemm_t_sm120_kernel(
    const float* __restrict__ x_rot,   // [T, N]
    const uint8_t* __restrict__ codes, // [M, N]
    const __half* __restrict__ scales, // [M]
    const float* __restrict__ lut,     // [256]
    Tout* __restrict__ y,              // [T, out_stride]
    int M, int N, int T,
    const int* __restrict__ row_map,
    int out_stride
) {
    __shared__ float s_lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) s_lut[i] = lut[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    const uint4* crow16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * N);
    int n16 = N >> 4;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int i = lane; i < n16; i += 32) {
        uint4 c16 = crow16[i];
        const uint8_t* cb = reinterpret_cast<const uint8_t*>(&c16);
        float w[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) w[k] = s_lut[cb[k]];
        int col4 = i << 2;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4* xp4 = reinterpret_cast<const float4*>(x_rot + (int64_t)t * N) + col4;
                float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
                float a = acc[t];
                a = fmaf(w[0],  x0.x, a); a = fmaf(w[1],  x0.y, a); a = fmaf(w[2],  x0.z, a); a = fmaf(w[3],  x0.w, a);
                a = fmaf(w[4],  x1.x, a); a = fmaf(w[5],  x1.y, a); a = fmaf(w[6],  x1.z, a); a = fmaf(w[7],  x1.w, a);
                a = fmaf(w[8],  x2.x, a); a = fmaf(w[9],  x2.y, a); a = fmaf(w[10], x2.z, a); a = fmaf(w[11], x2.w, a);
                a = fmaf(w[12], x3.x, a); a = fmaf(w[13], x3.y, a); a = fmaf(w[14], x3.z, a); a = fmaf(w[15], x3.w, a);
                acc[t] = a;
            }
        }
    }

    float sc = __half2float(scales[row]);
    int out_row = (row_map != nullptr) ? row_map[row] : row;
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) y[(int64_t)t * out_stride + out_row] = cast_f32_out<Tout>(a * sc);
        }
    }
}

// 1a. Wave 5: SMEM-Tiled Bank-Conflict-Free Batched LM8 GEMM (T <= 8, N % 512 == 0)
// 256 threads (8 warps, 2 rows/warp = 16 rows/block). Loads x_rot[T, 512] coalesced into SMEM
// with 17-float stride per 16 floats (gcd(17, 32) == 1 -> 0 bank conflicts!), cutting x_rot L1/L2 traffic 4x-8x!
template <typename Tout, int MAX_T>
__global__ void lamq_lm8_gemm_t_smem_sm120_kernel(
    const float* __restrict__ x_rot,   // [T, N]
    const uint8_t* __restrict__ codes, // [M, N]
    const __half* __restrict__ scales, // [M]
    const float* __restrict__ lut,     // [256]
    Tout* __restrict__ y,              // [T, out_stride]
    int M, int N, int T,
    const int* __restrict__ row_map,
    int out_stride
) {
    __shared__ float s_lut[256];
    __shared__ float s_x[MAX_T][544]; // 512 + 32 pad: idx = c + (c >> 4) -> 17*lane + k
    s_lut[threadIdx.x] = __ldg(&lut[threadIdx.x]);

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 16 + warp * 2;
    int row1 = row0 + 1;
    bool valid0 = (row0 < M);
    bool valid1 = (row1 < M);

    const uint4* crow0 = valid0 ? reinterpret_cast<const uint4*>(codes + (int64_t)row0 * N) : nullptr;
    const uint4* crow1 = valid1 ? reinterpret_cast<const uint4*>(codes + (int64_t)row1 * N) : nullptr;

    float acc0[MAX_T], acc1[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    int n_tiles = N >> 9; // N / 512
    int total_f4 = T << 7; // T * 128 float4s per 512-col tile
    int sbase = lane * 17;

    for (int tile = 0; tile < n_tiles; ++tile) {
        int base = tile << 9;
        for (int idx = threadIdx.x; idx < total_f4; idx += 256) {
            int t = idx >> 7;
            int c4 = idx & 127;
            int c = c4 << 2;
            float4 v = __ldg(reinterpret_cast<const float4*>(x_rot + (int64_t)t * N + base) + c4);
            int sidx = c + (c >> 4);
            s_x[t][sidx]     = v.x;
            s_x[t][sidx + 1] = v.y;
            s_x[t][sidx + 2] = v.z;
            s_x[t][sidx + 3] = v.w;
        }
        __syncthreads();

        if (valid0) {
            uint4 c0 = __ldg(&crow0[(tile << 5) + lane]);
            const uint8_t* b0 = reinterpret_cast<const uint8_t*>(&c0);
            float w0[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) w0[k] = s_lut[b0[k]];

            if (valid1) {
                uint4 c1 = __ldg(&crow1[(tile << 5) + lane]);
                const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&c1);
                float w1[16];
                #pragma unroll
                for (int k = 0; k < 16; ++k) w1[k] = s_lut[b1[k]];

                if (MAX_T == 8 && T == 8) {
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const float* sx = &s_x[t][sbase];
                        float a0 = acc0[t], a1 = acc1[t];
                        #pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            float xv = sx[k];
                            a0 = fmaf(w0[k], xv, a0);
                            a1 = fmaf(w1[k], xv, a1);
                        }
                        acc0[t] = a0; acc1[t] = a1;
                    }
                } else if (T == 4) {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const float* sx = &s_x[t][sbase];
                        float a0 = acc0[t], a1 = acc1[t];
                        #pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            float xv = sx[k];
                            a0 = fmaf(w0[k], xv, a0);
                            a1 = fmaf(w1[k], xv, a1);
                        }
                        acc0[t] = a0; acc1[t] = a1;
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        const float* sx = &s_x[t][sbase];
                        float a0 = acc0[t], a1 = acc1[t];
                        #pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            float xv = sx[k];
                            a0 = fmaf(w0[k], xv, a0);
                            a1 = fmaf(w1[k], xv, a1);
                        }
                        acc0[t] = a0; acc1[t] = a1;
                    }
                }
            } else {
                for (int t = 0; t < T; ++t) {
                    const float* sx = &s_x[t][sbase];
                    float a0 = acc0[t];
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) a0 = fmaf(w0[k], sx[k], a0);
                    acc0[t] = a0;
                }
            }
        }
        __syncthreads();
    }

    if (valid0) {
        float sc0 = __half2float(__ldg(&scales[row0]));
        int out_r0 = (row_map != nullptr) ? row_map[row0] : row0;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                float a = acc0[t];
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
                if (lane == 0) y[(int64_t)t * out_stride + out_r0] = cast_f32_out<Tout>(a * sc0);
            }
        }
    }
    if (valid1) {
        float sc1 = __half2float(__ldg(&scales[row1]));
        int out_r1 = (row_map != nullptr) ? row_map[row1] : row1;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                float a = acc1[t];
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
                if (lane == 0) y[(int64_t)t * out_stride + out_r1] = cast_f32_out<Tout>(a * sc1);
            }
        }
    }
}

// 1b. Batched LM8 Wide GEMM (M <= 256, N >= 4096: 1 block/row, 256 threads = 8 warps split-N!)
template <typename Tout, int MAX_T>
__global__ void lamq_lm8_gemm_t_wide_sm120_kernel(
    const float* __restrict__ x_rot,   // [T, N]
    const uint8_t* __restrict__ codes, // [M, N]
    const __half* __restrict__ scales, // [M]
    const float* __restrict__ lut,     // [256]
    Tout* __restrict__ y,              // [T, M]
    int M, int N, int T
) {
    __shared__ float s_lut[256];
    __shared__ float s_red[8][MAX_T];
    s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int row = blockIdx.x;
    if (row >= M) return;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const uint4* crow16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * N);
    int n16 = N >> 4;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int i = threadIdx.x; i < n16; i += 256) {
        uint4 c16 = crow16[i];
        const uint8_t* cb = reinterpret_cast<const uint8_t*>(&c16);
        float w[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) w[k] = s_lut[cb[k]];
        int col4 = i << 2;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4* xp4 = reinterpret_cast<const float4*>(x_rot + (int64_t)t * N) + col4;
                float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
                float a = acc[t];
                a = fmaf(w[0],  x0.x, a); a = fmaf(w[1],  x0.y, a); a = fmaf(w[2],  x0.z, a); a = fmaf(w[3],  x0.w, a);
                a = fmaf(w[4],  x1.x, a); a = fmaf(w[5],  x1.y, a); a = fmaf(w[6],  x1.z, a); a = fmaf(w[7],  x1.w, a);
                a = fmaf(w[8],  x2.x, a); a = fmaf(w[9],  x2.y, a); a = fmaf(w[10], x2.z, a); a = fmaf(w[11], x2.w, a);
                a = fmaf(w[12], x3.x, a); a = fmaf(w[13], x3.y, a); a = fmaf(w[14], x3.z, a); a = fmaf(w[15], x3.w, a);
                acc[t] = a;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) s_red[warp][t] = a;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < T) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[w][lane];
        y[(int64_t)lane * M + row] = cast_f32_out<Tout>(sum * __half2float(scales[row]));
    }
}

// 2. Batched LM6 GEMM (T <= MAX_T, 4 warps/block, 1 row/warp, unrolled MAX_T)
template <typename Tout, int MAX_T>
__global__ void lamq_lm6_gemm_t_sm120_kernel(
    const float* __restrict__ x_rot,   // [T, N]
    const uint8_t* __restrict__ codes, // [M, (N*3)/4]
    const __half* __restrict__ scales, // [M]
    const float* __restrict__ lut,     // [64]
    Tout* __restrict__ y,              // [T, out_stride]
    int M, int N, int T,
    const int* __restrict__ row_map,
    int out_stride
) {
    __shared__ float s_lut[64];
    if (threadIdx.x < 64) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    int bpr = (N >> 2) * 3;
    const uint8_t* crow = codes + (int64_t)row * bpr;
    int ng = N >> 2;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int g = lane; g < ng; g += 32) {
        int bo = g * 3;
        uint32_t v = (uint32_t)crow[bo] | ((uint32_t)crow[bo + 1] << 8) | ((uint32_t)crow[bo + 2] << 16);
        float w0 = s_lut[v & 63u];
        float w1 = s_lut[(v >> 6) & 63u];
        float w2 = s_lut[(v >> 12) & 63u];
        float w3 = s_lut[(v >> 18) & 63u];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                float4 xv = reinterpret_cast<const float4*>(x_rot + (int64_t)t * N)[g];
                float a = acc[t];
                a = fmaf(w0, xv.x, a);
                a = fmaf(w1, xv.y, a);
                a = fmaf(w2, xv.z, a);
                a = fmaf(w3, xv.w, a);
                acc[t] = a;
            }
        }
    }

    float sc = __half2float(scales[row]);
    int out_row = (row_map != nullptr) ? row_map[row] : row;
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) y[(int64_t)t * out_stride + out_row] = cast_f32_out<Tout>(a * sc);
        }
    }
}

// 3. Batched LM5 GEMM (T <= MAX_T, 4 warps/block, coalesced uint4 SMEM row cache!)
template <typename Tout, int MAX_T>
__global__ void lamq_lm5_gemm_t_sm120_kernel(
    const float* __restrict__ x_rot,    // [T, N]
    const uint32_t* __restrict__ codes, // [M, (N*5)/32]
    const __half* __restrict__ scales,  // [M]
    const float* __restrict__ lut,      // [32]
    Tout* __restrict__ y,               // [T, M]
    int M, int N, int T
) {
    __shared__ float s_lut[32];
    __shared__ uint32_t s_row[4][640];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    int wpr = (N * 5) >> 5;
    const uint32_t* crow = codes + (int64_t)row * wpr;
    bool use_smem = (wpr <= 640) && ((wpr & 3) == 0);
    uint32_t* my_row = s_row[warp];
    if (use_smem) {
        const uint4* src4 = reinterpret_cast<const uint4*>(crow);
        uint4* dst4 = reinterpret_cast<uint4*>(my_row);
        int wpr4 = wpr >> 2;
        for (int i = lane; i < wpr4; i += 32) dst4[i] = src4[i];
        __syncwarp();
    }
    const uint32_t* rptr = use_smem ? my_row : crow;

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int col = lane; col < N; col += 32) {
        int bp = col * 5;
        int wi = bp >> 5;
        int off = bp & 31;
        uint32_t w0 = rptr[wi];
        uint32_t w1 = (wi + 1 < wpr) ? rptr[wi + 1] : 0u;
        float w = s_lut[__funnelshift_r(w0, w1, off) & 31u];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) acc[t] = fmaf(w, x_rot[(int64_t)t * N + col], acc[t]);
        }
    }

    float sc = __half2float(scales[row]);
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) y[(int64_t)t * M + row] = cast_f32_out<Tout>(a * sc);
        }
    }
}

// 3b. Batched LM5 Wide N=8192 GEMM (hc.down_q: 1 block/row, 256 threads = 8 warps, coalesced uint4 SMEM!)
template <typename Tout, int MAX_T>
__global__ void lamq_lm5_gemm_t_n8192_sm120_kernel(
    const float* __restrict__ x_rot,    // [T, 8192]
    const uint32_t* __restrict__ codes, // [M, 1280]
    const __half* __restrict__ scales,  // [M]
    const float* __restrict__ lut,      // [32]
    Tout* __restrict__ y,               // [T, M]
    int M, int T
) {
    __shared__ float s_lut[32];
    __shared__ uint32_t s_row[1280];
    __shared__ float s_red[8][MAX_T];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut[threadIdx.x];

    int row = blockIdx.x;
    if (row >= M) return;
    const uint4* src4 = reinterpret_cast<const uint4*>(codes + (int64_t)row * 1280);
    uint4* dst4 = reinterpret_cast<uint4*>(s_row);
    for (int i = threadIdx.x; i < 320; i += 256) dst4[i] = src4[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int col = threadIdx.x; col < 8192; col += 256) {
        int bp = col * 5;
        int wi = bp >> 5;
        int off = bp & 31;
        uint32_t w0 = s_row[wi];
        uint32_t w1 = (wi + 1 < 1280) ? s_row[wi + 1] : 0u;
        float w = s_lut[__funnelshift_r(w0, w1, off) & 31u];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) acc[t] = fmaf(w, x_rot[(int64_t)t * 8192 + col], acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) s_red[warp][t] = a;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < T) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_red[w][lane];
        y[(int64_t)lane * M + row] = cast_f32_out<Tout>(sum * __half2float(scales[row]));
    }
}

// 4. Batched LM4 GEMM (T <= MAX_T, 4 warps/block, 1 row/warp, unrolled MAX_T)
template <typename Tout, int MAX_T>
__global__ void lamq_lm4_gemm_t_sm120_kernel(
    const float* __restrict__ x_rot,   // [T, N]
    const uint8_t* __restrict__ codes, // [M, N/2]
    const __half* __restrict__ scales, // [M]
    const float* __restrict__ lut,     // [16]
    Tout* __restrict__ y,              // [T, M]
    int M, int N, int T
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    int bpr = N >> 1;
    const uint4* crow16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * bpr);
    int n32 = N >> 5;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int i = lane; i < n32; i += 32) {
        uint4 c16 = crow16[i];
        const uint8_t* cb = reinterpret_cast<const uint8_t*>(&c16);
        int col4 = i << 3;
        float w[32];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            w[2 * k]     = s_lut[cb[k] & 0x0Fu];
            w[2 * k + 1] = s_lut[cb[k] >> 4];
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4* xp4 = reinterpret_cast<const float4*>(x_rot + (int64_t)t * N) + col4;
                float a = acc[t];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float4 xv = xp4[k];
                    a = fmaf(w[4 * k + 0], xv.x, a);
                    a = fmaf(w[4 * k + 1], xv.y, a);
                    a = fmaf(w[4 * k + 2], xv.z, a);
                    a = fmaf(w[4 * k + 3], xv.w, a);
                }
                acc[t] = a;
            }
        }
    }

    float sc = __half2float(scales[row]);
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) y[(int64_t)t * M + row] = cast_f32_out<Tout>(a * sc);
        }
    }
}

// 5. Batched RTR GEMM (T <= MAX_T, 8 warps/block, 4 rows/warp, coalesced uint4 SMEM row cache!)
template <int BITS, typename Tout, int MAX_T>
__global__ void lamq_rtr_gemm_t_sm120_kernel(
    const float* __restrict__ x_rot,    // [T, N]
    const uint32_t* __restrict__ codes, // [M, wpr]
    const __half* __restrict__ scales,  // [M]
    const float* __restrict__ lut,      // [4096]
    Tout* __restrict__ y,               // [T, out_stride]
    int M, int N, int T,
    const int* __restrict__ row_map,
    int out_stride
) {
    __shared__ float s_lut[4096];
    __shared__ uint32_t s_row[8][512];
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = lut4[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 32 + warp * 4;
    if (row0 >= M) return;

    int wpr = (N * BITS + 31) >> 5;
    int wpr4 = wpr >> 2;
    bool use_smem = (wpr <= 512) && ((wpr & 3) == 0);
    uint32_t* my_row = s_row[warp];
    uint4* my_row4 = reinterpret_cast<uint4*>(my_row);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row0 + r;
        if (row >= M) break;
        const uint32_t* crow = codes + (int64_t)row * wpr;
        if (use_smem) {
            const uint4* src4 = reinterpret_cast<const uint4*>(crow);
            for (int i = lane; i < wpr4; i += 32) my_row4[i] = src4[i];
            __syncwarp();
        }
        const uint32_t* rptr = use_smem ? my_row : crow;

        float acc[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

        for (int col = lane; col < N; col += 32) {
            uint32_t bp = (uint32_t)(N - 1 - col) * (uint32_t)BITS;
            uint32_t wi = bp >> 5;
            uint32_t off = bp & 31u;
            uint32_t w0 = rptr[wi];
            uint32_t w1 = (wi + 1 < (uint32_t)wpr) ? rptr[wi + 1] : 0u;
            float w = s_lut[__funnelshift_r(w0, w1, off) & 0xFFFu];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < T) acc[t] = fmaf(w, x_rot[(int64_t)t * N + col], acc[t]);
            }
        }

        float sc = __half2float(scales[row]);
        int out_row = (row_map != nullptr) ? row_map[row] : row;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                float a = acc[t];
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
                if (lane == 0) y[(int64_t)t * out_stride + out_row] = cast_f32_out<Tout>(a * sc);
            }
        }
        if (use_smem) __syncwarp();
    }
}

// 6. Batched NVFP4R GEMM (T <= MAX_T, 4 warps/block, 1 row/warp, unrolled MAX_T)
template <typename Tout, int MAX_T>
__global__ void lamq_nvfp4r_gemm_t_sm120_kernel(
    const float* __restrict__ x_rot,     // [T, N]
    const uint8_t* __restrict__ codes,   // [M, N/2]
    const uint8_t* __restrict__ bscales, // [M, N/16] E4M3
    const float* __restrict__ outer,     // [1]
    Tout* __restrict__ y,                // [T, M]
    int M, int N, int T
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    int nb = N >> 4;
    const uint8_t* crow = codes + (int64_t)row * (N >> 1);
    const uint8_t* srow = bscales + (int64_t)row * nb;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        float sc = decode_e4m3fn(srow[b]);
        uint64_t c8 = reinterpret_cast<const uint64_t*>(crow)[b];
        float w16[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t byte = (uint8_t)((c8 >> (j * 8)) & 0xFFu);
            w16[2 * j]     = decode_e2m1(byte & 0x0Fu);
            w16[2 * j + 1] = decode_e2m1(byte >> 4);
        }
        int col4 = b << 2;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const float4* xp4 = reinterpret_cast<const float4*>(x_rot + (int64_t)t * N) + col4;
                float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
                float bacc = 0.0f;
                bacc = fmaf(w16[0],  x0.x, bacc); bacc = fmaf(w16[1],  x0.y, bacc); bacc = fmaf(w16[2],  x0.z, bacc); bacc = fmaf(w16[3],  x0.w, bacc);
                bacc = fmaf(w16[4],  x1.x, bacc); bacc = fmaf(w16[5],  x1.y, bacc); bacc = fmaf(w16[6],  x1.z, bacc); bacc = fmaf(w16[7],  x1.w, bacc);
                bacc = fmaf(w16[8],  x2.x, bacc); bacc = fmaf(w16[9],  x2.y, bacc); bacc = fmaf(w16[10], x2.z, bacc); bacc = fmaf(w16[11], x2.w, bacc);
                bacc = fmaf(w16[12], x3.x, bacc); bacc = fmaf(w16[13], x3.y, bacc); bacc = fmaf(w16[14], x3.z, bacc); bacc = fmaf(w16[15], x3.w, bacc);
                acc[t] = fmaf(bacc, sc, acc[t]);
            }
        }
    }

    float out_sc = outer[0];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) y[(int64_t)t * M + row] = cast_f32_out<Tout>(a * out_sc);
        }
    }
}

// 7. Batched BF16 GEMM (T <= MAX_T, 4 warps/block, uint4 8-BF16 loads, unrolled MAX_T!)
template <typename Tout, int MAX_T>
__global__ void lamq_bf16_gemm_t_sm120_kernel(
    const __nv_bfloat16* __restrict__ x, // [T, N]
    const __nv_bfloat16* __restrict__ W, // [M, N]
    Tout* __restrict__ y,                // [T, out_stride]
    int M, int N, int T,
    const int* __restrict__ row_map,
    int out_stride
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    const uint4* w8 = reinterpret_cast<const uint4*>(W + (int64_t)row * N);
    int n8 = N >> 3;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int i = lane; i < n8; i += 32) {
        uint4 wv = w8[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                uint4 xv = reinterpret_cast<const uint4*>(x + (int64_t)t * N)[i];
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xp[0]);
                float2 xf1 = __bfloat1622float2(xp[1]);
                float2 xf2 = __bfloat1622float2(xp[2]);
                float2 xf3 = __bfloat1622float2(xp[3]);
                float a = acc[t];
                a = fmaf(wf0.x, xf0.x, a); a = fmaf(wf0.y, xf0.y, a);
                a = fmaf(wf1.x, xf1.x, a); a = fmaf(wf1.y, xf1.y, a);
                a = fmaf(wf2.x, xf2.x, a); a = fmaf(wf2.y, xf2.y, a);
                a = fmaf(wf3.x, xf3.x, a); a = fmaf(wf3.y, xf3.y, a);
                acc[t] = a;
            }
        }
    }

    int out_row = (row_map != nullptr) ? row_map[row] : row;
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) y[(int64_t)t * out_stride + out_row] = cast_f32_out<Tout>(a);
        }
    }
}

// 7b. Batched BF16 Small-M GEMM (dim3(M, T), 256 threads/block, uint4 loads -> saturates 70 SMs!)
template <typename Tout>
__global__ void lamq_bf16_gemm_t_smallm_sm120_kernel(
    const __nv_bfloat16* __restrict__ x, // [T, N]
    const __nv_bfloat16* __restrict__ W, // [M, N]
    Tout* __restrict__ y,                // [T, M]
    int M, int N
) {
    int row = blockIdx.x;
    int t = blockIdx.y;
    if (row >= M) return;

    const uint4* w8 = reinterpret_cast<const uint4*>(W + (int64_t)row * N);
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * N);
    int n8 = N >> 3;
    float a = 0.0f;
    for (int i = threadIdx.x; i < n8; i += 256) {
        uint4 wv = w8[i], xv = x8[i];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(wp[k]);
            float2 xf = __bfloat1622float2(xp[k]);
            a = fmaf(wf.x, xf.x, a);
            a = fmaf(wf.y, xf.y, a);
        }
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
    __shared__ float s_w[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_w[warp] = a;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_w[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
        if (lane == 0) y[(int64_t)t * M + row] = cast_f32_out<Tout>(v);
    }
}

// ============================================================================
// PART B: DFlash2 (Q4IQ) Native SM120 Drafter
//   - 159 MiB VRAM weights + 0-VRAM UVA pinned host codebooks (pred_cb/succ_cb)
//   - Reuses target LAMQ LM-Head (0 extra VRAM!)
//   - 100% CUDA-Graph safe!
// ============================================================================

static constexpr uint64_t DF_Q4IQ_MAGIC  = 0x31514934514E434EULL;
static constexpr int DF_NUM_LAYERS       = 5;
static constexpr int DF_BLOCK_SIZE       = 8;
static constexpr int DF_MASK_TOKEN_ID    = 248077;
static constexpr int DF_SLIDING_WIN      = 2048;
static constexpr int DF_Q_HEADS          = 16;
static constexpr int DF_KV_HEADS         = 2;
static constexpr int DF_HEAD_DIM         = 128;
static constexpr int DF_HIDDEN           = 2048;
static constexpr int DF_INTER            = 6144;
static constexpr int DF_SEL_RANK         = 256;
static constexpr int DF_SEL_TOPK         = 16;
static constexpr int DF_TOPK_BLOCKS      = 256;
static constexpr float DF_RMS_EPS        = 1e-6f;
static constexpr double DF_ROPE_THETA    = 10000000.0;

// Precomputed RoPE inverse frequencies (512 B in __constant__, initialized once in DFlash2SM120::load)
__constant__ double c_df_rope_inv_freq[64];

inline void df_init_rope_constants() {
    static bool initialized = false;
    if (initialized) return;
    double h_inv_freq[64];
    for (int i = 0; i < 64; ++i) {
        h_inv_freq[i] = 1.0 / std::pow(DF_ROPE_THETA, (2.0 * i) / 128.0);
    }
    cudaMemcpyToSymbol(c_df_rope_inv_freq, h_inv_freq, sizeof(h_inv_freq));
    initialized = true;
}

struct block_q4_0_df {
    uint16_t d_bits;
    uint8_t qs[16];
};
static_assert(sizeof(block_q4_0_df) == 18, "block_q4_0_df must be 18 bytes");

#pragma pack(push, 1)
struct Q4IQHeaderDF {
    uint64_t magic;
    uint32_t version;
    uint32_t n_tensors;
    uint64_t data_offset;
    uint64_t total_size;
};
struct Q4IQTensorEntryDF {
    char     name[128];
    uint64_t offset;
    uint64_t nbytes;
    uint32_t ggml_type;
    uint32_t ndim;
    int64_t  shape[4];
};
#pragma pack(pop)

struct Q4IQTensorInfo {
    std::string name;
    uint32_t gtype = 0;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

class Q4IQReader {
public:
    int fd = -1;
    uint8_t* base = nullptr;
    size_t fsize = 0;
    std::unordered_map<std::string, Q4IQTensorInfo> tensors;

    ~Q4IQReader() { close_file(); }
    void close_file() {
        if (base && base != MAP_FAILED) munmap(base, fsize);
        if (fd >= 0) ::close(fd);
        base = nullptr; fd = -1; fsize = 0;
    }

    void open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { fprintf(stderr, "[DFlash2] Failed to open %s\n", path.c_str()); exit(1); }
        struct stat st;
        fstat(fd, &st);
        fsize = (size_t)st.st_size;
        base = (uint8_t*)mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { fprintf(stderr, "[DFlash2] mmap failed\n"); exit(1); }

        Q4IQHeaderDF hdr;
        std::memcpy(&hdr, base, sizeof(hdr));
        if (hdr.magic != DF_Q4IQ_MAGIC) {
            fprintf(stderr, "[DFlash2] Bad Q4IQ magic: 0x%llx\n", (unsigned long long)hdr.magic);
            exit(1);
        }
        const Q4IQTensorEntryDF* entries = reinterpret_cast<const Q4IQTensorEntryDF*>(base + sizeof(Q4IQHeaderDF));
        for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
            Q4IQTensorInfo ti;
            ti.name = std::string(entries[i].name, strnlen(entries[i].name, 128));
            ti.gtype = entries[i].ggml_type;
            ti.offset = entries[i].offset;
            ti.nbytes = entries[i].nbytes;
            tensors[ti.name] = ti;
        }
    }

    const Q4IQTensorInfo& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "[DFlash2] Missing tensor: %s\n", name.c_str());
            exit(1);
        }
        return it->second;
    }

    const void* ptr(const std::string& name) const {
        return base + get(name).offset;
    }
};

// ============================================================================
// DFlash2 Kernels (SM120)
// ============================================================================

// Capture target attention HC mixed output d_h_in[T, 2048] -> d_df_taps[T, 10240]
__global__ void qwen4_capture_df_tap_kernel(
    const __nv_bfloat16* __restrict__ h_in, // [T, 2048]
    __nv_bfloat16* __restrict__ df_taps,    // [T, 10240]
    int T, int tap_idx                      // 0..4
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)T * DF_HIDDEN;
    if (idx >= tot) return;
    int t = (int)(idx / DF_HIDDEN);
    int h = (int)(idx % DF_HIDDEN);
    df_taps[(int64_t)t * (5 * DF_HIDDEN) + tap_idx * DF_HIDDEN + h] = h_in[idx];
}

// Wave 18: Coalesced Q4_0 -> BF16 dequantization for a [M, nb_slice * 32] submatrix of W_q4 [total_M, nb_total * 18]
// 16 threads per 32-element Q4_0 block (16 blocks per 256-thread CTA); STACK:0 LOCAL:0
__global__ void df_dequant_q4_0_slice_bf16_sm120_kernel(
    const uint8_t* __restrict__ W_q4,
    __nv_bfloat16* __restrict__ out_bf16, // [M, nb_slice * 32]
    int M, int row_offset, int nb_total, int nb_start, int nb_slice
) {
    int blk_linear = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int j = threadIdx.x & 15;
    int total_blks = M * nb_slice;
    if (blk_linear >= total_blks) return;
    int r = blk_linear / nb_slice;
    int bs = blk_linear - r * nb_slice;
    const uint8_t* bp = W_q4 + ((size_t)(r + row_offset) * nb_total + (nb_start + bs)) * 18;
    uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    float d = __half2float(__ushort_as_half(d_bits));
    uint8_t q = bp[2 + j];
    float v_lo = (float)((int)(q & 0x0Fu) - 8) * d;
    float v_hi = (float)((int)(q >> 4) - 8) * d;
    size_t dst_off = ((size_t)r * nb_slice + bs) * 32;
    out_bf16[dst_off + j]      = __float2bfloat16(v_lo);
    out_bf16[dst_off + 16 + j] = __float2bfloat16(v_hi);
}

// Wave 18: Plain RMSNorm from FP32 accumulated ctx_h -> BF16 [T, 2048]; STACK:0 LOCAL:0
__global__ void df_plain_rmsnorm_f32_to_bf16_sm120_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 8 elems each
    const float* xb = x + (size_t)b * DF_HIDDEN;
    __nv_bfloat16* ob = out + (size_t)b * DF_HIDDEN;

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = tid * 8 + j;
        v[j] = xb[d];
        sq = fmaf(v[j], v[j], sq);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        sm[0] = rsqrtf(tot * (1.0f / (float)DF_HIDDEN) + DF_RMS_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = tid * 8 + j;
        ob[d] = __float2bfloat16(v[j] * inv * __bfloat162float(w[d]));
    }
}

// Q4_0 x BF16 -> BF16 batched GEMM (T <= MAX_T, 4 warps/block, 1 row/warp)
// Supports row_offset for slicing K+V rows (2048..2560) out of QKV!
template <int MAX_T, int SMEM_U4 = 360>
__global__ void df_q4_0_gemm_bf16_sm120_kernel(
    const uint8_t* __restrict__ W_q4,    // [total_M, (N/32)*18]
    const __nv_bfloat16* __restrict__ X, // [T, N]
    __nv_bfloat16* __restrict__ Y,       // [T, M]
    int M, int N, int T, int row_offset
) {
    // 4 warps/block, 1 row/warp; cache Q4_0 row in SMEM sized to N (72 for N=2048 -> 3x occupancy!)
    __shared__ uint4 s_row4[4][SMEM_U4];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= M) return;

    int nb = N >> 5;
    size_t row_bytes = (size_t)nb * 18;
    const uint8_t* rptr = W_q4 + (size_t)(row + row_offset) * row_bytes;

    // Coalesced uint4 load into SMEM (row_bytes is always a multiple of 16 since nb is a multiple of 64!)
    uint4* my_s4 = s_row4[warp];
    size_t n_u4 = row_bytes >> 4;
    if (((uintptr_t)rptr & 15u) == 0 && (row_bytes & 15u) == 0 && n_u4 <= (size_t)SMEM_U4) {
        const uint4* src4 = reinterpret_cast<const uint4*>(rptr);
        for (size_t i = lane; i < n_u4; i += 32) my_s4[i] = src4[i];
    } else {
        uint8_t* my_sb = reinterpret_cast<uint8_t*>(my_s4);
        for (size_t i = lane; i < row_bytes; i += 32) my_sb[i] = rptr[i];
    }
    __syncwarp();

    const uint8_t* s_bytes = reinterpret_cast<const uint8_t*>(my_s4);

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const uint8_t* bp = s_bytes + b * 18;
        uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(__ushort_as_half(d_bits));
        const uint8_t* qs = bp + 2;

        float w_lo[16], w_hi[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t q = qs[j];
            w_lo[j] = (float)((int)(q & 0x0Fu) - 8);
            w_hi[j] = (float)((int)(q >> 4) - 8);
        }

        int col0 = b << 5;
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const uint4* x4 = reinterpret_cast<const uint4*>(X + (int64_t)t * N + col0);
                uint4 v0 = x4[0], v1 = x4[1], v2 = x4[2], v3 = x4[3];
                const __nv_bfloat162* lo2 = reinterpret_cast<const __nv_bfloat162*>(&v0);
                const __nv_bfloat162* lo2b = reinterpret_cast<const __nv_bfloat162*>(&v1);
                const __nv_bfloat162* hi2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
                const __nv_bfloat162* hi2b = reinterpret_cast<const __nv_bfloat162*>(&v3);
                float bacc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __bfloat1622float2(lo2[j]);
                    float2 f1 = __bfloat1622float2(lo2b[j]);
                    float2 f2 = __bfloat1622float2(hi2[j]);
                    float2 f3 = __bfloat1622float2(hi2b[j]);
                    bacc = fmaf(w_lo[j * 2 + 0], f0.x, bacc);
                    bacc = fmaf(w_lo[j * 2 + 1], f0.y, bacc);
                    bacc = fmaf(w_lo[8 + j * 2 + 0], f1.x, bacc);
                    bacc = fmaf(w_lo[8 + j * 2 + 1], f1.y, bacc);
                    bacc = fmaf(w_hi[j * 2 + 0], f2.x, bacc);
                    bacc = fmaf(w_hi[j * 2 + 1], f2.y, bacc);
                    bacc = fmaf(w_hi[8 + j * 2 + 0], f3.x, bacc);
                    bacc = fmaf(w_hi[8 + j * 2 + 1], f3.y, bacc);
                }
                acc[t] = fmaf(bacc, d, acc[t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) Y[(int64_t)t * M + row] = __float2bfloat16(a);
        }
    }
}

// Plain RMSNorm (w[d], NOT 1+w[d]!) for DFlash2 [T, 2048]
__global__ void df_plain_rmsnorm_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 8 elems each
    const __nv_bfloat16* xb = x + (size_t)b * DF_HIDDEN;
    __nv_bfloat16* ob = out + (size_t)b * DF_HIDDEN;

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = tid * 8 + j;
        v[j] = __bfloat162float(xb[d]);
        sq = fmaf(v[j], v[j], sq);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        sm[0] = rsqrtf(tot * (1.0f / (float)DF_HIDDEN) + DF_RMS_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = tid * 8 + j;
        ob[d] = __float2bfloat16(v[j] * inv * __bfloat162float(w[d]));
    }
}

// Residual Add + Plain RMSNorm: x[b] += delta[b]; out[b] = rmsnorm(x[b], w)
__global__ void df_add_rmsnorm_sm120_kernel(
    const __nv_bfloat16* __restrict__ delta,
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const __nv_bfloat16* db = delta + (size_t)b * DF_HIDDEN;
    __nv_bfloat16* xb = x + (size_t)b * DF_HIDDEN;
    __nv_bfloat16* ob = out + (size_t)b * DF_HIDDEN;

    float v[8];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = tid * 8 + j;
        float s = __bfloat162float(xb[d]) + __bfloat162float(db[d]);
        __nv_bfloat16 sb = __float2bfloat16(s);
        xb[d] = sb;
        v[j] = __bfloat162float(sb);
        sq = fmaf(v[j], v[j], sq);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7];
        sm[0] = rsqrtf(tot * (1.0f / (float)DF_HIDDEN) + DF_RMS_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d = tid * 8 + j;
        ob[d] = __float2bfloat16(v[j] * inv * __bfloat162float(w[d]));
    }
}

// DFlash2 Grouped Dynamic Conv1D (exact match to k_df_grouped_conv_q8!)
__global__ void df_grouped_conv_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,      // [8, 2048]
    const __nv_bfloat16* __restrict__ coeffs, // [8, 512]
    const __nv_bfloat16* __restrict__ base,   // [2, 2, 2048]
    __nv_bfloat16* __restrict__ out,          // [8, 2048]
    int side
) {
    int b = blockIdx.x, tid = threadIdx.x;
    int d0 = tid * 8;
    int g = d0 >> 4;
    float c0_off = __bfloat162float(coeffs[(size_t)b * 512 + (side * 2 + 0) * 128 + g]);
    float c1_off = __bfloat162float(coeffs[(size_t)b * 512 + (side * 2 + 1) * 128 + g]);

    uint4 xv0 = reinterpret_cast<const uint4*>(x + (size_t)b * DF_HIDDEN)[tid];
    uint4 bv0 = reinterpret_cast<const uint4*>(base + (side * 2 + 0) * DF_HIDDEN)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv0);

    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]), fb = __bfloat1622float2(b2[j]);
        yf[2 * j + 0] = (fb.x + c0_off) * fx.x;
        yf[2 * j + 1] = (fb.y + c0_off) * fx.y;
    }
    if (b >= 1) {
        uint4 xv1 = reinterpret_cast<const uint4*>(x + (size_t)(b - 1) * DF_HIDDEN)[tid];
        uint4 bv1 = reinterpret_cast<const uint4*>(base + (side * 2 + 1) * DF_HIDDEN)[tid];
        const __nv_bfloat162* x12 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* b12 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(x12[j]), fb = __bfloat1622float2(b12[j]);
            yf[2 * j + 0] = fmaf(fb.x + c1_off, fx.x, yf[2 * j + 0]);
            yf[2 * j + 1] = fmaf(fb.y + c1_off, fx.y, yf[2 * j + 1]);
        }
    }
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) o2[j] = __floats2bfloat162_rn(yf[2 * j], yf[2 * j + 1]);
    reinterpret_cast<uint4*>(out + (size_t)b * DF_HIDDEN)[tid] = ov;
}

// DFlash2 SwiGLU [cur_T, 12288] -> [cur_T, 6144] BF16
__global__ void df_swiglu_6144_sm120_kernel(
    const __nv_bfloat16* __restrict__ gu, // [cur_T, 12288]
    __nv_bfloat16* __restrict__ out,      // [cur_T, 6144]
    int cur_T = DF_BLOCK_SIZE
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tot = cur_T * DF_INTER;
    if (idx >= tot) return;
    int b = idx / DF_INTER;
    int c = idx % DF_INTER;
    float g = __bfloat162float(gu[(size_t)b * (2 * DF_INTER) + c]);
    float u = __bfloat162float(gu[(size_t)b * (2 * DF_INTER) + DF_INTER + c]);
    float sg = g / (1.0f + __expf(-g));
    out[idx] = __float2bfloat16(sg * u);
}

// DFlash2 Store Context KV (normed + full RoPE-128)
// Grid: (n_tok, 2), Block: (128)
__global__ void df_store_ctx_kv_sm120_kernel(
    const __nv_bfloat16* __restrict__ kv_raw, // [n_tok, 512]
    const __nv_bfloat16* __restrict__ kn_w,   // [128]
    __nv_bfloat16* __restrict__ ctx_k,        // [DF_SLIDING_WIN, 2, 128]
    __nv_bfloat16* __restrict__ ctx_v,        // [DF_SLIDING_WIN, 2, 128]
    const int* __restrict__ d_base_pos, int base_pos_imm
) {
    int b = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm;
    int pos = base_pos + b;

    float kv = __bfloat162float(kv_raw[(size_t)b * 512 + kh * 128 + d]);
    float sq = kv * kv;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    __shared__ float sm[4];
    if ((d & 31) == 0) sm[d >> 5] = sq;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + DF_RMS_EPS);
    __syncthreads();
    float kn = __bfloat162float(__float2bfloat16(kv * sm[0] * __bfloat162float(kn_w[d])));
    __shared__ float s_buf[128];
    s_buf[d] = kn;
    __syncthreads();

    int pair = d & 63;
    float ang = (float)((double)pos * c_df_rope_inv_freq[pair]);
    float sn, c;
    sincosf(ang, &sn, &c);
    float k_rot = (d < 64) ? (s_buf[d] * c - s_buf[d + 64] * sn)
                           : (s_buf[d] * c + s_buf[d - 64] * sn);

    int slot = pos & (DF_SLIDING_WIN - 1);
    ctx_k[((size_t)slot * 2 + kh) * 128 + d] = __float2bfloat16(k_rot);
    ctx_v[((size_t)slot * 2 + kh) * 128 + d] = kv_raw[(size_t)b * 512 + 256 + kh * 128 + d];
}

// Hoisted Causal Draft K RMSNorm + full RoPE-128 (in-place on qkv[tb, 2048..2304))
// Grid: (cur_T, 2), Block: (128) — eliminates 8x redundant K norm+RoPE across 16 Q heads!
__global__ void df_k_norm_rope_sm120_kernel(
    __nv_bfloat16* __restrict__ qkv,         // [cur_T, 2560] (in-place K slice)
    const __nv_bfloat16* __restrict__ kn_w,  // [128]
    const int* __restrict__ d_ctx_len, int ctx_len_imm,
    const int* __restrict__ d_pos_off = nullptr, int pos_off_imm = 0
) {
    int tb = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    int wid = d >> 5, lane = d & 31;
    int ctx_len = (d_ctx_len != nullptr) ? d_ctx_len[0] : ctx_len_imm;
    int pos_off = (d_pos_off != nullptr) ? d_pos_off[0] : pos_off_imm;
    int pos = ctx_len + pos_off + tb;

    size_t k_idx = (size_t)tb * 2560 + 2048 + kh * 128 + d;
    float kv_raw = __bfloat162float(qkv[k_idx]);
    float sqk = kv_raw * kv_raw;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sqk += __shfl_xor_sync(0xffffffffu, sqk, s);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = sqk;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + DF_RMS_EPS);
    __syncthreads();

    __shared__ float s_k[128];
    s_k[d] = __bfloat162float(__float2bfloat16(kv_raw * sm[0] * __bfloat162float(kn_w[d])));
    __syncthreads();

    int pair = d & 63;
    float ang = (float)((double)pos * c_df_rope_inv_freq[pair]);
    float snk, ck;
    sincosf(ang, &snk, &ck);
    float kr = (d < 64) ? (s_k[d] * ck - s_k[d + 64] * snk)
                        : (s_k[d] * ck + s_k[d - 64] * snk);
    qkv[k_idx] = __float2bfloat16(kr);
}

// DFlash2 Causal Sliding-Window GQA Attention (16 Q heads, 2 KV heads, head_dim=128)
// Expects causal draft K in qkv[tb, 2048..2304) pre-normed & RoPE'd by df_k_norm_rope_sm120_kernel.
// Grid: (cur_T, 16), Block: (128)
__global__ void df_attn_sm120_kernel(
    const __nv_bfloat16* __restrict__ qkv,   // [cur_T, 2560]
    const __nv_bfloat16* __restrict__ qn_w,  // [128]
    const __nv_bfloat16* __restrict__ /*kn_w*/, // kept for signature compatibility
    const __nv_bfloat16* __restrict__ ctx_k, // [DF_SLIDING_WIN, 2, 128]
    const __nv_bfloat16* __restrict__ ctx_v, // [DF_SLIDING_WIN, 2, 128]
    __nv_bfloat16* __restrict__ out_bf16,    // [cur_T, 2048]
    const int* __restrict__ d_ctx_len, int ctx_len_imm,
    const int* __restrict__ d_pos_off = nullptr, int pos_off_imm = 0
) {
    int b = blockIdx.x, qh = blockIdx.y, d = threadIdx.x;
    int wid = d >> 5, lane = d & 31, kh = qh >> 3;
    int ctx_len = (d_ctx_len != nullptr) ? d_ctx_len[0] : ctx_len_imm;
    int pos_off = (d_pos_off != nullptr) ? d_pos_off[0] : pos_off_imm;
    int pos = ctx_len + pos_off + b;
    constexpr float SCALE = 0.08838834764831845f;

    __shared__ float sm[4];
    __shared__ float s_q[128];

    // 1. Q norm + full RoPE-128 (using __constant__ inv_freq + sincosf)
    float qv = __bfloat162float(qkv[(size_t)b * 2560 + qh * 128 + d]);
    float sq = qv * qv;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + DF_RMS_EPS);
    __syncthreads();
    s_q[d] = __bfloat162float(__float2bfloat16(qv * sm[0] * __bfloat162float(qn_w[d])));
    __syncthreads();

    int pair = d & 63;
    float ang_q = (float)((double)pos * c_df_rope_inv_freq[pair]);
    float sqn, cq;
    sincosf(ang_q, &sqn, &cq);
    float qr = (d < 64) ? (s_q[d] * cq - s_q[d + 64] * sqn)
                        : (s_q[d] * cq + s_q[d - 64] * sqn);
    __syncthreads();
    s_q[d] = __bfloat162float(__float2bfloat16(qr)) * SCALE;
    __syncthreads();

    // 2. 4-Warp Causal Sliding-Window Attention (causal K pre-normed+RoPE'd in qkv)
    float q0 = s_q[lane * 4 + 0], q1 = s_q[lane * 4 + 1];
    float q2 = s_q[lane * 4 + 2], q3 = s_q[lane * 4 + 3];

    int win_start = max(0, (ctx_len + pos_off + b) - DF_SLIDING_WIN + 1);
    int ctx_cnt   = max(0, ctx_len - win_start);
    int total_kv  = ctx_cnt + (b + 1);

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int idx = wid; idx < total_kv; idx += 4) {
        float k0, k1, k2, k3;
        const __nv_bfloat16* v_ptr;
        if (idx < ctx_cnt) {
            int slot = (win_start + idx) & (DF_SLIDING_WIN - 1);
            size_t off = ((size_t)slot * 2 + kh) * 128;
            uint2 ku = reinterpret_cast<const uint2*>(ctx_k + off)[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
            v_ptr = ctx_v + off;
        } else {
            int tb = idx - ctx_cnt;
            size_t k_off = (size_t)tb * 2560 + 2048 + kh * 128;
            uint2 ku = reinterpret_cast<const uint2*>(qkv + k_off)[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
            v_ptr = qkv + (size_t)tb * 2560 + 2304 + kh * 128;
        }
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, s);

        float nm = fmaxf(m_max, dot);
        float al = (l_sum > 0.0f) ? __expf(m_max - nm) : 0.0f;
        float p  = __expf(dot - nm);

        uint2 vu = reinterpret_cast<const uint2*>(v_ptr)[lane];
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 vf0 = __bfloat1622float2(vp[0]), vf1 = __bfloat1622float2(vp[1]);
        a0 = fmaf(a0, al, p * vf0.x);
        a1 = fmaf(a1, al, p * vf0.y);
        a2 = fmaf(a2, al, p * vf1.x);
        a3 = fmaf(a3, al, p * vf1.y);
        l_sum = fmaf(l_sum, al, p);
        m_max = nm;
    }

    __shared__ float s_m[4], s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
    s_o[wid][lane * 4 + 0] = a0; s_o[wid][lane * 4 + 1] = a1;
    s_o[wid][lane * 4 + 2] = a2; s_o[wid][lane * 4 + 3] = a3;
    __syncthreads();

    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f, go = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = __expf(s_m[w] - gm);
            gl += s_l[w] * fac;
            go += s_o[w][d] * fac;
        }
    }
    out_bf16[((size_t)b * 16 + qh) * 128 + d] = __float2bfloat16((gl > 0.0f) ? (go / gl) : 0.0f);
}

// Fill d_df_x[0] = anchor_emb, d_df_x[1..7] = mask_emb
__global__ void df_fill_input_emb_sm120_kernel(
    const __nv_bfloat16* __restrict__ anchor_emb, // [2048]
    const __nv_bfloat16* __restrict__ mask_emb,   // [2048]
    __nv_bfloat16* __restrict__ df_x              // [8, 2048]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256 threads -> 8 elems each via uint4
    const uint4* src = reinterpret_cast<const uint4*>((b == 0) ? anchor_emb : mask_emb);
    uint4* dst = reinterpret_cast<uint4*>(df_x + (size_t)b * DF_HIDDEN);
    dst[tid] = src[tid];
}

// Stage-1 Top-16 over dense logits[7, VOCAB] -> part_v[7, DF_TOPK_BLOCKS, 16], part_i[...]
// Grid: (DF_TOPK_BLOCKS, 7), Block: (128 = 4 warps)
__global__ void df_logits_topk16_stage1_sm120_kernel(
    const float* __restrict__ logits, // [7, VOCAB]
    float* __restrict__ part_v,       // [7, DF_TOPK_BLOCKS, 16]
    int* __restrict__ part_i,         // [7, DF_TOPK_BLOCKS, 16]
    int vocab
) {
    int blk = blockIdx.x;
    int s   = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    const float* row = logits + (size_t)s * vocab;
    int total_threads = DF_TOPK_BLOCKS * 128;
    int start = blk * 128 + tid;

    // Each thread tracks its local top-2 (with 128 threads/block -> 256 cands -> exact top-16!)
    // Actually let each warp track top-16 in SMEM or each thread track top-4 (very cheap, 8 regs).
    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int   ti[4] = {0, 0, 0, 0};

    for (int i = start; i < vocab; i += total_threads) {
        float v = row[i];
        if (v > tv[3]) {
            tv[3] = v; ti[3] = i;
            if (tv[3] > tv[2]) { float fv=tv[2]; tv[2]=tv[3]; tv[3]=fv; int fi=ti[2]; ti[2]=ti[3]; ti[3]=fi; }
            if (tv[2] > tv[1]) { float fv=tv[1]; tv[1]=tv[2]; tv[2]=fv; int fi=ti[1]; ti[1]=ti[2]; ti[2]=fi; }
            if (tv[1] > tv[0]) { float fv=tv[0]; tv[0]=tv[1]; tv[1]=fv; int fi=ti[0]; ti[0]=ti[1]; ti[1]=fi; }
        }
    }

    __shared__ float sv[128 * 4];
    __shared__ int   si[128 * 4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        sv[tid * 4 + k] = tv[k];
        si[tid * 4 + k] = ti[k];
    }
    __syncthreads();

    // Extract top-16 from 512 elements in SMEM using 128 threads
    __shared__ float rv[128];
    __shared__ int   ri[128];
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int bp = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int pos = tid + j * 128;
            float v = sv[pos];
            if (v > bv) { bv = v; bp = pos; }
        }
        rv[tid] = bv; ri[tid] = bp;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st && rv[tid + st] > rv[tid]) {
                rv[tid] = rv[tid + st];
                ri[tid] = ri[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) {
            int win = ri[0];
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS + blk) * 16 + k;
            part_v[dst] = sv[win];
            part_i[dst] = si[win];
            sv[win] = -1e30f;
        }
        __syncthreads();
    }
}

// Stage-1 Top-16 over zero-copy ActiveVocabTable[active_vocab] -> emits ORIGINAL full vocab IDs
__global__ void df_logits_topk16_pruned_stage1_sm120_kernel(
    const float* __restrict__ logits,       // [7, full_vocab]
    const int32_t* __restrict__ active_ids, // [active_vocab]
    float* __restrict__ part_v,             // [7, DF_TOPK_BLOCKS, 16]
    int* __restrict__ part_i,               // [7, DF_TOPK_BLOCKS, 16]
    int full_vocab,
    int active_vocab
) {
    int s = blockIdx.y;
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = logits + (size_t)s * full_vocab;

    float best_v = -1e30f;
    int best_i = 0;
    int total_threads = DF_TOPK_BLOCKS * blockDim.x;
    int start = b * blockDim.x + tid;
    for (int idx = start; idx < active_vocab; idx += total_threads) {
        int full_id = active_ids[idx];
        float v = row[full_id];
        if (v > best_v) { best_v = v; best_i = full_id; }
    }
    __shared__ float sv[128];
    __shared__ int si[128];
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    if (tid == 0) {
        float* ov = part_v + ((size_t)s * DF_TOPK_BLOCKS + b) * 16;
        int* oi = part_i + ((size_t)s * DF_TOPK_BLOCKS + b) * 16;
        for (int k = 0; k < 16; ++k) {
            float mv = -1e30f;
            int mi = -1;
            int mj = -1;
            for (int j = 0; j < 128; ++j) {
                if (sv[j] > mv) { mv = sv[j]; mi = si[j]; mj = j; }
            }
            ov[k] = mv;
            oi[k] = (mi >= 0) ? mi : 0;
            if (mj >= 0) sv[mj] = -1e30f;
        }
    }
}

// Stage-2 Top-16 across DF_TOPK_BLOCKS blocks
// Grid: (7), Block: (128)
__global__ void df_logits_topk16_stage2_sm120_kernel(
    const float* __restrict__ part_v, // [7, DF_TOPK_BLOCKS * 16]
    const int* __restrict__ part_i,   // [7, DF_TOPK_BLOCKS * 16]
    float* __restrict__ out_v,        // [7, 16]
    int64_t* __restrict__ out_i       // [7, 16]
) {
    int s = blockIdx.x, tid = threadIdx.x;
    constexpr int N_TOT = DF_TOPK_BLOCKS * 16;
    const float* pv = part_v + (size_t)s * N_TOT;
    const int*   pi = part_i + (size_t)s * N_TOT;

    __shared__ int picked[16];
    __shared__ float rv[128];
    __shared__ int   ri[128];

    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int bp = -1;
        for (int i = tid; i < N_TOT; i += 128) {
            float v = pv[i];
            if (v > bv) {
                bool used = false;
                for (int p = 0; p < k; ++p) if (picked[p] == i) { used = true; break; }
                if (!used) { bv = v; bp = i; }
            }
        }
        rv[tid] = bv; ri[tid] = bp;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st && rv[tid + st] > rv[tid]) {
                rv[tid] = rv[tid + st];
                ri[tid] = ri[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) {
            int win = ri[0];
            picked[k] = win;
            out_v[s * 16 + k] = (win >= 0) ? pv[win] : -1e30f;
            out_i[s * 16 + k] = (win >= 0) ? (int64_t)pi[win] : 0;
        }
        __syncthreads();
    }
}

// Wave 15A: Init Top-16 buffers for fused L2-hot tile Top-16 (zero d_logits VRAM traffic!)
__global__ void df_topk16_init_sm120_kernel(
    float* __restrict__ top_v,
    int64_t* __restrict__ top_i,
    int T
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * 16) {
        top_v[idx] = -1e30f;
        top_i[idx] = 0;
    }
}

// Wave 15A: Exact Fused L2-hot Tile Top-16 Update directly from cuBLAS [cm, T] tile!
// Warp-ballot compacted SMEM atomics + warp-shuffle reduction + exact lower-index-wins tie-break.
// Grid: (T), Block: (256)
__global__ void df_logits_tile_topk16_update_sm120_kernel(
    const float* __restrict__ d_tile, // [cm, T] col-major (token s contiguous at s*cm)
    const int* __restrict__ d_rows,   // [cm] vocab row IDs
    int cm,
    float* __restrict__ top_v,        // [T, 16] sorted descending
    int64_t* __restrict__ top_i       // [T, 16]
) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* col = d_tile + (size_t)s * cm;

    __shared__ float   s_top_v[16];
    __shared__ int64_t s_top_i[16];
    __shared__ float   s_cand_v[2048];
    __shared__ int     s_cand_i[2048];
    __shared__ int     s_cnt;
    __shared__ int     s_done;
    __shared__ float   s_wv[8];
    __shared__ int     s_wi[8];
    __shared__ int     s_wp[8];

    if (tid < 16) {
        s_top_v[tid] = top_v[s * 16 + tid];
        s_top_i[tid] = top_i[s * 16 + tid];
    }
    __syncthreads();

    for (int base = 0; base < cm; base += 2048) {
        int c_len = (cm - base < 2048) ? (cm - base) : 2048;
        int c_len_pad = (c_len + 255) & ~255;
        if (tid == 0) s_cnt = 0;
        __syncthreads();

        float thresh = s_top_v[15];
        for (int r = tid; r < c_len_pad; r += 256) {
            float v = (r < c_len) ? col[base + r] : -1e30f;
            bool pass = (r < c_len) && (v > thresh || (v == thresh && thresh > -1e29f));
            uint32_t mask = __ballot_sync(0xffffffffu, pass);
            if (mask) {
                int warp_base = 0;
                if (lane == 0) warp_base = atomicAdd(&s_cnt, __popc(mask));
                warp_base = __shfl_sync(0xffffffffu, warp_base, 0);
                if (pass) {
                    int p = warp_base + __popc(mask & ((1u << lane) - 1u));
                    s_cand_v[p] = v;
                    s_cand_i[p] = d_rows[base + r];
                }
            }
        }
        __syncthreads();

        int cnt = s_cnt;
        if (cnt > 0) {
            if (cnt <= 32) {
                if (tid == 0) {
                    for (int j = 0; j < cnt; ++j) {
                        float v = s_cand_v[j];
                        int64_t id = (int64_t)s_cand_i[j];
                        if (v > s_top_v[15] || (v == s_top_v[15] && id < s_top_i[15])) {
                            int k = 15;
                            while (k > 0 && (v > s_top_v[k - 1] || (v == s_top_v[k - 1] && id < s_top_i[k - 1]))) {
                                s_top_v[k] = s_top_v[k - 1];
                                s_top_i[k] = s_top_i[k - 1];
                                --k;
                            }
                            s_top_v[k] = v;
                            s_top_i[k] = id;
                        }
                    }
                }
                __syncthreads();
            } else {
                if (tid == 0) s_done = 0;
                int n_pass = (cnt < 16) ? cnt : 16;
                for (int p = 0; p < n_pass; ++p) {
                    float bv = -1e30f;
                    int bi = 0x7fffffff;
                    int bp = -1;
                    for (int j = tid; j < cnt; j += 256) {
                        float v = s_cand_v[j];
                        int id = s_cand_i[j];
                        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; bp = j; }
                    }
                    #pragma unroll
                    for (int st = 16; st > 0; st >>= 1) {
                        float ov = __shfl_down_sync(0xffffffffu, bv, st);
                        int oi = __shfl_down_sync(0xffffffffu, bi, st);
                        int op = __shfl_down_sync(0xffffffffu, bp, st);
                        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
                    }
                    if (lane == 0) {
                        s_wv[wid] = bv;
                        s_wi[wid] = bi;
                        s_wp[wid] = bp;
                    }
                    __syncthreads();
                    if (wid == 0) {
                        float wv = (lane < 8) ? s_wv[lane] : -1e30f;
                        int wi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
                        int wp = (lane < 8) ? s_wp[lane] : -1;
                        #pragma unroll
                        for (int st = 4; st > 0; st >>= 1) {
                            float ov = __shfl_down_sync(0xffffffffu, wv, st);
                            int oi = __shfl_down_sync(0xffffffffu, wi, st);
                            int op = __shfl_down_sync(0xffffffffu, wp, st);
                            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; wp = op; }
                        }
                        if (lane == 0) {
                            if (wp >= 0 && (wv > s_top_v[15] || (wv == s_top_v[15] && (int64_t)wi < s_top_i[15]))) {
                                int64_t wid_tok = (int64_t)wi;
                                int k = 15;
                                while (k > 0 && (wv > s_top_v[k - 1] || (wv == s_top_v[k - 1] && wid_tok < s_top_i[k - 1]))) {
                                    s_top_v[k] = s_top_v[k - 1];
                                    s_top_i[k] = s_top_i[k - 1];
                                    --k;
                                }
                                s_top_v[k] = wv;
                                s_top_i[k] = wid_tok;
                                s_cand_v[wp] = -1e30f;
                                s_cand_i[wp] = 0x7fffffff;
                            } else {
                                s_done = 1;
                            }
                        }
                    }
                    __syncthreads();
                    if (s_done) break;
                }
            }
        }
    }

    if (tid < 16) {
        top_v[s * 16 + tid] = s_top_v[tid];
        top_i[s * 16 + tid] = s_top_i[tid];
    }
}

// 16-Warp Parallel DFlash2 CandidateSelector Greedy Walk (pred_cb & succ_cb in 0-VRAM UVA host RAM!)
// Grid: (1), Block: (512)
__global__ void df_selector_greedy_sm120_kernel(
    const int64_t* __restrict__ anchor_tok_ptr, // [1]
    const int64_t* __restrict__ cand_ids,       // [7, 16]
    const float* __restrict__ unary_logits,     // [7, 16]
    const __nv_bfloat16* __restrict__ h_proj,   // [7, 256]
    const __nv_bfloat16* __restrict__ pred_cb,  // [248320, 256] (UVA pinned host)
    const __nv_bfloat16* __restrict__ succ_cb,  // [248320, 256] (UVA pinned host)
    int64_t* __restrict__ out_block,            // [8] = [anchor, d1..d7]
    int n_draft = 7
) {
    int tid = threadIdx.x, c = tid >> 5, lane = tid & 31;
    __shared__ int64_t s_cur;
    __shared__ float s_sc[16];
    alignas(16) __shared__ float s_ph[256];

    if (tid == 0) { s_cur = anchor_tok_ptr[0]; out_block[0] = s_cur; }
    __syncthreads();

    for (int s = 0; s < n_draft; ++s) {
        int64_t pid = s_cur;
        if (tid < 256) {
            s_ph[tid] = __bfloat162float(pred_cb[(size_t)pid * 256 + tid])
                      * __bfloat162float(h_proj[(size_t)s * 256 + tid]);
        }
        __syncthreads();

        int64_t cid = cand_ids[s * 16 + c];
        uint4 kv = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * 256)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
        float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 k2 = __bfloat1622float2(kp[2]), k3 = __bfloat1622float2(kp[3]);
        float dot = fmaf(ph0.x, k0.x, fmaf(ph0.y, k0.y, fmaf(ph0.z, k1.x, fmaf(ph0.w, k1.y,
                    fmaf(ph1.x, k2.x, fmaf(ph1.y, k2.y, fmaf(ph1.z, k3.x, ph1.w * k3.y)))))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        if (lane == 0) s_sc[c] = unary_logits[s * 16 + c] + dot;
        __syncthreads();

        if (tid == 0) {
            int best_c = 0; float best_sc = s_sc[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) if (s_sc[k] > best_sc) { best_sc = s_sc[k]; best_c = k; }
            s_cur = cand_ids[s * 16 + best_c];
            out_block[1 + s] = s_cur;
        }
        __syncthreads();
    }
}

// ============================================================================
// DFlash2SM120 State & Runner
// ============================================================================
struct DFlash2LayerGPU {
    __nv_bfloat16* in_norm = nullptr;    // [2048]
    __nv_bfloat16* post_norm = nullptr;  // [2048]
    __nv_bfloat16* q_norm = nullptr;     // [128]
    __nv_bfloat16* k_norm = nullptr;     // [128]
    __nv_bfloat16* aconv_base = nullptr; // [2, 2, 2048]
    __nv_bfloat16* aconv_proj = nullptr; // [512, 2048]
    __nv_bfloat16* mconv_base = nullptr; // [2, 2, 2048]
    __nv_bfloat16* mconv_proj = nullptr; // [512, 2048]
    uint8_t* qkv = nullptr;              // Q4_0 [2560, 2048]
    uint8_t* o = nullptr;                // Q4_0 [2048, 2048]
    uint8_t* gu = nullptr;               // Q4_0 [12288, 2048]
    uint8_t* dn = nullptr;               // Q4_0 [2048, 6144]
};

struct DFlash2SM120 {
    bool enabled = false;
    int ctx_len = 0;

    // Weights in GPU VRAM (~159 MiB)
    uint8_t* d_fc = nullptr;              // Q4_0 [2048, 10240]
    __nv_bfloat16* d_hnorm = nullptr;     // [2048]
    __nv_bfloat16* d_norm = nullptr;      // [2048]
    __nv_bfloat16* d_sel_hproj = nullptr; // [256, 2048]
    DFlash2LayerGPU layers[DF_NUM_LAYERS];

    // 0-VRAM UVA Pinned Host Codebooks
    __nv_bfloat16* h_pred_cb = nullptr;
    __nv_bfloat16* h_succ_cb = nullptr;
    __nv_bfloat16* d_pred_cb = nullptr;
    __nv_bfloat16* d_succ_cb = nullptr;

    // Mask token embedding [2048] + Anchor embedding [2048]
    __nv_bfloat16* d_mask_emb = nullptr;
    __nv_bfloat16* d_anchor_emb = nullptr;

    // Sliding-Window KV Cache (~10 MiB total: 5 * 2 * 2048 * 2 * 128 * 2 B)
    __nv_bfloat16* d_k_cache[DF_NUM_LAYERS] = {};
    __nv_bfloat16* d_v_cache[DF_NUM_LAYERS] = {};

    // Tap & Scratch Buffers
    __nv_bfloat16* d_taps = nullptr;     // [128, 10240] (~2.5 MiB)
    __nv_bfloat16* d_ctx_h = nullptr;    // [128, 2048]
    __nv_bfloat16* d_ctx_kv = nullptr;   // [128, 512]
    __nv_bfloat16* d_x = nullptr;        // [8, 2048]
    __nv_bfloat16* d_xn = nullptr;       // [8, 2048]
    __nv_bfloat16* d_coeffs = nullptr;   // [8, 512]
    __nv_bfloat16* d_c1 = nullptr;       // [8, 2048]
    __nv_bfloat16* d_qkv = nullptr;      // [8, 2560]
    __nv_bfloat16* d_attn = nullptr;     // [8, 2048]
    __nv_bfloat16* d_o = nullptr;        // [8, 2048]
    __nv_bfloat16* d_gu = nullptr;       // [8, 12288]
    __nv_bfloat16* d_mid = nullptr;      // [8, 6144]
    __nv_bfloat16* d_dn = nullptr;       // [8, 2048]
    __nv_bfloat16* d_hproj = nullptr;    // [7, 256]

    // Top-16 & Selector Scratch
    float* d_part_v = nullptr;           // [7, DF_TOPK_BLOCKS, 16]
    int*   d_part_i = nullptr;           // [7, DF_TOPK_BLOCKS, 16]
    float* d_top16_v = nullptr;          // [7, 16]
    int64_t* d_top16_i = nullptr;        // [7, 16]
    int64_t* d_anchor_tok = nullptr;     // [1]
    int64_t* d_out_block = nullptr;      // [8]
    int* d_ctx_len = nullptr;            // [1]
    int* d_pos_off = nullptr;            // [1] (Wave 15A: RoPE offset for chained/fused hops)

    // Pinned host staging
    int64_t* h_anchor_tok_pin = nullptr;
    int64_t* h_out_block_pin = nullptr;
    int* h_ctx_len_pin = nullptr;
    int* h_pos_off_pin = nullptr;
    uint16_t* h_anchor_emb_pin = nullptr;

    static void* alloc_copy_gpu(const void* src, size_t nbytes) {
        void* p = nullptr;
        cudaError_t e = lamq_cuda_malloc(&p, nbytes, AllocCat::VRAM_DFLASH);
        if (e != cudaSuccess) { fprintf(stderr, "[DFlash2] cudaMalloc(%zu) failed: %s\n", nbytes, cudaGetErrorString(e)); exit(1); }
        if (src && nbytes > 0) cudaMemcpy(p, src, nbytes, cudaMemcpyHostToDevice);
        return p;
    }

    static void* alloc_zero_gpu(size_t nbytes) {
        void* p = nullptr;
        cudaError_t e = lamq_cuda_malloc(&p, nbytes, AllocCat::VRAM_DFLASH);
        if (e != cudaSuccess) { fprintf(stderr, "[DFlash2] cudaMalloc(%zu) failed: %s\n", nbytes, cudaGetErrorString(e)); exit(1); }
        cudaMemset(p, 0, nbytes);
        return p;
    }

    void load(const std::string& path, const uint16_t* mask_emb_bf16) {
        df_init_rope_constants();
        Q4IQReader r;
        r.open(path);

        auto up_gpu = [&](const std::string& nm) -> void* {
            const auto& ti = r.get(nm);
            return alloc_copy_gpu(r.ptr(nm), (size_t)ti.nbytes);
        };

        d_fc        = (uint8_t*)up_gpu("fc");
        d_hnorm     = (__nv_bfloat16*)up_gpu("hidden_norm");
        d_norm      = (__nv_bfloat16*)up_gpu("norm");
        d_sel_hproj = (__nv_bfloat16*)up_gpu("sel.hproj");

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            std::string p = "D" + std::to_string(l) + ".";
            auto& L = layers[l];
            L.in_norm    = (__nv_bfloat16*)up_gpu(p + "in_norm");
            L.post_norm  = (__nv_bfloat16*)up_gpu(p + "post_norm");
            L.q_norm     = (__nv_bfloat16*)up_gpu(p + "q_norm");
            L.k_norm     = (__nv_bfloat16*)up_gpu(p + "k_norm");
            L.aconv_base = (__nv_bfloat16*)up_gpu(p + "aconv.base");
            L.aconv_proj = (__nv_bfloat16*)up_gpu(p + "aconv.proj");
            L.mconv_base = (__nv_bfloat16*)up_gpu(p + "mconv.base");
            L.mconv_proj = (__nv_bfloat16*)up_gpu(p + "mconv.proj");
            L.qkv        = (uint8_t*)up_gpu(p + "qkv");
            L.o          = (uint8_t*)up_gpu(p + "o");
            L.gu         = (uint8_t*)up_gpu(p + "gu");
            L.dn         = (uint8_t*)up_gpu(p + "dn");

            d_k_cache[l] = (__nv_bfloat16*)alloc_zero_gpu((size_t)DF_SLIDING_WIN * DF_KV_HEADS * DF_HEAD_DIM * 2);
            d_v_cache[l] = (__nv_bfloat16*)alloc_zero_gpu((size_t)DF_SLIDING_WIN * DF_KV_HEADS * DF_HEAD_DIM * 2);
        }

        // 0-VRAM UVA Pinned Host Codebooks
        {
            const auto& tp = r.get("sel.pred_cb");
            const auto& ts = r.get("sel.succ_cb");
            lamq_cuda_host_alloc((void**)&h_pred_cb, (size_t)tp.nbytes, cudaHostAllocMapped, AllocCat::HOST_DFLASH);
            lamq_cuda_host_alloc((void**)&h_succ_cb, (size_t)ts.nbytes, cudaHostAllocMapped, AllocCat::HOST_DFLASH);
            std::memcpy(h_pred_cb, r.ptr("sel.pred_cb"), (size_t)tp.nbytes);
            std::memcpy(h_succ_cb, r.ptr("sel.succ_cb"), (size_t)ts.nbytes);
            cudaHostGetDevicePointer(&d_pred_cb, h_pred_cb, 0);
            cudaHostGetDevicePointer(&d_succ_cb, h_succ_cb, 0);
        }

        d_mask_emb   = (__nv_bfloat16*)alloc_copy_gpu(mask_emb_bf16, DF_HIDDEN * 2);
        d_anchor_emb = (__nv_bfloat16*)alloc_zero_gpu(DF_HIDDEN * 2);

        // Scratch
        d_taps      = (__nv_bfloat16*)alloc_zero_gpu((size_t)128 * 5 * DF_HIDDEN * 2);
        d_ctx_h     = (__nv_bfloat16*)alloc_zero_gpu((size_t)128 * DF_HIDDEN * 2);
        d_ctx_kv = (__nv_bfloat16*)alloc_zero_gpu((size_t)128 * 512 * 2);
        d_x      = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * DF_HIDDEN * 2);
        d_xn     = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * DF_HIDDEN * 2);
        d_coeffs = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * 512 * 2);
        d_c1     = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * DF_HIDDEN * 2);
        d_qkv    = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * 2560 * 2);
        d_attn   = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * DF_HIDDEN * 2);
        d_o      = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * DF_HIDDEN * 2);
        d_gu     = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * 2 * DF_INTER * 2);
        d_mid    = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * DF_INTER * 2);
        d_dn     = (__nv_bfloat16*)alloc_zero_gpu((size_t)8 * DF_HIDDEN * 2);
        d_hproj  = (__nv_bfloat16*)alloc_zero_gpu((size_t)7 * DF_SEL_RANK * 2);

        d_part_v     = (float*)alloc_zero_gpu((size_t)7 * DF_TOPK_BLOCKS * 16 * 4);
        d_part_i     = (int*)alloc_zero_gpu((size_t)7 * DF_TOPK_BLOCKS * 16 * 4);
        d_top16_v    = (float*)alloc_zero_gpu((size_t)7 * 16 * 4);
        d_top16_i    = (int64_t*)alloc_zero_gpu((size_t)7 * 16 * 8);
        d_anchor_tok = (int64_t*)alloc_zero_gpu(8);
        d_out_block  = (int64_t*)alloc_zero_gpu(8 * 8);
        d_ctx_len    = (int*)alloc_zero_gpu(4);
        d_pos_off    = (int*)alloc_zero_gpu(4);

        lamq_cuda_host_alloc((void**)&h_anchor_tok_pin, 8, cudaHostAllocDefault, AllocCat::HOST_DFLASH);
        lamq_cuda_host_alloc((void**)&h_out_block_pin, 8 * 8, cudaHostAllocDefault, AllocCat::HOST_DFLASH);
        lamq_cuda_host_alloc((void**)&h_ctx_len_pin, 4, cudaHostAllocDefault, AllocCat::HOST_DFLASH);
        lamq_cuda_host_alloc((void**)&h_pos_off_pin, 4, cudaHostAllocDefault, AllocCat::HOST_DFLASH);
        lamq_cuda_host_alloc((void**)&h_anchor_emb_pin, (size_t)DF_HIDDEN * 2, cudaHostAllocDefault, AllocCat::HOST_DFLASH);
        *h_pos_off_pin = 0;

        enabled = true;
        ctx_len = 0;
        fprintf(stderr, "[DFlash2] Loaded %s (5L Q4_0 + 0-VRAM UVA codebooks)\n", path.c_str());
    }

    void reset(cudaStream_t stream) {
        if (!enabled) return;
        ctx_len = 0;
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            cudaMemsetAsync(d_k_cache[l], 0, (size_t)DF_SLIDING_WIN * DF_KV_HEADS * DF_HEAD_DIM * 2, stream);
            cudaMemsetAsync(d_v_cache[l], 0, (size_t)DF_SLIDING_WIN * DF_KV_HEADS * DF_HEAD_DIM * 2, stream);
        }
    }

    // Commit n_tok target tap vectors [taps_off .. taps_off + n_tok) into DFlash2 KV cache
    // Handles arbitrary n_tok (processes in chunks of <= 16 during prefill; 1..16 during decode!)
    void commit_ctx(int n_tok, const int* d_base_pos, int base_pos_imm, cudaStream_t stream, int taps_off = 0) {
        if (!enabled || n_tok <= 0) return;
        for (int off = 0; off < n_tok; off += 16) {
            int cur = (n_tok - off < 16) ? (n_tok - off) : 16;
            const __nv_bfloat16* tp = d_taps + (size_t)(taps_off + off) * (5 * DF_HIDDEN);
            if (cur <= 4) {
                df_q4_0_gemm_bf16_sm120_kernel<4, 360><<<(DF_HIDDEN + 3) / 4, 128, 0, stream>>>(
                    d_fc, tp, d_ctx_h, DF_HIDDEN, 5 * DF_HIDDEN, cur, 0);
            } else if (cur <= 8) {
                df_q4_0_gemm_bf16_sm120_kernel<8, 360><<<(DF_HIDDEN + 3) / 4, 128, 0, stream>>>(
                    d_fc, tp, d_ctx_h, DF_HIDDEN, 5 * DF_HIDDEN, cur, 0);
            } else {
                df_q4_0_gemm_bf16_sm120_kernel<16, 360><<<(DF_HIDDEN + 3) / 4, 128, 0, stream>>>(
                    d_fc, tp, d_ctx_h, DF_HIDDEN, 5 * DF_HIDDEN, cur, 0);
            }
            df_plain_rmsnorm_sm120_kernel<<<cur, 256, 0, stream>>>(d_ctx_h, d_hnorm, d_ctx_h);
            for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                if (cur <= 4) {
                    df_q4_0_gemm_bf16_sm120_kernel<4, 72><<<(512 + 3) / 4, 128, 0, stream>>>(
                        layers[l].qkv, d_ctx_h, d_ctx_kv, 512, DF_HIDDEN, cur, 2048);
                } else if (cur <= 8) {
                    df_q4_0_gemm_bf16_sm120_kernel<8, 72><<<(512 + 3) / 4, 128, 0, stream>>>(
                        layers[l].qkv, d_ctx_h, d_ctx_kv, 512, DF_HIDDEN, cur, 2048);
                } else {
                    df_q4_0_gemm_bf16_sm120_kernel<16, 72><<<(512 + 3) / 4, 128, 0, stream>>>(
                        layers[l].qkv, d_ctx_h, d_ctx_kv, 512, DF_HIDDEN, cur, 2048);
                }
                df_store_ctx_kv_sm120_kernel<<<dim3(cur, 2), 128, 0, stream>>>(
                    d_ctx_kv, layers[l].k_norm, d_k_cache[l], d_v_cache[l],
                    d_base_pos, base_pos_imm + off);
            }
        }
        if (d_base_pos == nullptr) ctx_len = base_pos_imm + n_tok;
    }

    // Wave 18: Streaming BF16 Tensor Core tap accumulation during prefill (eliminates MAX_CHUNK=128 clamp!)
    // Projects d_h_slice[n_tap, 2048] @ d_fc_slice[tap_idx]^T into d_ctx_h_f32[n_tap, 2048] (n_tap <= DF_SLIDING_WIN)
    void accumulate_tap_tc(cublasHandle_t cublas, const __nv_bfloat16* d_h_slice, int n_tap, int tap_idx,
                           float* d_ctx_h_f32, __nv_bfloat16* d_w_dequant, cudaStream_t stream) {
        if (!enabled || n_tap <= 0) return;
        const int nb_total = (5 * DF_HIDDEN) / 32; // 320
        const int nb_slice = DF_HIDDEN / 32;       // 64
        const int total_blks = DF_HIDDEN * nb_slice;
        const int grid = (total_blks * 16 + 255) / 256;
        df_dequant_q4_0_slice_bf16_sm120_kernel<<<grid, 256, 0, stream>>>(
            d_fc, d_w_dequant, DF_HIDDEN, 0, nb_total, tap_idx * nb_slice, nb_slice);
        float alpha = 1.0f;
        float beta = (tap_idx == 0) ? 0.0f : 1.0f;
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            DF_HIDDEN, n_tap, DF_HIDDEN,
            &alpha,
            d_w_dequant, CUDA_R_16BF, DF_HIDDEN,
            d_h_slice, CUDA_R_16BF, DF_HIDDEN,
            &beta,
            d_ctx_h_f32, CUDA_R_32F, DF_HIDDEN,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    // Wave 18: Batched BF16 Tensor Core DFlash2 KV prefill commit from accumulated d_ctx_h_f32[n_tap, 2048]
    // Reuses d_ctx_h_bf16_scratch[n_tap, 2048] and d_w_dequant (32 MiB: 2 MiB W + 2 MiB KV = 4 MiB) with 0 extra VRAM!
    void commit_ctx_from_f32_tc(cublasHandle_t cublas, int n_tap, int base_pos_imm,
                                const float* d_ctx_h_f32, __nv_bfloat16* d_ctx_h_bf16_scratch, __nv_bfloat16* d_w_dequant,
                                cudaStream_t stream) {
        if (!enabled || n_tap <= 0) return;
        df_plain_rmsnorm_f32_to_bf16_sm120_kernel<<<n_tap, 256, 0, stream>>>(
            d_ctx_h_f32, d_hnorm, d_ctx_h_bf16_scratch);
        __nv_bfloat16* d_ctx_kv_scratch = d_w_dequant + (size_t)512 * DF_HIDDEN; // offset 2 MiB inside 32 MiB d_w_dequant
        const int nb_kv = DF_HIDDEN / 32; // 64
        const int grid_kv = (512 * nb_kv * 16 + 255) / 256;
        float alpha = 1.0f, beta = 0.0f;
        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            df_dequant_q4_0_slice_bf16_sm120_kernel<<<grid_kv, 256, 0, stream>>>(
                layers[l].qkv, d_w_dequant, 512, 2048, nb_kv, 0, nb_kv);
            cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                512, n_tap, DF_HIDDEN,
                &alpha,
                d_w_dequant, CUDA_R_16BF, DF_HIDDEN,
                d_ctx_h_bf16_scratch, CUDA_R_16BF, DF_HIDDEN,
                &beta,
                d_ctx_kv_scratch, CUDA_R_16BF, 512,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            df_store_ctx_kv_sm120_kernel<<<dim3(n_tap, 2), 128, 0, stream>>>(
                d_ctx_kv_scratch, layers[l].k_norm, d_k_cache[l], d_v_cache[l],
                nullptr, base_pos_imm);
        }
        ctx_len = base_pos_imm + n_tap;
    }

    // Run 5-layer DFlash2 transformer on [anchor_emb, mask_emb x (cur_T - 1)] -> normalized hidden d_xn[cur_T, 2048]
    // Supports optional RoPE pos_offset (d_pos_off_ptr) for 2-hop chained / fused suffix+DFlash2!
    template <int MAX_T>
    void run_transformer_impl(const int* d_ctx_len_ptr, int ctx_len_imm, cudaStream_t stream,
                              const int* d_pos_off_ptr, int pos_off_imm, int cur_T) {
        df_fill_input_emb_sm120_kernel<<<cur_T, 256, 0, stream>>>(d_anchor_emb, d_mask_emb, d_x);
        df_plain_rmsnorm_sm120_kernel<<<cur_T, 256, 0, stream>>>(d_x, layers[0].in_norm, d_xn);

        for (int l = 0; l < DF_NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            // Pre-Attn dynamic conv
            lamq_bf16_gemm_t_sm120_kernel<__nv_bfloat16, MAX_T><<<(512 + 3) / 4, 128, 0, stream>>>(
                d_xn, L.aconv_proj, d_coeffs, 512, DF_HIDDEN, cur_T, nullptr, 512);
            df_grouped_conv_sm120_kernel<<<cur_T, 256, 0, stream>>>(d_xn, d_coeffs, L.aconv_base, d_c1, 0);

            // QKV -> Hoisted K RMSNorm+RoPE -> Causal Sliding-Window GQA -> O (SMEM_U4=72 for N=2048 -> 3x occupancy!)
            df_q4_0_gemm_bf16_sm120_kernel<MAX_T, 72><<<(2560 + 3) / 4, 128, 0, stream>>>(
                L.qkv, d_c1, d_qkv, 2560, DF_HIDDEN, cur_T, 0);
            df_k_norm_rope_sm120_kernel<<<dim3(cur_T, DF_KV_HEADS), 128, 0, stream>>>(
                d_qkv, L.k_norm, d_ctx_len_ptr, ctx_len_imm, d_pos_off_ptr, pos_off_imm);
            df_attn_sm120_kernel<<<dim3(cur_T, DF_Q_HEADS), 128, 0, stream>>>(
                d_qkv, L.q_norm, L.k_norm, d_k_cache[l], d_v_cache[l], d_attn,
                d_ctx_len_ptr, ctx_len_imm, d_pos_off_ptr, pos_off_imm);
            df_q4_0_gemm_bf16_sm120_kernel<MAX_T, 72><<<(DF_HIDDEN + 3) / 4, 128, 0, stream>>>(
                L.o, d_attn, d_o, DF_HIDDEN, DF_HIDDEN, cur_T, 0);

            // Post-Attn dynamic conv + Residual Add + RMSNorm
            df_grouped_conv_sm120_kernel<<<cur_T, 256, 0, stream>>>(d_o, d_coeffs, L.aconv_base, d_c1, 1);
            df_add_rmsnorm_sm120_kernel<<<cur_T, 256, 0, stream>>>(d_c1, d_x, L.post_norm, d_xn);

            // Pre-MLP dynamic conv
            lamq_bf16_gemm_t_sm120_kernel<__nv_bfloat16, MAX_T><<<(512 + 3) / 4, 128, 0, stream>>>(
                d_xn, L.mconv_proj, d_coeffs, 512, DF_HIDDEN, cur_T, nullptr, 512);
            df_grouped_conv_sm120_kernel<<<cur_T, 256, 0, stream>>>(d_xn, d_coeffs, L.mconv_base, d_c1, 0);

            // Gate+Up -> SwiGLU -> Down (SMEM_U4=72 for N=2048, 216 for N=6144!)
            df_q4_0_gemm_bf16_sm120_kernel<MAX_T, 72><<<(2 * DF_INTER + 3) / 4, 128, 0, stream>>>(
                L.gu, d_c1, d_gu, 2 * DF_INTER, DF_HIDDEN, cur_T, 0);
            df_swiglu_6144_sm120_kernel<<<(cur_T * DF_INTER + 255) / 256, 256, 0, stream>>>(d_gu, d_mid, cur_T);
            df_q4_0_gemm_bf16_sm120_kernel<MAX_T, 216><<<(DF_HIDDEN + 3) / 4, 128, 0, stream>>>(
                L.dn, d_mid, d_dn, DF_HIDDEN, DF_INTER, cur_T, 0);

            // Post-MLP dynamic conv + Residual Add + Next Norm
            df_grouped_conv_sm120_kernel<<<cur_T, 256, 0, stream>>>(d_dn, d_coeffs, L.mconv_base, d_c1, 1);
            const __nv_bfloat16* next_n = (l + 1 < DF_NUM_LAYERS) ? layers[l + 1].in_norm : d_norm;
            df_add_rmsnorm_sm120_kernel<<<cur_T, 256, 0, stream>>>(d_c1, d_x, next_n, d_xn);
        }
    }

    void run_transformer(const int* d_ctx_len_ptr, int ctx_len_imm, cudaStream_t stream,
                         const int* d_pos_off_ptr = nullptr, int pos_off_imm = 0,
                         int cur_T = DF_BLOCK_SIZE) {
        if (cur_T < 1) cur_T = 1;
        if (cur_T > DF_BLOCK_SIZE) cur_T = DF_BLOCK_SIZE;
        if (cur_T <= 4) {
            run_transformer_impl<4>(d_ctx_len_ptr, ctx_len_imm, stream, d_pos_off_ptr, pos_off_imm, cur_T);
        } else if (cur_T == 5) {
            run_transformer_impl<5>(d_ctx_len_ptr, ctx_len_imm, stream, d_pos_off_ptr, pos_off_imm, cur_T);
        } else {
            run_transformer_impl<DF_BLOCK_SIZE>(d_ctx_len_ptr, ctx_len_imm, stream, d_pos_off_ptr, pos_off_imm, cur_T);
        }
    }

    bw_contract::ActiveVocabTable active_vocab;
    int32_t* d_active_vocab_ids = nullptr;
    int d_active_vocab_cap = 0;

    void init_active_vocab(int full_vocab) {
        int base_v = bw_contract::dflash_pruned_vocab_from_env();
        int prompt_v = bw_contract::dflash_prompt_tokens_from_env();
        if (base_v <= 0 || base_v >= full_vocab) return;
        active_vocab.init(full_vocab, base_v, prompt_v);
        int max_cap = base_v + prompt_v;
        if (!d_active_vocab_ids || d_active_vocab_cap < max_cap) {
            if (d_active_vocab_ids) cudaFree(d_active_vocab_ids);
            CUDA_CHECK(cudaMalloc(&d_active_vocab_ids, (size_t)max_cap * sizeof(int32_t)));
            d_active_vocab_cap = max_cap;
        }
        CUDA_CHECK(cudaMemcpy(d_active_vocab_ids, active_vocab.active_ids().data(),
                              (size_t)active_vocab.active_count() * sizeof(int32_t),
                              cudaMemcpyHostToDevice));
    }

    template <typename IntT>
    void update_active_vocab_from_prompt(const IntT* toks, int n_tok, cudaStream_t stream) {
        if (!active_vocab.enabled() || !d_active_vocab_ids) return;
        active_vocab.inject_prompt_tokens(toks, n_tok);
        CUDA_CHECK(cudaMemcpyAsync(d_active_vocab_ids, active_vocab.active_ids().data(),
                                   (size_t)active_vocab.active_count() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
    }

    // Finish draft: Top-16 from target logits[7, VOCAB] + hproj + Selector -> d_out_block[8]
    void finish_draft(const float* d_logits_7, int vocab, cudaStream_t stream, int n_draft = 7) {
        if (active_vocab.enabled() && d_active_vocab_ids != nullptr && active_vocab.active_count() > 0) {
            df_logits_topk16_pruned_stage1_sm120_kernel<<<dim3(DF_TOPK_BLOCKS, n_draft), 128, 0, stream>>>(
                d_logits_7, d_active_vocab_ids, d_part_v, d_part_i, vocab, active_vocab.active_count());
        } else {
            df_logits_topk16_stage1_sm120_kernel<<<dim3(DF_TOPK_BLOCKS, n_draft), 128, 0, stream>>>(
                d_logits_7, d_part_v, d_part_i, vocab);
        }
        df_logits_topk16_stage2_sm120_kernel<<<n_draft, 128, 0, stream>>>(
            d_part_v, d_part_i, d_top16_v, d_top16_i);
        finish_draft_from_top16(n_draft, stream);
    }

    // Wave 15A: Finish draft directly from L2-hot fused tile Top-16 (zero d_logits traffic!)
    void finish_draft_from_top16(int n_draft, cudaStream_t stream) {
        if (n_draft <= 4) {
            lamq_bf16_gemm_t_sm120_kernel<__nv_bfloat16, 4><<<(DF_SEL_RANK + 3) / 4, 128, 0, stream>>>(
                d_xn + DF_HIDDEN, d_sel_hproj, d_hproj, DF_SEL_RANK, DF_HIDDEN, n_draft, nullptr, DF_SEL_RANK);
        } else {
            lamq_bf16_gemm_t_sm120_kernel<__nv_bfloat16, 8><<<(DF_SEL_RANK + 3) / 4, 128, 0, stream>>>(
                d_xn + DF_HIDDEN, d_sel_hproj, d_hproj, DF_SEL_RANK, DF_HIDDEN, n_draft, nullptr, DF_SEL_RANK);
        }
        df_selector_greedy_sm120_kernel<<<1, 512, 0, stream>>>(
            d_anchor_tok, d_top16_i, d_top16_v, d_hproj, d_pred_cb, d_succ_cb, d_out_block, n_draft);
    }
};

} // namespace lamq
