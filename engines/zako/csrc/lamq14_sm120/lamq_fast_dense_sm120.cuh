#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include "lamq_extra_kernels_sm120.cuh"

namespace lamq {

template <typename Tout>
__device__ __forceinline__ void store_out(Tout* dst, int idx, float val) {
    if constexpr (sizeof(Tout) == 2) dst[idx] = __float2bfloat16(val);
    else dst[idx] = val;
}

// ============================================================================
// 1. Ultra-Fast Vectorized LM8 GEMV (uint4 = 16 codes/load, direct Tout write!)
//    Case A: N == 256 (e.g. HC up_q 8192x256): 16 lanes/row, 8 rows/block, s_x[256] in smem!
//    Case B: M <= 512 && N >= 2048 (e.g. HC down_q 256x8192, sh_gate/up 512x2048): 1 row/block, 128 threads, uint4!
//    Case C: General (e.g. 8192x2048, 2048x4096): 8 warps/block (8 rows/block), uint4!
// ============================================================================
template <typename Tout>
__global__ void lamq_lm8_gemv_n256_fast_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    Tout* __restrict__ y,
    int M
) {
    __shared__ float s_lut[256];
    __shared__ float s_x[256];
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_lut[i] = lut[i];
        s_x[i] = x_rot[i];
    }
    __syncthreads();

    int hw = threadIdx.x >> 4; // 0..7
    int lane16 = threadIdx.x & 15;
    int row = blockIdx.x * 8 + hw;
    if (row >= M) return;

    // 256 bytes = 16 x uint4 -> EXACTLY 1 uint4 (16 codes) per lane16!!
    uint4 c16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * 256)[lane16];
    const float* xb = s_x + (lane16 << 4);

    auto dot4 = [&](uint32_t w, int off) {
        float a = s_lut[w & 255u] * xb[off];
        a = fmaf(s_lut[(w >> 8) & 255u], xb[off + 1], a);
        a = fmaf(s_lut[(w >> 16) & 255u], xb[off + 2], a);
        a = fmaf(s_lut[w >> 24], xb[off + 3], a);
        return a;
    };
    float acc = dot4(c16.x, 0) + dot4(c16.y, 4) + dot4(c16.z, 8) + dot4(c16.w, 12);
    #pragma unroll
    for (int s = 8; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s, 16);
    if (lane16 == 0) store_out(y, row, acc * __half2float(scales[row]));
}

template <typename Tout>
__global__ void lamq_lm8_gemv_wide_u4_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    Tout* __restrict__ y,
    int M, int N
) {
    __shared__ float s_lut[256];
    __shared__ float s_red[4];
    for (int i = threadIdx.x; i < 256; i += 128) s_lut[i] = lut[i];
    __syncthreads();

    int row = blockIdx.x;
    if (row >= M) return;
    const uint4* crow16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * N);
    const float4* xr4 = reinterpret_cast<const float4*>(x_rot);
    int n16 = N >> 4;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n16; i += 128) {
        uint4 c = crow16[i];
        float4 x0 = xr4[4 * i + 0];
        float4 x1 = xr4[4 * i + 1];
        float4 x2 = xr4[4 * i + 2];
        float4 x3 = xr4[4 * i + 3];
        acc = fmaf(s_lut[c.x & 255u], x0.x, acc);
        acc = fmaf(s_lut[(c.x >> 8) & 255u], x0.y, acc);
        acc = fmaf(s_lut[(c.x >> 16) & 255u], x0.z, acc);
        acc = fmaf(s_lut[c.x >> 24], x0.w, acc);
        acc = fmaf(s_lut[c.y & 255u], x1.x, acc);
        acc = fmaf(s_lut[(c.y >> 8) & 255u], x1.y, acc);
        acc = fmaf(s_lut[(c.y >> 16) & 255u], x1.z, acc);
        acc = fmaf(s_lut[c.y >> 24], x1.w, acc);
        acc = fmaf(s_lut[c.z & 255u], x2.x, acc);
        acc = fmaf(s_lut[(c.z >> 8) & 255u], x2.y, acc);
        acc = fmaf(s_lut[(c.z >> 16) & 255u], x2.z, acc);
        acc = fmaf(s_lut[c.z >> 24], x2.w, acc);
        acc = fmaf(s_lut[c.w & 255u], x3.x, acc);
        acc = fmaf(s_lut[(c.w >> 8) & 255u], x3.y, acc);
        acc = fmaf(s_lut[(c.w >> 16) & 255u], x3.z, acc);
        acc = fmaf(s_lut[c.w >> 24], x3.w, acc);
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) store_out(y, row, (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * __half2float(scales[row]));
}

template <typename Tout>
__global__ void lamq_lm8_gemv_u4_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    Tout* __restrict__ y,
    int M, int N,
    const int* __restrict__ d_rows = nullptr
) {
    __shared__ float s_lut[256];
    for (int i = threadIdx.x; i < 256; i += 256) s_lut[i] = lut[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const uint4* crow16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * N);
    const float4* xr4 = reinterpret_cast<const float4*>(x_rot);
    int n16 = N >> 4;
    float acc = 0.0f;
    if (lane < n16) {
        uint4 c = crow16[lane];
        #pragma unroll 4
        for (int i = lane; i < n16; i += 32) {
            uint4 c_next = (i + 32 < n16) ? crow16[i + 32] : uint4{0, 0, 0, 0};
            float4 x0 = xr4[4 * i + 0];
            float4 x1 = xr4[4 * i + 1];
            float4 x2 = xr4[4 * i + 2];
            float4 x3 = xr4[4 * i + 3];
            acc = fmaf(s_lut[c.x & 255u], x0.x, acc);
            acc = fmaf(s_lut[(c.x >> 8) & 255u], x0.y, acc);
            acc = fmaf(s_lut[(c.x >> 16) & 255u], x0.z, acc);
            acc = fmaf(s_lut[c.x >> 24], x0.w, acc);
            acc = fmaf(s_lut[c.y & 255u], x1.x, acc);
            acc = fmaf(s_lut[(c.y >> 8) & 255u], x1.y, acc);
            acc = fmaf(s_lut[(c.y >> 16) & 255u], x1.z, acc);
            acc = fmaf(s_lut[c.y >> 24], x1.w, acc);
            acc = fmaf(s_lut[c.z & 255u], x2.x, acc);
            acc = fmaf(s_lut[(c.z >> 8) & 255u], x2.y, acc);
            acc = fmaf(s_lut[(c.z >> 16) & 255u], x2.z, acc);
            acc = fmaf(s_lut[c.z >> 24], x2.w, acc);
            acc = fmaf(s_lut[c.w & 255u], x3.x, acc);
            acc = fmaf(s_lut[(c.w >> 8) & 255u], x3.y, acc);
            acc = fmaf(s_lut[(c.w >> 16) & 255u], x3.z, acc);
            acc = fmaf(s_lut[c.w >> 24], x3.w, acc);
            c = c_next;
        }
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) store_out(y, d_rows ? d_rows[row] : row, acc * __half2float(scales[row]));
}

// Coalesced uint4 LM6 GEMV (8 rows/block, 256 threads, N=2048 -> 96 uint4s/row = 3 coalesced loads/lane!) + direct d_rows scatter
__global__ void lamq_lm6_gemv_u4_n2048_kernel(
    const float* __restrict__ x_rot,   // [2048]
    const uint8_t* __restrict__ codes, // [M, 1536]
    const __half* __restrict__ scales, // [M]
    const float* __restrict__ lut,     // [64]
    float* __restrict__ y,             // [VOCAB] or [M]
    int M,
    const int* __restrict__ d_rows = nullptr
) {
    __shared__ float s_lut[64];
    __shared__ uint32_t s_row[8][384]; // 8 * 1536B = 12 KiB
    if (threadIdx.x < 64) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const uint4* src4 = reinterpret_cast<const uint4*>(codes + (int64_t)row * 1536);
    uint4* dst4 = reinterpret_cast<uint4*>(s_row[warp]);
    dst4[lane]      = src4[lane];
    dst4[lane + 32] = src4[lane + 32];
    dst4[lane + 64] = src4[lane + 64];
    __syncwarp();

    const uint32_t* rw = s_row[warp];
    const float4* xr4 = reinterpret_cast<const float4*>(x_rot);
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int g = lane + k * 32; // 0..127 (each g = 3 uint32_t = 12B = 16 codes = 4 float4s)
        uint32_t w0 = rw[3 * g + 0];
        uint32_t w1 = rw[3 * g + 1];
        uint32_t w2 = rw[3 * g + 2];
        uint32_t v0 = w0 & 0xFFFFFFu;
        uint32_t v1 = (w0 >> 24) | ((w1 & 0xFFFFu) << 8);
        uint32_t v2 = (w1 >> 16) | ((w2 & 0xFFu) << 16);
        uint32_t v3 = w2 >> 8;
        float4 x0 = xr4[4 * g + 0];
        float4 x1 = xr4[4 * g + 1];
        float4 x2 = xr4[4 * g + 2];
        float4 x3 = xr4[4 * g + 3];
        acc = fmaf(s_lut[v0 & 63u], x0.x, acc);
        acc = fmaf(s_lut[(v0 >> 6) & 63u], x0.y, acc);
        acc = fmaf(s_lut[(v0 >> 12) & 63u], x0.z, acc);
        acc = fmaf(s_lut[(v0 >> 18) & 63u], x0.w, acc);
        acc = fmaf(s_lut[v1 & 63u], x1.x, acc);
        acc = fmaf(s_lut[(v1 >> 6) & 63u], x1.y, acc);
        acc = fmaf(s_lut[(v1 >> 12) & 63u], x1.z, acc);
        acc = fmaf(s_lut[(v1 >> 18) & 63u], x1.w, acc);
        acc = fmaf(s_lut[v2 & 63u], x2.x, acc);
        acc = fmaf(s_lut[(v2 >> 6) & 63u], x2.y, acc);
        acc = fmaf(s_lut[(v2 >> 12) & 63u], x2.z, acc);
        acc = fmaf(s_lut[(v2 >> 18) & 63u], x2.w, acc);
        acc = fmaf(s_lut[v3 & 63u], x3.x, acc);
        acc = fmaf(s_lut[(v3 >> 6) & 63u], x3.y, acc);
        acc = fmaf(s_lut[(v3 >> 12) & 63u], x3.z, acc);
        acc = fmaf(s_lut[(v3 >> 18) & 63u], x3.w, acc);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) y[d_rows ? d_rows[row] : row] = acc * __half2float(scales[row]);
}

// ============================================================================
// 2. Ultra-Fast RTR2/3/4 Dense GEMV (32 rows/block, float4 LUT + s_x[2048]!)
//    Cuts LM-head & q_proj LUT loads by 8x!
// ============================================================================
template <int KBITS, typename Tout, int ROWS_PER_WARP = 4>
__global__ void lamq_rtr_gemv_fast_kernel(
    const float* __restrict__ x_rot,    // [2048]
    const uint32_t* __restrict__ codes, // [M, wpr]
    const __half* __restrict__ scales,  // [M]
    const float* __restrict__ lut,      // [4096]
    Tout* __restrict__ y,               // [M]
    int M, int N,
    const int* __restrict__ d_rows = nullptr
) {
    constexpr int MAX_WPR = (2048 * KBITS + 31) >> 5;
    __shared__ float s_lut[4096];
    __shared__ float s_x[2048];
    __shared__ uint32_t s_row[8][MAX_WPR + 4];

    // Wave 16G: Loop-invariant RTR bit offset, word step, single-word fast path (off0 <= 20 skips ~70% of my_row[wi+1] LDS!) + __ldg
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = __ldg(&lut4[i]);

    const float4* x4 = reinterpret_cast<const float4*>(x_rot);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int i = threadIdx.x; i < (N >> 2); i += 256) sx4[i] = __ldg(&x4[i]);
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * (8 * ROWS_PER_WARP) + warp * ROWS_PER_WARP;
    if (row0 >= M) return;

    int wpr = (N * KBITS + 31) >> 5;
    int wpr4 = wpr >> 2;
    uint32_t* my_row = s_row[warp];
    uint4* my_row4 = reinterpret_cast<uint4*>(my_row);
    if (lane == 0) my_row[wpr] = 0u;

    const uint32_t bp0 = (uint32_t)(N - 1 - lane) * (uint32_t)KBITS;
    const uint32_t wi0 = bp0 >> 5;
    const uint32_t off0 = bp0 & 31u;
    const bool need_hi = (off0 > 20u);
    constexpr uint32_t wi_step = (uint32_t)KBITS;

    // Prologue: load row0 into smem via coalesced __ldg uint4 bursts
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(codes + (int64_t)row0 * wpr);
        if (lane < wpr4) my_row4[lane] = __ldg(&src4[lane]);
        if (lane + 32 < wpr4) my_row4[lane + 32] = __ldg(&src4[lane + 32]);
        __syncwarp();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = row0 + r;
        if (row >= M) break;

        uint4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0};
        bool has_next = (r + 1 < ROWS_PER_WARP) && (row + 1 < M);
        if (has_next) {
            const uint4* nsrc4 = reinterpret_cast<const uint4*>(codes + (int64_t)(row + 1) * wpr);
            if (lane < wpr4) p0 = __ldg(&nsrc4[lane]);
            if (lane + 32 < wpr4) p1 = __ldg(&nsrc4[lane + 32]);
        }

        float acc = 0.0f;
        uint32_t wi = wi0;
        #pragma unroll 8
        for (int col = lane; col < N; col += 32) {
            uint32_t lo = my_row[wi];
            uint32_t st = (need_hi ? __funnelshift_r(lo, my_row[wi + 1], off0) : (lo >> off0)) & 0xFFFu;
            acc = fmaf(s_lut[st], s_x[col], acc);
            wi -= wi_step;
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
        if (lane == 0) store_out(y, d_rows ? d_rows[row] : row, acc * __half2float(__ldg(&scales[row])));
        if (has_next) {
            __syncwarp();
            if (lane < wpr4) my_row4[lane] = p0;
            if (lane + 32 < wpr4) my_row4[lane + 32] = p1;
            __syncwarp();
        }
    }
}

// ============================================================================
// 3. High-Occupancy Vectorized BF16 GEMV (1 row/block, 128 threads, uint4 = 8 bf16/load)
//    For small-M wide-N steering weights (router 256x2048, in_proj_a/b 32x2048, block_inject 4x8192)
// ============================================================================
template <typename Tout>
__global__ void lamq_bf16_gemv_wide_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    Tout* __restrict__ y,
    int M, int N
) {
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[4];
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (int64_t)row * N);
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    int n8 = N >> 3;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n8; i += 128) {
        uint4 wv = w8[i];
        uint4 xv = x8[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(wb[k]);
            float2 xf = __bfloat1622float2(xb[k]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) store_out(y, row, s_red[0] + s_red[1] + s_red[2] + s_red[3]);
}

// ============================================================================
// 4. Warp-Parallel MoE Softmax + Top-8 (replaces 1-thread serial loop!)
//    1 block = 1 warp (32 threads) per token, each thread holds 8 logits (32*8=256)!
// ============================================================================
__global__ void qwen4_moe_softmax_topk_fast_kernel(
    const float* __restrict__ router_logits, // [T, 256]
    const float* __restrict__ sh_gate_raw,   // [T]
    int* __restrict__ topk_idx,              // [T, 8]
    float* __restrict__ topk_w,              // [T, 8]
    float* __restrict__ sh_gate_out,         // [T]
    uint32_t* __restrict__ exp_counts,       // [256] nullable
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x; // 0..31
    const float* rl = router_logits + (int64_t)t * 256;

    float vals[8];
    float lmax = -1e38f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = rl[lane + i * 32];
        lmax = fmaxf(lmax, vals[i]);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, s));

    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i] = expf(vals[i] - lmax);
        lsum += vals[i];
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, s);
    float inv_s = 1.0f / lsum;
    #pragma unroll
    for (int i = 0; i < 8; ++i) vals[i] *= inv_s;

    // 8 parallel warp argmax rounds!
    int best_ids[8];
    float best_ws[8];
    for (int k = 0; k < 8; ++k) {
        float bm = -1.0f;
        int bi = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (vals[i] > bm) { bm = vals[i]; bi = lane + i * 32; }
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, bm, s);
            int oi = __shfl_xor_sync(0xffffffffu, bi, s);
            if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
        }
        best_ids[k] = bi;
        best_ws[k] = bm;
        if ((bi & 31) == lane) vals[bi >> 5] = -2.0f;
    }

    if (lane == 0) {
        sh_gate_out[t] = 1.0f / (1.0f + expf(-sh_gate_raw[t]));
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) wsum += best_ws[k];
        float inv_w = 1.0f / wsum;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            topk_idx[(int64_t)t * 8 + k] = best_ids[k];
            topk_w[(int64_t)t * 8 + k] = __bfloat162float(__float2bfloat16(best_ws[k] * inv_w));
            if (exp_counts != nullptr) atomicAdd(&exp_counts[best_ids[k]], 1u);
        }
    }
}


// ============================================================================
// 5. Multi-Row (32 rows/block) LM8 & NVFP4R N=256 GEMV (4x less smem setup!)
// ============================================================================
template <typename Tout>
__global__ void lamq_lm8_gemv_n256_32r_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    Tout* __restrict__ y,
    int M
) {
    __shared__ float s_lut[256];
    __shared__ float s_x[256];
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_lut[i] = lut[i];
        s_x[i] = x_rot[i];
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;   // 0..7
    int lane16 = threadIdx.x & 15;
    int base_row = blockIdx.x * 32 + hw;
    const float* xb = s_x + (lane16 << 4);
    float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
    float x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
    float x8 = xb[8], x9 = xb[9], x10 = xb[10], x11 = xb[11];
    float x12 = xb[12], x13 = xb[13], x14 = xb[14], x15 = xb[15];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + r * 8;
        if (row >= M) break;
        uint4 c16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * 256)[lane16];
        float acc = s_lut[c16.x & 255u] * x0;
        acc = fmaf(s_lut[(c16.x >> 8) & 255u], x1, acc);
        acc = fmaf(s_lut[(c16.x >> 16) & 255u], x2, acc);
        acc = fmaf(s_lut[c16.x >> 24], x3, acc);
        acc = fmaf(s_lut[c16.y & 255u], x4, acc);
        acc = fmaf(s_lut[(c16.y >> 8) & 255u], x5, acc);
        acc = fmaf(s_lut[(c16.y >> 16) & 255u], x6, acc);
        acc = fmaf(s_lut[c16.y >> 24], x7, acc);
        acc = fmaf(s_lut[c16.z & 255u], x8, acc);
        acc = fmaf(s_lut[(c16.z >> 8) & 255u], x9, acc);
        acc = fmaf(s_lut[(c16.z >> 16) & 255u], x10, acc);
        acc = fmaf(s_lut[c16.z >> 24], x11, acc);
        acc = fmaf(s_lut[c16.w & 255u], x12, acc);
        acc = fmaf(s_lut[(c16.w >> 8) & 255u], x13, acc);
        acc = fmaf(s_lut[(c16.w >> 16) & 255u], x14, acc);
        acc = fmaf(s_lut[c16.w >> 24], x15, acc);
        #pragma unroll
        for (int s = 8; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s, 16);
        if (lane16 == 0) store_out(y, row, acc * __half2float(scales[row]));
    }
}

template <typename Tout>
__global__ void lamq_nvfp4r_gemv_n256_32r_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ bscales,
    const float* __restrict__ outer,
    Tout* __restrict__ y,
    int M
) {
    __shared__ float s_x[256];
    for (int i = threadIdx.x; i < 256; i += 128) s_x[i] = x_rot[i];
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int blk = threadIdx.x & 15;
    int base_row = blockIdx.x * 32 + hw;
    float o = outer[0];
    const float* xb = s_x + (blk << 4);
    float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
    float x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
    float x8 = xb[8], x9 = xb[9], x10 = xb[10], x11 = xb[11];
    float x12 = xb[12], x13 = xb[13], x14 = xb[14], x15 = xb[15];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + r * 8;
        if (row >= M) break;
        float sc = decode_e4m3fn(bscales[(int64_t)row * 16 + blk]);
        uint2 c8 = reinterpret_cast<const uint2*>(codes + (int64_t)row * 128)[blk];
        uint32_t w0 = c8.x, w1 = c8.y;
        float bacc = decode_e2m1(w0 & 15u) * x0;
        bacc = fmaf(decode_e2m1((w0 >> 4) & 15u), x1, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 8) & 15u), x2, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 12) & 15u), x3, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 16) & 15u), x4, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 20) & 15u), x5, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 24) & 15u), x6, bacc);
        bacc = fmaf(decode_e2m1(w0 >> 28), x7, bacc);
        bacc = fmaf(decode_e2m1(w1 & 15u), x8, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 4) & 15u), x9, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 8) & 15u), x10, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 12) & 15u), x11, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 16) & 15u), x12, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 20) & 15u), x13, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 24) & 15u), x14, bacc);
        bacc = fmaf(decode_e2m1(w1 >> 28), x15, bacc);
        float acc = bacc * sc;
        #pragma unroll
        for (int s = 8; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s, 16);
        if (blk == 0) store_out(y, row, acc * o);
    }
}

// ============================================================================
// 6. Coalesced Smem-Staged LM5 GEMV (1.0x global traffic vs 12.8x before!)
//    Case A: N == 8192 (wpr=1280 uint32 = 320 uint4), 1 row/block, 256 threads
//    Case B: N == 2048 (wpr=320 uint32 = 80 uint4), 8 rows/block, 256 threads (1 warp/row)
// ============================================================================

__device__ __forceinline__ float dot_32x5_regs(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    const float4* __restrict__ xr4, const float* __restrict__ s_lut
) {
    float acc = 0.0f;
    float4 xv;
    // bits 0..19 (w0)
    xv = xr4[0];
    acc = fmaf(s_lut[(w0 >>  0) & 31u], xv.x, acc); // bit 0
    acc = fmaf(s_lut[(w0 >>  5) & 31u], xv.y, acc); // bit 5
    acc = fmaf(s_lut[(w0 >> 10) & 31u], xv.z, acc); // bit 10
    acc = fmaf(s_lut[(w0 >> 15) & 31u], xv.w, acc); // bit 15
    // bits 20..39 (w0, w1)
    xv = xr4[1];
    acc = fmaf(s_lut[(w0 >> 20) & 31u], xv.x, acc); // bit 20
    acc = fmaf(s_lut[(w0 >> 25) & 31u], xv.y, acc); // bit 25
    acc = fmaf(s_lut[__funnelshift_r(w0, w1, 30) & 31u], xv.z, acc); // bit 30
    acc = fmaf(s_lut[(w1 >>  3) & 31u], xv.w, acc); // bit 35
    // bits 40..59 (w1)
    xv = xr4[2];
    acc = fmaf(s_lut[(w1 >>  8) & 31u], xv.x, acc); // bit 40
    acc = fmaf(s_lut[(w1 >> 13) & 31u], xv.y, acc); // bit 45
    acc = fmaf(s_lut[(w1 >> 18) & 31u], xv.z, acc); // bit 50
    acc = fmaf(s_lut[(w1 >> 23) & 31u], xv.w, acc); // bit 55
    // bits 60..79 (w1, w2)
    xv = xr4[3];
    acc = fmaf(s_lut[__funnelshift_r(w1, w2, 28) & 31u], xv.x, acc); // bit 60
    acc = fmaf(s_lut[(w2 >>  1) & 31u], xv.y, acc); // bit 65
    acc = fmaf(s_lut[(w2 >>  6) & 31u], xv.z, acc); // bit 70
    acc = fmaf(s_lut[(w2 >> 11) & 31u], xv.w, acc); // bit 75
    // bits 80..99 (w2, w3)
    xv = xr4[4];
    acc = fmaf(s_lut[(w2 >> 16) & 31u], xv.x, acc); // bit 80
    acc = fmaf(s_lut[(w2 >> 21) & 31u], xv.y, acc); // bit 85
    acc = fmaf(s_lut[(w2 >> 26) & 31u], xv.z, acc); // bit 90
    acc = fmaf(s_lut[__funnelshift_r(w2, w3, 31) & 31u], xv.w, acc); // bit 95
    // bits 100..119 (w3)
    xv = xr4[5];
    acc = fmaf(s_lut[(w3 >>  4) & 31u], xv.x, acc); // bit 100
    acc = fmaf(s_lut[(w3 >>  9) & 31u], xv.y, acc); // bit 105
    acc = fmaf(s_lut[(w3 >> 14) & 31u], xv.z, acc); // bit 110
    acc = fmaf(s_lut[(w3 >> 19) & 31u], xv.w, acc); // bit 115
    // bits 120..139 (w3, w4)
    xv = xr4[6];
    acc = fmaf(s_lut[(w3 >> 24) & 31u], xv.x, acc); // bit 120
    acc = fmaf(s_lut[__funnelshift_r(w3, w4, 29) & 31u], xv.y, acc); // bit 125
    acc = fmaf(s_lut[(w4 >>  2) & 31u], xv.z, acc); // bit 130
    acc = fmaf(s_lut[(w4 >>  7) & 31u], xv.w, acc); // bit 135
    // bits 140..159 (w4)
    xv = xr4[7];
    acc = fmaf(s_lut[(w4 >> 12) & 31u], xv.x, acc); // bit 140
    acc = fmaf(s_lut[(w4 >> 17) & 31u], xv.y, acc); // bit 145
    acc = fmaf(s_lut[(w4 >> 22) & 31u], xv.z, acc); // bit 150
    acc = fmaf(s_lut[(w4 >> 27) & 31u], xv.w, acc); // bit 155
    return acc;
}

template <typename Tout>
__global__ void lamq_lm5_gemv_n8192_fast_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    Tout* __restrict__ y,
    int M
) {
    __shared__ float s_lut[32];
    __shared__ uint32_t s_c[1280];
    __shared__ float s_red[8];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut[threadIdx.x];
    int row = blockIdx.x;
    if (row >= M) return;

    const uint4* crow4 = reinterpret_cast<const uint4*>(codes + (int64_t)row * 1280);
    uint4* sc4 = reinterpret_cast<uint4*>(s_c);
    for (int i = threadIdx.x; i < 320; i += 256) sc4[i] = crow4[i];
    __syncthreads();

    int base_w = threadIdx.x * 5;
    float acc = dot_32x5_regs(
        s_c[base_w], s_c[base_w + 1], s_c[base_w + 2], s_c[base_w + 3], s_c[base_w + 4],
        reinterpret_cast<const float4*>(x_rot + threadIdx.x * 32), s_lut);

    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        store_out(y, row, tot * __half2float(scales[row]));
    }
}

template <typename Tout>
__global__ void lamq_lm5_gemv_n2048_fast_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    Tout* __restrict__ y,
    int M
) {
    // 8 warps/block = 8 rows/block! Each warp stages 320 uint32 (80 uint4) coalesced!
    __shared__ float s_lut[32];
    __shared__ uint32_t s_c[8][320];
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut[threadIdx.x];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + warp;
    if (row >= M) return;

    const uint4* crow4 = reinterpret_cast<const uint4*>(codes + (int64_t)row * 320);
    uint4* sc4 = reinterpret_cast<uint4*>(s_c[warp]);
    for (int i = lane; i < 80; i += 32) sc4[i] = crow4[i];
    __syncwarp();

    // 32 lanes x 2 groups of 32 elements = 2048!
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        int grp = lane + g * 32;
        int bw = grp * 5;
        acc += dot_32x5_regs(
            s_c[warp][bw], s_c[warp][bw + 1], s_c[warp][bw + 2], s_c[warp][bw + 3], s_c[warp][bw + 4],
            reinterpret_cast<const float4*>(x_rot + grp * 32), s_lut);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) store_out(y, row, acc * __half2float(scales[row]));
}


// ============================================================================
// 7. Fused HC Kernels (cuts 8 serial kernels/HC -> 4!)
//    A: rms_norm_fwht8192 (4x2048 RMSNorm + writes h_norm + FWHT(8192) -> x_rot)
//    B: down_q + silu_div(0.25) epilogue (LM8 & LM5)
//    C: up_q + inline RHT(256) (LM8 FWHT256 & NVFP4R block16-RHT256)
//    D: fused router(256) + sh_gate(1) BF16 GEMV (257 rows in 1 launch!)
// ============================================================================
// Wave 10B: Batched Fused RMSNorm(4x2048) + FWHT(8192) -> BF16 for T > 8 (Prefill & Verify!)
// Grid: T, Block: 512 -> eliminates separate rms_norm + fwht_f32 + cast_f32_to_bf16!
// Wave 10E: Batched Fused HC Combine (d_h += inj * sub_out) + RMSNorm(4x2048) + FWHT(8192) -> BF16!
// Grid: T, Block: 512 -> eliminates separate hc_combine + 64MB d_h read/write per layer (Prefill & Verify)!
__global__ void qwen4_hc_combine_rmsnorm_fwht8192_bf16_batched_sm120_kernel(
    __nv_bfloat16* __restrict__ h_inout,        // [T, 8192] (IN-PLACE updated!)
    const __nv_bfloat16* __restrict__ sub_out,  // [T, 2048]
    const __nv_bfloat16* inj,                   // [T, 4] (may alias inj_out)
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [T, 8192]
    __nv_bfloat16* __restrict__ x_rot_bf16,     // [T, 8192]
    float eps,
    const __nv_bfloat16* __restrict__ block_inject = nullptr, // [4, 8192] optional fused inject
    __nv_bfloat16* inj_out = nullptr                          // [T, 4] optional fused inject out (may alias inj)
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    __shared__ float s_inj[4][16];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int c = tid >> 7;
    int lt = tid & 127;
    int lw = lt >> 5;
    int lane = tid & 31;
    int warp = tid >> 5;

    int64_t base = (int64_t)t * 8192;
    float inj_c = __bfloat162float(inj[(int64_t)t * 4 + c]);
    const __nv_bfloat16* so = sub_out + (int64_t)t * 2048;
    __nv_bfloat16* hc = h_inout + base + c * 2048;

    float hv[16];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = __bfloat162float(hc[i]) + inj_c * __bfloat162float(so[i]);
        __nv_bfloat16 vb_h = __float2bfloat16(v);
        hc[i] = vb_h;
        float vf = __bfloat162float(vb_h);
        hv[k] = vf;
        ss = fmaf(vf, vf, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + base + c * 2048;
    const int8_t* sc = s_in + c * 2048;
    const bool do_inj = (block_inject != nullptr && inj_out != nullptr);
    float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float vbf = __bfloat162float(vb);
        if (do_inj) {
            int col = c * 2048 + i;
            ia0 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[col])), ia0);
            ia1 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[8192 + col])), ia1);
            ia2 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[16384 + col])), ia2);
            ia3 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[24576 + col])), ia3);
        }
        float r = vbf * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, r, d);
            r = (lane & d) ? (other - r) : (r + other);
        }
        smem[c * 2048 + i] = r;
    }
    if (do_inj) {
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            ia0 += __shfl_down_sync(0xffffffffu, ia0, s);
            ia1 += __shfl_down_sync(0xffffffffu, ia1, s);
            ia2 += __shfl_down_sync(0xffffffffu, ia2, s);
            ia3 += __shfl_down_sync(0xffffffffu, ia3, s);
        }
        if (lane == 0) {
            s_inj[0][warp] = ia0;
            s_inj[1][warp] = ia1;
            s_inj[2][warp] = ia2;
            s_inj[3][warp] = ia3;
        }
    }
    __syncthreads();
    if (do_inj && tid < 4) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) sum += s_inj[tid][w];
        float ir = __bfloat162float(__float2bfloat16(sum));
        inj_out[(int64_t)t * 4 + tid] = __float2bfloat16(2.0f / (1.0f + expf(-(ir * 0.25f))));
    }

    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 4096; p += 512) {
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
    float inv_sq = rsqrtf(8192.0f);
    __nv_bfloat16* out_t = x_rot_bf16 + base;
    #pragma unroll
    for (int i = tid; i < 8192; i += 512) {
        out_t[i] = __float2bfloat16(smem[i] * inv_sq);
    }
}

__global__ void qwen4_hc_rmsnorm_fwht8192_bf16_batched_sm120_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [T, 8192]
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [T, 8192]
    __nv_bfloat16* __restrict__ x_rot_bf16,     // [T, 8192]
    float eps,
    const __nv_bfloat16* __restrict__ block_inject = nullptr, // [4, 8192] optional fused inject
    __nv_bfloat16* __restrict__ inj_out = nullptr             // [T, 4] optional fused inject out
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    __shared__ float s_inj[4][16];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int c = tid >> 7;
    int lt = tid & 127;
    int lw = lt >> 5;
    int lane = tid & 31;
    int warp = tid >> 5;

    int64_t base = (int64_t)t * 8192;
    float hv[16];
    float ss = 0.0f;
    const __nv_bfloat16* hc = h_in + base + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float v = __bfloat162float(hc[lt + k * 128]);
        hv[k] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + base + c * 2048;
    const int8_t* sc = s_in + c * 2048;
    const bool do_inj = (block_inject != nullptr && inj_out != nullptr);
    float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float vbf = __bfloat162float(vb);
        if (do_inj) {
            int col = c * 2048 + i;
            ia0 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[col])), ia0);
            ia1 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[8192 + col])), ia1);
            ia2 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[16384 + col])), ia2);
            ia3 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[24576 + col])), ia3);
        }
        float r = vbf * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, r, d);
            r = (lane & d) ? (other - r) : (r + other);
        }
        smem[c * 2048 + i] = r;
    }
    if (do_inj) {
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            ia0 += __shfl_down_sync(0xffffffffu, ia0, s);
            ia1 += __shfl_down_sync(0xffffffffu, ia1, s);
            ia2 += __shfl_down_sync(0xffffffffu, ia2, s);
            ia3 += __shfl_down_sync(0xffffffffu, ia3, s);
        }
        if (lane == 0) {
            s_inj[0][warp] = ia0;
            s_inj[1][warp] = ia1;
            s_inj[2][warp] = ia2;
            s_inj[3][warp] = ia3;
        }
    }
    __syncthreads();
    if (do_inj && tid < 4) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) sum += s_inj[tid][w];
        float ir = __bfloat162float(__float2bfloat16(sum));
        inj_out[(int64_t)t * 4 + tid] = __float2bfloat16(2.0f / (1.0f + expf(-(ir * 0.25f))));
    }

    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 4096; p += 512) {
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
    float inv_sq = rsqrtf(8192.0f);
    __nv_bfloat16* out_t = x_rot_bf16 + base;
    #pragma unroll
    for (int i = tid; i < 8192; i += 512) {
        out_t[i] = __float2bfloat16(smem[i] * inv_sq);
    }
}

__global__ void qwen4_hc_rmsnorm_fwht8192_sm120_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [8192]
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [8192]
    float* __restrict__ x_rot_out,              // [8192]
    float eps
) {
    // 512 threads: 128 threads (4 warps) per channel c=0..3, 1-pass reg-cached hv[16] (bit-exact!)
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    int tid = threadIdx.x;
    int c = tid >> 7;        // 0..3
    int lt = tid & 127;      // 0..127
    int lw = lt >> 5;        // 0..3
    int lane = tid & 31;

    // Pass 1: load 16 bf16s into registers (zero second global read!) + sum of squares
    float hv[16];
    float ss = 0.0f;
    const __nv_bfloat16* hc = h_in + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float v = __bfloat162float(hc[lt + k * 128]);
        hv[k] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + c * 2048;
    const int8_t* sc = s_in + c * 2048;

    // Pass 2: write bf16 h_norm, multiply s_in, warp-shuffle FWHT stages 0..4 -> smem!
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float r = __bfloat162float(vb) * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, r, d);
            r = (lane & d) ? (other - r) : (r + other);
        }
        smem[c * 2048 + i] = r;
    }
    __syncthreads();

    // Pass 3: FWHT(8192) stages 5..12
    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 4096; p += 512) {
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
    float inv_sq = rsqrtf(8192.0f);
    float4* out4 = reinterpret_cast<float4*>(x_rot_out);
    const float4* sm4 = reinterpret_cast<const float4*>(smem);
    #pragma unroll
    for (int i = tid; i < 2048; i += 512) {
        float4 v = sm4[i];
        out4[i] = make_float4(v.x * inv_sq, v.y * inv_sq, v.z * inv_sq, v.w * inv_sq);
    }
}

__global__ void lamq_lm8_gemv_wide_u4_silu_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    __nv_bfloat16* __restrict__ y_bf16,
    int M, int N, float inv_c,
    const __nv_bfloat16* __restrict__ h_norm = nullptr,
    const __nv_bfloat16* __restrict__ W_inj = nullptr,
    __nv_bfloat16* __restrict__ inj_out = nullptr
) {
    __shared__ float s_lut[256];
    __shared__ float s_red[4];
    int row = blockIdx.x;
    if (row >= M) {
        int irow = row - M;
        if (irow >= 4 || inj_out == nullptr) return;
        const uint4* w8 = reinterpret_cast<const uint4*>(W_inj + (int64_t)irow * N);
        const uint4* x8 = reinterpret_cast<const uint4*>(h_norm);
        int n8 = N >> 3;
        float acc = 0.0f;
        for (int i = threadIdx.x; i < n8; i += 128) {
            uint4 wv = w8[i], xv = x8[i];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 wf = __bfloat1622float2(wb[k]);
                float2 xf = __bfloat1622float2(xb[k]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
        int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
        if (lane == 0) s_red[warp] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            float ir = __bfloat162float(__float2bfloat16(s_red[0] + s_red[1] + s_red[2] + s_red[3]));
            float sig = 1.0f / (1.0f + expf(-(ir * 0.25f)));
            inj_out[irow] = __float2bfloat16(2.0f * sig);
        }
        return;
    }
    for (int i = threadIdx.x; i < 256; i += 128) s_lut[i] = lut[i];
    __syncthreads();
    const uint4* crow16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * N);
    const float4* xr4 = reinterpret_cast<const float4*>(x_rot);
    int n16 = N >> 4;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n16; i += 128) {
        uint4 c = crow16[i];
        float4 x0 = xr4[4 * i + 0], x1 = xr4[4 * i + 1], x2 = xr4[4 * i + 2], x3 = xr4[4 * i + 3];
        acc = fmaf(s_lut[c.x & 255u], x0.x, acc); acc = fmaf(s_lut[(c.x >> 8) & 255u], x0.y, acc);
        acc = fmaf(s_lut[(c.x >> 16) & 255u], x0.z, acc); acc = fmaf(s_lut[c.x >> 24], x0.w, acc);
        acc = fmaf(s_lut[c.y & 255u], x1.x, acc); acc = fmaf(s_lut[(c.y >> 8) & 255u], x1.y, acc);
        acc = fmaf(s_lut[(c.y >> 16) & 255u], x1.z, acc); acc = fmaf(s_lut[c.y >> 24], x1.w, acc);
        acc = fmaf(s_lut[c.z & 255u], x2.x, acc); acc = fmaf(s_lut[(c.z >> 8) & 255u], x2.y, acc);
        acc = fmaf(s_lut[(c.z >> 16) & 255u], x2.z, acc); acc = fmaf(s_lut[c.z >> 24], x2.w, acc);
        acc = fmaf(s_lut[c.w & 255u], x3.x, acc); acc = fmaf(s_lut[(c.w >> 8) & 255u], x3.y, acc);
        acc = fmaf(s_lut[(c.w >> 16) & 255u], x3.z, acc); acc = fmaf(s_lut[c.w >> 24], x3.w, acc);
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float v = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * __half2float(scales[row]) * inv_c;
        y_bf16[row] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}

__global__ void lamq_lm5_gemv_n8192_silu_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    __nv_bfloat16* __restrict__ y_bf16,
    int M, float inv_c,
    const __nv_bfloat16* __restrict__ h_norm = nullptr,
    const __nv_bfloat16* __restrict__ W_inj = nullptr,
    __nv_bfloat16* __restrict__ inj_out = nullptr
) {
    __shared__ float s_lut[32];
    __shared__ uint32_t s_c[1280];
    __shared__ float s_red[8];
    int row = blockIdx.x;
    if (row >= M) {
        int irow = row - M;
        if (irow >= 4 || inj_out == nullptr) return;
        if (threadIdx.x < 128) {
            const uint4* w8 = reinterpret_cast<const uint4*>(W_inj + (int64_t)irow * 8192);
            const uint4* x8 = reinterpret_cast<const uint4*>(h_norm);
            float acc = 0.0f;
            for (int i = threadIdx.x; i < 1024; i += 128) {
                uint4 wv = w8[i], xv = x8[i];
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 wf = __bfloat1622float2(wb[k]);
                    float2 xf = __bfloat1622float2(xb[k]);
                    acc = fmaf(wf.x, xf.x, acc);
                    acc = fmaf(wf.y, xf.y, acc);
                }
            }
            int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
            if (lane == 0) s_red[warp] = acc;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float ir = __bfloat162float(__float2bfloat16(s_red[0] + s_red[1] + s_red[2] + s_red[3]));
            float sig = 1.0f / (1.0f + expf(-(ir * 0.25f)));
            inj_out[irow] = __float2bfloat16(2.0f * sig);
        }
        return;
    }
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut[threadIdx.x];
    const uint4* crow4 = reinterpret_cast<const uint4*>(codes + (int64_t)row * 1280);
    uint4* sc4 = reinterpret_cast<uint4*>(s_c);
    for (int i = threadIdx.x; i < 320; i += 256) sc4[i] = crow4[i];
    __syncthreads();
    int base_w = threadIdx.x * 5;
    float acc = dot_32x5_regs(
        s_c[base_w], s_c[base_w + 1], s_c[base_w + 2], s_c[base_w + 3], s_c[base_w + 4],
        reinterpret_cast<const float4*>(x_rot + threadIdx.x * 32), s_lut);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4] + s_red[5] + s_red[6] + s_red[7];
        float v = tot * __half2float(scales[row]) * inv_c;
        y_bf16[row] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}

// Inline FWHT(256) + LM8 GEMV (32 rows/block, eliminates fwht256 launch!)
__global__ void lamq_lm8_gemv_n256_rht_32r_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int8_t* __restrict__ s_in,
    const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales,
    const float* __restrict__ lut,
    float* __restrict__ y,
    int M
) {
    __shared__ float s_lut[256];
    __shared__ float s_x[256];
    int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < 256; i += 128) {
        s_lut[i] = lut[i];
        float v = __bfloat162float(x_bf16[i]) * (float)s_in[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = (lane & d) ? (other - v) : (v + other);
        }
        s_x[i] = v;
    }
    __syncthreads();
    // Stages 5, 6, 7 (len=32, 64, 128)
    for (int stage = 5; stage < 8; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        int p = threadIdx.x; // 128 threads == 256/2!
        int blk = p >> stage;
        int off = p & mask;
        int i0 = (blk << (stage + 1)) | off;
        int i1 = i0 + len;
        float u = s_x[i0], v = s_x[i1];
        s_x[i0] = u + v;
        s_x[i1] = u - v;
        __syncthreads();
    }
    for (int i = threadIdx.x; i < 256; i += 128) s_x[i] *= 0.0625f; // 1/16 exact!
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;
    int base_row = blockIdx.x * 32 + hw;
    const float* xb = s_x + (lane16 << 4);
    float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
    float x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
    float x8 = xb[8], x9 = xb[9], x10 = xb[10], x11 = xb[11];
    float x12 = xb[12], x13 = xb[13], x14 = xb[14], x15 = xb[15];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + r * 8;
        if (row >= M) break;
        uint4 c16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * 256)[lane16];
        float acc = s_lut[c16.x & 255u] * x0;
        acc = fmaf(s_lut[(c16.x >> 8) & 255u], x1, acc);
        acc = fmaf(s_lut[(c16.x >> 16) & 255u], x2, acc);
        acc = fmaf(s_lut[c16.x >> 24], x3, acc);
        acc = fmaf(s_lut[c16.y & 255u], x4, acc);
        acc = fmaf(s_lut[(c16.y >> 8) & 255u], x5, acc);
        acc = fmaf(s_lut[(c16.y >> 16) & 255u], x6, acc);
        acc = fmaf(s_lut[c16.y >> 24], x7, acc);
        acc = fmaf(s_lut[c16.z & 255u], x8, acc);
        acc = fmaf(s_lut[(c16.z >> 8) & 255u], x9, acc);
        acc = fmaf(s_lut[(c16.z >> 16) & 255u], x10, acc);
        acc = fmaf(s_lut[c16.z >> 24], x11, acc);
        acc = fmaf(s_lut[c16.w & 255u], x12, acc);
        acc = fmaf(s_lut[(c16.w >> 8) & 255u], x13, acc);
        acc = fmaf(s_lut[(c16.w >> 16) & 255u], x14, acc);
        acc = fmaf(s_lut[c16.w >> 24], x15, acc);
        #pragma unroll
        for (int s = 8; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s, 16);
        if (lane16 == 0) y[row] = acc * __half2float(scales[row]);
    }
}

// Inline block16-RHT(256) + NVFP4R GEMV (32 rows/block, eliminates block16_rht launch!)
__global__ void lamq_nvfp4r_gemv_n256_rht_32r_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int8_t* __restrict__ s_in,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ bscales,
    const float* __restrict__ outer,
    float* __restrict__ y,
    int M
) {
    __shared__ float s_x[256];
    int lane16 = threadIdx.x & 15;
    for (int i = threadIdx.x; i < 256; i += 128) {
        float v = __bfloat162float(x_bf16[i]) * (float)s_in[lane16];
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d, 16);
            v = (lane16 & d) ? (other - v) : (v + other);
        }
        s_x[i] = v * 0.25f;
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int blk = lane16;
    int base_row = blockIdx.x * 32 + hw;
    float o = outer[0];
    const float* xb = s_x + (blk << 4);
    float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
    float x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
    float x8 = xb[8], x9 = xb[9], x10 = xb[10], x11 = xb[11];
    float x12 = xb[12], x13 = xb[13], x14 = xb[14], x15 = xb[15];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = base_row + r * 8;
        if (row >= M) break;
        float sc = decode_e4m3fn(bscales[(int64_t)row * 16 + blk]);
        uint2 c8 = reinterpret_cast<const uint2*>(codes + (int64_t)row * 128)[blk];
        uint32_t w0 = c8.x, w1 = c8.y;
        float bacc = decode_e2m1(w0 & 15u) * x0;
        bacc = fmaf(decode_e2m1((w0 >> 4) & 15u), x1, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 8) & 15u), x2, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 12) & 15u), x3, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 16) & 15u), x4, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 20) & 15u), x5, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 24) & 15u), x6, bacc);
        bacc = fmaf(decode_e2m1(w0 >> 28), x7, bacc);
        bacc = fmaf(decode_e2m1(w1 & 15u), x8, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 4) & 15u), x9, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 8) & 15u), x10, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 12) & 15u), x11, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 16) & 15u), x12, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 20) & 15u), x13, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 24) & 15u), x14, bacc);
        bacc = fmaf(decode_e2m1(w1 >> 28), x15, bacc);
        float acc = bacc * sc;
        #pragma unroll
        for (int s = 8; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s, 16);
        if (blk == 0) y[row] = acc * o;
    }
}

// Fused BF16 GEMV + 2*sigmoid(x*0.25) for HC block_inject [4, 8192] -> inj_out[4]
__global__ void lamq_bf16_gemv_wide_u4_inj_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ inj_out,
    int M, int N
) {
    int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float s_red[4];
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (int64_t)row * N);
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    int n8 = N >> 3;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n8; i += 128) {
        uint4 wv = w8[i], xv = x8[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(wb[k]);
            float2 xf = __bfloat1622float2(xb[k]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float ir = __bfloat162float(__float2bfloat16(s_red[0] + s_red[1] + s_red[2] + s_red[3]));
        float sig = 1.0f / (1.0f + expf(-(ir * 0.25f)));
        inj_out[row] = __float2bfloat16(2.0f * sig);
    }
}

// Fused Inline FWHT(256) + LM8 up_q [4*2048, 256] + HC Mix -> mixed_out[2048]!
// 128 blocks x 256 threads (16 cols/block -> 2x less redundant FWHT+LUT!) + 4-way uint4 prefetch!
__global__ void lamq_lm8_gemv_n256_rht_mix_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,   // [256]
    const int8_t* __restrict__ s_in,            // [256]
    const uint8_t* __restrict__ codes,          // [8192, 256]
    const __half* __restrict__ scales,          // [8192]
    const float* __restrict__ lut,              // [256]
    const __nv_bfloat16* __restrict__ h_norm,   // [4 * 2048]
    __nv_bfloat16* __restrict__ mixed_out       // [2048]
) {
    __shared__ float s_lut[256];
    __shared__ float s_x[256];
    int tid = threadIdx.x;
    int lane = tid & 31;
    s_lut[tid] = lut[tid];
    float v = __bfloat162float(x_bf16[tid]) * (float)s_in[tid];
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, d);
        v = (lane & d) ? (other - v) : (v + other);
    }
    s_x[tid] = v;
    __syncthreads();
    for (int stage = 5; stage < 8; ++stage) {
        if (tid < 128) {
            int len = 1 << stage;
            int mask = len - 1;
            int blk = tid >> stage;
            int off = tid & mask;
            int i0 = (blk << (stage + 1)) | off;
            int i1 = i0 + len;
            float u = s_x[i0], w = s_x[i1];
            s_x[i0] = u + w;
            s_x[i1] = u - w;
        }
        __syncthreads();
    }
    s_x[tid] *= 0.0625f;
    __syncthreads();

    int hw = tid >> 4;             // 0..15
    int lane16 = tid & 15;         // 0..15
    int col = blockIdx.x * 16 + hw; // 0..2047
    const float* xb = s_x + (lane16 << 4);
    float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
    float x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
    float x8 = xb[8], x9 = xb[9], x10 = xb[10], x11 = xb[11];
    float x12 = xb[12], x13 = xb[13], x14 = xb[14], x15 = xb[15];

    // Prefetch all 4 c-rows' uint4 codes in flight simultaneously!
    uint4 cp[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        cp[c] = reinterpret_cast<const uint4*>(codes + (int64_t)row * 256)[lane16];
    }

    float mix_acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        uint4 c16 = cp[c];
        float acc = s_lut[c16.x & 255u] * x0;
        acc = fmaf(s_lut[(c16.x >> 8) & 255u], x1, acc);
        acc = fmaf(s_lut[(c16.x >> 16) & 255u], x2, acc);
        acc = fmaf(s_lut[c16.x >> 24], x3, acc);
        acc = fmaf(s_lut[c16.y & 255u], x4, acc);
        acc = fmaf(s_lut[(c16.y >> 8) & 255u], x5, acc);
        acc = fmaf(s_lut[(c16.y >> 16) & 255u], x6, acc);
        acc = fmaf(s_lut[c16.y >> 24], x7, acc);
        acc = fmaf(s_lut[c16.z & 255u], x8, acc);
        acc = fmaf(s_lut[(c16.z >> 8) & 255u], x9, acc);
        acc = fmaf(s_lut[(c16.z >> 16) & 255u], x10, acc);
        acc = fmaf(s_lut[c16.z >> 24], x11, acc);
        acc = fmaf(s_lut[c16.w & 255u], x12, acc);
        acc = fmaf(s_lut[(c16.w >> 8) & 255u], x13, acc);
        acc = fmaf(s_lut[(c16.w >> 16) & 255u], x14, acc);
        acc = fmaf(s_lut[c16.w >> 24], x15, acc);
        #pragma unroll
        for (int s = 8; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s, 16);
        if (lane16 == 0) {
            float u = acc * __half2float(scales[row]);
            float sig = 1.0f / (1.0f + expf(-u));
            mix_acc = fmaf(sig, __bfloat162float(h_norm[row]), mix_acc);
        }
    }
    if (lane16 == 0) mixed_out[col] = __float2bfloat16(mix_acc * 0.25f);
}

// Fused Inline block16-RHT(256) + NVFP4R up_q [4*2048, 256] + HC Mix -> mixed_out[2048]!
// 128 blocks x 256 threads (16 cols/block) + 4-way prefetch!
__global__ void lamq_nvfp4r_gemv_n256_rht_mix_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    const int8_t* __restrict__ s_in,
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ bscales,
    const float* __restrict__ outer,
    const __nv_bfloat16* __restrict__ h_norm,
    __nv_bfloat16* __restrict__ mixed_out
) {
    __shared__ float s_x[256];
    int tid = threadIdx.x;
    int lane16 = tid & 15;
    float v = __bfloat162float(x_bf16[tid]) * (float)s_in[lane16];
    #pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, d, 16);
        v = (lane16 & d) ? (other - v) : (v + other);
    }
    s_x[tid] = v * 0.25f;
    __syncthreads();

    int hw = tid >> 4;
    int blk = lane16;
    int col = blockIdx.x * 16 + hw;
    float o = outer[0];
    const float* xb = s_x + (blk << 4);
    float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
    float x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
    float x8 = xb[8], x9 = xb[9], x10 = xb[10], x11 = xb[11];
    float x12 = xb[12], x13 = xb[13], x14 = xb[14], x15 = xb[15];

    uint2 cp[4];
    uint8_t sp[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        sp[c] = bscales[(int64_t)row * 16 + blk];
        cp[c] = reinterpret_cast<const uint2*>(codes + (int64_t)row * 128)[blk];
    }

    float mix_acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        float sc = decode_e4m3fn(sp[c]);
        uint32_t w0 = cp[c].x, w1 = cp[c].y;
        float bacc = decode_e2m1(w0 & 15u) * x0;
        bacc = fmaf(decode_e2m1((w0 >> 4) & 15u), x1, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 8) & 15u), x2, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 12) & 15u), x3, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 16) & 15u), x4, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 20) & 15u), x5, bacc);
        bacc = fmaf(decode_e2m1((w0 >> 24) & 15u), x6, bacc);
        bacc = fmaf(decode_e2m1(w0 >> 28), x7, bacc);
        bacc = fmaf(decode_e2m1(w1 & 15u), x8, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 4) & 15u), x9, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 8) & 15u), x10, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 12) & 15u), x11, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 16) & 15u), x12, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 20) & 15u), x13, bacc);
        bacc = fmaf(decode_e2m1((w1 >> 24) & 15u), x14, bacc);
        bacc = fmaf(decode_e2m1(w1 >> 28), x15, bacc);
        float acc = bacc * sc;
        #pragma unroll
        for (int s = 8; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s, 16);
        if (blk == 0) {
            float u = acc * o;
            float sig = 1.0f / (1.0f + expf(-u));
            mix_acc = fmaf(sig, __bfloat162float(h_norm[row]), mix_acc);
        }
    }
    if (blk == 0) mixed_out[col] = __float2bfloat16(mix_acc * 0.25f);
}

// Wave 16C: Fused Inline FWHT(256) + LM5 up_q [4*2048, 256] + HC Mix -> mixed_out[2048]!
// Unlocks 16/80 HC layers (14 attn_hc + 2 mlp_hc) that use FMT_LM5 up_q!
__global__ void lamq_lm5_gemv_n256_rht_mix_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,   // [256]
    const int8_t* __restrict__ s_in,            // [256]
    const uint32_t* __restrict__ codes,         // [8192, 40]
    const __half* __restrict__ scales,          // [8192]
    const float* __restrict__ lut,              // [32]
    const __nv_bfloat16* __restrict__ h_norm,   // [4 * 2048]
    __nv_bfloat16* __restrict__ mixed_out       // [2048]
) {
    __shared__ float s_lut[32];
    __shared__ float s_x[256];
    int tid = threadIdx.x;
    int lane = tid & 31;
    if (tid < 32) s_lut[tid] = __ldg(&lut[tid]);
    float v = __bfloat162float(x_bf16[tid]) * (float)s_in[tid];
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float other = __shfl_xor_sync(0xffffffffu, v, d);
        v = (lane & d) ? (other - v) : (v + other);
    }
    s_x[tid] = v;
    __syncthreads();
    for (int stage = 5; stage < 8; ++stage) {
        if (tid < 128) {
            int len = 1 << stage;
            int mask = len - 1;
            int blk = tid >> stage;
            int off = tid & mask;
            int i0 = (blk << (stage + 1)) | off;
            int i1 = i0 + len;
            float u = s_x[i0], w = s_x[i1];
            s_x[i0] = u + w;
            s_x[i1] = u - w;
        }
        __syncthreads();
    }
    s_x[tid] *= 0.0625f;
    __syncthreads();

    int hw = tid >> 4;              // 0..15
    int lane16 = tid & 15;          // 0..15
    int col = blockIdx.x * 16 + hw; // 0..2047
    const float* xb = s_x + (lane16 << 4);
    float x0 = xb[0], x1 = xb[1], x2 = xb[2], x3 = xb[3];
    float x4 = xb[4], x5 = xb[5], x6 = xb[6], x7 = xb[7];
    float x8 = xb[8], x9 = xb[9], x10 = xb[10], x11 = xb[11];
    float x12 = xb[12], x13 = xb[13], x14 = xb[14], x15 = xb[15];

    // 16 consecutive 5-bit codes = 80 bits = 2.5 uint32 words!
    int wi = (lane16 >> 1) * 5 + ((lane16 & 1) << 1);
    uint32_t off = (lane16 & 1) ? 16u : 0u;
    uint32_t off_hi = off + 8u;

    float mix_acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        const uint32_t* crow = codes + (int64_t)row * 40 + wi;
        uint32_t w0 = __ldg(&crow[0]);
        uint32_t w1 = __ldg(&crow[1]);
        uint32_t w2 = __ldg(&crow[2]);
        uint64_t a64 = (((uint64_t)w1 << 32) | (uint64_t)w0) >> off;
        uint64_t b64 = (((uint64_t)w2 << 32) | (uint64_t)w1) >> off_hi;
        float acc = s_lut[(uint32_t)(a64) & 31u] * x0;
        acc = fmaf(s_lut[(uint32_t)(a64 >> 5) & 31u], x1, acc);
        acc = fmaf(s_lut[(uint32_t)(a64 >> 10) & 31u], x2, acc);
        acc = fmaf(s_lut[(uint32_t)(a64 >> 15) & 31u], x3, acc);
        acc = fmaf(s_lut[(uint32_t)(a64 >> 20) & 31u], x4, acc);
        acc = fmaf(s_lut[(uint32_t)(a64 >> 25) & 31u], x5, acc);
        acc = fmaf(s_lut[(uint32_t)(a64 >> 30) & 31u], x6, acc);
        acc = fmaf(s_lut[(uint32_t)(a64 >> 35) & 31u], x7, acc);
        acc = fmaf(s_lut[(uint32_t)(b64) & 31u], x8, acc);
        acc = fmaf(s_lut[(uint32_t)(b64 >> 5) & 31u], x9, acc);
        acc = fmaf(s_lut[(uint32_t)(b64 >> 10) & 31u], x10, acc);
        acc = fmaf(s_lut[(uint32_t)(b64 >> 15) & 31u], x11, acc);
        acc = fmaf(s_lut[(uint32_t)(b64 >> 20) & 31u], x12, acc);
        acc = fmaf(s_lut[(uint32_t)(b64 >> 25) & 31u], x13, acc);
        acc = fmaf(s_lut[(uint32_t)(b64 >> 30) & 31u], x14, acc);
        acc = fmaf(s_lut[(uint32_t)(b64 >> 35) & 31u], x15, acc);
        #pragma unroll
        for (int s = 8; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s, 16);
        if (lane16 == 0) {
            float u = acc * __half2float(__ldg(&scales[row]));
            float sig = 1.0f / (1.0f + expf(-u));
            mix_acc = fmaf(sig, __bfloat162float(h_norm[row]), mix_acc);
        }
    }
    if (lane16 == 0) mixed_out[col] = __float2bfloat16(mix_acc * 0.25f);
}


// ============================================================================
// Wave M3 Opt 3 + Wave 16B: Fused 3-Kernel Batched HC for T=2..16 (MAX_T=8 or 16, Zero Extra VRAM!)
// ============================================================================
__global__ void qwen4_hc_rmsnorm_fwht8192_f32_batched_sm120_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [T, 8192]
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [T, 8192]
    float* __restrict__ x_rot_f32,              // [T, 8192]
    float eps
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int c = tid >> 7;
    int lt = tid & 127;
    int lw = lt >> 5;
    int lane = tid & 31;

    int64_t base = (int64_t)t * 8192;
    float hv[16];
    float ss = 0.0f;
    const __nv_bfloat16* hc = h_in + base + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float v = __bfloat162float(hc[lt + k * 128]);
        hv[k] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + base + c * 2048;
    const int8_t* sc = s_in + c * 2048;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float r = __bfloat162float(vb) * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, r, d);
            r = (lane & d) ? (other - r) : (r + other);
        }
        smem[c * 2048 + i] = r;
    }
    __syncthreads();

    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 4096; p += 512) {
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
    float inv_sq = rsqrtf(8192.0f);
    float* out_t = x_rot_f32 + base;
    #pragma unroll
    for (int i = tid; i < 8192; i += 512) {
        out_t[i] = smem[i] * inv_sq;
    }
}

__global__ void qwen4_hc_combine_rmsnorm_fwht8192_f32_batched_sm120_kernel(
    __nv_bfloat16* __restrict__ h_inout,        // [T, 8192]
    const __nv_bfloat16* __restrict__ sub_out,  // [T, 2048]
    const __nv_bfloat16* __restrict__ inj,      // [T, 4]
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [T, 8192]
    float* __restrict__ x_rot_f32,              // [T, 8192]
    float eps
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int c = tid >> 7;
    int lt = tid & 127;
    int lw = lt >> 5;
    int lane = tid & 31;

    int64_t base = (int64_t)t * 8192;
    float inj_c = __bfloat162float(inj[(int64_t)t * 4 + c]);
    const __nv_bfloat16* so = sub_out + (int64_t)t * 2048;
    __nv_bfloat16* hc = h_inout + base + c * 2048;

    float hv[16];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = __bfloat162float(hc[i]) + inj_c * __bfloat162float(so[i]);
        __nv_bfloat16 vb_h = __float2bfloat16(v);
        hc[i] = vb_h;
        float vf = __bfloat162float(vb_h);
        hv[k] = vf;
        ss = fmaf(vf, vf, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + base + c * 2048;
    const int8_t* sc = s_in + c * 2048;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float r = __bfloat162float(vb) * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, r, d);
            r = (lane & d) ? (other - r) : (r + other);
        }
        smem[c * 2048 + i] = r;
    }
    __syncthreads();

    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 4096; p += 512) {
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
    float inv_sq = rsqrtf(8192.0f);
    float* out_t = x_rot_f32 + base;
    #pragma unroll
    for (int i = tid; i < 8192; i += 512) {
        out_t[i] = smem[i] * inv_sq;
    }
}

template <int MAX_T>
__global__ void lamq_lm8_gemm_wide_u4_silu_batched_kernel(
    const float* __restrict__ x_rot,            // [T, N]
    const uint8_t* __restrict__ codes,          // [M, N]
    const __half* __restrict__ scales,          // [M]
    const float* __restrict__ lut,              // [256]
    __nv_bfloat16* __restrict__ y_bf16,         // [T, M]
    int M, int N, int T, float inv_c,
    const __nv_bfloat16* __restrict__ h_norm,   // [T, N]
    const __nv_bfloat16* __restrict__ W_inj,    // [4, N]
    __nv_bfloat16* __restrict__ inj_out         // [T, 4] or nullptr
) {
    __shared__ float s_lut[256];
    __shared__ float s_red[MAX_T][4];
    int row = blockIdx.x;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (row >= M) {
        int irow = row - M;
        if (irow >= 4 || inj_out == nullptr) return;
        const uint4* w8 = reinterpret_cast<const uint4*>(W_inj + (int64_t)irow * N);
        int n8 = N >> 3;
        float acc[MAX_T];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int i = threadIdx.x; i < n8; i += 128) {
            uint4 wv = __ldg(&w8[i]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf0 = __bfloat1622float2(wb[0]);
            float2 wf1 = __bfloat1622float2(wb[1]);
            float2 wf2 = __bfloat1622float2(wb[2]);
            float2 wf3 = __bfloat1622float2(wb[3]);
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t >= T) break;
                uint4 xv = reinterpret_cast<const uint4*>(h_norm + (int64_t)t * N)[i];
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 xf0 = __bfloat1622float2(xb[0]);
                float2 xf1 = __bfloat1622float2(xb[1]);
                float2 xf2 = __bfloat1622float2(xb[2]);
                float2 xf3 = __bfloat1622float2(xb[3]);
                float a = acc[t];
                a = fmaf(wf0.x, xf0.x, a); a = fmaf(wf0.y, xf0.y, a);
                a = fmaf(wf1.x, xf1.x, a); a = fmaf(wf1.y, xf1.y, a);
                a = fmaf(wf2.x, xf2.x, a); a = fmaf(wf2.y, xf2.y, a);
                a = fmaf(wf3.x, xf3.x, a); a = fmaf(wf3.y, xf3.y, a);
                acc[t] = a;
            }
        }
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= T) break;
            float a = acc[t];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) s_red[t][warp] = a;
        }
        __syncthreads();
        if (threadIdx.x < T) {
            int t = threadIdx.x;
            float ir = __bfloat162float(__float2bfloat16(s_red[t][0] + s_red[t][1] + s_red[t][2] + s_red[t][3]));
            float sig = 1.0f / (1.0f + expf(-(ir * 0.25f)));
            inj_out[(int64_t)t * 4 + irow] = __float2bfloat16(2.0f * sig);
        }
        return;
    }
    for (int i = threadIdx.x; i < 256; i += 128) s_lut[i] = lut[i];
    __syncthreads();
    const uint4* crow16 = reinterpret_cast<const uint4*>(codes + (int64_t)row * N);
    int n16 = N >> 4;
    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
    for (int i = threadIdx.x; i < n16; i += 128) {
        uint4 c = __ldg(&crow16[i]);
        float w0 = s_lut[c.x & 255u], w1 = s_lut[(c.x >> 8) & 255u], w2 = s_lut[(c.x >> 16) & 255u], w3 = s_lut[c.x >> 24];
        float w4 = s_lut[c.y & 255u], w5 = s_lut[(c.y >> 8) & 255u], w6 = s_lut[(c.y >> 16) & 255u], w7 = s_lut[c.y >> 24];
        float w8 = s_lut[c.z & 255u], w9 = s_lut[(c.z >> 8) & 255u], w10 = s_lut[(c.z >> 16) & 255u], w11 = s_lut[c.z >> 24];
        float w12 = s_lut[c.w & 255u], w13 = s_lut[(c.w >> 8) & 255u], w14 = s_lut[(c.w >> 16) & 255u], w15 = s_lut[c.w >> 24];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= T) break;
            const float4* xr4 = reinterpret_cast<const float4*>(x_rot + (int64_t)t * N);
            float4 x0 = xr4[4 * i + 0], x1 = xr4[4 * i + 1], x2 = xr4[4 * i + 2], x3 = xr4[4 * i + 3];
            float a = acc[t];
            a = fmaf(w0, x0.x, a); a = fmaf(w1, x0.y, a); a = fmaf(w2, x0.z, a); a = fmaf(w3, x0.w, a);
            a = fmaf(w4, x1.x, a); a = fmaf(w5, x1.y, a); a = fmaf(w6, x1.z, a); a = fmaf(w7, x1.w, a);
            a = fmaf(w8, x2.x, a); a = fmaf(w9, x2.y, a); a = fmaf(w10, x2.z, a); a = fmaf(w11, x2.w, a);
            a = fmaf(w12, x3.x, a); a = fmaf(w13, x3.y, a); a = fmaf(w14, x3.z, a); a = fmaf(w15, x3.w, a);
            acc[t] = a;
        }
    }
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= T) break;
        float a = acc[t];
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
        if (lane == 0) s_red[t][warp] = a;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        int t = threadIdx.x;
        float sc = __half2float(scales[row]) * inv_c;
        float v = (s_red[t][0] + s_red[t][1] + s_red[t][2] + s_red[t][3]) * sc;
        y_bf16[(int64_t)t * M + row] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}

template <int MAX_T>
__global__ void lamq_lm5_gemm_n8192_silu_batched_kernel(
    const float* __restrict__ x_rot,            // [T, 8192]
    const uint32_t* __restrict__ codes,         // [M, 1280]
    const __half* __restrict__ scales,          // [M]
    const float* __restrict__ lut,              // [32]
    __nv_bfloat16* __restrict__ y_bf16,         // [T, M]
    int M, int T, float inv_c,
    const __nv_bfloat16* __restrict__ h_norm,   // [T, 8192]
    const __nv_bfloat16* __restrict__ W_inj,    // [4, 8192]
    __nv_bfloat16* __restrict__ inj_out         // [T, 4] or nullptr
) {
    __shared__ float s_lut[32];
    __shared__ uint32_t s_c[1280];
    __shared__ float s_red[MAX_T][8];
    int row = blockIdx.x;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (row >= M) {
        int irow = row - M;
        if (irow >= 4 || inj_out == nullptr) return;
        if (threadIdx.x < 128) {
            const uint4* w8 = reinterpret_cast<const uint4*>(W_inj + (int64_t)irow * 8192);
            float acc[MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int i = threadIdx.x; i < 1024; i += 128) {
                uint4 wv = __ldg(&w8[i]);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
                float2 wf0 = __bfloat1622float2(wb[0]);
                float2 wf1 = __bfloat1622float2(wb[1]);
                float2 wf2 = __bfloat1622float2(wb[2]);
                float2 wf3 = __bfloat1622float2(wb[3]);
                #pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t >= T) break;
                    uint4 xv = reinterpret_cast<const uint4*>(h_norm + (int64_t)t * 8192)[i];
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float2 xf0 = __bfloat1622float2(xb[0]);
                    float2 xf1 = __bfloat1622float2(xb[1]);
                    float2 xf2 = __bfloat1622float2(xb[2]);
                    float2 xf3 = __bfloat1622float2(xb[3]);
                    float a = acc[t];
                    a = fmaf(wf0.x, xf0.x, a); a = fmaf(wf0.y, xf0.y, a);
                    a = fmaf(wf1.x, xf1.x, a); a = fmaf(wf1.y, xf1.y, a);
                    a = fmaf(wf2.x, xf2.x, a); a = fmaf(wf2.y, xf2.y, a);
                    a = fmaf(wf3.x, xf3.x, a); a = fmaf(wf3.y, xf3.y, a);
                    acc[t] = a;
                }
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t >= T) break;
                float a = acc[t];
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
                if (lane == 0) s_red[t][warp] = a;
            }
        }
        __syncthreads();
        if (threadIdx.x < T) {
            int t = threadIdx.x;
            float ir = __bfloat162float(__float2bfloat16(s_red[t][0] + s_red[t][1] + s_red[t][2] + s_red[t][3]));
            float sig = 1.0f / (1.0f + expf(-(ir * 0.25f)));
            inj_out[(int64_t)t * 4 + irow] = __float2bfloat16(2.0f * sig);
        }
        return;
    }
    if (threadIdx.x < 32) s_lut[threadIdx.x] = lut[threadIdx.x];
    const uint4* crow4 = reinterpret_cast<const uint4*>(codes + (int64_t)row * 1280);
    uint4* sc4 = reinterpret_cast<uint4*>(s_c);
    for (int i = threadIdx.x; i < 320; i += 256) sc4[i] = __ldg(&crow4[i]);
    __syncthreads();
    int base_w = threadIdx.x * 5;
    uint32_t w0 = s_c[base_w], w1 = s_c[base_w + 1], w2 = s_c[base_w + 2], w3 = s_c[base_w + 3], w4 = s_c[base_w + 4];
    for (int t = 0; t < T; ++t) {
        float acc = dot_32x5_regs(
            w0, w1, w2, w3, w4,
            reinterpret_cast<const float4*>(x_rot + (int64_t)t * 8192 + threadIdx.x * 32), s_lut);
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
        if (lane == 0) s_red[t][warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        int t = threadIdx.x;
        float sum = s_red[t][0] + s_red[t][1] + s_red[t][2] + s_red[t][3]
                  + s_red[t][4] + s_red[t][5] + s_red[t][6] + s_red[t][7];
        float v = sum * __half2float(scales[row]) * inv_c;
        y_bf16[(int64_t)t * M + row] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}

template <int MAX_T>
__global__ void lamq_lm8_gemm_n256_rht_mix_batched_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,   // [T, 256]
    const int8_t* __restrict__ s_in,            // [256]
    const uint8_t* __restrict__ codes,          // [8192, 256]
    const __half* __restrict__ scales,          // [8192]
    const float* __restrict__ lut,              // [256]
    const __nv_bfloat16* __restrict__ h_norm,   // [T, 8192]
    __nv_bfloat16* __restrict__ mixed_out,      // [T, 2048]
    int T
) {
    __shared__ float s_lut[256];
    __shared__ float s_x[MAX_T][256];
    int tid = threadIdx.x;
    int lane = tid & 31;
    s_lut[tid] = lut[tid];
    float si = (float)s_in[tid];
    for (int t = 0; t < T; ++t) {
        float v = __bfloat162float(x_bf16[(int64_t)t * 256 + tid]) * si;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = (lane & d) ? (other - v) : (v + other);
        }
        s_x[t][tid] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int stage = 5; stage < 8; ++stage) {
        if (tid < 128) {
            int len = 1 << stage;
            int mask = len - 1;
            int blk = tid >> stage;
            int off = tid & mask;
            int i0 = (blk << (stage + 1)) | off;
            int i1 = i0 + len;
            for (int t = 0; t < T; ++t) {
                float u = s_x[t][i0], w = s_x[t][i1];
                s_x[t][i0] = u + w;
                s_x[t][i1] = u - w;
            }
        }
        __syncthreads();
    }
    for (int t = 0; t < T; ++t) s_x[t][tid] *= 0.0625f;
    __syncthreads();

    int hw = tid >> 4;
    int lane16 = tid & 15;
    int col = blockIdx.x * 16 + hw;

    uint4 cp[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        cp[c] = __ldg(&reinterpret_cast<const uint4*>(codes + (int64_t)row * 256)[lane16]);
    }

    float mix_acc = 0.0f;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        uint4 c16 = cp[c];
        float w0 = s_lut[c16.x & 255u], w1 = s_lut[(c16.x >> 8) & 255u], w2 = s_lut[(c16.x >> 16) & 255u], w3 = s_lut[c16.x >> 24];
        float w4 = s_lut[c16.y & 255u], w5 = s_lut[(c16.y >> 8) & 255u], w6 = s_lut[(c16.y >> 16) & 255u], w7 = s_lut[c16.y >> 24];
        float w8 = s_lut[c16.z & 255u], w9 = s_lut[(c16.z >> 8) & 255u], w10 = s_lut[(c16.z >> 16) & 255u], w11 = s_lut[c16.z >> 24];
        float w12 = s_lut[c16.w & 255u], w13 = s_lut[(c16.w >> 8) & 255u], w14 = s_lut[(c16.w >> 16) & 255u], w15 = s_lut[c16.w >> 24];
        float sc = __half2float(__ldg(&scales[row]));
        float u_my = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float4* xb4 = reinterpret_cast<const float4*>(&s_x[t][lane16 << 4]);
            float4 x0 = xb4[0], x1 = xb4[1], x2 = xb4[2], x3 = xb4[3];
            float acc = w0 * x0.x;
            acc = fmaf(w1, x0.y, acc); acc = fmaf(w2, x0.z, acc); acc = fmaf(w3, x0.w, acc);
            acc = fmaf(w4, x1.x, acc); acc = fmaf(w5, x1.y, acc); acc = fmaf(w6, x1.z, acc); acc = fmaf(w7, x1.w, acc);
            acc = fmaf(w8, x2.x, acc); acc = fmaf(w9, x2.y, acc); acc = fmaf(w10, x2.z, acc); acc = fmaf(w11, x2.w, acc);
            acc = fmaf(w12, x3.x, acc); acc = fmaf(w13, x3.y, acc); acc = fmaf(w14, x3.z, acc); acc = fmaf(w15, x3.w, acc);
            #pragma unroll
            for (int s = 8; s > 0; s >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, s, 16);
            if (lane16 == t) u_my = acc;
        }
        if (lane16 < T) {
            float u = u_my * sc;
            float sig = 1.0f / (1.0f + expf(-u));
            mix_acc = fmaf(sig, __bfloat162float(__ldg(&h_norm[(int64_t)lane16 * 8192 + row])), mix_acc);
        }
    }
    if (lane16 < T) {
        mixed_out[(int64_t)lane16 * 2048 + col] = __float2bfloat16(mix_acc * 0.25f);
    }
}

template <int MAX_T>
__global__ void lamq_nvfp4r_gemm_n256_rht_mix_batched_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,   // [T, 256]
    const int8_t* __restrict__ s_in,            // [16]
    const uint8_t* __restrict__ codes,          // [8192, 128]
    const uint8_t* __restrict__ bscales,        // [8192, 16]
    const float* __restrict__ outer,            // [1]
    const __nv_bfloat16* __restrict__ h_norm,   // [T, 8192]
    __nv_bfloat16* __restrict__ mixed_out,      // [T, 2048]
    int T
) {
    __shared__ float s_x[MAX_T][256];
    int tid = threadIdx.x;
    int lane16 = tid & 15;
    float si = (float)s_in[lane16];
    for (int t = 0; t < T; ++t) {
        float v = __bfloat162float(x_bf16[(int64_t)t * 256 + tid]) * si;
        #pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d, 16);
            v = (lane16 & d) ? (other - v) : (v + other);
        }
        s_x[t][tid] = v * 0.25f;
    }
    __syncthreads();

    int hw = tid >> 4;
    int blk = lane16;
    int col = blockIdx.x * 16 + hw;
    float o = outer[0];

    uint2 cp[4];
    uint8_t sp[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        sp[c] = __ldg(&bscales[(int64_t)row * 16 + blk]);
        cp[c] = __ldg(&reinterpret_cast<const uint2*>(codes + (int64_t)row * 128)[blk]);
    }

    float mix_acc = 0.0f;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        float sc = decode_e4m3fn(sp[c]);
        uint32_t w0 = cp[c].x, w1 = cp[c].y;
        float e0 = decode_e2m1(w0 & 15u), e1 = decode_e2m1((w0 >> 4) & 15u), e2 = decode_e2m1((w0 >> 8) & 15u), e3 = decode_e2m1((w0 >> 12) & 15u);
        float e4 = decode_e2m1((w0 >> 16) & 15u), e5 = decode_e2m1((w0 >> 20) & 15u), e6 = decode_e2m1((w0 >> 24) & 15u), e7 = decode_e2m1(w0 >> 28);
        float e8 = decode_e2m1(w1 & 15u), e9 = decode_e2m1((w1 >> 4) & 15u), e10 = decode_e2m1((w1 >> 8) & 15u), e11 = decode_e2m1((w1 >> 12) & 15u);
        float e12 = decode_e2m1((w1 >> 16) & 15u), e13 = decode_e2m1((w1 >> 20) & 15u), e14 = decode_e2m1((w1 >> 24) & 15u), e15 = decode_e2m1(w1 >> 28);
        float u_my = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float4* xb4 = reinterpret_cast<const float4*>(&s_x[t][blk << 4]);
            float4 x0 = xb4[0], x1 = xb4[1], x2 = xb4[2], x3 = xb4[3];
            float bacc = e0 * x0.x;
            bacc = fmaf(e1, x0.y, bacc); bacc = fmaf(e2, x0.z, bacc); bacc = fmaf(e3, x0.w, bacc);
            bacc = fmaf(e4, x1.x, bacc); bacc = fmaf(e5, x1.y, bacc); bacc = fmaf(e6, x1.z, bacc); bacc = fmaf(e7, x1.w, bacc);
            bacc = fmaf(e8, x2.x, bacc); bacc = fmaf(e9, x2.y, bacc); bacc = fmaf(e10, x2.z, bacc); bacc = fmaf(e11, x2.w, bacc);
            bacc = fmaf(e12, x3.x, bacc); bacc = fmaf(e13, x3.y, bacc); bacc = fmaf(e14, x3.z, bacc); bacc = fmaf(e15, x3.w, bacc);
            float acc = bacc * sc;
            #pragma unroll
            for (int s = 8; s > 0; s >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, s, 16);
            if (blk == t) u_my = acc;
        }
        if (blk < T) {
            float u = u_my * o;
            float sig = 1.0f / (1.0f + expf(-u));
            mix_acc = fmaf(sig, __bfloat162float(__ldg(&h_norm[(int64_t)blk * 8192 + row])), mix_acc);
        }
    }
    if (blk < T) {
        mixed_out[(int64_t)blk * 2048 + col] = __float2bfloat16(mix_acc * 0.25f);
    }
}

// Wave 16C: Batched Fused Inline FWHT(256) + LM5 up_q [4*2048, 256] + HC Mix -> mixed_out[T, 2048]!
template <int MAX_T>
__global__ void lamq_lm5_gemm_n256_rht_mix_batched_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,   // [T, 256]
    const int8_t* __restrict__ s_in,            // [256]
    const uint32_t* __restrict__ codes,         // [8192, 40]
    const __half* __restrict__ scales,          // [8192]
    const float* __restrict__ lut,              // [32]
    const __nv_bfloat16* __restrict__ h_norm,   // [T, 8192]
    __nv_bfloat16* __restrict__ mixed_out,      // [T, 2048]
    int T
) {
    __shared__ float s_lut[32];
    __shared__ float s_x[MAX_T][256];
    int tid = threadIdx.x;
    int lane = tid & 31;
    if (tid < 32) s_lut[tid] = __ldg(&lut[tid]);
    float si = (float)s_in[tid];
    for (int t = 0; t < T; ++t) {
        float v = __bfloat162float(x_bf16[(int64_t)t * 256 + tid]) * si;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = (lane & d) ? (other - v) : (v + other);
        }
        s_x[t][tid] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int stage = 5; stage < 8; ++stage) {
        if (tid < 128) {
            int len = 1 << stage;
            int mask = len - 1;
            int blk = tid >> stage;
            int off = tid & mask;
            int i0 = (blk << (stage + 1)) | off;
            int i1 = i0 + len;
            for (int t = 0; t < T; ++t) {
                float u = s_x[t][i0], w = s_x[t][i1];
                s_x[t][i0] = u + w;
                s_x[t][i1] = u - w;
            }
        }
        __syncthreads();
    }
    for (int t = 0; t < T; ++t) s_x[t][tid] *= 0.0625f;
    __syncthreads();

    int hw = tid >> 4;
    int lane16 = tid & 15;
    int col = blockIdx.x * 16 + hw;
    int wi = (lane16 >> 1) * 5 + ((lane16 & 1) << 1);
    uint32_t off = (lane16 & 1) ? 16u : 0u;
    uint32_t off_hi = off + 8u;

    float mix_acc = 0.0f;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        int row = c * 2048 + col;
        const uint32_t* crow = codes + (int64_t)row * 40 + wi;
        uint32_t u0 = __ldg(&crow[0]);
        uint32_t u1 = __ldg(&crow[1]);
        uint32_t u2 = __ldg(&crow[2]);
        uint64_t a64 = (((uint64_t)u1 << 32) | (uint64_t)u0) >> off;
        uint64_t b64 = (((uint64_t)u2 << 32) | (uint64_t)u1) >> off_hi;
        float w0 = s_lut[(uint32_t)(a64) & 31u],       w1 = s_lut[(uint32_t)(a64 >> 5) & 31u];
        float w2 = s_lut[(uint32_t)(a64 >> 10) & 31u], w3 = s_lut[(uint32_t)(a64 >> 15) & 31u];
        float w4 = s_lut[(uint32_t)(a64 >> 20) & 31u], w5 = s_lut[(uint32_t)(a64 >> 25) & 31u];
        float w6 = s_lut[(uint32_t)(a64 >> 30) & 31u], w7 = s_lut[(uint32_t)(a64 >> 35) & 31u];
        float w8 = s_lut[(uint32_t)(b64) & 31u],       w9 = s_lut[(uint32_t)(b64 >> 5) & 31u];
        float w10 = s_lut[(uint32_t)(b64 >> 10) & 31u], w11 = s_lut[(uint32_t)(b64 >> 15) & 31u];
        float w12 = s_lut[(uint32_t)(b64 >> 20) & 31u], w13 = s_lut[(uint32_t)(b64 >> 25) & 31u];
        float w14 = s_lut[(uint32_t)(b64 >> 30) & 31u], w15 = s_lut[(uint32_t)(b64 >> 35) & 31u];
        float sc = __half2float(__ldg(&scales[row]));
        float u_my = 0.0f;
        for (int t = 0; t < T; ++t) {
            const float4* xb4 = reinterpret_cast<const float4*>(&s_x[t][lane16 << 4]);
            float4 x0 = xb4[0], x1 = xb4[1], x2 = xb4[2], x3 = xb4[3];
            float acc = w0 * x0.x;
            acc = fmaf(w1, x0.y, acc); acc = fmaf(w2, x0.z, acc); acc = fmaf(w3, x0.w, acc);
            acc = fmaf(w4, x1.x, acc); acc = fmaf(w5, x1.y, acc); acc = fmaf(w6, x1.z, acc); acc = fmaf(w7, x1.w, acc);
            acc = fmaf(w8, x2.x, acc); acc = fmaf(w9, x2.y, acc); acc = fmaf(w10, x2.z, acc); acc = fmaf(w11, x2.w, acc);
            acc = fmaf(w12, x3.x, acc); acc = fmaf(w13, x3.y, acc); acc = fmaf(w14, x3.z, acc); acc = fmaf(w15, x3.w, acc);
            #pragma unroll
            for (int s = 8; s > 0; s >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, s, 16);
            if (lane16 == t) u_my = acc;
        }
        if (lane16 < T) {
            float u = u_my * sc;
            float sig = 1.0f / (1.0f + expf(-u));
            mix_acc = fmaf(sig, __bfloat162float(__ldg(&h_norm[(int64_t)lane16 * 8192 + row])), mix_acc);
        }
    }
    if (lane16 < T) {
        mixed_out[(int64_t)lane16 * 2048 + col] = __float2bfloat16(mix_acc * 0.25f);
    }
}

// Fused HC Combine (h = h + inj * delta) + RMSNorm(4x2048) + FWHT(8192) -> d_h, d_h_norm, d_f32_a
// Eliminates 40x qwen4_hc_combine_sm120_kernel launches + 40x 16KB d_h global reads!
__global__ void qwen4_hc_combine_rmsnorm_fwht8192_sm120_kernel(
    __nv_bfloat16* __restrict__ h_inout,        // [8192] updated in-place
    const __nv_bfloat16* __restrict__ delta,    // [2048]
    const __nv_bfloat16* __restrict__ inj,      // [4]
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [8192]
    float* __restrict__ x_rot_out,              // [8192]
    float eps
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    int tid = threadIdx.x;
    int c = tid >> 7;        // 0..3
    int lt = tid & 127;      // 0..127
    int lw = lt >> 5;        // 0..3
    int lane = tid & 31;

    float iv = __bfloat162float(inj[c]);
    float hv[16];
    float ss = 0.0f;
    __nv_bfloat16* hc = h_inout + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float h_old = __bfloat162float(hc[i]);
        float d = __bfloat162float(delta[i]);
        __nv_bfloat16 h_new_bf = __float2bfloat16(fmaf(iv, d, h_old));
        hc[i] = h_new_bf;
        float v = __bfloat162float(h_new_bf);
        hv[k] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + c * 2048;
    const int8_t* sc = s_in + c * 2048;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float r = __bfloat162float(vb) * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, r, d);
            r = (lane & d) ? (other - r) : (r + other);
        }
        smem[c * 2048 + i] = r;
    }
    __syncthreads();

    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 4096; p += 512) {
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
    float inv_sq = rsqrtf(8192.0f);
    float4* out4 = reinterpret_cast<float4*>(x_rot_out);
    const float4* sm4 = reinterpret_cast<const float4*>(smem);
    #pragma unroll
    for (int i = tid; i < 2048; i += 512) {
        float4 v = sm4[i];
        out4[i] = make_float4(v.x * inv_sq, v.y * inv_sq, v.z * inv_sq, v.w * inv_sq);
    }
}

// Fused MoE Reduce + Shared Expert + HC Combine + Next-Layer Attn HC RMSNorm(4x2048) + FWHT(8192)
// Eliminates 38x qwen4_moe_reduce_hc_combine launches + 38x 16KB d_h global reads, 100% bit-exact!
__global__ void qwen4_moe_reduce_hc_combine_rmsnorm_fwht8192_sm120_kernel(
    const float* __restrict__ dn_out,           // [8, 2048]
    const float* __restrict__ topk_w,           // [8]
    const float* __restrict__ sh_out,           // [2048]
    const float* __restrict__ sh_gate,          // [1]
    __nv_bfloat16* __restrict__ h_inout,        // [8192] updated in-place
    const __nv_bfloat16* __restrict__ inj,      // [4]
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [8192]
    float* __restrict__ x_rot_out,              // [8192]
    float eps
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    int tid = threadIdx.x;

    // Phase 1: All 512 threads compute delta[0..2047] (4 elems/thread, coalesced) into smem[0..2047]
    float sg = sh_gate[0];
    float tw[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) tw[k] = topk_w[k];
    #pragma unroll
    for (int h = tid; h < 2048; h += 512) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dk = __bfloat162float(__float2bfloat16(dn_out[k * 2048 + h]));
            acc = fmaf(tw[k], dk, acc);
        }
        float sh = __bfloat162float(__float2bfloat16(sh_out[h])) * sg;
        float d = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(acc)) + __bfloat162float(__float2bfloat16(sh))));
        smem[h] = d;
    }
    __syncthreads();

    // Phase 2: HC Combine (in-place update of d_h) + RMSNorm sum-of-squares (bit-exact 4 warps/channel)
    int c = tid >> 7;        // 0..3
    int lt = tid & 127;      // 0..127
    int lw = lt >> 5;        // 0..3
    int lane = tid & 31;

    float iv = __bfloat162float(inj[c]);
    float hv[16];
    float ss = 0.0f;
    __nv_bfloat16* hc = h_inout + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float h_old = __bfloat162float(hc[i]);
        float d = smem[i];
        __nv_bfloat16 h_new_bf = __float2bfloat16(fmaf(iv, d, h_old));
        hc[i] = h_new_bf;
        float v = __bfloat162float(h_new_bf);
        hv[k] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    // Phase 3: RMSNorm output + 5-stage warp-shuffle FWHT into smem[0..8191]
    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + c * 2048;
    const int8_t* sc = s_in + c * 2048;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float r = __bfloat162float(vb) * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, r, d);
            r = (lane & d) ? (other - r) : (r + other);
        }
        smem[c * 2048 + i] = r;
    }
    __syncthreads();

    // Phase 4: Remaining 8 FWHT stages (5..12) + scale 1/sqrt(8192)
    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 4096; p += 512) {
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
    float inv_sq = rsqrtf(8192.0f);
    float4* out4 = reinterpret_cast<float4*>(x_rot_out);
    const float4* sm4 = reinterpret_cast<const float4*>(smem);
    #pragma unroll
    for (int i = tid; i < 2048; i += 512) {
        float4 v = sm4[i];
        out4[i] = make_float4(v.x * inv_sq, v.y * inv_sq, v.z * inv_sq, v.w * inv_sq);
    }
}

// Wave 16D Opt 1A: Batched (T=2..16 verify) Fused MoE Reduce + HC Combine + Next-Layer Attn HC RMSNorm + FWHT8192 (F32 out)
// Grid: T, Block: 512 — eliminates 38 launches + 38x T*16KB d_h global re-reads per verify step, 100% bit-exact!
__global__ void qwen4_moe_reduce_hc_combine_rmsnorm_fwht8192_f32_batched_sm120_kernel(
    const float* __restrict__ dn_out,           // [T, 8, 2048]
    const float* __restrict__ topk_w,           // [T, 8]
    const float* __restrict__ sh_out,           // [T, 2048]
    const float* __restrict__ sh_gate,          // [T]
    __nv_bfloat16* __restrict__ h_inout,        // [T, 8192] updated in-place
    const __nv_bfloat16* __restrict__ inj,      // [T, 4]
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [T, 8192]
    float* __restrict__ x_rot_out,              // [T, 8192]
    float eps
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    int t = blockIdx.x;
    int tid = threadIdx.x;

    // Phase 1: delta[0..2047] for token t into smem[0..2047]
    float sg = sh_gate[t];
    float tw[8];
    const float* tw_t = topk_w + (int64_t)t * 8;
    const float* dn_t = dn_out + (int64_t)t * 8 * 2048;
    const float* sh_t = sh_out + (int64_t)t * 2048;
    #pragma unroll
    for (int k = 0; k < 8; ++k) tw[k] = tw_t[k];
    #pragma unroll
    for (int h = tid; h < 2048; h += 512) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dk = __bfloat162float(__float2bfloat16(dn_t[k * 2048 + h]));
            acc = fmaf(tw[k], dk, acc);
        }
        float sh = __bfloat162float(__float2bfloat16(sh_t[h])) * sg;
        float d = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(acc)) + __bfloat162float(__float2bfloat16(sh))));
        smem[h] = d;
    }
    __syncthreads();

    // Phase 2: HC Combine (in-place update of d_h[t]) + RMSNorm sum-of-squares
    int c = tid >> 7;
    int lt = tid & 127;
    int lw = lt >> 5;
    int lane = tid & 31;

    int64_t base = (int64_t)t * 8192;
    float iv = __bfloat162float(inj[(int64_t)t * 4 + c]);
    float hv[16];
    float ss = 0.0f;
    __nv_bfloat16* hc = h_inout + base + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float h_old = __bfloat162float(hc[i]);
        float d = smem[i];
        __nv_bfloat16 h_new_bf = __float2bfloat16(fmaf(iv, d, h_old));
        hc[i] = h_new_bf;
        float v = __bfloat162float(h_new_bf);
        hv[k] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    // Phase 3: RMSNorm output + 5-stage warp-shuffle FWHT into smem[0..8191]
    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + base + c * 2048;
    const int8_t* sc = s_in + c * 2048;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float r = __bfloat162float(vb) * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, r, d);
            r = (lane & d) ? (other - r) : (r + other);
        }
        smem[c * 2048 + i] = r;
    }
    __syncthreads();

    // Phase 4: Remaining 8 FWHT stages (5..12) + scale 1/sqrt(8192)
    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 4096; p += 512) {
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
    float inv_sq = rsqrtf(8192.0f);
    float4* out4 = reinterpret_cast<float4*>(x_rot_out + base);
    const float4* sm4 = reinterpret_cast<const float4*>(smem);
    #pragma unroll
    for (int i = tid; i < 2048; i += 512) {
        float4 v = sm4[i];
        out4[i] = make_float4(v.x * inv_sq, v.y * inv_sq, v.z * inv_sq, v.w * inv_sq);
    }
}

// Wave 16D Opt 1B: Batched (T>16 prefill) Fused MoE Reduce + HC Combine + Next-Layer Attn HC RMSNorm + FWHT8192 (BF16 out) + block_inject
// Grid: T, Block: 512 — eliminates 38 launches + 2.43 GB/4K-chunk d_h global re-reads!
// Note: inj and inj_out may alias (inj is fully read into registers before __syncthreads() preceding inj_out write).
__global__ void qwen4_moe_reduce_hc_combine_rmsnorm_fwht8192_bf16_batched_sm120_kernel(
    const float* __restrict__ dn_out,           // [T, 8, 2048]
    const float* __restrict__ topk_w,           // [T, 8]
    const float* __restrict__ sh_out,           // [T, 2048]
    const float* __restrict__ sh_gate,          // [T]
    __nv_bfloat16* __restrict__ h_inout,        // [T, 8192] updated in-place
    const __nv_bfloat16* inj,                   // [T, 4] (may alias inj_out)
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [T, 8192]
    __nv_bfloat16* __restrict__ x_rot_bf16,     // [T, 8192]
    float eps,
    const __nv_bfloat16* __restrict__ block_inject, // [4, 8192]
    __nv_bfloat16* inj_out                      // [T, 4] (may alias inj)
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    __shared__ float s_inj[4][16];
    int t = blockIdx.x;
    int tid = threadIdx.x;

    // Phase 1: delta[0..2047] for token t into smem[0..2047]
    float sg = sh_gate[t];
    float tw[8];
    const float* tw_t = topk_w + (int64_t)t * 8;
    const float* dn_t = dn_out + (int64_t)t * 8 * 2048;
    const float* sh_t = sh_out + (int64_t)t * 2048;
    #pragma unroll
    for (int k = 0; k < 8; ++k) tw[k] = tw_t[k];
    #pragma unroll
    for (int h = tid; h < 2048; h += 512) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float dk = __bfloat162float(__float2bfloat16(dn_t[k * 2048 + h]));
            acc = fmaf(tw[k], dk, acc);
        }
        float sh = __bfloat162float(__float2bfloat16(sh_t[h])) * sg;
        float d = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(acc)) + __bfloat162float(__float2bfloat16(sh))));
        smem[h] = d;
    }
    __syncthreads();

    // Phase 2: HC Combine (in-place update of d_h[t]) + RMSNorm sum-of-squares
    int c = tid >> 7;
    int lt = tid & 127;
    int lw = lt >> 5;
    int lane = tid & 31;
    int warp = tid >> 5;

    int64_t base = (int64_t)t * 8192;
    float iv = __bfloat162float(inj[(int64_t)t * 4 + c]);
    float hv[16];
    float ss = 0.0f;
    __nv_bfloat16* hc = h_inout + base + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float h_old = __bfloat162float(hc[i]);
        float d = smem[i];
        __nv_bfloat16 h_new_bf = __float2bfloat16(fmaf(iv, d, h_old));
        hc[i] = h_new_bf;
        float v = __bfloat162float(h_new_bf);
        hv[k] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    // Phase 3: RMSNorm output + fused block_inject dot + 5-stage warp-shuffle FWHT
    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + base + c * 2048;
    const int8_t* sc = s_in + c * 2048;
    const bool do_inj = (block_inject != nullptr && inj_out != nullptr);
    float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float vbf = __bfloat162float(vb);
        if (do_inj) {
            int col = c * 2048 + i;
            ia0 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[col])), ia0);
            ia1 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[8192 + col])), ia1);
            ia2 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[16384 + col])), ia2);
            ia3 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[24576 + col])), ia3);
        }
        float r = vbf * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, r, d);
            r = (lane & d) ? (other - r) : (r + other);
        }
        smem[c * 2048 + i] = r;
    }
    if (do_inj) {
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            ia0 += __shfl_down_sync(0xffffffffu, ia0, s);
            ia1 += __shfl_down_sync(0xffffffffu, ia1, s);
            ia2 += __shfl_down_sync(0xffffffffu, ia2, s);
            ia3 += __shfl_down_sync(0xffffffffu, ia3, s);
        }
        if (lane == 0) {
            s_inj[0][warp] = ia0;
            s_inj[1][warp] = ia1;
            s_inj[2][warp] = ia2;
            s_inj[3][warp] = ia3;
        }
    }
    __syncthreads();
    if (do_inj && tid < 4) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) sum += s_inj[tid][w];
        float ir = __bfloat162float(__float2bfloat16(sum));
        inj_out[(int64_t)t * 4 + tid] = __float2bfloat16(2.0f / (1.0f + expf(-(ir * 0.25f))));
    }

    // Phase 4: Remaining 8 FWHT stages (5..12) + scale 1/sqrt(8192) -> BF16 out
    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 4096; p += 512) {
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
    float inv_sq = rsqrtf(8192.0f);
    __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(x_rot_bf16 + base);
    const float2* sm2 = reinterpret_cast<const float2*>(smem);
    #pragma unroll
    for (int i = tid; i < 4096; i += 512) {
        float2 v = sm2[i];
        out2[i] = __floats2bfloat162_rn(v.x * inv_sq, v.y * inv_sq);
    }
}

// Fused GDN in_proj_a (32) + in_proj_b (32) -> 64 blocks, 1 launch!
__global__ void lamq_bf16_gemv_ab_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W_a, // [32, N]
    const __nv_bfloat16* __restrict__ W_b, // [32, N]
    __nv_bfloat16* __restrict__ y_ab,      // [64] (a[0..31], b[32..63])
    int N
) {
    int row = blockIdx.x;
    __shared__ float s_red[4];
    const __nv_bfloat16* wrow = (row < 32) ? (W_a + (int64_t)row * N) : (W_b + (int64_t)(row - 32) * N);
    const uint4* w8 = reinterpret_cast<const uint4*>(wrow);
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    int n8 = N >> 3;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n8; i += 128) {
        uint4 wv = w8[i], xv = x8[i];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(wb[k]);
            float2 xf = __bfloat1622float2(xb[k]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) y_ab[row] = __float2bfloat16(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
}

// Fused Shared-Expert SwiGLU(512) + FWHT(512) -> eliminates 40 launches on stream2!
__global__ void qwen4_sh_swiglu_fwht512_sm120_kernel(
    const __nv_bfloat16* __restrict__ gate, // [512]
    const __nv_bfloat16* __restrict__ up,   // [512]
    const int8_t* __restrict__ s_in,        // [512]
    float* __restrict__ x_rot_out           // [512]
) {
    __shared__ float smem[512];
    int tid = threadIdx.x;
    int lane = tid & 31;
    #pragma unroll
    for (int i = tid; i < 512; i += 256) {
        float g = __bfloat162float(gate[i]);
        float u = __bfloat162float(up[i]);
        float sw = (g / (1.0f + expf(-g))) * u;
        float v = __bfloat162float(__float2bfloat16(sw)) * (float)s_in[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = (lane & d) ? (other - v) : (v + other);
        }
        smem[i] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int stage = 5; stage < 9; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        int blk = tid >> stage;
        int off = tid & mask;
        int i0 = (blk << (stage + 1)) | off;
        int i1 = i0 + len;
        float a = smem[i0], b = smem[i1];
        smem[i0] = a + b;
        smem[i1] = a - b;
        __syncthreads();
    }
    float inv_sq = rsqrtf(512.0f);
    #pragma unroll
    for (int i = tid; i < 512; i += 256) x_rot_out[i] = smem[i] * inv_sq;
}

// Wave 16D Opt 4: Batched Fused Shared-Expert SwiGLU + FWHT512(sh_down.d_s_in) -> OutT (BF16 for T>16, F32 for T=2..16)
// Grid: T, Block: 256 (2 KB SMEM, 0 spills) — eliminates 40 launches + 320 MB/4K-chunk d_bf16_c traffic, 100% bit-exact!
template <typename OutT>
__global__ void qwen4_sh_swiglu_fwht512_batched_sm120_kernel(
    const __nv_bfloat16* __restrict__ gate, // [T, 512]
    const __nv_bfloat16* __restrict__ up,   // [T, 512]
    const int8_t* __restrict__ s_in,        // [512]
    OutT* __restrict__ x_rot_out            // [T, 512]
) {
    __shared__ float smem[512];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int64_t base = (int64_t)t * 512;
    #pragma unroll
    for (int i = tid; i < 512; i += 256) {
        float g = __bfloat162float(gate[base + i]);
        float u = __bfloat162float(up[base + i]);
        float sw = (g / (1.0f + expf(-g))) * u;
        float v = __bfloat162float(__float2bfloat16(sw)) * (float)s_in[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = (lane & d) ? (other - v) : (v + other);
        }
        smem[i] = v;
    }
    __syncthreads();
    #pragma unroll
    for (int stage = 5; stage < 9; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        int blk = tid >> stage;
        int off = tid & mask;
        int i0 = (blk << (stage + 1)) | off;
        int i1 = i0 + len;
        float a = smem[i0], b = smem[i1];
        smem[i0] = a + b;
        smem[i1] = a - b;
        __syncthreads();
    }
    float inv_sq = rsqrtf(512.0f);
    if constexpr (sizeof(OutT) == 2) {
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(x_rot_out + base);
        const float2* sm2 = reinterpret_cast<const float2*>(smem);
        out2[tid] = __floats2bfloat162_rn(sm2[tid].x * inv_sq, sm2[tid].y * inv_sq);
    } else {
        #pragma unroll
        for (int i = tid; i < 512; i += 256) x_rot_out[base + i] = smem[i] * inv_sq;
    }
}

// Fused Router(256) + Shared Gate(1) BF16 GEMV (257 blocks, 128 threads, 1 launch!)
__global__ void lamq_router_shgate_gemv_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ W_router, // [256, N]
    const __nv_bfloat16* __restrict__ W_shgate, // [1, N]
    float* __restrict__ y_out,                  // [257]
    int N
) {
    __shared__ float s_red[4];
    int row = blockIdx.x;
    const __nv_bfloat16* wrow = (row < 256) ? (W_router + (int64_t)row * N) : W_shgate;
    const uint4* w8 = reinterpret_cast<const uint4*>(wrow);
    const uint4* x8 = reinterpret_cast<const uint4*>(x);
    int n8 = N >> 3;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < n8; i += 128) {
        uint4 wv = w8[i], xv = x8[i];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(w2[k]);
            float2 xf = __bfloat1622float2(x2[k]);
            acc = fmaf(wf.x, xf.x, acc);
            acc = fmaf(wf.y, xf.y, acc);
        }
    }
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    if (lane == 0) s_red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) y_out[row] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
}

} // namespace lamq

// Wave 6: Fused Batched (T<=16) Router (256 rows) + Shared-Expert Gate (1 row) BF16 GEMM
// Grid: 257 blocks (0..255 = router, 256 = sh_gate), Block: 128 threads, uint4 coalesced loads!
// Replaces 2x scalar lamq_bf16_gemm_t_sm120_kernel launches (64 + 1 blocks) per layer -> ~4x faster!
template <int MAX_T>
__global__ void lamq_router_shgate_gemm_t_u4_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, N]
    const __nv_bfloat16* __restrict__ W_rtr,      // [256, N]
    const __nv_bfloat16* __restrict__ W_sh,       // [1, N]
    float* __restrict__ y_out,                    // [T*256 + T] (router [T, 256], then sh_gate [T])
    int N, int T
) {
    int row = blockIdx.x;
    bool is_sh = (row == 256);
    const __nv_bfloat16* wrow = is_sh ? W_sh : (W_rtr + (int64_t)row * N);
    const uint4* w8 = reinterpret_cast<const uint4*>(wrow);
    int n8 = N >> 3;

    float acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int i = threadIdx.x; i < n8; i += 128) {
        uint4 wv = __ldg(&w8[i]);
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wb[0]);
        float2 wf1 = __bfloat1622float2(wb[1]);
        float2 wf2 = __bfloat1622float2(wb[2]);
        float2 wf3 = __bfloat1622float2(wb[3]);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t >= T) break;
            const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * N);
            uint4 xv = __ldg(&x8[i]);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(xb[0]);
            float2 xf1 = __bfloat1622float2(xb[1]);
            float2 xf2 = __bfloat1622float2(xb[2]);
            float2 xf3 = __bfloat1622float2(xb[3]);
            float s = acc[t];
            s = fmaf(wf0.x, xf0.x, s); s = fmaf(wf0.y, xf0.y, s);
            s = fmaf(wf1.x, xf1.x, s); s = fmaf(wf1.y, xf1.y, s);
            s = fmaf(wf2.x, xf2.x, s); s = fmaf(wf2.y, xf2.y, s);
            s = fmaf(wf3.x, xf3.x, s); s = fmaf(wf3.y, xf3.y, s);
            acc[t] = s;
        }
    }

    __shared__ float s_red[4][MAX_T];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= T) break;
        float v = acc[t];
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
        if (lane == 0) s_red[warp][t] = v;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        int t = threadIdx.x;
        float tot = s_red[0][t] + s_red[1][t] + s_red[2][t] + s_red[3][t];
        if (is_sh) y_out[(int64_t)T * 256 + t] = tot;
        else y_out[(int64_t)t * 256 + row] = tot;
    }
}

// Wave 16D: Fused FWHT2048(dn_s_out) + MoE Reduce + HC Combine (fallback when next layer has PLE or li==39).
// Eliminates fwht_rht_expert_scatter (268 MB write + 268 MB read per layer in 4K prefill) and fwht_rht_expert_indexed in verify!
__global__ void qwen4_moe_fwht2048_reduce_hc_combine_sm120_kernel(
    const float* __restrict__ dn_raw,           // [n_big, 2048] (if inv_tk!=nullptr) or [T*8, 2048]
    const int* __restrict__ inv_tk,             // [T*8] -> sorted slot, or nullptr for direct tk indexing
    const int* __restrict__ topk_idx,           // [T*8]
    const int8_t* __restrict__ dn_s_out,        // [256, 2048]
    const float* __restrict__ topk_w,           // [T, 8]
    const float* __restrict__ sh_out,           // [T, 2048]
    const float* __restrict__ sh_gate,          // [T]
    __nv_bfloat16* __restrict__ h_inout,        // [T, 8192] updated in-place
    const __nv_bfloat16* __restrict__ inj       // [T, 4]
) {
    __shared__ float smem[2048];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;

    float sg = sh_gate[t];
    const float* tw_t = topk_w + (int64_t)t * 8;
    const float* sh_t = sh_out + (int64_t)t * 2048;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float inv_sq2048 = rsqrtf(2048.0f);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int tk = t * 8 + k;
        int bi = inv_tk ? inv_tk[tk] : tk;
        int eid = topk_idx[tk];
        const float* xr = dn_raw + (int64_t)bi * 2048;
        const int8_t* sr = dn_s_out + (int64_t)eid * 2048;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = tid + r * 512;
            float v = xr[i];
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, d);
                v = (lane & d) ? (other - v) : (v + other);
            }
            smem[i] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int stage = 5; stage < 11; ++stage) {
            int len = 1 << stage;
            int mask = len - 1;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int p = tid + r * 512;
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
        float wk = tw_t[k];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int h = tid + r * 512;
            float dk = __bfloat162float(__float2bfloat16(smem[h] * inv_sq2048 * (float)sr[h]));
            acc[r] = fmaf(wk, dk, acc[r]);
        }
        if (k < 7) __syncthreads();
    }

    int64_t base = (int64_t)t * 8192;
    float iv0 = __bfloat162float(inj[(int64_t)t * 4 + 0]);
    float iv1 = __bfloat162float(inj[(int64_t)t * 4 + 1]);
    float iv2 = __bfloat162float(inj[(int64_t)t * 4 + 2]);
    float iv3 = __bfloat162float(inj[(int64_t)t * 4 + 3]);
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int h = tid + r * 512;
        float sh = __bfloat162float(__float2bfloat16(sh_t[h])) * sg;
        float d = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(acc[r])) + __bfloat162float(__float2bfloat16(sh))));
        h_inout[base + 0 * 2048 + h] = __float2bfloat16(fmaf(iv0, d, __bfloat162float(h_inout[base + 0 * 2048 + h])));
        h_inout[base + 1 * 2048 + h] = __float2bfloat16(fmaf(iv1, d, __bfloat162float(h_inout[base + 1 * 2048 + h])));
        h_inout[base + 2 * 2048 + h] = __float2bfloat16(fmaf(iv2, d, __bfloat162float(h_inout[base + 2 * 2048 + h])));
        h_inout[base + 3 * 2048 + h] = __float2bfloat16(fmaf(iv3, d, __bfloat162float(h_inout[base + 3 * 2048 + h])));
    }
}

// Wave 16D: Fused FWHT2048(dn_s_out) + MoE Reduce + HC Combine + Next-Layer Attn HC RMSNorm + FWHT8192 (FP32 out, T=2..16 verify)
__global__ void qwen4_moe_fwht2048_reduce_hc_combine_rmsnorm_fwht8192_f32_batched_sm120_kernel(
    const float* __restrict__ dn_raw,           // [T*8, 2048]
    const int* __restrict__ topk_idx,           // [T*8]
    const int8_t* __restrict__ dn_s_out,        // [256, 2048]
    const float* __restrict__ topk_w,           // [T, 8]
    const float* __restrict__ sh_out,           // [T, 2048]
    const float* __restrict__ sh_gate,          // [T]
    __nv_bfloat16* __restrict__ h_inout,        // [T, 8192] updated in-place
    const __nv_bfloat16* __restrict__ inj,      // [T, 4]
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [T, 8192]
    float* __restrict__ x_rot_out,              // [T, 8192]
    float eps
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;

    float sg = sh_gate[t];
    const float* tw_t = topk_w + (int64_t)t * 8;
    const float* sh_t = sh_out + (int64_t)t * 2048;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float inv_sq2048 = rsqrtf(2048.0f);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int tk = t * 8 + k;
        int eid = topk_idx[tk];
        const float* xr = dn_raw + (int64_t)tk * 2048;
        const int8_t* sr = dn_s_out + (int64_t)eid * 2048;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = tid + r * 512;
            float v = xr[i];
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, d);
                v = (lane & d) ? (other - v) : (v + other);
            }
            smem[i] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int stage = 5; stage < 11; ++stage) {
            int len = 1 << stage;
            int mask = len - 1;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int p = tid + r * 512;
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
        float wk = tw_t[k];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int h = tid + r * 512;
            float dk = __bfloat162float(__float2bfloat16(smem[h] * inv_sq2048 * (float)sr[h]));
            acc[r] = fmaf(wk, dk, acc[r]);
        }
        if (k < 7) __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int h = tid + r * 512;
        float sh = __bfloat162float(__float2bfloat16(sh_t[h])) * sg;
        float d = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(acc[r])) + __bfloat162float(__float2bfloat16(sh))));
        smem[h] = d;
    }
    __syncthreads();

    int c = tid >> 7;
    int lt = tid & 127;
    int lw = lt >> 5;
    int64_t base = (int64_t)t * 8192;
    float iv = __bfloat162float(inj[(int64_t)t * 4 + c]);
    float hv[16];
    float ss = 0.0f;
    __nv_bfloat16* hc = h_inout + base + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float h_old = __bfloat162float(hc[i]);
        float d = smem[i];
        __nv_bfloat16 h_new_bf = __float2bfloat16(fmaf(iv, d, h_old));
        hc[i] = h_new_bf;
        float v = __bfloat162float(h_new_bf);
        hv[k] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + base + c * 2048;
    const int8_t* sc = s_in + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float vr = __bfloat162float(vb) * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, vr, d);
            vr = (lane & d) ? (other - vr) : (vr + other);
        }
        smem[c * 2048 + i] = vr;
    }
    __syncthreads();

    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int p = tid + r * 512;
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

    float inv_sq = rsqrtf(8192.0f);
    float* xout = x_rot_out + base;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int i = tid + r * 512;
        xout[i] = smem[i] * inv_sq;
    }
}

// Wave 16D: Fused FWHT2048(dn_s_out) + MoE Reduce + HC Combine + Next-Layer Attn HC RMSNorm + FWHT8192 + block_inject (BF16 out, T>16 prefill)
__global__ void qwen4_moe_fwht2048_reduce_hc_combine_rmsnorm_fwht8192_bf16_batched_sm120_kernel(
    const float* __restrict__ dn_sorted,        // [n_big, 2048]
    const int* __restrict__ inv_tk,             // [T*8] -> sorted slot
    const int* __restrict__ topk_idx,           // [T*8]
    const int8_t* __restrict__ dn_s_out,        // [256, 2048]
    const float* __restrict__ topk_w,           // [T, 8]
    const float* __restrict__ sh_out,           // [T, 2048]
    const float* __restrict__ sh_gate,          // [T]
    __nv_bfloat16* __restrict__ h_inout,        // [T, 8192] updated in-place
    const __nv_bfloat16* inj,                   // [T, 4] (may alias inj_out)
    const __nv_bfloat16* __restrict__ norm_w,   // [4 * 2048]
    const int8_t* __restrict__ s_in,            // [8192]
    __nv_bfloat16* __restrict__ h_norm_out,     // [T, 8192]
    __nv_bfloat16* __restrict__ x_rot_bf16,     // [T, 8192]
    float eps,
    const __nv_bfloat16* __restrict__ block_inject, // [4, 8192]
    __nv_bfloat16* inj_out                      // [T, 4] (may alias inj)
) {
    __shared__ float smem[8192];
    __shared__ float s_sq[4][4];
    __shared__ float s_inj[4][16];
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float sg = sh_gate[t];
    const float* tw_t = topk_w + (int64_t)t * 8;
    const float* sh_t = sh_out + (int64_t)t * 2048;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float inv_sq2048 = rsqrtf(2048.0f);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int tk = t * 8 + k;
        int bi = inv_tk[tk];
        int eid = topk_idx[tk];
        const float* xr = dn_sorted + (int64_t)bi * 2048;
        const int8_t* sr = dn_s_out + (int64_t)eid * 2048;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int i = tid + r * 512;
            float v = xr[i];
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, v, d);
                v = (lane & d) ? (other - v) : (v + other);
            }
            smem[i] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int stage = 5; stage < 11; ++stage) {
            int len = 1 << stage;
            int mask = len - 1;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int p = tid + r * 512;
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
        float wk = tw_t[k];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int h = tid + r * 512;
            float dk = __bfloat162float(__float2bfloat16(smem[h] * inv_sq2048 * (float)sr[h]));
            acc[r] = fmaf(wk, dk, acc[r]);
        }
        if (k < 7) __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int h = tid + r * 512;
        float sh = __bfloat162float(__float2bfloat16(sh_t[h])) * sg;
        float d = __bfloat162float(__float2bfloat16(
            __bfloat162float(__float2bfloat16(acc[r])) + __bfloat162float(__float2bfloat16(sh))));
        smem[h] = d;
    }
    __syncthreads();

    int c = tid >> 7;
    int lt = tid & 127;
    int lw = lt >> 5;
    int64_t base = (int64_t)t * 8192;
    float iv = __bfloat162float(inj[(int64_t)t * 4 + c]);
    float hv[16];
    float ss = 0.0f;
    __nv_bfloat16* hc = h_inout + base + c * 2048;
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float h_old = __bfloat162float(hc[i]);
        float d = smem[i];
        __nv_bfloat16 h_new_bf = __float2bfloat16(fmaf(iv, d, h_old));
        hc[i] = h_new_bf;
        float v = __bfloat162float(h_new_bf);
        hv[k] = v;
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, s);
    if (lane == 0) s_sq[c][lw] = ss;
    __syncthreads();

    float rrms = rsqrtf((s_sq[c][0] + s_sq[c][1] + s_sq[c][2] + s_sq[c][3]) * (1.0f / 2048.0f) + eps);
    const __nv_bfloat16* wc = norm_w + c * 2048;
    __nv_bfloat16* oc = h_norm_out + base + c * 2048;
    const int8_t* sc = s_in + c * 2048;
    const bool do_inj = (block_inject != nullptr && inj_out != nullptr);
    float ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = lt + k * 128;
        float v = hv[k] * rrms * (1.0f + __bfloat162float(wc[i]));
        __nv_bfloat16 vb = __float2bfloat16(v);
        oc[i] = vb;
        float vbf = __bfloat162float(vb);
        if (do_inj) {
            int col = c * 2048 + i;
            ia0 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[col])), ia0);
            ia1 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[8192 + col])), ia1);
            ia2 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[16384 + col])), ia2);
            ia3 = fmaf(vbf, __bfloat162float(__ldg(&block_inject[24576 + col])), ia3);
        }
        float vr = vbf * (float)sc[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, vr, d);
            vr = (lane & d) ? (other - vr) : (vr + other);
        }
        smem[c * 2048 + i] = vr;
    }
    if (do_inj) {
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            ia0 += __shfl_down_sync(0xffffffffu, ia0, s);
            ia1 += __shfl_down_sync(0xffffffffu, ia1, s);
            ia2 += __shfl_down_sync(0xffffffffu, ia2, s);
            ia3 += __shfl_down_sync(0xffffffffu, ia3, s);
        }
        if (lane == 0) {
            s_inj[0][warp] = ia0; s_inj[1][warp] = ia1;
            s_inj[2][warp] = ia2; s_inj[3][warp] = ia3;
        }
    }
    __syncthreads();

    if (do_inj && tid < 4) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) sum += s_inj[tid][w];
        float ir = __bfloat162float(__float2bfloat16(sum));
        inj_out[(int64_t)t * 4 + tid] = __float2bfloat16(2.0f / (1.0f + expf(-(ir * 0.25f))));
    }

    #pragma unroll
    for (int stage = 5; stage < 13; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int p = tid + r * 512;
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

    float inv_sq = rsqrtf(8192.0f);
    __nv_bfloat16* xout = x_rot_bf16 + base;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        int i = tid + r * 512;
        xout[i] = __float2bfloat16(smem[i] * inv_sq);
    }
}

// Wave 16D: Vectorized BF16 dot-product for shared-expert gate [1, 2048] x [T, 2048]^T -> [T] FP32.
// Replaces M=1 cublasGemmEx in prefill RTR (eliminates 40 slow M=1 cuBLAS GEMV calls per chunk).
__global__ void lamq_sh_gate_dot_batched_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,  // [T, 2048]
    const __nv_bfloat16* __restrict__ w,  // [2048]
    float* __restrict__ out,              // [T]
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    const int4* xr = reinterpret_cast<const int4*>(x + (int64_t)t * 2048);
    const int4* wr = reinterpret_cast<const int4*>(w);
    float acc = 0.0f;
    #pragma unroll
    for (int i = tid; i < 256; i += 128) {
        int4 xv = xr[i];
        int4 wv = __ldg(&wr[i]);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            float2 wf = __bfloat1622float2(w2[j]);
            acc = fmaf(xf.x, wf.x, acc);
            acc = fmaf(xf.y, wf.y, acc);
        }
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
    __shared__ float s_w[4];
    int lane = tid & 31, warp = tid >> 5;
    if (lane == 0) s_w[warp] = acc;
    __syncthreads();
    if (tid == 0) out[t] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
}
