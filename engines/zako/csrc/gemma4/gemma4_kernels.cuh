#pragma once

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
#include <cuda_fp4.h>
#endif
#include <cuda_runtime.h>

#include "gemma4_turboquant.cuh"
#include "../core/kernels_iq_nvfp4_moe.cuh"

namespace gemma4 {


#ifndef GEMMA4_KV_PAGE_TOKENS_DEFINED
#define GEMMA4_KV_PAGE_TOKENS_DEFINED
static constexpr int kGemma4KvPageTokens = 512;
static constexpr int kGemma4KvPageShift  = 9;
static constexpr int kGemma4KvPageMask   = kGemma4KvPageTokens - 1;
#endif

// ============================================================================
// Device conversion helpers (FP8 E4M3, NVFP4 E2M1, BF16)
// ============================================================================

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float2 fp8x2_e4m3_to_f32x2(uint16_t raw2) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    return __half22float2(__half2(hr));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
    uint32_t mag = nib & 7u;
    uint32_t bits = (mag < 2u)
        ? (mag ? 0x3f000000u : 0u)
        : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    bits |= (nib & 8u) << 28;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint8_t pair_byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(pair_byte), __NV_E2M1);
    return __half22float2(__half2(hr));
#else
    return make_float2(e2m1_nibble_to_f32(pair_byte & 0xfu), e2m1_nibble_to_f32((pair_byte >> 4) & 0xfu));
#endif
}

__device__ __forceinline__ uint4 ld_global_u4_ef(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint4 r;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(policy));
    return r;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 ld_global_u2_ef(const uint2* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    uint2 r;
    asm volatile("ld.global.nc.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(ptr), "l"(policy));
    return r;
#else
    return __ldg(ptr);
#endif
}

struct uint8_vec { uint4 lo; uint4 hi; };

__device__ __forceinline__ uint8_vec ld_global_v8_ef(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && (CUDART_VERSION >= 12090)
    uint8_vec r;
    asm(
        "ld.global.nc.L2::evict_first.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        : "=r"(r.lo.x), "=r"(r.lo.y), "=r"(r.lo.z), "=r"(r.lo.w),
          "=r"(r.hi.x), "=r"(r.hi.y), "=r"(r.hi.z), "=r"(r.hi.w)
        : "l"(ptr)
    );
    return r;
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    uint8_vec r;
    r.lo = ld_global_u4_ef(p4);
    r.hi = ld_global_u4_ef(p4 + 1);
    return r;
#endif
}

__device__ __forceinline__ float dot16_nvfp4_f32(uint2 wp, float4 x0, float4 x1, float4 x2, float4 x3) {
    uint32_t lo = wp.x, hi = wp.y;
    float2 f0 = e2m1x2_to_f32x2(static_cast<uint8_t>(lo));
    float2 f1 = e2m1x2_to_f32x2(static_cast<uint8_t>(lo >> 8));
    float2 f2 = e2m1x2_to_f32x2(static_cast<uint8_t>(lo >> 16));
    float2 f3 = e2m1x2_to_f32x2(static_cast<uint8_t>(lo >> 24));
    float2 f4 = e2m1x2_to_f32x2(static_cast<uint8_t>(hi));
    float2 f5 = e2m1x2_to_f32x2(static_cast<uint8_t>(hi >> 8));
    float2 f6 = e2m1x2_to_f32x2(static_cast<uint8_t>(hi >> 16));
    float2 f7 = e2m1x2_to_f32x2(static_cast<uint8_t>(hi >> 24));
    float s = fmaf(x0.x, f0.x, x0.y * f0.y);
    s = fmaf(x0.z, f1.x, fmaf(x0.w, f1.y, s));
    s = fmaf(x1.x, f2.x, fmaf(x1.y, f2.y, s));
    s = fmaf(x1.z, f3.x, fmaf(x1.w, f3.y, s));
    s = fmaf(x2.x, f4.x, fmaf(x2.y, f4.y, s));
    s = fmaf(x2.z, f5.x, fmaf(x2.w, f5.y, s));
    s = fmaf(x3.x, f6.x, fmaf(x3.y, f6.y, s));
    s = fmaf(x3.z, f7.x, fmaf(x3.w, f7.y, s));
    return s;
}

__device__ __forceinline__ float dot16_fp8_f32(uint4 w16, float4 x0, float4 x1, float4 x2, float4 x3) {
    float2 f0 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.x));
    float2 f1 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.x >> 16));
    float2 f2 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.y));
    float2 f3 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.y >> 16));
    float2 f4 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.z));
    float2 f5 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.z >> 16));
    float2 f6 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.w));
    float2 f7 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.w >> 16));
    float s = fmaf(x0.x, f0.x, x0.y * f0.y);
    s = fmaf(x0.z, f1.x, fmaf(x0.w, f1.y, s));
    s = fmaf(x1.x, f2.x, fmaf(x1.y, f2.y, s));
    s = fmaf(x1.z, f3.x, fmaf(x1.w, f3.y, s));
    s = fmaf(x2.x, f4.x, fmaf(x2.y, f4.y, s));
    s = fmaf(x2.z, f5.x, fmaf(x2.w, f5.y, s));
    s = fmaf(x3.x, f6.x, fmaf(x3.y, f6.y, s));
    s = fmaf(x3.z, f7.x, fmaf(x3.w, f7.y, s));
    return s;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

// ============================================================================
// 1. Embedding lookup (BF16 table -> F32 hidden, scaled by sqrt(hidden_size))
// ============================================================================

__global__ void embed_lookup_bf16_kernel(
    const __nv_bfloat16* __restrict__ embed_table, // [vocab_size, hidden]
    const int32_t*       __restrict__ token_ids,   // [B]
    float*               __restrict__ out,         // [B, hidden]
    int B, int hidden, int vocab_size, float embed_scale)
{
    int b = blockIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || i >= hidden) return;
    int tid = token_ids[b];
    if (tid < 0 || tid >= vocab_size) tid = 0;
    float v = __bfloat162float(embed_table[static_cast<int64_t>(tid) * hidden + i]);
    out[static_cast<int64_t>(b) * hidden + i] = v * embed_scale;
}

// ============================================================================
// 2. RMSNorm (Gemma 4 direct weight: y = x * rsqrt(mean(x^2) + eps) * w)
//    If weight == nullptr, performs unit-weight RMSNorm (used by V-norm & router)
// ============================================================================

__global__ void rmsnorm_f32_kernel(
    const float*         __restrict__ x,      // [B, D]
    const __nv_bfloat16* __restrict__ weight, // [D] or nullptr
    float*               __restrict__ y,      // [B, D]
    int D, float eps, float extra_scale = 1.0f)
{
    int b = blockIdx.x;
    const float* xrow = x + static_cast<int64_t>(b) * D;
    float*       yrow = y + static_cast<int64_t>(b) * D;

    int d4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);
    float4*       y4 = reinterpret_cast<float4*>(yrow);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
        float4 v = x4[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = (d4 << 2) + threadIdx.x; i < D; i += blockDim.x) {
        float v = xrow[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int nwarps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / static_cast<float>(D) + eps) * extra_scale;
    __syncthreads();

    float inv_rms = smem[0];
    if (weight != nullptr) {
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(weight);
        for (int i = threadIdx.x; i < d4; i += blockDim.x) {
            float4 v  = x4[i];
            float2 w0 = __bfloat1622float2(w2[i * 2 + 0]);
            float2 w1 = __bfloat1622float2(w2[i * 2 + 1]);
            y4[i] = make_float4(
                v.x * inv_rms * w0.x,
                v.y * inv_rms * w0.y,
                v.z * inv_rms * w1.x,
                v.w * inv_rms * w1.y);
        }
        for (int i = (d4 << 2) + threadIdx.x; i < D; i += blockDim.x) {
            yrow[i] = xrow[i] * inv_rms * __bfloat162float(weight[i]);
        }
    } else {
        for (int i = threadIdx.x; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            y4[i] = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
        }
        for (int i = (d4 << 2) + threadIdx.x; i < D; i += blockDim.x) {
            yrow[i] = xrow[i] * inv_rms;
        }
    }
}

// Residual add + optional layer_scalar multiply: dst = (a + b) * scalar
__global__ void __launch_bounds__(256) residual_add_scale_kernel(
    float*       __restrict__ dst,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int N, float scalar)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = (a[i] + b[i]) * scalar;
}

// Fused RMSNorm + residual add + optional layer_scalar:
//   dst[b, :] = (dst[b, :] + rmsnorm(x[b, :], weight)) * scalar
// Eliminates intermediate write/read and kernel launch per sub-block.
__global__ void __launch_bounds__(256) rmsnorm_residual_add_scale_kernel(
    float*               __restrict__ dst,    // [B, D] in-place residual
    const float*         __restrict__ x,      // [B, D] branch output to normalize
    const __nv_bfloat16* __restrict__ weight, // [D] or nullptr
    int D, float eps, float scalar)
{
    int b = blockIdx.x;
    const float* xrow = x + static_cast<int64_t>(b) * D;
    float*       drow = dst + static_cast<int64_t>(b) * D;

    int d4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);
    float4*       d4p = reinterpret_cast<float4*>(drow);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
        float4 v = x4[i];
        sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (int i = (d4 << 2) + threadIdx.x; i < D; i += blockDim.x) {
        float v = xrow[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int nwarps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / static_cast<float>(D) + eps);
    __syncthreads();

    float inv_rms = smem[0];
    if (weight != nullptr) {
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(weight);
        for (int i = threadIdx.x; i < d4; i += blockDim.x) {
            float4 v  = x4[i];
            float4 r  = d4p[i];
            float2 w0 = __bfloat1622float2(w2[i * 2 + 0]);
            float2 w1 = __bfloat1622float2(w2[i * 2 + 1]);
            d4p[i] = make_float4(
                (r.x + v.x * inv_rms * w0.x) * scalar,
                (r.y + v.y * inv_rms * w0.y) * scalar,
                (r.z + v.z * inv_rms * w1.x) * scalar,
                (r.w + v.w * inv_rms * w1.y) * scalar);
        }
        for (int i = (d4 << 2) + threadIdx.x; i < D; i += blockDim.x) {
            drow[i] = (drow[i] + xrow[i] * inv_rms * __bfloat162float(weight[i])) * scalar;
        }
    } else {
        for (int i = threadIdx.x; i < d4; i += blockDim.x) {
            float4 v = x4[i];
            float4 r = d4p[i];
            d4p[i] = make_float4(
                (r.x + v.x * inv_rms) * scalar,
                (r.y + v.y * inv_rms) * scalar,
                (r.z + v.z * inv_rms) * scalar,
                (r.w + v.w * inv_rms) * scalar);
        }
        for (int i = (d4 << 2) + threadIdx.x; i < D; i += blockDim.x) {
            drow[i] = (drow[i] + xrow[i] * inv_rms) * scalar;
        }
    }
}

__global__ void scale_inplace_kernel(float* __restrict__ x, int N, float scalar) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] *= scalar;
}

// ============================================================================
// 3. Per-head Q/K/V RMSNorm + RoPE (default sliding & proportional-RoPE 0.25)
//    - Sliding layers: head_dim=256, rotary_dim=256, theta=10000
//    - Global layers:  head_dim=512, rotary_dim=128 (0.25 * 512), theta=1000000
//      Proportional RoPE: inv_freq[j] = 1 / theta^(2*j / head_dim) for j < rotary_dim/2
// ============================================================================

__global__ void head_rmsnorm_rope_kernel(
    float*               __restrict__ x,      // [B, n_heads, head_dim]
    const __nv_bfloat16* __restrict__ weight, // [head_dim] or nullptr
    int B, int n_heads, int head_dim, int rotary_dim,
    int pos_offset, float rope_theta, float eps,
    const int32_t*       __restrict__ d_pos = nullptr)
{
    int bh = blockIdx.x;
    int b  = bh / n_heads;
    int h  = bh % n_heads;
    if (b >= B) return;

    float* vec = x + (static_cast<int64_t>(b) * n_heads + h) * head_dim;

    // 1) RMSNorm across head_dim
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = vec[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int nwarps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / static_cast<float>(head_dim) + eps);
    __syncthreads();

    float inv_rms = smem[0];
    if (weight != nullptr) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            vec[i] = vec[i] * inv_rms * __bfloat162float(weight[i]);
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            vec[i] = vec[i] * inv_rms;
        }
    }
    __syncthreads();

    // 2) RoPE (NeoX half-split layout: rotate_half pairs (j, j + head_dim/2))
    //    For proportional RoPE (rotary_dim < head_dim), active freqs are j in [0, rotary_dim/2)
    //    with denominator head_dim, paired across the full head half-split (j, j + head_dim/2),
    //    leaving [rotary_dim/2, head_dim/2) and [head_dim/2 + rotary_dim/2, head_dim) unrotated.
    if (rotary_dim > 0) {
        int half_rot  = rotary_dim >> 1;
        int half_head = head_dim >> 1;
        int p_off = (d_pos != nullptr) ? *d_pos : pos_offset;
        float pos = static_cast<float>(p_off + b);
        float denom = static_cast<float>(head_dim);
        for (int j = threadIdx.x; j < half_rot; j += blockDim.x) {
            float freq = powf(rope_theta, -2.0f * static_cast<float>(j) / denom);
            float angle = pos * freq;
            float c, s;
            __sincosf(angle, &s, &c);
            float x0 = vec[j];
            float x1 = vec[j + half_head];
            vec[j]             = x0 * c - x1 * s;
            vec[j + half_head] = x1 * c + x0 * s;
        }
    }
}

// Batched per-head RMSNorm + Proportional RoPE with independent per-token positions d_batch_pos[b]
__global__ void head_rmsnorm_rope_batched_kernel(
    float*               __restrict__ x,           // [B, n_heads, head_dim]
    const __nv_bfloat16* __restrict__ weight,      // [head_dim] or nullptr
    const int32_t*       __restrict__ d_batch_pos, // [B]
    int B, int n_heads, int head_dim, int rotary_dim,
    float rope_theta, float eps)
{
    int bh = blockIdx.x;
    int b  = bh / n_heads;
    int h  = bh % n_heads;
    if (b >= B) return;

    float* vec = x + (static_cast<int64_t>(b) * n_heads + h) * head_dim;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = vec[i];
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();

    int nwarps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = rsqrtf(total / static_cast<float>(head_dim) + eps);
    __syncthreads();

    float inv_rms = smem[0];
    if (weight != nullptr) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            vec[i] = vec[i] * inv_rms * __bfloat162float(weight[i]);
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            vec[i] = vec[i] * inv_rms;
        }
    }
    __syncthreads();

    if (rotary_dim > 0) {
        int half_rot  = rotary_dim >> 1;
        int half_head = head_dim >> 1;
        float pos = static_cast<float>(d_batch_pos[b]);
        float denom = static_cast<float>(head_dim);
        for (int j = threadIdx.x; j < half_rot; j += blockDim.x) {
            float freq = powf(rope_theta, -2.0f * static_cast<float>(j) / denom);
            float angle = pos * freq;
            float c, s;
            __sincosf(angle, &s, &c);
            float x0 = vec[j];
            float x1 = vec[j + half_head];
            vec[j]             = x0 * c - x1 * s;
            vec[j + half_head] = x1 * c + x0 * s;
        }
    }
}

// ============================================================================
// 4. KV Cache Write (FP8 E4M3 with calibrated k_scale / v_scale, or BF16)
//    Supports sliding window ring buffer (cache_cap = 1024) and full cache
// ============================================================================

__global__ void write_kv_cache_fp8_kernel(
    const float* __restrict__ k_in,    // [B, n_kv_heads, head_dim]
    const float* __restrict__ v_in,    // [B, n_kv_heads, head_dim]
    uint8_t*     __restrict__ k_cache, // [cache_cap, n_kv_heads, head_dim]
    uint8_t*     __restrict__ v_cache, // [cache_cap, n_kv_heads, head_dim]
    int B, int n_kv_heads, int head_dim,
    int pos_offset, int cache_cap, bool is_sliding,
    float inv_k_scale, float inv_v_scale,
    const int32_t* __restrict__ d_pos = nullptr,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * n_kv_heads * head_dim;
    if (idx >= total) return;

    int hd = n_kv_heads * head_dim;
    int b  = static_cast<int>(idx / hd);
    int r  = static_cast<int>(idx % hd);
    int p_off = (d_pos != nullptr) ? *d_pos : pos_offset;
    int pos = p_off + b;
    if (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr) {
        if (pos < 0 || (cache_cap > 0 && pos >= cache_cap)) return;
        int32_t phys_pg = d_page_table[pos >> kGemma4KvPageShift];
        if (phys_pg < 0) return;
        int in_pg = pos & kGemma4KvPageMask;
        int64_t dst = static_cast<int64_t>(in_pg) * hd + r;
        static_cast<uint8_t*>(d_k_page_ptrs[phys_pg])[dst] = f32_to_fp8_e4m3(k_in[idx] * inv_k_scale);
        void* v_pg = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : d_k_page_ptrs[phys_pg];
        static_cast<uint8_t*>(v_pg)[dst] = f32_to_fp8_e4m3(v_in[idx] * inv_v_scale);
        return;
    }
    int slot = is_sliding ? (pos % cache_cap) : pos;
    if (slot < 0 || slot >= cache_cap) return;

    int64_t dst = static_cast<int64_t>(slot) * hd + r;
    k_cache[dst] = f32_to_fp8_e4m3(k_in[idx] * inv_k_scale);
    v_cache[dst] = f32_to_fp8_e4m3(v_in[idx] * inv_v_scale);
}

__global__ void write_kv_cache_bf16_kernel(
    const float*   __restrict__ k_in,
    const float*   __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int B, int n_kv_heads, int head_dim,
    int pos_offset, int cache_cap, bool is_sliding,
    const int32_t* __restrict__ d_pos = nullptr,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * n_kv_heads * head_dim;
    if (idx >= total) return;

    int hd = n_kv_heads * head_dim;
    int b  = static_cast<int>(idx / hd);
    int r  = static_cast<int>(idx % hd);
    int p_off = (d_pos != nullptr) ? *d_pos : pos_offset;
    int pos = p_off + b;
    if (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr) {
        if (pos < 0 || (cache_cap > 0 && pos >= cache_cap)) return;
        int32_t phys_pg = d_page_table[pos >> kGemma4KvPageShift];
        if (phys_pg < 0) return;
        int in_pg = pos & kGemma4KvPageMask;
        int64_t dst = static_cast<int64_t>(in_pg) * hd + r;
        static_cast<__nv_bfloat16*>(d_k_page_ptrs[phys_pg])[dst] = __float2bfloat16(k_in[idx]);
        void* v_pg = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : d_k_page_ptrs[phys_pg];
        static_cast<__nv_bfloat16*>(v_pg)[dst] = __float2bfloat16(v_in[idx]);
        return;
    }
    int slot = is_sliding ? (pos % cache_cap) : pos;
    if (slot < 0 || slot >= cache_cap) return;

    int64_t dst = static_cast<int64_t>(slot) * hd + r;
    k_cache[dst] = __float2bfloat16(k_in[idx]);
    v_cache[dst] = __float2bfloat16(v_in[idx]);
}


// Fused Batched K-norm+RoPE + V-norm + FP8 E4M3 KV Cache Write (eliminates 2 launches + K/V global round-trip per layer)
__global__ void kv_norm_rope_write_fp8_batched_kernel(
    const float*          __restrict__ k_in,               // [B, n_kv_heads, head_dim]
    const float*          __restrict__ v_in,               // [B, n_kv_heads, head_dim] (may alias k_in)
    const __nv_bfloat16*  __restrict__ k_weight,           // [head_dim] or nullptr
    void* const*          __restrict__ d_batch_k_sliding,  // [B] per-slot k_cache ptr
    void* const*          __restrict__ d_batch_v_sliding,  // [B] per-slot v_cache ptr
    const int32_t*        __restrict__ d_batch_pos,        // [B] per-slot write pos
    int B, int n_kv_heads, int head_dim, int rotary_dim,
    float rope_theta, float eps,
    int cache_cap, bool is_sliding,
    float inv_k_scale, float inv_v_scale,
    const int32_t* const* __restrict__ d_batch_page_tables = nullptr,
    void* const*          __restrict__ d_k_page_ptrs = nullptr,
    void* const*          __restrict__ d_v_page_ptrs = nullptr)
{
    int bh = blockIdx.x;
    int b  = bh / n_kv_heads;
    int h  = bh % n_kv_heads;
    if (b >= B) return;

    const int pos = d_batch_pos[b];
    const int hd  = n_kv_heads * head_dim;
    const int64_t in_base = (static_cast<int64_t>(b) * n_kv_heads + h) * head_dim;
    const float* k_vec = k_in + in_base;
    const float* v_vec = v_in + in_base;

    __shared__ float sk[512];
    __shared__ float sv[512];
    __shared__ float smem[32];

    float k_sq = 0.0f;
    float v_sq = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float kv = k_vec[i];
        float vv = v_vec[i];
        sk[i] = kv;
        sv[i] = vv;
        k_sq += kv * kv;
        v_sq += vv * vv;
    }
    k_sq = warp_reduce_sum(k_sq);
    v_sq = warp_reduce_sum(v_sq);

    int lane   = threadIdx.x & 31;
    int wid    = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        smem[wid]      = k_sq;
        smem[16 + wid] = v_sq;
    }
    __syncthreads();

    float k_tot = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    float v_tot = (threadIdx.x < nwarps) ? smem[16 + threadIdx.x] : 0.0f;
    if (wid == 0) {
        k_tot = warp_reduce_sum(k_tot);
        v_tot = warp_reduce_sum(v_tot);
    }
    if (threadIdx.x == 0) {
        smem[0] = rsqrtf(k_tot / static_cast<float>(head_dim) + eps);
        smem[1] = rsqrtf(v_tot / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float inv_rms_k = smem[0];
    const float inv_rms_v = smem[1];
    if (k_weight != nullptr) {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            sk[i] = sk[i] * inv_rms_k * __bfloat162float(k_weight[i]);
            sv[i] = sv[i] * inv_rms_v;
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            sk[i] = sk[i] * inv_rms_k;
            sv[i] = sv[i] * inv_rms_v;
        }
    }
    __syncthreads();

    if (rotary_dim > 0) {
        const int half_rot  = rotary_dim >> 1;
        const int half_head = head_dim >> 1;
        const float fpos    = static_cast<float>(pos);
        const float denom   = static_cast<float>(head_dim);
        for (int j = threadIdx.x; j < half_rot; j += blockDim.x) {
            float freq = powf(rope_theta, -2.0f * static_cast<float>(j) / denom);
            float c, s;
            __sincosf(fpos * freq, &s, &c);
            float x0 = sk[j];
            float x1 = sk[j + half_head];
            sk[j]             = x0 * c - x1 * s;
            sk[j + half_head] = x1 * c + x0 * s;
        }
        __syncthreads();
    }

    uint8_t* k_dst = nullptr;
    uint8_t* v_dst = nullptr;
    const int32_t* pt = (!is_sliding && d_batch_page_tables != nullptr) ? d_batch_page_tables[b] : nullptr;
    if (!is_sliding && pt != nullptr && d_k_page_ptrs != nullptr) {
        if (pos < 0 || (cache_cap > 0 && pos >= cache_cap)) return;
        int32_t phys_pg = pt[pos >> kGemma4KvPageShift];
        if (phys_pg < 0) return;
        int64_t base = static_cast<int64_t>(pos & kGemma4KvPageMask) * hd + static_cast<int64_t>(h) * head_dim;
        k_dst = static_cast<uint8_t*>(d_k_page_ptrs[phys_pg]) + base;
        void* v_pg = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : d_k_page_ptrs[phys_pg];
        v_dst = static_cast<uint8_t*>(v_pg) + base;
    } else {
        int slot_pos = is_sliding ? (pos % cache_cap) : pos;
        if (slot_pos < 0 || slot_pos >= cache_cap) return;
        int64_t base = static_cast<int64_t>(slot_pos) * hd + static_cast<int64_t>(h) * head_dim;
        k_dst = static_cast<uint8_t*>(d_batch_k_sliding[b]) + base;
        v_dst = static_cast<uint8_t*>(d_batch_v_sliding[b]) + base;
    }

    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        k_dst[i] = f32_to_fp8_e4m3(sk[i] * inv_k_scale);
        v_dst[i] = f32_to_fp8_e4m3(sv[i] * inv_v_scale);
    }
}

// Batched KV Cache Write (FP8 E4M3) for B independent (slot_b, pos_b) tokens
__global__ void write_kv_cache_fp8_batched_kernel(
    const float*          __restrict__ k_in,               // [B, n_kv_heads, head_dim]
    const float*          __restrict__ v_in,               // [B, n_kv_heads, head_dim]
    void* const*          __restrict__ d_batch_k_sliding,  // [B] per-slot k_cache ptr
    void* const*          __restrict__ d_batch_v_sliding,  // [B] per-slot v_cache ptr
    const int32_t*        __restrict__ d_batch_pos,        // [B] per-slot write pos
    int B, int n_kv_heads, int head_dim,
    int cache_cap, bool is_sliding,
    float inv_k_scale, float inv_v_scale,
    const int32_t* const* __restrict__ d_batch_page_tables = nullptr,
    void* const*          __restrict__ d_k_page_ptrs = nullptr,
    void* const*          __restrict__ d_v_page_ptrs = nullptr)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * n_kv_heads * head_dim;
    if (idx >= total) return;

    int hd  = n_kv_heads * head_dim;
    int b   = static_cast<int>(idx / hd);
    int r   = static_cast<int>(idx % hd);
    int pos = d_batch_pos[b];

    const int32_t* pt = (!is_sliding && d_batch_page_tables != nullptr) ? d_batch_page_tables[b] : nullptr;
    if (!is_sliding && pt != nullptr && d_k_page_ptrs != nullptr) {
        if (pos < 0 || (cache_cap > 0 && pos >= cache_cap)) return;
        int32_t phys_pg = pt[pos >> kGemma4KvPageShift];
        if (phys_pg < 0) return;
        int in_pg = pos & kGemma4KvPageMask;
        int64_t dst = static_cast<int64_t>(in_pg) * hd + r;
        static_cast<uint8_t*>(d_k_page_ptrs[phys_pg])[dst] = f32_to_fp8_e4m3(k_in[idx] * inv_k_scale);
        void* v_pg = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : d_k_page_ptrs[phys_pg];
        static_cast<uint8_t*>(v_pg)[dst] = f32_to_fp8_e4m3(v_in[idx] * inv_v_scale);
        return;
    }

    int slot_pos = is_sliding ? (pos % cache_cap) : pos;
    if (slot_pos < 0 || slot_pos >= cache_cap) return;
    int64_t dst = static_cast<int64_t>(slot_pos) * hd + r;
    static_cast<uint8_t*>(d_batch_k_sliding[b])[dst] = f32_to_fp8_e4m3(k_in[idx] * inv_k_scale);
    static_cast<uint8_t*>(d_batch_v_sliding[b])[dst] = f32_to_fp8_e4m3(v_in[idx] * inv_v_scale);
}

// Batched KV Cache Write (BF16) for B independent (slot_b, pos_b) tokens
__global__ void write_kv_cache_bf16_batched_kernel(
    const float*          __restrict__ k_in,               // [B, n_kv_heads, head_dim]
    const float*          __restrict__ v_in,               // [B, n_kv_heads, head_dim]
    void* const*          __restrict__ d_batch_k_sliding,  // [B] per-slot k_cache ptr
    void* const*          __restrict__ d_batch_v_sliding,  // [B] per-slot v_cache ptr
    const int32_t*        __restrict__ d_batch_pos,        // [B] per-slot write pos
    int B, int n_kv_heads, int head_dim,
    int cache_cap, bool is_sliding,
    const int32_t* const* __restrict__ d_batch_page_tables = nullptr,
    void* const*          __restrict__ d_k_page_ptrs = nullptr,
    void* const*          __restrict__ d_v_page_ptrs = nullptr)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * n_kv_heads * head_dim;
    if (idx >= total) return;

    int hd  = n_kv_heads * head_dim;
    int b   = static_cast<int>(idx / hd);
    int r   = static_cast<int>(idx % hd);
    int pos = d_batch_pos[b];

    const int32_t* pt = (!is_sliding && d_batch_page_tables != nullptr) ? d_batch_page_tables[b] : nullptr;
    if (!is_sliding && pt != nullptr && d_k_page_ptrs != nullptr) {
        if (pos < 0 || (cache_cap > 0 && pos >= cache_cap)) return;
        int32_t phys_pg = pt[pos >> kGemma4KvPageShift];
        if (phys_pg < 0) return;
        int in_pg = pos & kGemma4KvPageMask;
        int64_t dst = static_cast<int64_t>(in_pg) * hd + r;
        static_cast<__nv_bfloat16*>(d_k_page_ptrs[phys_pg])[dst] = __float2bfloat16(k_in[idx]);
        void* v_pg = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : d_k_page_ptrs[phys_pg];
        static_cast<__nv_bfloat16*>(v_pg)[dst] = __float2bfloat16(v_in[idx]);
        return;
    }

    int slot_pos = is_sliding ? (pos % cache_cap) : pos;
    if (slot_pos < 0 || slot_pos >= cache_cap) return;
    int64_t dst = static_cast<int64_t>(slot_pos) * hd + r;
    static_cast<__nv_bfloat16*>(d_batch_k_sliding[b])[dst] = __float2bfloat16(k_in[idx]);
    static_cast<__nv_bfloat16*>(d_batch_v_sliding[b])[dst] = __float2bfloat16(v_in[idx]);
}

// ============================================================================
// 5. Attention (Sliding W=1024 & Global K==V, FP8 E4M3 or BF16 KV cache)
//    Online softmax per (batch_token, q_head), 1 block (256 threads) per head.
//    Gemma 4 uses attn_scale = 1.0f because Q and K are RMS-normalized.
// ============================================================================

template <bool USE_FP8_KV>
__global__ void gemma4_attention_kernel(
    const float* __restrict__ q,       // [B, n_q_heads, head_dim]
    const void*  __restrict__ k_cache, // [cache_cap, n_kv_heads, head_dim]
    const void*  __restrict__ v_cache, // [cache_cap, n_kv_heads, head_dim]
    float*       __restrict__ out,     // [B, n_q_heads, head_dim]
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_offset, int cache_cap, int sliding_window, bool is_sliding,
    float attn_scale, float k_scale, float v_scale,
    const int32_t* __restrict__ d_pos = nullptr,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr,
    const int32_t* __restrict__ d_bidir_max_pos = nullptr)
{
    int bh = blockIdx.x;
    int b  = bh / n_q_heads;
    int qh = bh % n_q_heads;
    if (b >= B) return;

    int gqa = n_q_heads / n_kv_heads;
    int kvh = qh / gqa;
    int p_off = (d_pos != nullptr) ? *d_pos : pos_offset;
    int q_pos = p_off + b;

    int start_pos = 0;
    if (is_sliding && q_pos >= sliding_window) {
        start_pos = q_pos - sliding_window + 1;
    }
    int end_pos = (is_sliding && d_bidir_max_pos != nullptr) ? d_bidir_max_pos[b] : q_pos; // causal + vision bidir

    // Load Q head into shared memory (max head_dim = 512 -> 2 KB)
    extern __shared__ float smem[];
    float* q_sh   = smem;                  // [head_dim]
    float* acc_sh = smem + head_dim;       // [head_dim]
    float* red_sh = smem + 2 * head_dim;   // [32]

    const float* q_ptr = q + (static_cast<int64_t>(b) * n_q_heads + qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_sh[d]   = q_ptr[d] * attn_scale;
        acc_sh[d] = 0.0f;
    }
    __syncthreads();

    float m_i = -1e30f;
    float l_i = 0.0f;
    const int kv_stride = n_kv_heads * head_dim;
    const int kv_head_off = kvh * head_dim;

    const bool use_paged = (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr);
    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_cache);
    const uint8_t*       v_u8   = static_cast<const uint8_t*>(v_cache);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    for (int t = start_pos; t <= end_pos; ++t) {
        int slot;
        const uint8_t*       tk_u8   = k_u8;
        const uint8_t*       tv_u8   = v_u8;
        const __nv_bfloat16* tk_bf16 = k_bf16;
        const __nv_bfloat16* tv_bf16 = v_bf16;
        if (use_paged) {
            int32_t phys_pg = d_page_table[t >> kGemma4KvPageShift];
            if (phys_pg < 0) continue;
            const void* kp = d_k_page_ptrs[phys_pg];
            const void* vp = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : kp;
            tk_u8   = static_cast<const uint8_t*>(kp);
            tv_u8   = static_cast<const uint8_t*>(vp);
            tk_bf16 = static_cast<const __nv_bfloat16*>(kp);
            tv_bf16 = static_cast<const __nv_bfloat16*>(vp);
            slot = t & kGemma4KvPageMask;
        } else {
            slot = is_sliding ? (t % cache_cap) : t;
        }
        int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off;

        float dot = 0.0f;
        if constexpr (USE_FP8_KV) {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                dot += q_sh[d] * (fp8_e4m3_to_f32(tk_u8[base + d]) * k_scale);
            }
        } else {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                dot += q_sh[d] * __bfloat162float(tk_bf16[base + d]);
            }
        }

        dot = warp_reduce_sum(dot);
        if (lane == 0) red_sh[wid] = dot;
        __syncthreads();

        float score = (threadIdx.x < nwarps) ? red_sh[threadIdx.x] : 0.0f;
        if (wid == 0) score = warp_reduce_sum(score);
        if (threadIdx.x == 0) red_sh[0] = score;
        __syncthreads();
        score = red_sh[0];

        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p     = expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        if constexpr (USE_FP8_KV) {
            float pv_scale = p * v_scale;
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                acc_sh[d] = acc_sh[d] * alpha + pv_scale * fp8_e4m3_to_f32(tv_u8[base + d]);
            }
        } else {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                acc_sh[d] = acc_sh[d] * alpha + p * __bfloat162float(tv_bf16[base + d]);
            }
        }
        __syncthreads();
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float* out_ptr = out + (static_cast<int64_t>(b) * n_q_heads + qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        out_ptr[d] = acc_sh[d] * inv_l;
    }
}

// Q-tiled FlashAttention prefill kernel (Q_TILE=8 for HD=256, Q_TILE=4 for HD=512).
// Loads each K,V token ONCE per Q_TILE queries, cutting global KV bandwidth 4x-8x.
template <int HEAD_DIM, bool USE_FP8_KV, int Q_TILE>
__global__ void gemma4_attention_prefill_tiled_kernel(
    const float* __restrict__ q,       // [B, n_q_heads, HEAD_DIM]
    const void*  __restrict__ k_cache, // [cache_cap, n_kv_heads, HEAD_DIM]
    const void*  __restrict__ v_cache, // [cache_cap, n_kv_heads, HEAD_DIM]
    float*       __restrict__ out,     // [B, n_q_heads, HEAD_DIM]
    int B, int n_q_heads, int n_kv_heads,
    int pos_offset, int cache_cap, int sliding_window, bool is_sliding,
    float attn_scale, float k_scale, float v_scale,
    const int32_t* __restrict__ d_pos = nullptr,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr,
    const int32_t* __restrict__ d_bidir_max_pos = nullptr)
{
    int tile_b = blockIdx.x / n_q_heads;
    int qh     = blockIdx.x % n_q_heads;
    int b_base = tile_b * Q_TILE;
    if (b_base >= B) return;
    int b_cnt  = min(Q_TILE, B - b_base);

    int gqa = n_q_heads / n_kv_heads;
    int kvh = qh / gqa;
    int p_off = (d_pos != nullptr) ? *d_pos : pos_offset;

    int q_pos_min = p_off + b_base;
    int q_pos_max = p_off + b_base + b_cnt - 1;
    int start_pos = 0;
    if (is_sliding && q_pos_min >= sliding_window) {
        start_pos = q_pos_min - sliding_window + 1;
    }
    int end_pos = (is_sliding && d_bidir_max_pos != nullptr) ? (p_off + B - 1) : q_pos_max;

    constexpr int ELEMS = HEAD_DIM / 32; // 8 for 256, 16 for 512
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int d_base = lane * ELEMS;

    float q_r[Q_TILE][ELEMS];
    float acc_r[Q_TILE][ELEMS];
    float m_w[Q_TILE];
    float l_w[Q_TILE];

    #pragma unroll
    for (int qi = 0; qi < Q_TILE; ++qi) {
        m_w[qi] = -1e30f;
        l_w[qi] = 0.0f;
        if (qi < b_cnt) {
            const float* q_ptr = q + (static_cast<int64_t>(b_base + qi) * n_q_heads + qh) * HEAD_DIM;
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                q_r[qi][i]   = q_ptr[d_base + i] * attn_scale;
                acc_r[qi][i] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                q_r[qi][i]   = 0.0f;
                acc_r[qi][i] = 0.0f;
            }
        }
    }

    const bool use_paged  = (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr);
    const int kv_stride   = n_kv_heads * HEAD_DIM;
    const int kv_head_off = kvh * HEAD_DIM;
    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_cache);
    const uint8_t*       v_u8   = static_cast<const uint8_t*>(v_cache);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);

    for (int t = start_pos + wid; t <= end_pos; t += 8) {
        int slot;
        const uint8_t*       tk_u8   = k_u8;
        const uint8_t*       tv_u8   = v_u8;
        const __nv_bfloat16* tk_bf16 = k_bf16;
        const __nv_bfloat16* tv_bf16 = v_bf16;
        if (use_paged) {
            int32_t phys_pg = d_page_table[t >> kGemma4KvPageShift];
            if (phys_pg < 0) continue;
            const void* kp = d_k_page_ptrs[phys_pg];
            const void* vp = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : kp;
            tk_u8   = static_cast<const uint8_t*>(kp);
            tv_u8   = static_cast<const uint8_t*>(vp);
            tk_bf16 = static_cast<const __nv_bfloat16*>(kp);
            tv_bf16 = static_cast<const __nv_bfloat16*>(vp);
            slot = t & kGemma4KvPageMask;
        } else {
            slot = is_sliding ? (t % cache_cap) : t;
        }
        int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off + d_base;

        float k_r[ELEMS];
        float v_r[ELEMS];
        if constexpr (USE_FP8_KV) {
            if constexpr (HEAD_DIM == 256) {
                uint2 kp = *reinterpret_cast<const uint2*>(tk_u8 + base);
                uint2 vp = *reinterpret_cast<const uint2*>(tv_u8 + base);
                uint32_t k0 = kp.x, k1 = kp.y, v0 = vp.x, v1 = vp.y;
                k_r[0] = fp8_e4m3_to_f32(k0 & 0xffu);         v_r[0] = fp8_e4m3_to_f32(v0 & 0xffu);
                k_r[1] = fp8_e4m3_to_f32((k0 >> 8) & 0xffu);  v_r[1] = fp8_e4m3_to_f32((v0 >> 8) & 0xffu);
                k_r[2] = fp8_e4m3_to_f32((k0 >> 16) & 0xffu); v_r[2] = fp8_e4m3_to_f32((v0 >> 16) & 0xffu);
                k_r[3] = fp8_e4m3_to_f32((k0 >> 24) & 0xffu); v_r[3] = fp8_e4m3_to_f32((v0 >> 24) & 0xffu);
                k_r[4] = fp8_e4m3_to_f32(k1 & 0xffu);         v_r[4] = fp8_e4m3_to_f32(v1 & 0xffu);
                k_r[5] = fp8_e4m3_to_f32((k1 >> 8) & 0xffu);  v_r[5] = fp8_e4m3_to_f32((v1 >> 8) & 0xffu);
                k_r[6] = fp8_e4m3_to_f32((k1 >> 16) & 0xffu); v_r[6] = fp8_e4m3_to_f32((v1 >> 16) & 0xffu);
                k_r[7] = fp8_e4m3_to_f32((k1 >> 24) & 0xffu); v_r[7] = fp8_e4m3_to_f32((v1 >> 24) & 0xffu);
            } else {
                uint4 kp = *reinterpret_cast<const uint4*>(tk_u8 + base);
                uint4 vp = *reinterpret_cast<const uint4*>(tv_u8 + base);
                uint32_t kw[4] = {kp.x, kp.y, kp.z, kp.w};
                uint32_t vw[4] = {vp.x, vp.y, vp.z, vp.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    k_r[w * 4 + 0] = fp8_e4m3_to_f32(kw[w] & 0xffu);
                    k_r[w * 4 + 1] = fp8_e4m3_to_f32((kw[w] >> 8) & 0xffu);
                    k_r[w * 4 + 2] = fp8_e4m3_to_f32((kw[w] >> 16) & 0xffu);
                    k_r[w * 4 + 3] = fp8_e4m3_to_f32((kw[w] >> 24) & 0xffu);
                    v_r[w * 4 + 0] = fp8_e4m3_to_f32(vw[w] & 0xffu);
                    v_r[w * 4 + 1] = fp8_e4m3_to_f32((vw[w] >> 8) & 0xffu);
                    v_r[w * 4 + 2] = fp8_e4m3_to_f32((vw[w] >> 16) & 0xffu);
                    v_r[w * 4 + 3] = fp8_e4m3_to_f32((vw[w] >> 24) & 0xffu);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                k_r[i] = __bfloat162float(tk_bf16[base + i]);
                v_r[i] = __bfloat162float(tv_bf16[base + i]);
            }
        }

        #pragma unroll
        for (int qi = 0; qi < Q_TILE; ++qi) {
            if (qi >= b_cnt) continue;
            int q_pos = p_off + b_base + qi;
            int q_start = (is_sliding && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
            int q_max = (is_sliding && d_bidir_max_pos != nullptr) ? d_bidir_max_pos[b_base + qi] : q_pos;
            if (t < q_start || t > q_max) continue;

            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) dot += q_r[qi][i] * k_r[i];
            if constexpr (USE_FP8_KV) dot *= k_scale;
            dot = warp_reduce_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);

            float m_new = fmaxf(m_w[qi], dot);
            float alpha = expf(m_w[qi] - m_new);
            float p     = expf(dot - m_new);
            l_w[qi] = l_w[qi] * alpha + p;
            m_w[qi] = m_new;

            float pv = USE_FP8_KV ? (p * v_scale) : p;
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                acc_r[qi][i] = acc_r[qi][i] * alpha + pv * v_r[i];
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * HEAD_DIM];

    for (int qi = 0; qi < b_cnt; ++qi) {
        if (lane == 0) {
            s_m[wid] = m_w[qi];
            s_l[wid] = l_w[qi];
        }
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            s_acc[wid * HEAD_DIM + d_base + i] = acc_r[qi][i];
        }
        __syncthreads();

        float* out_ptr = out + (static_cast<int64_t>(b_base + qi) * n_q_heads + qh) * HEAD_DIM;
        for (int d = threadIdx.x; d < HEAD_DIM; d += 256) {
            float m_global = -1e30f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w] > 0.0f) m_global = fmaxf(m_global, s_m[w]);
            }
            float l_global = 0.0f;
            float acc_d    = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[w] > 0.0f) {
                    float sc = expf(s_m[w] - m_global);
                    l_global += s_l[w] * sc;
                    acc_d    += s_acc[w * HEAD_DIM + d] * sc;
                }
            }
            out_ptr[d] = (l_global > 0.0f) ? (acc_d / l_global) : 0.0f;
        }
        __syncthreads();
    }
}

// ============================================================================
// Split-K FlashDecoding Attention for B <= 8 (Phase 1 + Phase 2)
// Eliminates single-block-per-head bottleneck and __syncthreads() in KV loop.
// ============================================================================

template <int HEAD_DIM, bool USE_FP8_KV, int SPLIT_K>
__global__ void gemma4_attn_splitk_phase1_kernel(
    const float* __restrict__ q,          // [B, n_q_heads, HEAD_DIM]
    const void*  __restrict__ k_cache,    // [cache_cap, n_kv_heads, HEAD_DIM]
    const void*  __restrict__ v_cache,    // [cache_cap, n_kv_heads, HEAD_DIM]
    float*       __restrict__ split_m,    // [B * n_q_heads, SPLIT_K]
    float*       __restrict__ split_l,    // [B * n_q_heads, SPLIT_K]
    float*       __restrict__ split_out,  // [B * n_q_heads, SPLIT_K, HEAD_DIM]
    int B, int n_q_heads, int n_kv_heads,
    int pos_offset, int cache_cap, int sliding_window, bool is_sliding,
    float attn_scale, float k_scale, float v_scale,
    const int32_t* __restrict__ d_pos = nullptr,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr)
{
    int bh = blockIdx.x;
    int sp = blockIdx.y;
    int b  = bh / n_q_heads;
    int qh = bh % n_q_heads;
    if (b >= B || sp >= SPLIT_K) return;

    int gqa = n_q_heads / n_kv_heads;
    int kvh = qh / gqa;
    int p_off = (d_pos != nullptr) ? *d_pos : pos_offset;
    int q_pos = p_off + b;

    int start_pos = 0;
    if (is_sliding && q_pos >= sliding_window) {
        start_pos = q_pos - sliding_window + 1;
    }
    int end_pos = q_pos;
    int total_len = end_pos - start_pos + 1;

    int chunk = (total_len + SPLIT_K - 1) / SPLIT_K;
    int t_beg = start_pos + sp * chunk;
    int t_end = t_beg + chunk;
    if (t_end > end_pos + 1) t_end = end_pos + 1;

    int64_t split_idx = static_cast<int64_t>(bh) * SPLIT_K + sp;
    if (t_beg >= t_end) {
        if (threadIdx.x == 0) {
            split_m[split_idx] = -1e30f;
            split_l[split_idx] = 0.0f;
        }
        return;
    }

    constexpr int ELEMS = HEAD_DIM / 32; // 8 for 256, 16 for 512
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int d_base = lane * ELEMS;

    const float* q_ptr = q + (static_cast<int64_t>(b) * n_q_heads + qh) * HEAD_DIM;
    float q_r[ELEMS];
    float acc_r[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        q_r[i]   = q_ptr[d_base + i] * attn_scale;
        acc_r[i] = 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    const int kv_stride   = n_kv_heads * HEAD_DIM;
    const int kv_head_off = kvh * HEAD_DIM;

    const bool use_paged  = (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr);
    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_cache);
    const uint8_t*       v_u8   = static_cast<const uint8_t*>(v_cache);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);

    for (int t = t_beg + wid; t < t_end; t += 8) {
        int slot;
        const uint8_t*       tk_u8   = k_u8;
        const uint8_t*       tv_u8   = v_u8;
        const __nv_bfloat16* tk_bf16 = k_bf16;
        const __nv_bfloat16* tv_bf16 = v_bf16;
        if (use_paged) {
            int32_t phys_pg = d_page_table[t >> kGemma4KvPageShift];
            if (phys_pg < 0) continue;
            const void* kp = d_k_page_ptrs[phys_pg];
            const void* vp = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : kp;
            tk_u8   = static_cast<const uint8_t*>(kp);
            tv_u8   = static_cast<const uint8_t*>(vp);
            tk_bf16 = static_cast<const __nv_bfloat16*>(kp);
            tv_bf16 = static_cast<const __nv_bfloat16*>(vp);
            slot = t & kGemma4KvPageMask;
        } else {
            slot = is_sliding ? (t % cache_cap) : t;
        }
        int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off + d_base;

        float dot = 0.0f;
        if constexpr (USE_FP8_KV) {
            if constexpr (HEAD_DIM == 256) {
                uint2 kp = *reinterpret_cast<const uint2*>(tk_u8 + base);
                uint32_t k0 = kp.x, k1 = kp.y;
                dot += q_r[0] * fp8_e4m3_to_f32(k0 & 0xffu);
                dot += q_r[1] * fp8_e4m3_to_f32((k0 >> 8) & 0xffu);
                dot += q_r[2] * fp8_e4m3_to_f32((k0 >> 16) & 0xffu);
                dot += q_r[3] * fp8_e4m3_to_f32((k0 >> 24) & 0xffu);
                dot += q_r[4] * fp8_e4m3_to_f32(k1 & 0xffu);
                dot += q_r[5] * fp8_e4m3_to_f32((k1 >> 8) & 0xffu);
                dot += q_r[6] * fp8_e4m3_to_f32((k1 >> 16) & 0xffu);
                dot += q_r[7] * fp8_e4m3_to_f32((k1 >> 24) & 0xffu);
            } else {
                uint4 kp = *reinterpret_cast<const uint4*>(tk_u8 + base);
                uint32_t words[4] = {kp.x, kp.y, kp.z, kp.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dot += q_r[w * 4 + 0] * fp8_e4m3_to_f32(words[w] & 0xffu);
                    dot += q_r[w * 4 + 1] * fp8_e4m3_to_f32((words[w] >> 8) & 0xffu);
                    dot += q_r[w * 4 + 2] * fp8_e4m3_to_f32((words[w] >> 16) & 0xffu);
                    dot += q_r[w * 4 + 3] * fp8_e4m3_to_f32((words[w] >> 24) & 0xffu);
                }
            }
            dot *= k_scale;
        } else {
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                dot += q_r[i] * __bfloat162float(tk_bf16[base + i]);
            }
        }

        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0);

        float m_new = fmaxf(m_w, score);
        float alpha = expf(m_w - m_new);
        float p     = expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        if constexpr (USE_FP8_KV) {
            float pv_scale = p * v_scale;
            if constexpr (HEAD_DIM == 256) {
                uint2 vp = *reinterpret_cast<const uint2*>(tv_u8 + base);
                uint32_t v0 = vp.x, v1 = vp.y;
                acc_r[0] = acc_r[0] * alpha + pv_scale * fp8_e4m3_to_f32(v0 & 0xffu);
                acc_r[1] = acc_r[1] * alpha + pv_scale * fp8_e4m3_to_f32((v0 >> 8) & 0xffu);
                acc_r[2] = acc_r[2] * alpha + pv_scale * fp8_e4m3_to_f32((v0 >> 16) & 0xffu);
                acc_r[3] = acc_r[3] * alpha + pv_scale * fp8_e4m3_to_f32((v0 >> 24) & 0xffu);
                acc_r[4] = acc_r[4] * alpha + pv_scale * fp8_e4m3_to_f32(v1 & 0xffu);
                acc_r[5] = acc_r[5] * alpha + pv_scale * fp8_e4m3_to_f32((v1 >> 8) & 0xffu);
                acc_r[6] = acc_r[6] * alpha + pv_scale * fp8_e4m3_to_f32((v1 >> 16) & 0xffu);
                acc_r[7] = acc_r[7] * alpha + pv_scale * fp8_e4m3_to_f32((v1 >> 24) & 0xffu);
            } else {
                uint4 vp = *reinterpret_cast<const uint4*>(tv_u8 + base);
                uint32_t words[4] = {vp.x, vp.y, vp.z, vp.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    acc_r[w * 4 + 0] = acc_r[w * 4 + 0] * alpha + pv_scale * fp8_e4m3_to_f32(words[w] & 0xffu);
                    acc_r[w * 4 + 1] = acc_r[w * 4 + 1] * alpha + pv_scale * fp8_e4m3_to_f32((words[w] >> 8) & 0xffu);
                    acc_r[w * 4 + 2] = acc_r[w * 4 + 2] * alpha + pv_scale * fp8_e4m3_to_f32((words[w] >> 16) & 0xffu);
                    acc_r[w * 4 + 3] = acc_r[w * 4 + 3] * alpha + pv_scale * fp8_e4m3_to_f32((words[w] >> 24) & 0xffu);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                acc_r[i] = acc_r[i] * alpha + p * __bfloat162float(tv_bf16[base + i]);
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * HEAD_DIM];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        s_acc[wid * HEAD_DIM + d_base + i] = acc_r[i];
    }
    __syncthreads();

    if (wid == 0) {
        float m_g = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
        }
        float l_g = 0.0f;
        float scale_w[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_g) : 0.0f;
            scale_w[w] = sc;
            l_g += s_l[w] * sc;
        }
        if (lane == 0) {
            split_m[split_idx] = m_g;
            split_l[split_idx] = l_g;
        }
        float* dst = split_out + split_idx * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            int d = d_base + i;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_acc[w * HEAD_DIM + d] * scale_w[w];
            }
            dst[d] = sum;
        }
    }
}

template <int HEAD_DIM, int SPLIT_K>
__global__ void gemma4_attn_splitk_phase2_kernel(
    const float* __restrict__ split_m,   // [B * n_q_heads, SPLIT_K]
    const float* __restrict__ split_l,   // [B * n_q_heads, SPLIT_K]
    const float* __restrict__ split_out, // [B * n_q_heads, SPLIT_K, HEAD_DIM]
    float*       __restrict__ out,       // [B * n_q_heads, HEAD_DIM]
    int total_bh)
{
    int bh = blockIdx.x;
    if (bh >= total_bh) return;

    const float* m_ptr = split_m + static_cast<int64_t>(bh) * SPLIT_K;
    const float* l_ptr = split_l + static_cast<int64_t>(bh) * SPLIT_K;

    float m_g = -1e30f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        if (l_ptr[s] > 0.0f) m_g = fmaxf(m_g, m_ptr[s]);
    }
    float l_g = 0.0f;
    float sc[SPLIT_K];
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        float w = (l_ptr[s] > 0.0f) ? expf(m_ptr[s] - m_g) : 0.0f;
        sc[s] = w;
        l_g += l_ptr[s] * w;
    }
    float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;

    const float* src_base = split_out + static_cast<int64_t>(bh) * SPLIT_K * HEAD_DIM;
    float* dst = out + static_cast<int64_t>(bh) * HEAD_DIM;
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            if (sc[s] > 0.0f) {
                acc += src_base[static_cast<int64_t>(s) * HEAD_DIM + d] * sc[s];
            }
        }
        dst[d] = acc * inv_l;
    }
}

// ============================================================================
// Batched Split-K FlashDecoding Attention for B >= 2 independent slots
// Supports both sliding ring-buffer KV and paged/contiguous global KV.
// ============================================================================

template <int HEAD_DIM, bool USE_FP8_KV, int SPLIT_K>
__global__ void gemma4_attn_splitk_phase1_batched_kernel(
    const float*          __restrict__ q,                  // [B, n_q_heads, HEAD_DIM]
    void* const*          __restrict__ d_batch_k_sliding,  // [B] per-slot k_cache ptr
    void* const*          __restrict__ d_batch_v_sliding,  // [B] per-slot v_cache ptr
    const int32_t*        __restrict__ d_batch_pos,        // [B] per-slot query pos
    float*                __restrict__ split_m,            // [B * n_q_heads, SPLIT_K]
    float*                __restrict__ split_l,            // [B * n_q_heads, SPLIT_K]
    float*                __restrict__ split_out,          // [B * n_q_heads, SPLIT_K, HEAD_DIM]
    int B, int n_q_heads, int n_kv_heads,
    int cache_cap, int sliding_window, bool is_sliding,
    float attn_scale, float k_scale, float v_scale,
    const int32_t* const* __restrict__ d_batch_page_tables = nullptr,
    void* const*          __restrict__ d_k_page_ptrs = nullptr,
    void* const*          __restrict__ d_v_page_ptrs = nullptr)
{
    int bh = blockIdx.x;
    int sp = blockIdx.y;
    int b  = bh / n_q_heads;
    int qh = bh % n_q_heads;
    if (b >= B || sp >= SPLIT_K) return;

    int gqa   = n_q_heads / n_kv_heads;
    int kvh   = qh / gqa;
    int q_pos = d_batch_pos[b];

    int start_pos = 0;
    if (is_sliding && q_pos >= sliding_window) {
        start_pos = q_pos - sliding_window + 1;
    }
    int end_pos   = q_pos;
    int total_len = end_pos - start_pos + 1;

    int chunk = (total_len + SPLIT_K - 1) / SPLIT_K;
    int t_beg = start_pos + sp * chunk;
    int t_end = t_beg + chunk;
    if (t_end > end_pos + 1) t_end = end_pos + 1;

    int64_t split_idx = static_cast<int64_t>(bh) * SPLIT_K + sp;
    if (t_beg >= t_end) {
        if (threadIdx.x == 0) {
            split_m[split_idx] = -1e30f;
            split_l[split_idx] = 0.0f;
        }
        return;
    }

    constexpr int ELEMS = HEAD_DIM / 32; // 8 for 256, 16 for 512
    int lane   = threadIdx.x & 31;
    int wid    = threadIdx.x >> 5;
    int d_base = lane * ELEMS;

    const float* q_ptr = q + (static_cast<int64_t>(b) * n_q_heads + qh) * HEAD_DIM;
    float q_r[ELEMS];
    float acc_r[ELEMS];
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        q_r[i]   = q_ptr[d_base + i] * attn_scale;
        acc_r[i] = 0.0f;
    }

    float m_w = -1e30f;
    float l_w = 0.0f;
    const int kv_stride   = n_kv_heads * HEAD_DIM;
    const int kv_head_off = kvh * HEAD_DIM;

    const int32_t* pt     = (!is_sliding && d_batch_page_tables != nullptr) ? d_batch_page_tables[b] : nullptr;
    const bool use_paged  = (!is_sliding && pt != nullptr && d_k_page_ptrs != nullptr);
    const void* k_cache   = use_paged ? nullptr : d_batch_k_sliding[b];
    const void* v_cache   = use_paged ? nullptr : d_batch_v_sliding[b];
    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_cache);
    const uint8_t*       v_u8   = static_cast<const uint8_t*>(v_cache);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);

    for (int t = t_beg + wid; t < t_end; t += 8) {
        int slot;
        const uint8_t*       tk_u8   = k_u8;
        const uint8_t*       tv_u8   = v_u8;
        const __nv_bfloat16* tk_bf16 = k_bf16;
        const __nv_bfloat16* tv_bf16 = v_bf16;
        if (use_paged) {
            int32_t phys_pg = pt[t >> kGemma4KvPageShift];
            if (phys_pg < 0) continue;
            const void* kp = d_k_page_ptrs[phys_pg];
            const void* vp = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : kp;
            tk_u8   = static_cast<const uint8_t*>(kp);
            tv_u8   = static_cast<const uint8_t*>(vp);
            tk_bf16 = static_cast<const __nv_bfloat16*>(kp);
            tv_bf16 = static_cast<const __nv_bfloat16*>(vp);
            slot = t & kGemma4KvPageMask;
        } else {
            slot = is_sliding ? (t % cache_cap) : t;
        }
        int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off + d_base;

        float dot = 0.0f;
        if constexpr (USE_FP8_KV) {
            if constexpr (HEAD_DIM == 256) {
                uint2 kp = *reinterpret_cast<const uint2*>(tk_u8 + base);
                uint32_t k0 = kp.x, k1 = kp.y;
                dot += q_r[0] * fp8_e4m3_to_f32(k0 & 0xffu);
                dot += q_r[1] * fp8_e4m3_to_f32((k0 >> 8) & 0xffu);
                dot += q_r[2] * fp8_e4m3_to_f32((k0 >> 16) & 0xffu);
                dot += q_r[3] * fp8_e4m3_to_f32((k0 >> 24) & 0xffu);
                dot += q_r[4] * fp8_e4m3_to_f32(k1 & 0xffu);
                dot += q_r[5] * fp8_e4m3_to_f32((k1 >> 8) & 0xffu);
                dot += q_r[6] * fp8_e4m3_to_f32((k1 >> 16) & 0xffu);
                dot += q_r[7] * fp8_e4m3_to_f32((k1 >> 24) & 0xffu);
            } else {
                uint4 kp = *reinterpret_cast<const uint4*>(tk_u8 + base);
                uint32_t words[4] = {kp.x, kp.y, kp.z, kp.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    dot += q_r[w * 4 + 0] * fp8_e4m3_to_f32(words[w] & 0xffu);
                    dot += q_r[w * 4 + 1] * fp8_e4m3_to_f32((words[w] >> 8) & 0xffu);
                    dot += q_r[w * 4 + 2] * fp8_e4m3_to_f32((words[w] >> 16) & 0xffu);
                    dot += q_r[w * 4 + 3] * fp8_e4m3_to_f32((words[w] >> 24) & 0xffu);
                }
            }
            dot *= k_scale;
        } else {
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                dot += q_r[i] * __bfloat162float(tk_bf16[base + i]);
            }
        }

        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0);

        float m_new = fmaxf(m_w, score);
        float alpha = expf(m_w - m_new);
        float p     = expf(score - m_new);
        l_w = l_w * alpha + p;
        m_w = m_new;

        if constexpr (USE_FP8_KV) {
            float pv_scale = p * v_scale;
            if constexpr (HEAD_DIM == 256) {
                uint2 vp = *reinterpret_cast<const uint2*>(tv_u8 + base);
                uint32_t v0 = vp.x, v1 = vp.y;
                acc_r[0] = acc_r[0] * alpha + pv_scale * fp8_e4m3_to_f32(v0 & 0xffu);
                acc_r[1] = acc_r[1] * alpha + pv_scale * fp8_e4m3_to_f32((v0 >> 8) & 0xffu);
                acc_r[2] = acc_r[2] * alpha + pv_scale * fp8_e4m3_to_f32((v0 >> 16) & 0xffu);
                acc_r[3] = acc_r[3] * alpha + pv_scale * fp8_e4m3_to_f32((v0 >> 24) & 0xffu);
                acc_r[4] = acc_r[4] * alpha + pv_scale * fp8_e4m3_to_f32(v1 & 0xffu);
                acc_r[5] = acc_r[5] * alpha + pv_scale * fp8_e4m3_to_f32((v1 >> 8) & 0xffu);
                acc_r[6] = acc_r[6] * alpha + pv_scale * fp8_e4m3_to_f32((v1 >> 16) & 0xffu);
                acc_r[7] = acc_r[7] * alpha + pv_scale * fp8_e4m3_to_f32((v1 >> 24) & 0xffu);
            } else {
                uint4 vp = *reinterpret_cast<const uint4*>(tv_u8 + base);
                uint32_t words[4] = {vp.x, vp.y, vp.z, vp.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    acc_r[w * 4 + 0] = acc_r[w * 4 + 0] * alpha + pv_scale * fp8_e4m3_to_f32(words[w] & 0xffu);
                    acc_r[w * 4 + 1] = acc_r[w * 4 + 1] * alpha + pv_scale * fp8_e4m3_to_f32((words[w] >> 8) & 0xffu);
                    acc_r[w * 4 + 2] = acc_r[w * 4 + 2] * alpha + pv_scale * fp8_e4m3_to_f32((words[w] >> 16) & 0xffu);
                    acc_r[w * 4 + 3] = acc_r[w * 4 + 3] * alpha + pv_scale * fp8_e4m3_to_f32((words[w] >> 24) & 0xffu);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                acc_r[i] = acc_r[i] * alpha + p * __bfloat162float(tv_bf16[base + i]);
            }
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8 * HEAD_DIM];

    if (lane == 0) {
        s_m[wid] = m_w;
        s_l[wid] = l_w;
    }
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        s_acc[wid * HEAD_DIM + d_base + i] = acc_r[i];
    }
    __syncthreads();

    if (wid == 0) {
        float m_g = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
        }
        float l_g = 0.0f;
        float scale_w[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_g) : 0.0f;
            scale_w[w] = sc;
            l_g += s_l[w] * sc;
        }
        if (lane == 0) {
            split_m[split_idx] = m_g;
            split_l[split_idx] = l_g;
        }
        float* dst = split_out + split_idx * HEAD_DIM;
        #pragma unroll
        for (int i = 0; i < ELEMS; ++i) {
            int d = d_base + i;
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_acc[w * HEAD_DIM + d] * scale_w[w];
            }
            dst[d] = sum;
        }
    }
}

template <int HEAD_DIM, int SPLIT_K>
__global__ void gemma4_attn_splitk_phase2_batched_kernel(
    const float* __restrict__ split_m,   // [B * n_q_heads, SPLIT_K]
    const float* __restrict__ split_l,   // [B * n_q_heads, SPLIT_K]
    const float* __restrict__ split_out, // [B * n_q_heads, SPLIT_K, HEAD_DIM]
    float*       __restrict__ out,       // [B * n_q_heads, HEAD_DIM]
    int total_bh)
{
    int bh = blockIdx.x;
    if (bh >= total_bh) return;

    const float* m_ptr = split_m + static_cast<int64_t>(bh) * SPLIT_K;
    const float* l_ptr = split_l + static_cast<int64_t>(bh) * SPLIT_K;

    float m_g = -1e30f;
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        if (l_ptr[s] > 0.0f) m_g = fmaxf(m_g, m_ptr[s]);
    }
    float l_g = 0.0f;
    float sc[SPLIT_K];
    #pragma unroll
    for (int s = 0; s < SPLIT_K; ++s) {
        float w = (l_ptr[s] > 0.0f) ? expf(m_ptr[s] - m_g) : 0.0f;
        sc[s] = w;
        l_g += l_ptr[s] * w;
    }
    float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;

    const float* src_base = split_out + static_cast<int64_t>(bh) * SPLIT_K * HEAD_DIM;
    float* dst = out + static_cast<int64_t>(bh) * HEAD_DIM;
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            if (sc[s] > 0.0f) {
                acc += src_base[static_cast<int64_t>(s) * HEAD_DIM + d] * sc[s];
            }
        }
        dst[d] = acc * inv_l;
    }
}

// ============================================================================
// 6. F8_E4M3 GEMV / GEMM (Attention Q/K/V/O projections)
//    W: [N, K] in F8_E4M3, W_scale: [N] in BF16 (per-row)
//    X: [M, K] in F32,     Y: [M, N] in F32
//    Each warp computes 1 output element (m, n), vectorizing 4 FP8 bytes/iter.
// ============================================================================

__global__ void __launch_bounds__(256) gemm_f8_e4m3_kernel(
    const float*         __restrict__ X,       // [M, K]
    const uint8_t*       __restrict__ W,       // [N, K]
    const __nv_bfloat16* __restrict__ W_scale, // [N]
    float*               __restrict__ Y,       // [M, N]
    int M, int N, int K)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int n = blockIdx.x * warps_per_block + wid;
    int m = blockIdx.y;
    if (m >= M || n >= N) return;

    const float4*  x4   = reinterpret_cast<const float4*>(X + static_cast<int64_t>(m) * K);
    const uint8_t* wrow = W + static_cast<int64_t>(n) * K;
    const bool aligned32 = ((reinterpret_cast<uintptr_t>(wrow) & 31u) == 0u) && ((K & 31) == 0);

    float acc = 0.0f;
    if (aligned32) {
        int k32 = K >> 5;
        for (int i = lane; i < k32; i += 32) {
            uint8_vec wv = ld_global_v8_ef(wrow + (i << 5));
            int b4 = i << 3;
            acc += dot16_fp8_f32(wv.lo, __ldg(&x4[b4 + 0]), __ldg(&x4[b4 + 1]), __ldg(&x4[b4 + 2]), __ldg(&x4[b4 + 3]));
            acc += dot16_fp8_f32(wv.hi, __ldg(&x4[b4 + 4]), __ldg(&x4[b4 + 5]), __ldg(&x4[b4 + 6]), __ldg(&x4[b4 + 7]));
        }
    } else {
        int k16 = K >> 4;
        const uint4* wr = reinterpret_cast<const uint4*>(wrow);
        for (int i = lane; i < k16; i += 32) {
            uint4 wv = ld_global_u4_ef(&wr[i]);
            int b4 = i << 2;
            acc += dot16_fp8_f32(wv, __ldg(&x4[b4 + 0]), __ldg(&x4[b4 + 1]), __ldg(&x4[b4 + 2]), __ldg(&x4[b4 + 3]));
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float sc = (W_scale != nullptr) ? __bfloat162float(__ldg(&W_scale[n])) : 1.0f;
        Y[static_cast<int64_t>(m) * N + n] = acc * sc;
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256) gemm_f8_e4m3_batch_kernel(
    const float*         __restrict__ X,       // [M, K]
    const uint8_t*       __restrict__ W,       // [N, K]
    const __nv_bfloat16* __restrict__ W_scale, // [N]
    float*               __restrict__ Y,       // [M, N]
    int M, int N, int K)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int n = blockIdx.x * warps_per_block + wid;
    if (n >= N) return;

    const uint4* wrow16 = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(n) * K);
    int k16 = K >> 4;

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k16; i += 32) {
        uint4 w16 = ld_global_u4_ef(&wrow16[i]);
        float2 f0 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.x));
        float2 f1 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.x >> 16));
        float2 f2 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.y));
        float2 f3 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.y >> 16));
        float2 f4 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.z));
        float2 f5 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.z >> 16));
        float2 f6 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.w));
        float2 f7 = fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(w16.w >> 16));
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<int64_t>(m) * K);
                float4 x0 = __ldg(&x4[i * 4 + 0]);
                float4 x1 = __ldg(&x4[i * 4 + 1]);
                float4 x2 = __ldg(&x4[i * 4 + 2]);
                float4 x3 = __ldg(&x4[i * 4 + 3]);
                float s = fmaf(x0.x, f0.x, x0.y * f0.y);
                s = fmaf(x0.z, f1.x, fmaf(x0.w, f1.y, s));
                s = fmaf(x1.x, f2.x, fmaf(x1.y, f2.y, s));
                s = fmaf(x1.z, f3.x, fmaf(x1.w, f3.y, s));
                s = fmaf(x2.x, f4.x, fmaf(x2.y, f4.y, s));
                s = fmaf(x2.z, f5.x, fmaf(x2.w, f5.y, s));
                s = fmaf(x3.x, f6.x, fmaf(x3.y, f6.y, s));
                s = fmaf(x3.z, f7.x, fmaf(x3.w, f7.y, s));
                acc[m] += s;
            }
        }
    }

    float sc = (W_scale != nullptr) ? __bfloat162float(__ldg(&W_scale[n])) : 1.0f;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) Y[static_cast<int64_t>(m) * N + n] = v * sc;
        }
    }
}

// ============================================================================
// 7. NVFP4 (E2M1 + F8_E4M3 block-16 scale + F32 weight_global_scale) GEMV/GEMM
// ============================================================================

// Shared Blackwell NVFP4 UE4M3 block-scale swizzle index (128x4 tile layout)
__device__ __forceinline__ size_t nvfp4_sf_swizzle_idx(int r, int kb, int num_k_tiles) {
    int row_tile = r >> 7;
    int r_in     = r & 127;
    int r_grp    = r_in >> 5;
    int r_lane   = r_in & 31;
    int k_tile   = kb >> 2;
    int k_in     = kb & 3;
    return (((static_cast<size_t>(row_tile) * num_k_tiles + k_tile) * 32 + r_lane) * 16)
           + r_grp * 4 + k_in;
}

inline size_t nvfp4_swizzled_scale_bytes(int N, int K) {
    size_t rows_pad = static_cast<size_t>(((N + 127) >> 7) << 7);
    size_t k_pad    = static_cast<size_t>((((K >> 4) + 3) >> 2) << 2);
    return rows_pad * k_pad;
}

inline bool nvfp4_can_swizzle_inplace(int N, int K) {
    return ((N & 127) == 0) && (((K >> 4) & 3) == 0);
}

template <bool SwizzledScale = false>
__global__ void __launch_bounds__(256) gemm_nvfp4_kernel(
    const float*   __restrict__ X,        // [M, K]
    const uint8_t* __restrict__ W_packed, // [N, K/2]
    const uint8_t* __restrict__ W_scale,  // [N, K/16] linear or Blackwell-swizzled (F8_E4M3)
    float*         __restrict__ Y,        // [M, N]
    int M, int N, int K,
    float inv_global_scale,
    float out_scale = 1.0f,
    bool  accumulate = false)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int n0 = blockIdx.x * (warps_per_block * 2) + wid * 2;
    int n1 = n0 + 1;
    int m = blockIdx.y;
    if (m >= M || n0 >= N) return;

    int n_blocks16  = K >> 4;
    int num_k_tiles = (n_blocks16 + 3) >> 2;
    const float4*  x4    = reinterpret_cast<const float4*>(X + static_cast<int64_t>(m) * K);
    const uint8_t* wrow0 = W_packed + static_cast<int64_t>(n0) * (K >> 1);
    const uint8_t* wrow1 = (n1 < N) ? (W_packed + static_cast<int64_t>(n1) * (K >> 1)) : nullptr;
    const uint8_t* srow0 = !SwizzledScale ? (W_scale + static_cast<int64_t>(n0) * n_blocks16) : nullptr;
    const uint8_t* srow1 = (!SwizzledScale && n1 < N) ? (W_scale + static_cast<int64_t>(n1) * n_blocks16) : nullptr;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    bool aligned16 = ((n_blocks16 & 1) == 0) &&
                     ((reinterpret_cast<uintptr_t>(wrow0) & 15u) == 0u) &&
                     (!wrow1 || ((reinterpret_cast<uintptr_t>(wrow1) & 15u) == 0u));

    if (aligned16) {
        int n_blk32 = n_blocks16 >> 1;
        const uint4* w0_16 = reinterpret_cast<const uint4*>(wrow0);
        const uint4* w1_16 = wrow1 ? reinterpret_cast<const uint4*>(wrow1) : nullptr;
        for (int b32 = lane; b32 < n_blk32; b32 += 32) {
            int blk0 = b32 << 1;
            int blk1 = blk0 + 1;
            uint4 q0 = ld_global_u4_ef(&w0_16[b32]);
            uint4 q1 = w1_16 ? ld_global_u4_ef(&w1_16[b32]) : make_uint4(0, 0, 0, 0);

            float bs0a = fp8_e4m3_to_f32(SwizzledScale
                ? __ldg(&W_scale[nvfp4_sf_swizzle_idx(n0, blk0, num_k_tiles)])
                : __ldg(&srow0[blk0]));
            float bs0b = fp8_e4m3_to_f32(SwizzledScale
                ? __ldg(&W_scale[nvfp4_sf_swizzle_idx(n0, blk1, num_k_tiles)])
                : __ldg(&srow0[blk1]));

            int xb0 = blk0 << 2;
            float4 x0 = __ldg(&x4[xb0 + 0]);
            float4 x1 = __ldg(&x4[xb0 + 1]);
            float4 x2 = __ldg(&x4[xb0 + 2]);
            float4 x3 = __ldg(&x4[xb0 + 3]);
            acc0 = fmaf(dot16_nvfp4_f32(make_uint2(q0.x, q0.y), x0, x1, x2, x3), bs0a, acc0);
            if (w1_16) {
                float bs1a = fp8_e4m3_to_f32(SwizzledScale
                    ? __ldg(&W_scale[nvfp4_sf_swizzle_idx(n1, blk0, num_k_tiles)])
                    : __ldg(&srow1[blk0]));
                acc1 = fmaf(dot16_nvfp4_f32(make_uint2(q1.x, q1.y), x0, x1, x2, x3), bs1a, acc1);
            }

            float4 y0 = __ldg(&x4[xb0 + 4]);
            float4 y1 = __ldg(&x4[xb0 + 5]);
            float4 y2 = __ldg(&x4[xb0 + 6]);
            float4 y3 = __ldg(&x4[xb0 + 7]);
            acc0 = fmaf(dot16_nvfp4_f32(make_uint2(q0.z, q0.w), y0, y1, y2, y3), bs0b, acc0);
            if (w1_16) {
                float bs1b = fp8_e4m3_to_f32(SwizzledScale
                    ? __ldg(&W_scale[nvfp4_sf_swizzle_idx(n1, blk1, num_k_tiles)])
                    : __ldg(&srow1[blk1]));
                acc1 = fmaf(dot16_nvfp4_f32(make_uint2(q1.z, q1.w), y0, y1, y2, y3), bs1b, acc1);
            }
        }
    } else {
        const uint2* w0_8 = reinterpret_cast<const uint2*>(wrow0);
        const uint2* w1_8 = wrow1 ? reinterpret_cast<const uint2*>(wrow1) : nullptr;
        for (int blk = lane; blk < n_blocks16; blk += 32) {
            uint2 q0 = ld_global_u2_ef(&w0_8[blk]);
            uint2 q1 = w1_8 ? ld_global_u2_ef(&w1_8[blk]) : make_uint2(0, 0);
            float bs0 = fp8_e4m3_to_f32(SwizzledScale
                ? __ldg(&W_scale[nvfp4_sf_swizzle_idx(n0, blk, num_k_tiles)])
                : __ldg(&srow0[blk]));
            int xb = blk << 2;
            float4 x0 = __ldg(&x4[xb + 0]);
            float4 x1 = __ldg(&x4[xb + 1]);
            float4 x2 = __ldg(&x4[xb + 2]);
            float4 x3 = __ldg(&x4[xb + 3]);
            acc0 = fmaf(dot16_nvfp4_f32(q0, x0, x1, x2, x3), bs0, acc0);
            if (w1_8) {
                float bs1 = fp8_e4m3_to_f32(SwizzledScale
                    ? __ldg(&W_scale[nvfp4_sf_swizzle_idx(n1, blk, num_k_tiles)])
                    : __ldg(&srow1[blk]));
                acc1 = fmaf(dot16_nvfp4_f32(q1, x0, x1, x2, x3), bs1, acc1);
            }
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) {
        float val = acc0 * inv_global_scale * out_scale;
        int64_t idx = static_cast<int64_t>(m) * N + n0;
        if (accumulate) Y[idx] += val;
        else            Y[idx]  = val;
    }
    if (n1 < N) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) {
            float val = acc1 * inv_global_scale * out_scale;
            int64_t idx = static_cast<int64_t>(m) * N + n1;
            if (accumulate) Y[idx] += val;
            else            Y[idx]  = val;
        }
    }
}

template <int MAX_M, bool SwizzledScale = false>
__global__ void __launch_bounds__(256) gemm_nvfp4_batch_kernel(
    const float*   __restrict__ X,        // [M, K]
    const uint8_t* __restrict__ W_packed, // [N, K/2]
    const uint8_t* __restrict__ W_scale,  // [N, K/16] linear or Blackwell-swizzled (F8_E4M3)
    float*         __restrict__ Y,        // [M, N]
    int M, int N, int K,
    float inv_global_scale,
    float out_scale,
    bool  accumulate)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int n = blockIdx.x * warps_per_block + wid;
    if (n >= N) return;

    int n_blocks16  = K >> 4;
    int num_k_tiles = (n_blocks16 + 3) >> 2;
    const uint2*   wrow8 = reinterpret_cast<const uint2*>(W_packed + static_cast<int64_t>(n) * (K >> 1));
    const uint8_t* srow  = SwizzledScale ? nullptr : (W_scale + static_cast<int64_t>(n) * n_blocks16);

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int blk = lane; blk < n_blocks16; blk += 32) {
        uint2 wp = ld_global_u2_ef(&wrow8[blk]);
        uint8_t s_byte = SwizzledScale
            ? __ldg(&W_scale[nvfp4_sf_swizzle_idx(n, blk, num_k_tiles)])
            : __ldg(&srow[blk]);
        float bs = fp8_e4m3_to_f32(s_byte);
        uint32_t lo = wp.x, hi = wp.y;
        float2 f0 = e2m1x2_to_f32x2(static_cast<uint8_t>(lo));
        float2 f1 = e2m1x2_to_f32x2(static_cast<uint8_t>(lo >> 8));
        float2 f2 = e2m1x2_to_f32x2(static_cast<uint8_t>(lo >> 16));
        float2 f3 = e2m1x2_to_f32x2(static_cast<uint8_t>(lo >> 24));
        float2 f4 = e2m1x2_to_f32x2(static_cast<uint8_t>(hi));
        float2 f5 = e2m1x2_to_f32x2(static_cast<uint8_t>(hi >> 8));
        float2 f6 = e2m1x2_to_f32x2(static_cast<uint8_t>(hi >> 16));
        float2 f7 = e2m1x2_to_f32x2(static_cast<uint8_t>(hi >> 24));
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<int64_t>(m) * K);
                float4 x0 = __ldg(&x4[blk * 4 + 0]);
                float4 x1 = __ldg(&x4[blk * 4 + 1]);
                float4 x2 = __ldg(&x4[blk * 4 + 2]);
                float4 x3 = __ldg(&x4[blk * 4 + 3]);
                float bsum = fmaf(x0.x, f0.x, x0.y * f0.y);
                bsum = fmaf(x0.z, f1.x, fmaf(x0.w, f1.y, bsum));
                bsum = fmaf(x1.x, f2.x, fmaf(x1.y, f2.y, bsum));
                bsum = fmaf(x1.z, f3.x, fmaf(x1.w, f3.y, bsum));
                bsum = fmaf(x2.x, f4.x, fmaf(x2.y, f4.y, bsum));
                bsum = fmaf(x2.z, f5.x, fmaf(x2.w, f5.y, bsum));
                bsum = fmaf(x3.x, f6.x, fmaf(x3.y, f6.y, bsum));
                bsum = fmaf(x3.z, f7.x, fmaf(x3.w, f7.y, bsum));
                acc[m] = fmaf(bsum, bs, acc[m]);
            }
        }
    }

    float scale = inv_global_scale * out_scale;
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                int64_t idx = static_cast<int64_t>(m) * N + n;
                if (accumulate) Y[idx] += v * scale;
                else            Y[idx]  = v * scale;
            }
        }
    }
}
// ============================================================================
// 8. GeGLU with gelu_pytorch_tanh: out[i] = gelu_tanh(gate[i]) * up[i]
// ============================================================================

__device__ __forceinline__ float gelu_pytorch_tanh(float x) {
    static constexpr float kSqrt2OverPi = 0.7978845608028654f;
    static constexpr float kCoeff       = 0.044715f;
    float inner = kSqrt2OverPi * (x + kCoeff * x * x * x);
    return 0.5f * x * (1.0f + tanhf(inner));
}

__global__ void __launch_bounds__(256) geglu_tanh_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = gelu_pytorch_tanh(gate[i]) * up[i];
    }
}

// ============================================================================
// 9. MoE Router (top-8 of 128)
//    Input: x_routed [B, D] already unit-RMSNorm'd and scaled by router.scale / sqrt(D)
//    Weights: router_proj [128, D] (BF16), per_expert_scale [128] (BF16)
//    Output: topk_ids [B, 8] (int32), topk_weights [B, 8] (float32)
// ============================================================================

__global__ void moe_router_top8_of_128_kernel(
    const float*         __restrict__ x_routed,         // [B, D]
    const __nv_bfloat16* __restrict__ router_proj,      // [128, D]
    const __nv_bfloat16* __restrict__ per_expert_scale, // [128]
    int32_t*             __restrict__ topk_ids,         // [B, 8]
    float*               __restrict__ topk_weights,     // [B, 8]
    int B, int D, int num_experts, int top_k)
{
    // 1 block (128 threads = 4 warps) per token b; thread e computes logit for expert e
    int b = blockIdx.x;
    if (b >= B) return;

    __shared__ float logits[128];
    int e = threadIdx.x;
    const float* xrow = x_routed + static_cast<int64_t>(b) * D;

    if (e < num_experts) {
        const __nv_bfloat16* wrow = router_proj + static_cast<int64_t>(e) * D;
        const float4* x4 = reinterpret_cast<const float4*>(xrow);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(wrow);
        float acc = 0.0f;
        int d4 = D >> 2;
        for (int i = 0; i < d4; ++i) {
            float4 xv = x4[i];
            float2 w0 = __bfloat1622float2(w2[i * 2 + 0]);
            float2 w1 = __bfloat1622float2(w2[i * 2 + 1]);
            acc += xv.x * w0.x + xv.y * w0.y + xv.z * w1.x + xv.w * w1.y;
        }
        logits[e] = acc;
    } else {
        logits[e] = -1e30f;
    }
    __syncthreads();

    // Thread 0 performs numerically stable softmax + top-8 selection + renorm + per_expert_scale
    if (threadIdx.x == 0) {
        float max_l = -1e30f;
        for (int i = 0; i < num_experts; ++i) max_l = fmaxf(max_l, logits[i]);

        float sum_exp = 0.0f;
        for (int i = 0; i < num_experts; ++i) {
            logits[i] = expf(logits[i] - max_l);
            sum_exp += logits[i];
        }
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (int i = 0; i < num_experts; ++i) logits[i] *= inv_sum;

        int   best_id[8];
        float best_w[8];
        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int   bi = 0;
            float bw = -1.0f;
            for (int i = 0; i < num_experts; ++i) {
                if (logits[i] > bw) {
                    bw = logits[i];
                    bi = i;
                }
            }
            best_id[k] = bi;
            best_w[k]  = bw;
            top_sum   += bw;
            logits[bi] = -2.0f;
        }

        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            int eid = best_id[k];
            float pes = (per_expert_scale != nullptr) ? __bfloat162float(per_expert_scale[eid]) : 1.0f;
            topk_ids[b * top_k + k]     = eid;
            topk_weights[b * top_k + k] = (best_w[k] * inv_top) * pes;
        }
    }
}

__global__ void moe_router_logits_parallel_kernel(
    const float*         __restrict__ x_routed,    // [B, D]
    const __nv_bfloat16* __restrict__ router_proj, // [num_experts, D]
    float*               __restrict__ logits_out,  // [B, num_experts]
    int B, int D, int num_experts)
{
    __shared__ float s_x[4096];
    int b = blockIdx.y;
    if (b >= B) return;

    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int e    = blockIdx.x * warps_per_block + wid;

    const float* xrow = x_routed + static_cast<int64_t>(b) * D;
    int d4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);
    float4*       s4 = reinterpret_cast<float4*>(s_x);
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
        s4[i] = x4[i];
    }
    __syncthreads();

    if (e >= num_experts) return;

    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(
        router_proj + static_cast<int64_t>(e) * D);
    const float4* sx4 = reinterpret_cast<const float4*>(s_x);
    float acc = 0.0f;
    for (int i = lane; i < d4; i += 32) {
        float4 xv = sx4[i];
        float2 w0 = __bfloat1622float2(w2[i * 2 + 0]);
        float2 w1 = __bfloat1622float2(w2[i * 2 + 1]);
        acc += xv.x * w0.x + xv.y * w0.y + xv.z * w1.x + xv.w * w1.y;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        logits_out[static_cast<int64_t>(b) * num_experts + e] = acc;
    }
}

__global__ void moe_router_select_top8_kernel(
    const float*         __restrict__ logits_in,        // [B, num_experts]
    const __nv_bfloat16* __restrict__ per_expert_scale, // [num_experts]
    int32_t*             __restrict__ topk_ids,         // [B, top_k]
    float*               __restrict__ topk_weights,     // [B, top_k]
    int B, int num_experts, int top_k)
{
    int b = blockIdx.x;
    if (b >= B) return;

    __shared__ float logits[128];
    int e = threadIdx.x;
    logits[e] = (e < num_experts) ? logits_in[static_cast<int64_t>(b) * num_experts + e] : -1e30f;
    __syncthreads();

    if (threadIdx.x == 0) {
        float max_l = -1e30f;
        for (int i = 0; i < num_experts; ++i) max_l = fmaxf(max_l, logits[i]);

        float sum_exp = 0.0f;
        for (int i = 0; i < num_experts; ++i) {
            logits[i] = expf(logits[i] - max_l);
            sum_exp += logits[i];
        }
        float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        for (int i = 0; i < num_experts; ++i) logits[i] *= inv_sum;

        int   best_id[8];
        float best_w[8];
        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int   bi = 0;
            float bw = -1.0f;
            for (int i = 0; i < num_experts; ++i) {
                if (logits[i] > bw) {
                    bw = logits[i];
                    bi = i;
                }
            }
            best_id[k] = bi;
            best_w[k]  = bw;
            top_sum   += bw;
            logits[bi] = -2.0f;
        }

        float inv_top = (top_sum > 0.0f) ? (1.0f / top_sum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            int eid = best_id[k];
            float pes = (per_expert_scale != nullptr) ? __bfloat162float(per_expert_scale[eid]) : 1.0f;
            topk_ids[b * top_k + k]     = eid;
            topk_weights[b * top_k + k] = (best_w[k] * inv_top) * pes;
        }
    }
}

// ============================================================================
// 10. Tied BF16 LM Head GEMV + Final Logit Softcap: 30.0 * tanh(x / 30.0)
// ============================================================================

__global__ void lm_head_bf16_softcap_kernel(
    const float*         __restrict__ h,           // [hidden]
    const __nv_bfloat16* __restrict__ embed_table, // [vocab_size, hidden]
    float*               __restrict__ logits,      // [vocab_size]
    int vocab_size, int hidden, float softcap)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v    = blockIdx.x * warps_per_block + wid;
    if (v >= vocab_size) return;

    const __nv_bfloat16* wrow = embed_table + static_cast<int64_t>(v) * hidden;
    float acc = 0.0f;
    int n_vec = hidden >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wrow);
    const float4* hv = reinterpret_cast<const float4*>(h);
    for (int j = lane; j < n_vec; j += 32) {
        uint4 w8 = wv[j];
        float4 h0 = hv[j * 2 + 0];
        float4 h1 = hv[j * 2 + 1];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]);
        float2 f3 = __bfloat1622float2(b2[3]);
        acc += h0.x * f0.x + h0.y * f0.y + h0.z * f1.x + h0.w * f1.y
             + h1.x * f2.x + h1.y * f2.y + h1.z * f3.x + h1.w * f3.y;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (softcap > 0.0f) {
            acc = softcap * tanhf(acc / softcap);
        }
        logits[v] = acc;
    }
}

template <int B_MAX>
__global__ void lm_head_bf16_softcap_batch_kernel(
    const float*         __restrict__ h,           // [B, hidden]
    const __nv_bfloat16* __restrict__ embed_table, // [vocab_size, hidden]
    float*               __restrict__ logits,      // [B, vocab_size]
    int B, int vocab_size, int hidden, float softcap)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v    = blockIdx.x * warps_per_block + wid;
    if (v >= vocab_size) return;

    const __nv_bfloat16* wrow = embed_table + static_cast<int64_t>(v) * hidden;
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    int n_vec = hidden >> 3;
    const uint4* wv = reinterpret_cast<const uint4*>(wrow);
    for (int j = lane; j < n_vec; j += 32) {
        uint4 w8 = wv[j];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&w8);
        float2 f0 = __bfloat1622float2(b2[0]);
        float2 f1 = __bfloat1622float2(b2[1]);
        float2 f2 = __bfloat1622float2(b2[2]);
        float2 f3 = __bfloat1622float2(b2[3]);
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const float4* hv = reinterpret_cast<const float4*>(h + static_cast<int64_t>(b) * hidden);
                float4 h0 = hv[j * 2 + 0];
                float4 h1 = hv[j * 2 + 1];
                acc[b] += h0.x * f0.x + h0.y * f0.y + h0.z * f1.x + h0.w * f1.y
                        + h1.x * f2.x + h1.y * f2.y + h1.z * f3.x + h1.w * f3.y;
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float s = warp_reduce_sum(acc[b]);
            if (lane == 0) {
                if (softcap > 0.0f) s = softcap * tanhf(s / softcap);
                logits[static_cast<int64_t>(b) * vocab_size + v] = s;
            }
        }
    }
}

// Fast 2-stage GPU argmax over vocab_size logits
__global__ void argmax_block_kernel(
    const float* __restrict__ logits,
    float*       __restrict__ block_vals,
    int32_t*     __restrict__ block_idxs,
    int N)
{
    float   best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_val[threadIdx.x + stride] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + stride];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        block_vals[blockIdx.x] = s_val[0];
        block_idxs[blockIdx.x] = s_idx[0];
    }
}

__global__ void argmax_final_kernel(
    const float*   __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t*       __restrict__ out_id,
    int n_blocks)
{
    float   best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        if (block_vals[i] > best_v) {
            best_v = block_vals[i];
            best_i = block_idxs[i];
        }
    }
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_val[threadIdx.x + stride] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + stride];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_id[0] = s_idx[0];
}

// Batched 2-stage GPU argmax across B rows [B, N] in 2 kernel launches
__global__ void argmax_block_batch_kernel(
    const float* __restrict__ logits,     // [B, N]
    float*       __restrict__ block_vals, // [B, gridDim.x]
    int32_t*     __restrict__ block_idxs, // [B, gridDim.x]
    int B, int N)
{
    int b = blockIdx.y;
    if (b >= B) return;
    const float* row = logits + static_cast<int64_t>(b) * N;
    float   best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += gridDim.x * blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_val[threadIdx.x + stride] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + stride];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int64_t off = static_cast<int64_t>(b) * gridDim.x + blockIdx.x;
        block_vals[off] = s_val[0];
        block_idxs[off] = s_idx[0];
    }
}

__global__ void argmax_final_batch_kernel(
    const float*   __restrict__ block_vals, // [B, n_blocks]
    const int32_t* __restrict__ block_idxs, // [B, n_blocks]
    int32_t*       __restrict__ out_ids,    // [B]
    int B, int n_blocks)
{
    int b = blockIdx.x;
    if (b >= B) return;
    const float*   bv = block_vals + static_cast<int64_t>(b) * n_blocks;
    const int32_t* bi = block_idxs + static_cast<int64_t>(b) * n_blocks;
    float   best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        if (bv[i] > best_v) {
            best_v = bv[i];
            best_i = bi[i];
        }
    }
    __shared__ float   s_val[256];
    __shared__ int32_t s_idx[256];
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (s_val[threadIdx.x + stride] > s_val[threadIdx.x]) {
                s_val[threadIdx.x] = s_val[threadIdx.x + stride];
                s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_ids[b] = s_idx[0];
}

// ============================================================================
// Launch wrappers
// ============================================================================

inline void launch_rmsnorm(
    const float* x, const __nv_bfloat16* w, float* y,
    int B, int D, float eps, float extra_scale, cudaStream_t stream)
{
    rmsnorm_f32_kernel<<<B, 256, 0, stream>>>(x, w, y, D, eps, extra_scale);
}

inline void launch_rmsnorm_residual_add_scale(
    float* dst, const float* x, const __nv_bfloat16* w,
    int B, int D, float eps, float scalar, cudaStream_t stream)
{
    rmsnorm_residual_add_scale_kernel<<<B, 256, 0, stream>>>(dst, x, w, D, eps, scalar);
}

inline void launch_gemm_f8(
    const float* X, const uint8_t* W, const __nv_bfloat16* W_scale, float* Y,
    int M, int N, int K, cudaStream_t stream)
{
    constexpr int kWarpsPerBlock = 8; // 256 threads, 1 row/warp
    dim3 block(kWarpsPerBlock * 32);
    if (M >= 2 && M <= 15) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mb = (M - m0 > 8) ? 8 : (M - m0);
            const float* Xm = X + static_cast<int64_t>(m0) * K;
            float*       Ym = Y + static_cast<int64_t>(m0) * N;
            dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, 1);
            if (mb >= 2) {
                gemm_f8_e4m3_batch_kernel<8><<<grid, block, 0, stream>>>(Xm, W, W_scale, Ym, mb, N, K);
            } else {
                gemm_f8_e4m3_kernel<<<grid, block, 0, stream>>>(Xm, W, W_scale, Ym, 1, N, K);
            }
        }
    } else {
        dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, M);
        gemm_f8_e4m3_kernel<<<grid, block, 0, stream>>>(X, W, W_scale, Y, M, N, K);
    }
}

inline void launch_gemm_nvfp4(
    const float* X, const uint8_t* W_packed, const uint8_t* W_scale, float* Y,
    int M, int N, int K, float inv_global_scale,
    float out_scale, bool accumulate, cudaStream_t stream,
    bool swizzled_scale = false)
{
    constexpr int kWarpsPerBlock = 8; // 256 threads
    constexpr int kRowsPerBlock  = kWarpsPerBlock * 2; // 16 rows/block (2 rows/warp)
    dim3 block(kWarpsPerBlock * 32);
    if (M >= 2 && M <= 15) {
        for (int m0 = 0; m0 < M; m0 += 8) {
            int mb = (M - m0 > 8) ? 8 : (M - m0);
            const float* Xm = X + static_cast<int64_t>(m0) * K;
            float*       Ym = Y + static_cast<int64_t>(m0) * N;
            if (mb >= 2) {
                dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, 1);
                if (swizzled_scale) {
                    gemm_nvfp4_batch_kernel<8, true><<<grid, block, 0, stream>>>(
                        Xm, W_packed, W_scale, Ym, mb, N, K, inv_global_scale, out_scale, accumulate);
                } else {
                    gemm_nvfp4_batch_kernel<8, false><<<grid, block, 0, stream>>>(
                        Xm, W_packed, W_scale, Ym, mb, N, K, inv_global_scale, out_scale, accumulate);
                }
            } else {
                dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, 1);
                if (swizzled_scale) {
                    gemm_nvfp4_kernel<true><<<grid, block, 0, stream>>>(
                        Xm, W_packed, W_scale, Ym, 1, N, K, inv_global_scale, out_scale, accumulate);
                } else {
                    gemm_nvfp4_kernel<false><<<grid, block, 0, stream>>>(
                        Xm, W_packed, W_scale, Ym, 1, N, K, inv_global_scale, out_scale, accumulate);
                }
            }
        }
    } else {
        dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, M);
        if (swizzled_scale) {
            gemm_nvfp4_kernel<true><<<grid, block, 0, stream>>>(
                X, W_packed, W_scale, Y, M, N, K, inv_global_scale, out_scale, accumulate);
        } else {
            gemm_nvfp4_kernel<false><<<grid, block, 0, stream>>>(
                X, W_packed, W_scale, Y, M, N, K, inv_global_scale, out_scale, accumulate);
        }
    }
}

// ============================================================================
// 11. Phase 2: Fast GPU Dequant-to-BF16 + F32->BF16 for Tensor Core Prefill
// ============================================================================

__global__ void f32_to_bf16_kernel(
    const float*   __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t N)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t idx4 = i * 4;
    if (idx4 + 3 < N) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(dst);
        dst2[i * 2 + 0] = b0;
        dst2[i * 2 + 1] = b1;
    } else if (idx4 < N) {
        for (int64_t j = idx4; j < N; ++j) {
            dst[j] = __float2bfloat16(src[j]);
        }
    }
}

__global__ void dequant_f8_e4m3_to_bf16_kernel(
    const uint8_t*       __restrict__ W,       // [N, K]
    const __nv_bfloat16* __restrict__ W_scale, // [N] or nullptr
    __nv_bfloat16*       __restrict__ W_bf16,  // [N, K]
    int N, int K)
{
    int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int k4 = K >> 2;
    int64_t total4 = static_cast<int64_t>(N) * k4;
    if (idx4 >= total4) return;

    int n = static_cast<int>(idx4 / k4);
    float sc = (W_scale != nullptr) ? __bfloat162float(W_scale[n]) : 1.0f;

    uint32_t wpack = reinterpret_cast<const uint32_t*>(W)[idx4];
    float f0 = fp8_e4m3_to_f32(static_cast<uint8_t>(wpack & 0xffu)) * sc;
    float f1 = fp8_e4m3_to_f32(static_cast<uint8_t>((wpack >> 8) & 0xffu)) * sc;
    float f2 = fp8_e4m3_to_f32(static_cast<uint8_t>((wpack >> 16) & 0xffu)) * sc;
    float f3 = fp8_e4m3_to_f32(static_cast<uint8_t>((wpack >> 24) & 0xffu)) * sc;

    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(W_bf16);
    dst2[idx4 * 2 + 0] = __floats2bfloat162_rn(f0, f1);
    dst2[idx4 * 2 + 1] = __floats2bfloat162_rn(f2, f3);
}

template <bool SwizzledScale = false>
__global__ void dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ W_packed, // [N, K/2]
    const uint8_t* __restrict__ W_scale,  // [N, K/16] linear or Blackwell-swizzled
    __nv_bfloat16* __restrict__ W_bf16,   // [N, K]
    int N, int K, float inv_global_scale)
{
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int n_blocks16 = K >> 4;
    int64_t total_blk = static_cast<int64_t>(N) * n_blocks16;
    if (blk >= total_blk) return;

    uint2 wp = reinterpret_cast<const uint2*>(W_packed)[blk];
    uint8_t s_byte;
    if (SwizzledScale) {
        int n  = static_cast<int>(blk / n_blocks16);
        int kb = static_cast<int>(blk % n_blocks16);
        s_byte = W_scale[nvfp4_sf_swizzle_idx(n, kb, (n_blocks16 + 3) >> 2)];
    } else {
        s_byte = W_scale[blk];
    }
    float sc = fp8_e4m3_to_f32(s_byte) * inv_global_scale;

    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(W_bf16) + blk * 8;
    uint32_t lo = wp.x;
    uint32_t hi = wp.y;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = e2m1x2_to_f32x2(static_cast<uint8_t>(lo >> (i * 8)));
        dst2[i] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = e2m1x2_to_f32x2(static_cast<uint8_t>(hi >> (i * 8)));
        dst2[4 + i] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
    }
}

inline void launch_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t N, cudaStream_t stream) {
    int64_t n4 = (N + 3) / 4;
    int blocks = static_cast<int>((n4 + 255) / 256);
    f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(src, dst, N);
}

inline void launch_dequant_f8_to_bf16(
    const uint8_t* W, const __nv_bfloat16* W_scale, __nv_bfloat16* W_bf16,
    int N, int K, cudaStream_t stream)
{
    int64_t total4 = static_cast<int64_t>(N) * (K >> 2);
    int blocks = static_cast<int>((total4 + 255) / 256);
    dequant_f8_e4m3_to_bf16_kernel<<<blocks, 256, 0, stream>>>(W, W_scale, W_bf16, N, K);
}

inline void launch_dequant_nvfp4_to_bf16(
    const uint8_t* W_packed, const uint8_t* W_scale, __nv_bfloat16* W_bf16,
    int N, int K, float inv_global_scale, cudaStream_t stream,
    bool swizzled_scale = false)
{
    int64_t total_blk = static_cast<int64_t>(N) * (K >> 4);
    int blocks = static_cast<int>((total_blk + 255) / 256);
    if (swizzled_scale) {
        dequant_nvfp4_to_bf16_kernel<true><<<blocks, 256, 0, stream>>>(W_packed, W_scale, W_bf16, N, K, inv_global_scale);
    } else {
        dequant_nvfp4_to_bf16_kernel<false><<<blocks, 256, 0, stream>>>(W_packed, W_scale, W_bf16, N, K, inv_global_scale);
    }
}

// ============================================================================
// 12. Phase 2: Zero-CPU-Sync GPU-Native Top-8 MoE Kernels
// ============================================================================

__global__ void __launch_bounds__(256) moe_nvfp4_gate_up_geglu_kernel(
    const float*         __restrict__ X,              // [B, D]
    const int32_t*       __restrict__ topk_ids,       // [B, top_k]
    const uint8_t* const* __restrict__ exp_gate_p,    // [num_experts]
    const uint8_t* const* __restrict__ exp_gate_s,    // [num_experts]
    const float*         __restrict__ exp_gate_igs,   // [num_experts]
    const uint8_t* const* __restrict__ exp_up_p,      // [num_experts]
    const uint8_t* const* __restrict__ exp_up_s,      // [num_experts]
    const float*         __restrict__ exp_up_igs,     // [num_experts]
    float*               __restrict__ act_out,        // [B * top_k, exp_inter]
    int B, int top_k, int num_experts, int exp_inter, int K)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int n0 = blockIdx.x * (warps_per_block * 2) + wid * 2;
    int n1 = n0 + 1;
    int bk = blockIdx.y;
    if (bk >= B * top_k || n0 >= exp_inter) return;

    int b = bk / top_k;
    const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<int64_t>(b) * K);

    int eid = topk_ids[bk];
    if (eid < 0 || eid >= num_experts) {
        if (lane == 0) {
            act_out[static_cast<int64_t>(bk) * exp_inter + n0] = 0.0f;
            if (n1 < exp_inter) act_out[static_cast<int64_t>(bk) * exp_inter + n1] = 0.0f;
        }
        return;
    }

    int n_blocks16 = K >> 4;
    int half_k = K >> 1;
    const uint8_t* gbase = exp_gate_p[eid];
    const uint8_t* gsbase = exp_gate_s[eid];
    const uint8_t* ubase = exp_up_p[eid];
    const uint8_t* usbase = exp_up_s[eid];

    const uint8_t* grow0  = gbase + static_cast<int64_t>(n0) * half_k;
    const uint8_t* gsrow0 = gsbase + static_cast<int64_t>(n0) * n_blocks16;
    const uint8_t* urow0  = ubase + static_cast<int64_t>(n0) * half_k;
    const uint8_t* usrow0 = usbase + static_cast<int64_t>(n0) * n_blocks16;

    bool has_n1 = (n1 < exp_inter);
    const uint8_t* grow1  = has_n1 ? (gbase + static_cast<int64_t>(n1) * half_k) : nullptr;
    const uint8_t* gsrow1 = has_n1 ? (gsbase + static_cast<int64_t>(n1) * n_blocks16) : nullptr;
    const uint8_t* urow1  = has_n1 ? (ubase + static_cast<int64_t>(n1) * half_k) : nullptr;
    const uint8_t* usrow1 = has_n1 ? (usbase + static_cast<int64_t>(n1) * n_blocks16) : nullptr;

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;

    bool aligned16 = ((n_blocks16 & 1) == 0) &&
                     ((reinterpret_cast<uintptr_t>(grow0) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(urow0) & 15u) == 0u) &&
                     (!has_n1 || (((reinterpret_cast<uintptr_t>(grow1) & 15u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(urow1) & 15u) == 0u)));

    if (aligned16) {
        int n_blocks32 = n_blocks16 >> 1;
        const uint4* gr0 = reinterpret_cast<const uint4*>(grow0);
        const uint4* ur0 = reinterpret_cast<const uint4*>(urow0);
        const uint4* gr1 = has_n1 ? reinterpret_cast<const uint4*>(grow1) : nullptr;
        const uint4* ur1 = has_n1 ? reinterpret_cast<const uint4*>(urow1) : nullptr;
        for (int b32 = lane; b32 < n_blocks32; b32 += 32) {
            int b0 = b32 << 1;
            int b1 = b0 + 1;
            uint4 g0 = ld_global_u4_ef(&gr0[b32]);
            uint4 u0 = ld_global_u4_ef(&ur0[b32]);
            float gbs0a = fp8_e4m3_to_f32(__ldg(&gsrow0[b0]));
            float gbs0b = fp8_e4m3_to_f32(__ldg(&gsrow0[b1]));
            float ubs0a = fp8_e4m3_to_f32(__ldg(&usrow0[b0]));
            float ubs0b = fp8_e4m3_to_f32(__ldg(&usrow0[b1]));

            float4 x0 = __ldg(&x4[b0 * 4 + 0]);
            float4 x1 = __ldg(&x4[b0 * 4 + 1]);
            float4 x2 = __ldg(&x4[b0 * 4 + 2]);
            float4 x3 = __ldg(&x4[b0 * 4 + 3]);
            acc_g0 = fmaf(dot16_nvfp4_f32(make_uint2(g0.x, g0.y), x0, x1, x2, x3), gbs0a, acc_g0);
            acc_u0 = fmaf(dot16_nvfp4_f32(make_uint2(u0.x, u0.y), x0, x1, x2, x3), ubs0a, acc_u0);

            float4 y0 = __ldg(&x4[b1 * 4 + 0]);
            float4 y1 = __ldg(&x4[b1 * 4 + 1]);
            float4 y2 = __ldg(&x4[b1 * 4 + 2]);
            float4 y3 = __ldg(&x4[b1 * 4 + 3]);
            acc_g0 = fmaf(dot16_nvfp4_f32(make_uint2(g0.z, g0.w), y0, y1, y2, y3), gbs0b, acc_g0);
            acc_u0 = fmaf(dot16_nvfp4_f32(make_uint2(u0.z, u0.w), y0, y1, y2, y3), ubs0b, acc_u0);

            if (has_n1) {
                uint4 g1 = ld_global_u4_ef(&gr1[b32]);
                uint4 u1 = ld_global_u4_ef(&ur1[b32]);
                float gbs1a = fp8_e4m3_to_f32(__ldg(&gsrow1[b0]));
                float gbs1b = fp8_e4m3_to_f32(__ldg(&gsrow1[b1]));
                float ubs1a = fp8_e4m3_to_f32(__ldg(&usrow1[b0]));
                float ubs1b = fp8_e4m3_to_f32(__ldg(&usrow1[b1]));
                acc_g1 = fmaf(dot16_nvfp4_f32(make_uint2(g1.x, g1.y), x0, x1, x2, x3), gbs1a, acc_g1);
                acc_u1 = fmaf(dot16_nvfp4_f32(make_uint2(u1.x, u1.y), x0, x1, x2, x3), ubs1a, acc_u1);
                acc_g1 = fmaf(dot16_nvfp4_f32(make_uint2(g1.z, g1.w), y0, y1, y2, y3), gbs1b, acc_g1);
                acc_u1 = fmaf(dot16_nvfp4_f32(make_uint2(u1.z, u1.w), y0, y1, y2, y3), ubs1b, acc_u1);
            }
        }
    } else {
        const uint2* gr0 = reinterpret_cast<const uint2*>(grow0);
        const uint2* ur0 = reinterpret_cast<const uint2*>(urow0);
        const uint2* gr1 = has_n1 ? reinterpret_cast<const uint2*>(grow1) : nullptr;
        const uint2* ur1 = has_n1 ? reinterpret_cast<const uint2*>(urow1) : nullptr;
        for (int blk = lane; blk < n_blocks16; blk += 32) {
            uint2 gp0 = ld_global_u2_ef(&gr0[blk]);
            uint2 up0 = ld_global_u2_ef(&ur0[blk]);
            float gbs0 = fp8_e4m3_to_f32(__ldg(&gsrow0[blk]));
            float ubs0 = fp8_e4m3_to_f32(__ldg(&usrow0[blk]));
            float4 x0 = __ldg(&x4[blk * 4 + 0]);
            float4 x1 = __ldg(&x4[blk * 4 + 1]);
            float4 x2 = __ldg(&x4[blk * 4 + 2]);
            float4 x3 = __ldg(&x4[blk * 4 + 3]);
            acc_g0 = fmaf(dot16_nvfp4_f32(gp0, x0, x1, x2, x3), gbs0, acc_g0);
            acc_u0 = fmaf(dot16_nvfp4_f32(up0, x0, x1, x2, x3), ubs0, acc_u0);
            if (has_n1) {
                uint2 gp1 = ld_global_u2_ef(&gr1[blk]);
                uint2 up1 = ld_global_u2_ef(&ur1[blk]);
                float gbs1 = fp8_e4m3_to_f32(__ldg(&gsrow1[blk]));
                float ubs1 = fp8_e4m3_to_f32(__ldg(&usrow1[blk]));
                acc_g1 = fmaf(dot16_nvfp4_f32(gp1, x0, x1, x2, x3), gbs1, acc_g1);
                acc_u1 = fmaf(dot16_nvfp4_f32(up1, x0, x1, x2, x3), ubs1, acc_u1);
            }
        }
    }

    acc_g0 = warp_reduce_sum(acc_g0);
    acc_u0 = warp_reduce_sum(acc_u0);
    float g_igs = exp_gate_igs[eid];
    float u_igs = exp_up_igs[eid];
    if (lane == 0) {
        act_out[static_cast<int64_t>(bk) * exp_inter + n0] = gelu_pytorch_tanh(acc_g0 * g_igs) * (acc_u0 * u_igs);
    }
    if (has_n1) {
        acc_g1 = warp_reduce_sum(acc_g1);
        acc_u1 = warp_reduce_sum(acc_u1);
        if (lane == 0) {
            act_out[static_cast<int64_t>(bk) * exp_inter + n1] = gelu_pytorch_tanh(acc_g1 * g_igs) * (acc_u1 * u_igs);
        }
    }
}

__global__ void __launch_bounds__(256) moe_nvfp4_down_accum_kernel(
    const float*          __restrict__ act_in,       // [B * top_k, exp_inter]
    const int32_t*        __restrict__ topk_ids,     // [B, top_k]
    const float*          __restrict__ topk_weights, // [B, top_k]
    const uint8_t* const* __restrict__ exp_down_p,   // [num_experts]
    const uint8_t* const* __restrict__ exp_down_s,   // [num_experts]
    const float*          __restrict__ exp_down_igs, // [num_experts]
    float*                __restrict__ moe_out,      // [B, D]
    int B, int top_k, int num_experts, int D, int exp_inter)
{
    __shared__ int32_t s_eid[8];
    __shared__ float   s_scale[8];
    __shared__ float   s_act[8 * 704];

    // 16 lanes (half-warp) per output row -> 16 rows per 256-thread block!
    // Matches exp_inter=704 (22 uint4 blocks of 32 weights) with minimal tail waste.
    int hw_per_block = blockDim.x >> 4;
    int hw     = threadIdx.x >> 4;
    int lane16 = threadIdx.x & 15;

    int d = blockIdx.x * hw_per_block + hw;
    int b = blockIdx.y;
    if (b >= B) return;

    if (threadIdx.x < top_k) {
        int bk = b * top_k + threadIdx.x;
        int eid = topk_ids[bk];
        s_eid[threadIdx.x] = eid;
        s_scale[threadIdx.x] = (eid >= 0 && eid < num_experts)
            ? (exp_down_igs[eid] * topk_weights[bk])
            : 0.0f;
    }

    int total_act4 = (top_k * exp_inter) >> 2;
    const float4* a_src4 = reinterpret_cast<const float4*>(
        act_in + static_cast<int64_t>(b) * top_k * exp_inter);
    float4* s_dst4 = reinterpret_cast<float4*>(s_act);
    for (int i = threadIdx.x; i < total_act4; i += blockDim.x) {
        s_dst4[i] = __ldg(&a_src4[i]);
    }
    __syncthreads();

    if (d >= D) return;

    int n_blocks16 = exp_inter >> 4;
    bool use_u4 = ((n_blocks16 & 1) == 0);
    int n_blocks32 = n_blocks16 >> 1;
    float total = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        int eid = s_eid[k];
        if (eid < 0 || eid >= num_experts) continue;

        const uint8_t* drow  = exp_down_p[eid] + static_cast<int64_t>(d) * (exp_inter >> 1);
        const uint8_t* dsrow = exp_down_s[eid] + static_cast<int64_t>(d) * n_blocks16;
        const float4*  sa4   = reinterpret_cast<const float4*>(s_act + k * exp_inter);

        float acc = 0.0f;
        if (use_u4 && ((reinterpret_cast<uintptr_t>(drow) & 15u) == 0u)) {
            const uint4* drow16 = reinterpret_cast<const uint4*>(drow);
            for (int b32 = lane16; b32 < n_blocks32; b32 += 16) {
                int b0 = b32 << 1;
                int b1 = b0 + 1;
                uint4 q = ld_global_u4_ef(&drow16[b32]);
                float bs0 = fp8_e4m3_to_f32(__ldg(&dsrow[b0]));
                float bs1 = fp8_e4m3_to_f32(__ldg(&dsrow[b1]));
                float4 a0 = sa4[b0 * 4 + 0];
                float4 a1 = sa4[b0 * 4 + 1];
                float4 a2 = sa4[b0 * 4 + 2];
                float4 a3 = sa4[b0 * 4 + 3];
                acc = fmaf(dot16_nvfp4_f32(make_uint2(q.x, q.y), a0, a1, a2, a3), bs0, acc);
                float4 c0 = sa4[b1 * 4 + 0];
                float4 c1 = sa4[b1 * 4 + 1];
                float4 c2 = sa4[b1 * 4 + 2];
                float4 c3 = sa4[b1 * 4 + 3];
                acc = fmaf(dot16_nvfp4_f32(make_uint2(q.z, q.w), c0, c1, c2, c3), bs1, acc);
            }
        } else {
            const uint2* drow8 = reinterpret_cast<const uint2*>(drow);
            for (int blk = lane16; blk < n_blocks16; blk += 16) {
                uint2 wp = ld_global_u2_ef(&drow8[blk]);
                float bs = fp8_e4m3_to_f32(__ldg(&dsrow[blk]));
                float4 a0 = sa4[blk * 4 + 0];
                float4 a1 = sa4[blk * 4 + 1];
                float4 a2 = sa4[blk * 4 + 2];
                float4 a3 = sa4[blk * 4 + 3];
                acc = fmaf(dot16_nvfp4_f32(wp, a0, a1, a2, a3), bs, acc);
            }
        }
        #pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, offset, 16);
        }
        if (lane16 == 0) {
            total = fmaf(acc, s_scale[k], total);
        }
    }

    if (lane16 == 0) {
        moe_out[static_cast<int64_t>(b) * D + d] = total;
    }
}
__global__ void moe_bucket_tokens_kernel(
    const int32_t* __restrict__ topk_ids, // [B * top_k]
    int32_t*       __restrict__ exp_counts,
    int32_t*       __restrict__ exp_offsets,
    int32_t*       __restrict__ exp_slots,
    int32_t*       __restrict__ exp_inv_slots,
    int total_pairs, int num_experts)
{
    __shared__ int32_t s_counts[128];
    __shared__ int32_t s_offsets[128];

    if (threadIdx.x < num_experts) {
        s_counts[threadIdx.x] = 0;
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < num_experts) {
            uint32_t peers = __match_any_sync(__activemask(), eid);
            if (lane == (__ffs(peers) - 1)) {
                atomicAdd(&s_counts[eid], __popc(peers));
            }
        }
    }
    __syncthreads();

    __shared__ int32_t s_warp_sums[4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    int c_own = 0;
    int exc_own = 0;
    if (tid < 128) {
        c_own = (tid < num_experts) ? s_counts[tid] : 0;
        int val = c_own;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xffffffffu, val, off);
            if (lane >= off) val += n;
        }
        exc_own = val - c_own;
        if (lane == 31) s_warp_sums[warp_id] = val;
    }
    __syncthreads();
    if (tid < num_experts) {
        int warp_base = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp_id) warp_base += s_warp_sums[w];
        }
        const int off = warp_base + exc_own;
        s_offsets[tid]   = off;
        exp_offsets[tid] = off;
        exp_counts[tid]  = c_own;
        s_counts[tid]    = 0;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
        int eid = topk_ids[i];
        if (eid >= 0 && eid < num_experts) {
            uint32_t peers = __match_any_sync(__activemask(), eid);
            int leader = __ffs(peers) - 1;
            int base = 0;
            if (lane == leader) {
                base = atomicAdd(&s_counts[eid], __popc(peers));
            }
            base = __shfl_sync(peers, base, leader);
            int pos = base + __popc(peers & ((1u << lane) - 1u));
            int dst = s_offsets[eid] + pos;
            exp_slots[dst]   = i;
            exp_inv_slots[i] = dst;
        }
    }
}

__global__ void moe_gather_bf16_kernel(
    const float*   __restrict__ X,         // [B, D]
    const int32_t* __restrict__ exp_slots, // [total_pairs]
    __nv_bfloat16* __restrict__ out_bf16,  // [total_pairs, D]
    int total_pairs, int top_k, int D)
{
    int p = blockIdx.y;
    if (p >= total_pairs) return;
    int sl = exp_slots[p];
    int b  = sl / top_k;
    int d4 = D >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(X + static_cast<int64_t>(b) * D);
    __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(out_bf16 + static_cast<int64_t>(p) * D);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < d4; i += gridDim.x * blockDim.x) {
        float4 v = src4[i];
        dst2[i * 2 + 0] = __floats2bfloat162_rn(v.x, v.y);
        dst2[i * 2 + 1] = __floats2bfloat162_rn(v.z, v.w);
    }
}

__global__ void geglu_tanh_to_bf16_kernel(
    const float*   __restrict__ gate,
    const float*   __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t N)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2bfloat16(gelu_pytorch_tanh(gate[i]) * up[i]);
    }
}

__global__ void moe_scatter_reduce_topk_kernel(
    const float*   __restrict__ down_bucketed, // [B * top_k, D]
    const int32_t* __restrict__ exp_inv_slots, // [B * top_k]
    const float*   __restrict__ topk_weights,  // [B * top_k]
    float*         __restrict__ moe_out,       // [B, D]
    int B, int top_k, int D)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * D;
    if (idx >= total) return;

    int b = static_cast<int>(idx / D);
    int d = static_cast<int>(idx % D);
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int sl = b * top_k + k;
        int bucket_idx = exp_inv_slots[sl];
        sum += down_bucketed[static_cast<int64_t>(bucket_idx) * D + d] * topk_weights[sl];
    }
    moe_out[idx] = sum;
}

__global__ void moe_nvfp4_grouped_gate_up_geglu_kernel(
    const float*          __restrict__ X,           // [B, K]
    const int32_t*        __restrict__ exp_counts,  // [num_experts]
    const int32_t*        __restrict__ exp_offsets, // [num_experts]
    const int32_t*        __restrict__ exp_slots,   // [B * top_k]
    const uint8_t* const* __restrict__ exp_gate_p,
    const uint8_t* const* __restrict__ exp_gate_s,
    const float*          __restrict__ exp_gate_igs,
    const uint8_t* const* __restrict__ exp_up_p,
    const uint8_t* const* __restrict__ exp_up_s,
    const float*          __restrict__ exp_up_igs,
    float*                __restrict__ act_out,     // [B * top_k, exp_inter]
    int top_k, int exp_inter, int K)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int n   = blockIdx.x * warps_per_block + wid;
    int eid = blockIdx.y;

    // Uniform CTA-wide early exit for empty experts
    int cnt = exp_counts[eid];
    if (cnt <= 0) return;
    int start = exp_offsets[eid];

    const bool valid_n = (n < exp_inter);
    int n_blocks16 = K >> 4;
    const uint2* grow8 = valid_n ? reinterpret_cast<const uint2*>(exp_gate_p[eid] + static_cast<int64_t>(n) * (K >> 1)) : nullptr;
    const uint8_t* gsrow = valid_n ? (exp_gate_s[eid] + static_cast<int64_t>(n) * n_blocks16) : nullptr;
    const uint2* urow8 = valid_n ? reinterpret_cast<const uint2*>(exp_up_p[eid] + static_cast<int64_t>(n) * (K >> 1)) : nullptr;
    const uint8_t* usrow = valid_n ? (exp_up_s[eid] + static_cast<int64_t>(n) * n_blocks16) : nullptr;
    float g_igs = exp_gate_igs[eid];
    float u_igs = exp_up_igs[eid];

    // Wave 2B: CTA-shared SMEM staging of X tiles (8x less global X bandwidth, cp.async on SM80+, TILE_T=8 zero-spill)
    constexpr int TILE_T = 8;
    __shared__ __align__(16) float s_x[TILE_T][512];

    for (int t0 = 0; t0 < cnt; t0 += TILE_T) {
        int t_len = min(TILE_T, cnt - t0);
        int b_rows[TILE_T];
        for (int t = 0; t < t_len; ++t) {
            b_rows[t] = exp_slots[start + t0 + t] / top_k;
        }

        float acc_g[TILE_T];
        float acc_u[TILE_T];
        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) {
            acc_g[t] = 0.0f;
            acc_u[t] = 0.0f;
        }

        for (int blk_base = 0; blk_base < n_blocks16; blk_base += 32) {
            int valid_blks = min(32, n_blocks16 - blk_base);
            int valid_f4 = valid_blks * 4;
            int total_f4 = t_len * valid_f4;
            for (int idx = threadIdx.x; idx < total_f4; idx += blockDim.x) {
                int t = idx / valid_f4;
                int f4 = idx - t * valid_f4;
                const void* src = X + static_cast<int64_t>(b_rows[t]) * K + (blk_base * 16 + f4 * 4);
                void* dst = &s_x[t][f4 * 4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src) : "memory");
#else
                *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
#endif
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
            __syncthreads();

            int blk = blk_base + lane;
            if (valid_n && blk < n_blocks16) {
                uint2 gp = grow8[blk];
                uint2 up = urow8[blk];
                float gbs = fp8_e4m3_to_f32(gsrow[blk]);
                float ubs = fp8_e4m3_to_f32(usrow[blk]);

                float gw0[8], uw0[8];
                uint32_t glo = gp.x, ulo = up.x;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fg = e2m1x2_to_f32x2(static_cast<uint8_t>(glo >> (i * 8)));
                    float2 fu = e2m1x2_to_f32x2(static_cast<uint8_t>(ulo >> (i * 8)));
                    gw0[2 * i + 0] = fg.x * gbs; gw0[2 * i + 1] = fg.y * gbs;
                    uw0[2 * i + 0] = fu.x * ubs; uw0[2 * i + 1] = fu.y * ubs;
                }
                for (int t = 0; t < t_len; ++t) {
                    const float4* xp = reinterpret_cast<const float4*>(&s_x[t][lane * 16]);
                    float4 x0 = xp[0], x1 = xp[1];
                    acc_g[t] += x0.x*gw0[0] + x0.y*gw0[1] + x0.z*gw0[2] + x0.w*gw0[3]
                              + x1.x*gw0[4] + x1.y*gw0[5] + x1.z*gw0[6] + x1.w*gw0[7];
                    acc_u[t] += x0.x*uw0[0] + x0.y*uw0[1] + x0.z*uw0[2] + x0.w*uw0[3]
                              + x1.x*uw0[4] + x1.y*uw0[5] + x1.z*uw0[6] + x1.w*uw0[7];
                }

                uint32_t ghi = gp.y, uhi = up.y;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fg = e2m1x2_to_f32x2(static_cast<uint8_t>(ghi >> (i * 8)));
                    float2 fu = e2m1x2_to_f32x2(static_cast<uint8_t>(uhi >> (i * 8)));
                    gw0[2 * i + 0] = fg.x * gbs; gw0[2 * i + 1] = fg.y * gbs;
                    uw0[2 * i + 0] = fu.x * ubs; uw0[2 * i + 1] = fu.y * ubs;
                }
                for (int t = 0; t < t_len; ++t) {
                    const float4* xp = reinterpret_cast<const float4*>(&s_x[t][lane * 16]);
                    float4 x2 = xp[2], x3 = xp[3];
                    acc_g[t] += x2.x*gw0[0] + x2.y*gw0[1] + x2.z*gw0[2] + x2.w*gw0[3]
                              + x3.x*gw0[4] + x3.y*gw0[5] + x3.z*gw0[6] + x3.w*gw0[7];
                    acc_u[t] += x2.x*uw0[0] + x2.y*uw0[1] + x2.z*uw0[2] + x2.w*uw0[3]
                              + x3.x*uw0[4] + x3.y*uw0[5] + x3.z*uw0[6] + x3.w*uw0[7];
                }
            }
            __syncthreads();
        }

        if (valid_n) {
            for (int t = 0; t < t_len; ++t) {
                float ag = warp_reduce_sum(acc_g[t]);
                float au = warp_reduce_sum(acc_u[t]);
                if (lane == 0) {
                    int sl = exp_slots[start + t0 + t];
                    act_out[static_cast<int64_t>(sl) * exp_inter + n] =
                        gelu_pytorch_tanh(ag * g_igs) * (au * u_igs);
                }
            }
        }
    }
}

__global__ void moe_nvfp4_grouped_down_kernel(
    const float*          __restrict__ act_in,       // [B * top_k, exp_inter]
    const float*          __restrict__ topk_weights, // [B * top_k]
    const int32_t*        __restrict__ exp_counts,
    const int32_t*        __restrict__ exp_offsets,
    const int32_t*        __restrict__ exp_slots,
    const uint8_t* const* __restrict__ exp_down_p,
    const uint8_t* const* __restrict__ exp_down_s,
    const float*          __restrict__ exp_down_igs,
    float*                __restrict__ down_out,     // [B * top_k, D]
    int D, int exp_inter)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int d   = blockIdx.x * warps_per_block + wid;
    int eid = blockIdx.y;

    int cnt = exp_counts[eid];
    if (cnt <= 0) return;
    int start = exp_offsets[eid];

    const bool valid_d = (d < D);
    int n_blocks16 = exp_inter >> 4;
    const uint2* drow8 = valid_d ? reinterpret_cast<const uint2*>(exp_down_p[eid] + static_cast<int64_t>(d) * (exp_inter >> 1)) : nullptr;
    const uint8_t* dsrow = valid_d ? (exp_down_s[eid] + static_cast<int64_t>(d) * n_blocks16) : nullptr;
    float d_igs = exp_down_igs[eid];

    constexpr int TILE_T = 8;
    __shared__ __align__(16) float s_a[TILE_T][512];

    for (int t0 = 0; t0 < cnt; t0 += TILE_T) {
        int t_len = min(TILE_T, cnt - t0);
        int slots[TILE_T];
        for (int t = 0; t < t_len; ++t) {
            slots[t] = exp_slots[start + t0 + t];
        }

        float acc[TILE_T];
        #pragma unroll
        for (int t = 0; t < TILE_T; ++t) acc[t] = 0.0f;

        for (int blk_base = 0; blk_base < n_blocks16; blk_base += 32) {
            int valid_blks = min(32, n_blocks16 - blk_base);
            int valid_f4 = valid_blks * 4;
            int total_f4 = t_len * valid_f4;
            for (int idx = threadIdx.x; idx < total_f4; idx += blockDim.x) {
                int t = idx / valid_f4;
                int f4 = idx - t * valid_f4;
                const void* src = act_in + static_cast<int64_t>(slots[t]) * exp_inter + (blk_base * 16 + f4 * 4);
                void* dst = &s_a[t][f4 * 4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
                asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(src) : "memory");
#else
                *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
#endif
            }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
            __syncthreads();

            int blk = blk_base + lane;
            if (valid_d && blk < n_blocks16) {
                uint2 dp = drow8[blk];
                float bs = fp8_e4m3_to_f32(dsrow[blk]);
                float dw0[8];
                uint32_t lo = dp.x;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fd = e2m1x2_to_f32x2(static_cast<uint8_t>(lo >> (i * 8)));
                    dw0[2 * i + 0] = fd.x * bs; dw0[2 * i + 1] = fd.y * bs;
                }
                for (int t = 0; t < t_len; ++t) {
                    const float4* ap = reinterpret_cast<const float4*>(&s_a[t][lane * 16]);
                    float4 a0 = ap[0], a1 = ap[1];
                    acc[t] += a0.x*dw0[0] + a0.y*dw0[1] + a0.z*dw0[2] + a0.w*dw0[3]
                            + a1.x*dw0[4] + a1.y*dw0[5] + a1.z*dw0[6] + a1.w*dw0[7];
                }
                uint32_t hi = dp.y;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fd = e2m1x2_to_f32x2(static_cast<uint8_t>(hi >> (i * 8)));
                    dw0[2 * i + 0] = fd.x * bs; dw0[2 * i + 1] = fd.y * bs;
                }
                for (int t = 0; t < t_len; ++t) {
                    const float4* ap = reinterpret_cast<const float4*>(&s_a[t][lane * 16]);
                    float4 a2 = ap[2], a3 = ap[3];
                    acc[t] += a2.x*dw0[0] + a2.y*dw0[1] + a2.z*dw0[2] + a2.w*dw0[3]
                            + a3.x*dw0[4] + a3.y*dw0[5] + a3.z*dw0[6] + a3.w*dw0[7];
                }
            }
            __syncthreads();
        }

        if (valid_d) {
            for (int t = 0; t < t_len; ++t) {
                float a = warp_reduce_sum(acc[t]);
                if (lane == 0) {
                    int sl = slots[t];
                    down_out[static_cast<int64_t>(sl) * D + d] = a * d_igs * topk_weights[sl];
                }
            }
        }
    }
}


// Wave 3: SM80+/SM121 BF16 Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32)
// Grouped NVFP4 MoE Gate+Up+GeGLU and Down kernels.
// Maps M=16 output channels x N=8 tokens x K=16 (exact 1:1 NVFP4 block alignment).
// 4 warps/CTA = 64 output channels/CTA, 4 KiB SMEM (s_x[8][128] bf162), zero warp reductions.
__device__ __forceinline__ uint32_t g4_pack_bf162_u32(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__global__ void moe_nvfp4_grouped_gate_up_geglu_tc_kernel(
    const float*          __restrict__ X,           // [B, K]
    const int32_t*        __restrict__ exp_counts,  // [num_experts]
    const int32_t*        __restrict__ exp_offsets, // [num_experts]
    const int32_t*        __restrict__ exp_slots,   // [B * top_k]
    const uint8_t* const* __restrict__ exp_gate_p,
    const uint8_t* const* __restrict__ exp_gate_s,
    const float*          __restrict__ exp_gate_igs,
    const uint8_t* const* __restrict__ exp_up_p,
    const uint8_t* const* __restrict__ exp_up_s,
    const float*          __restrict__ exp_up_igs,
    float*                __restrict__ act_out,     // [B * top_k, exp_inter]
    int top_k, int exp_inter, int K)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int eid = blockIdx.y;
    const int cnt = exp_counts[eid];
    if (cnt <= 0) return;
    const int start = exp_offsets[eid];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID      = lane >> 2; // 0..7
    const int tid_in_group = lane & 3;  // 0..3
    const int m_base = (blockIdx.x * (blockDim.x >> 5) + wid) * 16;
    const int m0 = m_base + groupID;
    const int m1 = m0 + 8;
    const bool v0 = (m0 < exp_inter);
    const bool v1 = (m1 < exp_inter);

    const int n_blocks16 = K >> 4;
    const int64_t row_p_stride = static_cast<int64_t>(K >> 1);
    const uint2* gp0 = v0 ? reinterpret_cast<const uint2*>(exp_gate_p[eid] + static_cast<int64_t>(m0) * row_p_stride) : nullptr;
    const uint2* gp1 = v1 ? reinterpret_cast<const uint2*>(exp_gate_p[eid] + static_cast<int64_t>(m1) * row_p_stride) : nullptr;
    const uint8_t* gs0 = v0 ? (exp_gate_s[eid] + static_cast<int64_t>(m0) * n_blocks16) : nullptr;
    const uint8_t* gs1 = v1 ? (exp_gate_s[eid] + static_cast<int64_t>(m1) * n_blocks16) : nullptr;

    const uint2* up0 = v0 ? reinterpret_cast<const uint2*>(exp_up_p[eid] + static_cast<int64_t>(m0) * row_p_stride) : nullptr;
    const uint2* up1 = v1 ? reinterpret_cast<const uint2*>(exp_up_p[eid] + static_cast<int64_t>(m1) * row_p_stride) : nullptr;
    const uint8_t* us0 = v0 ? (exp_up_s[eid] + static_cast<int64_t>(m0) * n_blocks16) : nullptr;
    const uint8_t* us1 = v1 ? (exp_up_s[eid] + static_cast<int64_t>(m1) * n_blocks16) : nullptr;

    const float g_igs = exp_gate_igs[eid];
    const float u_igs = exp_up_igs[eid];
    const int sh = tid_in_group * 8;

    constexpr int TILE_T = 8;
    constexpr int TILE_BLKS = 16; // 16 * 16 = 256 K elements
    __shared__ __align__(16) __nv_bfloat162 s_x[TILE_T][TILE_BLKS * 8];

    for (int t0 = 0; t0 < cnt; t0 += TILE_T) {
        const int t_len = min(TILE_T, cnt - t0);
        int slots[TILE_T];
        int b_rows[TILE_T];
        for (int t = 0; t < t_len; ++t) {
            int sl = exp_slots[start + t0 + t];
            slots[t] = sl;
            b_rows[t] = sl / top_k;
        }

        float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_g2 = 0.0f, acc_g3 = 0.0f;
        float acc_u0 = 0.0f, acc_u1 = 0.0f, acc_u2 = 0.0f, acc_u3 = 0.0f;

        for (int blk_base = 0; blk_base < n_blocks16; blk_base += TILE_BLKS) {
            const int valid_blks = min(TILE_BLKS, n_blocks16 - blk_base);
            const int valid_f4 = valid_blks * 4;
            const int total_f4 = t_len * valid_f4;
            for (int idx = threadIdx.x; idx < total_f4; idx += blockDim.x) {
                int t = idx / valid_f4;
                int f4 = idx - t * valid_f4;
                float4 xf = *reinterpret_cast<const float4*>(
                    X + static_cast<int64_t>(b_rows[t]) * K + (blk_base * 16 + f4 * 4));
                s_x[t][f4 * 2 + 0] = __floats2bfloat162_rn(xf.x, xf.y);
                s_x[t][f4 * 2 + 1] = __floats2bfloat162_rn(xf.z, xf.w);
            }
            __syncthreads();

            if (v0 || v1) {
                for (int bk = 0; bk < valid_blks; ++bk) {
                    const int blk = blk_base + bk;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (groupID < t_len) {
                        b0 = *reinterpret_cast<const uint32_t*>(&s_x[groupID][bk * 8 + tid_in_group]);
                        b1 = *reinterpret_cast<const uint32_t*>(&s_x[groupID][bk * 8 + tid_in_group + 4]);
                    }

                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (v0) {
                        uint2 p = gp0[blk];
                        float s = fp8_e4m3_to_f32(gs0[blk]);
                        uint32_t blo = (p.x >> sh) & 0xffu;
                        uint32_t bhi = (p.y >> sh) & 0xffu;
                        a0 = g4_pack_bf162_u32(e2m1_nibble_to_f32(blo & 0xfu) * s,
                                               e2m1_nibble_to_f32(blo >> 4) * s);
                        a2 = g4_pack_bf162_u32(e2m1_nibble_to_f32(bhi & 0xfu) * s,
                                               e2m1_nibble_to_f32(bhi >> 4) * s);
                    }
                    if (v1) {
                        uint2 p = gp1[blk];
                        float s = fp8_e4m3_to_f32(gs1[blk]);
                        uint32_t blo = (p.x >> sh) & 0xffu;
                        uint32_t bhi = (p.y >> sh) & 0xffu;
                        a1 = g4_pack_bf162_u32(e2m1_nibble_to_f32(blo & 0xfu) * s,
                                               e2m1_nibble_to_f32(blo >> 4) * s);
                        a3 = g4_pack_bf162_u32(e2m1_nibble_to_f32(bhi & 0xfu) * s,
                                               e2m1_nibble_to_f32(bhi >> 4) * s);
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc_g0), "+f"(acc_g1), "+f"(acc_g2), "+f"(acc_g3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));

                    a0 = a1 = a2 = a3 = 0u;
                    if (v0) {
                        uint2 p = up0[blk];
                        float s = fp8_e4m3_to_f32(us0[blk]);
                        uint32_t blo = (p.x >> sh) & 0xffu;
                        uint32_t bhi = (p.y >> sh) & 0xffu;
                        a0 = g4_pack_bf162_u32(e2m1_nibble_to_f32(blo & 0xfu) * s,
                                               e2m1_nibble_to_f32(blo >> 4) * s);
                        a2 = g4_pack_bf162_u32(e2m1_nibble_to_f32(bhi & 0xfu) * s,
                                               e2m1_nibble_to_f32(bhi >> 4) * s);
                    }
                    if (v1) {
                        uint2 p = up1[blk];
                        float s = fp8_e4m3_to_f32(us1[blk]);
                        uint32_t blo = (p.x >> sh) & 0xffu;
                        uint32_t bhi = (p.y >> sh) & 0xffu;
                        a1 = g4_pack_bf162_u32(e2m1_nibble_to_f32(blo & 0xfu) * s,
                                               e2m1_nibble_to_f32(blo >> 4) * s);
                        a3 = g4_pack_bf162_u32(e2m1_nibble_to_f32(bhi & 0xfu) * s,
                                               e2m1_nibble_to_f32(bhi >> 4) * s);
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc_u0), "+f"(acc_u1), "+f"(acc_u2), "+f"(acc_u3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncthreads();
        }

        const int col0 = 2 * tid_in_group;
        const int col1 = col0 + 1;
        if (v0) {
            if (col0 < t_len) {
                act_out[static_cast<int64_t>(slots[col0]) * exp_inter + m0] =
                    gelu_pytorch_tanh(acc_g0 * g_igs) * (acc_u0 * u_igs);
            }
            if (col1 < t_len) {
                act_out[static_cast<int64_t>(slots[col1]) * exp_inter + m0] =
                    gelu_pytorch_tanh(acc_g1 * g_igs) * (acc_u1 * u_igs);
            }
        }
        if (v1) {
            if (col0 < t_len) {
                act_out[static_cast<int64_t>(slots[col0]) * exp_inter + m1] =
                    gelu_pytorch_tanh(acc_g2 * g_igs) * (acc_u2 * u_igs);
            }
            if (col1 < t_len) {
                act_out[static_cast<int64_t>(slots[col1]) * exp_inter + m1] =
                    gelu_pytorch_tanh(acc_g3 * g_igs) * (acc_u3 * u_igs);
            }
        }
    }
#endif
}

__global__ void moe_nvfp4_grouped_down_tc_kernel(
    const float*          __restrict__ act_in,       // [B * top_k, exp_inter]
    const float*          __restrict__ topk_weights, // [B * top_k]
    const int32_t*        __restrict__ exp_counts,
    const int32_t*        __restrict__ exp_offsets,
    const int32_t*        __restrict__ exp_slots,
    const uint8_t* const* __restrict__ exp_down_p,
    const uint8_t* const* __restrict__ exp_down_s,
    const float*          __restrict__ exp_down_igs,
    float*                __restrict__ down_out,     // [B * top_k, D]
    int D, int exp_inter)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int eid = blockIdx.y;
    const int cnt = exp_counts[eid];
    if (cnt <= 0) return;
    const int start = exp_offsets[eid];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int groupID      = lane >> 2;
    const int tid_in_group = lane & 3;
    const int d_base = (blockIdx.x * (blockDim.x >> 5) + wid) * 16;
    const int d0 = d_base + groupID;
    const int d1 = d0 + 8;
    const bool v0 = (d0 < D);
    const bool v1 = (d1 < D);

    const int n_blocks16 = exp_inter >> 4;
    const int64_t row_p_stride = static_cast<int64_t>(exp_inter >> 1);
    const uint2* dp0 = v0 ? reinterpret_cast<const uint2*>(exp_down_p[eid] + static_cast<int64_t>(d0) * row_p_stride) : nullptr;
    const uint2* dp1 = v1 ? reinterpret_cast<const uint2*>(exp_down_p[eid] + static_cast<int64_t>(d1) * row_p_stride) : nullptr;
    const uint8_t* ds0 = v0 ? (exp_down_s[eid] + static_cast<int64_t>(d0) * n_blocks16) : nullptr;
    const uint8_t* ds1 = v1 ? (exp_down_s[eid] + static_cast<int64_t>(d1) * n_blocks16) : nullptr;

    const float d_igs = exp_down_igs[eid];
    const int sh = tid_in_group * 8;

    constexpr int TILE_T = 8;
    constexpr int TILE_BLKS = 16;
    __shared__ __align__(16) __nv_bfloat162 s_a[TILE_T][TILE_BLKS * 8];

    for (int t0 = 0; t0 < cnt; t0 += TILE_T) {
        const int t_len = min(TILE_T, cnt - t0);
        int slots[TILE_T];
        for (int t = 0; t < t_len; ++t) {
            slots[t] = exp_slots[start + t0 + t];
        }

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int blk_base = 0; blk_base < n_blocks16; blk_base += TILE_BLKS) {
            const int valid_blks = min(TILE_BLKS, n_blocks16 - blk_base);
            const int valid_f4 = valid_blks * 4;
            const int total_f4 = t_len * valid_f4;
            for (int idx = threadIdx.x; idx < total_f4; idx += blockDim.x) {
                int t = idx / valid_f4;
                int f4 = idx - t * valid_f4;
                float4 af = *reinterpret_cast<const float4*>(
                    act_in + static_cast<int64_t>(slots[t]) * exp_inter + (blk_base * 16 + f4 * 4));
                s_a[t][f4 * 2 + 0] = __floats2bfloat162_rn(af.x, af.y);
                s_a[t][f4 * 2 + 1] = __floats2bfloat162_rn(af.z, af.w);
            }
            __syncthreads();

            if (v0 || v1) {
                for (int bk = 0; bk < valid_blks; ++bk) {
                    const int blk = blk_base + bk;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (groupID < t_len) {
                        b0 = *reinterpret_cast<const uint32_t*>(&s_a[groupID][bk * 8 + tid_in_group]);
                        b1 = *reinterpret_cast<const uint32_t*>(&s_a[groupID][bk * 8 + tid_in_group + 4]);
                    }
                    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                    if (v0) {
                        uint2 p = dp0[blk];
                        float s = fp8_e4m3_to_f32(ds0[blk]);
                        uint32_t blo = (p.x >> sh) & 0xffu;
                        uint32_t bhi = (p.y >> sh) & 0xffu;
                        a0 = g4_pack_bf162_u32(e2m1_nibble_to_f32(blo & 0xfu) * s,
                                               e2m1_nibble_to_f32(blo >> 4) * s);
                        a2 = g4_pack_bf162_u32(e2m1_nibble_to_f32(bhi & 0xfu) * s,
                                               e2m1_nibble_to_f32(bhi >> 4) * s);
                    }
                    if (v1) {
                        uint2 p = dp1[blk];
                        float s = fp8_e4m3_to_f32(ds1[blk]);
                        uint32_t blo = (p.x >> sh) & 0xffu;
                        uint32_t bhi = (p.y >> sh) & 0xffu;
                        a1 = g4_pack_bf162_u32(e2m1_nibble_to_f32(blo & 0xfu) * s,
                                               e2m1_nibble_to_f32(blo >> 4) * s);
                        a3 = g4_pack_bf162_u32(e2m1_nibble_to_f32(bhi & 0xfu) * s,
                                               e2m1_nibble_to_f32(bhi >> 4) * s);
                    }
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc0), "+f"(acc1), "+f"(acc2), "+f"(acc3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            __syncthreads();
        }

        const int col0 = 2 * tid_in_group;
        const int col1 = col0 + 1;
        if (v0) {
            if (col0 < t_len) {
                int sl = slots[col0];
                down_out[static_cast<int64_t>(sl) * D + d0] = acc0 * d_igs * topk_weights[sl];
            }
            if (col1 < t_len) {
                int sl = slots[col1];
                down_out[static_cast<int64_t>(sl) * D + d0] = acc1 * d_igs * topk_weights[sl];
            }
        }
        if (v1) {
            if (col0 < t_len) {
                int sl = slots[col0];
                down_out[static_cast<int64_t>(sl) * D + d1] = acc2 * d_igs * topk_weights[sl];
            }
            if (col1 < t_len) {
                int sl = slots[col1];
                down_out[static_cast<int64_t>(sl) * D + d1] = acc3 * d_igs * topk_weights[sl];
            }
        }
    }
#endif
}

// Native Blackwell SM120/SM121 FP4 Tensor Core (`mma.sync.kind::mxf4nvf4`, K=64) grouped MoE.
// Opt-in via `ZAKO_GEMMA4_MOE_TC=3` (requires K % 64 == 0 and exp_inter % 64 == 0).
// Expert weights are already packed E2M1 [N, K/2] + linear UE4M3 scales [N, K/16];
// activations are quantized on the fly per 16-elem block into 288 B shared memory.
__global__ void moe_nvfp4_grouped_gate_up_geglu_mxf4_kernel(
    const float*          __restrict__ X,
    const int32_t*        __restrict__ exp_counts,
    const int32_t*        __restrict__ exp_offsets,
    const int32_t*        __restrict__ exp_slots,
    const uint8_t* const* __restrict__ exp_gate_p,
    const uint8_t* const* __restrict__ exp_gate_s,
    const float*          __restrict__ exp_gate_igs,
    const uint8_t* const* __restrict__ exp_up_p,
    const uint8_t* const* __restrict__ exp_up_s,
    const float*          __restrict__ exp_up_igs,
    float*                __restrict__ act_out,
    int top_k,
    int exp_inter,
    int K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const int e = blockIdx.y;
    const int cnt = exp_counts[e];
    if (cnt == 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;

    const int m_base = (blockIdx.x * 4 + warp_id) * 16;
    const int m0 = m_base + gid;
    const int m1 = m0 + 8;
    const bool v0 = (m0 < exp_inter);
    const bool v1 = (m1 < exp_inter);

    const int off = exp_offsets[e];
    const uint8_t* __restrict__ gp = exp_gate_p[e];
    const uint8_t* __restrict__ gs = exp_gate_s[e];
    const float g_igs = exp_gate_igs[e];
    const uint8_t* __restrict__ up = exp_up_p[e];
    const uint8_t* __restrict__ us = exp_up_s[e];
    const float u_igs = exp_up_igs[e];

    const int half_K = K >> 1;
    const int n_blocks16 = K >> 4;
    const int n_k64 = K >> 6;

    __shared__ uint32_t s_x[8][8];
    __shared__ uint8_t  s_sfx[8][4];

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int t_len = min(8, cnt - t0);
        int slots[8];
        int toks[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int sl = (i < t_len) ? exp_slots[off + t0 + i] : 0;
            slots[i] = sl;
            toks[i] = sl / top_k;
        }

        float cg0 = 0.0f, cg1 = 0.0f, cg2 = 0.0f, cg3 = 0.0f;
        float cu0 = 0.0f, cu1 = 0.0f, cu2 = 0.0f, cu3 = 0.0f;

        for (int k64 = 0; k64 < n_k64; ++k64) {
            if (tid < 32) {
                const int ti = tid >> 2;
                const int b4 = tid & 3;
                if (ti < t_len) {
                    const float* xptr = X + static_cast<int64_t>(toks[ti]) * K + (k64 * 64 + b4 * 16);
                    float vf[16];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) vf[j] = xptr[j];
                    uint32_t lo, hi;
                    uint8_t sf;
                    q4iq::quant16_f32_to_nvfp4(vf, lo, hi, sf);
                    s_x[ti][b4 * 2 + 0] = lo;
                    s_x[ti][b4 * 2 + 1] = hi;
                    s_sfx[ti][b4] = sf;
                } else {
                    s_x[ti][b4 * 2 + 0] = 0u;
                    s_x[ti][b4 * 2 + 1] = 0u;
                    s_sfx[ti][b4] = 0u;
                }
            }
            __syncthreads();

            const int w_u32_off = k64 * 8;
            const uint32_t* gp0 = reinterpret_cast<const uint32_t*>(gp + static_cast<int64_t>(v0 ? m0 : 0) * half_K) + w_u32_off;
            const uint32_t* gp1 = reinterpret_cast<const uint32_t*>(gp + static_cast<int64_t>(v1 ? m1 : 0) * half_K) + w_u32_off;
            const uint32_t* up0 = reinterpret_cast<const uint32_t*>(up + static_cast<int64_t>(v0 ? m0 : 0) * half_K) + w_u32_off;
            const uint32_t* up1 = reinterpret_cast<const uint32_t*>(up + static_cast<int64_t>(v1 ? m1 : 0) * half_K) + w_u32_off;

            const uint32_t ag0 = v0 ? gp0[gth] : 0u;
            const uint32_t ag1 = v1 ? gp1[gth] : 0u;
            const uint32_t ag2 = v0 ? gp0[gth + 4] : 0u;
            const uint32_t ag3 = v1 ? gp1[gth + 4] : 0u;

            const uint32_t au0 = v0 ? up0[gth] : 0u;
            const uint32_t au1 = v1 ? up1[gth] : 0u;
            const uint32_t au2 = v0 ? up0[gth + 4] : 0u;
            const uint32_t au3 = v1 ? up1[gth + 4] : 0u;

            uint32_t sfg = 0u, sfu = 0u;
            if (gth == 0 && v0) {
                const uint8_t* p_gs = gs + static_cast<int64_t>(m0) * n_blocks16 + k64 * 4;
                const uint8_t* p_us = us + static_cast<int64_t>(m0) * n_blocks16 + k64 * 4;
                sfg = ((uint32_t)(p_gs[0] & 0x7Fu)) | (((uint32_t)(p_gs[1] & 0x7Fu)) << 8)
                    | (((uint32_t)(p_gs[2] & 0x7Fu)) << 16) | (((uint32_t)(p_gs[3] & 0x7Fu)) << 24);
                sfu = ((uint32_t)(p_us[0] & 0x7Fu)) | (((uint32_t)(p_us[1] & 0x7Fu)) << 8)
                    | (((uint32_t)(p_us[2] & 0x7Fu)) << 16) | (((uint32_t)(p_us[3] & 0x7Fu)) << 24);
            } else if (gth == 1 && v1) {
                const uint8_t* p_gs = gs + static_cast<int64_t>(m1) * n_blocks16 + k64 * 4;
                const uint8_t* p_us = us + static_cast<int64_t>(m1) * n_blocks16 + k64 * 4;
                sfg = ((uint32_t)(p_gs[0] & 0x7Fu)) | (((uint32_t)(p_gs[1] & 0x7Fu)) << 8)
                    | (((uint32_t)(p_gs[2] & 0x7Fu)) << 16) | (((uint32_t)(p_gs[3] & 0x7Fu)) << 24);
                sfu = ((uint32_t)(p_us[0] & 0x7Fu)) | (((uint32_t)(p_us[1] & 0x7Fu)) << 8)
                    | (((uint32_t)(p_us[2] & 0x7Fu)) << 16) | (((uint32_t)(p_us[3] & 0x7Fu)) << 24);
            }

            const bool bt = (gid < t_len);
            const uint32_t b0 = bt ? s_x[gid][gth] : 0u;
            const uint32_t b1 = bt ? s_x[gid][gth + 4] : 0u;
            const uint32_t sfb = (bt && gth == 0)
                ? ((uint32_t)s_sfx[gid][0] | ((uint32_t)s_sfx[gid][1] << 8)
                   | ((uint32_t)s_sfx[gid][2] << 16) | ((uint32_t)s_sfx[gid][3] << 24))
                : 0u;

            q4iq::mma_m16n8k64_nvfp4_ue4m3(cg0, cg1, cg2, cg3, ag0, ag1, ag2, ag3, b0, b1, sfg, sfb, cg0, cg1, cg2, cg3);
            q4iq::mma_m16n8k64_nvfp4_ue4m3(cu0, cu1, cu2, cu3, au0, au1, au2, au3, b0, b1, sfu, sfb, cu0, cu1, cu2, cu3);
            __syncthreads();
        }

        const int col0 = 2 * gth;
        const int col1 = col0 + 1;
        if (v0) {
            if (col0 < t_len) act_out[static_cast<int64_t>(slots[col0]) * exp_inter + m0] = gelu_pytorch_tanh(cg0 * g_igs) * (cu0 * u_igs);
            if (col1 < t_len) act_out[static_cast<int64_t>(slots[col1]) * exp_inter + m0] = gelu_pytorch_tanh(cg1 * g_igs) * (cu1 * u_igs);
        }
        if (v1) {
            if (col0 < t_len) act_out[static_cast<int64_t>(slots[col0]) * exp_inter + m1] = gelu_pytorch_tanh(cg2 * g_igs) * (cu2 * u_igs);
            if (col1 < t_len) act_out[static_cast<int64_t>(slots[col1]) * exp_inter + m1] = gelu_pytorch_tanh(cg3 * g_igs) * (cu3 * u_igs);
        }
    }
#endif
}

__global__ void moe_nvfp4_grouped_down_mxf4_kernel(
    const float*          __restrict__ act_in,
    const float*          __restrict__ topk_weights,
    const int32_t*        __restrict__ exp_counts,
    const int32_t*        __restrict__ exp_offsets,
    const int32_t*        __restrict__ exp_slots,
    const uint8_t* const* __restrict__ exp_down_p,
    const uint8_t* const* __restrict__ exp_down_s,
    const float*          __restrict__ exp_down_igs,
    float*                __restrict__ down_out,
    int D,
    int exp_inter
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const int e = blockIdx.y;
    const int cnt = exp_counts[e];
    if (cnt == 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gth = lane & 3;

    const int d_base = (blockIdx.x * 4 + warp_id) * 16;
    const int d0 = d_base + gid;
    const int d1 = d0 + 8;
    const bool v0 = (d0 < D);
    const bool v1 = (d1 < D);

    const int off = exp_offsets[e];
    const uint8_t* __restrict__ dp = exp_down_p[e];
    const uint8_t* __restrict__ ds = exp_down_s[e];
    const float d_igs = exp_down_igs[e];

    const int half_inter = exp_inter >> 1;
    const int n_blocks16 = exp_inter >> 4;
    const int n_k64 = exp_inter >> 6;

    __shared__ uint32_t s_a[8][8];
    __shared__ uint8_t  s_sfa[8][4];

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        const int t_len = min(8, cnt - t0);
        int slots[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            slots[i] = (i < t_len) ? exp_slots[off + t0 + i] : 0;
        }

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (int k64 = 0; k64 < n_k64; ++k64) {
            if (tid < 32) {
                const int ti = tid >> 2;
                const int b4 = tid & 3;
                if (ti < t_len) {
                    const float* aptr = act_in + static_cast<int64_t>(slots[ti]) * exp_inter + (k64 * 64 + b4 * 16);
                    float vf[16];
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) vf[j] = aptr[j];
                    uint32_t lo, hi;
                    uint8_t sf;
                    q4iq::quant16_f32_to_nvfp4(vf, lo, hi, sf);
                    s_a[ti][b4 * 2 + 0] = lo;
                    s_a[ti][b4 * 2 + 1] = hi;
                    s_sfa[ti][b4] = sf;
                } else {
                    s_a[ti][b4 * 2 + 0] = 0u;
                    s_a[ti][b4 * 2 + 1] = 0u;
                    s_sfa[ti][b4] = 0u;
                }
            }
            __syncthreads();

            const int w_u32_off = k64 * 8;
            const uint32_t* dp0 = reinterpret_cast<const uint32_t*>(dp + static_cast<int64_t>(v0 ? d0 : 0) * half_inter) + w_u32_off;
            const uint32_t* dp1 = reinterpret_cast<const uint32_t*>(dp + static_cast<int64_t>(v1 ? d1 : 0) * half_inter) + w_u32_off;

            const uint32_t a0 = v0 ? dp0[gth] : 0u;
            const uint32_t a1 = v1 ? dp1[gth] : 0u;
            const uint32_t a2 = v0 ? dp0[gth + 4] : 0u;
            const uint32_t a3 = v1 ? dp1[gth + 4] : 0u;

            uint32_t sfd = 0u;
            if (gth == 0 && v0) {
                const uint8_t* p_ds = ds + static_cast<int64_t>(d0) * n_blocks16 + k64 * 4;
                sfd = ((uint32_t)(p_ds[0] & 0x7Fu)) | (((uint32_t)(p_ds[1] & 0x7Fu)) << 8)
                    | (((uint32_t)(p_ds[2] & 0x7Fu)) << 16) | (((uint32_t)(p_ds[3] & 0x7Fu)) << 24);
            } else if (gth == 1 && v1) {
                const uint8_t* p_ds = ds + static_cast<int64_t>(d1) * n_blocks16 + k64 * 4;
                sfd = ((uint32_t)(p_ds[0] & 0x7Fu)) | (((uint32_t)(p_ds[1] & 0x7Fu)) << 8)
                    | (((uint32_t)(p_ds[2] & 0x7Fu)) << 16) | (((uint32_t)(p_ds[3] & 0x7Fu)) << 24);
            }

            const bool bt = (gid < t_len);
            const uint32_t b0 = bt ? s_a[gid][gth] : 0u;
            const uint32_t b1 = bt ? s_a[gid][gth + 4] : 0u;
            const uint32_t sfb = (bt && gth == 0)
                ? ((uint32_t)s_sfa[gid][0] | ((uint32_t)s_sfa[gid][1] << 8)
                   | ((uint32_t)s_sfa[gid][2] << 16) | ((uint32_t)s_sfa[gid][3] << 24))
                : 0u;

            q4iq::mma_m16n8k64_nvfp4_ue4m3(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sfd, sfb, acc0, acc1, acc2, acc3);
            __syncthreads();
        }

        const int col0 = 2 * gth;
        const int col1 = col0 + 1;
        if (v0) {
            if (col0 < t_len) { int sl = slots[col0]; down_out[static_cast<int64_t>(sl) * D + d0] = acc0 * d_igs * topk_weights[sl]; }
            if (col1 < t_len) { int sl = slots[col1]; down_out[static_cast<int64_t>(sl) * D + d0] = acc1 * d_igs * topk_weights[sl]; }
        }
        if (v1) {
            if (col0 < t_len) { int sl = slots[col0]; down_out[static_cast<int64_t>(sl) * D + d1] = acc2 * d_igs * topk_weights[sl]; }
            if (col1 < t_len) { int sl = slots[col1]; down_out[static_cast<int64_t>(sl) * D + d1] = acc3 * d_igs * topk_weights[sl]; }
        }
    }
#endif
}


__global__ void moe_reduce_topk_kernel(
    const float* __restrict__ down_out, // [B * top_k, D]
    float*       __restrict__ moe_out,  // [B, D]
    int B, int top_k, int D)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * D;
    if (idx >= total) return;

    int b = static_cast<int>(idx / D);
    int d = static_cast<int>(idx % D);
    float sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        sum += down_out[(static_cast<int64_t>(b) * top_k + k) * D + d];
    }
    moe_out[idx] = sum;
}


// ============================================================================
// Q4_0 Per-Group-32 Quantized LM Head (3.56x less VRAM bandwidth than BF16)
// ============================================================================

__global__ void quantize_bf16_to_q4_kernel(
    const __nv_bfloat16* __restrict__ src,    // [rows, hidden]
    uint8_t*             __restrict__ dst_q,  // [rows, hidden / 2]
    __half*              __restrict__ dst_s,  // [rows, hidden / 32]
    int rows, int hidden)
{
    int n_groups = hidden >> 5;
    int64_t gid  = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total_groups = static_cast<int64_t>(rows) * n_groups;
    if (gid >= total_groups) return;

    int row = static_cast<int>(gid / n_groups);
    int g   = static_cast<int>(gid % n_groups);

    const __nv_bfloat16* s_ptr = src + (static_cast<int64_t>(row) * hidden + g * 32);
    float vals[32];
    float max_abs = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float v = __bfloat162float(s_ptr[i]);
        vals[i] = v;
        max_abs = fmaxf(max_abs, fabsf(v));
    }

    float scale = max_abs / 7.0f;
    float inv_s = (max_abs > 1e-8f) ? (7.0f / max_abs) : 0.0f;
    dst_s[gid] = __float2half(scale);

    uint32_t words[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t packed = 0u;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int q = __float2int_rn(vals[w * 8 + i] * inv_s);
            q = max(-7, min(7, q)) + 8; // [1..15]
            packed |= (static_cast<uint32_t>(q) & 0xFu) << (i * 4);
        }
        words[w] = packed;
    }

    uint4 out4 = make_uint4(words[0], words[1], words[2], words[3]);
    reinterpret_cast<uint4*>(dst_q)[gid] = out4;
}

__global__ void __launch_bounds__(256) lm_head_q4_softcap_kernel(
    const float*   __restrict__ h,         // [hidden]
    const uint8_t* __restrict__ q4_data,   // [vocab_size, hidden / 2]
    const __half*  __restrict__ q4_scale,  // [vocab_size, hidden / 32]
    float*         __restrict__ logits,    // [vocab_size]
    int vocab_size, int hidden, float softcap)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v    = blockIdx.x * warps_per_block + wid;
    if (v >= vocab_size) return;

    int n_groups = hidden >> 5;
    int64_t row_g0 = static_cast<int64_t>(v) * n_groups;
    const uint4*  qv = reinterpret_cast<const uint4*>(q4_data) + row_g0;
    const __half* sv = q4_scale + row_g0;
    const float4* h4 = reinterpret_cast<const float4*>(h);

    auto dot32_q4 = [&](uint4 p, int g8) -> float {
        float gdot = 0.0f;
        uint32_t ws[4] = {p.x, p.y, p.z, p.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t word = ws[w];
            float4 h0 = __ldg(&h4[g8 + w * 2 + 0]);
            float4 h1 = __ldg(&h4[g8 + w * 2 + 1]);
            gdot = fmaf(static_cast<float>(static_cast<int>((word >>  0) & 0xFu) - 8), h0.x, gdot);
            gdot = fmaf(static_cast<float>(static_cast<int>((word >>  4) & 0xFu) - 8), h0.y, gdot);
            gdot = fmaf(static_cast<float>(static_cast<int>((word >>  8) & 0xFu) - 8), h0.z, gdot);
            gdot = fmaf(static_cast<float>(static_cast<int>((word >> 12) & 0xFu) - 8), h0.w, gdot);
            gdot = fmaf(static_cast<float>(static_cast<int>((word >> 16) & 0xFu) - 8), h1.x, gdot);
            gdot = fmaf(static_cast<float>(static_cast<int>((word >> 20) & 0xFu) - 8), h1.y, gdot);
            gdot = fmaf(static_cast<float>(static_cast<int>((word >> 24) & 0xFu) - 8), h1.z, gdot);
            gdot = fmaf(static_cast<float>(static_cast<int>((word >> 28) & 0xFu) - 8), h1.w, gdot);
        }
        return gdot;
    };

    float acc = 0.0f;
    const bool aligned32 = ((reinterpret_cast<uintptr_t>(qv) & 31u) == 0u) && ((n_groups & 1) == 0);
    if (aligned32) {
        int n_pairs = n_groups >> 1;
        const __half2* sv2 = reinterpret_cast<const __half2*>(sv);
        for (int p_idx = lane; p_idx < n_pairs; p_idx += 32) {
            uint8_vec pv = ld_global_v8_ef(qv + (p_idx << 1));
            float2 sc2 = __half22float2(__ldg(&sv2[p_idx]));
            int g8 = p_idx << 4;
            acc = fmaf(dot32_q4(pv.lo, g8),     sc2.x, acc);
            acc = fmaf(dot32_q4(pv.hi, g8 + 8), sc2.y, acc);
        }
    } else {
        for (int g = lane; g < n_groups; g += 32) {
            uint4 p = ld_global_u4_ef(&qv[g]);
            float sc = __half2float(__ldg(&sv[g]));
            acc = fmaf(dot32_q4(p, g << 3), sc, acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (softcap > 0.0f) {
            acc = tanhf(acc / softcap) * softcap;
        }
        logits[v] = acc;
    }
}

__device__ __forceinline__ float q4_word_dot8(uint32_t word, float4 h0, float4 h1) {
    return static_cast<float>(static_cast<int>((word >>  0) & 0xFu) - 8) * h0.x
         + static_cast<float>(static_cast<int>((word >>  4) & 0xFu) - 8) * h0.y
         + static_cast<float>(static_cast<int>((word >>  8) & 0xFu) - 8) * h0.z
         + static_cast<float>(static_cast<int>((word >> 12) & 0xFu) - 8) * h0.w
         + static_cast<float>(static_cast<int>((word >> 16) & 0xFu) - 8) * h1.x
         + static_cast<float>(static_cast<int>((word >> 20) & 0xFu) - 8) * h1.y
         + static_cast<float>(static_cast<int>((word >> 24) & 0xFu) - 8) * h1.z
         + static_cast<float>(static_cast<int>((word >> 28) & 0xFu) - 8) * h1.w;
}

template <int B_MAX>
__global__ void lm_head_q4_softcap_batch_kernel(
    const float*   __restrict__ h,         // [B, hidden]
    const uint8_t* __restrict__ q4_data,   // [vocab_size, hidden / 2]
    const __half*  __restrict__ q4_scale,  // [vocab_size, hidden / 32]
    float*         __restrict__ logits,    // [B, vocab_size]
    int B, int vocab_size, int hidden, float softcap)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int v    = blockIdx.x * warps_per_block + wid;
    if (v >= vocab_size) return;

    int n_groups = hidden >> 5;
    int64_t row_g0 = static_cast<int64_t>(v) * n_groups;
    const uint4*  qv = reinterpret_cast<const uint4*>(q4_data) + row_g0;
    const __half* sv = q4_scale + row_g0;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) acc[b] = 0.0f;

    int hidden_f4 = hidden >> 2;
    const float4* h_f4 = reinterpret_cast<const float4*>(h);

    for (int g = lane; g < n_groups; g += 32) {
        uint4 p = qv[g];
        float sc = __half2float(sv[g]);
        int g_f4 = g << 3; // 8 float4s per 32-elem group
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                const float4* hb = h_f4 + static_cast<int64_t>(b) * hidden_f4 + g_f4;
                float gdot = q4_word_dot8(p.x, hb[0], hb[1])
                           + q4_word_dot8(p.y, hb[2], hb[3])
                           + q4_word_dot8(p.z, hb[4], hb[5])
                           + q4_word_dot8(p.w, hb[6], hb[7]);
                acc[b] += gdot * sc;
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
        if (b < B) {
            float val = warp_reduce_sum(acc[b]);
            if (lane == 0) {
                if (softcap > 0.0f) {
                    val = softcap * tanhf(val / softcap);
                }
                logits[static_cast<int64_t>(b) * vocab_size + v] = val;
            }
        }
    }
}
// ============================================================================
// cuBLAS BF16 TensorCore Tiled FlashAttention Helper Kernels (Prefill B >= 16)
// ============================================================================

__global__ void fa_pack_q_bf16_kernel(
    const float*   __restrict__ q_in,   // [B, n_q_heads, HD]
    __nv_bfloat16* __restrict__ q_out,  // [n_kv_heads, gqa * qb, HD]
    float*         __restrict__ o_acc,  // [n_kv_heads, gqa * qb, HD]
    float*         __restrict__ m_buf,  // [n_kv_heads * gqa * qb]
    float*         __restrict__ l_buf,  // [n_kv_heads * gqa * qb]
    int q0, int qb, int n_q_heads, int n_kv_heads, int HD, float attn_scale)
{
    int row = blockIdx.x; // [0 .. n_q_heads * qb)
    int gqa = n_q_heads / n_kv_heads;
    int M_q = gqa * qb;
    int kvh = row / M_q;
    int rem = row % M_q;
    int g   = rem / qb;
    int qi  = rem % qb;
    int qh  = kvh * gqa + g;

    const float* src = q_in + (static_cast<int64_t>(q0 + qi) * n_q_heads + qh) * HD;
    __nv_bfloat16* dst = q_out + static_cast<int64_t>(row) * HD;
    float* odst = o_acc + static_cast<int64_t>(row) * HD;

    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        dst[d]  = __float2bfloat16(src[d] * attn_scale);
        odst[d] = 0.0f;
    }
    if (threadIdx.x == 0) {
        m_buf[row] = -1e30f;
        l_buf[row] = 0.0f;
    }
}

template <bool USE_FP8_KV>
__global__ void fa_gather_kv_bf16_kernel(
    const void*    __restrict__ k_cache, // [cache_cap, n_kv_heads, HD]
    const void*    __restrict__ v_cache,
    __nv_bfloat16* __restrict__ k_out,   // [n_kv_heads, kb, HD]
    __nv_bfloat16* __restrict__ v_out,   // [n_kv_heads, kb, HD]
    int k0, int kb, int n_kv_heads, int HD,
    int cache_cap, bool is_sliding, float k_scale, float v_scale,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr)
{
    int idx = blockIdx.x; // [0 .. n_kv_heads * kb)
    int kvh = idx / kb;
    int ki  = idx % kb;
    int t   = k0 + ki;

    const void* k_base = k_cache;
    const void* v_base = v_cache;
    int slot;
    if (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr) {
        int32_t phys_pg = d_page_table[t >> kGemma4KvPageShift];
        if (phys_pg < 0) {
            int64_t dst_off = static_cast<int64_t>(idx) * HD;
            for (int d = threadIdx.x; d < HD; d += blockDim.x) {
                k_out[dst_off + d] = __float2bfloat16(0.0f);
                v_out[dst_off + d] = __float2bfloat16(0.0f);
            }
            return;
        }
        k_base = d_k_page_ptrs[phys_pg];
        v_base = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : k_base;
        slot = t & kGemma4KvPageMask;
    } else {
        slot = is_sliding ? (t % cache_cap) : t;
    }

    int64_t src_off = (static_cast<int64_t>(slot) * n_kv_heads + kvh) * HD;
    int64_t dst_off = static_cast<int64_t>(idx) * HD;

    if constexpr (USE_FP8_KV) {
        const uint8_t* ku = static_cast<const uint8_t*>(k_base) + src_off;
        const uint8_t* vu = static_cast<const uint8_t*>(v_base) + src_off;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            k_out[dst_off + d] = __float2bfloat16(fp8_e4m3_to_f32(ku[d]) * k_scale);
            v_out[dst_off + d] = __float2bfloat16(fp8_e4m3_to_f32(vu[d]) * v_scale);
        }
    } else {
        const __nv_bfloat16* kb_ptr = static_cast<const __nv_bfloat16*>(k_base) + src_off;
        const __nv_bfloat16* vb_ptr = static_cast<const __nv_bfloat16*>(v_base) + src_off;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            k_out[dst_off + d] = kb_ptr[d];
            v_out[dst_off + d] = vb_ptr[d];
        }
    }
}

// Build per-token inclusive max key position for Gemma 4 use_bidirectional_attention == "vision".
// Contiguous runs of image_token_id attend bidirectionally within their own image block on
// sliding_attention layers; all other tokens remain strictly causal (pos_offset + i).
__global__ void build_vision_bidir_max_pos_kernel(
    const int32_t* __restrict__ d_tokens,
    int32_t*       __restrict__ d_bidir_max_pos,
    int B, int pos_offset, int image_token_id)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    if (d_tokens[i] != image_token_id) {
        d_bidir_max_pos[i] = pos_offset + i;
        return;
    }
    int end = i;
    while (end + 1 < B && d_tokens[end + 1] == image_token_id) {
        ++end;
    }
    d_bidir_max_pos[i] = pos_offset + end;
}

__global__ void fa_online_softmax_kernel(
    const float*   __restrict__ s_in,   // [n_q_heads * qb, kb]
    __nv_bfloat16* __restrict__ p_out,  // [n_q_heads * qb, kb]
    float*         __restrict__ o_acc,  // [n_q_heads * qb, HD]
    float*         __restrict__ m_buf,  // [n_q_heads * qb]
    float*         __restrict__ l_buf,  // [n_q_heads * qb]
    int pos_offset, int q0, int qb, int k0, int kb, int HD,
    int sliding_window, bool is_sliding,
    const int32_t* __restrict__ d_bidir_max_pos = nullptr)
{
    int row = blockIdx.x;
    int qi  = row % qb;
    int q_pos = pos_offset + q0 + qi;
    int q_start = (is_sliding && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
    int q_max = (is_sliding && d_bidir_max_pos != nullptr) ? d_bidir_max_pos[q0 + qi] : q_pos;

    const float*   s_row = s_in  + static_cast<int64_t>(row) * kb;
    __nv_bfloat16* p_row = p_out + static_cast<int64_t>(row) * kb;

    // 1) Local max over valid KV positions
    float local_max = -1e30f;
    for (int ki = threadIdx.x; ki < kb; ki += blockDim.x) {
        int t = k0 + ki;
        if (t >= q_start && t <= q_max) {
            local_max = fmaxf(local_max, s_row[ki]);
        }
    }
    local_max = warp_reduce_max(local_max);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();

    int nwarps = (blockDim.x + 31) >> 5;
    float tile_max = (threadIdx.x < nwarps) ? smem[threadIdx.x] : -1e30f;
    if (wid == 0) tile_max = warp_reduce_max(tile_max);
    if (threadIdx.x == 0) smem[0] = tile_max;
    __syncthreads();
    tile_max = smem[0];

    if (tile_max <= -1e29f) {
        for (int ki = threadIdx.x; ki < kb; ki += blockDim.x) {
            p_row[ki] = __float2bfloat16(0.0f);
        }
        return;
    }

    float m_old = m_buf[row];
    float l_old = l_buf[row];
    float m_new = fmaxf(m_old, tile_max);
    float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;

    // 2) Compute P = exp(s - m_new), write BF16, sum tile_sum
    float local_sum = 0.0f;
    for (int ki = threadIdx.x; ki < kb; ki += blockDim.x) {
        int t = k0 + ki;
        float p = 0.0f;
        if (t >= q_start && t <= q_max) {
            p = expf(s_row[ki] - m_new);
            local_sum += p;
        }
        p_row[ki] = __float2bfloat16(p);
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) smem[wid] = local_sum;
    __syncthreads();

    float tile_sum = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) tile_sum = warp_reduce_sum(tile_sum);
    if (threadIdx.x == 0) {
        m_buf[row] = m_new;
        l_buf[row] = l_old * alpha + tile_sum;
    }

    // 3) Rescale running O accumulator by alpha
    if (l_old > 0.0f && alpha != 1.0f) {
        float* o_row = o_acc + static_cast<int64_t>(row) * HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            o_row[d] *= alpha;
        }
    }
}

__global__ void fa_finalize_out_kernel(
    const float* __restrict__ o_acc,  // [n_kv_heads, gqa * qb, HD]
    const float* __restrict__ l_buf,  // [n_kv_heads * gqa * qb]
    float*       __restrict__ out,    // [B, n_q_heads, HD]
    int q0, int qb, int n_q_heads, int n_kv_heads, int HD)
{
    int row = blockIdx.x;
    int gqa = n_q_heads / n_kv_heads;
    int M_q = gqa * qb;
    int kvh = row / M_q;
    int rem = row % M_q;
    int g   = rem / qb;
    int qi  = rem % qb;
    int qh  = kvh * gqa + g;

    float inv_l = 1.0f / fmaxf(l_buf[row], 1e-12f);
    const float* src = o_acc + static_cast<int64_t>(row) * HD;
    float* dst = out + (static_cast<int64_t>(q0 + qi) * n_q_heads + qh) * HD;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        dst[d] = src[d] * inv_l;
    }
}


// ============================================================================
// APX Phase 1: Exact 2-Stage GPU Top-64 Reduction (kills B*262K D2H + CPU scan)
// ============================================================================
static constexpr int kTopKMax    = 64;
static constexpr int kTopKBlocks = 64;

// Gemma 4 generation_config.json suppress_tokens & channel delimiters
static constexpr int32_t kGemma4StartChannelTok = 100;    // <|channel>
static constexpr int32_t kGemma4EndChannelTok   = 101;    // <channel|>
static constexpr int32_t kGemma4SuppressTok0    = 258882; // <|eoi|>
static constexpr int32_t kGemma4SuppressTok1    = 258883; // <|eoa|>
static constexpr float   kNegInfLogit           = -1e30f;

// Sparse GPU repetition/presence/frequency penalty + suppress_tokens kernel.
// Modifies [B, vocab_size] logits in-place before GPU top-k or argmax so GPU
// top-k stays active with penalties (avoids B*262K D2H + CPU heap scan).
// When draft_ids != nullptr (B > 1 speculative verify), row b sees base counts
// plus draft_ids[0..b-1].
__global__ void apply_penalties_and_suppress_kernel(
    float*         __restrict__ logits,
    const int32_t* __restrict__ pen_ids,
    const int32_t* __restrict__ pen_cnts,
    int                         n_pen,
    const int32_t* __restrict__ draft_ids,
    int                         vocab_size,
    float                       rep,
    float                       pres,
    float                       freq,
    int32_t                     suppress0,
    int32_t                     suppress1)
{
    const int b   = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float* row = logits + static_cast<int64_t>(b) * vocab_size;

    const bool has_rep  = (rep != 1.0f && rep > 0.0f);
    const bool has_pres = (pres != 0.0f);
    const bool has_freq = (freq != 0.0f);

    if (tid == 0 && suppress0 >= 0 && suppress0 < vocab_size) {
        row[suppress0] = kNegInfLogit;
    }
    if (tid == 1 && suppress1 >= 0 && suppress1 < vocab_size) {
        row[suppress1] = kNegInfLogit;
    }

    if (!(has_rep || has_pres || has_freq)) return;

    if (tid < n_pen) {
        int32_t tok = pen_ids[tid];
        if (tok >= 0 && tok < vocab_size && tok != suppress0 && tok != suppress1) {
            int c = pen_cnts[tid];
            if (draft_ids != nullptr && b > 0) {
                for (int j = 0; j < b; ++j) {
                    if (draft_ids[j] == tok) c++;
                }
            }
            if (c > 0) {
                float l = row[tok];
                if (has_rep)  l = (l > 0.0f) ? (l / rep) : (l * rep);
                if (has_pres) l -= pres;
                if (has_freq) l -= freq * static_cast<float>(c);
                row[tok] = l;
            }
        }
    }

    if (draft_ids != nullptr && b > 0 && tid == 0) {
        for (int j = 0; j < b; ++j) {
            int32_t tok = draft_ids[j];
            if (tok < 0 || tok >= vocab_size || tok == suppress0 || tok == suppress1) continue;
            bool seen_prev = false;
            for (int p = 0; p < j; ++p) {
                if (draft_ids[p] == tok) { seen_prev = true; break; }
            }
            if (seen_prev) continue;
            bool in_base = false;
            for (int p = 0; p < n_pen; ++p) {
                if (pen_ids[p] == tok) { in_base = true; break; }
            }
            if (in_base) continue;
            int c = 1;
            for (int q = j + 1; q < b; ++q) {
                if (draft_ids[q] == tok) c++;
            }
            float l = row[tok];
            if (has_rep)  l = (l > 0.0f) ? (l / rep) : (l * rep);
            if (has_pres) l -= pres;
            if (has_freq) l -= freq * static_cast<float>(c);
            row[tok] = l;
        }
    }
}

__device__ __forceinline__ bool topk_better(float v1, int32_t i1, float v2, int32_t i2) {
    return (v1 > v2) || (v1 == v2 && i1 < i2);
}

// Grid: (kTopKBlocks, B), Block: 256
// Each block extracts the exact top-K from its contiguous slice of N logits.
__global__ void topk64_stage1_kernel(
    const float* __restrict__ logits,     // [B, N]
    float*       __restrict__ stage_vals, // [B, kTopKBlocks * K]
    int32_t*     __restrict__ stage_idxs, // [B, kTopKBlocks * K]
    int N, int K)
{
    const int b   = blockIdx.y;
    const int blk = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float* row = logits + static_cast<int64_t>(b) * N;
    const int slice_len = (N + kTopKBlocks - 1) / kTopKBlocks;
    const int start = blk * slice_len;
    const int end   = min(N, start + slice_len);

    // Up to 20 registers per thread handles N up to 64 * 256 * 20 = 327,680 (Gemma 4 vocab=262,144 -> 16/thread)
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

    const int64_t out_base = (static_cast<int64_t>(b) * kTopKBlocks + blk) * K;
    for (int k = 0; k < K; ++k) {
        float   bv = -1e30f;
        int32_t bi = 0x7fffffff;
        int     bslot = -1;
        for (int r = 0; r < count; ++r) {
            if (topk_better(rv[r], ri[r], bv, bi)) {
                bv = rv[r];
                bi = ri[r];
                bslot = r;
            }
        }
        // Warp reduction
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (topk_better(ov, oi, bv, bi)) {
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
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_down_sync(0xffffffffu, fv, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, fi, off);
                if (topk_better(ov, oi, fv, fi)) {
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
// Reduces kTopKBlocks * K (<= 4096) candidates to the exact sorted top-K per row.
__global__ void topk64_stage2_kernel(
    const float*   __restrict__ stage_vals, // [B, kTopKBlocks * K]
    const int32_t* __restrict__ stage_idxs, // [B, kTopKBlocks * K]
    float*         __restrict__ out_vals,   // [B, K]
    int32_t*       __restrict__ out_idxs,   // [B, K]
    int K)
{
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int M = kTopKBlocks * K; // <= 4096 -> <= 16 per thread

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
            if (topk_better(rv[r], ri[r], bv, bi)) {
                bv = rv[r];
                bi = ri[r];
                bslot = r;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_down_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (topk_better(ov, oi, bv, bi)) {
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
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_down_sync(0xffffffffu, fv, off);
                int32_t oi = __shfl_down_sync(0xffffffffu, fi, off);
                if (topk_better(ov, oi, fv, fi)) {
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


// ============================================================================
// APX Phase 2B: Blackwell Native NVFP4 (E2M1 + VEC16_UE4M3) Swizzle & Quant
// (nvfp4_sf_swizzle_idx defined above alongside NVFP4 GEMM kernels)
// ============================================================================

__device__ __forceinline__ uint8_t f32_to_e2m1_nib(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t code =
        (ax < 0.25f) ? 0u :
        (ax < 0.75f) ? 1u :
        (ax < 1.25f) ? 2u :
        (ax < 1.75f) ? 3u :
        (ax < 2.50f) ? 4u :
        (ax < 3.50f) ? 5u :
        (ax < 5.00f) ? 6u : 7u;
    return sign | code;
}

__global__ void swizzle_nvfp4_scales_kernel(
    const uint8_t* __restrict__ src_lin, // [Rows, K_blk]
    uint8_t* __restrict__ dst_swiz,      // [round_up(Rows,128), round_up(K_blk,4)]
    int Rows, int K_blk)
{
    int rows_pad = ((Rows + 127) >> 7) << 7;
    int num_k_tiles = (K_blk + 3) >> 2;
    int k_pad = num_k_tiles << 2;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(rows_pad) * k_pad;
    if (idx >= total) return;

    int r  = static_cast<int>(idx / k_pad);
    int kb = static_cast<int>(idx % k_pad);
    uint8_t v = (r < Rows && kb < K_blk) ? src_lin[static_cast<int64_t>(r) * K_blk + kb] : 0u;
    dst_swiz[nvfp4_sf_swizzle_idx(r, kb, num_k_tiles)] = v;
}

template <typename T>
__device__ __forceinline__ float load_as_f32(T v);
template <>
__device__ __forceinline__ float load_as_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__global__ void quantize_to_nvfp4_swiz_kernel(
    const T* __restrict__ X,             // [B, K]
    uint8_t* __restrict__ dst_fp4,       // [B, K/2]
    uint8_t* __restrict__ dst_scale_swiz,// [round_up(B,128), round_up(K/16,4)]
    int B, int K)
{
    int K_blk = K >> 4;
    int b_pad = ((B + 127) >> 7) << 7;
    int num_k_tiles = (K_blk + 3) >> 2;
    int k_pad = num_k_tiles << 2;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(b_pad) * k_pad;
    if (idx >= total) return;

    int r  = static_cast<int>(idx / k_pad);
    int kb = static_cast<int>(idx % k_pad);
    size_t swiz_off = nvfp4_sf_swizzle_idx(r, kb, num_k_tiles);

    if (r >= B || kb >= K_blk) {
        dst_scale_swiz[swiz_off] = 0u;
        return;
    }

    const T* row = X + static_cast<int64_t>(r) * K + (kb << 4);
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = load_as_f32<T>(row[j]);
        vals[j] = v;
        float av = fabsf(v);
        if (av > amax) amax = av;
    }

    float raw_sc = amax * (1.0f / 6.0f);
    if (raw_sc > 448.0f) raw_sc = 448.0f;
    uint8_t sc_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(raw_sc, __NV_SATFINITE, __NV_E4M3));
    float sc_q = fp8_e4m3_to_f32(sc_byte);
    float inv_sc = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
    dst_scale_swiz[swiz_off] = sc_byte;

    uint8_t* out_p = dst_fp4 + static_cast<int64_t>(r) * (K >> 1) + (kb << 3);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t lo = f32_to_e2m1_nib(vals[2 * j]     * inv_sc);
        uint8_t hi = f32_to_e2m1_nib(vals[2 * j + 1] * inv_sc);
        out_p[j] = static_cast<uint8_t>((hi << 4) | lo);
    }
}

inline void launch_swizzle_nvfp4_scales(
    const uint8_t* src_lin, uint8_t* dst_swiz, int Rows, int K_blk, cudaStream_t stream)
{
    int rows_pad = ((Rows + 127) >> 7) << 7;
    int k_pad = (((K_blk + 3) >> 2) << 2);
    int64_t total = static_cast<int64_t>(rows_pad) * k_pad;
    int blocks = static_cast<int>((total + 255) / 256);
    swizzle_nvfp4_scales_kernel<<<blocks, 256, 0, stream>>>(src_lin, dst_swiz, Rows, K_blk);
}

template <typename T>
inline void launch_quantize_to_nvfp4_swiz(
    const T* X, uint8_t* dst_fp4, uint8_t* dst_scale_swiz, int B, int K, cudaStream_t stream)
{
    int K_blk = K >> 4;
    int b_pad = ((B + 127) >> 7) << 7;
    int k_pad = (((K_blk + 3) >> 2) << 2);
    int64_t total = static_cast<int64_t>(b_pad) * k_pad;
    int blocks = static_cast<int>((total + 255) / 256);
    quantize_to_nvfp4_swiz_kernel<T><<<blocks, 256, 0, stream>>>(X, dst_fp4, dst_scale_swiz, B, K);
}


// ============================================================================
// APX Phase 2C: Blackwell Native FP8-E4M3 Dynamic Quant & Per-Channel Epilogue
// ============================================================================
__global__ void fp8_amax_reduce_kernel(
    const float* __restrict__ X,
    uint32_t* __restrict__ d_amax_u32,
    int64_t total)
{
    float local_max = 0.0f;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float v = fabsf(X[i]);
        if (v > local_max) local_max = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    }
    __shared__ float s_w[8];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) s_w[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_w[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        }
        if (lane == 0 && v > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(v));
        }
    }
}

__global__ void f32_to_fp8_quant_kernel(
    const float* __restrict__ X,
    uint8_t* __restrict__ dst_fp8,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_x_scale,
    int B, int B_pad, int K)
{
    float amax = __uint_as_float(*d_amax_u32);
    float sc = amax * (1.0f / 448.0f);
    if (sc < 1e-12f) sc = 1e-12f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_x_scale = sc;
    }
    float inv_sc = 1.0f / sc;

    int64_t total_pad = static_cast<int64_t>(B_pad) * K;
    int64_t total_val = static_cast<int64_t>(B) * K;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < total_pad;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        if (i < total_val) {
            dst_fp8[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(X[i] * inv_sc, __NV_SATFINITE, __NV_E4M3));
        } else {
            dst_fp8[i] = 0u;
        }
    }
}

__global__ void mul_col_bf16_scale_kernel(
    float* __restrict__ Y,
    const __nv_bfloat16* __restrict__ scale,
    int B, int N)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * N;
    if (idx >= total) return;
    int n = static_cast<int>(idx % N);
    Y[idx] *= __bfloat162float(scale[n]);
}

inline void launch_quantize_f32_to_fp8(
    const float* X, uint8_t* dst_fp8, uint32_t* d_amax_u32, float* d_x_scale,
    int B, int B_pad, int K, cudaStream_t stream)
{
    cudaMemsetAsync(d_amax_u32, 0, sizeof(uint32_t), stream);
    int64_t total = static_cast<int64_t>(B) * K;
    int blocks_r = static_cast<int>(std::min<int64_t>(256, (total + 255) / 256));
    fp8_amax_reduce_kernel<<<blocks_r, 256, 0, stream>>>(X, d_amax_u32, total);
    int64_t total_pad = static_cast<int64_t>(B_pad) * K;
    int blocks_q = static_cast<int>(std::min<int64_t>(1024, (total_pad + 255) / 256));
    f32_to_fp8_quant_kernel<<<blocks_q, 256, 0, stream>>>(X, dst_fp8, d_amax_u32, d_x_scale, B, B_pad, K);
}

inline void launch_mul_col_bf16_scale(
    float* Y, const __nv_bfloat16* scale, int B, int N, cudaStream_t stream)
{
    int64_t total = static_cast<int64_t>(B) * N;
    int blocks = static_cast<int>((total + 255) / 256);
    mul_col_bf16_scale_kernel<<<blocks, 256, 0, stream>>>(Y, scale, B, N);
}

} // namespace gemma4
