#pragma once

#include "glimmer_kernels.cuh"
#include "../gemma4/gemma4_format.hpp"
#include "../include/parallel_slab_loader.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <array>
#include <unordered_map>

#ifndef DFLASH2_CUDA_CHECK
#define DFLASH2_CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[dflash2] CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)
#endif
#include <vector>

namespace glimmer {

// ============================================================================
// DFlash-2 Helper Kernels (Qwen3-based 5L Block Diffusion + Dynamic Conv + Selector)
// ============================================================================

// Plain RMSNorm with BF16 weights (NO +1 offset)
__global__ void dflash2_rmsnorm_kernel(
    const float*         __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float*               __restrict__ y,
    int D, float eps)
{
    int row = blockIdx.x;
    const float* xr = x + static_cast<int64_t>(row) * D;
    float*       yr = y + static_cast<int64_t>(row) * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = glimmer_block_reduce_sum(sum_sq);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(sum_sq / static_cast<float>(D) + eps);
    __syncthreads();
    float inv = s_inv;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * inv * __bfloat162float(w[i]);
    }
}

inline void launch_dflash2_rmsnorm(
    const float* x, const __nv_bfloat16* w, float* y,
    int B, int D, float eps, cudaStream_t stream)
{
    dflash2_rmsnorm_kernel<<<B, 256, 0, stream>>>(x, w, y, D, eps);
}

// RMSNorm packing positions 1..(block_size-1) from each of S blocks into [S*(block_size-1), D]
__global__ void dflash2_rmsnorm_skip_anchor_kernel(
    const float*         __restrict__ x, // [S * block_size, D]
    const __nv_bfloat16* __restrict__ w, // [D]
    float*               __restrict__ y, // [S * n_draft, D]
    int block_size, int n_draft, int D, float eps)
{
    int out_row = blockIdx.x;
    int s = out_row / n_draft;
    int p = out_row % n_draft;
    int in_row = s * block_size + (p + 1);
    const float* xr = x + static_cast<int64_t>(in_row) * D;
    float*       yr = y + static_cast<int64_t>(out_row) * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = glimmer_block_reduce_sum(sum_sq);
    __shared__ float s_inv;
    if (threadIdx.x == 0) s_inv = rsqrtf(sum_sq / static_cast<float>(D) + eps);
    __syncthreads();
    float inv = s_inv;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yr[i] = xr[i] * inv * __bfloat162float(w[i]);
    }
}

inline void launch_dflash2_rmsnorm_skip_anchor(
    const float* x, const __nv_bfloat16* w, float* y,
    int S, int block_size, int n_draft, int D, float eps, cudaStream_t stream)
{
    dflash2_rmsnorm_skip_anchor_kernel<<<S * n_draft, 256, 0, stream>>>(x, w, y, block_size, n_draft, D, eps);
}

// Per-head RMSNorm (with BF16 weights [head_dim]) + split-half NeoX RoPE
__global__ void dflash2_head_rmsnorm_rope_kernel(
    float*               __restrict__ X, // [B, n_heads, head_dim]
    const __nv_bfloat16* __restrict__ w, // [head_dim]
    int B, int n_heads, int head_dim, int pos_start, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (b >= B || h >= n_heads) return;

    int half_d = head_dim >> 1; // 64
    int tid = threadIdx.x;
    if (tid >= half_d) return;

    float* xh = X + (static_cast<int64_t>(b) * n_heads + h) * head_dim;
    float x0 = xh[tid];
    float x1 = xh[tid + half_d];

    float sq = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + eps);

    x0 = x0 * inv_rms * __bfloat162float(w[tid]);
    x1 = x1 * inv_rms * __bfloat162float(w[tid + half_d]);

    int pos = pos_start + b;
    double inv_freq = pow(static_cast<double>(rope_theta), -static_cast<double>(2 * tid) / static_cast<double>(head_dim));
    double angle = static_cast<double>(pos) * inv_freq;
    double cd, sd;
    sincos(angle, &sd, &cd);
    float c = static_cast<float>(cd), s = static_cast<float>(sd);
    xh[tid]          = x0 * c - x1 * s;
    xh[tid + half_d] = x1 * c + x0 * s;
}

inline void launch_dflash2_head_rmsnorm_rope(
    float* X, const __nv_bfloat16* w,
    int B, int n_heads, int head_dim, int pos_start, float rope_theta, float eps, cudaStream_t stream)
{
    dim3 grid(n_heads, B);
    dim3 block(head_dim >> 1);
    dflash2_head_rmsnorm_rope_kernel<<<grid, block, 0, stream>>>(
        X, w, B, n_heads, head_dim, pos_start, rope_theta, eps);
}

// Batched Per-head RMSNorm + NeoX RoPE across S blocks of size block_size (positions from d_pos_Fs[b / block_size] + b % block_size)
__global__ void dflash2_head_rmsnorm_rope_batch_kernel(
    float*               __restrict__ X,        // [S * block_size, n_heads, head_dim]
    const __nv_bfloat16* __restrict__ w,        // [head_dim]
    const int*           __restrict__ d_pos_Fs, // [S]
    int total_B, int block_size, int n_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (b >= total_B || h >= n_heads) return;

    int half_d = head_dim >> 1;
    int tid = threadIdx.x;
    if (tid >= half_d) return;

    float* xh = X + (static_cast<int64_t>(b) * n_heads + h) * head_dim;
    float x0 = xh[tid];
    float x1 = xh[tid + half_d];

    float sq = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + eps);

    x0 = x0 * inv_rms * __bfloat162float(w[tid]);
    x1 = x1 * inv_rms * __bfloat162float(w[tid + half_d]);

    int s = b / block_size;
    int pos = d_pos_Fs[s] + (b - s * block_size);
    double inv_freq = pow(static_cast<double>(rope_theta), -static_cast<double>(2 * tid) / static_cast<double>(head_dim));
    double angle = static_cast<double>(pos) * inv_freq;
    double cd, sd;
    sincos(angle, &sd, &cd);
    float c = static_cast<float>(cd), sv = static_cast<float>(sd);
    xh[tid]          = x0 * c - x1 * sv;
    xh[tid + half_d] = x1 * c + x0 * sv;
}

inline void launch_dflash2_head_rmsnorm_rope_batch(
    float* X, const __nv_bfloat16* w, const int* d_pos_Fs,
    int total_B, int block_size, int n_heads, int head_dim, float rope_theta, float eps, cudaStream_t stream)
{
    dim3 grid(n_heads, total_B);
    dim3 block(head_dim >> 1);
    dflash2_head_rmsnorm_rope_batch_kernel<<<grid, block, 0, stream>>>(
        X, w, d_pos_Fs, total_B, block_size, n_heads, head_dim, rope_theta, eps);
}

// Write BF16 context K/V into ring buffer [ring_cap, 8, 128]
__global__ void dflash2_write_ctx_kv_kernel(
    const float*   __restrict__ K,
    const float*   __restrict__ V,
    __nv_bfloat16* __restrict__ K_cache,
    __nv_bfloat16* __restrict__ V_cache,
    int B, int kv_dim, int pos_start, int ring_cap)
{
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= kv_dim) return;
    int slot = (pos_start + b) % ring_cap;
    int64_t src = static_cast<int64_t>(b) * kv_dim + d;
    int64_t dst = static_cast<int64_t>(slot) * kv_dim + d;
    K_cache[dst] = __float2bfloat16_rn(K[src]);
    V_cache[dst] = __float2bfloat16_rn(V[src]);
}

inline void launch_dflash2_write_ctx_kv(
    const float* K, const float* V, __nv_bfloat16* K_cache, __nv_bfloat16* V_cache,
    int B, int kv_dim, int pos_start, int ring_cap, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((kv_dim + 255) / 256, B);
    dflash2_write_ctx_kv_kernel<<<grid, block, 0, stream>>>(K, V, K_cache, V_cache, B, kv_dim, pos_start, ring_cap);
}

// Grouped Dynamic Causal Conv within a single draft block of size B (<= 16)
// kernels layout: [B, 2, 2, num_groups] -> we pass side_idx (0=prepare, 1=finish)
// base_kernel layout: [2, 2, D] -> we pass side_idx
__global__ void dflash2_grouped_dynamic_conv_kernel(
    const float*         __restrict__ x,           // [B, D]
    const float*         __restrict__ kernels,     // [B, 2, 2, G]
    const __nv_bfloat16* __restrict__ base_kernel, // [2, 2, D]
    float*               __restrict__ y,           // [B, D]
    int B, int D, int group_size, int side_idx)
{
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= D) return;

    int num_groups = D / group_size;
    int g = d / group_size;
    int64_t k_off0 = ((static_cast<int64_t>(b) * 2 + side_idx) * 2 + 0) * num_groups + g;
    int64_t k_off1 = ((static_cast<int64_t>(b) * 2 + side_idx) * 2 + 1) * num_groups + g;
    int64_t b_off0 = (static_cast<int64_t>(side_idx) * 2 + 0) * D + d;
    int64_t b_off1 = (static_cast<int64_t>(side_idx) * 2 + 1) * D + d;

    float c0 = __bfloat162float(base_kernel[b_off0]) + kernels[k_off0];
    float acc = x[static_cast<int64_t>(b) * D + d] * c0;
    if ((b & 15) >= 1) {
        float c1 = __bfloat162float(base_kernel[b_off1]) + kernels[k_off1];
        acc += x[static_cast<int64_t>(b - 1) * D + d] * c1;
    }
    y[static_cast<int64_t>(b) * D + d] = acc;
}

inline void launch_dflash2_grouped_dynamic_conv(
    const float* x, const float* kernels, const __nv_bfloat16* base_kernel, float* y,
    int B, int D, int group_size, int side_idx, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((D + 255) / 256, B);
    dflash2_grouped_dynamic_conv_kernel<<<grid, block, 0, stream>>>(
        x, kernels, base_kernel, y, B, D, group_size, side_idx);
}

// Non-causal DFlash-2 Block Attention:
// Each query b in [0..B) attends to context [ctx_start..ctx_end) in K/V_cache (ring_cap)
// PLUS all B draft block keys/values [0..B) in K_blk/V_blk (non-causal!).
__global__ void dflash2_block_attention_kernel(
    const float*         __restrict__ Q_blk,    // [B, 32, 128]
    const float*         __restrict__ K_blk,    // [B, 8, 128]
    const float*         __restrict__ V_blk,    // [B, 8, 128]
    const __nv_bfloat16* __restrict__ K_cache,  // [ring_cap, 8, 128]
    const __nv_bfloat16* __restrict__ V_cache,  // [ring_cap, 8, 128]
    float*               __restrict__ Out,      // [B, 32, 128]
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_start, int ctx_end, int ring_cap, float attn_scale)
{
    constexpr int kWarps = 4;
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    if (b >= B || hq >= n_q_heads) return;

    int group_size = n_q_heads / n_kv_heads; // 4
    int hkv = hq / group_size;
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int d0 = lane_id * 4;

    const float* q_ptr = Q_blk + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim;
    float q0 = q_ptr[d0 + 0] * attn_scale;
    float q1 = q_ptr[d0 + 1] * attn_scale;
    float q2 = q_ptr[d0 + 2] * attn_scale;
    float q3 = q_ptr[d0 + 3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    int n_ctx = ctx_end - ctx_start;
    int total_kv = n_ctx + B;

    for (int idx = warp_id; idx < total_kv; idx += kWarps) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (idx < n_ctx) {
            int slot = (ctx_start + idx) % ring_cap;
            const __nv_bfloat16* kp = K_cache + (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;
            const __nv_bfloat16* vp = V_cache + (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;
            k0 = __bfloat162float(kp[0]); k1 = __bfloat162float(kp[1]);
            k2 = __bfloat162float(kp[2]); k3 = __bfloat162float(kp[3]);
            v0 = __bfloat162float(vp[0]); v1 = __bfloat162float(vp[1]);
            v2 = __bfloat162float(vp[2]); v3 = __bfloat162float(vp[3]);
        } else {
            int kb = idx - n_ctx;
            const float* kp = K_blk + (static_cast<int64_t>(kb) * n_kv_heads + hkv) * head_dim + d0;
            const float* vp = V_blk + (static_cast<int64_t>(kb) * n_kv_heads + hkv) * head_dim + d0;
            k0 = kp[0]; k1 = kp[1]; k2 = kp[2]; k3 = kp[3];
            v0 = vp[0]; v1 = vp[1]; v2 = vp[2]; v3 = vp[3];
        }

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

        float m_new = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float exp_cur = expf(dot - m_new);
        o0 = o0 * exp_old + exp_cur * v0;
        o1 = o1 * exp_old + exp_cur * v1;
        o2 = o2 * exp_old + exp_cur * v2;
        o3 = o3 * exp_old + exp_cur * v3;
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];
    if (lane_id == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    s_o[warp_id][d0 + 0] = o0; s_o[warp_id][d0 + 1] = o1;
    s_o[warp_id][d0 + 2] = o2; s_o[warp_id][d0 + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                fo0 += s_o[w][d0 + 0] * sc;
                fo1 += s_o[w][d0 + 1] * sc;
                fo2 += s_o[w][d0 + 2] * sc;
                fo3 += s_o[w][d0 + 3] * sc;
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* op = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        op[0] = fo0 * inv_l; op[1] = fo1 * inv_l; op[2] = fo2 * inv_l; op[3] = fo3 * inv_l;
    }
}

inline void launch_dflash2_block_attention(
    const float* Q_blk, const float* K_blk, const float* V_blk,
    const __nv_bfloat16* K_cache, const __nv_bfloat16* V_cache, float* Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int ctx_start, int ctx_end, int ring_cap, float attn_scale, cudaStream_t stream)
{
    dim3 grid(n_q_heads, B);
    dim3 block(128);
    dflash2_block_attention_kernel<<<grid, block, 0, stream>>>(
        Q_blk, K_blk, V_blk, K_cache, V_cache, Out, B, n_q_heads, n_kv_heads, head_dim,
        ctx_start, ctx_end, ring_cap, attn_scale);
}

// Batched non-causal DFlash-2 Block Attention across S independent slots (each block of size block_size)
__global__ void dflash2_block_attention_batch_kernel(
    const float*                 __restrict__ Q_blk,        // [S * block_size, 32, 128]
    const float*                 __restrict__ K_blk,        // [S * block_size, 8, 128]
    const float*                 __restrict__ V_blk,        // [S * block_size, 8, 128]
    const __nv_bfloat16* const*  __restrict__ K_caches,     // [S] -> [ring_cap, 8, 128]
    const __nv_bfloat16* const*  __restrict__ V_caches,     // [S] -> [ring_cap, 8, 128]
    const int*                   __restrict__ d_ctx_starts, // [S]
    const int*                   __restrict__ d_ctx_ends,   // [S]
    float*                       __restrict__ Out,          // [S * block_size, 32, 128]
    int S, int block_size, int n_q_heads, int n_kv_heads, int head_dim,
    int ring_cap, float attn_scale)
{
    constexpr int kWarps = 4;
    int hq = blockIdx.x;
    int b  = blockIdx.y; // 0 .. S*block_size - 1
    int total_B = S * block_size;
    if (b >= total_B || hq >= n_q_heads) return;

    int s = b / block_size;
    int blk_base = s * block_size;
    const __nv_bfloat16* K_cache = K_caches[s];
    const __nv_bfloat16* V_cache = V_caches[s];
    int ctx_start = d_ctx_starts[s];
    int ctx_end   = d_ctx_ends[s];

    int group_size = n_q_heads / n_kv_heads;
    int hkv = hq / group_size;
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int d0 = lane_id * 4;

    const float* q_ptr = Q_blk + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim;
    float q0 = q_ptr[d0 + 0] * attn_scale;
    float q1 = q_ptr[d0 + 1] * attn_scale;
    float q2 = q_ptr[d0 + 2] * attn_scale;
    float q3 = q_ptr[d0 + 3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    int n_ctx = ctx_end - ctx_start;
    if (n_ctx < 0) n_ctx = 0;
    int total_kv = n_ctx + block_size;

    for (int idx = warp_id; idx < total_kv; idx += kWarps) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (idx < n_ctx) {
            int slot = (ctx_start + idx) % ring_cap;
            const __nv_bfloat16* kp = K_cache + (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;
            const __nv_bfloat16* vp = V_cache + (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;
            k0 = __bfloat162float(kp[0]); k1 = __bfloat162float(kp[1]);
            k2 = __bfloat162float(kp[2]); k3 = __bfloat162float(kp[3]);
            v0 = __bfloat162float(vp[0]); v1 = __bfloat162float(vp[1]);
            v2 = __bfloat162float(vp[2]); v3 = __bfloat162float(vp[3]);
        } else {
            int kb = blk_base + (idx - n_ctx);
            const float* kp = K_blk + (static_cast<int64_t>(kb) * n_kv_heads + hkv) * head_dim + d0;
            const float* vp = V_blk + (static_cast<int64_t>(kb) * n_kv_heads + hkv) * head_dim + d0;
            k0 = kp[0]; k1 = kp[1]; k2 = kp[2]; k3 = kp[3];
            v0 = vp[0]; v1 = vp[1]; v2 = vp[2]; v3 = vp[3];
        }

        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

        float m_new = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float exp_cur = expf(dot - m_new);
        o0 = o0 * exp_old + exp_cur * v0;
        o1 = o1 * exp_old + exp_cur * v1;
        o2 = o2 * exp_old + exp_cur * v2;
        o3 = o3 * exp_old + exp_cur * v3;
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];
    if (lane_id == 0) { s_m[warp_id] = m_w; s_l[warp_id] = l_w; }
    s_o[warp_id][d0 + 0] = o0; s_o[warp_id][d0 + 1] = o1;
    s_o[warp_id][d0 + 2] = o2; s_o[warp_id][d0 + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        float l_all = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                fo0 += s_o[w][d0 + 0] * sc;
                fo1 += s_o[w][d0 + 1] * sc;
                fo2 += s_o[w][d0 + 2] * sc;
                fo3 += s_o[w][d0 + 3] * sc;
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float* op = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        op[0] = fo0 * inv_l; op[1] = fo1 * inv_l; op[2] = fo2 * inv_l; op[3] = fo3 * inv_l;
    }
}

inline void launch_dflash2_block_attention_batch(
    const float* Q_blk, const float* K_blk, const float* V_blk,
    const __nv_bfloat16* const* K_caches, const __nv_bfloat16* const* V_caches,
    const int* d_ctx_starts, const int* d_ctx_ends, float* Out,
    int S, int block_size, int n_q_heads, int n_kv_heads, int head_dim,
    int ring_cap, float attn_scale, cudaStream_t stream)
{
    dim3 grid(n_q_heads, S * block_size);
    dim3 block(128);
    dflash2_block_attention_batch_kernel<<<grid, block, 0, stream>>>(
        Q_blk, K_blk, V_blk, K_caches, V_caches, d_ctx_starts, d_ctx_ends, Out,
        S, block_size, n_q_heads, n_kv_heads, head_dim, ring_cap, attn_scale);
}


// Tensor Core FlashAttention for DFlash-2 (block_size=16, head_dim=128, GQA-4)
// Grid: (n_kv_heads=8, S, num_splits), Block: 128 threads (4 warps = 4 Q heads per KV head).
// Each warp owns all 16 block tokens for its Q head (exact M=16 BF16 MMA tile),
// sharing one cooperative load of K[16, 128] & V[16, 128] in shared memory (64x less HBM traffic).
template <bool kSplitKv>
__global__ void dflash2_tc_block_attention_kernel(
    const float*                 __restrict__ Q_blk,
    const float*                 __restrict__ K_blk,
    const float*                 __restrict__ V_blk,
    const __nv_bfloat16* const*  __restrict__ K_caches,
    const __nv_bfloat16* const*  __restrict__ V_caches,
    const int*                   __restrict__ d_ctx_starts,
    const int*                   __restrict__ d_ctx_ends,
    float*                       __restrict__ Out,
    float*                       __restrict__ PartO,
    float*                       __restrict__ PartM,
    float*                       __restrict__ PartL,
    int S, int n_q_heads, int n_kv_heads, int ring_cap, float attn_scale, int num_splits)
{
    const int hkv = blockIdx.x;
    const int s   = blockIdx.y;
    const int split_id = blockIdx.z;
    if (s >= S || hkv >= n_kv_heads) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int g       = lane >> 2;
    const int t4      = lane & 3;
    const int hq      = hkv * 4 + warp_id;

    const __nv_bfloat16* K_cache = K_caches[s];
    const __nv_bfloat16* V_cache = V_caches[s];
    const int ctx_start = d_ctx_starts[s];
    const int ctx_end   = d_ctx_ends[s];
    const int n_ctx     = max(0, ctx_end - ctx_start);
    const int total_kv  = n_ctx + 16;
    const int blk_base  = s * 16;

    const int num_tiles = (total_kv + 15) >> 4;
    const int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
    const int tile_start = split_id * tiles_per_split;
    const int tile_end   = min(num_tiles, tile_start + tiles_per_split);

    uint32_t q_frag[8][4];
    const int64_t r0_b = blk_base + g;
    const int64_t r1_b = blk_base + g + 8;
    const float* q0_ptr = Q_blk + (r0_b * n_q_heads + hq) * 128;
    const float* q1_ptr = Q_blk + (r1_b * n_q_heads + hq) * 128;
    #pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        int c0 = kc * 16 + t4 * 2;
        q_frag[kc][0] = glimmer_pack_bf16x2(q0_ptr[c0] * attn_scale,     q0_ptr[c0 + 1] * attn_scale);
        q_frag[kc][1] = glimmer_pack_bf16x2(q1_ptr[c0] * attn_scale,     q1_ptr[c0 + 1] * attn_scale);
        q_frag[kc][2] = glimmer_pack_bf16x2(q0_ptr[c0 + 8] * attn_scale, q0_ptr[c0 + 9] * attn_scale);
        q_frag[kc][3] = glimmer_pack_bf16x2(q1_ptr[c0 + 8] * attn_scale, q1_ptr[c0 + 9] * attn_scale);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nc = 0; nc < 16; ++nc) o_acc[nc][0] = o_acc[nc][1] = o_acc[nc][2] = o_acc[nc][3] = 0.0f;
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    __shared__ __nv_bfloat16 s_K[16][136];
    __shared__ __nv_bfloat16 s_V[16][136];

    for (int tile = tile_start; tile < tile_end; ++tile) {
        const int kv_base = tile << 4;
        const int tile_cnt = min(16, total_kv - kv_base);

        const int r = threadIdx.x >> 3;
        const int c = (threadIdx.x & 7) << 4;
        if (r < tile_cnt) {
            const int idx = kv_base + r;
            if (idx < n_ctx) {
                const int slot = (ctx_start + idx) % ring_cap;
                const int64_t off = (static_cast<int64_t>(slot) * n_kv_heads + hkv) * 128 + c;
                *reinterpret_cast<uint4*>(&s_K[r][c])     = *reinterpret_cast<const uint4*>(K_cache + off);
                *reinterpret_cast<uint4*>(&s_K[r][c + 8]) = *reinterpret_cast<const uint4*>(K_cache + off + 8);
                *reinterpret_cast<uint4*>(&s_V[r][c])     = *reinterpret_cast<const uint4*>(V_cache + off);
                *reinterpret_cast<uint4*>(&s_V[r][c + 8]) = *reinterpret_cast<const uint4*>(V_cache + off + 8);
            } else {
                const int kb = blk_base + (idx - n_ctx);
                const int64_t off = (static_cast<int64_t>(kb) * n_kv_heads + hkv) * 128 + c;
                #pragma unroll
                for (int j = 0; j < 16; j += 2) {
                    *reinterpret_cast<__nv_bfloat162*>(&s_K[r][c + j]) = __floats2bfloat162_rn(K_blk[off + j], K_blk[off + j + 1]);
                    *reinterpret_cast<__nv_bfloat162*>(&s_V[r][c + j]) = __floats2bfloat162_rn(V_blk[off + j], V_blk[off + j + 1]);
                }
            }
        }
        __syncthreads();

        float s_tile[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            s_tile[nt][0] = s_tile[nt][1] = s_tile[nt][2] = s_tile[nt][3] = 0.0f;
            const int k_row = nt * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                const int c0 = kc * 16 + t4 * 2;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][c0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[k_row][c0 + 8]);
                glimmer_mma_m16n8k16_bf16(
                    s_tile[nt][0], s_tile[nt][1], s_tile[nt][2], s_tile[nt][3],
                    q_frag[kc][0], q_frag[kc][1], q_frag[kc][2], q_frag[kc][3],
                    b0, b1,
                    s_tile[nt][0], s_tile[nt][1], s_tile[nt][2], s_tile[nt][3]);
            }
        }

        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const bool v0 = (nt * 8 + t4 * 2 < tile_cnt);
            const bool v1 = (nt * 8 + t4 * 2 + 1 < tile_cnt);
            if (!v0) { s_tile[nt][0] = -1e30f; s_tile[nt][2] = -1e30f; }
            if (!v1) { s_tile[nt][1] = -1e30f; s_tile[nt][3] = -1e30f; }
            rm0 = fmaxf(rm0, fmaxf(s_tile[nt][0], s_tile[nt][1]));
            rm1 = fmaxf(rm1, fmaxf(s_tile[nt][2], s_tile[nt][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));

        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        const float a0_sc = (l0 > 0.0f) ? __expf(m0 - m0_new) : 0.0f;
        const float a1_sc = (l1 > 0.0f) ? __expf(m1 - m1_new) : 0.0f;

        #pragma unroll
        for (int nc = 0; nc < 16; ++nc) {
            o_acc[nc][0] *= a0_sc; o_acc[nc][1] *= a0_sc;
            o_acc[nc][2] *= a1_sc; o_acc[nc][3] *= a1_sc;
        }

        float p00 = (s_tile[0][0] > -1e29f) ? __expf(s_tile[0][0] - m0_new) : 0.0f;
        float p01 = (s_tile[0][1] > -1e29f) ? __expf(s_tile[0][1] - m0_new) : 0.0f;
        float p10 = (s_tile[0][2] > -1e29f) ? __expf(s_tile[0][2] - m1_new) : 0.0f;
        float p11 = (s_tile[0][3] > -1e29f) ? __expf(s_tile[0][3] - m1_new) : 0.0f;
        float q00 = (s_tile[1][0] > -1e29f) ? __expf(s_tile[1][0] - m0_new) : 0.0f;
        float q01 = (s_tile[1][1] > -1e29f) ? __expf(s_tile[1][1] - m0_new) : 0.0f;
        float q10 = (s_tile[1][2] > -1e29f) ? __expf(s_tile[1][2] - m1_new) : 0.0f;
        float q11 = (s_tile[1][3] > -1e29f) ? __expf(s_tile[1][3] - m1_new) : 0.0f;
        float rl0 = p00 + p01 + q00 + q01;
        float rl1 = p10 + p11 + q10 + q11;
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
        rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
        rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
        l0 = l0 * a0_sc + rl0;
        l1 = l1 * a1_sc + rl1;
        m0 = m0_new;
        m1 = m1_new;

        uint32_t pa0 = glimmer_pack_bf16x2(p00, p01);
        uint32_t pa1 = glimmer_pack_bf16x2(p10, p11);
        uint32_t pa2 = glimmer_pack_bf16x2(q00, q01);
        uint32_t pa3 = glimmer_pack_bf16x2(q10, q11);

        const int vr0 = t4 * 2;
        const int vr1 = vr0 + 8;
        #pragma unroll
        for (int nc = 0; nc < 16; ++nc) {
            const int vc = nc * 8 + g;
            __nv_bfloat162 bv0 = __halves2bfloat162(s_V[vr0][vc], s_V[vr0 + 1][vc]);
            __nv_bfloat162 bv1 = __halves2bfloat162(s_V[vr1][vc], s_V[vr1 + 1][vc]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&bv0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&bv1);
            glimmer_mma_m16n8k16_bf16(
                o_acc[nc][0], o_acc[nc][1], o_acc[nc][2], o_acc[nc][3],
                pa0, pa1, pa2, pa3,
                b0, b1,
                o_acc[nc][0], o_acc[nc][1], o_acc[nc][2], o_acc[nc][3]);
        }
        __syncthreads();
    }

    if constexpr (!kSplitKv) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const int64_t r0_off = (r0_b * n_q_heads + hq) * 128;
        const int64_t r1_off = (r1_b * n_q_heads + hq) * 128;
        #pragma unroll
        for (int nc = 0; nc < 16; ++nc) {
            int c = nc * 8 + t4 * 2;
            Out[r0_off + c]     = o_acc[nc][0] * inv0;
            Out[r0_off + c + 1] = o_acc[nc][1] * inv0;
            Out[r1_off + c]     = o_acc[nc][2] * inv1;
            Out[r1_off + c + 1] = o_acc[nc][3] * inv1;
        }
    } else {
        const int64_t base0 = ((static_cast<int64_t>(split_id) * S + s) * 16 + g)     * n_q_heads + hq;
        const int64_t base1 = ((static_cast<int64_t>(split_id) * S + s) * 16 + g + 8) * n_q_heads + hq;
        if (t4 == 0) {
            PartM[base0] = m0; PartL[base0] = l0;
            PartM[base1] = m1; PartL[base1] = l1;
        }
        const int64_t r0_off = base0 * 128;
        const int64_t r1_off = base1 * 128;
        #pragma unroll
        for (int nc = 0; nc < 16; ++nc) {
            int c = nc * 8 + t4 * 2;
            PartO[r0_off + c]     = o_acc[nc][0];
            PartO[r0_off + c + 1] = o_acc[nc][1];
            PartO[r1_off + c]     = o_acc[nc][2];
            PartO[r1_off + c + 1] = o_acc[nc][3];
        }
    }
}

__global__ void dflash2_tc_splitkv_reduce_kernel(
    const float* __restrict__ PartO,
    const float* __restrict__ PartM,
    const float* __restrict__ PartL,
    float*       __restrict__ Out,
    int total_B, int n_q_heads, int num_splits)
{
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    int d  = threadIdx.x;
    if (b >= total_B || hq >= n_q_heads) return;
    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float m = PartM[(static_cast<int64_t>(s) * total_B + b) * n_q_heads + hq];
        if (m > m_max) m_max = m;
    }
    float l_sum = 0.0f, o_val = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        int64_t idx = (static_cast<int64_t>(s) * total_B + b) * n_q_heads + hq;
        float l = PartL[idx];
        if (l > 0.0f) {
            float w = __expf(PartM[idx] - m_max);
            l_sum += l * w;
            o_val += PartO[idx * 128 + d] * w;
        }
    }
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    Out[(static_cast<int64_t>(b) * n_q_heads + hq) * 128 + d] = o_val * inv_l;
}

inline void launch_dflash2_tc_block_attention_batch(
    const float* Q_blk, const float* K_blk, const float* V_blk,
    const __nv_bfloat16* const* K_caches, const __nv_bfloat16* const* V_caches,
    const int* d_ctx_starts, const int* d_ctx_ends,
    float* Out, float* PartO, float* PartM, float* PartL,
    int S, int n_q_heads, int n_kv_heads, int ring_cap, float attn_scale, cudaStream_t stream)
{
    int splits = (S <= 4) ? 8 : (S <= 8 ? 4 : 2);
    if (PartO != nullptr && S <= 16) {
        dim3 grid(n_kv_heads, S, splits);
        dflash2_tc_block_attention_kernel<true><<<grid, 128, 0, stream>>>(
            Q_blk, K_blk, V_blk, K_caches, V_caches, d_ctx_starts, d_ctx_ends,
            Out, PartO, PartM, PartL, S, n_q_heads, n_kv_heads, ring_cap, attn_scale, splits);
        dflash2_tc_splitkv_reduce_kernel<<<dim3(n_q_heads, S * 16), 128, 0, stream>>>(
            PartO, PartM, PartL, Out, S * 16, n_q_heads, splits);
    } else {
        dim3 grid(n_kv_heads, S, 1);
        dflash2_tc_block_attention_kernel<false><<<grid, 128, 0, stream>>>(
            Q_blk, K_blk, V_blk, K_caches, V_caches, d_ctx_starts, d_ctx_ends,
            Out, nullptr, nullptr, nullptr, S, n_q_heads, n_kv_heads, ring_cap, attn_scale, 1);
    }
}

// Residual add: a[i] += b[i]
__global__ void dflash2_add_inplace_kernel(float* __restrict__ a, const float* __restrict__ b, int64_t N) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < N) a[i] += b[i];
}

inline void launch_dflash2_add_inplace(float* a, const float* b, int64_t N, cudaStream_t stream) {
    dflash2_add_inplace_kernel<<<static_cast<int>((N + 255) / 256), 256, 0, stream>>>(a, b, N);
}

// Scatter-copy captured target hidden state [B, D] into [B, 5*D] at slot_idx in 0..4
__global__ void dflash2_capture_feat_kernel(
    const float* __restrict__ src, float* __restrict__ dst, int B, int D, int slot_idx)
{
    int b = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || d >= D) return;
    dst[static_cast<int64_t>(b) * (5 * D) + static_cast<int64_t>(slot_idx) * D + d] =
        src[static_cast<int64_t>(b) * D + d];
}

inline void launch_dflash2_capture_feat(
    const float* src, float* dst, int B, int D, int slot_idx, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((D + 255) / 256, B);
    dflash2_capture_feat_kernel<<<grid, block, 0, stream>>>(src, dst, B, D, slot_idx);
}

// Batched top-16 extraction per row on GPU: logits [M, V] -> top_ids [M, 16], top_vals [M, 16]
__global__ void dflash2_topk16_kernel(
    const float* __restrict__ logits, // [M, V]
    int32_t*     __restrict__ out_ids,  // [M, 16]
    float*       __restrict__ out_vals, // [M, 16]
    int M, int V)
{
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const float* lr = logits + static_cast<int64_t>(row) * V;

    // Single coalesced pass over V: each thread keeps local top-2
    float v0 = -1e30f, v1 = -1e30f;
    int32_t i0 = 0, i1 = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = lr[i];
        if (v > v0) { v1 = v0; i1 = i0; v0 = v; i0 = i; }
        else if (v > v1) { v1 = v; i1 = i; }
    }

    __shared__ float s_v[512];
    __shared__ int32_t s_i[512];
    s_v[tid] = v0; s_i[tid] = i0;
    s_v[tid + 256] = v1; s_i[tid + 256] = i1;
    __syncthreads();

    // Extract top-16 from 512 candidates in shared memory (trivial, <5us!)
    if (tid == 0) {
        for (int k = 0; k < 16; ++k) {
            int best_j = k;
            float best_v = s_v[k];
            for (int j = k + 1; j < 512; ++j) {
                if (s_v[j] > best_v) { best_v = s_v[j]; best_j = j; }
            }
            if (best_j != k) {
                float tv = s_v[k]; s_v[k] = s_v[best_j]; s_v[best_j] = tv;
                int32_t ti = s_i[k]; s_i[k] = s_i[best_j]; s_i[best_j] = ti;
            }
            out_ids[row * 16 + k]  = s_i[k];
            out_vals[row * 16 + k] = s_v[k];
        }
    }
}

inline void launch_dflash2_topk16(
    const float* logits, int32_t* out_ids, float* out_vals, int M, int V, cudaStream_t stream)
{
    dflash2_topk16_kernel<<<M, 256, 0, stream>>>(logits, out_ids, out_vals, M, V);
}

// Batched top-64 extraction per row on GPU: logits [M, V] -> top_ids [M, 64], top_vals [M, 64]
// Replaces multi-MB full-vocab D2H logit copies + CPU linear scans for default top_k<=64 sampling.
__global__ void glimmer_topk64_kernel(
    const float* __restrict__ logits,   // [M, V]
    int32_t*     __restrict__ out_ids,  // [M, 64]
    float*       __restrict__ out_vals, // [M, 64]
    int M, int V)
{
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const float* lr = logits + static_cast<int64_t>(row) * V;

    // Single coalesced pass over V: each thread keeps local top-2 (512 candidates across block)
    float v0 = -1e30f, v1 = -1e30f;
    int32_t i0 = 0, i1 = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = lr[i];
        if (v > v0) { v1 = v0; i1 = i0; v0 = v; i0 = i; }
        else if (v > v1) { v1 = v; i1 = i; }
    }

    __shared__ float s_v[512];
    __shared__ int32_t s_i[512];
    s_v[tid] = v0; s_i[tid] = i0;
    s_v[tid + 256] = v1; s_i[tid + 256] = i1;
    __syncthreads();

    // Warp-parallel top-64 extraction from 512 candidates in shared memory
    __shared__ float s_wval[8];
    __shared__ int32_t s_widx[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int k = 0; k < 64; ++k) {
        float bv = s_v[tid];
        int32_t bpos = tid;
        float bv2 = s_v[tid + 256];
        if (bv2 > bv) { bv = bv2; bpos = tid + 256; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, bv, off);
            int32_t op = __shfl_down_sync(0xffffffff, bpos, off);
            if (ov > bv) { bv = ov; bpos = op; }
        }
        if (lane == 0) {
            s_wval[wid] = bv;
            s_widx[wid] = bpos;
        }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_wval[lane] : -1e30f;
            int32_t wp = (lane < 8) ? s_widx[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, wv, off);
                int32_t op = __shfl_down_sync(0xffffffff, wp, off);
                if (ov > wv) { wv = ov; wp = op; }
            }
            if (lane == 0) {
                out_ids[row * 64 + k]  = s_i[wp];
                out_vals[row * 64 + k] = wv;
                s_v[wp] = -1e30f;
            }
        }
        __syncthreads();
    }
}

inline void launch_glimmer_topk64(
    const float* logits, int32_t* out_ids, float* out_vals, int M, int V, cudaStream_t stream)
{
    glimmer_topk64_kernel<<<M, 256, 0, stream>>>(logits, out_ids, out_vals, M, V);
}

// Sequential Markov Walk on GPU for 15 draft positions (1 block, 256 threads = rank 256!)
// proj_h: [15, 256] FP32 (hidden_projection(h_final[1..15]))
// pred_cb: [V, 256] BF16, succ_cb: [V, 256] BF16
// top_ids: [15, 16] i32, top_vals: [15, 16] f32
// out_draft_ids: [16] i32 (out_draft_ids[0] = anchor_tok, [1..15] = selected)
__global__ void dflash2_selector_walk_kernel(
    const float*         __restrict__ proj_h,        // [15, 256]
    const __nv_bfloat16* __restrict__ pred_cb,       // [V, 256]
    const __nv_bfloat16* __restrict__ succ_cb,       // [V, 256]
    const int32_t*       __restrict__ top_ids,       // [15, 16]
    const float*         __restrict__ top_vals,      // [15, 16]
    int32_t*             __restrict__ out_draft_ids, // [16]
    int32_t anchor_tok, int n_draft, int rank)
{
    int tid = threadIdx.x; // 0..255
    __shared__ int32_t s_prev;
    __shared__ float s_scores[16];
    if (tid == 0) {
        s_prev = anchor_tok;
        out_draft_ids[0] = anchor_tok;
    }
    __syncthreads();

    for (int p = 0; p < n_draft; ++p) {
        int32_t prev = s_prev;
        float ctx_r = (tid < rank)
            ? (__bfloat162float(pred_cb[static_cast<int64_t>(prev) * rank + tid]) * proj_h[p * rank + tid])
            : 0.0f;

        for (int c = 0; c < 16; ++c) {
            int32_t cid = top_ids[p * 16 + c];
            float prod = (tid < rank)
                ? (ctx_r * __bfloat162float(succ_cb[static_cast<int64_t>(cid) * rank + tid]))
                : 0.0f;
            float dot = glimmer_block_reduce_sum(prod);
            if (tid == 0) {
                s_scores[c] = top_vals[p * 16 + c] + dot;
            }
            __syncthreads();
        }
        if (tid == 0) {
            int best_c = 0;
            float best_s = s_scores[0];
            for (int c = 1; c < 16; ++c) {
                if (s_scores[c] > best_s) { best_s = s_scores[c]; best_c = c; }
            }
            int32_t chosen = top_ids[p * 16 + best_c];
            out_draft_ids[p + 1] = chosen;
            s_prev = chosen;
        }
        __syncthreads();
    }
}

inline void launch_dflash2_selector_walk(
    const float* proj_h, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* top_ids, const float* top_vals, int32_t* out_draft_ids,
    int32_t anchor_tok, int n_draft, int rank, cudaStream_t stream)
{
    dflash2_selector_walk_kernel<<<1, 256, 0, stream>>>(
        proj_h, pred_cb, succ_cb, top_ids, top_vals, out_draft_ids, anchor_tok, n_draft, rank);
}

__global__ void dflash2_selector_walk_batch_kernel(
    const float*         __restrict__ proj_h,        // [S * n_draft, rank]
    const __nv_bfloat16* __restrict__ pred_cb,       // [V, rank]
    const __nv_bfloat16* __restrict__ succ_cb,       // [V, rank]
    const int32_t*       __restrict__ top_ids,       // [S * n_draft, 16]
    const float*         __restrict__ top_vals,      // [S * n_draft, 16]
    const int32_t*       __restrict__ d_anchors,     // [S]
    int32_t*             __restrict__ out_draft_ids, // [S * (n_draft + 1)]
    int n_draft, int rank)
{
    int s = blockIdx.x;
    int tid = threadIdx.x;
    const float*   ph = proj_h   + static_cast<int64_t>(s) * n_draft * rank;
    const int32_t* ti = top_ids  + static_cast<int64_t>(s) * n_draft * 16;
    const float*   tv = top_vals + static_cast<int64_t>(s) * n_draft * 16;
    int32_t*       od = out_draft_ids + static_cast<int64_t>(s) * (n_draft + 1);

    __shared__ int32_t s_prev;
    __shared__ float s_scores[16];
    if (tid == 0) {
        int32_t anc = d_anchors[s];
        s_prev = anc;
        od[0] = anc;
    }
    __syncthreads();

    for (int p = 0; p < n_draft; ++p) {
        int32_t prev = s_prev;
        float ctx_r = (tid < rank)
            ? (__bfloat162float(pred_cb[static_cast<int64_t>(prev) * rank + tid]) * ph[p * rank + tid])
            : 0.0f;

        for (int c = 0; c < 16; ++c) {
            int32_t cid = ti[p * 16 + c];
            float prod = (tid < rank)
                ? (ctx_r * __bfloat162float(succ_cb[static_cast<int64_t>(cid) * rank + tid]))
                : 0.0f;
            float dot = glimmer_block_reduce_sum(prod);
            if (tid == 0) {
                s_scores[c] = tv[p * 16 + c] + dot;
            }
            __syncthreads();
        }
        if (tid == 0) {
            int best_c = 0;
            float best_s = s_scores[0];
            for (int c = 1; c < 16; ++c) {
                if (s_scores[c] > best_s) { best_s = s_scores[c]; best_c = c; }
            }
            int32_t chosen = ti[p * 16 + best_c];
            od[p + 1] = chosen;
            s_prev = chosen;
        }
        __syncthreads();
    }
}

inline void launch_dflash2_selector_walk_batch(
    const float* proj_h, const __nv_bfloat16* pred_cb, const __nv_bfloat16* succ_cb,
    const int32_t* top_ids, const float* top_vals, const int32_t* d_anchors,
    int32_t* out_draft_ids, int S, int n_draft, int rank, cudaStream_t stream)
{
    dflash2_selector_walk_batch_kernel<<<S, 256, 0, stream>>>(
        proj_h, pred_cb, succ_cb, top_ids, top_vals, d_anchors, out_draft_ids, n_draft, rank);
}

// ============================================================================
// DFlash-2 Assistant Model Container
// ============================================================================
struct DFlash2Nvfp4 {
    uint8_t* w_packed = nullptr;
    uint8_t* w_scale  = nullptr;
    float    scale2   = 1.0f;
    int      N        = 0;
    int      K        = 0;
    bool     swizzled = false;
};

struct DFlash2LayerWeights {
    __nv_bfloat16* input_ln     = nullptr;
    __nv_bfloat16* post_attn_ln = nullptr;
    __nv_bfloat16* q_norm       = nullptr;
    __nv_bfloat16* k_norm       = nullptr;

    __nv_bfloat16* attn_conv_base = nullptr; // [2, 2, D]
    __nv_bfloat16* attn_conv_proj = nullptr; // [1664, D]
    __nv_bfloat16* mlp_conv_base  = nullptr; // [2, 2, D]
    __nv_bfloat16* mlp_conv_proj  = nullptr; // [1664, D]

    DFlash2Nvfp4 q_proj, k_proj, v_proj, o_proj;
    DFlash2Nvfp4 mlp_gate, mlp_up, mlp_down;
    DFlash2Nvfp4 qkv_fused, kv_fused, mlp_gu_fused;
};

__global__ void dflash2_split_qkv_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int M, int q_dim, int kv_dim,
    float sq, float sk, float sv)
{
    const int tot = q_dim + 2 * kv_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(M) * tot;
    if (idx >= total) return;
    int m = static_cast<int>(idx / tot);
    int c = static_cast<int>(idx % tot);
    float val = qkv[idx];
    if (c < q_dim) {
        q[static_cast<int64_t>(m) * q_dim + c] = val * sq;
    } else if (c < q_dim + kv_dim) {
        k[static_cast<int64_t>(m) * kv_dim + (c - q_dim)] = val * sk;
    } else {
        v[static_cast<int64_t>(m) * kv_dim + (c - q_dim - kv_dim)] = val * sv;
    }
}

inline void launch_dflash2_split_qkv(
    const float* qkv, float* q, float* k, float* v,
    int M, int q_dim, int kv_dim,
    float sq, float sk, float sv, cudaStream_t stream)
{
    int64_t total = static_cast<int64_t>(M) * (q_dim + 2 * kv_dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    dflash2_split_qkv_kernel<<<blocks, threads, 0, stream>>>(
        qkv, q, k, v, M, q_dim, kv_dim, sq, sk, sv);
}

__global__ void dflash2_split_kv_kernel(
    const float* __restrict__ kv,
    float* __restrict__ k,
    float* __restrict__ v,
    int M, int kv_dim,
    float sk, float sv)
{
    const int tot = 2 * kv_dim;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(M) * tot;
    if (idx >= total) return;
    int m = static_cast<int>(idx / tot);
    int c = static_cast<int>(idx % tot);
    float val = kv[idx];
    if (c < kv_dim) {
        k[static_cast<int64_t>(m) * kv_dim + c] = val * sk;
    } else {
        v[static_cast<int64_t>(m) * kv_dim + (c - kv_dim)] = val * sv;
    }
}

inline void launch_dflash2_split_kv(
    const float* kv, float* k, float* v,
    int M, int kv_dim,
    float sk, float sv, cudaStream_t stream)
{
    int64_t total = static_cast<int64_t>(M) * (2 * kv_dim);
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    dflash2_split_kv_kernel<<<blocks, threads, 0, stream>>>(
        kv, k, v, M, kv_dim, sk, sv);
}


// Gather selected feature rows [total_C] from d_target_feats into contiguous [total_C, feat_dim]
__global__ void dflash2_gather_feats_kernel(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    const int*   __restrict__ src_rows,
    int total_C, int feat_dim)
{
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= total_C || col >= feat_dim) return;
    int srow = src_rows[row];
    dst[static_cast<int64_t>(row) * feat_dim + col] = src[static_cast<int64_t>(srow) * feat_dim + col];
}

inline void launch_dflash2_gather_feats(
    const float* src, float* dst, const int* src_rows, int total_C, int feat_dim, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((feat_dim + 255) / 256, total_C);
    dflash2_gather_feats_kernel<<<grid, block, 0, stream>>>(src, dst, src_rows, total_C, feat_dim);
}

// Per-token head RMSNorm + RoPE (uses explicit d_pos[b] per token)
__global__ void dflash2_head_rmsnorm_rope_per_tok_kernel(
    float*               __restrict__ X,
    const __nv_bfloat16* __restrict__ w,
    const int*           __restrict__ d_pos,
    int total_C, int n_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (b >= total_C || h >= n_heads) return;

    int half_d = head_dim >> 1;
    int tid = threadIdx.x;
    if (tid >= half_d) return;

    float* xh = X + (static_cast<int64_t>(b) * n_heads + h) * head_dim;
    float x0 = xh[tid];
    float x1 = xh[tid + half_d];

    float sq = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float total_sq = s_w[0] + (half_d > 32 ? s_w[1] : 0.0f);
    float inv = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);

    float n0 = x0 * inv * __bfloat162float(w[tid]);
    float n1 = x1 * inv * __bfloat162float(w[tid + half_d]);

    int pos = d_pos[b];
    float freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(head_dim));
    float ang = static_cast<float>(pos) * freq;
    float c, s;
    __sincosf(ang, &s, &c);
    xh[tid]          = n0 * c - n1 * s;
    xh[tid + half_d] = n1 * c + n0 * s;
}

inline void launch_dflash2_head_rmsnorm_rope_per_tok(
    float* X, const __nv_bfloat16* w, const int* d_pos,
    int total_C, int n_heads, int head_dim, float rope_theta, float eps, cudaStream_t stream)
{
    dim3 grid(n_heads, total_C);
    dim3 block(head_dim >> 1);
    dflash2_head_rmsnorm_rope_per_tok_kernel<<<grid, block, 0, stream>>>(
        X, w, d_pos, total_C, n_heads, head_dim, rope_theta, eps);
}

// Scatter-write materialized K/V tokens [total_C, kv_dim] into per-token slot ring caches
__global__ void dflash2_write_ctx_kv_batch_kernel(
    const float*           __restrict__ K,
    const float*           __restrict__ V,
    __nv_bfloat16* const*  __restrict__ K_dst_ptrs,
    __nv_bfloat16* const*  __restrict__ V_dst_ptrs,
    const int*             __restrict__ d_pos,
    int total_C, int kv_dim, int ring_cap)
{
    int b = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_C || col >= kv_dim) return;
    int ring_pos = d_pos[b] % ring_cap;
    int64_t src_idx = static_cast<int64_t>(b) * kv_dim + col;
    int64_t dst_idx = static_cast<int64_t>(ring_pos) * kv_dim + col;
    K_dst_ptrs[b][dst_idx] = __float2bfloat16(K[src_idx]);
    V_dst_ptrs[b][dst_idx] = __float2bfloat16(V[src_idx]);
}

inline void launch_dflash2_write_ctx_kv_batch(
    const float* K, const float* V,
    __nv_bfloat16* const* K_dst_ptrs, __nv_bfloat16* const* V_dst_ptrs,
    const int* d_pos, int total_C, int kv_dim, int ring_cap, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((kv_dim + 255) / 256, total_C);
    dflash2_write_ctx_kv_batch_kernel<<<grid, block, 0, stream>>>(
        K, V, K_dst_ptrs, V_dst_ptrs, d_pos, total_C, kv_dim, ring_cap);
}


// Guarded gather for CUDA-graphed materialize_context_batch (zeros padded rows >= *d_count)
__global__ void dflash2_gather_feats_guarded_kernel(
    const float* __restrict__ src,
    float*       __restrict__ dst,
    const int*   __restrict__ src_rows,
    const int*   __restrict__ d_count,
    int m_pad, int feat_dim)
{
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m_pad || col >= feat_dim) return;
    int cnt = *d_count;
    if (row < cnt) {
        int srow = src_rows[row];
        dst[static_cast<int64_t>(row) * feat_dim + col] = src[static_cast<int64_t>(srow) * feat_dim + col];
    } else {
        dst[static_cast<int64_t>(row) * feat_dim + col] = 0.0f;
    }
}

inline void launch_dflash2_gather_feats_guarded(
    const float* src, float* dst, const int* src_rows, const int* d_count, int m_pad, int feat_dim, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((feat_dim + 255) / 256, m_pad);
    dflash2_gather_feats_guarded_kernel<<<grid, block, 0, stream>>>(src, dst, src_rows, d_count, m_pad, feat_dim);
}

__global__ void dflash2_head_rmsnorm_rope_per_tok_guarded_kernel(
    float*               __restrict__ X,
    const __nv_bfloat16* __restrict__ w,
    const int*           __restrict__ d_pos,
    const int*           __restrict__ d_count,
    int m_pad, int n_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (b >= m_pad || b >= *d_count || h >= n_heads) return;

    int half_d = head_dim >> 1;
    int tid = threadIdx.x;
    if (tid >= half_d) return;

    float* xh = X + (static_cast<int64_t>(b) * n_heads + h) * head_dim;
    float x0 = xh[tid];
    float x1 = xh[tid + half_d];

    float sq = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    __shared__ float s_w[2];
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float total_sq = s_w[0] + (half_d > 32 ? s_w[1] : 0.0f);
    float inv = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);

    float n0 = x0 * inv * __bfloat162float(w[tid]);
    float n1 = x1 * inv * __bfloat162float(w[tid + half_d]);

    int pos = d_pos[b];
    float freq = powf(rope_theta, -2.0f * static_cast<float>(tid) / static_cast<float>(head_dim));
    float ang = static_cast<float>(pos) * freq;
    float c, s;
    __sincosf(ang, &s, &c);
    xh[tid]          = n0 * c - n1 * s;
    xh[tid + half_d] = n1 * c + n0 * s;
}

inline void launch_dflash2_head_rmsnorm_rope_per_tok_guarded(
    float* X, const __nv_bfloat16* w, const int* d_pos, const int* d_count,
    int m_pad, int n_heads, int head_dim, float rope_theta, float eps, cudaStream_t stream)
{
    dim3 grid(n_heads, m_pad);
    dim3 block(head_dim >> 1);
    dflash2_head_rmsnorm_rope_per_tok_guarded_kernel<<<grid, block, 0, stream>>>(
        X, w, d_pos, d_count, m_pad, n_heads, head_dim, rope_theta, eps);
}

__global__ void dflash2_write_ctx_kv_batch_guarded_kernel(
    const float*           __restrict__ K,
    const float*           __restrict__ V,
    __nv_bfloat16* const*  __restrict__ K_dst_ptrs,
    __nv_bfloat16* const*  __restrict__ V_dst_ptrs,
    const int*             __restrict__ d_pos,
    const int*             __restrict__ d_count,
    int m_pad, int kv_dim, int ring_cap)
{
    int b = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= m_pad || b >= *d_count || col >= kv_dim) return;
    int ring_pos = d_pos[b] % ring_cap;
    int64_t src_idx = static_cast<int64_t>(b) * kv_dim + col;
    int64_t dst_idx = static_cast<int64_t>(ring_pos) * kv_dim + col;
    K_dst_ptrs[b][dst_idx] = __float2bfloat16(K[src_idx]);
    V_dst_ptrs[b][dst_idx] = __float2bfloat16(V[src_idx]);
}

inline void launch_dflash2_write_ctx_kv_batch_guarded(
    const float* K, const float* V,
    __nv_bfloat16* const* K_dst_ptrs, __nv_bfloat16* const* V_dst_ptrs,
    const int* d_pos, const int* d_count, int m_pad, int kv_dim, int ring_cap, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((kv_dim + 255) / 256, m_pad);
    dflash2_write_ctx_kv_batch_guarded_kernel<<<grid, block, 0, stream>>>(
        K, V, K_dst_ptrs, V_dst_ptrs, d_pos, d_count, m_pad, kv_dim, ring_cap);
}

struct DFlash2Assistant {
    static constexpr int kNumLayers      = 5;
    static constexpr int kBlockSize      = 16;
    static constexpr int kMaskTokenId    = 201818;
    static constexpr int kD              = 6656;
    static constexpr int kI              = 19968;
    static constexpr int kQHeads         = 32;
    static constexpr int kKVHeads        = 8;
    static constexpr int kHeadDim        = 128;
    static constexpr int kQDim           = 4096;
    static constexpr int kKVDim          = 1024;
    static constexpr int kConvGroupSize  = 16;
    static constexpr int kConvProjOut    = 1664; // 2 * 2 * (6656/16)
    static constexpr int kSelectorRank   = 256;
    static constexpr int kRingCap        = 2048;
    static constexpr int kMaxDraftBatch  = 16;
    static constexpr int kMaxDraftTokens = kMaxDraftBatch * kBlockSize;
    static constexpr int kTargetLayers[5] = {1, 13, 25, 37, 49};

    bool loaded = false;
    int  ctx_frontier    = 0; // legacy slot-0 alias
    int  ctx_valid_start = 0; // legacy slot-0 alias

    // Per-slot lazy context KV ring buffers [num_slots][kNumLayers] -> [kRingCap, kKVDim] BF16
    std::vector<std::array<__nv_bfloat16*, kNumLayers>> slot_k_caches;
    std::vector<std::array<__nv_bfloat16*, kNumLayers>> slot_v_caches;
    std::vector<int>                                    slot_ctx_frontier;
    std::vector<int>                                    slot_ctx_valid_start;

    // Device parameter buffers for CUDA-graphed batched propose_block_batch
    int*            d_pos_Fs       = nullptr; // [kMaxDraftBatch]
    int*            d_ctx_starts   = nullptr; // [kMaxDraftBatch]
    int*            d_ctx_ends     = nullptr; // [kMaxDraftBatch]
    int32_t*        d_anchors      = nullptr; // [kMaxDraftBatch]
    __nv_bfloat16** d_k_cache_ptrs = nullptr; // [kNumLayers * kMaxDraftBatch]
    __nv_bfloat16** d_v_cache_ptrs = nullptr; // [kNumLayers * kMaxDraftBatch]

    // Device buffers for batched materialize_context_batch
    int             mat_cap_       = 0;
    float*          d_feat_pack    = nullptr; // [mat_cap_, 5 * kD]
    int*            d_mat_src_rows = nullptr; // [kMaxDraftTokens]
    int*            d_mat_pos      = nullptr; // [kMaxDraftTokens]
    __nv_bfloat16** d_mat_k_ptrs   = nullptr; // [kNumLayers * kMaxDraftTokens]
    __nv_bfloat16** d_mat_v_ptrs   = nullptr; // [kNumLayers * max_ctx_chunk]
    int*            d_mat_count    = nullptr; // [1]
    std::unordered_map<int, cudaGraphExec_t> mat_graphs;
    std::unordered_map<int, int>             mat_graph_state;
    std::unordered_map<int, cudaGraphExec_t> propose_graphs;

    DFlash2Nvfp4   fc;             // [6656, 33280]
    __nv_bfloat16* hidden_norm     = nullptr;
    __nv_bfloat16* final_norm      = nullptr;
    __nv_bfloat16* sel_hidden_proj = nullptr; // [256, 6656]
    __nv_bfloat16* sel_pred_cb     = nullptr; // [202048, 256]
    __nv_bfloat16* sel_succ_cb     = nullptr; // [202048, 256]
    DFlash2LayerWeights layers[kNumLayers];

    // Context KV cache per draft layer [kRingCap, 1024] BF16
    __nv_bfloat16* k_caches[kNumLayers] = {};
    __nv_bfloat16* v_caches[kNumLayers] = {};

    // Scratch buffers
    float*         d_target_feats = nullptr; // [256, 5 * 6656] (sized for chunk_cap=256)
    float*         d_ctx          = nullptr; // [256, 6656]
    float*         d_ctx_k        = nullptr; // [256, 1024]
    float*         d_ctx_v        = nullptr; // [256, 1024]

    int32_t*       d_blk_ids      = nullptr; // [16]
    float*         d_h            = nullptr; // [16, 6656]
    float*         d_h_ln         = nullptr; // [16, 6656]
    float*         d_h_prep       = nullptr; // [16, 6656]
    float*         d_conv_k       = nullptr; // [16, 1664]
    float*         d_q            = nullptr; // [16, 4096]
    float*         d_k            = nullptr; // [16, 1024]
    float*         d_v            = nullptr; // [16, 1024]
    float*         d_attn_out     = nullptr; // [16, 4096]
    float*         d_tc_part_o    = nullptr; // [512, kQDim] Split-KV scratch
    float*         d_tc_part_m    = nullptr; // [512, kQHeads]
    float*         d_tc_part_l    = nullptr; // [512, kQHeads]
    float*         d_sub_out      = nullptr; // [16, 6656]
    float*         d_sub_fin      = nullptr; // [16, 6656]
    float*         d_mlp_gate     = nullptr; // [kMaxDraftTokens, 19968]
    float*         d_mlp_up       = nullptr; // [kMaxDraftTokens, 19968]
    float*         d_qkv          = nullptr; // [kMaxDraftTokens, kQDim + 2*kKVDim]
    float*         d_ctx_kv       = nullptr; // [mat_cap, 2*kKVDim]
    float*         d_mlp_gu       = nullptr; // [kMaxDraftTokens, 2*kI]
    float*         d_proj_h       = nullptr; // [15, 256]
    int32_t*       d_top_ids      = nullptr; // [15, 16]
    float*         d_top_vals     = nullptr; // [15, 16]
    int32_t*       d_draft_out    = nullptr; // [16]
    __nv_bfloat16* d_bf16_x       = nullptr; // [16, 6656]

    std::vector<void*> gpu_allocs;

    ~DFlash2Assistant() {
        for (auto& kv : propose_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        propose_graphs.clear();
        for (auto& kv : mat_graphs) if (kv.second) cudaGraphExecDestroy(kv.second);
        mat_graphs.clear();
        for (size_t s = 0; s < slot_k_caches.size(); ++s) {
            for (int l = 0; l < kNumLayers; ++l) {
                if (slot_k_caches[s][l]) cudaFree(slot_k_caches[s][l]);
                if (slot_v_caches[s][l]) cudaFree(slot_v_caches[s][l]);
            }
        }
        for (void* p : gpu_allocs) if (p) cudaFree(p);
    }

    void init_slots(int num_slots) {
        if (!loaded || num_slots <= 0) return;
        for (size_t s = 0; s < slot_k_caches.size(); ++s) {
            for (int l = 0; l < kNumLayers; ++l) {
                if (slot_k_caches[s][l]) cudaFree(slot_k_caches[s][l]);
                if (slot_v_caches[s][l]) cudaFree(slot_v_caches[s][l]);
            }
        }
        slot_k_caches.assign(num_slots, std::array<__nv_bfloat16*, kNumLayers>{});
        slot_v_caches.assign(num_slots, std::array<__nv_bfloat16*, kNumLayers>{});
        slot_ctx_frontier.assign(num_slots, 0);
        slot_ctx_valid_start.assign(num_slots, 0);
        ensure_slot(0);
    }

    void ensure_slot(int slot) {
        if (!loaded || slot < 0) return;
        if (slot >= static_cast<int>(slot_k_caches.size())) {
            slot_k_caches.resize(slot + 1, std::array<__nv_bfloat16*, kNumLayers>{});
            slot_v_caches.resize(slot + 1, std::array<__nv_bfloat16*, kNumLayers>{});
            slot_ctx_frontier.resize(slot + 1, 0);
            slot_ctx_valid_start.resize(slot + 1, 0);
        }
        if (slot_k_caches[slot][0] != nullptr) return;
        size_t bytes = static_cast<size_t>(kRingCap) * kKVDim * sizeof(__nv_bfloat16);
        for (int l = 0; l < kNumLayers; ++l) {
            DFLASH2_CUDA_CHECK(cudaMalloc(&slot_k_caches[slot][l], bytes));
            DFLASH2_CUDA_CHECK(cudaMalloc(&slot_v_caches[slot][l], bytes));
        }
        if (slot == 0) {
            for (int l = 0; l < kNumLayers; ++l) {
                k_caches[l] = slot_k_caches[0][l];
                v_caches[l] = slot_v_caches[0][l];
            }
        }
    }

    void free_slot(int slot) {
        if (!loaded || slot < 0 || slot >= static_cast<int>(slot_k_caches.size())) return;
        for (int l = 0; l < kNumLayers; ++l) {
            if (slot_k_caches[slot][l]) { cudaFree(slot_k_caches[slot][l]); slot_k_caches[slot][l] = nullptr; }
            if (slot_v_caches[slot][l]) { cudaFree(slot_v_caches[slot][l]); slot_v_caches[slot][l] = nullptr; }
        }
        slot_ctx_frontier[slot] = 0;
        slot_ctx_valid_start[slot] = 0;
        if (slot == 0) {
            ctx_frontier = 0;
            ctx_valid_start = 0;
            for (int l = 0; l < kNumLayers; ++l) { k_caches[l] = nullptr; v_caches[l] = nullptr; }
        }
    }

    void reset_context_slot(int slot) {
        if (!loaded || slot < 0) return;
        ensure_slot(slot);
        slot_ctx_frontier[slot] = 0;
        slot_ctx_valid_start[slot] = 0;
        if (slot == 0) { ctx_frontier = 0; ctx_valid_start = 0; }
    }

    static int target_layer_slot(int layer_idx) {
        for (int s = 0; s < 5; ++s) if (kTargetLayers[s] == layer_idx) return s;
        return -1;
    }

    template <typename T>
    T* gpu_alloc(size_t n) {
        T* p = nullptr;
        cudaError_t e = cudaMalloc(&p, n * sizeof(T));
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[dflash2] cudaMalloc failed: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        gpu_allocs.push_back(p);
        return p;
    }

    uint8_t* d_weight_slab = nullptr;

    void* upload(const gemma4::G4MmapFile& f, const std::string& name) {
        auto tv = f.find(name);
        if (!tv.data) {
            std::fprintf(stderr, "[dflash2] Missing tensor: %s\n", name.c_str());
            std::exit(1);
        }
        if (d_weight_slab != nullptr) {
            return d_weight_slab + tv.rel_offset;
        }
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, tv.nbytes);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[dflash2] cudaMalloc(%s, %zu) failed: %s\n",
                         name.c_str(), tv.nbytes, cudaGetErrorString(e));
            std::exit(1);
        }
        e = cudaMemcpy(p, tv.data, tv.nbytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            cudaFree(p);
            std::fprintf(stderr, "[dflash2] cudaMemcpy(%s, %zu) failed: %s\n",
                         name.c_str(), tv.nbytes, cudaGetErrorString(e));
            std::exit(1);
        }
        gpu_allocs.push_back(p);
        return p;
    }

    DFlash2Nvfp4 load_nvfp4(const gemma4::G4MmapFile& f, const std::string& prefix, int N, int K) {
        DFlash2Nvfp4 w;
        w.N = N; w.K = K;
        w.w_packed = static_cast<uint8_t*>(upload(f, prefix + ".weight"));
        w.w_scale  = static_cast<uint8_t*>(upload(f, prefix + ".weight_scale"));
        auto tv = f.find(prefix + ".weight_scale_2");
        if (tv.data && tv.nbytes >= 4) std::memcpy(&w.scale2, tv.data, 4);
        return w;
    }

    void load(const std::string& path, int chunk_cap, BlackwellFp4Lt* fp4_lt, cudaStream_t stream) {
        gemma4::G4MmapFile f;
        std::string err;
        if (!f.open_file(path, &err)) {
            std::fprintf(stderr, "[dflash2] %s\n", err.c_str());
            std::exit(1);
        }
        std::fprintf(stderr, "[dflash2] Loading %s (%u tensors, %.2f GiB)...\n",
                     path.c_str(), f.header().n_tensors,
                     static_cast<double>(f.file_size()) / (1024.0 * 1024.0 * 1024.0));

        const uint64_t payload_sz = f.payload_size();
        if (payload_sz > 0) {
            DFLASH2_CUDA_CHECK(cudaMalloc(&d_weight_slab, payload_sz));
            gpu_allocs.push_back(d_weight_slab);
            if (!zako_io::stream_file_to_gpu(f.fd(), f.header().data_start, payload_sz,
                                             d_weight_slab, "dflash2")) {
                std::exit(1);
            }
        }
        fc              = load_nvfp4(f, "fc", kD, 5 * kD);
        hidden_norm     = static_cast<__nv_bfloat16*>(upload(f, "hidden_norm.weight"));
        final_norm      = static_cast<__nv_bfloat16*>(upload(f, "norm.weight"));
        sel_hidden_proj = static_cast<__nv_bfloat16*>(upload(f, "candidate_selector.hidden_projection.weight"));
        sel_pred_cb     = static_cast<__nv_bfloat16*>(upload(f, "candidate_selector.predecessor_codebook"));
        sel_succ_cb     = static_cast<__nv_bfloat16*>(upload(f, "candidate_selector.successor_codebook"));

        for (int l = 0; l < kNumLayers; ++l) {
            std::string p = "layers." + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.input_ln       = static_cast<__nv_bfloat16*>(upload(f, p + "input_layernorm.weight"));
            lw.post_attn_ln   = static_cast<__nv_bfloat16*>(upload(f, p + "post_attention_layernorm.weight"));
            lw.q_norm         = static_cast<__nv_bfloat16*>(upload(f, p + "self_attn.q_norm.weight"));
            lw.k_norm         = static_cast<__nv_bfloat16*>(upload(f, p + "self_attn.k_norm.weight"));
            lw.attn_conv_base = static_cast<__nv_bfloat16*>(upload(f, p + "attention_conv.base_kernel"));
            lw.attn_conv_proj = static_cast<__nv_bfloat16*>(upload(f, p + "attention_conv.kernel_projection.weight"));
            lw.mlp_conv_base  = static_cast<__nv_bfloat16*>(upload(f, p + "mlp_conv.base_kernel"));
            lw.mlp_conv_proj  = static_cast<__nv_bfloat16*>(upload(f, p + "mlp_conv.kernel_projection.weight"));

            lw.q_proj   = load_nvfp4(f, p + "self_attn.q_proj", kQDim,  kD);
            lw.k_proj   = load_nvfp4(f, p + "self_attn.k_proj", kKVDim, kD);
            lw.v_proj   = load_nvfp4(f, p + "self_attn.v_proj", kKVDim, kD);
            lw.o_proj   = load_nvfp4(f, p + "self_attn.o_proj", kD,     kQDim);
            lw.mlp_gate = load_nvfp4(f, p + "mlp.gate_proj",    kI,     kD);
            lw.mlp_up   = load_nvfp4(f, p + "mlp.up_proj",      kI,     kD);
            lw.mlp_down = load_nvfp4(f, p + "mlp.down_proj",    kD,     kI);


        }

        d_target_feats = gpu_alloc<float>(static_cast<size_t>(std::max(chunk_cap, kMaxDraftTokens)) * 5 * kD);
        d_ctx          = gpu_alloc<float>(static_cast<size_t>(std::max(chunk_cap, kMaxDraftTokens)) * kD);
        d_ctx_k        = gpu_alloc<float>(static_cast<size_t>(std::max(chunk_cap, kMaxDraftTokens)) * kKVDim);
        d_ctx_v        = gpu_alloc<float>(static_cast<size_t>(std::max(chunk_cap, kMaxDraftTokens)) * kKVDim);

        d_blk_ids      = gpu_alloc<int32_t>(kMaxDraftTokens);
        d_h            = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kD);
        d_h_ln         = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kD);
        d_h_prep       = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kD);
        d_conv_k       = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kConvProjOut);
        d_q            = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kQDim);
        d_k            = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kKVDim);
        d_v            = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kKVDim);
        d_attn_out     = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kQDim);
        d_tc_part_o    = gpu_alloc<float>(static_cast<size_t>(512) * kQDim);
        d_tc_part_m    = gpu_alloc<float>(static_cast<size_t>(512) * kQHeads);
        d_tc_part_l    = gpu_alloc<float>(static_cast<size_t>(512) * kQHeads);
        d_sub_out      = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kD);
        d_sub_fin      = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kD);
        d_mlp_gate     = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kI);
        d_mlp_up       = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * kI);
        d_proj_h       = gpu_alloc<float>(static_cast<size_t>(kMaxDraftBatch * (kBlockSize - 1)) * kSelectorRank);
        d_top_ids      = gpu_alloc<int32_t>(static_cast<size_t>(kMaxDraftBatch * (kBlockSize - 1)) * 16);
        d_top_vals     = gpu_alloc<float>(static_cast<size_t>(kMaxDraftBatch * (kBlockSize - 1)) * 16);
        d_draft_out    = gpu_alloc<int32_t>(kMaxDraftTokens);
        d_bf16_x       = gpu_alloc<__nv_bfloat16>(static_cast<size_t>(kMaxDraftTokens) * kD);

        d_pos_Fs       = gpu_alloc<int>(kMaxDraftBatch);
        d_ctx_starts   = gpu_alloc<int>(kMaxDraftBatch);
        d_ctx_ends     = gpu_alloc<int>(kMaxDraftBatch);
        d_anchors      = gpu_alloc<int32_t>(kMaxDraftBatch);
        d_k_cache_ptrs = gpu_alloc<__nv_bfloat16*>(kNumLayers * kMaxDraftBatch);
        d_v_cache_ptrs = gpu_alloc<__nv_bfloat16*>(kNumLayers * kMaxDraftBatch);
        int mat_cap    = std::max(chunk_cap, kMaxDraftTokens);
        mat_cap_       = mat_cap;
        d_feat_pack    = gpu_alloc<float>(static_cast<size_t>(mat_cap) * 5 * kD);
        d_mat_src_rows = gpu_alloc<int>(mat_cap);
        d_mat_pos      = gpu_alloc<int>(mat_cap);
        d_mat_k_ptrs   = gpu_alloc<__nv_bfloat16*>(kNumLayers * mat_cap);
        d_mat_v_ptrs   = gpu_alloc<__nv_bfloat16*>(kNumLayers * mat_cap);
        d_mat_count    = gpu_alloc<int>(1);

        if (fp4_lt && fp4_lt->ready) {
            size_t free_vram = 0, total_vram = 0;
            bool enable_fuse = (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess &&
                                free_vram > (4ULL << 30) &&
                                BlackwellFp4Lt::can_swizzle_inplace(kQDim + 2 * kKVDim, kD) &&
                                BlackwellFp4Lt::can_swizzle_inplace(2 * kKVDim, kD) &&
                                BlackwellFp4Lt::can_swizzle_inplace(2 * kI, kD));
            if (const char* ef = std::getenv("ZAKO_GLIMMER_FUSE_PROJ"); ef && ef[0] == '0') {
                enable_fuse = false;
            }
            if (enable_fuse) {
                d_qkv    = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * (kQDim + 2 * kKVDim));
                d_ctx_kv = gpu_alloc<float>(static_cast<size_t>(mat_cap) * (2 * kKVDim));
                d_mlp_gu = gpu_alloc<float>(static_cast<size_t>(kMaxDraftTokens) * (2 * kI));
                auto concat_df2 = [&](const std::vector<const DFlash2Nvfp4*>& parts) -> DFlash2Nvfp4 {
                    DFlash2Nvfp4 out{};
                    out.K = parts[0]->K;
                    out.scale2 = 1.0f;
                    for (const auto* p : parts) out.N += p->N;
                    size_t w_bytes = static_cast<size_t>(out.N) * (out.K >> 1);
                    size_t s_bytes = static_cast<size_t>(out.N) * (out.K >> 4);
                    out.w_packed = gpu_alloc<uint8_t>(w_bytes);
                    out.w_scale  = gpu_alloc<uint8_t>(s_bytes);
                    size_t w_off = 0, s_off = 0;
                    for (const auto* p : parts) {
                        size_t pw = static_cast<size_t>(p->N) * (p->K >> 1);
                        size_t ps = static_cast<size_t>(p->N) * (p->K >> 4);
                        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(out.w_packed + w_off, p->w_packed, pw, cudaMemcpyDeviceToDevice, stream));
                        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(out.w_scale  + s_off, p->w_scale,  ps, cudaMemcpyDeviceToDevice, stream));
                        w_off += pw;
                        s_off += ps;
                    }
                    return out;
                };
                for (int l = 0; l < kNumLayers; ++l) {
                    auto& lw = layers[l];
                    lw.qkv_fused    = concat_df2({&lw.q_proj, &lw.k_proj, &lw.v_proj});
                    lw.kv_fused     = concat_df2({&lw.k_proj, &lw.v_proj});
                    lw.mlp_gu_fused = concat_df2({&lw.mlp_gate, &lw.mlp_up});
                }
            }
            auto swiz = [&](DFlash2Nvfp4& w) {
                if (w.w_packed && BlackwellFp4Lt::can_swizzle_inplace(w.N, w.K)) {
                    fp4_lt->swizzle_inplace(w.w_scale, w.N, w.K, stream);
                    w.swizzled = true;
                }
            };
            swiz(fc);
            for (int l = 0; l < kNumLayers; ++l) {
                swiz(layers[l].q_proj); swiz(layers[l].k_proj); swiz(layers[l].v_proj); swiz(layers[l].o_proj);
                swiz(layers[l].mlp_gate); swiz(layers[l].mlp_up); swiz(layers[l].mlp_down);
                swiz(layers[l].qkv_fused); swiz(layers[l].kv_fused); swiz(layers[l].mlp_gu_fused);
            }
            cudaStreamSynchronize(stream);
        }
        loaded = true;
        ctx_frontier = 0;
        ctx_valid_start = 0;
        init_slots(1);
        std::fprintf(stderr, "[dflash2] Assistant ready (5L, block=%d, mask=%d, rank=%d, max_batch=%d)\n",
                     kBlockSize, kMaskTokenId, kSelectorRank, kMaxDraftBatch);
    }

    void reset_context() { reset_context_slot(0); }

    void advance_slot_frontier(int slot, int pos_start, int count) {
        if (slot_ctx_frontier[slot] == 0) {
            slot_ctx_valid_start[slot] = pos_start;
        }
        int next_frontier = pos_start + count;
        slot_ctx_frontier[slot] = next_frontier;
        int ring_min = std::max(0, next_frontier - kRingCap);
        if (slot_ctx_valid_start[slot] < ring_min) {
            slot_ctx_valid_start[slot] = ring_min;
        }
        if (slot == 0) {
            ctx_frontier    = slot_ctx_frontier[0];
            ctx_valid_start = slot_ctx_valid_start[0];
        }
    }

    static void linear_bf16(
        cublasHandle_t cublas, cudaStream_t stream,
        const float* X, const __nv_bfloat16* W_bf16, __nv_bfloat16* x_bf16_buf,
        float* Y, int M, int N, int K)
    {
        gemma4::launch_f32_to_bf16(X, x_bf16_buf, static_cast<int64_t>(M) * K, stream);
        float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            W_bf16, CUDA_R_16BF, K,
            x_bf16_buf, CUDA_R_16BF, K,
            &beta,
            Y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }

    // Materialize `count` newly committed target positions starting at `pos_start`
    // from d_target_feats[feat_row_offset .. feat_row_offset+count, 5*D] into slot's draft KV ring.
    void materialize_context_slot(
        int slot, int count, int pos_start, cudaStream_t stream,
        BlackwellFp4Lt* fp4_lt = nullptr, int feat_row_offset = 0)
    {
        if (!loaded || count <= 0) return;
        ensure_slot(slot);
        auto ctx_lin = [&](const float* X, const DFlash2Nvfp4& w, float* Y, bool reuse_x = false) {
            if (count >= 2 && fp4_lt) {
                int m_pad = (count + 15) & ~15;
                if (fp4_lt->gemm(X, w.w_packed, w.w_scale, w.swizzled, Y, count, m_pad, w.N, w.K, w.scale2, stream, reuse_x)) return;
            }
            gemma4::launch_gemm_nvfp4(
                X, w.w_packed, w.w_scale, Y,
                count, w.N, w.K, w.scale2, 1.0f, false, stream, w.swizzled);
        };
        const float* feat_src = d_target_feats + static_cast<size_t>(feat_row_offset) * (5 * kD);
        // 1. fc: [count, 33280] -> [count, 6656]
        ctx_lin(feat_src, fc, d_ctx, false);
        // 2. hidden_norm
        launch_dflash2_rmsnorm(d_ctx, hidden_norm, d_ctx, count, kD, 1e-5f, stream);
        // 3. Per-layer K/V context projections + RoPE on K
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& lw = layers[l];
            if (count >= 2 && lw.kv_fused.w_packed != nullptr && d_ctx_kv != nullptr) {
                ctx_lin(d_ctx, lw.kv_fused, d_ctx_kv, false);
                launch_dflash2_split_kv(d_ctx_kv, d_ctx_k, d_ctx_v, count, kKVDim, lw.k_proj.scale2, lw.v_proj.scale2, stream);
            } else {
                ctx_lin(d_ctx, lw.k_proj, d_ctx_k, false);
                ctx_lin(d_ctx, lw.v_proj, d_ctx_v, true);
            }
            launch_dflash2_head_rmsnorm_rope(
                d_ctx_k, lw.k_norm, count, kKVHeads, kHeadDim, pos_start, 500000.0f, 1e-5f, stream);
            launch_dflash2_write_ctx_kv(
                d_ctx_k, d_ctx_v, slot_k_caches[slot][l], slot_v_caches[slot][l], count, kKVDim, pos_start, kRingCap, stream);
        }
        advance_slot_frontier(slot, pos_start, count);
    }

    void materialize_context_batch(
        int S, const int* h_slots, const int* h_counts, const int* h_pos_starts, const int* h_feat_offsets,
        cudaStream_t stream, BlackwellFp4Lt* fp4_lt = nullptr)
    {
        if (!loaded || S <= 0) return;
        if (S == 1) {
            materialize_context_slot(h_slots[0], h_counts[0], h_pos_starts[0], stream, fp4_lt, h_feat_offsets[0]);
            return;
        }
        int total_C = 0;
        for (int s = 0; s < S; ++s) {
            if (h_counts[s] > 0) total_C += h_counts[s];
        }
        if (total_C <= 0) return;
        if (total_C > mat_cap_) {
            std::fprintf(stderr, "[dflash2] materialize_context_batch: total_C=%d exceeds mat_cap=%d; falling back per-slot\n",
                         total_C, mat_cap_);
            for (int s = 0; s < S; ++s) {
                if (h_counts[s] > 0) {
                    materialize_context_slot(h_slots[s], h_counts[s], h_pos_starts[s], stream, fp4_lt, h_feat_offsets[s]);
                }
            }
            return;
        }

        std::vector<int> h_src_rows(total_C);
        std::vector<int> h_pos(total_C);
        std::vector<__nv_bfloat16*> h_kp(static_cast<size_t>(kNumLayers) * total_C);
        std::vector<__nv_bfloat16*> h_vp(static_cast<size_t>(kNumLayers) * total_C);

        int cursor = 0;
        bool contiguous_from_zero = true;
        for (int s = 0; s < S; ++s) {
            int sid = h_slots[s];
            int cnt = h_counts[s];
            if (cnt <= 0) continue;
            ensure_slot(sid);
            for (int j = 0; j < cnt; ++j) {
                int srow = h_feat_offsets[s] + j;
                if (srow != cursor) contiguous_from_zero = false;
                h_src_rows[cursor] = srow;
                h_pos[cursor]      = h_pos_starts[s] + j;
                cursor++;
            }
            advance_slot_frontier(sid, h_pos_starts[s], cnt);
        }
        // CUDA-graphed bucketed fast path for decode-sized batches (total_C <= 64, m_pad in {16, 32, 48, 64})
        if (total_C <= 64 && fp4_lt && fp4_lt->ready) {
            const int m_pad = (total_C + 15) & ~15;
            std::vector<__nv_bfloat16*> h_kp_pad(static_cast<size_t>(kNumLayers) * m_pad, nullptr);
            std::vector<__nv_bfloat16*> h_vp_pad(static_cast<size_t>(kNumLayers) * m_pad, nullptr);
            for (int l = 0; l < kNumLayers; ++l) {
                int idx = 0;
                for (int s = 0; s < S; ++s) {
                    int sid = h_slots[s];
                    int cnt = h_counts[s];
                    for (int j = 0; j < cnt; ++j) {
                        h_kp_pad[l * m_pad + idx] = slot_k_caches[sid][l];
                        h_vp_pad[l * m_pad + idx] = slot_v_caches[sid][l];
                        idx++;
                    }
                }
            }
            DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_mat_count, &total_C, sizeof(int), cudaMemcpyHostToDevice, stream));
            DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_mat_src_rows, h_src_rows.data(), total_C * sizeof(int), cudaMemcpyHostToDevice, stream));
            DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_mat_pos, h_pos.data(), total_C * sizeof(int), cudaMemcpyHostToDevice, stream));
            DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_mat_k_ptrs, h_kp_pad.data(), kNumLayers * m_pad * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_mat_v_ptrs, h_vp_pad.data(), kNumLayers * m_pad * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));

            auto mgit = mat_graphs.find(m_pad);
            if (mgit != mat_graphs.end()) {
                DFLASH2_CUDA_CHECK(cudaGraphLaunch(mgit->second, stream));
                return;
            }

            auto run_mat_body = [&]() {
                launch_dflash2_gather_feats_guarded(d_target_feats, d_feat_pack, d_mat_src_rows, d_mat_count, m_pad, 5 * kD, stream);
                auto ctx_lin_pad = [&](const float* X, const DFlash2Nvfp4& w, float* Y, bool reuse_x = false) {
                    if (fp4_lt->gemm(X, w.w_packed, w.w_scale, w.swizzled, Y, m_pad, m_pad, w.N, w.K, w.scale2, stream, reuse_x)) return;
                    gemma4::launch_gemm_nvfp4(X, w.w_packed, w.w_scale, Y, m_pad, w.N, w.K, w.scale2, 1.0f, false, stream, w.swizzled);
                };
                ctx_lin_pad(d_feat_pack, fc, d_ctx, false);
                launch_dflash2_rmsnorm(d_ctx, hidden_norm, d_ctx, m_pad, kD, 1e-5f, stream);
                for (int l = 0; l < kNumLayers; ++l) {
                    const auto& lw = layers[l];
                    if (lw.kv_fused.w_packed != nullptr && d_ctx_kv != nullptr) {
                        ctx_lin_pad(d_ctx, lw.kv_fused, d_ctx_kv, false);
                        launch_dflash2_split_kv(d_ctx_kv, d_ctx_k, d_ctx_v, m_pad, kKVDim, lw.k_proj.scale2, lw.v_proj.scale2, stream);
                    } else {
                        ctx_lin_pad(d_ctx, lw.k_proj, d_ctx_k, false);
                        ctx_lin_pad(d_ctx, lw.v_proj, d_ctx_v, true);
                    }
                    launch_dflash2_head_rmsnorm_rope_per_tok_guarded(
                        d_ctx_k, lw.k_norm, d_mat_pos, d_mat_count, m_pad, kKVHeads, kHeadDim, 500000.0f, 1e-5f, stream);
                    launch_dflash2_write_ctx_kv_batch_guarded(
                        d_ctx_k, d_ctx_v, d_mat_k_ptrs + l * m_pad, d_mat_v_ptrs + l * m_pad,
                        d_mat_pos, d_mat_count, m_pad, kKVDim, kRingCap, stream);
                }
            };

            int& mst = mat_graph_state[m_pad];
            if (mst == 0) {
                run_mat_body();
                mst = 1;
                return;
            }
            if (mst == 1) {
                DFLASH2_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                    run_mat_body();
                    cudaGraph_t graph = nullptr;
                    cudaError_t ce = cudaStreamEndCapture(stream, &graph);
                    if (ce == cudaSuccess && graph != nullptr) {
                        cudaGraphExec_t exec = nullptr;
                        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                            mat_graphs.emplace(m_pad, exec);
                            mst = 2;
                            cudaGraphDestroy(graph);
                            DFLASH2_CUDA_CHECK(cudaGraphLaunch(exec, stream));
                            return;
                        }
                        cudaGraphDestroy(graph);
                    }
                }
                mst = -1;
                cudaGetLastError();
            }
            run_mat_body();
            return;
        }

        for (int l = 0; l < kNumLayers; ++l) {
            int idx = 0;
            for (int s = 0; s < S; ++s) {
                int sid = h_slots[s];
                int cnt = h_counts[s];
                for (int j = 0; j < cnt; ++j) {
                    h_kp[l * total_C + idx] = slot_k_caches[sid][l];
                    h_vp[l * total_C + idx] = slot_v_caches[sid][l];
                    idx++;
                }
            }
        }

        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_mat_pos, h_pos.data(), total_C * sizeof(int), cudaMemcpyHostToDevice, stream));
        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_mat_k_ptrs, h_kp.data(), kNumLayers * total_C * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_mat_v_ptrs, h_vp.data(), kNumLayers * total_C * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));

        const float* feat_in = d_target_feats;
        if (!contiguous_from_zero) {
            DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_mat_src_rows, h_src_rows.data(), total_C * sizeof(int), cudaMemcpyHostToDevice, stream));
            launch_dflash2_gather_feats(d_target_feats, d_feat_pack, d_mat_src_rows, total_C, 5 * kD, stream);
            feat_in = d_feat_pack;
        }

        auto ctx_lin = [&](const float* X, const DFlash2Nvfp4& w, float* Y, bool reuse_x = false) {
            if (total_C >= 2 && fp4_lt) {
                int m_pad = (total_C + 15) & ~15;
                if (fp4_lt->gemm(X, w.w_packed, w.w_scale, w.swizzled, Y, total_C, m_pad, w.N, w.K, w.scale2, stream, reuse_x)) return;
            }
            gemma4::launch_gemm_nvfp4(
                X, w.w_packed, w.w_scale, Y,
                total_C, w.N, w.K, w.scale2, 1.0f, false, stream, w.swizzled);
        };

        ctx_lin(feat_in, fc, d_ctx, false);
        launch_dflash2_rmsnorm(d_ctx, hidden_norm, d_ctx, total_C, kD, 1e-5f, stream);
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& lw = layers[l];
            if (total_C >= 2 && lw.kv_fused.w_packed != nullptr && d_ctx_kv != nullptr) {
                ctx_lin(d_ctx, lw.kv_fused, d_ctx_kv, false);
                launch_dflash2_split_kv(d_ctx_kv, d_ctx_k, d_ctx_v, total_C, kKVDim, lw.k_proj.scale2, lw.v_proj.scale2, stream);
            } else {
                ctx_lin(d_ctx, lw.k_proj, d_ctx_k, false);
                ctx_lin(d_ctx, lw.v_proj, d_ctx_v, true);
            }
            launch_dflash2_head_rmsnorm_rope_per_tok(
                d_ctx_k, lw.k_norm, d_mat_pos, total_C, kKVHeads, kHeadDim, 500000.0f, 1e-5f, stream);
            launch_dflash2_write_ctx_kv_batch(
                d_ctx_k, d_ctx_v, d_mat_k_ptrs + l * total_C, d_mat_v_ptrs + l * total_C,
                d_mat_pos, total_C, kKVDim, kRingCap, stream);
        }
    }

    void materialize_context(int count, int pos_start, cudaStream_t stream, BlackwellFp4Lt* fp4_lt = nullptr) {
        materialize_context_slot(0, count, pos_start, stream, fp4_lt, 0);
    }

    // Batched + CUDA-graphed DFlash-2 proposal across S active slots (1 <= S <= kMaxDraftBatch).
    // Outputs h_blocks_out[S * kBlockSize] with [anchor_s, draft_1..draft_15] per slot.
    void propose_block_batch(
        int S, const int* h_slots, const int32_t* h_anchors, const int* h_pos_Fs,
        int32_t* h_blocks_out,
        const uint8_t* target_emb_w, const uint8_t* target_emb_s, float target_emb_s2,
        const uint8_t* target_lm_w,  const uint8_t* target_lm_s,  float target_lm_s2,
        float target_out_mult, float target_softcap, int vocab_size,
        float* target_d_logits, cublasHandle_t cublas, BlackwellFp4Lt* fp4_lt, cudaStream_t stream,
        const uint8_t* target_lm_s_swiz = nullptr, int verify_k = kBlockSize)
    {
        if (S <= 0 || S > kMaxDraftBatch) return;
        if (verify_k < 2) verify_k = 2;
        if (verify_k > kBlockSize) verify_k = kBlockSize;
        const int total_B     = S * kBlockSize;
        const int out_B       = S * verify_k;
        const int n_draft_per = verify_k - 1;
        const int total_pred  = S * n_draft_per;

        int32_t h_in[kMaxDraftTokens];
        int h_ctx_starts[kMaxDraftBatch];
        int h_ctx_ends[kMaxDraftBatch];
        __nv_bfloat16* h_k_ptrs[kNumLayers * kMaxDraftBatch];
        __nv_bfloat16* h_v_ptrs[kNumLayers * kMaxDraftBatch];

        for (int s = 0; s < S; ++s) {
            int sid = h_slots[s];
            ensure_slot(sid);
            h_in[s * kBlockSize] = h_anchors[s];
            for (int i = 1; i < kBlockSize; ++i) h_in[s * kBlockSize + i] = kMaskTokenId;
            int ce = slot_ctx_frontier[sid];
            int cs = std::max(slot_ctx_valid_start[sid], ce - (kRingCap - kBlockSize));
            h_ctx_starts[s] = cs;
            h_ctx_ends[s]   = ce;
            for (int l = 0; l < kNumLayers; ++l) {
                h_k_ptrs[l * S + s] = slot_k_caches[sid][l];
                h_v_ptrs[l * S + s] = slot_v_caches[sid][l];
            }
        }

        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_blk_ids, h_in, total_B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_pos_Fs, h_pos_Fs, S * sizeof(int), cudaMemcpyHostToDevice, stream));
        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_ctx_starts, h_ctx_starts, S * sizeof(int), cudaMemcpyHostToDevice, stream));
        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_ctx_ends, h_ctx_ends, S * sizeof(int), cudaMemcpyHostToDevice, stream));
        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_anchors, h_anchors, S * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_k_cache_ptrs, h_k_ptrs, kNumLayers * S * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(d_v_cache_ptrs, h_v_ptrs, kNumLayers * S * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));

        const int gkey = (S << 5) | verify_k;
        auto git = propose_graphs.find(gkey);
        if (git != propose_graphs.end()) {
            DFLASH2_CUDA_CHECK(cudaGraphLaunch(git->second, stream));
            DFLASH2_CUDA_CHECK(cudaMemcpyAsync(h_blocks_out, d_draft_out, out_B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            DFLASH2_CUDA_CHECK(cudaStreamSynchronize(stream));
            return;
        }

        float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
        auto draft_lin = [&](const float* X, const DFlash2Nvfp4& w, float* Y, int M, bool reuse_x = false) {
            int m_pad = (M + 15) & ~15;
            if (fp4_lt && fp4_lt->gemm(X, w.w_packed, w.w_scale, w.swizzled, Y, M, m_pad, w.N, w.K, w.scale2, stream, reuse_x)) return;
            launch_glimmer_gemm_nvfp4_m16(X, w.w_packed, w.w_scale, Y, M, w.N, w.K, w.scale2, stream);
        };

        auto run_body = [&]() {
            launch_glimmer_embed_nvfp4(
                d_blk_ids, target_emb_w, target_emb_s, d_h, total_B, kD, vocab_size, target_emb_s2, stream);
            launch_glimmer_centered_rmsnorm(d_h, nullptr, d_h, total_B, kD, 1e-5f, stream, 0.0f);

            for (int l = 0; l < kNumLayers; ++l) {
                const auto& lw = layers[l];

                launch_dflash2_rmsnorm(d_h, lw.input_ln, d_h_ln, total_B, kD, 1e-5f, stream);
                linear_bf16(cublas, stream, d_h_ln, lw.attn_conv_proj, d_bf16_x, d_conv_k, total_B, kConvProjOut, kD);
                launch_dflash2_grouped_dynamic_conv(
                    d_h_ln, d_conv_k, lw.attn_conv_base, d_h_prep, total_B, kD, kConvGroupSize, 0, stream);

                if (total_B >= 2 && lw.qkv_fused.w_packed != nullptr && d_qkv != nullptr) {
                    draft_lin(d_h_prep, lw.qkv_fused, d_qkv, total_B, false);
                    launch_dflash2_split_qkv(
                        d_qkv, d_q, d_k, d_v, total_B, kQDim, kKVDim,
                        lw.q_proj.scale2, lw.k_proj.scale2, lw.v_proj.scale2, stream);
                } else {
                    draft_lin(d_h_prep, lw.q_proj, d_q, total_B, false);
                    draft_lin(d_h_prep, lw.k_proj, d_k, total_B, true);
                    draft_lin(d_h_prep, lw.v_proj, d_v, total_B, true);
                }

                launch_dflash2_head_rmsnorm_rope_batch(d_q, lw.q_norm, d_pos_Fs, total_B, kBlockSize, kQHeads,  kHeadDim, 500000.0f, 1e-5f, stream);
                launch_dflash2_head_rmsnorm_rope_batch(d_k, lw.k_norm, d_pos_Fs, total_B, kBlockSize, kKVHeads, kHeadDim, 500000.0f, 1e-5f, stream);

                launch_dflash2_tc_block_attention_batch(
                    d_q, d_k, d_v, d_k_cache_ptrs + l * S, d_v_cache_ptrs + l * S,
                    d_ctx_starts, d_ctx_ends, d_attn_out, d_tc_part_o, d_tc_part_m, d_tc_part_l,
                    S, kQHeads, kKVHeads, kRingCap, attn_scale, stream);

                draft_lin(d_attn_out, lw.o_proj, d_sub_out, total_B);
                launch_dflash2_grouped_dynamic_conv(
                    d_sub_out, d_conv_k, lw.attn_conv_base, d_sub_fin, total_B, kD, kConvGroupSize, 1, stream);
                launch_dflash2_add_inplace(d_h, d_sub_fin, static_cast<int64_t>(total_B) * kD, stream);

                launch_dflash2_rmsnorm(d_h, lw.post_attn_ln, d_h_ln, total_B, kD, 1e-5f, stream);
                linear_bf16(cublas, stream, d_h_ln, lw.mlp_conv_proj, d_bf16_x, d_conv_k, total_B, kConvProjOut, kD);
                launch_dflash2_grouped_dynamic_conv(
                    d_h_ln, d_conv_k, lw.mlp_conv_base, d_h_prep, total_B, kD, kConvGroupSize, 0, stream);

                if (total_B >= 2 && lw.mlp_gu_fused.w_packed != nullptr && d_mlp_gu != nullptr) {
                    draft_lin(d_h_prep, lw.mlp_gu_fused, d_mlp_gu, total_B, false);
                    launch_glimmer_swiglu_fused(d_mlp_gu, d_mlp_gate, total_B, kI, lw.mlp_gate.scale2, lw.mlp_up.scale2, stream);
                } else {
                    draft_lin(d_h_prep, lw.mlp_gate, d_mlp_gate, total_B, false);
                    draft_lin(d_h_prep, lw.mlp_up, d_mlp_up, total_B, true);
                    launch_glimmer_swiglu(d_mlp_gate, d_mlp_up, d_mlp_gate, static_cast<int64_t>(total_B) * kI, stream);
                }
                draft_lin(d_mlp_gate, lw.mlp_down, d_sub_out, total_B);
                launch_dflash2_grouped_dynamic_conv(
                    d_sub_out, d_conv_k, lw.mlp_conv_base, d_sub_fin, total_B, kD, kConvGroupSize, 1, stream);
                launch_dflash2_add_inplace(d_h, d_sub_fin, static_cast<int64_t>(total_B) * kD, stream);
            }

            launch_dflash2_rmsnorm_skip_anchor(d_h, final_norm, d_h_ln, S, kBlockSize, n_draft_per, kD, 1e-5f, stream);

            const uint8_t* lm_sc = target_lm_s_swiz ? target_lm_s_swiz : target_lm_s;
            bool lm_swiz = (target_lm_s_swiz != nullptr);
            int pred_pad = (total_pred + 15) & ~15;
            if (!(fp4_lt && fp4_lt->gemm(d_h_ln, target_lm_w, lm_sc, lm_swiz, target_d_logits, total_pred, pred_pad, vocab_size, kD, target_lm_s2, stream))) {
                launch_glimmer_gemm_nvfp4_m16(d_h_ln, target_lm_w, target_lm_s, target_d_logits, total_pred, vocab_size, kD, target_lm_s2, stream);
            }
            launch_glimmer_logit_softcap(
                target_d_logits, static_cast<int64_t>(total_pred) * vocab_size, target_out_mult, target_softcap, stream);

            launch_dflash2_topk16(target_d_logits, d_top_ids, d_top_vals, total_pred, vocab_size, stream);
            linear_bf16(cublas, stream, d_h_ln, sel_hidden_proj, d_bf16_x, d_proj_h, total_pred, kSelectorRank, kD);
            launch_dflash2_selector_walk_batch(
                d_proj_h, sel_pred_cb, sel_succ_cb, d_top_ids, d_top_vals, d_anchors, d_draft_out,
                S, n_draft_per, kSelectorRank, stream);
        };

        run_body();
        DFLASH2_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            run_body();
            if (cudaStreamEndCapture(stream, &graph) == cudaSuccess && graph != nullptr) {
                cudaGraphExec_t exec = nullptr;
                if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess && exec != nullptr) {
                    propose_graphs.emplace(gkey, exec);
                }
                cudaGraphDestroy(graph);
            } else {
                if (graph) cudaGraphDestroy(graph);
                cudaGetLastError();
            }
        } else {
            cudaGetLastError();
        }

        DFLASH2_CUDA_CHECK(cudaMemcpyAsync(h_blocks_out, d_draft_out, out_B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        DFLASH2_CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void propose_block(
        int32_t anchor_tok, int pos_F, int32_t* h_block_out,
        const uint8_t* target_emb_w, const uint8_t* target_emb_s, float target_emb_s2,
        const uint8_t* target_lm_w,  const uint8_t* target_lm_s,  float target_lm_s2,
        float target_out_mult, float target_softcap, int vocab_size,
        float* target_d_logits, cublasHandle_t cublas, BlackwellFp4Lt* fp4_lt, cudaStream_t stream,
        const uint8_t* target_lm_s_swiz = nullptr)
    {
        int slot0 = 0;
        propose_block_batch(
            1, &slot0, &anchor_tok, &pos_F, h_block_out,
            target_emb_w, target_emb_s, target_emb_s2,
            target_lm_w, target_lm_s, target_lm_s2,
            target_out_mult, target_softcap, vocab_size,
            target_d_logits, cublas, fp4_lt, stream, target_lm_s_swiz);
    }
};

} // namespace glimmer
