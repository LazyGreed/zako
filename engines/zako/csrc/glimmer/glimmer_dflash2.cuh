#pragma once

#include "glimmer_kernels.cuh"
#include "../gemma4/gemma4_format.hpp"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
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
    if (b >= 1) {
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
};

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
    static constexpr int kTargetLayers[5] = {1, 13, 25, 37, 49};

    bool loaded = false;
    int  ctx_frontier    = 0; // number of target positions materialized into draft KV cache
    int  ctx_valid_start = 0; // earliest valid target position in ring buffer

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
    float*         d_sub_out      = nullptr; // [16, 6656]
    float*         d_sub_fin      = nullptr; // [16, 6656]
    float*         d_mlp_gate     = nullptr; // [16, 19968]
    float*         d_mlp_up       = nullptr; // [16, 19968]
    float*         d_proj_h       = nullptr; // [15, 256]
    int32_t*       d_top_ids      = nullptr; // [15, 16]
    float*         d_top_vals     = nullptr; // [15, 16]
    int32_t*       d_draft_out    = nullptr; // [16]
    __nv_bfloat16* d_bf16_x       = nullptr; // [16, 6656]

    std::vector<void*> gpu_allocs;

    ~DFlash2Assistant() {
        for (void* p : gpu_allocs) if (p) cudaFree(p);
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

    void* upload(const gemma4::G4MmapFile& f, const std::string& name) {
        auto tv = f.find(name);
        if (!tv.data) {
            std::fprintf(stderr, "[dflash2] Missing tensor: %s\n", name.c_str());
            std::exit(1);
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

            k_caches[l] = gpu_alloc<__nv_bfloat16>(static_cast<size_t>(kRingCap) * kKVDim);
            v_caches[l] = gpu_alloc<__nv_bfloat16>(static_cast<size_t>(kRingCap) * kKVDim);
        }

        d_target_feats = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * 5 * kD);
        d_ctx          = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * kD);
        d_ctx_k        = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * kKVDim);
        d_ctx_v        = gpu_alloc<float>(static_cast<size_t>(chunk_cap) * kKVDim);

        d_blk_ids      = gpu_alloc<int32_t>(kBlockSize);
        d_h            = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kD);
        d_h_ln         = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kD);
        d_h_prep       = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kD);
        d_conv_k       = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kConvProjOut);
        d_q            = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kQDim);
        d_k            = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kKVDim);
        d_v            = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kKVDim);
        d_attn_out     = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kQDim);
        d_sub_out      = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kD);
        d_sub_fin      = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kD);
        d_mlp_gate     = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kI);
        d_mlp_up       = gpu_alloc<float>(static_cast<size_t>(kBlockSize) * kI);
        d_proj_h       = gpu_alloc<float>(static_cast<size_t>(kBlockSize - 1) * kSelectorRank);
        d_top_ids      = gpu_alloc<int32_t>(static_cast<size_t>(kBlockSize - 1) * 16);
        d_top_vals     = gpu_alloc<float>(static_cast<size_t>(kBlockSize - 1) * 16);
        d_draft_out    = gpu_alloc<int32_t>(kBlockSize);
        d_bf16_x       = gpu_alloc<__nv_bfloat16>(static_cast<size_t>(kBlockSize) * kD);

        if (fp4_lt && fp4_lt->ready) {
            auto swiz = [&](DFlash2Nvfp4& w) {
                if (BlackwellFp4Lt::can_swizzle_inplace(w.N, w.K)) {
                    fp4_lt->swizzle_inplace(w.w_scale, w.N, w.K, stream);
                    w.swizzled = true;
                }
            };
            swiz(fc);
            for (int l = 0; l < kNumLayers; ++l) {
                swiz(layers[l].q_proj); swiz(layers[l].k_proj); swiz(layers[l].v_proj); swiz(layers[l].o_proj);
                swiz(layers[l].mlp_gate); swiz(layers[l].mlp_up); swiz(layers[l].mlp_down);
            }
            cudaStreamSynchronize(stream);
        }
        loaded = true;
        ctx_frontier = 0;
        ctx_valid_start = 0;
        std::fprintf(stderr, "[dflash2] Assistant ready (5L, block=%d, mask=%d, rank=%d)\n",
                     kBlockSize, kMaskTokenId, kSelectorRank);
    }

    void reset_context() { ctx_frontier = 0; ctx_valid_start = 0; }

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
    // from d_target_feats[0..count, 5*D] into draft layer context KV caches.
    void materialize_context(int count, int pos_start, cudaStream_t stream, BlackwellFp4Lt* fp4_lt = nullptr) {
        if (!loaded || count <= 0) return;
        if (ctx_frontier == 0) ctx_valid_start = pos_start;
        auto ctx_lin = [&](const float* X, const DFlash2Nvfp4& w, float* Y, bool reuse_x = false) {
            if (count >= 2 && fp4_lt) {
                int m_pad = (count + 15) & ~15;
                if (fp4_lt->gemm(X, w.w_packed, w.w_scale, w.swizzled, Y, count, m_pad, w.N, w.K, w.scale2, stream, reuse_x)) return;
            }
            gemma4::launch_gemm_nvfp4(
                X, w.w_packed, w.w_scale, Y,
                count, w.N, w.K, w.scale2, 1.0f, false, stream, w.swizzled);
        };
        // 1. fc: [count, 33280] -> [count, 6656]
        ctx_lin(d_target_feats, fc, d_ctx, false);
        // 2. hidden_norm
        launch_dflash2_rmsnorm(d_ctx, hidden_norm, d_ctx, count, kD, 1e-5f, stream);
        // 3. Per-layer K/V context projections + RoPE on K
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& lw = layers[l];
            ctx_lin(d_ctx, lw.k_proj, d_ctx_k, false);
            ctx_lin(d_ctx, lw.v_proj, d_ctx_v, true);
            launch_dflash2_head_rmsnorm_rope(
                d_ctx_k, lw.k_norm, count, kKVHeads, kHeadDim, pos_start, 500000.0f, 1e-5f, stream);
            launch_dflash2_write_ctx_kv(
                d_ctx_k, d_ctx_v, k_caches[l], v_caches[l], count, kKVDim, pos_start, kRingCap, stream);
        }
        ctx_frontier = pos_start + count;
    }

    // Propose a 16-token block [anchor_tok, draft_1 .. draft_15] starting at position `pos_F`.
    // Reuses target's embed_tokens, lm_head, and d_logits[15, V] scratch!
    void propose_block(
        int32_t anchor_tok, int pos_F, int32_t* h_block_out,
        const uint8_t* target_emb_w, const uint8_t* target_emb_s, float target_emb_s2,
        const uint8_t* target_lm_w,  const uint8_t* target_lm_s,  float target_lm_s2,
        float target_out_mult, float target_softcap, int vocab_size,
        float* target_d_logits, cublasHandle_t cublas, BlackwellFp4Lt* fp4_lt, cudaStream_t stream,
        const uint8_t* target_lm_s_swiz = nullptr)
    {
        int32_t h_in[kBlockSize];
        h_in[0] = anchor_tok;
        for (int i = 1; i < kBlockSize; ++i) h_in[i] = kMaskTokenId;
        cudaMemcpyAsync(d_blk_ids, h_in, sizeof(h_in), cudaMemcpyHostToDevice, stream);

        // 1. Target normed embeddings for [anchor, MASK, ..., MASK]
        launch_glimmer_embed_nvfp4(
            d_blk_ids, target_emb_w, target_emb_s, d_h, kBlockSize, kD, vocab_size, target_emb_s2, stream);
        launch_glimmer_centered_rmsnorm(d_h, nullptr, d_h, kBlockSize, kD, 1e-5f, stream, 0.0f);

        int ctx_end   = ctx_frontier;
        int ctx_start = std::max(ctx_valid_start, ctx_end - (kRingCap - kBlockSize));
        float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

        auto draft_lin = [&](const float* X, const DFlash2Nvfp4& w, float* Y, int M, bool reuse_x = false) {
            int m_pad = (M + 15) & ~15;
            if (fp4_lt && fp4_lt->gemm(X, w.w_packed, w.w_scale, w.swizzled, Y, M, m_pad, w.N, w.K, w.scale2, stream, reuse_x)) return;
            launch_glimmer_gemm_nvfp4_m16(X, w.w_packed, w.w_scale, Y, M, w.N, w.K, w.scale2, stream);
        };
        // 2. 5 DFlash-2 layers
        for (int l = 0; l < kNumLayers; ++l) {
            const auto& lw = layers[l];

            // Pre-attn norm + attention_conv.prepare
            launch_dflash2_rmsnorm(d_h, lw.input_ln, d_h_ln, kBlockSize, kD, 1e-5f, stream);
            linear_bf16(cublas, stream, d_h_ln, lw.attn_conv_proj, d_bf16_x, d_conv_k, kBlockSize, kConvProjOut, kD);
            launch_dflash2_grouped_dynamic_conv(
                d_h_ln, d_conv_k, lw.attn_conv_base, d_h_prep, kBlockSize, kD, kConvGroupSize, 0, stream);

            // Q, K, V (shared FP4 activation quantization)
            draft_lin(d_h_prep, lw.q_proj, d_q, kBlockSize, false);
            draft_lin(d_h_prep, lw.k_proj, d_k, kBlockSize, true);
            draft_lin(d_h_prep, lw.v_proj, d_v, kBlockSize, true);

            launch_dflash2_head_rmsnorm_rope(d_q, lw.q_norm, kBlockSize, kQHeads,  kHeadDim, pos_F, 500000.0f, 1e-5f, stream);
            launch_dflash2_head_rmsnorm_rope(d_k, lw.k_norm, kBlockSize, kKVHeads, kHeadDim, pos_F, 500000.0f, 1e-5f, stream);

            launch_dflash2_block_attention(
                d_q, d_k, d_v, k_caches[l], v_caches[l], d_attn_out,
                kBlockSize, kQHeads, kKVHeads, kHeadDim, ctx_start, ctx_end, kRingCap, attn_scale, stream);

            // O-proj + attention_conv.finish + residual
            draft_lin(d_attn_out, lw.o_proj, d_sub_out, kBlockSize);
            launch_dflash2_grouped_dynamic_conv(
                d_sub_out, d_conv_k, lw.attn_conv_base, d_sub_fin, kBlockSize, kD, kConvGroupSize, 1, stream);
            launch_dflash2_add_inplace(d_h, d_sub_fin, static_cast<int64_t>(kBlockSize) * kD, stream);

            // Post-attn norm + mlp_conv.prepare
            launch_dflash2_rmsnorm(d_h, lw.post_attn_ln, d_h_ln, kBlockSize, kD, 1e-5f, stream);
            linear_bf16(cublas, stream, d_h_ln, lw.mlp_conv_proj, d_bf16_x, d_conv_k, kBlockSize, kConvProjOut, kD);
            launch_dflash2_grouped_dynamic_conv(
                d_h_ln, d_conv_k, lw.mlp_conv_base, d_h_prep, kBlockSize, kD, kConvGroupSize, 0, stream);

            // SwiGLU MLP + mlp_conv.finish + residual (shared FP4 activation quantization)
            draft_lin(d_h_prep, lw.mlp_gate, d_mlp_gate, kBlockSize, false);
            draft_lin(d_h_prep, lw.mlp_up, d_mlp_up, kBlockSize, true);
            launch_glimmer_swiglu(d_mlp_gate, d_mlp_up, d_mlp_gate, static_cast<int64_t>(kBlockSize) * kI, stream);
            draft_lin(d_mlp_gate, lw.mlp_down, d_sub_out, kBlockSize);
            launch_dflash2_grouped_dynamic_conv(
                d_sub_out, d_conv_k, lw.mlp_conv_base, d_sub_fin, kBlockSize, kD, kConvGroupSize, 1, stream);
            launch_dflash2_add_inplace(d_h, d_sub_fin, static_cast<int64_t>(kBlockSize) * kD, stream);
        }

        // 3. Final draft norm on positions 1..15 (15 tokens)
        const int n_draft = kBlockSize - 1; // 15
        float* h_pred = d_h + kD; // skip position 0 (anchor)
        launch_dflash2_rmsnorm(h_pred, final_norm, d_h_ln, n_draft, kD, 1e-5f, stream);

        // 4. Unary logits via target lm_head + softcap
        const uint8_t* lm_sc = target_lm_s_swiz ? target_lm_s_swiz : target_lm_s;
        bool lm_swiz = (target_lm_s_swiz != nullptr);
        if (!(fp4_lt && fp4_lt->gemm(d_h_ln, target_lm_w, lm_sc, lm_swiz, target_d_logits, n_draft, 16, vocab_size, kD, target_lm_s2, stream))) {
            launch_glimmer_gemm_nvfp4_m16(d_h_ln, target_lm_w, target_lm_s, target_d_logits, n_draft, vocab_size, kD, target_lm_s2, stream);
        }
        launch_glimmer_logit_softcap(
            target_d_logits, static_cast<int64_t>(n_draft) * vocab_size, target_out_mult, target_softcap, stream);

        // 5. Top-16 candidates per position + CandidateSelector Markov walk
        launch_dflash2_topk16(target_d_logits, d_top_ids, d_top_vals, n_draft, vocab_size, stream);
        linear_bf16(cublas, stream, d_h_ln, sel_hidden_proj, d_bf16_x, d_proj_h, n_draft, kSelectorRank, kD);
        launch_dflash2_selector_walk(
            d_proj_h, sel_pred_cb, sel_succ_cb, d_top_ids, d_top_vals, d_draft_out,
            anchor_tok, n_draft, kSelectorRank, stream);

        cudaMemcpyAsync(h_block_out, d_draft_out, kBlockSize * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
    }
};

} // namespace glimmer
