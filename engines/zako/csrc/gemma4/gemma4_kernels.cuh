#pragma once

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace gemma4 {

// ============================================================================
// Device conversion helpers (FP8 E4M3, NVFP4 E2M1, BF16)
// ============================================================================

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float e2m1_nibble_to_f32(uint32_t nib) {
    // IEEE/OCP FP4 E2M1: bit3 = sign, bits2..0 = magnitude index
    // Magnitudes: 0->0.0, 1->0.5, 2->1.0, 3->1.5, 4->2.0, 5->3.0, 6->4.0, 7->6.0
    static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float m = kMag[nib & 7u];
    return (nib & 8u) ? -m : m;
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

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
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
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            yrow[i] = xrow[i] * inv_rms * __bfloat162float(weight[i]);
        }
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) {
            yrow[i] = xrow[i] * inv_rms;
        }
    }
}

// Residual add + optional layer_scalar multiply: dst = (a + b) * scalar
__global__ void residual_add_scale_kernel(
    float*       __restrict__ dst,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int N, float scalar)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = (a[i] + b[i]) * scalar;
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
    int pos_offset, float rope_theta, float eps)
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

    // 2) RoPE (NeoX half-split layout: pair (j, j + rotary_dim/2))
    //    For proportional RoPE (rotary_dim < head_dim), exponent denominator is head_dim!
    if (rotary_dim > 0) {
        int half_rot = rotary_dim >> 1;
        float pos = static_cast<float>(pos_offset + b);
        float denom = static_cast<float>(head_dim); // exact for both full (rotary==head_dim) and proportional RoPE
        for (int j = threadIdx.x; j < half_rot; j += blockDim.x) {
            float freq = powf(rope_theta, -2.0f * static_cast<float>(j) / denom);
            float angle = pos * freq;
            float c, s;
            __sincosf(angle, &s, &c);
            float x0 = vec[j];
            float x1 = vec[j + half_rot];
            vec[j]            = x0 * c - x1 * s;
            vec[j + half_rot] = x1 * c + x0 * s;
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
    float inv_k_scale, float inv_v_scale)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * n_kv_heads * head_dim;
    if (idx >= total) return;

    int hd = n_kv_heads * head_dim;
    int b  = static_cast<int>(idx / hd);
    int r  = static_cast<int>(idx % hd);
    int pos = pos_offset + b;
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
    int pos_offset, int cache_cap, bool is_sliding)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = static_cast<int64_t>(B) * n_kv_heads * head_dim;
    if (idx >= total) return;

    int hd = n_kv_heads * head_dim;
    int b  = static_cast<int>(idx / hd);
    int r  = static_cast<int>(idx % hd);
    int pos = pos_offset + b;
    int slot = is_sliding ? (pos % cache_cap) : pos;
    if (slot < 0 || slot >= cache_cap) return;

    int64_t dst = static_cast<int64_t>(slot) * hd + r;
    k_cache[dst] = __float2bfloat16(k_in[idx]);
    v_cache[dst] = __float2bfloat16(v_in[idx]);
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
    float attn_scale, float k_scale, float v_scale)
{
    int bh = blockIdx.x;
    int b  = bh / n_q_heads;
    int qh = bh % n_q_heads;
    if (b >= B) return;

    int gqa = n_q_heads / n_kv_heads;
    int kvh = qh / gqa;
    int q_pos = pos_offset + b;

    int start_pos = 0;
    if (is_sliding && q_pos >= sliding_window) {
        start_pos = q_pos - sliding_window + 1;
    }
    int end_pos = q_pos; // causal inclusive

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

    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_cache);
    const uint8_t*       v_u8   = static_cast<const uint8_t*>(v_cache);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);

    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    for (int t = start_pos; t <= end_pos; ++t) {
        int slot = is_sliding ? (t % cache_cap) : t;
        int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off;

        float dot = 0.0f;
        if constexpr (USE_FP8_KV) {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                dot += q_sh[d] * (fp8_e4m3_to_f32(k_u8[base + d]) * k_scale);
            }
        } else {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                dot += q_sh[d] * __bfloat162float(k_bf16[base + d]);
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
                acc_sh[d] = acc_sh[d] * alpha + pv_scale * fp8_e4m3_to_f32(v_u8[base + d]);
            }
        } else {
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                acc_sh[d] = acc_sh[d] * alpha + p * __bfloat162float(v_bf16[base + d]);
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

// ============================================================================
// 6. F8_E4M3 GEMV / GEMM (Attention Q/K/V/O projections)
//    W: [N, K] in F8_E4M3, W_scale: [N] in BF16 (per-row)
//    X: [M, K] in F32,     Y: [M, N] in F32
//    Each warp computes 1 output element (m, n), vectorizing 4 FP8 bytes/iter.
// ============================================================================

__global__ void gemm_f8_e4m3_kernel(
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

    const float*   xrow = X + static_cast<int64_t>(m) * K;
    const uint8_t* wrow = W + static_cast<int64_t>(n) * K;

    float acc = 0.0f;
    int k4 = K >> 2;
    const uint32_t* wrow4 = reinterpret_cast<const uint32_t*>(wrow);
    const float4*   xrow4 = reinterpret_cast<const float4*>(xrow);

    for (int i = lane; i < k4; i += 32) {
        uint32_t wpack = wrow4[i];
        float4   xv    = xrow4[i];
        acc += xv.x * fp8_e4m3_to_f32(static_cast<uint8_t>(wpack & 0xffu));
        acc += xv.y * fp8_e4m3_to_f32(static_cast<uint8_t>((wpack >> 8) & 0xffu));
        acc += xv.z * fp8_e4m3_to_f32(static_cast<uint8_t>((wpack >> 16) & 0xffu));
        acc += xv.w * fp8_e4m3_to_f32(static_cast<uint8_t>((wpack >> 24) & 0xffu));
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float sc = (W_scale != nullptr) ? __bfloat162float(W_scale[n]) : 1.0f;
        Y[static_cast<int64_t>(m) * N + n] = acc * sc;
    }
}

// ============================================================================
// 7. NVFP4 (E2M1 + F8_E4M3 block-16 scale + F32 weight_global_scale) GEMV/GEMM
//    W_packed: [N, K/2] in U8 (low nibble = even k, high nibble = odd k)
//    W_scale:  [N, K/16] in F8_E4M3
//    inv_global_scale = 1.0f / weight_global_scale
//    X: [M, K] in F32, Y: [M, N] in F32
// ============================================================================

__global__ void gemm_nvfp4_kernel(
    const float*   __restrict__ X,        // [M, K]
    const uint8_t* __restrict__ W_packed, // [N, K/2]
    const uint8_t* __restrict__ W_scale,  // [N, K/16] (F8_E4M3)
    float*         __restrict__ Y,        // [M, N]
    int M, int N, int K,
    float inv_global_scale,
    float out_scale = 1.0f,
    bool  accumulate = false)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int n = blockIdx.x * warps_per_block + wid;
    int m = blockIdx.y;
    if (m >= M || n >= N) return;

    int n_blocks16 = K >> 4; // K is always a multiple of 16 (2816, 2112, 704)
    const float*   xrow = X + static_cast<int64_t>(m) * K;
    const uint8_t* wrow = W_packed + static_cast<int64_t>(n) * (K >> 1);
    const uint8_t* srow = W_scale  + static_cast<int64_t>(n) * n_blocks16;

    const uint2*  wrow8 = reinterpret_cast<const uint2*>(wrow);
    const float4* xrow4 = reinterpret_cast<const float4*>(xrow);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks16; blk += 32) {
        uint2   wp = wrow8[blk]; // 8 bytes = 16 E2M1 nibbles
        float   bs = fp8_e4m3_to_f32(srow[blk]);

        float4 x0 = xrow4[blk * 4 + 0];
        float4 x1 = xrow4[blk * 4 + 1];
        float4 x2 = xrow4[blk * 4 + 2];
        float4 x3 = xrow4[blk * 4 + 3];

        uint32_t lo = wp.x;
        uint32_t hi = wp.y;

        float bsum = 0.0f;
        bsum += x0.x * e2m1_nibble_to_f32((lo >>  0) & 0xfu);
        bsum += x0.y * e2m1_nibble_to_f32((lo >>  4) & 0xfu);
        bsum += x0.z * e2m1_nibble_to_f32((lo >>  8) & 0xfu);
        bsum += x0.w * e2m1_nibble_to_f32((lo >> 12) & 0xfu);

        bsum += x1.x * e2m1_nibble_to_f32((lo >> 16) & 0xfu);
        bsum += x1.y * e2m1_nibble_to_f32((lo >> 20) & 0xfu);
        bsum += x1.z * e2m1_nibble_to_f32((lo >> 24) & 0xfu);
        bsum += x1.w * e2m1_nibble_to_f32((lo >> 28) & 0xfu);

        bsum += x2.x * e2m1_nibble_to_f32((hi >>  0) & 0xfu);
        bsum += x2.y * e2m1_nibble_to_f32((hi >>  4) & 0xfu);
        bsum += x2.z * e2m1_nibble_to_f32((hi >>  8) & 0xfu);
        bsum += x2.w * e2m1_nibble_to_f32((hi >> 12) & 0xfu);

        bsum += x3.x * e2m1_nibble_to_f32((hi >> 16) & 0xfu);
        bsum += x3.y * e2m1_nibble_to_f32((hi >> 20) & 0xfu);
        bsum += x3.z * e2m1_nibble_to_f32((hi >> 24) & 0xfu);
        bsum += x3.w * e2m1_nibble_to_f32((hi >> 28) & 0xfu);

        acc += bsum * bs;
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        float val = acc * inv_global_scale * out_scale;
        int64_t idx = static_cast<int64_t>(m) * N + n;
        if (accumulate) Y[idx] += val;
        else            Y[idx]  = val;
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

__global__ void geglu_tanh_kernel(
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
        float acc = 0.0f;
        for (int i = 0; i < D; ++i) {
            acc += xrow[i] * __bfloat162float(wrow[i]);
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
    for (int i = lane; i < hidden; i += 32) {
        acc += h[i] * __bfloat162float(wrow[i]);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (softcap > 0.0f) {
            acc = softcap * tanhf(acc / softcap);
        }
        logits[v] = acc;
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

// ============================================================================
// Launch wrappers
// ============================================================================

inline void launch_rmsnorm(
    const float* x, const __nv_bfloat16* w, float* y,
    int B, int D, float eps, float extra_scale, cudaStream_t stream)
{
    rmsnorm_f32_kernel<<<B, 256, 0, stream>>>(x, w, y, D, eps, extra_scale);
}

inline void launch_gemm_f8(
    const float* X, const uint8_t* W, const __nv_bfloat16* W_scale, float* Y,
    int M, int N, int K, cudaStream_t stream)
{
    constexpr int kWarpsPerBlock = 8; // 256 threads
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, M);
    gemm_f8_e4m3_kernel<<<grid, block, 0, stream>>>(X, W, W_scale, Y, M, N, K);
}

inline void launch_gemm_nvfp4(
    const float* X, const uint8_t* W_packed, const uint8_t* W_scale, float* Y,
    int M, int N, int K, float inv_global_scale,
    float out_scale, bool accumulate, cudaStream_t stream)
{
    constexpr int kWarpsPerBlock = 8; // 256 threads
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, M);
    gemm_nvfp4_kernel<<<grid, block, 0, stream>>>(
        X, W_packed, W_scale, Y, M, N, K, inv_global_scale, out_scale, accumulate);
}

} // namespace gemma4
