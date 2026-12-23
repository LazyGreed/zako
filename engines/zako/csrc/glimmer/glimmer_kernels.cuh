#pragma once

#include "../gemma4/gemma4_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cublasLt.h>
#include <unordered_map>

namespace glimmer {

__device__ __forceinline__ float glimmer_block_reduce_sum(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    __shared__ float s_buf[8];
    int wid = threadIdx.x >> 5;
    int lid = threadIdx.x & 31;
    if (lid == 0) s_buf[wid] = val;
    __syncthreads();
    if (wid == 0) {
        int nwarps = blockDim.x >> 5;
        val = (lid < nwarps) ? s_buf[lid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            val += __shfl_xor_sync(0xffffffffu, val, off);
        }
        if (lid == 0) s_buf[0] = val;
    }
    __syncthreads();
    return s_buf[0];
}


// ============================================================================
// 1. NVFP4 Token Embedding Lookup (unscaled, rms ~0.0625)
//    W_packed: [V, D/2] U8, W_scale: [V, D/16] F8_E4M3, inv_global_scale: F32
// ============================================================================
__global__ void glimmer_embed_nvfp4_kernel(
    const int32_t* __restrict__ token_ids,   // [B]
    const uint8_t* __restrict__ W_packed,    // [V, D/2]
    const uint8_t* __restrict__ W_scale,     // [V, D/16]
    float*         __restrict__ out,         // [B, D]
    int B, int D, int V, float inv_global_scale)
{
    int b = blockIdx.y;
    if (b >= B) return;
    int tok = token_ids[b];
    if (tok < 0 || tok >= V) tok = 0;

    int n_blk16 = D >> 4;
    int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= n_blk16) return;

    int64_t row_blk = static_cast<int64_t>(tok) * n_blk16 + blk;
    uint2 wp = reinterpret_cast<const uint2*>(W_packed)[row_blk];
    float sc = gemma4::fp8_e4m3_to_f32(W_scale[row_blk]) * inv_global_scale;

    float* dst = out + static_cast<int64_t>(b) * D + (blk << 4);
    uint32_t lo = wp.x;
    uint32_t hi = wp.y;

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = gemma4::e2m1_nibble_to_f32((lo >> (i * 4)) & 0xfu) * sc;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[8 + i] = gemma4::e2m1_nibble_to_f32((hi >> (i * 4)) & 0xfu) * sc;
    }
}

inline void launch_glimmer_embed_nvfp4(
    const int32_t* token_ids, const uint8_t* W_packed, const uint8_t* W_scale,
    float* out, int B, int D, int V, float inv_global_scale, cudaStream_t stream)
{
    int n_blk16 = D >> 4;
    dim3 block(256);
    dim3 grid((n_blk16 + 255) / 256, B);
    glimmer_embed_nvfp4_kernel<<<grid, block, 0, stream>>>(
        token_ids, W_packed, W_scale, out, B, D, V, inv_global_scale);
}

// ============================================================================
// 2. CenteredRMSNorm: y = (x / sqrt(mean(x^2) + eps)) * (1.0f + w)
//    All 5 norms in Muse Glimmer 1.5 use (1 + w) centering!
//    Pre-norms & final norm: eps = 1e-5; Post-norms: eps = 1e-8.
// ============================================================================
__global__ void glimmer_centered_rmsnorm_kernel(
    const float*         __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float*               __restrict__ y,
    int D, float eps, float weight_offset)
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
    if (threadIdx.x == 0) {
        s_inv = rsqrtf(sum_sq / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float wi = w ? (weight_offset + __bfloat162float(w[i])) : 1.0f;
        yr[i] = xr[i] * inv * wi;
    }
}

inline void launch_glimmer_centered_rmsnorm(
    const float* x, const __nv_bfloat16* w, float* y,
    int B, int D, float eps, cudaStream_t stream, float weight_offset = 1.0f)
{
    glimmer_centered_rmsnorm_kernel<<<B, 256, 0, stream>>>(x, w, y, D, eps, weight_offset);
}

// Fused: residual += CenteredRMSNorm(x, w, eps)
__global__ void glimmer_centered_rmsnorm_residual_add_kernel(
    const float*         __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float*               __restrict__ residual,
    int D, float eps)
{
    int row = blockIdx.x;
    const float* xr = x + static_cast<int64_t>(row) * D;
    float*       rr = residual + static_cast<int64_t>(row) * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        sum_sq += v * v;
    }
    sum_sq = glimmer_block_reduce_sum(sum_sq);
    __shared__ float s_inv;
    if (threadIdx.x == 0) {
        s_inv = rsqrtf(sum_sq / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = s_inv;

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float wi = 1.0f + __bfloat162float(w[i]);
        rr[i] += xr[i] * inv * wi;
    }
}

inline void launch_glimmer_centered_rmsnorm_residual_add(
    const float* x, const __nv_bfloat16* w, float* residual,
    int B, int D, float eps, cudaStream_t stream)
{
    glimmer_centered_rmsnorm_residual_add_kernel<<<B, 256, 0, stream>>>(x, w, residual, D, eps);
}

// ============================================================================
// 3. Weightless QK-RMSNorm + Split-Half NeoX RoPE (sliding only) + BF16 KV Write
//    Q: [B, n_q_heads, head_dim] (32 x 128)
//    K: [B, n_kv_heads, head_dim] (2 x 128)
//    V: [B, n_kv_heads, head_dim] (2 x 128)
// ============================================================================
__global__ void glimmer_qk_norm_rope_kv_write_kernel(
    float*         __restrict__ Q,        // [B, 32, 128]
    const float*   __restrict__ K,        // [B, 2, 128]
    const float*   __restrict__ V,        // [B, 2, 128]
    __nv_bfloat16* __restrict__ K_cache,  // [kv_cap, 2, 128]
    __nv_bfloat16* __restrict__ V_cache,  // [kv_cap, 2, 128]
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, int kv_cap, bool is_sliding, float rope_theta, float qk_eps, const int* d_pos_start = nullptr)
{
    // Grid: (n_q_heads + n_kv_heads, B), Block: 64 threads (each thread handles pair (d, d + half_d))
    int h_idx = blockIdx.x;
    int b     = blockIdx.y;
    if (b >= B) return;

    int half_d = head_dim >> 1; // 64
    int tid = threadIdx.x;
    if (tid >= half_d) return;

    int pos = (d_pos_start ? d_pos_start[0] : pos_start) + b;
    bool is_q = (h_idx < n_q_heads);

    float x0, x1;
    if (is_q) {
        float* qh = Q + (static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim;
        x0 = qh[tid];
        x1 = qh[tid + half_d];
    } else {
        int kh_idx = h_idx - n_q_heads;
        const float* kh = K + (static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim;
        x0 = kh[tid];
        x1 = kh[tid + half_d];
    }

    // Weightless per-head FP32 RMSNorm across 64 threads (2 warps)
    float sq = x0 * x0 + x1 * x1;
    // Warp reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float s_w[2];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (lane_id == 0) s_w[warp_id] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + qk_eps);

    x0 *= inv_rms;
    x1 *= inv_rms;

    // Split-half NeoX RoPE on sliding layers ONLY (global layers are NoPE!)
    if (is_sliding) {
        double inv_freq = pow(static_cast<double>(rope_theta), -static_cast<double>(2 * tid) / static_cast<double>(head_dim));
        double angle = static_cast<double>(pos) * inv_freq;
        double cd, sd;
        sincos(angle, &sd, &cd);
        float c = static_cast<float>(cd), s = static_cast<float>(sd);
        float rx0 = x0 * c - x1 * s;
        float rx1 = x1 * c + x0 * s;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qh = Q + (static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim;
        qh[tid]          = x0;
        qh[tid + half_d] = x1;
    } else {
        int kh_idx = h_idx - n_q_heads;
        int kv_slot = is_sliding ? (pos % kv_cap) : pos;
        __nv_bfloat16* kc = K_cache + (static_cast<int64_t>(kv_slot) * n_kv_heads + kh_idx) * head_dim;
        __nv_bfloat16* vc = V_cache + (static_cast<int64_t>(kv_slot) * n_kv_heads + kh_idx) * head_dim;
        const float* vh = V + (static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim;
        kc[tid]          = __float2bfloat16_rn(x0);
        kc[tid + half_d] = __float2bfloat16_rn(x1);
        vc[tid]          = __float2bfloat16_rn(vh[tid]);
        vc[tid + half_d] = __float2bfloat16_rn(vh[tid + half_d]);
    }
}

inline void launch_glimmer_qk_norm_rope_kv_write(
    float* Q, const float* K, const float* V,
    __nv_bfloat16* K_cache, __nv_bfloat16* V_cache,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, int kv_cap, bool is_sliding, float rope_theta, float qk_eps,
    cudaStream_t stream, const int* d_pos_start = nullptr)
{
    dim3 grid(n_q_heads + n_kv_heads, B);
    dim3 block(head_dim >> 1); // 64
    glimmer_qk_norm_rope_kv_write_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, K_cache, V_cache, B, n_q_heads, n_kv_heads, head_dim,
        pos_start, kv_cap, is_sliding, rope_theta, qk_eps, d_pos_start);
}

// ============================================================================
// 4. Online-Softmax GQA Attention + Fused Output Sigmoid Gate
//    Q: [B, 32, 128], G: [B, 32, 128], K/V cache: [kv_cap, 2, 128] BF16
//    scale = 3.87f / sqrtf(128.0f) = 0.34206289f
//    4 warps per block (128 threads); each warp strides over KV positions t,
//    32 lanes x 4 dims/lane = 128 dims, then cross-warp online softmax merge.
// ============================================================================
__global__ void glimmer_attention_gated_kernel(
    const float*         __restrict__ Q,        // [B, 32, 128]
    const float*         __restrict__ G,        // [B, 32, 128]
    const __nv_bfloat16* __restrict__ K_cache,  // [kv_cap, 2, 128]
    const __nv_bfloat16* __restrict__ V_cache,  // [kv_cap, 2, 128]
    float*               __restrict__ Out,      // [B, 32, 128]
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, int kv_cap, bool is_sliding, int sliding_window, float attn_scale, const int* d_pos_start = nullptr)
{
    constexpr int kWarps = 4;
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    if (b >= B || hq >= n_q_heads) return;

    int group_size = n_q_heads / n_kv_heads; // 16
    int hkv = hq / group_size;

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;

    int pos = (d_pos_start ? d_pos_start[0] : pos_start) + b;
    int t_start = is_sliding ? max(0, pos + 1 - sliding_window) : 0;
    int t_end   = pos + 1;

    // Load 4 Q elements per lane (total 128)
    const float* q_ptr = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim;
    int d0 = lane_id * 4;
    float q0 = q_ptr[d0 + 0] * attn_scale;
    float q1 = q_ptr[d0 + 1] * attn_scale;
    float q2 = q_ptr[d0 + 2] * attn_scale;
    float q3 = q_ptr[d0 + 3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_start + warp_id; t < t_end; t += kWarps) {
        int slot = is_sliding ? (t % kv_cap) : t;
        const __nv_bfloat16* k_ptr = K_cache + (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;
        const __nv_bfloat16* v_ptr = V_cache + (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;

        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(k_ptr);
        __nv_bfloat162 ka = k2[0], kb = k2[1];
        float2 fa = __bfloat1622float2(ka), fb = __bfloat1622float2(kb);
        float dot = q0 * fa.x + q1 * fa.y + q2 * fb.x + q3 * fb.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        float m_new = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float exp_cur = expf(dot - m_new);

        o0 = o0 * exp_old + exp_cur * __bfloat162float(v_ptr[0]);
        o1 = o1 * exp_old + exp_cur * __bfloat162float(v_ptr[1]);
        o2 = o2 * exp_old + exp_cur * __bfloat162float(v_ptr[2]);
        o3 = o3 * exp_old + exp_cur * __bfloat162float(v_ptr[3]);
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    // Merge across the 4 warps in shared memory
    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];

    if (lane_id == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_o[warp_id][d0 + 0] = o0;
    s_o[warp_id][d0 + 1] = o1;
    s_o[warp_id][d0 + 2] = o2;
    s_o[warp_id][d0 + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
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

        // Fused sigmoid output gate: out = attn_out * sigmoid(G)
        const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        o_ptr[0] = (fo0 * inv_l) / (1.0f + expf(-g_ptr[0]));
        o_ptr[1] = (fo1 * inv_l) / (1.0f + expf(-g_ptr[1]));
        o_ptr[2] = (fo2 * inv_l) / (1.0f + expf(-g_ptr[2]));
        o_ptr[3] = (fo3 * inv_l) / (1.0f + expf(-g_ptr[3]));
    }
}

__global__ void glimmer_attention_gated_tiled_kernel(
    const float*         __restrict__ Q,
    const float*         __restrict__ G,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    float*               __restrict__ Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, int kv_cap, bool is_sliding, int sliding_window, float attn_scale,
    const int* d_pos_start = nullptr)
{
    // 8 warps (256 threads): each warp owns 1 Q head x 4 query tokens (32 Q rows/CTA sharing 1 KV head).
    // Loads Bc=32 BF16 KV tokens once into 16 KiB shared memory -> 32x reduction in KV memory traffic.
    constexpr int kWarps = 8;
    constexpr int kBr = 4;
    constexpr int kBc = 32;
    const int hkv = blockIdx.x >> 1;
    const int hq_half = blockIdx.x & 1;
    const int b_base = blockIdx.y * kBr;
    if (b_base >= B || hkv >= n_kv_heads) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int d0 = lane_id * 4;
    const int hq = hkv * 16 + hq_half * 8 + warp_id;
    const int base_pos = d_pos_start ? d_pos_start[0] : pos_start;

    float qv[kBr][4];
    float ov[kBr][4];
    float mv[kBr];
    float lv[kBr];
    int pos_q[kBr];
    int t_start_q[kBr];
    int min_t_start = 0x7fffffff;
    int max_pos = -1;

    #pragma unroll
    for (int r = 0; r < kBr; ++r) {
        const int b = b_base + r;
        mv[r] = -1e30f;
        lv[r] = 0.0f;
        ov[r][0] = ov[r][1] = ov[r][2] = ov[r][3] = 0.0f;
        if (b < B) {
            int p = base_pos + b;
            int ts = is_sliding ? max(0, p + 1 - sliding_window) : 0;
            pos_q[r] = p;
            t_start_q[r] = ts;
            if (ts < min_t_start) min_t_start = ts;
            if (p > max_pos) max_pos = p;
            const float* qp = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
            qv[r][0] = qp[0] * attn_scale;
            qv[r][1] = qp[1] * attn_scale;
            qv[r][2] = qp[2] * attn_scale;
            qv[r][3] = qp[3] * attn_scale;
        } else {
            pos_q[r] = -1;
            t_start_q[r] = 0x7fffffff;
            qv[r][0] = qv[r][1] = qv[r][2] = qv[r][3] = 0.0f;
        }
    }
    if (max_pos < 0) return;

    __shared__ __nv_bfloat16 s_K[kBc][128];
    __shared__ __nv_bfloat16 s_V[kBc][128];

    const int t_limit = max_pos + 1;
    for (int t0 = min_t_start; t0 < t_limit; t0 += kBc) {
        const int tile_cnt = min(kBc, t_limit - t0);
        #pragma unroll
        for (int tk = warp_id; tk < tile_cnt; tk += kWarps) {
            const int t = t0 + tk;
            const int slot = is_sliding ? (t % kv_cap) : t;
            const int64_t off = (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;
            *reinterpret_cast<uint2*>(&s_K[tk][d0]) = *reinterpret_cast<const uint2*>(K_cache + off);
            *reinterpret_cast<uint2*>(&s_V[tk][d0]) = *reinterpret_cast<const uint2*>(V_cache + off);
        }
        __syncthreads();

        for (int tk = 0; tk < tile_cnt; ++tk) {
            const int t = t0 + tk;
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&s_K[tk][d0]);
            const float2 ka = __bfloat1622float2(k2[0]);
            const float2 kb = __bfloat1622float2(k2[1]);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&s_V[tk][d0]);
            const float2 va = __bfloat1622float2(v2[0]);
            const float2 vb = __bfloat1622float2(v2[1]);

            #pragma unroll
            for (int r = 0; r < kBr; ++r) {
                if (t >= t_start_q[r] && t <= pos_q[r]) {
                    float dot = qv[r][0] * ka.x + qv[r][1] * ka.y + qv[r][2] * kb.x + qv[r][3] * kb.y;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    }
                    const float m_new = fmaxf(mv[r], dot);
                    const float exp_old = (lv[r] > 0.0f) ? __expf(mv[r] - m_new) : 0.0f;
                    const float exp_cur = __expf(dot - m_new);
                    ov[r][0] = ov[r][0] * exp_old + exp_cur * va.x;
                    ov[r][1] = ov[r][1] * exp_old + exp_cur * va.y;
                    ov[r][2] = ov[r][2] * exp_old + exp_cur * vb.x;
                    ov[r][3] = ov[r][3] * exp_old + exp_cur * vb.y;
                    lv[r] = lv[r] * exp_old + exp_cur;
                    mv[r] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < kBr; ++r) {
        const int b = b_base + r;
        if (b < B) {
            const float inv_l = (lv[r] > 0.0f) ? (1.0f / lv[r]) : 0.0f;
            const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
            float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
            o_ptr[0] = (ov[r][0] * inv_l) / (1.0f + __expf(-g_ptr[0]));
            o_ptr[1] = (ov[r][1] * inv_l) / (1.0f + __expf(-g_ptr[1]));
            o_ptr[2] = (ov[r][2] * inv_l) / (1.0f + __expf(-g_ptr[2]));
            o_ptr[3] = (ov[r][3] * inv_l) / (1.0f + __expf(-g_ptr[3]));
        }
    }
}

inline void launch_glimmer_attention_gated(
    const float* Q, const float* G,
    const __nv_bfloat16* K_cache, const __nv_bfloat16* V_cache,
    float* Out, int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, int kv_cap, bool is_sliding, int sliding_window, float attn_scale,
    cudaStream_t stream, const int* d_pos_start = nullptr)
{
    if (B >= 4 && head_dim == 128 && n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16) {
        dim3 grid(n_kv_heads * 2, (B + 3) / 4);
        dim3 block(256);
        glimmer_attention_gated_tiled_kernel<<<grid, block, 0, stream>>>(
            Q, G, K_cache, V_cache, Out, B, n_q_heads, n_kv_heads, head_dim,
            pos_start, kv_cap, is_sliding, sliding_window, attn_scale, d_pos_start);
        return;
    }
    dim3 grid(n_q_heads, B);
    dim3 block(128);
    glimmer_attention_gated_kernel<<<grid, block, 0, stream>>>(
        Q, G, K_cache, V_cache, Out, B, n_q_heads, n_kv_heads, head_dim,
        pos_start, kv_cap, is_sliding, sliding_window, attn_scale, d_pos_start);
}

// ============================================================================
// 5. SwiGLU: out[i] = silu(gate[i]) * up[i]
// ============================================================================
__global__ void glimmer_swiglu_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float*       __restrict__ out,
    int64_t N)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

inline void launch_glimmer_swiglu(
    const float* gate, const float* up, float* out, int64_t N, cudaStream_t stream)
{
    int blocks = static_cast<int>((N + 255) / 256);
    glimmer_swiglu_kernel<<<blocks, 256, 0, stream>>>(gate, up, out, N);
}

// ============================================================================
// 6. Logit Softcap: logits = softcap * tanh((logits * out_mult) / softcap)
//    out_mult = 0.19611613513818404f, softcap = 20.0f
// ============================================================================
__global__ void glimmer_logit_softcap_kernel(
    float* __restrict__ logits, int64_t N, float out_mult, float softcap)
{
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float x = logits[i] * out_mult;
    logits[i] = softcap * tanhf(x / softcap);
}

inline void launch_glimmer_logit_softcap(
    float* logits, int64_t N, float out_mult, float softcap, cudaStream_t stream)
{
    int blocks = static_cast<int>((N + 255) / 256);
    glimmer_logit_softcap_kernel<<<blocks, 256, 0, stream>>>(logits, N, out_mult, softcap);
}

// ============================================================================
// 7. Fast GPU Argmax over [V] FP32 logits
// ============================================================================
__global__ void glimmer_argmax_stage1_kernel(
    const float* __restrict__ logits, float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, int V)
{
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int stride = gridDim.x * blockDim.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = bid * blockDim.x + tid; i < V; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_v[tid + s] > s_v[tid]) {
                s_v[tid] = s_v[tid + s];
                s_i[tid] = s_i[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        blk_val[bid] = s_v[0];
        blk_idx[bid] = s_i[0];
    }
}

__global__ void glimmer_argmax_stage2_kernel(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx, int32_t* __restrict__ out_idx, int n_blk)
{
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n_blk; i += blockDim.x) {
        if (blk_val[i] > best_v) { best_v = blk_val[i]; best_i = blk_idx[i]; }
    }
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_v[tid + s] > s_v[tid]) {
                s_v[tid] = s_v[tid + s];
                s_i[tid] = s_i[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = s_i[0];
}

inline void launch_glimmer_argmax(
    const float* logits, float* d_blk_val, int32_t* d_blk_idx, int32_t* d_out_idx,
    int V, cudaStream_t stream)
{
    constexpr int kBlocks = 128;
    glimmer_argmax_stage1_kernel<<<kBlocks, 256, 0, stream>>>(logits, d_blk_val, d_blk_idx, V);
    glimmer_argmax_stage2_kernel<<<1, 256, 0, stream>>>(d_blk_val, d_blk_idx, d_out_idx, kBlocks);
}


// ============================================================================
// 8. Single-Pass Batched NVFP4 GEMM (M in 1..16): reads W_packed & W_scale ONCE!
//    Each warp computes 1 output row n for all M batch rows simultaneously.
// ============================================================================
template <int kWarps>
__global__ void glimmer_gemm_nvfp4_m16_kernel(
    const float*   __restrict__ X,        // [M, K]
    const uint8_t* __restrict__ W_packed, // [N, K/2]
    const uint8_t* __restrict__ W_scale,  // [N, K/16]
    float*         __restrict__ Y,        // [M, N]
    int M, int N, int K, float scale2)
{
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int n = blockIdx.x * kWarps + warp_id;
    if (n >= N) return;

    int n_blk16 = K >> 4;
    const uint2*   w_row = reinterpret_cast<const uint2*>(W_packed) + static_cast<int64_t>(n) * n_blk16;
    const uint8_t* s_row = W_scale + static_cast<int64_t>(n) * n_blk16;

    float acc[16];
    #pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    for (int blk = lane_id; blk < n_blk16; blk += 32) {
        uint2 wp = w_row[blk];
        float sc = gemma4::fp8_e4m3_to_f32(s_row[blk]);
        uint32_t lo = wp.x;
        uint32_t hi = wp.y;

        float wv[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            wv[i]     = gemma4::e2m1_nibble_to_f32((lo >> (i * 4)) & 0xfu) * sc;
            wv[8 + i] = gemma4::e2m1_nibble_to_f32((hi >> (i * 4)) & 0xfu) * sc;
        }

        int k_base = blk << 4;
        for (int m = 0; m < M; ++m) {
            const float4* xm4 = reinterpret_cast<const float4*>(X + static_cast<int64_t>(m) * K + k_base);
            float4 a = xm4[0], b = xm4[1], c = xm4[2], d = xm4[3];
            acc[m] += a.x * wv[0]  + a.y * wv[1]  + a.z * wv[2]  + a.w * wv[3]
                    + b.x * wv[4]  + b.y * wv[5]  + b.z * wv[6]  + b.w * wv[7]
                    + c.x * wv[8]  + c.y * wv[9]  + c.z * wv[10] + c.w * wv[11]
                    + d.x * wv[12] + d.y * wv[13] + d.z * wv[14] + d.w * wv[15];
        }
    }

    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane_id == 0) {
            Y[static_cast<int64_t>(m) * N + n] = v * scale2;
        }
    }
}

inline void launch_glimmer_gemm_nvfp4_m16(
    const float* X, const uint8_t* W_packed, const uint8_t* W_scale, float* Y,
    int M, int N, int K, float scale2, cudaStream_t stream)
{
    constexpr int kWarps = 8;
    dim3 block(kWarps * 32);
    dim3 grid((N + kWarps - 1) / kWarps);
    glimmer_gemm_nvfp4_m16_kernel<kWarps><<<grid, block, 0, stream>>>(
        X, W_packed, W_scale, Y, M, N, K, scale2);
}


// ============================================================================
// 9. Blackwell Native cublasLt NVFP4 x NVFP4 Tensor Core Runner (sm_120a/sm_121a)
// ============================================================================

struct BlackwellFp4Lt {
    static constexpr size_t kWsBytes = 32ULL * 1024ULL * 1024ULL;
    cublasLtHandle_t     handle  = nullptr;
    cublasLtMatmulDesc_t op_desc = nullptr;
    uint8_t*             d_x_fp4 = nullptr;        // [max_M, max_K / 2]
    uint8_t*             d_x_scale_swiz = nullptr; // swizzled activation scales
    uint8_t*             d_w_scale_swiz = nullptr; // scratch for non-inplace swizzle
    void*                d_ws    = nullptr;
    struct AlgoEntry {
        cublasLtMatmulAlgo_t   algo{};
        cublasLtMatrixLayout_t aDesc = nullptr;
        cublasLtMatrixLayout_t bDesc = nullptr;
        cublasLtMatrixLayout_t cDesc = nullptr;
    };
    std::unordered_map<uint64_t, AlgoEntry> algo_cache;
    bool ready = false;

    void init(int max_M, int max_N, int max_K) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
        auto cleanup = [&]() {
            if (d_x_fp4)        { cudaFree(d_x_fp4);        d_x_fp4 = nullptr; }
            if (d_x_scale_swiz) { cudaFree(d_x_scale_swiz); d_x_scale_swiz = nullptr; }
            if (d_w_scale_swiz) { cudaFree(d_w_scale_swiz); d_w_scale_swiz = nullptr; }
            if (d_ws)           { cudaFree(d_ws);           d_ws = nullptr; }
            if (op_desc)        { cublasLtMatmulDescDestroy(op_desc); op_desc = nullptr; }
            if (handle)         { cublasLtDestroy(handle);  handle = nullptr; }
            ready = false;
        };
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) { cleanup(); return; }
        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) { cleanup(); return; }
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof(mode)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof(mode)) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return;
        }

        int max_M_pad = (max_M + 127) & ~127;
        int max_N_pad = (max_N + 127) & ~127;
        int max_K_blk = ((max_K >> 4) + 3) & ~3;

        if (cudaMalloc(&d_x_fp4,        static_cast<size_t>(max_M_pad) * (max_K >> 1)) != cudaSuccess ||
            cudaMalloc(&d_x_scale_swiz, static_cast<size_t>(max_M_pad) * max_K_blk)    != cudaSuccess ||
            cudaMalloc(&d_w_scale_swiz, static_cast<size_t>(max_N_pad) * max_K_blk)    != cudaSuccess ||
            cudaMalloc(&d_ws,           kWsBytes)                                      != cudaSuccess) {
            cleanup();
            return;
        }

        if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_scale_swiz, sizeof(d_x_scale_swiz)) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return;
        }
        ready = true;
#else
        (void)max_M; (void)max_N; (void)max_K;
#endif
    }

    ~BlackwellFp4Lt() {
        for (auto& kv : algo_cache) {
            if (kv.second.aDesc) cublasLtMatrixLayoutDestroy(kv.second.aDesc);
            if (kv.second.bDesc) cublasLtMatrixLayoutDestroy(kv.second.bDesc);
            if (kv.second.cDesc) cublasLtMatrixLayoutDestroy(kv.second.cDesc);
        }
        algo_cache.clear();
        if (d_x_fp4)        cudaFree(d_x_fp4);
        if (d_x_scale_swiz) cudaFree(d_x_scale_swiz);
        if (d_w_scale_swiz) cudaFree(d_w_scale_swiz);
        if (d_ws)           cudaFree(d_ws);
        if (op_desc)        cublasLtMatmulDescDestroy(op_desc);
        if (handle)         cublasLtDestroy(handle);
    }

    static bool can_swizzle_inplace(int N, int K) {
        return ((N & 127) == 0) && (((K >> 4) & 3) == 0);
    }

    void swizzle_inplace(uint8_t* w_scale, int N, int K, cudaStream_t stream) {
        if (!ready || !can_swizzle_inplace(N, K)) return;
        size_t bytes = static_cast<size_t>(N) * (K >> 4);
        gemma4::launch_swizzle_nvfp4_scales(w_scale, d_w_scale_swiz, N, K >> 4, stream);
        cudaMemcpyAsync(w_scale, d_w_scale_swiz, bytes, cudaMemcpyDeviceToDevice, stream);
    }

    // Computes Y[M_pad, N] = X[M_valid, K] @ W[N, K]^T using native FP4xFP4 Tensor Cores!
    // NOTE: Y must have room for M_pad * N floats (M_pad = (M_valid + 15) & ~15).
    // When reuse_x == true, reuses d_x_fp4 / d_x_scale_swiz from the prior call (bit-identical).
    bool gemm(
        const float* X, const uint8_t* W_packed, const uint8_t* W_scale, bool w_swizzled,
        float* Y, int M_valid, int M_pad, int N, int K, float scale2, cudaStream_t stream,
        bool reuse_x = false)
    {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
        if (!ready || M_pad <= 0 || (M_pad & 15) != 0 || (N & 15) != 0 || (K & 63) != 0) return false;
        if (!reuse_x) {
            gemma4::launch_quantize_to_nvfp4_swiz<float>(X, d_x_fp4, d_x_scale_swiz, M_valid, K, stream);
        }

        const uint8_t* a_scale = w_swizzled ? W_scale : d_w_scale_swiz;
        if (!w_swizzled) {
            gemma4::launch_swizzle_nvfp4_scales(W_scale, d_w_scale_swiz, N, K >> 4, stream);
        }
        cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale));

        uint64_t key = (static_cast<uint64_t>(N) << 40) | (static_cast<uint64_t>(M_pad) << 20) | static_cast<uint64_t>(K);
        auto it = algo_cache.find(key);
        if (it == algo_cache.end()) {
            AlgoEntry entry{};
            cublasLtMatrixLayoutCreate(&entry.aDesc, CUDA_R_4F_E2M1, K, N, K);
            cublasLtMatrixLayoutCreate(&entry.bDesc, CUDA_R_4F_E2M1, K, M_pad, K);
            cublasLtMatrixLayoutCreate(&entry.cDesc, CUDA_R_32F, N, M_pad, N);

            cublasLtMatmulPreference_t pref = nullptr;
            cublasLtMatmulPreferenceCreate(&pref);
            size_t ws = kWsBytes;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
            constexpr int kMaxHeur = 12;
            cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
            int ret = 0;
            bool ok_h = (cublasLtMatmulAlgoGetHeuristic(handle, op_desc, entry.aDesc, entry.bDesc, entry.cDesc, entry.cDesc, pref, kMaxHeur, heurs, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0);
            cublasLtMatmulPreferenceDestroy(pref);
            if (!ok_h) {
                cublasLtMatrixLayoutDestroy(entry.aDesc);
                cublasLtMatrixLayoutDestroy(entry.bDesc);
                cublasLtMatrixLayoutDestroy(entry.cDesc);
                return false;
            }
            int best_idx = 0;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (ret > 1 && M_pad <= 128 &&
                cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusNone) {
                float alpha_t = scale2, beta_t = 0.0f;
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                    float best_ms = 1e30f;
                    for (int hi = 0; hi < ret; ++hi) {
                        if (cublasLtMatmul(handle, op_desc, &alpha_t,
                                W_packed, entry.aDesc, d_x_fp4, entry.bDesc, &beta_t,
                                Y, entry.cDesc, Y, entry.cDesc,
                                &heurs[hi].algo, d_ws, kWsBytes, stream) != CUBLAS_STATUS_SUCCESS) {
                            continue;
                        }
                        cudaEventRecord(ev0, stream);
                        bool ok_run = true;
                        for (int r = 0; r < 3; ++r) {
                            if (cublasLtMatmul(handle, op_desc, &alpha_t,
                                    W_packed, entry.aDesc, d_x_fp4, entry.bDesc, &beta_t,
                                    Y, entry.cDesc, Y, entry.cDesc,
                                    &heurs[hi].algo, d_ws, kWsBytes, stream) != CUBLAS_STATUS_SUCCESS) {
                                ok_run = false;
                                break;
                            }
                        }
                        cudaEventRecord(ev1, stream);
                        if (!ok_run) continue;
                        if (cudaEventSynchronize(ev1) == cudaSuccess) {
                            float ms = 0.0f;
                            cudaEventElapsedTime(&ms, ev0, ev1);
                            if (ms < best_ms) {
                                best_ms = ms;
                                best_idx = hi;
                            }
                        }
                    }
                    cudaEventDestroy(ev0);
                    cudaEventDestroy(ev1);
                }
            }
            entry.algo = heurs[best_idx].algo;
            it = algo_cache.emplace(key, entry).first;
        }

        const AlgoEntry& e = it->second;
        float alpha = scale2, beta = 0.0f;
        return (cublasLtMatmul(
            handle, op_desc, &alpha,
            W_packed, e.aDesc, d_x_fp4, e.bDesc, &beta,
            Y, e.cDesc, Y, e.cDesc,
            &e.algo, d_ws, kWsBytes, stream) == CUBLAS_STATUS_SUCCESS);
#else
        (void)X; (void)W_packed; (void)W_scale; (void)w_swizzled;
        (void)Y; (void)M_valid; (void)M_pad; (void)N; (void)K; (void)scale2; (void)stream; (void)reuse_x;
        return false;
#endif
    }
};


// ============================================================================
// 4b. Multi-Slot Batched QK-Norm + RoPE + KV-Write & Gated GQA Decode Attention
//     Each batch element b in [0, B) has its own pos = d_positions[b] and
//     its own per-slot KV buffers K_cache_ptrs[b], V_cache_ptrs[b].
// ============================================================================
__global__ void glimmer_batched_qk_norm_rope_kv_write_kernel(
    float*               __restrict__ Q,
    const float*         __restrict__ K,
    const float*         __restrict__ V,
    __nv_bfloat16* const* __restrict__ K_cache_ptrs,
    __nv_bfloat16* const* __restrict__ V_cache_ptrs,
    const int*           __restrict__ d_positions,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int kv_cap, bool is_sliding, float rope_theta, float qk_eps)
{
    int h_idx = blockIdx.x;
    int b     = blockIdx.y;
    if (b >= B || h_idx >= n_q_heads + n_kv_heads) return;

    int tid = threadIdx.x;
    int half_d = head_dim >> 1;
    if (tid >= half_d) return;

    int pos = d_positions[b];
    bool is_q = (h_idx < n_q_heads);

    float x0, x1;
    if (is_q) {
        const float* qh = Q + (static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim;
        x0 = qh[tid];
        x1 = qh[tid + half_d];
    } else {
        int kh_idx = h_idx - n_q_heads;
        const float* kh = K + (static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim;
        x0 = kh[tid];
        x1 = kh[tid + half_d];
    }

    float sq = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float s_w[2];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (lane_id == 0) s_w[warp_id] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + qk_eps);

    x0 *= inv_rms;
    x1 *= inv_rms;

    if (is_sliding) {
        double inv_freq = pow(static_cast<double>(rope_theta), -static_cast<double>(2 * tid) / static_cast<double>(head_dim));
        double angle = static_cast<double>(pos) * inv_freq;
        double cd, sd;
        sincos(angle, &sd, &cd);
        float c = static_cast<float>(cd), s = static_cast<float>(sd);
        float rx0 = x0 * c - x1 * s;
        float rx1 = x1 * c + x0 * s;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qh = Q + (static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim;
        qh[tid]          = x0;
        qh[tid + half_d] = x1;
    } else {
        int kh_idx = h_idx - n_q_heads;
        int kv_slot = is_sliding ? (pos % kv_cap) : pos;
        __nv_bfloat16* kc = K_cache_ptrs[b] + (static_cast<int64_t>(kv_slot) * n_kv_heads + kh_idx) * head_dim;
        __nv_bfloat16* vc = V_cache_ptrs[b] + (static_cast<int64_t>(kv_slot) * n_kv_heads + kh_idx) * head_dim;
        const float* vh = V + (static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim;
        kc[tid]          = __float2bfloat16_rn(x0);
        kc[tid + half_d] = __float2bfloat16_rn(x1);
        vc[tid]          = __float2bfloat16_rn(vh[tid]);
        vc[tid + half_d] = __float2bfloat16_rn(vh[tid + half_d]);
    }
}

inline void launch_glimmer_batched_qk_norm_rope_kv_write(
    float* Q, const float* K, const float* V,
    __nv_bfloat16* const* K_cache_ptrs, __nv_bfloat16* const* V_cache_ptrs,
    const int* d_positions,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int kv_cap, bool is_sliding, float rope_theta, float qk_eps,
    cudaStream_t stream)
{
    dim3 grid(n_q_heads + n_kv_heads, B);
    dim3 block(head_dim >> 1);
    glimmer_batched_qk_norm_rope_kv_write_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, K_cache_ptrs, V_cache_ptrs, d_positions,
        B, n_q_heads, n_kv_heads, head_dim, kv_cap, is_sliding, rope_theta, qk_eps);
}

__global__ void glimmer_batched_attention_gated_kernel(
    const float*                __restrict__ Q,
    const float*                __restrict__ G,
    const __nv_bfloat16* const* __restrict__ K_cache_ptrs,
    const __nv_bfloat16* const* __restrict__ V_cache_ptrs,
    const int*                  __restrict__ d_positions,
    float*                      __restrict__ Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int kv_cap, bool is_sliding, int sliding_window, float attn_scale)
{
    constexpr int kWarps = 4;
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    if (b >= B || hq >= n_q_heads) return;

    int group_size = n_q_heads / n_kv_heads;
    int hkv = hq / group_size;

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;

    int pos = d_positions[b];
    int t_start = is_sliding ? max(0, pos + 1 - sliding_window) : 0;
    int t_end   = pos + 1;

    const __nv_bfloat16* K_cache = K_cache_ptrs[b];
    const __nv_bfloat16* V_cache = V_cache_ptrs[b];

    const float* q_ptr = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim;
    int d0 = lane_id * 4;
    float q0 = q_ptr[d0 + 0] * attn_scale;
    float q1 = q_ptr[d0 + 1] * attn_scale;
    float q2 = q_ptr[d0 + 2] * attn_scale;
    float q3 = q_ptr[d0 + 3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_start + warp_id; t < t_end; t += kWarps) {
        int slot = is_sliding ? (t % kv_cap) : t;
        const __nv_bfloat16* k_ptr = K_cache + (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;
        const __nv_bfloat16* v_ptr = V_cache + (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;

        const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(k_ptr);
        __nv_bfloat162 ka = k2[0], kb = k2[1];
        float2 fa = __bfloat1622float2(ka), fb = __bfloat1622float2(kb);
        float dot = q0 * fa.x + q1 * fa.y + q2 * fb.x + q3 * fb.y;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        float m_new = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float exp_cur = expf(dot - m_new);

        o0 = o0 * exp_old + exp_cur * __bfloat162float(v_ptr[0]);
        o1 = o1 * exp_old + exp_cur * __bfloat162float(v_ptr[1]);
        o2 = o2 * exp_old + exp_cur * __bfloat162float(v_ptr[2]);
        o3 = o3 * exp_old + exp_cur * __bfloat162float(v_ptr[3]);
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];

    if (lane_id == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_o[warp_id][d0 + 0] = o0;
    s_o[warp_id][d0 + 1] = o1;
    s_o[warp_id][d0 + 2] = o2;
    s_o[warp_id][d0 + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                a0 += s_o[w][d0 + 0] * sc;
                a1 += s_o[w][d0 + 1] * sc;
                a2 += s_o[w][d0 + 2] * sc;
                a3 += s_o[w][d0 + 3] * sc;
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        o_ptr[0] = (a0 * inv_l) / (1.0f + expf(-g_ptr[0]));
        o_ptr[1] = (a1 * inv_l) / (1.0f + expf(-g_ptr[1]));
        o_ptr[2] = (a2 * inv_l) / (1.0f + expf(-g_ptr[2]));
        o_ptr[3] = (a3 * inv_l) / (1.0f + expf(-g_ptr[3]));
    }
}

__global__ void glimmer_batched_attention_gated_gqa8_kernel(
    const float*                __restrict__ Q,
    const float*                __restrict__ G,
    const __nv_bfloat16* const* __restrict__ K_cache_ptrs,
    const __nv_bfloat16* const* __restrict__ V_cache_ptrs,
    const int*                  __restrict__ d_positions,
    float*                      __restrict__ Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int kv_cap, bool is_sliding, int sliding_window, float attn_scale)
{
    // 8 warps (256 threads): 8 Q heads share 1 KV head per CTA -> 8x less KV reads
    constexpr int kWarps = 8;
    constexpr int kBc = 32;
    const int hkv = blockIdx.x >> 1;
    const int hq_half = blockIdx.x & 1;
    const int b = blockIdx.y;
    if (b >= B || hkv >= n_kv_heads) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int d0 = lane_id * 4;
    const int hq = hkv * 16 + hq_half * 8 + warp_id;

    const __nv_bfloat16* K_cache = K_cache_ptrs[b];
    const __nv_bfloat16* V_cache = V_cache_ptrs[b];
    const int pos = d_positions[b];
    const int t_start = is_sliding ? max(0, pos + 1 - sliding_window) : 0;
    const int t_end = pos + 1;

    const float* q_ptr = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
    const float q0 = q_ptr[0] * attn_scale;
    const float q1 = q_ptr[1] * attn_scale;
    const float q2 = q_ptr[2] * attn_scale;
    const float q3 = q_ptr[3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    __shared__ __nv_bfloat16 s_K[kBc][128];
    __shared__ __nv_bfloat16 s_V[kBc][128];

    for (int t0 = t_start; t0 < t_end; t0 += kBc) {
        const int tile_cnt = min(kBc, t_end - t0);
        #pragma unroll
        for (int tk = warp_id; tk < tile_cnt; tk += kWarps) {
            const int t = t0 + tk;
            const int slot = is_sliding ? (t % kv_cap) : t;
            const int64_t off = (static_cast<int64_t>(slot) * n_kv_heads + hkv) * head_dim + d0;
            *reinterpret_cast<uint2*>(&s_K[tk][d0]) = *reinterpret_cast<const uint2*>(K_cache + off);
            *reinterpret_cast<uint2*>(&s_V[tk][d0]) = *reinterpret_cast<const uint2*>(V_cache + off);
        }
        __syncthreads();

        for (int tk = 0; tk < tile_cnt; ++tk) {
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&s_K[tk][d0]);
            const float2 ka = __bfloat1622float2(k2[0]);
            const float2 kb = __bfloat1622float2(k2[1]);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&s_V[tk][d0]);
            const float2 va = __bfloat1622float2(v2[0]);
            const float2 vb = __bfloat1622float2(v2[1]);

            float dot = q0 * ka.x + q1 * ka.y + q2 * kb.x + q3 * kb.y;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float m_new = fmaxf(m_w, dot);
            const float exp_old = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
            const float exp_cur = __expf(dot - m_new);
            o0 = o0 * exp_old + exp_cur * va.x;
            o1 = o1 * exp_old + exp_cur * va.y;
            o2 = o2 * exp_old + exp_cur * vb.x;
            o3 = o3 * exp_old + exp_cur * vb.y;
            l_w = l_w * exp_old + exp_cur;
            m_w = m_new;
        }
        __syncthreads();
    }

    const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
    float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
    o_ptr[0] = (o0 * inv_l) / (1.0f + __expf(-g_ptr[0]));
    o_ptr[1] = (o1 * inv_l) / (1.0f + __expf(-g_ptr[1]));
    o_ptr[2] = (o2 * inv_l) / (1.0f + __expf(-g_ptr[2]));
    o_ptr[3] = (o3 * inv_l) / (1.0f + __expf(-g_ptr[3]));
}

inline void launch_glimmer_batched_attention_gated(
    const float* Q, const float* G,
    const __nv_bfloat16* const* K_cache_ptrs, const __nv_bfloat16* const* V_cache_ptrs,
    const int* d_positions,
    float* Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int kv_cap, bool is_sliding, int sliding_window, float attn_scale,
    cudaStream_t stream)
{
    if (head_dim == 128 && n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16) {
        dim3 grid(n_kv_heads * 2, B);
        dim3 block(256);
        glimmer_batched_attention_gated_gqa8_kernel<<<grid, block, 0, stream>>>(
            Q, G, K_cache_ptrs, V_cache_ptrs, d_positions, Out,
            B, n_q_heads, n_kv_heads, head_dim, kv_cap, is_sliding, sliding_window, attn_scale);
        return;
    }
    dim3 grid(n_q_heads, B);
    dim3 block(128);
    glimmer_batched_attention_gated_kernel<<<grid, block, 0, stream>>>(
        Q, G, K_cache_ptrs, V_cache_ptrs, d_positions, Out,
        B, n_q_heads, n_kv_heads, head_dim, kv_cap, is_sliding, sliding_window, attn_scale);
}


// ============================================================================
// 4c. Native FP8 E4M3 KV-Cache Kernels (per-token-head dynamic FP32 scale)
//     Halves KV footprint & attention memory bandwidth with near-BF16 parity.
// ============================================================================
__global__ void glimmer_qk_norm_rope_kv_write_fp8_kernel(
    float*       __restrict__ Q,        // [B, 32, 128]
    const float* __restrict__ K,        // [B, 2, 128]
    const float* __restrict__ V,        // [B, 2, 128]
    uint8_t*     __restrict__ K_cache,  // [kv_cap, 2, 128] FP8 E4M3
    uint8_t*     __restrict__ V_cache,  // [kv_cap, 2, 128] FP8 E4M3
    float*       __restrict__ K_scale,  // [kv_cap, 2] FP32
    float*       __restrict__ V_scale,  // [kv_cap, 2] FP32
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, int kv_cap, bool is_sliding, float rope_theta, float qk_eps, const int* d_pos_start = nullptr)
{
    int h_idx = blockIdx.x;
    int b     = blockIdx.y;
    if (b >= B) return;

    int half_d = head_dim >> 1; // 64
    int tid = threadIdx.x;
    if (tid >= half_d) return;

    int pos = (d_pos_start ? d_pos_start[0] : pos_start) + b;
    bool is_q = (h_idx < n_q_heads);

    float x0, x1;
    if (is_q) {
        float* qh = Q + (static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim;
        x0 = qh[tid];
        x1 = qh[tid + half_d];
    } else {
        int kh_idx = h_idx - n_q_heads;
        const float* kh = K + (static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim;
        x0 = kh[tid];
        x1 = kh[tid + half_d];
    }

    float sq = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float s_w[2];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (lane_id == 0) s_w[warp_id] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + qk_eps);

    x0 *= inv_rms;
    x1 *= inv_rms;

    if (is_sliding) {
        double inv_freq = pow(static_cast<double>(rope_theta), -static_cast<double>(2 * tid) / static_cast<double>(head_dim));
        double angle = static_cast<double>(pos) * inv_freq;
        double cd, sd;
        sincos(angle, &sd, &cd);
        float c = static_cast<float>(cd), s = static_cast<float>(sd);
        float rx0 = x0 * c - x1 * s;
        float rx1 = x1 * c + x0 * s;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qh = Q + (static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim;
        qh[tid]          = x0;
        qh[tid + half_d] = x1;
    } else {
        int kh_idx = h_idx - n_q_heads;
        int kv_slot = is_sliding ? (pos % kv_cap) : pos;
        int64_t head_base = static_cast<int64_t>(kv_slot) * n_kv_heads + kh_idx;
        uint8_t* kc = K_cache + head_base * head_dim;
        uint8_t* vc = V_cache + head_base * head_dim;
        const float* vh = V + (static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim;
        float v0 = vh[tid];
        float v1 = vh[tid + half_d];

        float k_abs = fmaxf(fabsf(x0), fabsf(x1));
        float v_abs = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, off));
            v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, off));
        }
        __shared__ float s_kmax[2];
        __shared__ float s_vmax[2];
        if (lane_id == 0) {
            s_kmax[warp_id] = k_abs;
            s_vmax[warp_id] = v_abs;
        }
        __syncthreads();
        float ks = fmaxf(fmaxf(s_kmax[0], s_kmax[1]) / 448.0f, 1e-6f);
        float vs = fmaxf(fmaxf(s_vmax[0], s_vmax[1]) / 448.0f, 1e-6f);
        float k_inv = 1.0f / ks;
        float v_inv = 1.0f / vs;

        kc[tid]          = gemma4::f32_to_fp8_e4m3(x0 * k_inv);
        kc[tid + half_d] = gemma4::f32_to_fp8_e4m3(x1 * k_inv);
        vc[tid]          = gemma4::f32_to_fp8_e4m3(v0 * v_inv);
        vc[tid + half_d] = gemma4::f32_to_fp8_e4m3(v1 * v_inv);
        if (tid == 0) {
            K_scale[head_base] = ks;
            V_scale[head_base] = vs;
        }
    }
}

inline void launch_glimmer_qk_norm_rope_kv_write_fp8(
    float* Q, const float* K, const float* V,
    uint8_t* K_cache, uint8_t* V_cache, float* K_scale, float* V_scale,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, int kv_cap, bool is_sliding, float rope_theta, float qk_eps,
    cudaStream_t stream, const int* d_pos_start = nullptr)
{
    dim3 grid(n_q_heads + n_kv_heads, B);
    dim3 block(head_dim >> 1);
    glimmer_qk_norm_rope_kv_write_fp8_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, K_cache, V_cache, K_scale, V_scale,
        B, n_q_heads, n_kv_heads, head_dim,
        pos_start, kv_cap, is_sliding, rope_theta, qk_eps, d_pos_start);
}

__global__ void glimmer_attention_gated_fp8_kernel(
    const float*   __restrict__ Q,
    const float*   __restrict__ G,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const float*   __restrict__ K_scale,
    const float*   __restrict__ V_scale,
    float*         __restrict__ Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, int kv_cap, bool is_sliding, int sliding_window, float attn_scale, const int* d_pos_start = nullptr)
{
    constexpr int kWarps = 4;
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    if (b >= B || hq >= n_q_heads) return;

    int group_size = n_q_heads / n_kv_heads;
    int hkv = hq / group_size;

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;

    int pos = (d_pos_start ? d_pos_start[0] : pos_start) + b;
    int t_start = is_sliding ? max(0, pos + 1 - sliding_window) : 0;
    int t_end   = pos + 1;

    const float* q_ptr = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim;
    int d0 = lane_id * 4;
    float q0 = q_ptr[d0 + 0] * attn_scale;
    float q1 = q_ptr[d0 + 1] * attn_scale;
    float q2 = q_ptr[d0 + 2] * attn_scale;
    float q3 = q_ptr[d0 + 3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_start + warp_id; t < t_end; t += kWarps) {
        int slot = is_sliding ? (t % kv_cap) : t;
        int64_t head_base = static_cast<int64_t>(slot) * n_kv_heads + hkv;
        const uint8_t* k_ptr = K_cache + head_base * head_dim + d0;
        const uint8_t* v_ptr = V_cache + head_base * head_dim + d0;

        uchar4 k4 = *reinterpret_cast<const uchar4*>(k_ptr);
        float dot = q0 * gemma4::fp8_e4m3_to_f32(k4.x)
                  + q1 * gemma4::fp8_e4m3_to_f32(k4.y)
                  + q2 * gemma4::fp8_e4m3_to_f32(k4.z)
                  + q3 * gemma4::fp8_e4m3_to_f32(k4.w);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        dot *= K_scale[head_base];

        float m_new = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float exp_cur = expf(dot - m_new);
        float exp_v = exp_cur * V_scale[head_base];

        uchar4 v4 = *reinterpret_cast<const uchar4*>(v_ptr);
        o0 = o0 * exp_old + exp_v * gemma4::fp8_e4m3_to_f32(v4.x);
        o1 = o1 * exp_old + exp_v * gemma4::fp8_e4m3_to_f32(v4.y);
        o2 = o2 * exp_old + exp_v * gemma4::fp8_e4m3_to_f32(v4.z);
        o3 = o3 * exp_old + exp_v * gemma4::fp8_e4m3_to_f32(v4.w);
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];

    if (lane_id == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_o[warp_id][d0 + 0] = o0;
    s_o[warp_id][d0 + 1] = o1;
    s_o[warp_id][d0 + 2] = o2;
    s_o[warp_id][d0 + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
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
        const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        o_ptr[0] = (fo0 * inv_l) / (1.0f + expf(-g_ptr[0]));
        o_ptr[1] = (fo1 * inv_l) / (1.0f + expf(-g_ptr[1]));
        o_ptr[2] = (fo2 * inv_l) / (1.0f + expf(-g_ptr[2]));
        o_ptr[3] = (fo3 * inv_l) / (1.0f + expf(-g_ptr[3]));
    }
}

inline void launch_glimmer_attention_gated_fp8(
    const float* Q, const float* G,
    const uint8_t* K_cache, const uint8_t* V_cache,
    const float* K_scale, const float* V_scale,
    float* Out, int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, int kv_cap, bool is_sliding, int sliding_window, float attn_scale,
    cudaStream_t stream, const int* d_pos_start = nullptr)
{
    dim3 grid(n_q_heads, B);
    dim3 block(128);
    glimmer_attention_gated_fp8_kernel<<<grid, block, 0, stream>>>(
        Q, G, K_cache, V_cache, K_scale, V_scale, Out,
        B, n_q_heads, n_kv_heads, head_dim,
        pos_start, kv_cap, is_sliding, sliding_window, attn_scale, d_pos_start);
}

__global__ void glimmer_batched_qk_norm_rope_kv_write_fp8_kernel(
    float*          __restrict__ Q,
    const float*    __restrict__ K,
    const float*    __restrict__ V,
    uint8_t* const* __restrict__ K_cache_ptrs,
    uint8_t* const* __restrict__ V_cache_ptrs,
    float* const*   __restrict__ K_scale_ptrs,
    float* const*   __restrict__ V_scale_ptrs,
    const int*      __restrict__ d_positions,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int kv_cap, bool is_sliding, float rope_theta, float qk_eps)
{
    int h_idx = blockIdx.x;
    int b     = blockIdx.y;
    if (b >= B || h_idx >= n_q_heads + n_kv_heads) return;

    int tid = threadIdx.x;
    int half_d = head_dim >> 1;
    if (tid >= half_d) return;

    int pos = d_positions[b];
    bool is_q = (h_idx < n_q_heads);

    float x0, x1;
    if (is_q) {
        const float* qh = Q + (static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim;
        x0 = qh[tid];
        x1 = qh[tid + half_d];
    } else {
        int kh_idx = h_idx - n_q_heads;
        const float* kh = K + (static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim;
        x0 = kh[tid];
        x1 = kh[tid + half_d];
    }

    float sq = x0 * x0 + x1 * x1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float s_w[2];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (lane_id == 0) s_w[warp_id] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(head_dim) + qk_eps);

    x0 *= inv_rms;
    x1 *= inv_rms;

    if (is_sliding) {
        double inv_freq = pow(static_cast<double>(rope_theta), -static_cast<double>(2 * tid) / static_cast<double>(head_dim));
        double angle = static_cast<double>(pos) * inv_freq;
        double cd, sd;
        sincos(angle, &sd, &cd);
        float c = static_cast<float>(cd), s = static_cast<float>(sd);
        float rx0 = x0 * c - x1 * s;
        float rx1 = x1 * c + x0 * s;
        x0 = rx0;
        x1 = rx1;
    }

    if (is_q) {
        float* qh = Q + (static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim;
        qh[tid]          = x0;
        qh[tid + half_d] = x1;
    } else {
        int kh_idx = h_idx - n_q_heads;
        int kv_slot = is_sliding ? (pos % kv_cap) : pos;
        int64_t head_base = static_cast<int64_t>(kv_slot) * n_kv_heads + kh_idx;
        uint8_t* kc = K_cache_ptrs[b] + head_base * head_dim;
        uint8_t* vc = V_cache_ptrs[b] + head_base * head_dim;
        const float* vh = V + (static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim;
        float v0 = vh[tid];
        float v1 = vh[tid + half_d];

        float k_abs = fmaxf(fabsf(x0), fabsf(x1));
        float v_abs = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, off));
            v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, off));
        }
        __shared__ float s_kmax[2];
        __shared__ float s_vmax[2];
        if (lane_id == 0) {
            s_kmax[warp_id] = k_abs;
            s_vmax[warp_id] = v_abs;
        }
        __syncthreads();
        float ks = fmaxf(fmaxf(s_kmax[0], s_kmax[1]) / 448.0f, 1e-6f);
        float vs = fmaxf(fmaxf(s_vmax[0], s_vmax[1]) / 448.0f, 1e-6f);
        float k_inv = 1.0f / ks;
        float v_inv = 1.0f / vs;

        kc[tid]          = gemma4::f32_to_fp8_e4m3(x0 * k_inv);
        kc[tid + half_d] = gemma4::f32_to_fp8_e4m3(x1 * k_inv);
        vc[tid]          = gemma4::f32_to_fp8_e4m3(v0 * v_inv);
        vc[tid + half_d] = gemma4::f32_to_fp8_e4m3(v1 * v_inv);
        if (tid == 0) {
            K_scale_ptrs[b][head_base] = ks;
            V_scale_ptrs[b][head_base] = vs;
        }
    }
}

inline void launch_glimmer_batched_qk_norm_rope_kv_write_fp8(
    float* Q, const float* K, const float* V,
    uint8_t* const* K_cache_ptrs, uint8_t* const* V_cache_ptrs,
    float* const* K_scale_ptrs, float* const* V_scale_ptrs,
    const int* d_positions,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int kv_cap, bool is_sliding, float rope_theta, float qk_eps,
    cudaStream_t stream)
{
    dim3 grid(n_q_heads + n_kv_heads, B);
    dim3 block(head_dim >> 1);
    glimmer_batched_qk_norm_rope_kv_write_fp8_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, K_cache_ptrs, V_cache_ptrs, K_scale_ptrs, V_scale_ptrs, d_positions,
        B, n_q_heads, n_kv_heads, head_dim, kv_cap, is_sliding, rope_theta, qk_eps);
}

__global__ void glimmer_batched_attention_gated_fp8_kernel(
    const float*          __restrict__ Q,
    const float*          __restrict__ G,
    const uint8_t* const* __restrict__ K_cache_ptrs,
    const uint8_t* const* __restrict__ V_cache_ptrs,
    const float* const*   __restrict__ K_scale_ptrs,
    const float* const*   __restrict__ V_scale_ptrs,
    const int*            __restrict__ d_positions,
    float*                __restrict__ Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int kv_cap, bool is_sliding, int sliding_window, float attn_scale)
{
    constexpr int kWarps = 4;
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    if (b >= B || hq >= n_q_heads) return;

    int group_size = n_q_heads / n_kv_heads;
    int hkv = hq / group_size;

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;

    int pos = d_positions[b];
    int t_start = is_sliding ? max(0, pos + 1 - sliding_window) : 0;
    int t_end   = pos + 1;

    const uint8_t* K_cache = K_cache_ptrs[b];
    const uint8_t* V_cache = V_cache_ptrs[b];
    const float*   K_scale = K_scale_ptrs[b];
    const float*   V_scale = V_scale_ptrs[b];

    const float* q_ptr = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim;
    int d0 = lane_id * 4;
    float q0 = q_ptr[d0 + 0] * attn_scale;
    float q1 = q_ptr[d0 + 1] * attn_scale;
    float q2 = q_ptr[d0 + 2] * attn_scale;
    float q3 = q_ptr[d0 + 3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = t_start + warp_id; t < t_end; t += kWarps) {
        int slot = is_sliding ? (t % kv_cap) : t;
        int64_t head_base = static_cast<int64_t>(slot) * n_kv_heads + hkv;
        const uint8_t* k_ptr = K_cache + head_base * head_dim + d0;
        const uint8_t* v_ptr = V_cache + head_base * head_dim + d0;

        uchar4 k4 = *reinterpret_cast<const uchar4*>(k_ptr);
        float dot = q0 * gemma4::fp8_e4m3_to_f32(k4.x)
                  + q1 * gemma4::fp8_e4m3_to_f32(k4.y)
                  + q2 * gemma4::fp8_e4m3_to_f32(k4.z)
                  + q3 * gemma4::fp8_e4m3_to_f32(k4.w);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        dot *= K_scale[head_base];

        float m_new = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float exp_cur = expf(dot - m_new);
        float exp_v = exp_cur * V_scale[head_base];

        uchar4 v4 = *reinterpret_cast<const uchar4*>(v_ptr);
        o0 = o0 * exp_old + exp_v * gemma4::fp8_e4m3_to_f32(v4.x);
        o1 = o1 * exp_old + exp_v * gemma4::fp8_e4m3_to_f32(v4.y);
        o2 = o2 * exp_old + exp_v * gemma4::fp8_e4m3_to_f32(v4.z);
        o3 = o3 * exp_old + exp_v * gemma4::fp8_e4m3_to_f32(v4.w);
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];

    if (lane_id == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_o[warp_id][d0 + 0] = o0;
    s_o[warp_id][d0 + 1] = o1;
    s_o[warp_id][d0 + 2] = o2;
    s_o[warp_id][d0 + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                a0 += s_o[w][d0 + 0] * sc;
                a1 += s_o[w][d0 + 1] * sc;
                a2 += s_o[w][d0 + 2] * sc;
                a3 += s_o[w][d0 + 3] * sc;
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        o_ptr[0] = (a0 * inv_l) / (1.0f + expf(-g_ptr[0]));
        o_ptr[1] = (a1 * inv_l) / (1.0f + expf(-g_ptr[1]));
        o_ptr[2] = (a2 * inv_l) / (1.0f + expf(-g_ptr[2]));
        o_ptr[3] = (a3 * inv_l) / (1.0f + expf(-g_ptr[3]));
    }
}

inline void launch_glimmer_batched_attention_gated_fp8(
    const float* Q, const float* G,
    const uint8_t* const* K_cache_ptrs, const uint8_t* const* V_cache_ptrs,
    const float* const* K_scale_ptrs, const float* const* V_scale_ptrs,
    const int* d_positions,
    float* Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int kv_cap, bool is_sliding, int sliding_window, float attn_scale,
    cudaStream_t stream)
{
    dim3 grid(n_q_heads, B);
    dim3 block(128);
    glimmer_batched_attention_gated_fp8_kernel<<<grid, block, 0, stream>>>(
        Q, G, K_cache_ptrs, V_cache_ptrs, K_scale_ptrs, V_scale_ptrs, d_positions, Out,
        B, n_q_heads, n_kv_heads, head_dim, kv_cap, is_sliding, sliding_window, attn_scale);
}


// ============================================================================
// 11. Mixed NVFP4 (1x16 E2M1 + E4M3 block scale, no tensor scale) Global KV
//     Matches Meta's official Muse Glimmer 1.5 recipe:
//     39 SWA-2048 layers stay BF16, 13 Global NoPE layers use NVFP4 1x16 KV
//     (144 B/cell = 3.66 KiB/pos across all 13 global layers, -43% vs FP8).
// ============================================================================
__device__ __forceinline__ uint32_t glimmer_f32_to_e2m1_rn(float x) {
    uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    // Exact ties-to-even thresholds for E2M1 magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}
    uint32_t mag = (ax <= 0.25f) ? 0u :
                   (ax <  0.75f) ? 1u :
                   (ax <= 1.25f) ? 2u :
                   (ax <  1.75f) ? 3u :
                   (ax <= 2.50f) ? 4u :
                   (ax <  3.50f) ? 5u :
                   (ax <= 5.00f) ? 6u : 7u;
    return sign | mag;
}

__global__ void glimmer_qk_norm_kv_write_nvfp4_kernel(
    float*       __restrict__ Q,        // [B, 32, 128]
    const float* __restrict__ K,        // [B, 2, 128]
    const float* __restrict__ V,        // [B, 2, 128]
    uint8_t*     __restrict__ K_cache,  // [kv_cap, 2, 64] packed E2M1
    uint8_t*     __restrict__ V_cache,  // [kv_cap, 2, 64] packed E2M1
    uint8_t*     __restrict__ K_scale,  // [kv_cap, 2, 8] FP8 E4M3
    uint8_t*     __restrict__ V_scale,  // [kv_cap, 2, 8] FP8 E4M3
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, float qk_eps, const int* d_pos_start = nullptr)
{
    int h_idx = blockIdx.x;
    int b     = blockIdx.y;
    if (b >= B) return;

    int tid = threadIdx.x;
    if (tid >= head_dim) return;

    int pos = (d_pos_start ? d_pos_start[0] : pos_start) + b;
    bool is_q = (h_idx < n_q_heads);

    float x;
    if (is_q) {
        x = Q[(static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim + tid];
    } else {
        int kh_idx = h_idx - n_q_heads;
        x = K[(static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim + tid];
    }

    float sq = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float s_w[4];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (lane_id == 0) s_w[warp_id] = sq;
    __syncthreads();
    float total_sq = s_w[0] + s_w[1] + s_w[2] + s_w[3];
    float inv_rms = rsqrtf(total_sq / static_cast<float>(head_dim) + qk_eps);
    x *= inv_rms;

    if (is_q) {
        Q[(static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim + tid] = x;
    } else {
        int kh_idx = h_idx - n_q_heads;
        int64_t head_base = static_cast<int64_t>(pos) * n_kv_heads + kh_idx;
        float v = V[(static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim + tid];

        float k_abs = fabsf(x);
        float v_abs = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, off));
            v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, off));
        }

        uint8_t ks_u8 = gemma4::f32_to_fp8_e4m3(fmaxf(k_abs / 6.0f, 1e-6f));
        uint8_t vs_u8 = gemma4::f32_to_fp8_e4m3(fmaxf(v_abs / 6.0f, 1e-6f));
        float ks = gemma4::fp8_e4m3_to_f32(ks_u8);
        float vs = gemma4::fp8_e4m3_to_f32(vs_u8);
        if (ks < 1e-6f) ks = 1e-6f;
        if (vs < 1e-6f) vs = 1e-6f;

        uint32_t kq = glimmer_f32_to_e2m1_rn(x / ks);
        uint32_t vq = glimmer_f32_to_e2m1_rn(v / vs);
        uint32_t kq_hi = __shfl_down_sync(0xffffffffu, kq, 1);
        uint32_t vq_hi = __shfl_down_sync(0xffffffffu, vq, 1);

        int half_d = head_dim >> 1;
        int n_blk16 = head_dim >> 4;
        if ((tid & 1) == 0) {
            K_cache[head_base * half_d + (tid >> 1)] = static_cast<uint8_t>((kq & 0xfu) | ((kq_hi & 0xfu) << 4));
            V_cache[head_base * half_d + (tid >> 1)] = static_cast<uint8_t>((vq & 0xfu) | ((vq_hi & 0xfu) << 4));
        }
        if ((tid & 15) == 0) {
            int grp = tid >> 4;
            K_scale[head_base * n_blk16 + grp] = ks_u8;
            V_scale[head_base * n_blk16 + grp] = vs_u8;
        }
    }
}

inline void launch_glimmer_qk_norm_kv_write_nvfp4(
    float* Q, const float* K, const float* V,
    uint8_t* K_cache, uint8_t* V_cache, uint8_t* K_scale, uint8_t* V_scale,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, float qk_eps,
    cudaStream_t stream, const int* d_pos_start = nullptr)
{
    dim3 grid(n_q_heads + n_kv_heads, B);
    dim3 block(head_dim);
    glimmer_qk_norm_kv_write_nvfp4_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, K_cache, V_cache, K_scale, V_scale,
        B, n_q_heads, n_kv_heads, head_dim, pos_start, qk_eps, d_pos_start);
}

__global__ void glimmer_attention_gated_nvfp4_kernel(
    const float*   __restrict__ Q,
    const float*   __restrict__ G,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const uint8_t* __restrict__ K_scale,
    const uint8_t* __restrict__ V_scale,
    float*         __restrict__ Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, float attn_scale, const int* d_pos_start = nullptr)
{
    constexpr int kWarps = 4;
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    if (b >= B || hq >= n_q_heads) return;

    int group_size = n_q_heads / n_kv_heads;
    int hkv = hq / group_size;

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int grp     = lane_id >> 2; // 0..7 (4 lanes * 4 channels = 16 channels per NVFP4 block)
    int half_d  = head_dim >> 1;
    int n_blk16 = head_dim >> 4;

    int pos   = (d_pos_start ? d_pos_start[0] : pos_start) + b;
    int t_end = pos + 1;

    const float* q_ptr = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim;
    int d0 = lane_id * 4;
    float q0 = q_ptr[d0 + 0] * attn_scale;
    float q1 = q_ptr[d0 + 1] * attn_scale;
    float q2 = q_ptr[d0 + 2] * attn_scale;
    float q3 = q_ptr[d0 + 3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = warp_id; t < t_end; t += kWarps) {
        int64_t head_base = static_cast<int64_t>(t) * n_kv_heads + hkv;
        const uchar2 k2 = *reinterpret_cast<const uchar2*>(K_cache + head_base * half_d + (lane_id << 1));
        float ks = gemma4::fp8_e4m3_to_f32(K_scale[head_base * n_blk16 + grp]);

        float dot = (q0 * gemma4::e2m1_nibble_to_f32(k2.x & 0xfu)
                   + q1 * gemma4::e2m1_nibble_to_f32(k2.x >> 4)
                   + q2 * gemma4::e2m1_nibble_to_f32(k2.y & 0xfu)
                   + q3 * gemma4::e2m1_nibble_to_f32(k2.y >> 4)) * ks;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        float m_new = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float exp_cur = expf(dot - m_new);

        const uchar2 v2 = *reinterpret_cast<const uchar2*>(V_cache + head_base * half_d + (lane_id << 1));
        float exp_v = exp_cur * gemma4::fp8_e4m3_to_f32(V_scale[head_base * n_blk16 + grp]);
        o0 = o0 * exp_old + exp_v * gemma4::e2m1_nibble_to_f32(v2.x & 0xfu);
        o1 = o1 * exp_old + exp_v * gemma4::e2m1_nibble_to_f32(v2.x >> 4);
        o2 = o2 * exp_old + exp_v * gemma4::e2m1_nibble_to_f32(v2.y & 0xfu);
        o3 = o3 * exp_old + exp_v * gemma4::e2m1_nibble_to_f32(v2.y >> 4);
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];

    if (lane_id == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_o[warp_id][d0 + 0] = o0;
    s_o[warp_id][d0 + 1] = o1;
    s_o[warp_id][d0 + 2] = o2;
    s_o[warp_id][d0 + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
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
        const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        o_ptr[0] = (fo0 * inv_l) / (1.0f + expf(-g_ptr[0]));
        o_ptr[1] = (fo1 * inv_l) / (1.0f + expf(-g_ptr[1]));
        o_ptr[2] = (fo2 * inv_l) / (1.0f + expf(-g_ptr[2]));
        o_ptr[3] = (fo3 * inv_l) / (1.0f + expf(-g_ptr[3]));
    }
}

__global__ void glimmer_attention_gated_nvfp4_tiled_kernel(
    const float*   __restrict__ Q,
    const float*   __restrict__ G,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const uint8_t* __restrict__ K_scale,
    const uint8_t* __restrict__ V_scale,
    float*         __restrict__ Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, float attn_scale, const int* d_pos_start = nullptr)
{
    // 8 warps (256 threads): each warp owns 1 Q head x 4 query tokens (32 Q rows/CTA sharing 1 KV head).
    // Loads Bc=32 KV tokens once per tile into shared memory -> 32x reduction in HBM KV traffic & NVFP4 dequant.
    constexpr int kWarps = 8;
    constexpr int kBr = 4;
    constexpr int kBc = 32;
    const int hkv = blockIdx.x >> 1;
    const int hq_half = blockIdx.x & 1;
    const int b_base = blockIdx.y * kBr;
    if (b_base >= B || hkv >= n_kv_heads) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int grp = lane_id >> 2;
    const int d0 = lane_id * 4;
    const int half_d = head_dim >> 1;
    const int n_blk16 = head_dim >> 4;
    const int hq = hkv * 16 + hq_half * 8 + warp_id;
    const int base_pos = d_pos_start ? d_pos_start[0] : pos_start;

    float qv[kBr][4];
    float ov[kBr][4];
    float mv[kBr];
    float lv[kBr];
    int pos_q[kBr];
    int max_pos = -1;

    #pragma unroll
    for (int r = 0; r < kBr; ++r) {
        const int b = b_base + r;
        mv[r] = -1e30f;
        lv[r] = 0.0f;
        ov[r][0] = ov[r][1] = ov[r][2] = ov[r][3] = 0.0f;
        if (b < B) {
            pos_q[r] = base_pos + b;
            if (pos_q[r] > max_pos) max_pos = pos_q[r];
            const float* qp = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
            qv[r][0] = qp[0] * attn_scale;
            qv[r][1] = qp[1] * attn_scale;
            qv[r][2] = qp[2] * attn_scale;
            qv[r][3] = qp[3] * attn_scale;
        } else {
            pos_q[r] = -1;
            qv[r][0] = qv[r][1] = qv[r][2] = qv[r][3] = 0.0f;
        }
    }

    __shared__ float s_K[kBc][128];
    __shared__ float s_V[kBc][128];

    const int t_limit = max_pos + 1;
    for (int t0 = 0; t0 < t_limit; t0 += kBc) {
        const int tile_cnt = min(kBc, t_limit - t0);
        // Cooperatively load & dequantize Bc=32 KV tokens (each warp loads 4 tokens)
        #pragma unroll
        for (int tk = warp_id; tk < tile_cnt; tk += kWarps) {
            const int t = t0 + tk;
            const int64_t head_base = static_cast<int64_t>(t) * n_kv_heads + hkv;
            const uchar2 k2 = *reinterpret_cast<const uchar2*>(K_cache + head_base * half_d + (lane_id << 1));
            const float ks = gemma4::fp8_e4m3_to_f32(K_scale[head_base * n_blk16 + grp]);
            s_K[tk][d0 + 0] = gemma4::e2m1_nibble_to_f32(k2.x & 0xfu) * ks;
            s_K[tk][d0 + 1] = gemma4::e2m1_nibble_to_f32(k2.x >> 4)   * ks;
            s_K[tk][d0 + 2] = gemma4::e2m1_nibble_to_f32(k2.y & 0xfu) * ks;
            s_K[tk][d0 + 3] = gemma4::e2m1_nibble_to_f32(k2.y >> 4)   * ks;

            const uchar2 v2 = *reinterpret_cast<const uchar2*>(V_cache + head_base * half_d + (lane_id << 1));
            const float vs = gemma4::fp8_e4m3_to_f32(V_scale[head_base * n_blk16 + grp]);
            s_V[tk][d0 + 0] = gemma4::e2m1_nibble_to_f32(v2.x & 0xfu) * vs;
            s_V[tk][d0 + 1] = gemma4::e2m1_nibble_to_f32(v2.x >> 4)   * vs;
            s_V[tk][d0 + 2] = gemma4::e2m1_nibble_to_f32(v2.y & 0xfu) * vs;
            s_V[tk][d0 + 3] = gemma4::e2m1_nibble_to_f32(v2.y >> 4)   * vs;
        }
        __syncthreads();

        for (int tk = 0; tk < tile_cnt; ++tk) {
            const int t = t0 + tk;
            const float k0 = s_K[tk][d0 + 0];
            const float k1 = s_K[tk][d0 + 1];
            const float k2f = s_K[tk][d0 + 2];
            const float k3 = s_K[tk][d0 + 3];
            const float v0 = s_V[tk][d0 + 0];
            const float v1 = s_V[tk][d0 + 1];
            const float v2f = s_V[tk][d0 + 2];
            const float v3 = s_V[tk][d0 + 3];

            #pragma unroll
            for (int r = 0; r < kBr; ++r) {
                if (t <= pos_q[r]) {
                    float dot = qv[r][0] * k0 + qv[r][1] * k1 + qv[r][2] * k2f + qv[r][3] * k3;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    }
                    const float m_new = fmaxf(mv[r], dot);
                    const float exp_old = (lv[r] > 0.0f) ? __expf(mv[r] - m_new) : 0.0f;
                    const float exp_cur = __expf(dot - m_new);
                    ov[r][0] = ov[r][0] * exp_old + exp_cur * v0;
                    ov[r][1] = ov[r][1] * exp_old + exp_cur * v1;
                    ov[r][2] = ov[r][2] * exp_old + exp_cur * v2f;
                    ov[r][3] = ov[r][3] * exp_old + exp_cur * v3;
                    lv[r] = lv[r] * exp_old + exp_cur;
                    mv[r] = m_new;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < kBr; ++r) {
        const int b = b_base + r;
        if (b < B) {
            const float inv_l = (lv[r] > 0.0f) ? (1.0f / lv[r]) : 0.0f;
            const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
            float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
            o_ptr[0] = (ov[r][0] * inv_l) / (1.0f + __expf(-g_ptr[0]));
            o_ptr[1] = (ov[r][1] * inv_l) / (1.0f + __expf(-g_ptr[1]));
            o_ptr[2] = (ov[r][2] * inv_l) / (1.0f + __expf(-g_ptr[2]));
            o_ptr[3] = (ov[r][3] * inv_l) / (1.0f + __expf(-g_ptr[3]));
        }
    }
}

inline void launch_glimmer_attention_gated_nvfp4(
    const float* Q, const float* G,
    const uint8_t* K_cache, const uint8_t* V_cache,
    const uint8_t* K_scale, const uint8_t* V_scale,
    float* Out, int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_start, float attn_scale,
    cudaStream_t stream, const int* d_pos_start = nullptr)
{
    if (B >= 4 && head_dim == 128 && n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16) {
        dim3 grid(n_kv_heads * 2, (B + 3) / 4);
        dim3 block(256);
        glimmer_attention_gated_nvfp4_tiled_kernel<<<grid, block, 0, stream>>>(
            Q, G, K_cache, V_cache, K_scale, V_scale, Out,
            B, n_q_heads, n_kv_heads, head_dim, pos_start, attn_scale, d_pos_start);
        return;
    }
    dim3 grid(n_q_heads, B);
    dim3 block(128);
    glimmer_attention_gated_nvfp4_kernel<<<grid, block, 0, stream>>>(
        Q, G, K_cache, V_cache, K_scale, V_scale, Out,
        B, n_q_heads, n_kv_heads, head_dim, pos_start, attn_scale, d_pos_start);
}

__global__ void glimmer_batched_qk_norm_kv_write_nvfp4_kernel(
    float*            __restrict__ Q,
    const float*      __restrict__ K,
    const float*      __restrict__ V,
    uint8_t* const*   __restrict__ K_cache_ptrs,
    uint8_t* const*   __restrict__ V_cache_ptrs,
    uint8_t* const*   __restrict__ K_scale_ptrs,
    uint8_t* const*   __restrict__ V_scale_ptrs,
    const int*        __restrict__ d_positions,
    int B, int n_q_heads, int n_kv_heads, int head_dim, float qk_eps)
{
    int h_idx = blockIdx.x;
    int b     = blockIdx.y;
    if (b >= B) return;

    int tid = threadIdx.x;
    if (tid >= head_dim) return;

    int pos = d_positions[b];
    bool is_q = (h_idx < n_q_heads);

    float x;
    if (is_q) {
        x = Q[(static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim + tid];
    } else {
        int kh_idx = h_idx - n_q_heads;
        x = K[(static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim + tid];
    }

    float sq = x * x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    __shared__ float s_w[4];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    if (lane_id == 0) s_w[warp_id] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1] + s_w[2] + s_w[3]) / static_cast<float>(head_dim) + qk_eps);
    x *= inv_rms;

    if (is_q) {
        Q[(static_cast<int64_t>(b) * n_q_heads + h_idx) * head_dim + tid] = x;
    } else {
        int kh_idx = h_idx - n_q_heads;
        int64_t head_base = static_cast<int64_t>(pos) * n_kv_heads + kh_idx;
        float v = V[(static_cast<int64_t>(b) * n_kv_heads + kh_idx) * head_dim + tid];

        float k_abs = fabsf(x);
        float v_abs = fabsf(v);
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, off));
            v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, off));
        }

        uint8_t ks_u8 = gemma4::f32_to_fp8_e4m3(fmaxf(k_abs / 6.0f, 1e-6f));
        uint8_t vs_u8 = gemma4::f32_to_fp8_e4m3(fmaxf(v_abs / 6.0f, 1e-6f));
        float ks = gemma4::fp8_e4m3_to_f32(ks_u8);
        float vs = gemma4::fp8_e4m3_to_f32(vs_u8);
        if (ks < 1e-6f) ks = 1e-6f;
        if (vs < 1e-6f) vs = 1e-6f;

        uint32_t kq = glimmer_f32_to_e2m1_rn(x / ks);
        uint32_t vq = glimmer_f32_to_e2m1_rn(v / vs);
        uint32_t kq_hi = __shfl_down_sync(0xffffffffu, kq, 1);
        uint32_t vq_hi = __shfl_down_sync(0xffffffffu, vq, 1);

        int half_d = head_dim >> 1;
        int n_blk16 = head_dim >> 4;
        if ((tid & 1) == 0) {
            K_cache_ptrs[b][head_base * half_d + (tid >> 1)] = static_cast<uint8_t>((kq & 0xfu) | ((kq_hi & 0xfu) << 4));
            V_cache_ptrs[b][head_base * half_d + (tid >> 1)] = static_cast<uint8_t>((vq & 0xfu) | ((vq_hi & 0xfu) << 4));
        }
        if ((tid & 15) == 0) {
            int grp = tid >> 4;
            K_scale_ptrs[b][head_base * n_blk16 + grp] = ks_u8;
            V_scale_ptrs[b][head_base * n_blk16 + grp] = vs_u8;
        }
    }
}

inline void launch_glimmer_batched_qk_norm_kv_write_nvfp4(
    float* Q, const float* K, const float* V,
    uint8_t* const* K_cache_ptrs, uint8_t* const* V_cache_ptrs,
    uint8_t* const* K_scale_ptrs, uint8_t* const* V_scale_ptrs,
    const int* d_positions,
    int B, int n_q_heads, int n_kv_heads, int head_dim, float qk_eps,
    cudaStream_t stream)
{
    dim3 grid(n_q_heads + n_kv_heads, B);
    dim3 block(head_dim);
    glimmer_batched_qk_norm_kv_write_nvfp4_kernel<<<grid, block, 0, stream>>>(
        Q, K, V, K_cache_ptrs, V_cache_ptrs, K_scale_ptrs, V_scale_ptrs, d_positions,
        B, n_q_heads, n_kv_heads, head_dim, qk_eps);
}

__global__ void glimmer_batched_attention_gated_nvfp4_kernel(
    const float*          __restrict__ Q,
    const float*          __restrict__ G,
    const uint8_t* const* __restrict__ K_cache_ptrs,
    const uint8_t* const* __restrict__ V_cache_ptrs,
    const uint8_t* const* __restrict__ K_scale_ptrs,
    const uint8_t* const* __restrict__ V_scale_ptrs,
    const int*            __restrict__ d_positions,
    float*                __restrict__ Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim, float attn_scale)
{
    constexpr int kWarps = 4;
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    if (b >= B || hq >= n_q_heads) return;

    const uint8_t* K_cache = K_cache_ptrs[b];
    const uint8_t* V_cache = V_cache_ptrs[b];
    const uint8_t* K_scale = K_scale_ptrs[b];
    const uint8_t* V_scale = V_scale_ptrs[b];

    int group_size = n_q_heads / n_kv_heads;
    int hkv = hq / group_size;

    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int grp     = lane_id >> 2;
    int half_d  = head_dim >> 1;
    int n_blk16 = head_dim >> 4;

    int pos   = d_positions[b];
    int t_end = pos + 1;

    const float* q_ptr = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim;
    int d0 = lane_id * 4;
    float q0 = q_ptr[d0 + 0] * attn_scale;
    float q1 = q_ptr[d0 + 1] * attn_scale;
    float q2 = q_ptr[d0 + 2] * attn_scale;
    float q3 = q_ptr[d0 + 3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int t = warp_id; t < t_end; t += kWarps) {
        int64_t head_base = static_cast<int64_t>(t) * n_kv_heads + hkv;
        const uchar2 k2 = *reinterpret_cast<const uchar2*>(K_cache + head_base * half_d + (lane_id << 1));
        float ks = gemma4::fp8_e4m3_to_f32(K_scale[head_base * n_blk16 + grp]);

        float dot = (q0 * gemma4::e2m1_nibble_to_f32(k2.x & 0xfu)
                   + q1 * gemma4::e2m1_nibble_to_f32(k2.x >> 4)
                   + q2 * gemma4::e2m1_nibble_to_f32(k2.y & 0xfu)
                   + q3 * gemma4::e2m1_nibble_to_f32(k2.y >> 4)) * ks;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        float m_new = fmaxf(m_w, dot);
        float exp_old = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float exp_cur = expf(dot - m_new);

        const uchar2 v2 = *reinterpret_cast<const uchar2*>(V_cache + head_base * half_d + (lane_id << 1));
        float exp_v = exp_cur * gemma4::fp8_e4m3_to_f32(V_scale[head_base * n_blk16 + grp]);
        o0 = o0 * exp_old + exp_v * gemma4::e2m1_nibble_to_f32(v2.x & 0xfu);
        o1 = o1 * exp_old + exp_v * gemma4::e2m1_nibble_to_f32(v2.x >> 4);
        o2 = o2 * exp_old + exp_v * gemma4::e2m1_nibble_to_f32(v2.y & 0xfu);
        o3 = o3 * exp_old + exp_v * gemma4::e2m1_nibble_to_f32(v2.y >> 4);
        l_w = l_w * exp_old + exp_cur;
        m_w = m_new;
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][128];

    if (lane_id == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    s_o[warp_id][d0 + 0] = o0;
    s_o[warp_id][d0 + 1] = o1;
    s_o[warp_id][d0 + 2] = o2;
    s_o[warp_id][d0 + 3] = o3;
    __syncthreads();

    if (warp_id == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
        }
        float l_all = 0.0f;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            if (s_l[w] > 0.0f) {
                float sc = expf(s_m[w] - m_all);
                l_all += s_l[w] * sc;
                a0 += s_o[w][d0 + 0] * sc;
                a1 += s_o[w][d0 + 1] * sc;
                a2 += s_o[w][d0 + 2] * sc;
                a3 += s_o[w][d0 + 3] * sc;
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
        o_ptr[0] = (a0 * inv_l) / (1.0f + expf(-g_ptr[0]));
        o_ptr[1] = (a1 * inv_l) / (1.0f + expf(-g_ptr[1]));
        o_ptr[2] = (a2 * inv_l) / (1.0f + expf(-g_ptr[2]));
        o_ptr[3] = (a3 * inv_l) / (1.0f + expf(-g_ptr[3]));
    }
}

__global__ void glimmer_batched_attention_gated_nvfp4_gqa8_kernel(
    const float*          __restrict__ Q,
    const float*          __restrict__ G,
    const uint8_t* const* __restrict__ K_cache_ptrs,
    const uint8_t* const* __restrict__ V_cache_ptrs,
    const uint8_t* const* __restrict__ K_scale_ptrs,
    const uint8_t* const* __restrict__ V_scale_ptrs,
    const int*            __restrict__ d_positions,
    float*                __restrict__ Out,
    int B, int n_q_heads, int n_kv_heads, int head_dim, float attn_scale)
{
    // 8 warps (256 threads): 8 Q heads share 1 KV head per CTA -> 8x less NVFP4 KV reads & dequant
    constexpr int kWarps = 8;
    constexpr int kBc = 32;
    const int hkv = blockIdx.x >> 1;
    const int hq_half = blockIdx.x & 1;
    const int b = blockIdx.y;
    if (b >= B || hkv >= n_kv_heads) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int grp = lane_id >> 2;
    const int d0 = lane_id * 4;
    const int half_d = head_dim >> 1;
    const int n_blk16 = head_dim >> 4;
    const int hq = hkv * 16 + hq_half * 8 + warp_id;

    const uint8_t* K_cache = K_cache_ptrs[b];
    const uint8_t* V_cache = V_cache_ptrs[b];
    const uint8_t* K_scale = K_scale_ptrs[b];
    const uint8_t* V_scale = V_scale_ptrs[b];
    const int t_end = d_positions[b] + 1;

    const float* q_ptr = Q + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
    const float q0 = q_ptr[0] * attn_scale;
    const float q1 = q_ptr[1] * attn_scale;
    const float q2 = q_ptr[2] * attn_scale;
    const float q3 = q_ptr[3] * attn_scale;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    __shared__ float s_K[kBc][128];
    __shared__ float s_V[kBc][128];

    for (int t0 = 0; t0 < t_end; t0 += kBc) {
        const int tile_cnt = min(kBc, t_end - t0);
        #pragma unroll
        for (int tk = warp_id; tk < tile_cnt; tk += kWarps) {
            const int t = t0 + tk;
            const int64_t head_base = static_cast<int64_t>(t) * n_kv_heads + hkv;
            const uchar2 k2 = *reinterpret_cast<const uchar2*>(K_cache + head_base * half_d + (lane_id << 1));
            const float ks = gemma4::fp8_e4m3_to_f32(K_scale[head_base * n_blk16 + grp]);
            s_K[tk][d0 + 0] = gemma4::e2m1_nibble_to_f32(k2.x & 0xfu) * ks;
            s_K[tk][d0 + 1] = gemma4::e2m1_nibble_to_f32(k2.x >> 4)   * ks;
            s_K[tk][d0 + 2] = gemma4::e2m1_nibble_to_f32(k2.y & 0xfu) * ks;
            s_K[tk][d0 + 3] = gemma4::e2m1_nibble_to_f32(k2.y >> 4)   * ks;

            const uchar2 v2 = *reinterpret_cast<const uchar2*>(V_cache + head_base * half_d + (lane_id << 1));
            const float vs = gemma4::fp8_e4m3_to_f32(V_scale[head_base * n_blk16 + grp]);
            s_V[tk][d0 + 0] = gemma4::e2m1_nibble_to_f32(v2.x & 0xfu) * vs;
            s_V[tk][d0 + 1] = gemma4::e2m1_nibble_to_f32(v2.x >> 4)   * vs;
            s_V[tk][d0 + 2] = gemma4::e2m1_nibble_to_f32(v2.y & 0xfu) * vs;
            s_V[tk][d0 + 3] = gemma4::e2m1_nibble_to_f32(v2.y >> 4)   * vs;
        }
        __syncthreads();

        for (int tk = 0; tk < tile_cnt; ++tk) {
            float dot = q0 * s_K[tk][d0 + 0] + q1 * s_K[tk][d0 + 1] + q2 * s_K[tk][d0 + 2] + q3 * s_K[tk][d0 + 3];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float m_new = fmaxf(m_w, dot);
            const float exp_old = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
            const float exp_cur = __expf(dot - m_new);
            o0 = o0 * exp_old + exp_cur * s_V[tk][d0 + 0];
            o1 = o1 * exp_old + exp_cur * s_V[tk][d0 + 1];
            o2 = o2 * exp_old + exp_cur * s_V[tk][d0 + 2];
            o3 = o3 * exp_old + exp_cur * s_V[tk][d0 + 3];
            l_w = l_w * exp_old + exp_cur;
            m_w = m_new;
        }
        __syncthreads();
    }

    const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
    const float* g_ptr = G + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
    float* o_ptr = Out + (static_cast<int64_t>(b) * n_q_heads + hq) * head_dim + d0;
    o_ptr[0] = (o0 * inv_l) / (1.0f + __expf(-g_ptr[0]));
    o_ptr[1] = (o1 * inv_l) / (1.0f + __expf(-g_ptr[1]));
    o_ptr[2] = (o2 * inv_l) / (1.0f + __expf(-g_ptr[2]));
    o_ptr[3] = (o3 * inv_l) / (1.0f + __expf(-g_ptr[3]));
}

inline void launch_glimmer_batched_attention_gated_nvfp4(
    const float* Q, const float* G,
    const uint8_t* const* K_cache_ptrs, const uint8_t* const* V_cache_ptrs,
    const uint8_t* const* K_scale_ptrs, const uint8_t* const* V_scale_ptrs,
    const int* d_positions,
    float* Out, int B, int n_q_heads, int n_kv_heads, int head_dim, float attn_scale,
    cudaStream_t stream)
{
    if (head_dim == 128 && n_kv_heads > 0 && (n_q_heads / n_kv_heads) == 16) {
        dim3 grid(n_kv_heads * 2, B);
        dim3 block(256);
        glimmer_batched_attention_gated_nvfp4_gqa8_kernel<<<grid, block, 0, stream>>>(
            Q, G, K_cache_ptrs, V_cache_ptrs, K_scale_ptrs, V_scale_ptrs, d_positions, Out,
            B, n_q_heads, n_kv_heads, head_dim, attn_scale);
        return;
    }
    dim3 grid(n_q_heads, B);
    dim3 block(128);
    glimmer_batched_attention_gated_nvfp4_kernel<<<grid, block, 0, stream>>>(
        Q, G, K_cache_ptrs, V_cache_ptrs, K_scale_ptrs, V_scale_ptrs, d_positions, Out,
        B, n_q_heads, n_kv_heads, head_dim, attn_scale);
}


// ============================================================================
// 10. Blackwell BF16 Tensor-Core FlashAttention + Split-KV FlashDecoding
//     Uses mma.sync.aligned.m16n8k16 (16:1 GQA -> exact M=16 tile per token!)
//     for both BF16 SWA (39L) and NVFP4 Global (13L), single-slot & batched.
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define GLIMMER_HAVE_BF16_MMA 1
#else
#define GLIMMER_HAVE_BF16_MMA 0
#endif

__device__ __forceinline__ void glimmer_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3)
{
#if GLIMMER_HAVE_BF16_MMA
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

__device__ __forceinline__ uint32_t glimmer_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Single-slot TC FlashAttention: 4 warps/CTA = 4 query tokens x 16 Q heads = 64 Q rows sharing Bc=32 KV tokens
template<bool kIsNvfp4, bool kSplitKv>
__global__ void glimmer_tc_flash_attn_kernel(
    const float*         __restrict__ Q,
    const float*         __restrict__ G,
    const __nv_bfloat16* __restrict__ K_bf16,
    const __nv_bfloat16* __restrict__ V_bf16,
    const uint8_t*       __restrict__ K_fp4,
    const uint8_t*       __restrict__ V_fp4,
    const uint8_t*       __restrict__ Ks_fp4,
    const uint8_t*       __restrict__ Vs_fp4,
    float*               __restrict__ Out,
    float*               __restrict__ PartO,
    float*               __restrict__ PartM,
    float*               __restrict__ PartL,
    int B, int n_q_heads, int n_kv_heads, int kv_cap,
    int pos_start, bool is_sliding, int sliding_window, float attn_scale,
    const int* d_pos_start, int num_splits)
{
    constexpr int kWarps = 4;
    constexpr int kBc = 32;
    const int hkv = blockIdx.x;
    const int b_base = blockIdx.y * kWarps;
    const int split_id = kSplitKv ? blockIdx.z : 0;
    if (hkv >= n_kv_heads || b_base >= B) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;

    const int base_pos = d_pos_start ? d_pos_start[0] : pos_start;
    const int b = b_base + warp_id;
    const int my_pos = (b < B) ? (base_pos + b) : -1;
    const int my_t_start = (b < B) ? (is_sliding ? max(0, my_pos + 1 - sliding_window) : 0) : 0x7fffffff;

    const int b_last = min(B - 1, b_base + kWarps - 1);
    const int cta_t_start = is_sliding ? max(0, base_pos + b_base + 1 - sliding_window) : 0;
    const int cta_t_end   = base_pos + b_last + 1;

    int range_start = cta_t_start;
    int range_end   = cta_t_end;
    if constexpr (kSplitKv) {
        const int total_t = cta_t_end - cta_t_start;
        const int per_split = ((total_t + num_splits - 1) / num_splits + kBc - 1) & ~(kBc - 1);
        range_start = cta_t_start + split_id * per_split;
        range_end   = min(cta_t_end, range_start + per_split);
    }

    uint32_t q_frag[8][4];
    if (b < B) {
        const float* q_r0 = Q + (static_cast<int64_t>(b) * n_q_heads + (hkv * 16 + g))     * 128;
        const float* q_r1 = Q + (static_cast<int64_t>(b) * n_q_heads + (hkv * 16 + g + 8)) * 128;
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) {
            int c0 = kc * 16 + t4 * 2;
            int c1 = c0 + 8;
            q_frag[kc][0] = glimmer_pack_bf16x2(q_r0[c0] * attn_scale, q_r0[c0 + 1] * attn_scale);
            q_frag[kc][1] = glimmer_pack_bf16x2(q_r1[c0] * attn_scale, q_r1[c0 + 1] * attn_scale);
            q_frag[kc][2] = glimmer_pack_bf16x2(q_r0[c1] * attn_scale, q_r0[c1 + 1] * attn_scale);
            q_frag[kc][3] = glimmer_pack_bf16x2(q_r1[c1] * attn_scale, q_r1[c1 + 1] * attn_scale);
        }
    } else {
        #pragma unroll
        for (int kc = 0; kc < 8; ++kc) q_frag[kc][0] = q_frag[kc][1] = q_frag[kc][2] = q_frag[kc][3] = 0u;
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nc = 0; nc < 16; ++nc) o_acc[nc][0] = o_acc[nc][1] = o_acc[nc][2] = o_acc[nc][3] = 0.0f;

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    __shared__ __nv_bfloat16 s_K[kBc][136];
    __shared__ __nv_bfloat16 s_V[kBc][136];

    for (int t0 = range_start; t0 < range_end; t0 += kBc) {
        const int tile_cnt = min(kBc, range_end - t0);
        const int d0 = lane * 4;
        #pragma unroll
        for (int tk = warp_id; tk < kBc; tk += kWarps) {
            if (tk < tile_cnt) {
                const int t = t0 + tk;
                if constexpr (!kIsNvfp4) {
                    const int slot = is_sliding ? (t % kv_cap) : t;
                    const int64_t off = (static_cast<int64_t>(slot) * n_kv_heads + hkv) * 128 + d0;
                    *reinterpret_cast<uint2*>(&s_K[tk][d0]) = *reinterpret_cast<const uint2*>(K_bf16 + off);
                    *reinterpret_cast<uint2*>(&s_V[tk][d0]) = *reinterpret_cast<const uint2*>(V_bf16 + off);
                } else {
                    const int64_t hb = static_cast<int64_t>(t) * n_kv_heads + hkv;
                    const int grp = lane >> 2;
                    const uchar2 k2 = *reinterpret_cast<const uchar2*>(K_fp4 + hb * 64 + (lane << 1));
                    const float ks = gemma4::fp8_e4m3_to_f32(Ks_fp4[hb * 8 + grp]);
                    s_K[tk][d0 + 0] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(k2.x & 0xfu) * ks);
                    s_K[tk][d0 + 1] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(k2.x >> 4)   * ks);
                    s_K[tk][d0 + 2] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(k2.y & 0xfu) * ks);
                    s_K[tk][d0 + 3] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(k2.y >> 4)   * ks);

                    const uchar2 v2 = *reinterpret_cast<const uchar2*>(V_fp4 + hb * 64 + (lane << 1));
                    const float vs = gemma4::fp8_e4m3_to_f32(Vs_fp4[hb * 8 + grp]);
                    s_V[tk][d0 + 0] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(v2.x & 0xfu) * vs);
                    s_V[tk][d0 + 1] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(v2.x >> 4)   * vs);
                    s_V[tk][d0 + 2] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(v2.y & 0xfu) * vs);
                    s_V[tk][d0 + 3] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(v2.y >> 4)   * vs);
                }
            } else {
                *reinterpret_cast<uint2*>(&s_K[tk][d0]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_V[tk][d0]) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (b < B) {
            float s_tile[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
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
            for (int nt = 0; nt < 4; ++nt) {
                const int col0 = t0 + nt * 8 + t4 * 2;
                const int col1 = col0 + 1;
                const bool v0 = (nt * 8 + t4 * 2 < tile_cnt) && (col0 >= my_t_start) && (col0 <= my_pos);
                const bool v1 = (nt * 8 + t4 * 2 + 1 < tile_cnt) && (col1 >= my_t_start) && (col1 <= my_pos);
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
            const float a0_scale = (l0 > 0.0f) ? __expf(m0 - m0_new) : 0.0f;
            const float a1_scale = (l1 > 0.0f) ? __expf(m1 - m1_new) : 0.0f;

            #pragma unroll
            for (int nc = 0; nc < 16; ++nc) {
                o_acc[nc][0] *= a0_scale;
                o_acc[nc][1] *= a0_scale;
                o_acc[nc][2] *= a1_scale;
                o_acc[nc][3] *= a1_scale;
            }

            uint32_t p_frag[2][4];
            float rl0 = 0.0f, rl1 = 0.0f;
            #pragma unroll
            for (int pk = 0; pk < 2; ++pk) {
                const int nt0 = pk * 2;
                const int nt1 = pk * 2 + 1;
                float p00 = (s_tile[nt0][0] > -1e29f) ? __expf(s_tile[nt0][0] - m0_new) : 0.0f;
                float p01 = (s_tile[nt0][1] > -1e29f) ? __expf(s_tile[nt0][1] - m0_new) : 0.0f;
                float p10 = (s_tile[nt0][2] > -1e29f) ? __expf(s_tile[nt0][2] - m1_new) : 0.0f;
                float p11 = (s_tile[nt0][3] > -1e29f) ? __expf(s_tile[nt0][3] - m1_new) : 0.0f;
                float q00 = (s_tile[nt1][0] > -1e29f) ? __expf(s_tile[nt1][0] - m0_new) : 0.0f;
                float q01 = (s_tile[nt1][1] > -1e29f) ? __expf(s_tile[nt1][1] - m0_new) : 0.0f;
                float q10 = (s_tile[nt1][2] > -1e29f) ? __expf(s_tile[nt1][2] - m1_new) : 0.0f;
                float q11 = (s_tile[nt1][3] > -1e29f) ? __expf(s_tile[nt1][3] - m1_new) : 0.0f;
                rl0 += p00 + p01 + q00 + q01;
                rl1 += p10 + p11 + q10 + q11;
                p_frag[pk][0] = glimmer_pack_bf16x2(p00, p01);
                p_frag[pk][1] = glimmer_pack_bf16x2(p10, p11);
                p_frag[pk][2] = glimmer_pack_bf16x2(q00, q01);
                p_frag[pk][3] = glimmer_pack_bf16x2(q10, q11);
            }
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 1);
            rl0 += __shfl_xor_sync(0xffffffffu, rl0, 2);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 1);
            rl1 += __shfl_xor_sync(0xffffffffu, rl1, 2);
            l0 = l0 * a0_scale + rl0;
            l1 = l1 * a1_scale + rl1;
            m0 = m0_new;
            m1 = m1_new;

            #pragma unroll
            for (int pk = 0; pk < 2; ++pk) {
                const int vr0 = pk * 16 + t4 * 2;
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
                        p_frag[pk][0], p_frag[pk][1], p_frag[pk][2], p_frag[pk][3],
                        b0, b1,
                        o_acc[nc][0], o_acc[nc][1], o_acc[nc][2], o_acc[nc][3]);
                }
            }
        }
        __syncthreads();
    }

    if (b >= B) return;
    if constexpr (!kSplitKv) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const int64_t r0_off = (static_cast<int64_t>(b) * n_q_heads + (hkv * 16 + g))     * 128;
        const int64_t r1_off = (static_cast<int64_t>(b) * n_q_heads + (hkv * 16 + g + 8)) * 128;
        #pragma unroll
        for (int nc = 0; nc < 16; ++nc) {
            int c = nc * 8 + t4 * 2;
            Out[r0_off + c]     = (o_acc[nc][0] * inv0) / (1.0f + __expf(-G[r0_off + c]));
            Out[r0_off + c + 1] = (o_acc[nc][1] * inv0) / (1.0f + __expf(-G[r0_off + c + 1]));
            Out[r1_off + c]     = (o_acc[nc][2] * inv1) / (1.0f + __expf(-G[r1_off + c]));
            Out[r1_off + c + 1] = (o_acc[nc][3] * inv1) / (1.0f + __expf(-G[r1_off + c + 1]));
        }
    } else {
        const int64_t s_base = (static_cast<int64_t>(split_id) * B + b) * n_q_heads;
        if (t4 == 0) {
            PartM[s_base + hkv * 16 + g]     = m0;
            PartL[s_base + hkv * 16 + g]     = l0;
            PartM[s_base + hkv * 16 + g + 8] = m1;
            PartL[s_base + hkv * 16 + g + 8] = l1;
        }
        const int64_t r0_off = (s_base + hkv * 16 + g)     * 128;
        const int64_t r1_off = (s_base + hkv * 16 + g + 8) * 128;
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

// Multi-slot batched TC FlashAttention: 1 warp/CTA = 1 token b x 16 Q heads sharing Bc=16 KV tokens (8.7 KiB smem)
template<bool kIsNvfp4, bool kSplitKv>
__global__ void glimmer_tc_batched_flash_attn_kernel(
    const float*                __restrict__ Q,
    const float*                __restrict__ G,
    const __nv_bfloat16* const* __restrict__ K_bf16_ptrs,
    const __nv_bfloat16* const* __restrict__ V_bf16_ptrs,
    const uint8_t* const*       __restrict__ K_fp4_ptrs,
    const uint8_t* const*       __restrict__ V_fp4_ptrs,
    const uint8_t* const*       __restrict__ Ks_fp4_ptrs,
    const uint8_t* const*       __restrict__ Vs_fp4_ptrs,
    const int*                  __restrict__ d_positions,
    float*                      __restrict__ Out,
    float*                      __restrict__ PartO,
    float*                      __restrict__ PartM,
    float*                      __restrict__ PartL,
    int B, int n_q_heads, int n_kv_heads, int kv_cap,
    bool is_sliding, int sliding_window, float attn_scale, int num_splits)
{
    constexpr int kBc = 16;
    const int hkv = blockIdx.x;
    const int b = blockIdx.y;
    const int split_id = kSplitKv ? blockIdx.z : 0;
    if (hkv >= n_kv_heads || b >= B) return;

    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int d0 = lane * 4;

    const int my_pos = d_positions[b];
    const int my_t_start = is_sliding ? max(0, my_pos + 1 - sliding_window) : 0;
    const int my_t_end   = my_pos + 1;

    int range_start = my_t_start;
    int range_end   = my_t_end;
    if constexpr (kSplitKv) {
        const int total_t = my_t_end - my_t_start;
        const int per_split = ((total_t + num_splits - 1) / num_splits + kBc - 1) & ~(kBc - 1);
        range_start = my_t_start + split_id * per_split;
        range_end   = min(my_t_end, range_start + per_split);
    }

    uint32_t q_frag[8][4];
    const float* q_r0 = Q + (static_cast<int64_t>(b) * n_q_heads + (hkv * 16 + g))     * 128;
    const float* q_r1 = Q + (static_cast<int64_t>(b) * n_q_heads + (hkv * 16 + g + 8)) * 128;
    #pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        int c0 = kc * 16 + t4 * 2;
        int c1 = c0 + 8;
        q_frag[kc][0] = glimmer_pack_bf16x2(q_r0[c0] * attn_scale, q_r0[c0 + 1] * attn_scale);
        q_frag[kc][1] = glimmer_pack_bf16x2(q_r1[c0] * attn_scale, q_r1[c0 + 1] * attn_scale);
        q_frag[kc][2] = glimmer_pack_bf16x2(q_r0[c1] * attn_scale, q_r0[c1 + 1] * attn_scale);
        q_frag[kc][3] = glimmer_pack_bf16x2(q_r1[c1] * attn_scale, q_r1[c1 + 1] * attn_scale);
    }

    float o_acc[16][4];
    #pragma unroll
    for (int nc = 0; nc < 16; ++nc) o_acc[nc][0] = o_acc[nc][1] = o_acc[nc][2] = o_acc[nc][3] = 0.0f;

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    __shared__ __nv_bfloat16 s_K[kBc][136];
    __shared__ __nv_bfloat16 s_V[kBc][136];

    const __nv_bfloat16* K_bf16 = (!kIsNvfp4) ? K_bf16_ptrs[b] : nullptr;
    const __nv_bfloat16* V_bf16 = (!kIsNvfp4) ? V_bf16_ptrs[b] : nullptr;
    const uint8_t* K_fp4  = kIsNvfp4 ? K_fp4_ptrs[b]  : nullptr;
    const uint8_t* V_fp4  = kIsNvfp4 ? V_fp4_ptrs[b]  : nullptr;
    const uint8_t* Ks_fp4 = kIsNvfp4 ? Ks_fp4_ptrs[b] : nullptr;
    const uint8_t* Vs_fp4 = kIsNvfp4 ? Vs_fp4_ptrs[b] : nullptr;

    for (int t0 = range_start; t0 < range_end; t0 += kBc) {
        const int tile_cnt = min(kBc, range_end - t0);
        #pragma unroll
        for (int tk = 0; tk < kBc; ++tk) {
            if (tk < tile_cnt) {
                const int t = t0 + tk;
                if constexpr (!kIsNvfp4) {
                    const int slot = is_sliding ? (t % kv_cap) : t;
                    const int64_t off = (static_cast<int64_t>(slot) * n_kv_heads + hkv) * 128 + d0;
                    *reinterpret_cast<uint2*>(&s_K[tk][d0]) = *reinterpret_cast<const uint2*>(K_bf16 + off);
                    *reinterpret_cast<uint2*>(&s_V[tk][d0]) = *reinterpret_cast<const uint2*>(V_bf16 + off);
                } else {
                    const int64_t hb = static_cast<int64_t>(t) * n_kv_heads + hkv;
                    const int grp = lane >> 2;
                    const uchar2 k2 = *reinterpret_cast<const uchar2*>(K_fp4 + hb * 64 + (lane << 1));
                    const float ks = gemma4::fp8_e4m3_to_f32(Ks_fp4[hb * 8 + grp]);
                    s_K[tk][d0 + 0] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(k2.x & 0xfu) * ks);
                    s_K[tk][d0 + 1] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(k2.x >> 4)   * ks);
                    s_K[tk][d0 + 2] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(k2.y & 0xfu) * ks);
                    s_K[tk][d0 + 3] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(k2.y >> 4)   * ks);

                    const uchar2 v2 = *reinterpret_cast<const uchar2*>(V_fp4 + hb * 64 + (lane << 1));
                    const float vs = gemma4::fp8_e4m3_to_f32(Vs_fp4[hb * 8 + grp]);
                    s_V[tk][d0 + 0] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(v2.x & 0xfu) * vs);
                    s_V[tk][d0 + 1] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(v2.x >> 4)   * vs);
                    s_V[tk][d0 + 2] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(v2.y & 0xfu) * vs);
                    s_V[tk][d0 + 3] = __float2bfloat16(gemma4::e2m1_nibble_to_f32(v2.y >> 4)   * vs);
                }
            } else {
                *reinterpret_cast<uint2*>(&s_K[tk][d0]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&s_V[tk][d0]) = make_uint2(0u, 0u);
            }
        }
        __syncwarp();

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
        const float a0_scale = (l0 > 0.0f) ? __expf(m0 - m0_new) : 0.0f;
        const float a1_scale = (l1 > 0.0f) ? __expf(m1 - m1_new) : 0.0f;

        #pragma unroll
        for (int nc = 0; nc < 16; ++nc) {
            o_acc[nc][0] *= a0_scale;
            o_acc[nc][1] *= a0_scale;
            o_acc[nc][2] *= a1_scale;
            o_acc[nc][3] *= a1_scale;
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
        l0 = l0 * a0_scale + rl0;
        l1 = l1 * a1_scale + rl1;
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
        __syncwarp();
    }

    if constexpr (!kSplitKv) {
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const int64_t r0_off = (static_cast<int64_t>(b) * n_q_heads + (hkv * 16 + g))     * 128;
        const int64_t r1_off = (static_cast<int64_t>(b) * n_q_heads + (hkv * 16 + g + 8)) * 128;
        #pragma unroll
        for (int nc = 0; nc < 16; ++nc) {
            int c = nc * 8 + t4 * 2;
            Out[r0_off + c]     = (o_acc[nc][0] * inv0) / (1.0f + __expf(-G[r0_off + c]));
            Out[r0_off + c + 1] = (o_acc[nc][1] * inv0) / (1.0f + __expf(-G[r0_off + c + 1]));
            Out[r1_off + c]     = (o_acc[nc][2] * inv1) / (1.0f + __expf(-G[r1_off + c]));
            Out[r1_off + c + 1] = (o_acc[nc][3] * inv1) / (1.0f + __expf(-G[r1_off + c + 1]));
        }
    } else {
        const int64_t s_base = (static_cast<int64_t>(split_id) * B + b) * n_q_heads;
        if (t4 == 0) {
            PartM[s_base + hkv * 16 + g]     = m0;
            PartL[s_base + hkv * 16 + g]     = l0;
            PartM[s_base + hkv * 16 + g + 8] = m1;
            PartL[s_base + hkv * 16 + g + 8] = l1;
        }
        const int64_t r0_off = (s_base + hkv * 16 + g)     * 128;
        const int64_t r1_off = (s_base + hkv * 16 + g + 8) * 128;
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

__global__ void glimmer_tc_splitkv_reduce_kernel(
    const float* __restrict__ PartO,
    const float* __restrict__ PartM,
    const float* __restrict__ PartL,
    const float* __restrict__ G,
    float*       __restrict__ Out,
    int B, int n_q_heads, int num_splits)
{
    int hq = blockIdx.x;
    int b  = blockIdx.y;
    int d  = threadIdx.x;
    if (b >= B || hq >= n_q_heads) return;

    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        float m = PartM[(static_cast<int64_t>(s) * B + b) * n_q_heads + hq];
        if (m > m_max) m_max = m;
    }
    float l_sum = 0.0f;
    float o_val = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        int64_t idx = (static_cast<int64_t>(s) * B + b) * n_q_heads + hq;
        float l = PartL[idx];
        if (l > 0.0f) {
            float w = __expf(PartM[idx] - m_max);
            l_sum += l * w;
            o_val += PartO[idx * 128 + d] * w;
        }
    }
    int64_t o_idx = (static_cast<int64_t>(b) * n_q_heads + hq) * 128 + d;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    Out[o_idx] = (o_val * inv_l) / (1.0f + __expf(-G[o_idx]));
}

inline void launch_glimmer_tc_attention_bf16(
    const float* Q, const float* G,
    const __nv_bfloat16* K_cache, const __nv_bfloat16* V_cache,
    float* Out, float* PartO, float* PartM, float* PartL,
    int B, int n_q_heads, int n_kv_heads, int kv_cap,
    int pos_start, bool is_sliding, int sliding_window, float attn_scale,
    cudaStream_t stream, const int* d_pos_start = nullptr)
{
    if (B <= 32 && PartO != nullptr) {
        int splits = (B <= 4) ? 16 : 8;
        dim3 grid(n_kv_heads, (B + 3) / 4, splits);
        glimmer_tc_flash_attn_kernel<false, true><<<grid, 128, 0, stream>>>(
            Q, G, K_cache, V_cache, nullptr, nullptr, nullptr, nullptr,
            Out, PartO, PartM, PartL, B, n_q_heads, n_kv_heads, kv_cap,
            pos_start, is_sliding, sliding_window, attn_scale, d_pos_start, splits);
        glimmer_tc_splitkv_reduce_kernel<<<dim3(n_q_heads, B), 128, 0, stream>>>(
            PartO, PartM, PartL, G, Out, B, n_q_heads, splits);
    } else {
        dim3 grid(n_kv_heads, (B + 3) / 4);
        glimmer_tc_flash_attn_kernel<false, false><<<grid, 128, 0, stream>>>(
            Q, G, K_cache, V_cache, nullptr, nullptr, nullptr, nullptr,
            Out, nullptr, nullptr, nullptr, B, n_q_heads, n_kv_heads, kv_cap,
            pos_start, is_sliding, sliding_window, attn_scale, d_pos_start, 1);
    }
}

inline void launch_glimmer_tc_attention_nvfp4(
    const float* Q, const float* G,
    const uint8_t* K_cache, const uint8_t* V_cache,
    const uint8_t* K_scale, const uint8_t* V_scale,
    float* Out, float* PartO, float* PartM, float* PartL,
    int B, int n_q_heads, int n_kv_heads, int pos_start, float attn_scale,
    cudaStream_t stream, const int* d_pos_start = nullptr)
{
    if (B <= 32 && PartO != nullptr) {
        int splits = 16;
        dim3 grid(n_kv_heads, (B + 3) / 4, splits);
        glimmer_tc_flash_attn_kernel<true, true><<<grid, 128, 0, stream>>>(
            Q, G, nullptr, nullptr, K_cache, V_cache, K_scale, V_scale,
            Out, PartO, PartM, PartL, B, n_q_heads, n_kv_heads, 0,
            pos_start, false, 0, attn_scale, d_pos_start, splits);
        glimmer_tc_splitkv_reduce_kernel<<<dim3(n_q_heads, B), 128, 0, stream>>>(
            PartO, PartM, PartL, G, Out, B, n_q_heads, splits);
    } else {
        dim3 grid(n_kv_heads, (B + 3) / 4);
        glimmer_tc_flash_attn_kernel<true, false><<<grid, 128, 0, stream>>>(
            Q, G, nullptr, nullptr, K_cache, V_cache, K_scale, V_scale,
            Out, nullptr, nullptr, nullptr, B, n_q_heads, n_kv_heads, 0,
            pos_start, false, 0, attn_scale, d_pos_start, 1);
    }
}

inline void launch_glimmer_tc_batched_attention_bf16(
    const float* Q, const float* G,
    const __nv_bfloat16* const* K_ptrs, const __nv_bfloat16* const* V_ptrs,
    const int* d_positions,
    float* Out, float* PartO, float* PartM, float* PartL,
    int B, int n_q_heads, int n_kv_heads, int kv_cap,
    bool is_sliding, int sliding_window, float attn_scale, cudaStream_t stream)
{
    if (B <= 64 && PartO != nullptr) {
        int splits = (B <= 16) ? 8 : 4;
        dim3 grid(n_kv_heads, B, splits);
        glimmer_tc_batched_flash_attn_kernel<false, true><<<grid, 32, 0, stream>>>(
            Q, G, K_ptrs, V_ptrs, nullptr, nullptr, nullptr, nullptr,
            d_positions, Out, PartO, PartM, PartL, B, n_q_heads, n_kv_heads, kv_cap,
            is_sliding, sliding_window, attn_scale, splits);
        glimmer_tc_splitkv_reduce_kernel<<<dim3(n_q_heads, B), 128, 0, stream>>>(
            PartO, PartM, PartL, G, Out, B, n_q_heads, splits);
    } else {
        dim3 grid(n_kv_heads, B);
        glimmer_tc_batched_flash_attn_kernel<false, false><<<grid, 32, 0, stream>>>(
            Q, G, K_ptrs, V_ptrs, nullptr, nullptr, nullptr, nullptr,
            d_positions, Out, nullptr, nullptr, nullptr, B, n_q_heads, n_kv_heads, kv_cap,
            is_sliding, sliding_window, attn_scale, 1);
    }
}

inline void launch_glimmer_tc_batched_attention_nvfp4(
    const float* Q, const float* G,
    const uint8_t* const* K_ptrs, const uint8_t* const* V_ptrs,
    const uint8_t* const* Ks_ptrs, const uint8_t* const* Vs_ptrs,
    const int* d_positions,
    float* Out, float* PartO, float* PartM, float* PartL,
    int B, int n_q_heads, int n_kv_heads, float attn_scale, cudaStream_t stream)
{
    if (B <= 64 && PartO != nullptr) {
        int splits = (B <= 32) ? 16 : 8;
        dim3 grid(n_kv_heads, B, splits);
        glimmer_tc_batched_flash_attn_kernel<true, true><<<grid, 32, 0, stream>>>(
            Q, G, nullptr, nullptr, K_ptrs, V_ptrs, Ks_ptrs, Vs_ptrs,
            d_positions, Out, PartO, PartM, PartL, B, n_q_heads, n_kv_heads, 0,
            false, 0, attn_scale, splits);
        glimmer_tc_splitkv_reduce_kernel<<<dim3(n_q_heads, B), 128, 0, stream>>>(
            PartO, PartM, PartL, G, Out, B, n_q_heads, splits);
    } else {
        dim3 grid(n_kv_heads, B);
        glimmer_tc_batched_flash_attn_kernel<true, false><<<grid, 32, 0, stream>>>(
            Q, G, nullptr, nullptr, K_ptrs, V_ptrs, Ks_ptrs, Vs_ptrs,
            d_positions, Out, nullptr, nullptr, nullptr, B, n_q_heads, n_kv_heads, 0,
            false, 0, attn_scale, 1);
    }
}

} // namespace glimmer


// Split fused [B, 2*Qdim + 2*KVdim] QKV+Gate output into separate Q, K, V, Gate buffers with exact per-tensor scale2
__global__ void glimmer_split_qkvg_kernel(
    const float* __restrict__ qkvg,
    float*       __restrict__ q_out,
    float*       __restrict__ k_out,
    float*       __restrict__ v_out,
    float*       __restrict__ g_out,
    int B, int Qdim, int KVdim,
    float s2_q, float s2_k, float s2_v, float s2_g)
{
    int total_cols = 2 * Qdim + 2 * KVdim;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int b   = blockIdx.y;
    if (b >= B || col >= total_cols) return;
    float val = qkvg[static_cast<int64_t>(b) * total_cols + col];
    if (col < Qdim) {
        q_out[static_cast<int64_t>(b) * Qdim + col] = val * s2_q;
    } else if (col < Qdim + KVdim) {
        k_out[static_cast<int64_t>(b) * KVdim + (col - Qdim)] = val * s2_k;
    } else if (col < Qdim + 2 * KVdim) {
        v_out[static_cast<int64_t>(b) * KVdim + (col - Qdim - KVdim)] = val * s2_v;
    } else {
        g_out[static_cast<int64_t>(b) * Qdim + (col - Qdim - 2 * KVdim)] = val * s2_g;
    }
}

inline void launch_glimmer_split_qkvg(
    const float* qkvg, float* q_out, float* k_out, float* v_out, float* g_out,
    int B, int Qdim, int KVdim,
    float s2_q, float s2_k, float s2_v, float s2_g, cudaStream_t stream)
{
    int total_cols = 2 * Qdim + 2 * KVdim;
    dim3 block(256);
    dim3 grid((total_cols + 255) / 256, B);
    glimmer_split_qkvg_kernel<<<grid, block, 0, stream>>>(
        qkvg, q_out, k_out, v_out, g_out, B, Qdim, KVdim, s2_q, s2_k, s2_v, s2_g);
}

// Fused SwiGLU directly from packed [B, 2*I] Gate+Up output with exact per-tensor scale2
__global__ void glimmer_swiglu_fused_kernel(
    const float* __restrict__ gu,
    float*       __restrict__ out,
    int B, int I, float s2_gate, float s2_up)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || i >= I) return;
    const float* row = gu + static_cast<int64_t>(b) * (2 * I);
    float g = row[i] * s2_gate;
    float u = row[I + i] * s2_up;
    float silu = g / (1.0f + expf(-g));
    out[static_cast<int64_t>(b) * I + i] = silu * u;
}

inline void launch_glimmer_swiglu_fused(
    const float* gu, float* out, int B, int I, float s2_gate, float s2_up, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((I + 255) / 256, B);
    glimmer_swiglu_fused_kernel<<<grid, block, 0, stream>>>(gu, out, B, I, s2_gate, s2_up);
}

// Single-launch batched argmax across M rows of [M, V] logits -> out_idx[M]
__global__ void glimmer_argmax_batch_kernel(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_idx,
    int M, int V)
{
    int row = blockIdx.x;
    if (row >= M) return;
    const float* lr = logits + static_cast<int64_t>(row) * V;
    int tid = threadIdx.x;
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = tid; i < V; i += blockDim.x) {
        float v = lr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_v[lane] : -1e38f;
        int32_t idx = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) out_idx[row] = idx;
    }
}

inline void launch_glimmer_argmax_batch(
    const float* logits, int32_t* out_idx, int M, int V, cudaStream_t stream)
{
    glimmer_argmax_batch_kernel<<<M, 256, 0, stream>>>(logits, out_idx, M, V);
}
