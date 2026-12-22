#pragma once

#include "gemma4_format.hpp"
#include "gemma4_kernels.cuh"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace gemma4 {

#ifndef GEMMA4_ASST_CUDA_CHECK
#define GEMMA4_ASST_CUDA_CHECK(call)                                                     \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "[gemma4-assistant] CUDA error at %s:%d: %s\n",         \
                         __FILE__, __LINE__, cudaGetErrorString(err__));                 \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)
#endif

// ============================================================================
// Gemma 4 Assistant (G-MTP) Configuration
// Matches models/Gemma-4-26B-A4B-IT-Assistant/config.json
// ============================================================================
struct Gemma4AssistantConfig {
    int   vocab_size                = 262144;
    int   backbone_hidden_size      = 2816;
    int   hidden_size               = 1024;
    int   intermediate_size         = 8192;
    int   num_hidden_layers         = 4;
    int   num_kv_shared_layers      = 4;      // All 4 layers share target KV cache
    int   num_attention_heads       = 16;
    int   head_dim                  = 256;    // L0..L2 sliding_attention
    int   global_head_dim           = 512;    // L3 full_attention
    int   num_key_value_heads       = 8;      // L0..L2 sliding KV heads
    int   num_global_kv_heads       = 2;      // L3 global KV heads (K == V)
    int   sliding_window            = 1024;
    float rms_norm_eps              = 1e-6f;
    float sliding_rope_theta        = 10000.0f;
    float global_rope_theta         = 1000000.0f;
    float global_partial_rotary     = 0.25f;  // proportional-RoPE 0.25 -> rotary_dim=128
    float final_logit_softcapping   = 0.0f;   // null in assistant config (no softcap)

    // Target 30-layer Gemma-4-26B-A4B KV cache mapping:
    //   - L0, L1, L2 (sliding_attention) -> last target sliding layer (layer 28)
    //   - L3         (full_attention)    -> last target global layer  (layer 29)
    int   backbone_sliding_kv_layer = 28;
    int   backbone_global_kv_layer  = 29;

    bool is_global_layer(int layer_idx) const {
        return layer_idx == (num_hidden_layers - 1);
    }
};

struct Gemma4AssistantLayer {
    bool  is_global    = false;
    int   head_dim     = 256;
    int   n_kv_heads   = 8;
    int   rotary_dim   = 256;
    float rope_theta   = 10000.0f;
    float layer_scalar = 1.0f;

    __nv_bfloat16* input_layernorm            = nullptr; // [1024]
    __nv_bfloat16* post_attention_layernorm   = nullptr; // [1024]
    __nv_bfloat16* pre_feedforward_layernorm  = nullptr; // [1024]
    __nv_bfloat16* post_feedforward_layernorm = nullptr; // [1024]

    __nv_bfloat16* q_norm   = nullptr; // [head_dim]
    __nv_bfloat16* q_proj   = nullptr; // [n_q_heads * head_dim, 1024]
    __nv_bfloat16* o_proj   = nullptr; // [1024, n_q_heads * head_dim]
    __nv_bfloat16* mlp_gate = nullptr; // [8192, 1024]
    __nv_bfloat16* mlp_up   = nullptr; // [8192, 1024]
    __nv_bfloat16* mlp_down = nullptr; // [1024, 8192]
};

// Shared target-backbone KV view for Gemma 4 Assistant cross-attention.
// Domain invariants:
//   - Linear mode (use_paged_global_kv == false): contiguous k_cache/v_cache indexed by
//     ring slot (t % cache_cap) for sliding layers or linear t for global layers.
//   - Paged global mode (use_paged_global_kv == true): d_page_table != nullptr &&
//     d_k_page_ptrs != nullptr && page_size > 0. Address lookup is O(1) per token:
//     logical_page = t >> 9 (kGemma4KvPageShift), token_in_page = t & 511 (kGemma4KvPageMask),
//     phys_page = d_page_table[logical_page], ptr = d_{k,v}_page_ptrs[phys_page].
//   - FP8 KV scaling: global_k_scale/global_v_scale match linear k_scale/v_scale
//     (and 1.0f for BF16) so paged and linear paths are numerically bit-identical.
struct Gemma4SharedKVView {
    const void*  k_cache             = nullptr; // uint8_t* (FP8 E4M3) or __nv_bfloat16*
    const void*  v_cache             = nullptr; // uint8_t* (FP8 E4M3) or __nv_bfloat16*
    int          cache_cap           = 0;
    float        k_scale             = 1.0f;
    float        v_scale             = 1.0f;
    KvFormat     kv_format           = KvFormat::FP8;
    bool         use_fp8_kv          = true;
    bool         use_paged_global_kv = false;
    int          page_size           = kGemma4KvPageTokens; // 512
    const int*   d_page_table        = nullptr; // logical page -> physical page index for bound slot
    void* const* d_k_page_ptrs       = nullptr; // physical page -> device/UVA K page ptr
    void* const* d_v_page_ptrs       = nullptr; // physical page -> device/UVA V page ptr
    float        global_k_scale      = 1.0f;
    float        global_v_scale      = 1.0f;

    bool has_valid_paged_binding() const {
        return use_paged_global_kv && page_size > 0
            && d_page_table != nullptr && d_k_page_ptrs != nullptr;
    }
};

// ============================================================================
// BF16 GEMV / small-M GEMM (X: [M, K] F32, W: [N, K] BF16 -> Y: [M, N] F32)
// ============================================================================
__global__ void assistant_gemm_bf16_kernel(
    const float*         __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [N, K]
    float*               __restrict__ Y, // [M, N]
    int M, int N, int K)
{
    int warps_per_block = blockDim.x >> 5;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int n = blockIdx.x * warps_per_block + wid;
    int m = blockIdx.y;
    if (m >= M || n >= N) return;

    const float*         xrow = X + static_cast<int64_t>(m) * K;
    const __nv_bfloat16* wrow = W + static_cast<int64_t>(n) * K;

    float acc = 0.0f;
    int k8 = K >> 3;
    const uint4*  wrow8 = reinterpret_cast<const uint4*>(wrow);
    const float4* xrow4 = reinterpret_cast<const float4*>(xrow);

    for (int i = lane; i < k8; i += 32) {
        uint4  wp = wrow8[i];
        float4 x0 = xrow4[i * 2 + 0];
        float4 x1 = xrow4[i * 2 + 1];

        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wp);
        float2 w0 = __bfloat1622float2(wp2[0]);
        float2 w1 = __bfloat1622float2(wp2[1]);
        float2 w2 = __bfloat1622float2(wp2[2]);
        float2 w3 = __bfloat1622float2(wp2[3]);

        acc = fmaf(x0.x, w0.x, acc);
        acc = fmaf(x0.y, w0.y, acc);
        acc = fmaf(x0.z, w1.x, acc);
        acc = fmaf(x0.w, w1.y, acc);
        acc = fmaf(x1.x, w2.x, acc);
        acc = fmaf(x1.y, w2.y, acc);
        acc = fmaf(x1.z, w3.x, acc);
        acc = fmaf(x1.w, w3.y, acc);
    }

    for (int i = (k8 << 3) + lane; i < K; i += 32) {
        acc = fmaf(xrow[i], __bfloat162float(wrow[i]), acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Y[static_cast<int64_t>(m) * N + n] = acc;
    }
}

inline void launch_assistant_gemm_bf16(
    const float* X, const __nv_bfloat16* W, float* Y,
    int M, int N, int K, cudaStream_t stream)
{
    constexpr int kWarpsPerBlock = 8;
    dim3 block(kWarpsPerBlock * 32);
    dim3 grid((N + kWarpsPerBlock - 1) / kWarpsPerBlock, M);
    assistant_gemm_bf16_kernel<<<grid, block, 0, stream>>>(X, W, Y, M, N, K);
}

// ============================================================================
// Concat [e(tok) || h] into [2 * backbone_hidden_size]
// e(tok) = backbone_embed_table[tok] * sqrt(backbone_hidden_size)
// ============================================================================
__global__ void assistant_concat_embed_hidden_kernel(
    const __nv_bfloat16* __restrict__ backbone_embed_table, // [vocab_size, D_bb]
    int32_t                           token_id,
    const int32_t*       __restrict__ d_token_id,           // optional device token_id
    const float*         __restrict__ h_backbone,           // [D_bb]
    float*               __restrict__ out_concat,           // [2 * D_bb]
    int D_bb, int vocab_size, float embed_scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D_bb) return;

    int tid = (d_token_id != nullptr) ? *d_token_id : token_id;
    if (tid < 0 || tid >= vocab_size) tid = 0;

    float e = __bfloat162float(backbone_embed_table[static_cast<int64_t>(tid) * D_bb + i]) * embed_scale;
    out_concat[i]        = e;
    out_concat[D_bb + i] = h_backbone[i];
}

// ============================================================================
// Cross-Attention over Target Backbone's Shared KV Cache (q_len = 1)
// Attends over [start_pos, kv_len - 1] in target's sliding (ring), linear global,
// or paged global cache (O(1) per-token lookup: page_table[t >> 9] + (t & 511)).
// ============================================================================
template <bool USE_FP8_KV>
__global__ void gemma4_assistant_cross_attn_kernel(
    const float* __restrict__ q,       // [n_q_heads, head_dim]
    const void*  __restrict__ k_cache, // [cache_cap, n_kv_heads, head_dim]
    const void*  __restrict__ v_cache, // [cache_cap, n_kv_heads, head_dim]
    float*       __restrict__ out,     // [n_q_heads, head_dim]
    int n_q_heads, int n_kv_heads, int head_dim,
    int kv_len, int cache_cap, int sliding_window, bool is_sliding,
    float attn_scale, float k_scale, float v_scale,
    const int*   __restrict__ d_page_table  = nullptr,
    void* const* __restrict__ d_k_page_ptrs = nullptr,
    void* const* __restrict__ d_v_page_ptrs = nullptr,
    int page_size = kGemma4KvPageTokens)
{
    int qh = blockIdx.x;
    if (qh >= n_q_heads) return;

    int gqa = n_q_heads / n_kv_heads;
    int kvh = qh / gqa;

    int start_pos = 0;
    if (is_sliding && kv_len > sliding_window) {
        start_pos = kv_len - sliding_window;
    }
    int end_pos = kv_len - 1;

    extern __shared__ float smem[];
    float* q_sh   = smem;                // [head_dim]
    float* acc_sh = smem + head_dim;     // [head_dim]
    float* red_sh = smem + 2 * head_dim; // [32]

    const float* q_ptr = q + static_cast<int64_t>(qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_sh[d]   = q_ptr[d] * attn_scale;
        acc_sh[d] = 0.0f;
    }
    __syncthreads();

    float m_i = -1e30f;
    float l_i = 0.0f;
    const int kv_stride   = n_kv_heads * head_dim;
    const int kv_head_off = kvh * head_dim;
    const bool use_paged  = (!is_sliding && d_page_table != nullptr
                             && d_k_page_ptrs != nullptr && page_size > 0);

    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_cache);
    const uint8_t*       v_u8   = static_cast<const uint8_t*>(v_cache);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);

    int lane   = threadIdx.x & 31;
    int wid    = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;

    for (int t = start_pos; t <= end_pos; ++t) {
        const uint8_t*       tk_u8   = k_u8;
        const uint8_t*       tv_u8   = v_u8;
        const __nv_bfloat16* tk_bf16 = k_bf16;
        const __nv_bfloat16* tv_bf16 = v_bf16;
        int slot = 0;

        if (use_paged) {
            // O(1) paged KV address lookup per token:
            // page_size == 512 fast path uses shift/mask (t >> 9, t & 511).
            const int logical_page = (page_size == kGemma4KvPageTokens)
                ? (t >> kGemma4KvPageShift) : (t / page_size);
            const int phys_page = d_page_table[logical_page];
            if (phys_page < 0) continue;
            const void* kp = d_k_page_ptrs[phys_page];
            const void* vp = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_page] : kp;
            if (kp == nullptr || vp == nullptr) continue;
            tk_u8   = static_cast<const uint8_t*>(kp);
            tv_u8   = static_cast<const uint8_t*>(vp);
            tk_bf16 = static_cast<const __nv_bfloat16*>(kp);
            tv_bf16 = static_cast<const __nv_bfloat16*>(vp);
            slot    = (page_size == kGemma4KvPageTokens)
                ? (t & kGemma4KvPageMask) : (t % page_size);
        } else {
            slot = is_sliding ? (t % cache_cap) : t;
            if (slot < 0 || slot >= cache_cap) continue;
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
    float* out_ptr = out + static_cast<int64_t>(qh) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        out_ptr[d] = acc_sh[d] * inv_l;
    }
}

// ============================================================================
// Standalone Gemma4AssistantDrafter
// ============================================================================
class Gemma4AssistantDrafter {
public:
    Gemma4AssistantConfig cfg;
    G4MmapFile            model_file;

    uint8_t*              d_weight_slab     = nullptr;
    uint64_t              weight_slab_bytes = 0;

    __nv_bfloat16*        d_embed_tokens    = nullptr; // [262144, 1024] (tied lm_head)
    uint8_t*              d_lm_head_q4      = nullptr; // [262144, 512] Q4_0 packed
    __half*               d_lm_head_scale   = nullptr; // [262144, 32]  Q4_0 scales
    __nv_bfloat16*        d_norm            = nullptr; // [1024]
    __nv_bfloat16*        d_pre_projection  = nullptr; // [1024, 5632]
    __nv_bfloat16*        d_post_projection = nullptr; // [2816, 1024]
    std::vector<Gemma4AssistantLayer> layers;

    // Scratch buffers (all F32 except d_argmax_*)
    float*   d_concat_in   = nullptr; // [5632]
    float*   d_h           = nullptr; // [1024]
    float*   d_h_norm      = nullptr; // [1024]
    float*   d_q           = nullptr; // [8192] (max(16*256, 16*512))
    float*   d_attn_out    = nullptr; // [8192]
    float*   d_o_out       = nullptr; // [1024]
    float*   d_mlp_gate    = nullptr; // [8192]
    float*   d_mlp_up      = nullptr; // [8192]
    float*   d_mlp_act     = nullptr; // [8192]
    float*   d_mlp_out     = nullptr; // [1024]
    float*   d_proj_state  = nullptr; // [2816]
    float*   d_logits      = nullptr; // [262144]
    float*   d_argmax_vals = nullptr; // [256]
    static constexpr int kMaxDraftGamma = 16;
    int32_t* d_argmax_idxs    = nullptr; // [256]
    int32_t* d_argmax_out     = nullptr; // [1]
    int32_t* d_draft_out      = nullptr; // [kMaxDraftGamma]
    int32_t* h_draft_out      = nullptr; // pinned [kMaxDraftGamma]
    float*   d_attn_split_m   = nullptr;
    float*   d_attn_split_l   = nullptr;
    float*   d_attn_split_out = nullptr;

    std::vector<void*> gpu_allocs;
    bool               loaded = false;

    ~Gemma4AssistantDrafter() { unload(); }

    void unload() {
        for (void* p : gpu_allocs) {
            if (p) cudaFree(p);
        }
        gpu_allocs.clear();
        if (h_draft_out) {
            cudaFreeHost(h_draft_out);
            h_draft_out = nullptr;
        }
        d_draft_out = nullptr;
        d_weight_slab     = nullptr;
        weight_slab_bytes = 0;
        d_embed_tokens    = nullptr;
        d_lm_head_q4      = nullptr;
        d_lm_head_scale   = nullptr;
        d_norm            = nullptr;
        d_pre_projection  = nullptr;
        d_post_projection = nullptr;
        d_concat_in       = nullptr;
        d_h               = nullptr;
        d_h_norm          = nullptr;
        d_q               = nullptr;
        d_attn_out        = nullptr;
        d_o_out           = nullptr;
        d_mlp_gate        = nullptr;
        d_mlp_up          = nullptr;
        d_mlp_act         = nullptr;
        d_mlp_out         = nullptr;
        d_proj_state      = nullptr;
        d_logits          = nullptr;
        d_argmax_vals     = nullptr;
        d_argmax_idxs     = nullptr;
        d_argmax_out      = nullptr;
        layers.clear();
        model_file.close_file();
        loaded = false;
    }

    size_t weight_bytes() const { return static_cast<size_t>(weight_slab_bytes); }

    size_t scratch_bytes() const {
        size_t floats = static_cast<size_t>(2 * cfg.backbone_hidden_size) + // d_concat_in
                        static_cast<size_t>(cfg.hidden_size) * 4 +            // d_h, d_h_norm, d_o_out, d_mlp_out
                        static_cast<size_t>(cfg.num_attention_heads * cfg.global_head_dim) * 2 + // d_q, d_attn_out
                        static_cast<size_t>(cfg.intermediate_size) * 3 +      // d_mlp_gate, d_mlp_up, d_mlp_act
                        static_cast<size_t>(cfg.backbone_hidden_size) +       // d_proj_state
                        static_cast<size_t>(cfg.vocab_size) +                 // d_logits
                        256ULL;                                               // d_argmax_vals
        size_t ints = 257ULL;                                                 // d_argmax_idxs + d_argmax_out
        return floats * sizeof(float) + ints * sizeof(int32_t);
    }

    size_t total_vram_bytes() const { return weight_bytes() + scratch_bytes(); }

    bool load(const std::string& g4as_path, std::string* err_out = nullptr) {
        unload();
        if (!model_file.open_file(g4as_path, err_out)) {
            return false;
        }

        const uint64_t payload_sz = model_file.payload_size();
        if (payload_sz == 0) {
            if (err_out) *err_out = "Empty payload in g4as file: " + g4as_path;
            unload();
            return false;
        }

        // Stream weight slab directly from disk to GPU
        GEMMA4_ASST_CUDA_CHECK(cudaMalloc(&d_weight_slab, payload_sz));
        gpu_allocs.push_back(d_weight_slab);
        weight_slab_bytes = payload_sz;

        constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL;
        void* h_stage = nullptr;
        GEMMA4_ASST_CUDA_CHECK(cudaMallocHost(&h_stage, std::min<uint64_t>(kChunk, payload_sz)));

        const int      fd         = model_file.fd();
        const uint64_t data_start = model_file.header().data_start;
        uint64_t       copied     = 0;
        while (copied < payload_sz) {
            size_t to_read = static_cast<size_t>(std::min<uint64_t>(kChunk, payload_sz - copied));
            size_t got = 0;
            while (got < to_read) {
                ssize_t r = ::pread(fd, static_cast<uint8_t*>(h_stage) + got,
                                    to_read - got, static_cast<off_t>(data_start + copied + got));
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) {
                    cudaFreeHost(h_stage);
                    if (err_out) *err_out = "pread failed on g4as file: " + g4as_path;
                    unload();
                    return false;
                }
                got += static_cast<size_t>(r);
            }
            GEMMA4_ASST_CUDA_CHECK(cudaMemcpy(d_weight_slab + copied, h_stage, to_read, cudaMemcpyHostToDevice));
            ::posix_fadvise(fd, static_cast<off_t>(data_start + copied), static_cast<off_t>(to_read),
                            POSIX_FADV_DONTNEED);
            copied += to_read;
        }
        GEMMA4_ASST_CUDA_CHECK(cudaFreeHost(h_stage));

        // Bind global tensors & infer dynamic dims (supports both 26B-A4B D_bb=2816 and dense 12B D_bb=3840)
        {
            G4TensorView emb_tv  = find_either("embed_tokens", "model.embed_tokens.weight");
            G4TensorView pre_tv  = find_either("pre_projection", "pre_projection.weight");
            G4TensorView post_tv = find_either("post_projection", "post_projection.weight");
            G4TensorView g0_tv   = find_either("L0.mlp.gate_proj", "model.layers.0.mlp.gate_proj.weight");
            if (emb_tv.valid() && emb_tv.ndim >= 2) {
                cfg.vocab_size  = static_cast<int>(emb_tv.shape[0]);
                cfg.hidden_size = static_cast<int>(emb_tv.shape[1]);
            }
            if (pre_tv.valid() && pre_tv.ndim >= 2) {
                cfg.hidden_size          = static_cast<int>(pre_tv.shape[0]);
                cfg.backbone_hidden_size = static_cast<int>(pre_tv.shape[1]) / 2;
            }
            if (post_tv.valid() && post_tv.ndim >= 2) {
                cfg.backbone_hidden_size = static_cast<int>(post_tv.shape[0]);
            }
            if (g0_tv.valid() && g0_tv.ndim >= 2) {
                cfg.intermediate_size = static_cast<int>(g0_tv.shape[0]);
            }
        }
        d_embed_tokens    = bind_bf16("embed_tokens", "model.embed_tokens.weight", err_out);
        d_norm            = bind_bf16("norm", "model.norm.weight", err_out);
        d_pre_projection  = bind_bf16("pre_projection", "pre_projection.weight", err_out);
        d_post_projection = bind_bf16("post_projection", "post_projection.weight", err_out);
        if (!d_embed_tokens || !d_norm || !d_pre_projection || !d_post_projection) {
            unload();
            return false;
        }

        // Bind 4 KV-shared layers (L0..L2 sliding, L3 full)
        layers.resize(cfg.num_hidden_layers);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            Gemma4AssistantLayer& dl = layers[l];
            dl.is_global  = cfg.is_global_layer(l);
            dl.head_dim   = dl.is_global ? cfg.global_head_dim : cfg.head_dim;
            dl.n_kv_heads = dl.is_global ? cfg.num_global_kv_heads : cfg.num_key_value_heads;
            dl.rotary_dim = dl.is_global
                ? static_cast<int>(dl.head_dim * cfg.global_partial_rotary)
                : dl.head_dim;
            dl.rope_theta = dl.is_global ? cfg.global_rope_theta : cfg.sliding_rope_theta;

            std::string lp = "L" + std::to_string(l) + ".";
            std::string hp = "model.layers." + std::to_string(l) + ".";

            dl.input_layernorm            = bind_bf16(lp + "input_layernorm", hp + "input_layernorm.weight", err_out);
            dl.post_attention_layernorm   = bind_bf16(lp + "post_attention_layernorm", hp + "post_attention_layernorm.weight", err_out);
            dl.pre_feedforward_layernorm  = bind_bf16(lp + "pre_feedforward_layernorm", hp + "pre_feedforward_layernorm.weight", err_out);
            dl.post_feedforward_layernorm = bind_bf16(lp + "post_feedforward_layernorm", hp + "post_feedforward_layernorm.weight", err_out);

            G4TensorView ls = find_either(lp + "layer_scalar", hp + "layer_scalar");
            dl.layer_scalar = read_scalar_bf16_or_f32(ls, 1.0f);

            dl.q_norm   = bind_bf16(lp + "attn.q_norm", hp + "self_attn.q_norm.weight", err_out);
            dl.q_proj   = bind_bf16(lp + "attn.q_proj", hp + "self_attn.q_proj.weight", err_out);
            dl.o_proj   = bind_bf16(lp + "attn.o_proj", hp + "self_attn.o_proj.weight", err_out);
            dl.mlp_gate = bind_bf16(lp + "mlp.gate_proj", hp + "mlp.gate_proj.weight", err_out);
            dl.mlp_up   = bind_bf16(lp + "mlp.up_proj", hp + "mlp.up_proj.weight", err_out);
            dl.mlp_down = bind_bf16(lp + "mlp.down_proj", hp + "mlp.down_proj.weight", err_out);

            if (!dl.input_layernorm || !dl.post_attention_layernorm ||
                !dl.pre_feedforward_layernorm || !dl.post_feedforward_layernorm ||
                !dl.q_norm || !dl.q_proj || !dl.o_proj ||
                !dl.mlp_gate || !dl.mlp_up || !dl.mlp_down) {
                unload();
                return false;
            }
        }

        // Allocate scratch buffers
        const int max_q_dim = cfg.num_attention_heads * cfg.global_head_dim;
        d_concat_in   = alloc_gpu<float>(static_cast<size_t>(2) * cfg.backbone_hidden_size);
        d_h           = alloc_gpu<float>(cfg.hidden_size);
        d_h_norm      = alloc_gpu<float>(cfg.hidden_size);
        d_q           = alloc_gpu<float>(max_q_dim);
        d_attn_out    = alloc_gpu<float>(max_q_dim);
        d_o_out       = alloc_gpu<float>(cfg.hidden_size);
        d_mlp_gate    = alloc_gpu<float>(cfg.intermediate_size);
        d_mlp_up      = alloc_gpu<float>(cfg.intermediate_size);
        d_mlp_act     = alloc_gpu<float>(cfg.intermediate_size);
        d_mlp_out     = alloc_gpu<float>(cfg.hidden_size);
        d_proj_state  = alloc_gpu<float>(cfg.backbone_hidden_size);
        d_logits      = alloc_gpu<float>(cfg.vocab_size);
        d_argmax_vals    = alloc_gpu<float>(256);
        d_argmax_idxs    = alloc_gpu<int32_t>(256);
        d_argmax_out     = alloc_gpu<int32_t>(1);
        d_draft_out      = alloc_gpu<int32_t>(kMaxDraftGamma);
        GEMMA4_ASST_CUDA_CHECK(cudaHostAlloc(&h_draft_out, kMaxDraftGamma * sizeof(int32_t), cudaHostAllocDefault));
        d_attn_split_m   = alloc_gpu<float>(cfg.num_attention_heads * 16);
        d_attn_split_l   = alloc_gpu<float>(cfg.num_attention_heads * 16);
        d_attn_split_out = alloc_gpu<float>(static_cast<size_t>(cfg.num_attention_heads) * 16 * cfg.global_head_dim);
        // Quantize assistant tied lm_head [vocab, 1024] BF16 (537 MB) -> Q4_0 (151 MB) on GPU
        {
            int n_groups = cfg.hidden_size >> 5;
            d_lm_head_q4    = alloc_gpu<uint8_t>(static_cast<size_t>(cfg.vocab_size) * (cfg.hidden_size / 2));
            d_lm_head_scale = alloc_gpu<__half>(static_cast<size_t>(cfg.vocab_size) * n_groups);
            int64_t total_g = static_cast<int64_t>(cfg.vocab_size) * n_groups;
            int qblocks = static_cast<int>((total_g + 255) / 256);
            quantize_bf16_to_q4_kernel<<<qblocks, 256>>>(
                d_embed_tokens, d_lm_head_q4, d_lm_head_scale, cfg.vocab_size, cfg.hidden_size);
            GEMMA4_ASST_CUDA_CHECK(cudaDeviceSynchronize());
        }

        loaded = true;
        return true;
    }

    // Bind target backbone KV cache layer indices and KV head counts (e.g., 26B: 28/29 & 8/2; 12B: 46/47 & 8/1)
    void bind_backbone_kv_layout(int sliding_layer, int global_layer, int sliding_kv_heads, int global_kv_heads) {
        if (sliding_layer >= 0) cfg.backbone_sliding_kv_layer = sliding_layer;
        if (global_layer  >= 0) cfg.backbone_global_kv_layer  = global_layer;
        if (sliding_kv_heads > 0) cfg.num_key_value_heads     = sliding_kv_heads;
        if (global_kv_heads  > 0) cfg.num_global_kv_heads     = global_kv_heads;
        for (auto& dl : layers) {
            dl.n_kv_heads = dl.is_global ? cfg.num_global_kv_heads : cfg.num_key_value_heads;
        }
    }

    // Core 1-step forward pass given [e(x) || h] in d_concat_in [5632]:
    //   1. pre_projection: [5632] -> [1024]
    //   2. 4x KV-shared Gemma4 layers (L0..L2 -> sliding_kv, L3 -> global_kv)
    //      with constant q_pos for Q RoPE
    //   3. Final RMSNorm (`norm`) -> last_hidden_state [1024]
    //   4. post_projection -> d_proj_state [2816] (for next recursive draft step)
    //   5. Tied lm_head (`embed_tokens`) -> logits [262144] -> greedy argmax token
    void forward_concat_step(
        const float*              d_concat_5632,
        const Gemma4SharedKVView& sliding_kv,
        const Gemma4SharedKVView& global_kv,
        int                       kv_len,
        int                       q_pos,
        float*                    d_out_proj_2816, // optional; defaults to internal d_proj_state
        int32_t*                  d_out_token_id,  // optional; defaults to internal d_argmax_out
        cudaStream_t              stream = nullptr)
    {
        const int D    = cfg.hidden_size;
        const int D_ff = cfg.intermediate_size;
        const int D_bb = cfg.backbone_hidden_size;

        // 1) pre_projection: [1, 5632] -> [1, 1024]
        launch_assistant_gemm_bf16(d_concat_5632, d_pre_projection, d_h, 1, D, 2 * D_bb, stream);

        // 2) 4 KV-shared decoder layers (cross-attending to target's frozen KV cache)
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const Gemma4AssistantLayer& dl = layers[l];
            const Gemma4SharedKVView&   kv = dl.is_global ? global_kv : sliding_kv;
            const int q_dim = cfg.num_attention_heads * dl.head_dim;

            // Input RMSNorm
            launch_rmsnorm(d_h, dl.input_layernorm, d_h_norm, 1, D, cfg.rms_norm_eps, 1.0f, stream);

            // Q projection only (no K/V projections; KV is shared from target)
            launch_assistant_gemm_bf16(d_h_norm, dl.q_proj, d_q, 1, q_dim, D, stream);

            // Per-head Q-norm + RoPE at constant q_pos
            head_rmsnorm_rope_kernel<<<cfg.num_attention_heads, 256, 0, stream>>>(
                d_q, dl.q_norm, 1, cfg.num_attention_heads, dl.head_dim,
                dl.rotary_dim, q_pos, dl.rope_theta, cfg.rms_norm_eps);

            // Cross-attention over target's shared KV cache (Split-K=16 FlashDecoding).
            // Paged global KV path uses O(1) lookup per token: page_table[t >> 9] + (t & 511).
            const bool   use_paged       = dl.is_global && kv.has_valid_paged_binding();
            const int*   page_table      = use_paged ? kv.d_page_table  : nullptr;
            void* const* k_page_ptrs     = use_paged ? kv.d_k_page_ptrs : nullptr;
            void* const* v_page_ptrs     = use_paged
                ? ((kv.d_v_page_ptrs != nullptr) ? kv.d_v_page_ptrs : kv.d_k_page_ptrs)
                : nullptr;
            const float  eff_k_scale     = kv.use_fp8_kv ? (use_paged ? kv.global_k_scale : kv.k_scale) : 1.0f;
            const float  eff_v_scale     = kv.use_fp8_kv ? (use_paged ? kv.global_v_scale : kv.v_scale) : 1.0f;
            const bool   splitk_paged_ok = !use_paged || (kv.page_size == kGemma4KvPageTokens);

            constexpr int kAssistSplitK = 16;
            if (kv_len > 0 && splitk_paged_ok && (dl.head_dim == 256 || dl.head_dim == 512)) {
                dim3 g_p1(cfg.num_attention_heads, kAssistSplitK);
                if (is_turbo_kv(kv.kv_format)) {
                    const int rot_blocks = (cfg.num_attention_heads + 7) / 8;
                    if (dl.head_dim == 256) {
                        turbo_fwht_heads_kernel<256, false><<<rot_blocks, 256, 0, stream>>>(d_q, cfg.num_attention_heads);
                        if (kv.kv_format == KvFormat::TURBO4) {
                            gemma4_attn_splitk_phase1_turbo_kernel<256, 4, kAssistSplitK><<<g_p1, 256, 0, stream>>>(
                                d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                                1, cfg.num_attention_heads, dl.n_kv_heads,
                                kv_len - 1, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                                1.0f, nullptr, page_table, k_page_ptrs, v_page_ptrs);
                        } else {
                            gemma4_attn_splitk_phase1_turbo_kernel<256, 3, kAssistSplitK><<<g_p1, 256, 0, stream>>>(
                                d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                                1, cfg.num_attention_heads, dl.n_kv_heads,
                                kv_len - 1, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                                1.0f, nullptr, page_table, k_page_ptrs, v_page_ptrs);
                        }
                        gemma4_attn_splitk_phase2_kernel<256, kAssistSplitK><<<cfg.num_attention_heads, 256, 0, stream>>>(
                            d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, cfg.num_attention_heads);
                        turbo_fwht_heads_kernel<256, true><<<rot_blocks, 256, 0, stream>>>(d_attn_out, cfg.num_attention_heads);
                    } else {
                        turbo_fwht_heads_kernel<512, false><<<rot_blocks, 256, 0, stream>>>(d_q, cfg.num_attention_heads);
                        if (kv.kv_format == KvFormat::TURBO4) {
                            gemma4_attn_splitk_phase1_turbo_kernel<512, 4, kAssistSplitK><<<g_p1, 256, 0, stream>>>(
                                d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                                1, cfg.num_attention_heads, dl.n_kv_heads,
                                kv_len - 1, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                                1.0f, nullptr, page_table, k_page_ptrs, v_page_ptrs);
                        } else {
                            gemma4_attn_splitk_phase1_turbo_kernel<512, 3, kAssistSplitK><<<g_p1, 256, 0, stream>>>(
                                d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                                1, cfg.num_attention_heads, dl.n_kv_heads,
                                kv_len - 1, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                                1.0f, nullptr, page_table, k_page_ptrs, v_page_ptrs);
                        }
                        gemma4_attn_splitk_phase2_kernel<512, kAssistSplitK><<<cfg.num_attention_heads, 256, 0, stream>>>(
                            d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, cfg.num_attention_heads);
                        turbo_fwht_heads_kernel<512, true><<<rot_blocks, 256, 0, stream>>>(d_attn_out, cfg.num_attention_heads);
                    }
                } else if (dl.head_dim == 256) {
                    if (kv.use_fp8_kv) {
                        gemma4_attn_splitk_phase1_kernel<256, true, kAssistSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            1, cfg.num_attention_heads, dl.n_kv_heads,
                            kv_len - 1, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                            1.0f, eff_k_scale, eff_v_scale, nullptr,
                            page_table, k_page_ptrs, v_page_ptrs);
                    } else {
                        gemma4_attn_splitk_phase1_kernel<256, false, kAssistSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            1, cfg.num_attention_heads, dl.n_kv_heads,
                            kv_len - 1, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                            1.0f, 1.0f, 1.0f, nullptr,
                            page_table, k_page_ptrs, v_page_ptrs);
                    }
                    gemma4_attn_splitk_phase2_kernel<256, kAssistSplitK><<<cfg.num_attention_heads, 256, 0, stream>>>(
                        d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, cfg.num_attention_heads);
                } else {
                    if (kv.use_fp8_kv) {
                        gemma4_attn_splitk_phase1_kernel<512, true, kAssistSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            1, cfg.num_attention_heads, dl.n_kv_heads,
                            kv_len - 1, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                            1.0f, eff_k_scale, eff_v_scale, nullptr,
                            page_table, k_page_ptrs, v_page_ptrs);
                    } else {
                        gemma4_attn_splitk_phase1_kernel<512, false, kAssistSplitK><<<g_p1, 256, 0, stream>>>(
                            d_q, kv.k_cache, kv.v_cache, d_attn_split_m, d_attn_split_l, d_attn_split_out,
                            1, cfg.num_attention_heads, dl.n_kv_heads,
                            kv_len - 1, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                            1.0f, 1.0f, 1.0f, nullptr,
                            page_table, k_page_ptrs, v_page_ptrs);
                    }
                    gemma4_attn_splitk_phase2_kernel<512, kAssistSplitK><<<cfg.num_attention_heads, 256, 0, stream>>>(
                        d_attn_split_m, d_attn_split_l, d_attn_split_out, d_attn_out, cfg.num_attention_heads);
                }
            } else {
                size_t smem_bytes = static_cast<size_t>(2 * dl.head_dim + 32) * sizeof(float);
                if (kv.use_fp8_kv) {
                    gemma4_assistant_cross_attn_kernel<true><<<cfg.num_attention_heads, 256, smem_bytes, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        cfg.num_attention_heads, dl.n_kv_heads, dl.head_dim,
                        kv_len, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                        1.0f, eff_k_scale, eff_v_scale,
                        page_table, k_page_ptrs, v_page_ptrs, kv.page_size);
                } else {
                    gemma4_assistant_cross_attn_kernel<false><<<cfg.num_attention_heads, 256, smem_bytes, stream>>>(
                        d_q, kv.k_cache, kv.v_cache, d_attn_out,
                        cfg.num_attention_heads, dl.n_kv_heads, dl.head_dim,
                        kv_len, kv.cache_cap, cfg.sliding_window, !dl.is_global,
                        1.0f, 1.0f, 1.0f,
                        page_table, k_page_ptrs, v_page_ptrs, kv.page_size);
                }
            }

            // Output projection + post_attention_layernorm + residual add
            launch_assistant_gemm_bf16(d_attn_out, dl.o_proj, d_o_out, 1, D, q_dim, stream);
            launch_rmsnorm(d_o_out, dl.post_attention_layernorm, d_o_out, 1, D, cfg.rms_norm_eps, 1.0f, stream);
            residual_add_scale_kernel<<<(D + 255) / 256, 256, 0, stream>>>(d_h, d_h, d_o_out, D, 1.0f);

            // Dense GeGLU MLP (8x expansion: 1024 -> 8192 -> 1024)
            launch_rmsnorm(d_h, dl.pre_feedforward_layernorm, d_h_norm, 1, D, cfg.rms_norm_eps, 1.0f, stream);
            launch_assistant_gemm_bf16(d_h_norm, dl.mlp_gate, d_mlp_gate, 1, D_ff, D, stream);
            launch_assistant_gemm_bf16(d_h_norm, dl.mlp_up, d_mlp_up, 1, D_ff, D, stream);
            geglu_tanh_kernel<<<(D_ff + 255) / 256, 256, 0, stream>>>(d_mlp_gate, d_mlp_up, d_mlp_act, D_ff);
            launch_assistant_gemm_bf16(d_mlp_act, dl.mlp_down, d_mlp_out, 1, D, D_ff, stream);
            launch_rmsnorm(d_mlp_out, dl.post_feedforward_layernorm, d_mlp_out, 1, D, cfg.rms_norm_eps, 1.0f, stream);

            // Residual add + layer_scalar
            residual_add_scale_kernel<<<(D + 255) / 256, 256, 0, stream>>>(
                d_h, d_h, d_mlp_out, D, dl.layer_scalar);
        }

        // 3) Final RMSNorm -> last_hidden_state (in d_h_norm)
        launch_rmsnorm(d_h, d_norm, d_h_norm, 1, D, cfg.rms_norm_eps, 1.0f, stream);

        // 4) post_projection: [1, 1024] -> [1, 2816]
        float* proj_dst = (d_out_proj_2816 != nullptr) ? d_out_proj_2816 : d_proj_state;
        launch_assistant_gemm_bf16(d_h_norm, d_post_projection, proj_dst, 1, D_bb, D, stream);

        // 5) Tied lm_head (`embed_tokens`) + greedy argmax (no softcap on assistant)
        constexpr int kWarpsPerBlock = 8;
        int grid = (cfg.vocab_size + kWarpsPerBlock - 1) / kWarpsPerBlock;
        lm_head_q4_softcap_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(
            d_h_norm, d_lm_head_q4, d_lm_head_scale, d_logits, cfg.vocab_size, D, cfg.final_logit_softcapping);

        int32_t* tok_dst = (d_out_token_id != nullptr) ? d_out_token_id : d_argmax_out;
        argmax_block_kernel<<<256, 256, 0, stream>>>(d_logits, d_argmax_vals, d_argmax_idxs, cfg.vocab_size);
        argmax_final_kernel<<<1, 256, 0, stream>>>(d_argmax_vals, d_argmax_idxs, tok_dst, 256);
    }

    // Multi-token autoregressive drafting round (gamma steps, greedy):
    //   - Step k=0: input = [e(last_token) || h_backbone]
    //   - Step k>0: input = [e(draft[k-1]) || d_proj_state]
    //   - Constant q_pos = kv_len across all k steps in the round.
    std::vector<int32_t> draft_tokens(
        int32_t                   last_token_id,
        const float*              d_backbone_hidden_2816,
        const __nv_bfloat16*      d_backbone_embed_table,
        const Gemma4SharedKVView& sliding_kv,
        const Gemma4SharedKVView& global_kv,
        int                       kv_len,
        int                       gamma,
        cudaStream_t              stream = nullptr)
    {
        std::vector<int32_t> drafted;
        if (!loaded || gamma <= 0) return drafted;
        drafted.reserve(gamma);

        const int   D_bb        = cfg.backbone_hidden_size;
        const float embed_scale = std::sqrt(static_cast<float>(D_bb));
        const int   q_pos       = kv_len;

        // Wave 3: sync-free frozen-KV multi-step draft loop (eliminates gamma-1 host syncs per round)
        for (int base = 0; base < gamma; base += kMaxDraftGamma) {
            const int chunk = std::min(kMaxDraftGamma, gamma - base);
            for (int c = 0; c < chunk; ++c) {
                const int k = base + c;
                const float*   h_src     = (k == 0) ? d_backbone_hidden_2816 : d_proj_state;
                const int32_t* d_tok_src = (k == 0) ? nullptr
                                         : (c == 0 ? d_argmax_out : (d_draft_out + c - 1));
                int32_t        h_tok_id  = (k == 0) ? last_token_id : 0;

                assistant_concat_embed_hidden_kernel<<<(D_bb + 255) / 256, 256, 0, stream>>>(
                    d_backbone_embed_table, h_tok_id, d_tok_src, h_src, d_concat_in,
                    D_bb, cfg.vocab_size, embed_scale);

                forward_concat_step(d_concat_in, sliding_kv, global_kv, kv_len, q_pos,
                                    d_proj_state, d_draft_out + c, stream);
            }
            if (base + chunk < gamma) {
                GEMMA4_ASST_CUDA_CHECK(cudaMemcpyAsync(
                    d_argmax_out, d_draft_out + chunk - 1, sizeof(int32_t),
                    cudaMemcpyDeviceToDevice, stream));
            }
            GEMMA4_ASST_CUDA_CHECK(cudaMemcpyAsync(
                h_draft_out, d_draft_out, static_cast<size_t>(chunk) * sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream));
            GEMMA4_ASST_CUDA_CHECK(cudaStreamSynchronize(stream));
            for (int c = 0; c < chunk; ++c) {
                drafted.push_back(h_draft_out[c]);
            }
        }
        return drafted;
    }

private:
    template <typename T>
    T* alloc_gpu(size_t count) {
        T* ptr = nullptr;
        GEMMA4_ASST_CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
        gpu_allocs.push_back(ptr);
        return ptr;
    }

    G4TensorView find_either(const std::string& short_name, const std::string& hf_name) const {
        G4TensorView tv = model_file.find(short_name);
        if (tv.valid()) return tv;
        return model_file.find(hf_name);
    }

    __nv_bfloat16* bind_bf16(const std::string& short_name, const std::string& hf_name, std::string* err_out) const {
        G4TensorView tv = find_either(short_name, hf_name);
        if (!tv.valid()) {
            if (err_out) *err_out = "Missing required assistant tensor: " + short_name;
            return nullptr;
        }
        return reinterpret_cast<__nv_bfloat16*>(d_weight_slab + tv.rel_offset);
    }

    static float read_scalar_bf16_or_f32(const G4TensorView& tv, float fallback) {
        if (!tv.valid() || tv.nbytes == 0) return fallback;
        auto dt = static_cast<G4DType>(tv.dtype);
        if (dt == G4DType::BF16 && tv.nbytes >= 2) {
            uint16_t b = 0;
            std::memcpy(&b, tv.data, sizeof(uint16_t));
            uint32_t u = static_cast<uint32_t>(b) << 16;
            float f = fallback;
            std::memcpy(&f, &u, sizeof(float));
            return f;
        }
        if (dt == G4DType::F32 && tv.nbytes >= 4) {
            float f = fallback;
            std::memcpy(&f, tv.data, sizeof(float));
            return f;
        }
        return fallback;
    }
};

} // namespace gemma4
