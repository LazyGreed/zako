#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace gemma4 {

#ifndef GEMMA4_KV_PAGE_TOKENS_DEFINED
#define GEMMA4_KV_PAGE_TOKENS_DEFINED
static constexpr int kGemma4KvPageTokens = 512;
static constexpr int kGemma4KvPageShift  = 9;
static constexpr int kGemma4KvPageMask   = kGemma4KvPageTokens - 1;
#endif

// ============================================================================
// FlashDecoding Split-KV (GQA-Grouped) for Gemma 4 Long-Context Decode
//
// Eliminates the 8x redundant KV bandwidth waste of per-Q-head CTAs on global
// layers (n_q_heads=16, n_kv_heads=2, head_dim=512, GQA=8) by:
//   1. Assigning all GQA_GROUP Q heads sharing a KV head to the same CTA.
//   2. Cooperatively loading T_TILE=8 KV tokens in 100%-coalesced 128-bit
//      (uint4) transactions, converting FP8 E4M3 -> FP16 via native hardware
//      fp8x2->half2 once into bank-conflict-free shared memory.
//   3. Computing tile-level online softmax across all GQA_GROUP Q heads in
//      parallel (rescaling accumulators once per 8 tokens instead of per token).
//   4. Splitting the KV sequence across num_splits CTAs (32..128) to saturate
//      all SMs (48 SMs on NVIDIA GB10 sm_121a), followed by an exact Phase 2
//      log-sum-exp reduction.
//   5. Reading `pos` from device pointer `d_pos_ptr` so the entire Phase 1 +
//      Phase 2 sequence is 100% CUDA-graph compatible.
//   6. Optional QSA-style block-max top-K sparse attention guarded by
//      ZAKO_GEMMA4_SPARSE_TOPK (default 0 = exact FlashDecoding).
// ============================================================================

struct FlashDecodeScratch {
    static constexpr int kDefaultMaxSplits = 128;
    static constexpr int kSparseBlockSize  = 64;

    float*   d_part_o          = nullptr; // [max_batch * max_q_heads, max_splits, max_head_dim]
    float*   d_part_m          = nullptr; // [max_batch * max_q_heads, max_splits]
    float*   d_part_l          = nullptr; // [max_batch * max_q_heads, max_splits]

    // Optional sparse top-K scratch (allocated lazily or upfront when max_seq > 0)
    float*   d_block_scores    = nullptr; // [max_batch * max_kv_heads, max_blocks]
    int32_t* d_selected_blocks = nullptr; // [max_batch * max_kv_heads, max_blocks]
    int32_t* d_num_selected    = nullptr; // [max_batch * max_kv_heads]

    int max_batch    = 0;
    int max_q_heads  = 0;
    int max_kv_heads = 0;
    int max_head_dim = 0;
    int max_splits   = kDefaultMaxSplits;
    int max_blocks   = 0;

    cudaError_t allocate(
        int batch_cap,
        int q_heads_cap,
        int head_dim_cap,
        int splits_cap = kDefaultMaxSplits,
        int kv_heads_cap = 8,
        int max_seq_for_sparse = 0)
    {
        destroy();
        max_batch    = batch_cap;
        max_q_heads  = q_heads_cap;
        max_kv_heads = kv_heads_cap;
        max_head_dim = head_dim_cap;
        max_splits   = std::min(splits_cap, kDefaultMaxSplits);
        max_blocks   = (max_seq_for_sparse > 0)
            ? ((max_seq_for_sparse + kSparseBlockSize - 1) / kSparseBlockSize)
            : 0;

        size_t n_bh = static_cast<size_t>(max_batch) * max_q_heads;
        cudaError_t err = cudaMalloc(&d_part_o, n_bh * max_splits * max_head_dim * sizeof(float));
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMalloc(&d_part_m, n_bh * max_splits * sizeof(float));
        if (err != cudaSuccess) { destroy(); return err; }
        err = cudaMalloc(&d_part_l, n_bh * max_splits * sizeof(float));
        if (err != cudaSuccess) { destroy(); return err; }

        if (max_blocks > 0) {
            size_t n_bkv = static_cast<size_t>(max_batch) * max_kv_heads;
            err = cudaMalloc(&d_block_scores, n_bkv * max_blocks * sizeof(float));
            if (err != cudaSuccess) { destroy(); return err; }
            err = cudaMalloc(&d_selected_blocks, n_bkv * max_blocks * sizeof(int32_t));
            if (err != cudaSuccess) { destroy(); return err; }
            err = cudaMalloc(&d_num_selected, n_bkv * sizeof(int32_t));
            if (err != cudaSuccess) { destroy(); return err; }
        }
        return cudaSuccess;
    }

    void destroy() {
        if (d_part_o)          { cudaFree(d_part_o);          d_part_o = nullptr; }
        if (d_part_m)          { cudaFree(d_part_m);          d_part_m = nullptr; }
        if (d_part_l)          { cudaFree(d_part_l);          d_part_l = nullptr; }
        if (d_block_scores)    { cudaFree(d_block_scores);    d_block_scores = nullptr; }
        if (d_selected_blocks) { cudaFree(d_selected_blocks); d_selected_blocks = nullptr; }
        if (d_num_selected)    { cudaFree(d_num_selected);    d_num_selected = nullptr; }
        max_batch = max_q_heads = max_kv_heads = max_head_dim = max_blocks = 0;
    }

    bool valid() const {
        return d_part_o != nullptr && d_part_m != nullptr && d_part_l != nullptr;
    }
};

namespace flash_decode_detail {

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

__device__ __forceinline__ uint32_t fp8x2_to_half2_u32(uint16_t raw2) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    uint32_t bits;
    memcpy(&bits, &h2, sizeof(uint32_t));
    return bits;
}

__device__ __forceinline__ void fp8_u4_to_half8x2(
    uint4 raw16, uint4& h_lo, uint4& h_hi)
{
    h_lo.x = fp8x2_to_half2_u32(static_cast<uint16_t>(raw16.x & 0xffffu));
    h_lo.y = fp8x2_to_half2_u32(static_cast<uint16_t>(raw16.x >> 16));
    h_lo.z = fp8x2_to_half2_u32(static_cast<uint16_t>(raw16.y & 0xffffu));
    h_lo.w = fp8x2_to_half2_u32(static_cast<uint16_t>(raw16.y >> 16));
    h_hi.x = fp8x2_to_half2_u32(static_cast<uint16_t>(raw16.z & 0xffffu));
    h_hi.y = fp8x2_to_half2_u32(static_cast<uint16_t>(raw16.z >> 16));
    h_hi.z = fp8x2_to_half2_u32(static_cast<uint16_t>(raw16.w & 0xffffu));
    h_hi.w = fp8x2_to_half2_u32(static_cast<uint16_t>(raw16.w >> 16));
}

__device__ __forceinline__ uint4 fp8_u2_to_half8(uint2 raw8) {
    uint4 out;
    out.x = fp8x2_to_half2_u32(static_cast<uint16_t>(raw8.x & 0xffffu));
    out.y = fp8x2_to_half2_u32(static_cast<uint16_t>(raw8.x >> 16));
    out.z = fp8x2_to_half2_u32(static_cast<uint16_t>(raw8.y & 0xffffu));
    out.w = fp8x2_to_half2_u32(static_cast<uint16_t>(raw8.y >> 16));
    return out;
}

__device__ __forceinline__ float dot_half8(const float q[8], uint4 h8) {
    __half2 a0, a1, a2, a3;
    memcpy(&a0, &h8.x, 4);
    memcpy(&a1, &h8.y, 4);
    memcpy(&a2, &h8.z, 4);
    memcpy(&a3, &h8.w, 4);
    float2 f0 = __half22float2(a0);
    float2 f1 = __half22float2(a1);
    float2 f2 = __half22float2(a2);
    float2 f3 = __half22float2(a3);
    return q[0] * f0.x + q[1] * f0.y
         + q[2] * f1.x + q[3] * f1.y
         + q[4] * f2.x + q[5] * f2.y
         + q[6] * f3.x + q[7] * f3.y;
}

__device__ __forceinline__ void fma_half8(float acc[8], float p, uint4 h8) {
    __half2 a0, a1, a2, a3;
    memcpy(&a0, &h8.x, 4);
    memcpy(&a1, &h8.y, 4);
    memcpy(&a2, &h8.z, 4);
    memcpy(&a3, &h8.w, 4);
    float2 f0 = __half22float2(a0);
    float2 f1 = __half22float2(a1);
    float2 f2 = __half22float2(a2);
    float2 f3 = __half22float2(a3);
    acc[0] = fmaf(p, f0.x, acc[0]);
    acc[1] = fmaf(p, f0.y, acc[1]);
    acc[2] = fmaf(p, f1.x, acc[2]);
    acc[3] = fmaf(p, f1.y, acc[3]);
    acc[4] = fmaf(p, f2.x, acc[4]);
    acc[5] = fmaf(p, f2.y, acc[5]);
    acc[6] = fmaf(p, f3.x, acc[6]);
    acc[7] = fmaf(p, f3.y, acc[7]);
}

__device__ __forceinline__ float dot_bf16x8(const float q[8], uint4 b8) {
    __nv_bfloat162 a0, a1, a2, a3;
    memcpy(&a0, &b8.x, 4);
    memcpy(&a1, &b8.y, 4);
    memcpy(&a2, &b8.z, 4);
    memcpy(&a3, &b8.w, 4);
    float2 f0 = __bfloat1622float2(a0);
    float2 f1 = __bfloat1622float2(a1);
    float2 f2 = __bfloat1622float2(a2);
    float2 f3 = __bfloat1622float2(a3);
    return q[0] * f0.x + q[1] * f0.y
         + q[2] * f1.x + q[3] * f1.y
         + q[4] * f2.x + q[5] * f2.y
         + q[6] * f3.x + q[7] * f3.y;
}

__device__ __forceinline__ void fma_bf16x8(float acc[8], float p, uint4 b8) {
    __nv_bfloat162 a0, a1, a2, a3;
    memcpy(&a0, &b8.x, 4);
    memcpy(&a1, &b8.y, 4);
    memcpy(&a2, &b8.z, 4);
    memcpy(&a3, &b8.w, 4);
    float2 f0 = __bfloat1622float2(a0);
    float2 f1 = __bfloat1622float2(a1);
    float2 f2 = __bfloat1622float2(a2);
    float2 f3 = __bfloat1622float2(a3);
    acc[0] = fmaf(p, f0.x, acc[0]);
    acc[1] = fmaf(p, f0.y, acc[1]);
    acc[2] = fmaf(p, f1.x, acc[2]);
    acc[3] = fmaf(p, f1.y, acc[3]);
    acc[4] = fmaf(p, f2.x, acc[4]);
    acc[5] = fmaf(p, f2.y, acc[5]);
    acc[6] = fmaf(p, f3.x, acc[6]);
    acc[7] = fmaf(p, f3.y, acc[7]);
}

inline int read_sparse_topk_env() {
    static int cached = []() -> int {
        const char* v = std::getenv("ZAKO_GEMMA4_SPARSE_TOPK");
        if (!v || !*v) return 0;
        int k = std::atoi(v);
        return (k > 0) ? k : 0;
    }();
    return cached;
}

} // namespace flash_decode_detail

// ============================================================================
// Optional Phase 0: Coarse Block-Max Top-K Selector (CUDA-graph safe)
// Guarded by ZAKO_GEMMA4_SPARSE_TOPK > 0; never launched in exact mode (default).
// Always retains first SINK_TOKENS=128 (2 blocks) and last RECENT_TOKENS=1024
// (16 blocks), plus top-K interior blocks scored by max Q dot K over the group.
// ============================================================================

template <int HEAD_DIM, bool FP8_KV, int GQA_GROUP>
__global__ void gemma4_flash_decode_sparse_score_kernel(
    const float* __restrict__ q,            // [B, n_q_heads, HEAD_DIM]
    const void*  __restrict__ k_cache,      // [cache_cap, n_kv_heads, HEAD_DIM]
    float*       __restrict__ block_scores, // [B * n_kv_heads, max_blocks]
    int B, int n_q_heads, int n_kv_heads,
    int pos_offset, int max_blocks,
    float attn_scale, float k_scale,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr)
{
    constexpr int BLOCK_SZ = FlashDecodeScratch::kSparseBlockSize; // 64
    int bkv = blockIdx.y;
    int b   = bkv / n_kv_heads;
    int kvh = bkv % n_kv_heads;
    if (b >= B) return;

    int p_off = (d_pos_ptr != nullptr) ? *d_pos_ptr : pos_offset;
    int q_pos = p_off + b;
    int total_len = q_pos + 1;
    int n_blocks  = (total_len + BLOCK_SZ - 1) / BLOCK_SZ;
    if (n_blocks > max_blocks) n_blocks = max_blocks;

    // Load Q ONCE per persistent block across all strided KV blocks
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5; // 0..GQA_GROUP-1
    if (wid >= GQA_GROUP) return;

    int qh = kvh * GQA_GROUP + wid;
    constexpr int ELEMS = HEAD_DIM / 32;
    const float* q_ptr = q + (static_cast<int64_t>(b) * n_q_heads + qh) * HEAD_DIM;
    float q_scale = FP8_KV ? (attn_scale * k_scale) : attn_scale;

    float q_r[ELEMS];
    int d_base = lane * ELEMS;
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) {
        q_r[i] = q_ptr[d_base + i] * q_scale;
    }

    const bool use_paged      = (d_page_table != nullptr && d_k_page_ptrs != nullptr);
    const int64_t kv_stride   = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const int64_t kv_head_off = static_cast<int64_t>(kvh) * HEAD_DIM;
    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_cache);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    float* out_scores = block_scores + static_cast<int64_t>(bkv) * max_blocks;

    __shared__ float s_wmax[8];

    for (int blk = blockIdx.x; blk < n_blocks; blk += gridDim.x) {
        if (blk < 2 || blk >= n_blocks - 16) {
            if (threadIdx.x == 0) out_scores[blk] = 1e30f;
            continue;
        }
        // Sample 2 representative tokens per 64-token block (32x bandwidth reduction)
        float max_sc = -1e30f;
        int t_start = blk * BLOCK_SZ;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int t = t_start + s * 32 + 16;
            if (t >= total_len) break;
            const uint8_t*       tk_u8   = k_u8;
            const __nv_bfloat16* tk_bf16 = k_bf16;
            int slot = t;
            if (use_paged) {
                int32_t phys_pg = d_page_table[t >> kGemma4KvPageShift];
                if (phys_pg < 0) continue;
                const void* kp = d_k_page_ptrs[phys_pg];
                tk_u8   = static_cast<const uint8_t*>(kp);
                tk_bf16 = static_cast<const __nv_bfloat16*>(kp);
                slot = t & kGemma4KvPageMask;
            }
            int64_t base = static_cast<int64_t>(slot) * kv_stride + kv_head_off + d_base;
            float dot = 0.0f;
            if constexpr (FP8_KV) {
                if constexpr (HEAD_DIM == 512) {
                    uint4 raw = __ldg(reinterpret_cast<const uint4*>(tk_u8 + base));
                    uint4 h0, h1;
                    flash_decode_detail::fp8_u4_to_half8x2(raw, h0, h1);
                    dot = flash_decode_detail::dot_half8(q_r, h0)
                        + flash_decode_detail::dot_half8(q_r + 8, h1);
                } else {
                    uint2 raw = __ldg(reinterpret_cast<const uint2*>(tk_u8 + base));
                    uint4 h0  = flash_decode_detail::fp8_u2_to_half8(raw);
                    dot = flash_decode_detail::dot_half8(q_r, h0);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < ELEMS; ++i) {
                    dot = fmaf(q_r[i], __bfloat162float(tk_bf16[base + i]), dot);
                }
            }
            dot = flash_decode_detail::warp_reduce_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            max_sc = fmaxf(max_sc, dot);
        }
        if (lane == 0) s_wmax[wid] = max_sc;
        __syncthreads();
        if (threadIdx.x == 0) {
            float gmax = -1e30f;
            #pragma unroll
            for (int w = 0; w < GQA_GROUP; ++w) gmax = fmaxf(gmax, s_wmax[w]);
            out_scores[blk] = gmax;
        }
        __syncthreads();
    }
}

__global__ void gemma4_flash_decode_sparse_select_kernel(
    const float* __restrict__ block_scores,    // [B * n_kv_heads, max_blocks]
    int32_t*     __restrict__ selected_blocks, // [B * n_kv_heads, max_blocks]
    int32_t*     __restrict__ num_selected,    // [B * n_kv_heads]
    int B, int n_kv_heads, int pos_offset, int max_blocks, int topk_blocks,
    const int32_t* __restrict__ d_pos_ptr)
{
    constexpr int BLOCK_SZ = FlashDecodeScratch::kSparseBlockSize;
    int bkv = blockIdx.x;
    int b   = bkv / n_kv_heads;
    if (b >= B) return;

    int p_off = (d_pos_ptr != nullptr) ? *d_pos_ptr : pos_offset;
    int total_len = p_off + b + 1;
    int n_blocks  = (total_len + BLOCK_SZ - 1) / BLOCK_SZ;
    if (n_blocks > max_blocks) n_blocks = max_blocks;

    const float* sc = block_scores + static_cast<int64_t>(bkv) * max_blocks;
    int32_t* dst    = selected_blocks + static_cast<int64_t>(bkv) * max_blocks;

    // If total blocks <= topk_blocks + 18, select all blocks (exact fallback)
    int budget = topk_blocks + 18;
    if (n_blocks <= budget) {
        for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) dst[i] = i;
        if (threadIdx.x == 0) num_selected[bkv] = n_blocks;
        return;
    }

    // Parallel threshold estimation: find approximate top-K cutoff via 32-bin histogram
    // or exact streaming top-K for small budget (single-block 256 threads).
    __shared__ float s_min;
    __shared__ float s_max;
    __shared__ int   s_count;

    float local_min =  1e30f;
    float local_max = -1e30f;
    for (int i = threadIdx.x + 2; i < n_blocks - 16; i += blockDim.x) {
        float v = sc[i];
        local_min = fminf(local_min, v);
        local_max = fmaxf(local_max, v);
    }
    local_min = -flash_decode_detail::warp_reduce_max(-local_min);
    local_max =  flash_decode_detail::warp_reduce_max(local_max);

    __shared__ float s_wmin[8], s_wmax[8];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) { s_wmin[wid] = local_min; s_wmax[wid] = local_max; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float mn = 1e30f, mx = -1e30f;
        for (int w = 0; w < 8; ++w) {
            mn = fminf(mn, s_wmin[w]);
            mx = fmaxf(mx, s_wmax[w]);
        }
        s_min = mn;
        s_max = mx;
        s_count = 0;
    }
    __syncthreads();

    // 16 iterations of binary search for tight threshold where count(sc >= hi) <= topk_blocks
    float lo = s_min;
    float hi = s_max;
    __shared__ int s_cnt_iter;
    for (int it = 0; it < 16; ++it) {
        float mid = 0.5f * (lo + hi);
        if (threadIdx.x == 0) s_cnt_iter = 0;
        __syncthreads();
        int c = 0;
        for (int i = threadIdx.x + 2; i < n_blocks - 16; i += blockDim.x) {
            if (sc[i] >= mid) ++c;
        }
        c = static_cast<int>(flash_decode_detail::warp_reduce_sum(static_cast<float>(c)));
        if (lane == 0 && c > 0) atomicAdd(&s_cnt_iter, c);
        __syncthreads();
        if (s_cnt_iter > topk_blocks) lo = mid;
        else                          hi = mid;
    }
    float thresh = hi;

    // Emit sink blocks [0, 2), recent blocks [n_blocks-16, n_blocks), and up to topk_blocks interior blocks
    int cap = (budget < max_blocks) ? budget : max_blocks;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        if (i < 2 || i >= n_blocks - 16) {
            int idx = atomicAdd(&s_count, 1);
            if (idx < cap) dst[idx] = i;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x + 2; i < n_blocks - 16; i += blockDim.x) {
        if (sc[i] >= thresh) {
            int idx = atomicAdd(&s_count, 1);
            if (idx < cap) dst[idx] = i;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        num_selected[bkv] = (s_count < cap) ? s_count : cap;
    }
}

// ============================================================================
// Phase 1: GQA-Grouped FlashDecoding Split-KV Kernel
//
// Template parameters:
//   HEAD_DIM  : 512 (global) or 256 (sliding)
//   FP8_KV    : true (F8_E4M3 with k_scale/v_scale) or false (BF16)
//   GQA_GROUP : number of Q heads sharing 1 KV head (8 for global, 2 for sliding,
//               also supports 1 or 4). Must divide 8 evenly.
//
// Grid  : (B * n_kv_heads, num_splits)
// Block : 256 threads (8 warps)
// ============================================================================

template <int HEAD_DIM, bool FP8_KV, int GQA_GROUP>
__global__ void __launch_bounds__(256, 2) gemma4_flash_decode_phase1_kernel(
    const float* __restrict__ q,         // [B, n_q_heads, HEAD_DIM]
    const void*  __restrict__ k_cache,   // [cache_cap, n_kv_heads, HEAD_DIM]
    const void*  __restrict__ v_cache,   // [cache_cap, n_kv_heads, HEAD_DIM]
    float*       __restrict__ d_part_o,  // [B * n_q_heads, max_splits, HEAD_DIM]
    float*       __restrict__ d_part_m,  // [B * n_q_heads, max_splits]
    float*       __restrict__ d_part_l,  // [B * n_q_heads, max_splits]
    int B, int n_q_heads, int n_kv_heads,
    int pos_offset, int cache_cap, int sliding_window, bool is_sliding,
    float attn_scale, float k_scale, float v_scale,
    int num_splits, int max_splits,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_selected_blocks = nullptr,
    const int32_t* __restrict__ d_num_selected    = nullptr,
    int max_blocks = 0,
    const int32_t* __restrict__ d_page_table = nullptr,
    void* const*   __restrict__ d_k_page_ptrs = nullptr,
    void* const*   __restrict__ d_v_page_ptrs = nullptr)
{
    static_assert(HEAD_DIM == 256 || HEAD_DIM == 512, "HEAD_DIM must be 256 or 512");
    static_assert(GQA_GROUP == 1 || GQA_GROUP == 2 || GQA_GROUP == 4 || GQA_GROUP == 8,
                  "GQA_GROUP must be 1, 2, 4, or 8");

    constexpr int N_WARPS     = 8;
    constexpr int T_TILE      = 8; // 8 tokens loaded cooperatively per iteration (1 token/warp)
    constexpr int WARPS_PER_Q = N_WARPS / GQA_GROUP;
    constexpr int ELEMS       = HEAD_DIM / 32; // 16 for HD=512, 8 for HD=256

    const int bkv = blockIdx.x;
    const int sp  = blockIdx.y;
    const int b   = bkv / n_kv_heads;
    const int kvh = bkv % n_kv_heads;
    if (b >= B || sp >= num_splits) return;

    const int lane    = threadIdx.x & 31;
    const int wid     = threadIdx.x >> 5; // 0..7
    const int q_local = wid % GQA_GROUP;
    const int t_group = wid / GQA_GROUP;  // 0..WARPS_PER_Q-1
    const int qh      = kvh * GQA_GROUP + q_local;
    const int bh      = b * n_q_heads + qh;

    const int p_off = (d_pos_ptr != nullptr) ? *d_pos_ptr : pos_offset;
    const int q_pos = p_off + b;

    int start_pos = 0;
    if (is_sliding && q_pos >= sliding_window) {
        start_pos = q_pos - sliding_window + 1;
    }
    const int end_pos   = q_pos; // causal inclusive
    const int total_len = end_pos - start_pos + 1;

    const bool use_sparse = (!is_sliding && d_selected_blocks != nullptr && d_num_selected != nullptr);
    const int sparse_nblk = use_sparse ? d_num_selected[bkv] : 0;
    const int work_items  = use_sparse
        ? (sparse_nblk * FlashDecodeScratch::kSparseBlockSize)
        : total_len;

    const int chunk = (work_items + num_splits - 1) / num_splits;
    const int w_beg = sp * chunk;
    int       w_end = w_beg + chunk;
    if (w_end > work_items) w_end = work_items;

    // Empty split fast-exit
    if (w_beg >= w_end) {
        if (lane == 0 && t_group == 0) {
            int64_t idx = static_cast<int64_t>(bh) * max_splits + sp;
            d_part_m[idx] = -1e30f;
            d_part_l[idx] = 0.0f;
        }
        return;
    }

    // Load Q for this warp's Q head into registers (pre-scaled by attn_scale * k_scale)
    const float* q_ptr = q + static_cast<int64_t>(bh) * HEAD_DIM;
    const float  q_sc  = FP8_KV ? (attn_scale * k_scale) : attn_scale;

    float q_r[ELEMS];
    float acc_r[ELEMS];
    if constexpr (HEAD_DIM == 512 && !FP8_KV) {
        // Coalesced 16B layout for BF16 HD=512: lane owns [lane*8..lane*8+7] and [256+lane*8..256+lane*8+7]
        const float4* q4 = reinterpret_cast<const float4*>(q_ptr);
        float4 a0 = q4[lane * 2 + 0];
        float4 a1 = q4[lane * 2 + 1];
        float4 b0 = q4[64 + lane * 2 + 0];
        float4 b1 = q4[64 + lane * 2 + 1];
        q_r[ 0] = a0.x * q_sc; q_r[ 1] = a0.y * q_sc; q_r[ 2] = a0.z * q_sc; q_r[ 3] = a0.w * q_sc;
        q_r[ 4] = a1.x * q_sc; q_r[ 5] = a1.y * q_sc; q_r[ 6] = a1.z * q_sc; q_r[ 7] = a1.w * q_sc;
        q_r[ 8] = b0.x * q_sc; q_r[ 9] = b0.y * q_sc; q_r[10] = b0.z * q_sc; q_r[11] = b0.w * q_sc;
        q_r[12] = b1.x * q_sc; q_r[13] = b1.y * q_sc; q_r[14] = b1.z * q_sc; q_r[15] = b1.w * q_sc;
    } else if constexpr (HEAD_DIM == 512 && FP8_KV) {
        // Coalesced 16B layout for FP8 HD=512: lane owns [lane*16..lane*16+15]
        const float4* q4 = reinterpret_cast<const float4*>(q_ptr + lane * 16);
        float4 a0 = q4[0], a1 = q4[1], a2 = q4[2], a3 = q4[3];
        q_r[ 0] = a0.x * q_sc; q_r[ 1] = a0.y * q_sc; q_r[ 2] = a0.z * q_sc; q_r[ 3] = a0.w * q_sc;
        q_r[ 4] = a1.x * q_sc; q_r[ 5] = a1.y * q_sc; q_r[ 6] = a1.z * q_sc; q_r[ 7] = a1.w * q_sc;
        q_r[ 8] = a2.x * q_sc; q_r[ 9] = a2.y * q_sc; q_r[10] = a2.z * q_sc; q_r[11] = a2.w * q_sc;
        q_r[12] = a3.x * q_sc; q_r[13] = a3.y * q_sc; q_r[14] = a3.z * q_sc; q_r[15] = a3.w * q_sc;
    } else {
        // HD=256 (both FP8 and BF16): lane owns [lane*8..lane*8+7]
        const float4* q4 = reinterpret_cast<const float4*>(q_ptr + lane * 8);
        float4 a0 = q4[0], a1 = q4[1];
        q_r[0] = a0.x * q_sc; q_r[1] = a0.y * q_sc; q_r[2] = a0.z * q_sc; q_r[3] = a0.w * q_sc;
        q_r[4] = a1.x * q_sc; q_r[5] = a1.y * q_sc; q_r[6] = a1.z * q_sc; q_r[7] = a1.w * q_sc;
    }
    #pragma unroll
    for (int i = 0; i < ELEMS; ++i) acc_r[i] = 0.0f;

    // Bank-conflict-free shared memory for T_TILE=8 KV tokens:
    //   HD=512: 4 arrays of [8][32] uint4 = 16 KB (FP16 for FP8_KV, BF16 for BF16_KV)
    //   HD=256: 2 arrays of [8][32] uint4 =  8 KB
    constexpr int NUM_U4_PER_VEC = HEAD_DIM / 256; // 2 for HD=512, 1 for HD=256
    __shared__ uint4 s_k[NUM_U4_PER_VEC][T_TILE][32];
    __shared__ uint4 s_v[NUM_U4_PER_VEC][T_TILE][32];
    __shared__ uint8_t s_valid[T_TILE];

    const bool use_paged      = (!is_sliding && d_page_table != nullptr && d_k_page_ptrs != nullptr);
    const int64_t kv_stride   = static_cast<int64_t>(n_kv_heads) * HEAD_DIM;
    const int64_t kv_head_off = static_cast<int64_t>(kvh) * HEAD_DIM;
    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_cache);
    const uint8_t*       v_u8   = static_cast<const uint8_t*>(v_cache);
    const __nv_bfloat16* k_bf16 = static_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* v_bf16 = static_cast<const __nv_bfloat16*>(v_cache);
    const int32_t*       sel_blks = use_sparse
        ? (d_selected_blocks + static_cast<int64_t>(bkv) * max_blocks)
        : nullptr;

    float m_i = -1e30f;
    float l_i = 0.0f;

    // Main tiled KV streaming loop
    for (int w_base = w_beg; w_base < w_end; w_base += T_TILE) {
        const int tile_len = min(T_TILE, w_end - w_base);
        const int w_idx    = w_base + wid;

        // 1) Cooperative coalesced global load: warp `wid` loads token `w_base + wid`
        if (wid < tile_len) {
            int t;
            bool ok = true;
            if (use_sparse) {
                int blk_i = w_idx / FlashDecodeScratch::kSparseBlockSize;
                int off_i = w_idx % FlashDecodeScratch::kSparseBlockSize;
                t = sel_blks[blk_i] * FlashDecodeScratch::kSparseBlockSize + off_i;
                ok = (t <= end_pos);
            } else {
                t = start_pos + w_idx;
            }

            const uint8_t*       tk_u8   = k_u8;
            const uint8_t*       tv_u8   = v_u8;
            const __nv_bfloat16* tk_bf16 = k_bf16;
            const __nv_bfloat16* tv_bf16 = v_bf16;
            int slot = 0;
            if (ok) {
                if (use_paged) {
                    int32_t phys_pg = d_page_table[t >> kGemma4KvPageShift];
                    if (phys_pg < 0) {
                        ok = false;
                    } else {
                        const void* kp = d_k_page_ptrs[phys_pg];
                        const void* vp = (d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : kp;
                        tk_u8   = static_cast<const uint8_t*>(kp);
                        tv_u8   = static_cast<const uint8_t*>(vp);
                        tk_bf16 = static_cast<const __nv_bfloat16*>(kp);
                        tv_bf16 = static_cast<const __nv_bfloat16*>(vp);
                        slot = t & kGemma4KvPageMask;
                    }
                } else {
                    slot = is_sliding ? (t % cache_cap) : t;
                }
            }
            if (lane == 0) s_valid[wid] = ok ? 1 : 0;

            if (ok) {
                const int64_t row_off = static_cast<int64_t>(slot) * kv_stride + kv_head_off;

                if constexpr (FP8_KV) {
                    if constexpr (HEAD_DIM == 512) {
                        uint4 k_raw = __ldg(reinterpret_cast<const uint4*>(tk_u8 + row_off + lane * 16));
                        uint4 v_raw = __ldg(reinterpret_cast<const uint4*>(tv_u8 + row_off + lane * 16));
                        uint4 kh0, kh1, vh0, vh1;
                        flash_decode_detail::fp8_u4_to_half8x2(k_raw, kh0, kh1);
                        flash_decode_detail::fp8_u4_to_half8x2(v_raw, vh0, vh1);
                        s_k[0][wid][lane] = kh0;
                        s_k[1][wid][lane] = kh1;
                        s_v[0][wid][lane] = vh0;
                        s_v[1][wid][lane] = vh1;
                    } else {
                        uint2 k_raw = __ldg(reinterpret_cast<const uint2*>(tk_u8 + row_off + lane * 8));
                        uint2 v_raw = __ldg(reinterpret_cast<const uint2*>(tv_u8 + row_off + lane * 8));
                        s_k[0][wid][lane] = flash_decode_detail::fp8_u2_to_half8(k_raw);
                        s_v[0][wid][lane] = flash_decode_detail::fp8_u2_to_half8(v_raw);
                    }
                } else {
                    const uint4* k_u4 = reinterpret_cast<const uint4*>(tk_bf16 + row_off);
                    const uint4* v_u4 = reinterpret_cast<const uint4*>(tv_bf16 + row_off);
                    if constexpr (HEAD_DIM == 512) {
                        s_k[0][wid][lane] = __ldg(k_u4 + lane);
                        s_k[1][wid][lane] = __ldg(k_u4 + 32 + lane);
                        s_v[0][wid][lane] = __ldg(v_u4 + lane);
                        s_v[1][wid][lane] = __ldg(v_u4 + 32 + lane);
                    } else {
                        s_k[0][wid][lane] = __ldg(k_u4 + lane);
                        s_v[0][wid][lane] = __ldg(v_u4 + lane);
                    }
                }
            }
        } else if (lane == 0) {
            s_valid[wid] = 0;
        }
        __syncthreads();

        // 2) Tile-level QK dot products & max across this warp's tokens in the tile
        constexpr int TOK_PER_WARP = T_TILE / WARPS_PER_Q; // 8 for GQA=8, 2 for GQA=2
        float scores[TOK_PER_WARP];
        float m_tile = -1e30f;

        #pragma unroll
        for (int k = 0; k < TOK_PER_WARP; ++k) {
            const int ti = t_group + k * WARPS_PER_Q;
            if (ti < tile_len && s_valid[ti]) {
                float dot = 0.0f;
                if constexpr (FP8_KV) {
                    dot = flash_decode_detail::dot_half8(q_r, s_k[0][ti][lane]);
                    if constexpr (HEAD_DIM == 512) {
                        dot += flash_decode_detail::dot_half8(q_r + 8, s_k[1][ti][lane]);
                    }
                } else {
                    dot = flash_decode_detail::dot_bf16x8(q_r, s_k[0][ti][lane]);
                    if constexpr (HEAD_DIM == 512) {
                        dot += flash_decode_detail::dot_bf16x8(q_r + 8, s_k[1][ti][lane]);
                    }
                }
                dot = flash_decode_detail::warp_reduce_sum(dot);
                dot = __shfl_sync(0xffffffffu, dot, 0);
                scores[k] = dot;
                m_tile = fmaxf(m_tile, dot);
            } else {
                scores[k] = -1e30f;
            }
        }

        // 3) Rescale running accumulator ONCE per tile (8x fewer rescalings!)
        if (m_tile > -1e29f) {
            const float m_new = fmaxf(m_i, m_tile);
            const float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
            if (l_i > 0.0f) {
                #pragma unroll
                for (int i = 0; i < ELEMS; ++i) acc_r[i] *= alpha;
                l_i *= alpha;
            }
            m_i = m_new;

            // 4) Accumulate exp(score - m_new) * V for all valid tokens in tile
            #pragma unroll
            for (int k = 0; k < TOK_PER_WARP; ++k) {
                const int ti = t_group + k * WARPS_PER_Q;
                if (ti < tile_len && s_valid[ti]) {
                    const float p = __expf(scores[k] - m_new);
                    l_i += p;
                    if constexpr (FP8_KV) {
                        flash_decode_detail::fma_half8(acc_r, p, s_v[0][ti][lane]);
                        if constexpr (HEAD_DIM == 512) {
                            flash_decode_detail::fma_half8(acc_r + 8, p, s_v[1][ti][lane]);
                        }
                    } else {
                        flash_decode_detail::fma_bf16x8(acc_r, p, s_v[0][ti][lane]);
                        if constexpr (HEAD_DIM == 512) {
                            flash_decode_detail::fma_bf16x8(acc_r + 8, p, s_v[1][ti][lane]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Apply v_scale ONCE at the end of Phase 1 (saves 250K multiplies per split!)
    if constexpr (FP8_KV) {
        if (v_scale != 1.0f) {
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) acc_r[i] *= v_scale;
        }
    }

    // Write partial (m, l, acc) to scratch
    if constexpr (WARPS_PER_Q == 1) {
        // GQA_GROUP == 8: each warp is a distinct Q head -> direct write, zero SMEM merge!
        const int64_t split_idx = static_cast<int64_t>(bh) * max_splits + sp;
        if (lane == 0) {
            d_part_m[split_idx] = m_i;
            d_part_l[split_idx] = l_i;
        }
        float* dst = d_part_o + split_idx * HEAD_DIM;
        if constexpr (HEAD_DIM == 512 && !FP8_KV) {
            float4* dst4 = reinterpret_cast<float4*>(dst);
            dst4[lane * 2 + 0]      = make_float4(acc_r[ 0], acc_r[ 1], acc_r[ 2], acc_r[ 3]);
            dst4[lane * 2 + 1]      = make_float4(acc_r[ 4], acc_r[ 5], acc_r[ 6], acc_r[ 7]);
            dst4[64 + lane * 2 + 0] = make_float4(acc_r[ 8], acc_r[ 9], acc_r[10], acc_r[11]);
            dst4[64 + lane * 2 + 1] = make_float4(acc_r[12], acc_r[13], acc_r[14], acc_r[15]);
        } else if constexpr (HEAD_DIM == 512 && FP8_KV) {
            float4* dst4 = reinterpret_cast<float4*>(dst + lane * 16);
            dst4[0] = make_float4(acc_r[ 0], acc_r[ 1], acc_r[ 2], acc_r[ 3]);
            dst4[1] = make_float4(acc_r[ 4], acc_r[ 5], acc_r[ 6], acc_r[ 7]);
            dst4[2] = make_float4(acc_r[ 8], acc_r[ 9], acc_r[10], acc_r[11]);
            dst4[3] = make_float4(acc_r[12], acc_r[13], acc_r[14], acc_r[15]);
        } else {
            float4* dst4 = reinterpret_cast<float4*>(dst + lane * 8);
            dst4[0] = make_float4(acc_r[0], acc_r[1], acc_r[2], acc_r[3]);
            dst4[1] = make_float4(acc_r[4], acc_r[5], acc_r[6], acc_r[7]);
        }
    } else {
        // WARPS_PER_Q > 1 (e.g. GQA_GROUP=2 for sliding HD=256): merge WARPS_PER_Q warps per Q head
        __shared__ float s_m[N_WARPS];
        __shared__ float s_l[N_WARPS];
        // Reuse s_k / s_v memory via float pointer? Safer to use explicit small reduction buffer:
        // For HD=256, 8 * 256 * 4 = 8 KB; for HD=512, 8 * 512 * 4 = 16 KB.
        __shared__ float s_acc[N_WARPS][HEAD_DIM];

        if (lane == 0) {
            s_m[wid] = m_i;
            s_l[wid] = l_i;
        }
        if constexpr (HEAD_DIM == 512 && !FP8_KV) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_acc[wid][lane * 8 + i]       = acc_r[i];
                s_acc[wid][256 + lane * 8 + i] = acc_r[8 + i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                s_acc[wid][lane * ELEMS + i] = acc_r[i];
            }
        }
        __syncthreads();

        if (t_group == 0) {
            float m_g = -1e30f;
            #pragma unroll
            for (int tg = 0; tg < WARPS_PER_Q; ++tg) {
                int w = tg * GQA_GROUP + q_local;
                if (s_l[w] > 0.0f) m_g = fmaxf(m_g, s_m[w]);
            }
            float l_g = 0.0f;
            float sc_w[WARPS_PER_Q];
            #pragma unroll
            for (int tg = 0; tg < WARPS_PER_Q; ++tg) {
                int w = tg * GQA_GROUP + q_local;
                float sc = (s_l[w] > 0.0f) ? expf(s_m[w] - m_g) : 0.0f;
                sc_w[tg] = sc;
                l_g += s_l[w] * sc;
            }
            const int64_t split_idx = static_cast<int64_t>(bh) * max_splits + sp;
            if (lane == 0) {
                d_part_m[split_idx] = m_g;
                d_part_l[split_idx] = l_g;
            }
            float* dst = d_part_o + split_idx * HEAD_DIM;
            #pragma unroll
            for (int i = 0; i < ELEMS; ++i) {
                int d = lane * ELEMS + i;
                float sum = 0.0f;
                #pragma unroll
                for (int tg = 0; tg < WARPS_PER_Q; ++tg) {
                    int w = tg * GQA_GROUP + q_local;
                    sum = fmaf(s_acc[w][d], sc_w[tg], sum);
                }
                dst[d] = sum;
            }
        }
    }
}

// ============================================================================
// Phase 2: Exact Log-Sum-Exp Split Reduction Kernel
//
// Combines `num_splits` partial outputs into `out [B * n_q_heads, HEAD_DIM]`.
// Grid  : B * n_q_heads
// Block : 256 threads
// ============================================================================

template <int HEAD_DIM>
__global__ void gemma4_flash_decode_phase2_kernel(
    const float* __restrict__ d_part_o, // [total_bh, max_splits, HEAD_DIM]
    const float* __restrict__ d_part_m, // [total_bh, max_splits]
    const float* __restrict__ d_part_l, // [total_bh, max_splits]
    float*       __restrict__ out,      // [total_bh, HEAD_DIM]
    int total_bh, int num_splits, int max_splits)
{
    const int bh = blockIdx.x;
    if (bh >= total_bh) return;

    const float* m_ptr = d_part_m + static_cast<int64_t>(bh) * max_splits;
    const float* l_ptr = d_part_l + static_cast<int64_t>(bh) * max_splits;

    __shared__ float s_sc[FlashDecodeScratch::kDefaultMaxSplits];
    __shared__ float s_m_reduce[8];
    __shared__ float s_l_reduce[8];
    __shared__ float s_m_global;
    __shared__ float s_inv_l;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    // 1) Find global max m_g across splits
    float local_m = -1e30f;
    for (int s = tid; s < num_splits; s += blockDim.x) {
        if (l_ptr[s] > 0.0f) local_m = fmaxf(local_m, m_ptr[s]);
    }
    local_m = flash_decode_detail::warp_reduce_max(local_m);
    if (lane == 0) s_m_reduce[wid] = local_m;
    __syncthreads();

    if (wid == 0) {
        float mg = (lane < 8) ? s_m_reduce[lane] : -1e30f;
        mg = flash_decode_detail::warp_reduce_max(mg);
        if (lane == 0) s_m_global = mg;
    }
    __syncthreads();
    const float m_g = s_m_global;

    // 2) Compute per-split unnormalized weights exp(m[s] - m_g) and sum l_g
    float local_l = 0.0f;
    for (int s = tid; s < num_splits; s += blockDim.x) {
        float ls = l_ptr[s];
        float w  = (ls > 0.0f) ? expf(m_ptr[s] - m_g) : 0.0f;
        s_sc[s]  = w;
        local_l += ls * w;
    }
    local_l = flash_decode_detail::warp_reduce_sum(local_l);
    if (lane == 0) s_l_reduce[wid] = local_l;
    __syncthreads();

    if (wid == 0) {
        float lg = (lane < 8) ? s_l_reduce[lane] : 0.0f;
        lg = flash_decode_detail::warp_reduce_sum(lg);
        if (lane == 0) s_inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();
    const float inv_l = s_inv_l;

    // Normalize split weights in SMEM so inner loop is pure FMA
    for (int s = tid; s < num_splits; s += blockDim.x) {
        s_sc[s] *= inv_l;
    }
    __syncthreads();

    // 3) Vectorized float4 reduction across splits into final output
    constexpr int D4 = HEAD_DIM / 4; // 128 for HD=512, 64 for HD=256
    const float4* src_base = reinterpret_cast<const float4*>(
        d_part_o + static_cast<int64_t>(bh) * max_splits * HEAD_DIM);
    float4* dst4 = reinterpret_cast<float4*>(out + static_cast<int64_t>(bh) * HEAD_DIM);

    for (int d4 = tid; d4 < D4; d4 += blockDim.x) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int s = 0; s < num_splits; ++s) {
            float w = s_sc[s];
            if (w > 0.0f) {
                float4 v = src_base[static_cast<int64_t>(s) * D4 + d4];
                acc.x = fmaf(v.x, w, acc.x);
                acc.y = fmaf(v.y, w, acc.y);
                acc.z = fmaf(v.z, w, acc.z);
                acc.w = fmaf(v.w, w, acc.w);
            }
        }
        dst4[d4] = acc;
    }
}

// ============================================================================
// CUDA-Graph-Compatible Launcher
//
// Supports:
//   - HEAD_DIM = 512 (global) and HEAD_DIM = 256 (sliding)
//   - FP8_KV (use_fp8_kv = true) and BF16_KV (use_fp8_kv = false)
//   - GQA_GROUP in {1, 2, 4, 8}
//   - Device-resident position pointer `d_pos_ptr` (CUDA-graph safe)
//   - Optional sparse top-K via `sparse_topk` (-1 = read ZAKO_GEMMA4_SPARSE_TOPK,
//     0 = force exact FlashDecoding, >0 = top-K blocks + sink + recent)
// ============================================================================

inline cudaError_t launch_gemma4_flash_decode(
    const float*   q,               // [B, n_q_heads, head_dim]
    const void*    k_cache,         // [cache_cap, n_kv_heads, head_dim]
    const void*    v_cache,         // [cache_cap, n_kv_heads, head_dim]
    float*         out,             // [B, n_q_heads, head_dim]
    FlashDecodeScratch& scratch,
    int B, int n_q_heads, int n_kv_heads, int head_dim,
    int pos_offset, int cache_cap, int sliding_window, bool is_sliding,
    bool use_fp8_kv,
    float attn_scale, float k_scale, float v_scale,
    const int32_t* d_pos_ptr     = nullptr,
    cudaStream_t   stream        = nullptr,
    int num_splits_override      = 0,
    int sparse_topk              = -1,
    const int32_t* d_page_table  = nullptr,
    void* const*   d_k_page_ptrs = nullptr,
    void* const*   d_v_page_ptrs = nullptr)
{
    if (head_dim != 256 && head_dim != 512) return cudaErrorInvalidValue;
    if (n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0) return cudaErrorInvalidValue;
    const int gqa = n_q_heads / n_kv_heads;
    if (gqa != 1 && gqa != 2 && gqa != 4 && gqa != 8) return cudaErrorInvalidValue;
    if (!scratch.valid() || B > scratch.max_batch ||
        n_q_heads > scratch.max_q_heads || head_dim > scratch.max_head_dim) {
        return cudaErrorInvalidValue;
    }

    // Pick split count aligned to GB10's 48 SMs (2 kv_heads * 48 splits = 96 CTAs = exact 2 waves)
    int num_splits = num_splits_override;
    if (num_splits <= 0) {
        num_splits = is_sliding ? 8 : 48;
    }
    if (num_splits > scratch.max_splits) num_splits = scratch.max_splits;
    if (num_splits < 1) num_splits = 1;

    const int eff_sparse_topk = (sparse_topk < 0)
        ? flash_decode_detail::read_sparse_topk_env()
        : sparse_topk;
    const bool run_sparse = (!is_sliding && eff_sparse_topk > 0 &&
                             scratch.d_block_scores != nullptr &&
                             scratch.d_selected_blocks != nullptr &&
                             scratch.d_num_selected != nullptr &&
                             scratch.max_blocks > 0);

    const int total_bkv = B * n_kv_heads;
    const int total_bh  = B * n_q_heads;
    const float ks = use_fp8_kv ? k_scale : 1.0f;
    const float vs = use_fp8_kv ? v_scale : 1.0f;

    // Optional Phase 0: coarse block-max top-K selection (persistent 48 CTAs/head)
    if (run_sparse) {
        dim3 g_sc(48, total_bkv);
        int  b_sc = gqa * 32;
        #define LAUNCH_SPARSE_SCORE(HD, FP8, GQA)                                           \
            gemma4_flash_decode_sparse_score_kernel<HD, FP8, GQA><<<g_sc, b_sc, 0, stream>>>( \
                q, k_cache, scratch.d_block_scores,                                         \
                B, n_q_heads, n_kv_heads, pos_offset, scratch.max_blocks,                   \
                attn_scale, ks, d_pos_ptr, d_page_table, d_k_page_ptrs)

        if (head_dim == 512) {
            if (use_fp8_kv) {
                if      (gqa == 8) LAUNCH_SPARSE_SCORE(512, true, 8);
                else if (gqa == 4) LAUNCH_SPARSE_SCORE(512, true, 4);
                else if (gqa == 2) LAUNCH_SPARSE_SCORE(512, true, 2);
                else               LAUNCH_SPARSE_SCORE(512, true, 1);
            } else {
                if      (gqa == 8) LAUNCH_SPARSE_SCORE(512, false, 8);
                else if (gqa == 4) LAUNCH_SPARSE_SCORE(512, false, 4);
                else if (gqa == 2) LAUNCH_SPARSE_SCORE(512, false, 2);
                else               LAUNCH_SPARSE_SCORE(512, false, 1);
            }
        } else {
            if (use_fp8_kv) {
                if      (gqa == 8) LAUNCH_SPARSE_SCORE(256, true, 8);
                else if (gqa == 4) LAUNCH_SPARSE_SCORE(256, true, 4);
                else if (gqa == 2) LAUNCH_SPARSE_SCORE(256, true, 2);
                else               LAUNCH_SPARSE_SCORE(256, true, 1);
            } else {
                if      (gqa == 8) LAUNCH_SPARSE_SCORE(256, false, 8);
                else if (gqa == 4) LAUNCH_SPARSE_SCORE(256, false, 4);
                else if (gqa == 2) LAUNCH_SPARSE_SCORE(256, false, 2);
                else               LAUNCH_SPARSE_SCORE(256, false, 1);
            }
        }
        #undef LAUNCH_SPARSE_SCORE

        gemma4_flash_decode_sparse_select_kernel<<<total_bkv, 256, 0, stream>>>(
            scratch.d_block_scores, scratch.d_selected_blocks, scratch.d_num_selected,
            B, n_kv_heads, pos_offset, scratch.max_blocks, eff_sparse_topk, d_pos_ptr);
    }

    const int32_t* sel_blks = run_sparse ? scratch.d_selected_blocks : nullptr;
    const int32_t* num_sel  = run_sparse ? scratch.d_num_selected    : nullptr;

    dim3 g_p1(total_bkv, num_splits);

    #define LAUNCH_FD_P1(HD, FP8, GQA)                                                      \
        gemma4_flash_decode_phase1_kernel<HD, FP8, GQA><<<g_p1, 256, 0, stream>>>(          \
            q, k_cache, v_cache,                                                            \
            scratch.d_part_o, scratch.d_part_m, scratch.d_part_l,                           \
            B, n_q_heads, n_kv_heads,                                                       \
            pos_offset, cache_cap, sliding_window, is_sliding,                              \
            attn_scale, ks, vs,                                                             \
            num_splits, scratch.max_splits,                                                 \
            d_pos_ptr, sel_blks, num_sel, scratch.max_blocks,                               \
            d_page_table, d_k_page_ptrs, d_v_page_ptrs)

    if (head_dim == 512) {
        if (use_fp8_kv) {
            if      (gqa == 8) LAUNCH_FD_P1(512, true, 8);
            else if (gqa == 4) LAUNCH_FD_P1(512, true, 4);
            else if (gqa == 2) LAUNCH_FD_P1(512, true, 2);
            else               LAUNCH_FD_P1(512, true, 1);
        } else {
            if      (gqa == 8) LAUNCH_FD_P1(512, false, 8);
            else if (gqa == 4) LAUNCH_FD_P1(512, false, 4);
            else if (gqa == 2) LAUNCH_FD_P1(512, false, 2);
            else               LAUNCH_FD_P1(512, false, 1);
        }
        gemma4_flash_decode_phase2_kernel<512><<<total_bh, 256, 0, stream>>>(
            scratch.d_part_o, scratch.d_part_m, scratch.d_part_l,
            out, total_bh, num_splits, scratch.max_splits);
    } else {
        if (use_fp8_kv) {
            if      (gqa == 8) LAUNCH_FD_P1(256, true, 8);
            else if (gqa == 4) LAUNCH_FD_P1(256, true, 4);
            else if (gqa == 2) LAUNCH_FD_P1(256, true, 2);
            else               LAUNCH_FD_P1(256, true, 1);
        } else {
            if      (gqa == 8) LAUNCH_FD_P1(256, false, 8);
            else if (gqa == 4) LAUNCH_FD_P1(256, false, 4);
            else if (gqa == 2) LAUNCH_FD_P1(256, false, 2);
            else               LAUNCH_FD_P1(256, false, 1);
        }
        gemma4_flash_decode_phase2_kernel<256><<<total_bh, 256, 0, stream>>>(
            scratch.d_part_o, scratch.d_part_m, scratch.d_part_l,
            out, total_bh, num_splits, scratch.max_splits);
    }
    #undef LAUNCH_FD_P1

    return cudaGetLastError();
}

} // namespace gemma4
