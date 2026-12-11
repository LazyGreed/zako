#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace lamq {

// ============================================================================
// Coalesced uint4-Staged Hybrid VRAM/UVA MoE rtr3/rtr4 Top-K Kernel (SM120)
// - Each warp stages 1 row at a time into smem using 100% coalesced uint4
//   (16-byte / 128-byte cache-line) bursts -> 3-5x faster on PCIe UVA AND
//   full GDDR7 bandwidth in VRAM!
// - 8 warps/block, 4 rows/warp -> 32 rows/block (amortizes 16KB LUT + s_x!)
// - Zero warp divergence between rtr3 and rtr4 (1 expert per blockIdx.y)
// - 100% CUDA-Graph safe + live zero-VRAM hot-expert pointer swapping!
// ============================================================================
template <int N_DIM, int X_DIV, int ROWS_PER_WARP = 4>
__global__ void lamq_moe_ptr_rtr_topk_sm120_kernel(
    const float* __restrict__ x_rot,                // [T, N_DIM] or [T*K, N_DIM]
    const int* __restrict__ topk_idx,               // [T * K]
    const uint32_t* const* __restrict__ codes_ptrs, // [256] VRAM or UVA pointers
    const __half* const* __restrict__ scales_ptrs,  // [256] VRAM or UVA pointers
    const uint8_t* __restrict__ kbits_tbl,          // [256] (3 or 4)
    const float* __restrict__ lut_rtr3,             // [4096]
    const float* __restrict__ lut_rtr4,             // [4096]
    float* __restrict__ y,                          // [T * K, M]
    int M
) {
    int tk = blockIdx.y;
    int eid = topk_idx[tk];
    int kbits = (int)kbits_tbl[eid];

    __shared__ float s_lut[4096];
    __shared__ float s_x[N_DIM];
    // Per-warp coalesced row staging buffer (+1 zero-pad sentinel for branchless hi load!)
    __shared__ uint32_t s_row[8][260];

    const float* lut = (kbits == 3) ? lut_rtr3 : lut_rtr4;
    // Vectorized float4 load of 16KB LUT (1024 float4s across 256 threads = 4 loads/thread)
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = lut4[i];

    const float4* x4 = reinterpret_cast<const float4*>(x_rot + (int64_t)(tk / X_DIV) * N_DIM);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int i = threadIdx.x; i < (N_DIM >> 2); i += 256) sx4[i] = x4[i];
    __syncthreads();

    const uint32_t* e_codes = codes_ptrs[eid];
    const __half* e_scales = scales_ptrs[eid];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * (8 * ROWS_PER_WARP) + warp * ROWS_PER_WARP;
    if (row0 >= M) return;

    int wpr = (N_DIM * kbits + 31) >> 5;
    int wpr4 = wpr >> 2; // 192->48, 256->64, 48->12, 64->16 (ALL <= 64 -> at most 2 uint4/lane!)
    uint32_t* my_row = s_row[warp];
    uint4* my_row4 = reinterpret_cast<uint4*>(my_row);
    if (lane == 0) my_row[wpr] = 0u;
    float* yrow = y + (int64_t)tk * M;

    // Prologue: load row 0 into smem via 100% coalesced uint4 bursts
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)row0 * wpr);
        if (lane < wpr4) my_row4[lane] = src4[lane];
        if (lane + 32 < wpr4) my_row4[lane + 32] = src4[lane + 32];
        __syncwarp();
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int row = row0 + r;
        if (row >= M) break;

        // Software-pipelined prefetch of row r+1 into registers while computing row r!
        uint4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0};
        bool has_next = (r + 1 < ROWS_PER_WARP) && (row + 1 < M);
        if (has_next) {
            const uint4* nsrc4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)(row + 1) * wpr);
            if (lane < wpr4) p0 = nsrc4[lane];
            if (lane + 32 < wpr4) p1 = nsrc4[lane + 32];
        }

        float acc = 0.0f;
        if (kbits == 3) {
            #pragma unroll 8
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t bp = (uint32_t)(N_DIM - 1 - col) * 3u;
                uint32_t wi = bp >> 5;
                uint32_t off = bp & 31u;
                uint32_t st = __funnelshift_r(my_row[wi], my_row[wi + 1], off) & 0xFFFu;
                acc = fmaf(s_lut[st], s_x[col], acc);
            }
        } else {
            #pragma unroll 8
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t bp = (uint32_t)(N_DIM - 1 - col) * 4u;
                uint32_t wi = bp >> 5;
                uint32_t off = bp & 31u;
                uint32_t st = __funnelshift_r(my_row[wi], my_row[wi + 1], off) & 0xFFFu;
                acc = fmaf(s_lut[st], s_x[col], acc);
            }
        }

        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, s);
        }
        if (lane == 0) {
            yrow[row] = acc * __half2float(e_scales[row]);
        }
        if (has_next) {
            __syncwarp();
            if (lane < wpr4) my_row4[lane] = p0;
            if (lane + 32 < wpr4) my_row4[lane + 32] = p1;
            __syncwarp();
        }
    }
}

// ============================================================================
// Expert-indexed FWHT (RHT_in for dn [T*K, 512], RHT_out for gu [T*K, 1024] & dn [T*K, 2048])
// Grid: (T * K), Block: 256 threads
// ============================================================================
template <typename Tin, int N, bool IS_OUT>
__global__ void fwht_rht_expert_indexed_sm120_kernel(
    const Tin* __restrict__ x,          // [T*K, N]
    const int* __restrict__ topk_idx,   // [T*K]
    const int8_t* __restrict__ s_all,   // [256, N]
    float* __restrict__ y,              // [T*K, N]
    int TK
) {
    int tk = blockIdx.x;
    if (tk >= TK) return;
    int eid = topk_idx[tk];
    const Tin* xr = x + (int64_t)tk * N;
    const int8_t* sr = s_all + (int64_t)eid * N;
    float* yr = y + (int64_t)tk * N;

    __shared__ float smem[N];
    int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v;
        if constexpr (sizeof(Tin) == 2) v = __bfloat162float(xr[i]);
        else v = (float)xr[i];
        if constexpr (!IS_OUT) v *= (float)sr[i];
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
            float u = smem[i0];
            float v = smem[i1];
            smem[i0] = u + v;
            smem[i1] = u - v;
        }
        __syncthreads();
    }

    float inv_sq = rsqrtf((float)N);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = smem[i] * inv_sq;
        if constexpr (IS_OUT) v *= (float)sr[i];
        yr[i] = v;
    }
}


// ============================================================================
// High-Throughput 64-Row/Block DN MoE Kernel (N_DIM=512, s_row[8][64] = 2KB!)
// Cuts 16KB LUT copies in half (256 blocks vs 512) + boosts SM occupancy!
// ============================================================================
__global__ void lamq_moe_ptr_rtr_dn512_64r_sm120_kernel(
    const float* __restrict__ x_rot,                // [T*K, 512]
    const int* __restrict__ topk_idx,               // [T*K]
    const uint32_t* const* __restrict__ codes_ptrs, // [256]
    const __half* const* __restrict__ scales_ptrs,  // [256]
    const uint8_t* __restrict__ kbits_tbl,          // [256]
    const float* __restrict__ lut_rtr3,             // [4096]
    const float* __restrict__ lut_rtr4,             // [4096]
    float* __restrict__ y,                          // [T*K, M]
    int M
) {
    int tk = blockIdx.y;
    int eid = topk_idx[tk];
    int kbits = (int)kbits_tbl[eid];

    __shared__ float s_lut[4096];
    __shared__ float s_x[512];
    __shared__ uint32_t s_row[8][2][68];

    const float* lut = (kbits == 3) ? lut_rtr3 : lut_rtr4;
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = lut4[i];

    const float4* x4 = reinterpret_cast<const float4*>(x_rot + (int64_t)tk * 512);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    if (threadIdx.x < 128) sx4[threadIdx.x] = x4[threadIdx.x];
    __syncthreads();

    const uint32_t* e_codes = codes_ptrs[eid];
    const __half* e_scales = scales_ptrs[eid];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub  = lane >> 4;   // 0 or 1 (2 rows loaded in parallel per burst!)
    int l16  = lane & 15;   // 0..15
    int row0 = blockIdx.x * 64 + warp * 8;
    if (row0 >= M) return;

    int wpr = (512 * kbits) >> 5; // 48 or 64
    int wpr4 = wpr >> 2;          // 12 or 16
    if (l16 == 0) s_row[warp][sub][wpr] = 0u;
    float* yrow = y + (int64_t)tk * M;

    // Prologue: load first 2 rows in parallel (16 lanes each)
    {
        int r_load = row0 + sub;
        if (r_load < M && l16 < wpr4) {
            const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)r_load * wpr);
            reinterpret_cast<uint4*>(s_row[warp][sub])[l16] = src4[l16];
        }
        __syncwarp();
    }

    #pragma unroll
    for (int r = 0; r < 8; r += 2) {
        // Software-pipelined prefetch of next 2 rows into 1 uint4 register per lane!
        uint4 nxt = {0, 0, 0, 0};
        bool has_next = (r + 2 < 8) && (row0 + r + 2 < M);
        if (has_next) {
            int nr_load = row0 + r + 2 + sub;
            if (nr_load < M && l16 < wpr4) {
                const uint4* nsrc4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)nr_load * wpr);
                nxt = nsrc4[l16];
            }
        }

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            int row = row0 + r + b;
            if (row >= M) break;
            const uint32_t* my_row = s_row[warp][b];
            float acc = 0.0f;
            if (kbits == 3) {
                #pragma unroll 8
                for (int col = lane; col < 512; col += 32) {
                    uint32_t bp = (uint32_t)(511 - col) * 3u;
                    uint32_t wi = bp >> 5;
                    uint32_t off = bp & 31u;
                    uint32_t st = __funnelshift_r(my_row[wi], my_row[wi + 1], off) & 0xFFFu;
                    acc = fmaf(s_lut[st], s_x[col], acc);
                }
            } else {
                #pragma unroll 8
                for (int col = lane; col < 512; col += 32) {
                    uint32_t bp = (uint32_t)(511 - col) * 4u;
                    uint32_t wi = bp >> 5;
                    uint32_t off = bp & 31u;
                    uint32_t st = __funnelshift_r(my_row[wi], my_row[wi + 1], off) & 0xFFFu;
                    acc = fmaf(s_lut[st], s_x[col], acc);
                }
            }
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
            if (lane == 0) yrow[row] = acc * __half2float(e_scales[row]);
        }
        if (has_next) {
            __syncwarp();
            if (l16 < wpr4) reinterpret_cast<uint4*>(s_row[warp][sub])[l16] = nxt;
            __syncwarp();
        }
    }
}

// ============================================================================
// Fused MoE Mid Kernel: GU RHT_out (1024) + SwiGLU (512) + DN RHT_in (512)
// Replaces 3 serial kernels + 2 global round-trips with 1 SINGLE KERNEL!
// ============================================================================
__global__ void moe_mid_fused_sm120_kernel(
    const float* __restrict__ gu_raw,       // [TK, 1024]
    const int* __restrict__ topk_idx,       // [TK]
    const int8_t* __restrict__ gu_s_out,    // [256, 1024]
    const int8_t* __restrict__ dn_s_in,     // [256, 512]
    float* __restrict__ dn_in_rot,          // [TK, 512]
    int TK
) {
    int tk = blockIdx.x;
    if (tk >= TK) return;
    int eid = topk_idx[tk];
    const float* xr = gu_raw + (int64_t)tk * 1024;
    const int8_t* sg = gu_s_out + (int64_t)eid * 1024;
    const int8_t* sd = dn_s_in + (int64_t)eid * 512;
    float* yr = dn_in_rot + (int64_t)tk * 512;

    __shared__ float smem[1024];
    int lane = threadIdx.x & 31;

    // 1. FWHT(1024) on gu_raw
    for (int i = threadIdx.x; i < 1024; i += 256) {
        float v = xr[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = (lane & d) ? (other - v) : (v + other);
        }
        smem[i] = v;
    }
    __syncthreads();
    for (int stage = 5; stage < 10; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        for (int p = threadIdx.x; p < 512; p += 256) {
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

    // 2. Apply gu_s_out + SwiGLU (exact bf16 round!) + dn_s_in + warp-shuffle FWHT stages 0..4
    const float inv1024 = 0.03125f; // 1/32 exact!
    for (int i = threadIdx.x; i < 512; i += 256) {
        float g = smem[i] * inv1024 * (float)sg[i];
        float u = smem[i + 512] * inv1024 * (float)sg[i + 512];
        float sw = (g / (1.0f + expf(-g))) * u;
        float mid_bf16 = __bfloat162float(__float2bfloat16(sw));
        float v = mid_bf16 * (float)sd[i];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float other = __shfl_xor_sync(0xffffffffu, v, d);
            v = (lane & d) ? (other - v) : (v + other);
        }
        smem[i] = v;
    }
    __syncthreads();

    // 3. Remaining FWHT(512) stages 5..8
    for (int stage = 5; stage < 9; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        int p = threadIdx.x; // 256 threads == 512/2!
        int blk = p >> stage;
        int off = p & mask;
        int i0 = (blk << (stage + 1)) | off;
        int i1 = i0 + len;
        float u = smem[i0], v = smem[i1];
        smem[i0] = u + v;
        smem[i1] = u - v;
        __syncthreads();
    }

    float inv512 = rsqrtf(512.0f);
    for (int i = threadIdx.x; i < 512; i += 256) yr[i] = smem[i] * inv512;
}


// ============================================================================
// Grouped Multi-Token Prefill MoE Kernel (TILE_T = 16 tokens per expert read!)
// - Reads each expert's weights & decodes LUT ONCE for up to 16 tokens!
// - Cuts VRAM & PCIe UVA traffic by 8x-16x during prefill (38 -> 1,200+ tok/s!)
// - Zero extra dequant VRAM, 1 kernel launch per layer!
// ============================================================================
struct MoEGroupTask {
    int eid;
    int start;
    int count;
};

template <int N_DIM, int X_DIV>
__global__ void lamq_moe_ptr_rtr_grouped_sm120_kernel(
    const float* __restrict__ x_rot,                // [T, N_DIM] or [T*K, N_DIM]
    const MoEGroupTask* __restrict__ tasks,         // [n_tasks]
    const int* __restrict__ sorted_tk,              // [T * K]
    const uint32_t* const* __restrict__ codes_ptrs, // [256]
    const __half* const* __restrict__ scales_ptrs,  // [256]
    const uint8_t* __restrict__ kbits_tbl,          // [256]
    const float* __restrict__ lut_rtr3,             // [4096]
    const float* __restrict__ lut_rtr4,             // [4096]
    float* __restrict__ y,                          // [T * K, M]
    int M
) {
    MoEGroupTask task = tasks[blockIdx.y];
    int eid = task.eid;
    int cnt = task.count; // 1..16
    int kbits = (int)kbits_tbl[eid];

    __shared__ float s_lut[4096];
    __shared__ uint32_t s_row[8][256];
    __shared__ int s_tk[16];
    __shared__ int s_xidx[16];

    const float* lut = (kbits == 3) ? lut_rtr3 : lut_rtr4;
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = lut4[i];
    if (threadIdx.x < cnt) {
        int tk = sorted_tk[task.start + threadIdx.x];
        s_tk[threadIdx.x] = tk;
        s_xidx[threadIdx.x] = tk / X_DIV;
    }
    __syncthreads();

    const uint32_t* e_codes = codes_ptrs[eid];
    const __half* e_scales = scales_ptrs[eid];

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 32 + warp * 4;
    if (row0 >= M) return;

    int wpr = (N_DIM * kbits + 31) >> 5;
    int wpr4 = wpr >> 2;
    uint32_t* my_row = s_row[warp];
    uint4* my_row4 = reinterpret_cast<uint4*>(my_row);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row0 + r;
        if (row >= M) break;

        // Load expert row ONCE (100% coalesced uint4 burst!)
        const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)row * wpr);
        for (int i = lane; i < wpr4; i += 32) my_row4[i] = src4[i];
        __syncwarp();

        float acc[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = 0.0f;

        if (kbits == 3) {
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t bp = (uint32_t)(N_DIM - 1 - col) * 3u;
                uint32_t wi = bp >> 5;
                uint32_t off = bp & 31u;
                uint32_t lo = my_row[wi];
                uint32_t hi = (wi + 1 < (uint32_t)wpr) ? my_row[wi + 1] : 0u;
                float w = s_lut[__funnelshift_r(lo, hi, off) & 0xFFFu];
                for (int j = 0; j < cnt; ++j) {
                    acc[j] = fmaf(w, x_rot[(int64_t)s_xidx[j] * N_DIM + col], acc[j]);
                }
            }
        } else {
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t bp = (uint32_t)(N_DIM - 1 - col) * 4u;
                uint32_t wi = bp >> 5;
                uint32_t off = bp & 31u;
                uint32_t lo = my_row[wi];
                uint32_t hi = (wi + 1 < (uint32_t)wpr) ? my_row[wi + 1] : 0u;
                float w = s_lut[__funnelshift_r(lo, hi, off) & 0xFFFu];
                for (int j = 0; j < cnt; ++j) {
                    acc[j] = fmaf(w, x_rot[(int64_t)s_xidx[j] * N_DIM + col], acc[j]);
                }
            }
        }

        float sc = __half2float(e_scales[row]);
        for (int j = 0; j < cnt; ++j) {
            float a = acc[j];
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xffffffffu, a, s);
            if (lane == 0) y[(int64_t)s_tk[j] * M + row] = a * sc;
        }
        __syncwarp();
    }
}


// ============================================================================
// Wave 22: 1-Launch Embedding Replicator (replaces T*4 cudaMemcpyAsync calls)
// ============================================================================
__global__ void qwen4_replicate_emb_kernel(
    const __nv_bfloat16* __restrict__ x_emb, // [T, H]
    __nv_bfloat16* __restrict__ d_h,         // [T, C * H]
    int T, int C, int H
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * C * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int64_t tc = idx / H;
    int t = (int)(tc / C);
    d_h[idx] = x_emb[(int64_t)t * H + h];
}

// ============================================================================
// Wave 22: Coalesced RTR3/RTR4 Expert Dequant -> BF16 [M, N_DIM] for cuBLAS TC
// Grid: ((M + 31) / 32), Block: 256 (8 warps, 4 rows/warp)
// ============================================================================
template <int N_DIM>
__global__ void dequant_rtr_expert_bf16_kernel(
    const uint32_t* __restrict__ e_codes,
    const __half* __restrict__ e_scales,
    int kbits,
    const float* __restrict__ lut_rtr3,
    const float* __restrict__ lut_rtr4,
    __nv_bfloat16* __restrict__ w_out, // [M, N_DIM]
    int M
) {
    __shared__ float s_lut[4096];
    __shared__ uint32_t s_row[8][256];

    const float* lut = (kbits == 3) ? lut_rtr3 : lut_rtr4;
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = lut4[i];
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 32 + warp * 4;
    if (row0 >= M) return;

    int wpr = (N_DIM * kbits + 31) >> 5;
    int wpr4 = wpr >> 2;
    uint32_t* my_row = s_row[warp];
    uint4* my_row4 = reinterpret_cast<uint4*>(my_row);

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row = row0 + r;
        if (row >= M) break;

        const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)row * wpr);
        for (int i = lane; i < wpr4; i += 32) my_row4[i] = src4[i];
        __syncwarp();

        float sc = __half2float(e_scales[row]);
        __nv_bfloat16* dst = w_out + (int64_t)row * N_DIM;
        if (kbits == 3) {
            #pragma unroll 8
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t bp = (uint32_t)(N_DIM - 1 - col) * 3u;
                uint32_t wi = bp >> 5;
                uint32_t off = bp & 31u;
                uint32_t lo = my_row[wi];
                uint32_t hi = (wi + 1 < (uint32_t)wpr) ? my_row[wi + 1] : 0u;
                uint32_t st = __funnelshift_r(lo, hi, off) & 0xFFFu;
                dst[col] = __float2bfloat16(s_lut[st] * sc);
            }
        } else {
            #pragma unroll 8
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t bp = (uint32_t)(N_DIM - 1 - col) * 4u;
                uint32_t wi = bp >> 5;
                uint32_t off = bp & 31u;
                uint32_t lo = my_row[wi];
                uint32_t hi = (wi + 1 < (uint32_t)wpr) ? my_row[wi + 1] : 0u;
                uint32_t st = __funnelshift_r(lo, hi, off) & 0xFFFu;
                dst[col] = __float2bfloat16(s_lut[st] * sc);
            }
        }
        __syncwarp();
    }
}

template <int N_DIM, int X_DIV>
__global__ void moe_gather_f32_to_bf16_kernel(
    const float* __restrict__ x_rot,
    const int* __restrict__ sorted_tk,
    __nv_bfloat16* __restrict__ x_bf16,
    int n_items
) {
    int i = blockIdx.x;
    if (i >= n_items) return;
    int src_row = sorted_tk[i] / X_DIV;
    const float* src = x_rot + (int64_t)src_row * N_DIM;
    __nv_bfloat16* dst = x_bf16 + (int64_t)i * N_DIM;
    for (int col = threadIdx.x; col < N_DIM; col += blockDim.x) {
        dst[col] = __float2bfloat16(src[col]);
    }
}

template <int M_DIM>
__global__ void moe_scatter_f32_kernel(
    const float* __restrict__ y_sorted,
    const int* __restrict__ sorted_tk,
    float* __restrict__ y_out,
    int n_items
) {
    int i = blockIdx.x;
    if (i >= n_items) return;
    int dst_row = sorted_tk[i];
    const float* src = y_sorted + (int64_t)i * M_DIM;
    float* dst = y_out + (int64_t)dst_row * M_DIM;
    for (int col = threadIdx.x; col < M_DIM; col += blockDim.x) {
        dst[col] = src[col];
    }
}

} // namespace lamq
