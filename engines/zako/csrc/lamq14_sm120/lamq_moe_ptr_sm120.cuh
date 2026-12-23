#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

namespace lamq {

#ifndef LAMQ_PACK_BF16X2_DEFINED
#define LAMQ_PACK_BF16X2_DEFINED
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    union { __nv_bfloat162 b2; uint32_t u; } cvt;
    cvt.b2 = __floats2bfloat162_rn(a, b);
    return cvt.u;
}
#endif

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
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = __ldg(&lut4[i]);

    const float4* x4 = reinterpret_cast<const float4*>(x_rot + (int64_t)(tk / X_DIV) * N_DIM);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    for (int i = threadIdx.x; i < (N_DIM >> 2); i += 256) sx4[i] = __ldg(&x4[i]);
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

    // Wave 5 + Wave 16F: loop-invariant bit offset, word index step, and single-word fast path (off0 <= 20 skips ~70% of my_row[wi+1] LDS!)
    const uint32_t bp0 = (uint32_t)(N_DIM - 1 - lane) * (uint32_t)kbits;
    const uint32_t wi0 = bp0 >> 5;
    const uint32_t off0 = bp0 & 31u;
    const bool need_hi = (off0 > 20u);
    const uint32_t wi_step = (uint32_t)kbits;

    // Prologue: load row 0 into smem via 100% coalesced __ldg uint4 bursts
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)row0 * wpr);
        if (lane < wpr4) my_row4[lane] = __ldg(&src4[lane]);
        if (lane + 32 < wpr4) my_row4[lane + 32] = __ldg(&src4[lane + 32]);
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
            if (lane < wpr4) p0 = __ldg(&nsrc4[lane]);
            if (lane + 32 < wpr4) p1 = __ldg(&nsrc4[lane + 32]);
        }

        float acc = 0.0f;
        uint32_t wi = wi0;
        #pragma unroll 8
        for (int col = lane; col < N_DIM; col += 32) {
            uint32_t lo = my_row[wi];
            uint32_t st = (need_hi ? __funnelshift_r(lo, my_row[wi + 1], off0) : (lo >> off0)) & 0xFFFu;
            acc = fmaf(s_lut[st], s_x[col], acc);
            wi -= wi_step;
        }

        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, s);
        }
        if (lane == 0) {
            yrow[row] = acc * __half2float(__ldg(&e_scales[row]));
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
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = __ldg(&lut4[i]);

    const float4* x4 = reinterpret_cast<const float4*>(x_rot + (int64_t)tk * 512);
    float4* sx4 = reinterpret_cast<float4*>(s_x);
    if (threadIdx.x < 128) sx4[threadIdx.x] = __ldg(&x4[threadIdx.x]);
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

    // Wave 5 + Wave 16F: loop-invariant bit offset, word index step, and single-word fast path (off0 <= 20 skips ~70% of my_row[wi+1] LDS!)
    const uint32_t bp0 = (uint32_t)(511 - lane) * (uint32_t)kbits;
    const uint32_t wi0 = bp0 >> 5;
    const uint32_t off0 = bp0 & 31u;
    const bool need_hi = (off0 > 20u);
    const uint32_t wi_step = (uint32_t)kbits;

    // Prologue: load first 2 rows in parallel (16 lanes each) via __ldg
    {
        int r_load = row0 + sub;
        if (r_load < M && l16 < wpr4) {
            const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)r_load * wpr);
            reinterpret_cast<uint4*>(s_row[warp][sub])[l16] = __ldg(&src4[l16]);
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
                nxt = __ldg(&nsrc4[l16]);
            }
        }

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            int row = row0 + r + b;
            if (row >= M) break;
            const uint32_t* my_row = s_row[warp][b];
            float acc = 0.0f;
            uint32_t wi = wi0;
            #pragma unroll 8
            for (int col = lane; col < 512; col += 32) {
                uint32_t lo = my_row[wi];
                uint32_t st = (need_hi ? __funnelshift_r(lo, my_row[wi + 1], off0) : (lo >> off0)) & 0xFFFu;
                acc = fmaf(s_lut[st], s_x[col], acc);
                wi -= wi_step;
            }
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, s);
            if (lane == 0) yrow[row] = acc * __half2float(__ldg(&e_scales[row]));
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
// Wave 10D: Zero-scatter/zero-gather fused GU-out -> SwiGLU -> FWHT512 -> sorted BF16 DN-in!
// Eliminates moe_scatter_f32<1024> + d_moe_gu + d_moe_mid_rot + moe_gather_f32_to_bf16<512> (-15.4 GB/4K chunk)!
__global__ void moe_mid_fused_sorted_to_bf16_sm120_kernel(
    const float* __restrict__ gu_sorted,    // [n_big, 1024]
    const int* __restrict__ sorted_tk,      // [n_big]
    const int* __restrict__ topk_idx,       // [TK]
    const int8_t* __restrict__ gu_s_out,    // [256, 1024]
    const int8_t* __restrict__ dn_s_in,     // [256, 512]
    __nv_bfloat16* __restrict__ dn_in_bf16, // [n_big, 512] (sorted!)
    int n_big
) {
    int bi = blockIdx.x;
    if (bi >= n_big) return;
    int tk = sorted_tk[bi];
    int eid = topk_idx[tk];
    const float* xr = gu_sorted + (int64_t)bi * 1024;
    const int8_t* sg = gu_s_out + (int64_t)eid * 1024;
    const int8_t* sd = dn_s_in + (int64_t)eid * 512;
    __nv_bfloat16* yr = dn_in_bf16 + (int64_t)bi * 512;

    __shared__ float smem[1024];
    int lane = threadIdx.x & 31;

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

    const float inv1024 = 0.03125f;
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

    for (int stage = 5; stage < 9; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        int p = threadIdx.x;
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
    for (int i = threadIdx.x; i < 512; i += 256) yr[i] = __float2bfloat16(smem[i] * inv512);
}

// Wave 10D: Fused DN-out FWHT(2048) + s_out + scatter directly into unsorted d_moe_dn[tk]!
// Eliminates moe_scatter_f32<2048> (-20.5 GB/4K chunk)!
template <int N>
__global__ void fwht_rht_expert_scatter_sm120_kernel(
    const float* __restrict__ x_sorted, // [n_big, N]
    const int* __restrict__ sorted_tk,  // [n_big]
    const int* __restrict__ topk_idx,   // [TK]
    const int8_t* __restrict__ s_all,   // [256, N]
    float* __restrict__ y_unsorted,     // [TK, N]
    int n_big
) {
    int bi = blockIdx.x;
    if (bi >= n_big) return;
    int tk = sorted_tk[bi];
    int eid = topk_idx[tk];
    const float* xr = x_sorted + (int64_t)bi * N;
    const int8_t* sr = s_all + (int64_t)eid * N;
    float* yr = y_unsorted + (int64_t)tk * N;

    __shared__ float smem[N];
    int lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = xr[i];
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
            float u = smem[i0], v = smem[i1];
            smem[i0] = u + v;
            smem[i1] = u - v;
        }
        __syncthreads();
    }

    float inv_sq = rsqrtf((float)N);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        yr[i] = smem[i] * inv_sq * (float)sr[i];
    }
}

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
// Wave 7 (Spec Decode): 100% GPU-side MoE Task Grouper + Dynamic Grouped Kernel
// Enables 100% CUDA-graphed T=2..16 verify with ZERO host sync!
// ============================================================================
__global__ void qwen4_moe_group_gpu_sm120_kernel(
    const int* __restrict__ d_topk_idx, // [N_ITEMS] where N_ITEMS = T * K_TOP <= 256
    int n_items,
    int* __restrict__ d_exp_ids,        // [256]
    int* __restrict__ d_exp_off,        // [257]
    int* __restrict__ d_sorted_tk,      // [N_ITEMS]
    int* __restrict__ d_num_tasks       // [1]
) {
    __shared__ int s_eid[1024];
    __shared__ int s_w_cnt[8];
    __shared__ int s_w_has[8];

    int e = threadIdx.x; // 0..255
    for (int i = e; i < n_items; i += 256) s_eid[i] = d_topk_idx[i];
    __syncthreads();

    int cnt = 0;
    for (int i = 0; i < n_items; ++i) {
        if (s_eid[i] == e) ++cnt;
    }
    int has = (cnt > 0) ? 1 : 0;

    // Warp-level inclusive scan
    int lane = e & 31;
    int warp = e >> 5;
    int c_inc = cnt;
    int h_inc = has;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int c_up = __shfl_up_sync(0xffffffffu, c_inc, off);
        int h_up = __shfl_up_sync(0xffffffffu, h_inc, off);
        if (lane >= off) { c_inc += c_up; h_inc += h_up; }
    }
    if (lane == 31) {
        s_w_cnt[warp] = c_inc;
        s_w_has[warp] = h_inc;
    }
    __syncthreads();

    // Scan 8 warp totals in warp 0
    if (warp == 0 && lane < 8) {
        int wc = s_w_cnt[lane];
        int wh = s_w_has[lane];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int wc_up = __shfl_up_sync(0x000000ffu, wc, off);
            int wh_up = __shfl_up_sync(0x000000ffu, wh, off);
            if (lane >= off) { wc += wc_up; wh += wh_up; }
        }
        s_w_cnt[lane] = wc;
        s_w_has[lane] = wh;
    }
    __syncthreads();

    int w_c_base = (warp > 0) ? s_w_cnt[warp - 1] : 0;
    int w_h_base = (warp > 0) ? s_w_has[warp - 1] : 0;
    int c_exc = w_c_base + c_inc - cnt;
    int h_exc = w_h_base + h_inc - has;


    if (cnt > 0) {
        d_exp_ids[h_exc] = e;
        d_exp_off[h_exc] = c_exc;
        int pos = c_exc;
        for (int i = 0; i < n_items; ++i) {
            if (s_eid[i] == e) d_sorted_tk[pos++] = i;
        }
    }
    if (e == 255) {
        int total_tasks = h_exc + has;
        *d_num_tasks = total_tasks;
        d_exp_off[total_tasks] = n_items;
    }
}

template <int N_DIM, int X_DIV, int ROWS_PER_WARP = 4, bool SKIP_GE8 = false>
__global__ __launch_bounds__(256, 4) void lamq_moe_ptr_rtr_grouped_dyn_sm120_kernel(
    const float* __restrict__ x_rot,         // [T_x, N_DIM]
    const int* __restrict__ exp_ids,         // [num_tasks]
    const int* __restrict__ exp_off,         // [num_tasks + 1]
    const int* __restrict__ sorted_tk,       // [T * K_TOP]
    const int* __restrict__ d_num_tasks,     // [1]
    const uint32_t* const* __restrict__ codes_ptrs,
    const __half* const* __restrict__ scales_ptrs,
    const uint8_t* __restrict__ kbits_arr,
    const float* __restrict__ lut_rtr3,
    const float* __restrict__ lut_rtr4,
    float* __restrict__ y,                   // [T * K_TOP, M]
    int M
) {
    int task = blockIdx.y;
    if (task >= *d_num_tasks) return;

    constexpr int ROW_STRIDE = (N_DIM / 8) + 4;
    __shared__ float s_lut[4096];
    __shared__ uint32_t s_row[8][ROW_STRIDE];
    __shared__ int s_tk[64];
    __shared__ int s_xidx[64];

    int e = exp_ids[task];
    int start = exp_off[task];
    int end = exp_off[task + 1];
    int cnt = end - start;
    if (cnt <= 0) return;
    if constexpr (SKIP_GE8) { if (cnt >= 4) return; }
    if (cnt > 64) cnt = 64;

    int kbits = (int)kbits_arr[e];
    const float* lut = (kbits == 3) ? lut_rtr3 : lut_rtr4;
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = __ldg(&lut4[i]);
    if (threadIdx.x < cnt) {
        int tk = sorted_tk[start + threadIdx.x];
        s_tk[threadIdx.x] = tk;
        s_xidx[threadIdx.x] = tk / X_DIV;
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * (8 * ROWS_PER_WARP) + warp * ROWS_PER_WARP;
    if (row0 >= M) return;

    const uint32_t* e_codes = codes_ptrs[e];
    const __half* e_scales = scales_ptrs[e];
    int wpr = (N_DIM * kbits + 31) >> 5;
    int wpr4 = wpr >> 2; // <= 64 -> at most 2 uint4/lane
    uint32_t* my_row = s_row[warp];
    uint4* my_row4 = reinterpret_cast<uint4*>(my_row);
    if (lane == 0) my_row[wpr] = 0u;

    // Wave 5 + Wave 16B: Loop-invariant bit offset, word step, and single-word fast path (off0 <= 20 skips ~70% of my_row[wi+1] LDS!)
    const uint32_t bp0 = (uint32_t)(N_DIM - 1 - lane) * (uint32_t)kbits;
    const uint32_t wi0 = bp0 >> 5;
    const uint32_t off0 = bp0 & 31u;
    const bool need_hi = (off0 > 20u);
    const uint32_t wi_step = (uint32_t)kbits;

    // Prologue: coalesced __ldg uint4 load of row 0
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)row0 * wpr);
        if (lane < wpr4) my_row4[lane] = __ldg(&src4[lane]);
        if (lane + 32 < wpr4) my_row4[lane + 32] = __ldg(&src4[lane + 32]);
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
            if (lane < wpr4) p0 = __ldg(&nsrc4[lane]);
            if (lane + 32 < wpr4) p1 = __ldg(&nsrc4[lane + 32]);
        }

        float sc = __half2float(__ldg(&e_scales[row]));

        if (cnt == 1) {
            const float* xp0 = x_rot + (int64_t)s_xidx[0] * N_DIM;
            float a0 = 0.0f;
            uint32_t wi = wi0;
            #pragma unroll 8
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t lo = my_row[wi];
                uint32_t st = (need_hi ? __funnelshift_r(lo, my_row[wi + 1], off0) : (lo >> off0)) & 0xFFFu;
                a0 = fmaf(s_lut[st], __ldg(&xp0[col]), a0);
                wi -= wi_step;
            }
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) a0 += __shfl_down_sync(0xffffffffu, a0, s);
            if (lane == 0) y[(int64_t)s_tk[0] * M + row] = a0 * sc;
        } else if (cnt == 2) {
            const float* xp0 = x_rot + (int64_t)s_xidx[0] * N_DIM;
            const float* xp1 = x_rot + (int64_t)s_xidx[1] * N_DIM;
            float a0 = 0.0f, a1 = 0.0f;
            uint32_t wi = wi0;
            #pragma unroll 8
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t lo = my_row[wi];
                uint32_t st = (need_hi ? __funnelshift_r(lo, my_row[wi + 1], off0) : (lo >> off0)) & 0xFFFu;
                float w = s_lut[st];
                a0 = fmaf(w, __ldg(&xp0[col]), a0);
                a1 = fmaf(w, __ldg(&xp1[col]), a1);
                wi -= wi_step;
            }
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, s);
                a1 += __shfl_down_sync(0xffffffffu, a1, s);
            }
            if (lane == 0) {
                y[(int64_t)s_tk[0] * M + row] = a0 * sc;
                y[(int64_t)s_tk[1] * M + row] = a1 * sc;
            }
        } else if (cnt == 3) {
            const float* xp0 = x_rot + (int64_t)s_xidx[0] * N_DIM;
            const float* xp1 = x_rot + (int64_t)s_xidx[1] * N_DIM;
            const float* xp2 = x_rot + (int64_t)s_xidx[2] * N_DIM;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            uint32_t wi = wi0;
            #pragma unroll 8
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t lo = my_row[wi];
                uint32_t st = (need_hi ? __funnelshift_r(lo, my_row[wi + 1], off0) : (lo >> off0)) & 0xFFFu;
                float w = s_lut[st];
                a0 = fmaf(w, __ldg(&xp0[col]), a0);
                a1 = fmaf(w, __ldg(&xp1[col]), a1);
                a2 = fmaf(w, __ldg(&xp2[col]), a2);
                wi -= wi_step;
            }
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                a0 += __shfl_down_sync(0xffffffffu, a0, s);
                a1 += __shfl_down_sync(0xffffffffu, a1, s);
                a2 += __shfl_down_sync(0xffffffffu, a2, s);
            }
            if (lane == 0) {
                y[(int64_t)s_tk[0] * M + row] = a0 * sc;
                y[(int64_t)s_tk[1] * M + row] = a1 * sc;
                y[(int64_t)s_tk[2] * M + row] = a2 * sc;
            }
        } else {
            // Wave 16B: 4-way loop for cnt >= 4 keeps register usage <= 64 (4 CTAs/SM instead of 3 CTAs/SM = +33% occupancy!)
            for (int j0 = 0; j0 < cnt; j0 += 4) {
                int j1 = (j0 + 1 < cnt) ? j0 + 1 : j0;
                int j2 = (j0 + 2 < cnt) ? j0 + 2 : j0;
                int j3 = (j0 + 3 < cnt) ? j0 + 3 : j0;
                const float* xp0 = x_rot + (int64_t)s_xidx[j0] * N_DIM;
                const float* xp1 = x_rot + (int64_t)s_xidx[j1] * N_DIM;
                const float* xp2 = x_rot + (int64_t)s_xidx[j2] * N_DIM;
                const float* xp3 = x_rot + (int64_t)s_xidx[j3] * N_DIM;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint32_t wi = wi0;
                #pragma unroll 4
                for (int col = lane; col < N_DIM; col += 32) {
                    uint32_t lo = my_row[wi];
                    uint32_t st = (need_hi ? __funnelshift_r(lo, my_row[wi + 1], off0) : (lo >> off0)) & 0xFFFu;
                    float w = s_lut[st];
                    a0 = fmaf(w, __ldg(&xp0[col]), a0);
                    a1 = fmaf(w, __ldg(&xp1[col]), a1);
                    a2 = fmaf(w, __ldg(&xp2[col]), a2);
                    a3 = fmaf(w, __ldg(&xp3[col]), a3);
                    wi -= wi_step;
                }
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) {
                    a0 += __shfl_down_sync(0xffffffffu, a0, s);
                    a1 += __shfl_down_sync(0xffffffffu, a1, s);
                    a2 += __shfl_down_sync(0xffffffffu, a2, s);
                    a3 += __shfl_down_sync(0xffffffffu, a3, s);
                }
                if (lane == 0) {
                    y[(int64_t)s_tk[j0] * M + row] = a0 * sc;
                    if (j0 + 1 < cnt) y[(int64_t)s_tk[j0 + 1] * M + row] = a1 * sc;
                    if (j0 + 2 < cnt) y[(int64_t)s_tk[j0 + 2] * M + row] = a2 * sc;
                    if (j0 + 3 < cnt) y[(int64_t)s_tk[j0 + 3] * M + row] = a3 * sc;
                }
            }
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
// High-Utilization 2-Row/Warp Grouped Dynamic DN512 MoE Kernel (N_DIM=512, X_DIV=1)
// - Fixes 50%-62.5% idle warp lanes in grouped_dyn<512, 1, 8> during T=2..16 verify
// - 8 warps/block, 8 rows/warp = 64 rows/block; sub=lane>>4, l16=lane&15 loads 2 rows
//   in parallel via double-buffered __ldg uint4 bursts (100% / 75% lane utilization!)
// - Static SMEM: 16KB s_lut + 4.25KB s_row[8][2][68] + 0.25KB s_tk = 20.5KB
// - Bit-exact FP32 dot-product accumulation order (0-DIFF vs grouped_dyn<512, 1, 8>)
// ============================================================================
template <bool SKIP_GE8 = false>
__global__ void lamq_moe_ptr_rtr_grouped_dn512_sm120_kernel(
    const float* __restrict__ x_rot,         // [T * K_TOP, 512]
    const int* __restrict__ exp_ids,         // [num_tasks]
    const int* __restrict__ exp_off,         // [num_tasks + 1]
    const int* __restrict__ sorted_tk,       // [T * K_TOP]
    const int* __restrict__ d_num_tasks,     // [1]
    const uint32_t* const* __restrict__ codes_ptrs,
    const __half* const* __restrict__ scales_ptrs,
    const uint8_t* __restrict__ kbits_arr,
    const float* __restrict__ lut_rtr3,
    const float* __restrict__ lut_rtr4,
    float* __restrict__ y,                   // [T * K_TOP, M]
    int M
) {
    int task = blockIdx.y;
    if (task >= *d_num_tasks) return;

    __shared__ float s_lut[4096];
    __shared__ uint32_t s_row[8][2][68];
    __shared__ int s_tk[64];

    int e = exp_ids[task];
    int start = exp_off[task];
    int end = exp_off[task + 1];
    int cnt = end - start;
    if (cnt <= 0) return;
    if constexpr (SKIP_GE8) { if (cnt >= 4) return; }
    if (cnt > 64) cnt = 64;

    int kbits = (int)kbits_arr[e];
    const float* lut = (kbits == 3) ? lut_rtr3 : lut_rtr4;
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = __ldg(&lut4[i]);
    if (threadIdx.x < cnt) {
        s_tk[threadIdx.x] = sorted_tk[start + threadIdx.x];
    }
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub  = lane >> 4;   // 0 or 1 (2 rows loaded in parallel per burst!)
    int l16  = lane & 15;   // 0..15
    int row0 = blockIdx.x * 64 + warp * 8;
    if (row0 >= M) return;

    const uint32_t* e_codes = codes_ptrs[e];
    const __half* e_scales = scales_ptrs[e];
    int wpr = (512 * kbits) >> 5; // 48 (kbits=3) or 64 (kbits=4)
    int wpr4 = wpr >> 2;          // 12 or 16
    if (l16 == 0) s_row[warp][sub][wpr] = 0u;

    // Loop-invariant RTR bit offset and word index step (32*kbits is an exact multiple of 32!)
    const uint32_t bp0 = (uint32_t)(511 - lane) * (uint32_t)kbits;
    const uint32_t wi0 = bp0 >> 5;
    const uint32_t off0 = bp0 & 31u;
    const uint32_t wi_step = (uint32_t)kbits;

    // Prologue: coalesced __ldg uint4 load of first 2 rows (16 lanes per row)
    {
        int r_load = row0 + sub;
        if (r_load < M && l16 < wpr4) {
            const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)r_load * wpr);
            reinterpret_cast<uint4*>(s_row[warp][sub])[l16] = __ldg(&src4[l16]);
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
                nxt = __ldg(&nsrc4[l16]);
            }
        }

        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            int row = row0 + r + b;
            if (row >= M) break;

            const uint32_t* my_row = s_row[warp][b];
            float sc = __half2float(__ldg(&e_scales[row]));

            if (cnt == 1) {
                const float* xp0 = x_rot + (int64_t)s_tk[0] * 512;
                float a0 = 0.0f;
                uint32_t wi = wi0;
                #pragma unroll 8
                for (int col = lane; col < 512; col += 32) {
                    a0 = fmaf(s_lut[__funnelshift_r(my_row[wi], my_row[wi + 1], off0) & 0xFFFu], __ldg(&xp0[col]), a0);
                    wi -= wi_step;
                }
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) a0 += __shfl_down_sync(0xffffffffu, a0, s);
                if (lane == 0) y[(int64_t)s_tk[0] * M + row] = a0 * sc;
            } else if (cnt == 2) {
                const float* xp0 = x_rot + (int64_t)s_tk[0] * 512;
                const float* xp1 = x_rot + (int64_t)s_tk[1] * 512;
                float a0 = 0.0f, a1 = 0.0f;
                uint32_t wi = wi0;
                #pragma unroll 8
                for (int col = lane; col < 512; col += 32) {
                    float w = s_lut[__funnelshift_r(my_row[wi], my_row[wi + 1], off0) & 0xFFFu];
                    a0 = fmaf(w, __ldg(&xp0[col]), a0);
                    a1 = fmaf(w, __ldg(&xp1[col]), a1);
                    wi -= wi_step;
                }
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) {
                    a0 += __shfl_down_sync(0xffffffffu, a0, s);
                    a1 += __shfl_down_sync(0xffffffffu, a1, s);
                }
                if (lane == 0) {
                    y[(int64_t)s_tk[0] * M + row] = a0 * sc;
                    y[(int64_t)s_tk[1] * M + row] = a1 * sc;
                }
            } else if (cnt == 3) {
                const float* xp0 = x_rot + (int64_t)s_tk[0] * 512;
                const float* xp1 = x_rot + (int64_t)s_tk[1] * 512;
                const float* xp2 = x_rot + (int64_t)s_tk[2] * 512;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                uint32_t wi = wi0;
                #pragma unroll 8
                for (int col = lane; col < 512; col += 32) {
                    float w = s_lut[__funnelshift_r(my_row[wi], my_row[wi + 1], off0) & 0xFFFu];
                    a0 = fmaf(w, __ldg(&xp0[col]), a0);
                    a1 = fmaf(w, __ldg(&xp1[col]), a1);
                    a2 = fmaf(w, __ldg(&xp2[col]), a2);
                    wi -= wi_step;
                }
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) {
                    a0 += __shfl_down_sync(0xffffffffu, a0, s);
                    a1 += __shfl_down_sync(0xffffffffu, a1, s);
                    a2 += __shfl_down_sync(0xffffffffu, a2, s);
                }
                if (lane == 0) {
                    y[(int64_t)s_tk[0] * M + row] = a0 * sc;
                    y[(int64_t)s_tk[1] * M + row] = a1 * sc;
                    y[(int64_t)s_tk[2] * M + row] = a2 * sc;
                }
            } else if (cnt > 4) {
                for (int j0 = 0; j0 < cnt; j0 += 8) {
                    int j1 = (j0 + 1 < cnt) ? j0 + 1 : j0;
                    int j2 = (j0 + 2 < cnt) ? j0 + 2 : j0;
                    int j3 = (j0 + 3 < cnt) ? j0 + 3 : j0;
                    int j4 = (j0 + 4 < cnt) ? j0 + 4 : j0;
                    int j5 = (j0 + 5 < cnt) ? j0 + 5 : j0;
                    int j6 = (j0 + 6 < cnt) ? j0 + 6 : j0;
                    int j7 = (j0 + 7 < cnt) ? j0 + 7 : j0;
                    const float* xp0 = x_rot + (int64_t)s_tk[j0] * 512;
                    const float* xp1 = x_rot + (int64_t)s_tk[j1] * 512;
                    const float* xp2 = x_rot + (int64_t)s_tk[j2] * 512;
                    const float* xp3 = x_rot + (int64_t)s_tk[j3] * 512;
                    const float* xp4 = x_rot + (int64_t)s_tk[j4] * 512;
                    const float* xp5 = x_rot + (int64_t)s_tk[j5] * 512;
                    const float* xp6 = x_rot + (int64_t)s_tk[j6] * 512;
                    const float* xp7 = x_rot + (int64_t)s_tk[j7] * 512;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                    uint32_t wi = wi0;
                    #pragma unroll 4
                    for (int col = lane; col < 512; col += 32) {
                        float w = s_lut[__funnelshift_r(my_row[wi], my_row[wi + 1], off0) & 0xFFFu];
                        a0 = fmaf(w, __ldg(&xp0[col]), a0); a1 = fmaf(w, __ldg(&xp1[col]), a1);
                        a2 = fmaf(w, __ldg(&xp2[col]), a2); a3 = fmaf(w, __ldg(&xp3[col]), a3);
                        a4 = fmaf(w, __ldg(&xp4[col]), a4); a5 = fmaf(w, __ldg(&xp5[col]), a5);
                        a6 = fmaf(w, __ldg(&xp6[col]), a6); a7 = fmaf(w, __ldg(&xp7[col]), a7);
                        wi -= wi_step;
                    }
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) {
                        a0 += __shfl_down_sync(0xffffffffu, a0, s); a1 += __shfl_down_sync(0xffffffffu, a1, s);
                        a2 += __shfl_down_sync(0xffffffffu, a2, s); a3 += __shfl_down_sync(0xffffffffu, a3, s);
                        a4 += __shfl_down_sync(0xffffffffu, a4, s); a5 += __shfl_down_sync(0xffffffffu, a5, s);
                        a6 += __shfl_down_sync(0xffffffffu, a6, s); a7 += __shfl_down_sync(0xffffffffu, a7, s);
                    }
                    if (lane == 0) {
                        y[(int64_t)s_tk[j0] * M + row] = a0 * sc;
                        if (j0 + 1 < cnt) y[(int64_t)s_tk[j0 + 1] * M + row] = a1 * sc;
                        if (j0 + 2 < cnt) y[(int64_t)s_tk[j0 + 2] * M + row] = a2 * sc;
                        if (j0 + 3 < cnt) y[(int64_t)s_tk[j0 + 3] * M + row] = a3 * sc;
                        if (j0 + 4 < cnt) y[(int64_t)s_tk[j0 + 4] * M + row] = a4 * sc;
                        if (j0 + 5 < cnt) y[(int64_t)s_tk[j0 + 5] * M + row] = a5 * sc;
                        if (j0 + 6 < cnt) y[(int64_t)s_tk[j0 + 6] * M + row] = a6 * sc;
                        if (j0 + 7 < cnt) y[(int64_t)s_tk[j0 + 7] * M + row] = a7 * sc;
                    }
                }
            } else {
                // cnt == 4
                const float* xp0 = x_rot + (int64_t)s_tk[0] * 512;
                const float* xp1 = x_rot + (int64_t)s_tk[1] * 512;
                const float* xp2 = x_rot + (int64_t)s_tk[2] * 512;
                const float* xp3 = x_rot + (int64_t)s_tk[3] * 512;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint32_t wi = wi0;
                #pragma unroll 4
                for (int col = lane; col < 512; col += 32) {
                    float w = s_lut[__funnelshift_r(my_row[wi], my_row[wi + 1], off0) & 0xFFFu];
                    a0 = fmaf(w, __ldg(&xp0[col]), a0);
                    a1 = fmaf(w, __ldg(&xp1[col]), a1);
                    a2 = fmaf(w, __ldg(&xp2[col]), a2);
                    a3 = fmaf(w, __ldg(&xp3[col]), a3);
                    wi -= wi_step;
                }
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) {
                    a0 += __shfl_down_sync(0xffffffffu, a0, s);
                    a1 += __shfl_down_sync(0xffffffffu, a1, s);
                    a2 += __shfl_down_sync(0xffffffffu, a2, s);
                    a3 += __shfl_down_sync(0xffffffffu, a3, s);
                }
                if (lane == 0) {
                    y[(int64_t)s_tk[0] * M + row] = a0 * sc;
                    y[(int64_t)s_tk[1] * M + row] = a1 * sc;
                    y[(int64_t)s_tk[2] * M + row] = a2 * sc;
                    y[(int64_t)s_tk[3] * M + row] = a3 * sc;
                }
            }
        }
        if (has_next) {
            __syncwarp();
            if (l16 < wpr4) reinterpret_cast<uint4*>(s_row[warp][sub])[l16] = nxt;
            __syncwarp();
        }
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
struct BatchDeqArgs {
    int n;
    int e[16];
};

// Wave 10B: Fused Batched RTR3/RTR4 Expert Dequant -> BF16 [batch, M, N_DIM] in 1 launch!
// Grid: dim3((M + 31) / 32, args.n), Block: 256
template <int N_DIM>
__global__ void dequant_rtr_expert_bf16_batch_kernel(
    const uint32_t* const* __restrict__ codes_ptrs,
    const __half* const* __restrict__ scales_ptrs,
    const uint8_t* __restrict__ kbits_arr,
    BatchDeqArgs args,
    const float* __restrict__ lut_rtr3,
    const float* __restrict__ lut_rtr4,
    __nv_bfloat16* __restrict__ w_out_base,
    int M,
    size_t stride_elems
) {
    int bi = blockIdx.y;
    if (bi >= args.n) return;
    int e = args.e[bi];
    int kbits = (int)kbits_arr[e];
    const uint32_t* e_codes = (const uint32_t*)codes_ptrs[e];
    const __half* e_scales = (const __half*)scales_ptrs[e];
    __nv_bfloat16* w_out = w_out_base + (size_t)bi * stride_elems;

    __shared__ float s_lut[4096];
    constexpr int S_ROW_W = (N_DIM == 512) ? 136 : 260;
    __shared__ uint32_t s_row[8][S_ROW_W]; // N_DIM==512: 2x68 double-row slots (4.35KB); else 260 (8.32KB)

    const float* lut = (kbits == 3) ? lut_rtr3 : lut_rtr4;
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 256) slut4[i] = __ldg(&lut4[i]);
    __syncthreads();

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = blockIdx.x * 32 + warp * 4;
    if (row0 >= M) return;

    int wpr = (N_DIM * kbits + 31) >> 5;
    int wpr4 = wpr >> 2; // <= 64 for N_DIM <= 2048 -> at most 2 uint4/lane

    if constexpr (N_DIM == 512) {
        // Wave 16G: 2-row-parallel uint4 load (sub=lane>>4, l16=lane&15 -> 75%-100% warp load utilization, 2 syncwarps/4 rows, 4.35KB s_row!)
        int sub = lane >> 4; // 0 or 1
        int l16 = lane & 15; // 0..15
        uint32_t* slot0 = s_row[warp];
        uint32_t* slot1 = s_row[warp] + 68;
        uint32_t* my_slot = sub ? slot1 : slot0;
        if (l16 == 0) my_slot[wpr] = 0u;
        {
            int r_load = row0 + sub;
            if (r_load < M && l16 < wpr4) {
                const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)r_load * wpr);
                reinterpret_cast<uint4*>(my_slot)[l16] = __ldg(&src4[l16]);
            }
            __syncwarp();
        }
        constexpr int N8 = 64;
        const uint32_t bp_lo0 = (uint32_t)(512 - 8 - (lane << 3)) * (uint32_t)kbits;
        const uint32_t wi0 = bp_lo0 >> 5;
        const uint32_t off0 = bp_lo0 & 31u;

        #pragma unroll
        for (int r = 0; r < 4; r += 2) {
            uint4 nxt = {0, 0, 0, 0};
            bool has_next = (r + 2 < 4) && (row0 + r + 2 < M);
            if (has_next) {
                int nr_load = row0 + r + 2 + sub;
                if (nr_load < M && l16 < wpr4) {
                    const uint4* nsrc4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)nr_load * wpr);
                    nxt = __ldg(&nsrc4[l16]);
                }
            }
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                int row = row0 + r + b;
                if (row >= M) break;
                const uint32_t* my_row = b ? slot1 : slot0;
                float sc = __half2float(__ldg(&e_scales[row]));
                uint4* dst4 = reinterpret_cast<uint4*>(w_out + (int64_t)row * 512);
                uint32_t wi = wi0;
                if (kbits == 3) {
                    #pragma unroll 2
                    for (int col8 = lane; col8 < N8; col8 += 32) {
                        uint64_t win = (((uint64_t)my_row[wi + 1] << 32) | (uint64_t)my_row[wi]) >> off0;
                        uint32_t st7 = (uint32_t)(win) & 0xFFFu;
                        uint32_t st6 = (uint32_t)(win >> 3) & 0xFFFu;
                        uint32_t st5 = (uint32_t)(win >> 6) & 0xFFFu;
                        uint32_t st4 = (uint32_t)(win >> 9) & 0xFFFu;
                        uint32_t st3 = (uint32_t)(win >> 12) & 0xFFFu;
                        uint32_t st2 = (uint32_t)(win >> 15) & 0xFFFu;
                        uint32_t st1 = (uint32_t)(win >> 18) & 0xFFFu;
                        uint32_t st0 = (uint32_t)(win >> 21) & 0xFFFu;
                        uint4 out4;
                        out4.x = pack_bf16x2(s_lut[st0] * sc, s_lut[st1] * sc);
                        out4.y = pack_bf16x2(s_lut[st2] * sc, s_lut[st3] * sc);
                        out4.z = pack_bf16x2(s_lut[st4] * sc, s_lut[st5] * sc);
                        out4.w = pack_bf16x2(s_lut[st6] * sc, s_lut[st7] * sc);
                        dst4[col8] = out4;
                        wi -= 24u;
                    }
                } else {
                    #pragma unroll 2
                    for (int col8 = lane; col8 < N8; col8 += 32) {
                        uint64_t win = ((uint64_t)my_row[wi + 1] << 32) | (uint64_t)my_row[wi];
                        uint32_t st7 = (uint32_t)(win) & 0xFFFu;
                        uint32_t st6 = (uint32_t)(win >> 4) & 0xFFFu;
                        uint32_t st5 = (uint32_t)(win >> 8) & 0xFFFu;
                        uint32_t st4 = (uint32_t)(win >> 12) & 0xFFFu;
                        uint32_t st3 = (uint32_t)(win >> 16) & 0xFFFu;
                        uint32_t st2 = (uint32_t)(win >> 20) & 0xFFFu;
                        uint32_t st1 = (uint32_t)(win >> 24) & 0xFFFu;
                        uint32_t st0 = (uint32_t)(win >> 28) & 0xFFFu;
                        uint4 out4;
                        out4.x = pack_bf16x2(s_lut[st0] * sc, s_lut[st1] * sc);
                        out4.y = pack_bf16x2(s_lut[st2] * sc, s_lut[st3] * sc);
                        out4.z = pack_bf16x2(s_lut[st4] * sc, s_lut[st5] * sc);
                        out4.w = pack_bf16x2(s_lut[st6] * sc, s_lut[st7] * sc);
                        dst4[col8] = out4;
                        wi -= 32u;
                    }
                }
            }
            if (has_next) {
                __syncwarp();
                if (l16 < wpr4) reinterpret_cast<uint4*>(my_slot)[l16] = nxt;
                __syncwarp();
            }
        }
        return;
    }

    uint32_t* my_row = s_row[warp];
    uint4* my_row4 = reinterpret_cast<uint4*>(my_row);
    if (lane == 0) my_row[wpr] = 0u;

    // Prologue: coalesced __ldg uint4 load of row 0
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)row0 * wpr);
        if (lane < wpr4) my_row4[lane] = __ldg(&src4[lane]);
        if (lane + 32 < wpr4) my_row4[lane + 32] = __ldg(&src4[lane + 32]);
        __syncwarp();
    }

    if constexpr ((N_DIM & 7) == 0) {
        constexpr int N8 = N_DIM >> 3;
        const uint32_t bp_lo0 = (lane < N8) ? (uint32_t)(N_DIM - 8 - (lane << 3)) * (uint32_t)kbits : 0u;
        const uint32_t wi0 = bp_lo0 >> 5;
        const uint32_t off0 = bp_lo0 & 31u;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = row0 + r;
            if (row >= M) break;

            // 1-row-ahead software-pipelined register prefetch
            uint4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0};
            bool has_next = (r + 1 < 4) && (row + 1 < M);
            if (has_next) {
                const uint4* nsrc4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)(row + 1) * wpr);
                if (lane < wpr4) p0 = __ldg(&nsrc4[lane]);
                if (lane + 32 < wpr4) p1 = __ldg(&nsrc4[lane + 32]);
            }

            float sc = __half2float(__ldg(&e_scales[row]));
            uint4* dst4 = reinterpret_cast<uint4*>(w_out + (int64_t)row * N_DIM);
            uint32_t wi = wi0;
            if (kbits == 3) {
                #pragma unroll 4
                for (int col8 = lane; col8 < N8; col8 += 32) {
                    uint64_t win = (((uint64_t)my_row[wi + 1] << 32) | (uint64_t)my_row[wi]) >> off0;
                    uint32_t st7 = (uint32_t)(win) & 0xFFFu;
                    uint32_t st6 = (uint32_t)(win >> 3) & 0xFFFu;
                    uint32_t st5 = (uint32_t)(win >> 6) & 0xFFFu;
                    uint32_t st4 = (uint32_t)(win >> 9) & 0xFFFu;
                    uint32_t st3 = (uint32_t)(win >> 12) & 0xFFFu;
                    uint32_t st2 = (uint32_t)(win >> 15) & 0xFFFu;
                    uint32_t st1 = (uint32_t)(win >> 18) & 0xFFFu;
                    uint32_t st0 = (uint32_t)(win >> 21) & 0xFFFu;
                    uint4 out4;
                    out4.x = pack_bf16x2(s_lut[st0] * sc, s_lut[st1] * sc);
                    out4.y = pack_bf16x2(s_lut[st2] * sc, s_lut[st3] * sc);
                    out4.z = pack_bf16x2(s_lut[st4] * sc, s_lut[st5] * sc);
                    out4.w = pack_bf16x2(s_lut[st6] * sc, s_lut[st7] * sc);
                    dst4[col8] = out4;
                    wi -= 24u;
                }
            } else {
                // kbits == 4: (N_DIM - 8 - col) * 4 is always a multiple of 32 -> off0 == 0
                #pragma unroll 4
                for (int col8 = lane; col8 < N8; col8 += 32) {
                    uint64_t win = ((uint64_t)my_row[wi + 1] << 32) | (uint64_t)my_row[wi];
                    uint32_t st7 = (uint32_t)(win) & 0xFFFu;
                    uint32_t st6 = (uint32_t)(win >> 4) & 0xFFFu;
                    uint32_t st5 = (uint32_t)(win >> 8) & 0xFFFu;
                    uint32_t st4 = (uint32_t)(win >> 12) & 0xFFFu;
                    uint32_t st3 = (uint32_t)(win >> 16) & 0xFFFu;
                    uint32_t st2 = (uint32_t)(win >> 20) & 0xFFFu;
                    uint32_t st1 = (uint32_t)(win >> 24) & 0xFFFu;
                    uint32_t st0 = (uint32_t)(win >> 28) & 0xFFFu;
                    uint4 out4;
                    out4.x = pack_bf16x2(s_lut[st0] * sc, s_lut[st1] * sc);
                    out4.y = pack_bf16x2(s_lut[st2] * sc, s_lut[st3] * sc);
                    out4.z = pack_bf16x2(s_lut[st4] * sc, s_lut[st5] * sc);
                    out4.w = pack_bf16x2(s_lut[st6] * sc, s_lut[st7] * sc);
                    dst4[col8] = out4;
                    wi -= 32u;
                }
            }
            if (has_next) {
                __syncwarp();
                if (lane < wpr4) my_row4[lane] = p0;
                if (lane + 32 < wpr4) my_row4[lane + 32] = p1;
                __syncwarp();
            }
        }
    } else {
        const uint32_t bp0 = (uint32_t)(N_DIM - 1 - lane) * (uint32_t)kbits;
        const uint32_t wi0 = bp0 >> 5;
        const uint32_t off0 = bp0 & 31u;
        const uint32_t wi_step = (uint32_t)kbits;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int row = row0 + r;
            if (row >= M) break;

            uint4 p0 = {0, 0, 0, 0}, p1 = {0, 0, 0, 0};
            bool has_next = (r + 1 < 4) && (row + 1 < M);
            if (has_next) {
                const uint4* nsrc4 = reinterpret_cast<const uint4*>(e_codes + (int64_t)(row + 1) * wpr);
                if (lane < wpr4) p0 = __ldg(&nsrc4[lane]);
                if (lane + 32 < wpr4) p1 = __ldg(&nsrc4[lane + 32]);
            }

            float sc = __half2float(__ldg(&e_scales[row]));
            __nv_bfloat16* dst = w_out + (int64_t)row * N_DIM;
            uint32_t wi = wi0;
            #pragma unroll 8
            for (int col = lane; col < N_DIM; col += 32) {
                uint32_t st = __funnelshift_r(my_row[wi], my_row[wi + 1], off0) & 0xFFFu;
                dst[col] = __float2bfloat16(s_lut[st] * sc);
                wi -= wi_step;
            }
            if (has_next) {
                __syncwarp();
                if (lane < wpr4) my_row4[lane] = p0;
                if (lane + 32 < wpr4) my_row4[lane + 32] = p1;
                __syncwarp();
            }
        }
    }
}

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

template <int D>
__global__ void moe_scatter_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ y_in,
    const int* __restrict__ sorted_tk,
    float* __restrict__ out_f32,
    int n_big
) {
    int i = blockIdx.x;
    if (i >= n_big) return;
    int tk = sorted_tk[i];
    const __nv_bfloat16* src = y_in + (int64_t)i * D;
    float* dst = out_f32 + (int64_t)tk * D;
    for (int j = threadIdx.x; j < D; j += blockDim.x) dst[j] = __bfloat162float(src[j]);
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


// ============================================================================
// Wave 7E: K_TILE=256 Coalesced 4-Warp (64 rows/blk, 26KB SMEM) TF32 Tensor Core MoE
// - 100% coalesced uint4 loads (safe for BOTH VRAM & UVA PCIe!)
// - 26KB static SMEM -> 3-4 blocks/SM (12-16 warps/SM) on sm_120a!
// - Handles cnt >= 4, up to 128 tokens per expert in 32-token MMA passes!
// ============================================================================
__device__ __forceinline__ uint32_t f32_to_tf32_bits(float v) {
    uint32_t r;
    asm volatile("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(v));
    return r;
}

template <int N_DIM, int X_DIV>
__global__ void lamq_moe_ptr_rtr_tf32_sm120_kernel(
    const float* __restrict__ x_rot,
    const int* __restrict__ exp_ids,
    const int* __restrict__ exp_off,
    const int* __restrict__ sorted_tk,
    const int* __restrict__ num_tasks_ptr,
    const uint32_t* const* __restrict__ codes_ptrs,
    const __half* const* __restrict__ scales_ptrs,
    const uint8_t* __restrict__ kbits_tbl,
    const float* __restrict__ lut_rtr3,
    const float* __restrict__ lut_rtr4,
    float* __restrict__ y,
    int M
) {
    int n_tasks = *num_tasks_ptr;
    int task_idx = blockIdx.y;
    if (task_idx >= n_tasks) return;
    int start = exp_off[task_idx];
    int cnt   = exp_off[task_idx + 1] - start;
    if (cnt < 4) return;

    int eid = exp_ids[task_idx];
    int kbits = (int)kbits_tbl[eid];
    int row_blk = blockIdx.x * 64;
    if (row_blk >= M) return;

    __shared__ float s_lut[4096];      // 16 KB
    __shared__ uint32_t s_row[64][36]; // 9 KB (32+1 words for 4-bit, 24+1 for 3-bit)
    __shared__ int s_tk[128];          // 0.5 KB
    __shared__ int s_xidx[128];        // 0.5 KB

    const float* lut = (kbits == 3) ? lut_rtr3 : lut_rtr4;
    const float4* lut4 = reinterpret_cast<const float4*>(lut);
    float4* slut4 = reinterpret_cast<float4*>(s_lut);
    #pragma unroll
    for (int i = threadIdx.x; i < 1024; i += 128) slut4[i] = lut4[i];

    int c_cap = (cnt <= 128) ? cnt : 128;
    if (threadIdx.x < c_cap) {
        int tk = sorted_tk[start + threadIdx.x];
        s_tk[threadIdx.x] = tk;
        s_xidx[threadIdx.x] = (X_DIV == 1) ? tk : (tk / X_DIV);
    }
    __syncthreads();

    const uint32_t* e_codes = codes_ptrs[eid];
    const __half* e_scales = scales_ptrs[eid];
    int wpr = (N_DIM * kbits) >> 5;
    int tile_w = (256 * kbits) >> 5; // 24 (kbits=3) or 32 (kbits=4)
    int tile_w4 = tile_w >> 2;       // 6 or 8

    int warp = threadIdx.x >> 5; // 0..3
    int lane = threadIdx.x & 31;
    int gid = lane >> 2;         // 0..7
    int tid = lane & 3;          // 0..3
    int lr0 = warp * 16 + gid;
    int lr1 = lr0 + 8;
    int gr0 = row_blk + lr0;
    int gr1 = row_blk + lr1;
    float sc0 = (gr0 < M) ? __half2float(e_scales[gr0]) : 0.0f;
    float sc1 = (gr1 < M) ? __half2float(e_scales[gr1]) : 0.0f;
    const uint32_t* rptr0 = s_row[lr0];
    const uint32_t* rptr1 = s_row[lr1];

    // Load 4 rows per warp at a time using 32 lanes (8 lanes/row for 4-bit = 100% coalesced uint4!)
    for (int b0 = 0; b0 < c_cap; b0 += 32) {
        int nb = c_cap - b0;
        if (nb > 32) nb = 32;
        int n_tiles = (nb + 7) >> 3;

        float d0[4] = {0,0,0,0}, d1[4] = {0,0,0,0}, d2[4] = {0,0,0,0}, d3[4] = {0,0,0,0};
        const float* xp[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int bi = b0 + t * 8 + gid;
            xp[t] = (bi < c_cap) ? (x_rot + (int64_t)s_xidx[bi] * N_DIM) : nullptr;
        }

        for (int k0 = 0; k0 < N_DIM; k0 += 256) {
            int base_wi = ((N_DIM - 256 - k0) * kbits) >> 5;
            // Each warp loads its 16 rows (warp*16 .. warp*16+15) coalesced via uint4!
            // 32 lanes -> 4 rows in parallel (8 lanes/row, lane&7 < tile_w4)!
            int sub_r = lane >> 3; // 0..3
            int sub_c = lane & 7;  // 0..7
            #pragma unroll
            for (int rr = 0; rr < 16; rr += 4) {
                int lr = warp * 16 + rr + sub_r;
                int grow = row_blk + lr;
                if (grow < M) {
                    const uint32_t* row_src = e_codes + (int64_t)grow * wpr + base_wi;
                    if (sub_c < tile_w4) {
                        reinterpret_cast<uint4*>(s_row[lr])[sub_c] = reinterpret_cast<const uint4*>(row_src)[sub_c];
                    }
                    if (sub_c == 0) {
                        s_row[lr][tile_w] = (base_wi + tile_w < wpr) ? row_src[tile_w] : 0u;
                    }
                }
            }
            __syncwarp();

            if (kbits == 3) {
                #pragma unroll 4
                for (int dk = 0; dk < 256; dk += 8) {
                    int c0 = k0 + dk + tid, c1 = c0 + 4;
                    uint32_t bp0 = (uint32_t)(N_DIM - 1 - c0) * 3u;
                    uint32_t bp1 = (uint32_t)(N_DIM - 1 - c1) * 3u;
                    uint32_t wi0 = (bp0 >> 5) - (uint32_t)base_wi, of0 = bp0 & 31u;
                    uint32_t wi1 = (bp1 >> 5) - (uint32_t)base_wi, of1 = bp1 & 31u;
                    uint32_t a0 = f32_to_tf32_bits(s_lut[__funnelshift_r(rptr0[wi0], rptr0[wi0 + 1], of0) & 0xFFFu]);
                    uint32_t a1 = f32_to_tf32_bits(s_lut[__funnelshift_r(rptr1[wi0], rptr1[wi0 + 1], of0) & 0xFFFu]);
                    uint32_t a2 = f32_to_tf32_bits(s_lut[__funnelshift_r(rptr0[wi1], rptr0[wi1 + 1], of1) & 0xFFFu]);
                    uint32_t a3 = f32_to_tf32_bits(s_lut[__funnelshift_r(rptr1[wi1], rptr1[wi1 + 1], of1) & 0xFFFu]);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n_tiles) {
                            uint32_t b_0 = xp[t] ? f32_to_tf32_bits(__ldg(xp[t] + c0)) : 0u;
                            uint32_t b_1 = xp[t] ? f32_to_tf32_bits(__ldg(xp[t] + c1)) : 0u;
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(d0[t]), "+f"(d1[t]), "+f"(d2[t]), "+f"(d3[t])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_0), "r"(b_1)
                            );
                        }
                    }
                }
            } else {
                #pragma unroll 4
                for (int dk = 0; dk < 256; dk += 8) {
                    int c0 = k0 + dk + tid, c1 = c0 + 4;
                    uint32_t bp0 = (uint32_t)(N_DIM - 1 - c0) * 4u;
                    uint32_t bp1 = (uint32_t)(N_DIM - 1 - c1) * 4u;
                    uint32_t wi0 = (bp0 >> 5) - (uint32_t)base_wi, of0 = bp0 & 31u;
                    uint32_t wi1 = (bp1 >> 5) - (uint32_t)base_wi, of1 = bp1 & 31u;
                    uint32_t a0 = f32_to_tf32_bits(s_lut[__funnelshift_r(rptr0[wi0], rptr0[wi0 + 1], of0) & 0xFFFu]);
                    uint32_t a1 = f32_to_tf32_bits(s_lut[__funnelshift_r(rptr1[wi0], rptr1[wi0 + 1], of0) & 0xFFFu]);
                    uint32_t a2 = f32_to_tf32_bits(s_lut[__funnelshift_r(rptr0[wi1], rptr0[wi1 + 1], of1) & 0xFFFu]);
                    uint32_t a3 = f32_to_tf32_bits(s_lut[__funnelshift_r(rptr1[wi1], rptr1[wi1 + 1], of1) & 0xFFFu]);
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < n_tiles) {
                            uint32_t b_0 = xp[t] ? f32_to_tf32_bits(__ldg(xp[t] + c0)) : 0u;
                            uint32_t b_1 = xp[t] ? f32_to_tf32_bits(__ldg(xp[t] + c1)) : 0u;
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                : "+f"(d0[t]), "+f"(d1[t]), "+f"(d2[t]), "+f"(d3[t])
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_0), "r"(b_1)
                            );
                        }
                    }
                }
            }
            __syncwarp();
        }

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if (t < n_tiles) {
                int col_b0 = b0 + t * 8 + tid * 2;
                int col_b1 = col_b0 + 1;
                if (col_b0 < c_cap) {
                    int tk0 = s_tk[col_b0];
                    if (gr0 < M) y[(int64_t)tk0 * M + gr0] = d0[t] * sc0;
                    if (gr1 < M) y[(int64_t)tk0 * M + gr1] = d2[t] * sc1;
                }
                if (col_b1 < c_cap) {
                    int tk1 = s_tk[col_b1];
                    if (gr0 < M) y[(int64_t)tk1 * M + gr0] = d1[t] * sc0;
                    if (gr1 < M) y[(int64_t)tk1 * M + gr1] = d3[t] * sc1;
                }
            }
        }
    }
}

// Wave 7D: Chunked Argmax Init + Update for Tiled Tensor-Core LM Head!
// Wave 11: Zero-VRAM, read-only L2 cache prefetch for UVA-resident MoE experts (overlapped on stream2)
template <int N_DIM>
__global__ void lamq_moe_prefetch_uva_l2_sm120_kernel(
    const int* __restrict__ exp_ids,
    const int* __restrict__ d_num_tasks,
    const uint32_t* const* __restrict__ codes_ptrs,
    const uint8_t* __restrict__ kbits_arr,
    const uint32_t* __restrict__ uva_mask,
    int M
) {
    int task = blockIdx.x;
    if (d_num_tasks && task >= *d_num_tasks) return;
    int e = exp_ids[task];
    if (!((uva_mask[e >> 5] >> (e & 31)) & 1u)) return;
    const char* base = reinterpret_cast<const char*>(codes_ptrs[e]);
    int kbits = (int)kbits_arr[e];
    size_t n_bytes = (size_t)M * (((size_t)N_DIM * (size_t)kbits + 31u) >> 5) * 4u;
    for (size_t off = (size_t)threadIdx.x * 128u; off < n_bytes; off += (size_t)blockDim.x * 128u) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(base + off));
    }
}

__device__ __forceinline__ uint32_t argmax_float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0u; // normalize -0.0f to +0.0f
    uint32_t mask = (uint32_t)(-(int32_t)(u >> 31)) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float argmax_ordered_u32_to_float(uint32_t ov) {
    uint32_t mask = ((ov >> 31) - 1u) | 0x80000000u;
    return __uint_as_float(ov ^ mask);
}

__device__ __forceinline__ unsigned long long argmax_pack_kv(float v, int idx) {
    return ((unsigned long long)argmax_float_to_ordered_u32(v) << 32) | (unsigned long long)(~((uint32_t)idx));
}

__global__ void qwen4_argmax_init_kernel(float* __restrict__ best_v, int* __restrict__ best_i, int T) {
    int t = threadIdx.x;
    if (t < T) { best_v[t] = -1e30f; best_i[t] = 0; }
}

// Wave 16B: Vectorized float4 + 1-pass warp-shuffle + single deferred rows[] lookup (0-DIFF, drop-in!)
__global__ void qwen4_argmax_chunk_update_kernel(
    const float* __restrict__ logits, // [T, chunk]
    const int* __restrict__ rows,     // [chunk]
    int chunk,
    float* __restrict__ best_v,       // [T]
    int* __restrict__ best_i          // [T]
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    const float* row = logits + (int64_t)t * chunk;

    float mv = -1e30f;
    int mp = 0x7fffffff;

    if (((uintptr_t)row & 15u) == 0u) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int n4 = chunk >> 2;
        for (int i4 = tid; i4 < n4; i4 += 256) {
            float4 v = __ldg(&row4[i4]);
            int p = i4 << 2;
            if (v.x > mv || (v.x == mv && p < mp))     { mv = v.x; mp = p; }
            if (v.y > mv || (v.y == mv && p + 1 < mp)) { mv = v.y; mp = p + 1; }
            if (v.z > mv || (v.z == mv && p + 2 < mp)) { mv = v.z; mp = p + 2; }
            if (v.w > mv || (v.w == mv && p + 3 < mp)) { mv = v.w; mp = p + 3; }
        }
        int tail = (n4 << 2) + tid;
        if (tail < chunk) {
            float v = __ldg(&row[tail]);
            if (v > mv || (v == mv && tail < mp)) { mv = v; mp = tail; }
        }
    } else {
        for (int i = tid; i < chunk; i += 256) {
            float v = __ldg(&row[i]);
            if (v > mv || (v == mv && i < mp)) { mv = v; mp = i; }
        }
    }

    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, mv, s);
        int op = __shfl_down_sync(0xffffffffu, mp, s);
        if (ov > mv || (ov == mv && op < mp)) { mv = ov; mp = op; }
    }

    __shared__ float sv[8];
    __shared__ int sp[8];
    if (lane == 0) { sv[warp] = mv; sp[warp] = mp; }
    __syncthreads();

    if (warp == 0) {
        mv = (lane < 8) ? sv[lane] : -1e30f;
        mp = (lane < 8) ? sp[lane] : 0x7fffffff;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, mv, s);
            int op = __shfl_down_sync(0xffffffffu, mp, s);
            if (ov > mv || (ov == mv && op < mp)) { mv = ov; mp = op; }
        }
        if (lane == 0 && mp < chunk && mv > best_v[t]) {
            best_v[t] = mv;
            best_i[t] = rows[mp];
        }
    }
}

// Wave 16B: Multi-CTA SPLIT_M Parallel Argmax (lifts SM utilization 4x-8x on T=4..8, lock-free 64-bit atomicMax!)
// Exact lower-vocab-index-wins tie-break via packed (ordered_float_u32 << 32) | (~uint32_t(row_id)).
__global__ void qwen4_argmax_init_par_sm120_kernel(
    unsigned long long* __restrict__ best_kv, // [T]
    int T
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) best_kv[t] = argmax_pack_kv(-1e30f, 0x7fffffff);
}

template <int SPLIT_M = 4>
__global__ void qwen4_argmax_chunk_update_par_sm120_kernel(
    const float* __restrict__ logits,         // [T, chunk]
    const int* __restrict__ rows,             // [chunk]
    int chunk,
    unsigned long long* __restrict__ best_kv  // [T]
) {
    int split = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    int n4 = chunk >> 2;
    int q4 = (n4 + SPLIT_M - 1) / SPLIT_M;
    int beg = (split * q4) << 2;
    int end = (split == SPLIT_M - 1) ? chunk : ((beg + (q4 << 2) < chunk) ? (beg + (q4 << 2)) : chunk);
    if (beg >= end) return;

    const float* row = logits + (int64_t)t * chunk;
    float mv = -1e30f;
    int mp = 0x7fffffff;

    if (((uintptr_t)row & 15u) == 0u) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        int beg4 = beg >> 2;
        int end4 = end >> 2;
        for (int i4 = beg4 + tid; i4 < end4; i4 += 256) {
            float4 v = __ldg(&row4[i4]);
            int p = i4 << 2;
            if (v.x > mv || (v.x == mv && p < mp))     { mv = v.x; mp = p; }
            if (v.y > mv || (v.y == mv && p + 1 < mp)) { mv = v.y; mp = p + 1; }
            if (v.z > mv || (v.z == mv && p + 2 < mp)) { mv = v.z; mp = p + 2; }
            if (v.w > mv || (v.w == mv && p + 3 < mp)) { mv = v.w; mp = p + 3; }
        }
        int tail = (end4 << 2) + tid;
        if (tail < end) {
            float v = __ldg(&row[tail]);
            if (v > mv || (v == mv && tail < mp)) { mv = v; mp = tail; }
        }
    } else {
        for (int i = beg + tid; i < end; i += 256) {
            float v = __ldg(&row[i]);
            if (v > mv || (v == mv && i < mp)) { mv = v; mp = i; }
        }
    }

    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, mv, s);
        int op = __shfl_down_sync(0xffffffffu, mp, s);
        if (ov > mv || (ov == mv && op < mp)) { mv = ov; mp = op; }
    }

    __shared__ float sv[8];
    __shared__ int sp[8];
    if (lane == 0) { sv[warp] = mv; sp[warp] = mp; }
    __syncthreads();

    if (warp == 0) {
        mv = (lane < 8) ? sv[lane] : -1e30f;
        mp = (lane < 8) ? sp[lane] : 0x7fffffff;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, mv, s);
            int op = __shfl_down_sync(0xffffffffu, mp, s);
            if (ov > mv || (ov == mv && op < mp)) { mv = ov; mp = op; }
        }
        if (lane == 0 && mp < chunk) {
            atomicMax(&best_kv[t], argmax_pack_kv(mv, rows[mp]));
        }
    }
}

__global__ void qwen4_argmax_finalize_par_sm120_kernel(
    const unsigned long long* __restrict__ best_kv, // [T]
    int* __restrict__ best_i,                       // [T]
    float* __restrict__ best_v,                     // [T] nullable
    int T
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) {
        unsigned long long kv = best_kv[t];
        best_i[t] = (int)(~((uint32_t)(kv & 0xFFFFFFFFu)));
        if (best_v) best_v[t] = argmax_ordered_u32_to_float((uint32_t)(kv >> 32));
    }
}

__global__ void qwen4_scatter_logits_chunk_kernel(
    const float* __restrict__ tile,   // [T, chunk]
    const int* __restrict__ rows,     // [chunk]
    float* __restrict__ logits_out,   // [T, vocab]
    int chunk, int vocab, int T
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (i < chunk && t < T) {
        logits_out[(int64_t)t * vocab + rows[i]] = tile[(int64_t)t * chunk + i];
    }
}

// Wave 17: Custom Blackwell sm_120a Grouped BF16 Tensor-Core MoE Prefill GEMM
// Replaces B4/B8D per-expert cublasGemmEx calls with a single 3-stage cp.async + mma.sync.m16n8k16 launch.
// Computes Y_k[n, m] = dot(X_k[n, :], W_k[m, :]) for k in [0, args.n_exps), with coalesced float2 stores.
struct MoEGroupedGemmArgs {
    int n_exps;
    int total_n_tiles;
    int st[16];
    int c[16];
    int tile_off[17];
};

template<int M_OUT, int K_DIM, int BM_OUT, int BN_TOK, int STAGES>
__global__ __launch_bounds__((BM_OUT / 32) * 64, (BM_OUT == 64) ? 4 : 3) void lamq_moe_grouped_bf16_gemm_sm120_kernel(
    const __nv_bfloat16* __restrict__ w_base, // [n_exps, M_OUT, K_DIM]
    size_t w_stride,
    const __nv_bfloat16* __restrict__ x_base, // [n_big, K_DIM]
    float* __restrict__ y_base,               // [n_big, M_OUT]
    MoEGroupedGemmArgs args
) {
    static constexpr int BK = 32;
    static constexpr int WARPS_M = BM_OUT / 32; // 2 (BM=64 -> 128 thr) or 4 (BM=128 -> 256 thr)
    static constexpr int N_THREADS = WARPS_M * 64;
    static constexpr int N_TILES = BN_TOK / 32; // 2 for BN_TOK=64, 1 for BN_TOK=32

    const int nt_global = (int)blockIdx.y;
    if (nt_global >= args.total_n_tiles) return;
    // Constant-indexed selection keeps args in constant memory -> STACK:0 LOCAL:0!
    int k_exp = 0, st_k = args.st[0], N_k = args.c[0], t_off = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i < args.n_exps && nt_global >= args.tile_off[i] && nt_global < args.tile_off[i + 1]) {
            k_exp = i;
            st_k = args.st[i];
            N_k = args.c[i];
            t_off = args.tile_off[i];
        }
    }
    const int n_base = (nt_global - t_off) * BN_TOK;
    const int m_base = (int)blockIdx.x * BM_OUT;

    const __nv_bfloat16* W_k = w_base + (size_t)k_exp * w_stride;
    const __nv_bfloat16* X_k = x_base + (size_t)st_k * K_DIM;
    float* Y_k = y_base + (size_t)st_k * M_OUT;

    // XOR-swizzled SMEM (stride 32 BF16 = 64B, swz = c4 ^ ((row >> 1) & 3)): 0 bank conflicts + 20% less SMEM!
    __shared__ __align__(16) __nv_bfloat16 s_x[STAGES][BN_TOK][BK];
    __shared__ __align__(16) __nv_bfloat16 s_w[STAGES][BM_OUT][BK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wn = warp / WARPS_M; // 0..1
    const int wm = warp % WARPS_M; // 0..WARPS_M-1
    const int groupID = lane >> 2;
    const int tid_in_group = lane & 3;
    const int l_row = tid >> 2;         // 0..(N_THREADS/4 - 1)
    const int l_c4 = tid & 3;           // 0..3 (8-BF16 chunk)
    const int l_col = l_c4 << 3;        // 0, 8, 16, 24
    static constexpr int ROW_STEP = N_THREADS >> 2; // 32 (128 thr) or 64 (256 thr)

    float acc[N_TILES][4][4];
    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni)
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            acc[ni][mi][0] = acc[ni][mi][1] = acc[ni][mi][2] = acc[ni][mi][3] = 0.0f;

    auto issue_stage = [&](int stage, int k_off) {
        #pragma unroll
        for (int rb = 0; rb < BN_TOK; rb += ROW_STEP) {
            int sr = rb + l_row;
            if (sr < BN_TOK) {
                int g_n = n_base + sr;
                int r_safe = (g_n < N_k) ? g_n : 0;
                int src_bytes = (g_n < N_k) ? 16 : 0;
                int swz_col = (l_c4 ^ ((sr >> 1) & 3)) << 3;
                uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x[stage][sr][swz_col]));
                const void* src = &X_k[(size_t)r_safe * K_DIM + k_off + l_col];
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                             :: "r"(dst), "l"(src), "r"(src_bytes));
            }
        }
        #pragma unroll
        for (int rb = 0; rb < BM_OUT; rb += ROW_STEP) {
            int sr = rb + l_row;
            int g_m = m_base + sr;
            int swz_col = (l_c4 ^ ((sr >> 1) & 3)) << 3;
            uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[stage][sr][swz_col]));
            const void* src = &W_k[(size_t)g_m * K_DIM + k_off + l_col];
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         :: "r"(dst), "l"(src));
        }
        asm volatile("cp.async.commit_group;\n");
    };

    constexpr int NUM_K = K_DIM / BK;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        issue_stage(s, s * BK);
    }

    for (int kt = 0; kt < NUM_K; ++kt) {
        int cur = kt % STAGES;
        int next_kt = kt + (STAGES - 1);
        if (next_kt < NUM_K) {
            issue_stage(next_kt % STAGES, next_kt * BK);
            asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 1));
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            uint32_t b0[4], b1[4];
            #pragma unroll
            for (int mp = 0; mp < 2; ++mp) {
                int mr = wm * 32 + mp * 16 + ((lane >> 4) << 3) + (lane & 7);
                int mc4 = (ks >> 3) + ((lane >> 3) & 1);
                int swz_mc = (mc4 ^ ((mr >> 1) & 3)) << 3;
                uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w[cur][mr][swz_mc]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(b0[mp * 2]), "=r"(b1[mp * 2]), "=r"(b0[mp * 2 + 1]), "=r"(b1[mp * 2 + 1])
                    : "r"(s_addr)
                );
            }
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                int xr = wn * (N_TILES * 16) + ni * 16 + (lane & 15);
                int xc4 = (ks >> 3) + (lane >> 4);
                int swz_xc = (xc4 ^ ((xr >> 1) & 3)) << 3;
                uint32_t a0, a1, a2, a3;
                uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_x[cur][xr][swz_xc]));
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(s_addr)
                );
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[ni][mi][0]), "+f"(acc[ni][mi][1]), "+f"(acc[ni][mi][2]), "+f"(acc[ni][mi][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0[mi]), "r"(b1[mi])
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
        int r0 = n_base + wn * (N_TILES * 16) + ni * 16 + groupID;
        int r1 = r0 + 8;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int c_col = m_base + wm * 32 + mi * 8 + 2 * tid_in_group;
            if (r0 < N_k) {
                *reinterpret_cast<float2*>(&Y_k[(size_t)r0 * M_OUT + c_col]) = make_float2(acc[ni][mi][0], acc[ni][mi][1]);
            }
            if (r1 < N_k) {
                *reinterpret_cast<float2*>(&Y_k[(size_t)r1 * M_OUT + c_col]) = make_float2(acc[ni][mi][2], acc[ni][mi][3]);
            }
        }
    }
}

} // namespace lamq
