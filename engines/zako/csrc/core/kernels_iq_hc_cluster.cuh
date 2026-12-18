#pragma once
// 2-CTA Cluster Split-K Hyper-Connections Down+Inject Kernels (sm_120a / sm_121a DSMEM).
// Eliminates global d_hc_part4 ([4, B, 260] FP32) partial-sum traffic by splitting K=8192
// across a 2-CTA threadblock cluster and performing an explicit mapa.shared::cluster
// DSMEM reduce-scatter directly into down_bf ([B, 256] BF16), down_q8 ([B, 8] Q8_1),
// and inj_out ([B, 4] FP32) in a single kernel launch.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace q4iq {

// Compile-time check: true iff NVCC targets at least one Blackwell (sm_120+) architecture.
constexpr bool hc_cluster2_compiled_sm120() {
#if defined(__CUDA_ARCH_LIST__)
    constexpr int arches[] = { __CUDA_ARCH_LIST__ };
    for (int a : arches) {
        if (a >= 1200) return true;
    }
    return false;
#else
    return false;
#endif
}

// Production dispatch gate for 2-CTA Cluster Split-K HC DSMEM kernel (eliminates d_hc_part4 traffic).
// Requires sm_120a/sm_121a (__CUDA_ARCH__ >= 1200 + runtime CC >= 12.0), B in [16, 64]
// (prefill / spec-verify sweet spot), s8tc_packed weight, valid Q8_1 input, exact HC shape
// (N = HC_LOW_RANK + HC_COUNT = 260), and K divisible by 64 (even Q8_1 blocks across 2 cluster CTAs).
inline bool can_use_hc_down_inj_cluster2(
    int gpu_sm_major, int B, int N, int K, bool is_s8tc, bool has_x_q8
) {
    if constexpr (!hc_cluster2_compiled_sm120()) {
        (void)gpu_sm_major; (void)B; (void)N; (void)K; (void)is_s8tc; (void)has_x_q8;
        return false;
    } else {
        return gpu_sm_major >= 12 &&
               B >= 16 && B <= 64 &&
               is_s8tc && has_x_q8 &&
               N == (HC_LOW_RANK + HC_COUNT) &&
               K > 0 && (K & 63) == 0;
    }
}

__device__ __forceinline__ float dsmem_load_f32(const float* local_smem_ptr, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint32_t local_addr = static_cast<uint32_t>(__cvta_generic_to_shared(local_smem_ptr));
    float val;
    asm volatile(
        "{\n\t"
        ".reg .u32 r_addr;\n\t"
        "mapa.shared::cluster.u32 r_addr, %1, %2;\n\t"
        "ld.shared::cluster.f32 %0, [r_addr];\n\t"
        "}"
        : "=f"(val)
        : "r"(local_addr), "r"(peer_rank)
    );
    return val;
#else
    (void)peer_rank;
    return *local_smem_ptr;
#endif
}

// ============================================================================
// 1. 1-Launch 32-Row 2-CTA Cluster Split-K: down_bf + down_q8 + inj_out
//    Each 2-CTA cluster owns 32 rows (2 x 16-row s8tc tiles = 1 Q8_1 block)
//    and splits K=8192 across rank 0 ([0..127]) and rank 1 ([128..255]).
//    DSMEM reduce-scatter distributes tokens across rank 0 (even t) and rank 1 (odd t),
//    allowing warp-level Q8_1 quantization in the same launch (0 d_hc_part4 traffic).
// ============================================================================

template<int GTYPE>
__global__ void __launch_bounds__(256)
k_hc_down_inj_q8_cluster2_b1(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ down_bf, // [1, 256]
    block_q8_1* __restrict__ down_q8,    // [1, 8] (nullable)
    float* __restrict__ inj_out,         // [1, 4] (nullable)
    int N, int K,
    int down_dim = HC_LOW_RANK,
    float inv_n_streams = 1.0f / (float)HC_COUNT
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const uint32_t rank = cluster.block_rank(); // 0 or 1
    const uint32_t peer = rank ^ 1u;

    const int pair_idx = blockIdx.x >> 1; // 0..8 (each covers 32 rows = 2 tiles)
    const int tile0    = pair_idx * 2;
    const int tile1    = tile0 + 1;
    const int row_base = pair_idx * 32;
    if (row_base >= N) return;
    const bool has_t1 = (tile1 * 16 < N);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int gth  = lane & 3;

    const int n_blks      = K >> 5;
    const int blks_per_ct = n_blks >> 1;
    const int blk_start   = (int)rank * blks_per_ct;
    const int blk_end     = blk_start + blks_per_ct;

    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp0  = W_tiles + (size_t)tile0 * n_blks * TB;
    const uint8_t* tp1  = has_t1 ? (W_tiles + (size_t)tile1 * n_blks * TB) : nullptr;

    float a0_0 = 0.0f, a0_2 = 0.0f;
    float a1_0 = 0.0f, a1_2 = 0.0f;
    for (int blk = blk_start + wid; blk < blk_end; blk += 8) {
        mma_packed_tile_step_b1<GTYPE>(tp0 + (size_t)blk * TB, X_q8, blk, lane, gid, gth, a0_0, a0_2);
        if (has_t1) {
            mma_packed_tile_step_b1<GTYPE>(tp1 + (size_t)blk * TB, X_q8, blk, lane, gid, gth, a1_0, a1_2);
        }
    }

    __shared__ float sm[8][32];
    __shared__ float s_part[32];
    if (gth == 0) {
        sm[wid][gid     ] = a0_0;
        sm[wid][gid +  8] = a0_2;
        sm[wid][gid + 16] = a1_0;
        sm[wid][gid + 24] = a1_2;
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        int lr = threadIdx.x;
        s_part[lr] = ((sm[0][lr] + sm[1][lr]) + (sm[2][lr] + sm[3][lr]))
                   + ((sm[4][lr] + sm[5][lr]) + (sm[6][lr] + sm[7][lr]));
    }
    cluster.sync();

    // Rank 0 warp 0 owns all 32 lanes -> full Q8_1 block in 1 warp!
    if (rank == 0u && wid == 0) {
        int gr = row_base + lane;
        if (row_base < down_dim) {
            float raw = s_part[lane] + dsmem_load_f32(&s_part[lane], peer);
            float v   = silu_f32(raw * inv_n_streams);
            __nv_bfloat16 vb = __float2bfloat16(v);
            down_bf[gr] = vb;
            if (down_q8 != nullptr) {
                v = __bfloat162float(vb);
                float amax = warp_reduce_max(fabsf(v));
                float d    = amax * (1.0f / 127.0f);
                int q      = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
                int sum_q  = q;
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
                block_q8_1* dst = down_q8 + pair_idx;
                dst->qs[lane] = (int8_t)q;
                if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
            }
        } else if (gr < N && inj_out != nullptr) {
            float raw = s_part[lane] + dsmem_load_f32(&s_part[lane], peer);
            inj_out[gr - down_dim] = 2.0f * sigmoid_f32(raw * inv_n_streams);
        }
    }
    cluster.sync();
#else
    (void)W_tiles; (void)X_q8; (void)down_bf; (void)down_q8; (void)inj_out;
    (void)N; (void)K; (void)down_dim; (void)inv_n_streams;
#endif
}

template<int GTYPE, int BT>
__global__ void __launch_bounds__(256)
k_hc_down_inj_q8_cluster2(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ down_bf, // [active_B, 256]
    block_q8_1* __restrict__ down_q8,    // [active_B, 8] (nullable)
    float* __restrict__ inj_out,         // [active_B, 4] (nullable)
    int N, int K, int active_B,
    int down_dim = HC_LOW_RANK,
    float inv_n_streams = 1.0f / (float)HC_COUNT
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const uint32_t rank = cluster.block_rank(); // 0 or 1
    const uint32_t peer = rank ^ 1u;

    const int b_off = blockIdx.z * (BT * 8);
    if (b_off >= active_B) return;
    const int loc_B = min(BT * 8, active_B - b_off);

    const int pair_idx = blockIdx.x >> 1;
    const int tile0    = pair_idx * 2;
    const int tile1    = tile0 + 1;
    const int row_base = pair_idx * 32;
    if (row_base >= N) return;
    const bool has_t1 = (tile1 * 16 < N);

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int gth  = lane & 3;

    const int n_blks      = K >> 5;
    const int blks_per_ct = n_blks >> 1;
    const int blk_start   = (int)rank * blks_per_ct;
    const int blk_end     = blk_start + blks_per_ct;

    constexpr size_t TB     = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp0      = W_tiles + (size_t)tile0 * n_blks * TB;
    const uint8_t* tp1      = has_t1 ? (W_tiles + (size_t)tile1 * n_blks * TB) : nullptr;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc0[BT][4];
    float acc1[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc0[bt][0] = acc0[bt][1] = acc0[bt][2] = acc0[bt][3] = 0.0f;
        acc1[bt][0] = acc1[bt][1] = acc1[bt][2] = acc1[bt][3] = 0.0f;
    }

    for (int blk = blk_start + wid; blk < blk_end; blk += 8) {
        mma_packed_tile_step<GTYPE, BT>(tp0 + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc0);
        if (has_t1) {
            mma_packed_tile_step<GTYPE, BT>(tp1 + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc1);
        }
    }

    __shared__ float sm[8][32][8];
    __shared__ float s_part[8][32]; // [token 0..7][row 0..31] for coalesced warp access!

    const int inj_dim = N - down_dim;
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int b_base = bt * 8;
        const int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid     ][t0] = acc0[bt][0]; sm[wid][gid     ][t1] = acc0[bt][1];
        sm[wid][gid +  8][t0] = acc0[bt][2]; sm[wid][gid +  8][t1] = acc0[bt][3];
        sm[wid][gid + 16][t0] = acc1[bt][0]; sm[wid][gid + 16][t1] = acc1[bt][1];
        sm[wid][gid + 24][t0] = acc1[bt][2]; sm[wid][gid + 24][t1] = acc1[bt][3];
        __syncthreads();

        // 256 threads reduce 32 rows x 8 tokens -> s_part[t][lr]
        {
            int t  = threadIdx.x >> 5;
            int lr = threadIdx.x & 31;
            s_part[t][lr] = ((sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]))
                          + ((sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]));
        }
        cluster.sync();

        // DSMEM reduce-scatter across tokens:
        // Rank 0 warps 0..3 own tokens t = 0, 2, 4, 6; Rank 1 warps 0..3 own t = 1, 3, 5, 7.
        if (wid < 4) {
            int t  = wid * 2 + (int)rank;
            int gt = b_base + t;
            if (gt < loc_B) {
                int gb = b_off + gt;
                int gr = row_base + lane;
                if (row_base < down_dim) {
                    float raw = s_part[t][lane] + dsmem_load_f32(&s_part[t][lane], peer);
                    float v   = silu_f32(raw * inv_n_streams);
                    __nv_bfloat16 vb = __float2bfloat16(v);
                    down_bf[(size_t)gb * down_dim + gr] = vb;
                    if (down_q8 != nullptr) {
                        v = __bfloat162float(vb);
                        float amax = warp_reduce_max(fabsf(v));
                        float d    = amax * (1.0f / 127.0f);
                        int q      = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
                        int sum_q  = q;
                        #pragma unroll
                        for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
                        block_q8_1* dst = down_q8 + (size_t)gb * (down_dim >> 5) + pair_idx;
                        dst->qs[lane] = (int8_t)q;
                        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
                    }
                } else if (gr < N && inj_out != nullptr) {
                    float raw = s_part[t][lane] + dsmem_load_f32(&s_part[t][lane], peer);
                    inj_out[(size_t)gb * inj_dim + (gr - down_dim)] = 2.0f * sigmoid_f32(raw * inv_n_streams);
                }
            }
        }
        cluster.sync();
    }
#else
    (void)W_tiles; (void)X_q8; (void)down_bf; (void)down_q8; (void)inj_out;
    (void)N; (void)K; (void)active_B; (void)down_dim; (void)inv_n_streams;
#endif
}

// ============================================================================
// 2. 1-Launch 16-Row 2-CTA Cluster Split-K: down_bf + inj_out (no Q8_1)
//    Higher CTA count (34 CTAs at B=1..8) for BF16-TC prefill path (!need_dense_q8).
// ============================================================================

template<int GTYPE>
__global__ void __launch_bounds__(256)
k_hc_down_inj_bf16_cluster2_b1(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ down_bf,
    float* __restrict__ inj_out,
    int N, int K,
    int down_dim = HC_LOW_RANK,
    float inv_n_streams = 1.0f / (float)HC_COUNT
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const uint32_t rank = cluster.block_rank();
    const uint32_t peer = rank ^ 1u;

    const int tile_idx = blockIdx.x >> 1;
    const int row0     = tile_idx * 16;
    if (row0 >= N) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int gth  = lane & 3;

    const int n_blks      = K >> 5;
    const int blks_per_ct = n_blks >> 1;
    const int blk_start   = (int)rank * blks_per_ct;
    const int blk_end     = blk_start + blks_per_ct;

    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp   = W_tiles + (size_t)tile_idx * n_blks * TB;

    float acc0 = 0.0f, acc2 = 0.0f;
    for (int blk = blk_start + wid; blk < blk_end; blk += 8) {
        mma_packed_tile_step_b1<GTYPE>(tp + (size_t)blk * TB, X_q8, blk, lane, gid, gth, acc0, acc2);
    }

    __shared__ float sm[8][16];
    __shared__ float s_part[16];
    if (gth == 0) {
        sm[wid][gid    ] = acc0;
        sm[wid][gid + 8] = acc2;
    }
    __syncthreads();

    if (threadIdx.x < 16) {
        int lr = threadIdx.x;
        s_part[lr] = ((sm[0][lr] + sm[1][lr]) + (sm[2][lr] + sm[3][lr]))
                   + ((sm[4][lr] + sm[5][lr]) + (sm[6][lr] + sm[7][lr]));
    }
    cluster.sync();

    if (threadIdx.x < 8) {
        int lr = (int)(rank * 8u) + threadIdx.x;
        int gr = row0 + lr;
        if (gr < N) {
            float raw    = s_part[lr] + dsmem_load_f32(&s_part[lr], peer);
            float scaled = raw * inv_n_streams;
            if (gr < down_dim) {
                down_bf[gr] = __float2bfloat16(silu_f32(scaled));
            } else if (inj_out != nullptr) {
                inj_out[gr - down_dim] = 2.0f * sigmoid_f32(scaled);
            }
        }
    }
    cluster.sync();
#else
    (void)W_tiles; (void)X_q8; (void)down_bf; (void)inj_out;
    (void)N; (void)K; (void)down_dim; (void)inv_n_streams;
#endif
}

template<int GTYPE, int BT>
__global__ void __launch_bounds__(256)
k_hc_down_inj_bf16_cluster2(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ down_bf,
    float* __restrict__ inj_out,
    int N, int K, int active_B,
    int down_dim = HC_LOW_RANK,
    float inv_n_streams = 1.0f / (float)HC_COUNT
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const uint32_t rank = cluster.block_rank();
    const uint32_t peer = rank ^ 1u;

    const int b_off = blockIdx.z * (BT * 8);
    if (b_off >= active_B) return;
    const int loc_B = min(BT * 8, active_B - b_off);

    const int tile_idx = blockIdx.x >> 1;
    const int row0     = tile_idx * 16;
    if (row0 >= N) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int gth  = lane & 3;

    const int n_blks      = K >> 5;
    const int blks_per_ct = n_blks >> 1;
    const int blk_start   = (int)rank * blks_per_ct;
    const int blk_end     = blk_start + blks_per_ct;

    constexpr size_t TB     = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp       = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;
    }

    for (int blk = blk_start + wid; blk < blk_end; blk += 8) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[8][16][8];
    __shared__ float s_part[16][8];

    const int inj_dim = N - down_dim;
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        const int b_base = bt * 8;
        const int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();

        if (threadIdx.x < 128) {
            int lr = threadIdx.x >> 3;
            int t  = threadIdx.x & 7;
            s_part[lr][t] = ((sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]))
                          + ((sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]));
        }
        cluster.sync();

        if (threadIdx.x < 64) {
            int lr = (int)(rank * 8u) + (threadIdx.x >> 3);
            int t  = threadIdx.x & 7;
            int gr = row0 + lr;
            int gt = b_base + t;
            if (gr < N && gt < loc_B) {
                float raw    = s_part[lr][t] + dsmem_load_f32(&s_part[lr][t], peer);
                float scaled = raw * inv_n_streams;
                int gb = b_off + gt;
                if (gr < down_dim) {
                    down_bf[(size_t)gb * down_dim + gr] = __float2bfloat16(silu_f32(scaled));
                } else if (inj_out != nullptr) {
                    inj_out[(size_t)gb * inj_dim + (gr - down_dim)] = 2.0f * sigmoid_f32(scaled);
                }
            }
        }
        cluster.sync();
    }
#else
    (void)W_tiles; (void)X_q8; (void)down_bf; (void)inj_out;
    (void)N; (void)K; (void)active_B; (void)down_dim; (void)inv_n_streams;
#endif
}

template<typename KernelT, typename... Args>
inline cudaError_t launch_cluster2_ex(
    KernelT kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args
) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

// Unified launcher matching run_layer_hc_down_inj semantics (1 single kernel launch!).
template<int GTYPE>
inline cudaError_t launch_hc_down_inj_cluster2(
    const uint8_t* W_tiles,
    const block_q8_1* X_q8,
    __nv_bfloat16* down_bf,
    block_q8_1* down_q8,
    float* inj_out,
    int N, int K, int B,
    cudaStream_t stream = 0
) {
    if (down_q8 != nullptr) {
        const int n_pairs = (N + 31) >> 5;
        if (B == 1) {
            return launch_cluster2_ex(
                k_hc_down_inj_q8_cluster2_b1<GTYPE>,
                dim3(2 * n_pairs, 1, 1), dim3(256, 1, 1), stream,
                W_tiles, X_q8, down_bf, down_q8, inj_out, N, K,
                HC_LOW_RANK, 1.0f / (float)HC_COUNT);
        } else {
            constexpr int BT = 1;
            int gz = (B + BT * 8 - 1) / (BT * 8);
            return launch_cluster2_ex(
                k_hc_down_inj_q8_cluster2<GTYPE, BT>,
                dim3(2 * n_pairs, 1, gz), dim3(256, 1, 1), stream,
                W_tiles, X_q8, down_bf, down_q8, inj_out, N, K, B,
                HC_LOW_RANK, 1.0f / (float)HC_COUNT);
        }
    } else {
        const int n_tiles = (N + 15) >> 4;
        if (B == 1) {
            return launch_cluster2_ex(
                k_hc_down_inj_bf16_cluster2_b1<GTYPE>,
                dim3(2 * n_tiles, 1, 1), dim3(256, 1, 1), stream,
                W_tiles, X_q8, down_bf, inj_out, N, K,
                HC_LOW_RANK, 1.0f / (float)HC_COUNT);
        } else if (B <= 32) {
            constexpr int BT = 1;
            int gz = (B + BT * 8 - 1) / (BT * 8);
            return launch_cluster2_ex(
                k_hc_down_inj_bf16_cluster2<GTYPE, BT>,
                dim3(2 * n_tiles, 1, gz), dim3(256, 1, 1), stream,
                W_tiles, X_q8, down_bf, inj_out, N, K, B,
                HC_LOW_RANK, 1.0f / (float)HC_COUNT);
        } else {
            constexpr int BT = 2;
            int gz = (B + BT * 8 - 1) / (BT * 8);
            return launch_cluster2_ex(
                k_hc_down_inj_bf16_cluster2<GTYPE, BT>,
                dim3(2 * n_tiles, 1, gz), dim3(256, 1, 1), stream,
                W_tiles, X_q8, down_bf, inj_out, N, K, B,
                HC_LOW_RANK, 1.0f / (float)HC_COUNT);
        }
    }
}

} // namespace q4iq
