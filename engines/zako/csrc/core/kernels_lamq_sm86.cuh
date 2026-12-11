#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "lamq_rtr_common.hpp"

// Fast in-block power-of-2 Sylvester FWHT in shared memory (N = 512, 1024, or 2048; 256 threads).
template <int N>
__device__ __forceinline__ void d_fwht_smem(float* sm) {
    const int tid = threadIdx.x;
    for (int h = 1; h < N; h <<= 1) {
        const int step = h << 1;
        for (int idx = tid; idx < (N >> 1); idx += blockDim.x) {
            int blk = idx / h;
            int off = idx - blk * h;
            int i0  = blk * step + off;
            int i1  = i0 + h;
            float a = sm[i0];
            float b = sm[i1];
            sm[i0] = a + b;
            sm[i1] = a - b;
        }
        __syncthreads();
    }
    const float inv = rsqrtf((float)N);
    for (int i = tid; i < N; i += blockDim.x) {
        sm[i] *= inv;
    }
    __syncthreads();
}

// 1. Pre-rotate + reverse input X [B, 2048] (BF16) with shared layer gu_s_in [2048] (F32) -> xr_gu_rev [B, 2048] (F32).
// Grid: (B), Block: (256)
__global__ void k_lamq_rht_in_2048_rev(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ gu_s_in,
    float* __restrict__ xr_gu_rev,
    int B
) {
    const int t = blockIdx.x;
    if (t >= B) return;
    __shared__ float sm[2048];
    const __nv_bfloat16* xrow = X + (size_t)t * 2048;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        sm[i] = __bfloat162float(xrow[i]) * gu_s_in[i];
    }
    __syncthreads();
    d_fwht_smem<2048>(sm);
    float* dst = xr_gu_rev + (size_t)t * 2048;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        dst[i] = sm[2047 - i];
    }
}

// 2. Batched LAMQ MoE Gate+Up (rtr3/rtr4) on GPU for resident VRAM experts!
// Grid: (128, B * 8) -> 128 blocks per (tok, slot), each block = 8 warps (256 threads) computing 8 output rows!
// Wait: to keep 16 KB LUT in shared memory with max occupancy on sm_86 (48-100 KB smem/SM),
// 1 block of 256 threads (8 warps) loads lut[4096] (16 KB) ONCE and computes 32 rows (32 blocks/slot)!
// Grid: (32, B * 8), Block: (256)
__global__ void k_moe_gu_lamq_sm86(
    const float* __restrict__ xr_gu_rev,     // [B, 2048]
    const int* __restrict__ topk_ids,        // [B * 8]
    const uint8_t* const* __restrict__ exp_ptrs, // [256] (nullptr if not resident on GPU)
    const float* __restrict__ lut_rtr3,      // [4096]
    const float* __restrict__ lut_rtr4,      // [4096]
    float* __restrict__ gu_y_rot,            // [B * 8, 1024]
    int B
) {
    const int slot_idx = blockIdx.y;
    if (slot_idx >= B * 8) return;
    const int eid = topk_ids[slot_idx];
    if ((unsigned)eid >= 256u) return;
    const uint8_t* blob = exp_ptrs[eid];
    if (!blob) return;

    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const int gu_k = (int)hdr->gu_k;
    const int wpr  = (gu_k == 3) ? 192 : 256;
    const uint32_t* codes  = reinterpret_cast<const uint32_t*>(blob + hdr->gu_codes_off);
    const __half*   scales = reinterpret_cast<const __half*>(blob + hdr->gu_scales_off);
    const float*    g_lut  = (gu_k == 3) ? lut_rtr3 : lut_rtr4;

    const int tok  = slot_idx >> 3;
    const float* g_xrev = xr_gu_rev + (size_t)tok * 2048;

    __shared__ float s_lut[4096];
    __shared__ float s_x[2048];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = g_lut[i];
    }
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        s_x[i] = g_xrev[i];
    }
    __syncthreads();

    const float* xrev = s_x;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;

    // 16 blocks * 64 rows/block = 1024 rows; each warp handles 8 rows (2x fewer LUT reloads!)
    const int row_base = blockIdx.x * 32 + warp * 4;
    float* y_dst = gu_y_rot + (size_t)slot_idx * 1024;

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int r = row_base + rr;
        const uint32_t* row_u32 = codes + (size_t)r * wpr;
        float acc = 0.0f;
        if (gu_k == 3) {
            // 2048 cols / 32 lanes = 64 cols/lane; process 8 cols at a time (aligned to 24 bits!)
            for (int blk = 0; blk < 256; blk += 32) {
                int p = (blk + lane) * 8;
                int bp = p * 3;
                int wi = bp >> 5;
                int off = bp & 31;
                uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < 192) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
                uint64_t bits = w01 >> off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = fmaf(s_lut[(bits >> (j * 3)) & 4095u], xrev[p + j], acc);
                }
            }
        } else {
            for (int blk = 0; blk < 256; blk += 32) {
                int p = (blk + lane) * 8;
                int wi = p >> 3;
                uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < 256) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = fmaf(s_lut[(w01 >> (j * 4)) & 4095u], xrev[p + j], acc);
                }
            }
        }
        // Warp reduction
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
        }
        if (lane == 0) {
            y_dst[r] = acc * __half2float(scales[r]);
        }
    }
}

// 3. Fused GU output RHT (1024) + SiLU*up (512) + DN input RHT (512) + reverse -> xr_dn_rev [B*8, 512]
// Grid: (B * 8), Block: (256)
__global__ void k_moe_lamq_mid_rht(
    const float* __restrict__ gu_y_rot,          // [B*8, 1024]
    const int* __restrict__ topk_ids,            // [B*8]
    const uint8_t* const* __restrict__ exp_ptrs, // [256]
    float* __restrict__ xr_dn_rev,               // [B*8, 512]
    int B
) {
    const int slot_idx = blockIdx.x;
    if (slot_idx >= B * 8) return;
    const int eid = topk_ids[slot_idx];
    if ((unsigned)eid >= 256u) return;
    const uint8_t* blob = exp_ptrs[eid];
    if (!blob) return;

    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const uint8_t* gu_sout = blob + hdr->gu_sout_off;
    const uint8_t* dn_sin  = blob + hdr->dn_sin_off;

    __shared__ float sm[1024];
    const float* src = gu_y_rot + (size_t)slot_idx * 1024;
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
        sm[i] = src[i];
    }
    __syncthreads();
    d_fwht_smem<1024>(sm);

    // Apply gu_s_out, SiLU(gate)*up, and dn_s_in into sm[0..511]
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        float g = sm[i];
        float u = sm[512 + i];
        if (!((gu_sout[i >> 3] >> (i & 7)) & 1u)) g = -g;
        if (!((gu_sout[(512 + i) >> 3] >> ((512 + i) & 7)) & 1u)) u = -u;
        float mid = (g / (1.0f + expf(-g))) * u;
        if (!((dn_sin[i >> 3] >> (i & 7)) & 1u)) mid = -mid;
        sm[i] = mid;
    }
    __syncthreads();
    d_fwht_smem<512>(sm);

    float* dst = xr_dn_rev + (size_t)slot_idx * 512;
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        dst[i] = sm[511 - i];
    }
}

// 4. Batched LAMQ MoE Down (rtr3/rtr4) on GPU -> dn_y_rot [B*8, 2048]
// Grid: (64, B * 8), Block: (256) -> 64 blocks * 32 rows/block = 2048 rows
__global__ void k_moe_dn_lamq_sm86(
    const float* __restrict__ xr_dn_rev,         // [B*8, 512]
    const int* __restrict__ topk_ids,            // [B*8]
    const uint8_t* const* __restrict__ exp_ptrs, // [256]
    const float* __restrict__ lut_rtr3,          // [4096]
    const float* __restrict__ lut_rtr4,          // [4096]
    float* __restrict__ dn_y_rot,                // [B*8, 2048]
    int B
) {
    const int slot_idx = blockIdx.y;
    if (slot_idx >= B * 8) return;
    const int eid = topk_ids[slot_idx];
    if ((unsigned)eid >= 256u) return;
    const uint8_t* blob = exp_ptrs[eid];
    if (!blob) return;

    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const int dn_k = (int)hdr->dn_k;
    const int wpr  = (dn_k == 3) ? 48 : 64;
    const uint32_t* codes  = reinterpret_cast<const uint32_t*>(blob + hdr->dn_codes_off);
    const __half*   scales = reinterpret_cast<const __half*>(blob + hdr->dn_scales_off);
    const float*    g_lut  = (dn_k == 3) ? lut_rtr3 : lut_rtr4;

    const float* g_xrev = xr_dn_rev + (size_t)slot_idx * 512;

    __shared__ float s_lut[4096];
    __shared__ float s_x[512];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = g_lut[i];
    }
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_x[i] = g_xrev[i];
    }
    __syncthreads();

    const float* xrev = s_x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32 + warp * 4;
    float* y_dst = dn_y_rot + (size_t)slot_idx * 2048;

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int r = row_base + rr;
        const uint32_t* row_u32 = codes + (size_t)r * wpr;
        float acc = 0.0f;
        if (dn_k == 3) {
            // 512 cols / 8 = 64 chunks; 32 lanes -> 2 iterations!
            for (int blk = 0; blk < 64; blk += 32) {
                int p = (blk + lane) * 8;
                int bp = p * 3;
                int wi = bp >> 5;
                int off = bp & 31;
                uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < 48) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
                uint64_t bits = w01 >> off;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = fmaf(s_lut[(bits >> (j * 3)) & 4095u], xrev[p + j], acc);
                }
            }
        } else {
            for (int blk = 0; blk < 64; blk += 32) {
                int p = (blk + lane) * 8;
                int wi = p >> 3;
                uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < 64) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = fmaf(s_lut[(w01 >> (j * 4)) & 4095u], xrev[p + j], acc);
                }
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
        }
        if (lane == 0) {
            y_dst[r] = acc * __half2float(scales[r]);
        }
    }
}

// 5. Fused DN output RHT (2048) + s_out + router weight -> d_moe_out [B * 8, 2048] (F32)
// Grid: (B * 8), Block: (256)
__global__ void k_moe_lamq_dn_out_rht(
    const float* __restrict__ dn_y_rot,          // [B*8, 2048]
    const int* __restrict__ topk_ids,            // [B*8]
    const float* __restrict__ topk_w,            // [B*8]
    const uint8_t* const* __restrict__ exp_ptrs, // [256]
    float* __restrict__ d_moe_out,               // [B*8, 2048]
    int B
) {
    const int slot_idx = blockIdx.x;
    if (slot_idx >= B * 8) return;
    const int eid = topk_ids[slot_idx];
    if ((unsigned)eid >= 256u) return;
    const uint8_t* blob = exp_ptrs[eid];
    if (!blob) return;

    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const uint8_t* dn_sout = blob + hdr->dn_sout_off;
    const float w = topk_w[slot_idx];

    __shared__ float sm[2048];
    const float* src = dn_y_rot + (size_t)slot_idx * 2048;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        sm[i] = src[i];
    }
    __syncthreads();
    d_fwht_smem<2048>(sm);

    float* dst = d_moe_out + (size_t)slot_idx * 2048;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) {
        float v = sm[i];
        if (!((dn_sout[i >> 3] >> (i & 7)) & 1u)) v = -v;
        dst[i] = v * w;
    }
}

// 6. Group active expert slots by unique eid on GPU (zero CPU sync, CUDA Graph safe).
// Supports cb <= 32 (N = cb * 8 <= 256).
// Grid: (1), Block: (256)
__global__ void k_lamq_group_slots(
    const int* __restrict__ topk_ids, // [N]
    int N,
    int* __restrict__ grp_eids,       // [256]
    int* __restrict__ grp_counts,     // [256]
    int* __restrict__ grp_slots,      // [256 * 32]
    int* __restrict__ num_groups      // [1]
) {
    const int e = threadIdx.x;
    __shared__ int s_ids[256];
    __shared__ int s_ng;
    if (e == 0) s_ng = 0;
    if (e < N) s_ids[e] = topk_ids[e];
    __syncthreads();

    uint8_t my_slots[32];
    int cnt = 0;
    for (int s = 0; s < N; ++s) {
        if (s_ids[s] == e && cnt < 32) {
            my_slots[cnt++] = (uint8_t)s;
        }
    }
    if (cnt > 0) {
        int g = atomicAdd(&s_ng, 1);
        grp_eids[g] = e;
        grp_counts[g] = cnt;
        int* dst = grp_slots + g * 32;
        for (int k = 0; k < cnt; ++k) {
            dst[k] = (int)my_slots[k];
        }
    }
    __syncthreads();
    if (e == 0) *num_groups = s_ng;
}

// 7. Expert-Grouped Batched LAMQ MoE Gate+Up (rtr3/rtr4) for B > 1.
// Reads each unique expert ONCE from VRAM/UVA and reuses decoded weights across all tokens hitting eid!
// Grid: (32, min(256, cb * 8)), Block: (256)
__global__ void k_moe_gu_lamq_grouped_sm86(
    const float* __restrict__ xr_gu_rev,         // [B, 2048]
    const int* __restrict__ grp_eids,            // [256]
    const int* __restrict__ grp_counts,          // [256]
    const int* __restrict__ grp_slots,           // [256 * 32]
    const int* __restrict__ num_groups,          // [1]
    const uint8_t* const* __restrict__ exp_ptrs, // [256]
    const float* __restrict__ lut_rtr3,          // [4096]
    const float* __restrict__ lut_rtr4,          // [4096]
    float* __restrict__ gu_y_rot                 // [B * 8, 1024]
) {
    const int g = blockIdx.y;
    if (g >= *num_groups) return;
    const int eid = grp_eids[g];
    if ((unsigned)eid >= 256u) return;
    const uint8_t* blob = exp_ptrs[eid];
    if (!blob) return;

    const int cnt = grp_counts[g];
    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const int gu_k = (int)hdr->gu_k;
    const int wpr  = (gu_k == 3) ? 192 : 256;
    const uint32_t* codes  = reinterpret_cast<const uint32_t*>(blob + hdr->gu_codes_off);
    const __half*   scales = reinterpret_cast<const __half*>(blob + hdr->gu_scales_off);
    const float*    g_lut  = (gu_k == 3) ? lut_rtr3 : lut_rtr4;

    __shared__ float s_lut[4096];
    __shared__ int   s_slots[32];
    __shared__ int   s_toks[32];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = g_lut[i];
    }
    if (threadIdx.x < cnt) {
        int sl = grp_slots[g * 32 + threadIdx.x];
        s_slots[threadIdx.x] = sl;
        s_toks[threadIdx.x]  = sl >> 3;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32 + warp * 4;

    for (int k0 = 0; k0 < cnt; k0 += 8) {
        const int kcnt = (cnt - k0 < 8) ? (cnt - k0) : 8;
        const float* xptrs[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            xptrs[k] = (k < kcnt) ? (xr_gu_rev + (size_t)s_toks[k0 + k] * 2048) : xr_gu_rev;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = row_base + rr;
            const uint32_t* row_u32 = codes + (size_t)r * wpr;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (gu_k == 3) {
                for (int blk = 0; blk < 256; blk += 32) {
                    int p = (blk + lane) * 8;
                    int bp = p * 3;
                    int wi = bp >> 5;
                    int off = bp & 31;
                    uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < 192) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
                    uint64_t bits = w01 >> off;
                    float wv[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wv[j] = s_lut[(bits >> (j * 3)) & 4095u];
                    for (int k = 0; k < kcnt; ++k) {
                        const float* xr = xptrs[k] + p;
                        float a = acc[k];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) a = fmaf(wv[j], xr[j], a);
                        acc[k] = a;
                    }
                }
            } else {
                for (int blk = 0; blk < 256; blk += 32) {
                    int p = (blk + lane) * 8;
                    int wi = p >> 3;
                    uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < 256) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
                    float wv[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wv[j] = s_lut[(w01 >> (j * 4)) & 4095u];
                    for (int k = 0; k < kcnt; ++k) {
                        const float* xr = xptrs[k] + p;
                        float a = acc[k];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) a = fmaf(wv[j], xr[j], a);
                        acc[k] = a;
                    }
                }
            }
            const float sc = __half2float(scales[r]);
            for (int k = 0; k < kcnt; ++k) {
                float a = acc[k];
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    a += __shfl_down_sync(0xFFFFFFFFu, a, offset);
                }
                if (lane == 0) {
                    gu_y_rot[(size_t)s_slots[k0 + k] * 1024 + r] = a * sc;
                }
            }
        }
    }
}

// 8. Expert-Grouped Batched LAMQ MoE Down (rtr3/rtr4) for B > 1.
// Grid: (64, min(256, cb * 8)), Block: (256)
__global__ void k_moe_dn_lamq_grouped_sm86(
    const float* __restrict__ xr_dn_rev,         // [B * 8, 512]
    const int* __restrict__ grp_eids,            // [256]
    const int* __restrict__ grp_counts,          // [256]
    const int* __restrict__ grp_slots,           // [256 * 32]
    const int* __restrict__ num_groups,          // [1]
    const uint8_t* const* __restrict__ exp_ptrs, // [256]
    const float* __restrict__ lut_rtr3,          // [4096]
    const float* __restrict__ lut_rtr4,          // [4096]
    float* __restrict__ dn_y_rot                 // [B * 8, 2048]
) {
    const int g = blockIdx.y;
    if (g >= *num_groups) return;
    const int eid = grp_eids[g];
    if ((unsigned)eid >= 256u) return;
    const uint8_t* blob = exp_ptrs[eid];
    if (!blob) return;

    const int cnt = grp_counts[g];
    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const int dn_k = (int)hdr->dn_k;
    const int wpr  = (dn_k == 3) ? 48 : 64;
    const uint32_t* codes  = reinterpret_cast<const uint32_t*>(blob + hdr->dn_codes_off);
    const __half*   scales = reinterpret_cast<const __half*>(blob + hdr->dn_scales_off);
    const float*    g_lut  = (dn_k == 3) ? lut_rtr3 : lut_rtr4;

    __shared__ float s_lut[4096];
    __shared__ int   s_slots[32];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        s_lut[i] = g_lut[i];
    }
    if (threadIdx.x < cnt) {
        s_slots[threadIdx.x] = grp_slots[g * 32 + threadIdx.x];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = blockIdx.x * 32 + warp * 4;

    for (int k0 = 0; k0 < cnt; k0 += 8) {
        const int kcnt = (cnt - k0 < 8) ? (cnt - k0) : 8;
        const float* xptrs[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            xptrs[k] = (k < kcnt) ? (xr_dn_rev + (size_t)s_slots[k0 + k] * 512) : xr_dn_rev;
        }
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = row_base + rr;
            const uint32_t* row_u32 = codes + (size_t)r * wpr;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (dn_k == 3) {
                for (int blk = 0; blk < 64; blk += 32) {
                    int p = (blk + lane) * 8;
                    int bp = p * 3;
                    int wi = bp >> 5;
                    int off = bp & 31;
                    uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < 48) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
                    uint64_t bits = w01 >> off;
                    float wv[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wv[j] = s_lut[(bits >> (j * 3)) & 4095u];
                    for (int k = 0; k < kcnt; ++k) {
                        const float* xr = xptrs[k] + p;
                        float a = acc[k];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) a = fmaf(wv[j], xr[j], a);
                        acc[k] = a;
                    }
                }
            } else {
                for (int blk = 0; blk < 64; blk += 32) {
                    int p = (blk + lane) * 8;
                    int wi = p >> 3;
                    uint64_t w01 = (uint64_t)row_u32[wi] | ((wi + 1 < 64) ? ((uint64_t)row_u32[wi + 1] << 32) : 0ULL);
                    float wv[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wv[j] = s_lut[(w01 >> (j * 4)) & 4095u];
                    for (int k = 0; k < kcnt; ++k) {
                        const float* xr = xptrs[k] + p;
                        float a = acc[k];
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) a = fmaf(wv[j], xr[j], a);
                        acc[k] = a;
                    }
                }
            }
            const float sc = __half2float(scales[r]);
            for (int k = 0; k < kcnt; ++k) {
                float a = acc[k];
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    a += __shfl_down_sync(0xFFFFFFFFu, a, offset);
                }
                if (lane == 0) {
                    dn_y_rot[(size_t)s_slots[k0 + k] * 2048 + r] = a * sc;
                }
            }
        }
    }
}
