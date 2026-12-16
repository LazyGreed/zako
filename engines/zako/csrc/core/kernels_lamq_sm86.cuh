#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "lamq_rtr_common.hpp"

// Fast in-block power-of-2 Sylvester FWHT (N = 512, 1024, or 2048; 256 threads).
// First 6-8 stages run register-resident (intra-thread + warp __shfl_xor_sync) with zero barriers;
// only the top 3 inter-warp stages touch shared memory (4 __syncthreads total vs 9-11).
template <int N>
__device__ __forceinline__ void d_fwht_smem(float* sm) {
    static_assert(N == 512 || N == 1024 || N == 2048, "d_fwht_smem supports N=512,1024,2048");
    constexpr int E = N / 256; // 2, 4, or 8 contiguous elements per thread
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int base = tid * E;

    float v[E];
    #pragma unroll
    for (int j = 0; j < E; ++j) v[j] = sm[base + j];

    // Intra-thread butterfly stages: h = 1, (2), (4)
    #pragma unroll
    for (int j = 0; j < E; j += 2) {
        float a = v[j], b = v[j + 1];
        v[j]     = a + b;
        v[j + 1] = a - b;
    }
    if constexpr (E >= 4) {
        #pragma unroll
        for (int j = 0; j < E; j += 4) {
            float a0 = v[j],     b0 = v[j + 2];
            float a1 = v[j + 1], b1 = v[j + 3];
            v[j]     = a0 + b0; v[j + 2] = a0 - b0;
            v[j + 1] = a1 + b1; v[j + 3] = a1 - b1;
        }
    }
    if constexpr (E >= 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = v[j], b = v[j + 4];
            v[j]     = a + b;
            v[j + 4] = a - b;
        }
    }

    // Intra-warp butterfly stages: s = 1, 2, 4, 8, 16 (5 stages, zero barriers)
    #pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const bool is_hi = (lane & s) != 0;
        #pragma unroll
        for (int j = 0; j < E; ++j) {
            float other = __shfl_xor_sync(0xFFFFFFFFu, v[j], s);
            v[j] = is_hi ? (other - v[j]) : (v[j] + other);
        }
    }

    #pragma unroll
    for (int j = 0; j < E; ++j) sm[base + j] = v[j];
    __syncthreads();

    // Remaining 3 inter-warp stages in shared memory: h = 32*E, 64*E, 128*E
    #pragma unroll
    for (int h = 32 * E; h < N; h <<= 1) {
        const int step = h << 1;
        for (int idx = tid; idx < (N >> 1); idx += 256) {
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
    for (int i = tid; i < N; i += 256) {
        sm[i] *= inv;
    }
    __syncthreads();
}

// Vectorized float4 copy into shared memory (N_FLOATS must be multiple of 1024 for 256 threads)
template <int N_FLOATS>
__device__ __forceinline__ void d_load_smem_f4(float* __restrict__ dst, const float* __restrict__ src) {
    float4* dst4 = reinterpret_cast<float4*>(dst);
    const float4* src4 = reinterpret_cast<const float4*>(src);
    constexpr int N4 = N_FLOATS >> 2;
    #pragma unroll
    for (int i = threadIdx.x; i < N4; i += 256) {
        dst4[i] = __ldg(src4 + i);
    }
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

// 2. Batched LAMQ MoE Gate+Up (rtr3/rtr4) on GPU for resident VRAM/UVA experts!
// Supports dynamic gridDim.x (divides 1024 rows across gridDim.x blocks -> fewer LUT/x reloads!).
// Software-pipelined coalesced warp-shuffle loads overlap PCIe/GDDR6 latency with LUT+FMA compute.
// Grid: (G_X, B * 8) where 1024 % (G_X * 8) == 0, Block: (256)
__global__ void __launch_bounds__(256, 3) k_moe_gu_lamq_sm86(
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

    __shared__ float    s_lut[4096];
    __shared__ float    s_x[2048];
    __shared__ uint32_t s_rows[8][260]; // 100% 128B-aligned uint4 row staging per warp
    d_load_smem_f4<4096>(s_lut, g_lut);
    d_load_smem_f4<2048>(s_x, g_xrev);
    __syncthreads();

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;

    const int rows_per_block = 1024 / gridDim.x;
    const int rows_per_warp  = rows_per_block >> 3;
    const int row_base = blockIdx.x * rows_per_block + warp * rows_per_warp;
    float* y_dst = gu_y_rot + (size_t)slot_idx * 1024;

    uint32_t* my_row  = s_rows[warp];
    uint4*    my_row4 = reinterpret_cast<uint4*>(my_row);
    if (lane == 0) my_row[wpr] = 0u;

    const int rel_wi = (lane * 24) >> 5;
    const int off3   = (lane * 24) & 31;

    // Prologue: 100% 128B-aligned coalesced uint4 prefetch of row 0
    const uint4* src0 = reinterpret_cast<const uint4*>(codes + (size_t)row_base * wpr);
    uint4 p0 = (rows_per_warp > 0) ? __ldg(src0 + lane) : make_uint4(0, 0, 0, 0);
    uint4 p1 = (rows_per_warp > 0 && (gu_k == 4 || lane < 16)) ? __ldg(src0 + 32 + lane) : make_uint4(0, 0, 0, 0);

    for (int rr = 0; rr < rows_per_warp; ++rr) {
        const int r = row_base + rr;
        my_row4[lane] = p0;
        if (gu_k == 4 || lane < 16) my_row4[32 + lane] = p1;
        __syncwarp();

        // Cross-row software pipeline: issue next row's PCIe/GDDR6 uint4 loads before compute
        if (rr + 1 < rows_per_warp) {
            const uint4* src_nxt = reinterpret_cast<const uint4*>(codes + (size_t)(r + 1) * wpr);
            p0 = __ldg(src_nxt + lane);
            if (gu_k == 4 || lane < 16) p1 = __ldg(src_nxt + 32 + lane);
        }

        float acc = 0.0f;
        if (gu_k == 3) {
            #pragma unroll
            for (int blk = 0; blk < 256; blk += 32) {
                const int base_w = (blk >> 2) * 3 + rel_wi;
                uint32_t w0 = my_row[base_w];
                uint32_t w1 = my_row[base_w + 1];
                uint64_t bits = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> off3;
                const int p = (blk + lane) * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = fmaf(s_lut[(bits >> (j * 3)) & 4095u], s_x[p + j], acc);
                }
            }
        } else {
            #pragma unroll
            for (int blk = 0; blk < 256; blk += 32) {
                const int wi = blk + lane;
                uint32_t w0 = my_row[wi];
                uint32_t w1 = my_row[wi + 1];
                uint64_t w01 = (uint64_t)w0 | ((uint64_t)w1 << 32);
                const int p = (blk + lane) * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc = fmaf(s_lut[(w01 >> (j * 4)) & 4095u], s_x[p + j], acc);
                }
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
        }
        if (lane == 0) {
            y_dst[r] = acc * __half2float(__ldg(scales + r));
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
    d_load_smem_f4<1024>(sm, gu_y_rot + (size_t)slot_idx * 1024);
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
// Supports dynamic gridDim.x (divides 2048 rows across gridDim.x blocks -> fewer LUT/x reloads!).
// Issues BOTH blk=0 and blk=32 coalesced loads upfront per row to overlap PCIe/GDDR6 latency!
// Grid: (G_X, B * 8) where 2048 % (G_X * 8) == 0, Block: (256)
__global__ void __launch_bounds__(256, 4) k_moe_dn_lamq_sm86(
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

    __shared__ float    s_lut[4096];
    __shared__ float    s_x[512];
    __shared__ uint32_t s_rows[8][132]; // 2 rows per warp (96 or 128 u32 + guard)
    d_load_smem_f4<4096>(s_lut, g_lut);
    if (threadIdx.x < 128) {
        reinterpret_cast<float4*>(s_x)[threadIdx.x] = __ldg(reinterpret_cast<const float4*>(g_xrev) + threadIdx.x);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int rows_per_block = 2048 / gridDim.x;
    const int rows_per_warp  = rows_per_block >> 3;
    const int row_base = blockIdx.x * rows_per_block + warp * rows_per_warp;
    float* y_dst = dn_y_rot + (size_t)slot_idx * 2048;

    uint32_t* my_row  = s_rows[warp];
    uint4*    my_row4 = reinterpret_cast<uint4*>(my_row);
    const int n4_pair = (dn_k == 3) ? 24 : 32; // 2 rows = 384B (3 lines) or 512B (4 lines)

    const int rel_wi = (lane * 24) >> 5;
    const int off3   = (lane * 24) & 31;

    const int n4_single = n4_pair >> 1; // 12 (rtr3) or 16 (rtr4)
    const int cur_n4 = (rows_per_warp > 0 && row_base < 2048)
                       ? ((rows_per_warp > 1 && row_base + 1 < 2048) ? n4_pair : n4_single)
                       : 0;
    const uint4* src0 = reinterpret_cast<const uint4*>(codes + (size_t)row_base * wpr);
    uint4 p_cur = (lane < cur_n4) ? __ldg(src0 + lane) : make_uint4(0, 0, 0, 0);

    for (int rr = 0; rr < rows_per_warp; rr += 2) {
        if (lane < n4_pair) my_row4[lane] = p_cur;
        if (lane == 0) my_row[2 * wpr] = 0u;
        __syncwarp();

        if (rr + 2 < rows_per_warp && row_base + rr + 2 < 2048) {
            const int nxt_r = row_base + rr + 2;
            const int nxt_n4 = (rr + 3 < rows_per_warp && nxt_r + 1 < 2048) ? n4_pair : n4_single;
            const uint4* src_nxt = reinterpret_cast<const uint4*>(codes + (size_t)nxt_r * wpr);
            p_cur = (lane < nxt_n4) ? __ldg(src_nxt + lane) : make_uint4(0, 0, 0, 0);
        }

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            if (rr + sub >= rows_per_warp) break;
            const int r = row_base + rr + sub;
            if (r >= 2048) break;
            const uint32_t* rptr = my_row + sub * wpr;
            float acc = 0.0f;
            if (dn_k == 3) {
                #pragma unroll
                for (int blk = 0; blk < 64; blk += 32) {
                    const int base_w = (blk >> 2) * 3 + rel_wi;
                    uint32_t w0 = rptr[base_w];
                    uint32_t w1 = (base_w + 1 < 48) ? rptr[base_w + 1] : 0u;
                    uint64_t bits = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> off3;
                    const int p = (blk + lane) * 8;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc = fmaf(s_lut[(bits >> (j * 3)) & 4095u], s_x[p + j], acc);
                }
            } else {
                #pragma unroll
                for (int blk = 0; blk < 64; blk += 32) {
                    const int wi = blk + lane;
                    uint32_t w0 = rptr[wi];
                    uint32_t w1 = (wi + 1 < 64) ? rptr[wi + 1] : 0u;
                    uint64_t w01 = (uint64_t)w0 | ((uint64_t)w1 << 32);
                    const int p = (blk + lane) * 8;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc = fmaf(s_lut[(w01 >> (j * 4)) & 4095u], s_x[p + j], acc);
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
            if (lane == 0) y_dst[r] = acc * __half2float(__ldg(scales + r));
        }
    }
}

// 5. Fused DN output RHT (2048) + s_out + router weight -> d_moe_out [B * 8, 2048] (F32)
// Grid: (B * 8), Block: (256)
__global__ void k_moe_lamq_dn_out_rht(
    const float* dn_y_rot,                       // [B*8, 2048] (may alias d_moe_out in-place!)
    const int* __restrict__ topk_ids,            // [B*8]
    const float* __restrict__ topk_w,            // [B*8]
    const uint8_t* const* __restrict__ exp_ptrs, // [256]
    float* d_moe_out,                            // [B*8, 2048]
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
    d_load_smem_f4<2048>(sm, dn_y_rot + (size_t)slot_idx * 2048);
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
    __shared__ uint8_t s_ids[16384];
    __shared__ int s_ng;
    if (e == 0) s_ng = 0;
    for (int idx = e; idx < N; idx += 256) s_ids[idx] = (uint8_t)topk_ids[idx];
    __syncthreads();

    uint16_t my_slots[128];
    int cnt = 0;
    for (int s = 0; s < N; ++s) {
        if (s_ids[s] == e) {
            my_slots[cnt++] = (uint16_t)s;
            if (cnt == 128) {
                int g = atomicAdd(&s_ng, 1);
                if (g < 512) {
                    grp_eids[g] = e;
                    grp_counts[g] = 128;
                    int* dst = grp_slots + g * 128;
                    for (int k = 0; k < 128; ++k) dst[k] = (int)my_slots[k];
                }
                cnt = 0;
            }
        }
    }
    if (cnt > 0) {
        int g = atomicAdd(&s_ng, 1);
        if (g < 512) {
            grp_eids[g] = e;
            grp_counts[g] = cnt;
            int* dst = grp_slots + g * 128;
            for (int k = 0; k < cnt; ++k) {
                dst[k] = (int)my_slots[k];
            }
        }
    }
    __syncthreads();
    if (e == 0) *num_groups = s_ng;
}

// 7. Expert-Grouped Batched LAMQ MoE Gate+Up (rtr3/rtr4) for B > 1.
// Reads each unique expert ONCE from VRAM/UVA (software-pipelined coalesced warp-shuffle) and reuses decoded weights!
// Supports dynamic gridDim.x (1024 % (gridDim.x * 8) == 0).
// Grid: (G_X, min(256, cb * 8)), Block: (256)
__global__ void __launch_bounds__(256, 3) k_moe_gu_lamq_grouped_sm86(
    const float* __restrict__ xr_gu_rev,         // [B, 2048]
    const int* __restrict__ grp_eids,            // [256]
    const int* __restrict__ grp_counts,          // [256]
    const int* __restrict__ grp_slots,           // [256 * 128]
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

    const int cnt = (grp_counts[g] > 128) ? 128 : grp_counts[g];
    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const int gu_k = (int)hdr->gu_k;
    const int wpr  = (gu_k == 3) ? 192 : 256;
    const uint32_t* codes  = reinterpret_cast<const uint32_t*>(blob + hdr->gu_codes_off);
    const __half*   scales = reinterpret_cast<const __half*>(blob + hdr->gu_scales_off);
    const float*    g_lut  = (gu_k == 3) ? lut_rtr3 : lut_rtr4;

    __shared__ float    s_lut[4096];
    __shared__ uint32_t s_rows[8][260]; // 100% 128B-aligned uint4 staging (zero rtr3 sector overfetch)
    __shared__ int      s_slots[128];
    __shared__ int      s_toks[128];
    d_load_smem_f4<4096>(s_lut, g_lut);
    if (threadIdx.x < cnt) {
        int sl = grp_slots[g * 128 + threadIdx.x];
        s_slots[threadIdx.x] = sl;
        s_toks[threadIdx.x]  = sl >> 3;
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rows_per_block = 1024 / gridDim.x;
    const int rows_per_warp  = rows_per_block >> 3;
    const int row_base = blockIdx.x * rows_per_block + warp * rows_per_warp;

    uint32_t* my_row  = s_rows[warp];
    uint4*    my_row4 = reinterpret_cast<uint4*>(my_row);
    if (lane == 0) my_row[wpr] = 0u;

    const int rel_wi = (lane * 24) >> 5;
    const int off3   = (lane * 24) & 31;
    const float4* xr_gu_f4 = reinterpret_cast<const float4*>(xr_gu_rev);

    for (int k0 = 0; k0 < cnt; k0 += 8) {
        const int kcnt = (cnt - k0 < 8) ? (cnt - k0) : 8;
        const float4* xp0 = xr_gu_f4 + (size_t)s_toks[k0 + 0] * 512;
        const float4* xp1 = (kcnt > 1) ? (xr_gu_f4 + (size_t)s_toks[k0 + 1] * 512) : xp0;
        const float4* xp2 = (kcnt > 2) ? (xr_gu_f4 + (size_t)s_toks[k0 + 2] * 512) : xp0;
        const float4* xp3 = (kcnt > 3) ? (xr_gu_f4 + (size_t)s_toks[k0 + 3] * 512) : xp0;

        const uint4* src0 = reinterpret_cast<const uint4*>(codes + (size_t)row_base * wpr);
        uint4 p0 = (rows_per_warp > 0 && row_base < 1024) ? __ldg(src0 + lane) : make_uint4(0, 0, 0, 0);
        uint4 p1 = (rows_per_warp > 0 && row_base < 1024 && (gu_k == 4 || lane < 16)) ? __ldg(src0 + 32 + lane) : make_uint4(0, 0, 0, 0);

        for (int rr = 0; rr < rows_per_warp; ++rr) {
            const int r = row_base + rr;
            if (r >= 1024) break;
            my_row4[lane] = p0;
            if (gu_k == 4 || lane < 16) my_row4[32 + lane] = p1;
            __syncwarp();

            if (rr + 1 < rows_per_warp && r + 1 < 1024) {
                const uint4* src_nxt = reinterpret_cast<const uint4*>(codes + (size_t)(r + 1) * wpr);
                p0 = __ldg(src_nxt + lane);
                if (gu_k == 4 || lane < 16) p1 = __ldg(src_nxt + 32 + lane);
            }

            const float sc = __half2float(__ldg(scales + r));
            auto decode8 = [&](int blk, float wv[8]) __attribute__((always_inline)) {
                if (gu_k == 3) {
                    const int base_w = (blk >> 2) * 3 + rel_wi;
                    uint32_t w0 = my_row[base_w];
                    uint32_t w1 = my_row[base_w + 1];
                    uint64_t bits = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> off3;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wv[j] = s_lut[(bits >> (j * 3)) & 4095u];
                } else {
                    const int wi = blk + lane;
                    uint32_t w0 = my_row[wi];
                    uint32_t w1 = my_row[wi + 1];
                    uint64_t w01 = (uint64_t)w0 | ((uint64_t)w1 << 32);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wv[j] = s_lut[(w01 >> (j * 4)) & 4095u];
                }
            };

            if (kcnt == 1) {
                float a0 = 0.f;
                #pragma unroll
                for (int blk = 0; blk < 256; blk += 32) {
                    float wv[8]; decode8(blk, wv);
                    const int p4 = (blk + lane) * 2;
                    float4 x0 = __ldg(xp0 + p4), x1 = __ldg(xp0 + p4 + 1);
                    a0 = fmaf(wv[0], x0.x, a0); a0 = fmaf(wv[1], x0.y, a0); a0 = fmaf(wv[2], x0.z, a0); a0 = fmaf(wv[3], x0.w, a0);
                    a0 = fmaf(wv[4], x1.x, a0); a0 = fmaf(wv[5], x1.y, a0); a0 = fmaf(wv[6], x1.z, a0); a0 = fmaf(wv[7], x1.w, a0);
                }
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
                if (lane == 0) gu_y_rot[(size_t)s_slots[k0] * 1024 + r] = a0 * sc;
            } else if (kcnt == 2) {
                float a0 = 0.f, a1 = 0.f;
                #pragma unroll
                for (int blk = 0; blk < 256; blk += 32) {
                    float wv[8]; decode8(blk, wv);
                    const int p4 = (blk + lane) * 2;
                    float4 x0 = __ldg(xp0 + p4), x1 = __ldg(xp0 + p4 + 1);
                    a0 = fmaf(wv[0], x0.x, a0); a0 = fmaf(wv[1], x0.y, a0); a0 = fmaf(wv[2], x0.z, a0); a0 = fmaf(wv[3], x0.w, a0);
                    a0 = fmaf(wv[4], x1.x, a0); a0 = fmaf(wv[5], x1.y, a0); a0 = fmaf(wv[6], x1.z, a0); a0 = fmaf(wv[7], x1.w, a0);
                    float4 y0 = __ldg(xp1 + p4), y1 = __ldg(xp1 + p4 + 1);
                    a1 = fmaf(wv[0], y0.x, a1); a1 = fmaf(wv[1], y0.y, a1); a1 = fmaf(wv[2], y0.z, a1); a1 = fmaf(wv[3], y0.w, a1);
                    a1 = fmaf(wv[4], y1.x, a1); a1 = fmaf(wv[5], y1.y, a1); a1 = fmaf(wv[6], y1.z, a1); a1 = fmaf(wv[7], y1.w, a1);
                }
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) {
                    a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
                    a1 += __shfl_down_sync(0xFFFFFFFFu, a1, s);
                }
                if (lane == 0) {
                    gu_y_rot[(size_t)s_slots[k0 + 0] * 1024 + r] = a0 * sc;
                    gu_y_rot[(size_t)s_slots[k0 + 1] * 1024 + r] = a1 * sc;
                }
            } else if (kcnt == 3) {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f;
                #pragma unroll
                for (int blk = 0; blk < 256; blk += 32) {
                    float wv[8]; decode8(blk, wv);
                    const int p4 = (blk + lane) * 2;
                    float4 x0 = __ldg(xp0 + p4), x1 = __ldg(xp0 + p4 + 1);
                    a0 = fmaf(wv[0], x0.x, a0); a0 = fmaf(wv[1], x0.y, a0); a0 = fmaf(wv[2], x0.z, a0); a0 = fmaf(wv[3], x0.w, a0);
                    a0 = fmaf(wv[4], x1.x, a0); a0 = fmaf(wv[5], x1.y, a0); a0 = fmaf(wv[6], x1.z, a0); a0 = fmaf(wv[7], x1.w, a0);
                    float4 y0 = __ldg(xp1 + p4), y1 = __ldg(xp1 + p4 + 1);
                    a1 = fmaf(wv[0], y0.x, a1); a1 = fmaf(wv[1], y0.y, a1); a1 = fmaf(wv[2], y0.z, a1); a1 = fmaf(wv[3], y0.w, a1);
                    a1 = fmaf(wv[4], y1.x, a1); a1 = fmaf(wv[5], y1.y, a1); a1 = fmaf(wv[6], y1.z, a1); a1 = fmaf(wv[7], y1.w, a1);
                    float4 z0 = __ldg(xp2 + p4), z1 = __ldg(xp2 + p4 + 1);
                    a2 = fmaf(wv[0], z0.x, a2); a2 = fmaf(wv[1], z0.y, a2); a2 = fmaf(wv[2], z0.z, a2); a2 = fmaf(wv[3], z0.w, a2);
                    a2 = fmaf(wv[4], z1.x, a2); a2 = fmaf(wv[5], z1.y, a2); a2 = fmaf(wv[6], z1.z, a2); a2 = fmaf(wv[7], z1.w, a2);
                }
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) {
                    a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
                    a1 += __shfl_down_sync(0xFFFFFFFFu, a1, s);
                    a2 += __shfl_down_sync(0xFFFFFFFFu, a2, s);
                }
                if (lane == 0) {
                    gu_y_rot[(size_t)s_slots[k0 + 0] * 1024 + r] = a0 * sc;
                    gu_y_rot[(size_t)s_slots[k0 + 1] * 1024 + r] = a1 * sc;
                    gu_y_rot[(size_t)s_slots[k0 + 2] * 1024 + r] = a2 * sc;
                }
            } else if (kcnt == 4) {
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                #pragma unroll
                for (int blk = 0; blk < 256; blk += 32) {
                    float wv[8]; decode8(blk, wv);
                    const int p4 = (blk + lane) * 2;
                    float4 x0 = __ldg(xp0 + p4), x1 = __ldg(xp0 + p4 + 1);
                    a0 = fmaf(wv[0], x0.x, a0); a0 = fmaf(wv[1], x0.y, a0); a0 = fmaf(wv[2], x0.z, a0); a0 = fmaf(wv[3], x0.w, a0);
                    a0 = fmaf(wv[4], x1.x, a0); a0 = fmaf(wv[5], x1.y, a0); a0 = fmaf(wv[6], x1.z, a0); a0 = fmaf(wv[7], x1.w, a0);
                    float4 y0 = __ldg(xp1 + p4), y1 = __ldg(xp1 + p4 + 1);
                    a1 = fmaf(wv[0], y0.x, a1); a1 = fmaf(wv[1], y0.y, a1); a1 = fmaf(wv[2], y0.z, a1); a1 = fmaf(wv[3], y0.w, a1);
                    a1 = fmaf(wv[4], y1.x, a1); a1 = fmaf(wv[5], y1.y, a1); a1 = fmaf(wv[6], y1.z, a1); a1 = fmaf(wv[7], y1.w, a1);
                    float4 z0 = __ldg(xp2 + p4), z1 = __ldg(xp2 + p4 + 1);
                    a2 = fmaf(wv[0], z0.x, a2); a2 = fmaf(wv[1], z0.y, a2); a2 = fmaf(wv[2], z0.z, a2); a2 = fmaf(wv[3], z0.w, a2);
                    a2 = fmaf(wv[4], z1.x, a2); a2 = fmaf(wv[5], z1.y, a2); a2 = fmaf(wv[6], z1.z, a2); a2 = fmaf(wv[7], z1.w, a2);
                    float4 w0 = __ldg(xp3 + p4), w1 = __ldg(xp3 + p4 + 1);
                    a3 = fmaf(wv[0], w0.x, a3); a3 = fmaf(wv[1], w0.y, a3); a3 = fmaf(wv[2], w0.z, a3); a3 = fmaf(wv[3], w0.w, a3);
                    a3 = fmaf(wv[4], w1.x, a3); a3 = fmaf(wv[5], w1.y, a3); a3 = fmaf(wv[6], w1.z, a3); a3 = fmaf(wv[7], w1.w, a3);
                }
                #pragma unroll
                for (int s = 16; s > 0; s >>= 1) {
                    a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
                    a1 += __shfl_down_sync(0xFFFFFFFFu, a1, s);
                    a2 += __shfl_down_sync(0xFFFFFFFFu, a2, s);
                    a3 += __shfl_down_sync(0xFFFFFFFFu, a3, s);
                }
                if (lane == 0) {
                    gu_y_rot[(size_t)s_slots[k0 + 0] * 1024 + r] = a0 * sc;
                    gu_y_rot[(size_t)s_slots[k0 + 1] * 1024 + r] = a1 * sc;
                    gu_y_rot[(size_t)s_slots[k0 + 2] * 1024 + r] = a2 * sc;
                    gu_y_rot[(size_t)s_slots[k0 + 3] * 1024 + r] = a3 * sc;
                }
            } else {
                float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int blk = 0; blk < 256; blk += 32) {
                    float wv[8]; decode8(blk, wv);
                    const int p4 = (blk + lane) * 2;
                    for (int k = 0; k < kcnt; ++k) {
                        const float4* xp = xr_gu_f4 + (size_t)s_toks[k0 + k] * 512 + p4;
                        float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                        float a = acc[k];
                        a = fmaf(wv[0], x0.x, a); a = fmaf(wv[1], x0.y, a); a = fmaf(wv[2], x0.z, a); a = fmaf(wv[3], x0.w, a);
                        a = fmaf(wv[4], x1.x, a); a = fmaf(wv[5], x1.y, a); a = fmaf(wv[6], x1.z, a); a = fmaf(wv[7], x1.w, a);
                        acc[k] = a;
                    }
                }
                for (int k = 0; k < kcnt; ++k) {
                    float a = acc[k];
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, s);
                    if (lane == 0) gu_y_rot[(size_t)s_slots[k0 + k] * 1024 + r] = a * sc;
                }
            }
        }
    }
}

// 8. Expert-Grouped Batched LAMQ MoE Down (rtr3/rtr4) for B > 1.
// 2-row coalesced 128B-aligned uint4 loads + cross-pair register prefetch + cnt=1..4 specialization.
// Grid: (G_X, min(256, cb * 8)), Block: (256)
__global__ void __launch_bounds__(256, 4) k_moe_dn_lamq_grouped_sm86(
    const float* __restrict__ xr_dn_rev,         // [B * 8, 512]
    const int* __restrict__ grp_eids,            // [256]
    const int* __restrict__ grp_counts,          // [256]
    const int* __restrict__ grp_slots,           // [256 * 128]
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

    const int cnt = (grp_counts[g] > 128) ? 128 : grp_counts[g];
    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const int dn_k = (int)hdr->dn_k;
    const int wpr  = (dn_k == 3) ? 48 : 64;
    const uint32_t* codes  = reinterpret_cast<const uint32_t*>(blob + hdr->dn_codes_off);
    const __half*   scales = reinterpret_cast<const __half*>(blob + hdr->dn_scales_off);
    const float*    g_lut  = (dn_k == 3) ? lut_rtr3 : lut_rtr4;

    __shared__ float    s_lut[4096];
    __shared__ uint32_t s_rows[8][132]; // 2 rows per warp
    __shared__ int      s_slots[128];
    d_load_smem_f4<4096>(s_lut, g_lut);
    if (threadIdx.x < cnt) {
        s_slots[threadIdx.x] = grp_slots[g * 128 + threadIdx.x];
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int rows_per_block = 2048 / gridDim.x;
    const int rows_per_warp  = rows_per_block >> 3;
    const int row_base = blockIdx.x * rows_per_block + warp * rows_per_warp;

    uint32_t* my_row  = s_rows[warp];
    uint4*    my_row4 = reinterpret_cast<uint4*>(my_row);
    const int n4_pair = (dn_k == 3) ? 24 : 32;

    const int rel_wi = (lane * 24) >> 5;
    const int off3   = (lane * 24) & 31;
    const float4* xr_dn_f4 = reinterpret_cast<const float4*>(xr_dn_rev);

    for (int k0 = 0; k0 < cnt; k0 += 8) {
        const int kcnt = (cnt - k0 < 8) ? (cnt - k0) : 8;
        const float4* xp0 = xr_dn_f4 + (size_t)s_slots[k0 + 0] * 128;
        const float4* xp1 = (kcnt > 1) ? (xr_dn_f4 + (size_t)s_slots[k0 + 1] * 128) : xp0;
        const float4* xp2 = (kcnt > 2) ? (xr_dn_f4 + (size_t)s_slots[k0 + 2] * 128) : xp0;
        const float4* xp3 = (kcnt > 3) ? (xr_dn_f4 + (size_t)s_slots[k0 + 3] * 128) : xp0;

        const int n4_single = n4_pair >> 1; // 12 (rtr3) or 16 (rtr4)
        const int cur_n4 = (rows_per_warp > 0 && row_base < 2048)
                           ? ((rows_per_warp > 1 && row_base + 1 < 2048) ? n4_pair : n4_single)
                           : 0;
        const uint4* src0 = reinterpret_cast<const uint4*>(codes + (size_t)row_base * wpr);
        uint4 p_cur = (lane < cur_n4) ? __ldg(src0 + lane) : make_uint4(0, 0, 0, 0);

        for (int rr = 0; rr < rows_per_warp; rr += 2) {
            if (lane < n4_pair) my_row4[lane] = p_cur;
            if (lane == 0) my_row[2 * wpr] = 0u;
            __syncwarp();

            if (rr + 2 < rows_per_warp && row_base + rr + 2 < 2048) {
                const int nxt_r = row_base + rr + 2;
                const int nxt_n4 = (rr + 3 < rows_per_warp && nxt_r + 1 < 2048) ? n4_pair : n4_single;
                const uint4* src_nxt = reinterpret_cast<const uint4*>(codes + (size_t)nxt_r * wpr);
                p_cur = (lane < nxt_n4) ? __ldg(src_nxt + lane) : make_uint4(0, 0, 0, 0);
            }

            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                if (rr + sub >= rows_per_warp) break;
                const int r = row_base + rr + sub;
                if (r >= 2048) break;
                const uint32_t* rptr = my_row + sub * wpr;
                const float sc = __half2float(__ldg(scales + r));

                auto decode8 = [&](int blk, float wv[8]) __attribute__((always_inline)) {
                    if (dn_k == 3) {
                        const int base_w = (blk >> 2) * 3 + rel_wi;
                        uint32_t w0 = rptr[base_w];
                        uint32_t w1 = (base_w + 1 < 48) ? rptr[base_w + 1] : 0u;
                        uint64_t bits = ((uint64_t)w0 | ((uint64_t)w1 << 32)) >> off3;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) wv[j] = s_lut[(bits >> (j * 3)) & 4095u];
                    } else {
                        const int wi = blk + lane;
                        uint32_t w0 = rptr[wi];
                        uint32_t w1 = (wi + 1 < 64) ? rptr[wi + 1] : 0u;
                        uint64_t w01 = (uint64_t)w0 | ((uint64_t)w1 << 32);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) wv[j] = s_lut[(w01 >> (j * 4)) & 4095u];
                    }
                };

                if (kcnt == 1) {
                    float a0 = 0.f;
                    #pragma unroll
                    for (int blk = 0; blk < 64; blk += 32) {
                        float wv[8]; decode8(blk, wv);
                        const int p4 = (blk + lane) * 2;
                        float4 x0 = __ldg(xp0 + p4), x1 = __ldg(xp0 + p4 + 1);
                        a0 = fmaf(wv[0], x0.x, a0); a0 = fmaf(wv[1], x0.y, a0); a0 = fmaf(wv[2], x0.z, a0); a0 = fmaf(wv[3], x0.w, a0);
                        a0 = fmaf(wv[4], x1.x, a0); a0 = fmaf(wv[5], x1.y, a0); a0 = fmaf(wv[6], x1.z, a0); a0 = fmaf(wv[7], x1.w, a0);
                    }
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
                    if (lane == 0) dn_y_rot[(size_t)s_slots[k0] * 2048 + r] = a0 * sc;
                } else if (kcnt == 2) {
                    float a0 = 0.f, a1 = 0.f;
                    #pragma unroll
                    for (int blk = 0; blk < 64; blk += 32) {
                        float wv[8]; decode8(blk, wv);
                        const int p4 = (blk + lane) * 2;
                        float4 x0 = __ldg(xp0 + p4), x1 = __ldg(xp0 + p4 + 1);
                        a0 = fmaf(wv[0], x0.x, a0); a0 = fmaf(wv[1], x0.y, a0); a0 = fmaf(wv[2], x0.z, a0); a0 = fmaf(wv[3], x0.w, a0);
                        a0 = fmaf(wv[4], x1.x, a0); a0 = fmaf(wv[5], x1.y, a0); a0 = fmaf(wv[6], x1.z, a0); a0 = fmaf(wv[7], x1.w, a0);
                        float4 y0 = __ldg(xp1 + p4), y1 = __ldg(xp1 + p4 + 1);
                        a1 = fmaf(wv[0], y0.x, a1); a1 = fmaf(wv[1], y0.y, a1); a1 = fmaf(wv[2], y0.z, a1); a1 = fmaf(wv[3], y0.w, a1);
                        a1 = fmaf(wv[4], y1.x, a1); a1 = fmaf(wv[5], y1.y, a1); a1 = fmaf(wv[6], y1.z, a1); a1 = fmaf(wv[7], y1.w, a1);
                    }
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) {
                        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
                        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, s);
                    }
                    if (lane == 0) {
                        dn_y_rot[(size_t)s_slots[k0 + 0] * 2048 + r] = a0 * sc;
                        dn_y_rot[(size_t)s_slots[k0 + 1] * 2048 + r] = a1 * sc;
                    }
                } else if (kcnt == 3) {
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
                    #pragma unroll
                    for (int blk = 0; blk < 64; blk += 32) {
                        float wv[8]; decode8(blk, wv);
                        const int p4 = (blk + lane) * 2;
                        float4 x0 = __ldg(xp0 + p4), x1 = __ldg(xp0 + p4 + 1);
                        a0 = fmaf(wv[0], x0.x, a0); a0 = fmaf(wv[1], x0.y, a0); a0 = fmaf(wv[2], x0.z, a0); a0 = fmaf(wv[3], x0.w, a0);
                        a0 = fmaf(wv[4], x1.x, a0); a0 = fmaf(wv[5], x1.y, a0); a0 = fmaf(wv[6], x1.z, a0); a0 = fmaf(wv[7], x1.w, a0);
                        float4 y0 = __ldg(xp1 + p4), y1 = __ldg(xp1 + p4 + 1);
                        a1 = fmaf(wv[0], y0.x, a1); a1 = fmaf(wv[1], y0.y, a1); a1 = fmaf(wv[2], y0.z, a1); a1 = fmaf(wv[3], y0.w, a1);
                        a1 = fmaf(wv[4], y1.x, a1); a1 = fmaf(wv[5], y1.y, a1); a1 = fmaf(wv[6], y1.z, a1); a1 = fmaf(wv[7], y1.w, a1);
                        float4 z0 = __ldg(xp2 + p4), z1 = __ldg(xp2 + p4 + 1);
                        a2 = fmaf(wv[0], z0.x, a2); a2 = fmaf(wv[1], z0.y, a2); a2 = fmaf(wv[2], z0.z, a2); a2 = fmaf(wv[3], z0.w, a2);
                        a2 = fmaf(wv[4], z1.x, a2); a2 = fmaf(wv[5], z1.y, a2); a2 = fmaf(wv[6], z1.z, a2); a2 = fmaf(wv[7], z1.w, a2);
                    }
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) {
                        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
                        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, s);
                        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, s);
                    }
                    if (lane == 0) {
                        dn_y_rot[(size_t)s_slots[k0 + 0] * 2048 + r] = a0 * sc;
                        dn_y_rot[(size_t)s_slots[k0 + 1] * 2048 + r] = a1 * sc;
                        dn_y_rot[(size_t)s_slots[k0 + 2] * 2048 + r] = a2 * sc;
                    }
                } else if (kcnt == 4) {
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                    #pragma unroll
                    for (int blk = 0; blk < 64; blk += 32) {
                        float wv[8]; decode8(blk, wv);
                        const int p4 = (blk + lane) * 2;
                        float4 x0 = __ldg(xp0 + p4), x1 = __ldg(xp0 + p4 + 1);
                        a0 = fmaf(wv[0], x0.x, a0); a0 = fmaf(wv[1], x0.y, a0); a0 = fmaf(wv[2], x0.z, a0); a0 = fmaf(wv[3], x0.w, a0);
                        a0 = fmaf(wv[4], x1.x, a0); a0 = fmaf(wv[5], x1.y, a0); a0 = fmaf(wv[6], x1.z, a0); a0 = fmaf(wv[7], x1.w, a0);
                        float4 y0 = __ldg(xp1 + p4), y1 = __ldg(xp1 + p4 + 1);
                        a1 = fmaf(wv[0], y0.x, a1); a1 = fmaf(wv[1], y0.y, a1); a1 = fmaf(wv[2], y0.z, a1); a1 = fmaf(wv[3], y0.w, a1);
                        a1 = fmaf(wv[4], y1.x, a1); a1 = fmaf(wv[5], y1.y, a1); a1 = fmaf(wv[6], y1.z, a1); a1 = fmaf(wv[7], y1.w, a1);
                        float4 z0 = __ldg(xp2 + p4), z1 = __ldg(xp2 + p4 + 1);
                        a2 = fmaf(wv[0], z0.x, a2); a2 = fmaf(wv[1], z0.y, a2); a2 = fmaf(wv[2], z0.z, a2); a2 = fmaf(wv[3], z0.w, a2);
                        a2 = fmaf(wv[4], z1.x, a2); a2 = fmaf(wv[5], z1.y, a2); a2 = fmaf(wv[6], z1.z, a2); a2 = fmaf(wv[7], z1.w, a2);
                        float4 w0 = __ldg(xp3 + p4), w1 = __ldg(xp3 + p4 + 1);
                        a3 = fmaf(wv[0], w0.x, a3); a3 = fmaf(wv[1], w0.y, a3); a3 = fmaf(wv[2], w0.z, a3); a3 = fmaf(wv[3], w0.w, a3);
                        a3 = fmaf(wv[4], w1.x, a3); a3 = fmaf(wv[5], w1.y, a3); a3 = fmaf(wv[6], w1.z, a3); a3 = fmaf(wv[7], w1.w, a3);
                    }
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) {
                        a0 += __shfl_down_sync(0xFFFFFFFFu, a0, s);
                        a1 += __shfl_down_sync(0xFFFFFFFFu, a1, s);
                        a2 += __shfl_down_sync(0xFFFFFFFFu, a2, s);
                        a3 += __shfl_down_sync(0xFFFFFFFFu, a3, s);
                    }
                    if (lane == 0) {
                        dn_y_rot[(size_t)s_slots[k0 + 0] * 2048 + r] = a0 * sc;
                        dn_y_rot[(size_t)s_slots[k0 + 1] * 2048 + r] = a1 * sc;
                        dn_y_rot[(size_t)s_slots[k0 + 2] * 2048 + r] = a2 * sc;
                        dn_y_rot[(size_t)s_slots[k0 + 3] * 2048 + r] = a3 * sc;
                    }
                } else {
                    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int blk = 0; blk < 64; blk += 32) {
                        float wv[8]; decode8(blk, wv);
                        const int p4 = (blk + lane) * 2;
                        for (int k = 0; k < kcnt; ++k) {
                            const float4* xp = xr_dn_f4 + (size_t)s_slots[k0 + k] * 128 + p4;
                            float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                            float a = acc[k];
                            a = fmaf(wv[0], x0.x, a); a = fmaf(wv[1], x0.y, a); a = fmaf(wv[2], x0.z, a); a = fmaf(wv[3], x0.w, a);
                            a = fmaf(wv[4], x1.x, a); a = fmaf(wv[5], x1.y, a); a = fmaf(wv[6], x1.z, a); a = fmaf(wv[7], x1.w, a);
                            acc[k] = a;
                        }
                    }
                    for (int k = 0; k < kcnt; ++k) {
                        float a = acc[k];
                        #pragma unroll
                        for (int s = 16; s > 0; s >>= 1) a += __shfl_down_sync(0xFFFFFFFFu, a, s);
                        if (lane == 0) dn_y_rot[(size_t)s_slots[k0 + k] * 2048 + r] = a * sc;
                    }
                }
            }
        }
    }
}

// Wave 6: Coalesced 128B/96B PCIe weight loader + TF32 Tensor Core m16n8k8 (1-pass B<=64)
__device__ __forceinline__ uint32_t lamq_f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void lamq_mma_m16n8k8_tf32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// 100% coalesced 128-byte/96-byte PCIe weight loader + TF32 mma.sync.m16n8k8!
template<int N_OUT, int K_IN, bool IS_GU, int MAX_NT = 8>
__global__ void k_moe_lamq_tf32_coal_sm86(
    const float* __restrict__ xr_in,
    const int* __restrict__ grp_eids,
    const int* __restrict__ grp_counts,
    const int* __restrict__ grp_slots,
    const int* __restrict__ num_groups,
    const uint8_t* const* __restrict__ exp_ptrs,
    const float* __restrict__ lut_rtr3,
    const float* __restrict__ lut_rtr4,
    float* __restrict__ y_out
) {
    const int g = blockIdx.y;
    if (g >= *num_groups) return;
    const int eid = grp_eids[g];
    if ((unsigned)eid >= 256u) return;
    const uint8_t* blob = exp_ptrs[eid];
    if (!blob) return;

    const int cnt = grp_counts[g];
    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const int bits_k = IS_GU ? (int)hdr->gu_k : (int)hdr->dn_k;
    const int wpr    = IS_GU ? ((bits_k == 3) ? 192 : 256) : ((bits_k == 3) ? 48 : 64);
    const uint32_t* codes  = reinterpret_cast<const uint32_t*>(blob + (IS_GU ? hdr->gu_codes_off : hdr->dn_codes_off));
    const __half*   scales = reinterpret_cast<const __half*>(blob + (IS_GU ? hdr->gu_scales_off : hdr->dn_scales_off));

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31

    __shared__ uint32_t s_lut[4096];            // 16.0 KB (pre-converted TF32!)
    __shared__ uint32_t s_x[MAX_NT * 8][33];    //  8.4 KB (MAX_NT=8) or 16.9 KB (MAX_NT=16), bank-conflict-free!
    __shared__ uint32_t s_w[4][16][34];         //  8.7 KB (up to 33 words for k=4 + 1 overlap)
    __shared__ int      s_slots[MAX_NT * 8];
    __shared__ int      s_toks[MAX_NT * 8];

    const float4* lut_src = reinterpret_cast<const float4*>((bits_k == 3) ? lut_rtr3 : lut_rtr4);
    for (int i = tid; i < 1024; i += 128) {
        float4 v = __ldg(lut_src + i);
        s_lut[i * 4 + 0] = lamq_f32_to_tf32(v.x);
        s_lut[i * 4 + 1] = lamq_f32_to_tf32(v.y);
        s_lut[i * 4 + 2] = lamq_f32_to_tf32(v.z);
        s_lut[i * 4 + 3] = lamq_f32_to_tf32(v.w);
    }

    if (tid < cnt) {
        int sl = grp_slots[g * 128 + tid];
        s_slots[tid] = sl;
        s_toks[tid]  = IS_GU ? (sl >> 3) : sl;
    }
    __syncthreads();

    const int row_base = blockIdx.x * 64 + warp * 16;
    const int gid = lane >> 2;  // 0..7
    const int tig = lane & 3;   // 0..3
    const int r0 = row_base + gid;
    const int r1 = row_base + gid + 8;

    const int n_tiles = (cnt + 7) >> 3;
    float c0[MAX_NT], c1[MAX_NT], c2[MAX_NT], c3[MAX_NT];
    #pragma unroll
    for (int nt = 0; nt < MAX_NT; ++nt) { c0[nt] = 0.f; c1[nt] = 0.f; c2[nt] = 0.f; c3[nt] = 0.f; }

    // Outer loop: K_BIG = 256 cols -> 24 words (k=3) or 32 words (k=4) per row, 100% coalesced!
    for (int kb = 0; kb < K_IN; kb += 256) {
        if (bits_k == 3) {
            const int wb = (kb >> 8) * 24;
            if (lane < 25) {
                const int cw = wb + lane;
                const bool in_b = (cw < wpr);
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_w[warp][r][lane] = in_b ? __ldg(codes + (size_t)(row_base + r) * wpr + cw) : 0u;
                }
            }
        } else {
            const int wb = (kb >> 8) * 32;
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                s_w[warp][r][lane] = __ldg(codes + (size_t)(row_base + r) * wpr + wb + lane);
            }
            if (lane == 0) {
                const int cw = wb + 32;
                const bool in_b = (cw < wpr);
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    s_w[warp][r][32] = in_b ? __ldg(codes + (size_t)(row_base + r) * wpr + cw) : 0u;
                }
            }
        }
        __syncwarp();

        // Inner loop: 8 sub-tiles of 32 cols
        for (int sub = 0; sub < 8; ++sub) {
            const int kt = kb + sub * 32;
            const int tok_lane = tid >> 3;
            const int col4     = tid & 7;
            for (int t = tok_lane; t < cnt; t += 16) {
                const float4 xv = __ldg(reinterpret_cast<const float4*>(xr_in + (size_t)s_toks[t] * K_IN + kt) + col4);
                s_x[t][col4 * 4 + 0] = lamq_f32_to_tf32(xv.x);
                s_x[t][col4 * 4 + 1] = lamq_f32_to_tf32(xv.y);
                s_x[t][col4 * 4 + 2] = lamq_f32_to_tf32(xv.z);
                s_x[t][col4 * 4 + 3] = lamq_f32_to_tf32(xv.w);
            }
            __syncthreads();

            if (bits_k == 3) {
                const int sw0 = sub * 3;
                const uint32_t w0_0 = s_w[warp][gid][sw0 + 0], w0_1 = s_w[warp][gid][sw0 + 1],
                               w0_2 = s_w[warp][gid][sw0 + 2], w0_3 = s_w[warp][gid][sw0 + 3];
                const uint32_t w1_0 = s_w[warp][gid + 8][sw0 + 0], w1_1 = s_w[warp][gid + 8][sw0 + 1],
                               w1_2 = s_w[warp][gid + 8][sw0 + 2], w1_3 = s_w[warp][gid + 8][sw0 + 3];
                auto dec3r = [&](uint32_t r0w, uint32_t r1w, uint32_t r2w, uint32_t r3w, int c) -> uint32_t {
                    int bit = c * 3;
                    int wi = bit >> 5, sh = bit & 31;
                    uint32_t lo = (wi == 0) ? r0w : ((wi == 1) ? r1w : r2w);
                    uint32_t hi = (wi == 0) ? r1w : ((wi == 1) ? r2w : r3w);
                    return s_lut[__funnelshift_r(lo, hi, sh) & 4095u];
                };
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int c_a = ks * 8 + tig;
                    int c_b = ks * 8 + tig + 4;
                    uint32_t a0 = dec3r(w0_0, w0_1, w0_2, w0_3, c_a), a1 = dec3r(w1_0, w1_1, w1_2, w1_3, c_a);
                    uint32_t a2 = dec3r(w0_0, w0_1, w0_2, w0_3, c_b), a3 = dec3r(w1_0, w1_1, w1_2, w1_3, c_b);
                    if (n_tiles == MAX_NT) {
                        #pragma unroll
                        for (int nt = 0; nt < MAX_NT; ++nt) {
                            lamq_mma_m16n8k8_tf32(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3,
                                                  s_x[nt * 8 + gid][c_a], s_x[nt * 8 + gid][c_b]);
                        }
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < MAX_NT; ++nt) {
                            if (nt < n_tiles) {
                                lamq_mma_m16n8k8_tf32(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3,
                                                      s_x[nt * 8 + gid][c_a], s_x[nt * 8 + gid][c_b]);
                            }
                        }
                    }
                }
            } else {
                const int sw0 = sub * 4;
                const uint32_t w0_0 = s_w[warp][gid][sw0 + 0], w0_1 = s_w[warp][gid][sw0 + 1],
                               w0_2 = s_w[warp][gid][sw0 + 2], w0_3 = s_w[warp][gid][sw0 + 3], w0_4 = s_w[warp][gid][sw0 + 4];
                const uint32_t w1_0 = s_w[warp][gid + 8][sw0 + 0], w1_1 = s_w[warp][gid + 8][sw0 + 1],
                               w1_2 = s_w[warp][gid + 8][sw0 + 2], w1_3 = s_w[warp][gid + 8][sw0 + 3], w1_4 = s_w[warp][gid + 8][sw0 + 4];
                auto dec4r = [&](uint32_t r0w, uint32_t r1w, uint32_t r2w, uint32_t r3w, uint32_t r4w, int c) -> uint32_t {
                    int bit = c * 4;
                    int wi = bit >> 5, sh = bit & 31;
                    uint32_t lo = (wi == 0) ? r0w : ((wi == 1) ? r1w : ((wi == 2) ? r2w : r3w));
                    uint32_t hi = (wi == 0) ? r1w : ((wi == 1) ? r2w : ((wi == 2) ? r3w : r4w));
                    return s_lut[__funnelshift_r(lo, hi, sh) & 4095u];
                };
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int c_a = ks * 8 + tig;
                    int c_b = ks * 8 + tig + 4;
                    uint32_t a0 = dec4r(w0_0, w0_1, w0_2, w0_3, w0_4, c_a), a1 = dec4r(w1_0, w1_1, w1_2, w1_3, w1_4, c_a);
                    uint32_t a2 = dec4r(w0_0, w0_1, w0_2, w0_3, w0_4, c_b), a3 = dec4r(w1_0, w1_1, w1_2, w1_3, w1_4, c_b);
                    if (n_tiles == MAX_NT) {
                        #pragma unroll
                        for (int nt = 0; nt < MAX_NT; ++nt) {
                            lamq_mma_m16n8k8_tf32(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3,
                                                  s_x[nt * 8 + gid][c_a], s_x[nt * 8 + gid][c_b]);
                        }
                    } else {
                        #pragma unroll
                        for (int nt = 0; nt < MAX_NT; ++nt) {
                            if (nt < n_tiles) {
                                lamq_mma_m16n8k8_tf32(c0[nt], c1[nt], c2[nt], c3[nt], a0, a1, a2, a3,
                                                      s_x[nt * 8 + gid][c_a], s_x[nt * 8 + gid][c_b]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    const float sc0 = __half2float(__ldg(scales + r0));
    const float sc1 = __half2float(__ldg(scales + r1));
    #pragma unroll
    for (int nt = 0; nt < MAX_NT; ++nt) {
        if (nt < n_tiles) {
            int t0 = nt * 8 + tig * 2;
            int t1 = t0 + 1;
            if (t0 < cnt) {
                int sl0 = s_slots[t0];
                y_out[(size_t)sl0 * N_OUT + r0] = c0[nt] * sc0;
                y_out[(size_t)sl0 * N_OUT + r1] = c2[nt] * sc1;
            }
            if (t1 < cnt) {
                int sl1 = s_slots[t1];
                y_out[(size_t)sl1 * N_OUT + r0] = c1[nt] * sc0;
                y_out[(size_t)sl1 * N_OUT + r1] = c3[nt] * sc1;
            }
        }
    }
}

// Zero-VRAM, CUDA-Graph-safe L2 cache prefetch for UVA-resident LAMQ experts (overlapped on uva_pf_stream while GU runs).
// Ported from lamq14_sm120 (lamq_moe_prefetch_uva_l2_sm120_kernel) and adapted to unified LamqBlobHeader layout.
__global__ void k_moe_lamq_prefetch_uva_l2(
    const int* __restrict__ exp_ids,
    const int* __restrict__ d_num_tasks,         // nullptr for B==1 (fixed K=8), else [1] group count
    const uint8_t* const* __restrict__ exp_ptrs, // [256]
    const uint32_t* __restrict__ uva_mask        // [8] 256-bit mask of UVA-resident experts
) {
    const int task = blockIdx.x;
    if (d_num_tasks && task >= *d_num_tasks) return;
    const int e = exp_ids[task];
    if ((unsigned)e >= 256u) return;
    if (!((uva_mask[e >> 5] >> (e & 31)) & 1u)) return;
    const uint8_t* blob = exp_ptrs[e];
    if (!blob) return;
    const auto* hdr = reinterpret_cast<const lamq::LamqBlobHeader*>(blob);
    const char* base = reinterpret_cast<const char*>(blob + hdr->dn_codes_off);
    const size_t wpr = (hdr->dn_k == 3u) ? 48u : 64u;
    const size_t n_bytes = (size_t)2048u * wpr * 4u;
    for (size_t off = (size_t)threadIdx.x * 128u; off < n_bytes; off += (size_t)blockDim.x * 128u) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(base + off));
    }
}

// Zero-VRAM, CUDA-Graph-safe L2 cache prefetch for UVA-resident Q4/IQ experts (down-projection slab).
__global__ void k_moe_iq_prefetch_uva_l2(
    const int* __restrict__ exp_ids,
    const int* __restrict__ d_num_tasks,
    const uint8_t* const* __restrict__ exp_ptrs,
    const uint32_t* __restrict__ uva_mask,
    size_t dn_off,
    size_t dn_bytes
) {
    const int task = blockIdx.x;
    if (d_num_tasks && task >= *d_num_tasks) return;
    const int e = exp_ids[task];
    if ((unsigned)e >= 256u) return;
    if (!((uva_mask[e >> 5] >> (e & 31)) & 1u)) return;
    const uint8_t* blob = exp_ptrs[e];
    if (!blob) return;
    const char* base = reinterpret_cast<const char*>(blob + dn_off);
    for (size_t off = (size_t)threadIdx.x * 128u; off < dn_bytes; off += (size_t)blockDim.x * 128u) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(base + off));
    }
}
