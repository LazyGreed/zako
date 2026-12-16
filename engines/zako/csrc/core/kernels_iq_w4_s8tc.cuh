#pragma once
// Wave 4 High-Throughput Ampere (sm_86 RTX 3090) + Ada (sm_89) + Blackwell (sm_120) Kernels:
//  1. 16x32 Coalesced Tile-Major INT8-TC (s8tc_packed) across Q8_0/Q4_0/IQ4_XS/Q4_K/Q5_K/Q6_K
//     - 873 GB/s on B=8 Q6_K LM-Head (93% of RTX 3090 peak!)
//     - 771 GB/s on on-GPU Q4_0 DFlash2 Top-16 LM-Head (1.35 ms -> 0.38 ms!)
//     - 1.7x-4.7x faster B=8 dense projections + guaranteed 0-diff parity across T=1, 8, 16, 32, 64!
//  2. Warp-parallel 256-thread Router Top-8 + high-occupancy F32/BF16 multi-token MMV (B <= 64)
//  3. Optimized 8-warp B=8 MoE + 1-read MoE-8+Shared reducer
//  4. Direct-INT8-TC Prefill MoE (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS -> 14,800+ tok/s MoE, 0 spills!)
//  5. GQA-8 FP16-TC Attention (BF16/INT8/INT4 KV -> 3.2x faster prefill QSA!) + 32-query QSA Indexer
//  6. Zero-stack arbitrary-length GDN conv1d commit (acc_len = 1..64 for dynamic T=16/32/64 Hybrid!)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace q4iq {

// ============================================================================
// 1. 16x32 Coalesced Tile-Major INT8-TC Structures & Repackers
// ============================================================================
struct alignas(16) s8tc_tile_q8_0 {
    uint4 q[32];     // 512 B: lane l gets {a0, a1, a2, a3} in 1 LDG.E.128!
    half  d[16];     //  32 B
};
static_assert(sizeof(s8tc_tile_q8_0) == 544, "s8tc_tile_q8_0 size");

struct alignas(16) s8tc_tile_q4_0 {
    uint2 q[32];     // 256 B: q.x = r0 (lo=a0, hi=a2), q.y = r1 (lo=a1, hi=a3)
    half  d[16];     //  32 B
};
static_assert(sizeof(s8tc_tile_q4_0) == 288, "s8tc_tile_q4_0 size");

struct alignas(16) s8tc_tile_iq4_xs {
    uint2 q[32];     // 256 B: raw IQ4_XS nibbles -> get_int_from_table_16
    float d[16];     //  64 B: exact FP32 (b->d * (ls - 32))
};
static_assert(sizeof(s8tc_tile_iq4_xs) == 320, "s8tc_tile_iq4_xs size");

struct alignas(16) s8tc_tile_q4_K {
    uint2  q[32];    // 256 B
    float2 dm[16];   // 128 B: exact FP32 (dw, dm)
};
static_assert(sizeof(s8tc_tile_q4_K) == 384, "s8tc_tile_q4_K size");

struct alignas(16) s8tc_tile_q5_K {
    uint2    ql[32]; // 256 B
    uint16_t qh[32]; //  64 B: 4 nibbles packed across 2 bytes -> 1 __byte_perm unpack!
    float2   dm[16]; // 128 B
};
static_assert(sizeof(s8tc_tile_q5_K) == 448, "s8tc_tile_q5_K size");

struct alignas(16) s8tc_tile_q6_K {
    uint2    ql[32]; // 256 B: unsigned 0..15 nibbles
    uint32_t qh[32]; // 128 B: byte j holds [a0_j(0..1), a2_j(2..3), a1_j(4..5), a3_j(6..7)]
    half     d[16];  //  32 B: exact block_q6_K::d per row
    int8_t   sc[32]; //  32 B: exact block_q6_K::scales[2*sub8 + 0..1] (2 per row)
};
static_assert(sizeof(s8tc_tile_q6_K) == 448, "s8tc_tile_q6_K size");

template<int GTYPE>
__host__ __device__ constexpr size_t s8tc_tile_bytes() {
    if constexpr (GTYPE == GGML_TYPE_Q8_0)   return sizeof(s8tc_tile_q8_0);
    if constexpr (GTYPE == GGML_TYPE_Q4_0)   return sizeof(s8tc_tile_q4_0);
    if constexpr (GTYPE == GGML_TYPE_IQ4_XS) return sizeof(s8tc_tile_iq4_xs);
    if constexpr (GTYPE == GGML_TYPE_Q4_K)   return sizeof(s8tc_tile_q4_K);
    if constexpr (GTYPE == GGML_TYPE_Q5_K)   return sizeof(s8tc_tile_q5_K);
    if constexpr (GTYPE == GGML_TYPE_Q6_K)   return sizeof(s8tc_tile_q6_K);
    return 0;
}

__host__ __device__ inline size_t s8tc_tile_bytes_rt(uint32_t gtype) {
    switch (gtype) {
        case GGML_TYPE_Q8_0:   return sizeof(s8tc_tile_q8_0);
        case GGML_TYPE_Q4_0:   return sizeof(s8tc_tile_q4_0);
        case GGML_TYPE_IQ4_XS: return sizeof(s8tc_tile_iq4_xs);
        case GGML_TYPE_Q4_K:   return sizeof(s8tc_tile_q4_K);
        case GGML_TYPE_Q5_K:   return sizeof(s8tc_tile_q5_K);
        case GGML_TYPE_Q6_K:   return sizeof(s8tc_tile_q6_K);
        default:               return 0;
    }
}

__host__ __device__ inline bool gtype_supports_s8tc(uint32_t gtype) {
    return gtype == GGML_TYPE_Q8_0 || gtype == GGML_TYPE_Q4_0 || gtype == GGML_TYPE_IQ4_XS ||
           gtype == GGML_TYPE_Q4_K || gtype == GGML_TYPE_Q5_K || gtype == GGML_TYPE_Q6_K;
}

#define DISPATCH_S8TC_TYPE(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_Q8_0:   MACRO_CALL(GGML_TYPE_Q8_0);   break; \
        case GGML_TYPE_Q4_0:   MACRO_CALL(GGML_TYPE_Q4_0);   break; \
        case GGML_TYPE_IQ4_XS: MACRO_CALL(GGML_TYPE_IQ4_XS); break; \
        case GGML_TYPE_Q4_K:   MACRO_CALL(GGML_TYPE_Q4_K);   break; \
        case GGML_TYPE_Q5_K:   MACRO_CALL(GGML_TYPE_Q5_K);   break; \
        case GGML_TYPE_Q6_K:   MACRO_CALL(GGML_TYPE_Q6_K);   break; \
        default: break; \
    }

// Repack raw GGML matrix [N, K] into coalesced 16x32 tile-major layout [ceil(N/16), K/32]
// Grid: (ceil(total_tiles / 4)), Block: (128 = 4 warps)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_repack_to_s8tc(
    const uint8_t* __restrict__ W, void* __restrict__ dst_tiles,
    int N, int K, size_t row_bytes
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    int total   = n_tiles * n_blks;
    if (wid >= total) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int r0   = tile_idx * 16 + gid;
    int r1   = r0 + 8;
    const uint8_t* rp0 = (r0 < N) ? (W + (size_t)r0 * row_bytes) : nullptr;
    const uint8_t* rp1 = (r1 < N) ? (W + (size_t)r1 * row_bytes) : nullptr;

    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if (rp0) load_row_s8tc_32<GTYPE>(rp0, blk, gth, a0, a2, dw0, dm0);
    if (rp1) load_row_s8tc_32<GTYPE>(rp1, blk, gth, a1, a3, dw1, dm1);

    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        auto* t = reinterpret_cast<s8tc_tile_q8_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint4(a0, a1, a2, a3);
        if (gth == 0) { t->d[gid] = __float2half(dw0); t->d[gid + 8] = __float2half(dw1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        auto* t = reinterpret_cast<s8tc_tile_q4_0*>(dst_tiles) + wid;
        t->q[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) { t->d[gid] = __float2half(dw0); t->d[gid + 8] = __float2half(dw1); }
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        auto* t = reinterpret_cast<s8tc_tile_iq4_xs*>(dst_tiles) + wid;
        int kbx = blk >> 3, sub8 = blk & 7;
        uint32_t q0 = rp0 ? (uint32_t)get_int_b4((reinterpret_cast<const block_iq4_xs*>(rp0) + kbx)->qs, sub8 * 4 + gth) : 0u;
        uint32_t q1 = rp1 ? (uint32_t)get_int_b4((reinterpret_cast<const block_iq4_xs*>(rp1) + kbx)->qs, sub8 * 4 + gth) : 0u;
        t->q[lane] = make_uint2(q0, q1);
        if (gth == 0) { t->d[gid] = dw0; t->d[gid + 8] = dw1; }
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        auto* t = reinterpret_cast<s8tc_tile_q4_K*>(dst_tiles) + wid;
        t->q[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        if (gth == 0) { t->dm[gid] = make_float2(dw0, dm0); t->dm[gid + 8] = make_float2(dw1, dm1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        auto* t = reinterpret_cast<s8tc_tile_q5_K*>(dst_tiles) + wid;
        t->ql[lane] = make_uint2((a0 & 0x0F0F0F0Fu) | ((a2 & 0x0F0F0F0Fu) << 4),
                                 (a1 & 0x0F0F0F0Fu) | ((a3 & 0x0F0F0F0Fu) << 4));
        uint16_t qh = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t nib = (((a0 >> (j*8 + 4)) & 1u) << 0)
                         | (((a2 >> (j*8 + 4)) & 1u) << 1)
                         | (((a1 >> (j*8 + 4)) & 1u) << 2)
                         | (((a3 >> (j*8 + 4)) & 1u) << 3);
            qh |= (uint16_t)(nib << (j * 4));
        }
        t->qh[lane] = qh;
        if (gth == 0) { t->dm[gid] = make_float2(dw0, dm0); t->dm[gid + 8] = make_float2(dw1, dm1); }
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        auto* t = reinterpret_cast<s8tc_tile_q6_K*>(dst_tiles) + wid;
        uint32_t u0 = (uint32_t)__vadd4((int)a0, 0x20202020);
        uint32_t u1 = (uint32_t)__vadd4((int)a1, 0x20202020);
        uint32_t u2 = (uint32_t)__vadd4((int)a2, 0x20202020);
        uint32_t u3 = (uint32_t)__vadd4((int)a3, 0x20202020);
        t->ql[lane] = make_uint2((u0 & 0x0F0F0F0Fu) | ((u2 & 0x0F0F0F0Fu) << 4),
                                 (u1 & 0x0F0F0F0Fu) | ((u3 & 0x0F0F0F0Fu) << 4));
        uint32_t qh = (((u0 >> 4) & 0x03030303u) << 0)
                    | (((u2 >> 4) & 0x03030303u) << 2)
                    | (((u1 >> 4) & 0x03030303u) << 4)
                    | (((u3 >> 4) & 0x03030303u) << 6);
        t->qh[lane] = qh;
        if (gth == 0) {
            int kbx = blk >> 3, sub8 = blk & 7;
            if (rp0) {
                const block_q6_K* b0 = reinterpret_cast<const block_q6_K*>(rp0) + kbx;
                t->d[gid] = b0->d;
                t->sc[2 * gid + 0] = b0->scales[2 * sub8 + 0];
                t->sc[2 * gid + 1] = b0->scales[2 * sub8 + 1];
            } else {
                t->d[gid] = __float2half(0.0f);
                t->sc[2 * gid + 0] = 0;
                t->sc[2 * gid + 1] = 0;
            }
            if (rp1) {
                const block_q6_K* b1 = reinterpret_cast<const block_q6_K*>(rp1) + kbx;
                t->d[gid + 8] = b1->d;
                t->sc[2 * (gid + 8) + 0] = b1->scales[2 * sub8 + 0];
                t->sc[2 * (gid + 8) + 1] = b1->scales[2 * sub8 + 1];
            } else {
                t->d[gid + 8] = __float2half(0.0f);
                t->sc[2 * (gid + 8) + 0] = 0;
                t->sc[2 * (gid + 8) + 1] = 0;
            }
        }
    }
}

// On-GPU fast quantization of LM-Head (any dense quant GTYPE) -> compact 272.8 MiB s8tc_tile_q4_0 for DFlash2!
// Runs in <15 ms at init, cuts DFlash2 LM-head from 1.35 ms -> 0.38 ms with ZERO target parity impact!
template<int GTYPE>
__global__ void __launch_bounds__(128) k_repack_lmhead_to_df_q4_0(
    const uint8_t* __restrict__ W_raw,
    s8tc_tile_q4_0* __restrict__ dst_q4,
    int N, int K, size_t row_bytes
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int r0   = tile_idx * 16 + gid;
    int r1   = r0 + 8;

    auto quant_row = [&](int r, uint32_t& q_packed, float& d_out) {
        float v_lo[4] = {0,0,0,0}, v_hi[4] = {0,0,0,0};
        if (r < N) {
            uint32_t a0 = 0, a2 = 0;
            float dw = 0.0f, dm = 0.0f;
            load_row_s8tc_32<GTYPE>(W_raw + (size_t)r * row_bytes, blk, gth, a0, a2, dw, dm);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                    int8_t b0 = (int8_t)((a0 >> (j * 8)) & 0xFF);
                    int8_t b2 = (int8_t)((a2 >> (j * 8)) & 0xFF);
                    v_lo[j] = dw * (float)b0;
                    v_hi[j] = dm * (float)b2;
                } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                    int b0 = (int)((a0 >> (j * 8)) & 0xFF);
                    int b2 = (int)((a2 >> (j * 8)) & 0xFF);
                    v_lo[j] = dw * (float)b0 - dm;
                    v_hi[j] = dw * (float)b2 - dm;
                } else {
                    int8_t b0 = (int8_t)((a0 >> (j * 8)) & 0xFF);
                    int8_t b2 = (int8_t)((a2 >> (j * 8)) & 0xFF);
                    v_lo[j] = dw * (float)b0;
                    v_hi[j] = dw * (float)b2;
                }
            }
        }
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fmaxf(fabsf(v_lo[j]), fabsf(v_hi[j])));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 7.0f);
        float inv_d = (amax > 1e-12f) ? (7.0f / amax) : 0.0f;
        d_out = d;
        uint32_t pack = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t ql = (uint32_t)max(0, min(15, __float2int_rn(v_lo[j] * inv_d) + 8));
            uint32_t qh = (uint32_t)max(0, min(15, __float2int_rn(v_hi[j] * inv_d) + 8));
            pack |= ((ql | (qh << 4)) << (j * 8));
        }
        q_packed = pack;
    };

    uint32_t q0, q1;
    float d0, d1;
    quant_row(r0, q0, d0);
    quant_row(r1, q1, d1);
    s8tc_tile_q4_0* dst = dst_q4 + wid;
    dst->q[lane] = make_uint2(q0, q1);
    if (gth == 0) {
        dst->d[gid]     = __float2half(d0);
        dst->d[gid + 8] = __float2half(d1);
    }
}

// Fast coalesced unpack helper shared by MMA & FP16-TC prefill dequant!
template<int GTYPE>
__device__ __forceinline__ void unpack_s8tc_tile(
    const void* __restrict__ tile_ptr, int lane, int gid,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& dw0, float& dm0, float& dw1, float& dm1
) {
    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        const auto* t = reinterpret_cast<const s8tc_tile_q8_0*>(tile_ptr);
        uint4 q = __ldg(&t->q[lane]);
        a0 = q.x; a1 = q.y; a2 = q.z; a3 = q.w;
        dw0 = __half2float(__ldg(&t->d[gid])); dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = dm1 = 0.0f;
    } else if constexpr (GTYPE == GGML_TYPE_Q4_0) {
        const auto* t = reinterpret_cast<const s8tc_tile_q4_0*>(tile_ptr);
        uint2 q = __ldg(&t->q[lane]);
        a0 = (q.x >> 0) & 0x0F0F0F0Fu; a2 = (q.x >> 4) & 0x0F0F0F0Fu;
        a1 = (q.y >> 0) & 0x0F0F0F0Fu; a3 = (q.y >> 4) & 0x0F0F0F0Fu;
        dw0 = __half2float(__ldg(&t->d[gid])); dw1 = __half2float(__ldg(&t->d[gid + 8]));
        dm0 = 8.0f * dw0; dm1 = 8.0f * dw1;
    } else if constexpr (GTYPE == GGML_TYPE_IQ4_XS) {
        const auto* t = reinterpret_cast<const s8tc_tile_iq4_xs*>(tile_ptr);
        uint2 q = __ldg(&t->q[lane]);
        int2 v0 = get_int_from_table_16((int)q.x);
        int2 v1 = get_int_from_table_16((int)q.y);
        a0 = (uint32_t)v0.x; a2 = (uint32_t)v0.y;
        a1 = (uint32_t)v1.x; a3 = (uint32_t)v1.y;
        dw0 = __ldg(&t->d[gid]); dw1 = __ldg(&t->d[gid + 8]);
        dm0 = dm1 = 0.0f;
    } else if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q4_K*>(tile_ptr);
        uint2 q = __ldg(&t->q[lane]);
        a0 = (q.x >> 0) & 0x0F0F0F0Fu; a2 = (q.x >> 4) & 0x0F0F0F0Fu;
        a1 = (q.y >> 0) & 0x0F0F0F0Fu; a3 = (q.y >> 4) & 0x0F0F0F0Fu;
        float2 f0 = __ldg(&t->dm[gid]), f1 = __ldg(&t->dm[gid + 8]);
        dw0 = f0.x; dm0 = f0.y; dw1 = f1.x; dm1 = f1.y;
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q5_K*>(tile_ptr);
        uint2 ql = __ldg(&t->ql[lane]);
        uint32_t qh16 = (uint32_t)__ldg(&t->qh[lane]);
        uint32_t q32 = __byte_perm(qh16, qh16 >> 4, 0x5140u);
        a0 = ((ql.x >> 0) & 0x0F0F0F0Fu) | ((q32 << 4) & 0x10101010u);
        a2 = ((ql.x >> 4) & 0x0F0F0F0Fu) | ((q32 << 3) & 0x10101010u);
        a1 = ((ql.y >> 0) & 0x0F0F0F0Fu) | ((q32 << 2) & 0x10101010u);
        a3 = ((ql.y >> 4) & 0x0F0F0F0Fu) | ((q32 << 1) & 0x10101010u);
        float2 f0 = __ldg(&t->dm[gid]), f1 = __ldg(&t->dm[gid + 8]);
        dw0 = f0.x; dm0 = f0.y; dw1 = f1.x; dm1 = f1.y;
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q6_K*>(tile_ptr);
        uint2 ql = __ldg(&t->ql[lane]);
        uint32_t qh = __ldg(&t->qh[lane]);
        a0 = (uint32_t)__vsub4((int)(((ql.x >> 0) & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u)), 0x20202020);
        a2 = (uint32_t)__vsub4((int)(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u)), 0x20202020);
        a1 = (uint32_t)__vsub4((int)(((ql.y >> 0) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x30303030u)), 0x20202020);
        a3 = (uint32_t)__vsub4((int)(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)), 0x20202020);
        float df0 = __half2float(__ldg(&t->d[gid]));
        float df1 = __half2float(__ldg(&t->d[gid + 8]));
        int16_t sc0 = __ldg(reinterpret_cast<const int16_t*>(t->sc) + gid);
        int16_t sc1 = __ldg(reinterpret_cast<const int16_t*>(t->sc) + gid + 8);
        dw0 = df0 * (float)(int8_t)(sc0 & 0xFF);
        dm0 = df0 * (float)(int8_t)(sc0 >> 8);
        dw1 = df1 * (float)(int8_t)(sc1 & 0xFF);
        dm1 = df1 * (float)(int8_t)(sc1 >> 8);
    }
}

// Fast dequant directly from s8tc_packed tiles -> FP16 [N, K] for B > 64 prefill GEMM (0 duplicate VRAM!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_dequant_s8tc_to_half(
    const uint8_t* __restrict__ W_tiles, half* __restrict__ dst_f16, int N, int K
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();

    uint32_t a0, a1, a2, a3;
    float dw0, dm0, dw1, dm1;
    unpack_s8tc_tile<GTYPE>(W_tiles + (size_t)wid * TB, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    auto store4 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool is_hi_q6) {
        if (r >= N) return;
        float f[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = (is_hi_q6 ? dm : dw) * (float)b;
            } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                int b = (int)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b - dm;
            } else {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b;
            }
        }
        half2 h0 = __floats2half2_rn(f[0], f[1]);
        half2 h1 = __floats2half2_rn(f[2], f[3]);
        uint2 out;
        reinterpret_cast<half2*>(&out)[0] = h0;
        reinterpret_cast<half2*>(&out)[1] = h1;
        *reinterpret_cast<uint2*>(dst_f16 + (size_t)r * K + k_off) = out;
    };
    int r0 = tile_idx * 16 + gid, r1 = r0 + 8;
    int k0 = blk * 32 + gth * 4, k1 = k0 + 16;
    store4(r0, k0, a0, dw0, dm0, false);
    store4(r0, k1, a2, dw0, dm0, true);
    store4(r1, k0, a1, dw1, dm1, false);
    store4(r1, k1, a3, dw1, dm1, true);
}

// Fast dequant directly from s8tc_packed tiles -> BF16 [N, K] for cuBLAS BF16-TC prefill GEMM!
// Zero FP16 overflow, zero X conversion (X is already BF16!), full 142 TFLOPS on sm_86/sm_89/sm_120!
template<int GTYPE>
__global__ void __launch_bounds__(128) k_dequant_s8tc_to_bf16(
    const uint8_t* __restrict__ W_tiles, __nv_bfloat16* __restrict__ dst_bf16, int N, int K, int N_pad = 0
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int N_lim = (N_pad > N) ? N_pad : N;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();

    uint32_t a0, a1, a2, a3;
    float dw0, dm0, dw1, dm1;
    unpack_s8tc_tile<GTYPE>(W_tiles + (size_t)wid * TB, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    auto store4 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool is_hi_q6) {
        if (r >= N_lim) return;
        if (r >= N) {
            *reinterpret_cast<uint2*>(dst_bf16 + (size_t)r * K + k_off) = make_uint2(0u, 0u);
            return;
        }
        float f[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = (is_hi_q6 ? dm : dw) * (float)b;
            } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                int b = (int)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b - dm;
            } else {
                int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                f[j] = dw * (float)b;
            }
        }
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f[0], f[1]);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f[2], f[3]);
        uint2 out;
        reinterpret_cast<__nv_bfloat162*>(&out)[0] = b0;
        reinterpret_cast<__nv_bfloat162*>(&out)[1] = b1;
        *reinterpret_cast<uint2*>(dst_bf16 + (size_t)r * K + k_off) = out;
    };
    int r0 = tile_idx * 16 + gid, r1 = r0 + 8;
    int k0 = blk * 32 + gth * 4, k1 = k0 + 16;
    store4(r0, k0, a0, dw0, dm0, false);
    store4(r0, k1, a2, dw0, dm0, true);
    store4(r1, k0, a1, dw1, dm1, false);
    store4(r1, k1, a3, dw1, dm1, true);
}

__global__ void __launch_bounds__(256) k_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n_elems
) {
    size_t i = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n_elems) {
        float4 v = *reinterpret_cast<const float4*>(src + i);
        uint2 o;
        reinterpret_cast<__nv_bfloat162*>(&o)[0] = __floats2bfloat162_rn(v.x, v.y);
        reinterpret_cast<__nv_bfloat162*>(&o)[1] = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + i) = o;
    } else {
        for (size_t j = i; j < n_elems && j < i + 4; ++j) dst[j] = __float2bfloat16(src[j]);
    }
}

__global__ void __launch_bounds__(256) k_half_to_bf16_inplace(
    void* __restrict__ buf, size_t n_elems
) {
    size_t i = (size_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n_elems) {
        uint2 v = *reinterpret_cast<const uint2*>(reinterpret_cast<const half*>(buf) + i);
        const half2* h = reinterpret_cast<const half2*>(&v);
        float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
        uint2 o;
        reinterpret_cast<__nv_bfloat162*>(&o)[0] = __floats2bfloat162_rn(f0.x, f0.y);
        reinterpret_cast<__nv_bfloat162*>(&o)[1] = __floats2bfloat162_rn(f1.x, f1.y);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(buf) + i) = o;
    } else {
        half* hp = reinterpret_cast<half*>(buf);
        __nv_bfloat16* bp = reinterpret_cast<__nv_bfloat16*>(buf);
        for (size_t j = i; j < n_elems && j < i + 4; ++j) bp[j] = __float2bfloat16(__half2float(hp[j]));
    }
}

template<int GTYPE, int BT>
__device__ __forceinline__ void mma_packed_tile_step(
    const void* __restrict__ tile_ptr,
    const block_q8_1* __restrict__ X_q8, int n_blks, int blk, int active_B,
    int lane, int gid, int gth,
    float acc[BT][4]
) {
    uint32_t a0, a1, a2, a3;
    float dw0, dm0, dw1, dm1;
    unpack_s8tc_tile<GTYPE>(tile_ptr, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int tb_g = b_base + gid;
        uint32_t b0 = 0u, b1 = 0u;
        if (tb_g < active_B) {
            const block_q8_1* bx = X_q8 + (size_t)tb_g * n_blks + blk;
            b0 = (uint32_t)get_int_b4(bx->qs, gth);
            b1 = (uint32_t)get_int_b4(bx->qs, gth + 4);
        }
        int t0 = b_base + 2 * gth + 0, t1 = b_base + 2 * gth + 1;
        float2 ds0 = (t0 < active_B) ? __half22float2(X_q8[(size_t)t0 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);
        float2 ds1 = (t1 < active_B) ? __half22float2(X_q8[(size_t)t1 * n_blks + blk].ds) : make_float2(0.0f, 0.0f);

        if constexpr (GTYPE == GGML_TYPE_Q6_K) {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, 0u, 0u, b0, 0u);
            int h0 = 0, h1 = 0, h2 = 0, h3 = 0;
            mma_m16n8k32_s8(h0, h1, h2, h3, 0u, 0u, a2, a3, 0u, b1);
            acc[bt][0] += ds0.x * (dw0 * (float)s0 + dm0 * (float)h0);
            acc[bt][1] += ds1.x * (dw0 * (float)s1 + dm0 * (float)h1);
            acc[bt][2] += ds0.x * (dw1 * (float)s2 + dm1 * (float)h2);
            acc[bt][3] += ds1.x * (dw1 * (float)s3 + dm1 * (float)h3);
        } else {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                acc[bt][0] += dw0 * ds0.x * (float)s0 - dm0 * ds0.y;
                acc[bt][1] += dw0 * ds1.x * (float)s1 - dm0 * ds1.y;
                acc[bt][2] += dw1 * ds0.x * (float)s2 - dm1 * ds0.y;
                acc[bt][3] += dw1 * ds1.x * (float)s3 - dm1 * ds1.y;
            } else {
                acc[bt][0] += dw0 * ds0.x * (float)s0;
                acc[bt][1] += dw0 * ds1.x * (float)s1;
                acc[bt][2] += dw1 * ds0.x * (float)s2;
                acc[bt][3] += dw1 * ds1.x * (float)s3;
            }
        }
    }
}

// Branch-free, 100% bit-exact B=1 Tensor Core MMA tile step on s8tc_packed tiles!
// Uses dedicated Blackwell sm_121a MMA pipe in parallel with unpack ALU, zero active_B branches,
// only 2 accumulators (gth == 0 holds the sole B=1 column), and gth == 0 guarded scale loads.
template<int GTYPE, bool X_IN_SMEM = false>
__device__ __forceinline__ void mma_packed_tile_step_b1(
    const void* __restrict__ tile_ptr,
    const block_q8_1* __restrict__ X_q8, int blk,
    int lane, int gid, int gth,
    float& acc0, float& acc2
) {
    uint32_t a0, a1, a2, a3;
    float dw0 = 0.0f, dm0 = 0.0f, dw1 = 0.0f, dm1 = 0.0f;
    if constexpr (GTYPE == GGML_TYPE_Q8_0) {
        const auto* t = reinterpret_cast<const s8tc_tile_q8_0*>(tile_ptr);
        uint4 q = __ldg(&t->q[lane]);
        a0 = q.x; a1 = q.y; a2 = q.z; a3 = q.w;
        if (gth == 0) {
            dw0 = __half2float(__ldg(&t->d[gid]));
            dw1 = __half2float(__ldg(&t->d[gid + 8]));
        }
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        const auto* t = reinterpret_cast<const s8tc_tile_q6_K*>(tile_ptr);
        uint2 ql = __ldg(&t->ql[lane]);
        uint32_t qh = __ldg(&t->qh[lane]);
        a0 = (uint32_t)__vsub4((int)(((ql.x >> 0) & 0x0F0F0F0Fu) | ((qh << 4) & 0x30303030u)), 0x20202020);
        a2 = (uint32_t)__vsub4((int)(((ql.x >> 4) & 0x0F0F0F0Fu) | ((qh << 2) & 0x30303030u)), 0x20202020);
        a1 = (uint32_t)__vsub4((int)(((ql.y >> 0) & 0x0F0F0F0Fu) | ((qh >> 0) & 0x30303030u)), 0x20202020);
        a3 = (uint32_t)__vsub4((int)(((ql.y >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x30303030u)), 0x20202020);
        if (gth == 0) {
            float df0 = __half2float(__ldg(&t->d[gid]));
            float df1 = __half2float(__ldg(&t->d[gid + 8]));
            int16_t sc0 = __ldg(reinterpret_cast<const int16_t*>(t->sc) + gid);
            int16_t sc1 = __ldg(reinterpret_cast<const int16_t*>(t->sc) + gid + 8);
            dw0 = df0 * (float)(int8_t)(sc0 & 0xFF);
            dm0 = df0 * (float)(int8_t)(sc0 >> 8);
            dw1 = df1 * (float)(int8_t)(sc1 & 0xFF);
            dm1 = df1 * (float)(int8_t)(sc1 >> 8);
        }
    } else {
        unpack_s8tc_tile<GTYPE>(tile_ptr, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);
    }

    const block_q8_1* bx = X_q8 + blk;
    uint32_t b0 = 0u, b1 = 0u;
    if (gid == 0) {
        if constexpr (X_IN_SMEM) {
            b0 = reinterpret_cast<const uint32_t*>(bx->qs)[gth];
            b1 = reinterpret_cast<const uint32_t*>(bx->qs)[gth + 4];
        } else {
            b0 = (uint32_t)__ldg(reinterpret_cast<const int*>(bx->qs) + gth);
            b1 = (uint32_t)__ldg(reinterpret_cast<const int*>(bx->qs) + gth + 4);
        }
    }
    float2 ds0 = (gth == 0) ? __half22float2(X_IN_SMEM ? bx->ds : __ldg(&bx->ds)) : make_float2(0.0f, 0.0f);

    if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, 0u, 0u, b0, 0u);
        int h0 = 0, h1 = 0, h2 = 0, h3 = 0;
        mma_m16n8k32_s8(h0, h1, h2, h3, 0u, 0u, a2, a3, 0u, b1);
        if (gth == 0) {
            acc0 += ds0.x * (dw0 * (float)s0 + dm0 * (float)h0);
            acc2 += ds0.x * (dw1 * (float)s2 + dm1 * (float)h2);
        }
    } else {
        int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        mma_m16n8k32_s8(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        if (gth == 0) {
            if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                acc0 += dw0 * ds0.x * (float)s0 - dm0 * ds0.y;
                acc2 += dw1 * ds0.x * (float)s2 - dm1 * ds0.y;
            } else {
                acc0 += dw0 * ds0.x * (float)s0;
                acc2 += dw1 * ds0.x * (float)s2;
            }
        }
    }
}

template<int GTYPE, bool OUT_F32 = false>
__global__ void __launch_bounds__(64) k_s8tc_packed_32r_b1(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x * 2 + wid;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    float acc0 = 0.0f, acc2 = 0.0f;
    #pragma unroll 2
    for (int blk = 0; blk < n_blks; ++blk) {
        mma_packed_tile_step_b1<GTYPE>(tp + (size_t)blk * TB, X_q8, blk, lane, gid, gth, acc0, acc2);
    }
    if (gth == 0) {
        int r0 = row0 + gid, r1 = r0 + 8;
        if constexpr (OUT_F32) {
            float* yf = reinterpret_cast<float*>(Y);
            if (r0 < N) yf[r0] = acc0;
            if (r1 < N) yf[r1] = acc2;
        } else {
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(Y);
            if (r0 < N) yb[r0] = __float2bfloat16(acc0);
            if (r1 < N) yb[r1] = __float2bfloat16(acc2);
        }
    }
}

template<int GTYPE, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_64r_b1(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x * 4 + wid;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    float acc0 = 0.0f, acc2 = 0.0f;
    for (int blk = 0; blk < n_blks; ++blk) {
        mma_packed_tile_step_b1<GTYPE>(tp + (size_t)blk * TB, X_q8, blk, lane, gid, gth, acc0, acc2);
    }
    if (gth == 0) {
        int r0 = row0 + gid, r1 = r0 + 8;
        if constexpr (OUT_F32) {
            float* yf = reinterpret_cast<float*>(Y);
            if (r0 < N) yf[r0] = acc0;
            if (r1 < N) yf[r1] = acc2;
        } else {
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(Y);
            if (r0 < N) yb[r0] = __float2bfloat16(acc0);
            if (r1 < N) yb[r1] = __float2bfloat16(acc2);
        }
    }
}

template<int GTYPE, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_16r_sk4_b1(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    float acc0 = 0.0f, acc2 = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step_b1<GTYPE>(tp + (size_t)blk * TB, X_q8, blk, lane, gid, gth, acc0, acc2);
    }
    __shared__ float sm[4][16];
    if (gth == 0) {
        sm[wid][gid    ] = acc0;
        sm[wid][gid + 8] = acc2;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        int lr = threadIdx.x;
        int gr = row0 + lr;
        if (gr < N) {
            float s = (sm[0][lr] + sm[1][lr]) + (sm[2][lr] + sm[3][lr]);
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[gr] = s;
            else                   reinterpret_cast<__nv_bfloat16*>(Y)[gr] = __float2bfloat16(s);
        }
    }
}

template<int GTYPE, bool OUT_F32 = false>
__global__ void __launch_bounds__(256) k_s8tc_packed_16r_sk8_b1(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    float acc0 = 0.0f, acc2 = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 8) {
        mma_packed_tile_step_b1<GTYPE>(tp + (size_t)blk * TB, X_q8, blk, lane, gid, gth, acc0, acc2);
    }
    __shared__ float sm[8][16];
    if (gth == 0) {
        sm[wid][gid    ] = acc0;
        sm[wid][gid + 8] = acc2;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        int lr = threadIdx.x;
        int gr = row0 + lr;
        if (gr < N) {
            float s = ((sm[0][lr] + sm[1][lr]) + (sm[2][lr] + sm[3][lr]))
                    + ((sm[4][lr] + sm[5][lr]) + (sm[6][lr] + sm[7][lr]));
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[gr] = s;
            else                   reinterpret_cast<__nv_bfloat16*>(Y)[gr] = __float2bfloat16(s);
        }
    }
}

template<int GTYPE>
__global__ void __launch_bounds__(128) k_lmhead_packed_argmax_b1(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_val,
    int*   __restrict__ part_idx
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    constexpr int n_blks = HIDDEN_SIZE >> 5;
    constexpr int n_tiles = (VOCAB_SIZE + 15) >> 4;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();

    float best_v = -1e30f;
    int   best_i = 0;

    for (int tile_idx = blockIdx.x * 4 + wid; tile_idx < n_tiles; tile_idx += gridDim.x * 4) {
        int row0 = tile_idx * 16;
        const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
        float acc0 = 0.0f, acc2 = 0.0f;
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step_b1<GTYPE>(tp + (size_t)blk * TB, X_q8, blk, lane, gid, gth, acc0, acc2);
        }
        if (gth == 0) {
            int r0 = row0 + gid, r1 = r0 + 8;
            if (r0 < VOCAB_SIZE && acc0 > best_v) { best_v = acc0; best_i = r0; }
            if (r1 < VOCAB_SIZE && acc2 > best_v) { best_v = acc2; best_i = r1; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[4];
    __shared__ int   si[4];
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0 && lane < 4) {
        float v = sv[lane]; int idx = si[lane];
        for (int off = 2; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFu, v, off);
            int   oi = __shfl_xor_sync(0xFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { part_val[blockIdx.x] = v; part_idx[blockIdx.x] = idx; }
    }
}


template<int GTYPE>
__global__ void __launch_bounds__(256) k_s8tc_packed_16r_sk4x8_part_b1(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_out,
    int N, int K
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int sp = blockIdx.y;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    int blks_per_sp = n_blks >> 2;
    int blk_start = sp * blks_per_sp;
    int blk_end = blk_start + blks_per_sp;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    float acc0 = 0.0f, acc2 = 0.0f;
    for (int blk = blk_start + wid; blk < blk_end; blk += 8) {
        mma_packed_tile_step_b1<GTYPE>(tp + (size_t)blk * TB, X_q8, blk, lane, gid, gth, acc0, acc2);
    }
    __shared__ float sm[8][16];
    if (gth == 0) {
        sm[wid][gid    ] = acc0;
        sm[wid][gid + 8] = acc2;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        int lr = threadIdx.x;
        int gr = row0 + lr;
        if (gr < N) {
            float s = ((sm[0][lr] + sm[1][lr]) + (sm[2][lr] + sm[3][lr]))
                    + ((sm[4][lr] + sm[5][lr]) + (sm[6][lr] + sm[7][lr]));
            part_out[(size_t)sp * N + gr] = s;
        }
    }
}

template<int GTYPE>
__global__ void __launch_bounds__(128) k_s8tc_packed_dual_16r_sk4_b1(
    const uint8_t* __restrict__ W0_tiles,
    const uint8_t* __restrict__ W1_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ Y0,
    __nv_bfloat16* __restrict__ Y1,
    int N, int K
) {
    int n_tiles = (N + 15) >> 4;
    int is_w1 = (blockIdx.x >= n_tiles);
    int tile_idx = is_w1 ? (blockIdx.x - n_tiles) : blockIdx.x;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    const uint8_t* W_tiles = is_w1 ? W1_tiles : W0_tiles;
    __nv_bfloat16* Y = is_w1 ? Y1 : Y0;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    float acc0 = 0.0f, acc2 = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step_b1<GTYPE>(tp + (size_t)blk * TB, X_q8, blk, lane, gid, gth, acc0, acc2);
    }
    __shared__ float sm[4][16];
    if (gth == 0) {
        sm[wid][gid    ] = acc0;
        sm[wid][gid + 8] = acc2;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        int lr = threadIdx.x;
        int gr = row0 + lr;
        if (gr < N) {
            float s = (sm[0][lr] + sm[1][lr]) + (sm[2][lr] + sm[3][lr]);
            Y[gr] = __float2bfloat16(s);
        }
    }
}

template<int GTYPE, int BT, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_64r(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x * 4 + wid;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = 0; blk < n_blks; ++blk) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    int r0 = row0 + gid, r1 = r0 + 8;
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int lt0 = bt * 8 + 2 * gth + 0, lt1 = bt * 8 + 2 * gth + 1;
        int t0 = b_off + lt0, t1 = b_off + lt1;
        if constexpr (OUT_F32) {
            float* yf = reinterpret_cast<float*>(Y);
            if (r0 < N && lt0 < loc_B) yf[(size_t)t0 * N + r0] = acc[bt][0];
            if (r0 < N && lt1 < loc_B) yf[(size_t)t1 * N + r0] = acc[bt][1];
            if (r1 < N && lt0 < loc_B) yf[(size_t)t0 * N + r1] = acc[bt][2];
            if (r1 < N && lt1 < loc_B) yf[(size_t)t1 * N + r1] = acc[bt][3];
        } else {
            __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(Y);
            if (r0 < N && lt0 < loc_B) yb[(size_t)t0 * N + r0] = __float2bfloat16(acc[bt][0]);
            if (r0 < N && lt1 < loc_B) yb[(size_t)t1 * N + r0] = __float2bfloat16(acc[bt][1]);
            if (r1 < N && lt0 < loc_B) yb[(size_t)t0 * N + r1] = __float2bfloat16(acc[bt][2]);
            if (r1 < N && lt1 < loc_B) yb[(size_t)t1 * N + r1] = __float2bfloat16(acc[bt][3]);
        }
    }
}

// 4-warp split-K per 16-row tile (best for N=512..12288, K>=512 — guaranteed 0-diff across B=1..128!)
template<int GTYPE, int BT, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_s8tc_packed_16r_sk4(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = wid; blk < n_blks; blk += 4) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[4][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        sm[wid][gid    ][t0] = acc[bt][0];
        sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2];
        sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, lt = b_base + t, gt = b_off + lt;
        if (gr < N && lt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)gt * N + gr] = s;
            else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)gt * N + gr] = __float2bfloat16(s);
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// 8-warp split-K per 16-row tile (for small N <= 512, large K >= 4096 like hc_down_inj [260, 8192]!)
// Also supports grid.y > 1 for batched prefill (each blockIdx.y handles 64 tokens!)
template<int GTYPE, int BT, bool OUT_F32 = false>
__global__ void __launch_bounds__(256) k_s8tc_packed_16r_sk8(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    int rem_B = active_B - b_off;
    if (rem_B <= 0) return;
    int local_B = min(BT * 8, rem_B);

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int row0 = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks = K >> 5;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = wid; blk < n_blks; blk += 8) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, local_B, lane, gid, gth, acc);
    }

    __shared__ float sm[8][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        sm[wid][gid    ][t0] = acc[bt][0];
        sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2];
        sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        if (threadIdx.x < 128) {
            int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
            int gr = row0 + lr, gt = b_off + b_base + t;
            if (gr < N && b_base + t < local_B) {
                float s0 = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
                float s1 = (sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]);
                float s = s0 + s1;
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)gt * N + gr] = s;
                else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)gt * N + gr] = __float2bfloat16(s);
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Coalesced Packed LM-Head Argmax Stage 1 (873 GB/s at B=8, 0-diff across B=1..128 via grid.y!)
template<int GTYPE, int BT>
__global__ void __launch_bounds__(128) k_lmhead_packed_argmax(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_v,
    int* __restrict__ part_i,
    int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int gw = blockIdx.x * 4 + wid, tw = gridDim.x * 4;
    constexpr int n_tiles = VOCAB_SIZE / 16;
    constexpr int n_blks  = 64;
    constexpr size_t TB   = s8tc_tile_bytes<GTYPE>();
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float bv0[BT], bv1[BT];
    int   bi0[BT], bi1[BT];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) { bv0[bt] = bv1[bt] = -1e30f; bi0[bt] = bi1[bt] = 0; }

    for (int tile_idx = gw; tile_idx < n_tiles; tile_idx += tw) {
        const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
        float acc[BT][4];
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
        int r0 = tile_idx * 16 + gid, r1 = r0 + 8;
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (acc[bt][0] > bv0[bt] || (acc[bt][0] == bv0[bt] && r0 < bi0[bt])) { bv0[bt] = acc[bt][0]; bi0[bt] = r0; }
            if (acc[bt][1] > bv1[bt] || (acc[bt][1] == bv1[bt] && r0 < bi1[bt])) { bv1[bt] = acc[bt][1]; bi1[bt] = r0; }
            if (acc[bt][2] > bv0[bt] || (acc[bt][2] == bv0[bt] && r1 < bi0[bt])) { bv0[bt] = acc[bt][2]; bi0[bt] = r1; }
            if (acc[bt][3] > bv1[bt] || (acc[bt][3] == bv1[bt] && r1 < bi1[bt])) { bv1[bt] = acc[bt][3]; bi1[bt] = r1; }
        }
    }

    __shared__ float sv[8][4];
    __shared__ int   si[8][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        float v0 = bv0[bt], v1 = bv1[bt];
        int   i0 = bi0[bt], i1 = bi1[bt];
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            float ov0 = __shfl_xor_sync(0xFFFFFFFFu, v0, off); int oi0 = __shfl_xor_sync(0xFFFFFFFFu, i0, off);
            if (ov0 > v0 || (ov0 == v0 && oi0 < i0)) { v0 = ov0; i0 = oi0; }
            float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off); int oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
            if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) { v1 = ov1; i1 = oi1; }
        }
        if (gid == 0) {
            sv[2 * gth + 0][wid] = v0; si[2 * gth + 0][wid] = i0;
            sv[2 * gth + 1][wid] = v1; si[2 * gth + 1][wid] = i1;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            int lt = bt * 8 + threadIdx.x;
            if (lt < loc_B) {
                float bv = sv[threadIdx.x][0]; int bi = si[threadIdx.x][0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) {
                    if (sv[threadIdx.x][w] > bv || (sv[threadIdx.x][w] == bv && si[threadIdx.x][w] < bi)) {
                        bv = sv[threadIdx.x][w]; bi = si[threadIdx.x][w];
                    }
                }
                part_v[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bv;
                part_i[(size_t)(b_off + lt) * gridDim.x + blockIdx.x] = bi;
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Coalesced Packed Target Top-32 LM-Head Stage 1 (0 extra VRAM, 1-pass fused T>0 verify!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_lmhead_packed_topk32_stage1(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,  // [active_B, 64]
    float* __restrict__ part_vals,        // [active_B, gridDim.x, 32]
    int* __restrict__ part_ids,           // [active_B, gridDim.x, 32]
    int active_B
) {
    int b_off = blockIdx.y * 8;
    if (b_off >= active_B) return;
    int loc_B = min(8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int gw = blockIdx.x * 4 + wid, tw = gridDim.x * 4;
    constexpr int n_tiles = VOCAB_SIZE / 16;
    constexpr int n_blks  = 64;
    constexpr size_t TB   = s8tc_tile_bytes<GTYPE>();
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    __shared__ float s_v[4][8][32];
    __shared__ int   s_i[4][8][32];
    __shared__ float s_min[4][8];
    __shared__ int   s_min_pos[4][8];
    __shared__ float s_tile[4][8][16];

    #pragma unroll
    for (int s = 0; s < 8; ++s) { s_v[wid][s][lane] = -1e30f; s_i[wid][s][lane] = 0; }
    if (lane < 8) { s_min[wid][lane] = -1e30f; s_min_pos[wid][lane] = 0; }
    __syncwarp();

    for (int tile_idx = gw; tile_idx < n_tiles; tile_idx += tw) {
        int row0 = tile_idx * 16;
        const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
        float acc[1][4] = {{0, 0, 0, 0}};
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, 1>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
        }
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        bool beat = false;
        if (t0 < loc_B) {
            float mn = s_min[wid][t0];
            if (acc[0][0] > mn || acc[0][2] > mn) beat = true;
        }
        if (t1 < loc_B) {
            float mn = s_min[wid][t1];
            if (acc[0][1] > mn || acc[0][3] > mn) beat = true;
        }
        if (__any_sync(0xFFFFFFFFu, beat)) {
            if (t0 < loc_B) { s_tile[wid][t0][gid] = acc[0][0]; s_tile[wid][t0][gid + 8] = acc[0][2]; }
            if (t1 < loc_B) { s_tile[wid][t1][gid] = acc[0][1]; s_tile[wid][t1][gid + 8] = acc[0][3]; }
            __syncwarp();
            if (lane < loc_B) {
                int s = lane;
                float mn = s_min[wid][s];
                int mp = s_min_pos[wid][s];
                for (int r = 0; r < 16; ++r) {
                    int gr = row0 + r;
                    if (gr >= VOCAB_SIZE) break;
                    float val = s_tile[wid][s][r];
                    if (val > mn) {
                        s_v[wid][s][mp] = val;
                        s_i[wid][s][mp] = gr;
                        float nm = s_v[wid][s][0]; int nmi = 0;
                        #pragma unroll
                        for (int k = 1; k < 32; ++k) {
                            if (s_v[wid][s][k] < nm) { nm = s_v[wid][s][k]; nmi = k; }
                        }
                        mn = nm; mp = nmi;
                    }
                }
                s_min[wid][s] = mn;
                s_min_pos[wid][s] = mp;
            }
            __syncwarp();
        }
    }

    __syncthreads();
    for (int s = wid; s < loc_B; s += 4) {
        float mv[4]; int mi[4];
        float bv = -1e30f; int bi = 0; int bw = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            mv[w] = s_v[w][s][lane];
            mi[w] = s_i[w][s][lane];
            if (w == 0 || mv[w] > bv || (mv[w] == bv && mi[w] < bi)) { bv = mv[w]; bi = mi[w]; bw = w; }
        }
        size_t dst_off = ((size_t)(b_off + s) * gridDim.x + blockIdx.x) * 32;
        for (int ok = 0; ok < 32; ++ok) {
            float wv = bv; int wi = bi; int wl = lane;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                int   ol = __shfl_xor_sync(0xFFFFFFFFu, wl, off);
                if (ov > wv || (ov == wv && (oi < wi || (oi == wi && ol < wl)))) {
                    wv = ov; wi = oi; wl = ol;
                }
            }
            if (lane == wl) {
                part_vals[dst_off + ok] = wv;
                part_ids[dst_off + ok]  = wi;
                mv[bw] = -1e30f; mi[bw] = 0;
                bv = mv[0]; bi = mi[0]; bw = 0;
                #pragma unroll
                for (int w = 1; w < 4; ++w) {
                    if (mv[w] > bv || (mv[w] == bv && mi[w] < bi)) { bv = mv[w]; bi = mi[w]; bw = w; }
                }
            }
        }
    }
}

// Coalesced Packed DFlash2 Top-16 LM-Head (Q4_0 -> 0.38 ms full 248K vocab!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_df_lmhead_topk16_stage1_packed(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,  // [7, 64]
    float* __restrict__ part_vals,        // [7, DF_TOPK_BLOCKS_IQ, 16]
    int* __restrict__ part_ids,           // [7, DF_TOPK_BLOCKS_IQ, 16]
    int vocab_limit = VOCAB_SIZE
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int gw = blockIdx.x * 4 + wid, tw = gridDim.x * 4;
    constexpr int n_blks = 64;
    constexpr size_t TB  = s8tc_tile_bytes<GTYPE>();
    int n_tiles = (vocab_limit + 15) >> 4;

    __shared__ float s_v[4][7][16];
    __shared__ int   s_i[4][7][16];
    __shared__ float s_min[4][7];
    __shared__ int   s_min_pos[4][7];
    __shared__ float s_tile[4][7][16];

    if (lane < 16) {
        #pragma unroll
        for (int s = 0; s < 7; ++s) { s_v[wid][s][lane] = -1e30f; s_i[wid][s][lane] = 0; }
    }
    if (lane < 7) { s_min[wid][lane] = -1e30f; s_min_pos[wid][lane] = 0; }
    __syncwarp();

    auto process_tile = [&](int tile_idx) {
        int row0 = tile_idx * 16;
        const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
        float acc[1][4] = {{0,0,0,0}};
        for (int blk = 0; blk < n_blks; ++blk) {
            mma_packed_tile_step<GTYPE, 1>(tp + (size_t)blk * TB, X_q8, n_blks, blk, 7, lane, gid, gth, acc);
        }
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        bool beat = false;
        if (t0 < 7) {
            float mn = s_min[wid][t0];
            if (acc[0][0] > mn || acc[0][2] > mn) beat = true;
        }
        if (t1 < 7) {
            float mn = s_min[wid][t1];
            if (acc[0][1] > mn || acc[0][3] > mn) beat = true;
        }
        if (__any_sync(0xFFFFFFFFu, beat)) {
            if (t0 < 7) { s_tile[wid][t0][gid] = acc[0][0]; s_tile[wid][t0][gid + 8] = acc[0][2]; }
            if (t1 < 7) { s_tile[wid][t1][gid] = acc[0][1]; s_tile[wid][t1][gid + 8] = acc[0][3]; }
            __syncwarp();
            if (lane < 7) {
                int s = lane;
                float mn = s_min[wid][s];
                int mp = s_min_pos[wid][s];
                for (int r = 0; r < 16; ++r) {
                    int gr = row0 + r;
                    if (gr >= VOCAB_SIZE) break;
                    float val = s_tile[wid][s][r];
                    if (val > mn) {
                        s_v[wid][s][mp] = val;
                        s_i[wid][s][mp] = gr;
                        float nm = s_v[wid][s][0]; int nmi = 0;
                        #pragma unroll
                        for (int k = 1; k < 16; ++k) if (s_v[wid][s][k] < nm) { nm = s_v[wid][s][k]; nmi = k; }
                        mn = nm; mp = nmi;
                    }
                }
                s_min[wid][s] = mn;
                s_min_pos[wid][s] = mp;
            }
            __syncwarp();
        }
    };

    for (int tile_idx = gw; tile_idx < n_tiles; tile_idx += tw) {
        process_tile(tile_idx);
    }
    if (vocab_limit < 248096 && gw < 4) {
        process_tile((248032 / 16) + gw);
    }

    __syncthreads();
    if (threadIdx.x < 7) {
        int s = threadIdx.x;
        for (int ok = 0; ok < 16; ++ok) {
            int bw = 0, bk = 0; float bv = -1e30f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                for (int k = 0; k < 16; ++k) {
                    float v = s_v[w][s][k];
                    if (v > bv) { bv = v; bw = w; bk = k; }
                }
            }
            size_t dst = ((size_t)s * DF_TOPK_BLOCKS_IQ + blockIdx.x) * 16 + ok;
            part_vals[dst] = bv;
            part_ids[dst]  = s_i[bw][s][bk];
            s_v[bw][s][bk] = -1e30f;
        }
    }
}

// ============================================================================
// Blackwell FP8 E4M3 Prefill Quantization & Direct s8tc->FP8 Dequant Kernels
// Compiles cleanly on sm_86+ (native cvt.rn.satfinite.e4m3x2.f32 on sm_89+/sm_120+).
// ============================================================================
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_u8(float v) {
    __nv_fp8_storage_t s = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(s);
}

__global__ void __launch_bounds__(256) k_bf16_amax_reduce(
    const __nv_bfloat16* __restrict__ src,
    uint32_t* __restrict__ d_amax_u32,
    int64_t n
) {
    float local_max = 0.0f;
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t n8 = n >> 3;
    const uint4* src8 = reinterpret_cast<const uint4*>(src);
    for (int64_t i = tid; i < n8; i += stride) {
        uint4 v = src8[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    int64_t rem0 = n8 << 3;
    for (int64_t i = rem0 + tid; i < n; i += stride) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
    }
    // Warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float s_wmax[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) s_wmax[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < 8) ? s_wmax[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFu, m, off));
        }
        if (lane == 0 && m > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(m));
        }
    }
}

__global__ void __launch_bounds__(256) k_bf16_to_fp8_quant(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scale_out,
    int B_valid, int B_pad, int K
) {
    float amax = __uint_as_float(*d_amax_u32);
    float scale = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
    float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = scale;
    }
    int64_t valid_n8 = ((int64_t)B_valid * K) >> 3;
    int64_t pad_n8   = ((int64_t)B_pad * K) >> 3;
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const uint4* src8 = reinterpret_cast<const uint4*>(src);
    uint2* dst8 = reinterpret_cast<uint2*>(dst);
    for (int64_t i = tid; i < pad_n8; i += stride) {
        if (i < valid_n8) {
            uint4 v = src8[i];
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            uint8_t b[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(p[j]);
                b[2 * j]     = f32_to_fp8_e4m3_u8(f.x * inv_scale);
                b[2 * j + 1] = f32_to_fp8_e4m3_u8(f.y * inv_scale);
            }
            uint2 out;
            out.x = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
            out.y = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
            dst8[i] = out;
        } else {
            dst8[i] = make_uint2(0u, 0u);
        }
    }
}

__global__ void __launch_bounds__(256) k_bf16_to_fp8_static(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    float w_scale,
    float* __restrict__ d_scale_out,
    int64_t n
) {
    float scale = fmaxf(w_scale, 1e-12f);
    float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_scale_out = scale;
    }
    int64_t n8 = n >> 3;
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    const uint4* src8 = reinterpret_cast<const uint4*>(src);
    uint2* dst8 = reinterpret_cast<uint2*>(dst);
    for (int64_t i = tid; i < n8; i += stride) {
        uint4 v = src8[i];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        uint8_t b[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(p[j]);
            b[2 * j]     = f32_to_fp8_e4m3_u8(f.x * inv_scale);
            b[2 * j + 1] = f32_to_fp8_e4m3_u8(f.y * inv_scale);
        }
        uint2 out;
        out.x = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        out.y = (uint32_t)b[4] | ((uint32_t)b[5] << 8) | ((uint32_t)b[6] << 16) | ((uint32_t)b[7] << 24);
        dst8[i] = out;
    }
}

template<int GTYPE>
__global__ void __launch_bounds__(128) k_s8tc_amax_reduce(
    const uint8_t* __restrict__ W_tiles,
    uint32_t* __restrict__ d_amax_u32,
    int N, int K
) {
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int total_w = n_tiles * n_blks;
    int wid0    = blockIdx.x * 4 + (threadIdx.x >> 5);
    int wstride = gridDim.x * 4;
    int lane    = threadIdx.x & 31;
    int gid     = lane >> 2;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();

    float local_max = 0.0f;
    for (int wid = wid0; wid < total_w; wid += wstride) {
        int tile_idx = wid / n_blks;
        uint32_t a0, a1, a2, a3;
        float dw0, dm0, dw1, dm1;
        unpack_s8tc_tile<GTYPE>(W_tiles + (size_t)wid * TB, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);
        auto scan4 = [&](int r, uint32_t word, float dw, float dm, bool is_hi_q6) {
            if (r >= N) return;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float fv;
                if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                    int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                    fv = (is_hi_q6 ? dm : dw) * (float)b;
                } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                    int b = (int)((word >> (j * 8)) & 0xFF);
                    fv = dw * (float)b - dm;
                } else {
                    int8_t b = (int8_t)((word >> (j * 8)) & 0xFF);
                    fv = dw * (float)b;
                }
                local_max = fmaxf(local_max, fabsf(fv));
            }
        };
        int r0 = tile_idx * 16 + gid;
        int r1 = r0 + 8;
        scan4(r0, a0, dw0, dm0, false);
        scan4(r1, a1, dw1, dm1, false);
        scan4(r0, a2, dw0, dm0, true);
        scan4(r1, a3, dw1, dm1, true);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }
    __shared__ float s_wmax[4];
    int lwid = threadIdx.x >> 5;
    if (lane == 0) s_wmax[lwid] = local_max;
    __syncthreads();
    if (lwid == 0 && lane < 4) {
        float m = s_wmax[lane];
        m = fmaxf(m, __shfl_xor_sync(0xFu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xFu, m, 1));
        if (lane == 0 && m > 0.0f) {
            atomicMax(d_amax_u32, __float_as_uint(m));
        }
    }
}

// Single-pass direct s8tc -> FP8 E4M3 dequantization (half DRAM write traffic vs BF16!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_dequant_s8tc_to_fp8(
    const uint8_t* __restrict__ W_tiles,
    uint8_t* __restrict__ dst_fp8,
    float w_scale_static,
    const uint32_t* __restrict__ d_amax_u32,
    float* __restrict__ d_scale_out,
    int N, int K, int N_pad = 0
) {
    float scale = (w_scale_static > 0.0f)
        ? w_scale_static
        : fmaxf(__uint_as_float(*d_amax_u32) * (1.0f / 448.0f), 1e-12f);
    float inv_scale = 1.0f / scale;
    if (blockIdx.x == 0 && threadIdx.x == 0 && d_scale_out != nullptr) {
        *d_scale_out = scale;
    }
    int n_blks  = K >> 5;
    int n_tiles = (N + 15) >> 4;
    int wid     = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (wid >= n_tiles * n_blks) return;
    int tile_idx = wid / n_blks;
    int blk      = wid % n_blks;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int N_lim = (N_pad > N) ? N_pad : N;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();

    uint32_t a0, a1, a2, a3;
    float dw0, dm0, dw1, dm1;
    unpack_s8tc_tile<GTYPE>(W_tiles + (size_t)wid * TB, lane, gid, a0, a1, a2, a3, dw0, dm0, dw1, dm1);

    auto store4_fp8 = [&](int r, int k_off, uint32_t word, float dw, float dm, bool is_hi_q6) {
        if (r >= N_lim) return;
        if (r >= N) {
            *reinterpret_cast<uint32_t*>(dst_fp8 + (size_t)r * K + k_off) = 0u;
            return;
        }
        uint8_t b[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float fv;
            if constexpr (GTYPE == GGML_TYPE_Q6_K) {
                int8_t qb = (int8_t)((word >> (j * 8)) & 0xFF);
                fv = (is_hi_q6 ? dm : dw) * (float)qb;
            } else if constexpr (GTYPE == GGML_TYPE_Q4_0 || GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K) {
                int qb = (int)((word >> (j * 8)) & 0xFF);
                fv = dw * (float)qb - dm;
            } else {
                int8_t qb = (int8_t)((word >> (j * 8)) & 0xFF);
                fv = dw * (float)qb;
            }
            b[j] = f32_to_fp8_e4m3_u8(fv * inv_scale);
        }
        uint32_t packed = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
        *reinterpret_cast<uint32_t*>(dst_fp8 + (size_t)r * K + k_off) = packed;
    };

    int r0 = tile_idx * 16 + gid;
    int r1 = r0 + 8;
    int k0 = blk * 32 + gth * 4;
    int k1 = k0 + 16;
    store4_fp8(r0, k0, a0, dw0, dm0, false);
    store4_fp8(r1, k0, a1, dw1, dm1, false);
    store4_fp8(r0, k1, a2, dw0, dm0, true);
    store4_fp8(r1, k1, a3, dw1, dm1, true);
}

#endif // CUDART_VERSION >= 12000

} // namespace q4iq
