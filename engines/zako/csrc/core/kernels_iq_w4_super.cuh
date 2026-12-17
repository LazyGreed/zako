#pragma once
// Wave 4.5 Super-Kernels: BF16-TC, Split-K, 1-Bar Router & Worklist MoE (split from kernels_iq_w4.cuh)

namespace q4iq {

// ============================================================================
// 7. Wave 4.5 Super-Kernels:
//    - Native sm_86/sm_89 BF16-TC (mma.m16n8k16.bf16) for BF16 dense + DFlash2 conv_proj
//    - 4-way split-K hc_down_inj + fused reduce/SiLU/Q8_1 (4x higher SM utilization!)
//    - Dual-matrix 1-launch sh_g + sh_u (64 blocks = 78% SM!)
//    - 8-warp parallel prefix-sum MoE grouping + work-tile load-balanced Direct-INT8-TC MoE!
//    - Batched 64-query QSA Indexer + Chunk-64 Schur-Complement WY Gated DeltaNet Prefill!
// ============================================================================
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// High-occupancy 1-row-per-block BF16 MMV for small N (gdn.ba [64, 2048] -> 64 blocks on 82 SMs!)
template<int B_CHUNK, bool OUT_F32 = false>
__global__ void __launch_bounds__(256) k_bf16_mmv_1row_256(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int row = blockIdx.x;
    int b0  = blockIdx.y * B_CHUNK;
    if (row >= N || b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    int k_vec = K >> 3;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = tid; kv < k_vec; kv += 256) {
        uint4 wv = wp[kv];
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(w2[j]);
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (size_t)(b0 + t) * K)[kv];
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(x2[j]);
                    acc[t] = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, acc[t]));
                }
            }
        }
    }
    __shared__ float sm[8][B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) {
        float s = warp_reduce_sum(acc[t]);
        if (lane == 0) sm[wid][t] = s;
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                float v = sm[lane][t];
                v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
                if (lane == 0) {
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = v;
                    else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// Native BF16 Tensor Core GEMV for B <= 64 (attn.k/v/idx_qk, DF2 aconv/mconv_proj, output_hc!)
// Grid: (ceil(N/16), ceil(B/8)), Block: (128 = 4-warp split-K) -> 100% 0-diff across B=1..64!
template<bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_bf16_tc_16r_sk4(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b0 = blockIdx.y * 8;
    if (b0 >= active_B) return;
    int loc_B = min(8, active_B - b0);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int row0 = blockIdx.x * 16;
    if (row0 >= N) return;
    int r0 = row0 + gid, r1 = r0 + 8;
    bool v0 = (r0 < N), v1 = (r1 < N);
    const __nv_bfloat16* rp0 = v0 ? (W + (size_t)r0 * K) : nullptr;
    const __nv_bfloat16* rp1 = v1 ? (W + (size_t)r1 * K) : nullptr;
    const __nv_bfloat16* xp  = (gid < loc_B) ? (X + (size_t)(b0 + gid) * K) : nullptr;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k = wid * 16; k < K; k += 64) {
        int c0 = k + gth * 2, c1 = c0 + 8;
        uint32_t a0 = v0 ? __ldg(reinterpret_cast<const uint32_t*>(rp0 + c0)) : 0u;
        uint32_t a1 = v1 ? __ldg(reinterpret_cast<const uint32_t*>(rp1 + c0)) : 0u;
        uint32_t a2 = v0 ? __ldg(reinterpret_cast<const uint32_t*>(rp0 + c1)) : 0u;
        uint32_t a3 = v1 ? __ldg(reinterpret_cast<const uint32_t*>(rp1 + c1)) : 0u;
        uint32_t bx0 = xp ? __ldg(reinterpret_cast<const uint32_t*>(xp + c0)) : 0u;
        uint32_t bx1 = xp ? __ldg(reinterpret_cast<const uint32_t*>(xp + c1)) : 0u;
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, bx0, bx1);
    }
    __shared__ float sm[4][16][8];
    int t0 = 2 * gth, t1 = t0 + 1;
    sm[wid][gid    ][t0] = d0; sm[wid][gid    ][t1] = d1;
    sm[wid][gid + 8][t0] = d2; sm[wid][gid + 8][t1] = d3;
    __syncthreads();
    int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
    int gr = row0 + lr;
    if (gr < N && t < loc_B) {
        float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
        if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + gr] = s;
        else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + gr] = __float2bfloat16(s);
    }
}

// 4-Way Multi-Block Split-K s8tc_packed for small-N huge-K (hc_down_inj [260, 8192] -> 68+ blocks = 83% SM!)
// Grid: (n_tiles=17, 4 /*split-K*/, ceil(B/(BT*8))), Block: (256 = 8 warps), BT <= 4 -> 0 register spills!
template<int GTYPE, int BT>
__global__ void __launch_bounds__(256) k_s8tc_packed_16r_sk4x8_part(
    const uint8_t* __restrict__ W_tiles,
    const block_q8_1* __restrict__ X_q8,
    float* __restrict__ part_out, // [4, active_B, N]
    int N, int K, int active_B
) {
    int b_off = blockIdx.z * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    int tile_idx = blockIdx.x;
    int sp       = blockIdx.y; // 0..3
    int row0     = tile_idx * 16;
    if (row0 >= N) return;
    int n_blks   = K >> 5;
    int blk_per_sp = n_blks >> 2; // 256 / 4 = 64 blks per split
    int blk0 = sp * blk_per_sp;
    int blk1 = blk0 + blk_per_sp;
    constexpr size_t TB = s8tc_tile_bytes<GTYPE>();
    const uint8_t* tp = W_tiles + (size_t)tile_idx * n_blks * TB;
    const block_q8_1* X_sub = X_q8 + (size_t)b_off * n_blks;

    float acc[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) acc[bt][0] = acc[bt][1] = acc[bt][2] = acc[bt][3] = 0.0f;

    for (int blk = blk0 + wid; blk < blk1; blk += 8) {
        mma_packed_tile_step<GTYPE, BT>(tp + (size_t)blk * TB, X_sub, n_blks, blk, loc_B, lane, gid, gth, acc);
    }

    __shared__ float sm[8][16][8];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        int b_base = bt * 8;
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        if (threadIdx.x < 128) {
            int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
            int gr = row0 + lr, gt = b_base + t;
            if (gr < N && gt < loc_B) {
                float s = ((sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]))
                        + ((sm[4][lr][t] + sm[5][lr][t]) + (sm[6][lr][t] + sm[7][lr][t]));
                part_out[((size_t)sp * active_B + (b_off + gt)) * N + gr] = s;
            }
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// Fused 4-part Split-K Reduce + HC Down SiLU + Q8_1 + Inject Weights (0 extra kernel launches!)
// Grid: (B), Block: (256)

__global__ void __launch_bounds__(256) k_hc_down_silu_q8_inj_sk4(
    const float* __restrict__ part4,      // [4, B, 260]
    __nv_bfloat16* __restrict__ down_bf,  // [B, 256]
    block_q8_1* __restrict__ down_q8,     // [B, 8]
    float* __restrict__ inj_out,          // [B, 4]
    int B
) {
    int b = blockIdx.x, tid = threadIdx.x;
    size_t stride = (size_t)B * 260;
    size_t off = (size_t)b * 260 + tid;
    float raw = (part4[0 * stride + off] + part4[1 * stride + off])
              + (part4[2 * stride + off] + part4[3 * stride + off]);
    float v = silu_f32(raw * 0.25f);
    __nv_bfloat16 vb = __float2bfloat16(v);
    down_bf[(size_t)b * 256 + tid] = vb;
    v = __bfloat162float(vb);

    int lane = tid & 31, blk = tid >> 5;
    float amax = warp_reduce_max(fabsf(v));
    float d = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
    int sum_q = q;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, o);
    block_q8_1* dst = down_q8 + (size_t)b * 8 + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);

    if (tid < 4 && inj_out != nullptr) {
        size_t ioff = (size_t)b * 260 + 256 + tid;
        float iraw = (part4[0 * stride + ioff] + part4[1 * stride + ioff])
                   + (part4[2 * stride + ioff] + part4[3 * stride + ioff]);
        inj_out[(size_t)b * 4 + tid] = 2.0f * sigmoid_f32(iraw * 0.25f);
    }
}

// Dual-Matrix 1-Launch s8tc_packed (computes sh_g AND sh_u in 1 single 64-block launch = 78% SM!)
// Grid: (2 * n_tiles, ceil(B / (BT * 8))), Block: (128), BT <= 4 -> low register pressure & 0 spills!
template<int GTYPE, int BT>
__global__ void __launch_bounds__(128) k_s8tc_packed_dual_16r_sk4(
    const uint8_t* __restrict__ W0_tiles,
    const uint8_t* __restrict__ W1_tiles,
    const block_q8_1* __restrict__ X_q8,
    __nv_bfloat16* __restrict__ Y0,
    __nv_bfloat16* __restrict__ Y1,
    int N, int K, int active_B
) {
    int b_off = blockIdx.y * (BT * 8);
    if (b_off >= active_B) return;
    int loc_B = min(BT * 8, active_B - b_off);
    int n_tiles = (N + 15) >> 4;
    int which = (blockIdx.x >= (unsigned)n_tiles) ? 1 : 0;
    int tile_idx = which ? (blockIdx.x - n_tiles) : blockIdx.x;
    const uint8_t* W_tiles = which ? W1_tiles : W0_tiles;
    __nv_bfloat16* Y = which ? Y1 : Y0;

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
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
        int t0 = 2 * gth, t1 = t0 + 1;
        sm[wid][gid    ][t0] = acc[bt][0]; sm[wid][gid    ][t1] = acc[bt][1];
        sm[wid][gid + 8][t0] = acc[bt][2]; sm[wid][gid + 8][t1] = acc[bt][3];
        __syncthreads();
        int lr = threadIdx.x >> 3, t = threadIdx.x & 7;
        int gr = row0 + lr, gt = b_base + t;
        if (gr < N && gt < loc_B) {
            float s = (sm[0][lr][t] + sm[1][lr][t]) + (sm[2][lr][t] + sm[3][lr][t]);
            Y[(size_t)(b_off + gt) * N + gr] = __float2bfloat16(s);
        }
        if (bt + 1 < BT) __syncthreads();
    }
}

// 1-Barrier Register Top-8 Router Softmax (race-free s_wm + s_ws, 3x faster & 100% deterministic!)
__global__ void __launch_bounds__(256) k_router_topk8_1bar_iq(
    const float* __restrict__ logits,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_w
) {
    int b = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float v = logits[(size_t)b * NUM_EXPERTS + tid];

    __shared__ float s_wm[8];
    __shared__ float s_ws[8];
    float wm = warp_reduce_max(v);
    if (lane == 0) s_wm[wid] = wm;
    __syncthreads();
    float gmax = fmaxf(fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3])),
                       fmaxf(fmaxf(s_wm[4], s_wm[5]), fmaxf(s_wm[6], s_wm[7])));

    float ev = __expf(v - gmax);
    float ws = warp_reduce_sum(ev);
    if (lane == 0) s_ws[wid] = ws;
    __syncthreads();
    float gsum = (s_ws[0] + s_ws[1] + s_ws[2] + s_ws[3]) + (s_ws[4] + s_ws[5] + s_ws[6] + s_ws[7]);
    float prob = ev / gsum;

    // Each of 8 warps finds its own Top-8 in registers with ZERO __syncthreads()!
    __shared__ float s_cand_v[64];
    __shared__ int   s_cand_i[64];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = prob;
        int   bi = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_cand_v[wid * 8 + k] = bv; s_cand_i[wid * 8 + k] = bi; }
        if (tid == bi) prob = -2.0f;
    }
    __syncthreads();

    // Warp 0 selects final Top-8 from the 64 candidates (2 items/lane, ZERO extra barriers!)
    if (wid == 0) {
        float v0 = s_cand_v[lane],      v1 = s_cand_v[lane + 32];
        int   i0 = s_cand_i[lane],      i1 = s_cand_i[lane + 32];
        int   out_id[8];
        float out_v[8];
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            bool pick1 = (v1 > v0) || (v1 == v0 && i1 < i0);
            float bv = pick1 ? v1 : v0;
            int   bi = pick1 ? i1 : i0;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            out_id[k] = bi;
            out_v[k]  = bv;
            wsum += bv;
            if (i0 == bi) v0 = -2.0f;
            if (i1 == bi) v1 = -2.0f;
        }
        if (lane < 8) {
            topk_ids[(size_t)b * 8 + lane] = out_id[lane];
            topk_w[(size_t)b * 8 + lane]   = out_v[lane] / wsum;
        }
    }
}

// 8-Warp Parallel Prefix-Sum MoE Grouping + Optional 32-Token Work-Tile List (ZERO serial 256-loop!)
// Eliminates both the 40x serial tid==0 stall at B=8 AND Zipf straggler tail at B=1024!
__global__ void __launch_bounds__(256) k_moe_group_tokens_wl(
    const int* __restrict__ topk_ids, // [B, 8]
    int B,
    int* __restrict__ exp_counts,     // [256]
    int* __restrict__ exp_offsets,    // [257]
    int* __restrict__ active_exps,    // [256]
    int* __restrict__ n_active_out,   // [1]
    int* __restrict__ sorted_tok,     // [B * 8]
    int* __restrict__ sorted_slot,    // [B * 8]
    int* __restrict__ tile_exp,       // optional [512] (nullable for B <= 64)
    int* __restrict__ tile_start,     // optional [512]
    int* __restrict__ tile_cnt,       // optional [512]
    int* __restrict__ n_tiles_out     // optional [1]
) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    __shared__ int s_cnt[256];
    __shared__ int s_off[257];
    __shared__ int s_wsum[8];
    __shared__ int s_act_off[256];
    __shared__ int s_wtiles[8];
    s_cnt[tid] = 0;
    __syncthreads();

    int total = B * TOP_K;
    for (int i = tid; i < total; i += 256) {
        int e = topk_ids[i];
        uint32_t peers = __match_any_sync(__activemask(), e);
        if (lane == (__ffs(peers) - 1)) atomicAdd(&s_cnt[e], __popc(peers));
    }
    __syncthreads();

    int c = s_cnt[tid];
    exp_counts[tid] = c;

    // Warp-level exclusive prefix sum of c, is_active, and n_tiles=(c+63)/64 (64-token ping-pong work-tiles!)
    int p_c = c;
    int p_a = (c > 0) ? 1 : 0;
    int p_t = (c + 63) >> 6;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int vc = __shfl_up_sync(0xFFFFFFFFu, p_c, off); if (lane >= off) p_c += vc;
        int va = __shfl_up_sync(0xFFFFFFFFu, p_a, off); if (lane >= off) p_a += va;
        int vt = __shfl_up_sync(0xFFFFFFFFu, p_t, off); if (lane >= off) p_t += vt;
    }
    if (lane == 31) { s_wsum[wid] = p_c; s_act_off[wid] = p_a; s_wtiles[wid] = p_t; }
    __syncthreads();

    if (wid == 0 && lane < 8) {
        int wc = s_wsum[lane], wa = s_act_off[lane], wt = s_wtiles[lane];
        int tc = wc, ta = wa, tt = wt;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int xc = __shfl_up_sync(0xFFu, tc, off); if (lane >= off) tc += xc;
            int xa = __shfl_up_sync(0xFFu, ta, off); if (lane >= off) ta += xa;
            int xt = __shfl_up_sync(0xFFu, tt, off); if (lane >= off) tt += xt;
        }
        s_wsum[lane]    = tc - wc;
        s_act_off[lane] = ta - wa;
        s_wtiles[lane]  = tt - wt;
        if (lane == 7) {
            s_off[256]      = tc;
            exp_offsets[256]= tc;
            n_active_out[0] = ta;
            if (n_tiles_out != nullptr) n_tiles_out[0] = tt;
        }
    }
    __syncthreads();

    int my_off = s_wsum[wid] + (p_c - c);
    s_off[tid] = my_off;
    exp_offsets[tid] = my_off;
    if (c > 0) {
        int a_pos = s_act_off[wid] + (p_a - 1);
        active_exps[a_pos] = tid;
        if (tile_exp != nullptr) {
            int nt = (c + 63) >> 6;
            int t_base = s_wtiles[wid] + (p_t - nt);
            for (int k = 0; k < nt; ++k) {
                int st = my_off + k * 64;
                tile_exp[t_base + k]   = tid;
                tile_start[t_base + k] = st;
                tile_cnt[t_base + k]   = min(64, c - k * 64);
            }
        }
    }
    s_cnt[tid] = 0; // reuse as write cursor
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = topk_ids[i];
        uint32_t peers = __match_any_sync(__activemask(), e);
        int leader = __ffs(peers) - 1;
        int base = 0;
        if (lane == leader) base = atomicAdd(&s_cnt[e], __popc(peers));
        base = __shfl_sync(peers, base, leader);
        int pos = s_off[e] + base + __popc(peers & ((1u << lane) - 1u));
        sorted_tok[pos]  = i >> 3;
        sorted_slot[pos] = i & 7;
    }
}

// 64-Token Ping-Pong Work-Tile Direct-INT8-TC Prefill MoE Gate+Up (2x less I-quant weight unpacking!)
// Grid: (384 /*max 64-tok tiles*/, 16), Block: (256)
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_s8tc_pf_wl(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int tidx = blockIdx.x;
    if (tidx >= n_tiles_ptr[0]) return;
    int exp_id = tile_exp[tidx];
    int start  = tile_start[tidx];
    int m      = tile_cnt[tidx]; // 1..64!
    if (m <= 0) return;

    int blk  = blockIdx.y;
    int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, gth = lane & 3;
    int rt   = wid & 1, bt_w = (wid >> 1) & 1, sk = wid >> 2;
    const uint8_t* base = exp_ptrs[exp_id];
    int u_row = tid >> 3, u_sub8 = tid & 7;
    const uint8_t* gp = base + (size_t)(blk * 32 + u_row) * gu_row_bytes;
    const uint8_t* up = base + up_off + (size_t)(blk * 32 + u_row) * gu_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];
    __shared__ float sXs[32][9];

    int r0 = rt * 16 + gid, r1 = r0 + 8;
    int tb0 = bt_w * 16;
    int m0 = min(32, m), m1 = max(0, m - 32);
    bool do_a0 = (tb0 < m0), do_a1 = (tb0 + 8 < m0);
    bool do_b0 = (tb0 < m1), do_b1 = (tb0 + 8 < m1);
    float ag00=0,ag01=0,ag02=0,ag03=0, ag10=0,ag11=0,ag12=0,ag13=0;
    float au00=0,au01=0,au02=0,au03=0, au10=0,au11=0,au12=0,au13=0;
    float bg00=0,bg01=0,bg02=0,bg03=0, bg10=0,bg11=0,bg12=0,bg13=0;
    float bu00=0,bu01=0,bu02=0,bu03=0, bu10=0,bu11=0,bu12=0,bu13=0;

    auto load_xq = [&](int tok_base, int lim, int kbx) {
        int off = u_sub8 * 8;
        if (u_row < lim) {
            int tok = sorted_tok[start + tok_base + u_row];
            const block_q8_1* bx = x_q8 + (size_t)tok * 64 + kbx * 8 + u_sub8;
            const int* q = reinterpret_cast<const int*>(bx->qs);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
            float2 ds8 = __half22float2(bx->ds); sXd[u_row][u_sub8] = ds8.x; sXs[u_row][u_sub8] = ds8.y;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
            sXd[u_row][u_sub8] = 0.0f; sXs[u_row][u_sub8] = 0.0f;
        }
    };

    auto mma_pass = [&](bool d0_on, bool d1_on,
                        float& c00, float& c01, float& c02, float& c03,
                        float& c10, float& c11, float& c12, float& c13) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int s8 = sk * 4 + ks, soff = s8 * 8;
            uint32_t a0 = (uint32_t)sW[r0][soff + gth],     a2 = (uint32_t)sW[r0][soff + gth + 4];
            uint32_t a1 = (uint32_t)sW[r1][soff + gth],     a3 = (uint32_t)sW[r1][soff + gth + 4];
            float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
            if (d0_on) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_has_min_offset<GU_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    float xs0 = sXs[t0][s8], xs1 = sXs[t1][s8];
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                    c00 += dw0*dx0*(float)d0 + dm0*xs0; c01 += dw0*dx1*(float)d1 + dm0*xs1;
                    c02 += dw1*dx0*(float)d2 + dm1*xs0; c03 += dw1*dx1*(float)d3 + dm1*xs1;
                } else                 if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                    c00 += dx0*(dw0*(float)d0 + dm0*(float)h0); c01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c02 += dx0*(dw1*(float)d2 + dm1*(float)h2); c03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                    c00 += dw0*dx0*(float)d0; c01 += dw0*dx1*(float)d1;
                    c02 += dw1*dx0*(float)d2; c03 += dw1*dx1*(float)d3;
                }
            }
            if (d1_on) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_has_min_offset<GU_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    float xs0 = sXs[t0][s8], xs1 = sXs[t1][s8];
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                    c10 += dw0*dx0*(float)d0 + dm0*xs0; c11 += dw0*dx1*(float)d1 + dm0*xs1;
                    c12 += dw1*dx0*(float)d2 + dm1*xs0; c13 += dw1*dx1*(float)d3 + dm1*xs1;
                } else                 if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                    c10 += dx0*(dw0*(float)d0 + dm0*(float)h0); c11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c12 += dx0*(dw1*(float)d2 + dm1*(float)h2); c13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                    c10 += dw0*dx0*(float)d0; c11 += dw0*dx1*(float)d1;
                    c12 += dw1*dx0*(float)d2; c13 += dw1*dx1*(float)d3;
                }
            }
        }
    };

    for (int kbx = 0; kbx < 8; ++kbx) {
        int off = u_sub8 * 8;
        load_xq(0, m0, kbx);
        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<GU_TYPE>(gp, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<GU_TYPE>() || iq_has_min_offset<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();
        mma_pass(do_a0, do_a1, ag00,ag01,ag02,ag03, ag10,ag11,ag12,ag13);
        __syncthreads();

        if (m1 > 0) {
            // Ping-pong: reuse ALREADY unpacked gp weights for second half 32..63!
            load_xq(32, m1, kbx);
            __syncthreads();
            mma_pass(do_b0, do_b1, bg00,bg01,bg02,bg03, bg10,bg11,bg12,bg13);
            __syncthreads();
        }

        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<GU_TYPE>(up, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<GU_TYPE>() || iq_has_min_offset<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();

        if (m1 > 0) {
            // sXq ALREADY holds second half 32..63 -> run Up on 32..63 for FREE before reloading 0..31!
            mma_pass(do_b0, do_b1, bu00,bu01,bu02,bu03, bu10,bu11,bu12,bu13);
            __syncthreads();
            load_xq(0, m0, kbx);
            __syncthreads();
        }
        mma_pass(do_a0, do_a1, au00,au01,au02,au03, au10,au11,au12,au13);
        __syncthreads();
    }

    auto flush_half = [&](int tok_base, int lim,
                          float g00, float g01, float g02, float g03, float g10, float g11, float g12, float g13,
                          float u00, float u01, float u02, float u03, float u10, float u11, float u12, float u13) {
        float* s_rg = reinterpret_cast<float*>(sW);
        float* s_ru = reinterpret_cast<float*>(sXq);
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_rg[(sk*32 + t0)*32 + r0] = g00; s_rg[(sk*32 + t1)*32 + r0] = g01;
        s_rg[(sk*32 + t0)*32 + r1] = g02; s_rg[(sk*32 + t1)*32 + r1] = g03;
        s_ru[(sk*32 + t0)*32 + r0] = u00; s_ru[(sk*32 + t1)*32 + r0] = u01;
        s_ru[(sk*32 + t0)*32 + r1] = u02; s_ru[(sk*32 + t1)*32 + r1] = u03;
        s_rg[(sk*32 + t0+8)*32 + r0] = g10; s_rg[(sk*32 + t1+8)*32 + r0] = g11;
        s_rg[(sk*32 + t0+8)*32 + r1] = g12; s_rg[(sk*32 + t1+8)*32 + r1] = g13;
        s_ru[(sk*32 + t0+8)*32 + r0] = u10; s_ru[(sk*32 + t1+8)*32 + r0] = u11;
        s_ru[(sk*32 + t0+8)*32 + r1] = u12; s_ru[(sk*32 + t1+8)*32 + r1] = u13;
        __syncthreads();

        for (int t = wid; t < lim; t += 8) {
            float g = s_rg[(0*32+t)*32+lane] + s_rg[(1*32+t)*32+lane];
            float u = s_ru[(0*32+t)*32+lane] + s_ru[(1*32+t)*32+lane];
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sq = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + tok_base + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sq);
        }
    };

    flush_half(0, m0, ag00,ag01,ag02,ag03,ag10,ag11,ag12,ag13, au00,au01,au02,au03,au10,au11,au12,au13);
    if (m1 > 0) {
        __syncthreads();
        flush_half(32, m1, bg00,bg01,bg02,bg03,bg10,bg11,bg12,bg13, bu00,bu01,bu02,bu03,bu10,bu11,bu12,bu13);
    }
}

template<int W_TYPE>
__device__ __forceinline__ void moe_s8tc_wl_mma_pass(
    bool d0_on, bool d1_on,
    int sk, int r0, int r1, int tb0, int gid, int gth,
    const int sW[32][65], const float sSc0[32][9], const float sSc1[32][9],
    const int sXq[32][65], const float sXd[32][9], const float sXs[32][9],
    float& c00, float& c01, float& c02, float& c03,
    float& c10, float& c11, float& c12, float& c13
) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int s8 = sk * 4 + ks, soff = s8 * 8;
        uint32_t a0 = (uint32_t)sW[r0][soff + gth],     a2 = (uint32_t)sW[r0][soff + gth + 4];
        uint32_t a1 = (uint32_t)sW[r1][soff + gth],     a3 = (uint32_t)sW[r1][soff + gth + 4];
        float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
        if (d0_on) {
            int tg = tb0 + gid, t0 = tb0 + 2 * gth, t1 = t0 + 1;
            uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
            float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
            if constexpr (iq_has_min_offset<W_TYPE>()) {
                float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                float xs0 = sXs[t0][s8], xs1 = sXs[t1][s8];
                int d0=0,d1=0,d2=0,d3=0;
                mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                c00 += dw0*dx0*(float)d0 + dm0*xs0; c01 += dw0*dx1*(float)d1 + dm0*xs1;
                c02 += dw1*dx0*(float)d2 + dm1*xs0; c03 += dw1*dx1*(float)d3 + dm1*xs1;
            } else if constexpr (iq_is_dual_scale<W_TYPE>()) {
                float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                c00 += dx0*(dw0*(float)d0 + dm0*(float)h0); c01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                c02 += dx0*(dw1*(float)d2 + dm1*(float)h2); c03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
            } else {
                int d0=0,d1=0,d2=0,d3=0;
                mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                c00 += dw0*dx0*(float)d0; c01 += dw0*dx1*(float)d1;
                c02 += dw1*dx0*(float)d2; c03 += dw1*dx1*(float)d3;
            }
        }
        if (d1_on) {
            int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2 * gth, t1 = t0 + 1;
            uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
            float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
            if constexpr (iq_has_min_offset<W_TYPE>()) {
                float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                float xs0 = sXs[t0][s8], xs1 = sXs[t1][s8];
                int d0=0,d1=0,d2=0,d3=0;
                mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                c10 += dw0*dx0*(float)d0 + dm0*xs0; c11 += dw0*dx1*(float)d1 + dm0*xs1;
                c12 += dw1*dx0*(float)d2 + dm1*xs0; c13 += dw1*dx1*(float)d3 + dm1*xs1;
            } else if constexpr (iq_is_dual_scale<W_TYPE>()) {
                float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                c10 += dx0*(dw0*(float)d0 + dm0*(float)h0); c11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                c12 += dx0*(dw1*(float)d2 + dm1*(float)h2); c13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
            } else {
                int d0=0,d1=0,d2=0,d3=0;
                mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                c10 += dw0*dx0*(float)d0; c11 += dw0*dx1*(float)d1;
                c12 += dw1*dx0*(float)d2; c13 += dw1*dx1*(float)d3;
            }
        }
    }
}

// Split Gate/Up 64-Token Ping-Pong Work-Tile Direct-INT8-TC Prefill MoE (G_TYPE != U_TYPE).
template<int G_TYPE, int U_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_s8tc_pf_wl_split(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gate_row_bytes, size_t up_row_bytes, size_t up_off
) {
    int tidx = blockIdx.x;
    if (tidx >= n_tiles_ptr[0]) return;
    int exp_id = tile_exp[tidx];
    int start  = tile_start[tidx];
    int m      = tile_cnt[tidx];
    if (m <= 0) return;

    int blk  = blockIdx.y;
    int tid  = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, gth = lane & 3;
    int rt   = wid & 1, bt_w = (wid >> 1) & 1, sk = wid >> 2;
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;
    int u_row = tid >> 3, u_sub8 = tid & 7;
    const uint8_t* gp = base + (size_t)(blk * 32 + u_row) * gate_row_bytes;
    const uint8_t* up = base + up_off + (size_t)(blk * 32 + u_row) * up_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];
    __shared__ float sXs[32][9];

    int r0 = rt * 16 + gid, r1 = r0 + 8;
    int tb0 = bt_w * 16;
    int m0 = min(32, m), m1 = max(0, m - 32);
    bool do_a0 = (tb0 < m0), do_a1 = (tb0 + 8 < m0);
    bool do_b0 = (tb0 < m1), do_b1 = (tb0 + 8 < m1);
    float ag00=0,ag01=0,ag02=0,ag03=0, ag10=0,ag11=0,ag12=0,ag13=0;
    float au00=0,au01=0,au02=0,au03=0, au10=0,au11=0,au12=0,au13=0;
    float bg00=0,bg01=0,bg02=0,bg03=0, bg10=0,bg11=0,bg12=0,bg13=0;
    float bu00=0,bu01=0,bu02=0,bu03=0, bu10=0,bu11=0,bu12=0,bu13=0;

    auto load_xq = [&](int tok_base, int lim, int kbx) {
        int off = u_sub8 * 8;
        if (u_row < lim) {
            int tok = sorted_tok[start + tok_base + u_row];
            const block_q8_1* bx = x_q8 + (size_t)tok * 64 + kbx * 8 + u_sub8;
            const int* q = reinterpret_cast<const int*>(bx->qs);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
            float2 ds8 = __half22float2(bx->ds); sXd[u_row][u_sub8] = ds8.x; sXs[u_row][u_sub8] = ds8.y;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
            sXd[u_row][u_sub8] = 0.0f; sXs[u_row][u_sub8] = 0.0f;
        }
    };

    for (int kbx = 0; kbx < 8; ++kbx) {
        int off = u_sub8 * 8;
        load_xq(0, m0, kbx);
        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<G_TYPE>(gp, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<G_TYPE>() || iq_has_min_offset<G_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();
        moe_s8tc_wl_mma_pass<G_TYPE>(do_a0, do_a1, sk, r0, r1, tb0, gid, gth, sW, sSc0, sSc1, sXq, sXd, sXs,
                                     ag00,ag01,ag02,ag03, ag10,ag11,ag12,ag13);
        __syncthreads();

        if (m1 > 0) {
            load_xq(32, m1, kbx);
            __syncthreads();
            moe_s8tc_wl_mma_pass<G_TYPE>(do_b0, do_b1, sk, r0, r1, tb0, gid, gth, sW, sSc0, sSc1, sXq, sXd, sXs,
                                         bg00,bg01,bg02,bg03, bg10,bg11,bg12,bg13);
            __syncthreads();
        }

        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<U_TYPE>(up, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<U_TYPE>() || iq_has_min_offset<U_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();

        if (m1 > 0) {
            moe_s8tc_wl_mma_pass<U_TYPE>(do_b0, do_b1, sk, r0, r1, tb0, gid, gth, sW, sSc0, sSc1, sXq, sXd, sXs,
                                         bu00,bu01,bu02,bu03, bu10,bu11,bu12,bu13);
            __syncthreads();
            load_xq(0, m0, kbx);
            __syncthreads();
        }
        moe_s8tc_wl_mma_pass<U_TYPE>(do_a0, do_a1, sk, r0, r1, tb0, gid, gth, sW, sSc0, sSc1, sXq, sXd, sXs,
                                     au00,au01,au02,au03, au10,au11,au12,au13);
        __syncthreads();
    }

    auto flush_half = [&](int tok_base, int lim,
                          float g00, float g01, float g02, float g03, float g10, float g11, float g12, float g13,
                          float u00, float u01, float u02, float u03, float u10, float u11, float u12, float u13) {
        float* s_rg = reinterpret_cast<float*>(sW);
        float* s_ru = reinterpret_cast<float*>(sXq);
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_rg[(sk*32 + t0)*32 + r0] = g00; s_rg[(sk*32 + t1)*32 + r0] = g01;
        s_rg[(sk*32 + t0)*32 + r1] = g02; s_rg[(sk*32 + t1)*32 + r1] = g03;
        s_ru[(sk*32 + t0)*32 + r0] = u00; s_ru[(sk*32 + t1)*32 + r0] = u01;
        s_ru[(sk*32 + t0)*32 + r1] = u02; s_ru[(sk*32 + t1)*32 + r1] = u03;
        s_rg[(sk*32 + t0+8)*32 + r0] = g10; s_rg[(sk*32 + t1+8)*32 + r0] = g11;
        s_rg[(sk*32 + t0+8)*32 + r1] = g12; s_rg[(sk*32 + t1+8)*32 + r1] = g13;
        s_ru[(sk*32 + t0+8)*32 + r0] = u10; s_ru[(sk*32 + t1+8)*32 + r0] = u11;
        s_ru[(sk*32 + t0+8)*32 + r1] = u12; s_ru[(sk*32 + t1+8)*32 + r1] = u13;
        __syncthreads();

        for (int t = wid; t < lim; t += 8) {
            float g = s_rg[(0*32+t)*32+lane] + s_rg[(1*32+t)*32+lane];
            float u = s_ru[(0*32+t)*32+lane] + s_ru[(1*32+t)*32+lane];
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sq = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + tok_base + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sq);
        }
    };

    flush_half(0, m0, ag00,ag01,ag02,ag03,ag10,ag11,ag12,ag13, au00,au01,au02,au03,au10,au11,au12,au13);
    if (m1 > 0) {
        __syncthreads();
        flush_half(32, m1, bg00,bg01,bg02,bg03,bg10,bg11,bg12,bg13, bu00,bu01,bu02,bu03,bu10,bu11,bu12,bu13);
    }
}

template<int DN_TYPE, bool BF16_OUT = false>
__global__ void __launch_bounds__(256) k_moe_down_s8tc_pf_wl(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ tile_exp,
    const int* __restrict__ tile_start,
    const int* __restrict__ tile_cnt,
    const int* __restrict__ n_tiles_ptr,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_row_bytes, size_t dn_off
) {
    int tidx = blockIdx.x;
    if (tidx >= n_tiles_ptr[0]) return;
    int exp_id = tile_exp[tidx];
    int start  = tile_start[tidx];
    int m      = tile_cnt[tidx]; // 1..64!
    if (m <= 0) return;

    int blk = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = lane >> 2, gth = lane & 3;
    int rt = wid & 1, bt_w = (wid >> 1) & 1, sk = wid >> 2;
    int u_row = tid >> 3, u_sub8 = tid & 7;
    const uint8_t* dp = exp_ptrs[exp_id] + dn_off + (size_t)(blk * 32 + u_row) * dn_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];
    __shared__ float sXs[32][9];
    int r0 = rt * 16 + gid, r1 = r0 + 8;
    int tb0 = bt_w * 16;
    int m0 = min(32, m), m1 = max(0, m - 32);
    bool do_a0 = (tb0 < m0), do_a1 = (tb0 + 8 < m0);
    bool do_b0 = (tb0 < m1), do_b1 = (tb0 + 8 < m1);
    float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;
    float b00=0,b01=0,b02=0,b03=0, b10=0,b11=0,b12=0,b13=0;

    auto load_xq = [&](int tok_base, int lim, int kbx) {
        int off = u_sub8 * 8;
        if (u_row < lim) {
            const block_q8_1* bx = inter_q8 + (size_t)(start + tok_base + u_row) * 16 + kbx * 8 + u_sub8;
            const int* q = reinterpret_cast<const int*>(bx->qs);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
            float2 ds8 = __half22float2(bx->ds); sXd[u_row][u_sub8] = ds8.x; sXs[u_row][u_sub8] = ds8.y;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
            sXd[u_row][u_sub8] = 0.0f; sXs[u_row][u_sub8] = 0.0f;
        }
    };

    auto mma_pass = [&](bool d0_on, bool d1_on,
                        float& c00, float& c01, float& c02, float& c03,
                        float& c10, float& c11, float& c12, float& c13) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int s8 = sk * 4 + ks, soff = s8 * 8;
            uint32_t w0 = (uint32_t)sW[r0][soff + gth],     w2 = (uint32_t)sW[r0][soff + gth + 4];
            uint32_t w1 = (uint32_t)sW[r1][soff + gth],     w3 = (uint32_t)sW[r1][soff + gth + 4];
            float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
            if (d0_on) {
                int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_has_min_offset<DN_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    float xs0 = sXs[t0][s8], xs1 = sXs[t1][s8];
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                    c00 += dw0*dx0*(float)d0 + dm0*xs0; c01 += dw0*dx1*(float)d1 + dm0*xs1;
                    c02 += dw1*dx0*(float)d2 + dm1*xs0; c03 += dw1*dx1*(float)d3 + dm1*xs1;
                } else                 if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                    c00 += dx0*(dw0*(float)d0 + dm0*(float)h0); c01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c02 += dx0*(dw1*(float)d2 + dm1*(float)h2); c03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                    c00 += dw0*dx0*(float)d0; c01 += dw0*dx1*(float)d1;
                    c02 += dw1*dx0*(float)d2; c03 += dw1*dx1*(float)d3;
                }
            }
            if (d1_on) {
                int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                uint32_t b0 = (uint32_t)sXq[tg][soff + gth], b1 = (uint32_t)sXq[tg][soff + gth + 4];
                float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                if constexpr (iq_has_min_offset<DN_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    float xs0 = sXs[t0][s8], xs1 = sXs[t1][s8];
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                    c10 += dw0*dx0*(float)d0 + dm0*xs0; c11 += dw0*dx1*(float)d1 + dm0*xs1;
                    c12 += dw1*dx0*(float)d2 + dm1*xs0; c13 += dw1*dx1*(float)d3 + dm1*xs1;
                } else                 if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                    float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                    int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                    mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                    c10 += dx0*(dw0*(float)d0 + dm0*(float)h0); c11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                    c12 += dx0*(dw1*(float)d2 + dm1*(float)h2); c13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                } else {
                    int d0=0,d1=0,d2=0,d3=0;
                    mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                    c10 += dw0*dx0*(float)d0; c11 += dw0*dx1*(float)d1;
                    c12 += dw1*dx0*(float)d2; c13 += dw1*dx1*(float)d3;
                }
            }
        }
    };

    for (int kbx = 0; kbx < 2; ++kbx) {
        int off = u_sub8 * 8;
        load_xq(0, m0, kbx);
        {
            int w8[8]; float c0, c1;
            unpack32_s8_iq<DN_TYPE>(dp, kbx, u_sub8, w8, c0, c1);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
            sSc0[u_row][u_sub8] = c0;
            if constexpr (iq_is_dual_scale<DN_TYPE>() || iq_has_min_offset<DN_TYPE>()) sSc1[u_row][u_sub8] = c1;
        }
        __syncthreads();
        mma_pass(do_a0, do_a1, a00,a01,a02,a03, a10,a11,a12,a13);
        __syncthreads();
        if (m1 > 0) {
            load_xq(32, m1, kbx);
            __syncthreads();
            mma_pass(do_b0, do_b1, b00,b01,b02,b03, b10,b11,b12,b13);
            __syncthreads();
        }
    }

    auto flush_half = [&](int tok_base, int lim,
                          float c00, float c01, float c02, float c03,
                          float c10, float c11, float c12, float c13) {
        float* s_r = reinterpret_cast<float*>(sW);
        int t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_r[(sk*32 + t0)*32 + r0] = c00; s_r[(sk*32 + t1)*32 + r0] = c01;
        s_r[(sk*32 + t0)*32 + r1] = c02; s_r[(sk*32 + t1)*32 + r1] = c03;
        s_r[(sk*32 + t0+8)*32 + r0] = c10; s_r[(sk*32 + t1+8)*32 + r0] = c11;
        s_r[(sk*32 + t0+8)*32 + r1] = c12; s_r[(sk*32 + t1+8)*32 + r1] = c13;
        __syncthreads();
        for (int t = wid; t < lim; t += 8) {
            float v = s_r[(0*32+t)*32+lane] + s_r[(1*32+t)*32+lane];
            int pos = start + tok_base + t;
            int tok = sorted_tok[pos], slot = sorted_slot[pos];
            float val = v * topk_w[(size_t)tok * 8 + slot];
            if constexpr (BF16_OUT) {
                reinterpret_cast<__nv_bfloat16*>(moe_part8)[((size_t)tok * 8 + slot) * 2048 + blk * 32 + lane] = __float2bfloat16(val);
            } else {
                moe_part8[((size_t)tok * 8 + slot) * 2048 + blk * 32 + lane] = val;
            }
        }
    };

    flush_half(0, m0, a00,a01,a02,a03, a10,a11,a12,a13);
    if (m1 > 0) {
        __syncthreads();
        flush_half(32, m1, b00,b01,b02,b03, b10,b11,b12,b13);
    }
}

// Batched QSA Indexer Scorer: Grid (n_splits, n_q8_tiles) -> 64 queries concurrent in L2!
__global__ void __launch_bounds__(128) k_qsa_idx_score_s8tc_batched(
    const int8_t* __restrict__ idx_q_s8,     // [B, 4, 128]
    const float* __restrict__ idx_q_sc,      // [B, 4]
    const int8_t* __restrict__ idx_k_grp,    // [max_groups, 128]
    const float* __restrict__ idx_k_grp_sc,  // [max_groups]
    float* __restrict__ scores_out,          // [B, scores_stride]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride, int total_B
) {
    int q0 = blockIdx.y * 8;
    if (q0 >= total_B) return;
    int active_B = min(8, total_B - q0);
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm + q0;
    int n_groups = (base_pos + active_B) >> 2;
    if (n_groups <= 0) return;

    const int8_t* iq = idx_q_s8 + (size_t)q0 * 4 * 128;
    const float*  is = idx_q_sc + (size_t)q0 * 4;
    float*        so = scores_out + (size_t)q0 * scores_stride;

    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int gid = lane >> 2, gth = lane & 3;
    uint32_t a_reg[2][4][4];
    float q_sc0[2], q_sc1[2];
    int max_r = active_B * 4;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = mt * 16 + gid, r1 = r0 + 8;
        q_sc0[mt] = (r0 < max_r) ? is[r0] : 0.0f;
        q_sc1[mt] = (r1 < max_r) ? is[r1] : 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4, c1 = c0 + 16;
            a_reg[mt][ks][0] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r0 * 128 + c0) : 0u;
            a_reg[mt][ks][1] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r1 * 128 + c0) : 0u;
            a_reg[mt][ks][2] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r0 * 128 + c1) : 0u;
            a_reg[mt][ks][3] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(iq + r1 * 128 + c1) : 0u;
        }
    }

    int g_start = (blockIdx.x * 4 + wid) * 8;
    int g_step  = gridDim.x * 32;
    for (int gb = g_start; gb < n_groups; gb += g_step) {
        int gn = gb + gid;
        bool valid_g = (gn < n_groups);
        int acc[2][4] = {{0,0,0,0},{0,0,0,0}};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4, c1 = c0 + 16;
            uint32_t b0 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp + (size_t)gn * 128 + c0) : 0u;
            uint32_t b1 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp + (size_t)gn * 128 + c1) : 0u;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                mma_m16n8k32_s8(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                a_reg[mt][ks][0], a_reg[mt][ks][1], a_reg[mt][ks][2], a_reg[mt][ks][3], b0, b1);
            }
        }
        int col0 = gb + 2 * gth, col1 = col0 + 1;
        float ksc0 = (col0 < n_groups) ? idx_k_grp_sc[col0] : 0.0f;
        float ksc1 = (col1 < n_groups) ? idx_k_grp_sc[col1] : 0.0f;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            float f0 = fmaxf(0.0f, (float)acc[mt][0] * q_sc0[mt] * ksc0);
            float f1 = fmaxf(0.0f, (float)acc[mt][1] * q_sc0[mt] * ksc1);
            float f2 = fmaxf(0.0f, (float)acc[mt][2] * q_sc1[mt] * ksc0);
            float f3 = fmaxf(0.0f, (float)acc[mt][3] * q_sc1[mt] * ksc1);
            f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 4); f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 8);
            f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 4); f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 8);
            f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 4); f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 8);
            f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 4); f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 8);
            if ((gid & 3) == 0) {
                int tok0 = mt * 4 + (gid >> 2), tok1 = tok0 + 2;
                int max_g0 = (base_pos + tok0 + 1) >> 2, max_g1 = (base_pos + tok1 + 1) >> 2;
                if (tok0 < active_B) {
                    if (col0 < n_groups) so[(size_t)tok0 * scores_stride + col0] = (col0 < max_g0) ? f0 : -1e30f;
                    if (col1 < n_groups) so[(size_t)tok0 * scores_stride + col1] = (col1 < max_g0) ? f1 : -1e30f;
                }
                if (tok1 < active_B) {
                    if (col0 < n_groups) so[(size_t)tok1 * scores_stride + col0] = (col0 < max_g1) ? f2 : -1e30f;
                    if (col1 < n_groups) so[(size_t)tok1 * scores_stride + col1] = (col1 < max_g1) ? f3 : -1e30f;
                }
            }
        }
    }
}


} // namespace q4iq
