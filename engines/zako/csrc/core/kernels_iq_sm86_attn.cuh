#pragma once
#include "../gemma4/gemma4_turboquant.cuh"

template<int BITS>
__device__ __forceinline__ void turbo_dequant8_lane(const uint8_t* head_src, int lane, float out[8]) {
    if constexpr (BITS == 4) {
        const half sigma_h = *reinterpret_cast<const half*>(head_src + 128);
        const float sigma = __half2float(sigma_h);
        const uint32_t w = reinterpret_cast<const uint32_t*>(head_src)[lane];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = gemma4::turbo4_dequant_centroid((w >> (4 * i)) & 0x0Fu) * sigma;
        }
    } else {
        const half sigma_h = *reinterpret_cast<const half*>(head_src + 96);
        const float sigma = __half2float(sigma_h);
        const uint8_t* g = head_src + lane * 3;
        const uint32_t p24 = (uint32_t)g[0] | ((uint32_t)g[1] << 8) | ((uint32_t)g[2] << 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = gemma4::turbo3_dequant_centroid((p24 >> (3 * i)) & 0x07u) * sigma;
        }
    }
}
// sm_86/sm_89/sm_120 PLE Lookup, QSA Indexer, RoPE & Split-KV Attention (split from kernels_iq_sm86.cuh)

namespace q4iq {

// ============================================================================
// 6. Zero-Copy UVA IQ4_NL PLE N-Gram Lookup (11.52 GB pinned host RAM!)
//    Exact Qwen4 PLE n-gram hash matching modeling_qwen4_moe.py & kernels_ops.cuh!
//    Grid: (B, 16), Block: (128) -> 1 block per (b, head), 1 thread per dim 0..127!
// ============================================================================
__global__ void __launch_bounds__(128) k_ple_iq4_nl_lookup(
    const int64_t* __restrict__ token_ids,     // [B]
    const int64_t* __restrict__ prev_toks,     // [2] (t-2, t-1 before current batch)
    const int64_t* __restrict__ multipliers,   // [3]
    const int64_t* __restrict__ offsets,       // [16]
    const int64_t* __restrict__ vocab_sizes,   // [16]
    const block_iq4_nl* __restrict__ ple_tbl,  // [160003584, 4] in zero-copy UVA pinned RAM!
    __nv_bfloat16* __restrict__ ple_emb_out,   // [B, 2048]
    const int8_t* __restrict__ d_tree_parent = nullptr
) {
    int b = blockIdx.x;
    int h = blockIdx.y; // 0..15 (0..7 = 2-gram, 8..15 = 3-gram)
    int d = threadIdx.x; // 0..127

    int64_t t0 = token_ids[b];
    int64_t t1, t2;
    if (d_tree_parent != nullptr) {
        int p1 = (int)d_tree_parent[b];
        t1 = (p1 >= 0) ? token_ids[p1] : prev_toks[1];
        int p2 = (p1 >= 0) ? (int)d_tree_parent[p1] : -1;
        t2 = (p2 >= 0) ? token_ids[p2] : ((p1 == 0) ? prev_toks[1] : prev_toks[0]);
    } else {
        t1 = (b >= 1) ? token_ids[b - 1] : prev_toks[1];
        t2 = (b >= 2) ? token_ids[b - 2] : ((b == 1) ? prev_toks[1] : prev_toks[0]);
    }
    if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;

    int64_t mixed = (t0 * multipliers[0]) ^ (t1 * multipliers[1]);
    if (h >= 8) mixed ^= (t2 * multipliers[2]);
    int64_t vs = vocab_sizes[h];
    int64_t rem = mixed % vs;
    if (rem < 0) rem += vs;
    int64_t row = rem + offsets[h];

    int blk = d >> 5;
    int inb = d & 31;
    const block_iq4_nl* bp = ple_tbl + (size_t)row * 4 + blk;
    float scale = __half2float(bp->d);
    uint8_t byte_q = bp->qs[inb & 15];
    int nib = (inb < 16) ? (byte_q & 0xF) : (byte_q >> 4);
    float val = scale * (float)kvalues_iq4nl[nib];
    ple_emb_out[(size_t)b * PLE_IN_DIM + h * PLE_HEAD_DIM + d] = __float2bfloat16(val);
}

// ============================================================================
// 7. Native sm_86/sm_89 INT8 Tensor Core QSA Group-4 Indexer Scorer (142 TOPS on 3090!)
//    Exact Qwen4 QSA: compress_ratio = 4 -> Top-512 groups (= 2,048 KV tokens) + <=3 tail!
//    Computes score[q, g] = sum_{h=0..3} relu(dot(idx_q[q, h], idx_k_grp[g])) for g < n_groups!
// ============================================================================

// Group-4 QSA Indexer Scorer on INT8 Tensor Cores!
// Grid: (n_splits), Block: (128 -> 4 warps, each warp scores 8 groups/iter -> 32 groups/iter!)
template<int B_TOK>
__global__ void __launch_bounds__(128) k_qsa_idx_score_s8tc(
    const int8_t* __restrict__ idx_q_s8,     // [B_TOK, 4, 128]
    const float* __restrict__ idx_q_sc,      // [B_TOK, 4]
    const int8_t* __restrict__ idx_k_grp,    // [max_groups, 128] INT8
    const float* __restrict__ idx_k_grp_sc,  // [max_groups] FP32
    float* __restrict__ scores_out,          // [B_TOK, scores_stride]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride, int active_B
) {
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm;
    int n_groups = (base_pos + active_B) >> 2;
    if (n_groups <= 0) return;
    constexpr int M_TILES = (B_TOK + 3) / 4;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane &  3;

    uint32_t a_reg[M_TILES][4][4];
    float q_sc0[M_TILES], q_sc1[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + gid;
        int r1 = r0 + 8;
        int max_r = active_B * 4;
        q_sc0[mt] = (r0 < max_r) ? idx_q_sc[r0] : 0.0f;
        q_sc1[mt] = (r1 < max_r) ? idx_q_sc[r1] : 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4;
            int c1 = c0 + 16;
            a_reg[mt][ks][0] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r0 * 128 + c0) : 0u;
            a_reg[mt][ks][1] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r1 * 128 + c0) : 0u;
            a_reg[mt][ks][2] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r0 * 128 + c1) : 0u;
            a_reg[mt][ks][3] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + r1 * 128 + c1) : 0u;
        }
    }

    int g_start = (blockIdx.x * 4 + wid) * 8;
    int g_step  = gridDim.x * 32;

    for (int gb = g_start; gb < n_groups; gb += g_step) {
        int gn = gb + gid;
        bool valid_g = (gn < n_groups);

        int acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0;

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int c0 = ks * 32 + gth * 4;
            int c1 = c0 + 16;
            uint32_t b0 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp + (size_t)gn * 128 + c0) : 0u;
            uint32_t b1 = valid_g ? *reinterpret_cast<const uint32_t*>(idx_k_grp + (size_t)gn * 128 + c1) : 0u;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                mma_m16n8k32_s8(
                    acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                    a_reg[mt][ks][0], a_reg[mt][ks][1], a_reg[mt][ks][2], a_reg[mt][ks][3],
                    b0, b1
                );
            }
        }

        int col0 = gb + 2 * gth + 0;
        int col1 = gb + 2 * gth + 1;
        float ksc0 = (col0 < n_groups) ? idx_k_grp_sc[col0] : 0.0f;
        float ksc1 = (col1 < n_groups) ? idx_k_grp_sc[col1] : 0.0f;

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float f0 = fmaxf(0.0f, (float)acc[mt][0] * q_sc0[mt] * ksc0);
            float f1 = fmaxf(0.0f, (float)acc[mt][1] * q_sc0[mt] * ksc1);
            float f2 = fmaxf(0.0f, (float)acc[mt][2] * q_sc1[mt] * ksc0);
            float f3 = fmaxf(0.0f, (float)acc[mt][3] * q_sc1[mt] * ksc1);

            f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 4); f0 += __shfl_xor_sync(0xFFFFFFFFu, f0, 8);
            f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 4); f1 += __shfl_xor_sync(0xFFFFFFFFu, f1, 8);
            f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 4); f2 += __shfl_xor_sync(0xFFFFFFFFu, f2, 8);
            f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 4); f3 += __shfl_xor_sync(0xFFFFFFFFu, f3, 8);

            if ((gid & 3) == 0) {
                int tok0 = mt * 4 + (gid >> 2);
                int tok1 = tok0 + 2;
                int max_g0 = (base_pos + tok0 + 1) >> 2; // complete groups before tok0
                int max_g1 = (base_pos + tok1 + 1) >> 2;
                if (tok0 < active_B) {
                    if (col0 < n_groups) scores_out[(size_t)tok0 * scores_stride + col0] = (col0 < max_g0) ? f0 : -1e30f;
                    if (col1 < n_groups) scores_out[(size_t)tok0 * scores_stride + col1] = (col1 < max_g0) ? f1 : -1e30f;
                }
                if (tok1 < active_B) {
                    if (col0 < n_groups) scores_out[(size_t)tok1 * scores_stride + col0] = (col0 < max_g1) ? f2 : -1e30f;
                    if (col1 < n_groups) scores_out[(size_t)tok1 * scores_stride + col1] = (col1 < max_g1) ? f3 : -1e30f;
                }
            }
        }
    }
}

// ============================================================================
// Wave 9: 64-token 1-pass Group-4 QSA Indexer Scorer on INT8 Tensor Cores!
// 256 threads (8 warps): each warp scores 8 tokens (M_TILES=2), all 8 warps share 32-group SMEM K tile -> 4x less GDDR6 BW!
__global__ void __launch_bounds__(256) k_qsa_idx_score_s8tc_b64(
    const int8_t* __restrict__ idx_q_s8,     // [<=64, 4, 128]
    const float* __restrict__ idx_q_sc,      // [<=64, 4]
    const int8_t* __restrict__ idx_k_grp,    // [max_groups, 128] INT8
    const float* __restrict__ idx_k_grp_sc,  // [max_groups] FP32
    float* __restrict__ scores_out,          // [<=64, scores_stride]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride, int active_B
) {
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm;
    int n_groups = (base_pos + active_B) >> 2;
    if (n_groups <= 0) return;

    int tid  = threadIdx.x; // 0..255
    int wid  = tid >> 5;    // 0..7
    int lane = tid & 31;    // 0..31
    int gid  = lane >> 2;   // 0..7
    int gth  = lane & 3;    // 0..3

    uint32_t a_reg[2][4][4];
    float q_sc0[2], q_sc1[2];
    int max_r = active_B * 4;
    bool warp_active = (wid * 8 < active_B);
    if (warp_active) {
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0 = wid * 32 + mt * 16 + gid;
            int r1 = r0 + 8;
            q_sc0[mt] = (r0 < max_r) ? idx_q_sc[r0] : 0.0f;
            q_sc1[mt] = (r1 < max_r) ? idx_q_sc[r1] : 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c0 = ks * 32 + gth * 4;
                int c1 = c0 + 16;
                a_reg[mt][ks][0] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + (size_t)r0 * 128 + c0) : 0u;
                a_reg[mt][ks][1] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + (size_t)r1 * 128 + c0) : 0u;
                a_reg[mt][ks][2] = (r0 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + (size_t)r0 * 128 + c1) : 0u;
                a_reg[mt][ks][3] = (r1 < max_r) ? *reinterpret_cast<const uint32_t*>(idx_q_s8 + (size_t)r1 * 128 + c1) : 0u;
            }
        }
    }

    __shared__ uint32_t s_k[32][36]; // 4608 B: 16B-aligned rows, 0 bank conflicts!
    __shared__ float    s_ksc[32];

    int g_loc = tid >> 3;        // 0..31
    int w_off = (tid & 7) * 4;   // 0, 4, ..., 28 (uint32 offset)

    for (int gb_blk = blockIdx.x * 32; gb_blk < n_groups; gb_blk += gridDim.x * 32) {
        int gn_load = gb_blk + g_loc;
        uint4 kv = (gn_load < n_groups)
            ? *reinterpret_cast<const uint4*>(idx_k_grp + (size_t)gn_load * 128 + w_off * 4)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_k[g_loc][w_off]) = kv;
        if (tid < 32) {
            int gsc = gb_blk + tid;
            s_ksc[tid] = (gsc < n_groups) ? idx_k_grp_sc[gsc] : 0.0f;
        }
        __syncthreads();

        if (warp_active) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int g_sub = sub * 8;
                int gb = gb_blk + g_sub;
                if (gb >= n_groups) break;

                int acc[2][4];
                acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0;
                acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0;

                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int c0_w = ks * 8 + gth;
                    int c1_w = c0_w + 4;
                    uint32_t b0 = s_k[g_sub + gid][c0_w];
                    uint32_t b1 = s_k[g_sub + gid][c1_w];
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k32_s8(
                            acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                            a_reg[mt][ks][0], a_reg[mt][ks][1], a_reg[mt][ks][2], a_reg[mt][ks][3],
                            b0, b1
                        );
                    }
                }

                int col0 = gb + 2 * gth + 0;
                int col1 = gb + 2 * gth + 1;
                float ksc0 = s_ksc[g_sub + 2 * gth + 0];
                float ksc1 = s_ksc[g_sub + 2 * gth + 1];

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
                        int tok0 = wid * 8 + mt * 4 + (gid >> 2);
                        int tok1 = tok0 + 2;
                        int max_g0 = (base_pos + tok0 + 1) >> 2;
                        int max_g1 = (base_pos + tok1 + 1) >> 2;
                        if (tok0 < active_B) {
                            if (col0 < n_groups) scores_out[(size_t)tok0 * scores_stride + col0] = (col0 < max_g0) ? f0 : -1e30f;
                            if (col1 < n_groups) scores_out[(size_t)tok0 * scores_stride + col1] = (col1 < max_g0) ? f1 : -1e30f;
                        }
                        if (tok1 < active_B) {
                            if (col0 < n_groups) scores_out[(size_t)tok1 * scores_stride + col0] = (col0 < max_g1) ? f2 : -1e30f;
                            if (col1 < n_groups) scores_out[(size_t)tok1 * scores_stride + col1] = (col1 < max_g1) ? f3 : -1e30f;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 8. Exact QSA Top-512 Groups (= 2,048 KV tokens) Fast Histogram Selector!
//    Wave 22b: zero-bin skip, 256 bins -> selects 512 group IDs in <0.05 ms!
//    Grid: (B), Block: (512)
// ============================================================================
__global__ void __launch_bounds__(512) k_qsa_topk_512grp_iq(
    const float* __restrict__ scores, // [B, scores_stride]
    int* __restrict__ topk_grp,       // [B, 512]
    const int* __restrict__ d_base_pos, int base_pos_imm, int scores_stride
) {
    constexpr int GRP_BUDGET = 512;
    int base_pos = ((d_base_pos != nullptr) ? d_base_pos[0] : 0) + base_pos_imm;
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int valid_g = (base_pos + b + 1) >> 2;
    const float* sc = scores + (size_t)b * scores_stride;
    int* dst = topk_grp + (size_t)b * GRP_BUDGET;

    if (valid_g <= GRP_BUDGET) {
        dst[tid] = (tid < valid_g) ? tid : -1;
        return;
    }

    __shared__ float s_max[16];
    __shared__ unsigned int s_hist[256];
    __shared__ unsigned int s_cnt;
    __shared__ int s_thresh_bin;
    __shared__ float s_scale;
    __shared__ int s_topk[GRP_BUDGET];

    const int valid_g4 = valid_g >> 2;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);
    float lmax = 0.0f;
    for (int i = tid; i < valid_g4; i += 512) {
        float4 v4 = sc4[i];
        lmax = fmaxf(lmax, fmaxf(fmaxf(v4.x, v4.y), fmaxf(v4.z, v4.w)));
    }
    for (int i = (valid_g4 << 2) + tid; i < valid_g; i += 512) lmax = fmaxf(lmax, sc[i]);
    lmax = warp_reduce_max(lmax);
    if ((tid & 31) == 0) s_max[tid >> 5] = lmax;
    if (tid < 256) s_hist[tid] = 0;
    s_topk[tid] = 0x7FFFFFFF;
    __syncthreads();

    if (tid == 0) {
        float gm = 0.0f;
        for (int i = 0; i < 16; ++i) gm = fmaxf(gm, s_max[i]);
        s_max[0] = gm;
        s_scale = (gm > 1e-12f) ? (255.0f / gm) : 0.0f;
        s_cnt = 0;
    }
    __syncthreads();
    if (s_max[0] <= 0.0f) {
        // Exact fast-path: all scores <= 0 -> every group falls in bin 0 -> deterministic ascending [0..511].
        dst[tid] = tid;
        return;
    }

    float scale = s_scale;
    for (int i = tid; i < valid_g4; i += 512) {
        float4 v4 = sc4[i];
        if (v4.x > 0.0f) atomicAdd(&s_hist[min(255, max(1, (int)(v4.x * scale)))], 1u);
        if (v4.y > 0.0f) atomicAdd(&s_hist[min(255, max(1, (int)(v4.y * scale)))], 1u);
        if (v4.z > 0.0f) atomicAdd(&s_hist[min(255, max(1, (int)(v4.z * scale)))], 1u);
        if (v4.w > 0.0f) atomicAdd(&s_hist[min(255, max(1, (int)(v4.w * scale)))], 1u);
    }
    for (int i = (valid_g4 << 2) + tid; i < valid_g; i += 512) {
        float v = sc[i];
        if (v > 0.0f) atomicAdd(&s_hist[min(255, max(1, (int)(v * scale)))], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        unsigned int acc = 0;
        int tb = 0;
        for (int bin = 255; bin >= 1; --bin) {
            acc += s_hist[bin];
            if (acc >= (unsigned int)GRP_BUDGET) { tb = bin; break; }
        }
        s_thresh_bin = tb;
    }
    __syncthreads();

    int tb = s_thresh_bin;
    if (tb < 255) {
        for (int i = tid; i < valid_g4; i += 512) {
            float4 v4 = sc4[i];
            int b0 = (v4.x > 0.0f) ? min(255, max(1, (int)(v4.x * scale))) : 0;
            int b1 = (v4.y > 0.0f) ? min(255, max(1, (int)(v4.y * scale))) : 0;
            int b2 = (v4.z > 0.0f) ? min(255, max(1, (int)(v4.z * scale))) : 0;
            int b3 = (v4.w > 0.0f) ? min(255, max(1, (int)(v4.w * scale))) : 0;
            int base_i = i << 2;
            if (b0 > tb) { unsigned int p = atomicAdd(&s_cnt, 1u); if (p < (unsigned int)GRP_BUDGET) s_topk[p] = base_i + 0; }
            if (b1 > tb) { unsigned int p = atomicAdd(&s_cnt, 1u); if (p < (unsigned int)GRP_BUDGET) s_topk[p] = base_i + 1; }
            if (b2 > tb) { unsigned int p = atomicAdd(&s_cnt, 1u); if (p < (unsigned int)GRP_BUDGET) s_topk[p] = base_i + 2; }
            if (b3 > tb) { unsigned int p = atomicAdd(&s_cnt, 1u); if (p < (unsigned int)GRP_BUDGET) s_topk[p] = base_i + 3; }
        }
        for (int i = (valid_g4 << 2) + tid; i < valid_g; i += 512) {
            float v = sc[i];
            int bin = (v > 0.0f) ? min(255, max(1, (int)(v * scale))) : 0;
            if (bin > tb) {
                unsigned int pos = atomicAdd(&s_cnt, 1u);
                if (pos < (unsigned int)GRP_BUDGET) s_topk[pos] = i;
            }
        }
        __syncthreads();
    }
    // Wave 3: 512-thread parallel deterministic fill for bin == tb (5 us even at 1M tokens!)
    __shared__ unsigned int s_wcnt[16];
    __shared__ unsigned int s_woff[16];
    for (int base = 0; base < valid_g && s_cnt < (unsigned int)GRP_BUDGET; base += 512) {
        int i = base + tid;
        bool hit = false;
        if (i < valid_g) {
            float v = sc[i];
            int bin = (v > 0.0f) ? min(255, max(1, (int)(v * scale))) : 0;
            hit = (bin == tb);
        }
        unsigned int m = __ballot_sync(0xFFFFFFFFu, hit);
        int wid = tid >> 5, lane = tid & 31;
        if (lane == 0) s_wcnt[wid] = __popc(m);
        __syncthreads();
        if (tid == 0) {
            unsigned int cur = s_cnt;
            for (int w = 0; w < 16; ++w) { s_woff[w] = cur; cur += s_wcnt[w]; }
            s_cnt = cur;
        }
        __syncthreads();
        if (hit) {
            unsigned int pos = s_woff[wid] + __popc(m & ((1u << lane) - 1u));
            if (pos < (unsigned int)GRP_BUDGET) s_topk[pos] = i;
        }
        __syncthreads();
    }

    // Wave 3: 9-stage bitonic sort of s_topk[512] -> 100% DETERMINISTIC 0-diff sparse parity + ascending L2 locality!
    for (int k = 2; k <= GRP_BUDGET; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                int a = s_topk[tid], bval = s_topk[ixj];
                bool asc = ((tid & k) == 0);
                if (asc ? (a > bval) : (a < bval)) {
                    s_topk[tid] = bval;
                    s_topk[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
    int out_g = s_topk[tid];
    dst[tid] = (out_g == 0x7FFFFFFF) ? -1 : out_g;
}

// Fast sm_120+/sm_121a RoPE cos/sin for ATTN_ROPE_DIM=64, ROPE_THETA=10000000.0
// Eliminates FP64 pow()/cos()/sin() bottlenecks on GB10 (1:64 FP64 rate) while keeping <1e-7 accuracy up to 256K ctx.
__device__ __forceinline__ int qwen4_mrope_pos_for_pair(const int3* mrope, int b, int pair, int fallback_pos) {
    if (!mrope) return fallback_pos;
    int3 p = mrope[b];
    // Qwen4 interleaved M-RoPE: mrope_section = [11, 11, 10]
    int rem = pair % 3;
    if (rem == 1) return p.y;
    if (rem == 2 && pair < 30) return p.z;
    return p.x;
}

__device__ __forceinline__ void rope_cos_sin_64(int pos, int pair, float& cs, float& sn) {
#if __CUDA_ARCH__ >= 1200
    static constexpr double INV_FREQ_64[32] = {
        1.000000000000000000e+00, 6.042963902381327539e-01, 3.651741272548377149e-01, 2.206734069084590179e-01,
        1.333521432163324049e-01, 8.058421877614818873e-02, 4.869675251658631015e-02, 2.942727176209281726e-02,
        1.778279410038922943e-02, 1.074607828321317471e-02, 6.493816315762112689e-03, 3.924189758484535947e-03,
        2.371373705661655220e-03, 1.433012570236962815e-03, 8.659643233600653506e-04, 5.232991146814946926e-04,
        3.162277660168379332e-04, 1.910952974970440751e-04, 1.154781984689458246e-04, 6.978305848598664687e-05,
        4.216965034285822577e-05, 2.548296747979346967e-05, 1.539926526059492030e-05, 9.305720409296989962e-06,
        5.623413251903490804e-06, 3.398208328942559055e-06, 2.053525026457146118e-06, 1.240937760751719507e-06,
        7.498942093324558525e-07, 4.531583637600818038e-07, 2.738419634264361369e-07, 1.654817099943181506e-07
    };
    double ang = (double)pos * INV_FREQ_64[pair];
    ang -= 6.283185307179586476925 * floor(ang * 0.159154943091895335769);
    sincosf((float)ang, &sn, &cs);
#else
    double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair) / (double)ATTN_ROPE_DIM);
    double ang = (double)pos * inv_freq;
    cs = (float)cos(ang);
    sn = (float)sin(ang);
#endif
}

// ============================================================================
// 9. QSA QKV Norm + Partial RoPE + KV Store + Group-4 Indexer Compress
#ifndef ZAKO_E2M1_KV_HELPERS
#define ZAKO_E2M1_KV_HELPERS
__device__ __forceinline__ uint8_t f32_to_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag = (ax < 0.25f) ? 0u :
                  (ax < 0.75f) ? 1u :
                  (ax < 1.25f) ? 2u :
                  (ax < 1.75f) ? 3u :
                  (ax < 2.50f) ? 4u :
                  (ax < 3.50f) ? 5u :
                  (ax < 5.00f) ? 6u : 7u;
    return sign | mag;
}
__device__ __forceinline__ float e2m1_to_f32(uint8_t n) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[n & 0xFu];
}
#endif
//    kv_mode: 0=BF16, 1=INT8 (block-32), 2=INT4 (block-32), 3=FP4 E2M1 (block-32)
// ============================================================================
__global__ void __launch_bounds__(256) k_qsa_qkv_rope_store_kv_iq(
    const __nv_bfloat16* __restrict__ q_raw,     // [B, 8192]
    const __nv_bfloat16* __restrict__ k_raw,     // [B, 512]
    const __nv_bfloat16* __restrict__ v_raw,     // [B, 512]
    const __nv_bfloat16* __restrict__ idx_qk,    // [B, 640] (0..511 Q, 512..639 K_raw)
    const float* __restrict__ q_norm_w,          // [256] F32 direct
    const float* __restrict__ k_norm_w,          // [256] F32 direct
    const float* __restrict__ idx_qn_w,          // [128] F32 direct
    const float* __restrict__ idx_kn_w,          // [128] F32 direct
    const __nv_bfloat16* __restrict__ idx_tail,  // [3, 128] READ-ONLY tail of incomplete group
    __nv_bfloat16* __restrict__ q_out,           // [B, 16, 256]
    __nv_bfloat16* __restrict__ gate_out,        // [B, 16, 256]
    int8_t* __restrict__ idx_q_s8_out,           // [B, 4, 128]
    float* __restrict__ idx_q_sc_out,            // [B, 4]
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    half* __restrict__ k_scales,
    half* __restrict__ v_scales,
    int8_t* __restrict__ idx_k_grp_cache,        // [max_groups, 128] INT8
    float* __restrict__ idx_k_grp_sc_cache,      // [max_groups] FP32
    __nv_bfloat16* __restrict__ idx_k_raw_saved, // [B, 128] (nullable)
    const int* __restrict__ d_base_pos, int base_pos_imm, int kv_mode,
    const int* __restrict__ d_batch_pos = nullptr, const int* __restrict__ d_batch_kv_base = nullptr, int kv_base_imm = 0,
    const int* __restrict__ d_kv_page_table = nullptr, int kv_page_stride = 0, const int* __restrict__ d_batch_slots = nullptr,
    void* const* __restrict__ d_k_page_ptrs = nullptr,
    void* const* __restrict__ d_v_page_ptrs = nullptr,
    half* const* __restrict__ d_ks_page_ptrs = nullptr,
    half* const* __restrict__ d_vs_page_ptrs = nullptr,
    const int* __restrict__ d_batch_rope_pos = nullptr,
    const int3* __restrict__ d_mrope_pos = nullptr,
    int mrope_delta = 0,
    const int* __restrict__ d_batch_mrope_delta = nullptr,
    int k_kv_mode = -1
) {
    const int km = (k_kv_mode >= 0) ? k_kv_mode : kv_mode;
    int b = blockIdx.x;
    int y = blockIdx.y; // 0..15=Q, 16..17=K, 18..19=V, 20..23=idx_q, 24=idx_k_grp4
    int d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int pos = (d_batch_pos != nullptr) ? d_batch_pos[b] : (base_pos + b);
    int delta = (d_batch_mrope_delta != nullptr) ? d_batch_mrope_delta[b] : mrope_delta;
    int rope_pos = ((d_batch_rope_pos != nullptr) ? d_batch_rope_pos[b] : pos) + delta;
    int kv_pos;
    int phys_pg = -1;
    const bool use_page_ptrs = (d_kv_page_table != nullptr && d_k_page_ptrs != nullptr);
    if (d_kv_page_table != nullptr) {
        const int* pt = (d_batch_slots != nullptr)
            ? (d_kv_page_table + (size_t)d_batch_slots[b] * kv_page_stride)
            : d_kv_page_table;
        phys_pg = pt[pos >> 8];
        int in_pg = pos & 255;
        kv_pos = use_page_ptrs ? in_pg : ((phys_pg << 8) | in_pg);
    } else {
        kv_pos = ((d_batch_kv_base != nullptr) ? d_batch_kv_base[b] : kv_base_imm) + pos;
    }
    if (y >= 20 && (d_kv_page_table != nullptr || d_batch_kv_base != nullptr || kv_base_imm != 0)) return;

    if (y < 16) {
        const __nv_bfloat16* qp = q_raw + ((size_t)b * 16 + y) * 512;
        float qv = __bfloat162float(qp[d]);
        gate_out[((size_t)b * 16 + y) * 256 + d] = qp[256 + d];

        float sq = warp_reduce_sum(qv * qv);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 8) {
            float v = sm[d];
            v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
            if (d == 0) sm[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(qv * sm[0] * q_norm_w[d]));
        __shared__ float s_buf[256];
        s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs, sn;
            rope_cos_sin_64(qwen4_mrope_pos_for_pair(d_mrope_pos, b, pair, rope_pos), pair, cs, sn);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        if (km == 4 || km == 5) {
            __syncthreads();
            s_buf[d] = x;
            __syncthreads();
            if (d < 32) {
                float reg[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) reg[i] = s_buf[d * 8 + i];
                gemma4::turbo_detail::rotate_warp_inplace<256, false>(reg, d);
                #pragma unroll
                for (int i = 0; i < 8; ++i) s_buf[d * 8 + i] = reg[i];
            }
            __syncthreads();
            x = s_buf[d];
        }
        q_out[((size_t)b * 16 + y) * 256 + d] = __float2bfloat16(x);
    } else if (y < 18) {
        int kh = y - 16;
        float kv = __bfloat162float(k_raw[((size_t)b * 2 + kh) * 256 + d]);
        float sq = warp_reduce_sum(kv * kv);
        __shared__ float sm[8];
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 8) {
            float v = sm[d];
            v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
            if (d == 0) sm[0] = rsqrtf(v * (1.0f / 256.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(kv * sm[0] * k_norm_w[d]));
        __shared__ float s_buf[256];
        s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs, sn;
            rope_cos_sin_64(qwen4_mrope_pos_for_pair(d_mrope_pos, b, pair, rope_pos), pair, cs, sn);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        void* k_dst = use_page_ptrs ? d_k_page_ptrs[phys_pg] : k_cache;
        half* ks_dst = (use_page_ptrs && d_ks_page_ptrs != nullptr) ? d_ks_page_ptrs[phys_pg] : k_scales;
        size_t base_k = (size_t)kv_pos * 2 + kh;
        if (km == 0) {
            reinterpret_cast<__nv_bfloat16*>(k_dst)[base_k * 256 + d] = __float2bfloat16(x);
        } else if (km == 1) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(x * (127.0f / amax)))) : 0;
            reinterpret_cast<int8_t*>(k_dst)[base_k * 256 + d] = (int8_t)q;
            if ((d & 31) == 0) ks_dst[base_k * 8 + (d >> 5)] = __float2half(sc);
        } else if (km == 2) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(x * (7.0f / amax)))) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)((q + 8) & 0xF) | (uint8_t)(((q_hi + 8) & 0xF) << 4);
                reinterpret_cast<uint8_t*>(k_dst)[base_k * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) ks_dst[base_k * 8 + (d >> 5)] = __float2half(sc);
        } else if (km == 4 || km == 5) {
            __syncthreads();
            s_buf[d] = x;
            __syncthreads();
            if (d < 32) {
                float reg[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) reg[i] = s_buf[d * 8 + i];
                uint8_t* dst = reinterpret_cast<uint8_t*>(k_dst) + base_k * ((km == 4) ? 132ULL : 100ULL);
                if (km == 4) gemma4::turbo_detail::quantize_and_store_head<256, 4>(reg, dst, d);
                else         gemma4::turbo_detail::quantize_and_store_head<256, 3>(reg, dst, d);
            }
        } else {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 6.0f);
            int q = (amax > 0.0f) ? (int)f32_to_e2m1(x * (6.0f / amax)) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)(q & 0xF) | (uint8_t)((q_hi & 0xF) << 4);
                reinterpret_cast<uint8_t*>(k_dst)[base_k * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) ks_dst[base_k * 8 + (d >> 5)] = __float2half(sc);
        }
    } else if (y < 20) {
        int vh = y - 18;
        float x = __bfloat162float(v_raw[((size_t)b * 2 + vh) * 256 + d]);
        void* v_dst = (use_page_ptrs && d_v_page_ptrs != nullptr) ? d_v_page_ptrs[phys_pg] : v_cache;
        half* vs_dst = (use_page_ptrs && d_vs_page_ptrs != nullptr) ? d_vs_page_ptrs[phys_pg] : v_scales;
        size_t base_v = (size_t)kv_pos * 2 + vh;
        if (kv_mode == 0) {
            reinterpret_cast<__nv_bfloat16*>(v_dst)[base_v * 256 + d] = __float2bfloat16(x);
        } else if (kv_mode == 1) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(x * (127.0f / amax)))) : 0;
            reinterpret_cast<int8_t*>(v_dst)[base_v * 256 + d] = (int8_t)q;
            if ((d & 31) == 0) vs_dst[base_v * 8 + (d >> 5)] = __float2half(sc);
        } else if (kv_mode == 2) {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 7.0f);
            int q = (amax > 0.0f) ? max(-7, min(7, __float2int_rn(x * (7.0f / amax)))) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)((q + 8) & 0xF) | (uint8_t)(((q_hi + 8) & 0xF) << 4);
                reinterpret_cast<uint8_t*>(v_dst)[base_v * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) vs_dst[base_v * 8 + (d >> 5)] = __float2half(sc);
        } else if (kv_mode == 4 || kv_mode == 5) {
            __shared__ float s_vbuf[256];
            s_vbuf[d] = x;
            __syncthreads();
            if (d < 32) {
                float reg[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) reg[i] = s_vbuf[d * 8 + i];
                uint8_t* dst = reinterpret_cast<uint8_t*>(v_dst) + base_v * ((kv_mode == 4) ? 132ULL : 100ULL);
                if (kv_mode == 4) gemma4::turbo_detail::quantize_and_store_head<256, 4>(reg, dst, d);
                else              gemma4::turbo_detail::quantize_and_store_head<256, 3>(reg, dst, d);
            }
        } else {
            float amax = warp_reduce_max(fabsf(x));
            float sc = amax * (1.0f / 6.0f);
            int q = (amax > 0.0f) ? (int)f32_to_e2m1(x * (6.0f / amax)) : 0;
            int q_hi = __shfl_down_sync(0xFFFFFFFFu, q, 1);
            if ((d & 1) == 0) {
                uint8_t packed = (uint8_t)(q & 0xF) | (uint8_t)((q_hi & 0xF) << 4);
                reinterpret_cast<uint8_t*>(v_dst)[base_v * 128 + (d >> 1)] = packed;
            }
            if ((d & 31) == 0) vs_dst[base_v * 8 + (d >> 5)] = __float2half(sc);
        }
    } else if (y < 24) {
        // idx_q head ih = y - 20 (all 256 threads hit __syncthreads cleanly!)
        int ih = y - 20;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float v = (d < 128) ? __bfloat162float(idx_qk[(size_t)b * 640 + ih * 128 + d]) : 0.0f;
        float sq = warp_reduce_sum(v * v);
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = (d < 128) ? __bfloat162float(__float2bfloat16(v * sm[0] * idx_qn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs, sn;
            rope_cos_sin_64(rope_pos, pair, cs, sn);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        float wm = warp_reduce_max(fabsf(x));
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        if (d < 128) {
            float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            int q = max(-127, min(127, __float2int_rn(x / sc)));
            idx_q_s8_out[((size_t)b * 4 + ih) * 128 + d] = (int8_t)q;
            if (d == 0) idx_q_sc_out[(size_t)b * 4 + ih] = sc;
        }
    } else if (y == 24) {
        // Exact Qwen4 Group-4 K_idx compression (mean of 4 tokens -> BF16 -> RMSNorm -> RoPE(pos0) -> INT8!)
        if (d < 128) {
            __nv_bfloat16 k_cur = idx_qk[(size_t)b * 640 + 512 + d];
            if (idx_k_raw_saved != nullptr) idx_k_raw_saved[(size_t)b * 128 + d] = k_cur;
        }
        if ((pos & 3) != 3) return; // uniform across CTA!
        int g    = pos >> 2;
        int pos0 = g << 2;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float km = 0.0f;
        if (d < 128) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int p = pos0 + j;
                __nv_bfloat16 kv = (p < base_pos) ? idx_tail[(size_t)j * 128 + d]
                                                  : idx_qk[(size_t)(p - base_pos) * 640 + 512 + d];
                sum += __bfloat162float(kv);
            }
            km = __bfloat162float(__float2bfloat16(sum * 0.25f));
        }
        float sq = warp_reduce_sum(km * km);
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = (d < 128) ? __bfloat162float(__float2bfloat16(km * sm[0] * idx_kn_w[d])) : 0.0f;
        if (d < 128) s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs, sn;
            rope_cos_sin_64(pos0, pair, cs, sn);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        float wm = warp_reduce_max(fabsf(x));
        if (d < 128 && (d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        if (d < 128) {
            float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
            float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            int q = max(-127, min(127, __float2int_rn(x / sc)));
            idx_k_grp_cache[(size_t)g * 128 + d] = (int8_t)q;
            if (d == 0) idx_k_grp_sc_cache[g] = sc;
        }
    }
}

// Dedicated 128-thread QSA Indexer Q-RoPE + Group-4 K-Compress kernel for indexer_stream overlap!
// Bit-identical to y=20..24 of k_qsa_qkv_rope_store_kv_iq, with 0 idle warps (128 threads vs 256).
// Grid: (B, 5), Block: (128)  [y=0..3: idx_q heads, y=4: idx_k_grp4]
__global__ void __launch_bounds__(128) k_qsa_idx_rope_store_iq(
    const __nv_bfloat16* __restrict__ idx_qk,        // [B, 640] (0..511 Q, 512..639 K_raw)
    const float* __restrict__ idx_qn_w,              // [128] F32 direct
    const float* __restrict__ idx_kn_w,              // [128] F32 direct
    const __nv_bfloat16* __restrict__ idx_tail,      // [3, 128] READ-ONLY tail of incomplete group
    int8_t* __restrict__ idx_q_s8_out,               // [B, 4, 128]
    float* __restrict__ idx_q_sc_out,                // [B, 4]
    int8_t* __restrict__ idx_k_grp_cache,            // [max_groups, 128] INT8
    float* __restrict__ idx_k_grp_sc_cache,          // [max_groups] FP32
    __nv_bfloat16* __restrict__ idx_k_raw_saved,     // [B, 128] (nullable)
    const int* __restrict__ d_base_pos, int base_pos_imm,
    const int* __restrict__ d_batch_rope_pos = nullptr
) {
    int b = blockIdx.x;
    int y = blockIdx.y; // 0..3 = idx_q, 4 = idx_k_grp4
    int d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int pos = base_pos + b;
    int rope_pos = (d_batch_rope_pos != nullptr) ? d_batch_rope_pos[b] : pos;

    if (y < 4) {
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float v = __bfloat162float(idx_qk[(size_t)b * 640 + y * 128 + d]);
        float sq = warp_reduce_sum(v * v);
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(v * sm[0] * idx_qn_w[d]));
        s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs, sn;
            rope_cos_sin_64(rope_pos, pair, cs, sn);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        float wm = warp_reduce_max(fabsf(x));
        if ((d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        int q = max(-127, min(127, __float2int_rn(x / sc)));
        idx_q_s8_out[((size_t)b * 4 + y) * 128 + d] = (int8_t)q;
        if (d == 0) idx_q_sc_out[(size_t)b * 4 + y] = sc;
    } else {
        __nv_bfloat16 k_cur = idx_qk[(size_t)b * 640 + 512 + d];
        if (idx_k_raw_saved != nullptr) idx_k_raw_saved[(size_t)b * 128 + d] = k_cur;
        if ((pos & 3) != 3) return;
        int g    = pos >> 2;
        int pos0 = g << 2;
        __shared__ float sm[4];
        __shared__ float s_buf[128];
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int p = pos0 + j;
            __nv_bfloat16 kv = (p < base_pos) ? idx_tail[(size_t)j * 128 + d]
                                              : idx_qk[(size_t)(p - base_pos) * 640 + 512 + d];
            sum += __bfloat162float(kv);
        }
        float km = __bfloat162float(__float2bfloat16(sum * 0.25f));
        float sq = warp_reduce_sum(km * km);
        if ((d & 31) == 0) sm[d >> 5] = sq;
        __syncthreads();
        if (d < 4) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
            if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
        }
        __syncthreads();
        float x = __bfloat162float(__float2bfloat16(km * sm[0] * idx_kn_w[d]));
        s_buf[d] = x;
        __syncthreads();
        if (d < ATTN_ROPE_DIM) {
            int pair = d & 31;
            float cs, sn;
            rope_cos_sin_64(pos0, pair, cs, sn);
            x = (d < 32) ? (s_buf[d] * cs - s_buf[d + 32] * sn) : (s_buf[d] * cs + s_buf[d - 32] * sn);
        }
        float wm = warp_reduce_max(fabsf(x));
        if ((d & 31) == 0) sm[d >> 5] = wm;
        __syncthreads();
        float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
        int q = max(-127, min(127, __float2int_rn(x / sc)));
        idx_k_grp_cache[(size_t)g * 128 + d] = (int8_t)q;
        if (d == 0) idx_k_grp_sc_cache[g] = sc;
    }
}

// Update idx_tail[0..2, 128] after committing `commit_n` tokens starting at `base_pos`!
// Grid: (1), Block: (128)
__global__ void __launch_bounds__(128) k_qsa_idx_tail_commit(
    __nv_bfloat16* __restrict__ idx_tail,       // [3, 128]
    const __nv_bfloat16* __restrict__ idx_raw,  // [B, 128] (or idx_qk with stride 640!)
    int raw_stride, int raw_off,
    const int* __restrict__ d_base_pos, int base_pos_imm, int commit_n,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    int d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int new_len = base_pos + commit_n;
    int tail_len = new_len & 3;
    int tail_start = new_len - tail_len;
    __nv_bfloat16 tmp[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        int p = tail_start + j;
        if (j < tail_len) {
            if (p < base_pos) tmp[j] = idx_tail[(size_t)j * 128 + d];
            else {
                int m = p - base_pos;
                int src_idx = (d_acc_nodes != nullptr) ? d_acc_nodes[m] : m;
                tmp[j] = idx_raw[(size_t)src_idx * raw_stride + raw_off + d];
            }
        } else {
            tmp[j] = __float2bfloat16(0.0f);
        }
    }
    #pragma unroll
    for (int j = 0; j < 3; ++j) idx_tail[(size_t)j * 128 + d] = tmp[j];
}

// Shift PLE prev_toks[2] by commit_n tokens from token_ids[0..commit_n-1]
__global__ void __launch_bounds__(32) k_ple_prev_commit_iq(
    int64_t* __restrict__ prev_toks,       // [2]
    const int64_t* __restrict__ token_ids, // [B]
    int commit_n,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    if (threadIdx.x == 0 && commit_n > 0) {
        if (commit_n >= 2) {
            int i0 = (d_acc_nodes != nullptr) ? d_acc_nodes[commit_n - 2] : (commit_n - 2);
            int i1 = (d_acc_nodes != nullptr) ? d_acc_nodes[commit_n - 1] : (commit_n - 1);
            prev_toks[0] = token_ids[i0];
            prev_toks[1] = token_ids[i1];
        } else {
            int i0 = (d_acc_nodes != nullptr) ? d_acc_nodes[0] : 0;
            prev_toks[0] = prev_toks[1];
            prev_toks[1] = token_ids[i0];
        }
    }
}

// Wave 3: 8-Head GQA-Shared, Tiled-8 Vectorized SMEM QSA Split-KV Attention!
// 1 block = 1 KV head serving ALL 8 Q heads (8x LESS KV bandwidth, 16x FEWER barriers, 128-bit vectorized loads!)
// Cuts 10x QSA prefill from 128.5 ms -> ~10 ms and 64K-1M decode from 1.74 ms -> ~0.25 ms!
// Grid: (B, 2 /*KV heads*/, n_splits), Block: (256 = 8 warps = 8 Q heads; lane owns 8 dims = 1 uint4!)
template<int K_MODE, int V_MODE = K_MODE>
__global__ void __launch_bounds__(256) k_qsa_splitkv_gqa8_iq(
    const __nv_bfloat16* __restrict__ Q,       // [B, 16, 256]
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    const int* __restrict__ topk_grp,          // [B, 512] (nullptr -> exact dense 0..valid_len-1!)
    float* __restrict__ part_O,                // [B, 16, n_splits, 256]
    float* __restrict__ part_m,                // [B, 16, n_splits]
    float* __restrict__ part_l,                // [B, 16, n_splits]
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits,
    const int* __restrict__ d_batch_pos = nullptr, const int* __restrict__ d_batch_kv_base = nullptr, int kv_base_imm = 0,
    const int* __restrict__ d_kv_page_table = nullptr, int kv_page_stride = 0, const int* __restrict__ d_batch_slots = nullptr,
    const void* __restrict__ K_tail = nullptr, const void* __restrict__ V_tail = nullptr,
    const half* __restrict__ Ks_tail = nullptr, const half* __restrict__ Vs_tail = nullptr,
    void* const* __restrict__ d_k_page_ptrs = nullptr,
    void* const* __restrict__ d_v_page_ptrs = nullptr,
    half* const* __restrict__ d_ks_page_ptrs = nullptr,
    half* const* __restrict__ d_vs_page_ptrs = nullptr,
    const uint8_t* __restrict__ d_tree_anc_mask = nullptr,
    int tree_base_pos = 0,
    int tree_vt = 0
) {
    int b    = blockIdx.x;
    int kh   = blockIdx.y; // 0 or 1
    int sp   = blockIdx.z;
    int wid  = threadIdx.x >> 5; // 0..7 -> Q head offset inside KV group!
    int lane = threadIdx.x & 31; // 0..31 -> 8 dims: lane*8 .. lane*8+7
    int qh   = kh * 8 + wid;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int t_base   = (tree_base_pos >= 0) ? tree_base_pos : base_pos;

    int valid_len   = (d_batch_pos != nullptr) ? (d_batch_pos[b] + 1) : (base_pos + b + 1);
    if (d_tree_anc_mask != nullptr && tree_vt > 0 && valid_len < t_base + tree_vt) {
        valid_len = t_base + tree_vt;
    }
    int slot_kv_off = (d_batch_kv_base != nullptr) ? d_batch_kv_base[b] : kv_base_imm;
    const int* slot_pt = nullptr;
    if (d_kv_page_table != nullptr) {
        slot_pt = (d_batch_slots != nullptr)
            ? (d_kv_page_table + (size_t)d_batch_slots[b] * kv_page_stride)
            : d_kv_page_table;
    }
    int tail_start  = valid_len & ~3;
    int tail_len    = valid_len - tail_start;
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items     = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;

    int chunk = (n_items + n_splits - 1) / n_splits;
    int i0 = sp * chunk;
    int i1 = min(n_items, i0 + chunk);

    // Load Q[b, qh, lane*8 .. +7] ONCE into 8 registers via single 16-byte uint4 load!
    uint4 qv4 = reinterpret_cast<const uint4*>(Q + ((size_t)b * 16 + qh) * 256)[lane];
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
    float qf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(q2[j]);
        qf[2 * j + 0] = f.x * 0.0625f;
        qf[2 * j + 1] = f.y * 0.0625f;
    }

    float acc[8] = {0,0,0,0,0,0,0,0};
    float m_run = -1e30f, l_run = 0.0f;

    __shared__ float sK[8][256]; // 8 KB
    __shared__ float sV[8][256]; // 8 KB -> 16 KB total SMEM (6 blocks/SM!)
    __shared__ uint8_t s_ok[8];

    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;
    int blk32 = lane >> 2; // all 8 dims of lane share the EXACT same block-32 scale!

    for (int ii = i0; ii < i1; ii += 8) {
        // Phase 1: All 8 warps cooperatively load 8 KV tokens (1 KV token per warp, vectorized!)
        int idx = ii + wid;
        int pos = -1;
        bool is_tl = false;
        if (idx < i1) {
            if (grp_ptr != nullptr) {
                if (idx < n_grp_items * 4) {
                    int g = grp_ptr[idx >> 2];
                    if (g >= 0) pos = (g << 2) + (idx & 3);
                } else {
                    pos = tail_start + (idx - n_grp_items * 4);
                    is_tl = (K_tail != nullptr);
                }
            } else {
                pos = idx;
            }
        }
        bool ok = (K_tail != nullptr && !is_tl) ? (pos >= 0) : (pos >= 0 && pos < valid_len);
        if (ok && d_tree_anc_mask != nullptr) {
            uint8_t mask = d_tree_anc_mask[b];
            ok = (pos < t_base) ||
                 (pos < t_base + tree_vt && (((mask >> (pos - t_base)) & 1u) != 0u));
        }
        if (lane == 0) s_ok[wid] = ok ? 1 : 0;

        if (ok) {
            const void* k_src = K_cache;
            const void* v_src = V_cache;
            const half* ks_src = K_scales;
            const half* vs_src = V_scales;
            int phys_pos;
            if (slot_pt != nullptr) {
                int phys_pg = slot_pt[pos >> 8];
                int in_pg = pos & 255;
                if (d_k_page_ptrs != nullptr) {
                    k_src = d_k_page_ptrs[phys_pg];
                    v_src = d_v_page_ptrs[phys_pg];
                    if constexpr (K_MODE >= 1 && K_MODE <= 3) {
                        ks_src = d_ks_page_ptrs[phys_pg];
                    }
                    if constexpr (V_MODE >= 1 && V_MODE <= 3) {
                        vs_src = d_vs_page_ptrs[phys_pg];
                    }
                    phys_pos = in_pg;
                } else {
                    phys_pos = (phys_pg << 8) | in_pg;
                }
            } else {
                phys_pos = slot_kv_off + pos;
            }
            size_t kv_base = (size_t)phys_pos * 2 + kh;
            float kf[8], vf[8];
            const bool tl = (K_tail != nullptr && is_tl);
            if constexpr (K_MODE == 0) {
                uint4 ku = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_src) + kv_base * 256)[lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fk = __bfloat1622float2(kp[j]);
                    kf[2*j] = fk.x; kf[2*j+1] = fk.y;
                }
            } else if constexpr (K_MODE == 1) {
                float ksc = __half2float(ks_src[kv_base * 8 + blk32]);
                uint2 ku = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(k_src) + kv_base * 256)[lane];
                const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                #pragma unroll
                for (int j = 0; j < 8; ++j) kf[j] = (float)kp[j] * ksc;
            } else if constexpr (K_MODE == 4 || K_MODE == 5) {
                const uint8_t* Kc_p = reinterpret_cast<const uint8_t*>(tl ? K_tail : k_src);
                constexpr size_t HB = (K_MODE == 4) ? 132ULL : 100ULL;
                constexpr int BITS = (K_MODE == 4) ? 4 : 3;
                turbo_dequant8_lane<BITS>(Kc_p + kv_base * HB, lane, kf);
            } else {
                const half* Ksc_p = tl ? Ks_tail : ks_src;
                const uint8_t* Kc_p = reinterpret_cast<const uint8_t*>(tl ? K_tail : k_src);
                float ksc = __half2float(Ksc_p[kv_base * 8 + blk32]);
                uint32_t kw = reinterpret_cast<const uint32_t*>(Kc_p + kv_base * 128)[lane];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint8_t kb = (uint8_t)((kw >> (j * 8)) & 0xFFu);
                    if constexpr (K_MODE == 3) {
                        kf[2*j+0] = e2m1_to_f32(kb & 0xFu) * ksc;
                        kf[2*j+1] = e2m1_to_f32(kb >> 4)   * ksc;
                    } else {
                        kf[2*j+0] = (float)((int)(kb & 0xF) - 8) * ksc;
                        kf[2*j+1] = (float)((int)(kb >> 4)  - 8) * ksc;
                    }
                }
            }
            if constexpr (V_MODE == 0) {
                uint4 vu = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_src) + kv_base * 256)[lane];
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fv = __bfloat1622float2(vp[j]);
                    vf[2*j] = fv.x; vf[2*j+1] = fv.y;
                }
            } else if constexpr (V_MODE == 1) {
                float vsc = __half2float(vs_src[kv_base * 8 + blk32]);
                uint2 vu = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(v_src) + kv_base * 256)[lane];
                const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                #pragma unroll
                for (int j = 0; j < 8; ++j) vf[j] = (float)vp[j] * vsc;
            } else if constexpr (V_MODE == 4 || V_MODE == 5) {
                const uint8_t* Vc_p = reinterpret_cast<const uint8_t*>(tl ? V_tail : v_src);
                constexpr size_t HB = (V_MODE == 4) ? 132ULL : 100ULL;
                constexpr int BITS = (V_MODE == 4) ? 4 : 3;
                turbo_dequant8_lane<BITS>(Vc_p + kv_base * HB, lane, vf);
            } else {
                const half* Vsc_p = tl ? Vs_tail : vs_src;
                const uint8_t* Vc_p = reinterpret_cast<const uint8_t*>(tl ? V_tail : v_src);
                float vsc = __half2float(Vsc_p[kv_base * 8 + blk32]);
                uint32_t vw = reinterpret_cast<const uint32_t*>(Vc_p + kv_base * 128)[lane];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint8_t vb = (uint8_t)((vw >> (j * 8)) & 0xFFu);
                    if constexpr (V_MODE == 3) {
                        vf[2*j+0] = e2m1_to_f32(vb & 0xFu) * vsc;
                        vf[2*j+1] = e2m1_to_f32(vb >> 4)   * vsc;
                    } else {
                        vf[2*j+0] = (float)((int)(vb & 0xF) - 8) * vsc;
                        vf[2*j+1] = (float)((int)(vb >> 4)  - 8) * vsc;
                    }
                }
            }
            reinterpret_cast<float4*>(sK[wid] + lane * 8)[0] = make_float4(kf[0], kf[1], kf[2], kf[3]);
            reinterpret_cast<float4*>(sK[wid] + lane * 8)[1] = make_float4(kf[4], kf[5], kf[6], kf[7]);
            reinterpret_cast<float4*>(sV[wid] + lane * 8)[0] = make_float4(vf[0], vf[1], vf[2], vf[3]);
            reinterpret_cast<float4*>(sV[wid] + lane * 8)[1] = make_float4(vf[4], vf[5], vf[6], vf[7]);
        }
        __syncthreads();

        // Phase 2: All 8 warps (8 Q heads) attend to all 8 cached KV tokens with ZERO inner barriers!
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!s_ok[j]) continue;
            float4 k0 = reinterpret_cast<const float4*>(sK[j] + lane * 8)[0];
            float4 k1 = reinterpret_cast<const float4*>(sK[j] + lane * 8)[1];
            float dp = fmaf(qf[0], k0.x, fmaf(qf[1], k0.y, fmaf(qf[2], k0.z, fmaf(qf[3], k0.w,
                       fmaf(qf[4], k1.x, fmaf(qf[5], k1.y, fmaf(qf[6], k1.z, qf[7] * k1.w)))))));
            float score = warp_reduce_sum(dp);

            float m_new = fmaxf(m_run, score);
            float alpha = __expf(m_run - m_new);
            float p     = __expf(score - m_new);

            float4 v0 = reinterpret_cast<const float4*>(sV[j] + lane * 8)[0];
            float4 v1 = reinterpret_cast<const float4*>(sV[j] + lane * 8)[1];
            acc[0] = fmaf(acc[0], alpha, p * v0.x); acc[1] = fmaf(acc[1], alpha, p * v0.y);
            acc[2] = fmaf(acc[2], alpha, p * v0.z); acc[3] = fmaf(acc[3], alpha, p * v0.w);
            acc[4] = fmaf(acc[4], alpha, p * v1.x); acc[5] = fmaf(acc[5], alpha, p * v1.y);
            acc[6] = fmaf(acc[6], alpha, p * v1.z); acc[7] = fmaf(acc[7], alpha, p * v1.w);
            l_run = fmaf(l_run, alpha, p);
            m_run = m_new;
        }
        __syncthreads();
    }

    size_t out_idx = ((size_t)b * 16 + qh) * n_splits + sp;
    float* dst_o = part_O + out_idx * 256 + lane * 8;
    reinterpret_cast<float4*>(dst_o)[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    reinterpret_cast<float4*>(dst_o)[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    if (lane == 0) {
        part_m[out_idx] = m_run;
        part_l[out_idx] = l_run;
    }
}

// Query-Tiled (QT=4) Multi-Slot PagedKV Split-KV Verification Attention!
// Shares ONE KV cache read across QT=min(vt, 4) verify tokens belonging to the SAME slot,
// eliminating vt-x redundant KV DRAM bandwidth while preserving exact per-query causal mask (pos_q >= pos_k).
// Supports BF16 (0), INT8 (1), INT4 (2), and FP4 E2M1 (3) KV caches (paged or contiguous).
// Static SMEM = sK[8][256] (8 KB) + sV[8][256] (8 KB) + s_pos[8] (32 B) = 16,416 B (16.03 KB).
// Grid: (B_slots * ceil(vt / QT), 2 /*KV heads*/, n_splits), Block: (256 = 8 warps = 8 Q heads)
template<int K_MODE, int QT = 4, int V_MODE = K_MODE>
__global__ void __launch_bounds__(256, 2) k_qsa_splitkv_gqa8_qt_iq(
    const __nv_bfloat16* __restrict__ Q,       // [B_slots * vt, 16, 256]
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    float* __restrict__ part_O,                // [B_slots * vt, 16, n_splits, 256]
    float* __restrict__ part_m,                // [B_slots * vt, 16, n_splits]
    float* __restrict__ part_l,                // [B_slots * vt, 16, n_splits]
    int vt, int tiles_per_slot, int n_splits,
    const int* __restrict__ d_batch_pos,
    const int* __restrict__ d_batch_kv_base,
    const int* __restrict__ d_kv_page_table, int kv_page_stride,
    const int* __restrict__ d_batch_slots,
    void* const* __restrict__ d_k_page_ptrs = nullptr,
    void* const* __restrict__ d_v_page_ptrs = nullptr,
    half* const* __restrict__ d_ks_page_ptrs = nullptr,
    half* const* __restrict__ d_vs_page_ptrs = nullptr,
    const uint8_t* __restrict__ d_tree_anc_mask = nullptr,
    const int* __restrict__ d_slot_base_pos = nullptr,
    int tree_vt = 0
) {
    int slot_idx     = blockIdx.x / tiles_per_slot;
    int tile_in_slot = blockIdx.x - slot_idx * tiles_per_slot;
    int k0           = tile_in_slot * QT;
    int q_cnt        = min(QT, vt - k0);
    int b0           = slot_idx * vt + k0;

    int kh   = blockIdx.y; // 0 or 1
    int sp   = blockIdx.z;
    int wid  = threadIdx.x >> 5; // 0..7 -> Q head offset inside KV group
    int lane = threadIdx.x & 31; // 0..31 -> 8 dims: lane*8 .. lane*8+7
    int qh   = kh * 8 + wid;

    int q_pos[QT];
    uint8_t q_mask[QT];
    int tvt = (tree_vt > 0) ? tree_vt : vt;
    int tree_base_p = 0;
    if (d_tree_anc_mask != nullptr) {
        tree_base_p = (d_slot_base_pos != nullptr) ? d_slot_base_pos[slot_idx] : d_batch_pos[slot_idx * vt];
    }
    int max_valid_len = 0;
    #pragma unroll
    for (int q = 0; q < QT; ++q) {
        if (q < q_cnt) {
            int q_idx = b0 + q;
            int qp = d_batch_pos[q_idx];
            q_pos[q] = qp;
            if (qp + 1 > max_valid_len) max_valid_len = qp + 1;
            if (d_tree_anc_mask != nullptr) {
                int s_id = q_idx / tvt;
                int u    = q_idx - s_id * tvt;
                q_mask[q] = d_tree_anc_mask[s_id * tvt + u];
            } else {
                q_mask[q] = 0;
            }
        } else {
            q_pos[q] = -1;
            q_mask[q] = 0;
        }
    }
    if (d_tree_anc_mask != nullptr) {
        int tree_end = tree_base_p + tvt;
        if (tree_end > max_valid_len) max_valid_len = tree_end;
    }

    int slot_kv_off = (d_batch_kv_base != nullptr) ? d_batch_kv_base[b0] : 0;
    const int* slot_pt = nullptr;
    if (d_kv_page_table != nullptr) {
        slot_pt = (d_batch_slots != nullptr)
            ? (d_kv_page_table + (size_t)d_batch_slots[b0] * kv_page_stride)
            : d_kv_page_table;
    }

    int chunk = (max_valid_len + n_splits - 1) / n_splits;
    int i0 = sp * chunk;
    int i1 = min(max_valid_len, i0 + chunk);

    // Load Q[b0 + q, qh, lane*8 .. +7] ONCE into registers for all q in 0..q_cnt-1
    float qf[QT][8];
    float acc[QT][8];
    float m_run[QT];
    float l_run[QT];
    #pragma unroll
    for (int q = 0; q < QT; ++q) {
        m_run[q] = -1e30f;
        l_run[q] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[q][j] = 0.0f;
        if (q < q_cnt) {
            uint4 qv4 = reinterpret_cast<const uint4*>(Q + ((size_t)(b0 + q) * 16 + qh) * 256)[lane];
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f = __bfloat1622float2(q2[j]);
                qf[q][2 * j + 0] = f.x * 0.0625f;
                qf[q][2 * j + 1] = f.y * 0.0625f;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) qf[q][j] = 0.0f;
        }
    }

    __shared__ float sK[8][256]; // 8,192 B
    __shared__ float sV[8][256]; // 8,192 B
    __shared__ int   s_pos[8];   //    32 B -> Total 16,416 B (16.03 KB)
    static_assert(sizeof(sK) + sizeof(sV) + sizeof(s_pos) == 16416, "QSA QT SMEM footprint check");

    int blk32 = lane >> 2;

    for (int ii = i0; ii < i1; ii += 8) {
        // Phase 1: All 8 warps cooperatively load 8 KV tokens ONCE for all QT queries!
        int pos = ii + wid;
        bool ok = (pos < i1);
        if (lane == 0) s_pos[wid] = ok ? pos : -1;

        if (ok) {
            const void* k_src = K_cache;
            const void* v_src = V_cache;
            const half* ks_src = K_scales;
            const half* vs_src = V_scales;
            int phys_pos;
            if (slot_pt != nullptr) {
                int phys_pg = slot_pt[pos >> 8];
                int in_pg = pos & 255;
                if (d_k_page_ptrs != nullptr) {
                    k_src = d_k_page_ptrs[phys_pg];
                    v_src = d_v_page_ptrs[phys_pg];
                    if constexpr (K_MODE >= 1 && K_MODE <= 3) {
                        ks_src = d_ks_page_ptrs[phys_pg];
                    }
                    if constexpr (V_MODE >= 1 && V_MODE <= 3) {
                        vs_src = d_vs_page_ptrs[phys_pg];
                    }
                    phys_pos = in_pg;
                } else {
                    phys_pos = (phys_pg << 8) | in_pg;
                }
            } else {
                phys_pos = slot_kv_off + pos;
            }
            size_t kv_base = (size_t)phys_pos * 2 + kh;
            float kf[8], vf[8];
            if constexpr (K_MODE == 0) {
                uint4 ku = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(k_src) + kv_base * 256)[lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fk = __bfloat1622float2(kp[j]);
                    kf[2*j] = fk.x; kf[2*j+1] = fk.y;
                }
            } else if constexpr (K_MODE == 1) {
                float ksc = __half2float(ks_src[kv_base * 8 + blk32]);
                uint2 ku = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(k_src) + kv_base * 256)[lane];
                const int8_t* kp = reinterpret_cast<const int8_t*>(&ku);
                #pragma unroll
                for (int j = 0; j < 8; ++j) kf[j] = (float)kp[j] * ksc;
            } else {
                const uint8_t* Kc_p = reinterpret_cast<const uint8_t*>(k_src);
                float ksc = __half2float(ks_src[kv_base * 8 + blk32]);
                uint32_t kw = reinterpret_cast<const uint32_t*>(Kc_p + kv_base * 128)[lane];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint8_t kb = (uint8_t)((kw >> (j * 8)) & 0xFFu);
                    if constexpr (K_MODE == 3) {
                        kf[2*j+0] = e2m1_to_f32(kb & 0xFu) * ksc;
                        kf[2*j+1] = e2m1_to_f32(kb >> 4)   * ksc;
                    } else {
                        kf[2*j+0] = (float)((int)(kb & 0xF) - 8) * ksc;
                        kf[2*j+1] = (float)((int)(kb >> 4)  - 8) * ksc;
                    }
                }
            }
            if constexpr (V_MODE == 0) {
                uint4 vu = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(v_src) + kv_base * 256)[lane];
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 fv = __bfloat1622float2(vp[j]);
                    vf[2*j] = fv.x; vf[2*j+1] = fv.y;
                }
            } else if constexpr (V_MODE == 1) {
                float vsc = __half2float(vs_src[kv_base * 8 + blk32]);
                uint2 vu = reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(v_src) + kv_base * 256)[lane];
                const int8_t* vp = reinterpret_cast<const int8_t*>(&vu);
                #pragma unroll
                for (int j = 0; j < 8; ++j) vf[j] = (float)vp[j] * vsc;
            } else {
                const uint8_t* Vc_p = reinterpret_cast<const uint8_t*>(v_src);
                float vsc = __half2float(vs_src[kv_base * 8 + blk32]);
                uint32_t vw = reinterpret_cast<const uint32_t*>(Vc_p + kv_base * 128)[lane];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint8_t vb = (uint8_t)((vw >> (j * 8)) & 0xFFu);
                    if constexpr (V_MODE == 3) {
                        vf[2*j+0] = e2m1_to_f32(vb & 0xFu) * vsc;
                        vf[2*j+1] = e2m1_to_f32(vb >> 4)   * vsc;
                    } else {
                        vf[2*j+0] = (float)((int)(vb & 0xF) - 8) * vsc;
                        vf[2*j+1] = (float)((int)(vb >> 4)  - 8) * vsc;
                    }
                }
            }
            reinterpret_cast<float4*>(sK[wid] + lane * 8)[0] = make_float4(kf[0], kf[1], kf[2], kf[3]);
            reinterpret_cast<float4*>(sK[wid] + lane * 8)[1] = make_float4(kf[4], kf[5], kf[6], kf[7]);
            reinterpret_cast<float4*>(sV[wid] + lane * 8)[0] = make_float4(vf[0], vf[1], vf[2], vf[3]);
            reinterpret_cast<float4*>(sV[wid] + lane * 8)[1] = make_float4(vf[4], vf[5], vf[6], vf[7]);
        }
        __syncthreads();

        // Phase 2: All 8 warps (8 Q heads) attend to all 8 cached KV tokens across QT queries with exact causal mask!
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int k_pos = s_pos[j];
            if (k_pos < 0) continue;
            float4 k0 = reinterpret_cast<const float4*>(sK[j] + lane * 8)[0];
            float4 k1 = reinterpret_cast<const float4*>(sK[j] + lane * 8)[1];
            float4 v0 = reinterpret_cast<const float4*>(sV[j] + lane * 8)[0];
            float4 v1 = reinterpret_cast<const float4*>(sV[j] + lane * 8)[1];
            #pragma unroll
            for (int q = 0; q < QT; ++q) {
                if (q >= q_cnt) continue;
                if (d_tree_anc_mask != nullptr) {
                    bool vis = (k_pos < tree_base_p) ||
                               (k_pos < tree_base_p + tvt && (((q_mask[q] >> (k_pos - tree_base_p)) & 1u) != 0u));
                    if (!vis) continue;
                } else {
                    if (k_pos > q_pos[q]) continue;
                }
                float dp = fmaf(qf[q][0], k0.x, fmaf(qf[q][1], k0.y, fmaf(qf[q][2], k0.z, fmaf(qf[q][3], k0.w,
                           fmaf(qf[q][4], k1.x, fmaf(qf[q][5], k1.y, fmaf(qf[q][6], k1.z, qf[q][7] * k1.w)))))));
                float score = warp_reduce_sum(dp);

                float m_new = fmaxf(m_run[q], score);
                float alpha = __expf(m_run[q] - m_new);
                float p     = __expf(score - m_new);

                acc[q][0] = fmaf(acc[q][0], alpha, p * v0.x); acc[q][1] = fmaf(acc[q][1], alpha, p * v0.y);
                acc[q][2] = fmaf(acc[q][2], alpha, p * v0.z); acc[q][3] = fmaf(acc[q][3], alpha, p * v0.w);
                acc[q][4] = fmaf(acc[q][4], alpha, p * v1.x); acc[q][5] = fmaf(acc[q][5], alpha, p * v1.y);
                acc[q][6] = fmaf(acc[q][6], alpha, p * v1.z); acc[q][7] = fmaf(acc[q][7], alpha, p * v1.w);
                l_run[q] = fmaf(l_run[q], alpha, p);
                m_run[q] = m_new;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int q = 0; q < QT; ++q) {
        if (q < q_cnt) {
            size_t out_idx = ((size_t)(b0 + q) * 16 + qh) * n_splits + sp;
            float* dst_o = part_O + out_idx * 256 + lane * 8;
            reinterpret_cast<float4*>(dst_o)[0] = make_float4(acc[q][0], acc[q][1], acc[q][2], acc[q][3]);
            reinterpret_cast<float4*>(dst_o)[1] = make_float4(acc[q][4], acc[q][5], acc[q][6], acc[q][7]);
            if (lane == 0) {
                part_m[out_idx] = m_run[q];
                part_l[out_idx] = l_run[q];
            }
        }
    }
}

// Unified QSA Split-KV Attention (Dense <= 2051 OR Sparse Top-512 Groups + <=3 Tail!)
// Works identically across BF16 (0), INT8 (1), and Block-32 INT4 (2) KV!
template<int KV_MODE>
__global__ void __launch_bounds__(256) k_qsa_splitkv_stage1_iq(
    const __nv_bfloat16* __restrict__ Q,       // [B, 16, 256]
    const void* __restrict__ K_cache,
    const void* __restrict__ V_cache,
    const half* __restrict__ K_scales,
    const half* __restrict__ V_scales,
    const int* __restrict__ topk_grp,          // [B, 512] (nullptr -> exact dense 0..valid_len-1!)
    float* __restrict__ part_O,                // [B, 16, n_splits, 256]
    float* __restrict__ part_m,                // [B, 16, n_splits]
    float* __restrict__ part_l,                // [B, 16, n_splits]
    const int* __restrict__ d_base_pos, int base_pos_imm, int n_splits
) {
    int b  = blockIdx.x;
    int qh = blockIdx.y;
    int sp = blockIdx.z;
    int d  = threadIdx.x;
    int kh = qh >> 3;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;

    int valid_len = base_pos + b + 1;
    int tail_start = valid_len & ~3;
    int tail_len   = valid_len - tail_start; // 0..3
    int n_grp_items = (topk_grp != nullptr) ? min(valid_len >> 2, 512) : 0;
    int n_items = (topk_grp != nullptr) ? (n_grp_items * 4 + tail_len) : valid_len;

    int chunk = (n_items + n_splits - 1) / n_splits;
    int i0 = sp * chunk;
    int i1 = min(n_items, i0 + chunk);

    float qv = __bfloat162float(Q[((size_t)b * 16 + qh) * 256 + d]) * 0.0625f;
    float acc_o = 0.0f, m_run = -1e30f, l_run = 0.0f;

    __shared__ float sm[8];
    const int* grp_ptr = (topk_grp != nullptr) ? (topk_grp + (size_t)b * 512) : nullptr;
    int blk32 = d >> 5;

    for (int i = i0; i < i1; ++i) {
        int pos;
        if (grp_ptr != nullptr) {
            if (i < n_grp_items * 4) {
                int g = grp_ptr[i >> 2];
                if (g < 0) continue;
                pos = (g << 2) + (i & 3);
            } else {
                pos = tail_start + (i - n_grp_items * 4);
            }
        } else {
            pos = i;
        }
        if (pos < 0 || pos >= valid_len) continue;
        size_t kv_base = (size_t)pos * 2 + kh;

        float kv, vv;
        if constexpr (KV_MODE == 0) {
            kv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(K_cache)[kv_base * 256 + d]);
            vv = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(V_cache)[kv_base * 256 + d]);
        } else if constexpr (KV_MODE == 1) {
            float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
            float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
            kv = (float)reinterpret_cast<const int8_t*>(K_cache)[kv_base * 256 + d] * ksc;
            vv = (float)reinterpret_cast<const int8_t*>(V_cache)[kv_base * 256 + d] * vsc;
        } else {
            float ksc = __half2float(K_scales[kv_base * 8 + blk32]);
            float vsc = __half2float(V_scales[kv_base * 8 + blk32]);
            uint8_t kb = reinterpret_cast<const uint8_t*>(K_cache)[kv_base * 128 + (d >> 1)];
            uint8_t vb = reinterpret_cast<const uint8_t*>(V_cache)[kv_base * 128 + (d >> 1)];
            if constexpr (KV_MODE == 3) {
                kv = e2m1_to_f32((d & 1) ? (kb >> 4) : (kb & 0xFu)) * ksc;
                vv = e2m1_to_f32((d & 1) ? (vb >> 4) : (vb & 0xFu)) * vsc;
            } else {
                int kq = ((d & 1) ? (kb >> 4) : (kb & 0xF)) - 8;
                int vq = ((d & 1) ? (vb >> 4) : (vb & 0xF)) - 8;
                kv = (float)kq * ksc;
                vv = (float)vq * vsc;
            }
        }

        float dp = warp_reduce_sum(qv * kv);
        if ((d & 31) == 0) sm[d >> 5] = dp;
        __syncthreads();
        if (d < 8) {
            float s = sm[d];
            s += __shfl_xor_sync(0xFFu, s, 4); s += __shfl_xor_sync(0xFFu, s, 2); s += __shfl_xor_sync(0xFFu, s, 1);
            if (d == 0) sm[0] = s;
        }
        __syncthreads();
        float score = sm[0];

        float m_new = fmaxf(m_run, score);
        float alpha = __expf(m_run - m_new);
        float p     = __expf(score - m_new);
        acc_o = fmaf(acc_o, alpha, p * vv);
        l_run = fmaf(l_run, alpha, p);
        m_run = m_new;
    }

    size_t out_idx = ((size_t)b * 16 + qh) * n_splits + sp;
    part_O[out_idx * 256 + d] = acc_o;
    if (d == 0) {
        part_m[out_idx] = m_run;
        part_l[out_idx] = l_run;
    }
}

// Stage-2 Reduce + Output Gate (sigmoid(gate)) + Inline Q8_1 quantization of [B, 4096] -> [B, 128]!
// Grid: (B, 16), Block: (256)
__global__ void __launch_bounds__(256) k_qsa_splitkv_stage2_gate_q8(
    const float* __restrict__ part_O,         // [B, 16, n_splits, 256]
    const float* __restrict__ part_m,         // [B, 16, n_splits]
    const float* __restrict__ part_l,         // [B, 16, n_splits]
    const __nv_bfloat16* __restrict__ gate,   // [B, 16, 256]
    __nv_bfloat16* __restrict__ out_bf16,     // [B, 4096]
    block_q8_1* __restrict__ out_q8,          // [B, 128]
    int n_splits,
    int kv_mode = 0
) {
    int b  = blockIdx.x;
    int qh = blockIdx.y;
    int d  = threadIdx.x; // 0..255
    size_t base = ((size_t)b * 16 + qh) * n_splits;

    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) m_max = fmaxf(m_max, part_m[base + sp]);

    float acc = 0.0f, l_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float lp = part_l[base + sp];
        if (lp > 0.0f) {
            float w = __expf(part_m[base + sp] - m_max);
            acc   = fmaf(part_O[(base + sp) * 256 + d], w, acc);
            l_tot = fmaf(lp, w, l_tot);
        }
    }
    float o_val = (l_tot > 0.0f) ? (acc / l_tot) : 0.0f;
    if (kv_mode == 4 || kv_mode == 5) {
        __shared__ float s_o[256];
        s_o[d] = o_val;
        __syncthreads();
        if (d < 32) {
            float reg[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) reg[i] = s_o[d * 8 + i];
            gemma4::turbo_detail::rotate_warp_inplace<256, true>(reg, d);
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_o[d * 8 + i] = reg[i];
        }
        __syncthreads();
        o_val = s_o[d];
    }
    float gv = sigmoid_f32(__bfloat162float(gate[((size_t)b * 16 + qh) * 256 + d]));
    float val = o_val * gv;
    __nv_bfloat16 vb = __float2bfloat16(val);
    out_bf16[((size_t)b * 16 + qh) * 256 + d] = vb;

    if (out_q8 != nullptr) {
        float v = __bfloat162float(vb);
        float amax = warp_reduce_max(fabsf(v));
        float sc = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + ((size_t)b * 16 + qh) * 8 + (d >> 5);
        dst->qs[d & 31] = (int8_t)q;
        if ((d & 31) == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
    }
}


// Compact accepted branching-tree KV cache entries across all NUM_QSA_LAYERS (10) layers and B_slots slots.
// Supports kv_mode 0=BF16, 1=INT8 (block-32), 2=INT4 (block-32), 3=FP4 E2M1 (block-32);
// paged (contiguous pool or tiered page ptrs) and unpaged single/multi-slot (d_kv_page_table == nullptr).
// Topological order guarantees d_acc_nodes[b * vt + m] >= m, so sequential m = 1..n_acc[b]-1 with
// __syncthreads() between steps never clobbers unread accepted nodes.
// Grid: (B_slots, NUM_QSA_LAYERS), Block: (128)
__global__ void __launch_bounds__(128) k_qsa_kv_tree_compact_batch_iq(
    void* const* __restrict__ k_caches,                   // [NUM_QSA_LAYERS]
    void* const* __restrict__ v_caches,                   // [NUM_QSA_LAYERS]
    half* const* __restrict__ k_scales,                   // [NUM_QSA_LAYERS] (nullable if kv_mode == 0)
    half* const* __restrict__ v_scales,                   // [NUM_QSA_LAYERS] (nullable if kv_mode == 0)
    const int* __restrict__ d_slot_base_pos,              // [B_slots] logical base pos before verify
    const int32_t* __restrict__ d_acc_nodes,              // [B_slots * vt] accepted tree node indices
    const int32_t* __restrict__ d_n_acc,                  // [B_slots] accepted count per slot
    int vt,
    int kv_mode,
    const int* __restrict__ d_kv_page_table = nullptr,    // [max_slots, kv_page_stride] (nullable -> unpaged)
    int kv_page_stride = 0,
    const int* __restrict__ d_batch_slots = nullptr,      // [B_slots] slot index into d_kv_page_table (nullable)
    const int* __restrict__ d_slot_kv_base = nullptr,     // [B_slots] unpaged base token offset (nullable -> 0)
    void* const* const* __restrict__ d_k_page_ptrs_all = nullptr,  // [NUM_QSA_LAYERS] -> [max_pages] (nullable)
    void* const* const* __restrict__ d_v_page_ptrs_all = nullptr,  // [NUM_QSA_LAYERS] -> [max_pages] (nullable)
    half* const* const* __restrict__ d_ks_page_ptrs_all = nullptr, // [NUM_QSA_LAYERS] -> [max_pages] (nullable)
    half* const* const* __restrict__ d_vs_page_ptrs_all = nullptr, // [NUM_QSA_LAYERS] -> [max_pages] (nullable)
    bool keep_l0_k = false
) {
    int b   = blockIdx.x;
    int q   = blockIdx.y; // 0..NUM_QSA_LAYERS-1
    int tid = threadIdx.x; // 0..127

    int na = d_n_acc[b];
    if (na <= 1) return;

    int base_p = d_slot_base_pos[b];
    const int32_t* acc_ptr = d_acc_nodes + (size_t)b * vt;

    void* const* k_pg_ptrs  = (d_k_page_ptrs_all  != nullptr) ? d_k_page_ptrs_all[q]  : nullptr;
    void* const* v_pg_ptrs  = (d_v_page_ptrs_all  != nullptr) ? d_v_page_ptrs_all[q]  : nullptr;
    half* const* ks_pg_ptrs = (d_ks_page_ptrs_all != nullptr) ? d_ks_page_ptrs_all[q] : nullptr;
    half* const* vs_pg_ptrs = (d_vs_page_ptrs_all != nullptr) ? d_vs_page_ptrs_all[q] : nullptr;

    const bool use_page_ptrs = (d_kv_page_table != nullptr && k_pg_ptrs != nullptr && v_pg_ptrs != nullptr);
    void* k_cache = (k_caches != nullptr) ? k_caches[q] : nullptr;
    void* v_cache = (v_caches != nullptr) ? v_caches[q] : nullptr;
    half* k_sc    = (k_scales != nullptr) ? k_scales[q] : nullptr;
    half* v_sc    = (v_scales != nullptr) ? v_scales[q] : nullptr;
    if (!use_page_ptrs && (k_cache == nullptr || v_cache == nullptr)) return;

    const int* pt = nullptr;
    if (d_kv_page_table != nullptr) {
        pt = (d_batch_slots != nullptr)
            ? (d_kv_page_table + (size_t)d_batch_slots[b] * kv_page_stride)
            : (d_kv_page_table + (size_t)b * kv_page_stride);
    }
    int slot_kv_off = (d_slot_kv_base != nullptr) ? d_slot_kv_base[b] : 0;

    // Bytes per token (both KV heads = 2):
    //   kv_mode == 0 (BF16):      2 * 256 * 2B = 1024B = 64 uint4
    //   kv_mode == 1 (INT8):      2 * 256 * 1B =  512B = 32 uint4 (+ 2*8 half = 32B = 2 uint4 scales)
    //   kv_mode == 2/3 (INT4/FP4):2 * 128 * 1B =  256B = 16 uint4 (+ 2*8 half = 32B = 2 uint4 scales)
    const int k_mode = (keep_l0_k && q == 0) ? 0 : kv_mode;
    const int v_mode = kv_mode;
    int kn_u4 = (k_mode == 0) ? 64 : ((k_mode == 1) ? 32 : 16);
    int vn_u4 = (v_mode == 0) ? 64 : ((v_mode == 1) ? 32 : 16);

    for (int m = 1; m < na; ++m) {
        int src = acc_ptr[m];
        if (src <= m) continue;

        int src_log = base_p + src;
        int dst_log = base_p + m;

        const void* src_k = k_cache;
        const void* src_v = v_cache;
        const half* src_ks = k_sc;
        const half* src_vs = v_sc;
        void* dst_k = k_cache;
        void* dst_v = v_cache;
        half* dst_ks = k_sc;
        half* dst_vs = v_sc;
        int src_phys, dst_phys;

        if (pt != nullptr) {
            int spg = pt[src_log >> 8];
            int sin = src_log & 255;
            int dpg = pt[dst_log >> 8];
            int din = dst_log & 255;
            if (use_page_ptrs) {
                src_k = k_pg_ptrs[spg];
                src_v = v_pg_ptrs[spg];
                dst_k = k_pg_ptrs[dpg];
                dst_v = v_pg_ptrs[dpg];
                if (k_mode >= 1 && k_mode <= 3 && ks_pg_ptrs != nullptr) {
                    src_ks = ks_pg_ptrs[spg];
                    dst_ks = ks_pg_ptrs[dpg];
                }
                if (v_mode >= 1 && v_mode <= 3 && vs_pg_ptrs != nullptr) {
                    src_vs = vs_pg_ptrs[spg];
                    dst_vs = vs_pg_ptrs[dpg];
                }
                src_phys = sin;
                dst_phys = din;
            } else {
                src_phys = (spg << 8) | sin;
                dst_phys = (dpg << 8) | din;
            }
        } else {
            src_phys = slot_kv_off + src_log;
            dst_phys = slot_kv_off + dst_log;
        }

        if (k_mode == 4 || k_mode == 5) {
            int kn_u32 = (k_mode == 4) ? 66 : 50;
            if (tid < kn_u32) {
                reinterpret_cast<uint32_t*>(dst_k)[(size_t)dst_phys * kn_u32 + tid] =
                    reinterpret_cast<const uint32_t*>(src_k)[(size_t)src_phys * kn_u32 + tid];
            }
        } else if (tid < kn_u4) {
            reinterpret_cast<uint4*>(dst_k)[(size_t)dst_phys * kn_u4 + tid] =
                reinterpret_cast<const uint4*>(src_k)[(size_t)src_phys * kn_u4 + tid];
        }
        if (v_mode == 4 || v_mode == 5) {
            int vn_u32 = (v_mode == 4) ? 66 : 50;
            if (tid < vn_u32) {
                reinterpret_cast<uint32_t*>(dst_v)[(size_t)dst_phys * vn_u32 + tid] =
                    reinterpret_cast<const uint32_t*>(src_v)[(size_t)src_phys * vn_u32 + tid];
            }
        } else if (tid >= 64 && tid < 64 + vn_u4) {
            int j = tid - 64;
            reinterpret_cast<uint4*>(dst_v)[(size_t)dst_phys * vn_u4 + j] =
                reinterpret_cast<const uint4*>(src_v)[(size_t)src_phys * vn_u4 + j];
        }
        if (k_mode >= 1 && k_mode <= 3 && src_ks != nullptr && dst_ks != nullptr && tid < 2) {
            reinterpret_cast<uint4*>(dst_ks)[(size_t)dst_phys * 2 + tid] =
                reinterpret_cast<const uint4*>(src_ks)[(size_t)src_phys * 2 + tid];
        }
        if (v_mode >= 1 && v_mode <= 3 && src_vs != nullptr && dst_vs != nullptr && tid >= 2 && tid < 4) {
            int j = tid - 2;
            reinterpret_cast<uint4*>(dst_vs)[(size_t)dst_phys * 2 + j] =
                reinterpret_cast<const uint4*>(src_vs)[(size_t)src_phys * 2 + j];
        }
        __syncthreads();
    }
}

} // namespace q4iq
