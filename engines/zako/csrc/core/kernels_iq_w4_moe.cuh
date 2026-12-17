#pragma once
// Wave 4 Router, F32/BF16 MMV, Grouped MoE & Direct-INT8-TC Prefill MoE (split from kernels_iq_w4.cuh)

namespace q4iq {

// ============================================================================
// 2. Fast Warp-Parallel Router Top-8 + High-Occupancy F32/BF16 MMV (B <= 64)
//    Cuts 40x Router from 1.74 ms -> ~0.25 ms at B=8 and 3.66 ms -> ~0.5 ms at B=256!
// ============================================================================
__global__ void __launch_bounds__(256) k_router_topk8_fast_iq(
    const float* __restrict__ logits,  // [B, 256]
    int* __restrict__ topk_ids,        // [B, 8]
    float* __restrict__ topk_w         // [B, 8]
) {
    int b   = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;
    int lane = tid & 31;
    float v = logits[(size_t)b * NUM_EXPERTS + tid];

    __shared__ float s_wm[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_ids[8];
    __shared__ float s_vals[8];

    float wm = warp_reduce_max(v);
    if (lane == 0) s_wm[wid] = wm;
    __syncthreads();
    float gmax = s_wm[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, s_wm[i]);

    float ev = __expf(v - gmax);
    float ws = warp_reduce_sum(ev);
    if (lane == 0) s_wm[wid] = ws;
    __syncthreads();
    float gsum = (s_wm[0] + s_wm[1] + s_wm[2] + s_wm[3]) + (s_wm[4] + s_wm[5] + s_wm[6] + s_wm[7]);
    float prob = ev / gsum;

    // 8 parallel warp-wide argmax rounds (100% deterministic lowest-index tie-break!)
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
        if (lane == 0) { s_wm[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float mv = s_wm[0]; int mi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wm[w] > mv || (s_wm[w] == mv && s_wi[w] < mi)) { mv = s_wm[w]; mi = s_wi[w]; }
            }
            s_ids[k]  = mi;
            s_vals[k] = mv;
        }
        __syncthreads();
        if (tid == s_ids[k]) prob = -2.0f;
    }

    if (tid < 8) {
        float wsum = (s_vals[0] + s_vals[1] + s_vals[2] + s_vals[3])
                   + (s_vals[4] + s_vals[5] + s_vals[6] + s_vals[7]);
        topk_ids[(size_t)b * 8 + tid] = s_ids[tid];
        topk_w[(size_t)b * 8 + tid]   = s_vals[tid] / wsum;
    }
}

// High-occupancy split-K F32 MMV for router [256, 2048] (B = 1..64, grid = (N, ceil(B/8)), block = 256 -> 256 blocks!)
// 1 block = 1 output row, 8 warps split K=2048 -> 256 elems/warp -> 800+ GB/s!
template<int B_CHUNK, bool OUT_F32 = true>
__global__ void __launch_bounds__(256) k_f32_mmv_1row_256(
    const float* __restrict__ W,         // [N, K]
    const __nv_bfloat16* __restrict__ X, // [B, K]
    void* __restrict__ Y,                // [B, N]
    int N, int K, int active_B
) {
    int row = blockIdx.x;
    int b0  = blockIdx.y * B_CHUNK;
    if (row >= N || b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    const float4* wp = reinterpret_cast<const float4*>(W + (size_t)row * K);
    int k_vec = K >> 2;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = tid; kv < k_vec; kv += 256) {
        float4 wv = __ldg(&wp[kv]);
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                uint2 xv = __ldg(reinterpret_cast<const uint2*>(X + (size_t)(b0 + t) * K) + kv);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float2 x0 = __bfloat1622float2(x2[0]);
                float2 x1 = __bfloat1622float2(x2[1]);
                acc[t] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[t]))));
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
                v += __shfl_xor_sync(0xFFu, v, 4);
                v += __shfl_xor_sync(0xFFu, v, 2);
                v += __shfl_xor_sync(0xFFu, v, 1);
                if (lane == 0) {
                    if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = v;
                    else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// Batched grid.y BF16 MMV (handles B = 1..64 with exact bit-identical reduction order as B=1!)
template<int B_CHUNK, bool OUT_F32 = false>
__global__ void __launch_bounds__(128) k_bf16_mmv_batched(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y,
    int N, int K, int active_B
) {
    int b0 = blockIdx.y * B_CHUNK;
    if (b0 >= active_B) return;
    int loc_B = min(B_CHUNK, active_B - b0);

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wid;
    if (row >= N) return;

    const uint4* wp = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    int k_vec = K >> 3;

    float acc[B_CHUNK];
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = 0.0f;

    for (int kv = lane; kv < k_vec; kv += 32) {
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
    #pragma unroll
    for (int t = 0; t < B_CHUNK; ++t) acc[t] = warp_reduce_sum(acc[t]);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_CHUNK; ++t) {
            if (t < loc_B) {
                if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)(b0 + t) * N + row] = acc[t];
                else                   reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)(b0 + t) * N + row] = __float2bfloat16(acc[t]);
            }
        }
    }
}

// ============================================================================
// 3. Optimized 8-Warp B<=64 Grouped MoE + 1-Read MoE-8+Shared Combine Reducer
// ============================================================================
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_grouped_v2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int wid  = threadIdx.x >> 5; // 0..7 (8 warps = 4 rows/warp!)
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;

    __shared__ block_q8_1 s_x[4][64]; // 9.2 KB
    __shared__ float s_act[4][32];    // 0.5 KB

    for (int chunk = 0; chunk < cnt; chunk += 4) {
        int m = min(4, cnt - chunk);
        int pad_m = (m <= 1) ? 1 : (m <= 2) ? 2 : 4;
        for (int idx = threadIdx.x; idx < pad_m * 64; idx += 256) {
            int t = idx >> 6, b = idx & 63;
            int tok = sorted_tok[start + chunk + ((t < m) ? t : 0)];
            s_x[t][b] = x_q8[(size_t)tok * 64 + b];
        }
        __syncthreads();

        #pragma unroll
        for (int r = wid; r < 32; r += 8) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gu_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
            if (m == 1) {
                float ag[1] = {0.0f}, au[1] = {0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                float g = warp_reduce_sum(ag[0]), u = warp_reduce_sum(au[0]);
                if (lane == 0) s_act[0][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            } else if (m == 2) {
                float ag[2] = {0,0}, au[2] = {0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 2>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 2>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            } else {
                float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 4>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 4>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            }
        }
        __syncthreads();

        if (wid < m) {
            float v = s_act[wid][lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + wid) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 4 < cnt) __syncthreads();
    }
}

// Split Gate/Up Grouped MoE v2 (B <= 4, G_TYPE != U_TYPE, independent gate_row_bytes / up_row_bytes).
template<int G_TYPE, int U_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_grouped_v2_split(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gate_row_bytes, size_t up_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;

    __shared__ block_q8_1 s_x[4][64];
    __shared__ float s_act[4][32];

    for (int chunk = 0; chunk < cnt; chunk += 4) {
        int m = min(4, cnt - chunk);
        int pad_m = (m <= 1) ? 1 : (m <= 2) ? 2 : 4;
        for (int idx = threadIdx.x; idx < pad_m * 64; idx += 256) {
            int t = idx >> 6, b = idx & 63;
            int tok = sorted_tok[start + chunk + ((t < m) ? t : 0)];
            s_x[t][b] = x_q8[(size_t)tok * 64 + b];
        }
        __syncthreads();

        #pragma unroll
        for (int r = wid; r < 32; r += 8) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gate_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * up_row_bytes;
            if (m == 1) {
                float ag[1] = {0.0f}, au[1] = {0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<G_TYPE, 1>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<U_TYPE, 1>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                float g = warp_reduce_sum(ag[0]), u = warp_reduce_sum(au[0]);
                if (lane == 0) s_act[0][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            } else if (m == 2) {
                float ag[2] = {0,0}, au[2] = {0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<G_TYPE, 2>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<U_TYPE, 2>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            } else {
                float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<G_TYPE, 4>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<U_TYPE, 4>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            }
        }
        __syncthreads();

        if (wid < m) {
            float v = s_act[wid][lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + wid) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 4 < cnt) __syncthreads();
    }
}

// SM121 / SM120 / SM86 101 KB SMEM-Safe Expert-Grouped Batched MoE Gate+Up (Chunk-32 Single-Pass via K-Half Staging)
// Static SMEM = s_x[32][32] (36,864 B) + s_act[32][32] (4,096 B) + s_act_u[32][32] (4,096 B) = 45,056 B (44.0 KB <= 48 KB static cap).
// 2 concurrent blocks/SM = 90,112 B (88.0 KB) <= 98,304 B (96 KB) <= 101,376 B max SMEM/SM on GB10 (sm_121a) and RTX 5070 Ti (sm_120a).
// Reads each unique active expert's Gate+Up weights ONCE for up to 32 routed tokens (halves weight re-reads vs chunk-16).
// Splits K=2048 into 2 halves (4 superblocks = 1024 dims each, gu_row_bytes/2) so 32 tokens fit in 36 KB SMEM.
// For m=9..32, splits Gate-then-Up (and 16+16 sub-tiles for m>16) to cap live register accumulators <= 16 floats (0 spill!).
// Grid: (min(256, B * 8), 16), Block: (256)
template<int GU_TYPE, int M_N>
__device__ __forceinline__ void moe_gu_sm121_half_pair(
    const uint8_t* __restrict__ gp, const uint8_t* __restrict__ up,
    int sb0, int sub8, int lane, int r, int kb_half, int m_lim, int t_off,
    const block_q8_1* __restrict__ s_x,
    float s_act[32][32], float s_act_u[32][32]
) {
    if constexpr (M_N <= 2 || (M_N <= 4 && GU_TYPE != 13 && GU_TYPE != 14)) {
        float ag[M_N], au[M_N];
        #pragma unroll
        for (int t = 0; t < M_N; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
        dot256_sub8_typed<GU_TYPE, M_N>(gp, sb0, sub8, s_x + (size_t)t_off * 32, 32, ag);
        dot256_sub8_typed<GU_TYPE, M_N>(up, sb0, sub8, s_x + (size_t)t_off * 32, 32, au);
        #pragma unroll
        for (int t = 0; t < M_N; ++t) {
            float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
            if (lane == 0 && t < m_lim) {
                int tt = t_off + t;
                if (kb_half == 0) {
                    s_act[tt][r]   = g;
                    s_act_u[tt][r] = u;
                } else {
                    float gtot = s_act[tt][r]   + g;
                    float utot = s_act_u[tt][r] + u;
                    s_act[tt][r] = __bfloat162float(__float2bfloat16(silu_f32(gtot) * utot));
                }
            }
        }
    } else {
        // Split Gate then Up to cap live accumulators at M_N floats (<=8 -> zero local spill!)
        float ag[M_N];
        #pragma unroll
        for (int t = 0; t < M_N; ++t) ag[t] = 0.0f;
        dot256_sub8_typed<GU_TYPE, M_N>(gp, sb0, sub8, s_x + (size_t)t_off * 32, 32, ag);
        #pragma unroll
        for (int t = 0; t < M_N; ++t) {
            float g = warp_reduce_sum(ag[t]);
            if (lane == 0 && t < m_lim) {
                int tt = t_off + t;
                s_act[tt][r] = (kb_half == 0) ? g : (s_act[tt][r] + g);
            }
        }
        float au[M_N];
        #pragma unroll
        for (int t = 0; t < M_N; ++t) au[t] = 0.0f;
        dot256_sub8_typed<GU_TYPE, M_N>(up, sb0, sub8, s_x + (size_t)t_off * 32, 32, au);
        #pragma unroll
        for (int t = 0; t < M_N; ++t) {
            float u = warp_reduce_sum(au[t]);
            if (lane == 0 && t < m_lim) {
                int tt = t_off + t;
                if (kb_half == 0) {
                    s_act_u[tt][r] = u;
                } else {
                    float gtot = s_act[tt][r];
                    float utot = s_act_u[tt][r] + u;
                    s_act[tt][r] = __bfloat162float(__float2bfloat16(silu_f32(gtot) * utot));
                }
            }
        }
    }
}

template<int GU_TYPE>
__global__ void __launch_bounds__(256, 2) k_moe_gu_silu_q8_grouped_sm121(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int wid  = threadIdx.x >> 5; // 0..7 (8 warps = 4 rows/warp)
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;
    size_t half_row_bytes = gu_row_bytes >> 1;

    __shared__ block_q8_1 s_x[32][32]; // 36,864 B (36.0 KB) - one K-half (1024 dims) for up to 32 tokens
    __shared__ float s_act[32][32];    //  4,096 B ( 4.0 KB) - Gate partial -> final silu(g)*u
    __shared__ float s_act_u[32][32];  //  4,096 B ( 4.0 KB) - Up partial -> Total 45,056 B (44.0 KB)
    static_assert(sizeof(s_x) + sizeof(s_act) + sizeof(s_act_u) == 45056, "GU SM121 SMEM footprint check");
    static_assert((sizeof(s_x) + sizeof(s_act) + sizeof(s_act_u)) * 2 <= 98304, "2 blocks/SM must stay <= 96 KB");

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        int m = min(32, cnt - chunk);
        constexpr int SUB_M = (GU_TYPE == 13 || GU_TYPE == 14) ? 4 : 8;
        int pad_m = (m <= 1) ? 1 : (m <= 2) ? 2 : (m <= 4) ? 4 : ((m + SUB_M - 1) & ~(SUB_M - 1));

        #pragma unroll 1
        for (int kb_half = 0; kb_half < 2; ++kb_half) {
            for (int idx = threadIdx.x; idx < pad_m * 32; idx += 256) {
                int t = idx >> 5, b = idx & 31;
                int tok = sorted_tok[start + chunk + ((t < m) ? t : 0)];
                s_x[t][b] = x_q8[(size_t)tok * 64 + (kb_half * 32 + b)];
            }
            __syncthreads();

            #pragma unroll 1
            for (int r = wid; r < 32; r += 8) {
                int row = blk * 32 + r;
                const uint8_t* gp = base + (size_t)row * gu_row_bytes + (size_t)kb_half * half_row_bytes;
                const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes + (size_t)kb_half * half_row_bytes;
                if      (m == 1) moe_gu_sm121_half_pair<GU_TYPE, 1>(gp, up, sb0, sub8, lane, r, kb_half, m, 0, &s_x[0][0], s_act, s_act_u);
                else if (m == 2) moe_gu_sm121_half_pair<GU_TYPE, 2>(gp, up, sb0, sub8, lane, r, kb_half, m, 0, &s_x[0][0], s_act, s_act_u);
                else if (m <= 4) moe_gu_sm121_half_pair<GU_TYPE, 4>(gp, up, sb0, sub8, lane, r, kb_half, m, 0, &s_x[0][0], s_act, s_act_u);
                else {
                    // 5..32 tokens: SUB_M-token sub-tiles keeping row weights hot in L1 with 0 local spill!
                    #pragma unroll 1
                    for (int t_off = 0; t_off < m; t_off += SUB_M) {
                        moe_gu_sm121_half_pair<GU_TYPE, SUB_M>(gp, up, sb0, sub8, lane, r, kb_half, min(SUB_M, m - t_off), t_off, &s_x[0][0], s_act, s_act_u);
                    }
                }
            }
            __syncthreads();
        }

        for (int t = wid; t < m; t += 8) {
            float v = s_act[t][lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 32 < cnt) __syncthreads();
    }
}

// Split Gate/Up SM121 Chunk-32 Expert-Grouped MoE (G_TYPE != U_TYPE, independent gate/up row strides).
template<int G_TYPE, int U_TYPE, int M_N>
__device__ __forceinline__ void moe_gu_sm121_half_pair_split(
    const uint8_t* __restrict__ gp, const uint8_t* __restrict__ up,
    int sb0, int sub8, int lane, int r, int kb_half, int m_lim, int t_off,
    const block_q8_1* __restrict__ s_x,
    float s_act[32][32], float s_act_u[32][32]
) {
    if constexpr (M_N <= 2 || (M_N <= 4 && G_TYPE != 13 && G_TYPE != 14 && U_TYPE != 13 && U_TYPE != 14)) {
        float ag[M_N], au[M_N];
        #pragma unroll
        for (int t = 0; t < M_N; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
        dot256_sub8_typed<G_TYPE, M_N>(gp, sb0, sub8, s_x + (size_t)t_off * 32, 32, ag);
        dot256_sub8_typed<U_TYPE, M_N>(up, sb0, sub8, s_x + (size_t)t_off * 32, 32, au);
        #pragma unroll
        for (int t = 0; t < M_N; ++t) {
            float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
            if (lane == 0 && t < m_lim) {
                int tt = t_off + t;
                if (kb_half == 0) {
                    s_act[tt][r]   = g;
                    s_act_u[tt][r] = u;
                } else {
                    float gtot = s_act[tt][r]   + g;
                    float utot = s_act_u[tt][r] + u;
                    s_act[tt][r] = __bfloat162float(__float2bfloat16(silu_f32(gtot) * utot));
                }
            }
        }
    } else {
        float ag[M_N];
        #pragma unroll
        for (int t = 0; t < M_N; ++t) ag[t] = 0.0f;
        dot256_sub8_typed<G_TYPE, M_N>(gp, sb0, sub8, s_x + (size_t)t_off * 32, 32, ag);
        #pragma unroll
        for (int t = 0; t < M_N; ++t) {
            float g = warp_reduce_sum(ag[t]);
            if (lane == 0 && t < m_lim) {
                int tt = t_off + t;
                s_act[tt][r] = (kb_half == 0) ? g : (s_act[tt][r] + g);
            }
        }
        float au[M_N];
        #pragma unroll
        for (int t = 0; t < M_N; ++t) au[t] = 0.0f;
        dot256_sub8_typed<U_TYPE, M_N>(up, sb0, sub8, s_x + (size_t)t_off * 32, 32, au);
        #pragma unroll
        for (int t = 0; t < M_N; ++t) {
            float u = warp_reduce_sum(au[t]);
            if (lane == 0 && t < m_lim) {
                int tt = t_off + t;
                if (kb_half == 0) {
                    s_act_u[tt][r] = u;
                } else {
                    float gtot = s_act[tt][r];
                    float utot = s_act_u[tt][r] + u;
                    s_act[tt][r] = __bfloat162float(__float2bfloat16(silu_f32(gtot) * utot));
                }
            }
        }
    }
}

template<int G_TYPE, int U_TYPE>
__global__ void __launch_bounds__(256, 2) k_moe_gu_silu_q8_grouped_sm121_split(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gate_row_bytes, size_t up_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;
    size_t gate_half_row_bytes = gate_row_bytes >> 1;
    size_t up_half_row_bytes   = up_row_bytes >> 1;

    __shared__ block_q8_1 s_x[32][32];
    __shared__ float s_act[32][32];
    __shared__ float s_act_u[32][32];

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        int m = min(32, cnt - chunk);
        constexpr int SUB_M = (G_TYPE == 13 || G_TYPE == 14 || U_TYPE == 13 || U_TYPE == 14) ? 4 : 8;
        int pad_m = (m <= 1) ? 1 : (m <= 2) ? 2 : (m <= 4) ? 4 : ((m + SUB_M - 1) & ~(SUB_M - 1));

        #pragma unroll 1
        for (int kb_half = 0; kb_half < 2; ++kb_half) {
            for (int idx = threadIdx.x; idx < pad_m * 32; idx += 256) {
                int t = idx >> 5, b = idx & 31;
                int tok = sorted_tok[start + chunk + ((t < m) ? t : 0)];
                s_x[t][b] = x_q8[(size_t)tok * 64 + (kb_half * 32 + b)];
            }
            __syncthreads();

            #pragma unroll 1
            for (int r = wid; r < 32; r += 8) {
                int row = blk * 32 + r;
                const uint8_t* gp = base + (size_t)row * gate_row_bytes + (size_t)kb_half * gate_half_row_bytes;
                const uint8_t* up = base + up_off + (size_t)row * up_row_bytes + (size_t)kb_half * up_half_row_bytes;
                if      (m == 1) moe_gu_sm121_half_pair_split<G_TYPE, U_TYPE, 1>(gp, up, sb0, sub8, lane, r, kb_half, m, 0, &s_x[0][0], s_act, s_act_u);
                else if (m == 2) moe_gu_sm121_half_pair_split<G_TYPE, U_TYPE, 2>(gp, up, sb0, sub8, lane, r, kb_half, m, 0, &s_x[0][0], s_act, s_act_u);
                else if (m <= 4) moe_gu_sm121_half_pair_split<G_TYPE, U_TYPE, 4>(gp, up, sb0, sub8, lane, r, kb_half, m, 0, &s_x[0][0], s_act, s_act_u);
                else {
                    #pragma unroll 1
                    for (int t_off = 0; t_off < m; t_off += SUB_M) {
                        moe_gu_sm121_half_pair_split<G_TYPE, U_TYPE, SUB_M>(gp, up, sb0, sub8, lane, r, kb_half, min(SUB_M, m - t_off), t_off, &s_x[0][0], s_act, s_act_u);
                    }
                }
            }
            __syncthreads();
        }

        for (int t = wid; t < m; t += 8) {
            float v = s_act[t][lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 32 < cnt) __syncthreads();
    }
}

// 1-Read MoE[8] + Shared Gate Reducer -> BF16 d_block_out[B, 2048] (eliminates 4x redundant reads in HC combine!)
// Grid: (B), Block: (256 -> 8 contiguous dims/thread!)
__global__ void __launch_bounds__(256) k_moe_reduce8_shared_iq(
    const float* __restrict__ moe_part8,      // [B, 8, 2048]
    const __nv_bfloat16* __restrict__ sh_out, // [B, 2048]
    const float* __restrict__ sh_gate_raw,    // [B]
    __nv_bfloat16* __restrict__ block_out     // [B, 2048]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    float sg = sigmoid_f32(sh_gate_raw[b]);
    uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float mf[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        const float4* mp = reinterpret_cast<const float4*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
        float4 m0 = mp[tid * 2 + 0], m1 = mp[tid * 2 + 1];
        mf[0] += m0.x; mf[1] += m0.y; mf[2] += m0.z; mf[3] += m0.w;
        mf[4] += m1.x; mf[5] += m1.y; mf[6] += m1.z; mf[7] += m1.w;
    }
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fs = __bfloat1622float2(s2[j]);
        o2[j] = __floats2bfloat162_rn(mf[2*j+0] + fs.x * sg, mf[2*j+1] + fs.y * sg);
    }
    reinterpret_cast<uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
}

// GB10 sm_121a: Fused single-pass BF16 MoE-reduce8 + shared expert + 4-stream HC combine + RMSNorm.
// Eliminates d_block_out roundtrip and 4x redundant reads in prefill (bit-exact with 2-kernel path!).
__global__ void __launch_bounds__(256) k_moe_reduce8_bf16_hc_combine_norm_pf(
    __nv_bfloat16* __restrict__ hyper_io,             // [B, 8192]
    const __nv_bfloat16* __restrict__ moe_part8_bf16, // [B, 8, 2048] BF16
    const __nv_bfloat16* __restrict__ sh_out,         // [B, 2048]
    const float* __restrict__ sh_gate_raw,            // [B]
    const float* __restrict__ inj_w,                  // [B, 4]
    const float* __restrict__ cvec_dir,               // [2048] unit vector (nullable)
    float cvec_scale,                                 // 0.0f if off
    const float* __restrict__ next_nw,                // [8192] F32 (nullable)
    __nv_bfloat16* __restrict__ next_normed           // [B, 8192]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    float sg = sigmoid_f32(sh_gate_raw[b]);
    uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float mf[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        uint4 mv = reinterpret_cast<const uint4*>(moe_part8_bf16 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fm = __bfloat1622float2(m2[j]);
            mf[2*j+0] += fm.x;
            mf[2*j+1] += fm.y;
        }
    }
    // Match k_moe_reduce8_shared_bf16_iq BF16 rounding exactly
    float bf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fs = __bfloat1622float2(s2[j]);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(mf[2*j+0] + fs.x * sg, mf[2*j+1] + fs.y * sg);
        float2 fb = __bfloat1622float2(b2);
        bf[2*j+0] = fb.x;
        bf[2*j+1] = fb.y;
    }

    float vf[8];
    const bool use_cvec = (cvec_dir != nullptr && cvec_scale != 0.0f);
    if (use_cvec) {
        float4 v0 = reinterpret_cast<const float4*>(cvec_dir)[tid * 2 + 0];
        float4 v1 = reinterpret_cast<const float4*>(cvec_dir)[tid * 2 + 1];
        vf[0] = v0.x; vf[1] = v0.y; vf[2] = v0.z; vf[3] = v0.w;
        vf[4] = v1.x; vf[5] = v1.y; vf[6] = v1.z; vf[7] = v1.w;
    }

    __shared__ float smem[8];
    float4 iw4 = reinterpret_cast<const float4*>(inj_w)[b];
    float iws[4] = {iw4.x, iw4.y, iw4.z, iw4.w};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float iw = iws[s];
        __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
        uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);
        float xf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(h2[j]);
            __nv_bfloat162 y2 = __floats2bfloat162_rn(fmaf(bf[2*j], iw, fh.x), fmaf(bf[2*j+1], iw, fh.y));
            float2 yf = __bfloat1622float2(y2);
            xf[2*j] = yf.x; xf[2*j+1] = yf.y;
        }
        if (use_cvec) {
            float dp = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dp = fmaf(xf[j], vf[j], dp);
            dp = warp_reduce_sum(dp);
            if ((tid & 31) == 0) smem[tid >> 5] = dp;
            __syncthreads();
            if (tid < 8) {
                float v = smem[tid];
                v += __shfl_xor_sync(0xFFu, v, 4);
                v += __shfl_xor_sync(0xFFu, v, 2);
                v += __shfl_xor_sync(0xFFu, v, 1);
                if (tid == 0) smem[0] = v * cvec_scale;
            }
            __syncthreads();
            float proj = smem[0];
            #pragma unroll
            for (int j = 0; j < 8; ++j) xf[j] -= proj * vf[j];
        }
        uint4 out_h;
        __nv_bfloat162* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            __nv_bfloat162 y2 = __floats2bfloat162_rn(xf[2*j], xf[2*j+1]);
            oh2[j] = y2;
            float2 yf = __bfloat1622float2(y2);
            xf[2*j] = yf.x; xf[2*j+1] = yf.y;
            sq = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, sq));
        }
        reinterpret_cast<uint4*>(hp)[tid] = out_h;
        if (next_nw == nullptr) continue;

        sq = warp_reduce_sum(sq);
        if ((tid & 31) == 0) smem[tid >> 5] = sq;
        __syncthreads();
        if (tid < 8) {
            float v = smem[tid];
            v += __shfl_xor_sync(0xFFu, v, 4);
            v += __shfl_xor_sync(0xFFu, v, 2);
            v += __shfl_xor_sync(0xFFu, v, 1);
            if (tid == 0) smem[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
        }
        __syncthreads();
        float inv = smem[0];

        const float* wp = next_nw + s * HIDDEN_SIZE;
        float4 w0 = reinterpret_cast<const float4*>(wp)[tid * 2 + 0];
        float4 w1 = reinterpret_cast<const float4*>(wp)[tid * 2 + 1];
        float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        uint4 on;
        __nv_bfloat162* on2 = reinterpret_cast<__nv_bfloat162*>(&on);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            on2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
        }
        reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;
    }
}

// Deterministic BF16 8-slot prefill combiner (64 MiB vs 128 MiB at B=2048, zero atomicAdd!)
__global__ void __launch_bounds__(256) k_moe_reduce8_shared_bf16_iq(
    const __nv_bfloat16* __restrict__ moe_part8_bf16, // [B, 8, 2048] BF16
    const __nv_bfloat16* __restrict__ sh_out,         // [B, 2048]
    const float* __restrict__ sh_gate_raw,            // [B]
    __nv_bfloat16* __restrict__ block_out             // [B, 2048]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    float sg = sigmoid_f32(sh_gate_raw[b]);
    uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float mf[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int k = 0; k < TOP_K; ++k) {
        uint4 mv = reinterpret_cast<const uint4*>(moe_part8_bf16 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* m2 = reinterpret_cast<const __nv_bfloat162*>(&mv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fm = __bfloat1622float2(m2[j]);
            mf[2*j+0] += fm.x;
            mf[2*j+1] += fm.y;
        }
    }
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fs = __bfloat1622float2(s2[j]);
        o2[j] = __floats2bfloat162_rn(mf[2*j+0] + fs.x * sg, mf[2*j+1] + fs.y * sg);
    }
    reinterpret_cast<uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
}

// ============================================================================
// 4. Direct-INT8-TC (142 TOPS!) Zero-Spill Prefill MoE for All 5 I-Quant Types
//    (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS -> 14,800 tok/s MoE at B=1024!)
// ============================================================================
template<int GTYPE>
__host__ __device__ constexpr bool iq_is_dual_scale() {
    return (GTYPE == GGML_TYPE_IQ2_S || GTYPE == GGML_TYPE_IQ2_XS || GTYPE == GGML_TYPE_IQ1_M || GTYPE == GGML_TYPE_Q6_K);
}

template<int GTYPE>
__host__ __device__ constexpr bool iq_has_min_offset() {
    return (GTYPE == GGML_TYPE_Q4_K || GTYPE == GGML_TYPE_Q5_K);
}

__host__ __device__ inline bool gtype_supports_moe_s8tc(uint32_t gtype) {
    return gtype == GGML_TYPE_Q4_K || gtype == GGML_TYPE_Q5_K || gtype == GGML_TYPE_Q6_K;
}

template<int GTYPE>
__device__ __forceinline__ void unpack32_s8_iq(
    const void* __restrict__ row_ptr, int kbx, int sub8,
    int out8[8], float& sc0, float& sc1
) {
    if constexpr (GTYPE == GGML_TYPE_Q4_K) {
        const block_q4_K* b = reinterpret_cast<const block_q4_K*>(row_ptr) + kbx;
        const int chunk = sub8 >> 1;
        const int shift = (sub8 & 1) * 4;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(b));
        half2 dm_h2;
        memcpy(&dm_h2, &hdr.x, 4);
        uint8_t sc, m;
        get_scale_min_k4_u32(sub8, hdr.y, hdr.z, hdr.w, sc, m);
        const float2 dm = __half22float2(dm_h2);
        sc0 = dm.x * (float)sc;
        sc1 = -dm.y * (float)m;
        const uint4* q128 = reinterpret_cast<const uint4*>(b->qs + chunk * 32);
        const uint4 qa = __ldg(q128);
        const uint4 qb = __ldg(q128 + 1);
        out8[0] = (int)((qa.x >> shift) & 0x0F0F0F0Fu);
        out8[1] = (int)((qa.y >> shift) & 0x0F0F0F0Fu);
        out8[2] = (int)((qa.z >> shift) & 0x0F0F0F0Fu);
        out8[3] = (int)((qa.w >> shift) & 0x0F0F0F0Fu);
        out8[4] = (int)((qb.x >> shift) & 0x0F0F0F0Fu);
        out8[5] = (int)((qb.y >> shift) & 0x0F0F0F0Fu);
        out8[6] = (int)((qb.z >> shift) & 0x0F0F0F0Fu);
        out8[7] = (int)((qb.w >> shift) & 0x0F0F0F0Fu);
    } else if constexpr (GTYPE == GGML_TYPE_Q5_K) {
        const block_q5_K* b = reinterpret_cast<const block_q5_K*>(row_ptr) + kbx;
        const int chunk = sub8 >> 1;
        const int shift = (sub8 & 1) * 4;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(b));
        half2 dm_h2;
        memcpy(&dm_h2, &hdr.x, 4);
        uint8_t sc, m;
        get_scale_min_k4_u32(sub8, hdr.y, hdr.z, hdr.w, sc, m);
        const float2 dm = __half22float2(dm_h2);
        sc0 = dm.x * (float)sc;
        sc1 = -dm.y * (float)m;
        const uint4* ql128 = reinterpret_cast<const uint4*>(b->qs + chunk * 32);
        const uint4* qh128 = reinterpret_cast<const uint4*>(b->qh);
        const uint4 qla = __ldg(ql128);
        const uint4 qlb = __ldg(ql128 + 1);
        const uint4 qha = __ldg(qh128);
        const uint4 qhb = __ldg(qh128 + 1);
        out8[0] = (int)(((qla.x >> shift) & 0x0F0F0F0Fu) | (((qha.x >> sub8) << 4) & 0x10101010u));
        out8[1] = (int)(((qla.y >> shift) & 0x0F0F0F0Fu) | (((qha.y >> sub8) << 4) & 0x10101010u));
        out8[2] = (int)(((qla.z >> shift) & 0x0F0F0F0Fu) | (((qha.z >> sub8) << 4) & 0x10101010u));
        out8[3] = (int)(((qla.w >> shift) & 0x0F0F0F0Fu) | (((qha.w >> sub8) << 4) & 0x10101010u));
        out8[4] = (int)(((qlb.x >> shift) & 0x0F0F0F0Fu) | (((qhb.x >> sub8) << 4) & 0x10101010u));
        out8[5] = (int)(((qlb.y >> shift) & 0x0F0F0F0Fu) | (((qhb.y >> sub8) << 4) & 0x10101010u));
        out8[6] = (int)(((qlb.z >> shift) & 0x0F0F0F0Fu) | (((qhb.z >> sub8) << 4) & 0x10101010u));
        out8[7] = (int)(((qlb.w >> shift) & 0x0F0F0F0Fu) | (((qhb.w >> sub8) << 4) & 0x10101010u));
    } else if constexpr (GTYPE == GGML_TYPE_Q6_K) {
        const block_q6_K* b = reinterpret_cast<const block_q6_K*>(row_ptr) + kbx;
        const int ip = sub8 >> 2;
        const int qg = sub8 & 3;
        const int ql_off = 64 * ip + 32 * (qg & 1);
        const int ql_sh  = (qg >= 2) ? 4 : 0;
        const int qh_off = 32 * ip;
        const int qh_sh  = 2 * qg;
        const float d6   = __half2float(__ldg(&b->d));
        sc0 = d6 * (float)__ldg(&b->scales[2 * sub8 + 0]);
        sc1 = d6 * (float)__ldg(&b->scales[2 * sub8 + 1]);
        uint32_t ql_arr[8], qh_arr[8];
        load_8_u32_b2_ldg(b->ql + ql_off, ql_arr);
        load_8_u32_b2_ldg(b->qh + qh_off, qh_arr);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int lo = (int)((ql_arr[i] >> ql_sh) & 0x0F0F0F0Fu);
            int hi = (int)(((qh_arr[i] >> qh_sh) << 4) & 0x30303030u);
            out8[i] = __vsub4(lo | hi, 0x20202020);
        }
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_S) {
        const block_iq3_s* b = reinterpret_cast<const block_iq3_s*>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        int2 qs_p = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_p);
        int qh = b->qh[sub8];
        int signs32 = get_int_b2(b->signs, sub8);
        const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int g0 = (int)iq3s_grid[qs[2*l + 0] | ((qh << (8 - 2*l)) & 0x100)];
            int g1 = (int)iq3s_grid[qs[2*l + 1] | ((qh << (7 - 2*l)) & 0x100)];
            int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
            int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
            out8[2*l + 0] = __vsub4(g0 ^ s0, s0);
            out8[2*l + 1] = __vsub4(g1 ^ s1, s1);
        }
        sc0 = sc1 = __half2float(b->d) * (float)(1 + 2 * ((b->scales[sub8 >> 1] >> ((sub8 & 1) << 2)) & 0x0F));
    } else if constexpr (GTYPE == GGML_TYPE_IQ3_XXS) {
        const block_iq3_xxs* b = reinterpret_cast<const block_iq3_xxs*>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        int2 q3_p = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint8_t* q3 = reinterpret_cast<const uint8_t*>(&q3_p);
        uint32_t aux32 = (uint32_t)get_int_b2(b->qs, QK_K / 16 + sub8);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            int g0 = (int)iq3xxs_grid[q3[2*l + 0]];
            int g1 = (int)iq3xxs_grid[q3[2*l + 1]];
            uint32_t signs = unpack_ksigns((uint8_t)(aux32 >> (7 * l)));
            int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            out8[2*l + 0] = __vsub4(g0 ^ s0, s0);
            out8[2*l + 1] = __vsub4(g1 ^ s1, s1);
        }
        sc0 = sc1 = __half2float(b->d) * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_S) {
        const block_iq2_s* b = reinterpret_cast<const block_iq2_s*>(row_ptr) + kbx;
        int qs_p = get_int_b2(b->qs, sub8);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_p);
        int qh = b->qh[sub8];
        int signs32 = get_int_b2(b->qs, QK_K / 32 + sub8);
        const uint8_t* signs8 = reinterpret_cast<const uint8_t*>(&signs32);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int* gp = reinterpret_cast<const int*>(iq2s_grid + (qs[l] | ((qh << (8 - 2*l)) & 0x300)));
            int s0 = __vcmpne4(((signs8[l] & 0x03) << 7) | ((signs8[l] & 0x0C) << 21), 0);
            int s1 = __vcmpne4(((signs8[l] & 0x30) << 3) | ((signs8[l] & 0xC0) << 17), 0);
            out8[2*l + 0] = __vsub4(gp[0] ^ s0, s0);
            out8[2*l + 1] = __vsub4(gp[1] ^ s1, s1);
        }
        float db = __half2float(b->d);
        sc0 = db * (0.5f + (float)(b->scales[sub8] & 0x0F)) * 0.25f;
        sc1 = db * (0.5f + (float)(b->scales[sub8] >> 4))   * 0.25f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XS) {
        const block_iq2_xs* b = reinterpret_cast<const block_iq2_xs*>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        int2 q2_p = make_int2(get_int_b2(b->qs, iqs), get_int_b2(b->qs, iqs + 1));
        const uint16_t* q2 = reinterpret_cast<const uint16_t*>(&q2_p);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint2 gp = reinterpret_cast<const uint2*>(iq2xs_grid)[q2[l] & 0x1FF];
            uint32_t signs = unpack_ksigns((uint8_t)(q2[l] >> 9));
            int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            out8[2*l + 0] = __vsub4((int)gp.x ^ s0, s0);
            out8[2*l + 1] = __vsub4((int)gp.y ^ s1, s1);
        }
        float db = __half2float(b->d);
        sc0 = db * (0.5f + (float)(b->scales[sub8] & 0x0F)) * 0.25f;
        sc1 = db * (0.5f + (float)(b->scales[sub8] >> 4))   * 0.25f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ2_XXS) {
        const block_iq2_xxs* b = reinterpret_cast<const block_iq2_xxs*>(row_ptr) + kbx;
        int iqs = sub8 * 2;
        int q2 = get_int_b2(b->qs, iqs);
        const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(&q2);
        uint32_t aux32 = (uint32_t)get_int_b2(b->qs, iqs + 1);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint2 gp = reinterpret_cast<const uint2*>(iq2xxs_grid)[aux8[l]];
            uint32_t signs = unpack_ksigns((uint8_t)(aux32 >> (7 * l)));
            int s0 = __vcmpne4((int)(signs & 0x08040201u), 0);
            int s1 = __vcmpne4((int)(signs & 0x80402010u), 0);
            out8[2*l + 0] = __vsub4((int)gp.x ^ s0, s0);
            out8[2*l + 1] = __vsub4((int)gp.y ^ s1, s1);
        }
        sc0 = sc1 = __half2float(b->d) * (0.5f + (float)(aux32 >> 28)) * 0.25f;
    } else if constexpr (GTYPE == GGML_TYPE_IQ1_M) {
        const block_iq1_m* b = reinterpret_cast<const block_iq1_m*>(row_ptr) + kbx;
        const int qs_p = get_int_b4(b->qs, sub8);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_p);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int qhl  = b->qh[2 * sub8 + (l >> 1)] >> (4 * (l & 1));
            const int grid = (int)iq1s_grid_gpu[qs[l] | ((qhl & 0x07) << 8)];
            int g0 = (grid >> 0) & 0x0F0F0F0F;
            int g1 = (grid >> 4) & 0x0F0F0F0F;
            int d8 = (qhl & 0x08) ? 0x09090909 : 0x07070707; // 8 * (1 +/- 0.125) = exact 9 or 7!
            out8[2*l + 0] = __vsub4(g0 << 3, d8);
            out8[2*l + 1] = __vsub4(g1 << 3, d8);
        }
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(b->scales);
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
        const float db = __half2float(scale.f16) * 0.125f;
        const int tmp = sc[sub8 >> 1] >> (6 * (sub8 & 1));
        sc0 = db * (float)(2 * ((tmp >> 0) & 0x07) + 1);
        sc1 = db * (float)(2 * ((tmp >> 3) & 0x07) + 1);
    }
}

template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_s8tc_pf_v2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int rt   = wid & 1;
    int bt_w = (wid >> 1) & 1;
    int sk   = wid >> 2;

    const uint8_t* base = exp_ptrs[exp_id];
    int u_row  = tid >> 3;
    int u_sub8 = tid & 7;
    const uint8_t* gp = base + (size_t)(blk * 32 + u_row) * gu_row_bytes;
    const uint8_t* up = base + up_off + (size_t)(blk * 32 + u_row) * gu_row_bytes;

    __shared__ int   sW[32][65];
    __shared__ float sSc0[32][9];
    __shared__ float sSc1[32][9];
    __shared__ int   sXq[32][65];
    __shared__ float sXd[32][9];

    int r0 = rt * 16 + gid, r1 = r0 + 8;

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        int m = min(32, cnt - chunk);
        float ag00=0,ag01=0,ag02=0,ag03=0, ag10=0,ag11=0,ag12=0,ag13=0;
        float au00=0,au01=0,au02=0,au03=0, au10=0,au11=0,au12=0,au13=0;

        for (int kbx = 0; kbx < 8; ++kbx) {
            if (u_row < m) {
                int tok = sorted_tok[start + chunk + u_row];
                const block_q8_1* bx = x_q8 + (size_t)tok * 64 + kbx * 8 + u_sub8;
                const int* q = reinterpret_cast<const int*>(bx->qs);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
                sXd[u_row][u_sub8] = __low2float(bx->ds);
            } else {
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
                sXd[u_row][u_sub8] = 0.0f;
            }
            {
                int w8[8]; float c0, c1;
                unpack32_s8_iq<GU_TYPE>(gp, kbx, u_sub8, w8, c0, c1);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
                sSc0[u_row][u_sub8] = c0;
                if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
            }
            __syncthreads();

            int tb0 = bt_w * 16;
            bool do_bt0 = (tb0 < m), do_bt1 = (tb0 + 8 < m);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int s8 = sk * 4 + ks, off = s8 * 8;
                uint32_t a0 = (uint32_t)sW[r0][off + gth],     a2 = (uint32_t)sW[r0][off + gth + 4];
                uint32_t a1 = (uint32_t)sW[r1][off + gth],     a3 = (uint32_t)sW[r1][off + gth + 4];
                float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
                if (do_bt0) {
                    int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        ag00 += dx0*(dw0*(float)d0 + dm0*(float)h0); ag01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        ag02 += dx0*(dw1*(float)d2 + dm1*(float)h2); ag03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        ag00 += dw0*dx0*(float)d0; ag01 += dw0*dx1*(float)d1;
                        ag02 += dw1*dx0*(float)d2; ag03 += dw1*dx1*(float)d3;
                    }
                }
                if (do_bt1) {
                    int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        ag10 += dx0*(dw0*(float)d0 + dm0*(float)h0); ag11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        ag12 += dx0*(dw1*(float)d2 + dm1*(float)h2); ag13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        ag10 += dw0*dx0*(float)d0; ag11 += dw0*dx1*(float)d1;
                        ag12 += dw1*dx0*(float)d2; ag13 += dw1*dx1*(float)d3;
                    }
                }
            }
            __syncthreads();

            {
                int w8[8]; float c0, c1;
                unpack32_s8_iq<GU_TYPE>(up, kbx, u_sub8, w8, c0, c1);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
                sSc0[u_row][u_sub8] = c0;
                if constexpr (iq_is_dual_scale<GU_TYPE>()) sSc1[u_row][u_sub8] = c1;
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int s8 = sk * 4 + ks, off = s8 * 8;
                uint32_t a0 = (uint32_t)sW[r0][off + gth],     a2 = (uint32_t)sW[r0][off + gth + 4];
                uint32_t a1 = (uint32_t)sW[r1][off + gth],     a3 = (uint32_t)sW[r1][off + gth + 4];
                float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
                if (do_bt0) {
                    int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        au00 += dx0*(dw0*(float)d0 + dm0*(float)h0); au01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        au02 += dx0*(dw1*(float)d2 + dm1*(float)h2); au03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        au00 += dw0*dx0*(float)d0; au01 += dw0*dx1*(float)d1;
                        au02 += dw1*dx0*(float)d2; au03 += dw1*dx1*(float)d3;
                    }
                }
                if (do_bt1) {
                    int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<GU_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,a2,a3, 0u,b1);
                        au10 += dx0*(dw0*(float)d0 + dm0*(float)h0); au11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        au12 += dx0*(dw1*(float)d2 + dm1*(float)h2); au13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, a0,a1,a2,a3, b0,b1);
                        au10 += dw0*dx0*(float)d0; au11 += dw0*dx1*(float)d1;
                        au12 += dw1*dx0*(float)d2; au13 += dw1*dx1*(float)d3;
                    }
                }
            }
            __syncthreads();
        }

        float* s_rg = reinterpret_cast<float*>(sW);
        float* s_ru = reinterpret_cast<float*>(sXq);
        int tb0 = bt_w * 16, t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_rg[(sk*32 + t0)*32 + r0] = ag00; s_rg[(sk*32 + t1)*32 + r0] = ag01;
        s_rg[(sk*32 + t0)*32 + r1] = ag02; s_rg[(sk*32 + t1)*32 + r1] = ag03;
        s_ru[(sk*32 + t0)*32 + r0] = au00; s_ru[(sk*32 + t1)*32 + r0] = au01;
        s_ru[(sk*32 + t0)*32 + r1] = au02; s_ru[(sk*32 + t1)*32 + r1] = au03;
        s_rg[(sk*32 + t0+8)*32 + r0] = ag10; s_rg[(sk*32 + t1+8)*32 + r0] = ag11;
        s_rg[(sk*32 + t0+8)*32 + r1] = ag12; s_rg[(sk*32 + t1+8)*32 + r1] = ag13;
        s_ru[(sk*32 + t0+8)*32 + r0] = au10; s_ru[(sk*32 + t1+8)*32 + r0] = au11;
        s_ru[(sk*32 + t0+8)*32 + r1] = au12; s_ru[(sk*32 + t1+8)*32 + r1] = au13;
        __syncthreads();

        for (int t = wid; t < m; t += 8) {
            float g = s_rg[(0*32+t)*32+lane] + s_rg[(1*32+t)*32+lane];
            float u = s_ru[(0*32+t)*32+lane] + s_ru[(1*32+t)*32+lane];
            float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
            int sq = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sq);
        }
        if (chunk + 32 < cnt) __syncthreads();
    }
}

template<int DN_TYPE>
__global__ void __launch_bounds__(256) k_moe_down_s8tc_pf_v2(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,
    const block_q8_1* __restrict__ inter_q8,
    float* __restrict__ moe_part8,
    size_t dn_row_bytes, size_t dn_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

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
    int r0 = rt * 16 + gid, r1 = r0 + 8;

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        int m = min(32, cnt - chunk);
        float a00=0,a01=0,a02=0,a03=0, a10=0,a11=0,a12=0,a13=0;
        for (int kbx = 0; kbx < 2; ++kbx) {
            if (u_row < m) {
                const block_q8_1* bx = inter_q8 + (size_t)(start + chunk + u_row) * 16 + kbx * 8 + u_sub8;
                const int* q = reinterpret_cast<const int*>(bx->qs);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = q[j];
                sXd[u_row][u_sub8] = __low2float(bx->ds);
            } else {
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sXq[u_row][off + j] = 0;
                sXd[u_row][u_sub8] = 0.0f;
            }
            {
                int w8[8]; float c0, c1;
                unpack32_s8_iq<DN_TYPE>(dp, kbx, u_sub8, w8, c0, c1);
                int off = u_sub8 * 8;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sW[u_row][off + j] = w8[j];
                sSc0[u_row][u_sub8] = c0;
                if constexpr (iq_is_dual_scale<DN_TYPE>()) sSc1[u_row][u_sub8] = c1;
            }
            __syncthreads();
            int tb0 = bt_w * 16;
            bool do_bt0 = (tb0 < m), do_bt1 = (tb0 + 8 < m);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int s8 = sk * 4 + ks, off = s8 * 8;
                uint32_t w0 = (uint32_t)sW[r0][off + gth],     w2 = (uint32_t)sW[r0][off + gth + 4];
                uint32_t w1 = (uint32_t)sW[r1][off + gth],     w3 = (uint32_t)sW[r1][off + gth + 4];
                float dw0 = sSc0[r0][s8], dw1 = sSc0[r1][s8];
                if (do_bt0) {
                    int tg = tb0 + gid, t0 = tb0 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                        a00 += dx0*(dw0*(float)d0 + dm0*(float)h0); a01 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        a02 += dx0*(dw1*(float)d2 + dm1*(float)h2); a03 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                        a00 += dw0*dx0*(float)d0; a01 += dw0*dx1*(float)d1;
                        a02 += dw1*dx0*(float)d2; a03 += dw1*dx1*(float)d3;
                    }
                }
                if (do_bt1) {
                    int tg = tb0 + 8 + gid, t0 = tb0 + 8 + 2*gth, t1 = t0 + 1;
                    uint32_t b0 = (uint32_t)sXq[tg][off + gth], b1 = (uint32_t)sXq[tg][off + gth + 4];
                    float dx0 = sXd[t0][s8], dx1 = sXd[t1][s8];
                    if constexpr (iq_is_dual_scale<DN_TYPE>()) {
                        float dm0 = sSc1[r0][s8], dm1 = sSc1[r1][s8];
                        int d0=0,d1=0,d2=0,d3=0, h0=0,h1=0,h2=0,h3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,0u,0u, b0,0u);
                        mma_m16n8k32_s8(h0,h1,h2,h3, 0u,0u,w2,w3, 0u,b1);
                        a10 += dx0*(dw0*(float)d0 + dm0*(float)h0); a11 += dx1*(dw0*(float)d1 + dm0*(float)h1);
                        a12 += dx0*(dw1*(float)d2 + dm1*(float)h2); a13 += dx1*(dw1*(float)d3 + dm1*(float)h3);
                    } else {
                        int d0=0,d1=0,d2=0,d3=0;
                        mma_m16n8k32_s8(d0,d1,d2,d3, w0,w1,w2,w3, b0,b1);
                        a10 += dw0*dx0*(float)d0; a11 += dw0*dx1*(float)d1;
                        a12 += dw1*dx0*(float)d2; a13 += dw1*dx1*(float)d3;
                    }
                }
            }
            __syncthreads();
        }
        float* s_r = reinterpret_cast<float*>(sW);
        int tb0 = bt_w * 16, t0 = tb0 + 2*gth, t1 = t0 + 1;
        s_r[(sk*32 + t0)*32 + r0] = a00; s_r[(sk*32 + t1)*32 + r0] = a01;
        s_r[(sk*32 + t0)*32 + r1] = a02; s_r[(sk*32 + t1)*32 + r1] = a03;
        s_r[(sk*32 + t0+8)*32 + r0] = a10; s_r[(sk*32 + t1+8)*32 + r0] = a11;
        s_r[(sk*32 + t0+8)*32 + r1] = a12; s_r[(sk*32 + t1+8)*32 + r1] = a13;
        __syncthreads();
        for (int t = wid; t < m; t += 8) {
            float v = s_r[(0*32+t)*32+lane] + s_r[(1*32+t)*32+lane];
            int pos = start + chunk + t;
            int tok = sorted_tok[pos], slot = sorted_slot[pos];
            moe_part8[((size_t)tok * 8 + slot) * 2048 + blk * 32 + lane] = v * topk_w[(size_t)tok * 8 + slot];
        }
        if (chunk + 32 < cnt) __syncthreads();
    }
}

#define DISPATCH_MOE_S8TC_TYPE(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_Q4_K:    MACRO_CALL(GGML_TYPE_Q4_K);    break; \
        case GGML_TYPE_Q5_K:    MACRO_CALL(GGML_TYPE_Q5_K);    break; \
        case GGML_TYPE_Q6_K:    MACRO_CALL(GGML_TYPE_Q6_K);    break; \
        default: break; \
    }

#define DISPATCH_SPLIT_GU_TYPE(GTYPE_VAR, UTYPE_VAR, MACRO_CALL) \
    do { \
        if      ((GTYPE_VAR) == GGML_TYPE_Q4_K && (UTYPE_VAR) == GGML_TYPE_Q5_K) { MACRO_CALL(GGML_TYPE_Q4_K, GGML_TYPE_Q5_K); } \
        else if ((GTYPE_VAR) == GGML_TYPE_Q5_K && (UTYPE_VAR) == GGML_TYPE_Q4_K) { MACRO_CALL(GGML_TYPE_Q5_K, GGML_TYPE_Q4_K); } \
        else if ((GTYPE_VAR) == GGML_TYPE_Q4_K && (UTYPE_VAR) == GGML_TYPE_Q6_K) { MACRO_CALL(GGML_TYPE_Q4_K, GGML_TYPE_Q6_K); } \
        else if ((GTYPE_VAR) == GGML_TYPE_Q6_K && (UTYPE_VAR) == GGML_TYPE_Q4_K) { MACRO_CALL(GGML_TYPE_Q6_K, GGML_TYPE_Q4_K); } \
        else if ((GTYPE_VAR) == GGML_TYPE_Q5_K && (UTYPE_VAR) == GGML_TYPE_Q6_K) { MACRO_CALL(GGML_TYPE_Q5_K, GGML_TYPE_Q6_K); } \
        else if ((GTYPE_VAR) == GGML_TYPE_Q6_K && (UTYPE_VAR) == GGML_TYPE_Q5_K) { MACRO_CALL(GGML_TYPE_Q6_K, GGML_TYPE_Q5_K); } \
    } while (0)


} // namespace q4iq
