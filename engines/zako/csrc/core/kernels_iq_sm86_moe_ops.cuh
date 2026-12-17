#pragma once
// sm_86/sm_89/sm_120 Unified Hot/Cold UVA MoE & Core Qwen4 Ops (split from kernels_iq_sm86.cuh)

namespace q4iq {

// ============================================================================
// 4. Unified Hot/Cold UVA Pointer-Array MoE Kernels (exp_ptrs[256])
//    Every expert e has a 64-bit pointer exp_ptrs[e] -> VRAM (3090/4090/16GB/hot-4070)
//    OR zero-copy UVA pinned host RAM (cold tail on 12GB RTX 4070)!
//    Layout inside each expert blob:
//      gate: [512, 2048] at offset 0         (row_bytes = gu_row_bytes)
//      up  : [512, 2048] at offset up_off    (row_bytes = gu_row_bytes)
//      down: [2048, 512] at offset dn_off    (row_bytes = dn_row_bytes)
// ============================================================================

// Router Top-8 Softmax (exact Qwen4: softmax(logits) -> top-8 -> renorm!)
// Grid: (B), Block: (256)
__global__ void __launch_bounds__(256) k_router_topk8_iq(
    const float* __restrict__ logits,  // [B, 256]
    int* __restrict__ topk_ids,        // [B, 8]
    float* __restrict__ topk_w         // [B, 8]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    float v = logits[(size_t)b * NUM_EXPERTS + tid];

    // Block-wide max via warp reduce + SMEM[8]
    __shared__ float s_val[256];
    __shared__ float s_max[8];
    float wm = warp_reduce_max(v);
    if ((tid & 31) == 0) s_max[tid >> 5] = wm;
    __syncthreads();
    float gmax = s_max[0];
    #pragma unroll
    for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, s_max[i]);

    float ev = __expf(v - gmax);
    float ws = warp_reduce_sum(ev);
    if ((tid & 31) == 0) s_max[tid >> 5] = ws;
    __syncthreads();
    float gsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) gsum += s_max[i];
    float prob = ev / gsum;
    s_val[tid] = prob;
    __syncthreads();

    // Deterministic Top-8 selection in 1 warp (matches qwen4_fast tie-breaking!)
    if (tid == 0) {
        int ids[8];
        float vals[8];
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int e = 0; e < 256; ++e) {
                float p = s_val[e];
                if (p > best_v) { best_v = p; best_i = e; }
            }
            ids[k] = best_i;
            vals[k] = best_v;
            wsum += best_v;
            s_val[best_i] = -2.0f;
        }
        float inv = 1.0f / wsum;
        for (int k = 0; k < 8; ++k) {
            topk_ids[(size_t)b * 8 + k] = ids[k];
            topk_w[(size_t)b * 8 + k]   = vals[k] * inv;
        }
    }
}

// Fast T=1 MoE Gate+Up -> SiLU -> inline Q8_1 quantization of [8, 512] -> [8, 16] block_q8_1!
// Wave 2: 256 threads (8 warps = 4 rows/warp!) + SMEM x_q8[64] (2.3 KB -> full occupancy on 82 SMs!)
// Grid: (8 /*top_k*/, 16 /*512/32*/), Block: (256)
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_t1(
    const uint8_t* const* __restrict__ exp_ptrs, // [256] device/UVA pointers!
    const int* __restrict__ topk_ids,            // [8]
    const block_q8_1* __restrict__ x_q8,         // [64] (2048/32)
    block_q8_1* __restrict__ inter_q8,           // [8, 16] (512/32)
    size_t gu_row_bytes, size_t up_off
) {
    int k   = blockIdx.x;       // 0..7
    int blk = blockIdx.y;       // 0..15 (each blk = 32 output rows = 1 block_q8_1!)
    int wid = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int exp_id = topk_ids[k];
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;

    int sub8 = lane & 7;
    int sb0  = lane >> 3;       // 0..3

    __shared__ block_q8_1 s_x[64];
    __shared__ float s_act[32];
    if (threadIdx.x < 64) s_x[threadIdx.x] = x_q8[threadIdx.x];
    __syncthreads();

    #pragma unroll
    for (int r = wid; r < 32; r += 8) {
        int row = blk * 32 + r;
        const uint8_t* gp = base + (size_t)row * gu_row_bytes;
        const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
        float ag[1] = {0.0f}, au[1] = {0.0f};
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            if constexpr (GU_TYPE == GGML_TYPE_Q5_K) {
                dot256_sub8_q5_K_gu_b1(gp, up, kbx, sub8, s_x, ag[0], au[0]);
            } else {
                dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, s_x, 64, ag);
                dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, s_x, 64, au);
            }
        }
        float g = warp_reduce_sum(ag[0]);
        float u = warp_reduce_sum(au[0]);
        if (lane == 0) {
            s_act[r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
        }
    }
    __syncthreads();

    if (wid == 0) {
        float v = s_act[lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = inter_q8 + k * 16 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// Split Gate/Up T=1 MoE kernel (G_TYPE != U_TYPE, independent gate_row_bytes / up_row_bytes).
// Fused k_moe_gu_silu_q8_t1 remains untouched for the 38/40 same-type layers (zero regression).
template<int G_TYPE, int U_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_t1_split(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ topk_ids,
    const block_q8_1* __restrict__ x_q8,
    block_q8_1* __restrict__ inter_q8,
    size_t gate_row_bytes, size_t up_row_bytes, size_t up_off
) {
    int k   = blockIdx.x;
    int blk = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int exp_id = topk_ids[k];
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;

    int sub8 = lane & 7;
    int sb0  = lane >> 3;

    __shared__ block_q8_1 s_x[64];
    __shared__ float s_act[32];
    if (threadIdx.x < 64) s_x[threadIdx.x] = x_q8[threadIdx.x];
    __syncthreads();

    #pragma unroll
    for (int r = wid; r < 32; r += 8) {
        int row = blk * 32 + r;
        const uint8_t* gp = base + (size_t)row * gate_row_bytes;
        const uint8_t* up = base + up_off + (size_t)row * up_row_bytes;
        float ag[1] = {0.0f}, au[1] = {0.0f};
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_typed<G_TYPE, 1>(gp, kbx, sub8, s_x, 64, ag);
            dot256_sub8_typed<U_TYPE, 1>(up, kbx, sub8, s_x, 64, au);
        }
        float g = warp_reduce_sum(ag[0]);
        float u = warp_reduce_sum(au[0]);
        if (lane == 0) {
            s_act[r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
        }
    }
    __syncthreads();

    if (wid == 0) {
        float v = s_act[lane];
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = inter_q8 + k * 16 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// Fast T=1 MoE Down: writes deterministically to moe_part8[0, k, row] (ZERO atomics!)
// K=512 (2 super-blocks) -> 16 lanes per row -> 8 rows per 128-thread block!
// Grid: (8 /*top_k*/, 256 /*2048/8*/), Block: (128)
template<int DN_TYPE>
__global__ void __launch_bounds__(128) k_moe_down_t1(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ topk_ids,            // [8]
    const float* __restrict__ topk_w,            // [8]
    const block_q8_1* __restrict__ inter_q8,     // [8, 16]
    float* __restrict__ moe_part8,               // [1, 8, 2048]
    size_t dn_row_bytes, size_t dn_off
) {
    int k = blockIdx.x;
    int local_row = threadIdx.x >> 4; // 0..7 (16 lanes per row)
    int lane = threadIdx.x & 15;      // 0..15
    int row = blockIdx.y * 8 + local_row;
    if (row >= HIDDEN_SIZE) return;

    int exp_id = topk_ids[k];
    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;
    const uint8_t* dp = base + dn_off + (size_t)row * dn_row_bytes;
    int sub8 = lane & 7;
    int kbx  = lane >> 3; // 0 or 1

    float acc[1] = {0.0f};
    dot256_sub8_typed<DN_TYPE, 1>(dp, kbx, sub8, inter_q8 + k * 16, 16, acc);
    float s = acc[0];
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);

    if (lane == 0) {
        moe_part8[(size_t)k * HIDDEN_SIZE + row] = s * topk_w[k];
    }
}

// Grouped Multi-Token MoE (T = 2..512): groups (tok, slot) by expert_id for up to 8x weight reuse!
// Single-block bucket sort (< 5 us for B <= 512)
__global__ void __launch_bounds__(256) k_moe_group_tokens(
    const int* __restrict__ topk_ids, // [B, 8]
    int B,
    int* __restrict__ exp_counts,     // [256]
    int* __restrict__ exp_offsets,    // [257]
    int* __restrict__ active_exps,    // [256]
    int* __restrict__ n_active_out,   // [1]
    int* __restrict__ sorted_tok,     // [B * 8]
    int* __restrict__ sorted_slot     // [B * 8]
) {
    int tid = threadIdx.x; // 0..255 (1 thread per expert!)
    __shared__ int s_cnt[256];
    __shared__ int s_off[257];
    s_cnt[tid] = 0;
    __syncthreads();

    int total = B * TOP_K;
    for (int i = tid; i < total; i += 256) {
        atomicAdd(&s_cnt[topk_ids[i]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cur = 0, n_act = 0;
        for (int e = 0; e < 256; ++e) {
            s_off[e] = cur;
            int c = s_cnt[e];
            exp_counts[e] = c;
            exp_offsets[e] = cur;
            if (c > 0) active_exps[n_act++] = e;
            cur += c;
            s_cnt[e] = 0; // reuse as write cursor
        }
        s_off[256] = cur;
        exp_offsets[256] = cur;
        n_active_out[0] = n_act;
    }
    __syncthreads();

    for (int i = tid; i < total; i += 256) {
        int e = topk_ids[i];
        int pos = s_off[e] + atomicAdd(&s_cnt[e], 1);
        sorted_tok[pos]  = i >> 3;
        sorted_slot[pos] = i & 7;
    }
}

// Grouped Multi-Token MoE Gate+Up -> SiLU -> Q8_1 (processes up to 8 tokens per expert in 1 weight load!)
// Grid: (256 /*max active experts*/, 16 /*512/32*/), Block: (128)
// Note: fixed grid (256, 16) makes this 100% CUDA-Graph safe (unused blocks exit in 1 cycle)!
template<int GU_TYPE>
__global__ void __launch_bounds__(128) k_moe_gu_silu_q8_grouped(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,   // [256]
    const int* __restrict__ n_active_ptr,  // [1]
    const int* __restrict__ exp_offsets,   // [257]
    const int* __restrict__ sorted_tok,    // [B * 8]
    const block_q8_1* __restrict__ x_q8,   // [B, 64]
    block_q8_1* __restrict__ inter_q8,     // [B * 8, 16] (indexed by sorted position `pos`!)
    size_t gu_row_bytes, size_t up_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int blk  = blockIdx.y; // 0..15 (32 rows)
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];

    // Wave 2: Chunk by 4 tokens -> HALF SMEM (9.2 KB -> 5 blocks/SM = 2.5x occupancy!) + zero-copy m==1 & m==2!
    __shared__ block_q8_1 s_x[4][64];
    __shared__ float s_act[4][32];

    for (int chunk = 0; chunk < cnt; chunk += 4) {
        int m = min(4, cnt - chunk);
        const block_q8_1* x_src;
        if (m == 1) {
            x_src = x_q8 + (size_t)sorted_tok[start + chunk] * 64;
        } else {
            for (int idx = threadIdx.x; idx < m * 64; idx += 128) {
                int t = idx >> 6;
                int b = idx & 63;
                int tok = sorted_tok[start + chunk + t];
                s_x[t][b] = x_q8[(size_t)tok * 64 + b];
            }
            __syncthreads();
            x_src = &s_x[0][0];
        }

        for (int r = wid; r < 32; r += 4) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gu_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
            if (m == 1) {
                float ag[1] = {0.0f}, au[1] = {0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 1>(gp, kbx, sub8, x_src, 64, ag);
                    dot256_sub8_typed<GU_TYPE, 1>(up, kbx, sub8, x_src, 64, au);
                }
                float g = warp_reduce_sum(ag[0]), u = warp_reduce_sum(au[0]);
                if (lane == 0) s_act[0][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
            } else if (m == 2) {
                float ag[2] = {0.0f, 0.0f}, au[2] = {0.0f, 0.0f};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 2>(gp, kbx, sub8, x_src, 64, ag);
                    dot256_sub8_typed<GU_TYPE, 2>(up, kbx, sub8, x_src, 64, au);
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
                    dot256_sub8_typed<GU_TYPE, 4>(gp, kbx, sub8, x_src, 64, ag);
                    dot256_sub8_typed<GU_TYPE, 4>(up, kbx, sub8, x_src, 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float g = warp_reduce_sum(ag[t]), u = warp_reduce_sum(au[t]);
                    if (lane == 0 && t < m) s_act[t][r] = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
                }
            }
        }
        __syncthreads();

        for (int t = wid; t < m; t += 4) {
            float v = s_act[t][lane];
            float amax = warp_reduce_max(fabsf(v));
            float d = amax * (1.0f / 127.0f);
            int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
            q = max(-127, min(127, q));
            int sum_q = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
            block_q8_1* dst = inter_q8 + (size_t)(start + chunk + t) * 16 + blk;
            dst->qs[lane] = (int8_t)q;
            if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
        if (chunk + 4 < cnt) __syncthreads();
    }
}

// Wave 3: High-throughput Prefill MoE Gate+Up (B > 8): 256 threads (8 warps = 4 rows/warp) + chunk-8 weight reuse!
// Grid: (256, 16), Block: (256)
template<int GU_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_pf(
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
    int wid  = threadIdx.x >> 5; // 0..7
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    const uint8_t* base = exp_ptrs[exp_id];

    __shared__ block_q8_1 s_x[8][64]; // 18.4 KB
    __shared__ float s_act[8][32];    //  1.0 KB

    for (int chunk = 0; chunk < cnt; chunk += 8) {
        int m = min(8, cnt - chunk);
        for (int idx = threadIdx.x; idx < m * 64; idx += 256) {
            int t = idx >> 6;
            int b = idx & 63;
            int tok = sorted_tok[start + chunk + t];
            s_x[t][b] = x_q8[(size_t)tok * 64 + b];
        }
        __syncthreads();

        #pragma unroll
        for (int r = wid; r < 32; r += 8) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gu_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * gu_row_bytes;
            if (m <= 4) {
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
            } else {
                float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<GU_TYPE, 8>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<GU_TYPE, 8>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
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
        if (chunk + 8 < cnt) __syncthreads();
    }
}

// Split Gate/Up Prefill MoE fallback (G_TYPE != U_TYPE, independent gate_row_bytes / up_row_bytes).
template<int G_TYPE, int U_TYPE>
__global__ void __launch_bounds__(256) k_moe_gu_silu_q8_pf_split(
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

    __shared__ block_q8_1 s_x[8][64];
    __shared__ float s_act[8][32];

    for (int chunk = 0; chunk < cnt; chunk += 8) {
        int m = min(8, cnt - chunk);
        for (int idx = threadIdx.x; idx < m * 64; idx += 256) {
            int t = idx >> 6;
            int b = idx & 63;
            int tok = sorted_tok[start + chunk + t];
            s_x[t][b] = x_q8[(size_t)tok * 64 + b];
        }
        __syncthreads();

        #pragma unroll
        for (int r = wid; r < 32; r += 8) {
            int row = blk * 32 + r;
            const uint8_t* gp = base + (size_t)row * gate_row_bytes;
            const uint8_t* up = base + up_off + (size_t)row * up_row_bytes;
            if (m <= 4) {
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
            } else {
                float ag[8] = {0,0,0,0,0,0,0,0}, au[8] = {0,0,0,0,0,0,0,0};
                #pragma unroll
                for (int kbx = sb0; kbx < 8; kbx += 4) {
                    dot256_sub8_typed<G_TYPE, 8>(gp, kbx, sub8, &s_x[0][0], 64, ag);
                    dot256_sub8_typed<U_TYPE, 8>(up, kbx, sub8, &s_x[0][0], 64, au);
                }
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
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
        if (chunk + 8 < cnt) __syncthreads();
    }
}

// Grouped Multi-Token MoE Down: writes deterministically to moe_part8[tok, slot, row] (ZERO atomics!)
// Grid: (256, 256 /*2048/8*/), Block: (128 -> 8 rows/block, 16 lanes/row)
template<int DN_TYPE>
__global__ void __launch_bounds__(128) k_moe_down_grouped(
    const uint8_t* const* __restrict__ exp_ptrs,
    const int* __restrict__ active_exps,
    const int* __restrict__ n_active_ptr,
    const int* __restrict__ exp_offsets,
    const int* __restrict__ sorted_tok,
    const int* __restrict__ sorted_slot,
    const float* __restrict__ topk_w,         // [B, 8]
    const block_q8_1* __restrict__ inter_q8,  // [B * 8, 16] (indexed by sorted pos!)
    float* __restrict__ moe_part8,            // [B, 8, 2048]
    size_t dn_row_bytes, size_t dn_off
) {
    int act_idx = blockIdx.x;
    if (act_idx >= n_active_ptr[0]) return;
    int exp_id = active_exps[act_idx];
    int start  = exp_offsets[exp_id];
    int end    = exp_offsets[exp_id + 1];
    int cnt    = end - start;
    if (cnt <= 0) return;

    int local_row = threadIdx.x >> 4; // 0..7
    int lane      = threadIdx.x & 15; // 0..15
    int row       = blockIdx.y * 8 + local_row;
    if (row >= HIDDEN_SIZE) return;

    const uint8_t* dp = exp_ptrs[exp_id] + dn_off + (size_t)row * dn_row_bytes;
    int sub8 = lane & 7;
    int kbx  = lane >> 3;

    for (int chunk = 0; chunk < cnt; chunk += 8) {
        int m = min(8, cnt - chunk);
        const block_q8_1* bx = inter_q8 + (size_t)(start + chunk) * 16;
        if (m == 1) {
            float acc[1] = {0.0f};
            dot256_sub8_typed<DN_TYPE, 1>(dp, kbx, sub8, bx, 16, acc);
            float s = acc[0];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (lane == 0) {
                int pos = start + chunk;
                int tok = sorted_tok[pos], slot = sorted_slot[pos];
                moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
            }
        } else if (m == 2) {
            float acc[2] = {0.0f, 0.0f};
            dot256_sub8_typed<DN_TYPE, 2>(dp, kbx, sub8, bx, 16, acc);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                float s = acc[t];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (lane == 0) {
                    int pos = start + chunk + t;
                    int tok = sorted_tok[pos], slot = sorted_slot[pos];
                    moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
                }
            }
        } else if (m <= 4) {
            float acc[4] = {0,0,0,0};
            dot256_sub8_typed<DN_TYPE, 4>(dp, kbx, sub8, bx, 16, acc);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                float s = acc[t];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (lane == 0 && t < m) {
                    int pos = start + chunk + t;
                    int tok = sorted_tok[pos], slot = sorted_slot[pos];
                    moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
                }
            }
        } else {
            float acc[8] = {0,0,0,0,0,0,0,0};
            dot256_sub8_typed<DN_TYPE, 8>(dp, kbx, sub8, bx, 16, acc);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                float s = acc[t];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (lane == 0 && t < m) {
                    int pos = start + chunk + t;
                    int tok = sorted_tok[pos], slot = sorted_slot[pos];
                    moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row] = s * topk_w[(size_t)tok * TOP_K + slot];
                }
            }
        }
    }
}

template<int DN_TYPE, int RPHW>
__global__ void __launch_bounds__(128, 4) k_moe_down_grouped_mr(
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

    int hw   = threadIdx.x >> 4; // 0..7
    int lane = threadIdx.x & 15; // 0..15
    int row0 = (blockIdx.y * 8 + hw) * RPHW;
    if (row0 >= HIDDEN_SIZE) return;

    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;
    const uint8_t* dp0 = base + dn_off + (size_t)row0 * dn_row_bytes;
    int sub8 = lane & 7;
    int kbx  = lane >> 3;

    for (int chunk = 0; chunk < cnt; chunk += 8) {
        int m = min(8, cnt - chunk);
        const block_q8_1* bx = inter_q8 + (size_t)(start + chunk) * 16;
        if (m == 1) {
            int pos = start + chunk;
            int tok = sorted_tok[pos], slot = sorted_slot[pos];
            float w = topk_w[(size_t)tok * TOP_K + slot];
            float* dst = moe_part8 + ((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row0;
            #pragma unroll
            for (int rr = 0; rr < RPHW; ++rr) {
                float acc[1] = {0.0f};
                dot256_sub8_typed<DN_TYPE, 1>(dp0 + (size_t)rr * dn_row_bytes, kbx, sub8, bx, 16, acc);
                float s = acc[0];
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                if (lane == 0) dst[rr] = s * w;
            }
        } else if (m == 2) {
            #pragma unroll
            for (int rr = 0; rr < RPHW; ++rr) {
                float acc[2] = {0.0f, 0.0f};
                dot256_sub8_typed<DN_TYPE, 2>(dp0 + (size_t)rr * dn_row_bytes, kbx, sub8, bx, 16, acc);
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    float s = acc[t];
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                    if (lane == 0) {
                        int pos = start + chunk + t;
                        int tok = sorted_tok[pos], slot = sorted_slot[pos];
                        moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row0 + rr] =
                            s * topk_w[(size_t)tok * TOP_K + slot];
                    }
                }
            }
        } else if (m <= 4) {
            #pragma unroll
            for (int rr = 0; rr < RPHW; ++rr) {
                float acc[4] = {0,0,0,0};
                dot256_sub8_typed<DN_TYPE, 4>(dp0 + (size_t)rr * dn_row_bytes, kbx, sub8, bx, 16, acc);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    float s = acc[t];
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                    if (lane == 0 && t < m) {
                        int pos = start + chunk + t;
                        int tok = sorted_tok[pos], slot = sorted_slot[pos];
                        moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row0 + rr] =
                            s * topk_w[(size_t)tok * TOP_K + slot];
                    }
                }
            }
        } else {
            #pragma unroll
            for (int rr = 0; rr < RPHW; ++rr) {
                float acc[8] = {0,0,0,0,0,0,0,0};
                dot256_sub8_typed<DN_TYPE, 8>(dp0 + (size_t)rr * dn_row_bytes, kbx, sub8, bx, 16, acc);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    float s = acc[t];
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
                    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
                    if (lane == 0 && t < m) {
                        int pos = start + chunk + t;
                        int tok = sorted_tok[pos], slot = sorted_slot[pos];
                        moe_part8[((size_t)tok * TOP_K + slot) * HIDDEN_SIZE + row0 + rr] =
                            s * topk_w[(size_t)tok * TOP_K + slot];
                    }
                }
            }
        }
    }
}

// SM121 / SM120 / SM86 101 KB SMEM-Safe Expert-Grouped Batched MoE Down (Chunk-32 Single-Pass + SMEM x)
// Static SMEM = s_x[32][16] (18,432 B) + s_tok/s_slot/s_w[32] (384 B) = 18,816 B (18.375 KB <= 48 KB static cap).
// 4 concurrent blocks/SM = 75,264 B (73.5 KB) <= 98,304 B (96 KB) <= 101,376 B max SMEM/SM on GB10 (sm_121a) and RTX 5070 Ti (sm_120a).
// Eliminates 16x redundant global inter_q8 reads per block, OOB tail reads, and weight re-reads up to cnt=32.
// Grid: (min(256, B * 8), HIDDEN_SIZE / (8 * RPHW)), Block: (128 -> 8 half-warps, 16 lanes/row)
template<int DN_TYPE, int RPHW, int M_N>
__device__ __forceinline__ void moe_down_sm121_run_m(
    const uint8_t* __restrict__ dp0, size_t dn_row_bytes,
    int kbx, int sub8, int lane, int row0, int m,
    const block_q8_1* __restrict__ s_x,
    const int* __restrict__ s_tok,
    const int* __restrict__ s_slot,
    const float* __restrict__ s_w,
    float* __restrict__ moe_part8
) {
    #pragma unroll 1
    for (int rr = 0; rr < RPHW; ++rr) {
        float acc[M_N];
        #pragma unroll
        for (int t = 0; t < M_N; ++t) acc[t] = 0.0f;
        dot256_sub8_typed<DN_TYPE, M_N>(dp0 + (size_t)rr * dn_row_bytes, kbx, sub8, s_x, 16, acc);
        #pragma unroll
        for (int t = 0; t < M_N; ++t) {
            float s = acc[t];
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
            if (lane == 0 && t < m) {
                moe_part8[((size_t)s_tok[t] * TOP_K + s_slot[t]) * HIDDEN_SIZE + row0 + rr] = s * s_w[t];
            }
        }
    }
}

template<int DN_TYPE, int RPHW>
__global__ void __launch_bounds__(128, 4) k_moe_down_grouped_sm121(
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

    const uint8_t* base = exp_ptrs[exp_id];
    if (!base) return;

    int hw   = threadIdx.x >> 4; // 0..7
    int lane = threadIdx.x & 15; // 0..15
    int row0 = (blockIdx.y * 8 + hw) * RPHW;
    const uint8_t* dp0 = base + dn_off + (size_t)row0 * dn_row_bytes;
    int sub8 = lane & 7;
    int kbx  = lane >> 3;

    __shared__ block_q8_1 s_x[32][16]; // 18,432 B (18.0 KB)
    __shared__ int        s_tok[32];   //    128 B
    __shared__ int        s_slot[32];  //    128 B
    __shared__ float      s_w[32];     //    128 B -> Total 18,816 B (18.375 KB)
    static_assert(sizeof(s_x) + sizeof(s_tok) + sizeof(s_slot) + sizeof(s_w) == 18816, "DN SM121 SMEM footprint check");
    static_assert((sizeof(s_x) + sizeof(s_tok) + sizeof(s_slot) + sizeof(s_w)) * 4 <= 98304, "4 blocks/SM must stay <= 96 KB");

    for (int chunk = 0; chunk < cnt; chunk += 32) {
        int m = min(32, cnt - chunk);
        int pad_m = (m <= 1) ? 1 : (m <= 2) ? 2 : (m <= 4) ? 4 : ((m + 7) & ~7);
        for (int idx = threadIdx.x; idx < pad_m * 16; idx += 128) {
            int t = idx >> 4, b = idx & 15;
            int src_t = (t < m) ? t : 0;
            s_x[t][b] = inter_q8[(size_t)(start + chunk + src_t) * 16 + b];
        }
        if (threadIdx.x < m) {
            int pos  = start + chunk + threadIdx.x;
            int tok  = sorted_tok[pos];
            int slot = sorted_slot[pos];
            s_tok[threadIdx.x]  = tok;
            s_slot[threadIdx.x] = slot;
            s_w[threadIdx.x]    = topk_w[(size_t)tok * TOP_K + slot];
        }
        __syncthreads();

        if (row0 < HIDDEN_SIZE) {
            if      (m == 1) moe_down_sm121_run_m<DN_TYPE, RPHW, 1>(dp0, dn_row_bytes, kbx, sub8, lane, row0, m, &s_x[0][0], s_tok, s_slot, s_w, moe_part8);
            else if (m == 2) moe_down_sm121_run_m<DN_TYPE, RPHW, 2>(dp0, dn_row_bytes, kbx, sub8, lane, row0, m, &s_x[0][0], s_tok, s_slot, s_w, moe_part8);
            else if (m <= 4) moe_down_sm121_run_m<DN_TYPE, RPHW, 4>(dp0, dn_row_bytes, kbx, sub8, lane, row0, m, &s_x[0][0], s_tok, s_slot, s_w, moe_part8);
            else {
                // 5..32 tokens: 8-token sub-tiles keeping row weights hot in L1 with <=8 accumulators (0 spill!)
                #pragma unroll 1
                for (int t_off = 0; t_off < m; t_off += 8) {
                    moe_down_sm121_run_m<DN_TYPE, RPHW, 8>(dp0, dn_row_bytes, kbx, sub8, lane, row0, min(8, m - t_off),
                        &s_x[t_off][0], s_tok + t_off, s_slot + t_off, s_w + t_off, moe_part8);
                }
            }
        }
        if (chunk + 32 < cnt) __syncthreads();
    }
}

// ============================================================================
// 5. Core Qwen4 Ops (Direct GGUF RMSNorm weights — NO 1.0f+w! + Fused --cvec!)
// ============================================================================

// Embedding lookup from VRAM or zero-copy UVA pinned host RAM + widen to 4 streams [B, 8192]
__global__ void __launch_bounds__(256) k_embed_widen_iq(
    const int64_t* __restrict__ token_ids,     // [B]
    const __nv_bfloat16* __restrict__ embed_w, // [248320, 2048] (VRAM or UVA host RAM)
    __nv_bfloat16* __restrict__ hyper_out      // [B, 8192]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256 threads * 8 BF16 (uint4) = 2048
    int64_t tok = token_ids[b];
    uint4 v = reinterpret_cast<const uint4*>(embed_w + (size_t)tok * HIDDEN_SIZE)[tid];
    uint4* dst = reinterpret_cast<uint4*>(hyper_out + (size_t)b * HC_DIM);
    dst[0 * 256 + tid] = v;
    dst[1 * 256 + tid] = v;
    dst[2 * 256 + tid] = v;
    dst[3 * 256 + tid] = v;
}

// Direct Grouped RMSNorm (F32 gamma [8192]) + optional inline Q8_1 quantization [B, 256]!
// Grid: (B, 4), Block: (256 -> 8 contiguous elems/thread = 2048)
__global__ void __launch_bounds__(256) k_grouped_rmsnorm_2048_iq(
    const __nv_bfloat16* __restrict__ x,      // [B, 8192]
    const float* __restrict__ weight,         // [8192] F32 (GGUF already includes +1!)
    __nv_bfloat16* __restrict__ out,          // [B, 8192]
    block_q8_1* __restrict__ out_q8 = nullptr // optional [B, 256]
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x; // 0..255 -> 8 elems each
    const __nv_bfloat16* xp = x + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    const float* wp = weight + s * HIDDEN_SIZE;

    uint4 xv = reinterpret_cast<const uint4*>(xp)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float4 w0 = reinterpret_cast<const float4*>(wp)[tid * 2 + 0];
    float4 w1 = reinterpret_cast<const float4*>(wp)[tid * 2 + 1];

    float xf[8], sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]);
        xf[2*j] = fx.x; xf[2*j+1] = fx.y;
        sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
    }
    sq = warp_reduce_sum(sq);
    __shared__ float smem[8];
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

    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = ov;

    if (out_q8 != nullptr) {
        // 4 contiguous threads (tid & 3) own 32 elements = 1 block_q8_1!
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0;
        int sub = tid & 3;
        int blk = s * 64 + (tid >> 2);
        block_q8_1* dst = out_q8 + (size_t)b * 256 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q;
            sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// HC Down-Inject post-op: silu(down[b, 0..255] / 4) -> Q8_1 [B, 8], and inj[b, 0..3] = 2*sigmoid(raw/4)
// Grid: (B), Block: (256)
__global__ void __launch_bounds__(256) k_hc_down_silu_q8_inj(
    const float* __restrict__ down_inj,  // [B, in_stride] F32 (rows 0..255 = down, 256..259 = inj)
    __nv_bfloat16* __restrict__ down_bf, // [B, 256] BF16 (used by prefill BF16-TC & BF16 output_hc)
    block_q8_1* __restrict__ down_q8,    // [B, 8] (nullable for B > 64 prefill!)
    float* __restrict__ inj_out,         // [B, 4] (nullable for output_hc)
    int in_stride = 260
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255
    const float* src = down_inj + (size_t)b * in_stride;
    float v = silu_f32(src[tid] * 0.25f);
    __nv_bfloat16 vb = __float2bfloat16(v);
    down_bf[(size_t)b * 256 + tid] = vb;

    if (down_q8 != nullptr) {
        v = __bfloat162float(vb);
        // 1 warp = 32 elements = 1 block_q8_1!
        int lane = tid & 31;
        int blk  = tid >> 5;
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = down_q8 + (size_t)b * 8 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }

    if (tid < 4 && inj_out != nullptr) {
        inj_out[(size_t)b * 4 + tid] = 2.0f * sigmoid_f32(src[256 + tid] * 0.25f);
    }
}

// HC Mix Finalize + inline Q8_1 quantization of mixed_out [B, 2048] -> [B, 64]
// Grid: (B), Block: (256 -> 8 contiguous dims/thread)
__global__ void __launch_bounds__(256) k_hc_mix_finalize_q8(
    const __nv_bfloat16* __restrict__ normed, // [B, 8192]
    const __nv_bfloat16* __restrict__ up_out, // [B, 8192]
    __nv_bfloat16* __restrict__ mixed_out,    // [B, 2048]
    block_q8_1* __restrict__ mixed_q8         // [B, 64]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 8 dims each
    float acc[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint4 nv = reinterpret_cast<const uint4*>(normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid];
        uint4 uv = reinterpret_cast<const uint4*>(up_out + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nv);
        const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fn = __bfloat1622float2(n2[j]);
            float2 fu = __bfloat1622float2(u2[j]);
            acc[2*j+0] = fmaf(sigmoid_f32(fu.x), fn.x, acc[2*j+0]);
            acc[2*j+1] = fmaf(sigmoid_f32(fu.y), fn.y, acc[2*j+1]);
        }
    }
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(acc[2*j] * 0.25f, acc[2*j+1] * 0.25f);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(mixed_out + (size_t)b * HIDDEN_SIZE)[tid] = ov;

    if (mixed_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = mixed_q8 + (size_t)b * 64 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// FUSED HC Combine (+ optional deterministic MoE[8]+Shared merge + optional --cvec projection!)
//       + Next-Stage Direct Grouped RMSNorm + inline Q8_1 quantization!
// Grid: (B, 4), Block: (256)
__global__ void __launch_bounds__(256) k_hc_combine_cvec_norm_q8(
    __nv_bfloat16* __restrict__ hyper_io,         // [B, 8192]
    const __nv_bfloat16* __restrict__ block_out,  // [B, 2048] (if moe_part8 == nullptr)
    const float* __restrict__ moe_part8,          // [B, 8, 2048] (if MoE combine)
    const __nv_bfloat16* __restrict__ sh_out,     // [B, 2048] (if MoE combine)
    const float* __restrict__ sh_gate_raw,        // [B] raw dot(sh_gate_w, x) (nullable)
    const float* __restrict__ inj_w,              // [B, 4]
    const float* __restrict__ cvec_dir,           // [2048] unit vector v_l (nullptr if off)
    float cvec_scale,                             // s_l = |d_l| * scale (0.0f if off)
    const float* __restrict__ next_nw,            // [8192] F32 (nullptr to skip norm)
    __nv_bfloat16* __restrict__ next_normed,      // [B, 8192]
    block_q8_1* __restrict__ next_q8,             // [B, 256]
    const float* __restrict__ cold_tok_sum = nullptr, // [B, 2048] mapped zero-copy per-token cold sum
    uint64_t cold_mask_lo = 0,                        // tokens 0..7 cold slot bitmasks
    uint64_t cold_mask_hi = 0                         // tokens 8..15 cold slot bitmasks
) {
    int b = blockIdx.x;
    int s = blockIdx.y;
    int tid = threadIdx.x; // 0..255 -> 8 dims each
    float iw = inj_w[(size_t)b * 4 + s];

    __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
    uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);

    float bf[8];
    if (moe_part8 != nullptr) {
        float sg = (sh_gate_raw != nullptr) ? sigmoid_f32(sh_gate_raw[b]) : 1.0f;
        uint4 sv = reinterpret_cast<const uint4*>(sh_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
        float mf[8] = {0,0,0,0,0,0,0,0};
        uint8_t cmask = (cold_tok_sum != nullptr && b < 16)
            ? (uint8_t)(((b < 8) ? (cold_mask_lo >> (b * 8)) : (cold_mask_hi >> ((b - 8) * 8))) & 0xFFu)
            : 0;
        #pragma unroll
        for (int k = 0; k < TOP_K; ++k) {
            if (cmask & (1u << k)) continue;
            const float4* mp = reinterpret_cast<const float4*>(moe_part8 + ((size_t)b * TOP_K + k) * HIDDEN_SIZE);
            float4 m0 = mp[tid * 2 + 0], m1 = mp[tid * 2 + 1];
            mf[0] += m0.x; mf[1] += m0.y; mf[2] += m0.z; mf[3] += m0.w;
            mf[4] += m1.x; mf[5] += m1.y; mf[6] += m1.z; mf[7] += m1.w;
        }
        if (cmask != 0) {
            const float4* cp = reinterpret_cast<const float4*>(cold_tok_sum + (size_t)b * HIDDEN_SIZE);
            float4 c0 = cp[tid * 2 + 0], c1 = cp[tid * 2 + 1];
            mf[0] += c0.x; mf[1] += c0.y; mf[2] += c0.z; mf[3] += c0.w;
            mf[4] += c1.x; mf[5] += c1.y; mf[6] += c1.z; mf[7] += c1.w;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fs = __bfloat1622float2(s2[j]);
            bf[2*j+0] = __bfloat162float(__float2bfloat16(mf[2*j+0] + fs.x * sg));
            bf[2*j+1] = __bfloat162float(__float2bfloat16(mf[2*j+1] + fs.y * sg));
        }
    } else {
        uint4 bv = reinterpret_cast<const uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fb = __bfloat1622float2(b2[j]);
            bf[2*j+0] = fb.x; bf[2*j+1] = fb.y;
        }
    }

    float xf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fh = __bfloat1622float2(h2[j]);
        __nv_bfloat162 y2 = __floats2bfloat162_rn(fmaf(bf[2*j], iw, fh.x), fmaf(bf[2*j+1], iw, fh.y));
        float2 yf = __bfloat1622float2(y2);
        xf[2*j] = yf.x; xf[2*j+1] = yf.y;
    }

    __shared__ float smem[8];
    // Optional fused --cvec orthogonal projection: h <- h - s_l * (h . v_l) * v_l
    if (cvec_dir != nullptr && cvec_scale != 0.0f) {
        float4 v0 = reinterpret_cast<const float4*>(cvec_dir)[tid * 2 + 0];
        float4 v1 = reinterpret_cast<const float4*>(cvec_dir)[tid * 2 + 1];
        float vf[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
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
    if (next_nw == nullptr) return;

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
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        on2[j] = __floats2bfloat162_rn(xf[2*j] * inv * wf[2*j], xf[2*j+1] * inv * wf[2*j+1]);
        float2 qr = __bfloat1622float2(on2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;

    if (next_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = s * 64 + (tid >> 2);
        block_q8_1* dst = next_q8 + (size_t)b * 256 + blk;
        alignas(4) int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int q = max(-127, min(127, __float2int_rn(yf[j] * inv_d)));
            q8[j] = (int8_t)q; sum_q += q;
        }
        int* dq = reinterpret_cast<int*>(dst->qs + sub * 8);
        const int* sq8 = reinterpret_cast<const int*>(q8);
        dq[0] = sq8[0]; dq[1] = sq8[1];
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
        if (sub == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}

// sm_120+/sm_121a: 4-stream fused Attn HC combine + next RMSNorm (BF16 only, B>=64 prefill).
// Reads block_out ONCE per token instead of 4x (saves 24 MB/layer x 40 = 960 MB at B=2044!).
// Bit-exact with k_hc_combine_cvec_norm_q8 (cvec=off, next_q8=nullptr). Grid: (B), Block: (256).
__global__ void __launch_bounds__(256) k_hc_combine_norm_bf16_pf(
    __nv_bfloat16* __restrict__ hyper_io,        // [B, 8192]
    const __nv_bfloat16* __restrict__ block_out, // [B, 2048]
    const float* __restrict__ inj_w,             // [B, 4]
    const float* __restrict__ next_nw,           // [8192] F32
    __nv_bfloat16* __restrict__ next_normed      // [B, 8192]
) {
    const int b = blockIdx.x, tid = threadIdx.x;
    uint4 bv = reinterpret_cast<const uint4*>(block_out + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    float bf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fb = __bfloat1622float2(b2[j]);
        bf[2 * j + 0] = fb.x;
        bf[2 * j + 1] = fb.y;
    }
    float4 iw4 = reinterpret_cast<const float4*>(inj_w)[b];
    float iws[4] = {iw4.x, iw4.y, iw4.z, iw4.w};
    __shared__ float smem[8];

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float iw = iws[s];
        __nv_bfloat16* hp = hyper_io + (size_t)b * HC_DIM + s * HIDDEN_SIZE;
        uint4 hv = reinterpret_cast<const uint4*>(hp)[tid];
        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hv);

        uint4 out_h;
        __nv_bfloat162* oh2 = reinterpret_cast<__nv_bfloat162*>(&out_h);
        float xf[8];
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fh = __bfloat1622float2(h2[j]);
            __nv_bfloat162 y2 = __floats2bfloat162_rn(fmaf(bf[2 * j], iw, fh.x), fmaf(bf[2 * j + 1], iw, fh.y));
            oh2[j] = y2;
            float2 yf = __bfloat1622float2(y2);
            xf[2 * j] = yf.x;
            xf[2 * j + 1] = yf.y;
            sq = fmaf(yf.x, yf.x, fmaf(yf.y, yf.y, sq));
        }
        reinterpret_cast<uint4*>(hp)[tid] = out_h;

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
            on2[j] = __floats2bfloat162_rn(xf[2 * j] * inv * wf[2 * j], xf[2 * j + 1] * inv * wf[2 * j + 1]);
        }
        reinterpret_cast<uint4*>(next_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = on;
    }
}

// Shared expert SiLU*Up -> inline Q8_1 [B, 16]
// Grid: (B, 16), Block: (32) -> 1 warp = 32 elems = 1 block_q8_1!
__global__ void __launch_bounds__(32) k_swiglu_512_to_q8(
    const __nv_bfloat16* __restrict__ gate, // [B, 512]
    const __nv_bfloat16* __restrict__ up,   // [B, 512]
    __nv_bfloat16* __restrict__ out_bf16,   // [B, 512] (for prefill FP16-TC)
    block_q8_1* __restrict__ out_q8         // [B, 16]
) {
    int b = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    int idx = blk * 32 + lane;
    float g = __bfloat162float(gate[(size_t)b * 512 + idx]);
    float u = __bfloat162float(up[(size_t)b * 512 + idx]);
    __nv_bfloat16 vb = __float2bfloat16(silu_f32(g) * u);
    if (out_bf16 != nullptr) out_bf16[(size_t)b * 512 + idx] = vb;
    if (out_q8 != nullptr) {
        float v = __bfloat162float(vb);
        float amax = warp_reduce_max(fabsf(v));
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + (size_t)b * 16 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
    }
}


} // namespace q4iq
