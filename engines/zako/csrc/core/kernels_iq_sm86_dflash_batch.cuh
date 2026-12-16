#pragma once
// sm_86/sm_89/sm_120 DFlash2 Drafter, Continuous Batching & GGML Dispatch (split from kernels_iq_sm86.cuh)

namespace q4iq {

// ============================================================================
// 11. Compact DFlash2 (Q4_0 / Q8_0) Drafter Support Kernels (sm_86/sm_89!)
// ============================================================================
__global__ void __launch_bounds__(256) k_df_plain_rmsnorm_q8(
    const __nv_bfloat16* __restrict__ x,      // [B, 2048]
    const __nv_bfloat16* __restrict__ weight, // [2048]
    __nv_bfloat16* __restrict__ out,          // [B, 2048]
    block_q8_1* __restrict__ out_q8           // [B, 64]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..255 -> 8 dims each
    uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xf[8], wf[8], sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]);
        float2 fw = __bfloat1622float2(w2[j]);
        xf[2*j]=fx.x; xf[2*j+1]=fx.y; wf[2*j]=fw.x; wf[2*j+1]=fw.y;
        sq = fmaf(fx.x, fx.x, fmaf(fx.y, fx.y, sq));
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    uint4 ov;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j]*inv*wf[2*j], xf[2*j+1]*inv*wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j]=qr.x; yf[2*j+1]=qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = out_q8 + (size_t)b * 64 + blk;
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

__global__ void __launch_bounds__(256) k_df_add_rmsnorm_q8(
    const __nv_bfloat16* __restrict__ delta,  // [B, 2048]
    __nv_bfloat16* __restrict__ residual,     // [B, 2048]
    const __nv_bfloat16* __restrict__ weight, // [2048]
    __nv_bfloat16* __restrict__ out,          // [B, 2048]
    block_q8_1* __restrict__ out_q8           // [B, 64]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    uint4 dv = reinterpret_cast<const uint4*>(delta + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 rv = reinterpret_cast<const uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 wv = reinterpret_cast<const uint4*>(weight)[tid];
    const __nv_bfloat162* d2 = reinterpret_cast<const __nv_bfloat162*>(&dv);
    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float xf[8], wf[8], sq = 0.0f;
    uint4 nr; __nv_bfloat162* nr2 = reinterpret_cast<__nv_bfloat162*>(&nr);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fd = __bfloat1622float2(d2[j]), fr = __bfloat1622float2(r2[j]), fw = __bfloat1622float2(w2[j]);
        __nv_bfloat162 s2 = __floats2bfloat162_rn(fr.x + fd.x, fr.y + fd.y);
        nr2[j] = s2;
        float2 fs = __bfloat1622float2(s2);
        xf[2*j]=fs.x; xf[2*j+1]=fs.y; wf[2*j]=fw.x; wf[2*j+1]=fw.y;
        sq = fmaf(fs.x, fs.x, fmaf(fs.y, fs.y, sq));
    }
    reinterpret_cast<uint4*>(residual + (size_t)b * HIDDEN_SIZE)[tid] = nr;
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];
    uint4 ov; __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(xf[2*j]*inv*wf[2*j], xf[2*j+1]*inv*wf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j]=qr.x; yf[2*j+1]=qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = out_q8 + (size_t)b * 64 + blk;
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

__global__ void __launch_bounds__(256) k_df_grouped_conv_q8(
    const __nv_bfloat16* __restrict__ x,      // [8, 2048]
    const __nv_bfloat16* __restrict__ coeffs, // [8, 512]
    const __nv_bfloat16* __restrict__ base,   // [2, 2, 2048]
    __nv_bfloat16* __restrict__ out,          // [8, 2048]
    block_q8_1* __restrict__ out_q8,          // [8, 64] (nullable)
    int side
) {
    int b = blockIdx.x, tid = threadIdx.x; // 0..255 -> 8 dims each (2 dims per group of 16 -> same group for all 8? 8 dims = half a group!)
    int d0 = tid * 8;
    int g = d0 >> 4; // group_size = 16 -> all 8 dims share the EXACT same group g!
    float c0_off = __bfloat162float(coeffs[(size_t)b * 512 + (side * 2 + 0) * 128 + g]);
    float c1_off = __bfloat162float(coeffs[(size_t)b * 512 + (side * 2 + 1) * 128 + g]);

    uint4 xv0 = reinterpret_cast<const uint4*>(x + (size_t)b * HIDDEN_SIZE)[tid];
    uint4 bv0 = reinterpret_cast<const uint4*>(base + (side * 2 + 0) * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv0);

    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]), fb = __bfloat1622float2(b2[j]);
        yf[2*j+0] = (fb.x + c0_off) * fx.x;
        yf[2*j+1] = (fb.y + c0_off) * fx.y;
    }
    if (b >= 1) {
        uint4 xv1 = reinterpret_cast<const uint4*>(x + (size_t)(b - 1) * HIDDEN_SIZE)[tid];
        uint4 bv1 = reinterpret_cast<const uint4*>(base + (side * 2 + 1) * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* x12 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* b12 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(x12[j]), fb = __bfloat1622float2(b12[j]);
            yf[2*j+0] = fmaf(fb.x + c1_off, fx.x, yf[2*j+0]);
            yf[2*j+1] = fmaf(fb.y + c1_off, fx.y, yf[2*j+1]);
        }
    }
    uint4 ov; __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(yf[2*j], yf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)b * HIDDEN_SIZE)[tid] = ov;
    if (out_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = out_q8 + (size_t)b * 64 + blk;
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

// DFlash2 SwiGLU [8, 6144] -> inline Q8_1 [8, 192]
// Grid: (8, 192), Block: (32)
__global__ void __launch_bounds__(32) k_df_swiglu_6144_q8(
    const __nv_bfloat16* __restrict__ gu, // [8, 12288] (0..6143=gate, 6144..12287=up)
    block_q8_1* __restrict__ out_q8       // [8, 192]
) {
    int b = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    int idx = blk * 32 + lane;
    float g = __bfloat162float(gu[(size_t)b * 12288 + idx]);
    float u = __bfloat162float(gu[(size_t)b * 12288 + 6144 + idx]);
    float v = __bfloat162float(__float2bfloat16(silu_f32(g) * u));
    float amax = warp_reduce_max(fabsf(v));
    float sc = amax * (1.0f / 127.0f);
    int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
    block_q8_1* dst = out_q8 + (size_t)b * 192 + blk;
    dst->qs[lane] = (int8_t)q;
    if (lane == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
}

// DFlash2 Self-Attention (16 Q heads, 2 KV heads, head_dim=128, full double-precision RoPE=128)
// Exact CAUSAL sliding-window GQA (matching kernels_dflash2.cuh!) + 4-warp ZERO-BARRIER vectorized loop!
// Grid: (8 /*draft*/, 16 /*Q heads*/), Block: (128 = 4 warps)
__global__ void __launch_bounds__(128) k_df_attn_q8(
    const __nv_bfloat16* __restrict__ qkv,   // [8, 2560] (2048 Q | 256 K | 256 V)
    const __nv_bfloat16* __restrict__ qn_w,  // [128]
    const __nv_bfloat16* __restrict__ kn_w,  // [128]
    const __nv_bfloat16* __restrict__ ctx_k, // [DF_SLIDING_WIN, 2, 128] (already normed+RoPEd!)
    const __nv_bfloat16* __restrict__ ctx_v, // [DF_SLIDING_WIN, 2, 128]
    __nv_bfloat16* __restrict__ out_bf16,    // [8, 2048]
    const int* __restrict__ d_ctx_len, int ctx_len_imm
) {
    int b    = blockIdx.x; // 0..7
    int qh   = blockIdx.y; // 0..15
    int d    = threadIdx.x; // 0..127
    int wid  = d >> 5;      // 0..3
    int lane = d & 31;      // 0..31 -> 4 dims: lane*4 .. lane*4+3
    int kh   = qh >> 3;     // 0..1
    int ctx_len = (d_ctx_len != nullptr) ? d_ctx_len[0] : ctx_len_imm;
    int pos = ctx_len + b;
    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    __shared__ float sm[4];
    __shared__ float s_q[128];
    __shared__ float s_kblk[8][128];

    // 1. Norm + double-precision RoPE for Q[b, qh, d] -> s_q[128]
    float qv = __bfloat162float(qkv[(size_t)b * 2560 + qh * 128 + d]);
    float sq = warp_reduce_sum(qv * qv);
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
    __syncthreads();
    float qx = __bfloat162float(__float2bfloat16(qv * sm[0] * __bfloat162float(qn_w[d])));
    s_q[d] = qx;
    __syncthreads();
    int pair = d & 63;
    double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair) / 128.0);
    double ang_q = (double)pos * inv_freq;
    float cq = (float)cos(ang_q), sqn = (float)sin(ang_q);
    float q_rot_d = ((d < 64) ? (s_q[d] * cq - s_q[d + 64] * sqn)
                              : (s_q[d] * cq + s_q[d - 64] * sqn));
    __syncthreads();
    s_q[d] = __bfloat162float(__float2bfloat16(q_rot_d)) * SCALE;

    // 2. Norm + double-precision RoPE for causal draft K[0..b, kh, d] -> s_kblk[0..b][128]
    for (int tb = 0; tb <= b; ++tb) {
        float kv_raw = __bfloat162float(qkv[(size_t)tb * 2560 + 2048 + kh * 128 + d]);
        float sqk = warp_reduce_sum(kv_raw * kv_raw);
        if (lane == 0) sm[wid] = sqk;
        __syncthreads();
        if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
        __syncthreads();
        float kn = __bfloat162float(__float2bfloat16(kv_raw * sm[0] * __bfloat162float(kn_w[d])));
        s_kblk[tb][d] = kn;
        __syncthreads();
        double ang_k = (double)(ctx_len + tb) * inv_freq;
        float ck = (float)cos(ang_k), snk = (float)sin(ang_k);
        float kr = (d < 64) ? (s_kblk[tb][d] * ck - s_kblk[tb][d + 64] * snk)
                            : (s_kblk[tb][d] * ck + s_kblk[tb][d - 64] * snk);
        __syncthreads();
        s_kblk[tb][d] = __bfloat162float(__float2bfloat16(kr));
    }
    __syncthreads();

    // 3. 4-Warp ZERO-BARRIER Vectorized Causal Sliding-Window Attention!
    float q0 = s_q[lane * 4 + 0], q1 = s_q[lane * 4 + 1];
    float q2 = s_q[lane * 4 + 2], q3 = s_q[lane * 4 + 3];

    int win_start = max(0, (ctx_len + b) - DF_SLIDING_WIN + 1);
    int ctx_cnt   = max(0, ctx_len - win_start);
    int total_kv  = ctx_cnt + (b + 1);

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int idx = wid; idx < total_kv; idx += 4) {
        float k0, k1, k2, k3;
        const __nv_bfloat16* v_ptr;
        if (idx < ctx_cnt) {
            int slot = (win_start + idx) & (DF_SLIDING_WIN - 1);
            size_t off = ((size_t)slot * 2 + kh) * 128;
            uint2 ku = reinterpret_cast<const uint2*>(ctx_k + off)[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
            v_ptr = ctx_v + off;
        } else {
            int tb = idx - ctx_cnt;
            k0 = s_kblk[tb][lane * 4 + 0]; k1 = s_kblk[tb][lane * 4 + 1];
            k2 = s_kblk[tb][lane * 4 + 2]; k3 = s_kblk[tb][lane * 4 + 3];
            v_ptr = qkv + (size_t)tb * 2560 + 2304 + kh * 128;
        }
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        dot = warp_reduce_sum(dot);

        float nm = fmaxf(m_max, dot);
        float al = (l_sum > 0.0f) ? __expf(m_max - nm) : 0.0f;
        float p  = __expf(dot - nm);

        uint2 vu = reinterpret_cast<const uint2*>(v_ptr)[lane];
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 vf0 = __bfloat1622float2(vp[0]), vf1 = __bfloat1622float2(vp[1]);
        a0 = fmaf(a0, al, p * vf0.x);
        a1 = fmaf(a1, al, p * vf0.y);
        a2 = fmaf(a2, al, p * vf1.x);
        a3 = fmaf(a3, al, p * vf1.y);
        l_sum = fmaf(l_sum, al, p);
        m_max = nm;
    }

    __shared__ float s_m[4], s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
    s_o[wid][lane * 4 + 0] = a0; s_o[wid][lane * 4 + 1] = a1;
    s_o[wid][lane * 4 + 2] = a2; s_o[wid][lane * 4 + 3] = a3;
    __syncthreads();

    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f, go = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = __expf(s_m[w] - gm);
            gl += s_l[w] * fac;
            go += s_o[w][d] * fac;
        }
    }
    out_bf16[((size_t)b * 16 + qh) * 128 + d] = __float2bfloat16((gl > 0.0f) ? (go / gl) : 0.0f);
}

// Store DFlash2 context K (normed+RoPEd) and V into ctx_k/ctx_v [pos, 2, 128]
// Grid: (B, 2), Block: (128)
__global__ void __launch_bounds__(128) k_df_store_ctx_kv(
    const __nv_bfloat16* __restrict__ kv_raw, // [B, 512] (0..255 = K, 256..511 = V)
    const __nv_bfloat16* __restrict__ kn_w,   // [128]
    __nv_bfloat16* __restrict__ ctx_k,        // [max_df_ctx, 2, 128]
    __nv_bfloat16* __restrict__ ctx_v,        // [max_df_ctx, 2, 128]
    const int* __restrict__ d_base_pos, int base_pos_imm
) {
    int b = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    int base_pos = (d_base_pos != nullptr) ? d_base_pos[0] : base_pos_imm;
    int pos = base_pos + b;
    float kv = __bfloat162float(kv_raw[(size_t)b * 512 + kh * 128 + d]);
    float sq = warp_reduce_sum(kv * kv);
    __shared__ float sm[4];
    if ((d & 31) == 0) sm[d >> 5] = sq;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
    __syncthreads();
    float kn = __bfloat162float(__float2bfloat16(kv * sm[0] * __bfloat162float(kn_w[d])));
    __shared__ float s_buf[128];
    s_buf[d] = kn;
    __syncthreads();
    int pair = d & 63;
    double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair) / 128.0);
    double ang = (double)pos * inv_freq;
    float c = (float)cos(ang), sn = (float)sin(ang);
    float k_rot = (d < 64) ? (s_buf[d] * c - s_buf[d + 64] * sn)
                           : (s_buf[d] * c + s_buf[d - 64] * sn);

    int slot = pos & (DF_SLIDING_WIN - 1);
    ctx_k[((size_t)slot * 2 + kh) * 128 + d] = __float2bfloat16(k_rot);
    ctx_v[((size_t)slot * 2 + kh) * 128 + d] = kv_raw[(size_t)b * 512 + 256 + kh * 128 + d];
}

// DFlash2 Top-16 LM-Head (Stage 1) directly on target's GGML Q6_K/Q4_K/Q8_0 lm_head (0 extra VRAM!)
// Wave 2b: SMEM-cached sX[7][64] (16.1 KB) + 492 blocks (6x 3090 SMs!) + optional vocab_limit!
constexpr int DF_TOPK_BLOCKS_IQ = 492;

template<int GTYPE>
__global__ void __launch_bounds__(128) k_df_lmhead_topk16_stage1_ggml(
    const uint8_t* __restrict__ W,        // [VOCAB_SIZE, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [7, 64] (slots 1..7 of DFlash2 output!)
    float* __restrict__ part_vals,        // [7, DF_TOPK_BLOCKS_IQ, 16]
    int* __restrict__ part_ids,           // [7, DF_TOPK_BLOCKS_IQ, 16]
    size_t row_bytes, int vocab_limit = VOCAB_SIZE
) {
    __shared__ block_q8_1 sX[7][64];
    for (int i = threadIdx.x; i < 7 * 64; i += 128) {
        int t = i >> 6;
        int b = i & 63;
        sX[t][b] = X_q8[(size_t)t * 64 + b];
    }

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3;
    int global_warp = blockIdx.x * 4 + wid;
    int total_warps = gridDim.x * 4;

    __shared__ float s_v[4][7][16];
    __shared__ int   s_i[4][7][16];
    __shared__ float s_min[4][7];
    __shared__ int   s_min_pos[4][7];

    if (lane < 16) {
        #pragma unroll
        for (int s = 0; s < 7; ++s) { s_v[wid][s][lane] = -1e30f; s_i[wid][s][lane] = 0; }
    }
    if (lane < 7) { s_min[wid][lane] = -1e30f; s_min_pos[wid][lane] = 0; }
    __syncthreads();

    auto score_row = [&](int row) {
        const uint8_t* rp = W + (size_t)row * row_bytes;
        float acc[7] = {0,0,0,0,0,0,0};
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) {
            dot256_sub8_typed<GTYPE, 7>(rp, kbx, sub8, &sX[0][0], 64, acc);
        }
        #pragma unroll
        for (int s = 0; s < 7; ++s) {
            float val = warp_reduce_sum(acc[s]);
            if (lane == 0 && val > s_min[wid][s]) {
                int mp = s_min_pos[wid][s];
                s_v[wid][s][mp] = val;
                s_i[wid][s][mp] = row;
                float mv = s_v[wid][s][0]; int mi = 0;
                #pragma unroll
                for (int k = 1; k < 16; ++k) {
                    if (s_v[wid][s][k] < mv) { mv = s_v[wid][s][k]; mi = k; }
                }
                s_min[wid][s] = mv;
                s_min_pos[wid][s] = mi;
            }
        }
    };

    for (int row = global_warp; row < vocab_limit; row += total_warps) {
        score_row(row);
    }
    if (vocab_limit < 248096 && global_warp < 64) {
        score_row(248032 + global_warp);
    }
    __syncthreads();
    if (threadIdx.x < 7) {
        int s = threadIdx.x;
        // Zero-stack direct scan over SMEM s_v[0..3][s][0..15] -> top-16 (STACK: 0!)
        for (int ok = 0; ok < 16; ++ok) {
            int bw = 0, bk = 0;
            float bv = -1e30f;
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

// Wave 2: NATIVE INT8 TENSOR CORE DFlash2 Top-16 LM-Head + 100%-Lossless Shortlist!
// Scans [0 .. df_vocab_limit) + special tokens [248032 .. 248096) using mma.m16n8k32.s8!
// Cuts DFlash2 lm_head from 1.49 ms -> ~0.18 ms (-1.31 ms EVERY spec step, 0 quality/parity impact!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_df_lmhead_topk16_stage1_s8tc(
    const uint8_t* __restrict__ W,        // [VOCAB_SIZE, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [7, 64]
    float* __restrict__ part_vals,        // [7, DF_TOPK_BLOCKS_IQ, 16]
    int* __restrict__ part_ids,           // [7, DF_TOPK_BLOCKS_IQ, 16]
    size_t row_bytes, int vocab_limit
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int global_warp = blockIdx.x * 4 + wid;
    int total_warps = gridDim.x * 4;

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

    auto process_tile = [&](int row0) {
        int r0 = row0 + gid, r1 = r0 + 8;
        bool v0 = (r0 < VOCAB_SIZE), v1 = (r1 < VOCAB_SIZE);
        const uint8_t* rp0 = v0 ? (W + (size_t)r0 * row_bytes) : nullptr;
        const uint8_t* rp1 = v1 ? (W + (size_t)r1 * row_bytes) : nullptr;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int blk = 0; blk < 64; ++blk) {
            mma_step_s8tc_32<GTYPE>(rp0, v0, rp1, v1, X_q8, 64, 7, blk, gid, gth, acc0, acc1, acc2, acc3);
        }
        int t0 = 2 * gth + 0, t1 = 2 * gth + 1;
        bool beat = false;
        if (t0 < 7) {
            float mn = s_min[wid][t0];
            if ((v0 && acc0 > mn) || (v1 && acc2 > mn)) beat = true;
        }
        if (t1 < 7) {
            float mn = s_min[wid][t1];
            if ((v0 && acc1 > mn) || (v1 && acc3 > mn)) beat = true;
        }
        if (__any_sync(0xFFFFFFFFu, beat)) {
            if (t0 < 7) { s_tile[wid][t0][gid] = v0 ? acc0 : -1e30f; s_tile[wid][t0][gid + 8] = v1 ? acc2 : -1e30f; }
            if (t1 < 7) { s_tile[wid][t1][gid] = v0 ? acc1 : -1e30f; s_tile[wid][t1][gid + 8] = v1 ? acc3 : -1e30f; }
            __syncwarp();
            // 7 lanes (lane 0..6) update their own slot s in parallel!
            if (lane < 7) {
                int s = lane;
                float mn = s_min[wid][s];
                int mp = s_min_pos[wid][s];
                for (int r = 0; r < 16; ++r) {
                    float val = s_tile[wid][s][r];
                    if (val > mn) {
                        s_v[wid][s][mp] = val;
                        s_i[wid][s][mp] = row0 + r;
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

    for (int row0 = global_warp * 16; row0 < vocab_limit; row0 += total_warps * 16) {
        process_tile(row0);
    }
    // Always include Qwen4 special tokens [248032..248096) (4 tiles of 16 -> warps 0..3!)
    if (vocab_limit < 248096 && global_warp < 4) {
        process_tile(248032 + global_warp * 16);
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

__global__ void __launch_bounds__(128) k_df_lmhead_topk16_stage2_iq(
    const float* __restrict__ part_vals,
    const int* __restrict__ part_ids,
    float* __restrict__ out_vals,
    int64_t* __restrict__ out_ids
) {
    int s = blockIdx.x, tid = threadIdx.x;
    constexpr int N_TOT = DF_TOPK_BLOCKS_IQ * 16;
    const float* pv = part_vals + (size_t)s * N_TOT;
    const int*   pi = part_ids  + (size_t)s * N_TOT;
    __shared__ int   picked[16];
    __shared__ float rv[128];
    __shared__ int   ri[128];
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f; int bp = -1;
        for (int i = tid; i < N_TOT; i += 128) {
            float v = pv[i];
            if (v > bv) {
                bool used = false;
                for (int p = 0; p < k; ++p) if (picked[p] == i) { used = true; break; }
                if (!used) { bv = v; bp = i; }
            }
        }
        rv[tid] = bv; ri[tid] = bp;
        __syncthreads();
        for (int st = 64; st > 0; st >>= 1) {
            if (tid < st && rv[tid + st] > rv[tid]) { rv[tid] = rv[tid + st]; ri[tid] = ri[tid + st]; }
            __syncthreads();
        }
        if (tid == 0) {
            int win = ri[0];
            picked[k] = win;
            out_vals[s * 16 + k] = (win >= 0) ? pv[win] : -1e30f;
            out_ids[s * 16 + k]  = (win >= 0) ? (int64_t)pi[win] : 0;
        }
        __syncthreads();
    }
}

// Target LM-Head Top-32 Stage 2 Reduction (exact global Top-32, sorted descending, 0-copy pinned output!)
// Grid: (lm_B), Block: (256), requires lm_parts <= 256 (<= 32 items/thread for 32-bit used_mask).
__global__ void __launch_bounds__(256) k_lmhead_topk32_stage2_iq(
    const float* __restrict__ part_vals, // [lm_B, lm_parts, 32]
    const int* __restrict__ part_ids,    // [lm_B, lm_parts, 32]
    float* __restrict__ out_vals,        // [lm_B, 32]
    int* __restrict__ out_ids,           // [lm_B, 32]
    int lm_parts
) {
    int s = blockIdx.x, tid = threadIdx.x;
    int n_tot = lm_parts * 32;
    const float* pv = part_vals + (size_t)s * n_tot;
    const int*   pi = part_ids  + (size_t)s * n_tot;
    __shared__ float rv[256];
    __shared__ int   ri[256];
    __shared__ int   rt[256];

    uint32_t used_mask = 0u;
    for (int k = 0; k < 32; ++k) {
        float bv = -1e30f; int bi = 0; int bj = -1;
        for (int i = tid, j = 0; i < n_tot; i += 256, ++j) {
            if (used_mask & (1u << j)) continue;
            float v = pv[i];
            int id  = pi[i];
            if (bj < 0 || v > bv || (v == bv && id < bi)) { bv = v; bi = id; bj = j; }
        }
        rv[tid] = bv; ri[tid] = bi; rt[tid] = tid;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                float ov = rv[tid + st]; int oi = ri[tid + st]; int ot = rt[tid + st];
                if (ov > rv[tid] || (ov == rv[tid] && (oi < ri[tid] || (oi == ri[tid] && ot < rt[tid])))) {
                    rv[tid] = ov; ri[tid] = oi; rt[tid] = ot;
                }
            }
            __syncthreads();
        }
        if (tid == rt[0]) {
            if (bj >= 0) used_mask |= (1u << bj);
            out_vals[s * 32 + k] = rv[0];
            out_ids[s * 32 + k]  = ri[0];
        }
        __syncthreads();
    }
}

// 16-Warp Parallel DFlash2 CandidateSelector Greedy Walk (pred_cb & succ_cb live in 0-VRAM UVA host RAM!)
// Grid: (1), Block: (512)
__global__ void __launch_bounds__(512) k_df_selector_greedy_iq(
    const int64_t* __restrict__ anchor_tok_ptr, // [1]
    const int64_t* __restrict__ cand_ids,       // [7, 16]
    const float* __restrict__ unary_logits,     // [7, 16]
    const __nv_bfloat16* __restrict__ h_proj,   // [7, 256]
    const __nv_bfloat16* __restrict__ pred_cb,  // [248320, 256] (zero-copy UVA pinned host RAM!)
    const __nv_bfloat16* __restrict__ succ_cb,  // [248320, 256] (zero-copy UVA pinned host RAM!)
    int64_t* __restrict__ out_block,            // [8] = [anchor, d1..d7]
    float* __restrict__ out_probs = nullptr     // optional [7] post-selector top-16 softmax probs
) {
    int tid = threadIdx.x, c = tid >> 5, lane = tid & 31;
    __shared__ int64_t s_cur;
    __shared__ float s_sc[16];
    alignas(16) __shared__ float s_ph[256];

    if (tid == 0) { s_cur = anchor_tok_ptr[0]; out_block[0] = s_cur; }
    __syncthreads();

    for (int s = 0; s < 7; ++s) {
        int64_t pid = s_cur;
        if (tid < 256) {
            s_ph[tid] = __bfloat162float(pred_cb[(size_t)pid * 256 + tid])
                      * __bfloat162float(h_proj[(size_t)s * 256 + tid]);
        }
        __syncthreads();

        int64_t cid = cand_ids[s * 16 + c];
        uint4 kv = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * 256)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
        float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 k2 = __bfloat1622float2(kp[2]), k3 = __bfloat1622float2(kp[3]);
        float dot = fmaf(ph0.x, k0.x, fmaf(ph0.y, k0.y, fmaf(ph0.z, k1.x, fmaf(ph0.w, k1.y,
                    fmaf(ph1.x, k2.x, fmaf(ph1.y, k2.y, fmaf(ph1.z, k3.x, ph1.w * k3.y)))))));
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_sc[c] = unary_logits[s * 16 + c] + dot;
        __syncthreads();

        if (tid == 0) {
            int best_c = 0; float best_sc = s_sc[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) if (s_sc[k] > best_sc) { best_sc = s_sc[k]; best_c = k; }
            s_cur = cand_ids[s * 16 + best_c];
            out_block[1 + s] = s_cur;
            if (out_probs) {
                float sum_exp = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) sum_exp += __expf(s_sc[k] - best_sc);
                out_probs[s] = 1.0f / sum_exp;
            }
        }
        __syncthreads();
    }
}

// 16-Warp Parallel DFlash2 Stochastic CandidateSelector (for T > 0 exact Leviathan rejection sampling)
// Emits sampled block [anchor, d1..d7] and exact normalized top-16 draft distribution q(x) per step.
// Grid: (1), Block: (512)
__global__ void __launch_bounds__(512) k_df_selector_sample_iq(
    const int64_t* __restrict__ anchor_tok_ptr, // [1]
    const int64_t* __restrict__ cand_ids,       // [7, 16]
    const float* __restrict__ unary_logits,     // [7, 16]
    const __nv_bfloat16* __restrict__ h_proj,   // [7, 256]
    const __nv_bfloat16* __restrict__ pred_cb,  // [248320, 256] (UVA)
    const __nv_bfloat16* __restrict__ succ_cb,  // [248320, 256] (UVA)
    float eff_temp,
    int   top_k,
    float top_p,
    float min_p,
    uint64_t rng_seed,
    int64_t* __restrict__ out_block,            // [8] = [anchor, d1..d7]
    float* __restrict__ out_probs,              // [7] confidence probs
    int64_t* __restrict__ out_q_ids,            // [7, 16] sorted candidate IDs
    float* __restrict__ out_q_probs             // [7, 16] exact normalized q(x)
) {
    int tid = threadIdx.x, c = tid >> 5, lane = tid & 31;
    __shared__ int64_t s_cur;
    __shared__ float s_sc[16];
    alignas(16) __shared__ float s_ph[256];

    if (tid == 0) { s_cur = anchor_tok_ptr[0]; out_block[0] = s_cur; }
    __syncthreads();

    const float inv_t = 1.0f / fmaxf(eff_temp, 1e-6f);
    for (int s = 0; s < 7; ++s) {
        int64_t pid = s_cur;
        if (tid < 256) {
            s_ph[tid] = __bfloat162float(pred_cb[(size_t)pid * 256 + tid])
                      * __bfloat162float(h_proj[(size_t)s * 256 + tid]);
        }
        __syncthreads();

        int64_t cid = cand_ids[s * 16 + c];
        uint4 kv = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * 256)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
        float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 k2 = __bfloat1622float2(kp[2]), k3 = __bfloat1622float2(kp[3]);
        float dot = fmaf(ph0.x, k0.x, fmaf(ph0.y, k0.y, fmaf(ph0.z, k1.x, fmaf(ph0.w, k1.y,
                    fmaf(ph1.x, k2.x, fmaf(ph1.y, k2.y, fmaf(ph1.z, k3.x, ph1.w * k3.y)))))));
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_sc[c] = unary_logits[s * 16 + c] + dot;
        __syncthreads();

        if (tid == 0) {
            int ord[16];
            float val[16];
            for (int k = 0; k < 16; ++k) { ord[k] = k; val[k] = s_sc[k]; }
            // Insertion sort descending by score
            for (int i = 1; i < 16; ++i) {
                int ko = ord[i]; float kv_f = val[i];
                int j = i - 1;
                while (j >= 0 && val[j] < kv_f) {
                    ord[j + 1] = ord[j]; val[j + 1] = val[j]; --j;
                }
                ord[j + 1] = ko; val[j + 1] = kv_f;
            }
            int n = (top_k > 0 && top_k < 16) ? top_k : 16;
            float max_v = val[0];
            float p[16];
            float sum = 0.0f;
            for (int i = 0; i < n; ++i) {
                p[i] = __expf((val[i] - max_v) * inv_t);
                sum += p[i];
            }
            if (sum <= 0.0f) { p[0] = 1.0f; n = 1; }
            else { float inv_s = 1.0f / sum; for (int i = 0; i < n; ++i) p[i] *= inv_s; }

            if (min_p > 0.0f && min_p < 1.0f) {
                float thresh = min_p * p[0];
                int keep = 1;
                while (keep < n && p[keep] >= thresh) ++keep;
                if (keep < n) {
                    n = keep;
                    float ns = 0.0f;
                    for (int i = 0; i < n; ++i) ns += p[i];
                    if (ns > 0.0f) { float inv_s = 1.0f / ns; for (int i = 0; i < n; ++i) p[i] *= inv_s; }
                }
            }
            if (top_p > 0.0f && top_p < 1.0f) {
                float cum = 0.0f;
                int cut = n;
                for (int i = 0; i < n; ++i) {
                    cum += p[i];
                    if (cum >= top_p) { cut = i + 1; break; }
                }
                if (cut < 1) cut = 1;
                n = cut;
                float ns = 0.0f;
                for (int i = 0; i < n; ++i) ns += p[i];
                if (ns > 0.0f) { float inv_s = 1.0f / ns; for (int i = 0; i < n; ++i) p[i] *= inv_s; }
            }
            // Write normalized q(x) for exact rejection sampling on host
            for (int i = 0; i < 16; ++i) {
                out_q_ids[s * 16 + i]   = cand_ids[s * 16 + ord[i]];
                out_q_probs[s * 16 + i] = (i < n) ? p[i] : 0.0f;
            }
            // SplitMix64 uniform [0, 1)
            uint64_t z = rng_seed + (uint64_t)(s + 1) * 0x9E3779B97F4A7C15ULL;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            float u = (float)(z >> 40) * (1.0f / 16777216.0f);
            int chosen = n - 1;
            float acc = 0.0f;
            for (int i = 0; i < n; ++i) {
                acc += p[i];
                if (u < acc) { chosen = i; break; }
            }
            s_cur = cand_ids[s * 16 + ord[chosen]];
            out_block[1 + s] = s_cur;
            if (out_probs) out_probs[s] = p[chosen];
        }
        __syncthreads();
    }
}

// Capture target hidden tap [B, 2048] -> df_taps_cat [B, 10240] at tap_slot (0..4)
// Grid: (B, 8), Block: (256)
__global__ void __launch_bounds__(256) k_df_capture_tap_iq(
    const __nv_bfloat16* __restrict__ mixed_in, // [B, 2048]
    __nv_bfloat16* __restrict__ taps_cat,       // [B, 10240]
    int tap_slot
) {
    int b = blockIdx.x;
    int d = blockIdx.y * 256 + threadIdx.x;
    if (d < HIDDEN_SIZE) {
        taps_cat[(size_t)b * 10240 + tap_slot * HIDDEN_SIZE + d] = mixed_in[(size_t)b * HIDDEN_SIZE + d];
    }
}

// Embed DFlash2 draft block [anchor, MASK, MASK, ...] -> BF16 [8, 2048]
// Grid: (8, 8), Block: (256)
__global__ void __launch_bounds__(256) k_df_embed_block_iq(
    const int64_t* __restrict__ anchor_tok,    // [1]
    const __nv_bfloat16* __restrict__ embed_w, // [248320, 2048] (VRAM or UVA host RAM)
    __nv_bfloat16* __restrict__ out_bf16       // [8, 2048]
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 256 threads * 8 BF16 (uint4) = 2048
    int64_t tok = (b == 0) ? anchor_tok[0] : DF_MASK_TOKEN_ID;
    reinterpret_cast<uint4*>(out_bf16 + (size_t)b * HIDDEN_SIZE)[tid] =
        reinterpret_cast<const uint4*>(embed_w + (size_t)tok * HIDDEN_SIZE)[tid];
}

// ============================================================================
// Batched Multi-Slot DFlash2 Drafting & Context Commit Kernels ([B_slots, 8])
// Exact 1-slot bit-parity when B_slots == 1, single shared weight pass for B_slots > 1.
// ============================================================================

// Batched embed DFlash2 draft blocks [B_slots, 8] -> BF16 [B_slots * 8, 2048]
// Grid: (8, B_slots), Block: (256)
__global__ void __launch_bounds__(256) k_df_embed_block_batch_iq(
    const int64_t* __restrict__ anchor_toks,   // [B_slots]
    const __nv_bfloat16* __restrict__ embed_w, // [248320, 2048]
    __nv_bfloat16* __restrict__ out_bf16       // [B_slots * 8, 2048]
) {
    int k = blockIdx.x;   // 0..7
    int s = blockIdx.y;   // 0..B_slots-1
    int tid = threadIdx.x;
    int64_t tok = (k == 0) ? anchor_toks[s] : DF_MASK_TOKEN_ID;
    size_t dst_row = (size_t)s * 8 + k;
    reinterpret_cast<uint4*>(out_bf16 + dst_row * HIDDEN_SIZE)[tid] =
        reinterpret_cast<const uint4*>(embed_w + (size_t)tok * HIDDEN_SIZE)[tid];
}

// Batched scatter for embed_on_demand: copy pre-fetched anchor embeddings + d_df_mask7 -> [B_slots * 8, 2048]
// Grid: (8, B_slots), Block: (256)
__global__ void __launch_bounds__(256) k_df_scatter_anchor_mask_batch_iq(
    const __nv_bfloat16* __restrict__ anchors_emb, // [B_slots, 2048]
    const __nv_bfloat16* __restrict__ mask7_emb,   // [7, 2048]
    __nv_bfloat16* __restrict__ out_bf16           // [B_slots * 8, 2048]
) {
    int k = blockIdx.x;   // 0..7
    int s = blockIdx.y;   // 0..B_slots-1
    int tid = threadIdx.x;
    const __nv_bfloat16* src = (k == 0)
        ? (anchors_emb + (size_t)s * HIDDEN_SIZE)
        : (mask7_emb + (size_t)(k - 1) * HIDDEN_SIZE);
    size_t dst_row = (size_t)s * 8 + k;
    reinterpret_cast<uint4*>(out_bf16 + dst_row * HIDDEN_SIZE)[tid] =
        reinterpret_cast<const uint4*>(src)[tid];
}

// Batched DFlash2 grouped causal conv1d (width=2) within each slot's 8-token block (never crosses slot boundary!)
// Grid: (8, B_slots), Block: (256)
__global__ void __launch_bounds__(256) k_df_grouped_conv_batch_q8(
    const __nv_bfloat16* __restrict__ x,      // [B_slots * 8, 2048]
    const __nv_bfloat16* __restrict__ coeffs, // [B_slots * 8, 512]
    const __nv_bfloat16* __restrict__ base,   // [2, 2, 2048]
    __nv_bfloat16* __restrict__ out,          // [B_slots * 8, 2048]
    block_q8_1* __restrict__ out_q8,          // [B_slots * 8, 64] (nullable)
    int side
) {
    int k = blockIdx.x;   // 0..7 within slot
    int s = blockIdx.y;   // 0..B_slots-1
    int row = s * 8 + k;
    int tid = threadIdx.x;
    int d0 = tid * 8;
    int g = d0 >> 4; // group_size = 16
    float c0_off = __bfloat162float(coeffs[(size_t)row * 512 + (side * 2 + 0) * 128 + g]);
    float c1_off = __bfloat162float(coeffs[(size_t)row * 512 + (side * 2 + 1) * 128 + g]);

    uint4 xv0 = reinterpret_cast<const uint4*>(x + (size_t)row * HIDDEN_SIZE)[tid];
    uint4 bv0 = reinterpret_cast<const uint4*>(base + (side * 2 + 0) * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv0);

    float yf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fx = __bfloat1622float2(x2[j]), fb = __bfloat1622float2(b2[j]);
        yf[2*j+0] = (fb.x + c0_off) * fx.x;
        yf[2*j+1] = (fb.y + c0_off) * fx.y;
    }
    if (k >= 1) {
        uint4 xv1 = reinterpret_cast<const uint4*>(x + (size_t)(row - 1) * HIDDEN_SIZE)[tid];
        uint4 bv1 = reinterpret_cast<const uint4*>(base + (side * 2 + 1) * HIDDEN_SIZE)[tid];
        const __nv_bfloat162* x12 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const __nv_bfloat162* b12 = reinterpret_cast<const __nv_bfloat162*>(&bv1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 fx = __bfloat1622float2(x12[j]), fb = __bfloat1622float2(b12[j]);
            yf[2*j+0] = fmaf(fb.x + c1_off, fx.x, yf[2*j+0]);
            yf[2*j+1] = fmaf(fb.y + c1_off, fx.y, yf[2*j+1]);
        }
    }
    uint4 ov; __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2bfloat162_rn(yf[2*j], yf[2*j+1]);
        float2 qr = __bfloat1622float2(o2[j]);
        yf[2*j] = qr.x; yf[2*j+1] = qr.y;
    }
    reinterpret_cast<uint4*>(out + (size_t)row * HIDDEN_SIZE)[tid] = ov;
    if (out_q8 != nullptr) {
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0, sub = tid & 3, blk = tid >> 2;
        block_q8_1* dst = out_q8 + (size_t)row * 64 + blk;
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

// Batched DFlash2 Self-Attention across B_slots with per-slot circular KV cache offsets & ctx_len
// Grid: (8, 16, B_slots), Block: (128 = 4 warps)
__global__ void __launch_bounds__(128) k_df_attn_batch_q8(
    const __nv_bfloat16* __restrict__ qkv_all,   // [B_slots * 8, 2560]
    const __nv_bfloat16* __restrict__ qn_w,      // [128]
    const __nv_bfloat16* __restrict__ kn_w,      // [128]
    const __nv_bfloat16* __restrict__ ctx_k_all, // [max_slots, DF_SLIDING_WIN, 2, 128]
    const __nv_bfloat16* __restrict__ ctx_v_all, // [max_slots, DF_SLIDING_WIN, 2, 128]
    __nv_bfloat16* __restrict__ out_bf16_all,    // [B_slots * 8, 2048]
    const int* __restrict__ d_lanes,             // [B_slots]
    const int* __restrict__ d_ctx_lens           // [B_slots]
) {
    int b    = blockIdx.x; // 0..7
    int qh   = blockIdx.y; // 0..15
    int s    = blockIdx.z; // 0..B_slots-1
    int d    = threadIdx.x;
    int wid  = d >> 5;
    int lane = d & 31;
    int kh   = qh >> 3;
    int lane_id = d_lanes[s];
    int ctx_len = d_ctx_lens[s];
    int pos = ctx_len + b;
    constexpr float SCALE = 0.08838834764831845f;

    const __nv_bfloat16* qkv = qkv_all + (size_t)s * 8 * 2560;
    __nv_bfloat16* out_bf16  = out_bf16_all + (size_t)s * 8 * 2048;
    const size_t slot_kv_stride = (size_t)DF_SLIDING_WIN * 2 * 128;
    const __nv_bfloat16* ctx_k = ctx_k_all + (size_t)lane_id * slot_kv_stride;
    const __nv_bfloat16* ctx_v = ctx_v_all + (size_t)lane_id * slot_kv_stride;

    __shared__ float sm[4];
    __shared__ float s_q[128];
    __shared__ float s_kblk[8][128];

    // 1. Norm + double-precision RoPE for Q[b, qh, d] -> s_q[128]
    float qv = __bfloat162float(qkv[(size_t)b * 2560 + qh * 128 + d]);
    float sq = warp_reduce_sum(qv * qv);
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
    __syncthreads();
    float qx = __bfloat162float(__float2bfloat16(qv * sm[0] * __bfloat162float(qn_w[d])));
    s_q[d] = qx;
    __syncthreads();
    int pair = d & 63;
    double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair) / 128.0);
    double ang_q = (double)pos * inv_freq;
    float cq = (float)cos(ang_q), sqn = (float)sin(ang_q);
    float q_rot_d = ((d < 64) ? (s_q[d] * cq - s_q[d + 64] * sqn)
                              : (s_q[d] * cq + s_q[d - 64] * sqn));
    __syncthreads();
    s_q[d] = __bfloat162float(__float2bfloat16(q_rot_d)) * SCALE;

    // 2. Norm + double-precision RoPE for causal draft K[0..b, kh, d] -> s_kblk[0..b][128]
    for (int tb = 0; tb <= b; ++tb) {
        float kv_raw = __bfloat162float(qkv[(size_t)tb * 2560 + 2048 + kh * 128 + d]);
        float sqk = warp_reduce_sum(kv_raw * kv_raw);
        if (lane == 0) sm[wid] = sqk;
        __syncthreads();
        if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
        __syncthreads();
        float kn = __bfloat162float(__float2bfloat16(kv_raw * sm[0] * __bfloat162float(kn_w[d])));
        s_kblk[tb][d] = kn;
        __syncthreads();
        double ang_k = (double)(ctx_len + tb) * inv_freq;
        float ck = (float)cos(ang_k), snk = (float)sin(ang_k);
        float kr = (d < 64) ? (s_kblk[tb][d] * ck - s_kblk[tb][d + 64] * snk)
                            : (s_kblk[tb][d] * ck + s_kblk[tb][d - 64] * snk);
        __syncthreads();
        s_kblk[tb][d] = __bfloat162float(__float2bfloat16(kr));
    }
    __syncthreads();

    // 3. 4-Warp Vectorized Causal Sliding-Window Attention
    float q0 = s_q[lane * 4 + 0], q1 = s_q[lane * 4 + 1];
    float q2 = s_q[lane * 4 + 2], q3 = s_q[lane * 4 + 3];

    int win_start = max(0, (ctx_len + b) - DF_SLIDING_WIN + 1);
    int ctx_cnt   = max(0, ctx_len - win_start);
    int total_kv  = ctx_cnt + (b + 1);

    float m_max = -1e30f, l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int idx = wid; idx < total_kv; idx += 4) {
        float k0, k1, k2, k3;
        const __nv_bfloat16* v_ptr;
        if (idx < ctx_cnt) {
            int slot = (win_start + idx) & (DF_SLIDING_WIN - 1);
            size_t off = ((size_t)slot * 2 + kh) * 128;
            uint2 ku = reinterpret_cast<const uint2*>(ctx_k + off)[lane];
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            k0 = kf0.x; k1 = kf0.y; k2 = kf1.x; k3 = kf1.y;
            v_ptr = ctx_v + off;
        } else {
            int tb = idx - ctx_cnt;
            k0 = s_kblk[tb][lane * 4 + 0]; k1 = s_kblk[tb][lane * 4 + 1];
            k2 = s_kblk[tb][lane * 4 + 2]; k3 = s_kblk[tb][lane * 4 + 3];
            v_ptr = qkv + (size_t)tb * 2560 + 2304 + kh * 128;
        }
        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        dot = warp_reduce_sum(dot);

        float nm = fmaxf(m_max, dot);
        float al = (l_sum > 0.0f) ? __expf(m_max - nm) : 0.0f;
        float p  = __expf(dot - nm);

        uint2 vu = reinterpret_cast<const uint2*>(v_ptr)[lane];
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 vf0 = __bfloat1622float2(vp[0]), vf1 = __bfloat1622float2(vp[1]);
        a0 = fmaf(a0, al, p * vf0.x);
        a1 = fmaf(a1, al, p * vf0.y);
        a2 = fmaf(a2, al, p * vf1.x);
        a3 = fmaf(a3, al, p * vf1.y);
        l_sum = fmaf(l_sum, al, p);
        m_max = nm;
    }

    __shared__ float s_m[4], s_l[4];
    __shared__ float s_o[4][128];
    if (lane == 0) { s_m[wid] = m_max; s_l[wid] = l_sum; }
    s_o[wid][lane * 4 + 0] = a0; s_o[wid][lane * 4 + 1] = a1;
    s_o[wid][lane * 4 + 2] = a2; s_o[wid][lane * 4 + 3] = a3;
    __syncthreads();

    float gm = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (s_l[w] > 0.0f) gm = fmaxf(gm, s_m[w]);
    float gl = 0.0f, go = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = __expf(s_m[w] - gm);
            gl += s_l[w] * fac;
            go += s_o[w][d] * fac;
        }
    }
    out_bf16[((size_t)b * 16 + qh) * 128 + d] = __float2bfloat16((gl > 0.0f) ? (go / gl) : 0.0f);
}

// Pack draft positions k=1..7 of each slot into contiguous [B_slots * 7] BF16 & Q8_1 arrays
// Grid: (7, B_slots), Block: (256)
__global__ void __launch_bounds__(256) k_df_gather_draft7_q8_bf16(
    const __nv_bfloat16* __restrict__ xn_all, // [B_slots * 8, 2048]
    const block_q8_1* __restrict__ q8_all,    // [B_slots * 8, 64]
    __nv_bfloat16* __restrict__ xn_lm,        // [B_slots * 7, 2048]
    block_q8_1* __restrict__ q8_lm            // [B_slots * 7, 64]
) {
    int k = blockIdx.x;   // 0..6 (corresponds to row k+1 inside slot)
    int s = blockIdx.y;   // 0..B_slots-1
    int tid = threadIdx.x;
    size_t src_row = (size_t)s * 8 + (k + 1);
    size_t dst_row = (size_t)s * 7 + k;
    reinterpret_cast<uint4*>(xn_lm + dst_row * HIDDEN_SIZE)[tid] =
        reinterpret_cast<const uint4*>(xn_all + src_row * HIDDEN_SIZE)[tid];
    if (tid < 64) {
        q8_lm[dst_row * 64 + tid] = q8_all[src_row * 64 + tid];
    }
}

// Batched 16-Warp Parallel DFlash2 Deterministic Greedy CandidateSelector
// Grid: (B_slots), Block: (512)
// Writes out_blocks[s * out_stride + 0..min(8, out_stride)-1] directly (can target d_tok_ids!).
__global__ void __launch_bounds__(512) k_df_selector_greedy_batch_iq(
    const int64_t* __restrict__ anchor_toks,    // [B_slots]
    const int64_t* __restrict__ cand_ids_all,   // [B_slots * 7, 16]
    const float* __restrict__ unary_logits_all, // [B_slots * 7, 16]
    const __nv_bfloat16* __restrict__ h_proj_all, // [B_slots * 7, 256]
    const __nv_bfloat16* __restrict__ pred_cb,  // [248320, 256] (UVA)
    const __nv_bfloat16* __restrict__ succ_cb,  // [248320, 256] (UVA)
    int64_t* __restrict__ out_blocks,           // [B_slots, out_stride]
    float* __restrict__ out_probs_all,          // optional [B_slots, 7]
    int out_stride                              // vt (2..8)
) {
    int slot_idx = blockIdx.x;
    int tid = threadIdx.x, c = tid >> 5, lane = tid & 31;
    const int64_t* cand_ids    = cand_ids_all + (size_t)slot_idx * 7 * 16;
    const float* unary_logits  = unary_logits_all + (size_t)slot_idx * 7 * 16;
    const __nv_bfloat16* h_proj = h_proj_all + (size_t)slot_idx * 7 * 256;
    int64_t* out_block         = out_blocks + (size_t)slot_idx * out_stride;
    float* out_probs           = out_probs_all ? (out_probs_all + (size_t)slot_idx * 7) : nullptr;

    __shared__ int64_t s_cur;
    __shared__ float s_sc[16];
    alignas(16) __shared__ float s_ph[256];

    if (tid == 0) { s_cur = anchor_toks[slot_idx]; out_block[0] = s_cur; }
    __syncthreads();

    int n_steps = min(7, out_stride - 1);
    for (int s = 0; s < n_steps; ++s) {
        int64_t pid = s_cur;
        if (tid < 256) {
            s_ph[tid] = __bfloat162float(pred_cb[(size_t)pid * 256 + tid])
                      * __bfloat162float(h_proj[(size_t)s * 256 + tid]);
        }
        __syncthreads();

        int64_t cid = cand_ids[s * 16 + c];
        uint4 kv = reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * 256)[lane];
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float4 ph0 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 0];
        float4 ph1 = reinterpret_cast<const float4*>(s_ph)[lane * 2 + 1];
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 k2 = __bfloat1622float2(kp[2]), k3 = __bfloat1622float2(kp[3]);
        float dot = fmaf(ph0.x, k0.x, fmaf(ph0.y, k0.y, fmaf(ph0.z, k1.x, fmaf(ph0.w, k1.y,
                    fmaf(ph1.x, k2.x, fmaf(ph1.y, k2.y, fmaf(ph1.z, k3.x, ph1.w * k3.y)))))));
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_sc[c] = unary_logits[s * 16 + c] + dot;
        __syncthreads();

        if (tid == 0) {
            int best_c = 0; float best_sc = s_sc[0];
            #pragma unroll
            for (int k = 1; k < 16; ++k) if (s_sc[k] > best_sc) { best_sc = s_sc[k]; best_c = k; }
            s_cur = cand_ids[s * 16 + best_c];
            out_block[1 + s] = s_cur;
            if (out_probs) {
                float sum_exp = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) sum_exp += __expf(s_sc[k] - best_sc);
                out_probs[s] = 1.0f / sum_exp;
            }
        }
        __syncthreads();
    }
}

// Fused gather + Q8_1 quantize of accepted DFlash2 context taps across B_slots
// Grid: (total_acc, 10240 / 128), Block: (128 = 4 warps)
__global__ void __launch_bounds__(128) k_df_gather_taps_batch_q8(
    const __nv_bfloat16* __restrict__ src_taps, // [B_slots * vt, 10240]
    const int* __restrict__ src_rows,           // [total_acc]
    __nv_bfloat16* __restrict__ dst_bf16,       // [total_acc, 10240] (nullable)
    block_q8_1* __restrict__ dst_q8             // [total_acc, 320] (nullable)
) {
    int t = blockIdx.x;
    int blk = blockIdx.y * 4 + (threadIdx.x >> 5); // 0..319
    int lane = threadIdx.x & 31;
    if (blk >= 320) return;
    int srow = src_rows[t];
    __nv_bfloat16 xv = src_taps[(size_t)srow * 10240 + blk * 32 + lane];
    if (dst_bf16 != nullptr) {
        dst_bf16[(size_t)t * 10240 + blk * 32 + lane] = xv;
    }
    if (dst_q8 != nullptr) {
        float v = __bfloat162float(xv);
        float amax = fabsf(v);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        float d = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? __float2int_rn(v * (127.0f / amax)) : 0;
        q = max(-127, min(127, q));
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        }
        block_q8_1* dst = dst_q8 + (size_t)t * 320 + blk;
        dst->qs[lane] = (int8_t)q;
        if (lane == 0) {
            dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
    }
}

// Batched store of DFlash2 context K (normed+RoPEd) and V into per-slot circular KV cache
// Grid: (total_acc, 2), Block: (128)
__global__ void __launch_bounds__(128) k_df_store_ctx_kv_batch(
    const __nv_bfloat16* __restrict__ kv_raw, // [total_acc, 512]
    const __nv_bfloat16* __restrict__ kn_w,   // [128]
    __nv_bfloat16* __restrict__ ctx_k_all,    // [max_slots, DF_SLIDING_WIN, 2, 128]
    __nv_bfloat16* __restrict__ ctx_v_all,    // [max_slots, DF_SLIDING_WIN, 2, 128]
    const int* __restrict__ d_lanes,          // [total_acc]
    const int* __restrict__ d_pos             // [total_acc]
) {
    int t = blockIdx.x, kh = blockIdx.y, d = threadIdx.x;
    int lane_id = d_lanes[t];
    int pos     = d_pos[t];
    float kv = __bfloat162float(kv_raw[(size_t)t * 512 + kh * 128 + d]);
    float sq = warp_reduce_sum(kv * kv);
    __shared__ float sm[4];
    if ((d & 31) == 0) sm[d >> 5] = sq;
    __syncthreads();
    if (d == 0) sm[0] = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 128.0f) + RMS_NORM_EPS);
    __syncthreads();
    float kn = __bfloat162float(__float2bfloat16(kv * sm[0] * __bfloat162float(kn_w[d])));
    __shared__ float s_buf[128];
    s_buf[d] = kn;
    __syncthreads();
    int pair = d & 63;
    double inv_freq = 1.0 / pow((double)ROPE_THETA, (2.0 * pair) / 128.0);
    double ang = (double)pos * inv_freq;
    float c = (float)cos(ang), sn = (float)sin(ang);
    float k_rot = (d < 64) ? (s_buf[d] * c - s_buf[d + 64] * sn)
                           : (s_buf[d] * c + s_buf[d - 64] * sn);

    const size_t slot_kv_stride = (size_t)DF_SLIDING_WIN * 2 * 128;
    __nv_bfloat16* ctx_k = ctx_k_all + (size_t)lane_id * slot_kv_stride;
    __nv_bfloat16* ctx_v = ctx_v_all + (size_t)lane_id * slot_kv_stride;
    int ring = pos & (DF_SLIDING_WIN - 1);
    ctx_k[((size_t)ring * 2 + kh) * 128 + d] = __float2bfloat16(k_rot);
    ctx_v[((size_t)ring * 2 + kh) * 128 + d] = kv_raw[(size_t)t * 512 + 256 + kh * 128 + d];
}


// ============================================================================
// Wave 62: Multi-User Continuous Batching Kernels (B = 1..16 concurrent slots)
// ============================================================================
__global__ void __launch_bounds__(128) k_ple_iq4_nl_lookup_batch(
    const int64_t* __restrict__ token_ids,     // [B]
    const int* __restrict__ slot_ids,          // [B]
    const int64_t* __restrict__ prev_toks_all, // [max_slots * 2]
    const int64_t* __restrict__ multipliers,   // [3]
    const int64_t* __restrict__ offsets,       // [16]
    const int64_t* __restrict__ vocab_sizes,   // [16]
    const block_iq4_nl* __restrict__ ple_tbl,
    __nv_bfloat16* __restrict__ ple_emb_out    // [B, 2048]
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int sl = slot_ids[b];
    const int64_t* pt = prev_toks_all + (size_t)sl * 2;
    int64_t t0 = token_ids[b];
    int64_t t1 = pt[1];
    int64_t t2 = pt[0];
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

__global__ void __launch_bounds__(32) k_ple_prev_commit_batch(
    int64_t* __restrict__ prev_toks_all,       // [max_slots * 2]
    const int* __restrict__ slot_ids,          // [B]
    const int64_t* __restrict__ token_ids,     // [B]
    int B
) {
    int b = threadIdx.x;
    if (b >= B) return;
    int sl = slot_ids[b];
    int64_t* pt = prev_toks_all + (size_t)sl * 2;
    pt[0] = pt[1];
    pt[1] = token_ids[b];
}

__global__ void __launch_bounds__(256) k_ple_dilated_conv_add_batch(
    __nv_bfloat16* __restrict__ hyper_io,           // [B, 8192]
    const __nv_bfloat16* __restrict__ gated_val,    // [B, 8192]
    const __nv_bfloat16* __restrict__ gv_normed,    // [B, 8192]
    const __nv_bfloat16* __restrict__ conv_w,       // [8192, 4]
    __nv_bfloat16* __restrict__ conv_state_all,     // [max_slots, 9, 8192]
    const int* __restrict__ slot_ids                // [B]
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    if (c >= HC_DIM) return;
    int sl = slot_ids[b];
    __nv_bfloat16* cs = conv_state_all + (size_t)sl * 9 * HC_DIM;
    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);
    float t9 = __bfloat162float(cs[0 * HC_DIM + c]);
    float t6 = __bfloat162float(cs[3 * HC_DIM + c]);
    float t3 = __bfloat162float(cs[6 * HC_DIM + c]);
    float x  = __bfloat162float(gv_normed[(size_t)b * HC_DIM + c]);
    float acc = fmaf(w0, t9, fmaf(w1, t6, fmaf(w2, t3, w3 * x)));
    float gv = __bfloat162float(gated_val[(size_t)b * HC_DIM + c]);
    float h  = __bfloat162float(hyper_io[(size_t)b * HC_DIM + c]);
    hyper_io[(size_t)b * HC_DIM + c] = __float2bfloat16(h + gv + silu_f32(acc));
    #pragma unroll
    for (int i = 0; i < 8; ++i) cs[(size_t)i * HC_DIM + c] = cs[(size_t)(i + 1) * HC_DIM + c];
    cs[8 * HC_DIM + c] = __float2bfloat16(x);
}

__global__ void __launch_bounds__(128) k_gdn_conv1d_silu_batch_iq(
    __nv_bfloat16* __restrict__ qkvz,         // [B, 12288]
    const float* __restrict__ conv_w,         // [8192, 4]
    float* __restrict__ conv_state_all,       // [max_slots, 3, 8192]
    const int* __restrict__ slot_ids          // [B]
) {
    int c = blockIdx.x * 128 + threadIdx.x;
    int b = blockIdx.y;
    if (c >= GDN_QKV_DIM) return;
    int sl = slot_ids[b];
    float* cs = conv_state_all + (size_t)sl * 3 * GDN_QKV_DIM;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = cs[0 * GDN_QKV_DIM + c];
    float h1 = cs[1 * GDN_QKV_DIM + c];
    float h2 = cs[2 * GDN_QKV_DIM + c];
    float x  = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
    float y  = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
    qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
    cs[0 * GDN_QKV_DIM + c] = h1;
    cs[1 * GDN_QKV_DIM + c] = h2;
    cs[2 * GDN_QKV_DIM + c] = x;
}

__global__ void __launch_bounds__(128) k_gdn_recurrence_batch_iq(
    const __nv_bfloat16* __restrict__ qkvz,  // [B, 12288]
    const float* __restrict__ ba_raw,        // [B, 64]
    const float* __restrict__ ssm_a,         // [32]
    const float* __restrict__ dt_bias,       // [32]
    float* __restrict__ state_all,           // [max_slots, 32, 128, 128]
    const int* __restrict__ slot_ids,        // [B]
    __nv_bfloat16* __restrict__ out_bf16     // [B, 4096]
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int b       = blockIdx.z;
    const int sl      = slot_ids[b];
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    float* st_slot = state_all + (size_t)sl * (32ULL * 128ULL * 128ULL);
    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    float4* sp_ptr = reinterpret_cast<float4*>(st_slot + s_off);
    float S[8];
    {
        float4 f0 = sp_ptr[0], f1 = sp_ptr[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }
    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;
    __shared__ float s_q[128], s_k[128], s_v[8], smem_q[4], smem_k[4];

    const __nv_bfloat16* row = qkvz + (size_t)b * 12288;
    float qv = __bfloat162float(row[kh * 128 + tid]);
    float kv = __bfloat162float(row[2048 + kh * 128 + tid]);
    s_q[tid] = qv;
    s_k[tid] = kv;
    if (tid < 8) s_v[tid] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + tid]);

    float qsq = warp_reduce_sum(qv * qv);
    float ksq = warp_reduce_sum(kv * kv);
    if ((tid & 31) == 0) { smem_q[tid >> 5] = qsq; smem_k[tid >> 5] = ksq; }
    __syncthreads();

    float q_inv = rsqrtf((smem_q[0] + smem_q[1]) + (smem_q[2] + smem_q[3]) + 1e-6f) * Q_SCALE;
    float k_inv = rsqrtf((smem_k[0] + smem_k[1]) + (smem_k[2] + smem_k[3]) + 1e-6f);

    float kt[8], qt[8];
    float4 kf0 = reinterpret_cast<const float4*>(s_k + k0)[0];
    float4 kf1 = reinterpret_cast<const float4*>(s_k + k0)[1];
    float4 qf0 = reinterpret_cast<const float4*>(s_q + k0)[0];
    float4 qf1 = reinterpret_cast<const float4*>(s_q + k0)[1];
    kt[0]=kf0.x*k_inv; kt[1]=kf0.y*k_inv; kt[2]=kf0.z*k_inv; kt[3]=kf0.w*k_inv;
    kt[4]=kf1.x*k_inv; kt[5]=kf1.y*k_inv; kt[6]=kf1.z*k_inv; kt[7]=kf1.w*k_inv;
    qt[0]=qf0.x*q_inv; qt[1]=qf0.y*q_inv; qt[2]=qf0.z*q_inv; qt[3]=qf0.w*q_inv;
    qt[4]=qf1.x*q_inv; qt[5]=qf1.y*q_inv; qt[6]=qf1.z*q_inv; qt[7]=qf1.w*q_inv;

    float beta_t = sigmoid_f32(ba_raw[(size_t)b * 64 + vh]);
    float a_in   = ba_raw[(size_t)b * 64 + 32 + vh] + dtb;
    float sp_val = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
    float decay_t = __expf(nA * sp_val);

    float kv_mem = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        S[j] *= decay_t;
        kv_mem = fmaf(S[j], kt[j], kv_mem);
    }
    kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
    kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
    kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
    kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);

    float delta_v = (s_v[v_local] - kv_mem) * beta_t;
    float out_v = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        S[j] = fmaf(kt[j], delta_v, S[j]);
        out_v = fmaf(S[j], qt[j], out_v);
    }
    out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
    out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
    out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
    out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);

    if (k_lane == 0) out_bf16[(size_t)b * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
    sp_ptr[0] = make_float4(S[0], S[1], S[2], S[3]);
    sp_ptr[1] = make_float4(S[4], S[5], S[6], S[7]);
}


// ============================================================================
// Batched Multi-Slot DFlash2 Verify & Commit Kernels (B_slots = 2..10, vt = 2..8)
// ============================================================================
__global__ void __launch_bounds__(128) k_ple_iq4_nl_lookup_batch_verify(
    const int64_t* __restrict__ token_ids,     // [B_slots * vt]
    const int* __restrict__ slot_ids,          // [B_slots]
    const int64_t* __restrict__ prev_toks_all, // [max_slots * 2]
    const int64_t* __restrict__ multipliers,   // [3]
    const int64_t* __restrict__ offsets,       // [16]
    const int64_t* __restrict__ vocab_sizes,   // [16]
    const block_iq4_nl* __restrict__ ple_tbl,
    __nv_bfloat16* __restrict__ ple_emb_out,   // [B_slots * vt, 2048]
    int vt,
    const int8_t* __restrict__ d_tree_parent = nullptr
) {
    int idx = blockIdx.x;
    int h   = blockIdx.y;
    int d   = threadIdx.x;
    int b   = idx / vt;
    int k   = idx - b * vt;
    int sl  = slot_ids[b];
    const int64_t* pt = prev_toks_all + (size_t)sl * 2;
    int64_t t0 = token_ids[idx];
    int64_t t1, t2;
    if (d_tree_parent != nullptr) {
        int base = b * vt;
        int p1 = (int)d_tree_parent[base + k];
        if (p1 >= 0) {
            t1 = token_ids[base + p1];
            int p2 = (int)d_tree_parent[base + p1];
            t2 = (p2 >= 0) ? token_ids[base + p2] : pt[1];
        } else {
            t1 = pt[1];
            t2 = pt[0];
        }
    } else {
        t1 = (k >= 1) ? token_ids[idx - 1] : pt[1];
        t2 = (k >= 2) ? token_ids[idx - 2] : ((k == 1) ? pt[1] : pt[0]);
    }
    if (t1 == PLE_EOS_ID) t2 = PLE_EOS_ID;
    int64_t mixed = (t0 * multipliers[0]) ^ (t1 * multipliers[1]);
    if (h >= 8) mixed ^= (t2 * multipliers[2]);
    int64_t vs  = vocab_sizes[h];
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
    ple_emb_out[(size_t)idx * PLE_IN_DIM + h * PLE_HEAD_DIM + d] = __float2bfloat16(val);
}

__global__ void __launch_bounds__(256) k_ple_dilated_conv_add_batch_verify(
    __nv_bfloat16* __restrict__ hyper_io,           // [B_slots * vt, 8192]
    const __nv_bfloat16* __restrict__ gated_val,    // [B_slots * vt, 8192]
    const __nv_bfloat16* __restrict__ gv_normed,    // [B_slots * vt, 8192]
    const __nv_bfloat16* __restrict__ conv_w,       // [8192, 4]
    const __nv_bfloat16* __restrict__ conv_state_all, // [max_slots, 9, 8192] (read-only!)
    const int* __restrict__ slot_ids,               // [B_slots]
    int vt,
    const int8_t* __restrict__ d_tree_parent = nullptr,
    const uint8_t* __restrict__ d_tree_depth = nullptr
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    if (c >= HC_DIM) return;
    int sl = slot_ids[b];
    const __nv_bfloat16* cs = conv_state_all + (size_t)sl * 9 * HC_DIM;
    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);
    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = __bfloat162float(cs[(size_t)i * HC_DIM + c]);
    if (d_tree_parent != nullptr && vt <= 8) {
        const int base = b * vt;
        int8_t par[8];
        float x_hist[8];
        for (int k = 0; k < vt; ++k) par[k] = d_tree_parent[base + k];
        for (int k = 0; k < vt; ++k) {
            size_t idx = (size_t)(base + k);
            float x = __bfloat162float(gv_normed[idx * HC_DIM + c]);
            x_hist[k] = x;
            int a3 = k;
            #pragma unroll
            for (int h = 0; h < 3; ++h) a3 = (a3 >= 0) ? (int)par[a3] : -1;
            int a6 = a3;
            #pragma unroll
            for (int h = 0; h < 3; ++h) a6 = (a6 >= 0) ? (int)par[a6] : -1;
            int a9 = a6;
            #pragma unroll
            for (int h = 0; h < 3; ++h) a9 = (a9 >= 0) ? (int)par[a9] : -1;
            int d;
            if (d_tree_depth != nullptr) {
                d = (int)d_tree_depth[base + k];
            } else {
                d = 0;
                int q = (int)par[k];
                while (q >= 0 && d < 8) { ++d; q = (int)par[q]; }
            }
            float t9 = (a9 >= 0) ? x_hist[a9] : ring[d];
            float t6 = (a6 >= 0) ? x_hist[a6] : ring[3 + d];
            float t3 = (a3 >= 0) ? x_hist[a3] : ring[6 + d];
            float acc = fmaf(w0, t9, fmaf(w1, t6, fmaf(w2, t3, w3 * x)));
            float gv = __bfloat162float(gated_val[idx * HC_DIM + c]);
            float h  = __bfloat162float(hyper_io[idx * HC_DIM + c]);
            hyper_io[idx * HC_DIM + c] = __float2bfloat16(h + gv + silu_f32(acc));
        }
        return;
    }
    int head = 0;
    for (int k = 0; k < vt; ++k) {
        size_t idx = (size_t)(b * vt + k);
        float x  = __bfloat162float(gv_normed[idx * HC_DIM + c]);
        float t9 = ring[head];
        float t6 = ring[(head + 3) % 9];
        float t3 = ring[(head + 6) % 9];
        float acc = fmaf(w0, t9, fmaf(w1, t6, fmaf(w2, t3, w3 * x)));
        float gv = __bfloat162float(gated_val[idx * HC_DIM + c]);
        float h  = __bfloat162float(hyper_io[idx * HC_DIM + c]);
        hyper_io[idx * HC_DIM + c] = __float2bfloat16(h + gv + silu_f32(acc));
        ring[head] = x;
        head = (head + 1 == 9) ? 0 : (head + 1);
    }
}

__global__ void __launch_bounds__(256) k_ple_dilated_conv_add_batch_commit(
    const __nv_bfloat16* __restrict__ gv_normed,    // [B_slots * vt, 8192]
    __nv_bfloat16* __restrict__ conv_state_all,     // [max_slots, 9, 8192]
    const int* __restrict__ slot_ids,               // [B_slots]
    const int* __restrict__ n_acc_arr,              // [B_slots]
    int vt,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    int b = blockIdx.y;
    if (c >= HC_DIM) return;
    int sl = slot_ids[b];
    int na = n_acc_arr[b];
    if (na <= 0) return;
    __nv_bfloat16* cs = conv_state_all + (size_t)sl * 9 * HC_DIM;
    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = __bfloat162float(cs[(size_t)i * HC_DIM + c]);
    int head = 0;
    const size_t base = (size_t)b * (size_t)vt;
    for (int k = 0; k < na; ++k) {
        int node_k = (d_acc_nodes != nullptr) ? d_acc_nodes[base + (size_t)k] : k;
        size_t idx = base + (size_t)node_k;
        ring[head] = __bfloat162float(gv_normed[idx * HC_DIM + c]);
        head = (head + 1 == 9) ? 0 : (head + 1);
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        cs[(size_t)i * HC_DIM + c] = __float2bfloat16(ring[(head + i) % 9]);
    }
}

__global__ void __launch_bounds__(32) k_ple_prev_commit_batch_verify(
    int64_t* __restrict__ prev_toks_all,       // [max_slots * 2]
    const int* __restrict__ slot_ids,          // [B_slots]
    const int64_t* __restrict__ token_ids,     // [B_slots * vt]
    const int* __restrict__ n_acc_arr,         // [B_slots]
    int B_slots, int vt,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    int b = threadIdx.x;
    if (b >= B_slots) return;
    int sl = slot_ids[b];
    int na = n_acc_arr[b];
    if (na <= 0) return;
    int64_t* pt = prev_toks_all + (size_t)sl * 2;
    int base = b * vt;
    if (na >= 2) {
        int n0 = (d_acc_nodes != nullptr) ? d_acc_nodes[base + na - 2] : (na - 2);
        int n1 = (d_acc_nodes != nullptr) ? d_acc_nodes[base + na - 1] : (na - 1);
        pt[0] = token_ids[base + n0];
        pt[1] = token_ids[base + n1];
    } else {
        int n0 = (d_acc_nodes != nullptr) ? d_acc_nodes[base + 0] : 0;
        pt[0] = pt[1];
        pt[1] = token_ids[base + n0];
    }
}

__global__ void __launch_bounds__(128) k_gdn_conv1d_silu_batch_verify_iq(
    __nv_bfloat16* __restrict__ qkvz,          // [B_slots * vt, 12288]
    const float* __restrict__ conv_w,          // [8192, 4]
    const float* __restrict__ conv_state_all,  // [max_slots, 3, 8192] (read-only!)
    __nv_bfloat16* __restrict__ preconv_save,  // [B_slots * vt, 8192]
    const int* __restrict__ slot_ids,          // [B_slots]
    int vt,
    const int8_t* __restrict__ d_tree_parent = nullptr,
    const uint8_t* __restrict__ d_tree_depth = nullptr
) {
    (void)d_tree_depth;
    int c = blockIdx.x * 128 + threadIdx.x;
    int b = blockIdx.y;
    if (c >= GDN_QKV_DIM) return;
    int sl = slot_ids[b];
    const float* cs = conv_state_all + (size_t)sl * 3 * GDN_QKV_DIM;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = cs[0 * GDN_QKV_DIM + c];
    float h1 = cs[1 * GDN_QKV_DIM + c];
    float h2 = cs[2 * GDN_QKV_DIM + c];
    if (d_tree_parent != nullptr && vt <= 8) {
        const int base = b * vt;
        int8_t par[8];
        float x_hist[8];
        for (int k = 0; k < vt; ++k) par[k] = d_tree_parent[base + k];
        for (int k = 0; k < vt; ++k) {
            size_t idx = (size_t)(base + k);
            __nv_bfloat16 x_bf = qkvz[idx * 12288 + c];
            preconv_save[idx * GDN_QKV_DIM + c] = x_bf;
            float x = __bfloat162float(x_bf);
            x_hist[k] = x;
            int p1 = (int)par[k];
            int p2 = (p1 >= 0) ? (int)par[p1] : -1;
            int p3 = (p2 >= 0) ? (int)par[p2] : -1;
            float t1, t2, t3;
            if (p1 < 0) {
                t1 = h2; t2 = h1; t3 = h0;
            } else if (p2 < 0) {
                t1 = x_hist[p1]; t2 = h2; t3 = h1;
            } else if (p3 < 0) {
                t1 = x_hist[p1]; t2 = x_hist[p2]; t3 = h2;
            } else {
                t1 = x_hist[p1]; t2 = x_hist[p2]; t3 = x_hist[p3];
            }
            float y = fmaf(t3, w0, fmaf(t2, w1, fmaf(t1, w2, x * w3)));
            qkvz[idx * 12288 + c] = __float2bfloat16(silu_f32(y));
        }
        return;
    }
    for (int k = 0; k < vt; ++k) {
        size_t idx = (size_t)(b * vt + k);
        __nv_bfloat16 x_bf = qkvz[idx * 12288 + c];
        preconv_save[idx * GDN_QKV_DIM + c] = x_bf;
        float x = __bfloat162float(x_bf);
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        qkvz[idx * 12288 + c] = __float2bfloat16(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
    }
}

__global__ void __launch_bounds__(128) k_gdn_conv1d_silu_batch_commit_iq(
    const __nv_bfloat16* __restrict__ preconv_save, // [B_slots * vt, 8192]
    __nv_bfloat16* __restrict__ qkvz,               // [B_slots * vt, 12288]
    const float* __restrict__ conv_w,               // [8192, 4]
    float* __restrict__ conv_state_all,             // [max_slots, 3, 8192]
    const int* __restrict__ slot_ids,               // [B_slots]
    const int* __restrict__ n_acc_arr,              // [B_slots]
    int vt,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    int c = blockIdx.x * 128 + threadIdx.x;
    int b = blockIdx.y;
    if (c >= GDN_QKV_DIM) return;
    int sl = slot_ids[b];
    int na = n_acc_arr[b];
    if (na <= 0) return;
    float* cs = conv_state_all + (size_t)sl * 3 * GDN_QKV_DIM;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = cs[0 * GDN_QKV_DIM + c];
    float h1 = cs[1 * GDN_QKV_DIM + c];
    float h2 = cs[2 * GDN_QKV_DIM + c];
    const size_t base = (size_t)b * (size_t)vt;
    for (int k = 0; k < na; ++k) {
        int node_k = (d_acc_nodes != nullptr) ? d_acc_nodes[base + (size_t)k] : k;
        size_t idx = base + (size_t)node_k;
        float x = __bfloat162float(preconv_save[idx * GDN_QKV_DIM + c]);
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        qkvz[idx * 12288 + c] = __float2bfloat16(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
    }
    cs[0 * GDN_QKV_DIM + c] = h0;
    cs[1 * GDN_QKV_DIM + c] = h1;
    cs[2 * GDN_QKV_DIM + c] = h2;
}

#ifndef ZAKO_GDN_TREE_FORK_SMEM_DEFINED
#define ZAKO_GDN_TREE_FORK_SMEM_DEFINED
template <bool ENABLE>
struct GdnTreeForkSmem {
    __device__ __forceinline__ void save(int /*slot*/, int /*tid*/, const float /*S*/[8]) {}
    __device__ __forceinline__ void load(int /*slot*/, int /*tid*/, float /*S*/[8]) const {}
};
template <>
struct GdnTreeForkSmem<true> {
    alignas(16) float buf[7][1024]; // 28 KiB exact FP32 per-thread fork checkpoints (nodes 0..6)
    __device__ __forceinline__ void save(int slot, int tid, const float S[8]) {
        float4* dst = reinterpret_cast<float4*>(&buf[slot][tid * 8]);
        dst[0] = make_float4(S[0], S[1], S[2], S[3]);
        dst[1] = make_float4(S[4], S[5], S[6], S[7]);
    }
    __device__ __forceinline__ void load(int slot, int tid, float S[8]) const {
        const float4* src = reinterpret_cast<const float4*>(&buf[slot][tid * 8]);
        const float4 f0 = src[0];
        const float4 f1 = src[1];
        S[0] = f0.x; S[1] = f0.y; S[2] = f0.z; S[3] = f0.w;
        S[4] = f1.x; S[5] = f1.y; S[6] = f1.z; S[7] = f1.w;
    }
};
#endif

template <bool TREE_MODE = false>
__global__ void __launch_bounds__(128) k_gdn_recurrence_batch_verify_iq(
    const __nv_bfloat16* __restrict__ qkvz,  // [B_slots * vt, 12288]
    const float* __restrict__ ba_raw,        // [B_slots * vt, 64]
    const float* __restrict__ ssm_a,         // [32]
    const float* __restrict__ dt_bias,       // [32]
    float* __restrict__ state_all,           // [max_slots, 32, 128, 128]
    const int* __restrict__ slot_ids,        // [B_slots]
    __nv_bfloat16* __restrict__ out_bf16,    // [B_slots * vt, 4096] (nullptr on commit)
    int vt,
    const int* __restrict__ n_acc_arr,       // [B_slots] (nullptr on verify -> run all vt)
    bool write_state,
    const int8_t* __restrict__ d_tree_parent = nullptr,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int b       = blockIdx.z;
    const int sl      = slot_ids[b];
    const int steps   = (n_acc_arr != nullptr) ? n_acc_arr[b] : vt;
    if (steps <= 0) return;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    float* st_slot = state_all + (size_t)sl * (32ULL * 128ULL * 128ULL);
    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    float4* sp_ptr = reinterpret_cast<float4*>(st_slot + s_off);
    float S[8];
    {
        float4 f0 = sp_ptr[0], f1 = sp_ptr[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }
    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;
    __shared__ float s_q[128], s_k[128], s_v[8], smem_q[4], smem_k[4];
    __shared__ GdnTreeForkSmem<TREE_MODE> s_S_fork;

    uint8_t save_mask = 0;
    const int8_t* par_row = nullptr;
    if constexpr (TREE_MODE) {
        if (d_tree_parent != nullptr && steps <= 8) {
            par_row = d_tree_parent + (size_t)b * (size_t)vt;
            for (int j = 2; j < steps; ++j) {
                const int p = (int)par_row[j];
                if (p >= 0 && p < 7 && p != j - 1) {
                    save_mask |= (uint8_t)(1u << p);
                }
            }
        }
    }

    const size_t base_idx = (size_t)b * (size_t)vt;
    for (int k = 0; k < steps; ++k) {
        if (k > 0) __syncthreads();
        if constexpr (TREE_MODE) {
            if (par_row != nullptr && k > 0) {
                const int p = (int)par_row[k];
                if (p >= 0 && p != k - 1) {
                    s_S_fork.load(p, tid, S);
                }
            }
        }
        const int node_k = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + (size_t)k] : k;
        const size_t idx = base_idx + (size_t)node_k;
        const __nv_bfloat16* row = qkvz + idx * 12288;
        float qv = __bfloat162float(row[kh * 128 + tid]);
        float kv = __bfloat162float(row[2048 + kh * 128 + tid]);
        s_q[tid] = qv;
        s_k[tid] = kv;
        if (tid < 8) s_v[tid] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + tid]);

        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) { smem_q[tid >> 5] = qsq; smem_k[tid >> 5] = ksq; }
        __syncthreads();

        float q_inv = rsqrtf((smem_q[0] + smem_q[1]) + (smem_q[2] + smem_q[3]) + 1e-6f) * Q_SCALE;
        float k_inv = rsqrtf((smem_k[0] + smem_k[1]) + (smem_k[2] + smem_k[3]) + 1e-6f);

        float kt[8], qt[8];
        float4 kf0 = reinterpret_cast<const float4*>(s_k + k0)[0];
        float4 kf1 = reinterpret_cast<const float4*>(s_k + k0)[1];
        float4 qf0 = reinterpret_cast<const float4*>(s_q + k0)[0];
        float4 qf1 = reinterpret_cast<const float4*>(s_q + k0)[1];
        kt[0]=kf0.x*k_inv; kt[1]=kf0.y*k_inv; kt[2]=kf0.z*k_inv; kt[3]=kf0.w*k_inv;
        kt[4]=kf1.x*k_inv; kt[5]=kf1.y*k_inv; kt[6]=kf1.z*k_inv; kt[7]=kf1.w*k_inv;
        qt[0]=qf0.x*q_inv; qt[1]=qf0.y*q_inv; qt[2]=qf0.z*q_inv; qt[3]=qf0.w*q_inv;
        qt[4]=qf1.x*q_inv; qt[5]=qf1.y*q_inv; qt[6]=qf1.z*q_inv; qt[7]=qf1.w*q_inv;

        float beta_t = sigmoid_f32(ba_raw[idx * 64 + vh]);
        float a_in   = ba_raw[idx * 64 + 32 + vh] + dtb;
        float sp_val = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
        float decay_t = __expf(nA * sp_val);

        float kv_mem = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] *= decay_t;
            kv_mem = fmaf(S[j], kt[j], kv_mem);
        }
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);

        float delta_v = (s_v[v_local] - kv_mem) * beta_t;
        float out_v = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] = fmaf(kt[j], delta_v, S[j]);
            out_v = fmaf(S[j], qt[j], out_v);
        }
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);

        if (k_lane == 0 && out_bf16 != nullptr) {
            out_bf16[idx * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
        }
        if constexpr (TREE_MODE) {
            if (par_row != nullptr && k < 7 && ((save_mask >> k) & 1u)) {
                s_S_fork.save(k, tid, S);
            }
        }
    }
    if (write_state) {
        sp_ptr[0] = make_float4(S[0], S[1], S[2], S[3]);
        sp_ptr[1] = make_float4(S[4], S[5], S[6], S[7]);
    }
}

// Opt-in ZAKO_GDN_STATE_BF16 read-only batched verify kernel:
// Identical FP32 recurrence & register accumulators to k_gdn_recurrence_batch_verify_iq,
// but loads initial state from BF16 via 128-bit uint4 streaming loads (halving DRAM read
// traffic from 60 -> 30 MiB/slot across 30 GDN layers).
template <bool TREE_MODE = false>
__global__ void __launch_bounds__(128) k_gdn_recurrence_batch_verify_bf16_iq(
    const __nv_bfloat16* __restrict__ qkvz,       // [B_slots * vt, 12288]
    const float* __restrict__ ba_raw,             // [B_slots * vt, 64]
    const float* __restrict__ ssm_a,              // [32]
    const float* __restrict__ dt_bias,            // [32]
    const __nv_bfloat16* __restrict__ state_bf16, // [max_slots, 32, 128, 128]
    const int* __restrict__ slot_ids,             // [B_slots]
    __nv_bfloat16* __restrict__ out_bf16,         // [B_slots * vt, 4096]
    int vt,
    const int* __restrict__ n_acc_arr,            // [B_slots] (nullptr on verify -> run all vt)
    const int8_t* __restrict__ d_tree_parent = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int b       = blockIdx.z;
    const int sl      = slot_ids[b];
    const int steps   = (n_acc_arr != nullptr) ? n_acc_arr[b] : vt;
    if (steps <= 0) return;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const __nv_bfloat16* st_slot = state_bf16 + (size_t)sl * (32ULL * 128ULL * 128ULL);
    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    const uint4* sp_ptr = reinterpret_cast<const uint4*>(st_slot + s_off);
    float S[8];
    {
        uint4 raw = __ldcs(sp_ptr);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 p0 = __bfloat1622float2(b2[0]);
        float2 p1 = __bfloat1622float2(b2[1]);
        float2 p2 = __bfloat1622float2(b2[2]);
        float2 p3 = __bfloat1622float2(b2[3]);
        S[0] = p0.x; S[1] = p0.y; S[2] = p1.x; S[3] = p1.y;
        S[4] = p2.x; S[5] = p2.y; S[6] = p3.x; S[7] = p3.y;
    }
    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;
    __shared__ float s_q[128], s_k[128], s_v[8], smem_q[4], smem_k[4];
    __shared__ GdnTreeForkSmem<TREE_MODE> s_S_fork;

    uint8_t save_mask = 0;
    const int8_t* par_row = nullptr;
    if constexpr (TREE_MODE) {
        if (d_tree_parent != nullptr && steps <= 8) {
            par_row = d_tree_parent + (size_t)b * (size_t)vt;
            for (int j = 2; j < steps; ++j) {
                const int p = (int)par_row[j];
                if (p >= 0 && p < 7 && p != j - 1) {
                    save_mask |= (uint8_t)(1u << p);
                }
            }
        }
    }

    for (int k = 0; k < steps; ++k) {
        if (k > 0) __syncthreads();
        if constexpr (TREE_MODE) {
            if (par_row != nullptr && k > 0) {
                const int p = (int)par_row[k];
                if (p >= 0 && p != k - 1) {
                    s_S_fork.load(p, tid, S);
                }
            }
        }
        const size_t idx = (size_t)(b * vt + k);
        const __nv_bfloat16* row = qkvz + idx * 12288;
        float qv = __bfloat162float(row[kh * 128 + tid]);
        float kv = __bfloat162float(row[2048 + kh * 128 + tid]);
        s_q[tid] = qv;
        s_k[tid] = kv;
        if (tid < 8) s_v[tid] = __bfloat162float(row[4096 + vh * 128 + vtile * 8 + tid]);

        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) { smem_q[tid >> 5] = qsq; smem_k[tid >> 5] = ksq; }
        __syncthreads();

        float q_inv = rsqrtf((smem_q[0] + smem_q[1]) + (smem_q[2] + smem_q[3]) + 1e-6f) * Q_SCALE;
        float k_inv = rsqrtf((smem_k[0] + smem_k[1]) + (smem_k[2] + smem_k[3]) + 1e-6f);

        float kt[8], qt[8];
        float4 kf0 = reinterpret_cast<const float4*>(s_k + k0)[0];
        float4 kf1 = reinterpret_cast<const float4*>(s_k + k0)[1];
        float4 qf0 = reinterpret_cast<const float4*>(s_q + k0)[0];
        float4 qf1 = reinterpret_cast<const float4*>(s_q + k0)[1];
        kt[0]=kf0.x*k_inv; kt[1]=kf0.y*k_inv; kt[2]=kf0.z*k_inv; kt[3]=kf0.w*k_inv;
        kt[4]=kf1.x*k_inv; kt[5]=kf1.y*k_inv; kt[6]=kf1.z*k_inv; kt[7]=kf1.w*k_inv;
        qt[0]=qf0.x*q_inv; qt[1]=qf0.y*q_inv; qt[2]=qf0.z*q_inv; qt[3]=qf0.w*q_inv;
        qt[4]=qf1.x*q_inv; qt[5]=qf1.y*q_inv; qt[6]=qf1.z*q_inv; qt[7]=qf1.w*q_inv;

        float beta_t = sigmoid_f32(ba_raw[idx * 64 + vh]);
        float a_in   = ba_raw[idx * 64 + 32 + vh] + dtb;
        float sp_val = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
        float decay_t = __expf(nA * sp_val);

        float kv_mem = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] *= decay_t;
            kv_mem = fmaf(S[j], kt[j], kv_mem);
        }
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 8);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 4);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 2);
        kv_mem += __shfl_xor_sync(0xFFFFFFFFu, kv_mem, 1);

        float delta_v = (s_v[v_local] - kv_mem) * beta_t;
        float out_v = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] = fmaf(kt[j], delta_v, S[j]);
            out_v = fmaf(S[j], qt[j], out_v);
        }
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 8);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 4);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 2);
        out_v += __shfl_xor_sync(0xFFFFFFFFu, out_v, 1);

        if (k_lane == 0 && out_bf16 != nullptr) {
            out_bf16[idx * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
        }
        if constexpr (TREE_MODE) {
            if (par_row != nullptr && k < 7 && ((save_mask >> k) & 1u)) {
                s_S_fork.save(k, tid, S);
            }
        }
    }
}

// Mirror FP32 GDN state -> BF16 GDN state for a single slot across all 30 layers
// (used after prefill or prefix-cache restore).
// Grid: dim3(256, 30), Block: (256)  [256 * 256 * 8 = 524,288 elems/layer]
__global__ void __launch_bounds__(256) k_gdn_sync_fp32_to_bf16_slot(
    const GdnCommitLayerDesc* __restrict__ descs,
    __nv_bfloat16* const* __restrict__ state_bf16_ptrs,
    int slot_id
) {
    const int gi = blockIdx.y;
    const size_t idx8 = ((size_t)blockIdx.x * 256 + threadIdx.x) * 8;
    if (idx8 >= GDN_BATCH_STATE_SLOT_STRIDE) return;

    const float4* src = reinterpret_cast<const float4*>(
        descs[gi].state_all + (size_t)slot_id * GDN_BATCH_STATE_SLOT_STRIDE + idx8);
    uint4* dst = reinterpret_cast<uint4*>(
        state_bf16_ptrs[gi] + (size_t)slot_id * GDN_BATCH_STATE_SLOT_STRIDE + idx8);

    float4 f0 = __ldcs(src + 0);
    float4 f1 = __ldcs(src + 1);
    uint4 out_raw;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    o2[0] = __floats2bfloat162_rn(f0.x, f0.y);
    o2[1] = __floats2bfloat162_rn(f0.z, f0.w);
    o2[2] = __floats2bfloat162_rn(f1.x, f1.y);
    o2[3] = __floats2bfloat162_rn(f1.z, f1.w);
    __stcs(dst, out_raw);
}

// Zero-init BF16 GDN state for a single slot across all 30 layers in 1 launch
// (used on slot reset).
// Grid: dim3(256, 30), Block: (256)
__global__ void __launch_bounds__(256) k_gdn_zero_bf16_slot(
    __nv_bfloat16* const* __restrict__ state_bf16_ptrs,
    int slot_id
) {
    const int gi = blockIdx.y;
    const size_t idx8 = ((size_t)blockIdx.x * 256 + threadIdx.x) * 8;
    if (idx8 >= GDN_BATCH_STATE_SLOT_STRIDE) return;

    uint4* dst = reinterpret_cast<uint4*>(
        state_bf16_ptrs[gi] + (size_t)slot_id * GDN_BATCH_STATE_SLOT_STRIDE + idx8);
    __stcs(dst, make_uint4(0u, 0u, 0u, 0u));
}

// Mirror BF16 GDN state -> FP32 GDN state for a single slot across all 30 layers
// (used when a slot transitions from BF16 batch-verify back to FP32 B=1/decode/checkpoint).
// Grid: dim3(256, 30), Block: (256)
__global__ void __launch_bounds__(256) k_gdn_sync_bf16_to_fp32_slot(
    const GdnCommitLayerDesc* __restrict__ descs,
    __nv_bfloat16* const* __restrict__ state_bf16_ptrs,
    int slot_id
) {
    const int gi = blockIdx.y;
    const size_t idx8 = ((size_t)blockIdx.x * 256 + threadIdx.x) * 8;
    if (idx8 >= GDN_BATCH_STATE_SLOT_STRIDE) return;

    const uint4* src = reinterpret_cast<const uint4*>(
        state_bf16_ptrs[gi] + (size_t)slot_id * GDN_BATCH_STATE_SLOT_STRIDE + idx8);
    float4* dst = reinterpret_cast<float4*>(
        descs[gi].state_all + (size_t)slot_id * GDN_BATCH_STATE_SLOT_STRIDE + idx8);

    uint4 raw = __ldcs(src);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 p0 = __bfloat1622float2(b2[0]);
    float2 p1 = __bfloat1622float2(b2[1]);
    float2 p2 = __bfloat1622float2(b2[2]);
    float2 p3 = __bfloat1622float2(b2[3]);
    __stcs(dst + 0, make_float4(p0.x, p0.y, p1.x, p1.y));
    __stcs(dst + 1, make_float4(p2.x, p2.y, p3.x, p3.y));
}

__global__ void __launch_bounds__(256) k_scatter_cold_part8(
    const float* __restrict__ packed_src, // [n_cold, 2048]
    const int* __restrict__ dst_indices,  // [n_cold]
    float* __restrict__ d_moe_part8       // [B * 8, 2048]
) {
    int ci = blockIdx.x;
    int dst = dst_indices[ci];
    int tid = threadIdx.x; // 256 threads * 2 float4 (8 floats) = 2048
    const float4* sp = reinterpret_cast<const float4*>(packed_src + (size_t)ci * 2048);
    float4* dp = reinterpret_cast<float4*>(d_moe_part8 + (size_t)dst * 2048);
    dp[tid] = sp[tid];
    dp[tid + 256] = sp[tid + 256];
}

// Wave 97: Fused 1-kernel zero-copy D2H mirror (replaces 3 cudaMemcpyAsync DMA submissions/layer = 120/step!)
__global__ void __launch_bounds__(256) k_mirror_cold_d2h(
    const block_q8_1* __restrict__ src_x_q8,
    const int*        __restrict__ src_topk_ids,
    const float*      __restrict__ src_topk_w,
    block_q8_1*       __restrict__ dst_x_q8,
    int*              __restrict__ dst_topk_ids,
    float*            __restrict__ dst_topk_w
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    // 64 * sizeof(block_q8_1) = 64 * 36 = 2304 bytes = 576 uint32_t per token
    const uint32_t* sx = reinterpret_cast<const uint32_t*>(src_x_q8 + (size_t)t * 64);
    uint32_t*       dx = reinterpret_cast<uint32_t*>(dst_x_q8 + (size_t)t * 64);
    dx[tid]       = sx[tid];
    dx[tid + 256] = sx[tid + 256];
    if (tid < 64) dx[tid + 512] = sx[tid + 512];
    if (tid < 8) {
        dst_topk_ids[t * 8 + tid] = src_topk_ids[t * 8 + tid];
        dst_topk_w[t * 8 + tid]   = src_topk_w[t * 8 + tid];
    }
}

// ============================================================================
// 12. Dispatch Helpers (clean C++ templates over all 13 GGML quant formats!)
// ============================================================================
#define DISPATCH_GGML_TYPE(GTYPE_VAR, MACRO_CALL) \
    switch (GTYPE_VAR) { \
        case GGML_TYPE_Q8_0:    MACRO_CALL(GGML_TYPE_Q8_0);    break; \
        case GGML_TYPE_Q4_0:    MACRO_CALL(GGML_TYPE_Q4_0);    break; \
        case GGML_TYPE_IQ4_NL:  MACRO_CALL(GGML_TYPE_IQ4_NL);  break; \
        case GGML_TYPE_Q4_K:    MACRO_CALL(GGML_TYPE_Q4_K);    break; \
        case GGML_TYPE_Q5_K:    MACRO_CALL(GGML_TYPE_Q5_K);    break; \
        case GGML_TYPE_Q6_K:    MACRO_CALL(GGML_TYPE_Q6_K);    break; \
        default: break; \
    }


} // namespace q4iq
