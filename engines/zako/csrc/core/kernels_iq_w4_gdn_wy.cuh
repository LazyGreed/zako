#pragma once
// Wave 4 Chunk-64 Schur-Complement WY Gated DeltaNet Prefill (split from kernels_iq_w4.cuh)

namespace q4iq {

// ============================================================================
// 8. Chunk-64 Schur-Complement WY Gated DeltaNet Prefill (10x faster: 53ms -> ~6ms!)
//    Adapted for GGUF V-reorder (kh = vh & 15) + F32 conv_w/conv_state/ba!
// ============================================================================
__global__ void __launch_bounds__(128) k_pf_gdn_conv1d_save_halo_iq(
    const __nv_bfloat16* __restrict__ qkvz, // [C, 12288]
    const float* __restrict__ conv_state,   // [3, 8192] F32
    float* __restrict__ halo,               // [n_chunks + 1, 3, 8192] F32
    int C, int n_chunks
) {
    int slot = blockIdx.y;
    int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    if (slot == 0) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) halo[((size_t)0 * 3 + k) * GDN_QKV_DIM + c] = conv_state[(size_t)k * GDN_QKV_DIM + c];
    } else if (slot < n_chunks) {
        int b0 = slot * 64 - 3;
        #pragma unroll
        for (int k = 0; k < 3; ++k) halo[((size_t)slot * 3 + k) * GDN_QKV_DIM + c] = __bfloat162float(qkvz[(size_t)(b0 + k) * 12288 + c]);
    } else {
        int b0 = C - 3;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int p = b0 + k;
            float v = (p < 0) ? conv_state[(size_t)(3 + p) * GDN_QKV_DIM + c]
                              : __bfloat162float(qkvz[(size_t)p * 12288 + c]);
            halo[((size_t)n_chunks * 3 + k) * GDN_QKV_DIM + c] = v;
        }
    }
}

// sm_120+/sm_121a: Fused hc_up BF16-TC GEMM ([B,256] x [8192,256]^T) + sigmoid(up)*normed 4-stream mix (+ optional Q8_1).
// Eliminates 32 MB d_hc_up write + 32 MB d_hc_up read per call (5.12 GB saved across 80 calls at B=2044!).
// Grid: ((B + 63) / 64, 64), Block: (128) -> 64 tokens x 32 dims per CTA (4 warps x 16 tokens x 4 N=8 tiles)
__global__ void __launch_bounds__(128) k_hc_up_mix_finalize_bf16tc_pf(
    const __nv_bfloat16* __restrict__ hc_down, // [B, 256]
    const __nv_bfloat16* __restrict__ W_up,    // [8192, 256] BF16 (dequantized in d_pf_W_bf16)
    const __nv_bfloat16* __restrict__ normed,  // [B, 8192]
    __nv_bfloat16* __restrict__ mixed_out,     // [B, 2048]
    block_q8_1* __restrict__ mixed_q8,         // [B, 64] (nullable)
    int B
) {
    __shared__ alignas(16) __nv_bfloat16 sX[64][72];
    __shared__ alignas(16) __nv_bfloat16 sW[32][72];

    const int b0   = blockIdx.x * 64;
    const int d0   = blockIdx.y * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int grp  = lane >> 2; // 0..7
    const int t4   = lane & 3;  // 0..3

    const int r0   = wid * 16;
    const int r_lo = r0 + grp;
    const int r_hi = r0 + grp + 8;
    const int g_lo = b0 + r_lo;
    const int g_hi = b0 + r_hi;

    float mix_lo[8] = {0,0,0,0,0,0,0,0};
    float mix_hi[8] = {0,0,0,0,0,0,0,0};

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float up[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        const __nv_bfloat16* Ws = W_up + (size_t)(s * HIDDEN_SIZE + d0) * 256;

        #pragma unroll
        for (int k0 = 0; k0 < 256; k0 += 64) {
            // Load sX[64][64]: 128 threads x 4 uint4 (8 BF16 each) = 4096 BF16
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int idx = it * 128 + tid; // 0..511 -> row = idx>>3 (0..63), col8 = idx&7 (0..7)
                int xr  = idx >> 3;
                int xc  = (idx & 7) << 3;
                int gr  = b0 + xr;
                uint4 v = (gr < B) ? *reinterpret_cast<const uint4*>(hc_down + (size_t)gr * 256 + k0 + xc)
                                   : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sX[xr][xc]) = v;
            }
            // Load sW[32][64]: 128 threads x 2 uint4 = 2048 BF16
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = it * 128 + tid; // 0..255 -> row = idx>>3 (0..31), col8 = idx&7
                int wr  = idx >> 3;
                int wc  = (idx & 7) << 3;
                *reinterpret_cast<uint4*>(&sW[wr][wc]) = *reinterpret_cast<const uint4*>(Ws + (size_t)wr * 256 + k0 + wc);
            }
            __syncthreads();

            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sX[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sX[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sX[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sX[r_hi][ko + 8 + t4 * 2]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int c_row = nt * 8 + grp;
                    uint32_t b0w = *reinterpret_cast<const uint32_t*>(&sW[c_row][ko + t4 * 2]);
                    uint32_t b1w = *reinterpret_cast<const uint32_t*>(&sW[c_row][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(up[nt][0], up[nt][1], up[nt][2], up[nt][3], a0, a1, a2, a3, b0w, b1w);
                }
            }
            __syncthreads();
        }

        if (g_lo < B) {
            const __nv_bfloat16* np = normed + (size_t)g_lo * HC_DIM + s * HIDDEN_SIZE + d0;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 fn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(np + nt * 8 + t4 * 2));
                __nv_bfloat162 u2 = __floats2bfloat162_rn(up[nt][0], up[nt][1]);
                float2 fu = __bfloat1622float2(u2);
                mix_lo[2 * nt + 0] = fmaf(sigmoid_f32(fu.x), fn.x, mix_lo[2 * nt + 0]);
                mix_lo[2 * nt + 1] = fmaf(sigmoid_f32(fu.y), fn.y, mix_lo[2 * nt + 1]);
            }
        }
        if (g_hi < B) {
            const __nv_bfloat16* np = normed + (size_t)g_hi * HC_DIM + s * HIDDEN_SIZE + d0;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 fn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(np + nt * 8 + t4 * 2));
                __nv_bfloat162 u2 = __floats2bfloat162_rn(up[nt][2], up[nt][3]);
                float2 fu = __bfloat1622float2(u2);
                mix_hi[2 * nt + 0] = fmaf(sigmoid_f32(fu.x), fn.x, mix_hi[2 * nt + 0]);
                mix_hi[2 * nt + 1] = fmaf(sigmoid_f32(fu.y), fn.y, mix_hi[2 * nt + 1]);
            }
        }
    }

    auto emit_row = [&](int g_row, const float mix[8]) {
        if (g_row >= B) return;
        __nv_bfloat16* mp = mixed_out + (size_t)g_row * HIDDEN_SIZE + d0;
        float yf[8];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            __nv_bfloat162 o2 = __floats2bfloat162_rn(mix[2 * nt + 0] * 0.25f, mix[2 * nt + 1] * 0.25f);
            *reinterpret_cast<__nv_bfloat162*>(mp + nt * 8 + t4 * 2) = o2;
            float2 qr = __bfloat1622float2(o2);
            yf[2 * nt + 0] = qr.x;
            yf[2 * nt + 1] = qr.y;
        }
        if (mixed_q8 != nullptr) {
            float amax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(yf[j]));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
            float d = amax * (1.0f / 127.0f);
            float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int sum_q = 0;
            block_q8_1* dst = mixed_q8 + (size_t)g_row * 64 + blockIdx.y;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int q0 = max(-127, min(127, __float2int_rn(yf[2 * nt + 0] * inv_d)));
                int q1 = max(-127, min(127, __float2int_rn(yf[2 * nt + 1] * inv_d)));
                sum_q += q0 + q1;
                uint16_t p16 = (uint16_t)((uint8_t)(int8_t)q0) | ((uint16_t)((uint8_t)(int8_t)q1) << 8);
                *reinterpret_cast<uint16_t*>(dst->qs + nt * 8 + t4 * 2) = p16;
            }
            sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 1);
            sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, 2);
            if (t4 == 0) dst->ds = __floats2half2_rn(d, d * (float)sum_q);
        }
    };
    emit_row(g_lo, mix_lo);
    emit_row(g_hi, mix_hi);
}

// sm_120+/sm_121a: 4-channel vectorized GDN parallel Conv1D + SiLU (uint2 BF16 loads/stores, 4x fewer transactions!)
// Grid: (16, n_chunks), Block: (128) -> 16 * 128 * 4 = 8192 channels
__global__ void __launch_bounds__(128) k_pf_gdn_conv1d_silu_par_v4_iq(
    __nv_bfloat16* __restrict__ qkvz,     // [C, 12288]
    const float* __restrict__ conv_w,     // [8192, 4] F32
    const float* __restrict__ halo,       // [n_chunks + 1, 3, 8192] F32
    float* __restrict__ conv_state,       // [3, 8192] F32
    int C, int n_chunks
) {
    int ch = blockIdx.y;
    int c4 = (blockIdx.x * 128 + threadIdx.x) * 4;
    if (c4 >= GDN_QKV_DIM) return;
    float4 cw0 = *reinterpret_cast<const float4*>(conv_w + (c4 + 0) * 4);
    float4 cw1 = *reinterpret_cast<const float4*>(conv_w + (c4 + 1) * 4);
    float4 cw2 = *reinterpret_cast<const float4*>(conv_w + (c4 + 2) * 4);
    float4 cw3 = *reinterpret_cast<const float4*>(conv_w + (c4 + 3) * 4);
    float4 h0 = *reinterpret_cast<const float4*>(halo + ((size_t)ch * 3 + 0) * GDN_QKV_DIM + c4);
    float4 h1 = *reinterpret_cast<const float4*>(halo + ((size_t)ch * 3 + 1) * GDN_QKV_DIM + c4);
    float4 h2 = *reinterpret_cast<const float4*>(halo + ((size_t)ch * 3 + 2) * GDN_QKV_DIM + c4);

    int b0 = ch * 64, b1 = min(C, b0 + 64);
    for (int b = b0; b < b1; ++b) {
        __nv_bfloat16* row = qkvz + (size_t)b * 12288 + c4;
        uint2 xv = *reinterpret_cast<const uint2*>(row);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float2 fx0 = __bfloat1622float2(x2[0]), fx1 = __bfloat1622float2(x2[1]);
        float y0 = fmaf(h0.x, cw0.x, fmaf(h1.x, cw0.y, fmaf(h2.x, cw0.z, fx0.x * cw0.w)));
        float y1 = fmaf(h0.y, cw1.x, fmaf(h1.y, cw1.y, fmaf(h2.y, cw1.z, fx0.y * cw1.w)));
        float y2 = fmaf(h0.z, cw2.x, fmaf(h1.z, cw2.y, fmaf(h2.z, cw2.z, fx1.x * cw2.w)));
        float y3 = fmaf(h0.w, cw3.x, fmaf(h1.w, cw3.y, fmaf(h2.w, cw3.z, fx1.y * cw3.w)));
        uint2 ov;
        reinterpret_cast<__nv_bfloat162*>(&ov)[0] = __floats2bfloat162_rn(silu_f32(y0), silu_f32(y1));
        reinterpret_cast<__nv_bfloat162*>(&ov)[1] = __floats2bfloat162_rn(silu_f32(y2), silu_f32(y3));
        *reinterpret_cast<uint2*>(row) = ov;
        h0 = h1; h1 = h2;
        h2 = make_float4(fx0.x, fx0.y, fx1.x, fx1.y);
    }
    if (ch == n_chunks - 1) {
        *reinterpret_cast<float4*>(conv_state + 0 * GDN_QKV_DIM + c4) = *reinterpret_cast<const float4*>(halo + ((size_t)n_chunks * 3 + 0) * GDN_QKV_DIM + c4);
        *reinterpret_cast<float4*>(conv_state + 1 * GDN_QKV_DIM + c4) = *reinterpret_cast<const float4*>(halo + ((size_t)n_chunks * 3 + 1) * GDN_QKV_DIM + c4);
        *reinterpret_cast<float4*>(conv_state + 2 * GDN_QKV_DIM + c4) = *reinterpret_cast<const float4*>(halo + ((size_t)n_chunks * 3 + 2) * GDN_QKV_DIM + c4);
    }
}

__global__ void __launch_bounds__(128) k_pf_gdn_conv1d_silu_par_iq(
    __nv_bfloat16* __restrict__ qkvz,     // [C, 12288]
    const float* __restrict__ conv_w,     // [8192, 4] F32
    const float* __restrict__ halo,       // [n_chunks + 1, 3, 8192] F32
    float* __restrict__ conv_state,       // [3, 8192] F32
    int C, int n_chunks
) {
    int ch = blockIdx.y;
    int c  = blockIdx.x * 128 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = halo[((size_t)ch * 3 + 0) * GDN_QKV_DIM + c];
    float h1 = halo[((size_t)ch * 3 + 1) * GDN_QKV_DIM + c];
    float h2 = halo[((size_t)ch * 3 + 2) * GDN_QKV_DIM + c];
    int b0 = ch * 64, b1 = min(C, b0 + 64);
    for (int b = b0; b < b1; ++b) {
        float x = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
    }
    if (ch == n_chunks - 1) {
        conv_state[0 * GDN_QKV_DIM + c] = halo[((size_t)n_chunks * 3 + 0) * GDN_QKV_DIM + c];
        conv_state[1 * GDN_QKV_DIM + c] = halo[((size_t)n_chunks * 3 + 1) * GDN_QKV_DIM + c];
        conv_state[2 * GDN_QKV_DIM + c] = halo[((size_t)n_chunks * 3 + 2) * GDN_QKV_DIM + c];
    }
}

// XOR swizzle for 64x128 BF16 SMEM tiles (zero padding -> 16,384 B/tile, 0 bank conflicts on u32/u64 reads).
__device__ __forceinline__ int wy_swz_u32(int row, int col_u32) { return col_u32 ^ ((row & 7) << 2); }
__device__ __forceinline__ int wy_swz_u64(int row, int col_u64) { return col_u64 ^ ((row & 7) << 1); }

__global__ void __launch_bounds__(128, 3) k_pf_gdn_wy_prep_iq(
    const __nv_bfloat16* __restrict__ qkvz,   // [C, 12288]
    const float* __restrict__ ba,             // [C, 64] F32
    const float* __restrict__ neg_A,          // [32]
    const float* __restrict__ dt_bias,        // [32]
    __nv_bfloat16* __restrict__ W_chunk,      // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ U_tilde,      // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ Q_scaled,     // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ K_scaled,     // [32, C_pad, 128]
    __nv_bfloat16* __restrict__ M_qk,         // [32, n_chunks, 64, 64]
    float* __restrict__ G_last,               // [32, n_chunks]
    int C, int C_pad, int n_chunks
) {
    // 32,768 B union + 512 B (s_beta, s_G) = 33,280 B/block -> 3 blocks/SM (99,840 B <= 101,376 B on sm_120a/sm_121a).
    union {
        struct { alignas(16) __nv_bfloat16 s_q[64][128]; alignas(16) __nv_bfloat16 s_k[64][128]; } qk;
        struct { alignas(16) float         s_A[64][64];  alignas(16) __nv_bfloat16 s_k2[64][128]; } ak;
        struct { alignas(16) float         s_A2[64][64]; alignas(16) float         s_T[64][64]; } inv;
        struct {
            alignas(16) __nv_bfloat16 s_T00t[32][34];
            alignas(16) __nv_bfloat16 s_T11[32][34];
            alignas(16) __nv_bfloat16 s_A10[32][34];
            alignas(16) __nv_bfloat16 s_Bt[32][34];
            alignas(16) uint8_t       pad_to_16384[16384 - 8704];
            alignas(16) float         s_T_keep[64][64];
        } schur;
        // s_Tbf at offset 0..8703 does not overlap inv.s_T (16384..32767) -> direct 1-pass F32->BF16 conversion.
        struct { alignas(16) __nv_bfloat16 s_Tbf[64][68]; alignas(16) __nv_bfloat16 s_x[64][68]; } mm;
    } __shared__ sm;
    __shared__ float s_beta[64];
    __shared__ float s_G[64];

    const int vh = blockIdx.x, ch = blockIdx.y, kh = vh & 15; // GGUF tiled V-head mapping!
    const int b0 = ch * 64, nb = min(64, C - b0);
    if (nb <= 0) return;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int grp = lane >> 2, t4 = lane & 3;
    const float nA = neg_A[vh], dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;

    for (int t = wid; t < 64; t += 4) {
        const int sw64 = wy_swz_u64(t, lane);
        if (t < nb) {
            const __nv_bfloat16* row = qkvz + (size_t)(b0 + t) * 12288;
            uint2 q2 = reinterpret_cast<const uint2*>(row + kh * 128)[lane];
            uint2 k2 = reinterpret_cast<const uint2*>(row + 2048 + kh * 128)[lane];
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
            float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
            float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
            float qsq = fmaf(qf0.x, qf0.x, fmaf(qf0.y, qf0.y, fmaf(qf1.x, qf1.x, qf1.y * qf1.y)));
            float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
            qsq = warp_reduce_sum(qsq);
            ksq = warp_reduce_sum(ksq);
            float qi = rsqrtf(qsq + 1e-6f) * Q_SCALE;
            float ki = rsqrtf(ksq + 1e-6f);
            __nv_bfloat162 qout0 = __floats2bfloat162_rn(qf0.x * qi, qf0.y * qi);
            __nv_bfloat162 qout1 = __floats2bfloat162_rn(qf1.x * qi, qf1.y * qi);
            __nv_bfloat162 kout0 = __floats2bfloat162_rn(kf0.x * ki, kf0.y * ki);
            __nv_bfloat162 kout1 = __floats2bfloat162_rn(kf1.x * ki, kf1.y * ki);
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[sw64] = make_uint2(*reinterpret_cast<uint32_t*>(&qout0), *reinterpret_cast<uint32_t*>(&qout1));
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[sw64] = make_uint2(*reinterpret_cast<uint32_t*>(&kout0), *reinterpret_cast<uint32_t*>(&kout1));
            if (lane == 0) {
                float b_raw = ba[(size_t)(b0 + t) * 64 + vh];
                float a_raw = ba[(size_t)(b0 + t) * 64 + 32 + vh];
                s_beta[t] = sigmoid_f32(b_raw);
                float sp_in = a_raw + dtb;
                float sp    = (sp_in > 20.0f) ? sp_in : log1pf(__expf(sp_in));
                s_G[t]      = nA * sp;
            }
        } else {
            reinterpret_cast<uint2*>(&sm.qk.s_q[t][0])[sw64] = make_uint2(0u, 0u);
            reinterpret_cast<uint2*>(&sm.qk.s_k[t][0])[sw64] = make_uint2(0u, 0u);
            if (lane == 0) { s_beta[t] = 0.0f; s_G[t] = 0.0f; }
        }
    }
    __syncthreads();

    // Parallel 64-element Hillis-Steele inclusive prefix sum across warps 0 & 1.
    if (tid < 64) {
        float val = (tid < nb) ? s_G[tid] : 0.0f;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float n = __shfl_up_sync(0xFFFFFFFFu, val, off);
            if (lane >= off) val += n;
        }
        s_G[tid] = val;
    }
    __syncthreads();
    if (tid >= 32 && tid < 64) {
        float val = s_G[tid] + s_G[31];
        s_G[tid] = val;
    }
    __syncthreads();
    if (tid == 0) {
        G_last[(size_t)vh * n_chunks + ch] = __expf(s_G[nb - 1]);
    }

    const float G_end = s_G[nb - 1];
    const size_t head_tok_off = (size_t)vh * C_pad + b0;

    for (int t = wid; t < 64; t += 4) {
        const int sw64 = wy_swz_u64(t, lane);
        float eg  = (t < nb) ? __expf(s_G[t]) : 0.0f;
        float egl = (t < nb) ? __expf(G_end - s_G[t]) : 0.0f;
        float be  = (t < nb) ? (s_beta[t] * eg) : 0.0f;
        uint2 q2 = reinterpret_cast<const uint2*>(&sm.qk.s_q[t][0])[sw64];
        uint2 k2 = reinterpret_cast<const uint2*>(&sm.qk.s_k[t][0])[sw64];
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
        float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
        float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
        __nv_bfloat162 qs0 = __floats2bfloat162_rn(qf0.x * eg, qf0.y * eg);
        __nv_bfloat162 qs1 = __floats2bfloat162_rn(qf1.x * eg, qf1.y * eg);
        __nv_bfloat162 ks0 = __floats2bfloat162_rn(kf0.x * egl, kf0.y * egl);
        __nv_bfloat162 ks1 = __floats2bfloat162_rn(kf1.x * egl, kf1.y * egl);
        __nv_bfloat162 kb0 = __floats2bfloat162_rn(kf0.x * be, kf0.y * be);
        __nv_bfloat162 kb1 = __floats2bfloat162_rn(kf1.x * be, kf1.y * be);
        reinterpret_cast<uint2*>(Q_scaled + (head_tok_off + t) * 128)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&qs0), *reinterpret_cast<uint32_t*>(&qs1));
        reinterpret_cast<uint2*>(K_scaled + (head_tok_off + t) * 128)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&ks0), *reinterpret_cast<uint32_t*>(&ks1));
        reinterpret_cast<uint2*>(W_chunk  + (head_tok_off + t) * 128)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&kb0), *reinterpret_cast<uint32_t*>(&kb1));
    }

    {
        const int r0 = wid * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo], G_hi = s_G[r_hi];
        __nv_bfloat16* mqk_base = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 <= r0 + 15) {
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int k32 = ki * 8 + t4;
                    uint32_t a0 = reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][0])[wy_swz_u32(r_lo, k32)];
                    uint32_t a1 = reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][0])[wy_swz_u32(r_hi, k32)];
                    uint32_t a2 = reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_lo][0])[wy_swz_u32(r_lo, k32 + 4)];
                    uint32_t a3 = reinterpret_cast<const uint32_t*>(&sm.qk.s_q[r_hi][0])[wy_swz_u32(r_hi, k32 + 4)];
                    int kr = c0 + grp;
                    uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.qk.s_k[kr][0])[wy_swz_u32(kr, k32)];
                    uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.qk.s_k[kr][0])[wy_swz_u32(kr, k32 + 4)];
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            float v0 = (r_lo < nb && col0 <= r_lo) ? (d0 * __expf(G_lo - s_G[col0])) : 0.0f;
            float v1 = (r_lo < nb && col1 <= r_lo) ? (d1 * __expf(G_lo - s_G[col1])) : 0.0f;
            float v2 = (r_hi < nb && col0 <= r_hi) ? (d2 * __expf(G_hi - s_G[col0])) : 0.0f;
            float v3 = (r_hi < nb && col1 <= r_hi) ? (d3 * __expf(G_hi - s_G[col1])) : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_lo * 64 + col0) = __floats2bfloat162_rn(v0, v1);
            *reinterpret_cast<__nv_bfloat162*>(mqk_base + r_hi * 64 + col0) = __floats2bfloat162_rn(v2, v3);
        }
    }
    __syncthreads();

    {
        const int r0 = wid * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
        const float G_lo = s_G[r_lo], G_hi = s_G[r_hi];
        const float B_lo = s_beta[r_lo], B_hi = s_beta[r_hi];
        #pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            int c0 = nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (c0 < r0 + 15) {
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int k32 = ki * 8 + t4;
                    uint32_t a0 = reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][0])[wy_swz_u32(r_lo, k32)];
                    uint32_t a1 = reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][0])[wy_swz_u32(r_hi, k32)];
                    uint32_t a2 = reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_lo][0])[wy_swz_u32(r_lo, k32 + 4)];
                    uint32_t a3 = reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[r_hi][0])[wy_swz_u32(r_hi, k32 + 4)];
                    int kr = c0 + grp;
                    uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[kr][0])[wy_swz_u32(kr, k32)];
                    uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.ak.s_k2[kr][0])[wy_swz_u32(kr, k32 + 4)];
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            sm.ak.s_A[r_lo][col0] = (r_lo < nb && col0 < r_lo) ? (B_lo * __expf(G_lo - s_G[col0]) * d0) : 0.0f;
            sm.ak.s_A[r_lo][col1] = (r_lo < nb && col1 < r_lo) ? (B_lo * __expf(G_lo - s_G[col1]) * d1) : 0.0f;
            sm.ak.s_A[r_hi][col0] = (r_hi < nb && col0 < r_hi) ? (B_hi * __expf(G_hi - s_G[col0]) * d2) : 0.0f;
            sm.ak.s_A[r_hi][col1] = (r_hi < nb && col1 < r_hi) ? (B_hi * __expf(G_hi - s_G[col1]) * d3) : 0.0f;
        }
    }
    __syncthreads();

    // 4x16 parallel block-triangular inversion (max 120 FMAs vs 496 FMAs) + 2-level BF16-TC Schur complement.
    if (tid < 64) {
        int blk16 = tid >> 4;
        int s = tid;
        int b_start = blk16 * 16;
        int b_end   = b_start + 16;
        int nb_blk  = min(b_end, nb);
        for (int t = b_start; t < s; ++t) sm.inv.s_T[t][s] = 0.0f;
        sm.inv.s_T[s][s] = (s < nb_blk) ? 1.0f : 0.0f;
        for (int t = s + 1; t < nb_blk; ++t) {
            float acc = 0.0f;
            for (int j = s; j < t; ++j) acc = fmaf(sm.inv.s_A2[t][j], sm.inv.s_T[j][s], acc);
            sm.inv.s_T[t][s] = -acc;
        }
        for (int t = max(s + 1, nb_blk); t < b_end; ++t) sm.inv.s_T[t][s] = 0.0f;
    } else {
        // Zero upper-right 32x32 + two upper-right 16x16 blocks of s_T in parallel.
        int idx0 = tid - 64;
        for (int i = idx0; i < 32 * 32; i += 64) sm.inv.s_T[i >> 5][32 + (i & 31)] = 0.0f;
        for (int i = idx0; i < 16 * 16; i += 64) {
            int r = i >> 4, c = i & 15;
            sm.inv.s_T[r][16 + c] = 0.0f;
            sm.inv.s_T[32 + r][48 + c] = 0.0f;
        }
    }
    __syncthreads();

    // Save A_big (32x32), A10_small (16x16), A32_small (16x16) to registers before reusing offset 0..16383 for schur.
    float a10_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        a10_reg[k] = sm.inv.s_A2[32 + (idx >> 5)][idx & 31];
    }
    float a10_s0 = sm.inv.s_A2[16 + (tid >> 4)][tid & 15];
    float a10_s1 = sm.inv.s_A2[16 + ((tid + 128) >> 4)][(tid + 128) & 15];
    float a32_s0 = sm.inv.s_A2[48 + (tid >> 4)][32 + (tid & 15)];
    float a32_s1 = sm.inv.s_A2[48 + ((tid + 128) >> 4)][32 + ((tid + 128) & 15)];
    __syncthreads();

    // Level-1 Schur: stage 16x16 blocks into schur[0..15] (pair 0: T10) and schur[16..31] (pair 1: T32).
    {
        int r0 = tid >> 4, c0 = tid & 15;
        int r1 = (tid + 128) >> 4, c1 = (tid + 128) & 15;
        sm.schur.s_A10[r0][c0]      = __float2bfloat16(a10_s0);
        sm.schur.s_A10[r1][c1]      = __float2bfloat16(a10_s1);
        sm.schur.s_A10[16 + r0][c0] = __float2bfloat16(a32_s0);
        sm.schur.s_A10[16 + r1][c1] = __float2bfloat16(a32_s1);

        sm.schur.s_T00t[c0][r0]      = __float2bfloat16(sm.schur.s_T_keep[r0][c0]);
        sm.schur.s_T00t[c1][r1]      = __float2bfloat16(sm.schur.s_T_keep[r1][c1]);
        sm.schur.s_T00t[16 + c0][r0] = __float2bfloat16(sm.schur.s_T_keep[32 + r0][32 + c0]);
        sm.schur.s_T00t[16 + c1][r1] = __float2bfloat16(sm.schur.s_T_keep[32 + r1][32 + c1]);

        sm.schur.s_T11[r0][c0]      = __float2bfloat16(sm.schur.s_T_keep[16 + r0][16 + c0]);
        sm.schur.s_T11[r1][c1]      = __float2bfloat16(sm.schur.s_T_keep[16 + r1][16 + c1]);
        sm.schur.s_T11[16 + r0][c0] = __float2bfloat16(sm.schur.s_T_keep[48 + r0][48 + c0]);
        sm.schur.s_T11[16 + r1][c1] = __float2bfloat16(sm.schur.s_T_keep[48 + r1][48 + c1]);
    }
    __syncthreads();

    // Warps 0,1 -> B0 = A10_s @ T00; Warps 2,3 -> B2 = A32_s @ T22 (1 MMA per warp!).
    {
        const int pair = wid >> 1;          // 0 or 1
        const int c0   = (wid & 1) * 8;     // 0 or 8
        const int r_lo = pair * 16 + grp, r_hi = r_lo + 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][t4 * 2]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][t4 * 2]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][8 + t4 * 2]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][8 + t4 * 2]);
        int br = pair * 16 + c0 + grp;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[br][t4 * 2]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[br][8 + t4 * 2]);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        int col0 = c0 + t4 * 2, col1 = col0 + 1;
        sm.schur.s_Bt[pair * 16 + col0][grp]     = __float2bfloat16(d0);
        sm.schur.s_Bt[pair * 16 + col1][grp]     = __float2bfloat16(d1);
        sm.schur.s_Bt[pair * 16 + col0][grp + 8] = __float2bfloat16(d2);
        sm.schur.s_Bt[pair * 16 + col1][grp + 8] = __float2bfloat16(d3);
    }
    __syncthreads();

    // Warps 0,1 -> T10 = -T11 @ B0; Warps 2,3 -> T32 = -T33 @ B2 (1 MMA per warp!).
    {
        const int pair = wid >> 1;
        const int c0   = (wid & 1) * 8;
        const int r_lo = pair * 16 + grp, r_hi = r_lo + 8;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][t4 * 2]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][t4 * 2]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][8 + t4 * 2]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][8 + t4 * 2]);
        int br = pair * 16 + c0 + grp;
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[br][t4 * 2]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[br][8 + t4 * 2]);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        int dst_r_lo = (pair == 0 ? 16 : 48) + grp;
        int dst_r_hi = dst_r_lo + 8;
        int dst_c0   = (pair == 0 ? 0 : 32) + c0 + t4 * 2;
        sm.schur.s_T_keep[dst_r_lo][dst_c0 + 0] = (dst_r_lo < nb) ? -d0 : 0.0f;
        sm.schur.s_T_keep[dst_r_lo][dst_c0 + 1] = (dst_r_lo < nb) ? -d1 : 0.0f;
        sm.schur.s_T_keep[dst_r_hi][dst_c0 + 0] = (dst_r_hi < nb) ? -d2 : 0.0f;
        sm.schur.s_T_keep[dst_r_hi][dst_c0 + 1] = (dst_r_hi < nb) ? -d3 : 0.0f;
    }
    __syncthreads();

    // Level-2 Schur: stage 32x32 blocks for T_big_10 = -T11_32 @ A_big_10 @ T00_32.
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        int r = idx >> 5, c = idx & 31;
        sm.schur.s_A10[r][c]  = __float2bfloat16(a10_reg[k]);
        sm.schur.s_T00t[c][r] = __float2bfloat16(sm.schur.s_T_keep[r][c]);
        sm.schur.s_T11[r][c]  = __float2bfloat16(sm.schur.s_T_keep[32 + r][32 + c]);
    }
    __syncthreads();

    {
        const int r0 = (wid >> 1) * 16, c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
        #pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_A10[r_hi][ko + 8 + t4 * 2]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T00t[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            sm.schur.s_Bt[col0][r_lo] = __float2bfloat16(d0); sm.schur.s_Bt[col1][r_lo] = __float2bfloat16(d1);
            sm.schur.s_Bt[col0][r_hi] = __float2bfloat16(d2); sm.schur.s_Bt[col1][r_hi] = __float2bfloat16(d3);
        }
    }
    __syncthreads();

    {
        const int r0 = (wid >> 1) * 16, c_base = (wid & 1) * 16;
        const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
        #pragma unroll
        for (int nc = 0; nc < 2; ++nc) {
            int c0 = c_base + nc * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_T11[r_hi][ko + 8 + t4 * 2]);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.schur.s_Bt[c0 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            sm.schur.s_T_keep[32 + r_lo][col0] = (32 + r_lo < nb) ? -d0 : 0.0f;
            sm.schur.s_T_keep[32 + r_lo][col1] = (32 + r_lo < nb) ? -d1 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col0] = (32 + r_hi < nb) ? -d2 : 0.0f;
            sm.schur.s_T_keep[32 + r_hi][col1] = (32 + r_hi < nb) ? -d3 : 0.0f;
        }
    }
    __syncthreads();

    // Direct 1-pass F32 -> BF16 conversion (s_Tbf at offset 0..8703 does not overlap inv.s_T at 16384..32767).
    for (int i = tid; i < 64 * 32; i += 128) {
        int r = i >> 5, c2 = (i & 31) * 2;
        *reinterpret_cast<__nv_bfloat162*>(&sm.mm.s_Tbf[r][c2]) = __floats2bfloat162_rn(sm.inv.s_T[r][c2], sm.inv.s_T[r][c2 + 1]);
    }
    __syncthreads();

    for (int pass = 0; pass < 2; ++pass) {
        for (int dh = 0; dh < 2; ++dh) {
            for (int t = wid; t < 64; t += 4) {
                if (pass == 0) {
                    uint2 v2 = reinterpret_cast<const uint2*>(W_chunk + (head_tok_off + t) * 128 + dh * 64)[lane >> 1];
                    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&v2);
                    int sel = (lane & 1) * 2;
                    sm.mm.s_x[lane * 2 + 0][t] = p[sel + 0];
                    sm.mm.s_x[lane * 2 + 1][t] = p[sel + 1];
                } else if (t < nb) {
                    const __nv_bfloat16* vrow = qkvz + (size_t)(b0 + t) * 12288 + 4096 + vh * 128 + dh * 64;
                    float bt = s_beta[t];
                    float2 vf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(vrow + lane * 2));
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(vf.x * bt);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(vf.y * bt);
                } else {
                    sm.mm.s_x[lane * 2 + 0][t] = __float2bfloat16(0.0f);
                    sm.mm.s_x[lane * 2 + 1][t] = __float2bfloat16(0.0f);
                }
            }
            __syncthreads();
            const int r0 = wid * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
            __nv_bfloat16* dst_base = (pass == 0) ? W_chunk : U_tilde;
            #pragma unroll
            for (int nc = 0; nc < 8; ++nc) {
                int d0 = nc * 8;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll
                for (int ki = 0; ki < 4; ++ki) {
                    int ko = ki * 16;
                    if (ko > r0 + 15) break;
                    uint32_t ta0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + t4 * 2]);
                    uint32_t ta1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + t4 * 2]);
                    uint32_t ta2 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_lo][ko + 8 + t4 * 2]);
                    uint32_t ta3 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_Tbf[r_hi][ko + 8 + t4 * 2]);
                    uint32_t xb0 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + t4 * 2]);
                    uint32_t xb1 = *reinterpret_cast<const uint32_t*>(&sm.mm.s_x[d0 + grp][ko + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(a0, a1, a2, a3, ta0, ta1, ta2, ta3, xb0, xb1);
                }
                int col = dh * 64 + d0 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_lo) * 128 + col) = __floats2bfloat162_rn(a0, a1);
                *reinterpret_cast<__nv_bfloat162*>(dst_base + (head_tok_off + r_hi) * 128 + col) = __floats2bfloat162_rn(a2, a3);
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_pf_gdn_wy_state_and_out_iq(
    const __nv_bfloat16* __restrict__ W_chunk,
    const __nv_bfloat16* __restrict__ U_tilde,
    const __nv_bfloat16* __restrict__ Q_scaled,
    const __nv_bfloat16* __restrict__ K_scaled,
    const __nv_bfloat16* __restrict__ M_qk,
    const float* __restrict__ G_last,
    const float* __restrict__ state_in,
    float* __restrict__ state_out,
    __nv_bfloat16* __restrict__ core_out,
    int C, int C_pad, int n_chunks
) {
    // 46,976 B total static SMEM (<= 48 KB cap, 2 blocks/SM = 93,952 B <= 101,376 B on sm_86/sm_120a/sm_121a).
    __shared__ alignas(16) __nv_bfloat16 s_S[2][16][132];
    __shared__ alignas(16) __nv_bfloat16 s_Ut[2][16][66];
    __shared__ alignas(16) __nv_bfloat16 s_Kt[128][66];
    // Reusable coalesced uint4 SMEM staging buffer for W_chunk [64][128], Q_scaled [64][128], and M_qk [64][64].
    // Stride 136 bf16 (72 bf16 for M) = 16-byte aligned and 4 mod 32 banks -> 0 bank conflicts on MMA reads.
    union {
        alignas(16) __nv_bfloat16 wq[64][136];
        alignas(16) __nv_bfloat16 m[64][72];
    } __shared__ s_buf;

    const int vh = blockIdx.x, tid = threadIdx.x, wid = tid >> 5;
    const int vh_loc = wid >> 2, wid4 = wid & 3, lane = tid & 31, grp = lane >> 2, t4 = lane & 3;
    const int v0 = blockIdx.y * 32 + vh_loc * 16;

    const float* st_in = state_in + ((size_t)vh * 128 + v0) * 128;
    float S[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int kc = wid4 * 32 + kt * 8 + t4 * 2;
        float2 lo = *reinterpret_cast<const float2*>(st_in + (size_t)grp * 128 + kc);
        float2 hi = *reinterpret_cast<const float2*>(st_in + (size_t)(grp + 8) * 128 + kc);
        S[kt][0] = lo.x; S[kt][1] = lo.y; S[kt][2] = hi.x; S[kt][3] = hi.y;
    }

    const size_t head_tok_base = (size_t)vh * C_pad;
    const int r0 = wid4 * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;

    auto stage_64x128 = [&](const __nv_bfloat16* src) {
        // 64 rows x 16 uint4/row = 1024 uint4 -> 256 threads x 4 coalesced uint4 loads.
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int idx = it * 256 + tid;
            int r = idx >> 4;
            int c = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_buf.wq[r][c]) =
                __ldg(reinterpret_cast<const uint4*>(src + (size_t)r * 128 + c));
        }
    };

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int b0 = ch * 64, nb = min(64, C - b0);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp][kc])     = __floats2bfloat162_rn(S[kt][0], S[kt][1]);
            *reinterpret_cast<__nv_bfloat162*>(&s_S[vh_loc][grp + 8][kc]) = __floats2bfloat162_rn(S[kt][2], S[kt][3]);
        }
        stage_64x128(W_chunk + (head_tok_base + b0) * 128);
        for (int t = wid; t < 64; t += 8) {
            uint2 k2 = __ldg(reinterpret_cast<const uint2*>(K_scaled + (head_tok_base + b0 + t) * 128) + lane);
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&k2);
            s_Kt[lane * 4 + 0][t] = kp[0]; s_Kt[lane * 4 + 1][t] = kp[1];
            s_Kt[lane * 4 + 2][t] = kp[2]; s_Kt[lane * 4 + 3][t] = kp[3];
        }
        __syncthreads();

        {
            float u0[4] = {0,0,0,0}, u1[4] = {0,0,0,0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_buf.wq[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_buf.wq[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_buf.wq[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_buf.wq[r_hi][ko + 8 + t4 * 2]);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(u0[0], u0[1], u0[2], u0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(u1[0], u1[1], u1[2], u1[3], a0, a1, a2, a3, b10, b11);
            }
            const __nv_bfloat16* ut_lo = U_tilde + (head_tok_base + b0 + r_lo) * 128 + v0;
            const __nv_bfloat16* ut_hi = U_tilde + (head_tok_base + b0 + r_hi) * 128 + v0;
            float2 tlo0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(ut_lo + t4 * 2)));
            float2 thi0 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(ut_hi + t4 * 2)));
            float2 tlo1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(ut_lo + 8 + t4 * 2)));
            float2 thi1 = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(ut_hi + 8 + t4 * 2)));
            float mlo = (r_lo < nb) ? 1.0f : 0.0f, mhi = (r_hi < nb) ? 1.0f : 0.0f;
            s_Ut[vh_loc][t4 * 2 + 0][r_lo]     = __float2bfloat16((tlo0.x - u0[0]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 1][r_lo]     = __float2bfloat16((tlo0.y - u0[1]) * mlo);
            s_Ut[vh_loc][t4 * 2 + 0][r_hi]     = __float2bfloat16((thi0.x - u0[2]) * mhi);
            s_Ut[vh_loc][t4 * 2 + 1][r_hi]     = __float2bfloat16((thi0.y - u0[3]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_lo] = __float2bfloat16((tlo1.x - u1[0]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_lo] = __float2bfloat16((tlo1.y - u1[1]) * mlo);
            s_Ut[vh_loc][8 + t4 * 2 + 0][r_hi] = __float2bfloat16((thi1.x - u1[2]) * mhi);
            s_Ut[vh_loc][8 + t4 * 2 + 1][r_hi] = __float2bfloat16((thi1.y - u1[3]) * mhi);
        }
        __syncthreads();

        if (core_out != nullptr) {
            stage_64x128(Q_scaled + (head_tok_base + b0) * 128);
            __syncthreads();
            float o0[4] = {0,0,0,0}, o1[4] = {0,0,0,0};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int ko = ki * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_buf.wq[r_lo][ko + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_buf.wq[r_hi][ko + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_buf.wq[r_lo][ko + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_buf.wq[r_hi][ko + 8 + t4 * 2]);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][grp][ko + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_S[vh_loc][8 + grp][ko + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            __syncthreads();
            // Stage M_qk [64][64] (512 uint4 -> 256 threads x 2 coalesced uint4 loads).
            const __nv_bfloat16* m_base = M_qk + ((size_t)vh * n_chunks + ch) * 64 * 64;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = it * 256 + tid;
                int r = idx >> 3;
                int c = (idx & 7) << 3;
                *reinterpret_cast<uint4*>(&s_buf.m[r][c]) =
                    __ldg(reinterpret_cast<const uint4*>(m_base + (size_t)r * 64 + c));
            }
            __syncthreads();
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                if (to > r0 + 15) break;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_buf.m[r_lo][to + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_buf.m[r_hi][to + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_buf.m[r_lo][to + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_buf.m[r_hi][to + 8 + t4 * 2]);
                uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
                uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
                uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
                uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
                mma_m16n8k16_bf16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, b10, b11);
            }
            if (r_lo < nb) {
                __nv_bfloat16* out_lo = core_out + (size_t)(b0 + r_lo) * 4096 + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_lo + t4 * 2)     = __floats2bfloat162_rn(o0[0], o0[1]);
                *reinterpret_cast<__nv_bfloat162*>(out_lo + 8 + t4 * 2) = __floats2bfloat162_rn(o1[0], o1[1]);
            }
            if (r_hi < nb) {
                __nv_bfloat16* out_hi = core_out + (size_t)(b0 + r_hi) * 4096 + vh * 128 + v0;
                *reinterpret_cast<__nv_bfloat162*>(out_hi + t4 * 2)     = __floats2bfloat162_rn(o0[2], o0[3]);
                *reinterpret_cast<__nv_bfloat162*>(out_hi + 8 + t4 * 2) = __floats2bfloat162_rn(o1[2], o1[3]);
            }
        }

        if (ch + 1 < n_chunks || state_out != nullptr) {
            float gl = G_last[(size_t)vh * n_chunks + ch];
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) { S[kt][0] *= gl; S[kt][1] *= gl; S[kt][2] *= gl; S[kt][3] *= gl; }
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][grp][to + 8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Ut[vh_loc][8 + grp][to + 8 + t4 * 2]);
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    int kr = wid4 * 32 + kt * 8 + grp;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_Kt[kr][to + t4 * 2]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_Kt[kr][to + 8 + t4 * 2]);
                    mma_m16n8k16_bf16(S[kt][0], S[kt][1], S[kt][2], S[kt][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
        float* st_out = state_out + ((size_t)vh * 128 + v0) * 128;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = wid4 * 32 + kt * 8 + t4 * 2;
            *reinterpret_cast<float2*>(st_out + (size_t)grp * 128 + kc)       = make_float2(S[kt][0], S[kt][1]);
            *reinterpret_cast<float2*>(st_out + (size_t)(grp + 8) * 128 + kc) = make_float2(S[kt][2], S[kt][3]);
        }
    }
}



// ============================================================================
// 8b. Single-Kernel Fused Chunk-64 WY Gated DeltaNet Prefill
//     Eliminates all 6 global intermediate buffers (W, U, Q, K, M_qk, G_last)
//     and algebraically factors U = T @ (beta * (V - exp(G) * (K @ S^T))),
//     removing W_chunk = T @ K_beta_g completely.
//     Grid: dim3(32, 2) = 64 CTAs (V_TILE=64/CTA), Block: 256 (8 warps).
// ============================================================================
struct FusedWySmem {
    alignas(16) __nv_bfloat16 s_k[64][128];   // 16,384 B (XOR-swizzled)
    alignas(16) float         s_beta[64];     //    256 B
    alignas(16) float         s_G[64];        //    256 B
    union {
        alignas(16) float s_A[64][64];        // 16,384 B
        struct {
            alignas(16) __nv_bfloat16 s_T00t[32][34];
            alignas(16) __nv_bfloat16 s_T11[32][34];
            alignas(16) __nv_bfloat16 s_A10[32][34];
            alignas(16) __nv_bfloat16 s_Bt[32][34];
        } schur;                              //  8,704 B
        struct {
            alignas(16) __nv_bfloat16 s_Tbf[64][68];   // 8,704 B
            alignas(16) __nv_bfloat16 s_RHSt[64][68];  // 8,704 B
        } u_mm;                               // 17,408 B
        alignas(16) __nv_bfloat16 s_q[64][128];        // 16,384 B (XOR-swizzled)
        alignas(16) __nv_bfloat16 s_Kt[128][66];       // 16,896 B
    } B;
    union {
        alignas(16) float s_T[64][64];        // 16,384 B
        struct {
            union {
                alignas(16) __nv_bfloat16 s_S[64][128]; // 16,384 B (XOR-swizzled)
                alignas(16) __nv_bfloat16 s_M[64][68];  //  8,704 B
            } sm;
            alignas(16) __nv_bfloat16 s_Ut[64][68];     //  8,704 B
        } su;                                 // 25,088 B
    } C;
};

__global__ void __launch_bounds__(256, 1) k_pf_gdn_wy_fused_iq(
    const __nv_bfloat16* __restrict__ qkvz,   // [C, 12288]
    const float* __restrict__ ba,             // [C, 64] F32
    const float* __restrict__ neg_A,          // [32]
    const float* __restrict__ dt_bias,        // [32]
    const float* __restrict__ state_in,       // [32, 128, 128]
    float* __restrict__ state_out,            // [32, 128, 128] or nullptr
    __nv_bfloat16* __restrict__ core_out,     // [C, 4096] or nullptr
    int C, int n_chunks
) {
    extern __shared__ uint8_t smem_raw[];
    FusedWySmem& sm = *reinterpret_cast<FusedWySmem*>(smem_raw);

    const int vh = blockIdx.x;
    const int kh = vh & 15;
    const int v0 = blockIdx.y * 64;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;       // 0..7
    const int lane = tid & 31;
    const int grp  = lane >> 2;      // 0..7
    const int t4   = lane & 3;       // 0..3

    const int wid_r  = wid >> 1;     // 0..3
    const int wid_c  = wid & 1;      // 0..1
    const int vh_loc = wid >> 2;     // 0..1
    const int wid4   = wid & 3;      // 0..3

    const float nA  = neg_A[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;

    // Balanced 8-warp schedule over the 20 lower-triangular (r_blk, c_blk) 16x8 tiles
    // packed in a single register (3 bytes per warp, 0xFF sentinel) -> 0 local stack spills.
    const uint32_t tri_pack =
        (wid == 0) ? (uint32_t)(((0<<3)|0) | (((3<<3)|0) << 8) | (((3<<3)|4) << 16)) :
        (wid == 1) ? (uint32_t)(((0<<3)|1) | (((3<<3)|1) << 8) | (((3<<3)|5) << 16)) :
        (wid == 2) ? (uint32_t)(((1<<3)|0) | (((3<<3)|2) << 8) | (((3<<3)|6) << 16)) :
        (wid == 3) ? (uint32_t)(((1<<3)|1) | (((3<<3)|3) << 8) | (((3<<3)|7) << 16)) :
        (wid == 4) ? (uint32_t)(((1<<3)|2) | (((2<<3)|0) << 8) | (0xFFu << 16)) :
        (wid == 5) ? (uint32_t)(((1<<3)|3) | (((2<<3)|1) << 8) | (0xFFu << 16)) :
        (wid == 6) ? (uint32_t)(((2<<3)|2) | (((2<<3)|4) << 8) | (0xFFu << 16)) :
                     (uint32_t)(((2<<3)|3) | (((2<<3)|5) << 8) | (0xFFu << 16));

    const float* st_in = state_in + ((size_t)vh * 128 + v0) * 128;
    float S[2][4][4];
    #pragma unroll
    for (int vs = 0; vs < 2; ++vs) {
        int vr_lo = (vh_loc * 2 + vs) * 16 + grp;
        int vr_hi = vr_lo + 8;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int kc = wid4 * 32 + kt * 8 + t4 * 2;
            float2 lo = *reinterpret_cast<const float2*>(st_in + (size_t)vr_lo * 128 + kc);
            float2 hi = *reinterpret_cast<const float2*>(st_in + (size_t)vr_hi * 128 + kc);
            S[vs][kt][0] = lo.x; S[vs][kt][1] = lo.y;
            S[vs][kt][2] = hi.x; S[vs][kt][3] = hi.y;
        }
    }

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int b0 = ch * 64;
        const int nb = min(64, C - b0);
        if (nb <= 0) break;

        // Step 1: Load & L2-normalize K -> sm.s_k[64][128], load beta & G.
        for (int t = wid; t < 64; t += 8) {
            const int sw64 = wy_swz_u64(t, lane);
            if (t < nb) {
                const __nv_bfloat16* row = qkvz + (size_t)(b0 + t) * 12288;
                uint2 k2 = reinterpret_cast<const uint2*>(row + 2048 + kh * 128)[lane];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
                float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
                float ksq = fmaf(kf0.x, kf0.x, fmaf(kf0.y, kf0.y, fmaf(kf1.x, kf1.x, kf1.y * kf1.y)));
                ksq = warp_reduce_sum(ksq);
                float ki = rsqrtf(ksq + 1e-6f);
                __nv_bfloat162 kout0 = __floats2bfloat162_rn(kf0.x * ki, kf0.y * ki);
                __nv_bfloat162 kout1 = __floats2bfloat162_rn(kf1.x * ki, kf1.y * ki);
                reinterpret_cast<uint2*>(&sm.s_k[t][0])[sw64] = make_uint2(
                    *reinterpret_cast<uint32_t*>(&kout0), *reinterpret_cast<uint32_t*>(&kout1));
                if (lane == 0) {
                    float b_raw = ba[(size_t)(b0 + t) * 64 + vh];
                    float a_raw = ba[(size_t)(b0 + t) * 64 + 32 + vh];
                    sm.s_beta[t] = sigmoid_f32(b_raw);
                    float sp_in = a_raw + dtb;
                    float sp    = (sp_in > 20.0f) ? sp_in : log1pf(__expf(sp_in));
                    sm.s_G[t]   = nA * sp;
                }
            } else {
                reinterpret_cast<uint2*>(&sm.s_k[t][0])[sw64] = make_uint2(0u, 0u);
                if (lane == 0) { sm.s_beta[t] = 0.0f; sm.s_G[t] = 0.0f; }
            }
        }
        __syncthreads();

        // Parallel 64-element Hillis-Steele inclusive prefix sum of s_G.
        if (tid < 64) {
            float val = (tid < nb) ? sm.s_G[tid] : 0.0f;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                float n = __shfl_up_sync(0xFFFFFFFFu, val, off);
                if (lane >= off) val += n;
            }
            sm.s_G[tid] = val;
        }
        __syncthreads();
        if (tid >= 32 && tid < 64) {
            sm.s_G[tid] = sm.s_G[tid] + sm.s_G[31];
        }
        __syncthreads();
        const float G_end = sm.s_G[nb - 1];

        // Step 2: Balanced lower-triangular A = (K @ K^T) * beta[r] * exp(G[r] - G[c]) -> sm.B.s_A.
        // Upper-triangular entries of s_A are never read by Step 3 (only lower-tri blocks are read).
        #pragma unroll
        for (int ti = 0; ti < 3; ++ti) {
            uint8_t code = (uint8_t)((tri_pack >> (ti * 8)) & 0xFFu);
            if (code == 0xFF) break;
            int r0 = (code >> 3) * 16;
            if (r0 >= nb) continue;
            int c0 = (code & 7) * 8;
            int r_lo = r0 + grp, r_hi = r0 + grp + 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int k32 = ki * 8 + t4;
                uint32_t a0 = reinterpret_cast<const uint32_t*>(&sm.s_k[r_lo][0])[wy_swz_u32(r_lo, k32)];
                uint32_t a1 = reinterpret_cast<const uint32_t*>(&sm.s_k[r_hi][0])[wy_swz_u32(r_hi, k32)];
                uint32_t a2 = reinterpret_cast<const uint32_t*>(&sm.s_k[r_lo][0])[wy_swz_u32(r_lo, k32 + 4)];
                uint32_t a3 = reinterpret_cast<const uint32_t*>(&sm.s_k[r_hi][0])[wy_swz_u32(r_hi, k32 + 4)];
                int kr = c0 + grp;
                uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.s_k[kr][0])[wy_swz_u32(kr, k32)];
                uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.s_k[kr][0])[wy_swz_u32(kr, k32 + 4)];
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            const float G_lo = sm.s_G[r_lo], G_hi = sm.s_G[r_hi];
            const float B_lo = sm.s_beta[r_lo], B_hi = sm.s_beta[r_hi];
            int col0 = c0 + t4 * 2, col1 = col0 + 1;
            sm.B.s_A[r_lo][col0] = (r_lo < nb && col0 < r_lo) ? (B_lo * __expf(G_lo - sm.s_G[col0]) * d0) : 0.0f;
            sm.B.s_A[r_lo][col1] = (r_lo < nb && col1 < r_lo) ? (B_lo * __expf(G_lo - sm.s_G[col1]) * d1) : 0.0f;
            sm.B.s_A[r_hi][col0] = (r_hi < nb && col0 < r_hi) ? (B_hi * __expf(G_hi - sm.s_G[col0]) * d2) : 0.0f;
            sm.B.s_A[r_hi][col1] = (r_hi < nb && col1 < r_hi) ? (B_hi * __expf(G_hi - sm.s_G[col1]) * d3) : 0.0f;
        }
        __syncthreads();

        // Step 3: 4x16 block-triangular inversion + 2-level BF16-TC Schur -> sm.C.s_T.
        if (tid < 64) {
            int blk16   = tid >> 4;
            int s       = tid;
            int b_start = blk16 * 16;
            int b_end   = b_start + 16;
            int nb_blk  = min(b_end, nb);
            for (int t = b_start; t < s; ++t) sm.C.s_T[t][s] = 0.0f;
            sm.C.s_T[s][s] = (s < nb_blk) ? 1.0f : 0.0f;
            for (int t = s + 1; t < nb_blk; ++t) {
                float acc = 0.0f;
                for (int j = s; j < t; ++j) acc = fmaf(sm.B.s_A[t][j], sm.C.s_T[j][s], acc);
                sm.C.s_T[t][s] = -acc;
            }
            for (int t = max(s + 1, nb_blk); t < b_end; ++t) sm.C.s_T[t][s] = 0.0f;
        } else {
            int idx0 = tid - 64;
            for (int i = idx0; i < 32 * 32; i += 192) sm.C.s_T[i >> 5][32 + (i & 31)] = 0.0f;
            for (int i = idx0; i < 16 * 16; i += 192) {
                int r = i >> 4, c = i & 15;
                sm.C.s_T[r][16 + c] = 0.0f;
                sm.C.s_T[32 + r][48 + c] = 0.0f;
            }
        }
        __syncthreads();

        if (nb > 16) {
            float a10_reg[4];
            if (nb > 32) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int idx = tid + k * 256;
                    int r_a = 32 + (idx >> 5);
                    a10_reg[k] = (r_a < nb) ? sm.B.s_A[r_a][idx & 31] : 0.0f;
                }
            }
            int r_10 = 16 + (tid >> 4);
            float a10_s = (r_10 < nb) ? sm.B.s_A[r_10][tid & 15] : 0.0f;
            int r_32 = 48 + (tid >> 4);
            float a32_s = (r_32 < nb) ? sm.B.s_A[r_32][32 + (tid & 15)] : 0.0f;
            __syncthreads();

            // Level-1 Schur: stage 16x16 blocks.
            {
                int r0 = tid >> 4, c0 = tid & 15;
                sm.B.schur.s_A10[r0][c0]       = __float2bfloat16(a10_s);
                sm.B.schur.s_A10[16 + r0][c0]  = __float2bfloat16(a32_s);
                sm.B.schur.s_T00t[c0][r0]      = __float2bfloat16(sm.C.s_T[r0][c0]);
                sm.B.schur.s_T00t[16 + c0][r0] = __float2bfloat16(sm.C.s_T[32 + r0][32 + c0]);
                sm.B.schur.s_T11[r0][c0]       = __float2bfloat16(sm.C.s_T[16 + r0][16 + c0]);
                sm.B.schur.s_T11[16 + r0][c0]  = __float2bfloat16(sm.C.s_T[48 + r0][48 + c0]);
            }
            __syncthreads();

            if (wid < 4) {
                const int pair = wid >> 1;
                const int c0   = (wid & 1) * 8;
                const int r_lo = pair * 16 + grp, r_hi = r_lo + 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_A10[r_lo][t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_A10[r_hi][t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_A10[r_lo][8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_A10[r_hi][8 + t4 * 2]);
                int br = pair * 16 + c0 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T00t[br][t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T00t[br][8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                int col0 = c0 + t4 * 2, col1 = col0 + 1;
                sm.B.schur.s_Bt[pair * 16 + col0][grp]     = __float2bfloat16(d0);
                sm.B.schur.s_Bt[pair * 16 + col1][grp]     = __float2bfloat16(d1);
                sm.B.schur.s_Bt[pair * 16 + col0][grp + 8] = __float2bfloat16(d2);
                sm.B.schur.s_Bt[pair * 16 + col1][grp + 8] = __float2bfloat16(d3);
            }
            __syncthreads();

            if (wid < 4) {
                const int pair = wid >> 1;
                const int c0   = (wid & 1) * 8;
                const int r_lo = pair * 16 + grp, r_hi = r_lo + 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T11[r_lo][t4 * 2]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T11[r_hi][t4 * 2]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T11[r_lo][8 + t4 * 2]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T11[r_hi][8 + t4 * 2]);
                int br = pair * 16 + c0 + grp;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_Bt[br][t4 * 2]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_Bt[br][8 + t4 * 2]);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                int dst_r_lo = (pair == 0 ? 16 : 48) + grp;
                int dst_r_hi = dst_r_lo + 8;
                int dst_c0   = (pair == 0 ? 0 : 32) + c0 + t4 * 2;
                sm.C.s_T[dst_r_lo][dst_c0 + 0] = (dst_r_lo < nb) ? -d0 : 0.0f;
                sm.C.s_T[dst_r_lo][dst_c0 + 1] = (dst_r_lo < nb) ? -d1 : 0.0f;
                sm.C.s_T[dst_r_hi][dst_c0 + 0] = (dst_r_hi < nb) ? -d2 : 0.0f;
                sm.C.s_T[dst_r_hi][dst_c0 + 1] = (dst_r_hi < nb) ? -d3 : 0.0f;
            }
            __syncthreads();

            if (nb > 32) {
                // Level-2 Schur: stage 32x32 blocks (all 256 threads).
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int idx = tid + k * 256;
                    int r = idx >> 5, c = idx & 31;
                    sm.B.schur.s_A10[r][c]  = __float2bfloat16(a10_reg[k]);
                    sm.B.schur.s_T00t[c][r] = __float2bfloat16(sm.C.s_T[r][c]);
                    sm.B.schur.s_T11[r][c]  = __float2bfloat16(sm.C.s_T[32 + r][32 + c]);
                }
                __syncthreads();

                {
                    const int r0 = vh_loc * 16, c0 = wid4 * 8;
                    const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma unroll
                    for (int ki = 0; ki < 2; ++ki) {
                        int ko = ki * 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_A10[r_lo][ko + t4 * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_A10[r_hi][ko + t4 * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_A10[r_lo][ko + 8 + t4 * 2]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_A10[r_hi][ko + 8 + t4 * 2]);
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T00t[c0 + grp][ko + t4 * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T00t[c0 + grp][ko + 8 + t4 * 2]);
                        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                    int col0 = c0 + t4 * 2, col1 = col0 + 1;
                    sm.B.schur.s_Bt[col0][r_lo] = __float2bfloat16(d0);
                    sm.B.schur.s_Bt[col1][r_lo] = __float2bfloat16(d1);
                    sm.B.schur.s_Bt[col0][r_hi] = __float2bfloat16(d2);
                    sm.B.schur.s_Bt[col1][r_hi] = __float2bfloat16(d3);
                }
                __syncthreads();

                {
                    const int r0 = vh_loc * 16, c0 = wid4 * 8;
                    const int r_lo = r0 + grp, r_hi = r0 + grp + 8;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma unroll
                    for (int ki = 0; ki < 2; ++ki) {
                        int ko = ki * 16;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T11[r_lo][ko + t4 * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T11[r_hi][ko + t4 * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T11[r_lo][ko + 8 + t4 * 2]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_T11[r_hi][ko + 8 + t4 * 2]);
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_Bt[c0 + grp][ko + t4 * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.B.schur.s_Bt[c0 + grp][ko + 8 + t4 * 2]);
                        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                    int col0 = c0 + t4 * 2, col1 = col0 + 1;
                    sm.C.s_T[32 + r_lo][col0] = (32 + r_lo < nb) ? -d0 : 0.0f;
                    sm.C.s_T[32 + r_lo][col1] = (32 + r_lo < nb) ? -d1 : 0.0f;
                    sm.C.s_T[32 + r_hi][col0] = (32 + r_hi < nb) ? -d2 : 0.0f;
                    sm.C.s_T[32 + r_hi][col1] = (32 + r_hi < nb) ? -d3 : 0.0f;
                }
                __syncthreads();
            }
        }

        // Step 4: Convert sm.C.s_T (F32) -> sm.B.u_mm.s_Tbf[64][68] (BF16).
        for (int i = tid; i < 64 * 32; i += 256) {
            int r = i >> 5, c2 = (i & 31) * 2;
            float t0 = (r < nb) ? sm.C.s_T[r][c2]     : 0.0f;
            float t1 = (r < nb) ? sm.C.s_T[r][c2 + 1] : 0.0f;
            *reinterpret_cast<__nv_bfloat162*>(&sm.B.u_mm.s_Tbf[r][c2]) = __floats2bfloat162_rn(t0, t1);
        }
        __syncthreads();

        // Step 5: Stage S (from FP32 regs) -> sm.C.su.sm.s_S[64][128] (BF16, XOR-swizzled).
        #pragma unroll
        for (int vs = 0; vs < 2; ++vs) {
            int vr_lo = (vh_loc * 2 + vs) * 16 + grp;
            int vr_hi = vr_lo + 8;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int col_u32 = wid4 * 16 + kt * 4 + t4;
                __nv_bfloat162 lo_bf = __floats2bfloat162_rn(S[vs][kt][0], S[vs][kt][1]);
                __nv_bfloat162 hi_bf = __floats2bfloat162_rn(S[vs][kt][2], S[vs][kt][3]);
                reinterpret_cast<uint32_t*>(&sm.C.su.sm.s_S[vr_lo][0])[wy_swz_u32(vr_lo, col_u32)] =
                    *reinterpret_cast<uint32_t*>(&lo_bf);
                reinterpret_cast<uint32_t*>(&sm.C.su.sm.s_S[vr_hi][0])[wy_swz_u32(vr_hi, col_u32)] =
                    *reinterpret_cast<uint32_t*>(&hi_bf);
            }
        }
        __syncthreads();

        // Step 6: Compute RHS = beta * (V - exp(G) * (K @ S^T)) -> sm.B.u_mm.s_RHSt[v][t].
        {
            const int r0 = wid_r * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
            const int v_base = wid_c * 32;
            if (r0 < nb) {
                const float eg_lo = (r_lo < nb) ? __expf(sm.s_G[r_lo]) : 0.0f;
                const float eg_hi = (r_hi < nb) ? __expf(sm.s_G[r_hi]) : 0.0f;
                const float b_lo  = (r_lo < nb) ? sm.s_beta[r_lo] : 0.0f;
                const float b_hi  = (r_hi < nb) ? sm.s_beta[r_hi] : 0.0f;
                const __nv_bfloat16* vrow_lo = (r_lo < nb)
                    ? (qkvz + (size_t)(b0 + r_lo) * 12288 + 4096 + vh * 128 + v0) : nullptr;
                const __nv_bfloat16* vrow_hi = (r_hi < nb)
                    ? (qkvz + (size_t)(b0 + r_hi) * 12288 + 4096 + vh * 128 + v0) : nullptr;
                #pragma unroll
                for (int nc = 0; nc < 4; ++nc) {
                    int vc = v_base + nc * 8;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    #pragma unroll
                    for (int ki = 0; ki < 8; ++ki) {
                        int k32 = ki * 8 + t4;
                        uint32_t a0 = reinterpret_cast<const uint32_t*>(&sm.s_k[r_lo][0])[wy_swz_u32(r_lo, k32)];
                        uint32_t a1 = reinterpret_cast<const uint32_t*>(&sm.s_k[r_hi][0])[wy_swz_u32(r_hi, k32)];
                        uint32_t a2 = reinterpret_cast<const uint32_t*>(&sm.s_k[r_lo][0])[wy_swz_u32(r_lo, k32 + 4)];
                        uint32_t a3 = reinterpret_cast<const uint32_t*>(&sm.s_k[r_hi][0])[wy_swz_u32(r_hi, k32 + 4)];
                        int vr = vc + grp;
                        uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.C.su.sm.s_S[vr][0])[wy_swz_u32(vr, k32)];
                        uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.C.su.sm.s_S[vr][0])[wy_swz_u32(vr, k32 + 4)];
                        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                    int col0 = vc + t4 * 2, col1 = col0 + 1;
                    if (vrow_lo != nullptr) {
                        float2 vf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(vrow_lo + col0)));
                        sm.B.u_mm.s_RHSt[col0][r_lo] = __float2bfloat16(b_lo * (vf.x - eg_lo * d0));
                        sm.B.u_mm.s_RHSt[col1][r_lo] = __float2bfloat16(b_lo * (vf.y - eg_lo * d1));
                    } else {
                        sm.B.u_mm.s_RHSt[col0][r_lo] = __float2bfloat16(0.0f);
                        sm.B.u_mm.s_RHSt[col1][r_lo] = __float2bfloat16(0.0f);
                    }
                    if (vrow_hi != nullptr) {
                        float2 vf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(vrow_hi + col0)));
                        sm.B.u_mm.s_RHSt[col0][r_hi] = __float2bfloat16(b_hi * (vf.x - eg_hi * d2));
                        sm.B.u_mm.s_RHSt[col1][r_hi] = __float2bfloat16(b_hi * (vf.y - eg_hi * d3));
                    } else {
                        sm.B.u_mm.s_RHSt[col0][r_hi] = __float2bfloat16(0.0f);
                        sm.B.u_mm.s_RHSt[col1][r_hi] = __float2bfloat16(0.0f);
                    }
                }
            }
        }
        __syncthreads();

        // Step 7: Compute U = Tbf @ RHS -> sm.C.su.s_Ut[v][t].
        {
            const int r0 = wid_r * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
            const int v_base = wid_c * 32;
            if (r0 < nb) {
                const float mlo = (r_lo < nb) ? 1.0f : 0.0f;
                const float mhi = (r_hi < nb) ? 1.0f : 0.0f;
                #pragma unroll
                for (int nc = 0; nc < 4; ++nc) {
                    int vc = v_base + nc * 8;
                    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                    #pragma unroll
                    for (int ki = 0; ki < 4; ++ki) {
                        int ko = ki * 16;
                        if (ko > r0 + 15) break;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.B.u_mm.s_Tbf[r_lo][ko + t4 * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.B.u_mm.s_Tbf[r_hi][ko + t4 * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.B.u_mm.s_Tbf[r_lo][ko + 8 + t4 * 2]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.B.u_mm.s_Tbf[r_hi][ko + 8 + t4 * 2]);
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.B.u_mm.s_RHSt[vc + grp][ko + t4 * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.B.u_mm.s_RHSt[vc + grp][ko + 8 + t4 * 2]);
                        mma_m16n8k16_bf16(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);
                    }
                    int col0 = vc + t4 * 2, col1 = col0 + 1;
                    sm.C.su.s_Ut[col0][r_lo] = __float2bfloat16(u0 * mlo);
                    sm.C.su.s_Ut[col1][r_lo] = __float2bfloat16(u1 * mlo);
                    sm.C.su.s_Ut[col0][r_hi] = __float2bfloat16(u2 * mhi);
                    sm.C.su.s_Ut[col1][r_hi] = __float2bfloat16(u3 * mhi);
                }
            }
        }
        __syncthreads();

        // Step 8: Output O = (Q @ S^T) * exp(G) + M_qk @ U -> core_out.
        if (core_out != nullptr) {
            for (int t = wid; t < 64; t += 8) {
                const int sw64 = wy_swz_u64(t, lane);
                if (t < nb) {
                    const __nv_bfloat16* row = qkvz + (size_t)(b0 + t) * 12288;
                    uint2 q2 = reinterpret_cast<const uint2*>(row + kh * 128)[lane];
                    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q2);
                    float2 qf0 = __bfloat1622float2(qp[0]), qf1 = __bfloat1622float2(qp[1]);
                    float qsq = fmaf(qf0.x, qf0.x, fmaf(qf0.y, qf0.y, fmaf(qf1.x, qf1.x, qf1.y * qf1.y)));
                    qsq = warp_reduce_sum(qsq);
                    float qi = rsqrtf(qsq + 1e-6f) * Q_SCALE;
                    __nv_bfloat162 qout0 = __floats2bfloat162_rn(qf0.x * qi, qf0.y * qi);
                    __nv_bfloat162 qout1 = __floats2bfloat162_rn(qf1.x * qi, qf1.y * qi);
                    reinterpret_cast<uint2*>(&sm.B.s_q[t][0])[sw64] = make_uint2(
                        *reinterpret_cast<uint32_t*>(&qout0), *reinterpret_cast<uint32_t*>(&qout1));
                } else {
                    reinterpret_cast<uint2*>(&sm.B.s_q[t][0])[sw64] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            const int r0 = wid_r * 16, r_lo = r0 + grp, r_hi = r0 + grp + 8;
            const int v_base = wid_c * 32;
            float o[4][4];
            if (r0 < nb) {
                const float eg_lo = (r_lo < nb) ? __expf(sm.s_G[r_lo]) : 0.0f;
                const float eg_hi = (r_hi < nb) ? __expf(sm.s_G[r_hi]) : 0.0f;
                #pragma unroll
                for (int nc = 0; nc < 4; ++nc) {
                    int vc = v_base + nc * 8;
                    float a_acc0 = 0.0f, a_acc1 = 0.0f, a_acc2 = 0.0f, a_acc3 = 0.0f;
                    #pragma unroll
                    for (int ki = 0; ki < 8; ++ki) {
                        int k32 = ki * 8 + t4;
                        uint32_t a0 = reinterpret_cast<const uint32_t*>(&sm.B.s_q[r_lo][0])[wy_swz_u32(r_lo, k32)];
                        uint32_t a1 = reinterpret_cast<const uint32_t*>(&sm.B.s_q[r_hi][0])[wy_swz_u32(r_hi, k32)];
                        uint32_t a2 = reinterpret_cast<const uint32_t*>(&sm.B.s_q[r_lo][0])[wy_swz_u32(r_lo, k32 + 4)];
                        uint32_t a3 = reinterpret_cast<const uint32_t*>(&sm.B.s_q[r_hi][0])[wy_swz_u32(r_hi, k32 + 4)];
                        int vr = vc + grp;
                        uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.C.su.sm.s_S[vr][0])[wy_swz_u32(vr, k32)];
                        uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.C.su.sm.s_S[vr][0])[wy_swz_u32(vr, k32 + 4)];
                        mma_m16n8k16_bf16(a_acc0, a_acc1, a_acc2, a_acc3, a0, a1, a2, a3, b0, b1);
                    }
                    o[nc][0] = a_acc0 * eg_lo;
                    o[nc][1] = a_acc1 * eg_lo;
                    o[nc][2] = a_acc2 * eg_hi;
                    o[nc][3] = a_acc3 * eg_hi;
                }
            }
            __syncthreads();

            // 8c: Balanced lower-triangular M_qk = (Q @ K^T) * exp(G[r] - G[c]) -> sm.C.su.sm.s_M[64][68].
            #pragma unroll
            for (int ti = 0; ti < 3; ++ti) {
                uint8_t code = (uint8_t)((tri_pack >> (ti * 8)) & 0xFFu);
                if (code == 0xFF) break;
                int tr0 = (code >> 3) * 16;
                if (tr0 >= nb) continue;
                int c0 = (code & 7) * 8;
                int tr_lo = tr0 + grp, tr_hi = tr0 + grp + 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int k32 = ki * 8 + t4;
                    uint32_t a0 = reinterpret_cast<const uint32_t*>(&sm.B.s_q[tr_lo][0])[wy_swz_u32(tr_lo, k32)];
                    uint32_t a1 = reinterpret_cast<const uint32_t*>(&sm.B.s_q[tr_hi][0])[wy_swz_u32(tr_hi, k32)];
                    uint32_t a2 = reinterpret_cast<const uint32_t*>(&sm.B.s_q[tr_lo][0])[wy_swz_u32(tr_lo, k32 + 4)];
                    uint32_t a3 = reinterpret_cast<const uint32_t*>(&sm.B.s_q[tr_hi][0])[wy_swz_u32(tr_hi, k32 + 4)];
                    int kr = c0 + grp;
                    uint32_t b0 = reinterpret_cast<const uint32_t*>(&sm.s_k[kr][0])[wy_swz_u32(kr, k32)];
                    uint32_t b1 = reinterpret_cast<const uint32_t*>(&sm.s_k[kr][0])[wy_swz_u32(kr, k32 + 4)];
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                const float G_lo = sm.s_G[tr_lo], G_hi = sm.s_G[tr_hi];
                int col0 = c0 + t4 * 2, col1 = col0 + 1;
                float v0_m = (tr_lo < nb && col0 <= tr_lo) ? (d0 * __expf(G_lo - sm.s_G[col0])) : 0.0f;
                float v1_m = (tr_lo < nb && col1 <= tr_lo) ? (d1 * __expf(G_lo - sm.s_G[col1])) : 0.0f;
                float v2_m = (tr_hi < nb && col0 <= tr_hi) ? (d2 * __expf(G_hi - sm.s_G[col0])) : 0.0f;
                float v3_m = (tr_hi < nb && col1 <= tr_hi) ? (d3 * __expf(G_hi - sm.s_G[col1])) : 0.0f;
                *reinterpret_cast<__nv_bfloat162*>(&sm.C.su.sm.s_M[tr_lo][col0]) = __floats2bfloat162_rn(v0_m, v1_m);
                *reinterpret_cast<__nv_bfloat162*>(&sm.C.su.sm.s_M[tr_hi][col0]) = __floats2bfloat162_rn(v2_m, v3_m);
            }
            __syncthreads();

            // 8d: o += M_qk @ U and write core_out.
            if (r0 < nb) {
                #pragma unroll
                for (int nc = 0; nc < 4; ++nc) {
                    int vc = v_base + nc * 8;
                    #pragma unroll
                    for (int ti = 0; ti < 4; ++ti) {
                        int to = ti * 16;
                        if (to > r0 + 15) break;
                        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.C.su.sm.s_M[r_lo][to + t4 * 2]);
                        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.C.su.sm.s_M[r_hi][to + t4 * 2]);
                        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.C.su.sm.s_M[r_lo][to + 8 + t4 * 2]);
                        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.C.su.sm.s_M[r_hi][to + 8 + t4 * 2]);
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.C.su.s_Ut[vc + grp][to + t4 * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.C.su.s_Ut[vc + grp][to + 8 + t4 * 2]);
                        mma_m16n8k16_bf16(o[nc][0], o[nc][1], o[nc][2], o[nc][3], a0, a1, a2, a3, b0, b1);
                    }
                    int col = v0 + vc + t4 * 2;
                    if (r_lo < nb) {
                        *reinterpret_cast<__nv_bfloat162*>(core_out + (size_t)(b0 + r_lo) * 4096 + vh * 128 + col) =
                            __floats2bfloat162_rn(o[nc][0], o[nc][1]);
                    }
                    if (r_hi < nb) {
                        *reinterpret_cast<__nv_bfloat162*>(core_out + (size_t)(b0 + r_hi) * 4096 + vh * 128 + col) =
                            __floats2bfloat162_rn(o[nc][2], o[nc][3]);
                    }
                }
            }
        }

        // Step 9: State update S = G_last * S + U^T @ K_scaled.
        if (ch + 1 < n_chunks || state_out != nullptr) {
            const int nb_pad16 = (nb + 15) & ~15;
            for (int t = wid; t < nb_pad16; t += 8) {
                const int sw64 = wy_swz_u64(t, lane);
                float egl = (t < nb) ? __expf(G_end - sm.s_G[t]) : 0.0f;
                uint2 k2 = reinterpret_cast<const uint2*>(&sm.s_k[t][0])[sw64];
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&k2);
                float2 kf0 = __bfloat1622float2(kp[0]), kf1 = __bfloat1622float2(kp[1]);
                sm.B.s_Kt[lane * 4 + 0][t] = __float2bfloat16(kf0.x * egl);
                sm.B.s_Kt[lane * 4 + 1][t] = __float2bfloat16(kf0.y * egl);
                sm.B.s_Kt[lane * 4 + 2][t] = __float2bfloat16(kf1.x * egl);
                sm.B.s_Kt[lane * 4 + 3][t] = __float2bfloat16(kf1.y * egl);
            }
            __syncthreads();

            const float gl = __expf(G_end);
            #pragma unroll
            for (int vs = 0; vs < 2; ++vs) {
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    S[vs][kt][0] *= gl; S[vs][kt][1] *= gl;
                    S[vs][kt][2] *= gl; S[vs][kt][3] *= gl;
                }
            }
            #pragma unroll
            for (int ti = 0; ti < 4; ++ti) {
                int to = ti * 16;
                if (to >= nb) break;
                #pragma unroll
                for (int vs = 0; vs < 2; ++vs) {
                    int vr = (vh_loc * 2 + vs) * 16;
                    uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.C.su.s_Ut[vr + grp][to + t4 * 2]);
                    uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.C.su.s_Ut[vr + 8 + grp][to + t4 * 2]);
                    uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.C.su.s_Ut[vr + grp][to + 8 + t4 * 2]);
                    uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.C.su.s_Ut[vr + 8 + grp][to + 8 + t4 * 2]);
                    #pragma unroll
                    for (int kt = 0; kt < 4; ++kt) {
                        int kr = wid4 * 32 + kt * 8 + grp;
                        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.B.s_Kt[kr][to + t4 * 2]);
                        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.B.s_Kt[kr][to + 8 + t4 * 2]);
                        mma_m16n8k16_bf16(S[vs][kt][0], S[vs][kt][1], S[vs][kt][2], S[vs][kt][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
        float* st_out = state_out + ((size_t)vh * 128 + v0) * 128;
        #pragma unroll
        for (int vs = 0; vs < 2; ++vs) {
            int vr_lo = (vh_loc * 2 + vs) * 16 + grp;
            int vr_hi = vr_lo + 8;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int kc = wid4 * 32 + kt * 8 + t4 * 2;
                *reinterpret_cast<float2*>(st_out + (size_t)vr_lo * 128 + kc) = make_float2(S[vs][kt][0], S[vs][kt][1]);
                *reinterpret_cast<float2*>(st_out + (size_t)vr_hi * 128 + kc) = make_float2(S[vs][kt][2], S[vs][kt][3]);
            }
        }
    }
}

// Empirical crossover on sm_120a (RTX 5070 Ti): fused single-kernel wins for C <= 128
// (n_chunks <= 2, eliminates 2nd kernel launch + 6 global intermediate buffers);
// 2-kernel split wins for C > 128 (prep parallelizes across 32*n_chunks CTAs at 3 blks/SM).
constexpr int kWyFusedMaxTokens = 128;

inline void launch_pf_gdn_wy_fused_iq(
    const __nv_bfloat16* qkvz,
    const float* ba,
    const float* neg_A,
    const float* dt_bias,
    const float* state_in,
    float* state_out,
    __nv_bfloat16* core_out,
    int C, int n_chunks,
    cudaStream_t stream = 0
) {
    static int configured_dev = -1;
    int dev = 0;
    cudaGetDevice(&dev);
    if (configured_dev != dev) {
        cudaFuncSetAttribute(k_pf_gdn_wy_fused_iq,
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(FusedWySmem));
        configured_dev = dev;
    }
    k_pf_gdn_wy_fused_iq<<<dim3(32, 2), 256, sizeof(FusedWySmem), stream>>>(
        qkvz, ba, neg_A, dt_bias, state_in, state_out, core_out, C, n_chunks);
}

} // namespace q4iq
