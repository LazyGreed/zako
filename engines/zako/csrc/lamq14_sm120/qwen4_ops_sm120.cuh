#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>

namespace lamq {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// ============================================================================
// 1. Qwen4 (1 + weight) RMSNorm (plain or grouped)
//    x: [N_groups, G] bf16, w: [W_mod * G] bf16, y: [N_groups, G] bf16
//    1 block per group, blockDim.x = 256 (works for G = 128, 256, 2048, 4096)
// ============================================================================
__global__ void qwen4_rms_norm_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int n_groups, int G, int w_mod, float eps
) {
    int g = blockIdx.x;
    if (g >= n_groups) return;
    const __nv_bfloat16* xg = x + (int64_t)g * G;
    __nv_bfloat16* yg = y + (int64_t)g * G;
    const __nv_bfloat16* wg = w + (int64_t)(g % w_mod) * G;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < G; i += blockDim.x) {
        float v = __bfloat162float(xg[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    // Block reduce
    __shared__ float s_red[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) sum_sq += __shfl_down_sync(0xffffffffu, sum_sq, s);
    if (lane == 0) s_red[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
        if (lane == 0) s_red[0] = rsqrtf(v / (float)G + eps);
    }
    __syncthreads();
    float inv_rms = s_red[0];

    for (int i = threadIdx.x; i < G; i += blockDim.x) {
        float v = __bfloat162float(xg[i]) * inv_rms;
        float wf = 1.0f + __bfloat162float(wg[i]);
        yg[i] = __float2bfloat16(v * wf);
    }
}

// ============================================================================
// 2. Hyper-Connection ops: silu_div, hc_mix_and_inj, hc_combine
// ============================================================================
__global__ void qwen4_silu_div_sm120_kernel(
    const float* __restrict__ x, // [N] fp32 (from linear out)
    __nv_bfloat16* __restrict__ y, // [N] bf16
    int N, float inv_c
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = x[i] * inv_c;
        y[i] = __float2bfloat16(silu_f32(v));
    }
}

__global__ void qwen4_silu_div_bf16_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int N, float inv_c
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = __bfloat162float(x[i]) * inv_c;
        y[i] = __float2bfloat16(silu_f32(v));
    }
}

// h_norm: [T, C*H] bf16, up_out: [T, C*H] (fp32 or bf16), inj_raw: [T, C] bf16 (or nullptr)
// -> mixed: [T, H] bf16, inj: [T, C] bf16 (if inj_raw != nullptr)
template <typename Tup>
__global__ void qwen4_hc_mix_inj_sm120_kernel(
    const __nv_bfloat16* __restrict__ h_norm,
    const Tup* __restrict__ up_out,
    const __nv_bfloat16* __restrict__ inj_raw,
    __nv_bfloat16* __restrict__ mixed,
    __nv_bfloat16* __restrict__ inj_out,
    int T, int C, int H
) {
    int tok = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= T || col >= H) return;
    float inv_c = 1.0f / (float)C;
    float acc = 0.0f;
    const __nv_bfloat16* hn = h_norm + (int64_t)tok * C * H;
    const Tup* uo = up_out + (int64_t)tok * C * H;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < C) {
            float u;
            if constexpr (sizeof(Tup) == 2) u = __bfloat162float(uo[c * H + col]);
            else u = (float)uo[c * H + col];
            float hv = __bfloat162float(hn[c * H + col]);
            acc = fmaf(sigmoid_f32(u), hv, acc);
        }
    }
    mixed[(int64_t)tok * H + col] = __float2bfloat16(acc * inv_c);
    if (inj_raw != nullptr && blockIdx.x == 0 && threadIdx.x < C) {
        float ir = __bfloat162float(inj_raw[(int64_t)tok * C + threadIdx.x]);
        inj_out[(int64_t)tok * C + threadIdx.x] = __float2bfloat16(2.0f * sigmoid_f32(ir * inv_c));
    }
}

// h_out[tok, c, col] = h_in[tok, c, col] + inj[tok, c] * delta[tok, col]
__global__ void qwen4_hc_combine_sm120_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ inj,
    __nv_bfloat16* __restrict__ h_out,
    int T, int C, int H
) {
    int tok = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= T || col >= H) return;
    float d = __bfloat162float(delta[(int64_t)tok * H + col]);
    const __nv_bfloat16* hi = h_in + (int64_t)tok * C * H;
    __nv_bfloat16* ho = h_out + (int64_t)tok * C * H;
    const __nv_bfloat16* ij = inj + (int64_t)tok * C;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < C) {
            float hv = __bfloat162float(hi[c * H + col]);
            float iv = __bfloat162float(ij[c]);
            ho[c * H + col] = __float2bfloat16(fmaf(iv, d, hv));
        }
    }
}

// ============================================================================
// 3. GatedDeltaNet (GDN) T=1 Decode (2 fused kernels, 100% CUDA-Graph safe!)
//    Kernel A: conv1d (kernel=4, groups=8192) + ring shift + SiLU
//    Kernel B: L2-norm q/k + beta/g + delta-rule recurrence on S[32,128,128] + gated RMSNorm
// ============================================================================
__global__ void qwen4_gdn_conv1d_t1_sm120_kernel(
    __nv_bfloat16* __restrict__ conv_state, // [3, 8192] bf16 (updated in place)
    const __nv_bfloat16* __restrict__ qkv,  // [8192] bf16
    const __nv_bfloat16* __restrict__ w,    // [8192, 4] bf16
    __nv_bfloat16* __restrict__ conv_out,   // [8192] bf16
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = __bfloat162float(conv_state[0 * C + c]);
    float s1 = __bfloat162float(conv_state[1 * C + c]);
    float s2 = __bfloat162float(conv_state[2 * C + c]);
    float x3 = __bfloat162float(qkv[c]);

    // Load 4 bf16 weights in 1 coalesced 8-byte uint2 load instead of 4 scalar loads
    uint2 w4 = reinterpret_cast<const uint2*>(w + c * 4)[0];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float acc = s0 * wf0.x
              + s1 * wf0.y
              + s2 * wf1.x
              + x3 * wf1.y;

    // Shift ring state
    conv_state[0 * C + c] = __float2bfloat16(s1);
    conv_state[1 * C + c] = __float2bfloat16(s2);
    conv_state[2 * C + c] = __float2bfloat16(x3);

    conv_out[c] = __float2bfloat16(silu_f32(acc));
}

struct GdnBatchPtrs {
    void* p[16];
};

__global__ void qwen4_gdn_conv1d_t1_batch_sm120_kernel(
    GdnBatchPtrs conv_states,               // T x [3, 8192] bf16 (updated in place)
    const __nv_bfloat16* __restrict__ qkv,  // [T, 8192] bf16
    const __nv_bfloat16* __restrict__ w,    // [8192, 4] bf16
    __nv_bfloat16* __restrict__ conv_out,   // [T, 8192] bf16
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C) return;
    __nv_bfloat16* conv_state = static_cast<__nv_bfloat16*>(conv_states.p[b]);
    const __nv_bfloat16* qkv_b = qkv + (size_t)b * C;
    __nv_bfloat16* out_b = conv_out + (size_t)b * C;

    float s0 = __bfloat162float(conv_state[0 * C + c]);
    float s1 = __bfloat162float(conv_state[1 * C + c]);
    float s2 = __bfloat162float(conv_state[2 * C + c]);
    float x3 = __bfloat162float(qkv_b[c]);

    uint2 w4 = reinterpret_cast<const uint2*>(w + c * 4)[0];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float acc = s0 * wf0.x + s1 * wf0.y + s2 * wf1.x + x3 * wf1.y;

    conv_state[0 * C + c] = __float2bfloat16(s1);
    conv_state[1 * C + c] = __float2bfloat16(s2);
    conv_state[2 * C + c] = __float2bfloat16(x3);
    out_b[c] = __float2bfloat16(silu_f32(acc));
}

// 32 blocks (1 per v_head), 128 threads/block (1 per val_head_dim j = 0..127)
// conv_out: [8192] = [q: 2048, k: 2048, v: 4096]
// z_raw: [4096] bf16, b_p: [32] bf16, a_p: [32] bf16
// A_exp_neg: [32] f32, dt_bias: [32] f32, norm_w: [128] f32
// S: [32, 128, 128] f32 (updated in place)
// core_out: [4096] bf16
__global__ void qwen4_gdn_recurrence_t1_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out,
    const __nv_bfloat16* __restrict__ z_raw,
    const __nv_bfloat16* __restrict__ b_p,
    const __nv_bfloat16* __restrict__ a_p,
    const float* __restrict__ A_exp_neg,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    float* __restrict__ S,
    __nv_bfloat16* __restrict__ core_out,
    float eps
) {
    int hv = blockIdx.x;    // 0..31
    int hk = hv >> 1;       // 0..15 (rep = 2)
    int j  = threadIdx.x;   // 0..127

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    // Load q and k for key head hk, L2-normalize in FP32
    float qv = __bfloat162float(conv_out[hk * 128 + j]);
    float kv = __bfloat162float(conv_out[2048 + hk * 128 + j]);

    // Warp reduce q^2 and k^2 across 128 threads (4 warps) in ONE sync
    __shared__ float s_red2[2][4];
    float q2 = qv * qv;
    float k2 = kv * kv;
    int lane = j & 31;
    int warp = j >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        q2 += __shfl_down_sync(0xffffffffu, q2, s);
        k2 += __shfl_down_sync(0xffffffffu, k2, s);
    }
    if (lane == 0) {
        s_red2[0][warp] = q2;
        s_red2[1][warp] = k2;
    }
    __syncthreads();
    float q_sum = s_red2[0][0] + s_red2[0][1] + s_red2[0][2] + s_red2[0][3];
    float k_sum = s_red2[1][0] + s_red2[1][1] + s_red2[1][2] + s_red2[1][3];

    // qf = q * rsqrt(sum(q^2) + 1e-6) * (128^-0.5)
    // kf = k * rsqrt(sum(k^2) + 1e-6)
    s_q[j] = qv * rsqrtf(q_sum + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
    s_k[j] = kv * rsqrtf(k_sum + 1e-6f);
    __syncthreads();

    float vt = __bfloat162float(conv_out[4096 + hv * 128 + j]);
    float bt = sigmoid_f32(__bfloat162float(b_p[hv]));
    float gt = expf(A_exp_neg[hv] * softplus_f32(__bfloat162float(a_p[hv]) + dt_bias[hv]));

    float* Sh = S + (int64_t)hv * 128 * 128;

    // 1-pass 64KB dynamic SMEM-cached S[128][128]: 0 stack frame, eliminates 60 MB/tok 2nd global read!
    extern __shared__ float s_mat[];
    float v_pred = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        float sij = Sh[i * 128 + j] * gt;
        s_mat[i * 128 + j] = sij;
        v_pred = fmaf(sij, s_k[i], v_pred);
    }
    float delta_j = (vt - v_pred) * bt;

    float out_j = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) {
        float sij = fmaf(s_k[i], delta_j, s_mat[i * 128 + j]);
        Sh[i * 128 + j] = sij;
        out_j = fmaf(sij, s_q[i], out_j);
    }

    // Cast out_j through bf16 to match reference qwen4_rms_norm_gated input dtype
    float out_bf = __bfloat162float(__float2bfloat16(out_j));
    float o2 = out_bf * out_bf;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) o2 += __shfl_down_sync(0xffffffffu, o2, s);
    if (lane == 0) s_red[warp] = o2;
    __syncthreads();
    float o_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float inv_rms = rsqrtf(o_sum * (1.0f / 128.0f) + eps);

    // Note: qwen4_rms_norm_gated uses `weight` (NOT 1 + weight) and `sigmoid(gate)`!
    float normed = __bfloat162float(__float2bfloat16(out_bf * inv_rms)) * norm_w[j];
    float g_out = sigmoid_f32(__bfloat162float(z_raw[hv * 128 + j]));
    core_out[hv * 128 + j] = __float2bfloat16(normed * g_out);
}

// Wave 16E Opt 1: 4-Split Register-Resident GDN Recurrence T=1 (128 blocks saturating all 70 SMs, 0 dynamic SMEM!)
// Grid: dim3(4, 32), Block: 128 -> updates S[32, 128, 128] in-place and outputs out_raw[4096] (BF16).
// Followed by qwen4_gdn_norm_gate_fwht4096_sm120_kernel<float><<<1, 512>>> + run_dense_bf16out(..., x_already_rot=true).
__global__ void qwen4_gdn_recurrence_reg_t1_4split_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [8192]
    const __nv_bfloat16* __restrict__ b_p,      // [32]
    const __nv_bfloat16* __restrict__ a_p,      // [32]
    const float* __restrict__ A_exp_neg,        // [32]
    const float* __restrict__ dt_bias,          // [32]
    float* __restrict__ S,                      // [32, 128, 128] (IN-PLACE)
    __nv_bfloat16* __restrict__ out_raw         // [4096]
) {
    int bx  = blockIdx.x;        // 0..3 (32 cols per block)
    int hv  = blockIdx.y;        // 0..31
    int hk  = hv >> 1;           // 0..15
    int tid = threadIdx.x;       // 0..127
    int c   = tid & 31;          // 0..31
    int rg  = tid >> 5;          // 0..3
    int j   = bx * 32 + c;       // 0..127

    __shared__ float s_red2[2][4];
    __shared__ float s_bg[2];
    __shared__ float s_vp[4][33];
    __shared__ float s_op[4][33];

    float qv = __bfloat162float(conv_out[hk * 128 + tid]);
    float kv = __bfloat162float(conv_out[2048 + hk * 128 + tid]);
    if (tid == 0) {
        s_bg[0] = sigmoid_f32(__bfloat162float(b_p[hv]));
        s_bg[1] = expf(A_exp_neg[hv] * softplus_f32(__bfloat162float(a_p[hv]) + dt_bias[hv]));
    }
    float q2 = qv * qv, k2 = kv * kv;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        q2 += __shfl_down_sync(0xffffffffu, q2, s);
        k2 += __shfl_down_sync(0xffffffffu, k2, s);
    }
    if (c == 0) { s_red2[0][rg] = q2; s_red2[1][rg] = k2; }
    __syncthreads();

    float q_sum = s_red2[0][0] + s_red2[0][1] + s_red2[0][2] + s_red2[0][3];
    float k_sum = s_red2[1][0] + s_red2[1][1] + s_red2[1][2] + s_red2[1][3];
    float q_norm = qv * rsqrtf(q_sum + 1e-6f) * 0.08838834764831845f;
    float k_norm = kv * rsqrtf(k_sum + 1e-6f);
    float bt = s_bg[0];
    float gt = s_bg[1];
    float vt = __bfloat162float(conv_out[4096 + hv * 128 + j]);

    float* Sh = S + (int64_t)hv * 128 * 128;
    float s_reg[32];
    int row0 = rg * 32;
    float vp_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        float kr = __shfl_sync(0xffffffffu, k_norm, r);
        float sij = Sh[(row0 + r) * 128 + j] * gt;
        s_reg[r] = sij;
        vp_part = fmaf(sij, kr, vp_part);
    }
    s_vp[rg][c] = vp_part;
    __syncthreads();

    float v_pred = s_vp[0][c] + s_vp[1][c] + s_vp[2][c] + s_vp[3][c];
    float delta_j = (vt - v_pred) * bt;

    float out_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        float kr = __shfl_sync(0xffffffffu, k_norm, r);
        float qr = __shfl_sync(0xffffffffu, q_norm, r);
        float sij = fmaf(kr, delta_j, s_reg[r]);
        Sh[(row0 + r) * 128 + j] = sij;
        out_part = fmaf(sij, qr, out_part);
    }
    s_op[rg][c] = out_part;
    __syncthreads();
    if (rg == 0) {
        out_raw[hv * 128 + j] = __float2bfloat16(s_op[0][c] + s_op[1][c] + s_op[2][c] + s_op[3][c]);
    }
}

// Batched T<=16 GDN recurrence: Grid dim3(4, 32, T), Block 128.
__global__ void qwen4_gdn_recurrence_reg_t1_4split_batch_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [T, 8192]
    const __nv_bfloat16* __restrict__ b_p,      // [T, 32]
    const __nv_bfloat16* __restrict__ a_p,      // [T, 32]
    const float* __restrict__ A_exp_neg,        // [32]
    const float* __restrict__ dt_bias,          // [32]
    GdnBatchPtrs S_ptrs,                        // T x [32, 128, 128] (IN-PLACE)
    __nv_bfloat16* __restrict__ out_raw         // [T, 4096]
) {
    int bx  = blockIdx.x;
    int hv  = blockIdx.y;
    int b   = blockIdx.z;
    int hk  = hv >> 1;
    int tid = threadIdx.x;
    int c   = tid & 31;
    int rg  = tid >> 5;
    int j   = bx * 32 + c;

    const __nv_bfloat16* conv_b = conv_out + (size_t)b * 8192;
    const __nv_bfloat16* bp_b   = b_p + (size_t)b * 32;
    const __nv_bfloat16* ap_b   = a_p + (size_t)b * 32;
    float* S                    = static_cast<float*>(S_ptrs.p[b]);
    __nv_bfloat16* out_b        = out_raw + (size_t)b * 4096;

    __shared__ float s_red2[2][4];
    __shared__ float s_bg[2];
    __shared__ float s_vp[4][33];
    __shared__ float s_op[4][33];

    float qv = __bfloat162float(conv_b[hk * 128 + tid]);
    float kv = __bfloat162float(conv_b[2048 + hk * 128 + tid]);
    if (tid == 0) {
        s_bg[0] = sigmoid_f32(__bfloat162float(bp_b[hv]));
        s_bg[1] = expf(A_exp_neg[hv] * softplus_f32(__bfloat162float(ap_b[hv]) + dt_bias[hv]));
    }
    float q2 = qv * qv, k2 = kv * kv;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        q2 += __shfl_down_sync(0xffffffffu, q2, s);
        k2 += __shfl_down_sync(0xffffffffu, k2, s);
    }
    if (c == 0) { s_red2[0][rg] = q2; s_red2[1][rg] = k2; }
    __syncthreads();

    float q_sum = s_red2[0][0] + s_red2[0][1] + s_red2[0][2] + s_red2[0][3];
    float k_sum = s_red2[1][0] + s_red2[1][1] + s_red2[1][2] + s_red2[1][3];
    float q_norm = qv * rsqrtf(q_sum + 1e-6f) * 0.08838834764831845f;
    float k_norm = kv * rsqrtf(k_sum + 1e-6f);
    float bt = s_bg[0];
    float gt = s_bg[1];
    float vt = __bfloat162float(conv_b[4096 + hv * 128 + j]);

    float* Sh = S + (int64_t)hv * 128 * 128;
    float s_reg[32];
    int row0 = rg * 32;
    float vp_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        float kr = __shfl_sync(0xffffffffu, k_norm, r);
        float sij = Sh[(row0 + r) * 128 + j] * gt;
        s_reg[r] = sij;
        vp_part = fmaf(sij, kr, vp_part);
    }
    s_vp[rg][c] = vp_part;
    __syncthreads();

    float v_pred = s_vp[0][c] + s_vp[1][c] + s_vp[2][c] + s_vp[3][c];
    float delta_j = (vt - v_pred) * bt;

    float out_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        float kr = __shfl_sync(0xffffffffu, k_norm, r);
        float qr = __shfl_sync(0xffffffffu, q_norm, r);
        float sij = fmaf(kr, delta_j, s_reg[r]);
        Sh[(row0 + r) * 128 + j] = sij;
        out_part = fmaf(sij, qr, out_part);
    }
    s_op[rg][c] = out_part;
    __syncthreads();
    if (rg == 0) {
        out_b[hv * 128 + j] = __float2bfloat16(s_op[0][c] + s_op[1][c] + s_op[2][c] + s_op[3][c]);
    }
}

// ============================================================================
// 4. GDN Prefill (T > 1): batched conv1d + multi-step recurrence + gated RMSNorm
// ============================================================================
__global__ void qwen4_gdn_conv1d_prefill_sm120_kernel(
    __nv_bfloat16* __restrict__ conv_state, // [3, C] bf16 (updated in place with last 3)
    const __nv_bfloat16* __restrict__ qkv,  // [T, C] bf16
    const __nv_bfloat16* __restrict__ w,    // [C, 4] bf16
    __nv_bfloat16* __restrict__ conv_out,   // [T, C] bf16
    int T, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = __bfloat162float(conv_state[0 * C + c]);
    float s1 = __bfloat162float(conv_state[1 * C + c]);
    float s2 = __bfloat162float(conv_state[2 * C + c]);
    const __nv_bfloat16* wc = w + c * 4;
    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]);

    for (int t = 0; t < T; ++t) {
        float x3 = __bfloat162float(qkv[(int64_t)t * C + c]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x3 * w3;
        conv_out[(int64_t)t * C + c] = __float2bfloat16(silu_f32(acc));
        s0 = s1; s1 = s2; s2 = x3;
    }
    conv_state[0 * C + c] = __float2bfloat16(s0);
    conv_state[1 * C + c] = __float2bfloat16(s1);
    conv_state[2 * C + c] = __float2bfloat16(s2);
}

// 2D-parallel GDN Conv1D Prefill (0-DIFF bit-exact with qwen4_gdn_conv1d_prefill_sm120_kernel):
// Grid: dim3((C + 255) / 256, (T + 15) / 16), Block: 256 (TILE_T = 16 tokens/block)
// Aliasing:
//   - conv_out MUST NOT alias qkv (blocks read qkv[t-3..t] in parallel across T).
//   - conv_state IS safely updated in-place with ZERO race: ONLY blockIdx.y == 0 ever reads
//     conv_state (into registers before computing t=0..min(16,T)-1) and then writes the final
//     3 tokens back to conv_state.
__global__ void qwen4_gdn_conv1d_prefill_2d_sm120_kernel(
    __nv_bfloat16* __restrict__ conv_state, // [3, C] bf16 (updated in place safely by blockIdx.y == 0)
    const __nv_bfloat16* __restrict__ qkv,  // [T, C] bf16 (MUST NOT alias conv_out)
    const __nv_bfloat16* __restrict__ w,    // [C, 4] bf16
    __nv_bfloat16* __restrict__ conv_out,   // [T, C] bf16 (MUST NOT alias qkv)
    int T, int C
) {
    constexpr int TILE_T = 16;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * TILE_T;
    if (c >= C || t0 >= T) return;

    int t_end = (t0 + TILE_T < T) ? (t0 + TILE_T) : T;

    // Single coalesced 8-byte load of 4 bf16 weights
    uint2 w4 = reinterpret_cast<const uint2*>(w + c * 4)[0];
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float w0 = wf0.x, w1 = wf0.y, w2f = wf1.x, w3 = wf1.y;

    float s0, s1, s2;
    if (t0 == 0) {
        s0 = __bfloat162float(conv_state[0 * C + c]);
        s1 = __bfloat162float(conv_state[1 * C + c]);
        s2 = __bfloat162float(conv_state[2 * C + c]);
    } else {
        s0 = __bfloat162float(qkv[(int64_t)(t0 - 3) * C + c]);
        s1 = __bfloat162float(qkv[(int64_t)(t0 - 2) * C + c]);
        s2 = __bfloat162float(qkv[(int64_t)(t0 - 1) * C + c]);
    }

    for (int t = t0; t < t_end; ++t) {
        float x3 = __bfloat162float(qkv[(int64_t)t * C + c]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2f + x3 * w3;
        conv_out[(int64_t)t * C + c] = __float2bfloat16(silu_f32(acc));
        s0 = s1; s1 = s2; s2 = x3;
    }

    // Only blockIdx.y == 0 ever reads conv_state, so writing final state here is 100% race-free.
    if (t0 == 0) {
        if (T >= 3) {
            conv_state[0 * C + c] = qkv[(int64_t)(T - 3) * C + c];
            conv_state[1 * C + c] = qkv[(int64_t)(T - 2) * C + c];
            conv_state[2 * C + c] = qkv[(int64_t)(T - 1) * C + c];
        } else {
            // T == 1 or T == 2: s0, s1, s2 already hold the exact shifted final 3 states
            conv_state[0 * C + c] = __float2bfloat16(s0);
            conv_state[1 * C + c] = __float2bfloat16(s1);
            conv_state[2 * C + c] = __float2bfloat16(s2);
        }
    }
}

// Wave 16G: 2D-parallel Read-Only GDN Conv1D for speculative verify (TILE_T=4, single uint2 weight load, 0-DIFF!)
// Grid: dim3((C + 255) / 256, (T + 3) / 4), Block: 256 -> 64 blocks at T=8, 128 blocks at T=16 (saturates all 70 SMs!)
__global__ void qwen4_gdn_conv1d_verify_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_state, // [3, C] bf16 (READ-ONLY)
    const __nv_bfloat16* __restrict__ qkv,        // [T, C] bf16
    const __nv_bfloat16* __restrict__ w,          // [C, 4] bf16
    __nv_bfloat16* __restrict__ conv_out,         // [T, C] bf16
    int T, int C
) {
    constexpr int TILE_T = 4;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t0 = blockIdx.y * TILE_T;
    if (c >= C || t0 >= T) return;
    int t_end = (t0 + TILE_T < T) ? (t0 + TILE_T) : T;

    uint2 w4 = __ldg(reinterpret_cast<const uint2*>(w + c * 4));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w4);
    float2 wf0 = __bfloat1622float2(w2[0]);
    float2 wf1 = __bfloat1622float2(w2[1]);
    float w0 = wf0.x, w1 = wf0.y, w2f = wf1.x, w3 = wf1.y;

    float s0, s1, s2;
    if (t0 == 0) {
        s0 = __bfloat162float(__ldg(&conv_state[0 * C + c]));
        s1 = __bfloat162float(__ldg(&conv_state[1 * C + c]));
        s2 = __bfloat162float(__ldg(&conv_state[2 * C + c]));
    } else {
        s0 = (t0 >= 3) ? __bfloat162float(__ldg(&qkv[(int64_t)(t0 - 3) * C + c])) : __bfloat162float(__ldg(&conv_state[(t0) * C + c]));
        s1 = (t0 >= 2) ? __bfloat162float(__ldg(&qkv[(int64_t)(t0 - 2) * C + c])) : __bfloat162float(__ldg(&conv_state[(t0 + 1) * C + c]));
        s2 = __bfloat162float(__ldg(&qkv[(int64_t)(t0 - 1) * C + c]));
    }

    for (int t = t0; t < t_end; ++t) {
        float x3 = __bfloat162float(__ldg(&qkv[(int64_t)t * C + c]));
        float acc = s0 * w0 + s1 * w1 + s2 * w2f + x3 * w3;
        conv_out[(int64_t)t * C + c] = __float2bfloat16(silu_f32(acc));
        s0 = s1; s1 = s2; s2 = x3;
    }
}

// Commit exactly n_acc tokens into GDN conv_state from saved raw qkv
__global__ void qwen4_gdn_conv1d_commit_sm120_kernel(
    __nv_bfloat16* __restrict__ conv_state, // [3, C] bf16
    const __nv_bfloat16* __restrict__ qkv,  // [T, C] bf16
    int n_acc, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __nv_bfloat16 s0 = conv_state[0 * C + c];
    __nv_bfloat16 s1 = conv_state[1 * C + c];
    __nv_bfloat16 s2 = conv_state[2 * C + c];
    for (int t = 0; t < n_acc; ++t) {
        s0 = s1; s1 = s2; s2 = qkv[(int64_t)t * C + c];
    }
    conv_state[0 * C + c] = s0;
    conv_state[1 * C + c] = s1;
    conv_state[2 * C + c] = s2;
}

// 64KB SMEM-cached GDN Recurrence for speculative verify (READ-ONLY on S, bit-exact with t1!)
__global__ void qwen4_gdn_recurrence_smem_verify_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [T, 8192]
    const __nv_bfloat16* __restrict__ z_raw,    // [T, 4096]
    const __nv_bfloat16* __restrict__ b_p,      // [T, 32]
    const __nv_bfloat16* __restrict__ a_p,      // [T, 32]
    const float* __restrict__ A_exp_neg,        // [32]
    const float* __restrict__ dt_bias,          // [32]
    const float* __restrict__ norm_w,           // [128]
    const float* __restrict__ S,                // [32, 128, 128] (READ-ONLY!)
    __nv_bfloat16* __restrict__ core_out,       // [T, 4096]
    int T, float eps
) {
    int hv = blockIdx.x;
    int hk = hv >> 1;
    int j  = threadIdx.x;
    int lane = j & 31;
    int warp = j >> 5;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red2[2][4];
    __shared__ float s_red[4];
    extern __shared__ float s_mat[]; // 128*128 = 64KB

    const float* Sh = S + (int64_t)hv * 128 * 128;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) s_mat[i * 128 + j] = Sh[i * 128 + j];

    float A_neg = A_exp_neg[hv];
    float dt_b = dt_bias[hv];
    float nw = norm_w[j];

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* ct = conv_out + (int64_t)t * 8192;
        float qv = __bfloat162float(ct[hk * 128 + j]);
        float kv = __bfloat162float(ct[2048 + hk * 128 + j]);
        float q2 = qv * qv, k2 = kv * kv;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            q2 += __shfl_down_sync(0xffffffffu, q2, s);
            k2 += __shfl_down_sync(0xffffffffu, k2, s);
        }
        if (lane == 0) { s_red2[0][warp] = q2; s_red2[1][warp] = k2; }
        __syncthreads();
        float q_sum = s_red2[0][0] + s_red2[0][1] + s_red2[0][2] + s_red2[0][3];
        float k_sum = s_red2[1][0] + s_red2[1][1] + s_red2[1][2] + s_red2[1][3];
        s_q[j] = qv * rsqrtf(q_sum + 1e-6f) * 0.08838834764831845f;
        s_k[j] = kv * rsqrtf(k_sum + 1e-6f);
        __syncthreads();

        float vt = __bfloat162float(ct[4096 + hv * 128 + j]);
        float bt = sigmoid_f32(__bfloat162float(b_p[(int64_t)t * 32 + hv]));
        float gt = expf(A_neg * softplus_f32(__bfloat162float(a_p[(int64_t)t * 32 + hv]) + dt_b));

        float v_pred = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = s_mat[i * 128 + j] * gt;
            s_mat[i * 128 + j] = sij;
            v_pred = fmaf(sij, s_k[i], v_pred);
        }
        float delta_j = (vt - v_pred) * bt;
        float out_j = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = fmaf(s_k[i], delta_j, s_mat[i * 128 + j]);
            s_mat[i * 128 + j] = sij;
            out_j = fmaf(sij, s_q[i], out_j);
        }

        float out_bf = __bfloat162float(__float2bfloat16(out_j));
        float o2 = out_bf * out_bf;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) o2 += __shfl_down_sync(0xffffffffu, o2, s);
        if (lane == 0) s_red[warp] = o2;
        __syncthreads();
        float o_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float inv_rms = rsqrtf(o_sum * (1.0f / 128.0f) + eps);
        float normed = __bfloat162float(__float2bfloat16(out_bf * inv_rms)) * nw;
        float g_out = sigmoid_f32(__bfloat162float(z_raw[(int64_t)t * 4096 + hv * 128 + j]));
        core_out[(int64_t)t * 4096 + hv * 128 + j] = __float2bfloat16(normed * g_out);
        __syncthreads();
    }
}

// 64KB SMEM-cached GDN Recurrence Prefill: loads S once, runs T steps in SMEM, writes S back once (128x less DRAM!)
__global__ void qwen4_gdn_recurrence_smem_prefill_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [T, 8192]
    const __nv_bfloat16* __restrict__ z_raw,    // [T, 4096]
    const __nv_bfloat16* __restrict__ b_p,      // [T, 32]
    const __nv_bfloat16* __restrict__ a_p,      // [T, 32]
    const float* __restrict__ A_exp_neg,        // [32]
    const float* __restrict__ dt_bias,          // [32]
    const float* __restrict__ norm_w,           // [128]
    float* __restrict__ S,                      // [32, 128, 128] (IN-PLACE!)
    __nv_bfloat16* __restrict__ core_out,       // [T, 4096]
    int T, float eps
) {
    int hv = blockIdx.x;
    int hk = hv >> 1;
    int j  = threadIdx.x;
    int lane = j & 31;
    int warp = j >> 5;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red2[2][4];
    __shared__ float s_red[4];
    extern __shared__ float s_mat[]; // 128*128 = 64KB

    float* Sh = S + (int64_t)hv * 128 * 128;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) s_mat[i * 128 + j] = Sh[i * 128 + j];

    float A_neg = A_exp_neg[hv];
    float dt_b = dt_bias[hv];
    float nw = norm_w[j];

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* ct = conv_out + (int64_t)t * 8192;
        float qv = __bfloat162float(ct[hk * 128 + j]);
        float kv = __bfloat162float(ct[2048 + hk * 128 + j]);
        float q2 = qv * qv, k2 = kv * kv;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            q2 += __shfl_down_sync(0xffffffffu, q2, s);
            k2 += __shfl_down_sync(0xffffffffu, k2, s);
        }
        if (lane == 0) { s_red2[0][warp] = q2; s_red2[1][warp] = k2; }
        __syncthreads();
        float q_sum = s_red2[0][0] + s_red2[0][1] + s_red2[0][2] + s_red2[0][3];
        float k_sum = s_red2[1][0] + s_red2[1][1] + s_red2[1][2] + s_red2[1][3];
        s_q[j] = qv * rsqrtf(q_sum + 1e-6f) * 0.08838834764831845f;
        s_k[j] = kv * rsqrtf(k_sum + 1e-6f);
        __syncthreads();

        float vt = __bfloat162float(ct[4096 + hv * 128 + j]);
        float bt = sigmoid_f32(__bfloat162float(b_p[(int64_t)t * 32 + hv]));
        float gt = expf(A_neg * softplus_f32(__bfloat162float(a_p[(int64_t)t * 32 + hv]) + dt_b));

        float v_pred = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = s_mat[i * 128 + j] * gt;
            s_mat[i * 128 + j] = sij;
            v_pred = fmaf(sij, s_k[i], v_pred);
        }
        float delta_j = (vt - v_pred) * bt;
        float out_j = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = fmaf(s_k[i], delta_j, s_mat[i * 128 + j]);
            s_mat[i * 128 + j] = sij;
            out_j = fmaf(sij, s_q[i], out_j);
        }

        float out_bf = __bfloat162float(__float2bfloat16(out_j));
        float o2 = out_bf * out_bf;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) o2 += __shfl_down_sync(0xffffffffu, o2, s);
        if (lane == 0) s_red[warp] = o2;
        __syncthreads();
        float o_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float inv_rms = rsqrtf(o_sum * (1.0f / 128.0f) + eps);
        float normed = __bfloat162float(__float2bfloat16(out_bf * inv_rms)) * nw;
        float g_out = sigmoid_f32(__bfloat162float(z_raw[(int64_t)t * 4096 + hv * 128 + j]));
        core_out[(int64_t)t * 4096 + hv * 128 + j] = __float2bfloat16(normed * g_out);
        __syncthreads();
    }

    #pragma unroll 4
    for (int i = 0; i < 128; ++i) Sh[i * 128 + j] = s_mat[i * 128 + j];
}

// Register-Resident 4-Split GDN Prefill (128 blocks saturating all 70 SMs, ZERO SMEM matrix traffic!)
// Grid: (4 col_blocks, 32 hv), Block: 128 threads = 32 cols x 4 row_groups (32 rows/thread in s_reg[32])
// 0-DIFF optimized: 3 barriers/tok (was 5), warp-shuffle q/k (0 SMEM q/k traffic), single-thread bt/gt.
__global__ void qwen4_gdn_recurrence_reg_prefill_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [T, 8192]
    const __nv_bfloat16* __restrict__ b_p,      // [T, 32]
    const __nv_bfloat16* __restrict__ a_p,      // [T, 32]
    const float* __restrict__ A_exp_neg,        // [32]
    const float* __restrict__ dt_bias,          // [32]
    float* __restrict__ S,                      // [32, 128, 128] (IN-PLACE)
    __nv_bfloat16* __restrict__ out_raw,        // [T, 4096] (BF16 pre-norm output)
    int T
) {
    int bx   = blockIdx.x;        // 0..3 (32 cols per block)
    int hv   = blockIdx.y;        // 0..31
    int hk   = hv >> 1;
    int tid  = threadIdx.x;       // 0..127
    int c    = tid & 31;          // 0..31 (col offset)
    int rg   = tid >> 5;          // 0..3  (row group: rows rg*32 .. rg*32+31)
    int j    = bx * 32 + c;       // 0..127 (global col)

    __shared__ float s_red2[2][4];
    __shared__ float s_bt[32];
    __shared__ float s_gt[32];
    __shared__ float s_vp[4][33]; // +1 padding -> zero bank conflicts, split from s_op -> zero WAR hazard
    __shared__ float s_op[4][33];

    float* Sh = S + (int64_t)hv * 128 * 128;
    float s_reg[32];
    int row0 = rg * 32;
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = Sh[(row0 + r) * 128 + j];
    }

    float A_neg = A_exp_neg[hv];
    float dt_b  = dt_bias[hv];

    float qv_cur = (T > 0) ? __bfloat162float(conv_out[hk * 128 + tid]) : 0.0f;
    float kv_cur = (T > 0) ? __bfloat162float(conv_out[2048 + hk * 128 + tid]) : 0.0f;
    float vt_cur = (T > 0) ? __bfloat162float(conv_out[4096 + hv * 128 + j]) : 0.0f;

    // Wave 16F: 2-barrier GDN recurrence (fuses end-of-token s_op barrier with next-token s_red2 + s_bt/s_gt barrier!)
    if (T > 0) {
        if (rg == 0 && c < T) {
            s_bt[c] = sigmoid_f32(__bfloat162float(b_p[(int64_t)c * 32 + hv]));
            s_gt[c] = expf(A_neg * softplus_f32(__bfloat162float(a_p[(int64_t)c * 32 + hv]) + dt_b));
        }
        float q2 = qv_cur * qv_cur, k2 = kv_cur * kv_cur;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            q2 += __shfl_down_sync(0xffffffffu, q2, s);
            k2 += __shfl_down_sync(0xffffffffu, k2, s);
        }
        if (c == 0) { s_red2[0][rg] = q2; s_red2[1][rg] = k2; }
        __syncthreads();
    }

    for (int t = 0; t < T; ++t) {
        float qv = qv_cur;
        float kv = kv_cur;
        float vt = vt_cur;
        float q_sum = s_red2[0][0] + s_red2[0][1] + s_red2[0][2] + s_red2[0][3];
        float k_sum = s_red2[1][0] + s_red2[1][1] + s_red2[1][2] + s_red2[1][3];
        // Each warp rg only needs rows [rg*32 .. rg*32+31], which are already in warp rg's lanes 0..31!
        float q_norm = qv * rsqrtf(q_sum + 1e-6f) * 0.08838834764831845f;
        float k_norm = kv * rsqrtf(k_sum + 1e-6f);
        float bt = s_bt[t & 31];
        float gt = s_gt[t & 31];

        float vp_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float kr = __shfl_sync(0xffffffffu, k_norm, r);
            float sij = s_reg[r] * gt;
            s_reg[r] = sij;
            vp_part = fmaf(sij, kr, vp_part);
        }
        s_vp[rg][c] = vp_part;
        __syncthreads();
        float v_pred = s_vp[0][c] + s_vp[1][c] + s_vp[2][c] + s_vp[3][c];
        float delta_j = (vt - v_pred) * bt;

        if (t + 1 < T) {
            const __nv_bfloat16* ctn = conv_out + (int64_t)(t + 1) * 8192;
            qv_cur = __bfloat162float(ctn[hk * 128 + tid]);
            kv_cur = __bfloat162float(ctn[2048 + hk * 128 + tid]);
            vt_cur = __bfloat162float(ctn[4096 + hv * 128 + j]);
        }

        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float kr = __shfl_sync(0xffffffffu, k_norm, r);
            float qr = __shfl_sync(0xffffffffu, q_norm, r);
            float sij = fmaf(kr, delta_j, s_reg[r]);
            s_reg[r] = sij;
            out_part = fmaf(sij, qr, out_part);
        }
        s_op[rg][c] = out_part;

        // Overlap next-token q2/k2 norm + 32-tok bt/gt precompute before the single end-of-token barrier!
        int tn = t + 1;
        if (tn < T) {
            if ((tn & 31) == 0 && rg == 0) {
                int tt = tn + c;
                if (tt < T) {
                    s_bt[c] = sigmoid_f32(__bfloat162float(b_p[(int64_t)tt * 32 + hv]));
                    s_gt[c] = expf(A_neg * softplus_f32(__bfloat162float(a_p[(int64_t)tt * 32 + hv]) + dt_b));
                }
            }
            float q2n = qv_cur * qv_cur, k2n = kv_cur * kv_cur;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                q2n += __shfl_down_sync(0xffffffffu, q2n, s);
                k2n += __shfl_down_sync(0xffffffffu, k2n, s);
            }
            if (c == 0) { s_red2[0][rg] = q2n; s_red2[1][rg] = k2n; }
        }
        __syncthreads();
        if (rg == 0) {
            float out_j = s_op[0][c] + s_op[1][c] + s_op[2][c] + s_op[3][c];
            out_raw[(int64_t)t * 4096 + hv * 128 + j] = __float2bfloat16(out_j);
        }
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        Sh[(row0 + r) * 128 + j] = s_reg[r];
    }
}

__global__ void qwen4_gdn_norm_gate_sm120_kernel(
    const __nv_bfloat16* __restrict__ out_raw,  // [T, 4096]
    const __nv_bfloat16* __restrict__ z_raw,    // [T, 4096]
    const float* __restrict__ norm_w,           // [128]
    __nv_bfloat16* __restrict__ core_out,       // [T, 4096] (may alias out_raw)
    int T, float eps
) {
    int hv = blockIdx.x;
    int t  = blockIdx.y;
    if (t >= T) return;
    int j  = threadIdx.x;
    int lane = j & 31, warp = j >> 5;
    __shared__ float s_red[4];
    int64_t idx = (int64_t)t * 4096 + hv * 128 + j;
    float out_bf = __bfloat162float(out_raw[idx]);
    float o2 = out_bf * out_bf;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) o2 += __shfl_down_sync(0xffffffffu, o2, s);
    if (lane == 0) s_red[warp] = o2;
    __syncthreads();
    float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    float normed = __bfloat162float(__float2bfloat16(out_bf * inv_rms)) * norm_w[j];
    float g_out = sigmoid_f32(__bfloat162float(z_raw[idx]));
    core_out[idx] = __float2bfloat16(normed * g_out);
}

// Wave 16D Opt 3: Fused GDN Norm+Gate + FWHT4096(gdn_out.d_s_in) -> OutT (BF16 for T>=9, F32 for T=2..8)
// Grid: T, Block: 512 (16 warps, 2 heads/warp, 16 KB SMEM -> 6 blocks/SM, 0 spills)
// Eliminates 30x 131K-block launches + 1.92 GB/4K-chunk d_bf16_b round-trip (7.68 GB/16K), 100% bit-exact!
template <typename OutT>
__global__ void qwen4_gdn_norm_gate_fwht4096_sm120_kernel(
    const __nv_bfloat16* __restrict__ out_raw,  // [T, 4096]
    const __nv_bfloat16* __restrict__ z_raw,    // [T, 4096]
    const float* __restrict__ norm_w,           // [128]
    const int8_t* __restrict__ s_in,            // [4096]
    OutT* __restrict__ x_rot_out,               // [T, 4096]
    float eps
) {
    __shared__ float smem[4096];
    int t    = blockIdx.x;
    int tid  = threadIdx.x;
    int warp = tid >> 5;   // 0..15 (2 heads per warp)
    int lane = tid & 31;   // 0..31

    int64_t t_base = (int64_t)t * 4096;
    #pragma unroll
    for (int hs = 0; hs < 2; ++hs) {
        int hv = warp * 2 + hs;
        int h_off = hv * 128;
        float ov[4];
        float s_part[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int j = g * 32 + lane;
            float ob = __bfloat162float(out_raw[t_base + h_off + j]);
            ov[g] = ob;
            float o2 = ob * ob;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) o2 += __shfl_down_sync(0xffffffffu, o2, s);
            s_part[g] = __shfl_sync(0xffffffffu, o2, 0);
        }
        float inv_rms = rsqrtf((s_part[0] + s_part[1] + s_part[2] + s_part[3]) * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int j = g * 32 + lane;
            float normed = __bfloat162float(__float2bfloat16(ov[g] * inv_rms)) * norm_w[j];
            float g_out = sigmoid_f32(__bfloat162float(z_raw[t_base + h_off + j]));
            float r = __bfloat162float(__float2bfloat16(normed * g_out)) * (float)s_in[h_off + j];
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                float other = __shfl_xor_sync(0xffffffffu, r, d);
                r = (lane & d) ? (other - r) : (r + other);
            }
            smem[h_off + j] = r;
        }
    }
    __syncthreads();

    // Remaining 7 FWHT stages (5..11) for N=4096
    #pragma unroll
    for (int stage = 5; stage < 12; ++stage) {
        int len = 1 << stage;
        int mask = len - 1;
        #pragma unroll
        for (int p = tid; p < 2048; p += 512) {
            int blk = p >> stage;
            int off = p & mask;
            int i0 = (blk << (stage + 1)) | off;
            int i1 = i0 + len;
            float u = smem[i0], v = smem[i1];
            smem[i0] = u + v;
            smem[i1] = u - v;
        }
        __syncthreads();
    }

    constexpr float inv_sq = 0.015625f; // rsqrt(4096) = 1/64
    if constexpr (sizeof(OutT) == 2) {
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(x_rot_out + t_base);
        const float2* sm2 = reinterpret_cast<const float2*>(smem);
        #pragma unroll
        for (int i = tid; i < 2048; i += 512) {
            float2 v = sm2[i];
            out2[i] = __floats2bfloat162_rn(v.x * inv_sq, v.y * inv_sq);
        }
    } else {
        float4* out4 = reinterpret_cast<float4*>(x_rot_out + t_base);
        const float4* sm4 = reinterpret_cast<const float4*>(smem);
        #pragma unroll
        for (int i = tid; i < 1024; i += 512) {
            float4 v = sm4[i];
            out4[i] = make_float4(v.x * inv_sq, v.y * inv_sq, v.z * inv_sq, v.w * inv_sq);
        }
    }
}

// Wave 10A: 4-Split Register-Resident GDN Recurrence Verify (READ-ONLY S, 128 blocks, 0 SMEM!)
// Grid: dim3(4, 32), Block: 128 -> 128 blocks (saturates all 70 SMs on RTX 5070 Ti!)
// Followed by qwen4_gdn_norm_gate_sm120_kernel<<<dim3(32, T), 128>>> for exact RMSNorm + sigmoid gate.
__global__ void qwen4_gdn_recurrence_reg_verify_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [T, 8192]
    const __nv_bfloat16* __restrict__ b_p,      // [T, 32]
    const __nv_bfloat16* __restrict__ a_p,      // [T, 32]
    const float* __restrict__ A_exp_neg,        // [32]
    const float* __restrict__ dt_bias,          // [32]
    const float* __restrict__ S,                // [32, 128, 128] (READ-ONLY!)
    __nv_bfloat16* __restrict__ out_raw,        // [T, 4096] (BF16 pre-norm output)
    int T
) {
    int bx   = blockIdx.x;        // 0..3 (32 cols per block)
    int hv   = blockIdx.y;        // 0..31
    int hk   = hv >> 1;
    int tid  = threadIdx.x;       // 0..127
    int c    = tid & 31;          // 0..31 (col offset)
    int rg   = tid >> 5;          // 0..3  (row group: rows rg*32 .. rg*32+31)
    int j    = bx * 32 + c;       // 0..127 (global col)

    __shared__ float s_red2[2][4];
    __shared__ float s_bt[32];
    __shared__ float s_gt[32];
    __shared__ float s_vp[4][33];
    __shared__ float s_op[4][33];

    const float* Sh = S + (int64_t)hv * 128 * 128;
    float s_reg[32];
    int row0 = rg * 32;
    #pragma unroll
    for (int r = 0; r < 32; ++r) s_reg[r] = Sh[(row0 + r) * 128 + j];

    float A_neg = A_exp_neg[hv];
    float dt_b = dt_bias[hv];
    constexpr float scale = 0.08838834764831845f; // rsqrt(128)

    float qv_cur = (T > 0) ? __bfloat162float(conv_out[hk * 128 + tid]) : 0.0f;
    float kv_cur = (T > 0) ? __bfloat162float(conv_out[2048 + hk * 128 + tid]) : 0.0f;
    float vt_cur = (T > 0) ? __bfloat162float(conv_out[4096 + hv * 128 + j]) : 0.0f;

    // Wave 16F: 2-barrier GDN verify recurrence (fuses s_op barrier with next-token s_red2 + s_bt/s_gt!)
    if (T > 0) {
        if (rg == 0 && c < T) {
            s_bt[c] = sigmoid_f32(__bfloat162float(b_p[(int64_t)c * 32 + hv]));
            s_gt[c] = expf(A_neg * softplus_f32(__bfloat162float(a_p[(int64_t)c * 32 + hv]) + dt_b));
        }
        float q2 = qv_cur * qv_cur, k2 = kv_cur * kv_cur;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            q2 += __shfl_down_sync(0xffffffffu, q2, s);
            k2 += __shfl_down_sync(0xffffffffu, k2, s);
        }
        if (c == 0) { s_red2[0][rg] = q2; s_red2[1][rg] = k2; }
        __syncthreads();
    }

    for (int t = 0; t < T; ++t) {
        float qv = qv_cur;
        float kv = kv_cur;
        float vt = vt_cur;
        float q_sum = s_red2[0][0] + s_red2[0][1] + s_red2[0][2] + s_red2[0][3];
        float k_sum = s_red2[1][0] + s_red2[1][1] + s_red2[1][2] + s_red2[1][3];
        float q_norm = qv * rsqrtf(q_sum + 1e-6f) * scale;
        float k_norm = kv * rsqrtf(k_sum + 1e-6f);
        float bt = s_bt[t & 31];
        float gt = s_gt[t & 31];

        float vp_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float kr = __shfl_sync(0xffffffffu, k_norm, r);
            float sij = s_reg[r] * gt;
            s_reg[r] = sij;
            vp_part = fmaf(sij, kr, vp_part);
        }
        s_vp[rg][c] = vp_part;
        __syncthreads();

        float v_pred = s_vp[0][c] + s_vp[1][c] + s_vp[2][c] + s_vp[3][c];
        float delta_j = (vt - v_pred) * bt;

        if (t + 1 < T) {
            const __nv_bfloat16* ctn = conv_out + (int64_t)(t + 1) * 8192;
            qv_cur = __bfloat162float(ctn[hk * 128 + tid]);
            kv_cur = __bfloat162float(ctn[2048 + hk * 128 + tid]);
            vt_cur = __bfloat162float(ctn[4096 + hv * 128 + j]);
        }

        float out_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float kr = __shfl_sync(0xffffffffu, k_norm, r);
            float qr = __shfl_sync(0xffffffffu, q_norm, r);
            float sij = fmaf(kr, delta_j, s_reg[r]);
            s_reg[r] = sij;
            out_part = fmaf(sij, qr, out_part);
        }
        s_op[rg][c] = out_part;

        int tn = t + 1;
        if (tn < T) {
            if ((tn & 31) == 0 && rg == 0) {
                int tt = tn + c;
                if (tt < T) {
                    s_bt[c] = sigmoid_f32(__bfloat162float(b_p[(int64_t)tt * 32 + hv]));
                    s_gt[c] = expf(A_neg * softplus_f32(__bfloat162float(a_p[(int64_t)tt * 32 + hv]) + dt_b));
                }
            }
            float q2n = qv_cur * qv_cur, k2n = kv_cur * kv_cur;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                q2n += __shfl_down_sync(0xffffffffu, q2n, s);
                k2n += __shfl_down_sync(0xffffffffu, k2n, s);
            }
            if (c == 0) { s_red2[0][rg] = q2n; s_red2[1][rg] = k2n; }
        }
        __syncthreads();

        if (rg == 0) {
            float out_j = s_op[0][c] + s_op[1][c] + s_op[2][c] + s_op[3][c];
            out_raw[(int64_t)t * 4096 + hv * 128 + j] = __float2bfloat16(out_j);
        }
    }
}

// Wave 10A: 4-Split Register-Resident GDN Recurrence Commit (IN-PLACE S, 128 blocks, 0 SMEM!)
// Grid: dim3(4, 32), Block: 128 -> 128 blocks, skips q & out_raw completely!
__global__ void qwen4_gdn_recurrence_reg_commit_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [T, 8192]
    const __nv_bfloat16* __restrict__ b_p,      // [T, 32]
    const __nv_bfloat16* __restrict__ a_p,      // [T, 32]
    const float* __restrict__ A_exp_neg,        // [32]
    const float* __restrict__ dt_bias,          // [32]
    float* __restrict__ S,                      // [32, 128, 128] (IN-PLACE)
    int n_acc
) {
    int bx   = blockIdx.x;        // 0..3 (32 cols per block)
    int hv   = blockIdx.y;        // 0..31
    int hk   = hv >> 1;
    int tid  = threadIdx.x;       // 0..127
    int c    = tid & 31;          // 0..31 (col offset)
    int rg   = tid >> 5;          // 0..3  (row group: rows rg*32 .. rg*32+31)
    int j    = bx * 32 + c;       // 0..127 (global col)

    __shared__ float s_red[4];
    __shared__ float s_bt[32];
    __shared__ float s_gt[32];
    __shared__ float s_vp[2][4][33];

    float* Sh = S + (int64_t)hv * 128 * 128;
    float s_reg[32];
    int row0 = rg * 32;
    #pragma unroll
    for (int r = 0; r < 32; ++r) s_reg[r] = Sh[(row0 + r) * 128 + j];

    float A_neg = A_exp_neg[hv];
    float dt_b = dt_bias[hv];

    float kv_cur = (n_acc > 0) ? __bfloat162float(conv_out[2048 + hk * 128 + tid]) : 0.0f;
    float vt_cur = (n_acc > 0) ? __bfloat162float(conv_out[4096 + hv * 128 + j]) : 0.0f;

    for (int t = 0; t < n_acc; ++t) {
        if ((t & 31) == 0 && rg == 0) {
            int tt = t + c;
            if (tt < n_acc) {
                s_bt[c] = sigmoid_f32(__bfloat162float(b_p[(int64_t)tt * 32 + hv]));
                s_gt[c] = expf(A_neg * softplus_f32(__bfloat162float(a_p[(int64_t)tt * 32 + hv]) + dt_b));
            }
        }
        float kv = kv_cur;
        float vt = vt_cur;
        float k2 = kv * kv;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) k2 += __shfl_down_sync(0xffffffffu, k2, s);
        if (c == 0) s_red[rg] = k2;
        __syncthreads();

        float k_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float k_norm = kv * rsqrtf(k_sum + 1e-6f);
        float bt = s_bt[t & 31];
        float gt = s_gt[t & 31];

        int buf = t & 1;
        float vp_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            float kr = __shfl_sync(0xffffffffu, k_norm, r);
            float sij = s_reg[r] * gt;
            s_reg[r] = sij;
            vp_part = fmaf(sij, kr, vp_part);
        }
        s_vp[buf][rg][c] = vp_part;
        __syncthreads();

        float v_pred = s_vp[buf][0][c] + s_vp[buf][1][c] + s_vp[buf][2][c] + s_vp[buf][3][c];
        float delta_j = (vt - v_pred) * bt;

        if (t + 1 < n_acc) {
            const __nv_bfloat16* ctn = conv_out + (int64_t)(t + 1) * 8192;
            kv_cur = __bfloat162float(ctn[2048 + hk * 128 + tid]);
            vt_cur = __bfloat162float(ctn[4096 + hv * 128 + j]);
        }

        #pragma unroll
        for (int r = 0; r < 32; r += 2) {
            float kr0 = __shfl_sync(0xffffffffu, k_norm, r);
            float kr1 = __shfl_sync(0xffffffffu, k_norm, r + 1);
            s_reg[r] = fmaf(kr0, delta_j, s_reg[r]);
            s_reg[r + 1] = fmaf(kr1, delta_j, s_reg[r + 1]);
        }
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) Sh[(row0 + r) * 128 + j] = s_reg[r];
}

// 64KB SMEM-cached GDN Recurrence Commit for exactly n_acc tokens (updates S in place!)
__global__ void qwen4_gdn_recurrence_smem_commit_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [T, 8192]
    const __nv_bfloat16* __restrict__ b_p,      // [T, 32]
    const __nv_bfloat16* __restrict__ a_p,      // [T, 32]
    const float* __restrict__ A_exp_neg,        // [32]
    const float* __restrict__ dt_bias,          // [32]
    float* __restrict__ S,                      // [32, 128, 128]
    int n_acc
) {
    int hv = blockIdx.x;
    int hk = hv >> 1;
    int j  = threadIdx.x;
    int lane = j & 31;
    int warp = j >> 5;

    __shared__ float s_k[128];
    __shared__ float s_red[4];
    extern __shared__ float s_mat[]; // 64KB

    float* Sh = S + (int64_t)hv * 128 * 128;
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) s_mat[i * 128 + j] = Sh[i * 128 + j];

    float A_neg = A_exp_neg[hv];
    float dt_b = dt_bias[hv];

    for (int t = 0; t < n_acc; ++t) {
        const __nv_bfloat16* ct = conv_out + (int64_t)t * 8192;
        float kv = __bfloat162float(ct[2048 + hk * 128 + j]);
        float k2 = kv * kv;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) k2 += __shfl_down_sync(0xffffffffu, k2, s);
        if (lane == 0) s_red[warp] = k2;
        __syncthreads();
        float k_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        s_k[j] = kv * rsqrtf(k_sum + 1e-6f);
        __syncthreads();

        float vt = __bfloat162float(ct[4096 + hv * 128 + j]);
        float bt = sigmoid_f32(__bfloat162float(b_p[(int64_t)t * 32 + hv]));
        float gt = expf(A_neg * softplus_f32(__bfloat162float(a_p[(int64_t)t * 32 + hv]) + dt_b));

        float v_pred = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = s_mat[i * 128 + j] * gt;
            s_mat[i * 128 + j] = sij;
            v_pred = fmaf(sij, s_k[i], v_pred);
        }
        float delta_j = (vt - v_pred) * bt;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            s_mat[i * 128 + j] = fmaf(s_k[i], delta_j, s_mat[i * 128 + j]);
        }
        __syncthreads();
    }
    #pragma unroll 4
    for (int i = 0; i < 128; ++i) Sh[i * 128 + j] = s_mat[i * 128 + j];
}

__global__ void qwen4_gdn_recurrence_prefill_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [T, 8192]
    const __nv_bfloat16* __restrict__ z_raw,    // [T, 4096]
    const __nv_bfloat16* __restrict__ b_p,      // [T, 32]
    const __nv_bfloat16* __restrict__ a_p,      // [T, 32]
    const float* __restrict__ A_exp_neg,        // [32]
    const float* __restrict__ dt_bias,          // [32]
    const float* __restrict__ norm_w,           // [128]
    float* __restrict__ S,                      // [32, 128, 128]
    __nv_bfloat16* __restrict__ core_out,       // [T, 4096]
    int T, float eps
) {
    int hv = blockIdx.x;
    int hk = hv >> 1;
    int j  = threadIdx.x;
    int lane = j & 31;
    int warp = j >> 5;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];

    float* Sh = S + (int64_t)hv * 128 * 128;
    float A_neg = A_exp_neg[hv];
    float dt_b = dt_bias[hv];
    float nw = norm_w[j];

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* ct = conv_out + (int64_t)t * 8192;
        float qv = __bfloat162float(ct[hk * 128 + j]);
        float kv = __bfloat162float(ct[2048 + hk * 128 + j]);
        float q2 = qv * qv, k2 = kv * kv;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            q2 += __shfl_down_sync(0xffffffffu, q2, s);
            k2 += __shfl_down_sync(0xffffffffu, k2, s);
        }
        if (lane == 0) s_red[warp] = q2;
        __syncthreads();
        float q_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        __syncthreads();
        if (lane == 0) s_red[warp] = k2;
        __syncthreads();
        float k_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        __syncthreads();

        s_q[j] = qv * rsqrtf(q_sum + 1e-6f) * 0.08838834764831845f;
        s_k[j] = kv * rsqrtf(k_sum + 1e-6f);
        __syncthreads();

        float vt = __bfloat162float(ct[4096 + hv * 128 + j]);
        float bt = sigmoid_f32(__bfloat162float(b_p[(int64_t)t * 32 + hv]));
        float gt = expf(A_neg * softplus_f32(__bfloat162float(a_p[(int64_t)t * 32 + hv]) + dt_b));

        float v_pred = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            v_pred = fmaf(Sh[i * 128 + j] * gt, s_k[i], v_pred);
        }
        float delta_j = (vt - v_pred) * bt;
        float out_j = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 128; ++i) {
            float sij = fmaf(s_k[i], delta_j, Sh[i * 128 + j] * gt);
            Sh[i * 128 + j] = sij;
            out_j = fmaf(sij, s_q[i], out_j);
        }

        float out_bf = __bfloat162float(__float2bfloat16(out_j));
        float o2 = out_bf * out_bf;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) o2 += __shfl_down_sync(0xffffffffu, o2, s);
        if (lane == 0) s_red[warp] = o2;
        __syncthreads();
        float o_sum = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float inv_rms = rsqrtf(o_sum * (1.0f / 128.0f) + eps);
        float normed = __bfloat162float(__float2bfloat16(out_bf * inv_rms)) * nw;
        float g_out = sigmoid_f32(__bfloat162float(z_raw[(int64_t)t * 4096 + hv * 128 + j]));
        core_out[(int64_t)t * 4096 + hv * 128 + j] = __float2bfloat16(normed * g_out);
        __syncthreads();
    }
}

// ============================================================================
// 5. Full Attention: Q/K RMSNorm + Partial RoPE (rd=64) + KV q8_0 Write + QSA
// ============================================================================
// q_raw: [T, 16, 512] bf16 -> q_out: [T, 16, 256] bf16, gate_out: [T, 4096] bf16
// On-the-fly FP64 partial RoPE (rd=64, 32 pairs) — eliminates 128 MiB VRAM cos/sin tables at 256K!
__constant__ double c_qwen4_rope_inv_freq[32];

__device__ __forceinline__ void qwen4_rope_cs(int pos, int d, float& c, float& s) {
    double ang = (double)pos * c_qwen4_rope_inv_freq[d & 31];
    double sd, cd;
    sincos(ang, &sd, &cd);
    c = (float)cd;
    s = (float)sd;
}

// k_raw: [T, 2, 256] bf16, v_raw: [T, 2, 256] bf16 -> written as q8_0 into k_cache[2, cap, 256] / v_cache[2, cap, 256]
// pos_ptr: device int32[T] (or start_pos + t)
__global__ void qwen4_q_norm_rope_sm120_kernel(
    const __nv_bfloat16* __restrict__ q_raw, // [T, 16, 512] (interleaved [q:256, gate:256] per head)
    const __nv_bfloat16* __restrict__ q_norm_w, // [256]
    const float* __restrict__ cos_tbl, // [max_pos, 64]
    const float* __restrict__ sin_tbl, // [max_pos, 64]
    const int* __restrict__ pos_dev,   // [T] (or nullptr -> start_pos + t)
    int start_pos,
    __nv_bfloat16* __restrict__ q_out,    // [T, 16, 256]
    __nv_bfloat16* __restrict__ gate_out, // [T, 16, 256]
    int T, float eps
) {
    int th = blockIdx.x; // 0 .. T*16 - 1
    int t = th / 16;
    int h = th % 16;
    int d = threadIdx.x; // 0..255
    int pos = (pos_dev != nullptr) ? pos_dev[t] : (start_pos + t);

    const __nv_bfloat16* qr = q_raw + ((int64_t)t * 16 + h) * 512;
    __nv_bfloat16* qo = q_out + ((int64_t)t * 16 + h) * 256;
    __nv_bfloat16* go = gate_out + ((int64_t)t * 16 + h) * 256;

    // Copy gate directly
    go[d] = qr[256 + d];

    // RMSNorm(q) with (1 + w)
    __shared__ float s_q[256];
    __shared__ float s_red[8];
    float v = __bfloat162float(qr[d]);
    float v2 = v * v;
    int lane = d & 31, warp = d >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) v2 += __shfl_down_sync(0xffffffffu, v2, s);
    if (lane == 0) s_red[warp] = v2;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) x += __shfl_down_sync(0xffffffffu, x, s);
        if (lane == 0) s_red[0] = rsqrtf(x * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    float normed = v * s_red[0] * (1.0f + __bfloat162float(q_norm_w[d]));
    s_q[d] = __bfloat162float(__float2bfloat16(normed));
    __syncthreads();

    // Partial RoPE on d < 64: rotate_half on [0..31, 32..63]
    if (d < 64) {
        float c, s;
        qwen4_rope_cs(pos, d, c, s);
        float rot = (d < 32) ? (-s_q[d + 32]) : s_q[d - 32];
        qo[d] = __float2bfloat16(s_q[d] * c + rot * s);
    } else {
        qo[d] = __float2bfloat16(s_q[d]);
    }
}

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

// K RMSNorm + Partial RoPE + q8_0 / fp4 (e2m1) quantize K & V into [2, cap, 256|128] + [2, cap, 8] fp16 scales
// When K_BF16=true (KeepL0 Layer-0 BF16 K), K is stored unquantized as BF16 [2, cap, 256] (512 B/tok) while V uses FP4_KV/q8_0.
template <bool FP4_KV = false, bool K_BF16 = false>
__global__ void qwen4_kv_write_q8_sm120_kernel(
    const __nv_bfloat16* __restrict__ k_raw, // [T, 2, 256]
    const __nv_bfloat16* __restrict__ v_raw, // [T, 2, 256]
    const __nv_bfloat16* __restrict__ k_norm_w, // [256]
    const float* __restrict__ cos_tbl, // [max_pos, 64]
    const float* __restrict__ sin_tbl, // [max_pos, 64]
    const int* __restrict__ pos_dev,
    int start_pos,
    int8_t* __restrict__ k_q8,       // [2, vram_cap, 256] (Tier 0 VRAM)
    __half* __restrict__ k_sc,       // [2, vram_cap, 8]
    int8_t* __restrict__ v_q8,       // [2, vram_cap, 256]
    __half* __restrict__ v_sc,       // [2, vram_cap, 8]
    int8_t* __restrict__ k_q8_uva,   // [2, uva_cap, 256] (Tier 1 UVA overflow)
    __half* __restrict__ k_sc_uva,   // [2, uva_cap, 8]
    int8_t* __restrict__ v_q8_uva,   // [2, uva_cap, 256]
    __half* __restrict__ v_sc_uva,   // [2, uva_cap, 8]
    int T, int vram_cap, int uva_cap, float eps,
    const int* __restrict__ vram_page_tbl = nullptr, int page_shift = 0, int max_log_pages = 0
) {
    int th = blockIdx.x; // 0 .. T*2 - 1
    int t = th >> 1;
    int h = th & 1;
    int d = threadIdx.x; // 0..255
    int pos = (pos_dev != nullptr) ? pos_dev[t] : (start_pos + t);

    const __nv_bfloat16* kr = k_raw + ((int64_t)t * 2 + h) * 256;
    const __nv_bfloat16* vr = v_raw + ((int64_t)t * 2 + h) * 256;

    __shared__ float s_k[256];
    __shared__ float s_red[8];
    float kv = __bfloat162float(kr[d]);
    float k2 = kv * kv;
    int lane = d & 31, warp = d >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) k2 += __shfl_down_sync(0xffffffffu, k2, s);
    if (lane == 0) s_red[warp] = k2;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) x += __shfl_down_sync(0xffffffffu, x, s);
        if (lane == 0) s_red[0] = rsqrtf(x * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    float kn = kv * s_red[0] * (1.0f + __bfloat162float(k_norm_w[d]));
    s_k[d] = __bfloat162float(__float2bfloat16(kn));
    __syncthreads();

    float k_final;
    if (d < 64) {
        float c, s;
        qwen4_rope_cs(pos, d, c, s);
        float rot = (d < 32) ? (-s_k[d + 32]) : s_k[d - 32];
        k_final = __bfloat162float(__float2bfloat16(s_k[d] * c + rot * s));
    } else {
        k_final = s_k[d];
    }
    float v_final = __bfloat162float(vr[d]);

    // Block-32 q8_0 quantization: each warp is EXACTLY 1 block of 32 channels!
    float k_abs = fabsf(k_final);
    float v_abs = fabsf(v_final);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, s));
        v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, s));
    }
    bool in_v = (pos < vram_cap);
    int lp = in_v ? pos : (pos - vram_cap);
    if (vram_page_tbl != nullptr) {
        int log_p = pos >> page_shift;
        int pp = (log_p >= 0 && log_p < max_log_pages) ? vram_page_tbl[log_p] : -1;
        if (pp >= 0) {
            in_v = true;
            lp = (pp << page_shift) | (pos & ((1 << page_shift) - 1));
        } else {
            in_v = false;
            lp = pos;
        }
    }
    if (!in_v && (lp < 0 || lp >= uva_cap || !k_q8_uva || !v_q8_uva || !k_sc_uva || !v_sc_uva)) return;
    int stride = in_v ? vram_cap : uva_cap;
    __half k_sc_h = __float2half(1.0f), v_sc_h;
    if constexpr (K_BF16) {
        reinterpret_cast<__nv_bfloat16*>(in_v ? k_q8 : k_q8_uva)[((int64_t)h * stride + lp) * 256 + d] = __float2bfloat16(k_final);
    }
    if constexpr (FP4_KV) {
        float v_scale = fmaxf(v_abs, 1e-8f) * (1.0f / 6.0f);
        v_sc_h = __float2half(v_scale);
        uint32_t vq = f32_to_e2m1(v_final / v_scale);
        uint32_t vq_hi = __shfl_down_sync(0xffffffffu, vq, 1);
        uint32_t kq = 0, kq_hi = 0;
        if constexpr (!K_BF16) {
            float k_scale = fmaxf(k_abs, 1e-8f) * (1.0f / 6.0f);
            k_sc_h = __float2half(k_scale);
            kq = f32_to_e2m1(k_final / k_scale);
            kq_hi = __shfl_down_sync(0xffffffffu, kq, 1);
        }
        if ((d & 1) == 0) {
            int64_t base_q = ((int64_t)h * stride + lp) * 128 + (d >> 1);
            if constexpr (!K_BF16) {
                uint8_t kp = (uint8_t)((kq & 0xFu) | ((kq_hi & 0xFu) << 4));
                (in_v ? k_q8 : k_q8_uva)[base_q] = (int8_t)kp;
            }
            uint8_t vp = (uint8_t)((vq & 0xFu) | ((vq_hi & 0xFu) << 4));
            (in_v ? v_q8 : v_q8_uva)[base_q] = (int8_t)vp;
        }
    } else {
        float v_scale = fmaxf(v_abs, 1e-8f) * (1.0f / 127.0f);
        v_sc_h = __float2half(v_scale);
        int vq = max(-127, min(127, (int)rintf(v_final / v_scale)));
        int64_t base_q = ((int64_t)h * stride + lp) * 256 + d;
        if constexpr (!K_BF16) {
            float k_scale = fmaxf(k_abs, 1e-8f) * (1.0f / 127.0f);
            k_sc_h = __float2half(k_scale);
            int kq = max(-127, min(127, (int)rintf(k_final / k_scale)));
            (in_v ? k_q8 : k_q8_uva)[base_q] = (int8_t)kq;
        }
        (in_v ? v_q8 : v_q8_uva)[base_q] = (int8_t)vq;
    }
    if (lane == 0) {
        int64_t base_s = ((int64_t)h * stride + lp) * 8 + warp;
        if constexpr (!K_BF16) {
            (in_v ? k_sc : k_sc_uva)[base_s] = k_sc_h;
        }
        (in_v ? v_sc : v_sc_uva)[base_s] = v_sc_h;
    }
}

// Indexer Q RMSNorm + Partial RoPE (4 heads x 128) & write ik [T, 128] into qsa_k_raw + compress completed groups (gs=4)
__global__ void qwen4_indexer_prep_sm120_kernel(
    const __nv_bfloat16* __restrict__ iqk,      // [T, 640] (512 iq + 128 ik)
    const __nv_bfloat16* __restrict__ iq_norm,  // [128]
    const __nv_bfloat16* __restrict__ ik_norm,  // [128]
    const float* __restrict__ cos_tbl,          // [max_pos, 64]
    const float* __restrict__ sin_tbl,          // [max_pos, 64]
    const int* __restrict__ pos_dev,
    int start_pos,
    __nv_bfloat16* __restrict__ iq_out,         // [T, 4, 128]
    __nv_bfloat16* __restrict__ qsa_k_raw,      // [raw_cap, 128] (ring buffer, raw_cap = 16)
    __nv_bfloat16* __restrict__ qsa_k_cmp,      // [max_groups, 128]
    int T, int raw_cap, float eps
) {
    // Part 1: iq heads (blocks 0 .. T*4 - 1)
    int bid = blockIdx.x;
    int d = threadIdx.x; // 0..127
    if (bid < T * 4) {
        int t = bid >> 2;
        int h = bid & 3;
        int pos = (pos_dev != nullptr) ? pos_dev[t] : (start_pos + t);
        const __nv_bfloat16* src = iqk + (int64_t)t * 640 + h * 128;
        __nv_bfloat16* dst = iq_out + ((int64_t)t * 4 + h) * 128;

        __shared__ float s_v[128];
        __shared__ float s_red[4];
        float v = __bfloat162float(src[d]);
        float v2 = v * v;
        int lane = d & 31, warp = d >> 5;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) v2 += __shfl_down_sync(0xffffffffu, v2, s);
        if (lane == 0) s_red[warp] = v2;
        __syncthreads();
        float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
        float normed = v * inv_rms * (1.0f + __bfloat162float(iq_norm[d]));
        s_v[d] = __bfloat162float(__float2bfloat16(normed));
        __syncthreads();

        if (d < 64) {
            float c, s;
            qwen4_rope_cs(pos, d, c, s);
            float rot = (d < 32) ? (-s_v[d + 32]) : s_v[d - 32];
            dst[d] = __float2bfloat16(s_v[d] * c + rot * s);
        } else {
            dst[d] = __float2bfloat16(s_v[d]);
        }
    }
}

// Separate lightweight kernel for sequential ik write + group-4 compression (1 block of 128 threads!)
__global__ void qwen4_indexer_compress_sm120_kernel(
    const __nv_bfloat16* __restrict__ iqk,      // [T, 640]
    const __nv_bfloat16* __restrict__ ik_norm,  // [128]
    const float* __restrict__ cos_tbl,          // [max_pos, 64]
    const float* __restrict__ sin_tbl,          // [max_pos, 64]
    const int* __restrict__ pos_dev,
    int start_pos,
    __nv_bfloat16* __restrict__ qsa_k_raw,      // [raw_cap, 128]
    __nv_bfloat16* __restrict__ qsa_k_cmp,      // [max_groups, 128]
    int T, int raw_cap, float eps
) {
    int d = threadIdx.x; // 0..127
    int lane = d & 31, warp = d >> 5;
    __shared__ float s_m[128];
    __shared__ float s_red[4];

    for (int t = 0; t < T; ++t) {
        int pos = (pos_dev != nullptr) ? pos_dev[t] : (start_pos + t);
        int slot = pos % raw_cap;
        qsa_k_raw[slot * 128 + d] = iqk[(int64_t)t * 640 + 512 + d];
        __syncthreads();

        // Check if this token completes a group of 4 (pos % 4 == 3)
        if ((pos & 3) == 3) {
            int g_start = pos - 3;
            int gid = g_start >> 2;
            float mean = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                mean += __bfloat162float(qsa_k_raw[((g_start + k) % raw_cap) * 128 + d]);
            }
            mean = __bfloat162float(__float2bfloat16(mean * 0.25f));
            float m2 = mean * mean;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) m2 += __shfl_down_sync(0xffffffffu, m2, s);
            if (lane == 0) s_red[warp] = m2;
            __syncthreads();
            float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
            float normed = mean * inv_rms * (1.0f + __bfloat162float(ik_norm[d]));
            s_m[d] = __bfloat162float(__float2bfloat16(normed));
            __syncthreads();

            if (d < 64) {
                float c, s;
                qwen4_rope_cs(g_start, d, c, s);
                float rot = (d < 32) ? (-s_m[d + 32]) : s_m[d - 32];
                qsa_k_cmp[(int64_t)gid * 128 + d] = __float2bfloat16(s_m[d] * c + rot * s);
            } else {
                qsa_k_cmp[(int64_t)gid * 128 + d] = __float2bfloat16(s_m[d]);
            }
            __syncthreads();
        }
    }
}

// Multi-block parallel QSA indexer compression (0-DIFF bit-exact with qwen4_indexer_compress_sm120_kernel):
// Grid: <<<max(1, num_groups), 128>>> where num_groups = ((start_pos + T) >> 2) - (start_pos >> 2)
//       (or <<<(T + 3) / 4, 128>>> when pos_dev != nullptr; assumes contiguous positions base_pos + t).
// Race-free qsa_k_raw update: ONLY blockIdx.x == 0 can ever read qsa_k_raw (for the first partial group
// with positions < base_pos), and blockIdx.x == 0 updates qsa_k_raw with the last min(T, raw_cap) tokens
// AFTER reading any needed pre-chunk entries, leaving qsa_k_raw bit-identical to the sequential kernel.
__global__ void qwen4_indexer_compress_par_sm120_kernel(
    const __nv_bfloat16* __restrict__ iqk,      // [T, 640]
    const __nv_bfloat16* __restrict__ ik_norm,  // [128]
    const float* __restrict__ cos_tbl,          // [max_pos, 64]
    const float* __restrict__ sin_tbl,          // [max_pos, 64]
    const int* __restrict__ pos_dev,
    int start_pos,
    __nv_bfloat16* __restrict__ qsa_k_raw,      // [raw_cap, 128]
    __nv_bfloat16* __restrict__ qsa_k_cmp,      // [max_groups, 128]
    int T, int raw_cap, float eps
) {
    if (T <= 0) return;
    int d = threadIdx.x; // 0..127
    int lane = d & 31, warp = d >> 5;
    int base_pos = (pos_dev != nullptr) ? pos_dev[0] : start_pos;
    int first_gid = base_pos >> 2;
    int num_groups = ((base_pos + T) >> 2) - first_gid;

    if (blockIdx.x < num_groups) {
        __shared__ float s_m[128];
        __shared__ float s_red[4];

        int gid = first_gid + blockIdx.x;
        int g_start = gid << 2;
        float mean = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int p = g_start + k;
            __nv_bfloat16 val = (p < base_pos)
                ? qsa_k_raw[(p % raw_cap) * 128 + d]
                : iqk[(int64_t)(p - base_pos) * 640 + 512 + d];
            mean += __bfloat162float(val);
        }
        mean = __bfloat162float(__float2bfloat16(mean * 0.25f));
        float m2 = mean * mean;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) m2 += __shfl_down_sync(0xffffffffu, m2, s);
        if (lane == 0) s_red[warp] = m2;
        __syncthreads();
        float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
        float normed = mean * inv_rms * (1.0f + __bfloat162float(ik_norm[d]));
        s_m[d] = __bfloat162float(__float2bfloat16(normed));
        __syncthreads();

        if (d < 64) {
            float c, s;
            qwen4_rope_cs(g_start, d, c, s);
            float rot = (d < 32) ? (-s_m[d + 32]) : s_m[d - 32];
            qsa_k_cmp[(int64_t)gid * 128 + d] = __float2bfloat16(s_m[d] * c + rot * s);
        } else {
            qsa_k_cmp[(int64_t)gid * 128 + d] = __float2bfloat16(s_m[d]);
        }
    }

    // Only blockIdx.x == 0 ever reads qsa_k_raw (above), so updating it here is 100% race-free.
    if (blockIdx.x == 0) {
        int t_raw_start = (T > raw_cap) ? (T - raw_cap) : 0;
        for (int t = t_raw_start; t < T; ++t) {
            int p = base_pos + t;
            qsa_k_raw[(p % raw_cap) * 128 + d] = iqk[(int64_t)t * 640 + 512 + d];
        }
    }
}

// ============================================================================
// 6. QSA Group Scoring + Dense/Sparse Attention (q8_0 KV, GQA 16Q/2KV, D=256)
//    For pos < 2048 (completed_groups <= 512), all groups are selected -> direct dense causal!
//    For pos >= 2048, score all completed groups & select top-512 (deterministic tie-break)!
// ============================================================================
// Score all completed groups for query t: scores[t, g] = sum_{h=0..3} relu(dot(iq[t,h], cmp[g]))
__global__ void qwen4_qsa_score_groups_sm120_kernel(
    const __nv_bfloat16* __restrict__ iq,      // [T, 4, 128]
    const __nv_bfloat16* __restrict__ cmp,     // [max_groups, 128]
    const int* __restrict__ pos_dev,
    int start_pos,
    float* __restrict__ scores,                // [T, max_groups]
    int T, int max_groups
) {
    int t = blockIdx.y;
    if (t >= T) return;
    int pos = (pos_dev != nullptr) ? pos_dev[t] : (start_pos + t);
    int completed = min(max_groups, (pos + 1) >> 2);
    if (completed <= 512) return; // topk512 directly takes 0..completed-1 without reading scores!
    int g_first = blockIdx.x * 4;
    if (g_first >= completed) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    // Load Q once into registers and grid-stride across all completed groups (64x fewer blocks at 256K!)
    const __nv_bfloat16* q0 = iq + ((int64_t)t * 4 + 0) * 128;
    const __nv_bfloat16* q1 = iq + ((int64_t)t * 4 + 1) * 128;
    const __nv_bfloat16* q2 = iq + ((int64_t)t * 4 + 2) * 128;
    const __nv_bfloat16* q3 = iq + ((int64_t)t * 4 + 3) * 128;
    float rq0[4], rq1[4], rq2[4], rq3[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = lane + k * 32;
        rq0[k] = __bfloat162float(q0[i]);
        rq1[k] = __bfloat162float(q1[i]);
        rq2[k] = __bfloat162float(q2[i]);
        rq3[k] = __bfloat162float(q3[i]);
    }

    int stride = gridDim.x * 4;
    for (int g_base = g_first; g_base < completed; g_base += stride) {
        int g = g_base + warp;
        if (g >= completed) break;
        const __nv_bfloat16* cg = cmp + (int64_t)g * 128;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float c = __bfloat162float(cg[lane + k * 32]);
            d0 = fmaf(rq0[k], c, d0);
            d1 = fmaf(rq1[k], c, d1);
            d2 = fmaf(rq2[k], c, d2);
            d3 = fmaf(rq3[k], c, d3);
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            d0 += __shfl_down_sync(0xffffffffu, d0, s);
            d1 += __shfl_down_sync(0xffffffffu, d1, s);
            d2 += __shfl_down_sync(0xffffffffu, d2, s);
            d3 += __shfl_down_sync(0xffffffffu, d3, s);
        }
        if (lane == 0) {
            float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            scores[(int64_t)t * max_groups + g] = sc;
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Tiled BF16 Tensor-Core QSA group scorer for T >= 4 (16x less cmp bandwidth, 128x fewer blocks at 131K!)
// Grid: ((active_groups + 31) / 32, (T + 15) / 16), Block: 128 threads (4 warps: 1 warp = 4 tokens x 4 heads = 16 rows)
__global__ void qwen4_qsa_score_groups_tc_sm120_kernel(
    const __nv_bfloat16* __restrict__ iq,      // [T, 4, 128]
    const __nv_bfloat16* __restrict__ cmp,     // [max_groups, 128]
    const int* __restrict__ pos_dev,
    int start_pos,
    float* __restrict__ scores,                // [T, max_groups]
    int T, int max_groups
) {
    int t_blk = blockIdx.y * 16;
    if (t_blk >= T) return;

    int t_last = min(T - 1, t_blk + 15);
    int pos_last = (pos_dev != nullptr) ? pos_dev[t_last] : (start_pos + t_last);
    int max_comp = min(max_groups, (pos_last + 1) >> 2);
    if (max_comp <= 512) return; // topk512 directly takes 0..completed-1 without reading scores!
    int g_first = blockIdx.x * 32;
    if (g_first >= max_comp) return;

    __shared__ __align__(16) __nv_bfloat16 s_q[64][136]; // 17.4 KB (stride 136 BF16 = 272B, 16B aligned, bank-conflict-free)
    __shared__ __align__(16) __nv_bfloat16 s_k[32][136]; // 8.7 KB

    int tid = threadIdx.x;
    int r_sub = tid >> 4;        // 0..7 (8 rows per step)
    int c_vec = (tid & 15) * 8;  // 0, 8, ..., 120 (16 threads cover 128 BF16 via uint4)

    // Load s_q[64][128] ONCE per block (reused across all grid-stride group tiles!)
    #pragma unroll
    for (int rb = 0; rb < 64; rb += 8) {
        int row = rb + r_sub;
        int t = t_blk + (row >> 2);
        int h = row & 3;
        uint4 v = (t < T)
            ? *reinterpret_cast<const uint4*>(iq + ((int64_t)t * 4 + h) * 128 + c_vec)
            : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&s_q[row][c_vec]) = v;
    }

    int warp = tid >> 5;
    int lane = tid & 31;
    int groupID = lane >> 2;      // 0..7
    int tid_in_group = lane & 3;  // 0..3
    int t0 = t_blk + warp * 4 + (groupID >> 2);
    int t2 = t0 + 2;
    int comp0 = (t0 < T) ? min(max_groups, (((pos_dev != nullptr) ? pos_dev[t0] : (start_pos + t0)) + 1) >> 2) : 0;
    int comp2 = (t2 < T) ? min(max_groups, (((pos_dev != nullptr) ? pos_dev[t2] : (start_pos + t2)) + 1) >> 2) : 0;

    int stride = gridDim.x * 32;
    for (int g_base = g_first; g_base < max_comp; g_base += stride) {
        // Load s_k[32][128] (32 compressed groups)
        #pragma unroll
        for (int rb = 0; rb < 32; rb += 8) {
            int gr = rb + r_sub;
            int g = g_base + gr;
            uint4 v = (g < max_comp)
                ? *reinterpret_cast<const uint4*>(cmp + (int64_t)g * 128 + c_vec)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_k[gr][c_vec]) = v;
        }
        __syncthreads();

        float acc[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f},
                           {0.0f, 0.0f, 0.0f, 0.0f}};

        #pragma unroll
        for (int ks = 0; ks < 128; ks += 16) {
            int r0 = warp * 16 + groupID;
            int r1 = r0 + 8;
            int k0 = ks + 2 * tid_in_group;
            int k1 = k0 + 8;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[r0][k0]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[r1][k0]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[r0][k1]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[r1][k1]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int gr = nt * 8 + groupID;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[gr][k0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[gr][k1]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float s0 = fmaxf(acc[nt][0], 0.0f);
            float s1 = fmaxf(acc[nt][1], 0.0f);
            float s2 = fmaxf(acc[nt][2], 0.0f);
            float s3 = fmaxf(acc[nt][3], 0.0f);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 4); s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 4); s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 4); s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
            s3 += __shfl_xor_sync(0xffffffffu, s3, 4); s3 += __shfl_xor_sync(0xffffffffu, s3, 8);
            if ((groupID & 3) == 0) {
                int g0 = g_base + nt * 8 + 2 * tid_in_group;
                if (t0 < T) {
                    if (g0 < comp0)     scores[(int64_t)t0 * max_groups + g0]     = s0;
                    if (g0 + 1 < comp0) scores[(int64_t)t0 * max_groups + g0 + 1] = s1;
                }
                if (t2 < T) {
                    if (g0 < comp2)     scores[(int64_t)t2 * max_groups + g0]     = s2;
                    if (g0 + 1 < comp2) scores[(int64_t)t2 * max_groups + g0 + 1] = s3;
                }
            }
        }
        __syncthreads();
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Fast GPU top-512 selection from scores[t, 0..completed-1] (4-pass 8-bit SMEM Radix Select + warp-ballot tie-break!)
// 1 block per query t, 256 threads/block (7.75x fewer global reads than 31-pass binary search, 100% bit-exact!)
__global__ void qwen4_qsa_topk512_sm120_kernel(
    const float* scores, // [T, max_groups]
    const int* __restrict__ pos_dev,
    int start_pos,
    int* __restrict__ top_groups,     // [T, 512]
    int* __restrict__ top_counts,     // [T]
    int T, int max_groups
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int pos = (pos_dev != nullptr) ? pos_dev[t] : (start_pos + t);
    int completed = (pos + 1) >> 2;
    int* out = top_groups + (int64_t)t * 512;

    if (completed <= 512) {
        for (int i = threadIdx.x; i < completed; i += blockDim.x) out[i] = i;
        if (threadIdx.x == 0) top_counts[t] = completed;
        return;
    }

    const float* sc = scores + (int64_t)t * max_groups;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_ballot[8];

    int tid = threadIdx.x;
    if (tid == 0) { s_prefix = 0u; s_rem = 512u; }
    __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif

    // Wave 11: 3-pass (11+10+10-bit) float4 vectorized radix select (16x less pass-0 atomic contention, 25% less DRAM traffic)
    // QSA scores are non-negative ReLU sums (bit 31 == 0).
    constexpr int SHIFTS[3] = {20, 10, 0};
    constexpr int NBINS[3]  = {2048, 1024, 1024};
    constexpr uint32_t BMASK[3] = {0x7ffu, 0x3ffu, 0x3ffu};
    constexpr uint32_t PMASK[3] = {0u, 0xfff00000u, 0xfffffc00u};
    int n4 = completed >> 2;
    const float4* sc4 = reinterpret_cast<const float4*>(sc);

    #pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        int shift = SHIFTS[pass];
        int nbins = NBINS[pass];
        uint32_t bmask = BMASK[pass];
        uint32_t mask = PMASK[pass];
        uint32_t pfx = s_prefix;
        for (int i = tid; i < nbins; i += 256) s_hist[i] = 0u;
        __syncthreads();

        auto agg_add = [&](uint32_t bits) {
            bool match = ((bits & mask) == pfx);
            uint32_t bin = (bits >> shift) & bmask;
            uint32_t active = __ballot_sync(0xffffffffu, match);
            if (match) {
                uint32_t peers = __match_any_sync(active, bin);
                if ((tid & 31) == (__ffs(peers) - 1)) {
                    atomicAdd(&s_hist[bin], (uint32_t)__popc(peers));
                }
            }
        };
        int n4_full = n4 & ~31;
        for (int g4 = tid; g4 < n4_full; g4 += 256) {
            float4 v = __ldcg(sc4 + g4);
            agg_add(__float_as_uint(v.x));
            agg_add(__float_as_uint(v.y));
            agg_add(__float_as_uint(v.z));
            agg_add(__float_as_uint(v.w));
        }
        auto agg_add_div = [&](uint32_t bits) {
            if ((bits & mask) == pfx) {
                uint32_t bin = (bits >> shift) & bmask;
                uint32_t peers = __match_any_sync(__activemask(), bin);
                if ((tid & 31) == (__ffs(peers) - 1)) {
                    atomicAdd(&s_hist[bin], (uint32_t)__popc(peers));
                }
            }
        };
        for (int g4 = n4_full + tid; g4 < n4; g4 += 256) {
            float4 v = __ldcg(sc4 + g4);
            agg_add_div(__float_as_uint(v.x));
            agg_add_div(__float_as_uint(v.y));
            agg_add_div(__float_as_uint(v.z));
            agg_add_div(__float_as_uint(v.w));
        }
        int g_tail = (n4 << 2) + tid;
        if (g_tail < completed) {
            agg_add_div(__float_as_uint(__ldcg(sc + g_tail)));
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0u;
            for (int b = nbins - 1; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (rem <= c) {
                    chosen = (uint32_t)b;
                    break;
                }
                rem -= c;
            }
            s_prefix = pfx | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    uint32_t thresh = s_prefix;
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    // Collect strictly > thresh first (float4 vectorized)
    for (int g4 = tid; g4 < n4; g4 += 256) {
        float4 v = __ldcg(sc4 + g4);
        int base = g4 << 2;
        if (__float_as_uint(v.x) > thresh) { uint32_t idx = atomicAdd(&s_cnt, 1u); if (idx < 512u) out[idx] = base; }
        if (__float_as_uint(v.y) > thresh) { uint32_t idx = atomicAdd(&s_cnt, 1u); if (idx < 512u) out[idx] = base + 1; }
        if (__float_as_uint(v.z) > thresh) { uint32_t idx = atomicAdd(&s_cnt, 1u); if (idx < 512u) out[idx] = base + 2; }
        if (__float_as_uint(v.w) > thresh) { uint32_t idx = atomicAdd(&s_cnt, 1u); if (idx < 512u) out[idx] = base + 3; }
    }
    int g_tail = (n4 << 2) + tid;
    if (g_tail < completed && __float_as_uint(__ldcg(sc + g_tail)) > thresh) {
        uint32_t idx = atomicAdd(&s_cnt, 1u);
        if (idx < 512u) out[idx] = g_tail;
    }
    __syncthreads();

    // Parallel 256-wide warp-ballot ascending group-ID tie-break for == thresh
    int warp = tid >> 5;
    int lane = tid & 31;
    for (int base = 0; base < completed; base += 256) {
        if (s_cnt >= 512u) break;
        int g = base + tid;
        bool eq = (g < completed) && (__float_as_uint(sc[g]) == thresh);
        uint32_t m = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) s_ballot[warp] = m;
        __syncthreads();
        if (tid == 0) {
            uint32_t cur = s_cnt;
            for (int w = 0; w < 8 && cur < 512u; ++w) {
                uint32_t bm = s_ballot[w];
                while (bm && cur < 512u) {
                    int bit = __ffs(bm) - 1;
                    bm &= (bm - 1u);
                    out[cur++] = base + w * 32 + bit;
                }
            }
            s_cnt = cur;
        }
        __syncthreads();
    }
    // Deterministic ascending bitonic sort of out[0..511] in dead s_hist[0..511]
    // Guarantees identical KV group summation order across T=1 nospec and T=2..16 verify (0-DIFF at >2K ctx)
    // and improves L2 cache locality on sequential KV reads.
    s_hist[tid]       = (uint32_t)out[tid];
    s_hist[tid + 256] = (uint32_t)out[tid + 256];
    __syncthreads();
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int i = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
            int ixj = i ^ j;
            uint32_t a = s_hist[i];
            uint32_t b = s_hist[ixj];
            bool asc = ((i & k) == 0);
            if ((a > b) == asc) {
                s_hist[i] = b;
                s_hist[ixj] = a;
            }
            __syncthreads();
        }
    }
    out[tid]       = (int)s_hist[tid];
    out[tid + 256] = (int)s_hist[tid + 256];
    if (tid == 0) top_counts[t] = 512;
}

// QSA Sparse + Causal Tail Attention (reads q8_0 K/V from UVA host_q8 or VRAM, applies sigmoid gate!)
// Grid: (16 heads, T tokens), Block: 256 threads (1 thread per head_dim d=0..255!)
// Wait: 16*T blocks, each thread holds 1 element of q[d] and accumulates o[d] via online FlashAttention!
__global__ void qwen4_qsa_attend_q8_sm120_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, 16, 256]
    const __nv_bfloat16* __restrict__ gate,    // [T, 16, 256]
    const int8_t* __restrict__ k_q8,           // [2, cap, 256]
    const __half* __restrict__ k_sc,           // [2, cap, 8]
    const int8_t* __restrict__ v_q8,           // [2, cap, 256]
    const __half* __restrict__ v_sc,           // [2, cap, 8]
    const int* __restrict__ top_groups,        // [T, 512]
    const int* __restrict__ top_counts,        // [T]
    const int* __restrict__ pos_dev,
    int start_pos,
    __nv_bfloat16* __restrict__ out,           // [T, 16, 256]
    int T, int cap
) {
    int h  = blockIdx.x; // 0..15
    int t  = blockIdx.y; // 0..T-1
    int d  = threadIdx.x; // 0..255
    int kv_h = h >> 3;   // 0..1 (GQA 16/2 = 8)
    int pos = (pos_dev != nullptr) ? pos_dev[t] : (start_pos + t);
    int n_grp = top_counts[t];
    int tail_start = ((pos + 1) >> 2) << 2;
    int n_tail = (pos + 1) - tail_start; // 0..3
    int total_kv = n_grp * 4 + n_tail;

    float qd = __bfloat162float(q[((int64_t)t * 16 + h) * 256 + d]) * 0.0625f; // 1/sqrt(256) = 1/16
    int blk32 = d >> 5;
    int lane = d & 31, warp = d >> 5;

    __shared__ float s_red[8];
    const int8_t* kh_q8 = k_q8 + (int64_t)kv_h * cap * 256;
    const __half* kh_sc = k_sc + (int64_t)kv_h * cap * 8;
    const int8_t* vh_q8 = v_q8 + (int64_t)kv_h * cap * 256;
    const __half* vh_sc = v_sc + (int64_t)kv_h * cap * 8;
    const int* tg = top_groups + (int64_t)t * 512;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;

    for (int idx = 0; idx < total_kv; ++idx) {
        int kv_pos;
        if (idx < n_grp * 4) {
            kv_pos = (tg[idx >> 2] << 2) + (idx & 3);
        } else {
            kv_pos = tail_start + (idx - n_grp * 4);
        }
        float kd = (float)kh_q8[(int64_t)kv_pos * 256 + d] * __half2float(kh_sc[(int64_t)kv_pos * 8 + blk32]);
        float prod = qd * kd;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) prod += __shfl_down_sync(0xffffffffu, prod, s);
        if (lane == 0) s_red[warp] = prod;
        __syncthreads();
        if (warp == 0) {
            float x = (lane < 8) ? s_red[lane] : 0.0f;
            #pragma unroll
            for (int s = 4; s > 0; s >>= 1) x += __shfl_down_sync(0xffffffffu, x, s);
            if (lane == 0) s_red[0] = x;
        }
        __syncthreads();
        float score = s_red[0];

        float new_max = fmaxf(m_max, score);
        float alpha = expf(m_max - new_max);
        float p = expf(score - new_max);
        float vd = (float)vh_q8[(int64_t)kv_pos * 256 + d] * __half2float(vh_sc[(int64_t)kv_pos * 8 + blk32]);
        o_acc = fmaf(o_acc, alpha, p * vd);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
    }

    float res = (l_sum > 0.0f) ? (o_acc / l_sum) : 0.0f;
    float g_val = sigmoid_f32(__bfloat162float(gate[((int64_t)t * 16 + h) * 256 + d]));
    out[((int64_t)t * 16 + h) * 256 + d] = __float2bfloat16(res * g_val);
}

// ============================================================================
// 7. MoE Router (FP32 GEMV + Softmax + Top-8 + norm_topk_prob) + SwiGLU + Reduce
// ============================================================================
// 1 block of 256 threads per token!
__global__ void qwen4_moe_router_topk_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,          // [T, 2048]
    const __nv_bfloat16* __restrict__ router_w,   // [256, 2048]
    const __nv_bfloat16* __restrict__ sh_gate_w,  // [1, 2048]
    int* __restrict__ topk_idx,                   // [T, 8]
    float* __restrict__ topk_w,                   // [T, 8]
    float* __restrict__ sh_gate_out,              // [T]
    int T, int H
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int e = threadIdx.x; // 0..255 (1 thread per expert!)
    const __nv_bfloat16* xt = x + (int64_t)t * H;

    // Cache x in shared memory (4 KB!) so all 256 threads read x from smem!
    __shared__ float s_x[2048];
    for (int i = e; i < H; i += 256) s_x[i] = __bfloat162float(xt[i]);
    __syncthreads();

    // Compute logit for expert e in FP32
    const __nv_bfloat16* we = router_w + (int64_t)e * H;
    float acc = 0.0f;
    for (int i = 0; i < H; ++i) {
        acc = fmaf(s_x[i], __bfloat162float(we[i]), acc);
    }

    // Shared gate dot product (done by warp 0 in parallel or thread 0..255)
    __shared__ float s_sh[8];
    {
        float sh_part = 0.0f;
        for (int i = e; i < H; i += 256) {
            sh_part = fmaf(s_x[i], __bfloat162float(sh_gate_w[i]), sh_part);
        }
        int lane = e & 31, warp = e >> 5;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) sh_part += __shfl_down_sync(0xffffffffu, sh_part, s);
        if (lane == 0) s_sh[warp] = sh_part;
    }

    __shared__ float s_logits[256];
    s_logits[e] = acc;
    __syncthreads();

    if (e == 0) {
        float sh_sum = 0.0f;
        for (int w = 0; w < 8; ++w) sh_sum += s_sh[w];
        sh_gate_out[t] = sigmoid_f32(sh_sum);

        // Softmax over 256 logits in FP32
        float mx = s_logits[0];
        for (int i = 1; i < 256; ++i) mx = fmaxf(mx, s_logits[i]);
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            s_logits[i] = expf(s_logits[i] - mx);
            sum += s_logits[i];
        }
        float inv_s = 1.0f / sum;
        for (int i = 0; i < 256; ++i) s_logits[i] *= inv_s;

        // Top-8 selection
        int idx[8];
        float val[8];
        for (int k = 0; k < 8; ++k) {
            float best = -1.0f;
            int bi = 0;
            for (int i = 0; i < 256; ++i) {
                if (s_logits[i] > best) { best = s_logits[i]; bi = i; }
            }
            idx[k] = bi;
            val[k] = best;
            s_logits[bi] = -2.0f;
        }
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) wsum += val[k];
        float inv_w = 1.0f / wsum;
        for (int k = 0; k < 8; ++k) {
            topk_idx[(int64_t)t * 8 + k] = idx[k];
            topk_w[(int64_t)t * 8 + k] = __bfloat162float(__float2bfloat16(val[k] * inv_w));
        }
    }
}

// SwiGLU split: gu [N, 2*I] (f32 or bf16) -> mid [N, I] bf16
template <typename Tin>
__global__ void qwen4_swiglu_split_sm120_kernel(
    const Tin* __restrict__ gu,
    __nv_bfloat16* __restrict__ mid,
    int N_rows, int I
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_rows * I) return;
    int r = idx / I;
    int c = idx % I;
    float g, u;
    if constexpr (sizeof(Tin) == 2) {
        g = __bfloat162float(gu[(int64_t)r * (2 * I) + c]);
        u = __bfloat162float(gu[(int64_t)r * (2 * I) + I + c]);
    } else {
        g = (float)gu[(int64_t)r * (2 * I) + c];
        u = (float)gu[(int64_t)r * (2 * I) + I + c];
    }
    mid[idx] = __float2bfloat16(silu_f32(g) * u);
}

// Weighted reduce of K=8 experts + shared expert:
// out[t, h] = sum_{k=0..7} topk_w[t, k] * dn_out[t*8 + k, h] + sh_gate[t] * sh_out[t, h]
__global__ void qwen4_moe_reduce_sm120_kernel(
    const float* __restrict__ dn_out,        // [T*8, H] fp32 (or cast through bf16)
    const float* __restrict__ topk_w,        // [T, 8]
    const float* __restrict__ sh_out,        // [T, H] fp32
    const float* __restrict__ sh_gate,       // [T]
    __nv_bfloat16* __restrict__ out,         // [T, H] bf16
    int T, int H
) {
    int t = blockIdx.y;
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || h >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float dk = __bfloat162float(__float2bfloat16(dn_out[((int64_t)t * 8 + k) * H + h]));
        acc = fmaf(topk_w[(int64_t)t * 8 + k], dk, acc);
    }
    float sh = __bfloat162float(__float2bfloat16(sh_out[(int64_t)t * H + h])) * sh_gate[t];
    out[(int64_t)t * H + h] = __float2bfloat16(__bfloat162float(__float2bfloat16(acc)) + __bfloat162float(__float2bfloat16(sh)));
}

// ============================================================================
// 8. PLE Post-Projection (Layer 1): key/query RMSNorm + sqrt-sign gate + dilated conv1d + residual
// ============================================================================
// Computes gate[t, c] = sqrt(max(|dot(key_n[t,c], q_n[t,c]) / sqrt(H)|, 1e-6)) * sign
// gv[t, c, h] = sigmoid(gate[t, c]) * val[t, h]
__global__ void qwen4_ple_gate_val_sm120_kernel(
    const __nv_bfloat16* __restrict__ key_n, // [T, 4, 2048]
    const __nv_bfloat16* __restrict__ q_n,   // [T, 4, 2048]
    const __nv_bfloat16* __restrict__ val,   // [T, 2048]
    __nv_bfloat16* __restrict__ gv,          // [T, 4, 2048]
    int T, int H
) {
    int tc = blockIdx.x; // 0 .. T*4 - 1
    int t = tc >> 2;
    int c = tc & 3;
    const __nv_bfloat16* kn = key_n + (int64_t)tc * H;
    const __nv_bfloat16* qn = q_n + (int64_t)tc * H;
    const __nv_bfloat16* vt = val + (int64_t)t * H;
    __nv_bfloat16* out = gv + (int64_t)tc * H;

    float dot = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dot = fmaf(__bfloat162float(kn[i]), __bfloat162float(qn[i]), dot);
    }
    __shared__ float s_red[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s);
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) x += __shfl_down_sync(0xffffffffu, x, s);
        if (lane == 0) {
            float g = x * rsqrtf((float)H);
            float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
            float sg = (g > 0.0f) ? mag : ((g < 0.0f) ? -mag : 0.0f);
            s_red[0] = sigmoid_f32(sg);
        }
    }
    __syncthreads();
    float sig = s_red[0];
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        out[i] = __float2bfloat16(sig * __bfloat162float(vt[i]));
    }
}

// PLE dilated conv1d (kernel=4, dilation=ple_dilation, state_len=3*dilation) + SiLU + gv + hidden_states
__global__ void qwen4_ple_conv_add_sm120_kernel(
    __nv_bfloat16* __restrict__ hidden_states, // [T, 8192] (added in place!)
    const __nv_bfloat16* __restrict__ gv,      // [T, 8192]
    const __nv_bfloat16* __restrict__ gv_norm, // [T, 8192]
    __nv_bfloat16* __restrict__ conv_state,    // [st_len, 8192] (updated in place!)
    const __nv_bfloat16* __restrict__ conv_w,  // [8192, 4]
    int T, int C, int dilation, int st_len
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const __nv_bfloat16* wc = conv_w + c * 4;
    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]);

    for (int t = 0; t < T; ++t) {
        float x_new = __bfloat162float(gv_norm[(int64_t)t * C + c]);
        float s0 = __bfloat162float(conv_state[(int64_t)(0 * dilation) * C + c]);
        float s1 = __bfloat162float(conv_state[(int64_t)(1 * dilation) * C + c]);
        float s2 = __bfloat162float(conv_state[(int64_t)(2 * dilation) * C + c]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x_new * w3;
        // Shift ring buffer
        for (int k = 0; k < st_len - 1; ++k) {
            conv_state[(int64_t)k * C + c] = conv_state[(int64_t)(k + 1) * C + c];
        }
        conv_state[(int64_t)(st_len - 1) * C + c] = __float2bfloat16(x_new);

        float co = silu_f32(__bfloat162float(__float2bfloat16(acc)));
        float delta = __bfloat162float(gv[(int64_t)t * C + c]) + __bfloat162float(__float2bfloat16(co));
        float h = __bfloat162float(hidden_states[(int64_t)t * C + c]) + delta;
        hidden_states[(int64_t)t * C + c] = __float2bfloat16(h);
    }
}

// Read-only PLE dilated conv1d for speculative verify (never mutates conv_state!)
__global__ void qwen4_ple_conv_add_verify_sm120_kernel(
    __nv_bfloat16* __restrict__ hidden_states,   // [T, 8192]
    const __nv_bfloat16* __restrict__ gv,        // [T, 8192]
    const __nv_bfloat16* __restrict__ gv_norm,   // [T, 8192]
    const __nv_bfloat16* __restrict__ conv_state,// [9, 8192] (READ-ONLY)
    const __nv_bfloat16* __restrict__ conv_w,    // [8192, 4]
    int T, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const __nv_bfloat16* wc = conv_w + c * 4;
    float w0 = __bfloat162float(wc[0]);
    float w1 = __bfloat162float(wc[1]);
    float w2 = __bfloat162float(wc[2]);
    float w3 = __bfloat162float(wc[3]);
    __nv_bfloat16 st[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) st[k] = conv_state[(int64_t)k * C + c];

    for (int t = 0; t < T; ++t) {
        float x_new = __bfloat162float(gv_norm[(int64_t)t * C + c]);
        float s0 = __bfloat162float(st[0]);
        float s1 = __bfloat162float(st[3]);
        float s2 = __bfloat162float(st[6]);
        float acc = s0 * w0 + s1 * w1 + s2 * w2 + x_new * w3;
        #pragma unroll
        for (int k = 0; k < 8; ++k) st[k] = st[k + 1];
        st[8] = __float2bfloat16(x_new);

        float co = silu_f32(__bfloat162float(__float2bfloat16(acc)));
        float delta = __bfloat162float(gv[(int64_t)t * C + c]) + __bfloat162float(__float2bfloat16(co));
        float h = __bfloat162float(hidden_states[(int64_t)t * C + c]) + delta;
        hidden_states[(int64_t)t * C + c] = __float2bfloat16(h);
    }
}

// Commit exactly n_acc tokens into PLE conv_state
__global__ void qwen4_ple_conv_commit_sm120_kernel(
    __nv_bfloat16* __restrict__ conv_state,    // [9, 8192]
    const __nv_bfloat16* __restrict__ gv_norm, // [T, 8192]
    int n_acc, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __nv_bfloat16 st[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) st[k] = conv_state[(int64_t)k * C + c];
    for (int t = 0; t < n_acc; ++t) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) st[k] = st[k + 1];
        st[8] = gv_norm[(int64_t)t * C + c];
    }
    #pragma unroll
    for (int k = 0; k < 9; ++k) conv_state[(int64_t)k * C + c] = st[k];
}

// ============================================================================
// 9. LM Head Scatter + GPU Argmax (vocab = 248320)
// ============================================================================
__global__ void qwen4_scatter_logits_sm120_kernel(
    const float* __restrict__ bucket_y, // [M]
    const int* __restrict__ row_ids,    // [M]
    float* __restrict__ logits,         // [V]
    int M
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M) logits[row_ids[i]] = bucket_y[i];
}

// 2-stage GPU argmax over V = 248320
__global__ void qwen4_argmax_stage1_kernel(
    const float* __restrict__ logits, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    int tid = threadIdx.x;
    float best_v = -1e38f;
    int best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < V; i += gridDim.x * blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_v[tid] = best_v; s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s]; s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) { blk_val[blockIdx.x] = s_v[0]; blk_idx[blockIdx.x] = s_i[0]; }
}

__global__ void qwen4_argmax_stage2_kernel(
    const float* __restrict__ blk_val, const int* __restrict__ blk_idx, int* __restrict__ out_tok, int n_blks
) {
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    int tid = threadIdx.x;
    float best_v = (tid < n_blks) ? blk_val[tid] : -1e38f;
    int best_i = (tid < n_blks) ? blk_idx[tid] : 0;
    s_v[tid] = best_v; s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s]; s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_tok[0] = s_i[0];
}

// Batched 2-stage GPU argmax over T rows of logits[T, V] -> out_tok[T]
__global__ void qwen4_argmax_stage1_batched_kernel(
    const float* __restrict__ logits, float* __restrict__ blk_val, int* __restrict__ blk_idx, int V
) {
    int t = blockIdx.y;
    const float* row = logits + (size_t)t * V;
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    int tid = threadIdx.x;
    float best_v = -1e38f;
    int best_i = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < V; i += gridDim.x * blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    s_v[tid] = best_v; s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s]; s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        size_t o = (size_t)t * gridDim.x + blockIdx.x;
        blk_val[o] = s_v[0]; blk_idx[o] = s_i[0];
    }
}

__global__ void qwen4_argmax_stage2_batched_kernel(
    const float* __restrict__ blk_val, const int* __restrict__ blk_idx, int* __restrict__ out_tok, int n_blks
) {
    int t = blockIdx.x;
    const float* bv = blk_val + (size_t)t * n_blks;
    const int*   bi = blk_idx + (size_t)t * n_blks;
    __shared__ float s_v[256];
    __shared__ int s_i[256];
    int tid = threadIdx.x;
    float best_v = (tid < n_blks) ? bv[tid] : -1e38f;
    int best_i = (tid < n_blks) ? bi[tid] : 0;
    s_v[tid] = best_v; s_i[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_v[tid + s] > s_v[tid]) {
            s_v[tid] = s_v[tid + s]; s_i[tid] = s_i[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_tok[t] = s_i[0];
}


// Fast coalesced MoE router: 1 block per token, 256 threads:
//   Step 1: external lamq_bf16_gemv_sm120_kernel computes router_logits[T, 256] (100% coalesced!)
//   Step 2: this 1-block kernel computes softmax + top-8 + norm_topk_prob + sigmoid(sh_gate)
__global__ void qwen4_moe_softmax_topk_sm120_kernel(
    const float* __restrict__ router_logits, // [T, 256]
    const float* __restrict__ sh_gate_raw,   // [T]
    int* __restrict__ topk_idx,              // [T, 8]
    float* __restrict__ topk_w,              // [T, 8]
    float* __restrict__ sh_gate_out,         // [T]
    uint32_t* __restrict__ exp_counts,       // [256] (nullable, CUDA-Graph safe!)
    int T
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int e = threadIdx.x; // 0..255
    __shared__ float s_logits[256];
    s_logits[e] = router_logits[(int64_t)t * 256 + e];
    __syncthreads();

    if (e == 0) {
        sh_gate_out[t] = sigmoid_f32(sh_gate_raw[t]);
        float mx = s_logits[0];
        for (int i = 1; i < 256; ++i) mx = fmaxf(mx, s_logits[i]);
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            s_logits[i] = expf(s_logits[i] - mx);
            sum += s_logits[i];
        }
        float inv_s = 1.0f / sum;
        for (int i = 0; i < 256; ++i) s_logits[i] *= inv_s;

        int idx[8];
        float val[8];
        for (int k = 0; k < 8; ++k) {
            float best = -1.0f;
            int bi = 0;
            for (int i = 0; i < 256; ++i) {
                if (s_logits[i] > best) { best = s_logits[i]; bi = i; }
            }
            idx[k] = bi;
            val[k] = best;
            s_logits[bi] = -2.0f;
        }
        float wsum = 0.0f;
        for (int k = 0; k < 8; ++k) wsum += val[k];
        float inv_w = 1.0f / wsum;
        for (int k = 0; k < 8; ++k) {
            topk_idx[(int64_t)t * 8 + k] = idx[k];
            topk_w[(int64_t)t * 8 + k] = __bfloat162float(__float2bfloat16(val[k] * inv_w));
            if (exp_counts != nullptr) atomicAdd(&exp_counts[idx[k]], 1u);
        }
    }
}


__global__ void qwen4_swiglu_pair_sm120_kernel(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2bfloat16(silu_f32(__bfloat162float(g[i])) * __bfloat162float(u[i]));
    }
}


// Fused MoE weighted reduce + shared expert + HC combine (eliminates 40 launches/tok!)
__global__ void qwen4_moe_reduce_hc_combine_sm120_kernel(
    const float* __restrict__ dn_out,        // [T*8, H]
    const float* __restrict__ topk_w,        // [T, 8]
    const float* __restrict__ sh_out,        // [T, H]
    const float* __restrict__ sh_gate,       // [T]
    const __nv_bfloat16* __restrict__ h_in,  // [T, C*H]
    const __nv_bfloat16* __restrict__ inj,   // [T, C]
    __nv_bfloat16* __restrict__ h_out,       // [T, C*H]
    int T, int C, int H
) {
    int t = blockIdx.y;
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || h >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float dk = __bfloat162float(__float2bfloat16(dn_out[((int64_t)t * 8 + k) * H + h]));
        acc = fmaf(topk_w[(int64_t)t * 8 + k], dk, acc);
    }
    float sh = __bfloat162float(__float2bfloat16(sh_out[(int64_t)t * H + h])) * sh_gate[t];
    float d = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc)) + __bfloat162float(__float2bfloat16(sh))));
    const __nv_bfloat16* hi = h_in + (int64_t)t * C * H;
    __nv_bfloat16* ho = h_out + (int64_t)t * C * H;
    const __nv_bfloat16* ij = inj + (int64_t)t * C;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < C) {
            float hv = __bfloat162float(hi[c * H + h]);
            float iv = __bfloat162float(ij[c]);
            ho[c * H + h] = __float2bfloat16(fmaf(iv, d, hv));
        }
    }
}

// BF16 dn_out variant of qwen4_moe_reduce_hc_combine_sm120_kernel (0-DIFF bit-exact):
// Grid: dim3((H + 255) / 256, T), Block: 256. h_out may alias h_in.
__global__ void qwen4_moe_reduce_hc_combine_bf16_sm120_kernel(
    const __nv_bfloat16* __restrict__ dn_out, // [T*8, H] bf16
    const float* __restrict__ topk_w,         // [T, 8]
    const float* __restrict__ sh_out,         // [T, H]
    const float* __restrict__ sh_gate,        // [T]
    const __nv_bfloat16* __restrict__ h_in,   // [T, C*H]
    const __nv_bfloat16* __restrict__ inj,    // [T, C]
    __nv_bfloat16* __restrict__ h_out,        // [T, C*H] (may alias h_in)
    int T, int C, int H
) {
    int t = blockIdx.y;
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || h >= H) return;
    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float dk = __bfloat162float(dn_out[((int64_t)t * 8 + k) * H + h]);
        acc = fmaf(topk_w[(int64_t)t * 8 + k], dk, acc);
    }
    float sh = __bfloat162float(__float2bfloat16(sh_out[(int64_t)t * H + h])) * sh_gate[t];
    float d = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(acc)) + __bfloat162float(__float2bfloat16(sh))));
    const __nv_bfloat16* hi = h_in + (int64_t)t * C * H;
    __nv_bfloat16* ho = h_out + (int64_t)t * C * H;
    const __nv_bfloat16* ij = inj + (int64_t)t * C;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < C) {
            float hv = __bfloat162float(hi[c * H + h]);
            float iv = __bfloat162float(ij[c]);
            ho[c * H + h] = __float2bfloat16(fmaf(iv, d, hv));
        }
    }
}


// ============================================================================
// Ultra-Fast GQA-8 Split-K Coalesced int4 QSA Attention (SM120)
// - Reads each KV token ONCE for all 8 Q heads (8x less PCIe UVA / VRAM traffic!)
// - 16 parallel splits per KV head = 32 blocks saturating GPU + hiding PCIe latency!
// - 0 __syncthreads() inside KV loop! Coalesced int4 (16B) loads (256B = 16 lanes)!
// - Exact FP32 online softmax -> 0-DIFF greedy parity!
// ============================================================================
static constexpr int QSA_SPLITS = 16;
static inline int qsa_choose_splits(int pos_est, int nq) {
    if (nq >= 8) return (pos_est <= 1024) ? 2 : 4;
    if (nq >= 2) return (pos_est <= 512) ? 2 : ((pos_est <= 2048) ? 4 : 8);
    if (pos_est <= 256) return 2;
    if (pos_est <= 1024) return 4;
    if (pos_est <= 2048) return 8;
    return QSA_SPLITS;
}

struct KVecBf16 { int4 lo; int4 hi; };

template <bool FP4_KV = false, bool K_BF16 = false>
__global__ void qwen4_qsa_attend_gqa8_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, 16, 256]
    const int8_t* __restrict__ k_q8,           // [2, vram_cap, 256]
    const __half* __restrict__ k_sc,           // [2, vram_cap, 8]
    const int8_t* __restrict__ v_q8,           // [2, vram_cap, 256]
    const __half* __restrict__ v_sc,           // [2, vram_cap, 8]
    const int8_t* __restrict__ k_q8_uva,       // [2, uva_cap, 256]
    const __half* __restrict__ k_sc_uva,       // [2, uva_cap, 8]
    const int8_t* __restrict__ v_q8_uva,       // [2, uva_cap, 256]
    const __half* __restrict__ v_sc_uva,       // [2, uva_cap, 8]
    const int* __restrict__ top_groups,        // [T, 512]
    const int* __restrict__ top_counts,        // [T]
    const int* __restrict__ pos_dev,
    int start_pos,
    float* __restrict__ part_m,                // [T, 16, QSA_SPLITS]
    float* __restrict__ part_l,                // [T, 16, QSA_SPLITS]
    float* __restrict__ part_o,                // [T, 16, QSA_SPLITS, 256]
    int T, int vram_cap, int uva_cap, int n_splits = QSA_SPLITS,
    const int* __restrict__ vram_page_tbl = nullptr, int page_shift = 0, int max_log_pages = 0
) {
    // Grid: (2 kv_heads, QSA_SPLITS, T), Block: 128 threads = 8 half-warps (16 lanes each)
    // Wait: 16 lanes x 16 elems = 256 dims! Each half-warp handles 1 of the 8 Q heads?
    // Even better: Block = 256 threads (1 thread per dim d=0..255), OR 16 lanes x 16 dims/lane!
    // Let's use 128 threads = 8 half-warps (hw = 0..7 -> 1 half-warp per Q head, lane16 = 0..15 -> 16 dims/lane!)
    // Actually: if all 8 half-warps share the SAME KV token loaded into smem s_k[256] & s_v[256] via 16 lanes,
    // wait: 16 lanes x int4 = 256 bytes = 1 KV token in 1 coalesced burst!
    // Even simpler & ZERO smem bank conflicts: 256 threads, each thread d=0..255 holds q[0..7] in 8 registers,
    // loads k[d] and v[d] ONCE, does 8 warp-reduces? No, 8 reductions need 1 __syncthreads() per token.
    // With 16 lanes per Q head (half-warp = 16 threads, each thread holds 16 dims = 1 int4!):
    // - Load s_k[256] and s_v[256] once with 32 threads (16 int4 for K, 16 int4 for V) -> 1 __syncthreads() for 4 tokens!
    // Better yet: process 4 KV tokens per __syncthreads() (stage 4 K + 4 V = 2 KB smem!), then all 8 half-warps
    // compute all 4 tokens with ZERO __syncthreads() (only 16-lane __shfl_down_sync)!
    int kv_h = blockIdx.x;   // 0..1
    int sp   = blockIdx.y;   // 0..QSA_SPLITS-1
    int t    = blockIdx.z;   // 0..T-1
    int tid  = threadIdx.x;  // 0..127
    int hw   = tid >> 4;     // 0..7 (Q head offset within KV head!)
    int l16  = tid & 15;     // 0..15 (16 dims per lane: d = l16*16 .. l16*16+15)
    int qh   = kv_h * 8 + hw;

    int pos = (pos_dev != nullptr) ? pos_dev[t] : (start_pos + t);
    int n_grp = top_counts[t];
    int tail_start = ((pos + 1) >> 2) << 2;
    int n_tail = (pos + 1) - tail_start;
    int total_kv = n_grp * 4 + n_tail;

    int per = (total_kv + n_splits - 1) / n_splits;
    int idx0 = sp * per;
    int idx1 = min(total_kv, idx0 + per);

    int64_t out_meta_idx = ((int64_t)t * 16 + qh) * QSA_SPLITS + sp;
    if (idx0 >= idx1) {
        if (l16 == 0) {
            part_m[out_meta_idx] = -1e30f;
            part_l[out_meta_idx] = 0.0f;
        }
        return;
    }

    // Load 16 Q elements for this (qh, l16) into registers (scaled by 1/16)
    float q_reg[16];
    const __nv_bfloat16* qp = q + ((int64_t)t * 16 + qh) * 256 + l16 * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) q_reg[j] = __bfloat162float(qp[j]) * 0.0625f;

    float o_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o_reg[j] = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    static constexpr int KV_BPT = FP4_KV ? 128 : 256;
    static constexpr int K_BPT  = K_BF16 ? 512 : KV_BPT;
    using VecT  = std::conditional_t<FP4_KV, int2, int4>;
    using KVecT = std::conditional_t<K_BF16, KVecBf16, VecT>;

    const int8_t* kh_q8 = k_q8 + (int64_t)kv_h * vram_cap * K_BPT;
    const __half* kh_sc = k_sc + (int64_t)kv_h * vram_cap * 8;
    const int8_t* vh_q8 = v_q8 + (int64_t)kv_h * vram_cap * KV_BPT;
    const __half* vh_sc = v_sc + (int64_t)kv_h * vram_cap * 8;
    const int8_t* kh_q8_u = k_q8_uva ? (k_q8_uva + (int64_t)kv_h * uva_cap * K_BPT) : nullptr;
    const __half* kh_sc_u = k_sc_uva ? (k_sc_uva + (int64_t)kv_h * uva_cap * 8) : nullptr;
    const int8_t* vh_q8_u = v_q8_uva ? (v_q8_uva + (int64_t)kv_h * uva_cap * KV_BPT) : nullptr;
    const __half* vh_sc_u = v_sc_uva ? (v_sc_uva + (int64_t)kv_h * uva_cap * 8) : nullptr;
    const int* tg = top_groups + (int64_t)t * 512;

    // Stage 4 KV tokens at a time into smem
    __shared__ KVecT s_k[4][16];
    __shared__ VecT s_v[4][16];
    __shared__ float s_ks[4][8];
    __shared__ float s_vs[4][8];

    int blk32 = l16 >> 1; // 0..7 (each block of 32 dims spans 2 lanes of 16 dims!)

    for (int base = idx0; base < idx1; base += 4) {
        int nb = min(4, idx1 - base);
        // hw=0..3 loads K[0..3], hw=4..7 loads V[0..3] (100% coalesced VecT bursts!)
        int tok_slot = hw & 3;
        if (tok_slot < nb) {
            int idx = base + tok_slot;
            int kv_pos = (idx < n_grp * 4) ? ((tg[idx >> 2] << 2) + (idx & 3)) : (tail_start + (idx - n_grp * 4));
            bool in_v = (kv_pos < vram_cap);
            int lp = in_v ? kv_pos : (kv_pos - vram_cap);
            if (vram_page_tbl != nullptr) {
                int log_p = kv_pos >> page_shift;
                int pp = (log_p >= 0 && log_p < max_log_pages) ? vram_page_tbl[log_p] : -1;
                if (pp >= 0) {
                    in_v = true;
                    lp = (pp << page_shift) | (kv_pos & ((1 << page_shift) - 1));
                } else {
                    in_v = false;
                    lp = kv_pos;
                }
            }
            if (hw < 4) {
                const int8_t* kp = in_v ? kh_q8 : kh_q8_u;
                const __half* ksp = in_v ? kh_sc : kh_sc_u;
                const bool valid = kp && (K_BF16 || ksp) && lp >= 0 && (in_v ? (lp < vram_cap) : (lp < uva_cap));
                if (valid) {
                    if constexpr (K_BF16) {
                        const int4* k4 = reinterpret_cast<const int4*>(kp + (int64_t)lp * K_BPT);
                        s_k[tok_slot][l16].lo = k4[l16 * 2];
                        s_k[tok_slot][l16].hi = k4[l16 * 2 + 1];
                    } else {
                        s_k[tok_slot][l16] = reinterpret_cast<const VecT*>(kp + (int64_t)lp * K_BPT)[l16];
                        if (l16 < 8) s_ks[tok_slot][l16] = __half2float(ksp[(int64_t)lp * 8 + l16]);
                    }
                } else {
                    s_k[tok_slot][l16] = KVecT{};
                    if constexpr (!K_BF16) {
                        if (l16 < 8) s_ks[tok_slot][l16] = 0.0f;
                    }
                }
            } else {
                const int8_t* vp = in_v ? vh_q8 : vh_q8_u;
                const __half* vsp = in_v ? vh_sc : vh_sc_u;
                const bool valid = vp && vsp && lp >= 0 && (in_v ? (lp < vram_cap) : (lp < uva_cap));
                if (valid) {
                    s_v[tok_slot][l16] = reinterpret_cast<const VecT*>(vp + (int64_t)lp * KV_BPT)[l16];
                    if (l16 < 8) s_vs[tok_slot][l16] = __half2float(vsp[(int64_t)lp * 8 + l16]);
                } else {
                    s_v[tok_slot][l16] = VecT{};
                    if (l16 < 8) s_vs[tok_slot][l16] = 0.0f;
                }
            }
        }
        __syncthreads();

        float scores[4];
        float tile_m = m_max;
        for (int b = 0; b < nb; ++b) {
            KVecT kv = s_k[b][l16];
            float dot = 0.0f;
            if constexpr (K_BF16) {
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
                #pragma unroll
                for (int j = 0; j < 16; ++j) dot = fmaf(q_reg[j], __bfloat162float(kb[j]), dot);
            } else if constexpr (FP4_KV) {
                const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t pk = kb[j];
                    dot = fmaf(q_reg[2 * j],     e2m1_to_f32(pk & 0xFu), dot);
                    dot = fmaf(q_reg[2 * j + 1], e2m1_to_f32(pk >> 4),   dot);
                }
                dot *= s_ks[b][blk32];
            } else {
                const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);
                #pragma unroll
                for (int j = 0; j < 16; ++j) dot = fmaf(q_reg[j], (float)kb[j], dot);
                dot *= s_ks[b][blk32];
            }
            #pragma unroll
            for (int s = 8; s > 0; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s, 16);
            float score = __shfl_sync(0xffffffffu, dot, 0, 16);
            scores[b] = score;
            tile_m = fmaxf(tile_m, score);
        }
        float exp_old = expf(m_max - tile_m);
        l_sum *= exp_old;
        m_max = tile_m;
        #pragma unroll
        for (int j = 0; j < 16; ++j) o_reg[j] *= exp_old;

        for (int b = 0; b < nb; ++b) {
            float exp_cur = expf(scores[b] - m_max);
            l_sum += exp_cur;
            VecT vv = s_v[b][l16];
            float vs_cur = s_vs[b][blk32] * exp_cur;
            if constexpr (FP4_KV) {
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t pv = vb[j];
                    o_reg[2 * j]     = fmaf(e2m1_to_f32(pv & 0xFu), vs_cur, o_reg[2 * j]);
                    o_reg[2 * j + 1] = fmaf(e2m1_to_f32(pv >> 4),   vs_cur, o_reg[2 * j + 1]);
                }
            } else {
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vv);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    o_reg[j] = fmaf((float)vb[j], vs_cur, o_reg[j]);
                }
            }
        }
        __syncthreads();
    }

    if (l16 == 0) {
        part_m[out_meta_idx] = m_max;
        part_l[out_meta_idx] = l_sum;
    }
    float* po = part_o + out_meta_idx * 256 + l16 * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) po[j] = o_reg[j];
}


// ============================================================================
// Batched Full-Attention (10 layers) Decode Kernels (T <= 16, by-value ptrs)
// Collapses 7T..8T per-slot launches/layer -> 7..8 launches/layer at C=2..16.
// ============================================================================
struct FaKvSlotDesc {
    int8_t*    k_q8;
    __half*    k_sc;
    int8_t*    v_q8;
    __half*    v_sc;
    int8_t*    k_q8_uva;
    __half*    k_sc_uva;
    int8_t*    v_q8_uva;
    __half*    v_sc_uva;
    const int* vram_page_tbl;
    int        pos;
    int        vram_cap;
    int        uva_cap;
    int        page_shift;
    int        max_log_pages;
};

struct FaBatchPtrs16 {
    FaKvSlotDesc slot[16];
};

struct FaIdxSlotDesc {
    __nv_bfloat16* qsa_k_raw;
    __nv_bfloat16* qsa_k_cmp;
    int            pos;
    int            max_groups;
};

struct FaIdxBatchPtrs16 {
    FaIdxSlotDesc slot[16];
};

template <bool FP4_KV = false, bool K_BF16 = false>
__global__ void qwen4_kv_write_q8_batch_sm120_kernel(
    const __nv_bfloat16* __restrict__ k_raw, // [T, 2, 256]
    const __nv_bfloat16* __restrict__ v_raw, // [T, 2, 256]
    const __nv_bfloat16* __restrict__ k_norm_w,
    FaBatchPtrs16 slots,
    int T, float eps
) {
    int h = blockIdx.x;  // 0..1
    int b = blockIdx.y;  // 0..T-1
    if (b >= T) return;
    int d = threadIdx.x; // 0..255
    const FaKvSlotDesc& sc = slots.slot[b];
    int pos = sc.pos;

    const __nv_bfloat16* kr = k_raw + ((int64_t)b * 2 + h) * 256;
    const __nv_bfloat16* vr = v_raw + ((int64_t)b * 2 + h) * 256;

    __shared__ float s_k[256];
    __shared__ float s_red[8];
    float kv = __bfloat162float(kr[d]);
    float k2 = kv * kv;
    int lane = d & 31, warp = d >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) k2 += __shfl_down_sync(0xffffffffu, k2, s);
    if (lane == 0) s_red[warp] = k2;
    __syncthreads();
    if (warp == 0) {
        float x = (lane < 8) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) x += __shfl_down_sync(0xffffffffu, x, s);
        if (lane == 0) s_red[0] = rsqrtf(x * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    float kn = kv * s_red[0] * (1.0f + __bfloat162float(k_norm_w[d]));
    s_k[d] = __bfloat162float(__float2bfloat16(kn));
    __syncthreads();

    float k_final;
    if (d < 64) {
        float c, s;
        qwen4_rope_cs(pos, d, c, s);
        float rot = (d < 32) ? (-s_k[d + 32]) : s_k[d - 32];
        k_final = __bfloat162float(__float2bfloat16(s_k[d] * c + rot * s));
    } else {
        k_final = s_k[d];
    }
    float v_final = __bfloat162float(vr[d]);

    float k_abs = fabsf(k_final);
    float v_abs = fabsf(v_final);
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        k_abs = fmaxf(k_abs, __shfl_xor_sync(0xffffffffu, k_abs, s));
        v_abs = fmaxf(v_abs, __shfl_xor_sync(0xffffffffu, v_abs, s));
    }
    bool in_v = (pos < sc.vram_cap);
    int lp = in_v ? pos : (pos - sc.vram_cap);
    if (sc.vram_page_tbl != nullptr) {
        int log_p = pos >> sc.page_shift;
        int pp = (log_p >= 0 && log_p < sc.max_log_pages) ? sc.vram_page_tbl[log_p] : -1;
        if (pp >= 0) {
            in_v = true;
            lp = (pp << sc.page_shift) | (pos & ((1 << sc.page_shift) - 1));
        } else {
            in_v = false;
            lp = pos;
        }
    }
    if (!in_v && (lp < 0 || lp >= sc.uva_cap || !sc.k_q8_uva || !sc.v_q8_uva || !sc.k_sc_uva || !sc.v_sc_uva)) return;
    int stride = in_v ? sc.vram_cap : sc.uva_cap;
    __half k_sc_h = __float2half(1.0f), v_sc_h;
    if constexpr (K_BF16) {
        reinterpret_cast<__nv_bfloat16*>(in_v ? sc.k_q8 : sc.k_q8_uva)[((int64_t)h * stride + lp) * 256 + d] = __float2bfloat16(k_final);
    }
    if constexpr (FP4_KV) {
        float v_scale = fmaxf(v_abs, 1e-8f) * (1.0f / 6.0f);
        v_sc_h = __float2half(v_scale);
        uint32_t vq = f32_to_e2m1(v_final / v_scale);
        uint32_t vq_hi = __shfl_down_sync(0xffffffffu, vq, 1);
        uint32_t kq = 0, kq_hi = 0;
        if constexpr (!K_BF16) {
            float k_scale = fmaxf(k_abs, 1e-8f) * (1.0f / 6.0f);
            k_sc_h = __float2half(k_scale);
            kq = f32_to_e2m1(k_final / k_scale);
            kq_hi = __shfl_down_sync(0xffffffffu, kq, 1);
        }
        if ((d & 1) == 0) {
            int64_t base_q = ((int64_t)h * stride + lp) * 128 + (d >> 1);
            if constexpr (!K_BF16) {
                uint8_t kp = (uint8_t)((kq & 0xFu) | ((kq_hi & 0xFu) << 4));
                (in_v ? sc.k_q8 : sc.k_q8_uva)[base_q] = (int8_t)kp;
            }
            uint8_t vp = (uint8_t)((vq & 0xFu) | ((vq_hi & 0xFu) << 4));
            (in_v ? sc.v_q8 : sc.v_q8_uva)[base_q] = (int8_t)vp;
        }
    } else {
        float v_scale = fmaxf(v_abs, 1e-8f) * (1.0f / 127.0f);
        v_sc_h = __float2half(v_scale);
        int vq = max(-127, min(127, (int)rintf(v_final / v_scale)));
        int64_t base_q = ((int64_t)h * stride + lp) * 256 + d;
        if constexpr (!K_BF16) {
            float k_scale = fmaxf(k_abs, 1e-8f) * (1.0f / 127.0f);
            k_sc_h = __float2half(k_scale);
            int kq = max(-127, min(127, (int)rintf(k_final / k_scale)));
            (in_v ? sc.k_q8 : sc.k_q8_uva)[base_q] = (int8_t)kq;
        }
        (in_v ? sc.v_q8 : sc.v_q8_uva)[base_q] = (int8_t)vq;
    }
    if (lane == 0) {
        int64_t base_s = ((int64_t)h * stride + lp) * 8 + warp;
        if constexpr (!K_BF16) {
            (in_v ? sc.k_sc : sc.k_sc_uva)[base_s] = k_sc_h;
        }
        (in_v ? sc.v_sc : sc.v_sc_uva)[base_s] = v_sc_h;
    }
}

__global__ void qwen4_indexer_compress_batch_sm120_kernel(
    const __nv_bfloat16* __restrict__ iqk,     // [T, 640]
    const __nv_bfloat16* __restrict__ ik_norm, // [128]
    FaIdxBatchPtrs16 idx,
    int T, int raw_cap, float eps
) {
    int b = blockIdx.x;
    if (b >= T) return;
    int d = threadIdx.x; // 0..127
    int lane = d & 31, warp = d >> 5;
    __shared__ float s_m[128];
    __shared__ float s_red[4];

    const FaIdxSlotDesc& sd = idx.slot[b];
    int pos = sd.pos;
    int slot = pos % raw_cap;
    sd.qsa_k_raw[slot * 128 + d] = iqk[(int64_t)b * 640 + 512 + d];
    __syncthreads();

    if ((pos & 3) == 3) {
        int g_start = pos - 3;
        int gid = g_start >> 2;
        if (gid < 0 || gid >= sd.max_groups) return;
        float mean = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            mean += __bfloat162float(sd.qsa_k_raw[((g_start + k) % raw_cap) * 128 + d]);
        }
        mean = __bfloat162float(__float2bfloat16(mean * 0.25f));
        float m2 = mean * mean;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) m2 += __shfl_down_sync(0xffffffffu, m2, s);
        if (lane == 0) s_red[warp] = m2;
        __syncthreads();
        float inv_rms = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
        float normed = mean * inv_rms * (1.0f + __bfloat162float(ik_norm[d]));
        s_m[d] = __bfloat162float(__float2bfloat16(normed));
        __syncthreads();

        if (d < 64) {
            float c, s;
            qwen4_rope_cs(g_start, d, c, s);
            float rot = (d < 32) ? (-s_m[d + 32]) : s_m[d - 32];
            sd.qsa_k_cmp[(int64_t)gid * 128 + d] = __float2bfloat16(s_m[d] * c + rot * s);
        } else {
            sd.qsa_k_cmp[(int64_t)gid * 128 + d] = __float2bfloat16(s_m[d]);
        }
    }
}

__global__ void qwen4_qsa_score_groups_batch_sm120_kernel(
    const __nv_bfloat16* __restrict__ iq, // [T, 4, 128]
    FaIdxBatchPtrs16 idx,
    float* __restrict__ scores,           // [T, max_groups_stride]
    int T, int max_groups_stride
) {
    int t = blockIdx.y;
    if (t >= T) return;
    const FaIdxSlotDesc& sd = idx.slot[t];
    int completed = min(sd.max_groups, (sd.pos + 1) >> 2);
    if (completed <= 512) return;
    int g_first = blockIdx.x * 4;
    if (g_first >= completed) return;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const __nv_bfloat16* q0 = iq + ((int64_t)t * 4 + 0) * 128;
    const __nv_bfloat16* q1 = iq + ((int64_t)t * 4 + 1) * 128;
    const __nv_bfloat16* q2 = iq + ((int64_t)t * 4 + 2) * 128;
    const __nv_bfloat16* q3 = iq + ((int64_t)t * 4 + 3) * 128;
    float rq0[4], rq1[4], rq2[4], rq3[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = lane + k * 32;
        rq0[k] = __bfloat162float(q0[i]);
        rq1[k] = __bfloat162float(q1[i]);
        rq2[k] = __bfloat162float(q2[i]);
        rq3[k] = __bfloat162float(q3[i]);
    }

    int stride = gridDim.x * 4;
    for (int g_base = g_first; g_base < completed; g_base += stride) {
        int g = g_base + warp;
        if (g >= completed) break;
        const __nv_bfloat16* cg = sd.qsa_k_cmp + (int64_t)g * 128;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float c = __bfloat162float(cg[lane + k * 32]);
            d0 = fmaf(rq0[k], c, d0);
            d1 = fmaf(rq1[k], c, d1);
            d2 = fmaf(rq2[k], c, d2);
            d3 = fmaf(rq3[k], c, d3);
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            d0 += __shfl_down_sync(0xffffffffu, d0, s);
            d1 += __shfl_down_sync(0xffffffffu, d1, s);
            d2 += __shfl_down_sync(0xffffffffu, d2, s);
            d3 += __shfl_down_sync(0xffffffffu, d3, s);
        }
        if (lane == 0) {
            float sc = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
            scores[(int64_t)t * max_groups_stride + g] = sc;
        }
    }
}

template <bool FP4_KV = false, bool K_BF16 = false>
__global__ void qwen4_qsa_attend_gqa8_splitk_batch_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, 16, 256]
    FaBatchPtrs16 slots,
    const int* __restrict__ top_groups,        // [T, 512]
    const int* __restrict__ top_counts,        // [T]
    float* __restrict__ part_m,                // [T, 16, QSA_SPLITS]
    float* __restrict__ part_l,                // [T, 16, QSA_SPLITS]
    float* __restrict__ part_o,                // [T, 16, QSA_SPLITS, 256]
    int T, int n_splits
) {
    int kv_h = blockIdx.x;
    int sp   = blockIdx.y;
    int t    = blockIdx.z;
    if (t >= T) return;
    int tid  = threadIdx.x;
    int hw   = tid >> 4;
    int l16  = tid & 15;
    int qh   = kv_h * 8 + hw;

    const FaKvSlotDesc& sc = slots.slot[t];
    int pos = sc.pos;
    int n_grp = top_counts[t];
    int tail_start = ((pos + 1) >> 2) << 2;
    int n_tail = (pos + 1) - tail_start;
    int total_kv = n_grp * 4 + n_tail;

    int per = (total_kv + n_splits - 1) / n_splits;
    int idx0 = sp * per;
    int idx1 = min(total_kv, idx0 + per);

    int64_t out_meta_idx = ((int64_t)t * 16 + qh) * QSA_SPLITS + sp;
    if (idx0 >= idx1) {
        if (l16 == 0) {
            part_m[out_meta_idx] = -1e30f;
            part_l[out_meta_idx] = 0.0f;
        }
        return;
    }

    float q_reg[16];
    const __nv_bfloat16* qp = q + ((int64_t)t * 16 + qh) * 256 + l16 * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) q_reg[j] = __bfloat162float(qp[j]) * 0.0625f;

    float o_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o_reg[j] = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    static constexpr int KV_BPT = FP4_KV ? 128 : 256;
    static constexpr int K_BPT  = K_BF16 ? 512 : KV_BPT;
    using VecT  = std::conditional_t<FP4_KV, int2, int4>;
    using KVecT = std::conditional_t<K_BF16, KVecBf16, VecT>;

    const int8_t* kh_q8 = sc.k_q8 + (int64_t)kv_h * sc.vram_cap * K_BPT;
    const __half* kh_sc = sc.k_sc + (int64_t)kv_h * sc.vram_cap * 8;
    const int8_t* vh_q8 = sc.v_q8 + (int64_t)kv_h * sc.vram_cap * KV_BPT;
    const __half* vh_sc = sc.v_sc + (int64_t)kv_h * sc.vram_cap * 8;
    const int8_t* kh_q8_u = sc.k_q8_uva ? (sc.k_q8_uva + (int64_t)kv_h * sc.uva_cap * K_BPT) : nullptr;
    const __half* kh_sc_u = sc.k_sc_uva ? (sc.k_sc_uva + (int64_t)kv_h * sc.uva_cap * 8) : nullptr;
    const int8_t* vh_q8_u = sc.v_q8_uva ? (sc.v_q8_uva + (int64_t)kv_h * sc.uva_cap * KV_BPT) : nullptr;
    const __half* vh_sc_u = sc.v_sc_uva ? (sc.v_sc_uva + (int64_t)kv_h * sc.uva_cap * 8) : nullptr;
    const int* tg = top_groups + (int64_t)t * 512;

    __shared__ KVecT s_k[4][16];
    __shared__ VecT s_v[4][16];
    __shared__ float s_ks[4][8];
    __shared__ float s_vs[4][8];
    int blk32 = l16 >> 1;

    for (int base = idx0; base < idx1; base += 4) {
        int nb = min(4, idx1 - base);
        int tok_slot = hw & 3;
        if (tok_slot < nb) {
            int idx_i = base + tok_slot;
            int kv_pos = (idx_i < n_grp * 4) ? ((tg[idx_i >> 2] << 2) + (idx_i & 3)) : (tail_start + (idx_i - n_grp * 4));
            bool in_v = (kv_pos < sc.vram_cap);
            int lp = in_v ? kv_pos : (kv_pos - sc.vram_cap);
            if (sc.vram_page_tbl != nullptr) {
                int log_p = kv_pos >> sc.page_shift;
                int pp = (log_p >= 0 && log_p < sc.max_log_pages) ? sc.vram_page_tbl[log_p] : -1;
                if (pp >= 0) {
                    in_v = true;
                    lp = (pp << sc.page_shift) | (kv_pos & ((1 << sc.page_shift) - 1));
                } else {
                    in_v = false;
                    lp = kv_pos;
                }
            }
            if (hw < 4) {
                const int8_t* kp = in_v ? kh_q8 : kh_q8_u;
                const __half* ksp = in_v ? kh_sc : kh_sc_u;
                const bool valid = kp && (K_BF16 || ksp) && lp >= 0 && (in_v ? (lp < sc.vram_cap) : (lp < sc.uva_cap));
                if (valid) {
                    if constexpr (K_BF16) {
                        const int4* k4 = reinterpret_cast<const int4*>(kp + (int64_t)lp * K_BPT);
                        s_k[tok_slot][l16].lo = k4[l16 * 2];
                        s_k[tok_slot][l16].hi = k4[l16 * 2 + 1];
                    } else {
                        s_k[tok_slot][l16] = reinterpret_cast<const VecT*>(kp + (int64_t)lp * K_BPT)[l16];
                        if (l16 < 8) s_ks[tok_slot][l16] = __half2float(ksp[(int64_t)lp * 8 + l16]);
                    }
                } else {
                    s_k[tok_slot][l16] = KVecT{};
                    if constexpr (!K_BF16) {
                        if (l16 < 8) s_ks[tok_slot][l16] = 0.0f;
                    }
                }
            } else {
                const int8_t* vp = in_v ? vh_q8 : vh_q8_u;
                const __half* vsp = in_v ? vh_sc : vh_sc_u;
                const bool valid = vp && vsp && lp >= 0 && (in_v ? (lp < sc.vram_cap) : (lp < sc.uva_cap));
                if (valid) {
                    s_v[tok_slot][l16] = reinterpret_cast<const VecT*>(vp + (int64_t)lp * KV_BPT)[l16];
                    if (l16 < 8) s_vs[tok_slot][l16] = __half2float(vsp[(int64_t)lp * 8 + l16]);
                } else {
                    s_v[tok_slot][l16] = VecT{};
                    if (l16 < 8) s_vs[tok_slot][l16] = 0.0f;
                }
            }
        }
        __syncthreads();

        float scores[4];
        float tile_m = m_max;
        for (int b = 0; b < nb; ++b) {
            KVecT kv = s_k[b][l16];
            float dot = 0.0f;
            if constexpr (K_BF16) {
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
                #pragma unroll
                for (int j = 0; j < 16; ++j) dot = fmaf(q_reg[j], __bfloat162float(kb[j]), dot);
            } else if constexpr (FP4_KV) {
                const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t pk = kb[j];
                    dot = fmaf(q_reg[2 * j],     e2m1_to_f32(pk & 0xFu), dot);
                    dot = fmaf(q_reg[2 * j + 1], e2m1_to_f32(pk >> 4),   dot);
                }
                dot *= s_ks[b][blk32];
            } else {
                const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);
                #pragma unroll
                for (int j = 0; j < 16; ++j) dot = fmaf(q_reg[j], (float)kb[j], dot);
                dot *= s_ks[b][blk32];
            }
            #pragma unroll
            for (int s = 8; s > 0; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s, 16);
            float score = __shfl_sync(0xffffffffu, dot, 0, 16);
            scores[b] = score;
            tile_m = fmaxf(tile_m, score);
        }
        float exp_old = expf(m_max - tile_m);
        l_sum *= exp_old;
        m_max = tile_m;
        #pragma unroll
        for (int j = 0; j < 16; ++j) o_reg[j] *= exp_old;

        for (int b = 0; b < nb; ++b) {
            float exp_cur = expf(scores[b] - m_max);
            l_sum += exp_cur;
            VecT vv = s_v[b][l16];
            float vs_cur = s_vs[b][blk32] * exp_cur;
            if constexpr (FP4_KV) {
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t pv = vb[j];
                    o_reg[2 * j]     = fmaf(e2m1_to_f32(pv & 0xFu), vs_cur, o_reg[2 * j]);
                    o_reg[2 * j + 1] = fmaf(e2m1_to_f32(pv >> 4),   vs_cur, o_reg[2 * j + 1]);
                }
            } else {
                const int8_t* vb = reinterpret_cast<const int8_t*>(&vv);
                #pragma unroll
                for (int j = 0; j < 16; ++j) o_reg[j] = fmaf((float)vb[j], vs_cur, o_reg[j]);
            }
        }
        __syncthreads();
    }

    if (l16 == 0) {
        part_m[out_meta_idx] = m_max;
        part_l[out_meta_idx] = l_sum;
    }
    float* po = part_o + out_meta_idx * 256 + l16 * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) po[j] = o_reg[j];
}

__global__ void qwen4_qsa_splitk_reduce_kernel(
    const float* __restrict__ part_m,          // [T, 16, QSA_SPLITS]
    const float* __restrict__ part_l,          // [T, 16, QSA_SPLITS]
    const float* __restrict__ part_o,          // [T, 16, QSA_SPLITS, 256]
    const __nv_bfloat16* __restrict__ gate,    // [T, 16, 256]
    __nv_bfloat16* __restrict__ out,           // [T, 16, 256]
    int T, int n_splits = QSA_SPLITS
) {
    // Grid: (16, T), Block: 256
    int h = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int64_t base_m = ((int64_t)t * 16 + h) * QSA_SPLITS;

    float gm = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        if (part_l[base_m + sp] > 0.0f) gm = fmaxf(gm, part_m[base_m + sp]);
    }
    float gl = 0.0f;
    float go = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float pl = part_l[base_m + sp];
        if (pl > 0.0f) {
            float sc = expf(part_m[base_m + sp] - gm);
            gl += pl * sc;
            go += part_o[(base_m + sp) * 256 + d] * sc;
        }
    }
    float val = (gl > 0.0f) ? (go / gl) : 0.0f;
    int64_t oi = ((int64_t)t * 16 + h) * 256 + d;
    float g = __bfloat162float(gate[oi]);
    out[oi] = __float2bfloat16(val * (1.0f / (1.0f + expf(-g))));
}

// Wave 9: Zero-Extra-VRAM Union-KV Staging for 256K Prefill UVA INT8 KV
// Collect unique UVA groups (g >= vram_groups) across a prefill tile of T tokens.
__global__ void qwen4_qsa_collect_uva_groups_kernel(
    const int* __restrict__ top_groups, // [T, 512]
    const int* __restrict__ top_counts, // [T]
    int start_pos,
    int T,
    int vram_groups,
    int active_groups,
    int max_stage_g,
    int* __restrict__ uva_map,          // [max_groups], -1 for [vram_groups..active_groups)
    int* __restrict__ unique_g,         // [max_stage_g]
    int* __restrict__ u_cnt             // [1], initialized to 0
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int n_grp = top_counts[t];
    const int* tg = top_groups + (int64_t)t * 512;
    for (int i = tid; i < n_grp; i += blockDim.x) {
        int g = tg[i];
        if (g >= vram_groups && g < active_groups) {
            if (uva_map[g] == -1) {
                if (atomicCAS(&uva_map[g], -1, -2) == -1) {
                    int slot = atomicAdd(u_cnt, 1);
                    if (slot < max_stage_g) {
                        unique_g[slot] = g;
                        uva_map[g] = slot;
                    } else {
                        uva_map[g] = -3;
                    }
                }
            }
        }
    }
    if (tid == 0) {
        int pos = start_pos + t;
        int tail_g = (pos + 1) >> 2;
        int n_tail = (pos + 1) - (tail_g << 2);
        if (n_tail > 0 && tail_g >= vram_groups && tail_g < active_groups) {
            if (uva_map[tail_g] == -1) {
                if (atomicCAS(&uva_map[tail_g], -1, -2) == -1) {
                    int slot = atomicAdd(u_cnt, 1);
                    if (slot < max_stage_g) {
                        unique_g[slot] = tail_g;
                        uva_map[tail_g] = slot;
                    } else {
                        uva_map[tail_g] = -3;
                    }
                }
            }
        }
    }
}

// Coalesced 128B-burst gather of unique UVA INT8 KV groups into VRAM scratch (d_w_dequant).
// Grid: (2 kv_heads, min(256, max_stage_g)), Block: 128 threads.
template <bool FP4_KV = false>
__global__ void qwen4_qsa_stage_uva_groups_kernel(
    const int8_t* __restrict__ k_q8_uva, // [2, uva_cap, 256|128]
    const __half* __restrict__ k_sc_uva, // [2, uva_cap, 8]
    const int8_t* __restrict__ v_q8_uva, // [2, uva_cap, 256|128]
    const __half* __restrict__ v_sc_uva, // [2, uva_cap, 8]
    const int* __restrict__ unique_g,    // [max_stage_g]
    const int* __restrict__ u_cnt_ptr,   // [1]
    int vram_cap,
    int uva_cap,
    int max_stage_g,
    int8_t* __restrict__ st_k_q8,        // [2, max_stage_g * 4, 256|128]
    __half* __restrict__ st_k_sc,        // [2, max_stage_g * 4, 8]
    int8_t* __restrict__ st_v_q8,        // [2, max_stage_g * 4, 256|128]
    __half* __restrict__ st_v_sc         // [2, max_stage_g * 4, 8]
) {
    static constexpr int KV_BPT = FP4_KV ? 128 : 256;
    using VecT = std::conditional_t<FP4_KV, int2, int4>;

    int kv_h = blockIdx.x;
    int u_cnt = min(*u_cnt_ptr, max_stage_g);
    if (u_cnt <= 0 || uva_cap <= 0 || !k_q8_uva || !v_q8_uva || !k_sc_uva || !v_sc_uva) return;

    int tid = threadIdx.x; // 0..127
    int is_v = tid >> 6;   // 0=K, 1=V
    int loc  = tid & 63;   // 0..63 VecTs (4 tokens * 16 VecTs)
    int tok  = loc >> 4;   // 0..3
    int l16  = loc & 15;   // 0..15

    int64_t stage_cap_tok = (int64_t)max_stage_g * 4;
    const int8_t* src_q8 = (is_v ? v_q8_uva : k_q8_uva) + (int64_t)kv_h * uva_cap * KV_BPT;
    int8_t*       dst_q8 = (is_v ? st_v_q8  : st_k_q8)  + (int64_t)kv_h * stage_cap_tok * KV_BPT;
    const __half* src_ks = k_sc_uva + (int64_t)kv_h * uva_cap * 8;
    const __half* src_vs = v_sc_uva + (int64_t)kv_h * uva_cap * 8;
    __half*       dst_ks = st_k_sc  + (int64_t)kv_h * stage_cap_tok * 8;
    __half*       dst_vs = st_v_sc  + (int64_t)kv_h * stage_cap_tok * 8;

    for (int slot = blockIdx.y; slot < u_cnt; slot += gridDim.y) {
        int g = unique_g[slot];
        int lp0 = (g << 2) - vram_cap;
        int dst0 = slot << 2;
        if (lp0 + tok >= 0 && lp0 + tok < uva_cap) {
            reinterpret_cast<VecT*>(dst_q8 + (int64_t)(dst0 + tok) * KV_BPT)[l16] =
                reinterpret_cast<const VecT*>(src_q8 + (int64_t)(lp0 + tok) * KV_BPT)[l16];
        }
        if (tid < 8) {
            int s_v = tid >> 2;
            int stok = tid & 3;
            if (lp0 + stok >= 0 && lp0 + stok < uva_cap) {
                if (s_v == 0) {
                    reinterpret_cast<int4*>(dst_ks + (int64_t)(dst0 + stok) * 8)[0] =
                        reinterpret_cast<const int4*>(src_ks + (int64_t)(lp0 + stok) * 8)[0];
                } else {
                    reinterpret_cast<int4*>(dst_vs + (int64_t)(dst0 + stok) * 8)[0] =
                        reinterpret_cast<const int4*>(src_vs + (int64_t)(lp0 + stok) * 8)[0];
                }
            }
        }
    }
}

// Direct 1-Pass No-SplitK GQA-8 QSA Attention for T >= 32 (Prefill & T=64/128 Verify)
// Grid: (2 kv_heads, T), Block: 128 threads -> 2*T blocks saturate all 70 SMs with ZERO split-K scratch or reduce!
template <bool FP4_KV = false, bool K_BF16 = false>
__global__ void qwen4_qsa_attend_gqa8_direct_kernel(
    const __nv_bfloat16* __restrict__ q,       // [T, 16, 256]
    const int8_t* __restrict__ k_q8,           // [2, vram_cap, 256]
    const __half* __restrict__ k_sc,           // [2, vram_cap, 8]
    const int8_t* __restrict__ v_q8,           // [2, vram_cap, 256]
    const __half* __restrict__ v_sc,           // [2, vram_cap, 8]
    const int8_t* __restrict__ k_q8_uva,       // [2, uva_cap, 256]
    const __half* __restrict__ k_sc_uva,       // [2, uva_cap, 8]
    const int8_t* __restrict__ v_q8_uva,       // [2, uva_cap, 256]
    const __half* __restrict__ v_sc_uva,       // [2, uva_cap, 8]
    const int* __restrict__ top_groups,        // [T, 512]
    const int* __restrict__ top_counts,        // [T]
    const int* __restrict__ pos_dev,
    int start_pos,
    const __nv_bfloat16* __restrict__ gate,    // [T, 16, 256]
    __nv_bfloat16* __restrict__ out,           // [T, 16, 256]
    int T, int vram_cap, int uva_cap,
    const int* __restrict__ uva_map = nullptr,
    const int8_t* __restrict__ st_k_q8 = nullptr,
    const __half* __restrict__ st_k_sc = nullptr,
    const int8_t* __restrict__ st_v_q8 = nullptr,
    const __half* __restrict__ st_v_sc = nullptr,
    int max_stage_g = 0,
    const int* __restrict__ vram_page_tbl = nullptr, int page_shift = 0, int max_log_pages = 0
) {
    int kv_h = blockIdx.x;   // 0..1
    int t    = blockIdx.y;   // 0..T-1
    if (t >= T) return;
    int tid  = threadIdx.x;  // 0..127
    int hw   = tid >> 4;     // 0..7
    int l16  = tid & 15;     // 0..15
    int qh   = kv_h * 8 + hw;

    int pos = (pos_dev != nullptr) ? pos_dev[t] : (start_pos + t);
    int n_grp = top_counts[t];
    int tail_start = ((pos + 1) >> 2) << 2;
    int n_tail = (pos + 1) - tail_start;
    int total_kv = n_grp * 4 + n_tail;

    float q_reg[16];
    const __nv_bfloat16* qp = q + ((int64_t)t * 16 + qh) * 256 + l16 * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) q_reg[j] = __bfloat162float(qp[j]) * 0.0625f;

    float o_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) o_reg[j] = 0.0f;
    float m_max = -1e30f;
    float l_sum = 0.0f;

    static constexpr int KV_BPT = FP4_KV ? 128 : 256;
    static constexpr int K_BPT  = K_BF16 ? 512 : KV_BPT;
    using VecT  = std::conditional_t<FP4_KV, int2, int4>;
    using KVecT = std::conditional_t<K_BF16, KVecBf16, VecT>;

    const int8_t* kh_q8 = k_q8 + (int64_t)kv_h * vram_cap * K_BPT;
    const __half* kh_sc = k_sc + (int64_t)kv_h * vram_cap * 8;
    const int8_t* vh_q8 = v_q8 + (int64_t)kv_h * vram_cap * KV_BPT;
    const __half* vh_sc = v_sc + (int64_t)kv_h * vram_cap * 8;
    const int8_t* kh_q8_u = k_q8_uva ? (k_q8_uva + (int64_t)kv_h * uva_cap * K_BPT) : nullptr;
    const __half* kh_sc_u = k_sc_uva ? (k_sc_uva + (int64_t)kv_h * uva_cap * 8) : nullptr;
    const int8_t* vh_q8_u = v_q8_uva ? (v_q8_uva + (int64_t)kv_h * uva_cap * KV_BPT) : nullptr;
    const __half* vh_sc_u = v_sc_uva ? (v_sc_uva + (int64_t)kv_h * uva_cap * 8) : nullptr;
    int64_t stage_cap_tok = (int64_t)max_stage_g * 4;
    const int8_t* st_kh_q8 = st_k_q8 ? (st_k_q8 + (int64_t)kv_h * stage_cap_tok * K_BPT) : nullptr;
    const __half* st_kh_sc = st_k_sc ? (st_k_sc + (int64_t)kv_h * stage_cap_tok * 8) : nullptr;
    const int8_t* st_vh_q8 = st_v_q8 ? (st_v_q8 + (int64_t)kv_h * stage_cap_tok * KV_BPT) : nullptr;
    const __half* st_vh_sc = st_v_sc ? (st_v_sc + (int64_t)kv_h * stage_cap_tok * 8) : nullptr;
    const int* tg = top_groups + (int64_t)t * 512;

    // Wave 16F: 8-token KV tile -> 2x fewer __syncthreads(), 2x fewer o_reg rescales, 2x MLP!
    __shared__ KVecT s_k[8][16];
    __shared__ VecT s_v[8][16];
    __shared__ float s_ks[8][8];
    __shared__ float s_vs[8][8];

    int blk32 = l16 >> 1;

    for (int base = 0; base < total_kv; base += 8) {
        int nb = min(8, total_kv - base);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int tok_slot = (hw & 3) + p * 4;
            if (tok_slot < nb) {
                int idx = base + tok_slot;
                int kv_pos = (idx < n_grp * 4) ? ((tg[idx >> 2] << 2) + (idx & 3)) : (tail_start + (idx - n_grp * 4));
                bool in_v = (kv_pos < vram_cap);
                int lp;
                const int8_t* kp; const __half* ksp;
                const int8_t* vp; const __half* vsp;
                if (vram_page_tbl != nullptr) {
                    int log_p = kv_pos >> page_shift;
                    int pp = (log_p >= 0 && log_p < max_log_pages) ? vram_page_tbl[log_p] : -1;
                    if (pp >= 0) {
                        lp = (pp << page_shift) | (kv_pos & ((1 << page_shift) - 1));
                        kp = kh_q8; ksp = kh_sc; vp = vh_q8; vsp = vh_sc;
                    } else {
                        lp = kv_pos;
                        kp = kh_q8_u; ksp = kh_sc_u; vp = vh_q8_u; vsp = vh_sc_u;
                    }
                } else if (in_v) {
                    lp = kv_pos;
                    kp = kh_q8; ksp = kh_sc; vp = vh_q8; vsp = vh_sc;
                } else {
                    int st_slot = (uva_map != nullptr) ? uva_map[kv_pos >> 2] : -1;
                    if (st_slot >= 0) {
                        lp = (st_slot << 2) + (kv_pos & 3);
                        kp = st_kh_q8; ksp = st_kh_sc; vp = st_vh_q8; vsp = st_vh_sc;
                    } else {
                        lp = kv_pos - vram_cap;
                        kp = kh_q8_u; ksp = kh_sc_u; vp = vh_q8_u; vsp = vh_sc_u;
                    }
                }
                if (hw < 4) {
                    if constexpr (K_BF16) {
                        const int4* k4 = reinterpret_cast<const int4*>(kp + (int64_t)lp * K_BPT);
                        s_k[tok_slot][l16].lo = __ldg(&k4[l16 * 2]);
                        s_k[tok_slot][l16].hi = __ldg(&k4[l16 * 2 + 1]);
                    } else {
                        s_k[tok_slot][l16] = __ldg(&reinterpret_cast<const VecT*>(kp + (int64_t)lp * K_BPT)[l16]);
                        if (l16 < 8) s_ks[tok_slot][l16] = __half2float(__ldg(&ksp[(int64_t)lp * 8 + l16]));
                    }
                } else {
                    s_v[tok_slot][l16] = __ldg(&reinterpret_cast<const VecT*>(vp + (int64_t)lp * KV_BPT)[l16]);
                    if (l16 < 8) s_vs[tok_slot][l16] = __half2float(__ldg(&vsp[(int64_t)lp * 8 + l16]));
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int sb = 0; sb < nb; sb += 4) {
            int sub_nb = min(4, nb - sb);
            float scores[4];
            float tile_m = m_max;
            for (int b = 0; b < sub_nb; ++b) {
                KVecT kv = s_k[sb + b][l16];
                float dot = 0.0f;
                if constexpr (K_BF16) {
                    const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) dot = fmaf(q_reg[j], __bfloat162float(kb[j]), dot);
                } else if constexpr (FP4_KV) {
                    const uint8_t* kb = reinterpret_cast<const uint8_t*>(&kv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint8_t pk = kb[j];
                        dot = fmaf(q_reg[2 * j],     e2m1_to_f32(pk & 0xFu), dot);
                        dot = fmaf(q_reg[2 * j + 1], e2m1_to_f32(pk >> 4),   dot);
                    }
                    dot *= s_ks[sb + b][blk32];
                } else {
                    const int8_t* kb = reinterpret_cast<const int8_t*>(&kv);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) dot = fmaf(q_reg[j], (float)kb[j], dot);
                    dot *= s_ks[sb + b][blk32];
                }
                #pragma unroll
                for (int s = 8; s > 0; s >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, s, 16);
                float score = __shfl_sync(0xffffffffu, dot, 0, 16);
                scores[b] = score;
                tile_m = fmaxf(tile_m, score);
            }
            float exp_old = expf(m_max - tile_m);
            l_sum *= exp_old;
            m_max = tile_m;
            #pragma unroll
            for (int j = 0; j < 16; ++j) o_reg[j] *= exp_old;

            for (int b = 0; b < sub_nb; ++b) {
                float exp_cur = expf(scores[b] - m_max);
                l_sum += exp_cur;
                VecT vv = s_v[sb + b][l16];
                float vs_cur = s_vs[sb + b][blk32] * exp_cur;
                if constexpr (FP4_KV) {
                    const uint8_t* vb = reinterpret_cast<const uint8_t*>(&vv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint8_t pv = vb[j];
                        o_reg[2 * j]     = fmaf(e2m1_to_f32(pv & 0xFu), vs_cur, o_reg[2 * j]);
                        o_reg[2 * j + 1] = fmaf(e2m1_to_f32(pv >> 4),   vs_cur, o_reg[2 * j + 1]);
                    }
                } else {
                    const int8_t* vb = reinterpret_cast<const int8_t*>(&vv);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        o_reg[j] = fmaf((float)vb[j], vs_cur, o_reg[j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    const __nv_bfloat16* gp = gate + ((int64_t)t * 16 + qh) * 256 + l16 * 16;
    __nv_bfloat16* op = out + ((int64_t)t * 16 + qh) * 256 + l16 * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float g = __bfloat162float(gp[j]);
        op[j] = __float2bfloat16(o_reg[j] * inv_l * (1.0f / (1.0f + expf(-g))));
    }
}

// ============================================================================
// Wave 16B-1: Fused GDN in_proj_a + in_proj_b (Decode + Prefill T=1..16, 0-DIFF)
//   Reads x [T, H] ONCE per (row, t) and computes both:
//     out_a[t, row] = dot(x[t, :], wa[row, :])
//     out_b[t, row] = dot(x[t, :], wb[row, :])
//   Grid: dim3(32, T), Block: 256 (0 dynamic SMEM, 64 B static SMEM)
//   Saves 30 kernel launches/step and 50% d_h_in global reads vs two run_bf16_linear calls.
// ============================================================================
template <typename Tout>
__device__ __forceinline__ Tout qwen4_cast_ab_out(float v) {
    if constexpr (sizeof(Tout) == 2) return __float2bfloat16(v);
    else return v;
}

template <typename Tout>
__device__ __forceinline__ void qwen4_gdn_in_proj_ab_impl(
    const __nv_bfloat16* __restrict__ x,   // [T, H] bf16
    const __nv_bfloat16* __restrict__ wa,  // [32, H] bf16
    const __nv_bfloat16* __restrict__ wb,  // [32, H] bf16
    Tout* __restrict__ out_a,              // [T, 32]
    Tout* __restrict__ out_b,              // [T, 32]
    int T, int H
) {
    int row = blockIdx.x; // 0..31
    int t   = blockIdx.y; // 0..T-1
    if (row >= 32 || t >= T) return;

    const __nv_bfloat16* x_row  = x  + (int64_t)t * H;
    const __nv_bfloat16* wa_row = wa + (int64_t)row * H;
    const __nv_bfloat16* wb_row = wb + (int64_t)row * H;

    float acc_a = 0.0f;
    float acc_b = 0.0f;

    int h8 = H >> 3;
    const uint4* x8  = reinterpret_cast<const uint4*>(x_row);
    const uint4* wa8 = reinterpret_cast<const uint4*>(wa_row);
    const uint4* wb8 = reinterpret_cast<const uint4*>(wb_row);

    for (int i = threadIdx.x; i < h8; i += blockDim.x) {
        uint4 xv = x8[i];
        uint4 av = wa8[i];
        uint4 bv = wb8[i];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&av);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 xf = __bfloat1622float2(xp[k]);
            float2 af = __bfloat1622float2(ap[k]);
            float2 bf = __bfloat1622float2(bp[k]);
            acc_a = fmaf(af.x, xf.x, acc_a);
            acc_a = fmaf(af.y, xf.y, acc_a);
            acc_b = fmaf(bf.x, xf.x, acc_b);
            acc_b = fmaf(bf.y, xf.y, acc_b);
        }
    }

    int tail_start = h8 << 3;
    for (int i = tail_start + threadIdx.x; i < H; i += blockDim.x) {
        float xf = __bfloat162float(x_row[i]);
        acc_a = fmaf(__bfloat162float(wa_row[i]), xf, acc_a);
        acc_b = fmaf(__bfloat162float(wb_row[i]), xf, acc_b);
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        acc_a += __shfl_down_sync(0xffffffffu, acc_a, s);
        acc_b += __shfl_down_sync(0xffffffffu, acc_b, s);
    }

    __shared__ float s_red[2][8];
    if (lane == 0) {
        s_red[0][warp] = acc_a;
        s_red[1][warp] = acc_b;
    }
    __syncthreads();

    if (warp == 0) {
        int n_warps = blockDim.x >> 5;
        float va = (lane < n_warps) ? s_red[0][lane] : 0.0f;
        float vb = (lane < n_warps) ? s_red[1][lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s > 0; s >>= 1) {
            va += __shfl_down_sync(0xffffffffu, va, s);
            vb += __shfl_down_sync(0xffffffffu, vb, s);
        }
        if (lane == 0) {
            int64_t idx = (int64_t)t * 32 + row;
            out_a[idx] = qwen4_cast_ab_out<Tout>(va);
            out_b[idx] = qwen4_cast_ab_out<Tout>(vb);
        }
    }
}

__global__ void qwen4_gdn_in_proj_ab_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wa,
    const __nv_bfloat16* __restrict__ wb,
    float* __restrict__ out_a,
    float* __restrict__ out_b,
    int T, int H
) {
    qwen4_gdn_in_proj_ab_impl<float>(x, wa, wb, out_a, out_b, T, H);
}

__global__ void qwen4_gdn_in_proj_ab_bf16_sm120_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ wa,
    const __nv_bfloat16* __restrict__ wb,
    __nv_bfloat16* __restrict__ out_a,
    __nv_bfloat16* __restrict__ out_b,
    int T, int H
) {
    qwen4_gdn_in_proj_ab_impl<__nv_bfloat16>(x, wa, wb, out_a, out_b, T, H);
}

// ============================================================================
// Wave 16B-2: Chunkwise Parallel WY GDN Recurrence (C_GDN = 64, Prefill T >= 128)
//   Exact Qwen4 GDN math (32 v_heads, 16 k_heads rep=2, D=128):
//     q = L2norm(q_raw) * (1/sqrt(128)), k = L2norm(k_raw)
//     g_t = A_exp_neg[hv] * softplus(a_t + dt_bias[hv]), G_t = cumsum(g_t)
//     beta_t = sigmoid(b_t)
//     M = I + tril(diag(beta) * exp(G_i - G_j) * (K @ K^T), -1), T_mat = M^{-1}
//     W = T_mat @ (diag(beta * exp(G)) @ K)            [num_chunks, 32, 64, 128] fp32
//     U = T_mat @ (diag(beta) @ V)                     [num_chunks, 32, 64, 128] fp32
//     K_decay[s] = exp(G_last - G_s) * k_s             [num_chunks, 32, 64, 128] fp32
//     QK_lower[t,s] = exp(G_t - G_s) * (q_t . k_s)     (t >= s, computed in SMEM)
//     O_intra = QK_lower @ U                           [num_chunks, 32, 64, 128] fp32
//     Q_eff   = diag(exp(G)) @ Q - QK_lower @ W        [num_chunks, 32, 64, 128] fp32
//     g_last_exp = exp(G_{L-1})                        [num_chunks, 32] fp32
//
//   State recurrence (sequential over num_chunks = (T + 63) / 64):
//     Delta = U - W @ S                                [L, 128]
//     O     = O_intra + Q_eff @ S                      -> out_raw [T, 4096] bf16
//     S     = g_last_exp * S + K_decay^T @ Delta       [128, 128] fp32 (in-place)
//   Followed by qwen4_gdn_norm_gate_sm120_kernel<<<dim3(32, T), 128, 0, stream>>>.
//
//   Scratch Memory Budget (0 MiB net VRAM by aliasing d_moe_dn + d_moe_dn_rot/d_w_dequant):
//     Let NC = (T + 63) / 64. Each [NC, 32, 64, 128] fp32 tensor = NC * 1,048,576 B (1.0 MiB/chunk).
//     - Group A (4 tensors: W, U, K_decay, Q_eff) = 4 * NC MiB  -> alias d_moe_dn (pf_chunk * 65536 B = 4 * (pf_chunk/64) MiB)
//     - Group B (O_intra + g_last_exp)            = 1 * NC MiB + 128 * NC B -> alias d_moe_dn_rot (or d_w_dequant for T <= 2048)
// ============================================================================
static constexpr int Q4_GDN_WY_CHUNK = 64;

__host__ __device__ __forceinline__ size_t qwen4_gdn_wy_tensor_bytes(int T) {
    size_t nc = (size_t)((T + Q4_GDN_WY_CHUNK - 1) / Q4_GDN_WY_CHUNK);
    return nc * 32ULL * 64ULL * 128ULL * sizeof(float); // 1 MiB per chunk
}

__host__ __device__ __forceinline__ size_t qwen4_gdn_wy_scratch_bytes(int T) {
    size_t nc = (size_t)((T + Q4_GDN_WY_CHUNK - 1) / Q4_GDN_WY_CHUNK);
    return 5ULL * qwen4_gdn_wy_tensor_bytes(T) + nc * 32ULL * sizeof(float);
}

// Kernel 2A: Chunkwise Parallel WY Prep
// Grid: dim3((T + 63) / 64, 32), Block: 256 threads
// Static SMEM: 43,008 B (42.0 KB <= 48 KB, 0 dynamic SMEM, no cudaFuncSetAttribute required)
__global__ void qwen4_gdn_wy_prep_sm120_kernel(
    const __nv_bfloat16* __restrict__ conv_out, // [T, 8192] bf16 ([q:2048, k:2048, v:4096])
    const __nv_bfloat16* __restrict__ b_p,      // [T, 32] bf16
    const __nv_bfloat16* __restrict__ a_p,      // [T, 32] bf16
    const float* __restrict__ A_exp_neg,        // [32] fp32
    const float* __restrict__ dt_bias,          // [32] fp32
    float* __restrict__ d_W,                    // [NC, 32, 64, 128] fp32
    float* __restrict__ d_U,                    // [NC, 32, 64, 128] fp32
    float* __restrict__ d_K_decay,              // [NC, 32, 64, 128] fp32
    float* __restrict__ d_Q_eff,                // [NC, 32, 64, 128] fp32
    float* __restrict__ d_O_intra,              // [NC, 32, 64, 128] fp32
    float* __restrict__ d_g_last_exp,           // [NC, 32] fp32
    int T
) {
    constexpr int C = 64;
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    int chunk = blockIdx.x;
    int hv    = blockIdx.y; // 0..31
    int hk    = hv >> 1;    // 0..15
    int tid   = threadIdx.x; // 0..255
    int lane  = tid & 31;
    int warp  = tid >> 5;   // 0..7

    int t0 = chunk * C;
    int L  = T - t0;
    if (L <= 0) return;
    if (L > C) L = C;

    __shared__ float s_T[64][65];     // 16,640 B (holds M then T_mat = M^{-1})
    __shared__ float s_QK[64][65];    // 16,640 B (holds QK_lower)
    __shared__ float s_ktile[64][17]; //  4,352 B (16-col tile for K / W / U)
    __shared__ float s_qtile[64][17]; //  4,352 B (16-col tile for Q / Q_decay)
    __shared__ float s_g[64];         //    256 B (cumulative log-decay G_t)
    __shared__ float s_beta[64];      //    256 B
    __shared__ float s_qnorm[64];     //    256 B
    __shared__ float s_knorm[64];     //    256 B

    // Phase 1: g_cum and beta
    float A_neg = A_exp_neg[hv];
    float dt_b  = dt_bias[hv];
    if (tid < C) {
        if (tid < L) {
            int64_t gt_idx = (int64_t)(t0 + tid) * 32 + hv;
            s_g[tid]    = A_neg * softplus_f32(__bfloat162float(a_p[gt_idx]) + dt_b);
            s_beta[tid] = sigmoid_f32(__bfloat162float(b_p[gt_idx]));
        } else {
            s_g[tid]    = 0.0f;
            s_beta[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float run = 0.0f;
        for (int i = 0; i < L; ++i) {
            run += s_g[i];
            s_g[i] = run;
        }
        d_g_last_exp[(int64_t)chunk * 32 + hv] = expf(s_g[L - 1]);
    }
    __syncthreads();

    float g_last = s_g[L - 1];
    int64_t ch_off = ((int64_t)chunk * 32 + hv) * 64 * 128;
    float* W_out       = d_W       + ch_off;
    float* U_out       = d_U       + ch_off;
    float* K_decay_out = d_K_decay + ch_off;
    float* Q_eff_out   = d_Q_eff   + ch_off;
    float* O_intra_out = d_O_intra + ch_off;

    // Phase 2: L2 norms of q and k + write K_decay[t, d]
    for (int t = warp; t < L; t += 8) {
        const __nv_bfloat16* ct = conv_out + (int64_t)(t0 + t) * 8192;
        const __nv_bfloat16* qp = ct + hk * 128;
        const __nv_bfloat16* kp = ct + 2048 + hk * 128;

        float q0 = __bfloat162float(qp[lane]);
        float q1 = __bfloat162float(qp[lane + 32]);
        float q2 = __bfloat162float(qp[lane + 64]);
        float q3 = __bfloat162float(qp[lane + 96]);

        float k0 = __bfloat162float(kp[lane]);
        float k1 = __bfloat162float(kp[lane + 32]);
        float k2 = __bfloat162float(kp[lane + 64]);
        float k3 = __bfloat162float(kp[lane + 96]);

        float qs = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        float ks = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            qs += __shfl_down_sync(0xffffffffu, qs, s);
            ks += __shfl_down_sync(0xffffffffu, ks, s);
        }
        qs = __shfl_sync(0xffffffffu, qs, 0);
        ks = __shfl_sync(0xffffffffu, ks, 0);

        float qn = rsqrtf(qs + 1e-6f) * Q_SCALE;
        float kn = rsqrtf(ks + 1e-6f);
        if (lane == 0) {
            s_qnorm[t] = qn;
            s_knorm[t] = kn;
        }
        float kd_scale = kn * expf(g_last - s_g[t]);
        float* kdst = K_decay_out + t * 128;
        kdst[lane]      = k0 * kd_scale;
        kdst[lane + 32] = k1 * kd_scale;
        kdst[lane + 64] = k2 * kd_scale;
        kdst[lane + 96] = k3 * kd_scale;
    }
    if (tid < C && tid >= L) {
        s_qnorm[tid] = 0.0f;
        s_knorm[tid] = 0.0f;
    }
    __syncthreads();

    // Phase 3: Compute lower-triangular M = I + A (in s_T) and QK_lower (in s_QK)
    // Map 256 threads: row = tid >> 2 (0..63), cg = tid & 3 (16 cols: cg, cg+4, ..., cg+60)
    int row = tid >> 2;
    int cg  = tid & 3;
    float kk_acc[16];
    float qk_acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        kk_acc[j] = 0.0f;
        qk_acc[j] = 0.0f;
    }

    int load_t0 = tid >> 4; // 0..15 (4 rows per thread)
    int load_d  = tid & 15; // 0..15
    for (int d0 = 0; d0 < 128; d0 += 16) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = load_t0 + r * 16;
            if (t < L) {
                const __nv_bfloat16* ct = conv_out + (int64_t)(t0 + t) * 8192;
                s_qtile[t][load_d] = __bfloat162float(ct[hk * 128 + d0 + load_d]) * s_qnorm[t];
                s_ktile[t][load_d] = __bfloat162float(ct[2048 + hk * 128 + d0 + load_d]) * s_knorm[t];
            } else {
                s_qtile[t][load_d] = 0.0f;
                s_ktile[t][load_d] = 0.0f;
            }
        }
        __syncthreads();

        if (row < L) {
            #pragma unroll
            for (int dd = 0; dd < 16; ++dd) {
                float kr = s_ktile[row][dd];
                float qr = s_qtile[row][dd];
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    int col = cg + (j << 2);
                    if (col <= row) {
                        float kc = s_ktile[col][dd];
                        kk_acc[j] = fmaf(kr, kc, kk_acc[j]);
                        qk_acc[j] = fmaf(qr, kc, qk_acc[j]);
                    }
                }
            }
        }
        __syncthreads();
    }

    float g_row    = s_g[row];
    float beta_row = s_beta[row];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int col = cg + (j << 2);
        if (row < L && col < L) {
            if (col < row) {
                float dec = expf(g_row - s_g[col]);
                s_T[row][col]  = beta_row * dec * kk_acc[j];
                s_QK[row][col] = dec * qk_acc[j];
            } else if (col == row) {
                s_T[row][col]  = 1.0f;
                s_QK[row][col] = qk_acc[j];
            } else {
                s_T[row][col]  = 0.0f;
                s_QK[row][col] = 0.0f;
            }
        } else {
            s_T[row][col]  = (row == col) ? 1.0f : 0.0f;
            s_QK[row][col] = 0.0f;
        }
    }
    __syncthreads();

    // Phase 4: In-place unit lower-triangular inversion T_mat = M^{-1} in s_T[64][65]
    // Row i: T[i][j] = -sum_{k=j}^{i-1} M[i][k] * T[k][j] for 0 <= j < i
    for (int i = 1; i < L; ++i) {
        float sum = 0.0f;
        if (tid < i) {
            for (int k = tid; k < i; ++k) {
                sum = fmaf(s_T[i][k], s_T[k][tid], sum);
            }
        }
        __syncthreads();
        if (tid < i) {
            s_T[i][tid] = -sum;
        }
        __syncthreads();
    }

    // Phase 5: Compute W, Q_eff, U, O_intra in 8 tiles of 16 cols (d0 = 0..112)
    // Thread mapping: load_t0 = tid >> 4 (0..15 -> 4 rows), load_d = tid & 15 (0..15)
    for (int d0 = 0; d0 < 128; d0 += 16) {
        // 5a: Load W_rhs = diag(beta * exp(G)) * K and Q_decay = diag(exp(G)) * Q
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = load_t0 + r * 16;
            if (t < L) {
                const __nv_bfloat16* ct = conv_out + (int64_t)(t0 + t) * 8192;
                float eg = expf(s_g[t]);
                s_ktile[t][load_d] = __bfloat162float(ct[2048 + hk * 128 + d0 + load_d]) * (s_knorm[t] * s_beta[t] * eg);
                s_qtile[t][load_d] = __bfloat162float(ct[hk * 128 + d0 + load_d]) * (s_qnorm[t] * eg);
            } else {
                s_ktile[t][load_d] = 0.0f;
                s_qtile[t][load_d] = 0.0f;
            }
        }
        __syncthreads();

        // W = T_mat @ W_rhs
        float w_val[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = load_t0 + r * 16;
            float acc = 0.0f;
            if (t < L) {
                for (int s = 0; s <= t; ++s) {
                    acc = fmaf(s_T[t][s], s_ktile[s][load_d], acc);
                }
            }
            w_val[r] = acc;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = load_t0 + r * 16;
            s_ktile[t][load_d] = w_val[r];
            if (t < L) W_out[t * 128 + d0 + load_d] = w_val[r];
        }
        __syncthreads();

        // Q_eff = Q_decay - QK_lower @ W
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = load_t0 + r * 16;
            if (t < L) {
                float acc = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    acc = fmaf(s_QK[t][s], s_ktile[s][load_d], acc);
                }
                Q_eff_out[t * 128 + d0 + load_d] = s_qtile[t][load_d] - acc;
            }
        }
        __syncthreads();

        // 5b: Load U_rhs = diag(beta) * V
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = load_t0 + r * 16;
            if (t < L) {
                const __nv_bfloat16* ct = conv_out + (int64_t)(t0 + t) * 8192;
                s_ktile[t][load_d] = __bfloat162float(ct[4096 + hv * 128 + d0 + load_d]) * s_beta[t];
            } else {
                s_ktile[t][load_d] = 0.0f;
            }
        }
        __syncthreads();

        // U = T_mat @ U_rhs
        float u_val[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = load_t0 + r * 16;
            float acc = 0.0f;
            if (t < L) {
                for (int s = 0; s <= t; ++s) {
                    acc = fmaf(s_T[t][s], s_ktile[s][load_d], acc);
                }
            }
            u_val[r] = acc;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = load_t0 + r * 16;
            s_ktile[t][load_d] = u_val[r];
            if (t < L) U_out[t * 128 + d0 + load_d] = u_val[r];
        }
        __syncthreads();

        // O_intra = QK_lower @ U
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = load_t0 + r * 16;
            if (t < L) {
                float acc = 0.0f;
                for (int s = 0; s <= t; ++s) {
                    acc = fmaf(s_QK[t][s], s_ktile[s][load_d], acc);
                }
                O_intra_out[t * 128 + d0 + load_d] = acc;
            }
        }
        __syncthreads();
    }
}

// Kernel 2B: Chunkwise Parallel WY State Recurrence (Sequential over NC = (T + 63) / 64 chunks)
// Grid: dim3(4, 32) = 128 blocks (saturates all 70 SMs on RTX 5070 Ti), Block: 128 threads
// Static SMEM: 25,152 B (24.6 KB <= 48 KB, 0 dynamic SMEM, S[128, 32] stays 100% in registers!)
// Followed by qwen4_gdn_norm_gate_sm120_kernel<<<dim3(32, T), 128, 0, stream>>> for exact RMSNorm + sigmoid gate.
__global__ void qwen4_gdn_wy_state_sm120_kernel(
    const float* __restrict__ d_W,          // [NC, 32, 64, 128] fp32
    const float* __restrict__ d_U,          // [NC, 32, 64, 128] fp32
    const float* __restrict__ d_K_decay,    // [NC, 32, 64, 128] fp32
    const float* __restrict__ d_Q_eff,      // [NC, 32, 64, 128] fp32
    const float* __restrict__ d_O_intra,    // [NC, 32, 64, 128] fp32
    const float* __restrict__ d_g_last_exp, // [NC, 32] fp32
    float* __restrict__ S,                  // [32, 128, 128] fp32 (IN-PLACE)
    __nv_bfloat16* __restrict__ out_raw,    // [T, 4096] bf16 (pre-norm output)
    int T
) {
    constexpr int C = 64;
    constexpr int TB = 8; // 8-token tile -> low register pressure, 0 spills!

    int bx   = blockIdx.x;  // 0..3 (32 cols per block)
    int hv   = blockIdx.y;  // 0..31
    int tid  = threadIdx.x; // 0..127
    int col  = tid & 31;    // 0..31
    int rg   = tid >> 5;    // 0..3 (rows rg*32 .. rg*32+31)
    int j    = bx * 32 + col;
    int row0 = rg * 32;

    __shared__ float s_mat[TB][129];      //  4,128 B (W / Q_eff / K_decay tile)
    __shared__ float s_Delta[C][33];      //  8,448 B (Delta[0..L-1, j])
    __shared__ float s_red[4][TB][33];    //  4,224 B (4-warp row-group reduction)
    // Total static SMEM = 16,800 B (16.4 KB)!

    float* Sh = S + (int64_t)hv * 128 * 128;
    float s_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        s_reg[r] = Sh[(row0 + r) * 128 + j];
    }

    int num_chunks = (T + C - 1) / C;
    for (int c = 0; c < num_chunks; ++c) {
        int t0 = c * C;
        int L  = T - t0;
        if (L > C) L = C;

        int64_t ch_off = ((int64_t)c * 32 + hv) * 64 * 128;
        const float* W_c       = d_W       + ch_off;
        const float* U_c       = d_U       + ch_off;
        const float* K_decay_c = d_K_decay + ch_off;
        const float* Q_eff_c   = d_Q_eff   + ch_off;
        const float* O_intra_c = d_O_intra + ch_off;
        float g_exp = d_g_last_exp[(int64_t)c * 32 + hv];

        // 1. Delta = U - W @ S (tiled by TB=8 tokens)
        for (int tb = 0; tb < L; tb += TB) {
            int nb = L - tb;
            if (nb > TB) nb = TB;
            for (int k = 0; k < nb; ++k) {
                s_mat[k][tid] = W_c[(tb + k) * 128 + tid];
            }
            __syncthreads();

            float acc[TB];
            #pragma unroll
            for (int k = 0; k < TB; ++k) acc[k] = 0.0f;
            for (int r = 0; r < 32; ++r) {
                float sr = s_reg[r];
                int ri = row0 + r;
                #pragma unroll
                for (int k = 0; k < TB; ++k) {
                    if (k < nb) acc[k] = fmaf(s_mat[k][ri], sr, acc[k]);
                }
            }
            #pragma unroll
            for (int k = 0; k < TB; ++k) {
                if (k < nb) s_red[rg][k][col] = acc[k];
            }
            __syncthreads();

            for (int k = rg; k < nb; k += 4) {
                float ws = s_red[0][k][col] + s_red[1][k][col] + s_red[2][k][col] + s_red[3][k][col];
                s_Delta[tb + k][col] = U_c[(tb + k) * 128 + j] - ws;
            }
            __syncthreads();
        }

        // 2. O = O_intra + Q_eff @ S -> out_raw (bf16)
        for (int tb = 0; tb < L; tb += TB) {
            int nb = L - tb;
            if (nb > TB) nb = TB;
            for (int k = 0; k < nb; ++k) {
                s_mat[k][tid] = Q_eff_c[(tb + k) * 128 + tid];
            }
            __syncthreads();

            float acc[TB];
            #pragma unroll
            for (int k = 0; k < TB; ++k) acc[k] = 0.0f;
            for (int r = 0; r < 32; ++r) {
                float sr = s_reg[r];
                int ri = row0 + r;
                #pragma unroll
                for (int k = 0; k < TB; ++k) {
                    if (k < nb) acc[k] = fmaf(s_mat[k][ri], sr, acc[k]);
                }
            }
            #pragma unroll
            for (int k = 0; k < TB; ++k) {
                if (k < nb) s_red[rg][k][col] = acc[k];
            }
            __syncthreads();

            for (int k = rg; k < nb; k += 4) {
                float qs = s_red[0][k][col] + s_red[1][k][col] + s_red[2][k][col] + s_red[3][k][col];
                float o_val = O_intra_c[(tb + k) * 128 + j] + qs;
                out_raw[(int64_t)(t0 + tb + k) * 4096 + hv * 128 + j] = __float2bfloat16(o_val);
            }
            __syncthreads();
        }

        // 3. S = g_last_exp * S + K_decay^T @ Delta
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            s_reg[r] *= g_exp;
        }
        for (int tb = 0; tb < L; tb += TB) {
            int nb = L - tb;
            if (nb > TB) nb = TB;
            for (int k = 0; k < nb; ++k) {
                s_mat[k][tid] = K_decay_c[(tb + k) * 128 + tid];
            }
            __syncthreads();

            for (int k = 0; k < nb; ++k) {
                float dk = s_Delta[tb + k][col];
                #pragma unroll
                for (int r = 0; r < 32; ++r) {
                    s_reg[r] = fmaf(s_mat[k][row0 + r], dk, s_reg[r]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        Sh[(row0 + r) * 128 + j] = s_reg[r];
    }
}

} // namespace lamq
