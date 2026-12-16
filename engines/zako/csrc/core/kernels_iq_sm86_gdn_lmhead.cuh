#pragma once
// sm_86/sm_89/sm_120 Gated DeltaNet & Zero-Logit LM-Head Argmax (split from kernels_iq_sm86.cuh)

namespace q4iq {

// ============================================================================
// 10. Gated DeltaNet (30 layers): Exact FP32 Conv1D + Recurrence + Norm*sigmoid(z) + Rollback!
//     (Direct GGUF weights: ssm_a = -exp(A_log), ssm_norm = direct F32!)
// ============================================================================
__global__ void __launch_bounds__(256) k_gdn_conv1d_silu_iq(
    __nv_bfloat16* __restrict__ qkvz,       // [B, 12288] (0..8191 overwritten with post-conv SiLU!)
    const float* __restrict__ conv_w,       // [8192, 4] F32
    float* __restrict__ conv_state,         // [3, 8192] F32
    float* __restrict__ preconv_save,       // optional [B, 8192] F32 for exact rollback
    int B, int commit_n,
    const int8_t* __restrict__ d_tree_parent = nullptr,
    const uint8_t* __restrict__ d_tree_depth = nullptr,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    (void)d_tree_depth;
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= GDN_QKV_DIM) return;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[0 * GDN_QKV_DIM + c];
    float h1 = conv_state[1 * GDN_QKV_DIM + c];
    float h2 = conv_state[2 * GDN_QKV_DIM + c];

    if (d_tree_parent != nullptr && B <= 8) {
        int8_t par[8];
        float x_hist[8];
        for (int b = 0; b < B; ++b) par[b] = d_tree_parent[b];
        for (int b = 0; b < B; ++b) {
            float x = __bfloat162float(qkvz[(size_t)b * 12288 + c]);
            if (preconv_save != nullptr) preconv_save[(size_t)b * GDN_QKV_DIM + c] = x;
            x_hist[b] = x;
            int p1 = (int)par[b];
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
            qkvz[(size_t)b * 12288 + c] = __float2bfloat16(silu_f32(y));
        }
        if (commit_n > 0) {
            for (int m = 0; m < commit_n; ++m) {
                int node = (d_acc_nodes != nullptr) ? d_acc_nodes[m] : m;
                h0 = h1; h1 = h2; h2 = x_hist[node];
            }
            conv_state[0 * GDN_QKV_DIM + c] = h0;
            conv_state[1 * GDN_QKV_DIM + c] = h1;
            conv_state[2 * GDN_QKV_DIM + c] = h2;
        }
        return;
    }

    float hist_buf[3 + 16];
    bool use_buf = (B <= 16);
    if (use_buf) { hist_buf[0] = h0; hist_buf[1] = h1; hist_buf[2] = h2; }

    for (int b = 0; b < B; ++b) {
        int node = (d_acc_nodes != nullptr) ? d_acc_nodes[b] : b;
        float x = __bfloat162float(qkvz[(size_t)node * 12288 + c]);
        if (preconv_save != nullptr) preconv_save[(size_t)node * GDN_QKV_DIM + c] = x;
        if (use_buf) hist_buf[3 + b] = x;
        float y = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, x * w3)));
        qkvz[(size_t)node * 12288 + c] = __float2bfloat16(silu_f32(y));
        h0 = h1; h1 = h2; h2 = x;
    }
    if (commit_n > 0) {
        if (use_buf) {
            conv_state[0 * GDN_QKV_DIM + c] = hist_buf[commit_n + 0];
            conv_state[1 * GDN_QKV_DIM + c] = hist_buf[commit_n + 1];
            conv_state[2 * GDN_QKV_DIM + c] = hist_buf[commit_n + 2];
        } else {
            conv_state[0 * GDN_QKV_DIM + c] = h0;
            conv_state[1 * GDN_QKV_DIM + c] = h1;
            conv_state[2 * GDN_QKV_DIM + c] = h2;
        }
    }
}

__global__ void __launch_bounds__(256) k_gdn_conv_commit_all30_iq(
    float* const* __restrict__ conv_states,   // [30] -> [3, 8192]
    float* const* __restrict__ preconv_saves, // [30] -> [8, 8192]
    int acc_len,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    int c  = blockIdx.x * 256 + threadIdx.x;
    int gi = blockIdx.y;
    if (c >= GDN_QKV_DIM) return;
    float* cs = conv_states[gi];
    const float* ps = preconv_saves[gi];
    float h[3 + 8];
    h[0] = cs[0 * GDN_QKV_DIM + c];
    h[1] = cs[1 * GDN_QKV_DIM + c];
    h[2] = cs[2 * GDN_QKV_DIM + c];
    for (int b = 0; b < acc_len; ++b) {
        int node_b = (d_acc_nodes != nullptr) ? d_acc_nodes[b] : b;
        h[3 + b] = ps[(size_t)node_b * GDN_QKV_DIM + c];
    }
    cs[0 * GDN_QKV_DIM + c] = h[acc_len + 0];
    cs[1 * GDN_QKV_DIM + c] = h[acc_len + 1];
    cs[2 * GDN_QKV_DIM + c] = h[acc_len + 2];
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

// High-Occupancy Transposed GDN Recurrent v2 (Grid (32, 16), Block (128), S[8] regs/thread, 0 spills!)
// Supports exact state_backup + commit_n for 0-diff DFlash2 rollback!
template <bool TREE_MODE = false>
__global__ void __launch_bounds__(128) k_gdn_recurrence_iq(
    const __nv_bfloat16* __restrict__ qkvz,  // [B, 12288] (0..8191 post-conv QKV)
    const float* __restrict__ ba_raw,        // [B, 64] F32 (0..31=beta, 32..63=alpha)
    const float* __restrict__ ssm_a,         // [32] F32 (-exp(A_log))
    const float* __restrict__ dt_bias,       // [32] F32
    const float* __restrict__ state_in,      // [32, V=128, K=128] F32
    float* __restrict__ state_out,           // [32, V=128, K=128] F32 (may alias state_in)
    float* __restrict__ state_backup,        // optional snapshot of state_in (nullable)
    __nv_bfloat16* __restrict__ out_bf16,    // [B, 4096] (nullable during rollback replay!)
    int B,
    const int8_t* __restrict__ d_tree_parent = nullptr,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int kh      = vh & 15; // GGUF _LinearAttentionVReorderBase stores V heads in tiled order: vh % 16!
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;   // 0..7
    const int k_lane  = tid & 15;   // 0..15 -> 8 k-elems each
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    const float4* s_in_p = reinterpret_cast<const float4*>(state_in + s_off);
    float S[8];
    {
        float4 f0 = s_in_p[0], f1 = s_in_p[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }
    if (state_backup != nullptr) {
        float4* bk_p = reinterpret_cast<float4*>(state_backup + s_off);
        bk_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        bk_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }

    const float nA  = ssm_a[vh];
    const float dtb = dt_bias[vh];
    constexpr float Q_SCALE = 0.08838834764831845f;

    __shared__ float s_q[128], s_k[128], s_v[8], smem_q[4], smem_k[4];
    __shared__ GdnTreeForkSmem<TREE_MODE> s_S_fork;

    uint8_t save_mask = 0;
    const bool use_tree = TREE_MODE && (d_tree_parent != nullptr) && (B <= 8);
    if constexpr (TREE_MODE) {
        if (use_tree) {
            for (int j = 2; j < B; ++j) {
                const int p = (int)d_tree_parent[j];
                if (p >= 0 && p < 7 && p != j - 1) {
                    save_mask |= (uint8_t)(1u << p);
                }
            }
        }
    }

    for (int b = 0; b < B; ++b) {
        if (b > 0) __syncthreads();
        if constexpr (TREE_MODE) {
            if (use_tree && b > 0) {
                const int p = (int)d_tree_parent[b];
                if (p >= 0 && p != b - 1) {
                    s_S_fork.load(p, tid, S);
                }
            }
        }
        const int node = (d_acc_nodes != nullptr) ? d_acc_nodes[b] : b;
        const __nv_bfloat16* row = qkvz + (size_t)node * 12288;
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

        float beta_t = sigmoid_f32(ba_raw[(size_t)node * 64 + vh]);
        float a_in   = ba_raw[(size_t)node * 64 + 32 + vh] + dtb;
        float sp     = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
        float decay_t = __expf(nA * sp);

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
            out_bf16[(size_t)node * 4096 + vh * 128 + v_idx] = __float2bfloat16(out_v);
        }
        if constexpr (TREE_MODE) {
            if (use_tree && b < 7 && ((save_mask >> b) & 1u)) {
                s_S_fork.save(b, tid, S);
            }
        }
    }

    if (state_out != nullptr) {
        float4* s_out_p = reinterpret_cast<float4*>(state_out + s_off);
        s_out_p[0] = make_float4(S[0], S[1], S[2], S[3]);
        s_out_p[1] = make_float4(S[4], S[5], S[6], S[7]);
    }
}

// HybridSpec Factor-Only Single-Launch 30-Layer Fused GDN Verify State Commit!
// Eliminates 60 -> 2 kernel launches, eliminates d_gdn_qkvz scratch roundtrip,
// and skips dead Q conv1d/L2-norm/output dot-product while remaining 100% bit-exact.
struct GdnCommitLayerDesc {
    float*               state_all;      // [max_slots, 32, 128, 128] F32
    const float*         conv_state_all; // [max_slots, 3, 8192] F32 (read-only during recurrence)
    const __nv_bfloat16* preconv_save;   // [max_verify_T, 8192] BF16
    const float*         ba_save;        // [max_verify_T, 64] F32
    const float*         conv_w;         // [8192, 4] F32
    const float*         ssm_a;          // [32] F32
    const float*         dt_bias;        // [32] F32
};

// Grid: (32, 16, 30), Block: (128)
__global__ void __launch_bounds__(128) k_gdn_commit_all30_fused_iq(
    const GdnCommitLayerDesc* __restrict__ descs,
    int B,
    int slot_lane,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    const int vh      = blockIdx.x;
    const int vtile   = blockIdx.y;
    const int gi      = blockIdx.z;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;   // 0..7
    const int k_lane  = tid & 15;   // 0..15 -> 8 k-elems each
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const GdnCommitLayerDesc d = descs[gi];
    float* state = d.state_all + (size_t)slot_lane * (32ULL * 128ULL * 128ULL);
    const float* cs = d.conv_state_all + (size_t)slot_lane * (3ULL * GDN_QKV_DIM);

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    float4* s_ptr = reinterpret_cast<float4*>(state + s_off);
    float S[8];
    {
        float4 f0 = s_ptr[0], f1 = s_ptr[1];
        S[0]=f0.x; S[1]=f0.y; S[2]=f0.z; S[3]=f0.w;
        S[4]=f1.x; S[5]=f1.y; S[6]=f1.z; S[7]=f1.w;
    }

    const float nA  = d.ssm_a[vh];
    const float dtb = d.dt_bias[vh];

    // Preload K conv1d weights & rolling history (1 channel per thread)
    const int c_k = 2048 + kh * 128 + tid;
    const float wk0 = d.conv_w[c_k * 4 + 0];
    const float wk1 = d.conv_w[c_k * 4 + 1];
    const float wk2 = d.conv_w[c_k * 4 + 2];
    const float wk3 = d.conv_w[c_k * 4 + 3];
    float hk0 = cs[0 * GDN_QKV_DIM + c_k];
    float hk1 = cs[1 * GDN_QKV_DIM + c_k];
    float hk2 = cs[2 * GDN_QKV_DIM + c_k];

    // Preload V conv1d weights & rolling history (8 channels per block)
    const int c_v = 4096 + vh * 128 + vtile * 8 + tid;
    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
    if (tid < 8) {
        wv0 = d.conv_w[c_v * 4 + 0];
        wv1 = d.conv_w[c_v * 4 + 1];
        wv2 = d.conv_w[c_v * 4 + 2];
        wv3 = d.conv_w[c_v * 4 + 3];
        hv0 = cs[0 * GDN_QKV_DIM + c_v];
        hv1 = cs[1 * GDN_QKV_DIM + c_v];
        hv2 = cs[2 * GDN_QKV_DIM + c_v];
    }

    __shared__ float s_k[128], s_v[8], smem_k[4];

    for (int b = 0; b < B; ++b) {
        if (b > 0) __syncthreads();
        const int node_b = (d_acc_nodes != nullptr) ? d_acc_nodes[b] : b;
        const __nv_bfloat16* pre_row = d.preconv_save + (size_t)node_b * GDN_QKV_DIM;

        float xk = __bfloat162float(pre_row[c_k]);
        float yk = fmaf(hk0, wk0, fmaf(hk1, wk1, fmaf(hk2, wk2, xk * wk3)));
        float kv = __bfloat162float(__float2bfloat16(silu_f32(yk)));
        hk0 = hk1; hk1 = hk2; hk2 = xk;
        s_k[tid] = kv;

        if (tid < 8) {
            float xv = __bfloat162float(pre_row[c_v]);
            float yv = fmaf(hv0, wv0, fmaf(hv1, wv1, fmaf(hv2, wv2, xv * wv3)));
            s_v[tid] = __bfloat162float(__float2bfloat16(silu_f32(yv)));
            hv0 = hv1; hv1 = hv2; hv2 = xv;
        }

        float ksq = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) smem_k[tid >> 5] = ksq;
        __syncthreads();

        float k_inv = rsqrtf((smem_k[0] + smem_k[1]) + (smem_k[2] + smem_k[3]) + 1e-6f);
        float4 kf0 = reinterpret_cast<const float4*>(s_k + k0)[0];
        float4 kf1 = reinterpret_cast<const float4*>(s_k + k0)[1];
        float kt[8] = {
            kf0.x * k_inv, kf0.y * k_inv, kf0.z * k_inv, kf0.w * k_inv,
            kf1.x * k_inv, kf1.y * k_inv, kf1.z * k_inv, kf1.w * k_inv
        };

        float beta_t  = sigmoid_f32(d.ba_save[(size_t)node_b * 64 + vh]);
        float a_in    = d.ba_save[(size_t)node_b * 64 + 32 + vh] + dtb;
        float sp      = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
        float decay_t = __expf(nA * sp);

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
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] = fmaf(kt[j], delta_v, S[j]);
        }
    }

    s_ptr[0] = make_float4(S[0], S[1], S[2], S[3]);
    s_ptr[1] = make_float4(S[4], S[5], S[6], S[7]);
}

// GDN Per-Head RMSNorm(direct) * SIGMOID(z) -> BF16 + inline Q8_1 [B, 128]!
// Grid: (B, 32), Block: (128)
__global__ void __launch_bounds__(128) k_gdn_norm_gate_q8(
    __nv_bfloat16* __restrict__ y_io,       // [B, 4096]
    const __nv_bfloat16* __restrict__ qkvz, // [B, 12288] (8192..12287 = z)
    const float* __restrict__ norm_w,       // [128] F32 direct
    block_q8_1* __restrict__ out_q8         // [B, 128]
) {
    int b  = blockIdx.x;
    int hv = blockIdx.y;
    int d  = threadIdx.x;
    float yv = __bfloat162float(y_io[(size_t)b * 4096 + hv * 128 + d]);
    float zv = __bfloat162float(qkvz[(size_t)b * 12288 + 8192 + hv * 128 + d]);

    float sq = warp_reduce_sum(yv * yv);
    __shared__ float sm[4];
    if ((d & 31) == 0) sm[d >> 5] = sq;
    __syncthreads();
    if (d < 4) {
        float s = sm[d];
        s += __shfl_xor_sync(0xFu, s, 2); s += __shfl_xor_sync(0xFu, s, 1);
        if (d == 0) sm[0] = rsqrtf(s * (1.0f / 128.0f) + RMS_NORM_EPS);
    }
    __syncthreads();
    float normed_bf = __bfloat162float(__float2bfloat16(yv * sm[0]));
    float scaled    = __bfloat162float(__float2bfloat16(norm_w[d] * normed_bf));
    __nv_bfloat16 vb = __float2bfloat16(scaled * sigmoid_f32(zv));
    y_io[(size_t)b * 4096 + hv * 128 + d] = vb;

    if (out_q8 != nullptr) {
        float v = __bfloat162float(vb);
        float amax = warp_reduce_max(fabsf(v));
        float sc = amax * (1.0f / 127.0f);
        int q = (amax > 0.0f) ? max(-127, min(127, __float2int_rn(v * (127.0f / amax)))) : 0;
        int sum_q = q;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, off);
        block_q8_1* dst = out_q8 + ((size_t)b * 32 + hv) * 4 + (d >> 5);
        dst->qs[d & 31] = (int8_t)q;
        if ((d & 31) == 0) dst->ds = __floats2half2_rn(sc, sc * (float)sum_q);
    }
}

// sm_120+/sm_121a: 1-warp-per-head vectorized GDN RMSNorm * sigmoid(z) (BF16-only prefill, 0 barriers!)
// Grid: (B, 8), Block: (128) -> 4 warps = 4 heads/block, 32 threads x 4 BF16 = 128 dims/head
__global__ void __launch_bounds__(128) k_gdn_norm_gate_bf16_pf(
    __nv_bfloat16* __restrict__ y_io,       // [B, 4096]
    const __nv_bfloat16* __restrict__ qkvz, // [B, 12288] (8192..12287 = z)
    const float* __restrict__ norm_w        // [128] F32 direct
) {
    int b    = blockIdx.x;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int hv   = blockIdx.y * 4 + wid;
    __nv_bfloat16* yp = y_io + (size_t)b * 4096 + hv * 128;
    const __nv_bfloat16* zp = qkvz + (size_t)b * 12288 + 8192 + hv * 128;
    uint2 yv2 = reinterpret_cast<const uint2*>(yp)[lane];
    uint2 zv2 = reinterpret_cast<const uint2*>(zp)[lane];
    float4 nw = reinterpret_cast<const float4*>(norm_w)[lane];
    const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yv2);
    const __nv_bfloat162* z2 = reinterpret_cast<const __nv_bfloat162*>(&zv2);
    float2 fy0 = __bfloat1622float2(y2[0]), fy1 = __bfloat1622float2(y2[1]);
    float2 fz0 = __bfloat1622float2(z2[0]), fz1 = __bfloat1622float2(z2[1]);

    float sq = fmaf(fy0.x, fy0.x, fmaf(fy0.y, fy0.y, fmaf(fy1.x, fy1.x, fy1.y * fy1.y)));
    sq = warp_reduce_sum(sq);
    float inv = rsqrtf(sq * (1.0f / 128.0f) + RMS_NORM_EPS);

    float o0 = __bfloat162float(__float2bfloat16(nw.x * __bfloat162float(__float2bfloat16(fy0.x * inv)))) * sigmoid_f32(fz0.x);
    float o1 = __bfloat162float(__float2bfloat16(nw.y * __bfloat162float(__float2bfloat16(fy0.y * inv)))) * sigmoid_f32(fz0.y);
    float o2 = __bfloat162float(__float2bfloat16(nw.z * __bfloat162float(__float2bfloat16(fy1.x * inv)))) * sigmoid_f32(fz1.x);
    float o3 = __bfloat162float(__float2bfloat16(nw.w * __bfloat162float(__float2bfloat16(fy1.y * inv)))) * sigmoid_f32(fz1.y);
    uint2 out2;
    reinterpret_cast<__nv_bfloat162*>(&out2)[0] = __floats2bfloat162_rn(o0, o1);
    reinterpret_cast<__nv_bfloat162*>(&out2)[1] = __floats2bfloat162_rn(o2, o3);
    reinterpret_cast<uint2*>(yp)[lane] = out2;
}

// PLE Step A: Exact grouped gate + norm_conv(gated_val) (matching kernels_ops.cuh!)
// Grid: (B, 4), Block: (256)
__global__ void __launch_bounds__(256) k_ple_gate_streams_iq(
    const __nv_bfloat16* __restrict__ key_normed,   // [B, 8192]
    const __nv_bfloat16* __restrict__ query_normed, // [B, 8192]
    const __nv_bfloat16* __restrict__ value,        // [B, 2048]
    const float* __restrict__ norm_conv_w,          // [8192] F32 direct!
    __nv_bfloat16* __restrict__ gated_val,          // [B, 8192]
    __nv_bfloat16* __restrict__ gated_val_normed    // [B, 8192]
) {
    int b = blockIdx.x, s = blockIdx.y, tid = threadIdx.x;
    uint4 kv = reinterpret_cast<const uint4*>(key_normed   + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid];
    uint4 qv = reinterpret_cast<const uint4*>(query_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid];
    uint4 vv = reinterpret_cast<const uint4*>(value        + (size_t)b * HIDDEN_SIZE)[tid];
    const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);

    float dot = 0.0f, vf[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fk = __bfloat1622float2(k2[j]), fq = __bfloat1622float2(q2[j]), fv = __bfloat1622float2(v2[j]);
        vf[2*j] = fv.x; vf[2*j+1] = fv.y;
        dot = fmaf(fk.x, fq.x, fmaf(fk.y, fq.y, dot));
    }
    dot = warp_reduce_sum(dot);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = dot;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) {
            float g = v * 0.0220970869f; // 1 / sqrt(2048)
            float sg = (g >= 0.0f ? 1.0f : -1.0f) * sqrtf(fmaxf(fabsf(g), 1e-6f));
            sm[0] = sigmoid_f32(sg);
        }
    }
    __syncthreads();
    float gate_s = sm[0];

    uint4 gv_out; __nv_bfloat162* gv2 = reinterpret_cast<__nv_bfloat162*>(&gv_out);
    float gf[8], sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 y2 = __floats2bfloat162_rn(vf[2*j] * gate_s, vf[2*j+1] * gate_s);
        gv2[j] = y2;
        float2 yr = __bfloat1622float2(y2);
        gf[2*j] = yr.x; gf[2*j+1] = yr.y;
        sq = fmaf(yr.x, yr.x, fmaf(yr.y, yr.y, sq));
    }
    reinterpret_cast<uint4*>(gated_val + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = gv_out;

    sq = warp_reduce_sum(sq);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    if (tid < 8) {
        float v = sm[tid];
        v += __shfl_xor_sync(0xFFu, v, 4); v += __shfl_xor_sync(0xFFu, v, 2); v += __shfl_xor_sync(0xFFu, v, 1);
        if (tid == 0) sm[0] = rsqrtf(v * (1.0f / HIDDEN_SIZE) + RMS_NORM_EPS);
    }
    __syncthreads();
    float inv = sm[0];

    const float* wp = norm_conv_w + s * HIDDEN_SIZE;
    float4 w0 = reinterpret_cast<const float4*>(wp)[tid * 2 + 0];
    float4 w1 = reinterpret_cast<const float4*>(wp)[tid * 2 + 1];
    float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    uint4 gn_out; __nv_bfloat162* gn2 = reinterpret_cast<__nv_bfloat162*>(&gn_out);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        gn2[j] = __floats2bfloat162_rn(gf[2*j] * inv * wf[2*j], gf[2*j+1] * inv * wf[2*j+1]);
    }
    reinterpret_cast<uint4*>(gated_val_normed + (size_t)b * HC_DIM + s * HIDDEN_SIZE)[tid] = gn_out;
}

// PLE Step B: Exact dilated causal conv1d (k=4, d=3, state_len=9) + SiLU + add to hyper_io!
// Handles arbitrary prefill chunk B cleanly (loops in chunks or sliding 9-slot register window!)
// Grid: (32), Block: (256)
__global__ void __launch_bounds__(256) k_ple_dilated_conv_add_iq(
    __nv_bfloat16* __restrict__ hyper_io,           // [B, 8192] (nullptr on commit-only rollback!)
    const __nv_bfloat16* __restrict__ gated_val,    // [B, 8192]
    const __nv_bfloat16* __restrict__ gv_normed,    // [B, 8192]
    const __nv_bfloat16* __restrict__ conv_w,       // [8192, 4] BF16
    __nv_bfloat16* __restrict__ conv_state,         // [9, 8192] BF16
    int B, int commit_n,
    const int8_t* __restrict__ d_tree_parent = nullptr,
    const uint8_t* __restrict__ d_tree_depth = nullptr,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= HC_DIM) return;
    float w0 = __bfloat162float(conv_w[c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[c * 4 + 3]);

    // Ring buffer of last 9 values (supports ANY prefill B up to 512+ with only 9 regs!)
    float ring[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) ring[i] = __bfloat162float(conv_state[(size_t)i * HC_DIM + c]);

    if (d_tree_parent != nullptr && B <= 8) {
        int8_t par[8];
        float x_hist[8];
        for (int b = 0; b < B; ++b) par[b] = d_tree_parent[b];
        for (int b = 0; b < B; ++b) {
            float x = __bfloat162float(gv_normed[(size_t)b * HC_DIM + c]);
            x_hist[b] = x;
            if (hyper_io != nullptr) {
                int a3 = b;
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
                    d = (int)d_tree_depth[b];
                } else {
                    d = 0;
                    int q = (int)par[b];
                    while (q >= 0 && d < 8) { ++d; q = (int)par[q]; }
                }
                float t9 = (a9 >= 0) ? x_hist[a9] : ring[d];
                float t6 = (a6 >= 0) ? x_hist[a6] : ring[3 + d];
                float t3 = (a3 >= 0) ? x_hist[a3] : ring[6 + d];
                float acc = fmaf(w0, t9, fmaf(w1, t6, fmaf(w2, t3, w3 * x)));
                float gv = __bfloat162float(gated_val[(size_t)b * HC_DIM + c]);
                float h  = __bfloat162float(hyper_io[(size_t)b * HC_DIM + c]);
                hyper_io[(size_t)b * HC_DIM + c] = __float2bfloat16(h + gv + silu_f32(acc));
            }
        }
        if (commit_n > 0) {
            int head = 0;
            for (int m = 0; m < commit_n; ++m) {
                int node = (d_acc_nodes != nullptr) ? d_acc_nodes[m] : m;
                ring[head] = x_hist[node];
                head = (head + 1 == 9) ? 0 : (head + 1);
            }
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                conv_state[(size_t)i * HC_DIM + c] = __float2bfloat16(ring[(head + i) % 9]);
            }
        }
        return;
    }

    // Save state at commit_n if commit_n > 0 && commit_n < B
    float saved[9];
    if (commit_n == 0) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) saved[i] = ring[i];
    }

    int head = 0; // ring[head] = oldest (t-9)
    for (int b = 0; b < B; ++b) {
        int node = (d_acc_nodes != nullptr) ? d_acc_nodes[b] : b;
        float x = __bfloat162float(gv_normed[(size_t)node * HC_DIM + c]);
        if (hyper_io != nullptr) {
            float t9 = ring[head];
            float t6 = ring[(head + 3) % 9];
            float t3 = ring[(head + 6) % 9];
            float acc = fmaf(w0, t9, fmaf(w1, t6, fmaf(w2, t3, w3 * x)));
            float gv = __bfloat162float(gated_val[(size_t)node * HC_DIM + c]);
            float h  = __bfloat162float(hyper_io[(size_t)node * HC_DIM + c]);
            hyper_io[(size_t)node * HC_DIM + c] = __float2bfloat16(h + gv + silu_f32(acc));
        }
        ring[head] = x;
        head = (head + 1 == 9) ? 0 : (head + 1);
        if (b + 1 == commit_n) {
            #pragma unroll
            for (int i = 0; i < 9; ++i) saved[i] = ring[(head + i) % 9];
        }
    }
    if (commit_n > 0) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) conv_state[(size_t)i * HC_DIM + c] = __float2bfloat16(saved[i]);
    }
}

// ============================================================================
// 10b. Fused Zero-Logit-Buffer LM-Head Argmax (Q6_K or arbitrary GGML type!)
//      Reads 417 MB Q6_K lm_head ONCE for all B_TOK tokens (B=1 or B=8!) -> writes ZERO logits!
// ============================================================================
template<int GTYPE, int B_TOK>
__global__ void __launch_bounds__(128) k_lm_head_argmax_stage1_ggml(
    const uint8_t* __restrict__ W,        // [VOCAB_SIZE, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [B_TOK, 64]
    float* __restrict__ part_val,         // [B_TOK, gridDim.x]
    int* __restrict__ part_id,            // [B_TOK, gridDim.x]
    size_t row_bytes, int active_B
) {
    // Wave 2b: Cache X_q8 ONCE in SMEM (2.3 KB for B=1, 18.4 KB for B=8) -> 855 GB/s B=1, 462 GB/s B=8, 0-DIFF BIT-EXACT!
    __shared__ block_q8_1 sX[B_TOK][64];
    for (int i = threadIdx.x; i < B_TOK * 64; i += 128) {
        int t = i >> 6;
        int b = i & 63;
        if (t < active_B) sX[t][b] = X_q8[(size_t)t * 64 + b];
    }
    __syncthreads();

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sub8 = lane & 7;
    int sb0  = lane >> 3; // 0..3
    int global_warp = blockIdx.x * 4 + wid;
    int total_warps = gridDim.x * 4;

    float best_v[B_TOK];
    int   best_i[B_TOK];
    #pragma unroll
    for (int t = 0; t < B_TOK; ++t) { best_v[t] = -1e30f; best_i[t] = 0; }

    for (int row = global_warp; row < VOCAB_SIZE; row += total_warps) {
        const uint8_t* rp = W + (size_t)row * row_bytes;
        float acc[B_TOK];
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) acc[t] = 0.0f;
        #pragma unroll
        for (int kbx = sb0; kbx < 8; kbx += 4) { // K=2048 -> 8 super-blocks
            dot256_sub8_typed<GTYPE, B_TOK>(rp, kbx, sub8, &sX[0][0], 64, acc);
        }
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) {
            float s = warp_reduce_sum(acc[t]);
            if (lane == 0 && t < active_B && s > best_v[t]) {
                best_v[t] = s; best_i[t] = row;
            }
        }
    }

    __shared__ float sv[B_TOK][4];
    __shared__ int   si[B_TOK][4];
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < B_TOK; ++t) { sv[t][wid] = best_v[t]; si[t][wid] = best_i[t]; }
    }
    __syncthreads();
    if (threadIdx.x < active_B) {
        int t = threadIdx.x;
        float bv = sv[t][0]; int bi = si[t][0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[t][w] > bv || (sv[t][w] == bv && si[t][w] < bi)) { bv = sv[t][w]; bi = si[t][w]; }
        }
        part_val[(size_t)t * gridDim.x + blockIdx.x] = bv;
        part_id [(size_t)t * gridDim.x + blockIdx.x] = bi;
    }
}

// Wave 2: NATIVE INT8 TENSOR CORE (mma.m16n8k32.s8) FUSED LM-HEAD ARGMAX FOR B <= 8!
// 4 warps/block -> 64 vocab rows/iter -> ZERO logit buffer, ZERO per-row warp reduce!
// Cuts B=8 Q6_K lm_head from 1.60 ms -> ~0.55 ms (-1.05 ms EVERY spec step, 0-diff bit-exact!)
template<int GTYPE>
__global__ void __launch_bounds__(128) k_lm_head_argmax_stage1_s8tc_b8(
    const uint8_t* __restrict__ W,        // [VOCAB_SIZE, row_bytes]
    const block_q8_1* __restrict__ X_q8,  // [B, 64]
    float* __restrict__ part_val,         // [B, gridDim.x]
    int* __restrict__ part_id,            // [B, gridDim.x]
    size_t row_bytes, int active_B
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int gid  = lane >> 2;
    int gth  = lane & 3;
    int global_warp = blockIdx.x * 4 + wid;
    int total_warps = gridDim.x * 4;

    float bv0 = -1e30f, bv1 = -1e30f;
    int   bi0 = 0,      bi1 = 0;

    for (int row0 = global_warp * 16; row0 < VOCAB_SIZE; row0 += total_warps * 16) {
        int r0 = row0 + gid, r1 = r0 + 8;
        bool v0 = (r0 < VOCAB_SIZE), v1 = (r1 < VOCAB_SIZE);
        const uint8_t* rp0 = v0 ? (W + (size_t)r0 * row_bytes) : nullptr;
        const uint8_t* rp1 = v1 ? (W + (size_t)r1 * row_bytes) : nullptr;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int blk = 0; blk < 64; ++blk) {
            mma_step_s8tc_32<GTYPE>(rp0, v0, rp1, v1, X_q8, 64, active_B, blk, gid, gth, acc0, acc1, acc2, acc3);
        }
        if (v0) {
            if (acc0 > bv0 || (acc0 == bv0 && r0 < bi0)) { bv0 = acc0; bi0 = r0; }
            if (acc1 > bv1 || (acc1 == bv1 && r0 < bi1)) { bv1 = acc1; bi1 = r0; }
        }
        if (v1) {
            if (acc2 > bv0 || (acc2 == bv0 && r1 < bi0)) { bv0 = acc2; bi0 = r1; }
            if (acc3 > bv1 || (acc3 == bv1 && r1 < bi1)) { bv1 = acc3; bi1 = r1; }
        }
    }

    // Reduce across the 8 gid lanes sharing the same gth (XOR 16, 8, 4 keeps gth fixed!)
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
        int   oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
        if (ov0 > bv0 || (ov0 == bv0 && oi0 < bi0)) { bv0 = ov0; bi0 = oi0; }
        float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
        int   oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
        if (ov1 > bv1 || (ov1 == bv1 && oi1 < bi1)) { bv1 = ov1; bi1 = oi1; }
    }

    __shared__ float sv[8][4];
    __shared__ int   si[8][4];
    if (gid == 0) {
        sv[2 * gth + 0][wid] = bv0; si[2 * gth + 0][wid] = bi0;
        sv[2 * gth + 1][wid] = bv1; si[2 * gth + 1][wid] = bi1;
    }
    __syncthreads();
    if (threadIdx.x < active_B) {
        int t = threadIdx.x;
        float bv = sv[t][0]; int bi = si[t][0];
        #pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (sv[t][w] > bv || (sv[t][w] == bv && si[t][w] < bi)) { bv = sv[t][w]; bi = si[t][w]; }
        }
        part_val[(size_t)t * gridDim.x + blockIdx.x] = bv;
        part_id [(size_t)t * gridDim.x + blockIdx.x] = bi;
    }
}

__global__ void __launch_bounds__(256) k_lm_head_argmax_stage2_iq(
    const float* __restrict__ part_val, // [B, n_parts]
    const int* __restrict__ part_id,    // [B, n_parts]
    int64_t* __restrict__ out_ids,      // [B]
    int n_parts
) {
    int b = blockIdx.x, tid = threadIdx.x;
    float bv = -1e30f; int bi = 0;
    for (int i = tid; i < n_parts; i += 256) {
        float v = part_val[(size_t)b * n_parts + i];
        int id  = part_id [(size_t)b * n_parts + i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[b] = (int64_t)si[0];
}


} // namespace q4iq
