#pragma once
// Fused All-30-Layer Batched GDN Verify State Commit (Fix #3 Concurrency Bottleneck)
//
// Replaces the 60 separate eager kernel launches in Qwen4IQEngine::commit_verify_state_batch
// (30x k_gdn_conv1d_silu_batch_commit_iq + 30x k_gdn_recurrence_batch_verify_iq) with
// 2 total launches across ALL 30 GDN layers x B_slots and 0 B extra scratch:
//   1. k_gdn_commit_all_layers_batch_iq       (inline K/V conv1d replay + GDN state recurrence;
//                                              skips dead Q conv1d, Q L2-norm, and out_v dot)
//   2. k_gdn_conv_commit_all_layers_batch_iq  (vectorized float4/uint2 conv1d history shift)
//
// Also provides an opt-in ZAKO_GDN_STATE_BF16 dual-precision path (BF16 uint4 128-bit
// coalesced state load/store at rest -> 2x lower DRAM bandwidth on GB10's 273 GB/s bus,
// with full FP32 in-register recurrence accumulation).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>
#include <cstdlib>

#ifdef ZAKO_GDN_BATCH_COMMIT_STANDALONE
namespace q4iq {
static constexpr int GDN_QKV_DIM = 8192;
__device__ __forceinline__ float silu_f32(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoid_f32(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}
struct GdnCommitLayerDesc {
    float*               state_all;      // [max_slots, 32, 128, 128] F32
    const float*         conv_state_all; // [max_slots, 3, 8192] F32 (read-only during recurrence)
    const __nv_bfloat16* preconv_save;   // [max_verify_T, 8192] BF16
    const float*         ba_save;        // [max_verify_T, 64] F32
    const float*         conv_w;         // [8192, 4] F32
    const float*         ssm_a;          // [32] F32
    const float*         dt_bias;        // [32] F32
};
} // namespace q4iq
#endif

namespace q4iq {

static constexpr int    GDN_BATCH_COMMIT_NUM_LAYERS = 30;
static constexpr size_t GDN_BATCH_STATE_SLOT_STRIDE = 32ULL * 128ULL * 128ULL; // 524,288 elems
static constexpr size_t GDN_BATCH_CONV_SLOT_STRIDE  = 3ULL * 8192ULL;          // 24,576 elems

// Batch descriptor reusing existing engine device pointer tables (0 B extra VRAM!).
struct GdnBatchCommitDesc {
    const GdnCommitLayerDesc* layer_descs;     // [num_layers] device ptr (d_gdn_commit_desc)
    float* const*             conv_ptrs;       // [num_layers] device ptr -> [max_slots, 3, 8192] F32 (d_gdn_conv_ptrs)
    __nv_bfloat16* const*     preconv_ptrs;    // [num_layers] device ptr -> [max_verify_T, 8192] BF16 (d_gdn_preconv_ptrs)
    const int*                slot_ids;        // [B_slots] device ptr (d_batch_slot_ids)
    const int*                n_acc_arr;       // [B_slots] device ptr (d_batch_n_acc)
    int                       B_slots;         // active batch slots
    int                       vt;              // verify stride per slot (df_verify_T)
    int                       num_layers;      // 30
    __nv_bfloat16* const*     state_bf16_ptrs; // optional [num_layers] -> [max_slots, 32, 128, 128] BF16 (ZAKO_GDN_STATE_BF16)
    const int32_t*            d_acc_nodes = nullptr; // optional [B_slots * vt] accepted tree node indices
};

// Cached runtime check for opt-in ZAKO_GDN_STATE_BF16 dual-precision state storage.
inline bool zako_gdn_state_bf16_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("ZAKO_GDN_STATE_BF16");
        if (!v || !*v) return false;
        return (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
    }();
    return enabled;
}

// ============================================================================
// 1. Fused All-30-Layer Batched GDN Recurrence Commit (FP32, 100% Bit-Exact)
//    Grid:  dim3(512, num_layers, B_slots)  [blockIdx.x = vh*16 + vtile]
//    Block: (128)                           [v_local = tid>>4, k_lane = tid&15]
//
//    - Eliminates d_gdn_qkvz scratch round-trip (0 B extra scratch).
//    - Skips dead Q conv1d, Q L2-norm, and output dot-product.
//    - Uses streaming float4 (__ldcs / __stcs) on state_all to avoid thrashing
//      L2 cache while conv_w, conv_state_all, preconv_save, and ba_save remain
//      L2-hot across all 512 blocks of each (layer, slot).
//    - Matches 60-launch reference bit-for-bit (0 ULP / 0 bit diffs).
// ============================================================================
__global__ void __launch_bounds__(128) k_gdn_commit_all_layers_batch_iq(
    const GdnCommitLayerDesc* __restrict__ descs,
    const int* __restrict__ slot_ids,
    const int* __restrict__ n_acc_arr,
    int vt,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    const int b     = blockIdx.z;
    const int steps = n_acc_arr[b];
    if (steps <= 0) return;

    const int gi      = blockIdx.y;
    const int vh      = blockIdx.x >> 4;   // 0..31
    const int vtile   = blockIdx.x & 15;   // 0..15
    const int kh      = vh & 15;           // 0..15
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;          // 0..7
    const int k_lane  = tid & 15;          // 0..15 -> 8 k-elems each
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;
    const int sl      = slot_ids[b];

    const GdnCommitLayerDesc d = descs[gi];
    float* state    = d.state_all      + (size_t)sl * GDN_BATCH_STATE_SLOT_STRIDE;
    const float* cs = d.conv_state_all + (size_t)sl * GDN_BATCH_CONV_SLOT_STRIDE;

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    float4* s_ptr = reinterpret_cast<float4*>(state + s_off);
    float S[8];
    {
        float4 f0 = __ldcs(s_ptr + 0);
        float4 f1 = __ldcs(s_ptr + 1);
        S[0] = f0.x; S[1] = f0.y; S[2] = f0.z; S[3] = f0.w;
        S[4] = f1.x; S[5] = f1.y; S[6] = f1.z; S[7] = f1.w;
    }

    const float nA  = __ldg(d.ssm_a + vh);
    const float dtb = __ldg(d.dt_bias + vh);

    // Preload K conv1d weights (single 128-bit float4 load) & rolling history
    const int c_k = 2048 + kh * 128 + tid;
    const float4 wk = __ldg(reinterpret_cast<const float4*>(d.conv_w + (size_t)c_k * 4));
    float hk0 = __ldg(cs + 0 * GDN_QKV_DIM + c_k);
    float hk1 = __ldg(cs + 1 * GDN_QKV_DIM + c_k);
    float hk2 = __ldg(cs + 2 * GDN_QKV_DIM + c_k);

    // Preload V conv1d weights & rolling history (8 channels per block)
    const int c_v = 4096 + vh * 128 + vtile * 8 + tid;
    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
    if (tid < 8) {
        wv  = __ldg(reinterpret_cast<const float4*>(d.conv_w + (size_t)c_v * 4));
        hv0 = __ldg(cs + 0 * GDN_QKV_DIM + c_v);
        hv1 = __ldg(cs + 1 * GDN_QKV_DIM + c_v);
        hv2 = __ldg(cs + 2 * GDN_QKV_DIM + c_v);
    }

    __shared__ float s_k[128], s_v[8], smem_k[4];

    const size_t base_idx = (size_t)b * (size_t)vt;
    for (int k = 0; k < steps; ++k) {
        if (k > 0) __syncthreads();
        const int node_k = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + (size_t)k] : k;
        const size_t idx = base_idx + (size_t)node_k;
        const __nv_bfloat16* pre_row = d.preconv_save + idx * GDN_QKV_DIM;

        float xk = __bfloat162float(__ldg(pre_row + c_k));
        float yk = fmaf(hk0, wk.x, fmaf(hk1, wk.y, fmaf(hk2, wk.z, xk * wk.w)));
        float kv = __bfloat162float(__float2bfloat16(silu_f32(yk)));
        hk0 = hk1; hk1 = hk2; hk2 = xk;
        s_k[tid] = kv;

        if (tid < 8) {
            float xv = __bfloat162float(__ldg(pre_row + c_v));
            float yv = fmaf(hv0, wv.x, fmaf(hv1, wv.y, fmaf(hv2, wv.z, xv * wv.w)));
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

        float beta_t  = sigmoid_f32(__ldg(d.ba_save + idx * 64 + vh));
        float a_in    = __ldg(d.ba_save + idx * 64 + 32 + vh) + dtb;
        float sp_val  = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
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
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] = fmaf(kt[j], delta_v, S[j]);
        }
    }

    __stcs(s_ptr + 0, make_float4(S[0], S[1], S[2], S[3]));
    __stcs(s_ptr + 1, make_float4(S[4], S[5], S[6], S[7]));
}

// ============================================================================
// 2. Opt-in ZAKO_GDN_STATE_BF16 Dual-Precision Batched GDN Recurrence Commit
//    Grid:  dim3(512, num_layers, B_slots)
//    Block: (128)
//
//    - Loads/stores 8x BF16 state elements in a SINGLE 128-bit uint4 streaming
//      transaction (2x lower DRAM traffic: 30 MiB/slot vs 60 MiB/slot across 30
//      GDN layers), while running all inner recurrence math in full FP32!
// ============================================================================
__device__ __forceinline__ uint4 philox4x32_7(uint4 ctr, uint2 key) {
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        uint32_t hi0 = __umulhi(M0, ctr.x), lo0 = M0 * ctr.x;
        uint32_t hi1 = __umulhi(M1, ctr.z), lo1 = M1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ key.x, lo1, hi0 ^ ctr.w ^ key.y, lo0);
        key.x += W0;
        key.y += W1;
    }
    return ctr;
}

__device__ __forceinline__ uint16_t float_to_bf16_sr_bits(float x, uint32_t rand16) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | (((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u));
    }
    u += (rand16 & 0x0000FFFFu);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ __nv_bfloat162 floats2bfloat162_sr(float a, float b, uint32_t r32) {
    uint16_t lo = float_to_bf16_sr_bits(a, r32);
    uint16_t hi = float_to_bf16_sr_bits(b, r32 >> 16);
    uint32_t packed = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    return *reinterpret_cast<const __nv_bfloat162*>(&packed);
}

__global__ void __launch_bounds__(128) k_gdn_commit_all_layers_batch_bf16_iq(
    const GdnCommitLayerDesc* __restrict__ descs,
    __nv_bfloat16* const* __restrict__ state_bf16_ptrs,
    const int* __restrict__ slot_ids,
    const int* __restrict__ n_acc_arr,
    int vt,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    const int b     = blockIdx.z;
    const int steps = n_acc_arr[b];
    if (steps <= 0) return;

    const int gi      = blockIdx.y;
    const int vh      = blockIdx.x >> 4;
    const int vtile   = blockIdx.x & 15;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;
    const int sl      = slot_ids[b];

    const GdnCommitLayerDesc d = descs[gi];
    __nv_bfloat16* state_bf = state_bf16_ptrs[gi] + (size_t)sl * GDN_BATCH_STATE_SLOT_STRIDE;
    const float* cs         = d.conv_state_all    + (size_t)sl * GDN_BATCH_CONV_SLOT_STRIDE;

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    uint4* s_ptr = reinterpret_cast<uint4*>(state_bf + s_off);
    float S[8];
    {
        uint4 raw = __ldcs(s_ptr);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 p0 = __bfloat1622float2(b2[0]);
        float2 p1 = __bfloat1622float2(b2[1]);
        float2 p2 = __bfloat1622float2(b2[2]);
        float2 p3 = __bfloat1622float2(b2[3]);
        S[0] = p0.x; S[1] = p0.y; S[2] = p1.x; S[3] = p1.y;
        S[4] = p2.x; S[5] = p2.y; S[6] = p3.x; S[7] = p3.y;
    }

    const float nA  = __ldg(d.ssm_a + vh);
    const float dtb = __ldg(d.dt_bias + vh);

    const int c_k = 2048 + kh * 128 + tid;
    const float4 wk = __ldg(reinterpret_cast<const float4*>(d.conv_w + (size_t)c_k * 4));
    float hk0 = __ldg(cs + 0 * GDN_QKV_DIM + c_k);
    float hk1 = __ldg(cs + 1 * GDN_QKV_DIM + c_k);
    float hk2 = __ldg(cs + 2 * GDN_QKV_DIM + c_k);

    const int c_v = 4096 + vh * 128 + vtile * 8 + tid;
    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
    if (tid < 8) {
        wv  = __ldg(reinterpret_cast<const float4*>(d.conv_w + (size_t)c_v * 4));
        hv0 = __ldg(cs + 0 * GDN_QKV_DIM + c_v);
        hv1 = __ldg(cs + 1 * GDN_QKV_DIM + c_v);
        hv2 = __ldg(cs + 2 * GDN_QKV_DIM + c_v);
    }

    __shared__ float s_k[128], s_v[8], smem_k[4];

    const size_t base_idx = (size_t)b * (size_t)vt;
    for (int k = 0; k < steps; ++k) {
        if (k > 0) __syncthreads();
        const int node_k = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + (size_t)k] : k;
        const size_t idx = base_idx + (size_t)node_k;
        const __nv_bfloat16* pre_row = d.preconv_save + idx * GDN_QKV_DIM;

        float xk = __bfloat162float(__ldg(pre_row + c_k));
        float yk = fmaf(hk0, wk.x, fmaf(hk1, wk.y, fmaf(hk2, wk.z, xk * wk.w)));
        float kv = __bfloat162float(__float2bfloat16(silu_f32(yk)));
        hk0 = hk1; hk1 = hk2; hk2 = xk;
        s_k[tid] = kv;

        if (tid < 8) {
            float xv = __bfloat162float(__ldg(pre_row + c_v));
            float yv = fmaf(hv0, wv.x, fmaf(hv1, wv.y, fmaf(hv2, wv.z, xv * wv.w)));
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

        float beta_t  = sigmoid_f32(__ldg(d.ba_save + idx * 64 + vh));
        float a_in    = __ldg(d.ba_save + idx * 64 + 32 + vh) + dtb;
        float sp_val  = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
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
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] = fmaf(kt[j], delta_v, S[j]);
        }
    }

    uint4 out_raw;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    uint4 rnd = philox4x32_7(
        make_uint4(static_cast<uint32_t>(s_off), static_cast<uint32_t>(gi),
                   static_cast<uint32_t>(sl),    static_cast<uint32_t>(steps)),
        make_uint2(static_cast<uint32_t>(__float_as_uint(S[0])), 0xA5A5A5A5u));
    o2[0] = floats2bfloat162_sr(S[0], S[1], rnd.x);
    o2[1] = floats2bfloat162_sr(S[2], S[3], rnd.y);
    o2[2] = floats2bfloat162_sr(S[4], S[5], rnd.z);
    o2[3] = floats2bfloat162_sr(S[6], S[7], rnd.w);
    __stcs(s_ptr, out_raw);
}

// ============================================================================
// 3. Vectorized All-30-Layer Batched GDN Conv1D State Commit (100% Bit-Exact)
//    Grid:  dim3(GDN_QKV_DIM / 1024, num_layers, B_slots) = (8, 30, B_slots)
//    Block: (256)  [4 channels per thread -> 128-bit float4 stores, 64-bit uint2 loads]
//
//    - MUST run AFTER k_gdn_commit_all_layers_batch*_iq on the same stream.
//    - For na >= 3: skips reading old conv_state completely (zero wasted reads).
// ============================================================================
__device__ __forceinline__ float4 load_bf16x4_as_float4(const __nv_bfloat16* p) {
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 lo = __bfloat1622float2(b2[0]);
    float2 hi = __bfloat1622float2(b2[1]);
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void __launch_bounds__(256) k_gdn_conv_commit_all_layers_batch_iq(
    float* const* __restrict__ conv_states,           // [num_layers] -> [max_slots, 3, 8192] F32
    __nv_bfloat16* const* __restrict__ preconv_saves, // [num_layers] -> [max_verify_T, 8192] BF16
    const int* __restrict__ slot_ids,                 // [B_slots]
    const int* __restrict__ n_acc_arr,                // [B_slots]
    int vt,
    const int32_t* __restrict__ d_acc_nodes = nullptr // optional [B_slots * vt]
) {
    const int b  = blockIdx.z;
    const int na = n_acc_arr[b];
    if (na <= 0) return;

    const int gi = blockIdx.y;
    const int c4 = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (c4 >= GDN_QKV_DIM) return;

    const int sl = slot_ids[b];
    float* cs = conv_states[gi] + (size_t)sl * GDN_BATCH_CONV_SLOT_STRIDE;
    const size_t base_idx = (size_t)b * (size_t)vt;
    const __nv_bfloat16* ps = preconv_saves[gi] + base_idx * GDN_QKV_DIM;

    float4* cs0 = reinterpret_cast<float4*>(cs + 0 * GDN_QKV_DIM + c4);
    float4* cs1 = reinterpret_cast<float4*>(cs + 1 * GDN_QKV_DIM + c4);
    float4* cs2 = reinterpret_cast<float4*>(cs + 2 * GDN_QKV_DIM + c4);

    if (na >= 3) {
        const int i0 = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + (size_t)(na - 3)] : (na - 3);
        const int i1 = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + (size_t)(na - 2)] : (na - 2);
        const int i2 = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + (size_t)(na - 1)] : (na - 1);
        const float4 n0 = load_bf16x4_as_float4(ps + (size_t)i0 * GDN_QKV_DIM + c4);
        const float4 n1 = load_bf16x4_as_float4(ps + (size_t)i1 * GDN_QKV_DIM + c4);
        const float4 n2 = load_bf16x4_as_float4(ps + (size_t)i2 * GDN_QKV_DIM + c4);
        *cs0 = n0;
        *cs1 = n1;
        *cs2 = n2;
    } else if (na == 2) {
        const int i0 = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + 0] : 0;
        const int i1 = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + 1] : 1;
        const float4 o2 = *cs2;
        const float4 x0 = load_bf16x4_as_float4(ps + (size_t)i0 * GDN_QKV_DIM + c4);
        const float4 x1 = load_bf16x4_as_float4(ps + (size_t)i1 * GDN_QKV_DIM + c4);
        *cs0 = o2;
        *cs1 = x0;
        *cs2 = x1;
    } else { // na == 1
        const int i0 = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + 0] : 0;
        const float4 o1 = *cs1;
        const float4 o2 = *cs2;
        const float4 x0 = load_bf16x4_as_float4(ps + (size_t)i0 * GDN_QKV_DIM + c4);
        *cs0 = o1;
        *cs1 = o2;
        *cs2 = x0;
    }
}

// ============================================================================
// 4. Optional Dual-Precision Conversion Helpers (FP32 <-> BF16 GDN State)
// ============================================================================
__global__ void __launch_bounds__(256) k_gdn_state_f32_to_bf16_all_layers_iq(
    const GdnCommitLayerDesc* __restrict__ descs,
    __nv_bfloat16* const* __restrict__ state_bf16_ptrs,
    const int* __restrict__ slot_ids
) {
    const int b   = blockIdx.z;
    const int gi  = blockIdx.y;
    const int sl  = slot_ids[b];
    const size_t idx8 = ((size_t)blockIdx.x * 256 + threadIdx.x) * 8;
    if (idx8 >= GDN_BATCH_STATE_SLOT_STRIDE) return;

    const float4* src = reinterpret_cast<const float4*>(
        descs[gi].state_all + (size_t)sl * GDN_BATCH_STATE_SLOT_STRIDE + idx8);
    uint4* dst = reinterpret_cast<uint4*>(
        state_bf16_ptrs[gi] + (size_t)sl * GDN_BATCH_STATE_SLOT_STRIDE + idx8);

    float4 f0 = __ldcs(src + 0);
    float4 f1 = __ldcs(src + 1);
    uint4 out_raw;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    uint4 rnd = philox4x32_7(
        make_uint4(static_cast<uint32_t>(idx8), static_cast<uint32_t>(idx8 >> 32),
                   static_cast<uint32_t>(gi),   static_cast<uint32_t>(sl)),
        make_uint2(static_cast<uint32_t>(__float_as_uint(f0.x)), 0x5A5A5A5Au));
    o2[0] = floats2bfloat162_sr(f0.x, f0.y, rnd.x);
    o2[1] = floats2bfloat162_sr(f0.z, f0.w, rnd.y);
    o2[2] = floats2bfloat162_sr(f1.x, f1.y, rnd.z);
    o2[3] = floats2bfloat162_sr(f1.z, f1.w, rnd.w);
    __stcs(dst, out_raw);
}

// ============================================================================
// 5. Drop-in Host Launcher for Qwen4IQEngine::commit_verify_state_batch
// ============================================================================
inline void launch_gdn_batch_commit_fused(
    const GdnBatchCommitDesc& desc,
    cudaStream_t stream,
    const int32_t* d_acc_nodes = nullptr
) {
    if (desc.B_slots <= 0 || desc.num_layers <= 0) return;
    const int32_t* acc_nodes = (d_acc_nodes != nullptr) ? d_acc_nodes : desc.d_acc_nodes;
    const dim3 rec_grid(512, desc.num_layers, desc.B_slots);
    const dim3 conv_grid(GDN_QKV_DIM / 1024, desc.num_layers, desc.B_slots);

    if (desc.state_bf16_ptrs != nullptr && zako_gdn_state_bf16_enabled()) {
        k_gdn_commit_all_layers_batch_bf16_iq<<<rec_grid, 128, 0, stream>>>(
            desc.layer_descs, desc.state_bf16_ptrs,
            desc.slot_ids, desc.n_acc_arr, desc.vt, acc_nodes);
    } else {
        k_gdn_commit_all_layers_batch_iq<<<rec_grid, 128, 0, stream>>>(
            desc.layer_descs, desc.slot_ids, desc.n_acc_arr, desc.vt, acc_nodes);
    }
    k_gdn_conv_commit_all_layers_batch_iq<<<conv_grid, 256, 0, stream>>>(
        desc.conv_ptrs, desc.preconv_ptrs,
        desc.slot_ids, desc.n_acc_arr, desc.vt, acc_nodes);
}

} // namespace q4iq
