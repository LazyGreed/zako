#pragma once
// ReplaySSM (arXiv:2610.13778) for Qwen4's 30 GDN Layers (32 V-heads x 128 x 128)
//
// L=16 ring buffer + O(1) speculative rollback + deferred checkpoint flush:
//   - Verify (`k_gdn_replayssm_verify_iq`): reads checkpoint state S_ckpt ONCE
//     (FP32 or BF16), replays `ring_len in [0..L-1]` committed step tuples
//     (k, k_inv, v, g, beta) in registers with ZERO __syncthreads(), then
//     evaluates `vt` draft tokens — ZERO state writeback on non-flush steps!
//   - Non-flush commit (`k_gdn_replayssm_append_ring_iq`): when
//     `ring_len + n_acc < L`, appends only the `n_acc` accepted tuples to the
//     tiny ring buffer (~0.36 MiB/slot/token across 30 layers vs 30–60 MiB/slot
//     read+write for full state commit) without touching S_ckpt.
//   - Deferred flush (`k_gdn_replayssm_commit_or_flush_iq`): when
//     `ring_len + n_acc >= L` (or `force_flush`), fuses all `ring_len + n_acc`
//     steps into S_ckpt in 1 launch and resets `ring_len = 0`.
//   - Speculative rollback: O(1) (zero bytes written on rejected draft tokens;
//     explicit ring truncation via `ring_len -= n_drop`).
//
// Exact Qwen4 GDN math:
//   g    = exp(-exp(A_log) * softplus(a + dt_bias))  [ssm_a stores -exp(A_log)]
//   beta = sigmoid(b)
//   q_t  = L2_norm(q) * (1 / sqrt(128)),  k_t = L2_norm(k)
//   S_t  = g * S_{t-1} + k_t (x) ((v_t - (g * S_{t-1}) k_t) * beta)
//   o_t  = S_t q_t

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "kernels_iq_gdn_batch_commit.cuh"

namespace q4iq {

// Cached runtime check for ZAKO_REPLAYSSM_GDN (default ON: 0 bit diffs FP32,
// compatible with ZAKO_GDN_STATE_BF16=1 and ZAKO_VERIFY_CUDAGRAPH=ON; set "0" to disable).
inline bool zako_replayssm_gdn_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("ZAKO_REPLAYSSM_GDN");
        if (!v || !*v) return true;
        return !(v[0] == '0' && v[1] == '\0') &&
               !(v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }();
    return enabled;
}

static constexpr int REPLAYSSM_DEFAULT_L = 16;
static constexpr int REPLAYSSM_NUM_KH    = 16;
static constexpr int REPLAYSSM_NUM_VH    = 32;
static constexpr int REPLAYSSM_HEAD_DIM  = 128;
static constexpr int REPLAYSSM_K_DIM     = REPLAYSSM_NUM_KH * REPLAYSSM_HEAD_DIM; // 2048
static constexpr int REPLAYSSM_V_DIM     = REPLAYSSM_NUM_VH * REPLAYSSM_HEAD_DIM; // 4096

// Lightweight POD device view passed by value into CUDA kernels.
template <int L = REPLAYSSM_DEFAULT_L>
struct ReplaySsmRingView {
    static constexpr int RING_CAP = L;

    __nv_bfloat16* d_ring_k;      // [num_layers, max_slots, L, 2048] BF16 (post-conv1d+silu K)
    __nv_bfloat16* d_ring_v;      // [num_layers, max_slots, L, 4096] BF16 (post-conv1d+silu V)
    float*         d_ring_k_inv;  // [num_layers, max_slots, L, 16]   FP32 (1 / sqrt(||k||^2 + 1e-6))
    float*         d_ring_g;      // [num_layers, max_slots, L, 32]   FP32 (decay_t)
    float*         d_ring_beta;   // [num_layers, max_slots, L, 32]   FP32 (beta_t)
    int*           d_ring_len;    // [max_slots] int in [0 .. L-1]
    int            max_slots;
    int            num_layers;
    uint64_t*      d_ring_conv_hash = nullptr; // [max_slots] conv1d state fingerprint for stale-ring guard
};

// Type-erased ledger hook so the ring can enforce caps and return its bytes on
// destroy without pulling the engine's ledger header into this kernel header.
struct ReplaySsmLedgerSink {
    void* ctx = nullptr;
    bool (*check)(void* ctx, size_t bytes, const char* tag, char* err, size_t err_cap) = nullptr;
    void (*record)(void* ctx, void* ptr, size_t bytes, const char* tag) = nullptr;
    void (*release)(void* ctx, void* ptr) = nullptr;
};

// Owning host container for the ReplaySSM ring buffer across all GDN layers.
template <int L = REPLAYSSM_DEFAULT_L>
struct ReplaySsmRingState {
    static constexpr int RING_CAP   = L;
    static constexpr int NUM_LAYERS = GDN_BATCH_COMMIT_NUM_LAYERS; // 30
    static constexpr int K_DIM      = REPLAYSSM_K_DIM;             // 2048
    static constexpr int V_DIM      = REPLAYSSM_V_DIM;             // 4096

    __nv_bfloat16* d_ring_k         = nullptr;
    __nv_bfloat16* d_ring_v         = nullptr;
    float*         d_ring_k_inv     = nullptr;
    float*         d_ring_g         = nullptr;
    float*         d_ring_beta      = nullptr;
    int*           d_ring_len       = nullptr;
    uint64_t*      d_ring_conv_hash = nullptr;
    int            max_slots        = 0;
    int            num_layers       = NUM_LAYERS;
    ReplaySsmLedgerSink ledger{};
    bool           ledger_recorded = false;

    static constexpr size_t bytes_per_step_per_layer() {
        return (size_t)K_DIM * sizeof(__nv_bfloat16)
             + (size_t)V_DIM * sizeof(__nv_bfloat16)
             + (size_t)REPLAYSSM_NUM_KH * sizeof(float)
             + (size_t)REPLAYSSM_NUM_VH * sizeof(float) * 2ULL; // 12,608 B
    }

    static constexpr size_t bytes_per_step_all_layers(int n_layers = NUM_LAYERS) {
        return (size_t)n_layers * bytes_per_step_per_layer(); // 378,240 B (~0.36 MiB)
    }

    static constexpr size_t total_bytes(int max_slots_, int n_layers = NUM_LAYERS) {
        return (size_t)max_slots_ * (size_t)L * bytes_per_step_all_layers(n_layers)
             + (size_t)max_slots_ * (sizeof(int) + sizeof(uint64_t));
    }

    cudaError_t allocate(int max_slots_, int num_layers_ = NUM_LAYERS,
                         ReplaySsmLedgerSink ledger_ = {}) {
        destroy();
        max_slots  = max_slots_;
        num_layers = num_layers_;
        ledger     = ledger_;
        const size_t total_steps = (size_t)num_layers * (size_t)max_slots * (size_t)L;
        const size_t charge_bytes = total_bytes(max_slots_, num_layers_);

        if (ledger.check) {
            char err[256] = {};
            if (!ledger.check(ledger.ctx, charge_bytes, "replayssm_ring", err, sizeof(err))) {
                fprintf(stderr, "%s\n", err[0] ? err : "[ReplaySSM] ring allocation rejected by ledger cap");
                max_slots  = 0;
                num_layers = 0;
                ledger     = {};
                return cudaErrorMemoryAllocation;
            }
        }

        cudaError_t err = cudaSuccess;
        if ((err = cudaMalloc(&d_ring_k,         total_steps * K_DIM * sizeof(__nv_bfloat16))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_ring_v,         total_steps * V_DIM * sizeof(__nv_bfloat16))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_ring_k_inv,     total_steps * REPLAYSSM_NUM_KH * sizeof(float))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_ring_g,         total_steps * REPLAYSSM_NUM_VH * sizeof(float))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_ring_beta,      total_steps * REPLAYSSM_NUM_VH * sizeof(float))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_ring_len,       (size_t)max_slots * sizeof(int))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMalloc(&d_ring_conv_hash, (size_t)max_slots * sizeof(uint64_t))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMemset(d_ring_len,       0, (size_t)max_slots * sizeof(int))) != cudaSuccess) { destroy(); return err; }
        if ((err = cudaMemset(d_ring_conv_hash, 0, (size_t)max_slots * sizeof(uint64_t))) != cudaSuccess) { destroy(); return err; }

        if (ledger.record) {
            ledger.record(ledger.ctx, d_ring_k, charge_bytes, "replayssm_ring");
            ledger_recorded = true;
        }
        return cudaSuccess;
    }

    void destroy() {
        if (ledger_recorded && ledger.release && d_ring_k) {
            ledger.release(ledger.ctx, d_ring_k);
        }
        ledger_recorded = false;
        if (d_ring_k)         { cudaFree(d_ring_k);         d_ring_k         = nullptr; }
        if (d_ring_v)         { cudaFree(d_ring_v);         d_ring_v         = nullptr; }
        if (d_ring_k_inv)     { cudaFree(d_ring_k_inv);     d_ring_k_inv     = nullptr; }
        if (d_ring_g)         { cudaFree(d_ring_g);         d_ring_g         = nullptr; }
        if (d_ring_beta)      { cudaFree(d_ring_beta);      d_ring_beta      = nullptr; }
        if (d_ring_len)       { cudaFree(d_ring_len);       d_ring_len       = nullptr; }
        if (d_ring_conv_hash) { cudaFree(d_ring_conv_hash); d_ring_conv_hash = nullptr; }
        max_slots  = 0;
        num_layers = 0;
        ledger     = {};
    }

    cudaError_t reset_all(cudaStream_t stream = nullptr) {
        if (!d_ring_len || max_slots <= 0) return cudaSuccess;
        if (d_ring_conv_hash) {
            cudaError_t e = cudaMemsetAsync(d_ring_conv_hash, 0, (size_t)max_slots * sizeof(uint64_t), stream);
            if (e != cudaSuccess) return e;
        }
        return cudaMemsetAsync(d_ring_len, 0, (size_t)max_slots * sizeof(int), stream);
    }

    cudaError_t reset_slot(int slot_id, cudaStream_t stream = nullptr) {
        if (!d_ring_len || slot_id < 0 || slot_id >= max_slots) return cudaSuccess;
        if (d_ring_conv_hash) {
            cudaError_t e = cudaMemsetAsync(d_ring_conv_hash + slot_id, 0, sizeof(uint64_t), stream);
            if (e != cudaSuccess) return e;
        }
        return cudaMemsetAsync(d_ring_len + slot_id, 0, sizeof(int), stream);
    }

    ReplaySsmRingView<L> view() const {
        return ReplaySsmRingView<L>{
            d_ring_k, d_ring_v, d_ring_k_inv, d_ring_g, d_ring_beta,
            d_ring_len, max_slots, num_layers, d_ring_conv_hash
        };
    }
};

// ============================================================================
// Device Helper: Load / Store 8-element GDN State Tile (FP32 or BF16)
// ============================================================================
template <bool USE_BF16_CKPT>
__device__ __forceinline__ void replayssm_load_state8(
    const void* __restrict__ state_base,
    size_t s_off,
    float (&S)[8]
) {
    if constexpr (USE_BF16_CKPT) {
        const __nv_bfloat16* st = static_cast<const __nv_bfloat16*>(state_base);
        uint4 raw = __ldcs(reinterpret_cast<const uint4*>(st + s_off));
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 p0 = __bfloat1622float2(b2[0]);
        float2 p1 = __bfloat1622float2(b2[1]);
        float2 p2 = __bfloat1622float2(b2[2]);
        float2 p3 = __bfloat1622float2(b2[3]);
        S[0] = p0.x; S[1] = p0.y; S[2] = p1.x; S[3] = p1.y;
        S[4] = p2.x; S[5] = p2.y; S[6] = p3.x; S[7] = p3.y;
    } else {
        const float* st = static_cast<const float*>(state_base);
        const float4* sp = reinterpret_cast<const float4*>(st + s_off);
        float4 f0 = __ldcs(sp + 0);
        float4 f1 = __ldcs(sp + 1);
        S[0] = f0.x; S[1] = f0.y; S[2] = f0.z; S[3] = f0.w;
        S[4] = f1.x; S[5] = f1.y; S[6] = f1.z; S[7] = f1.w;
    }
}

template <bool USE_BF16_CKPT>
__device__ __forceinline__ void replayssm_store_state8(
    void* __restrict__ state_base,
    size_t s_off,
    const float (&S)[8]
) {
    if constexpr (USE_BF16_CKPT) {
        __nv_bfloat16* st = static_cast<__nv_bfloat16*>(state_base);
        uint4 out_raw;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
        o2[0] = __floats2bfloat162_rn(S[0], S[1]);
        o2[1] = __floats2bfloat162_rn(S[2], S[3]);
        o2[2] = __floats2bfloat162_rn(S[4], S[5]);
        o2[3] = __floats2bfloat162_rn(S[6], S[7]);
        __stcs(reinterpret_cast<uint4*>(st + s_off), out_raw);
    } else {
        float* st = static_cast<float*>(state_base);
        float4* sp = reinterpret_cast<float4*>(st + s_off);
        __stcs(sp + 0, make_float4(S[0], S[1], S[2], S[3]));
        __stcs(sp + 1, make_float4(S[4], S[5], S[6], S[7]));
    }
}

// ============================================================================
// Device Helper: In-Register Ring Replay (Zero __syncthreads(), 128-bit loads)
// ============================================================================
template <int L>
__device__ __forceinline__ void replayssm_replay_ring_in_regs(
    const ReplaySsmRingView<L>& ring,
    int layer_idx,
    int sl,
    int rlen,
    int kh,
    int vh,
    int v_idx,
    int k0,
    float (&S)[8]
) {
    const size_t base_step = ((size_t)layer_idx * (size_t)ring.max_slots + (size_t)sl) * (size_t)L;
    for (int r = 0; r < rlen; ++r) {
        const size_t step = base_step + (size_t)r;

        // 128-bit coalesced load of 8 BF16 key elements (L1-broadcast across 8 v_local lanes)
        const uint4 raw_k = __ldg(reinterpret_cast<const uint4*>(
            ring.d_ring_k + step * REPLAYSSM_K_DIM + (size_t)kh * 128 + k0));
        const __nv_bfloat162* kb2 = reinterpret_cast<const __nv_bfloat162*>(&raw_k);
        const float k_inv   = __ldg(ring.d_ring_k_inv + step * REPLAYSSM_NUM_KH + kh);
        const float decay_t = __ldg(ring.d_ring_g     + step * REPLAYSSM_NUM_VH + vh);
        const float beta_t  = __ldg(ring.d_ring_beta  + step * REPLAYSSM_NUM_VH + vh);
        const float v_val   = __bfloat162float(
            __ldg(ring.d_ring_v + step * REPLAYSSM_V_DIM + (size_t)vh * 128 + v_idx));

        float2 p0 = __bfloat1622float2(kb2[0]);
        float2 p1 = __bfloat1622float2(kb2[1]);
        float2 p2 = __bfloat1622float2(kb2[2]);
        float2 p3 = __bfloat1622float2(kb2[3]);

        float kt[8] = {
            p0.x * k_inv, p0.y * k_inv, p1.x * k_inv, p1.y * k_inv,
            p2.x * k_inv, p2.y * k_inv, p3.x * k_inv, p3.y * k_inv
        };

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

        float delta_v = (v_val - kv_mem) * beta_t;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j] = fmaf(kt[j], delta_v, S[j]);
        }
    }
}

// ============================================================================
// 1. ReplaySSM Batched Verify Kernel (Per-Layer, Zero State Writeback!)
//    Grid:  dim3(32, 16, B_slots)   [vh = blockIdx.x, vtile = blockIdx.y, b = blockIdx.z]
//    Block: (128)                   [v_local = tid >> 4, k_lane = tid & 15]
//
//    Reads S_ckpt ONCE, replays `ring_len in [0..L-1]` committed tuples in
//    registers, then evaluates `vt` draft tokens from `qkvz` + `ba_raw`.
//    ZERO writes to S_ckpt or ring!
// ============================================================================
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

template <int L = REPLAYSSM_DEFAULT_L, bool USE_BF16_CKPT = false, bool TREE_MODE = false>
__global__ void __launch_bounds__(128) k_gdn_replayssm_verify_iq(
    const __nv_bfloat16* __restrict__ qkvz,       // [B_slots * vt, 12288]
    const float* __restrict__ ba_raw,             // [B_slots * vt, 64]
    const float* __restrict__ ssm_a,              // [32]
    const float* __restrict__ dt_bias,            // [32]
    const void* __restrict__ state_ckpt,          // [max_slots, 32, 128, 128] FP32 or BF16
    ReplaySsmRingView<L> ring,
    int layer_idx,
    const int* __restrict__ slot_ids,             // [B_slots]
    __nv_bfloat16* __restrict__ out_bf16,         // [B_slots * vt, 4096]
    int vt,
    const int8_t* __restrict__ d_tree_parent = nullptr
) {
    if (vt <= 0) return;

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

    const size_t slot_off = (size_t)sl * GDN_BATCH_STATE_SLOT_STRIDE;
    const size_t s_off    = slot_off + ((size_t)vh * 128 + v_idx) * 128 + k0;

    float S[8];
    replayssm_load_state8<USE_BF16_CKPT>(state_ckpt, s_off, S);

    // Phase 1: Replay committed ring tuples [0 .. ring_len-1] purely in registers
    const int rlen = ring.d_ring_len[sl];
    if (rlen > 0) {
        replayssm_replay_ring_in_regs<L>(ring, layer_idx, sl, rlen, kh, vh, v_idx, k0, S);
    }

    // Phase 2: Evaluate `vt` draft tokens (exact match to k_gdn_recurrence_batch_verify_iq)
    const float nA  = __ldg(ssm_a + vh);
    const float dtb = __ldg(dt_bias + vh);
    constexpr float Q_SCALE = 0.08838834764831845f; // 1 / sqrt(128)
    __shared__ float s_q[128], s_k[128], s_v[8], smem_q[4], smem_k[4];
    __shared__ GdnTreeForkSmem<TREE_MODE> s_S_fork;

    uint8_t save_mask = 0;
    const int8_t* par_row = nullptr;
    if constexpr (TREE_MODE) {
        if (d_tree_parent != nullptr && vt <= 8) {
            par_row = d_tree_parent + (size_t)b * (size_t)vt;
            for (int j = 2; j < vt; ++j) {
                const int p = (int)par_row[j];
                if (p >= 0 && p < 7 && p != j - 1) {
                    save_mask |= (uint8_t)(1u << p);
                }
            }
        }
    }

    for (int k = 0; k < vt; ++k) {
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
        float qv = __bfloat162float(__ldg(row + kh * 128 + tid));
        float kv = __bfloat162float(__ldg(row + 2048 + kh * 128 + tid));
        s_q[tid] = qv;
        s_k[tid] = kv;
        if (tid < 8) {
            s_v[tid] = __bfloat162float(__ldg(row + 4096 + vh * 128 + vtile * 8 + tid));
        }

        float qsq = warp_reduce_sum(qv * qv);
        float ksq = warp_reduce_sum(kv * kv);
        if ((tid & 31) == 0) {
            smem_q[tid >> 5] = qsq;
            smem_k[tid >> 5] = ksq;
        }
        __syncthreads();

        float q_inv = rsqrtf((smem_q[0] + smem_q[1]) + (smem_q[2] + smem_q[3]) + 1e-6f) * Q_SCALE;
        float k_inv = rsqrtf((smem_k[0] + smem_k[1]) + (smem_k[2] + smem_k[3]) + 1e-6f);

        float kt[8], qt[8];
        float4 kf0 = reinterpret_cast<const float4*>(s_k + k0)[0];
        float4 kf1 = reinterpret_cast<const float4*>(s_k + k0)[1];
        float4 qf0 = reinterpret_cast<const float4*>(s_q + k0)[0];
        float4 qf1 = reinterpret_cast<const float4*>(s_q + k0)[1];
        kt[0] = kf0.x * k_inv; kt[1] = kf0.y * k_inv; kt[2] = kf0.z * k_inv; kt[3] = kf0.w * k_inv;
        kt[4] = kf1.x * k_inv; kt[5] = kf1.y * k_inv; kt[6] = kf1.z * k_inv; kt[7] = kf1.w * k_inv;
        qt[0] = qf0.x * q_inv; qt[1] = qf0.y * q_inv; qt[2] = qf0.z * q_inv; qt[3] = qf0.w * q_inv;
        qt[4] = qf1.x * q_inv; qt[5] = qf1.y * q_inv; qt[6] = qf1.z * q_inv; qt[7] = qf1.w * q_inv;

        float beta_t  = sigmoid_f32(__ldg(ba_raw + idx * 64 + vh));
        float a_in    = __ldg(ba_raw + idx * 64 + 32 + vh) + dtb;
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
        float out_v   = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            S[j]  = fmaf(kt[j], delta_v, S[j]);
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
    // ZERO state writeback!
}

// ============================================================================
// 2. ReplaySSM Non-Flush Ring Append Kernel (All 30 Layers, O(1) DRAM!)
//    Grid:  dim3(48, num_layers, B_slots)
//             blockIdx.x in [0..15]  -> K head kh = blockIdx.x (128 threads = 128 dims)
//             blockIdx.x in [16..47] -> V head vh = blockIdx.x - 16 (128 threads = 128 dims)
//    Block: (128)
//
//    Only runs for slots where `0 < n_acc` AND `ring_len + n_acc < L`.
//    Appends `n_acc` accepted (k, k_inv, v, g, beta) tuples into the ring
//    buffer (~0.36 MiB/slot/token across 30 layers) without touching S_ckpt!
// ============================================================================
template <int L = REPLAYSSM_DEFAULT_L>
__global__ void __launch_bounds__(128) k_gdn_replayssm_append_ring_iq(
    const GdnCommitLayerDesc* __restrict__ descs,
    ReplaySsmRingView<L> ring,
    const int* __restrict__ slot_ids,
    const int* __restrict__ n_acc_arr,
    int vt,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    const int b     = blockIdx.z;
    const int steps = n_acc_arr[b];
    if (steps <= 0) return;

    const int sl   = slot_ids[b];
    const int rlen = ring.d_ring_len[sl];
    if (rlen + steps >= L) return; // Handled by flush kernel

    const int gi  = blockIdx.y;
    const int bx  = blockIdx.x;
    const int tid = threadIdx.x;

    const GdnCommitLayerDesc d = descs[gi];
    const float* cs = d.conv_state_all + (size_t)sl * GDN_BATCH_CONV_SLOT_STRIDE;
    const size_t base_idx  = (size_t)b * (size_t)vt;
    const size_t base_step = ((size_t)gi * (size_t)ring.max_slots + (size_t)sl) * (size_t)L + (size_t)rlen;

    if (bx < REPLAYSSM_NUM_KH) {
        // K head block: compute conv1d+silu for 128 K channels + L2 norm scalar
        const int kh  = bx;
        const int c_k = 2048 + kh * 128 + tid;
        const float4 wk = __ldg(reinterpret_cast<const float4*>(d.conv_w + (size_t)c_k * 4));
        float hk0 = __ldg(cs + 0 * GDN_QKV_DIM + c_k);
        float hk1 = __ldg(cs + 1 * GDN_QKV_DIM + c_k);
        float hk2 = __ldg(cs + 2 * GDN_QKV_DIM + c_k);

        __shared__ float smem_k[4];

        for (int k = 0; k < steps; ++k) {
            if (k > 0) __syncthreads();
            const int node_k = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + (size_t)k] : k;
            const size_t idx = base_idx + (size_t)node_k;
            const __nv_bfloat16* pre_row = d.preconv_save + idx * GDN_QKV_DIM;

            float xk = __bfloat162float(__ldg(pre_row + c_k));
            float yk = fmaf(hk0, wk.x, fmaf(hk1, wk.y, fmaf(hk2, wk.z, xk * wk.w)));
            __nv_bfloat16 kv_bf = __float2bfloat16(silu_f32(yk));
            float kv = __bfloat162float(kv_bf);
            hk0 = hk1; hk1 = hk2; hk2 = xk;

            const size_t step = base_step + (size_t)k;
            ring.d_ring_k[step * REPLAYSSM_K_DIM + (size_t)kh * 128 + tid] = kv_bf;

            float ksq = warp_reduce_sum(kv * kv);
            if ((tid & 31) == 0) smem_k[tid >> 5] = ksq;
            __syncthreads();

            if (tid == 0) {
                float k_inv = rsqrtf((smem_k[0] + smem_k[1]) + (smem_k[2] + smem_k[3]) + 1e-6f);
                ring.d_ring_k_inv[step * REPLAYSSM_NUM_KH + kh] = k_inv;
            }
        }
    } else {
        // V head block: compute conv1d+silu for 128 V channels + (g, beta) scalars
        const int vh  = bx - REPLAYSSM_NUM_KH;
        const int c_v = 4096 + vh * 128 + tid;
        const float4 wv = __ldg(reinterpret_cast<const float4*>(d.conv_w + (size_t)c_v * 4));
        float hv0 = __ldg(cs + 0 * GDN_QKV_DIM + c_v);
        float hv1 = __ldg(cs + 1 * GDN_QKV_DIM + c_v);
        float hv2 = __ldg(cs + 2 * GDN_QKV_DIM + c_v);

        const float nA  = (tid == 0) ? __ldg(d.ssm_a + vh)   : 0.0f;
        const float dtb = (tid == 0) ? __ldg(d.dt_bias + vh) : 0.0f;

        for (int k = 0; k < steps; ++k) {
            const int node_k = (d_acc_nodes != nullptr) ? d_acc_nodes[base_idx + (size_t)k] : k;
            const size_t idx = base_idx + (size_t)node_k;
            const __nv_bfloat16* pre_row = d.preconv_save + idx * GDN_QKV_DIM;

            float xv = __bfloat162float(__ldg(pre_row + c_v));
            float yv = fmaf(hv0, wv.x, fmaf(hv1, wv.y, fmaf(hv2, wv.z, xv * wv.w)));
            __nv_bfloat16 vv_bf = __float2bfloat16(silu_f32(yv));
            hv0 = hv1; hv1 = hv2; hv2 = xv;

            const size_t step = base_step + (size_t)k;
            ring.d_ring_v[step * REPLAYSSM_V_DIM + (size_t)vh * 128 + tid] = vv_bf;

            if (tid == 0) {
                float beta_t  = sigmoid_f32(__ldg(d.ba_save + idx * 64 + vh));
                float a_in    = __ldg(d.ba_save + idx * 64 + 32 + vh) + dtb;
                float sp_val  = (a_in > 20.0f) ? a_in : log1pf(__expf(a_in));
                float decay_t = __expf(nA * sp_val);
                ring.d_ring_g[step * REPLAYSSM_NUM_VH + vh]    = decay_t;
                ring.d_ring_beta[step * REPLAYSSM_NUM_VH + vh] = beta_t;
            }
        }
    }
}

// ============================================================================
// 3. ReplaySSM Fused Deferred Checkpoint Flush Kernel (All 30 Layers, 1 Launch)
//    Grid:  dim3(512, num_layers, B_slots)  [blockIdx.x = vh*16 + vtile]
//    Block: (128)                           [v_local = tid >> 4, k_lane = tid & 15]
//
//    Runs for slots where `ring_len + n_acc >= L` (or `force_flush && ring_len + n_acc > 0`).
//    Loads S_ckpt ONCE, fuses all `ring_len` buffered steps + `n_acc` new steps
//    in full FP32 registers, and stores S_ckpt ONCE.
// ============================================================================
template <int L = REPLAYSSM_DEFAULT_L, bool USE_BF16_CKPT = false>
__global__ void __launch_bounds__(128) k_gdn_replayssm_commit_or_flush_iq(
    const GdnCommitLayerDesc* __restrict__ descs,
    __nv_bfloat16* const* __restrict__ state_bf16_ptrs, // used iff USE_BF16_CKPT
    ReplaySsmRingView<L> ring,
    const int* __restrict__ slot_ids,
    const int* __restrict__ n_acc_arr,                  // may be nullptr iff force_flush
    int vt,
    bool force_flush,
    const int32_t* __restrict__ d_acc_nodes = nullptr
) {
    const int b     = blockIdx.z;
    const int sl    = slot_ids[b];
    const int rlen  = ring.d_ring_len[sl];
    const int steps = (n_acc_arr != nullptr) ? n_acc_arr[b] : 0;

    if (force_flush) {
        if (rlen + steps <= 0) return;
    } else {
        if (steps <= 0 || rlen + steps < L) return;
    }

    const int gi      = blockIdx.y;
    const int vh      = blockIdx.x >> 4;
    const int vtile   = blockIdx.x & 15;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const GdnCommitLayerDesc d = descs[gi];
    void* state_base = nullptr;
    if constexpr (USE_BF16_CKPT) {
        state_base = static_cast<void*>(state_bf16_ptrs[gi] + (size_t)sl * GDN_BATCH_STATE_SLOT_STRIDE);
    } else {
        state_base = static_cast<void*>(d.state_all + (size_t)sl * GDN_BATCH_STATE_SLOT_STRIDE);
    }

    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;
    float S[8];
    replayssm_load_state8<USE_BF16_CKPT>(state_base, s_off, S);

    // Phase A: Replay all buffered ring tuples [0 .. rlen-1]
    if (rlen > 0) {
        replayssm_replay_ring_in_regs<L>(ring, gi, sl, rlen, kh, vh, v_idx, k0, S);
    }

    // Phase B: Replay newly accepted steps [0 .. steps-1] inline from preconv_save
    if (steps > 0) {
        const float* cs = d.conv_state_all + (size_t)sl * GDN_BATCH_CONV_SLOT_STRIDE;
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
    }

    replayssm_store_state8<USE_BF16_CKPT>(state_base, s_off, S);
}

// ============================================================================
// 4. Race-Free Ring Occupancy Update & O(1) Speculative Rollback Kernels
// ============================================================================
template <int L = REPLAYSSM_DEFAULT_L>
__global__ void __launch_bounds__(32) k_gdn_replayssm_update_ring_len_iq(
    int* __restrict__ d_ring_len,
    const int* __restrict__ slot_ids,
    const int* __restrict__ n_acc_arr,
    int B_slots,
    bool force_flush
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B_slots) return;
    const int sl = slot_ids[b];
    if (force_flush) {
        d_ring_len[sl] = 0;
        return;
    }
    const int na = (n_acc_arr != nullptr) ? n_acc_arr[b] : 0;
    if (na <= 0) return;
    const int next_len = d_ring_len[sl] + na;
    d_ring_len[sl] = (next_len >= L) ? 0 : next_len;
}

__global__ void __launch_bounds__(32) k_gdn_replayssm_rollback_iq(
    int* __restrict__ d_ring_len,
    const int* __restrict__ slot_ids,
    const int* __restrict__ n_drop_arr,
    int B_slots
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B_slots) return;
    const int sl   = slot_ids[b];
    const int drop = n_drop_arr[b];
    if (drop <= 0) return;
    const int cur = d_ring_len[sl];
    d_ring_len[sl] = (cur > drop) ? (cur - drop) : 0;
}

// ============================================================================
// 5. Drop-In C++ Host Launch Helpers
// ============================================================================
template <int L = REPLAYSSM_DEFAULT_L>
struct ReplaySsmVerifyDesc {
    const __nv_bfloat16* qkvz;          // [B_slots * vt, 12288]
    const float*         ba_raw;        // [B_slots * vt, 64]
    const float*         ssm_a;         // [32]
    const float*         dt_bias;       // [32]
    const void*          state_ckpt;    // [max_slots, 32, 128, 128] FP32 or BF16 (read-only)
    ReplaySsmRingView<L> ring;
    int                  layer_idx;     // gi in [0..29]
    const int*           slot_ids;      // [B_slots]
    __nv_bfloat16*       out_bf16;      // [B_slots * vt, 4096]
    int                  B_slots;
    int                  vt;
    bool                 use_bf16_ckpt;
    const int8_t*        d_tree_parent = nullptr; // optional [B_slots * vt] tree parent indices
};

template <int L = REPLAYSSM_DEFAULT_L>
inline void launch_replayssm_verify(
    const ReplaySsmVerifyDesc<L>& desc,
    cudaStream_t stream,
    const int8_t* d_tree_parent = nullptr
) {
    if (desc.B_slots <= 0 || desc.vt <= 0) return;
    const int8_t* tp = (d_tree_parent != nullptr) ? d_tree_parent : desc.d_tree_parent;
    const bool tree_mode = (tp != nullptr && desc.vt <= 8);
    const dim3 grid(32, 16, desc.B_slots);
    if (tree_mode) {
        if (desc.use_bf16_ckpt) {
            k_gdn_replayssm_verify_iq<L, true, true><<<grid, 128, 0, stream>>>(
                desc.qkvz, desc.ba_raw, desc.ssm_a, desc.dt_bias,
                desc.state_ckpt, desc.ring, desc.layer_idx,
                desc.slot_ids, desc.out_bf16, desc.vt, tp);
        } else {
            k_gdn_replayssm_verify_iq<L, false, true><<<grid, 128, 0, stream>>>(
                desc.qkvz, desc.ba_raw, desc.ssm_a, desc.dt_bias,
                desc.state_ckpt, desc.ring, desc.layer_idx,
                desc.slot_ids, desc.out_bf16, desc.vt, tp);
        }
    } else if (desc.use_bf16_ckpt) {
        k_gdn_replayssm_verify_iq<L, true, false><<<grid, 128, 0, stream>>>(
            desc.qkvz, desc.ba_raw, desc.ssm_a, desc.dt_bias,
            desc.state_ckpt, desc.ring, desc.layer_idx,
            desc.slot_ids, desc.out_bf16, desc.vt, nullptr);
    } else {
        k_gdn_replayssm_verify_iq<L, false, false><<<grid, 128, 0, stream>>>(
            desc.qkvz, desc.ba_raw, desc.ssm_a, desc.dt_bias,
            desc.state_ckpt, desc.ring, desc.layer_idx,
            desc.slot_ids, desc.out_bf16, desc.vt, nullptr);
    }
}

template <int L = REPLAYSSM_DEFAULT_L>
struct ReplaySsmCommitDesc {
    const GdnCommitLayerDesc* layer_descs;     // [num_layers] device ptr
    __nv_bfloat16* const*     state_bf16_ptrs; // [num_layers] device ptr (required iff use_bf16_ckpt)
    float* const*             conv_ptrs;       // [num_layers] device ptr
    __nv_bfloat16* const*     preconv_ptrs;    // [num_layers] device ptr
    ReplaySsmRingView<L>      ring;
    const int*                slot_ids;        // [B_slots] device ptr
    const int*                n_acc_arr;       // [B_slots] device ptr
    int                       B_slots;
    int                       vt;
    int                       num_layers;
    bool                      use_bf16_ckpt;
    bool                      commit_conv = true;

    // Optional host shadow arrays (zero GPU sync!):
    // When all 3 are non-null, launch_replayssm_commit skips the 512-block
    // state-flush kernel entirely on non-flush steps (and skips ring-append
    // when every slot in the batch flushes), updating h_ring_len in-place.
    const int*                h_slot_ids  = nullptr;
    const int*                h_n_acc     = nullptr;
    int*                      h_ring_len  = nullptr; // [max_slots] host shadow
    const int32_t*            d_acc_nodes = nullptr; // optional [B_slots * vt] accepted tree node indices
};

template <int L = REPLAYSSM_DEFAULT_L>
inline void launch_replayssm_commit(
    const ReplaySsmCommitDesc<L>& desc,
    cudaStream_t stream,
    const int32_t* d_acc_nodes = nullptr
) {
    if (desc.B_slots <= 0 || desc.num_layers <= 0) return;
    const int32_t* acc_nodes = (d_acc_nodes != nullptr) ? d_acc_nodes : desc.d_acc_nodes;

    bool need_append = true;
    bool need_flush  = true;

    if (desc.h_slot_ids != nullptr && desc.h_n_acc != nullptr && desc.h_ring_len != nullptr) {
        need_append = false;
        need_flush  = false;
        for (int b = 0; b < desc.B_slots; ++b) {
            const int na = desc.h_n_acc[b];
            if (na <= 0) continue;
            const int sl  = desc.h_slot_ids[b];
            const int nxt = desc.h_ring_len[sl] + na;
            if (nxt >= L) {
                need_flush = true;
                desc.h_ring_len[sl] = 0;
            } else {
                need_append = true;
                desc.h_ring_len[sl] = nxt;
            }
        }
    }

    if (need_append) {
        const dim3 app_grid(REPLAYSSM_NUM_KH + REPLAYSSM_NUM_VH, desc.num_layers, desc.B_slots); // (48, 30, B)
        k_gdn_replayssm_append_ring_iq<L><<<app_grid, 128, 0, stream>>>(
            desc.layer_descs, desc.ring, desc.slot_ids, desc.n_acc_arr, desc.vt, acc_nodes);
    }

    if (need_flush) {
        const dim3 fl_grid(512, desc.num_layers, desc.B_slots);
        if (desc.use_bf16_ckpt && desc.state_bf16_ptrs != nullptr) {
            k_gdn_replayssm_commit_or_flush_iq<L, true><<<fl_grid, 128, 0, stream>>>(
                desc.layer_descs, desc.state_bf16_ptrs, desc.ring,
                desc.slot_ids, desc.n_acc_arr, desc.vt, false, acc_nodes);
        } else {
            k_gdn_replayssm_commit_or_flush_iq<L, false><<<fl_grid, 128, 0, stream>>>(
                desc.layer_descs, nullptr, desc.ring,
                desc.slot_ids, desc.n_acc_arr, desc.vt, false, acc_nodes);
        }
    }

    // Race-free ring occupancy update after all 30 layers finish reading old d_ring_len
    const int upd_blocks = (desc.B_slots + 31) / 32;
    k_gdn_replayssm_update_ring_len_iq<L><<<upd_blocks, 32, 0, stream>>>(
        desc.ring.d_ring_len, desc.slot_ids, desc.n_acc_arr, desc.B_slots, false);

    // Shift conv1d rolling history (must run after inline conv1d replay above)
    if (desc.commit_conv && desc.conv_ptrs != nullptr && desc.preconv_ptrs != nullptr) {
        const dim3 conv_grid(GDN_QKV_DIM / 1024, desc.num_layers, desc.B_slots);
        k_gdn_conv_commit_all_layers_batch_iq<<<conv_grid, 256, 0, stream>>>(
            desc.conv_ptrs, desc.preconv_ptrs, desc.slot_ids, desc.n_acc_arr, desc.vt, acc_nodes);
    }
}

// Force-flush buffered ring tokens into S_ckpt (e.g. before prefix-cache save or slot eviction).
template <int L = REPLAYSSM_DEFAULT_L>
inline void launch_replayssm_force_flush(
    const ReplaySsmCommitDesc<L>& desc,
    cudaStream_t stream
) {
    if (desc.B_slots <= 0 || desc.num_layers <= 0) return;

    if (desc.h_slot_ids != nullptr && desc.h_ring_len != nullptr) {
        bool any_dirty = false;
        for (int b = 0; b < desc.B_slots; ++b) {
            const int sl = desc.h_slot_ids[b];
            if (desc.h_ring_len[sl] > 0) {
                any_dirty = true;
                desc.h_ring_len[sl] = 0;
            }
        }
        if (!any_dirty) return;
    }

    const dim3 fl_grid(512, desc.num_layers, desc.B_slots);
    if (desc.use_bf16_ckpt && desc.state_bf16_ptrs != nullptr) {
        k_gdn_replayssm_commit_or_flush_iq<L, true><<<fl_grid, 128, 0, stream>>>(
            desc.layer_descs, desc.state_bf16_ptrs, desc.ring,
            desc.slot_ids, nullptr, desc.vt, true);
    } else {
        k_gdn_replayssm_commit_or_flush_iq<L, false><<<fl_grid, 128, 0, stream>>>(
            desc.layer_descs, nullptr, desc.ring,
            desc.slot_ids, nullptr, desc.vt, true);
    }

    const int upd_blocks = (desc.B_slots + 31) / 32;
    k_gdn_replayssm_update_ring_len_iq<L><<<upd_blocks, 32, 0, stream>>>(
        desc.ring.d_ring_len, desc.slot_ids, nullptr, desc.B_slots, true);
}

// ============================================================================
// 6. Live Engine Guards: Conv1D Fingerprint Validation, Single-Slot Flush &
//    Registry Dispatch (100% CUDA-Graph-Capturable)
// ============================================================================
__device__ __forceinline__ uint64_t replayssm_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t replayssm_hash_conv_warp(const float* __restrict__ cs_slot) {
    const int lane = threadIdx.x & 31;
    const uint32_t b0 = __float_as_uint(__ldg(cs_slot + 0 * GDN_QKV_DIM + lane * 256));
    const uint32_t b1 = __float_as_uint(__ldg(cs_slot + 1 * GDN_QKV_DIM + lane * 256 + 64));
    const uint32_t b2 = __float_as_uint(__ldg(cs_slot + 2 * GDN_QKV_DIM + lane * 256 + 128));
    const uint32_t b3 = __float_as_uint(__ldg(cs_slot + 2 * GDN_QKV_DIM + lane * 256 + 192));
    uint64_t h = replayssm_splitmix64((((uint64_t)b0 << 32) | (uint64_t)b1) ^ ((uint64_t)lane * 0x517cc1b727220a95ULL));
    h ^= replayssm_splitmix64((((uint64_t)b2 << 32) | (uint64_t)b3) ^ ((uint64_t)(lane + 32) * 0x2545f4914f6cdd1dULL));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t lo = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)(h & 0xFFFFFFFFULL), off);
        uint32_t hi = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t)(h >> 32), off);
        h ^= (((uint64_t)hi << 32) | (uint64_t)lo);
    }
    return (h == 0ULL) ? 1ULL : h;
}

__global__ void __launch_bounds__(32) k_gdn_replayssm_stamp_conv_hash_iq(
    const float* __restrict__ conv0_all,
    const int* __restrict__ d_ring_len,
    uint64_t* __restrict__ d_ring_conv_hash,
    const int* __restrict__ slot_ids,
    int B_slots
) {
    const int b = blockIdx.x;
    if (b >= B_slots) return;
    const int sl = slot_ids[b];
    if (d_ring_len[sl] <= 0) {
        if (threadIdx.x == 0) d_ring_conv_hash[sl] = 0ULL;
        return;
    }
    const uint64_t h = replayssm_hash_conv_warp(conv0_all + (size_t)sl * GDN_BATCH_CONV_SLOT_STRIDE);
    if (threadIdx.x == 0) d_ring_conv_hash[sl] = h;
}

__global__ void __launch_bounds__(32) k_gdn_replayssm_validate_slots_iq(
    const float* __restrict__ conv0_all,
    int* __restrict__ d_ring_len,
    uint64_t* __restrict__ d_ring_conv_hash,
    const int* __restrict__ slot_ids, // nullptr => use single_slot
    int B_slots,
    int single_slot
) {
    const int b = blockIdx.x;
    if (b >= B_slots) return;
    const int sl = (slot_ids != nullptr) ? slot_ids[b] : single_slot;
    if (d_ring_len[sl] <= 0) return;
    const uint64_t h = replayssm_hash_conv_warp(conv0_all + (size_t)sl * GDN_BATCH_CONV_SLOT_STRIDE);
    if (threadIdx.x == 0 && h != d_ring_conv_hash[sl]) {
        d_ring_len[sl] = 0;
        d_ring_conv_hash[sl] = 0ULL;
    }
}

template <int L = REPLAYSSM_DEFAULT_L>
__global__ void __launch_bounds__(128) k_gdn_replayssm_flush_single_slot_fp32_iq(
    const GdnCommitLayerDesc* __restrict__ descs,
    ReplaySsmRingView<L> ring,
    int sl
) {
    const int rlen = ring.d_ring_len[sl];
    if (rlen <= 0) return;

    const int gi      = blockIdx.y;
    const int vh      = blockIdx.x >> 4;
    const int vtile   = blockIdx.x & 15;
    const int kh      = vh & 15;
    const int tid     = threadIdx.x;
    const int v_local = tid >> 4;
    const int k_lane  = tid & 15;
    const int v_idx   = vtile * 8 + v_local;
    const int k0      = k_lane * 8;

    const GdnCommitLayerDesc d = descs[gi];
    void* state_base = static_cast<void*>(d.state_all + (size_t)sl * GDN_BATCH_STATE_SLOT_STRIDE);
    const size_t s_off = ((size_t)vh * 128 + v_idx) * 128 + k0;

    float S[8];
    replayssm_load_state8<false>(state_base, s_off, S);
    replayssm_replay_ring_in_regs<L>(ring, gi, sl, rlen, kh, vh, v_idx, k0, S);
    replayssm_store_state8<false>(state_base, s_off, S);
}

__global__ void __launch_bounds__(32) k_gdn_replayssm_clear_single_slot_iq(
    int* __restrict__ d_ring_len,
    uint64_t* __restrict__ d_ring_conv_hash,
    int sl
) {
    if (threadIdx.x == 0) {
        d_ring_len[sl] = 0;
        if (d_ring_conv_hash) d_ring_conv_hash[sl] = 0ULL;
    }
}

template <int L = REPLAYSSM_DEFAULT_L>
inline void launch_replayssm_validate_slots(
    const float* conv0_all,
    const ReplaySsmRingView<L>& ring,
    const int* slot_ids,
    int B_slots,
    int single_slot,
    cudaStream_t stream
) {
    if (!conv0_all || !ring.d_ring_len || !ring.d_ring_conv_hash || B_slots <= 0) return;
    k_gdn_replayssm_validate_slots_iq<<<B_slots, 32, 0, stream>>>(
        conv0_all, ring.d_ring_len, ring.d_ring_conv_hash, slot_ids, B_slots, single_slot);
}

template <int L = REPLAYSSM_DEFAULT_L>
inline void launch_replayssm_flush_single_slot_fp32(
    const GdnCommitLayerDesc* layer_descs,
    const float* conv0_all,
    const ReplaySsmRingView<L>& ring,
    int sl,
    int num_layers,
    cudaStream_t stream
) {
    if (!layer_descs || !ring.d_ring_len || sl < 0 || sl >= ring.max_slots || num_layers <= 0) return;
    launch_replayssm_validate_slots(conv0_all, ring, nullptr, 1, sl, stream);
    k_gdn_replayssm_flush_single_slot_fp32_iq<L><<<dim3(512, num_layers), 128, 0, stream>>>(
        layer_descs, ring, sl);
    k_gdn_replayssm_clear_single_slot_iq<<<1, 32, 0, stream>>>(
        ring.d_ring_len, ring.d_ring_conv_hash, sl);
}

struct ReplaySsmEngineBinding {
    const GdnCommitLayerDesc* layer_descs = nullptr;
    ReplaySsmRingView<REPLAYSSM_DEFAULT_L> ring{};
    const float* conv0_all = nullptr;
    bool enabled = false;
};

struct ReplaySsmRegistry {
    static constexpr int MAX_ENGINES = 8;
    std::mutex mu;
    ReplaySsmEngineBinding entries[MAX_ENGINES]{};

    static ReplaySsmRegistry& instance() {
        static ReplaySsmRegistry reg;
        return reg;
    }

    void bind(const GdnCommitLayerDesc* descs, const ReplaySsmRingView<REPLAYSSM_DEFAULT_L>& ring, const float* conv0_all, bool enabled) {
        if (!descs) return;
        std::lock_guard<std::mutex> lk(mu);
        int free_idx = -1;
        for (int i = 0; i < MAX_ENGINES; ++i) {
            if (entries[i].layer_descs == descs) {
                entries[i] = ReplaySsmEngineBinding{descs, ring, conv0_all, enabled};
                return;
            }
            if (free_idx < 0 && entries[i].layer_descs == nullptr) free_idx = i;
        }
        if (free_idx >= 0) {
            entries[free_idx] = ReplaySsmEngineBinding{descs, ring, conv0_all, enabled};
        }
    }

    void unbind(const GdnCommitLayerDesc* descs) {
        if (!descs) return;
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < MAX_ENGINES; ++i) {
            if (entries[i].layer_descs == descs) {
                entries[i] = ReplaySsmEngineBinding{};
            }
        }
    }

    bool lookup(const GdnCommitLayerDesc* descs, ReplaySsmEngineBinding& out) {
        if (!descs) return false;
        std::lock_guard<std::mutex> lk(mu);
        for (int i = 0; i < MAX_ENGINES; ++i) {
            if (entries[i].layer_descs == descs && entries[i].enabled && entries[i].ring.d_ring_len != nullptr) {
                out = entries[i];
                return true;
            }
        }
        return false;
    }
};

// Drop-in dispatcher for Qwen4IQEngine::commit_verify_state_batch and
// Qwen4IQEngine::ensure_batch_verify_commit_graph (100% CUDA-Graph-capturable).
inline void launch_gdn_batch_commit_or_replayssm(
    const GdnBatchCommitDesc& desc,
    cudaStream_t stream,
    const int32_t* d_acc_nodes = nullptr
) {
    const int32_t* acc_nodes = (d_acc_nodes != nullptr) ? d_acc_nodes : desc.d_acc_nodes;
    ReplaySsmEngineBinding binding;
    if (ReplaySsmRegistry::instance().lookup(desc.layer_descs, binding)) {
        ReplaySsmCommitDesc<REPLAYSSM_DEFAULT_L> rdesc{};
        rdesc.layer_descs     = desc.layer_descs;
        rdesc.state_bf16_ptrs = desc.state_bf16_ptrs;
        rdesc.conv_ptrs       = desc.conv_ptrs;
        rdesc.preconv_ptrs    = desc.preconv_ptrs;
        rdesc.ring            = binding.ring;
        rdesc.slot_ids        = desc.slot_ids;
        rdesc.n_acc_arr       = desc.n_acc_arr;
        rdesc.B_slots         = desc.B_slots;
        rdesc.vt              = desc.vt;
        rdesc.num_layers      = desc.num_layers;
        rdesc.use_bf16_ckpt   = (desc.state_bf16_ptrs != nullptr);
        rdesc.commit_conv     = true;
        rdesc.d_acc_nodes     = acc_nodes;
        launch_replayssm_commit<REPLAYSSM_DEFAULT_L>(rdesc, stream, acc_nodes);
        if (binding.conv0_all != nullptr && binding.ring.d_ring_conv_hash != nullptr && desc.B_slots > 0) {
            k_gdn_replayssm_stamp_conv_hash_iq<<<desc.B_slots, 32, 0, stream>>>(
                binding.conv0_all, binding.ring.d_ring_len, binding.ring.d_ring_conv_hash,
                desc.slot_ids, desc.B_slots);
        }
        return;
    }
    launch_gdn_batch_commit_fused(desc, stream, acc_nodes);
}

} // namespace q4iq
