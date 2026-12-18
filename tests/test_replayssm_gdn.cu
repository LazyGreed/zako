// Standalone CUDA parity & amortized benchmark test for ReplaySSM (arXiv:2610.13778)
// on Qwen4's 30 GDN layers (32 V-heads x 128 x 128 state).
//
// Compiles with:
//   nvcc -O3 -std=c++17 -arch=sm_121a tests/test_replayssm_gdn.cu -o /tmp/test_replayssm_gdn
//
// Verifies:
//   1. Exact numerical parity (max_abs_err < 1e-5 FP32, matching BF16 tolerance)
//      vs standard eager step-by-step GDN recurrence across 32 consecutive
//      speculative steps with uneven n_acc[b] in [1..8] for B = 1, 8, 16
//      (testing both host-shadow fast path and pure device-driven path, plus
//      explicit O(1) ring rollback and force-flush).
//   2. Amortized per-step commit latency (and net verify+commit latency) across
//      all 30 GDN layers vs current 2-launch BF16 commit on GB10.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>

#include "../engines/zako/csrc/core/engine_contracts.hpp"
#include "../engines/zako/csrc/core/kernels_iq_sm86.cuh"
#include "../engines/zako/csrc/core/kernels_iq_replayssm.cuh"

#define CUDA_OK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

using namespace q4iq;

static constexpr int FULL_GDN_LAYERS   = 30;
static constexpr int PARITY_GDN_LAYERS = 2;
static constexpr int RING_L            = 16;
static constexpr int VT_STRIDE         = 8;
static constexpr int NUM_STEPS         = 32;
static constexpr int NUM_INPUT_BANKS   = 4;
static constexpr size_t STATE_ELEMS    = 32ULL * 128ULL * 128ULL; // 524,288
static constexpr size_t CONV_ELEMS     = 3ULL * GDN_QKV_DIM;      // 24,576

// ============================================================================
// GPU Comparison Helpers
// ============================================================================
__global__ void k_compare_bf16_pair(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    size_t n,
    unsigned long long* __restrict__ out_diffs,
    double* __restrict__ out_sum_sq_err,
    double* __restrict__ out_sum_sq_ref,
    float* __restrict__ out_max_abs
) {
    size_t idx    = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long diffs = 0;
    double err2 = 0.0, ref2 = 0.0;
    float max_abs = 0.0f;
    for (size_t i = idx; i < n; i += stride) {
        float fa = __bfloat162float(a[i]);
        float fb = __bfloat162float(b[i]);
        float d  = fabsf(fa - fb);
        if (d > 0.0f) diffs++;
        if (d > max_abs) max_abs = d;
        err2 += (double)d * (double)d;
        ref2 += (double)fa * (double)fa;
    }
    if (diffs > 0) atomicAdd(out_diffs, diffs);
    if (err2 > 0.0) atomicAdd(out_sum_sq_err, err2);
    if (ref2 > 0.0) atomicAdd(out_sum_sq_ref, ref2);
    if (max_abs > 0.0f) {
        uint32_t umax;
        memcpy(&umax, &max_abs, sizeof(uint32_t));
        atomicMax(reinterpret_cast<unsigned int*>(out_max_abs), umax);
    }
}

__global__ void k_compare_f32_pair(
    const float* __restrict__ a,
    const float* __restrict__ b,
    size_t n,
    unsigned long long* __restrict__ out_bit_diffs,
    float* __restrict__ out_max_abs
) {
    size_t idx    = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long diffs = 0;
    float max_abs = 0.0f;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], sizeof(uint32_t));
        memcpy(&ub, &b[i], sizeof(uint32_t));
        if (ua != ub) {
            diffs++;
            float d = fabsf(a[i] - b[i]);
            if (d > max_abs) max_abs = d;
        }
    }
    if (diffs > 0) atomicAdd(out_bit_diffs, diffs);
    if (max_abs > 0.0f) {
        uint32_t umax;
        memcpy(&umax, &max_abs, sizeof(uint32_t));
        atomicMax(reinterpret_cast<unsigned int*>(out_max_abs), umax);
    }
}

__global__ void k_compare_f32_vs_bf16_state(
    const float* __restrict__ ref_f32,
    const __nv_bfloat16* __restrict__ got_bf16,
    size_t n,
    double* __restrict__ out_sum_sq_err,
    double* __restrict__ out_sum_sq_ref,
    float* __restrict__ out_max_abs
) {
    size_t idx    = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    double err2 = 0.0, ref2 = 0.0;
    float max_abs = 0.0f;
    for (size_t i = idx; i < n; i += stride) {
        float r = ref_f32[i];
        float g = __bfloat162float(got_bf16[i]);
        float d = fabsf(r - g);
        if (d > max_abs) max_abs = d;
        err2 += (double)d * (double)d;
        ref2 += (double)r * (double)r;
    }
    if (err2 > 0.0) atomicAdd(out_sum_sq_err, err2);
    if (ref2 > 0.0) atomicAdd(out_sum_sq_ref, ref2);
    if (max_abs > 0.0f) {
        uint32_t umax;
        memcpy(&umax, &max_abs, sizeof(uint32_t));
        atomicMax(reinterpret_cast<unsigned int*>(out_max_abs), umax);
    }
}

// ============================================================================
// Phase 1: 32-Step Speculative Numerical Parity (FP32 + BF16, B = 1, 8, 16)
// ============================================================================
struct ParityHarness {
    static constexpr int NL        = PARITY_GDN_LAYERS;
    static constexpr int MAX_SLOTS = 16;

    float*         d_state_init[NL]{};
    float*         d_state_ref_f32[NL]{};
    float*         d_state_rep_f32[NL]{};
    __nv_bfloat16* d_state_eager_bf16[NL]{};
    __nv_bfloat16* d_state_rep_bf16[NL]{};

    float*         d_conv_init[NL]{};
    float*         d_conv_ref_f32[NL]{};
    float*         d_conv_rep_f32[NL]{};
    float*         d_conv_eager_bf16[NL]{};
    float*         d_conv_rep_bf16[NL]{};

    // Input banks [NUM_INPUT_BANKS][NL] for varied per-step inputs
    __nv_bfloat16* d_qkvz_raw[NUM_INPUT_BANKS][NL]{};
    float*         d_ba_bank[NUM_INPUT_BANKS][NL]{};

    // Scratch per-step buffers
    __nv_bfloat16* d_qkvz_work = nullptr;
    __nv_bfloat16* d_preconv_save[NL]{};
    __nv_bfloat16* d_out_ref_f32 = nullptr;
    __nv_bfloat16* d_out_rep_f32 = nullptr;
    __nv_bfloat16* d_out_eager_bf16 = nullptr;
    __nv_bfloat16* d_out_rep_bf16 = nullptr;

    // Layer weights
    float*         d_conv_w[NL]{};
    float*         d_ssm_a[NL]{};
    float*         d_dt_bias[NL]{};

    // Descriptor tables
    GdnCommitLayerDesc* d_descs_ref_f32 = nullptr;
    GdnCommitLayerDesc* d_descs_rep_f32 = nullptr;
    GdnCommitLayerDesc* d_descs_eager_bf16 = nullptr;
    GdnCommitLayerDesc* d_descs_rep_bf16 = nullptr;
    float**             d_conv_ptrs_ref_f32 = nullptr;
    float**             d_conv_ptrs_rep_f32 = nullptr;
    float**             d_conv_ptrs_eager_bf16 = nullptr;
    float**             d_conv_ptrs_rep_bf16 = nullptr;
    __nv_bfloat16**     d_preconv_ptrs = nullptr;
    __nv_bfloat16**     d_state_eager_bf16_ptrs = nullptr;
    __nv_bfloat16**     d_state_rep_bf16_ptrs = nullptr;

    ReplaySsmRingState<RING_L> ring_f32;
    ReplaySsmRingState<RING_L> ring_bf16;

    int* d_slot_ids = nullptr;
    int* d_n_acc    = nullptr;
    int* d_n_drop   = nullptr;

    unsigned long long* d_diffs = nullptr;
    double*             d_sum_sq_err = nullptr;
    double*             d_sum_sq_ref = nullptr;
    float*              d_max_abs = nullptr;

    void init() {
        std::mt19937 rng(20261216);
        std::uniform_real_distribution<float> dist_small(-0.20f, 0.20f);
        std::uniform_real_distribution<float> dist_w(-0.45f, 0.45f);
        std::uniform_real_distribution<float> dist_a(-1.2f, -0.05f);
        std::uniform_real_distribution<float> dist_ba(-2.0f, 2.0f);

        const size_t st_elems   = (size_t)MAX_SLOTS * STATE_ELEMS;
        const size_t cv_elems   = (size_t)MAX_SLOTS * CONV_ELEMS;
        const size_t qkvz_elems = (size_t)MAX_SLOTS * VT_STRIDE * 12288ULL;
        const size_t pre_elems  = (size_t)MAX_SLOTS * VT_STRIDE * GDN_QKV_DIM;
        const size_t ba_elems   = (size_t)MAX_SLOTS * VT_STRIDE * 64ULL;
        const size_t out_elems  = (size_t)MAX_SLOTS * VT_STRIDE * 4096ULL;

        std::vector<float> h_st(st_elems);
        std::vector<float> h_cv(cv_elems);
        std::vector<__nv_bfloat16> h_qkvz(qkvz_elems);
        std::vector<float> h_ba(ba_elems);
        std::vector<float> h_cw((size_t)GDN_QKV_DIM * 4);
        std::vector<float> h_a(32), h_dtb(32);

        for (int gi = 0; gi < NL; ++gi) {
            CUDA_OK(cudaMalloc(&d_state_init[gi],       st_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_state_ref_f32[gi],    st_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_state_rep_f32[gi],    st_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_state_eager_bf16[gi], st_elems * sizeof(__nv_bfloat16)));
            CUDA_OK(cudaMalloc(&d_state_rep_bf16[gi],   st_elems * sizeof(__nv_bfloat16)));

            CUDA_OK(cudaMalloc(&d_conv_init[gi],       cv_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_conv_ref_f32[gi],    cv_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_conv_rep_f32[gi],    cv_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_conv_eager_bf16[gi], cv_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_conv_rep_bf16[gi],   cv_elems * sizeof(float)));

            CUDA_OK(cudaMalloc(&d_preconv_save[gi], pre_elems * sizeof(__nv_bfloat16)));
            CUDA_OK(cudaMalloc(&d_conv_w[gi],       (size_t)GDN_QKV_DIM * 4 * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_ssm_a[gi],        32 * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_dt_bias[gi],      32 * sizeof(float)));

            for (size_t i = 0; i < st_elems; ++i) h_st[i] = dist_small(rng);
            for (size_t i = 0; i < cv_elems; ++i) h_cv[i] = dist_small(rng);
            for (size_t i = 0; i < (size_t)GDN_QKV_DIM * 4; ++i) h_cw[i] = dist_w(rng);
            for (int h = 0; h < 32; ++h) {
                h_a[h]   = dist_a(rng);
                h_dtb[h] = dist_w(rng);
            }
            CUDA_OK(cudaMemcpy(d_state_init[gi], h_st.data(), st_elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_conv_init[gi],  h_cv.data(), cv_elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_conv_w[gi],     h_cw.data(), (size_t)GDN_QKV_DIM * 4 * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_ssm_a[gi],      h_a.data(),  32 * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_dt_bias[gi],    h_dtb.data(),32 * sizeof(float), cudaMemcpyHostToDevice));

            for (int bk = 0; bk < NUM_INPUT_BANKS; ++bk) {
                CUDA_OK(cudaMalloc(&d_qkvz_raw[bk][gi], qkvz_elems * sizeof(__nv_bfloat16)));
                CUDA_OK(cudaMalloc(&d_ba_bank[bk][gi],  ba_elems * sizeof(float)));
                for (size_t i = 0; i < qkvz_elems; ++i) h_qkvz[i] = __float2bfloat16(dist_w(rng));
                for (size_t i = 0; i < ba_elems; ++i)   h_ba[i]   = dist_ba(rng);
                CUDA_OK(cudaMemcpy(d_qkvz_raw[bk][gi], h_qkvz.data(), qkvz_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CUDA_OK(cudaMemcpy(d_ba_bank[bk][gi],  h_ba.data(),   ba_elems * sizeof(float), cudaMemcpyHostToDevice));
            }
        }

        CUDA_OK(cudaMalloc(&d_qkvz_work,      qkvz_elems * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_out_ref_f32,    out_elems * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_out_rep_f32,    out_elems * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_out_eager_bf16, out_elems * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_out_rep_bf16,   out_elems * sizeof(__nv_bfloat16)));

        CUDA_OK(ring_f32.allocate(MAX_SLOTS, NL));
        CUDA_OK(ring_bf16.allocate(MAX_SLOTS, NL));

        CUDA_OK(cudaMalloc(&d_descs_ref_f32,    NL * sizeof(GdnCommitLayerDesc)));
        CUDA_OK(cudaMalloc(&d_descs_rep_f32,    NL * sizeof(GdnCommitLayerDesc)));
        CUDA_OK(cudaMalloc(&d_descs_eager_bf16, NL * sizeof(GdnCommitLayerDesc)));
        CUDA_OK(cudaMalloc(&d_descs_rep_bf16,   NL * sizeof(GdnCommitLayerDesc)));

        CUDA_OK(cudaMalloc(&d_conv_ptrs_ref_f32,    NL * sizeof(float*)));
        CUDA_OK(cudaMalloc(&d_conv_ptrs_rep_f32,    NL * sizeof(float*)));
        CUDA_OK(cudaMalloc(&d_conv_ptrs_eager_bf16, NL * sizeof(float*)));
        CUDA_OK(cudaMalloc(&d_conv_ptrs_rep_bf16,   NL * sizeof(float*)));
        CUDA_OK(cudaMalloc(&d_preconv_ptrs,         NL * sizeof(__nv_bfloat16*)));
        CUDA_OK(cudaMalloc(&d_state_eager_bf16_ptrs,NL * sizeof(__nv_bfloat16*)));
        CUDA_OK(cudaMalloc(&d_state_rep_bf16_ptrs,  NL * sizeof(__nv_bfloat16*)));

        CUDA_OK(cudaMemcpy(d_conv_ptrs_ref_f32,    d_conv_ref_f32,    NL * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_conv_ptrs_rep_f32,    d_conv_rep_f32,    NL * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_conv_ptrs_eager_bf16, d_conv_eager_bf16, NL * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_conv_ptrs_rep_bf16,   d_conv_rep_bf16,   NL * sizeof(float*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_preconv_ptrs,         d_preconv_save,    NL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_state_eager_bf16_ptrs,d_state_eager_bf16,NL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_state_rep_bf16_ptrs,  d_state_rep_bf16,  NL * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));

        CUDA_OK(cudaMalloc(&d_slot_ids,   MAX_SLOTS * sizeof(int)));
        CUDA_OK(cudaMalloc(&d_n_acc,      MAX_SLOTS * sizeof(int)));
        CUDA_OK(cudaMalloc(&d_n_drop,     MAX_SLOTS * sizeof(int)));
        CUDA_OK(cudaMalloc(&d_diffs,      sizeof(unsigned long long)));
        CUDA_OK(cudaMalloc(&d_sum_sq_err, sizeof(double)));
        CUDA_OK(cudaMalloc(&d_sum_sq_ref, sizeof(double)));
        CUDA_OK(cudaMalloc(&d_max_abs,    sizeof(float)));
    }

    void update_ba_descs(int bank, cudaStream_t stream) {
        GdnCommitLayerDesc h_ref[NL], h_rep[NL], h_ebf[NL], h_rbf[NL];
        for (int gi = 0; gi < NL; ++gi) {
            auto fill = [&](GdnCommitLayerDesc& d, float* st, float* cv) {
                d.state_all      = st;
                d.conv_state_all = cv;
                d.preconv_save   = d_preconv_save[gi];
                d.ba_save        = d_ba_bank[bank][gi];
                d.conv_w         = d_conv_w[gi];
                d.ssm_a          = d_ssm_a[gi];
                d.dt_bias        = d_dt_bias[gi];
            };
            fill(h_ref[gi], d_state_ref_f32[gi], d_conv_ref_f32[gi]);
            fill(h_rep[gi], d_state_rep_f32[gi], d_conv_rep_f32[gi]);
            fill(h_ebf[gi], d_state_ref_f32[gi], d_conv_eager_bf16[gi]);
            fill(h_rbf[gi], d_state_ref_f32[gi], d_conv_rep_bf16[gi]);
        }
        CUDA_OK(cudaMemcpyAsync(d_descs_ref_f32,    h_ref, sizeof(h_ref), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_descs_rep_f32,    h_rep, sizeof(h_rep), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_descs_eager_bf16, h_ebf, sizeof(h_ebf), cudaMemcpyHostToDevice, stream));
        CUDA_OK(cudaMemcpyAsync(d_descs_rep_bf16,   h_rbf, sizeof(h_rbf), cudaMemcpyHostToDevice, stream));
    }

    void reset_all(int B, cudaStream_t stream) {
        const size_t st_bytes = (size_t)MAX_SLOTS * STATE_ELEMS * sizeof(float);
        const size_t cv_bytes = (size_t)MAX_SLOTS * CONV_ELEMS  * sizeof(float);
        for (int gi = 0; gi < NL; ++gi) {
            CUDA_OK(cudaMemcpyAsync(d_state_ref_f32[gi], d_state_init[gi], st_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_state_rep_f32[gi], d_state_init[gi], st_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_conv_ref_f32[gi],    d_conv_init[gi], cv_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_conv_rep_f32[gi],    d_conv_init[gi], cv_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_conv_eager_bf16[gi], d_conv_init[gi], cv_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_conv_rep_bf16[gi],   d_conv_init[gi], cv_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        update_ba_descs(0, stream);
        const dim3 cvt_grid((unsigned)((STATE_ELEMS / 8 + 255) / 256), NL, B);
        k_gdn_state_f32_to_bf16_all_layers_iq<<<cvt_grid, 256, 0, stream>>>(
            d_descs_ref_f32, d_state_eager_bf16_ptrs, d_slot_ids);
        k_gdn_state_f32_to_bf16_all_layers_iq<<<cvt_grid, 256, 0, stream>>>(
            d_descs_ref_f32, d_state_rep_bf16_ptrs, d_slot_ids);
        CUDA_OK(ring_f32.reset_all(stream));
        CUDA_OK(ring_bf16.reset_all(stream));
    }

    void destroy() {
        for (int gi = 0; gi < NL; ++gi) {
            cudaFree(d_state_init[gi]);
            cudaFree(d_state_ref_f32[gi]);
            cudaFree(d_state_rep_f32[gi]);
            cudaFree(d_state_eager_bf16[gi]);
            cudaFree(d_state_rep_bf16[gi]);
            cudaFree(d_conv_init[gi]);
            cudaFree(d_conv_ref_f32[gi]);
            cudaFree(d_conv_rep_f32[gi]);
            cudaFree(d_conv_eager_bf16[gi]);
            cudaFree(d_conv_rep_bf16[gi]);
            cudaFree(d_preconv_save[gi]);
            cudaFree(d_conv_w[gi]);
            cudaFree(d_ssm_a[gi]);
            cudaFree(d_dt_bias[gi]);
            for (int bk = 0; bk < NUM_INPUT_BANKS; ++bk) {
                cudaFree(d_qkvz_raw[bk][gi]);
                cudaFree(d_ba_bank[bk][gi]);
            }
        }
        cudaFree(d_qkvz_work);
        cudaFree(d_out_ref_f32);
        cudaFree(d_out_rep_f32);
        cudaFree(d_out_eager_bf16);
        cudaFree(d_out_rep_bf16);
        ring_f32.destroy();
        ring_bf16.destroy();
        cudaFree(d_descs_ref_f32);
        cudaFree(d_descs_rep_f32);
        cudaFree(d_descs_eager_bf16);
        cudaFree(d_descs_rep_bf16);
        cudaFree(d_conv_ptrs_ref_f32);
        cudaFree(d_conv_ptrs_rep_f32);
        cudaFree(d_conv_ptrs_eager_bf16);
        cudaFree(d_conv_ptrs_rep_bf16);
        cudaFree(d_preconv_ptrs);
        cudaFree(d_state_eager_bf16_ptrs);
        cudaFree(d_state_rep_bf16_ptrs);
        cudaFree(d_slot_ids);
        cudaFree(d_n_acc);
        cudaFree(d_n_drop);
        cudaFree(d_diffs);
        cudaFree(d_sum_sq_err);
        cudaFree(d_sum_sq_ref);
        cudaFree(d_max_abs);
    }
};

static bool run_parity_for_B(ParityHarness& H, int B, bool use_host_shadow, cudaStream_t stream) {
    std::mt19937 rng(1000 + B * 37);
    std::uniform_int_distribution<int> dist_nacc(1, 8);

    // Permuted slot IDs to catch any slot-indexing bugs
    std::vector<int> h_slots(B);
    for (int b = 0; b < B; ++b) h_slots[b] = (b * 5 + 3) % ParityHarness::MAX_SLOTS;
    CUDA_OK(cudaMemcpyAsync(H.d_slot_ids, h_slots.data(), B * sizeof(int), cudaMemcpyHostToDevice, stream));

    H.reset_all(B, stream);

    std::vector<int> h_ring_len_f32(ParityHarness::MAX_SLOTS, 0);
    std::vector<int> h_ring_len_bf16(ParityHarness::MAX_SLOTS, 0);
    std::vector<int> h_n_acc(B);

    unsigned long long total_f32_out_diffs = 0;
    float max_f32_out_err = 0.0f;
    double bf16_rep_sq_err = 0.0, bf16_rep_sq_ref = 0.0;
    float  bf16_rep_max_err = 0.0f;
    double bf16_eager_sq_err = 0.0, bf16_eager_sq_ref = 0.0;
    float  bf16_eager_max_err = 0.0f;

    int total_flushes = 0;
    int total_appends = 0;
    const size_t qkvz_bytes = (size_t)B * VT_STRIDE * 12288ULL * sizeof(__nv_bfloat16);
    const size_t out_elems  = (size_t)B * VT_STRIDE * 4096ULL;

    for (int step = 0; step < NUM_STEPS; ++step) {
        const int bank = step % NUM_INPUT_BANKS;
        for (int b = 0; b < B; ++b) h_n_acc[b] = dist_nacc(rng);
        CUDA_OK(cudaMemcpyAsync(H.d_n_acc, h_n_acc.data(), B * sizeof(int), cudaMemcpyHostToDevice, stream));
        H.update_ba_descs(bank, stream);

        // Track expected flush/append count
        bool any_fl = false;
        for (int b = 0; b < B; ++b) {
            int sl = h_slots[b];
            if (h_ring_len_f32[sl] + h_n_acc[b] >= RING_L) any_fl = true;
        }
        if (any_fl) total_flushes++; else total_appends++;

        // Verify across all parity layers
        for (int gi = 0; gi < ParityHarness::NL; ++gi) {
            CUDA_OK(cudaMemcpyAsync(H.d_qkvz_work, H.d_qkvz_raw[bank][gi], qkvz_bytes, cudaMemcpyDeviceToDevice, stream));
            k_gdn_conv1d_silu_batch_verify_iq<<<dim3(64, B), 128, 0, stream>>>(
                H.d_qkvz_work, H.d_conv_w[gi], H.d_conv_ref_f32[gi],
                H.d_preconv_save[gi], H.d_slot_ids, VT_STRIDE);

            // 1. Standard eager FP32 verify
            k_gdn_recurrence_batch_verify_iq<<<dim3(32, 16, B), 128, 0, stream>>>(
                H.d_qkvz_work, H.d_ba_bank[bank][gi], H.d_ssm_a[gi], H.d_dt_bias[gi],
                H.d_state_ref_f32[gi], H.d_slot_ids, H.d_out_ref_f32, VT_STRIDE, nullptr, false);

            // 2. ReplaySSM FP32 verify (reads S_ckpt + replays ring_len in regs)
            ReplaySsmVerifyDesc<RING_L> vdesc_f32{
                H.d_qkvz_work, H.d_ba_bank[bank][gi], H.d_ssm_a[gi], H.d_dt_bias[gi],
                H.d_state_rep_f32[gi], H.ring_f32.view(), gi, H.d_slot_ids,
                H.d_out_rep_f32, B, VT_STRIDE, false
            };
            launch_replayssm_verify(vdesc_f32, stream);

            // 3. Standard eager BF16 verify
            k_gdn_recurrence_batch_verify_bf16_iq<<<dim3(32, 16, B), 128, 0, stream>>>(
                H.d_qkvz_work, H.d_ba_bank[bank][gi], H.d_ssm_a[gi], H.d_dt_bias[gi],
                H.d_state_eager_bf16[gi], H.d_slot_ids, H.d_out_eager_bf16, VT_STRIDE, nullptr);

            // 4. ReplaySSM BF16 verify
            ReplaySsmVerifyDesc<RING_L> vdesc_bf16{
                H.d_qkvz_work, H.d_ba_bank[bank][gi], H.d_ssm_a[gi], H.d_dt_bias[gi],
                H.d_state_rep_bf16[gi], H.ring_bf16.view(), gi, H.d_slot_ids,
                H.d_out_rep_bf16, B, VT_STRIDE, true
            };
            launch_replayssm_verify(vdesc_bf16, stream);

            // Compare outputs on GPU
            CUDA_OK(cudaMemsetAsync(H.d_diffs, 0, sizeof(unsigned long long), stream));
            CUDA_OK(cudaMemsetAsync(H.d_sum_sq_err, 0, sizeof(double), stream));
            CUDA_OK(cudaMemsetAsync(H.d_sum_sq_ref, 0, sizeof(double), stream));
            CUDA_OK(cudaMemsetAsync(H.d_max_abs, 0, sizeof(float), stream));
            k_compare_bf16_pair<<<256, 256, 0, stream>>>(
                H.d_out_ref_f32, H.d_out_rep_f32, out_elems,
                H.d_diffs, H.d_sum_sq_err, H.d_sum_sq_ref, H.d_max_abs);
            CUDA_OK(cudaStreamSynchronize(stream));
            unsigned long long step_diffs = 0;
            float step_max = 0.0f;
            CUDA_OK(cudaMemcpy(&step_diffs, H.d_diffs,   sizeof(unsigned long long), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&step_max,   H.d_max_abs, sizeof(float), cudaMemcpyDeviceToHost));
            total_f32_out_diffs += step_diffs;
            if (step_max > max_f32_out_err) max_f32_out_err = step_max;

            // ReplaySSM BF16 vs Eager FP32 ref
            CUDA_OK(cudaMemsetAsync(H.d_diffs, 0, sizeof(unsigned long long), stream));
            CUDA_OK(cudaMemsetAsync(H.d_sum_sq_err, 0, sizeof(double), stream));
            CUDA_OK(cudaMemsetAsync(H.d_sum_sq_ref, 0, sizeof(double), stream));
            CUDA_OK(cudaMemsetAsync(H.d_max_abs, 0, sizeof(float), stream));
            k_compare_bf16_pair<<<256, 256, 0, stream>>>(
                H.d_out_ref_f32, H.d_out_rep_bf16, out_elems,
                H.d_diffs, H.d_sum_sq_err, H.d_sum_sq_ref, H.d_max_abs);
            CUDA_OK(cudaStreamSynchronize(stream));
            double sqe = 0.0, sqr = 0.0;
            float bmax = 0.0f;
            CUDA_OK(cudaMemcpy(&sqe,  H.d_sum_sq_err, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&sqr,  H.d_sum_sq_ref, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&bmax, H.d_max_abs,    sizeof(float),  cudaMemcpyDeviceToHost));
            bf16_rep_sq_err += sqe;
            bf16_rep_sq_ref += sqr;
            if (bmax > bf16_rep_max_err) bf16_rep_max_err = bmax;

            // Eager BF16 vs Eager FP32 ref (baseline BF16 drift)
            CUDA_OK(cudaMemsetAsync(H.d_diffs, 0, sizeof(unsigned long long), stream));
            CUDA_OK(cudaMemsetAsync(H.d_sum_sq_err, 0, sizeof(double), stream));
            CUDA_OK(cudaMemsetAsync(H.d_sum_sq_ref, 0, sizeof(double), stream));
            CUDA_OK(cudaMemsetAsync(H.d_max_abs, 0, sizeof(float), stream));
            k_compare_bf16_pair<<<256, 256, 0, stream>>>(
                H.d_out_ref_f32, H.d_out_eager_bf16, out_elems,
                H.d_diffs, H.d_sum_sq_err, H.d_sum_sq_ref, H.d_max_abs);
            CUDA_OK(cudaStreamSynchronize(stream));
            CUDA_OK(cudaMemcpy(&sqe,  H.d_sum_sq_err, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&sqr,  H.d_sum_sq_ref, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&bmax, H.d_max_abs,    sizeof(float),  cudaMemcpyDeviceToHost));
            bf16_eager_sq_err += sqe;
            bf16_eager_sq_ref += sqr;
            if (bmax > bf16_eager_max_err) bf16_eager_max_err = bmax;
        }

        // Commit all 4 paths for `n_acc[b]` accepted tokens
        // 1. Eager FP32
        GdnBatchCommitDesc ref_cdesc{
            H.d_descs_ref_f32, H.d_conv_ptrs_ref_f32, H.d_preconv_ptrs,
            H.d_slot_ids, H.d_n_acc, B, VT_STRIDE, ParityHarness::NL, nullptr
        };
        launch_gdn_batch_commit_fused(ref_cdesc, stream);

        // 2. ReplaySSM FP32
        ReplaySsmCommitDesc<RING_L> rep_f32_cdesc{
            H.d_descs_rep_f32, nullptr, H.d_conv_ptrs_rep_f32, H.d_preconv_ptrs,
            H.ring_f32.view(), H.d_slot_ids, H.d_n_acc, B, VT_STRIDE, ParityHarness::NL,
            false, true,
            use_host_shadow ? h_slots.data() : nullptr,
            use_host_shadow ? h_n_acc.data() : nullptr,
            use_host_shadow ? h_ring_len_f32.data() : nullptr
        };
        launch_replayssm_commit(rep_f32_cdesc, stream);

        // Keep local tracker synced when testing device-driven path
        if (!use_host_shadow) {
            for (int b = 0; b < B; ++b) {
                int sl = h_slots[b];
                int nxt = h_ring_len_f32[sl] + h_n_acc[b];
                h_ring_len_f32[sl] = (nxt >= RING_L) ? 0 : nxt;
            }
        }

        // 3. Eager BF16
        {
            const dim3 rec_grid(512, ParityHarness::NL, B);
            const dim3 conv_grid(GDN_QKV_DIM / 1024, ParityHarness::NL, B);
            k_gdn_commit_all_layers_batch_bf16_iq<<<rec_grid, 128, 0, stream>>>(
                H.d_descs_eager_bf16, H.d_state_eager_bf16_ptrs, H.d_slot_ids, H.d_n_acc, VT_STRIDE);
            k_gdn_conv_commit_all_layers_batch_iq<<<conv_grid, 256, 0, stream>>>(
                H.d_conv_ptrs_eager_bf16, H.d_preconv_ptrs, H.d_slot_ids, H.d_n_acc, VT_STRIDE);
        }

        // 4. ReplaySSM BF16
        ReplaySsmCommitDesc<RING_L> rep_bf16_cdesc{
            H.d_descs_rep_bf16, H.d_state_rep_bf16_ptrs, H.d_conv_ptrs_rep_bf16, H.d_preconv_ptrs,
            H.ring_bf16.view(), H.d_slot_ids, H.d_n_acc, B, VT_STRIDE, ParityHarness::NL,
            true, true,
            use_host_shadow ? h_slots.data() : nullptr,
            use_host_shadow ? h_n_acc.data() : nullptr,
            use_host_shadow ? h_ring_len_bf16.data() : nullptr
        };
        launch_replayssm_commit(rep_bf16_cdesc, stream);
    }

    // Force-flush remaining ring tokens into S_ckpt and compare final states!
    ReplaySsmCommitDesc<RING_L> flush_f32{
        H.d_descs_rep_f32, nullptr, nullptr, nullptr,
        H.ring_f32.view(), H.d_slot_ids, nullptr, B, VT_STRIDE, ParityHarness::NL,
        false, false, h_slots.data(), nullptr, h_ring_len_f32.data()
    };
    launch_replayssm_force_flush(flush_f32, stream);

    ReplaySsmCommitDesc<RING_L> flush_bf16{
        H.d_descs_rep_bf16, H.d_state_rep_bf16_ptrs, nullptr, nullptr,
        H.ring_bf16.view(), H.d_slot_ids, nullptr, B, VT_STRIDE, ParityHarness::NL,
        true, false,
        use_host_shadow ? h_slots.data() : nullptr,
        nullptr,
        use_host_shadow ? h_ring_len_bf16.data() : nullptr
    };
    launch_replayssm_force_flush(flush_bf16, stream);

    // Final FP32 state comparison
    CUDA_OK(cudaMemsetAsync(H.d_diffs, 0, sizeof(unsigned long long), stream));
    CUDA_OK(cudaMemsetAsync(H.d_max_abs, 0, sizeof(float), stream));
    for (int b = 0; b < B; ++b) {
        size_t off = (size_t)h_slots[b] * STATE_ELEMS;
        for (int gi = 0; gi < ParityHarness::NL; ++gi) {
            k_compare_f32_pair<<<256, 256, 0, stream>>>(
                H.d_state_ref_f32[gi] + off, H.d_state_rep_f32[gi] + off,
                STATE_ELEMS, H.d_diffs, H.d_max_abs);
        }
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    unsigned long long f32_state_bit_diffs = 0;
    float f32_state_max_err = 0.0f;
    CUDA_OK(cudaMemcpy(&f32_state_bit_diffs, H.d_diffs,   sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&f32_state_max_err,   H.d_max_abs, sizeof(float), cudaMemcpyDeviceToHost));

    // Final BF16 state comparison vs FP32 ref (both ReplaySSM BF16 and Eager BF16)
    auto cmp_bf16_state = [&](__nv_bfloat16* const* ptrs, double& rel_l2, float& max_abs) {
        CUDA_OK(cudaMemsetAsync(H.d_sum_sq_err, 0, sizeof(double), stream));
        CUDA_OK(cudaMemsetAsync(H.d_sum_sq_ref, 0, sizeof(double), stream));
        CUDA_OK(cudaMemsetAsync(H.d_max_abs, 0, sizeof(float), stream));
        for (int b = 0; b < B; ++b) {
            size_t off = (size_t)h_slots[b] * STATE_ELEMS;
            for (int gi = 0; gi < ParityHarness::NL; ++gi) {
                k_compare_f32_vs_bf16_state<<<256, 256, 0, stream>>>(
                    H.d_state_ref_f32[gi] + off, ptrs[gi] + off,
                    STATE_ELEMS, H.d_sum_sq_err, H.d_sum_sq_ref, H.d_max_abs);
            }
        }
        CUDA_OK(cudaStreamSynchronize(stream));
        double sqe = 0.0, sqr = 0.0;
        CUDA_OK(cudaMemcpy(&sqe,     H.d_sum_sq_err, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(&sqr,     H.d_sum_sq_ref, sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(&max_abs, H.d_max_abs,    sizeof(float),  cudaMemcpyDeviceToHost));
        rel_l2 = (sqr > 0.0) ? std::sqrt(sqe / sqr) : 0.0;
    };

    double rep_bf16_st_l2 = 0.0, eager_bf16_st_l2 = 0.0;
    float  rep_bf16_st_max = 0.0f, eager_bf16_st_max = 0.0f;
    cmp_bf16_state(H.d_state_rep_bf16,   rep_bf16_st_l2,   rep_bf16_st_max);
    cmp_bf16_state(H.d_state_eager_bf16, eager_bf16_st_l2, eager_bf16_st_max);

    double rep_bf16_out_l2   = (bf16_rep_sq_ref   > 0.0) ? std::sqrt(bf16_rep_sq_err   / bf16_rep_sq_ref)   : 0.0;
    double eager_bf16_out_l2 = (bf16_eager_sq_ref > 0.0) ? std::sqrt(bf16_eager_sq_err / bf16_eager_sq_ref) : 0.0;

    bool pass = (max_f32_out_err < 1e-5f) && (f32_state_max_err < 1e-5f) &&
                (rep_bf16_out_l2 <= eager_bf16_out_l2 * 1.25 + 1e-4) &&
                (rep_bf16_st_l2  <= eager_bf16_st_l2  * 1.25 + 1e-4);

    printf("[%s] Parity B=%2d (%s, 32 steps, %d appends / %d flushes):\n",
           pass ? "PASS" : "FAIL", B, use_host_shadow ? "host-shadow" : "device-only",
           total_appends, total_flushes);
    printf("       FP32  out_max_abs=%.3e (diffs=%llu), final_state_max_abs=%.3e (bit_diffs=%llu)\n",
           max_f32_out_err, total_f32_out_diffs, f32_state_max_err, f32_state_bit_diffs);
    printf("       BF16  ReplaySSM vs FP32: out_relL2=%.5f (max=%.3e), state_relL2=%.5f (max=%.3e)\n",
           rep_bf16_out_l2, bf16_rep_max_err, rep_bf16_st_l2, rep_bf16_st_max);
    printf("       BF16  EagerRef  vs FP32: out_relL2=%.5f (max=%.3e), state_relL2=%.5f (max=%.3e)\n",
           eager_bf16_out_l2, bf16_eager_max_err, eager_bf16_st_l2, eager_bf16_st_max);
    return pass;
}

static bool test_o1_rollback(ParityHarness& H, cudaStream_t stream) {
    // Verify O(1) rollback decrements d_ring_len cleanly without corrupting state
    int h_slots[2] = {2, 7};
    int h_init_len[ParityHarness::MAX_SLOTS]{};
    h_init_len[2] = 9;
    h_init_len[7] = 3;
    int h_drop[2] = {4, 5}; // slot 2 -> 5, slot 7 -> clamped to 0

    CUDA_OK(cudaMemcpyAsync(H.d_slot_ids, h_slots, 2 * sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(H.d_n_drop,   h_drop,  2 * sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(H.ring_f32.d_ring_len, h_init_len,
                            ParityHarness::MAX_SLOTS * sizeof(int), cudaMemcpyHostToDevice, stream));

    k_gdn_replayssm_rollback_iq<<<1, 32, 0, stream>>>(
        H.ring_f32.d_ring_len, H.d_slot_ids, H.d_n_drop, 2);
    CUDA_OK(cudaStreamSynchronize(stream));

    int h_after[ParityHarness::MAX_SLOTS]{};
    CUDA_OK(cudaMemcpy(h_after, H.ring_f32.d_ring_len,
                       ParityHarness::MAX_SLOTS * sizeof(int), cudaMemcpyDeviceToHost));
    bool ok = (h_after[2] == 5 && h_after[7] == 0);
    printf("[%s] O(1) Rollback check: slot[2]=%d (exp 5), slot[7]=%d (exp 0)\n",
           ok ? "PASS" : "FAIL", h_after[2], h_after[7]);
    return ok;
}

// ============================================================================
// Phase 2: All-30-Layer Amortized Latency Benchmark on GB10 (B = 1, 8, 16)
// ============================================================================
static void run_30layer_bench_for_B(int B, cudaStream_t stream) {
    const int NL = FULL_GDN_LAYERS;
    const size_t st_elems   = (size_t)B * STATE_ELEMS;
    const size_t cv_elems   = (size_t)B * CONV_ELEMS;
    const size_t pre_elems  = (size_t)B * VT_STRIDE * GDN_QKV_DIM;
    const size_t ba_elems   = (size_t)B * VT_STRIDE * 64ULL;
    const size_t qkvz_elems = (size_t)B * VT_STRIDE * 12288ULL;
    const size_t out_elems  = (size_t)B * VT_STRIDE * 4096ULL;

    __nv_bfloat16* d_state_bf16[NL]{};
    float*         d_conv[NL]{};
    __nv_bfloat16* d_preconv[NL]{};
    float*         d_ba[NL]{};
    float*         d_conv_w[NL]{};
    float*         d_ssm_a[NL]{};
    float*         d_dt_bias[NL]{};

    GdnCommitLayerDesc h_descs[NL];
    for (int gi = 0; gi < NL; ++gi) {
        CUDA_OK(cudaMalloc(&d_state_bf16[gi], st_elems * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_conv[gi],       cv_elems * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_preconv[gi],    pre_elems * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_ba[gi],         ba_elems * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_conv_w[gi],     (size_t)GDN_QKV_DIM * 4 * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_ssm_a[gi],      32 * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_dt_bias[gi],    32 * sizeof(float)));

        CUDA_OK(cudaMemset(d_state_bf16[gi], 0, st_elems * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMemset(d_conv[gi],       0, cv_elems * sizeof(float)));
        CUDA_OK(cudaMemset(d_preconv[gi],    0, pre_elems * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMemset(d_ba[gi],         0, ba_elems * sizeof(float)));
        CUDA_OK(cudaMemset(d_conv_w[gi],     0, (size_t)GDN_QKV_DIM * 4 * sizeof(float)));
        CUDA_OK(cudaMemset(d_ssm_a[gi],      0, 32 * sizeof(float)));
        CUDA_OK(cudaMemset(d_dt_bias[gi],    0, 32 * sizeof(float)));

        h_descs[gi].state_all      = nullptr;
        h_descs[gi].conv_state_all = d_conv[gi];
        h_descs[gi].preconv_save   = d_preconv[gi];
        h_descs[gi].ba_save        = d_ba[gi];
        h_descs[gi].conv_w         = d_conv_w[gi];
        h_descs[gi].ssm_a          = d_ssm_a[gi];
        h_descs[gi].dt_bias        = d_dt_bias[gi];
    }

    GdnCommitLayerDesc* d_descs = nullptr;
    __nv_bfloat16** d_state_bf16_ptrs = nullptr;
    float**         d_conv_ptrs = nullptr;
    __nv_bfloat16** d_preconv_ptrs = nullptr;
    __nv_bfloat16*  d_qkvz = nullptr;
    __nv_bfloat16*  d_out  = nullptr;
    int*            d_slot_ids = nullptr;
    int*            d_n_acc_steps = nullptr; // [NUM_STEPS * B]

    CUDA_OK(cudaMalloc(&d_descs,           NL * sizeof(GdnCommitLayerDesc)));
    CUDA_OK(cudaMalloc(&d_state_bf16_ptrs, NL * sizeof(__nv_bfloat16*)));
    CUDA_OK(cudaMalloc(&d_conv_ptrs,       NL * sizeof(float*)));
    CUDA_OK(cudaMalloc(&d_preconv_ptrs,    NL * sizeof(__nv_bfloat16*)));
    CUDA_OK(cudaMalloc(&d_qkvz,            qkvz_elems * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_out,             out_elems * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_slot_ids,        B * sizeof(int)));
    CUDA_OK(cudaMalloc(&d_n_acc_steps,     NUM_STEPS * B * sizeof(int)));
    CUDA_OK(cudaMemset(d_qkvz, 0, qkvz_elems * sizeof(__nv_bfloat16)));

    CUDA_OK(cudaMemcpy(d_descs,           h_descs,      NL * sizeof(GdnCommitLayerDesc), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_state_bf16_ptrs, d_state_bf16, NL * sizeof(__nv_bfloat16*),     cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_conv_ptrs,       d_conv,       NL * sizeof(float*),             cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_preconv_ptrs,    d_preconv,    NL * sizeof(__nv_bfloat16*),     cudaMemcpyHostToDevice));

    std::vector<int> h_slots(B);
    for (int b = 0; b < B; ++b) h_slots[b] = b;
    CUDA_OK(cudaMemcpy(d_slot_ids, h_slots.data(), B * sizeof(int), cudaMemcpyHostToDevice));

    // Realistic DFlash2 acceptance distribution (mean ~3.5 tok/step, uneven in [1..8])
    std::mt19937 rng(4242 + B);
    std::discrete_distribution<int> dist_acc({0, 18, 22, 20, 16, 10, 7, 4, 3}); // 1..8, mean ~3.4
    std::vector<int> h_n_acc_all(NUM_STEPS * B);
    double sum_acc = 0.0;
    for (int i = 0; i < NUM_STEPS * B; ++i) {
        h_n_acc_all[i] = dist_acc(rng);
        sum_acc += h_n_acc_all[i];
    }
    double avg_n_acc = sum_acc / (double)(NUM_STEPS * B);
    CUDA_OK(cudaMemcpy(d_n_acc_steps, h_n_acc_all.data(), NUM_STEPS * B * sizeof(int), cudaMemcpyHostToDevice));

    ReplaySsmRingState<RING_L> ring;
    CUDA_OK(ring.allocate(B, NL));

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));

    const dim3 rec_grid(512, NL, B);
    const dim3 conv_grid(GDN_QKV_DIM / 1024, NL, B);

    // 1. Baseline: Current 2-launch BF16 commit over 32 consecutive steps
    for (int w = 0; w < 2; ++w) {
        k_gdn_commit_all_layers_batch_bf16_iq<<<rec_grid, 128, 0, stream>>>(
            d_descs, d_state_bf16_ptrs, d_slot_ids, d_n_acc_steps, VT_STRIDE);
        k_gdn_conv_commit_all_layers_batch_iq<<<conv_grid, 256, 0, stream>>>(
            d_conv_ptrs, d_preconv_ptrs, d_slot_ids, d_n_acc_steps, VT_STRIDE);
    }
    CUDA_OK(cudaEventRecord(ev0, stream));
    for (int s = 0; s < NUM_STEPS; ++s) {
        const int* d_na = d_n_acc_steps + s * B;
        k_gdn_commit_all_layers_batch_bf16_iq<<<rec_grid, 128, 0, stream>>>(
            d_descs, d_state_bf16_ptrs, d_slot_ids, d_na, VT_STRIDE);
        k_gdn_conv_commit_all_layers_batch_iq<<<conv_grid, 256, 0, stream>>>(
            d_conv_ptrs, d_preconv_ptrs, d_slot_ids, d_na, VT_STRIDE);
    }
    CUDA_OK(cudaEventRecord(ev1, stream));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms_bf16_32 = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_bf16_32, ev0, ev1));
    float ms_bf16_step = ms_bf16_32 / NUM_STEPS;

    // 2. ReplaySSM BF16 commit (L=16, host-shadow fast path) over same 32 steps
    std::vector<int> h_rlen(B, 0);
    CUDA_OK(ring.reset_all(stream));
    // Warmup 1 non-flush + 1 flush
    {
        ReplaySsmCommitDesc<RING_L> cd{
            d_descs, d_state_bf16_ptrs, d_conv_ptrs, d_preconv_ptrs,
            ring.view(), d_slot_ids, d_n_acc_steps, B, VT_STRIDE, NL, true, true,
            h_slots.data(), h_n_acc_all.data(), h_rlen.data()
        };
        launch_replayssm_commit(cd, stream);
        launch_replayssm_force_flush(cd, stream);
    }
    std::fill(h_rlen.begin(), h_rlen.end(), 0);
    CUDA_OK(ring.reset_all(stream));
    CUDA_OK(cudaStreamSynchronize(stream));

    int n_flush_launches = 0;
    CUDA_OK(cudaEventRecord(ev0, stream));
    for (int s = 0; s < NUM_STEPS; ++s) {
        const int* d_na = d_n_acc_steps + s * B;
        const int* h_na = h_n_acc_all.data() + s * B;
        bool will_flush = false;
        for (int b = 0; b < B; ++b) {
            if (h_rlen[b] + h_na[b] >= RING_L) will_flush = true;
        }
        if (will_flush) n_flush_launches++;
        ReplaySsmCommitDesc<RING_L> cd{
            d_descs, d_state_bf16_ptrs, d_conv_ptrs, d_preconv_ptrs,
            ring.view(), d_slot_ids, d_na, B, VT_STRIDE, NL, true, true,
            h_slots.data(), h_na, h_rlen.data()
        };
        launch_replayssm_commit(cd, stream);
    }
    CUDA_OK(cudaEventRecord(ev1, stream));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms_rep_32 = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_rep_32, ev0, ev1));
    float ms_rep_step = ms_rep_32 / NUM_STEPS;

    // 3. Measure pure non-flush append step (ring_len = 0, n_acc <= 4)
    std::vector<int> h_rlen_zero(B, 0);
    std::vector<int> h_na_small(B, 3);
    int* d_na_small = nullptr;
    CUDA_OK(cudaMalloc(&d_na_small, B * sizeof(int)));
    CUDA_OK(cudaMemcpy(d_na_small, h_na_small.data(), B * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_OK(ring.reset_all(stream));
    CUDA_OK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 10; ++it) {
        std::fill(h_rlen_zero.begin(), h_rlen_zero.end(), 0);
        CUDA_OK(ring.reset_all(stream));
        ReplaySsmCommitDesc<RING_L> cd{
            d_descs, d_state_bf16_ptrs, d_conv_ptrs, d_preconv_ptrs,
            ring.view(), d_slot_ids, d_na_small, B, VT_STRIDE, NL, true, true,
            h_slots.data(), h_na_small.data(), h_rlen_zero.data()
        };
        launch_replayssm_commit(cd, stream);
    }
    CUDA_OK(cudaEventRecord(ev1, stream));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms_append_10 = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_append_10, ev0, ev1));
    float ms_append_only = ms_append_10 / 10.0f;

    // 4. Measure 30-layer verify latency: Eager BF16 vs ReplaySSM BF16 (at avg ring_len = 7)
    std::vector<int> h_rlen_mid(B, 7);
    CUDA_OK(cudaMemcpy(ring.d_ring_len, h_rlen_mid.data(), B * sizeof(int), cudaMemcpyHostToDevice));

    // Warmup
    for (int gi = 0; gi < NL; ++gi) {
        k_gdn_recurrence_batch_verify_bf16_iq<<<dim3(32, 16, B), 128, 0, stream>>>(
            d_qkvz, d_ba[gi], d_ssm_a[gi], d_dt_bias[gi],
            d_state_bf16[gi], d_slot_ids, d_out, VT_STRIDE, nullptr);
    }
    CUDA_OK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 5; ++it) {
        for (int gi = 0; gi < NL; ++gi) {
            k_gdn_recurrence_batch_verify_bf16_iq<<<dim3(32, 16, B), 128, 0, stream>>>(
                d_qkvz, d_ba[gi], d_ssm_a[gi], d_dt_bias[gi],
                d_state_bf16[gi], d_slot_ids, d_out, VT_STRIDE, nullptr);
        }
    }
    CUDA_OK(cudaEventRecord(ev1, stream));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms_ver_eager_5 = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_ver_eager_5, ev0, ev1));
    float ms_ver_eager = ms_ver_eager_5 / 5.0f;

    CUDA_OK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 5; ++it) {
        for (int gi = 0; gi < NL; ++gi) {
            ReplaySsmVerifyDesc<RING_L> vd{
                d_qkvz, d_ba[gi], d_ssm_a[gi], d_dt_bias[gi],
                d_state_bf16[gi], ring.view(), gi, d_slot_ids, d_out, B, VT_STRIDE, true
            };
            launch_replayssm_verify(vd, stream);
        }
    }
    CUDA_OK(cudaEventRecord(ev1, stream));
    CUDA_OK(cudaEventSynchronize(ev1));
    float ms_ver_rep_5 = 0.0f;
    CUDA_OK(cudaEventElapsedTime(&ms_ver_rep_5, ev0, ev1));
    float ms_ver_rep = ms_ver_rep_5 / 5.0f;

    float commit_speedup = ms_bf16_step / ms_rep_step;
    float e2e_eager      = ms_ver_eager + ms_bf16_step;
    float e2e_rep        = ms_ver_rep   + ms_rep_step;
    float e2e_speedup    = e2e_eager / e2e_rep;

    printf("[BENCH] 30L B=%2d (avg_n_acc=%.2f, flushes=%d/%d steps):\n",
           B, avg_n_acc, n_flush_launches, NUM_STEPS);
    printf("        Commit: 2-launch BF16 = %.3f ms/step | ReplaySSM(L=16) = %.3f ms/step (%.2fx) | non-flush append = %.3f ms\n",
           ms_bf16_step, ms_rep_step, commit_speedup, ms_append_only);
    printf("        Verify: Eager BF16    = %.3f ms/step | ReplaySSM(r=7)  = %.3f ms/step (+%.3f ms)\n",
           ms_ver_eager, ms_ver_rep, ms_ver_rep - ms_ver_eager);
    printf("        Net GDN (Verify+Commit): Eager = %.3f ms | ReplaySSM = %.3f ms (%.2fx)\n",
           e2e_eager, e2e_rep, e2e_speedup);

    // Cleanup
    cudaFree(d_na_small);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    ring.destroy();
    for (int gi = 0; gi < NL; ++gi) {
        cudaFree(d_state_bf16[gi]);
        cudaFree(d_conv[gi]);
        cudaFree(d_preconv[gi]);
        cudaFree(d_ba[gi]);
        cudaFree(d_conv_w[gi]);
        cudaFree(d_ssm_a[gi]);
        cudaFree(d_dt_bias[gi]);
    }
    cudaFree(d_descs);
    cudaFree(d_state_bf16_ptrs);
    cudaFree(d_conv_ptrs);
    cudaFree(d_preconv_ptrs);
    cudaFree(d_qkvz);
    cudaFree(d_out);
    cudaFree(d_slot_ids);
    cudaFree(d_n_acc_steps);
}

static bool ring_ledger_check(void* ctx, size_t bytes, const char* tag, char* err, size_t err_cap) {
    return static_cast<bw_contract::AllocationLedger*>(ctx)->check_before_alloc(bytes, true, tag, err, err_cap);
}
static void ring_ledger_record(void* ctx, void* ptr, size_t bytes, const char* tag) {
    static_cast<bw_contract::AllocationLedger*>(ctx)->record_alloc(ptr, bytes, true, tag);
}
static void ring_ledger_release(void* ctx, void* ptr) {
    static_cast<bw_contract::AllocationLedger*>(ctx)->record_free(ptr, true);
}

static void test_replayssm_ring_ledger() {
    bw_contract::AllocationLedger ledger;
    ledger.configure_caps(64, 64, false);
    const size_t charge = ReplaySsmRingState<RING_L>::total_bytes(2, 1);
    ReplaySsmLedgerSink sink{&ledger, ring_ledger_check, ring_ledger_record, ring_ledger_release};
    ReplaySsmRingState<RING_L> ring;

    // Cap one byte short: the lazy allocation is rejected before any cudaMalloc.
    ledger.vram_cap_bytes = charge - 1;
    assert(ring.allocate(2, 1, sink) != cudaSuccess);
    assert(ledger.vram_bytes == 0 && ledger.active.empty());
    assert(ring.d_ring_k == nullptr && ring.d_ring_len == nullptr);

    // Exact cap: only the successful allocation is charged, destroy releases it.
    ledger.vram_cap_bytes = charge;
    CUDA_OK(ring.allocate(2, 1, sink));
    assert(ledger.vram_bytes == charge);
    assert(ledger.active.size() == 1);
    ring.destroy();
    assert(ledger.vram_bytes == 0 && ledger.active.empty());
}

int main(int argc, char** argv) {
    const bool ledger_only = argc > 1 && std::strcmp(argv[1], "--ledger-only") == 0;
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    if (ledger_only) {
        test_replayssm_ring_ledger();
        printf("JOINT ADMISSION & RING LEDGER REGRESSION PASSED!\n");
        return 0;
    }
    printf("GPU: %s (SM %d.%d), ReplaySSM L=%d, ring_step_30L=%.2f MiB/slot\n",
           prop.name, prop.major, prop.minor, RING_L,
           (double)ReplaySsmRingState<RING_L>::bytes_per_step_all_layers(FULL_GDN_LAYERS) / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    bool all_ok = true;
    {
        ParityHarness H;
        H.init();
        all_ok &= run_parity_for_B(H, 1,  true,  stream);
        all_ok &= run_parity_for_B(H, 8,  true,  stream);
        all_ok &= run_parity_for_B(H, 16, true,  stream);
        all_ok &= run_parity_for_B(H, 8,  false, stream); // device-only path
        all_ok &= test_o1_rollback(H, stream);
        H.destroy();
    }

    printf("\n--- 30-Layer Amortized GB10 Benchmark (32 consecutive speculative steps) ---\n");
    run_30layer_bench_for_B(1,  stream);
    run_30layer_bench_for_B(8,  stream);
    run_30layer_bench_for_B(16, stream);

    CUDA_OK(cudaStreamDestroy(stream));
    printf("\nOVERALL: %s\n", all_ok ? "ALL PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}
