// Standalone CUDA parity & benchmark test for Fused All-30-Layer Batched GDN Commit.
// Compiles with:
//   nvcc -O3 -std=c++17 -arch=sm_121a tests/test_gdn_batch_commit.cu -o /tmp/test_gdn_batch_commit
//
// Verifies:
//   1. 100% bit-exact (0 bit diffs, 0 ULP) parity between the 60-launch reference loop
//      (30x k_gdn_conv1d_silu_batch_commit_iq + 30x k_gdn_recurrence_batch_verify_iq)
//      and the 2-launch fused path (launch_gdn_batch_commit_fused) across ALL 30 GDN
//      layers for B = 1, 8, 10, 16 with uneven n_acc[b] in [1..8] and permuted slot IDs
//      (plus an edge case with n_acc[b] = 0 and untouched inactive slots).
//   2. Opt-in ZAKO_GDN_STATE_BF16 dual-precision path accuracy + bandwidth benchmark.
//   3. End-to-end GPU latency & effective GB/s comparison on GB10.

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

#include "../engines/zako/csrc/core/kernels_iq_sm86.cuh"
#include "../engines/zako/csrc/core/kernels_iq_gdn_batch_commit.cuh"

#define CUDA_OK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

using namespace q4iq;

static constexpr int GDN_LAYERS = 30;
static constexpr int MAX_SLOTS  = 16;
static constexpr int VT_STRIDE  = 8;
static constexpr size_t STATE_ELEMS_PER_SLOT = 32ULL * 128ULL * 128ULL; // 524,288
static constexpr size_t CONV_ELEMS_PER_SLOT  = 3ULL * GDN_QKV_DIM;      // 24,576

// GPU bitwise diff counter to avoid copying 960 MiB back to host per test case.
__global__ void k_count_bit_diffs_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    size_t n,
    unsigned long long* __restrict__ out_diffs,
    float* __restrict__ out_max_abs
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long local_diffs = 0;
    float local_max = 0.0f;
    for (size_t i = idx; i < n; i += stride) {
        uint32_t ua, ub;
        memcpy(&ua, &a[i], sizeof(uint32_t));
        memcpy(&ub, &b[i], sizeof(uint32_t));
        if (ua != ub) {
            local_diffs++;
            float d = fabsf(a[i] - b[i]);
            if (d > local_max) local_max = d;
        }
    }
    if (local_diffs > 0) {
        atomicAdd(out_diffs, local_diffs);
        // atomicMax on non-negative float via uint32 bit-order
        uint32_t umax;
        memcpy(&umax, &local_max, sizeof(uint32_t));
        atomicMax(reinterpret_cast<unsigned int*>(out_max_abs), umax);
    }
}

__global__ void k_compare_f32_vs_bf16(
    const float* __restrict__ ref_f32,
    const __nv_bfloat16* __restrict__ got_bf16,
    size_t n,
    double* __restrict__ out_sum_sq_err,
    double* __restrict__ out_sum_sq_ref,
    float* __restrict__ out_max_abs
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    double err2 = 0.0, ref2 = 0.0;
    float local_max = 0.0f;
    for (size_t i = idx; i < n; i += stride) {
        float r = ref_f32[i];
        float g = __bfloat162float(got_bf16[i]);
        float d = fabsf(r - g);
        if (d > local_max) local_max = d;
        err2 += (double)d * (double)d;
        ref2 += (double)r * (double)r;
    }
    if (err2 > 0.0) atomicAdd(out_sum_sq_err, err2);
    if (ref2 > 0.0) atomicAdd(out_sum_sq_ref, ref2);
    if (local_max > 0.0f) {
        uint32_t umax;
        memcpy(&umax, &local_max, sizeof(uint32_t));
        atomicMax(reinterpret_cast<unsigned int*>(out_max_abs), umax);
    }
}

struct TestBuffers {
    // Per-layer device allocations
    float*         d_state_init[GDN_LAYERS]{};
    float*         d_state_ref[GDN_LAYERS]{};
    float*         d_state_fused[GDN_LAYERS]{};
    __nv_bfloat16* d_state_bf16[GDN_LAYERS]{};

    float*         d_conv_init[GDN_LAYERS]{};
    float*         d_conv_ref[GDN_LAYERS]{};
    float*         d_conv_fused[GDN_LAYERS]{};

    __nv_bfloat16* d_preconv[GDN_LAYERS]{};
    float*         d_ba_save[GDN_LAYERS]{};
    float*         d_conv_w[GDN_LAYERS]{};
    float*         d_ssm_a[GDN_LAYERS]{};
    float*         d_dt_bias[GDN_LAYERS]{};

    // Shared scratch (only needed by 60-launch reference!)
    __nv_bfloat16* d_qkvz_ref = nullptr;

    // Device descriptor tables for fused path
    GdnCommitLayerDesc* d_descs = nullptr;
    float**             d_conv_ptrs = nullptr;
    __nv_bfloat16**     d_preconv_ptrs = nullptr;
    __nv_bfloat16**     d_state_bf16_ptrs = nullptr;

    // Batch metadata
    int* d_slot_ids = nullptr;
    int* d_n_acc    = nullptr;

    // Diff accumulators
    unsigned long long* d_diffs = nullptr;
    float*              d_max_abs = nullptr;
    double*             d_sum_sq_err = nullptr;
    double*             d_sum_sq_ref = nullptr;

    void init() {
        std::mt19937 rng(20261216);
        std::uniform_real_distribution<float> dist_small(-0.25f, 0.25f);
        std::uniform_real_distribution<float> dist_w(-0.5f, 0.5f);
        std::uniform_real_distribution<float> dist_a(-1.5f, -0.05f);
        std::uniform_real_distribution<float> dist_ba(-2.0f, 2.0f);

        const size_t state_elems = (size_t)MAX_SLOTS * STATE_ELEMS_PER_SLOT;
        const size_t conv_elems  = (size_t)MAX_SLOTS * CONV_ELEMS_PER_SLOT;
        const size_t pre_elems   = (size_t)MAX_SLOTS * VT_STRIDE * GDN_QKV_DIM;
        const size_t ba_elems    = (size_t)MAX_SLOTS * VT_STRIDE * 64;

        // Reusable host staging buffers
        std::vector<float> h_state(state_elems);
        std::vector<float> h_conv(conv_elems);
        std::vector<__nv_bfloat16> h_pre(pre_elems);
        std::vector<float> h_ba(ba_elems);
        std::vector<float> h_conv_w((size_t)GDN_QKV_DIM * 4);
        std::vector<float> h_ssm_a(32);
        std::vector<float> h_dt_bias(32);

        // Fill deterministic base pattern and vary per layer cheaply
        for (size_t i = 0; i < state_elems; ++i) h_state[i] = dist_small(rng);
        for (size_t i = 0; i < conv_elems; ++i)  h_conv[i]  = dist_small(rng);
        for (size_t i = 0; i < pre_elems; ++i)   h_pre[i]   = __float2bfloat16(dist_w(rng));

        GdnCommitLayerDesc h_descs[GDN_LAYERS];

        for (int gi = 0; gi < GDN_LAYERS; ++gi) {
            CUDA_OK(cudaMalloc(&d_state_init[gi],  state_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_state_ref[gi],   state_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_state_fused[gi], state_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_state_bf16[gi],  state_elems * sizeof(__nv_bfloat16)));

            CUDA_OK(cudaMalloc(&d_conv_init[gi],   conv_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_conv_ref[gi],    conv_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_conv_fused[gi],  conv_elems * sizeof(float)));

            CUDA_OK(cudaMalloc(&d_preconv[gi],     pre_elems * sizeof(__nv_bfloat16)));
            CUDA_OK(cudaMalloc(&d_ba_save[gi],     ba_elems * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_conv_w[gi],      (size_t)GDN_QKV_DIM * 4 * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_ssm_a[gi],       32 * sizeof(float)));
            CUDA_OK(cudaMalloc(&d_dt_bias[gi],     32 * sizeof(float)));

            // Perturb a few entries per layer so all 30 layers are distinct
            float layer_bias = 0.01f * (float)(gi - 15);
            for (size_t i = 0; i < ba_elems; ++i) h_ba[i] = dist_ba(rng);
            for (size_t i = 0; i < (size_t)GDN_QKV_DIM * 4; ++i) h_conv_w[i] = dist_w(rng);
            for (int h = 0; h < 32; ++h) {
                h_ssm_a[h]   = dist_a(rng);
                h_dt_bias[h] = dist_w(rng) + layer_bias;
            }
            if (gi > 0) {
                // Cheap layer-distinct tweak to initial state/conv/preconv
                for (size_t i = gi; i < state_elems; i += 97) h_state[i] = -h_state[i] + layer_bias;
                for (size_t i = gi; i < conv_elems;  i += 31) h_conv[i]  = -h_conv[i] + layer_bias;
                for (size_t i = gi; i < pre_elems;   i += 53) h_pre[i]   = __float2bfloat16(dist_w(rng));
            }

            CUDA_OK(cudaMemcpy(d_state_init[gi], h_state.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_conv_init[gi],  h_conv.data(),  conv_elems  * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_preconv[gi],    h_pre.data(),   pre_elems   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_ba_save[gi],    h_ba.data(),    ba_elems    * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_conv_w[gi],     h_conv_w.data(), (size_t)GDN_QKV_DIM * 4 * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_ssm_a[gi],      h_ssm_a.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_dt_bias[gi],    h_dt_bias.data(), 32 * sizeof(float), cudaMemcpyHostToDevice));

            h_descs[gi].state_all      = d_state_fused[gi];
            h_descs[gi].conv_state_all = d_conv_fused[gi];
            h_descs[gi].preconv_save   = d_preconv[gi];
            h_descs[gi].ba_save        = d_ba_save[gi];
            h_descs[gi].conv_w         = d_conv_w[gi];
            h_descs[gi].ssm_a          = d_ssm_a[gi];
            h_descs[gi].dt_bias        = d_dt_bias[gi];
        }

        CUDA_OK(cudaMalloc(&d_qkvz_ref, (size_t)MAX_SLOTS * VT_STRIDE * 12288 * sizeof(__nv_bfloat16)));
        CUDA_OK(cudaMalloc(&d_descs, GDN_LAYERS * sizeof(GdnCommitLayerDesc)));
        CUDA_OK(cudaMemcpy(d_descs, h_descs, GDN_LAYERS * sizeof(GdnCommitLayerDesc), cudaMemcpyHostToDevice));

        CUDA_OK(cudaMalloc(&d_conv_ptrs, GDN_LAYERS * sizeof(float*)));
        CUDA_OK(cudaMemcpy(d_conv_ptrs, d_conv_fused, GDN_LAYERS * sizeof(float*), cudaMemcpyHostToDevice));

        CUDA_OK(cudaMalloc(&d_preconv_ptrs, GDN_LAYERS * sizeof(__nv_bfloat16*)));
        CUDA_OK(cudaMemcpy(d_preconv_ptrs, d_preconv, GDN_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));

        CUDA_OK(cudaMalloc(&d_state_bf16_ptrs, GDN_LAYERS * sizeof(__nv_bfloat16*)));
        CUDA_OK(cudaMemcpy(d_state_bf16_ptrs, d_state_bf16, GDN_LAYERS * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));

        CUDA_OK(cudaMalloc(&d_slot_ids, MAX_SLOTS * sizeof(int)));
        CUDA_OK(cudaMalloc(&d_n_acc,    MAX_SLOTS * sizeof(int)));

        CUDA_OK(cudaMalloc(&d_diffs,      sizeof(unsigned long long)));
        CUDA_OK(cudaMalloc(&d_max_abs,    sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sum_sq_err, sizeof(double)));
        CUDA_OK(cudaMalloc(&d_sum_sq_ref, sizeof(double)));
    }

    void reset_states(cudaStream_t stream) {
        const size_t state_bytes = (size_t)MAX_SLOTS * STATE_ELEMS_PER_SLOT * sizeof(float);
        const size_t conv_bytes  = (size_t)MAX_SLOTS * CONV_ELEMS_PER_SLOT  * sizeof(float);
        for (int gi = 0; gi < GDN_LAYERS; ++gi) {
            CUDA_OK(cudaMemcpyAsync(d_state_ref[gi],   d_state_init[gi], state_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_state_fused[gi], d_state_init[gi], state_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_conv_ref[gi],    d_conv_init[gi],  conv_bytes,  cudaMemcpyDeviceToDevice, stream));
            CUDA_OK(cudaMemcpyAsync(d_conv_fused[gi],  d_conv_init[gi],  conv_bytes,  cudaMemcpyDeviceToDevice, stream));
        }
    }

    void run_ref_60_launches(int B_slots, int vt, cudaStream_t stream) {
        for (int gi = 0; gi < GDN_LAYERS; ++gi) {
            k_gdn_conv1d_silu_batch_commit_iq<<<dim3(64, B_slots), 128, 0, stream>>>(
                d_preconv[gi], d_qkvz_ref, d_conv_w[gi],
                d_conv_ref[gi], d_slot_ids, d_n_acc, vt);
            k_gdn_recurrence_batch_verify_iq<<<dim3(32, 16, B_slots), 128, 0, stream>>>(
                d_qkvz_ref, d_ba_save[gi], d_ssm_a[gi], d_dt_bias[gi],
                d_state_ref[gi], d_slot_ids, nullptr, vt, d_n_acc, true);
        }
    }

    void run_fused_fp32(int B_slots, int vt, cudaStream_t stream) {
        GdnBatchCommitDesc desc{
            d_descs, d_conv_ptrs, d_preconv_ptrs,
            d_slot_ids, d_n_acc, B_slots, vt, GDN_LAYERS, nullptr
        };
        launch_gdn_batch_commit_fused(desc, stream);
    }

    void run_fused_bf16(int B_slots, int vt, cudaStream_t stream) {
        const dim3 rec_grid(512, GDN_LAYERS, B_slots);
        const dim3 conv_grid(GDN_QKV_DIM / 1024, GDN_LAYERS, B_slots);
        k_gdn_commit_all_layers_batch_bf16_iq<<<rec_grid, 128, 0, stream>>>(
            d_descs, d_state_bf16_ptrs, d_slot_ids, d_n_acc, vt);
        k_gdn_conv_commit_all_layers_batch_iq<<<conv_grid, 256, 0, stream>>>(
            d_conv_ptrs, d_preconv_ptrs, d_slot_ids, d_n_acc, vt);
    }

    void free_all() {
        for (int gi = 0; gi < GDN_LAYERS; ++gi) {
            cudaFree(d_state_init[gi]);
            cudaFree(d_state_ref[gi]);
            cudaFree(d_state_fused[gi]);
            cudaFree(d_state_bf16[gi]);
            cudaFree(d_conv_init[gi]);
            cudaFree(d_conv_ref[gi]);
            cudaFree(d_conv_fused[gi]);
            cudaFree(d_preconv[gi]);
            cudaFree(d_ba_save[gi]);
            cudaFree(d_conv_w[gi]);
            cudaFree(d_ssm_a[gi]);
            cudaFree(d_dt_bias[gi]);
        }
        cudaFree(d_qkvz_ref);
        cudaFree(d_descs);
        cudaFree(d_conv_ptrs);
        cudaFree(d_preconv_ptrs);
        cudaFree(d_state_bf16_ptrs);
        cudaFree(d_slot_ids);
        cudaFree(d_n_acc);
        cudaFree(d_diffs);
        cudaFree(d_max_abs);
        cudaFree(d_sum_sq_err);
        cudaFree(d_sum_sq_ref);
    }
};

static bool verify_case(
    TestBuffers& buf,
    const char* label,
    const std::vector<int>& h_slots,
    const std::vector<int>& h_n_acc,
    cudaStream_t stream,
    bool do_bench
) {
    const int B = (int)h_slots.size();
    CUDA_OK(cudaMemcpyAsync(buf.d_slot_ids, h_slots.data(), B * sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_OK(cudaMemcpyAsync(buf.d_n_acc,    h_n_acc.data(), B * sizeof(int), cudaMemcpyHostToDevice, stream));

    buf.reset_states(stream);
    buf.run_ref_60_launches(B, VT_STRIDE, stream);
    buf.run_fused_fp32(B, VT_STRIDE, stream);
    CUDA_OK(cudaStreamSynchronize(stream));

    // Bit-exact check across ALL 30 layers x ALL 16 slots (both active and untouched!)
    unsigned long long state_diffs = 0, conv_diffs = 0;
    float state_max_abs = 0.0f, conv_max_abs = 0.0f;

    CUDA_OK(cudaMemset(buf.d_diffs, 0, sizeof(unsigned long long)));
    CUDA_OK(cudaMemset(buf.d_max_abs, 0, sizeof(float)));
    const size_t state_elems = (size_t)MAX_SLOTS * STATE_ELEMS_PER_SLOT;
    const size_t conv_elems  = (size_t)MAX_SLOTS * CONV_ELEMS_PER_SLOT;
    for (int gi = 0; gi < GDN_LAYERS; ++gi) {
        k_count_bit_diffs_f32<<<1024, 256, 0, stream>>>(
            buf.d_state_ref[gi], buf.d_state_fused[gi], state_elems, buf.d_diffs, buf.d_max_abs);
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaMemcpy(&state_diffs,   buf.d_diffs,   sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&state_max_abs, buf.d_max_abs, sizeof(float),              cudaMemcpyDeviceToHost));

    CUDA_OK(cudaMemset(buf.d_diffs, 0, sizeof(unsigned long long)));
    CUDA_OK(cudaMemset(buf.d_max_abs, 0, sizeof(float)));
    for (int gi = 0; gi < GDN_LAYERS; ++gi) {
        k_count_bit_diffs_f32<<<256, 256, 0, stream>>>(
            buf.d_conv_ref[gi], buf.d_conv_fused[gi], conv_elems, buf.d_diffs, buf.d_max_abs);
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaMemcpy(&conv_diffs,   buf.d_diffs,   sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(&conv_max_abs, buf.d_max_abs, sizeof(float),              cudaMemcpyDeviceToHost));

    bool pass = (state_diffs == 0 && conv_diffs == 0);
    printf("[%s] B=%2d (%s): state_bit_diffs=%llu (max=%.3e), conv_bit_diffs=%llu (max=%.3e)\n",
           pass ? "PASS" : "FAIL", B, label, state_diffs, state_max_abs, conv_diffs, conv_max_abs);

    if (do_bench) {
        // Prepare BF16 state from initial FP32 state for active slots (keep d_state_ref intact!)
        {
            const size_t state_bytes = (size_t)MAX_SLOTS * STATE_ELEMS_PER_SLOT * sizeof(float);
            const size_t conv_bytes  = (size_t)MAX_SLOTS * CONV_ELEMS_PER_SLOT  * sizeof(float);
            for (int gi = 0; gi < GDN_LAYERS; ++gi) {
                CUDA_OK(cudaMemcpyAsync(buf.d_state_fused[gi], buf.d_state_init[gi], state_bytes, cudaMemcpyDeviceToDevice, stream));
                CUDA_OK(cudaMemcpyAsync(buf.d_conv_fused[gi],  buf.d_conv_init[gi],  conv_bytes,  cudaMemcpyDeviceToDevice, stream));
            }
            const dim3 cvt_grid((unsigned)((STATE_ELEMS_PER_SLOT / 8 + 255) / 256), GDN_LAYERS, B);
            k_gdn_state_f32_to_bf16_all_layers_iq<<<cvt_grid, 256, 0, stream>>>(
                buf.d_descs, buf.d_state_bf16_ptrs, buf.d_slot_ids);
            buf.run_fused_bf16(B, VT_STRIDE, stream);
            CUDA_OK(cudaStreamSynchronize(stream));

            // Compare BF16 dual-precision state vs FP32 reference on active slots
            CUDA_OK(cudaMemset(buf.d_sum_sq_err, 0, sizeof(double)));
            CUDA_OK(cudaMemset(buf.d_sum_sq_ref, 0, sizeof(double)));
            CUDA_OK(cudaMemset(buf.d_max_abs, 0, sizeof(float)));
            for (int b = 0; b < B; ++b) {
                int sl = h_slots[b];
                size_t off = (size_t)sl * STATE_ELEMS_PER_SLOT;
                for (int gi = 0; gi < GDN_LAYERS; ++gi) {
                    k_compare_f32_vs_bf16<<<256, 256, 0, stream>>>(
                        buf.d_state_ref[gi] + off, buf.d_state_bf16[gi] + off,
                        STATE_ELEMS_PER_SLOT, buf.d_sum_sq_err, buf.d_sum_sq_ref, buf.d_max_abs);
                }
            }
            CUDA_OK(cudaStreamSynchronize(stream));
            double sq_err = 0.0, sq_ref = 0.0;
            float bf_max = 0.0f;
            CUDA_OK(cudaMemcpy(&sq_err, buf.d_sum_sq_err, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&sq_ref, buf.d_sum_sq_ref, sizeof(double), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&bf_max, buf.d_max_abs,    sizeof(float),  cudaMemcpyDeviceToHost));
            double rel_l2 = (sq_ref > 0.0) ? std::sqrt(sq_err / sq_ref) : 0.0;
            printf("       BF16-state parity: rel_L2=%.5f, max_abs=%.4e\n", rel_l2, bf_max);
        }

        // Timed benchmark (warmup 3, measure 20)
        const int WARMUP = 3;
        const int ITERS  = 20;
        cudaEvent_t ev0, ev1;
        CUDA_OK(cudaEventCreate(&ev0));
        CUDA_OK(cudaEventCreate(&ev1));

        for (int i = 0; i < WARMUP; ++i) buf.run_ref_60_launches(B, VT_STRIDE, stream);
        CUDA_OK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < ITERS; ++i) buf.run_ref_60_launches(B, VT_STRIDE, stream);
        CUDA_OK(cudaEventRecord(ev1, stream));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms_ref = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_ref, ev0, ev1));
        ms_ref /= ITERS;

        for (int i = 0; i < WARMUP; ++i) buf.run_fused_fp32(B, VT_STRIDE, stream);
        CUDA_OK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < ITERS; ++i) buf.run_fused_fp32(B, VT_STRIDE, stream);
        CUDA_OK(cudaEventRecord(ev1, stream));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms_fused = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_fused, ev0, ev1));
        ms_fused /= ITERS;

        for (int i = 0; i < WARMUP; ++i) buf.run_fused_bf16(B, VT_STRIDE, stream);
        CUDA_OK(cudaEventRecord(ev0, stream));
        for (int i = 0; i < ITERS; ++i) buf.run_fused_bf16(B, VT_STRIDE, stream);
        CUDA_OK(cudaEventRecord(ev1, stream));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms_bf16 = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_bf16, ev0, ev1));
        ms_bf16 /= ITERS;

        // Effective state R+W bytes across 30 layers x B active slots
        double fp32_gb = (double)B * GDN_LAYERS * STATE_ELEMS_PER_SLOT * 4.0 * 2.0 / 1e9;
        double bf16_gb = (double)B * GDN_LAYERS * STATE_ELEMS_PER_SLOT * 2.0 * 2.0 / 1e9;
        printf("       BENCH B=%2d | 60-launch ref: %6.3f ms (%5.1f GB/s) | 2-launch FP32: %6.3f ms (%5.1f GB/s, %.2fx) | 2-launch BF16: %6.3f ms (%5.1f GB/s, %.2fx)\n",
               B, ms_ref, fp32_gb / (ms_ref * 1e-3),
               ms_fused, fp32_gb / (ms_fused * 1e-3), ms_ref / ms_fused,
               ms_bf16,  bf16_gb / (ms_bf16  * 1e-3), ms_ref / ms_bf16);

        CUDA_OK(cudaEventDestroy(ev0));
        CUDA_OK(cudaEventDestroy(ev1));
    }

    return pass;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    TestBuffers buf;
    buf.init();

    cudaStream_t stream;
    CUDA_OK(cudaStreamCreate(&stream));

    bool all_ok = true;

    // 1. B=1 (single slot, uneven lane 7, n_acc=5)
    all_ok &= verify_case(buf, "B=1 uneven", {7}, {5}, stream, true);

    // 2. B=8 (permuted slots, uneven n_acc in [1..8])
    all_ok &= verify_case(buf, "B=8 uneven",
        {12, 3, 0, 15, 7, 1, 9, 4},
        {1, 2, 3, 4, 5, 6, 7, 8},
        stream, true);

    // 3. B=10 (permuted slots, uneven n_acc in [1..8])
    all_ok &= verify_case(buf, "B=10 uneven",
        {14, 2, 11, 5, 8, 0, 13, 6, 3, 9},
        {8, 1, 3, 7, 2, 5, 4, 6, 1, 8},
        stream, true);

    // 4. B=16 (all 16 slots permuted, uneven n_acc in [1..8])
    all_ok &= verify_case(buf, "B=16 uneven",
        {15, 0, 14, 1, 13, 2, 12, 3, 11, 4, 10, 5, 9, 6, 8, 7},
        {1, 8, 2, 7, 3, 6, 4, 5, 8, 1, 7, 2, 6, 3, 5, 4},
        stream, true);

    // 5. Edge case: mixed n_acc = 0, 1, 2, 3, 8 (checks 0-step early exit + conv1d 1/2/3+ branches)
    all_ok &= verify_case(buf, "B=6 edge n_acc=0,1,2,3,8",
        {2, 5, 8, 11, 14, 0},
        {0, 1, 2, 3, 8, 0},
        stream, false);

    CUDA_OK(cudaStreamDestroy(stream));
    buf.free_all();

    printf("\nOVERALL: %s\n", all_ok ? "ALL PARITY TESTS PASSED (0 BIT DIFFS)" : "FAILED");
    return all_ok ? 0 : 1;
}
