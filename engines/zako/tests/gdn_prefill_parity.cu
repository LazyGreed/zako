// M5d: GDN prefill WY chunked path vs sequential recurrence state parity.
//
// Clones identical nonzero initial state and inputs, runs
//   k_pf_gdn_wy_prep_iq + k_pf_gdn_wy_state_and_out_iq   (chunked WY path)
// against
//   k_gdn_recurrence_iq                                 (token recurrence)
// at 64 (exact chunk boundary), 65 (boundary + 1-token tail) and 128 (two
// chunks), and requires finite matching final states within the declared
// tolerance. A negative control perturbs one element of the WY input state by
// 1.0 and requires the same comparison to fail.
//
// With --bench, additionally reports median CUDA-event latency (after warmup)
// for the WY chunked path and the token recurrence, resetting the nonzero
// initial state before every timed launch.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "model_format_iq.hpp"
#include "kernels_iq_sm86.cuh"

using namespace q4iq;

#define CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        std::exit(1); \
    } \
} while (0)

namespace {

// Declared tolerance for fp32 states produced by the bf16-tensor-core WY path
// against the fp32 token recurrence (K/U/W and the per-chunk state operand are
// bf16, so agreement is bounded by bf16 rounding, not fp32).
constexpr float kAtol = 1e-2f;
constexpr float kRtol = 1e-2f;

constexpr int kWarmup = 10;
constexpr int kIters  = 100;

constexpr int kHeads  = 32;
constexpr int kHeadDim = 128;
constexpr size_t kStateElems = (size_t)kHeads * kHeadDim * kHeadDim;

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    float next() { // uniform in [-1, 1)
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return ((s >> 40) & 0xFFFFFF) / float(0x1000000) * 2.0f - 1.0f;
    }
};

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    CHECK_CUDA(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

struct Diff {
    double max_abs = 0.0;
    double max_rel = 0.0;
    int nonfinite = 0;
    int violations = 0;
};

Diff compare_states(const std::vector<float>& wy, const std::vector<float>& rec,
                    float atol, float rtol) {
    Diff d;
    for (size_t i = 0; i < rec.size(); ++i) {
        const float a = wy[i], b = rec[i];
        if (!std::isfinite(a) || !std::isfinite(b)) { ++d.nonfinite; continue; }
        const double abs_err = std::fabs(double(a) - double(b));
        const double rel_err = abs_err / (std::fabs(double(b)) + 1e-30);
        d.max_abs = std::max(d.max_abs, abs_err);
        d.max_rel = std::max(d.max_rel, rel_err);
        if (abs_err > double(atol) + double(rtol) * std::fabs(double(b))) ++d.violations;
    }
    return d;
}

struct Timer {
    cudaEvent_t start{}, stop{};
    Timer() { CHECK_CUDA(cudaEventCreate(&start)); CHECK_CUDA(cudaEventCreate(&stop)); }
    ~Timer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
};

// Median GPU time in microseconds. `reset` runs on the stream before the start
// event, so re-initializing the state is not charged to the measured launch.
template <class Reset, class F>
float median_us(Timer& t, Reset reset, F launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) { reset(); launch(); }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> us;
    us.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        reset();
        CHECK_CUDA(cudaEventRecord(t.start));
        launch();
        CHECK_CUDA(cudaEventRecord(t.stop));
        CHECK_CUDA(cudaEventSynchronize(t.stop));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, t.start, t.stop));
        us.push_back(ms * 1000.0f);
    }
    std::sort(us.begin(), us.end());
    return us[us.size() / 2];
}

void run_case(int C, bool verbose, bool bench) {
    const int n_chunks = (C + 63) / 64;
    const int C_pad = n_chunks * 64;
    Rng rng;

    std::vector<__nv_bfloat16> h_qkvz((size_t)C * 12288);
    std::vector<float> h_ba((size_t)C * 64);
    std::vector<float> h_neg_A(kHeads), h_dt_bias(kHeads);
    std::vector<float> h_state(kStateElems);
    for (auto& x : h_qkvz) x = __float2bfloat16(rng.next());
    for (auto& x : h_ba) x = 0.5f * rng.next();
    for (int i = 0; i < kHeads; ++i) {
        // Long-range decay (~0.997/token) so the initial state stays observable
        // across 64/65/128 tokens and the parity check is not dominated by the
        // most recent tokens.
        h_neg_A[i]  = -(0.002f + 0.006f * std::fabs(rng.next()));
        h_dt_bias[i] = 0.5f * rng.next();
    }
    for (auto& x : h_state) x = 0.5f * rng.next();

    double state_max = 0.0;
    for (float x : h_state) state_max = std::max(state_max, (double)std::fabs(x));
    CHECK_TRUE(state_max > 0.1, "initial state must be nonzero");

    __nv_bfloat16* d_qkvz = dalloc<__nv_bfloat16>(h_qkvz.size());
    float* d_ba = dalloc<float>(h_ba.size());
    float* d_neg_A = dalloc<float>(kHeads);
    float* d_dt_bias = dalloc<float>(kHeads);
    const size_t wy_elems = (size_t)kHeads * C_pad * kHeadDim;
    __nv_bfloat16* d_W = dalloc<__nv_bfloat16>(wy_elems);
    __nv_bfloat16* d_U = dalloc<__nv_bfloat16>(wy_elems);
    __nv_bfloat16* d_Q = dalloc<__nv_bfloat16>(wy_elems);
    __nv_bfloat16* d_K = dalloc<__nv_bfloat16>(wy_elems);
    __nv_bfloat16* d_M = dalloc<__nv_bfloat16>((size_t)kHeads * n_chunks * 64 * 64);
    float* d_Glast = dalloc<float>((size_t)kHeads * n_chunks);
    float* d_wy_in = dalloc<float>(kStateElems);
    float* d_wy_out = dalloc<float>(kStateElems);
    float* d_rec_in = dalloc<float>(kStateElems);
    float* d_rec_out = dalloc<float>(kStateElems);
    float* d_state0 = dalloc<float>(kStateElems);
    const size_t out_elems = (size_t)C * kHeads * kHeadDim;
    __nv_bfloat16* d_wy_core = dalloc<__nv_bfloat16>(out_elems);
    __nv_bfloat16* d_rec_core = dalloc<__nv_bfloat16>(out_elems);

    CHECK_CUDA(cudaMemcpy(d_qkvz, h_qkvz.data(), h_qkvz.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ba, h_ba.data(), h_ba.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_neg_A, h_neg_A.data(), kHeads * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt_bias, h_dt_bias.data(), kHeads * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wy_in, h_state.data(), kStateElems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rec_in, h_state.data(), kStateElems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_state0, h_state.data(), kStateElems * sizeof(float), cudaMemcpyHostToDevice));

    const size_t state_bytes = kStateElems * sizeof(float);
    auto launch_wy_prep = [&] {
        k_pf_gdn_wy_prep_iq<<<dim3(kHeads, n_chunks), 128>>>(
            d_qkvz, d_ba, d_neg_A, d_dt_bias, d_W, d_U, d_Q, d_K, d_M, d_Glast,
            C, C_pad, n_chunks);
        CHECK_CUDA(cudaGetLastError());
    };
    auto launch_wy = [&] {
        k_pf_gdn_wy_state_and_out_iq<<<dim3(kHeads, 4), 256>>>(
            d_W, d_U, d_Q, d_K, d_M, d_Glast, d_wy_in, d_wy_out, d_wy_core,
            C, C_pad, n_chunks);
        CHECK_CUDA(cudaGetLastError());
    };
    auto launch_wy_full = [&] {
        launch_wy_prep();
        launch_wy();
    };
    auto launch_wy_fused = [&] {
        launch_pf_gdn_wy_fused_iq(
            d_qkvz, d_ba, d_neg_A, d_dt_bias, d_wy_in, d_wy_out, d_wy_core, C, n_chunks);
        CHECK_CUDA(cudaGetLastError());
    };
    auto launch_rec = [&] {
        k_gdn_recurrence_iq<<<dim3(kHeads, 16), 128>>>(
            d_qkvz, d_ba, d_neg_A, d_dt_bias, d_rec_in, d_rec_out,
            nullptr, d_rec_core, C);
        CHECK_CUDA(cudaGetLastError());
    };

    launch_wy_prep();
    CHECK_CUDA(cudaMemset(d_wy_out, 0, kStateElems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_wy_core, 0, out_elems * sizeof(__nv_bfloat16)));
    launch_wy();

    CHECK_CUDA(cudaMemset(d_rec_out, 0, kStateElems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_rec_core, 0, out_elems * sizeof(__nv_bfloat16)));
    launch_rec();
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_wy(kStateElems), h_rec(kStateElems);
    std::vector<__nv_bfloat16> h_wy_core_bf(out_elems), h_rec_core_bf(out_elems);
    CHECK_CUDA(cudaMemcpy(h_wy.data(), d_wy_out, kStateElems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_rec.data(), d_rec_out, kStateElems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_wy_core_bf.data(), d_wy_core, out_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_rec_core_bf.data(), d_rec_core, out_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<float> h_wy_core(out_elems), h_rec_core(out_elems);
    for (size_t i = 0; i < out_elems; ++i) {
        h_wy_core[i] = __bfloat162float(h_wy_core_bf[i]);
        h_rec_core[i] = __bfloat162float(h_rec_core_bf[i]);
    }

    const Diff d = compare_states(h_wy, h_rec, kAtol, kRtol);
    const Diff dc = compare_states(h_wy_core, h_rec_core, kAtol, kRtol);
    if (verbose) {
        printf("  T=%3d state max_abs=%.3e nonfinite=%d violations=%d | core_out max_abs=%.3e nonfinite=%d violations=%d\n",
               C, d.max_abs, d.nonfinite, d.violations, dc.max_abs, dc.nonfinite, dc.violations);
    }
    CHECK_TRUE(d.nonfinite == 0, "WY/recurrence state must be finite");
    CHECK_TRUE(d.violations == 0, "WY state must match recurrence within declared tolerance");
    CHECK_TRUE(dc.nonfinite == 0, "WY/recurrence core_out must be finite");
    CHECK_TRUE(dc.violations == 0, "WY core_out must match recurrence within declared tolerance");

    // Fused single-kernel WY parity check
    CHECK_CUDA(cudaMemcpy(d_wy_in, d_state0, state_bytes, cudaMemcpyDeviceToDevice));
    CHECK_CUDA(cudaMemset(d_wy_out, 0, kStateElems * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_wy_core, 0, out_elems * sizeof(__nv_bfloat16)));
    launch_wy_fused();
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> h_fused(kStateElems);
    std::vector<__nv_bfloat16> h_fused_core_bf(out_elems);
    CHECK_CUDA(cudaMemcpy(h_fused.data(), d_wy_out, kStateElems * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_fused_core_bf.data(), d_wy_core, out_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> h_fused_core(out_elems);
    for (size_t i = 0; i < out_elems; ++i) h_fused_core[i] = __bfloat162float(h_fused_core_bf[i]);
    const Diff df = compare_states(h_fused, h_rec, kAtol, kRtol);
    const Diff dfc = compare_states(h_fused_core, h_rec_core, kAtol, kRtol);
    if (verbose) {
        printf("  T=%4d fused state max_abs=%.3e nonfinite=%d violations=%d | core_out max_abs=%.3e nonfinite=%d violations=%d\n",
               C, df.max_abs, df.nonfinite, df.violations, dfc.max_abs, dfc.nonfinite, dfc.violations);
    }
    CHECK_TRUE(df.nonfinite == 0, "Fused WY state must be finite");
    CHECK_TRUE(df.violations == 0, "Fused WY state must match recurrence within declared tolerance");
    CHECK_TRUE(dfc.nonfinite == 0, "Fused WY core_out must be finite");
    CHECK_TRUE(dfc.violations == 0, "Fused WY core_out must match recurrence within declared tolerance");

    // Negative control: one perturbed WY input state element must be detected.
    std::vector<float> h_wy_base = h_wy;
    std::vector<float> h_perturbed = h_state;
    h_perturbed[0] += 1.0f;
    CHECK_CUDA(cudaMemcpy(d_wy_in, h_perturbed.data(), kStateElems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_wy_out, 0, kStateElems * sizeof(float)));
    launch_wy();
    CHECK_CUDA(cudaMemcpy(h_wy.data(), d_wy_out, kStateElems * sizeof(float), cudaMemcpyDeviceToHost));
    const Diff dn = compare_states(h_wy, h_rec, kAtol, kRtol);
    double perturb_delta = 0.0;
    for (size_t i = 0; i < kStateElems; ++i) {
        perturb_delta = std::max(perturb_delta, (double)std::fabs(h_wy[i] - h_wy_base[i]));
    }
    if (verbose) {
        printf("  T=%3d negative control max_abs=%.3e violations=%d perturb_delta=%.3e\n",
               C, dn.max_abs, dn.violations, perturb_delta);
    }
    if (C <= 256) CHECK_TRUE(dn.violations > 0, "single-element state perturbation must fail the parity check");

    if (bench) {
        Timer timer;
        auto bench_path = [&](const char* label, auto reset, auto launch) {
            const float us = median_us(timer, reset, launch, kWarmup, kIters);
            printf("  bench T=%3d %-3s median=%.3f us (warmup=%d iters=%d)\n",
                   C, label, us, kWarmup, kIters);
        };
        bench_path("wy_full", [&] {
            CHECK_CUDA(cudaMemcpyAsync(d_wy_in, d_state0, state_bytes, cudaMemcpyDeviceToDevice));
        }, launch_wy_full);
        bench_path("wy_fused", [&] {
            CHECK_CUDA(cudaMemcpyAsync(d_wy_in, d_state0, state_bytes, cudaMemcpyDeviceToDevice));
        }, launch_wy_fused);
        bench_path("wy", [&] {
            CHECK_CUDA(cudaMemcpyAsync(d_wy_in, d_state0, state_bytes, cudaMemcpyDeviceToDevice));
        }, launch_wy);
        bench_path("rec", [&] {
            CHECK_CUDA(cudaMemcpyAsync(d_rec_in, d_state0, state_bytes, cudaMemcpyDeviceToDevice));
        }, launch_rec);
    }

    cudaFree(d_qkvz); cudaFree(d_ba); cudaFree(d_neg_A); cudaFree(d_dt_bias);
    cudaFree(d_W); cudaFree(d_U); cudaFree(d_Q); cudaFree(d_K); cudaFree(d_M); cudaFree(d_Glast);
    cudaFree(d_wy_in); cudaFree(d_wy_out); cudaFree(d_rec_in); cudaFree(d_rec_out);
    cudaFree(d_state0); cudaFree(d_wy_core); cudaFree(d_rec_core);
}

} // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            bench = true;
        } else {
            fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
            return 2;
        }
    }
    int dev = 0;
    CHECK_CUDA(cudaGetDeviceCount(&dev));
    if (dev == 0) {
        printf("SKIP: gdn_prefill_parity (no CUDA device)\n");
        return 0;
    }
    CHECK_CUDA(cudaSetDevice(0));
    printf("gdn_prefill_parity: atol=%g rtol=%g bench=%s\n", kAtol, kRtol, bench ? "on" : "off");
    for (int C : {32, 48, 64, 65, 128, 256, 512, 1024, 2048}) run_case(C, true, bench);
    printf("PASS: gdn_prefill_parity\n");
    return 0;
}
