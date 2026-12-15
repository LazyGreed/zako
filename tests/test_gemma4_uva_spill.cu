#include "../engines/zako/csrc/gemma4/gemma4_uva_spill.cuh"
#include "../engines/zako/csrc/gemma4/gemma4_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK_CUDA(call)                                                                     \
    do {                                                                                     \
        cudaError_t err__ = (call);                                                          \
        if (err__ != cudaSuccess) {                                                          \
            std::fprintf(stderr, "[FAIL] CUDA error at %s:%d: %s\n",                         \
                         __FILE__, __LINE__, cudaGetErrorString(err__));                     \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "[FAIL] Assertion failed at %s:%d: %s\n",                   \
                         __FILE__, __LINE__, (msg));                                         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

using namespace gemma4;

// ============================================================================
// Test 1: Gemma 4 26B-A4B Budget Math & Residency Planning (RTX 5070 Ti 11,412 MiB)
// ============================================================================
static void test_budget_math() {
    std::printf("=== Test 1: Gemma 4 26B-A4B Budget Math & Residency Planning ===\n");

    const auto lay = Gemma4ExpertLayout::gemma4_26b_a4b();
    CHECK_TRUE(lay.hidden_size == 2816 && lay.moe_intermediate_size == 704, "Gemma4 dims");
    CHECK_TRUE(lay.gate_packed_bytes == 991232, "gate_packed_bytes == 991232");
    CHECK_TRUE(lay.gate_scale_bytes  == 123904, "gate_scale_bytes == 123904");
    CHECK_TRUE(lay.down_packed_bytes == 991232, "down_packed_bytes == 991232");
    CHECK_TRUE(lay.down_scale_bytes  == 123904, "down_scale_bytes == 123904");
    CHECK_TRUE(lay.total_expert_bytes == 3345408, "total_expert_bytes == 3345408 (3.19043 MiB)");
    CHECK_TRUE((lay.gate_packed_off % 64) == 0 && (lay.gate_scale_off % 64) == 0 &&
               (lay.up_packed_off % 64) == 0 && (lay.up_scale_off % 64) == 0 &&
               (lay.down_packed_off % 64) == 0 && (lay.down_scale_off % 64) == 0,
               "All expert sub-tensor offsets must be 64B aligned");

    constexpr int kLayers  = 30;
    constexpr int kExperts = 128;
    const size_t total_expert_bytes = static_cast<size_t>(kLayers) * kExperts * lay.total_expert_bytes;
    const size_t total_model_bytes  = static_cast<size_t>(14.68 * 1024.0 * 1024.0 * 1024.0); // 14.68 GiB
    const size_t non_expert_weights = total_model_bytes - total_expert_bytes;
    const size_t rtx5070ti_cap      = static_cast<size_t>(bw_contract::HardwareProfile::rtx5070ti_16gb().max_vram_cap_mb) << 20;
    CHECK_TRUE(rtx5070ti_cap == (11412ULL << 20), "RTX5070TI_16GB cap == 11412 MiB");

    // 1a: Weights-only non-expert VRAM + 512 MiB headroom under 11,412 MiB cap
    {
        Gemma4UvaSpillPlan plan;
        std::string err;
        bool ok = plan.build(
            kLayers, kExperts, lay.total_expert_bytes,
            non_expert_weights,
            rtx5070ti_cap,
            Gemma4UvaSpillPlan::kDefaultSafetyHeadroomBytes,
            false, &err
        );
        CHECK_TRUE(ok, err.c_str());
        plan.print_summary(stdout);

        CHECK_TRUE(plan.spill_active, "Spill must be active for 14.68 GiB model under 11,412 MiB cap");
        CHECK_TRUE(plan.planned_vram_mib() <= 11412.0, "planned_vram_mib <= 11412 MiB");
        CHECK_TRUE(plan.total_vram_experts + plan.total_uva_experts == kLayers * kExperts, "Total experts conserved");
        CHECK_TRUE(plan.vram_residency_pct() >= 65.0 && plan.vram_residency_pct() <= 75.0,
                   "Expected ~65-75% VRAM-resident experts for weights-only budget");
        CHECK_TRUE(plan.uva_spill_pct() >= 25.0 && plan.uva_spill_pct() <= 35.0,
                   "Expected ~25-35% UVA-spilled experts for weights-only budget");
    }

    // 1b: Full runtime non-expert VRAM (weights + 580 MiB 8K FP8 KV + 300 MiB scratch) + 512 MiB headroom
    {
        const size_t kv_and_scratch = (580ULL + 300ULL) << 20;
        const size_t full_non_expert = non_expert_weights + kv_and_scratch;
        Gemma4UvaSpillPlan plan;
        std::string err;
        bool ok = plan.build(
            kLayers, kExperts, lay.total_expert_bytes,
            full_non_expert,
            rtx5070ti_cap,
            Gemma4UvaSpillPlan::kDefaultSafetyHeadroomBytes,
            false, &err
        );
        CHECK_TRUE(ok, err.c_str());
        std::printf("[Test 1b: Full runtime w/ 8K FP8 KV + scratch]\n");
        plan.print_summary(stdout);

        CHECK_TRUE(plan.planned_vram_mib() <= 11412.0, "Full-runtime planned_vram_mib <= 11412 MiB");
        CHECK_TRUE(plan.total_vram_experts > 2000 && plan.total_uva_experts > 1000, "Sane full-runtime hot/cold split");
    }

    // 1c: Auto-detection on live FTC RTX 5070 Ti + ZAKO_VRAM_CAP_MIB override
    {
        const size_t detected = Gemma4UvaSpillPlan::detect_vram_cap_bytes(0, nullptr, "");
        std::printf("[Test 1c] Auto-detected GPU VRAM cap: %.1f MiB\n", detected / 1048576.0);
        CHECK_TRUE(detected == (11412ULL << 20), "FTC RTX 5070 Ti auto-detects 11412 MiB cap");

        const size_t overridden = Gemma4UvaSpillPlan::detect_vram_cap_bytes(0, nullptr, "8192");
        CHECK_TRUE(overridden == (8192ULL << 20), "ZAKO_VRAM_CAP_MIB override == 8192 MiB");

        Gemma4UvaSpillPlan plan;
        CHECK_TRUE(plan.build(kLayers, kExperts, lay.total_expert_bytes, non_expert_weights, overridden),
                   "Build under 8192 MiB override");
        CHECK_TRUE(plan.planned_vram_mib() <= 8192.0, "Planned VRAM <= 8192 MiB override");
    }

    // 1d: Hot-expert residency ranking (verify hottest experts go to VRAM, coldest to UVA)
    {
        Gemma4UvaSpillPlan plan;
        plan.num_layers = kLayers;
        plan.num_experts_per_layer = kExperts;
        std::vector<float> scores(kExperts, 1.0f);
        // Make experts 120..127 the hottest and 0..7 the coldest in layer 0
        for (int e = 120; e < 128; ++e) scores[e] = 100.0f + static_cast<float>(e);
        for (int e = 0; e < 8; ++e)     scores[e] = 0.01f * static_cast<float>(e);
        plan.set_layer_scores(0, scores);

        CHECK_TRUE(plan.build(kLayers, kExperts, lay.total_expert_bytes, non_expert_weights, rtx5070ti_cap),
                   "Build ranked plan");
        for (int e = 120; e < 128; ++e) {
            CHECK_TRUE(plan.is_expert_in_vram(0, e), "Top-ranked hot expert must be in VRAM");
        }
        for (int e = 0; e < 8; ++e) {
            CHECK_TRUE(!plan.is_expert_in_vram(0, e), "Lowest-ranked cold expert must be in UVA");
        }
    }

    std::printf("[PASS] Test 1 passed!\n\n");
}

// ============================================================================
// Test 2: Real GPU Execution on FTC RTX 5070 Ti sm_120a (0-DIFF + PCIe BW)
// ============================================================================
static void run_gpu_benchmark_with_flags(unsigned int host_alloc_flags, const char* label) {
    constexpr int kHidden   = 2816;
    constexpr int kInter    = 704;
    constexpr int kTopK     = 8;
    constexpr int kNumExp   = 16; // 0..7 in VRAM, 8..15 in UVA (exact identical weights!)
    constexpr int kLayers   = 1;

    const auto lay = Gemma4ExpertLayout::from_dims(kHidden, kInter);

    // Build plan that puts exactly 8 experts in VRAM and 8 experts in UVA:
    // cap = 8 * expert_bytes + headroom (non_expert = 0)
    const size_t headroom = 64ULL << 20;
    const size_t cap = 8ULL * lay.total_expert_bytes + headroom;
    Gemma4UvaSpillPlan plan;
    std::string err;
    CHECK_TRUE(plan.build(kLayers, kNumExp, lay.total_expert_bytes, 0, cap, headroom, true, &err), err.c_str());
    CHECK_TRUE(plan.total_vram_experts == 8 && plan.total_uva_experts == 8, "Exactly 8 VRAM + 8 UVA experts");

    bw_contract::AllocationLedger ledger;
    ledger.configure_caps(11412, 10000, false);

    Gemma4UvaAllocator alloc;
    CHECK_TRUE(alloc.allocate(plan, lay, host_alloc_flags, &ledger, &err), err.c_str());
    CHECK_TRUE(alloc.vram_bytes == 8ULL * lay.total_expert_bytes, "Tracked VRAM slab bytes");
    CHECK_TRUE(alloc.uva_host_bytes == 8ULL * lay.total_expert_bytes, "Tracked UVA host slab bytes");
    CHECK_TRUE(ledger.vram_bytes == alloc.vram_bytes, "Ledger VRAM matches");
    CHECK_TRUE(ledger.pinned_bytes == alloc.uva_host_bytes, "Ledger pinned RAM matches");

    // Generate deterministic synthetic NVFP4 weights & FP8 E4M3 scales for 8 experts
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    // Valid positive FP8 E4M3 scales in [0.125, 2.0] (exponent 4..8, mantissa 0..7 -> 0x20..0x40)
    std::uniform_int_distribution<int> scale_dist(0x28, 0x3F);

    std::vector<uint8_t> h_gp(lay.gate_packed_bytes);
    std::vector<uint8_t> h_gs(lay.gate_scale_bytes);
    std::vector<uint8_t> h_up(lay.up_packed_bytes);
    std::vector<uint8_t> h_us(lay.up_scale_bytes);
    std::vector<uint8_t> h_dp(lay.down_packed_bytes);
    std::vector<uint8_t> h_ds(lay.down_scale_bytes);

    // Also test stream_load_expert_to_slab on expert 0 (VRAM) and expert 8 (UVA) using a real temp file!
    const std::string tmp_path = "/tmp/test_gemma4_uva_expert.bin";

    for (int i = 0; i < 8; ++i) {
        for (auto& b : h_gp) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : h_gs) b = static_cast<uint8_t>(scale_dist(rng));
        for (auto& b : h_up) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : h_us) b = static_cast<uint8_t>(scale_dist(rng));
        for (auto& b : h_dp) b = static_cast<uint8_t>(byte_dist(rng));
        for (auto& b : h_ds) b = static_cast<uint8_t>(scale_dist(rng));

        if (i == 0) {
            int wfd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
            CHECK_TRUE(wfd >= 0, "Create temp file for stream_load_expert_to_slab");
            Gemma4ExpertFileOffsets foffs{};
            uint64_t pos = 0;
            auto write_blob = [&](const std::vector<uint8_t>& buf) -> uint64_t {
                uint64_t start = pos;
                ssize_t w = ::write(wfd, buf.data(), buf.size());
                CHECK_TRUE(w == static_cast<ssize_t>(buf.size()), "write temp expert blob");
                pos += buf.size();
                return start;
            };
            foffs.gate_packed_abs = write_blob(h_gp);
            foffs.gate_scale_abs  = write_blob(h_gs);
            foffs.up_packed_abs   = write_blob(h_up);
            foffs.up_scale_abs    = write_blob(h_us);
            foffs.down_packed_abs = write_blob(h_dp);
            foffs.down_scale_abs  = write_blob(h_ds);

            CHECK_TRUE(alloc.stream_load_expert_to_slab(wfd, 0, 0, foffs, nullptr, &err), err.c_str());
            CHECK_TRUE(alloc.stream_load_expert_to_slab(wfd, 0, 8, foffs, nullptr, &err), err.c_str());
            ::close(wfd);
            ::unlink(tmp_path.c_str());
        } else {
            CHECK_TRUE(alloc.upload_expert_from_host(0, i,     h_gp.data(), h_gs.data(), h_up.data(), h_us.data(), h_dp.data(), h_ds.data(), nullptr, &err), err.c_str());
            CHECK_TRUE(alloc.upload_expert_from_host(0, i + 8, h_gp.data(), h_gs.data(), h_up.data(), h_us.data(), h_dp.data(), h_ds.data(), nullptr, &err), err.c_str());
        }
    }
    alloc.release_staging_buffer();

    // Build device pointer tables exactly as DeviceLayer does in zako_gemma4.cu
    std::vector<const uint8_t*> h_gate_p(kNumExp), h_gate_s(kNumExp);
    std::vector<const uint8_t*> h_up_p(kNumExp),   h_up_s(kNumExp);
    std::vector<const uint8_t*> h_down_p(kNumExp), h_down_s(kNumExp);
    std::vector<float> h_igs(kNumExp, 0.05f);

    for (int e = 0; e < kNumExp; ++e) {
        auto ptrs = alloc.get_expert_ptrs(0, e);
        CHECK_TRUE(ptrs.in_vram == (e < 8), "Expected 0..7 in VRAM, 8..15 in UVA");
        CHECK_TRUE(ptrs.gate_packed != nullptr && ptrs.down_scale != nullptr, "Valid device pointers");
        h_gate_p[e] = ptrs.gate_packed;
        h_gate_s[e] = ptrs.gate_scale;
        h_up_p[e]   = ptrs.up_packed;
        h_up_s[e]   = ptrs.up_scale;
        h_down_p[e] = ptrs.down_packed;
        h_down_s[e] = ptrs.down_scale;
    }

    const uint8_t **d_gp = nullptr, **d_gs = nullptr, **d_up = nullptr, **d_us = nullptr, **d_dp = nullptr, **d_ds = nullptr;
    float *d_igs = nullptr, *d_x = nullptr, *d_topk_w = nullptr;
    float *d_act_vram = nullptr, *d_act_uva = nullptr, *d_out_vram = nullptr, *d_out_uva = nullptr;
    int32_t *d_ids_vram = nullptr, *d_ids_uva = nullptr;

    CHECK_CUDA(cudaMalloc(&d_gp, kNumExp * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_gs, kNumExp * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_up, kNumExp * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_us, kNumExp * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_dp, kNumExp * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_ds, kNumExp * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_igs, kNumExp * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, kHidden * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_topk_w, kTopK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids_vram, kTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_ids_uva, kTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_act_vram, kTopK * kInter * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act_uva,  kTopK * kInter * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_vram, kHidden * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_uva,  kHidden * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_gp, h_gate_p.data(), kNumExp * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gs, h_gate_s.data(), kNumExp * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_up, h_up_p.data(),   kNumExp * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_us, h_up_s.data(),   kNumExp * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dp, h_down_p.data(), kNumExp * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ds, h_down_s.data(), kNumExp * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_igs, h_igs.data(),   kNumExp * sizeof(float),    cudaMemcpyHostToDevice));

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<float> h_x(kHidden);
    for (float& v : h_x) v = fdist(rng);
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), kHidden * sizeof(float), cudaMemcpyHostToDevice));

    int32_t h_ids_vram[kTopK] = {0, 1, 2, 3, 4, 5, 6, 7};
    int32_t h_ids_uva[kTopK]  = {8, 9, 10, 11, 12, 13, 14, 15};
    float   h_w[kTopK]        = {0.20f, 0.17f, 0.15f, 0.13f, 0.11f, 0.10f, 0.08f, 0.06f};
    CHECK_CUDA(cudaMemcpy(d_ids_vram, h_ids_vram, sizeof(h_ids_vram), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ids_uva,  h_ids_uva,  sizeof(h_ids_uva),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_topk_w,   h_w,        sizeof(h_w),        cudaMemcpyHostToDevice));

    // Launch production NVFP4 MoE kernels (B=1, top_k=8)
    constexpr int kThreads = 256; // 8 warps/block
    constexpr int kWarps   = kThreads / 32;
    dim3 grid_gu((kInter + kWarps - 1) / kWarps, kTopK);
    dim3 grid_dn((kHidden + kWarps - 1) / kWarps, 1);

    auto launch_moe = [&](const int32_t* d_ids, float* d_act, float* d_out) {
        moe_nvfp4_gate_up_geglu_kernel<<<grid_gu, kThreads>>>(
            d_x, d_ids, d_gp, d_gs, d_igs, d_up, d_us, d_igs, d_act,
            1, kTopK, kNumExp, kInter, kHidden
        );
        moe_nvfp4_down_accum_kernel<<<grid_dn, kThreads>>>(
            d_act, d_ids, d_topk_w, d_dp, d_ds, d_igs, d_out,
            1, kTopK, kNumExp, kHidden, kInter
        );
    };

    launch_moe(d_ids_vram, d_act_vram, d_out_vram);
    launch_moe(d_ids_uva,  d_act_uva,  d_out_uva);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_act_vram(kTopK * kInter), h_act_uva(kTopK * kInter);
    std::vector<float> h_out_vram(kHidden), h_out_uva(kHidden);
    CHECK_CUDA(cudaMemcpy(h_act_vram.data(), d_act_vram, h_act_vram.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_act_uva.data(),  d_act_uva,  h_act_uva.size()  * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out_vram.data(), d_out_vram, h_out_vram.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out_uva.data(),  d_out_uva,  h_out_uva.size()  * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify 0-DIFF bit-exactness across both gate_up_geglu and down_accum outputs
    float max_act_diff = 0.0f;
    float max_out_diff = 0.0f;
    double out_l2 = 0.0;
    for (size_t i = 0; i < h_act_vram.size(); ++i) {
        max_act_diff = std::max(max_act_diff, std::fabs(h_act_vram[i] - h_act_uva[i]));
    }
    for (size_t i = 0; i < h_out_vram.size(); ++i) {
        max_out_diff = std::max(max_out_diff, std::fabs(h_out_vram[i] - h_out_uva[i]));
        out_l2 += static_cast<double>(h_out_vram[i]) * static_cast<double>(h_out_vram[i]);
    }
    bool bit_exact_act = (std::memcmp(h_act_vram.data(), h_act_uva.data(), h_act_vram.size() * sizeof(float)) == 0);
    bool bit_exact_out = (std::memcmp(h_out_vram.data(), h_out_uva.data(), h_out_vram.size() * sizeof(float)) == 0);

    CHECK_TRUE(out_l2 > 1e-6, "Output L2 norm must be non-zero");
    CHECK_TRUE(bit_exact_act && max_act_diff == 0.0f, "gate_up_geglu VRAM vs UVA must be 0-DIFF bit-exact");
    CHECK_TRUE(bit_exact_out && max_out_diff == 0.0f, "down_accum VRAM vs UVA must be 0-DIFF bit-exact");

    // Benchmark VRAM vs UVA PCIe read bandwidth & latency over 50 iterations
    constexpr int kWarmup = 5;
    constexpr int kIters  = 50;
    for (int i = 0; i < kWarmup; ++i) {
        launch_moe(d_ids_vram, d_act_vram, d_out_vram);
        launch_moe(d_ids_uva,  d_act_uva,  d_out_uva);
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < kIters; ++i) launch_moe(d_ids_vram, d_act_vram, d_out_vram);
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_vram = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_vram, ev0, ev1));

    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < kIters; ++i) launch_moe(d_ids_uva, d_act_uva, d_out_uva);
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms_uva = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms_uva, ev0, ev1));

    const double bytes_per_call = static_cast<double>(kTopK) * static_cast<double>(lay.total_expert_bytes); // 8 * 3.19 MiB = 25.52 MiB
    const double lat_vram_ms = ms_vram / kIters;
    const double lat_uva_ms  = ms_uva  / kIters;
    const double bw_vram_gbs = (bytes_per_call / (lat_vram_ms * 1e-3)) / 1e9;
    const double bw_uva_gbs  = (bytes_per_call / (lat_uva_ms  * 1e-3)) / 1e9;

    std::printf("[%s] 0-DIFF BIT-EXACT VERIFIED (max_act_diff=%.1e, max_out_diff=%.1e, out_l2=%.4f)\n",
                label, max_act_diff, max_out_diff, std::sqrt(out_l2));
    std::printf("[%s] Top-8 MoE (25.52 MiB read/layer): VRAM %.3f ms (%.1f GB/s) | UVA %.3f ms (%.2f GB/s, %.3f ms/expert)\n",
                label, lat_vram_ms, bw_vram_gbs, lat_uva_ms, bw_uva_gbs, lat_uva_ms / kTopK);

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaFree(d_gp));
    CHECK_CUDA(cudaFree(d_gs));
    CHECK_CUDA(cudaFree(d_up));
    CHECK_CUDA(cudaFree(d_us));
    CHECK_CUDA(cudaFree(d_dp));
    CHECK_CUDA(cudaFree(d_ds));
    CHECK_CUDA(cudaFree(d_igs));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_topk_w));
    CHECK_CUDA(cudaFree(d_ids_vram));
    CHECK_CUDA(cudaFree(d_ids_uva));
    CHECK_CUDA(cudaFree(d_act_vram));
    CHECK_CUDA(cudaFree(d_act_uva));
    CHECK_CUDA(cudaFree(d_out_vram));
    CHECK_CUDA(cudaFree(d_out_uva));

    alloc.free_all();
    CHECK_TRUE(ledger.vram_bytes == 0 && ledger.pinned_bytes == 0, "Ledger clean after free_all()");
}

static void test_gpu_uva_execution() {
    std::printf("=== Test 2: Real GPU NVFP4 MoE Execution via UVA on RTX 5070 Ti sm_120a ===\n");
    cudaDeviceProp dp{};
    CHECK_CUDA(cudaGetDeviceProperties(&dp, 0));
    std::printf("[GPU] %s | CC %d.%d | VRAM %.0f MiB | canMapHostMemory=%d\n",
                dp.name, dp.major, dp.minor, dp.totalGlobalMem / 1048576.0, dp.canMapHostMemory);
    CHECK_TRUE(dp.canMapHostMemory != 0, "GPU must support mapped host memory");

    run_gpu_benchmark_with_flags(cudaHostAllocMapped, "cudaHostAllocMapped");
    run_gpu_benchmark_with_flags(cudaHostAllocMapped | cudaHostAllocWriteCombined, "cudaHostAllocMapped|WC");
    std::printf("[PASS] Test 2 passed!\n\n");
}

int main() {
    test_budget_math();
    test_gpu_uva_execution();
    std::printf("ALL GEMMA4 UVA SPILL TESTS PASSED!\n");
    return 0;
}
