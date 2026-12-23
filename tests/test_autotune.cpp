#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "autotune.hpp"

using namespace bw_contract;

static uint64_t MiB(uint64_t x) { return x * 1024ULL * 1024ULL; }
static uint64_t GiB(uint64_t x) { return x * 1024ULL * 1024ULL * 1024ULL; }

static AutotuneIdentity make_base_identity() {
    AutotuneIdentity id{};
    id.gpu_name            = "NVIDIA GeForce RTX 3050 Laptop GPU";
    id.sm_arch             = "sm_86";
    id.vram_or_unified_mib = 6144;
    id.unified_memory      = false;
    id.model_name          = "Qwen4-35B-A3B-Q4_K_M";
    id.weights_hash        = "deadbeef0123456789abcdef";
    id.git_sha             = "4a75089";
    id.toolchain_version   = "nvcc-12.8-g++-13.3";
    id.schema_version      = AutotuneIdentity::kCurrentSchemaVersion;
    return id;
}

static void test_identity_and_cache_key_invalidation() {
    const AutotuneIdentity base = make_base_identity();
    const std::string k1 = base.compute_cache_key();
    const std::string k2 = base.compute_cache_key();
    assert(k1 == k2);
    assert(k1.size() == 64);

    // Changing hardware invalidates key
    AutotuneIdentity hw_diff = base;
    hw_diff.sm_arch = "sm_120a";
    assert(hw_diff.compute_cache_key() != k1);
    assert(!base.hardware_matches(hw_diff));

    // Changing model weights hash invalidates key
    AutotuneIdentity model_diff = base;
    model_diff.weights_hash = "cafebabe99999999";
    assert(model_diff.compute_cache_key() != k1);
    assert(!base.model_matches(model_diff));

    // Changing build git SHA or toolchain invalidates key
    AutotuneIdentity build_diff = base;
    build_diff.git_sha = "9999999";
    assert(build_diff.compute_cache_key() != k1);
    assert(!base.build_matches(build_diff));

    // Changing schema version invalidates key
    AutotuneIdentity schema_diff = base;
    schema_diff.schema_version = "2.0";
    assert(schema_diff.compute_cache_key() != k1);
    assert(!base.matches(schema_diff));
}

static void test_profile_defaults_and_contract_caps() {
    // 1. sm_86 (RTX 3050 6GB)
    {
        GpuProperties p{};
        p.sm_major = 8; p.sm_minor = 6;
        p.total_vram_bytes = MiB(6144);
        p.total_ram_bytes  = GiB(16);
        HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
        MemoryBudgetContract contract{};
        contract.apply_profile(HardwareProfile::rtx3050_6gb());

        AutotuneCandidate def = default_candidate_for_profile(plan.profile, plan, contract);
        assert(validate_candidate_against_contract(def, plan, contract));
        assert(def.vram_budget_mb <= 5050);
        assert(def.ram_budget_mb <= 10000);
        assert(def.cpu_threads <= 8);
        assert(def.grouped_moe_mode == GroupedMoeMode::SERIAL);

        // Oversized candidate must fail validation and clamp cleanly
        AutotuneCandidate bad = def;
        bad.tile_shape = TileShape::TILE_64x128;
        bad.pf_chunk = 2048;
        bad.cpu_threads = 32;
        bad.vram_budget_mb = 24000;
        std::string reason;
        assert(!validate_candidate_against_contract(bad, plan, contract, &reason));
        assert(!reason.empty());

        AutotuneCandidate clamped = clamp_candidate_to_contract(bad, plan, contract);
        assert(validate_candidate_against_contract(clamped, plan, contract));
        assert(clamped.cpu_threads == 8);
        assert(clamped.vram_budget_mb == plan.vram_cap_mb && clamped.vram_budget_mb <= 5050);
        assert(clamped.pf_chunk <= 512);
    }

    // 2. sm_120a (RTX 5070 Ti 16GB)
    {
        GpuProperties p{};
        p.sm_major = 12; p.sm_minor = 0;
        p.total_vram_bytes = MiB(16303);
        p.total_ram_bytes  = GiB(64);
        p.integrated = false;
        HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
        MemoryBudgetContract contract{};
        contract.apply_profile(HardwareProfile::rtx5070ti_16gb());

        AutotuneCandidate def = default_candidate_for_profile(plan.profile, plan, contract);
        assert(validate_candidate_against_contract(def, plan, contract));
        assert(def.vram_budget_mb <= 14250);
        assert(def.cpu_threads <= 12);
        assert(def.grouped_moe_mode == GroupedMoeMode::GROUPED);
    }

    // 3. sm_121a (GB10 unified memory 30 GiB hard cap)
    {
        GpuProperties p{};
        p.sm_major = 12; p.sm_minor = 1;
        p.total_vram_bytes = GiB(128);
        p.total_ram_bytes  = GiB(128);
        p.integrated = true;
        HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
        MemoryBudgetContract contract{};
        contract.apply_profile(HardwareProfile::gb10_30gb());

        AutotuneCandidate def = default_candidate_for_profile(plan.profile, plan, contract);
        assert(validate_candidate_against_contract(def, plan, contract));
        assert(def.vram_budget_mb <= 30720);
        assert(def.ram_budget_mb <= 30720);
        assert(def.cpu_threads >= 8 && def.cpu_threads <= 20);
        assert(def.tile_shape == TileShape::TILE_64x128);
    }

    // 4. Fallback GENERIC_CUDA
    {
        GpuProperties p{};
        p.sm_major = 8; p.sm_minor = 9;
        p.total_vram_bytes = GiB(24);
        p.total_ram_bytes  = GiB(32);
        HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
        MemoryBudgetContract contract{};
        contract.apply_profile(hardware_profile_for_backend(plan.profile));

        AutotuneCandidate def = default_candidate_for_profile(plan.profile, plan, contract);
        assert(validate_candidate_against_contract(def, plan, contract));
        assert(def.spec_mode == SpecMode::NOSPEC);
        assert(def.verify_width == 1);
    }
}

static void test_bounded_search_space_and_budget() {
    GpuProperties p{};
    p.sm_major = 12; p.sm_minor = 0;
    p.total_vram_bytes = MiB(16303);
    p.total_ram_bytes  = GiB(64);
    HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
    MemoryBudgetContract contract{};
    contract.apply_profile(HardwareProfile::rtx5070ti_16gb());

    AutotuneBudget budget{};
    budget.max_candidates = 8;
    budget.max_tune_seconds = 30.0;
    budget.warmup_iters = 2;

    std::vector<AutotuneCandidate> space =
        generate_bounded_search_space(plan.profile, plan, contract, budget);
    assert(!space.empty());
    assert(static_cast<int>(space.size()) <= 8);
    assert(space[0] == default_candidate_for_profile(plan.profile, plan, contract));
    for (const auto& c : space) {
        assert(validate_candidate_against_contract(c, plan, contract));
    }

    assert(!budget.exhausted(3, 10.0));
    assert(budget.exhausted(8, 10.0));
    assert(budget.exhausted(3, 30.0));
}

static void test_regression_rejection_gate() {
    GpuProperties p{};
    p.sm_major = 8; p.sm_minor = 6;
    p.total_vram_bytes = MiB(6144);
    p.total_ram_bytes  = GiB(16);
    HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
    MemoryBudgetContract contract{};
    contract.apply_profile(HardwareProfile::rtx3050_6gb());

    AutotuneEvalMetrics base{42.0, 24.0, true, 4800, 7200, 8};

    // Better throughput, lower latency, valid memory & correctness -> accepted
    AutotuneEvalMetrics good{46.5, 22.0, true, 4900, 7300, 8};
    RegressionGateResult r_good = evaluate_regression_gate(base, good, plan, contract);
    assert(r_good.accepted);

    // Correctness failure -> rejected
    AutotuneEvalMetrics bad_corr = good;
    bad_corr.correctness_ok = false;
    assert(!evaluate_regression_gate(base, bad_corr, plan, contract).accepted);

    // Memory cap violation (> 5050 MiB) -> rejected
    AutotuneEvalMetrics bad_mem = good;
    bad_mem.peak_vram_mb = 5200;
    assert(!evaluate_regression_gate(base, bad_mem, plan, contract).accepted);

    // p95 latency regression (> 2%) -> rejected
    AutotuneEvalMetrics bad_lat = good;
    bad_lat.p95_latency_ms = 26.0; // +8.3%
    assert(!evaluate_regression_gate(base, bad_lat, plan, contract).accepted);

    // Throughput regression (> 1%) -> rejected
    AutotuneEvalMetrics bad_tps = good;
    bad_tps.throughput_tps = 40.0; // -4.8%
    assert(!evaluate_regression_gate(base, bad_tps, plan, contract).accepted);
}

static void test_json_cache_roundtrip_invalidation_and_overrides() {
    GpuProperties p{};
    p.sm_major = 8; p.sm_minor = 6;
    p.total_vram_bytes = MiB(6144);
    p.total_ram_bytes  = GiB(16);
    HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
    MemoryBudgetContract contract{};
    contract.apply_profile(HardwareProfile::rtx3050_6gb());

    const AutotuneIdentity id = make_base_identity();
    AutotuneCacheEntry entry{};
    entry.identity = id;
    entry.cache_key = id.compute_cache_key();
    entry.accepted = true;
    entry.tune_wall_seconds = 14.25;
    entry.candidate = default_candidate_for_profile(plan.profile, plan, contract);
    entry.candidate.pf_chunk = 512;
    entry.candidate.spec_mode = SpecMode::HYBRID;
    entry.candidate.verify_width = 6;
    entry.baseline_metrics = {40.0, 25.0, true, 4700, 7000, 8};
    entry.tuned_metrics    = {46.0, 22.5, true, 4950, 7100, 8};

    const std::string cache_path = "/dev/shm/test_zako_autotune_cache.json";
    assert(save_cache_file(cache_path, entry));

    // Exact match -> HIT
    AutotuneCacheEntry loaded{};
    CacheLoadStatus status = CacheLoadStatus::PARSE_ERROR;
    assert(load_cache_file(cache_path, id, loaded, status));
    assert(status == CacheLoadStatus::HIT);
    assert(loaded.candidate == entry.candidate);

    // Hardware mismatch -> INVALIDATED_HARDWARE
    AutotuneIdentity id_hw = id;
    id_hw.gpu_name = "NVIDIA RTX 5070 Ti";
    assert(!load_cache_file(cache_path, id_hw, loaded, status));
    assert(status == CacheLoadStatus::INVALIDATED_HARDWARE);

    // Model mismatch -> INVALIDATED_MODEL
    AutotuneIdentity id_model = id;
    id_model.weights_hash = "different_hash";
    assert(!load_cache_file(cache_path, id_model, loaded, status));
    assert(status == CacheLoadStatus::INVALIDATED_MODEL);

    // Build mismatch -> INVALIDATED_BUILD
    AutotuneIdentity id_build = id;
    id_build.git_sha = "fffffff";
    assert(!load_cache_file(cache_path, id_build, loaded, status));
    assert(status == CacheLoadStatus::INVALIDATED_BUILD);

    // ZAKO_AUTOTUNE mode parsing
    assert(parse_autotune_mode("0") == AutotuneMode::DISABLED);
    assert(parse_autotune_mode("1") == AutotuneMode::ENABLED);
    assert(parse_autotune_mode("force") == AutotuneMode::FORCE);
    assert(parse_autotune_mode(nullptr) == AutotuneMode::ENABLED);

    // Resolution precedence:
    // 1) ZAKO_AUTOTUNE=0 ignores cache
    bool used_cache = true;
    AutotuneOverrides none{};
    AutotuneCandidate c_off = resolve_effective_candidate(
        AutotuneMode::DISABLED, plan.profile, plan, contract, id, &entry, none, &used_cache);
    assert(!used_cache);
    assert(c_off.pf_chunk == 256);

    // 2) ZAKO_AUTOTUNE=1 uses valid cache
    AutotuneCandidate c_on = resolve_effective_candidate(
        AutotuneMode::ENABLED, plan.profile, plan, contract, id, &entry, none, &used_cache);
    assert(used_cache);
    assert(c_on.pf_chunk == 512);
    assert(c_on.spec_mode == SpecMode::HYBRID);

    // 3) Explicit CLI/env knob overrides ALWAYS win over cache
    AutotuneOverrides ov{};
    ov.pf_chunk = 128;
    ov.spec_mode = SpecMode::DFLASH;
    ov.verify_width = 4;
    AutotuneCandidate c_ov = resolve_effective_candidate(
        AutotuneMode::ENABLED, plan.profile, plan, contract, id, &entry, ov, &used_cache);
    assert(used_cache);
    assert(c_ov.pf_chunk == 128);
    assert(c_ov.spec_mode == SpecMode::DFLASH);
    assert(c_ov.verify_width == 4);

    // 4) ZAKO_AUTOTUNE=force ignores cache
    AutotuneCandidate c_force = resolve_effective_candidate(
        AutotuneMode::FORCE, plan.profile, plan, contract, id, &entry, none, &used_cache);
    assert(!used_cache);
    assert(c_force.pf_chunk == 256);

    std::remove(cache_path.c_str());
}

int main() {
    test_identity_and_cache_key_invalidation();
    test_profile_defaults_and_contract_caps();
    test_bounded_search_space_and_budget();
    test_regression_rejection_gate();
    test_json_cache_roundtrip_invalidation_and_overrides();
    std::printf("test_autotune: ALL PASS\n");
    return 0;
}
