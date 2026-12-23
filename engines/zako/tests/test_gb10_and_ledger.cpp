#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// alloc_ledger.hpp and engine_contracts.hpp both declare bw_contract::AllocationLedger
// (host vs engine implementations). Rename the engine one in this host-only TU so the
// shared joint-admission helper can be tested without a GPU.
#define AllocationLedger AllocationLedgerEngineContract
#include "engine_contracts.hpp"
#undef AllocationLedger
#include "gb10_backend.hpp"
#include "serve_protocol.hpp"

using namespace bw_contract;

static constexpr uint64_t kMiB = 1024ULL * 1024ULL;
static constexpr uint64_t kGiB = 1024ULL * kMiB;

static void test_alloc_ledger_caps_and_watermarks() {
    AllocationLedger ledger;
    ledger.set_tier_cap_mb(MemoryTier::VRAM, 5050);
    ledger.set_tier_cap_mb(MemoryTier::HOST_RAM, 10000);
    ledger.set_tier_cap_mb(MemoryTier::PINNED_UVA, 4096);

    assert(ledger.try_reserve(MemoryTier::VRAM, 2000 * kMiB) == AllocError::OK);
    assert(ledger.try_reserve(MemoryTier::VRAM, 5051 * kMiB) == AllocError::OVER_CAP);
    assert(ledger.try_reserve(MemoryTier::VRAM, 0) == AllocError::INVALID_SIZE);

    assert(ledger.record_alloc(MemoryTier::VRAM, "", 100 * kMiB) == AllocError::INVALID_TAG);
    assert(ledger.record_alloc(MemoryTier::VRAM, "dense", 0) == AllocError::INVALID_SIZE);

    assert(ledger.record_alloc(MemoryTier::VRAM, "dense_weights", 2000 * kMiB) == AllocError::OK);
    assert(ledger.record_alloc(MemoryTier::VRAM, "hot_experts", 2500 * kMiB) == AllocError::OK);
    assert(ledger.live_bytes(MemoryTier::VRAM) == 4500 * kMiB);
    assert(ledger.peak_bytes(MemoryTier::VRAM) == 4500 * kMiB);
    assert(ledger.headroom_bytes(MemoryTier::VRAM) == 550 * kMiB);

    // Over-cap VRAM allocation must be rejected cleanly without changing live/peak.
    assert(ledger.record_alloc(MemoryTier::VRAM, "kv_cache", 600 * kMiB) == AllocError::OVER_CAP);
    assert(ledger.live_bytes(MemoryTier::VRAM) == 4500 * kMiB);
    assert(ledger.peak_bytes(MemoryTier::VRAM) == 4500 * kMiB);
    assert(ledger.tier_stats(MemoryTier::VRAM).rejected == 1);

    // HOST_RAM cap enforcement.
    assert(ledger.record_alloc(MemoryTier::HOST_RAM, "cold_experts", 9000 * kMiB) == AllocError::OK);
    assert(ledger.record_alloc(MemoryTier::HOST_RAM, "extra_ram", 1001 * kMiB) == AllocError::OVER_CAP);
    assert(ledger.tier_stats(MemoryTier::HOST_RAM).rejected == 1);

    // Release accounting preserves peak watermarks and detects underflow/double-free.
    assert(ledger.record_free(MemoryTier::VRAM, "hot_experts", 2600 * kMiB) == AllocError::UNDERFLOW);
    assert(ledger.record_free(MemoryTier::VRAM, "hot_experts", 1000 * kMiB) == AllocError::OK);
    assert(ledger.live_bytes(MemoryTier::VRAM) == 3500 * kMiB);
    assert(ledger.peak_bytes(MemoryTier::VRAM) == 4500 * kMiB);
    assert(ledger.tag_stats(MemoryTier::VRAM, "hot_experts").live_bytes == 1500 * kMiB);
    assert(ledger.tag_stats(MemoryTier::VRAM, "hot_experts").peak_bytes == 2500 * kMiB);

    assert(ledger.release_tag(MemoryTier::VRAM, "hot_experts") == AllocError::OK);
    assert(ledger.release_tag(MemoryTier::VRAM, "hot_experts") == AllocError::DOUBLE_FREE);
    assert(ledger.record_free(MemoryTier::VRAM, "nonexistent", 10) == AllocError::DOUBLE_FREE);
    assert(ledger.live_bytes(MemoryTier::VRAM) == 2000 * kMiB);
    assert(ledger.peak_bytes(MemoryTier::VRAM) == 4500 * kMiB);

    // JSON and text telemetry formatting.
    const std::string json = ledger.format_json(true);
    assert(json.find("\"total_live_mb\":") != std::string::npos);
    assert(json.find("\"vram\":") != std::string::npos);
    assert(json.find("\"dense_weights\":") != std::string::npos);
    assert(json.find("\"rejected\":1") != std::string::npos);

    const std::string text = ledger.format_text();
    assert(text.find("alloc_ledger") != std::string::npos);
    assert(text.find("vram=") != std::string::npos);
    assert(text.find("host_ram=") != std::string::npos);
}

static void test_gb10_vs_discrete_placement() {
    // 1) GB10 Grace-Blackwell sm_121 (128 GiB coherent unified memory).
    GpuProperties gb10{};
    gb10.sm_major                  = 12;
    gb10.sm_minor                  = 1;
    gb10.total_vram_bytes          = 128ULL * kGiB;
    gb10.total_ram_bytes           = 128ULL * kGiB;
    gb10.integrated                = true;
    gb10.concurrent_managed_access = true;
    gb10.pageable_memory_access    = true;

    const HardwareCapabilityPlan gb10_hw = build_hardware_capability_plan(gb10);
    assert(gb10_hw.profile == BackendProfile::GB10_UNIFIED_MEMORY);
    assert(gb10_hw.use_unified_memory);
    assert(gb10_hw.skip_pcie_staging);
    assert(gb10_hw.vram_cap_mb >= 30720);
    assert(gb10_hw.ram_cap_mb == gb10_hw.vram_cap_mb);
    assert(gb10_hw.default_vram_mb >= 28672);
    assert(gb10_hw.max_cpu_threads >= 8);
    assert(gb10_hw.kv_tier == KvTierDefault::Q8_0_UNIFIED_ZERO_COPY);

    // 35B MoE model (~20 GiB experts + 2 GiB dense + 4 GiB KV + 256 MiB scratch = 26.25 GiB) fits 100% zero-copy within 30 GiB cap!
    const UnifiedPlacementPlan gb10_place = build_unified_placement_plan(
        gb10_hw, 20ULL * kGiB, 4ULL * kGiB, 2ULL * kGiB, 256ULL * kMiB);
    assert(gb10_place.zero_copy_resident);
    assert(!gb10_place.split_experts_vram_uva);
    assert(gb10_place.pcie_staging_bytes == 0);
    assert(gb10_place.expert_placement_tier == MemoryTier::UNIFIED_MANAGED);
    assert(gb10_place.kv_placement_tier == MemoryTier::UNIFIED_MANAGED);
    assert(gb10_place.unified_pool_cap_bytes == static_cast<uint64_t>(gb10_hw.vram_cap_mb) * kMiB);
    assert(gb10_place.fits_within_cap);
    assert(gb10_place.resident_expert_bytes == 20ULL * kGiB);
    assert(gb10_place.overflow_expert_bytes == 0);
    assert(std::fabs(gb10_place.expert_resident_fraction - 1.0) < 1e-9);

    // Over-cap GB10 request (> unified cap) must fail closed!
    const uint64_t over_exp = gb10_place.unified_pool_cap_bytes + 4ULL * kGiB;
    const UnifiedPlacementPlan gb10_over = build_unified_placement_plan(
        gb10_hw, over_exp, 4ULL * kGiB, 2ULL * kGiB, 256ULL * kMiB);
    assert(gb10_over.zero_copy_resident);
    assert(!gb10_over.fits_within_cap);
    assert(gb10_over.resident_expert_bytes < over_exp);
    assert(gb10_over.overflow_expert_bytes > 0);

    // 2) Discrete Ampere sm_86 (RTX 3050 6GB + 16GB RAM).
    GpuProperties amp{};
    amp.sm_major         = 8;
    amp.sm_minor         = 6;
    amp.total_vram_bytes = 6ULL * kGiB;
    amp.total_ram_bytes  = 16ULL * kGiB;
    const HardwareCapabilityPlan amp_hw = build_hardware_capability_plan(amp);
    assert(amp_hw.profile == BackendProfile::AMPERE_SM86_DISCRETE);

    const UnifiedPlacementPlan amp_place = build_unified_placement_plan(
        amp_hw, 8ULL * kGiB, 512ULL * kMiB, 1ULL * kGiB, 256ULL * kMiB);
    assert(!amp_place.zero_copy_resident);
    assert(amp_place.split_experts_vram_uva);
    assert(amp_place.pcie_staging_bytes > 0);
    assert(amp_place.expert_placement_tier == MemoryTier::VRAM);
    assert(amp_place.overflow_expert_bytes > 0);
    assert(amp_place.expert_resident_fraction < 1.0);

    // 3) Discrete Blackwell sm_120 (RTX 5070 Ti 16GB + 32GB RAM).
    GpuProperties bw{};
    bw.sm_major         = 12;
    bw.sm_minor         = 0;
    bw.total_vram_bytes = 16ULL * kGiB;
    bw.total_ram_bytes  = 32ULL * kGiB;
    const HardwareCapabilityPlan bw_hw = build_hardware_capability_plan(bw);
    assert(bw_hw.profile == BackendProfile::BLACKWELL_SM120_DISCRETE);

    const UnifiedPlacementPlan bw_place = build_unified_placement_plan(
        bw_hw, 12ULL * kGiB, 2ULL * kGiB, 2ULL * kGiB, 256ULL * kMiB);
    assert(!bw_place.zero_copy_resident);
    assert(bw_place.split_experts_vram_uva);
    assert(bw_place.pcie_staging_bytes > 0);
    assert(bw_place.fits_within_cap);
    assert(bw_place.resident_expert_bytes > amp_place.resident_expert_bytes);
}

static void test_unified_memory_allocator_host_mock() {
    GpuProperties gb10{};
    gb10.sm_major               = 12;
    gb10.sm_minor               = 1;
    gb10.total_vram_bytes       = 16ULL * kGiB;
    gb10.total_ram_bytes        = 16ULL * kGiB;
    gb10.integrated             = true;
    gb10.pageable_memory_access = true;

    AllocationLedger ledger;
    ledger.configure_from_plan(build_hardware_capability_plan(gb10));
    // Tighten cap to 8 MiB for lightweight host CI allocation test (<500 MiB RAM).
    ledger.set_tier_cap_mb(MemoryTier::UNIFIED_MANAGED, 8);
    ledger.set_unified_pool_cap_mb(8);

    UnifiedMemoryAllocator alloc(ledger, 0);
    UnifiedBuffer experts_buf{};
    assert(alloc.allocate("gb10_experts", 4 * kMiB, experts_buf, true, true) == AllocError::OK);
    assert(experts_buf.ptr != nullptr);
    assert(experts_buf.is_managed);
    assert(experts_buf.advised_gpu);
    assert(experts_buf.advised_cpu);
    assert(ledger.live_bytes(MemoryTier::UNIFIED_MANAGED) == 4 * kMiB);

    // Touch buffer to prove real host allocation works cleanly.
    std::memset(experts_buf.ptr, 0x5A, 4096);
    assert(static_cast<unsigned char*>(experts_buf.ptr)[0] == 0x5A);

    assert(alloc.advise(experts_buf, MemAdviseHint::SET_READ_MOSTLY));
    assert(experts_buf.read_mostly);
    assert(alloc.prefetch_to_gpu(experts_buf));
    assert(alloc.prefetch_to_cpu(experts_buf));
    assert(alloc.prefetch_gpu_calls() == 1);
    assert(alloc.prefetch_cpu_calls() == 1);

    // Exceeding 8 MiB unified cap must fail BEFORE allocation.
    UnifiedBuffer over_buf{};
    assert(alloc.allocate("gb10_kv_overflow", 5 * kMiB, over_buf) == AllocError::OVER_CAP);
    assert(over_buf.ptr == nullptr);
    assert(ledger.live_bytes(MemoryTier::UNIFIED_MANAGED) == 4 * kMiB);
    assert(ledger.tier_stats(MemoryTier::UNIFIED_MANAGED).rejected == 1);

    // Freeing releases live bytes while preserving peak watermark.
    assert(alloc.free(experts_buf) == AllocError::OK);
    assert(experts_buf.ptr == nullptr);
    assert(alloc.free(experts_buf) == AllocError::DOUBLE_FREE);
    assert(ledger.live_bytes(MemoryTier::UNIFIED_MANAGED) == 0);
    assert(ledger.peak_bytes(MemoryTier::UNIFIED_MANAGED) == 4 * kMiB);
}

static void test_serve_protocol_parsing() {
    ServeRequest req{};

    // Empty / whitespace / CRLF lines.
    assert(parse_serve_stdin_line("   \r\n", req) == ServeParseError::OK);
    assert(req.kind == ServeCommandKind::EMPTY);

    // QUIT.
    assert(parse_serve_stdin_line("QUIT\r\n", req) == ServeParseError::OK);
    assert(req.kind == ServeCommandKind::QUIT);

    // PING with and without payload.
    assert(parse_serve_stdin_line("PING", req) == ServeParseError::OK);
    assert(req.kind == ServeCommandKind::PING);
    assert(req.ping_payload.empty());

    assert(parse_serve_stdin_line("PING health-42\r\n", req) == ServeParseError::OK);
    assert(req.kind == ServeCommandKind::PING);
    assert(req.ping_payload == "health-42");

    // FREEZE_RESIDENCY.
    assert(parse_serve_stdin_line("FREEZE_RESIDENCY 1", req) == ServeParseError::OK);
    assert(req.kind == ServeCommandKind::FREEZE_RESIDENCY && req.freeze_residency);
    assert(parse_serve_stdin_line("FREEZE_RESIDENCY 0", req) == ServeParseError::OK);
    assert(req.kind == ServeCommandKind::FREEZE_RESIDENCY && !req.freeze_residency);
    assert(parse_serve_stdin_line("FREEZE_RESIDENCY maybe", req) == ServeParseError::MALFORMED_FREEZE);

    // Full GEN with default stops and all sampling fields.
    assert(parse_serve_stdin_line(
        "GEN hybrid 256 - 151644,872,198,271 temp=0.7 top_p=0.95 top_k=40 min_p=0.05 pres=0.1 freq=0.2 rep=1.15 seed=123456789 structured=1\r\n",
        req) == ServeParseError::OK);
    assert(req.kind == ServeCommandKind::GEN);
    assert(req.mode == "hybrid");
    assert(req.max_new == 256);
    assert(req.use_default_stops);
    assert(req.stop_ids.empty());
    assert(req.prompt_ids.size() == 4);
    assert(req.prompt_ids[0] == 151644 && req.prompt_ids[3] == 271);
    assert(std::fabs(req.sampling.temperature - 0.7f) < 1e-5f);
    assert(std::fabs(req.sampling.top_p - 0.95f) < 1e-5f);
    assert(req.sampling.top_k == 40);
    assert(std::fabs(req.sampling.min_p - 0.05f) < 1e-5f);
    assert(std::fabs(req.sampling.presence_penalty - 0.1f) < 1e-5f);
    assert(std::fabs(req.sampling.frequency_penalty - 0.2f) < 1e-5f);
    assert(std::fabs(req.sampling.repetition_penalty - 1.15f) < 1e-5f);
    assert(req.sampling.seed == 123456789ULL);
    assert(req.sampling.structured);

    // Custom stop CSV.
    assert(parse_serve_stdin_line("GEN nospec 64 151645,151643 10,20,30", req) == ServeParseError::OK);
    assert(!req.use_default_stops);
    assert(req.stop_ids.size() == 2 && req.stop_ids[0] == 151645 && req.stop_ids[1] == 151643);
    assert(req.prompt_ids.size() == 3 && req.prompt_ids[2] == 30);

    // Edge cases & error rejections.
    assert(parse_serve_stdin_line("NOPE 1 2 3", req) == ServeParseError::UNKNOWN_COMMAND);
    assert(parse_serve_stdin_line("GEN nospec 64 -", req) == ServeParseError::MALFORMED_GEN);
    assert(parse_serve_stdin_line("GEN nospec 0 - 1,2", req) == ServeParseError::INVALID_MAX_NEW);
    assert(parse_serve_stdin_line("GEN nospec -10 - 1,2", req) == ServeParseError::INVALID_MAX_NEW);
    assert(parse_serve_stdin_line("GEN nospec abc - 1,2", req) == ServeParseError::INVALID_MAX_NEW);
    assert(parse_serve_stdin_line("GEN nospec 16 1,,2 10,20", req) == ServeParseError::INVALID_STOPS_CSV);
    assert(parse_serve_stdin_line("GEN nospec 16 - 10,,20", req) == ServeParseError::INVALID_PROMPT_CSV);
    assert(parse_serve_stdin_line("GEN nospec 16 - 10,abc", req) == ServeParseError::INVALID_PROMPT_CSV);
    assert(parse_serve_stdin_line("GEN nospec 16 - -5,10", req) == ServeParseError::INVALID_PROMPT_CSV);
    assert(parse_serve_stdin_line("GEN nospec 16 - 10,20 temp=nan", req) == ServeParseError::INVALID_KV_PARAM);
    assert(parse_serve_stdin_line("GEN nospec 16 - 10,20 top_p=1.5", req) == ServeParseError::INVALID_KV_PARAM);
    assert(parse_serve_stdin_line("GEN nospec 16 - 10,20 badparam", req) == ServeParseError::INVALID_KV_PARAM);
    assert(parse_serve_stdin_line("GEN nospec 16 - 10,20 unknown=5", req) == ServeParseError::INVALID_KV_PARAM);

    // Spec mode normalization.
    std::string norm;
    assert(normalize_spec_mode("auto", "hybrid", norm) && norm == "hybrid");
    assert(normalize_spec_mode("dflash", "nospec", norm) && norm == "dflash2");
    assert(normalize_spec_mode("hybrid-copy", "nospec", norm) && norm == "hybrid-copy");
    assert(!normalize_spec_mode("bogus_mode", "nospec", norm));
}

static void test_alloc_ledger_tier_bounds_check() {
    AllocationLedger ledger;
    const MemoryTier oob_tiers[] = {
        MemoryTier::COUNT,
        static_cast<MemoryTier>(99),
    };
    for (MemoryTier bad : oob_tiers) {
        ledger.set_tier_cap_bytes(bad, 1024);
        assert(ledger.try_reserve(bad, 128) == AllocError::INVALID_TIER);
        assert(ledger.record_alloc(bad, "bad_tag", 128) == AllocError::INVALID_TIER);
        assert(ledger.record_free(bad, "bad_tag", 128) == AllocError::INVALID_TIER);
        assert(ledger.release_tag(bad, "bad_tag") == AllocError::INVALID_TIER);
        assert(ledger.live_bytes(bad) == 0);
        assert(ledger.peak_bytes(bad) == 0);
        assert(ledger.cap_bytes(bad) == 0);
        assert(ledger.headroom_bytes(bad) == 0);
        assert(ledger.tier_stats(bad).live_bytes == 0);
        assert(ledger.tag_stats(bad, "bad_tag").live_bytes == 0);
    }
    assert(std::strcmp(alloc_error_name(AllocError::INVALID_TIER), "invalid_tier") == 0);
}

static void test_int4_uva_overflow_kv_placement() {
    GpuProperties amp{};
    amp.sm_major         = 8;
    amp.sm_minor         = 6;
    amp.total_vram_bytes = 6ULL * kGiB;
    amp.total_ram_bytes  = 16ULL * kGiB;
    const HardwareCapabilityPlan amp_hw = build_hardware_capability_plan(amp);
    assert(amp_hw.kv_tier == KvTierDefault::INT4_UVA_OVERFLOW);

    const uint64_t dense   = 1ULL * kGiB;
    const uint64_t kv      = 2ULL * kGiB;
    const uint64_t scratch = 256ULL * kMiB;
    const uint64_t staging = 256ULL * kMiB;
    const uint64_t experts = 8ULL * kGiB;

    const UnifiedPlacementPlan plan = build_unified_placement_plan(
        amp_hw, experts, kv, dense, scratch, staging);
    assert(plan.kv_placement_tier == MemoryTier::PINNED_UVA);

    // KV must NOT be charged to fixed_vram when kv_tier == INT4_UVA_OVERFLOW.
    const uint64_t vram_cap_bytes = static_cast<uint64_t>(amp_hw.vram_cap_mb) * kMiB;
    const uint64_t expected_avail = vram_cap_bytes - (dense + scratch + staging);
    assert(plan.resident_expert_bytes == expected_avail);
    assert(plan.overflow_expert_bytes == experts - expected_avail);
    assert(plan.fits_within_cap);

    // Oversized UVA KV exceeding ram_cap must fail fits_within_cap.
    const UnifiedPlacementPlan over_kv = build_unified_placement_plan(
        amp_hw, experts, 12ULL * kGiB, dense, scratch, staging);
    assert(over_kv.kv_placement_tier == MemoryTier::PINNED_UVA);
    assert(!over_kv.fits_within_cap);
}

static void test_unified_allocator_free_on_ledger_error_and_atomics() {
    AllocationLedger ledger;
    ledger.set_tier_cap_mb(MemoryTier::UNIFIED_MANAGED, 64);
    ledger.set_unified_pool_cap_mb(64);
    UnifiedMemoryAllocator alloc(ledger, 0);

    // 1) Free must release underlying pointer and clear buf even when ledger_.record_free fails.
    UnifiedBuffer buf{};
    assert(alloc.allocate("leak_guard", 1 * kMiB, buf, false, false) == AllocError::OK);
    assert(buf.ptr != nullptr);
    ledger.reset(); // Force record_free to return DOUBLE_FREE
    assert(alloc.free(buf) == AllocError::DOUBLE_FREE);
    assert(buf.ptr == nullptr);
    assert(buf.bytes == 0);
    assert(alloc.free_calls() == 1);
    assert(alloc.free(buf) == AllocError::DOUBLE_FREE);
    assert(alloc.free_calls() == 1);

    // 2) Concurrent alloc/free across 4 threads exercises atomic counters safely.
    constexpr int kThreads = 4;
    constexpr int kIters   = 50;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&alloc, t]() {
            const std::string tag = "thr_" + std::to_string(t);
            for (int i = 0; i < kIters; ++i) {
                UnifiedBuffer b{};
                assert(alloc.allocate(tag, 4096, b, false, false) == AllocError::OK);
                assert(alloc.free(b) == AllocError::OK);
            }
        });
    }
    for (auto& w : workers) w.join();
    assert(alloc.alloc_calls() == 1 + static_cast<uint64_t>(kThreads * kIters));
    assert(alloc.free_calls()  == 1 + static_cast<uint64_t>(kThreads * kIters));
    assert(ledger.live_bytes(MemoryTier::UNIFIED_MANAGED) == 0);
}


static void test_serve_protocol_think_temperature_phase_split() {
    ServeRequest req{};

    // 1) Parse phase-split think_temp + in_think + min_p=0.0.
    assert(parse_serve_stdin_line(
        "GEN nospec 128 - 248045,74455,198,248068,198 temp=0.7 top_p=0.95 top_k=20 min_p=0.0 think_temp=1.0 in_think=1\r\n",
        req) == ServeParseError::OK);
    assert(std::fabs(req.sampling.temperature - 0.7f) < 1e-5f);
    assert(std::fabs(req.sampling.top_p - 0.95f) < 1e-5f);
    assert(req.sampling.top_k == 20);
    assert(std::fabs(req.sampling.min_p - 0.0f) < 1e-5f);
    assert(std::fabs(req.sampling.think_temperature - 1.0f) < 1e-5f);
    assert(req.sampling.start_in_think == 1);

    // 2) Phase transition: inside <think> -> think_temperature (1.0), after </think> -> temperature (0.7).
    bool in_think = req.sampling.detect_in_think_from_prompt(req.prompt_ids);
    assert(in_think == true);
    assert(std::fabs(req.sampling.effective_temperature(in_think) - 1.0f) < 1e-5f);

    // Emitting a normal token keeps in_think=true.
    req.sampling.update_think_state(in_think, 9707);
    assert(in_think == true);
    assert(std::fabs(req.sampling.effective_temperature(in_think) - 1.0f) < 1e-5f);

    // Emitting </think> (248069) transitions immediately to answer temperature (0.7).
    req.sampling.update_think_state(in_think, 248069);
    assert(in_think == false);
    assert(std::fabs(req.sampling.effective_temperature(in_think) - 0.7f) < 1e-5f);

    // 3) Auto-detection from prompt tokens when in_think is omitted (-1).
    ServeRequest req_auto{};
    assert(parse_serve_stdin_line(
        "GEN nospec 64 - 10,248068,20 temp=0.0 think_temp=1.0",
        req_auto) == ServeParseError::OK);
    assert(req_auto.sampling.start_in_think == -1);
    bool auto_state = req_auto.sampling.detect_in_think_from_prompt(req_auto.prompt_ids);
    assert(auto_state == true);
    assert(std::fabs(req_auto.sampling.effective_temperature(auto_state) - 1.0f) < 1e-5f);
    req_auto.sampling.update_think_state(auto_state, 248069);
    assert(auto_state == false);
    assert(std::fabs(req_auto.sampling.effective_temperature(auto_state) - 0.0f) < 1e-5f);

    // Closed <think>...</think> in prompt -> starts outside think.
    std::vector<int64_t> closed_prompt = {10, 248068, 20, 248069, 30};
    assert(req_auto.sampling.detect_in_think_from_prompt(closed_prompt) == false);

    // 4) Validation rejects negative think_temp or invalid in_think.
    assert(parse_serve_stdin_line("GEN nospec 16 - 1,2 think_temp=-0.1", req) == ServeParseError::INVALID_KV_PARAM);
    assert(parse_serve_stdin_line("GEN nospec 16 - 1,2 in_think=2", req) == ServeParseError::INVALID_KV_PARAM);
}

static void test_joint_kv_state_admission() {
    using A = bw_contract::AllocationLedgerEngineContract;
    A::JointAdmissionInputs in{};
    in.kv_slot_page_limit           = 1024;
    in.kv_total_capacity_pages      = 256;
    in.kv_unreserved_pages          = 256;
    in.kv_free_and_expandable_pages = 256;
    in.allocated_state_slots        = 8;
    in.kv_reserve_pages             = 4;
    in.kv_prompt_pages              = 1;

    // Burst admission: KV plentiful, state lanes fill up -> wait, never impossible.
    for (int occupied = 0; occupied <= 8; ++occupied) {
        in.occupied_state_slots = occupied;
        const auto d = A::check_joint_admission(in);
        assert(d == (occupied < 8 ? A::JointAdmission::ADMIT : A::JointAdmission::WAIT));
    }

    // Exhaustion: full state with plentiful KV.
    in.occupied_state_slots = 8;
    in.kv_reserve_pages = 1;
    assert(A::check_joint_admission(in) == A::JointAdmission::WAIT);

    // Nonpositive lane capacity waits instead of disabling the bound.
    in.allocated_state_slots = 0;
    in.occupied_state_slots = 0;
    assert(A::check_joint_admission(in) == A::JointAdmission::WAIT);
    in.allocated_state_slots = -1;
    assert(A::check_joint_admission(in) == A::JointAdmission::WAIT);

    // Over-occupancy is a wait, not a lane shrink.
    in.allocated_state_slots = 8;
    in.occupied_state_slots = 9;
    assert(A::check_joint_admission(in) == A::JointAdmission::WAIT);

    // Reverse: state plentiful, KV reservation exceeds unreserved capacity.
    in.occupied_state_slots = 0;
    in.kv_unreserved_pages = 100;
    in.kv_reserve_pages = 200;
    assert(A::check_joint_admission(in) == A::JointAdmission::WAIT);
    // Released reservation capacity -> admit.
    in.kv_unreserved_pages = 200;
    assert(A::check_joint_admission(in) == A::JointAdmission::ADMIT);

    // Idle prompt larger than the logical or physical capacity can never fit.
    in.kv_reserve_pages = 1;
    in.kv_prompt_pages = 1025;
    assert(A::check_joint_admission(in) == A::JointAdmission::IMPOSSIBLE);
    in.kv_slot_page_limit = 4096;
    in.kv_prompt_pages = 257;
    in.kv_unreserved_pages = 300;
    in.kv_free_and_expandable_pages = 300;
    assert(A::check_joint_admission(in) == A::JointAdmission::IMPOSSIBLE);

    // With an occupant the same shortage waits for release instead of spinning idle.
    in.occupied_state_slots = 1;
    in.kv_unreserved_pages = 100;
    in.kv_free_and_expandable_pages = 100;
    assert(A::check_joint_admission(in) == A::JointAdmission::WAIT);

    // Invalid negative counts cannot manufacture an impossible verdict.
    in.kv_reserve_pages = -1;
    in.kv_prompt_pages = -1;
    in.occupied_state_slots = -1;
    in.allocated_state_slots = 8;
    assert(A::check_joint_admission(in) == A::JointAdmission::ADMIT);
}

int main() {
    test_alloc_ledger_caps_and_watermarks();
    test_alloc_ledger_tier_bounds_check();
    test_joint_kv_state_admission();
    test_gb10_vs_discrete_placement();
    test_int4_uva_overflow_kv_placement();
    test_unified_memory_allocator_host_mock();
    test_unified_allocator_free_on_ledger_error_and_atomics();
    test_serve_protocol_parsing();
    test_serve_protocol_think_temperature_phase_split();
    std::printf("ALL GB10, ALLOC_LEDGER & SERVE_PROTOCOL TESTS PASSED!\n");
    return 0;
}
