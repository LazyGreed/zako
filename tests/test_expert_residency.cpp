#include "expert_residency.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace bw_contract;

static constexpr uint64_t MiB(uint64_t n) { return n * 1024ULL * 1024ULL; }
static constexpr uint64_t GiB(uint64_t n) { return n * 1024ULL * 1024ULL * 1024ULL; }

static void test_policy_parsing_and_caps() {
    bool ok = false;
    assert(parse_residency_policy(nullptr, &ok) == ResidencyPolicy::STATIC_ROUTING_RANKED && ok);
    assert(parse_residency_policy("", &ok) == ResidencyPolicy::STATIC_ROUTING_RANKED && ok);
    assert(parse_residency_policy("static", &ok) == ResidencyPolicy::STATIC_ROUTING_RANKED && ok);
    assert(parse_residency_policy("adaptive_lru", &ok) == ResidencyPolicy::ADAPTIVE_LRU && ok);
    assert(parse_residency_policy("adaptive-lfu", &ok) == ResidencyPolicy::ADAPTIVE_LFU && ok);
    assert(parse_residency_policy("ADAPTIVE_PREFETCH", &ok) == ResidencyPolicy::ADAPTIVE_PREFETCH && ok);
    assert(parse_residency_policy("gb10_unified_pool", &ok) == ResidencyPolicy::GB10_UNIFIED_POOL && ok);
    assert(parse_residency_policy("bogus_policy", &ok) == ResidencyPolicy::STATIC_ROUTING_RANKED && !ok);

    // Authoritative caps from hw_detect plans
    GpuProperties p3050{};
    p3050.sm_major = 8; p3050.sm_minor = 6;
    p3050.total_vram_bytes = MiB(6144); p3050.total_ram_bytes = GiB(16);
    auto cfg3050 = ResidencyConfig::from_hardware_plan(build_hardware_capability_plan(p3050));
    assert(cfg3050.vram_cap_bytes <= MiB(5050));
    assert(cfg3050.rss_cap_bytes <= MiB(10000));
    assert(cfg3050.max_cpu_threads == 8);
    assert(!cfg3050.unified_memory);

    GpuProperties p5070{};
    p5070.sm_major = 12; p5070.sm_minor = 0;
    p5070.total_vram_bytes = MiB(16303); p5070.total_ram_bytes = GiB(32);
    auto cfg5070 = ResidencyConfig::from_hardware_plan(build_hardware_capability_plan(p5070));
    assert(cfg5070.vram_cap_bytes == MiB(11412));
    assert(cfg5070.rss_cap_bytes == MiB(10000));
    assert(cfg5070.max_cpu_threads == 12);
    assert(!cfg5070.unified_memory);

    GpuProperties pgb10{};
    pgb10.sm_major = 12; pgb10.sm_minor = 1;
    pgb10.total_vram_bytes = GiB(128); pgb10.total_ram_bytes = GiB(128);
    pgb10.integrated = true; pgb10.concurrent_managed_access = true; pgb10.pageable_memory_access = true;
    auto cfggb10 = ResidencyConfig::from_hardware_plan(build_hardware_capability_plan(pgb10));
    assert(cfggb10.vram_cap_bytes == MiB(30720));
    assert(cfggb10.rss_cap_bytes == MiB(30720));
    assert(cfggb10.max_cpu_threads == 8);
    assert(cfggb10.unified_memory);
}

static void test_static_policy_and_reuse_distance() {
    ResidencyConfig cfg = ResidencyConfig::rtx3050_6gb(ResidencyPolicy::STATIC_ROUTING_RANKED);
    cfg.num_layers = 4;
    cfg.experts_per_layer = 32;
    cfg.expert_bytes = MiB(10);
    cfg.vram_cap_bytes = MiB(160); // 4 experts/layer in VRAM
    cfg.rss_cap_bytes  = MiB(320); // 8 experts/layer in RAM, rest in NVMe

    // Rank experts 0..3 highest
    std::vector<std::vector<uint32_t>> counts(4, std::vector<uint32_t>(32, 1));
    for (int l = 0; l < 4; ++l) {
        for (int e = 0; e < 4; ++e) counts[l][e] = 100 - e;
    }

    ExpertResidencyManager mgr;
    assert(mgr.init(cfg, counts));
    assert(mgr.active_policy() == ResidencyPolicy::STATIC_ROUTING_RANKED);
    assert(!mgr.fallback_triggered());
    assert(mgr.expert_tier(0, 0) == ExpertTier::VRAM);
    assert(mgr.expert_tier(0, 5) == ExpertTier::HOST_RAM);
    assert(mgr.expert_tier(0, 20) == ExpertTier::NVME);

    // Access pattern with known reuse distances on layer 0: 0, 1, 0 (dist=1), 20, 0 (dist=1)
    mgr.record_route(0, 0, 1, 50.0);  // cold, VRAM hit
    mgr.record_route(0, 1, 2, 50.0);  // cold, VRAM hit
    mgr.record_route(0, 0, 3, 50.0);  // reuse dist=1, VRAM hit
    mgr.record_route(0, 20, 4, 50.0); // cold, NVMe hit
    mgr.record_route(0, 0, 5, 50.0);  // reuse dist=1, VRAM hit

    auto snap = mgr.snapshot();
    assert(snap.total_accesses == 5);
    assert(snap.vram_hits == 4);
    assert(snap.nvme_hits == 1);
    assert(snap.admissions == 0 && snap.evictions == 0);
    assert(snap.reuse_hist.cold_misses == 3);
    assert(snap.reuse_hist.reuse_samples == 2);
    assert(snap.reuse_hist.counts[0] == 2); // bucket "0-1"
    assert(std::fabs(snap.reuse_hist.mean_distance() - 1.0) < 1e-6);
    assert(snap.overlapped_us > 0.0);
    assert(snap.nvme_bytes_moved == MiB(10));
}

static void test_adaptive_lru_and_lfu_locality() {
    // Phase-shift workload: static ranked 0..3 hot, but runtime routes 10..13 repeatedly.
    auto run_policy = [](ResidencyPolicy pol) {
        ResidencyConfig cfg = ResidencyConfig::rtx5070ti_16gb(pol);
        cfg.num_layers = 2;
        cfg.experts_per_layer = 32;
        cfg.expert_bytes = MiB(8);
        cfg.vram_cap_bytes = MiB(64);  // 4 experts/layer in VRAM
        cfg.rss_cap_bytes  = MiB(128); // 8 experts/layer in RAM
        cfg.eval_window_steps = 128;
        cfg.hysteresis_windows = 3;

        ExpertResidencyManager mgr;
        assert(mgr.init(cfg));

        for (uint64_t step = 0; step < 80; ++step) {
            int e = 10 + static_cast<int>(step % 4);
            mgr.record_route(0, e, step, 200.0);
        }
        return mgr.snapshot();
    };

    auto s_static = run_policy(ResidencyPolicy::STATIC_ROUTING_RANKED);
    auto s_lru    = run_policy(ResidencyPolicy::ADAPTIVE_LRU);
    auto s_lfu    = run_policy(ResidencyPolicy::ADAPTIVE_LFU);

    assert(s_static.vram_hits == 0);
    assert(s_lru.vram_hit_rate() > 0.90);
    assert(s_lfu.vram_hit_rate() > 0.85);
    assert(s_lru.admissions >= 4 && s_lru.evictions >= 4);
    assert(s_lru.ledger_vram_peak_bytes <= MiB(64));
    assert(s_lru.ledger_ram_peak_bytes <= MiB(128));
    assert(s_lfu.ledger_vram_peak_bytes <= MiB(64));
    assert(s_lfu.ledger_ram_peak_bytes <= MiB(128));
}

static void test_adaptive_prefetch() {
    ResidencyConfig cfg = ResidencyConfig::rtx5070ti_16gb(ResidencyPolicy::ADAPTIVE_PREFETCH);
    cfg.num_layers = 1;
    cfg.experts_per_layer = 32;
    cfg.expert_bytes = MiB(8);
    cfg.vram_cap_bytes = MiB(32);  // 4 VRAM slots
    cfg.rss_cap_bytes  = MiB(128);
    cfg.eval_window_steps = 256;
    cfg.max_promotions_per_step = 2;

    ExpertResidencyManager mgr;
    assert(mgr.init(cfg));

    // Repeating sequence of 6 experts (> 4 VRAM slots) so transition predictor learns A->B
    const int seq[6] = {10, 11, 12, 13, 14, 15};
    for (uint64_t step = 0; step < 120; ++step) {
        mgr.record_route(0, seq[step % 6], step, 500.0);
    }

    auto snap = mgr.snapshot();
    assert(snap.prefetch_issued > 0);
    assert(snap.prefetch_hits > 0);
    assert(snap.overlapped_us > 0.0);
    assert(snap.ledger_vram_peak_bytes <= MiB(32));
}

static void test_gb10_unified_memory_path() {
    ResidencyConfig cfg = ResidencyConfig::gb10_30gb(ResidencyPolicy::GB10_UNIFIED_POOL);
    cfg.num_layers = 4;
    cfg.experts_per_layer = 64;
    cfg.expert_bytes = MiB(64);
    cfg.reserved_vram_bytes = MiB(4096); // 4 GiB reserved -> 26,624 MiB for unified experts

    ExpertResidencyManager mgr;
    assert(mgr.init(cfg));
    assert(mgr.active_policy() == ResidencyPolicy::GB10_UNIFIED_POOL);
    assert(!mgr.fallback_triggered());

    // Access experts across all layers including NVMe-resident ones
    for (uint64_t step = 0; step < 200; ++step) {
        int l = static_cast<int>(step % 4);
        int e = static_cast<int>((step * 7) % 64);
        mgr.record_route(l, e, step, 100.0);
    }

    auto snap = mgr.snapshot();
    assert(snap.unified_memory);
    assert(snap.pcie_bytes_moved == 0); // Zero discrete PCIe staging on GB10!
    assert(snap.ledger_unified_peak_bytes <= MiB(30720));
    assert(snap.ledger_total_live_bytes <= MiB(30720));
    assert(snap.unified_hits > 0);

    // Requesting GB10_UNIFIED_POOL on discrete RTX 3050 must safely fall back to static
    ResidencyConfig bad_cfg = ResidencyConfig::rtx3050_6gb(ResidencyPolicy::GB10_UNIFIED_POOL);
    bad_cfg.num_layers = 2;
    bad_cfg.experts_per_layer = 16;
    bad_cfg.expert_bytes = MiB(8);
    ExpertResidencyManager bad_mgr;
    assert(bad_mgr.init(bad_cfg));
    assert(bad_mgr.active_policy() == ResidencyPolicy::STATIC_ROUTING_RANKED);
    assert(bad_mgr.fallback_triggered());
    assert(bad_mgr.fallback_reason() == "gb10_unified_unsupported_on_discrete");
}

static void test_worst_case_burst_cap_enforcement_and_ledger_vs_observed() {
    // Worst-case RTX 3050 burst & long-context reserved memory load
    ResidencyConfig cfg = ResidencyConfig::rtx3050_6gb(ResidencyPolicy::ADAPTIVE_LRU);
    cfg.num_layers = 40;
    cfg.experts_per_layer = 256;
    cfg.expert_bytes = MiB(2);
    cfg.reserved_vram_bytes = MiB(3800); // Heavy long-context KV + dense weights
    cfg.reserved_rss_bytes  = MiB(5000); // Heavy host RSS baseline
    cfg.cap_guard_ratio     = 0.96;

    ExpertResidencyManager mgr;
    assert(mgr.init(cfg));

    // Burst across all 40 layers, 8 experts/layer for 64 tokens
    for (uint64_t tok = 0; tok < 64; ++tok) {
        for (int l = 0; l < 40; ++l) {
            int topk[8];
            for (int k = 0; k < 8; ++k) {
                topk[k] = static_cast<int>((tok * 13 + l * 7 + k * 29) % 256);
            }
            mgr.record_layer_routes(l, topk, 8, tok, 25.0);
        }
    }

    // Verify hard cap NEVER exceeded in ledger
    auto snap1 = mgr.snapshot();
    assert(snap1.ledger_vram_peak_bytes <= MiB(5050));
    assert(snap1.ledger_ram_peak_bytes <= MiB(10000));
    assert(snap1.observed_vram_bytes == 0); // Strictly separated from ledger
    assert(snap1.observed_rss_bytes == 0);

    // Inject externally-observed RSS approaching 10,000 MiB cap (> 96% = 9600 MiB)
    mgr.update_observed_memory(MiB(4100), MiB(9700));
    auto snap2 = mgr.snapshot();
    assert(snap2.observed_vram_bytes == MiB(4100));
    assert(snap2.observed_rss_bytes == MiB(9700));
    assert(snap2.ledger_vram_bytes != snap2.observed_vram_bytes);
    assert(snap2.ledger_ram_bytes != snap2.observed_rss_bytes);
    assert(snap2.fallback_triggered);
    assert(snap2.active_policy == ResidencyPolicy::STATIC_ROUTING_RANKED);
    assert(snap2.fallback_reason == "observed_memory_cap_approached");
}

static void test_automatic_fallback_when_unhelpful() {
    // Adversarial thrashing workload: cyclic sweep over 32 experts with only 2 VRAM slots
    // and zero overlap window so every swap incurs full migration stall with zero hit gain.
    ResidencyConfig cfg = ResidencyConfig::rtx3050_6gb(ResidencyPolicy::ADAPTIVE_LRU);
    cfg.num_layers = 1;
    cfg.experts_per_layer = 32;
    cfg.expert_bytes = MiB(16);
    cfg.vram_cap_bytes = MiB(32); // 2 slots
    cfg.rss_cap_bytes  = MiB(512);
    cfg.eval_window_steps = 32;
    cfg.hysteresis_windows = 2;

    ExpertResidencyManager mgr;
    assert(mgr.init(cfg));
    assert(mgr.active_policy() == ResidencyPolicy::ADAPTIVE_LRU);

    for (uint64_t step = 0; step < 96; ++step) {
        int e = static_cast<int>(step % 32);
        mgr.record_route(0, e, step, 0.0); // 0 overlap -> exposed migration overhead
    }

    assert(mgr.fallback_triggered());
    assert(mgr.active_policy() == ResidencyPolicy::STATIC_ROUTING_RANKED);
    assert(mgr.fallback_reason() == "adaptation_overhead_exceeds_gain");

    // Verify JSON telemetry contains all required sections and separated memory fields
    std::string js = mgr.to_json();
    assert(js.find("\"requested_policy\":\"adaptive_lru\"") != std::string::npos);
    assert(js.find("\"active_policy\":\"static\"") != std::string::npos);
    assert(js.find("\"fallback_triggered\":true") != std::string::npos);
    assert(js.find("\"ledger\":{") != std::string::npos);
    assert(js.find("\"observed\":{") != std::string::npos);
    assert(js.find("\"reuse_distance\":{") != std::string::npos);
    assert(js.find("\"overlap\":{") != std::string::npos);
}

int main() {
    test_policy_parsing_and_caps();
    test_static_policy_and_reuse_distance();
    test_adaptive_lru_and_lfu_locality();
    test_adaptive_prefetch();
    test_gb10_unified_memory_path();
    test_worst_case_burst_cap_enforcement_and_ledger_vs_observed();
    test_automatic_fallback_when_unhelpful();

    printf("test_expert_residency (static + lru + lfu + prefetch + gb10_unified + caps + fallback + json): ALL PASS\n");
    return 0;
}
