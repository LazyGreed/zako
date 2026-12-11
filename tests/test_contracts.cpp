#include <cassert>
#include <cstdio>
#include "engine_contracts.hpp"

int main() {
    using namespace bw_contract;

    // 1. Auto-detect RTX 3050 6GB contract
    {
        HardwareProfile p3050 = HardwareProfile::detect(6144);
        assert(p3050.tier == HardwareTier::RTX3050_6GB);
        assert(p3050.max_cpu_threads == 8);
        assert(p3050.max_ram_cap_mb == 10000);
        assert(p3050.max_vram_cap_mb == 5050);

        MemoryBudgetContract c;
        c.apply_profile(p3050);
        c.cpu_threads = 24;
        c.ram_cap_mb = 32768;
        c.vram_cap_mb = 6000;
        c.enforce_caps();
        assert(c.cpu_threads == 8);
        assert(c.ram_cap_mb == 10000);
        assert(c.vram_cap_mb == 5050);
        assert(c.validate_residency(1426, 10240));
        assert(!c.validate_residency(-1, 10240));
    }

    // 2. Auto-detect RTX 5070 Ti 16GB contract
    {
        HardwareProfile p5070 = HardwareProfile::detect(16303);
        assert(p5070.tier == HardwareTier::RTX5070TI_16GB);
        assert(p5070.max_cpu_threads == 12);
        assert(p5070.max_ram_cap_mb == 10000);
        assert(p5070.max_vram_cap_mb == 11412);

        MemoryBudgetContract c;
        c.apply_profile(p5070);
        c.cpu_threads = 24;
        c.ram_cap_mb = 32768;
        c.vram_cap_mb = 16000;
        c.enforce_caps();
        assert(c.cpu_threads == 12);
        assert(c.ram_cap_mb == 10000);
        assert(c.vram_cap_mb == 11412);
    }

    // 3. Env override precedence
    {
        HardwareProfile forced = HardwareProfile::detect(16303, "rtx3050");
        assert(forced.tier == HardwareTier::RTX3050_6GB);
        HardwareProfile forced2 = HardwareProfile::detect(6144, "rtx5070ti");
        assert(forced2.tier == HardwareTier::RTX5070TI_16GB);
    }

    // 4. SpeculativeStateGuard & ConfidenceVerifyPolicy
    {
        SpeculativeStateGuard g;
        g.reset(10);
        g.begin_verify(10, 8);
        g.commit_verify(5);
        assert(g.committed_pos == 15 && !g.in_verify_epoch);

        ConfidenceVerifyPolicy pol;
        pol.init_for_profile(HardwareProfile::rtx3050_6gb(), true);
        float hi[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        float lo[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        assert(pol.select_verify_width(hi) == 8);
        assert(pol.select_verify_width(lo) == 2);
    }


    // 5. Explicit unsupported hardware & context overflow rejection (P0)
    {
        char err[256] = {};
        assert(HardwareProfile::validate_hardware(8, 6, 5825, nullptr, err, sizeof(err)));
        assert(HardwareProfile::validate_hardware(12, 0, 16303, "rtx5070ti", err, sizeof(err)));
        assert(!HardwareProfile::validate_hardware(7, 5, 8192, nullptr, err, sizeof(err)));   // Turing rejected
        assert(!HardwareProfile::validate_hardware(8, 6, 4096, nullptr, err, sizeof(err)));   // <5 GiB rejected
        assert(!HardwareProfile::validate_hardware(8, 6, 6144, "gtx1060", err, sizeof(err))); // Unknown profile rejected

        assert(HardwareProfile::validate_context_bounds(1024, 512, 131072, true, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(0, 64, 131072, true, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(131072, 1, 131072, false, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(131000, 128, 131072, true, err, sizeof(err)));
        // 256K context + 32K max output bounds
        assert(HardwareProfile::DEFAULT_MAX_SEQ == 262144);
        assert(HardwareProfile::DEFAULT_MAX_NEW == 32768);
        assert(HardwareProfile::validate_context_bounds(229376, 32768, 262144, true, err, sizeof(err)));
        assert(HardwareProfile::validate_context_bounds(262127, 1, 262144, false, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(262128, 1, 262144, false, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(230000, 32768, 262144, true, err, sizeof(err)));
    }


    // 6. AdaptiveSpecCostModel (Milestone 2: dynamic AR fallback, width selection, structured-output lookup guard)
    {
        AdaptiveSpecCostModel cm3050;
        cm3050.init_for_profile(HardwareProfile::rtx3050_6gb(), true, false);
        assert(cm3050.num_widths == 3 && cm3050.widths[0] == 4 && cm3050.widths[2] == 8);

        // Near end of generation (<=2 tokens left) -> NOSPEC_AR
        SpecDecision d_end = cm3050.select_step(2, true, true, false, 0, 0);
        assert(d_end.action == SpecAction::NOSPEC_AR && d_end.verify_width == 1);

        // High acceptance -> DFLASH2 with wide width
        cm3050.p_accept_ema = 0.92f;
        SpecDecision d_hi = cm3050.select_step(64, true, true, false, 0, 0);
        assert(d_hi.action == SpecAction::DFLASH2 && d_hi.verify_width == 8);

        // Low acceptance where spec is slower than AR -> auto-fallback to NOSPEC_AR
        cm3050.p_accept_ema = 0.15f;
        cm3050.ar_ms = 40.0f;
        cm3050.df_ms[0] = 85.0f;
        SpecDecision d_lo = cm3050.select_step(64, true, true, false, 0, 0);
        assert(d_lo.action == SpecAction::NOSPEC_AR && d_lo.verify_width == 1);

        // Periodic probe after ar_probe_interval AR steps re-enables DFLASH2 at smallest width
        for (int i = 0; i < cm3050.ar_probe_interval; ++i) cm3050.observe_ar(40.0f);
        SpecDecision d_probe = cm3050.select_step(64, true, true, false, 0, 0);
        assert(d_probe.action == SpecAction::DFLASH2 && d_probe.verify_width == 4);

        // Short structured-output lookup guard + exponential backoff
        assert(!cm3050.allow_lookup(24, 10, 4, 8, false, true));   // short structured JSON suppressed
        assert(!cm3050.allow_lookup(6, 20, 6, 8, false, false));   // rem_new < 8 suppressed
        assert(cm3050.allow_lookup(64, 12, 8, 16, true, true));    // periodic match allowed
        cm3050.observe_lookup(8, 1, 70.0f);
        assert(cm3050.lookup_cooldown == 4);
        assert(!cm3050.allow_lookup(64, 64, 8, 16, true, false));  // cooldown active

        // Cold-NVMe stall on step 0 propagates latency scale to unmeasured widths -> immediate NOSPEC_AR
        AdaptiveSpecCostModel cm_stall;
        cm_stall.init_for_profile(HardwareProfile::rtx3050_6gb(), true, false);
        cm_stall.observe_dflash(8, 4, 320.0f, 0.90f);
        SpecDecision d_stall = cm_stall.select_step(12, true, true, false, 0, 0);
        assert(d_stall.action == SpecAction::NOSPEC_AR && d_stall.verify_width == 1);

        // Unbiased geometric acceptance MLE: moderate acceptance (true p~0.65) stays on DFLASH2, not AR
        AdaptiveSpecCostModel cm_mod;
        cm_mod.init_for_profile(HardwareProfile::rtx3050_6gb(), true, false);
        for (int i = 0; i < 4; ++i) {
            cm_mod.observe_dflash(8, 1, 120.0f, 0.80f);
            cm_mod.observe_dflash(8, 5, 120.0f, 0.80f);
        }
        assert(cm_mod.p_accept_ema > 0.55f);
        SpecDecision d_mod = cm_mod.select_step(64, true, true, false, 0, 0);
        assert(d_mod.action == SpecAction::DFLASH2);

        // Unproven T=128 lookup on cold-MoE is rejected in favor of DFLASH2
        AdaptiveSpecCostModel cm_lk;
        cm_lk.init_for_profile(HardwareProfile::rtx3050_6gb(), true, false);
        SpecDecision d_lk128 = cm_lk.select_step(64, true, true, true, 128, 128);
        assert(d_lk128.action == SpecAction::DFLASH2);

        // RTX 5070 Ti profile + custom widths + sampled priors
        AdaptiveSpecCostModel cm5070;
        cm5070.init_for_profile(HardwareProfile::rtx5070ti_16gb(), true, true);
        assert(cm5070.num_widths == 2 && cm5070.widths[0] == 4 && cm5070.widths[1] == 8);
        assert(cm5070.is_sampled && cm5070.ar_ms > 12.0f);
    }

    printf("test_contracts (multi-GPU rtx3050 + rtx5070ti): ALL PASS\n");
    return 0;
}
