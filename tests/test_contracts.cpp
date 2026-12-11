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
    }

    printf("test_contracts (multi-GPU rtx3050 + rtx5070ti): ALL PASS\n");
    return 0;
}
