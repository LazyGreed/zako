#include "hw_detect.hpp"
#include <cassert>
#include <cstdio>
#include <cstring>

using namespace bw_contract;

static constexpr uint64_t GiB(uint64_t n) { return n * 1024ULL * 1024ULL * 1024ULL; }
static constexpr uint64_t MiB(uint64_t n) { return n * 1024ULL * 1024ULL; }

int main() {
    // 1. Ampere RTX 3050 6GB Laptop (sm_86 discrete)
    {
        GpuProperties p{};
        p.sm_major                  = 8;
        p.sm_minor                  = 6;
        p.total_vram_bytes          = MiB(6144);
        p.total_ram_bytes           = GiB(16);
        p.integrated                = false;
        p.concurrent_managed_access = true;
        p.pageable_memory_access    = false;

        HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
        assert(plan.supported);
        assert(plan.profile == BackendProfile::AMPERE_SM86_DISCRETE);
        assert(std::strcmp(plan.profile_name, "ampere-sm86-discrete") == 0);
        assert(!plan.use_unified_memory);
        assert(!plan.skip_pcie_staging);
        assert(plan.vram_cap_mb <= 5050 && plan.vram_cap_mb >= 4800);
        assert(plan.ram_cap_mb <= 10000);
        assert(plan.max_cpu_threads == 8);
        assert(plan.kv_tier == KvTierDefault::INT4_UVA_OVERFLOW);
    }

    // 2. Blackwell RTX 5070 Ti 16GB (sm_120a discrete)
    {
        GpuProperties p{};
        p.sm_major                  = 12;
        p.sm_minor                  = 0;
        p.total_vram_bytes          = MiB(16303);
        p.total_ram_bytes           = GiB(32);
        p.integrated                = false;
        p.concurrent_managed_access = true;
        p.pageable_memory_access    = false;

        HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
        assert(plan.supported);
        assert(plan.profile == BackendProfile::BLACKWELL_SM120_DISCRETE);
        assert(std::strcmp(plan.profile_name, "blackwell-sm120-discrete") == 0);
        assert(!plan.use_unified_memory);
        assert(!plan.skip_pcie_staging);
        assert(plan.vram_cap_mb == 14255);
        assert(plan.default_vram_mb == 13542);
        assert(plan.ram_cap_mb == 24576);
        assert(plan.max_cpu_threads == 12);
        assert(plan.kv_tier == KvTierDefault::Q8_0_TWO_TIER);
    }

    // 3. GB10 Grace-Blackwell (sm_121 unified memory, 128 GiB LPDDR5X)
    {
        GpuProperties p{};
        p.sm_major                  = 12;
        p.sm_minor                  = 1;
        p.total_vram_bytes          = GiB(128);
        p.total_ram_bytes           = GiB(128);
        p.integrated                = true;
        p.concurrent_managed_access = true;
        p.pageable_memory_access    = true;

        HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
        assert(plan.supported);
        assert(plan.profile == BackendProfile::GB10_UNIFIED_MEMORY);
        assert(std::strcmp(plan.profile_name, "gb10-unified-memory") == 0);
        assert(plan.use_unified_memory);
        assert(plan.skip_pcie_staging);
        assert(plan.vram_cap_mb == 104857); // 80% of 128 GiB unified pool
        assert(plan.ram_cap_mb == 104857);
        assert(plan.default_vram_mb == 99614);
        assert(plan.max_cpu_threads >= 8 && plan.max_cpu_threads <= 20);
        assert(plan.kv_tier == KvTierDefault::Q8_0_UNIFIED_ZERO_COPY);
    }

    // 4. Regression: discrete sm_120 (RTX 5070 Ti) on Linux HMM (integrated=false,
    // pageable_memory_access=true) MUST classify as BLACKWELL_SM120_DISCRETE, not GB10.
    {
        GpuProperties p{};
        p.sm_major                  = 12;
        p.sm_minor                  = 0;
        p.total_vram_bytes          = MiB(16303);
        p.total_ram_bytes           = GiB(64);
        p.integrated                = false;
        p.concurrent_managed_access = true;
        p.pageable_memory_access    = true;

        assert(!is_gb10_unified_memory(p));
        HardwareCapabilityPlan plan = build_hardware_capability_plan(p);
        assert(plan.supported);
        assert(plan.profile == BackendProfile::BLACKWELL_SM120_DISCRETE);
        assert(std::strcmp(plan.profile_name, "blackwell-sm120-discrete") == 0);
        assert(!plan.use_unified_memory);
        assert(!plan.skip_pcie_staging);
        assert(plan.vram_cap_mb == 14255);
        assert(plan.default_vram_mb == 13542);
        assert(plan.max_cpu_threads <= 12 && plan.max_cpu_threads == 12);
        assert(plan.kv_tier == KvTierDefault::Q8_0_TWO_TIER);
    }

    // 5. Generic CUDA (e.g. Ada sm_89 24GB) + unsupported Turing sm_75
    {
        GpuProperties ada{};
        ada.sm_major         = 8;
        ada.sm_minor         = 9;
        ada.total_vram_bytes = GiB(24);
        ada.total_ram_bytes  = GiB(32);
        HardwareCapabilityPlan plan = build_hardware_capability_plan(ada);
        assert(plan.supported);
        assert(plan.profile == BackendProfile::GENERIC_CUDA);
        assert(!plan.use_unified_memory && !plan.skip_pcie_staging);
        assert(plan.vram_cap_mb == (24576 * 70) / 100);
        assert(plan.kv_tier == KvTierDefault::Q8_0_TWO_TIER);

        GpuProperties turing{};
        turing.sm_major         = 7;
        turing.sm_minor         = 5;
        turing.total_vram_bytes = GiB(8);
        turing.total_ram_bytes  = GiB(16);
        HardwareCapabilityPlan tplan = build_hardware_capability_plan(turing);
        assert(!tplan.supported);
    }

    printf("test_hw_detect (sm_86 + sm_120a + gb10 sm_121 + generic): ALL PASS\n");
    return 0;
}
