#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace bw_contract {

enum class BackendProfile {
    AMPERE_SM86_DISCRETE,
    BLACKWELL_SM120_DISCRETE,
    GB10_UNIFIED_MEMORY,
    GENERIC_CUDA,
};

enum class KvTierDefault {
    INT4_UVA_OVERFLOW,
    Q8_0_TWO_TIER,
    Q8_0_UNIFIED_ZERO_COPY,
};

struct GpuProperties {
    int      sm_major                  = 0;
    int      sm_minor                  = 0;
    uint64_t total_vram_bytes          = 0;
    uint64_t total_ram_bytes           = 0;
    bool     integrated                = false;
    bool     concurrent_managed_access = false;
    bool     pageable_memory_access    = false;

    int sm_version() const { return sm_major * 10 + sm_minor; }
};

struct HardwareCapabilityPlan {
    BackendProfile profile             = BackendProfile::GENERIC_CUDA;
    const char*    profile_name        = "generic-cuda";
    KvTierDefault  kv_tier             = KvTierDefault::INT4_UVA_OVERFLOW;
    const char*    kv_tier_name        = "int4_uva_overflow";
    int            max_cpu_threads     = 8;
    int            vram_cap_mb         = 5050;
    int            ram_cap_mb          = 10000;
    int            default_vram_mb     = 5050;
    bool           use_unified_memory  = false;
    bool           skip_pcie_staging   = false;
    bool           supported           = true;
};

inline const char* backend_profile_name(BackendProfile p) {
    switch (p) {
        case BackendProfile::AMPERE_SM86_DISCRETE:      return "ampere-sm86-discrete";
        case BackendProfile::BLACKWELL_SM120_DISCRETE:  return "blackwell-sm120-discrete";
        case BackendProfile::GB10_UNIFIED_MEMORY:       return "gb10-unified-memory";
        case BackendProfile::GENERIC_CUDA:              return "generic-cuda";
    }
    return "generic-cuda";
}

inline const char* kv_tier_default_name(KvTierDefault t) {
    switch (t) {
        case KvTierDefault::INT4_UVA_OVERFLOW:      return "int4_uva_overflow";
        case KvTierDefault::Q8_0_TWO_TIER:          return "q8_0_two_tier";
        case KvTierDefault::Q8_0_UNIFIED_ZERO_COPY: return "q8_0_unified_zero_copy";
    }
    return "int4_uva_overflow";
}

inline int bytes_to_mib_floor(uint64_t bytes) {
    return static_cast<int>(bytes / (1024ULL * 1024ULL));
}

inline bool is_gb10_unified_memory(const GpuProperties& props) {
    const int sm = props.sm_version();
    return sm >= 120 && props.integrated;
}

inline BackendProfile classify_backend_profile(const GpuProperties& props) {
    const int sm = props.sm_version();
    if (is_gb10_unified_memory(props)) {
        return BackendProfile::GB10_UNIFIED_MEMORY;
    }
    if (sm >= 120 && sm < 121) {
        return BackendProfile::BLACKWELL_SM120_DISCRETE;
    }
    if (sm == 86) {
        return BackendProfile::AMPERE_SM86_DISCRETE;
    }
    return BackendProfile::GENERIC_CUDA;
}

inline HardwareCapabilityPlan build_hardware_capability_plan(const GpuProperties& props) {
    HardwareCapabilityPlan plan{};
    plan.profile      = classify_backend_profile(props);
    plan.profile_name = backend_profile_name(plan.profile);

    const int vram_mib = bytes_to_mib_floor(props.total_vram_bytes);
    const int ram_mib  = bytes_to_mib_floor(props.total_ram_bytes);
    const int sm       = props.sm_version();
    plan.supported     = (sm >= 80) && (std::max(vram_mib, props.integrated ? ram_mib : 0) >= 5120);

    switch (plan.profile) {
        case BackendProfile::AMPERE_SM86_DISCRETE: {
            plan.max_cpu_threads    = 8;
            plan.use_unified_memory = false;
            plan.skip_pcie_staging  = false;
            if (vram_mib <= 6656) {
                plan.vram_cap_mb     = std::min(5050, std::max(1024, (vram_mib * 82) / 100));
                plan.default_vram_mb = plan.vram_cap_mb;
                plan.kv_tier         = KvTierDefault::INT4_UVA_OVERFLOW;
            } else {
                plan.vram_cap_mb     = std::max(1024, (vram_mib * 70) / 100);
                plan.default_vram_mb = std::max(1024, (plan.vram_cap_mb * 95) / 100);
                plan.kv_tier         = (vram_mib >= 12288) ? KvTierDefault::Q8_0_TWO_TIER
                                                           : KvTierDefault::INT4_UVA_OVERFLOW;
            }
            plan.ram_cap_mb = (ram_mib > 0) ? std::min(10000, std::max(2048, (ram_mib * 65) / 100)) : 10000;
            break;
        }
        case BackendProfile::BLACKWELL_SM120_DISCRETE: {
            plan.max_cpu_threads    = 12;
            plan.use_unified_memory = false;
            plan.skip_pcie_staging  = false;
            const int reserve_mib   = 2048;
            const int pct88         = std::max(1024, (vram_mib * 88) / 100);
            const int cap_by_res    = (vram_mib > reserve_mib) ? (vram_mib - reserve_mib) : pct88;
            plan.vram_cap_mb        = std::min(cap_by_res, pct88);
            plan.default_vram_mb    = std::max(1024, (plan.vram_cap_mb * 95) / 100);
            plan.ram_cap_mb         = (ram_mib > 0) ? std::max(2048, (ram_mib * 75) / 100) : 10000;
            plan.kv_tier            = KvTierDefault::Q8_0_TWO_TIER;
            break;
        }
        case BackendProfile::GB10_UNIFIED_MEMORY: {
            // Unified memory (e.g., GB10 Grace-Blackwell sm_121): zero-copy access skips discrete PCIe staging.
            static constexpr int kGb10OsHeadroomMb = 8192;
            const int unified_mib   = std::max(vram_mib, ram_mib);
            const int pct80_mib     = std::max(4096, (unified_mib * 80) / 100);
            const int reserve_cap   = (unified_mib > kGb10OsHeadroomMb) ? (unified_mib - kGb10OsHeadroomMb) : pct80_mib;
            const int safe_unified  = std::min(pct80_mib, reserve_cap);
#if defined(_SC_NPROCESSORS_ONLN)
            const long online_cpus  = sysconf(_SC_NPROCESSORS_ONLN);
#else
            const long online_cpus  = 8;
#endif
            const int scaled_thr    = static_cast<int>(std::max<long>(8, std::min<long>(20, (online_cpus > 2) ? (online_cpus - 2) : online_cpus)));
            plan.max_cpu_threads    = scaled_thr;
            plan.use_unified_memory = true;
            plan.skip_pcie_staging  = true;
            plan.vram_cap_mb        = safe_unified;
            plan.default_vram_mb    = std::max(4096, (safe_unified * 95) / 100);
            plan.ram_cap_mb         = safe_unified;
            plan.kv_tier            = KvTierDefault::Q8_0_UNIFIED_ZERO_COPY;
            break;
        }
        case BackendProfile::GENERIC_CUDA: {
            plan.max_cpu_threads    = 8;
            plan.use_unified_memory = false;
            plan.skip_pcie_staging  = false;
            plan.vram_cap_mb        = std::max(1024, (vram_mib * 70) / 100);
            plan.default_vram_mb    = std::max(1024, (plan.vram_cap_mb * 95) / 100);
            plan.ram_cap_mb         = (ram_mib > 0) ? std::min(10000, std::max(2048, (ram_mib * 65) / 100)) : 10000;
            plan.kv_tier            = (vram_mib >= 12288) ? KvTierDefault::Q8_0_TWO_TIER
                                                          : KvTierDefault::INT4_UVA_OVERFLOW;
            break;
        }
    }

    plan.kv_tier_name = kv_tier_default_name(plan.kv_tier);
    return plan;
}

#if defined(__CUDACC__)
inline bool query_cuda_gpu_properties(int device_id, GpuProperties& out) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return false;
    }
    out.sm_major                  = prop.major;
    out.sm_minor                  = prop.minor;
    out.total_vram_bytes          = static_cast<uint64_t>(prop.totalGlobalMem);
    out.integrated                = (prop.integrated != 0);
    out.concurrent_managed_access = (prop.concurrentManagedAccess != 0);
    out.pageable_memory_access    = (prop.pageableMemoryAccess != 0);
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
    long pages     = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0) {
        out.total_ram_bytes = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
#endif
    return true;
}
#endif

} // namespace bw_contract
