#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include "alloc_ledger.hpp"
#include "hw_detect.hpp"

namespace bw_contract {

// Placement policy unifying GB10 coherent unified-memory (sm_121) and discrete GPU (sm_86/sm_120) paths.
struct UnifiedPlacementPlan {
    BackendProfile profile                   = BackendProfile::GENERIC_CUDA;
    bool           zero_copy_resident        = false;
    bool           split_experts_vram_uva    = true;
    MemoryTier     expert_placement_tier     = MemoryTier::VRAM;
    MemoryTier     kv_placement_tier         = MemoryTier::VRAM;
    uint64_t       unified_pool_cap_bytes    = 0;
    uint64_t       pcie_staging_bytes        = 0;
    uint64_t       dense_weight_bytes        = 0;
    uint64_t       kv_cache_bytes            = 0;
    uint64_t       scratch_bytes             = 0;
    uint64_t       total_expert_bytes        = 0;
    uint64_t       resident_expert_bytes     = 0; // In UNIFIED_MANAGED (GB10) or VRAM (discrete)
    uint64_t       overflow_expert_bytes     = 0; // In PINNED_UVA/HOST_RAM on discrete; 0 on GB10 when fits
    double         expert_resident_fraction  = 0.0;
    bool           fits_within_cap           = false;
};

inline UnifiedPlacementPlan build_unified_placement_plan(
    const HardwareCapabilityPlan& hw_plan,
    uint64_t total_expert_bytes,
    uint64_t kv_cache_bytes,
    uint64_t dense_weight_bytes,
    uint64_t scratch_bytes = 256ULL * 1024ULL * 1024ULL,
    uint64_t discrete_pcie_staging_bytes = 256ULL * 1024ULL * 1024ULL) {

    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    UnifiedPlacementPlan plan{};
    plan.profile            = hw_plan.profile;
    plan.dense_weight_bytes = dense_weight_bytes;
    plan.kv_cache_bytes     = kv_cache_bytes;
    plan.scratch_bytes      = scratch_bytes;
    plan.total_expert_bytes = total_expert_bytes;

    const uint64_t vram_cap_bytes = static_cast<uint64_t>(std::max(0, hw_plan.vram_cap_mb)) * kMiB;
    const uint64_t ram_cap_bytes  = static_cast<uint64_t>(std::max(0, hw_plan.ram_cap_mb)) * kMiB;

    if (hw_plan.profile == BackendProfile::GB10_UNIFIED_MEMORY &&
        hw_plan.use_unified_memory && hw_plan.skip_pcie_staging) {
        // GB10 (sm_121) coherent unified memory: zero-copy placement, zero PCIe staging buffers,
        // no discrete VRAM/UVA expert split — single unified-pool cap (<= 30 GiB default) governs all resident memory.
        constexpr uint64_t kGb10MaxUnifiedCapBytes = 30720ULL * kMiB;
        const uint64_t plan_unified_bytes = (ram_cap_bytes > 0)
            ? std::min(vram_cap_bytes, ram_cap_bytes)
            : vram_cap_bytes;
        const uint64_t unified_cap_bytes = std::min(plan_unified_bytes, kGb10MaxUnifiedCapBytes);

        plan.zero_copy_resident     = true;
        plan.split_experts_vram_uva = false;
        plan.expert_placement_tier  = MemoryTier::UNIFIED_MANAGED;
        plan.kv_placement_tier      = MemoryTier::UNIFIED_MANAGED;
        plan.unified_pool_cap_bytes = unified_cap_bytes;
        plan.pcie_staging_bytes     = 0;

        const bool fixed_overflow = (dense_weight_bytes > UINT64_MAX - kv_cache_bytes) ||
                                    (dense_weight_bytes + kv_cache_bytes > UINT64_MAX - scratch_bytes);
        const uint64_t fixed_bytes = fixed_overflow ? UINT64_MAX : (dense_weight_bytes + kv_cache_bytes + scratch_bytes);
        const uint64_t avail_for_experts =
            (fixed_bytes < unified_cap_bytes) ? (unified_cap_bytes - fixed_bytes) : 0ULL;

        plan.resident_expert_bytes = std::min(total_expert_bytes, avail_for_experts);
        plan.overflow_expert_bytes = total_expert_bytes - plan.resident_expert_bytes;
        plan.fits_within_cap       = (!fixed_overflow) &&
                                     (fixed_bytes <= unified_cap_bytes) &&
                                     (total_expert_bytes <= unified_cap_bytes - fixed_bytes);
        plan.expert_resident_fraction = (total_expert_bytes > 0)
            ? (static_cast<double>(plan.resident_expert_bytes) / static_cast<double>(total_expert_bytes))
            : 1.0;
        return plan;
    }

    // Discrete GPU path (Ampere sm_86, Blackwell sm_120, Generic CUDA):
    // Requires PCIe staging buffer and splits experts across VRAM + PINNED_UVA/HOST_RAM.
    plan.zero_copy_resident     = false;
    plan.split_experts_vram_uva = true;
    plan.expert_placement_tier  = MemoryTier::VRAM;
    const bool kv_in_uva        = (hw_plan.kv_tier == KvTierDefault::INT4_UVA_OVERFLOW);
    plan.kv_placement_tier      = kv_in_uva ? MemoryTier::PINNED_UVA : MemoryTier::VRAM;
    plan.unified_pool_cap_bytes = 0;
    plan.pcie_staging_bytes     = discrete_pcie_staging_bytes;

    const uint64_t vram_kv_bytes = kv_in_uva ? 0ULL : kv_cache_bytes;
    const uint64_t uva_kv_bytes  = kv_in_uva ? kv_cache_bytes : 0ULL;
    const uint64_t fixed_vram    = dense_weight_bytes + vram_kv_bytes + scratch_bytes + discrete_pcie_staging_bytes;
    const uint64_t avail_vram_for_experts =
        (fixed_vram < vram_cap_bytes) ? (vram_cap_bytes - fixed_vram) : 0ULL;

    plan.resident_expert_bytes = std::min(total_expert_bytes, avail_vram_for_experts);
    plan.overflow_expert_bytes = total_expert_bytes - plan.resident_expert_bytes;
    plan.fits_within_cap       = (fixed_vram <= vram_cap_bytes) &&
                                 (uva_kv_bytes <= ram_cap_bytes) &&
                                 (plan.overflow_expert_bytes <= ram_cap_bytes - uva_kv_bytes);
    plan.expert_resident_fraction = (total_expert_bytes > 0)
        ? (static_cast<double>(plan.resident_expert_bytes) / static_cast<double>(total_expert_bytes))
        : 1.0;
    return plan;
}

enum class MemAdviseHint {
    SET_PREFERRED_LOCATION_GPU,
    SET_PREFERRED_LOCATION_CPU,
    SET_ACCESSED_BY_GPU,
    SET_ACCESSED_BY_CPU,
    SET_READ_MOSTLY,
};

struct UnifiedBuffer {
    void*       ptr          = nullptr;
    uint64_t    bytes        = 0;
    std::string tag;
    MemoryTier  tier         = MemoryTier::UNIFIED_MANAGED;
    bool        is_managed   = false;
    bool        advised_gpu  = false;
    bool        advised_cpu  = false;
    bool        read_mostly  = false;
};

// Abstracted unified-memory allocator backed by AllocationLedger.
// Compiles to real cudaMallocManaged + cudaMemAdvise under __CUDACC__,
// and to a deterministic host mock allocator for non-GB10 CI testing.
class UnifiedMemoryAllocator {
public:
    explicit UnifiedMemoryAllocator(AllocationLedger& ledger, int device_id = 0)
        : ledger_(ledger), device_id_(device_id) {}

    [[nodiscard]] AllocError allocate(
        const std::string& tag,
        uint64_t bytes,
        UnifiedBuffer& out,
        bool advise_gpu_preferred = true,
        bool advise_cpu_accessed = true) {

        out = UnifiedBuffer{};
        AllocError err = ledger_.record_alloc(MemoryTier::UNIFIED_MANAGED, tag, bytes);
        if (err != AllocError::OK) {
            return err;
        }

        void* ptr = nullptr;
#if defined(__CUDACC__)
        cudaError_t cerr = cudaMallocManaged(&ptr, static_cast<size_t>(bytes), cudaMemAttachGlobal);
        if (cerr != cudaSuccess || ptr == nullptr) {
            (void)ledger_.record_free(MemoryTier::UNIFIED_MANAGED, tag, bytes);
            return AllocError::ALLOC_FAILED;
        }
#else
        ptr = std::malloc(static_cast<size_t>(bytes));
        if (ptr == nullptr) {
            (void)ledger_.record_free(MemoryTier::UNIFIED_MANAGED, tag, bytes);
            return AllocError::ALLOC_FAILED;
        }
#endif

        out.ptr        = ptr;
        out.bytes      = bytes;
        out.tag        = tag;
        out.tier       = MemoryTier::UNIFIED_MANAGED;
        out.is_managed = true;

        if (advise_gpu_preferred) {
            (void)advise(out, MemAdviseHint::SET_PREFERRED_LOCATION_GPU);
        }
        if (advise_cpu_accessed) {
            (void)advise(out, MemAdviseHint::SET_ACCESSED_BY_CPU);
        }
        alloc_calls_.fetch_add(1, std::memory_order_relaxed);
        return AllocError::OK;
    }

    bool advise(UnifiedBuffer& buf, MemAdviseHint hint) {
        if (buf.ptr == nullptr || buf.bytes == 0) return false;
#if defined(__CUDACC__)
        cudaError_t cerr = cudaSuccess;
        switch (hint) {
            case MemAdviseHint::SET_PREFERRED_LOCATION_GPU:
                cerr = cudaMemAdvise(buf.ptr, static_cast<size_t>(buf.bytes),
                                     cudaMemAdviseSetPreferredLocation, device_id_);
                if (cerr == cudaSuccess) buf.advised_gpu = true;
                break;
            case MemAdviseHint::SET_PREFERRED_LOCATION_CPU:
                cerr = cudaMemAdvise(buf.ptr, static_cast<size_t>(buf.bytes),
                                     cudaMemAdviseSetPreferredLocation, cudaCpuDeviceId);
                if (cerr == cudaSuccess) buf.advised_cpu = true;
                break;
            case MemAdviseHint::SET_ACCESSED_BY_GPU:
                cerr = cudaMemAdvise(buf.ptr, static_cast<size_t>(buf.bytes),
                                     cudaMemAdviseSetAccessedBy, device_id_);
                if (cerr == cudaSuccess) buf.advised_gpu = true;
                break;
            case MemAdviseHint::SET_ACCESSED_BY_CPU:
                cerr = cudaMemAdvise(buf.ptr, static_cast<size_t>(buf.bytes),
                                     cudaMemAdviseSetAccessedBy, cudaCpuDeviceId);
                if (cerr == cudaSuccess) buf.advised_cpu = true;
                break;
            case MemAdviseHint::SET_READ_MOSTLY:
                cerr = cudaMemAdvise(buf.ptr, static_cast<size_t>(buf.bytes),
                                     cudaMemAdviseSetReadMostly, device_id_);
                if (cerr == cudaSuccess) buf.read_mostly = true;
                break;
        }
        if (cerr != cudaSuccess) return false;
#else
        switch (hint) {
            case MemAdviseHint::SET_PREFERRED_LOCATION_GPU:
            case MemAdviseHint::SET_ACCESSED_BY_GPU:
                buf.advised_gpu = true;
                break;
            case MemAdviseHint::SET_PREFERRED_LOCATION_CPU:
            case MemAdviseHint::SET_ACCESSED_BY_CPU:
                buf.advised_cpu = true;
                break;
            case MemAdviseHint::SET_READ_MOSTLY:
                buf.read_mostly = true;
                break;
        }
#endif
        advise_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool prefetch_to_gpu(const UnifiedBuffer& buf) {
        if (buf.ptr == nullptr || buf.bytes == 0) return false;
#if defined(__CUDACC__)
        if (cudaMemPrefetchAsync(buf.ptr, static_cast<size_t>(buf.bytes), device_id_, nullptr) != cudaSuccess) {
            return false;
        }
#endif
        prefetch_gpu_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool prefetch_to_cpu(const UnifiedBuffer& buf) {
        if (buf.ptr == nullptr || buf.bytes == 0) return false;
#if defined(__CUDACC__)
        if (cudaMemPrefetchAsync(buf.ptr, static_cast<size_t>(buf.bytes), cudaCpuDeviceId, nullptr) != cudaSuccess) {
            return false;
        }
#endif
        prefetch_cpu_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    [[nodiscard]] AllocError free(UnifiedBuffer& buf) {
        if (buf.ptr == nullptr || buf.bytes == 0) {
            return AllocError::DOUBLE_FREE;
        }
        const MemoryTier  tier  = buf.tier;
        const std::string tag   = buf.tag;
        const uint64_t    bytes = buf.bytes;
        void*             ptr   = buf.ptr;
#if defined(__CUDACC__)
        (void)cudaFree(ptr);
#else
        std::free(ptr);
#endif
        buf = UnifiedBuffer{};
        free_calls_.fetch_add(1, std::memory_order_relaxed);
        return ledger_.record_free(tier, tag, bytes);
    }

    uint64_t alloc_calls() const        { return alloc_calls_.load(std::memory_order_relaxed); }
    uint64_t free_calls() const         { return free_calls_.load(std::memory_order_relaxed); }
    uint64_t advise_calls() const       { return advise_calls_.load(std::memory_order_relaxed); }
    uint64_t prefetch_gpu_calls() const { return prefetch_gpu_calls_.load(std::memory_order_relaxed); }
    uint64_t prefetch_cpu_calls() const { return prefetch_cpu_calls_.load(std::memory_order_relaxed); }
    int      device_id() const          { return device_id_; }
    static constexpr bool is_cuda_compiled() {
#if defined(__CUDACC__)
        return true;
#else
        return false;
#endif
    }

private:
    AllocationLedger&     ledger_;
    int                   device_id_ = 0;
    std::atomic<uint64_t> alloc_calls_{0};
    std::atomic<uint64_t> free_calls_{0};
    std::atomic<uint64_t> advise_calls_{0};
    std::atomic<uint64_t> prefetch_gpu_calls_{0};
    std::atomic<uint64_t> prefetch_cpu_calls_{0};
};

} // namespace bw_contract
