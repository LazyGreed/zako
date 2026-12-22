#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "hw_detect.hpp"

namespace bw_contract {

// Self-contained per-tier residency allocation ledger mirroring alloc_ledger.hpp semantics
// without colliding with bw_contract::ResidencyTierLedger in engine_contracts.hpp.
enum class ResidencyLedgerTier {
    VRAM = 0,
    PINNED_UVA = 1,
    UNIFIED_MANAGED = 2,
    HOST_RAM = 3,
    COUNT = 4
};

enum class ResidencyAllocError {
    OK = 0,
    EXCEEDS_TIER_CAP = 1,
    EXCEEDS_UNIFIED_CAP = 2,
    INVALID_FREE = 3
};

struct ResidencyTierStats {
    uint64_t cap_bytes  = 0;
    uint64_t live_bytes = 0;
    uint64_t peak_bytes = 0;
    uint64_t allocs     = 0;
    uint64_t frees      = 0;
    uint64_t rejected   = 0;
};

class ResidencyTierLedger {
public:
    void reset() {
        for (auto& s : tiers_) s = ResidencyTierStats{};
        unified_pool_cap_bytes_ = 0;
    }

    void set_tier_cap_bytes(ResidencyLedgerTier tier, uint64_t cap) {
        tiers_[idx(tier)].cap_bytes = cap;
    }

    void set_unified_pool_cap_bytes(uint64_t cap) {
        unified_pool_cap_bytes_ = cap;
    }

    uint64_t total_live_bytes() const {
        uint64_t sum = 0;
        for (const auto& s : tiers_) sum += s.live_bytes;
        return sum;
    }

    uint64_t headroom_bytes(ResidencyLedgerTier tier) const {
        const auto& s = tiers_[idx(tier)];
        uint64_t tier_rem = (s.cap_bytes > s.live_bytes) ? (s.cap_bytes - s.live_bytes) : 0ULL;
        if (unified_pool_cap_bytes_ > 0) {
            const uint64_t total = total_live_bytes();
            const uint64_t u_rem = (unified_pool_cap_bytes_ > total) ? (unified_pool_cap_bytes_ - total) : 0ULL;
            if (u_rem < tier_rem) tier_rem = u_rem;
        }
        return tier_rem;
    }

    ResidencyAllocError try_reserve(ResidencyLedgerTier tier, uint64_t bytes) const {
        const auto& s = tiers_[idx(tier)];
        if (s.cap_bytes > 0 && (bytes > s.cap_bytes || s.live_bytes + bytes > s.cap_bytes)) {
            return ResidencyAllocError::EXCEEDS_TIER_CAP;
        }
        if (unified_pool_cap_bytes_ > 0) {
            const uint64_t total = total_live_bytes();
            if (bytes > unified_pool_cap_bytes_ || total + bytes > unified_pool_cap_bytes_) {
                return ResidencyAllocError::EXCEEDS_UNIFIED_CAP;
            }
        }
        return ResidencyAllocError::OK;
    }

    ResidencyAllocError record_alloc(ResidencyLedgerTier tier, const std::string& /*tag*/, uint64_t bytes) {
        ResidencyAllocError err = try_reserve(tier, bytes);
        auto& s = tiers_[idx(tier)];
        if (err != ResidencyAllocError::OK) {
            s.rejected++;
            return err;
        }
        s.live_bytes += bytes;
        if (s.live_bytes > s.peak_bytes) s.peak_bytes = s.live_bytes;
        s.allocs++;
        return ResidencyAllocError::OK;
    }

    ResidencyAllocError record_free(ResidencyLedgerTier tier, const std::string& /*tag*/, uint64_t bytes) {
        auto& s = tiers_[idx(tier)];
        if (bytes > s.live_bytes) return ResidencyAllocError::INVALID_FREE;
        s.live_bytes -= bytes;
        s.frees++;
        return ResidencyAllocError::OK;
    }

    ResidencyTierStats tier_stats(ResidencyLedgerTier tier) const {
        return tiers_[idx(tier)];
    }

private:
    static size_t idx(ResidencyLedgerTier t) { return static_cast<size_t>(t); }
    std::array<ResidencyTierStats, static_cast<size_t>(ResidencyLedgerTier::COUNT)> tiers_{};
    uint64_t unified_pool_cap_bytes_ = 0;
};


// Authoritative residency policy selector.
// STATIC_ROUTING_RANKED is the validated safe default across discrete GPUs.
// GB10_UNIFIED_POOL is the dedicated zero-copy unified-memory policy path for sm_121a.
enum class ResidencyPolicy {
    STATIC_ROUTING_RANKED = 0,
    ADAPTIVE_LRU          = 1,
    ADAPTIVE_LFU          = 2,
    ADAPTIVE_PREFETCH     = 3,
    GB10_UNIFIED_POOL     = 4,
};

inline const char* residency_policy_name(ResidencyPolicy p) {
    switch (p) {
        case ResidencyPolicy::STATIC_ROUTING_RANKED: return "static";
        case ResidencyPolicy::ADAPTIVE_LRU:          return "adaptive_lru";
        case ResidencyPolicy::ADAPTIVE_LFU:          return "adaptive_lfu";
        case ResidencyPolicy::ADAPTIVE_PREFETCH:     return "adaptive_prefetch";
        case ResidencyPolicy::GB10_UNIFIED_POOL:     return "gb10_unified_pool";
    }
    return "static";
}

// Parse CLI/env residency policy string. Always returns STATIC_ROUTING_RANKED
// safely for null, empty, or unknown inputs (setting *recognized = false when invalid).
inline ResidencyPolicy parse_residency_policy(const char* raw, bool* recognized = nullptr) {
    if (recognized) *recognized = true;
    if (!raw || raw[0] == '\0') {
        return ResidencyPolicy::STATIC_ROUTING_RANKED;
    }
    std::string s;
    for (const char* p = raw; *p; ++p) {
        unsigned char c = static_cast<unsigned char>(*p);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c + ('a' - 'A'));
        if (c == '-') c = '_';
        s.push_back(static_cast<char>(c));
    }
    if (s == "static" || s == "static_routing_ranked" || s == "default") {
        return ResidencyPolicy::STATIC_ROUTING_RANKED;
    }
    if (s == "adaptive_lru" || s == "lru") {
        return ResidencyPolicy::ADAPTIVE_LRU;
    }
    if (s == "adaptive_lfu" || s == "lfu") {
        return ResidencyPolicy::ADAPTIVE_LFU;
    }
    if (s == "adaptive_prefetch" || s == "prefetch") {
        return ResidencyPolicy::ADAPTIVE_PREFETCH;
    }
    if (s == "gb10_unified_pool" || s == "gb10_unified" || s == "unified") {
        return ResidencyPolicy::GB10_UNIFIED_POOL;
    }
    if (recognized) *recognized = false;
    return ResidencyPolicy::STATIC_ROUTING_RANKED;
}

enum class ExpertTier : uint8_t {
    VRAM         = 0,
    HOST_RAM     = 1,
    NVME         = 2,
    UNIFIED_POOL = 3,
};

inline const char* expert_tier_name(ExpertTier t) {
    switch (t) {
        case ExpertTier::VRAM:         return "vram";
        case ExpertTier::HOST_RAM:     return "host_ram";
        case ExpertTier::NVME:         return "nvme";
        case ExpertTier::UNIFIED_POOL: return "unified_pool";
    }
    return "nvme";
}

// Sample externally-observed process resident memory (RSS) on Linux via /proc/self/statm.
// Returns 0 on unsupported platforms or read errors.
inline uint64_t sample_process_rss_bytes() {
#if defined(__linux__)
    std::ifstream ifs("/proc/self/statm");
    uint64_t total_pages = 0;
    uint64_t rss_pages   = 0;
    if (ifs >> total_pages >> rss_pages) {
        long page_sz = sysconf(_SC_PAGESIZE);
        if (page_sz > 0) {
            return rss_pages * static_cast<uint64_t>(page_sz);
        }
    }
#endif
    return 0;
}

struct ResidencyConfig {
    // Authoritative hardware caps (bytes)
    static constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    static constexpr uint64_t kRtx3050VramCapBytes  = 5050ULL * kMiB;
    static constexpr uint64_t kRtx3050RssCapBytes   = 10000ULL * kMiB;
    static constexpr uint64_t kRtx5070TiVramCapBytes = 11412ULL * kMiB;
    static constexpr uint64_t kRtx5070TiRssCapBytes  = 10000ULL * kMiB;
    static constexpr uint64_t kGb10UnifiedCapBytes  = 30720ULL * kMiB;

    std::string     profile_name        = "rtx3050-6gb";
    ResidencyPolicy requested_policy    = ResidencyPolicy::STATIC_ROUTING_RANKED;
    bool            unified_memory      = false;
    int             max_cpu_threads     = 8;

    uint64_t vram_cap_bytes             = kRtx3050VramCapBytes;
    uint64_t rss_cap_bytes              = kRtx3050RssCapBytes;
    uint64_t reserved_vram_bytes        = 0;
    uint64_t reserved_rss_bytes         = 0;

    int      num_layers                 = 40;
    int      experts_per_layer          = 256;
    uint64_t expert_bytes               = 2ULL * kMiB;

    // Safety guardrails & hysteresis fallback controls
    double   cap_guard_ratio            = 0.96; // Trigger safe static fallback if observed/ledger approaches cap
    uint64_t eval_window_steps          = 64;
    double   min_hit_rate_gain          = 0.005;
    int      hysteresis_windows         = 2;
    int      max_promotions_per_step    = 2;
    int      prefetch_depth             = 2;

    // Analytical latency/bandwidth cost model for transfer overlap & overhead-vs-gain accounting
    double   vram_hit_cost_us           = 12.0;
    double   ram_hit_cost_us            = 160.0;
    double   nvme_hit_cost_us           = 1200.0;
    double   unified_hit_cost_us        = 20.0;
    double   pcie_bandwidth_gbps        = 24.0;
    double   nvme_bandwidth_gbps        = 5.0;

    static ResidencyConfig from_hardware_plan(
        const HardwareCapabilityPlan& plan,
        ResidencyPolicy policy = ResidencyPolicy::STATIC_ROUTING_RANKED
    ) {
        ResidencyConfig cfg{};
        cfg.profile_name     = plan.profile_name ? plan.profile_name : "generic-cuda";
        cfg.requested_policy = policy;
        cfg.unified_memory   = plan.use_unified_memory;
        cfg.max_cpu_threads  = plan.max_cpu_threads;
        cfg.vram_cap_bytes   = static_cast<uint64_t>(std::max(0, plan.vram_cap_mb)) * kMiB;
        cfg.rss_cap_bytes    = static_cast<uint64_t>(std::max(0, plan.ram_cap_mb)) * kMiB;

        // Enforce authoritative upper bounds per known profile
        if (plan.profile == BackendProfile::AMPERE_SM86_DISCRETE) {
            cfg.vram_cap_bytes  = std::min(cfg.vram_cap_bytes, kRtx3050VramCapBytes);
            cfg.rss_cap_bytes   = std::min(cfg.rss_cap_bytes, kRtx3050RssCapBytes);
            cfg.max_cpu_threads = std::min(cfg.max_cpu_threads, 8);
        } else if (plan.profile == BackendProfile::BLACKWELL_SM120_DISCRETE) {
            cfg.vram_cap_bytes  = std::min(cfg.vram_cap_bytes, kRtx5070TiVramCapBytes);
            cfg.rss_cap_bytes   = std::min(cfg.rss_cap_bytes, kRtx5070TiRssCapBytes);
            cfg.max_cpu_threads = std::min(cfg.max_cpu_threads, 12);
        } else if (plan.profile == BackendProfile::GB10_UNIFIED_MEMORY) {
            cfg.vram_cap_bytes  = std::min(cfg.vram_cap_bytes, kGb10UnifiedCapBytes);
            cfg.rss_cap_bytes   = cfg.vram_cap_bytes;
            cfg.max_cpu_threads = std::min(cfg.max_cpu_threads, 8);
            cfg.unified_memory  = true;
        }
        return cfg;
    }

    static ResidencyConfig rtx3050_6gb(ResidencyPolicy policy = ResidencyPolicy::STATIC_ROUTING_RANKED) {
        ResidencyConfig cfg{};
        cfg.profile_name     = "ampere-sm86-discrete";
        cfg.requested_policy = policy;
        cfg.unified_memory   = false;
        cfg.max_cpu_threads  = 8;
        cfg.vram_cap_bytes   = kRtx3050VramCapBytes;
        cfg.rss_cap_bytes    = kRtx3050RssCapBytes;
        return cfg;
    }

    static ResidencyConfig rtx5070ti_16gb(ResidencyPolicy policy = ResidencyPolicy::STATIC_ROUTING_RANKED) {
        ResidencyConfig cfg{};
        cfg.profile_name     = "blackwell-sm120-discrete";
        cfg.requested_policy = policy;
        cfg.unified_memory   = false;
        cfg.max_cpu_threads  = 12;
        cfg.vram_cap_bytes   = kRtx5070TiVramCapBytes;
        cfg.rss_cap_bytes    = kRtx5070TiRssCapBytes;
        return cfg;
    }

    static ResidencyConfig gb10_30gb(ResidencyPolicy policy = ResidencyPolicy::GB10_UNIFIED_POOL) {
        ResidencyConfig cfg{};
        cfg.profile_name     = "gb10-unified-memory";
        cfg.requested_policy = policy;
        cfg.unified_memory   = true;
        cfg.max_cpu_threads  = 8;
        cfg.vram_cap_bytes   = kGb10UnifiedCapBytes;
        cfg.rss_cap_bytes    = kGb10UnifiedCapBytes;
        return cfg;
    }
};

struct ReuseDistanceHistogram {
    static constexpr size_t kNumBuckets = 12;
    // Upper bounds (inclusive) for each logarithmic reuse-distance bucket.
    static constexpr std::array<uint64_t, kNumBuckets> kBucketMax = {
        1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 4095, UINT64_MAX
    };
    static constexpr std::array<const char*, kNumBuckets> kBucketLabels = {
        "0-1", "2-3", "4-7", "8-15", "16-31", "32-63",
        "64-127", "128-255", "256-511", "512-1023", "1024-4095", "4096+"
    };

    std::array<uint64_t, kNumBuckets> counts{};
    uint64_t cold_misses    = 0;
    uint64_t reuse_samples  = 0;
    uint64_t reuse_sum      = 0;

    void record_cold() { cold_misses++; }

    void record_distance(uint64_t dist) {
        reuse_samples++;
        reuse_sum += dist;
        for (size_t i = 0; i < kNumBuckets; ++i) {
            if (dist <= kBucketMax[i]) {
                counts[i]++;
                return;
            }
        }
        counts[kNumBuckets - 1]++;
    }

    double mean_distance() const {
        return (reuse_samples > 0)
            ? (static_cast<double>(reuse_sum) / static_cast<double>(reuse_samples))
            : 0.0;
    }

    void reset() {
        counts.fill(0);
        cold_misses   = 0;
        reuse_samples = 0;
        reuse_sum     = 0;
    }
};

struct ResidencyDecision {
    int        layer              = 0;
    int        expert             = 0;
    ExpertTier hit_tier           = ExpertTier::NVME;
    ExpertTier final_tier         = ExpertTier::NVME;
    bool       admitted           = false;
    bool       evicted            = false;
    int        evicted_expert     = -1;
    bool       prefetched         = false;
    int        prefetched_expert  = -1;
    uint64_t   pcie_bytes         = 0;
    uint64_t   nvme_bytes         = 0;
    double     transfer_us        = 0.0;
    double     overlapped_us      = 0.0;
    double     exposed_stall_us   = 0.0;
};

struct ResidencyTelemetry {
    ResidencyPolicy requested_policy    = ResidencyPolicy::STATIC_ROUTING_RANKED;
    ResidencyPolicy active_policy       = ResidencyPolicy::STATIC_ROUTING_RANKED;
    bool            fallback_triggered  = false;
    std::string     fallback_reason;
    std::string     profile_name;
    bool            unified_memory      = false;
    int             max_cpu_threads     = 8;

    // Caps
    uint64_t vram_cap_bytes             = 0;
    uint64_t rss_cap_bytes              = 0;

    // Ledger-accounted resident memory (authoritative internal accounting)
    uint64_t ledger_vram_bytes          = 0;
    uint64_t ledger_ram_bytes           = 0;
    uint64_t ledger_unified_bytes       = 0;
    uint64_t ledger_vram_peak_bytes     = 0;
    uint64_t ledger_ram_peak_bytes      = 0;
    uint64_t ledger_unified_peak_bytes  = 0;
    uint64_t ledger_total_live_bytes    = 0;
    uint64_t ledger_rejected_allocs     = 0;

    // Externally-observed resident memory (CUDA/OS RSS — strictly separate from ledger)
    uint64_t observed_vram_bytes        = 0;
    uint64_t observed_rss_bytes         = 0;
    uint64_t observed_vram_peak_bytes   = 0;
    uint64_t observed_rss_peak_bytes    = 0;

    // Current placement counts across all layers
    uint64_t placed_vram_experts        = 0;
    uint64_t placed_ram_experts         = 0;
    uint64_t placed_nvme_experts        = 0;
    uint64_t placed_unified_experts     = 0;

    // Routing locality & tier hits
    uint64_t total_accesses             = 0;
    uint64_t vram_hits                  = 0;
    uint64_t ram_hits                   = 0;
    uint64_t nvme_hits                  = 0;
    uint64_t unified_hits               = 0;
    uint64_t static_shadow_hits         = 0;

    // Admissions, evictions, prefetch, and bytes moved
    uint64_t admissions                 = 0;
    uint64_t evictions                  = 0;
    uint64_t promotions_ram_to_vram     = 0;
    uint64_t promotions_nvme_to_vram    = 0;
    uint64_t promotions_nvme_to_ram     = 0;
    uint64_t promotions_nvme_to_unified = 0;
    uint64_t demotions_vram_to_ram      = 0;
    uint64_t demotions_ram_to_nvme      = 0;
    uint64_t demotions_unified_to_nvme  = 0;
    uint64_t prefetch_issued            = 0;
    uint64_t prefetch_hits              = 0;
    uint64_t pcie_bytes_moved           = 0;
    uint64_t nvme_bytes_moved           = 0;

    // Transfer overlap accounting
    double   total_transfer_us          = 0.0;
    double   overlapped_us              = 0.0;
    double   exposed_stall_us           = 0.0;

    ReuseDistanceHistogram reuse_hist;

    double vram_hit_rate() const {
        return (total_accesses > 0)
            ? static_cast<double>(vram_hits) / static_cast<double>(total_accesses)
            : 0.0;
    }

    double fast_tier_hit_rate() const {
        const uint64_t fast = unified_memory ? unified_hits : vram_hits;
        return (total_accesses > 0)
            ? static_cast<double>(fast) / static_cast<double>(total_accesses)
            : 0.0;
    }

    double ram_hit_rate() const {
        return (total_accesses > 0)
            ? static_cast<double>(ram_hits) / static_cast<double>(total_accesses)
            : 0.0;
    }

    double nvme_miss_rate() const {
        return (total_accesses > 0)
            ? static_cast<double>(nvme_hits) / static_cast<double>(total_accesses)
            : 0.0;
    }

    double static_shadow_hit_rate() const {
        return (total_accesses > 0)
            ? static_cast<double>(static_shadow_hits) / static_cast<double>(total_accesses)
            : 0.0;
    }

    double overlap_ratio() const {
        return (total_transfer_us > 1e-9) ? (overlapped_us / total_transfer_us) : 1.0;
    }
};

// Manages per-layer, per-expert residency across VRAM / Host RAM / NVMe
// (or GB10 Unified Pool / NVMe) with strict hard cap enforcement and automatic
// safe fallback to STATIC_ROUTING_RANKED.
// Two-tier (Protected / Probation) ClassLRU per MoE layer.
// Strictly bounded to existing VRAM slots; zero extra VRAM allocation.
struct ClassLruConfig {
    float protected_frac = 0.70f;
    int   promote_hits   = 2;
    int   decay_shift    = 1;
};

class ClassLruTracker {
public:
    void init(int num_layers, int num_experts, const ClassLruConfig& cfg = {}) {
        cfg_ = cfg;
        num_layers_ = num_layers;
        num_experts_ = num_experts;
        clock_ = 0;
        hits_.assign(static_cast<size_t>(num_layers) * num_experts, 0);
        last_ts_.assign(static_cast<size_t>(num_layers) * num_experts, 0);
        tier_.assign(static_cast<size_t>(num_layers) * num_experts, 0);
    }

    void touch(int layer, int exp, uint32_t count = 1) {
        if (layer < 0 || layer >= num_layers_ || exp < 0 || exp >= num_experts_ || count == 0) return;
        size_t idx = static_cast<size_t>(layer) * num_experts_ + exp;
        hits_[idx] += count;
        last_ts_[idx] = ++clock_;
        if (tier_[idx] == 0 && hits_[idx] >= static_cast<uint32_t>(cfg_.promote_hits)) {
            tier_[idx] = 1;
        }
    }

    void end_turn_decay() {
        for (size_t i = 0; i < hits_.size(); ++i) {
            hits_[i] >>= cfg_.decay_shift;
            if (tier_[i] == 1 && hits_[i] == 0) tier_[i] = 0;
        }
    }

    template <typename BlobBytesFn>
    int pick_victim(int layer, const std::vector<bool>& in_vram, size_t req_bytes, BlobBytesFn&& blob_bytes_fn) const {
        if (layer < 0 || layer >= num_layers_) return -1;
        int best_prob = -1, best_prot = -1;
        uint64_t ts_prob = UINT64_MAX, ts_prot = UINT64_MAX;
        size_t base = static_cast<size_t>(layer) * num_experts_;
        for (int e = 0; e < num_experts_ && e < static_cast<int>(in_vram.size()); ++e) {
            if (!in_vram[e]) continue;
            if (req_bytes > 0 && blob_bytes_fn(e) != req_bytes) continue;
            size_t idx = base + e;
            if (tier_[idx] == 0) {
                if (last_ts_[idx] < ts_prob) { ts_prob = last_ts_[idx]; best_prob = e; }
            } else {
                if (last_ts_[idx] < ts_prot) { ts_prot = last_ts_[idx]; best_prot = e; }
            }
        }
        return (best_prob >= 0) ? best_prob : best_prot;
    }

    uint8_t tier(int layer, int exp) const { return tier_[static_cast<size_t>(layer) * num_experts_ + exp]; }
    uint32_t hits(int layer, int exp) const { return hits_[static_cast<size_t>(layer) * num_experts_ + exp]; }

private:
    ClassLruConfig cfg_{};
    int num_layers_ = 0, num_experts_ = 0;
    uint64_t clock_ = 0;
    std::vector<uint32_t> hits_;
    std::vector<uint64_t> last_ts_;
    std::vector<uint8_t>  tier_;
};

class ExpertResidencyManager {
public:
    static constexpr uint64_t kMiB = 1024ULL * 1024ULL;

    ExpertResidencyManager() = default;

    bool init(
        const ResidencyConfig& cfg,
        const std::vector<std::vector<uint32_t>>& static_routing_counts = {}
    ) {
        cfg_ = cfg;
        if (cfg_.num_layers <= 0) cfg_.num_layers = 1;
        if (cfg_.experts_per_layer <= 0) cfg_.experts_per_layer = 1;
        if (cfg_.expert_bytes == 0) cfg_.expert_bytes = kMiB;

        // Reset state & telemetry
        fallback_triggered_ = false;
        fallback_reason_.clear();
        unhelpful_windows_  = 0;
        window_accesses_    = 0;
        window_fast_hits_   = 0;
        window_shadow_hits_ = 0;
        window_evictions_   = 0;
        window_migration_stall_us_ = 0.0;
        window_gain_us_            = 0.0;
        observed_vram_bytes_       = 0;
        observed_rss_bytes_        = 0;
        observed_vram_peak_bytes_  = 0;
        observed_rss_peak_bytes_   = 0;
        stats_                     = ResidencyTelemetry{};
        reuse_hist_.reset();

        // Configure authoritative ResidencyTierLedger caps
        ledger_.reset();
        if (cfg_.unified_memory) {
            ledger_.set_tier_cap_bytes(ResidencyLedgerTier::VRAM, cfg_.vram_cap_bytes);
            ledger_.set_tier_cap_bytes(ResidencyLedgerTier::PINNED_UVA, 0);
            ledger_.set_tier_cap_bytes(ResidencyLedgerTier::UNIFIED_MANAGED, cfg_.vram_cap_bytes);
            ledger_.set_tier_cap_bytes(ResidencyLedgerTier::HOST_RAM, cfg_.vram_cap_bytes);
            ledger_.set_unified_pool_cap_bytes(cfg_.vram_cap_bytes);
        } else {
            ledger_.set_tier_cap_bytes(ResidencyLedgerTier::VRAM, cfg_.vram_cap_bytes);
            ledger_.set_tier_cap_bytes(ResidencyLedgerTier::PINNED_UVA, cfg_.rss_cap_bytes);
            ledger_.set_tier_cap_bytes(ResidencyLedgerTier::UNIFIED_MANAGED, cfg_.vram_cap_bytes);
            ledger_.set_tier_cap_bytes(ResidencyLedgerTier::HOST_RAM, cfg_.rss_cap_bytes);
            ledger_.set_unified_pool_cap_bytes(0);
        }

        // Resolve active policy with strict hardware & safety guards
        active_policy_ = cfg_.requested_policy;
        if (cfg_.unified_memory) {
            // GB10 unified-memory path: never run discrete PCIe staging
            if (active_policy_ != ResidencyPolicy::STATIC_ROUTING_RANKED &&
                active_policy_ != ResidencyPolicy::GB10_UNIFIED_POOL) {
                active_policy_ = ResidencyPolicy::GB10_UNIFIED_POOL;
            }
        } else if (active_policy_ == ResidencyPolicy::GB10_UNIFIED_POOL) {
            // GB10 unified pool is invalid on discrete GPUs -> safe static fallback
            trigger_fallback("gb10_unified_unsupported_on_discrete");
        }

        // Reserve fixed non-expert allocations in the ledger
        bool reservation_ok = true;
        if (cfg_.unified_memory) {
            const uint64_t combined_reserved = cfg_.reserved_vram_bytes + cfg_.reserved_rss_bytes;
            if (combined_reserved > 0) {
                if (ledger_.record_alloc(ResidencyLedgerTier::UNIFIED_MANAGED, "reserved_runtime", combined_reserved) != ResidencyAllocError::OK) {
                    reservation_ok = false;
                }
            }
        } else {
            if (cfg_.reserved_vram_bytes > 0) {
                if (ledger_.record_alloc(ResidencyLedgerTier::VRAM, "reserved_vram", cfg_.reserved_vram_bytes) != ResidencyAllocError::OK) {
                    reservation_ok = false;
                }
            }
            if (cfg_.reserved_rss_bytes > 0) {
                if (ledger_.record_alloc(ResidencyLedgerTier::HOST_RAM, "reserved_rss", cfg_.reserved_rss_bytes) != ResidencyAllocError::OK) {
                    reservation_ok = false;
                }
            }
        }

        if (!reservation_ok) {
            trigger_fallback("reserved_exceeds_tier_cap");
        }

        // Allocate per-layer, per-expert tracking state
        layers_.clear();
        layers_.resize(static_cast<size_t>(cfg_.num_layers));
        for (int l = 0; l < cfg_.num_layers; ++l) {
            LayerState& ls = layers_[static_cast<size_t>(l)];
            ls.experts.assign(static_cast<size_t>(cfg_.experts_per_layer), ExpertEntry{});
            ls.static_shadow_fast.assign(static_cast<size_t>(cfg_.experts_per_layer), 0);
            ls.layer_clock = 0;
            ls.last_routed_expert = -1;
            ls.transitions.clear();
        }

        // Compute per-layer initial static placement honoring hard caps
        const uint64_t L = static_cast<uint64_t>(cfg_.num_layers);
        const uint64_t E = static_cast<uint64_t>(cfg_.experts_per_layer);

        if (cfg_.unified_memory) {
            const uint64_t avail_unified = ledger_.headroom_bytes(ResidencyLedgerTier::UNIFIED_MANAGED);
            const uint64_t total_slots   = avail_unified / cfg_.expert_bytes;
            const uint64_t base_per_layer = std::min(E, total_slots / L);
            const uint64_t rem_slots      = (base_per_layer < E) ? (total_slots % L) : 0ULL;

            for (int l = 0; l < cfg_.num_layers; ++l) {
                std::vector<int> order = build_ranked_order(l, static_routing_counts);
                const uint64_t target_unified = std::min<uint64_t>(E, base_per_layer + (static_cast<uint64_t>(l) < rem_slots ? 1ULL : 0ULL));
                LayerState& ls = layers_[static_cast<size_t>(l)];
                for (uint64_t rank = 0; rank < E; ++rank) {
                    int e = order[static_cast<size_t>(rank)];
                    if (rank < target_unified &&
                        ledger_.record_alloc(ResidencyLedgerTier::UNIFIED_MANAGED, expert_tag(l, e), cfg_.expert_bytes) == ResidencyAllocError::OK) {
                        ls.experts[static_cast<size_t>(e)].tier = ExpertTier::UNIFIED_POOL;
                        ls.static_shadow_fast[static_cast<size_t>(e)] = 1;
                        ls.unified_count++;
                    } else {
                        ls.experts[static_cast<size_t>(e)].tier = ExpertTier::NVME;
                        ls.nvme_count++;
                    }
                }
            }
            if (total_slots == 0 && active_policy_ != ResidencyPolicy::STATIC_ROUTING_RANKED) {
                trigger_fallback("tier_budget_constrained");
            }
        } else {
            const uint64_t avail_vram = ledger_.headroom_bytes(ResidencyLedgerTier::VRAM);
            const uint64_t avail_ram  = ledger_.headroom_bytes(ResidencyLedgerTier::HOST_RAM);

            const uint64_t vram_total_slots = avail_vram / cfg_.expert_bytes;
            const uint64_t vram_base        = std::min(E, vram_total_slots / L);
            const uint64_t vram_rem         = (vram_base < E) ? (vram_total_slots % L) : 0ULL;

            const uint64_t ram_total_slots  = avail_ram / cfg_.expert_bytes;
            const uint64_t ram_base         = std::min(E, ram_total_slots / L);
            const uint64_t ram_rem          = (ram_base < E) ? (ram_total_slots % L) : 0ULL;

            for (int l = 0; l < cfg_.num_layers; ++l) {
                std::vector<int> order = build_ranked_order(l, static_routing_counts);
                const uint64_t target_vram = std::min<uint64_t>(E, vram_base + (static_cast<uint64_t>(l) < vram_rem ? 1ULL : 0ULL));
                const uint64_t target_ram  = std::min<uint64_t>(E - target_vram, ram_base + (static_cast<uint64_t>(l) < ram_rem ? 1ULL : 0ULL));
                LayerState& ls = layers_[static_cast<size_t>(l)];
                for (uint64_t rank = 0; rank < E; ++rank) {
                    int e = order[static_cast<size_t>(rank)];
                    if (rank < target_vram &&
                        ledger_.record_alloc(ResidencyLedgerTier::VRAM, expert_tag(l, e), cfg_.expert_bytes) == ResidencyAllocError::OK) {
                        ls.experts[static_cast<size_t>(e)].tier = ExpertTier::VRAM;
                        ls.static_shadow_fast[static_cast<size_t>(e)] = 1;
                        ls.vram_count++;
                    } else if (rank < target_vram + target_ram &&
                               ledger_.record_alloc(ResidencyLedgerTier::HOST_RAM, expert_tag(l, e), cfg_.expert_bytes) == ResidencyAllocError::OK) {
                        ls.experts[static_cast<size_t>(e)].tier = ExpertTier::HOST_RAM;
                        ls.ram_count++;
                    } else {
                        ls.experts[static_cast<size_t>(e)].tier = ExpertTier::NVME;
                        ls.nvme_count++;
                    }
                }
            }

            // If VRAM cannot hold even 1 expert per layer, adaptive VRAM swapping is unhelpful/unsafe.
            if (vram_total_slots == 0 && active_policy_ != ResidencyPolicy::STATIC_ROUTING_RANKED) {
                trigger_fallback("tier_budget_constrained");
            }
        }

        initialized_ = true;
        return reservation_ok;
    }

    // Update externally-observed VRAM and process RSS (strictly separate from ledger).
    // Immediately triggers safe static fallback if caps are approached while running an adaptive policy.
    void update_observed_memory(uint64_t observed_vram_bytes, uint64_t observed_rss_bytes) {
        observed_vram_bytes_ = observed_vram_bytes;
        observed_rss_bytes_  = observed_rss_bytes;
        if (observed_vram_bytes_ > observed_vram_peak_bytes_) {
            observed_vram_peak_bytes_ = observed_vram_bytes_;
        }
        if (observed_rss_bytes_ > observed_rss_peak_bytes_) {
            observed_rss_peak_bytes_ = observed_rss_bytes_;
        }
        check_memory_cap_guard();
    }

    // Sample OS RSS and combine with caller-reported GPU VRAM usage.
    void sample_external_memory(uint64_t observed_vram_bytes) {
        update_observed_memory(observed_vram_bytes, sample_process_rss_bytes());
    }

    // Record a single expert routing access and execute policy admission/eviction/prefetch.
    ResidencyDecision record_route(
        int layer,
        int expert,
        uint64_t token_step,
        double overlap_window_us = 0.0
    ) {
        ResidencyDecision dec{};
        dec.layer  = layer;
        dec.expert = expert;
        if (!initialized_ || layer < 0 || layer >= cfg_.num_layers ||
            expert < 0 || expert >= cfg_.experts_per_layer) {
            return dec;
        }

        LayerState& ls = layers_[static_cast<size_t>(layer)];
        ExpertEntry& ee = ls.experts[static_cast<size_t>(expert)];

        ls.layer_clock++;
        const uint64_t now_clock = ls.layer_clock;

        // Track reuse distance
        if (!ee.seen) {
            reuse_hist_.record_cold();
            ee.seen = true;
        } else {
            const uint64_t dist = (now_clock > ee.last_access_clock)
                ? (now_clock - ee.last_access_clock - 1ULL)
                : 0ULL;
            reuse_hist_.record_distance(dist);
        }

        // Update prefetch correlation table (prev_expert -> expert within layer)
        if (ls.last_routed_expert >= 0 && ls.last_routed_expert != expert) {
            uint64_t key = (static_cast<uint64_t>(ls.last_routed_expert) << 16) |
                           static_cast<uint64_t>(expert);
            ls.transitions[key]++;
        }
        ls.last_routed_expert = expert;

        // Check if this expert arrived via prior prefetch
        if (ee.prefetched_pending &&
            (ee.tier == ExpertTier::VRAM || ee.tier == ExpertTier::UNIFIED_POOL)) {
            stats_.prefetch_hits++;
            ee.prefetched_pending = false;
        }

        ee.last_access_clock = now_clock;
        ee.last_token_step   = token_step;
        ee.access_count++;

        const ExpertTier hit_tier = ee.tier;
        dec.hit_tier   = hit_tier;
        dec.final_tier = hit_tier;

        stats_.total_accesses++;
        window_accesses_++;

        const bool shadow_hit = (ls.static_shadow_fast[static_cast<size_t>(expert)] != 0);
        if (shadow_hit) {
            stats_.static_shadow_hits++;
            window_shadow_hits_++;
        }

        // Tier hit/miss accounting and baseline miss transfer costs
        if (hit_tier == ExpertTier::VRAM) {
            stats_.vram_hits++;
            window_fast_hits_++;
            if (!shadow_hit) {
                window_gain_us_ += (cfg_.ram_hit_cost_us - cfg_.vram_hit_cost_us);
            }
        } else if (hit_tier == ExpertTier::UNIFIED_POOL) {
            stats_.unified_hits++;
            window_fast_hits_++;
            if (!shadow_hit) {
                window_gain_us_ += (cfg_.nvme_hit_cost_us - cfg_.unified_hit_cost_us);
            }
        } else if (hit_tier == ExpertTier::HOST_RAM) {
            stats_.ram_hits++;
            if (shadow_hit) {
                window_gain_us_ -= (cfg_.ram_hit_cost_us - cfg_.vram_hit_cost_us);
            }
            // Demand fetch over PCIe for cold-expert compute
            if (!cfg_.unified_memory) {
                account_transfer(dec, cfg_.expert_bytes, 0, overlap_window_us);
            }
        } else {
            stats_.nvme_hits++;
            if (shadow_hit) {
                window_gain_us_ -= (cfg_.nvme_hit_cost_us - cfg_.vram_hit_cost_us);
            }
            account_transfer(dec, cfg_.unified_memory ? 0 : cfg_.expert_bytes, cfg_.expert_bytes, overlap_window_us);
        }

        // Check memory cap guard before any mutation
        check_memory_cap_guard();

        // Execute adaptive policy admission/eviction if active
        if (active_policy_ != ResidencyPolicy::STATIC_ROUTING_RANKED) {
            if (token_step != last_promotion_token_step_) {
                last_promotion_token_step_ = token_step;
                promotions_this_step_      = 0;
            }

            if (active_policy_ == ResidencyPolicy::GB10_UNIFIED_POOL) {
                if (hit_tier == ExpertTier::NVME && promotions_this_step_ < cfg_.max_promotions_per_step) {
                    promote_to_unified_pool(layer, expert, dec, overlap_window_us);
                }
            } else {
                // Discrete GPU adaptive policies: LRU, LFU, PREFETCH
                if (hit_tier != ExpertTier::VRAM && promotions_this_step_ < cfg_.max_promotions_per_step) {
                    promote_to_vram_discrete(layer, expert, dec, overlap_window_us);
                }
                if (active_policy_ == ResidencyPolicy::ADAPTIVE_PREFETCH &&
                    promotions_this_step_ < cfg_.max_promotions_per_step) {
                    maybe_prefetch_next(layer, expert, dec, overlap_window_us);
                }
            }
        }

        dec.final_tier = ls.experts[static_cast<size_t>(expert)].tier;

        // Periodic overhead-vs-gain evaluation with hysteresis
        if (active_policy_ != ResidencyPolicy::STATIC_ROUTING_RANKED &&
            active_policy_ != ResidencyPolicy::GB10_UNIFIED_POOL &&
            cfg_.eval_window_steps > 0 &&
            window_accesses_ >= cfg_.eval_window_steps) {
            evaluate_window_and_maybe_fallback();
        }

        return dec;
    }

    // Convenience helper to record a full top-K routing set for one layer at one token step.
    void record_layer_routes(
        int layer,
        const int* experts,
        int top_k,
        uint64_t token_step,
        double overlap_window_us = 0.0
    ) {
        if (!experts || top_k <= 0) return;
        for (int k = 0; k < top_k; ++k) {
            record_route(layer, experts[k], token_step, overlap_window_us);
        }
    }

    ExpertTier expert_tier(int layer, int expert) const {
        if (!initialized_ || layer < 0 || layer >= cfg_.num_layers ||
            expert < 0 || expert >= cfg_.experts_per_layer) {
            return ExpertTier::NVME;
        }
        return layers_[static_cast<size_t>(layer)].experts[static_cast<size_t>(expert)].tier;
    }

    ResidencyPolicy active_policy() const { return active_policy_; }
    ResidencyPolicy requested_policy() const { return cfg_.requested_policy; }
    bool fallback_triggered() const { return fallback_triggered_; }
    const std::string& fallback_reason() const { return fallback_reason_; }
    const ResidencyConfig& config() const { return cfg_; }
    const ResidencyTierLedger& ledger() const { return ledger_; }

    ResidencyTelemetry snapshot() const {
        ResidencyTelemetry t = stats_;
        t.requested_policy   = cfg_.requested_policy;
        t.active_policy      = active_policy_;
        t.fallback_triggered = fallback_triggered_;
        t.fallback_reason    = fallback_reason_;
        t.profile_name       = cfg_.profile_name;
        t.unified_memory     = cfg_.unified_memory;
        t.max_cpu_threads    = cfg_.max_cpu_threads;
        t.vram_cap_bytes     = cfg_.vram_cap_bytes;
        t.rss_cap_bytes      = cfg_.rss_cap_bytes;

        const ResidencyTierStats vs = ledger_.tier_stats(ResidencyLedgerTier::VRAM);
        const ResidencyTierStats rs = ledger_.tier_stats(ResidencyLedgerTier::HOST_RAM);
        const ResidencyTierStats us = ledger_.tier_stats(ResidencyLedgerTier::UNIFIED_MANAGED);
        t.ledger_vram_bytes         = vs.live_bytes;
        t.ledger_ram_bytes          = rs.live_bytes;
        t.ledger_unified_bytes      = us.live_bytes;
        t.ledger_vram_peak_bytes    = vs.peak_bytes;
        t.ledger_ram_peak_bytes     = rs.peak_bytes;
        t.ledger_unified_peak_bytes = us.peak_bytes;
        t.ledger_total_live_bytes   = ledger_.total_live_bytes();
        t.ledger_rejected_allocs    = vs.rejected + rs.rejected + us.rejected;

        t.observed_vram_bytes       = observed_vram_bytes_;
        t.observed_rss_bytes        = observed_rss_bytes_;
        t.observed_vram_peak_bytes  = observed_vram_peak_bytes_;
        t.observed_rss_peak_bytes   = observed_rss_peak_bytes_;

        t.placed_vram_experts    = 0;
        t.placed_ram_experts     = 0;
        t.placed_nvme_experts    = 0;
        t.placed_unified_experts = 0;
        for (const auto& ls : layers_) {
            t.placed_vram_experts    += ls.vram_count;
            t.placed_ram_experts     += ls.ram_count;
            t.placed_nvme_experts    += ls.nvme_count;
            t.placed_unified_experts += ls.unified_count;
        }
        t.reuse_hist = reuse_hist_;
        return t;
    }

    // Serialize complete placement, hit/miss, overlap, reuse-distance, and
    // separated ledger-vs-observed memory telemetry to JSON.
    std::string to_json() const {
        const ResidencyTelemetry t = snapshot();
        std::ostringstream os;
        os << std::fixed << std::setprecision(4);
        os << "{"
           << "\"requested_policy\":\"" << residency_policy_name(t.requested_policy) << "\""
           << ",\"active_policy\":\"" << residency_policy_name(t.active_policy) << "\""
           << ",\"fallback_triggered\":" << (t.fallback_triggered ? "true" : "false")
           << ",\"fallback_reason\":\"" << json_escape(t.fallback_reason) << "\""
           << ",\"profile_name\":\"" << json_escape(t.profile_name) << "\""
           << ",\"unified_memory\":" << (t.unified_memory ? "true" : "false")
           << ",\"max_cpu_threads\":" << t.max_cpu_threads
           << ",\"caps\":{"
           << "\"vram_cap_bytes\":" << t.vram_cap_bytes
           << ",\"rss_cap_bytes\":" << t.rss_cap_bytes
           << ",\"vram_cap_mib\":" << to_mib(t.vram_cap_bytes)
           << ",\"rss_cap_mib\":" << to_mib(t.rss_cap_bytes)
           << "}"
           << ",\"memory\":{"
           << "\"ledger\":{"
           << "\"vram_bytes\":" << t.ledger_vram_bytes
           << ",\"ram_bytes\":" << t.ledger_ram_bytes
           << ",\"unified_bytes\":" << t.ledger_unified_bytes
           << ",\"vram_peak_bytes\":" << t.ledger_vram_peak_bytes
           << ",\"ram_peak_bytes\":" << t.ledger_ram_peak_bytes
           << ",\"unified_peak_bytes\":" << t.ledger_unified_peak_bytes
           << ",\"total_live_bytes\":" << t.ledger_total_live_bytes
           << ",\"vram_mib\":" << to_mib(t.ledger_vram_bytes)
           << ",\"ram_mib\":" << to_mib(t.ledger_ram_bytes)
           << ",\"unified_mib\":" << to_mib(t.ledger_unified_bytes)
           << ",\"rejected_allocs\":" << t.ledger_rejected_allocs
           << "},\"observed\":{"
           << "\"vram_bytes\":" << t.observed_vram_bytes
           << ",\"rss_bytes\":" << t.observed_rss_bytes
           << ",\"vram_peak_bytes\":" << t.observed_vram_peak_bytes
           << ",\"rss_peak_bytes\":" << t.observed_rss_peak_bytes
           << ",\"vram_mib\":" << to_mib(t.observed_vram_bytes)
           << ",\"rss_mib\":" << to_mib(t.observed_rss_bytes)
           << "}}"
           << ",\"placements\":{"
           << "\"vram_experts\":" << t.placed_vram_experts
           << ",\"ram_experts\":" << t.placed_ram_experts
           << ",\"nvme_experts\":" << t.placed_nvme_experts
           << ",\"unified_experts\":" << t.placed_unified_experts
           << "}"
           << ",\"routing\":{"
           << "\"total_accesses\":" << t.total_accesses
           << ",\"vram_hits\":" << t.vram_hits
           << ",\"ram_hits\":" << t.ram_hits
           << ",\"nvme_hits\":" << t.nvme_hits
           << ",\"unified_hits\":" << t.unified_hits
           << ",\"vram_hit_rate\":" << t.vram_hit_rate()
           << ",\"fast_tier_hit_rate\":" << t.fast_tier_hit_rate()
           << ",\"ram_hit_rate\":" << t.ram_hit_rate()
           << ",\"nvme_miss_rate\":" << t.nvme_miss_rate()
           << ",\"static_shadow_hit_rate\":" << t.static_shadow_hit_rate()
           << "}"
           << ",\"migrations\":{"
           << "\"admissions\":" << t.admissions
           << ",\"evictions\":" << t.evictions
           << ",\"promotions_ram_to_vram\":" << t.promotions_ram_to_vram
           << ",\"promotions_nvme_to_vram\":" << t.promotions_nvme_to_vram
           << ",\"promotions_nvme_to_ram\":" << t.promotions_nvme_to_ram
           << ",\"promotions_nvme_to_unified\":" << t.promotions_nvme_to_unified
           << ",\"demotions_vram_to_ram\":" << t.demotions_vram_to_ram
           << ",\"demotions_ram_to_nvme\":" << t.demotions_ram_to_nvme
           << ",\"demotions_unified_to_nvme\":" << t.demotions_unified_to_nvme
           << ",\"prefetch_issued\":" << t.prefetch_issued
           << ",\"prefetch_hits\":" << t.prefetch_hits
           << ",\"pcie_bytes_moved\":" << t.pcie_bytes_moved
           << ",\"nvme_bytes_moved\":" << t.nvme_bytes_moved
           << "}"
           << ",\"overlap\":{"
           << "\"total_transfer_us\":" << t.total_transfer_us
           << ",\"overlapped_us\":" << t.overlapped_us
           << ",\"exposed_stall_us\":" << t.exposed_stall_us
           << ",\"overlap_ratio\":" << t.overlap_ratio()
           << "}"
           << ",\"reuse_distance\":{"
           << "\"cold_misses\":" << t.reuse_hist.cold_misses
           << ",\"reuse_samples\":" << t.reuse_hist.reuse_samples
           << ",\"mean_distance\":" << t.reuse_hist.mean_distance()
           << ",\"buckets\":[";
        for (size_t i = 0; i < ReuseDistanceHistogram::kNumBuckets; ++i) {
            if (i > 0) os << ",";
            os << "{\"label\":\"" << ReuseDistanceHistogram::kBucketLabels[i]
               << "\",\"count\":" << t.reuse_hist.counts[i] << "}";
        }
        os << "]}}";
        return os.str();
    }

private:
    struct ExpertEntry {
        ExpertTier tier               = ExpertTier::NVME;
        uint64_t   access_count       = 0;
        uint64_t   last_access_clock  = 0;
        uint64_t   last_token_step    = 0;
        bool       seen               = false;
        bool       prefetched_pending = false;
    };

    struct LayerState {
        std::vector<ExpertEntry>                 experts;
        std::vector<uint8_t>                     static_shadow_fast;
        uint64_t                                 layer_clock        = 0;
        int                                      last_routed_expert = -1;
        std::unordered_map<uint64_t, uint32_t>   transitions;
        uint64_t                                 vram_count         = 0;
        uint64_t                                 ram_count          = 0;
        uint64_t                                 nvme_count         = 0;
        uint64_t                                 unified_count      = 0;
    };

    static std::string expert_tag(int layer, int expert) {
        return "exp_l" + std::to_string(layer) + "_e" + std::to_string(expert);
    }

    static double to_mib(uint64_t bytes) {
        return static_cast<double>(bytes) / static_cast<double>(kMiB);
    }

    static std::string json_escape(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            if (c == '"' || c == '\\') {
                out.push_back('\\');
                out.push_back(c);
            } else if (static_cast<unsigned char>(c) >= 0x20) {
                out.push_back(c);
            }
        }
        return out;
    }

    std::vector<int> build_ranked_order(
        int layer,
        const std::vector<std::vector<uint32_t>>& counts
    ) const {
        std::vector<int> order(static_cast<size_t>(cfg_.experts_per_layer));
        for (int e = 0; e < cfg_.experts_per_layer; ++e) order[static_cast<size_t>(e)] = e;
        if (layer >= 0 && static_cast<size_t>(layer) < counts.size() &&
            counts[static_cast<size_t>(layer)].size() >= static_cast<size_t>(cfg_.experts_per_layer)) {
            const auto& lc = counts[static_cast<size_t>(layer)];
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return lc[static_cast<size_t>(a)] > lc[static_cast<size_t>(b)];
            });
        }
        return order;
    }

    void trigger_fallback(const char* reason) {
        if (!fallback_triggered_) {
            fallback_triggered_ = true;
            fallback_reason_    = reason ? reason : "safe_fallback";
        }
        active_policy_ = ResidencyPolicy::STATIC_ROUTING_RANKED;
    }

    void check_memory_cap_guard() {
        if (active_policy_ == ResidencyPolicy::STATIC_ROUTING_RANKED) return;
        const double guard = std::clamp(cfg_.cap_guard_ratio, 0.50, 1.0);
        if (cfg_.unified_memory) {
            const uint64_t obs = std::max(observed_vram_bytes_, observed_rss_bytes_);
            const uint64_t limit = static_cast<uint64_t>(static_cast<double>(cfg_.vram_cap_bytes) * guard);
            if (obs > limit && obs > 0) {
                trigger_fallback("observed_unified_cap_approached");
            }
        } else {
            const uint64_t vram_limit = static_cast<uint64_t>(static_cast<double>(cfg_.vram_cap_bytes) * guard);
            const uint64_t rss_limit  = static_cast<uint64_t>(static_cast<double>(cfg_.rss_cap_bytes) * guard);
            if ((observed_vram_bytes_ > vram_limit && observed_vram_bytes_ > 0) ||
                (observed_rss_bytes_ > rss_limit && observed_rss_bytes_ > 0)) {
                trigger_fallback("observed_memory_cap_approached");
            }
        }
    }

    double transfer_time_us(uint64_t pcie_bytes, uint64_t nvme_bytes) const {
        const double pcie_gbps = std::max(0.1, cfg_.pcie_bandwidth_gbps);
        const double nvme_gbps = std::max(0.1, cfg_.nvme_bandwidth_gbps);
        // bytes / (GB/s) = ns -> / 1000.0 = us
        const double pcie_us = static_cast<double>(pcie_bytes) / (pcie_gbps * 1000.0);
        const double nvme_us = static_cast<double>(nvme_bytes) / (nvme_gbps * 1000.0);
        return pcie_us + nvme_us;
    }

    void account_transfer(
        ResidencyDecision& dec,
        uint64_t pcie_bytes,
        uint64_t nvme_bytes,
        double overlap_window_us
    ) {
        if (pcie_bytes == 0 && nvme_bytes == 0) return;
        const double t_us  = transfer_time_us(pcie_bytes, nvme_bytes);
        const double ov_us = std::min(t_us, std::max(0.0, overlap_window_us));
        const double st_us = std::max(0.0, t_us - ov_us);

        dec.pcie_bytes       += pcie_bytes;
        dec.nvme_bytes       += nvme_bytes;
        dec.transfer_us      += t_us;
        dec.overlapped_us    += ov_us;
        dec.exposed_stall_us += st_us;

        stats_.pcie_bytes_moved += pcie_bytes;
        stats_.nvme_bytes_moved += nvme_bytes;
        stats_.total_transfer_us += t_us;
        stats_.overlapped_us     += ov_us;
        stats_.exposed_stall_us  += st_us;
    }

    int select_victim(const LayerState& ls, ExpertTier tier, int exclude_expert) const {
        int victim = -1;
        uint64_t best_freq  = UINT64_MAX;
        uint64_t best_clock = UINT64_MAX;
        for (int e = 0; e < cfg_.experts_per_layer; ++e) {
            if (e == exclude_expert) continue;
            const ExpertEntry& ee = ls.experts[static_cast<size_t>(e)];
            if (ee.tier != tier) continue;
            if (active_policy_ == ResidencyPolicy::ADAPTIVE_LFU) {
                if (ee.access_count < best_freq ||
                    (ee.access_count == best_freq && ee.last_access_clock < best_clock)) {
                    best_freq  = ee.access_count;
                    best_clock = ee.last_access_clock;
                    victim     = e;
                }
            } else {
                // LRU (used by ADAPTIVE_LRU, ADAPTIVE_PREFETCH, GB10_UNIFIED_POOL)
                if (ee.last_access_clock < best_clock) {
                    best_clock = ee.last_access_clock;
                    victim     = e;
                }
            }
        }
        return victim;
    }

    void promote_to_unified_pool(
        int layer,
        int expert,
        ResidencyDecision& dec,
        double overlap_window_us
    ) {
        LayerState& ls = layers_[static_cast<size_t>(layer)];
        ExpertEntry& ee = ls.experts[static_cast<size_t>(expert)];
        if (ee.tier == ExpertTier::UNIFIED_POOL) return;

        // First try direct admission if unified pool has headroom
        if (ledger_.try_reserve(ResidencyLedgerTier::UNIFIED_MANAGED, cfg_.expert_bytes) == ResidencyAllocError::OK) {
            if (ledger_.record_alloc(ResidencyLedgerTier::UNIFIED_MANAGED, expert_tag(layer, expert), cfg_.expert_bytes) == ResidencyAllocError::OK) {
                ee.tier = ExpertTier::UNIFIED_POOL;
                ls.nvme_count--;
                ls.unified_count++;
                stats_.admissions++;
                stats_.promotions_nvme_to_unified++;
                dec.admitted = true;
                promotions_this_step_++;
                return;
            }
        }

        // Otherwise evict LRU victim in unified pool to NVMe, then admit
        int victim = select_victim(ls, ExpertTier::UNIFIED_POOL, expert);
        if (victim < 0) return;

        if (ledger_.record_free(ResidencyLedgerTier::UNIFIED_MANAGED, expert_tag(layer, victim), cfg_.expert_bytes) != ResidencyAllocError::OK) {
            return;
        }
        ls.experts[static_cast<size_t>(victim)].tier = ExpertTier::NVME;
        ls.experts[static_cast<size_t>(victim)].prefetched_pending = false;
        ls.unified_count--;
        ls.nvme_count++;
        stats_.evictions++;
        stats_.demotions_unified_to_nvme++;
        window_evictions_++;
        dec.evicted        = true;
        dec.evicted_expert = victim;

        if (ledger_.record_alloc(ResidencyLedgerTier::UNIFIED_MANAGED, expert_tag(layer, expert), cfg_.expert_bytes) == ResidencyAllocError::OK) {
            ee.tier = ExpertTier::UNIFIED_POOL;
            ls.nvme_count--;
            ls.unified_count++;
            stats_.admissions++;
            stats_.promotions_nvme_to_unified++;
            dec.admitted = true;
            promotions_this_step_++;
            // Zero PCIe staging on GB10 unified memory; NVMe read already accounted on miss
            (void)overlap_window_us;
        }
    }

    bool promote_to_vram_discrete(
        int layer,
        int expert,
        ResidencyDecision& dec,
        double overlap_window_us,
        bool is_prefetch = false
    ) {
        LayerState& ls = layers_[static_cast<size_t>(layer)];
        ExpertEntry& ee = ls.experts[static_cast<size_t>(expert)];
        if (ee.tier == ExpertTier::VRAM) return false;

        const ExpertTier orig_tier = ee.tier;

        // Try direct admission if VRAM has free headroom within hard cap
        if (ledger_.try_reserve(ResidencyLedgerTier::VRAM, cfg_.expert_bytes) == ResidencyAllocError::OK) {
            if (orig_tier == ExpertTier::HOST_RAM) {
                (void)ledger_.record_free(ResidencyLedgerTier::HOST_RAM, expert_tag(layer, expert), cfg_.expert_bytes);
                ls.ram_count--;
            } else {
                ls.nvme_count--;
            }
            if (ledger_.record_alloc(ResidencyLedgerTier::VRAM, expert_tag(layer, expert), cfg_.expert_bytes) == ResidencyAllocError::OK) {
                ee.tier = ExpertTier::VRAM;
                ee.prefetched_pending = is_prefetch;
                ls.vram_count++;
                stats_.admissions++;
                if (orig_tier == ExpertTier::HOST_RAM) stats_.promotions_ram_to_vram++;
                else stats_.promotions_nvme_to_vram++;
                dec.admitted = true;
                promotions_this_step_++;
                if (is_prefetch) {
                    account_transfer(dec, cfg_.expert_bytes,
                                     orig_tier == ExpertTier::NVME ? cfg_.expert_bytes : 0,
                                     overlap_window_us);
                }
                return true;
            }
        }

        // Need to evict a victim from VRAM in this layer
        int victim = select_victim(ls, ExpertTier::VRAM, expert);
        if (victim < 0) return false;

        // LFU admission filter: only replace if candidate frequency >= victim frequency
        if (active_policy_ == ResidencyPolicy::ADAPTIVE_LFU && !is_prefetch) {
            if (ee.access_count < ls.experts[static_cast<size_t>(victim)].access_count) {
                return false;
            }
        }

        // Free victim from VRAM
        if (ledger_.record_free(ResidencyLedgerTier::VRAM, expert_tag(layer, victim), cfg_.expert_bytes) != ResidencyAllocError::OK) {
            return false;
        }
        ls.vram_count--;
        ls.experts[static_cast<size_t>(victim)].prefetched_pending = false;

        // Free incoming expert from HOST_RAM if it was there (frees a RAM slot for the victim)
        if (orig_tier == ExpertTier::HOST_RAM) {
            (void)ledger_.record_free(ResidencyLedgerTier::HOST_RAM, expert_tag(layer, expert), cfg_.expert_bytes);
            ls.ram_count--;
        } else {
            ls.nvme_count--;
        }

        // Place evicted victim into HOST_RAM if cap permits, else demote to NVMe
        if (ledger_.record_alloc(ResidencyLedgerTier::HOST_RAM, expert_tag(layer, victim), cfg_.expert_bytes) == ResidencyAllocError::OK) {
            ls.experts[static_cast<size_t>(victim)].tier = ExpertTier::HOST_RAM;
            ls.ram_count++;
            stats_.demotions_vram_to_ram++;
        } else {
            ls.experts[static_cast<size_t>(victim)].tier = ExpertTier::NVME;
            ls.nvme_count++;
            stats_.demotions_ram_to_nvme++;
        }

        // Admit incoming expert into VRAM (strictly bounded by ledger)
        if (ledger_.record_alloc(ResidencyLedgerTier::VRAM, expert_tag(layer, expert), cfg_.expert_bytes) == ResidencyAllocError::OK) {
            ee.tier = ExpertTier::VRAM;
            ee.prefetched_pending = is_prefetch;
            ls.vram_count++;
            stats_.admissions++;
            stats_.evictions++;
            window_evictions_++;
            if (orig_tier == ExpertTier::HOST_RAM) stats_.promotions_ram_to_vram++;
            else stats_.promotions_nvme_to_vram++;

            dec.admitted       = true;
            dec.evicted        = true;
            dec.evicted_expert = victim;
            promotions_this_step_++;

            // Migration overhead accounting (swap transfer over PCIe)
            const double mig_us = transfer_time_us(cfg_.expert_bytes, 0);
            const double mig_ov = std::min(mig_us, std::max(0.0, overlap_window_us));
            const double mig_st = std::max(0.0, mig_us - mig_ov);
            window_migration_stall_us_ += mig_st;
            if (is_prefetch) {
                account_transfer(dec, cfg_.expert_bytes,
                                 orig_tier == ExpertTier::NVME ? cfg_.expert_bytes : 0,
                                 overlap_window_us);
            }
            return true;
        }

        // Defensive rollback if ledger refused admission
        ee.tier = ExpertTier::NVME;
        ls.nvme_count++;
        return false;
    }

    void maybe_prefetch_next(
        int layer,
        int current_expert,
        ResidencyDecision& dec,
        double overlap_window_us
    ) {
        const LayerState& ls = layers_[static_cast<size_t>(layer)];
        int best_next = -1;
        uint32_t best_cnt = 1; // Require at least 2 observed transitions to prefetch
        const uint64_t prefix = static_cast<uint64_t>(current_expert) << 16;
        for (const auto& kv : ls.transitions) {
            if ((kv.first & ~0xFFFFULL) != prefix) continue;
            int cand = static_cast<int>(kv.first & 0xFFFFULL);
            if (cand == current_expert || cand < 0 || cand >= cfg_.experts_per_layer) continue;
            if (ls.experts[static_cast<size_t>(cand)].tier == ExpertTier::VRAM) continue;
            if (kv.second > best_cnt) {
                best_cnt  = kv.second;
                best_next = cand;
            }
        }
        if (best_next >= 0) {
            ResidencyDecision pf_dec{};
            if (promote_to_vram_discrete(layer, best_next, pf_dec, overlap_window_us, true)) {
                stats_.prefetch_issued++;
                dec.prefetched        = true;
                dec.prefetched_expert = best_next;
                dec.pcie_bytes       += pf_dec.pcie_bytes;
                dec.nvme_bytes       += pf_dec.nvme_bytes;
                dec.transfer_us      += pf_dec.transfer_us;
                dec.overlapped_us    += pf_dec.overlapped_us;
                dec.exposed_stall_us += pf_dec.exposed_stall_us;
            }
        }
    }

    void evaluate_window_and_maybe_fallback() {
        const double fast_rate   = static_cast<double>(window_fast_hits_) / static_cast<double>(window_accesses_);
        const double shadow_rate = static_cast<double>(window_shadow_hits_) / static_cast<double>(window_accesses_);
        const bool overhead_exceeds_gain =
            (window_evictions_ > 0) &&
            ((window_migration_stall_us_ > window_gain_us_) ||
             (fast_rate + 1e-9 < shadow_rate + cfg_.min_hit_rate_gain));

        if (overhead_exceeds_gain) {
            unhelpful_windows_++;
            if (unhelpful_windows_ >= std::max(1, cfg_.hysteresis_windows)) {
                trigger_fallback("adaptation_overhead_exceeds_gain");
            }
        } else {
            unhelpful_windows_ = 0;
        }

        window_accesses_           = 0;
        window_fast_hits_          = 0;
        window_shadow_hits_        = 0;
        window_evictions_          = 0;
        window_migration_stall_us_ = 0.0;
        window_gain_us_            = 0.0;
    }

    ResidencyConfig  cfg_{};
    ResidencyPolicy  active_policy_      = ResidencyPolicy::STATIC_ROUTING_RANKED;
    bool             initialized_        = false;
    bool             fallback_triggered_ = false;
    std::string      fallback_reason_;

    ResidencyTierLedger ledger_{};
    std::vector<LayerState> layers_;
    ReuseDistanceHistogram  reuse_hist_{};
    ResidencyTelemetry      stats_{};

    uint64_t observed_vram_bytes_       = 0;
    uint64_t observed_rss_bytes_        = 0;
    uint64_t observed_vram_peak_bytes_  = 0;
    uint64_t observed_rss_peak_bytes_   = 0;

    uint64_t last_promotion_token_step_ = UINT64_MAX;
    int      promotions_this_step_      = 0;

    int      unhelpful_windows_         = 0;
    uint64_t window_accesses_           = 0;
    uint64_t window_fast_hits_          = 0;
    uint64_t window_shadow_hits_        = 0;
    uint64_t window_evictions_          = 0;
    double   window_migration_stall_us_ = 0.0;
    double   window_gain_us_            = 0.0;
};


// ---------------------------------------------------------------------------
// ColdExpertBackupRing: Async idle-PCIe backup ring for zero-stall VRAM swaps.
// Controlled by ZAKO_EXPERT_BACKUP_MIB (default 1024 MiB, 0 = disabled).
// When a cold VRAM expert is pre-backed up in pinned host RAM, eviction skips
// blocking D2H and executes an O(1) host backup handoff + immediate H2D load.
// ---------------------------------------------------------------------------
inline size_t expert_backup_mib_from_env() {
    const char* env = std::getenv("ZAKO_EXPERT_BACKUP_MIB");
    if (!env || env[0] == '\0') return 1024ULL;
    long v = std::strtol(env, nullptr, 10);
    return (v <= 0) ? 0ULL : static_cast<size_t>(v);
}

class ColdExpertBackupRing {
public:
    struct Slot {
        int layer = -1;
        int expert = -1;
        size_t offset = 0;
        size_t bytes = 0;
        uint64_t lru_tick = 0;
        bool staged = false;
        bool ready = false;
    };

    struct Stats {
        uint64_t backups_staged = 0;
        uint64_t backup_hits = 0;
        uint64_t backup_misses = 0;
        uint64_t invalidations = 0;
        uint64_t bytes_saved_d2h = 0;
    };

    void init(uint8_t* pinned_base, size_t capacity_bytes, size_t slot_stride_bytes) {
        reset();
        if (!pinned_base || capacity_bytes == 0 || slot_stride_bytes == 0) return;
        size_t n = capacity_bytes / slot_stride_bytes;
        if (n == 0) return;
        base_ = pinned_base;
        slot_stride_ = slot_stride_bytes;
        slots_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            slots_[i].offset = i * slot_stride_bytes;
        }
        enabled_ = true;
    }

    void reset() {
        base_ = nullptr;
        slot_stride_ = 0;
        slots_.clear();
        key_to_slot_.clear();
        tick_ = 0;
        enabled_ = false;
        stats_ = Stats{};
    }

    bool enabled() const noexcept { return enabled_ && !slots_.empty(); }
    size_t num_slots() const noexcept { return slots_.size(); }
    size_t slot_stride() const noexcept { return slot_stride_; }
    const Stats& stats() const noexcept { return stats_; }

    bool is_backed_up(int layer, int expert) const {
        auto it = key_to_slot_.find(make_key(layer, expert));
        if (it == key_to_slot_.end()) return false;
        const Slot& s = slots_[it->second];
        return s.ready && s.layer == layer && s.expert == expert;
    }

    bool is_staged_or_ready(int layer, int expert) const {
        auto it = key_to_slot_.find(make_key(layer, expert));
        if (it == key_to_slot_.end()) return false;
        const Slot& s = slots_[it->second];
        return (s.staged || s.ready) && s.layer == layer && s.expert == expert;
    }

    // Reserve a ring slot for an async D2H backup of (layer, expert).
    // Returns false if disabled, blob exceeds slot_stride, or already staged/ready.
    bool stage_backup(int layer, int expert, size_t bytes, uint8_t** out_dst) {
        if (!enabled() || bytes == 0 || bytes > slot_stride_ || !out_dst) return false;
        const uint64_t k = make_key(layer, expert);
        if (is_staged_or_ready(layer, expert)) return false;

        // Pick an empty slot first, otherwise LRU slot.
        size_t victim = 0;
        uint64_t best_tick = UINT64_MAX;
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (!slots_[i].staged && !slots_[i].ready) {
                victim = i;
                break;
            }
            if (slots_[i].lru_tick < best_tick) {
                best_tick = slots_[i].lru_tick;
                victim = i;
            }
        }
        Slot& s = slots_[victim];
        if (s.staged || s.ready) {
            key_to_slot_.erase(make_key(s.layer, s.expert));
        }
        s.layer = layer;
        s.expert = expert;
        s.bytes = bytes;
        s.lru_tick = ++tick_;
        s.staged = true;
        s.ready = false;
        key_to_slot_[k] = victim;
        *out_dst = base_ + s.offset;
        stats_.backups_staged++;
        return true;
    }

    // Mark all currently staged backups as ready (call after async D2H event completes).
    void mark_all_staged_ready() {
        for (auto& s : slots_) {
            if (s.staged) {
                s.staged = false;
                s.ready = true;
            }
        }
    }

    // Consume a ready backup for (layer, expert) during eviction.
    // On hit: returns host pointer + bytes so caller skips D2H completely.
    bool take_backup(int layer, int expert, const uint8_t** out_src, size_t* out_bytes) {
        if (!enabled() || !out_src || !out_bytes) {
            stats_.backup_misses++;
            return false;
        }
        const uint64_t k = make_key(layer, expert);
        auto it = key_to_slot_.find(k);
        if (it == key_to_slot_.end()) {
            stats_.backup_misses++;
            return false;
        }
        Slot& s = slots_[it->second];
        if (!s.ready || s.layer != layer || s.expert != expert) {
            stats_.backup_misses++;
            return false;
        }
        *out_src = base_ + s.offset;
        *out_bytes = s.bytes;
        stats_.backup_hits++;
        stats_.bytes_saved_d2h += s.bytes;
        key_to_slot_.erase(it);
        s.layer = -1;
        s.expert = -1;
        s.bytes = 0;
        s.staged = false;
        s.ready = false;
        return true;
    }

    void invalidate(int layer, int expert) {
        auto it = key_to_slot_.find(make_key(layer, expert));
        if (it == key_to_slot_.end()) return;
        Slot& s = slots_[it->second];
        s.layer = -1;
        s.expert = -1;
        s.bytes = 0;
        s.staged = false;
        s.ready = false;
        key_to_slot_.erase(it);
        stats_.invalidations++;
    }

private:
    static uint64_t make_key(int layer, int expert) noexcept {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(expert));
    }

    uint8_t* base_ = nullptr;
    size_t slot_stride_ = 0;
    std::vector<Slot> slots_;
    std::unordered_map<uint64_t, size_t> key_to_slot_;
    uint64_t tick_ = 0;
    bool enabled_ = false;
    Stats stats_{};
};

} // namespace bw_contract
