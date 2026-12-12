#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "hw_detect.hpp"

namespace bw_contract {

enum class MemoryTier : size_t {
    VRAM = 0,
    PINNED_UVA = 1,
    UNIFIED_MANAGED = 2,
    HOST_RAM = 3,
    COUNT = 4,
};

inline const char* memory_tier_name(MemoryTier tier) {
    switch (tier) {
        case MemoryTier::VRAM:            return "vram";
        case MemoryTier::PINNED_UVA:      return "pinned_uva";
        case MemoryTier::UNIFIED_MANAGED: return "unified_managed";
        case MemoryTier::HOST_RAM:        return "host_ram";
        case MemoryTier::COUNT:           break;
    }
    return "unknown";
}

enum class AllocError {
    OK = 0,
    OVER_CAP,
    INVALID_SIZE,
    INVALID_TAG,
    DOUBLE_FREE,
    UNDERFLOW,
    ALLOC_FAILED,
    INVALID_TIER,
};

inline const char* alloc_error_name(AllocError err) {
    switch (err) {
        case AllocError::OK:           return "ok";
        case AllocError::OVER_CAP:     return "over_cap";
        case AllocError::INVALID_SIZE: return "invalid_size";
        case AllocError::INVALID_TAG:  return "invalid_tag";
        case AllocError::DOUBLE_FREE:  return "double_free";
        case AllocError::UNDERFLOW:    return "underflow";
        case AllocError::ALLOC_FAILED: return "alloc_failed";
        case AllocError::INVALID_TIER: return "invalid_tier";
    }
    return "unknown";
}

struct TagAccounting {
    uint64_t live_bytes  = 0;
    uint64_t peak_bytes  = 0;
    uint64_t alloc_count = 0;
    uint64_t free_count  = 0;
};

struct TierStats {
    MemoryTier tier       = MemoryTier::VRAM;
    uint64_t   live_bytes = 0;
    uint64_t   peak_bytes = 0;
    uint64_t   cap_bytes  = 0; // 0 means uncapped unless configured
    uint64_t   rejected   = 0;
};

// Thread-safe, header-only hard resource cap enforcer and allocation ledger.
// Rejects over-cap reservations/allocations with AllocError::OVER_CAP before OOM.
class AllocationLedger {
public:
    static constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    static constexpr size_t   kNumTiers = static_cast<size_t>(MemoryTier::COUNT);

    AllocationLedger() {
        for (size_t i = 0; i < kNumTiers; ++i) {
            tiers_[i].tier = static_cast<MemoryTier>(i);
        }
    }

    void set_tier_cap_bytes(MemoryTier tier, uint64_t cap_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) return;
        tiers_[idx(tier)].cap_bytes = cap_bytes;
    }

    void set_tier_cap_mb(MemoryTier tier, uint64_t cap_mb) {
        set_tier_cap_bytes(tier, cap_mb * kMiB);
    }

    // Optional aggregate unified pool cap (e.g., GB10 shared VRAM+RAM pool).
    // When > 0, sum of live bytes across all tiers cannot exceed this cap.
    void set_unified_pool_cap_bytes(uint64_t cap_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        unified_pool_cap_bytes_ = cap_bytes;
    }

    void set_unified_pool_cap_mb(uint64_t cap_mb) {
        set_unified_pool_cap_bytes(cap_mb * kMiB);
    }

    // Configure hard tier caps directly from HardwareCapabilityPlan.
    void configure_from_plan(const HardwareCapabilityPlan& plan) {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t vram_bytes = static_cast<uint64_t>(std::max(0, plan.vram_cap_mb)) * kMiB;
        const uint64_t ram_bytes  = static_cast<uint64_t>(std::max(0, plan.ram_cap_mb)) * kMiB;
        if (plan.use_unified_memory) {
            tiers_[idx(MemoryTier::VRAM)].cap_bytes            = vram_bytes;
            tiers_[idx(MemoryTier::PINNED_UVA)].cap_bytes      = 0; // unused on zero-copy unified memory
            tiers_[idx(MemoryTier::UNIFIED_MANAGED)].cap_bytes = vram_bytes;
            tiers_[idx(MemoryTier::HOST_RAM)].cap_bytes        = ram_bytes;
            unified_pool_cap_bytes_                            = vram_bytes;
        } else {
            tiers_[idx(MemoryTier::VRAM)].cap_bytes            = vram_bytes;
            tiers_[idx(MemoryTier::PINNED_UVA)].cap_bytes      = ram_bytes;
            tiers_[idx(MemoryTier::UNIFIED_MANAGED)].cap_bytes = vram_bytes;
            tiers_[idx(MemoryTier::HOST_RAM)].cap_bytes        = ram_bytes;
            unified_pool_cap_bytes_                            = 0;
        }
    }

    // Check whether reserving `bytes` in `tier` would fit within hard caps without mutating state.
    [[nodiscard]] AllocError try_reserve(MemoryTier tier, uint64_t bytes) const {
        std::lock_guard<std::mutex> lk(mu_);
        return check_reserve_locked(tier, bytes);
    }

    // Atomically validate hard cap and record a live allocation under `tag`.
    [[nodiscard]] AllocError record_alloc(MemoryTier tier, const std::string& tag, uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) return AllocError::INVALID_TIER;
        if (tag.empty()) return AllocError::INVALID_TAG;
        if (bytes == 0)  return AllocError::INVALID_SIZE;

        AllocError chk = check_reserve_locked(tier, bytes);
        if (chk != AllocError::OK) {
            tiers_[idx(tier)].rejected++;
            return chk;
        }

        TierStats& ts = tiers_[idx(tier)];
        ts.live_bytes += bytes;
        if (ts.live_bytes > ts.peak_bytes) {
            ts.peak_bytes = ts.live_bytes;
        }

        TagAccounting& ta = tags_[idx(tier)][tag];
        ta.live_bytes += bytes;
        if (ta.live_bytes > ta.peak_bytes) {
            ta.peak_bytes = ta.live_bytes;
        }
        ta.alloc_count++;

        const uint64_t tot = total_live_bytes_locked();
        if (tot > total_peak_bytes_) {
            total_peak_bytes_ = tot;
        }
        return AllocError::OK;
    }

    // Release `bytes` previously recorded under `tag` in `tier`.
    [[nodiscard]] AllocError record_free(MemoryTier tier, const std::string& tag, uint64_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) return AllocError::INVALID_TIER;
        if (tag.empty()) return AllocError::INVALID_TAG;
        if (bytes == 0)  return AllocError::INVALID_SIZE;

        auto& tier_tags = tags_[idx(tier)];
        auto it = tier_tags.find(tag);
        if (it == tier_tags.end() || it->second.live_bytes == 0) {
            return AllocError::DOUBLE_FREE;
        }
        if (bytes > it->second.live_bytes || bytes > tiers_[idx(tier)].live_bytes) {
            return AllocError::UNDERFLOW;
        }

        it->second.live_bytes -= bytes;
        it->second.free_count++;
        tiers_[idx(tier)].live_bytes -= bytes;
        return AllocError::OK;
    }

    // Release all currently live bytes for `tag` in `tier`.
    [[nodiscard]] AllocError release_tag(MemoryTier tier, const std::string& tag) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) return AllocError::INVALID_TIER;
        if (tag.empty()) return AllocError::INVALID_TAG;
        auto& tier_tags = tags_[idx(tier)];
        auto it = tier_tags.find(tag);
        if (it == tier_tags.end() || it->second.live_bytes == 0) {
            return AllocError::DOUBLE_FREE;
        }
        const uint64_t live = it->second.live_bytes;
        it->second.live_bytes = 0;
        it->second.free_count++;
        tiers_[idx(tier)].live_bytes -= live;
        return AllocError::OK;
    }

    uint64_t live_bytes(MemoryTier tier) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) return 0;
        return tiers_[idx(tier)].live_bytes;
    }

    uint64_t peak_bytes(MemoryTier tier) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) return 0;
        return tiers_[idx(tier)].peak_bytes;
    }

    uint64_t cap_bytes(MemoryTier tier) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) return 0;
        return tiers_[idx(tier)].cap_bytes;
    }

    uint64_t unified_pool_cap_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return unified_pool_cap_bytes_;
    }

    uint64_t headroom_bytes(MemoryTier tier) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) return 0;
        const TierStats& ts = tiers_[idx(tier)];
        uint64_t tier_headroom = (ts.cap_bytes > 0)
            ? ((ts.live_bytes < ts.cap_bytes) ? (ts.cap_bytes - ts.live_bytes) : 0ULL)
            : UINT64_MAX;
        if (unified_pool_cap_bytes_ > 0) {
            const uint64_t tot = total_live_bytes_locked();
            const uint64_t pool_headroom = (tot < unified_pool_cap_bytes_)
                ? (unified_pool_cap_bytes_ - tot)
                : 0ULL;
            tier_headroom = std::min(tier_headroom, pool_headroom);
        }
        return tier_headroom;
    }

    uint64_t total_live_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_live_bytes_locked();
    }

    uint64_t total_peak_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_peak_bytes_;
    }

    TierStats tier_stats(MemoryTier tier) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) {
            TierStats invalid{};
            invalid.tier = tier;
            return invalid;
        }
        return tiers_[idx(tier)];
    }

    TagAccounting tag_stats(MemoryTier tier, const std::string& tag) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_valid_tier(tier)) return TagAccounting{};
        const auto& tier_tags = tags_[idx(tier)];
        auto it = tier_tags.find(tag);
        if (it == tier_tags.end()) return TagAccounting{};
        return it->second;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < kNumTiers; ++i) {
            tiers_[i].live_bytes = 0;
            tiers_[i].peak_bytes = 0;
            tiers_[i].rejected   = 0;
            tags_[i].clear();
        }
        total_peak_bytes_ = 0;
    }

    // Compact JSON telemetry suitable for /health and release certs.
    std::string format_json(bool include_tags = true) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream os;
        os << std::fixed << std::setprecision(2);
        const uint64_t tot_live = total_live_bytes_locked();
        os << "{\"total_live_mb\":" << to_mib(tot_live)
           << ",\"total_peak_mb\":" << to_mib(total_peak_bytes_)
           << ",\"unified_pool_cap_mb\":" << to_mib(unified_pool_cap_bytes_)
           << ",\"tiers\":{";
        for (size_t i = 0; i < kNumTiers; ++i) {
            if (i > 0) os << ",";
            const TierStats& ts = tiers_[i];
            os << "\"" << memory_tier_name(ts.tier) << "\":{"
               << "\"live_mb\":" << to_mib(ts.live_bytes)
               << ",\"peak_mb\":" << to_mib(ts.peak_bytes)
               << ",\"cap_mb\":" << to_mib(ts.cap_bytes)
               << ",\"live_bytes\":" << ts.live_bytes
               << ",\"peak_bytes\":" << ts.peak_bytes
               << ",\"cap_bytes\":" << ts.cap_bytes
               << ",\"rejected\":" << ts.rejected;
            if (include_tags) {
                os << ",\"tags\":{";
                std::vector<std::string> keys;
                keys.reserve(tags_[i].size());
                for (const auto& kv : tags_[i]) keys.push_back(kv.first);
                std::sort(keys.begin(), keys.end());
                for (size_t k = 0; k < keys.size(); ++k) {
                    if (k > 0) os << ",";
                    const TagAccounting& ta = tags_[i].at(keys[k]);
                    os << "\"" << json_escape(keys[k]) << "\":{"
                       << "\"live_bytes\":" << ta.live_bytes
                       << ",\"peak_bytes\":" << ta.peak_bytes
                       << ",\"allocs\":" << ta.alloc_count
                       << ",\"frees\":" << ta.free_count
                       << "}";
                }
                os << "}";
            }
            os << "}";
        }
        os << "}}";
        return os.str();
    }

    // Compact human-readable telemetry line for startup logs and certs.
    std::string format_text() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream os;
        os << std::fixed << std::setprecision(1);
        os << "alloc_ledger total_live=" << to_mib(total_live_bytes_locked())
           << "MiB total_peak=" << to_mib(total_peak_bytes_) << "MiB";
        if (unified_pool_cap_bytes_ > 0) {
            os << " unified_cap=" << to_mib(unified_pool_cap_bytes_) << "MiB";
        }
        for (size_t i = 0; i < kNumTiers; ++i) {
            const TierStats& ts = tiers_[i];
            os << " | " << memory_tier_name(ts.tier) << "="
               << to_mib(ts.live_bytes) << "/" << to_mib(ts.peak_bytes) << "/";
            if (ts.cap_bytes > 0) {
                os << to_mib(ts.cap_bytes) << "MiB";
            } else {
                os << "uncapped";
            }
        }
        return os.str();
    }

private:
    static constexpr bool is_valid_tier(MemoryTier tier) {
        return static_cast<size_t>(tier) < kNumTiers;
    }

    static constexpr size_t idx(MemoryTier tier) {
        return static_cast<size_t>(tier);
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

    uint64_t total_live_bytes_locked() const {
        uint64_t sum = 0;
        for (size_t i = 0; i < kNumTiers; ++i) {
            sum += tiers_[i].live_bytes;
        }
        return sum;
    }

    AllocError check_reserve_locked(MemoryTier tier, uint64_t bytes) const {
        if (!is_valid_tier(tier)) return AllocError::INVALID_TIER;
        if (bytes == 0) return AllocError::INVALID_SIZE;
        const TierStats& ts = tiers_[idx(tier)];
        if (ts.cap_bytes > 0) {
            if (bytes > ts.cap_bytes || ts.live_bytes > ts.cap_bytes - bytes) {
                return AllocError::OVER_CAP;
            }
        }
        if (unified_pool_cap_bytes_ > 0) {
            const uint64_t tot = total_live_bytes_locked();
            if (bytes > unified_pool_cap_bytes_ || tot > unified_pool_cap_bytes_ - bytes) {
                return AllocError::OVER_CAP;
            }
        }
        return AllocError::OK;
    }

    mutable std::mutex mu_;
    std::array<TierStats, kNumTiers> tiers_{};
    std::array<std::unordered_map<std::string, TagAccounting>, kNumTiers> tags_{};
    uint64_t unified_pool_cap_bytes_ = 0;
    uint64_t total_peak_bytes_       = 0;
};

} // namespace bw_contract
