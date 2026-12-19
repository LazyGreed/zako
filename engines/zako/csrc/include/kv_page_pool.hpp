#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace zako_kv {

// 64-bit SplitMix finalizer for prefix page hashing.
inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// 64-bit FNV-1a + SplitMix rolling hash for a full KV token page chained from prev_hash.
inline uint64_t hash_prefix_page(uint64_t prev_hash, const int32_t* tokens, size_t count) noexcept {
    uint64_t h = 0xcbf29ce484222325ULL ^ splitmix64(prev_hash);
    constexpr uint64_t kFnvPrime = 0x100000001b3ULL;
    if (tokens != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            const uint64_t tok = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
            h ^= tok;
            h *= kFnvPrime;
        }
    }
    return splitmix64(h ^ static_cast<uint64_t>(count));
}

// ============================================================================
// Deterministic Zero-NVMe Telemetry Helpers
// ============================================================================

// Parses `write_bytes: <N>` from /proc/self/io-formatted text.
inline uint64_t parse_proc_io_write_bytes(const std::string& proc_io_text) {
    std::istringstream iss(proc_io_text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind("write_bytes:", 0) == 0) {
            const char* p = line.c_str() + 12; // strlen("write_bytes:")
            while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) {
                ++p;
            }
            if (*p == '\0' || *p == '-') {
                return 0ULL;
            }
            char* end = nullptr;
            const unsigned long long val = std::strtoull(p, &end, 10);
            if (end == p) {
                return 0ULL;
            }
            return static_cast<uint64_t>(val);
        }
    }
    return 0ULL;
}

// Reads /proc/self/io and returns write_bytes (0 if unreadable).
inline uint64_t read_proc_self_write_bytes() {
    std::ifstream ifs("/proc/self/io");
    if (!ifs.is_open()) {
        return 0ULL;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_proc_io_write_bytes(oss.str());
}

// Parses `pswpout <N>` from /proc/vmstat-formatted text.
inline uint64_t parse_vmstat_pswpout(const std::string& vmstat_text) {
    std::istringstream iss(vmstat_text);
    std::string line;
    while (std::getline(iss, line)) {
        if (line.rfind("pswpout", 0) == 0 && line.size() > 7 &&
            std::isspace(static_cast<unsigned char>(line[7]))) {
            const char* p = line.c_str() + 7; // strlen("pswpout")
            while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) {
                ++p;
            }
            if (*p == '\0' || *p == '-') {
                return 0ULL;
            }
            char* end = nullptr;
            const unsigned long long val = std::strtoull(p, &end, 10);
            if (end == p) {
                return 0ULL;
            }
            return static_cast<uint64_t>(val);
        }
    }
    return 0ULL;
}

// Reads /proc/vmstat and returns pswpout (0 if unreadable).
inline uint64_t read_vmstat_pswpout() {
    std::ifstream ifs("/proc/vmstat");
    if (!ifs.is_open()) {
        return 0ULL;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_vmstat_pswpout(oss.str());
}

// Returns true by default when ZAKO_NO_NVME_WRITES is unset or != "0",
// and false only when explicitly set to "0".
inline bool is_no_nvme_writes_enabled() {
    const char* env = std::getenv("ZAKO_NO_NVME_WRITES");
    if (env == nullptr) {
        return true;
    }
    return std::string(env) != "0";
}

// Opt-in dynamic KV slab allocation & idle reclamation (default OFF = 0).
inline bool is_dynamic_kv_enabled() {
    const char* env = std::getenv("ZAKO_DYNAMIC_KV");
    if (env == nullptr) {
        return false;
    }
    const std::string val(env);
    return val == "1" || val == "true" || val == "TRUE";
}

// Minimum warm dynamic slabs retained across idle shrink cycles (default 2).
inline int32_t dynamic_kv_min_warm_slabs() {
    const char* env = std::getenv("ZAKO_KV_MIN_WARM_SLABS");
    if (env == nullptr || env[0] == '\0') {
        return 2;
    }
    char* end = nullptr;
    const long v = std::strtol(env, &end, 10);
    if (end == env || v < 0) {
        return 2;
    }
    return (v > INT32_MAX) ? INT32_MAX : static_cast<int32_t>(v);
}

// Idle hysteresis window (seconds) before reclaiming unused dynamic KV slabs (default 60).
// Opt-in 1-layer-early sparse/tiered KV block prefetch (default off).
inline bool kv_prefetch_lookahead_enabled() {
    const char* env = std::getenv("ZAKO_KV_PREFETCH_LOOKAHEAD");
    if (!env || env[0] == '\0') return false;
    return env[0] == '1' || env[0] == 't' || env[0] == 'T' || env[0] == 'y' || env[0] == 'Y';
}

inline int64_t dynamic_kv_shrink_idle_sec() {
    const char* env = std::getenv("ZAKO_KV_SHRINK_IDLE_SEC");
    if (env == nullptr || env[0] == '\0') {
        return 60;
    }
    char* end = nullptr;
    const long long v = std::strtoll(env, &end, 10);
    if (end == env || v < 0) {
        return 60;
    }
    return static_cast<int64_t>(v);
}

// Zero-NVMe Pinned Host Overflow Guard.
// Reads /proc/meminfo MemAvailable and enforces both an explicit/auto host KV cap
// and a free-RAM safety headroom so the Linux kernel never swaps or spills to NVMe.
class MemAvailableGuard {
public:
    static constexpr size_t kKiB = 1024ULL;
    static constexpr size_t kMiB = 1024ULL * 1024ULL;
    static constexpr size_t kDefaultAutoCapMiB = 65536ULL;
    static constexpr size_t kDefaultHeadroomMiB = 4096ULL;

    MemAvailableGuard() { refresh_from_env(); }

    // Deterministically parses MemAvailable from /proc/meminfo-formatted text (KiB -> bytes).
    static size_t parse_meminfo_available_bytes(const std::string& meminfo_text) {
        std::istringstream iss(meminfo_text);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                const char* p = line.c_str() + 13; // strlen("MemAvailable:")
                while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) {
                    ++p;
                }
                if (*p == '\0' || *p == '-') {
                    return 0;
                }
                char* end = nullptr;
                const unsigned long long val = std::strtoull(p, &end, 10);
                if (end == p) {
                    return 0;
                }
                while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
                    ++end;
                }
                // /proc/meminfo reports MemAvailable in kB (KiB).
                size_t mult = kKiB;
                if (end[0] == 'M' || end[0] == 'm') {
                    mult = kMiB;
                } else if (end[0] == 'G' || end[0] == 'g') {
                    mult = 1024ULL * kMiB;
                } else if (end[0] == 'B' || end[0] == 'b') {
                    mult = 1ULL;
                }
                if (val > static_cast<unsigned long long>(SIZE_MAX / mult)) {
                    return SIZE_MAX;
                }
                return static_cast<size_t>(val) * mult;
            }
        }
        return 0;
    }

    static size_t read_system_mem_available_bytes() {
        std::ifstream ifs("/proc/meminfo");
        if (!ifs.is_open()) {
            return 0;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return parse_meminfo_available_bytes(oss.str());
    }

    // Re-reads ZAKO_HOST_KV_CAP_MIB and ZAKO_HOST_KV_HEADROOM_MIB from process environment.
    void refresh_from_env() {
        auto_cap_ = true;
        cap_bytes_ = kDefaultAutoCapMiB * kMiB;
        headroom_bytes_ = kDefaultHeadroomMiB * kMiB;

        if (const char* cap_env = std::getenv("ZAKO_HOST_KV_CAP_MIB")) {
            if (cap_env[0] != '\0') {
                size_t parsed_mib = 0;
                if (parse_nonneg_size(cap_env, parsed_mib)) {
                    auto_cap_ = false;
                    cap_bytes_ = mib_to_bytes_clamped(parsed_mib);
                } else {
                    // Fail closed on invalid cap value.
                    auto_cap_ = false;
                    cap_bytes_ = 0;
                }
            }
        }

        if (const char* hr_env = std::getenv("ZAKO_HOST_KV_HEADROOM_MIB")) {
            if (hr_env[0] != '\0') {
                size_t parsed_mib = 0;
                if (parse_nonneg_size(hr_env, parsed_mib)) {
                    headroom_bytes_ = mib_to_bytes_clamped(parsed_mib);
                }
            }
        }
    }

    void configure(bool auto_mode, size_t cap_mib, size_t headroom_mib) noexcept {
        auto_cap_ = auto_mode;
        cap_bytes_ = auto_mode ? (kDefaultAutoCapMiB * kMiB) : mib_to_bytes_clamped(cap_mib);
        headroom_bytes_ = mib_to_bytes_clamped(headroom_mib);
    }

    size_t remaining_budget_bytes(const size_t* avail_override = nullptr) const {
        if (cap_bytes_ == 0) {
            return 0;
        }
        const size_t cap_rem =
            (host_bytes_allocated_ < cap_bytes_) ? (cap_bytes_ - host_bytes_allocated_) : 0;
        if (cap_rem == 0) {
            return 0;
        }
        const size_t avail =
            (avail_override != nullptr) ? *avail_override : read_system_mem_available_bytes();
        const size_t sys_rem = (avail > headroom_bytes_) ? (avail - headroom_bytes_) : 0;
        return std::min(cap_rem, sys_rem);
    }

    bool can_allocate(size_t bytes, const size_t* avail_override = nullptr) const {
        if (cap_bytes_ == 0) {
            return false;
        }
        return bytes <= remaining_budget_bytes(avail_override);
    }

    void record_alloc(size_t bytes) noexcept {
        if (bytes > SIZE_MAX - host_bytes_allocated_) {
            host_bytes_allocated_ = SIZE_MAX;
        } else {
            host_bytes_allocated_ += bytes;
        }
    }

    void record_free(size_t bytes) noexcept {
        host_bytes_allocated_ =
            (bytes >= host_bytes_allocated_) ? 0 : (host_bytes_allocated_ - bytes);
    }

    void reset_allocated() noexcept { host_bytes_allocated_ = 0; }

    size_t cap_bytes() const noexcept { return cap_bytes_; }
    size_t headroom_bytes() const noexcept { return headroom_bytes_; }
    size_t host_allocated_bytes() const noexcept { return host_bytes_allocated_; }
    bool is_auto_cap() const noexcept { return auto_cap_; }

private:
    static bool parse_nonneg_size(const char* s, size_t& out) noexcept {
        if (s == nullptr) {
            return false;
        }
        while (*s != '\0' && std::isspace(static_cast<unsigned char>(*s))) {
            ++s;
        }
        if (*s == '\0' || *s == '-') {
            return false;
        }
        char* end = nullptr;
        const unsigned long long v = std::strtoull(s, &end, 10);
        if (end == s) {
            return false;
        }
        while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
            ++end;
        }
        if (*end != '\0') {
            return false;
        }
        out = static_cast<size_t>(v);
        return true;
    }

    static size_t mib_to_bytes_clamped(size_t mib) noexcept {
        if (mib > SIZE_MAX / kMiB) {
            return SIZE_MAX;
        }
        return mib * kMiB;
    }

    size_t host_bytes_allocated_ = 0;
    size_t cap_bytes_ = kDefaultAutoCapMiB * kMiB;
    size_t headroom_bytes_ = kDefaultHeadroomMiB * kMiB;
    bool auto_cap_ = true;
};

// Two-tier Paged KV Pool (Tier-0 VRAM + lazy Tier-1 pinned host overflow) with
// O(1) Copy-on-Write (CoW) prefix page sharing and zero-NVMe backpressure.
class PagedKvPool {
public:
    using HostSlabAllocCallback = std::function<bool(int32_t first_phys_page, int32_t num_pages)>;
    using HostSlabFreeCallback = std::function<void(int32_t first_phys_page, int32_t num_pages)>;
    using PageCopyCallback = std::function<void(int32_t dst_phys, int32_t src_phys)>;
    using EvictCallback = std::function<int32_t(int32_t min_pages)>;
    using MemAvailableReader = std::function<size_t()>;

    static int64_t steady_now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    PagedKvPool() = default;

    void init(int32_t page_tokens,
              int32_t max_slots,
              int32_t max_logical_pages_per_slot,
              int32_t vram_pages,
              int32_t slab_pages,
              size_t bytes_per_page_all_layers,
              HostSlabAllocCallback on_alloc_host_slab = nullptr) {
        page_tokens_ = std::max<int32_t>(1, page_tokens);
        max_slots_ = std::max<int32_t>(1, max_slots);
        max_logical_pages_per_slot_ = std::max<int32_t>(1, max_logical_pages_per_slot);
        vram_pages_ = std::max<int32_t>(0, vram_pages);
        slab_pages_ = std::max<int32_t>(0, slab_pages);
        bytes_per_page_all_layers_ = bytes_per_page_all_layers;
        on_alloc_host_slab_ = std::move(on_alloc_host_slab);

        total_host_pages_ = 0;
        dynamic_slabs_.clear();
        total_slabs_reclaimed_ = 0;
        mem_guard_.reset_allocated();

        refcount_.assign(static_cast<size_t>(vram_pages_), 0U);
        page_prefix_hash_.assign(static_cast<size_t>(vram_pages_), 0ULL);
        page_has_prefix_hash_.assign(static_cast<size_t>(vram_pages_), 0U);

        vram_free_pages_.clear();
        vram_evict_exhausted_ = false;
        vram_free_pages_.reserve(static_cast<size_t>(vram_pages_));
        for (int32_t p = vram_pages_ - 1; p >= 0; --p) {
            vram_free_pages_.push_back(p);
        }

        host_free_pages_.clear();

        page_table_.assign(
            static_cast<size_t>(max_slots_) * static_cast<size_t>(max_logical_pages_per_slot_),
            -1);
        slot_pages_.assign(static_cast<size_t>(max_slots_), {});
        slot_reserved_pages_.assign(static_cast<size_t>(max_slots_), 0);
        prefix_page_index_.clear();
    }

    MemAvailableGuard& mem_guard() noexcept { return mem_guard_; }
    const MemAvailableGuard& mem_guard() const noexcept { return mem_guard_; }

    // Optional deterministic MemAvailable provider (primarily for unit tests).
    void set_mem_available_reader(MemAvailableReader reader) {
        mem_available_reader_ = std::move(reader);
    }

    // Optional callback for releasing idle dynamic slabs back to CUDA / OS.
    void set_free_host_slab_callback(HostSlabFreeCallback cb) {
        on_free_host_slab_ = std::move(cb);
    }

    int32_t allocate_page() {
        // Tier-0 VRAM first.
        if (vram_free_pages_.empty() && on_evict_pages_ && !vram_evict_exhausted_) {
            const size_t vram_before = vram_free_pages_.size();
            on_evict_pages_(1);
            if (vram_free_pages_.size() == vram_before) {
                // Eviction did not free a VRAM page (e.g. LRU leaves are host-backed or pinned);
                // stop cascading host-leaf evictions and spill cleanly to Tier-1 host pool.
                vram_evict_exhausted_ = true;
            }
        }
        if (!vram_free_pages_.empty()) {
            const int32_t p = vram_free_pages_.back();
            vram_free_pages_.pop_back();
            evict_prefix_entry(p);
            refcount_[static_cast<size_t>(p)] = 1U;
            return p;
        }

        // Tier-1 already-allocated pinned host overflow pages next.
        if (!host_free_pages_.empty()) {
            const int32_t p = host_free_pages_.back();
            host_free_pages_.pop_back();
            evict_prefix_entry(p);
            refcount_[static_cast<size_t>(p)] = 1U;
            touch_dynamic_slab_for_page(p, steady_now_ns());
            return p;
        }

        // Lazy Tier-1 / dynamic slab expansion.
        if (slab_pages_ <= 0 || bytes_per_page_all_layers_ == 0) {
            return -1;
        }
        const size_t slab_bytes = static_cast<size_t>(slab_pages_) * bytes_per_page_all_layers_;

        size_t avail_snapshot = 0;
        const size_t* avail_ptr = nullptr;
        if (mem_available_reader_) {
            avail_snapshot = mem_available_reader_();
            avail_ptr = &avail_snapshot;
        }

        if (!mem_guard_.can_allocate(slab_bytes, avail_ptr)) {
            return -1;
        }

        // Reuse a previously freed slab's physical page ID range before growing refcount_.
        DynamicSlab* reuse_slab = nullptr;
        for (auto& s : dynamic_slabs_) {
            if (s.freed && s.num_pages == slab_pages_) {
                reuse_slab = &s;
                break;
            }
        }
        const int32_t first_phys =
            reuse_slab ? reuse_slab->first_phys : static_cast<int32_t>(refcount_.size());
        if (on_alloc_host_slab_ && !on_alloc_host_slab_(first_phys, slab_pages_)) {
            return -1;
        }

        mem_guard_.record_alloc(slab_bytes);
        const int64_t now_ns = steady_now_ns();
        if (reuse_slab) {
            reuse_slab->freed = false;
            reuse_slab->last_used_ns = now_ns;
        } else {
            const size_t new_total = refcount_.size() + static_cast<size_t>(slab_pages_);
            refcount_.resize(new_total, 0U);
            page_prefix_hash_.resize(new_total, 0ULL);
            page_has_prefix_hash_.resize(new_total, 0U);
            dynamic_slabs_.push_back(DynamicSlab{first_phys, slab_pages_, now_ns, false});
        }
        total_host_pages_ += slab_pages_;

        // Push remaining pages of the new slab in descending order so lowest page pops first.
        host_free_pages_.reserve(host_free_pages_.size() + static_cast<size_t>(slab_pages_ - 1));
        for (int32_t p = first_phys + slab_pages_ - 1; p > first_phys; --p) {
            host_free_pages_.push_back(p);
        }

        refcount_[static_cast<size_t>(first_phys)] = 1U;
        return first_phys;
    }

    bool ensure_slot_pages(int slot, int needed_tokens) {
        if (!valid_slot(slot)) {
            return false;
        }
        if (needed_tokens <= 0) {
            return true;
        }
        // Overflow-safe ceiling division for any positive needed_tokens.
        const int32_t needed_pages = (needed_tokens - 1) / page_tokens_ + 1;
        if (needed_pages > max_logical_pages_per_slot_) {
            return false;
        }

        auto& pages = slot_pages_[static_cast<size_t>(slot)];
        const size_t pages_before_growth = pages.size();
        std::vector<int32_t> filled; // logical pages allocated by this request
        for (int32_t logical_pg = 0; logical_pg < needed_pages; ++logical_pg) {
            const size_t idx = static_cast<size_t>(logical_pg);
            if (logical_pg < static_cast<int32_t>(pages.size()) && pages[idx] >= 0) {
                continue;
            }
            const int32_t phys = allocate_page();
            if (phys < 0) {
                // Atomic growth: unwind only the pages filled by this request.
                for (auto it = filled.rbegin(); it != filled.rend(); ++it) {
                    const size_t filled_idx = static_cast<size_t>(*it);
                    const int32_t allocated = pages[filled_idx];
                    pages[filled_idx] = -1;
                    page_table_at(slot, *it) = -1;
                    if (allocated >= 0) {
                        decrement_ref_and_recycle(allocated);
                    }
                }
                pages.resize(pages_before_growth);
                slot_reserved_pages_[static_cast<size_t>(slot)] =
                    static_cast<int32_t>(pages.size());
                return false;
            }
            if (logical_pg < static_cast<int32_t>(pages.size())) {
                pages[idx] = phys;
            } else {
                pages.push_back(phys);
            }
            page_table_at(slot, logical_pg) = phys;
            filled.push_back(logical_pg);
        }
        slot_reserved_pages_[static_cast<size_t>(slot)] = static_cast<int32_t>(pages.size());
        return true;
    }

    bool attach_prefix_page(int slot, int logical_pg, uint64_t page_hash) {
        if (!valid_slot(slot) || !valid_logical_page(logical_pg)) {
            return false;
        }
        const auto it = prefix_page_index_.find(page_hash);
        if (it == prefix_page_index_.end()) {
            return false;
        }
        const int32_t phys = it->second;
        if (!valid_phys_page(phys) || refcount_[static_cast<size_t>(phys)] == 0U ||
            !page_has_prefix_hash_[static_cast<size_t>(phys)] ||
            page_prefix_hash_[static_cast<size_t>(phys)] != page_hash) {
            prefix_page_index_.erase(it);
            return false;
        }

        auto& pages = slot_pages_[static_cast<size_t>(slot)];
        if (logical_pg < static_cast<int>(pages.size())) {
            const int32_t old_phys = pages[static_cast<size_t>(logical_pg)];
            if (old_phys == phys) {
                return true;
            }
            if (old_phys >= 0) {
                decrement_ref_and_recycle(old_phys);
            }
            ++refcount_[static_cast<size_t>(phys)];
            pages[static_cast<size_t>(logical_pg)] = phys;
            page_table_at(slot, logical_pg) = phys;
            return true;
        }

        if (logical_pg > static_cast<int>(pages.size())) {
            pages.resize(static_cast<size_t>(logical_pg), -1);
        }
        ++refcount_[static_cast<size_t>(phys)];
        pages.push_back(phys);
        page_table_at(slot, logical_pg) = phys;
        slot_reserved_pages_[static_cast<size_t>(slot)] = static_cast<int32_t>(pages.size());
        return true;
    }

    bool register_prefix_page(int slot, int logical_pg, uint64_t page_hash) {
        if (!valid_slot(slot) || !valid_logical_page(logical_pg)) {
            return false;
        }
        const auto& pages = slot_pages_[static_cast<size_t>(slot)];
        if (logical_pg >= static_cast<int>(pages.size())) {
            return false;
        }
        const int32_t phys = pages[static_cast<size_t>(logical_pg)];
        if (!valid_phys_page(phys) || refcount_[static_cast<size_t>(phys)] == 0U) {
            return false;
        }

        // If this physical page was indexed under a different hash, evict the old mapping first.
        if (page_has_prefix_hash_[static_cast<size_t>(phys)] &&
            page_prefix_hash_[static_cast<size_t>(phys)] != page_hash) {
            evict_prefix_entry(phys);
        }

        page_prefix_hash_[static_cast<size_t>(phys)] = page_hash;
        page_has_prefix_hash_[static_cast<size_t>(phys)] = 1U;
        prefix_page_index_[page_hash] = phys;
        return true;
    }

    // Ensures (slot, logical_pg) is exclusively owned before mutation.
    // Returns writable physical page ID (>= 0), or -1 on invalid coordinates / allocation failure.
    int32_t prepare_write_page(int slot, int logical_pg, const PageCopyCallback& copy_fn) {
        if (!valid_slot(slot) || !valid_logical_page(logical_pg)) {
            return -1;
        }
        auto& pages = slot_pages_[static_cast<size_t>(slot)];
        if (logical_pg >= static_cast<int>(pages.size())) {
            return -1;
        }
        const int32_t phys = pages[static_cast<size_t>(logical_pg)];
        if (!valid_phys_page(phys) || refcount_[static_cast<size_t>(phys)] == 0U) {
            return -1;
        }

        if (refcount_[static_cast<size_t>(phys)] > 1U) {
            const int32_t p_new = allocate_page();
            if (p_new < 0) {
                return -1;
            }
            if (copy_fn) {
                copy_fn(p_new, phys);
            }
            --refcount_[static_cast<size_t>(phys)];
            pages[static_cast<size_t>(logical_pg)] = p_new;
            page_table_at(slot, logical_pg) = p_new;
            return p_new;
        }

        // Exclusively owned page is about to be mutated: evict any stale prefix hash entry.
        evict_prefix_entry(phys);
        return phys;
    }

    void release_slot(int slot) {
        if (!valid_slot(slot)) {
            return;
        }
        auto& pages = slot_pages_[static_cast<size_t>(slot)];
        for (size_t logical_pg = 0; logical_pg < pages.size(); ++logical_pg) {
            const int32_t phys = pages[logical_pg];
            page_table_at(slot, static_cast<int>(logical_pg)) = -1;
            if (phys >= 0) {
                decrement_ref_and_recycle(phys);
            }
        }
        pages.clear();
        slot_reserved_pages_[static_cast<size_t>(slot)] = 0;
    }

    // Radix-tree / external cache integration hooks (zero-copy physical page pinning & attachment).
    void set_evict_callback(EvictCallback cb) { on_evict_pages_ = std::move(cb); vram_evict_exhausted_ = false; }

    const std::vector<int32_t>& slot_pages(int slot) const {
        static const std::vector<int32_t> empty;
        return valid_slot(slot) ? slot_pages_[static_cast<size_t>(slot)] : empty;
    }

    bool pin_page(int32_t phys_page) noexcept {
        if (!valid_phys_page(phys_page) || refcount_[static_cast<size_t>(phys_page)] == 0U) {
            return false;
        }
        ++refcount_[static_cast<size_t>(phys_page)];
        return true;
    }

    void unpin_page(int32_t phys_page) {
        decrement_ref_and_recycle(phys_page);
    }

    bool attach_phys_page(int slot, int logical_pg, int32_t phys) {
        if (!valid_slot(slot) || !valid_logical_page(logical_pg) ||
            !valid_phys_page(phys) || refcount_[static_cast<size_t>(phys)] == 0U) {
            return false;
        }
        auto& pages = slot_pages_[static_cast<size_t>(slot)];
        if (logical_pg < static_cast<int>(pages.size())) {
            const int32_t old_phys = pages[static_cast<size_t>(logical_pg)];
            if (old_phys == phys) return true;
            if (old_phys >= 0) decrement_ref_and_recycle(old_phys);
            ++refcount_[static_cast<size_t>(phys)];
            pages[static_cast<size_t>(logical_pg)] = phys;
            page_table_at(slot, logical_pg) = phys;
            return true;
        }
        if (logical_pg > static_cast<int>(pages.size())) {
            pages.resize(static_cast<size_t>(logical_pg), -1);
        }
        ++refcount_[static_cast<size_t>(phys)];
        pages.push_back(phys);
        page_table_at(slot, logical_pg) = phys;
        slot_reserved_pages_[static_cast<size_t>(slot)] = static_cast<int32_t>(pages.size());
        return true;
    }

    // Reclaims completely unused dynamic slabs idle longer than idle_threshold_ns,
    // retaining at least min_warm_slabs live dynamic slabs. Returns total pages reclaimed.
    int32_t shrink_idle_slabs(int64_t now_ns, int64_t idle_threshold_ns, int32_t min_warm_slabs) {
        if (!on_free_host_slab_ || dynamic_slabs_.empty()) {
            return 0;
        }
        const int32_t keep = std::max<int32_t>(0, min_warm_slabs);
        int32_t live = live_dynamic_slabs();
        if (live <= keep) {
            return 0;
        }
        int32_t reclaimed_pages = 0;
        // Reclaim highest-index slabs first to keep active pages packed toward lower IDs.
        for (size_t idx = dynamic_slabs_.size(); idx > 0 && live > keep; --idx) {
            auto& s = dynamic_slabs_[idx - 1];
            if (s.freed || s.num_pages <= 0) {
                continue;
            }
            if ((now_ns - s.last_used_ns) < idle_threshold_ns) {
                continue;
            }
            bool all_unused = true;
            for (int32_t p = s.first_phys; p < s.first_phys + s.num_pages; ++p) {
                if (!valid_phys_page(p) || refcount_[static_cast<size_t>(p)] != 0U) {
                    all_unused = false;
                    break;
                }
            }
            if (!all_unused) {
                continue;
            }
            const int32_t lo = s.first_phys;
            const int32_t hi = s.first_phys + s.num_pages;
            host_free_pages_.erase(
                std::remove_if(host_free_pages_.begin(), host_free_pages_.end(),
                               [lo, hi](int32_t p) { return p >= lo && p < hi; }),
                host_free_pages_.end());
            for (int32_t p = lo; p < hi; ++p) {
                evict_prefix_entry(p);
            }
            on_free_host_slab_(s.first_phys, s.num_pages);
            s.freed = true;
            --live;
            total_host_pages_ -= s.num_pages;
            ++total_slabs_reclaimed_;
            mem_guard_.record_free(static_cast<size_t>(s.num_pages) * bytes_per_page_all_layers_);
            reclaimed_pages += s.num_pages;
        }
        return reclaimed_pages;
    }

    int32_t live_dynamic_slabs() const noexcept {
        int32_t count = 0;
        for (const auto& s : dynamic_slabs_) {
            if (!s.freed) {
                ++count;
            }
        }
        return count;
    }

    int32_t freed_dynamic_slabs() const noexcept {
        int32_t count = 0;
        for (const auto& s : dynamic_slabs_) {
            if (s.freed) {
                ++count;
            }
        }
        return count;
    }

    size_t total_slabs_reclaimed() const noexcept { return total_slabs_reclaimed_; }

    // Stats & inspection getters.
    int32_t page_tokens() const noexcept { return page_tokens_; }
    int32_t max_slots() const noexcept { return max_slots_; }
    int32_t max_logical_pages_per_slot() const noexcept { return max_logical_pages_per_slot_; }
    int32_t vram_pages() const noexcept { return vram_pages_; }
    int32_t host_pages() const noexcept { return total_host_pages_; }
    int32_t total_pages() const noexcept { return vram_pages_ + total_host_pages_; }
    int32_t vram_free_count() const noexcept { return static_cast<int32_t>(vram_free_pages_.size()); }
    int32_t host_free_count() const noexcept { return static_cast<int32_t>(host_free_pages_.size()); }
    int32_t total_free_count() const noexcept { return vram_free_count() + host_free_count(); }

    int32_t max_expandable_pages(const size_t* avail_override = nullptr) const {
        if (slab_pages_ <= 0 || bytes_per_page_all_layers_ == 0) {
            return 0;
        }
        const size_t slab_bytes = static_cast<size_t>(slab_pages_) * bytes_per_page_all_layers_;
        size_t avail_snapshot = 0;
        const size_t* ptr = avail_override;
        if (ptr == nullptr && mem_available_reader_) {
            avail_snapshot = mem_available_reader_();
            ptr = &avail_snapshot;
        }
        const size_t rem = mem_guard_.remaining_budget_bytes(ptr);
        const size_t slabs = rem / slab_bytes;
        const size_t pages = slabs * static_cast<size_t>(slab_pages_);
        return (pages > static_cast<size_t>(INT32_MAX)) ? INT32_MAX : static_cast<int32_t>(pages);
    }

    int32_t cow_shared_pages() const noexcept {
        int32_t shared = 0;
        for (uint32_t rc : refcount_) {
            if (rc > 1U) {
                ++shared;
            }
        }
        return shared;
    }

    const int32_t* slot_page_table_row(int slot) const noexcept {
        if (!valid_slot(slot)) {
            return nullptr;
        }
        return page_table_.data() +
               static_cast<size_t>(slot) * static_cast<size_t>(max_logical_pages_per_slot_);
    }

    const int32_t* page_table_data() const noexcept { return page_table_.data(); }

    int32_t slot_reserved_pages(int slot) const noexcept {
        return valid_slot(slot) ? slot_reserved_pages_[static_cast<size_t>(slot)] : 0;
    }

    uint32_t page_refcount(int32_t phys_page) const noexcept {
        return valid_phys_page(phys_page) ? refcount_[static_cast<size_t>(phys_page)] : 0U;
    }

    // Mark a physical page as speculatively prefetched (wrong guesses evict first).
    void mark_speculative_prefetch(int32_t phys_page) {
        if (phys_page < 0) return;
        const size_t idx = static_cast<size_t>(phys_page);
        if (idx >= speculative_prefetch_.size()) {
            speculative_prefetch_.resize(idx + 1, 0U);
        }
        if (speculative_prefetch_[idx] == 0U) {
            speculative_prefetch_[idx] = 1U;
            speculative_prefetch_queue_.push_back(phys_page);
            ++speculative_prefetch_count_;
        }
    }

    // Promote a speculatively prefetched page once attention confirms it is used.
    void confirm_prefetch_used(int32_t phys_page) noexcept {
        if (phys_page < 0) return;
        const size_t idx = static_cast<size_t>(phys_page);
        if (idx < speculative_prefetch_.size() && speculative_prefetch_[idx] != 0U) {
            speculative_prefetch_[idx] = 0U;
            if (speculative_prefetch_count_ > 0) --speculative_prefetch_count_;
        }
    }

    bool is_speculative_prefetch(int32_t phys_page) const noexcept {
        if (phys_page < 0) return false;
        const size_t idx = static_cast<size_t>(phys_page);
        return idx < speculative_prefetch_.size() && speculative_prefetch_[idx] != 0U;
    }

    // Pop an unused speculatively prefetched page first before touching hot LRU pages.
    int32_t pop_evict_first_speculative_page() noexcept {
        while (!speculative_prefetch_queue_.empty()) {
            const int32_t p = speculative_prefetch_queue_.back();
            speculative_prefetch_queue_.pop_back();
            if (p >= 0 && static_cast<size_t>(p) < speculative_prefetch_.size() &&
                speculative_prefetch_[static_cast<size_t>(p)] != 0U) {
                speculative_prefetch_[static_cast<size_t>(p)] = 0U;
                if (speculative_prefetch_count_ > 0) --speculative_prefetch_count_;
                return p;
            }
        }
        return -1;
    }

    size_t speculative_prefetch_count() const noexcept { return speculative_prefetch_count_; }

    bool is_host_page(int32_t phys_page) const noexcept {
        return valid_phys_page(phys_page) && phys_page >= vram_pages_;
    }

private:
    bool valid_slot(int slot) const noexcept { return slot >= 0 && slot < max_slots_; }

    bool valid_logical_page(int logical_pg) const noexcept {
        return logical_pg >= 0 && logical_pg < max_logical_pages_per_slot_;
    }

    bool valid_phys_page(int32_t phys_page) const noexcept {
        return phys_page >= 0 && static_cast<size_t>(phys_page) < refcount_.size();
    }

    int32_t& page_table_at(int slot, int logical_pg) noexcept {
        return page_table_[static_cast<size_t>(slot) *
                               static_cast<size_t>(max_logical_pages_per_slot_) +
                           static_cast<size_t>(logical_pg)];
    }

    void evict_prefix_entry(int32_t phys_page) {
        if (!valid_phys_page(phys_page)) {
            return;
        }
        const size_t idx = static_cast<size_t>(phys_page);
        if (page_has_prefix_hash_[idx]) {
            const uint64_t h = page_prefix_hash_[idx];
            const auto it = prefix_page_index_.find(h);
            if (it != prefix_page_index_.end() && it->second == phys_page) {
                prefix_page_index_.erase(it);
            }
            page_has_prefix_hash_[idx] = 0U;
            page_prefix_hash_[idx] = 0ULL;
        }
    }

    void decrement_ref_and_recycle(int32_t phys_page) {
        if (!valid_phys_page(phys_page)) {
            return;
        }
        const size_t idx = static_cast<size_t>(phys_page);
        if (refcount_[idx] == 0U) {
            return;
        }
        --refcount_[idx];
        if (phys_page < vram_pages_) {
            vram_evict_exhausted_ = false;
        }
        if (refcount_[idx] == 0U) {
            evict_prefix_entry(phys_page);
            if (phys_page < vram_pages_) {
                vram_free_pages_.push_back(phys_page);
            } else {
                host_free_pages_.push_back(phys_page);
                touch_dynamic_slab_for_page(phys_page, steady_now_ns());
            }
        }
    }

    void touch_dynamic_slab_for_page(int32_t phys_page, int64_t now_ns) noexcept {
        for (auto& s : dynamic_slabs_) {
            if (!s.freed && phys_page >= s.first_phys && phys_page < s.first_phys + s.num_pages) {
                s.last_used_ns = now_ns;
                return;
            }
        }
    }

    struct DynamicSlab {
        int32_t first_phys = 0;
        int32_t num_pages = 0;
        int64_t last_used_ns = 0;
        bool freed = false;
    };

    int32_t page_tokens_ = 256;
    int32_t max_slots_ = 0;
    int32_t max_logical_pages_per_slot_ = 0;
    int32_t vram_pages_ = 0;
    int32_t slab_pages_ = 0;
    int32_t total_host_pages_ = 0;
    size_t bytes_per_page_all_layers_ = 0;

    std::vector<uint32_t> refcount_;
    std::vector<int32_t> vram_free_pages_;
    std::vector<int32_t> host_free_pages_;
    std::vector<int32_t> page_table_;
    std::vector<std::vector<int32_t>> slot_pages_;
    std::vector<int32_t> slot_reserved_pages_;
    std::unordered_map<uint64_t, int32_t> prefix_page_index_;
    std::vector<uint64_t> page_prefix_hash_;
    std::vector<uint8_t> page_has_prefix_hash_;

    HostSlabAllocCallback on_alloc_host_slab_;
    HostSlabFreeCallback on_free_host_slab_;
    std::vector<DynamicSlab> dynamic_slabs_;
    size_t total_slabs_reclaimed_ = 0;
    EvictCallback on_evict_pages_;
    bool vram_evict_exhausted_ = false;
    MemAvailableReader mem_available_reader_;
    std::vector<uint8_t> speculative_prefetch_;
    std::vector<int32_t> speculative_prefetch_queue_;
    size_t speculative_prefetch_count_ = 0;
    MemAvailableGuard mem_guard_;
};

// 16-Active / 48-Parked Slot Scheduler (up to 64 concurrent resident KV sessions).
class ParkedSlotScheduler {
public:
    static constexpr int kMaxTotalSlots = 64;
    static constexpr int kMaxActiveSlots = 32;
    static constexpr int kMaxParkedSlots = 48;

    enum class SlotState : uint8_t {
        FREE = 0,
        ACTIVE = 1,
        PARKED = 2,
    };

    ParkedSlotScheduler() { init(kMaxActiveSlots, kMaxParkedSlots); }

    void init(int max_active, int max_parked) {
        max_active_ = std::max(0, std::min(max_active, kMaxActiveSlots));
        max_parked_ = std::max(0, std::min(max_parked, kMaxParkedSlots));
        total_capacity_ = std::min(kMaxTotalSlots, max_active_ + max_parked_);

        states_.assign(static_cast<size_t>(total_capacity_), SlotState::FREE);
        slot_lane_.assign(static_cast<size_t>(total_capacity_), -1);
        lane_owner_.assign(static_cast<size_t>(max_active_), -1);
        active_count_ = 0;
        parked_count_ = 0;
    }

    // Acquires a FREE logical slot and binds it to a free compute lane. Returns -1 if full.
    int acquire_active() {
        const int lane = find_free_lane();
        if (lane < 0) {
            return -1;
        }
        const int slot = find_free_slot();
        if (slot < 0) {
            return -1;
        }
        states_[static_cast<size_t>(slot)] = SlotState::ACTIVE;
        slot_lane_[static_cast<size_t>(slot)] = lane;
        lane_owner_[static_cast<size_t>(lane)] = slot;
        ++active_count_;
        return slot;
    }

    // Releases the compute lane while preserving the logical slot's KV pages in PARKED state.
    bool park_slot(int logical_slot) {
        if (!valid_slot(logical_slot)) {
            return false;
        }
        if (states_[static_cast<size_t>(logical_slot)] != SlotState::ACTIVE) {
            return false;
        }
        if (parked_count_ >= max_parked_) {
            return false;
        }
        const int lane = slot_lane_[static_cast<size_t>(logical_slot)];
        if (lane >= 0 && lane < max_active_) {
            lane_owner_[static_cast<size_t>(lane)] = -1;
        }
        slot_lane_[static_cast<size_t>(logical_slot)] = -1;
        states_[static_cast<size_t>(logical_slot)] = SlotState::PARKED;
        --active_count_;
        ++parked_count_;
        return true;
    }

    // Acquires a free compute lane for a PARKED logical slot.
    bool resume_slot(int logical_slot) {
        if (!valid_slot(logical_slot)) {
            return false;
        }
        if (states_[static_cast<size_t>(logical_slot)] != SlotState::PARKED) {
            return false;
        }
        const int lane = find_free_lane();
        if (lane < 0) {
            return false;
        }
        states_[static_cast<size_t>(logical_slot)] = SlotState::ACTIVE;
        slot_lane_[static_cast<size_t>(logical_slot)] = lane;
        lane_owner_[static_cast<size_t>(lane)] = logical_slot;
        --parked_count_;
        ++active_count_;
        return true;
    }

    // Releases either an ACTIVE or PARKED logical slot back to FREE.
    bool release_slot(int logical_slot) {
        if (!valid_slot(logical_slot)) {
            return false;
        }
        const SlotState st = states_[static_cast<size_t>(logical_slot)];
        if (st == SlotState::FREE) {
            return false;
        }
        if (st == SlotState::ACTIVE) {
            const int lane = slot_lane_[static_cast<size_t>(logical_slot)];
            if (lane >= 0 && lane < max_active_) {
                lane_owner_[static_cast<size_t>(lane)] = -1;
            }
            --active_count_;
        } else if (st == SlotState::PARKED) {
            --parked_count_;
        }
        slot_lane_[static_cast<size_t>(logical_slot)] = -1;
        states_[static_cast<size_t>(logical_slot)] = SlotState::FREE;
        return true;
    }

    int compute_lane(int logical_slot) const noexcept {
        if (!valid_slot(logical_slot)) {
            return -1;
        }
        return slot_lane_[static_cast<size_t>(logical_slot)];
    }

    SlotState slot_state(int logical_slot) const noexcept {
        if (!valid_slot(logical_slot)) {
            return SlotState::FREE;
        }
        return states_[static_cast<size_t>(logical_slot)];
    }

    int active_count() const noexcept { return active_count_; }
    int parked_count() const noexcept { return parked_count_; }
    int max_active() const noexcept { return max_active_; }
    int max_parked() const noexcept { return max_parked_; }
    int total_capacity() const noexcept { return total_capacity_; }

    // Computes total K+V cache budget in bytes across num_users * seq_len * num_layers.
    static uint64_t compute_kv_budget_bytes(int num_users,
                                            int seq_len,
                                            int num_layers,
                                            int n_kv_heads,
                                            int head_dim,
                                            int bits_per_elem) noexcept {
        if (num_users <= 0 || seq_len <= 0 || num_layers <= 0 || n_kv_heads <= 0 ||
            head_dim <= 0 || bits_per_elem <= 0) {
            return 0ULL;
        }
        const uint64_t total_elems = 2ULL * static_cast<uint64_t>(num_users) *
                                     static_cast<uint64_t>(seq_len) *
                                     static_cast<uint64_t>(num_layers) *
                                     static_cast<uint64_t>(n_kv_heads) *
                                     static_cast<uint64_t>(head_dim);
        return (total_elems * static_cast<uint64_t>(bits_per_elem) + 7ULL) / 8ULL;
    }

private:
    bool valid_slot(int slot) const noexcept { return slot >= 0 && slot < total_capacity_; }

    int find_free_lane() const noexcept {
        for (int i = 0; i < max_active_; ++i) {
            if (lane_owner_[static_cast<size_t>(i)] < 0) {
                return i;
            }
        }
        return -1;
    }

    int find_free_slot() const noexcept {
        for (int i = 0; i < total_capacity_; ++i) {
            if (states_[static_cast<size_t>(i)] == SlotState::FREE) {
                return i;
            }
        }
        return -1;
    }

    int max_active_ = kMaxActiveSlots;
    int max_parked_ = kMaxParkedSlots;
    int total_capacity_ = kMaxTotalSlots;
    int active_count_ = 0;
    int parked_count_ = 0;

    std::vector<SlotState> states_;
    std::vector<int> slot_lane_;
    std::vector<int> lane_owner_;
};

} // namespace zako_kv
