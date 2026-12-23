#include <unistd.h>
#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include <algorithm>

namespace bw_contract {

enum class HardwareTier {
    RTX3050_6GB,
    RTX5070TI_16GB,
    GB10_30GB,
};

// Case-insensitive substring helper for ZAKO_PROFILE parsing.
inline bool contains_ci(const char* haystack, const char* needle) {
    if (!haystack || !needle || !needle[0]) return false;
    auto to_lower = [](unsigned char c) -> unsigned char {
        return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
    };
    for (const char* h = haystack; *h; ++h) {
        const char* p = h;
        const char* q = needle;
        while (*p && *q && to_lower(static_cast<unsigned char>(*p)) == to_lower(static_cast<unsigned char>(*q))) {
            ++p;
            ++q;
        }
        if (*q == '\0') return true;
    }
    return false;
}

// Single source of truth for per-GPU hardware budget contracts & verify priors.
struct HardwareProfile {
    HardwareTier tier               = HardwareTier::RTX3050_6GB;
    const char*  name               = "rtx3050-6gb";
    int          max_cpu_threads    = 8;
    int          max_ram_cap_mb     = 10000; // < 10 GiB (10240 MiB)
    int          max_vram_cap_mb    = 5050;  // < 5 GiB (5120 MiB)
    int          default_vram_mb    = 5050;
    bool         unified_memory     = false;
    static constexpr int DEFAULT_MAX_SEQ = 262144;
    static constexpr int DEFAULT_MAX_NEW = 32768;
    float        cyber_lat_ms[4]    = {115.0f, 175.0f, 240.0f, 300.0f};
    float        lamq_lat_ms[4]     = {64.0f,  78.0f,  92.0f, 105.0f};

    static HardwareProfile rtx3050_6gb() {
        return HardwareProfile{};
    }

    static constexpr int HOST_RAM_OS_HEADROOM_MB = 4096; // reserve 4 GiB for OS/CUDA/page-cache

    static HardwareProfile rtx5070ti_16gb(size_t host_avail_ram_mb = 0) {
        HardwareProfile p;
        p.tier            = HardwareTier::RTX5070TI_16GB;
        p.name            = "rtx5070ti-16gb";
        p.max_cpu_threads = 12;
        if (host_avail_ram_mb > 0) {
            const int dyn_mb = (host_avail_ram_mb > (size_t)HOST_RAM_OS_HEADROOM_MB)
                ? static_cast<int>(std::min<size_t>(host_avail_ram_mb - HOST_RAM_OS_HEADROOM_MB, 262144ULL))
                : 2048;
            p.max_ram_cap_mb = std::max(2048, dyn_mb);
        } else {
            p.max_ram_cap_mb = 10000; // fallback when host RAM is unspecified
        }
        p.max_vram_cap_mb = 14250; // ~87% of 16,303 MiB (2 GiB OS/context headroom)
        p.default_vram_mb = 13500;
        p.unified_memory  = false;
        p.cyber_lat_ms[0] = 20.0f; p.cyber_lat_ms[1] = 24.0f;
        p.cyber_lat_ms[2] = 27.0f; p.cyber_lat_ms[3] = 30.0f;
        p.lamq_lat_ms[0]  = 16.0f; p.lamq_lat_ms[1]  = 19.0f;
        p.lamq_lat_ms[2]  = 22.0f; p.lamq_lat_ms[3]  = 25.0f;
        return p;
    }

    static HardwareProfile gb10_30gb(size_t host_avail_ram_mb = 0) {
        HardwareProfile p;
        p.tier            = HardwareTier::GB10_30GB;
        p.name            = "gb10-uma";
#if defined(_SC_NPROCESSORS_ONLN)
        const long online_cpus = sysconf(_SC_NPROCESSORS_ONLN);
#else
        const long online_cpus = 8;
#endif
        p.max_cpu_threads = static_cast<int>(std::max<long>(8, std::min<long>(20, (online_cpus > 2) ? (online_cpus - 2) : online_cpus)));
        const size_t scaled_cap = (host_avail_ram_mb > 8192)
            ? std::min<size_t>((host_avail_ram_mb * 80) / 100, host_avail_ram_mb - 8192)
            : 30720;
        const size_t eff_cap = std::max<size_t>(30720, scaled_cap);
        p.max_ram_cap_mb  = eff_cap;
        p.max_vram_cap_mb = eff_cap;
        p.default_vram_mb = std::max<size_t>(28672, (eff_cap * 95) / 100);
        p.unified_memory  = true;
        p.cyber_lat_ms[0] = 22.0f; p.cyber_lat_ms[1] = 26.0f;
        p.cyber_lat_ms[2] = 30.0f; p.cyber_lat_ms[3] = 34.0f;
        p.lamq_lat_ms[0]  = 18.0f; p.lamq_lat_ms[1]  = 21.0f;
        p.lamq_lat_ms[2]  = 24.0f; p.lamq_lat_ms[3]  = 27.0f;
        return p;
    }

    static bool is_gb10_override(const char* env_override) {
        return contains_ci(env_override, "gb10") ||
               contains_ci(env_override, "dgx") ||
               contains_ci(env_override, "spark") ||
               contains_ci(env_override, "sm_121") ||
               contains_ci(env_override, "sm121") ||
               contains_ci(env_override, "30gb");
    }

    static HardwareProfile detect(
        size_t gpu_total_vram_mb,
        const char* env_override = nullptr,
        int sm_major = 0,
        int sm_minor = 0,
        bool integrated = false,
        size_t host_avail_ram_mb = 0
    ) {
        if (env_override && env_override[0] != '\0') {
            if (is_gb10_override(env_override)) {
                return gb10_30gb(host_avail_ram_mb);
            }
            if (contains_ci(env_override, "5070") || contains_ci(env_override, "blackwell") ||
                contains_ci(env_override, "16gb")) {
                return rtx5070ti_16gb(host_avail_ram_mb);
            }
            if (contains_ci(env_override, "3050") || contains_ci(env_override, "ampere") ||
                contains_ci(env_override, "6gb")) {
                return rtx3050_6gb();
            }
        }
        const int sm = sm_major * 10 + sm_minor;
        if (sm >= 121 || integrated) {
            return gb10_30gb(host_avail_ram_mb);
        }
        return (gpu_total_vram_mb >= 12288) ? rtx5070ti_16gb(host_avail_ram_mb) : rtx3050_6gb();
    }

    // Explicit hardware validation: reject unsupported compute capability, VRAM, or unknown ZAKO_PROFILE.
    static bool validate_hardware(
        int sm_major, int sm_minor, size_t gpu_total_vram_mb,
        const char* env_override, char* err_buf, size_t err_cap,
        bool integrated = false, size_t host_total_ram_mb = 0
    ) {
        if (env_override && env_override[0] != '\0') {
            bool known = is_gb10_override(env_override) ||
                         contains_ci(env_override, "5070") || contains_ci(env_override, "blackwell") ||
                         contains_ci(env_override, "16gb") || contains_ci(env_override, "3050") ||
                         contains_ci(env_override, "ampere") || contains_ci(env_override, "6gb");
            if (!known) {
                if (err_buf && err_cap > 0)
                    snprintf(err_buf, err_cap, "Unsupported ZAKO_PROFILE='%s' (expected rtx3050|rtx5070ti|gb10)", env_override);
                return false;
            }
        }
        if (sm_major < 8) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "Unsupported GPU compute capability sm_%d%d (minimum sm_80 required)", sm_major, sm_minor);
            return false;
        }
        const bool is_unified = integrated || (sm_major * 10 + sm_minor >= 121) ||
                                (env_override && is_gb10_override(env_override));
        const size_t effective_vram_mb = is_unified
            ? std::max(gpu_total_vram_mb, host_total_ram_mb)
            : gpu_total_vram_mb;
        if (effective_vram_mb < 5120) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "Unsupported GPU VRAM %zu MiB (minimum 5120 MiB required)", effective_vram_mb);
            return false;
        }
        return true;
    }

    // Explicit context overflow validation (never silently accept prompt >= max_seq).
    static bool validate_context_bounds(
        int prompt_len, int req_max_new, int max_seq, bool strict_total,
        char* err_buf, size_t err_cap
    ) {
        if (prompt_len <= 0) {
            if (err_buf && err_cap > 0) snprintf(err_buf, err_cap, "Empty prompt (prompt_len=%d)", prompt_len);
            return false;
        }
        static constexpr int CONTEXT_SAFETY_MARGIN = 16;
        if (max_seq <= CONTEXT_SAFETY_MARGIN || prompt_len >= max_seq - CONTEXT_SAFETY_MARGIN) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "Context overflow: prompt_len (%d) >= usable max_seq (%d - %d margin)",
                         prompt_len, max_seq, CONTEXT_SAFETY_MARGIN);
            return false;
        }
        if (strict_total && req_max_new > 0 && (int64_t)prompt_len + (int64_t)req_max_new > (int64_t)max_seq) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "Context overflow: prompt_len (%d) + max_new (%d) > max_seq (%d)",
                         prompt_len, req_max_new, max_seq);
            return false;
        }
        return true;
    }
};

// Centralizes hardware budget invariants (single source of truth for caps & residency accounting).
struct MemoryBudgetContract {
    static constexpr int MAX_CPU_THREADS_HARD = 8;
    static constexpr int MAX_RAM_CAP_MB_HARD  = 10000; // < 10 GiB (10240 MiB)
    static constexpr int MAX_VRAM_CAP_MB_HARD = 5050;  // < 5 GiB (5120 MiB)

    HardwareProfile profile = HardwareProfile::rtx3050_6gb();

    int vram_cap_mb   = MAX_VRAM_CAP_MB_HARD;
    int ram_cap_mb    = MAX_RAM_CAP_MB_HARD;
    int cpu_threads   = MAX_CPU_THREADS_HARD;
    int gpu_cold_pct  = 0;

    int total_experts      = 0;
    int vram_experts       = 0;
    int stage_pool_experts = 0;

    void apply_profile(const HardwareProfile& p) {
        profile     = p;
        vram_cap_mb = p.default_vram_mb;
        ram_cap_mb  = p.max_ram_cap_mb;
        cpu_threads = p.max_cpu_threads;
    }

    void enforce_caps() {
        if (cpu_threads > profile.max_cpu_threads) {
            fprintf(stderr, "[contract:%s] Clamping cpu_threads %d -> %d\n",
                    profile.name, cpu_threads, profile.max_cpu_threads);
            cpu_threads = profile.max_cpu_threads;
        }
        if (cpu_threads < 1) cpu_threads = 1;
        if (ram_cap_mb > profile.max_ram_cap_mb) {
            fprintf(stderr, "[contract:%s] Clamping ram_cap_mb %d -> %d\n",
                    profile.name, ram_cap_mb, profile.max_ram_cap_mb);
            ram_cap_mb = profile.max_ram_cap_mb;
        }
        if (vram_cap_mb > profile.max_vram_cap_mb) {
            fprintf(stderr, "[contract:%s] Clamping vram_cap_mb %d -> %d\n",
                    profile.name, vram_cap_mb, profile.max_vram_cap_mb);
            vram_cap_mb = profile.max_vram_cap_mb;
        }
        if (vram_cap_mb < 1024) vram_cap_mb = 1024;
        if (gpu_cold_pct < 0) gpu_cold_pct = 0;
        if (gpu_cold_pct > 100) gpu_cold_pct = 100;
    }

    bool validate_residency(int observed_vram_experts, int observed_total_experts) {
        total_experts = observed_total_experts;
        vram_experts  = observed_vram_experts;
        if (vram_experts < 0 || vram_experts > total_experts) {
            fprintf(stderr, "[contract] ERROR: invalid residency vram_experts=%d total=%d\n",
                    vram_experts, total_experts);
            return false;
        }
        return true;
    }
};


// Hard in-engine VRAM & pinned host RAM allocation ledger with cap enforcement.
struct AllocationLedger {
    struct Entry {
        void*       ptr     = nullptr;
        size_t      bytes   = 0;
        bool        is_vram = true;
        const char* tag     = "unnamed";
    };

    size_t vram_bytes        = 0;
    size_t vram_peak_bytes   = 0;
    size_t vram_cap_bytes    = (size_t)MemoryBudgetContract::MAX_VRAM_CAP_MB_HARD << 20;
    size_t pinned_bytes      = 0;
    size_t pinned_peak_bytes = 0;
    size_t ram_cap_bytes     = (size_t)MemoryBudgetContract::MAX_RAM_CAP_MB_HARD << 20;
    bool   unified_memory    = false;
    size_t unified_cap_bytes = 0;
    size_t vram_allocs       = 0;
    size_t pinned_allocs     = 0;
    std::vector<Entry> active;

    void configure_caps(int vram_cap_mb, int ram_cap_mb, bool unified = false) {
        if (vram_cap_mb > 0) vram_cap_bytes = (size_t)vram_cap_mb << 20;
        if (ram_cap_mb  > 0) ram_cap_bytes  = (size_t)ram_cap_mb  << 20;
        unified_memory = unified;
        unified_cap_bytes = unified ? std::min(vram_cap_bytes, ram_cap_bytes) : 0;
    }

    size_t combined_bytes() const { return vram_bytes + pinned_bytes; }

    // Joint KV-page and state-slot admission decision. Pure: reads counters only,
    // never mutates the ledger or the existing per-slot KV reservations.
    enum class JointAdmission : uint8_t { ADMIT = 0, WAIT, IMPOSSIBLE };

    struct JointAdmissionInputs {
        int kv_reserve_pages            = 0; // pages the candidate reserves at peak
        int kv_prompt_pages             = 0; // pages needed before the first decode step
        int kv_slot_page_limit          = 0; // per-slot logical page-table limit
        int kv_total_capacity_pages     = 0; // physical + expandable pages
        int kv_unreserved_pages         = 0; // capacity minus live slot reservations
        int kv_free_and_expandable_pages = 0; // free physical + expandable pages
        int occupied_state_slots       = 0; // active + prefilling requests
        int allocated_state_slots      = 0; // allocated ReplaySSM/GDN lanes; 0 = unavailable
    };

    static JointAdmission check_joint_admission(const JointAdmissionInputs& in) {
        const int need_pages = std::max(in.kv_reserve_pages, in.kv_prompt_pages);
        // A single request can never exceed its logical page table, and an empty
        // engine cannot fit it even after growing to the physical page cap.
        if (in.kv_slot_page_limit > 0 && need_pages > in.kv_slot_page_limit) {
            return JointAdmission::IMPOSSIBLE;
        }
        if (in.occupied_state_slots <= 0 && need_pages > in.kv_total_capacity_pages) {
            return JointAdmission::IMPOSSIBLE;
        }
        // No lane means wait: state slots are never evicted live, and a
        // nonpositive capacity must not silently disable the bound.
        if (in.allocated_state_slots <= 0 || in.occupied_state_slots >= in.allocated_state_slots) {
            return JointAdmission::WAIT;
        }
        if (in.kv_unreserved_pages < in.kv_reserve_pages ||
            in.kv_free_and_expandable_pages < in.kv_prompt_pages) {
            return JointAdmission::WAIT;
        }
        return JointAdmission::ADMIT;
    }

    bool check_before_alloc(size_t bytes, bool is_vram, const char* tag,
                            char* err_buf = nullptr, size_t err_cap = 0) const {
        if (unified_memory && unified_cap_bytes > 0) {
            const size_t cur_combined = vram_bytes + pinned_bytes;
            if (bytes > unified_cap_bytes || cur_combined + bytes > unified_cap_bytes) {
                if (err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap,
                             "[alloc_ledger] HARD UNIFIED CAP EXCEEDED on '%s' (+%.2f MiB): "
                             "combined=%.2f MiB -> %.2f MiB > cap=%.1f MiB",
                             tag ? tag : "unnamed", bytes / 1048576.0,
                             cur_combined / 1048576.0, (cur_combined + bytes) / 1048576.0,
                             unified_cap_bytes / 1048576.0);
                }
                return false;
            }
        }
        if (is_vram) {
            if (vram_cap_bytes > 0 && vram_bytes + bytes > vram_cap_bytes) {
                if (err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap,
                             "[alloc_ledger] HARD VRAM CAP EXCEEDED on '%s' (+%.2f MiB): "
                             "tracked=%.2f MiB -> %.2f MiB > cap=%.1f MiB",
                             tag ? tag : "unnamed", bytes / 1048576.0,
                             vram_bytes / 1048576.0, (vram_bytes + bytes) / 1048576.0,
                             vram_cap_bytes / 1048576.0);
                }
                return false;
            }
        } else {
            if (ram_cap_bytes > 0 && pinned_bytes + bytes > ram_cap_bytes) {
                if (err_buf && err_cap > 0) {
                    snprintf(err_buf, err_cap,
                             "[alloc_ledger] HARD PINNED RAM CAP EXCEEDED on '%s' (+%.2f MiB): "
                             "tracked=%.2f MiB -> %.2f MiB > cap=%.1f MiB",
                             tag ? tag : "unnamed", bytes / 1048576.0,
                             pinned_bytes / 1048576.0, (pinned_bytes + bytes) / 1048576.0,
                             ram_cap_bytes / 1048576.0);
                }
                return false;
            }
        }
        return true;
    }

    void record_alloc(void* ptr, size_t bytes, bool is_vram, const char* tag) {
        if (!ptr || bytes == 0) return;
        active.push_back(Entry{ptr, bytes, is_vram, tag ? tag : "unnamed"});
        if (is_vram) {
            vram_bytes += bytes;
            if (vram_bytes > vram_peak_bytes) vram_peak_bytes = vram_bytes;
            vram_allocs++;
        } else {
            pinned_bytes += bytes;
            if (pinned_bytes > pinned_peak_bytes) pinned_peak_bytes = pinned_bytes;
            pinned_allocs++;
        }
    }

    void record_free(void* ptr, bool is_vram) {
        if (!ptr) return;
        for (size_t i = active.size(); i > 0; --i) {
            const auto& e = active[i - 1];
            if (e.ptr == ptr && e.is_vram == is_vram) {
                if (is_vram) {
                    vram_bytes = (vram_bytes >= e.bytes) ? (vram_bytes - e.bytes) : 0;
                } else {
                    pinned_bytes = (pinned_bytes >= e.bytes) ? (pinned_bytes - e.bytes) : 0;
                }
                active.erase(active.begin() + (ptrdiff_t)(i - 1));
                return;
            }
        }
    }

    void print_summary(FILE* out = stderr) const {
        if (!out) out = stderr;
        fprintf(out,
                "[alloc_ledger] VRAM: %.1f / %.1f MiB (peak %.1f MiB, %zu allocs) | "
                "Pinned RAM: %.1f / %.1f MiB (peak %.1f MiB, %zu allocs)\n",
                vram_bytes / 1048576.0, vram_cap_bytes / 1048576.0, vram_peak_bytes / 1048576.0, vram_allocs,
                pinned_bytes / 1048576.0, ram_cap_bytes / 1048576.0, pinned_peak_bytes / 1048576.0, pinned_allocs);
        std::vector<Entry> top = active;
        std::sort(top.begin(), top.end(), [](const Entry& a, const Entry& b) { return a.bytes > b.bytes; });
        size_t n_show = std::min<size_t>(6, top.size());
        for (size_t i = 0; i < n_show; ++i) {
            fprintf(out, "  [alloc_ledger] top[%zu] %-6s %7.1f MiB  %s\n",
                    i, top[i].is_vram ? "VRAM" : "PINNED", top[i].bytes / 1048576.0, top[i].tag);
        }
    }
};

// Explicit committed vs speculative verify epoch guard: rejected drafts cannot mutate committed_pos.
struct SpeculativeStateGuard {
    int  committed_pos   = 0;
    bool in_verify_epoch = false;
    int  verify_depth    = 0;

    void reset(int pos = 0) {
        committed_pos   = pos;
        in_verify_epoch = false;
        verify_depth    = 0;
    }

    void advance_committed(int delta) {
        assert(!in_verify_epoch && "Cannot advance committed state during active speculative verify epoch");
        committed_pos += delta;
    }

    void begin_verify(int cur_pos, int depth) {
        assert(!in_verify_epoch && "Nested speculative verify epoch not allowed");
        assert(cur_pos == committed_pos && "Speculative verify must start from committed_pos");
        in_verify_epoch = true;
        verify_depth    = depth;
    }

    void commit_verify(int accepted) {
        assert(in_verify_epoch && "commit_verify called outside verify epoch");
        assert(accepted >= 1 && accepted <= verify_depth && "accepted count out of bounds");
        committed_pos  += accepted;
        in_verify_epoch = false;
        verify_depth    = 0;
    }

    void abort_verify() {
        in_verify_epoch = false;
        verify_depth    = 0;
    }
};

// Confidence-gated speculative verify-width policy over T in {2, 4, 6, 8}.
// Uses exact post-selector top-16 softmax probabilities for the current draft block plus
// online-calibrated temperature exponent (q_s = p_s^gamma) and per-width step latency EMAs.
struct ConfidenceVerifyPolicy {
    static constexpr int NUM_WIDTHS = 4;
    static constexpr int T_GRID[NUM_WIDTHS] = {2, 4, 6, 8};

    float lat_ms[NUM_WIDTHS] = {115.0f, 175.0f, 240.0f, 300.0f};
    float gamma = 1.15f;

    void reset() {
        lat_ms[0] = 115.0f;
        lat_ms[1] = 175.0f;
        lat_ms[2] = 240.0f;
        lat_ms[3] = 300.0f;
        gamma = 1.15f;
    }

    void init_for_profile(const HardwareProfile& p, bool is_lamq) {
        const float* src = is_lamq ? p.lamq_lat_ms : p.cyber_lat_ms;
        for (int i = 0; i < NUM_WIDTHS; ++i) lat_ms[i] = src[i];
        gamma = is_lamq ? 1.05f : 1.15f;
    }

    static int width_to_index(int vt) {
        if (vt <= 2) return 0;
        if (vt <= 4) return 1;
        if (vt <= 6) return 2;
        return 3;
    }

    float expected_accepted(const float probs[7], int vt) const {
        int drafts = std::max(0, std::min(7, vt - 1));
        float ea = 1.0f;
        float surv = 1.0f;
        for (int s = 0; s < drafts; ++s) {
            float p = probs[s];
            if (p < 1e-4f) p = 1e-4f;
            if (p > 0.9995f) p = 0.9995f;
            float q = powf(p, gamma);
            if (q < 0.005f) q = 0.005f;
            if (q > 0.999f) q = 0.999f;
            surv *= q;
            ea += surv;
        }
        return ea;
    }

    int select_verify_width(const float probs[7]) const {
        int best_T = T_GRID[0];
        float best_tps = -1.0f;
        for (int i = 0; i < NUM_WIDTHS; ++i) {
            int cand_T = T_GRID[i];
            float ea = expected_accepted(probs, cand_T);
            float el = std::max(5.0f, lat_ms[i]);
            float tps = ea / el;
            if (tps > best_tps) {
                best_tps = tps;
                best_T = cand_T;
            }
        }
        return best_T;
    }

    void observe_step(int used_vt, int n_acc, float step_ms, const float probs[7]) {
        float clamped_ms = std::max(5.0f, std::min(1000.0f, step_ms));
        int idx = width_to_index(used_vt);
        lat_ms[idx] = 0.82f * lat_ms[idx] + 0.18f * clamped_ms;
        for (int i = 1; i < NUM_WIDTHS; ++i) {
            if (lat_ms[i] < lat_ms[i - 1] + 0.25f) lat_ms[i] = lat_ms[i - 1] + 0.25f;
        }
        if (used_vt > 1 && n_acc >= 1) {
            float pred_acc = expected_accepted(probs, used_vt);
            float err = (float)n_acc - pred_acc;
            gamma -= 0.04f * err;
            if (gamma < 0.50f) gamma = 0.50f;
            if (gamma > 3.00f) gamma = 3.00f;
        }
    }
};

// Heterogeneous cold-MoE scheduling policy (LPT + zero-barrier pipelined 16-tile GU->DN work-stealing).
struct ColdSchedulePolicy {
    static constexpr int MAX_PIPELINED_GROUPS = 128;
    bool enabled = true;

    bool use_pipelined_tiles(int n_groups, int n_threads) const {
        if (n_groups <= 0 || n_threads <= 1) return false;
        if (!enabled) return (n_groups < n_threads);
        return (n_groups <= MAX_PIPELINED_GROUPS);
    }

    template <typename GroupT>
    void order_groups(GroupT* groups, int n_groups) const {
        if (!enabled || groups == nullptr || n_groups <= 1) return;
        std::stable_sort(groups, groups + n_groups,
                         [](const GroupT& a, const GroupT& b) { return a.count > b.count; });
    }
};


// Milestone 2: Shared adaptive speculation cost-model contract (used by both sm_86 zako-core and sm_120a zako-lamq14).
// Dynamically selects NOSPEC_AR (T=1), DFLASH2 (optimal T), or LOOKUP based on measured cycle latency,
// acceptance rate, MoE VRAM miss traffic, sampling overhead, and short structured-output guards.
enum class SpecAction : int {
    NOSPEC_AR = 0,
    DFLASH2   = 1,
    LOOKUP    = 2,
};

struct SpecDecision {
    SpecAction action = SpecAction::DFLASH2;
    int   verify_width = 4;
    float pred_spec_tps = 0.0f;
    float pred_ar_tps = 0.0f;
};

struct AdaptiveSpecCostModel {
    static constexpr int MAX_WIDTHS = 4;

    int   widths[MAX_WIDTHS] = {4, 6, 8, 0};
    int   num_widths = 3;
    float df_ms[MAX_WIDTHS] = {70.0f, 95.0f, 130.0f, 0.0f};
    float ar_ms = 42.0f;
    float lookup_ms_base = 55.0f;
    float lookup_ms_per_tok = 3.0f;
    float p_accept_ema = 0.72f;
    float df_acc_ema = 2.16f;
    float df_tested_ema = 3.0f;
    float lookup_acc_ema = 4.0f;
    float expert_miss_rate_ema = 0.25f;
    float base_miss_rate = 0.25f;
    float miss_traffic_beta = 0.25f;
    float ar_hysteresis = 1.02f;
    bool  is_sampled = false;
    int   lookup_fail_streak = 0;
    int   lookup_cooldown = 0;
    int   ar_steps_since_probe = 0;
    int   ar_probe_interval = 8;
    uint32_t df_width_obs[MAX_WIDTHS] = {0, 0, 0, 0};
    uint64_t ar_steps_total = 0;
    uint64_t df_steps_total = 0;
    uint64_t lookup_steps_total = 0;
    uint64_t lookup_suppressed_total = 0;

    void init_for_profile(const HardwareProfile& p,
                          bool is_lamq,
                          bool sampled = false,
                          const int* custom_widths = nullptr,
                          int n_widths = 0) {
        is_sampled = sampled;
        lookup_fail_streak = 0;
        lookup_cooldown = 0;
        ar_steps_since_probe = 0;
        ar_steps_total = df_steps_total = lookup_steps_total = lookup_suppressed_total = 0;
        for (int i = 0; i < MAX_WIDTHS; ++i) df_width_obs[i] = 0;
        p_accept_ema = sampled ? 0.65f : 0.80f;
        df_tested_ema = 3.0f;
        df_acc_ema = df_tested_ema * p_accept_ema;
        lookup_acc_ema = 4.0f;

        if (p.tier == HardwareTier::GB10_30GB) {
            num_widths = 2;
            widths[0] = 4; widths[1] = 8; widths[2] = 0; widths[3] = 0;
            ar_ms = sampled ? 16.5f : 11.5f;
            df_ms[0] = sampled ? 32.0f : 24.0f;
            df_ms[1] = sampled ? 44.0f : 33.0f;
            df_ms[2] = df_ms[3] = 0.0f;
            lookup_ms_base = sampled ? 25.0f : 18.0f;
            lookup_ms_per_tok = 0.8f;
            expert_miss_rate_ema = 0.0f;
            base_miss_rate = 0.0f;
            miss_traffic_beta = 0.25f;
        } else if (p.tier == HardwareTier::RTX5070TI_16GB) {
            num_widths = 2;
            widths[0] = 4; widths[1] = 8; widths[2] = 0; widths[3] = 0;
            ar_ms = sampled ? 15.5f : 10.5f;
            df_ms[0] = sampled ? 30.0f : 22.0f;
            df_ms[1] = sampled ? 42.0f : 31.0f;
            df_ms[2] = df_ms[3] = 0.0f;
            lookup_ms_base = sampled ? 24.0f : 17.0f;
            lookup_ms_per_tok = 0.8f;
            expert_miss_rate_ema = 0.08f;
            base_miss_rate = 0.08f;
            miss_traffic_beta = 0.25f;
        } else {
            num_widths = 3;
            widths[0] = 4; widths[1] = 6; widths[2] = 8; widths[3] = 0;
            ar_ms = sampled ? 48.0f : (is_lamq ? 42.0f : 50.0f);
            df_ms[0] = sampled ? 96.0f  : (is_lamq ? 78.0f  : 94.0f);
            df_ms[1] = sampled ? 110.0f : (is_lamq ? 92.0f  : 108.0f);
            df_ms[2] = sampled ? 124.0f : (is_lamq ? 105.0f : 124.0f);
            df_ms[3] = 0.0f;
            lookup_ms_base = sampled ? 66.0f : 52.0f;
            lookup_ms_per_tok = sampled ? 7.8f : 7.5f;
            expert_miss_rate_ema = 0.80f;
            base_miss_rate = 0.80f;
            miss_traffic_beta = 0.25f;
        }

        if (custom_widths && n_widths > 0) {
            num_widths = std::min(n_widths, MAX_WIDTHS);
            for (int i = 0; i < num_widths; ++i) {
                widths[i] = custom_widths[i];
                if (df_ms[i] <= 0.0f) {
                    df_ms[i] = ar_ms * (1.4f + 0.18f * (float)widths[i]);
                }
            }
        }
    }

    int width_index(int vt) const {
        int best = 0;
        int best_d = 1000000;
        for (int i = 0; i < num_widths; ++i) {
            int d = std::abs(widths[i] - vt);
            if (d < best_d) { best_d = d; best = i; }
        }
        return best;
    }

    float expected_accepted(int vt) const {
        float p = std::max(0.05f, std::min(0.985f, p_accept_ema));
        return (1.0f - powf(p, (float)vt)) / (1.0f - p);
    }

    float predict_dflash_tps(int idx) const {
        int vt = widths[idx];
        float ea = expected_accepted(vt);
        float base_w = (float)std::max(1, widths[0]);
        float excess_miss = std::max(0.0f, expert_miss_rate_ema - base_miss_rate);
        float traffic_pen = 1.0f + miss_traffic_beta * excess_miss *
                            std::max(0.0f, ((float)vt - base_w) / 4.0f);
        float eff_ms = std::max(1.0f, df_ms[idx]) * traffic_pen;
        return 1000.0f * ea / eff_ms;
    }

    float predict_lookup_tps(int cand_T, int avail) const {
        float eff_acc = std::min((float)std::max(1, avail + 1), std::max(1.0f, lookup_acc_ema));
        float est_ms = std::max(1.0f, lookup_ms_base + lookup_ms_per_tok * (float)std::max(0, cand_T - 1));
        return 1000.0f * eff_acc / est_ms;
    }

    bool allow_lookup(int rem_new,
                      int out_len,
                      int best_ctx,
                      int avail,
                      bool is_periodic,
                      bool structured_output) {
        if (lookup_cooldown > 0 || rem_new < 8) {
            lookup_suppressed_total++;
            return false;
        }
        // Prevent unproductive 4-gram prompt-schema lookup during short structured outputs
        if (structured_output && !is_periodic && out_len < 48 && best_ctx < 8) {
            lookup_suppressed_total++;
            return false;
        }
        float ar_tps = 1000.0f / std::max(1.0f, ar_ms);
        int cand_T = std::min(std::max(8, avail), 16);
        if (!is_periodic && best_ctx < 6 && predict_lookup_tps(cand_T, avail) < ar_tps * ar_hysteresis) {
            lookup_suppressed_total++;
            return false;
        }
        return true;
    }

    SpecDecision select_step(int rem_new,
                             bool has_dflash,
                             bool allow_ar_fallback,
                             bool has_lookup_cand,
                             int lookup_T,
                             int lookup_avail) {
        SpecDecision d;
        d.pred_ar_tps = 1000.0f / std::max(1.0f, ar_ms);

        // Near end-of-generation (<=2 tokens left): pure AR avoids wasted draft/verify work.
        if (allow_ar_fallback && rem_new <= 2) {
            d.action = SpecAction::NOSPEC_AR;
            d.verify_width = 1;
            d.pred_spec_tps = d.pred_ar_tps;
            return d;
        }

        if (has_lookup_cand && lookup_T >= 4) {
            float l_tps = predict_lookup_tps(lookup_T, lookup_avail);
            if (!allow_ar_fallback || l_tps >= d.pred_ar_tps) {
                d.action = SpecAction::LOOKUP;
                d.verify_width = lookup_T;
                d.pred_spec_tps = l_tps;
                return d;
            }
        }

        if (!has_dflash || num_widths <= 0) {
            d.action = SpecAction::NOSPEC_AR;
            d.verify_width = 1;
            d.pred_spec_tps = d.pred_ar_tps;
            return d;
        }

        int best_idx = 0;
        float best_tps = -1.0f;
        for (int i = 0; i < num_widths; ++i) {
            if (widths[i] <= 1) continue;
            // Don't pick a width larger than remaining tokens + 1 unless it's the smallest available width
            if (i > 0 && widths[i] > rem_new + 1) continue;
            float tps = predict_dflash_tps(i);
            if (tps > best_tps) {
                best_tps = tps;
                best_idx = i;
            }
        }

        d.pred_spec_tps = best_tps;
        if (allow_ar_fallback && best_tps < d.pred_ar_tps * ar_hysteresis) {
            if (ar_steps_since_probe < ar_probe_interval) {
                d.action = SpecAction::NOSPEC_AR;
                d.verify_width = 1;
                return d;
            }
            // Periodic probe with smallest speculative width to detect acceptance recovery
            d.action = SpecAction::DFLASH2;
            d.verify_width = widths[0];
            return d;
        }

        d.action = SpecAction::DFLASH2;
        d.verify_width = widths[best_idx];
        return d;
    }

    void observe_ar(float step_ms) {
        float m = std::max(1.0f, std::min(500.0f, step_ms));
        float alpha = (ar_steps_total == 0) ? 0.55f : ((ar_steps_total == 1) ? 0.35f : 0.20f);
        ar_ms = (1.0f - alpha) * ar_ms + alpha * m;
        ar_steps_since_probe++;
        ar_steps_total++;
        if (lookup_cooldown > 0) lookup_cooldown--;
    }

    void observe_dflash(int used_vt, int n_acc, float step_ms, float miss_rate = -1.0f) {
        float m = std::max(2.0f, std::min(1000.0f, step_ms));
        int idx = width_index(used_vt);
        if (std::abs(widths[idx] - used_vt) <= 1) {
            float lat_alpha = (df_width_obs[idx] == 0) ? 0.50f : ((df_width_obs[idx] == 1) ? 0.30f : 0.20f);
            float prev_ms = std::max(1.0f, df_ms[idx]);
            df_ms[idx] = (1.0f - lat_alpha) * prev_ms + lat_alpha * m;
            float scale = std::max(0.60f, std::min(2.50f, df_ms[idx] / prev_ms));
            for (int j = 0; j < num_widths; ++j) {
                if (j != idx && df_width_obs[j] == 0) {
                    df_ms[j] = std::max(2.0f, std::min(1000.0f, df_ms[j] * scale));
                }
            }
            df_width_obs[idx]++;
            // Keep monotonic latency ordering across widths
            for (int i = 1; i < num_widths; ++i) {
                if (df_ms[i] < df_ms[i - 1] + 0.5f) df_ms[i] = df_ms[i - 1] + 0.5f;
            }
        }
        // Unbiased geometric acceptance MLE: E[n_acc - 1] / E[min(n_acc, used_vt - 1)]
        int tested = std::min(n_acc, std::max(0, used_vt - 1));
        if (tested > 0) {
            float a = (float)std::max(0, n_acc - 1);
            float t = (float)tested;
            float alpha = 0.20f;
            df_acc_ema    = (1.0f - alpha) * df_acc_ema    + alpha * a;
            df_tested_ema = (1.0f - alpha) * df_tested_ema + alpha * t;
            p_accept_ema  = std::max(0.05f, std::min(0.985f, df_acc_ema / std::max(0.25f, df_tested_ema)));
        }
        if (miss_rate >= 0.0f && miss_rate <= 1.0f) {
            expert_miss_rate_ema = 0.80f * expert_miss_rate_ema + 0.20f * miss_rate;
        }
        ar_steps_since_probe = 0;
        df_steps_total++;
        if (lookup_cooldown > 0) lookup_cooldown--;
    }

    void observe_lookup(int used_T, int n_acc, float step_ms) {
        float m = std::max(2.0f, std::min(1000.0f, step_ms));
        float est_base = std::max(2.0f, m - lookup_ms_per_tok * (float)std::max(0, used_T - 1));
        lookup_ms_base = 0.80f * lookup_ms_base + 0.20f * est_base;
        float acc_alpha = (n_acc >= used_T) ? 0.50f : 0.25f;
        lookup_acc_ema = (1.0f - acc_alpha) * lookup_acc_ema + acc_alpha * (float)std::max(1, n_acc);
        lookup_steps_total++;
        if (n_acc <= 2) {
            lookup_fail_streak++;
            int shift = std::min(lookup_fail_streak - 1, 3);
            lookup_cooldown = std::min(24, 4 << shift);
        } else if (n_acc >= 4) {
            lookup_fail_streak = 0;
            lookup_cooldown = 0;
        }
    }
};

// Pure host IEEE-754 binary16 -> binary32 decoder (zero CUDA dependency for host unit tests).
inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            // Subnormal binary16 -> normalized binary32
            uint32_t f = frac;
            int32_t e = -14;
            while ((f & 0x0400u) == 0) {
                f <<= 1;
                --e;
            }
            f &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Explicit GGML PLE block layouts & codec value object for O_DIRECT streaming (IQ4_NL + Q5_1).
struct PleCodec {
    static constexpr uint32_t TYPE_Q5_1   = 7;
    static constexpr uint32_t TYPE_IQ4_NL = 20;
    static constexpr int      HEAD_DIM    = 128;
    static constexpr int      BLOCK_ELEMS = 32;
    static constexpr int      BLOCKS_PER_ROW = HEAD_DIM / BLOCK_ELEMS; // 4
    static constexpr size_t   IQ4_NL_BLOCK_BYTES = 18;
    static constexpr size_t   Q5_1_BLOCK_BYTES   = 24;
    static constexpr size_t   MAX_ROW_BYTES      = BLOCKS_PER_ROW * Q5_1_BLOCK_BYTES; // 96 B

    uint32_t gtype       = TYPE_IQ4_NL;
    size_t   block_elems = BLOCK_ELEMS;
    size_t   block_bytes = IQ4_NL_BLOCK_BYTES;
    size_t   row_bytes   = BLOCKS_PER_ROW * IQ4_NL_BLOCK_BYTES; // 72 B

    static PleCodec iq4_nl() {
        return PleCodec{TYPE_IQ4_NL, BLOCK_ELEMS, IQ4_NL_BLOCK_BYTES, BLOCKS_PER_ROW * IQ4_NL_BLOCK_BYTES};
    }

    static PleCodec q5_1() {
        return PleCodec{TYPE_Q5_1, BLOCK_ELEMS, Q5_1_BLOCK_BYTES, BLOCKS_PER_ROW * Q5_1_BLOCK_BYTES};
    }

    static PleCodec from_ggml_type(uint32_t ggml_type) {
        if (ggml_type == TYPE_IQ4_NL) return iq4_nl();
        if (ggml_type == TYPE_Q5_1)   return q5_1();
        return PleCodec{ggml_type, 0, 0, 0};
    }

    bool is_valid() const {
        return (gtype == TYPE_IQ4_NL || gtype == TYPE_Q5_1) &&
               block_elems == BLOCK_ELEMS &&
               row_bytes > 0 && row_bytes <= MAX_ROW_BYTES;
    }

    const char* type_name() const {
        if (gtype == TYPE_IQ4_NL) return "IQ4_NL";
        if (gtype == TYPE_Q5_1)   return "Q5_1";
        return "UNKNOWN";
    }

    static void dequant_block_iq4_nl(const uint8_t* src, float* dst) {
        static constexpr int8_t k_iq4nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, src, sizeof(d_bits));
        const float d = fp16_bits_to_f32(d_bits);
        const uint8_t* qs = src + 2;
        for (int j = 0; j < 16; ++j) {
            const uint8_t bq = qs[j];
            dst[j]      = d * static_cast<float>(k_iq4nl[bq & 0x0Fu]);
            dst[j + 16] = d * static_cast<float>(k_iq4nl[bq >> 4]);
        }
    }

    // Exact GGML block_q5_1 layout: fp16 d (2B), fp16 m (2B), uint32 qh (4B), uint8 qs[16] (16B) = 24B.
    // Lower 16 elems: x[j]      = d * ((qs[j] & 0x0F) | (((qh >> j) & 1) << 4)) + m
    // Upper 16 elems: x[j + 16] = d * ((qs[j] >> 4)   | (((qh >> (j + 16)) & 1) << 4)) + m
    static void dequant_block_q5_1(const uint8_t* src, float* dst) {
        uint16_t d_bits = 0, m_bits = 0;
        uint32_t qh = 0;
        std::memcpy(&d_bits, src + 0, sizeof(d_bits));
        std::memcpy(&m_bits, src + 2, sizeof(m_bits));
        std::memcpy(&qh,     src + 4, sizeof(qh));
        const float d = fp16_bits_to_f32(d_bits);
        const float m = fp16_bits_to_f32(m_bits);
        const uint8_t* qs = src + 8;
        for (int j = 0; j < 16; ++j) {
            const uint32_t h0 = ((qh >> j) & 1u) << 4;
            const uint32_t h1 = ((qh >> (j + 16)) & 1u) << 4;
            const uint32_t q0 = (static_cast<uint32_t>(qs[j]) & 0x0Fu) | h0;
            const uint32_t q1 = (static_cast<uint32_t>(qs[j]) >> 4)    | h1;
            dst[j]      = d * static_cast<float>(q0) + m;
            dst[j + 16] = d * static_cast<float>(q1) + m;
        }
    }

    void dequant_row_f32(const uint8_t* src_row, float* dst_row) const {
        if (gtype == TYPE_Q5_1) {
            for (int blk = 0; blk < BLOCKS_PER_ROW; ++blk) {
                dequant_block_q5_1(src_row + blk * Q5_1_BLOCK_BYTES, dst_row + blk * BLOCK_ELEMS);
            }
        } else {
            for (int blk = 0; blk < BLOCKS_PER_ROW; ++blk) {
                dequant_block_iq4_nl(src_row + blk * IQ4_NL_BLOCK_BYTES, dst_row + blk * BLOCK_ELEMS);
            }
        }
    }
};

// Pure-host GGML block_q5_K (256 elems = 176 B) dequantization for quantized embed_tokens rows.
inline void dequant_block_q5_k(const uint8_t* src, float* dst) {
    uint16_t d_bits = 0, dmin_bits = 0;
    std::memcpy(&d_bits,    src + 0, 2);
    std::memcpy(&dmin_bits, src + 2, 2);
    const float d    = fp16_bits_to_f32(d_bits);
    const float dmin = fp16_bits_to_f32(dmin_bits);
    const uint8_t* scales = src + 4;
    const uint8_t* qh     = src + 16;
    const uint8_t* qs     = src + 48;

    auto get_sc_min = [&](int j, uint8_t& sc, uint8_t& mn) {
        if (j < 4) {
            sc = scales[j] & 63u;
            mn = scales[j + 4] & 63u;
        } else {
            sc = (scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4);
            mn = (scales[j + 4] >> 4)    | ((scales[j]     >> 6) << 4);
        }
    };

    uint8_t u1 = 1u, u2 = 2u;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc0, m0, sc1, m1;
        get_sc_min(is + 0, sc0, m0);
        get_sc_min(is + 1, sc1, m1);
        const float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
        const float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
        const uint8_t* ql = qs + (j >> 1);
        for (int l = 0; l < 32; ++l) {
            const uint8_t h1 = (qh[l] & u1) ? 16u : 0u;
            const uint8_t h2 = (qh[l] & u2) ? 16u : 0u;
            dst[j + l]      = d1 * static_cast<float>((ql[l] & 0x0Fu) + h1) - dm1;
            dst[j + 32 + l] = d2 * static_cast<float>((ql[l] >> 4)    + h2) - dm2;
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

inline void dequant_q5_k_row_f32(const uint8_t* src_row, int n_elems, float* dst_row) {
    const int n_blks = n_elems / 256;
    for (int b = 0; b < n_blks; ++b) {
        dequant_block_q5_k(src_row + b * 176, dst_row + b * 256);
    }
}


// ============================================================================
// APX v0.1.1 Phase 4: Static Adaptive Precision Execution Dispatch Table
// Zero runtime autotune jitter; deterministic override via ZAKO_APX_FORCE=.
// ============================================================================
enum class ApxPrecision {
    FP32,
    BF16,
    INT8_TC,
    FP8_E4M3,
    NVFP4_E2M1,
    W4_GEMV,
    KV_INT4,
    KV_INT8,
    KV_FP8,
};

enum class ApxOperator {
    DENSE_LINEAR,
    MOE_EXPERT,
    ATTN_QKV_O,
    LM_HEAD,
    KV_CACHE,
    NORM_SOFTMAX_ROUTER,
};

enum class ApxPhase {
    DECODE_B1,
    VERIFY_B_SMALL,
    PREFILL,
};

inline const char* apx_precision_name(ApxPrecision p) {
    switch (p) {
        case ApxPrecision::FP32:       return "fp32";
        case ApxPrecision::BF16:       return "bf16";
        case ApxPrecision::INT8_TC:    return "int8_tc";
        case ApxPrecision::FP8_E4M3:   return "fp8_e4m3";
        case ApxPrecision::NVFP4_E2M1: return "nvfp4_e2m1";
        case ApxPrecision::W4_GEMV:    return "w4_gemv";
        case ApxPrecision::KV_INT4:    return "kv_int4";
        case ApxPrecision::KV_INT8:    return "kv_int8";
        case ApxPrecision::KV_FP8:     return "kv_fp8";
    }
    return "unknown";
}

inline ApxPrecision select_apx_precision(
    HardwareTier tier,
    ApxOperator op,
    ApxPhase phase,
    int batch_size,
    int context_len = 0,
    const char* force_env = nullptr)
{
    // Numerically sensitive reductions are unconditionally locked to FP32.
    if (op == ApxOperator::NORM_SOFTMAX_ROUTER) {
        return ApxPrecision::FP32;
    }

    // Deterministic override via ZAKO_APX_FORCE=bf16|int8|fp8|nvfp4|w4
    if (force_env && force_env[0] != '\0') {
        if (op == ApxOperator::KV_CACHE) {
            if (contains_ci(force_env, "kv_int4") || contains_ci(force_env, "int4")) return ApxPrecision::KV_INT4;
            if (contains_ci(force_env, "kv_int8") || contains_ci(force_env, "int8")) return ApxPrecision::KV_INT8;
            if (contains_ci(force_env, "kv_fp8")  || contains_ci(force_env, "fp8"))  return ApxPrecision::KV_FP8;
            if (contains_ci(force_env, "bf16"))                                      return ApxPrecision::BF16;
        } else {
            if (contains_ci(force_env, "bf16"))  return ApxPrecision::BF16;
            if (contains_ci(force_env, "nvfp4")) return (tier == HardwareTier::RTX3050_6GB) ? ApxPrecision::INT8_TC : ApxPrecision::NVFP4_E2M1;
            if (contains_ci(force_env, "fp8"))   return (tier == HardwareTier::RTX3050_6GB) ? ApxPrecision::INT8_TC : ApxPrecision::FP8_E4M3;
            if (contains_ci(force_env, "int8"))  return ApxPrecision::INT8_TC;
            if (contains_ci(force_env, "w4"))    return ApxPrecision::W4_GEMV;
        }
    }

    // KV Cache context-threshold tiering (Phase 3)
    if (op == ApxOperator::KV_CACHE) {
        if (tier == HardwareTier::RTX3050_6GB) {
            return (context_len >= 16384) ? ApxPrecision::KV_INT4 : ApxPrecision::KV_INT8;
        }
        return ApxPrecision::KV_FP8; // 1-byte FP8 on Blackwell (16GB 5070 Ti / 30GB GB10) up to 256K
    }

    // B=1 decode GEMV is memory-bandwidth bound: dequant-on-fly beats activation quant overhead
    if (phase == ApxPhase::DECODE_B1 || batch_size <= 1) {
        return ApxPrecision::W4_GEMV;
    }

    // LM-Head
    if (op == ApxOperator::LM_HEAD) {
        if (tier == HardwareTier::RTX3050_6GB) return ApxPrecision::INT8_TC;
        return (batch_size >= 16) ? ApxPrecision::NVFP4_E2M1 : ApxPrecision::W4_GEMV;
    }

    // Ampere sm_86 (RTX 3050 6GB): INT8-TC crushes BF16 by 2.5-2.9x at B>=64
    if (tier == HardwareTier::RTX3050_6GB) {
        return (batch_size >= 64) ? ApxPrecision::INT8_TC : ApxPrecision::W4_GEMV;
    }

    // Blackwell sm_120a (RTX 5070 Ti) & sm_121a (DGX GB10)
    if (op == ApxOperator::ATTN_QKV_O) {
        return (batch_size >= 64) ? ApxPrecision::FP8_E4M3 : ApxPrecision::BF16;
    }
    if (op == ApxOperator::MOE_EXPERT) {
        return (batch_size >= 32) ? ApxPrecision::NVFP4_E2M1 : ApxPrecision::BF16;
    }
    // DENSE_LINEAR
    if (batch_size >= 64) {
        return ApxPrecision::NVFP4_E2M1;
    }
    return (batch_size >= 16) ? ApxPrecision::BF16 : ApxPrecision::W4_GEMV;
}

} // namespace bw_contract
