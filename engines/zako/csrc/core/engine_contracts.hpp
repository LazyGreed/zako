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
};

// Single source of truth for per-GPU hardware budget contracts & verify priors.
struct HardwareProfile {
    HardwareTier tier               = HardwareTier::RTX3050_6GB;
    const char*  name               = "rtx3050-6gb";
    int          max_cpu_threads    = 8;
    int          max_ram_cap_mb     = 10000; // < 10 GiB (10240 MiB)
    int          max_vram_cap_mb    = 5050;  // < 5 GiB (5120 MiB)
    int          default_vram_mb    = 5050;
    static constexpr int DEFAULT_MAX_SEQ = 262144;
    static constexpr int DEFAULT_MAX_NEW = 32768;
    float        cyber_lat_ms[4]    = {115.0f, 175.0f, 240.0f, 300.0f};
    float        lamq_lat_ms[4]     = {48.0f,  54.0f,  60.0f,  68.0f};

    static HardwareProfile rtx3050_6gb() {
        return HardwareProfile{};
    }

    static HardwareProfile rtx5070ti_16gb() {
        HardwareProfile p;
        p.tier            = HardwareTier::RTX5070TI_16GB;
        p.name            = "rtx5070ti-16gb";
        p.max_cpu_threads = 12;
        p.max_ram_cap_mb  = 10000; // < 10 GiB (10240 MiB)
        p.max_vram_cap_mb = 11412; // <= 70% of 16,303 MiB
        p.default_vram_mb = 10850;
        p.cyber_lat_ms[0] = 20.0f; p.cyber_lat_ms[1] = 24.0f;
        p.cyber_lat_ms[2] = 27.0f; p.cyber_lat_ms[3] = 30.0f;
        p.lamq_lat_ms[0]  = 16.0f; p.lamq_lat_ms[1]  = 19.0f;
        p.lamq_lat_ms[2]  = 22.0f; p.lamq_lat_ms[3]  = 25.0f;
        return p;
    }

    static HardwareProfile detect(size_t gpu_total_vram_mb, const char* env_override = nullptr) {
        if (env_override && env_override[0] != '\0') {
            if (std::strstr(env_override, "5070") || std::strstr(env_override, "blackwell") ||
                std::strstr(env_override, "16gb")) {
                return rtx5070ti_16gb();
            }
            if (std::strstr(env_override, "3050") || std::strstr(env_override, "ampere") ||
                std::strstr(env_override, "6gb")) {
                return rtx3050_6gb();
            }
        }
        return (gpu_total_vram_mb >= 12288) ? rtx5070ti_16gb() : rtx3050_6gb();
    }

    // Explicit hardware validation: reject unsupported compute capability, VRAM, or unknown ZAKO_PROFILE.
    static bool validate_hardware(
        int sm_major, int sm_minor, size_t gpu_total_vram_mb,
        const char* env_override, char* err_buf, size_t err_cap
    ) {
        if (env_override && env_override[0] != '\0') {
            bool known = std::strstr(env_override, "5070") || std::strstr(env_override, "blackwell") ||
                         std::strstr(env_override, "16gb") || std::strstr(env_override, "3050") ||
                         std::strstr(env_override, "ampere") || std::strstr(env_override, "6gb");
            if (!known) {
                if (err_buf && err_cap > 0)
                    snprintf(err_buf, err_cap, "Unsupported ZAKO_PROFILE='%s' (expected rtx3050|rtx5070ti)", env_override);
                return false;
            }
        }
        if (sm_major < 8) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "Unsupported GPU compute capability sm_%d%d (minimum sm_80 required)", sm_major, sm_minor);
            return false;
        }
        if (gpu_total_vram_mb < 5120) {
            if (err_buf && err_cap > 0)
                snprintf(err_buf, err_cap, "Unsupported GPU VRAM %zu MiB (minimum 5120 MiB required)", gpu_total_vram_mb);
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
    size_t vram_allocs       = 0;
    size_t pinned_allocs     = 0;
    std::vector<Entry> active;

    void configure_caps(int vram_cap_mb, int ram_cap_mb) {
        if (vram_cap_mb > 0) vram_cap_bytes = (size_t)vram_cap_mb << 20;
        if (ram_cap_mb  > 0) ram_cap_bytes  = (size_t)ram_cap_mb  << 20;
    }

    bool check_before_alloc(size_t bytes, bool is_vram, const char* tag,
                            char* err_buf = nullptr, size_t err_cap = 0) const {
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

        if (p.tier == HardwareTier::RTX5070TI_16GB) {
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
            ar_ms = sampled ? 50.0f : (is_lamq ? 46.0f : 52.0f);
            df_ms[0] = sampled ? 102.0f : (is_lamq ? 86.0f  : 98.0f);
            df_ms[1] = sampled ? 114.0f : (is_lamq ? 96.0f  : 112.0f);
            df_ms[2] = sampled ? 128.0f : (is_lamq ? 108.0f : 128.0f);
            df_ms[3] = 0.0f;
            lookup_ms_base = sampled ? 72.0f : 58.0f;
            lookup_ms_per_tok = sampled ? 4.8f : 4.5f;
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

} // namespace bw_contract
