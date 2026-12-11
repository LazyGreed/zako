#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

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

} // namespace bw_contract
