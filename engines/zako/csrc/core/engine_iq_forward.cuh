#pragma once
// Canonical GDN/attention/MoE layer forward pass, target body, and output HC/LM-head launchers.

#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <new>

namespace q4iq {

// Opt-in QSA phase timing (ZAKO_QSA_PHASE_PROF=1). Event pairs are recorded on the stream that
// actually executes each phase, so overlapped indexer work keeps its own phase ID. Collection is
// deferred to the end of the step, after the participating streams have joined.
enum QsaPhase : int {
    QSA_PHASE_SCORE = 0,
    QSA_PHASE_TOPK  = 1,
    QSA_PHASE_STAGE = 2,
    QSA_PHASE_ATTN  = 3,
    QSA_PHASE_COUNT = 4,
};

inline const char* qsa_phase_name(int phase) {
    switch (phase) {
        case QSA_PHASE_SCORE: return "score";
        case QSA_PHASE_TOPK:  return "topk";
        case QSA_PHASE_STAGE: return "staging";
        case QSA_PHASE_ATTN:  return "attention";
        default:              return "unknown";
    }
}

enum QsaProfileStatus : int {
    QSA_PROFILE_OK = 0,
    QSA_PROFILE_DISABLED,
    QSA_PROFILE_MISSING_PHASE,
    QSA_PROFILE_DRIFT,
    QSA_PROFILE_INVALID_TIME,
    QSA_PROFILE_EVENT_ERROR,
    QSA_PROFILE_OVERFLOW,
};

inline const char* qsa_profile_status_name(int status) {
    switch (status) {
        case QSA_PROFILE_OK:            return "ok";
        case QSA_PROFILE_DISABLED:      return "disabled";
        case QSA_PROFILE_MISSING_PHASE: return "missing_phase";
        case QSA_PROFILE_DRIFT:         return "drift";
        case QSA_PROFILE_INVALID_TIME:  return "invalid_time";
        case QSA_PROFILE_EVENT_ERROR:   return "event_error";
        case QSA_PROFILE_OVERFLOW:      return "overflow";
        default:                       return "unknown";
    }
}

constexpr int QSA_PHASE_MAX_SAMPLES = 256;

struct QsaPhaseSample {
    int   id    = -1;   // unique within a step, assigned in record order
    int   phase = -1;   // QsaPhase
    int   step  = -1;
    float ms    = 0.0f;
    bool  valid = false;
};

struct QsaPhaseTotals {
    int   count    = 0;
    float total_ms = 0.0f;
    float max_ms   = 0.0f;
};

struct QsaProfileReport {
    int            status    = QSA_PROFILE_DISABLED;
    int            step      = -1;
    int            n_samples = 0;
    const char*    phase     = nullptr;  // phase named by a rejection
    QsaPhaseTotals totals[QSA_PHASE_COUNT];
    QsaPhaseSample samples[QSA_PHASE_MAX_SAMPLES];
};

class QsaPhaseProfiler {
public:
    QsaPhaseProfiler() = default;
    ~QsaPhaseProfiler() { release(); }
    QsaPhaseProfiler(const QsaPhaseProfiler&) = delete;
    QsaPhaseProfiler& operator=(const QsaPhaseProfiler&) = delete;

    // Event/sample storage is heap-backed and exists only while enabled, so the disabled hot
    // path carries one pointer instead of ~10 KiB of stack per layer.
    void begin_step(int step, bool opt_in) {
        release();
        step_    = step;
        impl_    = opt_in ? new (std::nothrow) Impl() : nullptr;
        enabled_ = impl_ != nullptr;
    }

    bool enabled() const { return enabled_; }
    int  step() const { return step_; }

    // Declare a phase as required for this step even before it is recorded.
    void expect(int phase) {
        if (enabled_ && phase >= 0 && phase < QSA_PHASE_COUNT) impl_->expected_mask |= (1 << phase);
    }

    void begin(int phase, cudaStream_t stream) {
        if (!enabled_ || phase < 0 || phase >= QSA_PHASE_COUNT) return;
        Impl& s = *impl_;
        expect(phase);
        if (s.n >= QSA_PHASE_MAX_SAMPLES) { s.overflow = true; return; }
        if (!s.ensure_events(s.n)) { s.ok = false; return; }
        if (cudaEventRecord(s.start[s.n], stream) != cudaSuccess) { s.ok = false; return; }
        s.samples[s.n].id      = s.n;
        s.samples[s.n].phase   = phase;
        s.samples[s.n].step    = step_;
        s.samples[s.n].started = true;
        s.samples[s.n].stopped = false;
        ++s.n;
    }

    void end(int phase, cudaStream_t stream) {
        if (!enabled_ || phase < 0 || phase >= QSA_PHASE_COUNT) return;
        Impl& s = *impl_;
        for (int i = s.n - 1; i >= 0; --i) {
            if (s.samples[i].phase == phase && s.samples[i].started && !s.samples[i].stopped) {
                if (cudaEventRecord(s.stop[i], stream) != cudaSuccess) s.ok = false;
                s.samples[i].stopped = true;
                return;
            }
        }
        s.ok = false;  // unmatched stop
    }

    // Call once the participating streams have joined. Rejects overflow, missing phases,
    // stale step bindings (drift), and non-finite or negative event times.
    QsaProfileReport collect(int expected_step) {
        QsaProfileReport r;
        r.step = expected_step;
        if (!enabled_) { r.status = QSA_PROFILE_DISABLED; return r; }
        const Impl& st = *impl_;
        // Overflow first: a full buffer also leaves later stops unmatched, which must not
        // mask the real cause as a generic event error.
        if (st.overflow) { r.status = QSA_PROFILE_OVERFLOW; return r; }
        if (!st.ok)      { r.status = QSA_PROFILE_EVENT_ERROR; return r; }
        for (int i = 0; i < st.n; ++i) {
            const Sample& s = st.samples[i];
            if (s.id != i || s.phase < 0 || s.phase >= QSA_PHASE_COUNT) {
                r.status = QSA_PROFILE_DRIFT; r.phase = qsa_phase_name(s.phase); return r;
            }
            if (s.step != expected_step) {
                r.status = QSA_PROFILE_DRIFT; r.phase = qsa_phase_name(s.phase); return r;
            }
            if (!s.started || !s.stopped) {
                r.status = QSA_PROFILE_MISSING_PHASE; r.phase = qsa_phase_name(s.phase); return r;
            }
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, st.start[i], st.stop[i]) != cudaSuccess) {
                r.status = QSA_PROFILE_EVENT_ERROR; r.phase = qsa_phase_name(s.phase); return r;
            }
            if (!std::isfinite(ms) || ms < 0.0f) {
                r.status = QSA_PROFILE_INVALID_TIME; r.phase = qsa_phase_name(s.phase); return r;
            }
            r.samples[i].id = s.id; r.samples[i].phase = s.phase; r.samples[i].step = s.step;
            r.samples[i].ms = ms;   r.samples[i].valid = true;
            QsaPhaseTotals& t = r.totals[s.phase];
            t.count += 1; t.total_ms += ms;
            if (ms > t.max_ms) t.max_ms = ms;
        }
        for (int p = 0; p < QSA_PHASE_COUNT; ++p) {
            if ((st.expected_mask & (1 << p)) && r.totals[p].count == 0) {
                r.status = QSA_PROFILE_MISSING_PHASE; r.phase = qsa_phase_name(p); return r;
            }
        }
        r.n_samples = st.n;
        r.status    = QSA_PROFILE_OK;
        return r;
    }

private:
    struct Sample { int id = -1, phase = -1, step = -1; bool started = false, stopped = false; };

    // Heap-only while enabled; the destructor destroys any events created for the step.
    struct Impl {
        cudaEvent_t start[QSA_PHASE_MAX_SAMPLES]{};
        cudaEvent_t stop[QSA_PHASE_MAX_SAMPLES]{};
        Sample      samples[QSA_PHASE_MAX_SAMPLES];
        int         n             = 0;
        int         expected_mask = 0;
        bool        overflow      = false;
        bool        ok            = true;

        ~Impl() {
            for (int i = 0; i < QSA_PHASE_MAX_SAMPLES; ++i) {
                if (start[i] != nullptr) cudaEventDestroy(start[i]);
                if (stop[i]  != nullptr) cudaEventDestroy(stop[i]);
            }
        }

        bool ensure_events(int i) {
            if (start[i] == nullptr && cudaEventCreateWithFlags(&start[i], cudaEventDefault) != cudaSuccess) return false;
            if (stop[i]  == nullptr && cudaEventCreateWithFlags(&stop[i],  cudaEventDefault) != cudaSuccess) return false;
            return true;
        }
    };

    void release() {
        delete impl_;
        impl_    = nullptr;
        enabled_ = false;
    }

    Impl* impl_    = nullptr;
    int   step_    = -1;
    bool  enabled_ = false;
};

inline bool qsa_phase_prof_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("ZAKO_QSA_PHASE_PROF");
        return value != nullptr && std::atoi(value) != 0;
    }();
    return enabled;
}

// FP4 Tensor Core GQA split count: small batches split the KV scan more ways.
// Batch 8 -> 4, 16 -> 2, 32+ -> 1.
inline int qsa_fp4_splits(int B) {
    return (B >= 32) ? 1 : ((B >= 16) ? 2 : 4);
}

// Nonzero request-slot prefill is opt-in: the default stays on the legacy slot 0
// path, and callers that stage a prompt into another slot set this flag.
inline bool qsa_slot_prefill_enabled() {
    static const bool enabled = []() {
        const char* value = std::getenv("ZAKO_QSA_SLOT_PREFILL");
        return value != nullptr && std::atoi(value) != 0;
    }();
    return enabled;
}

// Resolve the indexer request slot from the bound KV base. Slot 0 is the legacy
// contiguous base; a nonzero base is accepted only when opted in, unpaged, and
// exactly on a slot boundary inside the KV allocation.
inline bool qsa_slot_from_kv_base(bool opt_in, int cur_kv_base, int slot_max_seq,
                                  int max_slots, int max_seq, bool paged, int* slot) {
    if (slot == nullptr || cur_kv_base < 0 || paged) return false;
    if (cur_kv_base == 0) { *slot = 0; return true; }
    if (!opt_in || slot_max_seq <= 0 || max_slots <= 1) return false;
    if ((cur_kv_base % slot_max_seq) != 0) return false;
    const int s = cur_kv_base / slot_max_seq;
    if (s <= 0 || s >= max_slots) return false;
    if ((long long)cur_kv_base + (long long)slot_max_seq > (long long)max_seq) return false;
    *slot = s;
    return true;
}

// Prepared QSA sparse dispatch. The indexer writes per-request/per-layer slot
// windows (QsaSlotView), while d_qsa_scores keeps its legacy [idx_batch, max_groups]
// row stride. Sparse staging consumes top-k groups only for contiguous KV without a
// page table: a page table, an out-of-range slot bound, or a top-k buffer aliased
// with the score/staging buffers would reinterpret slot-local groups as absolute
// positions, so those inputs are rejected instead of silently dispatched.
struct QsaSparsePlan {
    bool       sparse       = false;
    const int* topk         = nullptr;
    int        group_bound  = 0; // slot-local grouped keys for union mark/remap
    int        score_stride = 0; // legacy groups per query row for d_qsa_scores
};

inline QsaSparsePlan qsa_sparse_plan(bool indexer_active, bool use_sparse, bool paged,
                                     int slot_groups, int max_groups,
                                     const int* topk, const void* scores,
                                     const void* gmap, const void* glist) {
    QsaSparsePlan plan;
    plan.score_stride = max_groups; // scores are never re-strided to the slot window
    if (!indexer_active || !use_sparse || paged || topk == nullptr || scores == nullptr ||
        slot_groups <= 0 || slot_groups > max_groups ||
        static_cast<const void*>(topk) == scores ||
        static_cast<const void*>(topk) == gmap ||
        static_cast<const void*>(topk) == glist) {
        return plan;
    }
    plan.sparse      = true;
    plan.topk        = topk;
    plan.group_bound = slot_groups;
    return plan;
}

} // namespace q4iq

#if !defined(ZAKO_QSA_PROFILE_STANDALONE)

#include "kernels_iq_hc_cluster.cuh"

// Wave 99: Per-layer CUDA Graph body helpers (100% identical kernels to eager decode/verify!)
// Canonical single-source-of-truth layer execution helpers (called by BOTH eager path and CUDA Graph capture).
inline void Qwen4IQEngine::run_layer_hc_down_inj(const GMat& W, int B, bool exact_path, bool need_dense_q8) {
    if (exact_path &&
        q4iq::can_use_hc_down_inj_cluster2(gpu_sm_major, B, W.N, W.K, W.is_s8tc, d_q8_8192 != nullptr)) {
        #define CALL_HC_CLU2(GT) CUDA_CHECK(q4iq::launch_hc_down_inj_cluster2<GT>( \
            W.ptr, d_q8_8192, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_inj_w, W.N, W.K, B, stream))
        DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_CLU2);
        #undef CALL_HC_CLU2
        return;
    }
    if (exact_path && B <= std::max(max_verify_T, 64) && W.is_s8tc && (W.K & 127) == 0 && d_hc_part4 != nullptr) {
        int n_tiles = (W.N + 15) >> 4;
        if (B == 1) {
            #define CALL_HC_SK4_B1(GT) k_s8tc_packed_16r_sk4x8_part_b1<GT><<<dim3(n_tiles, 4), 256, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K)
            DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK4_B1);
            #undef CALL_HC_SK4_B1
        } else {
            auto launch_sk4 = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gz = (B + BT * 8 - 1) / (BT * 8);
                #define CALL_HC_SK4(GT) k_s8tc_packed_16r_sk4x8_part<GT, BT><<<dim3(n_tiles, 4, gz), 256, 0, stream>>>(W.ptr, d_q8_8192, d_hc_part4, W.N, W.K, B)
                DISPATCH_S8TC_TYPE(W.gtype, CALL_HC_SK4);
                #undef CALL_HC_SK4
            };
            if      (B <= 8)  launch_sk4(std::integral_constant<int, 1>{});
            else if (B <= 16) launch_sk4(std::integral_constant<int, 2>{});
            else              launch_sk4(std::integral_constant<int, 4>{});
        }
        k_hc_down_silu_q8_inj_sk4<<<B, 256, 0, stream>>>(d_hc_part4, d_hc_down, d_q8_256, d_inj_w, B);
    } else {
        matmul_iq(W, d_normed, need_dense_q8 ? d_q8_8192 : nullptr, d_hc_down_inj_f32, B, true, false, exact_path);
        int in_stride = (!need_dense_q8 && W.is_s8tc && W.N == 260) ? 264 : W.N;
        k_hc_down_silu_q8_inj<<<B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_inj_w, in_stride);
    }
}

inline void Qwen4IQEngine::run_layer_pre_canonical(
    int l, int B, bool is_verify, bool use_sparse,
    bool exact_path, bool need_dense_q8,
    const int* pos_ptr, int pos_imm, bool is_multi_slot,
    bool do_cpu_cold, bool mirror_on_main_stream,
    bool do_prof, double& pt0) {
    const auto& lw = layers[l];
    const bool tree_on = (tree_verify_active && is_verify);
    // Opt-in 1-layer-early async host-KV prefetch for next full-attention layer (exact math unchanged)
    if (!in_graph_capture && use_kv_prefetch_lookahead && kv_in_uva && kv_pool.host_pages() > 0 &&
        uva_pf_stream != nullptr && (l + 1) < NUM_LAYERS && ((l + 1) & 3) == 3) {
        const int next_qi = (l + 1) >> 2;
        if (next_qi < 10 && d_k_cache[next_qi] != nullptr && d_v_cache[next_qi] != nullptr) {
            const int cur_seq = (pos_ptr == nullptr) ? (pos_imm + B) : std::min(max_seq, slot_max_seq);
            const size_t pf_bytes = (size_t)std::min(std::max(cur_seq, 0), 4096) * 256;
            if (pf_bytes > 0) {
                cudaPointerAttributes k_attr{}, v_attr{};
                const bool k_managed = (cudaPointerGetAttributes(&k_attr, d_k_cache[next_qi]) == cudaSuccess &&
                                        k_attr.type == cudaMemoryTypeManaged);
                const bool v_managed = (cudaPointerGetAttributes(&v_attr, d_v_cache[next_qi]) == cudaSuccess &&
                                        v_attr.type == cudaMemoryTypeManaged);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
                cudaMemLocation dev_loc{};
                dev_loc.type = cudaMemLocationTypeDevice;
                dev_loc.id = 0;
                if (k_managed) cudaMemPrefetchAsync(d_k_cache[next_qi], pf_bytes, dev_loc, 0, uva_pf_stream);
                if (v_managed) cudaMemPrefetchAsync(d_v_cache[next_qi], pf_bytes, dev_loc, 0, uva_pf_stream);
#else
                if (k_managed) cudaMemPrefetchAsync(d_k_cache[next_qi], pf_bytes, 0, uva_pf_stream);
                if (v_managed) cudaMemPrefetchAsync(d_v_cache[next_qi], pf_bytes, 0, uva_pf_stream);
#endif
            }
        }
    }
    // Attention Hyper-Connection Input Mix
    run_layer_hc_down_inj(lw.ahc_down_inj, B, exact_path, need_dense_q8);
    if (gpu_sm_major >= 12 && B >= 512 && !need_dense_q8 && lw.ahc_up.is_s8tc && lw.ahc_up.N == HC_DIM && lw.ahc_up.K == 256) {
        int n_tiles = (lw.ahc_up.N + 15) >> 4;
        int total_w = n_tiles * (lw.ahc_up.K >> 5);
        #define CALL_DQ_HC(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(lw.ahc_up.ptr, d_pf_W_bf16, lw.ahc_up.N, lw.ahc_up.K, lw.ahc_up.N)
        DISPATCH_S8TC_TYPE(lw.ahc_up.gtype, CALL_DQ_HC);
        #undef CALL_DQ_HC
        k_hc_up_mix_finalize_bf16tc_pf<<<dim3((B + 63) / 64, 64), 128, 0, stream>>>(
            d_hc_down, d_pf_W_bf16, d_normed, d_mixed, nullptr, B);
    } else {
        matmul_iq(lw.ahc_up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path);
        k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, need_dense_q8 ? d_q8_2048 : nullptr);
    }

    // Capture DFlash2 target taps at layers {20, 24, 28, 32, 36}
    if (has_dflash && l >= 20 && l <= 36 && ((l - 20) % 4 == 0)) {
        k_df_capture_tap_iq<<<dim3(B, 8), 256, 0, stream>>>(d_mixed, d_df_taps, (l - 20) / 4);
    }

    // Attention / GDN Sub-Block
    if (l % 4 != 3) {
        int gi = l - (l >> 2);
        __nv_bfloat16* qkvz_buf = d_gdn_qkvz; // Wave 11: always use arena d_gdn_qkvz (commit replays from d_gdn_preconv!)
        float*         ba_buf   = is_verify ? d_gdn_ba_save[gi]   : d_gdn_ba_f32;
        matmul_iq(lw.gdn_qkvz, d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, qkvz_buf, B, false, false, exact_path);
        matmul_iq(lw.gdn_ba,   d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, ba_buf,   B, true,  false, exact_path);
        if (!is_verify && B >= 32 && d_wy_W != nullptr) {
            if (gi == 0 && replayssm_ready()) {
                q4iq::launch_replayssm_flush_single_slot_fp32(
                    d_gdn_commit_desc, d_gdn_conv_state_all[0],
                    replayssm_ring.view(), cur_bound_lane, 30, stream);
            }
            int n_ch  = (B + 63) / 64;
            int C_pad = n_ch * 64;
            k_pf_gdn_conv1d_save_halo_iq<<<dim3(64, n_ch + 1), 128, 0, stream>>>(
                qkvz_buf, d_gdn_conv_state[gi], d_wy_halo, B, n_ch);
            if (gpu_sm_major >= 12) {
                k_pf_gdn_conv1d_silu_par_v4_iq<<<dim3(16, n_ch), 128, 0, stream>>>(
                    qkvz_buf, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
            } else {
                k_pf_gdn_conv1d_silu_par_iq<<<dim3(64, n_ch), 128, 0, stream>>>(
                    qkvz_buf, lw.gdn_conv, d_wy_halo, d_gdn_conv_state[gi], B, n_ch);
            }
            if (B <= kWyFusedMaxTokens) {
                launch_pf_gdn_wy_fused_iq(
                    qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                    d_gdn_state[gi], d_gdn_state[gi], d_gdn_core, B, n_ch, stream);
            } else {
                k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                    qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                    d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                    d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                    d_gdn_state[gi], d_gdn_state[gi], d_gdn_core, B, C_pad, n_ch);
            }
        } else if (is_multi_slot && is_verify && batch_verify_vt > 1) {
            int B_slots = B / batch_verify_vt;
            if (gi == 0 && replayssm_ready()) {
                q4iq::launch_replayssm_validate_slots(
                    d_gdn_conv_state_all[0], replayssm_ring.view(),
                    d_batch_slot_ids, B_slots, 0, stream);
            }
            k_gdn_conv1d_silu_batch_verify_iq<<<dim3(64, B_slots), 128, 0, stream>>>(
                qkvz_buf, lw.gdn_conv, d_gdn_conv_state_all[gi], d_gdn_preconv[gi], d_batch_slot_ids, batch_verify_vt,
                tree_on ? d_tree_parent : nullptr, tree_on ? d_tree_depth : nullptr);
            if (replayssm_ready()) {
                const bool r_bf16 = (use_gdn_state_bf16 && d_gdn_state_bf16_all[gi] != nullptr);
                q4iq::ReplaySsmVerifyDesc<q4iq::REPLAYSSM_DEFAULT_L> vdesc{};
                vdesc.qkvz          = qkvz_buf;
                vdesc.ba_raw        = ba_buf;
                vdesc.ssm_a         = lw.gdn_neg_A;
                vdesc.dt_bias       = lw.gdn_dt_bias;
                vdesc.state_ckpt    = r_bf16 ? static_cast<const void*>(d_gdn_state_bf16_all[gi])
                                             : static_cast<const void*>(d_gdn_state_all[gi]);
                vdesc.ring          = replayssm_ring.view();
                vdesc.layer_idx     = gi;
                vdesc.slot_ids      = d_batch_slot_ids;
                vdesc.out_bf16      = d_gdn_core;
                vdesc.B_slots       = B_slots;
                vdesc.vt            = batch_verify_vt;
                vdesc.use_bf16_ckpt = r_bf16;
                q4iq::launch_replayssm_verify<q4iq::REPLAYSSM_DEFAULT_L>(vdesc, stream, tree_on ? d_tree_parent : nullptr);
            } else if (use_gdn_state_bf16 && d_gdn_state_bf16_all[gi]) {
                if (tree_on) {
                    k_gdn_recurrence_batch_verify_bf16_iq<true><<<dim3(32, 16, B_slots), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_gdn_state_bf16_all[gi], d_batch_slot_ids, d_gdn_core, batch_verify_vt, nullptr, d_tree_parent);
                } else {
                    k_gdn_recurrence_batch_verify_bf16_iq<<<dim3(32, 16, B_slots), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_gdn_state_bf16_all[gi], d_batch_slot_ids, d_gdn_core, batch_verify_vt, nullptr);
                }
            } else {
                if (tree_on) {
                    k_gdn_recurrence_batch_verify_iq<true><<<dim3(32, 16, B_slots), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_gdn_state_all[gi], d_batch_slot_ids, d_gdn_core, batch_verify_vt, nullptr, false, d_tree_parent, nullptr);
                } else {
                    k_gdn_recurrence_batch_verify_iq<<<dim3(32, 16, B_slots), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_gdn_state_all[gi], d_batch_slot_ids, d_gdn_core, batch_verify_vt, nullptr, false);
                }
            }
        } else if (is_multi_slot) {
            if (gi == 0 && replayssm_ready()) {
                q4iq::launch_replayssm_validate_slots(
                    d_gdn_conv_state_all[0], replayssm_ring.view(),
                    d_batch_slots, B, 0, stream);
                q4iq::ReplaySsmCommitDesc<q4iq::REPLAYSSM_DEFAULT_L> fdesc{};
                fdesc.layer_descs     = d_gdn_commit_desc;
                fdesc.state_bf16_ptrs = nullptr;
                fdesc.conv_ptrs       = nullptr;
                fdesc.preconv_ptrs    = nullptr;
                fdesc.ring            = replayssm_ring.view();
                fdesc.slot_ids        = d_batch_slots;
                fdesc.n_acc_arr       = nullptr;
                fdesc.B_slots         = B;
                fdesc.vt              = 1;
                fdesc.num_layers      = 30;
                fdesc.use_bf16_ckpt   = false;
                fdesc.commit_conv     = false;
                q4iq::launch_replayssm_force_flush<q4iq::REPLAYSSM_DEFAULT_L>(fdesc, stream);
            }
            k_gdn_conv1d_silu_batch_iq<<<dim3(64, B), 128, 0, stream>>>(
                qkvz_buf, lw.gdn_conv, d_gdn_conv_state_all[gi], d_batch_slots);
            k_gdn_recurrence_batch_iq<<<dim3(32, 16, B), 128, 0, stream>>>(
                qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                d_gdn_state_all[gi], d_batch_slots, d_gdn_core);
        } else {
            if (gi == 0 && replayssm_ready()) {
                q4iq::launch_replayssm_flush_single_slot_fp32(
                    d_gdn_commit_desc, d_gdn_conv_state_all[0],
                    replayssm_ring.view(), cur_bound_lane, 30, stream);
            }
            k_gdn_conv1d_silu_fast_iq<<<64, 128, 0, stream>>>(
                qkvz_buf, lw.gdn_conv, d_gdn_conv_state[gi],
                is_verify ? d_gdn_preconv[gi] : nullptr, B, is_verify ? 0 : B,
                tree_on ? d_tree_parent : nullptr, tree_on ? d_tree_depth : nullptr);
            if (is_verify && B >= 32 && d_wy_W != nullptr && !tree_on) {
                int n_ch  = (B + 63) / 64;
                int C_pad = n_ch * 64;
                if (B <= kWyFusedMaxTokens) {
                    launch_pf_gdn_wy_fused_iq(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_gdn_state[gi], nullptr, d_gdn_core, B, n_ch, stream);
                } else {
                    k_pf_gdn_wy_prep_iq<<<dim3(32, n_ch), 128, 0, stream>>>(
                        qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast, B, C_pad, n_ch);
                    k_pf_gdn_wy_state_and_out_iq<<<dim3(32, 4), 256, 0, stream>>>(
                        d_wy_W, d_wy_U, d_wy_Q, d_wy_K, d_wy_Mqk, d_wy_Glast,
                        d_gdn_state[gi], nullptr, d_gdn_core, B, C_pad, n_ch);
                }
            } else if (tree_on) {
                k_gdn_recurrence_iq<true><<<dim3(32, 16), 128, 0, stream>>>(
                    qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                    d_gdn_state[gi], nullptr, nullptr,
                    d_gdn_core, B, d_tree_parent, nullptr);
            } else {
                k_gdn_recurrence_iq<<<dim3(32, 16), 128, 0, stream>>>(
                    qkvz_buf, ba_buf, lw.gdn_neg_A, lw.gdn_dt_bias,
                    d_gdn_state[gi], is_verify ? nullptr : d_gdn_state[gi], nullptr,
                    d_gdn_core, B);
            }
        }
        if (gpu_sm_major >= 12 && !need_dense_q8 && B >= 64) {
            k_gdn_norm_gate_bf16_pf<<<dim3(B, 8), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm);
        } else {
            k_gdn_norm_gate_q8<<<dim3(B, 32), 128, 0, stream>>>(d_gdn_core, qkvz_buf, lw.gdn_norm, need_dense_q8 ? d_q8_4096 : nullptr);
        }
        matmul_iq(lw.gdn_out, d_gdn_core, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
    } else {
        // Never record events during CUDA graph capture: capture must stay event-free.
        const bool qsa_prof_on = qsa_phase_prof_enabled() && !in_graph_capture;
        // Per-layer invocation sequence, not a decode step; binds samples to this call only.
        static thread_local int qsa_prof_seq_next = 0;
        const int qsa_prof_seq = qsa_prof_on ? ++qsa_prof_seq_next : -1;
        QsaPhaseProfiler qsa_prof;
        qsa_prof.begin_step(qsa_prof_seq, qsa_prof_on);
        int qi = l >> 2;
        const int* kv_pt_arg = nullptr;
        int kv_pt_stride = 0;
        const int* kv_pt_slots = nullptr;
        if (d_kv_page_table != nullptr) {
            if (is_multi_slot) {
                kv_pt_arg = d_kv_page_table;
                kv_pt_stride = kv_num_pages;
                kv_pt_slots = d_batch_slots;
            } else if (cur_paged_slot >= 0) {
                kv_pt_arg = d_kv_page_table + (size_t)cur_paged_slot * kv_num_pages;
                kv_pt_stride = kv_num_pages;
                kv_pt_slots = nullptr;
            }
        }
        // QSA indexer runs on contiguous KV only. Request slot 0 is the legacy path;
        // nonzero request slots are opt-in and must land exactly on an unpaged slot
        // boundary. In paged / multi-slot mode d_idx_qk is never consumed, so the
        // attn_idx_qk matmul and indexer kernels are skipped cleanly.
        QsaSlotView qsa_slot;
        int qsa_slot_id = 0;
        const bool qsa_slot_ok =
            qsa_slot_from_kv_base(qsa_slot_prefill_enabled(), cur_kv_base, slot_max_seq,
                                  max_slots, max_seq, kv_pt_arg != nullptr, &qsa_slot_id) &&
            idx_slot_view(qi, qsa_slot_id, &qsa_slot);
        const bool qsa_nonzero_slot = qsa_slot_ok && qsa_slot_id > 0;
        const bool need_qsa_idx = (!is_multi_slot && qsa_slot_ok);
        int8_t*        idx_k_grp = qsa_slot_ok ? qsa_slot.k_grp     : d_idx_k_grp[qi];
        float*         idx_k_sc  = qsa_slot_ok ? qsa_slot.k_sc      : d_idx_k_sc[qi];
        __nv_bfloat16* idx_tail  = qsa_slot_ok ? qsa_slot.tail      : d_idx_tail[qi];
        __nv_bfloat16* idx_raw   = qsa_slot_ok ? qsa_slot.raw_save  : d_idx_raw_save[qi];
        const QsaSparsePlan qsa_plan = qsa_sparse_plan(
            need_qsa_idx, use_sparse, kv_pt_arg != nullptr,
            qsa_slot_ok ? (int)qsa_slot.groups : 0, max_groups,
            d_qsa_topk, d_qsa_scores, d_kv_stage_gmap, d_kv_stage_glist);
        const int* topk_arg = qsa_plan.topk;
        const int sparse_groups = qsa_plan.sparse ? qsa_plan.group_bound : max_groups;
        const bool use_exact_idx = exact_path || (B <= 64);
        const bool idx_uses_direct_kernel =
            (use_exact_idx && (lw.attn_idx_qk.gtype == GGML_TYPE_BF16 || lw.attn_idx_qk.gtype == GGML_TYPE_F32)) ||
            (use_exact_idx && lw.attn_idx_qk.is_s8tc && need_dense_q8 && d_q8_2048 != nullptr) ||
            (!lw.attn_idx_qk.is_s8tc && need_dense_q8 && d_q8_2048 != nullptr && B <= 8 &&
             lw.attn_idx_qk.gtype != GGML_TYPE_BF16 && lw.attn_idx_qk.gtype != GGML_TYPE_F32);
        const bool overlap_idx_full = need_qsa_idx && use_indexer_stream && (indexer_stream != nullptr) && idx_uses_direct_kernel;
        const bool overlap_idx_post = need_qsa_idx && use_indexer_stream && (indexer_stream != nullptr) && !idx_uses_direct_kernel;
        cudaStream_t idx_s = (overlap_idx_full || overlap_idx_post) ? indexer_stream : stream;
        auto qsa_prof_begin = [&](int phase) { if (qsa_prof.enabled()) qsa_prof.begin(phase, idx_s); };
        auto qsa_prof_end   = [&](int phase) { if (qsa_prof.enabled()) qsa_prof.end(phase, idx_s); };

        auto launch_qsa_indexer_post = [&]() {
            k_qsa_idx_rope_store_iq<<<dim3(B, 5), 128, 0, idx_s>>>(
                d_idx_qk, lw.attn_idx_qn, lw.attn_idx_kn, idx_tail,
                d_idx_q_s8, d_idx_q_sc, idx_k_grp, idx_k_sc,
                is_verify ? idx_raw : nullptr,
                pos_ptr, pos_imm, tree_on ? d_tree_rope_pos : nullptr);
            if (!is_verify) {
                k_qsa_idx_tail_commit<<<1, 128, 0, idx_s>>>(
                    idx_tail, d_idx_qk, 640, 512, pos_ptr, pos_imm, B);
            }
            if (use_sparse) {
                // Phases this branch is known to execute, declared before any launch so a
                // silently skipped kernel is reported instead of passing as OK.
                qsa_prof.expect(QSA_PHASE_SCORE);
                qsa_prof.expect(QSA_PHASE_TOPK);
                if (B == 1) {
                    qsa_prof_begin(QSA_PHASE_SCORE);
                    k_qsa_idx_score_s8tc<1><<<256, 128, 0, idx_s>>>(
                        d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                        d_qsa_scores, pos_ptr, pos_imm, max_groups, 1);
                    qsa_prof_end(QSA_PHASE_SCORE);
                    qsa_prof_begin(QSA_PHASE_TOPK);
                    k_qsa_topk_512grp_iq<<<1, 512, 0, idx_s>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups);
                    qsa_prof_end(QSA_PHASE_TOPK);
                } else if (B <= 8) {
                    qsa_prof_begin(QSA_PHASE_SCORE);
                    k_qsa_idx_score_s8tc<8><<<256, 128, 0, idx_s>>>(
                        d_idx_q_s8, d_idx_q_sc, d_idx_k_grp[qi], d_idx_k_sc[qi],
                        d_qsa_scores, pos_ptr, pos_imm, max_groups, B);
                    qsa_prof_end(QSA_PHASE_SCORE);
                    qsa_prof_begin(QSA_PHASE_TOPK);
                    k_qsa_topk_512grp_iq<<<B, 512, 0, idx_s>>>(d_qsa_scores, d_qsa_topk, pos_ptr, pos_imm, max_groups);
                    qsa_prof_end(QSA_PHASE_TOPK);
                } else if (idx_batch >= 64) {
                    for (int q0 = 0; q0 < B; q0 += 64) {
                        int qb = std::min(64, B - q0);
                        qsa_prof_begin(QSA_PHASE_SCORE);
                        k_qsa_idx_score_s8tc_b64<<<256, 256, 0, idx_s>>>(
                            d_idx_q_s8 + (size_t)q0 * 512, d_idx_q_sc + (size_t)q0 * 4,
                            d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm + q0, max_groups, qb);
                        qsa_prof_end(QSA_PHASE_SCORE);
                        qsa_prof_begin(QSA_PHASE_TOPK);
                        k_qsa_topk_512grp_iq<<<qb, 512, 0, idx_s>>>(
                            d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, max_groups);
                        qsa_prof_end(QSA_PHASE_TOPK);
                    }
                } else {
                    for (int q0 = 0; q0 < B; q0 += 16) {
                        int qb = std::min(16, B - q0);
                        qsa_prof_begin(QSA_PHASE_SCORE);
                        k_qsa_idx_score_s8tc<16><<<256, 128, 0, idx_s>>>(
                            d_idx_q_s8 + (size_t)q0 * 512, d_idx_q_sc + (size_t)q0 * 4,
                            d_idx_k_grp[qi], d_idx_k_sc[qi],
                            d_qsa_scores, pos_ptr, pos_imm + q0, max_groups, qb);
                        qsa_prof_end(QSA_PHASE_SCORE);
                        qsa_prof_begin(QSA_PHASE_TOPK);
                        k_qsa_topk_512grp_iq<<<qb, 512, 0, idx_s>>>(
                            d_qsa_scores, d_qsa_topk + (size_t)q0 * 512, pos_ptr, pos_imm + q0, max_groups);
                        qsa_prof_end(QSA_PHASE_TOPK);
                    }
                }
            }
        };

        if (overlap_idx_full) {
            // Fork full QSA indexer pipeline onto indexer_stream concurrently with QKV projections & KV store!
            CUDA_CHECK(cudaEventRecord(ev_idx_start, stream));
            CUDA_CHECK(cudaStreamWaitEvent(indexer_stream, ev_idx_start, 0));
            matmul_iq(lw.attn_idx_qk, d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, d_idx_qk, B, false, false, exact_path, false, indexer_stream);
            launch_qsa_indexer_post();
            CUDA_CHECK(cudaEventRecord(ev_idx_done, indexer_stream));
        }

        matmul_iq(lw.attn_q,      d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, d_q_raw, B, false, false, exact_path);
        if (exact_path && B <= 128 && lw.attn_k.is_s8tc && lw.attn_v.is_s8tc &&
            lw.attn_k.gtype == lw.attn_v.gtype && lw.attn_k.N == lw.attn_v.N && lw.attn_k.K == lw.attn_v.K &&
            need_dense_q8 && d_q8_2048 != nullptr) {
            int kv_dual_g = ((lw.attn_k.N + 15) / 16) * 2;
            if (B == 1) {
                #define CALL_KV_DUAL_B1(GT) k_s8tc_packed_dual_16r_sk4_b1<GT><<<kv_dual_g, 128, 0, stream>>>(lw.attn_k.ptr, lw.attn_v.ptr, d_q8_2048, d_k_raw, d_v_raw, lw.attn_k.N, lw.attn_k.K)
                switch (lw.attn_k.gtype) {
                    case GGML_TYPE_Q8_0:   CALL_KV_DUAL_B1(GGML_TYPE_Q8_0); break;
                    case GGML_TYPE_IQ4_XS: CALL_KV_DUAL_B1(GGML_TYPE_IQ4_XS); break;
                    case GGML_TYPE_Q4_0:   CALL_KV_DUAL_B1(GGML_TYPE_Q4_0); break;
                    case GGML_TYPE_Q4_K:   CALL_KV_DUAL_B1(GGML_TYPE_Q4_K); break;
                    case GGML_TYPE_Q5_K:   CALL_KV_DUAL_B1(GGML_TYPE_Q5_K); break;
                    case GGML_TYPE_Q6_K:   CALL_KV_DUAL_B1(GGML_TYPE_Q6_K); break;
                    default:
                        matmul_iq(lw.attn_k, d_mixed, d_q8_2048, d_k_raw, B, false, false, exact_path);
                        matmul_iq(lw.attn_v, d_mixed, d_q8_2048, d_v_raw, B, false, false, exact_path);
                        break;
                }
                #undef CALL_KV_DUAL_B1
            } else {
                int gy = (B + 31) / 32;
                constexpr int BT = 4;
                #define CALL_KV_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT><<<dim3(kv_dual_g, gy), 128, 0, stream>>>(lw.attn_k.ptr, lw.attn_v.ptr, d_q8_2048, d_k_raw, d_v_raw, lw.attn_k.N, lw.attn_k.K, B)
                switch (lw.attn_k.gtype) {
                    case GGML_TYPE_Q8_0:   CALL_KV_DUAL(GGML_TYPE_Q8_0); break;
                    case GGML_TYPE_IQ4_XS: CALL_KV_DUAL(GGML_TYPE_IQ4_XS); break;
                    case GGML_TYPE_Q4_0:   CALL_KV_DUAL(GGML_TYPE_Q4_0); break;
                    case GGML_TYPE_Q4_K:   CALL_KV_DUAL(GGML_TYPE_Q4_K); break;
                    case GGML_TYPE_Q5_K:   CALL_KV_DUAL(GGML_TYPE_Q5_K); break;
                    case GGML_TYPE_Q6_K:   CALL_KV_DUAL(GGML_TYPE_Q6_K); break;
                    default:
                        matmul_iq(lw.attn_k, d_mixed, d_q8_2048, d_k_raw, B, false, false, exact_path);
                        matmul_iq(lw.attn_v, d_mixed, d_q8_2048, d_v_raw, B, false, false, exact_path);
                        break;
                }
                #undef CALL_KV_DUAL
            }
        } else {
            matmul_iq(lw.attn_k,      d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, d_k_raw, B, false, false, exact_path, true);
            matmul_iq(lw.attn_v,      d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, d_v_raw, B, false, false, exact_path, true);
        }
        if (need_qsa_idx && !overlap_idx_full) {
            matmul_iq(lw.attn_idx_qk, d_mixed, need_dense_q8 ? d_q8_2048 : nullptr, d_idx_qk, B, false, false, exact_path, true);
            if (overlap_idx_post) {
                // Fork post-matmul indexer (RoPE + group-4 compress + score + top-K) concurrently with QKV store!
                CUDA_CHECK(cudaEventRecord(ev_idx_start, stream));
                CUDA_CHECK(cudaStreamWaitEvent(indexer_stream, ev_idx_start, 0));
                launch_qsa_indexer_post();
                CUDA_CHECK(cudaEventRecord(ev_idx_done, indexer_stream));
            }
        }

        const int k_kv_mode = effective_kv_mode(qi, true);
        const int v_kv_mode = effective_kv_mode(qi, false);
        const bool mixed_l0_k = (k_kv_mode == 0 && v_kv_mode != 0);
        void* const* k_ptrs_arg  = (d_kv_page_table != nullptr) ? d_k_page_ptrs[qi]  : nullptr;
        void* const* v_ptrs_arg  = (d_kv_page_table != nullptr) ? d_v_page_ptrs[qi]  : nullptr;
        half* const* ks_ptrs_arg = (d_kv_page_table != nullptr && k_kv_mode >= 1 && k_kv_mode <= 3) ? d_ks_page_ptrs[qi] : nullptr;
        half* const* vs_ptrs_arg = (d_kv_page_table != nullptr && v_kv_mode >= 1 && v_kv_mode <= 3) ? d_vs_page_ptrs[qi] : nullptr;
        k_qsa_qkv_rope_store_kv_iq<<<dim3(B, 20), 256, 0, stream>>>(
            d_q_raw, d_k_raw, d_v_raw, d_idx_qk,
            lw.attn_q_norm, lw.attn_k_norm, lw.attn_idx_qn, lw.attn_idx_kn,
            idx_tail, d_q_rot, d_q_gate, d_idx_q_s8, d_idx_q_sc,
            d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
            idx_k_grp, idx_k_sc,
            is_verify ? idx_raw : nullptr,
            pos_ptr, pos_imm, kv_mode,
            is_multi_slot ? d_batch_pos : nullptr,
            is_multi_slot ? d_batch_kv_base : nullptr,
            is_multi_slot ? 0 : cur_kv_base,
            kv_pt_arg, kv_pt_stride, kv_pt_slots,
            k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg,
            tree_on ? d_tree_rope_pos : nullptr,
            cur_mrope_pos,
            cur_mrope_pos ? 0 : cur_mrope_delta,
            is_multi_slot ? d_batch_mrope_delta : nullptr,
            k_kv_mode);

        if (overlap_idx_full || overlap_idx_post) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_idx_done, 0));
        } else if (need_qsa_idx) {
            launch_qsa_indexer_post();
        }
        double tqsa_mid = 0.0;
        if (do_prof && profile_layers >= 2) { CUDA_CHECK(cudaStreamSynchronize(stream)); tqsa_mid = now_sec(); prof_qsa_idx_ms += (tqsa_mid - pt0) * 1e3; }

        static const bool qsa_verify_f16tc = (std::getenv("QWEN4_QSA_VERIFY_F16TC") && atoi(std::getenv("QWEN4_QSA_VERIFY_F16TC")) != 0);
        static const bool batch_fp4_gqa = [] {
            const char* value = std::getenv("ZAKO_BATCH_FP4_GQA");
            return value && std::strcmp(value, "1") == 0;
        }();
        const bool fp4_slot_prefill = !mixed_l0_k && batch_fp4_gqa && kv_mode == 3 && !is_verify && !is_multi_slot && !use_sparse &&
                                      kv_pt_arg == nullptr && cur_kv_base > 0 && pos_ptr == nullptr && B >= 8;
        const bool can_stage_kv = (!mixed_l0_k && use_kv_stage && kv_in_uva && (kv_mode == 2 || kv_mode == 3) && d_kv_stage_k != nullptr &&
                                   !is_multi_slot && (cur_kv_base == 0 || qsa_nonzero_slot) && kv_pt_arg == nullptr && B >= (use_sparse ? 4 : 2));
        const bool use_f16tc_gqa = (kv_mode <= 3) && (fp4_slot_prefill || (qsa_nonzero_slot && can_stage_kv) ||
            ((!is_verify || qsa_verify_f16tc) && B >= 8 && !is_multi_slot &&
             (kv_pt_arg != nullptr ? true : cur_kv_base == 0)));
        const bool use_ms_verify_qt = (kv_mode <= 3) && (is_multi_slot && is_verify && batch_verify_vt > 1 && (B % batch_verify_vt) == 0 && topk_arg == nullptr);
        const int ms_qt_tiles_per_slot = use_ms_verify_qt ? ((batch_verify_vt + 3) / 4) : 1;
        const int ms_qt_grid_x = use_ms_verify_qt ? ((B / batch_verify_vt) * ms_qt_tiles_per_slot) : B;
        const int est_ctx = is_multi_slot ? slot_max_seq : ((pos_ptr == nullptr) ? (pos_imm + B) : max_seq);
        const int ar_splits = (est_ctx >= 1024) ? std::max(1, std::min(16, 40 / (B * 2))) : 1;
        int n_splits = use_f16tc_gqa ? qsa_fp4_splits(B)
                     : (use_ms_verify_qt ? ((ms_qt_grid_x <= 4) ? 16 : ((ms_qt_grid_x <= 8) ? 8 : ((ms_qt_grid_x <= 16) ? 4 : ((ms_qt_grid_x <= 32) ? 2 : 1))))
                     : ((is_multi_slot && is_verify) ? ((B <= 16) ? 8 : ((B <= 32) ? 4 : ((B <= 64) ? 2 : 1)))
                     : ((is_verify || B == 1) ? 16 : ar_splits)));
        if (can_stage_kv) {
            // Declared up front: both phases run in every staged iteration.
            qsa_prof.expect(QSA_PHASE_STAGE);
            qsa_prof.expect(QSA_PHASE_ATTN);
            const size_t qsa_tok_base = qsa_nonzero_slot ? (size_t)cur_kv_base : 0;
            const uint8_t* src_k = reinterpret_cast<const uint8_t*>(d_k_cache[qi]) + qsa_tok_base * 256;
            const uint8_t* src_v = reinterpret_cast<const uint8_t*>(d_v_cache[qi]) + qsa_tok_base * 256;
            const half* src_ks = d_k_scales[qi] + qsa_tok_base * 16;
            const half* src_vs = d_v_scales[qi] + qsa_tok_base * 16;
            auto qsa_stage_prof_begin = [&](int phase) { if (qsa_prof.enabled()) qsa_prof.begin(phase, stream); };
            auto qsa_stage_prof_end   = [&](int phase) { if (qsa_prof.enabled()) qsa_prof.end(phase, stream); };
            if (!use_sparse) {
                qsa_stage_prof_begin(QSA_PHASE_STAGE);
                k_qsa_stage_contig_kv_int4_iq<<<80, 256, 0, stream>>>(
                    src_k, src_v, src_ks, src_vs,
                    d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs,
                    pos_ptr, pos_imm, B, kv_stage_max_groups * 4);
                qsa_stage_prof_end(QSA_PHASE_STAGE);
                qsa_stage_prof_begin(QSA_PHASE_ATTN);
                if (use_f16tc_gqa) {
                    if (kv_mode == 3) {
                        k_qsa_gqa8_f16tc_iq<3><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, nullptr,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
                    } else {
                        k_qsa_gqa8_f16tc_iq<2><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, nullptr,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
                    }
                } else {
                    if (kv_mode == 3) {
                        k_qsa_splitkv_gqa8_iq<3><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                            d_q_rot, d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, nullptr,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                            nullptr, nullptr, 0, nullptr, 0, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
                    } else {
                        k_qsa_splitkv_gqa8_iq<2><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                            d_q_rot, d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, nullptr,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                            nullptr, nullptr, 0, nullptr, 0, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr,
                            tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
                    }
                }
                qsa_stage_prof_end(QSA_PHASE_ATTN);
            } else {
                int qt = (B <= kv_stage_max_qt) ? B : kv_stage_max_qt;
                for (int q0 = 0; q0 < B; q0 += qt) {
                    int qb = std::min(qt, B - q0);
                    const int* tile_pos_ptr = pos_ptr;
                    if (pos_ptr != nullptr && q0 > 0) {
                        k_qsa_tile_pos_offset<<<1, 1, 0, stream>>>(pos_ptr, q0, d_kv_stage_num_u + 1);
                        tile_pos_ptr = d_kv_stage_num_u + 1;
                    }
                    qsa_stage_prof_begin(QSA_PHASE_STAGE);
                    k_qsa_union_mark_iq<<<qb, 256, 0, stream>>>(
                        d_qsa_topk + (size_t)q0 * 512, d_kv_stage_gmap, d_kv_stage_glist, d_kv_stage_num_u,
                        tile_pos_ptr, pos_imm + q0, sparse_groups);
                    k_qsa_union_remap_iq<<<qb, 256, 0, stream>>>(
                        d_qsa_topk + (size_t)q0 * 512, d_kv_stage_gmap, d_kv_stage_topk,
                        tile_pos_ptr, pos_imm + q0, sparse_groups);
                    k_qsa_gather_kv_int4_iq<<<80, 256, 0, stream>>>(
                        src_k, src_v, src_ks, src_vs,
                        d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs,
                        d_kv_stage_glist, d_kv_stage_num_u);
                    qsa_stage_prof_end(QSA_PHASE_STAGE);
                    qsa_stage_prof_begin(QSA_PHASE_ATTN);
                    if (use_f16tc_gqa) {
                        if (kv_mode == 3) {
                            k_qsa_gqa8_f16tc_iq<3><<<dim3(qb, 2, n_splits), 128, 0, stream>>>(
                                d_q_rot + (size_t)q0 * 16 * 256,
                                d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, d_kv_stage_topk,
                                d_part_O + (size_t)q0 * 16 * n_splits * 256,
                                d_part_m + (size_t)q0 * 16 * n_splits,
                                d_part_l + (size_t)q0 * 16 * n_splits,
                                tile_pos_ptr, pos_imm + q0, n_splits, nullptr,
                                src_k, src_v, src_ks, src_vs);
                        } else {
                            k_qsa_gqa8_f16tc_iq<2><<<dim3(qb, 2, n_splits), 128, 0, stream>>>(
                                d_q_rot + (size_t)q0 * 16 * 256,
                                d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, d_kv_stage_topk,
                                d_part_O + (size_t)q0 * 16 * n_splits * 256,
                                d_part_m + (size_t)q0 * 16 * n_splits,
                                d_part_l + (size_t)q0 * 16 * n_splits,
                                tile_pos_ptr, pos_imm + q0, n_splits, nullptr,
                                src_k, src_v, src_ks, src_vs);
                        }
                    } else {
                        if (kv_mode == 3) {
                            k_qsa_splitkv_gqa8_iq<3><<<dim3(qb, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot + (size_t)q0 * 16 * 256,
                                d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, d_kv_stage_topk,
                                d_part_O + (size_t)q0 * 16 * n_splits * 256,
                                d_part_m + (size_t)q0 * 16 * n_splits,
                                d_part_l + (size_t)q0 * 16 * n_splits,
                                tile_pos_ptr, pos_imm + q0, n_splits,
                                nullptr, nullptr, 0, nullptr, 0, nullptr,
                                src_k, src_v, src_ks, src_vs,
                                nullptr, nullptr, nullptr, nullptr);
                        } else {
                            k_qsa_splitkv_gqa8_iq<2><<<dim3(qb, 2, n_splits), 256, 0, stream>>>(
                                d_q_rot + (size_t)q0 * 16 * 256,
                                d_kv_stage_k, d_kv_stage_v, d_kv_stage_ks, d_kv_stage_vs, d_kv_stage_topk,
                                d_part_O + (size_t)q0 * 16 * n_splits * 256,
                                d_part_m + (size_t)q0 * 16 * n_splits,
                                d_part_l + (size_t)q0 * 16 * n_splits,
                                tile_pos_ptr, pos_imm + q0, n_splits,
                                nullptr, nullptr, 0, nullptr, 0, nullptr,
                                src_k, src_v, src_ks, src_vs,
                                nullptr, nullptr, nullptr, nullptr);
                        }
                    }
                    qsa_stage_prof_end(QSA_PHASE_ATTN);
                    k_qsa_union_clear_iq<<<1, 256, 0, stream>>>(
                        d_kv_stage_gmap, d_kv_stage_glist, d_kv_stage_num_u);
                }
            }
        } else if (use_f16tc_gqa) {
            const bool use_qt4_pf = (gpu_sm_major >= 12 && !is_verify && !use_sparse && topk_arg == nullptr && n_splits == 1 && B >= 64);
            if (mixed_l0_k) {
                auto launch_mixed_f16tc = [&](auto v_tag) {
                    constexpr int VM = decltype(v_tag)::value;
                    if (use_qt4_pf) {
                        k_qsa_gqa8_f16tc_qt_iq<0, 4, VM><<<dim3((B + 3) / 4, 2, 1), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, d_v_scales[qi],
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, B, kv_pt_arg,
                            k_ptrs_arg, v_ptrs_arg, nullptr, vs_ptrs_arg);
                    } else {
                        k_qsa_gqa8_f16tc_iq<0, VM><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                            d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, d_v_scales[qi], topk_arg,
                            d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, kv_pt_arg,
                            nullptr, nullptr, nullptr, nullptr,
                            tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0,
                            k_ptrs_arg, v_ptrs_arg, nullptr, vs_ptrs_arg);
                    }
                };
                if (v_kv_mode == 1)      launch_mixed_f16tc(std::integral_constant<int, 1>{});
                else if (v_kv_mode == 2) launch_mixed_f16tc(std::integral_constant<int, 2>{});
                else                     launch_mixed_f16tc(std::integral_constant<int, 3>{});
            } else if (kv_mode == 0) {
                if (use_qt4_pf) {
                    k_qsa_gqa8_f16tc_qt_iq<0, 4><<<dim3((B + 3) / 4, 2, 1), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, B, kv_pt_arg,
                        k_ptrs_arg, v_ptrs_arg, nullptr, nullptr);
                } else {
                    k_qsa_gqa8_f16tc_iq<0><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, kv_pt_arg,
                        nullptr, nullptr, nullptr, nullptr,
                        tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0,
                        k_ptrs_arg, v_ptrs_arg, nullptr, nullptr);
                }
            } else if (kv_mode == 1) {
                if (use_qt4_pf) {
                    k_qsa_gqa8_f16tc_qt_iq<1, 4><<<dim3((B + 3) / 4, 2, 1), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, B, kv_pt_arg,
                        k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg);
                } else {
                    k_qsa_gqa8_f16tc_iq<1><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, kv_pt_arg,
                        nullptr, nullptr, nullptr, nullptr,
                        tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0,
                        k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg);
                }
            } else if (kv_mode == 2) {
                if (use_qt4_pf) {
                    k_qsa_gqa8_f16tc_qt_iq<2, 4><<<dim3((B + 3) / 4, 2, 1), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, B, kv_pt_arg,
                        k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg);
                } else {
                    k_qsa_gqa8_f16tc_iq<2><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, kv_pt_arg,
                        nullptr, nullptr, nullptr, nullptr,
                        tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0,
                        k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg);
                }
            } else {
                // GQA reads slot-local positions. Each FP4 token has two heads of 128 bytes and 8 scales each.
                const size_t slot_base = fp4_slot_prefill ? cur_kv_base : 0;
                const auto* k = static_cast<const uint8_t*>(d_k_cache[qi]) + slot_base * 256;
                const auto* v = static_cast<const uint8_t*>(d_v_cache[qi]) + slot_base * 256;
                const half* ks = d_k_scales[qi] + slot_base * 16;
                const half* vs = d_v_scales[qi] + slot_base * 16;
                if (use_qt4_pf) {
                    k_qsa_gqa8_f16tc_qt_iq<3, 4><<<dim3((B + 3) / 4, 2, 1), 128, 0, stream>>>(
                        d_q_rot, k, v, ks, vs,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, B, kv_pt_arg,
                        k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg);
                } else {
                    k_qsa_gqa8_f16tc_iq<3><<<dim3(B, 2, n_splits), 128, 0, stream>>>(
                        d_q_rot, k, v, ks, vs, topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits, kv_pt_arg,
                        nullptr, nullptr, nullptr, nullptr,
                        tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0,
                        k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg);
                }
            }
        } else if (use_ms_verify_qt) {
            if (mixed_l0_k) {
                auto launch_mixed_ms_qt = [&](auto v_tag) {
                    constexpr int VM = decltype(v_tag)::value;
                    k_qsa_splitkv_gqa8_qt_iq<0, 4, VM><<<dim3(ms_qt_grid_x, 2, n_splits), 256, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, d_v_scales[qi],
                        d_part_O, d_part_m, d_part_l, batch_verify_vt, ms_qt_tiles_per_slot, n_splits,
                        d_batch_pos, d_batch_kv_base, kv_pt_arg, kv_pt_stride, kv_pt_slots,
                        k_ptrs_arg, v_ptrs_arg, nullptr, vs_ptrs_arg,
                        tree_on ? d_tree_anc_mask : nullptr, tree_on ? d_tree_slot_base_pos : nullptr, tree_on ? batch_verify_vt : 0);
                };
                if (v_kv_mode == 1)      launch_mixed_ms_qt(std::integral_constant<int, 1>{});
                else if (v_kv_mode == 2) launch_mixed_ms_qt(std::integral_constant<int, 2>{});
                else                     launch_mixed_ms_qt(std::integral_constant<int, 3>{});
            } else if (kv_mode == 0) {
                k_qsa_splitkv_gqa8_qt_iq<0, 4><<<dim3(ms_qt_grid_x, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr,
                    d_part_O, d_part_m, d_part_l, batch_verify_vt, ms_qt_tiles_per_slot, n_splits,
                    d_batch_pos, d_batch_kv_base, kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    k_ptrs_arg, v_ptrs_arg, nullptr, nullptr,
                    tree_on ? d_tree_anc_mask : nullptr, tree_on ? d_tree_slot_base_pos : nullptr, tree_on ? batch_verify_vt : 0);
            } else if (kv_mode == 1) {
                k_qsa_splitkv_gqa8_qt_iq<1, 4><<<dim3(ms_qt_grid_x, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                    d_part_O, d_part_m, d_part_l, batch_verify_vt, ms_qt_tiles_per_slot, n_splits,
                    d_batch_pos, d_batch_kv_base, kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg,
                    tree_on ? d_tree_anc_mask : nullptr, tree_on ? d_tree_slot_base_pos : nullptr, tree_on ? batch_verify_vt : 0);
            } else if (kv_mode == 2) {
                k_qsa_splitkv_gqa8_qt_iq<2, 4><<<dim3(ms_qt_grid_x, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                    d_part_O, d_part_m, d_part_l, batch_verify_vt, ms_qt_tiles_per_slot, n_splits,
                    d_batch_pos, d_batch_kv_base, kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg,
                    tree_on ? d_tree_anc_mask : nullptr, tree_on ? d_tree_slot_base_pos : nullptr, tree_on ? batch_verify_vt : 0);
            } else {
                k_qsa_splitkv_gqa8_qt_iq<3, 4><<<dim3(ms_qt_grid_x, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi],
                    d_part_O, d_part_m, d_part_l, batch_verify_vt, ms_qt_tiles_per_slot, n_splits,
                    d_batch_pos, d_batch_kv_base, kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg,
                    tree_on ? d_tree_anc_mask : nullptr, tree_on ? d_tree_slot_base_pos : nullptr, tree_on ? batch_verify_vt : 0);
            }
        } else {
            if (mixed_l0_k) {
                auto launch_mixed_gqa = [&](auto v_tag) {
                    constexpr int VM = decltype(v_tag)::value;
                    k_qsa_splitkv_gqa8_iq<0, VM><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                        d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, d_v_scales[qi], topk_arg,
                        d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                        is_multi_slot ? d_batch_pos : nullptr,
                        is_multi_slot ? d_batch_kv_base : nullptr,
                        is_multi_slot ? 0 : cur_kv_base,
                        kv_pt_arg, kv_pt_stride, kv_pt_slots,
                        nullptr, nullptr, nullptr, nullptr,
                        k_ptrs_arg, v_ptrs_arg, nullptr, vs_ptrs_arg,
                        tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
                };
                if (v_kv_mode == 1)      launch_mixed_gqa(std::integral_constant<int, 1>{});
                else if (v_kv_mode == 2) launch_mixed_gqa(std::integral_constant<int, 2>{});
                else if (v_kv_mode == 4) launch_mixed_gqa(std::integral_constant<int, 4>{});
                else if (v_kv_mode == 5) launch_mixed_gqa(std::integral_constant<int, 5>{});
                else                     launch_mixed_gqa(std::integral_constant<int, 3>{});
            } else if (kv_mode == 0) {
                k_qsa_splitkv_gqa8_iq<0><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], nullptr, nullptr, topk_arg,
                    d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                    is_multi_slot ? d_batch_pos : nullptr,
                    is_multi_slot ? d_batch_kv_base : nullptr,
                    is_multi_slot ? 0 : cur_kv_base,
                    kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    nullptr, nullptr, nullptr, nullptr,
                    k_ptrs_arg, v_ptrs_arg, nullptr, nullptr,
                    tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
            } else if (kv_mode == 1) {
                k_qsa_splitkv_gqa8_iq<1><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                    d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                    is_multi_slot ? d_batch_pos : nullptr,
                    is_multi_slot ? d_batch_kv_base : nullptr,
                    is_multi_slot ? 0 : cur_kv_base,
                    kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    nullptr, nullptr, nullptr, nullptr,
                    k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg,
                    tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
            } else if (kv_mode == 2) {
                k_qsa_splitkv_gqa8_iq<2><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                    d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                    is_multi_slot ? d_batch_pos : nullptr,
                    is_multi_slot ? d_batch_kv_base : nullptr,
                    is_multi_slot ? 0 : cur_kv_base,
                    kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    nullptr, nullptr, nullptr, nullptr,
                    k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg,
                    tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
            } else if (kv_mode == 4) {
                k_qsa_splitkv_gqa8_iq<4><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                    d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                    is_multi_slot ? d_batch_pos : nullptr,
                    is_multi_slot ? d_batch_kv_base : nullptr,
                    is_multi_slot ? 0 : cur_kv_base,
                    kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    nullptr, nullptr, nullptr, nullptr,
                    k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg,
                    tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
            } else if (kv_mode == 5) {
                k_qsa_splitkv_gqa8_iq<5><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                    d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                    is_multi_slot ? d_batch_pos : nullptr,
                    is_multi_slot ? d_batch_kv_base : nullptr,
                    is_multi_slot ? 0 : cur_kv_base,
                    kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    nullptr, nullptr, nullptr, nullptr,
                    k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg,
                    tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
            } else {
                k_qsa_splitkv_gqa8_iq<3><<<dim3(B, 2, n_splits), 256, 0, stream>>>(
                    d_q_rot, d_k_cache[qi], d_v_cache[qi], d_k_scales[qi], d_v_scales[qi], topk_arg,
                    d_part_O, d_part_m, d_part_l, pos_ptr, pos_imm, n_splits,
                    is_multi_slot ? d_batch_pos : nullptr,
                    is_multi_slot ? d_batch_kv_base : nullptr,
                    is_multi_slot ? 0 : cur_kv_base,
                    kv_pt_arg, kv_pt_stride, kv_pt_slots,
                    nullptr, nullptr, nullptr, nullptr,
                    k_ptrs_arg, v_ptrs_arg, ks_ptrs_arg, vs_ptrs_arg,
                    tree_on ? d_tree_anc_mask : nullptr, -1, tree_on ? B : 0);
            }
        }
        k_qsa_splitkv_stage2_gate_q8<<<dim3(B, 16), 256, 0, stream>>>(
            d_part_O, d_part_m, d_part_l, d_q_gate, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, n_splits, kv_mode);
        matmul_iq(lw.attn_o, d_attn_out, need_dense_q8 ? d_q8_4096 : nullptr, d_block_out, B, false, false, exact_path);
        if (do_prof && profile_layers >= 2) { CUDA_CHECK(cudaStreamSynchronize(stream)); prof_qsa_attn_ms += (now_sec() - tqsa_mid) * 1e3; }
        if (qsa_prof.enabled()) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (indexer_stream != nullptr) CUDA_CHECK(cudaStreamSynchronize(indexer_stream));
            QsaProfileReport qsa_report = qsa_prof.collect(qsa_prof_seq);
            if (qsa_report.status == QSA_PROFILE_OK) {
                fprintf(stderr, "[QSA-PHASE layer=%d seq=%d B=%d samples=%d]", l, qsa_prof_seq, B, qsa_report.n_samples);
                for (int p = 0; p < QSA_PHASE_COUNT; ++p) {
                    fprintf(stderr, " %s=%.3fms(%d)", qsa_phase_name(p),
                            qsa_report.totals[p].total_ms, qsa_report.totals[p].count);
                }
                fprintf(stderr, "\n");
            } else {
                fprintf(stderr, "[QSA-PHASE layer=%d seq=%d B=%d] REJECT status=%s phase=%s\n",
                        l, qsa_prof_seq, B, qsa_profile_status_name(qsa_report.status),
                        qsa_report.phase != nullptr ? qsa_report.phase : "-");
            }
            fflush(stderr);
        }
    }

    // Attn HC Combine + Next FFN HC Norm + Inline Q8_1
    if (gpu_sm_major >= 12 && B >= 64 && !need_dense_q8) {
        k_hc_combine_norm_bf16_pf<<<B, 256, 0, stream>>>(
            d_hyper, d_block_out, d_inj_w, lw.mhc_norm, d_normed);
    } else {
        k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
            d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
            nullptr, 0.0f, lw.mhc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
    }

    // FFN Hyper-Connection Input Mix (emit d_q8_2048 only when needed; skip on B>64 LAMQ prefill!)
    run_layer_hc_down_inj(lw.mhc_down_inj, B, exact_path, need_dense_q8);
    if (gpu_sm_major >= 12 && B >= 512 && !need_dense_q8 && lw.mhc_up.is_s8tc && lw.mhc_up.N == HC_DIM && lw.mhc_up.K == 256) {
        int n_tiles = (lw.mhc_up.N + 15) >> 4;
        int total_w = n_tiles * (lw.mhc_up.K >> 5);
        #define CALL_DQ_HC(GT) k_dequant_s8tc_to_bf16<GT><<<(total_w + 3) / 4, 128, 0, stream>>>(lw.mhc_up.ptr, d_pf_W_bf16, lw.mhc_up.N, lw.mhc_up.K, lw.mhc_up.N)
        DISPATCH_S8TC_TYPE(lw.mhc_up.gtype, CALL_DQ_HC);
        #undef CALL_DQ_HC
        k_hc_up_mix_finalize_bf16tc_pf<<<dim3((B + 63) / 64, 64), 128, 0, stream>>>(
            d_hc_down, d_pf_W_bf16, d_normed, d_mixed, !use_lamq ? d_q8_2048 : nullptr, B);
    } else {
        matmul_iq(lw.mhc_up, d_hc_down, need_dense_q8 ? d_q8_256 : nullptr, d_hc_up, B, false, false, exact_path);
        k_hc_mix_finalize_q8<<<B, 256, 0, stream>>>(d_normed, d_hc_up, d_mixed, (need_dense_q8 || !use_lamq) ? d_q8_2048 : nullptr);
    }
    if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_attn_ms += (t - pt0) * 1e3; pt0 = t; }

    // MoE Router BEFORE Shared Expert so cold D2H overlaps Shared Expert
    matmul_iq(lw.moe_router, d_mixed, d_q8_2048, d_router_logits, B, true, false, exact_path);
    k_router_topk8_1bar_iq<<<B, 256, 0, stream>>>(d_router_logits, d_topk_ids, d_topk_w);
    if (d_exp_hist != nullptr && !is_verify) {
        launch_acc_exp_hist(l, B);
    }
    if (do_cpu_cold) {
        if (mirror_on_main_stream) {
            k_mirror_cold_d2h<<<B, 256, 0, stream>>>(d_q8_2048, d_topk_ids, d_topk_w, d_cold_x_q8, d_cold_topk_ids, d_cold_topk_w);
            // LAMQ runs 100% on GPU (VRAM + Stage + DDR5 UVA + GPU-mapped NVMe cache)
        } else {
            CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
            CUDA_CHECK(cudaStreamWaitEvent(exp_copy_stream, ev_stage_done, 0));
            if (use_lamq) {
                // Wave 10: LAMQ only needs topk_ids on host for Tier-4 NVMe prefetch — avoid OOB mirror into 16-tok h_cold_x_q8/w & save 92 MiB/chunk D2H!
                CUDA_CHECK(cudaMemcpyAsync(h_cold_topk_ids, d_topk_ids, (size_t)B * 8 * sizeof(int), cudaMemcpyDeviceToHost, exp_copy_stream));
            } else {
                k_mirror_cold_d2h<<<B, 256, 0, exp_copy_stream>>>(d_q8_2048, d_topk_ids, d_topk_w, d_cold_x_q8, d_cold_topk_ids, d_cold_topk_w);
            }
        }
    }
    if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_router_ms += (t - pt0) * 1e3; pt0 = t; }
}

inline void Qwen4IQEngine::run_layer_shared_expert_canonical(
    int l, int B, bool exact_path, bool need_dense_q8, bool include_lamq_pre) {
    const auto& lw = layers[l];
    // Shared Expert (Q8_0) + Shared Gate (F32)
    k_sh_gate_dot_f32<<<B, 256, 0, stream>>>(lw.moe_sh_gate, d_mixed, d_sh_gate_f32);
    if (exact_path && lw.moe_sh_g.is_s8tc && lw.moe_sh_u.is_s8tc
        && lw.moe_sh_g.gtype == lw.moe_sh_u.gtype && lw.moe_sh_g.N == lw.moe_sh_u.N && lw.moe_sh_g.K == lw.moe_sh_u.K) {
        int dual_g = 2 * ((lw.moe_sh_g.N + 15) >> 4);
        if (B == 1) {
            #define CALL_SH_DUAL_B1(GT) k_s8tc_packed_dual_16r_sk4_b1<GT><<<dual_g, 128, 0, stream>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K)
            DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL_B1);
            #undef CALL_SH_DUAL_B1
        } else {
            auto launch_sh_dual = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gy = (B + BT * 8 - 1) / (BT * 8);
                #define CALL_SH_DUAL(GT) k_s8tc_packed_dual_16r_sk4<GT, BT><<<dim3(dual_g, gy), 128, 0, stream>>>(lw.moe_sh_g.ptr, lw.moe_sh_u.ptr, d_q8_2048, d_sh_g, d_sh_u, lw.moe_sh_g.N, lw.moe_sh_g.K, B)
                DISPATCH_S8TC_TYPE(lw.moe_sh_g.gtype, CALL_SH_DUAL);
                #undef CALL_SH_DUAL
            };
            if      (B <= 8)  launch_sh_dual(std::integral_constant<int, 1>{});
            else if (B <= 16) launch_sh_dual(std::integral_constant<int, 2>{});
            else              launch_sh_dual(std::integral_constant<int, 4>{});
        }
    } else {
        matmul_iq(lw.moe_sh_g, d_mixed, d_q8_2048, d_sh_g, B, false, false, exact_path);
        matmul_iq(lw.moe_sh_u, d_mixed, d_q8_2048, d_sh_u, B, false, false, exact_path, true);
    }
    k_swiglu_512_to_q8<<<dim3(B, 16), 32, 0, stream>>>(d_sh_g, d_sh_u, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr);
    matmul_iq(lw.moe_sh_d, d_sh_act, need_dense_q8 ? d_q8_512 : nullptr, d_sh_out, B, false, false, exact_path);
    shexp_lora.apply_act_bf16_to_bf16(l, d_sh_act, d_sh_out, B, stream);

    if (include_lamq_pre && use_lamq && B <= LAMQ_CHUNK_B) {
        k_lamq_rht_in_2048_rev<<<B, 256, 0, stream>>>(
            d_mixed, d_lamq_gu_s_in + (size_t)l * HIDDEN_SIZE, d_lamq_xr_gu, B);
        if (B > 1) {
            k_lamq_group_slots<<<1, 256, 0, stream>>>(
                d_topk_ids, B * 8, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups);
        }
    }
}

inline void Qwen4IQEngine::run_layer_routed_moe_canonical(
    int l, int B, bool exact_path, bool need_dense_q8,
    bool do_cpu_cold, bool stage_this_layer, bool& stage_busy, bool lamq_pre_done,
    const uint8_t** override_ptrs) {
    const auto& lw = layers[l];
    // MoE Routed Experts (GPU Hot + concurrent 8-core AVX2 CPU Cold)
    const uint8_t** dec_ptrs = do_cpu_cold ? lw.d_exp_ptrs_gpu_only : lw.d_exp_ptrs;
    if (use_lamq) {
        const uint8_t** active_ptrs = override_ptrs ? override_ptrs : dec_ptrs;
        if (stage_this_layer) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
            active_ptrs = lw.d_exp_ptrs_staged;
        }
        for (int t0 = 0; t0 < B; t0 += LAMQ_CHUNK_B) {
            int cb = std::min(LAMQ_CHUNK_B, B - t0);
            // When override_ptrs is set (Pass 2 NVMe-miss overlap), place gu_y in the unused upper tail
            // of d_moe_part8 so it never aliases Pass 1's hit outputs in d_moe_part8[0..cb*8*2048)!
            float* gu_y_buf = (override_ptrs != nullptr) ? (d_moe_part8 + (size_t)cb * 8 * HIDDEN_SIZE) : d_lamq_gu_y;
            if (!(lamq_pre_done && t0 == 0 && B <= LAMQ_CHUNK_B)) {
                k_lamq_rht_in_2048_rev<<<cb, 256, 0, stream>>>(
                    d_mixed + (size_t)t0 * HIDDEN_SIZE,
                    d_lamq_gu_s_in + (size_t)l * HIDDEN_SIZE,
                    d_lamq_xr_gu, cb);
            }
            const bool do_uva_pf = use_uva_prefetch && lw.d_uva_mask != nullptr && !stage_this_layer && override_ptrs == nullptr;
            // On Blackwell (sm_120a/sm_121a), 64 rows/block (8 rows/warp) halves shared-LUT/x reloads like lamq14_sm120
            const int dn_grid_x = (gpu_sm_major >= 12) ? (2048 / 64) : (2048 / 32);
            if (cb == 1) {
                if (do_uva_pf) {
                    CUDA_CHECK(cudaEventRecord(ev_uva_pf, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(uva_pf_stream, ev_uva_pf, 0));
                    k_moe_lamq_prefetch_uva_l2<<<8, 256, 0, uva_pf_stream>>>(
                        d_topk_ids + t0 * 8, nullptr, active_ptrs, lw.d_uva_mask);
                    CUDA_CHECK(cudaEventRecord(ev_uva_pf_done, uva_pf_stream));
                }
                k_moe_gu_lamq_sm86<<<dim3(1024 / 32, 8), 256, 0, stream>>>(
                    d_lamq_xr_gu, d_topk_ids + t0 * 8, active_ptrs,
                    d_lamq_lut3, d_lamq_lut4, gu_y_buf, 1);
                k_moe_lamq_mid_rht<<<8, 256, 0, stream>>>(
                    gu_y_buf, d_topk_ids + t0 * 8, active_ptrs,
                    d_lamq_xr_dn, 1);
                k_moe_dn_lamq_sm86<<<dim3(dn_grid_x, 8), 256, 0, stream>>>(
                    d_lamq_xr_dn, d_topk_ids + t0 * 8, active_ptrs,
                    d_lamq_lut3, d_lamq_lut4, d_lamq_dn_y, 1);
                if (do_uva_pf) CUDA_CHECK(cudaStreamWaitEvent(stream, ev_uva_pf_done, 0));
            } else {
                const int max_g = (cb <= 128) ? std::min(256, cb * 8) : std::min(512, 256 + (cb * 8) / 128);
                if (!(lamq_pre_done && t0 == 0 && B <= LAMQ_CHUNK_B)) {
                    k_lamq_group_slots<<<1, 256, 0, stream>>>(
                        d_topk_ids + t0 * 8, cb * 8,
                        d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups);
                }
                if (do_uva_pf) {
                    CUDA_CHECK(cudaEventRecord(ev_uva_pf, stream));
                    CUDA_CHECK(cudaStreamWaitEvent(uva_pf_stream, ev_uva_pf, 0));
                    k_moe_lamq_prefetch_uva_l2<<<max_g, 256, 0, uva_pf_stream>>>(
                        d_lamq_grp_eids, d_lamq_num_groups, active_ptrs, lw.d_uva_mask);
                    CUDA_CHECK(cudaEventRecord(ev_uva_pf_done, uva_pf_stream));
                }
                if (cb > 64) {
                    k_moe_lamq_tf32_coal_sm86<1024, 2048, true, 16><<<dim3(1024 / 64, max_g), 128, 0, stream>>>(
                        d_lamq_xr_gu, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                        active_ptrs, d_lamq_lut3, d_lamq_lut4, gu_y_buf);
                    k_moe_lamq_mid_rht<<<cb * 8, 256, 0, stream>>>(
                        gu_y_buf, d_topk_ids + t0 * 8, active_ptrs,
                        d_lamq_xr_dn, cb);
                    k_moe_lamq_tf32_coal_sm86<2048, 512, false, 16><<<dim3(2048 / 64, max_g), 128, 0, stream>>>(
                        d_lamq_xr_dn, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                        active_ptrs, d_lamq_lut3, d_lamq_lut4, d_lamq_dn_y);
                } else if (cb >= 16) {
                    k_moe_lamq_tf32_coal_sm86<1024, 2048, true, 8><<<dim3(1024 / 64, max_g), 128, 0, stream>>>(
                        d_lamq_xr_gu, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                        active_ptrs, d_lamq_lut3, d_lamq_lut4, gu_y_buf);
                    k_moe_lamq_mid_rht<<<cb * 8, 256, 0, stream>>>(
                        gu_y_buf, d_topk_ids + t0 * 8, active_ptrs,
                        d_lamq_xr_dn, cb);
                    k_moe_lamq_tf32_coal_sm86<2048, 512, false, 8><<<dim3(2048 / 64, max_g), 128, 0, stream>>>(
                        d_lamq_xr_dn, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                        active_ptrs, d_lamq_lut3, d_lamq_lut4, d_lamq_dn_y);
                } else {
                    k_moe_gu_lamq_grouped_sm86<<<dim3(1024 / 32, max_g), 256, 0, stream>>>(
                        d_lamq_xr_gu, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                        active_ptrs, d_lamq_lut3, d_lamq_lut4, gu_y_buf);
                    k_moe_lamq_mid_rht<<<cb * 8, 256, 0, stream>>>(
                        gu_y_buf, d_topk_ids + t0 * 8, active_ptrs,
                        d_lamq_xr_dn, cb);
                    k_moe_dn_lamq_grouped_sm86<<<dim3(dn_grid_x, max_g), 256, 0, stream>>>(
                        d_lamq_xr_dn, d_lamq_grp_eids, d_lamq_grp_counts, d_lamq_grp_slots, d_lamq_num_groups,
                        active_ptrs, d_lamq_lut3, d_lamq_lut4, d_lamq_dn_y);
                }
                if (do_uva_pf) CUDA_CHECK(cudaStreamWaitEvent(stream, ev_uva_pf_done, 0));
            }
            k_moe_lamq_dn_out_rht<<<cb * 8, 256, 0, stream>>>(
                d_lamq_dn_y, d_topk_ids + t0 * 8, d_topk_w + t0 * 8, active_ptrs,
                d_moe_part8 + (size_t)t0 * 8 * HIDDEN_SIZE, cb);
        }
        if (stage_this_layer) {
            CUDA_CHECK(cudaEventRecord(ev_moe_done, stream));
            stage_busy = true;
        }
    } else if (B == 1) {
        const bool do_iq_uva_pf = use_uva_prefetch && lw.d_uva_mask != nullptr && (!do_cpu_cold || gpu_cold_pct > 0);
        if (do_iq_uva_pf) {
            CUDA_CHECK(cudaEventRecord(ev_uva_pf, stream));
            CUDA_CHECK(cudaStreamWaitEvent(uva_pf_stream, ev_uva_pf, 0));
            k_moe_iq_prefetch_uva_l2<<<8, 256, 0, uva_pf_stream>>>(
                d_topk_ids, nullptr, dec_ptrs, lw.d_uva_mask, lw.dn_off, (size_t)HIDDEN_SIZE * lw.dn_row_bytes);
            CUDA_CHECK(cudaEventRecord(ev_uva_pf_done, uva_pf_stream));
        }
        if (!lw.moe_gu.is_split()) {
            #define CALL_MOE_GU_T1(GT) k_moe_gu_silu_q8_t1<GT><<<dim3(8, 16), 256, 0, stream>>>(dec_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
            DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_T1);
            #undef CALL_MOE_GU_T1
        } else {
            #define CALL_MOE_GU_T1_SPLIT(GT, UT) k_moe_gu_silu_q8_t1_split<GT, UT><<<dim3(8, 16), 256, 0, stream>>>(dec_ptrs, d_topk_ids, d_q8_2048, d_moe_inter_q8, lw.moe_gu.gate_row_bytes, lw.moe_gu.up_row_bytes, lw.moe_gu.up_off)
            DISPATCH_SPLIT_GU_TYPE(lw.moe_gu.gate_type, lw.moe_gu.up_type, CALL_MOE_GU_T1_SPLIT);
            #undef CALL_MOE_GU_T1_SPLIT
        }
        #define CALL_MOE_DN_T1(GT) k_moe_down_t1<GT><<<dim3(8, 256), 128, 0, stream>>>(dec_ptrs, d_topk_ids, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
        DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_T1);
        #undef CALL_MOE_DN_T1
        if (do_iq_uva_pf) CUDA_CHECK(cudaStreamWaitEvent(stream, ev_uva_pf_done, 0));
    } else {
        // Gate verify s8tc worklist path to high token/expert density (default B>=192 => avg >=6 tok/expert across 256 experts);
        // smaller verify batches (e.g. c8/c10/c16, M=32..128) stay on CHUNK=32 grouped_sm121 kernels.
        // ZAKO_VERIFY_S8TC_MIN_B overrides threshold (<=0 disables verify s8tc).
        static const int verify_s8tc_min_b = []() {
            const char* env = std::getenv("ZAKO_VERIFY_S8TC_MIN_B");
            return (env && env[0]) ? std::atoi(env) : 192;
        }();
        const bool gu_s8tc_ok = gtype_supports_moe_s8tc(lw.moe_gu.gate_type) && gtype_supports_moe_s8tc(lw.moe_gu.up_type);
        const bool verify_s8tc_ok = (exact_path && verify_s8tc_min_b > 0 && B >= verify_s8tc_min_b && !do_cpu_cold &&
            (gu_s8tc_ok || gtype_supports_moe_s8tc(lw.dn_type)));
        const bool use_wl = (!exact_path) || verify_s8tc_ok;
        k_moe_group_tokens_wl<<<1, 256, 0, stream>>>(
            d_topk_ids, B, d_exp_cnt, d_exp_off, d_act_exp, d_n_act, d_sorted_tok, d_sorted_slot,
            use_wl ? d_tile_exp : nullptr, use_wl ? d_tile_start : nullptr,
            use_wl ? d_tile_cnt : nullptr, use_wl ? d_n_tiles : nullptr);
        int max_exp_grid = std::min(256, B * 8);
        if (exact_path) {
            const uint8_t** exact_ptrs = dec_ptrs;
            if (stage_this_layer) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
                exact_ptrs = lw.d_exp_ptrs_staged;
            }
            const int wl_grid = std::min(max_moe_tiles, 256 + (B * 8 + 63) / 64);
            if (verify_s8tc_ok && gu_s8tc_ok) {
                if (!lw.moe_gu.is_split()) {
                    #define CALL_MOE_GU_VWL(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(exact_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_VWL);
                    #undef CALL_MOE_GU_VWL
                } else {
                    #define CALL_MOE_GU_VWL_SPLIT(GT, UT) k_moe_gu_silu_s8tc_pf_wl_split<GT, UT><<<dim3(wl_grid, 16), 256, 0, stream>>>(exact_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.moe_gu.gate_row_bytes, lw.moe_gu.up_row_bytes, lw.moe_gu.up_off)
                    DISPATCH_SPLIT_GU_TYPE(lw.moe_gu.gate_type, lw.moe_gu.up_type, CALL_MOE_GU_VWL_SPLIT);
                    #undef CALL_MOE_GU_VWL_SPLIT
                }
            } else if (B <= 4) {
                if (!lw.moe_gu.is_split()) {
                    #define CALL_MOE_GU_GRP(GT) k_moe_gu_silu_q8_grouped_v2<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(exact_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_GRP);
                    #undef CALL_MOE_GU_GRP
                } else {
                    #define CALL_MOE_GU_GRP_SPLIT(GT, UT) k_moe_gu_silu_q8_grouped_v2_split<GT, UT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(exact_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.moe_gu.gate_row_bytes, lw.moe_gu.up_row_bytes, lw.moe_gu.up_off)
                    DISPATCH_SPLIT_GU_TYPE(lw.moe_gu.gate_type, lw.moe_gu.up_type, CALL_MOE_GU_GRP_SPLIT);
                    #undef CALL_MOE_GU_GRP_SPLIT
                }
            } else {
                if (!lw.moe_gu.is_split()) {
                    #define CALL_MOE_GU_SM121(GT) k_moe_gu_silu_q8_grouped_sm121<GT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(exact_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_SM121);
                    #undef CALL_MOE_GU_SM121
                } else {
                    #define CALL_MOE_GU_SM121_SPLIT(GT, UT) k_moe_gu_silu_q8_grouped_sm121_split<GT, UT><<<dim3(max_exp_grid, 16), 256, 0, stream>>>(exact_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.moe_gu.gate_row_bytes, lw.moe_gu.up_row_bytes, lw.moe_gu.up_off)
                    DISPATCH_SPLIT_GU_TYPE(lw.moe_gu.gate_type, lw.moe_gu.up_type, CALL_MOE_GU_SM121_SPLIT);
                    #undef CALL_MOE_GU_SM121_SPLIT
                }
            }
            if (verify_s8tc_ok && gtype_supports_moe_s8tc(lw.dn_type)) {
                #define CALL_MOE_DN_VWL(GT) k_moe_down_s8tc_pf_wl<GT, false><<<dim3(wl_grid, 64), 256, 0, stream>>>(exact_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_VWL);
                #undef CALL_MOE_DN_VWL
            } else {
                #define CALL_MOE_DN_GRP(GT) do { \
                    constexpr int RPHW = 2; \
                    k_moe_down_grouped_sm121<GT, RPHW><<<dim3(max_exp_grid, HIDDEN_SIZE / (8 * RPHW)), 128, 0, stream>>>(exact_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off); \
                } while (0)
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_GRP);
                #undef CALL_MOE_DN_GRP
            }
            if (stage_this_layer) {
                CUDA_CHECK(cudaEventRecord(ev_moe_done, stream));
                stage_busy = true;
            }
        } else {
            const uint8_t** pf_ptrs = lw.d_exp_ptrs;
            if (stage_this_layer) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, ev_stage_done, 0));
                pf_ptrs = lw.d_exp_ptrs_staged;
            }
            int wl_grid = std::min(max_moe_tiles, 256 + (B * 8 + 63) / 64);
            const bool use_nvfp4_here = (use_nvfp4_moe && gpu_sm_major >= 12 && !use_lamq && !do_cpu_cold && B >= 16);
            if (gu_s8tc_ok) {
                if (use_nvfp4_here && !lw.moe_gu.is_split()) {
                    #define CALL_MOE_GU_NVFP4(GT) k_moe_gu_silu_nvfp4_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(pf_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_NVFP4);
                    #undef CALL_MOE_GU_NVFP4
                } else if (!lw.moe_gu.is_split()) {
                    #define CALL_MOE_GU_WL(GT) k_moe_gu_silu_s8tc_pf_wl<GT><<<dim3(wl_grid, 16), 256, 0, stream>>>(pf_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_MOE_S8TC_TYPE(lw.gu_type, CALL_MOE_GU_WL);
                    #undef CALL_MOE_GU_WL
                } else {
                    #define CALL_MOE_GU_WL_SPLIT(GT, UT) k_moe_gu_silu_s8tc_pf_wl_split<GT, UT><<<dim3(wl_grid, 16), 256, 0, stream>>>(pf_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.moe_gu.gate_row_bytes, lw.moe_gu.up_row_bytes, lw.moe_gu.up_off)
                    DISPATCH_SPLIT_GU_TYPE(lw.moe_gu.gate_type, lw.moe_gu.up_type, CALL_MOE_GU_WL_SPLIT);
                    #undef CALL_MOE_GU_WL_SPLIT
                }
            } else {
                if (!lw.moe_gu.is_split()) {
                    #define CALL_MOE_GU_PF(GT) k_moe_gu_silu_q8_pf<GT><<<dim3(256, 16), 256, 0, stream>>>(pf_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.gu_row_bytes, lw.up_off)
                    DISPATCH_GGML_TYPE(lw.gu_type, CALL_MOE_GU_PF);
                    #undef CALL_MOE_GU_PF
                } else {
                    #define CALL_MOE_GU_PF_SPLIT(GT, UT) k_moe_gu_silu_q8_pf_split<GT, UT><<<dim3(256, 16), 256, 0, stream>>>(pf_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_q8_2048, d_moe_inter_q8, lw.moe_gu.gate_row_bytes, lw.moe_gu.up_row_bytes, lw.moe_gu.up_off)
                    DISPATCH_SPLIT_GU_TYPE(lw.moe_gu.gate_type, lw.moe_gu.up_type, CALL_MOE_GU_PF_SPLIT);
                    #undef CALL_MOE_GU_PF_SPLIT
                }
            }
            if (gtype_supports_moe_s8tc(lw.dn_type)) {
                if (use_nvfp4_here) {
                    #define CALL_MOE_DN_NVFP4(GT) k_moe_down_nvfp4_pf_wl<GT, true><<<dim3(wl_grid, 64), 256, 0, stream>>>(pf_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                    DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_NVFP4);
                    #undef CALL_MOE_DN_NVFP4
                } else {
                    #define CALL_MOE_DN_WL(GT) k_moe_down_s8tc_pf_wl<GT, true><<<dim3(wl_grid, 64), 256, 0, stream>>>(pf_ptrs, d_tile_exp, d_tile_start, d_tile_cnt, d_n_tiles, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                    DISPATCH_MOE_S8TC_TYPE(lw.dn_type, CALL_MOE_DN_WL);
                    #undef CALL_MOE_DN_WL
                }
            } else {
                #define CALL_MOE_DN_PF(GT) k_moe_down_grouped<GT><<<dim3(256, 256), 128, 0, stream>>>(pf_ptrs, d_act_exp, d_n_act, d_exp_off, d_sorted_tok, d_sorted_slot, d_topk_w, d_moe_inter_q8, d_moe_part8, lw.dn_row_bytes, lw.dn_off)
                DISPATCH_GGML_TYPE(lw.dn_type, CALL_MOE_DN_PF);
                #undef CALL_MOE_DN_PF
            }
            if (stage_this_layer) {
                CUDA_CHECK(cudaEventRecord(ev_moe_done, stream));
                stage_busy = true;
            }
        }
    }
}

inline void Qwen4IQEngine::run_layer_moe_canonical(
    int l, int B, bool exact_path, bool need_dense_q8,
    bool do_cpu_cold, bool stage_this_layer, bool& stage_busy) {
    run_layer_shared_expert_canonical(l, B, exact_path, need_dense_q8);
    run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, do_cpu_cold, stage_this_layer, stage_busy, use_lamq && B <= LAMQ_CHUNK_B);
}

inline void Qwen4IQEngine::ensure_batch_layer_graphs(int B) {
    if (B < 1 || B > MAX_MB_B) return;
    if (g_mb_cached[B]) {
        auto it = std::find(g_mb_lru.begin(), g_mb_lru.end(), B);
        if (it != g_mb_lru.end()) {
            g_mb_lru.erase(it);
            g_mb_lru.push_back(B);
        }
        return;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    while ((int)g_mb_lru.size() >= mb_graph_cache_max) {
        int ev = g_mb_lru.front();
        g_mb_lru.erase(g_mb_lru.begin());
        for (int l = 0; l < NUM_LAYERS; ++l) {
            if (g_mb_pre_cache[ev][l]) { cudaGraphExecDestroy(g_mb_pre_cache[ev][l]); g_mb_pre_cache[ev][l] = nullptr; }
            if (g_mb_moe_cache[ev][l]) { cudaGraphExecDestroy(g_mb_moe_cache[ev][l]); g_mb_moe_cache[ev][l] = nullptr; }
        }
        g_mb_cached[ev] = false;
    }
    in_graph_capture = true;
    auto cap = [&](auto fn) -> cudaGraphExec_t {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ex = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        fn();
        CUDA_CHECK(cudaStreamEndCapture(stream, &gr));
        CUDA_CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphDestroy(gr));
        return ex;
    };
    for (int l = 0; l < NUM_LAYERS; ++l) {
        if (!layers[l].is_pure_q4k_moe()) continue;
        g_mb_pre_cache[B][l] = cap([&, l, B]() {
            double dummy_pt0 = 0.0;
            run_layer_pre_canonical(l, B, false, false, true, true, nullptr, 0, true, true, true, false, dummy_pt0);
        });
        g_mb_moe_cache[B][l] = cap([&, l, B]() {
            bool dummy_busy = false;
            run_layer_moe_canonical(l, B, true, true, true, false, dummy_busy);
        });
    }
    in_graph_capture = false;
    g_mb_cached[B] = true;
    g_mb_lru.push_back(B);
}

inline void Qwen4IQEngine::forward_target_body(int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm, bool run_lm_head, bool is_multi_slot, const __nv_bfloat16* precomp_embed, const __nv_bfloat16* precomp_ple, cudaEvent_t ev_h2d_done, int layer_begin, int layer_end, bool lm_topk32) {
    // Exact verify path (is_verify || B <= 64) guarantees 100% 0-DIFF across T=1, 8, 16, 32, 64, 128!
    // Prefill path (!is_verify && B > 64) uses 114-TFLOPS FP16-TC cuBLAS + Chunk-64 WY + 64-tok INT8-TC MoE!
    bool exact_path    = (is_verify || B <= 64);
    bool need_dense_q8 = exact_path;
    const bool tree_on = (tree_verify_active && is_verify);
    bool do_prof = ((profile_layers == 1 && !in_graph_capture && B <= 128) || (profile_layers >= 2 && !in_graph_capture));
    step_uniq_cold = 0; step_cold_bytes = 0; step_cold_assign = 0; step_tot_assign = 0;
    double pt_step0 = do_prof ? now_sec() : 0.0;
    double pt0 = pt_step0;

    if (!in_graph_capture && use_replayssm_gdn && max_slots > 1) {
        ensure_replayssm_ring();
    }

    // 1. Embed + widen to 4 streams [B, 8192]
    bool ple_staged_pre_l0 = false;
    std::future<void> ple_async_fut;
    if (layer_begin == 0) {
        if (embed_on_demand) {
            if (!in_graph_capture) {
                if (precomp_embed) {
                    CUDA_CHECK(cudaMemcpyAsync(d_hyper, precomp_embed, (size_t)B * HC_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                    if (!ple_on_demand && ev_h2d_done) CUDA_CHECK(cudaEventRecord(ev_h2d_done, stream));
                } else {
                    cpu_embed_widen_to_device(B);
                }
            }
        } else {
            k_embed_widen_iq<<<B, 256, 0, stream>>>(d_tok_ids, d_embed, d_hyper);
        }
        if (d_active_vis_emb != nullptr && cur_vis_map != nullptr && !in_graph_capture) {
            q4vis::k_q4vis_scatter_hyper<<<B, 256, 0, stream>>>(cur_vis_map, d_active_vis_emb, d_hyper);
        }
        // Wave 105: Stage PLE inputs before Layer 0 (zero Layer-0 drain!); on prefill (B>16) overlap NVMe PLE with Layer 0 GPU!
        // Wave 113: If precomp_ple is provided, skip staging + Layer-0 async completely (already precomputed in host RAM)!
        if (ple_on_demand && !in_graph_capture && !precomp_ple) {
            cpu_ple_stage_inputs(B, is_multi_slot, embed_on_demand && !precomp_embed);
            ple_staged_pre_l0 = true;
            if (B > 16) {
                ple_async_fut = std::async(std::launch::async, [this, B, is_multi_slot]() {
                    this->cpu_ple_compute_host(B, is_multi_slot);
                });
            }
        }
        // Initial grouped RMSNorm for Layer 0 attn HC
        k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, layers[0].ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);

        if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_embed_ms += (t - pt0) * 1e3; pt0 = t; }
    }


    bool do_stage_prefill = (!exact_path || (!use_lamq && B > 16 && exp_direct_fd >= 0)) && use_async_pf_stage && d_exp_stage != nullptr;
    if (do_stage_prefill && stage_cache_active) {
        evict_stage_decode_cache();
    }
    bool batch_lg_ready = (use_batch_graphs && is_multi_slot && !is_verify && max_slots > 1 && B >= 1 && B <= MAX_BATCH_SLOTS
                           && use_cpu_cold_moe && !in_graph_capture && !do_prof
                           && vram_experts < total_experts);
    if (batch_lg_ready) {
        ensure_batch_layer_graphs(B);
    }
    bool ple_computed_l0 = false;
    bool stage_busy = false;
    for (int l = layer_begin; l < layer_end; ++l) {
        const auto& lw = layers[l];
        bool stage_this_layer = (do_stage_prefill && (lw.cold_bytes > 0 || exp_direct_fd >= 0));
        if (stage_this_layer) {
            if (stage_busy) {
                CUDA_CHECK(cudaStreamWaitEvent(exp_copy_stream, ev_moe_done, 0));
                if (exp_direct_fd >= 0) CUDA_CHECK(cudaEventSynchronize(ev_moe_done));
            }
            if (lw.cold_bytes > 0)
                CUDA_CHECK(cudaMemcpyAsync(d_exp_stage, h_exp_uva + lw.cold_uva_off, lw.cold_bytes, cudaMemcpyHostToDevice, exp_copy_stream));
            if (exp_direct_fd < 0)
                CUDA_CHECK(cudaEventRecord(ev_stage_done, exp_copy_stream));
        }

        // Layer 1 PLE (BEFORE layer 1's attn_hyper_connection!)
        if (l == 1) {
            if (ple_on_demand) {
                if (!in_graph_capture) {
                    if (precomp_ple) {
                        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, precomp_ple, (size_t)B * PLE_IN_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
                        if (ev_h2d_done) CUDA_CHECK(cudaEventRecord(ev_h2d_done, stream));
                    } else {
                        if (ple_async_fut.valid()) {
                            ple_async_fut.get();
                        } else if (!ple_computed_l0) {
                            if (!ple_staged_pre_l0) cpu_ple_stage_inputs(B, is_multi_slot, false);
                            cpu_ple_compute_host(B, is_multi_slot);
                        }
                        cpu_ple_commit_h2d(B);
                    }
                }
            } else if (is_multi_slot && is_verify && batch_verify_vt > 1) {
                k_ple_iq4_nl_lookup_batch_verify<<<dim3(B, 16), 128, 0, stream>>>(
                    d_tok_ids, d_batch_slot_ids, d_ple_prev_all, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb, batch_verify_vt,
                    tree_on ? d_tree_parent : nullptr);
            } else if (is_multi_slot) {
                k_ple_iq4_nl_lookup_batch<<<dim3(B, 16), 128, 0, stream>>>(
                    d_tok_ids, d_batch_slots, d_ple_prev_all, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb);
            } else {
                k_ple_iq4_nl_lookup<<<dim3(B, 16), 128, 0, stream>>>(
                    d_tok_ids, d_ple_prev, d_ple_mult, d_ple_offs, d_ple_vsz, d_ple_tbl, d_ple_emb,
                    tree_on ? d_tree_parent : nullptr);
            }
            const block_q8_1* ple_q8_arg = nullptr;
            if (need_dense_q8 && d_q8_2048 != nullptr && (w_ple_key.is_s8tc || w_ple_val.is_s8tc)) {
                k_quantize_bf16_to_q8_1<<<dim3(B, PLE_IN_DIM / 128), 128, 0, stream>>>(d_ple_emb, d_q8_2048, PLE_IN_DIM);
                ple_q8_arg = d_q8_2048;
            }
            matmul_iq(w_ple_key, d_ple_emb, ple_q8_arg, d_ple_k, B, false, false, exact_path);
            matmul_iq(w_ple_val, d_ple_emb, ple_q8_arg, d_ple_v, B, false, false, exact_path, true);
            k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_k, w_ple_nk, d_ple_kn, nullptr);
            k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, w_ple_nq, d_ple_qn, nullptr);
            k_ple_gate_streams_iq<<<dim3(B, 4), 256, 0, stream>>>(d_ple_kn, d_ple_qn, d_ple_v, w_ple_nc, d_ple_gv, d_ple_gvn);
            if (is_multi_slot && is_verify && batch_verify_vt > 1) {
                k_ple_dilated_conv_add_batch_verify<<<dim3(32, B / batch_verify_vt), 256, 0, stream>>>(
                    d_hyper, d_ple_gv, d_ple_gvn, w_ple_conv, d_ple_conv_state_all, d_batch_slot_ids, batch_verify_vt,
                    tree_on ? d_tree_parent : nullptr, tree_on ? d_tree_depth : nullptr);
            } else if (is_multi_slot) {
                k_ple_dilated_conv_add_batch<<<dim3(32, B), 256, 0, stream>>>(
                    d_hyper, d_ple_gv, d_ple_gvn, w_ple_conv, d_ple_conv_state_all, d_batch_slots);
                k_ple_prev_commit_batch<<<1, 32, 0, stream>>>(d_ple_prev_all, d_batch_slots, d_tok_ids, B);
            } else {
                k_ple_dilated_conv_add_iq<<<32, 256, 0, stream>>>(
                    d_hyper, d_ple_gv, d_ple_gvn, w_ple_conv, d_ple_conv_state, B, is_verify ? 0 : B,
                    tree_on ? d_tree_parent : nullptr, tree_on ? d_tree_depth : nullptr, nullptr);
                if (!is_verify) {
                    k_ple_prev_commit_iq<<<1, 32, 0, stream>>>(d_ple_prev, d_tok_ids, B);
                }
            }
            // Re-norm hyper after PLE residual add before Layer 1 attn HC!
            k_grouped_rmsnorm_2048_iq<<<dim3(B, 4), 256, 0, stream>>>(d_hyper, lw.ahc_norm, d_normed, need_dense_q8 ? d_q8_8192 : nullptr);
            if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_ple_ms += (t - pt0) * 1e3; pt0 = t; }
        }

        int lg_mb = -1;
        if (B == 1 && !is_verify)      lg_mb = 0;
        else if (B == 2 && is_verify)  lg_mb = 1;
        else if (B == 4 && is_verify)  lg_mb = 2;
        else if (B == 6 && is_verify)  lg_mb = 3;
        else if (B == 8 && is_verify)  lg_mb = 4;
        else if (B == 16 && is_verify && use_lamq && max_verify_T >= 16) lg_mb = 5;
        else if (B == 32 && is_verify && use_lamq && max_verify_T >= 32) lg_mb = 6;
        else if (B == 64 && is_verify && use_lamq && max_verify_T >= 64) lg_mb = 7;
        else if (B == 128 && is_verify && use_lamq && max_verify_T >= 128) lg_mb = 8;
        bool do_lamq_lg = (lamq_layer_graphs_captured && use_lamq && lg_mb >= 0 && !in_graph_capture && !do_prof && !tree_on
                           && !is_multi_slot && cur_kv_base == 0 && pos_ptr == d_pos
                           && vram_experts < total_experts);
        bool do_cpu_cold_lg = (layer_graphs_captured && !use_lamq && lg_mb >= 0 && use_cpu_cold_moe && !in_graph_capture && !do_prof && !tree_on
                               && !is_multi_slot && cur_kv_base == 0 && pos_ptr == d_pos
                               && vram_experts < total_experts && lw.is_pure_q4k_moe());
        bool do_batch_lg = (batch_lg_ready && !tree_on && g_mb_pre_cache[B][l] != nullptr && g_mb_moe_cache[B][l] != nullptr);
        bool do_cpu_cold = false;
        if (do_lamq_lg) {
            int mb = lg_mb;
            int gm = mb * 2 + (use_sparse ? 1 : 0);
            CUDA_CHECK(cudaGraphLaunch(g_l_pre[gm][l], stream));
            CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
            // Wave 6: Overlap VRAM Shared Expert on exp_copy_stream concurrently with PCIe-bound Routed MoE!
            CUDA_CHECK(cudaStreamWaitEvent(exp_copy_stream, ev_stage_done, 0));
            CUDA_CHECK(cudaGraphLaunch(g_l_lamq_sh[mb][l], exp_copy_stream));
            CUDA_CHECK(cudaEventRecord(ev_sh_done, exp_copy_stream));
            if (exp_direct_fd >= 0) {
                CUDA_CHECK(cudaEventSynchronize(ev_stage_done));
                uint32_t* lhist  = h_exp_hist.data()  + (size_t)l * NUM_EXPERTS;
                uint32_t* lshort = h_exp_short.data() + (size_t)l * NUM_EXPERTS;
                uint8_t step_seen[NUM_EXPERTS]{};
                int nv_list[NUM_EXPERTS];
                int n_nv = 0;
                for (int t = 0; t < B; ++t) {
                    for (int sl = 0; sl < 8; ++sl) {
                        int eid = h_cold_topk_ids[t * 8 + sl];
                        if ((unsigned)eid < (unsigned)NUM_EXPERTS && !step_seen[eid]) {
                            step_seen[eid] = 1; lhist[eid]++; lshort[eid] += 4;
                            if (lw.is_nvme[eid]) nv_list[n_nv++] = eid;
                        }
                    }
                }
                if (n_nv > 0) {
                    auto& mlw = layers[l];
                    const uint8_t** pin_p = h_lamq_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                    NvmeMissJob mjobs[NUM_EXPERTS];
                    const uint8_t* hit_p[NUM_EXPERTS];
                    uint8_t is_hit[NUM_EXPERTS]{};
                    int n_jobs = 0;
                    if (use_nvme_overlap && g_lamq_moe_miss[mb] != nullptr &&
                        plan_nvme_experts(l, nv_list, n_nv, hit_p, is_hit, mjobs, n_jobs)) {
                        bool ptrs_dirty = false;
                        for (int k = 0; k < n_nv; ++k) {
                            int eid = nv_list[k];
                            const uint8_t* new_p = is_hit[k] ? (d_nvme_exp_data_dev + (size_t)(hit_p[k] - nvme_exp_data)) : nullptr;
                            if (pin_p[eid] != new_p) {
                                pin_p[eid] = new_p;
                                mlw.h_ptrs_gpu_only[eid] = new_p;
                                ptrs_dirty = true;
                            }
                        }
                        if (ptrs_dirty) {
                            CUDA_CHECK(cudaMemcpyAsync(mlw.d_exp_ptrs_gpu_only, pin_p,
                                                       NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                        }
                        CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
                        if (n_jobs > 0) {
                            (void)cudaStreamQuery(stream);
                            uint64_t m0 = nvme_exp_misses;
                            double tnv0 = do_prof ? now_sec() : 0.0;
                            exec_nvme_miss_jobs(l, mjobs, n_jobs);
                            if (do_prof) { prof_nvme_ms += (now_sec() - tnv0) * 1e3; prof_nvme_misses += (nvme_exp_misses - m0); }
                            const uint8_t** miss_pin = h_lamq_miss_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                            for (int k = 0; k < h_lamq_miss_prev_cnt[l]; ++k) {
                                miss_pin[h_lamq_miss_prev_eids[l][k]] = nullptr;
                            }
                            for (int j = 0; j < n_jobs; ++j) {
                                const uint8_t* dev_p = d_nvme_exp_data_dev + (size_t)(mjobs[j].dst - nvme_exp_data);
                                miss_pin[mjobs[j].e] = dev_p;
                                h_lamq_miss_prev_eids[l][j] = mjobs[j].e;
                            }
                            h_lamq_miss_prev_cnt[l] = n_jobs;
                            CUDA_CHECK(cudaMemcpyAsync(d_lamq_miss_ptrs, miss_pin,
                                                       NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                            CUDA_CHECK(cudaGraphLaunch(g_lamq_moe_miss[mb], stream));
                        }
                    } else {
                        uint64_t m0 = nvme_exp_misses;
                        double tnv0 = do_prof ? now_sec() : 0.0;
                        const uint8_t* tmp_p[NUM_EXPERTS];
                        fetch_nvme_experts_parallel(l, nv_list, n_nv, tmp_p);
                        if (do_prof) { prof_nvme_ms += (now_sec() - tnv0) * 1e3; prof_nvme_misses += (nvme_exp_misses - m0); }
                        for (int k = 0; k < n_nv; ++k) {
                            const uint8_t* dev_p = d_nvme_exp_data_dev + (size_t)(tmp_p[k] - nvme_exp_data);
                            mlw.h_ptrs_gpu_only[nv_list[k]] = dev_p;
                            pin_p[nv_list[k]] = dev_p;
                        }
                        CUDA_CHECK(cudaMemcpyAsync(mlw.d_exp_ptrs_gpu_only, pin_p,
                                                   NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                        CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
                    }
                } else {
                    CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
                }
            } else {
                CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
            }
            CUDA_CHECK(cudaStreamWaitEvent(stream, ev_sh_done, 0));
        } else if (do_cpu_cold_lg) {
            do_cpu_cold = true;
            int mb = lg_mb;
            int gm = mb * 2 + (use_sparse ? 1 : 0);
            CUDA_CHECK(cudaGraphLaunch(g_l_pre[gm][l], stream));
            CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
            CUDA_CHECK(cudaGraphLaunch(g_l_moe[mb][l], stream));
        } else if (do_batch_lg) {
            do_cpu_cold = true;
            CUDA_CHECK(cudaGraphLaunch(g_mb_pre_cache[B][l], stream));
            CUDA_CHECK(cudaEventRecord(ev_stage_done, stream));
            CUDA_CHECK(cudaGraphLaunch(g_mb_moe_cache[B][l], stream));
        } else {
            bool do_lamq_gpu_nvme = (use_lamq && !in_graph_capture && !stage_this_layer && B <= LAMQ_CHUNK_B && vram_experts < total_experts && exp_direct_fd >= 0);
            do_cpu_cold = (!use_lamq && use_cpu_cold_moe && !in_graph_capture && exact_path && B <= 16
                           && vram_experts < total_experts && lw.is_pure_q4k_moe());
            run_layer_pre_canonical(l, B, is_verify, use_sparse, exact_path, need_dense_q8,
                                    pos_ptr, pos_imm, is_multi_slot, do_cpu_cold || do_lamq_gpu_nvme, false, do_prof, pt0);
            if (do_lamq_gpu_nvme) {
                run_layer_shared_expert_canonical(l, B, exact_path, need_dense_q8);

                CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
                uint32_t* lhist  = h_exp_hist.data()  + (size_t)l * NUM_EXPERTS;
                uint32_t* lshort = h_exp_short.data() + (size_t)l * NUM_EXPERTS;
                uint8_t step_seen[NUM_EXPERTS]{};
                int nv_list[NUM_EXPERTS];
                int n_nv = 0;
                for (int t = 0; t < B; ++t) {
                    for (int sl = 0; sl < 8; ++sl) {
                        int eid = h_cold_topk_ids[t * 8 + sl];
                        if ((unsigned)eid < (unsigned)NUM_EXPERTS && !step_seen[eid]) {
                            step_seen[eid] = 1; lhist[eid]++; lshort[eid] += 4;
                            if (lw.is_nvme[eid]) nv_list[n_nv++] = eid;
                        }
                    }
                }
                if (n_nv > 0) {
                    auto& mlw = layers[l];
                    const uint8_t** pin_p = h_lamq_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                    NvmeMissJob mjobs[NUM_EXPERTS];
                    const uint8_t* hit_p[NUM_EXPERTS];
                    uint8_t is_hit[NUM_EXPERTS]{};
                    int n_jobs = 0;
                    if (use_nvme_overlap && !stage_this_layer && d_lamq_miss_ptrs != nullptr && B <= (2 * pf_chunk) / 3 &&
                        plan_nvme_experts(l, nv_list, n_nv, hit_p, is_hit, mjobs, n_jobs)) {
                        bool ptrs_dirty = false;
                        for (int k = 0; k < n_nv; ++k) {
                            int eid = nv_list[k];
                            const uint8_t* new_p = is_hit[k] ? (d_nvme_exp_data_dev + (size_t)(hit_p[k] - nvme_exp_data)) : nullptr;
                            if (pin_p[eid] != new_p) {
                                pin_p[eid] = new_p;
                                mlw.h_ptrs_gpu_only[eid] = new_p;
                                ptrs_dirty = true;
                            }
                        }
                        if (ptrs_dirty) {
                            CUDA_CHECK(cudaMemcpyAsync(mlw.d_exp_ptrs_gpu_only, pin_p,
                                                       NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                        }
                        run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, true, false, stage_busy, B <= LAMQ_CHUNK_B);
                        if (n_jobs > 0) {
                            (void)cudaStreamQuery(stream);
                            uint64_t m0 = nvme_exp_misses;
                            double tnv0 = do_prof ? now_sec() : 0.0;
                            exec_nvme_miss_jobs(l, mjobs, n_jobs);
                            if (do_prof) { prof_nvme_ms += (now_sec() - tnv0) * 1e3; prof_nvme_misses += (nvme_exp_misses - m0); }
                            const uint8_t** miss_pin = h_lamq_miss_ptrs_pinned + (size_t)l * NUM_EXPERTS;
                            for (int k = 0; k < h_lamq_miss_prev_cnt[l]; ++k) {
                                miss_pin[h_lamq_miss_prev_eids[l][k]] = nullptr;
                            }
                            for (int j = 0; j < n_jobs; ++j) {
                                const uint8_t* dev_p = d_nvme_exp_data_dev + (size_t)(mjobs[j].dst - nvme_exp_data);
                                miss_pin[mjobs[j].e] = dev_p;
                                h_lamq_miss_prev_eids[l][j] = mjobs[j].e;
                            }
                            h_lamq_miss_prev_cnt[l] = n_jobs;
                            CUDA_CHECK(cudaMemcpyAsync(d_lamq_miss_ptrs, miss_pin,
                                                       NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                            run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, true, false, stage_busy, B <= LAMQ_CHUNK_B, d_lamq_miss_ptrs);
                        }
                    } else {
                        uint64_t m0 = nvme_exp_misses;
                        double tnv0 = do_prof ? now_sec() : 0.0;
                        const uint8_t* tmp_p[NUM_EXPERTS];
                        fetch_nvme_experts_parallel(l, nv_list, n_nv, tmp_p);
                        if (do_prof) { prof_nvme_ms += (now_sec() - tnv0) * 1e3; prof_nvme_misses += (nvme_exp_misses - m0); }
                        for (int k = 0; k < n_nv; ++k) {
                            const uint8_t* dev_p = d_nvme_exp_data_dev + (size_t)(tmp_p[k] - nvme_exp_data);
                            mlw.h_ptrs_gpu_only[nv_list[k]] = dev_p;
                            pin_p[nv_list[k]] = dev_p;
                        }
                        CUDA_CHECK(cudaMemcpyAsync(mlw.d_exp_ptrs_gpu_only, pin_p,
                                                   NUM_EXPERTS * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                        run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, true, stage_this_layer, stage_busy, B <= LAMQ_CHUNK_B);
                    }
                } else {
                    run_layer_routed_moe_canonical(l, B, exact_path, need_dense_q8, true, stage_this_layer, stage_busy, B <= LAMQ_CHUNK_B);
                }
            } else {
                if (stage_this_layer && exp_direct_fd >= 0 && !do_cpu_cold) {
                    std::vector<int> h_pf_topk((size_t)B * TOP_K);
                    CUDA_CHECK(cudaMemcpyAsync(h_pf_topk.data(), d_topk_ids, h_pf_topk.size() * sizeof(int), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    uint8_t seen_nv[NUM_EXPERTS]{};
                    int act_nv[NUM_EXPERTS];
                    int n_act_nv = 0;
                    for (int id : h_pf_topk) {
                        if ((unsigned)id < (unsigned)NUM_EXPERTS && lw.is_nvme[id] && !seen_nv[id]) {
                            seen_nv[id] = 1; act_nv[n_act_nv++] = id;
                        }
                    }
                    if (n_act_nv > 0) {
                        const uint8_t* nv_ptrs[NUM_EXPERTS];
                        fetch_nvme_experts_parallel(l, act_nv, n_act_nv, nv_ptrs);
                        for (int k = 0; k < n_act_nv; ++k) {
                            CUDA_CHECK(cudaMemcpyAsync(d_exp_stage + lw.nvme_stage_off[act_nv[k]], nv_ptrs[k], exp_blob_bytes(l, act_nv[k]), cudaMemcpyHostToDevice, exp_copy_stream));
                        }
                    }
                    CUDA_CHECK(cudaEventRecord(ev_stage_done, exp_copy_stream));
                }
                run_layer_moe_canonical(l, B, exact_path, need_dense_q8, do_cpu_cold || (use_lamq && vram_experts < total_experts), stage_this_layer, stage_busy);
            }
        } // end if (!do_lamq_lg && !do_cpu_cold_lg)

        if (l == 0 && ple_on_demand && !in_graph_capture && ple_staged_pre_l0 && !ple_async_fut.valid() && use_decode_ple_overlap) {
            // Wave 109: Overlap decode PLE lookup with Layer-0 GPU execution (g_l_pre[0] + g_l_moe[0])!
            cpu_ple_compute_host(B, is_multi_slot);
            ple_computed_l0 = true;
        }
        if (do_prof && !do_cpu_cold) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_gpu_moe_ms += (t - pt0) * 1e3; pt0 = t; }
        uint64_t cold_mask_lo = 0, cold_mask_hi = 0;
        if (do_cpu_cold) {
            if (do_cpu_cold_lg || do_batch_lg) {
                CUDA_CHECK(cudaEventSynchronize(ev_stage_done));
            } else {
                CUDA_CHECK(cudaStreamSynchronize(exp_copy_stream));
            }
            double pt_cs = do_prof ? now_sec() : 0.0;
            if (do_prof) { prof_cold_d2h_ms += (pt_cs - pt0) * 1e3; pt0 = pt_cs; }
            ColdExpGroup cgroups[128];
            int n_cg = 0, n_cold = 0;
            int tok_cold_pi[16][8];
            int tok_cold_cnt[16] = {};
            int exp_map[NUM_EXPERTS];
            memset(exp_map, -1, sizeof(exp_map));
            uint32_t* lhist  = h_exp_hist.data()  + (size_t)l * NUM_EXPERTS;
            uint32_t* lshort = h_exp_short.data() + (size_t)l * NUM_EXPERTS;
            uint8_t step_seen[NUM_EXPERTS]{};
            if (route_trace_fp && B <= 16) {
                uint32_t hdr[3] = {route_trace_step, (uint32_t)l, (uint32_t)B};
                uint8_t eids[16 * 8];
                for (int t = 0; t < B; ++t) {
                    for (int sl = 0; sl < 8; ++sl) {
                        eids[t * 8 + sl] = (uint8_t)h_cold_topk_ids[t * 8 + sl];
                    }
                }
                fwrite(hdr, sizeof(uint32_t), 3, route_trace_fp);
                fwrite(eids, 1, (size_t)B * 8, route_trace_fp);
            }
            const uint8_t* dec_nv_ptrs[NUM_EXPERTS]{};
            if (exp_direct_fd >= 0) {
                uint8_t nv_seen[NUM_EXPERTS]{};
                int nv_list[NUM_EXPERTS];
                int n_nv = 0;
                for (int t = 0; t < B; ++t) {
                    for (int sl = 0; sl < 8; ++sl) {
                        int eid = h_cold_topk_ids[t * 8 + sl];
                        if ((unsigned)eid < (unsigned)NUM_EXPERTS && lw.is_nvme[eid] && !lw.h_cold_host_ptrs[eid] && !nv_seen[eid]) {
                            nv_seen[eid] = 1;
                            nv_list[n_nv++] = eid;
                        }
                    }
                }
                if (n_nv > 0) {
                    const uint8_t* tmp_p[NUM_EXPERTS];
                    fetch_nvme_experts_parallel(l, nv_list, n_nv, tmp_p);
                    for (int k = 0; k < n_nv; ++k) dec_nv_ptrs[nv_list[k]] = tmp_p[k];
                }
            }
            for (int t = 0; t < B; ++t) {
                for (int sl = 0; sl < 8; ++sl) {
                    int eid = h_cold_topk_ids[t * 8 + sl];
                    if ((unsigned)eid < (unsigned)NUM_EXPERTS && !step_seen[eid]) {
                        step_seen[eid] = 1; lhist[eid]++; lshort[eid] += 4;
                        if (use_dynamic_residency && stage_cache_active && !lw.in_vram[eid] && !lw.is_nvme[eid] &&
                            (use_lamq || lw.h_cold_host_ptrs[eid] != nullptr) && lshort[eid] >= 4 &&
                            stage_slot_of[l * NUM_EXPERTS + eid] < 0 && stage_promo_q.size() < 64) {
                            stage_promo_q.push_back({l, eid});
                        }
                    }
                    const uint8_t* cold_hp = lw.h_cold_host_ptrs[eid];
                    if (!cold_hp && lw.is_nvme[eid]) cold_hp = dec_nv_ptrs[eid];
                    if (cold_hp != nullptr) {
                        int gi = exp_map[eid];
                        if (gi < 0) {
                            gi = n_cg++;
                            exp_map[eid] = gi;
                            cgroups[gi].exp_id = eid;
                            cgroups[gi].host_base = cold_hp;
                            cgroups[gi].count = 0;
                        }
                        int c = cgroups[gi].count++;
                        int pi = n_cold++;
                        tok_cold_pi[t][tok_cold_cnt[t]++] = pi;
                        if (t < 8) cold_mask_lo |= (1ULL << (t * 8 + sl));
                        else       cold_mask_hi |= (1ULL << ((t - 8) * 8 + sl));
                        cgroups[gi].jobs[c] = {t, sl, pi, h_cold_topk_w[t * 8 + sl]};
                    }
                }
            }
            step_uniq_cold   += (uint64_t)n_cg;
            step_cold_bytes  += (uint64_t)n_cg * lw.blob_bytes;
            step_cold_assign += (uint64_t)n_cold;
            step_tot_assign  += (uint64_t)(B * 8);
            if (do_prof) {
                prof_cold_exps_total  += (uint64_t)n_cold;
                prof_hot_exps_total   += (uint64_t)(B * 8 - n_cold);
                prof_uniq_cold_total  += (uint64_t)n_cg;
                prof_cold_bytes_total += (uint64_t)n_cg * lw.blob_bytes;
            }
            if (n_cg > 0) {
                if (use_lamq) {
                    cpu_eval_cold_lamq_layer(
                        cgroups, n_cg,
                        h_cold_x_f32, B,
                        h_lamq_gu_s_in.data() + (size_t)l * HIDDEN_SIZE,
                        h_lamq_lut3.data(), h_lamq_lut4.data(),
                        h_cold_part8, cpu_cold_threads
                    );
                } else {
                    cpu_eval_cold_q4k_layer(
                        cgroups, n_cg,
                        reinterpret_cast<const CpuBlockQ8_1*>(h_cold_x_q8), B,
                        lw.gu_row_bytes, lw.up_off, lw.dn_row_bytes, lw.dn_off,
                        h_cold_part8, cpu_cold_threads, cold_sched_policy
                    );
                }
                if (do_prof) { double t = now_sec(); prof_cold_avx_ms += (t - pt0) * 1e3; pt0 = t; }
                cpu_reduce_cold_per_tok(h_cold_part8, h_cold_packed, tok_cold_pi, tok_cold_cnt, B);
                if (do_prof) { double t = now_sec(); prof_cold_h2d_ms += (t - pt0) * 1e3; pt0 = t; }
            } else if (do_prof) {
                CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_gpu_moe_ms += (t - pt0) * 1e3; pt0 = t;
            }
        }

        // FFN HC Combine (+ fused optional --cvec projection!) + Next Layer Attn HC Norm!
        // Keep FP32 direct combine across ALL verify sizes (B<=64) for 100% 0-DIFF; use 1-read pre-reducer on prefill!
        const float* next_nw = (l + 1 < NUM_LAYERS) ? layers[l + 1].ahc_norm : w_out_hc_norm;
        const float* cvec_v  = (has_cvec && h_cvec_scales[l] != 0.0f) ? (d_cvec_dirs + (size_t)l * HIDDEN_SIZE) : nullptr;
        float cvec_s         = (cvec_v != nullptr) ? (h_cvec_scales[l] * cvec_scale_mult) : 0.0f;
        if (!is_verify && B > 64) {
            if (gpu_sm_major >= 12 && !use_lamq && gtype_supports_moe_s8tc(lw.dn_type)) {
                k_moe_reduce8_bf16_hc_combine_norm_pf<<<B, 256, 0, stream>>>(
                    d_hyper, reinterpret_cast<const __nv_bfloat16*>(d_moe_part8),
                    d_sh_out, d_sh_gate_f32, d_inj_w, cvec_v, cvec_s, next_nw, d_normed);
            } else {
                if (!use_lamq && gtype_supports_moe_s8tc(lw.dn_type)) {
                    k_moe_reduce8_shared_bf16_iq<<<B, 256, 0, stream>>>(reinterpret_cast<const __nv_bfloat16*>(d_moe_part8), d_sh_out, d_sh_gate_f32, d_block_out);
                } else {
                    k_moe_reduce8_shared_iq<<<B, 256, 0, stream>>>(d_moe_part8, d_sh_out, d_sh_gate_f32, d_block_out);
                }
                k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                    d_hyper, d_block_out, nullptr, nullptr, nullptr, d_inj_w,
                    cvec_v, cvec_s, next_nw, d_normed, nullptr);
            }
        } else {
            k_hc_combine_cvec_norm_q8<<<dim3(B, 4), 256, 0, stream>>>(
                d_hyper, nullptr, d_moe_part8, d_sh_out, d_sh_gate_f32, d_inj_w,
                cvec_v, cvec_s, next_nw, d_normed, (l + 1 < NUM_LAYERS) ? d_q8_8192 : nullptr,
                (do_cpu_cold && (cold_mask_lo | cold_mask_hi)) ? d_cold_packed : nullptr,
                cold_mask_lo, cold_mask_hi);
        }
        if (do_prof) { CUDA_CHECK(cudaStreamSynchronize(stream)); double t = now_sec(); prof_combine_ms += (t - pt0) * 1e3; pt0 = t; }
    }

    // Final Output HC Collapse (all B tokens on verify, or last 1 token on prefill/T=1!)
    if (run_lm_head && layer_end == NUM_LAYERS) {
        int lm_B = (is_verify || is_multi_slot) ? B : 1;
        const __nv_bfloat16* norm_src = d_normed + (size_t)(B - lm_B) * HC_DIM;
        if (lm_topk32 && w_lm_head.is_s8tc) launch_output_hc_and_lmhead_topk32(norm_src, lm_B);
        else                                launch_output_hc_and_lmhead(norm_src, lm_B);
    }
    if (do_prof) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double t = now_sec();
        prof_lm_ms += (t - pt0) * 1e3;
        prof_total_ms += (t - pt_step0) * 1e3;
        prof_steps++;
        if (profile_layers >= 2) {
            fprintf(stderr,
                "[PROF2 step=%llu B=%d pos=%d] total=%.2fms | embed=%.2f ple=%.2f attn=%.2f(qsa_idx=%.2f qsa_attn=%.2f) router=%.2f gpu_moe=%.2f(nvme=%.2f misses=%llu) comb=%.2f lm=%.2f\n",
                (unsigned long long)prof_steps, B, pos_imm, prof_total_ms,
                prof_embed_ms, prof_ple_ms, prof_attn_ms, prof_qsa_idx_ms, prof_qsa_attn_ms,
                prof_router_ms, prof_gpu_moe_ms, prof_nvme_ms, (unsigned long long)prof_nvme_misses,
                prof_combine_ms, prof_lm_ms);
            fflush(stderr);
            prof_embed_ms = prof_ple_ms = prof_attn_ms = prof_qsa_idx_ms = prof_qsa_attn_ms = 0;
            prof_router_ms = prof_gpu_moe_ms = prof_nvme_ms = prof_combine_ms = prof_lm_ms = prof_total_ms = 0;
            prof_nvme_misses = 0;
        } else if ((prof_steps % 32) == 0) {
            double inv = 1.0 / (double)prof_steps;
            double tot = prof_total_ms * inv;
            double sum = (prof_embed_ms + prof_ple_ms + prof_attn_ms + prof_router_ms + prof_gpu_moe_ms +
                          prof_cold_d2h_ms + prof_cold_avx_ms + prof_cold_h2d_ms + prof_combine_ms + prof_lm_ms) * inv;
            double cold_pct = 100.0 * (double)prof_cold_exps_total / std::max<double>(1.0, (double)(prof_cold_exps_total + prof_hot_exps_total));
            fprintf(stderr,
                "[PROF steps=%llu B=%d] total=%.2fms accounted=%.1f%% | embed=%.2f ple=%.2f attn=%.2f router=%.2f gpu_moe=%.2f cold_d2h=%.2f cold_avx=%.2f cold_h2d=%.2f comb=%.2f lm=%.2f | cold_assign=%.1f%% uniq_exp=%.1f cold_MB=%.1f\n",
                (unsigned long long)prof_steps, B, tot, 100.0 * sum / std::max(1e-6, tot),
                prof_embed_ms*inv, prof_ple_ms*inv, prof_attn_ms*inv, prof_router_ms*inv, prof_gpu_moe_ms*inv,
                prof_cold_d2h_ms*inv, prof_cold_avx_ms*inv, prof_cold_h2d_ms*inv, prof_combine_ms*inv, prof_lm_ms*inv,
                cold_pct, (double)prof_uniq_cold_total * inv, (double)prof_cold_bytes_total * inv / (1024.0 * 1024.0));
            fflush(stderr);
        }
    }
    if (route_trace_fp && B <= 16) {
        route_trace_step++;
    }
}


__global__ void __launch_bounds__(256) k_acc_exp_hist(
    const int* __restrict__ topk_ids, int n, uint32_t* __restrict__ layer_hist
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) atomicAdd(&layer_hist[topk_ids[i]], 1u);
}

inline void Qwen4IQEngine::launch_acc_exp_hist(int layer, int B) {
    int n = B * TOP_K;
    k_acc_exp_hist<<<(n + 255) / 256, 256, 0, stream>>>(d_topk_ids, n, d_exp_hist + (size_t)layer * NUM_EXPERTS);
}

// Tiny exact stride-256 SiLU(x/4) helper for final output_hc collapse!
__global__ void __launch_bounds__(256) k_out_hc_silu_256(
    const float* __restrict__ in_f32,   // [B, 256]
    __nv_bfloat16* __restrict__ out_bf  // [B, 256]
) {
    int b = blockIdx.x, tid = threadIdx.x;
    out_bf[(size_t)b * 256 + tid] = __float2bfloat16(silu_f32(in_f32[(size_t)b * 256 + tid] * 0.25f));
}

inline void Qwen4IQEngine::compute_output_hc_hidden(const __nv_bfloat16* norm_src, int lm_B, block_q8_1* out_q8) {
    const bool can_q8 = (lm_B <= std::max(max_verify_T, 64));
    const block_q8_1* down_q8 = nullptr;
    if (can_q8 && d_q8_8192 != nullptr && w_out_hc_down.is_s8tc) {
        k_quantize_bf16_to_q8_1<<<dim3(lm_B, HC_DIM / 128), 128, 0, stream>>>(norm_src, d_q8_8192, HC_DIM);
        down_q8 = d_q8_8192;
    }
    matmul_iq(w_out_hc_down, norm_src, down_q8, d_hc_down_inj_f32, lm_B, true, false, true);
    k_out_hc_silu_256<<<lm_B, 256, 0, stream>>>(d_hc_down_inj_f32, d_hc_down);
    const block_q8_1* up_q8 = nullptr;
    if (can_q8 && d_q8_256 != nullptr && w_out_hc_up.is_s8tc) {
        k_quantize_bf16_to_q8_1<<<dim3(lm_B, HC_LOW_RANK / 128), 128, 0, stream>>>(d_hc_down, d_q8_256, HC_LOW_RANK);
        up_q8 = d_q8_256;
    }
    matmul_iq(w_out_hc_up, d_hc_down, up_q8, d_hc_up, lm_B, false, false, true);
    k_hc_mix_finalize_q8<<<lm_B, 256, 0, stream>>>(norm_src, d_hc_up, d_mixed, out_q8);
}

inline void Qwen4IQEngine::launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B) {
    compute_output_hc_hidden(norm_src, lm_B, d_q8_2048);

    // Wave 4.7: 873 GB/s coalesced INT8-TC LM-Head Argmax (100% 0-DIFF across T=1, 8, 16, 32, 64, 128!)
    // Pick SM-aligned lm_parts (<= 512) maximizing vocab tile load-balance efficiency
    // (48-SM GB10: 432 = 9*48 gives 99.8% warp efficiency vs 89.8% at 480; 70-SM 5070 Ti: 490 = 7*70).
    int lm_parts = 490;
    if (gpu_sm_count > 0 && gpu_sm_count <= 512) {
        constexpr int lm_tiles = (VOCAB_SIZE + 15) >> 4;
        double best_eff = -1.0;
        int best_p = (512 / gpu_sm_count) * gpu_sm_count;
        for (int m = 512 / gpu_sm_count; m >= 4; --m) {
            int p = m * gpu_sm_count;
            int warps = p * 4;
            int iters = (lm_tiles + warps - 1) / warps;
            double eff = (double)lm_tiles / (double)(iters * warps);
            if (eff > best_eff + 1e-6) { best_eff = eff; best_p = p; }
        }
        lm_parts = best_p;
    }
    if (w_lm_head.is_s8tc) {
        if (lm_B == 1) {
            #define CALL_LMP_B1(GT) k_lmhead_packed_argmax_b1<GT><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i)
            DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP_B1);
            #undef CALL_LMP_B1
        } else {
            auto launch_lm_p = [&](auto bt_tag) {
                constexpr int BT = decltype(bt_tag)::value;
                int gy = (lm_B + BT * 8 - 1) / (BT * 8);
                #define CALL_LMP(GT) k_lmhead_packed_argmax<GT, BT><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, lm_B)
                DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP);
                #undef CALL_LMP
            };
            if      (lm_B <= 8)  launch_lm_p(std::integral_constant<int, 1>{});
            else if (lm_B <= 16) launch_lm_p(std::integral_constant<int, 2>{});
            else if (lm_B <= 32) launch_lm_p(std::integral_constant<int, 4>{});
            else                 launch_lm_p(std::integral_constant<int, 8>{});
        }
    } else if (lm_B == 1) {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 1><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, 1); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    } else {
        switch (w_lm_head.gtype) {
            case GGML_TYPE_Q6_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q6_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q8_0:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q8_0,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q4_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q4_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_Q5_K:   k_lm_head_argmax_stage1_ggml<GGML_TYPE_Q5_K,   8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            case GGML_TYPE_IQ4_XS: k_lm_head_argmax_stage1_ggml<GGML_TYPE_IQ4_XS, 8><<<lm_parts, 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, d_lm_part_v, d_lm_part_i, w_lm_head.row_bytes, lm_B); break;
            default: fprintf(stderr, "Unsupported lm_head gtype %u\n", w_lm_head.gtype); std::exit(1);
        }
    }
    k_lm_head_argmax_stage2_iq<<<lm_B, 256, 0, stream>>>(d_lm_part_v, d_lm_part_i, d_out_ids, lm_parts);
}

inline void Qwen4IQEngine::run_lmhead_topk32_from_q8(int lm_B) {
    // SM-aligned lm_parts <= 192 (stage2 uses 32-bit used_mask, valid for lm_parts <= 256).
    int lm_parts = 144;
    if (gpu_sm_count > 0 && gpu_sm_count <= 192) {
        int m = std::max(1, 192 / gpu_sm_count);
        lm_parts = m * gpu_sm_count;
    }
    // Alias stage1 partial buffers onto dead d_phase_arena (0 extra VRAM!).
    size_t max_parts = phase_arena_bytes / ((size_t)lm_B * 32 * (sizeof(float) + sizeof(int)));
    if ((size_t)lm_parts > max_parts) lm_parts = std::max(1, (int)max_parts);
    float* part_v = reinterpret_cast<float*>(d_phase_arena);
    int*   part_i = reinterpret_cast<int*>(part_v + (size_t)lm_B * lm_parts * 32);
    int gy = (lm_B + 7) / 8;
    #define CALL_LMP_TOP32(GT) k_lmhead_packed_topk32_stage1<GT><<<dim3(lm_parts, gy), 128, 0, stream>>>(w_lm_head.ptr, d_q8_2048, part_v, part_i, lm_B)
    DISPATCH_S8TC_TYPE(w_lm_head.gtype, CALL_LMP_TOP32);
    #undef CALL_LMP_TOP32
    k_lmhead_topk32_stage2_iq<<<lm_B, 256, 0, stream>>>(part_v, part_i, d_lm_top32_v, d_lm_top32_i, lm_parts);
}

inline void Qwen4IQEngine::launch_output_hc_and_lmhead_topk32(const __nv_bfloat16* norm_src, int lm_B) {
    compute_output_hc_hidden(norm_src, lm_B, d_q8_2048);
    run_lmhead_topk32_from_q8(lm_B);
}

#endif // !ZAKO_QSA_PROFILE_STANDALONE
