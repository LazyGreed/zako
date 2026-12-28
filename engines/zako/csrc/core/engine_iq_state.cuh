#include "qwen4_vision.cuh"
#pragma once
// Qwen4IQEngine state layout, nested descriptors, alloc/query helpers, and method declarations.

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_bf16.h>
#include "../include/shexp_rank1_lora.cuh"

// Checked per-request slot views for the QSA indexer scratch. One layer owns
// `slots` request windows. Request 0 keeps the historical full-capacity layout
// because existing indexer consumers index `groups` (max_groups) through the
// slot-0 pointers. Requests 1..slots-1 append separate checked windows of
// ceil(groups/slots) grouped keys, so the arena grows linearly with the request
// count. Every request keeps its own three-token BF16 tail [3][128] and verify
// scratch [verify_tokens][128]. Sections are 256-byte aligned.
constexpr int QSA_SLOT_KEY_DIM     = 128;
constexpr int QSA_SLOT_TAIL_TOKENS = 3;

struct QsaSlotConfig {
    size_t groups        = 0;  // grouped-key capacity for one layer (max_groups)
    int    slots         = 0;  // concurrent request slots (max_slots)
    int    verify_tokens = 0;  // verify scratch rows per request (max_verify_T)
    int    layers        = 0;  // QSA layers
};

struct QsaSlotView {
    int8_t*        k_grp    = nullptr;
    float*         k_sc     = nullptr;
    __nv_bfloat16* tail     = nullptr;
    __nv_bfloat16* raw_save = nullptr;
    size_t groups = 0;         // grouped keys available to this request
    int    layer  = -1;
    int    slot   = -1;
};

struct QsaSlotLayout {
    size_t groups_slot0   = 0; // request 0 grouped keys (full max_groups)
    size_t groups_per_slot = 0; // requests 1..slots-1 grouped keys (ceil)
    size_t k_grp_off = 0;      // offsets inside request 0's window
    size_t k_sc_off  = 0;
    size_t tail_off  = 0;
    size_t raw_off   = 0;
    size_t slot_stride       = 0; // request 0 span
    size_t extra_slot_stride = 0; // span of each appended request
    size_t layer_stride = 0;
    size_t total_bytes  = 0;
};

inline bool qsa_slot_add(size_t a, size_t b, size_t* out) {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

inline bool qsa_slot_mul(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

inline bool qsa_slot_align_up(size_t v, size_t* out) {
    if (v > SIZE_MAX - 255) return false;
    *out = (v + 255) & ~size_t(255);
    return true;
}

inline bool qsa_slot_config_valid(const QsaSlotConfig& c) {
    if (c.groups == 0 || c.slots <= 0 || c.verify_tokens <= 0 || c.layers <= 0) return false;
    return (size_t)c.slots <= c.groups;
}

// One request window: keys at 0, then aligned scales, tail, verify scratch.
inline bool qsa_slot_section(size_t groups, int verify_tokens, size_t* k_sc_off,
                             size_t* tail_off, size_t* raw_off, size_t* stride) {
    if (!k_sc_off || !tail_off || !raw_off || !stride) return false;
    size_t key_bytes, scale_bytes, tail_bytes, raw_bytes;
    if (!qsa_slot_mul(groups, QSA_SLOT_KEY_DIM, &key_bytes) ||
        !qsa_slot_mul(groups, sizeof(float), &scale_bytes) ||
        !qsa_slot_mul((size_t)QSA_SLOT_TAIL_TOKENS * QSA_SLOT_KEY_DIM,
                      sizeof(__nv_bfloat16), &tail_bytes) ||
        !qsa_slot_mul((size_t)verify_tokens * QSA_SLOT_KEY_DIM,
                      sizeof(__nv_bfloat16), &raw_bytes)) return false;
    size_t key_span, scale_span, tail_span, raw_span;
    if (!qsa_slot_align_up(key_bytes, &key_span) ||
        !qsa_slot_align_up(scale_bytes, &scale_span) ||
        !qsa_slot_align_up(tail_bytes, &tail_span) ||
        !qsa_slot_align_up(raw_bytes, &raw_span)) return false;
    size_t sc, tail, raw;
    if (!qsa_slot_add(key_span, scale_span, &sc) ||
        !qsa_slot_add(sc, tail_span, &tail) ||
        !qsa_slot_add(tail, raw_span, &raw)) return false;
    *k_sc_off = key_span;
    *tail_off = sc;
    *raw_off  = tail;
    *stride   = raw;
    return true;
}

inline bool qsa_slot_layout(const QsaSlotConfig& cfg, QsaSlotLayout* out) {
    if (!out || !qsa_slot_config_valid(cfg)) return false;
    QsaSlotLayout l;
    l.groups_slot0    = cfg.groups;
    l.groups_per_slot = cfg.groups / (size_t)cfg.slots;
    if (cfg.groups % (size_t)cfg.slots != 0) ++l.groups_per_slot; // ceil
    if (l.groups_per_slot == 0) return false;
    size_t extra_sc, extra_tail, extra_raw;
    if (!qsa_slot_section(l.groups_slot0, cfg.verify_tokens,
                         &l.k_sc_off, &l.tail_off, &l.raw_off, &l.slot_stride) ||
        !qsa_slot_section(l.groups_per_slot, cfg.verify_tokens,
                         &extra_sc, &extra_tail, &extra_raw, &l.extra_slot_stride)) return false;
    size_t extra_bytes;
    if (!qsa_slot_mul(l.extra_slot_stride, (size_t)cfg.slots - 1, &extra_bytes) ||
        !qsa_slot_add(l.slot_stride, extra_bytes, &l.layer_stride) ||
        !qsa_slot_mul(l.layer_stride, (size_t)cfg.layers, &l.total_bytes)) return false;
    *out = l;
    return true;
}

inline bool qsa_slot_view(uint8_t* arena, size_t arena_bytes, const QsaSlotConfig& cfg,
                          int layer, int slot, QsaSlotView* out) {
    if (!arena || !out || layer < 0 || slot < 0) return false;
    if ((size_t)layer >= (size_t)cfg.layers || (size_t)slot >= (size_t)cfg.slots) return false;
    QsaSlotLayout l;
    if (!qsa_slot_layout(cfg, &l)) return false;
    const bool first = (slot == 0);
    const size_t groups = first ? l.groups_slot0 : l.groups_per_slot;
    const size_t span   = first ? l.slot_stride   : l.extra_slot_stride;
    size_t layer_off, slot_off, base_off;
    if (!qsa_slot_mul((size_t)layer, l.layer_stride, &layer_off)) return false;
    if (first) {
        slot_off = 0;
    } else if (!qsa_slot_mul((size_t)(slot - 1), l.extra_slot_stride, &slot_off) ||
               !qsa_slot_add(l.slot_stride, slot_off, &slot_off)) return false;
    if (!qsa_slot_add(layer_off, slot_off, &base_off)) return false;
    if (base_off > arena_bytes || span > arena_bytes - base_off) return false;
    size_t sc_off, tail_off, raw_off, stride;
    if (!qsa_slot_section(groups, cfg.verify_tokens, &sc_off, &tail_off, &raw_off, &stride) ||
        stride != span) return false;
    uint8_t* base = arena + base_off;
    QsaSlotView v;
    v.k_grp    = reinterpret_cast<int8_t*>(base);
    v.k_sc     = reinterpret_cast<float*>(base + sc_off);
    v.tail     = reinterpret_cast<__nv_bfloat16*>(base + tail_off);
    v.raw_save = reinterpret_cast<__nv_bfloat16*>(base + raw_off);
    v.groups   = groups;
    v.layer    = layer;
    v.slot     = slot;
    *out = v;
    return true;
}

// Verify a packed arena: every layer/request window resolves to its exact
// non-overlapping span and the whole scratch fits in arena_bytes.
inline bool qsa_slot_verify(uint8_t* arena, size_t arena_bytes, const QsaSlotConfig& cfg) {
    if (!arena) return false;
    QsaSlotLayout l;
    if (!qsa_slot_layout(cfg, &l)) return false;
    if (l.total_bytes > arena_bytes) return false;
    for (int layer = 0; layer < cfg.layers; ++layer) {
        for (int slot = 0; slot < cfg.slots; ++slot) {
            QsaSlotView v;
            if (!qsa_slot_view(arena, arena_bytes, cfg, layer, slot, &v)) return false;
            const size_t groups = (slot == 0) ? l.groups_slot0 : l.groups_per_slot;
            size_t layer_off, slot_off, base_off;
            if (!qsa_slot_mul((size_t)layer, l.layer_stride, &layer_off)) return false;
            if (slot == 0) {
                slot_off = 0;
            } else if (!qsa_slot_mul((size_t)(slot - 1), l.extra_slot_stride, &slot_off) ||
                       !qsa_slot_add(l.slot_stride, slot_off, &slot_off)) return false;
            if (!qsa_slot_add(layer_off, slot_off, &base_off)) return false;
            size_t sc_off, tail_off, raw_off, stride;
            if (!qsa_slot_section(groups, cfg.verify_tokens, &sc_off, &tail_off, &raw_off, &stride)) return false;
            uint8_t* base = arena + base_off;
            if (v.k_grp != reinterpret_cast<int8_t*>(base) ||
                v.k_sc != reinterpret_cast<float*>(base + sc_off) ||
                v.tail != reinterpret_cast<__nv_bfloat16*>(base + tail_off) ||
                v.raw_save != reinterpret_cast<__nv_bfloat16*>(base + raw_off) ||
                v.groups != groups || v.layer != layer || v.slot != slot) return false;
        }
    }
    return true;
}

// --- Per-request QSA index snapshots for prefix reuse -----------------------
// The indexer keeps three buffers per layer for the bound request: grouped
// keys (int8), grouped-key scales (float) and the three-token BF16 tail.
// Requests 1..slots-1 own smaller slot-local windows, so a snapshot records the
// group count it covers and restores only into a window with that capacity.
// A checksum plus an ownership epoch reject truncated, poisoned or stale
// snapshots before any destination byte is written.
constexpr int QSA_INDEX_TAIL_TOKENS = QSA_SLOT_TAIL_TOKENS;
constexpr int QSA_INDEX_KEY_DIM     = QSA_SLOT_KEY_DIM;
constexpr int QSA_PREFILL_SPARSE_MIN_TOKENS = 2048;

struct QsaIndexRef {
    int8_t*        k_grp  = nullptr;
    float*         k_sc   = nullptr;
    __nv_bfloat16* tail   = nullptr;
    size_t         groups = 0;  // capacity of this request window
};

struct QsaIndexSnapshot {
    int      layers   = 0;
    int      groups   = 0;   // grouped keys captured per layer
    int      slot     = -1;  // request window the payload came from
    uint64_t epoch    = 0;   // ownership generation (0 = unchecked)
    uint64_t checksum = 0;
    size_t   bytes    = 0;
    bool     valid    = false;
    std::vector<__nv_bfloat16> idx_tail;  // layers * 3 * 128
    std::vector<int8_t>       idx_k_grp;  // layers * groups * 128
    std::vector<float>        idx_k_sc;   // layers * groups
};

inline uint64_t qsa_index_hash_bytes(uint64_t h, const void* data, size_t bytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

inline bool qsa_index_snapshot_bytes(int layers, int groups, size_t* out) {
    if (!out || layers <= 0 || groups < 0) return false;
    size_t grp, sc, tail, total;
    if (!qsa_slot_mul((size_t)layers, (size_t)groups, &grp) ||
        !qsa_slot_mul(grp, (size_t)QSA_INDEX_KEY_DIM, &grp) ||
        !qsa_slot_mul((size_t)layers, (size_t)groups, &sc) ||
        !qsa_slot_mul(sc, sizeof(float), &sc) ||
        !qsa_slot_mul((size_t)layers, (size_t)QSA_INDEX_TAIL_TOKENS * QSA_INDEX_KEY_DIM, &tail) ||
        !qsa_slot_mul(tail, sizeof(__nv_bfloat16), &tail) ||
        !qsa_slot_add(grp, sc, &total) || !qsa_slot_add(total, tail, &total)) return false;
    *out = total;
    return true;
}

inline void qsa_index_snapshot_clear(QsaIndexSnapshot* s) {
    if (!s) return;
    s->layers = 0; s->groups = 0; s->slot = -1; s->epoch = 0;
    s->checksum = 0; s->bytes = 0; s->valid = false;
    s->idx_tail.clear(); s->idx_k_grp.clear(); s->idx_k_sc.clear();
}

inline uint64_t qsa_index_snapshot_checksum(const QsaIndexSnapshot& s) {
    uint64_t h = 1469598103934665603ULL;
    h = qsa_index_hash_bytes(h, &s.layers, sizeof(s.layers));
    h = qsa_index_hash_bytes(h, &s.groups, sizeof(s.groups));
    h = qsa_index_hash_bytes(h, &s.slot, sizeof(s.slot));
    h = qsa_index_hash_bytes(h, &s.epoch, sizeof(s.epoch));
    if (!s.idx_tail.empty()) h = qsa_index_hash_bytes(h, s.idx_tail.data(), s.idx_tail.size() * sizeof(__nv_bfloat16));
    if (!s.idx_k_grp.empty()) h = qsa_index_hash_bytes(h, s.idx_k_grp.data(), s.idx_k_grp.size());
    if (!s.idx_k_sc.empty()) h = qsa_index_hash_bytes(h, s.idx_k_sc.data(), s.idx_k_sc.size() * sizeof(float));
    return h;
}

// Resize and tag a snapshot before payload capture. It stays invalid until
// qsa_index_snapshot_seal() runs, so a failed capture cannot be restored.
inline bool qsa_index_snapshot_prepare(QsaIndexSnapshot* s, int layers, int groups, int slot, uint64_t epoch) {
    if (!s) return false;
    qsa_index_snapshot_clear(s);
    size_t bytes = 0;
    if (!qsa_index_snapshot_bytes(layers, groups, &bytes)) return false;
    s->layers = layers; s->groups = groups; s->slot = slot; s->epoch = epoch; s->bytes = bytes;
    s->idx_tail.resize((size_t)layers * QSA_INDEX_TAIL_TOKENS * QSA_INDEX_KEY_DIM);
    s->idx_k_grp.resize((size_t)layers * (size_t)groups * QSA_INDEX_KEY_DIM);
    s->idx_k_sc.resize((size_t)layers * (size_t)groups);
    return true;
}

inline bool qsa_index_snapshot_seal(QsaIndexSnapshot* s) {
    if (!s) return false;
    size_t bytes = 0;
    if (!qsa_index_snapshot_bytes(s->layers, s->groups, &bytes) || bytes != s->bytes) return false;
    s->checksum = qsa_index_snapshot_checksum(*s);
    s->valid = true;
    return true;
}

// Validate a snapshot against destination windows without touching them.
inline bool qsa_index_snapshot_validate(const QsaIndexSnapshot& s, const QsaIndexRef* dsts,
                                        int layers, int groups, uint64_t epoch) {
    if (!dsts || !s.valid || layers <= 0 || layers != s.layers || groups != s.groups) return false;
    if (epoch != 0 && (s.epoch == 0 || s.epoch != epoch)) return false;
    size_t bytes = 0;
    if (!qsa_index_snapshot_bytes(s.layers, s.groups, &bytes) || bytes != s.bytes) return false;
    const size_t tail_n = (size_t)s.layers * QSA_INDEX_TAIL_TOKENS * QSA_INDEX_KEY_DIM;
    const size_t grp_n  = (size_t)s.layers * (size_t)s.groups * QSA_INDEX_KEY_DIM;
    const size_t sc_n   = (size_t)s.layers * (size_t)s.groups;
    if (s.idx_tail.size() != tail_n || s.idx_k_grp.size() != grp_n || s.idx_k_sc.size() != sc_n) return false;
    if (qsa_index_snapshot_checksum(s) != s.checksum) return false;
    for (int i = 0; i < layers; ++i) {
        if (!dsts[i].k_grp || !dsts[i].k_sc || !dsts[i].tail) return false;
        if (dsts[i].groups < (size_t)s.groups) return false;
    }
    return true;
}

// Host-side capture/restore, also used for host mirrors in tests.
inline bool qsa_index_snapshot_save(QsaIndexSnapshot* out, const QsaIndexRef* refs,
                                    int layers, int groups, int slot, uint64_t epoch) {
    if (!out || !refs || groups < 0) return false;
    if (!qsa_index_snapshot_prepare(out, layers, groups, slot, epoch)) return false;
    for (int i = 0; i < layers; ++i) {
        if (!refs[i].k_grp || !refs[i].k_sc || !refs[i].tail || refs[i].groups < (size_t)groups) {
            qsa_index_snapshot_clear(out);
            return false;
        }
    }
    for (int i = 0; i < layers; ++i) {
        std::memcpy(out->idx_tail.data() + (size_t)i * QSA_INDEX_TAIL_TOKENS * QSA_INDEX_KEY_DIM,
                    refs[i].tail, (size_t)QSA_INDEX_TAIL_TOKENS * QSA_INDEX_KEY_DIM * sizeof(__nv_bfloat16));
        if (groups > 0) {
            std::memcpy(out->idx_k_grp.data() + (size_t)i * (size_t)groups * QSA_INDEX_KEY_DIM,
                        refs[i].k_grp, (size_t)groups * QSA_INDEX_KEY_DIM);
            std::memcpy(out->idx_k_sc.data() + (size_t)i * (size_t)groups,
                        refs[i].k_sc, (size_t)groups * sizeof(float));
        }
    }
    if (!qsa_index_snapshot_seal(out)) { qsa_index_snapshot_clear(out); return false; }
    return true;
}

inline bool qsa_index_snapshot_restore(const QsaIndexSnapshot& s, QsaIndexRef* dsts,
                                       int layers, int groups, uint64_t epoch) {
    if (!qsa_index_snapshot_validate(s, dsts, layers, groups, epoch)) return false;
    for (int i = 0; i < layers; ++i) {
        std::memcpy(dsts[i].tail, s.idx_tail.data() + (size_t)i * QSA_INDEX_TAIL_TOKENS * QSA_INDEX_KEY_DIM,
                    (size_t)QSA_INDEX_TAIL_TOKENS * QSA_INDEX_KEY_DIM * sizeof(__nv_bfloat16));
        if (groups > 0) {
            std::memcpy(dsts[i].k_grp, s.idx_k_grp.data() + (size_t)i * (size_t)groups * QSA_INDEX_KEY_DIM,
                        (size_t)groups * QSA_INDEX_KEY_DIM);
            std::memcpy(dsts[i].k_sc, s.idx_k_sc.data() + (size_t)i * (size_t)groups,
                        (size_t)groups * sizeof(float));
        }
    }
    return true;
}

// Long-context prefill only: sparse indexer work is opt-in, contiguous, and
// pointless below the dense threshold.
inline bool qsa_prefill_sparse_active(bool opt_in, bool contiguous, int tokens) {
    return opt_in && contiguous && tokens > QSA_PREFILL_SPARSE_MIN_TOKENS;
}

// --- GDN prefix snapshot representation -------------------------------------
// Serial prefill always keeps exact FP32 GDN state. Contiguous batch slots can
// opt into the same representation with ZAKO_PREFIX_GDN_FP32=1; the default and
// every paged slot keep the compact Q8 form.
inline bool prefix_gdn_fp32_opt_in() {
    const char* value = std::getenv("ZAKO_PREFIX_GDN_FP32");
    return value != nullptr && std::atoi(value) != 0;
}

inline bool prefix_gdn_exact_fp32(bool serial, bool paged) {
    return serial || (!paged && prefix_gdn_fp32_opt_in());
}

// Host bytes for one entry's GDN state, shared by snapshot accounting and the
// restore-side size check.
inline size_t prefix_gdn_state_bytes(bool exact, int layers, size_t gdn_l, size_t gdn_rows_l) {
    if (layers <= 0) return 0;
    if (exact) return (size_t)layers * gdn_l * sizeof(float);
    return (size_t)layers * (gdn_l * sizeof(int8_t) + gdn_rows_l * sizeof(float));
}

// Production GDN snapshot shape (30 layers, 32x128 rows, 128-wide keys).
inline size_t prefix_gdn_state_shape_bytes(bool exact) {
    return prefix_gdn_state_bytes(exact, 30, 32ULL * 128ULL * 128ULL, 32ULL * 128ULL);
}

// Dense contiguous batch FP4 KV snapshots are only resumable at a boundary a
// cold prefill of the full prompt would also hit: a full pf_chunk or, when GDN
// checkpointing is enabled, an interval split (interval splits are absolute).
// A checkpoint-relative boundary (resume offset + k * pf_chunk) is not assumed.
inline bool prefix_partial_batch_reuse_safe(int P, int N, int prefill_chunk, int checkpoint_interval) {
    if (P >= N) return P == N; // exact prompt reuse is preserved
    if (P <= 0) return false;
    if (prefill_chunk > 0 && P % prefill_chunk == 0) return true;
    return checkpoint_interval > 0 && P % checkpoint_interval == 0;
}

inline void gdn_quantize_row_f32_to_q8(const float* row, int8_t* qrow, float* scale) {
    float amax = 0.0f;
    for (int k = 0; k < 128; ++k) {
        const float a = std::fabs(row[k]);
        if (a > amax) amax = a;
    }
    const float sc = amax / 127.0f;
    *scale = sc;
    if (sc > 0.0f) {
        const float inv = 127.0f / amax;
        for (int k = 0; k < 128; ++k) {
            int v = (int)std::lrintf(row[k] * inv);
            if (v > 127) v = 127;
            else if (v < -127) v = -127;
            qrow[k] = static_cast<int8_t>(v);
        }
    } else {
        std::memset(qrow, 0, 128);
    }
}

inline void gdn_dequantize_row_q8_to_f32(const int8_t* qrow, float scale, float* row) {
    for (int k = 0; k < 128; ++k) row[k] = static_cast<float>(qrow[k]) * scale;
}

// Tiny i64->i32 argmax narrowing helper for T=0 tree verify fast-path (100% CUDA-Graph-safe)
__global__ void __launch_bounds__(256) k_i64_to_i32_iq(
    const int64_t* __restrict__ src,
    int32_t* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] = static_cast<int32_t>(src[i]);
}

// The engine state below needs the full CUDA/cuBLAS build context. The slot-view
// helpers above are host-only and are compiled alone by tests/test_qsa_slots.cu.
#ifndef ZAKO_QSA_SLOT_VIEWS_ONLY

#include "fp8_weight_cache.hpp"
#include "kernels_iq_replayssm.cuh"
#include "kernels_iq_dflash_tree.cuh"

struct Qwen4IQEngine {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas_h = nullptr;
    void* d_cublas_ws = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    cublasLtMatmulDesc_t lt_fp8_op_desc = nullptr;
    void* d_lt_ws = nullptr;
    size_t lt_ws_bytes = 0;
    struct CachedWeight {
        GMat source;
        uint8_t* data;
        float* scale;
    };
    uint8_t* d_fp8_weight_cache = nullptr;
    std::unordered_map<const GMat*, CachedWeight> fp8_weights;
    void convert_fp8_weight(const GMat& W, uint8_t* dst, float* scale);
    float* d_fp8_w_scale = nullptr;
    float* d_fp8_x_scale = nullptr;
    uint32_t* d_fp8_w_amax_u32 = nullptr;
    uint32_t* d_fp8_x_amax_u32 = nullptr;
    bool apx_fp8_prefill = false;
    bool fp8_x_valid = false;
    int max_moe_tiles = 1024;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> lt_fp8_algo_cache;
    int max_seq = 262144;
    int max_groups = 65536;
    bool kv_in_uva = false;
    int kv_mode = 1; // 0=BF16, 1=INT8, 2=INT4, 3=FP4(E2M1)
    bool keep_l0_k = false; // KeepL0 (arXiv:2612.38796): store q==0 K in BF16
    int pf_chunk = 256;
    int max_verify_T = 8;
    int df_verify_T = 4;
    int df_verify_graph_T = 4;
    bool df_verify_T_explicit = false;
    bool use_hybridspec_adaptive = false;
    bool use_fused_gdn_commit = true;
    bool use_gdn_state_bf16 = false;
    bool use_replayssm_gdn = q4iq::zako_replayssm_gdn_enabled();
    bool replayssm_alloc_failed = false;
    q4iq::ReplaySsmRingState<q4iq::REPLAYSSM_DEFAULT_L> replayssm_ring;
    int cur_bound_lane = 0;
    zako::AdaptiveSpecController adaptive_spec_ctrl;
    int idx_batch = 64;
    bool use_s8tc_packed = false;
    bool use_nvfp4_moe = false;   // Opt-in Blackwell (sm_120a/121a) NVFP4 E2M1xE2M1 MoE MMA (ZAKO_NVFP4_MOE=1)
    bool disable_wy = false;
    bool has_dflash = false;
    bool has_cvec   = false;
    float cvec_scale_mult = 1.0f;
    int df_vocab_limit = VOCAB_SIZE;
    int gpu_sm_count = 0;
    int gpu_sm_major = 0;

    // Weight storage slabs
    uint8_t* d_dense_slab   = nullptr;
    uint8_t* d_dense_s8tc   = nullptr; // Wave 4: 16x32 coalesced INT8-TC packed dense weights!
    uint8_t* d_df_lm_q4     = nullptr; // Wave 4: on-GPU Q4_0 s8tc_packed DFlash2 LM-head (272.8 MiB)
    uint8_t* d_exp_vram     = nullptr;
    uint8_t* h_exp_uva      = nullptr; // zero-copy UVA pinned RAM (cold experts on 12GB 4070)
    uint8_t* d_exp_uva_dev  = nullptr;
    uint8_t* d_exp_stage    = nullptr; // VRAM staging slab (prefill H2D stage + Wave 65 idle-slab decode hot-expert cache!)
    size_t   exp_stage_cap  = 0;
    struct StageCacheSlot { int layer; int exp; size_t off; };
    std::vector<StageCacheSlot> stage_cache_slots;
    std::vector<int> stage_slot_of = std::vector<int>(NUM_LAYERS * NUM_EXPERTS, -1);
    std::vector<std::pair<int, int>> stage_promo_q;
    size_t   stage_rr = 0;
    uint8_t* h_swap_bounce = nullptr;
    size_t   swap_bounce_cap = 0;
    // Async cold-expert backup ring (ZAKO_EXPERT_BACKUP_MIB, default 1024 MiB)
    uint8_t* h_cold_backup_pool = nullptr;
    size_t   cold_backup_pool_cap = 0;
    bw_contract::ColdExpertBackupRing cold_backup_ring;
    cudaEvent_t ev_cold_backup_done = nullptr;
    bool     cold_backup_inflight = false;
    std::vector<uint32_t> h_exp_short = std::vector<uint32_t>(NUM_LAYERS * NUM_EXPERTS, 0);
    uint64_t rebalance_epoch = 0;
    std::vector<std::pair<int, int>> expert_init_order;
    bool     stage_cache_active = false;
    bool     use_stage_decode_cache = true;
    cudaStream_t exp_copy_stream = nullptr;
    cudaStream_t ckpt_copy_stream = nullptr;
    cudaEvent_t  ckpt_ready_ev   = nullptr;
    cudaEvent_t  ckpt_copied_ev  = nullptr;
    float*       h_ckpt_gdn_stage = nullptr;
    cudaStream_t uva_pf_stream   = nullptr; // Dedicated non-blocking stream for CUDA-Graph-safe UVA->L2 prefetch
    cudaEvent_t  ev_stage_done   = nullptr;
    cudaEvent_t  ev_moe_done     = nullptr;
    cudaEvent_t  ev_sh_done      = nullptr;
    cudaEvent_t  ev_uva_pf       = nullptr;
    cudaEvent_t  ev_uva_pf_done  = nullptr;
    cudaEvent_t  ev_pf_h2d_done[2]{};
    cudaStream_t indexer_stream  = nullptr;
    cudaEvent_t  ev_idx_start    = nullptr;
    cudaEvent_t  ev_idx_done     = nullptr;
    bool use_indexer_stream      = true;
    bool use_async_pf_stage      = true;
    bool use_uva_prefetch        = true;
    int  vram_budget_mb          = 0;       // Optional --vram-budget / --vram-target-mib override (MiB)
    bool use_dynamic_residency   = true;
    bool     use_class_lru = false;
    bw_contract::ClassLruTracker class_lru;
    bool use_cpu_cold_moe        = true;
    bool use_adaptive_spec       = true;
    bool use_conf_spec           = true;
    std::vector<uint32_t> h_exp_hist = std::vector<uint32_t>(NUM_LAYERS * NUM_EXPERTS, 0);
    std::vector<float>    h_exp_ewma = std::vector<float>(NUM_LAYERS * NUM_EXPERTS, 0.0f);
    bw_contract::AllocationLedger alloc_ledger;

    template <typename T>
    void vram_alloc(T** ptr, size_t bytes, const char* tag) {
        char err[256] = {};
        if (!alloc_ledger.check_before_alloc(bytes, true, tag, err, sizeof(err))) {
            fprintf(stderr, "%s\n", err);
            alloc_ledger.print_summary(stderr);
            std::exit(1);
        }
        CUDA_CHECK(cudaMalloc(ptr, bytes));
        alloc_ledger.record_alloc((void*)(*ptr), bytes, true, tag);
    }

    void vram_free(void* ptr) {
        if (!ptr) return;
        alloc_ledger.record_free(ptr, true);
        CUDA_CHECK(cudaFree(ptr));
    }

    template <typename T>
    void pinned_alloc(T** ptr, size_t bytes, unsigned int flags, const char* tag) {
        char err[256] = {};
        if (!alloc_ledger.check_before_alloc(bytes, false, tag, err, sizeof(err))) {
            fprintf(stderr, "%s\n", err);
            alloc_ledger.print_summary(stderr);
            std::exit(1);
        }
        CUDA_CHECK(cudaHostAlloc(ptr, bytes, flags));
        alloc_ledger.record_alloc((void*)(*ptr), bytes, false, tag);
    }

    void pinned_free(void* ptr) {
        if (!ptr) return;
        alloc_ledger.record_free(ptr, false);
        CUDA_CHECK(cudaFreeHost(ptr));
    }
    bw_contract::HardwareProfile hw_profile = bw_contract::HardwareProfile::rtx3050_6gb();
    int  cpu_cold_threads        = bw_contract::MemoryBudgetContract::MAX_CPU_THREADS_HARD;
    int  gpu_cold_pct            = -1; // -1 = auto (35% when max_slots > 1, else 0%)
    int*         h_cold_topk_ids = nullptr; // [16 * 8]
    int*         d_cold_topk_ids = nullptr; // mapped device ptr
    float*       h_cold_topk_w   = nullptr; // [16 * 8]
    float*       d_cold_topk_w   = nullptr; // mapped device ptr
    block_q8_1*  h_cold_x_q8     = nullptr; // [16 * 64]
    block_q8_1*  d_cold_x_q8     = nullptr; // mapped device ptr
    float*       h_cold_part8    = nullptr; // [16 * 8 * 2048]
    float*       h_cold_packed   = nullptr; // [16 * 8 * 2048]
    float*       d_cold_packed   = nullptr; // [16 * 8 * 2048]
    int*         h_cold_dst_idx  = nullptr; // [16 * 8]
    int*         d_cold_dst_idx  = nullptr; // [16 * 8]
    float*       h_cold_x_f32    = nullptr; // [16 * 2048] for native LAMQ CPU cold
    float*       d_cold_x_f32    = nullptr; // mapped device ptr

    // Native LookAtMyQuant (LAMQ) rtr3/rtr4 + switchable router mode
    static constexpr int LAMQ_CHUNK_B = 2048;
    uint8_t* d_phase_arena = nullptr;
    size_t   phase_arena_bytes = 0;
    bool use_lamq = false;
    std::string lamq_experts_path;
    std::string lamq_meta_path;
    std::string lamq_router_mode = "sweetspot";
    std::vector<float> h_lamq_lut3, h_lamq_lut4, h_lamq_gu_s_in;
    std::vector<uint8_t> h_lamq_ram_mask;
    std::vector<lamq::LamqExpEntry> h_lamq_entries;
    size_t lamq_max_blob_bytes = 0;
    uint8_t* d_nvme_exp_data_dev = nullptr;
    const uint8_t** h_lamq_ptrs_pinned = nullptr;
    const uint8_t** d_lamq_miss_ptrs = nullptr;
    const uint8_t** h_lamq_miss_ptrs_pinned = nullptr;
    int h_lamq_miss_prev_eids[NUM_LAYERS][NUM_EXPERTS]{};
    int h_lamq_miss_prev_cnt[NUM_LAYERS]{};
    bool use_nvme_overlap = true;
    float *d_lamq_lut3 = nullptr, *d_lamq_lut4 = nullptr, *d_lamq_gu_s_in = nullptr;
    float *d_lamq_xr_gu = nullptr, *d_lamq_gu_y = nullptr, *d_lamq_xr_dn = nullptr, *d_lamq_dn_y = nullptr;
    int   *d_lamq_grp_eids = nullptr, *d_lamq_grp_counts = nullptr, *d_lamq_grp_slots = nullptr, *d_lamq_num_groups = nullptr;
    inline size_t exp_blob_bytes(int l, int e) const {
        return use_lamq ? (size_t)h_lamq_entries[(size_t)l * NUM_EXPERTS + e].nbytes : layers[l].blob_bytes;
    }

    // Wave 62 + Wave 115 + Wave 118: Multi-user continuous batching slots + Shared Two-Tier Paged KV Pool
    static constexpr int MAX_BATCH_SLOTS = 32;
    static constexpr int KV_PAGE_TOKENS = 256;
    static constexpr int kMaxPhysPages = 32768;
    int max_slots = 1;
    int max_parked_slots = 0;
    int total_slots = 1;
    int slot_max_seq = 262144;
    int cur_kv_base = 0;
    bool use_paged_kv = true;
    int kv_num_pages = 0;
    int kv_vram_pages_allocated = 0;
    int cur_paged_slot = -1;
    int* h_kv_page_table_mapped = nullptr; // [total_slots * kv_num_pages] mapped pinned host ptr
    int* d_kv_page_table = nullptr;        // device alias of h_kv_page_table_mapped
    zako_kv::PagedKvPool kv_pool;
    zako_kv::RadixKvTree radix_kv{KV_PAGE_TOKENS};
    bool radix_telemetry_enabled = false;
    zako_kv::ParkedSlotScheduler slot_scheduler;
    void**  h_k_page_ptrs[NUM_QSA_LAYERS]{};
    void**  h_v_page_ptrs[NUM_QSA_LAYERS]{};
    half**  h_ks_page_ptrs[NUM_QSA_LAYERS]{};
    half**  h_vs_page_ptrs[NUM_QSA_LAYERS]{};
    void**  d_k_page_ptrs[NUM_QSA_LAYERS]{};
    void**  d_v_page_ptrs[NUM_QSA_LAYERS]{};
    half**  d_ks_page_ptrs[NUM_QSA_LAYERS]{};
    half**  d_vs_page_ptrs[NUM_QSA_LAYERS]{};
    std::vector<void*> kv_host_slabs_owned;
    struct DynamicKvSlab {
        void* data_ptr = nullptr;
        void* scales_ptr = nullptr;
        bool is_async_vram = false;
    };
    std::unordered_map<int32_t, DynamicKvSlab> kv_dynamic_slabs_owned;
    bool kv_dynamic_uses_async_pool = false;
    std::vector<int> slot_kv_reserved_pages;

    ~Qwen4IQEngine() {
        shexp_lora.release();
        for (auto& kv : kv_dynamic_slabs_owned) {
            if (kv.second.is_async_vram) {
                if (kv.second.data_ptr) cudaFreeAsync(kv.second.data_ptr, stream);
                if (kv.second.scales_ptr) cudaFreeAsync(kv.second.scales_ptr, stream);
            } else {
                if (kv.second.data_ptr) cudaFreeHost(kv.second.data_ptr);
                if (kv.second.scales_ptr) cudaFreeHost(kv.second.scales_ptr);
            }
        }
        kv_dynamic_slabs_owned.clear();
        for (void* p : kv_host_slabs_owned) {
            if (p) cudaFreeHost(p);
        }
        kv_host_slabs_owned.clear();
        for (int q = 0; q < NUM_QSA_LAYERS; ++q) {
            if (h_k_page_ptrs[q])  { cudaFreeHost(h_k_page_ptrs[q]);  h_k_page_ptrs[q] = nullptr; }
            if (h_v_page_ptrs[q])  { cudaFreeHost(h_v_page_ptrs[q]);  h_v_page_ptrs[q] = nullptr; }
            if (h_ks_page_ptrs[q]) { cudaFreeHost(h_ks_page_ptrs[q]); h_ks_page_ptrs[q] = nullptr; }
            if (h_vs_page_ptrs[q]) { cudaFreeHost(h_vs_page_ptrs[q]); h_vs_page_ptrs[q] = nullptr; }
        }
        if (h_kv_page_table_mapped) {
            cudaFreeHost(h_kv_page_table_mapped);
            h_kv_page_table_mapped = nullptr;
            d_kv_page_table = nullptr;
        }
        if (lt_fp8_op_desc) { cublasLtMatmulDescDestroy(lt_fp8_op_desc); lt_fp8_op_desc = nullptr; }
        if (cublas_lt)      { cublasLtDestroy(cublas_lt);                cublas_lt = nullptr; }
        if (d_gdn_commit_desc) {
            q4iq::ReplaySsmRegistry::instance().unbind(d_gdn_commit_desc);
        }
        replayssm_ring.destroy();
        if (d_gdn_state_bf16_ptrs) {
            cudaFree(d_gdn_state_bf16_ptrs);
            d_gdn_state_bf16_ptrs = nullptr;
        }
        for (int i = 0; i < 30; ++i) {
            if (h_gdn_state_bf16_mapped[i]) {
                cudaFreeHost(h_gdn_state_bf16_mapped[i]);
                h_gdn_state_bf16_mapped[i] = nullptr;
                d_gdn_state_bf16_all[i] = nullptr;
            } else if (d_gdn_state_bf16_all[i]) {
                cudaFree(d_gdn_state_bf16_all[i]);
                d_gdn_state_bf16_all[i] = nullptr;
            }
        }
        auto clr_g = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
        for (int i = 0; i < BATCH_CG_N; ++i) {
            clr_g(graph_batch_decode[i]);
            clr_g(graph_batch_decode_topk32[i]);
            clr_g(graph_batch_ple_l0[i]);
            clr_g(graph_batch_ple_tail[i]);
            clr_g(graph_batch_ple_tail_topk32[i]);
        }
        for (auto& kv : graph_batch_verify_fwd)    if (kv.second) cudaGraphExecDestroy(kv.second);
        graph_batch_verify_fwd.clear();
        for (auto& kv : graph_batch_verify_commit) if (kv.second) cudaGraphExecDestroy(kv.second);
        graph_batch_verify_commit.clear();
        for (auto& kv : graph_batch_df_commit)     if (kv.second) cudaGraphExecDestroy(kv.second);
        graph_batch_df_commit.clear();
        vram_free(d_fp8_weight_cache);
        clr_g(graph_df_draft_tree);
        for (int s = 0; s < MAX_BATCH_SLOTS; ++s) clr_g(graph_df_draft_tree_slot[s]);
        if (d_tree_plans)           { cudaFree(d_tree_plans);           d_tree_plans = nullptr; }
        if (d_tree_parent)          { cudaFree(d_tree_parent);          d_tree_parent = nullptr; }
        if (d_tree_depth)           { cudaFree(d_tree_depth);           d_tree_depth = nullptr; }
        if (d_tree_anc_mask)        { cudaFree(d_tree_anc_mask);        d_tree_anc_mask = nullptr; }
        if (d_tree_rope_pos)        { cudaFree(d_tree_rope_pos);        d_tree_rope_pos = nullptr; }
        if (d_tree_argmax_i32)      { cudaFree(d_tree_argmax_i32);      d_tree_argmax_i32 = nullptr; }
        if (d_tree_acc_nodes)       { cudaFree(d_tree_acc_nodes);       d_tree_acc_nodes = nullptr; }
        if (d_tree_acc_toks)        { cudaFree(d_tree_acc_toks);        d_tree_acc_toks = nullptr; }
        if (d_tree_n_acc)           { cudaFree(d_tree_n_acc);           d_tree_n_acc = nullptr; }
        if (d_tree_vparams)         { cudaFree(d_tree_vparams);         d_tree_vparams = nullptr; }
        if (d_tree_rng)             { cudaFree(d_tree_rng);             d_tree_rng = nullptr; }
        if (d_tree_slot_base_pos)   { cudaFree(d_tree_slot_base_pos);   d_tree_slot_base_pos = nullptr; }
        if (d_tree_slot_kv_base)    { cudaFree(d_tree_slot_kv_base);    d_tree_slot_kv_base = nullptr; }
        if (h_tree_acc_nodes)       { cudaFreeHost(h_tree_acc_nodes);   h_tree_acc_nodes = nullptr; }
        if (h_tree_acc_toks)        { cudaFreeHost(h_tree_acc_toks);    h_tree_acc_toks = nullptr; }
        if (h_tree_n_acc)           { cudaFreeHost(h_tree_n_acc);       h_tree_n_acc = nullptr; }
        if (h_tree_vparams)         { cudaFreeHost(h_tree_vparams);     h_tree_vparams = nullptr; }
        if (h_tree_rng)             { cudaFreeHost(h_tree_rng);         h_tree_rng = nullptr; }
        if (h_tree_slot_base_pos)   { cudaFreeHost(h_tree_slot_base_pos); h_tree_slot_base_pos = nullptr; }
        if (h_tree_slot_kv_base)    { cudaFreeHost(h_tree_slot_kv_base);  h_tree_slot_kv_base = nullptr; }
        if (d_qsa_k_caches)         { cudaFree(d_qsa_k_caches);         d_qsa_k_caches = nullptr; }
        if (d_qsa_v_caches)         { cudaFree(d_qsa_v_caches);         d_qsa_v_caches = nullptr; }
        if (d_qsa_k_scales)         { cudaFree(d_qsa_k_scales);         d_qsa_k_scales = nullptr; }
        if (d_qsa_v_scales)         { cudaFree(d_qsa_v_scales);         d_qsa_v_scales = nullptr; }
        if (d_qsa_k_page_ptrs_all)  { cudaFree(d_qsa_k_page_ptrs_all);  d_qsa_k_page_ptrs_all = nullptr; }
        if (d_qsa_v_page_ptrs_all)  { cudaFree(d_qsa_v_page_ptrs_all);  d_qsa_v_page_ptrs_all = nullptr; }
        if (d_qsa_ks_page_ptrs_all) { cudaFree(d_qsa_ks_page_ptrs_all); d_qsa_ks_page_ptrs_all = nullptr; }
        if (d_qsa_vs_page_ptrs_all) { cudaFree(d_qsa_vs_page_ptrs_all); d_qsa_vs_page_ptrs_all = nullptr; }
        if (d_idx_slot_arena) { vram_free(d_idx_slot_arena); d_idx_slot_arena = nullptr; }
    }
    int64_t*       d_ple_prev_all = nullptr;
    __nv_bfloat16* d_ple_conv_state_all = nullptr;
    float*         d_gdn_state_all[30]{};
    __nv_bfloat16* d_gdn_state_bf16_all[30]{};
    void*          h_gdn_state_bf16_mapped[30]{};
    float*         d_gdn_conv_state_all[30]{};
    int*           d_batch_slots    = nullptr; // [256] per-token slot id
    int*           d_batch_pos         = nullptr; // [256] per-token pos
    int*           d_batch_mrope_delta = nullptr; // [256] per-token M-RoPE decode delta
    int*           d_batch_kv_base  = nullptr; // [256] per-token kv_base
    int*           d_batch_slot_ids = nullptr; // [MAX_BATCH_SLOTS] unique slot ids for B_slots
    int*           d_batch_n_acc    = nullptr; // [MAX_BATCH_SLOTS] accepted counts per slot for batched verify commit
    int            batch_verify_vt  = 1;       // >1 during batched multi-slot DFlash2 verify
    size_t dyn_residency_steps   = 0;
    uint8_t* h_embed_uva    = nullptr; // zero-copy UVA pinned RAM for token_embd on <=16GB GPUs
    const __nv_bfloat16* d_embed = nullptr;
    // Wave 65B: On-demand embed_tokens (16 MiB hot-token cache, saves 0.95 GiB pinned RAM!)
    bool     embed_on_demand = true;
    int      embed_fd        = -1;
    uint64_t embed_file_off  = 0;
    size_t   embed_row_bytes = 0;
    uint32_t embed_gtype     = 0;
    static constexpr size_t EMB_CACHE_BITS  = 15; // Wave 85: 32,768 slots * 4,104 B = 128.0 MiB
    static constexpr size_t EMB_CACHE_SLOTS = (1ULL << EMB_CACHE_BITS);
    struct EmbCacheEntry { int64_t tok; __nv_bfloat16 vals[HIDDEN_SIZE]; };
    std::vector<EmbCacheEntry> emb_cache;
    __nv_bfloat16* h_embed_hyper_tmp = nullptr; // [512, 8192] pinned (8 MiB)
    __nv_bfloat16* h_embed_hyper_pf_alt = nullptr; // Wave 113: double-buffered prefill embed (8 MiB)
    __nv_bfloat16* h_df_anchor_emb   = nullptr; // [2048] pinned (4 KB)
    __nv_bfloat16* d_df_mask7        = nullptr; // [7, 2048] VRAM (28 KB)
    struct PinnedStepIO { StepIn in; StepIn batch_in[MAX_BATCH_SLOTS]; StepOut out; int64_t draft_blk[256]; int64_t verify_ids[256]; float df_probs[8]; int64_t df_q_ids[7 * 16]; float df_q_probs[7 * 16]; float lm_top32_v[256 * 32]; int32_t lm_top32_i[256 * 32]; int64_t batch_toks[MAX_BATCH_SLOTS]; int batch_slots[MAX_BATCH_SLOTS]; int batch_pos[MAX_BATCH_SLOTS]; int batch_kv_base[MAX_BATCH_SLOTS]; int batch_mrope_delta[MAX_BATCH_SLOTS]; int64_t batch_out_ids[MAX_BATCH_SLOTS]; int batch_flat_slots[256]; int batch_flat_pos[256]; int batch_flat_kv_base[256]; int batch_flat_mrope_delta[256]; int batch_slot_ids[MAX_BATCH_SLOTS]; int batch_n_acc[MAX_BATCH_SLOTS]; int df_commit_src_rows[256]; int df_commit_lanes[256]; int df_commit_pos[256]; };
    float*   d_lm_top32_v = nullptr;
    int*     d_lm_top32_i = nullptr;
    PinnedStepIO* h_io = nullptr;
    StepIn*  d_step_in  = nullptr;
    StepOut* d_step_out = nullptr;
    uint8_t* d_df_slab      = nullptr;
    uint8_t* h_df_cb_uva    = nullptr; // zero-copy UVA for pred_cb + succ_cb (0 MiB VRAM!)
    const __nv_bfloat16 *d_df_pred_cb = nullptr, *d_df_succ_cb = nullptr;

    // Zero-copy UVA PLE IQ4_NL table (11.52 GB host pinned RAM)
    uint8_t* h_ple_uva      = nullptr;
    const block_iq4_nl* d_ple_tbl = nullptr;
    // Wave 65: Hard <= 15 GiB Host RAM cap via on-demand pread() PLE + hot-row cache (IQ4_NL & Q5_1)
    int      ram_cap_mb     = bw_contract::MemoryBudgetContract::MAX_RAM_CAP_MB_HARD;
    bool     ple_on_demand  = true;
    int      ple_fd         = -1;
    bool     ple_direct_io  = false;
    bool     embed_direct_io = false;
    uint64_t ple_file_off   = 0;
    uint64_t ple_file_bytes = 0;
    bw_contract::PleCodec ple_codec = bw_contract::PleCodec::iq4_nl();
    // Wave 66: Built-in per-layer critical-path profiler (BW_PROFILE_LAYERS=1)
    int      profile_layers = 0;
    FILE*    route_trace_fp = nullptr;
    FILE*    df_trace_fp    = nullptr;
    uint32_t route_trace_step = 0;
    bool     profile_roofline = false;
    uint64_t prof_steps = 0;
    double prof_embed_ms = 0, prof_ple_ms = 0, prof_attn_ms = 0, prof_router_ms = 0;
    double prof_gdn_ms = 0, prof_qsa_idx_ms = 0, prof_qsa_attn_ms = 0, prof_nvme_ms = 0;
    uint64_t prof_nvme_misses = 0;
    double prof_gpu_moe_ms = 0, prof_cold_d2h_ms = 0, prof_cold_avx_ms = 0, prof_cold_h2d_ms = 0;
    double prof_combine_ms = 0, prof_lm_ms = 0, prof_total_ms = 0;
    uint64_t prof_cold_exps_total = 0, prof_hot_exps_total = 0;
    uint64_t prof_uniq_cold_total = 0, prof_cold_bytes_total = 0;
    uint64_t step_uniq_cold = 0, step_cold_bytes = 0, step_cold_assign = 0, step_tot_assign = 0;

    static ssize_t pread_exact(int fd, void* dst, size_t len, uint64_t foff, bool use_dio) {
        auto pread_loop = [fd](void* buf, size_t nbytes, uint64_t off) -> ssize_t {
            size_t total = 0;
            while (total < nbytes) {
                ssize_t r = ::pread(fd, static_cast<uint8_t*>(buf) + total,
                                    nbytes - total, static_cast<off_t>(off + total));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    return -1;
                }
                if (r == 0) break;
                total += static_cast<size_t>(r);
            }
            return static_cast<ssize_t>(total);
        };
        if (!use_dio) return pread_loop(dst, len, foff);
        constexpr uint64_t ALIGN = 4096;
        uint64_t a_off = foff & ~(ALIGN - 1);
        size_t head = (size_t)(foff - a_off);
        size_t a_len = (head + len + ALIGN - 1) & ~(ALIGN - 1);
        struct alignas(4096) DioBuf { uint8_t b[16384]; };
        static thread_local DioBuf dio_buf_s;
        uint8_t* dio_buf = dio_buf_s.b;
        if (a_len <= sizeof(dio_buf_s.b)) {
            ssize_t got = pread_loop(dio_buf, a_len, a_off);
            if (got >= (ssize_t)(head + len)) {
                memcpy(dst, dio_buf + head, len);
                return (ssize_t)len;
            }
            return -1;
        }
        return pread_loop(dst, len, foff);
    }
    int64_t  h_ple_mult[3]  = {};
    int64_t  h_ple_offs[16] = {};
    int64_t  h_ple_vsz[16]  = {};
    // Wave 73: Tier-4 NVMe O_DIRECT cold-expert offloading + 256-slot (432 MiB) aligned cache
    int      nvme_cold_pct  = -1; // -1 = dynamic RAM-budget auto-partitioning for <10 GiB host RAM
    int      exp_direct_fd  = -1;
    bool     exp_direct_io  = false;
    static constexpr size_t NVME_EXP_SETS  = 64;
    static constexpr size_t NVME_EXP_WAYS  = 8;
    static constexpr size_t NVME_EXP_SLOTS = NVME_EXP_SETS * NVME_EXP_WAYS; // 512 slots (~864 MiB), 8-way Clock
    std::array<uint8_t, NVME_EXP_SETS> nvme_set_rr{};
    struct NvmeExpSlot { int32_t layer = -1; int32_t exp = -1; uint8_t ref = 0; };
    std::vector<NvmeExpSlot> nvme_exp_slots;
    uint8_t* nvme_exp_data  = nullptr;
    size_t   nvme_slot_bytes = 0;
    uint8_t* nvme_dio_tmp   = nullptr;
    size_t   nvme_dio_cap   = 0;
    uint64_t nvme_exp_misses = 0;
    static constexpr size_t PLE_CACHE_BITS  = 21; // Wave 85: 2,097,152 slots * 104 B = 208.0 MiB (fits IQ4_NL & Q5_1)
    static constexpr size_t PLE_CACHE_SLOTS = (1ULL << PLE_CACHE_BITS);
    struct PleCacheEntry { int64_t row; uint8_t raw[bw_contract::PleCodec::MAX_ROW_BYTES]; };
    std::vector<PleCacheEntry> ple_cache;
    uint64_t ple_cache_misses = 0;
    int64_t*       h_ple_tok_tmp   = nullptr;
    int*           h_ple_slots_tmp = nullptr;
    int64_t*       h_ple_prev_tmp  = nullptr;
    __nv_bfloat16* h_ple_emb_tmp   = nullptr;
    __nv_bfloat16* h_ple_emb_pf_alt = nullptr; // Wave 113: double-buffered prefill PLE (2 MiB)

    // Global tensors
    GMat w_lm_head, w_out_hc_down, w_out_hc_up;
    const float* w_out_hc_norm = nullptr;
    const int64_t *d_ple_mult = nullptr, *d_ple_offs = nullptr, *d_ple_vsz = nullptr;
    GMat w_ple_key, w_ple_val;
    const float *w_ple_nk = nullptr, *w_ple_nq = nullptr, *w_ple_nc = nullptr;
    const __nv_bfloat16* w_ple_conv = nullptr;
    LayerWeightsIQ layers[NUM_LAYERS];

    // Control vector
    float* d_cvec_dirs   = nullptr; // [40, 2048]
    float  h_cvec_scales[NUM_LAYERS]{};

    // DFlash2 weights
    GMat df_fc;
    const __nv_bfloat16 *df_hnorm = nullptr, *df_norm = nullptr, *df_sel_hproj = nullptr;
    DFlashLayerIQ df_layers[DF_NUM_LAYERS];

    // Persistent States
    int64_t* d_ple_prev = nullptr;        // [2]
    __nv_bfloat16* d_ple_conv_state = nullptr; // [9, 8192]
    float* d_gdn_state[30]{};             // [32, 128, 128]
    float* d_gdn_conv_state[30]{};        // [3, 8192]
    __nv_bfloat16* d_gdn_preconv[30]{};   // [max_verify_T, 8192] BF16 (bit-exact!)
    float** d_gdn_conv_ptrs = nullptr;
    __nv_bfloat16** d_gdn_preconv_ptrs = nullptr;
    __nv_bfloat16** d_gdn_state_bf16_ptrs = nullptr;
    float* d_gdn_ba_save[30]{};           // [8, 64]
    GdnCommitLayerDesc* d_gdn_commit_desc = nullptr; // [30] fused single-launch GDN commit descriptors

    // KV Cache (10 QSA layers)
    void* d_k_cache[NUM_QSA_LAYERS]{};
    void* d_v_cache[NUM_QSA_LAYERS]{};
    half* d_k_scales[NUM_QSA_LAYERS]{};
    half* d_v_scales[NUM_QSA_LAYERS]{};
    int8_t* d_idx_k_grp[NUM_QSA_LAYERS]{};
    float*  d_idx_k_sc[NUM_QSA_LAYERS]{};
    __nv_bfloat16* d_idx_tail[NUM_QSA_LAYERS]{};      // [3, 128]
    __nv_bfloat16* d_idx_raw_save[NUM_QSA_LAYERS]{};  // slot 0 verify scratch
    uint8_t* d_idx_slot_arena = nullptr;              // layers * request slots
    QsaSlotConfig idx_slot_cfg{};                     // arena geometry
    QsaSlotLayout idx_slot_layout{};
    size_t idx_slot_arena_bytes = 0;

    bool idx_slot_view(int layer, int slot, QsaSlotView* out) const {
        return qsa_slot_view(d_idx_slot_arena, idx_slot_arena_bytes, idx_slot_cfg,
                             layer, slot, out);
    }

    // DFlash2 KV Cache (per-slot circular window 2048: 10 MiB/slot!)
    __nv_bfloat16* d_df_k_cache_all[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_v_cache_all[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_k_cache[DF_NUM_LAYERS]{};
    __nv_bfloat16* d_df_v_cache[DF_NUM_LAYERS]{};
    int            slot_df_ctx_len[MAX_BATCH_SLOTS]{};
    bool           slot_df_valid[MAX_BATCH_SLOTS]{};
    bool           slot_gdn_bf16_dirty[MAX_BATCH_SLOTS]{};
    bool           slot_gdn_fp32_dirty[MAX_BATCH_SLOTS]{};
    inline void ensure_slot_gdn_bf16(int lane);
    inline void ensure_slot_gdn_fp32(int lane);
    static bool replayssm_ledger_check(void* ctx, size_t bytes, const char* tag, char* err, size_t err_cap) {
        return static_cast<bw_contract::AllocationLedger*>(ctx)->check_before_alloc(bytes, true, tag, err, err_cap);
    }
    static void replayssm_ledger_record(void* ctx, void* ptr, size_t bytes, const char* tag) {
        static_cast<bw_contract::AllocationLedger*>(ctx)->record_alloc(ptr, bytes, true, tag);
    }
    static void replayssm_ledger_release(void* ctx, void* ptr) {
        static_cast<bw_contract::AllocationLedger*>(ctx)->record_free(ptr, true);
    }
    inline bool replayssm_ready() const {
        return use_replayssm_gdn && !replayssm_alloc_failed &&
               replayssm_ring.d_ring_len != nullptr &&
               replayssm_ring.max_slots == max_slots &&
               d_gdn_commit_desc != nullptr &&
               d_gdn_conv_state_all[0] != nullptr;
    }
    inline bool ensure_replayssm_ring() {
        if (!use_replayssm_gdn || replayssm_alloc_failed) return false;
        if (max_slots <= 1 || !d_gdn_commit_desc || !d_gdn_conv_state_all[0]) return false;
        if (replayssm_ring.d_ring_len != nullptr) {
            if (replayssm_ring.max_slots == max_slots) return true;
            // Never shrink the ring below live lanes; a grow is only safe while idle.
            if (max_slots < replayssm_ring.max_slots || slot_scheduler.active_count() > 0) return false;
        }
        if (in_graph_capture) return false;
        q4iq::ReplaySsmLedgerSink ring_ledger{
            &alloc_ledger, replayssm_ledger_check, replayssm_ledger_record, replayssm_ledger_release};
        cudaError_t err = replayssm_ring.allocate(max_slots, 30, ring_ledger);
        if (err != cudaSuccess) {
            replayssm_alloc_failed = true;
            fprintf(stderr, "[ReplaySSM] Lazy ring allocation failed (%s); falling back to fused GDN commit\n",
                    cudaGetErrorString(err));
            return false;
        }
        q4iq::ReplaySsmRegistry::instance().bind(
            d_gdn_commit_desc, replayssm_ring.view(), d_gdn_conv_state_all[0], true);
        fprintf(stderr, "[ReplaySSM] Enabled GDN ring buffer (L=%d, max_slots=%d, %.1f MiB, bf16_ckpt=%d)\n",
                q4iq::REPLAYSSM_DEFAULT_L, max_slots,
                (double)q4iq::ReplaySsmRingState<q4iq::REPLAYSSM_DEFAULT_L>::total_bytes(max_slots, 30) / (1024.0 * 1024.0),
                (use_gdn_state_bf16 && d_gdn_state_bf16_ptrs != nullptr) ? 1 : 0);
        return true;
    }
    cudaGraphExec_t graph_df_draft_slot[MAX_BATCH_SLOTS]{};

    // Scratch / Activations (sized for pf_chunk = 256!)
    int64_t* d_tok_ids    = nullptr; // [pf_chunk]
    int64_t* d_out_ids    = nullptr; // [8]
    int*     d_pos        = nullptr; // [1]
    int*     d_df_ctx_len = nullptr; // [1]
    __nv_bfloat16 *d_hyper = nullptr, *d_normed = nullptr, *d_hc_down = nullptr, *d_hc_up = nullptr, *d_mixed = nullptr;
    float *d_hc_down_inj_f32 = nullptr, *d_inj_w = nullptr;
    block_q8_1 *d_q8_8192 = nullptr, *d_q8_256 = nullptr, *d_q8_2048 = nullptr, *d_q8_4096 = nullptr, *d_q8_512 = nullptr;

    __nv_bfloat16 *d_ple_emb = nullptr, *d_ple_k = nullptr, *d_ple_kn = nullptr, *d_ple_qn = nullptr, *d_ple_v = nullptr;
    __nv_bfloat16 *d_ple_gv = nullptr, *d_ple_gvn = nullptr;

    __nv_bfloat16 *d_gdn_qkvz = nullptr, *d_gdn_core = nullptr, *d_block_out = nullptr;
    float* d_gdn_ba_f32 = nullptr;

    __nv_bfloat16 *d_q_raw = nullptr, *d_k_raw = nullptr, *d_v_raw = nullptr, *d_idx_qk = nullptr;
    __nv_bfloat16 *d_q_rot = nullptr, *d_q_gate = nullptr, *d_attn_out = nullptr;
    int8_t* d_idx_q_s8 = nullptr;
    float*  d_idx_q_sc = nullptr;
    float*  d_qsa_scores = nullptr; // [max_b_scores, max_groups]
    int*    d_qsa_topk   = nullptr; // [pf_chunk, 512]
    // Wave 5: Zero-Extra-VRAM Union-KV Staging for UVA INT4 KV (carved from Phase 2b arena tail)
    bool     use_kv_stage      = true;
    bool     use_kv_prefetch_lookahead = false;
    int      kv_stage_max_groups = 0;
    int      kv_stage_max_qt   = 0;
    uint8_t* d_kv_stage_k      = nullptr;
    uint8_t* d_kv_stage_v      = nullptr;
    half*    d_kv_stage_ks     = nullptr;
    half*    d_kv_stage_vs     = nullptr;
    int*     d_kv_stage_glist  = nullptr;
    int*     d_kv_stage_topk   = nullptr;
    int*     d_kv_stage_gmap   = nullptr; // 256 KiB persistent map (-1 initialized)
    int*     d_kv_stage_num_u  = nullptr; // 4B persistent counter
    float *d_part_O = nullptr, *d_part_m = nullptr, *d_part_l = nullptr;

    float *d_router_logits = nullptr, *d_topk_w = nullptr, *d_moe_part8 = nullptr;
    int   *d_topk_ids = nullptr, *d_exp_cnt = nullptr, *d_exp_off = nullptr, *d_act_exp = nullptr, *d_n_act = nullptr;
    int   *d_sorted_tok = nullptr, *d_sorted_slot = nullptr;
    int   *d_tile_exp = nullptr, *d_tile_start = nullptr, *d_tile_cnt = nullptr, *d_n_tiles = nullptr;
    float *d_hc_part4 = nullptr;
    uint32_t* d_exp_hist = nullptr; // optional [40, 256] frequency profile recorder
    block_q8_1* d_moe_inter_q8 = nullptr;
    __nv_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_act = nullptr, *d_sh_out = nullptr;
    zako_lora::ShExpRank1Lora shexp_lora;
    float* d_sh_gate_f32 = nullptr;

    float* d_lm_part_v = nullptr;
    int*   d_lm_part_i = nullptr;

    // Prefill cuBLAS workspace: W [12288, 2048] (48 MiB) + A_f16 [C, 4096] (8 MiB for 114-TFLOPS FP16-TC prefill!)
    __nv_bfloat16* d_pf_W_bf16 = nullptr;
    half* d_pf_A_f16 = nullptr;

    // Wave 4.5 Chunk-64 Schur-Complement WY Gated DeltaNet prefill workspace (~37.6 MiB at C=1024, 0 MiB on 12GB!)
    __nv_bfloat16 *d_wy_W = nullptr, *d_wy_U = nullptr, *d_wy_Q = nullptr, *d_wy_K = nullptr, *d_wy_Mqk = nullptr;
    float *d_wy_Glast = nullptr, *d_wy_halo = nullptr;

    // DFlash2 scratch
    __nv_bfloat16 *d_df_taps = nullptr, *d_df_ctx_h = nullptr, *d_df_ctx_kv = nullptr;
    __nv_bfloat16 *d_df_x = nullptr, *d_df_xn = nullptr, *d_df_c1 = nullptr, *d_df_coeffs = nullptr;
    __nv_bfloat16 *d_df_qkv = nullptr, *d_df_attn = nullptr, *d_df_o = nullptr, *d_df_gu = nullptr, *d_df_dn = nullptr;
    __nv_bfloat16 *d_df_hproj = nullptr;
    block_q8_1 *d_df_q8_10240 = nullptr, *d_df_q8_2048 = nullptr, *d_df_q8_6144 = nullptr;
    float *d_df_part_v = nullptr, *d_df_top16_v = nullptr;
    int   *d_df_part_i = nullptr;
    int64_t *d_df_top16_i = nullptr, *d_df_anchor = nullptr, *d_df_block = nullptr;
    float* d_df_probs = nullptr;
    int64_t* d_df_q_ids = nullptr;
    float* d_df_q_probs = nullptr;

    // Unified fixed-address DFlash2 True-Branching Tree Verification buffers (lazy init, 0 overhead when OFF)
    bool  use_dflash_tree        = false;
    bool  df_tree_force_greedy   = false;
    int   df_tree_branch_root    = 3;
    int   df_tree_branch_inner   = 2;
    float df_tree_temp           = 0.6f;
    bool  tree_verify_active     = false;
    bool  dflash_tree_bufs_ready = false;
    bool  dflash_tree_qsa_paged_synced = false;
    q4iq::DFlashTreePlan*         d_tree_plans           = nullptr; // [MAX_BATCH_SLOTS]
    int8_t*                       d_tree_parent          = nullptr; // [MAX_BATCH_SLOTS * DF_TREE_MAX_N]
    uint8_t*                      d_tree_depth           = nullptr; // [MAX_BATCH_SLOTS * DF_TREE_MAX_N]
    uint8_t*                      d_tree_anc_mask        = nullptr; // [MAX_BATCH_SLOTS * DF_TREE_MAX_N]
    int32_t*                      d_tree_rope_pos        = nullptr;
    q4vis::Qwen4VisionEncoder     vision_enc;
    __nv_bfloat16*                d_active_vis_emb       = nullptr;
    int32_t*                      d_active_vis_map       = nullptr;
    int3*                         d_active_mrope_pos     = nullptr;
    const int32_t*                cur_vis_map            = nullptr;
    const int3*                   cur_mrope_pos          = nullptr;
    int                           cur_mrope_delta        = 0;
    int                           slot_mrope_delta[MAX_BATCH_SLOTS] = {};

    bool prepare_vision_plan_cpu(
        const std::string& vis_shm,
        const std::vector<int64_t>& prompt_ids,
        q4vis::ZkviPayload& out_payload,
        std::vector<std::array<int32_t, 3>>& out_mrope_pos,
        std::vector<int32_t>& out_vis_map,
        std::vector<int64_t>& out_cache_key_ids,
        int& out_delta,
        int& out_last_image_end,
        std::string* err = nullptr,
        std::vector<q4vis::ImageSpan>* out_spans = nullptr
    ) {
        if (!vision_enc.loaded) {
            if (err) *err = "vision_not_loaded";
            return false;
        }
        if (!q4vis::read_zkvi_shm(vis_shm, out_payload, err)) return false;
        int32_t delta = 0;
        if (!q4vis::build_qwen4_multimodal_plan(prompt_ids, out_payload.grids, out_mrope_pos, out_vis_map, delta, err, out_spans)) {
            return false;
        }
        if (!q4vis::build_qwen4_cache_key_ids(prompt_ids, out_payload, out_cache_key_ids, out_last_image_end, err)) {
            return false;
        }
        out_delta = delta;
        return true;
    }

    bool upload_and_encode_vision(
        const q4vis::ZkviPayload& payload,
        const std::vector<std::array<int32_t, 3>>& mrope_pos,
        const std::vector<int32_t>& vis_map,
        __nv_bfloat16** out_emb,
        int32_t** out_map,
        int3** out_mrope,
        std::string* err = nullptr,
        int cached_prefix_len = 0,
        const std::vector<q4vis::ImageSpan>* spans = nullptr
    ) {
        __nv_bfloat16* d_emb = nullptr;
        int n_soft = 0;
        q4vis::ActiveVisionPlan active_plan;
        const std::vector<int32_t>* eff_vis_map = &vis_map;

        if (spans != nullptr && cached_prefix_len > 0) {
            if (!q4vis::build_active_vision_plan(*spans, payload.grids, mrope_pos.size(), cached_prefix_len, active_plan)) {
                if (err) *err = "vision_active_plan_failed";
                return false;
            }
            if (active_plan.active_image_indices.empty()) {
                *out_emb = nullptr;
                *out_map = nullptr;
                *out_mrope = nullptr;
                return true;
            }
            if (!vision_enc.encode_subset(payload, active_plan.active_image_indices, cublas_h, stream, &d_emb, &n_soft)) {
                if (err) *err = "vision_encode_failed";
                return false;
            }
            eff_vis_map = &active_plan.remapped_vis_map;
        } else {
            if (!vision_enc.encode(payload, cublas_h, stream, &d_emb, &n_soft)) {
                if (err) *err = "vision_encode_failed";
                return false;
            }
        }
        int32_t* d_map = nullptr;
        int3* d_mrope = nullptr;
        const size_t n = mrope_pos.size();
        if (cudaMalloc(&d_map, n * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_mrope, n * sizeof(int3)) != cudaSuccess) {
            if (d_emb) cudaFree(d_emb);
            if (d_map) cudaFree(d_map);
            if (d_mrope) cudaFree(d_mrope);
            if (err) *err = "vision_oom";
            return false;
        }
        std::vector<int3> h_mrope(n);
        for (size_t i = 0; i < n; ++i) h_mrope[i] = make_int3(mrope_pos[i][0], mrope_pos[i][1], mrope_pos[i][2]);
        cudaMemcpyAsync(d_map, eff_vis_map->data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_mrope, h_mrope.data(), n * sizeof(int3), cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
        *out_emb = d_emb;
        *out_map = d_map;
        *out_mrope = d_mrope;
        return true;
    }

    bool prepare_vision_buffers(
        const std::string& vis_shm,
        const std::vector<int64_t>& prompt_ids,
        __nv_bfloat16** out_emb,
        int32_t** out_map,
        int3** out_mrope,
        int* out_delta,
        std::string* err = nullptr
    ) {
        q4vis::ZkviPayload payload;
        std::vector<std::array<int32_t, 3>> mrope_pos;
        std::vector<int32_t> vis_map;
        std::vector<int64_t> cache_key_ids;
        int delta = 0, last_img_end = 0;
        if (!prepare_vision_plan_cpu(vis_shm, prompt_ids, payload, mrope_pos, vis_map, cache_key_ids, delta, last_img_end, err)) {
            return false;
        }
        if (!upload_and_encode_vision(payload, mrope_pos, vis_map, out_emb, out_map, out_mrope, err)) {
            return false;
        }
        *out_delta = delta;
        return true;
    }

    void free_active_vision_buffers() {
        if (d_active_vis_emb)   { cudaFree(d_active_vis_emb);   d_active_vis_emb = nullptr; }
        if (d_active_vis_map)   { cudaFree(d_active_vis_map);   d_active_vis_map = nullptr; }
        if (d_active_mrope_pos) { cudaFree(d_active_mrope_pos); d_active_mrope_pos = nullptr; }
        cur_vis_map = nullptr;
        cur_mrope_pos = nullptr;
    } // [MAX_BATCH_SLOTS * DF_TREE_MAX_N]
    int32_t*                      d_tree_argmax_i32      = nullptr; // [MAX_BATCH_SLOTS * DF_TREE_MAX_N]
    int32_t*                      d_tree_acc_nodes       = nullptr; // [MAX_BATCH_SLOTS * DF_TREE_MAX_N]
    int64_t*                      d_tree_acc_toks        = nullptr; // [MAX_BATCH_SLOTS * DF_TREE_MAX_N]
    int32_t*                      d_tree_n_acc           = nullptr; // [MAX_BATCH_SLOTS]
    q4iq::DFlashTreeVerifyParams* d_tree_vparams         = nullptr; // [MAX_BATCH_SLOTS]
    uint64_t*                     d_tree_rng             = nullptr; // [MAX_BATCH_SLOTS]
    int32_t*                      d_tree_slot_base_pos   = nullptr; // [MAX_BATCH_SLOTS]
    int32_t*                      d_tree_slot_kv_base    = nullptr; // [MAX_BATCH_SLOTS]
    int32_t*                      h_tree_acc_nodes       = nullptr; // pinned [MAX_BATCH_SLOTS * DF_TREE_MAX_N]
    int64_t*                      h_tree_acc_toks        = nullptr; // pinned [MAX_BATCH_SLOTS * DF_TREE_MAX_N]
    int32_t*                      h_tree_n_acc           = nullptr; // pinned [MAX_BATCH_SLOTS]
    q4iq::DFlashTreeVerifyParams* h_tree_vparams         = nullptr; // pinned [MAX_BATCH_SLOTS]
    uint64_t*                     h_tree_rng             = nullptr; // pinned [MAX_BATCH_SLOTS]
    int32_t*                      h_tree_slot_base_pos   = nullptr; // pinned [MAX_BATCH_SLOTS]
    int32_t*                      h_tree_slot_kv_base    = nullptr; // pinned [MAX_BATCH_SLOTS]
    void**                        d_qsa_k_caches         = nullptr; // [NUM_QSA_LAYERS]
    void**                        d_qsa_v_caches         = nullptr; // [NUM_QSA_LAYERS]
    half**                        d_qsa_k_scales         = nullptr; // [NUM_QSA_LAYERS]
    half**                        d_qsa_v_scales         = nullptr; // [NUM_QSA_LAYERS]
    void***                       d_qsa_k_page_ptrs_all  = nullptr; // [NUM_QSA_LAYERS]
    void***                       d_qsa_v_page_ptrs_all  = nullptr; // [NUM_QSA_LAYERS]
    half***                       d_qsa_ks_page_ptrs_all = nullptr; // [NUM_QSA_LAYERS]
    half***                       d_qsa_vs_page_ptrs_all = nullptr; // [NUM_QSA_LAYERS]
    cudaGraphExec_t               graph_df_draft_tree    = nullptr;
    cudaGraphExec_t               graph_df_draft_tree_slot[MAX_BATCH_SLOTS]{};
    int                           graph_df_draft_tree_vt[MAX_BATCH_SLOTS]{};

    inline void ensure_dflash_tree_buffers() {
        if (!dflash_tree_bufs_ready) {
            constexpr size_t S = (size_t)MAX_BATCH_SLOTS;
            constexpr size_t N = (size_t)MAX_BATCH_SLOTS * (size_t)q4iq::DF_TREE_MAX_N;
            CUDA_CHECK(cudaMalloc(&d_tree_plans,         S * sizeof(q4iq::DFlashTreePlan)));
            CUDA_CHECK(cudaMalloc(&d_tree_parent,        N * sizeof(int8_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_depth,         N * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_anc_mask,      N * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_rope_pos,      N * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_argmax_i32,    N * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_acc_nodes,     N * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_acc_toks,      N * sizeof(int64_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_n_acc,         S * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_vparams,       S * sizeof(q4iq::DFlashTreeVerifyParams)));
            CUDA_CHECK(cudaMalloc(&d_tree_rng,           S * sizeof(uint64_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_slot_base_pos, S * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_tree_slot_kv_base,  S * sizeof(int32_t)));

            CUDA_CHECK(cudaHostAlloc(&h_tree_acc_nodes,     N * sizeof(int32_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_tree_acc_toks,      N * sizeof(int64_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_tree_n_acc,         S * sizeof(int32_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_tree_vparams,       S * sizeof(q4iq::DFlashTreeVerifyParams), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_tree_rng,           S * sizeof(uint64_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_tree_slot_base_pos, S * sizeof(int32_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_tree_slot_kv_base,  S * sizeof(int32_t), cudaHostAllocDefault));

            CUDA_CHECK(cudaMalloc(&d_qsa_k_caches,         NUM_QSA_LAYERS * sizeof(void*)));
            CUDA_CHECK(cudaMalloc(&d_qsa_v_caches,         NUM_QSA_LAYERS * sizeof(void*)));
            CUDA_CHECK(cudaMalloc(&d_qsa_k_scales,         NUM_QSA_LAYERS * sizeof(half*)));
            CUDA_CHECK(cudaMalloc(&d_qsa_v_scales,         NUM_QSA_LAYERS * sizeof(half*)));
            CUDA_CHECK(cudaMalloc(&d_qsa_k_page_ptrs_all,  NUM_QSA_LAYERS * sizeof(void**)));
            CUDA_CHECK(cudaMalloc(&d_qsa_v_page_ptrs_all,  NUM_QSA_LAYERS * sizeof(void**)));
            CUDA_CHECK(cudaMalloc(&d_qsa_ks_page_ptrs_all, NUM_QSA_LAYERS * sizeof(half**)));
            CUDA_CHECK(cudaMalloc(&d_qsa_vs_page_ptrs_all, NUM_QSA_LAYERS * sizeof(half**)));

            CUDA_CHECK(cudaMemcpy(d_qsa_k_caches, d_k_cache,  NUM_QSA_LAYERS * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qsa_v_caches, d_v_cache,  NUM_QSA_LAYERS * sizeof(void*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qsa_k_scales, d_k_scales, NUM_QSA_LAYERS * sizeof(half*), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qsa_v_scales, d_v_scales, NUM_QSA_LAYERS * sizeof(half*), cudaMemcpyHostToDevice));
            dflash_tree_bufs_ready = true;
        }
        if (d_kv_page_table != nullptr && !dflash_tree_qsa_paged_synced) {
            CUDA_CHECK(cudaMemcpy(d_qsa_k_page_ptrs_all,  d_k_page_ptrs,  NUM_QSA_LAYERS * sizeof(void**), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qsa_v_page_ptrs_all,  d_v_page_ptrs,  NUM_QSA_LAYERS * sizeof(void**), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qsa_ks_page_ptrs_all, d_ks_page_ptrs, NUM_QSA_LAYERS * sizeof(half**), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_qsa_vs_page_ptrs_all, d_vs_page_ptrs, NUM_QSA_LAYERS * sizeof(half**), cudaMemcpyHostToDevice));
            dflash_tree_qsa_paged_synced = true;
        }
    }

    // CUDA Graphs (0 CPU launch overhead for T=1/8/16/32/64, DFlash2+Verify mega-graph, and commit[1..8]!)
    cudaGraphExec_t graph_t1_dense         = nullptr;
    cudaGraphExec_t graph_t1_sparse        = nullptr;
    cudaGraphExec_t graph_t1_ple_l0        = nullptr;
    cudaGraphExec_t graph_t1_ple_tail_dense  = nullptr;
    cudaGraphExec_t graph_t1_ple_tail_sparse = nullptr;
    cudaGraphExec_t graph_t1_ple_tail_topk32_dense  = nullptr;
    cudaGraphExec_t graph_t1_ple_tail_topk32_sparse = nullptr;
    static constexpr int TV_PLE_N = 5;
    static constexpr int TV_PLE_B[TV_PLE_N] = {4, 6, 8, 16, 32};
    cudaGraphExec_t graph_tv_ple_l0[TV_PLE_N]{};
    cudaGraphExec_t graph_tv_ple_tail_dense[TV_PLE_N]{};
    cudaGraphExec_t graph_tv_ple_tail_sparse[TV_PLE_N]{};
    cudaGraphExec_t graph_tv_ple_tail_topk32_dense[TV_PLE_N]{};
    cudaGraphExec_t graph_tv_ple_tail_topk32_sparse[TV_PLE_N]{};
    cudaGraphExec_t graph_t8_dense         = nullptr;
    cudaGraphExec_t graph_t8_sparse        = nullptr;
    cudaGraphExec_t graph_t16_dense        = nullptr;
    cudaGraphExec_t graph_t16_sparse       = nullptr;
    cudaGraphExec_t graph_t32_dense        = nullptr;
    cudaGraphExec_t graph_t32_sparse       = nullptr;
    cudaGraphExec_t graph_t64_dense        = nullptr;
    cudaGraphExec_t graph_t64_sparse       = nullptr;
    cudaGraphExec_t graph_t128_dense       = nullptr;
    cudaGraphExec_t graph_t128_sparse      = nullptr;
    cudaGraphExec_t graph_df_draft         = nullptr;
    cudaGraphExec_t graph_df_verify_dense  = nullptr;
    cudaGraphExec_t graph_df_verify_sparse = nullptr;
    cudaGraphExec_t graph_commit[8]{};
    // Wave 99/101: Per-layer CUDA Graphs for ALL hybrid decode/adaptive-verify batch sizes B in {1, 4, 6, 8}!
    // mb: 0=B1, 1=B4, 2=B6, 3=B8; gm = mb*2 + sparse (0..7); GDN layers share dense/sparse.
    cudaGraphExec_t g_l_pre[18][NUM_LAYERS]{};
    cudaGraphExec_t g_l_lamq_sh[9][NUM_LAYERS]{};
    cudaGraphExec_t g_l_moe[9][NUM_LAYERS]{};
    cudaGraphExec_t g_lamq_moe_miss[9]{};
    bool layer_graphs_captured = false;
    bool lamq_layer_graphs_captured = false;
    // Wave 114: Lazy-cached per-layer CUDA graphs for multi-slot continuous batching!
    static constexpr int MAX_MB_B = MAX_BATCH_SLOTS;
    cudaGraphExec_t g_mb_pre_cache[MAX_MB_B + 1][NUM_LAYERS]{};
    cudaGraphExec_t g_mb_moe_cache[MAX_MB_B + 1][NUM_LAYERS]{};
    bool g_mb_cached[MAX_MB_B + 1]{};
    std::vector<int> g_mb_lru;
    int  mb_graph_cache_max = 8;
    bool use_batch_graphs = true;
    // Multi-slot full-step (and split-PLE) batched decode CUDA Graphs (gated by ZAKO_BATCH_CUDAGRAPH=1)
    static constexpr int BATCH_CG_N = 12;
    static constexpr int BATCH_CG_B[BATCH_CG_N] = {1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24};
    static inline int batch_cg_index(int B) {
        for (int i = 0; i < BATCH_CG_N; ++i) if (BATCH_CG_B[i] == B) return i;
        return -1;
    }
    cudaGraphExec_t graph_batch_decode[BATCH_CG_N]{};
    cudaGraphExec_t graph_batch_decode_topk32[BATCH_CG_N]{};
    cudaGraphExec_t graph_batch_ple_l0[BATCH_CG_N]{};
    cudaGraphExec_t graph_batch_ple_tail[BATCH_CG_N]{};
    cudaGraphExec_t graph_batch_ple_tail_topk32[BATCH_CG_N]{};
    bool use_batch_cudagraph = false;
    // Batched DFlash2 verify + commit CUDA Graphs (ZAKO_VERIFY_CUDAGRAPH; default ON when use_batch_cudagraph=true)
    static inline uint32_t batch_verify_cg_key(int B_slots, int vt, bool lm_topk32, bool tree_mode = false) {
        return ((uint32_t)B_slots << 10) | ((uint32_t)vt << 2) | (tree_mode ? 2u : 0u) | (lm_topk32 ? 1u : 0u);
    }
    static inline uint32_t batch_commit_cg_key(int B_slots, int vt, bool tree_mode = false) {
        return ((uint32_t)B_slots << 10) | ((uint32_t)vt << 1) | (tree_mode ? 1u : 0u);
    }
    static inline bool verify_cudagraph_enabled(bool batch_cg_enabled) {
        static const int env_val = []() {
            const char* e = std::getenv("ZAKO_VERIFY_CUDAGRAPH");
            if (!e || !*e) return -1;
            return (std::atoi(e) != 0) ? 1 : 0;
        }();
        if (env_val == 0) return false;
        if (env_val > 0) return true;
        return batch_cg_enabled;
    }
    std::unordered_map<uint32_t, cudaGraphExec_t> graph_batch_verify_fwd;
    std::unordered_map<uint32_t, cudaGraphExec_t> graph_batch_verify_commit;
    std::unordered_map<int, cudaGraphExec_t>      graph_batch_df_commit;
    bw_contract::MemoryBudgetContract budget_contract;
    bw_contract::SpeculativeStateGuard spec_guard;
    bw_contract::ColdSchedulePolicy cold_sched_policy;
    bool use_decode_ple_overlap = true;
    bool use_prefill_ple_pipe = true;
    bool graphs_captured = false;
    bool in_graph_capture = false;

    int cur_pos = 0;
    int df_ctx_len = 0;
    int vram_experts = 0;
    int total_experts = NUM_LAYERS * NUM_EXPERTS;


    // --- Nested descriptors & prefix cache state ---
    struct NvmeMissJob { int e; uint8_t* dst; };

    // ========================================================================
    // Bounded cross-request host prefix cache
    // ========================================================================
    static constexpr size_t PREFIX_CACHE_MAX_BYTES = 4096ULL << 20;
    enum class PrefixLayout { SerialContiguous, BatchSlot };
    struct PrefixCacheEntry {
        PrefixLayout layout = PrefixLayout::BatchSlot;
        int source_total = 0;
        int checkpoint_interval = 0;
        int prefill_chunk = 0;
        bool valid = false;
        bool is_base = false;
        bool has_dflash_saved = false;
        bool has_next_tok = false;
        uint64_t last_used = 0;
        std::vector<int64_t> tokens;
        int64_t next_tok = 0;
        int pos = 0;
        int df_ctx_len_saved = 0;
        size_t bytes = 0;
        int64_t ple_prev[2] = {PLE_EOS_ID, PLE_EOS_ID};
        std::vector<uint16_t> ple_conv;
        std::vector<float> gdn_state_fp32; // Serial prefill and decode use FP32 even with a BF16 batch mirror.
        std::vector<int8_t> gdn_state_q8;  // Quantized idle GDN state [30 * 32 * 128 * 128] (~15 MiB)
        std::vector<float> gdn_state_sc;   // Per-row FP32 absmax scale [30 * 32 * 128] (~0.47 MiB)
        std::vector<float> gdn_conv;
        QsaIndexSnapshot idx;
        uint64_t idx_generation = 0; // entry-local ownership generation for idx
        std::vector<uint8_t> k_cache, v_cache;
        std::vector<uint16_t> k_scales, v_scales;
        std::vector<uint16_t> df_k, df_v;
        std::vector<uint16_t> last_mixed;
        std::vector<block_q8_1> last_q8_2048;
    };
    std::vector<PrefixCacheEntry> prefix_cache_pool;
    uint64_t prefix_cache_lru_clock = 0;
    uint64_t prefix_cache_generation_clock = 0; // allocates entry-local idx generations
    bool use_prefix_cache = true;
    uint64_t prefix_cache_hits = 0;
    uint64_t prefix_cache_misses = 0;
    uint32_t last_cached_tokens = 0;


    struct SamplingParams {
        static constexpr int64_t TOK_THINK_START = 248068;
        static constexpr int64_t TOK_THINK_END   = 248069;
        static constexpr int64_t TOK_TOOL_CALL   = 248058;
        static constexpr int     DEFAULT_THINKING_TOKEN_BUDGET = 65536;
        static int default_thinking_token_budget() {
            int b = DEFAULT_THINKING_TOKEN_BUDGET;
            if (const char* env = std::getenv("ZAKO_THINKING_TOKEN_BUDGET")) {
                if (env[0] != '\0') {
                    int v = std::atoi(env);
                    b = (v <= 0) ? 0 : v;
                }
            }
            return b;
        }
        float temperature;
        float think_temperature; // < 0 disables phase-split
        float top_p;
        int   top_k;
        float min_p;
        float presence_penalty;
        float frequency_penalty;
        float repetition_penalty;
        uint64_t seed;
        int   start_in_think;         // -1 auto-detect from prompt, 0 false, 1 true
        int64_t think_start_id;       // Qwen4 <think> (248068)
        int64_t think_end_id;         // Qwen4 </think> (248069)
        int   thinking_token_budget;  // >0 forces </think> after N think tokens; 0 = unlimited
        SamplingParams()
            : temperature(0.0f), think_temperature(-1.0f), top_p(1.0f), top_k(0),
              min_p(0.0f), presence_penalty(0.0f), frequency_penalty(0.0f),
              repetition_penalty(1.0f), seed(0), start_in_think(-1),
              think_start_id(TOK_THINK_START), think_end_id(TOK_THINK_END),
              thinking_token_budget(default_thinking_token_budget()) {}
        float effective_temperature(bool in_think) const {
            return (in_think && think_temperature >= 0.0f) ? think_temperature : temperature;
        }
        bool needs_sampling(bool in_think) const {
            return effective_temperature(in_think) > 0.0f
                || presence_penalty != 0.0f
                || frequency_penalty != 0.0f
                || (repetition_penalty != 1.0f && repetition_penalty > 0.0f);
        }
        bool detect_in_think_from_prompt(const std::vector<int64_t>& prompt_ids) const {
            if (start_in_think >= 0) return start_in_think != 0;
            bool in_think = false;
            for (int64_t id : prompt_ids) {
                if (id == think_start_id)    in_think = true;
                else if (id == think_end_id) in_think = false;
            }
            return in_think;
        }
        void update_think_state(bool& in_think, int64_t tok) const {
            if (tok == think_start_id)    in_think = true;
            else if (tok == think_end_id || tok == TOK_TOOL_CALL) in_think = false;
        }
        mutable zako_think_guard::ThinkLoopGuard think_loop_guard;
        bool apply_think_budget(bool& in_think, int& think_tokens_generated, int64_t& tok) const {
            return zako_think_guard::apply_think_budget_guarded(
                think_loop_guard, thinking_token_budget, think_start_id, think_end_id,
                in_think, think_tokens_generated, tok, TOK_TOOL_CALL);
        }
        bool is_greedy() const {
            const float max_t = (think_temperature >= 0.0f)
                ? std::max(temperature, think_temperature)
                : temperature;
            return max_t <= 0.0f &&
                   presence_penalty == 0.0f &&
                   frequency_penalty == 0.0f &&
                   repetition_penalty == 1.0f;
        }
    };


    // --- engine_iq_init.cuh: Model/GGUF initialization, hot/cold expert placement, and state/scratch allocation ---
    void init(
        const std::string& model_path,
        const std::string& ple_gguf_path,
        const std::string& dflash_path,
        const std::string& cvec_path,
        const std::string& exp_prof_path,
        int req_max_seq,
        int req_kv_mode,   // -1=auto, 0=bf16, 1=int8, 2=int4, 3=fp4
        int vram_reserve_mb,
        int force_vram_mb, // >0 to simulate smaller VRAM card (e.g., 12288 for 4070!)
        float cvec_scale
    );
    void allocate_states_and_scratch(bool enable_wy);

    // --- engine_iq_kv_cache.cuh: State reset, slot binding, KV page pool, batched slot prefill/decode, and bounded prefix cache ---
    void reset_state();
    void bind_slot(int slot);
    int effective_kv_mode(int q, bool is_k) const;
    size_t kv_data_bytes_per_page() const;
    size_t kv_data_bytes_per_page_for(int q, bool is_k) const;
    size_t kv_scale_bytes_per_page() const;
    size_t kv_scale_bytes_per_page_for(int q, bool is_k) const;
    size_t kv_bytes_per_page_all_layers() const;
    void sync_slot_kv_page_table(int slot);
    void copy_kv_phys_page(int32_t dst_phys, int32_t src_phys);
    bool prepare_slot_kv_write_page(int slot, int logical_pg);
    void init_kv_page_pool();
    int kv_expandable_pages() const;
    int kv_total_capacity_pages() const;
    int kv_total_free_and_expandable_pages() const;
    int kv_free_tokens() const;
    int kv_pages_needed_for(int tokens) const;
    int kv_total_reserved_pages() const;
    int kv_unreserved_pages() const;
    bool ensure_slot_kv_pages(int slot, int needed_tokens);
    void release_slot_kv_pages(int slot);
    void reset_slot(int slot);
    void register_slot_prefix_pages(int slot, const std::vector<int64_t>& prompt_ids);
    void ensure_ckpt_copy_resources();
    std::shared_ptr<zako_kv::RadixGdnCheckpoint> capture_slot_gdn_checkpoint(int slot, int pos, bool has_next_tok = false, int64_t next_tok = 0, bool save_dflash = false);
    void insert_slot_radix_prefix(int slot, const std::vector<int64_t>& prompt_ids, int pos_aligned, bool save_gdn_ckpt, bool has_next_tok = false, int64_t next_tok = 0, bool save_dflash = false);
    bool restore_slot_radix_prefix(int slot, const std::vector<int64_t>& prompt_ids, int& out_matched_tokens, bool* out_has_next = nullptr, int64_t* out_next_tok = nullptr, bool* out_has_dflash = nullptr);
    std::string drain_radix_telemetry_line();
    template <typename EmitFn>
    void flush_radix_telemetry_stdout(EmitFn&& emit);
    bool qsa_prefill_sparse(int tokens) const;
    bool prefill_slot_chunk(int slot, const std::vector<int64_t>& prompt_ids, int off, int B, bool is_last, bool populate_dflash, int64_t* out_first_tok, int matched_idx = -1, const std::vector<int64_t>* cache_key_ids = nullptr);
    int64_t prefill_slot(int slot, const std::vector<int64_t>& prompt_ids, int& out_pos, double& pf_sec, bool populate_dflash = false);
    bool can_use_batch_cudagraph(int B, bool topk32) const;
    void clear_batch_decode_graphs();
    void ensure_batch_decode_graph(int B, bool topk32);
    bool can_use_batch_verify_cudagraph(int B_slots, int vt, bool any_sample, bool all_gpu_top32) const;
    bool can_use_batch_verify_commit_cudagraph(int B_slots, int vt) const;
    void clear_batch_verify_graphs();
    cudaGraphExec_t ensure_batch_verify_fwd_graph(int B_slots, int vt, bool lm_topk32, bool tree_mode = false);
    cudaGraphExec_t ensure_batch_verify_commit_graph(int B_slots, int vt, bool tree_mode = false);
    cudaGraphExec_t ensure_batch_df_commit_graph(int total_acc);
    void forward_batch_decode_launch(int B, const int* h_slots, const int64_t* h_toks, const int* h_pos, bool topk32);
    void forward_batch_decode_sync();
    void forward_batch_decode(int B, const int* h_slots, const int64_t* h_toks, const int* h_pos, int64_t* h_out_toks);
    void forward_batch_decode_logits(int B, const int* h_slots, const int64_t* h_toks, const int* h_pos, float* h_logits_out);
    void forward_batch_decode_topk32(int B, const int* h_slots, const int64_t* h_toks, const int* h_pos);
    int forward_slot_dflash_step(int slot, int pos, int64_t anchor, int max_acc, const std::vector<int64_t>& stops, int64_t* h_out_toks);
    int forward_slot_dflash_step_sampled(
        int slot, int pos, int64_t anchor, int max_acc,
        const std::vector<int64_t>& stops,
        const SamplingParams& sp, std::mt19937_64& rng,
        std::unordered_map<int64_t, int>& gen_counts,
        std::unordered_set<int64_t>& recent_set,
        bool& in_think, int& think_tokens_generated,
        std::vector<float>& h_logits_scratch,
        int64_t* h_out_toks
    );
    void commit_batch_decode_dflash_taps(int B, const int* h_slots, const int* h_pos);
    void commit_verify_state_batch(int B_slots, int vt, const int* h_slots, const int* h_pos, const int* h_n_acc, bool tree_mode = false, const int32_t* h_acc_nodes = nullptr);
    bool forward_batch_dflash_step(
        int B_slots,
        const int* h_slots,
        const int* h_pos,
        const int64_t* h_anchors,
        const int* h_max_acc,
        const std::vector<int64_t>* const* h_stops,
        const SamplingParams* const* h_sps,
        std::mt19937_64* const* h_rngs,
        std::unordered_map<int64_t, int>* const* h_gen_counts,
        std::unordered_set<int64_t>* const* h_recent_sets,
        bool* const* h_in_think,
        int* const* h_think_gen,
        std::vector<float>& h_logits_scratch,
        int* h_out_n_acc,
        int64_t* h_out_toks,
        uint64_t* const* h_tree_rngs = nullptr
    );
    size_t kv_token_bytes_per_layer() const;
    size_t kv_token_bytes_for(int q, bool is_k) const;
    size_t kv_scale_elems_for(int q, bool is_k) const;
    size_t prefix_snapshot_bytes(int pos, int df_len, bool include_idx, PrefixLayout layout) const;
    bool serial_prefix_ready() const;
    static size_t prefix_cache_max_bytes();
    static size_t prefix_cache_max_slots();
    static int gdn_checkpoint_interval();
    static void quantize_gdn_f32_to_q8(const float* src, int8_t* dst_q8, float* dst_sc, size_t n_rows);
    static void dequantize_gdn_q8_to_f32(const int8_t* src_q8, const float* src_sc, float* dst, size_t n_rows);
    int find_best_prefix_cache(const std::vector<int64_t>& ids, PrefixLayout layout) const;
    void save_prefix_cache_slot(PrefixLayout layout, int slot, const std::vector<int64_t>& ids, int64_t next_tok, bool has_next_tok, bool save_dflash, int matched_idx = -1, int source_total = 0);
    bool restore_prefix_cache_slot(PrefixLayout layout, int slot, int idx, bool restore_dflash);

    // --- engine_iq_cpu_nvme.cuh: CPU embedding/PLE staging & prefetch, NVMe cold expert cache, and VRAM stage decode cache ---
    static void dequant_embed_row_to_bf16(const uint8_t* raw, uint32_t gtype, int n_elems, __nv_bfloat16* dst);
    const __nv_bfloat16* cpu_get_embed_row(int64_t tok);
    void cpu_embed_widen_to_device(int B);
    void cpu_df_embed_anchor_to_device(int64_t anchor);
    void cpu_ple_stage_inputs(int B, bool is_multi_slot, bool tok_already_staged);
    void cpu_ple_compute_host(int B, bool is_multi_slot);
    void cpu_ple_commit_h2d(int B);
    void cpu_embed_prefetch_range(const int64_t* toks, int B, __nv_bfloat16* out_hyper);
    void cpu_ple_compute_range(const int64_t* toks, int B, int64_t prev0, int64_t prev1, __nv_bfloat16* out_ple);
    uint8_t* alloc_nvme_slot(int l, int e, bool& hit, uint8_t* pin_mask = nullptr);
    void read_nvme_blob(int l, int e, uint8_t* dst, uint8_t* dio_scratch) const;
    const uint8_t* get_nvme_cold_expert(int l, int e);
    bool plan_nvme_experts(int l, const int* eids, int n_eids, const uint8_t** hit_ptrs, uint8_t* is_hit, NvmeMissJob* jobs, int& n_jobs);
    void exec_nvme_miss_jobs(int l, const NvmeMissJob* jobs, int n_jobs);
    void fetch_nvme_experts_parallel(int l, const int* eids, int n_eids, const uint8_t** out_ptrs);
    void evict_stage_decode_cache();
    void populate_stage_decode_cache();
    void update_stage_decode_cache_incremental();

    // --- engine_iq_matmul_graphs.cuh: Universal IQ/s8tc/BF16-TC matmul dispatcher, DFlash2 draft/commit, and CUDA graph capture ---
    bool matmul_fp8_lt_blackwell(
        const GMat& W,
        const __nv_bfloat16* X_bf16,
        void* Y,
        int B, bool out_f32, bool reuse_x_fp8
    );
    void matmul_iq(
        const GMat& W,
        const __nv_bfloat16* X_bf16,
        const block_q8_1* X_q8,
        void* Y,
        int B, bool out_f32, bool allow_s8tc_drafter = false, bool exact_verify = false,
        bool reuse_x_fp8 = false,
        cudaStream_t exec_stream = nullptr
    );
    void dflash2_commit_ctx(int n_tok, const int* pos_ptr, int base_pos_imm, int taps_off = 0, const int32_t* d_acc_nodes = nullptr);
    void dflash2_draft_body(const int* ctx_len_ptr, int ctx_len_imm, bool tree_mode = false, int tree_vt = 0);
    cudaGraphExec_t ensure_df_draft_graph(int lane, bool tree_mode = false, int tree_vt = 0);
    void capture_graphs();

    // --- engine_iq_forward.cuh: Canonical GDN/attention/MoE layer forward pass, target body, and output HC/LM-head launchers ---
    void run_layer_hc_down_inj(const GMat& W, int B, bool exact_path, bool need_dense_q8);
    void run_layer_pre_canonical(
        int l, int B, bool is_verify, bool use_sparse,
        bool exact_path, bool need_dense_q8,
        const int* pos_ptr, int pos_imm, bool is_multi_slot,
        bool do_cpu_cold, bool mirror_on_main_stream,
        bool do_prof, double& pt0);
    void run_layer_shared_expert_canonical(
        int l, int B, bool exact_path, bool need_dense_q8, bool include_lamq_pre = true);
    void run_layer_routed_moe_canonical(
        int l, int B, bool exact_path, bool need_dense_q8,
        bool do_cpu_cold, bool stage_this_layer, bool& stage_busy, bool lamq_pre_done = false,
        const uint8_t** override_ptrs = nullptr);
    void run_layer_moe_canonical(
        int l, int B, bool exact_path, bool need_dense_q8,
        bool do_cpu_cold, bool stage_this_layer, bool& stage_busy);
    void ensure_batch_layer_graphs(int B);
    void forward_target_body(int B, bool is_verify, bool use_sparse, const int* pos_ptr, int pos_imm, bool run_lm_head, bool is_multi_slot = false, const __nv_bfloat16* precomp_embed = nullptr, const __nv_bfloat16* precomp_ple = nullptr, cudaEvent_t ev_h2d_done = nullptr, int layer_begin = 0, int layer_end = NUM_LAYERS, bool lm_topk32 = false);
    void compute_output_hc_hidden(const __nv_bfloat16* norm_src, int lm_B, block_q8_1* out_q8);
    void launch_output_hc_and_lmhead(const __nv_bfloat16* norm_src, int lm_B);
    void run_lmhead_topk32_from_q8(int lm_B);
    void launch_output_hc_and_lmhead_topk32(const __nv_bfloat16* norm_src, int lm_B);
    void launch_acc_exp_hist(int layer, int B);

    // --- engine_iq_rebalance.cuh: Expert profiler, EWMA/offline hot-cold expert rebalancing, and step latency profiler ---
    void enable_expert_profiler();
    int adapt_hot_experts_ewma(int max_swaps_per_layer = 12, float ewma_decay = 0.25f,
                               float swap_margin = 1.10f, uint32_t min_cold_count = 1);
    int rebalance_experts(int max_swaps_per_layer = 6);
    void prefetch_cold_expert_backups(int max_experts = 8);
    void dump_expert_profile(const std::string& path);
    void profile_step_latency();

    // --- engine_iq_sampling.cuh: Prompt prefill, full-vocab logits, and top-k/full-vocab sampling ---
    int64_t prefill(const std::vector<int64_t>& ids);
    void compute_full_lm_logits(int lm_B, float* h_logits_out);
    static std::pair<int64_t, bool> sample_from_full_logits(
        float* logits,
        int vocab_size,
        const std::unordered_map<int64_t, int>& gen_counts,
        const std::unordered_set<int64_t>& recent_set,
        const SamplingParams& sp,
        std::mt19937_64& rng,
        int64_t draft_tok = -1,
        bool in_think = false,
        const int64_t* draft_q_ids = nullptr,
        const float* draft_q_probs = nullptr,
        int draft_q_n = 0
    );
    static std::pair<int64_t, bool> sample_from_topk(
        const float* top_vals,
        const int32_t* top_ids,
        int k_in,
        const std::unordered_map<int64_t, int>& gen_counts,
        const std::unordered_set<int64_t>& recent_set,
        const SamplingParams& sp,
        std::mt19937_64& rng,
        int64_t draft_tok = -1,
        bool in_think = false,
        const int64_t* draft_q_ids = nullptr,
        const float* draft_q_probs = nullptr,
        int draft_q_n = 0
    );
    static bool can_use_gpu_top32(bool use_sample, bool lm_is_s8tc, const SamplingParams& sp);

    // --- engine_iq_decode.cuh: No-spec and speculative (DFlash2/hybrid) generation loops and rollback verification ---
    using TokenCallback = std::function<void(const int64_t*, size_t)>;
    std::vector<int64_t> generate_nospec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, double& pf_sec, double& dec_sec,
        bool stream_tokens = false,
        const SamplingParams& sp = SamplingParams{},
        const std::function<bool()>& check_cancel = nullptr,
        const TokenCallback& emit_tokens = nullptr
    );
    void commit_verify_state_body(int n_acc, const int* pos_ptr, int base_pos_imm, const int32_t* d_acc_nodes = nullptr, int tree_vt = 0);
    std::vector<int64_t> generate_spec(
        const std::vector<int64_t>& prompt_ids, int max_new,
        const std::vector<int64_t>& stop_ids, bool use_prompt_lookup,
        double& pf_sec, double& dec_sec, double& avg_accept,
        bool stream_tokens = false, bool strict_hybrid_copy = false,
        const SamplingParams& sp = SamplingParams{},
        bool allow_dflash = true,
        const std::function<bool()>& check_cancel = nullptr,
        const TokenCallback& emit_tokens = nullptr
    );
    bool verify_state_rollback_integrity(const std::vector<int64_t>& prompt_ids, int gen_tokens);
};

// Route batched GDN verify-commit calls in engine_iq_kv_cache.cuh (eager + CUDA Graph)
// through ReplaySSM when active, falling back to launch_gdn_batch_commit_fused otherwise.
#define launch_gdn_batch_commit_fused launch_gdn_batch_commit_or_replayssm

#endif // ZAKO_QSA_SLOT_VIEWS_ONLY
