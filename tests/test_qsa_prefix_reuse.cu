// Host-side unit test for per-request QSA index snapshots used by prefix reuse.
// Build: nvcc -O2 -std=c++17 -arch=sm_86 tests/test_qsa_prefix_reuse.cu -o /tmp/test_qsa_prefix_reuse
//
// Covers M1c acceptance at fixture scale: a snapshot captured from one request
// window restores byte-exactly into another window of equal capacity, and
// incomplete hits (capacity too small), poisoned payloads (checksum), truncated
// payloads, and stale ownership epochs are rejected without mutating the
// destination. Long-context prefill activation is gated on opt-in and >2048.

// Compile only the host-only slot-view and snapshot helpers, not the engine.
#define ZAKO_QSA_SLOT_VIEWS_ONLY

#include "../engines/zako/csrc/core/engine_iq_state.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static int g_failures = 0;

// The engine has ten QSA layers; the fixture exercises three of them.
constexpr int NUM_QSA_LAYERS_TEST = 10;

static void expect(bool cond, const char* what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

static QsaIndexRef ref_for(uint8_t* arena, size_t bytes, const QsaSlotConfig& cfg,
                           int layer, int slot) {
    QsaSlotView v;
    QsaIndexRef r;
    if (!qsa_slot_view(arena, bytes, cfg, layer, slot, &v)) return r;
    r.k_grp = v.k_grp;
    r.k_sc = v.k_sc;
    r.tail = v.tail;
    r.groups = v.groups;
    return r;
}

static void fill_arena(uint8_t* arena, size_t bytes, const QsaSlotConfig& cfg) {
    for (int layer = 0; layer < cfg.layers; ++layer) {
        for (int slot = 0; slot < cfg.slots; ++slot) {
            QsaIndexRef r = ref_for(arena, bytes, cfg, layer, slot);
            const int tag = 17 + layer * 31 + slot * 7;
            for (size_t i = 0; i < r.groups * QSA_INDEX_KEY_DIM; ++i) {
                r.k_grp[i] = static_cast<int8_t>((tag + (int)i) & 0x7f);
            }
            for (size_t i = 0; i < r.groups; ++i) {
                r.k_sc[i] = (float)(tag * 1000) + (float)i * 0.5f;
            }
            std::vector<uint16_t> tail(QSA_INDEX_TAIL_TOKENS * QSA_INDEX_KEY_DIM);
            for (size_t i = 0; i < tail.size(); ++i) tail[i] = (uint16_t)(tag * 131 + (int)i);
            std::memcpy(r.tail, tail.data(), tail.size() * sizeof(uint16_t));
        }
    }
}

int main() {
    QsaSlotConfig cfg;
    cfg.groups        = 29; // not a multiple of slots
    cfg.slots         = 4;
    cfg.verify_tokens = 5;
    cfg.layers        = 3;

    QsaSlotLayout layout;
    expect(qsa_slot_layout(cfg, &layout), "layout");
    std::vector<uint8_t> arena(layout.total_bytes, 0);
    const size_t bytes = arena.size();
    fill_arena(arena.data(), bytes, cfg);

    // Save slot 0's window for a later cross-slot comparison.
    std::vector<uint8_t> slot0_before(bytes, 0);
    for (int layer = 0; layer < cfg.layers; ++layer) {
        QsaIndexRef r = ref_for(arena.data(), bytes, cfg, layer, 0);
        (void)r;
    }
    QsaIndexRef slot0_ref = ref_for(arena.data(), bytes, cfg, 0, 0);
    std::memcpy(slot0_before.data(), slot0_ref.k_grp, slot0_ref.groups * QSA_INDEX_KEY_DIM);

    // Capture the 8-group window owned by request 1.
    QsaIndexRef src[NUM_QSA_LAYERS_TEST];
    QsaIndexRef dst[NUM_QSA_LAYERS_TEST];
    for (int layer = 0; layer < cfg.layers; ++layer) {
        src[layer] = ref_for(arena.data(), bytes, cfg, layer, 1);
        dst[layer] = ref_for(arena.data(), bytes, cfg, layer, 2);
        expect(src[layer].groups == 8, "request 1 gets ceil(29/4) groups");
        expect(dst[layer].groups == 8, "request 2 gets ceil(29/4) groups");
    }

    QsaIndexSnapshot snap;
    expect(qsa_index_snapshot_save(&snap, src, cfg.layers, 8, /*slot=*/1, /*epoch=*/7), "save slot 1");
    size_t want_bytes = 0;
    expect(qsa_index_snapshot_bytes(cfg.layers, 8, &want_bytes), "snapshot bytes");
    expect(want_bytes == (size_t)cfg.layers * (8 * 128 + 8 * (int)sizeof(float) + 3 * 128 * 2),
           "snapshot bytes account tail, groups, scales");
    expect(snap.bytes == want_bytes, "snapshot records accounted bytes");

    // Poison both source and destination, then reuse the snapshot cross-slot.
    for (int layer = 0; layer < cfg.layers; ++layer) {
        std::memset(src[layer].k_grp, 0xab, src[layer].groups * QSA_INDEX_KEY_DIM);
        std::memset(dst[layer].k_grp, 0xcd, dst[layer].groups * QSA_INDEX_KEY_DIM);
        std::memset(dst[layer].k_sc, 0xcd, dst[layer].groups * sizeof(float));
        std::memset(dst[layer].tail, 0xcd, QSA_INDEX_TAIL_TOKENS * QSA_INDEX_KEY_DIM * 2);
    }
    expect(qsa_index_snapshot_restore(snap, dst, cfg.layers, 8, 7), "restore into request 2");
    for (int layer = 0; layer < cfg.layers; ++layer) {
        expect(std::memcmp(dst[layer].k_grp,
                           snap.idx_k_grp.data() + (size_t)layer * 8 * 128, 8 * 128) == 0,
               "grouped keys restored exactly");
        expect(std::memcmp(dst[layer].k_sc,
                           snap.idx_k_sc.data() + (size_t)layer * 8, 8 * sizeof(float)) == 0,
               "scales restored exactly");
        expect(std::memcmp(dst[layer].tail,
                           snap.idx_tail.data() + (size_t)layer * 3 * 128, 3 * 128 * 2) == 0,
               "three-token tail restored exactly");
    }
    expect(std::memcmp(slot0_before.data(), ref_for(arena.data(), bytes, cfg, 0, 0).k_grp,
                       slot0_ref.groups * QSA_INDEX_KEY_DIM) == 0,
           "restoring request 2 leaves request 0 untouched");

    // Poisoned snapshot payload: checksum rejects before mutation.
    QsaIndexSnapshot poisoned = snap;
    poisoned.idx_k_grp[5] = static_cast<int8_t>(poisoned.idx_k_grp[5] ^ 0x5a);
    std::vector<int8_t> dst_guard(8 * 128, 0x11);
    std::memcpy(dst[0].k_grp, dst_guard.data(), dst_guard.size());
    expect(!qsa_index_snapshot_restore(poisoned, dst, cfg.layers, 8, 7), "poisoned payload rejected");
    expect(std::memcmp(dst[0].k_grp, dst_guard.data(), dst_guard.size()) == 0,
           "rejected poison leaves destination unmutated");

    // Truncated snapshot: incomplete hit rejected.
    QsaIndexSnapshot truncated = snap;
    truncated.idx_k_sc.pop_back();
    expect(!qsa_index_snapshot_restore(truncated, dst, cfg.layers, 8, 7), "truncated payload rejected");

    // Capacity: a 9-group snapshot cannot land in an 8-group request window.
    QsaIndexRef big[NUM_QSA_LAYERS_TEST];
    for (int layer = 0; layer < cfg.layers; ++layer) big[layer] = ref_for(arena.data(), bytes, cfg, layer, 0);
    QsaIndexSnapshot big_snap;
    expect(qsa_index_snapshot_save(&big_snap, big, cfg.layers, 9, 0, 7), "save 9 groups from request 0");
    expect(!qsa_index_snapshot_restore(big_snap, dst, cfg.layers, 9, 7), "oversized groups rejected");
    expect(qsa_index_snapshot_restore(big_snap, big, cfg.layers, 9, 7), "same-capacity restore accepted");

    // Stale ownership epoch rejected.
    expect(!qsa_index_snapshot_restore(snap, dst, cfg.layers, 8, 8), "stale epoch rejected");
    expect(qsa_index_snapshot_restore(snap, dst, cfg.layers, 8, 0), "epoch 0 skips ownership check");

    // Missing generation is rejected when ownership is required.
    QsaIndexSnapshot no_epoch = snap;
    no_epoch.epoch = 0;
    expect(qsa_index_snapshot_seal(&no_epoch), "reseal missing generation");
    expect(!qsa_index_snapshot_restore(no_epoch, dst, cfg.layers, 8, 7), "missing generation rejected");
    expect(qsa_index_snapshot_restore(no_epoch, dst, cfg.layers, 8, 0), "epoch 0 remains unchecked");

    // Stale generation rejected even when the payload is otherwise valid.
    QsaIndexSnapshot stale = snap;
    stale.epoch = 6;
    expect(qsa_index_snapshot_seal(&stale), "reseal stale generation");
    expect(!qsa_index_snapshot_restore(stale, dst, cfg.layers, 8, 7), "stale generation rejected");

    // A smaller valid snapshot fits a wider request window, but the expected
    // group count comes from P, never from the snapshot itself.
    QsaIndexRef wide[NUM_QSA_LAYERS_TEST];
    for (int layer = 0; layer < cfg.layers; ++layer) wide[layer] = ref_for(arena.data(), bytes, cfg, layer, 0);
    expect(qsa_index_snapshot_validate(snap, wide, cfg.layers, 8, 7), "smaller snapshot fits wider window");
    expect(!qsa_index_snapshot_validate(snap, wide, cfg.layers, 9, 7), "P-derived group count mismatch rejected");

    // Long-context prefill gating.
    expect(!qsa_prefill_sparse_active(false, true, 4096), "prefill sparse needs opt-in");
    expect(!qsa_prefill_sparse_active(true, false, 4096), "prefill sparse needs contiguous KV");
    expect(!qsa_prefill_sparse_active(true, true, 2048), "prefill sparse off at threshold");
    expect(qsa_prefill_sparse_active(true, true, 2049), "prefill sparse on above threshold");
    expect(qsa_prefill_sparse_active(true, true, 2053), "prefill sparse on for 2053");

    // GDN snapshot representation: default and paged batch stay Q8, serial and
    // opt-in contiguous batch use exact FP32.
    constexpr size_t gdn_rows_l = 32ULL * 128ULL;
    constexpr size_t gdn_l = gdn_rows_l * 128ULL;
    unsetenv("ZAKO_PREFIX_GDN_FP32");
    expect(!prefix_gdn_exact_fp32(false, false), "default batch keeps Q8");
    expect(!prefix_gdn_exact_fp32(false, true), "paged batch keeps Q8");
    expect(prefix_gdn_exact_fp32(true, false), "serial keeps FP32");
    setenv("ZAKO_PREFIX_GDN_FP32", "1", 1);
    expect(prefix_gdn_exact_fp32(false, false), "opt-in contiguous batch uses FP32");
    expect(!prefix_gdn_exact_fp32(false, true), "opt-in leaves paged Q8");
    unsetenv("ZAKO_PREFIX_GDN_FP32");
    const size_t q8_bytes = prefix_gdn_state_bytes(false, 30, gdn_l, gdn_rows_l);
    const size_t fp32_bytes = prefix_gdn_state_bytes(true, 30, gdn_l, gdn_rows_l);
    expect(fp32_bytes - q8_bytes == 46694400ULL, "FP32 snapshot accounts +44.53 MiB");
    expect(prefix_gdn_state_shape_bytes(false) == 16220160ULL, "Q8 GDN snapshot shape is 16220160 bytes");
    expect(prefix_gdn_state_shape_bytes(true) == 62914560ULL, "FP32 GDN snapshot shape is 62914560 bytes");
    float row[128], back[128];
    int8_t qrow[128];
    float scale = 0.0f;
    for (int k = 0; k < 128; ++k) row[k] = (float)(k - 63) * 0.137f;
    gdn_quantize_row_f32_to_q8(row, qrow, &scale);
    gdn_dequantize_row_q8_to_f32(qrow, scale, back);
    bool lossy = false;
    for (int k = 0; k < 128; ++k) lossy = lossy || back[k] != row[k];
    expect(lossy, "Q8 representation is lossy");
    std::memcpy(back, row, sizeof(row));
    expect(std::memcmp(back, row, sizeof(row)) == 0, "FP32 representation is exact");

    // Dense contiguous batch FP4 partial reuse: only cold-prefill chunk
    // boundaries resume safely. 4095/4099 sit mid-chunk; 4096 does not.
    constexpr int pf_chunk = 1024;
    expect(!prefix_partial_batch_reuse_safe(4095, 4105, pf_chunk, 0), "4095 mid-chunk rejected");
    expect(prefix_partial_batch_reuse_safe(4096, 4105, pf_chunk, 0), "4096 chunk boundary accepted");
    expect(!prefix_partial_batch_reuse_safe(4099, 4105, pf_chunk, 0), "4099 mid-chunk rejected");
    expect(prefix_partial_batch_reuse_safe(4105, 4105, pf_chunk, 0), "exact prompt accepted");
    expect(!prefix_partial_batch_reuse_safe(4095, 4105, pf_chunk, 4096), "4095 rejected with interval");
    expect(prefix_partial_batch_reuse_safe(4096, 4105, pf_chunk, 4096), "interval checkpoint boundary accepted");
    expect(!prefix_partial_batch_reuse_safe(4099, 4105, pf_chunk, 4096), "4099 rejected with interval");
    expect(prefix_partial_batch_reuse_safe(2048, 4105, 4096, 2048), "interval split beats pf_chunk alignment");
    auto pick = [&](std::vector<int> Ps, int N, int iv) {
        int best = -1;
        for (int P : Ps) if (P > best && prefix_partial_batch_reuse_safe(P, N, pf_chunk, iv)) best = P;
        return best;
    };
    expect(pick({4099, 4096}, 4105, 0) == 4096, "fallback to longest earlier aligned entry");
    expect(pick({4099, 4095}, 4105, 0) == -1, "miss when no aligned entry");

    if (g_failures != 0) {
        fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_qsa_prefix_reuse: all checks passed\n");
    return 0;
}
