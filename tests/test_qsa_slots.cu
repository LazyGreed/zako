// Host-side unit test for the checked QSA indexer request-slot views.
// Build: nvcc -O2 -std=c++17 tests/test_qsa_slots.cu -o /tmp/test_qsa_slots
//
// Covers the M1a acceptance: grouped-key storage is partitioned per request,
// slot zero keeps the historical layout, two requests in the same layer keep
// distinct sentinels (including verify scratch), and invalid views are rejected.

// Compile only the host-only slot-view helpers, not the full engine state.
#define ZAKO_QSA_SLOT_VIEWS_ONLY

#include "../engines/zako/csrc/core/engine_iq_state.cuh"

#include <cstdint>
#include <cstdio>
#include <cstring>

static int g_failures = 0;

static void expect(bool cond, const char* what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

int main() {
    QsaSlotConfig cfg;
    cfg.groups        = 29; // not a multiple of slots, and not 256-byte aligned
    cfg.slots         = 4;
    cfg.verify_tokens = 5;
    cfg.layers        = 3;

    QsaSlotLayout layout;
    expect(qsa_slot_layout(cfg, &layout), "layout for 29 groups, 4 slots, 3 layers");
    // 29/4 = 7 groups per request: keys 896 -> 1024; scales 28 -> 256;
    // tail 768 -> 768; verify 5*128*2 = 1280 -> 1280.
    expect(layout.groups_per_slot == 7, "groups partitioned across requests");
    expect(layout.k_grp_off == 0, "keys at slot offset 0");
    expect(layout.k_sc_off == 1024, "scales after aligned key section");
    expect(layout.tail_off == 1280, "tail after aligned scale section");
    expect(layout.raw_off == 2048, "verify scratch after tail");
    expect(layout.slot_stride == 3328, "slot stride is aligned section sum");
    expect(layout.layer_stride == 4 * 3328, "layer stride is slots * slot stride");
    expect(layout.total_bytes == 3 * 4 * 3328, "arena bytes");

    alignas(256) uint8_t arena[3 * 4 * 3328];
    std::memset(arena, 0xA5, sizeof(arena));

    // Slot zero of layer zero retains the historical layout from the base.
    QsaSlotView s0;
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 0, 0, &s0), "layer 0 slot 0 resolves");
    expect(s0.k_grp == reinterpret_cast<int8_t*>(arena + 0), "slot 0 keys at base");
    expect(s0.k_sc == reinterpret_cast<float*>(arena + 1024), "slot 0 scales");
    expect(s0.tail == reinterpret_cast<__nv_bfloat16*>(arena + 1280), "slot 0 tail");
    expect(s0.raw_save == reinterpret_cast<__nv_bfloat16*>(arena + 2048), "slot 0 verify scratch");
    expect(s0.groups == 7 && s0.layer == 0 && s0.slot == 0, "slot 0 identity");
    expect(reinterpret_cast<uintptr_t>(s0.k_grp) % 256 == 0, "keys 256B aligned");
    expect(reinterpret_cast<uintptr_t>(s0.k_sc) % 256 == 0, "scales 256B aligned");
    expect(reinterpret_cast<uintptr_t>(s0.tail) % 256 == 0, "tail 256B aligned");
    expect(reinterpret_cast<uintptr_t>(s0.raw_save) % 256 == 0, "verify 256B aligned");

    // Two requests in the SAME layer get distinct, non-overlapping windows.
    QsaSlotView a, b;
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 1, 1, &a), "layer 1 slot 1 resolves");
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 1, 2, &b), "layer 1 slot 2 resolves");
    expect(b.k_grp == a.k_grp + layout.slot_stride, "same-layer slots are one stride apart");
    expect(reinterpret_cast<uint8_t*>(b.k_sc) == reinterpret_cast<uint8_t*>(a.k_sc) + layout.slot_stride,
           "same-layer scales are one stride apart");
    expect(reinterpret_cast<uint8_t*>(b.tail) == reinterpret_cast<uint8_t*>(a.tail) + layout.slot_stride,
           "same-layer tails are one stride apart");
    expect(reinterpret_cast<uint8_t*>(b.raw_save) == reinterpret_cast<uint8_t*>(a.raw_save) + layout.slot_stride,
           "same-layer verify scratch is one stride apart");

    a.k_grp[0] = 0x11;
    a.k_grp[6] = 0x12;
    a.k_sc[0] = 1.25f;
    a.k_sc[6] = -2.5f;
    a.tail[0] = __float2bfloat16(-1.5f);
    a.tail[QSA_SLOT_TAIL_TOKENS * QSA_SLOT_KEY_DIM - 1] = __float2bfloat16(2.25f);
    a.raw_save[0] = __float2bfloat16(0.5f);
    a.raw_save[(size_t)cfg.verify_tokens * QSA_SLOT_KEY_DIM - 1] = __float2bfloat16(-0.75f);

    b.k_grp[0] = 0x22;
    b.k_sc[0] = 3.5f;
    b.tail[0] = __float2bfloat16(4.5f);
    b.raw_save[0] = __float2bfloat16(5.5f);

    // Neighbor request writes must not disturb the first request's sentinels.
    expect(a.k_grp[0] == 0x11 && a.k_grp[6] == 0x12, "request A key sentinels survive request B");
    expect(a.k_sc[0] == 1.25f && a.k_sc[6] == -2.5f, "request A scale sentinels survive request B");
    expect(__bfloat162float(a.tail[0]) == -1.5f &&
           __bfloat162float(a.tail[QSA_SLOT_TAIL_TOKENS * QSA_SLOT_KEY_DIM - 1]) == 2.25f,
           "request A tail sentinels survive request B");
    expect(__bfloat162float(a.raw_save[0]) == 0.5f &&
           __bfloat162float(a.raw_save[(size_t)cfg.verify_tokens * QSA_SLOT_KEY_DIM - 1]) == -0.75f,
           "request A verify sentinels survive request B");
    expect(b.k_grp[0] == 0x22 && b.k_sc[0] == 3.5f, "request B sentinels");
    expect(__bfloat162float(b.tail[0]) == 4.5f && __bfloat162float(b.raw_save[0]) == 5.5f,
           "request B tail and verify sentinels");

    // Alignment padding between slot 0 keys and scales is untouched.
    expect(arena[896] == 0xA5 && arena[1023] == 0xA5, "slot 0 key padding untouched");

    // Invalid layers, slots, arenas and outputs are rejected.
    QsaSlotView bad;
    expect(!qsa_slot_view(arena, sizeof(arena), cfg, -1, 0, &bad), "reject negative layer");
    expect(!qsa_slot_view(arena, sizeof(arena), cfg, 0, -1, &bad), "reject negative slot");
    expect(!qsa_slot_view(arena, sizeof(arena), cfg, cfg.layers, 0, &bad), "reject layer past config");
    expect(!qsa_slot_view(arena, sizeof(arena), cfg, 0, cfg.slots, &bad), "reject slot past config");
    expect(!qsa_slot_view(arena, sizeof(arena) - 1, cfg, cfg.layers - 1, cfg.slots - 1, &bad),
           "reject slot truncated by arena");
    expect(!qsa_slot_view(nullptr, sizeof(arena), cfg, 0, 0, &bad), "reject null arena");
    expect(!qsa_slot_view(arena, sizeof(arena), cfg, 0, 0, nullptr), "reject null output");

    QsaSlotConfig invalid = cfg;
    invalid.groups = 0;
    expect(!qsa_slot_layout(invalid, &layout), "reject zero groups");
    invalid = cfg;
    invalid.slots = 0;
    expect(!qsa_slot_layout(invalid, &layout), "reject zero slots");
    invalid = cfg;
    invalid.verify_tokens = 0;
    expect(!qsa_slot_layout(invalid, &layout), "reject zero verify tokens");
    invalid = cfg;
    invalid.layers = 0;
    expect(!qsa_slot_layout(invalid, &layout), "reject zero layers");
    invalid = cfg;
    invalid.slots = (int)cfg.groups + 1;
    expect(!qsa_slot_layout(invalid, &layout), "reject more slots than groups");
    invalid = cfg;
    invalid.groups = SIZE_MAX;
    invalid.slots = 1;
    expect(!qsa_slot_layout(invalid, &layout), "reject key section overflow");
    invalid = cfg;
    invalid.groups = (size_t)1 << 20;
    invalid.slots = 1 << 20;
    invalid.verify_tokens = 1 << 20;
    invalid.layers = 1 << 30;
    expect(!qsa_slot_layout(invalid, &layout), "reject arena overflow");

    // Scratch verification accepts the packed arena and rejects truncation.
    expect(qsa_slot_verify(arena, sizeof(arena), cfg), "verify packed arena");
    expect(!qsa_slot_verify(arena, sizeof(arena) - 1, cfg), "reject short scratch");
    expect(!qsa_slot_verify(arena, sizeof(arena), invalid), "reject invalid config");
    expect(!qsa_slot_verify(nullptr, sizeof(arena), cfg), "reject null scratch");

    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("PASS: QSA request-slot views (groups=%zu, slots=%d, layers=%d, groups/slot=%zu, stride=%zu)\n",
           cfg.groups, cfg.slots, cfg.layers, layout.groups_per_slot, layout.slot_stride);
    return 0;
}
