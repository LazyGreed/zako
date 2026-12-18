// Host-side unit test for the checked QSA indexer request-slot views.
// Build: nvcc -O2 -std=c++17 tests/test_qsa_slots.cu -o /tmp/test_qsa_slots
//
// Covers the M1a acceptance: slot zero keeps the full legacy max_groups window,
// extra requests append separate checked windows, a max-group write (including
// scales) to slot zero cannot corrupt slot one or the next layer, uneven group
// counts stay aligned, and invalid views are rejected.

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
    // Slot 0 keeps all 29 groups: keys 3712 -> 3840; scales 116 -> 256;
    // tail 768; verify 5*128*2 = 1280. Span 6144.
    // Appended requests get ceil(29/4) = 8 groups: keys 1024; scales 32 -> 256;
    // tail 768; verify 1280. Span 3328.
    expect(layout.groups_slot0 == 29, "slot 0 keeps full max_groups");
    expect(layout.groups_per_slot == 8, "appended requests get ceil(groups/slots)");
    expect(layout.k_grp_off == 0, "keys at slot offset 0");
    expect(layout.k_sc_off == 3840, "slot 0 scales after aligned key section");
    expect(layout.tail_off == 4096, "slot 0 tail after aligned scale section");
    expect(layout.raw_off == 4864, "slot 0 verify scratch after tail");
    expect(layout.slot_stride == 6144, "slot 0 span is aligned section sum");
    expect(layout.extra_slot_stride == 3328, "appended request span");
    expect(layout.layer_stride == 6144 + 3 * 3328, "layer stride is slot 0 + extras");
    expect(layout.total_bytes == 3 * (6144 + 3 * 3328), "arena bytes");

    alignas(256) uint8_t arena[3 * (6144 + 3 * 3328)];
    std::memset(arena, 0xA5, sizeof(arena));

    // Slot zero of layer zero retains the historical layout from the base.
    QsaSlotView s0;
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 0, 0, &s0), "layer 0 slot 0 resolves");
    expect(s0.k_grp == reinterpret_cast<int8_t*>(arena + 0), "slot 0 keys at base");
    expect(s0.k_sc == reinterpret_cast<float*>(arena + 3840), "slot 0 scales");
    expect(s0.tail == reinterpret_cast<__nv_bfloat16*>(arena + 4096), "slot 0 tail");
    expect(s0.raw_save == reinterpret_cast<__nv_bfloat16*>(arena + 4864), "slot 0 verify scratch");
    expect(s0.groups == 29 && s0.layer == 0 && s0.slot == 0, "slot 0 identity");
    expect(reinterpret_cast<uintptr_t>(s0.k_grp) % 256 == 0, "keys 256B aligned");
    expect(reinterpret_cast<uintptr_t>(s0.k_sc) % 256 == 0, "scales 256B aligned");
    expect(reinterpret_cast<uintptr_t>(s0.tail) % 256 == 0, "tail 256B aligned");
    expect(reinterpret_cast<uintptr_t>(s0.raw_save) % 256 == 0, "verify 256B aligned");

    // Appended requests in the SAME layer get distinct, non-overlapping windows.
    QsaSlotView a, b;
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 1, 1, &a), "layer 1 slot 1 resolves");
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 1, 2, &b), "layer 1 slot 2 resolves");
    expect(a.groups == 8 && a.slot == 1, "slot 1 identity and groups");
    expect(b.k_grp == a.k_grp + layout.extra_slot_stride, "same-layer slots are one extra stride apart");
    expect(reinterpret_cast<uint8_t*>(b.k_sc) == reinterpret_cast<uint8_t*>(a.k_sc) + layout.extra_slot_stride,
           "same-layer scales are one extra stride apart");
    expect(reinterpret_cast<uint8_t*>(b.tail) == reinterpret_cast<uint8_t*>(a.tail) + layout.extra_slot_stride,
           "same-layer tails are one extra stride apart");
    expect(reinterpret_cast<uint8_t*>(b.raw_save) == reinterpret_cast<uint8_t*>(a.raw_save) + layout.extra_slot_stride,
           "same-layer verify scratch is one extra stride apart");

    // Slot 1 starts exactly after slot 0's full legacy span.
    QsaSlotView s0_l1, s1_l1;
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 1, 0, &s0_l1), "layer 1 slot 0 resolves");
    expect(qsa_slot_view(arena, sizeof(arena), cfg, 1, 1, &s1_l1), "layer 1 slot 1 resolves again");
    expect(s0_l1.k_grp == s0.k_grp + layout.layer_stride, "layer 1 slot 0 at layer stride");
    expect(s1_l1.k_grp == s0_l1.k_grp + layout.slot_stride, "slot 1 follows slot 0 full span");

    // Regression: a max-group write to slot 0 (last key and last scale, plus
    // tail/verify edges) must not corrupt slot 1 or the adjacent layer.
    std::memset(a.k_grp, 0x33, 8);
    a.k_sc[0] = 7.5f;
    a.tail[QSA_SLOT_TAIL_TOKENS * QSA_SLOT_KEY_DIM - 1] = __float2bfloat16(-3.5f);
    a.raw_save[(size_t)cfg.verify_tokens * QSA_SLOT_KEY_DIM - 1] = __float2bfloat16(1.75f);

    s0.k_grp[cfg.groups - 1] = 0x7F;
    s0.k_sc[cfg.groups - 1]  = -9.25f;
    s0.tail[QSA_SLOT_TAIL_TOKENS * QSA_SLOT_KEY_DIM - 1] = __float2bfloat16(2.25f);
    s0.raw_save[(size_t)cfg.verify_tokens * QSA_SLOT_KEY_DIM - 1] = __float2bfloat16(-0.75f);

    expect(a.k_grp[0] == 0x33 && a.k_grp[7] == 0x33, "slot 1 keys survive max-group slot 0 write");
    expect(a.k_sc[0] == 7.5f, "slot 1 scale survives max-group slot 0 scale write");
    expect(__bfloat162float(a.tail[QSA_SLOT_TAIL_TOKENS * QSA_SLOT_KEY_DIM - 1]) == -3.5f,
           "slot 1 tail survives slot 0 tail write");
    expect(__bfloat162float(a.raw_save[(size_t)cfg.verify_tokens * QSA_SLOT_KEY_DIM - 1]) == 1.75f,
           "slot 1 verify survives slot 0 verify write");
    expect(*reinterpret_cast<uint8_t*>(s0_l1.k_grp) == 0xA5, "next layer slot 0 keys untouched");
    expect(s0_l1.k_sc[cfg.groups - 1] != -9.25f, "next layer slot 0 last scale untouched");
    expect(s0.k_grp[cfg.groups - 1] == 0x7F && s0.k_sc[cfg.groups - 1] == -9.25f,
           "slot 0 max-group sentinels retained");

    // Alignment padding inside slot 0 is untouched by the writes above.
    expect(arena[29 * QSA_SLOT_KEY_DIM] == 0xA5 && arena[3839] == 0xA5, "slot 0 key padding untouched");
    expect(arena[3840 + 29 * sizeof(float)] == 0xA5, "slot 0 scale padding untouched");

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
    printf("PASS: QSA request-slot views (groups=%zu, slots=%d, layers=%d, slot0=%zu, extra=%zu, stride0=%zu, strideN=%zu)\n",
           cfg.groups, cfg.slots, cfg.layers, layout.groups_slot0, layout.groups_per_slot,
           layout.slot_stride, layout.extra_slot_stride);
    return 0;
}
