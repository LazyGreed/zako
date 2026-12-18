// Host-side unit test for the checked QSA indexer slot views.
// Build: nvcc -O2 -std=c++17 tests/test_qsa_slots.cu -o /tmp/test_qsa_slots
//
// Covers the M1a acceptance: slot zero keeps the historical layout, two
// distinct sentinels survive neighbor writes, and invalid slots are rejected.

// Compile only the host-only slot-view helpers, not the full engine state.
#define ZAKO_QSA_SLOT_VIEWS_ONLY

#include "../engines/zako/csrc/core/engine_iq_state.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int g_failures = 0;

static void expect(bool cond, const char* what) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

int main() {
    constexpr size_t kGroups = 7; // deliberately not a multiple of the 256B alignment
    constexpr int    kSlots  = 3;

    QsaSlotLayout layout;
    expect(qsa_slot_layout(kGroups, &layout), "layout for 7 groups");
    // 7*128 = 896 -> 1024; 7*4 = 28 -> 256; tail 3*128*2 = 768 -> 768.
    expect(layout.k_grp_off == 0, "keys at slot offset 0");
    expect(layout.k_sc_off == 1024, "scales after aligned key section");
    expect(layout.tail_off == 1280, "tail after aligned scale section");
    expect(layout.stride == 2048, "slot stride is aligned section sum");
    expect(layout.slots_bytes(kSlots) == kSlots * 2048, "arena bytes");

    alignas(256) uint8_t arena[kSlots * 2048];
    std::memset(arena, 0xA5, sizeof(arena));

    // Slot zero retains the historical layout: keys, scales, tail from the base.
    QsaSlotView s0;
    expect(qsa_slot_view(arena, sizeof(arena), kGroups, 0, &s0), "slot 0 resolves");
    expect(s0.k_grp == reinterpret_cast<int8_t*>(arena + 0), "slot 0 keys at base");
    expect(s0.k_sc == reinterpret_cast<float*>(arena + 1024), "slot 0 scales");
    expect(s0.tail == reinterpret_cast<__nv_bfloat16*>(arena + 1280), "slot 0 tail");

    QsaSlotView s1, s2;
    expect(qsa_slot_view(arena, sizeof(arena), kGroups, 1, &s1), "slot 1 resolves");
    expect(qsa_slot_view(arena, sizeof(arena), kGroups, 2, &s2), "slot 2 resolves");
    expect(s1.k_grp == reinterpret_cast<int8_t*>(arena + 2048), "slot 1 starts after slot 0");
    expect(s2.k_grp == reinterpret_cast<int8_t*>(arena + 4096), "slot 2 starts after slot 1");

    // Two distinct sentinels written into neighboring slots survive each other.
    s0.k_grp[0] = 0x11;
    s0.tail[QSA_SLOT_TAIL_TOKENS * QSA_SLOT_KEY_DIM - 1] = __float2bfloat16(1.25f);
    s2.k_sc[0] = 2.5f;
    const uint32_t s2_bits = 0x40200000u; // 2.5f
    uint32_t s2_stored = 0;
    std::memcpy(&s2_stored, &s2.k_sc[0], sizeof(s2_stored));
    expect(s2_stored == s2_bits, "slot 2 scale sentinel");

    // Write into slot 1, then confirm slot 0 and slot 2 sentinels are untouched.
    s1.k_grp[0] = 0x22;
    s1.k_sc[0] = -7.0f;
    s1.tail[0] = __float2bfloat16(-3.5f);
    expect(s0.k_grp[0] == 0x11, "slot 0 key sentinel survives slot 1 write");
    expect(__bfloat162float(s0.tail[QSA_SLOT_TAIL_TOKENS * QSA_SLOT_KEY_DIM - 1]) == 1.25f,
           "slot 0 tail sentinel survives slot 1 write");
    expect(s2.k_sc[0] == 2.5f, "slot 2 scale sentinel survives slot 1 write");
    expect(s1.k_grp[0] == 0x22, "slot 1 key sentinel");
    expect(__bfloat162float(s1.tail[0]) == -3.5f, "slot 1 tail sentinel");
    // Alignment padding between slot 0 keys and scales is untouched.
    expect(arena[896] == 0xA5 && arena[1023] == 0xA5, "slot 0 key padding untouched");

    // Invalid slots and invalid scratch are rejected.
    QsaSlotView bad;
    expect(!qsa_slot_view(arena, sizeof(arena), kGroups, -1, &bad), "reject negative slot");
    expect(!qsa_slot_view(arena, sizeof(arena), kGroups, kSlots, &bad), "reject slot past arena");
    expect(!qsa_slot_view(arena, sizeof(arena), kGroups, 4, &bad), "reject far slot");
    expect(!qsa_slot_view(arena, 2 * 2048, kGroups, 2, &bad), "reject slot truncated by arena");
    expect(!qsa_slot_view(nullptr, sizeof(arena), kGroups, 0, &bad), "reject null arena");
    expect(!qsa_slot_view(arena, sizeof(arena), kGroups, 0, nullptr), "reject null output");
    expect(!qsa_slot_view(arena, sizeof(arena), 0, 0, &bad), "reject zero groups");
    expect(!qsa_slot_layout(0, &layout), "reject zero-group layout");

    // Scratch verification accepts the packed arena and rejects truncation.
    expect(qsa_slot_verify(arena, sizeof(arena), kGroups, kSlots), "verify packed arena");
    expect(!qsa_slot_verify(arena, sizeof(arena) - 1, kGroups, kSlots), "reject short scratch");
    expect(!qsa_slot_verify(arena, sizeof(arena), kGroups, kSlots + 1), "reject extra slot");
    expect(!qsa_slot_verify(nullptr, sizeof(arena), kGroups, kSlots), "reject null scratch");

    if (g_failures) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    printf("PASS: QSA slot views (groups=%zu, slots=%d, stride=%zu)\n",
           kGroups, kSlots, layout.stride);
    return 0;
}
