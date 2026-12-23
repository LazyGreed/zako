#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "engine_contracts.hpp"

int main() {
    using namespace bw_contract;

    // 1. Auto-detect RTX 3050 6GB contract
    {
        HardwareProfile p3050 = HardwareProfile::detect(6144);
        assert(p3050.tier == HardwareTier::RTX3050_6GB);
        assert(p3050.max_cpu_threads == 8);
        assert(p3050.max_ram_cap_mb == 10000);
        assert(p3050.max_vram_cap_mb == 5050);

        MemoryBudgetContract c;
        c.apply_profile(p3050);
        c.cpu_threads = 24;
        c.ram_cap_mb = 32768;
        c.vram_cap_mb = 6000;
        c.enforce_caps();
        assert(c.cpu_threads == 8);
        assert(c.ram_cap_mb == 10000);
        assert(c.vram_cap_mb == 5050);
        assert(c.validate_residency(1426, 10240));
        assert(!c.validate_residency(-1, 10240));
    }

    // 2. Auto-detect RTX 5070 Ti 16GB contract
    {
        HardwareProfile p5070 = HardwareProfile::detect(16303);
        assert(p5070.tier == HardwareTier::RTX5070TI_16GB);
        assert(p5070.max_cpu_threads == 12);
        assert(p5070.max_ram_cap_mb == 10000);
        assert(p5070.max_vram_cap_mb == 14250);

        MemoryBudgetContract c;
        c.apply_profile(p5070);
        c.cpu_threads = 24;
        c.ram_cap_mb = 32768;
        c.vram_cap_mb = 16000;
        c.enforce_caps();
        assert(c.cpu_threads == 12);
        assert(c.ram_cap_mb == 10000);
        assert(c.vram_cap_mb == 14250);
    }

    // 3. Env override precedence
    {
        HardwareProfile forced = HardwareProfile::detect(16303, "rtx3050");
        assert(forced.tier == HardwareTier::RTX3050_6GB);
        HardwareProfile forced2 = HardwareProfile::detect(6144, "rtx5070ti");
        assert(forced2.tier == HardwareTier::RTX5070TI_16GB);
    }

    // 4. SpeculativeStateGuard & ConfidenceVerifyPolicy
    {
        SpeculativeStateGuard g;
        g.reset(10);
        g.begin_verify(10, 8);
        g.commit_verify(5);
        assert(g.committed_pos == 15 && !g.in_verify_epoch);

        ConfidenceVerifyPolicy pol;
        pol.init_for_profile(HardwareProfile::rtx3050_6gb(), true);
        float hi[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
        float lo[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
        assert(pol.select_verify_width(hi) == 8);
        assert(pol.select_verify_width(lo) == 2);
    }


    // 5. Explicit unsupported hardware & context overflow rejection (P0)
    {
        char err[256] = {};
        assert(HardwareProfile::validate_hardware(8, 6, 5825, nullptr, err, sizeof(err)));
        assert(HardwareProfile::validate_hardware(12, 0, 16303, "rtx5070ti", err, sizeof(err)));
        assert(!HardwareProfile::validate_hardware(7, 5, 8192, nullptr, err, sizeof(err)));   // Turing rejected
        assert(!HardwareProfile::validate_hardware(8, 6, 4096, nullptr, err, sizeof(err)));   // <5 GiB rejected
        assert(!HardwareProfile::validate_hardware(8, 6, 6144, "gtx1060", err, sizeof(err))); // Unknown profile rejected

        assert(HardwareProfile::validate_context_bounds(1024, 512, 131072, true, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(0, 64, 131072, true, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(131072, 1, 131072, false, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(131000, 128, 131072, true, err, sizeof(err)));
        // 256K context + 32K max output bounds
        assert(HardwareProfile::DEFAULT_MAX_SEQ == 262144);
        assert(HardwareProfile::DEFAULT_MAX_NEW == 32768);
        assert(HardwareProfile::validate_context_bounds(229376, 32768, 262144, true, err, sizeof(err)));
        assert(HardwareProfile::validate_context_bounds(262127, 1, 262144, false, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(262128, 1, 262144, false, err, sizeof(err)));
        assert(!HardwareProfile::validate_context_bounds(230000, 32768, 262144, true, err, sizeof(err)));
    }


    // 6. AdaptiveSpecCostModel (Milestone 2: dynamic AR fallback, width selection, structured-output lookup guard)
    {
        AdaptiveSpecCostModel cm3050;
        cm3050.init_for_profile(HardwareProfile::rtx3050_6gb(), true, false);
        assert(cm3050.num_widths == 3 && cm3050.widths[0] == 4 && cm3050.widths[2] == 8);

        // Near end of generation (<=2 tokens left) -> NOSPEC_AR
        SpecDecision d_end = cm3050.select_step(2, true, true, false, 0, 0);
        assert(d_end.action == SpecAction::NOSPEC_AR && d_end.verify_width == 1);

        // High acceptance -> DFLASH2 with wide width
        cm3050.p_accept_ema = 0.92f;
        SpecDecision d_hi = cm3050.select_step(64, true, true, false, 0, 0);
        assert(d_hi.action == SpecAction::DFLASH2 && d_hi.verify_width == 8);

        // Low acceptance where spec is slower than AR -> auto-fallback to NOSPEC_AR
        cm3050.p_accept_ema = 0.15f;
        cm3050.ar_ms = 40.0f;
        cm3050.df_ms[0] = 85.0f;
        SpecDecision d_lo = cm3050.select_step(64, true, true, false, 0, 0);
        assert(d_lo.action == SpecAction::NOSPEC_AR && d_lo.verify_width == 1);

        // Periodic probe after ar_probe_interval AR steps re-enables DFLASH2 at smallest width
        for (int i = 0; i < cm3050.ar_probe_interval; ++i) cm3050.observe_ar(40.0f);
        SpecDecision d_probe = cm3050.select_step(64, true, true, false, 0, 0);
        assert(d_probe.action == SpecAction::DFLASH2 && d_probe.verify_width == 4);

        // Short structured-output lookup guard + exponential backoff
        assert(!cm3050.allow_lookup(24, 10, 4, 8, false, true));   // short structured JSON suppressed
        assert(!cm3050.allow_lookup(6, 20, 6, 8, false, false));   // rem_new < 8 suppressed
        assert(cm3050.allow_lookup(64, 12, 8, 16, true, true));    // periodic match allowed
        cm3050.observe_lookup(8, 1, 70.0f);
        assert(cm3050.lookup_cooldown == 4);
        assert(!cm3050.allow_lookup(64, 64, 8, 16, true, false));  // cooldown active

        // Cold-NVMe stall on step 0 propagates latency scale to unmeasured widths -> immediate NOSPEC_AR
        AdaptiveSpecCostModel cm_stall;
        cm_stall.init_for_profile(HardwareProfile::rtx3050_6gb(), true, false);
        cm_stall.observe_dflash(8, 4, 320.0f, 0.90f);
        SpecDecision d_stall = cm_stall.select_step(12, true, true, false, 0, 0);
        assert(d_stall.action == SpecAction::NOSPEC_AR && d_stall.verify_width == 1);

        // Unbiased geometric acceptance MLE: moderate acceptance (true p~0.65) stays on DFLASH2, not AR
        AdaptiveSpecCostModel cm_mod;
        cm_mod.init_for_profile(HardwareProfile::rtx3050_6gb(), true, false);
        for (int i = 0; i < 4; ++i) {
            cm_mod.observe_dflash(8, 1, 120.0f, 0.80f);
            cm_mod.observe_dflash(8, 5, 120.0f, 0.80f);
        }
        assert(cm_mod.p_accept_ema > 0.55f);
        SpecDecision d_mod = cm_mod.select_step(64, true, true, false, 0, 0);
        assert(d_mod.action == SpecAction::DFLASH2);

        // Unproven T=128 lookup on cold-MoE is rejected in favor of DFLASH2
        AdaptiveSpecCostModel cm_lk;
        cm_lk.init_for_profile(HardwareProfile::rtx3050_6gb(), true, false);
        SpecDecision d_lk128 = cm_lk.select_step(64, true, true, true, 128, 128);
        assert(d_lk128.action == SpecAction::DFLASH2);

        // RTX 5070 Ti profile + custom widths + sampled priors
        AdaptiveSpecCostModel cm5070;
        cm5070.init_for_profile(HardwareProfile::rtx5070ti_16gb(), true, true);
        assert(cm5070.num_widths == 2 && cm5070.widths[0] == 4 && cm5070.widths[1] == 8);
        assert(cm5070.is_sampled && cm5070.ar_ms > 12.0f);

        // GB10 30 GiB profile
        AdaptiveSpecCostModel cm_gb10;
        cm_gb10.init_for_profile(HardwareProfile::gb10_30gb(), true, false);
        assert(cm_gb10.num_widths == 2 && cm_gb10.widths[0] == 4 && cm_gb10.widths[1] == 8);
    }

    // 7. GB10 30 GiB / 8-Core Unified Memory Hardware Contract
    {
        HardwareProfile pgb10 = HardwareProfile::gb10_30gb();
        assert(pgb10.tier == HardwareTier::GB10_30GB);
        assert(std::strcmp(pgb10.name, "gb10-uma") == 0);
        assert(pgb10.max_cpu_threads >= 8 && pgb10.max_cpu_threads <= 20);
        assert(pgb10.max_ram_cap_mb == 30720);
        assert(pgb10.max_vram_cap_mb == 30720);
        assert(pgb10.default_vram_mb == 29184);
        assert(pgb10.unified_memory);

        // Auto-detect via sm_121, integrated flag, and env overrides
        assert(HardwareProfile::detect(131072, nullptr, 12, 1, true).tier == HardwareTier::GB10_30GB);
        assert(HardwareProfile::detect(65536, nullptr, 12, 0, true).tier == HardwareTier::GB10_30GB);
        assert(HardwareProfile::detect(16303, "gb10").tier == HardwareTier::GB10_30GB);
        assert(HardwareProfile::detect(16303, "dgx").tier == HardwareTier::GB10_30GB);
        assert(HardwareProfile::detect(16303, "spark").tier == HardwareTier::GB10_30GB);
        assert(HardwareProfile::detect(16303, "sm_121").tier == HardwareTier::GB10_30GB);
        assert(HardwareProfile::detect(16303, "GB10-30GB").tier == HardwareTier::GB10_30GB);

        // Budget caps clamp to 8 threads / 30720 MiB unified pool
        MemoryBudgetContract c;
        c.apply_profile(pgb10);
        c.cpu_threads = 32;
        c.ram_cap_mb = 122880;
        c.vram_cap_mb = 122880;
        c.enforce_caps();
        assert(c.cpu_threads == pgb10.max_cpu_threads);
        assert(c.ram_cap_mb == 30720);
        assert(c.vram_cap_mb == 30720);

        // validate_hardware accepts GB10 / DGX / Spark profiles & unified pool fallback
        char err[256] = {};
        assert(HardwareProfile::validate_hardware(12, 1, 131072, nullptr, err, sizeof(err), true, 131072));
        assert(HardwareProfile::validate_hardware(12, 1, 0, "gb10", err, sizeof(err), true, 131072));
        assert(HardwareProfile::validate_hardware(12, 1, 131072, "dgx", err, sizeof(err), true, 131072));
        assert(HardwareProfile::validate_hardware(12, 1, 131072, "spark", err, sizeof(err), true, 131072));
        assert(!HardwareProfile::validate_hardware(12, 1, 4096, "gb10", err, sizeof(err), true, 4096));

        // AllocationLedger unified single-pool invariant (no double-counting VRAM + pinned RAM)
        AllocationLedger ledger;
        ledger.configure_caps(30720, 30720, true);
        const size_t kMiB = 1024ULL * 1024ULL;
        int dummy_vram = 1, dummy_pin = 2;
        assert(ledger.check_before_alloc(20480ULL * kMiB, true, "experts", err, sizeof(err)));
        ledger.record_alloc(&dummy_vram, 20480ULL * kMiB, true, "experts");
        assert(ledger.check_before_alloc(8192ULL * kMiB, false, "pinned_aux", err, sizeof(err)));
        ledger.record_alloc(&dummy_pin, 8192ULL * kMiB, false, "pinned_aux");
        assert(ledger.combined_bytes() == 28672ULL * kMiB);
        // Combined 28672 + 2049 = 30721 MiB > 30720 MiB must fail closed
        assert(!ledger.check_before_alloc(2049ULL * kMiB, true, "over_vram", err, sizeof(err)));
        assert(!ledger.check_before_alloc(2049ULL * kMiB, false, "over_pin", err, sizeof(err)));
        assert(ledger.check_before_alloc(2048ULL * kMiB, true, "exact_fit", err, sizeof(err)));
    }

    // 8. PleCodec (IQ4_NL + Q5_1 O_DIRECT row layout & exact dequantization)
    {
        PleCodec iq4 = PleCodec::from_ggml_type(PleCodec::TYPE_IQ4_NL);
        assert(iq4.is_valid());
        assert(iq4.block_bytes == 18 && iq4.row_bytes == 72);
        assert(std::strcmp(iq4.type_name(), "IQ4_NL") == 0);

        PleCodec q51 = PleCodec::from_ggml_type(PleCodec::TYPE_Q5_1);
        assert(q51.is_valid());
        assert(q51.block_bytes == 24 && q51.row_bytes == 96);
        assert(std::strcmp(q51.type_name(), "Q5_1") == 0);

        assert(!PleCodec::from_ggml_type(999).is_valid());

        // Construct exact 1-row Q5_1 payload (4 blocks * 24 bytes = 96 bytes)
        // Block 0: d = 0.5 (fp16 0x3800), m = -2.0 (fp16 0xC000)
        // Block 1: d = 1.0 (fp16 0x3C00), m = 0.25 (fp16 0x3400)
        // Block 2: d = 2.0 (fp16 0x4000), m = 0.0  (fp16 0x0000)
        // Block 3: d = 0.25 (fp16 0x3400), m = 1.5 (fp16 0x3E00)
        uint8_t q51_row[PleCodec::MAX_ROW_BYTES] = {};
        const uint16_t d_bits[4] = {0x3800, 0x3C00, 0x4000, 0x3400};
        const uint16_t m_bits[4] = {0xC000, 0x3400, 0x0000, 0x3E00};
        const float d_vals[4]    = {0.5f, 1.0f, 2.0f, 0.25f};
        const float m_vals[4]    = {-2.0f, 0.25f, 0.0f, 1.5f};
        const uint32_t qh_vals[4]= {0xAAAA5555u, 0x0000FFFFu, 0xFFFF0000u, 0x12345678u};

        for (int b = 0; b < 4; ++b) {
            uint8_t* blk = q51_row + b * 24;
            std::memcpy(blk + 0, &d_bits[b], 2);
            std::memcpy(blk + 2, &m_bits[b], 2);
            std::memcpy(blk + 4, &qh_vals[b], 4);
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = static_cast<uint8_t>((j + b * 3) & 0x0F);
                uint8_t hi = static_cast<uint8_t>((15 - j + b) & 0x0F);
                blk[8 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        float out_q51[PleCodec::HEAD_DIM] = {};
        q51.dequant_row_f32(q51_row, out_q51);
        for (int b = 0; b < 4; ++b) {
            for (int j = 0; j < 16; ++j) {
                int lo4 = (j + b * 3) & 0x0F;
                int hi4 = (15 - j + b) & 0x0F;
                int q0 = lo4 | (((qh_vals[b] >> j) & 1u) << 4);
                int q1 = hi4 | (((qh_vals[b] >> (j + 16)) & 1u) << 4);
                float exp0 = d_vals[b] * static_cast<float>(q0) + m_vals[b];
                float exp1 = d_vals[b] * static_cast<float>(q1) + m_vals[b];
                assert(std::fabs(out_q51[b * 32 + j]      - exp0) < 1e-6f);
                assert(std::fabs(out_q51[b * 32 + j + 16] - exp1) < 1e-6f);
            }
        }

        // Verify IQ4_NL row dequantization remains bit-exact
        uint8_t iq4_row[72] = {};
        const uint16_t d_one = 0x3C00; // 1.0f
        for (int b = 0; b < 4; ++b) {
            uint8_t* blk = iq4_row + b * 18;
            std::memcpy(blk, &d_one, 2);
            for (int j = 0; j < 16; ++j) {
                blk[2 + j] = static_cast<uint8_t>((j & 0x0F) | (((15 - j) & 0x0F) << 4));
            }
        }
        float out_iq4[PleCodec::HEAD_DIM] = {};
        iq4.dequant_row_f32(iq4_row, out_iq4);
        static constexpr int8_t kIq4Lut[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        for (int b = 0; b < 4; ++b) {
            for (int j = 0; j < 16; ++j) {
                assert(std::fabs(out_iq4[b * 32 + j]      - static_cast<float>(kIq4Lut[j])) < 1e-6f);
                assert(std::fabs(out_iq4[b * 32 + j + 16] - static_cast<float>(kIq4Lut[15 - j])) < 1e-6f);
            }
        }
    }

    // 9. Q5_K pure-host dequantization (for Q5_K token_embd.weight rows)
    {
        uint8_t blk[176] = {};
        const uint16_t d_half = 0x3800;    // 0.5f
        const uint16_t dmin_half = 0x3400; // 0.25f
        std::memcpy(blk + 0, &d_half, 2);
        std::memcpy(blk + 2, &dmin_half, 2);
        // Set first two sub-blocks (is=0,1): sc0=2, m0=4, sc1=3, m1=1
        blk[4 + 0] = 2;
        blk[4 + 4] = 4;
        blk[4 + 1] = 3;
        blk[4 + 5] = 1;
        // High bits: qh[0] = 0x03 (both u1 and u2 set for l=0), qs[0] = (5) | (7 << 4)
        blk[16 + 0] = 0x03;
        blk[48 + 0] = static_cast<uint8_t>(5u | (7u << 4));
        float out[256] = {};
        dequant_q5_k_row_f32(blk, 256, out);
        // elem 0: (0.5 * 2) * (5 + 16) - (0.25 * 4) = 21.0 - 1.0 = 20.0
        // elem 32: (0.5 * 3) * (7 + 16) - (0.25 * 1) = 34.5 - 0.25 = 34.25
        assert(std::fabs(out[0]  - 20.0f)  < 1e-6f);
        assert(std::fabs(out[32] - 34.25f) < 1e-6f);
    }


    // 10. APX Phase 4 Static Dispatch Table & ZAKO_APX_FORCE overrides
    {
        // Numerically sensitive reductions ALWAYS locked FP32 even with ZAKO_APX_FORCE
        assert(select_apx_precision(HardwareTier::GB10_30GB, ApxOperator::NORM_SOFTMAX_ROUTER, ApxPhase::PREFILL, 2048, 0, "nvfp4") == ApxPrecision::FP32);
        // B=1 decode stays W4_GEMV across all tiers
        assert(select_apx_precision(HardwareTier::RTX3050_6GB, ApxOperator::DENSE_LINEAR, ApxPhase::DECODE_B1, 1) == ApxPrecision::W4_GEMV);
        assert(select_apx_precision(HardwareTier::GB10_30GB, ApxOperator::DENSE_LINEAR, ApxPhase::DECODE_B1, 1) == ApxPrecision::W4_GEMV);
        // Prefill winners per arch
        assert(select_apx_precision(HardwareTier::RTX3050_6GB, ApxOperator::DENSE_LINEAR, ApxPhase::PREFILL, 1024) == ApxPrecision::INT8_TC);
        assert(select_apx_precision(HardwareTier::RTX5070TI_16GB, ApxOperator::DENSE_LINEAR, ApxPhase::PREFILL, 1024) == ApxPrecision::NVFP4_E2M1);
        assert(select_apx_precision(HardwareTier::GB10_30GB, ApxOperator::ATTN_QKV_O, ApxPhase::PREFILL, 1024) == ApxPrecision::FP8_E4M3);
        assert(select_apx_precision(HardwareTier::GB10_30GB, ApxOperator::MOE_EXPERT, ApxPhase::PREFILL, 32) == ApxPrecision::NVFP4_E2M1);
        // KV cache tiering
        assert(select_apx_precision(HardwareTier::RTX3050_6GB, ApxOperator::KV_CACHE, ApxPhase::DECODE_B1, 1, 8192) == ApxPrecision::KV_INT8);
        assert(select_apx_precision(HardwareTier::RTX3050_6GB, ApxOperator::KV_CACHE, ApxPhase::DECODE_B1, 1, 24576) == ApxPrecision::KV_INT4);
        assert(select_apx_precision(HardwareTier::GB10_30GB, ApxOperator::KV_CACHE, ApxPhase::DECODE_B1, 1, 262144) == ApxPrecision::KV_FP8);
        // Deterministic ZAKO_APX_FORCE override
        assert(select_apx_precision(HardwareTier::GB10_30GB, ApxOperator::DENSE_LINEAR, ApxPhase::PREFILL, 1024, 0, "bf16") == ApxPrecision::BF16);
        assert(select_apx_precision(HardwareTier::RTX3050_6GB, ApxOperator::DENSE_LINEAR, ApxPhase::PREFILL, 1024, 0, "nvfp4") == ApxPrecision::INT8_TC);
    }

    printf("test_contracts (multi-GPU rtx3050 + rtx5070ti + gb10-30gb + Q5_1/IQ4_NL PLE + Q5_K embed): ALL PASS\n");
    return 0;
}
