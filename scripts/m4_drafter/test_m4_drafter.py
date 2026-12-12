#!/usr/bin/env python3
"""Unit tests for M4 Coding DFlash2 Drafter pipeline (Q4_0 round-trip parity, Q4IQ I/O, LoRA merge)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dflash2_model import DF_HIDDEN, DF_NUM_LAYERS, LoRALinear, plain_rmsnorm, grouped_dynamic_conv, apply_rope_128
from q4iq_io import (
    DF_Q4IQ_MAGIC,
    GGML_TYPE_BF16,
    GGML_TYPE_Q4_0,
    decode_bf16,
    dequantize_q4_0,
    encode_bf16,
    quantize_q4_0,
    read_q4iq_header,
    write_q4iq_from_template,
)

ROOT = Path(__file__).resolve().parents[2]
BASE_Q4IQ = ROOT / "models/DFlash2/dflash2_q4.q4iq"


class TestM4DrafterCodec(unittest.TestCase):
    def test_q4_0_roundtrip_parity(self):
        torch.manual_seed(0)
        w = torch.randn(16, 128, dtype=torch.float32) * 0.05
        raw1 = quantize_q4_0(w)
        self.assertEqual(len(raw1), 16 * (128 // 32) * 18)
        w_dq1 = dequantize_q4_0(raw1, (16, 128))
        self.assertTrue(torch.isfinite(w_dq1).all())

        # Second round-trip on already-quantized weights must be near-identical
        raw2 = quantize_q4_0(w_dq1)
        w_dq2 = dequantize_q4_0(raw2, (16, 128))
        rel_rmse = float(torch.sqrt(((w_dq1 - w_dq2) ** 2).mean()) / (torch.sqrt((w_dq1 ** 2).mean()) + 1e-12))
        self.assertLess(rel_rmse, 1e-3, f"Q4_0 double round-trip drift too high: {rel_rmse}")

    def test_bf16_bit_exact_roundtrip(self):
        torch.manual_seed(1)
        t = torch.randn(8, 64, dtype=torch.bfloat16)
        raw = encode_bf16(t)
        t2 = decode_bf16(raw, (8, 64))
        self.assertTrue(torch.equal(t.view(torch.uint16), t2.view(torch.uint16)))

    def test_lora_linear_merge_exact(self):
        torch.manual_seed(2)
        w = torch.randn(64, 32, dtype=torch.bfloat16) * 0.1
        layer = LoRALinear(w, rank=8, alpha=16.0)
        with torch.no_grad():
            layer.lora_b.normal_(0, 0.05)
        x = torch.randn(4, 32, dtype=torch.bfloat16)
        y_lora = layer(x)
        y_merged = torch.nn.functional.linear(x, layer.merged_weight())
        max_diff = float((y_lora.detach().float() - y_merged.float()).abs().max())
        self.assertLess(max_diff, 5e-2)

    def test_ops_finite_and_shapes(self):
        x = torch.randn(2, 8, DF_HIDDEN, dtype=torch.bfloat16)
        w = torch.ones(DF_HIDDEN, dtype=torch.bfloat16)
        xn = plain_rmsnorm(x, w)
        self.assertEqual(xn.shape, x.shape)
        self.assertTrue(torch.isfinite(xn.float()).all())

        coeffs = torch.randn(2, 8, 512, dtype=torch.bfloat16) * 0.01
        base = torch.randn(2, 2, DF_HIDDEN, dtype=torch.bfloat16) * 0.01
        yc = grouped_dynamic_conv(xn, coeffs, base, side=0)
        self.assertEqual(yc.shape, x.shape)
        self.assertTrue(torch.isfinite(yc.float()).all())

        q = torch.randn(2, 8, 16, 128, dtype=torch.bfloat16)
        pos = torch.arange(8, dtype=torch.long).unsqueeze(0).expand(2, 8)
        qr = apply_rope_128(q, pos)
        self.assertEqual(qr.shape, q.shape)
        self.assertTrue(torch.isfinite(qr.float()).all())

    @unittest.skipUnless(BASE_Q4IQ.exists(), "Baseline dflash2_q4.q4iq not present")
    def test_real_q4iq_header_and_template_roundtrip(self):
        info, metas = read_q4iq_header(BASE_Q4IQ)
        self.assertEqual(info["magic"], DF_Q4IQ_MAGIC)
        self.assertEqual(info["n_tensors"], 66)
        # Verify one Q4_0 tensor round-trip on real baseline weights
        fc_meta = next(m for m in metas if m.name == "D0.o")
        with open(BASE_Q4IQ, "rb") as f:
            f.seek(fc_meta.offset)
            raw = f.read(fc_meta.nbytes)
        w1 = dequantize_q4_0(raw, fc_meta.shape)
        raw2 = quantize_q4_0(w1)
        w2 = dequantize_q4_0(raw2, fc_meta.shape)
        rel_rmse = float(torch.sqrt(((w1 - w2) ** 2).mean()) / (torch.sqrt((w1 ** 2).mean()) + 1e-12))
        self.assertLess(rel_rmse, 0.01, f"Real D0.o Q4_0 round-trip rel_rmse={rel_rmse}")



    def test_thinking_longctx_prompt_bank(self):
        from prompt_bank_ext import build_thinking_longctx_prompts
        prompts = build_thinking_longctx_prompts()
        self.assertGreaterEqual(len(prompts), 30)
        self.assertLessEqual(len(prompts), 40)
        names = [n for n, _, _ in prompts]
        self.assertEqual(len(names), len(set(names)), "Duplicate prompt names in thinking_longctx")
        self.assertTrue(all(th for _, th, _ in prompts), "All thinking_longctx prompts must enable <think>")
        cats = {n.split("_")[1] for n in names}
        for req in ("think", "multifile", "debug", "sql", "tool"):
            self.assertIn(req, cats, f"Missing category {req} in thinking_longctx")


if __name__ == "__main__":
    unittest.main()
