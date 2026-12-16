"""Bit-exact C++ <-> Python round-trip & LAN transfer math tests for P/D wire format."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "engines" / "zako" / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from zako_serving.pd_wire import (
    PD_WIRE_MAGIC,
    PD_WIRE_VERSION,
    PdKvMode,
    PdWireError,
    RadixGdnCheckpointWire,
    decode_pd_frame,
    encode_pd_frame,
    estimate_lan_transfer_ms,
    estimate_qwen4_frame_bytes,
    hash_model_id,
    qwen4_gdn_checkpoint_sizes,
    qwen4_kv_page_stride_bytes,
)


class TestPdWireFormat(unittest.TestCase):
    def test_qwen4_exact_page_strides_and_gdn_sizes(self) -> None:
        self.assertEqual(qwen4_kv_page_stride_bytes(PdKvMode.BF16), 5_242_880)
        self.assertEqual(qwen4_kv_page_stride_bytes(PdKvMode.INT8), 2_785_280)
        self.assertEqual(qwen4_kv_page_stride_bytes(PdKvMode.NVFP4), 1_474_560)
        self.assertEqual(qwen4_kv_page_stride_bytes(PdKvMode.INT4), 1_474_560)

        gdn = qwen4_gdn_checkpoint_sizes(include_idx_tail=True)
        # 30 * 32 * 128 * 128 = 15.0 MiB q8 + 480 KiB scales = 15.46875 MiB (~15.5 MiB)
        self.assertEqual(gdn["gdn_state_q8_bytes"], 15_728_640)
        self.assertEqual(gdn["gdn_state_sc_bytes"], 491_520)
        self.assertEqual(gdn["gdn_recurrent_total_bytes"], 16_220_160)
        self.assertEqual(gdn["gdn_conv_bytes"], 2_949_120)
        self.assertEqual(gdn["ple_conv_bytes"], 147_456)
        self.assertEqual(gdn["idx_tail_bytes"], 7_680)
        self.assertEqual(gdn["raw_total_bytes"], 19_324_416)
        self.assertEqual(gdn["wire_section_bytes"], 19_324_480)

    def test_python_roundtrip_and_zero_copy_decode(self) -> None:
        hashes = [0x1111222233334444, 0x5555666677778888, 0x9999AAAABBBBCCCC]
        stride = 512
        kv = bytes((i * 29 + 5) & 0xFF for i in range(len(hashes) * stride))
        ckpt = RadixGdnCheckpointWire(
            pos=768,
            has_next_tok=True,
            next_tok=151645,
            ple_prev=(1234, 5678),
            gdn_state_q8=bytes((i * 7) & 0xFF for i in range(256)),
            gdn_state_sc=struct.pack("<16f", *[0.125 * (i + 1) for i in range(16)]),
            gdn_conv=struct.pack("<32f", *[-0.5 + 0.05 * i for i in range(32)]),
            ple_conv=struct.pack("<24H", *[0x3C00 + i for i in range(24)]),
            idx_tail=struct.pack("<12H", *[0x4000 + i for i in range(12)]),
        )

        wire = encode_pd_frame(
            model_hash=hash_model_id("qwen4-35b-a3b"),
            seq_len=768,
            kv_mode=PdKvMode.INT8,
            page_hashes=hashes,
            kv_pages=kv,
            page_stride_bytes=stride,
            page_tokens=256,
            gdn_ckpt=ckpt,
        )

        view = decode_pd_frame(wire, verify_checksum=True)
        self.assertEqual(view.header.magic, PD_WIRE_MAGIC)
        self.assertEqual(view.header.version, PD_WIRE_VERSION)
        self.assertEqual(view.header.kv_mode, PdKvMode.INT8)
        self.assertEqual(view.header.seq_len, 768)
        self.assertEqual(list(view.page_hashes), hashes)
        self.assertIsInstance(view.kv_pages, memoryview)
        self.assertEqual(view.kv_pages.tobytes(), kv)
        self.assertIsNotNone(view.gdn_ckpt)
        assert view.gdn_ckpt is not None
        self.assertEqual(view.gdn_ckpt.pos, 768)
        self.assertTrue(view.gdn_ckpt.has_next_tok)
        self.assertEqual(view.gdn_ckpt.next_tok, 151645)
        self.assertEqual(view.gdn_ckpt.ple_prev, (1234, 5678))
        self.assertEqual(bytes(view.gdn_ckpt.gdn_state_q8), ckpt.gdn_state_q8)
        self.assertEqual(bytes(view.gdn_ckpt.gdn_state_sc), ckpt.gdn_state_sc)
        self.assertEqual(bytes(view.gdn_ckpt.gdn_conv), ckpt.gdn_conv)
        self.assertEqual(bytes(view.gdn_ckpt.ple_conv), ckpt.ple_conv)
        self.assertEqual(bytes(view.gdn_ckpt.idx_tail), ckpt.idx_tail)

        # Bit-flip rejection
        corrupted = bytearray(wire)
        corrupted[80] ^= 0x01
        with self.assertRaises(PdWireError):
            decode_pd_frame(corrupted, verify_checksum=True)

    def test_cpp_python_bidirectional_bit_exact_roundtrip(self) -> None:
        cpp_src = REPO_ROOT / "tests" / "test_pd_wire_format.cpp"
        inc_dir = REPO_ROOT / "engines" / "zako" / "csrc" / "include"
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "test_pd_wire_format"
            subprocess.run(
                ["g++", "-O2", "-std=c++17", f"-I{inc_dir}", str(cpp_src), "-o", str(exe)],
                check=True,
            )
            # 1. Run C++ unit suite
            res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("ALL C++ UNIT TESTS PASSED", res.stdout)

            # 2. C++ -> Python -> re-encode -> bit-exact match
            cpp_bin = Path(td) / "from_cpp.zkpd"
            subprocess.run([str(exe), "--write", str(cpp_bin)], check=True)
            raw_cpp = cpp_bin.read_bytes()
            view = decode_pd_frame(raw_cpp, verify_checksum=True)
            self.assertEqual(view.header.model_hash, hash_model_id("qwen4-35b-a3b"))
            self.assertEqual(view.header.kv_mode, PdKvMode.NVFP4)
            self.assertEqual(view.header.seq_len, 768)
            self.assertEqual(view.header.num_pages, 3)
            self.assertIsNotNone(view.gdn_ckpt)

            reencoded_py = encode_pd_frame(
                model_hash=view.header.model_hash,
                seq_len=view.header.seq_len,
                kv_mode=view.header.kv_mode,
                page_hashes=view.page_hashes,
                kv_pages=view.kv_pages,
                page_stride_bytes=view.header.page_stride_bytes,
                page_tokens=view.header.page_tokens,
                gdn_ckpt=view.gdn_ckpt,
            )
            self.assertEqual(bytes(reencoded_py), raw_cpp)

            # 3. Python -> C++ -> verify & re-encode bit-exact match
            py_bin = Path(td) / "from_py.zkpd"
            py_frame = encode_pd_frame(
                model_hash=hash_model_id("qwen4-35b-a3b"),
                seq_len=16384,
                kv_mode=PdKvMode.INT8,
                page_hashes=[0xABCD0000 + i for i in range(4)],
                kv_pages=bytes((i * 11) & 0xFF for i in range(4 * 256)),
                page_stride_bytes=256,
                page_tokens=256,
                gdn_ckpt=RadixGdnCheckpointWire(
                    pos=16384,
                    has_next_tok=False,
                    next_tok=0,
                    ple_prev=(77, 88),
                    gdn_state_q8=bytes(range(128)),
                    gdn_state_sc=struct.pack("<8f", *[1.0 + i for i in range(8)]),
                    gdn_conv=struct.pack("<8f", *[0.5 * i for i in range(8)]),
                    ple_conv=struct.pack("<16H", *range(16)),
                    idx_tail=b"",
                ),
            )
            py_bin.write_bytes(py_frame)
            verify = subprocess.run(
                [str(exe), "--verify", str(py_bin)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("OK seq_len=16384", verify.stdout)

    def test_lan_transfer_budget_8k_16k_32k(self) -> None:
        # Sanity check monotonic sizes and realistic LAN transfer budgets
        for seq_len in (8192, 16384, 32768):
            sz_fp4 = estimate_qwen4_frame_bytes(seq_len, PdKvMode.NVFP4)
            sz_i8 = estimate_qwen4_frame_bytes(seq_len, PdKvMode.INT8)
            sz_bf16 = estimate_qwen4_frame_bytes(seq_len, PdKvMode.BF16)
            self.assertLess(sz_fp4, sz_i8)
            self.assertLess(sz_i8, sz_bf16)
            t10 = estimate_lan_transfer_ms(sz_fp4, 10.0)
            t25 = estimate_lan_transfer_ms(sz_fp4, 2.5)
            t1 = estimate_lan_transfer_ms(sz_fp4, 1.0)
            self.assertLess(t10, t25)
            self.assertLess(t25, t1)


if __name__ == "__main__":
    unittest.main()
