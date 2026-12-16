#!/usr/bin/env python3
"""Pack LookAtMyQuant-5.3-13.5GB native rtr3/rtr4 experts + switchable routers for ampere_q4km."""
import argparse
import json
import os
import struct
import time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import safe_open

LAMQ_META_MAGIC = 0x31514D414C4E434E  # "NCNLAMQ1"
NUM_LAYERS = 40
NUM_EXPERTS = 256


def align64(x: int) -> int:
    return (x + 63) & ~63


def align4096(x: int) -> int:
    return (x + 4095) & ~4095


def fmt_to_k(fmt: str) -> int:
    if fmt == "rtr3":
        return 3
    if fmt == "rtr4":
        return 4
    raise ValueError(f"Unsupported LAMQ expert format: {fmt}")


def pack_one_blob(
    gu_k: int, dn_k: int,
    gu_codes: bytes, gu_scales: bytes, gu_sout: bytes,
    dn_codes: bytes, dn_scales: bytes, dn_sin: bytes, dn_sout: bytes,
) -> tuple[bytes, tuple[int, ...]]:
    off = 64  # 64B header
    gu_codes_off = off; off = align64(off + len(gu_codes))
    gu_scales_off = off; off = align64(off + len(gu_scales))
    gu_sout_off = off; off = align64(off + len(gu_sout))
    dn_codes_off = off; off = align64(off + len(dn_codes))
    dn_scales_off = off; off = align64(off + len(dn_scales))
    dn_sin_off = off; off = align64(off + len(dn_sin))
    dn_sout_off = off; off = align64(off + len(dn_sout))
    total_bytes = off

    buf = bytearray(total_bytes)
    struct.pack_into(
        "<10I", buf, 0,
        gu_k, dn_k,
        gu_codes_off, gu_scales_off, gu_sout_off,
        dn_codes_off, dn_scales_off, dn_sin_off, dn_sout_off,
        total_bytes,
    )
    buf[gu_codes_off:gu_codes_off + len(gu_codes)] = gu_codes
    buf[gu_scales_off:gu_scales_off + len(gu_scales)] = gu_scales
    buf[gu_sout_off:gu_sout_off + len(gu_sout)] = gu_sout
    buf[dn_codes_off:dn_codes_off + len(dn_codes)] = dn_codes
    buf[dn_scales_off:dn_scales_off + len(dn_scales)] = dn_scales
    buf[dn_sin_off:dn_sin_off + len(dn_sin)] = dn_sin
    buf[dn_sout_off:dn_sout_off + len(dn_sout)] = dn_sout
    offs = (gu_codes_off, gu_scales_off, gu_sout_off, dn_codes_off, dn_scales_off, dn_sin_off, dn_sout_off)
    return bytes(buf), offs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lamq-dir", default=str(Path.home() / ".cache/qwen4/models/LookAtMyQuant-5.3-13.5GB"))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    lamq_dir = Path(args.lamq_dir)
    out_dir = Path(args.out_dir) if args.out_dir else lamq_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_bin_path = out_dir / "lamq_experts.bin"
    meta_bin_path = out_dir / "lamq_meta.bin"

    t0 = time.perf_counter()
    with safe_open(str(lamq_dir / "luts.safetensors"), framework="pt") as sf:
        lut_rtr3 = sf.get_tensor("rtr3").float().contiguous().numpy()
        lut_rtr4 = sf.get_tensor("rtr4").float().contiguous().numpy()
    assert lut_rtr3.shape == (4096,) and lut_rtr4.shape == (4096,)

    routers = np.zeros((4, NUM_LAYERS, NUM_EXPERTS, 2048), dtype=np.float32)
    mode_names = ("stock", "balanced", "sweetspot", "turbo")
    with safe_open(str(lamq_dir / "steering.safetensors"), framework="pt") as sf:
        ram_mask = sf.get_tensor("split.ram_mask").to(torch.uint8).contiguous().numpy()
        assert ram_mask.shape == (NUM_LAYERS, NUM_EXPERTS)
        for mi, mname in enumerate(mode_names):
            for l in range(NUM_LAYERS):
                routers[mi, l] = sf.get_tensor(f"split.routers.{mname}.layer_{l:02d}").float().contiguous().numpy()

    gu_s_in = np.zeros((NUM_LAYERS, 2048), dtype=np.float32)
    # Per-expert entry: <Q11I = 52 bytes (padded to 56? use <Q12I = 56 bytes, 8B aligned!)
    # fields: file_off (u64), nbytes, gu_k, dn_k, is_hot, gu_codes_off, gu_scales_off, gu_sout_off,
    #         dn_codes_off, dn_scales_off, dn_sin_off, dn_sout_off, pad
    entries_meta = []

    cur_off = 0
    hot_total = 0
    cold_total = 0
    with open(exp_bin_path, "wb") as f_exp:
        for l in range(NUM_LAYERS):
            meta_l = json.loads((lamq_dir / f"layer_{l:02d}_meta.json").read_text())
            em = meta_l["experts"]
            cold_index = em["cold_index"]
            cold_f = open(lamq_dir / f"layer_{l:02d}_cold.bin", "rb")

            with safe_open(str(lamq_dir / f"layer_{l:02d}_packed.safetensors"), framework="pt") as sf:
                gu_s_in[l] = sf.get_tensor("exp.gu.s_in").float().contiguous().numpy()
                # Load hot slabs into memory for this layer
                hot_gu = {}
                hot_dn = {}
                for fmt in ("rtr3", "rtr4"):
                    if f"exp.gu.{fmt}.eids" in sf.keys():
                        eids = sf.get_tensor(f"exp.gu.{fmt}.eids").numpy()
                        codes = sf.get_tensor(f"exp.gu.{fmt}.codes").contiguous().numpy()
                        scales = sf.get_tensor(f"exp.gu.{fmt}.scales").contiguous().numpy()
                        sout = sf.get_tensor(f"exp.gu.{fmt}.s_out_bits").contiguous().numpy()
                        for slot, eid in enumerate(eids):
                            hot_gu[int(eid)] = (fmt_to_k(fmt), codes[slot].tobytes(), scales[slot].tobytes(), sout[slot].tobytes())
                    if f"exp.dn.{fmt}.eids" in sf.keys():
                        eids = sf.get_tensor(f"exp.dn.{fmt}.eids").numpy()
                        codes = sf.get_tensor(f"exp.dn.{fmt}.codes").contiguous().numpy()
                        scales = sf.get_tensor(f"exp.dn.{fmt}.scales").contiguous().numpy()
                        sin = sf.get_tensor(f"exp.dn.{fmt}.s_in_bits").contiguous().numpy()
                        sout = sf.get_tensor(f"exp.dn.{fmt}.s_out_bits").contiguous().numpy()
                        for slot, eid in enumerate(eids):
                            hot_dn[int(eid)] = (fmt_to_k(fmt), codes[slot].tobytes(), scales[slot].tobytes(), sin[slot].tobytes(), sout[slot].tobytes())

            for e in range(NUM_EXPERTS):
                if e in hot_gu:
                    gu_k, gu_c, gu_sc, gu_so = hot_gu[e]
                    dn_k, dn_c, dn_sc, dn_si, dn_so = hot_dn[e]
                    is_hot = 1
                    hot_total += 1
                else:
                    ci = cold_index[str(e)]
                    gu_k = fmt_to_k(ci["gu_fmt"])
                    dn_k = fmt_to_k(ci["dn_fmt"])
                    cold_f.seek(ci["offset"])
                    raw = cold_f.read(ci["nbytes"])
                    parts = {}
                    pos = 0
                    for pt in ci["parts"]:
                        parts[(pt["side"], pt["name"])] = raw[pos:pos + pt["nbytes"]]
                        pos += pt["nbytes"]
                    gu_c = parts[("gu", "codes")]
                    gu_sc = parts[("gu", "scales")]
                    gu_so = parts[("gu", "s_out_bits")]
                    dn_c = parts[("dn", "codes")]
                    dn_sc = parts[("dn", "scales")]
                    dn_si = parts[("dn", "s_in_bits")]
                    dn_so = parts[("dn", "s_out_bits")]
                    is_hot = 0
                    cold_total += 1

                blob, offs = pack_one_blob(gu_k, dn_k, gu_c, gu_sc, gu_so, dn_c, dn_sc, dn_si, dn_so)
                # 4096B align every expert for zero-copy O_DIRECT!
                padded_len = align4096(len(blob))
                f_exp.write(blob)
                if padded_len > len(blob):
                    f_exp.write(b"\x00" * (padded_len - len(blob)))
                entries_meta.append((cur_off, len(blob), gu_k, dn_k, is_hot, *offs, 0))
                cur_off += padded_len

            cold_f.close()
            if (l + 1) % 10 == 0:
                print(f"  Packed layers 0..{l} ({time.perf_counter() - t0:.1f}s, {cur_off/1024**3:.2f} GiB)", flush=True)

    # Write lamq_meta.bin
    with open(meta_bin_path, "wb") as f_m:
        f_m.write(struct.pack("<QIII", LAMQ_META_MAGIC, 1, NUM_LAYERS, NUM_EXPERTS))
        f_m.write(lut_rtr3.tobytes())
        f_m.write(lut_rtr4.tobytes())
        f_m.write(gu_s_in.tobytes())
        f_m.write(ram_mask.tobytes())
        f_m.write(routers.tobytes())
        for ent in entries_meta:
            f_m.write(struct.pack("<Q12I", *ent))

    dt = time.perf_counter() - t0
    print(f"DONE in {dt:.1f}s! hot={hot_total}, cold={cold_total}")
    print(f"  {exp_bin_path}: {cur_off/1024**3:.3f} GiB")
    print(f"  {meta_bin_path}: {os.path.getsize(meta_bin_path)/1024**2:.2f} MiB")


if __name__ == "__main__":
    main()
