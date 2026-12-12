#!/usr/bin/env python3
"""Block-acceptance-aware scaled training of M4 Coding-Specialized DFlash2 Drafter.

Key design principles:
  1. Hard-target block-position-weighted Cross-Entropy (NO soft-KL -> zero repetition loops!).
  2. Survival / acceptance-utility weighting across draft slots k=1..7:
       w_k = static_w_k * ((1 - m) + m * prod_{j<k} detach(p_j))
     aligning gradients directly with expected accepted block length E[accepted].
  3. Disk-indexed lazy DFTR streaming: reads only one trajectory's hidden taps from disk at a
     time so host RAM stays well below 10,000 MiB even for 250K+ token (5+ GiB) datasets.
  4. Full BF16/FP32-master fine-tuning (`--lora-rank 0`) with linear warmup + cosine LR decay +
     gradient clipping + gradient accumulation, staying <= 11,412 MiB NVML VRAM on RTX 5070 Ti.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dflash2_model import DF_BLOCK_SIZE, DF_HIDDEN, DF_MASK_TOKEN_ID, DF_SLIDING_WIN, DFlash2Model

VOCAB_SIZE = 248320


@dataclass
class Trajectory:
    tokens: np.ndarray     # int32 [L] (includes final token from SEQ_END)
    taps_u16: np.ndarray   # uint16 [C, 10240]
    prompt_len: int


@dataclass
class TrajectoryIndex:
    """Lightweight disk-backed trajectory index (keeps host RAM < 10 MiB for 250K+ tokens)."""
    tokens: np.ndarray                    # int32 [L]
    prompt_len: int
    n_taps_rows: int                      # C = sum of n_tok across chunks
    tap_dim: int                          # 10240
    taps_chunks: List[Tuple[int, int]]    # list of (file_byte_offset, n_tok)
    file_idx: int = 0


def index_dftr_trajectories(path: str | Path, min_gen_tokens: int = 16, file_idx: int = 0) -> List[TrajectoryIndex]:
    trajs: List[TrajectoryIndex] = []
    cur_toks: List[np.ndarray] = []
    cur_chunks: List[Tuple[int, int]] = []
    prompt_len = 0
    n_taps_rows = 0
    in_seq = False

    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"DFTRv001":
            raise ValueError(f"Bad DFTR magic: {magic!r}")
        hidden, n_taps = struct.unpack("<II", f.read(8))
        tap_dim = hidden * n_taps
        tap_bytes_per_tok = tap_dim * 2
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            rec_type, n_tok = struct.unpack("<ii", hdr)
            if rec_type == 1:
                cur_toks, cur_chunks, prompt_len, n_taps_rows, in_seq = [], [], 0, 0, True
            elif rec_type == 2:
                (is_prompt,) = struct.unpack("<i", f.read(4))
                toks = np.frombuffer(f.read(n_tok * 4), dtype=np.int32).copy()
                taps_off = f.tell()
                f.seek(n_tok * tap_bytes_per_tok, os.SEEK_CUR)
                cur_toks.append(toks)
                cur_chunks.append((taps_off, n_tok))
                n_taps_rows += n_tok
                if is_prompt:
                    prompt_len += n_tok
            elif rec_type == 3:
                (final_tok,) = struct.unpack("<i", f.read(4))
                if in_seq and cur_toks:
                    all_toks = np.concatenate(cur_toks + [np.array([final_tok], dtype=np.int32)], axis=0)
                    gen_len = len(all_toks) - prompt_len
                    if gen_len >= min_gen_tokens and n_taps_rows >= prompt_len + 8:
                        trajs.append(TrajectoryIndex(
                            tokens=all_toks,
                            prompt_len=prompt_len,
                            n_taps_rows=n_taps_rows,
                            tap_dim=tap_dim,
                            taps_chunks=cur_chunks,
                            file_idx=file_idx,
                        ))
                in_seq = False
            else:
                raise ValueError(f"Unknown DFTR rec_type={rec_type}")
    return trajs


def read_taps_u16(fh: BinaryIO, traj: TrajectoryIndex, row_start: int = 0, row_end: int | None = None) -> np.ndarray:
    if row_end is None or row_end > traj.n_taps_rows:
        row_end = traj.n_taps_rows
    row_start = max(0, row_start)
    need = max(0, row_end - row_start)
    out = np.empty((need, traj.tap_dim), dtype=np.uint16)
    row_bytes = traj.tap_dim * 2
    cur = 0
    dst = 0
    for off, n_tok in traj.taps_chunks:
        c0 = cur
        c1 = cur + n_tok
        cur = c1
        ov0 = max(c0, row_start)
        ov1 = min(c1, row_end)
        if ov1 > ov0:
            take = ov1 - ov0
            fh.seek(off + (ov0 - c0) * row_bytes)
            buf = fh.read(take * row_bytes)
            out[dst : dst + take] = np.frombuffer(buf, dtype=np.uint16).reshape(take, traj.tap_dim)
            dst += take
    return out


def load_dftr_trajectories(path: str | Path, min_gen_tokens: int = 16) -> List[Trajectory]:
    """Eager loader retained for small-file compatibility."""
    idxs = index_dftr_trajectories(path, min_gen_tokens=min_gen_tokens)
    out: List[Trajectory] = []
    with open(path, "rb") as fh:
        for ti in idxs:
            out.append(Trajectory(tokens=ti.tokens, taps_u16=read_taps_u16(fh, ti), prompt_len=ti.prompt_len))
    return out


def get_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def get_nvml_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            env={**os.environ, "PATH": "/usr/lib/wsl/lib:/usr/local/cuda/bin:" + os.environ.get("PATH", "")},
            text=True,
        ).strip().splitlines()[0]
        return int(out.strip())
    except Exception:
        return -1


def sample_anchors(traj: TrajectoryIndex | Trajectory, max_blocks: int, rng: random.Random, train: bool) -> List[int]:
    C = traj.n_taps_rows if isinstance(traj, TrajectoryIndex) else traj.taps_u16.shape[0]
    L = len(traj.tokens)
    lo = max(1, traj.prompt_len - 1)
    hi = min(C, L - DF_BLOCK_SIZE)
    if hi < lo:
        return []
    all_pos = list(range(lo, hi + 1))
    if not train:
        if len(all_pos) <= max_blocks:
            return all_pos
        stride = max(1, len(all_pos) // max_blocks)
        return all_pos[::stride][:max_blocks]
    if len(all_pos) <= max_blocks:
        rng.shuffle(all_pos)
        return all_pos
    return rng.sample(all_pos, max_blocks)


def compute_block_loss_and_metrics(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    lm_head: torch.Tensor,
    slot_weights: torch.Tensor,
    survival_mix: float = 0.5,
    chunk_n: int = 8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    N = hidden.shape[0]
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    slot_hits = torch.zeros(7, device=hidden.device, dtype=torch.float32)
    accepted_sum = 0.0
    total_blocks = 0

    for i0 in range(0, N, chunk_n):
        i1 = min(N, i0 + chunk_n)
        h_c = hidden[i0:i1]
        y_c = targets[i0:i1]
        nc = h_c.shape[0]

        logits = F.linear(h_c, lm_head).float()
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_c.reshape(-1), reduction="none").view(nc, 7)

        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            match = (preds == y_c)
            slot_hits += match.float().sum(dim=0)
            prefix_match = torch.cumprod(match.int(), dim=-1)
            accepted_sum += float((1 + prefix_match.sum(dim=-1)).sum().item())
            total_blocks += nc

            if survival_mix > 0.0:
                p_gt = torch.exp(-ce.detach().clamp(max=20.0))
                surv = torch.ones_like(p_gt)
                surv[:, 1:] = torch.cumprod(p_gt[:, :-1], dim=-1)
                w = slot_weights.unsqueeze(0) * ((1.0 - survival_mix) + survival_mix * surv)
            else:
                w = slot_weights.unsqueeze(0).expand_as(ce)
            w = w / (w.sum(dim=-1, keepdim=True) + 1e-8) * 7.0

        total_loss = total_loss + (ce * w).mean() * (nc / N)

    metrics = {
        "loss": float(total_loss.detach().item()),
        "mean_accept": accepted_sum / max(1, total_blocks),
        "n_blocks": total_blocks,
    }
    for k in range(7):
        metrics[f"acc@{k+1}"] = float(slot_hits[k].item()) / max(1, total_blocks)
    return total_loss, metrics


@torch.no_grad()
def evaluate(
    model: DFlash2Model,
    trajs: List[TrajectoryIndex],
    dftr_fhs: List[BinaryIO] | BinaryIO,
    embed_mm: np.memmap,
    lm_head: torch.Tensor,
    mask_emb: torch.Tensor,
    slot_weights: torch.Tensor,
    device: torch.device,
    max_blocks_per_traj: int = 48,
) -> Dict[str, float]:
    model.eval()
    rng = random.Random(12345)
    fhs = dftr_fhs if isinstance(dftr_fhs, list) else [dftr_fhs]
    tot_loss = 0.0
    tot_acc = 0.0
    tot_blocks = 0
    slot_hits = [0.0] * 7

    for traj in trajs:
        anchors = sample_anchors(traj, max_blocks_per_traj, rng, train=False)
        if not anchors:
            continue
        ctx_lo = max(0, min(anchors) - DF_SLIDING_WIN)
        ctx_hi = min(traj.n_taps_rows, max(anchors))
        taps_np = read_taps_u16(fhs[traj.file_idx], traj, row_start=ctx_lo, row_end=ctx_hi)
        taps = torch.from_numpy(taps_np).view(torch.bfloat16).to(device, non_blocking=True)
        anc_toks = traj.tokens[anchors]
        anc_embs = torch.from_numpy(np.array(embed_mm[anc_toks], copy=True)).view(torch.bfloat16).to(device)
        anc_pos = torch.tensor(anchors, device=device, dtype=torch.long)
        targets = torch.tensor(
            np.stack([traj.tokens[p + 1 : p + 8] for p in anchors], axis=0),
            device=device,
            dtype=torch.long,
        )
        hidden = model.forward_trajectory(taps, anc_embs, mask_emb, anc_pos, ctx_offset=ctx_lo)
        _, m = compute_block_loss_and_metrics(hidden, targets, lm_head, slot_weights, survival_mix=0.5, chunk_n=8)
        nb = m["n_blocks"]
        tot_loss += m["loss"] * nb
        tot_acc += m["mean_accept"] * nb
        for k in range(7):
            slot_hits[k] += m[f"acc@{k+1}"] * nb
        tot_blocks += nb
        del taps_np, taps, anc_embs, hidden

    res = {
        "val_loss": tot_loss / max(1, tot_blocks),
        "val_mean_accept": tot_acc / max(1, tot_blocks),
        "val_blocks": tot_blocks,
    }
    for k in range(7):
        res[f"acc@{k+1}"] = slot_hits[k] / max(1, tot_blocks)
    return res


def make_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float, min_lr_ratio: float = 0.05):
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    ap = argparse.ArgumentParser(description="Train M4 Coding-Specialized DFlash2 Drafter (scaled).")
    ap.add_argument("--base-q4iq", default="models/DFlash2/dflash2_q4.q4iq")
    ap.add_argument("--dftr", default="/tmp/m4_coding_scaled.dftr")
    ap.add_argument("--data", action="append", default=None, help="One or more .dftr files (overrides --dftr)")
    ap.add_argument("--supp-repeat", type=int, default=4, help="Upsample factor for supplemental (non-primary) .dftr files")
    ap.add_argument("--io-dir", default="/tmp/m4_target_io")
    ap.add_argument("--out-ckpt", default="/tmp/m4_drafter_v2_best.pt")
    ap.add_argument("--metrics-json", default="/tmp/m4_train_v2_metrics.json")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--blocks-per-traj", type=int, default=32)
    ap.add_argument("--eval-blocks", type=int, default=48)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--lora-rank", type=int, default=0, help="LoRA rank (0 = full BF16/FP32-master fine-tuning)")
    ap.add_argument("--lora-alpha", type=float, default=128.0)
    ap.add_argument("--fp32-master", action="store_true", help="Keep trainable weights in FP32 (auto-on for lora_rank=0)")
    ap.add_argument("--no-fp32-master", action="store_true", help="Force pure BF16 weights even when lora_rank=0")
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.88, help="Geometric decay for block slots k=1..7")
    ap.add_argument("--survival-mix", type=float, default=0.5, help="Mix of dynamic survival weight [0..1]")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--chunk-n", type=int, default=8)
    ap.add_argument("--max-minutes", type=float, default=22.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    fp32_master = (args.fp32_master or args.lora_rank == 0) and (not args.no_fp32_master)

    torch.set_num_threads(min(8, os.cpu_count() or 8))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for M4 DFlash2 training"

    t_start = time.time()
    data_paths: List[str] = []
    if args.data:
        for item in args.data:
            data_paths.extend([p.strip() for p in item.split(",") if p.strip()])
    else:
        data_paths = [args.dftr]
    print(f"[train] Indexing trajectories from {data_paths}...", flush=True)
    rng = random.Random(args.seed)
    trajs: List[TrajectoryIndex] = []
    train_trajs: List[TrajectoryIndex] = []
    val_trajs: List[TrajectoryIndex] = []
    for fidx, dp in enumerate(data_paths):
        sub = index_dftr_trajectories(dp, file_idx=fidx)
        assert len(sub) >= 2, f"Need at least 2 trajectories in {dp}, found {len(sub)}"
        rng.shuffle(sub)
        nv = max(2, min(32, int(round(len(sub) * args.val_frac))))
        val_trajs.extend(sub[:nv])
        tr_sub = sub[nv:]
        rep = 1 if fidx == 0 else max(1, args.supp_repeat)
        for _ in range(rep):
            train_trajs.extend(tr_sub)
        trajs.extend(sub)
        print(f"  [src {fidx}] {dp}: total={len(sub)} train={len(tr_sub)}x{rep} val={nv} toks={sum(t.n_taps_rows for t in sub):,}", flush=True)
    total_toks = sum(t.n_taps_rows for t in trajs)
    print(
        f"[train] Indexed {len(trajs)} trajectories ({total_toks:,} tokens): "
        f"train={len(train_trajs)}, val={len(val_trajs)} | RSS={get_rss_mib():.1f} MiB",
        flush=True,
    )

    io_dir = Path(args.io_dir)
    embed_mm = np.memmap(io_dir / "embed_tokens.bf16", dtype=np.uint16, mode="r", shape=(VOCAB_SIZE, DF_HIDDEN))
    lm_head_mm = np.memmap(io_dir / "lm_head.bf16", dtype=np.uint16, mode="r", shape=(VOCAB_SIZE, DF_HIDDEN))
    lm_head = torch.from_numpy(np.array(lm_head_mm, copy=True)).view(torch.bfloat16).to(device)
    mask_emb = torch.from_numpy(np.array(embed_mm[DF_MASK_TOKEN_ID], copy=True)).view(torch.bfloat16).to(device)
    del lm_head_mm

    print(
        f"[train] Loading base DFlash2 from {args.base_q4iq} "
        f"(lora_rank={args.lora_rank}, fp32_master={fp32_master}, lr={args.lr}, grad_accum={args.grad_accum})...",
        flush=True,
    )
    model = DFlash2Model.from_q4iq(
        args.base_q4iq,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        fp32_master=fp32_master,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"[train] Trainable params: {n_trainable:,} | "
        f"VRAM_alloc={torch.cuda.memory_allocated()/1048576:.1f} MiB NVML={get_nvml_mib()} MiB | RSS={get_rss_mib():.1f} MiB",
        flush=True,
    )

    slot_weights = torch.tensor([args.gamma ** k for k in range(7)], device=device, dtype=torch.float32)

    dftr_fhs = [open(dp, "rb") for dp in data_paths]
    try:
        base_val = evaluate(
            model, val_trajs, dftr_fhs, embed_mm, lm_head, mask_emb, slot_weights, device,
            max_blocks_per_traj=args.eval_blocks,
        )
        print(
            f"[eval] Baseline (ep 0): val_loss={base_val['val_loss']:.4f} val_E[acc]={base_val['val_mean_accept']:.3f} "
            f"| acc@1..7={[round(base_val[f'acc@{k}'], 3) for k in range(1, 8)]} (blocks={base_val['val_blocks']})",
            flush=True,
        )

        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
        steps_per_epoch = max(1, (len(train_trajs) + args.grad_accum - 1) // args.grad_accum)
        total_steps = max(1, steps_per_epoch * args.epochs)
        scheduler = make_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_ratio=args.warmup_ratio)

        best_val_acc = base_val["val_mean_accept"]
        best_val_loss = base_val["val_loss"]
        saved_any = False
        peak_nvml = get_nvml_mib()
        history = [{"epoch": 0, **base_val}]

        for ep in range(1, args.epochs + 1):
            if (time.time() - t_start) / 60.0 >= args.max_minutes:
                print(f"[train] Reached max_minutes={args.max_minutes:.1f}; stopping cleanly.", flush=True)
                break

            model.train()
            order = list(range(len(train_trajs)))
            rng.shuffle(order)
            ep_loss = 0.0
            ep_acc = 0.0
            ep_blocks = 0
            optimizer.zero_grad(set_to_none=True)
            accum_cnt = 0

            for step_i, ti in enumerate(order):
                traj = train_trajs[ti]
                anchors = sample_anchors(traj, args.blocks_per_traj, rng, train=True)
                if not anchors:
                    continue
                ctx_lo = max(0, min(anchors) - DF_SLIDING_WIN)
                ctx_hi = min(traj.n_taps_rows, max(anchors))
                taps_np = read_taps_u16(dftr_fhs[traj.file_idx], traj, row_start=ctx_lo, row_end=ctx_hi)
                taps = torch.from_numpy(taps_np).view(torch.bfloat16).to(device, non_blocking=True)
                anc_toks = traj.tokens[anchors]
                anc_embs = torch.from_numpy(np.array(embed_mm[anc_toks], copy=True)).view(torch.bfloat16).to(device)
                anc_pos = torch.tensor(anchors, device=device, dtype=torch.long)
                targets = torch.tensor(
                    np.stack([traj.tokens[p + 1 : p + 8] for p in anchors], axis=0),
                    device=device,
                    dtype=torch.long,
                )

                hidden = model.forward_trajectory(taps, anc_embs, mask_emb, anc_pos, ctx_offset=ctx_lo)
                loss, m = compute_block_loss_and_metrics(
                    hidden, targets, lm_head, slot_weights, survival_mix=args.survival_mix, chunk_n=args.chunk_n
                )
                (loss / args.grad_accum).backward()
                accum_cnt += 1

                nb = m["n_blocks"]
                ep_loss += m["loss"] * nb
                ep_acc += m["mean_accept"] * nb
                ep_blocks += nb

                if accum_cnt >= args.grad_accum or (step_i + 1) == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_cnt = 0

                del taps_np, taps, anc_embs, hidden, loss
                if (step_i + 1) % 80 == 0:
                    peak_nvml = max(peak_nvml, get_nvml_mib())

            val_m = evaluate(
                model, val_trajs, dftr_fhs, embed_mm, lm_head, mask_emb, slot_weights, device,
                max_blocks_per_traj=args.eval_blocks,
            )
            peak_vram = torch.cuda.max_memory_allocated() / 1048576.0
            nvml_now = get_nvml_mib()
            peak_nvml = max(peak_nvml, nvml_now)
            rss = get_rss_mib()
            tr_loss = ep_loss / max(1, ep_blocks)
            tr_acc = ep_acc / max(1, ep_blocks)
            cur_lr = scheduler.get_last_lr()[0]
            print(
                f"[ep {ep:2d}/{args.epochs}] lr={cur_lr:.2e} train_loss={tr_loss:.4f} train_E[acc]={tr_acc:.3f} | "
                f"val_loss={val_m['val_loss']:.4f} val_E[acc]={val_m['val_mean_accept']:.3f} "
                f"acc@1..7={[round(val_m[f'acc@{k}'], 3) for k in range(1, 8)]} | "
                f"alloc={peak_vram:.0f}MiB NVML={nvml_now}MiB RSS={rss:.0f}MiB ({time.time()-t_start:.1f}s)",
                flush=True,
            )
            history.append({"epoch": ep, "lr": cur_lr, "train_loss": tr_loss, "train_mean_accept": tr_acc, **val_m})

            improved = (val_m["val_mean_accept"] > best_val_acc + 1e-4) or (
                abs(val_m["val_mean_accept"] - best_val_acc) <= 1e-4 and val_m["val_loss"] < best_val_loss
            )
            if improved or not saved_any:
                if improved:
                    best_val_acc = max(best_val_acc, val_m["val_mean_accept"])
                    best_val_loss = min(best_val_loss, val_m["val_loss"])
                saved_any = True
                state = model.export_state_dict_for_q4iq()
                torch.save({"state_dict": state, "epoch": ep, "val_metrics": val_m, "args": vars(args)}, args.out_ckpt)
                print(f"  -> Saved checkpoint to {args.out_ckpt} (val_E[acc]={val_m['val_mean_accept']:.3f})", flush=True)
    finally:
        for fh in dftr_fhs:
            fh.close()

    summary = {
        "n_trajs": len(trajs),
        "n_train": len(train_trajs),
        "n_val": len(val_trajs),
        "total_tokens": total_toks,
        "lora_rank": args.lora_rank,
        "fp32_master": fp32_master,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "baseline_val": base_val,
        "best_val_mean_accept": best_val_acc,
        "best_val_loss": best_val_loss,
        "peak_vram_alloc_mib": round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
        "peak_nvml_mib": peak_nvml,
        "rss_mib": round(get_rss_mib(), 1),
        "elapsed_s": round(time.time() - t_start, 1),
        "history": history,
    }
    Path(args.metrics_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train] DONE:", json.dumps({k: v for k, v in summary.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
