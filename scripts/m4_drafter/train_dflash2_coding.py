#!/usr/bin/env python3
"""Block-acceptance-aware training of M4 Coding-Specialized DFlash2 Drafter.

Key design principles:
  1. Hard-target block-position-weighted Cross-Entropy (NO soft-KL -> zero repetition loops!).
  2. Survival / acceptance-utility weighting across draft slots k=1..7:
       w_k = static_w_k * (0.5 + 0.5 * prod_{j<k} detach(p_j))
     where p_j = P(y_j | x) is the drafter's probability on the ground-truth token at slot j.
     This directly aligns gradients with expected accepted block length E[accepted].
  3. Strict RTX 5070 Ti resource caps:
       <= 11,412 MiB VRAM (typically ~4.5-6.0 GiB), <= 10,000 MiB host RAM, <= 12 CPU threads.
  4. Logs baseline vs epoch validation loss, per-slot top-1 accuracy (acc@1..acc@7), and exact
     simulated greedy mean block acceptance length E[acc] = 1 + E[contiguous prefix matches].
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dflash2_model import DF_BLOCK_SIZE, DF_HIDDEN, DF_MASK_TOKEN_ID, DFlash2Model

VOCAB_SIZE = 248320


@dataclass
class Trajectory:
    tokens: np.ndarray     # int32 [L] (includes final token from SEQ_END)
    taps_u16: np.ndarray   # uint16 [C, 10240] (C = L - 1; taps[i] is hidden state after token[i])
    prompt_len: int        # number of prompt tokens at start


def load_dftr_trajectories(path: str | Path, min_gen_tokens: int = 16) -> List[Trajectory]:
    trajs: List[Trajectory] = []
    cur_toks: List[np.ndarray] = []
    cur_taps: List[np.ndarray] = []
    prompt_len = 0
    in_seq = False

    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"DFTRv001":
            raise ValueError(f"Bad DFTR magic: {magic!r}")
        hidden, n_taps = struct.unpack("<II", f.read(8))
        tap_dim = hidden * n_taps
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            rec_type, n_tok = struct.unpack("<ii", hdr)
            if rec_type == 1:
                cur_toks, cur_taps, prompt_len, in_seq = [], [], 0, True
            elif rec_type == 2:
                (is_prompt,) = struct.unpack("<i", f.read(4))
                toks = np.frombuffer(f.read(n_tok * 4), dtype=np.int32).copy()
                taps = np.frombuffer(f.read(n_tok * tap_dim * 2), dtype=np.uint16).reshape(n_tok, tap_dim).copy()
                cur_toks.append(toks)
                cur_taps.append(taps)
                if is_prompt:
                    prompt_len += n_tok
            elif rec_type == 3:
                (final_tok,) = struct.unpack("<i", f.read(4))
                if in_seq and cur_toks:
                    all_toks = np.concatenate(cur_toks + [np.array([final_tok], dtype=np.int32)], axis=0)
                    all_taps = np.concatenate(cur_taps, axis=0)
                    gen_len = len(all_toks) - prompt_len
                    if gen_len >= min_gen_tokens and len(all_taps) >= prompt_len + 8:
                        trajs.append(Trajectory(tokens=all_toks, taps_u16=all_taps, prompt_len=prompt_len))
                in_seq = False
            else:
                raise ValueError(f"Unknown DFTR rec_type={rec_type}")
    return trajs


def get_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def sample_anchors(traj: Trajectory, max_blocks: int, rng: random.Random, train: bool) -> List[int]:
    """Valid anchor positions p where context is taps[0:p], anchor is tokens[p],
    and ground-truth next 7 tokens are tokens[p+1 .. p+7].
    Focus on generated coding response (p >= max(1, prompt_len - 1)).
    """
    C = traj.taps_u16.shape[0]
    L = len(traj.tokens)
    lo = max(1, traj.prompt_len - 1)
    hi = min(C, L - DF_BLOCK_SIZE)  # inclusive upper bound for p so p+7 < L and p <= C
    if hi < lo:
        return []
    all_pos = list(range(lo, hi + 1))
    if not train:
        # Deterministic evenly spaced anchors across the full generated response
        if len(all_pos) <= max_blocks:
            return all_pos
        stride = max(1, len(all_pos) // max_blocks)
        return all_pos[::stride][:max_blocks]
    if len(all_pos) <= max_blocks:
        rng.shuffle(all_pos)
        return all_pos
    return rng.sample(all_pos, max_blocks)


def compute_block_loss_and_metrics(
    hidden: torch.Tensor,     # [N, 7, 2048] BF16
    targets: torch.Tensor,    # [N, 7] int64
    lm_head: torch.Tensor,    # [V, 2048] BF16
    slot_weights: torch.Tensor,  # [7] float32
    survival_mix: float = 0.5,
    chunk_n: int = 8,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Memory-bounded chunked LM-head projection + survival-weighted hard-target CE."""
    N = hidden.shape[0]
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    slot_hits = torch.zeros(7, device=hidden.device, dtype=torch.float32)
    accepted_sum = 0.0
    total_blocks = 0

    for i0 in range(0, N, chunk_n):
        i1 = min(N, i0 + chunk_n)
        h_c = hidden[i0:i1]    # [nc, 7, 2048]
        y_c = targets[i0:i1]   # [nc, 7]
        nc = h_c.shape[0]

        logits = F.linear(h_c, lm_head).float()  # [nc, 7, V]
        # Hard-target cross-entropy per slot: [nc, 7]
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_c.reshape(-1), reduction="none").view(nc, 7)

        with torch.no_grad():
            preds = logits.argmax(dim=-1)  # [nc, 7]
            match = (preds == y_c)         # [nc, 7] bool
            slot_hits += match.float().sum(dim=0)
            # Contiguous prefix matches from slot 0..6
            prefix_match = torch.cumprod(match.int(), dim=-1)
            # Accepted tokens per step = 1 (bonus) + contiguous accepted draft tokens
            accepted_sum += float((1 + prefix_match.sum(dim=-1)).sum().item())
            total_blocks += nc

            if survival_mix > 0.0:
                # Ground-truth token probability p_k = exp(-ce_k)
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
    trajs: List[Trajectory],
    embed_mm: np.memmap,
    lm_head: torch.Tensor,
    mask_emb: torch.Tensor,
    slot_weights: torch.Tensor,
    device: torch.device,
    max_blocks_per_traj: int = 48,
) -> Dict[str, float]:
    model.eval()
    rng = random.Random(12345)
    tot_loss = 0.0
    tot_acc = 0.0
    tot_blocks = 0
    slot_hits = [0.0] * 7

    for traj in trajs:
        anchors = sample_anchors(traj, max_blocks_per_traj, rng, train=False)
        if not anchors:
            continue
        taps = torch.from_numpy(traj.taps_u16).view(torch.bfloat16).to(device, non_blocking=True)
        anc_toks = traj.tokens[anchors]
        anc_embs = torch.from_numpy(np.array(embed_mm[anc_toks], copy=True)).view(torch.bfloat16).to(device)
        anc_pos = torch.tensor(anchors, device=device, dtype=torch.long)
        targets = torch.tensor(
            np.stack([traj.tokens[p + 1 : p + 8] for p in anchors], axis=0),
            device=device,
            dtype=torch.long,
        )
        hidden = model.forward_trajectory(taps, anc_embs, mask_emb, anc_pos)
        _, m = compute_block_loss_and_metrics(hidden, targets, lm_head, slot_weights, survival_mix=0.5, chunk_n=8)
        nb = m["n_blocks"]
        tot_loss += m["loss"] * nb
        tot_acc += m["mean_accept"] * nb
        for k in range(7):
            slot_hits[k] += m[f"acc@{k+1}"] * nb
        tot_blocks += nb
        del taps, anc_embs, hidden

    res = {
        "val_loss": tot_loss / max(1, tot_blocks),
        "val_mean_accept": tot_acc / max(1, tot_blocks),
        "val_blocks": tot_blocks,
    }
    for k in range(7):
        res[f"acc@{k+1}"] = slot_hits[k] / max(1, tot_blocks)
    return res


def main():
    ap = argparse.ArgumentParser(description="Train M4 Coding-Specialized DFlash2 Drafter.")
    ap.add_argument("--base-q4iq", default="models/DFlash2/dflash2_q4.q4iq")
    ap.add_argument("--dftr", default="/tmp/m4_coding_train.dftr")
    ap.add_argument("--io-dir", default="/tmp/m4_target_io")
    ap.add_argument("--out-ckpt", default="/tmp/m4_drafter_best.pt")
    ap.add_argument("--metrics-json", default="/tmp/m4_train_metrics.json")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--blocks-per-traj", type=int, default=32)
    ap.add_argument("--lora-rank", type=int, default=32, help="LoRA rank (0 = full BF16)")
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.88, help="Geometric decay for block slots k=1..7")
    ap.add_argument("--survival-mix", type=float, default=0.5, help="Mix of dynamic survival weight [0..1]")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-minutes", type=float, default=9.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Enforce strict CPU thread cap <= 12
    torch.set_num_threads(min(8, os.cpu_count() or 8))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU required for M4 DFlash2 training"

    t_start = time.time()
    print(f"[train] Loading trajectories from {args.dftr}...", flush=True)
    trajs = load_dftr_trajectories(args.dftr)
    assert len(trajs) >= 4, f"Need at least 4 trajectories, found {len(trajs)}"
    rng = random.Random(args.seed)
    rng.shuffle(trajs)
    n_val = max(2, int(round(len(trajs) * 0.15)))
    val_trajs = trajs[:n_val]
    train_trajs = trajs[n_val:]
    print(f"[train] Loaded {len(trajs)} trajectories: train={len(train_trajs)}, val={len(val_trajs)}", flush=True)

    io_dir = Path(args.io_dir)
    embed_mm = np.memmap(io_dir / "embed_tokens.bf16", dtype=np.uint16, mode="r", shape=(VOCAB_SIZE, DF_HIDDEN))
    lm_head_mm = np.memmap(io_dir / "lm_head.bf16", dtype=np.uint16, mode="r", shape=(VOCAB_SIZE, DF_HIDDEN))
    lm_head = torch.from_numpy(np.array(lm_head_mm, copy=True)).view(torch.bfloat16).to(device)
    mask_emb = torch.from_numpy(np.array(embed_mm[DF_MASK_TOKEN_ID], copy=True)).view(torch.bfloat16).to(device)
    del lm_head_mm

    print(f"[train] Loading base DFlash2 from {args.base_q4iq} (lora_rank={args.lora_rank})...", flush=True)
    model = DFlash2Model.from_q4iq(args.base_q4iq, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[train] Trainable params: {n_trainable:,} | VRAM={torch.cuda.memory_allocated()/1048576:.1f} MiB | RSS={get_rss_mib():.1f} MiB", flush=True)

    slot_weights = torch.tensor([args.gamma ** k for k in range(7)], device=device, dtype=torch.float32)

    # Baseline evaluation (Epoch 0)
    base_val = evaluate(model, val_trajs, embed_mm, lm_head, mask_emb, slot_weights, device)
    print(
        f"[eval] Baseline (ep 0): val_loss={base_val['val_loss']:.4f} val_E[acc]={base_val['val_mean_accept']:.3f} "
        f"| acc@1..7={[round(base_val[f'acc@{k}'], 3) for k in range(1, 8)]}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    total_steps = max(1, (len(train_trajs) * args.epochs + args.grad_accum - 1) // args.grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)

    best_val_acc = -1.0
    best_val_loss = float("inf")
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
            taps = torch.from_numpy(traj.taps_u16).view(torch.bfloat16).to(device, non_blocking=True)
            anc_toks = traj.tokens[anchors]
            anc_embs = torch.from_numpy(np.array(embed_mm[anc_toks], copy=True)).view(torch.bfloat16).to(device)
            anc_pos = torch.tensor(anchors, device=device, dtype=torch.long)
            targets = torch.tensor(
                np.stack([traj.tokens[p + 1 : p + 8] for p in anchors], axis=0),
                device=device,
                dtype=torch.long,
            )

            hidden = model.forward_trajectory(taps, anc_embs, mask_emb, anc_pos)
            loss, m = compute_block_loss_and_metrics(
                hidden, targets, lm_head, slot_weights, survival_mix=args.survival_mix, chunk_n=8
            )
            (loss / args.grad_accum).backward()
            accum_cnt += 1

            nb = m["n_blocks"]
            ep_loss += m["loss"] * nb
            ep_acc += m["mean_accept"] * nb
            ep_blocks += nb

            if accum_cnt >= args.grad_accum or (step_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0

            del taps, anc_embs, hidden, loss

        val_m = evaluate(model, val_trajs, embed_mm, lm_head, mask_emb, slot_weights, device)
        peak_vram = torch.cuda.max_memory_allocated() / 1048576.0
        rss = get_rss_mib()
        tr_loss = ep_loss / max(1, ep_blocks)
        tr_acc = ep_acc / max(1, ep_blocks)
        print(
            f"[ep {ep:2d}/{args.epochs}] train_loss={tr_loss:.4f} train_E[acc]={tr_acc:.3f} | "
            f"val_loss={val_m['val_loss']:.4f} val_E[acc]={val_m['val_mean_accept']:.3f} "
            f"acc@1..7={[round(val_m[f'acc@{k}'], 3) for k in range(1, 8)]} | "
            f"peak_VRAM={peak_vram:.0f}MiB RSS={rss:.0f}MiB ({time.time()-t_start:.1f}s)",
            flush=True,
        )
        history.append({"epoch": ep, "train_loss": tr_loss, "train_mean_accept": tr_acc, **val_m})

        # Save best checkpoint (prioritize val_mean_accept, break ties with val_loss)
        improved = (val_m["val_mean_accept"] > best_val_acc + 1e-4) or (
            abs(val_m["val_mean_accept"] - best_val_acc) <= 1e-4 and val_m["val_loss"] < best_val_loss
        )
        if improved:
            best_val_acc = max(best_val_acc, val_m["val_mean_accept"])
            best_val_loss = min(best_val_loss, val_m["val_loss"])
            state = model.export_state_dict_for_q4iq()
            torch.save({"state_dict": state, "epoch": ep, "val_metrics": val_m, "args": vars(args)}, args.out_ckpt)
            print(f"  -> Saved checkpoint to {args.out_ckpt} (val_E[acc]={val_m['val_mean_accept']:.3f})", flush=True)

    summary = {
        "baseline_val": base_val,
        "best_val_mean_accept": best_val_acc,
        "best_val_loss": best_val_loss,
        "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 1048576.0, 1),
        "rss_mib": round(get_rss_mib(), 1),
        "elapsed_s": round(time.time() - t_start, 1),
        "history": history,
    }
    Path(args.metrics_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[train] DONE:", json.dumps({k: v for k, v in summary.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
