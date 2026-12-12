#!/usr/bin/env python3
"""Exact PyTorch BF16 implementation of Zako's 5-layer DFlash2 drafter.

Matches `engines/zako/csrc/lamq14_sm120/lamq_dflash2_sm120.cuh` mathematically:
  - Target conditioning: 5 taps (target layers 20,24,28,32,36) -> [T, 10240]
  - fc [2048, 10240] -> plain RMSNorm (hidden_norm) -> ctx_h [T, 2048]
  - Per layer l in 0..4:
      * ctx_kv = qkv[2048:2560](ctx_h) -> K [T, 2, 128] (k_norm + RoPE-128), V [T, 2, 128]
      * Block input: x = [anchor_emb, mask_emb x 7] -> [8, 2048]
      * Pre-attn dynamic grouped Conv1D (128 groups of 16, 2 taps, side=0)
      * qkv -> Q [8, 16, 128] (q_norm + RoPE-128), K [8, 2, 128] (k_norm + RoPE-128), V [8, 2, 128]
      * Causal sliding-window GQA (window=2048) over [ctx_kv, block_kv[0..b]]
      * o -> post-attn dynamic grouped Conv1D (side=1, same coeffs) -> residual + post_norm
      * Pre-MLP dynamic grouped Conv1D (side=0) -> SwiGLU (6144) -> dn -> post-MLP Conv1D (side=1) -> residual + next_norm
  - Output: normalized hidden states [B, 7, 2048] (positions 1..7) -> shared target lm_head!

Supports LoRA adapters on all linear projections (fc, qkv, o, gu, dn) + optional full fine-tuning
of small BF16 norms & dynamic convs for ultra-fast, low-VRAM training on RTX 5070 Ti.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from q4iq_io import load_q4iq_tensors

DF_NUM_LAYERS = 5
DF_BLOCK_SIZE = 8
DF_MASK_TOKEN_ID = 248077
DF_SLIDING_WIN = 2048
DF_Q_HEADS = 16
DF_KV_HEADS = 2
DF_HEAD_DIM = 128
DF_HIDDEN = 2048
DF_INTER = 6144
DF_RMS_EPS = 1e-6
DF_ROPE_THETA = 10000000.0


def plain_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = DF_RMS_EPS) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * w.float()).to(x.dtype)


def apply_rope_128(x: torch.Tensor, positions: torch.Tensor, theta: float = DF_ROPE_THETA) -> torch.Tensor:
    """Exact match to df_attn_sm120_kernel / df_store_ctx_kv_sm120_kernel RoPE-128 (rotate_half).
    x: [..., S, H, 128], positions: [..., S] (int64 or float64)
    """
    device = x.device
    pair = torch.arange(64, device=device, dtype=torch.float64)
    inv_freq = 1.0 / (theta ** (2.0 * pair / 128.0))  # [64]
    ang = positions.to(torch.float64).unsqueeze(-1) * inv_freq  # [..., S, 64]
    c = torch.cos(ang).to(torch.float32).unsqueeze(-2)  # [..., S, 1, 64]
    s = torch.sin(ang).to(torch.float32).unsqueeze(-2)  # [..., S, 1, 64]
    xf = x.float()
    x0 = xf[..., :64]
    x1 = xf[..., 64:]
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


def grouped_dynamic_conv(
    x: torch.Tensor,       # [..., B, 2048]
    coeffs: torch.Tensor,  # [..., B, 512]
    base: torch.Tensor,    # [2, 2, 2048]
    side: int,
) -> torch.Tensor:
    """Exact match to df_grouped_conv_sm120_kernel:
    128 groups of 16 channels, 2 taps (t=0 current, t=1 previous within block).
    """
    orig_dtype = x.dtype
    xf = x.float()
    cf = coeffs.float()
    bf = base.float()

    # coeffs layout: [..., B, (side*2 + tap) * 128 + g], each group repeats 16 channels
    c0 = cf[..., (side * 2 + 0) * 128 : (side * 2 + 1) * 128].repeat_interleave(16, dim=-1)
    c1 = cf[..., (side * 2 + 1) * 128 : (side * 2 + 2) * 128].repeat_interleave(16, dim=-1)

    w0 = bf[side, 0] + c0  # [..., B, 2048]
    y = w0 * xf

    # Tap 1: shifted by 1 along block dim (-2), zero at b=0
    x_prev = torch.zeros_like(xf)
    x_prev[..., 1:, :] = xf[..., :-1, :]
    w1 = bf[side, 1] + c1
    y = y + w1 * x_prev
    return y.to(orig_dtype)


class LoRALinear(nn.Module):
    """Linear layer wrapping a frozen BF16 base weight with optional LoRA (A, B) or full tuning."""

    def __init__(self, weight: torch.Tensor, rank: int = 0, alpha: float = 16.0):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        self.rank = rank
        self.scaling = (alpha / rank) if rank > 0 else 0.0
        if rank > 0:
            self.register_buffer("weight", weight.to(torch.bfloat16).contiguous())
            self.lora_a = nn.Parameter(torch.empty(rank, self.in_features, dtype=torch.bfloat16))
            self.lora_b = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.bfloat16))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.weight = nn.Parameter(weight.to(torch.bfloat16).contiguous())
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor, row_slice: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        if row_slice is not None:
            r0, r1 = row_slice
            out = F.linear(x, self.weight[r0:r1])
            if self.rank > 0:
                out = out + F.linear(F.linear(x, self.lora_a), self.lora_b[r0:r1]) * self.scaling
            return out
        out = F.linear(x, self.weight)
        if self.rank > 0:
            out = out + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return out

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        if self.rank > 0:
            return (self.weight.float() + (self.lora_b.float() @ self.lora_a.float()) * self.scaling).to(torch.bfloat16)
        return self.weight.detach().to(torch.bfloat16)


class DFlash2Layer(nn.Module):
    def __init__(self, weights: Dict[str, torch.Tensor], prefix: str, lora_rank: int = 32, lora_alpha: float = 32.0):
        super().__init__()
        self.prefix = prefix
        self.in_norm = nn.Parameter(weights[prefix + "in_norm"].to(torch.bfloat16))
        self.post_norm = nn.Parameter(weights[prefix + "post_norm"].to(torch.bfloat16))
        self.q_norm = nn.Parameter(weights[prefix + "q_norm"].to(torch.bfloat16))
        self.k_norm = nn.Parameter(weights[prefix + "k_norm"].to(torch.bfloat16))
        self.aconv_base = nn.Parameter(weights[prefix + "aconv.base"].to(torch.bfloat16))
        self.aconv_proj = nn.Parameter(weights[prefix + "aconv.proj"].to(torch.bfloat16))
        self.mconv_base = nn.Parameter(weights[prefix + "mconv.base"].to(torch.bfloat16))
        self.mconv_proj = nn.Parameter(weights[prefix + "mconv.proj"].to(torch.bfloat16))

        self.qkv = LoRALinear(weights[prefix + "qkv"], rank=lora_rank, alpha=lora_alpha)
        self.o = LoRALinear(weights[prefix + "o"], rank=lora_rank, alpha=lora_alpha)
        self.gu = LoRALinear(weights[prefix + "gu"], rank=lora_rank, alpha=lora_alpha)
        self.dn = LoRALinear(weights[prefix + "dn"], rank=lora_rank, alpha=lora_alpha)

    def project_ctx_kv(self, ctx_h: torch.Tensor, ctx_pos: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """ctx_h: [C, 2048], ctx_pos: [C] -> K, V: [C, 2, 128]"""
        kv = self.qkv(ctx_h, row_slice=(2048, 2560))  # [C, 512]
        k = kv[:, :256].view(-1, DF_KV_HEADS, DF_HEAD_DIM)
        v = kv[:, 256:].view(-1, DF_KV_HEADS, DF_HEAD_DIM)
        k = plain_rmsnorm(k, self.k_norm)
        k = apply_rope_128(k, ctx_pos)
        return k, v

    def forward_blocks(
        self,
        x: torch.Tensor,           # [N, 8, 2048]
        xn: torch.Tensor,          # [N, 8, 2048]
        ctx_k: torch.Tensor,       # [C, 2, 128]
        ctx_v: torch.Tensor,       # [C, 2, 128]
        anchor_pos: torch.Tensor,  # [N] int64 (ctx_len for each block)
        next_norm: torch.Tensor,   # [2048]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, B, _ = x.shape
        device = x.device

        # 1. Pre-attn dynamic conv
        coeffs = F.linear(xn, self.aconv_proj)  # [N, 8, 512]
        c1 = grouped_dynamic_conv(xn, coeffs, self.aconv_base, side=0)

        # 2. Block QKV
        qkv = self.qkv(c1)  # [N, 8, 2560]
        q = qkv[..., :2048].view(N, B, DF_Q_HEADS, DF_HEAD_DIM)
        k_blk = qkv[..., 2048:2304].view(N, B, DF_KV_HEADS, DF_HEAD_DIM)
        v_blk = qkv[..., 2304:2560].view(N, B, DF_KV_HEADS, DF_HEAD_DIM)

        blk_pos = anchor_pos.unsqueeze(1) + torch.arange(B, device=device, dtype=torch.long).unsqueeze(0)  # [N, 8]
        q = plain_rmsnorm(q, self.q_norm)
        q = apply_rope_128(q, blk_pos)
        k_blk = plain_rmsnorm(k_blk, self.k_norm)
        k_blk = apply_rope_128(k_blk, blk_pos)

        # 3. Causal sliding-window GQA against shared trajectory ctx_k/v [C, 2, 128] + block k/v [N, 8, 2, 128]
        C = ctx_k.shape[0]
        # Repeat KV heads 8x for GQA (16 / 2 = 8)
        # Shapes for SDPA / manual matmul:
        # q: [N, 16, 8, 128]
        q_h = q.transpose(1, 2)  # [N, 16, 8, 128]
        k_blk_h = k_blk.repeat_interleave(8, dim=2).transpose(1, 2)  # [N, 16, 8, 128]
        v_blk_h = v_blk.repeat_interleave(8, dim=2).transpose(1, 2)  # [N, 16, 8, 128]

        ctx_k_h = ctx_k.repeat_interleave(8, dim=1).transpose(0, 1)  # [16, C, 128]
        ctx_v_h = ctx_v.repeat_interleave(8, dim=1).transpose(0, 1)  # [16, C, 128]

        scale = 1.0 / math.sqrt(DF_HEAD_DIM)
        # Scores against context: [N, 16, 8, C]
        scores_ctx = torch.einsum("nhbd,hcd->nhbc", q_h.float(), ctx_k_h.float()) * scale
        # Mask context positions: valid iff (c < anchor_pos[n]) and (c >= anchor_pos[n] + b - DF_SLIDING_WIN + 1)
        c_idx = torch.arange(C, device=device, dtype=torch.long).view(1, 1, 1, C)
        a_pos = anchor_pos.view(N, 1, 1, 1)
        b_idx = torch.arange(B, device=device, dtype=torch.long).view(1, 1, B, 1)
        win_lo = a_pos + b_idx - (DF_SLIDING_WIN - 1)
        ctx_mask = (c_idx < a_pos) & (c_idx >= win_lo)  # [N, 1, 8, C]
        scores_ctx = scores_ctx.masked_fill(~ctx_mask, float("-inf"))

        # Scores against causal block: [N, 16, 8, 8]
        scores_blk = torch.einsum("nhbd,nhkd->nhbk", q_h.float(), k_blk_h.float()) * scale
        causal_blk = torch.tril(torch.ones(B, B, device=device, dtype=torch.bool)).view(1, 1, B, B)
        scores_blk = scores_blk.masked_fill(~causal_blk, float("-inf"))

        # Combined softmax over C + 8
        scores = torch.cat([scores_ctx, scores_blk], dim=-1)  # [N, 16, 8, C+8]
        probs = F.softmax(scores, dim=-1)
        probs_ctx = probs[..., :C]
        probs_blk = probs[..., C:]

        attn_ctx = torch.einsum("nhbc,hcd->nhbd", probs_ctx, ctx_v_h.float())
        attn_blk = torch.einsum("nhbk,nhkd->nhbd", probs_blk, v_blk_h.float())
        attn = (attn_ctx + attn_blk).to(x.dtype).transpose(1, 2).reshape(N, B, DF_HIDDEN)

        # 4. O proj + post-attn conv + residual + post_norm
        o = self.o(attn)
        c1 = grouped_dynamic_conv(o, coeffs, self.aconv_base, side=1)
        x = (x.float() + c1.float()).to(x.dtype)
        xn = plain_rmsnorm(x, self.post_norm)

        # 5. Pre-MLP conv + SwiGLU + post-MLP conv + residual + next_norm
        mcoeffs = F.linear(xn, self.mconv_proj)
        c1 = grouped_dynamic_conv(xn, mcoeffs, self.mconv_base, side=0)
        gu = self.gu(c1)
        mid = F.silu(gu[..., :DF_INTER].float()) * gu[..., DF_INTER:].float()
        dn = self.dn(mid.to(x.dtype))
        c1 = grouped_dynamic_conv(dn, mcoeffs, self.mconv_base, side=1)
        x = (x.float() + c1.float()).to(x.dtype)
        xn = plain_rmsnorm(x, next_norm)
        return x, xn


class DFlash2Model(nn.Module):
    def __init__(self, weights: Dict[str, torch.Tensor], lora_rank: int = 32, lora_alpha: float = 32.0):
        super().__init__()
        self.fc = LoRALinear(weights["fc"], rank=lora_rank, alpha=lora_alpha)
        self.hidden_norm = nn.Parameter(weights["hidden_norm"].to(torch.bfloat16))
        self.norm = nn.Parameter(weights["norm"].to(torch.bfloat16))
        self.layers = nn.ModuleList(
            [DFlash2Layer(weights, f"D{l}.", lora_rank=lora_rank, lora_alpha=lora_alpha) for l in range(DF_NUM_LAYERS)]
        )

    @classmethod
    def from_q4iq(cls, path: str, lora_rank: int = 32, lora_alpha: float = 32.0) -> "DFlash2Model":
        weights, _ = load_q4iq_tensors(path, include_codebooks=False, dtype=torch.bfloat16)
        return cls(weights, lora_rank=lora_rank, lora_alpha=lora_alpha)

    def forward_trajectory(
        self,
        taps: torch.Tensor,          # [C, 10240] BF16 (target hidden taps for positions 0..C-1)
        anchor_embs: torch.Tensor,   # [N, 2048] BF16 (embeddings of anchor tokens at anchor_pos)
        mask_emb: torch.Tensor,      # [2048] BF16
        anchor_pos: torch.Tensor,    # [N] int64 (number of context tokens before anchor, i.e., anchor's own pos!)
    ) -> torch.Tensor:
        """Run all N training blocks in parallel over one trajectory of length C.
        Returns normalized hidden states for the 7 predicted slots: [N, 7, 2048] BF16.
        """
        C = taps.shape[0]
        N = anchor_embs.shape[0]
        device = taps.device

        ctx_h = plain_rmsnorm(self.fc(taps), self.hidden_norm)  # [C, 2048]
        ctx_pos = torch.arange(C, device=device, dtype=torch.long)

        # Build block inputs: [N, 8, 2048] = [anchor_emb, mask_emb x 7]
        x = mask_emb.view(1, 1, DF_HIDDEN).expand(N, DF_BLOCK_SIZE, DF_HIDDEN).clone()
        x[:, 0, :] = anchor_embs
        xn = plain_rmsnorm(x, self.layers[0].in_norm)

        for l, layer in enumerate(self.layers):
            ctx_k, ctx_v = layer.project_ctx_kv(ctx_h, ctx_pos)
            next_norm = self.layers[l + 1].in_norm if (l + 1 < DF_NUM_LAYERS) else self.norm
            x, xn = layer.forward_blocks(x, xn, ctx_k, ctx_v, anchor_pos, next_norm)

        return xn[:, 1:, :]  # [N, 7, 2048]

    @torch.no_grad()
    def export_state_dict_for_q4iq(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {
            "fc": self.fc.merged_weight(),
            "hidden_norm": self.hidden_norm.detach().to(torch.bfloat16),
            "norm": self.norm.detach().to(torch.bfloat16),
        }
        for l, layer in enumerate(self.layers):
            p = f"D{l}."
            out[p + "in_norm"] = layer.in_norm.detach().to(torch.bfloat16)
            out[p + "post_norm"] = layer.post_norm.detach().to(torch.bfloat16)
            out[p + "q_norm"] = layer.q_norm.detach().to(torch.bfloat16)
            out[p + "k_norm"] = layer.k_norm.detach().to(torch.bfloat16)
            out[p + "aconv.base"] = layer.aconv_base.detach().to(torch.bfloat16)
            out[p + "aconv.proj"] = layer.aconv_proj.detach().to(torch.bfloat16)
            out[p + "mconv.base"] = layer.mconv_base.detach().to(torch.bfloat16)
            out[p + "mconv.proj"] = layer.mconv_proj.detach().to(torch.bfloat16)
            out[p + "qkv"] = layer.qkv.merged_weight()
            out[p + "o"] = layer.o.merged_weight()
            out[p + "gu"] = layer.gu.merged_weight()
            out[p + "dn"] = layer.dn.merged_weight()
        return out
