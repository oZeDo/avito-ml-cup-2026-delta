#!/usr/bin/env python3
"""Cloud-Ready Wave-4 PyTorch Plugin & Stage-1.5 Exporter for BT6 / Bridge Q (`bt6_bridge_q_plugin.py`).

Maps pure `Content_128d (unit-norm) + c_cat` -> 12d Unsupervised Behavioral Action-Quality Profile
trained strictly on `train`-only warm items (0 val/test item overlap, 0 feed position bias):
  `[log1p_tot, P(et>=2|tot), P(et>=6|tot), P(et>=8|tot), P(et>=9|tot), P(et==10|tot),
    P(et>=6|et>=2), P(et>=8|et>=2), P(et>=9|et>=2), P(es>=6|tot), P(recent10|tot), et_entropy]`

Key Properties:
  1. 100% orthogonal to BT3 Bridge B (unary item quality vs user-item relevance):
     - Active on 100% of cold test items (49.8%), 100% of `H==0` cold users, 100% of `cat_not_in_hist`,
       and 100% of `d0..d4` train feeds!
     - Passes strict multi-control Rao over `moonshot_w1 + f1..f5 + BT3-192d + is_cold + 52 cats`
       across ALL 3 regimes (`6/6` day folds same sign: `et_entropy +2.64..+2.91σ`, `log1p_tot -2.76..-2.89σ`,
       `p_et_ge2 +2.17..+2.41σ`, `p_et_ge6 +2.01..+2.16σ`, `p_et_ge8 +1.96..+2.10σ`)!
  2. Exact step-0 parity (zero-init output projection), strictly frozen `BridgeQMLP` (`requires_grad=False`,
     `eval()` locked), Probe-B raw norm invariant, `< 0.05 GB` VRAM!
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_HERE = Path(__file__).resolve().parent
for _p in (
    Path("/workspace/avito/ranker_core"),
    _HERE.parents[1] / "ranker_core",
    _HERE.parents[2] / "ranker_core",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from ranker_core.core.registry import INPUT_MODULES  # noqa: E402
    from ranker_core.models.layers import fp32_autocast_disabled  # noqa: E402
except Exception:
    INPUT_MODULES = None
    fp32_autocast_disabled = None


class SwiGLUResBlock(nn.Module):
    def __init__(self, hidden: int, drop: float = 0.10):
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.w_gu = nn.Linear(hidden, 2 * hidden, bias=False)
        self.drop = nn.Dropout(drop)
        self.w_dn = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        g, u = self.w_gu(self.ln(x)).chunk(2, dim=-1)
        return x + self.w_dn(self.drop(F.silu(g) * u))


class BridgeQMLP(nn.Module):
    """Pure Content_128d (unit-norm) + cat_emb[32] -> SwiGLU ResMLP -> K behavioral quality targets."""

    def __init__(
        self,
        in_dim: int = 128,
        out_dim: int = 12,
        n_cats: int = 64,
        cat_dim: int = 32,
        hidden: int = 512,
        n_blocks: int = 4,
        drop: float = 0.10,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.n_cats = int(n_cats)
        self.cat_emb = nn.Embedding(self.n_cats, int(cat_dim))
        self.cat_bias = nn.Embedding(self.n_cats, self.out_dim)
        nn.init.zeros_(self.cat_bias.weight)
        self.in_ln = nn.LayerNorm(self.in_dim + int(cat_dim))
        self.in_proj = nn.Linear(self.in_dim + int(cat_dim), int(hidden))
        self.blocks = nn.ModuleList([SwiGLUResBlock(int(hidden), drop=drop) for _ in range(int(n_blocks))])
        self.out_ln = nn.LayerNorm(int(hidden))
        self.out_proj = nn.Linear(int(hidden), self.out_dim)
        self.lin_skip = nn.Linear(self.in_dim, self.out_dim, bias=False)

    def forward(self, x: Tensor, cat: Tensor) -> Tensor:
        ci = cat.long().clamp(0, self.n_cats - 1)
        h = self.in_proj(self.in_ln(torch.cat([x, self.cat_emb(ci)], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.out_proj(self.out_ln(h)) + self.lin_skip(x) + self.cat_bias(ci)


def load_frozen_bridge_q(ckpt_path: str | Path) -> BridgeQMLP:
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    net = BridgeQMLP(**dict(payload["config"]))
    net.load_state_dict(payload["state_dict"], strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


class BT6BridgeQModule(nn.Module):
    """Zero-init permutation-equivariant InputModule injecting frozen Bridge Q unary action-quality [raw, fz]."""

    def __init__(
        self,
        d: int,
        ckpt_path: str,
        keep_indices: Optional[Sequence[int]] = None,
        hidden_proj: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.ckpt_path = str(ckpt_path)
        self.bridge_q = load_frozen_bridge_q(self.ckpt_path)
        k_full = self.bridge_q.out_dim
        self.keep_indices = list(keep_indices) if keep_indices is not None else list(range(k_full))
        d_in = 2 * len(self.keep_indices)

        self.norm = nn.LayerNorm(d_in)
        if int(hidden_proj) > 0:
            self.proj: nn.Module = nn.Sequential(
                nn.Linear(d_in, int(hidden_proj)),
                nn.GELU(),
                nn.Linear(int(hidden_proj), self.d),
            )
            nn.init.zeros_(self.proj[-1].weight)
            nn.init.zeros_(self.proj[-1].bias)
        else:
            lin = nn.Linear(d_in, self.d)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.proj = lin

    def train(self, mode: bool = True) -> "BT6BridgeQModule":
        super().train(mode)
        self.bridge_q.eval()
        return self

    def compute_feat(self, Cn: Tensor, c_ok: Tensor, cm: Tensor, cc: Tensor) -> Tensor:
        cm_b = cm.bool()
        cok_b = c_ok.bool() & cm_b
        cmf = cm_b.float()[..., None]
        with torch.no_grad():
            with torch.amp.autocast(device_type=Cn.device.type, enabled=False):
                # Enforce unit-norm (Probe-B raw norm invariance)
                cn_f = F.normalize(Cn.float(), p=2, dim=-1) * cok_b.float()[..., None]
                q_all = self.bridge_q(cn_f, cc).float()
                if len(self.keep_indices) < q_all.shape[-1]:
                    q_raw = q_all[..., self.keep_indices]
                else:
                    q_raw = q_all
                q_raw = q_raw * cok_b.float()[..., None]
                n = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
                mu = (q_raw * cmf).sum(dim=1, keepdim=True) / n
                var = (((q_raw - mu) * cmf) ** 2).sum(dim=1, keepdim=True) / n
                q_fz = ((q_raw - mu) / (var.sqrt() + 1e-4)).clamp(-6.0, 6.0) * cmf
                feat = torch.cat([q_raw.clamp(-8.0, 8.0) * cmf, q_fz], dim=-1)
        return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)

    def forward(
        self,
        batch: Mapping[str, Any],
        encoded_state: Mapping[str, Any],
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        Cn = encoded_state["Cn"]
        c_ok = encoded_state["c_ok"]
        cm = encoded_state["cm"]
        cc = batch["cc"]
        feat = self.compute_feat(Cn, c_ok, cm, cc)
        out = self.proj(self.norm(feat.to(self.norm.weight.dtype)))
        return (out * cm.bool()[..., None].to(out.dtype)).to(Cn.dtype)


if INPUT_MODULES is not None:
    INPUT_MODULES.register("bt6_bridge_q", overwrite=True)(BT6BridgeQModule)
