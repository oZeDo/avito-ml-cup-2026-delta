"""Exportable Bidirectional Content <-> Behavioral Bridge Network (BT3).

Supports arbitrary beh_dim (e.g. 128d local SVD-beh OR 64+128=192d cloud beh64_v2+sppmi_128d)
and is plug-compatible with Wave-4 ranker_core / seq_tab_models training & inference.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class _ResMLPBlock(nn.Module):
    def __init__(self, hidden: int, drop: float = 0.10) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(hidden)
        self.fc1 = nn.Linear(hidden, hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, hidden)

    def forward(self, x: Tensor) -> Tensor:
        h = self.drop(self.act(self.fc1(self.ln(x))))
        return x + self.fc2(h)


class CrossModalBridgeMLP(nn.Module):
    """Residual Pre-LN MLP mapping (src_vec, cat_id, optional extra_scalars) -> unit-norm dst_vec.

    Includes a direct linear skip projection + category-conditioned residual output so even
    under linear regime shifts it smoothly generalizes beyond category centroids.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_cats: int = 64,
        cat_dim: int = 32,
        extra_dim: int = 0,
        hidden: int = 768,
        n_blocks: int = 4,
        drop: float = 0.10,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.n_cats = int(n_cats)
        self.extra_dim = int(extra_dim)

        self.cat_emb = nn.Embedding(self.n_cats, cat_dim)
        self.cat_centroid = nn.Embedding(self.n_cats, self.out_dim)
        self.in_ln = nn.LayerNorm(self.in_dim + cat_dim + self.extra_dim)
        self.in_proj = nn.Linear(self.in_dim + cat_dim + self.extra_dim, hidden)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden, drop=drop) for _ in range(n_blocks)])
        self.out_ln = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, self.out_dim)
        self.lin_skip = nn.Linear(self.in_dim, self.out_dim, bias=False)

    def forward(
        self,
        src: Tensor,
        cat: Tensor,
        extra: Optional[Tensor] = None,
    ) -> Tensor:
        c_idx = cat.long().clamp(0, self.n_cats - 1)
        ce = self.cat_emb(c_idx)
        parts = [src, ce]
        if self.extra_dim > 0:
            if extra is None:
                parts.append(torch.zeros((*src.shape[:-1], self.extra_dim), dtype=src.dtype, device=src.device))
            else:
                parts.append(extra)
        x = torch.cat(parts, dim=-1)
        h = self.in_proj(self.in_ln(x))
        for blk in self.blocks:
            h = blk(h)
        raw = self.out_proj(self.out_ln(h)) + self.lin_skip(src) + self.cat_centroid(c_idx)
        return F.normalize(raw.float(), p=2, dim=-1).to(src.dtype)


def cosine_infonce_loss(
    pred: Tensor,
    target: Tensor,
    *,
    nce_weight: float = 0.15,
    tau: float = 0.07,
) -> Tensor:
    """Combined 1 - cosine(pred, target) + symmetric in-batch InfoNCE contrastive loss."""
    p = F.normalize(pred.float(), p=2, dim=-1)
    t = F.normalize(target.float(), p=2, dim=-1)
    cos_loss = (1.0 - (p * t).sum(dim=-1)).mean()
    if nce_weight <= 0.0 or p.shape[0] < 8:
        return cos_loss
    logits = (p @ t.T) / float(tau)
    labels = torch.arange(p.shape[0], device=p.device)
    nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
    return cos_loss + float(nce_weight) * nce


def unit_norm_np(x: "np.ndarray") -> "np.ndarray":
    import numpy as np

    nrm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(nrm > 1e-6, x / np.maximum(nrm, 1e-6), 0.0).astype(np.float32)
