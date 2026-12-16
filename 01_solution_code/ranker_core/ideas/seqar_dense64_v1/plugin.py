"""Idea plugin: seqar_dense64_v1 (E-02a — 64d Dense SeqPretrain-AR Trajectory Interaction).

Consumes feed-level `[B, 64]` strictly 2-fold OOF Procrustes-aligned dense SeqAR trajectories
(dims `0..55`: 56d symmetric Item-PCA of blended intent trajectory `q_traj`; dims `56..63`: 8d
H-length-free gauge-invariant uncertainty/coherence scalars) delivered via opt-in
`ExtraFeatureConfig(feed_level=True)` in `batch["extra_feats"][extra_key]`.

Architectural & safety guarantees:
  - 100% self-contained `nn.Module` (zero external checkpoint dependency, `copy.deepcopy` EMA safe,
    `strict=True` checkpoint reloadable).
  - Separate `LayerNorm` on `u[:, :56]` and `u[:, 56:64]` with pre-norm NaN/Inf sanitization.
  - Self-contained candidate key `c_key(Cn [128], logn [1], cat_emb(cc) [32]) -> 56`, dense Hadamard
    interaction `u_traj * c_key`, and zero-initialized FiLM + residual projection (`dx == 0` at step 0).
  - Train-only `drop_feed` inside the plugin (since `ExtraFeatureEncoder` skips `feed_level=True`).
  - Final `(has_seq[:, None] & cm)[..., None]` gate AFTER `out_proj` guarantees exact `0.0` output
    (and exact `0.0` / finite gradients) on `H==0`, `NaN/±Inf`, dropped feeds, and padded slots `~cm`.
  - Strictly candidate-permutation equivariant (G4.1) and `eval()` batch-size invariant (G4.2).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ranker_core.core.registry import INPUT_MODULES
from ranker_core.models.layers import fp32_autocast_disabled


@INPUT_MODULES.register("seqar_dense64_v1", overwrite=True)
class SeqARDense64InputModule(nn.Module):
    """Feed-level 64d dense SeqAR trajectory x candidate interaction + FiLM residual."""

    def __init__(
        self,
        d: int,
        config: Any = None,
        *,
        extra_key: str = "seqar_dense64",
        traj_dim: int = 56,
        scalar_dim: int = 8,
        cat_dim: int = 32,
        n_cats: int = 64,
        hidden: int = 128,
        drop: float = 0.10,
        drop_feed: float = 0.10,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.extra_key = str(extra_key)
        self.traj_dim = int(traj_dim)
        self.scalar_dim = int(scalar_dim)
        self.in_dim = self.traj_dim + self.scalar_dim
        self.cat_dim = int(cat_dim)
        self.n_cats = int(n_cats)
        self.hidden = int(hidden)
        self.drop_p = float(drop)
        self.drop_feed = float(drop_feed)

        if self.traj_dim <= 0 or self.scalar_dim <= 0:
            raise ValueError(f"traj_dim ({self.traj_dim}) and scalar_dim ({self.scalar_dim}) must be > 0")
        if not (0.0 <= self.drop_feed <= 1.0):
            raise ValueError(f"drop_feed must be in [0.0, 1.0], got {self.drop_feed}")

        self.norm_traj = nn.LayerNorm(self.traj_dim)
        self.norm_scal = nn.LayerNorm(self.scalar_dim)

        self.cat_emb = nn.Embedding(self.n_cats, self.cat_dim)
        nn.init.normal_(self.cat_emb.weight, std=0.02)

        c_in_dim = 128 + 1 + self.cat_dim
        self.c_key_mlp = nn.Sequential(
            nn.Linear(c_in_dim, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.traj_dim),
            nn.LayerNorm(self.traj_dim),
        )

        self.fc1 = nn.Linear(self.traj_dim + self.scalar_dim, self.hidden)
        self.drop = nn.Dropout(self.drop_p)
        self.out_proj = nn.Linear(self.hidden, self.d)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.film_gate = nn.Linear(self.in_dim, self.d)
        nn.init.zeros_(self.film_gate.weight)
        nn.init.zeros_(self.film_gate.bias)

        self.film_scale = nn.Linear(self.in_dim, self.d)
        nn.init.zeros_(self.film_scale.weight)
        nn.init.zeros_(self.film_scale.bias)

    def forward(
        self,
        x: Tensor,
        batch: Mapping[str, Any],
        ctx: Mapping[str, Any],
    ) -> Optional[Tensor]:
        extra_feats = batch.get("extra_feats")
        if not isinstance(extra_feats, Mapping):
            return None
        u_raw = extra_feats.get(self.extra_key)
        if u_raw is None:
            return None
        if u_raw.ndim != 2 or int(u_raw.shape[1]) != self.in_dim:
            raise ValueError(
                f"SeqARDense64InputModule expected batch['extra_feats'][{self.extra_key!r}] "
                f"with shape [B, {self.in_dim}], got {tuple(u_raw.shape)}"
            )

        B, M, _ = x.shape
        dev = x.device
        if int(u_raw.shape[0]) != B:
            raise ValueError(
                f"SeqARDense64InputModule batch mismatch: x has B={B}, u has B={int(u_raw.shape[0])}"
            )

        with fp32_autocast_disabled(x):
            cm = ctx["cm"].bool()
            hm = ctx["hm"].bool()
            Cn = ctx["Cn"].float()
            cc = ctx["cc"].long().clamp(0, self.n_cats - 1)
            raw_C = batch["C"].float()

            u_f = u_raw.to(device=dev, dtype=torch.float32)
            finite_u = torch.isfinite(u_f).all(dim=-1)
            u_clean = torch.where(finite_u[:, None], u_f, torch.zeros_like(u_f))
            nonzero_u = u_clean.abs().sum(dim=-1) > 1e-6
            has_h = hm.any(dim=1) if hm.shape[1] > 0 else torch.zeros((B,), dtype=torch.bool, device=dev)
            has_seq = finite_u & nonzero_u & has_h

            if self.training and self.drop_feed > 0.0:
                keep_f = torch.rand((B,), device=dev) >= self.drop_feed
                has_seq = has_seq & keep_f

            has_seq_f = has_seq.float()[:, None]
            u_clean = u_clean * has_seq_f

            u_traj = self.norm_traj(u_clean[:, : self.traj_dim])
            u_scal = self.norm_scal(u_clean[:, self.traj_dim :])
            u_all = torch.cat([u_traj, u_scal], dim=-1)

            cmf = cm.float()[..., None]
            logn = torch.log1p((raw_C * cmf).norm(dim=-1, keepdim=True)) / 6.0
            c_in = torch.cat([Cn * cmf, logn, self.cat_emb(cc)], dim=-1)
            c_key = self.c_key_mlp(c_in)

            inter = u_traj[:, None, :] * c_key
            h_in = torch.cat([inter, u_scal[:, None, :].expand(B, M, self.scalar_dim)], dim=-1)
            h = self.drop(F.gelu(self.fc1(h_in)))

            gate = torch.sigmoid(self.film_gate(u_all))[:, None, :]
            scale = self.film_scale(u_all)[:, None, :]
            dx = self.out_proj(h) * gate + x.float() * scale

            mask_out = (has_seq[:, None] & cm)[..., None].float()
            dx = dx * mask_out

        return dx.to(dtype=x.dtype)


__all__ = ["SeqARDense64InputModule"]
