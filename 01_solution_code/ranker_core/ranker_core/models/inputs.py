"""Composable, hook-free input encoders for ``ranker_core.models``.

All encoders execute cleanly via standard ``nn.Module`` composition (ZERO forward/pre-hooks,
ZERO closures, ZERO global state), guaranteeing ``copy.deepcopy`` EMA safety, ``strict=True``
checkpoint reloadability, candidate-permutation equivariance, and ``eval()`` batch-size
invariance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..core.config import BehManifoldConfig, CausalConfig, ExperimentConfig, ExtraFeatureConfig
from ..core.registry import ARCHITECTURES, INPUT_MODULES
from ..core.types import SchemaError
from .layers import (
    N_F2,
    N_LM,
    N_SIM,
    N_SIMX,
    CleanCandGeo,
    FeedStats,
    HistoryRepDedup,
    MatchTrace,
    ProjMiss,
    RMSNorm,
    TargetAttn,
    fp32_autocast_disabled,
    sim_extra,
    sim_feats_lm,
    sim_features,
)

_FC_IDX_9: Tuple[int, ...] = (1, 2, 3, 5, 7, 8)  # deg_f, u_rec6, u_rec16, max_all, top3, deep_mx


@dataclass
class EncodedFeed:
    """Structured output produced by :class:`InputEncoder` and consumed by backbones and head."""

    x: Tensor
    mem: Tensor
    cpad: Tensor
    mpad: Tensor
    sim_ch: Tensor
    beh_ch_bias: Optional[Tensor]
    beh_cc_bias: Optional[Tensor]
    c_side: Optional[Tensor]
    xnum: Tensor
    extra_losses: Dict[str, Tensor]
    auxp_det: Optional[Tensor] = None
    auxp_raw: Optional[Tensor] = None
    ctx: Dict[str, Any] = field(default_factory=dict)


def _stable_midpoint_rank(values: Tensor, valid: Tensor) -> Tensor:
    """Tie-symmetric, candidate-permutation-equivariant, batch-invariant percentile rank in ``[-0.5, 0.5]``.

    Uses dual opposite ``argsort(dim=1, stable=True)`` (forward + reversed dim-1) so:
      - Distinct values yield the exact standard ``stable=True`` rank.
      - Tied values receive the exact midpoint rank regardless of candidate ordering.
      - Singletons and invalid/padded entries map cleanly to ``0.0``.
    """
    wf = valid.float()
    n = wf.sum(dim=1, keepdim=True)
    big = torch.full_like(values, 1e4)
    key = torch.where(valid, values, big)

    r_lo = key.argsort(dim=1, stable=True).argsort(dim=1, stable=True).float()
    key_rev = torch.flip(key, dims=[1])
    r_hi = torch.flip(key_rev.argsort(dim=1, stable=True).argsort(dim=1, stable=True), dims=[1]).float()
    r_mid = 0.5 * (r_lo + r_hi)

    denom = (n - 1.0).clamp(min=1.0)
    rk = torch.where(n > 1.5, (r_mid / denom).clamp(0.0, 1.0) - 0.5, torch.zeros_like(r_mid))
    return rk * wf


# ======================================================================================
# 1. CAUSAL TABULAR ENCODER
# ======================================================================================
def _extract_schema_field(schema: Any, key: str, default: Any = None) -> Any:
    if schema is None:
        return default
    if isinstance(schema, Mapping):
        return schema.get(key, default)
    return getattr(schema, key, default)


class CausalTabularEncoder(nn.Module):
    """Strictly causal tabular encoder with stable ``crank``, optional RBF ``cbins``, ``cdeep``, FP32 ``chead``.

    Attribute names (``c_mu``, ``c_sd``, ``c_centers``, ``cnum``, ``c_rbf``, ``c_hw``) match
    ``ALLOWED_INIT_FRESH`` for safe warm-start checkpoint loading.
    """

    def __init__(
        self,
        caus_dim: int,
        d: int,
        cfg: CausalConfig,
        caus_stats: Optional[np.ndarray] = None,
        caus_schema: Optional[Any] = None,
        fp32_head: bool = True,
        c_hw_ln: bool = False,
    ) -> None:
        super().__init__()
        self.caus_dim = int(caus_dim)
        self.d = int(d)
        self.crank = bool(cfg.crank)
        self.cbins = int(cfg.cbins)
        self.cdeep = bool(cfg.cdeep)
        self.chead = bool(cfg.chead)
        self.bd_p = float(cfg.bd_p)
        self.prv_drop = float(cfg.prv_drop)
        self.prv_drop_mode = str(cfg.prv_drop_mode)
        self.grad_mask_rf0 = bool(cfg.grad_mask_rf0)
        self.fp32_head = bool(fp32_head)
        self.use_c_hw_ln = bool(c_hw_ln)

        if caus_stats is not None:
            st = np.asarray(caus_stats, dtype=np.float32)
            if st.shape != (2, self.caus_dim):
                raise SchemaError(
                    f"caus_stats shape mismatch: got {st.shape}, expected (2, {self.caus_dim})"
                )
            mu_t = torch.tensor(st[0], dtype=torch.float32)
            sd_t = torch.tensor(np.maximum(st[1], 1e-4), dtype=torch.float32)
        else:
            mu_t = torch.zeros(self.caus_dim, dtype=torch.float32)
            sd_t = torch.ones(self.caus_dim, dtype=torch.float32)

        self.register_buffer("c_mu", mu_t)
        self.register_buffer("c_sd", sd_t)

        # Resolve static bd_always indices, train-only prv_drop indices, and bd_block spans.
        bd_always_idx: List[int] = []
        prv_drop_idx: List[int] = []
        bd_block_spans: List[Tuple[int, int]] = []
        f5n_dt_idx: int = -1

        if caus_schema is not None:
            kept_names = _extract_schema_field(caus_schema, "kept_col_names", None)
            if kept_names is None:
                kept_names = _extract_schema_field(caus_schema, "col_names", None)
            name_to_idx = {str(nm): i for i, nm in enumerate(kept_names)} if kept_names is not None else {}
            if "f5n_dt" in name_to_idx:
                f5n_dt_idx = int(name_to_idx["f5n_dt"])

            raw_bd_always = _extract_schema_field(caus_schema, "bd_always_indices", None)
            if raw_bd_always is not None:
                bd_always_idx = [int(i) for i in np.asarray(raw_bd_always).tolist() if 0 <= int(i) < self.caus_dim]
            elif name_to_idx:
                for col in cfg.resolved_bd_always_cols():
                    if col in name_to_idx:
                        bd_always_idx.append(name_to_idx[col])

            raw_prv = _extract_schema_field(caus_schema, "prv_drop_indices", None)
            if raw_prv is not None:
                prv_drop_idx = [int(i) for i in np.asarray(raw_prv).tolist() if 0 <= int(i) < self.caus_dim]
            elif name_to_idx:
                for col in cfg.prv_drop_cols:
                    if col in name_to_idx:
                        prv_drop_idx.append(name_to_idx[col])

            block_slices = _extract_schema_field(caus_schema, "block_slices", None)
            if isinstance(block_slices, Mapping):
                for blk in cfg.bd_blocks:
                    sl = block_slices.get(blk)
                    if sl is not None:
                        if isinstance(sl, slice):
                            s, e = int(sl.start or 0), int(sl.stop or 0)
                        else:
                            s, e = int(sl[0]), int(sl[1])
                        if 0 <= s < e <= self.caus_dim:
                            bd_block_spans.append((s, e))
            else:
                raw_bd_blk = _extract_schema_field(caus_schema, "bd_block_indices", None)
                if raw_bd_blk is not None:
                    idxs = sorted(int(i) for i in np.asarray(raw_bd_blk).tolist() if 0 <= int(i) < self.caus_dim)
                    if idxs:
                        # Group contiguous indices into spans.
                        s = e = idxs[0]
                        for i in idxs[1:]:
                            if i == e + 1:
                                e = i
                            else:
                                bd_block_spans.append((s, e + 1))
                                s = e = i
                        bd_block_spans.append((s, e + 1))

        self.bd_block_spans: Tuple[Tuple[int, int], ...] = tuple(bd_block_spans)
        self.f5n_dt_idx: int = f5n_dt_idx
        self.register_buffer("bd_always_idx", torch.tensor(sorted(set(bd_always_idx)), dtype=torch.long))
        self.register_buffer("prv_drop_idx", torch.tensor(sorted(set(prv_drop_idx)), dtype=torch.long))

        kin = (4 if self.crank else 3) * self.caus_dim
        if self.cdeep:
            hc = max(512, 2 * self.d)
            self.cnum = nn.Sequential(
                nn.Linear(kin, hc),
                nn.GELU(),
                nn.Linear(hc, hc),
                nn.GELU(),
                nn.Linear(hc, self.d),
            )
        else:
            self.cnum = nn.Sequential(
                nn.Linear(kin, 2 * self.d),
                nn.GELU(),
                nn.Linear(2 * self.d, self.d),
            )
        nn.init.zeros_(self.cnum[-1].weight)
        nn.init.zeros_(self.cnum[-1].bias)

        if self.cbins > 0:
            self.register_buffer("c_centers", torch.linspace(-3.0, 3.0, self.cbins, dtype=torch.float32))
            self.c_gamma = float(max(self.cbins - 1, 1)) / 6.0
            self.c_rbf = nn.Linear(2 * self.caus_dim * self.cbins, self.d)
            nn.init.zeros_(self.c_rbf.weight)
            nn.init.zeros_(self.c_rbf.bias)
        else:
            self.c_rbf = None
            self.c_gamma = 0.0

        if self.chead:
            hhw = max(256, self.d)
            self.c_hw_ln = nn.LayerNorm(kin) if self.use_c_hw_ln else None
            self.c_hw = nn.Sequential(nn.Linear(kin, hhw), nn.GELU(), nn.Linear(hhw, 1))
            nn.init.zeros_(self.c_hw[2].weight)
            nn.init.zeros_(self.c_hw[2].bias)
        else:
            self.c_hw_ln = None
            self.c_hw = None

    def forward(
        self,
        ca: Tensor,
        cm: Tensor,
        rf: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        B, M, C = ca.shape
        if C != self.caus_dim:
            raise SchemaError(f"Causal input width mismatch: got {C}, expected {self.caus_dim}")

        dev = ca.device
        with fp32_autocast_disabled(ca):
            ca_f = ca.float()

            # Build masking boolean [B, M, C] without modifying caller tensor in-place.
            mask_drop = torch.zeros((B, M, C), dtype=torch.bool, device=dev)
            if self.bd_always_idx.numel() > 0:
                mask_drop[:, :, self.bd_always_idx] = True

            if self.training and self.bd_p > 0.0 and self.bd_block_spans:
                for s, e in self.bd_block_spans:
                    drop_f = torch.rand((B, 1, 1), device=dev) < self.bd_p
                    mask_drop[:, :, s:e] = mask_drop[:, :, s:e] | drop_f

            if self.training and self.prv_drop > 0.0 and self.prv_drop_idx.numel() > 0:
                if self.prv_drop_mode == "f5_feed":
                    p_feed = torch.rand((B, 1), device=dev) * self.prv_drop
                    rdrop = (torch.rand((B, 1), device=dev) < p_feed).expand(B, M)
                elif self.prv_drop_mode == "zc_horizon":
                    # Explicit horizon censoring: sample closing horizon H_feed in [2h, 72h] (log-uniform)
                    # for a fraction prv_drop of feeds and mask future-sensor cols whenever f5n_dt > H_feed.
                    apply_h = torch.rand((B, 1), device=dev) < self.prv_drop
                    if self.f5n_dt_idx >= 0:
                        f5n_dt = ca_f[:, :, self.f5n_dt_idx]
                        log_h = math.log(2.0) + torch.rand((B, 1), device=dev) * (math.log(72.0) - math.log(2.0))
                        h_cut = torch.exp(log_h)
                        rdrop = apply_h & ((~torch.isfinite(f5n_dt)) | (f5n_dt > h_cut))
                    else:
                        # If f5n_dt column is absent from schema, censor at feed granularity (never row-wise).
                        rdrop = apply_h.expand(B, M)
                else:
                    p_feed = torch.rand((B, 1), device=dev) * self.prv_drop
                    rdrop = torch.rand((B, M), device=dev) < p_feed
                rdrop = rdrop & cm
                if rdrop.any():
                    cmask = torch.zeros(C, dtype=torch.bool, device=dev)
                    cmask[self.prv_drop_idx] = True
                    mask_drop = mask_drop | (rdrop[:, :, None] & cmask[None, None, :])

            rf_gate: Optional[Tensor] = None
            if self.training and self.grad_mask_rf0 and rf is not None:
                rf_b = rf.bool()
                mask_drop = mask_drop | (~rf_b)[:, None, None]
                rf_gate = rf_b.float()[:, None]

            bad = (~torch.isfinite(ca_f)) | mask_drop
            valid = cm[..., None] & (~bad)
            wf = valid.float()

            # Use nan_to_num + multiplicative valid mask so NaN inputs never corrupt backward grads.
            ca_safe = torch.nan_to_num(ca_f, nan=0.0, posinf=0.0, neginf=0.0) * wf
            slog = torch.sign(ca_safe) * torch.log1p(ca_safe.abs())
            t = ((slog - self.c_mu) / self.c_sd).clamp(-8.0, 8.0) * wf

            n = wf.sum(dim=1, keepdim=True).clamp(min=1.0)
            mu = (t * wf).sum(dim=1, keepdim=True) / n
            sd = torch.sqrt((((t - mu) ** 2) * wf).sum(dim=1, keepdim=True) / n + 1e-8)
            zf = ((t - mu) / (sd + 0.05)).clamp(-6.0, 6.0) * wf

            miss_f = (bad & cm[..., None]).float()
            parts = [t, zf, miss_f]
            if self.crank:
                with torch.no_grad():
                    rk = _stable_midpoint_rank(t.detach(), valid)
                parts.append(rk)
            cin = torch.cat(parts, dim=-1) * cm.float()[..., None]

            dx = self.cnum(cin.to(self.cnum[0].weight.dtype))
            if self.c_rbf is not None:
                with torch.no_grad():
                    tz = torch.cat([t.detach(), zf.detach()], dim=-1)
                    ww = torch.cat([wf, wf], dim=-1)
                    rb = torch.exp(-((tz[..., None] - self.c_centers) * self.c_gamma) ** 2) * ww[..., None]
                dx = dx + self.c_rbf(rb.flatten(-2).to(self.c_rbf.weight.dtype))

            dx = dx * cm.to(dx.dtype)[..., None]
            if rf_gate is not None:
                dx = dx * rf_gate[..., None].to(dx.dtype)

            c_side: Optional[Tensor] = None
            if self.c_hw is not None:
                if self.fp32_head:
                    cin_hw = cin.float()
                    if self.c_hw_ln is not None:
                        cin_hw = F.layer_norm(
                            cin_hw,
                            self.c_hw_ln.normalized_shape,
                            self.c_hw_ln.weight.float(),
                            self.c_hw_ln.bias.float(),
                            self.c_hw_ln.eps,
                        )
                    h0 = F.gelu(
                        F.linear(cin_hw, self.c_hw[0].weight.float(), self.c_hw[0].bias.float())
                    )
                    c_side = F.linear(h0, self.c_hw[2].weight.float(), self.c_hw[2].bias.float()).squeeze(-1)
                else:
                    cin_hw = cin.to(self.c_hw[0].weight.dtype)
                    if self.c_hw_ln is not None:
                        cin_hw = self.c_hw_ln(cin_hw.to(self.c_hw_ln.weight.dtype)).to(self.c_hw[0].weight.dtype)
                    c_side = self.c_hw(cin_hw).squeeze(-1)
                c_side = c_side * cm.to(c_side.dtype)
                if rf_gate is not None:
                    c_side = c_side * rf_gate.to(c_side.dtype)

        return dx, c_side


# ======================================================================================
# 2. BEHAVIORAL ENCODER + O(d)-INVARIANT BEH_IMPUTE
# ======================================================================================
def compute_beh_scalars(
    cb: Tensor,
    hb: Tensor,
    cb_ok: Tensor,
    hb_ok: Tensor,
    c_deg: Tensor,
    et: Tensor,
    beh_sim_ch: Tensor,
    beh_sim_cc: Tensor,
    ok_cc: Tensor,
    sub_th: float = 0.30,
    fc_center: bool = True,
) -> Tensor:
    """Compute rotation-invariant 9-scalar (or 15-scalar with ``fc_center=True``) behavioral features."""
    B, M = cb_ok.shape
    H = hb_ok.shape[1]
    dev = cb.device
    ok_ch = cb_ok[:, :, None] & hb_ok[:, None, :]
    neg = -2.0

    def _mx(mask_ch: Tensor) -> Tensor:
        v = beh_sim_ch.masked_fill(~mask_ch, neg).max(dim=2).values
        return torch.where(v <= -1.5, torch.zeros_like(v), v)

    if H > 0:
        hp_f = torch.arange(H, device=dev, dtype=torch.float32)[None, :]
        h_has = hb_ok.any(dim=1)
        w6 = torch.exp(-hp_f / 6.0) * hb_ok.float()
        h_sum6 = (hb * w6[..., None]).sum(dim=1)
        h_c6 = h_sum6 * torch.rsqrt((h_sum6 * h_sum6).sum(dim=-1, keepdim=True) + 1e-8)
        u_rec6 = (cb * h_c6[:, None, :]).sum(dim=-1) * (cb_ok & h_has[:, None]).float()

        w16 = torch.exp(-hp_f / 16.0) * hb_ok.float()
        h_sum16 = (hb * w16[..., None]).sum(dim=1)
        h_c16 = h_sum16 * torch.rsqrt((h_sum16 * h_sum16).sum(dim=-1, keepdim=True) + 1e-8)
        u_rec16 = (cb * h_c16[:, None, :]).sum(dim=-1) * (cb_ok & h_has[:, None]).float()

        ok_sub = ok_cc & cb_ok[:, :, None] & cb_ok[:, None, :] & (beh_sim_cc > sub_th)
        has_sub = ok_sub.any(dim=2).float()
        sub_logit = (6.0 * (beh_sim_cc - sub_th)).masked_fill(~ok_sub, -1e4)
        w_sub = torch.softmax(sub_logit, dim=2) * ok_sub.float()
        nb_u16 = torch.einsum("bmj,bj->bm", w_sub, u_rec16)
        beh_sub_contrast = (u_rec16 - nb_u16) * has_sub * cb_ok.float()

        hp = torch.arange(H, device=dev)[None, :]
        max_all = _mx(ok_ch)
        max10 = _mx(ok_ch & (hp < 10)[:, None, :])
        k3 = min(3, H)
        sm = beh_sim_ch.masked_fill(~ok_ch, neg)
        top_v = sm.topk(k3, dim=2).values
        top_ok = top_v > -1.5
        top3 = (
            top_v.masked_fill(~top_ok, 0.0).sum(dim=2) / top_ok.float().sum(dim=2).clamp(min=1.0)
        ) * top_ok.any(dim=2).float()
        is_deep = (et == 6) | (et == 8) | (et == 10)
        deep_mx = _mx(ok_ch & is_deep[:, None, :])
    else:
        zeros = torch.zeros((B, M), device=dev, dtype=torch.float32)
        u_rec6 = u_rec16 = beh_sub_contrast = max_all = max10 = top3 = deep_mx = zeros

    deg_feat = (c_deg.float() / 10.0) * cb_ok.float()
    sc9 = torch.stack(
        [cb_ok.float(), deg_feat, u_rec6, u_rec16, beh_sub_contrast, max_all, max10, top3, deep_mx],
        dim=-1,
    )
    if not fc_center:
        return sc9

    ok_f = cb_ok.float()[..., None]
    n_ok = ok_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    fc_cols = sc9[..., _FC_IDX_9]
    mu_ok = (fc_cols * ok_f).sum(dim=1, keepdim=True) / n_ok
    fc_centered = (fc_cols - mu_ok) * ok_f
    return torch.cat([sc9, fc_centered], dim=-1)


class BehMetricDistiller(nn.Module):
    """O(d)-invariant SwiGLU distiller mapping content+cat -> unit collaborative sphere(s)."""

    def __init__(self, d_out: int = 64, hidden: int = 256, has_m2: bool = False) -> None:
        super().__init__()
        self.d_out = int(d_out)
        self.has_m2 = bool(has_m2)
        self.cat_emb = nn.Embedding(64, 16)
        self.in_norm = nn.LayerNorm(128 + 16)
        self.w12 = nn.Linear(128 + 16, 2 * int(hidden))
        self.w3 = nn.Linear(int(hidden), self.d_out)
        if self.has_m2:
            self.w3_2 = nn.Linear(int(hidden), self.d_out)
        else:
            self.w3_2 = None

    def _encode_trunk(self, x_norm: Tensor, cat: Tensor) -> Tensor:
        h = torch.cat([x_norm.float(), self.cat_emb(cat.long().clamp(0, 63)).float()], dim=-1)
        h = self.in_norm(h.to(self.in_norm.weight.dtype))
        g, v = self.w12(h).chunk(2, dim=-1)
        return F.silu(g) * v

    def forward(self, x_norm: Tensor, cat: Tensor, valid_mask: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        h = self._encode_trunk(x_norm, cat)
        vm = valid_mask.float()[..., None]
        z1 = self.w3(h).float()
        z1 = z1 * torch.rsqrt((z1 * z1).sum(dim=-1, keepdim=True) + 1e-8) * vm
        if self.w3_2 is not None:
            z2 = self.w3_2(h).float()
            z2 = z2 * torch.rsqrt((z2 * z2).sum(dim=-1, keepdim=True) + 1e-8) * vm
            return z1, z2
        return z1, None


class ColdImputeGate(nn.Module):
    """Learned cold-reliability gate producing ``(g_metric, g_bridge) in (0, 1)^2``."""

    def __init__(self, hidden: int = 32) -> None:
        super().__init__()
        self.cat_emb = nn.Embedding(64, 8)
        self.net = nn.Sequential(
            nn.Linear(8 + 5 + 4, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), 2),
        )
        nn.init.zeros_(self.net[2].bias)

    def forward(
        self,
        cc: Tensor,
        f: Tensor,
        br_maxsim: Tensor,
        has_sib_f: Tensor,
        cb_ok_f: Tensor,
        is_cold_f: Tensor,
    ) -> Tensor:
        ce = self.cat_emb(cc.long().clamp(0, 63)).float()
        aux = torch.stack([br_maxsim.float(), has_sib_f.float(), cb_ok_f.float(), is_cold_f.float()], dim=-1)
        inp = torch.cat([ce, f.float(), aux], dim=-1).to(self.net[0].weight.dtype)
        return torch.sigmoid(self.net(inp).float())


class BridgeTempParams(nn.Module):
    """Learnable positive affinity parameters for 1-hop O(d)-equivariant warm-sibling bridge."""

    def __init__(self, tau_c: float = 12.0, tau_z: float = 4.0, b_cat: float = 1.0) -> None:
        super().__init__()
        self.raw_tau_c = nn.Parameter(torch.tensor(math.log(math.expm1(tau_c)), dtype=torch.float32))
        self.raw_tau_z = nn.Parameter(torch.tensor(math.log(math.expm1(tau_z)), dtype=torch.float32))
        self.b_cat = nn.Parameter(torch.tensor(float(b_cat), dtype=torch.float32))

    def get_params(self) -> Tuple[Tensor, Tensor, Tensor]:
        tau_c = F.softplus(self.raw_tau_c.float()).clamp(min=0.5, max=32.0)
        tau_z = F.softplus(self.raw_tau_z.float()).clamp(min=0.0, max=32.0)
        b_cat = self.b_cat.float().clamp(-6.0, 6.0)
        return tau_c, tau_z, b_cat


def _compute_gram_kl_loss_per_feed(
    z_c: Tensor,
    z_h: Tensor,
    cb_real: Tensor,
    hb_real: Tensor,
    c_ok: Tensor,
    h_ok: Tensor,
    cb_ok: Tensor,
    hb_ok: Tensor,
    ok_cc: Tensor,
    kl_w: float = 0.05,
) -> Tensor:
    B = c_ok.shape[0]
    H = h_ok.shape[1]
    dev = z_c.device
    loss_pf = torch.zeros((B,), dtype=torch.float32, device=dev)

    c_w = cb_ok & c_ok
    h_w = hb_ok & h_ok

    if H > 0:
        ok_ch = c_w[:, :, None] & h_w[:, None, :]
        n_ch = ok_ch.float().sum(dim=(1, 2))
        has_ch = n_ch > 0.5
        if has_ch.any():
            s_pred_ch = torch.einsum("bmd,bhd->bmh", z_c, z_h)
            with torch.no_grad():
                s_true_ch = torch.einsum("bmd,bhd->bmh", cb_real, hb_real)
            diff2 = ((s_pred_ch - s_true_ch) ** 2) * ok_ch.float()
            mse_ch = diff2.sum(dim=(1, 2)) / n_ch.clamp(min=1.0)
            loss_pf = loss_pf + torch.where(has_ch, mse_ch, torch.zeros_like(mse_ch))

            if kl_w > 0.0:
                row_cnt = ok_ch.float().sum(dim=2)
                row_ok = row_cnt >= 2.0
                if row_ok.any():
                    tau = 8.0
                    p_true = torch.softmax((s_true_ch * tau).masked_fill(~ok_ch, -1e4), dim=2)
                    log_p_true = torch.log_softmax((s_true_ch * tau).masked_fill(~ok_ch, -1e4), dim=2)
                    log_p_pred = torch.log_softmax((s_pred_ch * tau).masked_fill(~ok_ch, -1e4), dim=2)
                    kl_row = (p_true * (log_p_true - log_p_pred)).masked_fill(~ok_ch, 0.0).sum(dim=2).clamp(min=0.0)
                    n_rows = row_ok.float().sum(dim=1)
                    kl_pf = (kl_row * row_ok.float()).sum(dim=1) / n_rows.clamp(min=1.0)
                    loss_pf = loss_pf + kl_w * torch.where(n_rows > 0.5, kl_pf, torch.zeros_like(kl_pf))

    ok_cc_w = ok_cc & c_w[:, :, None] & c_w[:, None, :]
    n_cc = ok_cc_w.float().sum(dim=(1, 2))
    has_cc = n_cc > 0.5
    if has_cc.any():
        s_pred_cc = torch.einsum("bmd,bjd->bmj", z_c, z_c)
        with torch.no_grad():
            s_true_cc = torch.einsum("bmd,bjd->bmj", cb_real, cb_real)
        diff2_cc = ((s_pred_cc - s_true_cc) ** 2) * ok_cc_w.float()
        mse_cc = diff2_cc.sum(dim=(1, 2)) / n_cc.clamp(min=1.0)
        loss_pf = loss_pf + 0.5 * torch.where(has_cc, mse_cc, torch.zeros_like(mse_cc))

    return loss_pf


def _summarize_sim_5(
    sim_ch: Tensor,
    ok_ch: Tensor,
    h_valid: Tensor,
    et: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, M, H = sim_ch.shape
    dev = sim_ch.device
    if H == 0:
        z = torch.zeros((B, M), dtype=torch.float32, device=dev)
        return z, z, z, z, z

    ok_f = ok_ch.float()
    hp_f = torch.arange(H, device=dev, dtype=torch.float32)[None, None, :]
    w6 = torch.exp(-hp_f / 6.0) * ok_f
    u_rec6 = ((sim_ch * w6).sum(dim=2) / w6.sum(dim=2).clamp(min=1e-6)) * ok_ch.any(dim=2).float()

    w16 = torch.exp(-hp_f / 16.0) * ok_f
    u_rec16 = ((sim_ch * w16).sum(dim=2) / w16.sum(dim=2).clamp(min=1e-6)) * ok_ch.any(dim=2).float()

    neg = -2.0
    sm = sim_ch.masked_fill(~ok_ch, neg)
    max_all = sm.max(dim=2).values
    max_all = torch.where(max_all <= -1.5, torch.zeros_like(max_all), max_all)

    k3 = min(3, H)
    top_v = sm.topk(k3, dim=2).values
    top_ok = top_v > -1.5
    top3 = (
        top_v.masked_fill(~top_ok, 0.0).sum(dim=2) / top_ok.float().sum(dim=2).clamp(min=1.0)
    ) * top_ok.any(dim=2).float()

    is_deep = ((et == 6) | (et == 8) | (et == 10)) & h_valid
    ok_deep = ok_ch & is_deep[:, None, :]
    dm = sim_ch.masked_fill(~ok_deep, neg).max(dim=2).values
    deep_mx = torch.where(dm <= -1.5, torch.zeros_like(dm), dm)
    return u_rec6, u_rec16, max_all, top3, deep_mx


class BehImputeModule(nn.Module):
    """O(d)-invariant Gram+KL metric distiller + 1-hop warm-sibling bridge."""

    def __init__(
        self,
        d: int,
        has_m2: bool = False,
        imp_dim: int = 64,
        hidden: int = 256,
        loss_w: float = 0.10,
        kl_w: float = 0.05,
        rep_attn: int = 2,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.loss_w = float(loss_w)
        self.kl_w = float(kl_w)
        ta_dv = max(32, self.d // 8)

        self.distill = BehMetricDistiller(d_out=imp_dim, hidden=hidden, has_m2=has_m2)
        self.gate = ColdImputeGate(hidden=32)
        self.br_temp = BridgeTempParams(tau_c=12.0, tau_z=4.0, b_cat=1.0)
        self.tattn_imp = TargetAttn(self.d, nh=8, dv=ta_dv, tav=True, rep_attn=rep_attn, zero_init_out=True)
        self.sc_norm = nn.LayerNorm(18)
        self.sc_proj = nn.Linear(18, self.d)
        nn.init.zeros_(self.sc_proj.weight)
        nn.init.zeros_(self.sc_proj.bias)

    def forward(
        self,
        Cn: Tensor,
        Hn: Tensor,
        c_ok: Tensor,
        h_ok: Tensor,
        cm: Tensor,
        cc: Tensor,
        hc: Tensor,
        f: Tensor,
        et: Tensor,
        es: Tensor,
        same_ch: Tensor,
        ok_cc: Tensor,
        raw_beh: Sequence[Dict[str, Tensor]],
        post_beh: Sequence[Dict[str, Tensor]],
        has_pos: bool,
        h_rep: Optional[Tensor] = None,
        log_rep: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
        B, M = cm.shape
        H = h_ok.shape[1]
        dev = cm.device
        cmf = cm.float()[..., None]
        Cn_m = Cn.float() * c_ok.float()[..., None]
        Hn_m = Hn.float() * h_ok.float()[..., None]

        z_c1, z_c2 = self.distill(Cn_m, cc, c_ok)
        if H > 0:
            z_h1, z_h2 = self.distill(Hn_m, hc, h_ok)
        else:
            z_h1 = torch.zeros((B, 0, self.distill.d_out), dtype=torch.float32, device=dev)
            z_h2 = z_h1 if self.distill.has_m2 else None

        has_m2_rt = self.distill.has_m2 and len(raw_beh) >= 2 and z_c2 is not None and z_h2 is not None

        imp_loss: Optional[Tensor] = None
        if self.training and torch.is_grad_enabled() and self.loss_w > 0.0 and has_pos:
            r0 = raw_beh[0]
            aux_pf = _compute_gram_kl_loss_per_feed(
                z_c1,
                z_h1,
                r0["cb"],
                r0["hb"],
                c_ok,
                h_ok,
                r0["cb_ok"],
                r0["hb_ok"],
                ok_cc,
                kl_w=self.kl_w,
            )
            if has_m2_rt:
                r1 = raw_beh[1]
                aux_pf2 = _compute_gram_kl_loss_per_feed(
                    z_c2,
                    z_h2,
                    r1["cb"],
                    r1["hb"],
                    c_ok,
                    h_ok,
                    r1["cb_ok"],
                    r1["hb_ok"],
                    ok_cc,
                    kl_w=self.kl_w,
                )
                aux_pf = 0.5 * (aux_pf + aux_pf2)
            imp_loss = self.loss_w * aux_pf.mean()

        ok_imp_ch = c_ok[:, :, None] & h_ok[:, None, :]
        ok_imp_cc = ok_cc & c_ok[:, :, None] & c_ok[:, None, :]
        if H > 0:
            imp_sim_ch = torch.einsum("bmd,bhd->bmh", z_c1, z_h1)
            if has_m2_rt:
                imp_sim_ch = 0.5 * (imp_sim_ch + torch.einsum("bmd,bhd->bmh", z_c2, z_h2))
            imp_sim_ch = imp_sim_ch * ok_imp_ch.float()
        else:
            imp_sim_ch = torch.zeros((B, M, 0), dtype=torch.float32, device=dev)

        imp_sim_cc = torch.einsum("bmd,bjd->bmj", z_c1, z_c1)
        if has_m2_rt:
            imp_sim_cc = 0.5 * (imp_sim_cc + torch.einsum("bmd,bjd->bmj", z_c2, z_c2))
        imp_sim_cc = imp_sim_cc * ok_imp_cc.float()

        # 1-hop warm-sibling bridge strictly over post-dropout warm siblings j != i
        p0 = post_beh[0]
        post_cb_ok = p0["cb_ok"]
        post_hb_ok = p0["hb_ok"]
        cb_post = p0["cb"]
        hb_post = p0["hb"]

        sim_cc_raw = torch.einsum("bmd,bjd->bmj", Cn_m, Cn_m)
        ok_sib = ok_cc & c_ok[:, :, None] & c_ok[:, None, :] & post_cb_ok[:, None, :]
        has_sib = ok_sib.any(dim=2)
        br_maxsim = sim_cc_raw.masked_fill(~ok_sib, -2.0).max(dim=2).values
        br_maxsim = torch.where(has_sib & (br_maxsim > -1.5), br_maxsim, torch.zeros_like(br_maxsim))

        tau_c, tau_z, b_cat = self.br_temp.get_params()
        same_cat_cc = ((cc[:, :, None] == cc[:, None, :]) & ok_sib).float()
        aff = (tau_c * sim_cc_raw + tau_z * imp_sim_cc.detach() + b_cat * same_cat_cc).clamp(-40.0, 40.0)
        w_sib = torch.softmax(aff.masked_fill(~ok_sib, -1e4), dim=2) * ok_sib.float()

        cb_br = torch.einsum("bmj,bjd->bmd", w_sib, cb_post)
        br_nrm = torch.linalg.vector_norm(cb_br, dim=-1, keepdim=True)
        has_sib = has_sib & (br_nrm[:, :, 0] > 1e-6)
        cb_br = torch.where(has_sib[..., None], cb_br / br_nrm.clamp(min=1e-6), torch.zeros_like(cb_br))

        ok_br_ch = has_sib[:, :, None] & post_hb_ok[:, None, :]
        if H > 0:
            br_sim_ch = torch.einsum("bmd,bhd->bmh", cb_br, hb_post) * ok_br_ch.float()
        else:
            br_sim_ch = torch.zeros((B, M, 0), dtype=torch.float32, device=dev)
        ok_br_cc = ok_cc & has_sib[:, :, None] & has_sib[:, None, :]
        br_sim_cc = torch.einsum("bmd,bjd->bmj", cb_br, cb_br) * ok_br_cc.float()

        is_cold = cm & (~post_cb_ok)
        is_cold_f = is_cold.float()
        cb_ok_f = post_cb_ok.float()
        has_sib_f = has_sib.float()

        gates = self.gate(cc, f, br_maxsim, has_sib_f, cb_ok_f, is_cold_f)
        g_metric = gates[..., 0] * cm.float()
        g_bridge = gates[..., 1] * has_sib_f

        eff_imp_ch = g_metric[:, :, None] * is_cold_f[:, :, None] * imp_sim_ch + g_bridge[:, :, None] * br_sim_ch
        eff_imp_cc = (
            g_metric[:, :, None] * is_cold_f[:, :, None] * imp_sim_cc + g_bridge[:, :, None] * br_sim_cc
        ) * ok_cc.float()

        iu6, iu16, imx, it3, idm = _summarize_sim_5(imp_sim_ch, ok_imp_ch, h_ok, et)
        bu6, bu16, bmx, bt3, bdm = _summarize_sim_5(br_sim_ch, ok_br_ch, post_hb_ok, et)

        iu6_g, iu16_g, imx_g, it3_g, idm_g = (
            iu6 * g_metric * is_cold_f,
            iu16 * g_metric * is_cold_f,
            imx * g_metric * is_cold_f,
            it3 * g_metric * is_cold_f,
            idm * g_metric * is_cold_f,
        )
        bu6_g, bu16_g, bmx_g, bt3_g, bdm_g = (
            bu6 * g_bridge,
            bu16 * g_bridge,
            bmx * g_bridge,
            bt3 * g_bridge,
            bdm * g_bridge,
        )
        fc_raw = torch.stack([iu16_g, imx_g, bu16_g, bmx_g], dim=-1)
        n_cm = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
        fc_mu = (fc_raw * cmf).sum(dim=1, keepdim=True) / n_cm
        fc_c = (fc_raw - fc_mu) * cmf

        sc18 = torch.cat(
            [
                torch.stack(
                    [
                        is_cold_f,
                        has_sib_f,
                        br_maxsim,
                        is_cold_f * br_maxsim,
                        iu6_g,
                        iu16_g,
                        imx_g,
                        it3_g,
                        idm_g,
                        bu6_g,
                        bu16_g,
                        bmx_g,
                        bt3_g,
                        bdm_g,
                    ],
                    dim=-1,
                ),
                fc_c,
            ],
            dim=-1,
        ) * cmf

        ta_mask = (is_cold | has_sib).float()[..., None]
        ta_imp = (
            self.tattn_imp(eff_imp_ch, Cn, Hn, h_ok, et, es, same_ch, h_rep=h_rep, log_rep=log_rep)
            * ta_mask.to(Cn.dtype)
        )
        dx = ta_imp + self.sc_proj(self.sc_norm(sc18.to(self.sc_norm.weight.dtype))).to(Cn.dtype)
        dx = dx * cm[..., None].to(dx.dtype)
        return dx, eff_imp_ch, eff_imp_cc, imp_loss


class BehavioralEncoder(nn.Module):
    """Composable multi-manifold behavioral encoder supporting ``0..N`` manifolds and ``BehImpute``."""

    def __init__(
        self,
        d: int,
        manifolds: Sequence[BehManifoldConfig],
        rep_attn: int = 2,
        beh_impute: bool = False,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.manifolds: Tuple[BehManifoldConfig, ...] = tuple(manifolds)
        self.n_manifolds = len(self.manifolds)
        self.use_beh_impute = bool(beh_impute) and self.n_manifolds > 0

        ta_dv = max(32, self.d // 8)
        self.tattn_list = nn.ModuleList()
        self.sc_norm_list = nn.ModuleList()
        self.sc_proj_list = nn.ModuleList()

        for bm in self.manifolds:
            self.tattn_list.append(
                TargetAttn(self.d, nh=8, dv=ta_dv, tav=True, rep_attn=rep_attn, zero_init_out=True)
            )
            n_sc = 15 if bm.fc_center else 9
            self.sc_norm_list.append(nn.LayerNorm(n_sc))
            proj = nn.Linear(n_sc, self.d)
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)
            self.sc_proj_list.append(proj)

        if self.use_beh_impute:
            self.beh_impute = BehImputeModule(
                d=self.d,
                has_m2=(self.n_manifolds >= 2),
                rep_attn=rep_attn,
            )
        else:
            self.beh_impute = None

    def _extract_manifold_inputs(
        self,
        batch: Mapping[str, Any],
        cm: Tensor,
        hm: Tensor,
    ) -> List[Optional[Dict[str, Tensor]]]:
        """Support canonical ``batch['beh']`` (list or dict) and legacy ``C_beh*`` keys."""
        out: List[Optional[Dict[str, Tensor]]] = []
        beh_field = batch.get("beh")
        if isinstance(beh_field, Mapping):
            for bm in self.manifolds:
                entry = beh_field.get(bm.name)
                out.append(entry if isinstance(entry, Mapping) else None)
            return out
        if isinstance(beh_field, (list, tuple)):
            for i in range(self.n_manifolds):
                entry = beh_field[i] if i < len(beh_field) else None
                out.append(entry if isinstance(entry, Mapping) else None)
            return out

        # Legacy fallback keys: C_beh / C_beh2 / C_beh3
        suffixes = ("", "2", "3")
        for i in range(self.n_manifolds):
            sfx = suffixes[i] if i < len(suffixes) else str(i + 1)
            ck = f"C_beh{sfx}"
            hk = f"H_beh{sfx}"
            if ck in batch and hk in batch:
                out.append(
                    {
                        "cb": batch[ck],
                        "hb": batch[hk],
                        "cb_ok": batch.get(f"c_beh{sfx}_ok", cm),
                        "hb_ok": batch.get(f"h_beh{sfx}_ok", hm),
                        "c_deg": batch.get(f"c_beh{sfx}_deg", torch.zeros_like(cm, dtype=torch.float32)),
                    }
                )
            else:
                out.append(None)
        return out

    def forward(
        self,
        batch: Mapping[str, Any],
        Cn: Tensor,
        Hn: Tensor,
        c_ok: Tensor,
        h_ok: Tensor,
        cm: Tensor,
        hm: Tensor,
        cc: Tensor,
        hc: Tensor,
        f: Tensor,
        et: Tensor,
        es: Tensor,
        same_ch: Tensor,
        same_cc: Tensor,
        ok_cc: Tensor,
        h_rep: Optional[Tensor] = None,
        log_rep: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor], Dict[str, Any], Optional[Tensor]]:
        B, M = cm.shape
        H = hm.shape[1]
        dev = cm.device
        zero_dx = torch.zeros((B, M, self.d), device=dev, dtype=Cn.dtype)
        if self.n_manifolds == 0:
            return zero_dx, None, None, {"beh_per_manifold": [], "imp_sim_ch": None, "imp_sim_cc": None}, None

        entries = self._extract_manifold_inputs(batch, cm, hm)
        if all(e is None for e in entries):
            return zero_dx, None, None, {"beh_per_manifold": [], "imp_sim_ch": None, "imp_sim_cc": None}, None

        # Joint feed dropout uniform draw shared across manifolds when training.
        u_joint = torch.rand((B, 1), device=dev) if self.training else None

        dx_total = zero_dx
        ch_biases: List[Tensor] = []
        cc_biases: List[Tensor] = []
        per_m: List[Dict[str, Any]] = []
        raw_beh_list: List[Dict[str, Tensor]] = []
        post_beh_list: List[Dict[str, Tensor]] = []

        for i, (bm, entry) in enumerate(zip(self.manifolds, entries)):
            if entry is None:
                z_ch = torch.zeros((B, M, H), dtype=torch.float32, device=dev)
                z_cc = torch.zeros((B, M, M), dtype=torch.float32, device=dev)
                z_ok_c = torch.zeros((B, M), dtype=torch.bool, device=dev)
                z_ok_h = torch.zeros((B, H), dtype=torch.bool, device=dev)
                z_cb = torch.zeros((B, M, bm.dim), dtype=torch.float32, device=dev)
                z_hb = torch.zeros((B, H, bm.dim), dtype=torch.float32, device=dev)
                raw_beh_list.append({"cb": z_cb, "hb": z_hb, "cb_ok": z_ok_c, "hb_ok": z_ok_h})
                post_beh_list.append({"cb": z_cb, "hb": z_hb, "cb_ok": z_ok_c, "hb_ok": z_ok_h})
                ch_biases.append(z_ch)
                cc_biases.append(z_cc)
                per_m.append(
                    {
                        "name": bm.name,
                        "sim_ch": z_ch,
                        "sim_cc": z_cc,
                        "u_rec6": torch.zeros((B, M), dtype=torch.float32, device=dev),
                        "cb_ok": z_ok_c,
                        "hb_ok": z_ok_h,
                    }
                )
                continue

            raw_cb_ok = entry["cb_ok"].bool() & cm
            raw_hb_ok = entry["hb_ok"].bool() & hm
            cb_raw = entry["cb"].float() * raw_cb_ok.float()[..., None]
            hb_raw = entry["hb"].float() * raw_hb_ok.float()[..., None]
            c_deg = (
                entry["c_deg"].float()
                if ("c_deg" in entry and entry["c_deg"] is not None)
                else torch.zeros((B, M), dtype=torch.float32, device=dev)
            )
            raw_beh_list.append({"cb": cb_raw, "hb": hb_raw, "cb_ok": raw_cb_ok, "hb_ok": raw_hb_ok})

            cb_ok = raw_cb_ok
            hb_ok = raw_hb_ok
            if self.training:
                feed_p = float(bm.drop_feed)
                indep_p = float(bm.drop_indep) if self.n_manifolds > 1 else 0.0
                eff_feed_p = 1.0 - (1.0 - feed_p) * (1.0 - indep_p)
                item_p = max(0.0, (float(bm.drop_row) - eff_feed_p) / max(1.0 - eff_feed_p, 1e-6))

                keep = torch.ones((B, 1), dtype=torch.bool, device=dev)
                if feed_p > 0.0 and u_joint is not None:
                    keep = keep & (u_joint >= feed_p)
                if indep_p > 0.0:
                    keep = keep & (torch.rand((B, 1), device=dev) >= indep_p)
                cb_ok = cb_ok & keep
                hb_ok = hb_ok & keep
                if item_p > 0.0:
                    cb_ok = cb_ok & (torch.rand((B, M), device=dev) >= item_p)
                    hb_ok = hb_ok & (torch.rand((B, H), device=dev) >= item_p)
                # Opt-in coordinated post-raw_beh candidate dropout from input plugins (e.g. cold_item_drop_v2).
                # Applied strictly AFTER raw_beh_list capture so BehImputeModule keeps 100% of ground-truth targets.
                post_drop = entry.get("post_drop_mask")
                if not torch.is_tensor(post_drop):
                    post_drop = batch.get("beh_post_drop_mask")
                if torch.is_tensor(post_drop):
                    cb_ok = cb_ok & (~post_drop.to(device=dev, dtype=torch.bool))

            cb = cb_raw * cb_ok.float()[..., None]
            hb = hb_raw * hb_ok.float()[..., None]
            post_beh_list.append({"cb": cb, "hb": hb, "cb_ok": cb_ok, "hb_ok": hb_ok})

            with torch.no_grad():
                ok_ch_b = cb_ok[:, :, None] & hb_ok[:, None, :]
                ok_cc_b = ok_cc & cb_ok[:, :, None] & cb_ok[:, None, :]
                if bm.same_cat_only:
                    ok_ch_b = ok_ch_b & (cc[:, :, None] == hc[:, None, :])
                    ok_cc_b = ok_cc_b & same_cc
                if H > 0:
                    sim_ch_b = torch.einsum("bmd,bhd->bmh", cb, hb) * ok_ch_b.float()
                else:
                    sim_ch_b = torch.zeros((B, M, 0), dtype=torch.float32, device=dev)
                sim_cc_b = torch.einsum("bmd,bjd->bmj", cb, cb) * ok_cc_b.float()

                sub_th = 0.20 if bm.dim >= 128 else 0.30
                beh_sc = (
                    compute_beh_scalars(
                        cb,
                        hb,
                        cb_ok,
                        hb_ok,
                        c_deg,
                        et,
                        sim_ch_b,
                        sim_cc_b,
                        ok_cc,
                        sub_th=sub_th,
                        fc_center=bm.fc_center,
                    )
                    * cm.float()[..., None]
                )
                u_rec6 = beh_sc[..., 2]

            # Native FIX_HB2_MASK: use hb_ok directly (recovering h_emb == -1 matches with valid beh!).
            same_ch_b = (cc[:, :, None] == hc[:, None, :]) & hb_ok[:, None, :]
            ta_b = (
                self.tattn_list[i](sim_ch_b, Cn, Hn, hb_ok, et, es, same_ch_b, h_rep=h_rep, log_rep=log_rep)
                * cb_ok.float()[..., None].to(Cn.dtype)
            )
            sc_b = self.sc_proj_list[i](self.sc_norm_list[i](beh_sc.to(self.sc_norm_list[i].weight.dtype))).to(
                Cn.dtype
            )
            dx_total = dx_total + (ta_b + sc_b) * cm[..., None].to(Cn.dtype)

            ch_biases.append(sim_ch_b)
            cc_biases.append(sim_cc_b)
            per_m.append(
                {
                    "name": bm.name,
                    "sim_ch": sim_ch_b,
                    "sim_cc": sim_cc_b,
                    "u_rec6": u_rec6,
                    "cb_ok": cb_ok,
                    "hb_ok": hb_ok,
                }
            )

        imp_sim_ch: Optional[Tensor] = None
        imp_sim_cc: Optional[Tensor] = None
        imp_loss: Optional[Tensor] = None
        if self.beh_impute is not None and raw_beh_list:
            dx_imp, imp_sim_ch, imp_sim_cc, imp_loss = self.beh_impute(
                Cn=Cn,
                Hn=Hn,
                c_ok=c_ok,
                h_ok=h_ok,
                cm=cm,
                cc=cc,
                hc=hc,
                f=f,
                et=et,
                es=es,
                same_ch=same_ch,
                ok_cc=ok_cc,
                raw_beh=raw_beh_list,
                post_beh=post_beh_list,
                has_pos=("pos" in batch),
                h_rep=h_rep,
                log_rep=log_rep,
            )
            dx_total = dx_total + dx_imp
            ch_biases.append(imp_sim_ch)
            cc_biases.append(imp_sim_cc)

        beh_ch_bias = torch.stack(ch_biases, dim=1) if ch_biases else None  # [B, K_beh, M, H]
        beh_cc_bias = torch.stack(cc_biases, dim=1) if cc_biases else None  # [B, K_beh, M, M]
        beh_ctx = {
            "beh_per_manifold": per_m,
            "imp_sim_ch": imp_sim_ch,
            "imp_sim_cc": imp_sim_cc,
        }
        return dx_total, beh_ch_bias, beh_cc_bias, beh_ctx, imp_loss


# ======================================================================================
# 3. EXTRA FEATURE ENCODER
# ======================================================================================
def compute_extra_feat_4k(x: Tensor, cm: Tensor, clip: float = 12.0) -> Tensor:
    """FP32 batch-invariant, permutation-equivariant ``[signed_log1p, z, stable_rank, miss]`` ``[B, M, 4*K]``."""
    xf = x.float()
    cm3 = cm[..., None]
    miss = ~torch.isfinite(xf)
    valid = cm3 & (~miss)
    wf = valid.float()

    x0 = torch.nan_to_num(xf, nan=0.0, posinf=0.0, neginf=0.0) * wf
    xl = (torch.sign(x0) * torch.log1p(x0.abs())).clamp(-clip, clip) * wf

    n = wf.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu = (xl * wf).sum(dim=1, keepdim=True) / n
    var = (((xl - mu) ** 2) * wf).sum(dim=1, keepdim=True) / n
    sd = torch.sqrt(var + 1e-8)
    zf = torch.where(var > 1e-10, ((xl - mu) / (sd + 0.05)).clamp(-6.0, 6.0), torch.zeros_like(xl)) * wf

    with torch.no_grad():
        rk = _stable_midpoint_rank(xl.detach(), valid)

    miss_f = (miss & cm3).float()
    return torch.cat([xl, zf, rk, miss_f], dim=-1) * cm3.float()


class ExtraFeatureBranch(nn.Module):
    """Row-aligned ``K``-col extra feature block -> FP32 4K transform -> zero-init MLP."""

    def __init__(
        self,
        k_in: int,
        d_out: int,
        hidden: int = 256,
        drop: float = 0.10,
        drop_feed: float = 0.15,
        clip: float = 12.0,
        mask_cols: Sequence[int] = (),
        mask_cols_p: float = 1.0,
    ) -> None:
        super().__init__()
        self.k_in = int(k_in)
        self.d_out = int(d_out)
        self.drop_feed = float(drop_feed)
        self.clip = float(clip)
        self.mask_cols_p = float(mask_cols_p)
        if not (0.0 <= self.mask_cols_p <= 1.0):
            raise ValueError(f"mask_cols_p must be in [0.0, 1.0], got {self.mask_cols_p}")

        validated_mask: List[int] = []
        for raw_idx in mask_cols:
            if isinstance(raw_idx, bool) or not isinstance(raw_idx, int):
                raise ValueError(f"mask_cols indices must be int, got {type(raw_idx).__name__} ({raw_idx!r})")
            if not (0 <= raw_idx < self.k_in):
                raise ValueError(
                    f"mask_cols index {raw_idx} out of bounds for k_in={self.k_in} (expected 0 <= idx < {self.k_in})"
                )
            validated_mask.append(int(raw_idx))
        self.mask_cols: Tuple[int, ...] = tuple(validated_mask)
        if self.mask_cols:
            mask_buf = torch.zeros((1, 1, self.k_in), dtype=torch.bool)
            mask_buf[0, 0, list(self.mask_cols)] = True
            self.register_buffer("_mask_buf", mask_buf, persistent=False)
        else:
            self.register_buffer("_mask_buf", None, persistent=False)

        d4 = 4 * self.k_in
        self.norm = nn.LayerNorm(d4)
        self.fc1 = nn.Linear(d4, int(hidden))
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(drop))
        self.fc2 = nn.Linear(int(hidden), self.d_out)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, exf: Tensor, cm: Tensor) -> Tensor:
        with fp32_autocast_disabled(exf):
            x = exf.float()
            if self._mask_buf is not None:
                if self.mask_cols_p >= 1.0:
                    x = x.masked_fill(self._mask_buf, float("nan"))
                elif self.training and self.mask_cols_p > 0.0:
                    drop_c = torch.rand((x.shape[0], 1, 1), device=x.device) < self.mask_cols_p
                    x = x.masked_fill(drop_c & self._mask_buf, float("nan"))
            if self.training and self.drop_feed > 0.0:
                keep_f = torch.rand((x.shape[0], 1, 1), device=x.device) >= self.drop_feed
                x = torch.where(keep_f, x, torch.full_like(x, float("nan")))
            feat4 = compute_extra_feat_4k(x, cm, clip=self.clip)
        h = self.norm(feat4.to(self.norm.weight.dtype))
        h = self.drop(self.act(self.fc1(h)))
        return self.fc2(h) * cm[..., None].to(self.fc2.weight.dtype)


def _probe_extra_dim(cfg: ExtraFeatureConfig) -> Optional[int]:
    candidates: List[str] = list(cfg.regime_paths.values())
    if cfg.dir_path:
        d = Path(cfg.dir_path)
        pfx = cfg.prefix
        for rel in (
            f"{pfx}_train.npy",
            f"{pfx}_train_lag5.npy",
            f"{pfx}_val_G.npy",
            f"{pfx}_val.npy",
            f"{pfx}_test.npy",
            f"train/{pfx}.npy",
            f"train_lag5/{pfx}.npy",
        ):
            candidates.append(str(d / rel))
    for path_s in candidates:
        if path_s and Path(path_s).is_file():
            arr = np.load(path_s, mmap_mode="r")
            if arr.ndim == 2:
                return int(arr.shape[1])
    return None


class ExtraFeatureEncoder(nn.Module):
    """Manages ``0..N`` named :class:`ExtraFeatureBranch` blocks."""

    def __init__(
        self,
        d: int,
        configs: Sequence[ExtraFeatureConfig],
        extra_dims: Optional[Mapping[str, int]] = None,
        drop: float = 0.10,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.configs: Tuple[ExtraFeatureConfig, ...] = tuple(configs)
        self.branches = nn.ModuleDict()
        dims = dict(extra_dims) if extra_dims is not None else {}

        for cfg in self.configs:
            if cfg.feed_level:
                continue
            k = dims.get(cfg.name)
            if k is None:
                k = _probe_extra_dim(cfg)
            if k is not None and int(k) > 0:
                self.branches[cfg.name] = ExtraFeatureBranch(
                    k_in=int(k),
                    d_out=self.d,
                    hidden=256,
                    drop=drop,
                    drop_feed=cfg.drop_feed,
                    mask_cols=cfg.mask_cols,
                    mask_cols_p=cfg.mask_cols_p,
                )

    def forward(self, extra_feats: Optional[Mapping[str, Tensor]], cm: Tensor) -> Tensor:
        B, M = cm.shape
        out = torch.zeros((B, M, self.d), device=cm.device, dtype=torch.float32)
        if not extra_feats or len(self.branches) == 0:
            return out
        for name, branch in self.branches.items():
            if name in extra_feats and extra_feats[name] is not None:
                out = out + branch(extra_feats[name], cm).float()
        return out * cm.float()[..., None]


# ======================================================================================
# 4. TABR-16 HISTORY RETRIEVAL MODULE
# ======================================================================================
class TabR16Module(nn.Module):
    """Native Top-K history retrieval with learned zero-value ``sink`` slot & zero-init output."""

    KEY_DIM: int = 64
    N_RECENCY_BUCKETS: int = 9

    def __init__(
        self,
        d: int,
        n_slots: int = 16,
        dropout: float = 0.1,
        n_event_types: int = 16,
        n_event_sources: int = 32,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.n_slots = int(n_slots)
        self.n_et = int(n_event_types)
        self.n_es = int(n_event_sources)

        self.key = nn.Linear(128, self.KEY_DIM, bias=False)
        self.similarity_scale = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))
        self.type_bias = nn.Embedding(self.n_et, 1)
        nn.init.zeros_(self.type_bias.weight)
        self.sink = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        self.event_type = nn.Embedding(self.n_et, self.d)
        self.event_source = nn.Embedding(self.n_es, self.d)
        self.recency = nn.Embedding(self.N_RECENCY_BUCKETS, self.d)
        self.difference_in = nn.Linear(self.KEY_DIM, 128)
        self.difference_out = nn.Linear(128, self.d, bias=False)
        self.dropout = nn.Dropout(float(dropout))
        self.value_norm = nn.LayerNorm(self.d)
        self.output = nn.Linear(self.d, self.d)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(
        self,
        Cn: Tensor,
        Hn: Tensor,
        c_valid: Tensor,
        h_valid: Tensor,
        et: Tensor,
        es: Tensor,
        cm: Tensor,
        cosine: Optional[Tensor] = None,
    ) -> Tensor:
        B, M, _ = Cn.shape
        K = Hn.shape[1]
        out_dtype = self.output.weight.dtype
        if K == 0 or M == 0:
            return torch.zeros((B, M, self.d), dtype=out_dtype, device=Cn.device)

        n_slots = min(self.n_slots, K)
        with fp32_autocast_disabled(Cn):
            if cosine is None:
                cos_f = torch.einsum("bmd,bkd->bmk", Cn.float(), Hn.float())
            else:
                cos_f = cosine.float()
            cos_masked = cos_f.masked_fill(~h_valid[:, None, :], -2.0)
            # Break exact-duplicate history cosine ties deterministically by recency (slot 0 preferred).
            k_tie = torch.arange(K, device=Cn.device, dtype=torch.float32) * 1e-6
            _, slot = (cos_masked - k_tie[None, None, :]).topk(n_slots, dim=-1)
            top = cos_masked.gather(-1, slot)

        valid = (top > -1.5) & c_valid[..., None]

        kd = self.key.weight.dtype
        candidate_key = self.key(Cn.to(kd))
        history_key = self.key(Hn.to(kd))
        flat = (slot + (torch.arange(B, device=Cn.device) * K)[:, None, None]).reshape(-1)
        neighbour_key = history_key.reshape(B * K, -1)[flat].view(B, M, n_slots, -1)
        difference = candidate_key[:, :, None, :] - neighbour_key

        et_c = et.long().clamp(0, self.n_et - 1)
        es_c = es.long().clamp(0, self.n_es - 1)
        neighbour_type = et_c.reshape(-1)[flat].view(B, M, n_slots)
        neighbour_source = es_c.reshape(-1)[flat].view(B, M, n_slots)
        bucket = torch.floor(torch.log2(1.0 + slot.float())).long().clamp(0, self.N_RECENCY_BUCKETS - 1)

        with fp32_autocast_disabled(Cn):
            diff_f = difference.float()
            logit = (
                -(diff_f * diff_f).sum(dim=-1)
                + self.similarity_scale.float() * top
                + self.type_bias(neighbour_type).squeeze(-1).float()
            )
            logit = logit.masked_fill(~valid, float("-inf"))
            logit = torch.cat([self.sink.float().expand(B, M, 1), logit], dim=-1)
            weight = torch.softmax(logit, dim=-1)

        diff_h = self.difference_out(self.dropout(F.relu(self.difference_in(difference))))
        value = (
            self.event_type(neighbour_type)
            + self.event_source(neighbour_source)
            + self.recency(bucket)
            + diff_h.to(self.event_type.weight.dtype)
        )
        value = self.value_norm(value)
        summary = (weight[..., 1:, None].to(value.dtype) * value).sum(dim=2)
        has_any_h = h_valid.any(dim=1).float()[:, None, None].to(out_dtype)
        return self.output(summary.to(out_dtype)) * cm[..., None].to(out_dtype) * has_any_h


# ======================================================================================
# 5. CTX-COMP MODULE (13 ONLINE COMPETITION & NEAR-DUP SCALARS + 13 Z-SCORES = 26)
# ======================================================================================
def _gather_first_k_valid_hist(Hn: Tensor, h_valid: Tensor, k_max: int) -> Tuple[Tensor, Tensor]:
    B, H, D = Hn.shape
    K = min(int(k_max), H)
    if K == 0:
        return (
            torch.zeros((B, 0, D), dtype=torch.float32, device=Hn.device),
            torch.zeros((B, 0), dtype=torch.bool, device=Hn.device),
        )
    order = (~h_valid).to(torch.int64).argsort(dim=1, stable=True)[:, :K]
    mask_k = h_valid.gather(1, order)
    Hm = Hn.gather(1, order[..., None].expand(B, K, D)) * mask_k.float()[..., None]
    return Hm, mask_k


def _top5_other_mean_sim(score: Tensor, S_cc: Tensor, c_valid: Tensor) -> Tensor:
    B, M = score.shape
    k_take = min(6, M)
    if k_take <= 1:
        return torch.zeros((B, M), dtype=torch.float32, device=score.device)
    top_v, top_idx = score.topk(k_take, dim=1, largest=True, sorted=True)
    top_ok = top_v > -5.0
    idx_exp = top_idx[:, None, :].expand(B, M, k_take)
    s_top = S_cc.gather(2, idx_exp)
    arange_m = torch.arange(M, device=score.device)[None, :, None]
    elig = top_ok[:, None, :] & (idx_exp != arange_m)
    rank_elig = elig.to(torch.int64).cumsum(dim=2)
    keep = elig & (rank_elig <= 5)
    cnt = keep.float().sum(dim=2)
    out = (s_top * keep.float()).sum(dim=2) / cnt.clamp(min=1.0)
    return torch.where((cnt > 0.5) & c_valid, out, torch.zeros_like(out))


def _hard_comp_gpu(
    S_raw: Tensor,
    cm: Tensor,
    c_valid: Tensor,
    mask_k: Tensor,
    decay: float,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    B, M, K = S_raw.shape
    dev = S_raw.device
    z0 = torch.zeros((B, M), dtype=torch.float32, device=dev)
    if K == 0 or M == 0:
        return z0, z0, z0, z0, z0

    has_h = mask_k.any(dim=1)
    valid_ik = c_valid[:, :, None] & mask_k[:, None, :]
    S = torch.where(
        valid_ik,
        S_raw,
        torch.where(cm[:, :, None], torch.full_like(S_raw, -9.0), torch.full_like(S_raw, -1e4)),
    )

    kf = torch.arange(K, device=dev, dtype=torch.float32)[None, :]
    w = (float(decay) ** kf) * mask_k.float()
    wsum = w.sum(dim=1, keepdim=True).clamp(min=1e-12)

    order = torch.argsort(-S, dim=1, stable=True)
    arange_m = torch.arange(M, device=dev)[None, :, None].expand(B, M, K)
    r_lo = torch.empty_like(order)
    r_lo.scatter_(1, order, arange_m)
    # Dual-direction midpoint rank makes Rf strictly permutation-equivariant on tied candidates
    # while remaining bit-identical to r_lo whenever candidate scores are distinct.
    order_rev = torch.argsort(-S.flip(1), dim=1, stable=True)
    r_hi_rev = torch.empty_like(order_rev)
    r_hi_rev.scatter_(1, order_rev, arange_m)
    r_hi = r_hi_rev.flip(1)
    R = r_lo
    Rf = 0.5 * (r_lo.float() + r_hi.float())

    w3 = w[:, None, :]
    b1_all = S.gather(1, order[:, 0:1, :])
    is_top1 = (r_lo == 0) | (S >= b1_all - 1e-6)
    top1_share = is_top1.float() / is_top1.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    top1w = (w3 * top1_share).sum(dim=2) / wsum
    rrw = (w3 / (1.0 + Rf)).sum(dim=2) / wsum

    m_feed = cm.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    s_soft_in = S.masked_fill(~c_valid[:, :, None], -1e4)
    b1_ok = s_soft_in.max(dim=1, keepdim=True).values
    ex = torch.exp(((s_soft_in - b1_ok) / 0.05).clamp(max=0.0)) * c_valid[:, :, None].float()
    p05 = ex / ex.sum(dim=1, keepdim=True).clamp(min=1e-12)
    soft05 = ((w3 * p05).sum(dim=2) / wsum) * m_feed

    S_for_jb = S.masked_fill(~mask_k[:, None, :], -1e4)
    jb = S_for_jb.argmax(dim=2)
    jb_u = jb[..., None]
    r_jb = Rf.gather(2, jb_u).squeeze(-1)
    bestrk = torch.where(m_feed > 1.5, r_jb / (m_feed - 1.0).clamp(min=1.0), torch.zeros_like(r_jb))

    b1 = S.gather(1, order[:, 0:1, :]).squeeze(1)
    if M > 1:
        b2_raw = S.gather(1, order[:, 1:2, :]).squeeze(1)
        b2 = torch.where(m_feed > 1.5, b2_raw, torch.full_like(b2_raw, -9.0))
    else:
        b2 = torch.full_like(b1, -9.0)
    best_other = torch.where(R == 0, b2[:, None, :], b1[:, None, :])
    margin = S.gather(2, jb_u).squeeze(-1) - best_other.gather(2, jb_u).squeeze(-1)

    ok_out = c_valid & has_h[:, None]
    return (
        torch.where(ok_out, top1w, z0),
        torch.where(ok_out, rrw, z0),
        torch.where(ok_out, bestrk, z0),
        torch.where(ok_out, margin, z0),
        torch.where(ok_out, soft05, z0),
    )


def _soft_comp_gpu(
    S_raw: Tensor,
    cm: Tensor,
    c_valid: Tensor,
    mask_k: Tensor,
    decay: float,
    tau: float,
    want_mutual: bool = False,
):
    B, M, K = S_raw.shape
    dev = S_raw.device
    z0 = torch.zeros((B, M), dtype=torch.float32, device=dev)
    if K == 0 or M == 0:
        return (z0, z0) if want_mutual else z0

    has_h = mask_k.any(dim=1)
    valid_ik = c_valid[:, :, None] & mask_k[:, None, :]
    S = torch.where(valid_ik, S_raw, torch.full_like(S_raw, -1e4))

    kf = torch.arange(K, device=dev, dtype=torch.float32)[None, :]
    w = (float(decay) ** kf) * mask_k.float()
    wsum = w.sum(dim=1, keepdim=True).clamp(min=1e-12)
    w3 = w[:, None, :]
    m_feed = cm.float().sum(dim=1, keepdim=True).clamp(min=1.0)

    b1 = S.max(dim=1, keepdim=True).values
    ex = torch.exp(((S - b1) / float(tau)).clamp(max=0.0)) * valid_ik.float()
    p = ex / ex.sum(dim=1, keepdim=True).clamp(min=1e-12)
    mass = ((w3 * p).sum(dim=2) / wsum) * m_feed

    ok_out = c_valid & has_h[:, None]
    mass = torch.where(ok_out, mass, z0)
    if not want_mutual:
        return mass

    has_any_c = c_valid.any(dim=1)
    nearest_h = S.argmax(dim=2)
    ib = S.argmax(dim=1)
    nh_of_ib = nearest_h.gather(1, ib)
    k_idx = torch.arange(K, device=dev)[None, :]
    is_mut = (nh_of_ib == k_idx) & mask_k & has_any_c[:, None]
    mut = torch.zeros((B, M), dtype=torch.float32, device=dev)
    mut.scatter_add_(1, ib, w * is_mut.float())
    mut = torch.where(ok_out, mut / wsum, z0)
    return mass, mut


@torch.no_grad()
def compute_ctx_comp_13(
    Cv: Tensor,
    Hv: Tensor,
    U: Tensor,
    cm: Tensor,
    hm: Tensor,
    c_ok: Tensor,
    h_ok: Tensor,
    et: Tensor,
) -> Tensor:
    """Compute exact 13 online competition & near-dup scalars ``[B, M, 13]`` FP32."""
    with fp32_autocast_disabled(Cv):
        c_valid = c_ok.bool() & cm
        h_valid = h_ok.bool() & hm
        B, M = cm.shape
        dev = cm.device

        Cv_f = Cv.float()
        Hv_f = Hv.float()
        U_f = U.float()
        c_norm = Cv_f.norm(dim=-1)
        h_norm = Hv_f.norm(dim=-1)
        u_norm = U_f.norm(dim=-1)
        uok = u_norm > 0.0

        Cn = (Cv_f / (c_norm + 1e-6)[..., None]) * c_valid.float()[..., None]
        Hn = (Hv_f / (h_norm + 1e-6)[..., None]) * h_valid.float()[..., None]
        Un = torch.where(uok[:, None], U_f / u_norm.clamp(min=1e-6)[:, None], torch.zeros_like(U_f))

        S_cc = torch.einsum("bmd,bjd->bmj", Cn, Cn)
        fm = Cn.sum(dim=1)
        fm_n = fm.norm(dim=-1, keepdim=True)
        fm = torch.where(fm_n > 0.0, fm / fm_n.clamp(min=1e-6), torch.zeros_like(fm))
        cos_fm = (Cn * fm[:, None, :]).sum(dim=-1)

        H32, m32 = _gather_first_k_valid_hist(Hn, h_valid, 32)
        S32 = (
            torch.einsum("bmd,bkd->bmk", Cn, H32)
            if H32.shape[1] > 0
            else torch.zeros((B, M, 0), dtype=torch.float32, device=dev)
        )

        cos_u = (Cn * Un[:, None, :]).sum(dim=-1)
        cu_score = torch.where(c_valid & uok[:, None], cos_u, torch.full_like(cos_u, -9.0))
        ctx_nd_top5u = _top5_other_mean_sim(cu_score, S_cc, c_valid)

        if H32.shape[1] > 0:
            has_h32 = m32.any(dim=1)
            mx_h32 = S32.masked_fill(~m32[:, None, :], -2.0).max(dim=2).values
            ch_score = torch.where(c_valid & has_h32[:, None], mx_h32, torch.full_like(mx_h32, -9.0))
            ctx_nd_top5h = _top5_other_mean_sim(ch_score, S_cc, c_valid)

            k10 = min(10, H32.shape[1])
            h10 = (H32[:, :k10] * m32[:, :k10].float()[..., None]).sum(dim=1)
            h10_n = h10.norm(dim=-1, keepdim=True)
            hok = h10_n.squeeze(-1) > 0.0
            h10_u = torch.where(hok[:, None], h10 / h10_n.clamp(min=1e-6), torch.zeros_like(h10))
            ctx_nd_hcent = torch.where(
                c_valid & hok[:, None], (Cn * h10_u[:, None, :]).sum(dim=-1) - cos_fm, torch.zeros_like(cos_fm)
            )
        else:
            ctx_nd_top5h = torch.zeros((B, M), dtype=torch.float32, device=dev)
            ctx_nd_hcent = torch.zeros((B, M), dtype=torch.float32, device=dev)

        hn_top1w, hn_rrw, hn_bestrk, hn_margin, hn_soft05 = _hard_comp_gpu(S32, cm, c_valid, m32, decay=0.85)

        h_valid_e1 = h_valid & (et == 1)
        H32_e1, m32_e1 = _gather_first_k_valid_hist(Hn, h_valid_e1, 32)
        S32_e1 = (
            torch.einsum("bmd,bkd->bmk", Cn, H32_e1)
            if H32_e1.shape[1] > 0
            else torch.zeros((B, M, 0), dtype=torch.float32, device=dev)
        )
        _, hn_e1_rrw, _, _, _ = _hard_comp_gpu(S32_e1, cm, c_valid, m32_e1, decay=0.85)
        hs_e1 = _soft_comp_gpu(S32_e1, cm, c_valid, m32_e1, decay=0.85, tau=0.05, want_mutual=False)

        hs_t10, hs_mutual = _soft_comp_gpu(S32, cm, c_valid, m32, decay=0.85, tau=0.10, want_mutual=True)

        H128, m128 = _gather_first_k_valid_hist(Hn, h_valid, 128)
        S128 = (
            torch.einsum("bmd,bkd->bmk", Cn, H128)
            if H128.shape[1] > 0
            else torch.zeros((B, M, 0), dtype=torch.float32, device=dev)
        )
        hs_k128 = _soft_comp_gpu(S128, cm, c_valid, m128, decay=0.95, tau=0.05, want_mutual=False)

        raw13 = torch.stack(
            [
                ctx_nd_top5u,
                ctx_nd_top5h,
                ctx_nd_hcent,
                hn_top1w,
                hn_rrw,
                hn_bestrk,
                hn_margin,
                hn_soft05,
                hn_e1_rrw,
                hs_t10,
                hs_mutual,
                hs_k128,
                hs_e1,
            ],
            dim=-1,
        )
        return torch.nan_to_num(raw13, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0) * cm.float()[..., None]


class CtxCompModule(nn.Module):
    """Online GPU competition & near-dup 13+13=26 scalars -> ``LayerNorm -> zero-init Linear``."""

    def __init__(self, d: int) -> None:
        super().__init__()
        self.d = int(d)
        self.norm = nn.LayerNorm(26)
        self.proj = nn.Linear(26, self.d)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        Cv: Tensor,
        Hv: Tensor,
        U: Tensor,
        cm: Tensor,
        hm: Tensor,
        c_ok: Tensor,
        h_ok: Tensor,
        et: Tensor,
    ) -> Tensor:
        with torch.no_grad():
            raw13 = compute_ctx_comp_13(Cv, Hv, U, cm, hm, c_ok, h_ok, et)
            cmf = cm.float()[..., None]
            n = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
            mu = (raw13 * cmf).sum(dim=1, keepdim=True) / n
            var = (((raw13 - mu) * cmf) ** 2).sum(dim=1, keepdim=True) / n
            z = ((raw13 - mu) / (var.sqrt() + 1e-4)).clamp(-6.0, 6.0) * cmf
            ctx26 = torch.cat([raw13 * cmf, z], dim=-1)
        return self.proj(self.norm(ctx26.to(self.norm.weight.dtype))) * cm[..., None].to(self.proj.weight.dtype)


# ======================================================================================
# 6. COMPOSABLE INPUT ENCODER (ZERO HOOKS!)
# ======================================================================================
class InputEncoder(nn.Module):
    """Unified, hook-free input encoder shared by all 7 backbones and custom plugins."""

    def __init__(
        self,
        config: ExperimentConfig,
        caus_stats: Optional[np.ndarray] = None,
        caus_schema: Optional[Any] = None,
        extra_dims: Optional[Mapping[str, int]] = None,
    ) -> None:
        super().__init__()
        self.config = config
        mcfg = config.model
        self.arch = mcfg.arch
        self.d = int(mcfg.d)
        self.simx = bool(mcfg.simx)
        self.feat2 = bool(mcfg.feat2)
        self.ta = bool(mcfg.ta)
        self.ta2 = int(mcfg.ta2)
        self.ta2k = int(mcfg.ta2k) if self.ta2 > 0 else 0
        self.ta2nl = bool(mcfg.ta2nl)
        self.ta2f = bool(mcfg.ta2f) and self.ta2 > 0
        self.use_norm = bool(mcfg.norm)
        self.rtok = int(mcfg.rtok)
        self.auxp = bool(mcfg.auxp)
        self.rep = int(mcfg.rep)
        self.cgeo_ver = int(mcfg.cgeo)
        self.trace_mode = int(mcfg.trace)
        arch_cls = ARCHITECTURES.get(self.arch) if ARCHITECTURES.contains(self.arch) else None
        cbk = mcfg.custom_backbone_kwargs
        self.use_xray = bool(
            cbk.get(
                "use_xray",
                getattr(arch_cls, "use_xray", self.arch in ("diff", "slotsub", "uf1", "uf2_pf")),
            )
        )
        self.use_f_sent = bool(
            cbk.get(
                "use_f_sent",
                getattr(arch_cls, "use_f_sent", self.arch == "uf2_pf"),
            )
        )
        self.use_h_norm = self.use_norm or self.use_xray
        use_rms = bool(
            cbk.get(
                "use_rms",
                getattr(arch_cls, "use_rms", self.arch in ("uf1", "uf2_pf")),
            )
        )

        self.item_proj = ProjMiss(128, self.d)
        self.user_proj = nn.Linear(128, self.d)
        self.cat_emb = nn.Embedding(64, self.d)
        self.et_emb = nn.Embedding(16, self.d)
        self.es_emb = nn.Embedding(32, self.d)
        self.hpos_emb = nn.Embedding(257, self.d)

        n_num = 5 + N_SIM + (N_SIMX if self.simx else 0) + (N_F2 if self.feat2 else 0)
        self.num = nn.Sequential(nn.Linear(n_num, 2 * self.d), nn.GELU(), nn.Linear(2 * self.d, self.d))
        self.fbins = nn.Parameter(torch.linspace(0.0, 1.0, 32), requires_grad=False)
        self.f_emb = nn.Linear(5 * 32, self.d)

        ctx_in = (4 if self.use_norm else 3) + (1 if self.rtok in (1, 2) else 0)
        self.ctx = nn.Sequential(nn.Linear(ctx_in, self.d), nn.GELU(), nn.Linear(self.d, self.d))

        if self.rtok == 2:
            self.r_emb = nn.Embedding(2, self.d)
            nn.init.zeros_(self.r_emb.weight)
        else:
            self.r_emb = None
        if self.rtok == 3:
            self.r_u = nn.Embedding(2, self.d)
            self.r_c = nn.Embedding(2, self.d)
            nn.init.zeros_(self.r_u.weight)
            nn.init.zeros_(self.r_c.weight)
        else:
            self.r_u = None
            self.r_c = None

        if self.use_h_norm:
            self.h_norm_proj = nn.Linear(1, self.d)
            nn.init.zeros_(self.h_norm_proj.weight)
            nn.init.zeros_(self.h_norm_proj.bias)
        else:
            self.h_norm_proj = None

        if self.feat2:
            self.fstats = FeedStats()
        else:
            self.fstats = None

        if self.use_xray:
            self.xray_norm = nn.LayerNorm(5)
            self.xray_proj = nn.Linear(5, self.d)
            nn.init.zeros_(self.xray_proj.weight)
            nn.init.zeros_(self.xray_proj.bias)
        else:
            self.xray_norm = None
            self.xray_proj = None

        if self.use_f_sent:
            self.f_sent_norm = nn.LayerNorm(17)
            self.f_sent_proj = nn.Linear(17, self.d)
            nn.init.zeros_(self.f_sent_proj.weight)
            nn.init.zeros_(self.f_sent_proj.bias)
        else:
            self.f_sent_norm = None
            self.f_sent_proj = None

        self.rep_dedup = HistoryRepDedup(self.d, rep=self.rep)

        ta_dv = max(32, self.d // 8)
        if self.ta:
            self.tattn = TargetAttn(self.d, nh=8, dv=ta_dv, tav=True, rep_attn=self.rep)
        else:
            self.tattn = None

        if self.ta2 > 0:
            self.mA = nn.Linear(128, self.ta2, bias=False)
            nn.init.orthogonal_(self.mA.weight)
            self.mB = nn.Linear(self.ta2, 128, bias=False)
            nn.init.zeros_(self.mB.weight)
            self.tattn2 = TargetAttn(self.d, nh=8, dv=ta_dv, tav=True, rep_attn=self.rep, zero_init_out=True)
            if self.ta2f:
                self.num2 = nn.Sequential(nn.Linear(N_LM, 2 * self.d), nn.GELU(), nn.Linear(2 * self.d, self.d))
                nn.init.zeros_(self.num2[2].weight)
                nn.init.zeros_(self.num2[2].bias)
            else:
                self.num2 = None
            if self.ta2k > 1:
                self.mAx = nn.ModuleList([nn.Linear(128, self.ta2, bias=False) for _ in range(self.ta2k - 1)])
                self.mBx = nn.ModuleList([nn.Linear(self.ta2, 128, bias=False) for _ in range(self.ta2k - 1)])
                self.tattn2x = nn.ModuleList(
                    [
                        TargetAttn(self.d, nh=8, dv=ta_dv, tav=True, rep_attn=self.rep, zero_init_out=True)
                        for _ in range(self.ta2k - 1)
                    ]
                )
                for a_lin, b_lin in zip(self.mAx, self.mBx):
                    nn.init.orthogonal_(a_lin.weight)
                    nn.init.zeros_(b_lin.weight)
            else:
                self.mAx = None
                self.mBx = None
                self.tattn2x = None
        else:
            self.mA = None
            self.mB = None
            self.tattn2 = None
            self.num2 = None
            self.mAx = None
            self.mBx = None
            self.tattn2x = None

        if self.trace_mode > 0:
            self.trace = MatchTrace(
                self.d,
                c=48 if self.d >= 320 else 32,
                with_rep=(self.trace_mode >= 2 and self.rep >= 1),
            )
        else:
            self.trace = None

        if self.cgeo_ver > 0:
            cg_dv = 24 if self.d >= 320 else 16
            cg_r = 128 if self.d >= 320 else 64
            self.cgeo = CleanCandGeo(self.d, nh=8, dv=cg_dv, r=cg_r, version=self.cgeo_ver, d_uc=cg_r)
        else:
            self.cgeo = None

        # Causal tabular encoder
        if config.causal.enabled:
            schema_dim = _extract_schema_field(caus_schema, "caus_dim", None)
            if schema_dim is not None:
                c_dim = int(schema_dim)
            elif caus_stats is not None:
                c_dim = int(np.asarray(caus_stats).shape[1])
            else:
                c_dim = int(config.effective_caus_dim)
            self.caus_dim = c_dim
            self.caus_enc = CausalTabularEncoder(
                caus_dim=c_dim,
                d=self.d,
                cfg=config.causal,
                caus_stats=caus_stats,
                caus_schema=caus_schema,
                fp32_head=config.train.fp32_head,
                c_hw_ln=bool(mcfg.custom_backbone_kwargs.get("c_hw_ln", False)),
            )
        else:
            self.caus_dim = 0
            self.caus_enc = None

        # Multi-manifold behavioral encoder
        self.beh_enc = BehavioralEncoder(
            d=self.d,
            manifolds=config.beh_manifolds,
            rep_attn=self.rep,
            beh_impute=mcfg.beh_impute,
        )

        # Extra feature blocks
        self.extra_enc = ExtraFeatureEncoder(
            d=self.d,
            configs=config.extra_features,
            extra_dims=extra_dims,
            drop=mcfg.drop,
        )

        # Online competition & near-dup scalars
        self.ctx_comp = CtxCompModule(self.d) if mcfg.ctx_comp else None

        # Pointwise auxp head before candidate self-attention
        if self.auxp:
            self.auxp_head = nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, 2))
            self.auxp_in = nn.Linear(2, self.d)
            nn.init.zeros_(self.auxp_in.weight)
            nn.init.zeros_(self.auxp_in.bias)
        else:
            self.auxp_head = None
            self.auxp_in = None

        self.norm_c: nn.Module = RMSNorm(self.d) if use_rms else nn.LayerNorm(self.d)
        self.norm_h: nn.Module = RMSNorm(self.d) if use_rms else nn.LayerNorm(self.d)
        self.norm_u: nn.Module = RMSNorm(self.d) if use_rms else nn.LayerNorm(self.d)

        # TabR-16 post-norm_c residual retrieval
        self.tabr16 = TabR16Module(self.d, n_slots=mcfg.tabr_k, dropout=mcfg.drop) if mcfg.tabr16 else None

        # Plugin input modules registered via INPUT_MODULES
        self.caus_schema = caus_schema
        self.plugin_modules = nn.ModuleDict()
        for mod_name in mcfg.extra_input_modules:
            kw = dict(mcfg.extra_input_kwargs.get(mod_name, {}))
            factory = INPUT_MODULES.get(mod_name)
            try:
                sig = inspect.signature(factory.__init__ if isinstance(factory, type) else factory)
                params = sig.parameters
                accepts_schema = ("caus_schema" in params) or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                accepts_schema = False
            if accepts_schema and "caus_schema" not in kw:
                kw["caus_schema"] = caus_schema
            self.plugin_modules[mod_name] = INPUT_MODULES.create(mod_name, d=self.d, config=config, **kw)

    def _ta2_nl(self, z: Tensor) -> Tensor:
        return F.gelu(z) if self.ta2nl else z

    def forward(self, batch: Mapping[str, Any]) -> EncodedFeed:
        # Optional pre-encoding plugin hook (e.g. Horizon Censoring masking future ca cols
        # before CausalTabularEncoder encodes them). Never mutates caller's batch in-place.
        if any(callable(getattr(mod, "pre_encode", None)) for mod in self.plugin_modules.values()):
            batch = dict(batch)
            for mod in self.plugin_modules.values():
                pre_fn = getattr(mod, "pre_encode", None)
                if callable(pre_fn):
                    out_b = pre_fn(batch, self.caus_schema)
                    if out_b is not None:
                        batch = out_b
        cm = batch["cm"].bool()
        hm = batch["hm"].bool()
        c_ok = batch["c_ok"].bool() & cm
        h_ok = batch["h_ok"].bool() & hm
        B, M = cm.shape
        H = hm.shape[1]
        dev = cm.device

        # Mask padded candidate and history tensors right at entry so padded inputs never leak values or grads.
        cm3 = cm[..., None]
        hm3 = hm[..., None]
        Cv = batch["C"] * cm3.to(batch["C"].dtype)
        Hv = batch["H"] * hm3.to(batch["H"].dtype)
        U = batch["U"]
        f = batch["f"] * cm3.to(batch["f"].dtype)
        cc = (batch["cc"].long() * cm.long()).clamp(0, 63)
        hc = (batch["hc"].long() * hm.long()).clamp(0, 63)
        et = (batch["et"].long() * hm.long()).clamp(0, 15)
        es = (batch["es"].long() * hm.long()).clamp(0, 31)
        rf = batch["rf"].bool() if "rf" in batch else torch.zeros((B,), dtype=torch.bool, device=dev)
        hour = batch["hour"].float() if "hour" in batch else torch.zeros((B,), dtype=torch.float32, device=dev)
        hi = batch.get("hi")

        cn = Cv.float().norm(dim=-1)
        hn = Hv.float().norm(dim=-1)
        Cn = (Cv.float() / cn.clamp(min=1e-6)[..., None]).to(Cv.dtype) * cm3.to(Cv.dtype)
        Hn = (Hv.float() / hn.clamp(min=1e-6)[..., None]).to(Hv.dtype) * hm3.to(Hv.dtype)
        Un = F.normalize(U.float(), dim=-1).to(U.dtype)

        h_rep, log_rep, h_first, h_rep_emb = self.rep_dedup(hm, hi=hi)

        with torch.no_grad():
            sf, sim_ch = sim_features(Cn, Hn, c_ok, h_ok, cc, hc, et, U, cn)
            nums_parts: List[Tensor] = [f.float(), sf]
            sx: Optional[Tensor] = None
            if self.simx:
                sx = sim_extra(sim_ch, h_ok, es)
                nums_parts.append(sx)
            if self.fstats is not None:
                last3 = sx[..., 1] if sx is not None else sf[..., 4]
                ff_s = f.float()
                X_fs = torch.stack(
                    [
                        ff_s[..., 0],
                        ff_s[..., 1],
                        ff_s[..., 2],
                        ff_s[..., 3],
                        ff_s[..., 4],
                        torch.log1p(ff_s[..., 4].clamp(min=0.0) / (ff_s[..., 3].clamp(min=0.0) + 0.02)) / 4.0,
                        ff_s[..., 0] * ff_s[..., 2],
                        sf[..., 0],
                        sf[..., 2],
                        sf[..., 23],
                        sf[..., 6],
                        last3,
                    ],
                    dim=-1,
                )
                nums_parts.append(self.fstats(X_fs, cm, cc))

            nums_cat = torch.cat(nums_parts, dim=-1) * cm.float()[..., None]
            same_ch = (cc[:, :, None] == hc[:, None, :]) & h_ok[:, None, :]
            same_ch_f = same_ch.float() * h_ok[:, None, :].float()

            cmf = cm.float()[..., None]
            Cf_ok = Cn.float() * c_ok.float()[..., None]
            ff = f.float()
            ok_cc = cm[:, :, None] & cm[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=dev)[None]
            sim_cc_raw = Cf_ok @ Cf_ok.transpose(1, 2)
            sim_cc = sim_cc_raw * ok_cc.float()
            same_cat_cc = (cc[:, :, None] == cc[:, None, :]) & ok_cc
            same_cc_f = same_cat_cc.float()
            neg_df1 = -((ff[:, :, None, :] - ff[:, None, :, :]).abs().mean(dim=-1)) * ok_cc.float()
            has_nb = ok_cc.any(dim=2).float()[..., None]
            has_nb_2d = has_nb.squeeze(-1)
            w_cc = torch.softmax((sim_cc_raw * 12.0).masked_fill(~ok_cc, -1e4), dim=2) * ok_cc.float()

            if H > 0:
                sim_m = sim_ch.float().masked_fill(~h_ok[:, None, :], -2.0)
                hmx0, argmx = sim_m.max(dim=2)
                valid_hm = c_ok & (hmx0 > -1.5)
                hmx0 = torch.where(valid_hm, hmx0, torch.full_like(hmx0, -1.0))
                h_match_norm = torch.where(valid_hm, hn.float().gather(1, argmx) / 300.0, torch.zeros_like(hmx0))
                n_hok = h_ok.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                h_mean_vec = (Hn.float() * h_ok.float()[..., None]).sum(dim=1) / n_hok
                user_focus = h_mean_vec.norm(dim=-1, keepdim=True).expand(B, M) * h_ok.any(dim=1, keepdim=True).float()
                h_ar = torch.arange(H, device=dev, dtype=torch.float32)
                hh_dist: Optional[Tensor] = torch.log1p((h_ar[:, None] - h_ar[None, :]).abs())
            else:
                hmx0 = torch.full((B, M), -1.0, device=dev, dtype=torch.float32)
                h_match_norm = torch.zeros((B, M), device=dev, dtype=torch.float32)
                user_focus = torch.zeros((B, M), device=dev, dtype=torch.float32)
                hh_dist = None

            xray5: Optional[Tensor] = None
            if self.use_xray:
                cn_s = (cn.float() / 300.0) * c_ok.float()
                cidx = cc[..., None]
                ccnt = torch.zeros((B, 64, 1), dtype=torch.float32, device=dev).scatter_add(1, cidx, cmf)
                cn_csum = torch.zeros((B, 64, 1), dtype=torch.float32, device=dev).scatter_add(
                    1, cidx, cn_s[..., None] * cmf
                )
                cn_cmean = (cn_csum.gather(1, cidx) / ccnt.gather(1, cidx).clamp(min=1.0)).squeeze(-1)
                cn_d_cat = (cn_s - cn_cmean) * cm.float()
                cn_d_nb = (cn_s - torch.einsum("bmj,bj->bm", w_cc, cn_s)) * has_nb_2d
                xray5 = torch.stack([cn_d_cat, cn_d_nb, h_match_norm, user_focus, user_focus * hmx0], dim=-1) * cmf

            f_sent17: Optional[Tensor] = None
            same_f2_f: Optional[Tensor] = None
            same_f1_f: Optional[Tensor] = None
            sim_u_f = torch.einsum("bmd,bd->bm", Cf_ok, Un.float()) * cm.float()
            if self.use_f_sent:
                has_f = ff.abs().sum(dim=-1) > 1e-6
                f1v, f2v, f3v, f5v = ff[..., 0], ff[..., 1], ff[..., 2], ff[..., 4]
                same_f2_f = (
                    same_cat_cc
                    & ((f2v[:, :, None] - f2v[:, None, :]).abs() < 1e-4)
                    & (f2v[:, :, None] > 0.005)
                    & has_f[:, :, None]
                ).float()
                same_f1_f = (
                    same_cat_cc
                    & ((f1v[:, :, None] - f1v[:, None, :]).abs() < 1e-4)
                    & (f1v[:, :, None] > 0.025)
                    & has_f[:, :, None]
                ).float()
                hf_f = (has_f & cm).float()
                f1_min = (f1v < 0.025).float() * hf_f
                f2_zero = (f2v < 0.005).float() * hf_f
                f2_max = (f2v > 0.976).float() * hf_f
                f3_min = (f3v < 0.024).float() * hf_f
                f5_zero = (f5v < 0.005).float() * hf_f
                f5_min = ((f5v >= 0.005) & (f5v < 0.024)).float() * hf_f
                f5_max = (f5v > 0.975).float() * hf_f

                n_hf = hf_f.sum(dim=1, keepdim=True).clamp(min=1.0)[..., None]
                f_1345 = torch.stack([ff[..., 0], ff[..., 2], ff[..., 3], ff[..., 4]], dim=-1)
                f_mu = (f_1345 * hf_f[..., None]).sum(dim=1, keepdim=True) / n_hf
                f_sd = (((f_1345 - f_mu) ** 2 * hf_f[..., None]).sum(dim=1, keepdim=True) / n_hf).sqrt()
                f_feed_z = ((f_1345 - f_mu) / (f_sd + 0.02)).clamp(-5.0, 5.0) * hf_f[..., None]

                f_1245 = torch.stack([ff[..., 0], ff[..., 1], ff[..., 3], ff[..., 4]], dim=-1)
                cidx_f = cc[..., None]
                cidx_4 = cidx_f.expand(B, M, 4)
                ccnt_f = torch.zeros((B, 64, 1), dtype=torch.float32, device=dev).scatter_add(1, cidx_f, hf_f[..., None])
                csum_4 = torch.zeros((B, 64, 4), dtype=torch.float32, device=dev).scatter_add(
                    1, cidx_4, f_1245 * hf_f[..., None]
                )
                csq_4 = torch.zeros((B, 64, 4), dtype=torch.float32, device=dev).scatter_add(
                    1, cidx_4, (f_1245 ** 2) * hf_f[..., None]
                )
                cc_n = ccnt_f.gather(1, cidx_f).clamp(min=1.0)
                c_mu4 = csum_4.gather(1, cidx_4) / cc_n
                c_sd4 = (csq_4.gather(1, cidx_4) / cc_n - c_mu4 ** 2).clamp(min=0.0).sqrt()
                f_cat_z = ((f_1245 - c_mu4) / (c_sd4 + 0.02)).clamp(-5.0, 5.0) * ((cc_n > 1.5).float() * hf_f[..., None])
                f_sent17 = torch.cat(
                    [
                        torch.stack(
                            [f1_min, f2_zero, f2_max, f3_min, f5_zero, f5_min, f5_max, (f1v - f3v) * hf_f, f1_min * f3v],
                            dim=-1,
                        ),
                        f_feed_z,
                        f_cat_z,
                    ],
                    dim=-1,
                )

        # Base candidate embeddings
        fb = torch.exp(-((f.float()[..., None] - self.fbins.float()) * 16.0) ** 2).flatten(-2)
        xnum = self.num(nums_cat.to(self.num[0].weight.dtype)) * cm3.to(self.num[0].weight.dtype)
        x = (
            self.item_proj(Cn.to(self.item_proj.weight.dtype))
            + self.cat_emb(cc)
            + xnum
            + self.f_emb(fb.to(self.f_emb.weight.dtype))
        )

        if self.xray_proj is not None and self.xray_norm is not None and xray5 is not None:
            x = x + self.xray_proj(self.xray_norm(xray5.to(self.xray_norm.weight.dtype))).to(x.dtype)
        if self.f_sent_proj is not None and self.f_sent_norm is not None and f_sent17 is not None:
            x = x + self.f_sent_proj(self.f_sent_norm(f_sent17.to(self.f_sent_norm.weight.dtype))).to(x.dtype)

        if self.tattn is not None:
            x = x + self.tattn(sim_ch, Cn, Hn, h_ok, et, es, same_ch, h_rep=h_rep, log_rep=log_rep).to(x.dtype)

        # Learned ta2 metric(s)
        sim2_ch = sim_ch
        sim2_cc = sim_cc
        if self.mA is not None and self.mB is not None and self.tattn2 is not None:
            with fp32_autocast_disabled(Cn):
                Cf2 = Cn.float()
                Hf2 = Hn.float()
                Cf2 = Cf2 + 0.1 * F.linear(self._ta2_nl(F.linear(Cf2, self.mA.weight.float())), self.mB.weight.float())
                Hf2 = Hf2 + 0.1 * F.linear(self._ta2_nl(F.linear(Hf2, self.mA.weight.float())), self.mB.weight.float())
                Cf2 = Cf2 * torch.rsqrt((Cf2 * Cf2).sum(dim=-1, keepdim=True) + 1e-8)
                Hf2 = Hf2 * torch.rsqrt((Hf2 * Hf2).sum(dim=-1, keepdim=True) + 1e-8)
                Cf2_ok = Cf2 * c_ok.float()[..., None]
                if H > 0:
                    sim2_ch = torch.einsum("bmd,bhd->bmh", Cf2, Hf2)
                else:
                    sim2_ch = torch.zeros((B, M, 0), dtype=torch.float32, device=dev)
                sim2_cc = torch.einsum("bmd,bjd->bmj", Cf2_ok, Cf2_ok) * ok_cc.float()
                if self.num2 is not None:
                    Uf2 = Un.float()
                    Uf2 = Uf2 + 0.1 * F.linear(
                        self._ta2_nl(F.linear(Uf2, self.mA.weight.float())), self.mB.weight.float()
                    )
                    Uf2 = Uf2 * torch.rsqrt((Uf2 * Uf2).sum(dim=-1, keepdim=True) + 1e-8)
                    x = x + self.num2(sim_feats_lm(sim2_ch, Cf2, Uf2, h_ok, et, es).to(self.num2[0].weight.dtype)).to(
                        x.dtype
                    )
            x = x + self.tattn2(sim2_ch, Cn, Hn, h_ok, et, es, same_ch, h_rep=h_rep, log_rep=log_rep).to(x.dtype)
            if self.mAx is not None and self.mBx is not None and self.tattn2x is not None:
                for a_lin, b_lin, ta_k in zip(self.mAx, self.mBx, self.tattn2x):
                    with fp32_autocast_disabled(Cn):
                        Cfk = Cn.float()
                        Hfk = Hn.float()
                        Cfk = Cfk + 0.1 * F.linear(
                            self._ta2_nl(F.linear(Cfk, a_lin.weight.float())), b_lin.weight.float()
                        )
                        Hfk = Hfk + 0.1 * F.linear(
                            self._ta2_nl(F.linear(Hfk, a_lin.weight.float())), b_lin.weight.float()
                        )
                        Cfk = Cfk * torch.rsqrt((Cfk * Cfk).sum(dim=-1, keepdim=True) + 1e-8)
                        Hfk = Hfk * torch.rsqrt((Hfk * Hfk).sum(dim=-1, keepdim=True) + 1e-8)
                        simk = (
                            torch.einsum("bmd,bhd->bmh", Cfk, Hfk)
                            if H > 0
                            else torch.zeros((B, M, 0), dtype=torch.float32, device=dev)
                        )
                    x = x + ta_k(simk, Cn, Hn, h_ok, et, es, same_ch, h_rep=h_rep, log_rep=log_rep).to(x.dtype)

        if self.trace is not None:
            x = x + self.trace(sim2_ch, Cn, Hn, h_ok, et, es, same_ch, log_rep=log_rep).to(x.dtype)
        if self.cgeo is not None:
            x = x + self.cgeo(Cn, sim2_ch, h_ok, cm, cc, f, c_ok, U).to(x.dtype)

        # Multi-manifold behavioral encoder (+ optional BehImpute)
        extra_losses: Dict[str, Tensor] = {}
        dx_beh, beh_ch_bias, beh_cc_bias, beh_ctx, imp_loss = self.beh_enc(
            batch=batch,
            Cn=Cn,
            Hn=Hn,
            c_ok=c_ok,
            h_ok=h_ok,
            cm=cm,
            hm=hm,
            cc=cc,
            hc=hc,
            f=f,
            et=et,
            es=es,
            same_ch=same_ch,
            same_cc=same_cat_cc,
            ok_cc=ok_cc,
            h_rep=h_rep,
            log_rep=log_rep,
        )
        x = x + dx_beh.to(x.dtype)
        if imp_loss is not None:
            extra_losses["beh_impute"] = imp_loss

        # Causal tabular encoder (with optional pre-causal transform_causal hook on INPUT_MODULES)
        c_side: Optional[Tensor] = None
        pre_mod_ctxs: Dict[str, Any] = {}
        if self.caus_enc is not None and "ca" in batch and batch["ca"] is not None:
            ca_in = batch["ca"]
            for mod_name, mod in self.plugin_modules.items():
                tc_fn = getattr(mod, "transform_causal", None)
                if callable(tc_fn):
                    ca_in, pre_ctx = tc_fn(ca_in, batch)
                    pre_mod_ctxs[f"pre_{mod_name}"] = pre_ctx
            dx_c, c_side = self.caus_enc(ca_in, cm, rf=rf)
            x = x + dx_c.to(x.dtype)

        # Extra feature blocks
        if len(self.extra_enc.branches) > 0:
            dx_ex = self.extra_enc(batch.get("extra_feats"), cm)
            x = x + dx_ex.to(x.dtype)

        # Online GPU competition & near-dup scalars
        if self.ctx_comp is not None:
            x = x + self.ctx_comp(Cv, Hv, U, cm, hm, c_ok, h_ok, et).to(x.dtype)

        # Feed-type token embeddings (rtok=2/3)
        if self.r_emb is not None:
            x = x + self.r_emb(rf.long())[:, None, :]
        if self.r_c is not None:
            x = x + self.r_c(rf.long())[:, None, :]

        # Pointwise auxp before candidate self-attention
        auxp_raw: Optional[Tensor] = None
        auxp_det: Optional[Tensor] = None
        if self.auxp_head is not None and self.auxp_in is not None:
            auxp_raw = self.auxp_head(x * cm3.to(x.dtype))
            apd = auxp_raw.detach().float()
            apd = (apd - (apd * cmf).sum(dim=1, keepdim=True) / cmf.sum(dim=1, keepdim=True).clamp(min=1.0)) * cmf
            auxp_det = apd
            x = x + self.auxp_in(apd.to(self.auxp_in.weight.dtype)).to(x.dtype)

        x = self.norm_c(x) * cm3.to(x.dtype)

        # Native post-norm_c TabR-16 history retrieval
        if self.tabr16 is not None:
            x = x + self.tabr16(Cn, Hn, c_ok, h_ok, et, es, cm, cosine=sim_ch).to(x.dtype)
            x = x * cm3.to(x.dtype)

        # History & user tokens
        hpos = torch.arange(H, device=dev)[None, :].expand(B, H).clamp(max=256)
        xh_raw = self.item_proj(Hn.to(self.item_proj.weight.dtype)) + self.cat_emb(hc) + self.et_emb(et) + self.es_emb(es) + self.hpos_emb(hpos)
        if h_rep_emb is not None:
            xh_raw = xh_raw + h_rep_emb.to(xh_raw.dtype)
        if self.h_norm_proj is not None:
            hn_feat = (torch.log1p(hn.float()) / 6.0)[..., None] * h_ok.float()[..., None]
            xh_raw = xh_raw + self.h_norm_proj(hn_feat.to(self.h_norm_proj.weight.dtype)).to(xh_raw.dtype)
        xh = self.norm_h(xh_raw) * hm3.to(xh_raw.dtype)

        ctx_list = [
            torch.log1p(cm.sum(dim=1).float()) / 5.7,
            torch.log1p(hm.sum(dim=1).float()) / 5.5,
            hour / 24.0,
        ]
        if self.use_norm:
            ctx_list.append(torch.log1p(U.float().norm(dim=-1)) / 6.0)
        if self.rtok in (1, 2):
            ctx_list.append(rf.float())
        u_base = self.user_proj(Un.to(self.user_proj.weight.dtype)) + self.ctx(
            torch.stack(ctx_list, dim=-1).to(self.ctx[0].weight.dtype)
        )
        if self.r_u is not None:
            u_base = u_base + self.r_u(rf.long())
        xu = self.norm_u(u_base)

        mem = torch.cat([xu[:, None, :], xh], dim=1)
        mpad = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=dev), ~hm], dim=1)
        mem = mem * (~mpad)[..., None].to(mem.dtype)
        cpad = ~cm

        # Evoformer 13-channel signed pairwise edges for uf2_pf
        e_cc_13: Optional[Tensor] = None
        if self.use_f_sent and same_f2_f is not None and same_f1_f is not None:
            with torch.no_grad():
                per_m = beh_ctx["beh_per_manifold"]
                beh_rec_s = per_m[0]["u_rec6"] if per_m else torch.zeros((B, M), device=dev, dtype=torch.float32)
                beh_cc_e = per_m[0]["sim_cc"] if per_m else torch.zeros_like(sim_cc)
                s_pair = torch.cat([ff, sim_u_f[..., None], hmx0[..., None], beh_rec_s[..., None]], dim=-1) * cmf
                e_cc_13 = (
                    torch.cat(
                        [
                            s_pair[:, :, None, :] - s_pair[:, None, :, :],
                            same_cc_f[..., None],
                            same_f2_f[..., None],
                            same_f1_f[..., None],
                            sim_cc[..., None],
                            beh_cc_e[..., None],
                        ],
                        dim=-1,
                    )
                    * ok_cc.float()[..., None]
                )

        # Cold-native PairFormer-2D v2 edge channels
        h_is_pre_raw = batch.get("h_is_pre")
        if H > 0 and h_is_pre_raw is not None and h_is_pre_raw.ndim == 2 and h_is_pre_raw.shape[1] >= H:
            h_is_pre_f = (h_is_pre_raw[:, :H].to(device=dev).bool() & hm).float()
        else:
            h_is_pre_f = torch.zeros((B, H), dtype=torch.float32, device=dev)

        enc_ctx: Dict[str, Any] = {
            "cm": cm,
            "hm": hm,
            "c_ok": c_ok,
            "h_ok": h_ok,
            "cc": cc,
            "hc": hc,
            "et": et,
            "es": es,
            "Cn": Cn,
            "Hn": Hn,
            "Un": Un,
            "f": f,
            "nums": nums_cat,
            "sim_ch": sim_ch,
            "sim2_ch": sim2_ch,
            "sim_cc": sim_cc,
            "sim2_cc": sim2_cc,
            "same_ch_f": same_ch_f,
            "same_cc_f": same_cc_f,
            "neg_df1": neg_df1,
            "ok_cc": ok_cc,
            "has_nb": has_nb,
            "w_cc": w_cc,
            "h_rep": h_rep,
            "log_rep": log_rep,
            "h_first": h_first,
            "hh_dist": hh_dist,
            "xu": xu,
            "xh": xh,
            "xh_raw": xh_raw,
            "u_base": u_base,
            "same_f2_f": same_f2_f,
            "same_f1_f": same_f1_f,
            "e_cc_13": e_cc_13,
            "h_is_pre_f": h_is_pre_f,
            "beh_per_manifold": beh_ctx["beh_per_manifold"],
            "imp_sim_ch": beh_ctx["imp_sim_ch"],
            "imp_sim_cc": beh_ctx["imp_sim_cc"],
        }

        if pre_mod_ctxs:
            enc_ctx.update(pre_mod_ctxs)

        # Plugin input modules registered via INPUT_MODULES
        for mod_name, mod in self.plugin_modules.items():
            res = mod(x, batch, enc_ctx)
            if isinstance(res, tuple) and len(res) == 2:
                dx_p, p_loss = res
                if p_loss is not None:
                    if isinstance(p_loss, Mapping):
                        for lk, lv in p_loss.items():
                            extra_losses[f"input_{mod_name}_{lk}"] = lv
                    else:
                        extra_losses[f"input_{mod_name}"] = p_loss
            else:
                dx_p = res
            if dx_p is not None:
                x = (x + dx_p.to(x.dtype)) * cm3.to(x.dtype)

        return EncodedFeed(
            x=x,
            mem=mem,
            cpad=cpad,
            mpad=mpad,
            sim_ch=sim_ch,
            beh_ch_bias=beh_ch_bias,
            beh_cc_bias=beh_cc_bias,
            c_side=c_side,
            xnum=xnum,
            extra_losses=extra_losses,
            auxp_det=auxp_det,
            auxp_raw=auxp_raw,
            ctx=enc_ctx,
        )


__all__ = [
    "EncodedFeed",
    "CausalTabularEncoder",
    "compute_beh_scalars",
    "BehMetricDistiller",
    "ColdImputeGate",
    "BridgeTempParams",
    "BehImputeModule",
    "BehavioralEncoder",
    "compute_extra_feat_4k",
    "ExtraFeatureBranch",
    "ExtraFeatureEncoder",
    "TabR16Module",
    "compute_ctx_comp_13",
    "CtxCompModule",
    "InputEncoder",
]
