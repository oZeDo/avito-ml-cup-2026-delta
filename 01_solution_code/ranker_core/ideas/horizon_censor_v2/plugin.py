"""Idea plugin: horizon_censor_v2 (I-02v2 — Exact Horizon-Conditioned Censoring + Survival Residual).

Upgrades over ``horizon_censor_v1`` derived directly from real ``val_G`` vs ``val_P`` and
``test`` forensic diffs on ``f5r.npy`` + ``f5v2.npy`` and the ```` CPU survival audit:
  1. **Exact uncensored long-horizon keep (`p_long_keep=0.35`, `h_samp = h_true`):**
     Fixes the v1 bug where ``h_long = Uniform(96, 192)`` still triggered ``h_samp < h_true``
     and wiped ``f5v2_comb_sgn_nofut`` / ``f5v2_comb_pd_nofut`` on ~86% of train feeds (100% of
     ``H_true=192h`` feeds), starving ``val_G`` and ``G_short_dom <= 24h``. Now 35% of train feeds
     remain bit-exact uncensored with full ``f5v2_comb_*_nofut`` intact.
  2. **Zero missingness side-channel on `f5_nlater` and `f5l_dt`:**
     Real ``val_P`` and ``test`` have ``cov(f5_nlater) = 1.000`` (``0.0`` when ``nofut``, never
     ``NaN``) and finite ``f5l_dt`` whenever ``f5n_dt <= H_eff``.
       - Case 1 (``f5n_dt > H_eff``): sets the 15 genuinely-NaN future columns to ``NaN`` and
         sets ``f5_nlater = 0.0`` (finite, matching real ``nofut`` semantics).
       - Case 2 (``f5n_dt <= H_eff < f5l_dt``): sets ``f5l_d/f5max_d/f5min_d = f5n_d``,
         ``f5l_dt = f5n_dt`` (finite, <= ``H_eff``), ``f5_nlater = 1.0`` (finite), ``f5n2_d = NaN``.
  3. **Physics-consistent `fa_6h / fa_24h / fa_48h / fa_total` censoring:**
     On synthetically censored feeds (``H_eff < H_true``), piecewise-linearly caps feed-level
     future-activity counters ``fa_6h, fa_24h, fa_48h, fa_total`` to ``H_eff`` so ``fa_total``
     never leaks ``H_true = 192h`` while ``log_h`` reports short ``H_eff``. Untouched on
     ``p_long_keep`` and in ``eval()``.
  4. **Zero `p4live/v3kn` dropout (`pool_drop_short_p=0.0` default)** and **4 new bounded
     horizon-normalized survival features (`N_FEAT=22`)** in the zero-init SiLU-gated residual:
       - ``silence_frac_H = has_f5n * clamp((H_eff - f5l_dt) / max(H_eff, 1.0), 0, 1)``
       - ``lead_frac_H    = has_f5n * clamp(f5n_dt / max(H_eff, 1.0), 0, 1)``
       - ``fut_rate_H     = log1p(f5_nlater) / log1p(max(H_eff, 1.0))``
       - ``silence_x_f5now = silence_frac_H * f5_now``
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ranker_core.core.registry import INPUT_MODULES

# Strictly NaN-on-nofut future columns masked to NaN when `f5n_dt > H_eff` (Case 1).
# Note: `f5_nlater` is intentionally EXCLUDED here because real data has `f5_nlater == 0.0`
# (never NaN) on nofut rows; it is explicitly set to `0.0` on Case 1 and `1.0` on Case 2.
CASE1_NAN_COLS: Tuple[str, ...] = (
    "f5n_d",
    "f5n_dt",
    "f5n_rel",
    "f5n_frommin",
    "f5n_slope",
    "f5n2_d",
    "f5l_d",
    "f5l_dt",
    "f5max_d",
    "f5min_d",
    "f4n_d",
    "f5n_up_s",
    "f5v2_stay_floor",
    "f5v2_leave_floor",
    "f5v2_eq_gt6",
)

# Multi-appearance tail columns replaced with `f5n_d` when `f5n_dt <= H_eff < f5l_dt` (Case 2).
CASE2_REPLACE_WITH_F5N_D_COLS: Tuple[str, ...] = (
    "f5l_d",
    "f5max_d",
    "f5min_d",
)

# Multi-appearance tail columns masked to NaN on Case 2 (`f5l_dt` -> `f5n_dt`, `f5_nlater` -> 1.0).
CASE2_NAN_COLS: Tuple[str, ...] = (
    "f5n2_d",
)

# Complementarily gated `~has_fut` columns masked feed-wide ONLY on synthetically censored feeds.
NOFUT_FEED_MASK_COLS: Tuple[str, ...] = (
    "f5v2_comb_sgn_nofut",
    "f5v2_comb_pd_nofut",
)

# Optional live-pool columns (default pool_drop_short_p=0.0 disables dropout).
LIVE_POOL_COLS: Tuple[str, ...] = (
    "p4l_dp2_ldeep",
    "p4l_ukcl_hmc_max",
    "p4l_ukcl_hmc_wcos",
    "p4l_ukcl_c_wcos",
    "p4l_fc2_cos32_gap",
    "p4l_sym_et9",
    "v3kn_vt_cos1_gap",
    "v3kn_vt_cos32_gap",
    "v3kn_vt_n90",
    "v3kn_vt_f4",
)

_HORIZON_RBF_HOURS: Tuple[float, ...] = (2.0, 6.0, 12.0, 24.0, 48.0, 96.0)
_PRE_CTX_KEY: str = "pre_horizon_censor_v2"


def _extract_kept_names(caus_schema: Optional[Any]) -> Tuple[str, ...]:
    if caus_schema is None:
        return ()
    if isinstance(caus_schema, Mapping):
        raw = caus_schema.get("kept_col_names", caus_schema.get("col_names"))
    else:
        raw = getattr(caus_schema, "kept_col_names", getattr(caus_schema, "col_names", None))
    if raw is None:
        return ()
    return tuple(str(c) for c in raw)


def _indices_for(name_to_idx: Mapping[str, int], cols: Sequence[str]) -> Tuple[int, ...]:
    return tuple(sorted({int(name_to_idx[c]) for c in cols if c in name_to_idx}))


@INPUT_MODULES.register("horizon_censor_v2", overwrite=True)
class HorizonCensorV2InputModule(nn.Module):
    """Exact Real-Data Horizon-Conditioned Censoring & Survival Gated Residual (`I-02v2`)."""

    N_FEAT: int = 22

    def __init__(
        self,
        d: int,
        config: Any = None,
        caus_schema: Optional[Any] = None,
        *,
        h_min_h: float = 0.5,
        h_short_max_h: float = 12.0,
        h_test_max_h: float = 96.0,
        p_short_tail: float = 0.15,
        p_test_uniform: float = 0.50,
        p_long_keep: float = 0.35,
        censor_f5l_case2: bool = True,
        censor_fa_totals: bool = True,
        mask_nofut_on_censored_feed: bool = True,
        pool_drop_short_p: float = 0.0,
        max_eval_horizon_h: float = 192.0,
        hidden: int = 128,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del config, kwargs
        self.d = int(d)
        self.h_min_h = float(h_min_h)
        self.h_short_max_h = float(h_short_max_h)
        self.h_test_max_h = float(h_test_max_h)
        p_sum = float(p_short_tail) + float(p_test_uniform) + float(p_long_keep)
        if p_sum <= 0.0:
            raise ValueError("Mixture probabilities (p_short_tail, p_test_uniform, p_long_keep) must sum > 0")
        self.p_short_tail = float(p_short_tail) / p_sum
        self.p_test_uniform = float(p_test_uniform) / p_sum
        self.p_long_keep = float(p_long_keep) / p_sum
        self.censor_f5l_case2 = bool(censor_f5l_case2)
        self.censor_fa_totals = bool(censor_fa_totals)
        self.mask_nofut_on_censored_feed = bool(mask_nofut_on_censored_feed)
        self.pool_drop_short_p = float(pool_drop_short_p)
        self.max_eval_horizon_h = max(float(max_eval_horizon_h), 24.0)
        self.log_h_scale = math.log1p(self.max_eval_horizon_h)
        self.hidden = int(hidden)

        kept_names = _extract_kept_names(caus_schema)
        self.expected_caus_dim: int = len(kept_names)
        name_to_idx: Dict[str, int] = {nm: i for i, nm in enumerate(kept_names)}

        self.idx_f5n_dt: int = int(name_to_idx.get("f5n_dt", -1))
        self.idx_f5l_dt: int = int(name_to_idx.get("f5l_dt", -1))
        self.idx_f5n_d: int = int(name_to_idx.get("f5n_d", -1))
        self.idx_f5p_d: int = int(name_to_idx.get("f5p_d", -1))
        self.idx_f5_nlater: int = int(name_to_idx.get("f5_nlater", -1))

        self.idx_fa_6h: int = int(name_to_idx.get("fa_6h", -1))
        self.idx_fa_24h: int = int(name_to_idx.get("fa_24h", -1))
        self.idx_fa_48h: int = int(name_to_idx.get("fa_48h", -1))
        self.idx_fa_total: int = int(name_to_idx.get("fa_total", -1))

        self.case1_nan_idx: Tuple[int, ...] = _indices_for(name_to_idx, CASE1_NAN_COLS)
        self.case2_rep_d_idx: Tuple[int, ...] = _indices_for(name_to_idx, CASE2_REPLACE_WITH_F5N_D_COLS)
        self.case2_nan_idx: Tuple[int, ...] = _indices_for(name_to_idx, CASE2_NAN_COLS)
        self.nofut_idx: Tuple[int, ...] = _indices_for(name_to_idx, NOFUT_FEED_MASK_COLS)
        self.pool_idx: Tuple[int, ...] = _indices_for(name_to_idx, LIVE_POOL_COLS)

        knots = [math.log1p(h) / self.log_h_scale for h in _HORIZON_RBF_HOURS]
        self.register_buffer("h_rbf_knots", torch.tensor(knots, dtype=torch.float32))
        self.h_rbf_inv_sigma: float = 1.0 / 0.14

        self.in_norm = nn.LayerNorm(self.N_FEAT)
        self.fc1 = nn.Linear(self.N_FEAT, self.hidden)
        self.val_proj = nn.Linear(self.hidden, self.d)
        self.gate_proj = nn.Linear(self.hidden, self.d)
        # Zero-init SiLU gate: exact 0.0 residual at step 0 with non-zero derivative SiLU'(0)=0.5.
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def _resolve_horizon_h(self, batch: Mapping[str, Any]) -> Tensor:
        """Return strictly per-feed deterministic raw horizon ``H_true`` in hours (``[B]``, float32).

        Raw ``H_true`` is preserved unclamped (up to ~336h on 14-day train) for exact
        ``p_long_keep``, ``_censor_fa_columns`` denominators, and survival ratios, while
        ``log_h`` / RBF encodings clamp separately to ``max_eval_horizon_h``.
        """
        cm = batch["cm"]
        bsz = int(cm.shape[0])
        dev = cm.device

        if "horizon_h" in batch and batch["horizon_h"] is not None:
            h = batch["horizon_h"].to(device=dev, dtype=torch.float32).reshape(bsz)
            h = torch.nan_to_num(
                h, nan=48.0, posinf=max(self.max_eval_horizon_h, 336.0), neginf=0.0
            )
            return h.clamp(min=0.0)

        if "day" in batch and batch["day"] is not None:
            day_f = batch["day"].to(device=dev, dtype=torch.float32).reshape(bsz)
            hour_f = (
                batch["hour"].to(device=dev, dtype=torch.float32).reshape(bsz).clamp(0.0, 23.99)
                if ("hour" in batch and batch["hour"] is not None)
                else torch.full((bsz,), 12.0, dtype=torch.float32, device=dev)
            )
            ref_end_day = 14.0 if self.training else 4.0
            h = (ref_end_day - day_f) * 24.0 - hour_f
            return h.clamp(min=0.0)

        return torch.full((bsz,), 48.0, dtype=torch.float32, device=dev)

    @torch.no_grad()
    def _sample_train_horizon(self, h_true: Tensor) -> Tuple[Tensor, Tensor]:
        """Sample synthetic horizons, keeping ``p_long_keep`` feeds BIT-EXACT uncensored (``h_true``)."""
        bsz = int(h_true.shape[0])
        dev = h_true.device
        u_mix = torch.rand((bsz,), device=dev, dtype=torch.float32)
        u_val = torch.rand((bsz,), device=dev, dtype=torch.float32)

        h_short = self.h_min_h + u_val * max(self.h_short_max_h - self.h_min_h, 0.0)
        h_test = self.h_min_h + u_val * max(self.h_test_max_h - self.h_min_h, 0.0)

        keep_mask = u_mix >= (self.p_short_tail + self.p_test_uniform)
        h_draw = torch.where(u_mix < self.p_short_tail, h_short, h_test)
        h_draw = h_draw.clamp(min=self.h_min_h, max=self.max_eval_horizon_h)

        h_eff = torch.where(keep_mask, h_true, torch.minimum(h_true, h_draw))
        is_censored_feed = (~keep_mask) & (h_eff < (h_true - 1e-3))
        return h_eff, is_censored_feed

    @staticmethod
    @torch.no_grad()
    def _extract_sensor_summary(
        ca_t: Tensor,
        cm: Tensor,
        idx_f5n_d: int,
        idx_f5p_d: int,
        idx_f5n_dt: int,
        idx_f5l_dt: int,
        idx_f5_nlater: int,
    ) -> Dict[str, Tensor]:
        """Extract strictly detached sensor summary tensors from post-censoring ``ca_t``."""
        B, M, C = ca_t.shape
        dev = ca_t.device
        cmf = cm.float()
        zeros = torch.zeros((B, M), dtype=torch.float32, device=dev)

        if 0 <= idx_f5n_d < C:
            f5n_raw = ca_t[:, :, idx_f5n_d].detach().float()
            has_f5n_b = torch.isfinite(f5n_raw) & cm
            f5n_clean = torch.where(has_f5n_b, f5n_raw, zeros)
            has_f5n = has_f5n_b.float()
            f5n_val = (torch.sign(f5n_clean) * torch.log1p(f5n_clean.abs())).clamp(-4.0, 4.0) * has_f5n
            f5n_pos = (has_f5n_b & (f5n_clean > 1e-5)).float()
            f5n_neg = (has_f5n_b & (f5n_clean < -1e-5)).float()
        else:
            has_f5n_b = torch.zeros((B, M), dtype=torch.bool, device=dev)
            has_f5n = zeros
            f5n_val = zeros
            f5n_pos = zeros
            f5n_neg = zeros

        if 0 <= idx_f5p_d < C:
            f5p_raw = ca_t[:, :, idx_f5p_d].detach().float()
            has_f5p = (torch.isfinite(f5p_raw) & cm).float()
        else:
            has_f5p = zeros

        if 0 <= idx_f5n_dt < C:
            dt_n_raw = ca_t[:, :, idx_f5n_dt].detach().float()
            dt_n_ok = torch.isfinite(dt_n_raw) & has_f5n_b
            f5n_dt = torch.where(dt_n_ok, dt_n_raw.clamp(min=0.0), zeros)
        else:
            f5n_dt = zeros

        if 0 <= idx_f5l_dt < C:
            dt_l_raw = ca_t[:, :, idx_f5l_dt].detach().float()
            dt_l_ok = torch.isfinite(dt_l_raw) & has_f5n_b
            # Fallback to f5n_dt if f5l_dt was dropped/NaN on an observed future row.
            f5l_dt = torch.where(dt_l_ok, dt_l_raw.clamp(min=0.0), f5n_dt)
        else:
            f5l_dt = f5n_dt

        if 0 <= idx_f5_nlater < C:
            nl_raw = ca_t[:, :, idx_f5_nlater].detach().float()
            nl_ok = torch.isfinite(nl_raw) & cm
            f5_nlater = torch.where(nl_ok, nl_raw.clamp(min=0.0, max=200.0), zeros) * has_f5n
        else:
            f5_nlater = has_f5n

        n_valid = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
        feed_f5n_rate = ((has_f5n * cmf).sum(dim=1, keepdim=True) / n_valid).expand(B, M) * cmf

        return {
            "has_f5n": has_f5n,
            "has_f5p": has_f5p,
            "f5n_val": f5n_val,
            "f5n_pos": f5n_pos,
            "f5n_neg": f5n_neg,
            "f5n_dt": f5n_dt,
            "f5l_dt": f5l_dt,
            "f5_nlater": f5_nlater,
            "feed_f5n_rate": feed_f5n_rate,
        }

    def _censor_fa_columns(
        self,
        ca_out: Tensor,
        cm: Tensor,
        feed_cens: Tensor,
        h_eff: Tensor,
        h_true: Tensor,
    ) -> Tensor:
        """Piecewise-linearly cap ``fa_6h/24h/48h/total`` to ``H_eff`` on synthetically censored feeds."""
        C = int(ca_out.shape[-1])
        if not (
            0 <= self.idx_fa_6h < C
            and 0 <= self.idx_fa_24h < C
            and 0 <= self.idx_fa_48h < C
            and 0 <= self.idx_fa_total < C
        ):
            return ca_out

        row_mask = feed_cens[:, None] & cm  # [B, M]
        if not row_mask.any():
            return ca_out

        with torch.no_grad():
            fa6_o = ca_out[:, :, self.idx_fa_6h].float()
            fa24_o = ca_out[:, :, self.idx_fa_24h].float()
            fa48_o = ca_out[:, :, self.idx_fa_48h].float()
            fat_o = ca_out[:, :, self.idx_fa_total].float()

            all_fin = (
                row_mask
                & torch.isfinite(fa6_o)
                & torch.isfinite(fa24_o)
                & torch.isfinite(fa48_o)
                & torch.isfinite(fat_o)
            )
            if not all_fin.any():
                return ca_out

            fa6 = torch.where(all_fin, fa6_o.clamp(min=0.0), torch.zeros_like(fa6_o))
            fa24 = torch.maximum(torch.where(all_fin, fa24_o.clamp(min=0.0), fa6), fa6)
            fa48 = torch.maximum(torch.where(all_fin, fa48_o.clamp(min=0.0), fa24), fa24)
            fat = torch.maximum(torch.where(all_fin, fat_o.clamp(min=0.0), fa48), fa48)

            h = h_eff[:, None].clamp(min=0.0)
            ht = torch.maximum(h_true[:, None], h + 1e-3)

            # Piecewise-linear monotonic interpolation over [0, 6, 24, 48, H_true].
            w6 = (h / 6.0).clamp(0.0, 1.0)
            w24 = ((h - 6.0) / 18.0).clamp(0.0, 1.0)
            w48 = ((h - 24.0) / 24.0).clamp(0.0, 1.0)
            wt = ((h - 48.0) / (ht - 48.0).clamp(min=1.0)).clamp(0.0, 1.0)

            fa6_new = fa6 * w6
            fa24_new = torch.where(h < 6.0, fa6_new, fa6 + (fa24 - fa6) * w24)
            fa48_new = torch.where(h < 24.0, fa24_new, fa24 + (fa48 - fa24) * w48)
            fat_new = torch.where(h < 48.0, fa48_new, fa48 + (fat - fa48) * wt)

        # Out-of-place scatter via clone + index update on the freshly allocated ca_out.
        out = ca_out.clone()
        dt = out.dtype
        out[:, :, self.idx_fa_6h] = torch.where(all_fin, fa6_new.to(dt), out[:, :, self.idx_fa_6h])
        out[:, :, self.idx_fa_24h] = torch.where(all_fin, fa24_new.to(dt), out[:, :, self.idx_fa_24h])
        out[:, :, self.idx_fa_48h] = torch.where(all_fin, fa48_new.to(dt), out[:, :, self.idx_fa_48h])
        out[:, :, self.idx_fa_total] = torch.where(all_fin, fat_new.to(dt), out[:, :, self.idx_fa_total])
        return out

    def transform_causal(
        self,
        ca: Tensor,
        batch: Mapping[str, Any],
    ) -> Tuple[Tensor, Dict[str, Any]]:
        """Pre-causal exact horizon censoring stage invoked before ``CausalTabularEncoder``.

        Never mutates ``ca`` in-place. In ``eval()`` mode, returns ``ca`` untouched alongside
        exact deterministic per-feed ``H_eff = batch["horizon_h"]``.
        """
        cm = batch["cm"].bool()
        B, M, C = ca.shape
        dev = ca.device

        with torch.no_grad():
            has_caus_feed = (torch.isfinite(ca) & cm[:, :, None]).any(dim=(1, 2))

        h_true = self._resolve_horizon_h(batch)

        if (not self.training) or (self.idx_f5n_dt < 0) or (self.idx_f5n_dt >= C) or (not self.case1_nan_idx):
            summary = self._extract_sensor_summary(
                ca, cm, self.idx_f5n_d, self.idx_f5p_d, self.idx_f5n_dt, self.idx_f5l_dt, self.idx_f5_nlater
            )
            pre_ctx: Dict[str, Any] = {
                "H_eff": h_true,
                "H_true": h_true,
                "has_caus_feed": has_caus_feed,
                "censored_frac": 0.0,
                "censored_feed_frac": 0.0,
                **summary,
            }
            return ca, pre_ctx

        h_eff, is_cens_raw = self._sample_train_horizon(h_true)
        feed_cens = is_cens_raw & has_caus_feed

        with torch.no_grad():
            dt_n = ca[:, :, self.idx_f5n_dt].float()
            obs_n = torch.isfinite(dt_n) & cm
            c1_row = feed_cens[:, None] & obs_n & (dt_n > h_eff[:, None])

            c2_row: Optional[Tensor] = None
            if (
                self.censor_f5l_case2
                and (0 <= self.idx_f5l_dt < C)
                and (0 <= self.idx_f5n_d < C)
            ):
                dt_l = ca[:, :, self.idx_f5l_dt].float()
                c2_row = (
                    feed_cens[:, None]
                    & obs_n
                    & (dt_n <= h_eff[:, None])
                    & torch.isfinite(dt_l)
                    & (dt_l > h_eff[:, None])
                )

            nan_mask = torch.zeros((B, M, C), dtype=torch.bool, device=dev)

            if c1_row.any():
                c1_cols = [j for j in self.case1_nan_idx if 0 <= j < C]
                if c1_cols:
                    col_m = torch.zeros(C, dtype=torch.bool, device=dev)
                    col_m[torch.tensor(c1_cols, dtype=torch.long, device=dev)] = True
                    nan_mask = nan_mask | (c1_row[:, :, None] & col_m[None, None, :])

            if c2_row is not None and c2_row.any() and self.case2_nan_idx:
                c2n_cols = [j for j in self.case2_nan_idx if 0 <= j < C]
                if c2n_cols:
                    col_m = torch.zeros(C, dtype=torch.bool, device=dev)
                    col_m[torch.tensor(c2n_cols, dtype=torch.long, device=dev)] = True
                    nan_mask = nan_mask | (c2_row[:, :, None] & col_m[None, None, :])

            # Zero-leakage feed-wide mask for `f5v2_comb_*_nofut` ONLY when synthetically censored.
            if self.mask_nofut_on_censored_feed and self.nofut_idx and feed_cens.any():
                nf_cols = [j for j in self.nofut_idx if 0 <= j < C]
                if nf_cols:
                    col_m = torch.zeros(C, dtype=torch.bool, device=dev)
                    col_m[torch.tensor(nf_cols, dtype=torch.long, device=dev)] = True
                    nan_mask = nan_mask | (feed_cens[:, None, None] & cm[:, :, None] & col_m[None, None, :])

            # Optional feed-level-only attenuation on live-pool blocks (off by default: 0.0).
            if self.pool_drop_short_p > 0.0 and self.pool_idx and feed_cens.any():
                short_frac = ((24.0 - h_eff) / 24.0).clamp(0.0, 1.0)
                p_drop = self.pool_drop_short_p * short_frac
                drop_pool_feed = (torch.rand((B,), device=dev) < p_drop) & feed_cens
                if drop_pool_feed.any():
                    p_cols = [j for j in self.pool_idx if 0 <= j < C]
                    if p_cols:
                        col_m = torch.zeros(C, dtype=torch.bool, device=dev)
                        col_m[torch.tensor(p_cols, dtype=torch.long, device=dev)] = True
                        nan_mask = nan_mask | (drop_pool_feed[:, None, None] & cm[:, :, None] & col_m[None, None, :])

            n_obs = int(obs_n.sum().item())
            cens_frac = float(c1_row.sum().item()) / float(max(n_obs, 1)) if n_obs > 0 else 0.0
            cens_feed_frac = float(feed_cens.float().mean().item()) if B > 0 else 0.0

        ca_out = ca

        # Case-2 finite tail repairs: f5l_d/f5max_d/f5min_d -> f5n_d; f5l_dt -> f5n_dt.
        if c2_row is not None and c2_row.any():
            if self.case2_rep_d_idx:
                rep_cols = [j for j in self.case2_rep_d_idx if 0 <= j < C]
                if rep_cols:
                    rep_col_m = torch.zeros(C, dtype=torch.bool, device=dev)
                    rep_col_m[torch.tensor(rep_cols, dtype=torch.long, device=dev)] = True
                    rep_mask = c2_row[:, :, None] & rep_col_m[None, None, :]
                    f5n_bc = ca[:, :, self.idx_f5n_d : self.idx_f5n_d + 1].expand(B, M, C)
                    ca_out = torch.where(rep_mask, f5n_bc, ca_out)
            if 0 <= self.idx_f5l_dt < C:
                dt_col_m = torch.zeros(C, dtype=torch.bool, device=dev)
                dt_col_m[self.idx_f5l_dt] = True
                dt_mask = c2_row[:, :, None] & dt_col_m[None, None, :]
                dt_n_bc = ca[:, :, self.idx_f5n_dt : self.idx_f5n_dt + 1].expand(B, M, C)
                ca_out = torch.where(dt_mask, dt_n_bc, ca_out)

        # Finite real-data f5_nlater repairs: Case-1 -> 0.0 (exact nofut), Case-2 -> 1.0 (exact 1 hit).
        if 0 <= self.idx_f5_nlater < C and (c1_row.any() or (c2_row is not None and c2_row.any())):
            nl_col_m = torch.zeros(C, dtype=torch.bool, device=dev)
            nl_col_m[self.idx_f5_nlater] = True
            if c1_row.any():
                c1_nl_mask = c1_row[:, :, None] & nl_col_m[None, None, :]
                ca_out = torch.where(c1_nl_mask, torch.zeros_like(ca_out), ca_out)
            if c2_row is not None and c2_row.any():
                c2_nl_mask = c2_row[:, :, None] & nl_col_m[None, None, :]
                ca_out = torch.where(c2_nl_mask, torch.ones_like(ca_out), ca_out)

        # Apply NaN masks cleanly (zero in-place mutation of caller tensor).
        if nan_mask.any():
            nan_fill = torch.full_like(ca_out, float("nan"))
            ca_out = torch.where(nan_mask, nan_fill, ca_out)

        # Piecewise-linearly cap feed-level fa_6h/24h/48h/total on synthetically censored feeds.
        if self.censor_fa_totals and feed_cens.any():
            ca_out = self._censor_fa_columns(ca_out, cm, feed_cens, h_eff, h_true)

        summary = self._extract_sensor_summary(
            ca_out, cm, self.idx_f5n_d, self.idx_f5p_d, self.idx_f5n_dt, self.idx_f5l_dt, self.idx_f5_nlater
        )
        pre_ctx = {
            "H_eff": h_eff,
            "H_true": h_true,
            "has_caus_feed": has_caus_feed,
            "censored_frac": cens_frac,
            "censored_feed_frac": cens_feed_frac,
            **summary,
        }
        return ca_out, pre_ctx

    def forward(
        self,
        x: Optional[Tensor],
        batch: Mapping[str, Any],
        enc_ctx: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        cm = batch["cm"].bool()
        B, M = cm.shape
        dev = cm.device
        cmf = cm.float()

        pre: Optional[Mapping[str, Any]] = None
        if isinstance(enc_ctx, Mapping):
            cand = enc_ctx.get(_PRE_CTX_KEY)
            if isinstance(cand, Mapping):
                pre = cand

        if pre is not None:
            h_eff = pre["H_eff"].to(device=dev, dtype=torch.float32)
            has_caus_feed = pre["has_caus_feed"].to(device=dev, dtype=torch.bool)
            has_f5n = pre["has_f5n"].to(device=dev, dtype=torch.float32)
            has_f5p = pre["has_f5p"].to(device=dev, dtype=torch.float32)
            f5n_val = pre["f5n_val"].to(device=dev, dtype=torch.float32)
            f5n_pos = pre["f5n_pos"].to(device=dev, dtype=torch.float32)
            f5n_neg = pre["f5n_neg"].to(device=dev, dtype=torch.float32)
            f5n_dt = pre["f5n_dt"].to(device=dev, dtype=torch.float32)
            f5l_dt = pre["f5l_dt"].to(device=dev, dtype=torch.float32)
            f5_nlater = pre["f5_nlater"].to(device=dev, dtype=torch.float32)
            feed_f5n_rate = pre["feed_f5n_rate"].to(device=dev, dtype=torch.float32)
        else:
            h_eff = self._resolve_horizon_h(batch)
            if "ca" in batch and batch["ca"] is not None:
                ca_t = batch["ca"]
                with torch.no_grad():
                    has_caus_feed = (torch.isfinite(ca_t) & cm[:, :, None]).any(dim=(1, 2))
                summary = self._extract_sensor_summary(
                    ca_t, cm, self.idx_f5n_d, self.idx_f5p_d, self.idx_f5n_dt, self.idx_f5l_dt, self.idx_f5_nlater
                )
                has_f5n = summary["has_f5n"]
                has_f5p = summary["has_f5p"]
                f5n_val = summary["f5n_val"]
                f5n_pos = summary["f5n_pos"]
                f5n_neg = summary["f5n_neg"]
                f5n_dt = summary["f5n_dt"]
                f5l_dt = summary["f5l_dt"]
                f5_nlater = summary["f5_nlater"]
                feed_f5n_rate = summary["feed_f5n_rate"]
            else:
                has_caus_feed = torch.ones((B,), dtype=torch.bool, device=dev)
                zeros = torch.zeros((B, M), dtype=torch.float32, device=dev)
                has_f5n = zeros
                has_f5p = zeros
                f5n_val = zeros
                f5n_pos = zeros
                f5n_neg = zeros
                f5n_dt = zeros
                f5l_dt = zeros
                f5_nlater = zeros
                feed_f5n_rate = zeros

        has_caus_f = has_caus_feed.float()[:, None]  # [B, 1]
        active_cm = cmf * has_caus_f  # [B, M]

        h_safe_1d = h_eff.clamp(min=0.0)
        h_num_2d = h_safe_1d[:, None]  # [B, 1]
        h_den_2d = h_safe_1d.clamp(min=0.25)[:, None]  # [B, 1]
        h_log_denom_2d = torch.log1p(h_safe_1d.clamp(min=1.0))[:, None]  # [B, 1], >= log(2)
        h_log_1d = h_safe_1d.clamp(max=self.max_eval_horizon_h)
        log_h_1d = (torch.log1p(h_log_1d) / self.log_h_scale).clamp(0.0, 1.0)  # [B]
        log_h = log_h_1d[:, None].expand(B, M) * active_cm  # [B, M]
        short_w = (1.0 - log_h_1d)[:, None].expand(B, M) * active_cm

        rbf_1d = torch.exp(
            -(((log_h_1d[:, None] - self.h_rbf_knots.float()[None, :]) * self.h_rbf_inv_sigma) ** 2)
        )  # [B, 6]
        rbf = rbf_1d[:, None, :].expand(B, M, -1) * active_cm[..., None]

        no_f5n = (1.0 - has_f5n) * active_cm

        if "f" in batch and batch["f"] is not None and batch["f"].shape[-1] >= 5:
            f5_now = torch.nan_to_num(batch["f"][:, :, 4].float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(-5.0, 5.0)
            f5_now = f5_now * active_cm
        else:
            f5_now = torch.zeros((B, M), dtype=torch.float32, device=dev)

        #  Horizon-Normalized Survival Features (strictly post-censoring, bounded):
        # 1. silence_frac_H = (H_eff - f5l_dt) / H_eff  (+4.98z PrealOLD: active then went silent/sold)
        # 2. lead_frac_H    = f5n_dt / H_eff            (relative arrival position inside horizon)
        # 3. fut_rate_H     = log1p(f5_nlater) / log1p(H_eff) (-4.83z PrealOLD: reappearance density)
        # 4. silence_x_f5now = silence_frac_H * f5_now
        has_f5n_act = has_f5n * active_cm
        silence_frac_h = ((h_num_2d - f5l_dt) / h_den_2d).clamp(0.0, 1.0) * has_f5n_act
        lead_frac_h = (f5n_dt / h_den_2d).clamp(0.0, 1.0) * has_f5n_act
        fut_rate_h = (torch.log1p(f5_nlater.clamp(min=0.0)) / h_log_denom_2d).clamp(0.0, 4.0) * has_f5n_act
        silence_x_f5now = (silence_frac_h * f5_now).clamp(-5.0, 5.0)

        scalars = torch.stack(
            [
                log_h,
                has_f5n_act,
                no_f5n,
                no_f5n * log_h,
                has_f5n_act * log_h,
                f5n_pos * short_w,
                f5n_neg * short_w,
                f5n_val * active_cm,
                feed_f5n_rate * active_cm,
                has_f5p * active_cm,
                f5_now,
                no_f5n * log_h * f5_now,
                silence_frac_h,
                lead_frac_h,
                fut_rate_h,
                silence_x_f5now,
            ],
            dim=-1,
        )  # [B, M, 16]
        feat22 = torch.cat([scalars, rbf], dim=-1) * active_cm[..., None]  # [B, M, 22]

        h_in = self.in_norm(feat22.to(self.in_norm.weight.dtype))
        h_mid = F.gelu(self.fc1(h_in))
        val = self.val_proj(h_mid)
        gate = F.silu(self.gate_proj(h_mid))
        dx = gate * val * active_cm[..., None].to(val.dtype)

        if x is not None:
            dx = dx.to(dtype=x.dtype)
        return dx, None


__all__ = [
    "CASE1_NAN_COLS",
    "CASE2_REPLACE_WITH_F5N_D_COLS",
    "CASE2_NAN_COLS",
    "NOFUT_FEED_MASK_COLS",
    "LIVE_POOL_COLS",
    "HorizonCensorV2InputModule",
]
