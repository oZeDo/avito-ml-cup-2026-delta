"""I-08 Plugin: Full-256 Deep-Event History Pooling & Slow-Decay Target Attention (``deep_hist_256_v1``).

Motivated by ``offline audit`` raw-data discovery:
  - Shallow view events (``et == 1``, 44% of history) sit mostly at ``pos < 128`` (only 18% >= 128).
  - Deep high-intent events (``et in {2,4,5,6,7,8,9}``, 43.5% of history!) have **51.3%–65.4% at
    ``pos >= 128``**, where ``BehavioralEncoder`` (`exp(-hp/6)`, `exp(-hp/16)`) decays to ``0.0003``
    and ``CtxCompModule`` (`H32`/`H128`) literally truncates them to zero!

This zero-initialized ``INPUT_MODULES`` plugin (exact step-0 parity, zero forward hooks,
strictly permutation-equivariant & batch-size invariant, ``H == 0`` safe):
  1. Computes 28 rotation-invariant FP32 scalars stratified by event intent across ALL ``0..H-1``
     (zero ``H<128`` truncation, deduplicated by ``1 / h_rep``, slow recency decay ``tau=96``):
     - Content similarity over ``deep_hi (et in {6,8,10})``, ``deep_mid (et in {2,4,5,7,9})``,
       ``deep_all (et != 1)``, and ``tail_128 (pos >= 128 & et != 1)`` (max, slow-decay mean,
       flat dedup mean, same-cat max, high-cos count ``> 0.75``, plus within-feed z-scores).
     - Behavioral similarity over ``deep_all`` and ``tail_128`` from active behavioral manifolds
       (manifold 0 ``beh64_v2`` & manifold 1 ``sppmi_128d`` when present, 0.0 otherwise) +
       within-feed centered contrasts.
  2. Runs a lightweight dedicated Deep-Event Target Attention strictly over ``h_ok & (et != 1)``
     with slow decay initialization ``[0.0, 0.0, 0.1, 0.25]`` so ``et == 1`` views cannot drown
     out high-intent deep events at ``pos >= 128``.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ranker_core.core.config import ExperimentConfig
from ranker_core.core.registry import INPUT_MODULES
from ranker_core.models.layers import RMSNorm, fp32_autocast_disabled

DEEP_HIST_SCALAR_DIM: int = 28


def _masked_max(sim: Tensor, mask: Tensor) -> Tensor:
    neg = -2.0
    v = sim.masked_fill(~mask, neg).max(dim=2).values
    return torch.where(v <= -1.5, torch.zeros_like(v), v)


def _masked_wmean(sim: Tensor, weight: Tensor, has_mask: Tensor) -> Tensor:
    denom = weight.sum(dim=2).clamp(min=1e-6)
    return ((sim * weight).sum(dim=2) / denom) * has_mask.float()


def _feed_zscore(val: Tensor, cm_f: Tensor) -> Tensor:
    n = cm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu = (val * cm_f).sum(dim=1, keepdim=True) / n
    var = (((val - mu) ** 2) * cm_f).sum(dim=1, keepdim=True) / n
    return ((val - mu) / (var.sqrt() + 0.02)).clamp(-6.0, 6.0) * cm_f


@INPUT_MODULES.register("deep_hist_256_v1", overwrite=True)
class DeepHist256InputModule(nn.Module):
    """Zero-init Full-256 Event-Type-Stratified Deep-History Pooling + Slow-Decay Target Attention."""

    def __init__(
        self,
        d: int,
        config: Optional[ExperimentConfig] = None,
        nh: int = 4,
        dv: int = 16,
        slow_tau: float = 96.0,
        tail_start: int = 128,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.nh = max(1, int(nh))
        self.dv = max(8, int(dv))
        self.slow_tau = max(float(slow_tau), 1.0)
        self.tail_start = max(1, int(tail_start))

        # Scalar branch (28 FP32 full-256 deep-history features -> zero-init output projection)
        self.sc_norm = RMSNorm(DEEP_HIST_SCALAR_DIM)
        self.sc_fc1 = nn.Linear(DEEP_HIST_SCALAR_DIM, max(self.d, 64))
        self.sc_fc2 = nn.Linear(max(self.d, 64), self.d)
        nn.init.zeros_(self.sc_fc2.weight)
        nn.init.zeros_(self.sc_fc2.bias)

        # Dedicated slow-decay non-et1 deep-event Target Attention (zero-init output projection)
        w_base = [4.0, 8.0, 16.0, 28.0]
        d_base = [0.0, 0.0, 0.10, 0.25]
        self.ta_w = nn.Parameter(torch.tensor([w_base[i % 4] for i in range(self.nh)], dtype=torch.float32))
        self.ta_decay = nn.Parameter(torch.tensor([d_base[i % 4] for i in range(self.nh)], dtype=torch.float32))
        self.ta_b_et = nn.Embedding(16, self.nh)
        self.ta_b_es = nn.Embedding(32, self.nh)
        self.ta_b_same = nn.Parameter(torch.zeros(self.nh))
        self.ta_b_tail = nn.Parameter(torch.zeros(self.nh))
        self.ta_w_rep = nn.Parameter(torch.ones(self.nh))
        nn.init.zeros_(self.ta_b_et.weight)
        nn.init.zeros_(self.ta_b_es.weight)

        self.ta_hv = nn.Linear(128, self.nh * self.dv)
        self.ta_cv = nn.Linear(128, self.nh * self.dv)
        self.ta_vet = nn.Embedding(16, self.nh * self.dv)
        nn.init.zeros_(self.ta_vet.weight)

        ta_in_dim = 2 * self.nh * self.dv + 2 * self.nh
        self.ta_norm = RMSNorm(ta_in_dim)
        self.ta_fc1 = nn.Linear(ta_in_dim, self.d)
        self.ta_fc2 = nn.Linear(self.d, self.d)
        nn.init.zeros_(self.ta_fc2.weight)
        nn.init.zeros_(self.ta_fc2.bias)

    @torch.no_grad()
    def _compute_scalars_fp32(
        self,
        enc_ctx: Mapping[str, Any],
    ) -> Tensor:
        cm = enc_ctx["cm"].bool()
        hm = enc_ctx["hm"].bool()
        c_ok = enc_ctx["c_ok"].bool() & cm
        h_ok = enc_ctx["h_ok"].bool() & hm
        B, M = cm.shape
        H = hm.shape[1]
        dev = cm.device
        cm_f = cm.float()

        if H == 0:
            return torch.zeros((B, M, DEEP_HIST_SCALAR_DIM), dtype=torch.float32, device=dev)

        sim_ch = enc_ctx["sim_ch"].detach().float()
        same_ch = (enc_ctx["same_ch_f"].detach().float() > 0.5)
        et = enc_ctx["et"].long()
        h_rep = enc_ctx.get("h_rep")
        inv_rep = (1.0 / h_rep.detach().float().clamp(min=1.0)) if h_rep is not None else torch.ones((B, H), device=dev)

        hp = torch.arange(H, device=dev, dtype=torch.float32)[None, :]
        w_slow = torch.exp(-hp / self.slow_tau) * inv_rep
        is_tail = (torch.arange(H, device=dev)[None, :] >= self.tail_start) & hm

        is_hi = ((et == 6) | (et == 8) | (et == 10)) & hm
        is_mid = ((et == 2) | (et == 4) | (et == 5) | (et == 7) | (et == 9)) & hm
        is_deep = (et != 1) & hm
        is_tail_deep = is_deep & is_tail

        ok_hi = c_ok[:, :, None] & (h_ok & is_hi)[:, None, :]
        ok_mid = c_ok[:, :, None] & (h_ok & is_mid)[:, None, :]
        ok_deep = c_ok[:, :, None] & (h_ok & is_deep)[:, None, :]
        ok_tdeep = c_ok[:, :, None] & (h_ok & is_tail_deep)[:, None, :]

        # Content similarities across full 0..255 deep buckets (18 cols)
        hi_mx = _masked_max(sim_ch, ok_hi)
        hi_sc_mx = _masked_max(sim_ch, ok_hi & same_ch)
        mid_mx = _masked_max(sim_ch, ok_mid)
        mid_sc_mx = _masked_max(sim_ch, ok_mid & same_ch)
        mid_slow = _masked_wmean(sim_ch, w_slow[:, None, :] * ok_mid.float(), ok_mid.any(dim=2))

        deep_mx = _masked_max(sim_ch, ok_deep)
        deep_flat = _masked_wmean(sim_ch, inv_rep[:, None, :] * ok_deep.float(), ok_deep.any(dim=2))
        deep_slow = _masked_wmean(sim_ch, w_slow[:, None, :] * ok_deep.float(), ok_deep.any(dim=2))
        deep_sc_mx = _masked_max(sim_ch, ok_deep & same_ch)
        deep_cnt75 = torch.log1p(((sim_ch > 0.75) & ok_deep).float().sum(dim=2)) / 5.5

        tdeep_mx = _masked_max(sim_ch, ok_tdeep)
        tdeep_flat = _masked_wmean(sim_ch, inv_rep[:, None, :] * ok_tdeep.float(), ok_tdeep.any(dim=2))
        tdeep_sc_mx = _masked_max(sim_ch, ok_tdeep & same_ch)
        tdeep_cnt75 = torch.log1p(((sim_ch > 0.75) & ok_tdeep).float().sum(dim=2)) / 5.5

        z_hi = _feed_zscore(hi_mx, cm_f)
        z_mid = _feed_zscore(mid_mx, cm_f)
        z_deep = _feed_zscore(deep_flat, cm_f)
        z_tdeep = _feed_zscore(tdeep_mx, cm_f)

        # Behavioral similarities across full 0..255 deep buckets (10 cols)
        per_m: Sequence[Mapping[str, Any]] = enc_ctx.get("beh_per_manifold") or ()

        def _beh_deep_stats(idx: int) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
            zeros = torch.zeros((B, M), dtype=torch.float32, device=dev)
            if idx >= len(per_m) or "sim_ch" not in per_m[idx]:
                return zeros, zeros, zeros, zeros, zeros
            entry = per_m[idx]
            bsim = entry["sim_ch"].detach().float()
            cb_ok = entry["cb_ok"].bool() & cm
            hb_ok = entry["hb_ok"].bool() & hm
            bok_deep = cb_ok[:, :, None] & (hb_ok & is_deep)[:, None, :]
            bok_mid = cb_ok[:, :, None] & (hb_ok & is_mid)[:, None, :]
            bok_tdeep = cb_ok[:, :, None] & (hb_ok & is_tail_deep)[:, None, :]

            b_deep_mx = _masked_max(bsim, bok_deep)
            b_deep_flat = _masked_wmean(bsim, inv_rep[:, None, :] * bok_deep.float(), bok_deep.any(dim=2))
            b_mid_mx = _masked_max(bsim, bok_mid)
            b_tdeep_mx = _masked_max(bsim, bok_tdeep)
            b_z_deep = _feed_zscore(b_deep_flat, cb_ok.float())
            return b_deep_mx, b_deep_flat, b_mid_mx, b_tdeep_mx, b_z_deep

        b0_dmx, b0_dfl, b0_mmx, b0_tmx, b0_zd = _beh_deep_stats(0)
        b1_dmx, b1_dfl, b1_mmx, b1_tmx, b1_zd = _beh_deep_stats(1)

        out = torch.stack(
            [
                hi_mx,
                hi_sc_mx,
                mid_mx,
                mid_sc_mx,
                mid_slow,
                deep_mx,
                deep_flat,
                deep_slow,
                deep_sc_mx,
                deep_cnt75,
                tdeep_mx,
                tdeep_flat,
                tdeep_sc_mx,
                tdeep_cnt75,
                z_hi,
                z_mid,
                z_deep,
                z_tdeep,
                b0_dmx,
                b0_dfl,
                b0_mmx,
                b0_tmx,
                b0_zd,
                b1_dmx,
                b1_dfl,
                b1_mmx,
                b1_tmx,
                b1_zd,
            ],
            dim=-1,
        )
        return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0) * cm_f[..., None]

    def _deep_target_attn(self, enc_ctx: Mapping[str, Any]) -> Tensor:
        cm = enc_ctx["cm"].bool()
        hm = enc_ctx["hm"].bool()
        c_ok = enc_ctx["c_ok"].bool() & cm
        h_ok = enc_ctx["h_ok"].bool() & hm
        Cn = enc_ctx["Cn"]
        Hn = enc_ctx["Hn"]
        B, M = cm.shape
        H = hm.shape[1]
        dev = cm.device
        if H == 0:
            return torch.zeros((B, M, self.d), dtype=torch.float32, device=dev)

        et = enc_ctx["et"].long().clamp(0, 15)
        es = enc_ctx["es"].long().clamp(0, 31)
        deep_h = h_ok & (et != 1)
        has_deep = (deep_h.any(dim=1)[:, None] & c_ok).float()  # [B, M]

        sim_f = enc_ctx["sim_ch"].float()
        same_f = enc_ctx["same_ch_f"].float()
        log_rep = enc_ctx.get("log_rep")
        t_pos = torch.log1p(torch.arange(H, device=dev, dtype=torch.float32)) / 5.5
        is_tail_f = (torch.arange(H, device=dev) >= self.tail_start).float()

        with fp32_autocast_disabled(Cn):
            logit = (
                sim_f[..., None] * self.ta_w.float()
                + (self.ta_b_et(et).float() + self.ta_b_es(es).float())[:, None]
                + same_f[..., None] * self.ta_b_same.float()
                + is_tail_f[None, None, :, None] * self.ta_b_tail.float()
                - self.ta_decay.float() * t_pos[None, None, :, None]
            )
            if log_rep is not None:
                logit = logit - log_rep.float()[:, None, :, None] * self.ta_w_rep.float()
            dh4 = deep_h[:, None, :, None]
            attn = torch.softmax(logit.clamp(-40.0, 40.0).masked_fill(~dh4, -1e4), dim=2) * dh4.float()
            ssoft = (attn * sim_f[..., None]).sum(dim=2)

            hv = (
                F.linear(Hn.float(), self.ta_hv.weight.float(), self.ta_hv.bias.float())
                + self.ta_vet(et).float()
            ) * deep_h.float()[..., None]
            cv = F.linear(Cn.float(), self.ta_cv.weight.float(), self.ta_cv.bias.float()) * c_ok.float()[..., None]

            pooled = torch.einsum("bmhn,bhnv->bmnv", attn, hv.view(B, H, self.nh, self.dv))
            prod = pooled * cv.view(B, M, self.nh, self.dv)
            ta_in = torch.cat([pooled.flatten(2), prod.flatten(2), ssoft, prod.sum(dim=-1)], dim=-1)
            ta_in = self.ta_norm(ta_in) * has_deep[..., None]
            h1 = F.silu(F.linear(ta_in, self.ta_fc1.weight.float(), self.ta_fc1.bias.float()))
            out = F.linear(h1, self.ta_fc2.weight.float(), self.ta_fc2.bias.float()) * has_deep[..., None]
        return out

    def forward(
        self,
        x: Tensor,
        batch: Mapping[str, Any],
        enc_ctx: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if enc_ctx is None:
            cm = batch["cm"].bool()
            return torch.zeros_like(x) * cm[..., None].to(x.dtype), None

        cm = enc_ctx["cm"].bool()
        cm_f = cm.float()[..., None]
        sc = self._compute_scalars_fp32(enc_ctx)
        with fp32_autocast_disabled(x):
            h_sc = F.silu(
                F.linear(
                    self.sc_norm(sc),
                    self.sc_fc1.weight.float(),
                    self.sc_fc1.bias.float(),
                )
            )
            dx_sc = F.linear(h_sc, self.sc_fc2.weight.float(), self.sc_fc2.bias.float())
            dx_ta = self._deep_target_attn(enc_ctx)
            dx = (dx_sc + dx_ta) * cm_f
        return dx.to(x.dtype), None


__all__ = ["DEEP_HIST_SCALAR_DIM", "DeepHist256InputModule"]
