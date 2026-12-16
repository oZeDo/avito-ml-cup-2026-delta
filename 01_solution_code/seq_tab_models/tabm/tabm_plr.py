"""TabM-PLR Backbone, BatchEnsemble Linear, Masked O(M) Set Context, I-14 Behavioral History, and FP32 Head.

Registered dynamically into ``ranker_core.models.backbones.ARCHITECTURES`` as ``"tabm_plr"``
at import time with zero modifications to ``01_solution_code/ranker_core``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as torch_ckpt

from .plr import (
    D_SKIP,
    DEFAULT_PLR_BINS,
    DEFAULT_PLR_DIM,
    PiecewiseLinearEmbeddings,
    TabMFeatureSchema,
    active_beh_configs,
    apply_canonical_input_masks,
    canonical_extra_configs,
    describe_tabm_feature_schema,
    ensure_seq_tab_paths,
    extract_tabm_continuous_features,
    extract_tabm_v2_signals,
)
from .specops import (
    MoonshotPosBiasStop,  # noqa: F401 - registers "moonshot_stop" in POS_BIASES
    POP_LIGHT_DROP_BLOCKS_DEFAULT,
    POP_LIGHT_DROP_FS_PREFIXES_DEFAULT,
    compact_history_sl_v2,
    extract_xp_3_features,
    resolve_pop_light_caus_indices,
)

ensure_seq_tab_paths()

from ranker_core.core.config import BehManifoldConfig, ExperimentConfig  # noqa: E402
from ranker_core.core.types import ContractViolationError  # noqa: E402
from ranker_core.models.backbones import ARCHITECTURES, BackboneOutput, BaseBackbone  # noqa: E402
from ranker_core.models.head import ModelOutput, RankerModel  # noqa: E402
from ranker_core.models.inputs import CausalTabularEncoder, InputEncoder  # noqa: E402
from ranker_core.models.layers import FP32LayerNorm, FP32Linear, RMSNorm, fp32_autocast_disabled  # noqa: E402


@dataclass
class TabMBackboneOutput(BackboneOutput):
    """Backbone output carrying ensemble-mean ``xo``, per-member ``member_h``, and ``x_skip``."""

    member_h: Optional[torch.Tensor] = None
    x_skip: Optional[torch.Tensor] = None


@dataclass
class TabMModelOutput(ModelOutput):
    """Model output exposing independent ``k=32`` member logits alongside mean ``score``."""

    member_scores: Optional[torch.Tensor] = None


class BehHistoryInjector(nn.Module):
    """I-14: 100% O(d) orthogonal-invariant behavioral history rescue into TabM stem.

    Why: behavioral SVD tables across regimes (`beh_tr_d0_4`, `beh_tr_d0_8`, `beh_val_G`,
    `beh_val_P`, `beh_test`) run independent `eigh()` decompositions with arbitrary unaligned
    orthogonal bases ``Q in O(d)``. Projecting raw ``hb`` or ``cb`` coordinates learns
    regime-specific axes that turn into noise on validation/test.

    Instead, this injector consumes ONLY:
      1. 12 O(d)-invariant behavioral inner-product / L2-norm / cold-ID missing-history
         dot-product rescue statistics per manifold (invariant under ``v -> Q v``).
      2. Behavioral-similarity softmax pooling of aligned ``R^{d_enc}`` content history
         vectors ``enc.ctx["xh"]`` weighted by learnable temperature ``tau_emb`` and recency.

    Zero-initializes ``out_zero`` so step-0 predictions match a baseline without I-14 while
    preserving full DDP graph connectivity (including when ``H == 0``).
    """

    N_INVARIANT_SCALARS: int = 12

    def __init__(
        self,
        beh_configs: Sequence[BehManifoldConfig],
        *,
        d_enc: int = 256,
        d_tabm: int = 512,
        d_hid: int = 128,
    ) -> None:
        super().__init__()
        self.beh_configs = tuple(beh_configs)
        self.d_enc = int(d_enc)
        self.d_tabm = int(d_tabm)
        self.d_hid = int(d_hid)
        self.k_beh = len(self.beh_configs)

        if self.k_beh > 0:
            in_dim = self.N_INVARIANT_SCALARS + self.d_enc
            # Learnable softmax sharpness per manifold (`_emb` -> AdamW wd=0.0).
            self.tau_emb = nn.Parameter(torch.full((self.k_beh,), 4.0, dtype=torch.float32))
            self.proj_list = nn.ModuleList(
                [nn.Linear(in_dim, self.d_hid, bias=False) for _ in self.beh_configs]
            )
            self.out_zero = nn.Linear(self.k_beh * self.d_hid, self.d_tabm, bias=False)
            nn.init.zeros_(self.out_zero.weight)
        else:
            self.register_parameter("tau_emb", None)
            self.proj_list = nn.ModuleList()
            self.out_zero = None

    def forward(
        self,
        batch: Mapping[str, Any],
        enc: Any,
        cm: torch.Tensor,
    ) -> torch.Tensor:
        b, m = cm.shape
        dev = cm.device
        out_dtype = enc.x.dtype

        if self.k_beh == 0 or self.out_zero is None:
            return torch.zeros((b, m, self.d_tabm), dtype=out_dtype, device=dev)

        hm = enc.ctx["hm"].bool()
        h_len = int(hm.shape[1]) if hm.ndim == 2 else 0
        beh_ctx_list = enc.ctx.get("beh_per_manifold") or []
        beh_batch = batch.get("beh")

        # Keep every parameter strictly inside the autograd graph even when H == 0 for DDP safety.
        if h_len == 0 or not isinstance(beh_batch, (list, tuple)) or len(beh_ctx_list) < self.k_beh:
            zero_in = torch.zeros(
                (b, m, self.k_beh * self.d_hid),
                dtype=self.out_zero.weight.dtype,
                device=dev,
            )
            tau_dummy = self.tau_emb.sum() if self.tau_emb is not None else zero_in.sum() * 0.0
            dummy = 0.0 * (tau_dummy + sum(p.sum() for p in self.proj_list.parameters()))
            return (self.out_zero(zero_in) * 0.0 + dummy.to(dtype=out_dtype)).to(dtype=out_dtype)

        h_ok_raw = enc.ctx.get("h_ok")
        h_ok = (h_ok_raw.bool() & hm) if torch.is_tensor(h_ok_raw) else torch.zeros_like(hm)
        xh_raw = enc.ctx.get("xh")
        if (
            torch.is_tensor(xh_raw)
            and xh_raw.shape[:2] == (b, h_len)
            and int(xh_raw.shape[-1]) == self.d_enc
        ):
            xh_base = torch.nan_to_num(xh_raw.float(), nan=0.0, posinf=0.0, neginf=0.0)
        else:
            xh_base = torch.zeros((b, h_len, self.d_enc), dtype=torch.float32, device=dev)

        hids: List[torch.Tensor] = []
        cm_f = cm.float()
        cm_3d = cm_f.unsqueeze(-1)
        pos_idx = torch.arange(h_len, device=dev, dtype=torch.float32)
        w_rec = torch.exp(-pos_idx / 8.0).view(1, h_len, 1)
        pos_decay = (pos_idx / 32.0).view(1, 1, h_len)

        for i in range(self.k_beh):
            bctx = beh_ctx_list[i]
            braw = beh_batch[i]
            bm_i = self.beh_configs[i]
            hb = braw["hb"]
            cb = braw["cb"]

            # Synchronize directly to BehavioralEncoder post-dropout hb_ok/cb_ok (mask-sync invariant).
            hb_ok_m = hm & bctx["hb_ok"].bool()
            cb_ok_m = cm & bctx["cb_ok"].bool()

            hb_fin = hb_ok_m & torch.isfinite(hb).all(dim=-1)
            cb_fin = cb_ok_m & torch.isfinite(cb).all(dim=-1)
            hb_safe = torch.nan_to_num(hb.float(), nan=0.0, posinf=0.0, neginf=0.0) * hb_fin.unsqueeze(-1).float()
            cb_safe = torch.nan_to_num(cb.float(), nan=0.0, posinf=0.0, neginf=0.0) * cb_fin.unsqueeze(-1).float()
            cb_f = cb_fin.float()

            has_hb = hb_fin.any(dim=1, keepdim=True).float()  # [B, 1]
            cnt_all = hb_fin.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            pool_mean = (hb_safe.sum(dim=1) / cnt_all) * has_hb  # [B, D]

            # Recency-weighted behavioral profile (index 0 is newest).
            w_rec_m = w_rec * hb_fin.unsqueeze(-1).float()
            pool_rec = (hb_safe * w_rec_m).sum(dim=1) / w_rec_m.sum(dim=1).clamp(min=1e-6)
            pool_rec = pool_rec * has_hb  # [B, D]

            if h_len > 16:
                hb_deep = hb_fin[:, 16:]
                has_deep = hb_deep.any(dim=1, keepdim=True).float()
                cnt_deep = hb_deep.float().sum(dim=1, keepdim=True).clamp(min=1.0)
                pool_deep = (hb_safe[:, 16:, :].sum(dim=1) / cnt_deep) * has_deep
            else:
                has_deep = torch.zeros((b, 1), dtype=torch.float32, device=dev)
                pool_deep = torch.zeros_like(pool_mean)

            # Cold/missing-ID history tokens rescued via behavioral inner products (h_emb == -1 & hb_fin).
            hb_miss_fin = hb_fin & (~h_ok)  # [B, H]
            has_miss_hb = hb_miss_fin.any(dim=1, keepdim=True).float()
            w_miss_m = w_rec * hb_miss_fin.unsqueeze(-1).float()
            pool_miss_rec = (hb_safe * w_miss_m).sum(dim=1) / w_miss_m.sum(dim=1).clamp(min=1e-6)
            pool_miss_rec = pool_miss_rec * has_miss_hb  # [B, D]

            # 1) O(d)-invariant dot products and L2 norms (zeroed cleanly when missing).
            dot_cb_mean = torch.bmm(cb_safe, pool_mean.unsqueeze(-1)).squeeze(-1) * cb_f * has_hb
            dot_cb_rec = torch.bmm(cb_safe, pool_rec.unsqueeze(-1)).squeeze(-1) * cb_f * has_hb
            dot_cb_deep = torch.bmm(cb_safe, pool_deep.unsqueeze(-1)).squeeze(-1) * cb_f * has_deep
            dot_cb_miss_rec = torch.bmm(cb_safe, pool_miss_rec.unsqueeze(-1)).squeeze(-1) * cb_f * has_miss_hb

            norm_mean = (
                torch.sqrt((pool_mean * pool_mean).sum(dim=-1, keepdim=True).clamp(min=0.0) + 1e-12) * has_hb
            ).expand(b, m) * cm_f
            norm_rec = (
                torch.sqrt((pool_rec * pool_rec).sum(dim=-1, keepdim=True).clamp(min=0.0) + 1e-12) * has_hb
            ).expand(b, m) * cm_f
            norm_deep = (
                torch.sqrt((pool_deep * pool_deep).sum(dim=-1, keepdim=True).clamp(min=0.0) + 1e-12) * has_deep
            ).expand(b, m) * cm_f

            dot_mean_rec = ((pool_mean * pool_rec).sum(dim=-1, keepdim=True) * has_hb).expand(b, m) * cm_f
            dot_rec_deep = ((pool_rec * pool_deep).sum(dim=-1, keepdim=True) * has_deep).expand(b, m) * cm_f

            # Pairwise missing-history Gram inner products.
            if not bool(getattr(bm_i, "same_cat_only", False)) and torch.is_tensor(bctx.get("sim_ch")):
                s_ch_all = torch.nan_to_num(bctx["sim_ch"].float(), nan=0.0, posinf=0.0, neginf=0.0)
            else:
                s_ch_all = torch.bmm(cb_safe, hb_safe.transpose(1, 2))  # [B, M, H]
            miss_pair_m = cb_fin.unsqueeze(-1) & hb_miss_fin.unsqueeze(1)  # [B, M, H]
            has_miss_pair = miss_pair_m.any(dim=-1)  # [B, M]
            s_miss_masked = s_ch_all.masked_fill(~miss_pair_m, -1e9)
            s_miss_max = torch.where(
                has_miss_pair,
                s_miss_masked.max(dim=-1).values,
                torch.zeros_like(dot_cb_mean),
            ) * cb_f
            miss_pair_f = miss_pair_m.float()
            miss_cnt_m = miss_pair_f.sum(dim=-1).clamp(min=1.0)
            s_miss_mean = ((s_ch_all * miss_pair_f).sum(dim=-1) / miss_cnt_m) * has_miss_pair.float()
            log1p_miss_cnt = torch.log1p(miss_pair_f.sum(dim=-1)) * has_miss_pair.float()

            scalars_i = torch.stack(
                [
                    dot_cb_mean,
                    dot_cb_rec,
                    dot_cb_deep,
                    norm_mean,
                    norm_rec,
                    norm_deep,
                    dot_mean_rec,
                    dot_rec_deep,
                    dot_cb_miss_rec,
                    s_miss_max,
                    s_miss_mean,
                    log1p_miss_cnt,
                ],
                dim=-1,
            ) * cm_3d  # [B, M, 12]

            # 2) O(d)-invariant aligned content-space pooling over behaviorally-matched history tokens.
            sim_ch = torch.nan_to_num(bctx["sim_ch"].float(), nan=0.0, posinf=0.0, neginf=0.0)
            attn_valid = cb_fin.unsqueeze(-1) & hb_fin.unsqueeze(1)  # [B, M, H]
            has_pair = attn_valid.any(dim=-1, keepdim=True).float()
            tau_i = F.softplus(self.tau_emb[i]).clamp(min=0.5, max=20.0)
            logits = (sim_ch * tau_i - pos_decay).masked_fill(~attn_valid, -1e9)
            w_mh = torch.softmax(logits, dim=-1) * has_pair
            xh_safe = xh_base * hb_fin.unsqueeze(-1).float()
            h_match = torch.bmm(w_mh, xh_safe) * cb_f.unsqueeze(-1)  # [B, M, d_enc]

            feat_i = torch.cat([scalars_i, h_match], dim=-1) * cm_3d
            h_i = F.silu(self.proj_list[i](feat_i.to(dtype=self.proj_list[i].weight.dtype))) * cm_3d
            hids.append(h_i)

        cat_hid = torch.cat(hids, dim=-1)
        out = self.out_zero(cat_hid.to(dtype=self.out_zero.weight.dtype)) * cm_3d.to(dtype=self.out_zero.weight.dtype)
        return out.to(dtype=out_dtype)


class ProcrustesBehCoordBranch(nn.Module):
    """Non-vacuous coordinate projection for Procrustes-aligned behavioral embeddings (strict ``cb_ok``/``hb_ok`` gated).

    Consumes ONLY selected aligned manifold(s) (default `(0,)` = ``beh1`` 64d which passed the
    `>= 0.85` 50/50 held-out Procrustes gate at `med 0.884–0.928`). Uses purely feed-centered
    warm coordinate signals ``[cb_ctr, cb_ctr * pool_rec]`` with ``bias=False`` and zero-initialized
    ``out_zero`` so ``d <= 4`` OOV, ``~cb_ok`` cold items, and 1-warm-candidate feeds all yield
    exact ``0.0`` (zero warm-vs-cold constant bias against 71% -> 61% val->test coverage decay).
    """

    def __init__(
        self,
        beh_configs: Sequence[BehManifoldConfig],
        *,
        coord_indices: Sequence[int] = (0,),
        allowed_manifolds: Optional[Sequence[str]] = None,
        d_tabm: int = 512,
        d_hid: int = 128,
    ) -> None:
        super().__init__()
        all_cfgs = tuple(beh_configs)
        sel: List[Tuple[int, BehManifoldConfig]] = []
        if allowed_manifolds is not None:
            allowed_set = {str(x) for x in allowed_manifolds}
            for ii, bm in enumerate(all_cfgs):
                if bm.name in allowed_set:
                    sel.append((ii, bm))
        else:
            for idx in coord_indices:
                ii = int(idx)
                if 0 <= ii < len(all_cfgs):
                    sel.append((ii, all_cfgs[ii]))
        self.selected: Tuple[Tuple[int, BehManifoldConfig], ...] = tuple(sel)
        self.d_tabm = int(d_tabm)
        self.d_hid = int(d_hid)
        self.n_sel = len(self.selected)

        if self.n_sel > 0:
            # Purely feed-centered coordinate signals: [cb_ctr, cb_ctr * pool_rec] (zero warm-vs-cold constant offset).
            self.proj_list = nn.ModuleList(
                [nn.Linear(2 * int(bm.dim), self.d_hid, bias=False) for _, bm in self.selected]
            )
            self.out_zero = nn.Linear(self.n_sel * self.d_hid, self.d_tabm, bias=False)
            nn.init.zeros_(self.out_zero.weight)
        else:
            self.proj_list = nn.ModuleList()
            self.out_zero = None

    def forward(
        self,
        batch: Mapping[str, Any],
        enc: Any,
        cm: torch.Tensor,
    ) -> torch.Tensor:
        b, m = cm.shape
        dev = cm.device
        out_dtype = enc.x.dtype

        if self.n_sel == 0 or self.out_zero is None:
            return torch.zeros((b, m, self.d_tabm), dtype=out_dtype, device=dev)

        hm = enc.ctx["hm"].bool()
        h_len = int(hm.shape[1]) if hm.ndim == 2 else 0
        beh_ctx_list = enc.ctx.get("beh_per_manifold") or []
        beh_batch = batch.get("beh")
        max_req_idx = max(idx for idx, _ in self.selected)
        if not isinstance(beh_batch, (list, tuple)) or len(beh_batch) <= max_req_idx or len(beh_ctx_list) <= max_req_idx:
            zero_in = torch.zeros((b, m, self.n_sel * self.d_hid), dtype=self.out_zero.weight.dtype, device=dev)
            dummy = 0.0 * sum(p.sum() for p in self.proj_list.parameters())
            return (self.out_zero(zero_in) * 0.0 + dummy.to(dtype=out_dtype)).to(dtype=out_dtype)

        hids: List[torch.Tensor] = []
        cm_3d = cm.unsqueeze(-1).float()
        if h_len > 0:
            w_rec = torch.exp(-torch.arange(h_len, device=dev, dtype=torch.float32) / 8.0).view(1, h_len, 1)
        else:
            w_rec = None

        for j, (i, bm) in enumerate(self.selected):
            dim_i = int(bm.dim)
            bctx = beh_ctx_list[i]
            braw = beh_batch[i]
            cb = braw["cb"]
            cb_ok_m = cm & bctx["cb_ok"].bool()
            cb_fin = cb_ok_m & torch.isfinite(cb).all(dim=-1)
            cb_fin_f = cb_fin.unsqueeze(-1).float()
            cb_safe = torch.where(
                cb_fin.unsqueeze(-1),
                torch.nan_to_num(cb.float(), nan=0.0, posinf=0.0, neginf=0.0),
                torch.zeros((b, m, dim_i), dtype=torch.float32, device=dev),
            )

            # Cold-safe feed centering across warm candidates prevents 71% -> 61% val->test warm decay mean shifts (stability invariant).
            n_cb_ok = cb_fin.float().sum(dim=1, keepdim=True).unsqueeze(-1).clamp(min=1.0)
            has_cb_ok = cb_fin.any(dim=1, keepdim=True).unsqueeze(-1).float()
            cb_feed_mean = (cb_safe.sum(dim=1, keepdim=True) / n_cb_ok) * has_cb_ok
            cb_ctr = (cb_safe - cb_feed_mean) * cb_fin_f

            if h_len > 0 and w_rec is not None:
                hb = braw["hb"]
                hb_ok_m = hm & bctx["hb_ok"].bool()
                hb_fin = hb_ok_m & torch.isfinite(hb).all(dim=-1)
                hb_safe = torch.where(
                    hb_fin.unsqueeze(-1),
                    torch.nan_to_num(hb.float(), nan=0.0, posinf=0.0, neginf=0.0),
                    torch.zeros((b, h_len, dim_i), dtype=torch.float32, device=dev),
                )
                has_hb = hb_fin.any(dim=1, keepdim=True).float()
                w_rec_m = w_rec * hb_fin.unsqueeze(-1).float()
                pool_rec = ((hb_safe * w_rec_m).sum(dim=1) / w_rec_m.sum(dim=1).clamp(min=1e-6)) * has_hb
            else:
                has_hb = torch.zeros((b, 1), dtype=torch.float32, device=dev)
                pool_rec = torch.zeros((b, dim_i), dtype=torch.float32, device=dev)

            # Gate strictly on cb_ctr & has_hb so d<=4 OOV, ~cb_ok cold items, and 1-warm-candidate feeds
            # all produce exact 0.0 (zero history bleed and zero warm-vs-cold constant PSI offset).
            has_hb_3d = has_hb.unsqueeze(1) * cb_fin_f
            pool_rec_3d = pool_rec.unsqueeze(1)
            cb_inter_ctr = (cb_ctr * pool_rec_3d) * has_hb_3d

            feat_j = torch.cat(
                [
                    cb_ctr,
                    cb_inter_ctr,
                ],
                dim=-1,
            ) * cm_3d
            h_j = F.silu(self.proj_list[j](feat_j.to(dtype=self.proj_list[j].weight.dtype))) * cm_3d
            hids.append(h_j)

        cat_hid = torch.cat(hids, dim=-1)
        out = self.out_zero(cat_hid.to(dtype=self.out_zero.weight.dtype)) * cm_3d.to(dtype=self.out_zero.weight.dtype)
        return out.to(dtype=out_dtype)


class BatchEnsembleLinear(nn.Module):
    """Vectorized Rank-1 Factorized BatchEnsemble Linear layer for ``k`` ensemble heads.

    Parameter names ``r_emb``, ``s_emb``, ``bias_emb`` deliberately end with ``_emb`` so
    all rank-1 adapters stay in AdamW (``wd=0.0``), while ``weight`` ``[out, in]`` enters Muon.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        k: int = 32,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.k = int(k)

        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))

        r_sign = (torch.randint(0, 2, (self.k, self.in_features)) * 2 - 1).float()
        s_sign = (torch.randint(0, 2, (self.k, self.out_features)) * 2 - 1).float()
        self.r_emb = nn.Parameter(r_sign)
        self.s_emb = nn.Parameter(s_sign)
        self.bias_emb = nn.Parameter(torch.zeros(self.k, self.out_features)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform ``x: [B, k, M, in_features]`` -> ``[B, k, M, out_features]``."""
        if x.ndim != 4 or x.shape[1] != self.k or x.shape[-1] != self.in_features:
            raise ContractViolationError(
                f"BatchEnsembleLinear expected [B, {self.k}, M, {self.in_features}], got {tuple(x.shape)}"
            )
        r = self.r_emb.view(1, self.k, 1, self.in_features).to(dtype=x.dtype)
        s = self.s_emb.view(1, self.k, 1, self.out_features).to(dtype=x.dtype)
        y = F.linear(x * r, self.weight.to(dtype=x.dtype)) * s
        if self.bias_emb is not None:
            y = y + self.bias_emb.view(1, self.k, 1, self.out_features).to(dtype=x.dtype)
        return y


class MaskedSetContext(nn.Module):
    """``O(M)`` permutation-equivariant masked set context across candidates (0% Self-Attention)."""

    def __init__(self, d_tabm: int = 512, d_ctx: int = 64) -> None:
        super().__init__()
        self.d_tabm = int(d_tabm)
        self.d_ctx = int(d_ctx)
        self.ctx_down = nn.Linear(self.d_tabm, self.d_ctx, bias=True)
        self.ctx_out = nn.Linear(4 * self.d_ctx, self.d_tabm, bias=False)
        nn.init.zeros_(self.ctx_out.weight)

    def forward(self, h: torch.Tensor, cm: torch.Tensor) -> torch.Tensor:
        """Compute zero-pad-safe ``[B, k, M, d_tabm]`` context update over valid ``cm [B, M]``."""
        b, k, m, _ = h.shape
        cm_bool_4d = cm.bool().view(b, 1, m, 1)
        cm_4d = cm_bool_4d.float()

        h_masked = h * cm_4d.to(dtype=h.dtype)
        u = self.ctx_down(h_masked) * cm_4d.to(dtype=h.dtype)

        with fp32_autocast_disabled(h):
            u_f = u.float() * cm_4d
            cnt = cm_4d.sum(dim=2, keepdim=True).clamp(min=1.0)
            has_any = cm_bool_4d.any(dim=2, keepdim=True)

            u_mean = torch.where(has_any, u_f.sum(dim=2, keepdim=True) / cnt, torch.zeros((b, k, 1, self.d_ctx), device=u_f.device))
            diff_sq = ((u_f - u_mean) ** 2) * cm_4d
            u_std = torch.where(
                has_any,
                torch.sqrt(diff_sq.sum(dim=2, keepdim=True) / cnt + 1e-6),
                torch.zeros_like(u_mean),
            )

            # Use -1e9 + explicit torch.where(has_any, ...) so ~cm padding never wins max() (stability invariant).
            u_neg = u_f.masked_fill(~cm_bool_4d, -1e9)
            u_max_raw = u_neg.max(dim=2, keepdim=True).values
            u_max = torch.where(has_any, u_max_raw, torch.zeros_like(u_max_raw))

            u_rel = ((u_f - u_mean) / (u_std + 1e-4)).clamp(-10.0, 10.0) * cm_4d
            stats_4d = torch.cat(
                [
                    u_mean.expand(b, k, m, self.d_ctx),
                    u_std.expand(b, k, m, self.d_ctx),
                    u_max.expand(b, k, m, self.d_ctx),
                    u_rel,
                ],
                dim=-1,
            )

        hid = F.silu(stats_4d.to(dtype=h.dtype)) * cm_4d.to(dtype=h.dtype)
        out = self.ctx_out(hid) * cm_4d.to(dtype=h.dtype)
        return out


def _parse_sl_trunc_spec(spec: Any) -> Tuple[int, int]:
    """Parse ``sl_trunc_n1`` (int, [lo, hi], '100,109', or None/0) enforcing ``<= 115`` S-config cap."""
    if spec is None or isinstance(spec, bool):
        return 0, 0
    if isinstance(spec, (int, float)):
        v = int(spec)
        if v <= 0:
            return 0, 0
        if v > 115:
            raise ContractViolationError(f"sl_trunc_n1={v} exceeds S-config ceiling 115")
        return v, v
    if isinstance(spec, str):
        s = spec.strip()
        if not s or s == "0":
            return 0, 0
        if "," in s:
            a, b = s.split(",", 1)
            lo, hi = int(a.strip()), int(b.strip())
        else:
            lo = hi = int(s)
    elif isinstance(spec, (list, tuple)):
        if len(spec) == 0:
            return 0, 0
        if len(spec) == 1:
            lo = hi = int(spec[0])
        elif len(spec) == 2:
            lo, hi = int(spec[0]), int(spec[1])
        else:
            raise ContractViolationError(f"sl_trunc_n1 sequence must have 1 or 2 ints, got {spec!r}")
    else:
        raise ContractViolationError(f"Unsupported sl_trunc_n1 type: {type(spec).__name__}")
    if lo == 0 and hi == 0:
        return 0, 0
    if not (1 <= lo <= hi <= 115):
        raise ContractViolationError(f"sl_trunc_n1={(lo, hi)} must satisfy 1 <= lo <= hi <= 115")
    return lo, hi


@ARCHITECTURES.register("tabm_plr", overwrite=True)
class TabMPLRBackbone(BaseBackbone):
    """Full-data listwise TabM-PLR backbone (`4x BatchEnsembleLinear(512, 512, k=32)` + `O(M)` SetContext)."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        extra_dims: Optional[Mapping[str, int]] = None,
        caus_schema: Optional[Mapping[str, Any]] = None,
        encoder: Optional[nn.Module] = None,
        **backbone_kwargs: Any,
    ) -> None:
        super().__init__(config)
        kw = dict(config.model.custom_backbone_kwargs or {})
        kw.update(backbone_kwargs)

        self.d_enc = int(config.model.d)
        self.d_tabm = int(kw.get("d_tabm", 512))
        self.k = int(kw.get("k", kw.get("n_ensembles", 32)))
        self.n_blocks = int(kw.get("n_blocks", 4))
        self.n_bins = int(kw.get("n_bins", DEFAULT_PLR_BINS))
        self.d_e = int(kw.get("d_e", DEFAULT_PLR_DIM))
        self.d_ctx = int(kw.get("d_ctx", 64))
        self.drop = float(kw.get("drop", config.model.drop))
        self.use_beh_history = bool(kw.get("use_beh_history", True))
        self.use_c_side = bool(kw.get("use_c_side", False))
        self.quantiles_path = str(kw.get("quantiles_path", "")).strip()
        self.require_quantiles = bool(kw.get("require_quantiles", False))
        self.use_v2_signals = bool(kw.get("use_v2_signals", False))
        self.grad_ckpt = bool(kw.get("grad_ckpt", config.model.grad_ckpt))
        proc_q_str = str(kw.get("procrustes_q_path", "")).strip()
        self.use_procrustes_coords = bool(kw.get("use_procrustes_coords", bool(proc_q_str)))
        self.procrustes_coord_manifolds: Tuple[int, ...] = tuple(
            int(i) for i in kw.get("procrustes_coord_manifolds", (0,))
        )
        raw_pm = kw.get("procrustes_manifolds", None)
        self.procrustes_manifolds: Optional[Tuple[str, ...]] = (
            tuple(str(x) for x in raw_pm) if raw_pm is not None else None
        )
        self.sl_lo_cap, self.sl_hi_cap = _parse_sl_trunc_spec(kw.get("sl_trunc_n1", 0))
        self.sl_long_th = int(kw.get("sl_long_th", 116))
        self.use_pop_light = bool(kw.get("use_pop_light", False))
        self.pop_light_blocks: Tuple[str, ...] = tuple(
            str(x) for x in kw.get("pop_light_blocks", POP_LIGHT_DROP_BLOCKS_DEFAULT)
        )
        self.pop_light_fs_prefixes: Tuple[str, ...] = tuple(
            str(x) for x in kw.get("pop_light_fs_prefixes", POP_LIGHT_DROP_FS_PREFIXES_DEFAULT)
        )
        self.use_xp_imp = bool(kw.get("use_xp_imp", False))
        self.require_xp_imp = bool(kw.get("require_xp_imp", False))

        if (not self.use_c_side) and config.causal.enabled and config.causal.chead:
            raise ContractViolationError(
                "[strict contract] TabM-PLR runs with use_c_side=False; set causal.chead=False so "
                "CausalTabularEncoder.c_hw does not become an unused dead parameter."
            )

        caus_dim_arg: Optional[int] = None
        if caus_schema is not None:
            if "caus_dim" in caus_schema:
                caus_dim_arg = int(caus_schema["caus_dim"])
            elif "dim" in caus_schema:
                caus_dim_arg = int(caus_schema["dim"])
        self.schema: TabMFeatureSchema = describe_tabm_feature_schema(
            config,
            caus_dim=caus_dim_arg,
            extra_dims=extra_dims,
        )

        # Extract deterministic causal drop indices as lightweight buffers (100% deepcopy/EMA/DDP safe).
        ce_src = getattr(encoder, "caus_enc", None) if encoder is not None else None
        if ce_src is None and config.causal.enabled and self.schema.caus_dim > 0:
            ce_src = CausalTabularEncoder(
                self.schema.caus_dim,
                8,
                config.causal,
                caus_schema=caus_schema,
            )
        if ce_src is not None:
            bd_idx = ce_src.bd_always_idx.detach().clone().to(dtype=torch.long)
            prv_idx = ce_src.prv_drop_idx.detach().clone().to(dtype=torch.long)
            self.bd_block_spans: Tuple[Tuple[int, int], ...] = tuple(
                (int(s), int(e)) for s, e in getattr(ce_src, "bd_block_spans", ())
            )
            self.prv_drop_mode: str = str(getattr(ce_src, "prv_drop_mode", config.causal.prv_drop_mode))
            self.f5n_dt_idx: int = int(getattr(ce_src, "f5n_dt_idx", -1))
        else:
            bd_idx = torch.zeros((0,), dtype=torch.long)
            prv_idx = torch.zeros((0,), dtype=torch.long)
            self.bd_block_spans = ()
            self.prv_drop_mode = str(config.causal.prv_drop_mode)
            self.f5n_dt_idx = -1
        self.register_buffer("caus_bd_always_idx", bd_idx)
        self.register_buffer("caus_prv_drop_idx", prv_idx)
        if self.use_pop_light and self.schema.caus_dim > 0 and config.causal.enabled:
            pop_list = resolve_pop_light_caus_indices(
                caus_schema,
                caus_dim=self.schema.caus_dim,
                drop_blocks=self.pop_light_blocks,
                drop_fs_prefixes=self.pop_light_fs_prefixes,
            )
            pop_idx = torch.tensor(pop_list, dtype=torch.long)
        else:
            pop_idx = torch.zeros((0,), dtype=torch.long)
        self.register_buffer("caus_pop_light_idx", pop_idx, persistent=bool(self.use_pop_light))

        if self.quantiles_path:
            self.plr = PiecewiseLinearEmbeddings.from_npz(
                self.quantiles_path,
                expected_schema=self.schema,
                expected_user_fold=config.data.user_fold,
                expected_bins=self.n_bins,
                d_e=self.d_e,
            )
        else:
            if self.require_quantiles:
                raise ContractViolationError(
                    "TabMPLRBackbone require_quantiles=True requires custom_backbone_kwargs['quantiles_path']"
                )
            self.plr = PiecewiseLinearEmbeddings(
                self.schema.n_plr,
                n_bins=self.n_bins,
                d_e=self.d_e,
                schema=self.schema,
                user_fold=config.data.user_fold,
            )

        # Stem projections (`proj_enc`, `proj_mem` -> Muon; `proj_plr` & `proj_skip` -> AdamW wd=0.02 per stability invariant).
        self.proj_enc = nn.Linear(self.d_enc, self.d_tabm, bias=False)
        self.proj_mem = nn.Linear(2 * self.d_enc, self.d_tabm, bias=False)
        self.proj_plr = nn.Linear(self.plr.out_dim, self.d_tabm, bias=False)
        self.proj_skip = nn.Linear(D_SKIP, self.d_tabm, bias=False)
        if self.use_v2_signals:
            self.proj_v2_net: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(4, 32),
                nn.SiLU(),
                nn.Linear(32, self.d_tabm, bias=False),
            )
            nn.init.normal_(self.proj_v2_net[2].weight, mean=0.0, std=0.02)
        else:
            self.proj_v2_net = None
        if self.use_xp_imp:
            self.xp_norm: Optional[nn.LayerNorm] = nn.LayerNorm(3)
            self.proj_xp: Optional[nn.Linear] = nn.Linear(3, self.d_tabm, bias=False)
            nn.init.normal_(self.proj_xp.weight, mean=0.0, std=0.02)
        else:
            self.xp_norm = None
            self.proj_xp = None
        self.stem_norm = RMSNorm(self.d_tabm)

        beh_cfgs = active_beh_configs(config)
        self.beh_hist: Optional[BehHistoryInjector] = (
            BehHistoryInjector(
                beh_cfgs,
                d_enc=self.d_enc,
                d_tabm=self.d_tabm,
                d_hid=int(kw.get("beh_d_hid", 128)),
            )
            if (self.use_beh_history and len(beh_cfgs) > 0)
            else None
        )
        self.proj_proc_beh: Optional[ProcrustesBehCoordBranch] = (
            ProcrustesBehCoordBranch(
                beh_cfgs,
                coord_indices=self.procrustes_coord_manifolds,
                allowed_manifolds=self.procrustes_manifolds,
                d_tabm=self.d_tabm,
                d_hid=int(kw.get("proc_d_hid", 128)),
            )
            if (self.use_procrustes_coords and len(beh_cfgs) > 0)
            else None
        )

        self.block_norms = nn.ModuleList([RMSNorm(self.d_tabm) for _ in range(self.n_blocks)])
        self.be_blocks = nn.ModuleList(
            [BatchEnsembleLinear(self.d_tabm, self.d_tabm, k=self.k, bias=True) for _ in range(self.n_blocks)]
        )
        self.set_contexts = nn.ModuleList(
            [MaskedSetContext(d_tabm=self.d_tabm, d_ctx=self.d_ctx) for _ in range(self.n_blocks)]
        )

    def attach_encoder(self, encoder: nn.Module) -> None:
        """Sync causal drop indices from parent ``InputEncoder`` (pure metadata buffers)."""
        ce_src = getattr(encoder, "caus_enc", None)
        if ce_src is not None:
            dev = self.caus_bd_always_idx.device
            self.caus_bd_always_idx = ce_src.bd_always_idx.detach().clone().to(device=dev, dtype=torch.long)
            self.caus_prv_drop_idx = ce_src.prv_drop_idx.detach().clone().to(device=dev, dtype=torch.long)
            self.bd_block_spans = tuple((int(s), int(e)) for s, e in getattr(ce_src, "bd_block_spans", ()))
            self.prv_drop_mode = str(getattr(ce_src, "prv_drop_mode", self.prv_drop_mode))
            self.f5n_dt_idx = int(getattr(ce_src, "f5n_dt_idx", self.f5n_dt_idx))

    def _causal_mask_holder(self) -> Any:
        bd = self.caus_bd_always_idx
        prv = self.caus_prv_drop_idx
        pop = self.caus_pop_light_idx
        spans = self.bd_block_spans
        mode = self.prv_drop_mode
        dt_idx = self.f5n_dt_idx

        class _CausMaskInfo:
            bd_always_idx = bd
            prv_drop_idx = prv
            pop_light_idx = pop
            bd_block_spans = spans
            prv_drop_mode = mode
            f5n_dt_idx = dt_idx

        class _Holder:
            caus_enc = _CausMaskInfo()

        return _Holder()

    def forward(self, enc: Any, batch: Mapping[str, Any]) -> TabMBackboneOutput:
        cm = enc.ctx["cm"].bool()
        cm_3d = cm.unsqueeze(-1).to(dtype=enc.x.dtype)
        cm_4d = cm[:, None, :, None].to(dtype=enc.x.dtype)

        x_tab, miss_tab, x_skip, _ = extract_tabm_continuous_features(
            batch,
            enc,
            self.config,
            schema=self.schema,
            encoder=self._causal_mask_holder(),
            training=self.training,
        )

        h_enc = self.proj_enc(enc.x) * cm_3d
        if getattr(enc, "mem", None) is not None and getattr(enc, "mpad", None) is not None:
            mem_valid = (~enc.mpad).unsqueeze(-1).to(dtype=enc.mem.dtype)
            mem_safe = enc.mem * mem_valid
            u_tok = mem_safe[:, 0, :]
            if enc.mem.shape[1] > 1:
                h_mask = mem_valid[:, 1:, :]
                h_tok = mem_safe[:, 1:, :].sum(dim=1) / h_mask.sum(dim=1).clamp(min=1.0)
            else:
                h_tok = torch.zeros_like(u_tok)
            h_mem = self.proj_mem(torch.cat([u_tok, h_tok], dim=-1)).unsqueeze(1) * cm_3d
        else:
            h_mem = 0.0
        plr_emb = self.plr(x_tab, miss_tab).to(dtype=enc.x.dtype)
        h_plr = self.proj_plr(plr_emb) * cm_3d
        h_skip = self.proj_skip(x_skip.to(dtype=enc.x.dtype)) * cm_3d

        if self.beh_hist is not None:
            h_beh = self.beh_hist(batch, enc, cm) * cm_3d
            stem_sum = h_enc + h_mem + h_plr + h_skip + h_beh
        else:
            stem_sum = h_enc + h_mem + h_plr + h_skip
        if self.proj_proc_beh is not None:
            stem_sum = stem_sum + self.proj_proc_beh(batch, enc, cm) * cm_3d
        if self.proj_v2_net is not None:
            v2_sigs = extract_tabm_v2_signals(batch, enc, cm)
            stem_sum = stem_sum + self.proj_v2_net(v2_sigs.to(dtype=enc.x.dtype)) * cm_3d
        if self.proj_xp is not None and self.xp_norm is not None:
            ef_map = batch.get("extra_feats")
            xp_raw = ef_map.get("xp_imp_c50") if isinstance(ef_map, Mapping) else None
            if xp_raw is None:
                xp_raw = batch.get("xp_imp_c50")
            if xp_raw is not None and torch.is_tensor(xp_raw) and xp_raw.ndim == 3 and xp_raw.shape[-1] == 1:
                xp_raw = xp_raw.squeeze(-1)
            if xp_raw is None:
                if self.require_xp_imp:
                    raise ContractViolationError(
                        "TabMPLRBackbone require_xp_imp=True expected batch['xp_imp_c50']"
                    )
                xp3 = torch.zeros((cm.shape[0], cm.shape[1], 3), dtype=torch.float32, device=cm.device)
            else:
                xp3 = extract_xp_3_features(xp_raw, cm)
            with fp32_autocast_disabled(cm):
                xp_n = self.xp_norm(xp3.float())
            stem_sum = stem_sum + self.proj_xp(xp_n.to(dtype=enc.x.dtype)) * cm_3d

        h0 = self.stem_norm(stem_sum) * cm_3d
        h = h0.unsqueeze(1).expand(-1, self.k, -1, -1)

        for l in range(self.n_blocks):
            def _run_block(h_in: torch.Tensor, _l: int = l) -> torch.Tensor:
                u = F.silu(self.block_norms[_l](h_in))
                u = self.be_blocks[_l](u)
                if self.drop > 0.0:
                    u = F.dropout(u, p=self.drop, training=self.training)
                h_mid = (h_in + u) * cm_4d
                return (h_mid + self.set_contexts[_l](h_mid, cm)) * cm_4d

            if self.grad_ckpt and self.training and h.requires_grad:
                h = torch_ckpt.checkpoint(_run_block, h, use_reentrant=False)
            else:
                h = _run_block(h)

        h_cand = (h.mean(dim=1) * cm_3d)
        return TabMBackboneOutput(
            xo=h_cand,
            xa=None,
            extra_losses=dict(getattr(enc, "extra_losses", {}) or {}),
            member_h=h,
            x_skip=x_skip,
        )


class TabMOutputHead(nn.Module):
    """Strict FP32 ``k=32`` independent multi-head output + ``x_skip`` + ``aux`` head.

    Subclasses ``nn.Module`` directly (not ``FP32OutputHead``) so there are zero unused
    ``d_enc`` parameters in ``state_dict`` / optimizer grad checks.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        d_tabm: int = 512,
        k: int = 32,
        d_skip: int = D_SKIP,
    ) -> None:
        super().__init__()
        self.config = config
        self.d_tabm = int(d_tabm)
        self.k = int(k)
        self.d_skip = int(d_skip)
        self.aux_n = 5 if bool(config.model.aux_x) else 2

        self.norm_o = FP32LayerNorm(self.d_tabm)
        self.out_w_emb = nn.Parameter(torch.randn(self.k, self.d_tabm) * 0.02)
        self.out_bias_emb = nn.Parameter(torch.zeros(self.k))
        self.skip_w_emb = nn.Parameter(torch.randn(self.k, self.d_skip) * 0.01)
        self.aux = FP32Linear(self.d_tabm, self.aux_n)

    def forward(
        self,
        bb: TabMBackboneOutput,
        enc: Any,
        batch: Mapping[str, Any],
    ) -> TabMModelOutput:
        if bb.member_h is None or bb.x_skip is None:
            raise ContractViolationError(
                "TabMOutputHead strictly requires TabMBackboneOutput(member_h, x_skip)"
            )
        cm = enc.ctx["cm"].bool()
        cm_3d = cm.unsqueeze(-1).float()
        cm_k = cm.unsqueeze(1).float()

        with fp32_autocast_disabled(bb.member_h):
            mh = self.norm_o(bb.member_h.float())
            h_cand = bb.xo.float()
            x_skip = bb.x_skip.float()

            w_out = self.out_w_emb.float()
            b_out = self.out_bias_emb.float().view(1, self.k, 1)
            w_skip = self.skip_w_emb.float()

            logits_h = torch.einsum("bkmd,kd->bkm", mh, w_out)
            logits_s = torch.einsum("bmd,kd->bkm", x_skip, w_skip)
            member_scores = (logits_h + logits_s + b_out) * cm_k
            score = (member_scores.mean(dim=1) * cm.float()).to(dtype=torch.float32)
            aux = (self.aux(h_cand) * cm_3d).to(dtype=torch.float32)

        return TabMModelOutput(
            score=score,
            aux=aux,
            extra_losses=dict(bb.extra_losses or {}),
            h_cand=h_cand,
            member_scores=member_scores,
        )


class SyncedRankerModel(RankerModel):
    """``RankerModel`` synchronizing ``HIV_POP_LIGHT`` (train+eval), ``SL_Hist_v2`` (train), and canonical masks."""

    def __init__(
        self,
        config: ExperimentConfig,
        encoder: InputEncoder,
        backbone: BaseBackbone,
        head: Any,
        *,
        sync_input_masks: bool = True,
    ) -> None:
        super().__init__(config, encoder, backbone, head)
        self.sync_input_masks = bool(sync_input_masks)

    def forward(self, batch: Mapping[str, Any]) -> Any:
        cur_batch: Mapping[str, Any] = batch

        # 1) HIV_POP_LIGHT Option 1 causal masking (active cleanly in BOTH train() and eval()).
        pop_idx = getattr(self.backbone, "caus_pop_light_idx", None)
        if (
            isinstance(pop_idx, torch.Tensor)
            and pop_idx.numel() > 0
            and isinstance(cur_batch.get("ca"), torch.Tensor)
        ):
            ca_t = cur_batch["ca"]
            cur_copy = dict(cur_batch)
            cur_copy["ca"] = (
                ca_t.float()
                .index_fill(-1, pop_idx.to(ca_t.device), float("nan"))
                .to(dtype=ca_t.dtype)
            )
            cur_batch = cur_copy

        if self.training:
            # 2) SL_Hist_v2 train-only compaction across core [B, H, ...] and batch["beh"] (0% eval touch).
            sl_lo = int(getattr(self.backbone, "sl_lo_cap", 0))
            sl_hi = int(getattr(self.backbone, "sl_hi_cap", 0))
            sl_long_th = int(getattr(self.backbone, "sl_long_th", 116))
            if sl_lo > 0:
                cur_batch = compact_history_sl_v2(
                    cur_batch,
                    lo_cap=sl_lo,
                    hi_cap=sl_hi,
                    long_th=sl_long_th,
                    training=True,
                )

            # 3) Synchronized stochastic dropout shared by InputEncoder and plr.py.
            if self.sync_input_masks:
                caus_enc = getattr(self.encoder, "caus_enc", None)
                cur_batch = apply_canonical_input_masks(
                    cur_batch,
                    self.config,
                    caus_enc=caus_enc,
                    training=True,
                )

        return super().forward(cur_batch)


def build_tabm_model(
    config: ExperimentConfig,
    *,
    caus_stats: Optional[Any] = None,
    caus_schema: Optional[Mapping[str, Any]] = None,
    extra_dims: Optional[Mapping[str, int]] = None,
) -> RankerModel:
    """Assemble ``RankerModel(InputEncoder, TabMPLRBackbone, TabMOutputHead)`` cleanly."""
    if config.model.arch != "tabm_plr":
        raise ContractViolationError(
            f"build_tabm_model expected config.model.arch='tabm_plr', got {config.model.arch!r}"
        )
    encoder = InputEncoder(
        config,
        caus_stats=caus_stats,
        caus_schema=caus_schema,
        extra_dims=extra_dims,
    )
    backbone = TabMPLRBackbone(
        config,
        extra_dims=extra_dims,
        caus_schema=caus_schema,
        encoder=encoder,
    )
    head = TabMOutputHead(
        config,
        d_tabm=backbone.d_tabm,
        k=backbone.k,
        d_skip=D_SKIP,
    )
    kw = dict(config.model.custom_backbone_kwargs or {})
    sync_masks = bool(kw.get("sync_input_masks", False))
    need_wrapper = sync_masks or (backbone.sl_lo_cap > 0) or bool(backbone.use_pop_light)
    if sync_masks:
        # Suppress duplicate stochastic dropout inside InputEncoder while keeping state_dict 100% identical.
        # Keep deterministic `grad_mask_rf0` intact so CausalTabularEncoder continues to zero `dx` when rf==0.
        ce = getattr(encoder, "caus_enc", None)
        if ce is not None:
            ce.bd_p = 0.0
            ce.prv_drop = 0.0
        ex_enc = getattr(encoder, "extra_enc", None)
        if ex_enc is not None:
            branches = getattr(ex_enc, "branches", None)
            branch_iter = branches.values() if hasattr(branches, "values") else (branches or ())
            for br in branch_iter:
                br.drop_feed = 0.0
                if 0.0 < float(getattr(br, "mask_cols_p", 0.0)) < 1.0:
                    br.mask_cols_p = 0.0
    if need_wrapper:
        return SyncedRankerModel(config, encoder, backbone, head, sync_input_masks=sync_masks)
    return RankerModel(config, encoder, backbone, head)


__all__ = [
    "BatchEnsembleLinear",
    "BehHistoryInjector",
    "MaskedSetContext",
    "ProcrustesBehCoordBranch",
    "SyncedRankerModel",
    "TabMBackboneOutput",
    "TabMModelOutput",
    "TabMOutputHead",
    "TabMPLRBackbone",
    "build_tabm_model",
]
