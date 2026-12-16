"""Idea plugin: cold_item_drop_v2 (I-11v2 — Post-raw_beh Coordinated Cold-Item Dropout).

Fixes the two verified confounds in I-11 v1:
  1. Preserves 100% of ``BehImputeModule`` self-supervised targets by attaching
     ``post_drop_mask`` to ``batch["beh"]`` entries (and ``batch["beh_post_drop_mask"]``)
     so ``BehavioralEncoder`` captures unmasked ``raw_beh_list`` BEFORE applying the
     coordinated candidate cold mask to ``post_beh_list`` / ``cb`` / ``cb_ok`` / ``deg_feat``.
  2. Default ``p_cand = 0.15`` paired with config ``beh.drop_row = 0.15`` shifts effective
     train (d>=5) ``beh1`` cold rate to ``0.313 + 0.687*(1 - 0.85*0.85) = 50.4%``
     (exact Private 48.6% match, vs 64.0% over-drop in v1 and 51.9% uncoordinated drop
     in vanilla P-04) while jointly masking past-history causal & P-04 extra_feats cols.
  3. Strictly ``train()``-only: ``eval()`` is a 100% bit-exact no-op (zero extra params,
     zero inference overhead, zero in-place mutation of caller tensors).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from torch import Tensor

from ranker_core.core.registry import INPUT_MODULES

# Past item-history causal columns strictly NaN (86-100%) on real cold items.
# Future f5n/f5l/f5v2-fut columns are intentionally EXCLUDED.
COLD_CAUS_NAN_COLS: Tuple[str, ...] = (
    "uk_h_mean",
    "uk_h_max",
    "uk_h_top5",
    "uk_h_cent",
    "uk_h_kern",
    "uk_hv1_mean",
    "uk_hv1_max",
    "uk_hv2_mean",
    "uk_hv2_max",
    "uk_hvo_mean",
    "uk_hvo_max",
    "uk_hd_mean",
    "uk_hd_max",
    "uk_hd_cent",
    "uk_c_mean",
    "uk_c_max",
    "uk_c_top3",
    "uk_c_cent",
    "uk_s_mean",
    "uk_s_max",
    "uk_s_top5",
    "uk_s_cent",
    "uk_kctr10",
    "uk_kctr04",
    "uk_c_m_s",
    "uk_cent_c_m_s",
    "uk_h_m_s",
    "uk_cent_h_m_s",
    "oc_first",
    "ih_et0",
    "ih_et1",
    "ih_et2",
    "ih_et3",
    "ih_et4",
    "ih_et5",
    "ih_et6",
    "ih_et7",
    "ih_es1",
    "ih_es2",
    "ih_es3",
    "ih_es4",
    "ih_es5",
    "ih_deep_share",
    "tm_h_first_d",
    "tm_h_span_d",
    "tm_h_rate",
    "tm_c_first_d",
    "tm_c_span_d",
    "tm_c_rate",
    "tm_any_first_d",
    "sym_clk_ratio",
    "sym_deep_ratio",
    "sym_uka_mx",
    "sym_uka_cent",
    "f5p_d",
    "f5p_dt",
    "f5p_rel",
    "f5v2_tr_trend",
    "v3kn_f1_tr",
    "v3kn_f3_tr",
)

# Past item-history causal columns strictly 0.0 (92-100%, NEVER NaN) on real cold items.
COLD_CAUS_ZERO_COLS: Tuple[str, ...] = (
    "uk_h_n",
    "uk_h_cnt50",
    "uk_hv1_n",
    "uk_hv2_n",
    "uk_hvo_n",
    "uk_hd_n",
    "uk_c_n",
    "uk_s_n",
    "oc_all_sum",
    "oc_all_nsum",
    "oc_all_nmax",
    "oc_d_sum",
    "oc_d_nsum",
    "oc_d_nmax",
    "oc_fwd_sum",
    "oc_fwd_nsum",
    "oc_fwd_nmax",
    "oc_all_rec",
    "oc_d_rec",
    "oc_aa",
    "oc_bm25",
    "oc_cmax",
    "oc_csum",
    "oc_nz",
    "oc_nzshare",
    "oc_qdeep",
    "oc_occ",
    "oc_used",
    "oc_tdeep",
    "it_imp_all",
    "it_imp_7d",
    "it_imp_3d",
    "it_imp_1d",
    "it_clk_all",
    "it_clk_7d",
    "it_skip_all",
    "it_skip_7d",
    "it_imp_3d_share",
    "ih_all",
    "ih_7d",
    "ih_3d",
    "ih_1d",
    "ih_per_imp",
    "tm_c_n",
    "f5_nearlier",
    "sym_any_all",
    "sym_clk_all",
    "sym_top32_all",
    "sym_uka_k10",
)

# Exact per-block item-history masking map for P-04 extra_features (verified on real train & val_G).
# Format: block_name -> (expected_dim, nan_indices, zero_indices).
EXTRA_COLD_SPEC: Dict[str, Tuple[int, Tuple[int, ...], Tuple[int, ...]]] = {
    "live_fresh": (15, (10,), (5, 7, 8, 11, 13)),
    "hybrid_i2v": (16, (), (14, 15)),
    "extra_v4": (14, (6, 10), (2, 5)),
    "rf_split": (10, (), (0, 1, 3, 4, 5, 6, 7, 8, 9)),
    "exact_i2i": (44, (), (0, 1, 2, 3, 5, 6, 12, 13, 15, 16, 17, 19, 20, 21, 22, 23, 33, 36)),
}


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


@INPUT_MODULES.register("cold_item_drop_v2", overwrite=True)
class ColdItemDropV2InputModule(nn.Module):
    """Train-only post-``raw_beh`` coordinated cold-item dropout (``I-11v2``, bit-exact 0-op in ``eval()``)."""

    def __init__(
        self,
        d: int,
        config: Any = None,
        caus_schema: Optional[Any] = None,
        *,
        p_cand: float = 0.15,
        mask_beh: bool = True,
        mask_causal: bool = True,
        mask_extra: bool = True,
        respect_beh_warm_mask: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del config, kwargs
        self.d = int(d)
        self.p_cand = float(p_cand)
        if (not math.isfinite(self.p_cand)) or not (0.0 <= self.p_cand <= 1.0):
            raise ValueError(f"p_cand must be finite and in [0, 1], got {self.p_cand}")
        self.mask_beh = bool(mask_beh)
        self.mask_causal = bool(mask_causal)
        self.mask_extra = bool(mask_extra)
        self.respect_beh_warm_mask = bool(respect_beh_warm_mask)

        kept_names = _extract_kept_names(caus_schema)
        self.expected_caus_dim: int = len(kept_names)
        name_to_idx: Dict[str, int] = {nm: i for i, nm in enumerate(kept_names)}

        self.cold_nan_idx: Tuple[int, ...] = _indices_for(name_to_idx, COLD_CAUS_NAN_COLS)
        self.cold_zero_idx: Tuple[int, ...] = _indices_for(name_to_idx, COLD_CAUS_ZERO_COLS)
        overlap = set(self.cold_nan_idx) & set(self.cold_zero_idx)
        if overlap:
            raise ValueError(f"Overlap between cold_nan_idx and cold_zero_idx: {overlap}")

    @staticmethod
    def _extract_warm_mask(batch: Mapping[str, Any], cm: Tensor) -> Optional[Tensor]:
        beh = batch.get("beh")
        warm: Optional[Tensor] = None
        entries: List[Mapping[str, Any]] = []
        if isinstance(beh, Mapping):
            entries = [v for v in beh.values() if isinstance(v, Mapping)]
        elif isinstance(beh, (list, tuple)):
            entries = [v for v in beh if isinstance(v, Mapping)]
        for entry in entries:
            ok = entry.get("cb_ok")
            if torch.is_tensor(ok):
                ok_b = ok.bool() & cm
                warm = ok_b if warm is None else (warm | ok_b)
        if warm is not None:
            return warm
        for k in ("c_beh_ok", "c_beh2_ok", "c_beh3_ok"):
            ok = batch.get(k)
            if torch.is_tensor(ok):
                ok_b = ok.bool() & cm
                warm = ok_b if warm is None else (warm | ok_b)
        return warm

    @staticmethod
    def _attach_beh_post_drop_mask(batch: Dict[str, Any], drop_mask: Tensor) -> None:
        """Attach ``post_drop_mask`` to behavioral entries WITHOUT zeroing ``cb_ok``/``cb``/``c_deg``.

        ``BehavioralEncoder`` captures unmasked ``raw_beh_list`` for ``BehImputeModule`` first,
        then masks ``cb_ok = cb_ok & ~post_drop_mask`` so ``post_beh_list`` sees cold candidates.
        """
        beh = batch.get("beh")
        if isinstance(beh, Mapping):
            new_beh: Dict[Any, Any] = {}
            for k, entry in beh.items():
                if not isinstance(entry, Mapping):
                    new_beh[k] = entry
                    continue
                ne = dict(entry)
                prev = ne.get("post_drop_mask")
                ne["post_drop_mask"] = (prev.bool() | drop_mask) if torch.is_tensor(prev) else drop_mask
                new_beh[k] = ne
            batch["beh"] = new_beh
        elif isinstance(beh, (list, tuple)):
            new_list: List[Any] = []
            for entry in beh:
                if not isinstance(entry, Mapping):
                    new_list.append(entry)
                    continue
                ne = dict(entry)
                prev = ne.get("post_drop_mask")
                ne["post_drop_mask"] = (prev.bool() | drop_mask) if torch.is_tensor(prev) else drop_mask
                new_list.append(ne)
            batch["beh"] = new_list

        prev_b = batch.get("beh_post_drop_mask")
        batch["beh_post_drop_mask"] = (prev_b.bool() | drop_mask) if torch.is_tensor(prev_b) else drop_mask

    def _mask_causal_tensor(self, ca: Tensor, cm: Tensor, drop_mask: Tensor) -> Tensor:
        B, M, C = ca.shape
        dev = ca.device
        with torch.no_grad():
            has_caus_feed = (torch.isfinite(ca) & cm[:, :, None]).any(dim=(1, 2))
            row_m = drop_mask & has_caus_feed[:, None]
        if not row_m.any():
            return ca

        ca_out = ca
        nan_cols = [j for j in self.cold_nan_idx if 0 <= j < C]
        if nan_cols:
            col_m = torch.zeros(C, dtype=torch.bool, device=dev)
            col_m[torch.tensor(nan_cols, dtype=torch.long, device=dev)] = True
            mask3 = row_m[:, :, None] & col_m[None, None, :]
            ca_out = torch.where(mask3, torch.full_like(ca_out, float("nan")), ca_out)

        zero_cols = [j for j in self.cold_zero_idx if 0 <= j < C]
        if zero_cols:
            col_m = torch.zeros(C, dtype=torch.bool, device=dev)
            col_m[torch.tensor(zero_cols, dtype=torch.long, device=dev)] = True
            mask3 = row_m[:, :, None] & col_m[None, None, :] & torch.isfinite(ca_out)
            ca_out = torch.where(mask3, torch.zeros_like(ca_out), ca_out)

        return ca_out

    def _mask_extra_feats(self, extra_feats: Mapping[str, Tensor], drop_mask: Tensor) -> Dict[str, Tensor]:
        new_ex: Dict[str, Tensor] = dict(extra_feats)
        dev = drop_mask.device
        for name, (exp_dim, nan_idx, zero_idx) in EXTRA_COLD_SPEC.items():
            t = extra_feats.get(name)
            if not torch.is_tensor(t) or t.ndim != 3:
                continue
            K = int(t.shape[-1])
            if K != exp_dim:
                continue
            t_out = t
            if nan_idx:
                cm_col = torch.zeros(K, dtype=torch.bool, device=dev)
                cm_col[torch.tensor(nan_idx, dtype=torch.long, device=dev)] = True
                m3 = drop_mask[:, :, None] & cm_col[None, None, :]
                t_out = torch.where(m3, torch.full_like(t_out, float("nan")), t_out)
            if zero_idx:
                cm_col = torch.zeros(K, dtype=torch.bool, device=dev)
                cm_col[torch.tensor(zero_idx, dtype=torch.long, device=dev)] = True
                m3 = drop_mask[:, :, None] & cm_col[None, None, :] & torch.isfinite(t_out)
                t_out = torch.where(m3, torch.zeros_like(t_out), t_out)
            new_ex[name] = t_out
        return new_ex

    def pre_encode(
        self,
        batch: Mapping[str, Any],
        caus_schema: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Jointly simulate cold candidates inside warm feeds during ``train()`` only.

        Never mutates caller's ``batch`` or tensors in-place, never zeroes ``raw_beh`` targets,
        and returns ``None`` in ``eval()``.
        """
        del caus_schema
        if (not self.training) or self.p_cand <= 0.0:
            return None

        cm = batch["cm"].bool()
        B, M = cm.shape
        dev = cm.device

        with torch.no_grad():
            eligible = cm
            if self.respect_beh_warm_mask:
                warm = self._extract_warm_mask(batch, cm)
                if warm is not None:
                    eligible = warm
            drop_mask = eligible & (torch.rand((B, M), device=dev) < self.p_cand)
            if not drop_mask.any():
                return None

        out_b: Dict[str, Any] = dict(batch)
        if self.mask_beh:
            self._attach_beh_post_drop_mask(out_b, drop_mask)
        if self.mask_causal and torch.is_tensor(out_b.get("ca")):
            out_b["ca"] = self._mask_causal_tensor(out_b["ca"], cm, drop_mask)
        if self.mask_extra and isinstance(out_b.get("extra_feats"), Mapping):
            out_b["extra_feats"] = self._mask_extra_feats(out_b["extra_feats"], drop_mask)
        return out_b

    def forward(
        self,
        x: Optional[Tensor],
        batch: Mapping[str, Any],
        enc_ctx: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        del enc_ctx
        if x is not None:
            return torch.zeros_like(x), None
        cm = batch["cm"]
        return torch.zeros((cm.shape[0], cm.shape[1], self.d), device=cm.device, dtype=torch.float32), None


__all__ = [
    "COLD_CAUS_NAN_COLS",
    "COLD_CAUS_ZERO_COLS",
    "EXTRA_COLD_SPEC",
    "ColdItemDropV2InputModule",
]
