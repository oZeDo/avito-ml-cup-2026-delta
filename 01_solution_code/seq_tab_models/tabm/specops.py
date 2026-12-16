"""Wave-3 Spec-Ops Private Specialist primitives (`SL_Hist_v2`, `I-10b` Stop PosBias, `HIV_POP_LIGHT`).

Strictly isolated inside ``01_solution_code/seq_tab_models/`` with zero edits to ``ranker_core/``.
Provides:
  1. ``MoonshotPosBiasStop`` (``@POS_BIASES.register("moonshot_stop")``): ``I-10b`` subclass
     of ``HybridV15PosBias`` adding bounded ``rf==1`` stopping-boundary scalars
     (``mx<=29 & de==2``, ``mx==30 & de<=2``, ``mx>=31 & de==0``) + learnable buffer
     offset replacing the hardcoded ``-3.50`` constant while keeping stock ``idcg_ce``.
  2. ``compact_history_sl_v2`` (``SL_Hist_v2``): train-only vectorized compaction of
     ``n1 = count(h_et == 1)`` down to ``[lo_cap, hi_cap] <= 115`` synchronized across both
     core ``[B, H, ...]`` tensors and per-manifold ``batch["beh"]`` entries (``0%`` eval touch).
  3. ``HIV_POP_LIGHT``: ``build_xp_imp_c50`` leak-free expanding-window exposure builder,
     ``XpImpC50Store`` batch injector, ``extract_xp_3_features`` (``[raw, z, pct]``), and
     ``resolve_pop_light_caus_indices`` (``uk_c, oc_c, tm_c, fs_c: it_*/ih_*`` masking).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

try:
    from .plr import ensure_seq_tab_paths
except ImportError:
    _tabm_dir = Path(__file__).resolve().parent
    _mroot = _tabm_dir.parent
    for _p in (str(_mroot.parent), str(_mroot)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from seq_tab_models.tabm.plr import ensure_seq_tab_paths

ensure_seq_tab_paths()

from ranker_core.core.config import PosBiasConfig  # noqa: E402
from ranker_core.core.registry import POS_BIASES  # noqa: E402
from ranker_core.core.types import ContractViolationError  # noqa: E402
from ranker_core.data.split import (  # noqa: E402
    SplitStore,
    _atomic_save_npy,
    _close_memmap,
    day_off_from_ts,
)
from ranker_core.models.layers import fp32_autocast_disabled  # noqa: E402
from ranker_core.models.pos_bias import HybridV15PosBias  # noqa: E402


POP_LIGHT_DROP_BLOCKS_DEFAULT: Tuple[str, ...] = ("uk_c", "oc_c", "tm_c")
POP_LIGHT_DROP_FS_PREFIXES_DEFAULT: Tuple[str, ...] = ("it_", "ih_")

_SL_BOOL_2D_KEYS: Tuple[str, ...] = ("hm", "h_ok")
_SL_NUM_2D_KEYS: Tuple[str, ...] = ("hc", "et", "es", "hi")
_SL_NUM_3D_KEYS: Tuple[str, ...] = ("H",)
_XP_TRANSFER_LOCK = threading.RLock()


def compute_stop_masks(pos_raw: Tensor, cm: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return ``(is_stop_all, stop_gt30, stop_lt30, stop_eq30)`` boolean ``[B, M]`` masks."""
    cm_b = cm.bool()
    pos_f = pos_raw.float().clamp(min=0.0) * cm_b.float()
    mx = pos_f.masked_fill(~cm_b, -1.0).max(dim=1, keepdim=True).values.clamp(min=0.0)
    de = (mx - pos_f).clamp(min=0.0)

    stop_gt30 = cm_b & (mx >= 30.5) & (de < 0.5)
    stop_lt30 = cm_b & (mx <= 29.5) & (de >= 1.5) & (de < 2.5)
    stop_eq30 = cm_b & (mx > 29.5) & (mx < 30.5) & (de < 2.5)
    is_stop_all = stop_gt30 | stop_lt30 | stop_eq30
    return is_stop_all, stop_gt30, stop_lt30, stop_eq30


@POS_BIASES.register("moonshot_stop", overwrite=True)
class MoonshotPosBiasStop(HybridV15PosBias):
    """I-10b: ``HybridV15PosBias`` + learnable ``rf==1`` buffer offset & stopping-boundary scalars."""

    def __init__(
        self,
        cfg: PosBiasConfig,
        anchor_table: Optional[np.ndarray] = None,
        h_dim: int = 256,
        stop_clip: float = 6.0,
        buf_pen_min: float = -8.0,
        buf_pen_max: float = 2.0,
        mask_de01_pen: float = -3.5,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            cfg,
            anchor_table=anchor_table,
            h_dim=h_dim,
            mask_de01_pen=mask_de01_pen,
            **kwargs,
        )
        self.stop_clip = float(stop_clip)
        self.buf_pen_min = float(buf_pen_min)
        self.buf_pen_max = float(buf_pen_max)
        if self.mode != 0:
            self.rf1_buf_pen: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(float(mask_de01_pen), dtype=torch.float32)
            )
            self.b_rf1_stop_lt30: Optional[nn.Parameter] = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.b_rf1_stop_gt30: Optional[nn.Parameter] = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.b_rf1_stop_eq30: Optional[nn.Parameter] = nn.Parameter(torch.zeros((), dtype=torch.float32))
        else:
            self.register_parameter("rf1_buf_pen", None)
            self.register_parameter("b_rf1_stop_lt30", None)
            self.register_parameter("b_rf1_stop_gt30", None)
            self.register_parameter("b_rf1_stop_eq30", None)

    def forward(self, batch: Mapping[str, Any], h_cand: Optional[Tensor] = None) -> Tensor:
        out = super().forward(batch, h_cand=h_cand)
        if self.mode == 0 or ("pos" not in batch) or self.rf1_buf_pen is None:
            return out

        cm = batch["cm"].bool()
        B = cm.shape[0]
        rf = batch["rf"].bool() if "rf" in batch else torch.zeros((B,), dtype=torch.bool, device=cm.device)

        with fp32_autocast_disabled(cm):
            assert self.b_rf1_stop_lt30 is not None
            assert self.b_rf1_stop_gt30 is not None
            assert self.b_rf1_stop_eq30 is not None

            buf_p = self.rf1_buf_pen.float().clamp(self.buf_pen_min, self.buf_pen_max)
            b_lt = self.b_rf1_stop_lt30.float().clamp(-self.stop_clip, self.stop_clip)
            b_gt = self.b_rf1_stop_gt30.float().clamp(-self.stop_clip, self.stop_clip)
            b_eq = self.b_rf1_stop_eq30.float().clamp(-self.stop_clip, self.stop_clip)

            if not bool(rf.any()):
                if self.training:
                    zero_touch = 0.0 * (buf_p + b_lt + b_gt + b_eq)
                    return (out.float() + zero_touch) * cm.float()
                return out

            cmf = cm.float()
            pos_f = batch["pos"].float().clamp(min=0.0) * cmf
            mx = pos_f.masked_fill(~cm, -1.0).max(dim=1, keepdim=True).values.clamp(min=0.0)
            de = (mx - pos_f).clamp(min=0.0) * cmf
            m_lt30_buf = (mx <= 29.5) & (de < 1.5) & cm
            _, stop_gt30, stop_lt30, stop_eq30 = compute_stop_masks(batch["pos"], cm)

            rf_m = rf[:, None] & cm
            # Replace HybridV15PosBias constant mask_de01_pen (-3.5) with learnable rf1_buf_pen
            # and add bounded rf==1 stopping-boundary terms without altering rf==0 feeds.
            buf_delta = (m_lt30_buf & rf_m).float() * (buf_p - float(self.mask_de01_pen))
            stop_add = (
                (stop_lt30 & rf_m).float() * b_lt
                + (stop_gt30 & rf_m).float() * b_gt
                + (stop_eq30 & rf_m).float() * b_eq
            )
            return (out.float() + buf_delta + stop_add) * cmf


def compact_history_sl_v2(
    batch: Mapping[str, Any],
    *,
    lo_cap: int = 100,
    hi_cap: int = 109,
    long_th: int = 116,
    training: bool = True,
) -> Dict[str, Any]:
    """Train-only vectorized compaction of L-config ``et==1`` events down to ``<= hi_cap`` (``<= 115``).

    Preserves 100% of ``eval()`` batches untouched, keeps all non-``et==1`` tokens intact,
    and synchronizes ``H, hm, h_ok, hc, et, es, hi`` alongside every manifold inside ``batch["beh"]``.
    """
    if (not training) or int(lo_cap) <= 0:
        return dict(batch) if isinstance(batch, Mapping) else batch  # type: ignore[return-value]

    hm = batch.get("hm")
    et = batch.get("et")
    if not isinstance(hm, Tensor) or not isinstance(et, Tensor):
        return dict(batch)

    if hi_cap < lo_cap:
        raise ContractViolationError(f"SL_Hist_v2 invalid caps: lo_cap={lo_cap} > hi_cap={hi_cap}")
    if hm.ndim != 2 or hm.shape[1] == 0:
        return dict(batch)

    B, H_len = hm.shape
    dev = hm.device
    hm_b = hm.bool()
    is_et1 = (et.long() == 1) & hm_b
    n1_orig = is_et1.sum(dim=1)

    if int(lo_cap) == int(hi_cap):
        cap = torch.full((B,), int(lo_cap), dtype=torch.long, device=dev)
    else:
        cap = torch.randint(int(lo_cap), int(hi_cap) + 1, (B,), dtype=torch.long, device=dev)

    need_trunc = (n1_orig >= int(long_th)) & (n1_orig > cap)
    if not bool(need_trunc.any()):
        return dict(batch)

    et1_rank = is_et1.to(torch.int64).cumsum(dim=1)
    keep = hm_b & ((~need_trunc[:, None]) | (~is_et1) | (et1_rank <= cap[:, None]))

    pos = torch.arange(H_len, dtype=torch.int64, device=dev).unsqueeze(0).expand(B, H_len)
    sort_key = (~keep).to(torch.int64) * (H_len + 1) + pos
    idx = sort_key.argsort(dim=1, stable=True)
    new_hm = keep.gather(1, idx)

    def _compact_tensor(t: Tensor, *, is_bool: bool = False) -> Tensor:
        if t.ndim == 2 and t.shape == (B, H_len):
            g = t.gather(1, idx)
            if is_bool:
                new_t = g.bool() & new_hm
            else:
                new_t = g * new_hm.to(dtype=g.dtype)
            return torch.where(need_trunc[:, None], new_t, t)
        if t.ndim == 3 and t.shape[0] == B and t.shape[1] == H_len:
            idx3 = idx.unsqueeze(-1).expand(B, H_len, int(t.shape[2]))
            g = t.gather(1, idx3)
            new_t = g * new_hm.unsqueeze(-1).to(dtype=g.dtype)
            return torch.where(need_trunc[:, None, None], new_t, t)
        return t

    out: Dict[str, Any] = dict(batch)
    for k in _SL_BOOL_2D_KEYS:
        v = out.get(k)
        if isinstance(v, Tensor):
            if k == "hm":
                out[k] = torch.where(need_trunc[:, None], new_hm, hm_b).to(dtype=v.dtype)
            else:
                out[k] = _compact_tensor(v, is_bool=True)
    for k in _SL_NUM_2D_KEYS + _SL_NUM_3D_KEYS:
        v = out.get(k)
        if isinstance(v, Tensor):
            out[k] = _compact_tensor(v, is_bool=False)

    raw_beh = out.get("beh")
    if isinstance(raw_beh, (list, tuple)):
        new_beh: List[Any] = []
        for entry in raw_beh:
            if isinstance(entry, Mapping):
                ed = dict(entry)
                for bk in ("hb_ok",):
                    if isinstance(ed.get(bk), Tensor):
                        ed[bk] = _compact_tensor(ed[bk], is_bool=True)
                for bk in ("hb", "h_deg"):
                    if isinstance(ed.get(bk), Tensor):
                        ed[bk] = _compact_tensor(ed[bk], is_bool=False)
                new_beh.append(ed)
            else:
                new_beh.append(entry)
        out["beh"] = new_beh
    elif isinstance(raw_beh, Mapping):
        ed = dict(raw_beh)
        for bk in ("hb_ok",):
            if isinstance(ed.get(bk), Tensor):
                ed[bk] = _compact_tensor(ed[bk], is_bool=True)
        for bk in ("hb", "h_deg"):
            if isinstance(ed.get(bk), Tensor):
                ed[bk] = _compact_tensor(ed[bk], is_bool=False)
        out["beh"] = ed

    return out


def resolve_pop_light_caus_indices(
    caus_schema: Optional[Mapping[str, Any]],
    *,
    caus_dim: Optional[int] = None,
    drop_blocks: Sequence[str] = POP_LIGHT_DROP_BLOCKS_DEFAULT,
    drop_fs_prefixes: Sequence[str] = POP_LIGHT_DROP_FS_PREFIXES_DEFAULT,
) -> List[int]:
    """Resolve deterministic stale-popularity indices inside ``ca`` (Option 1: ``uk_c, oc_c, tm_c, fs_c: it_*/ih_*``)."""
    if caus_schema is None:
        return []
    eff_dim = caus_dim if caus_dim is not None else int(caus_schema.get("caus_dim", caus_schema.get("dim", 0)))
    drop_blk_set = {str(b) for b in drop_blocks}
    fs_prefixes = tuple(str(p) for p in drop_fs_prefixes)
    idxs: set[int] = set()

    block_slices = caus_schema.get("block_slices")
    if isinstance(block_slices, Mapping):
        for blk in drop_blk_set:
            sl = block_slices.get(blk)
            if sl is None:
                continue
            s, e = (int(sl.start or 0), int(sl.stop or 0)) if isinstance(sl, slice) else (int(sl[0]), int(sl[1]))
            for j in range(max(0, s), min(e, eff_dim)):
                idxs.add(j)

    kept_names = caus_schema.get("kept_col_names")
    if kept_names and fs_prefixes:
        # Restrict prefix drops strictly to `fs_c` slice when `block_slices` exists so non-fs blocks stay intact.
        fs_lo, fs_hi = 0, len(kept_names)
        if isinstance(block_slices, Mapping) and "fs_c" in block_slices:
            fsl = block_slices["fs_c"]
            fs_lo, fs_hi = (int(fsl.start or 0), int(fsl.stop or 0)) if isinstance(fsl, slice) else (int(fsl[0]), int(fsl[1]))
        for j in range(max(0, fs_lo), min(fs_hi, eff_dim, len(kept_names))):
            nm = str(kept_names[j])
            if any(nm.startswith(pref) for pref in fs_prefixes):
                idxs.add(j)

    return sorted(idxs)


def extract_xp_3_features(xp: Tensor, cm: Tensor) -> Tensor:
    """Transform ``xp_imp_c50 [B, M]`` -> ``[raw, zscore, tie_avg_pct_rank]`` (``[B, M, 3]``, FP32)."""
    cm_b = cm.bool()
    cmf = cm_b.float()
    x = torch.nan_to_num(xp.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 10.0) * cmf
    n = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
    mu = (x * cmf).sum(dim=1, keepdim=True) / n
    var = (((x - mu) * cmf) ** 2).sum(dim=1, keepdim=True) / n
    z = ((x - mu) / (var.sqrt() + 1e-4)).clamp(-6.0, 6.0) * cmf

    mine = x.unsqueeze(2)
    other = x.unsqueeze(1)
    real = cm_b.unsqueeze(1)
    below = ((other < mine) & real).sum(dim=-1).float()
    equal = ((other == mine) & real).sum(dim=-1).float() - 1.0
    pct = ((below + 0.5 * equal.clamp(min=0.0)) / (n - 1.0).clamp(min=1.0)) * cmf
    return torch.stack([x, z, pct], dim=-1)


def _sha256_16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            blk = fp.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()[:16]


def build_xp_imp_c50(
    out_dir: Union[str, Path],
    cache_dir: Union[str, Path],
    raw_dir: Union[str, Path] = "",
    *,
    splits: Sequence[str] = ("train", "val", "test"),
    cap: float = 50.0,
) -> Dict[str, Any]:
    """Build causal expanding-window ``xp_imp_c50 = log1p(min(n_train_imp_before_d, cap))``.

    Reads ONLY ``train`` split ``(ts, M, c_item)`` (0 labels, 0 val/test ts touch).
    For ``train`` row on MSK day ``d``: count strictly over train days ``< d`` (day 0 = 0.0).
    For ``val`` / ``test`` rows: total impressions across all ``train`` days.
    Invalid item IDs (``c_item <= 0``) receive ``0.0`` deterministically.
    """
    t0 = time.time()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    raw_s = str(raw_dir or cache_dir)
    cap_f = float(cap)

    tr_sp = SplitStore(cache_dir, raw_s, "train")
    try:
        tr_days = day_off_from_ts(tr_sp.col("ts"))
        m_tr = np.asarray(tr_sp.M, dtype=np.int64)
        cand_day = np.repeat(tr_days, m_tr)
        tr_items = np.asarray(tr_sp.col("c_item"), dtype=np.int64)
        if len(cand_day) != len(tr_items):
            raise ContractViolationError(
                f"xp_imp_c50 train length mismatch: cand_day={len(cand_day)} != c_item={len(tr_items)}"
            )
    finally:
        tr_sp.close()

    pos_mask = tr_items > 0
    pos_items = tr_items[pos_mask]
    if pos_items.size > 0:
        item_ids, inv_pos = np.unique(pos_items, return_inverse=True)
        code = np.full(len(tr_items), -1, dtype=np.int64)
        code[pos_mask] = inv_pos
    else:
        item_ids = np.zeros(0, dtype=np.int64)
        code = np.full(len(tr_items), -1, dtype=np.int64)

    running = np.zeros(len(item_ids), dtype=np.float64)
    before = np.zeros(len(tr_items), dtype=np.float32)

    order = np.argsort(cand_day, kind="stable")
    days_u = np.unique(cand_day)
    bounds = np.r_[np.searchsorted(cand_day[order], days_u), len(order)]
    for i in range(len(days_u)):
        rows = order[bounds[i] : bounds[i + 1]]
        codes = code[rows]
        valid = codes >= 0
        if valid.any():
            vcodes = codes[valid]
            vrows = rows[valid]
            before[vrows] = running[vcodes].astype(np.float32)
            running += np.bincount(vcodes, minlength=len(item_ids))

    manifest: Dict[str, Any] = {
        "cap": cap_f,
        "n_unique_train_items": int(len(item_ids)),
        "splits": {},
    }
    for sp in splits:
        sp_s = str(sp)
        if sp_s == "train":
            arr = np.log1p(np.minimum(before, cap_f)).astype(np.float32)
        else:
            split_obj = SplitStore(cache_dir, raw_s, sp_s)
            try:
                q = np.asarray(split_obj.col("c_item"), dtype=np.int64)
            finally:
                split_obj.close()
            cnt = np.zeros(len(q), dtype=np.float32)
            if item_ids.size > 0:
                q_pos = q > 0
                if q_pos.any():
                    qp = q[q_pos]
                    at = np.minimum(np.searchsorted(item_ids, qp), len(item_ids) - 1)
                    hits = item_ids[at] == qp
                    vals = np.where(hits, running[at].astype(np.float32), 0.0)
                    cnt[q_pos] = vals
            arr = np.log1p(np.minimum(cnt, cap_f)).astype(np.float32)

        dst = _atomic_save_npy(out_p / f"xp_imp_c50_{sp_s}.npy", arr)
        manifest["splits"][sp_s] = {
            "path": str(dst),
            "n_rows": int(len(arr)),
            "mean": round(float(arr.mean()), 6) if arr.size else 0.0,
            "nz_frac": round(float((arr > 0).mean()), 6) if arr.size else 0.0,
            "max": round(float(arr.max()), 6) if arr.size else 0.0,
            "sha256_16": _sha256_16(dst),
        }

    mf_path = out_p / "xp_imp_c50_manifest.json"
    tmp_mf = out_p / f".xp_imp_c50_manifest.{os.getpid()}.{time.time_ns()}.tmp.json"
    with open(tmp_mf, "w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2, sort_keys=True)
    os.replace(tmp_mf, mf_path)
    manifest["manifest_path"] = str(mf_path)
    manifest["elapsed_s"] = round(time.time() - t0, 2)
    return manifest


def _split_name_from_regime(regime: str) -> str:
    r = str(regime).strip()
    if r == "train":
        return "train"
    if r == "test":
        return "test"
    return "val"


class XpImpC50Store:
    """Read-only mmap sidecar injecting ``xp_imp_c50 [B, M]`` cleanly by split/regime."""

    def __init__(self, xp_dir: Union[str, Path]) -> None:
        self.xp_dir = Path(xp_dir)
        self._mmaps: Dict[str, np.ndarray] = {}

    def resolve_split_path(self, split_name: str) -> Path:
        if self.xp_dir.is_file() and self.xp_dir.suffix.lower() == ".npy":
            return self.xp_dir
        cands = (
            self.xp_dir / f"xp_imp_c50_{split_name}.npy",
            self.xp_dir / f"{split_name}.npy",
            self.xp_dir / split_name / "xp_imp_c50.npy",
        )
        for p in cands:
            if p.is_file():
                return p
        raise FileNotFoundError(
            f"Missing xp_imp_c50 for split={split_name!r} under {self.xp_dir} (tried {[str(c) for c in cands]})"
        )

    def get_mmap(self, split_name: str, expected_rows: Optional[int] = None) -> np.ndarray:
        if split_name not in self._mmaps:
            path = self.resolve_split_path(split_name)
            mm = np.load(path, mmap_mode="r")
            if mm.ndim != 1:
                _close_memmap(mm)
                raise ContractViolationError(f"Expected 1D xp_imp_c50 in {path}, got {mm.shape}")
            if expected_rows is not None and int(mm.shape[0]) != int(expected_rows):
                _close_memmap(mm)
                raise ContractViolationError(
                    f"xp_imp_c50 row mismatch in {path}: got {mm.shape[0]}, expected {expected_rows}"
                )
            self._mmaps[split_name] = mm
        arr = self._mmaps[split_name]
        if expected_rows is not None and int(arr.shape[0]) != int(expected_rows):
            raise ContractViolationError(
                f"xp_imp_c50 row mismatch for split={split_name!r}: got {arr.shape[0]}, expected {expected_rows}"
            )
        return arr

    def gather_batch(
        self,
        raw_batch: Mapping[str, Any],
        *,
        regime: str,
        device: Union[str, torch.device],
        expected_rows: Optional[int] = None,
    ) -> Optional[Tensor]:
        if "cm" not in raw_batch or "rows" not in raw_batch:
            return None
        cm_raw = raw_batch["cm"]
        rows_raw = raw_batch["rows"]
        cm_np = cm_raw.detach().cpu().numpy().astype(np.bool_) if isinstance(cm_raw, Tensor) else np.asarray(cm_raw, dtype=np.bool_)
        rows_np = rows_raw.detach().cpu().numpy().astype(np.int64) if isinstance(rows_raw, Tensor) else np.asarray(rows_raw, dtype=np.int64)

        split_name = _split_name_from_regime(regime)
        mm = self.get_mmap(split_name, expected_rows=expected_rows)
        xp_mat = np.zeros(cm_np.shape, dtype=np.float32)
        if rows_np.size > 0:
            xp_mat[cm_np] = np.asarray(mm[rows_np], dtype=np.float32)
        dev = torch.device(device)
        return torch.from_numpy(xp_mat).to(dev, non_blocking=(dev.type == "cuda"))

    def close(self) -> None:
        for arr in self._mmaps.values():
            _close_memmap(arr)
        self._mmaps.clear()


def wrap_transfer_with_xp_imp(
    transfer_fn: Any,
    xp_store: Optional[XpImpC50Store],
    *,
    default_regime: str = "train",
    expected_rows: Optional[int] = None,
) -> Any:
    """Wrap ``BatchTransfer`` (preserving ``.beh_router`` attribute proxy) to inject ``xp_imp_c50``."""
    if xp_store is None:
        return transfer_fn

    class _XpWrappedTransfer:
        def __init__(self, inner: Any) -> None:
            self._inner = inner

        def __getattr__(self, item: str) -> Any:
            return getattr(self._inner, item)

        def __setattr__(self, key: str, value: Any) -> None:
            if key == "_inner":
                object.__setattr__(self, key, value)
            elif hasattr(self._inner, key):
                setattr(self._inner, key, value)
            else:
                object.__setattr__(self, key, value)

        def __call__(self, batch: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
            tb = self._inner(batch, **kwargs)
            eff_reg = str(kwargs.get("regime") or getattr(self._inner, "regime", default_regime))
            eff_dev = kwargs.get("device") or getattr(self._inner, "device", "cpu")
            sp_obj = getattr(self._inner, "split_store", None)
            exp_n = expected_rows if expected_rows is not None else (int(sp_obj.n_cands) if sp_obj is not None else None)
            xp_t = xp_store.gather_batch(batch, regime=eff_reg, device=eff_dev, expected_rows=exp_n)
            if xp_t is not None:
                tb = dict(tb)
                # Store as [B, M, 1] under extra_feats so ranker_core's preflight (G4.1/G4.2)
                # natively permutes and slices xp_imp_c50 alongside all candidate tensors.
                ef = dict(tb.get("extra_feats") or {})
                ef["xp_imp_c50"] = xp_t.unsqueeze(-1)
                tb["extra_feats"] = ef
            return tb

    return _XpWrappedTransfer(transfer_fn)


@contextlib.contextmanager
def patched_eval_batch_transfer_xp(xp_store: Optional[XpImpC50Store]) -> Iterator[None]:
    """Thread-safe hook wrapping ``BatchTransfer`` across ``batcher`` (& ``multi_regime`` if bound)."""
    if xp_store is None:
        yield
        return
    import ranker_core.data.batcher as batcher_mod
    import ranker_core.evaluation.multi_regime as mr_mod

    with _XP_TRANSFER_LOCK:
        has_mr_bt = hasattr(mr_mod, "BatchTransfer")
        orig_mr_bt = getattr(mr_mod, "BatchTransfer", None)
        orig_b_bt = batcher_mod.BatchTransfer

        def _wrapped_bt(*args: Any, **kwargs: Any) -> Any:
            inner = orig_b_bt(*args, **kwargs)
            return wrap_transfer_with_xp_imp(inner, xp_store)

        if has_mr_bt:
            mr_mod.BatchTransfer = _wrapped_bt  # type: ignore[assignment]
        batcher_mod.BatchTransfer = _wrapped_bt  # type: ignore[assignment]
        try:
            yield
        finally:
            if has_mr_bt:
                mr_mod.BatchTransfer = orig_mr_bt  # type: ignore[assignment]
            batcher_mod.BatchTransfer = orig_b_bt  # type: ignore[assignment]


def _main() -> None:
    ap = argparse.ArgumentParser(description="Build causal expanding-window xp_imp_c50 features.")
    ap.add_argument("--build-xp-imp", action="store_true")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--cache-dir", type=str, default="/workspace/avito/cache")
    ap.add_argument("--raw-dir", type=str, default="")
    ap.add_argument("--cap", type=float, default=50.0)
    args = ap.parse_args()
    if args.build_xp_imp:
        mf = build_xp_imp_c50(
            args.out_dir,
            args.cache_dir,
            args.raw_dir,
            cap=args.cap,
        )
        print(json.dumps(mf, indent=2, sort_keys=True))


__all__ = [
    "MoonshotPosBiasStop",
    "POP_LIGHT_DROP_BLOCKS_DEFAULT",
    "POP_LIGHT_DROP_FS_PREFIXES_DEFAULT",
    "XpImpC50Store",
    "build_xp_imp_c50",
    "compact_history_sl_v2",
    "compute_stop_masks",
    "extract_xp_3_features",
    "patched_eval_batch_transfer_xp",
    "resolve_pop_light_caus_indices",
    "wrap_transfer_with_xp_imp",
]

if __name__ == "__main__":
    _main()
