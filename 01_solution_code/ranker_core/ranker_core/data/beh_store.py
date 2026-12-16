"""Behavioral manifold lookup store with Numba O(1) LUT, NumPy fallback, and explicit regime routing.

Enforces ``manifest.json`` gamma locking across ALL recorded regimes, guarantees
``< 1e-6`` parity between Numba O(1) LUT and NumPy ``searchsorted`` lookups, and
routes train feeds strictly by MSK day (``d <= 4 -> OOV``, ``5 <= d <= 9 -> beh_tr_d0_4``,
``d >= 10 -> beh_tr_d0_8``) and eval feeds strictly by explicit regime
(``L/test -> beh_test``, ``G -> beh_val_G``, ``P/PrealOLD/PrealGAP -> beh_val_P``).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Cap Numba thread pool before importing numba to prevent 8-GPU x 128-core thrashing.
os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import numpy as np
import torch

from ..core.config import BehManifoldConfig
from ..core.types import ContractViolationError, SchemaError

try:
    from numba import get_num_threads as _numba_get_threads
    from numba import njit as _numba_njit
    from numba import prange as _numba_prange
    from numba import set_num_threads as _numba_set_threads

    try:
        _req_numba_thr = int(os.environ.get("NUMBA_NUM_THREADS", "4") or "4")
        if _req_numba_thr > 0 and _numba_get_threads() > _req_numba_thr:
            _numba_set_threads(_req_numba_thr)
    except Exception:
        pass

    HAS_NUMBA: bool = True
except Exception:  # pragma: no cover - optional runtime fallback
    _numba_njit = None
    _numba_prange = None
    HAS_NUMBA = False

_BEH_TABLE_NAMES: Tuple[str, ...] = (
    "beh_tr_d0_4",
    "beh_tr_d0_8",
    "beh_val_G",
    "beh_val_P",
    "beh_test",
)

_EVAL_REGIME_TO_TABLE: Dict[str, str] = {
    "L": "beh_test",
    "test": "beh_test",
    "G": "beh_val_G",
    "P": "beh_val_P",
    "PrealOLD": "beh_val_P",
    "PrealGAP": "beh_val_P",
}

_NUMBA_LUT_KERNEL: Any = None


def _close_memmap(arr: Any) -> None:
    if isinstance(arr, np.memmap):
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


def _get_numba_lut_kernel() -> Any:
    global _NUMBA_LUT_KERNEL
    if _NUMBA_LUT_KERNEL is not None:
        return _NUMBA_LUT_KERNEL
    if not HAS_NUMBA:
        return None

    @_numba_njit(parallel=True, nogil=True, fastmath=False)
    def _lut_lookup_kernel(
        ids_flat: np.ndarray,
        mask_flat: np.ndarray,
        lut: np.ndarray,
        emb: np.ndarray,
        deg_f32: np.ndarray,
        has_deg: bool,
        scale: float,
        out_flat: np.ndarray,
        ok_flat: np.ndarray,
        deg_flat: np.ndarray,
    ) -> None:
        n = len(ids_flat)
        dim = emb.shape[1]
        lut_n = len(lut)
        for i in _numba_prange(n):
            if not mask_flat[i]:
                continue
            it = ids_flat[i]
            if it < 0 or it >= lut_n:
                continue
            row = lut[it]
            if row < 0:
                continue
            ss = 0.0
            finite = True
            for d in range(dim):
                v = float(emb[row, d]) * scale
                if not math.isfinite(v):
                    finite = False
                    break
                ss += v * v
            if not finite:
                continue
            nrm = math.sqrt(ss)
            if nrm > 1e-6:
                inv = np.float32(scale / nrm)
                for d in range(dim):
                    out_flat[i, d] = np.float32(emb[row, d]) * inv
                ok_flat[i] = True
                if has_deg:
                    dv = deg_f32[row]
                    if math.isfinite(dv):
                        deg_flat[i] = dv

    _NUMBA_LUT_KERNEL = _lut_lookup_kernel
    return _NUMBA_LUT_KERNEL


class BehTable:
    """One read-only behavioral item-embedding table with Numba O(1) LUT and NumPy fallback."""

    def __init__(
        self,
        prefix_path: Union[str, Path],
        *,
        expected_dim: Optional[int] = None,
        scale: Optional[float] = None,
        use_fast_lut: bool = True,
        max_lut_id: int = 250_000_000,
    ) -> None:
        pfx = str(prefix_path)
        emb_path = Path(f"{pfx}_emb.npy")
        items_path = Path(f"{pfx}_items.npy")
        deg_path = Path(f"{pfx}_deg.npy")
        if not emb_path.is_file():
            raise FileNotFoundError(f"Behavioral embedding file not found: {emb_path}")

        self.prefix_path = pfx
        self.emb: np.ndarray = np.load(emb_path, mmap_mode="r")
        if self.emb.ndim != 2:
            _close_memmap(self.emb)
            raise ContractViolationError(
                f"Expected 2D behavioral embedding table in {emb_path}, got shape {self.emb.shape}"
            )
        self.n_rows: int = int(self.emb.shape[0])
        self.dim: int = int(self.emb.shape[1])
        if expected_dim is not None and self.dim != int(expected_dim):
            _close_memmap(self.emb)
            raise ContractViolationError(
                f"Behavioral embedding dim mismatch in {emb_path}: got {self.dim}, expected {expected_dim}"
            )

        self.items: Optional[np.ndarray] = np.load(items_path, mmap_mode="r") if items_path.is_file() else None
        self.deg: Optional[np.ndarray] = np.load(deg_path, mmap_mode="r") if deg_path.is_file() else None
        if self.items is not None and len(self.items) != self.n_rows:
            self.close()
            raise ContractViolationError(
                f"Behavioral items length ({len(self.items)}) != emb rows ({self.n_rows}) at {pfx}"
            )
        if self.deg is not None and len(self.deg) != self.n_rows:
            self.close()
            raise ContractViolationError(
                f"Behavioral deg length ({len(self.deg)}) != emb rows ({self.n_rows}) at {pfx}"
            )

        if scale is None:
            self.scale: float = (1.0 / 127.0) if self.emb.dtype == np.int8 else 1.0
        else:
            self.scale = float(scale)

        self.use_fast_lut: bool = bool(use_fast_lut)
        self.max_lut_id: int = int(max_lut_id)
        self._lut_ready: bool = False
        self._lut: Optional[np.ndarray] = None
        self._deg_f32: Optional[np.ndarray] = None

        # Optional GPU-resident copies when use_gpu_store=True.
        self._g_dev: Optional[str] = None
        self._g_emb: Optional[torch.Tensor] = None
        self._g_items: Optional[torch.Tensor] = None
        self._g_deg: Optional[torch.Tensor] = None

    def _ensure_fast_lut(self) -> bool:
        if self._lut_ready:
            return self._lut is not None
        self._lut_ready = True
        self._lut = None
        self._deg_f32 = None
        if (not HAS_NUMBA) or self.items is None or self.n_rows == 0:
            return False
        if self.emb.dtype not in (np.int8, np.int16, np.float32, np.float64):
            return False
        items_np = np.asarray(self.items, dtype=np.int64)
        mn = int(items_np.min())
        mx = int(items_np.max())
        if mn < 0 or mx >= self.max_lut_id:
            return False
        lut = np.full(mx + 1, -1, dtype=np.int32)
        lut[items_np] = np.arange(len(items_np), dtype=np.int32)
        self._lut = lut
        self._deg_f32 = (
            np.asarray(self.deg, dtype=np.float32) if self.deg is not None else np.empty(1, dtype=np.float32)
        )
        return True

    def lookup_numpy(
        self,
        items_array: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reference NumPy ``np.searchsorted`` lookup -> ``(emb [..., dim], ok [...], deg [...])``."""
        ids_np = np.asarray(items_array)
        shape = ids_np.shape
        out = np.zeros((*shape, self.dim), dtype=np.float32)
        ok = np.zeros(shape, dtype=np.bool_)
        deg = np.zeros(shape, dtype=np.float32)
        if self.n_rows == 0 or ids_np.size == 0:
            return out, ok, deg

        mask_np = np.ones(shape, dtype=np.bool_) if mask is None else np.asarray(mask, dtype=np.bool_)
        valid_pos = mask_np & (ids_np >= 0)
        if not valid_pos.any():
            return out, ok, deg

        q = ids_np[valid_pos].astype(np.int64, copy=False)
        if self.items is not None:
            idx = np.searchsorted(self.items, q)
            in_b = idx < self.n_rows
            hit = np.zeros_like(in_b)
            if in_b.any():
                hit[in_b] = self.items[idx[in_b]] == q[in_b]
            hit_mask = hit
            hit_idx = idx[hit]
        else:
            hit_mask = (q >= 0) & (q < self.n_rows)
            hit_idx = q[hit_mask]

        if hit_mask.any():
            v = np.asarray(self.emb[hit_idx], dtype=np.float32)
            if self.scale != 1.0:
                v = v * self.scale
            nrm = np.linalg.norm(v, axis=-1, keepdims=True)
            good = (nrm[:, 0] > 1e-6) & np.isfinite(v).all(axis=-1)
            v = np.where(good[:, None], v / np.maximum(nrm, 1e-6), 0.0)
            flat_ok = np.zeros(len(q), dtype=np.bool_)
            flat_vec = np.zeros((len(q), self.dim), dtype=np.float32)
            flat_deg = np.zeros(len(q), dtype=np.float32)
            flat_ok[hit_mask] = good
            flat_vec[hit_mask] = v
            if self.deg is not None:
                dv = np.asarray(self.deg[hit_idx], dtype=np.float32)
                dv = np.where(good & np.isfinite(dv), dv, 0.0)
                flat_deg[hit_mask] = dv
            out[valid_pos] = flat_vec
            ok[valid_pos] = flat_ok
            deg[valid_pos] = flat_deg

        return out, ok, deg

    def lookup_numba(
        self,
        items_array: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Numba O(1) LUT lookup (falls back to ``lookup_numpy`` if LUT/Numba unavailable)."""
        if not self._ensure_fast_lut():
            return self.lookup_numpy(items_array, mask)
        jit_fn = _get_numba_lut_kernel()
        if jit_fn is None:
            return self.lookup_numpy(items_array, mask)

        ids_np = np.asarray(items_array)
        shape = ids_np.shape
        n_tot = int(ids_np.size)
        out = np.zeros((n_tot, self.dim), dtype=np.float32)
        ok = np.zeros(n_tot, dtype=np.bool_)
        deg = np.zeros(n_tot, dtype=np.float32)
        if n_tot > 0:
            ids_f = np.ascontiguousarray(ids_np, dtype=np.int64).reshape(-1)
            msk_f = (
                np.ones(n_tot, dtype=np.bool_)
                if mask is None
                else np.ascontiguousarray(mask, dtype=np.bool_).reshape(-1)
            )
            jit_fn(
                ids_f,
                msk_f,
                self._lut,
                self.emb,
                self._deg_f32,
                self.deg is not None,
                float(self.scale),
                out,
                ok,
                deg,
            )
        return out.reshape(*shape, self.dim), ok.reshape(shape), deg.reshape(shape)

    def lookup(
        self,
        items_array: np.ndarray,
        mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Look up item IDs -> ``(emb [..., dim] float32, ok [...] bool, deg [...] float32)``."""
        if self.use_fast_lut and HAS_NUMBA:
            return self.lookup_numba(items_array, mask)
        return self.lookup_numpy(items_array, mask)

    def ensure_device(self, device: Union[str, torch.device]) -> None:
        dev = torch.device(device)
        dev_str = str(dev)
        if self._g_dev == dev_str and self._g_emb is not None:
            return
        self.release_device()
        ch = 4_000_000
        n = self.n_rows
        t_dt = torch.from_numpy(np.empty((0,), dtype=self.emb.dtype)).dtype
        g_emb = torch.empty((n, self.dim), dtype=t_dt, device=dev)
        for a in range(0, n, ch):
            b = min(n, a + ch)
            g_emb[a:b] = torch.from_numpy(np.array(self.emb[a:b], copy=True)).to(dev, non_blocking=True)
        self._g_emb = g_emb

        if self.items is not None:
            it_dt = torch.int32 if self.items.dtype == np.int32 else torch.int64
            g_items = torch.empty((n,), dtype=it_dt, device=dev)
            for a in range(0, n, ch):
                b = min(n, a + ch)
                g_items[a:b] = torch.from_numpy(np.array(self.items[a:b], copy=True)).to(
                    dev, dtype=it_dt, non_blocking=True
                )
            self._g_items = g_items

        if self.deg is not None:
            deg_dt = torch.from_numpy(np.empty((0,), dtype=self.deg.dtype)).dtype
            g_deg = torch.empty((n,), dtype=deg_dt, device=dev)
            for a in range(0, n, ch):
                b = min(n, a + ch)
                g_deg[a:b] = torch.from_numpy(np.array(self.deg[a:b], copy=True)).to(dev, non_blocking=True)
            self._g_deg = g_deg

        self._g_dev = dev_str

    def release_device(self) -> None:
        self._g_emb = None
        self._g_items = None
        self._g_deg = None
        self._g_dev = None

    @torch.no_grad()
    def lookup_torch(
        self,
        items_t: torch.Tensor,
        mask_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Device-resident Torch lookup with ``<= 1e-6`` parity against ``lookup_numpy``."""
        dev = items_t.device
        self.ensure_device(dev)
        shape = items_t.shape
        out = torch.zeros((*shape, self.dim), dtype=torch.float32, device=dev)
        ok = torch.zeros(shape, dtype=torch.bool, device=dev)
        deg = torch.zeros(shape, dtype=torch.float32, device=dev)
        if self.n_rows == 0 or items_t.numel() == 0:
            return out, ok, deg

        m_t = torch.ones(shape, dtype=torch.bool, device=dev) if mask_t is None else mask_t.bool()
        valid_pos = m_t & (items_t >= 0)
        if not valid_pos.any():
            return out, ok, deg

        q = items_t[valid_pos]
        if self._g_items is not None:
            if self._g_items.dtype == torch.int32:
                in_i32 = q <= 2147483647
                q_s = torch.where(in_i32, q, torch.zeros_like(q)).to(torch.int32).contiguous()
            else:
                in_i32 = None
                q_s = q.to(torch.int64).contiguous()
            idx = torch.searchsorted(self._g_items, q_s)
            in_b = idx < self.n_rows
            if in_i32 is not None:
                in_b = in_b & in_i32
            idx_c = idx.clamp(max=self.n_rows - 1)
            hit = in_b & (self._g_items[idx_c] == q_s)
            hit_idx = idx_c[hit].long()
        else:
            hit = (q >= 0) & (q < self.n_rows)
            hit_idx = q[hit].long()

        if hit.any():
            assert self._g_emb is not None
            v = self._g_emb[hit_idx].float()
            if self.scale != 1.0:
                v = v * self.scale
            nrm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
            good = (nrm[:, 0] > 1e-6) & torch.isfinite(v).all(dim=-1)
            v = torch.where(good[:, None], v / nrm.clamp(min=1e-6), torch.zeros_like(v))
            flat_ok = torch.zeros(q.shape[0], dtype=torch.bool, device=dev)
            flat_vec = torch.zeros((q.shape[0], self.dim), dtype=torch.float32, device=dev)
            flat_deg = torch.zeros(q.shape[0], dtype=torch.float32, device=dev)
            flat_ok[hit] = good
            flat_vec[hit] = v
            if self._g_deg is not None:
                dv = self._g_deg[hit_idx].float()
                dv = torch.where(good & torch.isfinite(dv), dv, torch.zeros_like(dv))
                flat_deg[hit] = dv
            out[valid_pos] = flat_vec
            ok[valid_pos] = flat_ok
            deg[valid_pos] = flat_deg

        return out, ok, deg

    def close(self) -> None:
        self.release_device()
        _close_memmap(self.emb)
        _close_memmap(self.items)
        _close_memmap(self.deg)
        self._lut = None
        self._deg_f32 = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class BehavioralManifoldStore:
    """Manages all 5 regime tables of one behavioral manifold with strict manifest gamma locking."""

    def __init__(self, cfg: BehManifoldConfig) -> None:
        self.cfg = cfg
        self.name: str = cfg.name
        self.dim: int = int(cfg.dim)
        if not cfg.dir_path.strip():
            raise SchemaError(f"BehManifoldConfig({cfg.name!r}) requires non-empty dir_path")
        self.dir_path: Path = Path(cfg.dir_path)
        if not self.dir_path.is_dir():
            raise FileNotFoundError(
                f"Behavioral manifold directory not found for {cfg.name!r}: {self.dir_path}"
            )

        self.manifest: Optional[Dict[str, Any]] = None
        self._load_and_validate_manifest()

        self.tables: Dict[str, BehTable] = {}
        for tname in _BEH_TABLE_NAMES:
            if (self.dir_path / f"{tname}_emb.npy").is_file():
                self.tables[tname] = BehTable(
                    self.dir_path / tname,
                    expected_dim=self.dim,
                    use_fast_lut=cfg.use_fast_lut,
                )
        if not self.tables:
            raise FileNotFoundError(
                f"No beh_*_emb.npy tables found in {self.dir_path} for manifold {cfg.name!r}"
            )

    def _load_and_validate_manifest(self) -> None:
        mpath = self.dir_path / "manifest.json"
        if mpath.is_file():
            with open(mpath, "r", encoding="utf-8") as fp:
                self.manifest = json.load(fp)
        elif self.cfg.required_gamma is not None:
            raise ContractViolationError(
                f"BehManifold({self.name!r}) requires gamma={self.cfg.required_gamma} "
                f"but manifest.json is missing in {self.dir_path}"
            )

        if self.cfg.required_gamma is not None:
            assert self.manifest is not None
            regimes = self.manifest.get("regimes")
            if not isinstance(regimes, dict) or not regimes:
                raise ContractViolationError(
                    f"BehManifold({self.name!r}) manifest.json at {mpath} has no 'regimes' entries"
                )
            req_g = float(self.cfg.required_gamma)
            bad: List[str] = []
            for rname, rec in sorted(regimes.items()):
                if not isinstance(rec, dict) or "gamma" not in rec or rec["gamma"] is None:
                    bad.append(f"{rname}: missing gamma")
                    continue
                gval = float(rec["gamma"])
                if abs(gval - req_g) > 1e-6:
                    bad.append(f"{rname}: gamma={gval} != required {req_g}")
            if bad:
                raise ContractViolationError(
                    f"BehManifold({self.name!r}) gamma lock failed in {mpath}: {bad}"
                )

    def get_table(self, table_name: str) -> BehTable:
        if table_name not in self.tables:
            raise FileNotFoundError(
                f"Behavioral table {table_name!r} not found in {self.dir_path} "
                f"(available: {sorted(self.tables)})"
            )
        return self.tables[table_name]

    def table_name_for_regime(self, regime: str) -> str:
        if regime not in _EVAL_REGIME_TO_TABLE:
            raise SchemaError(
                f"Invalid eval regime {regime!r} for BehavioralManifoldStore; "
                f"expected one of {sorted(_EVAL_REGIME_TO_TABLE)}"
            )
        return _EVAL_REGIME_TO_TABLE[regime]

    def lookup(
        self,
        items_array: np.ndarray,
        mask: Optional[np.ndarray] = None,
        *,
        table_name: Optional[str] = None,
        regime: Optional[str] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Direct lookup on an explicit table or eval regime."""
        if table_name is None:
            if regime is None:
                raise SchemaError("BehavioralManifoldStore.lookup requires table_name or regime")
            table_name = self.table_name_for_regime(regime)
        return self.get_table(table_name).lookup(items_array, mask)

    def lookup_batch(
        self,
        c_items: Union[np.ndarray, torch.Tensor],
        cm: Union[np.ndarray, torch.Tensor],
        h_items: Union[np.ndarray, torch.Tensor],
        hm: Union[np.ndarray, torch.Tensor],
        *,
        regime: str,
        days: Optional[Union[np.ndarray, torch.Tensor]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Dict[str, Any]:
        """Route one batch strictly by day (train) or explicit regime (eval).

        Returns ``{"cb", "hb", "cb_ok", "hb_ok", "c_deg", "h_deg"}``.
        """
        use_torch_path = self.cfg.use_gpu_store and (device is not None)
        if use_torch_path:
            dev = torch.device(device)
            ci_t = c_items.to(dev) if isinstance(c_items, torch.Tensor) else torch.as_tensor(c_items, device=dev)
            cm_t = cm.to(dev).bool() if isinstance(cm, torch.Tensor) else torch.as_tensor(cm, dtype=torch.bool, device=dev)
            hi_t = h_items.to(dev) if isinstance(h_items, torch.Tensor) else torch.as_tensor(h_items, device=dev)
            hm_t = hm.to(dev).bool() if isinstance(hm, torch.Tensor) else torch.as_tensor(hm, dtype=torch.bool, device=dev)

            if regime == "train":
                if days is None:
                    raise SchemaError("regime='train' behavioral routing requires per-feed MSK 'days'")
                days_np = (
                    days.detach().cpu().numpy().astype(np.int64)
                    if isinstance(days, torch.Tensor)
                    else np.asarray(days, dtype=np.int64)
                )
                early = (days_np >= 5) & (days_np <= 9)
                late = days_np >= 10

                cb = torch.zeros((*ci_t.shape, self.dim), dtype=torch.float32, device=dev)
                cb_ok = torch.zeros(ci_t.shape, dtype=torch.bool, device=dev)
                c_deg = torch.zeros(ci_t.shape, dtype=torch.float32, device=dev)
                hb = torch.zeros((*hi_t.shape, self.dim), dtype=torch.float32, device=dev)
                hb_ok = torch.zeros(hi_t.shape, dtype=torch.bool, device=dev)
                h_deg = torch.zeros(hi_t.shape, dtype=torch.float32, device=dev)

                for mask_b, tname in ((early, "beh_tr_d0_4"), (late, "beh_tr_d0_8")):
                    if not mask_b.any():
                        continue
                    tbl = self.get_table(tname)
                    if mask_b.all():
                        cb, cb_ok, c_deg = tbl.lookup_torch(ci_t, cm_t)
                        hb, hb_ok, h_deg = tbl.lookup_torch(hi_t, hm_t)
                    else:
                        idx_t = torch.as_tensor(np.flatnonzero(mask_b), dtype=torch.long, device=dev)
                        cb[idx_t], cb_ok[idx_t], c_deg[idx_t] = tbl.lookup_torch(ci_t[idx_t], cm_t[idx_t])
                        hb[idx_t], hb_ok[idx_t], h_deg[idx_t] = tbl.lookup_torch(hi_t[idx_t], hm_t[idx_t])
                return {
                    "cb": cb,
                    "hb": hb,
                    "cb_ok": cb_ok,
                    "hb_ok": hb_ok,
                    "c_deg": c_deg,
                    "h_deg": h_deg,
                }

            tbl = self.get_table(self.table_name_for_regime(regime))
            cb, cb_ok, c_deg = tbl.lookup_torch(ci_t, cm_t)
            hb, hb_ok, h_deg = tbl.lookup_torch(hi_t, hm_t)
            return {
                "cb": cb,
                "hb": hb,
                "cb_ok": cb_ok,
                "hb_ok": hb_ok,
                "c_deg": c_deg,
                "h_deg": h_deg,
            }

        # CPU Numba O(1) LUT / NumPy searchsorted path (0 GB static VRAM overhead).
        ci_np = c_items.detach().cpu().numpy() if isinstance(c_items, torch.Tensor) else np.asarray(c_items)
        cm_np = cm.detach().cpu().numpy().astype(np.bool_) if isinstance(cm, torch.Tensor) else np.asarray(cm, dtype=np.bool_)
        hi_np = h_items.detach().cpu().numpy() if isinstance(h_items, torch.Tensor) else np.asarray(h_items)
        hm_np = hm.detach().cpu().numpy().astype(np.bool_) if isinstance(hm, torch.Tensor) else np.asarray(hm, dtype=np.bool_)

        if regime == "train":
            if days is None:
                raise SchemaError("regime='train' behavioral routing requires per-feed MSK 'days'")
            days_np = (
                days.detach().cpu().numpy().astype(np.int64)
                if isinstance(days, torch.Tensor)
                else np.asarray(days, dtype=np.int64)
            )
            early = (days_np >= 5) & (days_np <= 9)
            late = days_np >= 10

            cb_np = np.zeros((*ci_np.shape, self.dim), dtype=np.float32)
            cb_ok_np = np.zeros(ci_np.shape, dtype=np.bool_)
            c_deg_np = np.zeros(ci_np.shape, dtype=np.float32)
            hb_np = np.zeros((*hi_np.shape, self.dim), dtype=np.float32)
            hb_ok_np = np.zeros(hi_np.shape, dtype=np.bool_)
            h_deg_np = np.zeros(hi_np.shape, dtype=np.float32)

            for mask_b, tname in ((early, "beh_tr_d0_4"), (late, "beh_tr_d0_8")):
                if not mask_b.any():
                    continue
                tbl = self.get_table(tname)
                if mask_b.all():
                    cb_np, cb_ok_np, c_deg_np = tbl.lookup(ci_np, cm_np)
                    hb_np, hb_ok_np, h_deg_np = tbl.lookup(hi_np, hm_np)
                else:
                    cb_np[mask_b], cb_ok_np[mask_b], c_deg_np[mask_b] = tbl.lookup(ci_np[mask_b], cm_np[mask_b])
                    hb_np[mask_b], hb_ok_np[mask_b], h_deg_np[mask_b] = tbl.lookup(hi_np[mask_b], hm_np[mask_b])
        else:
            tbl = self.get_table(self.table_name_for_regime(regime))
            cb_np, cb_ok_np, c_deg_np = tbl.lookup(ci_np, cm_np)
            hb_np, hb_ok_np, h_deg_np = tbl.lookup(hi_np, hm_np)

        if device is None:
            return {
                "cb": cb_np,
                "hb": hb_np,
                "cb_ok": cb_ok_np,
                "hb_ok": hb_ok_np,
                "c_deg": c_deg_np,
                "h_deg": h_deg_np,
            }

        dev = torch.device(device)
        return {
            "cb": torch.from_numpy(cb_np).to(dev, non_blocking=True),
            "hb": torch.from_numpy(hb_np).to(dev, non_blocking=True),
            "cb_ok": torch.from_numpy(cb_ok_np).to(dev, non_blocking=True),
            "hb_ok": torch.from_numpy(hb_ok_np).to(dev, non_blocking=True),
            "c_deg": torch.from_numpy(c_deg_np).to(dev, non_blocking=True),
            "h_deg": torch.from_numpy(h_deg_np).to(dev, non_blocking=True),
        }

    def close(self) -> None:
        for tbl in self.tables.values():
            tbl.close()
        self.tables.clear()


class MultiBehRouter:
    """Manages 0..N behavioral manifolds with synchronized causal day & explicit eval regime routing."""

    def __init__(self, configs: Sequence[BehManifoldConfig] = ()) -> None:
        self.configs: Tuple[BehManifoldConfig, ...] = tuple(configs)
        self.stores: List[BehavioralManifoldStore] = [
            BehavioralManifoldStore(cfg) for cfg in self.configs if cfg.dir_path.strip()
        ]

    def __len__(self) -> int:
        return len(self.stores)

    def __bool__(self) -> bool:
        return len(self.stores) > 0

    def lookup_batch(
        self,
        c_items: Union[np.ndarray, torch.Tensor],
        cm: Union[np.ndarray, torch.Tensor],
        h_items: Union[np.ndarray, torch.Tensor],
        hm: Union[np.ndarray, torch.Tensor],
        *,
        regime: str,
        days: Optional[Union[np.ndarray, torch.Tensor]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> List[Dict[str, Any]]:
        """Look up all configured manifolds, returning a list of dicts ``[{cb, hb, cb_ok, hb_ok, c_deg, h_deg}]``."""
        return [
            store.lookup_batch(
                c_items=c_items,
                cm=cm,
                h_items=h_items,
                hm=hm,
                regime=regime,
                days=days,
                device=device,
            )
            for store in self.stores
        ]

    def close(self) -> None:
        for st in self.stores:
            st.close()
        self.stores.clear()


__all__ = [
    "HAS_NUMBA",
    "BehTable",
    "BehavioralManifoldStore",
    "MultiBehRouter",
]
