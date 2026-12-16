"""On-the-fly Procrustes O(d) behavioral alignment router and MultiRegimeEvaluator bridge.

Applies regime-routed orthogonal Procrustes matrices `Q in O(d)` (saved by
`scripts/fit_procrustes_beh.py`, zero mutations to `/dev/shm/cache_beh*`):
  - `regime == "train"`:
      - `day <= 4`: OOV (explicit `cb_ok = False`, vectors stay `0.0`)
      - `5 <= day <= 9`: applies `Q_{beh_tr_d0_4}` masked by `cb_ok` / `hb_ok`
      - `day >= 10`: applies `Q_{beh_tr_d0_8}` (reference `I_d`, masked by `cb_ok` / `hb_ok`)
  - `regime == "G"`: applies `Q_{beh_val_G}`
  - `regime in ("P", "PrealOLD", "PrealGAP")`: applies `Q_{beh_val_P}`
  - `regime in ("L", "test")`: applies `Q_{beh_test}`
"""

from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from .plr import ensure_seq_tab_paths

ensure_seq_tab_paths()

from ranker_core.core.types import ContractViolationError, SchemaError  # noqa: E402
from ranker_core.data.beh_store import (  # noqa: E402
    _BEH_TABLE_NAMES,
    _EVAL_REGIME_TO_TABLE,
    MultiBehRouter,
)
from ranker_core.evaluation.multi_regime import MultiRegimeEvaluator  # noqa: E402

_PATCH_LOCK = threading.RLock()


def _check_ortho_np(q: np.ndarray, label: str) -> None:
    if q.ndim != 2 or q.shape[0] != q.shape[1]:
        raise ContractViolationError(f"Procrustes Q for {label} must be square 2D, got {q.shape}")
    qf = np.asarray(q, dtype=np.float64)
    eye = np.eye(qf.shape[0], dtype=np.float64)
    err = float(max(np.max(np.abs(qf.T @ qf - eye)), np.max(np.abs(qf @ qf.T - eye))))
    if err >= 1e-4:
        raise ContractViolationError(f"Procrustes Q for {label} is not orthogonal (err={err:.3e} >= 1e-4)")


def load_procrustes_q_npz(
    npz_path: Union[str, Path],
    stores: Sequence[Any],
) -> List[Dict[str, np.ndarray]]:
    """Load and validate per-store Procrustes Q tables from ``npz_path``."""
    p = Path(npz_path)
    if not p.is_file():
        raise FileNotFoundError(f"Procrustes Q file not found: {p}")

    out: List[Dict[str, np.ndarray]] = []
    with np.load(p, allow_pickle=False) as data:
        if "manifest_json" not in data:
            raise ContractViolationError(f"Procrustes file {p} missing 'manifest_json'")
        manifest = json.loads(str(data["manifest_json"].item()))
        m_list = list(manifest.get("manifolds") or ())
        by_name = {str(m["name"]): m for m in m_list}
        by_dir = {str(m.get("dir_name", "")): m for m in m_list if m.get("dir_name")}

        for st in stores:
            sname = str(getattr(st, "name", ""))
            dname = Path(str(getattr(st, "dir_path", ""))).name
            sdim = int(getattr(st, "dim"))
            rec = by_name.get(sname) or by_dir.get(dname)
            if rec is None:
                raise ContractViolationError(
                    f"Procrustes file {p} has no entry for manifold name={sname!r} dir={dname!r}"
                )
            key_prefix = str(rec["name"])
            if int(rec["dim"]) != sdim:
                raise ContractViolationError(
                    f"Procrustes dim mismatch for {sname!r}: file has {rec['dim']}, store has {sdim}"
                )

            q_map: Dict[str, np.ndarray] = {}
            for tname in _BEH_TABLE_NAMES:
                q_key = f"{key_prefix}__{tname}__Q"
                if q_key not in data:
                    raise ContractViolationError(f"Procrustes file {p} missing key {q_key!r}")
                qm = np.ascontiguousarray(data[q_key], dtype=np.float32)
                if qm.shape != (sdim, sdim):
                    raise ContractViolationError(
                        f"Procrustes matrix {q_key} shape {qm.shape} != {(sdim, sdim)}"
                    )
                _check_ortho_np(qm, f"{sname}/{tname}")
                q_map[tname] = qm
            out.append(q_map)

    return out


class ProcrustesBehRouter:
    """Wrapper around ``MultiBehRouter`` applying exact regime-routed Procrustes ``Q in O(d)``."""

    def __init__(
        self,
        base_router: Any,
        procrustes_q_path: Union[str, Path],
        *,
        allowed_manifolds: Optional[Sequence[str]] = None,
    ) -> None:
        self.base = base_router
        self.procrustes_q_path = str(procrustes_q_path)
        self.stores = list(getattr(base_router, "stores", ()))
        self.configs = tuple(getattr(base_router, "configs", ()))
        self.allowed_manifolds: Optional[Tuple[str, ...]] = (
            tuple(str(x) for x in allowed_manifolds) if allowed_manifolds is not None else None
        )
        self.q_per_store_np: List[Dict[str, np.ndarray]] = load_procrustes_q_npz(procrustes_q_path, self.stores)
        self._active_store_mask: List[bool] = []
        if self.allowed_manifolds is None:
            self._active_store_mask = [True for _ in self.stores]
        else:
            allowed_set = set(self.allowed_manifolds)
            for st in self.stores:
                sname = str(getattr(st, "name", ""))
                dname = Path(str(getattr(st, "dir_path", ""))).name
                self._active_store_mask.append((sname in allowed_set) or (dname in allowed_set))
        self._q_torch_cache: Dict[Tuple[int, str, str], torch.Tensor] = {}

    def __len__(self) -> int:
        return len(self.base)

    def __bool__(self) -> bool:
        return bool(self.base)

    def _q_torch(self, store_idx: int, table_name: str, device: torch.device) -> torch.Tensor:
        key = (int(store_idx), str(table_name), str(device))
        cached = self._q_torch_cache.get(key)
        if cached is not None:
            return cached
        t = torch.from_numpy(self.q_per_store_np[store_idx][table_name]).to(device=device, dtype=torch.float32)
        self._q_torch_cache[key] = t
        return t

    def _rotate_tensor(
        self,
        vec: torch.Tensor,
        ok: torch.Tensor,
        q_t: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = vec.dtype
        ok_f = ok.unsqueeze(-1).float()
        v_safe = torch.nan_to_num(vec.float(), nan=0.0, posinf=0.0, neginf=0.0) * ok_f
        rot = torch.matmul(v_safe, q_t) * ok_f
        return rot.to(dtype=out_dtype)

    def _rotate_numpy(
        self,
        vec: np.ndarray,
        ok: np.ndarray,
        q_np: np.ndarray,
    ) -> np.ndarray:
        ok_f = np.asarray(ok, dtype=np.bool_)[..., None].astype(np.float32)
        v_safe = np.nan_to_num(np.asarray(vec, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0) * ok_f
        return np.ascontiguousarray((v_safe @ q_np) * ok_f, dtype=np.float32)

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
        res_list: List[Dict[str, Any]] = self.base.lookup_batch(
            c_items=c_items,
            cm=cm,
            h_items=h_items,
            hm=hm,
            regime=regime,
            days=days,
            device=device,
        )
        if not res_list:
            return res_list

        if regime == "train":
            if days is None:
                raise SchemaError("regime='train' Procrustes routing requires per-feed MSK 'days'")
            days_np = (
                days.detach().cpu().numpy().astype(np.int64)
                if isinstance(days, torch.Tensor)
                else np.asarray(days, dtype=np.int64)
            )
            early = (days_np >= 5) & (days_np <= 9)
            late = days_np >= 10
            has_early = bool(early.any())
            has_late = bool(late.any())

            for s_idx, bdict in enumerate(res_list):
                if not self._active_store_mask[s_idx]:
                    continue
                cb = bdict["cb"]
                hb = bdict["hb"]
                cb_ok = bdict["cb_ok"]
                hb_ok = bdict["hb_ok"]
                if isinstance(cb, torch.Tensor):
                    dev = cb.device
                    # Zero invalid / d <= 4 OOV rows strictly before/after rotation.
                    cb_out = torch.nan_to_num(cb.float(), nan=0.0, posinf=0.0, neginf=0.0) * cb_ok.unsqueeze(-1).float()
                    hb_out = torch.nan_to_num(hb.float(), nan=0.0, posinf=0.0, neginf=0.0) * hb_ok.unsqueeze(-1).float()
                    if has_early:
                        q_e = self._q_torch(s_idx, "beh_tr_d0_4", dev)
                        if bool(early.all()):
                            cb_out = self._rotate_tensor(cb_out, cb_ok, q_e)
                            hb_out = self._rotate_tensor(hb_out, hb_ok, q_e)
                        else:
                            e_idx = torch.as_tensor(np.flatnonzero(early), dtype=torch.long, device=dev)
                            cb_out[e_idx] = self._rotate_tensor(cb_out[e_idx], cb_ok[e_idx], q_e)
                            hb_out[e_idx] = self._rotate_tensor(hb_out[e_idx], hb_ok[e_idx], q_e)
                    if has_late:
                        q_l = self._q_torch(s_idx, "beh_tr_d0_8", dev)
                        # Only multiply if Q != I (avoids unnecessary matmul on reference split d10..13).
                        q_l_np = self.q_per_store_np[s_idx]["beh_tr_d0_8"]
                        if not np.allclose(q_l_np, np.eye(q_l_np.shape[0], dtype=np.float32), atol=1e-6):
                            if bool(late.all()):
                                cb_out = self._rotate_tensor(cb_out, cb_ok, q_l)
                                hb_out = self._rotate_tensor(hb_out, hb_ok, q_l)
                            else:
                                l_idx = torch.as_tensor(np.flatnonzero(late), dtype=torch.long, device=dev)
                                cb_out[l_idx] = self._rotate_tensor(cb_out[l_idx], cb_ok[l_idx], q_l)
                                hb_out[l_idx] = self._rotate_tensor(hb_out[l_idx], hb_ok[l_idx], q_l)
                    bdict["cb"] = cb_out.to(dtype=cb.dtype)
                    bdict["hb"] = hb_out.to(dtype=hb.dtype)
                else:
                    cb_out_np = self._rotate_numpy(cb, cb_ok, np.eye(cb.shape[-1], dtype=np.float32))
                    hb_out_np = self._rotate_numpy(hb, hb_ok, np.eye(hb.shape[-1], dtype=np.float32))
                    if has_early:
                        q_e_np = self.q_per_store_np[s_idx]["beh_tr_d0_4"]
                        cb_out_np[early] = self._rotate_numpy(cb_out_np[early], cb_ok[early], q_e_np)
                        hb_out_np[early] = self._rotate_numpy(hb_out_np[early], hb_ok[early], q_e_np)
                    if has_late:
                        q_l_np = self.q_per_store_np[s_idx]["beh_tr_d0_8"]
                        if not np.allclose(q_l_np, np.eye(q_l_np.shape[0], dtype=np.float32), atol=1e-6):
                            cb_out_np[late] = self._rotate_numpy(cb_out_np[late], cb_ok[late], q_l_np)
                            hb_out_np[late] = self._rotate_numpy(hb_out_np[late], hb_ok[late], q_l_np)
                    bdict["cb"] = cb_out_np
                    bdict["hb"] = hb_out_np
            return res_list

        if regime not in _EVAL_REGIME_TO_TABLE:
            raise SchemaError(f"Unknown eval regime {regime!r} for ProcrustesBehRouter")
        tname = _EVAL_REGIME_TO_TABLE[regime]
        for s_idx, bdict in enumerate(res_list):
            if not self._active_store_mask[s_idx]:
                continue
            cb = bdict["cb"]
            hb = bdict["hb"]
            cb_ok = bdict["cb_ok"]
            hb_ok = bdict["hb_ok"]
            if isinstance(cb, torch.Tensor):
                q_t = self._q_torch(s_idx, tname, cb.device)
                bdict["cb"] = self._rotate_tensor(cb, cb_ok, q_t)
                bdict["hb"] = self._rotate_tensor(hb, hb_ok, q_t)
            else:
                q_np = self.q_per_store_np[s_idx][tname]
                bdict["cb"] = self._rotate_numpy(cb, cb_ok, q_np)
                bdict["hb"] = self._rotate_numpy(hb, hb_ok, q_np)
        return res_list

    def close(self) -> None:
        self._q_torch_cache.clear()
        self.base.close()


@contextlib.contextmanager
def patched_multi_beh_router(
    procrustes_q_path: Union[str, Path],
    *,
    allowed_manifolds: Optional[Sequence[str]] = None,
) -> Iterator[None]:
    """Thread-safe context manager hooking ``ranker_core.data.beh_store.MultiBehRouter`` for eval."""
    import ranker_core.data.beh_store as beh_mod

    q_path = str(procrustes_q_path).strip()
    if not q_path:
        yield
        return

    with _PATCH_LOCK:
        orig_cls = beh_mod.MultiBehRouter

        def _wrapped_multi_beh_router(configs: Sequence[Any] = ()) -> Any:
            base = orig_cls(configs)
            if len(base) == 0:
                return base
            return ProcrustesBehRouter(base, q_path, allowed_manifolds=allowed_manifolds)

        beh_mod.MultiBehRouter = _wrapped_multi_beh_router  # type: ignore[assignment]
        try:
            yield
        finally:
            beh_mod.MultiBehRouter = orig_cls  # type: ignore[assignment]


class ProcrustesMultiRegimeEvaluator(MultiRegimeEvaluator):
    """Subclass of ``MultiRegimeEvaluator`` preserving all anti-leakage/sym guards with Procrustes & Spec-Ops."""

    def __init__(
        self,
        *args: Any,
        procrustes_q_path: Union[str, Path] = "",
        allowed_manifolds: Optional[Sequence[str]] = None,
        xp_imp_dir: Union[str, Path] = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.procrustes_q_path = str(procrustes_q_path).strip()
        self.allowed_manifolds: Optional[Tuple[str, ...]] = (
            tuple(str(x) for x in allowed_manifolds) if allowed_manifolds is not None else None
        )
        self.xp_imp_dir = str(xp_imp_dir).strip()

    def _predict_with_runtime(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, Optional[Any]]:
        from .specops import XpImpC50Store, patched_eval_batch_transfer_xp

        xp_store = XpImpC50Store(self.xp_imp_dir) if self.xp_imp_dir else None
        try:
            with patched_multi_beh_router(
                self.procrustes_q_path, allowed_manifolds=self.allowed_manifolds
            ), patched_eval_batch_transfer_xp(xp_store):
                return super()._predict_with_runtime(*args, **kwargs)
        finally:
            if xp_store is not None:
                xp_store.close()


__all__ = [
    "ProcrustesBehRouter",
    "ProcrustesMultiRegimeEvaluator",
    "load_procrustes_q_npz",
    "patched_multi_beh_router",
]
