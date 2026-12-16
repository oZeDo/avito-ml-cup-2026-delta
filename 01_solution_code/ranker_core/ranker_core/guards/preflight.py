"""Pre-training invariant suite (G1-G5): config, schema, artifacts, live model bugs, hardware."""

from __future__ import annotations

import copy
import ctypes
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..core.config import ExperimentConfig, PathConfig
from ..core.provenance import head1m_sha16
from ..core.types import (
    F5V2_TRIO,
    ContractViolationError,
    LeakageDetectedError,
    SchemaError,
)

_REQUIRED_BEH_REGIMES: Tuple[str, ...] = ("tr_d0_4", "tr_d0_8", "val_G", "val_P", "test")
_CAND_2D_KEYS: Tuple[str, ...] = ("cc", "cm", "c_ok", "pos", "last", "y", "ci", "tz", "rows")
_CAND_3D_KEYS: Tuple[str, ...] = ("C", "f", "ca")
_LOGGER = logging.getLogger("ranker_core.preflight")


@dataclass
class PreflightCheckResult:
    """Single preflight gate check outcome."""

    name: str
    passed: bool
    detail: str = ""
    severity: str = "contract"  # "contract" | "schema" | "leakage"


@dataclass
class PreflightReport:
    """Aggregated G1-G5 preflight report."""

    passed: bool
    checks: List[PreflightCheckResult] = field(default_factory=list)
    summary: str = ""

    @property
    def failed_checks(self) -> List[PreflightCheckResult]:
        return [c for c in self.checks if not c.passed]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "summary": self.summary,
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail, "severity": c.severity}
                for c in self.checks
            ],
        }


def _extract_score(out: Any) -> torch.Tensor:
    if hasattr(out, "score"):
        return out.score
    if isinstance(out, tuple):
        return out[0]
    return out


def _clone_batch_to_device(obj: Any, device: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.detach().clone().to(device)
    if isinstance(obj, dict):
        return {k: _clone_batch_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_batch_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_clone_batch_to_device(v, device) for v in obj)
    return copy.deepcopy(obj)


def _permute_batch_candidates(
    batch: Dict[str, Any],
    perms: List[torch.Tensor],
) -> Dict[str, Any]:
    """Apply per-feed candidate permutations ``perms[b]`` (length M) across all candidate tensors."""
    out = _clone_batch_to_device(batch, perms[0].device)
    bsz, m = out["cm"].shape
    idx_2d = torch.stack(perms, dim=0)  # [B, M]

    def _gather_cand(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 2 and t.shape[0] == bsz and t.shape[1] == m:
            return torch.gather(t, 1, idx_2d)
        if t.ndim == 3 and t.shape[0] == bsz and t.shape[1] == m:
            return torch.gather(t, 1, idx_2d.unsqueeze(-1).expand(-1, -1, t.shape[-1]))
        return t

    for k in _CAND_2D_KEYS + _CAND_3D_KEYS:
        if k in out and torch.is_tensor(out[k]):
            out[k] = _gather_cand(out[k])

    if "beh" in out and isinstance(out["beh"], list):
        new_beh = []
        for entry in out["beh"]:
            if isinstance(entry, dict):
                e2 = dict(entry)
                for bk in ("cb", "cb_ok", "c_deg"):
                    if bk in e2 and torch.is_tensor(e2[bk]):
                        e2[bk] = _gather_cand(e2[bk])
                new_beh.append(e2)
            else:
                new_beh.append(entry)
        out["beh"] = new_beh

    if "extra_feats" in out and isinstance(out["extra_feats"], dict):
        out["extra_feats"] = {
            ek: (_gather_cand(ev) if (torch.is_tensor(ev) and ev.ndim == 3) else ev)
            for ek, ev in out["extra_feats"].items()
        }

    return out


def _slice_batch_feed(batch: Dict[str, Any], feed_idx: int, *, trim_pad: bool = True) -> Dict[str, Any]:
    """Extract single feed ``feed_idx`` as a batch of size 1, optionally trimming trailing padding."""
    cm_row = batch["cm"][feed_idx].bool()
    bsz, m = batch["cm"].shape
    valid_cnt = int(cm_row.sum().item())
    # Only trim if valid candidates form a contiguous prefix (the standard batcher invariant).
    can_trim = trim_pad and valid_cnt >= 1 and bool(cm_row[:valid_cnt].all().item())
    m_keep = valid_cnt if can_trim else m

    hm_row = batch["hm"][feed_idx].bool() if "hm" in batch and torch.is_tensor(batch["hm"]) else None
    h_len = batch["hm"].shape[1] if hm_row is not None else 0
    h_keep = h_len
    if hm_row is not None and trim_pad:
        h_valid = int(hm_row.sum().item())
        if h_valid >= 1 and bool(hm_row[:h_valid].all().item()):
            h_keep = h_valid

    def _slice_tensor(key: str, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0 or t.shape[0] != bsz:
            return t.clone()
        s = t[feed_idx : feed_idx + 1].clone()
        if key in _CAND_2D_KEYS + _CAND_3D_KEYS and s.ndim >= 2 and s.shape[1] == m:
            s = s[:, :m_keep]
        elif key in ("H", "hc", "et", "es", "hm", "h_ok", "hi") and s.ndim >= 2 and s.shape[1] == h_len:
            s = s[:, :h_keep]
        return s

    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = _slice_tensor(k, v)
        elif k == "beh" and isinstance(v, list):
            new_beh = []
            for entry in v:
                if isinstance(entry, dict):
                    e2 = {}
                    for bk, bv in entry.items():
                        if torch.is_tensor(bv) and bv.shape[0] == bsz:
                            s = bv[feed_idx : feed_idx + 1].clone()
                            if bk in ("cb", "cb_ok", "c_deg") and s.ndim >= 2 and s.shape[1] == m:
                                s = s[:, :m_keep]
                            elif bk in ("hb", "hb_ok", "h_deg") and s.ndim >= 2 and s.shape[1] == h_len:
                                s = s[:, :h_keep]
                            e2[bk] = s
                        else:
                            e2[bk] = copy.deepcopy(bv)
                    new_beh.append(e2)
                else:
                    new_beh.append(copy.deepcopy(entry))
            out[k] = new_beh
        elif k == "extra_feats" and isinstance(v, dict):
            ef_out = {}
            for ek, ev in v.items():
                if torch.is_tensor(ev) and ev.shape[0] == bsz:
                    s = ev[feed_idx : feed_idx + 1].clone()
                    if s.ndim == 3 and s.shape[1] == m:
                        s = s[:, :m_keep]
                    ef_out[ek] = s
                else:
                    ef_out[ek] = copy.deepcopy(ev)
            out[k] = ef_out
        else:
            out[k] = copy.deepcopy(v)
    return out


def _get_system_ram_gb() -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Return ``(free_phys_gb, total_phys_gb, avail_commit_gb, total_commit_gb)``."""
    if os.name == "nt":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = float(1 << 30)
                return (
                    stat.ullAvailPhys / gb,
                    stat.ullTotalPhys / gb,
                    stat.ullAvailPageFile / gb,
                    stat.ullTotalPageFile / gb,
                )
        except Exception:
            return None, None, None, None
    elif Path("/proc/meminfo").is_file():
        try:
            info: Dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1])
            tot = info.get("MemTotal")
            avail = info.get("MemAvailable", info.get("MemFree"))
            if tot and avail:
                return avail / (1024.0 * 1024.0), tot / (1024.0 * 1024.0), None, None
        except Exception:
            return None, None, None, None
    return None, None, None, None


def _check_g1_config(config: ExperimentConfig) -> List[PreflightCheckResult]:
    results: List[PreflightCheckResult] = []
    try:
        config.validate()
        results.append(PreflightCheckResult("G1.config_validate", True, "All 8 config contracts passed"))
    except LeakageDetectedError as exc:
        results.append(PreflightCheckResult("G1.config_validate", False, str(exc), severity="leakage"))
    except SchemaError as exc:
        results.append(PreflightCheckResult("G1.config_validate", False, str(exc), severity="schema"))
    except Exception as exc:
        results.append(PreflightCheckResult("G1.config_validate", False, str(exc), severity="contract"))

    if config.data.feed_set == "full" and config.eval.export_s1 and (not config.data.user_fold.strip()):
        results.append(
            PreflightCheckResult(
                "G1.full_export_s1_leak",
                False,
                "data.feed_set=='full' with eval.export_s1=True and empty data.user_fold "
                "leaks train feeds into S1 OOF export",
                severity="leakage",
            )
        )
    elif config.data.feed_set == "full" and config.eval.export_s1:
        results.append(
            PreflightCheckResult(
                "G1.full_export_s1_leak",
                True,
                f"full+export_s1 allowed with strict user_fold isolation ({config.data.user_fold!r})",
            )
        )
    else:
        results.append(PreflightCheckResult("G1.full_export_s1_leak", True, "No full+export_s1 leak"))
    return results


def _check_g2_causal_schema(
    config: ExperimentConfig,
    causal_store: Any,
) -> List[PreflightCheckResult]:
    results: List[PreflightCheckResult] = []
    if causal_store is None:
        return results

    schema = causal_store.schema_dict() if hasattr(causal_store, "schema_dict") else {}
    kept_names = tuple(getattr(causal_store, "kept_col_names", schema.get("kept_col_names", ())))
    kept_set = set(kept_names)
    raw_names_obj = getattr(
        causal_store,
        "all_col_names",
        getattr(causal_store, "raw_col_names", schema.get("all_col_names", schema.get("raw_col_names", None))),
    )
    raw_set = set(raw_names_obj) if raw_names_obj is not None else None
    valid_universe = raw_set if raw_set is not None else kept_set

    # Expected dimension check.
    store_dim = int(getattr(causal_store, "caus_dim", len(kept_names)))
    exp_dim = config.effective_caus_dim
    if config.causal.enabled and exp_dim > 0 and store_dim != exp_dim:
        results.append(
            PreflightCheckResult(
                "G2.caus_dim",
                False,
                f"causal_store.caus_dim={store_dim} != config.effective_caus_dim={exp_dim}",
                severity="schema",
            )
        )
    else:
        results.append(PreflightCheckResult("G2.caus_dim", True, f"caus_dim={store_dim}"))

    # Check prv_drop_cols membership.
    if "f5v2_stay" in config.causal.prv_drop_cols:
        results.append(
            PreflightCheckResult(
                "G2.prv_drop_cols",
                False,
                "Forbidden stale typo 'f5v2_stay' in causal.prv_drop_cols",
                severity="schema",
            )
        )
    else:
        missing_prv = [c for c in config.causal.prv_drop_cols if c not in valid_universe]
        if missing_prv:
            results.append(
                PreflightCheckResult(
                    "G2.prv_drop_cols",
                    False,
                    f"prv_drop_cols missing from causal_store schema: {missing_prv}",
                    severity="schema",
                )
            )
        else:
            results.append(
                PreflightCheckResult(
                    "G2.prv_drop_cols",
                    True,
                    f"All {len(config.causal.prv_drop_cols)} prv_drop_cols exist in schema",
                )
            )

    # Check F5V2_TRIO active when prv_drop > 0.
    if config.causal.enabled and config.causal.prv_drop > 0.0:
        missing_trio = [
            c for c in F5V2_TRIO if (c not in config.causal.prv_drop_cols) or (c not in kept_set)
        ]
        prv_idx = getattr(causal_store, "prv_drop_indices", None)
        trio_active_ok = (len(missing_trio) == 0) and (
            prv_idx is None or len(prv_idx) >= len(F5V2_TRIO)
        )
        if not trio_active_ok:
            results.append(
                PreflightCheckResult(
                    "G2.f5v2_trio_active",
                    False,
                    f"prv_drop={config.causal.prv_drop} > 0 requires active F5V2_TRIO={F5V2_TRIO}; "
                    f"missing={missing_trio}",
                    severity="schema",
                )
            )
        else:
            results.append(PreflightCheckResult("G2.f5v2_trio_active", True, "F5V2_TRIO active"))

    # Check bd_always_cols membership.
    bd_cols = config.causal.resolved_bd_always_cols()
    if bd_cols:
        missing_bd = [c for c in bd_cols if c not in valid_universe]
        if missing_bd:
            results.append(
                PreflightCheckResult(
                    "G2.bd_always_cols",
                    False,
                    f"bd_always_cols missing from causal_store schema: {missing_bd}",
                    severity="schema",
                )
            )
        else:
            results.append(
                PreflightCheckResult(
                    "G2.bd_always_cols",
                    True,
                    f"All {len(bd_cols)} bd_always_cols exist in schema",
                )
            )

    # Check drop_cols validity: none may leak into kept_col_names, and if raw_set is exposed all must exist.
    leaked_drops = [c for c in config.causal.drop_cols if c in kept_set]
    unknown_drops = [c for c in config.causal.drop_cols if raw_set is not None and c not in raw_set]
    if leaked_drops or unknown_drops:
        results.append(
            PreflightCheckResult(
                "G2.drop_cols",
                False,
                f"drop_cols mismatch: leaked_into_kept={leaked_drops}, unknown_in_raw={unknown_drops}",
                severity="schema",
            )
        )
    else:
        results.append(
            PreflightCheckResult(
                "G2.drop_cols",
                True,
                f"All {len(config.causal.drop_cols)} drop_cols cleanly excluded",
            )
        )
    return results


def _check_g3_artifacts(
    config: ExperimentConfig,
    causal_store: Any,
    beh_router: Any,
    extra_stores: Sequence[Any],
    check_preal_root: bool,
    *,
    check_train_rf: bool = False,
) -> List[PreflightCheckResult]:
    results: List[PreflightCheckResult] = []

    # 1. symcand SHA-16 check when symcand block is active on real data (skip synthetic workspaces).
    if config.causal.enabled and "symcand" in config.causal.blocks and config.data.feed_set != "synthetic":
        sym_path: Optional[Path] = None
        if causal_store is not None and hasattr(causal_store, "regime_roots"):
            tr_root = causal_store.regime_roots.get("train")
            if tr_root:
                cand_p = Path(tr_root) / "symcand.npy"
                if cand_p.is_file():
                    sym_path = cand_p
        if sym_path is None and config.paths.causal_root:
            lag0 = config.data.lags[0] if config.data.lags else "5"
            cand_p = Path(config.paths.causal_root) / f"train_lag{lag0}" / "symcand.npy"
            if cand_p.is_file():
                sym_path = cand_p

        if sym_path is None:
            results.append(
                PreflightCheckResult(
                    "G3.symcand_sha16",
                    False,
                    f"symcand block is active on real data (feed_set={config.data.feed_set!r}) "
                    "but symcand.npy was not found in train causal root",
                    severity="contract",
                )
            )
        else:
            actual_sha = head1m_sha16(sym_path)
            exp_sha = config.expected_symcand_sha
            if actual_sha != exp_sha:
                results.append(
                    PreflightCheckResult(
                        "G3.symcand_sha16",
                        False,
                        f"symcand SHA-16 mismatch at {sym_path}: got {actual_sha}, expected {exp_sha} "
                        f"(symcand_mode={config.causal.symcand_mode!r})",
                        severity="contract",
                    )
                )
            else:
                results.append(
                    PreflightCheckResult("G3.symcand_sha16", True, f"symcand SHA-16={actual_sha}")
                )

    # 2. beh_router gamma lock & 5 regimes.
    if beh_router is not None:
        stores = getattr(beh_router, "stores", None)
        if stores is None:
            stores = [beh_router]
        for idx, st in enumerate(stores):
            st_name = getattr(st, "name", getattr(getattr(st, "cfg", None), "name", f"beh_{idx}"))
            manifest = getattr(st, "manifest", None)
            req_gamma = getattr(getattr(st, "cfg", None), "required_gamma", None)
            regimes_obj = getattr(st, "regimes", getattr(st, "_tables", getattr(st, "tables", None)))

            missing_regimes: List[str] = []
            if isinstance(regimes_obj, Mapping):
                missing_regimes = [
                    r
                    for r in _REQUIRED_BEH_REGIMES
                    if (r not in regimes_obj and f"beh_{r}" not in regimes_obj)
                ]
            elif hasattr(st, "dir_path") or hasattr(getattr(st, "cfg", None), "dir_path"):
                dpath = Path(getattr(st, "dir_path", getattr(st.cfg, "dir_path", "")))
                if dpath.is_dir():
                    missing_regimes = [
                        r for r in _REQUIRED_BEH_REGIMES if not (dpath / f"beh_{r}_emb.npy").is_file()
                    ]
            if missing_regimes:
                results.append(
                    PreflightCheckResult(
                        f"G3.beh_regimes[{st_name}]",
                        False,
                        f"Behavioral store {st_name!r} missing required regimes: {missing_regimes}",
                        severity="contract",
                    )
                )
            else:
                results.append(
                    PreflightCheckResult(
                        f"G3.beh_regimes[{st_name}]",
                        True,
                        f"All 5 regimes verified for {st_name!r}",
                    )
                )

            if req_gamma is not None:
                if not isinstance(manifest, Mapping):
                    results.append(
                        PreflightCheckResult(
                            f"G3.beh_gamma[{st_name}]",
                            False,
                            f"required_gamma={req_gamma} configured for {st_name!r} but manifest.json metadata is missing",
                            severity="contract",
                        )
                    )
                else:
                    bad_gammas: Dict[str, Any] = {}
                    if "gamma" in manifest and abs(float(manifest["gamma"]) - float(req_gamma)) > 1e-6:
                        bad_gammas["global"] = manifest["gamma"]
                    reg_meta = manifest.get("regimes")
                    if isinstance(reg_meta, Mapping):
                        for rk, rv in reg_meta.items():
                            if isinstance(rv, Mapping) and "gamma" in rv:
                                if abs(float(rv["gamma"]) - float(req_gamma)) > 1e-6:
                                    bad_gammas[str(rk)] = rv["gamma"]
                    if bad_gammas:
                        results.append(
                            PreflightCheckResult(
                                f"G3.beh_gamma[{st_name}]",
                                False,
                                f"Gamma lock mismatch for {st_name!r} (required={req_gamma}): {bad_gammas}",
                                severity="contract",
                            )
                        )
                    else:
                        results.append(
                            PreflightCheckResult(
                                f"G3.beh_gamma[{st_name}]",
                                True,
                                f"Gamma={req_gamma} locked for {st_name!r}",
                            )
                        )

    # 3. extra_stores completeness (strict: never silently pass without verifying disk presence).
    for idx, estore in enumerate(extra_stores):
        ename = getattr(estore, "name", getattr(getattr(estore, "cfg", None), "name", f"extra_{idx}"))
        try:
            res: Any = None
            if hasattr(estore, "verify_regimes"):
                try:
                    res = estore.verify_regimes(
                        config.eval.regimes,
                        include_train=True,
                        include_test=bool(config.eval.eval_test),
                    )
                except TypeError:
                    res = estore.verify_regimes(config.eval.regimes)
            elif hasattr(estore, "available_regimes"):
                avail = set(estore.available_regimes())
                miss = [r for r in config.eval.regimes if r not in avail]
                if miss:
                    raise FileNotFoundError(f"Missing regimes {miss} in extra_store {ename!r}")
            else:
                raise ContractViolationError(
                    f"Extra store {ename!r} lacks verify_regimes()/available_regimes() verification method"
                )
            detail = f"Extra store {ename!r} verified ({len(config.eval.regimes)} eval regimes)"
            aliases = list(res.get("explicit_aliases", ())) if isinstance(res, Mapping) else []
            if aliases:
                alias_str = "; ".join(str(a) for a in aliases)
                _LOGGER.warning("[PREFLIGHT] Extra store %r explicit regime aliases: %s", ename, alias_str)
                detail = f"{detail} | EXPLICIT ALIASES: {alias_str}"
            results.append(
                PreflightCheckResult(f"G3.extra_store[{ename}]", True, detail)
            )
        except Exception as exc:
            results.append(
                PreflightCheckResult(f"G3.extra_store[{ename}]", False, str(exc), severity="contract")
            )

    # 4. Teacher file shape & finite fraction when distillation enabled.
    if config.loss.distill_w > 0.0:
        tpath = Path(config.loss.teacher_path)
        if not tpath.is_file():
            results.append(
                PreflightCheckResult(
                    "G3.teacher_file",
                    False,
                    f"loss.distill_w={config.loss.distill_w} > 0 but teacher_path not found: {tpath}",
                    severity="contract",
                )
            )
        else:
            try:
                tarr = np.load(tpath, mmap_mode="r")
                try:
                    if tarr.ndim != 1 or tarr.size == 0:
                        raise ContractViolationError(
                            f"Expected non-empty 1D teacher array at {tpath}, got shape={tarr.shape}"
                        )
                    n_total = int(tarr.size)
                    tshape = tuple(int(x) for x in tarr.shape)

                    # Verify length against train split metadata when available.
                    if config.paths.cache_dir and (
                        config.data.feed_set != "synthetic"
                        or config.paths.cache_dir != PathConfig().cache_dir
                    ):
                        tr_meta = Path(config.paths.cache_dir) / "train" / "meta.json"
                        if tr_meta.is_file():
                            meta_obj = json.loads(tr_meta.read_text(encoding="utf-8"))
                            exp_cands = meta_obj.get("cands")
                            if exp_cands is not None and int(exp_cands) != n_total:
                                raise ContractViolationError(
                                    f"Teacher array {tpath} length {n_total} != train cands {int(exp_cands)}"
                                )

                    # Multi-window + strided finiteness check across [0, n_total) so d5s1-only
                    # teachers with a NaN d0..4 prefix pass while all-NaN or Inf teachers fail.
                    win = min(n_total, 50_000)
                    mid_start = max(0, (n_total - win) // 2)
                    tail_start = max(0, n_total - win)
                    windows = [
                        np.asarray(tarr[:win], dtype=np.float64),
                        np.asarray(tarr[mid_start : mid_start + win], dtype=np.float64),
                        np.asarray(tarr[tail_start:], dtype=np.float64),
                    ]
                    if n_total > 3 * win:
                        stride = max(1, n_total // 50_000)
                        windows.append(np.asarray(tarr[::stride], dtype=np.float64))
                    sample = np.concatenate(windows, axis=0)
                    if np.isinf(sample).any():
                        raise ContractViolationError(f"Teacher array {tpath} contains +/-Inf values")
                    fin_frac = float(np.isfinite(sample).mean())
                    if fin_frac <= 0.0:
                        raise ContractViolationError(f"Teacher array {tpath} has 0.0 finite fraction")
                finally:
                    mm = getattr(tarr, "_mmap", None)
                    if mm is not None:
                        try:
                            mm.close()
                        except Exception:
                            pass
                    del tarr
                results.append(
                    PreflightCheckResult(
                        "G3.teacher_file",
                        True,
                        f"teacher shape={tshape}, sample_finite_frac={fin_frac:.4f}",
                    )
                )
            except Exception as exc:
                results.append(
                    PreflightCheckResult("G3.teacher_file", False, str(exc), severity="contract")
                )

    # 5. Preal root check if requested (supports explicit regime_roots or auto PrealGAP assembly).
    if check_preal_root:
        preal_keys = [r for r in config.eval.regimes if r.startswith("Preal")]
        for rk in preal_keys:
            rpath = config.paths.regime_roots.get(rk, "")
            if rpath and Path(rpath).exists():
                results.append(
                    PreflightCheckResult(f"G3.preal_root[{rk}]", True, f"{rk} root={rpath}")
                )
            elif rk == "PrealGAP" and config.paths.causal_root:
                try:
                    from ..evaluation.multi_regime import build_preal_gap_view

                    base_cr = Path(config.paths.causal_root)
                    view = build_preal_gap_view(
                        base_causal_root=base_cr,
                        inval_root=base_cr / "inval",
                        gap14_root=base_cr / "gap14",
                        val_sym_root=base_cr / "val",
                    )
                    results.append(
                        PreflightCheckResult(
                            f"G3.preal_root[{rk}]",
                            True,
                            f"PrealGAP block_dirs verified ({len(view.get('block_paths', {}))} blocks)",
                        )
                    )
                except Exception as exc:
                    results.append(
                        PreflightCheckResult(
                            f"G3.preal_root[{rk}]",
                            False,
                            f"Required PrealGAP view assembly failed: {exc}",
                            severity="contract",
                        )
                    )
            else:
                results.append(
                    PreflightCheckResult(
                        f"G3.preal_root[{rk}]",
                        False,
                        f"Required Preal regime root {rk!r} missing or does not exist: {rpath!r}",
                        severity="contract",
                    )
                )

    # 6. Train rf==1 mask check on real data (never silently default to all-rf1).
    if check_train_rf and config.data.feed_set != "synthetic":
        work_dir = config.paths.work_dir.strip()
        rf_path = Path(work_dir) / "train_rand_feeds.npy" if work_dir else None
        if rf_path is None or not rf_path.is_file():
            results.append(
                PreflightCheckResult(
                    "G3.train_rf_mask",
                    False,
                    f"Real training requires train_rand_feeds.npy under paths.work_dir={work_dir!r} "
                    "(silent all-rf1 fallback would corrupt aux_pos and rf_w)",
                    severity="contract",
                )
            )
        else:
            try:
                raw_rf = np.load(rf_path)
                if raw_rf.size == 0:
                    raise ContractViolationError(f"{rf_path} is empty")
                if raw_rf.dtype == np.bool_ and raw_rf.size >= 100:
                    n_rf1 = int(raw_rf.sum())
                    if n_rf1 == 0 or n_rf1 == int(raw_rf.size):
                        raise ContractViolationError(
                            f"{rf_path} is degenerate ({n_rf1}/{int(raw_rf.size)} rf==1 feeds)"
                        )
                results.append(
                    PreflightCheckResult(
                        "G3.train_rf_mask",
                        True,
                        f"train_rand_feeds.npy verified at {rf_path} (len={raw_rf.size:,})",
                    )
                )
            except Exception as exc:
                results.append(
                    PreflightCheckResult("G3.train_rf_mask", False, str(exc), severity="contract")
                )

    return results


def _has_distinct_candidate_inputs(batch: Mapping[str, Any], feed_idx: int) -> bool:
    """Check whether valid candidates in ``feed_idx`` have distinct dense features."""
    cm_row = batch["cm"][feed_idx].bool()
    valid_idx = torch.where(cm_row)[0]
    m = int(valid_idx.numel())
    if m < 2:
        return False
    parts = []
    for k in ("C", "f", "ca"):
        if k in batch and torch.is_tensor(batch[k]):
            t = batch[k][feed_idx, valid_idx].detach().float()
            t = torch.nan_to_num(t, nan=-999.0)
            parts.append(t.reshape(m, -1))
    if not parts:
        return False
    mat = torch.cat(parts, dim=-1).cpu().numpy()
    # Check pairwise minimum L1 distance between sorted rows (fast O(m log m) check).
    order = np.lexsort(mat.T[::-1])
    sorted_mat = mat[order]
    diffs = np.abs(sorted_mat[1:] - sorted_mat[:-1]).max(axis=1)
    return bool(np.all(diffs > 1e-7))


def _check_g4_model_invariants(
    config: ExperimentConfig,
    model: nn.Module,
    sample_batch: Mapping[str, Any],
    pos_bias: Optional[nn.Module],
) -> List[PreflightCheckResult]:
    results: List[PreflightCheckResult] = []
    try:
        param0 = next(model.parameters())
        device = param0.device
    except StopIteration:
        device = torch.device("cpu")

    batch = _clone_batch_to_device(dict(sample_batch), device)
    if "cm" not in batch or batch["cm"].ndim != 2 or batch["cm"].shape[0] < 2:
        results.append(
            PreflightCheckResult(
                "G4.sample_batch",
                False,
                f"G4 model invariants require sample_batch with B >= 2 feeds, "
                f"got cm={tuple(batch['cm'].shape) if 'cm' in batch else None}",
                severity="contract",
            )
        )
        return results

    was_training = model.training
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

    try:
        model.eval()
        bsz, m = batch["cm"].shape

        with torch.no_grad():
            base_out = model(batch)
            base_score = _extract_score(base_out)

        # G4.1 Candidate Permutation Equivariance.
        try:
            gen = torch.Generator(device="cpu").manual_seed(12345)
            perms: List[torch.Tensor] = []
            inv_perms: List[torch.Tensor] = []
            for b in range(bsz):
                p = torch.arange(m, device="cpu", dtype=torch.long)
                valid_pos = torch.where(batch["cm"][b].detach().cpu().bool())[0]
                nv = int(valid_pos.numel())
                if nv >= 2:
                    rp = torch.randperm(nv, generator=gen)
                    if torch.equal(rp, torch.arange(nv)):
                        rp = torch.roll(rp, shifts=1)
                    p[valid_pos] = valid_pos[rp]
                inv_p = torch.argsort(p)
                perms.append(p.to(device))
                inv_perms.append(inv_p.to(device))

            perm_batch = _permute_batch_candidates(batch, perms)
            with torch.no_grad():
                perm_score = _extract_score(model(perm_batch))
            inv_idx = torch.stack(inv_perms, dim=0)
            unperm_score = torch.gather(perm_score, 1, inv_idx)
            cm_b = batch["cm"].bool()
            max_diff = float((unperm_score.float()[cm_b] - base_score.float()[cm_b]).abs().max().item())
            passed = np.isfinite(max_diff) and max_diff < 1e-4
            results.append(
                PreflightCheckResult(
                    "G4.1.permutation_equivariance",
                    passed,
                    f"max_diff={max_diff:.3e} (tol=1e-4)",
                )
            )
        except Exception as exc:
            results.append(PreflightCheckResult("G4.1.permutation_equivariance", False, str(exc)))

        # G4.2 Batch-Size Invariance: eval([f0, f1]) vs [eval(f0), eval(f1)].
        try:
            pair_batch = {
                k: (v[:2].clone() if torch.is_tensor(v) and v.ndim >= 1 and v.shape[0] == bsz else v)
                for k, v in batch.items()
            }
            if "beh" in batch and isinstance(batch["beh"], list):
                pair_batch["beh"] = [
                    {
                        bk: (bv[:2].clone() if torch.is_tensor(bv) and bv.shape[0] == bsz else bv)
                        for bk, bv in entry.items()
                    }
                    if isinstance(entry, dict)
                    else entry
                    for entry in batch["beh"]
                ]
            if "extra_feats" in batch and isinstance(batch["extra_feats"], dict):
                pair_batch["extra_feats"] = {
                    ek: (ev[:2].clone() if torch.is_tensor(ev) and ev.shape[0] == bsz else ev)
                    for ek, ev in batch["extra_feats"].items()
                }

            with torch.no_grad():
                s_pair = _extract_score(model(pair_batch)).float()
                max_diff = 0.0
                for fi in (0, 1):
                    single = _slice_batch_feed(pair_batch, fi, trim_pad=True)
                    s_single = _extract_score(model(single)).float()[0]
                    cm_single = single["cm"][0].bool()
                    cm_pair = pair_batch["cm"][fi].bool()
                    d_fi = float((s_pair[fi, cm_pair] - s_single[cm_single]).abs().max().item())
                    max_diff = max(max_diff, d_fi)
            passed = np.isfinite(max_diff) and max_diff < 1e-4
            results.append(
                PreflightCheckResult(
                    "G4.2.batch_size_invariance",
                    passed,
                    f"max_diff={max_diff:.3e} (tol=1e-4)",
                )
            )
        except Exception as exc:
            results.append(PreflightCheckResult("G4.2.batch_size_invariance", False, str(exc)))

        # G4.3 Train-vs-Eval Isolation (determinism + pos/pos_bias independence).
        try:
            with torch.no_grad():
                s_rep = _extract_score(model(batch)).float()
                det_diff = float((s_rep[batch["cm"].bool()] - base_score.float()[batch["cm"].bool()]).abs().max().item())

                pos_diff = 0.0
                if "pos" in batch and torch.is_tensor(batch["pos"]):
                    mut_batch = _clone_batch_to_device(batch, device)
                    mut_batch["pos"] = torch.clamp(mut_batch["pos"] + 7, min=0, max=299)
                    s_mut = _extract_score(model(mut_batch)).float()
                    pos_diff = float((s_mut[batch["cm"].bool()] - base_score.float()[batch["cm"].bool()]).abs().max().item())

                pb_diff = 0.0
                if pos_bias is not None and "pos" in batch:
                    # Perturb actual pos_bias weights in-place (with guaranteed restore) so any
                    # shared state / eval bleed from pos_bias into model.eval() is caught!
                    pb_params = list(pos_bias.parameters())
                    saved_pb = [p.detach().clone() for p in pb_params]
                    try:
                        with torch.no_grad():
                            for p in pb_params:
                                p.add_(5.0)
                        s_after = _extract_score(model(batch)).float()
                        pb_diff = float(
                            (s_after[batch["cm"].bool()] - base_score.float()[batch["cm"].bool()])
                            .abs()
                            .max()
                            .item()
                        )
                    finally:
                        with torch.no_grad():
                            for p, orig in zip(pb_params, saved_pb):
                                p.copy_(orig)

            cm_b_iso = batch["cm"].bool()
            scale_ref_iso = max(1.0, float(base_score.float()[cm_b_iso].abs().max().item())) if cm_b_iso.any() else 1.0
            tol_iso = max(1e-6, 1e-6 * scale_ref_iso)
            max_iso = max(det_diff, pos_diff, pb_diff)
            passed = np.isfinite(max_iso) and max_iso < tol_iso
            results.append(
                PreflightCheckResult(
                    "G4.3.train_eval_isolation",
                    passed,
                    f"det_diff={det_diff:.3e}, pos_diff={pos_diff:.3e}, pb_diff={pb_diff:.3e} (tol={tol_iso:.2e})",
                )
            )
        except Exception as exc:
            results.append(PreflightCheckResult("G4.3.train_eval_isolation", False, str(exc)))

        # G4.4 FP32 Precision & Zero-Tie Check (even under bfloat16 autocast).
        try:
            amp_dev = "cuda" if device.type == "cuda" else "cpu"
            with torch.no_grad(), torch.autocast(device_type=amp_dev, dtype=torch.bfloat16):
                s_amp = _extract_score(model(batch))
            cm_b = batch["cm"].bool()
            valid_s = s_amp[cm_b]
            dtype_ok = (s_amp.dtype == torch.float32) if config.train.fp32_head else True
            finite_ok = bool(torch.isfinite(valid_s).all().item())
            ties_on_distinct = 0
            for b in range(bsz):
                if not _has_distinct_candidate_inputs(batch, b):
                    continue
                row = s_amp[b, cm_b[b]].float()
                if row.numel() >= 2:
                    sr = torch.sort(row).values
                    ties_on_distinct += int((sr[1:] == sr[:-1]).sum().item())
            passed = dtype_ok and finite_ok and (ties_on_distinct == 0)
            results.append(
                PreflightCheckResult(
                    "G4.4.fp32_and_zero_ties",
                    passed,
                    f"dtype={s_amp.dtype}, finite={finite_ok}, distinct_ties={ties_on_distinct}",
                )
            )
        except Exception as exc:
            results.append(PreflightCheckResult("G4.4.fp32_and_zero_ties", False, str(exc)))

        # G4.5 Gradient Flow & Masked-Branch Zero-Grad Check (on a deepcopy to avoid side effects).
        try:
            grad_model = copy.deepcopy(model).to(device).train()
            grad_model.zero_grad(set_to_none=True)
            gbatch = _clone_batch_to_device(batch, device)
            cm_b = gbatch["cm"].bool()

            tracked_inputs: Dict[str, torch.Tensor] = {}
            for key in ("C", "f", "ca"):
                if key in gbatch and torch.is_tensor(gbatch[key]) and torch.is_floating_point(gbatch[key]):
                    gbatch[key] = gbatch[key].detach().clone().requires_grad_(True)
                    tracked_inputs[key] = gbatch[key]

            # Build non-constant upstream gradient weights on valid candidates so translation-invariant
            # models still propagate non-zero gradients cleanly.
            w_up = torch.linspace(-1.0, 1.0, m, device=device, dtype=torch.float32)[None, :].expand(bsz, m)
            out_g = grad_model(gbatch)
            s_g = _extract_score(out_g).float()
            loss_g = (s_g * w_up * cm_b.float()).sum()
            if hasattr(out_g, "extra_losses") and isinstance(out_g.extra_losses, Mapping):
                for ev in out_g.extra_losses.values():
                    if torch.is_tensor(ev) and ev.requires_grad:
                        loss_g = loss_g + ev.float()
            loss_g.backward()

            bad_grad_params: List[str] = []
            max_p_grad = 0.0
            n_nonzero_params = 0
            for pname, p in grad_model.named_parameters():
                if not p.requires_grad or p.grad is None:
                    continue
                if not torch.isfinite(p.grad).all().item():
                    bad_grad_params.append(pname)
                else:
                    gn = float(p.grad.detach().abs().max().item())
                    if gn > 0.0:
                        n_nonzero_params += 1
                        max_p_grad = max(max_p_grad, gn)

            pad_leak_max = 0.0
            has_pad = bool((~cm_b).any().item())
            if has_pad:
                for key, tin in tracked_inputs.items():
                    if tin.grad is not None:
                        pad_g = tin.grad[~cm_b]
                        if pad_g.numel() > 0:
                            pad_leak_max = max(pad_leak_max, float(pad_g.abs().max().item()))

            rf0_leak_max = 0.0
            rf0_checked = False
            if (
                config.causal.enabled
                and config.causal.grad_mask_rf0
                and "ca" in batch
                and torch.is_tensor(batch["ca"])
                and "rf" in batch
            ):
                rf0_checked = True
                grad_model2 = copy.deepcopy(model).to(device).train()
                grad_model2.zero_grad(set_to_none=True)
                rf_batch = _clone_batch_to_device(batch, device)
                rf_batch["rf"] = torch.zeros(bsz, dtype=torch.bool, device=device)
                rf_batch["rf"][1:] = True
                rf_batch["ca"] = rf_batch["ca"].detach().clone().requires_grad_(True)
                s_rf = _extract_score(grad_model2(rf_batch)).float()
                loss_rf = (s_rf * w_up * rf_batch["cm"].bool().float()).sum()
                loss_rf.backward()
                if rf_batch["ca"].grad is not None:
                    rf0_leak_max = float(rf_batch["ca"].grad[0].abs().max().item())

            passed = (
                len(bad_grad_params) == 0
                and n_nonzero_params > 0
                and pad_leak_max == 0.0
                and (not rf0_checked or rf0_leak_max == 0.0)
            )
            results.append(
                PreflightCheckResult(
                    "G4.5.gradient_flow_and_masking",
                    passed,
                    f"nonzero_params={n_nonzero_params}, bad_grads={len(bad_grad_params)}, "
                    f"pad_grad_leak={pad_leak_max:.3e}, rf0_ca_leak={rf0_leak_max:.3e}",
                )
            )
        except Exception as exc:
            results.append(PreflightCheckResult("G4.5.gradient_flow_and_masking", False, str(exc)))

        # G4.6 EMA Deepcopy & strict=True Reload Parity.
        try:
            ema_clone = copy.deepcopy(model).to(device).eval()
            reload_clone = copy.deepcopy(model).to(device).eval()
            reload_clone.load_state_dict(model.state_dict(), strict=True)
            with torch.no_grad():
                s_ema = _extract_score(ema_clone(batch)).float()
                s_rel = _extract_score(reload_clone(batch)).float()
            cm_b = batch["cm"].bool()
            scale_ref_rel = max(1.0, float(base_score.float()[cm_b].abs().max().item())) if cm_b.any() else 1.0
            tol_rel = max(1e-6, 1e-6 * scale_ref_rel)
            d_ema = float((s_ema[cm_b] - base_score.float()[cm_b]).abs().max().item())
            d_rel = float((s_rel[cm_b] - base_score.float()[cm_b]).abs().max().item())
            max_d = max(d_ema, d_rel)
            passed = np.isfinite(max_d) and max_d < tol_rel
            results.append(
                PreflightCheckResult(
                    "G4.6.ema_deepcopy_and_strict_reload",
                    passed,
                    f"ema_diff={d_ema:.3e}, reload_diff={d_rel:.3e} (tol={tol_rel:.2e})",
                )
            )
        except Exception as exc:
            results.append(
                PreflightCheckResult("G4.6.ema_deepcopy_and_strict_reload", False, str(exc))
            )

        # G4.7 CompositeLoss + PosBias Step-0 Forward/Backward, Distill & Aux Isolation.
        if "y" in batch:
            try:
                from ..training.losses import bias_free_distill_loss, build_loss

                loss_fn = build_loss(config.loss)
                m_l = copy.deepcopy(model).to(device).train()
                pb_l = copy.deepcopy(pos_bias).to(device).train() if pos_bias is not None else None
                m_l.zero_grad(set_to_none=True)
                if pb_l is not None:
                    pb_l.zero_grad(set_to_none=True)
                lbatch = _clone_batch_to_device(batch, device)

                out_l = m_l(lbatch)
                lout = loss_fn(out_l, lbatch, pos_bias=pb_l, is_train=True)
                total_fin = bool(torch.isfinite(lout.total).all().item())
                bad_loss_grads: List[str] = []
                if total_fin and lout.total.requires_grad:
                    lout.total.backward()
                    for prefix, mod in (("model.", m_l), ("pos_bias.", pb_l)):
                        if mod is None:
                            continue
                        for pn, p in mod.named_parameters():
                            if p.grad is not None and not torch.isfinite(p.grad).all().item():
                                bad_loss_grads.append(f"{prefix}{pn}")

                distill_pb_leak = 0.0
                if (
                    config.loss.distill_w > 0.0
                    and config.loss.distill_on_s
                    and pb_l is not None
                    and "tz" in lbatch
                    and "pos" in lbatch
                ):
                    pb_params_l = [p for p in pb_l.parameters() if p.requires_grad]
                    if pb_params_l:
                        s_d = _extract_score(m_l(lbatch)).float()
                        dl = bias_free_distill_loss(
                            s_d, lbatch["tz"], lbatch["cm"], temp=config.loss.distill_t
                        ).mean()
                        if dl.requires_grad:
                            grads_d = torch.autograd.grad(
                                dl, pb_params_l, allow_unused=True, retain_graph=False
                            )
                            for gd in grads_d:
                                if gd is not None:
                                    distill_pb_leak = max(
                                        distill_pb_leak, float(gd.detach().abs().max().item())
                                    )

                rf1_aux_leak = 0.0
                aux_t = getattr(out_l, "aux", None)
                if (
                    config.loss.aux > 0.0
                    and config.loss.aux_mask
                    and "pos" in lbatch
                    and aux_t is not None
                ):
                    rf1_b = _clone_batch_to_device(lbatch, device)
                    rf1_b["rf"] = torch.ones(bsz, dtype=torch.bool, device=device)
                    with torch.no_grad():
                        lout_rf1 = loss_fn(out_l, rf1_b, pos_bias=pb_l, is_train=True)
                        rf1_aux_leak = abs(float(lout_rf1.aux.detach().item()))

                passed = (
                    total_fin
                    and len(bad_loss_grads) == 0
                    and distill_pb_leak == 0.0
                    and rf1_aux_leak == 0.0
                )
                results.append(
                    PreflightCheckResult(
                        "G4.7.loss_and_pos_bias",
                        passed,
                        f"total_finite={total_fin}, bad_grads={len(bad_loss_grads)}, "
                        f"distill_pb_leak={distill_pb_leak:.3e}, rf1_aux={rf1_aux_leak:.3e}",
                        severity="contract",
                    )
                )
            except Exception as exc:
                results.append(
                    PreflightCheckResult(
                        "G4.7.loss_and_pos_bias", False, str(exc), severity="contract"
                    )
                )
    finally:
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
        model.train(was_training)

    return results


def _check_g5_hardware(config: ExperimentConfig) -> List[PreflightCheckResult]:
    results: List[PreflightCheckResult] = []
    wants_cuda = config.train.device.startswith("cuda")
    cuda_ok = torch.cuda.is_available()
    if wants_cuda and not cuda_ok:
        results.append(
            PreflightCheckResult(
                "G5.cuda_device",
                False,
                f"train.device={config.train.device!r} requested but CUDA is unavailable",
                severity="contract",
            )
        )
    elif cuda_ok:
        free_b, total_b = torch.cuda.mem_get_info()
        gb = float(1 << 30)
        dev_name = torch.cuda.get_device_name(0)
        results.append(
            PreflightCheckResult(
                "G5.cuda_device",
                True,
                f"{dev_name}: {free_b / gb:.2f}/{total_b / gb:.2f} GB VRAM free",
            )
        )
    else:
        results.append(PreflightCheckResult("G5.cuda_device", True, "CPU device selected"))

    free_ram, total_ram, avail_commit, total_commit = _get_system_ram_gb()
    if free_ram is not None and total_ram is not None:
        ram_ok = (free_ram > 0.5) or (avail_commit is not None and avail_commit > 1.0)
        if avail_commit is not None and total_commit is not None:
            detail = (
                f"RAM: {free_ram:.2f}/{total_ram:.2f} GB phys free "
                f"({avail_commit:.2f}/{total_commit:.2f} GB commit free)"
            )
        else:
            detail = f"RAM: {free_ram:.2f}/{total_ram:.2f} GB available"
        results.append(PreflightCheckResult("G5.system_ram", ram_ok, detail))
    else:
        results.append(PreflightCheckResult("G5.system_ram", True, "RAM info unavailable (skipped)"))
    return results


def run_preflight(
    config: ExperimentConfig,
    model: Optional[nn.Module] = None,
    sample_batch: Optional[Mapping[str, Any]] = None,
    causal_store: Optional[Any] = None,
    beh_router: Optional[Any] = None,
    extra_stores: Sequence[Any] = (),
    run_model_invariants: bool = True,
    check_hardware: bool = False,
    *,
    pos_bias: Optional[nn.Module] = None,
    check_preal_root: bool = False,
    check_train_rf: bool = False,
    raise_on_fail: bool = True,
) -> PreflightReport:
    """Run pre-training G1-G5 contract, schema, artifact, model-invariance, and hardware suite.

    Raises:
        LeakageDetectedError: On G1/config leakage violations when ``raise_on_fail=True``.
        SchemaError: On G2 causal schema mismatches when ``raise_on_fail=True``.
        ContractViolationError: On G1/G3/G4/G5 contract violations when ``raise_on_fail=True``.
    """
    checks: List[PreflightCheckResult] = []
    checks.extend(_check_g1_config(config))
    checks.extend(_check_g2_causal_schema(config, causal_store))
    checks.extend(
        _check_g3_artifacts(
            config,
            causal_store,
            beh_router,
            extra_stores,
            check_preal_root,
            check_train_rf=check_train_rf,
        )
    )
    if run_model_invariants and model is not None and sample_batch is not None:
        checks.extend(_check_g4_model_invariants(config, model, sample_batch, pos_bias))
    if check_hardware:
        checks.extend(_check_g5_hardware(config))

    failed = [c for c in checks if not c.passed]
    passed = len(failed) == 0
    summary = (
        f"Preflight PASSED ({len(checks)}/{len(checks)} checks)"
        if passed
        else f"Preflight FAILED ({len(failed)}/{len(checks)} failed: "
        + "; ".join(f"{c.name}: {c.detail}" for c in failed)
        + ")"
    )
    report = PreflightReport(passed=passed, checks=checks, summary=summary)

    if not passed and raise_on_fail:
        severities = {c.severity for c in failed}
        if "leakage" in severities:
            raise LeakageDetectedError(summary)
        if "schema" in severities:
            raise SchemaError(summary)
        raise ContractViolationError(summary)

    return report


__all__ = [
    "PreflightCheckResult",
    "PreflightReport",
    "run_preflight",
]
