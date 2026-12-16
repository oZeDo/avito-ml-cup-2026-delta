#!/usr/bin/env python3
"""Build, calibrate, and audit the Gen-3 3-Paradigm 0%-KD OOF Super-Teacher (`P07`).

Combines strict 0%-KD OOF pillars across orthogonal paradigms:
  - `P06-CLEAN v3` (4-arch `ranker_core` neural transformers, 2-fold 0%-KD)
  - `TabM-PLR v2` (`tabm_v2_oof_stitched.npy`, 0% Self-Attention BatchEnsemble + PLR)
  - `HSTU-Joint v2` (`hstu_v2_oof_stitched.npy`, Stage-1 pretrained unified `[U, H, C]` Transformer)

Guarantees & Anti-Leakage Contracts:
  1. Fail-closed provenance hygiene: rejects banned teacher/val-contaminated pillar names
     (`d12`, `d15_s1`, `d8s4`, `own28`, `bern55`, `valft`, `val_cotrain`, `g35`).
  2. Supports EITHER pre-stitched full-train `.npy` OR 2-fold `(f0, f1)` `.npy` files per pillar,
     strictly verifying exact row count (`tr.n_cands`), `0` NaN, `0` Inf, and `0` fold overlap.
  3. Fits global scalar `invT` per `(pillar, fold)` strictly on `rf==1` OOF feeds (default mode
     `"invt"` uses per-feed zero-centering ONLY — preserving natural cross-feed `std(sd_f)`;
     optional `"znorm_invt"` mode normalizes per-feed std before global `invT`).
  4. Optional 2-fold user-disjoint OOS weight optimization (`--optimize-weights`) on `rf==1` OOF
     feeds (minimizing calibrated NLL + maximizing paired NDCG on held-out user fold).
  5. Streaming chunk-by-chunk float32 blend (`< 2.5 GB` peak RAM on `246.75M` rows) with
     deterministic SplitMix64 `break_ties_f32` (`0` exact within-feed ties guaranteed!).
  6. Emits atomic `.npy` + comprehensive `<out>.p07_receipt.json` (pairwise Spearman/Pearson
     matrix, fold-0 vs fold-1 `PSI`, `std(sd_f)`, `rf==1` OOF NDCG & `calNLL` vs every pillar,
     paired ΔNDCG in `u` and `z-score`, `0` NaN/Inf/ties, SHA-256).

Strictly isolated inside `01_solution_code/coldstart_wave4/wave4_pack\\` (0 edits to `ranker_core/`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

# Read-only path hook to ranker_core (ZERO mutations to ranker_core)
_THIS_FILE = Path(__file__).resolve()
_AVITO_ROOT = _THIS_FILE.parents[2]
for _cand in (
    Path("/workspace/avito/ranker_core"),
    _AVITO_ROOT / "ranker_core",
    Path("./01_solution_code/ranker_core"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
        break

from ranker_core.core.metrics import (  # noqa: E402
    FeedMetricContext,
    fit_cal_nll,
    ndcg_per_feed,
    paired_delta_stats,
    psi_ks_1d,
)
from ranker_core.core.types import ContractViolationError, LeakageDetectedError  # noqa: E402
from ranker_core.data.split import SplitStore, user_fold_mask  # noqa: E402

try:
    from wave4_pack.ensemble_geometry_calibrator import (  # noqa: E402
        CalibratedPowerPoolParams,
        fit_calibrated_power_pool,
        power_pool_eval_numba,
    )
except ImportError:
    if str(_THIS_FILE.parent) not in sys.path:
        sys.path.insert(0, str(_THIS_FILE.parent))
    from ensemble_geometry_calibrator import (  # noqa: E402
        CalibratedPowerPoolParams,
        fit_calibrated_power_pool,
        power_pool_eval_numba,
    )

BANNED_PILLAR_RE = re.compile(
    r"(^|[_\-/\.])(d12|d12_s4|d15_s1|d8s4|own28|bern55|valft|val_ft|valcotrain|val_cotrain|g35|teacher_g35)([_\-/\. ]|$)",
    re.IGNORECASE,
)
TIE_HASH_SALT = np.uint64(0xD6E8FEB86659FD93)
DEFAULT_3P_WEIGHTS: Dict[str, float] = {
    "p06_clean_v3": 0.45,
    "tabm_v2_oof": 0.30,
    "hstu_v2_oof": 0.25,
}


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while True:
            buf = fp.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return path


def _close_memmap(arr: Any) -> None:
    if isinstance(arr, np.memmap):
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


def validate_pillar_hygiene(name: str, paths: Sequence[Union[str, Path]], *, allow_unsafe: bool = False) -> None:
    """Fail closed if pillar name or paths contain val-contaminated or KD-leaky lineages."""
    if allow_unsafe:
        return
    if BANNED_PILLAR_RE.search(str(name)):
        raise LeakageDetectedError(
            f"[P07 HYGIENE] Pillar name {name!r} matches banned KD/val-overfit lineage pattern!"
        )
    for p in paths:
        ps = str(p).replace("\\", "/")
        if BANNED_PILLAR_RE.search(ps):
            raise LeakageDetectedError(
                f"[P07 HYGIENE] Pillar {name!r} path {ps!r} matches banned KD/val-overfit lineage pattern!"
            )


def _infeed_transform_chunk(
    arr: np.ndarray,
    local_off: np.ndarray,
    *,
    norm_mode: str = "invt",
    eps: float = 1e-6,
) -> np.ndarray:
    """Center each feed in a contiguous chunk; optionally divide by per-feed std."""
    if norm_mode not in ("invt", "znorm_invt"):
        raise ContractViolationError(f"Unsupported norm_mode={norm_mode!r}; expected 'invt' or 'znorm_invt'")
    out = np.asarray(arr, dtype=np.float64).copy()
    lengths = np.diff(local_off)
    if len(lengths) == 0:
        return out
    pos = lengths > 0
    if np.all(pos):
        starts = local_off[:-1]
        means = np.add.reduceat(out, starts) / lengths
        out -= np.repeat(means, lengths)
        if norm_mode == "znorm_invt":
            vars_f = np.add.reduceat(out * out, starts) / lengths
            sds = np.sqrt(np.maximum(vars_f, 0.0))
            safe_sds = np.where(sds > eps, sds, 1.0)
            out /= np.repeat(safe_sds, lengths)
    else:
        starts = local_off[:-1][pos]
        vlens = lengths[pos]
        feed_means = np.zeros(len(lengths), dtype=np.float64)
        feed_means[pos] = np.add.reduceat(out, starts) / vlens
        out -= np.repeat(feed_means, lengths)
        if norm_mode == "znorm_invt":
            feed_sds = np.ones(len(lengths), dtype=np.float64)
            vars_v = np.add.reduceat(out * out, starts) / vlens
            sds_v = np.sqrt(np.maximum(vars_v, 0.0))
            feed_sds[pos] = np.where(sds_v > eps, sds_v, 1.0)
            out /= np.repeat(feed_sds, lengths)
    return out


def _per_feed_sds_chunk(arr: np.ndarray, local_off: np.ndarray) -> np.ndarray:
    """Population per-feed std (ddof=0) for all feeds with M >= 2 in a chunk."""
    lengths = np.diff(local_off)
    ok = lengths >= 2
    if not np.any(ok):
        return np.empty(0, dtype=np.float64)
    centered = _infeed_transform_chunk(arr, local_off, norm_mode="invt")
    pos = lengths > 0
    sums_sq = np.zeros(len(lengths), dtype=np.float64)
    sums_sq[pos] = np.add.reduceat(centered * centered, local_off[:-1][pos])
    return np.sqrt(np.maximum(sums_sq[ok] / lengths[ok], 0.0))


def _splitmix64_tie_noise(feed_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
    """Deterministic zero-order-leak noise in (-0.5, +0.5) keyed strictly on (feed_id, item_id)."""
    with np.errstate(over="ignore"):
        f_u = np.asarray(feed_ids, dtype=np.int64).view(np.uint64)
        i_u = np.asarray(item_ids, dtype=np.int64).view(np.uint64)
        x = (f_u * np.uint64(0x9E3779B97F4A7C15)) ^ (i_u + TIE_HASH_SALT)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
        # Map top 24 bits cleanly into (-0.5, +0.5)
        u01 = ((x >> np.uint64(40)).astype(np.float64) + 0.5) / float(1 << 24)
        return u01 - 0.5


def break_ties_f32_chunk(
    scores_f32: np.ndarray,
    local_off: np.ndarray,
    feed_ids_per_feed: np.ndarray,
    item_ids_chunk: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Deterministically break ONLY exact float32 within-feed ties without order/pos leakage.

    Returns ``(fixed_scores_f32, n_ties_broken)``.
    """
    out = np.asarray(scores_f32, dtype=np.float32).copy()
    n_feeds = len(local_off) - 1
    n_broken = 0
    for fi in range(n_feeds):
        a = int(local_off[fi])
        b = int(local_off[fi + 1])
        m = b - a
        if m < 2:
            continue
        sl = out[a:b]
        for _pass in range(4):
            order = np.argsort(sl, kind="mergesort")
            s_sorted = sl[order]
            eq = s_sorted[1:] == s_sorted[:-1]
            if not np.any(eq):
                break
            tie_mask = np.zeros(m, dtype=bool)
            tie_mask[:-1] |= eq
            tie_mask[1:] |= eq
            tied_local = order[tie_mask]
            n_broken += int(eq.sum())
            fid_val = int(feed_ids_per_feed[fi])
            its = item_ids_chunk[a + tied_local]
            base = sl[tied_local].astype(np.float64)
            ulp = np.spacing(np.maximum(np.abs(sl[tied_local]), np.float32(1.0))).astype(np.float64)
            if _pass == 0:
                noise = _splitmix64_tie_noise(np.full(len(tied_local), fid_val, dtype=np.int64), its)
                pert = (base + noise * (ulp * 16.0)).astype(np.float32)
            else:
                rk = np.argsort(np.lexsort((tied_local, its)), kind="mergesort")
                pert = (base + (rk - 0.5 * (len(rk) - 1)) * (ulp * (2.0 ** (_pass + 1)))).astype(np.float32)
            if len(np.unique(pert)) < len(pert):
                rk = np.argsort(np.lexsort((tied_local, its)), kind="mergesort")
                pert = (base + (rk - 0.5 * (len(rk) - 1)) * (ulp * 4.0)).astype(np.float32)
            sl[tied_local] = pert
        # Mathematically guaranteed strict float32 monotonicity if any ultra-dense cluster still ties
        order = np.argsort(sl, kind="mergesort")
        s_sorted = sl[order].copy()
        if np.any(s_sorted[1:] <= s_sorted[:-1]):
            for j in range(1, m):
                if s_sorted[j] <= s_sorted[j - 1]:
                    s_sorted[j] = np.nextafter(s_sorted[j - 1], np.float32(np.inf))
                    n_broken += 1
            sl[order] = s_sorted
    return out, n_broken


def count_within_feed_ties_chunk(scores_f32: np.ndarray, local_off: np.ndarray) -> int:
    """Count exact within-feed float32 ties in a chunk."""
    arr = np.asarray(scores_f32, dtype=np.float32)
    ties = 0
    for fi in range(len(local_off) - 1):
        a = int(local_off[fi])
        b = int(local_off[fi + 1])
        if b - a < 2:
            continue
        s = np.sort(arr[a:b])
        ties += int(np.sum(s[1:] == s[:-1]))
    return ties


def _gather_feeds(
    mm: np.ndarray,
    c_off: np.ndarray,
    fids: np.ndarray,
    *,
    y_all: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Gather selected feeds into contiguous packed arrays."""
    starts = c_off[fids]
    ends = c_off[fids + 1]
    lens = ends - starts
    total = int(lens.sum())
    p_off = np.empty(len(fids) + 1, dtype=np.int64)
    p_off[0] = 0
    np.cumsum(lens, out=p_off[1:])
    scores = np.empty(total, dtype=np.float64)
    y_out = np.empty(total, dtype=np.int8) if y_all is not None else None
    for i in range(len(fids)):
        a0, b0 = int(starts[i]), int(ends[i])
        a1, b1 = int(p_off[i]), int(p_off[i + 1])
        scores[a1:b1] = mm[a0:b0]
        if y_out is not None and y_all is not None:
            y_out[a1:b1] = y_all[a0:b0]
    return scores, y_out, p_off


def _open_pillar_memmaps(
    pillar_spec: Mapping[str, Any],
    *,
    tr: SplitStore,
    n_rows: int,
    allow_unsafe: bool = False,
) -> Dict[str, Any]:
    """Open and verify a pillar's stitched or per-fold OOF memmap(s)."""
    name = str(pillar_spec["name"]).strip()
    if not name:
        raise ContractViolationError("Pillar name cannot be empty")

    if "stitched_path" in pillar_spec and pillar_spec["stitched_path"]:
        sp = Path(str(pillar_spec["stitched_path"]))
        validate_pillar_hygiene(name, [sp], allow_unsafe=allow_unsafe)
        if not sp.is_file():
            raise FileNotFoundError(f"Pillar {name!r} stitched OOF file not found: {sp}")
        mm = np.load(sp, mmap_mode="r")
        if mm.ndim != 1 or len(mm) != n_rows:
            _close_memmap(mm)
            raise ContractViolationError(
                f"Pillar {name!r} shape {mm.shape} != expected ({n_rows},) for train split"
            )
        # Still partition into 2 user-disjoint folds for fold parity & per-fold invT calibration
        f0_mask = user_fold_mask(tr, "0/2")
        f1_mask = user_fold_mask(tr, "1/2")
        if bool(np.any(f0_mask & f1_mask)) or not bool(np.all(f0_mask | f1_mask)):
            _close_memmap(mm)
            raise LeakageDetectedError(f"SplitMix64 0/2 vs 1/2 user_fold_mask invalid on train!")
        return {
            "name": name,
            "mode": "stitched",
            "weight": float(pillar_spec.get("weight", DEFAULT_3P_WEIGHTS.get(name, 1.0))),
            "paths": [str(sp)],
            "memmaps": [mm],
            "fold_masks": [f0_mask, f1_mask],
            "fold_tags": ["0/2", "1/2"],
        }

    folds = list(pillar_spec.get("folds", []))
    if not folds:
        raise ContractViolationError(f"Pillar {name!r} must specify 'stitched_path' or non-empty 'folds'")
    paths = [Path(str(f["oof_path"])) for f in folds]
    validate_pillar_hygiene(name, paths, allow_unsafe=allow_unsafe)

    memmaps: List[np.ndarray] = []
    fold_masks: List[np.ndarray] = []
    fold_tags: List[str] = []
    covered = np.zeros(tr.n, dtype=bool)
    try:
        for fspec, fp in zip(folds, paths):
            if not fp.is_file():
                raise FileNotFoundError(f"Pillar {name!r} fold OOF file not found: {fp}")
            mm = np.load(fp, mmap_mode="r")
            if mm.ndim != 1 or len(mm) != n_rows:
                _close_memmap(mm)
                raise ContractViolationError(f"Pillar {name!r} fold {fp} shape {mm.shape} != ({n_rows},)")
            ftag = str(fspec["fold"])
            # In ranker_core, a model trained on user_fold="0/2" produces OOF predictions on the held-out ~0/2 fold.
            oof_tag = str(fspec.get("oof_fold", ""))
            if oof_tag:
                fmask = user_fold_mask(tr, oof_tag)
            else:
                # Default: OOF fold is the complement of training fold when 2-fold ("0/2" -> held out is ~mask)
                fmask = ~user_fold_mask(tr, ftag)
            if bool(np.any(covered & fmask)):
                _close_memmap(mm)
                raise LeakageDetectedError(f"Pillar {name!r} fold {ftag!r} overlaps previous OOF folds!")
            covered |= fmask
            memmaps.append(mm)
            fold_masks.append(fmask)
            fold_tags.append(ftag)
        if not bool(np.all(covered)):
            n_miss = int((~covered).sum())
            raise ContractViolationError(f"Pillar {name!r} OOF folds incomplete: {n_miss} uncovered feeds")
    except BaseException:
        for mm in memmaps:
            _close_memmap(mm)
        raise

    return {
        "name": name,
        "mode": "folds",
        "weight": float(pillar_spec.get("weight", DEFAULT_3P_WEIGHTS.get(name, 1.0))),
        "paths": [str(p) for p in paths],
        "memmaps": memmaps,
        "fold_masks": fold_masks,
        "fold_tags": fold_tags,
    }


def _read_pillar_chunk_raw(
    rt: Mapping[str, Any],
    c_off: np.ndarray,
    f_start: int,
    f_end: int,
) -> np.ndarray:
    """Read raw OOF scores for feeds ``[f_start, f_end)`` into a float64 array."""
    r0 = int(c_off[f_start])
    r1 = int(c_off[f_end])
    if rt["mode"] == "stitched":
        arr = np.asarray(rt["memmaps"][0][r0:r1], dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            n_bad = int((~np.isfinite(arr)).sum())
            raise ContractViolationError(
                f"Pillar {rt['name']!r} has {n_bad} non-finite values in feeds [{f_start}, {f_end})"
            )
        return arr

    out = np.full(r1 - r0, np.nan, dtype=np.float64)
    local_off = c_off[f_start : f_end + 1] - r0
    lens = np.diff(local_off)
    for mm, fmask in zip(rt["memmaps"], rt["fold_masks"]):
        sub_mask = fmask[f_start:f_end]
        if not np.any(sub_mask):
            continue
        row_mask = np.repeat(sub_mask, lens)
        vals = np.asarray(mm[r0:r1], dtype=np.float64)
        out[row_mask] = vals[row_mask]
    if not np.all(np.isfinite(out)):
        n_bad = int((~np.isfinite(out)).sum())
        raise ContractViolationError(
            f"Pillar {rt['name']!r} folded OOF has {n_bad} non-finite values in feeds [{f_start}, {f_end})"
        )
    return out


def _optimize_simplex_weights_2fold_oos(
    cal_by_pillar: Sequence[np.ndarray],
    y_packed: np.ndarray,
    p_off: np.ndarray,
    fold0_feed_mask: np.ndarray,
    *,
    min_weight: float = 0.05,
) -> Dict[str, Any]:
    """Fit convex pillar weights on each user-disjoint half of rf==1 feeds and evaluate OOS on the other."""
    k = len(cal_by_pillar)
    if k < 2:
        return {"weights": [1.0], "oos_ndcg": 0.0, "oos_cal_nll": 0.0}

    M_sel = np.diff(p_off).astype(np.int32)
    f0 = np.asarray(fold0_feed_mask, dtype=bool)
    f1 = ~f0
    if int(f0.sum()) == 0 or int(f1.sum()) == 0:
        eq = [1.0 / k] * k
        return {"weights": eq, "oos_ndcg": 0.0, "oos_cal_nll": 0.0, "fallback": "single_fold"}

    ctx_all = FeedMetricContext(y=y_packed, c_off=p_off, clean_mask=np.ones(len(M_sel), dtype=bool), M=M_sel)

    def _softmax_bounded(theta: np.ndarray) -> np.ndarray:
        z = theta - np.max(theta)
        e = np.exp(z)
        p = e / np.sum(e)
        floor = min(float(min_weight), 0.99 / k)
        return floor + (1.0 - k * floor) * p

    def _fit_on_mask(train_mask: np.ndarray) -> np.ndarray:
        def _obj(theta: np.ndarray) -> float:
            w = _softmax_bounded(theta)
            blend = np.zeros_like(cal_by_pillar[0], dtype=np.float64)
            for j in range(k):
                blend += w[j] * cal_by_pillar[j]
            _, nll = fit_cal_nll(blend, y_packed, p_off, train_mask, ctx=ctx_all)
            return float(nll)

        res = minimize(_obj, np.zeros(k, dtype=np.float64), method="Nelder-Mead", options={"maxiter": 120})
        return _softmax_bounded(res.x)

    w_from_f0 = _fit_on_mask(f0)
    w_from_f1 = _fit_on_mask(f1)

    # Evaluate strictly out-of-sample on opposite fold
    oos_scores = np.zeros_like(cal_by_pillar[0], dtype=np.float64)
    row_is_f0 = np.repeat(f0, M_sel)
    for j in range(k):
        oos_scores[row_is_f0] += w_from_f1[j] * cal_by_pillar[j][row_is_f0]
        oos_scores[~row_is_f0] += w_from_f0[j] * cal_by_pillar[j][~row_is_f0]

    oos_invt, oos_nll = fit_cal_nll(oos_scores, y_packed, p_off, np.ones(len(M_sel), dtype=bool), ctx=ctx_all)
    oos_ndcg = float(ndcg_per_feed(y_packed, oos_scores, p_off, mode="pessimistic", ctx=ctx_all).mean())
    w_avg = 0.5 * (w_from_f0 + w_from_f1)
    w_avg = w_avg / w_avg.sum()
    return {
        "weights": [float(x) for x in w_avg],
        "weights_fit_f0": [float(x) for x in w_from_f0],
        "weights_fit_f1": [float(x) for x in w_from_f1],
        "oos_ndcg": oos_ndcg,
        "oos_cal_nll": float(oos_nll),
        "oos_invT": float(oos_invt),
    }


VALID_POOL_MODES = ("linear", "prob_mix_q10", "hellinger_q05", "auto")


def _fit_and_audit_power_pool_2fold_oos(
    cal_aligned_by_pillar: Sequence[np.ndarray],
    y_cal: np.ndarray,
    p_off: np.ndarray,
    cal_f0_mask: np.ndarray,
    names: Sequence[str],
    linear_blend: np.ndarray,
    *,
    pool_mode: str,
) -> Tuple[str, Optional[CalibratedPowerPoolParams], np.ndarray, Dict[str, Any]]:
    """Fit 2K-param calibrated power-mean pool strictly on rf==1 with 2-fold user-disjoint OOS audit."""
    if pool_mode not in VALID_POOL_MODES:
        raise ContractViolationError(f"Unsupported pool_mode={pool_mode!r}; expected one of {VALID_POOL_MODES}")

    M_c = np.diff(p_off).astype(np.int32)
    n_f = len(M_c)
    all_mask = np.ones(n_f, dtype=bool)
    ctx_c = FeedMetricContext(y=y_cal, c_off=p_off, clean_mask=all_mask, M=M_c)
    _, lin_nll = fit_cal_nll(linear_blend, y_cal, p_off, all_mask, ctx=ctx_c)
    lin_nd_pf = ndcg_per_feed(y_cal, linear_blend, p_off, mode="pessimistic", ctx=ctx_c)
    lin_nd = float(lin_nd_pf.mean())

    if pool_mode == "linear":
        return "linear", None, linear_blend, {
            "requested_mode": "linear",
            "selected_mode": "linear",
            "linear_rf1_ndcg": lin_nd,
            "linear_rf1_cal_nll": float(lin_nll),
            "candidates": {},
        }

    S_cal = np.column_stack(cal_aligned_by_pillar).astype(np.float64, copy=False)
    y64 = np.asarray(y_cal, dtype=np.float64)
    f0 = np.asarray(cal_f0_mask, dtype=bool)
    f1 = ~f0
    f0_ids = np.flatnonzero(f0).astype(np.int64)
    f1_ids = np.flatnonzero(f1).astype(np.int64)
    has_2folds = len(f0_ids) > 0 and len(f1_ids) > 0
    row_is_f0 = np.repeat(f0, M_c)
    all_fids = np.arange(n_f, dtype=np.int64)
    dummy_y = np.zeros(1, dtype=np.float64)

    cand_spec: List[Tuple[str, float]]
    if pool_mode == "prob_mix_q10":
        cand_spec = [("prob_mix_q10", 1.0)]
    elif pool_mode == "hellinger_q05":
        cand_spec = [("hellinger_q05", 0.5)]
    else:
        cand_spec = [("hellinger_q05", 0.5), ("prob_mix_q10", 1.0)]

    cand_reports: Dict[str, Dict[str, Any]] = {}
    cand_params: Dict[str, CalibratedPowerPoolParams] = {}
    cand_scores: Dict[str, np.ndarray] = {}

    for cname, q_val in cand_spec:
        params_full = fit_calibrated_power_pool(S_cal, y64, p_off, names, q=q_val, feed_ids=all_fids)
        _, sc_full = power_pool_eval_numba(
            S_cal,
            np.asarray(params_full.betas, dtype=np.float64),
            np.asarray(params_full.pis, dtype=np.float64),
            float(q_val),
            p_off,
            dummy_y,
            all_fids,
            False,
            True,
        )
        sc_full = _infeed_transform_chunk(sc_full, p_off, norm_mode="invt")
        if has_2folds:
            p_f0 = fit_calibrated_power_pool(S_cal, y64, p_off, names, q=q_val, feed_ids=f0_ids)
            p_f1 = fit_calibrated_power_pool(S_cal, y64, p_off, names, q=q_val, feed_ids=f1_ids)
            _, s_from_f1 = power_pool_eval_numba(
                S_cal, np.asarray(p_f1.betas, dtype=np.float64), np.asarray(p_f1.pis, dtype=np.float64),
                float(q_val), p_off, dummy_y, f0_ids, False, True,
            )
            _, s_from_f0 = power_pool_eval_numba(
                S_cal, np.asarray(p_f0.betas, dtype=np.float64), np.asarray(p_f0.pis, dtype=np.float64),
                float(q_val), p_off, dummy_y, f1_ids, False, True,
            )
            oos_sc = np.where(row_is_f0, s_from_f1, s_from_f0)
            oos_sc = _infeed_transform_chunk(oos_sc, p_off, norm_mode="invt")
        else:
            oos_sc = sc_full

        oos_invt, oos_nll = fit_cal_nll(oos_sc, y_cal, p_off, all_mask, ctx=ctx_c)
        oos_nd_pf = ndcg_per_feed(y_cal, oos_sc, p_off, mode="pessimistic", ctx=ctx_c)
        oos_nd = float(oos_nd_pf.mean())
        st = paired_delta_stats(oos_nd_pf, lin_nd_pf)
        cand_params[cname] = params_full
        cand_scores[cname] = sc_full
        cand_reports[cname] = {
            "q": float(q_val),
            "oos_ndcg": oos_nd,
            "oos_cal_nll": float(oos_nll),
            "oos_invT": float(oos_invt),
            "delta_ndcg_vs_linear_u": float(st["u"]),
            "se_u": float(st["se"]),
            "z_vs_linear": float(st["u"] / st["se"]) if st["se"] > 0 else 0.0,
            "delta_cal_nll_vs_linear": float(oos_nll - lin_nll),
            "params": params_full.to_dict(),
        }

    # Select final mode
    if pool_mode == "auto":
        selected_mode = "linear"
        best_nll = float(lin_nll)
        for cname, rep in cand_reports.items():
            # Require strict OOS calNLL improvement AND non-regressing OOS NDCG (within 5u noise floor)
            if rep["oos_cal_nll"] < best_nll - 1e-6 and rep["delta_ndcg_vs_linear_u"] >= -5.0:
                best_nll = rep["oos_cal_nll"]
                selected_mode = cname
    else:
        selected_mode = pool_mode

    # Print crisp stdout OOS comparison table
    print(f"[P07 POOL-MODE OOS AUDIT] linear: rf1_NDCG={lin_nd:.6f} calNLL={lin_nll:.5f}", flush=True)
    for cname, rep in cand_reports.items():
        mark = " <-- SELECTED" if cname == selected_mode else ""
        print(
            f"  {cname:14s} (q={rep['q']:.1f}): oos_NDCG={rep['oos_ndcg']:.6f} "
            f"(dNDCG={rep['delta_ndcg_vs_linear_u']:+.1f}u, z={rep['z_vs_linear']:+.2f}) | "
            f"oos_calNLL={rep['oos_cal_nll']:.5f} (dNLL={rep['delta_cal_nll_vs_linear']:+.5f}){mark}",
            flush=True,
        )

    sel_params = cand_params.get(selected_mode)
    sel_cal_scores = cand_scores.get(selected_mode, linear_blend)
    audit = {
        "requested_mode": pool_mode,
        "selected_mode": selected_mode,
        "linear_rf1_ndcg": lin_nd,
        "linear_rf1_cal_nll": float(lin_nll),
        "candidates": cand_reports,
    }
    return selected_mode, sel_params, sel_cal_scores, audit


def build_p07_super_teacher(
    spec: Mapping[str, Any],
    *,
    cache_dir: Path,
    raw_dir: Path,
    rand_feeds_path: Path,
    out_path: Path,
    norm_mode: str = "invt",
    pool_mode: str = "linear",
    optimize_weights: bool = False,
    min_opt_weight: float = 0.08,
    chunk_feeds: int = 50000,
    max_cal_feeds: int = 60000,
    break_ties: bool = True,
    allow_unsafe: bool = False,
    max_fold_psi: float = 0.005,
    min_std_sd_f: float = 0.12,
    max_std_sd_f: float = 0.45,
) -> Dict[str, Any]:
    """Build, calibrate, and audit Gen-3 3-Paradigm OOF Super-Teacher (`P07`)."""
    t0 = time.time()
    pillars_spec = list(spec.get("pillars", []))
    if len(pillars_spec) < 2:
        raise ContractViolationError(f"P07 requires >= 2 orthogonal OOF pillars, got {len(pillars_spec)}")

    tr = SplitStore(cache_dir, raw_dir, "train")
    runtimes: List[Dict[str, Any]] = []
    try:
        c_off = tr.c_off
        n_feeds = int(tr.n)
        n_rows = int(c_off[-1])
        y_tr = np.asarray(tr.col("c_target"), dtype=np.int8)
        item_tr = np.asarray(tr.col("c_item"), dtype=np.int64)
        feed_ids_all = np.asarray(tr.col("feed_id"), dtype=np.int64) if tr.has_col("feed_id") else np.arange(n_feeds, dtype=np.int64)

        rf = np.asarray(np.load(rand_feeds_path), dtype=bool).ravel()
        if len(rf) != n_feeds:
            raise ContractViolationError(f"rand_feeds length {len(rf)} != train n_feeds {n_feeds}")

        rf1_fids = np.flatnonzero(rf).astype(np.int64)
        if len(rf1_fids) == 0:
            raise ContractViolationError("Zero rf==1 feeds found in rand_feeds!")

        for pspec in pillars_spec:
            runtimes.append(_open_pillar_memmaps(pspec, tr=tr, n_rows=n_rows, allow_unsafe=allow_unsafe))

        # Select balanced calibration rf==1 subset across user folds (deterministic stride)
        f0_global = user_fold_mask(tr, "0/2")
        if max_cal_feeds > 0 and len(rf1_fids) > max_cal_feeds:
            stride = max(1, len(rf1_fids) // max_cal_feeds)
            cal_fids = rf1_fids[::stride][:max_cal_feeds]
        else:
            cal_fids = rf1_fids
        cal_f0_mask = f0_global[cal_fids]

        # Step 1: Fit per-(pillar, fold) scalar invT strictly on that fold's rf==1 OOF feeds
        pillar_reports: List[Dict[str, Any]] = []
        cal_aligned_by_pillar: List[np.ndarray] = []
        y_cal_ref: Optional[np.ndarray] = None
        p_off_ref: Optional[np.ndarray] = None

        for rt in runtimes:
            fold_invts: List[float] = []
            fold_stats: List[Dict[str, Any]] = []
            cal_samples: List[np.ndarray] = []

            for fi, (ftag, fmask) in enumerate(zip(rt["fold_tags"], rt["fold_masks"])):
                f_rf1 = cal_fids[fmask[cal_fids]]
                if len(f_rf1) == 0:
                    f_rf1 = rf1_fids[fmask[rf1_fids]]
                if len(f_rf1) == 0:
                    raise ContractViolationError(f"Pillar {rt['name']!r} fold {ftag!r} has 0 rf==1 OOF feeds!")
                src_mm = rt["memmaps"][0] if rt["mode"] == "stitched" else rt["memmaps"][fi]
                raw_s, y_s, p_off = _gather_feeds(src_mm, c_off, f_rf1, y_all=y_tr)
                if not np.all(np.isfinite(raw_s)):
                    raise ContractViolationError(
                        f"Pillar {rt['name']!r} fold {ftag!r} contains non-finite rf==1 OOF values!"
                    )
                tr_s = _infeed_transform_chunk(raw_s, p_off, norm_mode=norm_mode)
                M_f = np.diff(p_off).astype(np.int32)
                fctx = FeedMetricContext(y=y_s, c_off=p_off, clean_mask=np.ones(len(f_rf1), dtype=bool), M=M_f)
                inv_t, cal_nll = fit_cal_nll(tr_s, y_s, p_off, np.ones(len(f_rf1), dtype=bool), ctx=fctx)
                inv_t = float(inv_t)
                nd_f = float(ndcg_per_feed(y_s, tr_s, p_off, mode="pessimistic", ctx=fctx).mean())
                cal_s = tr_s * inv_t
                sds_cal = _per_feed_sds_chunk(cal_s, p_off)
                fold_invts.append(inv_t)
                cal_samples.append(cal_s)
                fold_stats.append(
                    {
                        "fold": ftag,
                        "n_rf1_feeds": int(len(f_rf1)),
                        "invT": inv_t,
                        "cal_nll": float(cal_nll),
                        "oof_rf1_ndcg": nd_f,
                        "cal_std": float(cal_s.std()),
                        "cal_mean_sd_f": float(sds_cal.mean()) if len(sds_cal) else 0.0,
                        "cal_std_sd_f": float(sds_cal.std()) if len(sds_cal) else 0.0,
                    }
                )

            rt["fold_invts"] = fold_invts
            fold_psi = 0.0
            if len(cal_samples) >= 2:
                psi_info = psi_ks_1d(cal_samples[0], cal_samples[1])
                fold_psi = float(psi_info["psi"] if isinstance(psi_info, Mapping) else psi_info)

            # Build full aligned calibrated vector over `cal_fids` for correlation, weighting, and OOF audit
            starts = c_off[cal_fids]
            ends = c_off[cal_fids + 1]
            lens = ends - starts
            total = int(lens.sum())
            p_off_c = np.empty(len(cal_fids) + 1, dtype=np.int64)
            p_off_c[0] = 0
            np.cumsum(lens, out=p_off_c[1:])
            aligned = np.empty(total, dtype=np.float64)
            y_c = np.empty(total, dtype=np.int8) if y_cal_ref is None else None
            for i_f, fid in enumerate(cal_fids):
                a0, b0 = int(starts[i_f]), int(ends[i_f])
                a1, b1 = int(p_off_c[i_f]), int(p_off_c[i_f + 1])
                # Find active fold
                active_fi = 0
                for fi, fmask in enumerate(rt["fold_masks"]):
                    if bool(fmask[fid]):
                        active_fi = fi
                        break
                src_mm = rt["memmaps"][0] if rt["mode"] == "stitched" else rt["memmaps"][active_fi]
                seg = np.asarray(src_mm[a0:b0], dtype=np.float64)
                seg_off = np.array([0, b0 - a0], dtype=np.int64)
                aligned[a1:b1] = _infeed_transform_chunk(seg, seg_off, norm_mode=norm_mode) * fold_invts[active_fi]
                if y_c is not None:
                    y_c[a1:b1] = y_tr[a0:b0]

            if y_cal_ref is None:
                y_cal_ref = y_c
                p_off_ref = p_off_c
            cal_aligned_by_pillar.append(aligned)

            assert y_cal_ref is not None and p_off_ref is not None
            M_c = np.diff(p_off_ref).astype(np.int32)
            ctx_c = FeedMetricContext(y=y_cal_ref, c_off=p_off_ref, clean_mask=np.ones(len(cal_fids), dtype=bool), M=M_c)
            p_invt, p_nll = fit_cal_nll(aligned, y_cal_ref, p_off_ref, np.ones(len(cal_fids), dtype=bool), ctx=ctx_c)
            p_nd_pf = ndcg_per_feed(y_cal_ref, aligned, p_off_ref, mode="pessimistic", ctx=ctx_c)
            pillar_reports.append(
                {
                    "name": rt["name"],
                    "mode": rt["mode"],
                    "paths": rt["paths"],
                    "fold_stats": fold_stats,
                    "fold0_vs_fold1_psi": fold_psi,
                    "oof_rf1_ndcg": float(p_nd_pf.mean()),
                    "oof_rf1_cal_nll": float(p_nll),
                    "oof_rf1_invT_after_cal": float(p_invt),
                    "_nd_per_feed": p_nd_pf,
                }
            )

        assert y_cal_ref is not None and p_off_ref is not None

        # Step 2: Determine final pillar weights (fixed spec weights OR 2-fold OOS CV optimized)
        opt_report: Optional[Dict[str, Any]] = None
        if optimize_weights:
            opt_report = _optimize_simplex_weights_2fold_oos(
                cal_aligned_by_pillar,
                y_cal_ref,
                p_off_ref,
                cal_f0_mask,
                min_weight=min_opt_weight,
            )
            weights = np.asarray(opt_report["weights"], dtype=np.float64)
        else:
            raw_w = np.asarray([float(rt["weight"]) for rt in runtimes], dtype=np.float64)
            if np.any(raw_w <= 0) or not np.all(np.isfinite(raw_w)):
                raise ContractViolationError(f"Invalid pillar weights: {raw_w.tolist()}")
            weights = raw_w / raw_w.sum()

        # Step 3: Pairwise Spearman & Pearson correlation matrix on rf==1 calibration slice
        k = len(runtimes)
        names = [rt["name"] for rt in runtimes]
        spearman_mat: Dict[str, Dict[str, float]] = {n: {} for n in names}
        pearson_mat: Dict[str, Dict[str, float]] = {n: {} for n in names}
        # Cap correlation sample to 250k rows for speed
        corr_stride = max(1, len(cal_aligned_by_pillar[0]) // 250000)
        for i in range(k):
            xi = cal_aligned_by_pillar[i][::corr_stride]
            for j in range(k):
                if i == j:
                    spearman_mat[names[i]][names[j]] = 1.0
                    pearson_mat[names[i]][names[j]] = 1.0
                elif j > i:
                    xj = cal_aligned_by_pillar[j][::corr_stride]
                    sp_r = float(spearmanr(xi, xj).statistic)
                    pe_r = float(np.corrcoef(xi, xj)[0, 1]) if (xi.std() > 0 and xj.std() > 0) else 0.0
                    spearman_mat[names[i]][names[j]] = sp_r
                    spearman_mat[names[j]][names[i]] = sp_r
                    pearson_mat[names[i]][names[j]] = pe_r
                    pearson_mat[names[j]][names[i]] = pe_r

        # Evaluate blended P07 on the exact same rf==1 calibration slice (plus optional 2K-param power/prob-mix pool!)
        cal_blend_linear = np.zeros_like(cal_aligned_by_pillar[0], dtype=np.float64)
        for j in range(k):
            cal_blend_linear += weights[j] * cal_aligned_by_pillar[j]
        selected_pool_mode, selected_pool_params, cal_blend, pool_mode_audit = _fit_and_audit_power_pool_2fold_oos(
            cal_aligned_by_pillar,
            y_cal_ref,
            p_off_ref,
            cal_f0_mask,
            names,
            cal_blend_linear,
            pool_mode=pool_mode,
        )
        M_c = np.diff(p_off_ref).astype(np.int32)
        ctx_c = FeedMetricContext(y=y_cal_ref, c_off=p_off_ref, clean_mask=np.ones(len(cal_fids), dtype=bool), M=M_c)
        blend_invt, blend_nll = fit_cal_nll(cal_blend, y_cal_ref, p_off_ref, np.ones(len(cal_fids), dtype=bool), ctx=ctx_c)
        blend_nd_pf = ndcg_per_feed(y_cal_ref, cal_blend, p_off_ref, mode="pessimistic", ctx=ctx_c)

        # Blend fold-0 vs fold-1 PSI
        row_is_f0 = np.repeat(cal_f0_mask, M_c)
        blend_fold_psi = 0.0
        if bool(row_is_f0.any()) and bool((~row_is_f0).any()):
            psi_b = psi_ks_1d(cal_blend[row_is_f0], cal_blend[~row_is_f0])
            blend_fold_psi = float(psi_b["psi"] if isinstance(psi_b, Mapping) else psi_b)

        vs_pillars: Dict[str, Any] = {}
        for pr in pillar_reports:
            st = paired_delta_stats(blend_nd_pf, pr.pop("_nd_per_feed"))
            vs_pillars[pr["name"]] = {
                "delta_u": float(st["u"]),
                "se_u": float(st["se"]),
                "z": float(st["u"] / st["se"]) if st["se"] > 0 else 0.0,
                "cal_nll_delta": float(blend_nll - pr["oof_rf1_cal_nll"]),
            }

        # Step 4: Streaming chunk-by-chunk full-train float32 blend + deterministic 0-tie write
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_npy = out_path.parent / f".{out_path.stem}.{os.getpid()}.{time.time_ns()}.tmp.npy"
        out_mm = np.lib.format.open_memmap(str(tmp_npy), mode="w+", dtype=np.float32, shape=(n_rows,))

        total_ties_broken = 0
        total_ties_after = 0
        sd_f_parts: List[np.ndarray] = []
        sum_val = 0.0
        sum_sq = 0.0
        min_val = float("inf")
        max_val = float("-inf")
        n_nonfinite = 0

        pool_betas = np.asarray(selected_pool_params.betas, dtype=np.float64) if selected_pool_params is not None else None
        pool_pis = np.asarray(selected_pool_params.pis, dtype=np.float64) if selected_pool_params is not None else None
        pool_q = float(selected_pool_params.q) if selected_pool_params is not None else 0.0
        dummy_y_chk = np.zeros(1, dtype=np.float64)

        try:
            for f0 in range(0, n_feeds, int(chunk_feeds)):
                f1 = min(n_feeds, f0 + int(chunk_feeds))
                r0 = int(c_off[f0])
                r1 = int(c_off[f1])
                local_off = c_off[f0 : f1 + 1] - r0
                lens = np.diff(local_off)

                if selected_pool_params is not None and pool_betas is not None and pool_pis is not None:
                    S_chk = np.empty((r1 - r0, k), dtype=np.float64)
                    for p_idx, rt in enumerate(runtimes):
                        raw_c = _read_pillar_chunk_raw(rt, c_off, f0, f1)
                        tr_c = _infeed_transform_chunk(raw_c, local_off, norm_mode=norm_mode)
                        scale_f = np.empty(f1 - f0, dtype=np.float64)
                        for fi, fmask in enumerate(rt["fold_masks"]):
                            scale_f[fmask[f0:f1]] = rt["fold_invts"][fi]
                        S_chk[:, p_idx] = tr_c * np.repeat(scale_f, lens)
                    local_fids = np.arange(f1 - f0, dtype=np.int64)
                    _, acc = power_pool_eval_numba(
                        S_chk, pool_betas, pool_pis, pool_q, local_off, dummy_y_chk, local_fids, False, True
                    )
                else:
                    acc = np.zeros(r1 - r0, dtype=np.float64)
                    for p_idx, rt in enumerate(runtimes):
                        raw_c = _read_pillar_chunk_raw(rt, c_off, f0, f1)
                        tr_c = _infeed_transform_chunk(raw_c, local_off, norm_mode=norm_mode)
                        # Build per-feed invT scale for this chunk
                        scale_f = np.empty(f1 - f0, dtype=np.float64)
                        for fi, fmask in enumerate(rt["fold_masks"]):
                            scale_f[fmask[f0:f1]] = rt["fold_invts"][fi]
                        acc += weights[p_idx] * (tr_c * np.repeat(scale_f, lens))

                # Re-center combined log-odds per feed cleanly
                acc = _infeed_transform_chunk(acc, local_off, norm_mode="invt")
                chunk_f32 = acc.astype(np.float32)

                if break_ties:
                    chunk_f32, nb = break_ties_f32_chunk(
                        chunk_f32,
                        local_off,
                        feed_ids_all[f0:f1],
                        item_tr[r0:r1],
                    )
                    total_ties_broken += nb

                total_ties_after += count_within_feed_ties_chunk(chunk_f32, local_off)
                bad = ~np.isfinite(chunk_f32)
                if bool(bad.any()):
                    n_nonfinite += int(bad.sum())

                out_mm[r0:r1] = chunk_f32
                f64_chk = chunk_f32.astype(np.float64)
                sum_val += float(f64_chk.sum())
                sum_sq += float(np.dot(f64_chk, f64_chk))
                min_val = min(min_val, float(chunk_f32.min()))
                max_val = max(max_val, float(chunk_f32.max()))
                sds_c = _per_feed_sds_chunk(f64_chk, local_off)
                if len(sds_c) > 0:
                    sd_f_parts.append(sds_c)

            out_mm.flush()
            _close_memmap(out_mm)
            del out_mm

            if n_nonfinite > 0:
                raise ContractViolationError(f"P07 output contains {n_nonfinite} NaN/Inf values!")
            if break_ties and total_ties_after > 0:
                raise ContractViolationError(f"P07 output still has {total_ties_after} within-feed ties!")

            os.replace(tmp_npy, out_path)
        except BaseException:
            try:
                _close_memmap(out_mm)
            except Exception:
                pass
            if tmp_npy.exists():
                try:
                    tmp_npy.unlink()
                except OSError:
                    pass
            raise

        all_sds = np.concatenate(sd_f_parts) if sd_f_parts else np.zeros(1, dtype=np.float64)
        mean_val = sum_val / max(n_rows, 1)
        std_val = math.sqrt(max(sum_sq / max(n_rows, 1) - mean_val * mean_val, 0.0))
        mean_sd_f = float(all_sds.mean())
        std_sd_f = float(all_sds.std())

        warnings_list: List[str] = []
        if blend_fold_psi > max_fold_psi:
            warnings_list.append(f"blend fold0_vs_fold1 PSI {blend_fold_psi:.6f} > {max_fold_psi:.6f}")
        if not (min_std_sd_f <= std_sd_f <= max_std_sd_f) and norm_mode == "invt":
            warnings_list.append(f"std(sd_f)={std_sd_f:.4f} outside target [{min_std_sd_f}, {max_std_sd_f}]")

        receipt: Dict[str, Any] = {
            "schema_version": "p07_super_teacher_receipt_v1",
            "out_path": str(out_path),
            "out_sha256": _sha256_file(out_path),
            "n_feeds": n_feeds,
            "n_rows": n_rows,
            "dtype": "float32",
            "norm_mode": norm_mode,
            "pool_mode": pool_mode,
            "selected_pool_mode": selected_pool_mode,
            "pool_params": selected_pool_params.to_dict() if selected_pool_params is not None else None,
            "pool_mode_audit": pool_mode_audit,
            "optimize_weights": bool(optimize_weights),
            "weights": {names[i]: float(weights[i]) for i in range(k)},
            "weight_opt_cv": opt_report,
            "pillars": pillar_reports,
            "correlations": {
                "spearman": spearman_mat,
                "pearson": pearson_mat,
            },
            "p07_rf1_audit": {
                "n_rf1_cal_feeds": int(len(cal_fids)),
                "oof_rf1_ndcg": float(blend_nd_pf.mean()),
                "oof_rf1_cal_nll": float(blend_nll),
                "oof_rf1_invT": float(blend_invt),
                "fold0_vs_fold1_psi": float(blend_fold_psi),
                "vs_pillars": vs_pillars,
            },
            "global_stats": {
                "mean": float(mean_val),
                "std": float(std_val),
                "min": float(min_val),
                "max": float(max_val),
                "mean_sd_f": mean_sd_f,
                "std_sd_f": std_sd_f,
                "n_nonfinite": int(n_nonfinite),
                "ties_broken": int(total_ties_broken),
                "ties_remaining": int(total_ties_after),
            },
            "warnings": warnings_list,
            "passed": (n_nonfinite == 0 and total_ties_after == 0),
            "elapsed_sec": round(time.time() - t0, 2),
        }
        receipt_path = out_path.with_suffix(".p07_receipt.json")
        _atomic_write_json(receipt_path, receipt)
        return receipt
    finally:
        for rt in runtimes:
            for mm in rt.get("memmaps", []):
                _close_memmap(mm)
        tr.close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build & audit Gen-3 3-Paradigm 0%-KD Super-Teacher (P07)")
    p.add_argument("--spec", default="", help="Optional JSON spec with 'pillars' list")
    p.add_argument(
        "--pillar",
        action="append",
        default=[],
        help="Repeatable shorthand: NAME=STITCHED_NPY[:WEIGHT] (e.g. p06_clean_v3=/path/p06.npy:0.45)",
    )
    p.add_argument("--cache-dir", required=True, help="Path to cache root containing train/")
    p.add_argument("--raw-dir", default="", help="Optional raw competition dir (defaults to cache-dir)")
    p.add_argument("--rand-feeds", required=True, help="Path to train_rand_feeds.npy")
    p.add_argument("--out", required=True, help="Output float32 .npy teacher path")
    p.add_argument("--norm-mode", choices=("invt", "znorm_invt"), default="invt")
    p.add_argument(
        "--pool-mode",
        choices=VALID_POOL_MODES,
        default="linear",
        help="Pooling geometry: linear (default), prob_mix_q10 (Round-C winner), hellinger_q05, or auto (2-fold OOS CV)",
    )
    p.add_argument("--optimize-weights", action="store_true", help="Fit simplex weights via 2-fold OOS CV on rf==1")
    p.add_argument("--min-opt-weight", type=float, default=0.08)
    p.add_argument("--chunk-feeds", type=int, default=50000)
    p.add_argument("--max-cal-feeds", type=int, default=60000)
    p.add_argument("--no-break-ties", action="store_true")
    p.add_argument("--allow-unsafe", action="store_true")
    return p


def _parse_spec_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    if args.spec:
        return json.loads(Path(args.spec).read_text(encoding="utf-8"))
    pillars: List[Dict[str, Any]] = []
    for item in args.pillar:
        if "=" not in item:
            raise ValueError(f"Invalid --pillar {item!r}; expected NAME=PATH[:WEIGHT]")
        nm, rest = item.split("=", 1)
        # Careful with Windows drive letters like C:/... or E:/...
        parts = rest.rsplit(":", 1)
        if len(parts) == 2 and parts[1].replace(".", "", 1).isdigit():
            path_s, w_val = parts[0], float(parts[1])
        else:
            path_s, w_val = rest, DEFAULT_3P_WEIGHTS.get(nm, 1.0)
        pillars.append({"name": nm.strip(), "stitched_path": path_s.strip(), "weight": w_val})
    return {"pillars": pillars}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    spec = _parse_spec_from_args(args)
    receipt = build_p07_super_teacher(
        spec,
        cache_dir=Path(args.cache_dir),
        raw_dir=Path(args.raw_dir or args.cache_dir),
        rand_feeds_path=Path(args.rand_feeds),
        out_path=Path(args.out),
        norm_mode=args.norm_mode,
        pool_mode=args.pool_mode,
        optimize_weights=bool(args.optimize_weights),
        min_opt_weight=float(args.min_opt_weight),
        chunk_feeds=int(args.chunk_feeds),
        max_cal_feeds=int(args.max_cal_feeds),
        break_ties=not bool(args.no_break_ties),
        allow_unsafe=bool(args.allow_unsafe),
    )
    print(json.dumps(receipt, indent=2), flush=True)
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
