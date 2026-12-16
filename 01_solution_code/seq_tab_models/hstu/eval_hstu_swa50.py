#!/usr/bin/env python3
"""Weight-Space SWA-50 (`alpha * best + (1 - alpha) * last`) + Gate-v3 `ORDER-NLL` Evaluator.

Ready for `21:20 MSK` when `s6051–s6054` (`HSTU-Joint`) and `s7091` (`TabM-PLR`) finish:
  1. Loads `<tag>_best.pt` and `<tag>_last.pt` on CPU (`weights_only=False`), verifies exact
     key/shape parity (and matching `caus_schema` if present), blends floating-point weights
     in FP32 (`alpha * best + (1 - alpha) * last`, default `alpha=0.5`, EMA `model` by default
     or `raw` when `--no-ema`), and writes `<out_ckpt>` atomically.
  2. Runs full multi-regime evaluation (`L, G, P, PrealOLD, PrealGAP` + `test`) via read-only
     `ranker_core` `MultiRegimeEvaluator` / `ProcrustesMultiRegimeEvaluator` (strict
     `PrealGAP_CLEAN`: `allow_val_sym_leak=False, zero_sym_blocks=True` by default), supporting
     BOTH `hstu_joint` (`s6051–s6054`) and `tabm_plr` (`s7091`).
  3. Runs exact Gate-v3 3-way `ORDER-NLL` / `INTRA_GAP` / `FEED_SCALE` audit (immune to
     `T(std)` `SHAPE` illusions!) + per-day `invT_d0 / invT_d2` + `max|s| <= 12.0` + `0`-tie
     checks against `--ref-eval-dir` (auto-comparing against `<run_dir>/eval_best` if present)
     and writes `<out_dir>/<tag>_order_nll_audit.json`.

Usage:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/workspace/avito/ranker_core:/workspace \\
    /venv/main/bin/python /workspace/seq_tab_models/hstu/eval_hstu_swa50.py \\
      --config /workspace/seq_tab_models/configs/hstu/ms4_v3_hstu512_l8_nolf_nokd_proc_s6051.json

  # Audit already-saved predictions on CPU only (zero GPU touch):
  CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=/workspace/avito/ranker_core:/workspace \\
    /venv/main/bin/python /workspace/seq_tab_models/hstu/eval_hstu_swa50.py \\
      --config <cfg.json> --eval-preds-only <eval_dir> --ref-eval-dir <ref_dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

for _thr_var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "4")

import numpy as np
import torch

try:
    from .async_prefetch_hstu import enable_fast_cuda_math
    from .joint_bf16 import ensure_ranker_core_on_path, register_hstu_joint
    from .train_hstu_ranker import _build_evaluator
except ImportError:
    _hstu_dir = Path(__file__).resolve().parent
    _mroot = _hstu_dir.parent
    for _p in (str(_mroot.parent), str(_mroot)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from seq_tab_models.hstu.async_prefetch_hstu import enable_fast_cuda_math
    from seq_tab_models.hstu.joint_bf16 import ensure_ranker_core_on_path, register_hstu_joint
    from seq_tab_models.hstu.train_hstu_ranker import _build_evaluator

ensure_ranker_core_on_path()
register_hstu_joint()

from ranker_core.cli import _ensure_builtin_registries, _load_config, _make_val_ctx  # noqa: E402
from ranker_core.core.metrics import FeedMetricContext, fit_cal_nll, ndcg_per_feed  # noqa: E402
from ranker_core.core.types import ContractViolationError  # noqa: E402
from ranker_core.data.split import SplitStore, day_off_from_ts  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp.json"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
            json.dump(payload, fp, indent=2, sort_keys=True, default=str)
            fp.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return path


def blend_state_dicts(
    sd_a: Mapping[str, torch.Tensor],
    sd_b: Mapping[str, torch.Tensor],
    *,
    alpha: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Compute exact FP32-accumulated `alpha * sd_a + (1 - alpha) * sd_b` preserving dtypes."""
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    keys_a = set(sd_a.keys())
    keys_b = set(sd_b.keys())
    if keys_a != keys_b:
        raise ContractViolationError(
            f"[SWA50 KEY MISMATCH] only_in_a={sorted(keys_a - keys_b)[:5]}, only_in_b={sorted(keys_b - keys_a)[:5]}"
        )
    w_a = float(alpha)
    w_b = 1.0 - w_a
    out: Dict[str, torch.Tensor] = {}
    for k, ta in sd_a.items():
        tb = sd_b[k]
        if tuple(ta.shape) != tuple(tb.shape):
            raise ContractViolationError(
                f"[SWA50 SHAPE MISMATCH] key={k!r}: {tuple(ta.shape)} vs {tuple(tb.shape)}"
            )
        if ta.is_floating_point():
            avg = ta.detach().cpu().float().mul(w_a).add(tb.detach().cpu().float(), alpha=w_b)
            out[k] = avg.to(dtype=ta.dtype)
        else:
            out[k] = ta.detach().cpu().clone()
    return out


def build_swa_checkpoint(
    best_ckpt_path: Path,
    last_ckpt_path: Path,
    out_ckpt_path: Path,
    *,
    alpha: float = 0.5,
    use_raw: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    """Blend `best` and `last` checkpoints in weight space and save atomically to `out_ckpt_path`."""
    ck_a = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=False)
    ck_b = torch.load(str(last_ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ck_a, dict) or not isinstance(ck_b, dict):
        raise ContractViolationError("Expected checkpoint dicts for both best and last checkpoints.")

    cs_a = ck_a.get("caus_schema")
    cs_b = ck_b.get("caus_schema")
    if cs_a is not None and cs_b is not None and cs_a != cs_b:
        raise ContractViolationError("[SWA50] caus_schema mismatch between best and last checkpoints!")

    key = "raw" if use_raw else "model"
    sd_a = ck_a.get(key)
    sd_b = ck_b.get(key)
    if not isinstance(sd_a, Mapping) or not isinstance(sd_b, Mapping):
        raise ContractViolationError(
            f"[SWA50] Missing state_dict key {key!r} in checkpoints (best keys={list(ck_a.keys())}, last keys={list(ck_b.keys())})"
        )

    blended_main = blend_state_dicts(sd_a, sd_b, alpha=alpha)
    payload: Dict[str, Any] = {
        "model": blended_main,
        "config": ck_a.get("config", ck_b.get("config")),
        "config_hash": ck_a.get("config_hash", ck_b.get("config_hash")),
        "caus_schema": cs_a if cs_a is not None else cs_b,
        "step": int(ck_b.get("step", ck_a.get("step", 0))),
        "best": float(ck_a.get("best", 0.0)),
        "swa_meta": {
            "alpha": float(alpha),
            "source_key": key,
            "best_ckpt": str(best_ckpt_path),
            "last_ckpt": str(last_ckpt_path),
            "best_step": int(ck_a.get("step", -1)),
            "last_step": int(ck_b.get("step", -1)),
            "best_sha256_16": _sha256_file(best_ckpt_path)[:16],
            "last_sha256_16": _sha256_file(last_ckpt_path)[:16],
        },
    }
    if (not use_raw) and isinstance(ck_a.get("raw"), Mapping) and isinstance(ck_b.get("raw"), Mapping):
        payload["raw"] = blend_state_dicts(ck_a["raw"], ck_b["raw"], alpha=alpha)
    elif use_raw:
        payload["raw"] = blended_main

    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_ckpt_path.parent / f".{out_ckpt_path.name}.{os.getpid()}.{time.time_ns()}.tmp.pt"
    try:
        torch.save(payload, str(tmp_path))
        os.replace(tmp_path, out_ckpt_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return out_ckpt_path, payload["swa_meta"]


# ---------------------------------------------------------------------------
# Gate-v3 Exact 3-Way ORDER-NLL / INTRA_GAP / FEED_SCALE Verification
# ---------------------------------------------------------------------------
def order_shape_transfer(
    z_cand: np.ndarray,
    z_base: np.ndarray,
    c_off: np.ndarray,
) -> np.ndarray:
    """Rank-match ``z_cand`` within-feed ordering onto ``z_base`` sorted values (Gate-v3 exact).

    Satisfies ``d_dayMu == order_nll + intra_gap_nll + feed_scale_nll`` identically:
      - ``order_nll``      = calNLL(z_order) - calNLL(z_base)    (100% pure within-feed ranking!)
      - ``feed_scale_nll`` = calNLL(z_cand)  - calNLL(z_same_std) (100% pure per-feed T_f spread!)
      - ``intra_gap_nll``  = calNLL(z_same_std) - calNLL(z_order) (within-feed spacing at fixed std)
    """
    zc = np.asarray(z_cand, dtype=np.float64).reshape(-1)
    zb = np.asarray(z_base, dtype=np.float64).reshape(-1)
    off = np.asarray(c_off, dtype=np.int64)
    if len(zc) != len(zb) or len(zc) != int(off[-1]):
        raise ValueError(f"Shape mismatch: cand={len(zc)}, base={len(zb)}, off[-1]={int(off[-1])}")
    out = np.empty(len(zc), dtype=np.float64)
    nf = len(off) - 1
    for f in range(nf):
        a = int(off[f])
        b = int(off[f + 1])
        b_sorted = np.sort(zb[a:b])
        ord_c = np.argsort(zc[a:b], kind="mergesort")
        out[a + ord_c] = b_sorted
    return out


def _count_f32_ties(scores: np.ndarray, c_off: np.ndarray, feed_mask: Optional[np.ndarray] = None) -> Tuple[int, int]:
    """Count `(tied_feeds, tied_excess_rows)` at float32 precision within active feeds."""
    s32 = np.asarray(scores, dtype=np.float32).reshape(-1)
    off = np.asarray(c_off, dtype=np.int64)
    nf = len(off) - 1
    tied_feeds = 0
    tied_rows = 0
    for f in range(nf):
        if feed_mask is not None and not bool(feed_mask[f]):
            continue
        a = int(off[f])
        b = int(off[f + 1])
        m = b - a
        if m <= 1:
            continue
        sl = np.sort(s32[a:b])
        eq = int(np.sum(sl[1:] == sl[:-1]))
        if eq > 0:
            tied_feeds += 1
            tied_rows += eq
    return tied_feeds, tied_rows


def _day_masks_from_ctx(ctx: FeedMetricContext) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nf = len(ctx.c_off) - 1
    clean = np.asarray(ctx.clean_mask, dtype=bool) if ctx.clean_mask is not None else np.ones(nf, dtype=bool)
    days: Optional[np.ndarray] = None
    if getattr(ctx, "day", None) is not None:
        days = np.asarray(ctx.day, dtype=np.int64)
    elif getattr(ctx, "ts", None) is not None:
        days = day_off_from_ts(np.asarray(ctx.ts, dtype=np.int64))
    if days is not None and len(days) == nf:
        uniq = sorted(int(d) for d in np.unique(days[clean])) if clean.any() else []
        if len(uniq) >= 2:
            return clean, clean & (days == uniq[0]), clean & (days >= uniq[1])
    return clean, clean, clean


def _per_feed_unit_std_norm(scores: np.ndarray, c_off: np.ndarray) -> np.ndarray:
    """Center each feed to mean 0 and rescale each feed to unit std (removes 100% of FEED_SCALE)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    off = np.asarray(c_off, dtype=np.int64)
    m = np.diff(off).astype(np.int64)
    st = off[:-1]
    mu = np.add.reduceat(s, st) / np.maximum(m, 1)
    sc = s - np.repeat(mu, m)
    sd = np.sqrt(np.maximum(np.add.reduceat(sc * sc, st) / np.maximum(m, 1), 1e-12))
    return sc / np.repeat(sd, m)


def compute_order_shape_report(
    scores: np.ndarray,
    ctx: FeedMetricContext,
    *,
    ref_scores: Optional[np.ndarray] = None,
    max_abs_limit: float = 12.0,
) -> Dict[str, Any]:
    """Compute standalone health + `feedStdNormNLL` + exact 3-way Gate-v3 `ORDER/INTRA_GAP/FEED_SCALE`."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    off = np.asarray(ctx.c_off, dtype=np.int64)
    y = np.asarray(ctx.y, dtype=np.float64).reshape(-1)
    if len(s) != len(y) or len(s) != int(off[-1]):
        raise ValueError(f"Score length {len(s)} != val cands {len(y)}")

    n_nonfin = int(np.sum(~np.isfinite(s)))
    s_fin = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    max_abs = float(np.max(np.abs(s_fin))) if len(s_fin) > 0 else 0.0

    clean, d0_m, d2_m = _day_masks_from_ctx(ctx)
    n_d0 = int(d0_m.sum())
    n_d2 = int(d2_m.sum())
    w_tot = float(max(n_d0 + n_d2, 1))

    ties_f, ties_r = _count_f32_ties(s_fin, off, feed_mask=clean)
    nd = ndcg_per_feed(y, s_fin, off, mode="pessimistic", ctx=ctx)

    invt_c, nll_c = fit_cal_nll(s_fin, y, off, feed_mask=clean, ctx=ctx)
    invt_0, nll_0 = fit_cal_nll(s_fin, y, off, feed_mask=d0_m, ctx=ctx)
    invt_2, nll_2 = fit_cal_nll(s_fin, y, off, feed_mask=d2_m, ctx=ctx)
    day_mu = (n_d0 * nll_0 + n_d2 * nll_2) / w_tot

    s_std1 = _per_feed_unit_std_norm(s_fin, off)
    _, snll_0 = fit_cal_nll(s_std1, y, off, feed_mask=d0_m, ctx=ctx)
    _, snll_2 = fit_cal_nll(s_std1, y, off, feed_mask=d2_m, ctx=ctx)
    feed_std_norm_day_mu = (n_d0 * snll_0 + n_d2 * snll_2) / w_tot

    out: Dict[str, Any] = {
        "n_rows": int(len(s)),
        "n_nonfinite": n_nonfin,
        "max_abs": round(max_abs, 5),
        "max_abs_ok": bool(n_nonfin == 0 and max_abs <= float(max_abs_limit)),
        "ties_feeds_f32": int(ties_f),
        "ties_rows_f32": int(ties_r),
        "ndcg_clean": round(float(nd[clean].mean()), 6) if clean.any() else 0.0,
        "ndcg_d0": round(float(nd[d0_m].mean()), 6) if n_d0 > 0 else 0.0,
        "ndcg_d2": round(float(nd[d2_m].mean()), 6) if n_d2 > 0 else 0.0,
        "calNLL_clean": round(float(nll_c), 6),
        "calNLL_d0": round(float(nll_0), 6),
        "calNLL_d2": round(float(nll_2), 6),
        "dayMu": round(float(day_mu), 6),
        "invT_clean": round(float(invt_c), 5),
        "invT_d0": round(float(invt_0), 5),
        "invT_d2": round(float(invt_2), 5),
        "invT_d0_over_d2": round(float(invt_0 / max(invt_2, 1e-12)), 5),
        "feedStdNormNLL_dayMu": round(float(feed_std_norm_day_mu), 6),
        "feedStdNormNLL_d0": round(float(snll_0), 6),
        "feedStdNormNLL_d2": round(float(snll_2), 6),
    }

    if ref_scores is not None:
        r = np.nan_to_num(np.asarray(ref_scores, dtype=np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        nd_r = ndcg_per_feed(y, r, off, mode="pessimistic", ctx=ctx)
        _, rnll_0 = fit_cal_nll(r, y, off, feed_mask=d0_m, ctx=ctx)
        _, rnll_2 = fit_cal_nll(r, y, off, feed_mask=d2_m, ctx=ctx)
        r_day_mu = (n_d0 * rnll_0 + n_d2 * rnll_2) / w_tot

        # Exact 3-way Gate-v3 NLL decomposition: d_dayMu == order_nll + intra_gap_nll + feed_scale_nll
        z_ord = order_shape_transfer(s_fin, r, off)
        _, onll_0 = fit_cal_nll(z_ord, y, off, feed_mask=d0_m, ctx=ctx)
        _, onll_2 = fit_cal_nll(z_ord, y, off, feed_mask=d2_m, ctx=ctx)
        o_day_mu = (n_d0 * onll_0 + n_d2 * onll_2) / w_tot
        order_nll = float(o_day_mu - r_day_mu)
        order_d0 = float(onll_0 - rnll_0)
        order_d2 = float(onll_2 - rnll_2)

        m_f = np.diff(off).astype(np.int64)
        st = off[:-1]
        sc_c = s_fin - np.repeat(np.add.reduceat(s_fin, st) / np.maximum(m_f, 1), m_f)
        rc_c = r - np.repeat(np.add.reduceat(r, st) / np.maximum(m_f, 1), m_f)
        sd_s = np.sqrt(np.maximum(np.add.reduceat(sc_c * sc_c, st) / np.maximum(m_f, 1), 1e-12))
        sd_r = np.sqrt(np.maximum(np.add.reduceat(rc_c * rc_c, st) / np.maximum(m_f, 1), 1e-12))
        s_same_std = sc_c * np.repeat(sd_r / sd_s, m_f)
        _, ssnll_0 = fit_cal_nll(s_same_std, y, off, feed_mask=d0_m, ctx=ctx)
        _, ssnll_2 = fit_cal_nll(s_same_std, y, off, feed_mask=d2_m, ctx=ctx)
        ss_day_mu = (n_d0 * ssnll_0 + n_d2 * ssnll_2) / w_tot

        d_day_mu = float(day_mu - r_day_mu)
        feed_scale_nll = float(day_mu - ss_day_mu)
        intra_gap_nll = float(ss_day_mu - o_day_mu)
        shape_nll = float(day_mu - o_day_mu)
        d_ndcg_u = float((nd[clean] - nd_r[clean]).mean() * 1e5) if clean.any() else 0.0
        d_ndcg_d0_u = float((nd[d0_m] - nd_r[d0_m]).mean() * 1e5) if n_d0 > 0 else 0.0
        d_ndcg_d2_u = float((nd[d2_m] - nd_r[d2_m]).mean() * 1e5) if n_d2 > 0 else 0.0
        both_ord = bool(order_d0 < 0.0 and order_d2 < 0.0)
        if both_ord and d_ndcg_u > 0.0:
            verdict = "REAL_ORDER_WIN"
        elif d_day_mu < 0.0 and order_nll >= 0.0:
            verdict = "SHAPE_ONLY_TRAP"
        else:
            verdict = "MIXED_OR_FLAT"

        out["vs_ref"] = {
            "d_dayMu": round(d_day_mu, 6),
            "order_nll": round(order_nll, 6),
            "order_nll_d0": round(order_d0, 6),
            "order_nll_d2": round(order_d2, 6),
            "shape_nll": round(shape_nll, 6),
            "intra_gap_nll": round(intra_gap_nll, 6),
            "feed_scale_nll": round(feed_scale_nll, 6),
            "decomp_err": float(abs(d_day_mu - (order_nll + intra_gap_nll + feed_scale_nll))),
            "both_days_order_improved": both_ord,
            "d_ndcg_u": round(d_ndcg_u, 2),
            "d_ndcg_d0_u": round(d_ndcg_d0_u, 2),
            "d_ndcg_d2_u": round(d_ndcg_d2_u, 2),
            "verdict": verdict,
        }
    return out


def _resolve_regime_npy(root_dir: Path, regime: str, *, tag: str = "") -> Optional[Path]:
    """Locate `<tag>_<regime>.npy`, `val_<regime>.npy`, `test.npy`, or non-delta `*_<regime>.npy`."""
    if not root_dir.is_dir():
        return None
    cands = []
    if tag:
        cands.append(root_dir / f"{tag}_{regime}.npy")
    if regime == "test":
        cands.extend([root_dir / "test.npy"])
    else:
        cands.extend([root_dir / f"val_{regime}.npy", root_dir / f"{regime}.npy"])
    for c in cands:
        if c.is_file():
            return c
    if regime == "test":
        globs = [p for p in sorted(root_dir.glob("*_test.npy")) if "delta" not in p.name.lower()]
    else:
        globs = [
            p
            for p in sorted(root_dir.glob(f"*_{regime}.npy"))
            if "delta" not in p.name.lower()
        ]
    return globs[0] if len(globs) == 1 else None


def audit_eval_dir_order_nll(
    pred_dir: Path,
    val_ctx: Optional[FeedMetricContext],
    *,
    tag: str = "",
    regimes: Sequence[str] = ("L", "G", "P", "PrealOLD", "PrealGAP"),
    ref_dir: Optional[Path] = None,
    te_split: Optional[SplitStore] = None,
    max_abs_limit: float = 12.0,
) -> Dict[str, Any]:
    """Run Gate-v3 `ORDER-NLL` + `max|s|` + `0-tie` audit across saved predictions in `pred_dir`."""
    report: Dict[str, Any] = {
        "pred_dir": str(pred_dir),
        "ref_dir": str(ref_dir) if ref_dir is not None else "",
        "max_abs_limit": float(max_abs_limit),
        "regimes": {},
    }
    if val_ctx is not None:
        for rg in regimes:
            if rg == "test":
                continue
            p_cand = _resolve_regime_npy(pred_dir, rg, tag=tag)
            if p_cand is None:
                continue
            cand_arr = np.load(str(p_cand))
            ref_arr = None
            p_ref = _resolve_regime_npy(ref_dir, rg, tag=tag) if ref_dir is not None else None
            if p_ref is not None:
                ref_arr = np.load(str(p_ref))
            rep = compute_order_shape_report(cand_arr, val_ctx, ref_scores=ref_arr, max_abs_limit=max_abs_limit)
            rep["npy_path"] = str(p_cand)
            rep["sha256_16"] = _sha256_file(p_cand)[:16]
            if p_ref is not None:
                rep["ref_npy_path"] = str(p_ref)
            report["regimes"][rg] = rep

    p_te = _resolve_regime_npy(pred_dir, "test", tag=tag)
    if p_te is not None:
        te_arr = np.load(str(p_te))
        te_nonfin = int(np.sum(~np.isfinite(te_arr)))
        te_fin = np.nan_to_num(te_arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        te_max_abs = float(np.max(np.abs(te_fin))) if len(te_fin) > 0 else 0.0
        te_entry: Dict[str, Any] = {
            "npy_path": str(p_te),
            "sha256_16": _sha256_file(p_te)[:16],
            "n_rows": int(len(te_arr)),
            "n_nonfinite": te_nonfin,
            "max_abs": round(te_max_abs, 5),
            "max_abs_ok": bool(te_nonfin == 0 and te_max_abs <= float(max_abs_limit)),
        }
        if te_split is not None and len(te_arr) == int(te_split.c_off[-1]):
            tf, tr = _count_f32_ties(te_fin, te_split.c_off)
            te_entry["ties_feeds_f32"] = int(tf)
            te_entry["ties_rows_f32"] = int(tr)
        report["test"] = te_entry
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HSTU-Joint / TabM-PLR Weight-Space SWA-50 + Gate-v3 ORDER-NLL Evaluator")
    p.add_argument("--config", required=True, help="Path to ExperimentConfig JSON")
    p.add_argument("--best-ckpt", default="", help="Path to <tag>_best.pt (auto-resolved from run dir if omitted)")
    p.add_argument("--last-ckpt", default="", help="Path to <tag>_last.pt (auto-resolved from run dir if omitted)")
    p.add_argument("--alpha", type=float, default=0.5, help="Blend weight on best_ckpt (default 0.5)")
    p.add_argument("--no-ema", action="store_true", help="Blend 'raw' weights instead of EMA 'model' weights")
    p.add_argument("--out-ckpt", default="", help="Output SWA checkpoint path (default <run_dir>/<tag>_swa50.pt)")
    p.add_argument("--out-dir", default="", help="Eval output directory (default <run_dir>/eval_swa50)")
    p.add_argument("--regimes", default="", help="Comma-separated eval regimes override (default cfg.eval.regimes + test)")
    p.add_argument("--ref-eval-dir", default="", help="Optional reference eval dir for Gate-v3 3-way ORDER-NLL vs SHAPE-NLL decomposition (defaults to <run_dir>/eval_best if present)")
    p.add_argument("--eval-preds-only", default="", help="Skip SWA & inference; run CPU-only Gate-v3 ORDER-NLL + health audit on saved .npy predictions in this dir")
    p.add_argument("--max-abs-limit", type=float, default=12.0, help="Score magnitude guardrail (default 12.0)")
    p.add_argument("--override", action="append", default=[], help="Dot-notation KEY=VAL override")
    p.add_argument("--allow-val-sym-leak", action="store_true")
    p.add_argument("--no-zero-sym-blocks", action="store_true")
    p.add_argument("--save-ckpt-only", action="store_true", help="Only build & save SWA checkpoint without running eval")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
        force=True,
    )
    args = build_arg_parser().parse_args(argv)
    enable_fast_cuda_math()
    _ensure_builtin_registries()
    register_hstu_joint()
    # Ensure tabm_plr is registered when evaluating TabM SWA-50 checkpoints (e.g. s7091).
    try:
        from seq_tab_models.tabm.tabm_plr import TabMPLRBackbone  # noqa: F401
    except Exception:
        pass

    cfg = _load_config(args.config, args.override)
    run_dir = Path(cfg.paths.out_dir) / cfg.tag
    regimes = tuple(r.strip() for r in args.regimes.split(",") if r.strip()) if args.regimes else None
    audit_regimes = tuple(r for r in (regimes or cfg.eval.regimes or ("L", "G", "P", "PrealOLD", "PrealGAP")) if r != "test")
    t0 = time.perf_counter()

    # Optional CPU-only audit mode on already-saved predictions (`eval_best`, `eval_last`, `eval_swa50`).
    if str(args.eval_preds_only).strip():
        pred_dir = Path(args.eval_preds_only)
        ref_dir = Path(args.ref_eval_dir) if str(args.ref_eval_dir).strip() else None
        va_split = SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "val")
        te_split = (
            SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "test")
            if (Path(cfg.paths.cache_dir) / "test").is_dir()
            else None
        )
        try:
            val_ctx = _make_val_ctx(va_split, te_split)
            order_audit = audit_eval_dir_order_nll(
                pred_dir,
                val_ctx,
                tag=cfg.tag,
                regimes=audit_regimes,
                ref_dir=ref_dir,
                te_split=te_split,
                max_abs_limit=float(args.max_abs_limit),
            )
        finally:
            va_split.close()
            if te_split is not None:
                te_split.close()
        out_json = pred_dir / f"{cfg.tag}_order_nll_audit.json"
        _atomic_write_json(out_json, order_audit)
        print(json.dumps(order_audit, indent=2, default=str), flush=True)
        return 0

    best_p = Path(args.best_ckpt) if args.best_ckpt else (run_dir / f"{cfg.tag}_best.pt")
    last_p = Path(args.last_ckpt) if args.last_ckpt else (run_dir / f"{cfg.tag}_last.pt")
    if not best_p.is_file():
        raise FileNotFoundError(f"Missing best checkpoint: {best_p}")
    if not last_p.is_file():
        raise FileNotFoundError(f"Missing last checkpoint: {last_p}")

    a_pct = int(round(float(args.alpha) * 100.0))
    tag_sfx = f"swa{a_pct}_raw" if args.no_ema else f"swa{a_pct}"
    out_ckpt = Path(args.out_ckpt) if args.out_ckpt else (run_dir / f"{cfg.tag}_{tag_sfx}.pt")
    out_dir = Path(args.out_dir) if args.out_dir else (run_dir / f"eval_{tag_sfx}")

    saved_ckpt, swa_meta = build_swa_checkpoint(
        best_p, last_p, out_ckpt, alpha=float(args.alpha), use_raw=bool(args.no_ema)
    )
    print(f"[eval_hstu_swa50] Built {saved_ckpt} ({json.dumps(swa_meta)}) in {time.perf_counter()-t0:.1f}s", flush=True)

    if args.save_ckpt_only:
        print(json.dumps({"swa_ckpt": str(saved_ckpt), "swa_meta": swa_meta}, indent=2), flush=True)
        return 0

    only_test = regimes is not None and tuple(regimes) == ("test",)
    va_split = None if only_test else SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "val")
    te_split = (
        SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "test")
        if (Path(cfg.paths.cache_dir) / "test").is_dir()
        else None
    )
    try:
        val_ctx = None if only_test else _make_val_ctx(va_split, te_split)
        if cfg.model.arch == "tabm_plr":
            from seq_tab_models.tabm.train_tabm_ranker import run_tabm_eval

            sub_dir_name = out_dir.name if out_dir.parent == run_dir else str(out_dir)
            result = run_tabm_eval(
                cfg,
                saved_ckpt,
                use_real_data=(cfg.data.feed_set != "synthetic"),
                eval_regimes=regimes,
                allow_val_sym_leak=bool(args.allow_val_sym_leak),
                zero_sym_blocks=not bool(args.no_zero_sym_blocks),
                use_ema=True,
                sub_dir=sub_dir_name,
            )
        else:
            evaluator = _build_evaluator(
                cfg,
                ckpt_path=str(saved_ckpt),
                out_dir=str(out_dir),
                allow_val_sym_leak=bool(args.allow_val_sym_leak),
                zero_sym_blocks=not bool(args.no_zero_sym_blocks),
                no_ema=False,  # blended target weights are stored directly under 'model' in SWA ckpt!
            )
            result = evaluator.evaluate(regimes=regimes, ctx=val_ctx, save_outputs=True)

        ref_dir: Optional[Path] = None
        if str(args.ref_eval_dir).strip():
            ref_dir = Path(args.ref_eval_dir)
        elif (run_dir / "eval_best").is_dir():
            ref_dir = run_dir / "eval_best"

        order_audit = audit_eval_dir_order_nll(
            out_dir,
            val_ctx,
            tag=cfg.tag,
            regimes=audit_regimes,
            ref_dir=ref_dir,
            te_split=te_split,
            max_abs_limit=float(args.max_abs_limit),
        )
        _atomic_write_json(out_dir / f"{cfg.tag}_order_nll_audit.json", order_audit)
    finally:
        if va_split is not None:
            va_split.close()
        if te_split is not None:
            te_split.close()

    out_summary = {
        "tag": cfg.tag,
        "arch": cfg.model.arch,
        "swa_ckpt": str(saved_ckpt),
        "swa_meta": swa_meta,
        "eval": result,
        "order_nll_audit": order_audit,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(out_summary, indent=2, default=str), flush=True)
    return 0


__all__ = [
    "audit_eval_dir_order_nll",
    "blend_state_dicts",
    "build_swa_checkpoint",
    "compute_order_shape_report",
    "order_shape_transfer",
]

if __name__ == "__main__":
    raise SystemExit(main())
