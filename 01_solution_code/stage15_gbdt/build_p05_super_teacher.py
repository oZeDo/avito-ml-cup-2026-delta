#!/usr/bin/env python3
"""Build, calibrate, and audit the Multi-Architecture OOF P-05 Super-Teacher.

Implements the locked protocol from , , and :
  1. Loads 2-fold (or N-fold) strictly user-disjoint OOF arrays per architecture
     (either separate fold `.npy` files with NaN outside oof_fold, OR pre-stitched full-train `.npy`).
  2. Verifies 0 NaN, 0 Inf, exact row count, and 0 fold overlap.
  3. Fits ONE global scalar `invT` per (architecture, fold) strictly on that fold's own
     `rf==1` OOF feeds (after per-feed zero-centering ONLY -- ZERO `per_feed_standardize`!).
  4. Streams chunk-by-chunk (peak RAM < 1.5 GB even on 246.7M rows) to blend all architectures
     on the calibrated log-odds scale, preserving natural cross-feed `std(sd_f) ~ 0.22-0.26`.
  5. Audits:
       - Fold-0 vs Fold-1 distribution parity (`mean`, `std`, `p1/p99`, `mean(sd_f)`, `std(sd_f)`, `PSI`)
       - Final blended `std(sd_f)` check (target `0.22-0.26`, warns outside `[0.18, 0.32]`)
       - Train OOF Spearman/Pearson correlation vs `teacher_g35` (if provided)
       - Validation 4-regime (`G / PrealOLD / PrealGAP / P`, `d0 / d2`) NDCG of the matched
         `invT`-calibrated ensemble (target `val_G > 0.40728` = `teacher_g35`) and
         `spear(P-05, D12_S4)` (target `<= 0.962`).
  6. Writes output `.npy` atomically + `<out>.p05_manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ranker_core.core.metrics import FeedMetricContext, fit_cal_nll, ndcg_per_feed, psi_ks_1d
from ranker_core.data.split import SplitStore, compute_clean_val_mask, user_fold_mask
from ranker_core.evaluation.ensemble import _infeed_center
from ranker_core.evaluation.signed_gate import _resolve_day_masks


def _sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _infeed_center_chunk(arr: np.ndarray, local_off: np.ndarray) -> np.ndarray:
    """Zero-center each feed in a contiguous chunk WITHOUT dividing by std_f."""
    out = np.asarray(arr, dtype=np.float64).copy()
    lengths = np.diff(local_off)
    pos = lengths > 0
    if not np.all(pos):
        valid_starts = local_off[:-1][pos]
        valid_lens = lengths[pos]
        sums = np.add.reduceat(out, valid_starts)
        means = sums / valid_lens
        # Map back per row
        feed_means = np.zeros(len(lengths), dtype=np.float64)
        feed_means[pos] = means
        out -= np.repeat(feed_means, lengths)
    else:
        sums = np.add.reduceat(out, local_off[:-1])
        means = sums / lengths
        out -= np.repeat(means, lengths)
    return out


def _per_feed_sds_from_chunk(arr: np.ndarray, local_off: np.ndarray) -> np.ndarray:
    """Compute per-feed std (population ddof=0) for all feeds with M >= 2 in a chunk."""
    lengths = np.diff(local_off)
    if len(lengths) == 0:
        return np.empty(0, dtype=np.float64)
    centered = _infeed_center_chunk(arr, local_off)
    sq = centered * centered
    # reduceat requires strictly valid starts; filter M >= 2
    ok = lengths >= 2
    if not np.any(ok):
        return np.empty(0, dtype=np.float64)
    # Build reduced sums for all positive-length feeds then slice ok
    pos = lengths > 0
    sums_sq = np.zeros(len(lengths), dtype=np.float64)
    sums_sq[pos] = np.add.reduceat(sq, local_off[:-1][pos])
    return np.sqrt(sums_sq[ok] / lengths[ok])


def _extract_feeds_packed(
    mm: np.ndarray,
    c_off: np.ndarray,
    y_all: np.ndarray,
    fids: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather selected feeds into contiguous packed (scores, y, packed_c_off)."""
    starts = c_off[fids]
    ends = c_off[fids + 1]
    lens = ends - starts
    total = int(lens.sum())
    packed_off = np.empty(len(fids) + 1, dtype=np.int64)
    packed_off[0] = 0
    np.cumsum(lens, out=packed_off[1:])
    scores = np.empty(total, dtype=np.float64)
    y_out = np.empty(total, dtype=np.int8)
    for i in range(len(fids)):
        a0, b0 = int(starts[i]), int(ends[i])
        a1, b1 = int(packed_off[i]), int(packed_off[i + 1])
        scores[a1:b1] = mm[a0:b0]
        y_out[a1:b1] = y_all[a0:b0]
    return scores, y_out, packed_off


def _fit_fold_invT_and_stats(
    mm: np.ndarray,
    c_off: np.ndarray,
    y_all: np.ndarray,
    fold_rf1_fids: np.ndarray,
    max_cal_feeds: int = 0,
) -> Dict[str, Any]:
    """Fit global invT on a single (arch, fold)'s own rf==1 OOF feeds (zero per-feed std norm)."""
    if len(fold_rf1_fids) == 0:
        raise ValueError("fold_rf1_fids is empty; cannot fit global invT")
    if max_cal_feeds > 0 and len(fold_rf1_fids) > max_cal_feeds:
        stride = max(1, len(fold_rf1_fids) // max_cal_feeds)
        sel = fold_rf1_fids[::stride][:max_cal_feeds]
    else:
        sel = fold_rf1_fids

    raw_s, y_s, p_off = _extract_feeds_packed(mm, c_off, y_all, sel)
    if not np.all(np.isfinite(raw_s)):
        n_bad = int((~np.isfinite(raw_s)).sum())
        raise ValueError(f"Non-finite values ({n_bad}) detected inside OOF fold rf==1 rows!")

    cen_s = _infeed_center_chunk(raw_s, p_off)
    sds_raw = _per_feed_sds_from_chunk(cen_s, p_off)

    M_sel = np.diff(p_off).astype(np.int32)
    clean_sel = np.ones(len(sel), dtype=bool)
    fctx = FeedMetricContext(y=y_s, c_off=p_off, clean_mask=clean_sel, M=M_sel)
    inv_t, cal_nll = fit_cal_nll(cen_s, y_s, p_off, clean_sel, ctx=fctx)
    inv_t = float(inv_t)
    cal_nll = float(cal_nll)
    nd_rf1 = float(ndcg_per_feed(y_s, cen_s, p_off, mode="pessimistic", ctx=fctx).mean())

    cal_s = inv_t * cen_s
    sds_cal = sds_raw * inv_t
    q_cal = np.percentile(cal_s, [1.0, 50.0, 99.0])
    return {
        "n_rf1_feeds_used": int(len(sel)),
        "n_rf1_rows_used": int(len(cal_s)),
        "invT": inv_t,
        "cal_nll": cal_nll,
        "oof_rf1_ndcg": nd_rf1,
        "raw_mean_sd_f": float(sds_raw.mean()) if len(sds_raw) else 0.0,
        "raw_std_sd_f": float(sds_raw.std()) if len(sds_raw) else 0.0,
        "cal_mean": float(cal_s.mean()),
        "cal_std": float(cal_s.std()),
        "cal_p1": float(q_cal[0]),
        "cal_p50": float(q_cal[1]),
        "cal_p99": float(q_cal[2]),
        "cal_mean_sd_f": float(sds_cal.mean()) if len(sds_cal) else 0.0,
        "cal_std_sd_f": float(sds_cal.std()) if len(sds_cal) else 0.0,
        "_sample_cal_s": cal_s,  # stripped before JSON dump
    }


def _load_spec(spec_path: Path) -> Dict[str, Any]:
    data = json.loads(spec_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data.get("architectures"):
        raise ValueError(f"Spec {spec_path} must contain non-empty 'architectures' list")
    return data


def _resolve_val_file(val_dir: Path, regime: str) -> Optional[Path]:
    if not val_dir.is_dir():
        return None
    matches = sorted(val_dir.glob(f"*_{regime}.npy"))
    return matches[0] if matches else None


def build_p05_super_teacher(
    spec: Mapping[str, Any],
    *,
    cache_dir: Path,
    raw_dir: Path,
    rand_feeds_path: Path,
    out_path: Path,
    dtype: str = "float32",
    chunk_feeds: int = 50000,
    max_cal_feeds: int = 0,
    teacher_g35_path: Optional[Path] = None,
    d12s4_val_g_path: Optional[Path] = None,
    teacher_g35_val_g_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
    strict_parity: bool = True,
    max_val_g_diff_u: float = 80.0,
    max_oof_ndcg_diff_u: float = 80.0,
    max_psi: float = 0.005,
    max_bucket_psi: float = 0.010,
    min_std_sd_f: float = 0.15,
    max_std_sd_f: float = 0.40,
) -> Dict[str, Any]:
    t0 = time.time()
    out_dtype = np.float16 if dtype == "float16" else np.float32

    tr = SplitStore(cache_dir, raw_dir, "train")
    try:
        return _build_p05_super_teacher_impl(
            spec,
            tr=tr,
            cache_dir=cache_dir,
            raw_dir=raw_dir,
            rand_feeds_path=rand_feeds_path,
            out_path=out_path,
            dtype=dtype,
            chunk_feeds=chunk_feeds,
            max_cal_feeds=max_cal_feeds,
            teacher_g35_path=teacher_g35_path,
            d12s4_val_g_path=d12s4_val_g_path,
            teacher_g35_val_g_path=teacher_g35_val_g_path,
            work_dir=work_dir,
            t0=t0,
            out_dtype=out_dtype,
            strict_parity=strict_parity,
            max_val_g_diff_u=max_val_g_diff_u,
            max_oof_ndcg_diff_u=max_oof_ndcg_diff_u,
            max_psi=max_psi,
            max_bucket_psi=max_bucket_psi,
            min_std_sd_f=min_std_sd_f,
            max_std_sd_f=max_std_sd_f,
        )
    finally:
        tr.close()


def _close_mm(mm: Any) -> None:
    if isinstance(mm, np.memmap):
        m = getattr(mm, "_mmap", None)
        if m is not None:
            try:
                m.close()
            except Exception:
                pass


def _build_p05_super_teacher_impl(
    spec: Mapping[str, Any],
    *,
    tr: SplitStore,
    cache_dir: Path,
    raw_dir: Path,
    rand_feeds_path: Path,
    out_path: Path,
    dtype: str,
    chunk_feeds: int,
    max_cal_feeds: int,
    teacher_g35_path: Optional[Path],
    d12s4_val_g_path: Optional[Path],
    teacher_g35_val_g_path: Optional[Path],
    work_dir: Optional[Path],
    t0: float,
    out_dtype: Any,
    strict_parity: bool,
    max_val_g_diff_u: float,
    max_oof_ndcg_diff_u: float,
    max_psi: float,
    max_bucket_psi: float,
    min_std_sd_f: float,
    max_std_sd_f: float,
) -> Dict[str, Any]:
    c_off = tr.c_off
    n_feeds = int(tr.n)
    n_rows = int(c_off[-1])
    y_tr = np.asarray(tr.col("c_target"), dtype=np.int8)

    rf = np.asarray(np.load(rand_feeds_path), dtype=bool).ravel()
    if len(rf) != n_feeds:
        raise ValueError(f"rand_feeds length {len(rf)} != train n_feeds {n_feeds}")

    archs_in = list(spec["architectures"])
    raw_weights = np.array([float(a.get("weight", 1.0)) for a in archs_in], dtype=np.float64)
    if np.any(raw_weights <= 0) or not np.all(np.isfinite(raw_weights)):
        raise ValueError(f"Invalid architecture weights: {raw_weights}")
    arch_weights = raw_weights / raw_weights.sum()

    # Step 1: Resolve fold masks, validate arrays, and fit per-(arch, fold) global invT on rf==1 OOF feeds.
    fold_mask_cache: Dict[str, np.ndarray] = {}
    arch_runtime: List[Dict[str, Any]] = []
    arch_reports: List[Dict[str, Any]] = []

    for a_idx, a_spec in enumerate(archs_in):
        aname = str(a_spec["name"])
        folds_in = list(a_spec["folds"])
        if len(folds_in) < 2:
            raise ValueError(f"Architecture {aname!r} must have >=2 disjoint folds, got {len(folds_in)}")

        # Map each feed to exactly one fold index for this architecture
        feed_to_fold = np.full(n_feeds, -1, dtype=np.int16)
        fold_mms: List[np.ndarray] = []
        fold_invTs: List[float] = []
        fold_reports: List[Dict[str, Any]] = []
        fold_samples: List[np.ndarray] = []

        for f_idx, f_spec in enumerate(folds_in):
            oof_fold_str = str(f_spec["oof_fold"]).strip()
            if oof_fold_str not in fold_mask_cache:
                fold_mask_cache[oof_fold_str] = user_fold_mask(tr, oof_fold_str)
            fmask = fold_mask_cache[oof_fold_str]
            if np.any(feed_to_fold[fmask] >= 0):
                raise ValueError(f"[{aname}] Overlapping fold masks detected for oof_fold={oof_fold_str!r}")
            feed_to_fold[fmask] = f_idx

            npy_path = Path(f_spec["oof_npy"])
            if not npy_path.is_file():
                raise FileNotFoundError(f"[{aname} fold={oof_fold_str}] Missing OOF npy: {npy_path}")
            mm = np.load(npy_path, mmap_mode="r")
            if mm.ndim != 1 or len(mm) != n_rows:
                raise ValueError(
                    f"[{aname} fold={oof_fold_str}] Shape {mm.shape} != expected ({n_rows},)"
                )
            fold_mms.append(mm)

            rf1_fids = np.flatnonzero(fmask & rf)
            f_stats = _fit_fold_invT_and_stats(mm, c_off, y_tr, rf1_fids, max_cal_feeds=max_cal_feeds)
            sample_s = f_stats.pop("_sample_cal_s")
            fold_samples.append(sample_s)
            fold_invTs.append(float(f_stats["invT"]))
            fold_reports.append({
                "oof_fold": oof_fold_str,
                "oof_npy": str(npy_path),
                "n_feeds": int(fmask.sum()),
                "val_dir": str(f_spec.get("val_dir", "")),
                **f_stats,
            })

        if np.any(feed_to_fold < 0):
            n_unc = int((feed_to_fold < 0).sum())
            raise ValueError(f"[{aname}] Fold specs do not cover all train feeds: {n_unc}/{n_feeds} uncovered")

        # Fold-0 vs Fold-1 parity audit (on rf==1 calibrated OOF scores + OOF rf==1 NDCG parity!)
        f01_psi = float(psi_ks_1d(fold_samples[0], fold_samples[1])["psi"]) if len(fold_samples) >= 2 else 0.0
        oof_ndcgs = [float(fr["oof_rf1_ndcg"]) for fr in fold_reports]
        oof_ndcg_diff_u = float((max(oof_ndcgs) - min(oof_ndcgs)) * 1e5) if len(oof_ndcgs) >= 2 else 0.0
        arch_runtime.append({
            "name": aname,
            "weight": float(arch_weights[a_idx]),
            "feed_to_fold": feed_to_fold,
            "fold_mms": fold_mms,
            "fold_invTs": fold_invTs,
            "folds_spec": folds_in,
        })
        arch_reports.append({
            "name": aname,
            "weight": float(arch_weights[a_idx]),
            "fold0_to_fold1_psi": f01_psi,
            "oof_rf1_ndcg_fold_diff_u": oof_ndcg_diff_u,
            "folds": fold_reports,
        })

    # Step 2: Stream chunk-by-chunk across ALL 3.15M train feeds into tmp_path;
    # run FULL stratified all-day parity + val fold parity BEFORE atomic os.replace!
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.{os.getpid()}.npy")
    out_mm = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=out_dtype, shape=(n_rows,))

    # Build deterministic ALL-DAY stratified rf==1 sampling mask across (d0..4, d5..12, d13) x (fold0, fold1)
    # so Days 5-13 (including I-02v2 / f5r-active days) are audited uniformly instead of chunk-0 only!
    canon_f2f = arch_runtime[0]["feed_to_fold"]
    if tr.has_col("ts"):
        tr_ts = np.asarray(tr.col("ts"), dtype=np.int64)
        tr_day = (tr_ts + 3 * 3600) // 86400
        tr_day -= int(tr_day.min())
    else:
        tr_day = np.zeros(n_feeds, dtype=np.int64)

    bucket_masks: Dict[str, np.ndarray] = {
        "d0_4": tr_day <= 4,
        "d5_12": (tr_day >= 5) & (tr_day <= 12),
        "d13": tr_day >= 13,
    }
    # Separate masks:
    # (1) bucket_sample_mask: up to 2,500 rf==1 feeds per (bucket, fold) for high-power per-bucket PSI audit;
    # (2) pooled_sample_mask: STRICTLY proportional to natural rf==1 feed counts per (bucket, fold)
    #     so pooled blend_f01_psi and std(sd_f) reflect exact natural day proportions (NOT 33% on d13, !).
    bucket_sample_mask = np.zeros(n_feeds, dtype=bool)
    pooled_sample_mask = np.zeros(n_feeds, dtype=bool)
    max_feeds_per_bucket_fold = 2500
    max_pooled_feeds_per_fold = 6000
    natural_rf1_bucket_counts: Dict[str, int] = {b: int((rf & bm).sum()) for b, bm in bucket_masks.items()}
    total_rf1_feeds = max(int(rf.sum()), 1)
    for fi in (0, 1):
        avail_fold = np.flatnonzero(rf & (canon_f2f == fi))
        if len(avail_fold) > max_pooled_feeds_per_fold:
            p_idx = np.linspace(0, len(avail_fold) - 1, max_pooled_feeds_per_fold, dtype=np.int64)
            pooled_sample_mask[avail_fold[p_idx]] = True
        else:
            pooled_sample_mask[avail_fold] = True
    for bname, bmask in bucket_masks.items():
        for fi in (0, 1):
            avail = np.flatnonzero(rf & bmask & (canon_f2f == fi))
            if len(avail) == 0:
                continue
            if len(avail) > max_feeds_per_bucket_fold:
                idx = np.linspace(0, len(avail) - 1, max_feeds_per_bucket_fold, dtype=np.int64)
                avail = avail[idx]
            bucket_sample_mask[avail] = True
    any_sample_mask = bucket_sample_mask | pooled_sample_mask

    blend_rf1_samples: Dict[int, List[np.ndarray]] = {0: [], 1: []}
    blend_rf1_sds: Dict[int, List[np.ndarray]] = {0: [], 1: []}
    bucket_rf1_samples: Dict[str, Dict[int, List[np.ndarray]]] = {b: {0: [], 1: []} for b in bucket_masks}
    bucket_rf1_sds: Dict[str, Dict[int, List[np.ndarray]]] = {b: {0: [], 1: []} for b in bucket_masks}
    g35_mm = np.load(teacher_g35_path, mmap_mode="r") if (teacher_g35_path and teacher_g35_path.is_file()) else None
    corr_p05_chunks: List[np.ndarray] = []
    corr_g35_chunks: List[np.ndarray] = []
    n_nan_total = 0
    n_inf_total = 0
    val_report: Dict[str, Any] = {"available": False}

    try:
        try:
            for f_start in range(0, n_feeds, chunk_feeds):
                f_end = min(n_feeds, f_start + chunk_feeds)
                r_start = int(c_off[f_start])
                r_end = int(c_off[f_end])
                local_off = c_off[f_start : f_end + 1] - r_start
                local_lens = np.diff(local_off)
                chunk_n = r_end - r_start
                acc = np.zeros(chunk_n, dtype=np.float64)

                for ar in arch_runtime:
                    w = ar["weight"]
                    f2f_chunk = ar["feed_to_fold"][f_start:f_end]
                    arch_buf = np.empty(chunk_n, dtype=np.float64)
                    invT_per_feed = np.empty(f_end - f_start, dtype=np.float64)

                    same_file = len({str(fs["oof_npy"]) for fs in ar["folds_spec"]}) == 1
                    if same_file:
                        arch_buf[:] = ar["fold_mms"][0][r_start:r_end]
                        for fi, inv_t in enumerate(ar["fold_invTs"]):
                            invT_per_feed[f2f_chunk == fi] = inv_t
                    else:
                        row_fold = np.repeat(f2f_chunk, local_lens)
                        for fi, (mm, inv_t) in enumerate(zip(ar["fold_mms"], ar["fold_invTs"])):
                            sl = mm[r_start:r_end]
                            rm = row_fold == fi
                            if np.any(np.isfinite(sl[~rm])):
                                n_ov = int(np.isfinite(sl[~rm]).sum())
                                raise ValueError(
                                    f"[{ar['name']} fold_idx={fi}] OOF LEAK/OVERLAP: {n_ov} finite rows outside declared oof_fold in feeds [{f_start}:{f_end}]!"
                                )
                            if np.any(rm):
                                arch_buf[rm] = sl[rm]
                            invT_per_feed[f2f_chunk == fi] = inv_t

                    if not np.all(np.isfinite(arch_buf)):
                        bad = int((~np.isfinite(arch_buf)).sum())
                        raise ValueError(
                            f"[{ar['name']}] Non-finite ({bad}) OOF values in feeds [{f_start}:{f_end}]!"
                        )
                    cen = _infeed_center_chunk(arch_buf, local_off)
                    acc += w * np.repeat(invT_per_feed, local_lens) * cen

                acc = _infeed_center_chunk(acc, local_off)
                casted = acc.astype(out_dtype)
                n_nan_total += int(np.isnan(casted).sum())
                n_inf_total += int(np.isinf(casted).sum())
                out_mm[r_start:r_end] = casted

                # Collect (a) naturally proportional pooled rf==1 diagnostics and (b) per-bucket diagnostics
                sm_any = any_sample_mask[f_start:f_end]
                if np.any(sm_any):
                    c_f2f = canon_f2f[f_start:f_end]
                    pm_chunk = pooled_sample_mask[f_start:f_end]
                    for fi in (0, 1):
                        p_sel = np.flatnonzero(pm_chunk & (c_f2f == fi))
                        if len(p_sel) > 0:
                            segs = [acc[int(local_off[j]) : int(local_off[j + 1])] for j in p_sel]
                            sds = np.array([float(np.std(sg)) for sg in segs if len(sg) >= 2], dtype=np.float64)
                            cat = np.concatenate(segs)
                            blend_rf1_samples[fi].append(cat)
                            if len(sds):
                                blend_rf1_sds[fi].append(sds)
                            if g35_mm is not None and fi == 0:
                                g_segs = [
                                    g35_mm[r_start + int(local_off[j]) : r_start + int(local_off[j + 1])].astype(np.float64)
                                    for j in p_sel
                                ]
                                corr_p05_chunks.append(cat)
                                corr_g35_chunks.append(np.concatenate(g_segs))
                    bm_sel_mask = bucket_sample_mask[f_start:f_end]
                    for bname, bmask in bucket_masks.items():
                        bm_chunk = bmask[f_start:f_end]
                        for fi in (0, 1):
                            sel_local = np.flatnonzero(bm_sel_mask & bm_chunk & (c_f2f == fi))
                            if len(sel_local) == 0:
                                continue
                            segs = [acc[int(local_off[j]) : int(local_off[j + 1])] for j in sel_local]
                            sds = np.array([float(np.std(sg)) for sg in segs if len(sg) >= 2], dtype=np.float64)
                            bucket_rf1_samples[bname][fi].append(np.concatenate(segs))
                            if len(sds):
                                bucket_rf1_sds[bname][fi].append(sds)

            out_mm.flush()
            del out_mm
            if n_nan_total > 0 or n_inf_total > 0:
                raise ValueError(f"Output OOF teacher has non-finite entries: nan={n_nan_total}, inf={n_inf_total}")

            # Step 3: Aggregate stratified all-day fold-0 vs fold-1 parity & std(sd_f) health audit
            f0_s = np.concatenate(blend_rf1_samples[0]) if blend_rf1_samples[0] else np.empty(0)
            f1_s = np.concatenate(blend_rf1_samples[1]) if blend_rf1_samples[1] else np.empty(0)
            all_s = np.concatenate([f0_s, f1_s]) if (len(f0_s) and len(f1_s)) else (f0_s if len(f0_s) else f1_s)
            f0_sd = np.concatenate(blend_rf1_sds[0]) if blend_rf1_sds[0] else np.empty(0)
            f1_sd = np.concatenate(blend_rf1_sds[1]) if blend_rf1_sds[1] else np.empty(0)
            all_sd = np.concatenate([f0_sd, f1_sd]) if (len(f0_sd) and len(f1_sd)) else (f0_sd if len(f0_sd) else f1_sd)

            def _dist_summary(vals: np.ndarray, sds: np.ndarray) -> Dict[str, float]:
                if len(vals) == 0:
                    return {}
                q = np.percentile(vals, [1.0, 50.0, 99.0])
                return {
                    "n_rows": int(len(vals)),
                    "n_feeds_sd": int(len(sds)),
                    "mean": float(vals.mean()),
                    "std": float(vals.std()),
                    "p1": float(q[0]),
                    "p50": float(q[1]),
                    "p99": float(q[2]),
                    "mean_sd_f": float(sds.mean()) if len(sds) else 0.0,
                    "std_sd_f": float(sds.std()) if len(sds) else 0.0,
                }

            by_day_bucket: Dict[str, Any] = {}
            for bname in bucket_masks:
                bf0 = np.concatenate(bucket_rf1_samples[bname][0]) if bucket_rf1_samples[bname][0] else np.empty(0)
                bf1 = np.concatenate(bucket_rf1_samples[bname][1]) if bucket_rf1_samples[bname][1] else np.empty(0)
                ball = np.concatenate([bf0, bf1]) if (len(bf0) and len(bf1)) else (bf0 if len(bf0) else bf1)
                bsd0 = np.concatenate(bucket_rf1_sds[bname][0]) if bucket_rf1_sds[bname][0] else np.empty(0)
                bsd1 = np.concatenate(bucket_rf1_sds[bname][1]) if bucket_rf1_sds[bname][1] else np.empty(0)
                bsd = np.concatenate([bsd0, bsd1]) if (len(bsd0) and len(bsd1)) else (bsd0 if len(bsd0) else bsd1)
                if len(ball) == 0:
                    continue
                b_psi = float(psi_ks_1d(bf0, bf1)["psi"]) if (len(bf0) > 100 and len(bf1) > 100) else 0.0
                by_day_bucket[bname] = {
                    **_dist_summary(ball, bsd),
                    "natural_rf1_share": round(natural_rf1_bucket_counts[bname] / total_rf1_feeds, 5),
                    "n_rows_f0": int(len(bf0)),
                    "n_rows_f1": int(len(bf1)),
                    "fold0_to_fold1_psi": b_psi,
                }

            blend_f01_psi = float(psi_ks_1d(f0_s, f1_s)["psi"]) if (len(f0_s) > 100 and len(f1_s) > 100) else 0.0
            final_std_sd_f = float(all_sd.std()) if len(all_sd) else 0.0
            std_sd_f_ok = min_std_sd_f <= final_std_sd_f <= max_std_sd_f

            train_vs_g35: Dict[str, float] = {}
            if corr_p05_chunks and corr_g35_chunks:
                p_vec = np.concatenate(corr_p05_chunks)
                g_vec = np.concatenate(corr_g35_chunks)
                train_vs_g35 = {
                    "n_rows": int(len(p_vec)),
                    "pearson": float(np.corrcoef(p_vec, g_vec)[0, 1]),
                    "spearman": float(spearmanr(p_vec, g_vec).statistic),
                }

            # Step 4: Validation 4-Regime Evaluation + Per-Fold val_{G,PrealOLD,P} Parity Check (BEFORE os.replace!)
            have_all_val = all(
                all(bool(fs.get("val_dir")) and Path(fs["val_dir"]).is_dir() for fs in ar["folds_spec"])
                for ar in arch_runtime
            )
            per_arch_val_fold_diff_u: Dict[str, Dict[str, float]] = {}
            parity_val_regimes = ("G", "PrealOLD", "P")
            if have_all_val and (cache_dir / "val").is_dir():
                sv = SplitStore(cache_dir, raw_dir, "val")
                try:
                    vy = np.asarray(sv.col("c_target"), dtype=np.int8)
                    vts = np.asarray(sv.col("ts"), dtype=np.int64)
                    vday = (vts + 3 * 3600) // 86400
                    vday -= vday.min()
                    te_for_clean = SplitStore(cache_dir, raw_dir, "test") if (cache_dir / "test").is_dir() else None
                    try:
                        vclean = compute_clean_val_mask(sv, te_for_clean)
                    finally:
                        if te_for_clean is not None:
                            te_for_clean.close()
                    vctx = FeedMetricContext(y=vy, c_off=sv.c_off, clean_mask=vclean, M=sv.M, day=vday, ts=vts)
                    dm = _resolve_day_masks(vctx)
                    m_d0, m_d2 = dm.get("d0"), dm.get("d2")

                    val_regimes: Dict[str, Any] = {}
                    blended_val_g: Optional[np.ndarray] = None
                    for reg in ("G", "PrealOLD", "PrealGAP", "P"):
                        ok_reg = True
                        blend_v = np.zeros(int(sv.c_off[-1]), dtype=np.float64)
                        for a_idx, ar in enumerate(arch_runtime):
                            n_f = len(ar["folds_spec"])
                            fold_reg_scores: List[float] = []
                            for fi, fs in enumerate(ar["folds_spec"]):
                                vp = _resolve_val_file(Path(fs["val_dir"]), reg)
                                if vp is None:
                                    ok_reg = False
                                    break
                                va = np.asarray(np.load(vp), dtype=np.float64).ravel()
                                vc = _infeed_center(va, sv.c_off)
                                if reg in parity_val_regimes:
                                    fg = float(ndcg_per_feed(vy, vc, sv.c_off, mode="pessimistic", ctx=vctx)[vclean].mean())
                                    fold_reg_scores.append(fg)
                                    arch_reports[a_idx]["folds"][fi][f"val_{reg}_clean"] = fg
                                blend_v += (ar["weight"] / n_f) * ar["fold_invTs"][fi] * vc
                            if not ok_reg:
                                break
                            if reg in parity_val_regimes and len(fold_reg_scores) >= 2:
                                diff_u = float((max(fold_reg_scores) - min(fold_reg_scores)) * 1e5)
                                per_arch_val_fold_diff_u.setdefault(reg, {})[ar["name"]] = diff_u
                                arch_reports[a_idx][f"val_{reg}_fold_diff_u"] = diff_u
                        if not ok_reg:
                            continue
                        nd = ndcg_per_feed(vy, blend_v, sv.c_off, mode="pessimistic", ctx=vctx)
                        rec = {
                            "ndcg_clean": float(nd[vclean].mean()),
                            "d0": float(nd[m_d0].mean()) if m_d0 is not None else None,
                            "d2": float(nd[m_d2].mean()) if m_d2 is not None else None,
                        }
                        val_regimes[reg] = rec
                        if reg == "G":
                            blended_val_g = blend_v

                    if val_regimes:
                        val_report = {
                            "available": True,
                            "regimes": val_regimes,
                            "per_arch_val_fold_diff_u": per_arch_val_fold_diff_u,
                            "teacher_g35_reference": {
                                "raw_val_G": 0.406455,
                                "target_bar_val_G": 0.40728,
                            },
                        }
                        if blended_val_g is not None:
                            if d12s4_val_g_path and d12s4_val_g_path.is_file():
                                d12g = np.asarray(np.load(d12s4_val_g_path), dtype=np.float64).ravel()
                                val_report["vs_D12_S4_G"] = {
                                    "pearson": float(np.corrcoef(blended_val_g, d12g)[0, 1]),
                                    "spearman": float(spearmanr(blended_val_g, d12g).statistic),
                                }
                            if teacher_g35_val_g_path and teacher_g35_val_g_path.is_file():
                                tg = np.asarray(np.load(teacher_g35_val_g_path), dtype=np.float64).ravel()
                                val_report["vs_teacher_g35_G"] = {
                                    "pearson": float(np.corrcoef(blended_val_g, tg)[0, 1]),
                                    "spearman": float(spearmanr(blended_val_g, tg).statistic),
                                }
                        g_score = val_regimes.get("G", {}).get("ndcg_clean", 0.0)
                        spear_d12 = val_report.get("vs_D12_S4_G", {}).get("spearman", None)
                        all_val_diffs = [v for d in per_arch_val_fold_diff_u.values() for v in d.values()]
                        val_report["gates"] = {
                            "beats_teacher_g35_raw_0406455": bool(g_score > 0.406455),
                            "beats_teacher_g35_target_040728": bool(g_score > 0.40728),
                            "spear_vs_D12S4_le_0962": (bool(spear_d12 <= 0.962) if spear_d12 is not None else None),
                            "std_sd_f_healthy": bool(std_sd_f_ok),
                            "fold_parity_psi_le_max": bool(blend_f01_psi <= max_psi),
                            "max_val_fold_diff_u_le_limit": bool(all(v <= max_val_g_diff_u for v in all_val_diffs)),
                        }
                finally:
                    sv.close()

            # Step 5: STRICT PARITY HARD-ABORT BEFORE os.replace!
            parity_failures: List[str] = []
            if blend_f01_psi > max_psi:
                parity_failures.append(f"blended fold01_PSI={blend_f01_psi:.6f} > {max_psi}")
            for bname, bd in by_day_bucket.items():
                if bd["n_rows_f0"] >= 500 and bd["n_rows_f1"] >= 500 and bd["fold0_to_fold1_psi"] > max_bucket_psi:
                    parity_failures.append(
                        f"bucket[{bname}] fold01_PSI={bd['fold0_to_fold1_psi']:.6f} > {max_bucket_psi}"
                    )
            for ar_rep in arch_reports:
                if ar_rep["fold0_to_fold1_psi"] > max_psi:
                    parity_failures.append(
                        f"arch[{ar_rep['name']}] fold01_PSI={ar_rep['fold0_to_fold1_psi']:.6f} > {max_psi}"
                    )
                if ar_rep["oof_rf1_ndcg_fold_diff_u"] > max_oof_ndcg_diff_u:
                    parity_failures.append(
                        f"arch[{ar_rep['name']}] |oof_rf1_ndcg(f0)-oof_rf1_ndcg(f1)|={ar_rep['oof_rf1_ndcg_fold_diff_u']:.1f}u > {max_oof_ndcg_diff_u:.1f}u"
                    )
            for reg, arch_map in per_arch_val_fold_diff_u.items():
                for aname, diff_u in arch_map.items():
                    if diff_u > max_val_g_diff_u:
                        parity_failures.append(
                            f"arch[{aname}] |val_{reg}(f0)-val_{reg}(f1)|={diff_u:.1f}u > {max_val_g_diff_u:.1f}u"
                        )
            if not std_sd_f_ok:
                parity_failures.append(
                    f"blended std(sd_f)={final_std_sd_f:.4f} outside [{min_std_sd_f:.2f}, {max_std_sd_f:.2f}]"
                )
            if strict_parity and parity_failures:
                raise ValueError("[STRICT_PARITY_ABORT] Refusing to publish OOF teacher: " + "; ".join(parity_failures))

            # Only commit atomic os.replace AFTER every parity & scale audit passes!
            os.replace(tmp_path, out_path)
        except Exception:
            try:
                del out_mm
            except Exception:
                pass
            if tmp_path.exists():
                tmp_path.unlink()
            raise
    finally:
        for ar in arch_runtime:
            for mm in ar["fold_mms"]:
                _close_mm(mm)
        _close_mm(g35_mm)

    manifest: Dict[str, Any] = {
        "out_path": str(out_path),
        "dtype": str(out_dtype.__name__),
        "n_feeds": n_feeds,
        "n_rows": n_rows,
        "nan_rows": n_nan_total,
        "inf_rows": n_inf_total,
        "sha256": _sha256_file(out_path),
        "elapsed_sec": round(time.time() - t0, 2),
        "strict_parity": bool(strict_parity),
        "parity_failures": parity_failures,
        "architectures": arch_reports,
        "blended_oof_rf1_audit": {
            "all": _dist_summary(all_s, all_sd),
            "fold0": _dist_summary(f0_s, f0_sd),
            "fold1": _dist_summary(f1_s, f1_sd),
            "by_day_bucket": by_day_bucket,
            "fold0_to_fold1_psi": blend_f01_psi,
            "std_sd_f_target_022_026": final_std_sd_f,
            "std_sd_f_healthy": std_sd_f_ok,
        },
        "train_oof_vs_teacher_g35": train_vs_g35,
        "val_audit": val_report,
    }

    man_path = out_path.with_suffix(".p05_manifest.json")
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build & audit calibrated Multi-Arch OOF P-05 Super-Teacher")
    p.add_argument("--spec", required=True, type=Path, help="JSON spec listing architectures & fold OOF paths")
    p.add_argument("--cache-dir", required=True, type=Path)
    p.add_argument("--raw-dir", required=True, type=Path)
    p.add_argument("--rand-feeds", required=True, type=Path, help="Path to train_rand_feeds.npy")
    p.add_argument("--out", required=True, type=Path, help="Output blended OOF teacher .npy path")
    p.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    p.add_argument("--chunk-feeds", type=int, default=50000)
    p.add_argument("--max-cal-feeds", type=int, default=0, help="0 = ALL rf==1 OOF feeds per fold")
    p.add_argument("--teacher-g35", type=Path, default=None, help="Optional train teacher_g35 .npy for OOF corr")
    p.add_argument("--d12s4-val-g", type=Path, default=None, help="Optional D12_S4 val_G .npy for spear<=0.962 gate")
    p.add_argument("--teacher-g35-val-g", type=Path, default=None, help="Optional teacher_g35 val_G .npy")
    p.add_argument("--work-dir", type=Path, default=None, help="Optional work_dir containing x_fut_val.npy")
    p.add_argument("--strict-parity", dest="strict_parity", action="store_true", default=True, help="Hard-abort BEFORE os.replace if fold parity or std(sd_f) fails (default: True)")
    p.add_argument("--no-strict-parity", dest="strict_parity", action="store_false", help="Disable strict parity hard abort")
    p.add_argument("--max-val-g-diff-u", type=float, default=80.0)
    p.add_argument("--max-oof-ndcg-diff-u", type=float, default=80.0)
    p.add_argument("--max-psi", type=float, default=0.005)
    p.add_argument("--max-bucket-psi", type=float, default=0.010)
    p.add_argument("--min-std-sd-f", type=float, default=0.15)
    p.add_argument("--max-std-sd-f", type=float, default=0.40)
    args = p.parse_args()

    spec = _load_spec(args.spec)
    man = build_p05_super_teacher(
        spec,
        cache_dir=args.cache_dir,
        raw_dir=args.raw_dir,
        rand_feeds_path=args.rand_feeds,
        out_path=args.out,
        dtype=args.dtype,
        chunk_feeds=args.chunk_feeds,
        max_cal_feeds=args.max_cal_feeds,
        teacher_g35_path=args.teacher_g35,
        d12s4_val_g_path=args.d12s4_val_g,
        teacher_g35_val_g_path=args.teacher_g35_val_g,
        work_dir=args.work_dir,
        strict_parity=args.strict_parity,
        max_val_g_diff_u=args.max_val_g_diff_u,
        max_oof_ndcg_diff_u=args.max_oof_ndcg_diff_u,
        max_psi=args.max_psi,
        max_bucket_psi=args.max_bucket_psi,
        min_std_sd_f=args.min_std_sd_f,
        max_std_sd_f=args.max_std_sd_f,
    )
    ba = man["blended_oof_rf1_audit"]
    print(f"\n=== OOF P-05 SUPER-TEACHER BUILT ({man['elapsed_sec']}s, strict_parity={man['strict_parity']}) ===")
    print(f"  out: {man['out_path']} ({man['dtype']}, n_rows={man['n_rows']:,}, nan={man['nan_rows']}, inf={man['inf_rows']}, sha256={man['sha256'][:16]})")
    for ar in man["architectures"]:
        f_str = ", ".join(
            f"{fr['oof_fold']}:invT={fr['invT']:.4f}/sd_f={fr['cal_std_sd_f']:.4f}/ndcg={fr['oof_rf1_ndcg']:.5f}"
            + (f"/valG={fr['val_G_clean']:.5f}" if "val_G_clean" in fr else "")
            for fr in ar["folds"]
        )
        vg_diff = f", |valG_f0-f1|={ar['val_G_fold_diff_u']:.1f}u" if "val_G_fold_diff_u" in ar else ""
        print(f"  arch {ar['name']:12s} (w={ar['weight']:.3f}, f01_PSI={ar['fold0_to_fold1_psi']:.5f}{vg_diff}): {f_str}")
    print(
        f"  BLENDED OOF rf==1: mean={ba['all'].get('mean', 0):.5f} std={ba['all'].get('std', 0):.4f} "
        f"p1/p99=[{ba['all'].get('p1', 0):.3f}, {ba['all'].get('p99', 0):.3f}] | "
        f"mean(sd_f)={ba['all'].get('mean_sd_f', 0):.4f} std(sd_f)={ba['std_sd_f_target_022_026']:.4f} "
        f"({'OK' if ba['std_sd_f_healthy'] else 'WARN'}) | fold0->fold1 PSI={ba['fold0_to_fold1_psi']:.6f}"
    )
    for bname, bd in ba.get("by_day_bucket", {}).items():
        print(
            f"    bucket {bname:5s}: n_feeds={bd['n_feeds_sd']:5d} mean={bd['mean']:+.5f} std={bd['std']:.4f} "
            f"mean(sd_f)={bd['mean_sd_f']:.4f} std(sd_f)={bd['std_sd_f']:.4f} f01_PSI={bd['fold0_to_fold1_psi']:.6f}"
        )
    if man["train_oof_vs_teacher_g35"]:
        cg = man["train_oof_vs_teacher_g35"]
        print(f"  OOF vs teacher_g35 (train rf==1, n={cg['n_rows']:,}): pearson={cg['pearson']:.5f}, spearman={cg['spearman']:.5f}")
    if man["val_audit"].get("available"):
        vr = man["val_audit"]
        r_str = " | ".join(
            f"{r}={v['ndcg_clean']:.6f}({v['d0']:.5f}/{v['d2']:.5f})" for r, v in vr["regimes"].items()
        )
        print(f"  VAL ENSEMBLE: {r_str}")
        if "vs_D12_S4_G" in vr:
            print(f"  VAL vs D12_S4 (G): pearson={vr['vs_D12_S4_G']['pearson']:.5f}, spearman={vr['vs_D12_S4_G']['spearman']:.5f}")
        print(f"  GATES: {vr['gates']}")


if __name__ == "__main__":
    main()
