"""relative-shift invariant and stochastic horizon-masking invariantMoonshot Scorecard evaluator against D15_S1 (and optional baseline overrides).

Computes and verifies:
  1. Multi-regime metrics on ``G``, ``PrealOLD``, ``P``, and strict zero-sym-leak ``PrealGAP_CLEAN``.
  2. Per-day ``d0`` / ``d2`` paired deltas (``u = delta * 1e5``, SE) vs ``D15_S1``.
  3. ``3/3`` calibration audit (``calNLL``, ``cal_invT``), ``pties == 0``, ``spike_warn``, and ``max_head_abs <= 12.0``.
  4. Targeted diagnostic slices: ``M < 50``, ``M >= 50``, ``M >= 150``, ``H == 0`` (``H_eq_0`` / ``clk_H_eq_0``),
     ``H >= 64``, ``PUB_MIR``, ``f5pHi``, ``m_cold`` (``clk_ALL_COLD``), and ``cat_not_in_hist``.
  5. ``rDf5n <= 0.015`` sensitivity check (relative-shift invariant).
  6. 3-way PSI checks (``val_G->test``, ``val_G->td0/td2/td3``, ``td0->td2/td3 <= 0.002``).
  7. Within-feed Spearman rank & Pearson correlation vs ``D15_S1``.
  8. Synchronized ``OfficialEnsembleAssembler`` marginal blend lift (`nested_auto`, `G`, `PrealOLD`,
     `P` across `d0` & `d2`) with strict **stochastic horizon-masking invariantveto** enforcement.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


DEFAULT_BASE_NAME: str = "D15_S1"
DEFAULT_D15_S1_DIR: Path = Path(os.environ.get("AVITO_BASELINES_DIR", "./work/submissions_d15"))
DEFAULT_D15_S1_STEM: str = "d15_s1_m3_tabm_hstu_r3_d30_h0"


def resolve_d15_s1_paths(
    d15_dir: Optional[Union[str, Path]] = None,
    *,
    require_exists: bool = True,
) -> Dict[str, Path]:
    """Locate read-only ``D15_S1`` (0.4040239 LB) validation and test ``.npy`` artifacts."""
    env_dir = os.environ.get("D15_S1_DIR", "").strip()
    root = Path(d15_dir) if d15_dir is not None else (Path(env_dir) if env_dir else DEFAULT_D15_S1_DIR)
    paths: Dict[str, Path] = {
        "G": root / f"{DEFAULT_D15_S1_STEM}_val_G.npy",
        "PrealOLD": root / f"{DEFAULT_D15_S1_STEM}_val_PrealOLD.npy",
        "P": root / f"{DEFAULT_D15_S1_STEM}_val_P.npy",
        "test": root / f"{DEFAULT_D15_S1_STEM}_test.npy",
    }
    if require_exists:
        missing = [str(p) for p in paths.values() if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"D15_S1 artifact(s) missing under {root}: {missing}")
    return paths


def _ensure_paths() -> None:
    import sys

    seq_tab_root = Path(__file__).resolve().parents[1]
    seq_tab_parent = seq_tab_root.parent
    candidates = [
        Path(os.environ["RANKER_CORE_ROOT"]) if os.environ.get("RANKER_CORE_ROOT", "").strip() else None,
        seq_tab_parent / "ranker_core",
        seq_tab_parent / "avito" / "ranker_core",
        Path("/workspace/avito/ranker_core"),
        Path("/workspace/avito"),
    ]
    avito_repo: Optional[Path] = None
    for c in candidates:
        if c is not None and (c / "ranker_core" / "__init__.py").is_file():
            avito_repo = c
            break
    if avito_repo is None:
        raise ImportError("Unable to resolve ranker_core root for moonshot_scorecard")

    existing = sys.modules.get("ranker_core")
    if existing is not None and getattr(existing, "__file__", None) is None:
        del sys.modules["ranker_core"]

    for p in (str(seq_tab_parent), str(seq_tab_root), str(avito_repo)):
        if p in sys.path:
            sys.path.remove(p)
    sys.path.insert(0, str(seq_tab_parent))
    sys.path.insert(0, str(seq_tab_root))
    sys.path.insert(0, str(avito_repo))


_ensure_paths()

from ranker_core.core.config import ExperimentConfig  # noqa: E402
from ranker_core.core.metrics import (  # noqa: E402
    FeedMetricContext,
    ndcg_per_feed,
    paired_delta_stats,
    psi_ks_1d,
    summarize_predictions,
)
from ranker_core.core.types import ContractViolationError  # noqa: E402
from ranker_core.evaluation.ensemble import (  # noqa: E402
    EnsembleRecipe,
    OfficialEnsembleAssembler,
    StreamSpec,
)
from ranker_core.evaluation.multi_regime import (  # noqa: E402
    MultiRegimeEvaluator,
    build_preal_gap_view,
)
from ranker_core.evaluation.signed_gate import (  # noqa: E402
    SignedPromotionGate,
    _resolve_day_masks,
)


def _atomic_write_json(path: Union[str, Path], payload: Mapping[str, Any]) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}_", suffix=".json", dir=str(dst.parent))
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8", newline="\n") as fp:
            json.dump(payload, fp, indent=2, sort_keys=True, default=str)
            fp.write("\n")
        os.replace(tmp_name, dst)
    except BaseException:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return dst


def _atomic_save_npy(path: Union[str, Path], arr: np.ndarray) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}_", suffix=".npy", dir=str(dst.parent))
    os.close(fd)
    try:
        with open(tmp_name, "wb") as fp:
            np.save(fp, np.asarray(arr, dtype=np.float32))
        os.replace(tmp_name, dst)
    except BaseException:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise
    return dst


def _paired_u(
    cand_nd: np.ndarray,
    base_nd: np.ndarray,
    mask: np.ndarray,
) -> Dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"n_feeds": 0, "cand_ndcg": None, "base_ndcg": None, "delta_u": None, "se_u": None}
    st = paired_delta_stats(cand_nd[mask], base_nd[mask])
    return {
        "n_feeds": n,
        "cand_ndcg": float(cand_nd[mask].mean()),
        "base_ndcg": float(base_nd[mask].mean()),
        "delta_u": float(st["u"]),
        "se_u": float(st["se"]),
    }


def _average_ranks_1d(vals: np.ndarray) -> np.ndarray:
    """Fast tie-aware average ranks in 1D without external SciPy dependency."""
    n = vals.size
    order = np.argsort(vals, kind="mergesort")
    sorted_v = vals[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def compute_prediction_correlation(
    sc_cand: np.ndarray,
    sc_base: np.ndarray,
    c_off: np.ndarray,
    clean_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute within-feed centered Pearson and per-feed average Spearman correlation vs baseline."""
    cand = np.asarray(sc_cand, dtype=np.float64)
    base = np.asarray(sc_base, dtype=np.float64)
    if cand.shape != base.shape:
        raise ContractViolationError(f"Correlation shape mismatch: {cand.shape} != {base.shape}")
    n_feeds = int(len(c_off) - 1)
    mask = np.asarray(clean_mask, dtype=bool) if clean_mask is not None else np.ones(n_feeds, dtype=bool)

    sp_list: List[float] = []
    sum_xy = 0.0
    sum_x2 = 0.0
    sum_y2 = 0.0
    n_used = 0

    for f in np.flatnonzero(mask):
        s, e = int(c_off[f]), int(c_off[f + 1])
        if e - s < 2:
            continue
        xc = cand[s:e]
        yc = base[s:e]
        if not (np.isfinite(xc).all() and np.isfinite(yc).all()):
            continue
        xc0 = xc - xc.mean()
        yc0 = yc - yc.mean()
        nx = float(np.sum(xc0 * xc0))
        ny = float(np.sum(yc0 * yc0))
        if nx <= 1e-24 or ny <= 1e-24:
            continue
        sum_xy += float(np.sum(xc0 * yc0))
        sum_x2 += nx
        sum_y2 += ny
        n_used += 1

        rx = _average_ranks_1d(xc)
        ry = _average_ranks_1d(yc)
        rx0 = rx - rx.mean()
        ry0 = ry - ry.mean()
        den = float(np.sqrt(np.sum(rx0 * rx0) * np.sum(ry0 * ry0)))
        if den > 1e-18:
            sp_list.append(float(np.sum(rx0 * ry0) / den))

    pearson = float(sum_xy / np.sqrt(sum_x2 * sum_y2)) if (sum_x2 > 0.0 and sum_y2 > 0.0) else 0.0
    spearman = float(np.mean(sp_list)) if sp_list else 0.0
    return {
        "n_feeds": n_used,
        "within_feed_pearson": pearson,
        "mean_feed_spearman": spearman,
    }


def compute_rdf5n(
    scores: np.ndarray,
    df5n: np.ndarray,
    c_off: np.ndarray,
    clean_mask: Optional[np.ndarray] = None,
    *,
    max_abs_threshold: float = 0.015,
) -> Dict[str, Any]:
    """Compute within-feed standardized Pearson sensitivity ``rDf5n`` (relative-shift invariant: ``<= 0.015``)."""
    sc = np.asarray(scores, dtype=np.float64)
    fv = np.asarray(df5n, dtype=np.float64)
    if sc.shape != fv.shape:
        raise ContractViolationError(f"compute_rdf5n shape mismatch: scores {sc.shape} != df5n {fv.shape}")
    n_feeds = int(len(c_off) - 1)
    mask = np.asarray(clean_mask, dtype=bool) if clean_mask is not None else np.ones(n_feeds, dtype=bool)

    sum_xy = 0.0
    sum_x2 = 0.0
    sum_y2 = 0.0
    n_feeds_used = 0
    n_rows_used = 0

    for f in np.flatnonzero(mask):
        s, e = int(c_off[f]), int(c_off[f + 1])
        if e - s < 2:
            continue
        xs = sc[s:e]
        ys = fv[s:e]
        fin = np.isfinite(xs) & np.isfinite(ys)
        if int(fin.sum()) < 2:
            continue
        xs = xs[fin]
        ys = ys[fin]
        x0 = xs - xs.mean()
        y0 = ys - ys.mean()
        x2 = float(np.sum(x0 * x0))
        y2 = float(np.sum(y0 * y0))
        if x2 <= 1e-24 or y2 <= 1e-24:
            continue
        # Unit-variance normalize within feed so feeds contribute equitably.
        xz = x0 / np.sqrt(x2 / float(xs.size))
        yz = y0 / np.sqrt(y2 / float(ys.size))
        sum_xy += float(np.sum(xz * yz))
        sum_x2 += float(np.sum(xz * xz))
        sum_y2 += float(np.sum(yz * yz))
        n_feeds_used += 1
        n_rows_used += int(xs.size)

    corr = float(sum_xy / np.sqrt(sum_x2 * sum_y2)) if (sum_x2 > 0.0 and sum_y2 > 0.0) else 0.0
    abs_corr = abs(corr)
    return {
        "rDf5n": abs_corr,
        "signed_rDf5n": corr,
        "threshold": float(max_abs_threshold),
        "passed": bool(abs_corr <= float(max_abs_threshold)),
        "n_feeds": n_feeds_used,
        "n_rows": n_rows_used,
    }


def evaluate_failure_slices(
    val_ctx: FeedMetricContext,
    cand_scores: np.ndarray,
    base_scores: np.ndarray,
    *,
    cb_ok_rows: Optional[np.ndarray] = None,
    c_ok_rows: Optional[np.ndarray] = None,
    f5p_rows: Optional[np.ndarray] = None,
    f5_rows: Optional[np.ndarray] = None,
    c_cat_rows: Optional[np.ndarray] = None,
    h_cat_rows: Optional[np.ndarray] = None,
    h_off: Optional[np.ndarray] = None,
    c_cat: Optional[np.ndarray] = None,
    h_cat: Optional[np.ndarray] = None,
    pub_mir_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute relative-shift invariant slices (`M<50`, `M>=50`, `M150+`, `H_eq_0`/`clk_H_eq_0`, `H>=64`, `PUB_MIR`, `f5pHi`, `clk_ALL_COLD` [m_cold], `cat_not_in_hist`)."""
    clean = (
        np.asarray(val_ctx.clean_mask, dtype=bool)
        if val_ctx.clean_mask is not None
        else np.ones(val_ctx.n_feeds, dtype=bool)
    )
    cand_nd = ndcg_per_feed(val_ctx.y, cand_scores, val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
    base_nd = ndcg_per_feed(val_ctx.y, base_scores, val_ctx.c_off, mode="pessimistic", ctx=val_ctx)

    m_arr = np.asarray(val_ctx.M, dtype=np.int64) if val_ctx.M is not None else np.diff(val_ctx.c_off)
    h_arr = np.asarray(val_ctx.H, dtype=np.int64) if val_ctx.H is not None else None

    slices: Dict[str, Any] = {
        "ALL_CLEAN": _paired_u(cand_nd, base_nd, clean),
        "M_lt_50": _paired_u(cand_nd, base_nd, clean & (m_arr < 50)),
        "M_ge_50": _paired_u(cand_nd, base_nd, clean & (m_arr >= 50)),
        "M_150p": _paired_u(cand_nd, base_nd, clean & (m_arr >= 150)),
    }
    if h_arr is not None:
        slices["H_eq_0"] = _paired_u(cand_nd, base_nd, clean & (h_arr == 0))
        slices["H_ge_64"] = _paired_u(cand_nd, base_nd, clean & (h_arr >= 64))

    # PUB_MIR: explicit mask or chronological earliest 30% / min day of clean feeds.
    if pub_mir_mask is not None:
        m_pub = clean & np.asarray(pub_mir_mask, dtype=bool)
    elif val_ctx.day is not None and np.unique(val_ctx.day[clean]).size >= 2:
        d_min = int(np.min(val_ctx.day[clean]))
        m_pub = clean & (np.asarray(val_ctx.day, dtype=np.int64) == d_min)
    elif val_ctx.ts is not None:
        cl_idx = np.flatnonzero(clean)
        ord_cl = cl_idx[np.argsort(np.asarray(val_ctx.ts)[cl_idx], kind="mergesort")]
        n_pub = max(1, int(round(0.30 * cl_idx.size)))
        m_pub = np.zeros(val_ctx.n_feeds, dtype=bool)
        m_pub[ord_cl[:n_pub]] = True
    else:
        m_pub = np.zeros(val_ctx.n_feeds, dtype=bool)
    slices["PUB_MIR"] = _paired_u(cand_nd, base_nd, m_pub)

    # f5pHi: per-feed finite past-price coverage (`feed_f5p_cov > 0.20`, strict contract).
    eff_f5p = f5p_rows if f5p_rows is not None else f5_rows
    if eff_f5p is not None:
        f5_arr = np.asarray(eff_f5p, dtype=np.float64)
        f5_cov = np.zeros(val_ctx.n_feeds, dtype=np.float64)
        for f in np.flatnonzero(clean):
            seg = f5_arr[int(val_ctx.c_off[f]) : int(val_ctx.c_off[f + 1])]
            if seg.size > 0:
                f5_cov[f] = float(np.mean(np.isfinite(seg)))
        if float(f5_cov[clean].min()) < 1.0 or f5p_rows is not None:
            slices["f5pHi"] = _paired_u(cand_nd, base_nd, clean & (f5_cov > 0.20))
        else:
            f5_mean = np.array(
                [float(f5_arr[int(val_ctx.c_off[f]) : int(val_ctx.c_off[f + 1])].mean()) if clean[f] else np.nan for f in range(val_ctx.n_feeds)],
                dtype=np.float64,
            )
            q75 = float(np.quantile(f5_mean[clean], 0.75))
            slices["f5pHi"] = _paired_u(cand_nd, base_nd, clean & (f5_mean >= q75))

    # clk_ALL_COLD & cat_not_in_hist]).
    eff_cb_ok = cb_ok_rows if cb_ok_rows is not None else c_ok_rows
    eff_c_cat = c_cat_rows if c_cat_rows is not None else c_cat
    eff_h_cat = h_cat_rows if h_cat_rows is not None else h_cat
    has_click = np.zeros(val_ctx.n_feeds, dtype=bool)
    clicked_all_cold = np.zeros(val_ctx.n_feeds, dtype=bool)
    y_arr = np.asarray(val_ctx.y, dtype=np.float32)
    cb_ok_arr = np.asarray(eff_cb_ok, dtype=bool) if eff_cb_ok is not None else None

    cat_check = (eff_c_cat is not None) and (eff_h_cat is not None) and (h_arr is not None)
    if cat_check:
        c_cat_arr = np.asarray(eff_c_cat)
        h_cat_arr = np.asarray(eff_h_cat)
        if h_off is not None:
            h_off_arr = np.asarray(h_off, dtype=np.int64)
            if h_off_arr.size < val_ctx.n_feeds + 1:
                raise ContractViolationError(
                    f"h_off length {h_off_arr.size} < n_feeds + 1 ({val_ctx.n_feeds + 1})"
                )
        else:
            h_off_arr = np.zeros(val_ctx.n_feeds + 1, dtype=np.int64)
            np.cumsum(np.maximum(h_arr, 0), out=h_off_arr[1:])
        cat_not_in_hist = np.zeros(val_ctx.n_feeds, dtype=bool)

    for f in np.flatnonzero(clean):
        s, e = int(val_ctx.c_off[f]), int(val_ctx.c_off[f + 1])
        pos_m = y_arr[s:e] > 0.5
        has_click[f] = bool(np.any(pos_m))
        if not has_click[f]:
            continue
        if cb_ok_arr is not None:
            clicked_all_cold[f] = bool(not np.any(cb_ok_arr[s:e][pos_m]))
        if cat_check and int(h_arr[f]) > 0:
            hs = int(h_off_arr[f])
            h_win = min(int(h_arr[f]), 256, max(0, int(h_off_arr[f + 1]) - hs))
            h_seg = h_cat_arr[hs : min(hs + h_win, h_cat_arr.size)]
            c_clicked = c_cat_arr[s:e][pos_m]
            cat_not_in_hist[f] = bool(not np.any(np.isin(c_clicked, h_seg)))

    if cb_ok_arr is not None:
        cold_mask = clean & has_click & clicked_all_cold
    elif h_arr is not None:
        cold_mask = clean & has_click & (h_arr == 0)
    else:
        cold_mask = np.zeros(val_ctx.n_feeds, dtype=bool)
    slices["clk_ALL_COLD"] = _paired_u(cand_nd, base_nd, cold_mask)
    if h_arr is not None:
        slices["clk_H_eq_0"] = _paired_u(cand_nd, base_nd, clean & has_click & (h_arr == 0))
    if cat_check:
        slices["cat_not_in_hist"] = _paired_u(cand_nd, base_nd, cat_not_in_hist)

    return slices


def compute_three_way_psi(
    val_g_scores: np.ndarray,
    test_scores: Optional[np.ndarray],
    *,
    test_c_off: Optional[np.ndarray] = None,
    test_day: Optional[np.ndarray] = None,
    test_ts: Optional[np.ndarray] = None,
    psi_limit: float = 0.002,
) -> Dict[str, Any]:
    """Compute PSI (`val_G -> test`, `val_G -> td0/td2/td3`, `td0 -> td2/td3`) using ``psi_ks_1d``."""
    out: Dict[str, Any] = {
        "psi_limit": float(psi_limit),
        "available": False,
        "pairs": {},
        "max_psi": 0.0,
        "passed": True,
    }
    if test_scores is None:
        return out

    vg = np.asarray(val_g_scores, dtype=np.float32)
    ts_all = np.asarray(test_scores, dtype=np.float32)
    pairs: Dict[str, Dict[str, float]] = {}

    pairs["val_G->test"] = psi_ks_1d(vg, ts_all)

    # Resolve row-level test slices td0, td2, td3 if feed-level day/ts and test_c_off provided.
    if test_c_off is not None and (test_day is not None or test_ts is not None):
        n_te_feeds = int(len(test_c_off) - 1)
        row_bucket = np.full(ts_all.size, -1, dtype=np.int64)
        if test_day is not None:
            td = np.asarray(test_day, dtype=np.int64).ravel()
            for f in range(min(n_te_feeds, td.size)):
                row_bucket[int(test_c_off[f]) : int(test_c_off[f + 1])] = int(td[f])
            buckets = {
                "td0": row_bucket <= 1,  # d0..d1 (PUB slice or td0)
                "td2": row_bucket == 2,
                "td3": row_bucket >= 3,
            }
            if int((row_bucket == 0).sum()) > 0 and int((row_bucket == 1).sum()) > 0:
                buckets["td0"] = row_bucket == 0
        else:
            tts = np.asarray(test_ts, dtype=np.int64).ravel()
            ord_f = np.argsort(tts, kind="mergesort")
            cuts = np.array_split(ord_f, 4)  # 4 chronological quartiles -> td0=q0, td2=q2, td3=q3 (strict contract)
            buckets = {}
            for b_name, f_slice in (("td0", cuts[0]), ("td2", cuts[2]), ("td3", cuts[3])):
                m_b = np.zeros(ts_all.size, dtype=bool)
                for f in f_slice:
                    m_b[int(test_c_off[f]) : int(test_c_off[f + 1])] = True
                buckets[b_name] = m_b

        for bname, rmask in buckets.items():
            if int(rmask.sum()) > 10:
                pairs[f"val_G->{bname}"] = psi_ks_1d(vg, ts_all[rmask])

        if int(buckets.get("td0", np.zeros(1, dtype=bool)).sum()) > 10:
            s_td0 = ts_all[buckets["td0"]]
            for nxt in ("td2", "td3"):
                if nxt in buckets and int(buckets[nxt].sum()) > 10:
                    pairs[f"td0->{nxt}"] = psi_ks_1d(s_td0, ts_all[buckets[nxt]])

    max_psi = max((float(v["psi"]) for v in pairs.values()), default=0.0)
    out["available"] = True
    out["pairs"] = pairs
    out["max_psi"] = max_psi
    out["passed"] = bool(max_psi <= float(psi_limit))
    return out


def evaluate_preal_gap_clean(
    config: ExperimentConfig,
    model: Any,
    *,
    base_causal_root: str,
    inval_root: str,
    gap14_root: str,
    val_sym_root: Optional[str] = None,
    out_dir: Optional[Union[str, Path]] = None,
    device: str = "cuda",
) -> Dict[str, Any]:
    """Evaluate a pre-loaded model on strict zero-sym-leak ``PrealGAP_CLEAN``."""
    gap_view = build_preal_gap_view(
        base_causal_root,
        inval_root,
        gap14_root,
        val_sym_root=val_sym_root,
        allow_val_sym_leak=False,
        zero_sym_blocks=True,
    )
    evaluator = MultiRegimeEvaluator(
        config,
        model=model,
        out_dir=out_dir,
        regime_roots={"PrealGAP": gap_view},
        device=device,
        allow_val_sym_leak=False,
        zero_sym_blocks=True,
    )
    return evaluator.evaluate(regimes=("PrealGAP",), save_outputs=(out_dir is not None))


def _evaluate_marginal_blend(
    val_ctx: FeedMetricContext,
    cand_paths: Mapping[str, Union[str, Path]],
    base_paths: Mapping[str, Union[str, Path]],
    *,
    weights_grid: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.30),
    regimes: Sequence[str] = ("G", "PrealOLD", "P"),
    test_c_off: Optional[np.ndarray] = None,
    test_H: Optional[np.ndarray] = None,
    test_day: Optional[np.ndarray] = None,
    test_ts: Optional[np.ndarray] = None,
    work_dir: Union[str, Path] = "",
    base_name: str = DEFAULT_BASE_NAME,
) -> Dict[str, Any]:
    """Evaluate marginal blend lift of candidate over baseline using OfficialEnsembleAssembler."""
    require_test = "test" in cand_paths and "test" in base_paths
    reg_tup = tuple(r for r in regimes if r != "test")
    base_stream_tag = "".join(c if c.isalnum() or c == "_" else "_" for c in base_name.lower()) or "base"

    def _run_recipe(w_cand: float, name: str) -> Dict[str, Any]:
        streams: List[StreamSpec] = [
            StreamSpec(name=f"base_{base_stream_tag}", weight=float(1.0 - w_cand), paths=dict(base_paths), calibrate=True)
        ]
        if w_cand > 0.0:
            streams.append(
                StreamSpec(name="moonshot_cand", weight=float(w_cand), paths=dict(cand_paths), calibrate=True)
            )
        recipe = EnsembleRecipe(
            name=name,
            streams=tuple(streams),
            regimes=reg_tup,
            calibration_regime="G",
            work_dir=str(work_dir),
            require_test=require_test,
        )
        return OfficialEnsembleAssembler(recipe, work_dir=str(work_dir) or None).assemble(
            val_ctx,
            test_c_off=test_c_off,
            test_H=test_H,
            test_day=test_day,
            test_ts=test_ts,
        )

    base_res = _run_recipe(0.0, "blend_base_only")
    base_scores = base_res["scores"]
    base_nested = base_res["nested_auto"]
    day_masks = _resolve_day_masks(val_ctx)
    clean_mask = (
        np.asarray(val_ctx.clean_mask, dtype=bool)
        if val_ctx.clean_mask is not None
        else np.ones(val_ctx.n_feeds, dtype=bool)
    )

    sweep: List[Dict[str, Any]] = []
    best_entry: Optional[Dict[str, Any]] = None
    best_nested_g = -1e18

    base_nd_by_reg = {
        r: ndcg_per_feed(val_ctx.y, base_scores[r], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
        for r in reg_tup
        if r != "test"
    }

    for w in weights_grid:
        res = _run_recipe(float(w), f"blend_w{int(round(w * 100)):02d}")
        sc = res["scores"]
        nested = res["nested_auto"]

        per_reg_deltas: Dict[str, Any] = {}
        for r in reg_tup:
            if r == "test":
                continue
            cand_nd = ndcg_per_feed(val_ctx.y, sc[r], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
            d_all = _paired_u(cand_nd, base_nd_by_reg[r], clean_mask)
            d_entry: Dict[str, Any] = {"all": d_all}
            if "d0" in day_masks:
                d_entry["d0"] = _paired_u(cand_nd, base_nd_by_reg[r], day_masks["d0"])
            if "d2" in day_masks:
                d_entry["d2"] = _paired_u(cand_nd, base_nd_by_reg[r], day_masks["d2"])
            per_reg_deltas[r] = d_entry

        nested_g_lift_u = None
        nested_g_d0_lift_u = None
        nested_g_d2_lift_u = None
        if nested.get("available") and base_nested.get("available") and "G" in nested.get("regimes", {}):
            ng_c = nested["regimes"]["G"]
            ng_b = base_nested["regimes"]["G"]
            # Metrics unit 1u = 1e-5 (* 1e5), matching paired_delta_stats & SPEC §3.1 (strict contract / stability invariant).
            nested_g_lift_u = float((ng_c["ndcg_pess"] - ng_b["ndcg_pess"]) * 1e5)
            nested_g_d0_lift_u = float((ng_c["d0_ndcg_pess"] - ng_b["d0_ndcg_pess"]) * 1e5)
            nested_g_d2_lift_u = float((ng_c["d2_ndcg_pess"] - ng_b["d2_ndcg_pess"]) * 1e5)

        entry = {
            "weight_cand": float(w),
            "nested_auto_available": bool(nested.get("available", False)),
            "nested_G_lift_u": nested_g_lift_u,
            "nested_G_d0_lift_u": nested_g_d0_lift_u,
            "nested_G_d2_lift_u": nested_g_d2_lift_u,
            "regimes_full_fit": per_reg_deltas,
            "psi_val_to_test": res.get("manifest", {}).get("psi_val_to_test"),
            "val_metrics_full_fit": res.get("manifest", {}).get("val_metrics_full_fit"),
        }
        sweep.append(entry)

        score_key = (
            nested["regimes"]["G"]["ndcg_pess"]
            if (nested.get("available") and "G" in nested.get("regimes", {}))
            else res["manifest"]["val_metrics_full_fit"]["G"]["ndcg_pess"]
        )
        if score_key > best_nested_g:
            best_nested_g = score_key
            best_entry = entry

    return {
        "base_nested_auto": base_nested,
        "base_val_metrics": base_res["manifest"]["val_metrics_full_fit"],
        "sweep": sweep,
        "best_blend": best_entry,
    }


def evaluate_moonshot_scorecard(
    cand_scores_by_regime: Mapping[str, Union[np.ndarray, str, Path]],
    base_scores_by_regime: Optional[Mapping[str, Union[np.ndarray, str, Path]]],
    val_ctx: FeedMetricContext,
    *,
    cand_name: str = "moonshot_cand",
    base_name: str = DEFAULT_BASE_NAME,
    d14_scores_by_regime: Optional[Mapping[str, Union[np.ndarray, str, Path]]] = None,
    cb_ok_rows: Optional[np.ndarray] = None,
    c_ok_rows: Optional[np.ndarray] = None,
    f5p_rows: Optional[np.ndarray] = None,
    f5_rows: Optional[np.ndarray] = None,
    c_cat_rows: Optional[np.ndarray] = None,
    h_cat_rows: Optional[np.ndarray] = None,
    h_off: Optional[np.ndarray] = None,
    c_cat: Optional[np.ndarray] = None,
    h_cat: Optional[np.ndarray] = None,
    df5n_rows: Optional[np.ndarray] = None,
    test_df5n_rows: Optional[np.ndarray] = None,
    pub_mir_mask: Optional[np.ndarray] = None,
    test_c_off: Optional[np.ndarray] = None,
    test_H: Optional[np.ndarray] = None,
    test_day: Optional[np.ndarray] = None,
    test_ts: Optional[np.ndarray] = None,
    max_head_abs: Optional[float] = None,
    blend_weights: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.30),
    out_json_path: Optional[Union[str, Path]] = None,
    scratch_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Run complete relative-shift invariant + stochastic horizon-masking invariantscorecard comparing ``cand`` vs ``base_name`` (default ``D15_S1``)."""
    resolved_base_map: Mapping[str, Union[np.ndarray, str, Path]]
    if base_scores_by_regime is None:
        if base_name != DEFAULT_BASE_NAME:
            raise ValueError(
                f"base_scores_by_regime=None is only supported when base_name={DEFAULT_BASE_NAME!r} (got {base_name!r})"
            )
        resolved_base_map = resolve_d15_s1_paths(require_exists=True)
    else:
        resolved_base_map = base_scores_by_regime

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        work = Path(scratch_dir) if scratch_dir is not None else Path(tmp_dir)
        work.mkdir(parents=True, exist_ok=True)

        def _load_and_persist(
            src_map: Mapping[str, Union[np.ndarray, str, Path]],
            prefix: str,
        ) -> Tuple[Dict[str, np.ndarray], Dict[str, Path]]:
            arrs: Dict[str, np.ndarray] = {}
            paths: Dict[str, Path] = {}
            for reg, val in src_map.items():
                if isinstance(val, (str, Path)):
                    p = Path(val)
                    arr = np.load(p).astype(np.float32)
                    paths[reg] = p
                else:
                    arr = np.asarray(val, dtype=np.float32)
                    p = _atomic_save_npy(work / f"{prefix}_{reg}.npy", arr)
                    paths[reg] = p
                arrs[reg] = arr
            return arrs, paths

        cand_arrs, cand_paths = _load_and_persist(cand_scores_by_regime, cand_name)
        base_arrs, base_paths = _load_and_persist(resolved_base_map, base_name)
        d14_arrs: Optional[Dict[str, np.ndarray]] = None
        if d14_scores_by_regime is not None:
            d14_arrs, _ = _load_and_persist(d14_scores_by_regime, "D14_S4")

        val_regimes = [r for r in ("G", "PrealOLD", "P", "PrealGAP") if r in cand_arrs and r in base_arrs]
        if "G" not in val_regimes:
            raise ContractViolationError("Scorecard requires regime 'G' in both cand and base scores")

        day_masks = _resolve_day_masks(val_ctx)
        clean_mask = (
            np.asarray(val_ctx.clean_mask, dtype=bool)
            if val_ctx.clean_mask is not None
            else np.ones(val_ctx.n_feeds, dtype=bool)
        )

        # 1. Per-regime standalone summary, calNLL/invT 3/3, pties, spike_warn, and d0/d2 deltas.
        regime_reports: Dict[str, Any] = {}
        cal_3_of_3 = True
        any_pties = 0
        any_spike = False

        for reg in val_regimes:
            c_arr = cand_arrs[reg]
            b_arr = base_arrs[reg]
            c_sum = summarize_predictions(c_arr, val_ctx, regime=reg)
            b_sum = summarize_predictions(b_arr, val_ctx, regime=reg)

            c_nd = ndcg_per_feed(val_ctx.y, c_arr, val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
            b_nd = ndcg_per_feed(val_ctx.y, b_arr, val_ctx.c_off, mode="pessimistic", ctx=val_ctx)

            d_vs_base: Dict[str, Any] = {
                "all": _paired_u(c_nd, b_nd, clean_mask),
            }
            if "d0" in day_masks:
                d_vs_base["d0"] = _paired_u(c_nd, b_nd, day_masks["d0"])
            if "d2" in day_masks:
                d_entry = _paired_u(c_nd, b_nd, day_masks["d2"])
                d_vs_base["d2"] = d_entry

            if reg in ("G", "PrealOLD", "P"):
                if not np.isfinite(c_sum["calNLL"]) or not np.isfinite(c_sum["invT"]):
                    cal_3_of_3 = False
            any_pties += int(c_sum["pties"])
            if bool(c_sum["spike_warn"]):
                any_spike = True

            reg_rec: Dict[str, Any] = {
                "cand": c_sum,
                "base": b_sum,
                "delta_vs_base": d_vs_base,
                "cal_nll_delta": float(c_sum["calNLL"] - b_sum["calNLL"]),
            }
            if d14_arrs is not None and reg in d14_arrs:
                d14_nd = ndcg_per_feed(val_ctx.y, d14_arrs[reg], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
                reg_rec["delta_vs_d14_s4"] = {
                    "all": _paired_u(c_nd, d14_nd, clean_mask),
                    **({"d0": _paired_u(c_nd, d14_nd, day_masks["d0"])} if "d0" in day_masks else {}),
                    **({"d2": _paired_u(c_nd, d14_nd, day_masks["d2"])} if "d2" in day_masks else {}),
                }
            regime_reports[reg] = reg_rec

        cand_prealgap_clean: Optional[Dict[str, Any]] = regime_reports.get("PrealGAP")
        if cand_prealgap_clean is None and "PrealGAP" in cand_arrs:
            gap_arr = cand_arrs["PrealGAP"]
            gap_sum = summarize_predictions(gap_arr, val_ctx, regime="PrealGAP")
            any_pties += int(gap_sum["pties"])
            if bool(gap_sum["spike_warn"]):
                any_spike = True
            gap_rec: Dict[str, Any] = {"cand": gap_sum}
            if "P" in base_arrs:
                gap_nd = ndcg_per_feed(val_ctx.y, gap_arr, val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
                p_base_nd = ndcg_per_feed(val_ctx.y, base_arrs["P"], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
                gap_rec["delta_vs_base_P_proxy"] = {
                    "all": _paired_u(gap_nd, p_base_nd, clean_mask),
                    **({"d0": _paired_u(gap_nd, p_base_nd, day_masks["d0"])} if "d0" in day_masks else {}),
                    **({"d2": _paired_u(gap_nd, p_base_nd, day_masks["d2"])} if "d2" in day_masks else {}),
                }
            cand_prealgap_clean = gap_rec

        # Check test ties / spikes separately if test array provided.
        test_tie_info: Dict[str, Any] = {"available": False}
        if "test" in cand_arrs and test_c_off is not None:
            t_arr = cand_arrs["test"]
            t_ties = 0
            for f in range(len(test_c_off) - 1):
                seg = t_arr[int(test_c_off[f]) : int(test_c_off[f + 1])]
                if seg.size > 1 and np.unique(seg).size < seg.size:
                    t_ties += 1
            any_pties += t_ties
            t_max_abs = float(np.max(np.abs(t_arr))) if t_arr.size > 0 else 0.0
            test_tie_info = {
                "available": True,
                "pties": t_ties,
                "max_abs": t_max_abs,
                "n_rows": int(t_arr.size),
            }

        # 2. SignedPromotionGate standalone check on core 3 regimes (if present).
        core_regs = [r for r in ("G", "PrealOLD", "P") if r in cand_arrs and r in base_arrs]
        gate_verdict: Optional[Dict[str, Any]] = None
        if "G" in core_regs:
            verdict = SignedPromotionGate().evaluate(
                val_ctx,
                {r: base_arrs[r] for r in core_regs},
                {r: cand_arrs[r] for r in core_regs},
                private_regimes=tuple(r for r in ("PrealOLD", "P") if r in core_regs),
            )
            gate_verdict = {
                "passed": bool(verdict.passed),
                "reasons": list(verdict.reasons),
            }

        # 3. Targeted slices on regime G (and P if available).
        slices_g = evaluate_failure_slices(
            val_ctx,
            cand_arrs["G"],
            base_arrs["G"],
            cb_ok_rows=cb_ok_rows,
            c_ok_rows=c_ok_rows,
            f5p_rows=f5p_rows,
            f5_rows=f5_rows,
            c_cat_rows=c_cat_rows,
            h_cat_rows=h_cat_rows,
            h_off=h_off,
            c_cat=c_cat,
            h_cat=h_cat,
            pub_mir_mask=pub_mir_mask,
        )

        # 4. relative-shift invariant one-sided upper-bound rDf5n check (<= 0.015 excess over baseline, ).
        # Never vetoes safer 0%-KD / LUPI models that achieve LOWER f5n reliance than baseline!
        rdf5n_report: Dict[str, Any] = {"available": False}
        if df5n_rows is not None:
            cand_g_r = compute_rdf5n(
                cand_arrs["G"], df5n_rows, val_ctx.c_off, clean_mask=clean_mask
            )
            base_g_r = compute_rdf5n(
                base_arrs["G"], df5n_rows, val_ctx.c_off, clean_mask=clean_mask
            )
            rel_base = compute_rdf5n(
                cand_arrs["G"] - base_arrs["G"], df5n_rows, val_ctx.c_off, clean_mask=clean_mask
            )
            r_vg_cand = float(cand_g_r["signed_rDf5n"])
            r_vg_base = float(base_g_r["signed_rDf5n"])
            rel_corr_gap = abs(r_vg_cand - r_vg_base)
            excess_val_g = max(0.0, r_vg_cand - r_vg_base)

            rdf5n_report = dict(cand_g_r)
            rdf5n_report["cand_abs_rDf5n"] = float(cand_g_r["rDf5n"])
            rdf5n_report["cand_signed_rDf5n"] = r_vg_cand
            rdf5n_report["base_abs_rDf5n"] = float(base_g_r["rDf5n"])
            rdf5n_report["base_signed_rDf5n"] = r_vg_base
            rdf5n_report["rel_to_base_rDf5n"] = float(rel_base["rDf5n"])
            rdf5n_report["rel_corr_gap"] = float(rel_corr_gap)
            rdf5n_report["excess_val_g"] = float(excess_val_g)
            rdf5n_report["rDf5n"] = float(excess_val_g)
            rdf5n_report["passed"] = bool(excess_val_g <= 0.015)
            rdf5n_report["available"] = True

            if "test" in cand_arrs and "test" in base_arrs and test_df5n_rows is not None and test_c_off is not None:
                n_te = len(test_c_off) - 1
                # Prefer canonical 30% earliest test_ts slice (train_s15_v4_clean.py:2151, test_day=None safe).
                if test_ts is not None:
                    tts_r = np.asarray(test_ts, dtype=np.int64).ravel()[:n_te]
                    pub_mask = tts_r <= np.quantile(tts_r, 0.30)
                elif test_day is not None:
                    pub_mask = np.asarray(test_day, dtype=np.int64).ravel()[:n_te] <= 1
                else:
                    pub_mask = np.ones(n_te, dtype=bool)
                cand_pub_r = compute_rdf5n(cand_arrs["test"], test_df5n_rows, test_c_off, clean_mask=pub_mask)
                base_pub_r = compute_rdf5n(base_arrs["test"], test_df5n_rows, test_c_off, clean_mask=pub_mask)
                r_pub_cand = float(cand_pub_r["signed_rDf5n"])
                r_pub_base = float(base_pub_r["signed_rDf5n"])
                excess_test_pub = max(0.0, r_pub_cand - r_pub_base)
                cand_pub_shift = r_pub_cand - r_vg_cand
                base_pub_shift = r_pub_base - r_vg_base
                rdf5n_report["test_pub_rDf5n"] = float(cand_pub_r["rDf5n"])
                rdf5n_report["test_pub_signed_rDf5n"] = r_pub_cand
                rdf5n_report["base_test_pub_rDf5n"] = float(base_pub_r["rDf5n"])
                rdf5n_report["base_test_pub_signed_rDf5n"] = r_pub_base
                rdf5n_report["excess_test_pub"] = float(excess_test_pub)
                rdf5n_report["rel_test_pub_shift"] = float(cand_pub_shift - base_pub_shift)
                rdf5n_report["rDf5n"] = float(max(excess_val_g, excess_test_pub))
                rdf5n_report["passed"] = bool(rdf5n_report["rDf5n"] <= 0.015)

        # 5. 3-way PSI across val_G, test, td0, td2, td3.
        psi_report = compute_three_way_psi(
            cand_arrs["G"],
            cand_arrs.get("test"),
            test_c_off=test_c_off,
            test_day=test_day,
            test_ts=test_ts,
        )

        # 6. Ensemble diversity (Spearman / Pearson vs baseline).
        diversity_g = compute_prediction_correlation(
            cand_arrs["G"], base_arrs["G"], val_ctx.c_off, clean_mask=clean_mask
        )
        diversity: Dict[str, Any] = {"G": diversity_g}
        if "test" in cand_arrs and "test" in base_arrs and test_c_off is not None:
            diversity["test"] = compute_prediction_correlation(
                cand_arrs["test"], base_arrs["test"], test_c_off
            )

        # 7. Marginal blend lift via OfficialEnsembleAssembler.
        blend_regimes = tuple(r for r in ("G", "PrealOLD", "P", "test") if r in cand_paths and r in base_paths)
        blend_report = _evaluate_marginal_blend(
            val_ctx,
            {r: cand_paths[r] for r in blend_regimes},
            {r: base_paths[r] for r in blend_regimes},
            weights_grid=blend_weights,
            regimes=blend_regimes,
            test_c_off=test_c_off,
            test_H=test_H,
            test_day=test_day,
            test_ts=test_ts,
            work_dir=work / "blend_tmp",
            base_name=base_name,
        )

        # 8. Strict relative-shift invariant / stochastic horizon-masking invariantVeto enforcement.
        veto_reasons: List[str] = []
        if any_pties > 0:
            veto_reasons.append(f"non-zero logit ties pties={any_pties} (> 0)")
        if any_spike:
            veto_reasons.append("spike_warn triggered (max_abs score spike)")
        if max_head_abs is not None and float(max_head_abs) > 12.0:
            veto_reasons.append(f"max_head_abs={float(max_head_abs):.4f} > 12.0")
        if not cal_3_of_3:
            veto_reasons.append("calNLL/invT incomplete across 3/3 regimes (G, PrealOLD, P)")
        if rdf5n_report.get("available") and not rdf5n_report.get("passed", True):
            veto_reasons.append(
                f"relative-shift invariant excess rDf5n={rdf5n_report['rDf5n']:.5f} > 0.015 "
                f"(cand={rdf5n_report['cand_signed_rDf5n']:+.5f}, base={rdf5n_report['base_signed_rDf5n']:+.5f})"
            )
        if psi_report.get("available") and not psi_report.get("passed", True):
            veto_reasons.append(f"PSI max={psi_report['max_psi']:.6f} > 0.002")

        best_b = blend_report.get("best_blend")
        if best_b is None:
            veto_reasons.append("stochastic horizon-masking invariantblend evaluation failed (no valid blend entry)")
        else:
            if best_b.get("nested_auto_available"):
                if (best_b.get("nested_G_lift_u") or 0.0) <= 0.0:
                    veto_reasons.append(f"stochastic horizon-masking invariantnested_auto G lift={best_b.get('nested_G_lift_u')} <= 0")
                if (best_b.get("nested_G_d0_lift_u") or 0.0) <= 0.0:
                    veto_reasons.append(f"stochastic horizon-masking invariantnested_auto G d0 lift={best_b.get('nested_G_d0_lift_u')} <= 0")
                if (best_b.get("nested_G_d2_lift_u") or 0.0) <= 0.0:
                    veto_reasons.append(f"stochastic horizon-masking invariantnested_auto G d2 lift={best_b.get('nested_G_d2_lift_u')} <= 0")
            else:
                g_all = best_b["regimes_full_fit"]["G"]["all"]["delta_u"]
                if g_all is None or g_all <= 0.0:
                    veto_reasons.append(f"stochastic horizon-masking invariantG marginal blend lift={g_all} <= 0")

            for priv_r in ("PrealOLD", "P"):
                if priv_r not in best_b["regimes_full_fit"]:
                    continue
                priv_d = best_b["regimes_full_fit"][priv_r]
                if priv_d["all"]["delta_u"] is not None and priv_d["all"]["delta_u"] <= 0.0:
                    veto_reasons.append(
                        f"stochastic horizon-masking invariant {priv_r} pooled marginal blend lift={priv_d['all']['delta_u']:.2f}u <= 0"
                    )
                for dk in ("d0", "d2"):
                    if dk in priv_d and priv_d[dk]["delta_u"] is not None and priv_d[dk]["delta_u"] < 0.0:
                        veto_reasons.append(
                            f"stochastic horizon-masking invariant {priv_r} {dk} marginal blend lift={priv_d[dk]['delta_u']:.2f}u < 0"
                        )

        report: Dict[str, Any] = {
            "cand_name": cand_name,
            "base_name": base_name,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "passed_law9": len(veto_reasons) == 0,
            "veto_reasons": veto_reasons,
            "regimes": regime_reports,
            "cand_PrealGAP_CLEAN": cand_prealgap_clean,
            "test_audit": test_tie_info,
            "cal_3_of_3": cal_3_of_3,
            "pties_total": any_pties,
            "spike_warn": any_spike,
            "max_head_abs": max_head_abs,
            "standalone_gate": gate_verdict,
            "slices_G": slices_g,
            "rDf5n": rdf5n_report,
            "psi_3way": psi_report,
            "diversity_vs_base": diversity,
            "marginal_blend": blend_report,
        }

        if out_json_path is not None:
            _atomic_write_json(out_json_path, report)

        return report


__all__ = [
    "DEFAULT_BASE_NAME",
    "DEFAULT_D15_S1_DIR",
    "DEFAULT_D15_S1_STEM",
    "compute_prediction_correlation",
    "compute_rdf5n",
    "compute_three_way_psi",
    "evaluate_failure_slices",
    "evaluate_moonshot_scorecard",
    "evaluate_preal_gap_clean",
    "resolve_d15_s1_paths",
]
