"""Full Wave-1 HSTU-Joint (s6002) & Cross-Paradigm Moonshot Blend Scorecard Evaluator.

Evaluates:
  1. Solo ``ms1_hstu512_l8_nokd_s6002`` (0% No-KD, Ep-4 pretrained d=512 L=8 HSTU-Joint)
  2. Cross-paradigm ``moonshot_w1_blend`` (calibrated ``tabm_w1_blend + s6002``)

Against BOTH read-only baselines (``D14_S5`` and ``P06_CLEAN_v3``, plus ``D13_S5`` corr ref)
in ``AVITO_BASELINES_DIR``, using local read-only caches (``AVITO_CACHE_DIR``).
Writes ONLY:
  - ``01_solution_code/seq_tab_models/artifacts\\wave1\\moonshot_w1_blend\\moonshot_w1_blend_{G,PrealOLD,PrealGAP,P,test}.npy``
  - ``01_solution_code/seq_tab_models/artifacts\\wave1\\WAVE1_HSTU_SCORECARD.json``
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

SEQ_TAB_ROOT = Path(__file__).resolve().parents[1]
SEQ_TAB_PARENT = SEQ_TAB_ROOT.parent
RANKER_CORE_REPO = SEQ_TAB_PARENT / "ranker_core"
for p in (str(RANKER_CORE_REPO), str(SEQ_TAB_ROOT), str(SEQ_TAB_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ranker_core.core.metrics import (
    FeedMetricContext,
    ndcg_per_feed,
    paired_delta_stats,
    summarize_predictions,
)
from ranker_core.data.split import SplitStore, compute_clean_val_mask
from ranker_core.evaluation.ensemble import (
    EnsembleRecipe,
    OfficialEnsembleAssembler,
    StreamSpec,
)
from eval.moonshot_scorecard import (
    _atomic_save_npy,
    _atomic_write_json,
    compute_prediction_correlation,
    compute_rdf5n,
    evaluate_moonshot_scorecard,
)


ARTIFACTS_DIR = SEQ_TAB_ROOT / "artifacts" / "wave1"
BACKUP_ROOT = Path(os.environ.get("AVITO_BASELINES_DIR", "./work/baselines"))
CACHE_DIR = Path(os.environ.get("AVITO_CACHE_DIR", "./cache"))
CAUSAL_DIR = Path(os.environ.get("AVITO_CAUSAL_DIR", "./cache_causal"))
BEH_DIR = Path(os.environ.get("AVITO_BEH_DIR", "./cache_beh64_v2"))


def _file_sha256_head16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            blk = fp.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()[:16]


def _arr_sha256_head16(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()[:16]


def _npy_integrity(
    path: Path,
    expected_len: int,
    c_off: np.ndarray,
    *,
    clean_mask: Optional[np.ndarray] = None,
    c_item: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    arr = np.load(path, mmap_mode="r")
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    n_feeds = int(len(c_off) - 1)
    pties_all = 0
    pties_clean = 0
    dup_item_tie_feeds = 0
    distinct_item_tie_feeds = 0
    max_tied_logit: Optional[float] = None

    if arr.size == expected_len and n_feeds > 0:
        cl = np.asarray(clean_mask, dtype=bool) if clean_mask is not None else np.ones(n_feeds, dtype=bool)
        for f in range(n_feeds):
            s, e = int(c_off[f]), int(c_off[f + 1])
            seg = np.asarray(arr[s:e])
            if seg.size > 1:
                uvals, counts = np.unique(seg, return_counts=True)
                if uvals.size < seg.size:
                    pties_all += 1
                    if cl[f]:
                        pties_clean += 1
                    tied_vals = uvals[counts > 1]
                    t_max = float(tied_vals.max())
                    if max_tied_logit is None or t_max > max_tied_logit:
                        max_tied_logit = t_max
                    if c_item is not None:
                        it_seg = np.asarray(c_item[s:e])
                        has_dup_it = False
                        has_dist_it = False
                        for tv in tied_vals:
                            tied_items = it_seg[seg == tv]
                            if np.unique(tied_items).size < tied_items.size:
                                has_dup_it = True
                            if np.unique(tied_items).size > 1:
                                has_dist_it = True
                        if has_dup_it:
                            dup_item_tie_feeds += 1
                        if has_dist_it:
                            distinct_item_tie_feeds += 1

    out: Dict[str, Any] = {
        "path": str(path),
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "sha16": _file_sha256_head16(path),
        "arr_sha16": _arr_sha256_head16(arr),
        "n_nan": n_nan,
        "n_inf": n_inf,
        "pties_all": int(pties_all),
        "pties_clean": int(pties_clean),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "max_abs": float(np.max(np.abs(arr))),
    }
    if c_item is not None:
        out["dup_item_tie_feeds"] = int(dup_item_tie_feeds)
        out["distinct_item_tie_feeds"] = int(distinct_item_tie_feeds)
        out["max_tied_logit"] = max_tied_logit
    return out


def _compute_continuous_rdf5n_audit(
    cand_g: np.ndarray,
    base_g: np.ndarray,
    cand_test: np.ndarray,
    base_test: np.ndarray,
    val_ctx: FeedMetricContext,
    f5r_val_col10: np.ndarray,
    f5r_test_col10: np.ndarray,
    test_c_off: np.ndarray,
    test_ts: np.ndarray,
) -> Dict[str, Any]:
    """Audit one-sided rDf5n <= 0.015 on continuous signed_log1p(f5r[:, 10]) (matching )."""
    clean_mask = np.asarray(val_ctx.clean_mask, dtype=bool)
    val_cont = np.sign(f5r_val_col10) * np.log1p(np.abs(f5r_val_col10))
    test_cont = np.sign(f5r_test_col10) * np.log1p(np.abs(f5r_test_col10))

    cg = compute_rdf5n(cand_g, val_cont, val_ctx.c_off, clean_mask=clean_mask)
    bg = compute_rdf5n(base_g, val_cont, val_ctx.c_off, clean_mask=clean_mask)
    exc_g = max(0.0, float(cg["signed_rDf5n"]) - float(bg["signed_rDf5n"]))

    n_te = len(test_c_off) - 1
    tts_r = np.asarray(test_ts, dtype=np.int64).ravel()[:n_te]
    pub_mask = tts_r <= np.quantile(tts_r, 0.30)
    cp = compute_rdf5n(cand_test, test_cont, test_c_off, clean_mask=pub_mask)
    bp = compute_rdf5n(base_test, test_cont, test_c_off, clean_mask=pub_mask)
    exc_pub = max(0.0, float(cp["signed_rDf5n"]) - float(bp["signed_rDf5n"]))

    worst = max(exc_g, exc_pub)
    return {
        "feature": "signed_log1p(f5r[:,10])",
        "cand_val_g_signed": float(cg["signed_rDf5n"]),
        "base_val_g_signed": float(bg["signed_rDf5n"]),
        "excess_val_g": float(exc_g),
        "cand_test_pub_signed": float(cp["signed_rDf5n"]),
        "base_test_pub_signed": float(bp["signed_rDf5n"]),
        "excess_test_pub": float(exc_pub),
        "max_excess": float(worst),
        "threshold": 0.015,
        "passed": bool(worst <= 0.015),
    }


def _evaluate_marginal_blend_all_regimes(
    val_ctx: FeedMetricContext,
    cand_paths: Mapping[str, Path],
    base_paths: Mapping[str, Path],
    *,
    base_label: str,
    cand_label: str,
    weights_grid: Sequence[float],
    preserve_first: bool,
    test_c_off: np.ndarray,
    test_H: np.ndarray,
    test_ts: np.ndarray,
    work_dir: Path,
    use_base_p_proxy_for_prealgap: bool = True,
) -> Dict[str, Any]:
    """Run OfficialEnsembleAssembler OOS nested_auto + full-fit sweep across G, PrealOLD, PrealGAP, P."""
    eff_base = {k: str(v) for k, v in base_paths.items()}
    eff_cand = {k: str(v) for k, v in cand_paths.items()}
    prealgap_note = "exact"
    if "PrealGAP" in eff_cand and "PrealGAP" not in eff_base and use_base_p_proxy_for_prealgap and "P" in eff_base:
        eff_base["PrealGAP"] = eff_base["P"]
        prealgap_note = f"PrealGAP_CLEAN_vs_{base_label}_P_proxy"

    regimes = tuple(r for r in ("G", "PrealOLD", "PrealGAP", "P") if r in eff_cand and r in eff_base)
    require_test = "test" in eff_cand and "test" in eff_base
    pf_tag = "pf1" if preserve_first else "pf0"

    def _run(w_cand: float, name: str) -> Dict[str, Any]:
        streams = [
            StreamSpec(name=f"base_{base_label}", weight=float(1.0 - w_cand), paths=eff_base, calibrate=True)
        ]
        if w_cand > 0.0:
            streams.append(
                StreamSpec(name=f"cand_{cand_label}", weight=float(w_cand), paths=eff_cand, calibrate=True)
            )
        recipe = EnsembleRecipe(
            name=name,
            streams=tuple(streams),
            regimes=regimes,
            calibration_regime="G",
            preserve_first=bool(preserve_first),
            work_dir=str(work_dir),
            require_test=require_test,
        )
        return OfficialEnsembleAssembler(recipe, work_dir=str(work_dir)).assemble(
            val_ctx,
            test_c_off=test_c_off,
            test_H=test_H,
            test_ts=test_ts,
        )

    base_res = _run(0.0, f"base_{base_label}_{pf_tag}")
    base_scores = base_res["scores"]
    base_nested = base_res["nested_auto"]
    clean_mask = np.asarray(val_ctx.clean_mask, dtype=bool)
    days = np.asarray(val_ctx.day, dtype=np.int64)
    d0_mask = clean_mask & (days == 0)
    d2_mask = clean_mask & (days >= 2)
    base_nd = {
        r: ndcg_per_feed(val_ctx.y, base_scores[r], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
        for r in regimes
    }

    sweep: List[Dict[str, Any]] = []
    best_entry: Optional[Dict[str, Any]] = None
    best_g = -1e18

    for w in weights_grid:
        res = _run(float(w), f"blend_{base_label}_{cand_label}_{pf_tag}_w{int(round(w * 100)):02d}")
        sc = res["scores"]
        nested = res["nested_auto"]

        nested_by_reg: Dict[str, Any] = {}
        full_by_reg: Dict[str, Any] = {}
        for r in regimes:
            cnd = ndcg_per_feed(val_ctx.y, sc[r], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
            st_all = paired_delta_stats(cnd[clean_mask], base_nd[r][clean_mask])
            st_d0 = paired_delta_stats(cnd[d0_mask], base_nd[r][d0_mask])
            st_d2 = paired_delta_stats(cnd[d2_mask], base_nd[r][d2_mask])
            full_by_reg[r] = {
                "all_u": float(st_all["u"]),
                "se_u": float(st_all["se"]),
                "d0_u": float(st_d0["u"]),
                "d2_u": float(st_d2["u"]),
                "cand_ndcg": float(cnd[clean_mask].mean()),
                "base_ndcg": float(base_nd[r][clean_mask].mean()),
            }
            if nested.get("available") and base_nested.get("available") and r in nested["regimes"] and r in base_nested["regimes"]:
                nc = nested["regimes"][r]
                nb = base_nested["regimes"][r]
                nested_by_reg[r] = {
                    "cand_ndcg": float(nc["ndcg_pess"]),
                    "base_ndcg": float(nb["ndcg_pess"]),
                    "all_u": float((nc["ndcg_pess"] - nb["ndcg_pess"]) * 1e5),
                    "d0_u": float((nc["d0_ndcg_pess"] - nb["d0_ndcg_pess"]) * 1e5),
                    "d2_u": float((nc["d2_ndcg_pess"] - nb["d2_ndcg_pess"]) * 1e5),
                }

        ng_c = nested["regimes"]["G"]
        ng_b = base_nested["regimes"]["G"]
        entry = {
            "weight_cand": float(w),
            "nested_G_ndcg": float(ng_c["ndcg_pess"]),
            "base_nested_G_ndcg": float(ng_b["ndcg_pess"]),
            "nested_G_lift_u": float((ng_c["ndcg_pess"] - ng_b["ndcg_pess"]) * 1e5),
            "nested_G_d0_lift_u": float((ng_c["d0_ndcg_pess"] - ng_b["d0_ndcg_pess"]) * 1e5),
            "nested_G_d2_lift_u": float((ng_c["d2_ndcg_pess"] - ng_b["d2_ndcg_pess"]) * 1e5),
            "nested_by_regime": nested_by_reg,
            "regimes_full_fit": full_by_reg,
            "psi_val_to_test": res.get("manifest", {}).get("psi_val_to_test"),
            "preserve_first_stats": res.get("manifest", {}).get("preserve_first_stats"),
        }
        sweep.append(entry)
        if ng_c["ndcg_pess"] > best_g:
            best_g = float(ng_c["ndcg_pess"])
            best_entry = entry

    return {
        "base": base_label,
        "cand": cand_label,
        "preserve_first": bool(preserve_first),
        "prealgap_mode": prealgap_note,
        "regimes": list(regimes),
        "base_nested_by_regime": {
            r: {
                "ndcg_pess": float(base_nested["regimes"][r]["ndcg_pess"]),
                "d0_ndcg_pess": float(base_nested["regimes"][r]["d0_ndcg_pess"]),
                "d2_ndcg_pess": float(base_nested["regimes"][r]["d2_ndcg_pess"]),
            }
            for r in regimes
            if r in base_nested.get("regimes", {})
        },
        "best_blend": best_entry,
        "sweep": sweep,
    }


def _build_moonshot_w1_blend(
    val_ctx: FeedMetricContext,
    tabm_blend_paths: Mapping[str, Path],
    hstu_paths: Mapping[str, Path],
    *,
    test_c_off: np.ndarray,
    test_H: np.ndarray,
    test_ts: np.ndarray,
    out_dir: Path,
    weights_hstu: Sequence[float] = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40),
) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    """Build calibrated cross-paradigm Wave-1 Moonshot blend (tabm_w1_blend + s6002)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    regimes = ("G", "PrealOLD", "PrealGAP", "P")
    tabm_str = {r: str(tabm_blend_paths[r]) for r in ("G", "PrealOLD", "PrealGAP", "P", "test")}
    hstu_str = {r: str(hstu_paths[r]) for r in ("G", "PrealOLD", "PrealGAP", "P", "test")}

    tmp_work = Path(tempfile.mkdtemp(prefix="moonshot_w1_blend_"))
    try:
        def _run_w(w_hstu: float, tag: str) -> Dict[str, Any]:
            streams = [StreamSpec(name="tabm_w1_blend", weight=float(1.0 - w_hstu), paths=tabm_str, calibrate=True)]
            if w_hstu > 0.0:
                streams.append(StreamSpec(name="hstu_s6002", weight=float(w_hstu), paths=hstu_str, calibrate=True))
            recipe = EnsembleRecipe(
                name=tag,
                streams=tuple(streams),
                regimes=regimes,
                calibration_regime="G",
                preserve_first=False,
                work_dir=str(tmp_work),
                require_test=True,
            )
            return OfficialEnsembleAssembler(recipe, work_dir=str(tmp_work)).assemble(
                val_ctx,
                test_c_off=test_c_off,
                test_H=test_H,
                test_ts=test_ts,
            )

        base_res = _run_w(0.0, "tabm_w1_anchor")
        base_nested = base_res["nested_auto"]["regimes"]
        clean_mask = np.asarray(val_ctx.clean_mask, dtype=bool)
        days = np.asarray(val_ctx.day, dtype=np.int64)
        d0_mask = clean_mask & (days == 0)
        d2_mask = clean_mask & (days >= 2)
        base_nd = {
            r: ndcg_per_feed(val_ctx.y, base_res["scores"][r], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
            for r in regimes
        }

        trials: List[Dict[str, Any]] = []
        best_res: Optional[Dict[str, Any]] = None
        best_w = 0.0
        best_ng = -1e18

        for w_h in weights_hstu:
            tag = f"moonshot_w1_h{int(round(w_h * 100)):02d}"
            res = _run_w(float(w_h), tag)
            nested = res["nested_auto"]["regimes"]
            vm = res["manifest"]["val_metrics_full_fit"]
            nested_lift = {}
            full_lift = {}
            for r in regimes:
                nested_lift[r] = {
                    "ndcg": float(nested[r]["ndcg_pess"]),
                    "all_u": float((nested[r]["ndcg_pess"] - base_nested[r]["ndcg_pess"]) * 1e5),
                    "d0_u": float((nested[r]["d0_ndcg_pess"] - base_nested[r]["d0_ndcg_pess"]) * 1e5),
                    "d2_u": float((nested[r]["d2_ndcg_pess"] - base_nested[r]["d2_ndcg_pess"]) * 1e5),
                }
                cnd = ndcg_per_feed(val_ctx.y, res["scores"][r], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
                st_all = paired_delta_stats(cnd[clean_mask], base_nd[r][clean_mask])
                st_d0 = paired_delta_stats(cnd[d0_mask], base_nd[r][d0_mask])
                st_d2 = paired_delta_stats(cnd[d2_mask], base_nd[r][d2_mask])
                full_lift[r] = {
                    "all_u": float(st_all["u"]),
                    "se_u": float(st_all["se"]),
                    "d0_u": float(st_d0["u"]),
                    "d2_u": float(st_d2["u"]),
                    "ndcg": float(vm[r]["ndcg_pess"]),
                }
            ng = float(nested["G"]["ndcg_pess"])
            trials.append({
                "name": tag,
                "w_tabm_w1": float(round(1.0 - w_h, 4)),
                "w_hstu_s6002": float(w_h),
                "nested_G": ng,
                "G": float(vm["G"]["ndcg_pess"]),
                "PrealOLD": float(vm["PrealOLD"]["ndcg_pess"]),
                "PrealGAP_CLEAN": float(vm["PrealGAP"]["ndcg_pess"]),
                "P": float(vm["P"]["ndcg_pess"]),
                "nested_lift_vs_tabm_w1": nested_lift,
                "full_fit_lift_vs_tabm_w1": full_lift,
            })
            if ng > best_ng:
                best_ng = ng
                best_w = float(w_h)
                best_res = res

        assert best_res is not None
        blend_paths: Dict[str, Path] = {}
        for reg, arr in best_res["scores"].items():
            dst = _atomic_save_npy(out_dir / f"moonshot_w1_blend_{reg}.npy", np.asarray(arr, dtype=np.float32))
            blend_paths[reg] = dst
        meta = {
            "chosen_w_hstu": best_w,
            "chosen_w_tabm_w1": float(round(1.0 - best_w, 4)),
            "anchor_tabm_w1_nested": {
                r: {
                    "ndcg_pess": float(base_nested[r]["ndcg_pess"]),
                    "d0_ndcg_pess": float(base_nested[r]["d0_ndcg_pess"]),
                    "d2_ndcg_pess": float(base_nested[r]["d2_ndcg_pess"]),
                }
                for r in regimes
            },
            "trials": trials,
            "manifest": best_res["manifest"],
        }
        return blend_paths, meta
    finally:
        shutil.rmtree(tmp_work, ignore_errors=True)


def main() -> int:
    va = SplitStore(str(CACHE_DIR), "", "val")
    te = SplitStore(str(CACHE_DIR), "", "test")
    try:
        clean_mask = compute_clean_val_mask(va, te)
        val_ctx = FeedMetricContext(
            y=np.asarray(va.col("c_target"), dtype=np.float64),
            c_off=va.c_off,
            clean_mask=clean_mask,
            M=va.M,
            H=va.H,
            day=va.day_off(),
            ts=np.asarray(va.col("ts"), dtype=np.int64),
        )
        test_c_off = te.c_off
        test_H = te.H
        test_ts = np.asarray(te.col("ts"), dtype=np.int64)
        test_c_item = np.asarray(te.col("c_item"))
        val_c_item = np.asarray(va.col("c_item"))
        n_val_rows = int(va.c_off[-1])
        n_test_rows = int(te.c_off[-1])

        h_off = np.zeros(va.n + 1, dtype=np.int64)
        np.cumsum(np.maximum(va.H, 0), out=h_off[1:])
        c_cat_rows = np.asarray(va.col("c_cat"))
        h_cat_rows = np.asarray(va.col("h_cat"))
        beh_g_items = np.load(BEH_DIR / "beh_val_G_items.npy", mmap_mode="r")
        cb_ok_rows = np.isin(val_c_item, beh_g_items)

        f5r_val = np.load(CAUSAL_DIR / "val" / "f5r.npy", mmap_mode="r")
        f5r_test = np.load(CAUSAL_DIR / "test" / "f5r.npy", mmap_mode="r")
        f5r_val_col10 = np.asarray(f5r_val[:, 10], dtype=np.float64)
        f5r_test_col10 = np.asarray(f5r_test[:, 10], dtype=np.float64)
        df5n_rows = np.asarray(f5r_val_col10 > 0, dtype=np.float32)
        f5p_rows = np.asarray(f5r_val[:, 3], dtype=np.float32)
        test_df5n_rows = np.asarray(f5r_test_col10 > 0, dtype=np.float32)

        d14_dir = BACKUP_ROOT / "submissions_d14"
        d13_dir = BACKUP_ROOT / "submissions_d13"
        p06_dir = BACKUP_ROOT / "oof_p06_clean_v1"

        d14_paths = {
            "G": d14_dir / "d14_s5_a5_w50_i15_tau028_pf_val_G.npy",
            "PrealOLD": d14_dir / "d14_s5_a5_w50_i15_tau028_pf_val_PrealOLD.npy",
            "P": d14_dir / "d14_s5_a5_w50_i15_tau028_pf_val_P.npy",
            "test": d14_dir / "d14_s5_a5_w50_i15_tau028_pf_test.npy",
        }
        d13_paths = {
            "G": d13_dir / "d13_s5_d12s4_55_w2all14_fameq_45_pf_val_G.npy",
            "PrealOLD": d13_dir / "d13_s5_d12s4_55_w2all14_fameq_45_pf_val_PrealOLD.npy",
            "P": d13_dir / "d13_s5_d12s4_55_w2all14_fameq_45_pf_val_P.npy",
            "test": d13_dir / "d13_s5_d12s4_55_w2all14_fameq_45_pf_test.npy",
        }
        p06_paths = {
            "G": p06_dir / "p06_clean_v3_val_G.npy",
            "PrealOLD": p06_dir / "p06_clean_v3_val_PrealOLD.npy",
            "P": p06_dir / "p06_clean_v3_val_P.npy",
            "test": p06_dir / "p06_clean_v3_test.npy",
        }

        hstu_dir = ARTIFACTS_DIR / "ms1_hstu512_l8_nokd_s6002" / "eval_best"
        s6002_paths = {
            reg: hstu_dir / f"ms1_hstu512_l8_nokd_s6002_{reg}.npy"
            for reg in ("G", "PrealOLD", "PrealGAP", "P", "L", "test")
        }
        tabm_blend_paths = {
            reg: ARTIFACTS_DIR / "tabm_w1_blend" / f"tabm_w1_blend_{reg}.npy"
            for reg in ("G", "PrealOLD", "PrealGAP", "P", "test")
        }
        tabm_s7003_paths = {
            reg: ARTIFACTS_DIR / "ms1_tabm512_k32_g35kd_s7003" / "eval_best" / f"ms1_tabm512_k32_g35kd_s7003_{reg}.npy"
            for reg in ("G", "PrealOLD", "PrealGAP", "P", "test")
        }
        tabm_s7001_paths = {
            reg: ARTIFACTS_DIR / "ms1_tabm512_k32_nokd_s7001" / "eval_best" / f"ms1_tabm512_k32_nokd_s7001_{reg}.npy"
            for reg in ("G", "PrealOLD", "PrealGAP", "P", "test")
        }
        tabm_s7004_paths = {
            reg: ARTIFACTS_DIR / "ms1_tabm512_k32_nokd_mc_s7004" / "eval_best" / f"ms1_tabm512_k32_nokd_mc_s7004_{reg}.npy"
            for reg in ("G", "PrealOLD", "PrealGAP", "P", "test")
        }

        # Verify PrealGAP_CLEAN provenance from s6002 metadata.
        pgap_meta_path = hstu_dir / "ms1_hstu512_l8_nokd_s6002_PrealGAP.meta.json"
        with open(pgap_meta_path, "r", encoding="utf-8") as fp:
            pgap_meta = json.load(fp)
        prealgap_provenance = {
            "ckpt_sha16": pgap_meta.get("ckpt_sha16"),
            "config_hash": pgap_meta.get("config_hash"),
            "zero_sym_blocks": bool(pgap_meta.get("zero_sym_blocks")),
            "sym_leak_warning": bool(pgap_meta.get("sym_leak_warning")),
            "sym_source": pgap_meta.get("sym_source"),
            "score_sha16_meta": pgap_meta.get("score_sha16"),
        }

        print("[1/3] Building cross-paradigm moonshot_w1_blend (tabm_w1_blend + s6002) ...", flush=True)
        moonshot_blend_paths, moonshot_blend_meta = _build_moonshot_w1_blend(
            val_ctx,
            tabm_blend_paths,
            s6002_paths,
            test_c_off=test_c_off,
            test_H=test_H,
            test_ts=test_ts,
            out_dir=ARTIFACTS_DIR / "moonshot_w1_blend",
        )
        print(
            f"  chosen w_hstu={moonshot_blend_meta['chosen_w_hstu']:.2f}, "
            f"w_tabm={moonshot_blend_meta['chosen_w_tabm_w1']:.2f}",
            flush=True,
        )

        # Load reference arrays for fast correlation & baseline summaries.
        d14_arrs = {r: np.load(p) for r, p in d14_paths.items()}
        d13_arrs = {r: np.load(p) for r, p in d13_paths.items()}
        p06_arrs = {r: np.load(p) for r, p in p06_paths.items()}
        tabm_blend_arrs = {r: np.load(p) for r, p in tabm_blend_paths.items()}
        s7003_arrs = {r: np.load(p) for r, p in tabm_s7003_paths.items()}
        s7001_arrs = {r: np.load(p) for r, p in tabm_s7001_paths.items()}
        s7004_arrs = {r: np.load(p) for r, p in tabm_s7004_paths.items()}
        s6002_arrs = {r: np.load(p) for r, p in s6002_paths.items()}

        eval_models = {
            "s6002": s6002_paths,
            "moonshot_w1_blend": moonshot_blend_paths,
        }

        d14_weights_grid = (0.02, 0.05, 0.10, 0.15, 0.25)
        p06_weights_grid = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65)
        tmp_root = Path(tempfile.mkdtemp(prefix="hstu_w1_eval_"))
        try:
            report: Dict[str, Any] = {
                "s6002_prealgap_provenance": prealgap_provenance,
                "baselines": {
                    "D14_S5": {r: summarize_predictions(d14_arrs[r], val_ctx, regime=r) for r in ("G", "PrealOLD", "P")},
                    "D13_S5": {r: summarize_predictions(d13_arrs[r], val_ctx, regime=r) for r in ("G", "PrealOLD", "P")},
                    "P06_CLEAN_v3": {r: summarize_predictions(p06_arrs[r], val_ctx, regime=r) for r in ("G", "PrealOLD", "P")},
                    "tabm_w1_blend": {
                        r: summarize_predictions(tabm_blend_arrs[r], val_ctx, regime=r)
                        for r in ("G", "PrealOLD", "PrealGAP", "P")
                    },
                },
                "moonshot_w1_blend_meta": moonshot_blend_meta,
                "models": {},
            }

            corr_refs: Dict[str, Dict[str, np.ndarray]] = {
                "D14_S5": d14_arrs,
                "P06_CLEAN_v3": p06_arrs,
                "D13_S5": d13_arrs,
                "s7003": s7003_arrs,
                "s7001": s7001_arrs,
                "s7004": s7004_arrs,
                "tabm_w1_blend": tabm_blend_arrs,
                "s6002": s6002_arrs,
            }

            for idx, (mname, mpaths) in enumerate(eval_models.items(), start=2):
                print(f"[{idx}/3] Evaluating {mname} ...", flush=True)
                cand_arrs = {r: np.load(p) for r, p in mpaths.items()}

                integrity = {
                    r: _npy_integrity(
                        p,
                        n_test_rows if r == "test" else n_val_rows,
                        test_c_off if r == "test" else val_ctx.c_off,
                        clean_mask=None if r == "test" else clean_mask,
                        c_item=test_c_item if r == "test" else val_c_item,
                    )
                    for r, p in mpaths.items()
                }
                solo_prealgap_clean = summarize_predictions(cand_arrs["PrealGAP"], val_ctx, regime="PrealGAP")
                solo_l = summarize_predictions(cand_arrs["L"], val_ctx, regime="L") if "L" in cand_arrs else None

                # 1) Full moonshot_scorecard vs D14_S5 (pf=False) + all-regime pf=False & pf=True OOS nested_auto.
                sc_d14 = evaluate_moonshot_scorecard(
                    {r: cand_arrs[r] for r in ("G", "PrealOLD", "P", "test")},
                    d14_paths,
                    val_ctx,
                    cand_name=mname,
                    base_name="D14_S5",
                    cb_ok_rows=cb_ok_rows,
                    f5p_rows=f5p_rows,
                    c_cat_rows=c_cat_rows,
                    h_cat_rows=h_cat_rows,
                    h_off=h_off,
                    df5n_rows=df5n_rows,
                    test_df5n_rows=test_df5n_rows,
                    test_c_off=test_c_off,
                    test_H=test_H,
                    test_day=None,
                    test_ts=test_ts,
                    blend_weights=d14_weights_grid,
                    scratch_dir=tmp_root / f"sc_d14_{mname}",
                )
                print(f"  [{mname}] sc_d14 done", flush=True)

                blend_d14_pf0 = _evaluate_marginal_blend_all_regimes(
                    val_ctx,
                    {r: mpaths[r] for r in ("G", "PrealOLD", "PrealGAP", "P", "test")},
                    d14_paths,
                    base_label="D14_S5",
                    cand_label=mname,
                    weights_grid=d14_weights_grid,
                    preserve_first=False,
                    test_c_off=test_c_off,
                    test_H=test_H,
                    test_ts=test_ts,
                    work_dir=tmp_root / f"{mname}_d14_pf0",
                )
                blend_d14_pf1 = _evaluate_marginal_blend_all_regimes(
                    val_ctx,
                    {r: mpaths[r] for r in ("G", "PrealOLD", "PrealGAP", "P", "test")},
                    d14_paths,
                    base_label="D14_S5",
                    cand_label=mname,
                    weights_grid=d14_weights_grid,
                    preserve_first=True,
                    test_c_off=test_c_off,
                    test_H=test_H,
                    test_ts=test_ts,
                    work_dir=tmp_root / f"{mname}_d14_pf1",
                )
                print(f"  [{mname}] D14_S5 pf0/pf1 OOS blends done", flush=True)

                # 2) Full moonshot_scorecard vs P06_CLEAN_v3 (pf=False) + all-regime pf=False & pf=True OOS nested_auto.
                sc_p06 = evaluate_moonshot_scorecard(
                    {r: cand_arrs[r] for r in ("G", "PrealOLD", "P", "test")},
                    p06_paths,
                    val_ctx,
                    cand_name=mname,
                    base_name="P06_CLEAN_v3",
                    cb_ok_rows=cb_ok_rows,
                    f5p_rows=f5p_rows,
                    c_cat_rows=c_cat_rows,
                    h_cat_rows=h_cat_rows,
                    h_off=h_off,
                    df5n_rows=df5n_rows,
                    test_df5n_rows=test_df5n_rows,
                    test_c_off=test_c_off,
                    test_H=test_H,
                    test_day=None,
                    test_ts=test_ts,
                    blend_weights=p06_weights_grid,
                    scratch_dir=tmp_root / f"sc_p06_{mname}",
                )
                print(f"  [{mname}] sc_p06 done", flush=True)

                blend_p06_pf0 = _evaluate_marginal_blend_all_regimes(
                    val_ctx,
                    {r: mpaths[r] for r in ("G", "PrealOLD", "PrealGAP", "P", "test")},
                    p06_paths,
                    base_label="P06_CLEAN_v3",
                    cand_label=mname,
                    weights_grid=p06_weights_grid,
                    preserve_first=False,
                    test_c_off=test_c_off,
                    test_H=test_H,
                    test_ts=test_ts,
                    work_dir=tmp_root / f"{mname}_p06_pf0",
                )
                blend_p06_pf1 = _evaluate_marginal_blend_all_regimes(
                    val_ctx,
                    {r: mpaths[r] for r in ("G", "PrealOLD", "PrealGAP", "P", "test")},
                    p06_paths,
                    base_label="P06_CLEAN_v3",
                    cand_label=mname,
                    weights_grid=p06_weights_grid,
                    preserve_first=True,
                    test_c_off=test_c_off,
                    test_H=test_H,
                    test_ts=test_ts,
                    work_dir=tmp_root / f"{mname}_p06_pf1",
                )
                print(f"  [{mname}] P06_CLEAN_v3 pf0/pf1 OOS blends done", flush=True)

                # 3) Continuous signed_log1p(f5r[:,10]) rDf5n audit vs D14_S5 and P06_CLEAN_v3.
                rdf5n_cont = {
                    "vs_D14_S5": _compute_continuous_rdf5n_audit(
                        cand_arrs["G"], d14_arrs["G"],
                        cand_arrs["test"], d14_arrs["test"],
                        val_ctx, f5r_val_col10, f5r_test_col10, test_c_off, test_ts,
                    ),
                    "vs_P06_CLEAN_v3": _compute_continuous_rdf5n_audit(
                        cand_arrs["G"], p06_arrs["G"],
                        cand_arrs["test"], p06_arrs["test"],
                        val_ctx, f5r_val_col10, f5r_test_col10, test_c_off, test_ts,
                    ),
                }

                # 4) Within-feed Pearson & Mean-Feed Spearman correlations against ALL baselines & Wave-1 TabM!
                corrs: Dict[str, Any] = {}
                for ref_name, ref_dict in corr_refs.items():
                    if ref_name == mname:
                        continue
                    shared_regs = [r for r in ("G", "PrealOLD", "PrealGAP", "P", "test") if r in cand_arrs and r in ref_dict]
                    corrs[ref_name] = {
                        reg: compute_prediction_correlation(
                            cand_arrs[reg],
                            ref_dict[reg],
                            test_c_off if reg == "test" else val_ctx.c_off,
                            clean_mask=None if reg == "test" else clean_mask,
                        )
                        for reg in shared_regs
                    }

                report["models"][mname] = {
                    "integrity": integrity,
                    "solo_PrealGAP_CLEAN": solo_prealgap_clean,
                    "solo_L": solo_l,
                    "scorecard_vs_D14_S5": sc_d14,
                    "scorecard_vs_P06_CLEAN_v3": sc_p06,
                    "marginal_blend_vs_D14_S5_pfFalse": blend_d14_pf0,
                    "marginal_blend_vs_D14_S5_pfTrue": blend_d14_pf1,
                    "marginal_blend_vs_P06_CLEAN_v3_pfFalse": blend_p06_pf0,
                    "marginal_blend_vs_P06_CLEAN_v3_pfTrue": blend_p06_pf1,
                    "rDf5n_continuous_audit": rdf5n_cont,
                    "correlations": corrs,
                }
                print(f"  [{mname}] COMPLETE", flush=True)

            out_json = _atomic_write_json(ARTIFACTS_DIR / "WAVE1_HSTU_SCORECARD.json", report)
            print(f"WROTE {out_json}", flush=True)
            return 0
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    finally:
        va.close()
        te.close()


if __name__ == "__main__":
    raise SystemExit(main())
