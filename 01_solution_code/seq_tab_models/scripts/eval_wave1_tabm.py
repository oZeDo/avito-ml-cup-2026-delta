"""Full Wave-1 TabM-PLR relative-shift invariant / stochastic horizon-masking invariantScorecard evaluator vs D14_S5, D13_S5, and P06-CLEAN v3.

Reads ONLY local Wave-1 artifacts (``artifacts/wave1/``), local read-only baselines
(``AVITO_BASELINES_DIR``), and local read-only caches (``AVITO_CACHE_DIR``).
Writes ONLY ``01_solution_code/seq_tab_models/artifacts\\wave1\\WAVE1_TABM_SCORECARD.json`` (and
calibrated ``tabm_w1_blend`` ``.npy`` outputs under ``artifacts/wave1/tabm_w1_blend/``).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

SEQ_TAB_ROOT = Path(__file__).resolve().parents[1]
SEQ_TAB_PARENT = SEQ_TAB_ROOT.parent
RANKER_CORE_REPO = SEQ_TAB_PARENT / "ranker_core"
for p in (str(RANKER_CORE_REPO), str(SEQ_TAB_ROOT), str(SEQ_TAB_PARENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ranker_core.core.metrics import FeedMetricContext, ndcg_per_feed, paired_delta_stats, summarize_predictions
from ranker_core.data.split import SplitStore, compute_clean_val_mask
from ranker_core.evaluation.ensemble import EnsembleRecipe, OfficialEnsembleAssembler, StreamSpec
from eval.moonshot_scorecard import (
    compute_prediction_correlation,
    evaluate_moonshot_scorecard,
)


ARTIFACTS_DIR = SEQ_TAB_ROOT / "artifacts" / "wave1"
BACKUP_ROOT = Path(os.environ.get("AVITO_BASELINES_DIR", "./work/baselines"))
CACHE_DIR = Path(os.environ.get("AVITO_CACHE_DIR", "./cache"))
CAUSAL_DIR = Path(os.environ.get("AVITO_CAUSAL_DIR", "./cache_causal"))
BEH_DIR = Path(os.environ.get("AVITO_BEH_DIR", "./cache_beh64_v2"))


def _sha256_head16(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            blk = fp.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()[:16]


def _npy_integrity(path: Path, expected_len: int, c_off: np.ndarray) -> Dict[str, Any]:
    arr = np.load(path, mmap_mode="r")
    n_nan = int(np.isnan(arr).sum())
    n_inf = int(np.isinf(arr).sum())
    pties = 0
    if arr.size == expected_len and len(c_off) >= 2:
        for f in range(len(c_off) - 1):
            seg = np.asarray(arr[int(c_off[f]) : int(c_off[f + 1])])
            if seg.size > 1 and np.unique(seg).size < seg.size:
                pties += 1
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "sha16": _sha256_head16(path),
        "n_nan": n_nan,
        "n_inf": n_inf,
        "pties": int(pties),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _evaluate_marginal_blend_pf(
    val_ctx: FeedMetricContext,
    cand_paths: Mapping[str, Path],
    base_paths: Mapping[str, Path],
    *,
    weights_grid: Sequence[float],
    preserve_first: bool,
    test_c_off: np.ndarray,
    test_H: np.ndarray,
    test_ts: np.ndarray,
    work_dir: Path,
) -> Dict[str, Any]:
    """Run OfficialEnsembleAssembler marginal lift sweep for preserve_first=False or True."""
    regimes = tuple(r for r in ("G", "PrealOLD", "P") if r in cand_paths and r in base_paths)
    require_test = "test" in cand_paths and "test" in base_paths
    pf_tag = "pf1" if preserve_first else "pf0"

    def _run(w_cand: float, name: str) -> Dict[str, Any]:
        streams = [
            StreamSpec(name="base_d14_s5", weight=float(1.0 - w_cand), paths={k: str(v) for k, v in base_paths.items()}, calibrate=True)
        ]
        if w_cand > 0.0:
            streams.append(
                StreamSpec(name="cand_tabm", weight=float(w_cand), paths={k: str(v) for k, v in cand_paths.items()}, calibrate=True)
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

    base_res = _run(0.0, f"base_{pf_tag}")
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
        res = _run(float(w), f"blend_{pf_tag}_w{int(round(w * 100)):02d}")
        sc = res["scores"]
        nested = res["nested_auto"]
        reg_deltas: Dict[str, Any] = {}
        for r in regimes:
            cnd = ndcg_per_feed(val_ctx.y, sc[r], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
            st_all = paired_delta_stats(cnd[clean_mask], base_nd[r][clean_mask])
            st_d0 = paired_delta_stats(cnd[d0_mask], base_nd[r][d0_mask])
            st_d2 = paired_delta_stats(cnd[d2_mask], base_nd[r][d2_mask])
            reg_deltas[r] = {
                "all_u": float(st_all["u"]),
                "se_u": float(st_all["se"]),
                "d0_u": float(st_d0["u"]),
                "d2_u": float(st_d2["u"]),
                "cand_ndcg": float(cnd[clean_mask].mean()),
                "base_ndcg": float(base_nd[r][clean_mask].mean()),
            }
        ng_c = nested["regimes"]["G"]
        ng_b = base_nested["regimes"]["G"]
        ng_lift = float((ng_c["ndcg_pess"] - ng_b["ndcg_pess"]) * 1e5)
        ng_d0 = float((ng_c["d0_ndcg_pess"] - ng_b["d0_ndcg_pess"]) * 1e5)
        ng_d2 = float((ng_c["d2_ndcg_pess"] - ng_b["d2_ndcg_pess"]) * 1e5)
        entry = {
            "weight_cand": float(w),
            "nested_G_ndcg": float(ng_c["ndcg_pess"]),
            "base_nested_G_ndcg": float(ng_b["ndcg_pess"]),
            "nested_G_lift_u": ng_lift,
            "nested_G_d0_lift_u": ng_d0,
            "nested_G_d2_lift_u": ng_d2,
            "regimes_full_fit": reg_deltas,
            "psi_val_to_test": res.get("manifest", {}).get("psi_val_to_test"),
            "preserve_first_stats": res.get("manifest", {}).get("preserve_first_stats"),
        }
        sweep.append(entry)
        if ng_c["ndcg_pess"] > best_g:
            best_g = float(ng_c["ndcg_pess"])
            best_entry = entry

    return {
        "preserve_first": bool(preserve_first),
        "base_nested_G": float(base_nested["regimes"]["G"]["ndcg_pess"]),
        "best_blend": best_entry,
        "sweep": sweep,
    }


def _build_tabm_blend(
    val_ctx: FeedMetricContext,
    model_paths: Mapping[str, Mapping[str, Path]],
    *,
    test_c_off: np.ndarray,
    test_H: np.ndarray,
    test_ts: np.ndarray,
    out_dir: Path,
) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    """Build calibrated 3-model Wave-1 TabM-PLR blend on G/PrealOLD/PrealGAP_CLEAN/P/test."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Candidate weightings anchored on G-dominant s7003 + diverse 0%-KD s7001/s7004.
    weight_specs = [
        ("60_20_20", {"s7003": 0.60, "s7001": 0.20, "s7004": 0.20}),
        ("65_10_25", {"s7003": 0.65, "s7001": 0.10, "s7004": 0.25}),
    ]
    best_name = ""
    best_res: Optional[Dict[str, Any]] = None
    best_ng = -1e18
    trial_summaries: List[Dict[str, Any]] = []

    for wname, wmap in weight_specs:
        streams = [
            StreamSpec(
                name=mname,
                weight=float(wval),
                paths={r: str(p) for r, p in model_paths[mname].items() if r != "L"},
                calibrate=True,
            )
            for mname, wval in wmap.items()
        ]
        recipe = EnsembleRecipe(
            name=f"tabm_w1_{wname}",
            streams=tuple(streams),
            regimes=("G", "PrealOLD", "PrealGAP", "P"),
            calibration_regime="G",
            preserve_first=False,
            work_dir=str(out_dir / f"tmp_{wname}"),
            require_test=True,
        )
        res = OfficialEnsembleAssembler(recipe, work_dir=str(out_dir / f"tmp_{wname}")).assemble(
            val_ctx,
            test_c_off=test_c_off,
            test_H=test_H,
            test_ts=test_ts,
        )
        ng = float(res["nested_auto"]["regimes"]["G"]["ndcg_pess"])
        vm = res["manifest"]["val_metrics_full_fit"]
        trial_summaries.append({
            "name": wname,
            "weights": wmap,
            "nested_G": ng,
            "G": float(vm["G"]["ndcg_pess"]),
            "PrealOLD": float(vm["PrealOLD"]["ndcg_pess"]),
            "PrealGAP_CLEAN": float(vm["PrealGAP"]["ndcg_pess"]),
            "P": float(vm["P"]["ndcg_pess"]),
        })
        if ng > best_ng:
            best_ng = ng
            best_name = wname
            best_res = res

    assert best_res is not None
    blend_paths: Dict[str, Path] = {}
    for reg, arr in best_res["scores"].items():
        dst = out_dir / f"tabm_w1_blend_{reg}.npy"
        np.save(dst, np.asarray(arr, dtype=np.float32))
        blend_paths[reg] = dst
    return blend_paths, {"chosen": best_name, "trials": trial_summaries, "manifest": best_res["manifest"]}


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
        n_val_rows = int(va.c_off[-1])
        n_test_rows = int(te.c_off[-1])

        h_off = np.zeros(va.n + 1, dtype=np.int64)
        np.cumsum(np.maximum(va.H, 0), out=h_off[1:])
        c_cat_rows = np.asarray(va.col("c_cat"))
        h_cat_rows = np.asarray(va.col("h_cat"))
        beh_g_items = np.load(BEH_DIR / "beh_val_G_items.npy", mmap_mode="r")
        cb_ok_rows = np.isin(va.col("c_item"), beh_g_items)

        f5r_val = np.load(CAUSAL_DIR / "val" / "f5r.npy", mmap_mode="r")
        f5r_test = np.load(CAUSAL_DIR / "test" / "f5r.npy", mmap_mode="r")
        df5n_rows = np.asarray(f5r_val[:, 10] > 0, dtype=np.float32)
        f5p_rows = np.asarray(f5r_val[:, 3], dtype=np.float32)
        test_df5n_rows = np.asarray(f5r_test[:, 10] > 0, dtype=np.float32)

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

        models = {
            "s7003": {
                reg: ARTIFACTS_DIR / "ms1_tabm512_k32_g35kd_s7003" / "eval_best" / f"ms1_tabm512_k32_g35kd_s7003_{reg}.npy"
                for reg in ("G", "PrealOLD", "PrealGAP", "P", "L", "test")
            },
            "s7001": {
                reg: ARTIFACTS_DIR / "ms1_tabm512_k32_nokd_s7001" / "eval_best" / f"ms1_tabm512_k32_nokd_s7001_{reg}.npy"
                for reg in ("G", "PrealOLD", "PrealGAP", "P", "L", "test")
            },
            "s7004": {
                reg: ARTIFACTS_DIR / "ms1_tabm512_k32_nokd_mc_s7004" / "eval_best" / f"ms1_tabm512_k32_nokd_mc_s7004_{reg}.npy"
                for reg in ("G", "PrealOLD", "PrealGAP", "P", "L", "test")
            },
        }
        blend_paths, blend_meta = _build_tabm_blend(
            val_ctx,
            models,
            test_c_off=test_c_off,
            test_H=test_H,
            test_ts=test_ts,
            out_dir=ARTIFACTS_DIR / "tabm_w1_blend",
        )
        models["tabm_w1_blend"] = blend_paths

        d14_arrs = {r: np.load(p) for r, p in d14_paths.items()}
        d13_arrs = {r: np.load(p) for r, p in d13_paths.items()}
        p06_arrs = {r: np.load(p) for r, p in p06_paths.items()}

        weights_grid = (0.05, 0.10, 0.15, 0.25)
        tmp_blend_root = Path(tempfile.mkdtemp(prefix="tabm_w1_eval_"))
        try:
            report: Dict[str, Any] = {
                "baselines": {
                    "D14_S5": {r: summarize_predictions(d14_arrs[r], val_ctx, regime=r) for r in ("G", "PrealOLD", "P")},
                    "D13_S5": {r: summarize_predictions(d13_arrs[r], val_ctx, regime=r) for r in ("G", "PrealOLD", "P")},
                    "P06_CLEAN_v3": {r: summarize_predictions(p06_arrs[r], val_ctx, regime=r) for r in ("G", "PrealOLD", "P")},
                },
                "tabm_w1_blend_meta": blend_meta,
                "models": {},
            }

            for mname, mpaths in models.items():
                print(f"[SCORECARD] Evaluating {mname} ...", flush=True)
                cand_arrs = {r: np.load(p) for r, p in mpaths.items()}
                integrity = {
                    r: _npy_integrity(
                        p,
                        n_test_rows if r == "test" else n_val_rows,
                        test_c_off if r == "test" else val_ctx.c_off,
                    )
                    for r, p in mpaths.items()
                }
                solo_prealgap_clean = summarize_predictions(cand_arrs["PrealGAP"], val_ctx, regime="PrealGAP")
                solo_l = summarize_predictions(cand_arrs["L"], val_ctx, regime="L") if "L" in cand_arrs else None

                # sc_d14 computes pf=False nested_auto + G/PrealOLD/P blend lift, relative-shift invariant/#9, slices, PSI, and D14 corr.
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
                    blend_weights=weights_grid,
                    scratch_dir=tmp_blend_root / f"sc_d14_{mname}",
                )
                print(f"  [{mname}] sc_d14 done", flush=True)

                # sc_d13 runs solo/slice/diversity/relative-shift invariant against D13_S5 without duplicating full 4-weight grid.
                sc_d13 = evaluate_moonshot_scorecard(
                    {r: cand_arrs[r] for r in ("G", "PrealOLD", "P", "test")},
                    d13_paths,
                    val_ctx,
                    cand_name=mname,
                    base_name="D13_S5",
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
                    blend_weights=(0.10, 0.20),
                    scratch_dir=tmp_blend_root / f"sc_d13_{mname}",
                )
                print(f"  [{mname}] sc_d13 done", flush=True)

                # pf=True (preserve_first=True) nested_auto marginal blend lift vs D14_S5!
                blend_d14_pf1 = _evaluate_marginal_blend_pf(
                    val_ctx,
                    {r: mpaths[r] for r in ("G", "PrealOLD", "P", "test")},
                    d14_paths,
                    weights_grid=weights_grid,
                    preserve_first=True,
                    test_c_off=test_c_off,
                    test_H=test_H,
                    test_ts=test_ts,
                    work_dir=tmp_blend_root / f"{mname}_pf1",
                )
                print(f"  [{mname}] pf=True blend done", flush=True)

                # PrealGAP_CLEAN marginal blend vs D14_S5's val_P anchor proxy (labeled transparently!).
                d14_gap_proxy = {
                    "G": d14_paths["G"],
                    "PrealOLD": d14_paths["PrealOLD"],
                    "P": d14_paths["P"],
                    "PrealGAP": d14_paths["P"],
                    "test": d14_paths["test"],
                }
                cand_gap_m = {r: mpaths[r] for r in ("G", "PrealOLD", "PrealGAP", "P", "test")}
                pgap_cnd_base = ndcg_per_feed(val_ctx.y, d14_arrs["P"], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
                pgap_blend = {}
                for w in (0.10, 0.15):
                    rec_g = EnsembleRecipe(
                        name=f"pgap_{mname}_w{int(round(w*100))}",
                        streams=(
                            StreamSpec(name="base_d14_s5", weight=1.0 - w, paths={k: str(v) for k, v in d14_gap_proxy.items()}, calibrate=True),
                            StreamSpec(name="cand_tabm", weight=w, paths={k: str(v) for k, v in cand_gap_m.items()}, calibrate=True),
                        ),
                        regimes=("G", "PrealGAP"),
                        calibration_regime="G",
                        preserve_first=False,
                        work_dir=str(tmp_blend_root / f"{mname}_pgap"),
                        require_test=True,
                    )
                    r_g = OfficialEnsembleAssembler(rec_g, work_dir=str(tmp_blend_root / f"{mname}_pgap")).assemble(
                        val_ctx, test_c_off=test_c_off, test_H=test_H, test_ts=test_ts
                    )
                    c_pgap = ndcg_per_feed(val_ctx.y, r_g["scores"]["PrealGAP"], val_ctx.c_off, mode="pessimistic", ctx=val_ctx)
                    st_pgap = paired_delta_stats(c_pgap[clean_mask], pgap_cnd_base[clean_mask])
                    pgap_blend[f"w={w:.2f}"] = {
                        "PrealGAP_CLEAN_vs_D14P_u": float(st_pgap["u"]),
                        "se_u": float(st_pgap["se"]),
                        "blend_ndcg": float(c_pgap[clean_mask].mean()),
                    }

                # Correlations vs D14_S5, D13_S5, and OOF P06-CLEAN v3!
                corrs: Dict[str, Any] = {}
                for ref_name, ref_dict in (("D14_S5", d14_arrs), ("D13_S5", d13_arrs), ("P06_CLEAN_v3", p06_arrs)):
                    corrs[ref_name] = {
                        reg: compute_prediction_correlation(
                            cand_arrs[reg],
                            ref_dict[reg],
                            test_c_off if reg == "test" else val_ctx.c_off,
                            clean_mask=None if reg == "test" else clean_mask,
                        )
                        for reg in ("G", "PrealOLD", "P", "test")
                    }

                report["models"][mname] = {
                    "integrity": integrity,
                    "solo_PrealGAP_CLEAN": solo_prealgap_clean,
                    "solo_L": solo_l,
                    "scorecard_vs_D14_S5": sc_d14,
                    "scorecard_vs_D13_S5": sc_d13,
                    "marginal_blend_vs_D14_S5_pfFalse": sc_d14["marginal_blend"],
                    "marginal_blend_vs_D14_S5_pfTrue": blend_d14_pf1,
                    "PrealGAP_CLEAN_blend_vs_D14_P_proxy": pgap_blend,
                    "correlations": corrs,
                }
                print(f"  [{mname}] COMPLETE", flush=True)

            out_json = ARTIFACTS_DIR / "WAVE1_TABM_SCORECARD.json"
            with open(out_json, "w", encoding="utf-8") as fp:
                json.dump(report, fp, indent=2)
            print(f"WROTE {out_json}", flush=True)
            return 0
        finally:
            shutil.rmtree(tmp_blend_root, ignore_errors=True)
            shutil.rmtree(ARTIFACTS_DIR / "tabm_w1_blend" / "tmp_60_20_20", ignore_errors=True)
            shutil.rmtree(ARTIFACTS_DIR / "tabm_w1_blend" / "tmp_65_10_25", ignore_errors=True)
    finally:
        va.close()
        te.close()


if __name__ == "__main__":
    raise SystemExit(main())
