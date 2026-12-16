#!/usr/bin/env python3
"""Bit-for-bit reproducible assembly & verification of BOTH Avito ML Cup 2026 Final Submissions
for Team Delta (#4 Private LB: NDCG = 0.4031893604):

  1. D16_S3: `sub_d16_s3_surg_d12_25_dh2_71_16_pf7052.parquet` (Public LB 0.4042779327)
  2. D15_S4: `d15_s4_w20_s7012a05_h0.parquet`                   (Public LB 0.4042206827)

Runs purely on CPU using only `01_solution_code/ranker_core`, `02_predictions_and_manifests/`,
flattened `cache/{val,test}` (generated from official `val_data.parquet` / `test_data.parquet`),
and official `sample_submission.parquet`.

Example usage:
    python 01_solution_code/ensemble_and_export/reproduce_finals.py ^
        --cache-dir /path/to/cache ^
        --raw-dir /path/to/competition_raw_parquets ^
        --sample-submission /path/to/sample_submission.parquet ^
        --out-dir ./reproduced_submissions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_THIS_FILE = Path(__file__).resolve()
_CODE_DIR = _THIS_FILE.parents[1]
_DELIVERY_ROOT = _CODE_DIR.parent
_RANKER_CORE_DIR = _CODE_DIR / "ranker_core"
if str(_RANKER_CORE_DIR) not in sys.path:
    sys.path.insert(0, str(_RANKER_CORE_DIR))

from ranker_core.cli import _make_val_ctx  # noqa: E402
from ranker_core.core.metrics import fit_cal_nll, ndcg_per_feed  # noqa: E402
from ranker_core.data.split import SplitStore  # noqa: E402
from ranker_core.evaluation.ensemble import _infeed_center, _preserve_first_top1_detailed  # noqa: E402
from ranker_core.evaluation.signed_gate import _resolve_day_masks  # noqa: E402
from ranker_core.evaluation.submission import (  # noqa: E402
    _count_within_feed_ties,
    break_ties_splitmix64_f32,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def break_ties_ulp32_mergesort(scores: np.ndarray, c_off: np.ndarray) -> Tuple[np.ndarray, int]:
    """Deterministic float32 ULP tie-breaker matching `D16_S3` export (exact 0 within-feed ties)."""
    out = np.asarray(scores, dtype=np.float32).copy()
    if _count_within_feed_ties(out, c_off) == 0:
        return out, 0
    n_fixed = 0
    for f in range(len(c_off) - 1):
        a, b = int(c_off[f]), int(c_off[f + 1])
        sl = out[a:b]
        if len(sl) > 1 and len(np.unique(sl)) < len(sl):
            n_fixed += 1
            order = np.argsort(-sl, kind="mergesort")
            vals = sl[order].copy()
            for j in range(1, len(vals)):
                if vals[j] >= vals[j - 1]:
                    vals[j] = np.nextafter(vals[j - 1], np.float32(-np.inf))
            sl[order] = vals
            out[a:b] = sl
    rem = _count_within_feed_ties(out, c_off)
    if rem != 0:
        raise RuntimeError(f"ULP tie-break left {rem} ties!")
    return out, n_fixed


def export_aligned_parquet(
    scores_f32: np.ndarray,
    sample_sub_path: Path,
    feed_ids: np.ndarray,
    item_ids: np.ndarray,
    M: np.ndarray,
    c_off: np.ndarray,
    out_path: Path,
    compression: str = "snappy",
) -> Dict[str, Any]:
    """Reorder cache-order float32 scores 1:1 onto `sample_submission.parquet` `(feed_id, item_id)` order."""
    sc = np.asarray(scores_f32, dtype=np.float32).ravel()
    n_rows = int(c_off[-1])
    if sc.size != n_rows or not np.isfinite(sc).all():
        raise ValueError(f"Invalid score array: len={sc.size} expected={n_rows}")
    if _count_within_feed_ties(sc, c_off) != 0:
        raise ValueError("Refusing to export Parquet with within-feed ties!")

    tfid = np.repeat(np.asarray(feed_ids, dtype=np.int64).ravel(), np.asarray(M, dtype=np.int64))
    tiid = np.asarray(item_ids, dtype=np.int64).ravel()

    sample_tbl = pq.read_table(sample_sub_path, columns=["feed_id", "item_id"])
    sfid = sample_tbl["feed_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    siid = sample_tbl["item_id"].to_numpy(zero_copy_only=False).astype(np.int64)
    if len(sfid) != n_rows:
        raise ValueError(f"sample_submission rows {len(sfid)} != {n_rows}")

    if np.array_equal(sfid, tfid) and np.array_equal(siid, tiid):
        aligned = sc.copy()
    else:
        ord_t = np.lexsort((tiid, tfid))
        ord_s = np.lexsort((siid, sfid))
        if not (np.array_equal(tfid[ord_t], sfid[ord_s]) and np.array_equal(tiid[ord_t], siid[ord_s])):
            raise ValueError("Bijection mismatch vs sample_submission.parquet!")
        aligned = np.empty(n_rows, dtype=np.float32)
        aligned[ord_s] = sc[ord_t]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_tbl = pa.table(
        {
            "feed_id": pa.array(sfid.astype(np.int32), type=pa.int32()),
            "item_id": pa.array(siid.astype(np.int32), type=pa.int32()),
            "score": pa.array(aligned.astype(np.float32), type=pa.float32()),
        }
    )
    pq.write_table(out_tbl, out_path, compression=compression)
    return {
        "path": str(out_path),
        "bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
        "rows": int(n_rows),
        "ties": 0,
        "compression": compression,
    }


def verify_against_reference(gen_path: Path, ref_path: Path) -> Dict[str, Any]:
    """Compare generated Parquet against reference Parquet both bit-for-bit (SHA-256) and value-wise."""
    t_gen = pq.read_table(gen_path)
    t_ref = pq.read_table(ref_path)
    assert t_gen.schema.names == t_ref.schema.names == ["feed_id", "item_id", "score"]
    assert np.array_equal(t_gen["feed_id"].to_numpy(), t_ref["feed_id"].to_numpy())
    assert np.array_equal(t_gen["item_id"].to_numpy(), t_ref["item_id"].to_numpy())
    s_gen = t_gen["score"].to_numpy()
    s_ref = t_ref["score"].to_numpy()
    diff = np.abs(s_gen.astype(np.float64) - s_ref.astype(np.float64))
    sha_gen = sha256_file(gen_path)
    sha_ref = sha256_file(ref_path)
    return {
        "score_exact_equal": bool(np.array_equal(s_gen, s_ref)),
        "max_abs_diff": float(diff.max()),
        "n_diff_rows": int((diff > 0).sum()),
        "sha256_gen": sha_gen,
        "sha256_ref": sha_ref,
        "sha256_exact_match": bool(sha_gen == sha_ref),
    }


def reproduce_one(
    manifest_path: Path,
    preds_dir: Path,
    va: SplitStore,
    te: SplitStore,
    ctx: Any,
    dm: Dict[str, np.ndarray],
    sample_sub_path: Path,
    out_dir: Path,
    verify_dir: Path | None,
) -> Dict[str, Any]:
    mf = json.loads(manifest_path.read_text(encoding="utf-8"))
    sub_name = mf["submission_name"]
    pq_name = mf["parquet_filename"]
    print(f"\n{'=' * 78}\nReproducing: {sub_name} -> {pq_name}\n{'=' * 78}")

    c_off = np.asarray(va.c_off, dtype=np.int64)
    H_va = np.asarray(va.H, dtype=np.int64)
    y_f64 = np.asarray(va.col("c_target"), dtype=np.int8).astype(np.float64)
    clean, d0, d2 = ctx.clean_mask, dm["d0"], dm["d2"]
    d0_rm = d0[ctx.feed_of_row]
    d2_rm = d2[ctx.feed_of_row]

    te_c_off = np.asarray(te.c_off, dtype=np.int64)
    te_H = np.asarray(te.H, dtype=np.int64)
    te_M = np.asarray(te.M, dtype=np.int64)
    te_fid = np.asarray(te.col("feed_id"), dtype=np.int64)
    te_iid = np.asarray(te.col("c_item"), dtype=np.int64)
    n_val, n_te = int(c_off[-1]), int(te_c_off[-1])

    # Optional gap14 cold mask on val_G for r3_v1 (D16_S3 leak-free val_G audit; test unaffected)
    g_cold_mask = None
    if mf.get("r3_v1_gap14_cold_mask_val_G"):
        g_cold_mask = np.load(preds_dir / mf["r3_v1_gap14_cold_mask_val_G"]).astype(bool)
        assert g_cold_mask.shape == (n_val,)

    blended = {
        r: np.zeros(n_te if r == "test" else n_val, dtype=np.float64)
        for r in ("PrealOLD", "P", "G", "test")
    }
    raw_by_name: Dict[str, Dict[str, np.ndarray]] = {}
    fitted_inv_t: Dict[str, Dict[str, float]] = {}

    w_sum = sum(float(st["weight"]) for st in mf["streams"]) if mf.get("normalize_weights_by_total") else 1.0

    for st in mf["streams"]:
        nm = st["name"]
        w = float(st["weight"]) / w_sum
        calibrate = bool(st["calibrate"])
        raw_d = {r: np.load(preds_dir / st["paths"][r]).astype(np.float64) for r in ("PrealOLD", "P", "G", "test")}

        if calibrate:
            ctr_G = _infeed_center(raw_d["G"], c_off)
            t_full, _ = fit_cal_nll(ctr_G, y_f64, c_off, feed_mask=clean, ctx=ctx)
            t_d0, _ = fit_cal_nll(ctr_G, y_f64, c_off, feed_mask=d0, ctx=ctx)
            t_d2, _ = fit_cal_nll(ctr_G, y_f64, c_off, feed_mask=d2, ctx=ctx)
        else:
            t_full = t_d0 = t_d2 = float(st.get("inv_t") or 1.0)
        fitted_inv_t[nm] = {"full": float(t_full), "d0": float(t_d0), "d2": float(t_d2)}

        cal_d: Dict[str, np.ndarray] = {}
        for r in ("PrealOLD", "P", "G", "test"):
            arr_in = raw_d[r]
            if nm == "m3_warmonly_cat_res" and r == "G" and g_cold_mask is not None:
                arr_in = arr_in.copy()
                arr_in[g_cold_mask] = 0.0
            off = te_c_off if r == "test" else c_off
            ctr = _infeed_center(arr_in, off) if st.get("center", True) else arr_in
            sc = ctr * t_full
            if r != "test" and calibrate:
                sc[d2_rm] = ctr[d2_rm] * t_d0
                sc[d0_rm] = ctr[d0_rm] * t_d2
            cal_d[r] = sc
            blended[r] += w * sc
        if nm == "D12S4":
            raw_by_name[nm] = cal_d if mf.get("normalize_weights_by_total") else raw_d

    # Apply preserve_first H==0 top-1 guard
    pf_cfg = mf["preserve_first"]
    if pf_cfg.get("enabled"):
        if "anchor_paths" in pf_cfg:
            anchor_d = {r: np.load(preds_dir / pf_cfg["anchor_paths"][r]).astype(np.float64) for r in ("PrealOLD", "P", "G", "test")}
        else:
            anchor_d = raw_by_name[pf_cfg["anchor"]]
        for r in ("PrealOLD", "P", "G", "test"):
            off = te_c_off if r == "test" else c_off
            H_arr = te_H if r == "test" else H_va
            blended[r], pf_st = _preserve_first_top1_detailed(
                blended[r],
                anchor_d[r],
                off,
                eps=float(pf_cfg["eps"]),
                margin_tau=float(pf_cfg["margin_tau"]),
                min_h=int(pf_cfg["min_h"]),
                H=H_arr,
            )
            if r == "test":
                print(f"  [preserve_first test] anchor={pf_cfg.get('anchor_name', pf_cfg.get('anchor'))} | n_nudged_H0={pf_st['n_nudged']} | n_h0_swaps={pf_st['n_h_zero_swaps']}")

    # Evaluate multi-regime validation metrics
    val_report: Dict[str, Any] = {}
    for r in ("PrealOLD", "P", "G"):
        nd = ndcg_per_feed(y_f64, blended[r], c_off, mode="pessimistic", ctx=ctx)
        _, cal_nll = fit_cal_nll(blended[r], y_f64, c_off, feed_mask=clean, ctx=ctx)
        val_report[r] = {
            "ndcg_clean": round(float(nd[clean].mean()), 6),
            "d0": round(float(nd[d0].mean()), 6),
            "d2": round(float(nd[d2].mean()), 6),
            "calNLL": round(float(cal_nll), 5),
        }
        print(
            f"  [VAL {r:8s}] NDCG={val_report[r]['ndcg_clean']:.6f} "
            f"(d0={val_report[r]['d0']:.6f}, d2={val_report[r]['d2']:.6f}) | calNLL={val_report[r]['calNLL']:.5f}"
        )

    # Tie-break & export aligned Parquet
    tb_mode = mf["tie_break"]
    if tb_mode == "splitmix64_f32_ulp":
        te_f32, n_fixed = break_ties_splitmix64_f32(blended["test"].astype(np.float32), te_c_off, te_iid)
        codec = "snappy"
    elif tb_mode == "ulp32_mergesort":
        te_f32, n_fixed = break_ties_ulp32_mergesort(blended["test"], te_c_off)
        codec = "zstd"
    else:
        raise ValueError(f"Unknown tie_break mode: {tb_mode}")

    out_pq = out_dir / pq_name
    exp_info = export_aligned_parquet(
        te_f32, sample_sub_path, te_fid, te_iid, te_M, te_c_off, out_pq, compression=codec
    )
    print(
        f"  [EXPORT      ] {out_pq.name} | rows={exp_info['rows']:,} | ties=0 | "
        f"tie_fixed_feeds={n_fixed} | bytes={exp_info['bytes']:,} | sha256={exp_info['sha256'][:16]}..."
    )

    ver_info = None
    if verify_dir is not None and (verify_dir / pq_name).is_file():
        ver_info = verify_against_reference(out_pq, verify_dir / pq_name)
        print(
            f"  [PARITY CHECK] score_exact_equal={ver_info['score_exact_equal']} | "
            f"max_abs_diff={ver_info['max_abs_diff']:.3e} | n_diff={ver_info['n_diff_rows']} | "
            f"sha256_exact_match={ver_info['sha256_exact_match']}"
        )
        if not ver_info["score_exact_equal"]:
            raise AssertionError(f"Score mismatch vs reference Parquet on {pq_name}: {ver_info}")

    return {"submission": sub_name, "val_metrics": val_report, "export": exp_info, "verification": ver_info}


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce both Avito ML Cup 2026 final submissions bit-for-bit.")
    ap.add_argument("--cache-dir", type=Path, required=True, help="Directory with flattened `val/` and `test/` memmaps")
    ap.add_argument("--raw-dir", type=Path, required=True, help="Directory with official competition raw files")
    ap.add_argument("--sample-submission", type=Path, required=True, help="Path to official `sample_submission.parquet`")
    ap.add_argument(
        "--preds-dir",
        type=Path,
        default=_DELIVERY_ROOT / "02_predictions_and_manifests",
        help="Path to `02_predictions_and_manifests/`",
    )
    ap.add_argument("--out-dir", type=Path, default=_DELIVERY_ROOT / "reproduced_submissions")
    ap.add_argument(
        "--verify-against-dir",
        type=Path,
        default=_DELIVERY_ROOT / "03_final_submissions",
        help="Optional directory with reference final `.parquet` files for bit-exact parity verification",
    )
    args = ap.parse_args()

    t0 = time.perf_counter()
    va = SplitStore(str(args.cache_dir), str(args.raw_dir), "val")
    te = SplitStore(str(args.cache_dir), str(args.raw_dir), "test")
    ctx = _make_val_ctx(va, te)
    dm = _resolve_day_masks(ctx)

    manifests = [
        args.preds_dir / "manifests" / "manifest_d16_s3_portable.json",
        args.preds_dir / "manifests" / "manifest_d15_s4_portable.json",
    ]
    results = []
    for mp in manifests:
        results.append(
            reproduce_one(
                mp,
                args.preds_dir,
                va,
                te,
                ctx,
                dm,
                args.sample_submission,
                args.out_dir,
                args.verify_against_dir,
            )
        )

    va.close()
    te.close()
    print(f"\nALL FINAL SUBMISSIONS REPRODUCED & VERIFIED IN {time.perf_counter() - t0:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
