"""S15_V4_CAT v2 (CPU LightGBM, 2-fold SplitMix64) — Closing the -2695u cold-step leak cleanly!
Tests TWO mathematically cold-step-immune architectures on 313,530 rf==1 feeds (2-fold SplitMix64):
  1. M2_P06_CAT: 100% cold-invariant! Uses ONLY 4 P06 pillars + P1..P4 cross-stream category-marginals
     on top of P06_4P_CAL (ZERO legacy streams, ZERO is_warm_c -> isolates pure category-marginal lift).
  2. M3_WARMONLY_CAT: ALL 10 streams (4 P06 + 2 TabM + RealMLP + 3 GBDT) + ALL 26 cross-paradigm
     category-marginals, trained with idcg_ce STRICTLY INSIDE warm rows per feed (0 gradient on cold rows,
     impossible to learn b_cold=-0.22!), and applied via per-feed warm zero-centering (0.0 on cold rows,
     zero warm/cold step shift!) on top of P06_4P_CAL & A5_11FAM(BE)!
"""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "16")

import lightgbm as lgb
import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ranker_core"))
from ranker_core.core.metrics import FeedMetricContext, fit_cal_nll, ndcg_per_feed
from ranker_core.data.split import SplitStore, compute_clean_val_mask
from ranker_core.evaluation.ensemble import _infeed_center, _preserve_first_top1, _preserve_first_top1_detailed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s15_v4_cat_step1_linear as S1
import run_s15_v4_cat as R1

OUT_DIR = S1.OUT_DIR


@njit(parallel=True, cache=False)
def idcg_ce_warm_only_grad_hess(
    z: np.ndarray, y: np.ndarray, warm: np.ndarray, off: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Listwise IDCG-normalized Softmax Cross-Entropy restricted STRICTLY to warm rows inside each feed!
    Cold rows get g=0, h=1e-12 -> ZERO warm-vs-cold comparisons, IMPOSSIBLE to learn train b_cold=-0.22!
    """
    n = len(z)
    n_f = len(off) - 1
    g = np.zeros(n, dtype=np.float64)
    h = np.full(n, 1e-12, dtype=np.float64)
    for f in prange(n_f):
        a, e = int(off[f]), int(off[f + 1])
        nw = 0
        kpos = 0
        zmax = -1e30
        for i in range(a, e):
            if warm[i] > 0:
                nw += 1
                if y[i] > 0:
                    kpos += 1
                if z[i] > zmax:
                    zmax = z[i]
        if nw <= 1 or kpos == 0:
            continue
        se = 0.0
        for i in range(a, e):
            if warm[i] > 0:
                se += math.exp(z[i] - zmax)
        inv_se = 1.0 / max(se, 1e-30)
        # IDCG weight = 1 / sum_{r=0}^{kpos-1} 1/log2(r+2)
        idcg = 0.0
        for r in range(kpos):
            idcg += 1.0 / math.log2(float(r) + 2.0)
        fw = 1.0 / max(idcg, 1e-9)
        inv_k = 1.0 / float(kpos)
        for i in range(a, e):
            if warm[i] > 0:
                p = math.exp(z[i] - zmax) * inv_se
                yi = 1.0 if y[i] > 0 else 0.0
                g[i] = fw * (p - yi * inv_k)
                hv = fw * p * (1.0 - p)
                h[i] = hv if hv > 1e-12 else 1e-12
    return g, h


@njit(parallel=True, cache=False)
def zero_center_warm_residual_numba(res: np.ndarray, warm: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Strictly zero-mean residual inside warm rows of each feed; strictly 0.0 on cold rows (or nw < 2)."""
    n_f = len(off) - 1
    out = np.zeros(len(res), dtype=np.float64)
    for f in prange(n_f):
        a, e = int(off[f]), int(off[f + 1])
        nw = 0
        sr = 0.0
        for i in range(a, e):
            if warm[i] > 0:
                nw += 1
                sr += float(res[i])
        if nw < 2:
            continue
        mu = sr / nw
        for i in range(a, e):
            if warm[i] > 0:
                out[i] = float(res[i]) - mu
    return out


# Feature column subsets from build_features_numba(..., include_cat=True) (64 cols):
# Pure P06 + P1..P4 category-marginals ONLY (ZERO legacy cols 26..30, ZERO legacy cat cols 54..58 -> 54 cols!)
P06_ONLY_IDX = np.array(
    list(range(0, 26)) + list(range(31, 54)) + [59, 60, 61, 62, 63], dtype=np.int64
)
P06_ONLY_NAMES = [R1.FEATURE_NAMES_CAT[i] for i in P06_ONLY_IDX]


def train_model_2fold(
    tag: str,
    mode: str,   # "p06_cat" | "warm_only_cat"
    S15,
    base_oof, base_va, base_te,
    C_tr, C_va, C_te,
    tr_warm_c, va_warm_c, te_warm_c,
    cat_rf1, va_cat, te_cat,
    cf_rf1, va_cf, te_cf,
    h_cat_rf1, va_hcat, te_hcat,
    off_rf1, off_h_rf1,
    sv, st,
    y_rf1, b_rf1, half_rf1, es_mask_rf1,
):
    t0 = time.time()
    use_p06_only = (mode == "p06_cat")
    fnames = P06_ONLY_NAMES if use_p06_only else R1.FEATURE_NAMES_CAT
    n_rows_rf1 = len(y_rf1)
    oof_res = np.zeros(n_rows_rf1, dtype=np.float32)
    va_res = {r: np.zeros(sv.c_off[-1], dtype=np.float64) for r in ("G", "PrealOLD", "P")}
    te_res = np.zeros(st.c_off[-1], dtype=np.float64)

    def make_X(b, C, w, cat, cf, hc, oc, oh):
        # For p06_cat pass dummy zeros for warm (never used in P06_ONLY_IDX!)
        w_arg = np.zeros_like(w) if use_p06_only else w
        Xfull = R1.build_features_numba(b.astype(np.float32), C, w_arg, cat, cf, hc, oc, oh, True)
        if use_p06_only:
            return np.ascontiguousarray(Xfull[:, P06_ONLY_IDX])
        return Xfull

    X_va = {r: make_X(base_va[r], C_va[r], va_warm_c, va_cat, va_cf, va_hcat, sv.c_off, sv.h_off) for r in ("G", "PrealOLD", "P")}
    X_te = make_X(base_te, C_te, te_warm_c, te_cat, te_cf, te_hcat, st.c_off, st.h_off)

    imp_gain = np.zeros(len(fnames), dtype=np.float64)
    best_iters = []
    for kfold in (0, 1):
        f_tr_all = np.flatnonzero(half_rf1 != kfold)
        f_fit = f_tr_all[~es_mask_rf1[f_tr_all]]
        f_es = f_tr_all[es_mask_rf1[f_tr_all]]
        f_oof = np.flatnonzero(half_rf1 == kfold)

        [b_fit, C_fit, w_fit, cat_fit, cf_fit, y_fit, upe_fit], hc_fit, oc_fit, oh_fit = R1.slice_feed_subset(
            [base_oof, C_tr, tr_warm_c, cat_rf1, cf_rf1, y_rf1, b_rf1], off_rf1, off_h_rf1, h_cat_rf1, f_fit
        )
        X_fit = make_X(b_fit, C_fit, w_fit, cat_fit, cf_fit, hc_fit, oc_fit, oh_fit)
        init_fit = b_fit.astype(np.float64) + upe_fit.astype(np.float64)
        fw_fit = np.ones(len(f_fit), dtype=np.float64)
        del C_fit, cat_fit, cf_fit, hc_fit, oh_fit

        [b_es, C_es, w_es, cat_es, cf_es, y_es, upe_es], hc_es, oc_es, oh_es = R1.slice_feed_subset(
            [base_oof, C_tr, tr_warm_c, cat_rf1, cf_rf1, y_rf1, b_rf1], off_rf1, off_h_rf1, h_cat_rf1, f_es
        )
        X_es = make_X(b_es, C_es, w_es, cat_es, cf_es, hc_es, oc_es, oh_es)
        init_es = b_es.astype(np.float64) + upe_es.astype(np.float64)
        del C_es, cat_es, cf_es, hc_es, oh_es
        gc.collect()

        ds_params = {"max_bin": 63, "force_col_wise": True, "verbosity": -1, "num_threads": 16}
        dtr = lgb.Dataset(X_fit, label=y_fit.astype(np.float32), init_score=init_fit, feature_name=fnames, params=ds_params, free_raw_data=True)
        dtr.construct()
        del X_fit
        gc.collect()

        des = lgb.Dataset(X_es, label=y_es.astype(np.float32), init_score=init_es, reference=dtr, params=ds_params, free_raw_data=True)
        des.construct()
        del X_es
        gc.collect()

        y_fit_i8 = y_fit.astype(np.int8)
        y_es_i8 = y_es.astype(np.int8)

        if mode == "warm_only_cat":
            def fobj(preds: np.ndarray, dataset: lgb.Dataset):
                return idcg_ce_warm_only_grad_hess(preds.astype(np.float64), y_fit_i8, w_fit, oc_fit)

            def feval(preds: np.ndarray, dataset: lgb.Dataset):
                # Evaluate zero-centered warm residual on top of base_es!
                tree_raw = preds.astype(np.float64) - init_es
                tree_zc = zero_center_warm_residual_numba(tree_raw, w_es, oc_es)
                nd = float(S15.ndcg_pessimistic_groups(y_es_i8, b_es.astype(np.float64) + tree_zc, oc_es).mean())
                return "ndcg_rel", nd, True
        else:
            def fobj(preds: np.ndarray, dataset: lgb.Dataset):
                return S15.idcg_ce_grad_hess(preds.astype(np.float64), y_fit_i8, oc_fit, fw_fit)

            def feval(preds: np.ndarray, dataset: lgb.Dataset):
                rel_s = preds.astype(np.float64) - upe_es.astype(np.float64)
                nd = float(S15.ndcg_pessimistic_groups(y_es_i8, rel_s, oc_es).mean())
                return "ndcg_rel", nd, True

        params = {
            "boosting_type": "gbdt",
            "objective": fobj,
            "learning_rate": 0.03,
            "num_leaves": 47,
            "max_depth": 6,
            "min_data_in_leaf": 2000,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "lambda_l2": 30.0,
            "max_bin": 63,
            "num_threads": 16,
            "seed": 3026 + kfold * 101,
            "verbosity": -1,
            "force_col_wise": True,
        }
        bst = lgb.train(
            params, dtr, num_boost_round=500, valid_sets=[des], feval=feval,
            callbacks=[lgb.early_stopping(45, verbose=False), lgb.log_evaluation(100)],
        )
        bi = int(bst.best_iteration)
        best_iters.append(bi)
        imp_gain += bst.feature_importance(importance_type="gain") / 2.0
        print(f"  [{tag}] fold={kfold} best_iter={bi} es_ndcg={bst.best_score['valid_0']['ndcg_rel']:.5f} ({time.time()-t0:.1f}s)", flush=True)

        for ch in np.array_split(f_oof, 4):
            [b_ch, C_ch, w_ch, cat_ch, cf_ch], hc_ch, oc_ch, oh_ch = R1.slice_feed_subset(
                [base_oof, C_tr, tr_warm_c, cat_rf1, cf_rf1], off_rf1, off_h_rf1, h_cat_rf1, ch
            )
            X_ch = make_X(b_ch, C_ch, w_ch, cat_ch, cf_ch, hc_ch, oc_ch, oh_ch)
            p_ch = bst.predict(X_ch, num_iteration=bi).astype(np.float64)
            if mode == "warm_only_cat":
                p_ch = zero_center_warm_residual_numba(p_ch, w_ch, oc_ch)
            for idx_k, f_loc in enumerate(ch):
                da, de = int(off_rf1[f_loc]), int(off_rf1[f_loc + 1])
                sa, se = int(oc_ch[idx_k]), int(oc_ch[idx_k + 1])
                oof_res[da:de] = p_ch[sa:se].astype(np.float32)
            del b_ch, C_ch, w_ch, cat_ch, cf_ch, hc_ch, X_ch, p_ch
            gc.collect()

        for r in ("G", "PrealOLD", "P"):
            pv = bst.predict(X_va[r], num_iteration=bi).astype(np.float64)
            if mode == "warm_only_cat":
                pv = zero_center_warm_residual_numba(pv, va_warm_c, sv.c_off)
            va_res[r] += 0.5 * pv
        pt = bst.predict(X_te, num_iteration=bi).astype(np.float64)
        if mode == "warm_only_cat":
            pt = zero_center_warm_residual_numba(pt, te_warm_c, st.c_off)
        te_res += 0.5 * pt

        del dtr, des, bst, b_fit, y_fit, upe_fit, init_fit, w_fit, b_es, y_es, upe_es, init_es, w_es
        gc.collect()

    del X_va, X_te
    gc.collect()

    order = np.argsort(-imp_gain)[:15]
    tot_g = max(imp_gain.sum(), 1e-9)
    print(f"  [{tag}] Top-15 features by gain (iters={best_iters}):")
    for idx in order:
        print(f"    {fnames[idx]:26s}: {100.0 * imp_gain[idx] / tot_g:5.2f}%")

    np.save(OUT_DIR / f"{tag}_res_oof_rf1.npy", oof_res)
    np.save(OUT_DIR / f"{tag}_full_oof_rf1.npy", (base_oof + oof_res).astype(np.float32))
    for r in ("G", "PrealOLD", "P"):
        np.save(OUT_DIR / f"{tag}_res_val_{r}.npy", va_res[r].astype(np.float32))
        np.save(OUT_DIR / f"{tag}_full_val_{r}.npy", (base_va[r] + va_res[r]).astype(np.float32))
    np.save(OUT_DIR / f"{tag}_res_test.npy", te_res.astype(np.float32))
    np.save(OUT_DIR / f"{tag}_full_test.npy", (base_te + te_res).astype(np.float32))
    return oof_res, va_res, te_res


def main() -> None:
    t0 = time.time()
    spec = importlib.util.spec_from_file_location("s15", str(Path(__file__).resolve().parent / "train_s15_v4_clean.py"))
    S15 = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(S15)

    rf1_fids = np.load(S1.P06_RF1 / "rf1_fids.npy").astype(np.int64)
    st_tr = SplitStore(os.environ.get("AVITO_CACHE_DIR", "./cache"), os.environ.get("AVITO_RAW_DIR", "./competition"), "train")
    sv = SplitStore(os.environ.get("AVITO_CACHE_DIR", "./cache"), os.environ.get("AVITO_RAW_DIR", "./competition"), "val")
    st = SplitStore(os.environ.get("AVITO_CACHE_DIR", "./cache"), os.environ.get("AVITO_RAW_DIR", "./competition"), "test")
    try:
        m_rf1 = st_tr.M[rf1_fids].astype(np.int64)
        off_rf1 = np.concatenate([[0], np.cumsum(m_rf1)])
        h_rf1 = st_tr.H[rf1_fids].astype(np.int64)
        off_h_rf1 = np.concatenate([[0], np.cumsum(h_rf1)])
        n_rows_rf1 = int(off_rf1[-1])

        uid_tr = np.asarray(st_tr.col("user_id"), dtype=np.int64)
        eff_uid = np.where(uid_tr > 0, uid_tr, -np.arange(len(uid_tr), dtype=np.int64) - 1)
        q4_rf1 = S15.user_fold_q4(eff_uid)[rf1_fids]
        half_rf1 = (q4_rf1 >> 1).astype(np.int8)
        assert np.array_equal(half_rf1 == 0, q4_rf1 <= 1), "Canonical 2-fold lock: 0=Q0|Q1, 1=Q2|Q3"
        es_mask_rf1 = S15.user_es_mask_hash10(eff_uid)[rf1_fids]

        y_rf1 = S1.extract_rows_numba(np.asarray(st_tr.col("c_target"), dtype=np.int8), st_tr.c_off, rf1_fids, off_rf1)
        pos_rf1 = S1.extract_rows_numba(np.asarray(st_tr.col("c_pos"), dtype=np.int16), st_tr.c_off, rf1_fids, off_rf1)
        cat_rf1 = S1.extract_rows_numba(np.asarray(st_tr.col("c_cat"), dtype=np.int8), st_tr.c_off, rf1_fids, off_rf1)
        h_cat_rf1 = S1.extract_rows_numba(np.asarray(st_tr.col("h_cat"), dtype=np.int8), st_tr.h_off, rf1_fids, off_h_rf1)
        cf_all = np.asarray(st_tr.col("c_f"), dtype=np.float32)
        cf_rf1 = np.empty((n_rows_rf1, 5), dtype=np.float32)
        for c in range(5):
            cf_rf1[:, c] = S1.extract_rows_numba(np.ascontiguousarray(cf_all[:, c]), st_tr.c_off, rf1_fids, off_rf1)
        del cf_all

        va_cat = np.asarray(sv.col("c_cat"), dtype=np.int8)
        te_cat = np.asarray(st.col("c_cat"), dtype=np.int8)
        va_hcat = np.asarray(sv.col("h_cat"), dtype=np.int8)
        te_hcat = np.asarray(st.col("h_cat"), dtype=np.int8)
        va_cf = np.asarray(sv.col("c_f"), dtype=np.float32)
        te_cf = np.asarray(st.col("c_f"), dtype=np.float32)

        tr_warm_c = np.load(OUT_DIR / "tr_warm_c_otherhalf.npy")
        wm = np.load(S1.WARM_NPZ)
        va_warm_c = wm["va_warm_c"].astype(np.uint8)
        te_warm_c = wm["te_warm_c"].astype(np.uint8)

        upe = S15.PosOnlyFrozenUPE(S1.UPE_NPZ, require_real=True)
        b_rf1 = upe.lookup(pos_rf1, M_row=np.repeat(m_rf1, m_rf1), cat=cat_rf1).astype(np.float32)

        K = len(S1.STREAMS)
        C_tr = np.empty((n_rows_rf1, K), dtype=np.float32)
        C_va = {r: np.empty((sv.c_off[-1], K), dtype=np.float32) for r in ("G", "PrealOLD", "P")}
        C_te = np.empty((st.c_off[-1], K), dtype=np.float32)
        for j, (_, _, p_oof, p_g, p_pr, p_p, p_te) in enumerate(S1.STREAMS):
            c_t, rms = S15.rms_normalize_stream(np.load(p_oof, mmap_mode="r").reshape(-1), off_rf1, rms_scale_fixed=None)
            C_tr[:, j] = c_t
            for r, fp in (("G", p_g), ("PrealOLD", p_pr), ("P", p_p)):
                C_va[r][:, j], _ = S15.rms_normalize_stream(np.load(fp).reshape(-1), sv.c_off, rms_scale_fixed=rms)
            C_te[:, j], _ = S15.rms_normalize_stream(np.load(p_te).reshape(-1), st.c_off, rms_scale_fixed=rms)

        # Load freshly regenerated P06_4P_CAL (strictly >> 1 2-fold!)
        p06_oof = np.load(OUT_DIR / "p06_4p_oof_rf1.npy")
        p06_va = {r: np.load(OUT_DIR / f"p06_4p_val_{r}.npy").astype(np.float64) for r in ("G", "PrealOLD", "P")}
        p06_te = np.load(OUT_DIR / "p06_4p_test.npy").astype(np.float64)

        print(f"=== LOADED ({time.time()-t0:.1f}s) — TRAINING M2_P06_CAT & M3_WARMONLY_CAT ===", flush=True)
        r2_oof, r2_va, r2_te = train_model_2fold(
            "m2_p06_cat", "p06_cat", S15,
            p06_oof, p06_va, p06_te, C_tr, C_va, C_te,
            tr_warm_c, va_warm_c, te_warm_c,
            cat_rf1, va_cat, te_cat, cf_rf1, va_cf, te_cf, h_cat_rf1, va_hcat, te_hcat,
            off_rf1, off_h_rf1, sv, st, y_rf1, b_rf1, half_rf1, es_mask_rf1,
        )
        r3_oof, r3_va, r3_te = train_model_2fold(
            "m3_warmonly_cat", "warm_only_cat", S15,
            p06_oof, p06_va, p06_te, C_tr, C_va, C_te,
            tr_warm_c, va_warm_c, te_warm_c,
            cat_rf1, va_cat, te_cat, cf_rf1, va_cf, te_cf, h_cat_rf1, va_hcat, te_hcat,
            off_rf1, off_h_rf1, sv, st, y_rf1, b_rf1, half_rf1, es_mask_rf1,
        )

        # --- OPTIONAL POST-TRAINING COMPARISON SCORECARD ---
        d15_base = Path(os.environ.get("AVITO_S15_BASE_DIR", "./work/s15_d15_v4_clean/family_avg"))
        f5v_path = Path(os.environ.get("AVITO_CAUSAL_DIR", "./cache_causal")) / "gap14/val/f5r.npy"
        f5t_path = Path(os.environ.get("AVITO_CAUSAL_DIR", "./cache_causal")) / "test/f5r.npy"
        d12_g_path = Path(os.environ.get("AVITO_WORK_DIR", "./work")) / "d12s4_G.npy"
        d12_t_path = Path(os.environ.get("AVITO_WORK_DIR", "./work")) / "d12s4_test.npy"
        have_ref = (
            (d15_base / "s_stage15_ens_oof_rf1.npy").is_file()
            and f5v_path.is_file()
            and f5t_path.is_file()
            and d12_g_path.is_file()
            and d12_t_path.is_file()
        )
        cm = compute_clean_val_mask(sv, st)
        ts = np.asarray(sv.col("ts"), np.int64)
        day = (ts + 3 * 3600) // 86400
        day -= day.min()
        d0, d2 = cm & (day == 0), cm & (day == 2)
        ctx = FeedMetricContext(y=np.asarray(sv.col("c_target"), np.int8), c_off=sv.c_off, clean_mask=cm, M=sv.M, H=sv.H)
        if not have_ref:
            print("\n=== S15_V4_CAT v2 VALIDATION SUMMARY (optional legacy comparison files not present) ===", flush=True)
            for nm, oof_s, va_d in [
                ("P06_4P_CAL", p06_oof, p06_va),
                ("M2_P06_CAT", p06_oof + r2_oof, {r: p06_va[r] + r2_va[r] for r in ("G", "PrealOLD", "P")}),
                ("M3_WARMONLY_CAT", p06_oof + r3_oof, {r: p06_va[r] + r3_va[r] for r in ("G", "PrealOLD", "P")}),
            ]:
                ndo = S15.ndcg_pessimistic_groups(y_rf1, oof_s, off_rf1)
                parts = []
                for r in ("G", "PrealOLD", "P"):
                    nd = ndcg_per_feed(ctx.y, va_d[r], sv.c_off, mode="pessimistic", ctx=ctx)
                    _, nc = fit_cal_nll(va_d[r], ctx.y, sv.c_off, cm, ctx=ctx)
                    parts.append(f"{r}:{nd[cm].mean():.5f}(nll={nc:.5f})")
                print(f"{nm:16s} | OOF={ndo.mean():.5f} | " + " | ".join(parts), flush=True)
            print(f"Total elapsed: {time.time() - t0:.1f}s", flush=True)
            return

        hf_v = (np.load(str(f5v_path), mmap_mode="r")[:, 10] > 0).astype(np.float32)
        hf_t = (np.load(str(f5t_path), mmap_mode="r")[:, 10] > 0).astype(np.float32)
        d12_g = np.load(str(d12_g_path))
        d12_t = np.load(str(d12_t_path))

        click_warm_va = np.zeros(len(cm), dtype=bool)
        for f in np.flatnonzero(cm):
            a, e = int(sv.c_off[f]), int(sv.c_off[f + 1])
            ys = ctx.y[a:e] > 0
            if np.any(ys):
                click_warm_va[f] = bool(np.any(va_warm_c[a:e][ys] > 0))
        m_warm, m_cold = cm & click_warm_va, cm & (~click_warm_va)

        def cat_miss_pct(sc: np.ndarray) -> float:
            misses, tot = 0, 0
            for f in np.flatnonzero(cm):
                a, e = int(sv.c_off[f]), int(sv.c_off[f + 1])
                top = a + int(np.argmax(sc[a:e]))
                if ctx.y[top] > 0:
                    continue
                tot += 1
                if va_cat[top] not in va_cat[a:e][ctx.y[a:e] > 0]:
                    misses += 1
            return 100.0 * misses / max(tot, 1)

        d15_oof = np.load(d15_base / "s_stage15_ens_oof_rf1.npy")
        d15_va = {r: np.load(d15_base / f"s_stage15_ens{suf}.npy") for r, suf in (("G", "G_val"), ("PrealOLD", "Preal_val"), ("P", "P_val"))}
        d15_te = np.load(d15_base / "s_stage15_ens_test.npy")

        nd_d15_oof = S15.ndcg_pessimistic_groups(y_rf1, d15_oof, off_rf1)
        nd_d15_va = {r: ndcg_per_feed(ctx.y, d15_va[r], sv.c_off, mode="pessimistic", ctx=ctx) for r in ("G", "PrealOLD", "P")}

        print("\n=== S15_V4_CAT v2 COLD-IMMUNE SCORECARD (deltas vs D15_ENS!) ===", flush=True)
        for nm, oof_s, va_d, te_s in [
            ("D15_ENS (ref)", d15_oof, d15_va, d15_te),
            ("P06_4P_CAL", p06_oof, p06_va, p06_te),
            ("M2_P06_CAT", p06_oof + r2_oof, {r: p06_va[r] + r2_va[r] for r in ("G", "PrealOLD", "P")}, p06_te + r2_te),
            ("M3_WARMONLY_CAT", p06_oof + r3_oof, {r: p06_va[r] + r3_va[r] for r in ("G", "PrealOLD", "P")}, p06_te + r3_te),
            ("M2+M3_COMBINED", p06_oof + r2_oof + r3_oof, {r: p06_va[r] + r2_va[r] + r3_va[r] for r in ("G", "PrealOLD", "P")}, p06_te + r2_te + r3_te),
        ]:
            ndo = S15.ndcg_pessimistic_groups(y_rf1, oof_s, off_rf1)
            doof = (ndo.mean() - nd_d15_oof.mean()) * 1e5
            sh = S15.compute_df5n_shift_report(va_d["G"], te_s, hf_v, hf_t, cm, sv.M, st.M, st.col("ts"), d12_g, d12_t)
            parts = []
            for r in ("G", "PrealOLD", "P"):
                nd = ndcg_per_feed(ctx.y, va_d[r], sv.c_off, mode="pessimistic", ctx=ctx)
                _, nc = fit_cal_nll(va_d[r], ctx.y, sv.c_off, cm, ctx=ctx)
                dd = (nd - nd_d15_va[r]) * 1e5
                parts.append(f"{r}:{nd[cm].mean():.5f}({dd[cm].mean():+5.1f}u[{dd[d0].mean():+4.0f}/{dd[d2].mean():+4.0f} w={dd[m_warm].mean():+4.0f}/c={dd[m_cold].mean():+4.0f}] nll={nc:.5f})")
            print(f"{nm:16s} | OOF={ndo.mean():.5f}({doof:+5.1f}u) | catMiss={cat_miss_pct(va_d['G']):.2f}% | rDf={sh['rDf5n1_PUB']:+.4f}/{sh['rDf5n2_PUB']:+.4f} | " + " | ".join(parts), flush=True)
        print(f"Total elapsed: {time.time() - t0:.1f}s", flush=True)
    finally:
        st_tr.close()
        sv.close()
        st.close()


if __name__ == "__main__":
    main()
