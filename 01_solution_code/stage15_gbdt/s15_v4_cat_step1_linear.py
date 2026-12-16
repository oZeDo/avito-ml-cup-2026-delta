"""Step 0+1 of S15_V4_CAT (CPU, causal warm masks + linear baseline):
1. Compute strictly-causal other-half-fold is_warm_c on train rf==1 (313,530 feeds, ZERO f5n, ZERO self/same-user leak).
2. Verify TabM vs P06 cold/warm NDCG gap on train rf==1 matches val's cold/warm NDCG gap.
3. Fit & compare 2-fold SplitMix64 L0_GLOBAL vs L1_COLD_SAFE (P1..P4 only on cold + calibrated b_cold)
   across OOF_rf1 (313,530 feeds) + VAL (G / PrealOLD / P, d0/d2, cold/warm, calNLL, catMiss%, rDf5n).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NUMBA_NUM_THREADS", "16")

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ranker_core"))
from ranker_core.core.metrics import FeedMetricContext, fit_cal_nll, ndcg_per_feed
from ranker_core.data.split import SplitStore, compute_clean_val_mask
from ranker_core.evaluation.ensemble import _infeed_center

OUT_DIR = Path(os.environ.get("AVITO_S15_OUT_DIR", "./work/s15_v4_cat_exp"))
OUT_DIR.mkdir(parents=True, exist_ok=True)
UPE_NPZ = os.environ.get("AVITO_UPE_NPZ", "./work/upe_frozen_v1.npz")
WARM_NPZ = Path(os.environ.get("AVITO_WARM_NPZ", "./work/causal_warm_c_masks.npz"))

P06_RF1 = Path(os.environ.get("AVITO_P06_RF1_DIR", "./work/oof_p06_clean_v1/rf1_slices"))
D10 = Path(os.environ.get("AVITO_LEGACY_STREAMS_DIR", "./work/legacy_streams"))

STREAMS = [
    # (name, is_p06, oof_rf1, val_G, val_Preal, val_P, test)
    ("P1_UF2PF", True,
     P06_RF1 / "p1_uf2pf_oof_rf1.npy", P06_RF1 / "p1_uf2pf_val_G.npy",
     P06_RF1 / "p1_uf2pf_val_PrealOLD.npy", P06_RF1 / "p1_uf2pf_val_P.npy", P06_RF1 / "p1_uf2pf_test.npy"),
    ("P2_SLOTSUB", True,
     P06_RF1 / "p2_i02v2_slotsub_oof_rf1.npy", P06_RF1 / "p2_i02v2_slotsub_val_G.npy",
     P06_RF1 / "p2_i02v2_slotsub_val_PrealOLD.npy", P06_RF1 / "p2_i02v2_slotsub_val_P.npy", P06_RF1 / "p2_i02v2_slotsub_test.npy"),
    ("P3_DIFF", True,
     P06_RF1 / "p3_diff_oof_rf1.npy", P06_RF1 / "p3_diff_val_G.npy",
     P06_RF1 / "p3_diff_val_PrealOLD.npy", P06_RF1 / "p3_diff_val_P.npy", P06_RF1 / "p3_diff_test.npy"),
    ("P4_JOINT", True,
     P06_RF1 / "p4_stab_joint_oof_rf1.npy", P06_RF1 / "p4_stab_joint_val_G.npy",
     P06_RF1 / "p4_stab_joint_val_PrealOLD.npy", P06_RF1 / "p4_stab_joint_val_P.npy", P06_RF1 / "p4_stab_joint_test.npy"),
    ("TABM_WIDE", False,
     D10 / "streamB_r55_wide_seqar/s_tabm_wide_4s_oof_rf1.npy",
     D10 / "streamB_r55_wide_seqar/family_avg/nn_TABM_PLR_V45_WIDE_4SG_val.npy",
     D10 / "streamB_r55_wide_seqar/family_avg/nn_TABM_PLR_V45_WIDE_4SPreal_val.npy",
     D10 / "streamB_r55_wide_seqar/family_avg/nn_TABM_PLR_V45_WIDE_4SP_val.npy",
     D10 / "streamB_r55_wide_seqar/family_avg/nn_TABM_PLR_V45_WIDE_4S_test_last.npy"),
    ("TABM_SEQAR", False,
     D10 / "streamB_r5_ab/clean_6s/s_tabm_prv10_oof_rf1.npy",
     D10 / "streamB_r5_ab/clean_6s/family_avg/nn_TABM_PLR_V45_SEQAR_6SG_val.npy",
     D10 / "streamB_r5_ab/clean_6s/family_avg/nn_TABM_PLR_V45_SEQAR_6SPreal_val.npy",
     D10 / "streamB_r5_ab/clean_6s/family_avg/nn_TABM_PLR_V45_SEQAR_6SP_val.npy",
     D10 / "streamB_r5_ab/clean_6s/family_avg/nn_TABM_PLR_V45_SEQAR_6S_test_last.npy"),
    ("REALMLP", False,
     D10 / "streamB_r3/realmlp_dcn_v1/s_realmlp_prv10_oof_rf1.npy",
     D10 / "streamB_r3/realmlp_dcn_v1/family_avg/nn_REALMLP_PRV10_OOF4G_val.npy",
     D10 / "streamB_r3/realmlp_dcn_v1/family_avg/nn_REALMLP_PRV10_OOF4Preal_val.npy",
     D10 / "streamB_r3/realmlp_dcn_v1/family_avg/nn_REALMLP_PRV10_OOF4P_val.npy",
     D10 / "streamB_r3/realmlp_dcn_v1/family_avg/nn_REALMLP_PRV10_OOF4_test_last.npy"),
    ("RF1_LGB_CE", False,
     D10 / "streamB_rf1_xgb_lgb_v2_794c/merged_engines/s_w2_rf1_lgb_et_ce_oof_rf1.npy",
     D10 / "streamB_rf1_xgb_lgb_v2_794c/merged_engines/s_w2_rf1_lgb_et_ceG_val.npy",
     D10 / "streamB_rf1_xgb_lgb_v2_794c/merged_engines/s_w2_rf1_lgb_et_cePreal_val.npy",
     D10 / "streamB_rf1_xgb_lgb_v2_794c/merged_engines/s_w2_rf1_lgb_et_ceP_val.npy",
     D10 / "streamB_rf1_xgb_lgb_v2_794c/merged_engines/s_w2_rf1_lgb_et_ce_test.npy"),
    ("RF1_CB_QSM", False,
     D10 / "streamB_rf1_cb_qsm_v2_790c/family_avg/s_rf1_gbdt_ens_oof_rf1.npy",
     D10 / "streamB_rf1_cb_qsm_v2_790c/family_avg/s_rf1_gbdt_ensG_val.npy",
     D10 / "streamB_rf1_cb_qsm_v2_790c/family_avg/s_rf1_gbdt_ensPreal_val.npy",
     D10 / "streamB_rf1_cb_qsm_v2_790c/family_avg/s_rf1_gbdt_ensP_val.npy",
     D10 / "streamB_rf1_cb_qsm_v2_790c/family_avg/s_rf1_gbdt_ens_test.npy"),
    ("RF1_XGB_LGB", False,
     D10 / "streamB_rf1_xgb_lgb_v2_794c/family_avg/s_rf1_gbdt_ens_oof_rf1.npy",
     D10 / "streamB_rf1_xgb_lgb_v2_794c/family_avg/s_rf1_gbdt_ensG_val.npy",
     D10 / "streamB_rf1_xgb_lgb_v2_794c/family_avg/s_rf1_gbdt_ensPreal_val.npy",
     D10 / "streamB_rf1_xgb_lgb_v2_794c/family_avg/s_rf1_gbdt_ensP_val.npy",
     D10 / "streamB_rf1_xgb_lgb_v2_794c/family_avg/s_rf1_gbdt_ens_test.npy"),
]


@njit(parallel=True, cache=False)
def extract_rows_numba(src: np.ndarray, src_off: np.ndarray, fids: np.ndarray, dst_off: np.ndarray) -> np.ndarray:
    out = np.empty(int(dst_off[-1]), dtype=src.dtype)
    for k in prange(len(fids)):
        f = int(fids[k])
        sa, sb = int(src_off[f]), int(src_off[f + 1])
        da = int(dst_off[k])
        for j in range(sb - sa):
            out[da + j] = src[sa + j]
    return out


@njit(parallel=True, cache=False)
def listwise_nll_grad(X: np.ndarray, b: np.ndarray, y: np.ndarray, off: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray]:
    """Exact listwise softmax NLL + gradient on (N, D) design matrix X with fixed baseline b."""
    n_f = len(off) - 1
    d = X.shape[1]
    loss_f = np.zeros(n_f, dtype=np.float64)
    grad_f = np.zeros((n_f, d), dtype=np.float64)
    for f in prange(n_f):
        a, e = int(off[f]), int(off[f + 1])
        m = e - a
        if m <= 1:
            continue
        kpos = 0
        for i in range(a, e):
            if y[i] > 0:
                kpos += 1
        if kpos == 0:
            continue
        zmax = -1e30
        zs = np.empty(m, dtype=np.float64)
        for j in range(m):
            i = a + j
            v = float(b[i])
            for c in range(d):
                v += float(X[i, c]) * w[c]
            zs[j] = v
            if v > zmax:
                zmax = v
        se = 0.0
        for j in range(m):
            se += np.exp(zs[j] - zmax)
        lse = zmax + np.log(se)
        inv_se = 1.0 / se
        inv_k = 1.0 / kpos
        lf = 0.0
        for j in range(m):
            i = a + j
            p = np.exp(zs[j] - zmax) * inv_se
            yi = 1.0 if y[i] > 0 else 0.0
            if yi > 0.0:
                lf -= (zs[j] - lse) * inv_k
            diff = p - yi * inv_k
            for c in range(d):
                grad_f[f, c] += diff * float(X[i, c])
        loss_f[f] = lf
    g_out = np.zeros(d, dtype=np.float64)
    inv_n = 1.0 / max(n_f, 1)
    for f in range(n_f):
        for c in range(d):
            g_out[c] += grad_f[f, c]
    for c in range(d):
        g_out[c] *= inv_n
    return float(loss_f.mean()), g_out


def build_cold_safe_design(C: np.ndarray, warm: np.ndarray, is_p06_mask: np.ndarray) -> np.ndarray:
    """Design matrix (N, K_p06 + K_all + 1):
    - cols [0..K_p06):       cold-only P06 pillars = C[:, p06] * (1 - warm)
    - cols [K_p06..K_p06+K): warm-only ALL streams = C[:, all] * warm
    - col  [-1]:             cold scalar offset    = (1 - warm)  (aligns warm/cold scale inside mixed feeds!)
    """
    n, k = C.shape
    kp = int(is_p06_mask.sum())
    w_f = warm.astype(np.float32)
    c_f = (1.0 - w_f)
    X = np.empty((n, kp + k + 1), dtype=np.float32)
    X[:, :kp] = C[:, is_p06_mask] * c_f[:, None]
    X[:, kp : kp + k] = C * w_f[:, None]
    X[:, -1] = c_f
    return X


def main() -> None:
    t0 = time.time()
    spec = importlib.util.spec_from_file_location("s15", str(Path(__file__).resolve().parent / "train_s15_v4_clean.py"))
    S15 = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(S15)

    rf1_fids = np.load(P06_RF1 / "rf1_fids.npy").astype(np.int64)
    st_tr = SplitStore(os.environ.get("AVITO_CACHE_DIR", "./cache"), os.environ.get("AVITO_RAW_DIR", "./competition"), "train")
    sv = SplitStore(os.environ.get("AVITO_CACHE_DIR", "./cache"), os.environ.get("AVITO_RAW_DIR", "./competition"), "val")
    st = SplitStore(os.environ.get("AVITO_CACHE_DIR", "./cache"), os.environ.get("AVITO_RAW_DIR", "./competition"), "test")
    try:
        m_rf1 = st_tr.M[rf1_fids].astype(np.int64)
        off_rf1 = np.concatenate([[0], np.cumsum(m_rf1)])
        n_rows_rf1 = int(off_rf1[-1])
        uid_tr = np.asarray(st_tr.col("user_id"), dtype=np.int64)
        fid_all = np.arange(len(uid_tr), dtype=np.int64)
        eff_uid = np.where(uid_tr > 0, uid_tr, -fid_all - 1)
        q4_all = S15.user_fold_q4(eff_uid)
        half_all = (q4_all >> 1).astype(np.int8)
        half_rf1 = half_all[rf1_fids]
        y_rf1 = extract_rows_numba(np.asarray(st_tr.col("c_target"), dtype=np.int8), st_tr.c_off, rf1_fids, off_rf1)
        pos_rf1 = extract_rows_numba(np.asarray(st_tr.col("c_pos"), dtype=np.int16), st_tr.c_off, rf1_fids, off_rf1)
        cat_rf1 = extract_rows_numba(np.asarray(st_tr.col("c_cat"), dtype=np.int8), st_tr.c_off, rf1_fids, off_rf1)

        # 1. Strictly-causal other-half-fold is_warm_c on train rf==1 (ZERO f5n, ZERO self/same-user leak!)
        warm_cache = OUT_DIR / "tr_warm_c_otherhalf.npy"
        if warm_cache.is_file():
            tr_warm_c = np.load(warm_cache)
        else:
            print("Computing strictly-causal other-half-fold c_item sets from train...", flush=True)
            c_item_all = np.asarray(st_tr.col("c_item"), dtype=np.int32)
            row_half = np.repeat(half_all, st_tr.M.astype(np.int64))
            items_h0 = np.unique(c_item_all[row_half == 0])
            items_h1 = np.unique(c_item_all[row_half == 1])
            del row_half
            c_item_rf1 = extract_rows_numba(c_item_all, st_tr.c_off, rf1_fids, off_rf1)
            rf1_row_half = np.repeat(half_rf1, m_rf1)
            tr_warm_c = np.zeros(n_rows_rf1, dtype=np.uint8)
            m0 = rf1_row_half == 0
            m1 = ~m0
            # Fold 0 checked STRICTLY against Fold 1 items; Fold 1 checked STRICTLY against Fold 0 items!
            tr_warm_c[m0] = np.isin(c_item_rf1[m0], items_h1).astype(np.uint8)
            tr_warm_c[m1] = np.isin(c_item_rf1[m1], items_h0).astype(np.uint8)
            np.save(warm_cache, tr_warm_c)
            del items_h0, items_h1, c_item_rf1, rf1_row_half
        print(f"tr_warm_c (other-half-fold) coverage: {100.0*tr_warm_c.mean():.2f}% (fold0={100*tr_warm_c[np.repeat(half_rf1==0, m_rf1)].mean():.2f}%, fold1={100*tr_warm_c[np.repeat(half_rf1==1, m_rf1)].mean():.2f}%)", flush=True)

        wm = np.load(WARM_NPZ)
        va_warm_c = wm["va_warm_c"].astype(np.uint8)
        te_warm_c = wm["te_warm_c"].astype(np.uint8)
        print(f"va_warm_c={100*va_warm_c.mean():.2f}% | te_warm_c={100*te_warm_c.mean():.2f}%", flush=True)

        # Real frozen UPE baseline for train rf==1
        upe = S15.PosOnlyFrozenUPE(UPE_NPZ, require_real=True)
        b_rf1 = upe.lookup(pos_rf1, M_row=np.repeat(m_rf1, m_rf1), cat=cat_rf1).astype(np.float32)

        # Load & RMS-normalize all 10 streams
        K = len(STREAMS)
        is_p06_mask = np.array([s[1] for s in STREAMS], dtype=bool)
        C_tr = np.empty((n_rows_rf1, K), dtype=np.float32)
        C_va = {r: np.empty((sv.c_off[-1], K), dtype=np.float32) for r in ("G", "PrealOLD", "P")}
        C_te = np.empty((st.c_off[-1], K), dtype=np.float32)
        for j, (nm, _, p_oof, p_g, p_pr, p_p, p_te) in enumerate(STREAMS):
            tr_raw = np.load(p_oof, mmap_mode="r").reshape(-1)
            c_t, rms = S15.rms_normalize_stream(tr_raw, off_rf1, rms_scale_fixed=None)
            C_tr[:, j] = c_t
            for r, fp in (("G", p_g), ("PrealOLD", p_pr), ("P", p_p)):
                C_va[r][:, j], _ = S15.rms_normalize_stream(np.load(fp).reshape(-1), sv.c_off, rms_scale_fixed=rms)
            C_te[:, j], _ = S15.rms_normalize_stream(np.load(p_te).reshape(-1), st.c_off, rms_scale_fixed=rms)
            nd_s = S15.ndcg_pessimistic_groups(y_rf1, c_t, off_rf1)
            print(f"  Stream {j:2d} {nm:12s} | OOF_rf1={nd_s.mean():.5f} | rms={rms:.4f}", flush=True)

        # Verify TabM - P06 cold vs warm gap on train rf==1!
        click_warm_tr = np.zeros(len(rf1_fids), dtype=bool)
        for f in range(len(rf1_fids)):
            a, e = int(off_rf1[f]), int(off_rf1[f + 1])
            for i in range(a, e):
                if y_rf1[i] > 0 and tr_warm_c[i] > 0:
                    click_warm_tr[f] = True
                    break
        p06_avg_tr = C_tr[:, :4].mean(axis=1)
        tabm_avg_tr = C_tr[:, 4:6].mean(axis=1)
        nd_p06_tr = S15.ndcg_pessimistic_groups(y_rf1, p06_avg_tr, off_rf1)
        nd_tabm_tr = S15.ndcg_pessimistic_groups(y_rf1, tabm_avg_tr, off_rf1)
        print(f"\n=== TRAIN rf==1 COLD/WARM DIAGNOSTIC (n_warm={int(click_warm_tr.sum())}, n_cold={int((~click_warm_tr).sum())}) ===")
        print(f"  P06_AVG : all={nd_p06_tr.mean():.5f} | warm={nd_p06_tr[click_warm_tr].mean():.5f} | cold={nd_p06_tr[~click_warm_tr].mean():.5f}")
        print(f"  TABM_AVG: all={nd_tabm_tr.mean():.5f} | warm={nd_tabm_tr[click_warm_tr].mean():.5f} | cold={nd_tabm_tr[~click_warm_tr].mean():.5f}")
        print(f"  TABM - P06: warm={(nd_tabm_tr[click_warm_tr].mean()-nd_p06_tr[click_warm_tr].mean())*1e5:+.1f}u | cold={(nd_tabm_tr[~click_warm_tr].mean()-nd_p06_tr[~click_warm_tr].mean())*1e5:+.1f}u", flush=True)

        # Fit 2-fold SplitMix64: L0_GLOBAL (10 streams) vs L1_COLD_SAFE (4 P06 on cold + 10 on warm + b_cold)
        oof_l0 = np.empty(n_rows_rf1, dtype=np.float32)
        oof_l1 = np.empty(n_rows_rf1, dtype=np.float32)
        va_l0 = {r: np.zeros(sv.c_off[-1], dtype=np.float64) for r in ("G", "PrealOLD", "P")}
        va_l1 = {r: np.zeros(sv.c_off[-1], dtype=np.float64) for r in ("G", "PrealOLD", "P")}
        te_l0 = np.zeros(st.c_off[-1], dtype=np.float64)
        te_l1 = np.zeros(st.c_off[-1], dtype=np.float64)

        X_va_l1 = {r: build_cold_safe_design(C_va[r], va_warm_c, is_p06_mask) for r in ("G", "PrealOLD", "P")}
        X_te_l1 = build_cold_safe_design(C_te, te_warm_c, is_p06_mask)

        w_l0_list, w_l1_list = [], []
        for kfold in (0, 1):
            f_tr = np.flatnonzero(half_rf1 != kfold)
            f_va = np.flatnonzero(half_rf1 == kfold)
            off_ktr = np.concatenate([[0], np.cumsum(m_rf1[f_tr])])
            off_kva = np.concatenate([[0], np.cumsum(m_rf1[f_va])])
            # Row masks
            r_tr = np.repeat(half_rf1 != kfold, m_rf1)
            r_va = ~r_tr

            # L0 global 10-stream non-neg
            X0_tr = np.ascontiguousarray(C_tr[r_tr])
            b_ktr = np.ascontiguousarray(b_rf1[r_tr])
            y_ktr = np.ascontiguousarray(y_rf1[r_tr])
            res0 = minimize(
                lambda w: listwise_nll_grad(X0_tr, b_ktr, y_ktr, off_ktr, w),
                np.full(K, 1.0 / K),
                jac=True,
                method="L-BFGS-B",
                bounds=[(0.0, 4.0)] * K,
                options={"maxiter": 60, "ftol": 1e-7},
            )
            w0 = res0.x.astype(np.float64)
            w_l0_list.append(w0)
            oof_l0[r_va] = (C_tr[r_va] @ w0).astype(np.float32)
            for r in ("G", "PrealOLD", "P"):
                va_l0[r] += 0.5 * (C_va[r] @ w0)
            te_l0 += 0.5 * (C_te @ w0)
            del X0_tr

            # L1 cold-safe: 4 P06 on cold + 10 on warm + free b_cold scalar!
            X1_tr = build_cold_safe_design(C_tr[r_tr], tr_warm_c[r_tr], is_p06_mask)
            d1 = X1_tr.shape[1]
            bnds1 = [(0.0, 4.0)] * (d1 - 1) + [(-1.5, 1.5)]
            x0_1 = np.concatenate([np.full(4, 0.25), w0, [0.0]])
            res1 = minimize(
                lambda w: listwise_nll_grad(X1_tr, b_ktr, y_ktr, off_ktr, w),
                x0_1,
                jac=True,
                method="L-BFGS-B",
                bounds=bnds1,
                options={"maxiter": 80, "ftol": 1e-7},
            )
            w1 = res1.x.astype(np.float64)
            w_l1_list.append(w1)
            X1_va = build_cold_safe_design(C_tr[r_va], tr_warm_c[r_va], is_p06_mask)
            oof_l1[r_va] = (X1_va @ w1).astype(np.float32)
            for r in ("G", "PrealOLD", "P"):
                va_l1[r] += 0.5 * (X_va_l1[r] @ w1)
            te_l1 += 0.5 * (X_te_l1 @ w1)
            del X1_tr, X1_va
            print(f"  Fold {kfold} L0 loss={res0.fun:.5f} | L1 loss={res1.fun:.5f} (b_cold={w1[-1]:+.4f})", flush=True)

        w0_avg = np.mean(w_l0_list, axis=0)
        w1_avg = np.mean(w_l1_list, axis=0)
        print("\nL0 weights (10 streams):", {STREAMS[i][0]: round(float(w0_avg[i]), 3) for i in range(K)})
        print("L1 COLD weights (4 P06):", {STREAMS[i][0]: round(float(w1_avg[i]), 3) for i in range(4)}, "b_cold=", round(float(w1_avg[-1]), 4))
        print("L1 WARM weights (10 st):", {STREAMS[i][0]: round(float(w1_avg[4 + i]), 3) for i in range(K)})

        # Save L1 OOF & val/test for Step 2+3!
        np.save(OUT_DIR / "l1_cold_safe_oof_rf1.npy", oof_l1)
        for r in ("G", "PrealOLD", "P"):
            np.save(OUT_DIR / f"l1_cold_safe_val_{r}.npy", va_l1[r].astype(np.float32))
        np.save(OUT_DIR / "l1_cold_safe_test.npy", te_l1.astype(np.float32))

        # Optional post-training comparison scorecard against legacy reference baselines
        d15_base = Path(os.environ.get("AVITO_S15_BASE_DIR", "./work/s15_d15_v4_clean/family_avg"))
        p06_dir = Path(os.environ.get("AVITO_P06_DIR", "./work/oof_p06_clean_v1"))
        f5v_path = Path(os.environ.get("AVITO_CAUSAL_DIR", "./cache_causal")) / "gap14/val/f5r.npy"
        f5t_path = Path(os.environ.get("AVITO_CAUSAL_DIR", "./cache_causal")) / "test/f5r.npy"
        d12_g_path = Path(os.environ.get("AVITO_WORK_DIR", "./work")) / "d12s4_G.npy"
        d12_t_path = Path(os.environ.get("AVITO_WORK_DIR", "./work")) / "d12s4_test.npy"
        have_ref = (
            (d15_base / "s_stage15_ens_oof_rf1.npy").is_file()
            and (p06_dir / "p06_clean_v3_val_G.npy").is_file()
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
            print("\n=== STEP 1 VALIDATION SUMMARY (optional legacy comparison files not present) ===", flush=True)
            for nm, oof_s, va_d in [("L0_GLOBAL_10S", oof_l0, va_l0), ("L1_COLD_SAFE", oof_l1, va_l1)]:
                ndo = S15.ndcg_pessimistic_groups(y_rf1, oof_s, off_rf1)
                parts = []
                for r in ("G", "PrealOLD", "P"):
                    nd = ndcg_per_feed(ctx.y, va_d[r], sv.c_off, mode="pessimistic", ctx=ctx)
                    _, nc = fit_cal_nll(va_d[r], ctx.y, sv.c_off, cm, ctx=ctx)
                    parts.append(f"{r}:{nd[cm].mean():.5f}(nll={nc:.5f})")
                print(f"{nm:14s} | OOF={ndo.mean():.5f} | " + " | ".join(parts), flush=True)
            print(f"Elapsed: {time.time() - t0:.1f}s", flush=True)
            return

        va_cat = np.asarray(sv.col("c_cat"), dtype=np.int8)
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

        d15_oof = np.load(d15_base / "s_stage15_ens_oof_rf1.npy")
        d15_va = {r: np.load(d15_base / f"s_stage15_ens{suf}.npy") for r, suf in (("G", "G_val"), ("PrealOLD", "Preal_val"), ("P", "P_val"))}
        d15_te = np.load(d15_base / "s_stage15_ens_test.npy")
        p06_va = {r: np.load(str(p06_dir / f"p06_clean_v3_val_{r}.npy")) for r in ("G", "PrealOLD", "P")}
        p06_te = np.load(str(p06_dir / "p06_clean_v3_test.npy"))

        def cat_miss_pct(sc: np.ndarray) -> float:
            misses = 0
            tot = 0
            for f in np.flatnonzero(cm):
                a, e = int(sv.c_off[f]), int(sv.c_off[f + 1])
                top = a + int(np.argmax(sc[a:e]))
                if ctx.y[top] > 0:
                    continue
                tot += 1
                pos_cats = va_cat[a:e][ctx.y[a:e] > 0]
                if va_cat[top] not in pos_cats:
                    misses += 1
            return 100.0 * misses / max(tot, 1)

        nd_d15_oof = S15.ndcg_pessimistic_groups(y_rf1, d15_oof, off_rf1)
        nd_d15_va = {r: ndcg_per_feed(ctx.y, d15_va[r], sv.c_off, mode="pessimistic", ctx=ctx) for r in ("G", "PrealOLD", "P")}

        print("\n=== STEP 1 SCORECARD (deltas vs D15_ENS!) ===", flush=True)
        for nm, oof_s, va_d, te_s in [
            ("P06_SUP (ref)", p06_avg_tr, p06_va, p06_te),
            ("D15_ENS (ref)", d15_oof, d15_va, d15_te),
            ("L0_GLOBAL_10S", oof_l0, va_l0, te_l0),
            ("L1_COLD_SAFE", oof_l1, va_l1, te_l1),
        ]:
            ndo = S15.ndcg_pessimistic_groups(y_rf1, oof_s, off_rf1)
            doof = (ndo.mean() - nd_d15_oof.mean()) * 1e5
            sh = S15.compute_df5n_shift_report(va_d["G"], te_s, hf_v, hf_t, cm, sv.M, st.M, st.col("ts"), d12_g, d12_t)
            parts = []
            for r in ("G", "PrealOLD", "P"):
                nd = ndcg_per_feed(ctx.y, va_d[r], sv.c_off, mode="pessimistic", ctx=ctx)
                _, nc = fit_cal_nll(va_d[r], ctx.y, sv.c_off, cm, ctx=ctx)
                dd = (nd - nd_d15_va[r]) * 1e5
                parts.append(f"{r}:{nd[cm].mean():.5f}({dd[cm].mean():+5.1f}u[w={dd[m_warm].mean():+4.0f}/c={dd[m_cold].mean():+4.0f}] nll={nc:.5f})")
            print(f"{nm:14s} | OOF={ndo.mean():.5f}({doof:+5.1f}u) | catMiss={cat_miss_pct(va_d['G']):.2f}% | rDf={sh['rDf5n1_PUB']:+.4f}/{sh['rDf5n2_PUB']:+.4f} | " + " | ".join(parts), flush=True)
        print(f"Elapsed: {time.time() - t0:.1f}s", flush=True)
    finally:
        st_tr.close()
        sv.close()
        st.close()


if __name__ == "__main__":
    main()
