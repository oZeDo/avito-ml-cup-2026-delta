"""S15_V4_CAT (CPU LightGBM, < 6 GB peak RAM):
Controlled 2-fold SplitMix64 Stage-1.5 residual stacker testing:
  (a) Cold-safe Pure Mean-Zero Warm-Residual base (L1_MZWR: ZERO 1/sd blowup, ZERO b_cold step bias,
      ZERO raw is_warm_c split leak!) + warm-gated legacy deltas.
  (b) Cross-stream category-marginal contrasts (cat_prob_mass, cat_max_vs_feed_max,
      cat_log_lift, cat_within_share, top2_cat_mass_gap, cat_rank_of_max, cat_entropy_feed,
      P1..P4 category consensus/std, warm-gated TabM/GBDT category-mass disagreement)
      targeting the 54.2% wrong-category top-1 errors!
  (c) Exact controlled ablation: M0_NOCAT vs M1_WITHCAT (identical LightGBM idcg_ce listwise softmax
      residual on top of L1_MZWR + real PosOnlyFrozenUPE(upe_frozen_v1.npz)).
  (d) Full audit: OOF_rf1 (313,530 feeds) + VAL (G/PrealOLD/P, d0/d2, 3/3 calNLL, warm/cold, catMiss%, rDf5n)
      + direct residual r_tree_cat lift on A5_11FAM(BE) vs old r_warm_c(D15)!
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
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ranker_core"))
from ranker_core.core.metrics import FeedMetricContext, fit_cal_nll, ndcg_per_feed
from ranker_core.data.split import SplitStore, compute_clean_val_mask
from ranker_core.evaluation.ensemble import _infeed_center, _preserve_first_top1, _preserve_first_top1_detailed

sys.path.insert(0, str(Path(__file__).resolve().parent))
import s15_v4_cat_step1_linear as S1

OUT_DIR = S1.OUT_DIR


@njit(parallel=True, cache=False)
def mzwr_blend_numba(p: np.ndarray, q: np.ndarray, warm: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Pure Mean-Zero Warm Residual (MZWR):
    On cold rows: out[i] = p[i] (100% pure 4-pillar P06).
    On warm rows (when >=2 warm items in feed):
      out[i] = p[i] + ((q[i] - p[i]) - mean_{warm in f}(q - p))
    Zero 1/std blowup, zero warm-vs-cold mean shift, 100% invariant cold-vs-warm boundary!
    """
    n_f = len(off) - 1
    out = p.astype(np.float64).copy()
    for f in prange(n_f):
        a, e = int(off[f]), int(off[f + 1])
        nw = 0
        s_diff = 0.0
        for i in range(a, e):
            if warm[i] > 0:
                nw += 1
                s_diff += float(q[i]) - float(p[i])
        if nw < 2:
            continue
        mu_d = s_diff / nw
        for i in range(a, e):
            if warm[i] > 0:
                out[i] = float(p[i]) + (float(q[i]) - float(p[i]) - mu_d)
    return out


@njit(parallel=True, cache=False)
def warm_center_delta_numba(leg: np.ndarray, ref: np.ndarray, warm: np.ndarray, off: np.ndarray) -> np.ndarray:
    """Mean-zero warm-gated delta: 0.0 on cold rows, ((leg - ref) - mean_warm(leg - ref)) on warm rows."""
    n_f = len(off) - 1
    out = np.zeros(len(leg), dtype=np.float32)
    for f in prange(n_f):
        a, e = int(off[f]), int(off[f + 1])
        nw = 0
        sd = 0.0
        for i in range(a, e):
            if warm[i] > 0:
                nw += 1
                sd += float(leg[i]) - float(ref[i])
        if nw < 2:
            continue
        mu = sd / nw
        for i in range(a, e):
            if warm[i] > 0:
                out[i] = float(leg[i]) - float(ref[i]) - mu
    return out


@njit(parallel=True, cache=False)
def build_features_numba(
    base_sc: np.ndarray,      # (N,) float32 L1_MZWR
    C: np.ndarray,            # (N, 10) float32 RMS-normalized streams: 0..3=P1..P4, 4..5=TABM, 6=RMLP, 7..9=GBDT
    warm: np.ndarray,         # (N,) uint8 strictly causal is_warm_c (used ONLY to gate legacy contrasts, NEVER emitted raw!)
    c_cat: np.ndarray,        # (N,) int8 candidate category
    c_f: np.ndarray,          # (N, 5) float32 candidate f1..f5
    h_cat: np.ndarray,        # (H_tot,) int8 history categories
    off_c: np.ndarray,        # (F+1,) int64 candidate feed offsets
    off_h: np.ndarray,        # (F+1,) int64 history feed offsets
    include_cat: bool,        # False -> M0_NOCAT (38 cols); True -> M1_WITHCAT (64 cols)
) -> np.ndarray:
    """Fast permutation-equivariant feature matrix (ZERO f5n, ZERO raw is_warm_c step leak, ZERO tie leak)."""
    n_rows = len(base_sc)
    n_f = len(off_c) - 1
    n_cols = 64 if include_cat else 38
    X = np.zeros((n_rows, n_cols), dtype=np.float32)

    for f in prange(n_f):
        a = int(off_c[f])
        e = int(off_c[f + 1])
        m = e - a
        if m <= 0:
            continue
        ha = int(off_h[f])
        he = int(off_h[f + 1])
        h_len = he - ha

        # Category counts in feed & history (Avito categories in 0..63)
        cat_cnt = np.zeros(64, dtype=np.int32)
        h_cat_cnt = np.zeros(64, dtype=np.int32)
        for i in range(a, e):
            ci = int(c_cat[i])
            if 0 <= ci < 64:
                cat_cnt[ci] += 1
        for i in range(ha, he):
            ci = int(h_cat[i])
            if 0 <= ci < 64:
                h_cat_cnt[ci] += 1

        # Warm count & warm-centered legacy deltas (ZERO cold contamination!)
        nw = 0
        sd_tw = 0.0
        sd_ts = 0.0
        sd_rm = 0.0
        sd_gb = 0.0
        for i in range(a, e):
            if warm[i] > 0:
                nw += 1
                pavg = 0.25 * (float(C[i, 0]) + float(C[i, 1]) + float(C[i, 2]) + float(C[i, 3]))
                sd_tw += float(C[i, 4]) - pavg
                sd_ts += float(C[i, 5]) - pavg
                sd_rm += float(C[i, 6]) - pavg
                sd_gb += (float(C[i, 7]) + float(C[i, 8]) + float(C[i, 9])) / 3.0 - pavg
        mu_tw = sd_tw / nw if nw >= 2 else 0.0
        mu_ts = sd_ts / nw if nw >= 2 else 0.0
        mu_rm = sd_rm / nw if nw >= 2 else 0.0
        mu_gb = sd_gb / nw if nw >= 2 else 0.0

        # Prepare 7 clean views per item in feed:
        # 0: base_sc, 1..4: P1..P4, 5: TABM_warm_eff (=pavg + warm_centered_tabm_delta), 6: GBDT_warm_eff
        V = np.empty((m, 7), dtype=np.float64)
        for j in range(m):
            i = a + j
            p0, p1, p2, p3 = float(C[i, 0]), float(C[i, 1]), float(C[i, 2]), float(C[i, 3])
            pavg = 0.25 * (p0 + p1 + p2 + p3)
            V[j, 0] = float(base_sc[i])
            V[j, 1] = p0
            V[j, 2] = p1
            V[j, 3] = p2
            V[j, 4] = p3
            if nw >= 2 and warm[i] > 0:
                d_tabm = 0.5 * ((float(C[i, 4]) - pavg - mu_tw) + (float(C[i, 5]) - pavg - mu_ts))
                d_gbdt = ((float(C[i, 7]) + float(C[i, 8]) + float(C[i, 9])) / 3.0 - pavg - mu_gb)
                V[j, 5] = pavg + d_tabm
                V[j, 6] = pavg + d_gbdt
            else:
                V[j, 5] = pavg
                V[j, 6] = pavg

        # Per-view stats: mean, std, top1, top2, top1_cnt, softmax probs, cat_prob_mass, cat_max
        probs = np.empty((m, 7), dtype=np.float64)
        cat_mass = np.zeros((64, 7), dtype=np.float64)
        cat_max = np.full((64, 7), -1e30, dtype=np.float64)
        v_mu = np.zeros(7, dtype=np.float64)
        v_sd = np.ones(7, dtype=np.float64)
        v_top1 = np.full(7, -1e30, dtype=np.float64)
        v_top2 = np.full(7, -1e30, dtype=np.float64)
        v_top1_cnt = np.zeros(7, dtype=np.int32)
        v_top1_cat = np.full(7, -1, dtype=np.int32)

        for k in range(7):
            mu = 0.0
            t1 = -1e30
            t2 = -1e30
            t1c = 0
            t1_cat = -1
            for j in range(m):
                val = V[j, k]
                mu += val
                if val > t1:
                    t2 = t1
                    t1 = val
                    t1c = 1
                    t1_cat = int(c_cat[a + j])
                elif val == t1:
                    t1c += 1
                    t2 = val
                elif val > t2:
                    t2 = val
            mu /= m
            var = 0.0
            se = 0.0
            for j in range(m):
                d = V[j, k] - mu
                var += d * d
                se += math.exp(V[j, k] - t1)
            sd = math.sqrt(var / m)
            v_mu[k] = mu
            v_sd[k] = sd if sd > 1e-4 else 1e-4
            v_top1[k] = t1
            v_top2[k] = t2 if m > 1 else t1
            v_top1_cnt[k] = t1c
            v_top1_cat[k] = t1_cat
            inv_se = 1.0 / max(se, 1e-30)
            for j in range(m):
                pr = math.exp(V[j, k] - t1) * inv_se
                probs[j, k] = pr
                ci = int(c_cat[a + j])
                if 0 <= ci < 64:
                    cat_mass[ci, k] += pr
                    if V[j, k] > cat_max[ci, k]:
                        cat_max[ci, k] = V[j, k]

        # Base c_f z-scores (f1 & f5 only, strictly exogenous!)
        f1_mu = 0.0
        f5_mu = 0.0
        for j in range(m):
            f1_mu += float(c_f[a + j, 0])
            f5_mu += float(c_f[a + j, 4])
        f1_mu /= m
        f5_mu /= m
        f1_v = 0.0
        f5_v = 0.0
        for j in range(m):
            d1 = float(c_f[a + j, 0]) - f1_mu
            d5 = float(c_f[a + j, 4]) - f5_mu
            f1_v += d1 * d1
            f5_v += d5 * d5
        f1_sd = math.sqrt(f1_v / m)
        f5_sd = math.sqrt(f5_v / m)
        if f1_sd < 1e-4:
            f1_sd = 1e-4
        if f5_sd < 1e-4:
            f5_sd = 1e-4

        log_m = math.log(float(m) + 1.0)
        log_h = math.log(float(h_len) + 1.0)
        is_h0 = 1.0 if h_len == 0 else 0.0

        # Precompute category-level rankings & entropy for include_cat
        cat_ent_base = 0.0
        best_cm1 = -1.0
        best_cm2 = -1.0
        best_cm1_id = -1
        n_dist_cat = 0
        if include_cat:
            for c in range(64):
                if cat_cnt[c] > 0:
                    n_dist_cat += 1
                    pm = cat_mass[c, 0]
                    if pm > 1e-12:
                        cat_ent_base -= pm * math.log(pm)
                    if pm > best_cm1:
                        best_cm2 = best_cm1
                        best_cm1 = pm
                        best_cm1_id = c
                    elif pm > best_cm2:
                        best_cm2 = pm

        for j in range(m):
            i = a + j
            ci = int(c_cat[i])
            c_ok = (0 <= ci < 64)
            # --- BLOCK 0: Core Base + 4 P06 Pillars + Warm-Gated Legacy Deltas (cols 0..37, 38 cols) ---
            # 0..4: base_sc contrasts
            v0 = V[j, 0]
            r0 = v_top2[0] if (v0 == v_top1[0] and v_top1_cnt[0] == 1) else v_top1[0]
            X[i, 0] = v0
            X[i, 1] = (v0 - v_mu[0]) / v_sd[0]
            X[i, 2] = v0 - v_top1[0]
            X[i, 3] = v0 - r0
            X[i, 4] = probs[j, 0]
            X[i, 5] = v_sd[0]

            # 6..21: P1..P4 (4 pillars x 4 cols: z, gap1, loo1, prob)
            col = 6
            p_min = 1e30
            p_max = -1e30
            p_sum = 0.0
            p_sq = 0.0
            for pk in range(1, 5):
                vk = V[j, pk]
                zk = (vk - v_mu[pk]) / v_sd[pk]
                rk = v_top2[pk] if (vk == v_top1[pk] and v_top1_cnt[pk] == 1) else v_top1[pk]
                X[i, col] = zk
                X[i, col + 1] = vk - v_top1[pk]
                X[i, col + 2] = vk - rk
                X[i, col + 3] = probs[j, pk]
                col += 4
                p_sum += zk
                p_sq += zk * zk
                if zk < p_min:
                    p_min = zk
                if zk > p_max:
                    p_max = zk
            # 22..24: P1..P4 disagreement (std, span, P2_slotsub - P1_uf2pf)
            p_mean = 0.25 * p_sum
            X[i, 22] = math.sqrt(max(0.25 * p_sq - p_mean * p_mean, 0.0))
            X[i, 23] = p_max - p_min
            X[i, 24] = V[j, 2] - V[j, 1]  # P2_slotsub - P1_uf2pf
            X[i, 25] = V[j, 3] - V[j, 1]  # P3_diff - P1_uf2pf

            # 26..30: Warm-gated legacy paradigm contrasts (0.0 on cold -> ZERO cold bleed!)
            pavg = 0.25 * (V[j, 1] + V[j, 2] + V[j, 3] + V[j, 4])
            if nw >= 2 and warm[i] > 0:
                X[i, 26] = float(C[i, 4]) - pavg - mu_tw
                X[i, 27] = float(C[i, 5]) - pavg - mu_ts
                X[i, 28] = float(C[i, 6]) - pavg - mu_rm
                X[i, 29] = ((float(C[i, 7]) + float(C[i, 8]) + float(C[i, 9])) / 3.0) - pavg - mu_gb
                X[i, 30] = probs[j, 5] - 0.25 * (probs[j, 1] + probs[j, 2] + probs[j, 3] + probs[j, 4])
            else:
                X[i, 26] = 0.0
                X[i, 27] = 0.0
                X[i, 28] = 0.0
                X[i, 29] = 0.0
                X[i, 30] = 0.0

            # 31..37: Clean context (NO raw is_warm_c, NO f5n!)
            c_sh = (float(cat_cnt[ci]) / float(m)) if c_ok else 0.0
            h_cc = float(h_cat_cnt[ci]) if c_ok else 0.0
            h_sh = (h_cc / float(h_len)) if h_len > 0 else 0.0
            X[i, 31] = c_sh
            X[i, 32] = math.log(h_cc + 1.0)
            X[i, 33] = h_sh
            X[i, 34] = log_m
            X[i, 35] = log_h
            X[i, 36] = (float(c_f[i, 0]) - f1_mu) / f1_sd
            X[i, 37] = (float(c_f[i, 4]) - f5_mu) / f5_sd

            if not include_cat:
                continue

            # --- BLOCK 1: CROSS-STREAM CATEGORY-MARGINAL FEATURES (cols 38..63, 26 cols!) ---
            if c_ok and cat_cnt[ci] > 0:
                cm0 = cat_mass[ci, 0]
                cmax0 = cat_max[ci, 0]
                # 38..43: Base L1_MZWR category marginals
                X[i, 38] = cm0                                                    # cat_prob_mass
                X[i, 39] = cmax0 - v_top1[0]                                      # cat_max_vs_feed_max
                X[i, 40] = v0 - cmax0                                             # gap_samecat_max
                X[i, 41] = math.log(cm0 + 1e-6) - math.log(c_sh + 1e-6)           # cat_log_lift over candidate share
                X[i, 42] = probs[j, 0] / max(cm0, 1e-9)                           # cat_within_share
                other_best = best_cm2 if (ci == best_cm1_id) else best_cm1
                X[i, 43] = cm0 - max(other_best, 0.0)                             # top2_cat_mass_gap (>0 iff #1 cat!)

                # 44..45: Tie-symmetric normalized rank of category's max among distinct categories + feed cat entropy
                lt_c = 0
                eq_c = 0
                for c2 in range(64):
                    if cat_cnt[c2] > 0:
                        if cat_max[c2, 0] < cmax0:
                            lt_c += 1
                        elif cat_max[c2, 0] == cmax0:
                            eq_c += 1
                X[i, 44] = (lt_c + 0.5 * eq_c) / max(float(n_dist_cat), 1.0)      # cat_rank_of_max in (0,1)
                X[i, 45] = cat_ent_base                                           # feed category uncertainty H(cat)

                # 46..53: Cross-architecture P1..P4 category mass consensus & disagreement!
                pm_sum = 0.0
                pm_sq = 0.0
                pm_min = 1e30
                pm_max = -1e30
                mg_sum = 0.0
                mg_sq = 0.0
                p06_t1_agree = 0.0
                for pk in range(1, 5):
                    pmk = cat_mass[ci, pk]
                    mgk = cat_max[ci, pk] - v_top1[pk]
                    pm_sum += pmk
                    pm_sq += pmk * pmk
                    if pmk < pm_min:
                        pm_min = pmk
                    if pmk > pm_max:
                        pm_max = pmk
                    mg_sum += mgk
                    mg_sq += mgk * mgk
                    if v_top1_cat[pk] == ci:
                        p06_t1_agree += 0.25
                pm_mu = 0.25 * pm_sum
                mg_mu = 0.25 * mg_sum
                X[i, 46] = pm_mu                                                  # p06_cat_mass_mean
                X[i, 47] = math.sqrt(max(0.25 * pm_sq - pm_mu * pm_mu, 0.0))      # p06_cat_mass_std
                X[i, 48] = pm_min                                                 # p06_cat_mass_min
                X[i, 49] = pm_max                                                 # p06_cat_mass_max
                X[i, 50] = p06_t1_agree                                           # p06_frac_top1_same_cat
                X[i, 51] = mg_mu                                                  # p06_cat_maxgap_mean
                X[i, 52] = math.sqrt(max(0.25 * mg_sq - mg_mu * mg_mu, 0.0))      # p06_cat_maxgap_std
                X[i, 53] = cat_mass[ci, 2] - cat_mass[ci, 1]                      # P2_slotsub - P1_uf2pf cat mass

                # 54..59: Warm-gated cross-paradigm (TabM & GBDT vs P06) category-marginal disagreement!
                X[i, 54] = cat_mass[ci, 5] - pm_mu                                # tabm_m_p06_cat_mass (0 if cold feed!)
                X[i, 55] = cat_mass[ci, 6] - pm_mu                                # gbdt_m_p06_cat_mass
                X[i, 56] = (cat_max[ci, 5] - v_top1[5]) - mg_mu                   # tabm_m_p06_cat_maxgap
                X[i, 57] = (cat_max[ci, 6] - v_top1[6]) - mg_mu                   # gbdt_m_p06_cat_maxgap
                all_t1_ag = p06_t1_agree * 4.0 + (1.0 if v_top1_cat[5] == ci else 0.0) + (1.0 if v_top1_cat[6] == ci else 0.0)
                X[i, 58] = all_t1_ag / 6.0                                        # all_6_views_frac_top1_same_cat
                X[i, 59] = cat_mass[ci, 3] - cat_mass[ci, 1]                      # P3_diff - P1_uf2pf cat mass

                # 60..63: Category-History & Category-Competition Interactions!
                X[i, 60] = cm0 * h_sh                                             # cat_mass * user_hist_cat_share
                X[i, 61] = cm0 - h_sh                                             # cat_mass - user_hist_cat_share
                X[i, 62] = (v0 - cmax0) * cm0                                     # runner-up inside dominant cat!
                X[i, 63] = float(n_dist_cat) / max(float(m), 1.0)                 # feed category diversity ratio
    return X


FEATURE_NAMES_NOCAT = [
    "base_sc", "base_z", "base_gap1", "base_loo1", "base_prob", "base_fstd",
    "p1_z", "p1_gap1", "p1_loo1", "p1_prob",
    "p2_z", "p2_gap1", "p2_loo1", "p2_prob",
    "p3_z", "p3_gap1", "p3_loo1", "p3_prob",
    "p4_z", "p4_gap1", "p4_loo1", "p4_prob",
    "p06_z_std", "p06_z_span", "p2_m_p1", "p3_m_p1",
    "tabm_w_dw", "tabm_s_dw", "rmlp_dw", "gbdt_dw", "tabm_prob_dw",
    "c_cat_feed_share", "h_same_cat_logcnt", "h_same_cat_share", "feed_M_log", "feed_H_log", "f1_z", "f5_z",
]
FEATURE_NAMES_CAT = FEATURE_NAMES_NOCAT + [
    "cat_prob_mass", "cat_max_vs_feed_max", "gap_samecat_max", "cat_log_lift", "cat_within_share", "top2_cat_mass_gap",
    "cat_rank_of_max", "cat_entropy_feed",
    "p06_cat_mass_mean", "p06_cat_mass_std", "p06_cat_mass_min", "p06_cat_mass_max",
    "p06_frac_top1_same_cat", "p06_cat_maxgap_mean", "p06_cat_maxgap_std", "p2_m_p1_cat_mass",
    "tabm_m_p06_cat_mass", "gbdt_m_p06_cat_mass", "tabm_m_p06_cat_maxgap", "gbdt_m_p06_cat_maxgap",
    "all6_frac_top1_same_cat", "p3_m_p1_cat_mass",
    "cat_mass_x_h_cat_share", "cat_mass_m_h_cat_share", "gap_sc_x_cat_mass", "feed_cat_div_ratio",
]


def slice_feed_subset(arr_list, off_c, off_h, h_cat, fids_local):
    """Extract row slices for a subset of local feeds cleanly into compact contiguous arrays."""
    m_sub = (off_c[fids_local + 1] - off_c[fids_local]).astype(np.int64)
    off_c_sub = np.concatenate([[0], np.cumsum(m_sub)])
    h_sub = (off_h[fids_local + 1] - off_h[fids_local]).astype(np.int64)
    off_h_sub = np.concatenate([[0], np.cumsum(h_sub)])
    h_cat_sub = S1.extract_rows_numba(h_cat, off_h, fids_local, off_h_sub)
    out = []
    for a in arr_list:
        if a.ndim == 1:
            out.append(S1.extract_rows_numba(a, off_c, fids_local, off_c_sub))
        else:
            d = a.shape[1]
            res = np.empty((int(off_c_sub[-1]), d), dtype=a.dtype)
            for c in range(d):
                res[:, c] = S1.extract_rows_numba(np.ascontiguousarray(a[:, c]), off_c, fids_local, off_c_sub)
            out.append(res)
    return out, h_cat_sub, off_c_sub, off_h_sub


def train_lgb_idcg_ce_2fold(
    tag: str,
    include_cat: bool,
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
    """Strict 2-fold SplitMix64 LightGBM idcg_ce residual trainer (fits in < 6 GB peak RAM!)."""
    t0 = time.time()
    fnames = FEATURE_NAMES_CAT if include_cat else FEATURE_NAMES_NOCAT
    n_rows_rf1 = len(y_rf1)
    oof_res = np.zeros(n_rows_rf1, dtype=np.float32)
    va_res = {r: np.zeros(sv.c_off[-1], dtype=np.float64) for r in ("G", "PrealOLD", "P")}
    te_res = np.zeros(st.c_off[-1], dtype=np.float64)

    # Pre-build val & test feature matrices (small: 1.39M & 2.90M rows = ~0.35-0.7 GB!)
    X_va = {
        r: build_features_numba(base_va[r].astype(np.float32), C_va[r], va_warm_c, va_cat, va_cf, va_hcat, sv.c_off, sv.h_off, include_cat)
        for r in ("G", "PrealOLD", "P")
    }
    X_te = build_features_numba(base_te.astype(np.float32), C_te, te_warm_c, te_cat, te_cf, te_hcat, st.c_off, st.h_off, include_cat)

    imp_gain = np.zeros(len(fnames), dtype=np.float64)
    best_iters = []
    for kfold in (0, 1):
        # Strictly user-disjoint train / ES / outer-OOF splits!
        f_tr_all = np.flatnonzero(half_rf1 != kfold)
        f_fit = f_tr_all[~es_mask_rf1[f_tr_all]]
        f_es = f_tr_all[es_mask_rf1[f_tr_all]]
        f_oof = np.flatnonzero(half_rf1 == kfold)

        # Build FIT feature matrix (~14.2M rows -> ~3.6 GB float32 -> freed immediately after construct!)
        [b_fit, C_fit, w_fit, cat_fit, cf_fit, y_fit, upe_fit], hc_fit, oc_fit, oh_fit = slice_feed_subset(
            [base_oof, C_tr, tr_warm_c, cat_rf1, cf_rf1, y_rf1, b_rf1], off_rf1, off_h_rf1, h_cat_rf1, f_fit
        )
        X_fit = build_features_numba(b_fit, C_fit, w_fit, cat_fit, cf_fit, hc_fit, oc_fit, oh_fit, include_cat)
        init_fit = (b_fit.astype(np.float64) + upe_fit.astype(np.float64))
        fw_fit = np.ones(len(f_fit), dtype=np.float64)
        del C_fit, w_fit, cat_fit, cf_fit, hc_fit, oh_fit

        # Build ES feature matrix (~1.6M rows -> ~0.4 GB!)
        [b_es, C_es, w_es, cat_es, cf_es, y_es, upe_es], hc_es, oc_es, oh_es = slice_feed_subset(
            [base_oof, C_tr, tr_warm_c, cat_rf1, cf_rf1, y_rf1, b_rf1], off_rf1, off_h_rf1, h_cat_rf1, f_es
        )
        X_es = build_features_numba(b_es, C_es, w_es, cat_es, cf_es, hc_es, oc_es, oh_es, include_cat)
        init_es = (b_es.astype(np.float64) + upe_es.astype(np.float64))
        del C_es, w_es, cat_es, cf_es, hc_es, oh_es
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

        def fobj(preds: np.ndarray, dataset: lgb.Dataset):
            # LightGBM passes raw predictions EXCLUDING init_score in some versions, OR including?
            # Verify exact LightGBM contract: in lgb.train with init_score, preds passed to fobj & feval
            # ALREADY INCLUDES init_score (standard LightGBM behavior >= 3.0)!
            g, h = S15.idcg_ce_grad_hess(preds.astype(np.float64), y_fit_i8, oc_fit, fw_fit)
            return g, h

        def feval(preds: np.ndarray, dataset: lgb.Dataset):
            # Evaluate pure relevance NDCG (subtract upe_es from preds = b_es + f_tree!)
            rel_s = preds.astype(np.float64) - upe_es.astype(np.float64)
            nd = float(S15.ndcg_pessimistic_groups(y_es_i8, rel_s, oc_es).mean())
            return "ndcg_rel", nd, True

        params = {
            "boosting_type": "gbdt",
            "objective": fobj,
            "learning_rate": 0.04,
            "num_leaves": 63,
            "max_depth": 7,
            "min_data_in_leaf": 1500,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.80,
            "bagging_freq": 1,
            "lambda_l2": 20.0,
            "max_bin": 63,
            "num_threads": 16,
            "seed": 2026 + kfold * 101,
            "verbosity": -1,
            "force_col_wise": True,
        }
        bst = lgb.train(
            params,
            dtr,
            num_boost_round=500,
            valid_sets=[des],
            feval=feval,
            callbacks=[lgb.early_stopping(45, verbose=False), lgb.log_evaluation(100)],
        )
        bi = int(bst.best_iteration)
        best_iters.append(bi)
        imp_gain += bst.feature_importance(importance_type="gain") / 2.0
        print(f"  [{tag}] fold={kfold} best_iter={bi} es_ndcg={bst.best_score['valid_0']['ndcg_rel']:.5f} ({time.time()-t0:.1f}s)", flush=True)

        # Predict OOF in 4 chunks to keep peak RAM < 2 GB!
        chunks = np.array_split(f_oof, 4)
        for ch in chunks:
            [b_ch, C_ch, w_ch, cat_ch, cf_ch], hc_ch, oc_ch, oh_ch = slice_feed_subset(
                [base_oof, C_tr, tr_warm_c, cat_rf1, cf_rf1], off_rf1, off_h_rf1, h_cat_rf1, ch
            )
            X_ch = build_features_numba(b_ch, C_ch, w_ch, cat_ch, cf_ch, hc_ch, oc_ch, oh_ch, include_cat)
            p_ch = bst.predict(X_ch, num_iteration=bi).astype(np.float32)
            # Scatter back into oof_res
            for idx_k, f_loc in enumerate(ch):
                da, de = int(off_rf1[f_loc]), int(off_rf1[f_loc + 1])
                sa, se = int(oc_ch[idx_k]), int(oc_ch[idx_k + 1])
                oof_res[da:de] = p_ch[sa:se]
            del b_ch, C_ch, w_ch, cat_ch, cf_ch, hc_ch, X_ch, p_ch
            gc.collect()

        # Predict val & test pure residual f_tree(x)!
        for r in ("G", "PrealOLD", "P"):
            va_res[r] += 0.5 * bst.predict(X_va[r], num_iteration=bi)
        te_res += 0.5 * bst.predict(X_te, num_iteration=bi)

        del dtr, des, bst, b_fit, y_fit, upe_fit, init_fit, b_es, y_es, upe_es, init_es
        gc.collect()

    del X_va, X_te
    gc.collect()

    # Print Top-15 features by gain
    order = np.argsort(-imp_gain)[:15]
    print(f"  [{tag}] Top-15 features by gain (iters={best_iters}):")
    tot_g = max(imp_gain.sum(), 1e-9)
    for idx in order:
        print(f"    {fnames[idx]:26s}: {100.0 * imp_gain[idx] / tot_g:5.2f}%")

    # Save pure residual & full score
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
        half_rf1 = (S15.user_fold_q4(eff_uid) >> 1).astype(np.int8)[rf1_fids]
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

        # Load & RMS-normalize all 10 streams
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

        # Build clean L1_MZWR base (strictly 2-fold SplitMix64!)
        oof_p = np.empty(n_rows_rf1, dtype=np.float32)
        oof_q = np.empty(n_rows_rf1, dtype=np.float32)
        va_p = {r: np.zeros(sv.c_off[-1], dtype=np.float64) for r in ("G", "PrealOLD", "P")}
        va_q = {r: np.zeros(sv.c_off[-1], dtype=np.float64) for r in ("G", "PrealOLD", "P")}
        te_p = np.zeros(st.c_off[-1], dtype=np.float64)
        te_q = np.zeros(st.c_off[-1], dtype=np.float64)
        for kfold in (0, 1):
            f_tr = np.flatnonzero(half_rf1 != kfold)
            off_ktr = np.concatenate([[0], np.cumsum(m_rf1[f_tr])])
            r_tr = np.repeat(half_rf1 != kfold, m_rf1)
            r_va = ~r_tr
            b_ktr = np.ascontiguousarray(b_rf1[r_tr])
            y_ktr = np.ascontiguousarray(y_rf1[r_tr])
            wp = minimize(
                lambda w: S1.listwise_nll_grad(np.ascontiguousarray(C_tr[r_tr, :4]), b_ktr, y_ktr, off_ktr, w),
                np.full(4, 0.28), jac=True, method="L-BFGS-B", bounds=[(0.0, 4.0)] * 4, options={"maxiter": 60}
            ).x
            wq = minimize(
                lambda w: S1.listwise_nll_grad(np.ascontiguousarray(C_tr[r_tr]), b_ktr, y_ktr, off_ktr, w),
                np.full(K, 1.0 / K), jac=True, method="L-BFGS-B", bounds=[(0.0, 4.0)] * K, options={"maxiter": 60}
            ).x
            oof_p[r_va] = (C_tr[r_va, :4] @ wp).astype(np.float32)
            oof_q[r_va] = (C_tr[r_va] @ wq).astype(np.float32)
            for r in ("G", "PrealOLD", "P"):
                va_p[r] += 0.5 * (C_va[r][:, :4] @ wp)
                va_q[r] += 0.5 * (C_va[r] @ wq)
            te_p += 0.5 * (C_te[:, :4] @ wp)
            te_q += 0.5 * (C_te @ wq)

        base_oof = mzwr_blend_numba(oof_p, oof_q, tr_warm_c, off_rf1).astype(np.float32)
        base_va = {r: mzwr_blend_numba(va_p[r], va_q[r], va_warm_c, sv.c_off) for r in ("G", "PrealOLD", "P")}
        base_te = mzwr_blend_numba(te_p, te_q, te_warm_c, st.c_off)
        np.save(OUT_DIR / "l1_mzwr_oof_rf1.npy", base_oof)
        for r in ("G", "PrealOLD", "P"):
            np.save(OUT_DIR / f"l1_mzwr_val_{r}.npy", base_va[r].astype(np.float32))
        np.save(OUT_DIR / "l1_mzwr_test.npy", base_te.astype(np.float32))

        print(f"=== BASE L1_MZWR READY ({time.time()-t0:.1f}s), RUNNING M0_NOCAT & M1_WITHCAT ===", flush=True)
        res_m0_oof, res_m0_va, res_m0_te = train_lgb_idcg_ce_2fold(
            "m0_nocat", False, S15,
            base_oof, base_va, base_te, C_tr, C_va, C_te,
            tr_warm_c, va_warm_c, te_warm_c,
            cat_rf1, va_cat, te_cat, cf_rf1, va_cf, te_cf, h_cat_rf1, va_hcat, te_hcat,
            off_rf1, off_h_rf1, sv, st, y_rf1, b_rf1, half_rf1, es_mask_rf1,
        )
        res_m1_oof, res_m1_va, res_m1_te = train_lgb_idcg_ce_2fold(
            "m1_withcat", True, S15,
            base_oof, base_va, base_te, C_tr, C_va, C_te,
            tr_warm_c, va_warm_c, te_warm_c,
            cat_rf1, va_cat, te_cat, cf_rf1, va_cf, te_cf, h_cat_rf1, va_hcat, te_hcat,
            off_rf1, off_h_rf1, sv, st, y_rf1, b_rf1, half_rf1, es_mask_rf1,
        )

        # --- FULL CONTROLLED SCORECARD ---
        cm = compute_clean_val_mask(sv, st)
        ts = np.asarray(sv.col("ts"), np.int64)
        day = (ts + 3 * 3600) // 86400
        day -= day.min()
        d0, d2 = cm & (day == 0), cm & (day == 2)
        ctx = FeedMetricContext(y=np.asarray(sv.col("c_target"), np.int8), c_off=sv.c_off, clean_mask=cm, M=sv.M, H=sv.H)
        hf_v = (np.load(str(Path(os.environ.get("AVITO_CAUSAL_DIR", "./cache_causal")) / "gap14/val/f5r.npy"), mmap_mode="r")[:, 10] > 0).astype(np.float32)
        hf_t = (np.load(str(Path(os.environ.get("AVITO_CAUSAL_DIR", "./cache_causal")) / "test/f5r.npy"), mmap_mode="r")[:, 10] > 0).astype(np.float32)
        d12_g = np.load(str(Path(os.environ.get("AVITO_WORK_DIR", "./work")) / "d12s4_G.npy"))
        d12_t = np.load(str(Path(os.environ.get("AVITO_WORK_DIR", "./work")) / "d12s4_test.npy"))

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

        d15_base = Path(os.environ.get("AVITO_S15_BASE_DIR", "./work/s15_d15_v4_clean/family_avg"))
        d15_oof = np.load(d15_base / "s_stage15_ens_oof_rf1.npy")
        d15_va = {r: np.load(d15_base / f"s_stage15_ens{suf}.npy") for r, suf in (("G", "G_val"), ("PrealOLD", "Preal_val"), ("P", "P_val"))}
        d15_te = np.load(d15_base / "s_stage15_ens_test.npy")

        nd_d15_oof = S15.ndcg_pessimistic_groups(y_rf1, d15_oof, off_rf1)
        nd_d15_va = {r: ndcg_per_feed(ctx.y, d15_va[r], sv.c_off, mode="pessimistic", ctx=ctx) for r in ("G", "PrealOLD", "P")}

        print("\n=== S15_V4_CAT CONTROLLED ABLATION SCORECARD (deltas vs D15_ENS!) ===", flush=True)
        for nm, oof_s, va_d, te_s in [
            ("P06_4P_CAL", oof_p, va_p, te_p),
            ("D15_ENS (ref)", d15_oof, d15_va, d15_te),
            ("L1_MZWR", base_oof, base_va, base_te),
            ("M0_NOCAT", base_oof + res_m0_oof, {r: base_va[r] + res_m0_va[r] for r in ("G", "PrealOLD", "P")}, base_te + res_m0_te),
            ("M1_WITHCAT", base_oof + res_m1_oof, {r: base_va[r] + res_m1_va[r] for r in ("G", "PrealOLD", "P")}, base_te + res_m1_te),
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
            print(f"{nm:14s} | OOF={ndo.mean():.5f}({doof:+5.1f}u) | catMiss={cat_miss_pct(va_d['G']):.2f}% | rDf={sh['rDf5n1_PUB']:+.4f}/{sh['rDf5n2_PUB']:+.4f} | " + " | ".join(parts), flush=True)
        print(f"Total elapsed: {time.time() - t0:.1f}s", flush=True)
    finally:
        st_tr.close()
        sv.close()
        st.close()


if __name__ == "__main__":
    main()
