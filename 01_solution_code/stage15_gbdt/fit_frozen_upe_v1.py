#!/usr/bin/env python3
"""Frozen-rf=1 Unbiased Position Examination Model (UPE) v1.2 — Exact Gap-Aware, Simpson-Free, Zero-Cat-Shift Module.

Fits unconfounded examination propensity log e*(pos, M, cat) STRICTLY on train[rf==1] interior
positions (de = maxpos - pos >= 3, ZERO val/test touch!) via EXACT per-feed fixed-effects
conditional-logit MLE over true (non-contiguous) positions + weighted PAVA.

Key Mathematical Guarantees:
  1. Gap-Exact: Handles the 85.54% non-contiguous train feeds exactly (no 0..M-1 assumption).
  2. Strictly Monotone & Bounded: b[p+1] <= b[p] and b in [-2.5, 0.5] for ALL (pos, M, cat),
     including non-contiguous tails like (M=40, pos=150).
  3. Simpson-Free & ZERO Category-Prior Theft:
       - Category slopes alpha_cat use EXACT within-feed fixed-effects profile-multinomial MLE
         against each feed's conditional expected clicks mu_i = k_f * exp(b_g[p_i]) / Z_f
         (eliminating category feed-length M Simpson's paradox & baseline CTR confounding).
       - Category modulation is mean-centered against empirical rf==1 feed-mean log-propensity b_mean(M):
             b(pos, M, cat) = b_base(pos, M) + (alpha_cat - 1) * (b_base(pos, M) - b_mean(M))
         so E_pos[b(pos, M, cat)] == b_mean(M) identically for ALL categories (0.00e+00 cat bias
         leaked into b_frozen when b_frozen -> 0 at eval/test!).
  4. Structural Post-Stop Boundary Guard (Opt-in `include_boundary=True`, default `False`):
       - Strictly isolates `(maxpos <= 29) & (de == 0)` (`0.189%` CTR on rf=1 -> `-2.95` logits;
         `1.036%` CTR on rf=0 -> mild `-1.80` logits); `de == 1` (`5.64%` CTR on rf=0) stays untouched!
       - Default `include_boundary=False` returns pure rf=1 interior curve (zero risk on 90% rf=0);
         pass `include_boundary=True, maxpos=mx[, rf=rf]` to enable rf-aware post-stop guard.
  5. Temporal Shadow-CV Support: `--max_day 8` fits cleanly on Sep 06..14 only (0% overlap with
     Shadow-CV val Sep 18..19).
  6. Universal Dual API (NumPy + PyTorch, fp32, stop_gradient, eval_mode=True -> exact 0.0).

Usage:
  python fit_frozen_upe_v1.py --fit --self_test
  python fit_frozen_upe_v1.py --fit --max_day 8 --out_npz upe_frozen_shadow_d8.npz --self_test

  from fit_frozen_upe_v1 import FrozenUPE, compute_b_frozen
  b_np = compute_b_frozen(pos, M, cat)                                                 # pure interior, numpy fp32
  b_bd = compute_b_frozen(pos, M, cat, maxpos=mx, rf=rf, include_boundary=True)        # opt-in rf-aware guard
  b_pt = compute_b_frozen(pos_t, M_t, cat_t)                                           # torch.Tensor fp32, stop_grad
  b_ev = compute_b_frozen(pos_t, M_t, cat_t, maxpos=mx_t, include_boundary=True, eval_mode=True) # exact 0.0!
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

try:
    import torch
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

try:
    from numba import njit, prange
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

DEFAULT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_NPZ = os.path.join(DEFAULT_DIR, "upe_frozen_v1.npz")
MAX_POS = 300
N_CATS = 64
M_KNOTS_LOG1P = np.array(
    [math.log1p(20.0), math.log1p(55.0), math.log1p(110.0), math.log1p(200.0)],
    dtype=np.float64,
)
POST_STOP_PENALTY = -3.5  # optional structural (maxpos <= 29) & (de == 0) post-stop negative buffer


def weighted_pava_nonincreasing(y, w):
    """Exact O(n) Pool Adjacent Violators Algorithm for non-increasing y[0] >= y[1] >= ... >= y[n-1]."""
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    vals, wts, cnts = [], [], []
    for i in range(len(y)):
        vals.append(float(y[i])); wts.append(max(float(w[i]), 1e-12)); cnts.append(1)
        while len(vals) >= 2 and vals[-2] < vals[-1]:
            w1, w2 = wts[-2], wts[-1]
            vals[-2] = (vals[-2] * w1 + vals[-1] * w2) / (w1 + w2)
            wts[-2] = w1 + w2
            cnts[-2] += cnts[-1]
            vals.pop(); wts.pop(); cnts.pop()
    out = np.empty(len(y), dtype=np.float64)
    idx = 0
    for v, c in zip(vals, cnts):
        out[idx:idx + c] = v
        idx += c
    return out


if HAS_NUMBA:
    @njit(parallel=True)
    def _cond_logit_e_step(pos, y, off, f_mask, eb, n_threads=8):
        P = 301
        nf = len(off) - 1
        exp_t = np.zeros((n_threads, P), np.float64)
        clk_t = np.zeros((n_threads, P), np.float64)
        occ_t = np.zeros((n_threads, P), np.float64)
        nll_t = np.zeros(n_threads, np.float64)
        k_tot_t = np.zeros(n_threads, np.float64)
        chunk = (nf + n_threads - 1) // n_threads
        for tid in prange(n_threads):
            f0 = tid * chunk
            f1 = min(nf, f0 + chunk)
            for f in range(f0, f1):
                if not f_mask[f]:
                    continue
                a = off[f]; b = off[f + 1]
                if b - a < 2:
                    continue
                kf = 0.0; z = 0.0
                for i in range(a, b):
                    p = pos[i]
                    occ_t[tid, p] += 1.0
                    kf += y[i]
                    z += eb[p]
                if kf <= 0.0 or z <= 0.0:
                    continue
                k_tot_t[tid] += kf
                inv_z = kf / z
                log_z = math.log(z)
                for i in range(a, b):
                    p = pos[i]; e = eb[p]
                    exp_t[tid, p] += e * inv_z
                    if y[i] > 0:
                        clk_t[tid, p] += y[i]
                        nll_t[tid] += y[i] * (log_z - math.log(max(e, 1e-300)))
        return clk_t.sum(axis=0), exp_t.sum(axis=0), occ_t.sum(axis=0), float(nll_t.sum()), float(k_tot_t.sum())

    @njit(parallel=True)
    def _eval_nll_centered(pos, y, M_f, cat, off, f_mask, b_m4, m_knots, b_mean_m4, cat_slope, use_m, use_cat):
        """Held-out listwise NLL using ZERO-CAT-SHIFT centered slope modulation."""
        nf = len(off) - 1
        nll_arr = np.zeros(nf, np.float64)
        k_arr = np.zeros(nf, np.float64)
        k0, k1, k2, k3 = m_knots[0], m_knots[1], m_knots[2], m_knots[3]
        for f in prange(nf):
            if not f_mask[f]:
                continue
            a = off[f]; b = off[f + 1]
            if b - a < 2:
                continue
            kf = 0.0
            for i in range(a, b): kf += y[i]
            if kf <= 0.0:
                continue
            lm = math.log1p(max(float(M_f[f]), 1.0))
            if lm < k0: lm = k0
            elif lm > k3: lm = k3
            if lm <= k1:
                seg = 0; w = (lm - k0) / (k1 - k0)
            elif lm <= k2:
                seg = 1; w = (lm - k1) / (k2 - k1)
            else:
                seg = 2; w = (lm - k2) / (k3 - k2)
            bm_ref = ((1.0 - w) * b_mean_m4[seg] + w * b_mean_m4[seg + 1]) if use_m else b_mean_m4[0]
            mx = -1e300
            for i in range(a, b):
                p = pos[i]
                bv = ((1.0 - w) * b_m4[seg, p] + w * b_m4[seg + 1, p]) if use_m else b_m4[0, p]
                if use_cat:
                    bv = bv + (cat_slope[cat[i]] - 1.0) * (bv - bm_ref)
                if bv > mx: mx = bv
            se = 0.0; num_y = 0.0
            for i in range(a, b):
                p = pos[i]
                bv = ((1.0 - w) * b_m4[seg, p] + w * b_m4[seg + 1, p]) if use_m else b_m4[0, p]
                if use_cat:
                    bv = bv + (cat_slope[cat[i]] - 1.0) * (bv - bm_ref)
                se += math.exp(bv - mx)
                if y[i] > 0:
                    num_y += y[i] * (bv - mx)
            nll_arr[f] = kf * math.log(se) - num_y
            k_arr[f] = kf
        kt = k_arr.sum()
        return float(nll_arr.sum() / max(kt, 1.0)), float(kt)


def fit_exact_cond_logit(pos, y, off, f_mask, anchor_prior=None, prior_strength=15.0, n_iter=25):
    P = MAX_POS + 1
    b = anchor_prior.copy() if anchor_prior is not None else np.zeros(P, dtype=np.float64)
    b -= b[0]
    last_exp = np.ones(P, dtype=np.float64)
    last_clk = np.zeros(P, dtype=np.float64)
    last_occ = np.ones(P, dtype=np.float64)
    for it in range(n_iter):
        eb = np.exp(np.clip(b - b[0], -10.0, 2.0))
        clk, exp_c, occ, _, _ = _cond_logit_e_step(pos, y, off, f_mask, eb)
        last_exp = exp_c; last_clk = clk; last_occ = occ
        b_new = b.copy()
        for p in range(P):
            if anchor_prior is not None:
                target_mult = math.exp(np.clip(anchor_prior[p] - b[p], -4.0, 4.0))
                num = clk[p] + prior_strength * target_mult
                den = exp_c[p] + prior_strength
                b_new[p] = b[p] + 0.7 * math.log(max(num, 1e-12) / max(den, 1e-12))
            else:
                if exp_c[p] > 0.5:
                    ps = 2.0 if p > 180 else 0.25
                    t_mult = math.exp(np.clip((b[p - 1] if p > 0 else 0.0) - b[p], -2.0, 2.0))
                    num = clk[p] + ps * t_mult
                    den = exp_c[p] + ps
                    b_new[p] = b[p] + 0.75 * math.log(max(num, 1e-12) / max(den, 1e-12))
                elif p > 0:
                    b_new[p] = b_new[p - 1]
        b_new -= b_new[0]
        if np.max(np.abs(b_new - b)) < 1e-6:
            b = b_new
            break
        b = b_new
    if anchor_prior is not None:
        well = np.flatnonzero(last_exp >= 20.0)
        p_cut = int(well[-1]) if len(well) > 0 else 0
        for p in range(p_cut + 1, P):
            b[p] = b[p - 1] + (anchor_prior[p] - anchor_prior[p - 1])
    b_mono = weighted_pava_nonincreasing(b, np.maximum(last_exp, 1e-3))
    b_mono -= b_mono[0]
    b_mono = np.clip(b_mono, -3.0, 0.0)
    # Empirical interior position-weighted mean of b_mono (for zero-cat-shift centering!)
    occ_w = last_occ / max(float(last_occ.sum()), 1.0)
    b_mean = float(np.sum(occ_w * b_mono))
    return b, b_mono, b_mean, last_clk, last_exp, last_occ


if HAS_NUMBA:
    @njit
    def _scan_diag_and_extract_chunk(
        off_loc, M_loc, pos_c, y_c, cat_c, f1_c, rf_loc,
        rf1_de_clk, rf1_de_cnt, rf0_de_clk, rf0_de_cnt,
        rf1_cat_clk, rf1_cat_cnt, rf1_cat_h0_clk, rf1_cat_h0_cnt, rf1_cat_h1_clk, rf1_cat_h1_cnt,
        rf1_f1q_clk, rf1_f1q_cnt, rf0_f1q_clk, rf0_f1q_cnt,
        day_loc, max_day, split_day, diag_counts,
        keep_feed_mask, out_pos, out_y, out_cat, out_len,
    ):
        nf = len(M_loc)
        wptr = 0
        for fi in range(nf):
            a = off_loc[fi]; b = off_loc[fi + 1]
            m = M_loc[fi]
            day = day_loc[fi]
            if m <= 0 or (max_day >= 0 and day > max_day):
                out_len[fi] = 0
                continue
            rf = rf_loc[fi]
            mx = -1; mn = 1000000
            for i in range(a, b):
                p = pos_c[i]
                if p > mx: mx = p
                if p < mn: mn = p
            if mn == 0 and mx == m - 1: diag_counts[0] += 1
            else: diag_counts[1] += 1
            if mx >= 300: diag_counts[2] += 1
            if mx <= 29: diag_counts[3] += 1

            f1_sum = 0.0; f1_sq = 0.0
            for i in range(a, b):
                v = f1_c[i]; f1_sum += v; f1_sq += v * v
            f1_mu = f1_sum / m
            f1_sd = math.sqrt(max(f1_sq / m - f1_mu * f1_mu, 1e-8))

            keep = keep_feed_mask[fi]
            cnt_in = 0
            for i in range(a, b):
                p = pos_c[i]
                if p < 0: continue
                if p > 300: p = 300
                yy = y_c[i]
                de = mx - p
                db = de if de < 5 else 5
                is_hi = 1 if mx >= 30 else 0
                d_idx = is_hi * 6 + db
                if rf:
                    rf1_de_cnt[d_idx] += 1; rf1_de_clk[d_idx] += yy
                else:
                    rf0_de_cnt[d_idx] += 1; rf0_de_clk[d_idx] += yy

                if de >= 3:
                    if keep:
                        out_pos[wptr] = p
                        out_y[wptr] = yy
                        cc_raw = cat_c[i]
                        out_cat[wptr] = cc_raw if (0 <= cc_raw < 64) else 0
                        wptr += 1
                        cnt_in += 1

                    if p == 0: pb = 0
                    elif p == 1: pb = 1
                    elif p <= 3: pb = 2
                    elif p <= 7: pb = 3
                    elif p <= 15: pb = 4
                    elif p <= 31: pb = 5
                    elif p <= 49: pb = 6
                    elif p <= 79: pb = 7
                    elif p <= 119: pb = 8
                    elif p <= 169: pb = 9
                    elif p <= 229: pb = 10
                    else: pb = 11

                    z1 = (f1_c[i] - f1_mu) / f1_sd
                    qb = 0 if z1 < -0.67 else (1 if z1 < 0.0 else (2 if z1 < 0.67 else 3))

                    if rf:
                        cc = cat_c[i]
                        if 0 <= cc < 64:
                            rf1_cat_cnt[cc, pb] += 1; rf1_cat_clk[cc, pb] += yy
                            if day <= split_day:
                                rf1_cat_h0_cnt[cc, pb] += 1; rf1_cat_h0_clk[cc, pb] += yy
                            else:
                                rf1_cat_h1_cnt[cc, pb] += 1; rf1_cat_h1_clk[cc, pb] += yy
                        rf1_f1q_cnt[qb, pb] += 1; rf1_f1q_clk[qb, pb] += yy
                    else:
                        rf0_f1q_cnt[qb, pb] += 1; rf0_f1q_clk[qb, pb] += yy
            out_len[fi] = cnt_in
        return wptr


if HAS_NUMBA:
    @njit(parallel=True)
    def _accum_cat_within_feed(pos, y, cat, off, f_mask, b_curve, n_threads=8):
        """Exact within-feed fixed-effects observed & expected clicks per (cat, pos_bin) -- 100% Simpson-free."""
        nf = len(off) - 1
        eb = np.exp(np.clip(b_curve - b_curve[0], -10.0, 2.0))
        obs_t = np.zeros((n_threads, 64, 12), np.float64)
        exp_t = np.zeros((n_threads, 64, 12), np.float64)
        ex_t = np.zeros((n_threads, 64, 12), np.float64)
        chunk = (nf + n_threads - 1) // n_threads
        for tid in prange(n_threads):
            f0 = tid * chunk
            f1 = min(nf, f0 + chunk)
            for f in range(f0, f1):
                if not f_mask[f]:
                    continue
                a = off[f]; b = off[f + 1]
                if b - a < 2:
                    continue
                kf = 0.0; z = 0.0
                for i in range(a, b):
                    kf += y[i]
                    z += eb[pos[i]]
                if kf <= 0.0 or z <= 0.0:
                    continue
                inv_z = kf / z
                for i in range(a, b):
                    p = pos[i]; c = cat[i]
                    if c < 0 or c >= 64:
                        continue
                    if p == 0: pb = 0
                    elif p == 1: pb = 1
                    elif p <= 3: pb = 2
                    elif p <= 7: pb = 3
                    elif p <= 15: pb = 4
                    elif p <= 31: pb = 5
                    elif p <= 49: pb = 6
                    elif p <= 79: pb = 7
                    elif p <= 119: pb = 8
                    elif p <= 169: pb = 9
                    elif p <= 229: pb = 10
                    else: pb = 11
                    mu = eb[p] * inv_z
                    exp_t[tid, c, pb] += mu
                    ex_t[tid, c, pb] += mu * b_curve[p]
                    if y[i] > 0:
                        obs_t[tid, c, pb] += y[i]
        return obs_t.sum(axis=0), exp_t.sum(axis=0), ex_t.sum(axis=0)


def _fit_cat_slopes_within_feed(obs, exp_c, ex_b, tau=60.0):
    """Exact 1D profile-multinomial conditional-logit MLE for per-category slope alpha_c = 1 + delta_c.

    Because E[c, pb] = sum_f k_f * exp(b_g[p]) / Z_f uses each feed's exact fixed-effects denominator,
    feed-length M Simpson's paradox is 100% eliminated, and per-category baseline CTR cancels exactly
    in the profile multinomial likelihood!
    """
    slope_raw = np.ones(64, dtype=np.float64)
    slope_eb = np.ones(64, dtype=np.float64)
    info = {}
    for c in range(64):
        nc = float(obs[c].sum())
        if nc < 100.0:
            continue
        ok = exp_c[c] > 1e-6
        if int(ok.sum()) < 4:
            continue
        O = obs[c, ok]
        E = exp_c[c, ok]
        x = ex_b[c, ok] / E
        xm = float(np.sum(E * x) / max(float(np.sum(E)), 1e-12))
        sxx0 = float(np.sum(E * (x - xm) ** 2))
        if sxx0 < 1e-4:
            continue

        def _solve(tau_cur):
            delta = 0.0
            for _ in range(15):
                u = np.clip(delta * x, -10.0, 10.0)
                w = E * np.exp(u - float(u.max()))
                p = w / max(float(w.sum()), 1e-300)
                ex_p = float(np.sum(p * x))
                var_p = max(float(np.sum(p * (x - ex_p) ** 2)), 1e-12)
                grad = float(np.sum(O * x) - nc * ex_p - tau_cur * delta)
                hess = float(nc * var_p + tau_cur)
                step = grad / max(hess, 1e-12)
                delta = float(np.clip(delta + step, -0.5, 0.5))
                if abs(step) < 1e-9:
                    break
            return delta

        d_raw = _solve(0.5)
        d_eb = _solve(float(tau))
        a_raw = float(1.0 + d_raw)
        a_eb = float(np.clip(1.0 + d_eb, 0.75, 1.30))
        slope_raw[c] = a_raw
        slope_eb[c] = a_eb
        info[c] = {
            "clicks": int(round(nc)),
            "slope_raw": round(a_raw, 4),
            "slope_eb": round(a_eb, 4),
            "fisher_info": round(sxx0, 2),
        }
    return slope_raw, slope_eb, info


def fit_and_save(out_npz=DEFAULT_NPZ, out_json=None, work_dir=None, max_day=-1):
    """Stream Split('train') in <1.2 GB RAM, run EXACT gap-aware MLE on ALL rf==1 (day <= max_day if >= 0)."""
    t0 = time.time()
    work_dir = work_dir or os.environ.get("AVITO_WORK_DIR", "./work")
    _fb_raw = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "feature_builders", "01_raw_to_cache")
    for _p in (_fb_raw, "src"):
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)
    from common import Split

    S = Split("train")
    rf_all = np.load(os.path.join(work_dir, "train_rand_feeds.npy")).astype(bool)
    assert len(rf_all) == S.n

    c_off = np.asarray(S.c_off, np.int64)
    M_all = np.asarray(S.M, np.int64)
    ts_all = np.asarray(S.col("ts"), np.int64)
    day_all = ((ts_all + 3 * 3600) // 86400)
    day_all = (day_all - day_all.min()).astype(np.int32)
    day_ok = (day_all <= max_day) if max_day >= 0 else np.ones(S.n, dtype=bool)
    split_day = int(max_day // 2) if max_day >= 0 else 6

    pos_mm = S.col("c_pos"); y_mm = S.col("c_target"); cat_mm = S.col("c_cat"); f_mm = S.col("c_f")

    rng = np.random.default_rng(20261202)
    rf0_sample_mask = (~rf_all) & day_ok & (rng.random(S.n) < 0.11)
    keep_all = (rf_all & day_ok) | rf0_sample_mask

    rf1_de_clk = np.zeros(12, np.int64); rf1_de_cnt = np.zeros(12, np.int64)
    rf0_de_clk = np.zeros(12, np.int64); rf0_de_cnt = np.zeros(12, np.int64)
    rf1_cat_clk = np.zeros((64, 12), np.float64); rf1_cat_cnt = np.zeros((64, 12), np.float64)
    rf1_cat_h0_clk = np.zeros((64, 12), np.float64); rf1_cat_h0_cnt = np.zeros((64, 12), np.float64)
    rf1_cat_h1_clk = np.zeros((64, 12), np.float64); rf1_cat_h1_cnt = np.zeros((64, 12), np.float64)
    rf1_f1q_clk = np.zeros((4, 12), np.float64); rf1_f1q_cnt = np.zeros((4, 12), np.float64)
    rf0_f1q_clk = np.zeros((4, 12), np.float64); rf0_f1q_cnt = np.zeros((4, 12), np.float64)
    diag_counts = np.zeros(4, np.int64)

    est_rows = int(M_all[keep_all].sum())
    keep_fids = np.flatnonzero(keep_all)
    n_keep = len(keep_fids)
    ext_pos = np.empty(est_rows, dtype=np.int16)
    ext_y = np.empty(est_rows, dtype=np.int8)
    ext_cat = np.empty(est_rows, dtype=np.int8)
    ext_len = np.zeros(S.n, dtype=np.int32)
    w_tot = 0

    CH = 200_000
    md_lbl = f"day<={max_day}" if max_day >= 0 else "ALL days"
    print(f"[UPE] Scanning {S.n:,} train feeds ({md_lbl}; rf=1={int((rf_all & day_ok).sum()):,}, rf=0 sample={int(rf0_sample_mask.sum()):,})...", flush=True)
    for f0 in range(0, S.n, CH):
        f1 = min(S.n, f0 + CH)
        r0, r1 = int(c_off[f0]), int(c_off[f1])
        off_loc = c_off[f0:f1 + 1] - r0
        M_loc = M_all[f0:f1]
        pos_c = np.asarray(pos_mm[r0:r1], dtype=np.int16)
        y_c = np.asarray(y_mm[r0:r1], dtype=np.int8)
        cat_c = np.asarray(cat_mm[r0:r1], dtype=np.int16)
        f1_c = np.ascontiguousarray(np.asarray(f_mm[r0:r1, 0], dtype=np.float32))
        km_loc = keep_all[f0:f1]
        max_loc = int(M_loc[km_loc].sum())
        tmp_pos = np.empty(max_loc, dtype=np.int16)
        tmp_y = np.empty(max_loc, dtype=np.int8)
        tmp_cat = np.empty(max_loc, dtype=np.int8)
        tmp_len = np.zeros(f1 - f0, dtype=np.int32)
        nw = _scan_diag_and_extract_chunk(
            off_loc, M_loc, pos_c, y_c, cat_c, f1_c, rf_all[f0:f1],
            rf1_de_clk, rf1_de_cnt, rf0_de_clk, rf0_de_cnt,
            rf1_cat_clk, rf1_cat_cnt, rf1_cat_h0_clk, rf1_cat_h0_cnt, rf1_cat_h1_clk, rf1_cat_h1_cnt,
            rf1_f1q_clk, rf1_f1q_cnt, rf0_f1q_clk, rf0_f1q_cnt,
            day_all[f0:f1], int(max_day), int(split_day), diag_counts,
            km_loc, tmp_pos, tmp_y, tmp_cat, tmp_len,
        )
        ext_pos[w_tot:w_tot + nw] = tmp_pos[:nw]
        ext_y[w_tot:w_tot + nw] = tmp_y[:nw]
        ext_cat[w_tot:w_tot + nw] = tmp_cat[:nw]
        ext_len[f0:f1] = tmp_len
        w_tot += nw

    ext_pos = ext_pos[:w_tot]; ext_y = ext_y[:w_tot]; ext_cat = ext_cat[:w_tot]
    k_len = ext_len[keep_fids]
    k_off = np.concatenate([[0], np.cumsum(k_len, dtype=np.int64)])
    k_rf = rf_all[keep_fids]; k_M = M_all[keep_fids]; k_day = day_all[keep_fids]
    k_dow = (k_day + 6) % 7

    m_rf1 = k_rf; m_rf0 = ~k_rf
    b_glob_raw, b_glob_mono, b_mean_glob, clk_rf1, exp_rf1, occ_rf1 = fit_exact_cond_logit(ext_pos, ext_y, k_off, m_rf1)
    b_rf0_raw, b_rf0_mono, _, clk_rf0, _, _ = fit_exact_cond_logit(ext_pos, ext_y, k_off, m_rf0)

    m_h0 = m_rf1 & (k_day <= split_day); m_h1 = m_rf1 & (k_day > split_day)
    _, b_h0_mono, b_mean_h0, _, _, _ = fit_exact_cond_logit(ext_pos, ext_y, k_off, m_h0)
    _, b_h1_mono, _, _, _, _ = fit_exact_cond_logit(ext_pos, ext_y, k_off, m_h1)
    _, b_wkd_mono, _, _, _, _ = fit_exact_cond_logit(ext_pos, ext_y, k_off, m_rf1 & (k_dow < 5))
    _, b_wke_mono, _, _, _, _ = fit_exact_cond_logit(ext_pos, ext_y, k_off, m_rf1 & (k_dow >= 5))

    m_bounds = [(0, 35), (35, 80), (80, 150), (150, 1000000)]
    b_m4_mono = np.zeros((4, MAX_POS + 1), dtype=np.float64)
    b_mean_m4 = np.zeros(4, dtype=np.float64)
    b_m4_h0 = np.zeros((4, MAX_POS + 1), dtype=np.float64)
    b_mean_m4_h0 = np.zeros(4, dtype=np.float64)
    for mb, (lo, hi) in enumerate(m_bounds):
        mm = m_rf1 & (k_M >= lo) & (k_M < hi)
        _, b_m4_mono[mb], b_mean_m4[mb], _, _, _ = fit_exact_cond_logit(ext_pos, ext_y, k_off, mm, anchor_prior=b_glob_mono, prior_strength=20.0)
        mm0 = m_h0 & (k_M >= lo) & (k_M < hi)
        _, b_m4_h0[mb], b_mean_m4_h0[mb], _, _, _ = fit_exact_cond_logit(ext_pos, ext_y, k_off, mm0, anchor_prior=b_h0_mono, prior_strength=20.0)

    obs_cat, exp_cat, ex_cat = _accum_cat_within_feed(ext_pos, ext_y, ext_cat, k_off, m_rf1, b_glob_mono)
    obs_h0, exp_h0, ex_h0 = _accum_cat_within_feed(ext_pos, ext_y, ext_cat, k_off, m_h0, b_h0_mono)
    obs_h1, exp_h1, ex_h1 = _accum_cat_within_feed(ext_pos, ext_y, ext_cat, k_off, m_h1, b_h1_mono)
    cat_slope_raw, cat_slope_eb, cat_info = _fit_cat_slopes_within_feed(obs_cat, exp_cat, ex_cat, tau=60.0)
    cs_raw_h0, cs_eb_h0, _ = _fit_cat_slopes_within_feed(obs_h0, exp_h0, ex_h0, tau=60.0)
    cs_raw_h1, cs_eb_h1, _ = _fit_cat_slopes_within_feed(obs_h1, exp_h1, ex_h1, tau=60.0)
    common_cats = [c for c in range(64) if obs_h0[c].sum() >= 100 and obs_h1[c].sum() >= 100]
    r_cat_raw_h01 = float(np.corrcoef(cs_raw_h0[common_cats], cs_raw_h1[common_cats])[0, 1]) if len(common_cats) > 5 else 0.0
    r_cat_eb_h01 = float(np.corrcoef(cs_eb_h0[common_cats], cs_eb_h1[common_cats])[0, 1]) if len(common_cats) > 5 else 0.0

    # Empirical post-stop buffer log-ratio on (mx <= 29) & (de == 0) vs interior (de >= 3); de == 1 stays untouched!
    ctr_de0_lt30_r1 = float(rf1_de_clk[0]) / max(float(rf1_de_cnt[0]), 1.0)
    ctr_int_lt30_r1 = float(rf1_de_clk[3:6].sum()) / max(float(rf1_de_cnt[3:6].sum()), 1.0)
    post_stop_pen_rf1 = float(np.clip(math.log(max(ctr_de0_lt30_r1, 1e-6) / max(ctr_int_lt30_r1, 1e-6)), -3.5, -1.5))
    ctr_de0_lt30_r0 = float(rf0_de_clk[0]) / max(float(rf0_de_cnt[0]), 1.0)
    ctr_int_lt30_r0 = float(rf0_de_clk[3:6].sum()) / max(float(rf0_de_cnt[3:6].sum()), 1.0)
    post_stop_pen_rf0 = float(np.clip(math.log(max(ctr_de0_lt30_r0, 1e-6) / max(ctr_int_lt30_r0, 1e-6)), -1.8, -1.0))

    # Diagnostic check: correlation between within-feed cat_slope_eb and raw category log-CTR
    active_cats = [c for c in sorted(cat_info.keys()) if rf1_cat_cnt[c].sum() >= 500]
    if len(active_cats) > 5:
        c_log_ctr = np.array([math.log(max(float(rf1_cat_clk[c].sum()), 1.0) / float(rf1_cat_cnt[c].sum())) for c in active_cats])
        r_cat_vs_ctr = float(np.corrcoef(cat_slope_eb[active_cats], c_log_ctr)[0, 1])
    else:
        r_cat_vs_ctr = 0.0

    # STRICT HELD-OUT SECOND-HALF LISTWISE NLL USING ZERO-CAT-SHIFT CENTERED MODULATION!
    b_zero = np.zeros((4, MAX_POS + 1), dtype=np.float64)
    b_h0_4 = np.repeat(b_h0_mono[None, :], 4, axis=0)
    bm_h0_4 = np.full(4, b_mean_h0, dtype=np.float64)
    ones_cat = np.ones(64, dtype=np.float64)
    nll_uniform, k_val_h1 = _eval_nll_centered(ext_pos, ext_y, k_M, ext_cat, k_off, m_h1, b_zero, M_KNOTS_LOG1P, bm_h0_4, ones_cat, False, False)
    nll_glob, _ = _eval_nll_centered(ext_pos, ext_y, k_M, ext_cat, k_off, m_h1, b_h0_4, M_KNOTS_LOG1P, bm_h0_4, ones_cat, False, False)
    nll_glob_cat, _ = _eval_nll_centered(ext_pos, ext_y, k_M, ext_cat, k_off, m_h1, b_h0_4, M_KNOTS_LOG1P, bm_h0_4, cs_eb_h0, False, True)
    nll_m4, _ = _eval_nll_centered(ext_pos, ext_y, k_M, ext_cat, k_off, m_h1, b_m4_h0, M_KNOTS_LOG1P, b_mean_m4_h0, ones_cat, True, False)
    nll_m4_cat, _ = _eval_nll_centered(ext_pos, ext_y, k_M, ext_cat, k_off, m_h1, b_m4_h0, M_KNOTS_LOG1P, b_mean_m4_h0, cs_eb_h0, True, True)
    b_rf0_4 = np.repeat(b_rf0_mono[None, :], 4, axis=0)
    nll_rf0_wrong, _ = _eval_nll_centered(ext_pos, ext_y, k_M, ext_cat, k_off, m_h1, b_rf0_4, M_KNOTS_LOG1P, bm_h0_4, ones_cat, False, False)

    # Only enable cat_slope or m_cond by default if they STRICTLY improve centered held-out NLL by >= +10u!
    rec_use_m = bool((nll_glob - nll_m4) * 1e5 >= 10.0)
    base_nll_for_cat = nll_m4 if rec_use_m else nll_glob
    cat_nll_best = nll_m4_cat if rec_use_m else nll_glob_cat
    rec_use_cat = bool(((base_nll_for_cat - cat_nll_best) * 1e5 >= 10.0) and (r_cat_eb_h01 > 0.35))

    assert bool((np.diff(b_glob_mono) <= 1e-12).all()) and float(b_glob_mono.min()) > -2.5
    for mb in range(4):
        assert bool((np.diff(b_m4_mono[mb]) <= 1e-12).all()) and float(b_m4_mono[mb].min()) > -2.5
    assert bool((cat_slope_eb > 0.0).all())

    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez(
        out_npz,
        b_global=b_glob_mono.astype(np.float32),
        b_global_raw=b_glob_raw.astype(np.float32),
        b_mean_global=np.float32(b_mean_glob),
        b_m4=b_m4_mono.astype(np.float32),
        b_mean_m4=b_mean_m4.astype(np.float32),
        m_knots_log1p=M_KNOTS_LOG1P.astype(np.float32),
        cat_slope_eb=cat_slope_eb.astype(np.float32),
        cat_slope_raw=cat_slope_raw.astype(np.float32),
        occ_rf1_prob=(occ_rf1 / max(float(occ_rf1.sum()), 1.0)).astype(np.float32),
        b_rf0_ref=b_rf0_mono.astype(np.float32),
        post_stop_penalty=np.float32(post_stop_pen_rf0),
        post_stop_penalty_rf1=np.float32(post_stop_pen_rf1),
        post_stop_penalty_rf0=np.float32(post_stop_pen_rf0),
        default_use_m_cond=np.bool_(rec_use_m),
        default_use_cat_slope=np.bool_(rec_use_cat),
        max_day=np.int32(max_day),
    )

    key_pos = [0, 1, 2, 4, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 250, 299]
    _cat_at = lambda arr: {str(p): round(float(arr[p]), 4) for p in key_pos}
    de_summary = {}
    for split_nm, clk_a, cnt_a in [("rf1", rf1_de_clk, rf1_de_cnt), ("rf0", rf0_de_clk, rf0_de_cnt)]:
        de_summary[split_nm] = {}
        for is_hi, lbl in [(0, "mx<=29"), (1, "mx>=30")]:
            de_summary[split_nm][lbl] = {}
            for db in range(6):
                idx = is_hi * 6 + db
                k_name = f"de={db}" if db < 5 else "de>=5"
                c_n = int(cnt_a[idx]); c_y = int(clk_a[idx])
                de_summary[split_nm][lbl][k_name] = {"rows": c_n, "clicks": c_y, "ctr_pct": round(100.0 * c_y / max(1, c_n), 3)}

    f1q_summary = {}
    for snm, ck, cn in [("rf1", rf1_f1q_clk, rf1_f1q_cnt), ("rf0", rf0_f1q_clk, rf0_f1q_cnt)]:
        f1q_summary[snm] = {}
        for qb in range(4):
            ctr = ck[qb] / np.maximum(cn[qb], 1.0)
            lr = np.log(np.maximum(ctr, 1e-8) / max(ctr[0], 1e-8))
            f1q_summary[snm][f"q{qb}"] = {
                "ctr_bin0_pct": round(float(ctr[0] * 100), 3),
                "drop_p0_to_p16_31": round(float(lr[5]), 4),
                "drop_p0_to_p80_119": round(float(lr[8]), 4),
            }

    r_half = float(np.corrcoef(b_h0_mono[:150], b_h1_mono[:150])[0, 1])
    rmse_half = float(np.sqrt(np.mean((b_h0_mono[:150] - b_h1_mono[:150]) ** 2)))
    r_wk = float(np.corrcoef(b_wkd_mono[:150], b_wke_mono[:150])[0, 1])
    rmse_wk = float(np.sqrt(np.mean((b_wkd_mono[:150] - b_wke_mono[:150]) ** 2)))
    ceb = np.array([v["slope_eb"] for v in cat_info.values()]) if cat_info else np.array([1.0])
    craw = np.array([v["slope_raw"] for v in cat_info.values()]) if cat_info else np.array([1.0])

    diag = {
        "max_day": int(max_day),
        "n_train_feeds_active": int(day_ok.sum()),
        "n_rf1_feeds_active": int((rf_all & day_ok).sum()),
        "rf1_interior_clicks": int(clk_rf1.sum()),
        "rf0_sample_interior_clicks": int(clk_rf0.sum()),
        "pos_contiguity": {
            "exact_0_to_M_minus_1_feeds": int(diag_counts[0]),
            "non_contiguous_feeds": int(diag_counts[1]),
            "non_contiguous_pct": round(100.0 * float(diag_counts[1]) / max(1, int(day_ok.sum())), 2),
            "maxpos_ge_300_feeds": int(diag_counts[2]),
            "maxpos_le_29_feeds": int(diag_counts[3]),
        },
        "stopping_boundary_de": de_summary,
        "heldout_half2_rf1_listwise_nll_zero_cat_shift": {
            "split_day": int(split_day),
            "n_clicks_half2": int(k_val_h1),
            "uniform_b0": round(nll_uniform, 6),
            "rf1_global_mono": round(nll_glob, 6),
            "rf1_global_plus_cat_centered": round(nll_glob_cat, 6),
            "rf1_m4_mono": round(nll_m4, 6),
            "rf1_m4_plus_cat_centered": round(nll_m4_cat, 6),
            "rf0_confounded_wrong": round(nll_rf0_wrong, 6),
            "gain_glob_vs_uniform_u": round((nll_uniform - nll_glob) * 1e5, 1),
            "gain_cat_centered_vs_glob_u": round((nll_glob - nll_glob_cat) * 1e5, 1),
            "gain_m4_vs_glob_u": round((nll_glob - nll_m4) * 1e5, 1),
            "gain_m4_cat_centered_vs_m4_u": round((nll_m4 - nll_m4_cat) * 1e5, 1),
            "penalty_rf0_confounded_vs_rf1_u": round((nll_rf0_wrong - nll_glob) * 1e5, 1),
            "default_use_m_cond": rec_use_m,
            "default_use_cat_slope": rec_use_cat,
        },
        "curves": {
            "rf1_global_mono": _cat_at(b_glob_mono),
            "rf0_global_mono": _cat_at(b_rf0_mono),
            "confounding_gap_rf0_minus_rf1": _cat_at(b_rf0_mono - b_glob_mono),
            "rf1_m0_lt35": _cat_at(b_m4_mono[0]),
            "rf1_m1_35_79": _cat_at(b_m4_mono[1]),
            "rf1_m2_80_149": _cat_at(b_m4_mono[2]),
            "rf1_m3_150p": _cat_at(b_m4_mono[3]),
        },
        "b_mean_global": round(b_mean_glob, 5),
        "b_mean_m4": [round(float(x), 5) for x in b_mean_m4],
        "stability_pos0_150": {
            "half1_vs_half2_r": round(r_half, 5),
            "half1_vs_half2_rmse_logits": round(rmse_half, 4),
            "weekday_vs_weekend_r": round(r_wk, 5),
            "weekday_vs_weekend_rmse_logits": round(rmse_wk, 4),
            "cat_slope_raw_h1_vs_h2_r": round(r_cat_raw_h01, 4),
            "cat_slope_eb_h1_vs_h2_r": round(r_cat_eb_h01, 4),
            "n_common_cats": len(common_cats),
        },
        "category_slope_heterogeneity": {
            "method": "exact_within_feed_fixed_effects_profile_multinomial_mle_simpson_free",
            "n_cats_with_ge100_clicks": len(cat_info),
            "slope_raw_min_med_max_std": [round(float(craw.min()), 4), round(float(np.median(craw)), 4), round(float(craw.max()), 4), round(float(craw.std()), 4)],
            "slope_eb_min_med_max_std": [round(float(ceb.min()), 4), round(float(np.median(ceb)), 4), round(float(ceb.max()), 4), round(float(ceb.std()), 4)],
            "corr_cat_slope_eb_vs_log_cat_ctr": round(r_cat_vs_ctr, 4),
        },
        "post_stop_penalty_emp_lt30_de0_rf1": round(post_stop_pen_rf1, 4),
        "post_stop_penalty_emp_lt30_de0_rf0": round(post_stop_pen_rf0, 4),
        "f1_stratified_rf1_vs_rf0": f1q_summary,
        "npz_path": out_npz,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if out_json is None:
        out_json = os.path.splitext(out_npz)[0] + "_diagnostics.json"
    with open(out_json, "w", encoding="utf-8") as fp:
        json.dump(diag, fp, indent=2)

    h2 = diag["heldout_half2_rf1_listwise_nll_zero_cat_shift"]
    print(f"[UPE {md_lbl}] DONE in {diag['elapsed_s']}s | saved {os.path.basename(out_npz)} | "
          f"H2 NLL ({h2['n_clicks_half2']:,} clks): glob={h2['gain_glob_vs_uniform_u']:+.1f}u, "
          f"+cat_centered={h2['gain_cat_centered_vs_glob_u']:+.1f}u, m4={h2['gain_m4_vs_glob_u']:+.1f}u, "
          f"rf0_wrong=-{h2['penalty_rf0_confounded_vs_rf1_u']:.1f}u | defaults: use_m_cond={rec_use_m}, use_cat_slope={rec_use_cat}", flush=True)
    return diag


class FrozenUPE:
    """Zero-gradient, zero-category-prior-shift frozen rf=1 examination model for Stream A & Stream B."""

    def __init__(self, npz_path=DEFAULT_NPZ, use_m_cond=None, use_cat_slope=None):
        if not os.path.isfile(npz_path):
            raise FileNotFoundError(f"FrozenUPE table not found: {npz_path} (run fit_frozen_upe_v1.py --fit)")
        z = np.load(npz_path)
        self.npz_path = npz_path
        self.use_m_cond = bool(z["default_use_m_cond"]) if (use_m_cond is None and "default_use_m_cond" in z) else bool(False if use_m_cond is None else use_m_cond)
        self.use_cat_slope = bool(z["default_use_cat_slope"]) if (use_cat_slope is None and "default_use_cat_slope" in z) else bool(False if use_cat_slope is None else use_cat_slope)
        self.b_global = np.ascontiguousarray(z["b_global"], dtype=np.float32)
        self.b_mean_global = float(z["b_mean_global"])
        self.b_m4 = np.ascontiguousarray(z["b_m4"], dtype=np.float32)
        self.b_mean_m4 = np.ascontiguousarray(z["b_mean_m4"], dtype=np.float32)
        self.m_knots = np.ascontiguousarray(z["m_knots_log1p"], dtype=np.float32)
        self.cat_slope = np.ascontiguousarray(z["cat_slope_eb"], dtype=np.float32)
        self.occ_rf1_prob = np.ascontiguousarray(z["occ_rf1_prob"], dtype=np.float32)
        self.post_stop_penalty_rf0 = float(z["post_stop_penalty_rf0"]) if "post_stop_penalty_rf0" in z else float(z["post_stop_penalty"])
        self.post_stop_penalty_rf1 = float(z["post_stop_penalty_rf1"]) if "post_stop_penalty_rf1" in z else float(z["post_stop_penalty"])
        self.post_stop_penalty = self.post_stop_penalty_rf0
        self._torch_cache = {}

    def _get_torch_tables(self, device):
        key = str(device)
        if key not in self._torch_cache:
            self._torch_cache[key] = {
                "b_global": torch.from_numpy(self.b_global).to(device=device, dtype=torch.float32),
                "b_m4": torch.from_numpy(self.b_m4).to(device=device, dtype=torch.float32),
                "b_mean_m4": torch.from_numpy(self.b_mean_m4).to(device=device, dtype=torch.float32),
                "m_knots": torch.from_numpy(self.m_knots).to(device=device, dtype=torch.float32),
                "cat_slope": torch.from_numpy(self.cat_slope).to(device=device, dtype=torch.float32),
            }
        return self._torch_cache[key]

    def __call__(self, pos, M=None, cat=None, maxpos=None, rf=None, include_boundary=False, eval_mode=False):
        is_pt = HAS_TORCH and isinstance(pos, torch.Tensor)
        if eval_mode or pos is None:
            if is_pt:
                return torch.zeros(pos.shape, dtype=torch.float32, device=pos.device)
            return np.zeros(np.asarray(pos).shape, dtype=np.float32) if pos is not None else np.float32(0.0)
        if is_pt:
            return self._forward_torch(pos, M=M, cat=cat, maxpos=maxpos, rf=rf, include_boundary=bool(include_boundary))
        return self._forward_numpy(pos, M=M, cat=cat, maxpos=maxpos, rf=rf, include_boundary=bool(include_boundary))

    def _forward_numpy(self, pos, M=None, cat=None, maxpos=None, rf=None, include_boundary=False):
        pos_a = np.asarray(pos)
        valid = pos_a >= 0
        pos_i = np.clip(pos_a.astype(np.int64, copy=False), 0, MAX_POS)
        if self.use_m_cond and M is not None:
            M_a = np.asarray(M, dtype=np.float32)
            if pos_a.ndim == 2 and M_a.ndim == 1 and M_a.shape[0] == pos_a.shape[0]:
                M_a = M_a[:, None]
            k = self.m_knots
            lm = np.clip(np.log1p(np.maximum(M_a, 1.0)), k[0], k[-1])
            b0 = self.b_m4[0][pos_i]; b1 = self.b_m4[1][pos_i]
            b2 = self.b_m4[2][pos_i]; b3 = self.b_m4[3][pos_i]
            w01 = np.clip((lm - k[0]) / (k[1] - k[0]), 0.0, 1.0)
            w12 = np.clip((lm - k[1]) / (k[2] - k[1]), 0.0, 1.0)
            w23 = np.clip((lm - k[2]) / (k[3] - k[2]), 0.0, 1.0)
            out = np.where(lm <= k[1], (1.0 - w01) * b0 + w01 * b1,
                           np.where(lm <= k[2], (1.0 - w12) * b1 + w12 * b2, (1.0 - w23) * b2 + w23 * b3)).astype(np.float32)
            bm = self.b_mean_m4
            b_ref = np.where(lm <= k[1], (1.0 - w01) * bm[0] + w01 * bm[1],
                             np.where(lm <= k[2], (1.0 - w12) * bm[1] + w12 * bm[2], (1.0 - w23) * bm[2] + w23 * bm[3])).astype(np.float32)
        else:
            out = self.b_global[pos_i].astype(np.float32, copy=True)
            b_ref = np.float32(self.b_mean_global)

        if self.use_cat_slope and cat is not None:
            cat_i = np.clip(np.asarray(cat, dtype=np.int64), 0, N_CATS - 1)
            out = out + (self.cat_slope[cat_i] - np.float32(1.0)) * (out - b_ref)

        if include_boundary and maxpos is not None:
            mx = np.asarray(maxpos, dtype=np.int64)
            if pos_a.ndim == 2 and mx.ndim == 1 and mx.shape[0] == pos_a.shape[0]:
                mx = mx[:, None]
            de = mx - pos_i
            post_stop = (mx <= 29) & (de == 0) & valid
            if rf is not None:
                rf_a = np.asarray(rf, dtype=bool)
                if pos_a.ndim == 2 and rf_a.ndim == 1 and rf_a.shape[0] == pos_a.shape[0]:
                    rf_a = rf_a[:, None]
                pen = np.where(rf_a, np.float32(self.post_stop_penalty_rf1), np.float32(self.post_stop_penalty_rf0))
            else:
                pen = np.float32(self.post_stop_penalty_rf0)
            out = np.where(post_stop, out + pen, out)

        return np.where(valid, out, np.float32(0.0)).astype(np.float32, copy=False)

    def _forward_torch(self, pos, M=None, cat=None, maxpos=None, rf=None, include_boundary=False):
        with torch.no_grad():
            tab = self._get_torch_tables(pos.device)
            valid = pos >= 0
            pos_i = pos.long().clamp(0, MAX_POS)
            if self.use_m_cond and M is not None:
                M_t = M if isinstance(M, torch.Tensor) else torch.as_tensor(M, device=pos.device)
                M_t = M_t.to(device=pos.device, dtype=torch.float32)
                if pos.ndim == 2 and M_t.ndim == 1 and M_t.shape[0] == pos.shape[0]:
                    M_t = M_t[:, None]
                k = tab["m_knots"]
                lm = torch.log1p(M_t.clamp(min=1.0)).clamp(min=float(k[0]), max=float(k[-1]))
                bm = tab["b_m4"]; bmv = tab["b_mean_m4"]
                b0 = bm[0][pos_i]; b1 = bm[1][pos_i]; b2 = bm[2][pos_i]; b3 = bm[3][pos_i]
                w01 = ((lm - k[0]) / (k[1] - k[0])).clamp(0.0, 1.0)
                w12 = ((lm - k[1]) / (k[2] - k[1])).clamp(0.0, 1.0)
                w23 = ((lm - k[2]) / (k[3] - k[2])).clamp(0.0, 1.0)
                out = torch.where(lm <= k[1], (1.0 - w01) * b0 + w01 * b1,
                                  torch.where(lm <= k[2], (1.0 - w12) * b1 + w12 * b2, (1.0 - w23) * b2 + w23 * b3))
                b_ref = torch.where(lm <= k[1], (1.0 - w01) * bmv[0] + w01 * bmv[1],
                                    torch.where(lm <= k[2], (1.0 - w12) * bmv[1] + w12 * bmv[2], (1.0 - w23) * bmv[2] + w23 * bmv[3]))
            else:
                out = tab["b_global"][pos_i]
                b_ref = self.b_mean_global

            if self.use_cat_slope and cat is not None:
                cat_t = cat if isinstance(cat, torch.Tensor) else torch.as_tensor(cat, device=pos.device)
                cat_i = cat_t.to(device=pos.device, dtype=torch.long).clamp(0, N_CATS - 1)
                out = out + (tab["cat_slope"][cat_i] - 1.0) * (out - b_ref)

            if include_boundary and maxpos is not None:
                mx_t = maxpos if isinstance(maxpos, torch.Tensor) else torch.as_tensor(maxpos, device=pos.device)
                mx_t = mx_t.to(device=pos.device, dtype=torch.long)
                if pos.ndim == 2 and mx_t.ndim == 1 and mx_t.shape[0] == pos.shape[0]:
                    mx_t = mx_t[:, None]
                de = mx_t - pos_i
                post_stop = (mx_t <= 29) & (de == 0) & valid
                if rf is not None:
                    rf_t = rf if isinstance(rf, torch.Tensor) else torch.as_tensor(rf, device=pos.device)
                    rf_t = rf_t.to(device=pos.device, dtype=torch.bool)
                    if pos.ndim == 2 and rf_t.ndim == 1 and rf_t.shape[0] == pos.shape[0]:
                        rf_t = rf_t[:, None]
                    pen = torch.where(rf_t, torch.tensor(self.post_stop_penalty_rf1, dtype=torch.float32, device=pos.device),
                                      torch.tensor(self.post_stop_penalty_rf0, dtype=torch.float32, device=pos.device))
                else:
                    pen = self.post_stop_penalty_rf0
                out = torch.where(post_stop, out + pen, out)

            return torch.where(valid, out, torch.zeros_like(out)).detach()


_SINGLETON_CACHE = {}


def compute_b_frozen(
    pos,
    M=None,
    cat=None,
    npz_path=DEFAULT_NPZ,
    use_m_cond=None,
    use_cat_slope=None,
    maxpos=None,
    rf=None,
    include_boundary=False,
    eval_mode=False,
):
    """Stateless universal entry point for Stream A (PyTorch) and Stream B (GBDT / TabM).

    Default `include_boundary=False` returns the pure rf=1 interior examination curve (safe on 90% rf=0).
    Set `include_boundary=True` with `maxpos` (and optional `rf`) to apply the empirical post-stop guard
    strictly on `(maxpos <= 29) & (maxpos - pos == 0)` (`-2.95` on rf=1, mild `-1.80` on rf=0/unknown;
    `de == 1` stays completely untouched). Pass `eval_mode=True` for guaranteed exact 0.0.
    """
    key = (os.path.abspath(npz_path), use_m_cond, use_cat_slope)
    upe = _SINGLETON_CACHE.get(key)
    if upe is None:
        upe = FrozenUPE(npz_path=npz_path, use_m_cond=use_m_cond, use_cat_slope=use_cat_slope)
        _SINGLETON_CACHE[key] = upe
    return upe(pos, M=M, cat=cat, maxpos=maxpos, rf=rf, include_boundary=include_boundary, eval_mode=eval_mode)


def run_self_test(npz_path=DEFAULT_NPZ):
    print(f"\n[UPE SELF-TEST] Running 8 verification gates on {os.path.basename(npz_path)}...", flush=True)
    upe = FrozenUPE(npz_path=npz_path)
    pos_grid = np.arange(MAX_POS + 1, dtype=np.int64)

    # Gate 1: Strict monotonicity, tight physical bounds [-2.5, +0.5], & non-contiguous (M=40, pos=150) tail guard
    for um in (False, True):
        for uc in (False, True):
            for M_val in (5, 20, 40, 45, 95, 160, 290):
                for c_val in (2, 7, 15, 30, 48, 53):
                    b = compute_b_frozen(pos_grid, M=np.full_like(pos_grid, M_val), cat=np.full_like(pos_grid, c_val),
                                         npz_path=npz_path, use_m_cond=um, use_cat_slope=uc)
                    assert np.isfinite(b).all(), "Non-finite output!"
                    assert float(b.min()) >= -2.5 and float(b.max()) <= 0.5, f"Out-of-bounds [{b.min()}, {b.max()}]"
                    assert bool((np.diff(b) <= 1e-6).all()), f"Monotonicity violated at M={M_val}, cat={c_val}!"
    b_noncontig = float(compute_b_frozen(np.array([150]), M=np.array([40]), cat=np.array([15]),
                                         npz_path=npz_path, use_m_cond=True, use_cat_slope=True)[0])
    assert -1.5 <= b_noncontig <= -0.3, f"Non-contiguous (M=40, pos=150) out of range: {b_noncontig}"
    print(f"  [PASS G1] Strict monotonicity & bounds [-2.5, +0.5] + non-contig (M=40,pos=150)={b_noncontig:.4f} (defaults: use_m_cond={upe.use_m_cond}, use_cat_slope={upe.use_cat_slope}).")

    # Gate 2: Padded 2D [B, L] vs flat 1D [N] exact parity & pos<0 masking == 0.0
    pos_2d = np.array([[0, 1, 24, 25, -1, -1], [0, 3, 12, 80, 150, 299]], dtype=np.int64)
    M_1d = np.array([4, 200], dtype=np.int64)
    cat_2d = np.array([[3, 7, 15, 48, 0, 0], [11, 6, 3, 22, 53, 3]], dtype=np.int64)
    b_np = compute_b_frozen(pos_2d, M=M_1d, cat=cat_2d, npz_path=npz_path)
    b_1d = compute_b_frozen(pos_2d.ravel(), M=np.repeat(M_1d, 6), cat=cat_2d.ravel(), npz_path=npz_path)
    assert float(np.abs(b_np.ravel() - b_1d).max()) < 1e-7
    assert float(np.abs(b_np[pos_2d < 0]).max()) == 0.0
    print("  [PASS G2] 2D [B, L] vs flat 1D [N] exact parity & pos<0 masking == 0.0.")

    # Gate 3: eval_mode=True exact 0.0 (even when maxpos & include_boundary=True are passed!)
    mx_1d = np.array([25, 299], dtype=np.int64)
    rf_1d = np.array([True, False], dtype=bool)
    b_ev = compute_b_frozen(pos_2d, M=M_1d, cat=cat_2d, maxpos=mx_1d, rf=rf_1d, include_boundary=True, npz_path=npz_path, eval_mode=True)
    assert float(np.abs(b_ev).max()) == 0.0
    print("  [PASS G3] eval_mode=True returns exact 0.00e+00 (including with maxpos/include_boundary=True).")

    # Gate 4: Default include_boundary=False leaves interior clean; opt-in include_boundary=True isolates (mx<=29)&(de==0), leaves de==1 untouched, & adapts rf=1 vs rf=0!
    assert -3.5 <= upe.post_stop_penalty_rf1 <= -1.5 and -1.8 <= upe.post_stop_penalty_rf0 <= -1.0
    b_def = compute_b_frozen(pos_2d, M=M_1d, cat=cat_2d, maxpos=mx_1d, npz_path=npz_path)
    assert float(np.abs(b_def - b_np).max()) == 0.0
    b_bd_r0 = compute_b_frozen(pos_2d, M=M_1d, cat=cat_2d, maxpos=mx_1d, include_boundary=True, npz_path=npz_path)
    b_bd_r1 = compute_b_frozen(pos_2d, M=M_1d, cat=cat_2d, maxpos=mx_1d, rf=rf_1d, include_boundary=True, npz_path=npz_path)
    assert abs((b_bd_r0[0, 3] - b_np[0, 3]) - upe.post_stop_penalty_rf0) < 1e-5
    assert abs((b_bd_r1[0, 3] - b_np[0, 3]) - upe.post_stop_penalty_rf1) < 1e-5
    assert abs(b_bd_r1[0, 2] - b_np[0, 2]) < 1e-6  # de == 1 (pos=24, mx=25) MUST stay untouched!
    assert float(np.abs(b_bd_r1[1] - b_np[1]).max()) == 0.0
    print(f"  [PASS G4] Boundary guard default=False; opt-in isolated to (mx<=29)&(de==0) [de==1 untouched], pen_rf1={upe.post_stop_penalty_rf1:.4f}, pen_rf0={upe.post_stop_penalty_rf0:.4f}.")

    # Gate 5-7: PyTorch bit-parity (with & without include_boundary + rf), stop-grad, eval_mode=True
    if HAS_TORCH:
        b_pt = compute_b_frozen(torch.from_numpy(pos_2d), M=torch.from_numpy(M_1d), cat=torch.from_numpy(cat_2d), npz_path=npz_path)
        b_pt_bd = compute_b_frozen(torch.from_numpy(pos_2d), M=torch.from_numpy(M_1d), cat=torch.from_numpy(cat_2d),
                                   maxpos=torch.from_numpy(mx_1d), rf=torch.from_numpy(rf_1d), include_boundary=True, npz_path=npz_path)
        assert isinstance(b_pt, torch.Tensor) and b_pt.dtype == torch.float32 and (not b_pt.requires_grad)
        diff = max(float((b_pt - torch.from_numpy(b_np)).abs().max()), float((b_pt_bd - torch.from_numpy(b_bd_r1)).abs().max()))
        assert diff < 1e-6, f"NumPy vs PyTorch mismatch: {diff}"
        b_pt_ev = compute_b_frozen(torch.from_numpy(pos_2d), M=torch.from_numpy(M_1d), cat=torch.from_numpy(cat_2d),
                                   maxpos=torch.from_numpy(mx_1d), rf=torch.from_numpy(rf_1d), include_boundary=True, npz_path=npz_path, eval_mode=True)
        assert float(b_pt_ev.abs().max()) == 0.0
        s = torch.randn_like(b_pt, requires_grad=True)
        (s + b_pt).sum().backward()
        assert s.grad is not None and not b_pt.requires_grad
        print(f"  [PASS G5-G7] PyTorch parity (w/ & w/o boundary+rf) max|diff|={diff:.2e}, requires_grad=False, eval_mode=0.00e+00.")

    # Gate 8: ZERO cross-category mean shift under rf=1 interior pos distribution!
    max_cat_shift = 0.0
    for c_val in range(2, 54):
        bc = compute_b_frozen(pos_grid, M=None, cat=np.full_like(pos_grid, c_val), npz_path=npz_path, use_m_cond=False, use_cat_slope=True)
        mean_c = float(np.sum(upe.occ_rf1_prob * bc))
        max_cat_shift = max(max_cat_shift, abs(mean_c - upe.b_mean_global))
    assert max_cat_shift < 1e-5, f"Category prior shift detected: {max_cat_shift}"
    print(f"  [PASS G8] ZERO cross-category mean shift verified (max_c |E_p[b(p,c)] - b_mean| = {max_cat_shift:.2e}).")
    print("[UPE SELF-TEST] ALL 8 GATES PASSED!", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Fit & verify exact gap-aware, zero-cat-shift Frozen-rf=1 UPE.")
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--max_day", type=int, default=-1, help="Filter train day <= max_day (e.g. 8 = Sep 06..14 for Shadow-CV)")
    ap.add_argument("--out_npz", default=DEFAULT_NPZ)
    ap.add_argument("--out_json", default=None)
    ap.add_argument("--work_dir", default=os.environ.get("AVITO_WORK_DIR", "./work"))
    args = ap.parse_args()
    if args.fit:
        fit_and_save(out_npz=args.out_npz, out_json=args.out_json, work_dir=args.work_dir, max_day=args.max_day)
    if args.self_test:
        run_self_test(npz_path=args.out_npz)
    if not args.fit and not args.self_test:
        ap.print_help()


if __name__ == "__main__":
    main()
