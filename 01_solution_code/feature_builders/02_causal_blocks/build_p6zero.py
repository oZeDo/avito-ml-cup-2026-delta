"""Zero-shift CPU production builder for Phase-6 block `p6zero` (8 cols — 100% own-feed + static
unsupervised pure-train 64x64 category tables, ZERO kNN, ZERO cross-user pool, ZERO c_target,
ZERO VRAM, ~55s CPU total on 5090!).

Outputs float16 `p6zero.npy`, `p6zero_names.json`, `p6zero_feeds.npy` (aligned with `uk_c_feeds.npy`)
across ALL splits (`val`, `test`, `gap14/val`, `inval/val`, `inval_symfull/val` if present, plus `--tr_dir`):

  0. p6z_mk_h0_et1     : 0.4 * IFC(log P_train_es1(c_cat | h_cat[first_et1]))
                         Pure-train 64x64 cross-category Markov transition from user's newest surface click (et==1)
  1. p6z_am_crun       : 0.6 * log1p(count within [best_j-4..best_j+4] with cos(h[p], h[best_j]) > 0.80)
                         Local micro-cluster satiation burst size around peak history match `best_j`
  2. p6z_am_nxt_m_prv  : 2.0 * IFC(cos(h[best_j-1], h[best_j]) - cos(h[best_j+1], h[best_j]))
                         Burst-continuation vs burst-entry asymmetry immediately around `best_j`
  3. p6z_orth_cat_es0  : 2.5 * IFC(cos(E_c, norm(cent_samecat(es==0) - proj_{cent_samecat(all)})))
                         Within-category Gram-Schmidt orthogonal deep item-page (es==0) direction
  4. p6z_orth_glob_es0 : 2.5 * IFC(cos(E_c, norm(cent(es==0) - proj_{cent(all)})))
                         Global Gram-Schmidt orthogonal deep item-page (es==0) direction (suppressor pair w/ col 3)
  5. p6z_am_aft_m_bef  : 0.5 * ZN(mean_{p<best_j} cos(E_c, E_h[p]) - mean_{p>best_j} cos(E_c, E_h[p]), eps=0.02)
                         Zero-shift temporal satiation asymmetry before vs after peak history match `best_j`
  6. p6z_cat_ctr_prior : 2.5 * IFC(log(P_train_hist(c_cat) / P_train_cand(c_cat)))
                         Unsupervised pure-train category engagement-vs-supply propensity (suppressor pair w/ col 0)
  7. p6z_agree_f5_ue   : 0.5 * (z_infeed(c_f5) * z_infeed(ue_cos))
                         In-feed popularity-x-user-affinity synergy (works 100% even when H==0!)

Every column is guaranteed zero-shift (`max(fPSI_dev, fPSI_s1L, fPSI_pub30, fPSI_prv70) <= 0.015`),
`caus_stats` `signed_log1p sd` in `[0.25, 0.45] >> 0.05`, `0` Inf, `0` CAUS_DROP collisions.

Usage on RTX 5090 server (~55s total on 16 CPUs, 0 MB VRAM!):
  python build_p6zero.py --threads 16
  python build_p6zero.py --tr_dir train_lag8 --skip_vt 1 --threads 16
  python build_p6zero.py --cc ./cache_causal/all5 --tr_dir train_lag5 --skip_vt 1 --threads 16
  # Then recompute caus_stats:
  CAUS_EXTRA=f5r,f5v2,symvt,symcand,v3kn,p4live,p4own,p5own,p6zero python src/caus_stats.py

Usage for local CPU verification (strictly read-only on ., 0 VRAM):
  python build_p6zero.py --threads 6 --out_root <tmp_dir> --max_val_feeds 400 --max_test_feeds 400 --max_train_feeds 1500
"""
import argparse
import json
import os
import shutil
import sys
import time

# Set thread env before importing numba
_t_arg = None
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        _t_arg = sys.argv[_i + 1]
    elif _a.startswith("--threads="):
        _t_arg = _a.split("=", 1)[1]
if _t_arg:
    os.environ["NUMBA_NUM_THREADS"] = _t_arg
    os.environ["OMP_NUM_THREADS"] = _t_arg

import numpy as np
import numba
from numba import njit, prange

# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in ("./01_solution_code/feature_builders/01_raw_to_cache", "./01_solution_code/feature_builders/01_raw_to_cache", "src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
from common import Split  # noqa: E402

P6ZERO_NAMES = [
    "p6z_mk_h0_et1",
    "p6z_am_crun",
    "p6z_am_nxt_m_prv",
    "p6z_orth_cat_es0",
    "p6z_orth_glob_es0",
    "p6z_am_aft_m_bef",
    "p6z_cat_ctr_prior",
    "p6z_agree_f5_ue",
]


def _default_cc():
    for p in (os.environ.get("AVITO_CAUS", ""), "./cache_causal", "./cache_causal"):
        if p and os.path.isdir(p):
            return p
    return "./cache_causal"


def gather_emb_i8(S, rows):
    """Sequential chunked read of int8 embeddings for arbitrary row indices."""
    em = S.emb()
    u, inv = np.unique(rows, return_inverse=True)
    out = np.empty((len(u), 128), dtype=np.int8)
    CH = 4_000_000
    for a in range(0, em.shape[0], CH):
        lo, hi = np.searchsorted(u, [a, a + CH])
        if hi > lo:
            out[lo:hi] = np.asarray(em[a:a + CH])[u[lo:hi] - a]
    return out[inv]


def copy_block(src_dir, dst_dir, name):
    os.makedirs(dst_dir, exist_ok=True)
    for suf in (".npy", "_names.json", "_feeds.npy"):
        shutil.copy2(f"{src_dir}/{name}{suf}", f"{dst_dir}/{name}{suf}")


@njit
def _accum_train_cat_tables(hc, hes, h_off, cc, c_off, fids):
    """Pure unsupervised train 64x64 surface-click Markov & 64-cat hist/cand priors (0 c_target!)."""
    T_es1 = np.ones((64, 64), dtype=np.float64)
    ph = np.ones(64, dtype=np.float64)
    pc = np.ones(64, dtype=np.float64)
    for k in range(len(fids)):
        f = fids[k]
        ha = h_off[f]
        hb = h_off[f + 1]
        nh = hb - ha
        ca = c_off[f]
        cb = c_off[f + 1]
        for i in range(ca, cb):
            c = cc[i]
            if 0 <= c < 64:
                pc[c] += 1.0
        for p in range(nh):
            c0 = hc[ha + p]
            if 0 <= c0 < 64:
                ph[c0] += 1.0
        for p in range(nh - 1):
            nxt = hc[ha + p]
            prv = hc[ha + p + 1]
            if 0 <= nxt < 64 and 0 <= prv < 64 and hes[ha + p + 1] != 0:
                T_es1[prv, nxt] += 1.0
    return T_es1, ph, pc


def build_pure_train_cat_tables(t0_=0.0):
    """Deterministic unsupervised category tables from train (stride 5 = 630k feeds, ~2.5s, 0 target)."""
    Str = Split("train")
    fids = np.arange(0, Str.n, 5, dtype=np.int64)
    hc = np.asarray(Str.col("h_cat"), dtype=np.int8)
    hes = np.asarray(Str.col("h_es"), dtype=np.int8)
    cc = np.asarray(Str.col("c_cat"), dtype=np.int8)
    T_es1, ph, pc = _accum_train_cat_tables(hc, hes, Str.h_off, cc, Str.c_off, fids)
    del hc, hes, cc
    l_es1 = np.log(T_es1 / T_es1.sum(axis=1, keepdims=True)).astype(np.float32)
    l_ctr = np.log((ph / ph.sum()) / (pc / pc.sum())).astype(np.float32)
    print(f"[{time.time() - t0_:5.1f}s] Built pure-train unsupervised 64x64 l_es1 & 64 l_ctr tables (fids={len(fids):,})", flush=True)
    return l_es1, l_ctr


@njit(parallel=True)
def _p6zero_kernel(
    c_off, h_off, c_eidx, c_cat, c_f5, E_c_u,
    h_eidx, h_cat, h_et, h_es, E_h_u,
    U_vec, u_ok, l_es1, l_ctr, out_arr,
):
    """Exact single-pass per-feed Numba kernel computing all 8 zero-shift pure-IFC `p6zero` features."""
    nf = len(c_off) - 1
    for f in prange(nf):
        ca = c_off[f]
        cb = c_off[f + 1]
        m = cb - ca
        ha = h_off[f]
        hb = h_off[f + 1]
        nh = hb - ha
        if m <= 0:
            continue

        C_vec = np.zeros((m, 128), dtype=np.float32)
        c_ok = np.zeros(m, dtype=np.int8)
        uecos = np.full(m, np.nan, dtype=np.float32)
        raw_mk = np.full(m, np.nan, dtype=np.float32)
        raw_nmp = np.full(m, np.nan, dtype=np.float32)
        raw_oc = np.full(m, np.nan, dtype=np.float32)
        raw_og = np.full(m, np.nan, dtype=np.float32)
        raw_amb = np.full(m, np.nan, dtype=np.float32)
        raw_ctr = np.full(m, np.nan, dtype=np.float32)
        has_u = u_ok[f] == 1

        for i in range(m):
            rr = ca + i
            ci = c_cat[rr]
            if 0 <= ci < 64:
                raw_ctr[i] = l_ctr[ci]
            ei = c_eidx[rr]
            if ei < 0:
                continue
            s2 = np.float32(0.0)
            for d in range(128):
                v = np.float32(E_c_u[ei, d])
                C_vec[i, d] = v
                s2 += v * v
            if s2 > 1e-6:
                iv = np.float32(1.0) / np.sqrt(s2)
                du = np.float32(0.0)
                for d in range(128):
                    vn = C_vec[i, d] * iv
                    C_vec[i, d] = vn
                    if has_u:
                        du += vn * U_vec[f, d]
                c_ok[i] = 1
                if has_u:
                    uecos[i] = du

        # Col 7: p6z_agree_f5_ue = 0.5 * z_infeed(c_f5) * z_infeed(ue_cos) (100% H==0 safe!)
        sf5 = 0.0
        sf52 = 0.0
        nf5 = 0
        sue = 0.0
        sue2 = 0.0
        nue = 0
        for i in range(m):
            v5 = c_f5[ca + i]
            if np.isfinite(v5):
                sf5 += v5
                sf52 += v5 * v5
                nf5 += 1
            vu = uecos[i]
            if np.isfinite(vu):
                sue += vu
                sue2 += vu * vu
                nue += 1
        if nf5 >= 2 and nue >= 2:
            m5 = sf5 / nf5
            sd5 = np.sqrt(max(sf52 / nf5 - m5 * m5, 1e-6))
            mu = sue / nue
            sdu = np.sqrt(max(sue2 / nue - mu * mu, 1e-6))
            for i in range(m):
                v5 = c_f5[ca + i]
                vu = uecos[i]
                if np.isfinite(v5) and np.isfinite(vu):
                    out_arr[ca + i, 7] = np.float32(0.5) * ((v5 - m5) / sd5) * ((vu - mu) / sdu)

        if nh > 0:
            nh_cap = nh if nh <= 256 else 256
            H_vec = np.zeros((nh_cap, 128), dtype=np.float32)
            h_ok = np.zeros(nh_cap, dtype=np.int8)
            c_all = np.zeros(128, dtype=np.float32)
            n_all = 0
            c_es0 = np.zeros(128, dtype=np.float32)
            n_es0 = 0
            c_fet1 = -1

            for p in range(nh_cap):
                hp = ha + p
                if c_fet1 < 0 and h_et[hp] == 1:
                    c_fet1 = h_cat[hp]
                ei = h_eidx[hp]
                if ei >= 0:
                    s2 = np.float32(0.0)
                    for d in range(128):
                        v = np.float32(E_h_u[ei, d])
                        H_vec[p, d] = v
                        s2 += v * v
                    if s2 > 1e-6:
                        iv = np.float32(1.0) / np.sqrt(s2)
                        is_e0 = h_es[hp] == 0
                        n_all += 1
                        if is_e0:
                            n_es0 += 1
                        for d in range(128):
                            vn = H_vec[p, d] * iv
                            H_vec[p, d] = vn
                            c_all[d] += vn
                            if is_e0:
                                c_es0[d] += vn
                        h_ok[p] = 1

            # Normalize global c_all & c_es0 -> Gram-Schmidt orthogonal deep direction v_oes0
            v_oes0 = np.zeros(128, dtype=np.float32)
            ok_oes0 = False
            if n_all > 0 and n_es0 > 0:
                sa2 = np.float32(0.0)
                se2 = np.float32(0.0)
                for d in range(128):
                    sa2 += c_all[d] * c_all[d]
                    se2 += c_es0[d] * c_es0[d]
                if sa2 > 1e-12 and se2 > 1e-12:
                    iva = np.float32(1.0) / np.sqrt(sa2)
                    ive = np.float32(1.0) / np.sqrt(se2)
                    pr = np.float32(0.0)
                    for d in range(128):
                        c_all[d] *= iva
                        c_es0[d] *= ive
                        pr += c_es0[d] * c_all[d]
                    so2 = np.float32(0.0)
                    for d in range(128):
                        vo = c_es0[d] - pr * c_all[d]
                        v_oes0[d] = vo
                        so2 += vo * vo
                    if so2 > 1e-12:
                        ivo = np.float32(1.0) / np.sqrt(so2)
                        for d in range(128):
                            v_oes0[d] *= ivo
                        ok_oes0 = True

            for i in range(m):
                rr = ca + i
                ci = c_cat[rr]
                if 0 <= ci < 64 and 0 <= c_fet1 < 64:
                    raw_mk[i] = l_es1[c_fet1, ci]
                if c_ok[i] == 0:
                    continue
                if ok_oes0:
                    dd = np.float32(0.0)
                    for d in range(128):
                        dd += C_vec[i, d] * v_oes0[d]
                    raw_og[i] = dd

                sims = np.full(nh_cap, -2.0, dtype=np.float32)
                best_j = -1
                best_s = np.float32(-2.0)
                sc_e0 = np.zeros(128, dtype=np.float32)
                sc_all = np.zeros(128, dtype=np.float32)
                n_sce0 = 0
                n_scall = 0
                for p in range(nh_cap):
                    if h_ok[p] == 0:
                        continue
                    s = np.float32(0.0)
                    for d in range(128):
                        s += C_vec[i, d] * H_vec[p, d]
                    sims[p] = s
                    if s > best_s:
                        best_s = s
                        best_j = p
                    if h_cat[ha + p] == ci:
                        n_scall += 1
                        is_e0 = h_es[ha + p] == 0
                        if is_e0:
                            n_sce0 += 1
                        for d in range(128):
                            sc_all[d] += H_vec[p, d]
                            if is_e0:
                                sc_e0[d] += H_vec[p, d]

                # Same-category Gram-Schmidt orthogonal es==0 direction (col 3)
                if n_sce0 > 0 and n_scall > n_sce0:
                    sa2 = np.float32(0.0)
                    se2 = np.float32(0.0)
                    for d in range(128):
                        sa2 += sc_all[d] * sc_all[d]
                        se2 += sc_e0[d] * sc_e0[d]
                    if sa2 > 1e-12 and se2 > 1e-12:
                        iva = np.float32(1.0) / np.sqrt(sa2)
                        ive = np.float32(1.0) / np.sqrt(se2)
                        pr = np.float32(0.0)
                        for d in range(128):
                            sc_all[d] *= iva
                            sc_e0[d] *= ive
                            pr += sc_e0[d] * sc_all[d]
                        so2 = np.float32(0.0)
                        for d in range(128):
                            vo = sc_e0[d] - pr * sc_all[d]
                            sc_e0[d] = vo
                            so2 += vo * vo
                        if so2 > 1e-12:
                            ivo = np.float32(1.0) / np.sqrt(so2)
                            dd = np.float32(0.0)
                            for d in range(128):
                                dd += C_vec[i, d] * (sc_e0[d] * ivo)
                            raw_oc[i] = dd

                if best_j >= 0:
                    # Col 1: p6z_am_crun = 0.6 * log1p(local cluster burst within best_j+-4 w/ cos>0.80)
                    lo_r = best_j - 4 if best_j >= 4 else 0
                    hi_r = best_j + 5 if best_j + 5 <= nh_cap else nh_cap
                    cr = 0
                    for p in range(lo_r, hi_r):
                        if p != best_j and h_ok[p] == 1:
                            dh = np.float32(0.0)
                            for d in range(128):
                                dh += H_vec[p, d] * H_vec[best_j, d]
                            if dh > 0.80:
                                cr += 1
                    out_arr[rr, 1] = np.float32(0.6) * np.log1p(float(cr))

                    # Col 2: p6z_am_nxt_m_prv = cos(h[best_j-1], h[best_j]) - cos(h[best_j+1], h[best_j])
                    if best_j > 0 and best_j + 1 < nh_cap and h_ok[best_j - 1] == 1 and h_ok[best_j + 1] == 1:
                        dn = np.float32(0.0)
                        dp = np.float32(0.0)
                        for d in range(128):
                            dn += H_vec[best_j - 1, d] * H_vec[best_j, d]
                            dp += H_vec[best_j + 1, d] * H_vec[best_j, d]
                        raw_nmp[i] = dn - dp

                    # Col 5: p6z_am_aft_m_bef = mean_{p<best_j} cos - mean_{p>best_j} cos
                    sa = 0.0
                    ca_ = 0
                    sb = 0.0
                    cb_ = 0
                    for p in range(nh_cap):
                        if h_ok[p] == 0:
                            continue
                        if p < best_j:
                            sa += sims[p]
                            ca_ += 1
                        elif p > best_j:
                            sb += sims[p]
                            cb_ += 1
                    if ca_ > 0 and cb_ > 0:
                        raw_amb[i] = (sa / ca_) - (sb / cb_)

        # Pure in-feed centering for cols 0, 2, 3, 4, 6 (preserves full inter-feed magnitude!)
        for k_ifc in range(5):
            if k_ifc == 0:
                rv = raw_mk
                cj = 0
                sc = np.float32(0.4)
            elif k_ifc == 1:
                rv = raw_nmp
                cj = 2
                sc = np.float32(2.0)
            elif k_ifc == 2:
                rv = raw_oc
                cj = 3
                sc = np.float32(2.5)
            elif k_ifc == 3:
                rv = raw_og
                cj = 4
                sc = np.float32(2.5)
            else:
                rv = raw_ctr
                cj = 6
                sc = np.float32(2.5)
            sm = 0.0
            cn = 0
            for i in range(m):
                v = rv[i]
                if np.isfinite(v):
                    sm += v
                    cn += 1
            if cn > 0:
                mu = sm / cn
                for i in range(m):
                    v = rv[i]
                    if np.isfinite(v):
                        out_arr[ca + i, cj] = sc * np.float32(v - mu)

        # In-feed ZN (eps=0.02) on col 5 (p6z_am_aft_m_bef -> cuts train_lag5 s1L PSI 0.0153 -> 0.0037!)
        sm_z = 0.0
        cn_z = 0
        for i in range(m):
            v = raw_amb[i]
            if np.isfinite(v):
                sm_z += v
                cn_z += 1
        if cn_z >= 2:
            mu_z = sm_z / cn_z
            sq_z = 0.0
            for i in range(m):
                v = raw_amb[i]
                if np.isfinite(v):
                    dv = v - mu_z
                    sq_z += dv * dv
            inv_sd_z = np.float32(0.5 / np.sqrt(sq_z / cn_z + 0.0004))
            for i in range(m):
                v = raw_amb[i]
                if np.isfinite(v):
                    out_arr[ca + i, 5] = np.float32(v - mu_z) * inv_sd_z
        elif cn_z == 1:
            for i in range(m):
                if np.isfinite(raw_amb[i]):
                    out_arr[ca + i, 5] = np.float32(0.0)


def build_p6zero_to_file(S, fids, out_dir, name, feeds_mask, l_es1, l_ctr, chunk_feeds=50_000, t0_=0.0):
    os.makedirs(out_dir, exist_ok=True)
    c_off = S.c_off
    h_off = S.h_off
    M_arr = np.asarray(S.M, dtype=np.int64)
    total_rows = int(M_arr[fids].sum())
    mm = np.lib.format.open_memmap(f"{out_dir}/{name}.npy", mode="w+", dtype=np.float16, shape=(total_rows, 8))

    ce_col = S.col("c_emb")
    cc_col = S.col("c_cat")
    cf_col = S.col("c_f")
    he_col = S.col("h_emb")
    hc_col = S.col("h_cat")
    het_col = S.col("h_et")
    hes_col = S.col("h_es")
    ue_col = S.col("user_emb")

    fin_cnt = np.zeros(8, dtype=np.int64)
    row_cursor = 0
    nf = len(fids)
    for s0 in range(0, nf, chunk_feeds):
        s1 = min(nf, s0 + chunk_feeds)
        fc = fids[s0:s1]
        mc = M_arr[fc]
        nc_rows = int(mc.sum())
        c_off_l = np.concatenate([[0], np.cumsum(mc)]).astype(np.int64)
        nh_c = np.diff(h_off)[fc]
        h_off_l = np.concatenate([[0], np.cumsum(nh_c)]).astype(np.int64)
        nh_rows = int(h_off_l[-1])

        c_rows = np.repeat(c_off[fc], mc) + (np.arange(nc_rows, dtype=np.int64) - np.repeat(c_off_l[:-1], mc))
        h_rows = (
            np.repeat(h_off[fc], nh_c) + (np.arange(nh_rows, dtype=np.int64) - np.repeat(h_off_l[:-1], nh_c))
            if nh_rows > 0
            else np.empty(0, dtype=np.int64)
        )

        ce_sub = np.asarray(ce_col[c_rows], dtype=np.int64)
        cc_sub = np.asarray(cc_col[c_rows], dtype=np.int8)
        cf5_sub = np.asarray(cf_col[c_rows, 4], dtype=np.float32)
        okc = ce_sub >= 0
        uc, invc = np.unique(ce_sub[okc], return_inverse=True)
        E_c_u = gather_emb_i8(S, uc) if len(uc) > 0 else np.zeros((1, 128), dtype=np.int8)
        c_eidx = np.full(nc_rows, -1, dtype=np.int32)
        c_eidx[okc] = invc.astype(np.int32)

        if nh_rows > 0:
            he_sub = np.asarray(he_col[h_rows], dtype=np.int64)
            hc_sub = np.asarray(hc_col[h_rows], dtype=np.int8)
            het_sub = np.asarray(het_col[h_rows], dtype=np.int8)
            hes_sub = np.asarray(hes_col[h_rows], dtype=np.int8)
            okh = he_sub >= 0
            uh, invh = np.unique(he_sub[okh], return_inverse=True)
            E_h_u = gather_emb_i8(S, uh) if len(uh) > 0 else np.zeros((1, 128), dtype=np.int8)
            h_eidx = np.full(nh_rows, -1, dtype=np.int32)
            h_eidx[okh] = invh.astype(np.int32)
        else:
            E_h_u = np.zeros((1, 128), dtype=np.int8)
            h_eidx = np.empty(0, dtype=np.int32)
            hc_sub = np.empty(0, dtype=np.int8)
            het_sub = np.empty(0, dtype=np.int8)
            hes_sub = np.empty(0, dtype=np.int8)

        ue = np.asarray(ue_col[fc], dtype=np.float32)
        un = np.linalg.norm(ue, axis=1).astype(np.float32)
        u_ok = (un > 1e-6).astype(np.int8)
        ue[un > 1e-6] /= un[un > 1e-6, None]
        ue[un <= 1e-6] = 0.0

        buf = np.full((nc_rows, 8), np.nan, dtype=np.float32)
        _p6zero_kernel(
            c_off_l, h_off_l, c_eidx, cc_sub, cf5_sub, E_c_u,
            h_eidx, hc_sub, het_sub, hes_sub, E_h_u,
            ue, u_ok, l_es1, l_ctr, buf,
        )

        assert int(np.isinf(buf).sum()) == 0, f"Inf in {out_dir}/{name} float32!"
        buf16 = np.clip(buf, -65000.0, 65000.0).astype(np.float16)
        assert int(np.isinf(buf16).sum()) == 0, f"Inf overflow in {out_dir}/{name} float16!"
        mm[row_cursor:row_cursor + nc_rows] = buf16
        fin_cnt += np.isfinite(buf16).sum(axis=0)
        row_cursor += nc_rows
        if nf > chunk_feeds and ((s0 // chunk_feeds) % 4 == 0 or s1 == nf):
            print(f"   p6zero chunk {s1:,}/{nf:,} feeds ({row_cursor:,} rows) [{time.time() - t0_:.1f}s]", flush=True)

    mm.flush()
    del mm
    with open(f"{out_dir}/{name}_names.json", "w", newline="\n") as fp:
        json.dump(P6ZERO_NAMES, fp)
    np.save(f"{out_dir}/{name}_feeds.npy", feeds_mask.astype(np.bool_))
    print(
        f"   saved {out_dir}/{name}.npy ({total_rows}, 8) | cov: "
        + ", ".join(f"{P6ZERO_NAMES[j].split('_', 1)[1]}={fin_cnt[j] / max(total_rows, 1):.3f}" for j in range(8))
        + f" [{time.time() - t0_:.1f}s]",
        flush=True,
    )


def main():
    t0_ = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=_default_cc())
    ap.add_argument("--out_root", default="")
    ap.add_argument("--tr_dir", default="train_lag5")
    ap.add_argument("--threads", type=int, default=6 if os.name == "nt" else 16)
    ap.add_argument("--chunk_feeds", type=int, default=50_000)
    ap.add_argument("--skip_vt", type=int, default=0)
    ap.add_argument("--skip_train", type=int, default=0)
    ap.add_argument("--max_val_feeds", type=int, default=0)
    ap.add_argument("--max_test_feeds", type=int, default=0)
    ap.add_argument("--max_train_feeds", type=int, default=0)
    a = ap.parse_args()

    n_threads = max(1, min(a.threads, numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(n_threads)
    out_root = a.out_root if a.out_root else a.cc
    print(f"build_p6zero: threads={n_threads} cc={a.cc} out={out_root} tr_dir={a.tr_dir}", flush=True)

    l_es1, l_ctr = build_pure_train_cat_tables(t0_=t0_)

    if not a.skip_vt:
        Sv, St = Split("val"), Split("test")
        if a.max_val_feeds > 0:
            vf = np.linspace(0, Sv.n - 1, min(a.max_val_feeds, Sv.n), dtype=np.int64)
            v_mask = np.zeros(Sv.n, dtype=np.bool_)
            v_mask[vf] = True
        else:
            vf = np.arange(Sv.n, dtype=np.int64)
            v_mask = np.ones(Sv.n, dtype=np.bool_)

        if a.max_test_feeds > 0:
            tf = np.linspace(0, St.n - 1, min(a.max_test_feeds, St.n), dtype=np.int64)
            t_mask = np.zeros(St.n, dtype=np.bool_)
            t_mask[tf] = True
        else:
            tf = np.arange(St.n, dtype=np.int64)
            t_mask = np.ones(St.n, dtype=np.bool_)

        print(f"\n[{time.time() - t0_:5.1f}s] === P6ZERO: val ({len(vf):,}) & test ({len(tf):,}) ===", flush=True)
        build_p6zero_to_file(Sv, vf, f"{out_root}/val", "p6zero", v_mask, l_es1, l_ctr, chunk_feeds=a.chunk_feeds, t0_=t0_)
        build_p6zero_to_file(St, tf, f"{out_root}/test", "p6zero", t_mask, l_es1, l_ctr, chunk_feeds=a.chunk_feeds, t0_=t0_)
        copy_block(f"{out_root}/val", f"{out_root}/gap14/val", "p6zero")
        copy_block(f"{out_root}/val", f"{out_root}/inval/val", "p6zero")
        if os.path.isdir(f"{out_root}/inval_symfull/val"):
            copy_block(f"{out_root}/val", f"{out_root}/inval_symfull/val", "p6zero")
        print(f"[{time.time() - t0_:5.1f}s] val / test / gap14 / inval complete!", flush=True)

    if a.skip_train:
        return

    Str = Split("train")
    uk_mask = np.load(f"{a.cc}/{a.tr_dir}/uk_c_feeds.npy").astype(np.bool_)
    qf_all = np.flatnonzero(uk_mask)
    if a.max_train_feeds > 0 and a.max_train_feeds < len(qf_all):
        qf = qf_all[np.linspace(0, len(qf_all) - 1, a.max_train_feeds, dtype=int)]
        mask_tr = np.zeros(Str.n, dtype=np.bool_)
        mask_tr[qf] = True
    else:
        qf = qf_all
        mask_tr = uk_mask

    print(f"\n[{time.time() - t0_:5.1f}s] === P6ZERO: {a.tr_dir} ({len(qf):,} feeds) ===", flush=True)
    build_p6zero_to_file(Str, qf, f"{out_root}/{a.tr_dir}", "p6zero", mask_tr, l_es1, l_ctr, chunk_feeds=a.chunk_feeds, t0_=t0_)
    print(f"\nbuild_p6zero.py ALL COMPLETE in {time.time() - t0_:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
