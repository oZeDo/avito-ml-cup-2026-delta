"""GPU/CPU production builder for verified Phase-4 zero-shift blocks `p4live` (6 cols) & `p4own` (6 cols) (verified  PASS).

Outputs TWO cleanly separable float16 blocks (each with `{blk}.npy`, `{blk}_names.json`, `{blk}_feeds.npy`
aligned with `uk_c_feeds.npy`) across ALL 5 splits (`val`, `test`, `gap14/val`, `inval/val`, `train_lag5`,
plus `inval_symfull/val` if present):

Block 1: `p4live` (6 cols — 100% live symmetric other-user, ZERO c_target, ZERO train-item staleness,
safe for BOTH Stage-2 and joint_s1 C6; strict j != i AND exact Law-of-Cosines leave-one-user-out u_g != u_f!):
  0. p4l_dp2_ldeep     : 3.0 * (dp2_ldeep_norm - 1.45)              w-mean log1p(n_deep) in live multi-buyer deep>=2 clones (moment-matched)
  1. p4l_ukcl_hmc_max  : 8.0 * infeed_center(ukcl_h_max - ukcl_c_max)  in-feed centered Avito user_emb buyer-minus-viewer max cos (strict LOO)
  2. p4l_ukcl_hmc_wcos : 10.0 * infeed_center(ukcl_h_wcos - ukcl_c_wcos) in-feed centered Avito user_emb buyer-minus-viewer wcos (strict LOO)
  3. p4l_ukcl_c_wcos   : 8.0 * infeed_center(ukcl_c_wcos)           in-feed centered Avito user_emb viewer clone wcos (strict LOO)
  4. p4l_fc2_cos32_gap : 10.0 * (1.0 - fc2_cos_mean)                mean cosine gap to top-32 live multi-buyer fclk>=2 clones
  5. p4l_sym_et9       : 10.0 * log1p(other_user_et9_cnt)           strict u_g != u_f live h_et==9 count (missed by fs_c 0..7 bug)

Block 2: `p4own` (6 cols — 100% strictly own-history & own-slate, ZERO cross-user dependence, 0 kNN;
in-feed centered/z-scored cosines eliminate BOTH the +0.04 train-vs-val cosine offset AND the ordered-vs-rand spread gap!):
  0. p4o_uh_cos_sc_top3  : 0.5 * infeed_zscore(uh_cos_sc_top3, eps=0.015) in-feed z-scored mean top-3 cos over strictly h_cat == c_cat
  1. p4o_uh_argmax_deep  : 1.0 if argmax_j cos(E_X, E_h[j]) has 2<=h_et<=9 else 0.0
  2. p4o_uh_cos_sc_m_dc  : 3.0 * infeed_center(sc_mean - dc_mean)   in-feed centered same-cat minus diff-cat history cos
  3. p4o_fd_centroid_sim : 4.0 * infeed_center(fd_centroid_sim)     in-feed centered cos to feed candidate centroid (matches fh.npy!)
  4. p4o_hs_max_et2      : 3.0 * infeed_center(hs_max_et2)          in-feed centered max cos over strictly h_et == 2 (matches fh.npy!)
  5. p4o_hs_max_et3      : 3.0 * infeed_center(hs_max_et3)          in-feed centered max cos over strictly h_et == 3 (matches fh.npy!)

Scaling guarantees every single column has caus_stats.py signed_log1p sd in [0.085, 0.36] >> 0.05 floor.
Guardrail #1: `ukcl_*` enforces exact Law-of-Cosines leave-one-user-out (u_g != u_f) across both
own feed and multi-feed users; `train_lag5` uses density-matched 8-active-day randomized sensor windows
(`d=0..7` for d<=4 queries, `d=4..13` for d>=5 queries, matching val+test's exact 8 active days & 43,018 feeds!).

Usage on RTX 5090 server (~2 min total, <2 GB VRAM):
  python build_p4_core12.py --threads 16
  # For all5/train_lag5:
  python build_p4_core12.py --cc ./cache_causal/all5 --tr_dir train_lag5 --skip_vt 1 --threads 16
  # Then recompute caus_stats:
  CAUS_EXTRA=f5r,f5v2,symvt,symcand,v3kn,p4live python src/caus_stats.py

Usage for local CPU verification (strictly read-only on ., 0 VRAM):
  python build_p4_core12.py --device cpu --threads 6 --rgrid 0 --out_root <tmp_dir> --max_val_feeds 250 --max_test_feeds 250 --max_train_feeds 800
"""
import argparse
import gc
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
import torch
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

DAY = 86400
# Exact log1p(n_users)-weighted moments of log1p(n_deep) on canonical val+test dp2 (158,032 items):
# Moment-matching every dp2 pool to these 2 constants is exact 1.0000 identity on val/test while
# eliminating window-density shift on train_lag5 & inval/val!
CANON_DP2_MU = 1.47334
CANON_DP2_SD = 0.43434

P4LIVE_NAMES = [
    "p4l_dp2_ldeep",
    "p4l_ukcl_hmc_max",
    "p4l_ukcl_hmc_wcos",
    "p4l_ukcl_c_wcos",
    "p4l_fc2_cos32_gap",
    "p4l_sym_et9",
]
P4OWN_NAMES = [
    "p4o_uh_cos_sc_top3",
    "p4o_uh_argmax_deep",
    "p4o_uh_cos_sc_m_dc",
    "p4o_fd_centroid_sim",
    "p4o_hs_max_et2",
    "p4o_hs_max_et3",
]


def _default_cc():
    for p in (os.environ.get("AVITO_CAUS", ""), "./cache_causal", "./cache_causal"):
        if p and os.path.isdir(p):
            return p
    return "./cache_causal"


def _default_w():
    for p in (
        os.environ.get("W", ""),
        "/workspace/avito/avito_work",
        "./work_local/avito_work",
        "./work_local/avito_work",
        "./work",
    ):
        if p and os.path.isdir(p):
            return p
    return "/workspace/avito/avito_work"


def day_off_arr(ts):
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // DAY
    return d - int(d.min())


def rows_of(S, feeds):
    m = np.asarray(S.M, dtype=np.int64)[feeds]
    n = int(m.sum())
    st = np.concatenate([[0], np.cumsum(m)])
    rq = np.repeat(S.c_off[feeds], m) + (np.arange(n, dtype=np.int64) - np.repeat(st[:-1], m))
    fq = np.repeat(feeds, m)
    return rq, fq, st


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


def norm_user_emb(ue_i8):
    ue = np.asarray(ue_i8, dtype=np.float32)
    nrm = np.linalg.norm(ue, axis=1)
    ok = nrm > 1e-6
    ue[ok] /= nrm[ok, None]
    ue[~ok] = 0.0
    return ue, ok


def prep_unique_queries(S, rq):
    it = np.asarray(S.col("c_item")[rq], dtype=np.int64)
    ct = np.asarray(S.col("c_cat")[rq], dtype=np.int64)
    eb = np.asarray(S.col("c_emb")[rq], dtype=np.int64)
    u, first, inv = np.unique(it, return_index=True, return_inverse=True)
    uc = ct[first]
    ue = eb[first]
    ok = (u > 0) & (ue >= 0)
    E_i8 = np.zeros((len(u), 128), dtype=np.int8)
    if ok.any():
        E_i8[ok] = gather_emb_i8(S, ue[ok])
    return dict(u=u, uc=uc, ok=ok, E_i8=E_i8, inv=inv, it=it)


def save_block(d, name, names_list, arr, feeds_mask):
    os.makedirs(d, exist_ok=True)
    assert int(np.isinf(arr).sum()) == 0, f"{d}/{name} has Inf!"
    arr16 = arr.astype(np.float16)
    assert int(np.isinf(arr16).sum()) == 0, f"{d}/{name} overflowed float16!"
    np.save(f"{d}/{name}.npy", arr16)
    with open(f"{d}/{name}_names.json", "w", newline="\n") as fp:
        json.dump(names_list, fp)
    np.save(f"{d}/{name}_feeds.npy", feeds_mask.astype(np.bool_))
    fin = np.isfinite(arr16)
    print(
        f"   saved {d}/{name}.npy {arr16.shape} | cov: "
        + ", ".join(f"{names_list[j].split('_', 1)[1]}={fin[:, j].mean():.3f}" for j in range(len(names_list))),
        flush=True,
    )


def copy_block(src_dir, dst_dir, name):
    os.makedirs(dst_dir, exist_ok=True)
    for suf in (".npy", "_names.json", "_feeds.npy"):
        shutil.copy2(f"{src_dir}/{name}{suf}", f"{dst_dir}/{name}{suf}")


def ensure_symlinks(src_dir, dst_dir, skip_prefixes):
    os.makedirs(dst_dir, exist_ok=True)
    if not os.path.isdir(src_dir):
        return
    for fn in os.listdir(src_dir):
        if any(fn.startswith(p) for p in skip_prefixes) or os.path.lexists(f"{dst_dir}/{fn}"):
            continue
        try:
            os.symlink(os.path.realpath(f"{src_dir}/{fn}"), f"{dst_dir}/{fn}")
        except OSError:
            break


# =============================================================================
# BLOCK 2: `p4own` (6 COLS, STRICTLY OWN-HISTORY & OWN-SLATE, ZERO CROSS-USER!)
# =============================================================================
@njit(parallel=True)
def _p4own_kernel(c_off, h_off, c_eidx, c_cat, E_c_u, h_eidx, h_cat, h_et, E_h_u, fids, out_arr, out_off):
    """Exact per-row computation of the 6 `p4own` features (zero train-vs-val & ordered-vs-rand drift):
      0: p4o_uh_cos_sc_top3  = 0.5 * infeed_zscore(mean top-3 cos(h_cat==c_cat), eps=0.015)
      1: p4o_uh_argmax_deep  = 1.0 if argmax_j cos(E_X, E_h[j]) has 2<=h_et<=9 else 0.0
      2: p4o_uh_cos_sc_m_dc  = 3.0 * infeed_center(mean cos(h_cat==c_cat) - mean cos(h_cat!=c_cat))
      3: p4o_fd_centroid_sim = 4.0 * infeed_center(cos(E_X, normalize(mean_j E_j)))
      4: p4o_hs_max_et2      = 3.0 * infeed_center(max cos(E_X, E_h) over strictly h_et == 2)
      5: p4o_hs_max_et3      = 3.0 * infeed_center(max cos(E_X, E_h) over strictly h_et == 3)
    """
    nf = len(fids)
    for k in prange(nf):
        f = fids[k]
        ca = c_off[f]
        cb = c_off[f + 1]
        m = cb - ca
        ha = h_off[f]
        hb = h_off[f + 1]
        nh = hb - ha
        oa = out_off[k]
        if m <= 0:
            continue

        # Normalize candidate embeddings + accumulate self-included feed centroid (matches fh.npy to 2e-7!)
        C_vec = np.zeros((m, 128), dtype=np.float32)
        c_ok = np.zeros(m, dtype=np.int8)
        cent = np.zeros(128, dtype=np.float32)
        n_cok = 0
        for i in range(m):
            ei = c_eidx[ca + i]
            if ei < 0:
                continue
            s2 = np.float32(0.0)
            for d in range(128):
                v = np.float32(E_c_u[ei, d])
                C_vec[i, d] = v
                s2 += v * v
            if s2 > 1e-6:
                inv_n = np.float32(1.0) / np.sqrt(s2)
                for d in range(128):
                    vn = C_vec[i, d] * inv_n
                    C_vec[i, d] = vn
                    cent[d] += vn
                c_ok[i] = 1
                n_cok += 1

        if n_cok > 0:
            cn2 = np.float32(0.0)
            for d in range(128):
                cn2 += cent[d] * cent[d]
            if cn2 > 1e-12:
                inv_cn = np.float32(1.0) / np.sqrt(cn2)
                for d in range(128):
                    cent[d] *= inv_cn
                for i in range(m):
                    if c_ok[i] == 1:
                        dot = np.float32(0.0)
                        for d in range(128):
                            dot += C_vec[i, d] * cent[d]
                        out_arr[oa + i, 3] = dot
            else:
                for i in range(m):
                    if c_ok[i] == 1:
                        out_arr[oa + i, 3] = np.float32(0.0)
            # In-feed center & scale fd_centroid_sim (col 3) by 4.0 -> zero train-vs-val cosine offset!
            s3 = 0.0; c3 = 0
            for i in range(m):
                v = out_arr[oa + i, 3]
                if np.isfinite(v):
                    s3 += v; c3 += 1
            if c3 > 0:
                m3 = s3 / c3
                for i in range(m):
                    v = out_arr[oa + i, 3]
                    if np.isfinite(v):
                        out_arr[oa + i, 3] = 4.0 * (v - m3)

        if nh <= 0:
            continue

        # Pre-normalize valid history vectors
        H_vec = np.empty((nh, 128), dtype=np.float32)
        h_c_l = np.empty(nh, dtype=np.int16)
        h_et_l = np.empty(nh, dtype=np.int8)
        nv_h = 0
        for p in range(nh):
            ei = h_eidx[ha + p]
            if ei < 0:
                continue
            s2 = np.float32(0.0)
            for d in range(128):
                v = np.float32(E_h_u[ei, d])
                H_vec[nv_h, d] = v
                s2 += v * v
            if s2 <= 1e-6:
                continue
            inv_n = np.float32(1.0) / np.sqrt(s2)
            for d in range(128):
                H_vec[nv_h, d] *= inv_n
            h_c_l[nv_h] = h_cat[ha + p]
            h_et_l[nv_h] = h_et[ha + p]
            nv_h += 1

        if nv_h == 0:
            continue

        for i in range(m):
            if c_ok[i] == 0:
                continue
            rr = oa + i
            ci = c_cat[ca + i]
            best_all = -2.0
            best_et = -1
            sc_t1 = -2.0
            sc_t2 = -2.0
            sc_t3 = -2.0
            sc_s = 0.0
            sc_n = 0
            dc_s = 0.0
            dc_n = 0
            mx_et2 = -2.0
            mx_et3 = -2.0

            for j in range(nv_h):
                dot = 0.0
                for d in range(128):
                    dot += float(C_vec[i, d]) * float(H_vec[j, d])
                et = h_et_l[j]
                if dot > best_all:
                    best_all = dot
                    best_et = et
                if h_c_l[j] == ci:
                    sc_s += dot
                    sc_n += 1
                    if dot > sc_t1:
                        sc_t3 = sc_t2
                        sc_t2 = sc_t1
                        sc_t1 = dot
                    elif dot > sc_t2:
                        sc_t3 = sc_t2
                        sc_t2 = dot
                    elif dot > sc_t3:
                        sc_t3 = dot
                else:
                    dc_s += dot
                    dc_n += 1
                if et == 2 and dot > mx_et2:
                    mx_et2 = dot
                elif et == 3 and dot > mx_et3:
                    mx_et3 = dot

            out_arr[rr, 1] = 1.0 if (best_et >= 2 and best_et <= 9) else 0.0
            if sc_n > 0:
                k3 = min(3, sc_n)
                t3 = (sc_t1 + (sc_t2 if k3 >= 2 else 0.0) + (sc_t3 if k3 >= 3 else 0.0)) / k3
                out_arr[rr, 0] = t3
                if dc_n > 0:
                    out_arr[rr, 2] = (sc_s / sc_n) - (dc_s / dc_n)
            if mx_et2 > -1.5:
                out_arr[rr, 4] = mx_et2
            if mx_et3 > -1.5:
                out_arr[rr, 5] = mx_et3

        # Normalize continuous history-cosine cols to eliminate train-vs-val & ordered-vs-rand drift!
        # Col 0 (uh_cos_sc_top3): in-feed z-score (0.5 * (v - mu) / sqrt(var + 0.015^2)) eliminates ordered-vs-rand spread gap!
        # Cols 2, 4, 5: in-feed center * 3.0; leave col 1 (binary argmax_deep) raw; NaNs stay NaN!
        sm0 = 0.0; cn0 = 0
        for i in range(m):
            v = out_arr[oa + i, 0]
            if np.isfinite(v):
                sm0 += v; cn0 += 1
        if cn0 >= 2:
            mu0 = sm0 / cn0
            sq0 = 0.0
            for i in range(m):
                v = out_arr[oa + i, 0]
                if np.isfinite(v):
                    dv = v - mu0
                    sq0 += dv * dv
            inv_sd0 = 0.5 / np.sqrt(sq0 / cn0 + 0.015 * 0.015)
            for i in range(m):
                v = out_arr[oa + i, 0]
                if np.isfinite(v):
                    out_arr[oa + i, 0] = (v - mu0) * inv_sd0
        elif cn0 == 1:
            for i in range(m):
                if np.isfinite(out_arr[oa + i, 0]):
                    out_arr[oa + i, 0] = 0.0

        for cj in (2, 4, 5):
            sm = 0.0; cn = 0
            for i in range(m):
                v = out_arr[oa + i, cj]
                if np.isfinite(v):
                    sm += v; cn += 1
            if cn > 0:
                mu = sm / cn
                for i in range(m):
                    v = out_arr[oa + i, cj]
                    if np.isfinite(v):
                        out_arr[oa + i, cj] = 3.0 * (v - mu)


def build_p4own_to_file(S, fids, out_dir, name, feeds_mask, chunk_feeds=50_000, t0_=0.0):
    os.makedirs(out_dir, exist_ok=True)
    c_off = S.c_off
    h_off = S.h_off
    M_arr = np.asarray(S.M, dtype=np.int64)
    total_rows = int(M_arr[fids].sum())
    mm = np.lib.format.open_memmap(f"{out_dir}/{name}.npy", mode="w+", dtype=np.float16, shape=(total_rows, 6))

    ce_col = S.col("c_emb")
    cc_col = S.col("c_cat")
    he_col = S.col("h_emb")
    hc_col = S.col("h_cat")
    het_col = S.col("h_et")

    fin_cnt = np.zeros(6, dtype=np.int64)
    row_cursor = 0
    nf = len(fids)
    for s0 in range(0, nf, chunk_feeds):
        s1 = min(nf, s0 + chunk_feeds)
        fc = fids[s0:s1]
        mc = M_arr[fc]
        nc_rows = int(mc.sum())
        out_off = np.concatenate([[0], np.cumsum(mc)]).astype(np.int64)

        # Build compact local c_off/h_off arrays for this chunk so we never allocate O(S.n) index arrays!
        nh_c = np.diff(h_off)[fc]
        c_off_l = out_off
        h_off_l = np.concatenate([[0], np.cumsum(nh_c)]).astype(np.int64)
        c_rows = np.repeat(c_off[fc], mc) + (np.arange(nc_rows, dtype=np.int64) - np.repeat(c_off_l[:-1], mc))
        nh_rows = int(h_off_l[-1])
        h_rows = (
            np.repeat(h_off[fc], nh_c) + (np.arange(nh_rows, dtype=np.int64) - np.repeat(h_off_l[:-1], nh_c))
            if nh_rows > 0
            else np.empty(0, dtype=np.int64)
        )

        ce_sub = np.asarray(ce_col[c_rows], dtype=np.int64)
        cc_sub = np.asarray(cc_col[c_rows], dtype=np.int16)
        okc = ce_sub >= 0
        uc, invc = np.unique(ce_sub[okc], return_inverse=True)
        E_c_u = gather_emb_i8(S, uc) if len(uc) > 0 else np.zeros((1, 128), dtype=np.int8)
        c_eidx = np.full(nc_rows, -1, dtype=np.int32)
        c_eidx[okc] = invc.astype(np.int32)

        if nh_rows > 0:
            he_sub = np.asarray(he_col[h_rows], dtype=np.int64)
            hc_sub = np.asarray(hc_col[h_rows], dtype=np.int16)
            het_sub = np.asarray(het_col[h_rows], dtype=np.int8)
            okh = he_sub >= 0
            uh, invh = np.unique(he_sub[okh], return_inverse=True)
            E_h_u = gather_emb_i8(S, uh) if len(uh) > 0 else np.zeros((1, 128), dtype=np.int8)
            h_eidx = np.full(nh_rows, -1, dtype=np.int32)
            h_eidx[okh] = invh.astype(np.int32)
        else:
            hc_sub = np.empty(0, dtype=np.int16)
            het_sub = np.empty(0, dtype=np.int8)
            E_h_u = np.zeros((1, 128), dtype=np.int8)
            h_eidx = np.empty(0, dtype=np.int32)

        buf = np.full((nc_rows, 6), np.nan, dtype=np.float32)
        loc_fids = np.arange(len(fc), dtype=np.int64)
        _p4own_kernel(c_off_l, h_off_l, c_eidx, cc_sub, E_c_u, h_eidx, hc_sub, het_sub, E_h_u, loc_fids, buf, out_off)

        assert int(np.isinf(buf).sum()) == 0
        buf16 = buf.astype(np.float16)
        assert int(np.isinf(buf16).sum()) == 0
        mm[row_cursor:row_cursor + nc_rows] = buf16
        fin_cnt += np.isfinite(buf16).sum(axis=0)
        row_cursor += nc_rows
        if nf > chunk_feeds and ((s0 // chunk_feeds) % 4 == 0 or s1 == nf):
            print(f"   p4own chunk {s1:,}/{nf:,} feeds ({row_cursor:,} rows) [{time.time() - t0_:.1f}s]", flush=True)

    mm.flush()
    del mm
    with open(f"{out_dir}/{name}_names.json", "w", newline="\n") as fp:
        json.dump(P4OWN_NAMES, fp)
    np.save(f"{out_dir}/{name}_feeds.npy", feeds_mask.astype(np.bool_))
    print(
        f"   saved {out_dir}/{name}.npy ({total_rows}, 6) | cov: "
        + ", ".join(f"{P4OWN_NAMES[j].split('_', 1)[1]}={fin_cnt[j] / max(total_rows, 1):.3f}" for j in range(6))
        + f" [{time.time() - t0_:.1f}s]",
        flush=True,
    )


# =============================================================================
# BLOCK 1: `p4live` (6 COLS, STRICT u_g != u_f LEAVE-ONE-USER-OUT + j != i!)
# =============================================================================
def build_live_sensor_pools(sources, t0_=0.0):
    """Build all live sensor pools from list of (Split, feeds_arr) tuples:
      - H_u2 pool (n_users >= 2, valid h_emb & user_emb): for `ukcl_h`, plus sub-pools `fc2` & `dp2`!
      - C_u2 pool (n_users >= 2, valid c_emb & user_emb): for `ukcl_c`!
      - ET9 table (sorted item_id -> (ptr, user_id_arr, gfr_arr)): for exact strict u_g != u_f `sym_et9`!
    Returns dict of pools + multi-feed user item maps for exact leave-one-user-out even across multi-feed users.
    """
    # Assign compact global feed index gfr = 0..total_sensor_feeds-1 across sources
    ue_chunks = []
    uid_chunks = []
    hi_l, hc_l, he_l, het_l, hes_l, hsrc_l, hgfr_l = [], [], [], [], [], [], []
    ci_l, cc_l, ce_l, csrc_l, cgfr_l = [], [], [], [], []
    et9_it_l, et9_uid_l = [], []
    g_base = 0
    for si, (S, fids) in enumerate(sources):
        fids = np.asarray(fids, dtype=np.int64)
        nf = len(fids)
        ue_s, ok_s = norm_user_emb(S.col("user_emb")[fids])
        ue_chunks.append((ue_s, ok_s))
        u_s = np.asarray(S.col("user_id")[fids], dtype=np.int64)
        uid_chunks.append(u_s)

        # History rows
        nh = np.diff(S.h_off)[fids]
        nh_tot = int(nh.sum())
        st_h = np.concatenate([[0], np.cumsum(nh)])
        hr = np.repeat(S.h_off[fids], nh) + (np.arange(nh_tot, dtype=np.int64) - np.repeat(st_h[:-1], nh))
        h_loc_f = np.repeat(np.arange(nf, dtype=np.int32), nh)
        hi = np.asarray(S.col("h_item")[hr], dtype=np.int64)
        het = np.asarray(S.col("h_et")[hr], dtype=np.int8)

        # Exact et==9 items (does NOT require h_emb or user_emb; store uid_eff so even uid==0 is strict LOO!)
        m9 = (hi > 0) & (het == 9)
        if m9.any():
            et9_it_l.append(hi[m9])
            u9_raw = u_s[h_loc_f[m9]]
            g9 = h_loc_f[m9].astype(np.int64) + g_base
            et9_uid_l.append(np.where(u9_raw != 0, u9_raw, -(g9 + 1)))

        hc = np.asarray(S.col("h_cat")[hr], dtype=np.int64)
        he = np.asarray(S.col("h_emb")[hr], dtype=np.int64)
        hes = np.asarray(S.col("h_es")[hr], dtype=np.int8)
        mh = (hi > 0) & (he >= 0) & ok_s[h_loc_f]
        hi_l.append(hi[mh]); hc_l.append(hc[mh]); he_l.append(he[mh])
        het_l.append(het[mh]); hes_l.append(hes[mh])
        hsrc_l.append(np.full(int(mh.sum()), si, dtype=np.int8))
        hgfr_l.append(h_loc_f[mh] + g_base)

        # Candidate rows
        m_c = np.asarray(S.M, dtype=np.int64)[fids]
        nc_tot = int(m_c.sum())
        st_c = np.concatenate([[0], np.cumsum(m_c)])
        cr = np.repeat(S.c_off[fids], m_c) + (np.arange(nc_tot, dtype=np.int64) - np.repeat(st_c[:-1], m_c))
        c_loc_f = np.repeat(np.arange(nf, dtype=np.int32), m_c)
        ci = np.asarray(S.col("c_item")[cr], dtype=np.int64)
        cc = np.asarray(S.col("c_cat")[cr], dtype=np.int64)
        ce = np.asarray(S.col("c_emb")[cr], dtype=np.int64)
        mc = (ci > 0) & (ce >= 0) & ok_s[c_loc_f]
        ci_l.append(ci[mc]); cc_l.append(cc[mc]); ce_l.append(ce[mc])
        csrc_l.append(np.full(int(mc.sum()), si, dtype=np.int8))
        cgfr_l.append(c_loc_f[mc] + g_base)

        g_base += nf

    UE_sens = np.vstack([x[0] for x in ue_chunks])
    uid_sens = np.concatenate(uid_chunks)
    del ue_chunks, uid_chunks

    # --- Build ET9 exact lookup table (sorted by item_id, storing uids for exact u_g != u_f!) ---
    if et9_it_l:
        e9_it = np.concatenate(et9_it_l); e9_u = np.concatenate(et9_uid_l)
        o9 = np.argsort(e9_it, kind="stable")
        e9_it, e9_u = e9_it[o9], e9_u[o9]
        st9 = np.flatnonzero(np.r_[True, e9_it[1:] != e9_it[:-1]])
        et9_keys = e9_it[st9]
        et9_ptr = np.r_[st9, len(e9_it)].astype(np.int64)
        et9_uids = e9_u.astype(np.int64)
    else:
        et9_keys = np.empty(0, dtype=np.int64)
        et9_ptr = np.zeros(1, dtype=np.int64)
        et9_uids = np.empty(0, dtype=np.int64)
    del et9_it_l, et9_uid_l

    # Helper to construct a multi-user (nu >= 2) pool with exact U_sum_bar (int8) + U_norm (float32) + sorted (item, uid) set!
    def _build_u2(it, ct, eb, sc, gf, extra_fclk=None, extra_deep=None):
        uid = uid_sens[gf]
        # Treat uid==0 (anonymous) as unique per feed using negative sentinel -(gf+1) so two distinct anon feeds count as 2 users
        # while a single anon feed never double-counts itself!
        uid_eff = np.where(uid != 0, uid, -(gf.astype(np.int64) + 1))
        o = np.lexsort((uid_eff, it))
        it, ct, eb, sc, gf, uid_eff = it[o], ct[o], eb[o], sc[o], gf[o], uid_eff[o]
        if extra_fclk is not None:
            extra_fclk = extra_fclk[o]; extra_deep = extra_deep[o]
        st = np.flatnonzero(np.r_[True, it[1:] != it[:-1]])
        new_iu = np.r_[True, (it[1:] != it[:-1]) | (uid_eff[1:] != uid_eff[:-1])]
        nu = np.add.reduceat(new_iu.astype(np.int32), st)
        nf_c = np.add.reduceat(extra_fclk.astype(np.float32), st) if extra_fclk is not None else None
        nd_c = np.add.reduceat(extra_deep.astype(np.float32), st) if extra_deep is not None else None

        keep = np.flatnonzero(nu >= 2)
        ids = it[st[keep]]; cat_p = ct[st[keep]]; eb_p = eb[st[keep]]; src_p = sc[st[keep]]; nu_k = nu[keep]
        nfk = nf_c[keep] if nf_c is not None else None
        ndk = nd_c[keep] if nd_c is not None else None

        iu_idx = np.flatnonzero(new_iu)
        it_of_iu = np.searchsorted(st, iu_idx, side="right") - 1
        in_k = nu[it_of_iu] >= 2
        mp = np.full(len(st), -1, dtype=np.int32); mp[keep] = np.arange(len(keep), dtype=np.int32)
        loc = mp[it_of_iu[in_k]]; gf_k = gf[iu_idx[in_k]]; ueff_k = uid_eff[iu_idx[in_k]]

        U_sum = np.zeros((len(keep), 128), dtype=np.float32)
        np.add.at(U_sum, loc, UE_sens[gf_k])
        un = np.linalg.norm(U_sum, axis=1).astype(np.float32)
        U_bar = np.zeros((len(keep), 128), dtype=np.int8)
        oku = un > 1e-6
        U_bar[oku] = np.clip(np.rint(U_sum[oku] / un[oku, None] * 127.0), -127, 127).astype(np.int8)
        del U_sum

        # Sort pool by (cat, item_id) AND remap `loc` -> sorted pool index so we also keep exact uid_eff lists per pool item!
        o2 = np.lexsort((ids, cat_p))
        inv_o2 = np.empty_like(o2); inv_o2[o2] = np.arange(len(o2))
        ids, cat_p, eb_p, src_p = ids[o2], cat_p[o2], eb_p[o2], src_p[o2]
        U_bar = U_bar[o2]; un = un[o2]; nu_k = nu_k[o2].astype(np.float32)
        if nfk is not None:
            nfk = nfk[o2]; ndk = ndk[o2]

        # Build compact CSR (p_u_ptr, p_u_ids) storing sorted uid_eff of EVERY contributor to each pool item Y!
        # Memory: ~1.5M pairs * 8B = 12 MB -> guarantees 100% MATHEMATICALLY EXACT u_g != u_f EVEN FOR MULTI-FEED USERS!
        loc_s = inv_o2[loc]
        ou = np.lexsort((ueff_k, loc_s))
        loc_s = loc_s[ou]; ueff_s = ueff_k[ou].astype(np.int64)
        p_u_ptr = np.searchsorted(loc_s, np.arange(len(ids) + 1, dtype=np.int64)).astype(np.int64)

        E_i8 = np.empty((len(ids), 128), dtype=np.int8)
        for si, (S, _) in enumerate(sources):
            ms = src_p == si
            if ms.any():
                E_i8[ms] = gather_emb_i8(S, eb_p[ms])

        return dict(
            ids=ids, cat=cat_p, E_i8=E_i8, U_bar=U_bar, U_norm=un, nu=nu_k,
            n_fclk=nfk, n_deep=ndk, u_ptr=p_u_ptr, u_ids=ueff_s,
        )

    hi_a = np.concatenate(hi_l); hc_a = np.concatenate(hc_l); he_a = np.concatenate(he_l)
    het_a = np.concatenate(het_l); hes_a = np.concatenate(hes_l); hsc_a = np.concatenate(hsrc_l); hgf_a = np.concatenate(hgfr_l)
    del hi_l, hc_l, he_l, het_l, hes_l, hsrc_l, hgfr_l
    h_pool = _build_u2(
        hi_a, hc_a, he_a, hsc_a, hgf_a,
        extra_fclk=((het_a == 1) & (hes_a == 1)),
        extra_deep=((het_a >= 2) & (het_a <= 9)),
    )
    del hi_a, hc_a, he_a, het_a, hes_a, hsc_a, hgf_a

    ci_a = np.concatenate(ci_l); cc_a = np.concatenate(cc_l); ce_a = np.concatenate(ce_l)
    csc_a = np.concatenate(csrc_l); cgf_a = np.concatenate(cgfr_l)
    del ci_l, cc_l, ce_l, csrc_l, cgfr_l
    c_pool = _build_u2(ci_a, cc_a, ce_a, csc_a, cgf_a)
    del ci_a, cc_a, ce_a, csc_a, cgf_a, UE_sens, uid_sens

    # Pre-compute moment-matched dp2_ldeep values on dp2 sub-pool (n_deep >= 2 & nu >= 2)
    m_dp2 = h_pool["n_deep"] >= 2.0
    m_fc2 = h_pool["n_fclk"] >= 2.0
    l_dp = np.log1p(h_pool["n_deep"][m_dp2].astype(np.float64))
    w_dp = np.log1p(h_pool["nu"][m_dp2].astype(np.float64))
    w_dp = w_dp / max(float(w_dp.sum()), 1.0)
    dp_mu = float((w_dp * l_dp).sum())
    dp_sd = float(np.sqrt(max(float((w_dp * (l_dp - dp_mu) ** 2).sum()), 1e-12)))
    dp2_val_norm = ((l_dp - dp_mu) * (CANON_DP2_SD / dp_sd) + CANON_DP2_MU).astype(np.float32)

    print(
        f"   live sensor pools built: H_u2={len(h_pool['ids']):,} (fc2={int(m_fc2.sum()):,}, dp2={int(m_dp2.sum()):,} "
        f"dp_mu={dp_mu:.4f}->{CANON_DP2_MU:.4f}), C_u2={len(c_pool['ids']):,}, et9_keys={len(et9_keys):,} [{time.time() - t0_:.1f}s]",
        flush=True,
    )
    return dict(
        h=h_pool, c=c_pool, m_dp2=m_dp2, m_fc2=m_fc2, dp2_val_norm=dp2_val_norm,
        et9_keys=et9_keys, et9_ptr=et9_ptr, et9_uids=et9_uids,
    )


def topk_pool_knn(Q_list, ids, cat_p, E_i8, dev, k=32, cells_gpu=2.5e8, cells_cpu=6.0e7):
    """Exact per-category cosine top-k kNN excluding self-item (j != i)."""
    is_cuda = dev.startswith("cuda")
    cells = cells_gpu if is_cuda else cells_cpu
    cs_o = [np.full((len(Q["u"]), k), -2.0, dtype=np.float32) for Q in Q_list]
    ix_o = [np.full((len(Q["u"]), k), -1, dtype=np.int32) for Q in Q_list]
    cstart = np.searchsorted(cat_p, np.arange(65))
    for c in range(64):
        a, b = int(cstart[c]), int(cstart[c + 1])
        if b - a < 2:
            continue
        qis = [np.flatnonzero(Q["ok"] & (Q["uc"] == c)) for Q in Q_list]
        if sum(len(x) for x in qis) == 0:
            continue
        Pf = torch.nn.functional.normalize(torch.from_numpy(E_i8[a:b]).to(dev, non_blocking=is_cuda).float(), dim=1)
        P = Pf.half() if is_cuda else Pf
        del Pf
        ids_c = ids[a:b]
        kk = min(k, b - a - 1)
        step = max(32, min(4096 if is_cuda else 1024, int(cells // max(b - a, 1))))
        for qi_idx, (Q, qi) in enumerate(zip(Q_list, qis)):
            if len(qi) == 0:
                continue
            u = Q["u"]; E_q = Q["E_i8"]
            for s in range(0, len(qi), step):
                j = qi[s:s + step]
                Qtf = torch.nn.functional.normalize(torch.from_numpy(E_q[j]).to(dev, non_blocking=is_cuda).float(), dim=1)
                Qt = Qtf.half() if is_cuda else Qtf
                del Qtf
                sim = Qt @ P.T
                pos_self = np.searchsorted(ids_c, u[j])
                hit = (pos_self < len(ids_c)) & (ids_c[np.minimum(pos_self, len(ids_c) - 1)] == u[j])
                if hit.any():
                    sim[torch.from_numpy(np.flatnonzero(hit)).to(dev), torch.from_numpy(pos_self[hit]).to(dev)] = -2.0
                cs, ix = sim.topk(kk, dim=1)
                cs_o[qi_idx][j, :kk] = cs.float().cpu().numpy()
                ix_o[qi_idx][j, :kk] = (ix.cpu().numpy() + a).astype(np.int32)
        del P
        if is_cuda:
            torch.cuda.empty_cache()
    return cs_o, ix_o


def query_fc2_dp2(Q_list, pools, dev, k=32, temp=0.04, cells_gpu=2.5e8, cells_cpu=6.0e7):
    """Direct GPU/CPU kNN returning (dp2_ldeep_scaled, fc2_cos32_gap) per query split."""
    is_cuda = dev.startswith("cuda")
    cells = cells_gpu if is_cuda else cells_cpu
    hp = pools["h"]

    # 1. dp2_ldeep -> 3.0 * (w_mean(dp2_val_norm) - 1.45)
    m_dp2 = pools["m_dp2"]
    dp_ids = hp["ids"][m_dp2]; dp_cat = hp["cat"][m_dp2]; dp_E = hp["E_i8"][m_dp2]
    dp_V = np.column_stack([pools["dp2_val_norm"], np.log1p(hp["nu"][m_dp2]).astype(np.float32)])
    dp_outs = [np.full(len(Q["u"]), np.nan, dtype=np.float32) for Q in Q_list]
    cstart = np.searchsorted(dp_cat, np.arange(65))
    for c in range(64):
        a, b = int(cstart[c]), int(cstart[c + 1])
        if b - a < 2:
            continue
        qis = [np.flatnonzero(Q["ok"] & (Q["uc"] == c)) for Q in Q_list]
        if sum(len(x) for x in qis) == 0:
            continue
        Pf = torch.nn.functional.normalize(torch.from_numpy(dp_E[a:b]).to(dev, non_blocking=is_cuda).float(), dim=1)
        P = Pf.half() if is_cuda else Pf
        del Pf
        Vc = torch.from_numpy(dp_V[a:b]).to(dev, non_blocking=is_cuda)
        ids_c = dp_ids[a:b]; kk = min(k, b - a - 1)
        step = max(32, min(4096 if is_cuda else 1024, int(cells // max(b - a, 1))))
        for qi_idx, (Q, qi) in enumerate(zip(Q_list, qis)):
            if len(qi) == 0:
                continue
            u = Q["u"]; E_q = Q["E_i8"]
            for s in range(0, len(qi), step):
                j = qi[s:s + step]
                Qtf = torch.nn.functional.normalize(torch.from_numpy(E_q[j]).to(dev, non_blocking=is_cuda).float(), dim=1)
                Qt = Qtf.half() if is_cuda else Qtf
                del Qtf
                sim = Qt @ P.T
                pos_self = np.searchsorted(ids_c, u[j])
                hit = (pos_self < len(ids_c)) & (ids_c[np.minimum(pos_self, len(ids_c) - 1)] == u[j])
                if hit.any():
                    sim[torch.from_numpy(np.flatnonzero(hit)).to(dev), torch.from_numpy(pos_self[hit]).to(dev)] = -2.0
                cs, ix = sim.topk(kk, dim=1)
                cs = cs.float(); nb = Vc[ix]
                w = torch.softmax(cs / temp, dim=1) * nb[..., 1].clamp(min=0.05)
                w = w / w.sum(1, keepdim=True).clamp(min=1e-9)
                val = 3.0 * ((w * nb[..., 0]).sum(1) - 1.45)
                dp_outs[qi_idx][j] = val.cpu().numpy()
        del P, Vc
        if is_cuda:
            torch.cuda.empty_cache()

    # 2. fc2_cos32_gap -> 10.0 * (1.0 - cs.mean(1))
    m_fc2 = pools["m_fc2"]
    fc_ids = hp["ids"][m_fc2]; fc_cat = hp["cat"][m_fc2]; fc_E = hp["E_i8"][m_fc2]
    fc_outs = [np.full(len(Q["u"]), np.nan, dtype=np.float32) for Q in Q_list]
    cstart = np.searchsorted(fc_cat, np.arange(65))
    for c in range(64):
        a, b = int(cstart[c]), int(cstart[c + 1])
        if b - a < 2:
            continue
        qis = [np.flatnonzero(Q["ok"] & (Q["uc"] == c)) for Q in Q_list]
        if sum(len(x) for x in qis) == 0:
            continue
        Pf = torch.nn.functional.normalize(torch.from_numpy(fc_E[a:b]).to(dev, non_blocking=is_cuda).float(), dim=1)
        P = Pf.half() if is_cuda else Pf
        del Pf
        ids_c = fc_ids[a:b]; kk = min(k, b - a - 1)
        step = max(32, min(4096 if is_cuda else 1024, int(cells // max(b - a, 1))))
        for qi_idx, (Q, qi) in enumerate(zip(Q_list, qis)):
            if len(qi) == 0:
                continue
            u = Q["u"]; E_q = Q["E_i8"]
            for s in range(0, len(qi), step):
                j = qi[s:s + step]
                Qtf = torch.nn.functional.normalize(torch.from_numpy(E_q[j]).to(dev, non_blocking=is_cuda).float(), dim=1)
                Qt = Qtf.half() if is_cuda else Qtf
                del Qtf
                sim = Qt @ P.T
                pos_self = np.searchsorted(ids_c, u[j])
                hit = (pos_self < len(ids_c)) & (ids_c[np.minimum(pos_self, len(ids_c) - 1)] == u[j])
                if hit.any():
                    sim[torch.from_numpy(np.flatnonzero(hit)).to(dev), torch.from_numpy(pos_self[hit]).to(dev)] = -2.0
                cs, _ = sim.topk(kk, dim=1)
                val = 10.0 * (1.0 - cs.float().mean(1)).clamp(min=0.0)
                fc_outs[qi_idx][j] = val.cpu().numpy()
        del P
        if is_cuda:
            torch.cuda.empty_cache()

    return [(dp[Q["inv"]], fc[Q["inv"]]) for Q, dp, fc in zip(Q_list, dp_outs, fc_outs)]


@njit
def _in_sorted_i64(arr, a, b, val):
    lo = a
    hi = b
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo < b and arr[lo] == val


@njit
def _bsearch_i64(arr, val):
    lo = 0
    hi = len(arr)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(arr) and arr[lo] == val:
        return lo
    return -1


@njit(parallel=True)
def _score_ukcl_and_et9_strict_lou(
    inv, q_item, fq_loc, q_uid_eff, UE_q, ok_uq,
    hcs, hix, h_Ubar, h_Unorm, h_nu, h_uptr, h_uids,
    ccs, cix, c_Ubar, c_Unorm, c_nu, c_uptr, c_uids,
    et9_keys, et9_ptr, et9_uids,
):
    """Exact Law-of-Cosines leave-one-user-out (u_g != u_f) scoring for:
      col 0: raw (ukcl_h_maxcos - ukcl_c_maxcos)  [in-feed centered * 8.0 next]
      col 1: raw (ukcl_h_wcos - ukcl_c_wcos)      [in-feed centered * 10.0 next]
      col 2: raw (ukcl_c_wcos)                    [in-feed centered * 8.0 next]
      col 3: p4l_sym_et9 = 10.0 * log1p(strict_other_user_et9_cnt)
    """
    n = len(inv)
    kh = hcs.shape[1]
    kc = ccs.shape[1]
    out = np.full((n, 4), np.nan, dtype=np.float32)

    for r in prange(n):
        fl = fq_loc[r]
        it = q_item[r]
        ueff = q_uid_eff[fl]

        # 1. Strict u_g != u_f sym_et9 (100% finite — 0.0 when no other user had h_et==9; strict LOO even for uid==0!)
        cnt9 = 0
        if it > 0 and len(et9_keys) > 0:
            p9 = _bsearch_i64(et9_keys, it)
            if p9 >= 0:
                a9 = et9_ptr[p9]; b9 = et9_ptr[p9 + 1]
                for idx9 in range(a9, b9):
                    if et9_uids[idx9] == ueff:
                        continue
                    cnt9 += 1
        out[r, 3] = 10.0 * np.log1p(float(cnt9))

        # 2. Strict u_g != u_f ukcl_h & ukcl_c (Law-of-Cosines exact subtraction!)
        if not ok_uq[fl]:
            continue
        ui = inv[r]

        # --- H_u2 ---
        h_wcos = np.nan; h_mx = np.nan
        if hix[ui, 0] >= 0:
            mx_cs = float(hcs[ui, 0])
            sw = 0.0; wd = 0.0; mxd = -2.0
            for j in range(kh):
                idx = hix[ui, j]
                if idx < 0:
                    break
                dot = 0.0
                for d in range(128):
                    dot += float(UE_q[fl, d]) * (float(h_Ubar[idx, d]) / 127.0)
                nu_eff = float(h_nu[idx])
                if _in_sorted_i64(h_uids, h_uptr[idx], h_uptr[idx + 1], ueff):
                    # Exact Law-of-Cosines leave-one-user-out: U_oth = U_sum - UE_f!
                    un = float(h_Unorm[idx])
                    s = dot * un
                    nrm2 = un * un - 2.0 * s + 1.0
                    if nrm2 <= 1e-4 or nu_eff <= 1.5:
                        continue
                    dot = (s - 1.0) / np.sqrt(nrm2)
                    if dot > 1.0:
                        dot = 1.0
                    elif dot < -1.0:
                        dot = -1.0
                    nu_eff -= 1.0
                wj = np.exp((float(hcs[ui, j]) - mx_cs) / 0.04) * np.log1p(nu_eff)
                sw += wj; wd += wj * dot
                if dot > mxd:
                    mxd = dot
            if sw > 1e-12:
                h_wcos = wd / sw
                h_mx = mxd

        # --- C_u2 ---
        c_wcos = np.nan; c_mx = np.nan
        if cix[ui, 0] >= 0:
            mx_cs = float(ccs[ui, 0])
            sw = 0.0; wd = 0.0; mxd = -2.0
            for j in range(kc):
                idx = cix[ui, j]
                if idx < 0:
                    break
                dot = 0.0
                for d in range(128):
                    dot += float(UE_q[fl, d]) * (float(c_Ubar[idx, d]) / 127.0)
                nu_eff = float(c_nu[idx])
                if _in_sorted_i64(c_uids, c_uptr[idx], c_uptr[idx + 1], ueff):
                    un = float(c_Unorm[idx])
                    s = dot * un
                    nrm2 = un * un - 2.0 * s + 1.0
                    if nrm2 <= 1e-4 or nu_eff <= 1.5:
                        continue
                    dot = (s - 1.0) / np.sqrt(nrm2)
                    if dot > 1.0:
                        dot = 1.0
                    elif dot < -1.0:
                        dot = -1.0
                    nu_eff -= 1.0
                wj = np.exp((float(ccs[ui, j]) - mx_cs) / 0.04) * np.log1p(nu_eff)
                sw += wj; wd += wj * dot
                if dot > mxd:
                    mxd = dot
            if sw > 1e-12:
                c_wcos = wd / sw
                c_mx = mxd

        if np.isfinite(c_wcos):
            out[r, 2] = c_wcos
            if np.isfinite(h_wcos):
                out[r, 1] = h_wcos - c_wcos
        if np.isfinite(h_mx) and np.isfinite(c_mx):
            out[r, 0] = h_mx - c_mx
    return out


@njit(parallel=True)
def _infeed_center_ukcl_cols(arr, st_arr):
    """In-feed center & scale ukcl cols (0: hmc_max * 8, 1: hmc_wcos * 10, 2: c_wcos * 8) -> zero user_emb drift!"""
    nf = len(st_arr) - 1
    scales = (8.0, 10.0, 8.0)
    for f in prange(nf):
        a = st_arr[f]; b = st_arr[f + 1]
        for cj in range(3):
            sc = scales[cj]
            sm = 0.0; cn = 0
            for i in range(a, b):
                v = arr[i, cj]
                if np.isfinite(v):
                    sm += v; cn += 1
            if cn > 0:
                mu = sm / cn
                for i in range(a, b):
                    v = arr[i, cj]
                    if np.isfinite(v):
                        arr[i, cj] = sc * (v - mu)


def score_p4live_splits(S_fids_list, pools, dev, k=32, gfr_offsets=None, sens_f_sorted=None):
    """Query & assemble the 6-col `p4live` matrix for a list of (Split, fids) query targets."""
    Q_list = []
    meta = []
    for idx_s, (S, fids) in enumerate(S_fids_list):
        fids = np.asarray(fids, dtype=np.int64)
        rq, fq, st = rows_of(S, fids)
        fq_loc = np.repeat(np.arange(len(fids), dtype=np.int32), np.diff(st))
        Q = prep_unique_queries(S, rq)
        UE_q, ok_uq = norm_user_emb(S.col("user_emb")[fids])
        raw_u = np.asarray(S.col("user_id")[fids], dtype=np.int64)
        # Exact uid_eff matching sensor pool (handles both uid!=0 AND anonymous uid==0 feeds!)
        if sens_f_sorted is not None:
            pos_s = np.searchsorted(sens_f_sorted, fids)
            in_s = (pos_s < len(sens_f_sorted)) & (sens_f_sorted[np.minimum(pos_s, len(sens_f_sorted) - 1)] == fids)
            anon_id = np.where(in_s, -(pos_s + 1), -2_000_000_000 - fids)
        elif gfr_offsets is not None:
            anon_id = -(int(gfr_offsets[idx_s]) + fids + 1)
        else:
            anon_id = -2_000_000_000 - fids
        q_uid_eff = np.where(raw_u != 0, raw_u, anon_id)
        Q_list.append(Q)
        meta.append((fq_loc, q_uid_eff, UE_q, ok_uq, raw_u, st))

    hp = pools["h"]; cp = pools["c"]
    dp_fc_list = query_fc2_dp2(Q_list, pools, dev, k=k)
    hcs_l, hix_l = topk_pool_knn(Q_list, hp["ids"], hp["cat"], hp["E_i8"], dev, k=k)
    ccs_l, cix_l = topk_pool_knn(Q_list, cp["ids"], cp["cat"], cp["E_i8"], dev, k=k)

    results = []
    for Q, (fq_loc, q_uid_eff, UE_q, ok_uq, raw_u, st), (dp2_col, fc2_col), hcs, hix, ccs, cix in zip(
        Q_list, meta, dp_fc_list, hcs_l, hix_l, ccs_l, cix_l
    ):
        u4 = _score_ukcl_and_et9_strict_lou(
            Q["inv"].astype(np.int32), Q["it"], fq_loc, q_uid_eff, UE_q, ok_uq,
            hcs, hix, hp["U_bar"], hp["U_norm"], hp["nu"], hp["u_ptr"], hp["u_ids"],
            ccs, cix, cp["U_bar"], cp["U_norm"], cp["nu"], cp["u_ptr"], cp["u_ids"],
            pools["et9_keys"], pools["et9_ptr"], pools["et9_uids"],
        )
        _infeed_center_ukcl_cols(u4, st)
        # Order: [p4l_dp2_ldeep, p4l_ukcl_hmc_max, p4l_ukcl_hmc_wcos, p4l_ukcl_c_wcos, p4l_fc2_cos32_gap, p4l_sym_et9]
        arr = np.column_stack([dp2_col, u4[:, 0], u4[:, 1], u4[:, 2], fc2_col, u4[:, 3]]).astype(np.float32)
        results.append(arr)
    return results


def sample_train_8day_sensors(Str, doff_tr, d_lo, d_hi, target_feeds, rfl_mask=None, seed=42):
    """Stratified-by-day sampling of exact `target_feeds` (=43,018, ~5,377/day) across 8 active days matching val+test!"""
    rng = np.random.default_rng(seed)
    active_days = [d for d in range(d_lo, d_hi + 1) if (doff_tr == d).sum() > 5000]
    per_day = int(round(target_feeds / max(len(active_days), 1)))
    picks = []
    for d in active_days:
        m = doff_tr == d
        if rfl_mask is not None:
            m = m & rfl_mask
        cand = np.flatnonzero(m)
        n_p = min(per_day, len(cand))
        picks.append(rng.choice(cand, size=n_p, replace=False))
    return np.sort(np.concatenate(picks))


def main():
    t0_ = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="both", choices=("both", "p4live", "p4own"))
    ap.add_argument("--cc", default=_default_cc())
    ap.add_argument("--out_root", default="")
    ap.add_argument("--tr_dir", default="train_lag5")
    ap.add_argument("--w", default=_default_w())
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=6 if os.name == "nt" else 16)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--rgrid", type=int, default=1, help="1: randomized train feeds for live sensor pools")
    ap.add_argument("--chunk_tr_feeds", type=int, default=150_000, help="train query chunk size for p4live")
    ap.add_argument("--chunk_own_feeds", type=int, default=50_000, help="train chunk size for p4own")
    ap.add_argument("--skip_vt", type=int, default=0)
    ap.add_argument("--skip_train", type=int, default=0)
    ap.add_argument("--max_val_feeds", type=int, default=0)
    ap.add_argument("--max_test_feeds", type=int, default=0)
    ap.add_argument("--max_train_feeds", type=int, default=0)
    a = ap.parse_args()

    n_threads = max(1, min(a.threads, numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(n_threads)
    if a.threads > 0:
        torch.set_num_threads(a.threads)

    out_root = a.out_root if a.out_root else a.cc
    dev = a.device
    print(
        f"build_p4_core12: only={a.only} dev={dev} threads={a.threads} cc={a.cc} out={out_root} "
        f"tr_dir={a.tr_dir} w={a.w} rgrid={a.rgrid}",
        flush=True,
    )

    Sv, St = Split("val"), Split("test")
    target_vt_feeds = Sv.n + St.n  # exact 43,018 feeds across 8 active days (~5,377 feeds/day)!

    # =========================================================================
    # 1. VAL, TEST, GAP14/VAL, INVAL/VAL (+ INVAL_SYMFULL/VAL IF PRESENT)
    # =========================================================================
    if not a.skip_vt:
        if a.max_val_feeds > 0:
            vf = np.linspace(0, Sv.n - 1, min(a.max_val_feeds, Sv.n), dtype=np.int64)
            v_mask = np.zeros(Sv.n, dtype=np.bool_); v_mask[vf] = True
        else:
            vf = np.arange(Sv.n, dtype=np.int64)
            v_mask = np.ones(Sv.n, dtype=np.bool_)

        if a.max_test_feeds > 0:
            tf = np.linspace(0, St.n - 1, min(a.max_test_feeds, St.n), dtype=np.int64)
            t_mask = np.zeros(St.n, dtype=np.bool_); t_mask[tf] = True
        else:
            tf = np.arange(St.n, dtype=np.int64)
            t_mask = np.ones(St.n, dtype=np.bool_)

        if a.only in ("both", "p4own"):
            print(f"\n[{time.time() - t0_:5.1f}s] === P4OWN: val ({len(vf):,}) & test ({len(tf):,}) ===", flush=True)
            build_p4own_to_file(Sv, vf, f"{out_root}/val", "p4own", v_mask, chunk_feeds=a.chunk_own_feeds, t0_=t0_)
            build_p4own_to_file(St, tf, f"{out_root}/test", "p4own", t_mask, chunk_feeds=a.chunk_own_feeds, t0_=t0_)
            copy_block(f"{out_root}/val", f"{out_root}/gap14/val", "p4own")
            copy_block(f"{out_root}/val", f"{out_root}/inval/val", "p4own")
            if os.path.isdir(f"{out_root}/inval_symfull/val"):
                copy_block(f"{out_root}/val", f"{out_root}/inval_symfull/val", "p4own")

        if a.only in ("both", "p4live"):
            print(f"\n[{time.time() - t0_:5.1f}s] === P4LIVE: val+test full live pool (43,018 feeds) ===", flush=True)
            v_all = np.arange(Sv.n, dtype=np.int64); t_all = np.arange(St.n, dtype=np.int64)
            pools_vt = build_live_sensor_pools([(Sv, v_all), (St, t_all)], t0_=t0_)
            arr_vL, arr_t = score_p4live_splits([(Sv, vf), (St, tf)], pools_vt, dev, k=a.k, gfr_offsets=[0, Sv.n])
            del pools_vt
            gc.collect()

            save_block(f"{out_root}/val", "p4live", P4LIVE_NAMES, arr_vL, v_mask)
            save_block(f"{out_root}/test", "p4live", P4LIVE_NAMES, arr_t, t_mask)
            copy_block(f"{out_root}/val", f"{out_root}/gap14/val", "p4live")
            if os.path.isdir(f"{out_root}/inval_symfull/val"):
                copy_block(f"{out_root}/val", f"{out_root}/inval_symfull/val", "p4live")
            del arr_vL, arr_t

            print(f"[{time.time() - t0_:5.1f}s] === P4LIVE: inval/val (strictly val-only 14,423 feeds) ===", flush=True)
            pools_v = build_live_sensor_pools([(Sv, v_all)], t0_=t0_)
            (arr_vP,) = score_p4live_splits([(Sv, vf)], pools_v, dev, k=a.k, gfr_offsets=[0])
            del pools_v
            gc.collect()
            if os.path.normpath(out_root) == os.path.normpath(a.cc):
                ensure_symlinks(f"{out_root}/val", f"{out_root}/inval/val", ("p4live", "p4own"))
            save_block(f"{out_root}/inval/val", "p4live", P4LIVE_NAMES, arr_vP, v_mask)
            del arr_vP

        print(f"[{time.time() - t0_:5.1f}s] val / test / gap14 / inval complete!", flush=True)

    if a.skip_train:
        return

    # =========================================================================
    # 2. TRAIN_LAG5 (OR ALL5/TRAIN_LAG5)
    # =========================================================================
    Str = Split("train")
    uk_mask = np.load(f"{a.cc}/{a.tr_dir}/uk_c_feeds.npy").astype(np.bool_)
    qf_all = np.flatnonzero(uk_mask)
    if a.max_train_feeds > 0 and a.max_train_feeds < len(qf_all):
        qf = qf_all[np.linspace(0, len(qf_all) - 1, a.max_train_feeds, dtype=int)]
        mask_tr = np.zeros(Str.n, dtype=np.bool_); mask_tr[qf] = True
    else:
        qf = qf_all
        mask_tr = uk_mask
    tr_out_dir = f"{out_root}/{a.tr_dir}"
    os.makedirs(tr_out_dir, exist_ok=True)

    if a.only in ("both", "p4own"):
        print(f"\n[{time.time() - t0_:5.1f}s] === P4OWN: {a.tr_dir} ({len(qf):,} feeds) ===", flush=True)
        build_p4own_to_file(Str, qf, tr_out_dir, "p4own", mask_tr, chunk_feeds=a.chunk_own_feeds, t0_=t0_)

    if a.only in ("both", "p4live"):
        doff_tr = day_off_arr(Str.col("ts")).astype(np.int8)
        rfl_mask = None
        if a.rgrid:
            rfl_path = f"{a.w}/train_rand_feeds.npy"
            assert os.path.exists(rfl_path), f"--rgrid 1 requires {rfl_path} (pass --w <dir> or --rgrid 0 locally)"
            rfl_mask = np.load(rfl_path).astype(np.bool_)

        M_tr = np.asarray(Str.M, dtype=np.int64)
        nq_rows = int(M_tr[qf].sum())
        st_qf = np.concatenate([[0], np.cumsum(M_tr[qf])])
        mm = np.lib.format.open_memmap(f"{tr_out_dir}/p4live.npy", mode="w+", dtype=np.float16, shape=(nq_rows, 6))
        fin_cnt = np.zeros(6, dtype=np.int64)

        d_qf = doff_tr[qf]
        # Two exact 8-active-day randomized sensor windows matching val+test density (43,018 feeds = 5,377/day!):
        #   Window Late (d=4..13, 8 active days) serves all qf with d >= 5 (dev + s1_late = 86% of lag5, 100% of all5!)
        #   Window Early (d=0..7, 8 active days) serves all qf with d <= 4 (s1_early = 14% of lag5)
        windows = [
            ("d4..13 (8 active days -> q d>=5)", 4, 13, np.flatnonzero(d_qf >= 5), 42),
            ("d0..7  (8 active days -> q d<=4)", 0, 7, np.flatnonzero(d_qf <= 4), 43),
        ]
        for wlbl, d_lo, d_hi, pos_idx, seed in windows:
            if len(pos_idx) == 0:
                continue
            print(f"\n[{time.time() - t0_:5.1f}s] === P4LIVE {a.tr_dir} window {wlbl}: {len(pos_idx):,} query feeds ===", flush=True)
            sens_f = sample_train_8day_sensors(Str, doff_tr, d_lo, d_hi, target_vt_feeds, rfl_mask=rfl_mask, seed=seed)
            pools_tr = build_live_sensor_pools([(Str, sens_f)], t0_=t0_)
            for c0 in range(0, len(pos_idx), a.chunk_tr_feeds):
                c1 = min(len(pos_idx), c0 + a.chunk_tr_feeds)
                pi_ch = pos_idx[c0:c1]
                f_ch = qf[pi_ch]
                (arr_ch,) = score_p4live_splits([(Str, f_ch)], pools_tr, dev, k=a.k, sens_f_sorted=sens_f)
                assert int(np.isinf(arr_ch).sum()) == 0
                arr16 = arr_ch.astype(np.float16)
                assert int(np.isinf(arr16).sum()) == 0
                # Write feed slices cleanly into mm (pos_idx is contiguous for each day block!)
                # Fast contiguous write when pos_idx[c0:c1] is a single slice:
                if len(pi_ch) > 0 and pi_ch[-1] - pi_ch[0] == len(pi_ch) - 1:
                    r0_o, r1_o = int(st_qf[pi_ch[0]]), int(st_qf[pi_ch[-1] + 1])
                    mm[r0_o:r1_o] = arr16
                else:
                    cur = 0
                    for pi in pi_ch:
                        r0_o, r1_o = int(st_qf[pi]), int(st_qf[pi + 1])
                        ml = r1_o - r0_o
                        mm[r0_o:r1_o] = arr16[cur:cur + ml]
                        cur += ml
                fin_cnt += np.isfinite(arr16).sum(axis=0)
                print(f"   scored {c1:,}/{len(pos_idx):,} feeds [{time.time() - t0_:.1f}s]", flush=True)
            del pools_tr
            gc.collect()

        mm.flush()
        del mm
        with open(f"{tr_out_dir}/p4live_names.json", "w", newline="\n") as fp:
            json.dump(P4LIVE_NAMES, fp)
        np.save(f"{tr_out_dir}/p4live_feeds.npy", mask_tr.astype(np.bool_))
        print(
            f"   saved {tr_out_dir}/p4live.npy ({nq_rows}, 6) | cov: "
            + ", ".join(f"{P4LIVE_NAMES[j].split('_', 1)[1]}={fin_cnt[j] / max(nq_rows, 1):.3f}" for j in range(6))
            + f" | total {time.time() - t0_:.1f}s",
            flush=True,
        )

    print(f"\nbuild_p4_core12.py ALL COMPLETE in {time.time() - t0_:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
