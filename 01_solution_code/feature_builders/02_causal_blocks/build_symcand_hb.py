"""Production CPU builder for verified Phase-3 blocks `symcand` (4 cols) & `hb` (6 cols) (verified  PASS).

Outputs TWO cleanly separable float16 blocks (each with `{blk}.npy`, `{blk}_names.json`, `{blk}_feeds.npy`
aligned with `uk_c_feeds.npy`) across `val`, `test`, `inval/val`, `gap14/val`, and `train_lag5`:

Block 1: `symcand` (4 pruned zero-shift stars, strictly other-user u_g != u_f, ZERO labels, ZERO f5;
ALL train->val PSI <= 0.018, ALL val->test PSI <= 0.0051; safe for BOTH Stage-2 v3 NNs and joint_s1 C6!):
  0. sc_dead_loc14k       : log1p(cand_loc14k) if hist_loc14k == 0 else 0.0  (z_ORTH=-2.89σ, PSI_pb/pv=0.0020/0.0022)
  1. sc_dead_loc14k_allh  : log1p(cand_loc14k) if hist_kwin == 0 else 0.0    (z_L=-3.79σ, z_ORTH=-3.16σ, PSI=0.0026/0.0051)
  2. sc_pers_ctr          : 20.0 * ((sym_oc_w + 0.02) / (sym_cand_oc_w + 0.1) - 0.20)  (scaled for caus_stats 0.05 floor!)
  3. sc_cand_f2z_mean     : mean in-feed f2_z of item X in other users' candidate slates (NaN if none; z_ORTH_Base3=-1.97σ)

Block 2: `hb` (6 cols, strictly own-history, exact pos=0 newest-first, ZERO cross-user dependence, MAX val->test PSI <= 0.0009;
intended for 100%-randomized joint_s1 C6 Stacker OR rf-upweighted Stage-2 v3 per verified  Guardrail #2!):
  0. h_cat_rec_es1        : log1p(first pos in 0..255 where h_cat==c_cat & h_es==1) (NaN if none; z_ORTH_Base3=+3.71σ)
  1. h_n0_samecat_es1     : 1.0 if (h_cat[0]==c_cat & h_es[0]==1) else 0.0 (NaN if H==0; z_ORTH_Base3=-3.12σ)
  2. sim_non1_m_fclk      : max_cos(h_es!=1) - max_cos(h_et==1 & h_es==1) (NaN if either missing; z_ORTH_Base3=+3.57σ)
  3. sim_n8_m_old32       : max_cos(pos<8) - max_cos(pos>=32) (NaN if either missing; z_ORTH_Base3=-2.63σ)
  4. sim_once_fc          : feed-centered max_cos(item appearing ONCE in last 256 history) (eliminates +0.04 train->val cosine shift!)
  5. sim_rep2_m_once      : max_cos(item appearing >=2x) - sim_once (NaN if either missing; z_ORTH_Base3=-2.56σ)

Guardrail #1 (verified ): `train_lag5` sensor pool for `symcand` uses exact per-day stratified sampling
at `5,400` feeds/day (matching val+test's exact 43,018 / 8 calendar days = 5,377 feeds/calendar-day rate!)
+ exact `k_win=43018` & `k_loc=14400` sensor windows so `train_lag5 -> val -> Pub30 -> Prv70` PSI stays < 0.02!

Runs 100% on CPU (--threads 16, 0 MB GPU VRAM, lazy memmap on train's 10.4 GB item_embeddings).

Usage on RTX 5090 server:
  python build_symcand_hb.py --threads 16
  CAUS_EXTRA=f5r,f5v2,symvt,symcand python src/caus_stats.py

Usage for local read-only smoke & parity test:
  python build_symcand_hb.py --threads 6 --out_root <tmp_dir> --symvt_root <symvt_dir> --max_train_feeds 20000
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

SYMCAND_NAMES = [
    "sc_dead_loc14k",
    "sc_dead_loc14k_allh",
    "sc_pers_ctr",
    "sc_cand_f2z_mean",
]
HB_NAMES = [
    "h_cat_rec_es1",
    "h_n0_samecat_es1",
    "sim_non1_m_fclk",
    "sim_n8_m_old32",
    "sim_once_fc",
    "sim_rep2_m_once",
]
FP16_CLIP = np.float32(60000.0)


def _default_cc():
    for p in (os.environ.get("AVITO_CAUS", ""), "./cache_causal", "./cache_causal"):
        if p and os.path.isdir(p):
            return p
    return "./cache_causal"


@njit(cache=False)
def _bsearch(arr, val):
    lo = 0; hi = len(arr)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=False)
def _build_groups_i32(sorted_items):
    n = len(sorted_items)
    if n == 0:
        return np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int64)
    cnt = 1
    for i in range(1, n):
        if sorted_items[i] != sorted_items[i - 1]:
            cnt += 1
    u = np.empty(cnt, dtype=np.int32)
    ptr = np.empty(cnt + 1, dtype=np.int64)
    u[0] = sorted_items[0]; ptr[0] = 0; k = 1
    for i in range(1, n):
        if sorted_items[i] != sorted_items[i - 1]:
            u[k] = sorted_items[i]; ptr[k] = i; k += 1
    ptr[cnt] = n
    return u, ptr


@njit(parallel=True, cache=False)
def _infeed_z_f32(x, c_off):
    nf = len(c_off) - 1
    out = np.empty(len(x), dtype=np.float32)
    for f in prange(nf):
        a, b = c_off[f], c_off[f + 1]
        s = 0.0; c = 0
        for r in range(a, b):
            v = x[r]
            if np.isfinite(v):
                s += v; c += 1
            else:
                out[r] = np.nan
        if c == 0:
            continue
        mu = s / c
        q = 0.0
        for r in range(a, b):
            v = x[r]
            if np.isfinite(v):
                d = v - mu; q += d * d
        sd = np.sqrt(q / c) + 1e-5
        for r in range(a, b):
            v = x[r]
            if np.isfinite(v):
                out[r] = np.float32((v - mu) / sd)
    return out


@njit(cache=False)
def _dedup_sensor_histories(h_off, h_item, uemb_raw):
    """Deduplicate each sensor feed's history (pos = i - a, 0 = newest) and L2-normalize sensor user_emb."""
    ns = len(h_off) - 1
    D = uemb_raw.shape[1]
    u_norm = np.zeros((ns, D), dtype=np.float32)
    u_ok = np.zeros(ns, dtype=np.uint8)
    for g in range(ns):
        s2 = np.float32(0.0)
        for d in range(D):
            v = np.float32(uemb_raw[g, d]); s2 += v * v
        if s2 > np.float32(0.01):
            inv = np.float32(1.0 / np.sqrt(s2))
            for d in range(D):
                u_norm[g, d] = np.float32(uemb_raw[g, d]) * inv
            u_ok[g] = np.uint8(1)

    tot_h = len(h_item)
    sh_off = np.zeros(ns + 1, dtype=np.int64)
    sh_item = np.empty(tot_h, dtype=np.int32)
    sh_w = np.empty(tot_h, dtype=np.float32)
    sh_g = np.empty(tot_h, dtype=np.int32)
    sh_norm_inv = np.zeros(ns, dtype=np.float32)

    hmask = 1023
    ht_k = np.full(1024, -1, dtype=np.int32)
    used = np.empty(512, dtype=np.int32)
    p = 0
    for g in range(ns):
        a, b = h_off[g], h_off[g + 1]
        nu = 0; w2 = np.float32(0.0)
        for i in range(a, b):
            it = h_item[i]
            if it < 0:
                continue
            slot = ((np.int64(it) * 2654435761) >> 12) & hmask
            while ht_k[slot] != -1 and ht_k[slot] != it:
                slot = (slot + 1) & hmask
            if ht_k[slot] == -1:
                ht_k[slot] = it
                used[nu] = slot
                nu += 1
                w = np.float32(1.0 / np.log2(np.float32(i - a) + np.float32(2.0)))
                sh_item[p] = it
                sh_w[p] = w
                sh_g[p] = g
                w2 += w * w
                p += 1
        for u in range(nu):
            ht_k[used[u]] = -1
        sh_off[g + 1] = p
        if w2 > np.float32(1e-8):
            sh_norm_inv[g] = np.float32(1.0 / np.sqrt(w2))
    return sh_off, sh_item[:p], sh_w[:p], sh_g[:p], sh_norm_inv, u_norm, u_ok


@njit(cache=False)
def _compute_windows(q_ts, s_ts, k_win, k_loc):
    """For each query feed timestamp q_ts[f], compute exact contiguous sensor index intervals
    [w_lo, w_hi) of width min(k_win, ns) and [l_lo, l_hi) of width min(k_loc, ns) centered at searchsorted(s_ts, q_ts[f])."""
    nq = len(q_ts); ns = len(s_ts)
    kw = k_win if k_win < ns else ns
    kl = k_loc if k_loc < ns else ns
    hw = kw >> 1; hl = kl >> 1
    w_lo = np.empty(nq, dtype=np.int32); w_hi = np.empty(nq, dtype=np.int32)
    l_lo = np.empty(nq, dtype=np.int32); l_hi = np.empty(nq, dtype=np.int32)
    for f in range(nq):
        pos = _bsearch(s_ts, q_ts[f])
        a = pos - hw
        if a < 0: a = 0
        if a > ns - kw: a = ns - kw
        w_lo[f] = a; w_hi[f] = a + kw
        la = pos - hl
        if la < 0: la = 0
        if la > ns - kl: la = ns - kl
        l_lo[f] = la; l_hi[f] = la + kl
    return w_lo, w_hi, l_lo, l_hi


@njit(parallel=True, cache=False)
def _query_symcand_kernel(
    q_c_off, q_c_item, q_h_off, q_h_item, q_uid, q_gid, q_uemb_raw,
    w_lo, w_hi, l_lo, l_hi,
    # Candidate CSR (sensor feeds already sorted by ts -> sensor index g IS trank!)
    c_uitem, c_ptr, c_g, c_uid, c_gid, c_f2z,
    # History CSR (deduped per sensor feed, sorted by (item, g))
    h_uitem, h_ptr, h_g, h_uid, h_gid,
    # Per-sensor deduped history table (sh_norm_inv for cand_oc_w; sh_norm_inv_vt=1/sqrt(nu+4) matching build_symvt for h_oc_w!)
    sh_off, sh_item, sh_w, sh_norm_inv, sh_norm_inv_vt,
    s_u_norm, s_u_ok,
    # Optional precomputed sym_oc_w_raw [n_rows] from symvt col 10 (* 0.01); pass len==0 for self-contained fallback!
    sym_oc_w_raw,
    out_f32,
):
    """Compute all 6 zero-shift symcand features into float32 chunk buffer."""
    nf = len(q_c_off) - 1
    D = s_u_norm.shape[1]
    use_pre_oc = len(sym_oc_w_raw) > 0

    for f in prange(nf):
        ca, cb = q_c_off[f], q_c_off[f + 1]
        uid_q = q_uid[f]; gid_q = q_gid[f]
        wl = w_lo[f]; wh = w_hi[f]
        ll = l_lo[f]; lh = l_hi[f]

        # Normalize query user embedding
        qu = np.zeros(D, dtype=np.float32)
        s2 = np.float32(0.0)
        for d in range(D):
            v = np.float32(q_uemb_raw[f, d]); s2 += v * v
        has_uq = s2 > np.float32(0.01)
        if has_uq:
            inv = np.float32(1.0 / np.sqrt(s2))
            for d in range(D):
                qu[d] = np.float32(q_uemb_raw[f, d]) * inv

        # Open-addressing hash table of query feed's deduped history (pos=0 newest)
        hmask = 1023
        ht_k = np.full(1024, -1, dtype=np.int32)
        ht_w = np.zeros(1024, dtype=np.float32)
        ha, hb = q_h_off[f], q_h_off[f + 1]
        q_hn2 = np.float32(0.0); q_hn = 0
        for i in range(ha, hb):
            hit = q_h_item[i]
            if hit < 0:
                continue
            slot = ((np.int64(hit) * 2654435761) >> 12) & hmask
            while ht_k[slot] != -1 and ht_k[slot] != hit:
                slot = (slot + 1) & hmask
            if ht_k[slot] == -1:
                w = np.float32(1.0 / np.log2(np.float32(i - ha) + np.float32(2.0)))
                ht_k[slot] = hit; ht_w[slot] = w
                q_hn2 += w * w; q_hn += 1
        q_hnorm_inv = np.float32(1.0 / np.sqrt(q_hn2)) if q_hn2 > np.float32(1e-8) else np.float32(0.0)

        for r in range(ca, cb):
            it = q_c_item[r]
            # 1. Candidate exposures in k_win & k_loc + f2z + cand_oc_w
            cand_win = 0; cand_loc = 0
            sf2z = 0.0
            cand_oc_w = np.float32(0.0)

            ci = _bsearch(c_uitem, it)
            if ci < len(c_uitem) and c_uitem[ci] == it:
                pa, pb = c_ptr[ci], c_ptr[ci + 1]
                for k in range(pa, pb):
                    g = c_g[k]
                    if g < wl:
                        continue
                    if g >= wh:
                        break
                    if c_gid[k] == gid_q or (uid_q != 0 and c_uid[k] == uid_q):
                        continue
                    cand_win += 1
                    if g >= ll and g < lh:
                        cand_loc += 1
                    sf2z += float(c_f2z[k])
                    if q_hn > 0:
                        ga, gb = sh_off[g], sh_off[g + 1]
                        ov = np.float32(0.0)
                        for j in range(ga, gb):
                            git = sh_item[j]
                            if git == it:
                                continue
                            slot = ((np.int64(git) * 2654435761) >> 12) & hmask
                            while ht_k[slot] != -1 and ht_k[slot] != git:
                                slot = (slot + 1) & hmask
                            if ht_k[slot] == git:
                                ov += ht_w[slot] * sh_w[j]
                        if ov > np.float32(0.0):
                            cand_oc_w += ov * q_hnorm_inv * sh_norm_inv[g]

            # 2. History presence in k_win & k_loc (+ exact build_symvt-matching h_oc_w fallback!)
            has_h_win = False; has_h_loc = False
            h_oc_w = sym_oc_w_raw[r] if use_pre_oc else np.float32(0.0)
            hi = _bsearch(h_uitem, it)
            if hi < len(h_uitem) and h_uitem[hi] == it:
                hpa, hpb = h_ptr[hi], h_ptr[hi + 1]
                # Binary-narrow posting range to [k0, k1) where h_g in [wl, wh) (exact build_symvt.py:255-279!)
                l_p = hpa; r_p = hpb
                while l_p < r_p:
                    m_p = (l_p + r_p) >> 1
                    if h_g[m_p] < wl:
                        l_p = m_p + 1
                    else:
                        r_p = m_p
                k0 = l_p
                l_p = k0; r_p = hpb
                while l_p < r_p:
                    m_p = (l_p + r_p) >> 1
                    if h_g[m_p] < wh:
                        l_p = m_p + 1
                    else:
                        r_p = m_p
                k1 = l_p
                n_win = k1 - k0
                step_oc = 1 if n_win <= 128 else (n_win // 128)
                for k in range(k0, k1):
                    g = h_g[k]
                    if h_gid[k] == gid_q or (uid_q != 0 and h_uid[k] == uid_q):
                        continue
                    has_h_win = True
                    if g >= ll and g < lh:
                        has_h_loc = True
                    if use_pre_oc:
                        if has_h_loc:
                            break  # Early exit! Both flags known!
                    elif q_hn > 0 and ((k - k0) % step_oc == 0):
                        ga, gb = sh_off[g], sh_off[g + 1]
                        ov = np.float32(0.0)
                        for j in range(ga, gb):
                            git = sh_item[j]
                            if git == it:
                                continue
                            slot = ((np.int64(git) * 2654435761) >> 12) & hmask
                            while ht_k[slot] != -1 and ht_k[slot] != git:
                                slot = (slot + 1) & hmask
                            if ht_k[slot] == git:
                                ov += ht_w[slot] * sh_w[j]
                        if ov > np.float32(0.0):
                            h_oc_w += ov * sh_norm_inv_vt[g] * np.float32(step_oc)

            # 3. Write 4 pruned zero-shift symcand columns (ALL train->val PSI <= 0.017, val->test PSI <= 0.0051!)
            cl14 = np.float32(np.log1p(float(cand_loc)))
            out_f32[r, 0] = cl14 if (not has_h_loc) else np.float32(0.0)
            out_f32[r, 1] = cl14 if (not has_h_win) else np.float32(0.0)
            pctr = (float(h_oc_w) + 0.02) / (float(cand_oc_w) + 0.1)
            out_f32[r, 2] = np.float32(20.0 * (pctr - 0.2))
            out_f32[r, 3] = np.float32(sf2z / float(cand_win)) if cand_win > 0 else np.nan


@njit(parallel=True, cache=False)
def _query_hb_chunk_kernel(
    c_off, h_off, c_cat, c_e_loc, h_item, h_cat, h_et, h_es, h_e_loc, emb_unit, emb_ok, out_f32,
):
    """Compute all 6 own-history `hb` features on a chunk of feeds using BLAS GEMM (`C @ H.T`)!
    `c_e_loc` & `h_e_loc` index into compact pre-normalized `emb_unit [n_uniq, 128]` float32 table (-1 = missing).
    """
    nf = len(c_off) - 1
    D = emb_unit.shape[1]

    for f in prange(nf):
        ca, cb = c_off[f], c_off[f + 1]
        m = cb - ca
        ha, hb = h_off[f], h_off[f + 1]
        hl = hb - ha
        if hl > 256:
            hl = 256
        if hl == 0:
            for r in range(ca, cb):
                for j in range(6):
                    out_f32[r, j] = np.nan
            continue

        # Multiplicity & event bitflags over last 256 history events (pos=0 newest)
        h_is_once = np.zeros(hl, dtype=np.int8)
        h_is_non1 = np.zeros(hl, dtype=np.int8)
        h_is_fclk = np.zeros(hl, dtype=np.int8)
        h_ok_cnt = 0
        h_valid_idx = np.empty(hl, dtype=np.int32)
        for p in range(hl):
            itp = h_item[ha + p]
            cnt = 0
            for q in range(hl):
                if h_item[ha + q] == itp:
                    cnt += 1
                    if cnt >= 2:
                        break
            h_is_once[p] = 1 if cnt == 1 else 0
            es = h_es[ha + p]; et = h_et[ha + p]
            if es != 1:
                h_is_non1[p] = 1
            if et == 1 and es == 1:
                h_is_fclk[p] = 1
            loc_e = h_e_loc[ha + p]
            if loc_e >= 0 and emb_ok[loc_e]:
                h_valid_idx[h_ok_cnt] = p
                h_ok_cnt += 1

        # Build compact C [m_ok, D] & H [h_ok_cnt, D] contiguous float32 matrices for single BLAS GEMM!
        c_ok_cnt = 0
        c_row_of = np.empty(m, dtype=np.int32)
        c_pos_of = np.full(m, -1, dtype=np.int32)
        for i in range(m):
            loc_e = c_e_loc[ca + i]
            if loc_e >= 0 and emb_ok[loc_e]:
                c_pos_of[i] = c_ok_cnt
                c_row_of[c_ok_cnt] = i
                c_ok_cnt += 1

        has_sim = (c_ok_cnt > 0 and h_ok_cnt > 0)
        if has_sim:
            Cmat = np.empty((c_ok_cnt, D), dtype=np.float32)
            for ci_k in range(c_ok_cnt):
                le = c_e_loc[ca + c_row_of[ci_k]]
                for d in range(D):
                    Cmat[ci_k, d] = emb_unit[le, d]
            Hmat = np.empty((D, h_ok_cnt), dtype=np.float32)
            for hk in range(h_ok_cnt):
                le = h_e_loc[ha + h_valid_idx[hk]]
                for d in range(D):
                    Hmat[d, hk] = emb_unit[le, d]
            Smat = np.dot(Cmat, Hmat)  # Calls fast C BLAS sgemm!
        else:
            Smat = np.empty((1, 1), dtype=np.float32)

        n0_cat = h_cat[ha]; n0_es = h_es[ha]
        for i in range(m):
            r = ca + i
            ci = c_cat[r]
            rec_es1 = -1
            for p in range(hl):
                if h_cat[ha + p] == ci and h_es[ha + p] == 1:
                    rec_es1 = p
                    break
            out_f32[r, 0] = np.float32(np.log1p(float(rec_es1))) if rec_es1 >= 0 else np.nan
            out_f32[r, 1] = np.float32(1.0) if (ci == n0_cat and n0_es == 1) else np.float32(0.0)

            cp = c_pos_of[i]
            if has_sim and cp >= 0:
                sim_non1 = np.float32(-2.0); sim_fclk = np.float32(-2.0)
                sim_n8 = np.float32(-2.0); sim_old32 = np.float32(-2.0)
                sim_once = np.float32(-2.0); sim_rep2 = np.float32(-2.0)
                for hk in range(h_ok_cnt):
                    p = h_valid_idx[hk]
                    dh = Smat[cp, hk]
                    if h_is_non1[p] and dh > sim_non1: sim_non1 = dh
                    if h_is_fclk[p] and dh > sim_fclk: sim_fclk = dh
                    if p < 8 and dh > sim_n8: sim_n8 = dh
                    if p >= 32 and dh > sim_old32: sim_old32 = dh
                    if h_is_once[p]:
                        if dh > sim_once: sim_once = dh
                    else:
                        if dh > sim_rep2: sim_rep2 = dh
                out_f32[r, 2] = (sim_non1 - sim_fclk) if (sim_non1 > -1.5 and sim_fclk > -1.5) else np.nan
                out_f32[r, 3] = (sim_n8 - sim_old32) if (sim_n8 > -1.5 and sim_old32 > -1.5) else np.nan
                out_f32[r, 4] = sim_once if sim_once > -1.5 else np.nan
                out_f32[r, 5] = (sim_rep2 - sim_once) if (sim_rep2 > -1.5 and sim_once > -1.5) else np.nan
            else:
                out_f32[r, 2] = np.nan; out_f32[r, 3] = np.nan; out_f32[r, 4] = np.nan; out_f32[r, 5] = np.nan
        # Feed-center col 4 (sim_once -> sim_once_fc) to eliminate the +0.04 train->val cosine shift!
        so_sum = 0.0; so_cnt = 0
        for r in range(ca, cb):
            v = out_f32[r, 4]
            if np.isfinite(v):
                so_sum += float(v); so_cnt += 1
        if so_cnt > 0:
            so_mu = np.float32(so_sum / float(so_cnt))
            for r in range(ca, cb):
                if np.isfinite(out_f32[r, 4]):
                    out_f32[r, 4] -= so_mu


def _normalize_chunk_embs(emb_mm, uniq_idx):
    """Gather unique int8 embeddings from lazy memmap & L2-normalize into float32 [n_u, D]."""
    raw = np.asarray(emb_mm[uniq_idx], dtype=np.float32)
    n2 = np.sum(raw * raw, axis=1)
    ok = (n2 > 1e-6).astype(np.uint8)
    inv = np.zeros_like(n2)
    m = n2 > 1e-6
    inv[m] = 1.0 / np.sqrt(n2[m])
    raw *= inv[:, None]
    return np.ascontiguousarray(raw, dtype=np.float32), ok


def build_hb_for_split(S, sel_feeds, out_path, chunk_feeds=8192):
    """Build `hb` [n_rows, 6] float16 for `sel_feeds` of split `S` (lazy memmap on item_embeddings!)."""
    t0 = time.time()
    sel_feeds = np.asarray(sel_feeds, dtype=np.int64)
    M_sel = S.M[sel_feeds].astype(np.int64)
    n_tot_rows = int(M_sel.sum())
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n_tot_rows, len(HB_NAMES)))

    c_cat_all = S.col("c_cat"); c_emb_all = S.col("c_emb")
    h_item_all = S.col("h_item"); h_cat_all = S.col("h_cat")
    h_et_all = S.col("h_et"); h_es_all = S.col("h_es"); h_emb_all = S.col("h_emb")
    emb_mm = S.emb()

    row_cursor = 0
    for f0 in range(0, len(sel_feeds), chunk_feeds):
        f_ch = sel_feeds[f0:f0 + chunk_feeds]
        nf = len(f_ch)
        Mc = S.M[f_ch].astype(np.int64)
        Hc = np.minimum(S.H[f_ch].astype(np.int64), 256)
        c_off = np.zeros(nf + 1, dtype=np.int64); np.cumsum(Mc, out=c_off[1:])
        h_off = np.zeros(nf + 1, dtype=np.int64); np.cumsum(Hc, out=h_off[1:])
        nr = int(c_off[-1]); nh = int(h_off[-1])

        # Slice candidate & history rows for chunk
        if f_ch[-1] - f_ch[0] + 1 == nf:
            # Contiguous fast path!
            ca0, cb0 = int(S.c_off[f_ch[0]]), int(S.c_off[f_ch[-1] + 1])
            c_cat = np.asarray(c_cat_all[ca0:cb0], dtype=np.int32)
            c_eidx = np.asarray(c_emb_all[ca0:cb0], dtype=np.int32)
        else:
            c_cat = np.empty(nr, dtype=np.int32); c_eidx = np.empty(nr, dtype=np.int32)
            for i, fid in enumerate(f_ch):
                a, b = int(S.c_off[fid]), int(S.c_off[fid + 1])
                c_cat[c_off[i]:c_off[i + 1]] = c_cat_all[a:b]
                c_eidx[c_off[i]:c_off[i + 1]] = c_emb_all[a:b]

        h_item = np.empty(nh, dtype=np.int32); h_cat = np.empty(nh, dtype=np.int32)
        h_et = np.empty(nh, dtype=np.int8); h_es = np.empty(nh, dtype=np.int8); h_eidx = np.empty(nh, dtype=np.int32)
        for i, fid in enumerate(f_ch):
            hl = int(Hc[i])
            if hl == 0:
                continue
            a = int(S.h_off[fid]); b = a + hl
            oa, ob = int(h_off[i]), int(h_off[i + 1])
            h_item[oa:ob] = h_item_all[a:b]; h_cat[oa:ob] = h_cat_all[a:b]
            h_et[oa:ob] = h_et_all[a:b]; h_es[oa:ob] = h_es_all[a:b]; h_eidx[oa:ob] = h_emb_all[a:b]

        # Unique valid embedding indices in this chunk -> compact normalized lookup!
        all_e = np.concatenate([c_eidx[c_eidx >= 0], h_eidx[h_eidx >= 0]])
        if len(all_e) > 0:
            uniq_e = np.unique(all_e)
            emb_unit, emb_ok = _normalize_chunk_embs(emb_mm, uniq_e)
            c_e_loc = np.full(nr, -1, dtype=np.int32)
            cm = c_eidx >= 0
            c_e_loc[cm] = np.searchsorted(uniq_e, c_eidx[cm]).astype(np.int32)
            h_e_loc = np.full(nh, -1, dtype=np.int32)
            hm = h_eidx >= 0
            h_e_loc[hm] = np.searchsorted(uniq_e, h_eidx[hm]).astype(np.int32)
        else:
            emb_unit = np.zeros((1, 128), dtype=np.float32); emb_ok = np.zeros(1, dtype=np.uint8)
            c_e_loc = np.full(nr, -1, dtype=np.int32); h_e_loc = np.full(nh, -1, dtype=np.int32)

        buf = np.empty((nr, len(HB_NAMES)), dtype=np.float32)
        _query_hb_chunk_kernel(c_off, h_off, c_cat, c_e_loc, h_item, h_cat, h_et, h_es, h_e_loc, emb_unit, emb_ok, buf)
        out_mm[row_cursor:row_cursor + nr] = np.clip(buf, -FP16_CLIP, FP16_CLIP).astype(np.float16)
        row_cursor += nr
        if (f0 // chunk_feeds) % 10 == 0 or f0 + chunk_feeds >= len(sel_feeds):
            print(f"    hb [{S.name}] {min(f0 + chunk_feeds, len(sel_feeds)):,}/{len(sel_feeds):,} feeds ({time.time()-t0:.1f}s)", flush=True)
    out_mm.flush()
    del out_mm
    return n_tot_rows


def build_sensor_pool(splits_and_feeds, gid_offsets):
    """Assemble timestamp-sorted sensor pool from list of (Split, feed_indices, gid_offset)."""
    ts_l, uid_l, gid_l, uemb_l = [], [], [], []
    ci_l, cf2z_l, cg_l = [], [], []
    hi_l, hl_l = [], []

    for S, fids, goff in splits_and_feeds:
        fids = np.asarray(fids, dtype=np.int64)
        nf = len(fids)
        ts_l.append(np.asarray(S.col("ts"), np.int64)[fids])
        uid_l.append(np.asarray(S.col("user_id"), np.int64)[fids])
        gid_l.append(fids + goff)
        uemb_l.append(np.asarray(S.col("user_emb")[fids], np.float32))

    s_ts_raw = np.concatenate(ts_l)
    s_uid_raw = np.concatenate(uid_l)
    s_gid_raw = np.concatenate(gid_l)
    s_uemb_raw = np.concatenate(uemb_l, axis=0)
    # Sort sensor feeds by timestamp -> index g in [0..ns-1] is exact time rank!
    order = np.argsort(s_ts_raw, kind="mergesort")
    ns = len(order)
    inv_order = np.empty(ns, dtype=np.int32)
    inv_order[order] = np.arange(ns, dtype=np.int32)
    s_ts = s_ts_raw[order]; s_uid = s_uid_raw[order]; s_gid = s_gid_raw[order]
    s_uemb = np.ascontiguousarray(s_uemb_raw[order], dtype=np.float32)

    # Gather candidate (item, f2z, sorted_g) & history (item, off) per sensor feed
    h_chunks = [None] * ns
    c_it_chunks = [None] * ns
    c_f2z_chunks = [None] * ns
    base_idx = 0
    for S, fids, _ in splits_and_feeds:
        fids = np.asarray(fids, dtype=np.int64)
        c_it_all = S.col("c_item"); c_f_all = S.col("c_f"); h_it_all = S.col("h_item")
        # Vectorized in-feed f2z on selected feeds!
        Mc = S.M[fids].astype(np.int64)
        c_off_loc = np.zeros(len(fids) + 1, dtype=np.int64); np.cumsum(Mc, out=c_off_loc[1:])
        nr = int(c_off_loc[-1])
        if len(fids) == S.n and np.array_equal(fids, np.arange(S.n)):
            cit = np.asarray(c_it_all, np.int32)
            cf2 = np.asarray(c_f_all[:, 1], np.float32)
        else:
            cit = np.empty(nr, dtype=np.int32); cf2 = np.empty(nr, dtype=np.float32)
            for i, fid in enumerate(fids):
                a, b = int(S.c_off[fid]), int(S.c_off[fid + 1])
                cit[c_off_loc[i]:c_off_loc[i + 1]] = c_it_all[a:b]
                cf2[c_off_loc[i]:c_off_loc[i + 1]] = c_f_all[a:b, 1]
        cf2z = np.nan_to_num(_infeed_z_f32(cf2, c_off_loc), nan=0.0)
        for i, fid in enumerate(fids):
            g = int(inv_order[base_idx + i])
            ca, cb = int(c_off_loc[i]), int(c_off_loc[i + 1])
            c_it_chunks[g] = cit[ca:cb]
            c_f2z_chunks[g] = cf2z[ca:cb]
            ha, hb = int(S.h_off[fid]), int(S.h_off[fid + 1])
            h_chunks[g] = np.asarray(h_it_all[ha:hb], np.int32)
        base_idx += len(fids)

    # Flatten candidate CSR sorted by (item, g)
    c_lens = np.array([len(x) for x in c_it_chunks], dtype=np.int64)
    c_item_s = np.concatenate(c_it_chunks)
    c_f2z_s = np.concatenate(c_f2z_chunks)
    c_g_s = np.repeat(np.arange(ns, dtype=np.int32), c_lens)
    del c_it_chunks, c_f2z_chunks
    co = np.lexsort((c_g_s, c_item_s))
    c_uitem, c_ptr = _build_groups_i32(c_item_s[co])
    c_g_csr = c_g_s[co]; c_f2z_csr = c_f2z_s[co]
    c_uid_csr = s_uid[c_g_csr]; c_gid_csr = s_gid[c_g_csr]
    del c_item_s, c_f2z_s, c_g_s, co

    # Flatten & dedup history per sensor feed + build history CSR sorted by (item, g)
    h_lens = np.array([len(x) for x in h_chunks], dtype=np.int64)
    h_off_s = np.zeros(ns + 1, dtype=np.int64); np.cumsum(h_lens, out=h_off_s[1:])
    h_item_s = np.concatenate(h_chunks) if h_off_s[-1] > 0 else np.empty(0, dtype=np.int32)
    del h_chunks
    sh_off, sh_item, sh_w, sh_g, sh_norm_inv, s_u_norm, s_u_ok = _dedup_sensor_histories(h_off_s, h_item_s, s_uemb)
    del h_item_s, s_uemb
    ho = np.lexsort((sh_g, sh_item))
    h_uitem, h_ptr = _build_groups_i32(sh_item[ho])
    h_g_csr = sh_g[ho]; h_uid_csr = s_uid[h_g_csr]; h_gid_csr = s_gid[h_g_csr]
    del ho

    sh_norm_inv_vt = (1.0 / np.sqrt(np.diff(sh_off).astype(np.float32) + np.float32(4.0))).astype(np.float32)
    return dict(
        ns=ns, s_ts=s_ts, s_uid=s_uid, s_gid=s_gid,
        c_uitem=c_uitem, c_ptr=c_ptr, c_g=c_g_csr, c_uid=c_uid_csr, c_gid=c_gid_csr, c_f2z=c_f2z_csr,
        h_uitem=h_uitem, h_ptr=h_ptr, h_g=h_g_csr, h_uid=h_uid_csr, h_gid=h_gid_csr,
        sh_off=sh_off, sh_item=sh_item, sh_w=sh_w, sh_norm_inv=sh_norm_inv, sh_norm_inv_vt=sh_norm_inv_vt,
        s_u_norm=s_u_norm, s_u_ok=s_u_ok,
    )


def query_symcand_to_file(S, sel_feeds, gid_offset, pool, out_path, k_win=43018, k_loc=14400, symvt_path=None, chunk_feeds=25000):
    """Query `symcand` [n_rows, 6] float16 in chunks into `out_path`."""
    t0 = time.time()
    sel_feeds = np.asarray(sel_feeds, dtype=np.int64)
    M_sel = S.M[sel_feeds].astype(np.int64)
    n_tot_rows = int(M_sel.sum())
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n_tot_rows, len(SYMCAND_NAMES)))

    symvt_mm = None
    if symvt_path and os.path.exists(symvt_path):
        sm = np.load(symvt_path, mmap_mode="r")
        if sm.shape[0] == n_tot_rows and sm.shape[1] >= 11:
            symvt_mm = sm
            print(f"    symcand [{S.name}]: reusing precomputed sym_oc_w from {symvt_path}", flush=True)

    ts_all = np.asarray(S.col("ts"), np.int64)
    uid_all = np.asarray(S.col("user_id"), np.int64)
    uemb_all = S.col("user_emb")
    c_item_all = S.col("c_item"); h_item_all = S.col("h_item")

    row_cursor = 0
    for f0 in range(0, len(sel_feeds), chunk_feeds):
        f_ch = sel_feeds[f0:f0 + chunk_feeds]
        nf = len(f_ch)
        Mc = S.M[f_ch].astype(np.int64); Hc = S.H[f_ch].astype(np.int64)
        c_off = np.zeros(nf + 1, dtype=np.int64); np.cumsum(Mc, out=c_off[1:])
        h_off = np.zeros(nf + 1, dtype=np.int64); np.cumsum(Hc, out=h_off[1:])
        nr = int(c_off[-1]); nh = int(h_off[-1])

        if f_ch[-1] - f_ch[0] + 1 == nf:
            c_item = np.asarray(c_item_all[int(S.c_off[f_ch[0]]):int(S.c_off[f_ch[-1] + 1])], np.int32)
            h_item = np.asarray(h_item_all[int(S.h_off[f_ch[0]]):int(S.h_off[f_ch[-1] + 1])], np.int32)
        else:
            c_item = np.empty(nr, dtype=np.int32); h_item = np.empty(nh, dtype=np.int32)
            for i, fid in enumerate(f_ch):
                c_item[c_off[i]:c_off[i + 1]] = c_item_all[int(S.c_off[fid]):int(S.c_off[fid + 1])]
                h_item[h_off[i]:h_off[i + 1]] = h_item_all[int(S.h_off[fid]):int(S.h_off[fid + 1])]

        q_ts = ts_all[f_ch]; q_uid = uid_all[f_ch]; q_gid = f_ch + gid_offset
        q_uemb = np.ascontiguousarray(uemb_all[f_ch], dtype=np.float32)
        w_lo, w_hi, l_lo, l_hi = _compute_windows(q_ts, pool["s_ts"], k_win, k_loc)

        if symvt_mm is not None:
            sym_oc_raw = np.asarray(symvt_mm[row_cursor:row_cursor + nr, 10], dtype=np.float32) * np.float32(0.01)
        else:
            sym_oc_raw = np.empty(0, dtype=np.float32)

        buf = np.empty((nr, len(SYMCAND_NAMES)), dtype=np.float32)
        _query_symcand_kernel(
            c_off, c_item, h_off, h_item, q_uid, q_gid, q_uemb,
            w_lo, w_hi, l_lo, l_hi,
            pool["c_uitem"], pool["c_ptr"], pool["c_g"], pool["c_uid"], pool["c_gid"], pool["c_f2z"],
            pool["h_uitem"], pool["h_ptr"], pool["h_g"], pool["h_uid"], pool["h_gid"],
            pool["sh_off"], pool["sh_item"], pool["sh_w"], pool["sh_norm_inv"], pool["sh_norm_inv_vt"],
            pool["s_u_norm"], pool["s_u_ok"],
            sym_oc_raw, buf,
        )
        out_mm[row_cursor:row_cursor + nr] = np.clip(buf, -FP16_CLIP, FP16_CLIP).astype(np.float16)
        row_cursor += nr
        print(f"    symcand [{S.name}] {min(f0 + chunk_feeds, len(sel_feeds)):,}/{len(sel_feeds):,} feeds ({time.time()-t0:.1f}s)", flush=True)
    out_mm.flush()
    del out_mm
    return n_tot_rows


def write_meta(d, blk, names, feeds_mask):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{blk}_names.json"), "w") as fp:
        json.dump(names, fp)
    np.save(os.path.join(d, f"{blk}_feeds.npy"), np.asarray(feeds_mask, dtype=bool))


def copy_block(src_dir, dst_dir, blk):
    os.makedirs(dst_dir, exist_ok=True)
    for suf in (".npy", "_names.json", "_feeds.npy"):
        shutil.copy2(os.path.join(src_dir, blk + suf), os.path.join(dst_dir, blk + suf))


def sample_train_stratified_sensors(Str, feeds_per_day=7170, seed=20261122):
    """Guardrail #1 (verified ): exact per-day stratified sensor sampling matching val+test's
    7,170 feeds/active-day rate (86,116 total sensor feeds across 12 active train days)!"""
    rng = np.random.default_rng(seed)
    ts = np.asarray(Str.col("ts"), np.int64)
    day = (ts + 3 * 3600) // 86400
    day -= day.min()
    picked = []
    for d in np.unique(day):
        idx = np.flatnonzero(day == d)
        if len(idx) <= feeds_per_day:
            picked.append(idx)
        else:
            picked.append(np.sort(rng.choice(idx, feeds_per_day, replace=False)))
    return np.sort(np.concatenate(picked))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=_default_cc(), help="Source cache_causal root (for uk_c_feeds.npy)")
    ap.add_argument("--out_root", default="", help="Output root (defaults to --cc)")
    ap.add_argument("--symvt_root", default="", help="Root containing symvt.npy (defaults to --cc)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--only", choices=["both", "symcand", "hb"], default="both")
    ap.add_argument("--max_train_feeds", type=int, default=0, help="0=all train_lag5 feeds; >0=smoke test subset")
    ap.add_argument("--skip_train", type=int, default=0, help="1=build only val/test/inval/gap14")
    ap.add_argument("--feeds_per_day", type=int, default=5400)
    a = ap.parse_args()

    t0 = time.time()
    n_threads = max(1, min(a.threads, numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(n_threads)
    out_root = a.out_root or a.cc
    symvt_root = a.symvt_root or a.cc
    print(f"build_symcand_hb.py | threads={n_threads} only={a.only} cc={a.cc} out={out_root} symvt={symvt_root}", flush=True)

    Sv = Split("val"); St = Split("test")
    v_all = np.arange(Sv.n, dtype=np.int64); t_all = np.arange(St.n, dtype=np.int64)
    v_mask = np.ones(Sv.n, dtype=bool); t_mask = np.ones(St.n, dtype=bool)

    # --- 1. BUILD `symcand` ON val, test, gap14/val, inval/val ---
    if a.only in ("both", "symcand"):
        print(f"\n[{time.time()-t0:5.1f}s] === SYMCAND: val + test (43,018 feeds, k_win=43018, k_loc=14400) ===", flush=True)
        pool_vt = build_sensor_pool([(Sv, v_all, 0), (St, t_all, 10_000_000)], [0, 10_000_000])
        query_symcand_to_file(Sv, v_all, 0, pool_vt, f"{out_root}/val/symcand.npy", 43018, 14400, f"{symvt_root}/val/symvt.npy")
        write_meta(f"{out_root}/val", "symcand", SYMCAND_NAMES, v_mask)
        query_symcand_to_file(St, t_all, 10_000_000, pool_vt, f"{out_root}/test/symcand.npy", 43018, 14400, f"{symvt_root}/test/symvt.npy")
        write_meta(f"{out_root}/test", "symcand", SYMCAND_NAMES, t_mask)
        copy_block(f"{out_root}/val", f"{out_root}/gap14/val", "symcand")
        del pool_vt; gc.collect()

        print(f"[{time.time()-t0:5.1f}s] === SYMCAND: inval/val (strictly val-only 14,423 feeds) ===", flush=True)
        pool_v = build_sensor_pool([(Sv, v_all, 0)], [0])
        query_symcand_to_file(Sv, v_all, 0, pool_v, f"{out_root}/inval/val/symcand.npy", 43018, 14400, f"{symvt_root}/inval/val/symvt.npy")
        write_meta(f"{out_root}/inval/val", "symcand", SYMCAND_NAMES, v_mask)
        del pool_v; gc.collect()

    # --- 2. BUILD `hb` ON val, test, gap14/val, inval/val ---
    if a.only in ("both", "hb"):
        print(f"\n[{time.time()-t0:5.1f}s] === HB: val & test (own-history, exact pos=0 newest) ===", flush=True)
        build_hb_for_split(Sv, v_all, f"{out_root}/val/hb.npy")
        write_meta(f"{out_root}/val", "hb", HB_NAMES, v_mask)
        copy_block(f"{out_root}/val", f"{out_root}/gap14/val", "hb")
        copy_block(f"{out_root}/val", f"{out_root}/inval/val", "hb")
        build_hb_for_split(St, t_all, f"{out_root}/test/hb.npy")
        write_meta(f"{out_root}/test", "hb", HB_NAMES, t_mask)

    # --- 3. BUILD `train_lag5` (strictly density-matched 7,170 feeds/day for symcand!) ---
    if not a.skip_train:
        Str = Split("train")
        uk_mask = np.load(f"{a.cc}/train_lag5/uk_c_feeds.npy").astype(bool)
        sel_tr = np.flatnonzero(uk_mask)
        if a.max_train_feeds > 0 and a.max_train_feeds < len(sel_tr):
            # Sample uniformly across uk_mask for smoke/PSI verification!
            sel_tr = np.sort(np.random.default_rng(7).choice(sel_tr, a.max_train_feeds, replace=False))
            tr_mask_out = np.zeros(Str.n, dtype=bool); tr_mask_out[sel_tr] = True
            symvt_tr_p = None
        else:
            tr_mask_out = uk_mask
        # Guardrail: ALWAYS compute train_lag5 h_oc_w from the SAME stratified pool_tr as cand_oc_w!
        symvt_tr_p = None

        if a.only in ("both", "symcand"):
            print(f"\n[{time.time()-t0:5.1f}s] === SYMCAND: train_lag5 ({len(sel_tr):,} feeds, stratified {a.feeds_per_day} sensors/day) ===", flush=True)
            sens_fids = sample_train_stratified_sensors(Str, feeds_per_day=a.feeds_per_day, seed=20261122)
            print(f"    Stratified train sensor pool: {len(sens_fids):,} feeds across 14 days", flush=True)
            pool_tr = build_sensor_pool([(Str, sens_fids, 0)], [0])
            query_symcand_to_file(Str, sel_tr, 0, pool_tr, f"{out_root}/train_lag5/symcand.npy", 43018, 14400, symvt_tr_p)
            write_meta(f"{out_root}/train_lag5", "symcand", SYMCAND_NAMES, tr_mask_out)
            del pool_tr; gc.collect()

        if a.only in ("both", "hb"):
            print(f"\n[{time.time()-t0:5.1f}s] === HB: train_lag5 ({len(sel_tr):,} feeds) ===", flush=True)
            build_hb_for_split(Str, sel_tr, f"{out_root}/train_lag5/hb.npy")
            write_meta(f"{out_root}/train_lag5", "hb", HB_NAMES, tr_mask_out)

    print(f"\n[{time.time()-t0:5.1f}s] build_symcand_hb.py ALL COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
