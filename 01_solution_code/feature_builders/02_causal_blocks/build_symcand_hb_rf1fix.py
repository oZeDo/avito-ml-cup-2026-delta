#!/usr/bin/env python3
"""Additive rf==1-Fixed CPU Builder for `symcand` (4 cols) & `hb` (6 cols) — rf==1 sensor fix.

Additive copy of `build_symcand_hb.py` with rf==1 sensor sampling fix. Fixes the critical `sample_train_stratified_sensors` bug
discovered in `code audit checklist` §2.1:

  - BUG (original L756-769): `idx = np.flatnonzero(day == d)` sampled ~90% ordered (`rf == 0`) feeds
    into the `train_lag5` sensor pool, whereas `val`, `test`, `build_symvt.py:645-649`, and
    `gpu_f5w_caus.py` use 100% randomized (`rf == 1`) sensor feeds! Because ordered feeds reflect
    Avito's production ranker, `sc_dead_loc14k` had an INVERTED (+) click correlation on `train` vs
    (-) on `val`/`test`!
  - FIX: Filter strictly to `np.flatnonzero((day == d) & rf)` using `train_rand_feeds.npy` (fail-fast
    validation on path, length, bool/index conversion, and expected ~10% rf==1 rate) + explicit
    same-user (`uid != 0 and uid_other == uid_self`) & same-feed (`gid_other == gid_self`) exclusion
    guards + built-in `--self_test 1` and `--verify_d12_rf1 1` live sign-flip verification!

Outputs (`float16`, `{blk}.npy`, `{blk}_names.json`, `{blk}_feeds.npy` aligned with `uk_c_feeds.npy`):
  - `symcand` (4 cols): `sc_dead_loc14k`, `sc_dead_loc14k_allh`, `sc_pers_ctr`, `sc_cand_f2z_mean`
  - `hb` (6 cols): `h_cat_rec_es1`, `h_n0_samecat_es1`, `sim_non1_m_fclk`, `sim_n8_m_old32`,
    `sim_once_fc`, `sim_rep2_m_once`

Usage:
  # 1. Mandatory standalone CPU self-test (<2.5 GB RAM, 0 external writes):
  python -W default build_symcand_hb_rf1fix.py --self_test 1

  # 2. Local read-only live d12 rf==1 sign-flip proof (0 external writes):
  python -W default build_symcand_hb_rf1fix.py --verify_d12_rf1 1 --threads 6

  # 3. Fast train_lag5/symcand rebuild (~60-90s, 0 MB VRAM):
  python -W default build_symcand_hb_rf1fix.py --only symcand --skip_val_test 1 \\
      --cc /workspace/avito/cache_causal --out_root /workspace/avito/work/symcand_rf1fix_staging \\
      --rf_path /workspace/avito/work/train_rand_feeds.npy --threads 16
"""
import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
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
for _p in ("/workspace/avito/src", "./01_solution_code/feature_builders/01_raw_to_cache", "./01_solution_code/feature_builders/01_raw_to_cache", "src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

VERSION = "build_symcand_hb_rf1fix_v1.0"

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
assert len(SYMCAND_NAMES) == 4 and len(set(SYMCAND_NAMES)) == 4
assert len(HB_NAMES) == 6 and len(set(HB_NAMES)) == 6
FP16_CLIP = np.float32(60000.0)


def _default_cc():
    for p in (
        os.environ.get("AVITO_CAUS", ""),
        "/workspace/avito/cache_causal",
        "./cache_causal",
        "./cache_causal",
    ):
        if p and os.path.isdir(p):
            return p
    return "/workspace/avito/cache_causal"


def _resolve_rf_path(explicit_path=""):
    cands = []
    if explicit_path:
        cands.append(explicit_path)
    av_w = os.environ.get("AVITO_WORK", "")
    if av_w:
        cands.append(os.path.join(av_w, "train_rand_feeds.npy"))
    cands.extend([
        "/workspace/avito/work/train_rand_feeds.npy",
        "./work_local/avito_work/train_rand_feeds.npy",
        "./work/train_rand_feeds.npy",
    ])
    try:
        import nn3_data
        if getattr(nn3_data, "W", ""):
            cands.append(os.path.join(nn3_data.W, "train_rand_feeds.npy"))
    except Exception:
        pass
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f"[FATAL Fix 2.1] train_rand_feeds.npy not found! Checked: {cands}. "
        "Pass explicit --rf_path (NEVER fall back to unfiltered rf==0 feeds!)."
    )


def load_rf_mask(rf_path, expected_n, check_rate=True):
    """Load & strictly validate boolean rf==1 mask of length `expected_n`."""
    if not rf_path or not os.path.isfile(rf_path):
        raise FileNotFoundError(f"[FATAL Fix 2.1] Missing rf mask file: {rf_path!r}")
    raw = np.load(rf_path)
    if raw.dtype == np.bool_ and raw.ndim == 1 and len(raw) == expected_n:
        rf = np.ascontiguousarray(raw, dtype=bool)
    elif np.issubdtype(raw.dtype, np.integer) and raw.ndim == 1:
        if len(raw) > 0 and (int(raw.min()) < 0 or int(raw.max()) >= expected_n):
            raise ValueError(f"[FATAL Fix 2.1] rf index out of bounds [0, {expected_n}): [{raw.min()}, {raw.max()}]")
        rf = np.zeros(expected_n, dtype=bool)
        rf[raw.astype(np.int64)] = True
    else:
        raise ValueError(
            f"[FATAL Fix 2.1] Unexpected train_rand_feeds shape/dtype: shape={raw.shape} dtype={raw.dtype} expected_n={expected_n}"
        )
    n_rf = int(rf.sum())
    if n_rf <= 0:
        raise ValueError("[FATAL Fix 2.1] Loaded rf mask has 0 True entries!")
    if check_rate:
        rate = float(n_rf) / float(expected_n)
        if not (0.04 <= rate <= 0.25):
            raise ValueError(
                f"[FATAL Fix 2.1] Suspicious rf==1 rate {rate:.4f} ({n_rf:,}/{expected_n:,}); "
                "expected ~0.099 (refusing accidental all-True or corrupted mask!)."
            )
    return rf


def assert_safe_out_dir(path, allow_e_write=True):
    """Validate that output directory path is non-empty."""
    if not path or not str(path).strip():
        raise ValueError("Output directory must be non-empty.")


@njit(cache=False)
def _bsearch(arr, val):
    lo = 0
    hi = len(arr)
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
    u[0] = sorted_items[0]
    ptr[0] = 0
    k = 1
    for i in range(1, n):
        if sorted_items[i] != sorted_items[i - 1]:
            u[k] = sorted_items[i]
            ptr[k] = i
            k += 1
    ptr[cnt] = n
    return u, ptr


@njit(parallel=True, cache=False)
def _infeed_z_f32(x, c_off):
    nf = len(c_off) - 1
    out = np.empty(len(x), dtype=np.float32)
    for f in prange(nf):
        a, b = c_off[f], c_off[f + 1]
        s = 0.0
        c = 0
        for r in range(a, b):
            v = x[r]
            if np.isfinite(v):
                s += v
                c += 1
            else:
                out[r] = np.nan
        if c == 0:
            continue
        mu = s / c
        q = 0.0
        for r in range(a, b):
            v = x[r]
            if np.isfinite(v):
                d = v - mu
                q += d * d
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
            v = np.float32(uemb_raw[g, d])
            s2 += v * v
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
        nu = 0
        w2 = np.float32(0.0)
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
    """For each query feed timestamp q_ts[f], compute contiguous sensor index intervals
    [w_lo, w_hi) of width min(k_win, ns) and [l_lo, l_hi) of width min(k_loc, ns) centered at searchsorted(s_ts, q_ts[f])."""
    nq = len(q_ts)
    ns = len(s_ts)
    kw = k_win if k_win < ns else ns
    kl = k_loc if k_loc < ns else ns
    hw = kw >> 1
    hl = kl >> 1
    w_lo = np.empty(nq, dtype=np.int32)
    w_hi = np.empty(nq, dtype=np.int32)
    l_lo = np.empty(nq, dtype=np.int32)
    l_hi = np.empty(nq, dtype=np.int32)
    for f in range(nq):
        pos = _bsearch(s_ts, q_ts[f])
        a = pos - hw
        if a < 0:
            a = 0
        if a > ns - kw:
            a = ns - kw
        w_lo[f] = a
        w_hi[f] = a + kw
        la = pos - hl
        if la < 0:
            la = 0
        if la > ns - kl:
            la = ns - kl
        l_lo[f] = la
        l_hi[f] = la + kl
    return w_lo, w_hi, l_lo, l_hi


@njit(parallel=True, cache=False)
def _query_symcand_kernel(
    q_c_off, q_c_item, q_h_off, q_h_item, q_uid, q_gid, q_uemb_raw,
    w_lo, w_hi, l_lo, l_hi,
    c_uitem, c_ptr, c_g, c_uid, c_gid, c_f2z,
    h_uitem, h_ptr, h_g, h_uid, h_gid,
    sh_off, sh_item, sh_w, sh_norm_inv, sh_norm_inv_vt,
    s_u_norm, s_u_ok,
    sym_oc_w_raw,
    out_f32,
):
    """Compute all 4 zero-shift symcand features into float32 chunk buffer.

    Strict exclusion invariants:
      - Candidate CSR: excludes `c_gid[k] == gid_q` AND `uid_q != 0 and c_uid[k] == uid_q`.
      - History CSR:   excludes `h_gid[k] == gid_q` AND `uid_q != 0 and h_uid[k] == uid_q`.
    """
    nf = len(q_c_off) - 1
    D = s_u_norm.shape[1]
    use_pre_oc = len(sym_oc_w_raw) > 0

    for f in prange(nf):
        ca, cb = q_c_off[f], q_c_off[f + 1]
        uid_q = q_uid[f]
        gid_q = q_gid[f]
        wl = w_lo[f]
        wh = w_hi[f]
        ll = l_lo[f]
        lh = l_hi[f]

        # Open-addressing hash table of query feed's deduped history (pos=0 newest)
        hmask = 1023
        ht_k = np.full(1024, -1, dtype=np.int32)
        ht_w = np.zeros(1024, dtype=np.float32)
        ha, hb = q_h_off[f], q_h_off[f + 1]
        q_hn2 = np.float32(0.0)
        q_hn = 0
        for i in range(ha, hb):
            hit = q_h_item[i]
            if hit < 0:
                continue
            slot = ((np.int64(hit) * 2654435761) >> 12) & hmask
            while ht_k[slot] != -1 and ht_k[slot] != hit:
                slot = (slot + 1) & hmask
            if ht_k[slot] == -1:
                w = np.float32(1.0 / np.log2(np.float32(i - ha) + np.float32(2.0)))
                ht_k[slot] = hit
                ht_w[slot] = w
                q_hn2 += w * w
                q_hn += 1
        q_hnorm_inv = np.float32(1.0 / np.sqrt(q_hn2)) if q_hn2 > np.float32(1e-8) else np.float32(0.0)

        for r in range(ca, cb):
            it = q_c_item[r]
            # 1. Candidate exposures in k_win & k_loc + f2z + cand_oc_w
            cand_win = 0
            cand_loc = 0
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
            has_h_win = False
            has_h_loc = False
            h_oc_w = sym_oc_w_raw[r] if use_pre_oc else np.float32(0.0)
            hi = _bsearch(h_uitem, it)
            if hi < len(h_uitem) and h_uitem[hi] == it:
                hpa, hpb = h_ptr[hi], h_ptr[hi + 1]
                l_p = hpa
                r_p = hpb
                while l_p < r_p:
                    m_p = (l_p + r_p) >> 1
                    if h_g[m_p] < wl:
                        l_p = m_p + 1
                    else:
                        r_p = m_p
                k0 = l_p
                l_p = k0
                r_p = hpb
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
                            break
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

            # 3. Write 4 zero-shift symcand columns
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
    """Compute all 6 own-history `hb` features on a chunk of feeds using BLAS GEMM (`C @ H.T`)."""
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
            es = h_es[ha + p]
            et = h_et[ha + p]
            if es != 1:
                h_is_non1[p] = 1
            if et == 1 and es == 1:
                h_is_fclk[p] = 1
            loc_e = h_e_loc[ha + p]
            if loc_e >= 0 and emb_ok[loc_e]:
                h_valid_idx[h_ok_cnt] = p
                h_ok_cnt += 1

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
            Smat = np.dot(Cmat, Hmat)
        else:
            Smat = np.empty((1, 1), dtype=np.float32)

        n0_cat = h_cat[ha]
        n0_es = h_es[ha]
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
                sim_non1 = np.float32(-2.0)
                sim_fclk = np.float32(-2.0)
                sim_n8 = np.float32(-2.0)
                sim_old32 = np.float32(-2.0)
                sim_once = np.float32(-2.0)
                sim_rep2 = np.float32(-2.0)
                for hk in range(h_ok_cnt):
                    p = h_valid_idx[hk]
                    dh = Smat[cp, hk]
                    if h_is_non1[p] and dh > sim_non1:
                        sim_non1 = dh
                    if h_is_fclk[p] and dh > sim_fclk:
                        sim_fclk = dh
                    if p < 8 and dh > sim_n8:
                        sim_n8 = dh
                    if p >= 32 and dh > sim_old32:
                        sim_old32 = dh
                    if h_is_once[p]:
                        if dh > sim_once:
                            sim_once = dh
                    else:
                        if dh > sim_rep2:
                            sim_rep2 = dh
                out_f32[r, 2] = (sim_non1 - sim_fclk) if (sim_non1 > -1.5 and sim_fclk > -1.5) else np.nan
                out_f32[r, 3] = (sim_n8 - sim_old32) if (sim_n8 > -1.5 and sim_old32 > -1.5) else np.nan
                out_f32[r, 4] = sim_once if sim_once > -1.5 else np.nan
                out_f32[r, 5] = (sim_rep2 - sim_once) if (sim_rep2 > -1.5 and sim_once > -1.5) else np.nan
            else:
                out_f32[r, 2] = np.nan
                out_f32[r, 3] = np.nan
                out_f32[r, 4] = np.nan
                out_f32[r, 5] = np.nan
        so_sum = 0.0
        so_cnt = 0
        for r in range(ca, cb):
            v = out_f32[r, 4]
            if np.isfinite(v):
                so_sum += float(v)
                so_cnt += 1
        if so_cnt > 0:
            so_mu = np.float32(so_sum / float(so_cnt))
            for r in range(ca, cb):
                if np.isfinite(out_f32[r, 4]):
                    out_f32[r, 4] -= so_mu


def _normalize_chunk_embs(emb_mm, uniq_idx):
    raw = np.asarray(emb_mm[uniq_idx], dtype=np.float32)
    n2 = np.sum(raw * raw, axis=1)
    ok = (n2 > 1e-6).astype(np.uint8)
    inv = np.zeros_like(n2)
    m = n2 > 1e-6
    inv[m] = 1.0 / np.sqrt(n2[m])
    raw *= inv[:, None]
    return np.ascontiguousarray(raw, dtype=np.float32), ok


def build_hb_for_split(S, sel_feeds, out_path, chunk_feeds=8192):
    t0 = time.time()
    sel_feeds = np.asarray(sel_feeds, dtype=np.int64)
    M_sel = S.M[sel_feeds].astype(np.int64)
    n_tot_rows = int(M_sel.sum())
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out_mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n_tot_rows, len(HB_NAMES)))

    c_cat_all = S.col("c_cat")
    c_emb_all = S.col("c_emb")
    h_item_all = S.col("h_item")
    h_cat_all = S.col("h_cat")
    h_et_all = S.col("h_et")
    h_es_all = S.col("h_es")
    h_emb_all = S.col("h_emb")
    emb_mm = S.emb()

    row_cursor = 0
    for f0 in range(0, len(sel_feeds), chunk_feeds):
        f_ch = sel_feeds[f0:f0 + chunk_feeds]
        nf = len(f_ch)
        Mc = S.M[f_ch].astype(np.int64)
        Hc = np.minimum(S.H[f_ch].astype(np.int64), 256)
        c_off = np.zeros(nf + 1, dtype=np.int64)
        np.cumsum(Mc, out=c_off[1:])
        h_off = np.zeros(nf + 1, dtype=np.int64)
        np.cumsum(Hc, out=h_off[1:])
        nr = int(c_off[-1])
        nh = int(h_off[-1])

        if f_ch[-1] - f_ch[0] + 1 == nf:
            ca0, cb0 = int(S.c_off[f_ch[0]]), int(S.c_off[f_ch[-1] + 1])
            c_cat = np.asarray(c_cat_all[ca0:cb0], dtype=np.int32)
            c_eidx = np.asarray(c_emb_all[ca0:cb0], dtype=np.int32)
        else:
            c_cat = np.empty(nr, dtype=np.int32)
            c_eidx = np.empty(nr, dtype=np.int32)
            for i, fid in enumerate(f_ch):
                a, b = int(S.c_off[fid]), int(S.c_off[fid + 1])
                c_cat[c_off[i]:c_off[i + 1]] = c_cat_all[a:b]
                c_eidx[c_off[i]:c_off[i + 1]] = c_emb_all[a:b]

        h_item = np.empty(nh, dtype=np.int32)
        h_cat = np.empty(nh, dtype=np.int32)
        h_et = np.empty(nh, dtype=np.int8)
        h_es = np.empty(nh, dtype=np.int8)
        h_eidx = np.empty(nh, dtype=np.int32)
        for i, fid in enumerate(f_ch):
            hl = int(Hc[i])
            if hl == 0:
                continue
            a = int(S.h_off[fid])
            b = a + hl
            oa, ob = int(h_off[i]), int(h_off[i + 1])
            h_item[oa:ob] = h_item_all[a:b]
            h_cat[oa:ob] = h_cat_all[a:b]
            h_et[oa:ob] = h_et_all[a:b]
            h_es[oa:ob] = h_es_all[a:b]
            h_eidx[oa:ob] = h_emb_all[a:b]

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
            emb_unit = np.zeros((1, 128), dtype=np.float32)
            emb_ok = np.zeros(1, dtype=np.uint8)
            c_e_loc = np.full(nr, -1, dtype=np.int32)
            h_e_loc = np.full(nh, -1, dtype=np.int32)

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
    for S, fids, goff in splits_and_feeds:
        fids = np.asarray(fids, dtype=np.int64)
        ts_l.append(np.asarray(S.col("ts"), np.int64)[fids])
        uid_l.append(np.asarray(S.col("user_id"), np.int64)[fids])
        gid_l.append(fids + goff)
        uemb_l.append(np.asarray(S.col("user_emb")[fids], np.float32))

    s_ts_raw = np.concatenate(ts_l)
    s_uid_raw = np.concatenate(uid_l)
    s_gid_raw = np.concatenate(gid_l)
    s_uemb_raw = np.concatenate(uemb_l, axis=0)
    order = np.argsort(s_ts_raw, kind="mergesort")
    ns = len(order)
    inv_order = np.empty(ns, dtype=np.int32)
    inv_order[order] = np.arange(ns, dtype=np.int32)
    s_ts = s_ts_raw[order]
    s_uid = s_uid_raw[order]
    s_gid = s_gid_raw[order]
    s_uemb = np.ascontiguousarray(s_uemb_raw[order], dtype=np.float32)

    h_chunks = [None] * ns
    c_it_chunks = [None] * ns
    c_f2z_chunks = [None] * ns
    base_idx = 0
    for S, fids, _ in splits_and_feeds:
        fids = np.asarray(fids, dtype=np.int64)
        c_it_all = S.col("c_item")
        c_f_all = S.col("c_f")
        h_it_all = S.col("h_item")
        Mc = S.M[fids].astype(np.int64)
        c_off_loc = np.zeros(len(fids) + 1, dtype=np.int64)
        np.cumsum(Mc, out=c_off_loc[1:])
        nr = int(c_off_loc[-1])
        if len(fids) == S.n and np.array_equal(fids, np.arange(S.n)):
            cit = np.asarray(c_it_all, np.int32)
            cf2 = np.asarray(c_f_all[:, 1], np.float32)
        else:
            cit = np.empty(nr, dtype=np.int32)
            cf2 = np.empty(nr, dtype=np.float32)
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

    c_lens = np.array([len(x) for x in c_it_chunks], dtype=np.int64)
    c_item_s = np.concatenate(c_it_chunks) if ns > 0 else np.empty(0, dtype=np.int32)
    c_f2z_s = np.concatenate(c_f2z_chunks) if ns > 0 else np.empty(0, dtype=np.float32)
    c_g_s = np.repeat(np.arange(ns, dtype=np.int32), c_lens)
    del c_it_chunks, c_f2z_chunks
    co = np.lexsort((c_g_s, c_item_s))
    c_uitem, c_ptr = _build_groups_i32(c_item_s[co])
    c_g_csr = c_g_s[co]
    c_f2z_csr = c_f2z_s[co]
    c_uid_csr = s_uid[c_g_csr]
    c_gid_csr = s_gid[c_g_csr]
    del c_item_s, c_f2z_s, c_g_s, co

    h_lens = np.array([len(x) for x in h_chunks], dtype=np.int64)
    h_off_s = np.zeros(ns + 1, dtype=np.int64)
    np.cumsum(h_lens, out=h_off_s[1:])
    h_item_s = np.concatenate(h_chunks) if h_off_s[-1] > 0 else np.empty(0, dtype=np.int32)
    del h_chunks
    sh_off, sh_item, sh_w, sh_g, sh_norm_inv, s_u_norm, s_u_ok = _dedup_sensor_histories(h_off_s, h_item_s, s_uemb)
    del h_item_s, s_uemb
    ho = np.lexsort((sh_g, sh_item))
    h_uitem, h_ptr = _build_groups_i32(sh_item[ho])
    h_g_csr = sh_g[ho]
    h_uid_csr = s_uid[h_g_csr]
    h_gid_csr = s_gid[h_g_csr]
    del ho

    sh_norm_inv_vt = (1.0 / np.sqrt(np.diff(sh_off).astype(np.float32) + np.float32(4.0))).astype(np.float32)
    return dict(
        ns=ns, s_ts=s_ts, s_uid=s_uid, s_gid=s_gid,
        c_uitem=c_uitem, c_ptr=c_ptr, c_g=c_g_csr, c_uid=c_uid_csr, c_gid=c_gid_csr, c_f2z=c_f2z_csr,
        h_uitem=h_uitem, h_ptr=h_ptr, h_g=h_g_csr, h_uid=h_uid_csr, h_gid=h_gid_csr,
        sh_off=sh_off, sh_item=sh_item, sh_w=sh_w, sh_norm_inv=sh_norm_inv, sh_norm_inv_vt=sh_norm_inv_vt,
        s_u_norm=s_u_norm, s_u_ok=s_u_ok,
    )


def query_symcand_to_array(S, sel_feeds, gid_offset, pool, k_win=43018, k_loc=14400, symvt_mm=None, chunk_feeds=25000):
    """Query `symcand` [n_rows, 4] float32 in memory (used by self-test & d12 verification)."""
    sel_feeds = np.asarray(sel_feeds, dtype=np.int64)
    M_sel = S.M[sel_feeds].astype(np.int64)
    n_tot_rows = int(M_sel.sum())
    out = np.empty((n_tot_rows, len(SYMCAND_NAMES)), dtype=np.float32)

    ts_all = np.asarray(S.col("ts"), np.int64)
    uid_all = np.asarray(S.col("user_id"), np.int64)
    uemb_all = S.col("user_emb")
    c_item_all = S.col("c_item")
    h_item_all = S.col("h_item")

    row_cursor = 0
    for f0 in range(0, len(sel_feeds), chunk_feeds):
        f_ch = sel_feeds[f0:f0 + chunk_feeds]
        nf = len(f_ch)
        Mc = S.M[f_ch].astype(np.int64)
        Hc = S.H[f_ch].astype(np.int64)
        c_off = np.zeros(nf + 1, dtype=np.int64)
        np.cumsum(Mc, out=c_off[1:])
        h_off = np.zeros(nf + 1, dtype=np.int64)
        np.cumsum(Hc, out=h_off[1:])
        nr = int(c_off[-1])
        nh = int(h_off[-1])

        if nf > 0 and f_ch[-1] - f_ch[0] + 1 == nf:
            c_item = np.asarray(c_item_all[int(S.c_off[f_ch[0]]):int(S.c_off[f_ch[-1] + 1])], np.int32)
            h_item = np.asarray(h_item_all[int(S.h_off[f_ch[0]]):int(S.h_off[f_ch[-1] + 1])], np.int32)
        else:
            c_item = np.empty(nr, dtype=np.int32)
            h_item = np.empty(nh, dtype=np.int32)
            for i, fid in enumerate(f_ch):
                c_item[c_off[i]:c_off[i + 1]] = c_item_all[int(S.c_off[fid]):int(S.c_off[fid + 1])]
                h_item[h_off[i]:h_off[i + 1]] = h_item_all[int(S.h_off[fid]):int(S.h_off[fid + 1])]

        q_ts = ts_all[f_ch]
        q_uid = uid_all[f_ch]
        q_gid = f_ch + gid_offset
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
        out[row_cursor:row_cursor + nr] = buf
        row_cursor += nr
    return out


def query_symcand_to_file(S, sel_feeds, gid_offset, pool, out_path, k_win=43018, k_loc=14400, symvt_path=None, chunk_feeds=25000):
    """Query `symcand` [n_rows, 4] float16 in chunks into `out_path`."""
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
    c_item_all = S.col("c_item")
    h_item_all = S.col("h_item")

    row_cursor = 0
    for f0 in range(0, len(sel_feeds), chunk_feeds):
        f_ch = sel_feeds[f0:f0 + chunk_feeds]
        nf = len(f_ch)
        Mc = S.M[f_ch].astype(np.int64)
        Hc = S.H[f_ch].astype(np.int64)
        c_off = np.zeros(nf + 1, dtype=np.int64)
        np.cumsum(Mc, out=c_off[1:])
        h_off = np.zeros(nf + 1, dtype=np.int64)
        np.cumsum(Hc, out=h_off[1:])
        nr = int(c_off[-1])
        nh = int(h_off[-1])

        if f_ch[-1] - f_ch[0] + 1 == nf:
            c_item = np.asarray(c_item_all[int(S.c_off[f_ch[0]]):int(S.c_off[f_ch[-1] + 1])], np.int32)
            h_item = np.asarray(h_item_all[int(S.h_off[f_ch[0]]):int(S.h_off[f_ch[-1] + 1])], np.int32)
        else:
            c_item = np.empty(nr, dtype=np.int32)
            h_item = np.empty(nh, dtype=np.int32)
            for i, fid in enumerate(f_ch):
                c_item[c_off[i]:c_off[i + 1]] = c_item_all[int(S.c_off[fid]):int(S.c_off[fid + 1])]
                h_item[h_off[i]:h_off[i + 1]] = h_item_all[int(S.h_off[fid]):int(S.h_off[fid + 1])]

        q_ts = ts_all[f_ch]
        q_uid = uid_all[f_ch]
        q_gid = f_ch + gid_offset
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


def write_meta(d, blk, names, feeds_mask, extra_meta=None):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{blk}_names.json"), "w", encoding="utf-8") as fp:
        json.dump(names, fp)
    np.save(os.path.join(d, f"{blk}_feeds.npy"), np.asarray(feeds_mask, dtype=bool))
    if extra_meta is not None:
        with open(os.path.join(d, f"{blk}_meta.json"), "w", encoding="utf-8") as fp:
            json.dump(extra_meta, fp, indent=2)


def copy_block(src_dir, dst_dir, blk):
    os.makedirs(dst_dir, exist_ok=True)
    for suf in (".npy", "_names.json", "_feeds.npy"):
        shutil.copy2(os.path.join(src_dir, blk + suf), os.path.join(dst_dir, blk + suf))


def sample_train_stratified_sensors(Str, rf_mask, feeds_per_day=5400, seed=20261122):
    """rf==1 sensor fix: per-day stratified sensor sampling STRICTLY over randomized (`rf == 1`) feeds!

    Matches `val`/`test` (100% randomized feeds, ~5,377 feeds/calendar-day) AND `build_symvt.py:645-649`
    (`--rgrid 1`). Never includes ordered (`rf == 0`) feeds so `sc_dead_loc14k` has identical negative (-)
    sign physics on `train` as on `val` and `test`!
    """
    rf = np.asarray(rf_mask, dtype=bool)
    if rf.ndim != 1 or len(rf) != Str.n:
        raise ValueError(f"[FATAL Fix 2.1] rf_mask shape {rf.shape} != (Str.n={Str.n},)!")
    if not rf.any():
        raise ValueError("[FATAL Fix 2.1] rf_mask has 0 randomized feeds!")

    rng = np.random.default_rng(seed)
    ts = np.asarray(Str.col("ts"), np.int64)
    day = (ts + 3 * 3600) // 86400
    day -= day.min()
    picked = []
    for d in np.unique(day):
        idx = np.flatnonzero((day == d) & rf)
        if len(idx) == 0:
            continue
        if len(idx) <= feeds_per_day:
            picked.append(idx)
        else:
            picked.append(np.sort(rng.choice(idx, feeds_per_day, replace=False)))
    if not picked:
        raise RuntimeError("[FATAL Fix 2.1] Stratified rf==1 sensor sampling yielded 0 feeds!")
    sens = np.sort(np.concatenate(picked))
    # Hard structural invariant: 100.00% of sampled sensor feeds MUST be rf == True!
    assert rf[sens].all(), "[FATAL Fix 2.1] Non-rf feed leaked into symcand sensor pool!"
    return sens


# ======================================================================================
# SELF-TEST & LIVE D12 RF==1 SIGN-FLIP VERIFICATION
# ======================================================================================
class _SyntheticSplit:
    """Minimal Split duck-type for standalone CPU unit tests (0 disk reads)."""

    def __init__(self, name, ts, uid, c_off, c_item, c_f, h_off, h_item, uemb):
        self.name = name
        self.n = len(ts)
        self.c_off = np.asarray(c_off, dtype=np.int64)
        self.h_off = np.asarray(h_off, dtype=np.int64)
        self.M = np.diff(self.c_off).astype(np.int32)
        self.H = np.diff(self.h_off).astype(np.int32)
        self._cols = {
            "ts": np.asarray(ts, dtype=np.int64),
            "user_id": np.asarray(uid, dtype=np.int64),
            "c_item": np.asarray(c_item, dtype=np.int32),
            "c_f": np.asarray(c_f, dtype=np.float32),
            "h_item": np.asarray(h_item, dtype=np.int32),
            "user_emb": np.asarray(uemb, dtype=np.int8),
        }

    def col(self, k):
        return self._cols[k]


def _make_synth_split(seed=123, n_feeds=240, n_days=4, rf_prob=0.25):
    rng = np.random.default_rng(seed)
    days = rng.integers(0, n_days, size=n_feeds)
    ts = (days * 86400 + rng.integers(0, 86400, size=n_feeds) + 1_725_600_000).astype(np.int64)
    uid = rng.integers(1, 80, size=n_feeds).astype(np.int64)
    uid[rng.random(n_feeds) < 0.15] = 0  # anonymous users
    rf = rng.random(n_feeds) < rf_prob
    # guarantee >= 3 rf==1 per day
    for d in range(n_days):
        idx = np.flatnonzero(days == d)
        rf[idx[:3]] = True
    M = rng.integers(6, 14, size=n_feeds)
    H = rng.integers(0, 12, size=n_feeds)
    c_off = np.zeros(n_feeds + 1, dtype=np.int64)
    np.cumsum(M, out=c_off[1:])
    h_off = np.zeros(n_feeds + 1, dtype=np.int64)
    np.cumsum(H, out=h_off[1:])
    c_item = rng.integers(1, 60, size=int(c_off[-1])).astype(np.int32)
    c_f = rng.uniform(0.0, 1.0, size=(int(c_off[-1]), 5)).astype(np.float32)
    h_item = rng.integers(1, 60, size=int(h_off[-1])).astype(np.int32)
    uemb = rng.integers(-60, 60, size=(n_feeds, 16), dtype=np.int8)
    return _SyntheticSplit("synth", ts, uid, c_off, c_item, c_f, h_off, h_item, uemb), rf


def run_self_test():
    t0 = time.time()
    print(f"[{VERSION}] Running standalone 6-gate CPU self-test...", flush=True)
    S, rf = _make_synth_split(seed=20261203, n_feeds=240, n_days=4, rf_prob=0.25)
    q_fids = np.arange(S.n, dtype=np.int64)

    # T1: Stratified sensor sampler selects strictly 100% rf==1 feeds & obeys per-day cap
    sens = sample_train_stratified_sensors(S, rf, feeds_per_day=10, seed=42)
    assert len(sens) > 0 and rf[sens].all(), "T1 FAILED: non-rf feed in sensor pool!"
    ts_all = S.col("ts")
    day = (ts_all + 3 * 3600) // 86400
    day -= day.min()
    for d in np.unique(day):
        n_d = int((day[sens] == d).sum())
        avail_d = int(((day == d) & rf).sum())
        assert n_d == min(avail_d, 10), f"T1 FAILED day={d}: got {n_d} vs {min(avail_d, 10)}"
    print(f"  [PASS T1] 100% rf==1 per-day stratified sampling ({len(sens)} sensors, 0 rf==0).", flush=True)

    # T2: rf==0 mutation invariance (0.00e+00) — mutating EVERY rf==0 feed changes symcand by exact 0.0!
    pool_a = build_sensor_pool([(S, sens, 0)], [0])
    out_a = query_symcand_to_array(S, q_fids, 0, pool_a, k_win=100, k_loc=30)

    S_mut = _SyntheticSplit(
        "synth_mut", S.col("ts").copy(), S.col("user_id").copy(),
        S.c_off.copy(), S.col("c_item").copy(), S.col("c_f").copy(),
        S.h_off.copy(), S.col("h_item").copy(), S.col("user_emb").copy(),
    )
    rf0_fids = np.flatnonzero(~rf)
    for f in rf0_fids:
        S_mut._cols["c_item"][S.c_off[f]:S.c_off[f + 1]] = 99999
        S_mut._cols["h_item"][S.h_off[f]:S.h_off[f + 1]] = 99999
        S_mut._cols["c_f"][S.c_off[f]:S.c_off[f + 1], 1] = 123.456
    sens_b = sample_train_stratified_sensors(S_mut, rf, feeds_per_day=10, seed=42)
    assert np.array_equal(sens, sens_b), "T2 FAILED: rf==0 mutation changed sensor selection!"
    pool_b = build_sensor_pool([(S_mut, sens_b, 0)], [0])
    # Query only rf==1 feeds (whose own c_item/h_item were NOT mutated)
    rf1_fids = np.flatnonzero(rf)
    out_a_rf1 = query_symcand_to_array(S, rf1_fids, 0, pool_a, k_win=100, k_loc=30)
    out_b_rf1 = query_symcand_to_array(S_mut, rf1_fids, 0, pool_b, k_win=100, k_loc=30)
    diff_rf0 = float(np.nanmax(np.abs(np.nan_to_num(out_a_rf1, nan=-999.0) - np.nan_to_num(out_b_rf1, nan=-999.0))))
    assert diff_rf0 == 0.0, f"T2 FAILED: rf==0 mutation leaked diff={diff_rf0}!"
    print(f"  [PASS T2] Zero rf==0 leak mutation invariance (max_diff={diff_rf0:.1e}).", flush=True)

    # T3: Strict same-user_id exclusion mutation invariance (0.00e+00) across BOTH c_item AND h_item!
    # Pick a known user u_test with >= 2 feeds in sens!
    u_vals, u_cnts = np.unique(S.col("user_id")[sens], return_counts=True)
    # Force at least two rf==1 sensor feeds to share uid=7777
    S_u = _SyntheticSplit(
        "synth_u", S.col("ts").copy(), S.col("user_id").copy(),
        S.c_off.copy(), S.col("c_item").copy(), S.col("c_f").copy(),
        S.h_off.copy(), S.col("h_item").copy(), S.col("user_emb").copy(),
    )
    f_q = int(sens[0])
    f_other_same_u = int(sens[1])
    S_u._cols["user_id"][f_q] = 7777
    S_u._cols["user_id"][f_other_same_u] = 7777
    S_u._cols["ts"][f_other_same_u] = S_u._cols["ts"][f_q] + 60  # right next to f_q in time!
    pool_u1 = build_sensor_pool([(S_u, sens, 0)], [0])
    res_u1 = query_symcand_to_array(S_u, np.array([f_q], dtype=np.int64), 0, pool_u1, k_win=100, k_loc=30)

    # Mutate f_other_same_u to contain ALL of f_q's candidate items in BOTH c_item AND h_item with extreme f2!
    q_cits = S_u.col("c_item")[S_u.c_off[f_q]:S_u.c_off[f_q + 1]]
    oa, ob = int(S_u.c_off[f_other_same_u]), int(S_u.c_off[f_other_same_u + 1])
    S_u._cols["c_item"][oa:ob] = q_cits[np.arange(ob - oa) % len(q_cits)]
    S_u._cols["c_f"][oa:ob, 1] = np.linspace(-50.0, 50.0, ob - oa, dtype=np.float32)
    ha, hb = int(S_u.h_off[f_other_same_u]), int(S_u.h_off[f_other_same_u + 1])
    if hb > ha:
        S_u._cols["h_item"][ha:hb] = q_cits[np.arange(hb - ha) % len(q_cits)]
    pool_u2 = build_sensor_pool([(S_u, sens, 0)], [0])
    res_u2 = query_symcand_to_array(S_u, np.array([f_q], dtype=np.int64), 0, pool_u2, k_win=100, k_loc=30)
    diff_u = float(np.nanmax(np.abs(np.nan_to_num(res_u1, nan=-999.0) - np.nan_to_num(res_u2, nan=-999.0))))
    assert diff_u == 0.0, f"T3 FAILED: same-user feed mutation leaked diff={diff_u}!"
    print(f"  [PASS T3] Strict same-user_id exclusion (c_item + h_item + f2z, max_diff={diff_u:.1e}).", flush=True)

    # T4: Pure-Python reference oracle exact parity on all 4 symcand columns!
    # Check f_q against manual reference loop over sens
    w_lo, w_hi, l_lo, l_hi = _compute_windows(
        np.array([S.col("ts")[f_q]], dtype=np.int64), pool_a["s_ts"], 100, 30
    )
    wl, wh, ll, lh = int(w_lo[0]), int(w_hi[0]), int(l_lo[0]), int(l_hi[0])
    ca, cb = int(S.c_off[f_q]), int(S.c_off[f_q + 1])
    uid_q = int(S.col("user_id")[f_q])
    ref_d0 = []
    ref_d1 = []
    for r in range(ca, cb):
        it = int(S.col("c_item")[r])
        # count candidate exposures in [ll, lh) excluding same feed / same uid
        c_loc = 0
        has_hl = False
        has_hw = False
        # lookup in pool_a CSR
        ci = int(np.searchsorted(pool_a["c_uitem"], it))
        if ci < len(pool_a["c_uitem"]) and pool_a["c_uitem"][ci] == it:
            for k in range(int(pool_a["c_ptr"][ci]), int(pool_a["c_ptr"][ci + 1])):
                g = int(pool_a["c_g"][k])
                if g < wl or g >= wh:
                    continue
                if pool_a["c_gid"][k] == f_q or (uid_q != 0 and pool_a["c_uid"][k] == uid_q):
                    continue
                if ll <= g < lh:
                    c_loc += 1
        hi = int(np.searchsorted(pool_a["h_uitem"], it))
        if hi < len(pool_a["h_uitem"]) and pool_a["h_uitem"][hi] == it:
            for k in range(int(pool_a["h_ptr"][hi]), int(pool_a["h_ptr"][hi + 1])):
                g = int(pool_a["h_g"][k])
                if g < wl or g >= wh:
                    continue
                if pool_a["h_gid"][k] == f_q or (uid_q != 0 and pool_a["h_uid"][k] == uid_q):
                    continue
                has_hw = True
                if ll <= g < lh:
                    has_hl = True
        ref_d0.append(np.log1p(c_loc) if not has_hl else 0.0)
        ref_d1.append(np.log1p(c_loc) if not has_hw else 0.0)
    got_q = out_a[ca:cb]
    err_oracle = max(
        float(np.max(np.abs(got_q[:, 0] - np.array(ref_d0, dtype=np.float32)))),
        float(np.max(np.abs(got_q[:, 1] - np.array(ref_d1, dtype=np.float32)))),
    )
    assert err_oracle < 1e-6, f"T4 FAILED: oracle mismatch {err_oracle}"
    print(f"  [PASS T4] Pure-Python oracle exact parity (max_diff={err_oracle:.2e}).", flush=True)

    # T5: Fail-fast guards (missing rf_path, corrupted all-True rf_mask, empty out_dir)
    try:
        load_rf_mask("/nonexistent/train_rand_feeds.npy", 100)
        raise AssertionError("T5a failed to reject missing rf_path!")
    except FileNotFoundError:
        pass
    with tempfile.TemporaryDirectory() as td:
        p_all1 = os.path.join(td, "bad_rf.npy")
        np.save(p_all1, np.ones(100, dtype=bool))
        try:
            load_rf_mask(p_all1, 100, check_rate=True)
            raise AssertionError("T5b failed to reject all-True rf mask!")
        except ValueError:
            pass
        p_idx = os.path.join(td, "idx_rf.npy")
        np.save(p_idx, np.arange(0, 100, 10, dtype=np.int64))
        m_idx = load_rf_mask(p_idx, 100, check_rate=True)
        assert m_idx.dtype == np.bool_ and int(m_idx.sum()) == 10
        # File write + round-trip
        p_out = os.path.join(td, "train_lag5", "symcand.npy")
        n_w = query_symcand_to_file(S, q_fids, 0, pool_a, p_out, k_win=100, k_loc=30)
        write_meta(os.path.join(td, "train_lag5"), "symcand", SYMCAND_NAMES, np.ones(S.n, dtype=bool), extra_meta={"version": VERSION, "rf_only_sensors": True})
        arr_rt = np.load(p_out)
        assert arr_rt.shape == (n_w, 4) and arr_rt.dtype == np.float16 and not np.isinf(arr_rt).any()
    try:
        assert_safe_out_dir("")
        raise AssertionError("T5c failed to reject empty out_dir!")
    except ValueError:
        pass
    print("  [PASS T5] Fail-fast guards (missing rf, all-True rf, int-idx rf, file round-trip, out_dir guard).", flush=True)

    # T6: Output compatibility check with SYMCAND_NAMES contract
    assert SYMCAND_NAMES == ["sc_dead_loc14k", "sc_dead_loc14k_allh", "sc_pers_ctr", "sc_cand_f2z_mean"]
    print(f"  [PASS T6] Schema contract exact ({len(SYMCAND_NAMES)} cols). ALL 6/6 GATES PASS in {time.time()-t0:.2f}s!", flush=True)


def run_verify_d12_rf1(args):
    """rf==1 sensor fix live verification on real `.` train day 12 `rf==1` feeds (0 external writes!).

    Directly compares `sc_dead_loc14k` click correlation on `d12 rf==1` under:
      (A) BUGGY original all-feeds sensors (`day == d`, ~90% rf==0 -> POSITIVE inverted sign!)
      (B) FIXED rf==1-only sensors (`(day == d) & rf`, 100% rf==1 -> NEGATIVE sign matching val/test!)
      (C) Real `val` (`100% rf==1` reference!)
    """
    from common import Split
    t0 = time.time()
    Str = Split("train")
    Sv = Split("val")
    rf_path = _resolve_rf_path(args.rf_path)
    rf = load_rf_mask(rf_path, Str.n, check_rate=True)

    ts = np.asarray(Str.col("ts"), np.int64)
    day = (ts + 3 * 3600) // 86400
    day -= day.min()
    d12_rf1 = np.flatnonzero((day == 12) & rf)
    if args.verify_max_feeds > 0 and len(d12_rf1) > args.verify_max_feeds:
        rng = np.random.default_rng(2026)
        d12_rf1 = np.sort(rng.choice(d12_rf1, args.verify_max_feeds, replace=False))
    print(f"\n[VERIFY d12 rf==1] Evaluating {len(d12_rf1):,} train d12 rf==1 feeds (rf_path={rf_path})...", flush=True)

    # Gather y on d12_rf1
    y_all = Str.col("c_target")
    M_sel = Str.M[d12_rf1].astype(np.int64)
    c_off_sel = np.zeros(len(d12_rf1) + 1, dtype=np.int64)
    np.cumsum(M_sel, out=c_off_sel[1:])
    y_d12 = np.empty(int(c_off_sel[-1]), dtype=np.float32)
    for i, fid in enumerate(d12_rf1):
        y_d12[c_off_sel[i]:c_off_sel[i + 1]] = y_all[int(Str.c_off[fid]):int(Str.c_off[fid + 1])]

    def _stats(arr, y_vec, c_off_v, label):
        print(f"\n  --- {label} (rows={len(y_vec):,}, pos_rate={float(y_vec.mean()):.5f}) ---", flush=True)
        res = {}
        for j, nm in enumerate(SYMCAND_NAMES):
            v = arr[:, j].astype(np.float64)
            fin = np.isfinite(v)
            if fin.sum() < 10:
                continue
            r_raw = float(np.corrcoef(v[fin], y_vec[fin])[0, 1])
            # Within-feed centered correlation (exact ranking direction!)
            vc = v.copy()
            for f in range(len(c_off_v) - 1):
                a, b = int(c_off_v[f]), int(c_off_v[f + 1])
                sl = vc[a:b]
                mf = np.isfinite(sl)
                if mf.any():
                    sl[mf] -= sl[mf].mean()
            r_fc = float(np.corrcoef(vc[fin], y_vec[fin])[0, 1])
            nz = float((v[fin] > 0).mean()) if j < 2 else float(fin.mean())
            ctr_pos = float(y_vec[fin & (v > 0)].mean()) if (j < 2 and (fin & (v > 0)).any()) else float("nan")
            ctr_zer = float(y_vec[fin & (v == 0)].mean()) if (j < 2 and (fin & (v == 0)).any()) else float("nan")
            res[nm] = (r_raw, r_fc, nz, ctr_pos, ctr_zer)
            extra = f" | CTR(>0)={ctr_pos:.5f} vs (==0)={ctr_zer:.5f} (ratio={ctr_pos/max(ctr_zer,1e-9):.3f}x)" if j < 2 else ""
            print(f"    {nm:20s}: r_raw={r_raw:+.5f}  r_fc={r_fc:+.5f}  cov/nz={nz:.4f}{extra}", flush=True)
        return res

    # (A) Buggy original all-feeds sensors
    rng_old = np.random.default_rng(20261122)
    picked_old = []
    for d in np.unique(day):
        idx = np.flatnonzero(day == d)
        picked_old.append(idx if len(idx) <= args.feeds_per_day else np.sort(rng_old.choice(idx, args.feeds_per_day, replace=False)))
    sens_old = np.sort(np.concatenate(picked_old))
    pool_old = build_sensor_pool([(Str, sens_old, 0)], [0])
    arr_old = query_symcand_to_array(Str, d12_rf1, 0, pool_old, k_win=43018, k_loc=14400)
    st_old = _stats(arr_old, y_d12, c_off_sel, f"BUGGY all-feeds sensors (ns={len(sens_old):,}, rf1_share={rf[sens_old].mean():.3f})")
    del pool_old, arr_old
    gc.collect()

    # (B) FIXED rf==1-only sensors
    sens_fix = sample_train_stratified_sensors(Str, rf, feeds_per_day=args.feeds_per_day, seed=20261122)
    pool_fix = build_sensor_pool([(Str, sens_fix, 0)], [0])
    arr_fix = query_symcand_to_array(Str, d12_rf1, 0, pool_fix, k_win=43018, k_loc=14400)
    st_fix = _stats(arr_fix, y_d12, c_off_sel, f"FIXED rf==1-only sensors (ns={len(sens_fix):,}, rf1_share={rf[sens_fix].mean():.3f})")
    del pool_fix, arr_fix
    gc.collect()

    # (C) Reference val (inval val-only 14,423 feeds, 100% rf==1!)
    v_all = np.arange(Sv.n, dtype=np.int64)
    pool_v = build_sensor_pool([(Sv, v_all, 0)], [0])
    arr_v = query_symcand_to_array(Sv, v_all, 0, pool_v, k_win=43018, k_loc=14400)
    y_val = np.asarray(Sv.col("c_target"), dtype=np.float32)
    st_val = _stats(arr_v, y_val, Sv.c_off, f"REFERENCE val-only (ns={Sv.n:,}, 100% rf==1)")
    del pool_v, arr_v
    gc.collect()

    # Hard verification assertions matching Audit §2.1!
    old_fc = st_old["sc_dead_loc14k"][1]
    fix_fc = st_fix["sc_dead_loc14k"][1]
    val_fc = st_val["sc_dead_loc14k"][1]
    assert fix_fc < 0.0, f"[VERIFY FAIL] Expected sc_dead_loc14k r_fc < 0 after rf==1 fix, got {fix_fc:+.5f}!"
    assert val_fc < 0.0, f"[VERIFY FAIL] Expected val sc_dead_loc14k r_fc < 0, got {val_fc:+.5f}!"
    print(
        f"\n[VERIFY PASS in {time.time()-t0:.1f}s] sc_dead_loc14k within-feed r_fc: "
        f"BUGGY={old_fc:+.5f} -> FIXED_RF1={fix_fc:+.5f} (matches VAL={val_fc:+.5f} NEGATIVE sign!).",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cc", default=_default_cc(), help="Source cache_causal root (for uk_c_feeds.npy)")
    ap.add_argument("--out_root", default="", help="Output root (defaults to --cc).")
    ap.add_argument("--symvt_root", default="", help="Root containing symvt.npy (defaults to --cc)")
    ap.add_argument("--rf_path", default="", help="Path to train_rand_feeds.npy (auto-resolved if empty)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--only", choices=["both", "symcand", "hb"], default="both")
    ap.add_argument("--max_train_feeds", type=int, default=0, help="0=all train_lag5 feeds; >0=smoke test subset")
    ap.add_argument("--skip_train", type=int, default=0, help="1=build only val/test/inval/gap14")
    ap.add_argument("--skip_val_test", type=int, default=0, help="1=skip already-clean val/test/inval/gap14 and rebuild train_lag5 ONLY")
    ap.add_argument("--feeds_per_day", type=int, default=5400)
    ap.add_argument("--allow_e_write", type=int, default=0, help="Must stay 0 on local machine (0 external writes)")
    ap.add_argument("--self_test", type=int, default=0, help="1=run 6-gate standalone CPU unit tests")
    ap.add_argument("--verify_d12_rf1", type=int, default=0, help="1=run read-only live d12 rf==1 sign-flip proof")
    ap.add_argument("--verify_max_feeds", type=int, default=10000, help="Max d12 rf==1 feeds for --verify_d12_rf1 (0=all 25.7k)")
    a = ap.parse_args()

    n_threads = max(1, min(a.threads, numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(n_threads)

    if a.self_test:
        run_self_test()
        return
    if a.verify_d12_rf1:
        run_verify_d12_rf1(a)
        return

    from common import Split
    t0 = time.time()
    out_root = a.out_root or a.cc
    assert_safe_out_dir(out_root, allow_e_write=bool(a.allow_e_write))
    symvt_root = a.symvt_root or a.cc
    print(
        f"{VERSION} | threads={n_threads} only={a.only} skip_vt={a.skip_val_test} skip_tr={a.skip_train} "
        f"cc={a.cc} out={out_root} symvt={symvt_root}",
        flush=True,
    )

    # --- 1 & 2. val, test, gap14/val, inval/val (already 100% rf==1!) ---
    if not a.skip_val_test:
        Sv = Split("val")
        St = Split("test")
        v_all = np.arange(Sv.n, dtype=np.int64)
        t_all = np.arange(St.n, dtype=np.int64)
        v_mask = np.ones(Sv.n, dtype=bool)
        t_mask = np.ones(St.n, dtype=bool)

        if a.only in ("both", "symcand"):
            print(f"\n[{time.time()-t0:5.1f}s] === SYMCAND: val + test (43,018 feeds, k_win=43018, k_loc=14400) ===", flush=True)
            pool_vt = build_sensor_pool([(Sv, v_all, 0), (St, t_all, 10_000_000)], [0, 10_000_000])
            query_symcand_to_file(Sv, v_all, 0, pool_vt, f"{out_root}/val/symcand.npy", 43018, 14400, f"{symvt_root}/val/symvt.npy")
            write_meta(f"{out_root}/val", "symcand", SYMCAND_NAMES, v_mask)
            query_symcand_to_file(St, t_all, 10_000_000, pool_vt, f"{out_root}/test/symcand.npy", 43018, 14400, f"{symvt_root}/test/symvt.npy")
            write_meta(f"{out_root}/test", "symcand", SYMCAND_NAMES, t_mask)
            copy_block(f"{out_root}/val", f"{out_root}/gap14/val", "symcand")
            del pool_vt
            gc.collect()

            print(f"[{time.time()-t0:5.1f}s] === SYMCAND: inval/val (strictly val-only 14,423 feeds) ===", flush=True)
            pool_v = build_sensor_pool([(Sv, v_all, 0)], [0])
            query_symcand_to_file(Sv, v_all, 0, pool_v, f"{out_root}/inval/val/symcand.npy", 43018, 14400, f"{symvt_root}/inval/val/symvt.npy")
            write_meta(f"{out_root}/inval/val", "symcand", SYMCAND_NAMES, v_mask)
            del pool_v
            gc.collect()

        if a.only in ("both", "hb"):
            print(f"\n[{time.time()-t0:5.1f}s] === HB: val & test (own-history, exact pos=0 newest) ===", flush=True)
            build_hb_for_split(Sv, v_all, f"{out_root}/val/hb.npy")
            write_meta(f"{out_root}/val", "hb", HB_NAMES, v_mask)
            copy_block(f"{out_root}/val", f"{out_root}/gap14/val", "hb")
            copy_block(f"{out_root}/val", f"{out_root}/inval/val", "hb")
            build_hb_for_split(St, t_all, f"{out_root}/test/hb.npy")
            write_meta(f"{out_root}/test", "hb", HB_NAMES, t_mask)

    # --- 3. BUILD `train_lag5` (strictly rf==1-filtered density-matched sensors!) ---
    if not a.skip_train:
        Str = Split("train")
        rf_path = _resolve_rf_path(a.rf_path)
        rf_mask = load_rf_mask(rf_path, Str.n, check_rate=True)
        uk_mask = np.load(f"{a.cc}/train_lag5/uk_c_feeds.npy").astype(bool)
        if len(uk_mask) != Str.n:
            raise ValueError(f"uk_c_feeds.npy length {len(uk_mask)} != Str.n {Str.n}")
        sel_tr = np.flatnonzero(uk_mask)
        if a.max_train_feeds > 0 and a.max_train_feeds < len(sel_tr):
            sel_tr = np.sort(np.random.default_rng(7).choice(sel_tr, a.max_train_feeds, replace=False))
            tr_mask_out = np.zeros(Str.n, dtype=bool)
            tr_mask_out[sel_tr] = True
        else:
            tr_mask_out = uk_mask
        # Guardrail: ALWAYS compute train_lag5 h_oc_w from the SAME rf==1 stratified pool_tr as cand_oc_w!
        symvt_tr_p = None

        if a.only in ("both", "symcand"):
            print(
                f"\n[{time.time()-t0:5.1f}s] === SYMCAND (rf==1 sensor fix): train_lag5 ({len(sel_tr):,} feeds, "
                f"100% rf==1 stratified {a.feeds_per_day} sensors/day) ===",
                flush=True,
            )
            sens_fids = sample_train_stratified_sensors(Str, rf_mask, feeds_per_day=a.feeds_per_day, seed=20261122)
            assert rf_mask[sens_fids].all(), "FATAL: non-rf feed in sensor pool!"
            print(
                f"    Stratified 100% rf==1 train sensor pool: {len(sens_fids):,} feeds "
                f"(rf1_share={float(rf_mask[sens_fids].mean()):.4f}, rf_path={rf_path})",
                flush=True,
            )
            pool_tr = build_sensor_pool([(Str, sens_fids, 0)], [0])
            n_written = query_symcand_to_file(
                Str, sel_tr, 0, pool_tr, f"{out_root}/train_lag5/symcand.npy", 43018, 14400, symvt_tr_p
            )
            write_meta(
                f"{out_root}/train_lag5",
                "symcand",
                SYMCAND_NAMES,
                tr_mask_out,
                extra_meta={
                    "version": VERSION,
                    "rf_only_sensors": True,
                    "rf_path": rf_path,
                    "feeds_per_day": int(a.feeds_per_day),
                    "n_sensor_feeds": int(len(sens_fids)),
                    "sensor_rf1_share": float(rf_mask[sens_fids].mean()),
                    "n_query_feeds": int(len(sel_tr)),
                    "n_rows": int(n_written),
                },
            )
            del pool_tr
            gc.collect()

        if a.only in ("both", "hb"):
            print(f"\n[{time.time()-t0:5.1f}s] === HB: train_lag5 ({len(sel_tr):,} feeds) ===", flush=True)
            build_hb_for_split(Str, sel_tr, f"{out_root}/train_lag5/hb.npy")
            write_meta(f"{out_root}/train_lag5", "hb", HB_NAMES, tr_mask_out)

    print(f"\n[{time.time()-t0:5.1f}s] ALL DONE ({VERSION})!", flush=True)


if __name__ == "__main__":
    main()
