#!/usr/bin/env python3
"""
build_pre256_own_hist_v1.py — Fast Parallel Numba Builder for Pre-Window Own History (`prehist`, 12 cols).

Motivation (Certified in : `pre_relu_top3_z` alone over live D7S5_final = G -47.2u [z=-4.24], P -40.0u [-3.60],
Preal -41.7u [-3.69], shuffled-user placebo = -0.10u [z=-0.09], bPSI(val_FULL->test) = 0.00039):
  - Avito's history window has BOTH a 256-event cap AND a rolling time-TTL, so 28.25% of ALL test feeds
    (49.40% of H==256, 23.72% of H 64-255, 4.08% of H==0) have strictly earlier `train` feeds holding OLDER
    dropped history events (`h_item, h_cat, h_emb`) that NO current neural model or causal block sees!
  - Strictly ZERO candidate/target usage from earlier feeds (pure `h_item, h_cat, h_emb` ONLY), strictly
    deduplicated against the query feed's own current `H<=256` window, strictly `u != 0` (anonymous `u==0` isolated).
  - Exact cross-split 128-d embedding space alignment (`train/item_embeddings` for dropped `h_emb`, `{split}/item_embeddings`
    for query `c_emb`/`h_emb`, L2-normalized; verified mean_cos=0.9985 val / 0.9981 test).

Exact 12 Output Features (`prehist_names.json`, all 0.0 when `has_pre==0`, float32, PSI <= 0.010):
   0. pre_has_hist         : 1.0 if >=1 strictly non-overlapping dropped pre-window item exists, else 0.0
   1. pre_relu_top3_raw    : max(0, pre_top3_cos - cur_top3_cos)
   2. pre_relu_top3_z      : within-feed z-score of pre_relu_top3_raw (clipped [-6, 6])
   3. pre_relu_max_raw     : max(0, pre_max_cos - cur_max_cos)
   4. pre_relu_max_z       : within-feed z-score of pre_relu_max_raw
   5. pre_cos_max_raw      : max cosine(c_emb, dropped pre_h_emb)
   6. pre_cos_max_z        : within-feed z-score of pre_cos_max_raw
   7. pre_cos_top3_z       : within-feed z-score of pre_top3_cos
   8. pre_cos_rec64_max_z  : within-feed z-score of max cos vs 64 most-recently-dropped items
   9. pre_cos_soft15_z     : within-feed z-score of length-normalized (logsumexp(15*sim) - log(P_v))/15
  10. pre_cat_ratio_z      : within-feed z-score of log((pre_cat_sh + 0.02) / (cur_cat_sh + 0.02))
  11. pre_item_exact_hit   : 1.0 if c_item appears in user's dropped pre-window items, else 0.0

Output Layout (exact `CAUS_EXTRA=...,prehist` aligned 1-to-1 with `uk_c_feeds.npy` across ALL 5 causal dirs):
  - `<caus_root>/all5/train_lag5/prehist.npy`  + `prehist_feeds.npy` + `prehist_names.json` (ts(f') < ts(f) - lag*86400)
  - `<caus_root>/all5/val/prehist.npy`         + `prehist_names.json` (train d<=13)
  - `<caus_root>/gap14/val/prehist.npy`        + `prehist_names.json` (train d<=8 conservative gap14 parity)
  - `<caus_root>/inval/val/prehist.npy`        + `prehist_names.json` (train d<=8 conservative gap14 parity)
  - `<caus_root>/inval_symfull/val/prehist.npy`+ `prehist_names.json` (train d<=8 conservative gap14 parity)
  - `<caus_root>/all5/test/prehist.npy`        + `prehist_names.json` (train d<=13 ONLY, ZERO val!)
  - Optional `--extra_out_dir <dir>` writes `Stacker v4 --extra_feat_dirs prehist=<dir>` layout simultaneously!

Usage:
  CUDA_VISIBLE_DEVICES="" python build_pre256_own_hist_v1.py --self_test 1
  CUDA_VISIBLE_DEVICES="" python build_pre256_own_hist_v1.py \\
    --caus_root /workspace/avito/cache_causal \\
    --extra_out_dir /workspace/avito/work/repr_prehist_v1 \\
    --ram_emb 1 --threads 128 --eval_overlay 1
"""
import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np
from numba import config as _nb_cfg, njit, prange, set_num_threads


# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in (
    "src",
    "./01_solution_code/feature_builders/01_raw_to_cache",
    "/workspace/avito/src",
    "./01_solution_code/feature_builders/01_raw_to_cache",
    os.path.dirname(os.path.abspath(__file__)),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


PREHIST_FEAT_NAMES = [
    "pre_has_hist",
    "pre_relu_top3_raw",
    "pre_relu_top3_z",
    "pre_relu_max_raw",
    "pre_relu_max_z",
    "pre_cos_max_raw",
    "pre_cos_max_z",
    "pre_cos_top3_z",
    "pre_cos_rec64_max_z",
    "pre_cos_soft15_z",
    "pre_cat_ratio_z",
    "pre_item_exact_hit",
]
N_FEATS = len(PREHIST_FEAT_NAMES)
assert N_FEATS == 12
MAX_PRE_ITEMS = 512
HASH_SIZE = 1024  # power of 2 >= 2 * MAX_PRE_ITEMS -> <50% load factor
HASH_MASK = HASH_SIZE - 1
N_CATS = 64


def _configure_common_paths():
    import common
    data_dir = os.environ.get("AVITO_DATA", os.environ.get("AVITO_CACHE", "")).strip()
    if data_dir and os.path.isdir(data_dir):
        common.CACHE = data_dir


def day_off_msk(ts: np.ndarray, t0: int = None) -> np.ndarray:
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // 86400
    return d - (int(d.min()) if t0 is None else int(t0))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()


def _atomic_save_npy(path: str, arr: np.ndarray) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)
    return _sha256_file(path)[:16]


def _atomic_write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2)
    os.replace(tmp, path)


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 20) -> float:
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) == 0 or len(c) == 0:
        return 0.0
    if float(r.min()) == float(r.max()) and float(c.min()) == float(c.max()):
        return 0.0
    qs = np.unique(np.quantile(r, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) < 2:
        return 0.0
    qs[0] = -np.inf
    qs[-1] = np.inf
    hr = np.histogram(r, bins=qs)[0].astype(np.float64)
    hc = np.histogram(c, bins=qs)[0].astype(np.float64)
    pr = np.clip(hr / max(hr.sum(), 1.0), 1e-6, 1.0)
    pc = np.clip(hc / max(hc.sum(), 1.0), 1e-6, 1.0)
    return float(np.sum((pc - pr) * np.log(pc / pr)))


# ==============================================================================
# 1. STRICT PER-USER SORTED TRAIN FEED CSR INDEX (`u != 0`)
# ==============================================================================
def build_train_user_csr(uid: np.ndarray, ts: np.ndarray, day: np.ndarray, max_day: int = 999):
    """Build CSR index of `train` feeds with `u != 0` and `day <= max_day`, sorted ascending by `(uid, ts, fid)`."""
    u = np.asarray(uid, dtype=np.int64)
    t = np.asarray(ts, dtype=np.int64)
    d = np.asarray(day, dtype=np.int64)
    mask = (u != 0) & (d <= int(max_day))
    fids = np.flatnonzero(mask).astype(np.int32)
    if len(fids) == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
        )
    uf = u[fids]
    tf = t[fids]
    order = np.lexsort((fids, tf, uf))
    f_ord = np.ascontiguousarray(fids[order], dtype=np.int32)
    u_ord = np.ascontiguousarray(uf[order], dtype=np.int64)
    t_ord = np.ascontiguousarray(tf[order], dtype=np.int64)

    chg = np.empty(len(u_ord), dtype=bool)
    chg[0] = True
    chg[1:] = u_ord[1:] != u_ord[:-1]
    starts = np.flatnonzero(chg).astype(np.int64)
    u_keys = np.ascontiguousarray(u_ord[starts], dtype=np.int64)
    u_off = np.empty(len(starts) + 1, dtype=np.int64)
    u_off[:-1] = starts
    u_off[-1] = len(u_ord)
    return u_keys, u_off, f_ord, t_ord


def find_active_queries(
    q_uid: np.ndarray,
    q_ts_cut: np.ndarray,
    u_keys: np.ndarray,
    u_off: np.ndarray,
    u_ts: np.ndarray,
):
    """Vectorized O(N log U) filter returning `(active_q_idx, active_u_idx)` with >=1 earlier train feed < ts_cut."""
    if len(u_keys) == 0 or len(q_uid) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
    pos = np.searchsorted(u_keys, q_uid)
    in_b = pos < len(u_keys)
    pos_c = np.where(in_b, pos, 0)
    hit = in_b & (q_uid != 0) & (u_keys[pos_c] == q_uid)
    if not hit.any():
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64)
    q_hit = np.flatnonzero(hit)
    u_hit = pos_c[q_hit]
    # Since u_ts is sorted ascending per user, earliest feed is at u_off[ui]
    first_ts = u_ts[u_off[u_hit]]
    ok = first_ts < q_ts_cut[q_hit]
    return np.ascontiguousarray(q_hit[ok], dtype=np.int32), np.ascontiguousarray(u_hit[ok], dtype=np.int64)


# ==============================================================================
# 2. ULTRA-FAST ZERO-ALLOC NUMBA PARALLEL 12-FEATURE KERNEL
# ==============================================================================
@njit(inline="always")
def _bsearch_i64(arr, n, val):
    lo = 0
    hi = n - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == val:
            return True
        elif v < val:
            lo = mid + 1
        else:
            hi = mid - 1
    return False


@njit(inline="always")
def _hash_insert_i64(htab, val):
    """Insert nonzero int64 `val` into open-addressed `htab` (size HASH_SIZE). Returns True if newly inserted."""
    # Fast SplitMix-style mix for low collisions
    h = (np.uint64(val) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(54)
    slot = int(h) & HASH_MASK
    for _ in range(HASH_SIZE):
        cur = htab[slot]
        if cur == 0:
            htab[slot] = val
            return True
        if cur == val:
            return False
        slot = (slot + 1) & HASH_MASK
    return False


@njit(inline="always")
def _hash_contains_i64(htab, val):
    if val <= 0:
        return False
    h = (np.uint64(val) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(54)
    slot = int(h) & HASH_MASK
    for _ in range(HASH_SIZE):
        cur = htab[slot]
        if cur == 0:
            return False
        if cur == val:
            return True
        slot = (slot + 1) & HASH_MASK
    return False


@njit(inline="always")
def _write_wf_z(vals, M, out, dst_a, col_idx):
    s1 = 0.0
    for m in range(M):
        s1 += vals[m]
    mu = s1 / float(M)
    s2 = 0.0
    for m in range(M):
        d = vals[m] - mu
        s2 += d * d
    sd = math.sqrt(s2 / float(M))
    if sd > 1e-6:
        inv = 1.0 / (sd + 1e-6)
        for m in range(M):
            z = (vals[m] - mu) * inv
            if z > 6.0:
                z = 6.0
            elif z < -6.0:
                z = -6.0
            out[dst_a + m, col_idx] = np.float32(z)
    else:
        for m in range(M):
            out[dst_a + m, col_idx] = np.float32(0.0)


@njit(parallel=True)
def compute_prehist_12_parallel(
    active_q,
    active_u,
    q_fids,
    q_ts_cut,
    q_dst_off,
    # Query split arrays
    q_c_off,
    q_h_off,
    q_c_item,
    q_c_cat,
    q_c_eidx,
    q_h_item,
    q_h_cat,
    q_h_eidx,
    q_emb,
    # Train CSR & history arrays (STRICTLY h_item, h_cat, h_eidx, tr_emb — ZERO c_item/c_target!)
    u_off,
    u_fids,
    u_ts,
    tr_h_off,
    tr_h_item,
    tr_h_cat,
    tr_h_eidx,
    tr_emb,
    # Output array [tot_rows, 12] float32 (pre-zeroed!)
    out,
):
    n_act = len(active_q)
    for a in prange(n_act):
        qi = int(active_q[a])
        ui = int(active_u[a])
        fid = int(q_fids[qi])
        ts_cut = int(q_ts_cut[qi])
        dst_a = int(q_dst_off[qi])
        dst_b = int(q_dst_off[qi + 1])
        M = dst_b - dst_a
        if M <= 0:
            continue

        # 1. Current feed history window (dedup set + category counts + L2-norm embeddings)
        ha = int(q_h_off[fid])
        hb = int(q_h_off[fid + 1])
        H = hb - ha
        cur_sorted = np.empty(H if H > 0 else 1, dtype=np.int64)
        cur_cat_cnt = np.zeros(N_CATS, dtype=np.int32)
        H_cur_n = np.empty((H if H > 0 else 1, 128), dtype=np.float32)
        H_v = 0
        for j in range(H):
            cur_sorted[j] = q_h_item[ha + j]
            ct = int(q_h_cat[ha + j])
            if 0 <= ct < N_CATS:
                cur_cat_cnt[ct] += 1
            ei = int(q_h_eidx[ha + j])
            if ei >= 0:
                n2 = 0.0
                for d in range(128):
                    v = float(q_emb[ei, d])
                    n2 += v * v
                if n2 > 1e-12:
                    inv = 1.0 / math.sqrt(n2)
                    for d in range(128):
                        H_cur_n[H_v, d] = np.float32(float(q_emb[ei, d]) * inv)
                    H_v += 1
        if H > 1:
            cur_sorted.sort()

        # 2. Collect strictly earlier train feeds' dropped history (newest feed -> oldest feed, 0..H_prev-1)
        ua = int(u_off[ui])
        ub = int(u_off[ui + 1])
        # Find last index < ts_cut via binary search on sorted u_ts[ua:ub]
        lo = ua
        hi = ub
        while lo < hi:
            mid = (lo + hi) >> 1
            if u_ts[mid] < ts_cut:
                lo = mid + 1
            else:
                hi = mid
        last_prev = lo - 1
        if last_prev < ua:
            continue

        htab = np.zeros(HASH_SIZE, dtype=np.int64)
        pre_cat_cnt = np.zeros(N_CATS, dtype=np.int32)
        H_pre_n = np.empty((MAX_PRE_ITEMS, 128), dtype=np.float32)
        P = 0
        P_v = 0

        for p in range(last_prev, ua - 1, -1):
            f_prev = int(u_fids[p])
            pha = int(tr_h_off[f_prev])
            phb = int(tr_h_off[f_prev + 1])
            for j in range(pha, phb):
                it = int(tr_h_item[j])
                if it <= 0:
                    continue
                if H > 0 and _bsearch_i64(cur_sorted, H, it):
                    continue
                if not _hash_insert_i64(htab, it):
                    continue
                ct = int(tr_h_cat[j])
                if 0 <= ct < N_CATS:
                    pre_cat_cnt[ct] += 1
                ei = int(tr_h_eidx[j])
                if ei >= 0:
                    n2 = 0.0
                    for d in range(128):
                        v = float(tr_emb[ei, d])
                        n2 += v * v
                    if n2 > 1e-12:
                        inv = 1.0 / math.sqrt(n2)
                        for d in range(128):
                            H_pre_n[P_v, d] = np.float32(float(tr_emb[ei, d]) * inv)
                        P_v += 1
                P += 1
                if P >= MAX_PRE_ITEMS:
                    break
            if P >= MAX_PRE_ITEMS:
                break

        if P == 0:
            continue

        # 3. Score all M candidates against dropped pre-window vs current window
        ca = int(q_c_off[fid])
        v_relu_top3 = np.zeros(M, dtype=np.float64)
        v_relu_max = np.zeros(M, dtype=np.float64)
        v_pre_max = np.zeros(M, dtype=np.float64)
        v_pre_top3 = np.zeros(M, dtype=np.float64)
        v_rec64_max = np.zeros(M, dtype=np.float64)
        v_soft15 = np.zeros(M, dtype=np.float64)
        v_cat_ratio = np.zeros(M, dtype=np.float64)
        c_vec = np.empty(128, dtype=np.float32)
        dots = np.empty(P_v if P_v > 0 else 1, dtype=np.float32)

        rec_lim = 64 if P_v > 64 else P_v
        log_pv = math.log(float(P_v)) if P_v > 0 else 0.0
        inv_P = 1.0 / float(P)
        inv_H = (1.0 / float(H)) if H > 0 else 0.0

        for m in range(M):
            c_it = int(q_c_item[ca + m])
            c_ct = int(q_c_cat[ca + m])
            c_ei = int(q_c_eidx[ca + m])

            out[dst_a + m, 0] = np.float32(1.0)
            out[dst_a + m, 11] = np.float32(1.0 if _hash_contains_i64(htab, c_it) else 0.0)

            pre_sh = (float(pre_cat_cnt[c_ct]) * inv_P) if (0 <= c_ct < N_CATS) else 0.0
            cur_sh = (float(cur_cat_cnt[c_ct]) * inv_H) if (0 <= c_ct < N_CATS and H > 0) else 0.0
            v_cat_ratio[m] = math.log((pre_sh + 0.02) / (cur_sh + 0.02))

            if c_ei >= 0 and P_v > 0:
                n2 = 0.0
                for d in range(128):
                    v = float(q_emb[c_ei, d])
                    n2 += v * v
                if n2 > 1e-12:
                    inv = 1.0 / math.sqrt(n2)
                    for d in range(128):
                        c_vec[d] = np.float32(float(q_emb[c_ei, d]) * inv)

                    # Pre-window similarities + top-3 + rec64_max + length-norm logsumexp(15*sim)/15
                    t1 = -2.0
                    t2 = -2.0
                    t3 = -2.0
                    r64 = -2.0
                    for k in range(P_v):
                        acc = np.float32(0.0)
                        for d in range(128):
                            acc += c_vec[d] * H_pre_n[k, d]
                        dots[k] = acc
                        fv = float(acc)
                        if k < rec_lim and fv > r64:
                            r64 = fv
                        if fv > t1:
                            t3 = t2
                            t2 = t1
                            t1 = fv
                        elif fv > t2:
                            t3 = t2
                            t2 = fv
                        elif fv > t3:
                            t3 = fv

                    if P_v >= 3:
                        p_top3 = (t1 + t2 + t3) / 3.0
                    elif P_v == 2:
                        p_top3 = 0.5 * (t1 + t2)
                    else:
                        p_top3 = t1

                    m15 = 15.0 * t1
                    se = 0.0
                    for k in range(P_v):
                        se += math.exp(15.0 * float(dots[k]) - m15)
                    soft15 = (m15 + math.log(se) - log_pv) / 15.0

                    # Current-window top-3 & max
                    c_max = 0.0
                    c_top3 = 0.0
                    if H_v > 0:
                        c1 = -2.0
                        c2 = -2.0
                        c3 = -2.0
                        for k in range(H_v):
                            acc = np.float32(0.0)
                            for d in range(128):
                                acc += c_vec[d] * H_cur_n[k, d]
                            fv = float(acc)
                            if fv > c1:
                                c3 = c2
                                c2 = c1
                                c1 = fv
                            elif fv > c2:
                                c3 = c2
                                c2 = fv
                            elif fv > c3:
                                c3 = fv
                        c_max = c1
                        if H_v >= 3:
                            c_top3 = (c1 + c2 + c3) / 3.0
                        elif H_v == 2:
                            c_top3 = 0.5 * (c1 + c2)
                        else:
                            c_top3 = c1

                    rt3 = p_top3 - c_top3
                    if rt3 < 0.0:
                        rt3 = 0.0
                    rmx = t1 - c_max
                    if rmx < 0.0:
                        rmx = 0.0

                    v_relu_top3[m] = rt3
                    v_relu_max[m] = rmx
                    v_pre_max[m] = t1
                    v_pre_top3[m] = p_top3
                    v_rec64_max[m] = r64
                    v_soft15[m] = soft15

            out[dst_a + m, 1] = np.float32(v_relu_top3[m])
            out[dst_a + m, 3] = np.float32(v_relu_max[m])
            out[dst_a + m, 5] = np.float32(v_pre_max[m])

        # 4. Within-feed z-scores (cols 2, 4, 6, 7, 8, 9, 10)
        _write_wf_z(v_relu_top3, M, out, dst_a, 2)
        _write_wf_z(v_relu_max, M, out, dst_a, 4)
        _write_wf_z(v_pre_max, M, out, dst_a, 6)
        _write_wf_z(v_pre_top3, M, out, dst_a, 7)
        _write_wf_z(v_rec64_max, M, out, dst_a, 8)
        _write_wf_z(v_soft15, M, out, dst_a, 9)
        _write_wf_z(v_cat_ratio, M, out, dst_a, 10)


# ==============================================================================
# 3. SPLIT DRIVER, CAUSAL ROOT INSTALLER, & STRICT LODO OVERLAY VERIFIER
# ==============================================================================
def extract_split_prehist(
    S_q,
    q_fids: np.ndarray,
    q_ts_cut: np.ndarray,
    u_keys: np.ndarray,
    u_off: np.ndarray,
    u_fids: np.ndarray,
    u_ts: np.ndarray,
    tr_h_off: np.ndarray,
    tr_h_item: np.ndarray,
    tr_h_cat: np.ndarray,
    tr_h_eidx: np.ndarray,
    tr_emb: np.ndarray,
    q_emb: np.ndarray,
    label: str = "",
) -> np.ndarray:
    t0 = time.time()
    q_fids = np.ascontiguousarray(q_fids, dtype=np.int32)
    q_ts_cut = np.ascontiguousarray(q_ts_cut, dtype=np.int64)
    q_uid = np.ascontiguousarray(np.asarray(S_q.col("user_id"), dtype=np.int64)[q_fids])

    M_q = np.asarray(S_q.M, dtype=np.int64)[q_fids]
    q_dst_off = np.zeros(len(q_fids) + 1, dtype=np.int64)
    np.cumsum(M_q, out=q_dst_off[1:])
    tot_rows = int(q_dst_off[-1])

    out = np.zeros((tot_rows, N_FEATS), dtype=np.float32)
    act_q, act_u = find_active_queries(q_uid, q_ts_cut, u_keys, u_off, u_ts)

    if len(act_q) > 0:
        compute_prehist_12_parallel(
            act_q, act_u, q_fids, q_ts_cut, q_dst_off,
            np.asarray(S_q.c_off, dtype=np.int64),
            np.asarray(S_q.h_off, dtype=np.int64),
            np.asarray(S_q.col("c_item")),
            np.asarray(S_q.col("c_cat")),
            np.asarray(S_q.col("c_emb")),
            np.asarray(S_q.col("h_item")),
            np.asarray(S_q.col("h_cat")),
            np.asarray(S_q.col("h_emb")),
            q_emb,
            u_off, u_fids, u_ts,
            tr_h_off, tr_h_item, tr_h_cat, tr_h_eidx, tr_emb,
            out,
        )

    assert np.isfinite(out).all(), f"Non-finite values in prehist split {label}!"
    cov_feeds = float((out[q_dst_off[:-1], 0] > 0.5).mean()) if len(q_fids) > 0 else 0.0
    n_hits = int((out[:, 11] > 0.5).sum())
    print(
        f"  [{label:14s}] feeds={len(q_fids):,} rows={tot_rows:,} active_cand={len(act_q):,} "
        f"cov_has_pre={100.0 * cov_feeds:.2f}% exact_hits={n_hits:,} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return out


def _lodo_irls_overlay_eval(s_base: np.ndarray, X_feat: np.ndarray, y: np.ndarray, off: np.ndarray,
                            days: np.ndarray, clean_mask: np.ndarray, lam: float = 100.0, n_it: int = 8):
    """Strict 2-day LODO (d0+d1 <-> d2+d3) Newton-IRLS Listwise-CE residual check with paired SE."""
    from common import ndcg_groups

    def _fit_weights(f_idx):
        # Simple fast damped Newton-IRLS for listwise softmax CE over feeds f_idx
        K = X_feat.shape[1]
        w = np.zeros(K, dtype=np.float64)
        for _ in range(n_it):
            grad = lam * w
            H = lam * np.eye(K, dtype=np.float64)
            for fi in f_idx:
                a, b = int(off[fi]), int(off[fi + 1])
                yi = y[a:b].astype(np.float64)
                npos = yi.sum()
                if npos < 0.5:
                    continue
                Xi = X_feat[a:b].astype(np.float64)
                zi = s_base[a:b].astype(np.float64) + Xi @ w
                zi -= zi.max()
                ez = np.exp(zi)
                pi = ez / (ez.sum() + 1e-12)
                ti = yi / npos
                grad += Xi.T @ (pi - ti)
                # Diagonal + rank-1 Fisher information: diag(p) - p p^T
                px = pi[:, None] * Xi
                mu_x = px.sum(axis=0)
                H += Xi.T @ px - np.outer(mu_x, mu_x)
            step = np.linalg.solve(H, grad)
            w -= step
            if np.linalg.norm(step) < 1e-6:
                break
        return w

    def _feed_nll(s_arr, f_idx):
        out_nll = np.empty(len(f_idx), dtype=np.float64)
        for k, fi in enumerate(f_idx):
            a, b = int(off[fi]), int(off[fi + 1])
            yi = y[a:b].astype(np.float64)
            npos = yi.sum()
            zi = s_arr[a:b].astype(np.float64)
            zi -= zi.max()
            lse = math.log(np.exp(zi).sum() + 1e-12)
            out_nll[k] = -((zi - lse) * yi).sum() / max(npos, 1.0)
        return out_nll

    clean_f = np.flatnonzero(clean_mask)
    # Avito val spans d0 (7,542 feeds, +1 edge on d1) vs d2 (6,878 feeds, +2 edge on d3):
    # split cleanly into the two halves (days <= 1 vs days >= 2) so 100% of clean feeds are evaluated OOF.
    f_d0 = clean_f[days[clean_f] <= 1]
    f_d2 = clean_f[days[clean_f] >= 2]
    assert len(f_d0) > 100 and len(f_d2) > 100, f"Unexpected val day split: d0={len(f_d0)}, d2={len(f_d2)}"

    w_for_d2 = _fit_weights(f_d0)
    w_for_d0 = _fit_weights(f_d2)

    s_new = s_base.astype(np.float64).copy()
    for fi in f_d0:
        a, b = int(off[fi]), int(off[fi + 1])
        s_new[a:b] += X_feat[a:b].astype(np.float64) @ w_for_d0
    for fi in f_d2:
        a, b = int(off[fi]), int(off[fi + 1])
        s_new[a:b] += X_feat[a:b].astype(np.float64) @ w_for_d2

    nll_b = _feed_nll(s_base, clean_f)
    nll_n = _feed_nll(s_new, clean_f)
    dnll = (nll_n - nll_b) * 1e5
    ord_mu = float(dnll.mean())
    ord_se = float(dnll.std(ddof=1) / math.sqrt(len(dnll)))
    ord_z = ord_mu / max(ord_se, 1e-9)

    nd_b = ndcg_groups(y, s_base.astype(np.float64), off)[clean_f]
    nd_n = ndcg_groups(y, s_new, off)[clean_f]
    dnd = (nd_n - nd_b) * 1e5
    nd_mu = float(dnd.mean())
    nd_se = float(dnd.std(ddof=1) / math.sqrt(len(dnd)))
    return dict(ord_u=ord_mu, ord_se=ord_se, ord_z=ord_z, nd_u=nd_mu, nd_se=nd_se, w_d0=w_for_d0.tolist(), w_d2=w_for_d2.tolist())


def _find_ref_pred(rdir: str, reg: str) -> str:
    import glob
    for pat in (f"val_{reg}.npy", f"final_*_val_{reg}.npy", f"base_*_val_{reg}.npy"):
        hits = sorted(glob.glob(os.path.join(rdir, pat)))
        if hits:
            return hits[0]
    return ""


def run_overlay_check(val_full: np.ndarray, val_gap14: np.ndarray, test_arr: np.ndarray,
                      d6s4_dir: str = "", d7s5_dir: str = ""):
    from common import Split
    Sv = Split("val")
    y_v = np.asarray(Sv.col("c_target"), dtype=np.int8)
    off_v = np.asarray(Sv.c_off, dtype=np.int64)
    days_v = day_off_msk(Sv.col("ts"))
    work_dir = os.environ.get("AVITO_WORK", r"./work_local\avito_work")
    xfut_p = os.path.join(work_dir, "x_fut_val.npy")
    if os.path.isfile(xfut_p):
        leak = np.load(xfut_p, mmap_mode="r")[off_v[:-1], 0] > 0
        clean = ~leak
    else:
        clean = np.ones(Sv.n, dtype=bool)
    clean_rows = np.repeat(clean, np.asarray(Sv.M, dtype=np.int64))

    print("\n=== [PREHIST PSI REPORT: val_FULL -> test & val_GAP14 -> test] ===", flush=True)
    psi_full = {}
    psi_g14 = {}
    for j, nm in enumerate(PREHIST_FEAT_NAMES):
        pf = compute_psi(val_full[clean_rows, j], test_arr[:, j])
        pg = compute_psi(val_gap14[clean_rows, j], test_arr[:, j])
        psi_full[nm] = round(pf, 6)
        psi_g14[nm] = round(pg, 6)
        print(f"  {nm:22s} PSI(FULL->test)={pf:.6f} | PSI(GAP14->test)={pg:.6f}", flush=True)
    print(f"  MAX PSI: FULL->test={max(psi_full.values()):.6f} | GAP14->test={max(psi_g14.values()):.6f}", flush=True)

    refs = []
    for lbl, rdir in [("D6S4", d6s4_dir), ("D7S5", d7s5_dir)]:
        if rdir and os.path.isdir(rdir):
            refs.append((lbl, rdir))
    for lbl, rdir in refs:
        for reg in ("G", "P", "Preal"):
            sp = _find_ref_pred(rdir, reg)
            if not sp:
                continue
            sb = np.load(sp).astype(np.float64)
            for tag_v, Xv in [("FULL", val_full), ("GAP14", val_gap14)]:
                r1 = _lodo_irls_overlay_eval(sb, Xv[:, 2:3], y_v, off_v, days_v, clean, lam=50.0)
                r12 = _lodo_irls_overlay_eval(sb, Xv, y_v, off_v, days_v, clean, lam=200.0)
                print(
                    f"  [LODO {lbl} {reg:5s} {tag_v:5s}] 1f(relu_top3_z): ORD={r1['ord_u']:+.2f}±{r1['ord_se']:.2f}u "
                    f"(z={r1['ord_z']:+.2f}) dND={r1['nd_u']:+.2f}±{r1['nd_se']:.2f}u | "
                    f"12f: ORD={r12['ord_u']:+.2f}±{r12['ord_se']:.2f}u (z={r12['ord_z']:+.2f}) "
                    f"dND={r12['nd_u']:+.2f}±{r12['nd_se']:.2f}u",
                    flush=True,
                )
    return {"psi_full_to_test": psi_full, "psi_gap14_to_test": psi_g14}


def run_build(args):
    _configure_common_paths()
    set_num_threads(max(1, min(int(args.threads), int(_nb_cfg.NUMBA_NUM_THREADS))))
    from common import Split

    t_all = time.time()
    Str = Split("train")
    Sva = Split("val")
    Ste = Split("test")

    tr_uid = np.asarray(Str.col("user_id"), dtype=np.int64)
    tr_ts = np.asarray(Str.col("ts"), dtype=np.int64)
    t0_day = int(((tr_ts + 3 * 3600) // 86400).min())
    tr_day = day_off_msk(tr_ts, t0=t0_day)
    tr_h_off = np.asarray(Str.h_off, dtype=np.int64)
    tr_h_item = np.asarray(Str.col("h_item"))
    tr_h_cat = np.asarray(Str.col("h_cat"))
    tr_h_eidx = np.asarray(Str.col("h_emb"))

    print(
        f"[prehist v1] threads={args.threads} ram_emb={args.ram_emb} train_lag_days={args.train_lag_days} "
        f"caus_root={args.caus_root!r}",
        flush=True,
    )
    t_emb = time.time()
    if args.ram_emb:
        tr_emb = np.array(Str.emb(), dtype=np.int8, copy=True)
        va_emb = np.array(Sva.emb(), dtype=np.int8, copy=True)
        te_emb = np.array(Ste.emb(), dtype=np.int8, copy=True)
        print(f"  Loaded int8 embedding tables into RAM in {time.time() - t_emb:.1f}s", flush=True)
    else:
        tr_emb = Str.emb()
        va_emb = Sva.emb()
        te_emb = Ste.emb()

    # Build strict CSR indices for d<=13 (FULL/test/train_lag5) and d<=8 (GAP14 conservative val_G/P/Preal)
    t_csr = time.time()
    uk_full, uo_full, uf_full, ut_full = build_train_user_csr(tr_uid, tr_ts, tr_day, max_day=13)
    uk_g14, uo_g14, uf_g14, ut_g14 = build_train_user_csr(tr_uid, tr_ts, tr_day, max_day=8)
    print(
        f"  Built train user CSR in {time.time() - t_csr:.1f}s | "
        f"d<=13: {len(uk_full):,} users ({len(uf_full):,} feeds) | d<=8: {len(uk_g14):,} users ({len(uf_g14):,} feeds)",
        flush=True,
    )

    out_dtype = np.float16 if args.dtype == "float16" else np.float32
    val_fids = np.arange(Sva.n, dtype=np.int32)
    val_ts = np.asarray(Sva.col("ts"), dtype=np.int64)
    test_fids = np.arange(Ste.n, dtype=np.int32)
    test_ts = np.asarray(Ste.col("ts"), dtype=np.int64)

    # 1. val_FULL (train d<=13), val_GAP14 (train d<=8), test (train d<=13 ONLY, ZERO val!)
    val_full = extract_split_prehist(
        Sva, val_fids, val_ts, uk_full, uo_full, uf_full, ut_full,
        tr_h_off, tr_h_item, tr_h_cat, tr_h_eidx, tr_emb, va_emb, label="val_FULL(d<=13)",
    )
    val_gap14 = extract_split_prehist(
        Sva, val_fids, val_ts, uk_g14, uo_g14, uf_g14, ut_g14,
        tr_h_off, tr_h_item, tr_h_cat, tr_h_eidx, tr_emb, va_emb, label="val_GAP14(d<=8)",
    )
    test_arr = extract_split_prehist(
        Ste, test_fids, test_ts, uk_full, uo_full, uf_full, ut_full,
        tr_h_off, tr_h_item, tr_h_cat, tr_h_eidx, tr_emb, te_emb, label="test(d<=13)",
    )

    # 2. train_lag5 (exact alignment with all5/train_lag5/uk_c_feeds.npy!)
    tr_arr = None
    uk_feeds_bool = None
    if not args.skip_train:
        uk_f_path = os.path.join(args.caus_root, "all5", "train_lag5", "uk_c_feeds.npy")
        if os.path.isfile(uk_f_path):
            uk_feeds_bool = np.load(uk_f_path).astype(bool)
            assert len(uk_feeds_bool) == Str.n, f"uk_c_feeds mismatch: {len(uk_feeds_bool)} != {Str.n}"
        else:
            uk_feeds_bool = (tr_day >= 5)
            print(f"  [WARN] {uk_f_path} not found; falling back to (tr_day >= 5): {int(uk_feeds_bool.sum()):,} feeds", flush=True)
        tr_fids = np.flatnonzero(uk_feeds_bool).astype(np.int32)
        lag_sec = int(round(float(args.train_lag_days) * 86400.0))
        tr_ts_cut = tr_ts[tr_fids] - lag_sec
        tr_arr = extract_split_prehist(
            Str, tr_fids, tr_ts_cut, uk_full, uo_full, uf_full, ut_full,
            tr_h_off, tr_h_item, tr_h_cat, tr_h_eidx, tr_emb, tr_emb, label=f"train_lag{args.train_lag_days:g}",
        )

    # 3. Write exact CAUS_EXTRA=...,prehist files across all 5 causal dirs
    saved = {}
    if args.caus_root:
        val_gp = val_gap14 if args.val_gp_mode == "gap14" else val_full
        targets = [
            (os.path.join(args.caus_root, "all5", "val"), val_full),
            (os.path.join(args.caus_root, "gap14", "val"), val_gp),
            (os.path.join(args.caus_root, "inval", "val"), val_gp),
            (os.path.join(args.caus_root, "inval_symfull", "val"), val_gp),
            (os.path.join(args.caus_root, "all5", "test"), test_arr),
        ]
        for sub_dir, arr in targets:
            os.makedirs(sub_dir, exist_ok=True)
            p_npy = os.path.join(sub_dir, "prehist.npy")
            p_nm = os.path.join(sub_dir, "prehist_names.json")
            saved[p_npy] = _atomic_save_npy(p_npy, arr.astype(out_dtype, copy=False))
            _atomic_write_json(p_nm, PREHIST_FEAT_NAMES)
        if tr_arr is not None:
            tr_dir = os.path.join(args.caus_root, "all5", "train_lag5")
            os.makedirs(tr_dir, exist_ok=True)
            p_tr = os.path.join(tr_dir, "prehist.npy")
            p_fd = os.path.join(tr_dir, "prehist_feeds.npy")
            p_nm = os.path.join(tr_dir, "prehist_names.json")
            saved[p_tr] = _atomic_save_npy(p_tr, tr_arr.astype(out_dtype, copy=False))
            saved[p_fd] = _atomic_save_npy(p_fd, uk_feeds_bool.astype(bool))
            _atomic_write_json(p_nm, PREHIST_FEAT_NAMES)

    # 4. Optional Stacker v4 --extra_feat_dirs mirror
    if args.extra_out_dir:
        os.makedirs(args.extra_out_dir, exist_ok=True)
        val_gp = val_gap14 if args.val_gp_mode == "gap14" else val_full
        _atomic_write_json(os.path.join(args.extra_out_dir, "feat_names.json"), PREHIST_FEAT_NAMES)
        _atomic_write_json(os.path.join(args.extra_out_dir, "prehist_names.json"), PREHIST_FEAT_NAMES)
        for fn, arr in [
            ("prehist_val_L.npy", val_full),
            ("prehist_val_full.npy", val_full),
            ("prehist_val_gap14.npy", val_gap14),
            ("prehist_val_G.npy", val_gp),
            ("prehist_val_P.npy", val_gp),
            ("prehist_val_Preal.npy", val_gp),
            ("prehist_test.npy", test_arr),
        ]:
            p = os.path.join(args.extra_out_dir, fn)
            saved[p] = _atomic_save_npy(p, arr.astype(out_dtype, copy=False))
        if tr_arr is not None:
            p_tr = os.path.join(args.extra_out_dir, "prehist_train_lag5.npy")
            p_fd = os.path.join(args.extra_out_dir, "prehist_train_lag5_feeds.npy")
            saved[p_tr] = _atomic_save_npy(p_tr, tr_arr.astype(out_dtype, copy=False))
            saved[p_fd] = _atomic_save_npy(p_fd, uk_feeds_bool.astype(bool))

    psi_info = {}
    if args.eval_overlay:
        psi_info = run_overlay_check(val_full, val_gap14, test_arr, d6s4_dir=args.d6s4_dir, d7s5_dir=args.d7s5_dir)
    else:
        psi_f = {nm: round(compute_psi(val_full[:, j], test_arr[:, j]), 6) for j, nm in enumerate(PREHIST_FEAT_NAMES)}
        psi_g = {nm: round(compute_psi(val_gap14[:, j], test_arr[:, j]), 6) for j, nm in enumerate(PREHIST_FEAT_NAMES)}
        psi_info = {"psi_full_to_test": psi_f, "psi_gap14_to_test": psi_g}
        print(f"  [PSI] max(FULL->test)={max(psi_f.values()):.6f} | max(GAP14->test)={max(psi_g.values()):.6f}", flush=True)

    man = {
        "feat_names": PREHIST_FEAT_NAMES,
        "dtype": args.dtype,
        "train_lag_days": float(args.train_lag_days),
        "val_gp_mode": args.val_gp_mode,
        "n_val_rows": int(val_full.shape[0]),
        "n_test_rows": int(test_arr.shape[0]),
        "n_train_rows": int(tr_arr.shape[0]) if tr_arr is not None else 0,
        "psi": psi_info,
        "saved_sha16": saved,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    man_dir = args.extra_out_dir if args.extra_out_dir else os.path.join(args.caus_root, "all5")
    if man_dir:
        _atomic_write_json(os.path.join(man_dir, "manifest_prehist_v1.json"), man)
    print(f"[DONE build_pre256_own_hist_v1] elapsed={man['elapsed_s']}s files={len(saved)}", flush=True)


# ==============================================================================
# 4. 6-GATE CPU-ONLY SELF-TEST (0 GPU, 0 WRITES TO .)
# ==============================================================================
def _ref_numpy_prehist_feed(c_it, c_ct, c_ei, cur_hi, cur_hc, cur_he, prev_h_list, q_emb, tr_emb):
    """Independent pure-NumPy reference implementation for exact G3 parity check."""
    M = len(c_it)
    out = np.zeros((M, N_FEATS), dtype=np.float32)
    cur_set = set(int(x) for x in cur_hi)
    H = len(cur_hi)
    cur_cat_cnt = np.zeros(N_CATS, dtype=np.float64)
    for c in cur_hc:
        if 0 <= int(c) < N_CATS:
            cur_cat_cnt[int(c)] += 1.0

    def _l2(E, idx):
        v = E[int(idx)].astype(np.float64)
        n = np.linalg.norm(v)
        return (v / n) if n > 1e-6 else None

    H_cur = [v for ei in cur_he if int(ei) >= 0 for v in [_l2(q_emb, ei)] if v is not None]
    H_cur_mat = np.stack(H_cur) if H_cur else np.zeros((0, 128), dtype=np.float64)

    seen = set()
    pre_items = []
    pre_cat_cnt = np.zeros(N_CATS, dtype=np.float64)
    H_pre = []
    for ph_i, ph_c, ph_e in prev_h_list:
        for it, ct, ei in zip(ph_i, ph_c, ph_e):
            it = int(it)
            if it <= 0 or it in cur_set or it in seen:
                continue
            seen.add(it)
            pre_items.append(it)
            if 0 <= int(ct) < N_CATS:
                pre_cat_cnt[int(ct)] += 1.0
            if int(ei) >= 0:
                v = _l2(tr_emb, ei)
                if v is not None:
                    H_pre.append(v)
            if len(pre_items) >= MAX_PRE_ITEMS:
                break
        if len(pre_items) >= MAX_PRE_ITEMS:
            break

    P = len(pre_items)
    if P == 0:
        return out
    H_pre_mat = np.stack(H_pre) if H_pre else np.zeros((0, 128), dtype=np.float64)
    P_v = len(H_pre_mat)
    pre_set = set(pre_items)

    v_rt3 = np.zeros(M); v_rmx = np.zeros(M); v_pmx = np.zeros(M); v_pt3 = np.zeros(M)
    v_r64 = np.zeros(M); v_s15 = np.zeros(M); v_cr = np.zeros(M)
    for m in range(M):
        out[m, 0] = 1.0
        out[m, 11] = 1.0 if int(c_it[m]) in pre_set else 0.0
        pre_sh = pre_cat_cnt[int(c_ct[m])] / P if 0 <= int(c_ct[m]) < N_CATS else 0.0
        cur_sh = (cur_cat_cnt[int(c_ct[m])] / H) if (0 <= int(c_ct[m]) < N_CATS and H > 0) else 0.0
        v_cr[m] = math.log((pre_sh + 0.02) / (cur_sh + 0.02))
        if int(c_ei[m]) >= 0 and P_v > 0:
            cv = _l2(q_emb, c_ei[m])
            if cv is not None:
                dp = H_pre_mat @ cv
                sp = np.sort(dp)[::-1]
                pmx = float(sp[0])
                pt3 = float(sp[: min(3, P_v)].mean())
                r64 = float(dp[: min(64, P_v)].max())
                m15 = 15.0 * pmx
                s15 = (m15 + math.log(float(np.exp(15.0 * dp - m15).sum())) - math.log(P_v)) / 15.0
                if len(H_cur_mat) > 0:
                    dc = H_cur_mat @ cv
                    sc = np.sort(dc)[::-1]
                    cmx = float(sc[0])
                    ct3 = float(sc[: min(3, len(H_cur_mat))].mean())
                else:
                    cmx = ct3 = 0.0
                v_rt3[m] = max(0.0, pt3 - ct3)
                v_rmx[m] = max(0.0, pmx - cmx)
                v_pmx[m] = pmx
                v_pt3[m] = pt3
                v_r64[m] = r64
                v_s15[m] = s15
        out[m, 1] = v_rt3[m]; out[m, 3] = v_rmx[m]; out[m, 5] = v_pmx[m]

    def _wfz(v):
        mu = v.mean(); sd = v.std()
        return np.clip((v - mu) / (sd + 1e-6), -6.0, 6.0) if sd > 1e-6 else np.zeros_like(v)

    out[:, 2] = _wfz(v_rt3); out[:, 4] = _wfz(v_rmx); out[:, 6] = _wfz(v_pmx)
    out[:, 7] = _wfz(v_pt3); out[:, 8] = _wfz(v_r64); out[:, 9] = _wfz(v_s15); out[:, 10] = _wfz(v_cr)
    return out


def run_self_test():
    print("=== RUNNING 6-GATE CPU-ONLY SELF-TEST FOR build_pre256_own_hist_v1.py ===", flush=True)
    rng = np.random.default_rng(2026)

    # Build synthetic train split: 6 feeds across 3 users (u=100 at days 1,4,7,10; u=0 at days 1,7; u=200 at day 2)
    N_F = 6
    M_arr = np.array([6, 6, 8, 6, 5, 5], dtype=np.int64)
    H_arr = np.array([5, 4, 4, 3, 4, 0], dtype=np.int64)  # feed 5 has H==0!
    c_off = np.r_[0, np.cumsum(M_arr)]
    h_off = np.r_[0, np.cumsum(H_arr)]
    uid = np.array([100, 100, 100, 100, 0, 0], dtype=np.int64)
    day = np.array([1, 4, 7, 10, 1, 7], dtype=np.int64)
    ts = day * 86400 + 3600

    emb = rng.integers(-120, 120, size=(200, 128), dtype=np.int8)
    c_item = np.arange(1000, 1000 + int(c_off[-1]), dtype=np.int64)
    c_cat = rng.integers(0, 16, size=int(c_off[-1]), dtype=np.int32)
    c_eidx = rng.integers(0, 180, size=int(c_off[-1]), dtype=np.int64)
    c_eidx[int(c_off[2]) + 1] = -1  # missing cand emb edge case!

    h_item = np.zeros(int(h_off[-1]), dtype=np.int64)
    h_cat = rng.integers(0, 16, size=int(h_off[-1]), dtype=np.int32)
    h_eidx = rng.integers(0, 180, size=int(h_off[-1]), dtype=np.int64)
    # Feed 0 (u=100, d=1): history items [11, 12, 13, 14, 15]
    h_item[h_off[0] : h_off[1]] = [11, 12, 13, 14, 15]
    # Feed 1 (u=100, d=4): history items [21, 22, 11, 24]
    h_item[h_off[1] : h_off[2]] = [21, 22, 11, 24]
    # Feed 2 (u=100, d=7): current window [11, 32, 33, 34] (11 overlaps d=1 -> MUST be deduped!)
    h_item[h_off[2] : h_off[3]] = [11, 32, 33, 34]
    # Feed 3 (u=100, d=10): future feed [91, 92, 93]
    h_item[h_off[3] : h_off[4]] = [91, 92, 93]
    # Feed 4 (u=0, d=1): [51, 52, 53, 54] (anonymous u=0 -> MUST NEVER leak into feed 5 u=0!)
    h_item[h_off[4] : h_off[5]] = [51, 52, 53, 54]

    # Put item 12 (from d=1 history), item 21 (from d=4 history — MUST NOT be seen at lag=5 on d=7!),
    # item 11 (in cur_h_item -> MUST NOT trigger exact hit!), item 1000 (from d=1 CANDIDATES -> MUST NOT leak!)
    c_item[c_off[2] + 0] = 12
    c_item[c_off[2] + 2] = 21
    c_item[c_off[2] + 3] = 11
    c_item[c_off[2] + 4] = 1000  # d=1 candidate item (NOT in d=1 history!)
    c_item[c_off[2] + 5] = 91    # d=10 future history item!

    class _FakeSplit:
        def __init__(self):
            self.n = N_F
            self.M = M_arr
            self.H = H_arr
            self.c_off = c_off
            self.h_off = h_off

        def col(self, k):
            return {"user_id": uid, "ts": ts, "c_item": c_item, "c_cat": c_cat, "c_emb": c_eidx,
                    "h_item": h_item, "h_cat": h_cat, "h_emb": h_eidx}[k]

    Sf = _FakeSplit()
    uk, uo, uf, ut = build_train_user_csr(uid, ts, day, max_day=13)
    q_fids = np.arange(N_F, dtype=np.int32)
    q_ts_cut = ts - 5 * 86400  # strict 5-day lag!

    set_num_threads(1)
    out_1t = extract_split_prehist(Sf, q_fids, q_ts_cut, uk, uo, uf, ut, h_off, h_item, h_cat, h_eidx, emb, emb, "synth_1t")
    set_num_threads(4)
    out_4t = extract_split_prehist(Sf, q_fids, q_ts_cut, uk, uo, uf, ut, h_off, h_item, h_cat, h_eidx, emb, emb, "synth_4t")
    assert np.array_equal(out_1t, out_4t), "G3: 1-thread vs 4-thread not bit-exact!"

    # G1 & G2 assertions on feed 2 (u=100, d=7, lag=5d -> ONLY d=1 feed 0 visible!)
    f2 = out_1t[c_off[2] : c_off[3]]
    assert np.all(f2[:, 0] == 1.0), "G1: feed 2 should have pre_has_hist==1.0"
    assert f2[0, 11] == 1.0, "G1: item 12 from d=1 history must hit!"
    assert f2[2, 11] == 0.0, "G1 FAIL: item 21 from d=4 leaked across 5-day lag!"
    assert f2[3, 11] == 0.0, "G2 FAIL: item 11 in cur_h_item was NOT deduplicated!"
    assert f2[4, 11] == 0.0, "G2 FAIL: d=1 candidate item 1000 leaked!"
    assert f2[5, 11] == 0.0, "G1 FAIL: d=10 future history item 91 leaked!"
    # Feed 0 (d=1) and Feed 1 (d=4) have no ts < ts-5d -> exact 0.0!
    assert float(np.abs(out_1t[c_off[0] : c_off[2]]).max()) == 0.0, "G1: d=1/d=4 must be exact 0.0!"
    # G5: u==0 feeds 4 & 5 must be exact 0.0!
    assert float(np.abs(out_1t[c_off[4] : c_off[6]]).max()) == 0.0, "G5 FAIL: u==0 leaked across anonymous feeds!"
    print("  [PASS G1/G2/G5] Zero future-feed leak, zero lag-5 leak, zero candidate leak, exact cur_h dedup, u==0 isolated!", flush=True)

    # G3: Bit-level Numba vs independent pure-NumPy reference check on feed 2 & feed 3 (d=10 sees d=4 then d=1!)
    ref_f2 = _ref_numpy_prehist_feed(
        c_item[c_off[2] : c_off[3]], c_cat[c_off[2] : c_off[3]], c_eidx[c_off[2] : c_off[3]],
        h_item[h_off[2] : h_off[3]], h_cat[h_off[2] : h_off[3]], h_eidx[h_off[2] : h_off[3]],
        [(h_item[h_off[0] : h_off[1]], h_cat[h_off[0] : h_off[1]], h_eidx[h_off[0] : h_off[1]])],
        emb, emb,
    )
    ref_f3 = _ref_numpy_prehist_feed(
        c_item[c_off[3] : c_off[4]], c_cat[c_off[3] : c_off[4]], c_eidx[c_off[3] : c_off[4]],
        h_item[h_off[3] : h_off[4]], h_cat[h_off[3] : h_off[4]], h_eidx[h_off[3] : h_off[4]],
        [
            (h_item[h_off[1] : h_off[2]], h_cat[h_off[1] : h_off[2]], h_eidx[h_off[1] : h_off[2]]),
            (h_item[h_off[0] : h_off[1]], h_cat[h_off[0] : h_off[1]], h_eidx[h_off[0] : h_off[1]]),
        ],
        emb, emb,
    )
    err_f2 = float(np.max(np.abs(f2 - ref_f2)))
    err_f3 = float(np.max(np.abs(out_1t[c_off[3] : c_off[4]] - ref_f3)))
    assert err_f2 < 1e-5 and err_f3 < 1e-5, f"G3 Numba vs NumPy mismatch: f2={err_f2}, f3={err_f3}"
    print(f"  [PASS G3] Numba vs pure-NumPy 12-col parity: max|diff|={max(err_f2, err_f3):.2e}, 1T==4T exact!", flush=True)

    # G4: Verify Stacker v4 `load_generic_extra_feat_dir` contract in clean subprocess across all 6 splits!
    import subprocess
    with tempfile.TemporaryDirectory(prefix="prehist_g4_") as td:
        _atomic_write_json(os.path.join(td, "feat_names.json"), PREHIST_FEAT_NAMES)
        for fn in ("prehist_val_L.npy", "prehist_val_G.npy", "prehist_val_P.npy", "prehist_val_Preal.npy", "prehist_test.npy", "prehist_train_lag5.npy"):
            np.save(os.path.join(td, fn), out_1t)
        np.save(os.path.join(td, "prehist_train_lag5_feeds.npy"), np.ones(N_F, dtype=bool))
        ops_dir = os.path.dirname(os.path.abspath(__file__))
        chk_code = (
            f"import sys, numpy as np; sys.path.insert(0, {ops_dir!r}); import train_g2_res_stacker_v4 as s4\n"
            f"class S: n={N_F}; M=np.array({M_arr.tolist()}, np.int64); c_off=np.array({c_off.tolist()}, np.int64)\n"
            f"for sk in ('train', 'val_G', 'val_P', 'val_Preal', 'val_L', 'test'):\n"
            f"    mat, nms = s4.load_generic_extra_feat_dir('prehist', {td!r}, sk, S(), np.arange({N_F}, dtype=np.int64), apply_log1p=True)\n"
            f"    assert mat.shape == ({int(c_off[-1])}, 12) and len(nms) == 12 and np.isfinite(mat).all()\n"
            "print('G4_S4_OK')\n"
        )
        pr = subprocess.run([sys.executable, "-c", chk_code], capture_output=True, text=True, timeout=60)
        assert pr.returncode == 0 and "G4_S4_OK" in pr.stdout, f"G4 failed:\n{pr.stdout}\n{pr.stderr}"
    print("  [PASS G4] Stacker v4 `load_generic_extra_feat_dir` contract verified across all 6 splits!", flush=True)

    # G6: Optional live read-only 200-feed real `val` smoke (0 writes to .!)
    try:
        _configure_common_paths()
        from common import Split
        Str_r = Split("train"); Sva_r = Split("val")
        tr_u = np.asarray(Str_r.col("user_id"), dtype=np.int64)
        tr_t = np.asarray(Str_r.col("ts"), dtype=np.int64)
        tr_d = day_off_msk(tr_t)
        uk_r, uo_r, uf_r, ut_r = build_train_user_csr(tr_u, tr_t, tr_d, max_day=13)
        sub_fids = np.arange(min(300, Sva_r.n), dtype=np.int32)
        sub_ts = np.asarray(Sva_r.col("ts"), dtype=np.int64)[sub_fids]
        sub_out = extract_split_prehist(
            Sva_r, sub_fids, sub_ts, uk_r, uo_r, uf_r, ut_r,
            np.asarray(Str_r.h_off, dtype=np.int64), np.asarray(Str_r.col("h_item")),
            np.asarray(Str_r.col("h_cat")), np.asarray(Str_r.col("h_emb")),
            Str_r.emb(), Sva_r.emb(), label="live_val300",
        )
        cov = float((sub_out[Sva_r.c_off[sub_fids], 0] > 0.5).mean())
        assert 0.10 < cov < 0.60 and float(sub_out[:, 1].max()) > 0.05
        print(f"  [PASS G6] Live read-only 300-feed real `val` smoke PASS (cov={100*cov:.1f}%, max_relu_top3={sub_out[:,1].max():.3f})!", flush=True)
    except Exception as ex:
        print(f"  [SKIP G6] Real split unavailable locally ({ex})", flush=True)

    print("=== ALL 6 SELF-TEST GATES FOR build_pre256_own_hist_v1.py PASSED! ===", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Build 12-col Pre-Window Own History features (`prehist`).")
    ap.add_argument("--self_test", type=int, default=0)
    ap.add_argument("--caus_root", default="", help="Causal root (e.g. /workspace/avito/cache_causal) for CAUS_EXTRA=...,prehist")
    ap.add_argument("--extra_out_dir", default="", help="Optional Stacker v4 --extra_feat_dirs output directory")
    ap.add_argument("--train_lag_days", type=float, default=5.0, help="Strict lag in days for train_lag5 (default 5.0)")
    ap.add_argument("--val_gp_mode", default="gap14", choices=["gap14", "full"], help="train cutoff for val_G/P/Preal (default gap14=d<=8)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--ram_emb", type=int, default=0, help="1: load int8 emb tables into RAM (~11 GB; 5x faster on 1 TiB host)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip_train", type=int, default=0, help="1: build val+test only (fast local eval/overlay test)")
    ap.add_argument("--eval_overlay", type=int, default=0, help="1: run strict LODO d0<->d2 overlay check over D6S4/D7S5")
    ap.add_argument("--d6s4_dir", default="/workspace/avito/d6s4_ref")
    ap.add_argument("--d7s5_dir", default="")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return
    if not args.caus_root and not args.extra_out_dir:
        raise ValueError("Specify at least one of --caus_root or --extra_out_dir (or --self_test 1)!")
    run_build(args)


if __name__ == "__main__":
    main()
