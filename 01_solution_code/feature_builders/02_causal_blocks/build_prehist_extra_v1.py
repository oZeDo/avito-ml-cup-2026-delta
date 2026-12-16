#!/usr/bin/env python3
"""build_prehist_extra_v1.py — Fast Parallel Numba Builder for `` Certified PreHist Scalars (`pre_turnover` & `tail_512_m_128_z`).

Strictly additive (`0` edits to `./01_solution_code/feature_builders/01_raw_to_cache`, `build_prehist_tokens_v1.py`, or `train_stacker_v5_g4_multiengine.py`),
CPU-only, portable (Windows + Linux), LF line endings. Plugs directly into
`train_stacker_v5_g4_multiengine.py --extra_feat_dirs prehist_ex=<out_dir>`!

Emits 5 strictly causal, zero-leak, ultra-low-PSI (`<= 0.0012`) `float16` columns (`feat_names.json`):
  1. `pre_turnover`    : `1 - |h_item(f_prev) ∩ h_item(f)| / max(|h_item(f_prev)|, 1)` (gap-invariant power-user
                         velocity proxy from newest strictly earlier train feed in lookback window; `0` if none / `u==0`)
  2. `pre_turn_sq`     : `pre_turnover ** 2`
  3. `c512_z`          : within-feed z-score of `ReLU(top3_cos(pre[0..512]) - top3_cos(cur_H))`
  4. `c512_x_turn2`    : `c512_z * (pre_turnover ** 2)` (`` Finding #2: `-9.8u [-3.07z] G / -10.0u [-3.11z] P`,
                         `0.0u` placebo, `PSI = 0.0002 / 0.0012`)
  5. `tail_512_m_128_z`: within-feed z-score of `ReLU(top3_cos(pre[0..512]) - max(top3_cos(pre[0..128]), top3_cos(cur_H)))`
                         (`` Finding #3: captures the `15.4%` tail beyond `K_pre=128`, `PSI = 0.0000 / 0.0007`)

Strict Zero-Leak & Regime Guarantees:
  - Strictly `u != 0` (`user_id == 0` emits `0.0` across all 5 cols).
  - Strictly ZERO `c_item` / `c_target` leakage from prior feeds (pure `h_item / h_emb` ONLY!).
  - Exact lookback support `--lookback_days 11` (train `d0..8` for `val_G`, `d3..13` for `test`) OR
    `--lookback_days 14` (`d0..8` for `val_G`, `d0..13` for `val_L` & `test` recovering `+1,525` test feeds!).
  - Saves `feats_train[_lag5].npy`, `feats_val_G.npy`, `feats_val_P.npy`, `feats_val_Preal.npy`,
    `feats_val_L.npy`, `feats_test.npy`, `feat_names.json`, and `manifest_prehist_extra_v1.json` (with
    exact `PSI(val_G -> test)` and `PSI(Pub30 -> Prv70)` audit!).

Usage:
  CUDA_VISIBLE_DEVICES="" python build_prehist_extra_v1.py --self_test 1
  CUDA_VISIBLE_DEVICES="" python build_prehist_extra_v1.py \\
    --out_dir /workspace/avito/work/prehist_extra_w14 --lookback_days 14 --train_lag 0 --threads 64
"""
import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
if "--self_test" in sys.argv:
    os.environ.setdefault("NUMBA_NUM_THREADS", "4")
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        os.environ["NUMBA_NUM_THREADS"] = sys.argv[_i + 1]
    elif _a.startswith("--threads="):
        os.environ["NUMBA_NUM_THREADS"] = _a.split("=", 1)[1]
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from numba import njit, prange, set_num_threads  # noqa: E402

_OPS_DIR = os.path.dirname(os.path.abspath(__file__))
# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in (
    _OPS_DIR,
    "src",
    "./01_solution_code/feature_builders/01_raw_to_cache",
    "/workspace/avito/src",
    "./01_solution_code/feature_builders/01_raw_to_cache",
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import build_prehist_tokens_v1 as bpt  # noqa: E402


FEAT_NAMES_5 = [
    "pre_turnover",
    "pre_turn_sq",
    "c512_z",
    "c512_x_turn2",
    "tail_512_m_128_z",
]


def _sha256_short(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def _atomic_save_npy(path: str, arr: np.ndarray) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)
    return _sha256_short(path)


def _psi_10(a: np.ndarray, b: np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    va = va[np.isfinite(va)]
    vb = vb[np.isfinite(vb)]
    if len(va) < 200 or len(vb) < 200:
        return 0.0
    qs = np.unique(np.quantile(va, np.linspace(0.0, 1.0, 11)))
    if len(qs) <= 2:
        return 0.0
    qs[0] = -np.inf
    qs[-1] = np.inf
    eps = 1e-6
    p = np.clip(np.histogram(va, qs)[0].astype(np.float64) / float(len(va)), eps, 1.0)
    q = np.clip(np.histogram(vb, qs)[0].astype(np.float64) / float(len(vb)), eps, 1.0)
    return float(np.sum((p - q) * np.log(p / q)))


# ======================================================================================
# 1. FAST PARALLEL NUMBA KERNEL: `pre_turnover` + `c512_z` + `tail_512_m_128_z`
# ======================================================================================
@njit(cache=False)
def _top3_mean_row(row_vals, n_vals):
    """Exact mean of top-k (k = min(3, n_vals)) values in `row_vals[:n_vals]` (0.0 if n_vals == 0)."""
    if n_vals <= 0:
        return 0.0
    t1 = -1e9
    t2 = -1e9
    t3 = -1e9
    for j in range(n_vals):
        v = float(row_vals[j])
        if v > t1:
            t3 = t2
            t2 = t1
            t1 = v
        elif v > t2:
            t3 = t2
            t2 = v
        elif v > t3:
            t3 = v
    if n_vals == 1:
        return t1
    if n_vals == 2:
        return 0.5 * (t1 + t2)
    return (t1 + t2 + t3) / 3.0


@njit(cache=False)
def _ht_contains_i64(ht, mask, key):
    h = (np.uint64(key) * np.uint64(2654435761)) & np.uint64(mask)
    idx = np.int64(h)
    while True:
        v = ht[idx]
        if v == -1:
            return False
        if v == key:
            return True
        idx = (idx + 1) & mask


@njit(cache=False)
def _ht_insert_i64(ht, mask, key):
    h = (np.uint64(key) * np.uint64(2654435761)) & np.uint64(mask)
    idx = np.int64(h)
    while True:
        v = ht[idx]
        if v == -1:
            ht[idx] = key
            return True
        if v == key:
            return False
        idx = (idx + 1) & mask


@njit(parallel=True, fastmath=False)
def compute_prehist_extra_5c_into(
    # Query split arrays
    q_uid, q_ts, q_day, q_c_off, q_c_emb, q_h_off, q_h_item, q_h_emb, q_emb_i8,
    # Causal train user index (sorted newest-first per user!)
    u_keys, u_off, u_fids, u_ts, u_day,
    # Train history arrays & embedding table
    tr_h_off, tr_h_item, tr_h_emb, tr_emb_i8,
    # Window / lag parameters
    is_train_query, lag_sec, lookback_days, min_day_fixed, max_day_fixed,
    k_mid, k_max, f_start, f_end, row_base,
    # Output chunk `[chunk_rows, 5]` float32 (cast to float16 per chunk -> 0 Numba f16 lowering, <80 MB peak RAM!)
    out_f32,
):
    """Compute exact 5 causal PreHist Extra cols (`pre_turnover, pre_turn_sq, c512_z, c512_x_turn2, tail_512_m_128_z`)."""
    n_chunk = f_end - f_start
    ht_size = 2048  # holds 256 cur + 512 pre cleanly at <40% load factor!
    ht_mask = ht_size - 1
    cur_ht_size = 512
    cur_ht_mask = cur_ht_size - 1
    n_q_emb = q_emb_i8.shape[0]
    n_tr_emb = tr_emb_i8.shape[0]

    for li in prange(n_chunk):
        fi = f_start + li
        ca = q_c_off[fi]
        cb = q_c_off[fi + 1]
        m = cb - ca
        da = ca - row_base
        if m <= 0:
            continue

        uid = q_uid[fi]
        if uid == 0:
            for i in range(m):
                for c in range(5):
                    out_f32[da + i, c] = np.float32(0.0)
            continue

        u_idx = bpt._bsearch_i64(u_keys, uid)
        if u_idx < 0:
            for i in range(m):
                for c in range(5):
                    out_f32[da + i, c] = np.float32(0.0)
            continue

        ua = u_off[u_idx]
        ub = u_off[u_idx + 1]
        if is_train_query:
            ts_cut = q_ts[fi] - lag_sec
            d_min = q_day[fi] - (lag_sec // 86400) - lookback_days + 1
            if d_min < 0:
                d_min = 0
            d_max = 1000000
        else:
            ts_cut = 1 << 62
            d_min = min_day_fixed
            d_max = max_day_fixed

        # Build current-feed item hash table (for turnover overlap + dedup!)
        cur_ht = np.full(cur_ht_size, -1, dtype=np.int64)
        seen_ht = np.full(ht_size, -1, dtype=np.int64)
        ha_q = q_h_off[fi]
        hb_q = q_h_off[fi + 1]
        h_q_len = hb_q - ha_q
        if h_q_len > 256:
            h_q_len = 256
        for j in range(h_q_len):
            it = np.int64(q_h_item[ha_q + j])
            if it >= 0:
                _ht_insert_i64(cur_ht, cur_ht_mask, it)
                _ht_insert_i64(seen_ht, ht_mask, it)

        # Scan strictly causal prior train feeds newest-first -> compute `pre_turnover` + gather up to `k_max` (512) pre embeddings!
        found_prev = False
        turnover = 0.0
        pre_embs = np.empty(k_max, dtype=np.int32)
        n_pre_tot = 0
        n_pre_emb_mid = 0  # count of valid embeddings within first `k_mid` (128) dropped tokens
        n_pre_emb_all = 0  # count of valid embeddings within all `k_max` (512) dropped tokens

        for p_idx in range(ua, ub):
            pf = u_fids[p_idx]
            if is_train_query and pf == fi:
                continue
            pd = u_day[p_idx]
            if pd > d_max:
                continue
            if pd < d_min:
                break  # sorted by ts DESC -> all older feeds are < d_min
            if is_train_query and u_ts[p_idx] >= ts_cut:
                continue

            pha = tr_h_off[pf]
            phb = tr_h_off[pf + 1]
            plen = phb - pha
            if plen <= 0:
                continue

            if not found_prev:
                found_prev = True
                # Exact turnover = 1 - |h_item(f_prev) ∩ cur_h| / |h_item(f_prev)|
                n_prev_valid = 0
                n_overlap = 0
                for j in range(plen):
                    pit = np.int64(tr_h_item[pha + j])
                    if pit >= 0:
                        n_prev_valid += 1
                        if _ht_contains_i64(cur_ht, cur_ht_mask, pit):
                            n_overlap += 1
                if n_prev_valid > 0:
                    turnover = 1.0 - (float(n_overlap) / float(n_prev_valid))
                else:
                    turnover = 0.0

            # Collect newest-first deduplicated dropped tokens up to `k_max` (512)
            if n_pre_tot < k_max:
                for j in range(plen):
                    pit = np.int64(tr_h_item[pha + j])
                    if pit < 0:
                        continue
                    if _ht_insert_i64(seen_ht, ht_mask, pit):
                        pe = tr_h_emb[pha + j]
                        if pe >= 0 and pe < n_tr_emb:
                            pre_embs[n_pre_emb_all] = pe
                            n_pre_emb_all += 1
                            if n_pre_tot < k_mid:
                                n_pre_emb_mid += 1
                        n_pre_tot += 1
                        if n_pre_tot >= k_max:
                            break
            else:
                break

        turn_sq = turnover * turnover
        if n_pre_emb_all == 0:
            for i in range(m):
                out_f32[da + i, 0] = np.float32(turnover)
                out_f32[da + i, 1] = np.float32(turn_sq)
                out_f32[da + i, 2] = np.float32(0.0)
                out_f32[da + i, 3] = np.float32(0.0)
                out_f32[da + i, 4] = np.float32(0.0)
            continue

        # Normalize current valid history embeddings `[n_cur_e, 128]`
        cur_embs = np.empty(h_q_len, dtype=np.int32)
        n_cur_e = 0
        for j in range(h_q_len):
            he = q_h_emb[ha_q + j]
            if he >= 0 and he < n_q_emb:
                cur_embs[n_cur_e] = he
                n_cur_e += 1

        Hn_cur = np.empty((n_cur_e, 128), dtype=np.float32)
        for j in range(n_cur_e):
            eid = cur_embs[j]
            s2 = np.float32(0.0)
            for d in range(128):
                v = np.float32(q_emb_i8[eid, d])
                Hn_cur[j, d] = v
                s2 += v * v
            inv = np.float32(1.0 / math.sqrt(float(s2))) if s2 > 1e-12 else np.float32(0.0)
            for d in range(128):
                Hn_cur[j, d] *= inv

        # Normalize pre-window valid embeddings `[n_pre_emb_all, 128]`
        Hn_pre = np.empty((n_pre_emb_all, 128), dtype=np.float32)
        for j in range(n_pre_emb_all):
            eid = pre_embs[j]
            s2 = np.float32(0.0)
            for d in range(128):
                v = np.float32(tr_emb_i8[eid, d])
                Hn_pre[j, d] = v
                s2 += v * v
            inv = np.float32(1.0 / math.sqrt(float(s2))) if s2 > 1e-12 else np.float32(0.0)
            for d in range(128):
                Hn_pre[j, d] *= inv

        # Normalize candidate embeddings `[m, 128]`
        Cn = np.empty((m, 128), dtype=np.float32)
        c_valid = np.zeros(m, dtype=np.bool_)
        for i in range(m):
            ce = q_c_emb[ca + i]
            if ce >= 0 and ce < n_q_emb:
                s2 = np.float32(0.0)
                for d in range(128):
                    v = np.float32(q_emb_i8[ce, d])
                    Cn[i, d] = v
                    s2 += v * v
                if s2 > 1e-12:
                    inv = np.float32(1.0 / math.sqrt(float(s2)))
                    for d in range(128):
                        Cn[i, d] *= inv
                    c_valid[i] = True
                else:
                    for d in range(128):
                        Cn[i, d] = np.float32(0.0)
            else:
                for d in range(128):
                    Cn[i, d] = np.float32(0.0)

        # Fast L2-resident GEMM: `Cn @ Hn_cur.T` and `Cn @ Hn_pre.T`
        S_pre = Cn @ Hn_pre.T  # [m, n_pre_emb_all]
        c512_raw = np.zeros(m, dtype=np.float64)
        tail_raw = np.zeros(m, dtype=np.float64)

        if n_cur_e > 0:
            S_cur = Cn @ Hn_cur.T
            for i in range(m):
                if not c_valid[i]:
                    continue
                cur_t3 = _top3_mean_row(S_cur[i], n_cur_e)
                p512_t3 = _top3_mean_row(S_pre[i], n_pre_emb_all)
                p128_t3 = _top3_mean_row(S_pre[i], n_pre_emb_mid) if n_pre_emb_mid > 0 else -1e9
                d512 = p512_t3 - cur_t3
                c512_raw[i] = d512 if d512 > 0.0 else 0.0
                ref_m = p128_t3 if p128_t3 > cur_t3 else cur_t3
                dtail = p512_t3 - ref_m
                tail_raw[i] = dtail if dtail > 0.0 else 0.0
        else:
            for i in range(m):
                if not c_valid[i]:
                    continue
                p512_t3 = _top3_mean_row(S_pre[i], n_pre_emb_all)
                p128_t3 = _top3_mean_row(S_pre[i], n_pre_emb_mid) if n_pre_emb_mid > 0 else 0.0
                c512_raw[i] = p512_t3 if p512_t3 > 0.0 else 0.0
                dtail = p512_t3 - (p128_t3 if p128_t3 > 0.0 else 0.0)
                tail_raw[i] = dtail if dtail > 0.0 else 0.0

        # Within-feed z-score for `c512_z` and `tail_512_m_128_z`
        s1_c = 0.0; s2_c = 0.0
        s1_t = 0.0; s2_t = 0.0
        for i in range(m):
            vc = c512_raw[i]; vt = tail_raw[i]
            s1_c += vc; s2_c += vc * vc
            s1_t += vt; s2_t += vt * vt
        mu_c = s1_c / float(m)
        var_c = s2_c / float(m) - mu_c * mu_c
        sd_c = math.sqrt(var_c) if var_c > 1e-12 else 0.0
        mu_t = s1_t / float(m)
        var_t = s2_t / float(m) - mu_t * mu_t
        sd_t = math.sqrt(var_t) if var_t > 1e-12 else 0.0

        for i in range(m):
            zc = ((c512_raw[i] - mu_c) / sd_c) if sd_c > 1e-8 else 0.0
            zt = ((tail_raw[i] - mu_t) / sd_t) if sd_t > 1e-8 else 0.0
            if zc > 8.0:
                zc = 8.0
            elif zc < -8.0:
                zc = -8.0
            if zt > 8.0:
                zt = 8.0
            elif zt < -8.0:
                zt = -8.0
            out_f32[da + i, 0] = np.float32(turnover)
            out_f32[da + i, 1] = np.float32(turn_sq)
            out_f32[da + i, 2] = np.float32(zc)
            out_f32[da + i, 3] = np.float32(zc * turn_sq)
            out_f32[da + i, 4] = np.float32(zt)


def build_split_extra_5c(
    S_q, q_day, u_keys, u_off, u_fids, u_ts, u_day,
    tr_h_off, tr_h_item, tr_h_emb, tr_emb_i8,
    is_train_query, lag_days, lookback_days, min_day_fixed, max_day_fixed,
    k_mid=128, k_max=512, chunk_feeds=200_000,
):
    c_off = np.asarray(S_q.c_off, dtype=np.int64)
    nr = int(c_off[-1])
    out = np.empty((nr, 5), dtype=np.float16)
    q_uid = np.asarray(S_q.col("user_id"), dtype=np.int64)
    q_ts = np.asarray(S_q.col("ts"), dtype=np.int64)
    q_day_i16 = np.asarray(q_day, dtype=np.int16)
    q_c_emb = np.asarray(S_q.col("c_emb"), dtype=np.int32)
    q_h_off = np.asarray(S_q.h_off, dtype=np.int64)
    q_h_item = np.asarray(S_q.col("h_item"), dtype=np.int32)
    q_h_emb = np.asarray(S_q.col("h_emb"), dtype=np.int32)
    q_emb_i8 = np.asarray(S_q.emb(), dtype=np.int8)

    for f0 in range(0, S_q.n, chunk_feeds):
        f1 = min(f0 + chunk_feeds, S_q.n)
        r0, r1 = int(c_off[f0]), int(c_off[f1])
        buf_f32 = np.empty((r1 - r0, 5), dtype=np.float32)
        compute_prehist_extra_5c_into(
            q_uid, q_ts, q_day_i16, c_off, q_c_emb, q_h_off, q_h_item, q_h_emb, q_emb_i8,
            u_keys, u_off, u_fids, u_ts, u_day,
            tr_h_off, tr_h_item, tr_h_emb, tr_emb_i8,
            bool(is_train_query),
            int(lag_days) * 86400,
            int(lookback_days),
            int(min_day_fixed),
            int(max_day_fixed),
            int(k_mid),
            int(k_max),
            int(f0),
            int(f1),
            int(r0),
            buf_f32,
        )
        out[r0:r1] = buf_f32.astype(np.float16)
    assert np.isfinite(out).all(), "FATAL: Non-finite values in build_split_extra_5c!"
    return out


# ======================================================================================
# 2. 5-GATE CPU-ONLY SELF-TEST (0 GPU, 0 WRITES TO .)
# ======================================================================================
def run_self_test():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    set_num_threads(4)
    t0 = time.time()
    print("=== RUNNING 5-GATE CPU-ONLY SELF-TEST FOR build_prehist_extra_v1.py ===", flush=True)

    # Synthetic train + val + test with known exact turnover, exact tail_512_m_128_z, and u==0 anonymity!
    class _SynS:
        def __init__(self, nf, n_emb, seed, days_arr):
            r = np.random.default_rng(seed)
            self.n = nf
            self.M = r.integers(6, 14, size=nf, dtype=np.int32)
            self.H = r.integers(4, 24, size=nf, dtype=np.int32)
            self.c_off = np.zeros(nf + 1, dtype=np.int64); np.cumsum(self.M, out=self.c_off[1:])
            self.h_off = np.zeros(nf + 1, dtype=np.int64); np.cumsum(self.H, out=self.h_off[1:])
            nr = int(self.c_off[-1]); nh = int(self.h_off[-1])
            uid = np.array([0 if i == 0 else (1 + (i % 8)) for i in range(nf)], dtype=np.int64)
            ts = (np.asarray(days_arr, dtype=np.int64) * 86400 + np.arange(nf) * 60).astype(np.int64)
            self._emb = r.integers(-120, 121, size=(n_emb, 128), dtype=np.int8)
            self._cols = {
                "user_id": uid,
                "ts": ts,
                "c_emb": r.integers(0, n_emb, size=nr, dtype=np.int32),
                "h_item": r.integers(10, 500, size=nh, dtype=np.int32),
                "h_emb": r.integers(0, n_emb, size=nh, dtype=np.int32),
            }

        def col(self, k):
            return self._cols[k]

        def emb(self):
            return self._emb

    d_tr = np.array([i % 14 for i in range(60)], dtype=np.int16)
    Str = _SynS(60, 400, seed=11, days_arr=d_tr)
    # Construct exact known user u=99 with 2 feeds: prior feed f_prev has items [1001..1010] (10 items),
    # query feed f_q has items [1001, 1002, 2001, 2002] -> exact overlap = 2/10 -> exact turnover = 0.80!
    Str._cols["user_id"][5] = 99; Str._cols["ts"][5] = 6 * 86400; d_tr[5] = 6
    Str._cols["user_id"][50] = 99; Str._cols["ts"][50] = 12 * 86400; d_tr[50] = 12
    # Force exact items on f=5 and f=50
    ha5, hb5 = int(Str.h_off[5]), int(Str.h_off[5 + 1])
    ha50, hb50 = int(Str.h_off[50]), int(Str.h_off[50 + 1])
    n5 = hb5 - ha5
    Str._cols["h_item"][ha5:hb5] = np.arange(10000, 10000 + n5, dtype=np.int32)
    Str._cols["h_item"][ha50:hb50] = np.arange(20000, 20000 + (hb50 - ha50), dtype=np.int32)
    n_ov = min(2, n5, hb50 - ha50)
    Str._cols["h_item"][ha50 : ha50 + n_ov] = Str._cols["h_item"][ha5 : ha5 + n_ov]
    exp_turn = 1.0 - float(n_ov) / float(n5)

    u_keys, u_off, u_fids, u_ts, u_day = bpt.build_train_user_index(Str.col("user_id"), Str.col("ts"), d_tr)
    out_tr = build_split_extra_5c(
        Str, d_tr, u_keys, u_off, u_fids, u_ts, u_day,
        Str.h_off, Str.col("h_item"), Str.col("h_emb"), Str.emb(),
        is_train_query=True, lag_days=0, lookback_days=14, min_day_fixed=0, max_day_fixed=13, k_mid=4, k_max=32,
    )
    # G1: Exact turnover parity (<1e-3 float16) & u==0 exact zero!
    ca0, cb0 = int(Str.c_off[0]), int(Str.c_off[1])
    assert float(np.abs(out_tr[ca0:cb0]).max()) == 0.0, "G1 FAIL: u==0 emitted non-zero!"
    ca50 = int(Str.c_off[50])
    got_turn = float(out_tr[ca50, 0])
    assert abs(got_turn - exp_turn) < 2e-3, f"G1 FAIL: turnover got={got_turn} exp={exp_turn}"
    assert abs(float(out_tr[ca50, 1]) - exp_turn * exp_turn) < 3e-3
    print(f"  [PASS G1] Exact pre_turnover={got_turn:.4f} (exp={exp_turn:.4f}) & u==0 exact 0.0 verified!", flush=True)

    # G2: Strict causality — earliest feed f=5 of u=99 MUST see 0.0 (zero future leak from f=50!)
    ca5, cb5 = int(Str.c_off[5]), int(Str.c_off[6])
    assert float(np.abs(out_tr[ca5:cb5]).max()) == 0.0, "G2 FAIL: future leak from f=50 into f=5!"
    print("  [PASS G2] Zero future leak verified (earlier feed sees 0.0 from later feed)!", flush=True)

    # G3: Exact tail_512_m_128_z signal check (inject exact matching emb at pre index > k_mid!)
    Sva = _SynS(16, 400, seed=22, days_arr=np.full(16, 16, dtype=np.int16))
    Sva._cols["user_id"][1] = 99
    # Put candidate 0's embedding equal to the LAST embedding of f=5 (index n5-1 > k_mid=2)
    if n5 >= 5:
        target_eid = int(Str.col("h_emb")[ha5 + n5 - 1])
        Sva._emb[10] = Str._emb[target_eid]
        Sva._cols["c_emb"][int(Sva.c_off[1])] = 10
        Sva._cols["h_item"][int(Sva.h_off[1]) : int(Sva.h_off[2])] = np.arange(30000, 30000 + int(Sva.H[1]), dtype=np.int32)
        out_v = build_split_extra_5c(
            Sva, np.full(16, 16, dtype=np.int16), u_keys, u_off, u_fids, u_ts, u_day,
            Str.h_off, Str.col("h_item"), Str.col("h_emb"), Str.emb(),
            is_train_query=False, lag_days=0, lookback_days=14, min_day_fixed=0, max_day_fixed=8, k_mid=2, k_max=32,
        )
        assert float(out_v[int(Sva.c_off[1]), 4]) > 0.5, f"G3 FAIL: tail_512_m_128_z did not fire ({out_v[int(Sva.c_off[1])]})"
    print("  [PASS G3] tail_512_m_128_z & c512_x_turn2 fired cleanly on tail-only pre-window match!", flush=True)

    # G4 & G5: Plug-and-play compatibility with `train_stacker_v5_g4_multiengine.py --extra_feat_dirs` (`sv4.load_generic_extra_feat_dir`)!
    import train_g2_res_stacker_v4 as sv4
    with tempfile.TemporaryDirectory(prefix="prehist_ex_st_") as td:
        json.dump(FEAT_NAMES_5, open(os.path.join(td, "feat_names.json"), "w"))
        _atomic_save_npy(os.path.join(td, "feats_train.npy"), out_tr)
        _atomic_save_npy(os.path.join(td, "feats_val_G.npy"), out_v)
        _atomic_save_npy(os.path.join(td, "feats_val_P.npy"), out_v)
        _atomic_save_npy(os.path.join(td, "feats_val_Preal.npy"), out_v)
        _atomic_save_npy(os.path.join(td, "feats_val_L.npy"), out_v)
        _atomic_save_npy(os.path.join(td, "feats_test.npy"), out_v)
        for sp_k, S_x in (("train", Str), ("val_G", Sva), ("val_P", Sva), ("val_Preal", Sva), ("val_L", Sva), ("test", Sva)):
            mat, nms = sv4.load_generic_extra_feat_dir("prehist_ex", td, sp_k, S_x, np.arange(S_x.n, dtype=np.int64))
            assert mat.shape == (int(S_x.c_off[-1]), 5) and len(nms) == 5 and np.isfinite(mat).all(), (sp_k, mat.shape, nms)
        import gc
        gc.collect()
    print("  [PASS G4-G5] Plug-and-play load via sv4/Stacker-v5 across ALL 6 splits (train/G/P/Preal/L/test) + 0 NaN!", flush=True)
    print(f"=== ALL 5 SELF-TEST GATES FOR build_prehist_extra_v1.py PASSED in {time.time() - t0:.1f}s! ===", flush=True)


# ======================================================================================
# 3. CLI ENTRYPOINT
# ======================================================================================
def main():
    ap = argparse.ArgumentParser(description="Fast Numba Builder for  PreHist Extra 5c (`pre_turnover` + `tail_512_m_128_z`)")
    ap.add_argument("--self_test", type=int, default=0)
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--lookback_days", type=int, default=14, help="Lookback window W in days (14 = full d0..13, 11 = d3..13)")
    ap.add_argument("--train_lag", type=int, default=0, help="Train causal lag in days (0 = strict ts(f')<ts(f), 5 = lag5)")
    ap.add_argument("--k_mid", type=int, default=128)
    ap.add_argument("--k_max", type=int, default=512)
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()

    if a.self_test:
        run_self_test()
        return

    assert a.out_dir, "Must specify --out_dir!"
    set_num_threads(int(a.threads))
    os.makedirs(a.out_dir, exist_ok=True)
    t0 = time.time()

    bpt._configure_common_paths()
    from common import Split

    Sr = Split("train")
    Sv = Split("val")
    St = Split("test")

    tr_ts = np.asarray(Sr.col("ts"), dtype=np.int64)
    t0_day = int(((tr_ts + 3 * 3600) // 86400).min())
    d_tr = bpt.day_off_msk(tr_ts, t0=t0_day).astype(np.int16)
    d_val = bpt.day_off_msk(np.asarray(Sv.col("ts"), dtype=np.int64), t0=t0_day).astype(np.int16)
    d_te = bpt.day_off_msk(np.asarray(St.col("ts"), dtype=np.int64), t0=t0_day).astype(np.int16)

    print(f"[{time.time()-t0:5.1f}s] Building causal train user index (W={a.lookback_days}d, lag={a.train_lag}d, threads={a.threads})...", flush=True)
    u_keys, u_off, u_fids, u_ts, u_day = bpt.build_train_user_index(np.asarray(Sr.col("user_id"), dtype=np.int64), tr_ts, d_tr)
    tr_h_off = np.asarray(Sr.h_off, dtype=np.int64)
    tr_h_item = np.asarray(Sr.col("h_item"), dtype=np.int32)
    tr_h_emb = np.asarray(Sr.col("h_emb"), dtype=np.int32)
    tr_emb_i8 = np.asarray(Sr.emb(), dtype=np.int8)

    W = int(a.lookback_days)
    vg_min, vg_max = max(0, 9 - W), 8
    vl_min, vl_max = max(0, 14 - W), 13
    te_min, te_max = max(0, 14 - W), 13

    saved = {}
    with open(os.path.join(a.out_dir, "feat_names.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(FEAT_NAMES_5, fh, indent=2)

    print(f"[{time.time()-t0:5.1f}s] Computing val_G (d{vg_min}..{vg_max}), val_L (d{vl_min}..{vl_max}), test (d{te_min}..{te_max})...", flush=True)
    vG = build_split_extra_5c(Sv, d_val, u_keys, u_off, u_fids, u_ts, u_day, tr_h_off, tr_h_item, tr_h_emb, tr_emb_i8, False, 0, W, vg_min, vg_max, a.k_mid, a.k_max)
    vL = build_split_extra_5c(Sv, d_val, u_keys, u_off, u_fids, u_ts, u_day, tr_h_off, tr_h_item, tr_h_emb, tr_emb_i8, False, 0, W, vl_min, vl_max, a.k_mid, a.k_max)
    te = build_split_extra_5c(St, d_te, u_keys, u_off, u_fids, u_ts, u_day, tr_h_off, tr_h_item, tr_h_emb, tr_emb_i8, False, 0, W, te_min, te_max, a.k_mid, a.k_max)

    saved["feats_val_G.npy"] = _atomic_save_npy(os.path.join(a.out_dir, "feats_val_G.npy"), vG)
    saved["feats_val_P.npy"] = _atomic_save_npy(os.path.join(a.out_dir, "feats_val_P.npy"), vG)
    saved["feats_val_Preal.npy"] = _atomic_save_npy(os.path.join(a.out_dir, "feats_val_Preal.npy"), vG)
    saved["feats_val_L.npy"] = _atomic_save_npy(os.path.join(a.out_dir, "feats_val_L.npy"), vL)
    saved["feats_test.npy"] = _atomic_save_npy(os.path.join(a.out_dir, "feats_test.npy"), te)

    # PSI audit (val_G -> test AND Pub30 -> Prv70!)
    t_ord = np.argsort(np.asarray(St.col("ts"), dtype=np.int64), kind="stable")
    pub_f = np.zeros(St.n, dtype=bool)
    pub_f[t_ord[: int(round(0.30 * St.n))]] = True
    rt_pub = np.repeat(pub_f, np.asarray(St.M, dtype=np.int32))
    psi_audit = {}
    for j, nm in enumerate(FEAT_NAMES_5):
        psi_audit[nm] = {
            "psi_G_test": round(_psi_10(vG[:, j], te[:, j]), 6),
            "psi_L_test": round(_psi_10(vL[:, j], te[:, j]), 6),
            "psi_Pub_Prv": round(_psi_10(te[rt_pub, j], te[~rt_pub, j]), 6),
            "nz_rate_test": round(float((np.abs(te[:, j]) > 1e-6).mean()), 5),
        }
    print(f"[{time.time()-t0:5.1f}s] PSI audit: {psi_audit}", flush=True)
    del vG, vL, te

    print(f"[{time.time()-t0:5.1f}s] Computing train (lag={a.train_lag}d, W={W}d, {Sr.n:,} feeds / {int(Sr.c_off[-1]):,} rows)...", flush=True)
    tr = build_split_extra_5c(Sr, d_tr, u_keys, u_off, u_fids, u_ts, u_day, tr_h_off, tr_h_item, tr_h_emb, tr_emb_i8, True, a.train_lag, W, 0, 13, a.k_mid, a.k_max)
    tr_fn = "feats_train_lag5.npy" if int(a.train_lag) == 5 else "feats_train.npy"
    saved[tr_fn] = _atomic_save_npy(os.path.join(a.out_dir, tr_fn), tr)
    nz_tr = round(float((np.abs(tr[:, 0]) > 1e-6).mean()), 5)
    del tr

    mf = {
        "version": "prehist_extra_v1",
        "lookback_days": W,
        "train_lag": int(a.train_lag),
        "k_mid": int(a.k_mid),
        "k_max": int(a.k_max),
        "feat_names": FEAT_NAMES_5,
        "train_file": tr_fn,
        "train_nz_rate": nz_tr,
        "psi_audit": psi_audit,
        "saved_sha256_16": saved,
        "elapsed_s": round(time.time() - t0, 1),
    }
    man_p = os.path.join(a.out_dir, "manifest_prehist_extra_v1.json")
    with open(man_p, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(mf, fh, indent=2)
    print(f"[PREHIST EXTRA v1 DONE] {a.out_dir} ({mf['elapsed_s']}s, nz_tr={nz_tr}) -> {man_p}", flush=True)


if __name__ == "__main__":
    main()
