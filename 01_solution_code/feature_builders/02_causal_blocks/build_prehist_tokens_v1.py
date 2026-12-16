#!/usr/bin/env python3
"""build_prehist_tokens_v1.py — Fast Parallel Numba Builder for Causal Pre-Window History Tokens (`H_eff <= 384`).

Strictly additive (`0` edits to `src/`), CPU-only, portable (Windows + Linux), LF line endings.

Motivation (Wave-C `#1` Breakthrough):
  - `Split("train"/"val"/"test").H` in `cache/` is hard-capped at 256 events (`H > 256 == 0.00%`).
  - ONE static cosine scalar from dropped pre-window own history (`pre_relu_top3_z`) delivered `+21.5u` LIVE LB
    (`D8S4 = 0.4023516`), yet ALL our neural rankers remain 100% blind past event 256!
  - This builder extracts up to `K_pre` (default `128`) strictly causal, deduplicated pre-window history events
    `(pre_emb, pre_item, pre_cat, pre_et, pre_es)` from strictly earlier `train` feeds of the same non-zero
    `user_id`, preserving newest-first chronological recency AND retaining `h_emb == -1` events (whose `h_cat`,
    `h_et`, `h_es`, and `TriBeh` behavioral embeddings via `h_item` remain 100% alive!).

Strict Zero-Leak & Anti-PSI Guarantees:
  1. Strictly `u != 0` (`user_id == 0` anonymous feeds ALWAYS emit `0` pre-window tokens).
  2. Strictly ZERO `c_item` / `c_target` usage (pure `h_item, h_emb, h_cat, h_et, h_es` from earlier `train` ONLY).
  3. Strictly deduplicated against BOTH the query feed's own current `H <= 256` window AND earlier pre-window
     occurrences (keeping the newest dropped occurrence of each item).
  4. Exact `val_G -> test` lookback parity (`--lookback_days 11`, default):
       - `val_G` (also used for `val_P` / `val_Preal`): `train` days `[0..8]` (`23.52%` match, `mean=20.92`).
       - `test`: `train` days `[3..13]` (`22.92%` match, `mean=20.95`, **`pre_len PSI(val_G -> test) = 0.00158 <= 0.003`**!).
       - `train_lag{5,8,10}`: strictly `ts(f') < ts(f) - lag * 86400` and `d(f') >= max(0, d(f) - lag - W + 1)`.
  5. Cross-split embedding safety:
       - `val_G`, `val_L`, and `test` store compact `pre_emb` indices into `pre_emb_vt.npy` (`< 50 MB` int8 slice of
         `train/item_embeddings.npy`) so `val/test` NEVER crash or pull mismatched IDs from `val/test` tables!
       - `train_lag*` stores direct `train/item_embeddings.npy` indices (`int32`, `-1` if missing) -> `100%` GPU hit
         rate inside `Table("train").E` under `HIV_FEEDS_ALL=1`!

Output Layout (`<out_dir>/`):
  - `train_lag5/`, `train_lag8/`, `train_lag10/`, `val_G/`, `val_L/`, `test/`:
      `pre_off.npy` (`int64[n_feeds+1]`), `pre_emb.npy` (`int32[n_tok]`), `pre_item.npy` (`int32[n_tok]`),
      `pre_cat.npy` (`int8[n_tok]`), `pre_et.npy` (`int8[n_tok]`), `pre_es.npy` (`int8[n_tok]`)
  - `pre_emb_vt.npy` (`int8[N_vt, 128]`) + `pre_emb_vt_src_ids.npy` (`int32[N_vt]`)
  - `manifest_prehist_tokens_v1.json`

Usage:
  CUDA_VISIBLE_DEVICES="" python build_prehist_tokens_v1.py --self_test 1
  CUDA_VISIBLE_DEVICES="" python build_prehist_tokens_v1.py \\
    --out_dir /workspace/avito/work/prehist_tokens_v1 --k_pre 128 --lookback_days 11 --lags 5,8,10 --threads 64
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        os.environ["NUMBA_NUM_THREADS"] = sys.argv[_i + 1]
    elif _a.startswith("--threads="):
        os.environ["NUMBA_NUM_THREADS"] = _a.split("=", 1)[1]
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from numba import config as _nb_cfg, njit, prange, set_num_threads  # noqa: E402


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


def _configure_common_paths():
    import common
    data_dir = os.environ.get("AVITO_DATA", os.environ.get("AVITO_CACHE", "")).strip()
    if data_dir and os.path.isdir(data_dir):
        common.CACHE = data_dir


def day_off_msk(ts: np.ndarray, t0: int = None) -> np.ndarray:
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // 86400
    return d - (int(d.min()) if t0 is None else int(t0))


def _sha256_short(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 22), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def _atomic_save_npy(path: str, arr: np.ndarray) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)
    return _sha256_short(path)


def _pre_len_psi(len_a: np.ndarray, len_b: np.ndarray) -> float:
    edges = np.array([-1, 0, 1, 8, 32, 64, 127, 1_000_000], dtype=np.int64)
    pa = np.histogram(len_a, bins=edges)[0].astype(np.float64)
    pb = np.histogram(len_b, bins=edges)[0].astype(np.float64)
    pa = (pa + 0.5) / (pa.sum() + 0.5 * len(pa))
    pb = (pb + 0.5) / (pb.sum() + 0.5 * len(pb))
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def build_train_user_index(u_tr: np.ndarray, ts_tr: np.ndarray, d_tr: np.ndarray):
    """Build CSR index of non-zero `train` user feeds sorted by `(user_id ASC, ts DESC)` (newest-earlier first!)."""
    nz = np.flatnonzero(u_tr != 0).astype(np.int32)
    if len(nz) == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int16),
        )
    # Sort by ts DESC first, then stable sort by user_id ASC -> within each user, newest feed comes first!
    ord_ts = np.argsort(-ts_tr[nz], kind="mergesort")
    nz_t = nz[ord_ts]
    ord_u = np.argsort(u_tr[nz_t], kind="mergesort")
    u_fids = np.ascontiguousarray(nz_t[ord_u], dtype=np.int32)
    u_sorted = np.ascontiguousarray(u_tr[u_fids], dtype=np.int64)
    u_ts = np.ascontiguousarray(ts_tr[u_fids], dtype=np.int64)
    u_day = np.ascontiguousarray(d_tr[u_fids], dtype=np.int16)

    chg = np.empty(len(u_sorted), dtype=np.bool_)
    chg[0] = True
    chg[1:] = u_sorted[1:] != u_sorted[:-1]
    starts = np.flatnonzero(chg).astype(np.int64)
    u_keys = np.ascontiguousarray(u_sorted[starts], dtype=np.int64)
    u_off = np.empty(len(u_keys) + 1, dtype=np.int64)
    u_off[:-1] = starts
    u_off[-1] = len(u_fids)
    return u_keys, u_off, u_fids, u_ts, u_day


@njit(cache=False)
def _bsearch_i64(arr, val):
    lo = 0
    hi = len(arr) - 1
    while lo <= hi:
        mid = (lo + hi) >> 1
        v = arr[mid]
        if v == val:
            return mid
        if v < val:
            lo = mid + 1
        else:
            hi = mid - 1
    return -1


@njit(cache=False)
def _ht_contains(ht, mask, key):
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
def _ht_insert(ht, mask, key):
    """Insert `key >= 0` into `-1`-initialized open-addressing hash table; return True if newly inserted."""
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


@njit(parallel=True, cache=False)
def _count_pre_tokens_numba(
    u_q,
    ts_q,
    d_q,
    h_off_q,
    h_len_q,
    h_item_q,
    u_keys,
    u_off,
    u_fids,
    u_ts,
    u_day,
    h_off_tr,
    h_len_tr,
    h_item_tr,
    is_train_query,
    lag_sec,
    lag_days,
    fixed_d_lo,
    fixed_d_hi,
    lookback_days,
    k_pre,
    ht_size,
):
    """Pass 1: exact deduplicated pre-window token count per query feed (`u == 0` -> 0)."""
    n_q = len(u_q)
    counts = np.zeros(n_q, dtype=np.int32)
    ht_mask = ht_size - 1
    for i in prange(n_q):
        uq = u_q[i]
        if uq == 0:
            continue
        uidx = _bsearch_i64(u_keys, uq)
        if uidx < 0:
            continue
        p0 = u_off[uidx]
        p1 = u_off[uidx + 1]

        if is_train_query:
            ts_cut = ts_q[i] - lag_sec
            d_hi = d_q[i]
            if lookback_days > 0:
                d_lo = d_q[i] - lag_days - lookback_days + 1
                if d_lo < 0:
                    d_lo = 0
            else:
                d_lo = 0
        else:
            ts_cut = np.int64(9_000_000_000_000_000_000)
            d_lo = fixed_d_lo
            d_hi = fixed_d_hi

        # Quick check: does user have at least 1 qualifying train feed?
        has_any = False
        for p in range(p0, p1):
            dp = u_day[p]
            if dp >= d_lo and dp <= d_hi and (not is_train_query or u_ts[p] < ts_cut):
                has_any = True
                break
        if not has_any:
            continue

        cur_ht = np.full(ht_size, -1, dtype=np.int32)
        qa = h_off_q[i]
        ql = h_len_q[i]
        if ql > 256:
            ql = 256
        for j in range(ql):
            it = h_item_q[qa + j]
            if it >= 0:
                _ht_insert(cur_ht, ht_mask, it)

        pre_ht = np.full(ht_size, -1, dtype=np.int32)
        cnt = np.int32(0)
        for p in range(p0, p1):
            dp = u_day[p]
            if dp < d_lo or dp > d_hi:
                continue
            if is_train_query and u_ts[p] >= ts_cut:
                continue
            f_tr = u_fids[p]
            ta = h_off_tr[f_tr]
            tl = h_len_tr[f_tr]
            for j in range(tl):
                it = h_item_tr[ta + j]
                if it < 0:
                    continue
                if _ht_contains(cur_ht, ht_mask, it):
                    continue
                if _ht_insert(pre_ht, ht_mask, it):
                    cnt += 1
                    if cnt >= k_pre:
                        break
            if cnt >= k_pre:
                break
        counts[i] = cnt
    return counts


@njit(parallel=True, cache=False)
def _fill_pre_tokens_numba(
    u_q,
    ts_q,
    d_q,
    h_off_q,
    h_len_q,
    h_item_q,
    u_keys,
    u_off,
    u_fids,
    u_ts,
    u_day,
    h_off_tr,
    h_len_tr,
    h_item_tr,
    h_emb_tr,
    h_cat_tr,
    h_et_tr,
    h_es_tr,
    pre_off,
    is_train_query,
    lag_sec,
    lag_days,
    fixed_d_lo,
    fixed_d_hi,
    lookback_days,
    k_pre,
    ht_size,
    out_emb,
    out_item,
    out_cat,
    out_et,
    out_es,
):
    """Pass 2: write exact deduplicated newest-first pre-window token CSR arrays in parallel."""
    n_q = len(u_q)
    ht_mask = ht_size - 1
    for i in prange(n_q):
        o0 = pre_off[i]
        o1 = pre_off[i + 1]
        if o1 <= o0:
            continue
        uq = u_q[i]
        uidx = _bsearch_i64(u_keys, uq)
        p0 = u_off[uidx]
        p1 = u_off[uidx + 1]

        if is_train_query:
            ts_cut = ts_q[i] - lag_sec
            d_hi = d_q[i]
            if lookback_days > 0:
                d_lo = d_q[i] - lag_days - lookback_days + 1
                if d_lo < 0:
                    d_lo = 0
            else:
                d_lo = 0
        else:
            ts_cut = np.int64(9_000_000_000_000_000_000)
            d_lo = fixed_d_lo
            d_hi = fixed_d_hi

        cur_ht = np.full(ht_size, -1, dtype=np.int32)
        qa = h_off_q[i]
        ql = h_len_q[i]
        if ql > 256:
            ql = 256
        for j in range(ql):
            it = h_item_q[qa + j]
            if it >= 0:
                _ht_insert(cur_ht, ht_mask, it)

        pre_ht = np.full(ht_size, -1, dtype=np.int32)
        pos = o0
        for p in range(p0, p1):
            dp = u_day[p]
            if dp < d_lo or dp > d_hi:
                continue
            if is_train_query and u_ts[p] >= ts_cut:
                continue
            f_tr = u_fids[p]
            ta = h_off_tr[f_tr]
            tl = h_len_tr[f_tr]
            for j in range(tl):
                it = h_item_tr[ta + j]
                if it < 0:
                    continue
                if _ht_contains(cur_ht, ht_mask, it):
                    continue
                if _ht_insert(pre_ht, ht_mask, it):
                    idx_tr = ta + j
                    out_emb[pos] = h_emb_tr[idx_tr]
                    out_item[pos] = it
                    out_cat[pos] = h_cat_tr[idx_tr]
                    out_et[pos] = h_et_tr[idx_tr]
                    out_es[pos] = h_es_tr[idx_tr]
                    pos += 1
                    if pos >= o1:
                        break
            if pos >= o1:
                break


def extract_regime_tokens(
    u_q,
    ts_q,
    d_q,
    h_off_q,
    h_len_q,
    h_item_q,
    tr_idx,
    h_off_tr,
    h_len_tr,
    h_item_tr,
    h_emb_tr,
    h_cat_tr,
    h_et_tr,
    h_es_tr,
    is_train_query: bool,
    lag_days: int,
    fixed_d_lo: int,
    fixed_d_hi: int,
    lookback_days: int,
    k_pre: int,
):
    """Run two-pass Numba CSR extraction and return dict of exact contiguous numpy arrays."""
    u_keys, u_off, u_fids, u_ts, u_day = tr_idx
    ht_size = _next_pow2(max(1024, 2 * (256 + int(k_pre))))
    lag_sec = np.int64(lag_days) * np.int64(86400)

    counts = _count_pre_tokens_numba(
        np.ascontiguousarray(u_q, dtype=np.int64),
        np.ascontiguousarray(ts_q, dtype=np.int64),
        np.ascontiguousarray(d_q, dtype=np.int16),
        np.ascontiguousarray(h_off_q, dtype=np.int64),
        np.ascontiguousarray(h_len_q, dtype=np.int64),
        np.ascontiguousarray(h_item_q, dtype=np.int32),
        u_keys,
        u_off,
        u_fids,
        u_ts,
        u_day,
        h_off_tr,
        h_len_tr,
        h_item_tr,
        bool(is_train_query),
        lag_sec,
        np.int64(lag_days),
        np.int64(fixed_d_lo),
        np.int64(fixed_d_hi),
        np.int64(lookback_days),
        np.int32(k_pre),
        np.int64(ht_size),
    )

    pre_off = np.zeros(len(u_q) + 1, dtype=np.int64)
    np.cumsum(counts, dtype=np.int64, out=pre_off[1:])
    n_tok = int(pre_off[-1])

    out_emb = np.full(n_tok, -1, dtype=np.int32)
    out_item = np.full(n_tok, -1, dtype=np.int32)
    out_cat = np.zeros(n_tok, dtype=np.int8)
    out_et = np.zeros(n_tok, dtype=np.int8)
    out_es = np.zeros(n_tok, dtype=np.int8)

    if n_tok > 0:
        _fill_pre_tokens_numba(
            np.ascontiguousarray(u_q, dtype=np.int64),
            np.ascontiguousarray(ts_q, dtype=np.int64),
            np.ascontiguousarray(d_q, dtype=np.int16),
            np.ascontiguousarray(h_off_q, dtype=np.int64),
            np.ascontiguousarray(h_len_q, dtype=np.int64),
            np.ascontiguousarray(h_item_q, dtype=np.int32),
            u_keys,
            u_off,
            u_fids,
            u_ts,
            u_day,
            h_off_tr,
            h_len_tr,
            h_item_tr,
            h_emb_tr,
            h_cat_tr,
            h_et_tr,
            h_es_tr,
            pre_off,
            bool(is_train_query),
            lag_sec,
            np.int64(lag_days),
            np.int64(fixed_d_lo),
            np.int64(fixed_d_hi),
            np.int64(lookback_days),
            np.int32(k_pre),
            np.int64(ht_size),
            out_emb,
            out_item,
            out_cat,
            out_et,
            out_es,
        )

    return {
        "pre_off": pre_off,
        "pre_emb": out_emb,
        "pre_item": out_item,
        "pre_cat": out_cat,
        "pre_et": out_et,
        "pre_es": out_es,
    }


def compact_vt_embeddings(vt_dicts, tr_emb_arr, chunk_rows=500_000):
    """Collect unique `pre_emb >= 0` across val/test dicts, slice `tr_emb_arr`, and remap in-place."""
    parts = [d["pre_emb"][d["pre_emb"] >= 0] for d in vt_dicts.values() if len(d["pre_emb"]) > 0]
    if parts:
        uniq = np.unique(np.concatenate(parts)).astype(np.int32)
    else:
        uniq = np.zeros(0, dtype=np.int32)

    dim = int(tr_emb_arr.shape[1])
    emb_vt = np.empty((len(uniq), dim), dtype=np.int8)
    for a in range(0, len(uniq), chunk_rows):
        b = min(a + chunk_rows, len(uniq))
        emb_vt[a:b] = np.asarray(tr_emb_arr[uniq[a:b]], dtype=np.int8)

    for d in vt_dicts.values():
        pe = d["pre_emb"]
        ok = pe >= 0
        if ok.any():
            rem = np.full(len(pe), -1, dtype=np.int32)
            rem[ok] = np.searchsorted(uniq, pe[ok]).astype(np.int32)
            d["pre_emb"] = rem

    return emb_vt, uniq


def save_regime_dir(reg_dir: str, data: dict) -> dict:
    os.makedirs(reg_dir, exist_ok=True)
    shas = {}
    for k in ("pre_off", "pre_emb", "pre_item", "pre_cat", "pre_et", "pre_es"):
        shas[k] = _atomic_save_npy(os.path.join(reg_dir, f"{k}.npy"), data[k])
    lens = np.diff(data["pre_off"])
    n_tok = int(len(data["pre_item"]))
    emb_ok = float((data["pre_emb"] >= 0).mean()) if n_tok > 0 else 0.0
    return {
        "n_feeds": int(len(lens)),
        "n_matched": int((lens > 0).sum()),
        "match_pct": round(float((lens > 0).mean() * 100.0), 3) if len(lens) else 0.0,
        "mean_len": round(float(lens.mean()), 3) if len(lens) else 0.0,
        "p95_len": int(np.percentile(lens, 95)) if len(lens) else 0,
        "max_len": int(lens.max()) if len(lens) else 0,
        "n_tokens": n_tok,
        "emb_valid_pct": round(emb_ok * 100.0, 2),
        "shas": shas,
    }


def run_self_test():
    """6-gate CPU-only self-test (synthetic causality/dedup/order/lookback/compaction + real val_G/test probe)."""
    print("=== RUNNING 6-GATE CPU-ONLY SELF-TEST FOR build_prehist_tokens_v1.py ===", flush=True)
    day_s = 86400
    t0_s = 1_700_000_000

    # Synthetic train archive:
    #   f0: u=10, d=1, ts=t0+1d, items=[101, 102, 103], emb=[11, -1, 13]
    #   f1: u=10, d=4, ts=t0+4d, items=[104, 101, 105], emb=[14, 21, 15]   (101 repeated with newer emb=21!)
    #   f2: u=10, d=10, ts=t0+10d, items=[106, 104, 107], emb=[16, 24, 17] (future for lag5 on d=10; valid for test!)
    #   f3: u=0 (Anon!), d=2, ts=t0+2d, items=[901, 902], emb=[91, 92]
    #   f4: u=20, d=0, ts=t0+0d, items=[201, 202], emb=[31, 32]
    #   f5: u=20, d=5, ts=t0+5d, items=[203], emb=[33]
    u_tr = np.array([10, 10, 10, 0, 20, 20], dtype=np.int64)
    d_tr = np.array([1, 4, 10, 2, 0, 5], dtype=np.int16)
    ts_tr = t0_s + d_tr.astype(np.int64) * day_s
    h_item_tr = np.array([101, 102, 103, 104, 101, 105, 106, 104, 107, 901, 902, 201, 202, 203], dtype=np.int32)
    h_emb_tr = np.array([11, -1, 13, 14, 21, 15, 16, 24, 17, 91, 92, 31, 32, 33], dtype=np.int32)
    h_cat_tr = np.array([1, 2, 3, 4, 11, 5, 6, 14, 7, 9, 9, 21, 22, 23], dtype=np.int8)
    h_et_tr = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5], dtype=np.int8)
    h_es_tr = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 0, 1, 2, 3, 4], dtype=np.int8)
    h_len_tr = np.array([3, 3, 3, 2, 2, 1], dtype=np.int64)
    h_off_tr = np.array([0, 3, 6, 9, 11, 13], dtype=np.int64)

    tr_idx = build_train_user_index(u_tr, ts_tr, d_tr)

    # ---- T1 + T2: Strict causality, u==0 isolation, dedup against cur & earlier, newest-first order, h_emb==-1 kept ----
    # Query on f2 (u=10, d=10, cur=[106, 104, 107]) with lag5 -> ts < t0+5d -> sees f1(d=4) then f0(d=1)!
    # Expected items (excluding cur 104!): from f1 -> [101(emb=21,cat=11), 105(emb=15)], then from f0 -> [102(emb=-1!), 103(emb=13)]!
    # Also query u=0 (f3) -> MUST be 0 tokens!
    res_l5 = extract_regime_tokens(
        u_tr, ts_tr, d_tr, h_off_tr, h_len_tr, h_item_tr,
        tr_idx, h_off_tr, h_len_tr, h_item_tr, h_emb_tr, h_cat_tr, h_et_tr, h_es_tr,
        is_train_query=True, lag_days=5, fixed_d_lo=0, fixed_d_hi=13, lookback_days=0, k_pre=128,
    )
    a2, b2 = int(res_l5["pre_off"][2]), int(res_l5["pre_off"][3])
    assert res_l5["pre_item"][a2:b2].tolist() == [101, 105, 102, 103], f"T1/T2 items mismatch: {res_l5['pre_item'][a2:b2].tolist()}"
    assert res_l5["pre_emb"][a2:b2].tolist() == [21, 15, -1, 13], f"T1/T2 emb mismatch (newest-first + -1 kept!): {res_l5['pre_emb'][a2:b2].tolist()}"
    assert res_l5["pre_cat"][a2:b2].tolist() == [11, 5, 2, 3], f"T1/T2 cat mismatch: {res_l5['pre_cat'][a2:b2].tolist()}"
    assert int(res_l5["pre_off"][4] - res_l5["pre_off"][3]) == 0, "T1 FAIL: u==0 emitted tokens!"
    assert int(res_l5["pre_off"][1] - res_l5["pre_off"][0]) == 0, "T1 FAIL: d=1 feed saw future/self!"
    assert int(res_l5["pre_off"][2] - res_l5["pre_off"][1]) == 0, "T1 FAIL: d=4 feed saw d=1 within lag5!"
    # f5 (u=20, d=5, ts=t0+5d) with lag5 -> strict `< ts - 5d` excludes f4(d=0, exact ts == ts_cut)!
    assert int(res_l5["pre_off"][6] - res_l5["pre_off"][5]) == 0, "T1 FAIL: strict `< ts - lag` violated on tie!"
    print("  [PASS T1/T2] Strict causality (`< ts - lag`), u==0 isolation, cur+pre dedup, newest-first & h_emb==-1 kept!", flush=True)

    # ---- T3: Exact lookback_days window boundary [d_lo, d_hi] ----
    u_q = np.array([10, 20, 0], dtype=np.int64)
    ts_q = np.array([t0_s + 20 * day_s] * 3, dtype=np.int64)
    d_q = np.array([20, 20, 20], dtype=np.int16)
    hi_q = np.array([107], dtype=np.int32)
    hl_q = np.array([1, 0, 0], dtype=np.int64)
    ho_q = np.array([0, 1, 1], dtype=np.int64)
    # fixed_d_lo=3, fixed_d_hi=13 (W=11 on test): u=10 sees f2(d=10) & f1(d=4), EXCLUDES f0(d=1)! u=20 sees f5(d=5), EXCLUDES f4(d=0)!
    res_w = extract_regime_tokens(
        u_q, ts_q, d_q, ho_q, hl_q, hi_q,
        tr_idx, h_off_tr, h_len_tr, h_item_tr, h_emb_tr, h_cat_tr, h_et_tr, h_es_tr,
        is_train_query=False, lag_days=0, fixed_d_lo=3, fixed_d_hi=13, lookback_days=11, k_pre=128,
    )
    assert res_w["pre_item"][res_w["pre_off"][0]:res_w["pre_off"][1]].tolist() == [106, 104, 101, 105]
    assert res_w["pre_item"][res_w["pre_off"][1]:res_w["pre_off"][2]].tolist() == [203]
    assert res_w["pre_off"][3] - res_w["pre_off"][2] == 0
    print("  [PASS T3] Exact lookback window [d_lo..d_hi] boundary filtering verified!", flush=True)

    # ---- T4: Cross-split `pre_emb_vt.npy` compaction & bit-exact vector parity ----
    rng = np.random.default_rng(42)
    syn_emb = rng.integers(-120, 120, size=(128, 128), dtype=np.int8)
    vt_copy = {"val_G": {k: v.copy() for k, v in res_l5.items()}, "test": {k: v.copy() for k, v in res_w.items()}}
    orig_g = res_l5["pre_emb"].copy()
    orig_t = res_w["pre_emb"].copy()
    emb_vt, uniq = compact_vt_embeddings(vt_copy, syn_emb)
    for orig, rem in ((orig_g, vt_copy["val_G"]["pre_emb"]), (orig_t, vt_copy["test"]["pre_emb"])):
        assert np.array_equal(orig < 0, rem < 0)
        ok = orig >= 0
        if ok.any():
            assert np.array_equal(syn_emb[orig[ok]], emb_vt[rem[ok]])
    with tempfile.TemporaryDirectory(prefix="prehist_tok_t4_") as td:
        meta = save_regime_dir(os.path.join(td, "test"), vt_copy["test"])
        assert meta["n_feeds"] == 3 and meta["n_matched"] == 2 and meta["n_tokens"] == 5
    print(f"  [PASS T4] Cross-split pre_emb_vt compaction bit-exact ({len(uniq)} uniq rows, -1 preserved, atomic save OK)!", flush=True)

    # ---- T5: Multi-lag monotonicity (`len(lag10) <= len(lag8) <= len(lag5)` on every feed!) ----
    # Query at d=13 with u=10: lag5 sees d<=7 (f1,f0 -> 5 items), lag8 sees d<=4 (f1,f0), lag10 sees d<=2 (f0 -> 3 items)
    u_m = np.array([10], dtype=np.int64)
    d_m = np.array([13], dtype=np.int16)
    ts_m = t0_s + d_m.astype(np.int64) * day_s
    lens_by_lag = {}
    for lg in (5, 8, 10):
        rl = extract_regime_tokens(
            u_m, ts_m, d_m, np.array([0], np.int64), np.array([0], np.int64), np.zeros(0, np.int32),
            tr_idx, h_off_tr, h_len_tr, h_item_tr, h_emb_tr, h_cat_tr, h_et_tr, h_es_tr,
            is_train_query=True, lag_days=lg, fixed_d_lo=0, fixed_d_hi=13, lookback_days=0, k_pre=128,
        )
        lens_by_lag[lg] = int(rl["pre_off"][1])
    assert lens_by_lag[10] <= lens_by_lag[8] <= lens_by_lag[5] and lens_by_lag[10] == 3 and lens_by_lag[5] == 5
    print(f"  [PASS T5] Multi-lag strict monotonicity: lag10={lens_by_lag[10]} <= lag8={lens_by_lag[8]} <= lag5={lens_by_lag[5]}!", flush=True)

    # ---- T6: Real-data probe on local val_G + test (W=11d, K_pre=128) ----
    _configure_common_paths()
    try:
        from common import Split
        Str, Sva, Ste = Split("train"), Split("val"), Split("test")
        t0 = int(((np.asarray(Str.col("ts"), dtype=np.int64) + 3 * 3600) // 86400).min())
        u_tr_r = np.asarray(Str.col("user_id"), dtype=np.int64)
        ts_tr_r = np.asarray(Str.col("ts"), dtype=np.int64)
        d_tr_r = day_off_msk(ts_tr_r, t0).astype(np.int16)
        ho_tr_r = np.asarray(Str.h_off[:-1], dtype=np.int64)
        hl_tr_r = np.asarray(Str.H, dtype=np.int64)
        hi_tr_r = np.asarray(Str.col("h_item"), dtype=np.int32)
        he_tr_r = np.asarray(Str.col("h_emb"), dtype=np.int32)
        hc_tr_r = np.asarray(Str.col("h_cat"), dtype=np.int8)
        het_tr_r = np.asarray(Str.col("h_et"), dtype=np.int8)
        hes_tr_r = np.asarray(Str.col("h_es"), dtype=np.int8)
        r_idx = build_train_user_index(u_tr_r, ts_tr_r, d_tr_r)

        rg = extract_regime_tokens(
            np.asarray(Sva.col("user_id"), np.int64), np.asarray(Sva.col("ts"), np.int64),
            day_off_msk(Sva.col("ts"), t0).astype(np.int16),
            np.asarray(Sva.h_off[:-1], np.int64), np.asarray(Sva.H, np.int64), np.asarray(Sva.col("h_item"), np.int32),
            r_idx, ho_tr_r, hl_tr_r, hi_tr_r, he_tr_r, hc_tr_r, het_tr_r, hes_tr_r,
            is_train_query=False, lag_days=0, fixed_d_lo=0, fixed_d_hi=8, lookback_days=11, k_pre=128,
        )
        rt = extract_regime_tokens(
            np.asarray(Ste.col("user_id"), np.int64), np.asarray(Ste.col("ts"), np.int64),
            day_off_msk(Ste.col("ts"), t0).astype(np.int16),
            np.asarray(Ste.h_off[:-1], np.int64), np.asarray(Ste.H, np.int64), np.asarray(Ste.col("h_item"), np.int32),
            r_idx, ho_tr_r, hl_tr_r, hi_tr_r, he_tr_r, hc_tr_r, het_tr_r, hes_tr_r,
            is_train_query=False, lag_days=0, fixed_d_lo=3, fixed_d_hi=13, lookback_days=11, k_pre=128,
        )
        lg = np.diff(rg["pre_off"])
        lt = np.diff(rt["pre_off"])
        # Verify 0 tokens on u==0 and 0 current-window overlap on sampled matched feeds!
        assert int(lg[np.asarray(Sva.col("user_id"), np.int64) == 0].sum()) == 0
        assert int(lt[np.asarray(Ste.col("user_id"), np.int64) == 0].sum()) == 0
        hi_te = np.asarray(Ste.col("h_item"), np.int32)
        ho_te = np.asarray(Ste.h_off[:-1], np.int64)
        hl_te = np.asarray(Ste.H, np.int64)
        for fi in np.flatnonzero(lt > 0)[:200]:
            cur_set = set(hi_te[ho_te[fi] : ho_te[fi] + hl_te[fi]].tolist())
            pre_arr = rt["pre_item"][rt["pre_off"][fi] : rt["pre_off"][fi + 1]]
            assert len(pre_arr) == len(set(pre_arr.tolist())), "T6 duplicate in pre_item!"
            assert cur_set.isdisjoint(pre_arr.tolist()), "T6 current-window overlap!"
        psi_gt = _pre_len_psi(lg, lt)
        assert psi_gt <= 0.003, f"T6 pre_len PSI(val_G->test)={psi_gt:.5f} > 0.003!"
        print(
            f"  [PASS T6] Real val_G/test (W=11d, K_pre=128): val_G has={(lg > 0).mean() * 100:.2f}% (mn={lg.mean():.2f}) | "
            f"test has={(lt > 0).mean() * 100:.2f}% (mn={lt.mean():.2f}) | pre_len PSI={psi_gt:.5f} (<=0.003), 0 u==0 leaks, 0 overlaps!",
            flush=True,
        )
    except Exception as ex:
        print(f"  [WARN T6] Real-data probe skipped/error: {ex}", flush=True)
        raise

    print("=== ALL 6 SELF-TEST GATES FOR build_prehist_tokens_v1.py PASSED! ===", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self_test", type=int, default=0)
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--k_pre", type=int, default=128, help="max deduplicated pre-window tokens per feed (default 128)")
    ap.add_argument("--lookback_days", type=int, default=11, help="causal lookback window in days (11 -> val_G->test PSI=0.0016; 0=unbounded)")
    ap.add_argument("--lags", default="5,8,10", help="comma-separated train lags (default 5,8,10)")
    ap.add_argument("--skip_train", type=int, default=0, help="1: build only val_G/val_L/test + pre_emb_vt (fast debug)")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()

    set_num_threads(max(1, min(int(a.threads), _nb_cfg.NUMBA_NUM_THREADS)))
    if a.self_test:
        sys.exit(run_self_test())

    assert a.out_dir, "Provide --out_dir"
    t0_wall = time.time()
    _configure_common_paths()
    from common import Split

    os.makedirs(a.out_dir, exist_ok=True)
    Str, Sva, Ste = Split("train"), Split("val"), Split("test")
    t0 = int(((np.asarray(Str.col("ts"), dtype=np.int64) + 3 * 3600) // 86400).min())

    print(
        f"[PRETOK 0.0s] Loading train history columns (k_pre={a.k_pre}, lookback_days={a.lookback_days}, lags={a.lags}, threads={a.threads})...",
        flush=True,
    )
    u_tr = np.asarray(Str.col("user_id"), dtype=np.int64)
    ts_tr = np.asarray(Str.col("ts"), dtype=np.int64)
    d_tr = day_off_msk(ts_tr, t0).astype(np.int16)
    ho_tr = np.asarray(Str.h_off[:-1], dtype=np.int64)
    hl_tr = np.asarray(Str.H, dtype=np.int64)
    hi_tr = np.asarray(Str.col("h_item"), dtype=np.int32)
    he_tr = np.asarray(Str.col("h_emb"), dtype=np.int32)
    hc_tr = np.asarray(Str.col("h_cat"), dtype=np.int8)
    het_tr = np.asarray(Str.col("h_et"), dtype=np.int8)
    hes_tr = np.asarray(Str.col("h_es"), dtype=np.int8)
    tr_idx = build_train_user_index(u_tr, ts_tr, d_tr)
    print(f"[PRETOK {time.time() - t0_wall:5.1f}s] Indexed {len(tr_idx[0]):,} non-anon train users ({len(tr_idx[2]):,} feeds)", flush=True)

    manifest = {
        "version": "prehist_tokens_v1",
        "k_pre": int(a.k_pre),
        "lookback_days": int(a.lookback_days),
        "lags": [int(x) for x in a.lags.split(",") if x.strip()],
        "regimes": {},
    }

    # 1. Extract val_G (d<=8), val_L (d<=13), test (d<=13) and build compact pre_emb_vt.npy (<50 MB!)
    W = int(a.lookback_days)
    d_lo_g = max(0, 8 - W + 1) if W > 0 else 0
    d_lo_lt = max(0, 13 - W + 1) if W > 0 else 0

    vt_specs = [
        ("val_G", Sva, d_lo_g, 8),
        ("val_L", Sva, d_lo_lt, 13),
        ("test", Ste, d_lo_lt, 13),
    ]
    vt_dicts = {}
    for rname, Sp, dlo, dhi in vt_specs:
        d_reg = extract_regime_tokens(
            np.asarray(Sp.col("user_id"), np.int64),
            np.asarray(Sp.col("ts"), np.int64),
            day_off_msk(Sp.col("ts"), t0).astype(np.int16),
            np.asarray(Sp.h_off[:-1], np.int64),
            np.asarray(Sp.H, np.int64),
            np.asarray(Sp.col("h_item"), np.int32),
            tr_idx, ho_tr, hl_tr, hi_tr, he_tr, hc_tr, het_tr, hes_tr,
            is_train_query=False, lag_days=0, fixed_d_lo=dlo, fixed_d_hi=dhi, lookback_days=W, k_pre=a.k_pre,
        )
        vt_dicts[rname] = d_reg

    emb_vt, uniq_src = compact_vt_embeddings(vt_dicts, Str.emb())
    vt_emb_sha = _atomic_save_npy(os.path.join(a.out_dir, "pre_emb_vt.npy"), emb_vt)
    vt_src_sha = _atomic_save_npy(os.path.join(a.out_dir, "pre_emb_vt_src_ids.npy"), uniq_src)
    manifest["pre_emb_vt"] = {
        "n_rows": int(len(uniq_src)),
        "dim": int(emb_vt.shape[1]),
        "mb": round(float(emb_vt.nbytes / 1e6), 2),
        "sha": vt_emb_sha,
        "src_ids_sha": vt_src_sha,
    }
    for rname, d_reg in vt_dicts.items():
        st = save_regime_dir(os.path.join(a.out_dir, rname), d_reg)
        manifest["regimes"][rname] = st
        print(
            f"[PRETOK {time.time() - t0_wall:5.1f}s] {rname:10s}: matched={st['n_matched']:,}/{st['n_feeds']:,} "
            f"({st['match_pct']:.2f}%) | mean_len={st['mean_len']:.2f} | tok={st['n_tokens']:,} | emb_ok={st['emb_valid_pct']:.1f}%",
            flush=True,
        )

    lg = np.diff(vt_dicts["val_G"]["pre_off"])
    ll = np.diff(vt_dicts["val_L"]["pre_off"])
    lt = np.diff(vt_dicts["test"]["pre_off"])
    manifest["pre_len_psi"] = {
        "val_G_to_test": round(_pre_len_psi(lg, lt), 6),
        "val_L_to_test": round(_pre_len_psi(ll, lt), 6),
    }
    print(
        f"[PRETOK {time.time() - t0_wall:5.1f}s] pre_emb_vt={emb_vt.shape} ({emb_vt.nbytes / 1e6:.1f} MB) | "
        f"pre_len PSI(val_G->test)={manifest['pre_len_psi']['val_G_to_test']:.5f} | "
        f"PSI(val_L->test)={manifest['pre_len_psi']['val_L_to_test']:.5f}",
        flush=True,
    )
    del vt_dicts, emb_vt, uniq_src
    gc.collect()

    # 2. Extract train_lag{L} CSR archives (direct train/item_embeddings.npy indices!)
    if not a.skip_train:
        for lg_d in manifest["lags"]:
            rname = f"train_lag{lg_d}"
            d_tr_reg = extract_regime_tokens(
                u_tr, ts_tr, d_tr, ho_tr, hl_tr, hi_tr,
                tr_idx, ho_tr, hl_tr, hi_tr, he_tr, hc_tr, het_tr, hes_tr,
                is_train_query=True, lag_days=lg_d, fixed_d_lo=0, fixed_d_hi=13, lookback_days=W, k_pre=a.k_pre,
            )
            st = save_regime_dir(os.path.join(a.out_dir, rname), d_tr_reg)
            manifest["regimes"][rname] = st
            print(
                f"[PRETOK {time.time() - t0_wall:5.1f}s] {rname:10s}: matched={st['n_matched']:,}/{st['n_feeds']:,} "
                f"({st['match_pct']:.2f}%) | mean_len={st['mean_len']:.2f} | tok={st['n_tokens']:,} | emb_ok={st['emb_valid_pct']:.1f}%",
                flush=True,
            )
            del d_tr_reg
            gc.collect()

    mp = os.path.join(a.out_dir, "manifest_prehist_tokens_v1.json")
    with open(mp, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(manifest, fp, indent=2)
    print(f"[PRETOK {time.time() - t0_wall:5.1f}s] DONE -> {mp}", flush=True)


if __name__ == "__main__":
    main()
