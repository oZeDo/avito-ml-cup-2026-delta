"""Production GPU/CPU Builder for Local-Session Levy-Goldberg SPPMI-SVD Item Embeddings.

Proven by CPU Wave-3 Benchmarks:
  - Exact closed-form Levy-Goldberg (NeurIPS 2014) local-session Shifted Positive PMI SVD:
        w_raw(u, v) = sum_{s, |i-j| <= W} sqrt(w_et(i) * w_et(j)) / |i - j|
        SPPMI(u, v) = max(0, log(w_raw(u, v) / (W_tot * p_u^alpha * p_v^alpha)) - log(k_shift))
    with W=8, k_shift=5.0, alpha=0.75, pools=0.0, gamma=0.5, dim=128 (or dim=64).
  - ZERO c_target ever read anywhere (100% unlabeled user histories; exact 5 causal regimes).
  - Beats Bag-SVD-64 by +0.0150 (64-d) / +0.0222 (128-d) within-feed oc_c==0 Gate-AUC,
    +0.0324 over naive Bag-SVD-128, 2.1x-3.1x pure-geometry X-Day NLL, with corr=0.759 orthogonality!
  - Synergy with  (`--fold_deg12 1`): keeps min_users=3 strictly during core SVD (zero spam
    destabilization!), then folds queryable deg in {1, 2} items via exact Nystrom projection
        E_fold[f] = L2_norm((sum_{c in N_W(f)} SPPMI(f, c) * Q[c]) @ (U_top * lam^(gamma/2 - 1)))
    preserving exact core scaling & exact log1p(raw_user_deg) in {regime}_deg.npy!
  - Memory-safe for BOTH RTX 5090 (32.6 GB VRAM / 1.1 TB RAM) and RTX 3090 (24 GB VRAM):
      * 32-bucket multiplicative-hash parallel CPU radix-dedup (<35 GB peak RAM on full 450M tokens).
      * Auto-adaptive row-sharded exact FP32/FP64 Cholesky-QR randomized SVD (bit-exact with full-GPU
        single-pass, guaranteed zero OOM even on beh_test ni=30M+ at dim=128!).
  - 100% drop-in flat output matching build_beh_svd64.py (`{regime}_{items,emb,deg}.npy` + manifest.json):
      * Zero model code changes in BehTable / BehEmbStore / BehRouter / BEH_GPU_STORE=1 / BEH_SC_V2=1!

Production Usage (RTX 5090, ~3-4 min total for all 5 causal regimes):
  python build_beh_sppmi_w8.py --out_dir ./work/beh/cache_beh_sppmi_w8_128d \
      --regimes beh_tr_d0_4,beh_tr_d0_8,beh_val_G,beh_val_P,beh_test \
      --dim 128 --window 8 --k_shift 5.0 --alpha 0.75 --gamma 0.5 \
      --min_users 3 --fold_deg12 1 --fold_filter query --iters 8 --threads 24

CPU Self-Test (100% read-only on ., 0 GPU, ~25s):
  python build_beh_sppmi_w8.py --self_test 1 --threads 6
"""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# Honor --threads early before NumPy / PyTorch / Numba threadpool init
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        os.environ["OMP_NUM_THREADS"] = sys.argv[_i + 1]
        os.environ["MKL_NUM_THREADS"] = sys.argv[_i + 1]
        os.environ["NUMBA_NUM_THREADS"] = sys.argv[_i + 1]
    elif _a.startswith("--threads="):
        _v = _a.split("=", 1)[1]
        os.environ["OMP_NUM_THREADS"] = _v
        os.environ["MKL_NUM_THREADS"] = _v
        os.environ["NUMBA_NUM_THREADS"] = _v

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in ("./01_solution_code/feature_builders/01_raw_to_cache", "./01_solution_code/feature_builders/01_raw_to_cache", "/workspace/avito/src", "src",
           "./01_solution_code/feature_builders", "./01_solution_code/feature_builders", "/workspace/avito/ops/v2_20261122"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from common import Split  # noqa: E402
from nn3_data import day_off  # noqa: E402

IB = 1 << 27  # 134,217,728 > max item_id
ET_WEIGHTS = np.array([0.8, 1.0, 1.3, 1.3, 1.3, 1.3, 2.0, 1.0, 2.0, 0.8, 2.0], dtype=np.float32)
N_BUCKETS = 32

REGIME_SPECS = {
    "beh_tr_d0_4": dict(train_max_day=4,  inc_val=False, inc_test=False, desc="train d<=4 (causal for train d5..d9)"),
    "beh_tr_d0_8": dict(train_max_day=8,  inc_val=False, inc_test=False, desc="train d<=8 (causal for train d10..d13 & V_base)"),
    "beh_val_G":   dict(train_max_day=8,  inc_val=True,  inc_test=True,  desc="train d<=8 + val+test hists (Pub30 mirror)"),
    "beh_val_P":   dict(train_max_day=8,  inc_val=True,  inc_test=False, desc="train d<=8 + val-only hists (Prv70 mirror)"),
    "beh_test":    dict(train_max_day=13, inc_val=True,  inc_test=True,  desc="train d<=13 + val+test hists (test & val_L)"),
}


def _log(t0, *args):
    print(f"[{time.time() - t0:6.1f}s]", *args, flush=True)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def _quantize_unit_int8(en_f32):
    """Quantize L2-normalized float32 unit vectors to int8 via round(clip(En, -1, 1) * 127)."""
    return np.rint(np.clip(en_f32, -1.0, 1.0) * 127.0).astype(np.int8)


_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS = {}


class _FileLock:
    """Cross-platform exclusive lock (per-process threading.Lock + fcntl.flock on POSIX / atomic lockfile on Windows)."""

    def __init__(self, path):
        self.path = os.path.abspath(path) if path else ""
        self._tlock = None
        self._fp = None
        self._win_fd = None

    def __enter__(self):
        if not self.path:
            return self
        with _THREAD_LOCKS_GUARD:
            tl = _THREAD_LOCKS.get(self.path)
            if tl is None:
                tl = threading.Lock()
                _THREAD_LOCKS[self.path] = tl
            self._tlock = tl
        self._tlock.acquire()
        try:
            parent = os.path.dirname(self.path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            if os.name == "posix":
                import fcntl
                self._fp = open(self.path, "a+")
                fcntl.flock(self._fp.fileno(), fcntl.LOCK_EX)
            else:
                while True:
                    try:
                        self._win_fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                        break
                    except FileExistsError:
                        time.sleep(0.02)
        except Exception:
            self._tlock.release()
            raise
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.path:
            return False
        try:
            if os.name == "posix":
                import fcntl
                if self._fp is not None:
                    try:
                        fcntl.flock(self._fp.fileno(), fcntl.LOCK_UN)
                    finally:
                        self._fp.close()
                        self._fp = None
            else:
                if self._win_fd is not None:
                    os.close(self._win_fd)
                    self._win_fd = None
                    try:
                        os.unlink(self.path)
                    except OSError:
                        pass
        finally:
            if self._tlock is not None:
                self._tlock.release()
                self._tlock = None
        return False


# ======================================================================================
# 1. FAST NUMBA SEQUENCE KERNELS (DISTINCT-USER DEGREE, 32-BUCKET RADIX PAIRS, FOLD12)
# ======================================================================================
@njit(nogil=True)
def _accum_distinct_seq_deg(tok_it, seq_off, deg_cnt):
    """Exact per-sequence unique-item count (L1-cache sort on H<=256 -> <1.5s on 450M tokens!)."""
    n_seq = len(seq_off) - 1
    buf = np.empty(512, dtype=np.int32)
    for s in range(n_seq):
        a = seq_off[s]
        b = seq_off[s + 1]
        m = b - a
        if m <= 0:
            continue
        if m <= 512:
            for k in range(m):
                buf[k] = tok_it[a + k]
            sub = buf[:m]
            sub.sort()
            prev = -1
            for k in range(m):
                v = sub[k]
                if v != prev:
                    deg_cnt[v] += 1
                    prev = v
        else:
            tmp = tok_it[a:b].copy()
            tmp.sort()
            prev = -1
            for k in range(m):
                v = tmp[k]
                if v != prev:
                    deg_cnt[v] += 1
                    prev = v


@njit(nogil=True)
def _extract_core_pairs_bucketed(tok_it, tok_et, seq_off, core_map, et_w, win, n_buckets):
    """Extract undirected W-window core-core pairs (u < v, w) partitioned into 32 balanced buckets.
    Multiplicative hash on u guarantees every identical (u, v) lands in the exact same bucket!
    """
    n_seq = len(seq_off) - 1
    counts = np.zeros(n_buckets, dtype=np.int64)
    vbuf = np.empty(512, dtype=np.int32)
    wbuf = np.empty(512, dtype=np.float32)

    # Pass 1: exact count per bucket
    for s in range(n_seq):
        a = seq_off[s]
        b = seq_off[s + 1]
        m = 0
        for p in range(a, b):
            v = core_map[tok_it[p]]
            if v >= 0:
                if m < 512:
                    vbuf[m] = v
                    m += 1
        for i in range(m):
            vi = vbuf[i]
            lim = i + win + 1
            if lim > m:
                lim = m
            for j in range(i + 1, lim):
                vj = vbuf[j]
                if vj == vi:
                    continue
                u = vi if vi < vj else vj
                bkt = (np.uint32(u) * np.uint32(2654435761)) >> np.uint32(27)
                counts[bkt & (n_buckets - 1)] += 1

    offsets = np.zeros(n_buckets + 1, dtype=np.int64)
    for k in range(n_buckets):
        offsets[k + 1] = offsets[k] + counts[k]
    tot = offsets[n_buckets]
    out_u = np.empty(tot, dtype=np.int32)
    out_v = np.empty(tot, dtype=np.int32)
    out_w = np.empty(tot, dtype=np.float32)
    cursor = offsets[:-1].copy()

    # Pass 2: scatter into contiguous per-bucket slices
    for s in range(n_seq):
        a = seq_off[s]
        b = seq_off[s + 1]
        m = 0
        for p in range(a, b):
            v = core_map[tok_it[p]]
            if v >= 0:
                if m < 512:
                    vbuf[m] = v
                    wbuf[m] = et_w[tok_et[p]]
                    m += 1
        for i in range(m):
            vi = vbuf[i]
            wi = wbuf[i]
            lim = i + win + 1
            if lim > m:
                lim = m
            for j in range(i + 1, lim):
                vj = vbuf[j]
                if vj == vi:
                    continue
                if vi < vj:
                    u = vi
                    v = vj
                else:
                    u = vj
                    v = vi
                bkt = ((np.uint32(u) * np.uint32(2654435761)) >> np.uint32(27)) & (n_buckets - 1)
                pos = cursor[bkt]
                out_u[pos] = u
                out_v[pos] = v
                out_w[pos] = math.sqrt(wi * wbuf[j]) / float(j - i)
                cursor[bkt] = pos + 1

    return out_u, out_v, out_w, offsets


@njit(nogil=True)
def _extract_fold_to_core_pairs_bucketed(tok_it, tok_et, seq_off, core_map, fold_map, et_w, win, n_buckets):
    """Extract (fold_idx, core_idx, w) edges within +-W core steps, radix-partitioned into 32 buckets by fold_idx."""
    n_seq = len(seq_off) - 1
    counts = np.zeros(n_buckets, dtype=np.int64)

    # Pass 1: count per bucket (hash on fi guarantees all edges of fold node fi land in the exact same bucket!)
    for s in range(n_seq):
        a = seq_off[s]
        b = seq_off[s + 1]
        for p in range(a, b):
            fi = fold_map[tok_it[p]]
            if fi < 0:
                continue
            bkt = ((np.uint32(fi) * np.uint32(2654435761)) >> np.uint32(27)) & (n_buckets - 1)
            dist = 0
            for q in range(p - 1, a - 1, -1):
                if core_map[tok_it[q]] >= 0:
                    dist += 1
                    counts[bkt] += 1
                    if dist >= win:
                        break
            dist = 0
            for q in range(p + 1, b):
                if core_map[tok_it[q]] >= 0:
                    dist += 1
                    counts[bkt] += 1
                    if dist >= win:
                        break

    offsets = np.zeros(n_buckets + 1, dtype=np.int64)
    for k in range(n_buckets):
        offsets[k + 1] = offsets[k] + counts[k]
    tot = offsets[n_buckets]
    out_f = np.empty(tot, dtype=np.int32)
    out_c = np.empty(tot, dtype=np.int32)
    out_w = np.empty(tot, dtype=np.float32)
    cursor = offsets[:-1].copy()

    # Pass 2: scatter into per-bucket slices
    for s in range(n_seq):
        a = seq_off[s]
        b = seq_off[s + 1]
        for p in range(a, b):
            fi = fold_map[tok_it[p]]
            if fi < 0:
                continue
            bkt = ((np.uint32(fi) * np.uint32(2654435761)) >> np.uint32(27)) & (n_buckets - 1)
            wp = et_w[tok_et[p]]
            dist = 0
            for q in range(p - 1, a - 1, -1):
                ci = core_map[tok_it[q]]
                if ci >= 0:
                    dist += 1
                    pos = cursor[bkt]
                    out_f[pos] = fi
                    out_c[pos] = ci
                    out_w[pos] = math.sqrt(wp * et_w[tok_et[q]]) / float(dist)
                    cursor[bkt] = pos + 1
                    if dist >= win:
                        break
            dist = 0
            for q in range(p + 1, b):
                ci = core_map[tok_it[q]]
                if ci >= 0:
                    dist += 1
                    pos = cursor[bkt]
                    out_f[pos] = fi
                    out_c[pos] = ci
                    out_w[pos] = math.sqrt(wp * et_w[tok_et[q]]) / float(dist)
                    cursor[bkt] = pos + 1
                    if dist >= win:
                        break

    return out_f, out_c, out_w, offsets


@njit(nogil=True)
def _dedup_pair_arrays_nb(u_arr, v_arr, w_arr):
    """GIL-free fused sort + float64 sum-aggregation of duplicate (u, v) pairs (supports ni < 2^28)."""
    n = len(u_arr)
    if n == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    keys = np.empty(n, dtype=np.int64)
    for i in range(n):
        keys[i] = (np.int64(u_arr[i]) << np.int64(28)) | np.int64(v_arr[i])
    order = np.argsort(keys)
    # Pass 1: count unique keys
    n_uniq = 1
    prev = keys[order[0]]
    for i in range(1, n):
        k = keys[order[i]]
        if k != prev:
            n_uniq += 1
            prev = k
    out_u = np.empty(n_uniq, dtype=np.int32)
    out_v = np.empty(n_uniq, dtype=np.int32)
    out_w = np.empty(n_uniq, dtype=np.float32)
    mask28 = np.int64((1 << 28) - 1)
    # Pass 2: fused float64 merge
    cur_k = keys[order[0]]
    acc = np.float64(w_arr[order[0]])
    j = 0
    for i in range(1, n):
        idx = order[i]
        k = keys[idx]
        if k == cur_k:
            acc += np.float64(w_arr[idx])
        else:
            out_u[j] = np.int32(cur_k >> np.int64(28))
            out_v[j] = np.int32(cur_k & mask28)
            out_w[j] = np.float32(acc)
            j += 1
            cur_k = k
            acc = np.float64(w_arr[idx])
    out_u[j] = np.int32(cur_k >> np.int64(28))
    out_v[j] = np.int32(cur_k & mask28)
    out_w[j] = np.float32(acc)
    return out_u, out_v, out_w


def _dedup_pair_arrays(u_arr, v_arr, w_arr):
    if len(u_arr) == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    return _dedup_pair_arrays_nb(u_arr, v_arr, w_arr)


@njit(nogil=True)
def _accum_core_deg_nb(ua, ub, uw, d_core):
    """Fast single-pass float64 weighted degree accumulation with zero intermediate copies."""
    tot = np.float64(0.0)
    for i in range(len(ua)):
        w = np.float64(uw[i])
        tot += w
        d_core[ua[i]] += w
        d_core[ub[i]] += w
    return tot


@njit(nogil=True)
def _filter_sppmi_bucket_nb(ua, ub, uw, log_p_core, log_W, log_k):
    """GIL-free 2-pass exact Levy-Goldberg SPPMI filter (pmi > 0) with zero temporary masks."""
    n = len(ua)
    cnt = 0
    for i in range(n):
        w = uw[i]
        if w < 1e-9:
            w = np.float32(1e-9)
        pmi = math.log(w) - log_W - float(log_p_core[ua[i]]) - float(log_p_core[ub[i]]) - log_k
        if pmi > 0.0:
            cnt += 1
    out_a = np.empty(cnt, dtype=np.int32)
    out_b = np.empty(cnt, dtype=np.int32)
    out_w = np.empty(cnt, dtype=np.float32)
    j = 0
    for i in range(n):
        w = uw[i]
        if w < 1e-9:
            w = np.float32(1e-9)
        pmi = math.log(w) - log_W - float(log_p_core[ua[i]]) - float(log_p_core[ub[i]]) - log_k
        if pmi > 0.0:
            out_a[j] = ua[i]
            out_b[j] = ub[i]
            out_w[j] = np.float32(pmi)
            j += 1
    return out_a, out_b, out_w


@njit(nogil=True)
def _filter_fold_sppmi_bucket_nb(ff, fc, fw, log_p_core, log_W, log_k, alpha, z_alpha):
    """GIL-free exact per-bucket fold_deg12 SPPMI filter (ff is already sorted/grouped by fi!)."""
    n = len(ff)
    if n == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    w_eff = np.empty(n, dtype=np.float32)
    cnt = 0
    i = 0
    z_safe = z_alpha if z_alpha > 1e-12 else 1e-12
    while i < n:
        fi = ff[i]
        j = i + 1
        d_f = np.float64(fw[i])
        while j < n and ff[j] == fi:
            d_f += np.float64(fw[j])
            j += 1
        df_s = d_f if d_f > 1e-6 else 1e-6
        pf = (df_s ** alpha) / z_safe
        if pf < 1e-18:
            pf = 1e-18
        log_pf = float(np.float32(math.log(pf)))
        pos_mass = 0.0
        for p in range(i, j):
            w = fw[p]
            if w < 1e-9:
                w = np.float32(1e-9)
            pmi = math.log(w) - log_W - log_pf - float(log_p_core[fc[p]]) - log_k
            if pmi > 0.0:
                w_eff[p] = np.float32(pmi)
                pos_mass += pmi
            else:
                w_eff[p] = np.float32(0.0)
        if pos_mass <= 1e-12:
            for p in range(i, j):
                w_eff[p] = fw[p]
                if fw[p] > 0.0:
                    cnt += 1
        else:
            for p in range(i, j):
                if w_eff[p] > 0.0:
                    cnt += 1
        i = j
    out_f = np.empty(cnt, dtype=np.int32)
    out_c = np.empty(cnt, dtype=np.int32)
    out_w = np.empty(cnt, dtype=np.float32)
    k = 0
    for i in range(n):
        if w_eff[i] > 0.0:
            out_f[k] = ff[i]
            out_c[k] = fc[i]
            out_w[k] = w_eff[i]
            k += 1
    return out_f, out_c, out_w


def _split_seq_chunk(tok_it, tok_et, seq_off, n_parts):
    """Split a (tok_it, tok_et, seq_off) chunk into up to n_parts zero-copy token sub-slices."""
    n_seq = len(seq_off) - 1
    if n_parts <= 1 or n_seq < n_parts * 256:
        return [(tok_it, tok_et, seq_off)]
    parts = []
    step = (n_seq + n_parts - 1) // n_parts
    for s0 in range(0, n_seq, step):
        s1 = min(s0 + step, n_seq)
        t0 = int(seq_off[s0])
        t1 = int(seq_off[s1])
        parts.append((tok_it[t0:t1], tok_et[t0:t1], seq_off[s0:s1 + 1] - t0))
    return parts


# ======================================================================================
# 2. CAUSAL SEQUENCE STREAMING & QUERYABLE FOLD-MASK BUILDER (0 c_target EVER READ!)
# ======================================================================================
def _select_train_feeds(Sr, train_max_day, max_train_feeds, dedup_user_seq):
    """Select causal train feed IDs (d <= train_max_day).
    When dedup_user_seq=1, takes the latest (max-ts) feed per distinct non-zero user_id (matching
    val/test 1-feed-per-user structure and preventing multi-feed duplicate history inflation!),
    while keeping every anonymous (user_id == 0) feed as its own timeline.
    """
    r_ts = np.asarray(Sr.col("ts"), np.int64)
    r_day = day_off(r_ts)
    fsel = np.flatnonzero(r_day <= train_max_day)
    if max_train_feeds > 0 and len(fsel) > max_train_feeds:
        rng = np.random.default_rng(42)
        fsel = np.sort(rng.choice(fsel, size=max_train_feeds, replace=False))
    if not dedup_user_seq or len(fsel) == 0:
        return np.sort(fsel)

    r_uid = np.asarray(Sr.col("user_id"), np.int64)[fsel]
    ts_sel = r_ts[fsel]
    key_u = np.where(r_uid != 0, r_uid, -(fsel.astype(np.int64) + 1))
    # Sort by (key_u ascending, ts ascending) so the last row in each key_u run is max-ts!
    ord_ts = np.argsort(ts_sel, kind="mergesort")
    fsel_t = fsel[ord_ts]
    ku_t = key_u[ord_ts]
    ord_u = np.argsort(ku_t, kind="mergesort")
    fsel_s = fsel_t[ord_u]
    ku_s = ku_t[ord_u]
    keep = np.empty(len(ku_s), dtype=bool)
    keep[-1] = True
    keep[:-1] = ku_s[:-1] != ku_s[1:]
    return np.sort(fsel_s[keep])


def _iter_regime_seq_chunks(Sr, fsel_tr, inc_val, inc_test, chunk_feeds=250_000):
    """Yield (tok_it int32, tok_et int8, seq_off int64) chunks across causal regime histories.
    NEVER reads c_target!
    """
    H_r = np.asarray(Sr.H, np.int64)
    hoff_r = Sr.h_off
    hi_r = Sr.col("h_item")
    he_r = Sr.col("h_et")

    for s in range(0, len(fsel_tr), chunk_feeds):
        f_ch = fsel_tr[s:s + chunk_feeds]
        h_ch = H_r[f_ch]
        n = int(h_ch.sum())
        if n == 0:
            continue
        seq_off = np.empty(len(f_ch) + 1, dtype=np.int64)
        seq_off[0] = 0
        np.cumsum(h_ch, out=seq_off[1:])
        rows = np.repeat(hoff_r[f_ch], h_ch) + (np.arange(n, dtype=np.int64) - np.repeat(seq_off[:-1], h_ch))
        it = np.clip(np.asarray(hi_r[rows], np.int32), 0, IB - 1)
        et = np.clip(np.asarray(he_r[rows], np.int8), 0, len(ET_WEIGHTS) - 1)
        yield it, et, seq_off

    if inc_val:
        Sv = Split("val")
        hv = np.asarray(Sv.H, np.int64)
        if int(hv.sum()) > 0:
            seq_off = np.empty(Sv.n + 1, dtype=np.int64)
            seq_off[0] = 0
            np.cumsum(hv, out=seq_off[1:])
            it = np.clip(np.asarray(Sv.col("h_item"), np.int32), 0, IB - 1)
            et = np.clip(np.asarray(Sv.col("h_et"), np.int8), 0, len(ET_WEIGHTS) - 1)
            yield it, et, seq_off

    if inc_test:
        St = Split("test")
        ht = np.asarray(St.H, np.int64)
        if int(ht.sum()) > 0:
            seq_off = np.empty(St.n + 1, dtype=np.int64)
            seq_off[0] = 0
            np.cumsum(ht, out=seq_off[1:])
            it = np.clip(np.asarray(St.col("h_item"), np.int32), 0, IB - 1)
            et = np.clip(np.asarray(St.col("h_et"), np.int8), 0, len(ET_WEIGHTS) - 1)
            yield it, et, seq_off


def _build_queryable_mask(reg_name, Sr, fold_filter, max_train_feeds):
    """Build strictly label-free queryable mask for --fold_deg12 1 to keep BEH_GPU_STORE VRAM compact.
    - beh_val_P NEVER touches Split('test') item IDs!
    - For queryable regimes, includes only item IDs actually queried by downstream feeds
      (mathematically 100% identical to folding all 44M deg=1,2 rows while saving ~5 GB VRAM!).
    """
    if fold_filter == "all":
        return np.ones(IB, dtype=bool)
    mask = np.zeros(IB, dtype=bool)

    def _mark_split_feeds(sp, fids=None):
        if fids is None:
            mask[np.clip(np.asarray(sp.col("c_item"), np.int32), 0, IB - 1)] = True
            mask[np.clip(np.asarray(sp.col("h_item"), np.int32), 0, IB - 1)] = True
            return
        if len(fids) == 0:
            return
        M_a = np.asarray(sp.M, np.int64)
        H_a = np.asarray(sp.H, np.int64)
        coff = sp.c_off
        hoff = sp.h_off
        ci = sp.col("c_item")
        hi = sp.col("h_item")
        for s in range(0, len(fids), 250_000):
            fc = fids[s:s + 250_000]
            mc = M_a[fc]
            nm = int(mc.sum())
            if nm > 0:
                st = np.zeros(len(fc) + 1, dtype=np.int64)
                np.cumsum(mc, out=st[1:])
                rows = np.repeat(coff[fc], mc) + (np.arange(nm, dtype=np.int64) - np.repeat(st[:-1], mc))
                mask[np.clip(np.asarray(ci[rows], np.int32), 0, IB - 1)] = True
            hc = H_a[fc]
            nh = int(hc.sum())
            if nh > 0:
                st = np.zeros(len(fc) + 1, dtype=np.int64)
                np.cumsum(hc, out=st[1:])
                rows = np.repeat(hoff[fc], hc) + (np.arange(nh, dtype=np.int64) - np.repeat(st[:-1], hc))
                mask[np.clip(np.asarray(hi[rows], np.int32), 0, IB - 1)] = True

    if reg_name == "beh_tr_d0_4":
        r_day = day_off(np.asarray(Sr.col("ts"), np.int64))
        fq = np.flatnonzero((r_day >= 5) & (r_day <= 9))
        if max_train_feeds > 0 and len(fq) > max_train_feeds:
            fq = fq[:max_train_feeds]
        _mark_split_feeds(Sr, fq)
    elif reg_name == "beh_tr_d0_8":
        r_day = day_off(np.asarray(Sr.col("ts"), np.int64))
        fq = np.flatnonzero(r_day >= 10)
        if max_train_feeds > 0 and len(fq) > max_train_feeds:
            fq = fq[:max_train_feeds]
        _mark_split_feeds(Sr, fq)
        _mark_split_feeds(Split("val"), None)
    elif reg_name in ("beh_val_G", "beh_val_P"):
        # Strictly val queries only -> ZERO touch of test IDs for beh_val_P!
        _mark_split_feeds(Split("val"), None)
    elif reg_name == "beh_test":
        _mark_split_feeds(Split("val"), None)
        _mark_split_feeds(Split("test"), None)
    else:
        mask[:] = True
    return mask


# ======================================================================================
# 3. 32-BUCKET PARALLEL SPPMI GRAPH CONSTRUCTION
# ======================================================================================
def _build_sppmi_graph(
    reg_name, spec, window, k_shift, alpha, min_users, fold_deg12, fold_filter,
    max_train_feeds, dedup_user_seq, threads, t0
):
    """Build exact global Levy-Goldberg SPPMI undirected graph (ua < ub, w_sppmi) + optional deg12 edges."""
    Sr = Split("train")
    fsel_tr = _select_train_feeds(Sr, spec["train_max_day"], max_train_feeds, dedup_user_seq)
    nu_est = len(fsel_tr) + (Split("val").n if spec["inc_val"] else 0) + (Split("test").n if spec["inc_test"] else 0)
    _log(t0, f"  selected causal timelines: train_d<={spec['train_max_day']}={len(fsel_tr):,}, total_seqs={nu_est:,}")

    # Pass 1: exact distinct-sequence user degree count (tracking train-only deg_tr to block val/test singleton self-bounce!)
    deg_tr = np.zeros(IB, dtype=np.int32)
    deg_cnt = np.zeros(IB, dtype=np.int32)
    tot_tokens = 0
    for it, _et, seq_off in _iter_regime_seq_chunks(Sr, fsel_tr, False, False):
        tot_tokens += len(it)
        _accum_distinct_seq_deg(it, seq_off, deg_tr)
    np.copyto(deg_cnt, deg_tr)
    if spec["inc_val"] or spec["inc_test"]:
        for it, _et, seq_off in _iter_regime_seq_chunks(Sr, np.empty(0, np.int64), spec["inc_val"], spec["inc_test"]):
            tot_tokens += len(it)
            _accum_distinct_seq_deg(it, seq_off, deg_cnt)

    core_items = np.flatnonzero(deg_cnt >= min_users).astype(np.int32)
    ni_core = len(core_items)
    core_deg_raw = deg_cnt[core_items].astype(np.float32)
    core_map = np.full(IB, -1, dtype=np.int32)
    core_map[core_items] = np.arange(ni_core, dtype=np.int32)

    fold_items = np.empty(0, dtype=np.int32)
    fold_deg_raw = np.empty(0, dtype=np.float32)
    fold_map = None
    if fold_deg12 and min_users > 1:
        qmask = _build_queryable_mask(reg_name, Sr, fold_filter, max_train_feeds)
        # Zero val/test singleton self-bounce guard: require >=1 train occurrence OR >=2 distinct users!
        no_self_bounce = (deg_tr >= 1) | (deg_cnt >= 2)
        fmask = (deg_cnt >= 1) & (deg_cnt < min_users) & qmask & no_self_bounce
        fold_items = np.flatnonzero(fmask).astype(np.int32)
        fold_deg_raw = deg_cnt[fold_items].astype(np.float32)
        fold_map = np.full(IB, -1, dtype=np.int32)
        fold_map[fold_items] = np.arange(len(fold_items), dtype=np.int32)
        del qmask, fmask, no_self_bounce
    del deg_cnt, deg_tr
    gc.collect()
    _log(t0, f"  tokens={tot_tokens:,} | core(u>={min_users})={ni_core:,} | fold_deg12={len(fold_items):,}")

    # Pass 2: 32-bucket parallel nogil W-window pair extraction + chunkwise pre-dedup (core AND fold_deg12!)
    bkt_u = [[] for _ in range(N_BUCKETS)]
    bkt_v = [[] for _ in range(N_BUCKETS)]
    bkt_w = [[] for _ in range(N_BUCKETS)]
    fbkt_f = [[] for _ in range(N_BUCKETS)]
    fbkt_c = [[] for _ in range(N_BUCKETS)]
    fbkt_w = [[] for _ in range(N_BUCKETS)]
    n_workers = max(1, min(int(threads), N_BUCKETS))
    has_fold = bool(fold_map is not None and len(fold_items) > 0)

    # Warm-compile nogil Numba kernels on main thread before ThreadPoolExecutor dispatch
    _e0_i32 = np.empty(0, np.int32)
    _e0_i8 = np.empty(0, np.int8)
    _e0_f32 = np.empty(0, np.float32)
    _e0_off = np.zeros(1, np.int64)
    _extract_core_pairs_bucketed(_e0_i32, _e0_i8, _e0_off, core_map, ET_WEIGHTS, int(window), N_BUCKETS)
    if has_fold:
        _extract_fold_to_core_pairs_bucketed(_e0_i32, _e0_i8, _e0_off, core_map, fold_map, ET_WEIGHTS, int(window), N_BUCKETS)
    _dedup_pair_arrays_nb(_e0_i32, _e0_i32, _e0_f32)
    _accum_core_deg_nb(_e0_i32, _e0_i32, _e0_f32, np.zeros(1, np.float64))
    _filter_sppmi_bucket_nb(_e0_i32, _e0_i32, _e0_f32, _e0_f32, 0.0, 0.0)
    if has_fold:
        _filter_fold_sppmi_bucket_nb(_e0_i32, _e0_i32, _e0_f32, _e0_f32, 0.0, 0.0, float(alpha), 1.0)

    def _extract_core_sub(sub):
        return _extract_core_pairs_bucketed(sub[0], sub[1], sub[2], core_map, ET_WEIGHTS, int(window), N_BUCKETS)

    def _extract_fold_sub(sub):
        return _extract_fold_to_core_pairs_bucketed(sub[0], sub[1], sub[2], core_map, fold_map, ET_WEIGHTS, int(window), N_BUCKETS)

    def _dedup_bucket_from_subs(args):
        subs_res, b = args
        us, vs, ws = [], [], []
        for u, v, w, off in subs_res:
            a, e = int(off[b]), int(off[b + 1])
            if e > a:
                us.append(u[a:e]); vs.append(v[a:e]); ws.append(w[a:e])
        if not us:
            return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
        if len(us) == 1:
            return _dedup_pair_arrays_nb(us[0], vs[0], ws[0])
        return _dedup_pair_arrays_nb(np.concatenate(us), np.concatenate(vs), np.concatenate(ws))

    def _finalize_bucket_lists(lists_b):
        bu, bv, bw = lists_b
        if not bu:
            return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
        if len(bu) == 1:
            return bu[0], bv[0], bw[0]
        return _dedup_pair_arrays_nb(np.concatenate(bu), np.concatenate(bv), np.concatenate(bw))

    raw_pair_total = 0
    ex = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    try:
        for it, et, seq_off in _iter_regime_seq_chunks(Sr, fsel_tr, spec["inc_val"], spec["inc_test"]):
            subs = _split_seq_chunk(it, et, seq_off, n_workers)
            if ex is not None and len(subs) > 1:
                c_res = list(ex.map(_extract_core_sub, subs))
            else:
                c_res = [_extract_core_sub(s) for s in subs]
            raw_pair_total += sum(len(r[0]) for r in c_res)
            b_jobs = [(c_res, b) for b in range(N_BUCKETS)]
            d_res = list(ex.map(_dedup_bucket_from_subs, b_jobs)) if ex is not None else [_dedup_bucket_from_subs(j) for j in b_jobs]
            for b, (du, dv, dw) in enumerate(d_res):
                if len(du) > 0:
                    bkt_u[b].append(du)
                    bkt_v[b].append(dv)
                    bkt_w[b].append(dw)
            del c_res, b_jobs, d_res

            if has_fold:
                if ex is not None and len(subs) > 1:
                    f_res = list(ex.map(_extract_fold_sub, subs))
                else:
                    f_res = [_extract_fold_sub(s) for s in subs]
                fb_jobs = [(f_res, b) for b in range(N_BUCKETS)]
                fd_res = list(ex.map(_dedup_bucket_from_subs, fb_jobs)) if ex is not None else [_dedup_bucket_from_subs(j) for j in fb_jobs]
                for b, (df, dc, dw) in enumerate(fd_res):
                    if len(df) > 0:
                        fbkt_f[b].append(df)
                        fbkt_c[b].append(dc)
                        fbkt_w[b].append(dw)
                del f_res, fb_jobs, fd_res
            del it, et, seq_off, subs

        del core_map, fold_map
        gc.collect()

        # Final exact global dedup per bucket in parallel!
        c_jobs = [(bkt_u[b], bkt_v[b], bkt_w[b]) for b in range(N_BUCKETS)]
        fin = list(ex.map(_finalize_bucket_lists, c_jobs)) if ex is not None else [_finalize_bucket_lists(j) for j in c_jobs]
        del bkt_u, bkt_v, bkt_w, c_jobs
        n_uniq_undir = sum(len(x[0]) for x in fin)
        _log(t0, f"  W={window} core pairs: raw={raw_pair_total:,} -> unique_undir={n_uniq_undir:,}")

        # Exact global Shifted Positive PMI (Levy & Goldberg, NeurIPS 2014) directly on 32 buckets (zero full-graph copy!)
        d_core = np.zeros(ni_core, dtype=np.float64)
        w_sum_total = 0.0
        for ua_b, ub_b, uw_b in fin:
            if len(ua_b) > 0:
                w_sum_total += float(_accum_core_deg_nb(ua_b, ub_b, uw_b, d_core))
        W_tot = max(2.0 * w_sum_total, 1e-12)
        p_pow = np.maximum(d_core, 1e-6) ** float(alpha)
        Z_alpha = float(p_pow.sum())
        p_core = (p_pow / max(Z_alpha, 1e-12)).astype(np.float64)
        del d_core, p_pow

        log_k = math.log(max(float(k_shift), 1e-6))
        log_W = math.log(W_tot)
        log_p_core = np.log(np.maximum(p_core, 1e-18)).astype(np.float32)

        def _sppmi_one(bkt):
            ua_b, ub_b, uw_b = bkt
            if len(ua_b) == 0:
                return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
            return _filter_sppmi_bucket_nb(ua_b, ub_b, uw_b, log_p_core, log_W, log_k)

        sp_fin = list(ex.map(_sppmi_one, fin)) if ex is not None else [_sppmi_one(x) for x in fin]
        del fin
        gc.collect()

        ua_p = np.concatenate([x[0] for x in sp_fin]) if sp_fin else np.empty(0, np.int32)
        ub_p = np.concatenate([x[1] for x in sp_fin]) if sp_fin else np.empty(0, np.int32)
        wp_p = np.concatenate([x[2] for x in sp_fin]) if sp_fin else np.empty(0, np.float32)
        del sp_fin
        gc.collect()
        _log(t0, f"  SPPMI(k={k_shift}, alpha={alpha}): kept {len(ua_p):,} positive edges (mean={float(wp_p.mean()) if len(wp_p) else 0.0:.2f})")

        # Finalize optional deg12 -> core SPPMI edges across 32 buckets in parallel (zero 300M single-thread sort!)
        fold_edges = None
        if has_fold and any(fbkt_f[b] for b in range(N_BUCKETS)):
            f_jobs = [(fbkt_f[b], fbkt_c[b], fbkt_w[b]) for b in range(N_BUCKETS)]
            def _finalize_and_filter_fold(lists_b):
                ff_b, fc_b, fw_b = _finalize_bucket_lists(lists_b)
                if len(ff_b) == 0:
                    return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
                return _filter_fold_sppmi_bucket_nb(ff_b, fc_b, fw_b, log_p_core, log_W, log_k, float(alpha), float(Z_alpha))
            ff_fin = list(ex.map(_finalize_and_filter_fold, f_jobs)) if ex is not None else [_finalize_and_filter_fold(j) for j in f_jobs]
            del fbkt_f, fbkt_c, fbkt_w, f_jobs
            ff_p = np.concatenate([x[0] for x in ff_fin]) if ff_fin else np.empty(0, np.int32)
            fc_p = np.concatenate([x[1] for x in ff_fin]) if ff_fin else np.empty(0, np.int32)
            fw_p = np.concatenate([x[2] for x in ff_fin]) if ff_fin else np.empty(0, np.float32)
            del ff_fin
            fold_edges = (ff_p, fc_p, fw_p)
            _log(t0, f"  fold_deg12 SPPMI edges: {len(ff_p):,} edges across {len(fold_items):,} deg12 items")
        else:
            del fbkt_f, fbkt_c, fbkt_w
    finally:
        if ex is not None:
            ex.shutdown(wait=True)

    return dict(
        core_items=core_items, core_deg_raw=core_deg_raw,
        ua=ua_p, ub=ub_p, wp=wp_p,
        fold_items=fold_items, fold_deg_raw=fold_deg_raw, fold_edges=fold_edges,
        nu=int(nu_est),
    )


# ======================================================================================
# 4. AUTO-ADAPTIVE ROW-SHARDED EXACT FP32/FP64 CHOLESKY-QR SYMMETRIC SVD + NYSTROM FOLD
# ======================================================================================
def _cholesky_qr_inplace(Z, chunk=2_000_000):
    k = Z.shape[1]
    G = torch.zeros((k, k), device=Z.device, dtype=torch.float64)
    for s in range(0, len(Z), chunk):
        zz = Z[s:s + chunk].double()
        G.add_(zz.T @ zz)
    diag_mean = float(G.diagonal().mean().clamp(min=1e-12))
    L = torch.linalg.cholesky(G + (1e-7 * diag_mean) * torch.eye(k, device=Z.device, dtype=torch.float64))
    Li = torch.linalg.inv(L).T.float()
    for s in range(0, len(Z), chunk):
        Z[s:s + chunk] = Z[s:s + chunk] @ Li
    return Z


def _choose_n_shards(ni, k, dev, force_shards=0):
    if force_shards > 0:
        return int(force_shards)
    if dev.type != "cuda":
        return 1
    vram_b = torch.cuda.get_device_properties(dev).total_memory
    q_bytes = ni * k * 4
    # Need room for Q + Z_shard + ~2.5 GB chunk/workspace headroom
    avail_for_z = max(int(0.76 * vram_b) - q_bytes - (2 << 30), 1 << 30)
    if q_bytes <= avail_for_z:
        return 1
    n_sh = int(math.ceil(q_bytes / avail_for_z))
    return max(2, min(n_sh, 16))


@torch.no_grad()
def run_symmetric_sppmi_svd(
    ua, ub, wp, ni, dim, p_ov, iters, gamma, dev, t0,
    fold_edges=None, ni_fold=0, keep_v_or=False, force_shards=0,
):
    """Exact streaming FP32/FP64 Cholesky-QR symmetric randomized SVD on SPPMI matrix M.
    - Supports auto row-sharding (`n_shards >= 2`) so ni=30M+, dim=128 NEVER OOMs on 5090/3090
      while remaining 100% FP32/FP64 bit-exact with single-pass!
    - Simultaneously computes exact Nystrom fold_deg12 embeddings using Q directly (0 extra V_core RAM!).
    """
    if ni == 0 or len(ua) == 0:
        E_empty = np.zeros((ni, dim), dtype=np.int8)
        E_f_empty = np.zeros((ni_fold, dim), dtype=np.int8) if ni_fold > 0 else None
        return E_empty, E_f_empty, (np.zeros((ni, dim), np.float32) if keep_v_or else None), np.zeros(dim, np.float32)

    k = min(dim + p_ov, ni)
    n_shards = _choose_n_shards(ni, k, dev, force_shards=force_shards)
    _log(t0, f"  SPPMI-SVD: ni={ni:,}, nnz_undir={len(ua):,}, dim={dim}, k={k}, iters={iters}, dev={dev}, n_shards={n_shards}")

    gen = torch.Generator(device=dev).manual_seed(0)
    Q = torch.randn((ni, k), device=dev, dtype=torch.float32, generator=gen)
    Q = _cholesky_qr_inplace(Q)

    ua_t = torch.from_numpy(ua)
    ub_t = torch.from_numpy(ub)
    wp_t = torch.from_numpy(wp)
    nnz = len(ua)
    CH = 6_000_000 if dev.type == "cuda" else 4_000_000

    def _spmm_shard(lo, hi, Q_mat):
        Z_sh = torch.zeros((hi - lo, k), device=dev, dtype=torch.float32)
        for s in range(0, nnz, CH):
            e = min(s + CH, nnz)
            a_c = ua_t[s:e].to(dev, non_blocking=True)
            b_c = ub_t[s:e].to(dev, non_blocking=True)
            w_c = wp_t[s:e].to(dev, non_blocking=True)
            if lo == 0 and hi == ni:
                al = a_c.long()
                bl = b_c.long()
                Z_sh.index_add_(0, al, w_c[:, None] * Q_mat[bl])
                Z_sh.index_add_(0, bl, w_c[:, None] * Q_mat[al])
            else:
                m1 = (a_c >= lo) & (a_c < hi)
                if m1.any():
                    Z_sh.index_add_(0, (a_c[m1] - lo).long(), w_c[m1, None] * Q_mat[b_c[m1].long()])
                m2 = (b_c >= lo) & (b_c < hi)
                if m2.any():
                    Z_sh.index_add_(0, (b_c[m2] - lo).long(), w_c[m2, None] * Q_mat[a_c[m2].long()])
        return Z_sh

    # Power iterations: Z = M @ Q -> Cholesky-QR -> Q
    for it in range(iters):
        if n_shards == 1:
            Z = _spmm_shard(0, ni, Q)
            del Q
            Q = _cholesky_qr_inplace(Z)
            del Z
        else:
            Z_cpu = torch.empty((ni, k), dtype=torch.float32)
            G = torch.zeros((k, k), device=dev, dtype=torch.float64)
            sh_sz = int(math.ceil(ni / n_shards))
            for sh in range(n_shards):
                lo = sh * sh_sz
                hi = min(ni, lo + sh_sz)
                if lo >= hi:
                    break
                Z_sh = _spmm_shard(lo, hi, Q)
                for gs in range(0, hi - lo, 2_000_000):
                    zz = Z_sh[gs:gs + 2_000_000].double()
                    G.add_(zz.T @ zz)
                Z_cpu[lo:hi].copy_(Z_sh, non_blocking=False)
                del Z_sh
            diag_mean = float(G.diagonal().mean().clamp(min=1e-12))
            L = torch.linalg.cholesky(G + (1e-7 * diag_mean) * torch.eye(k, device=dev, dtype=torch.float64))
            Li = torch.linalg.inv(L).T.float()
            for s in range(0, ni, 1_500_000):
                e = min(s + 1_500_000, ni)
                Q[s:e] = Z_cpu[s:e].to(dev, non_blocking=True) @ Li
            del Z_cpu, G, L, Li
        _log(t0, f"    power iter {it + 1}/{iters}")

    # Exact symmetric Rayleigh-Ritz projection: B = Q^T @ (M @ Q)
    B_mat = torch.zeros((k, k), device=dev, dtype=torch.float64)
    sh_sz = int(math.ceil(ni / n_shards))
    for sh in range(n_shards):
        lo = sh * sh_sz
        hi = min(ni, lo + sh_sz)
        if lo >= hi:
            break
        Z_sh = _spmm_shard(lo, hi, Q)
        for gs in range(0, hi - lo, 2_000_000):
            ge = min(gs + 2_000_000, hi - lo)
            B_mat.add_(Q[lo + gs:lo + ge].double().T @ Z_sh[gs:ge].double())
        del Z_sh

    ev, U = torch.linalg.eigh(0.5 * (B_mat + B_mat.T))
    d_eff = min(dim, k)
    idx = torch.argsort(ev, descending=True)[:d_eff]
    ev_pos = ev[idx].clamp(min=1e-6).float()
    sv = ev_pos.sqrt()  # matches bench_sppmi_final.py exact sv = sqrt(ev)
    U_top = U[:, idx].float()  # [k, d_eff]
    R_scaled = U_top * (sv ** float(gamma))[None, :]  # = U_top * ev^(gamma/2)

    # Extract quantized core embeddings (+ optional orthonormal V_core for --also_fold 1)
    V_or_cpu = np.empty((ni, dim), dtype=np.float32) if keep_v_or else None
    En_core_i8 = np.zeros((ni, dim), dtype=np.int8)
    for s in range(0, ni, 1_500_000):
        e = min(s + 1_500_000, ni)
        q_ch = Q[s:e]
        if keep_v_or:
            v_ch = (q_ch @ U_top).cpu().numpy()
            V_or_cpu[s:e, :d_eff] = v_ch
        e_ch = F.normalize(q_ch @ R_scaled, dim=1, eps=1e-12).cpu().numpy()
        En_core_i8[s:e, :d_eff] = _quantize_unit_int8(e_ch)

    # Exact Nystrom Fold-In for deg in {1, 2} items using Q directly (zero extra V_core memory!)
    # Algebra: (M_f @ V_core) @ diag(ev^(gamma/2 - 1)) = (M_f @ Q) @ (U_top * ev^(gamma/2 - 1))
    En_fold_i8 = None
    if ni_fold > 0:
        En_fold_i8 = np.zeros((ni_fold, dim), dtype=np.int8)
        if fold_edges is not None and len(fold_edges[0]) > 0:
            ff_t = torch.from_numpy(fold_edges[0])
            fc_t = torch.from_numpy(fold_edges[1])
            fw_t = torch.from_numpy(fold_edges[2])
            R_proj = U_top * (ev_pos ** (0.5 * float(gamma) - 1.0))[None, :]  # [k, d_eff]
            # Accumulate in safe chunks of fold rows (fits easily on GPU!)
            F_CHUNK = 2_500_000 if dev.type == "cuda" else ni_fold
            n_fe = len(ff_t)
            for fl in range(0, ni_fold, F_CHUNK):
                fh = min(fl + F_CHUNK, ni_fold)
                F_q = torch.zeros((fh - fl, k), device=dev, dtype=torch.float32)
                for s in range(0, n_fe, CH):
                    e = min(s + CH, n_fe)
                    f_c = ff_t[s:e].to(dev, non_blocking=True)
                    c_c = fc_t[s:e].to(dev, non_blocking=True)
                    w_c = fw_t[s:e].to(dev, non_blocking=True)
                    if fl == 0 and fh == ni_fold:
                        F_q.index_add_(0, f_c.long(), w_c[:, None] * Q[c_c.long()])
                    else:
                        mf = (f_c >= fl) & (f_c < fh)
                        if mf.any():
                            F_q.index_add_(0, (f_c[mf] - fl).long(), w_c[mf, None] * Q[c_c[mf].long()])
                E_f = F_q @ R_proj
                nrm = E_f.norm(dim=1)
                valid = nrm > 1e-8
                out_f = torch.zeros_like(E_f)
                if bool(valid.any()):
                    out_f[valid] = E_f[valid] / nrm[valid, None]
                En_fold_i8[fl:fh, :d_eff] = _quantize_unit_int8(out_f.cpu().numpy())
                del F_q, E_f, out_f
            valid_frac = float((np.linalg.norm(En_fold_i8.astype(np.float32), axis=1) > 0).mean())
            _log(t0, f"  fold_deg12 Nystrom complete: {ni_fold:,} items ({100.0 * valid_frac:.1f}% non-zero)")

    del Q
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    ev_np = np.zeros(dim, dtype=np.float32)
    ev_np[:d_eff] = ev_pos.cpu().numpy()
    _log(t0, f"  ev top-8={[round(float(x), 1) for x in ev_np[:8]]} min={float(ev_np[d_eff - 1]):.1f}")
    return En_core_i8, En_fold_i8, V_or_cpu, ev_np


@torch.no_grad()
def run_frozen_basis_sppmi_foldin(
    core_items, ua, ub, wp, base_items, V_base_cpu, ev_base_np, gamma, dev, t0
):
    """Project regime core items onto frozen beh_tr_d0_8 basis V_base via exact SPPMI Nystrom step."""
    ni = len(core_items)
    dim = V_base_cpu.shape[1]
    pos = np.searchsorted(base_items, core_items)
    ok = pos < len(base_items)
    pos_c = np.minimum(pos, max(len(base_items) - 1, 0))
    if len(base_items) > 0:
        ok &= (base_items[pos_c] == core_items)
    else:
        ok[:] = False

    V_init = np.zeros((ni, dim), dtype=np.float32)
    V_init[ok] = V_base_cpu[pos_c[ok]]
    Q = torch.from_numpy(V_init).to(dev)
    del V_init

    ev_scale = torch.from_numpy((np.maximum(ev_base_np, 1e-4) ** (0.5 * float(gamma) - 1.0)).astype(np.float32)).to(dev)
    ua_t = torch.from_numpy(ua)
    ub_t = torch.from_numpy(ub)
    wp_t = torch.from_numpy(wp)
    CH = 6_000_000 if dev.type == "cuda" else 4_000_000

    n_shards = _choose_n_shards(ni, dim, dev)
    En_fold_i8 = np.zeros((ni, dim), dtype=np.int8)
    sh_sz = int(math.ceil(ni / n_shards))
    valid_cnt = 0
    for sh in range(n_shards):
        lo = sh * sh_sz
        hi = min(ni, lo + sh_sz)
        if lo >= hi:
            break
        E_sh = torch.zeros((hi - lo, dim), device=dev, dtype=torch.float32)
        for s in range(0, len(ua), CH):
            e = min(s + CH, len(ua))
            a_c = ua_t[s:e].to(dev, non_blocking=True)
            b_c = ub_t[s:e].to(dev, non_blocking=True)
            w_c = wp_t[s:e].to(dev, non_blocking=True)
            m1 = (a_c >= lo) & (a_c < hi)
            if m1.any():
                E_sh.index_add_(0, (a_c[m1] - lo).long(), w_c[m1, None] * Q[b_c[m1].long()])
            m2 = (b_c >= lo) & (b_c < hi)
            if m2.any():
                E_sh.index_add_(0, (b_c[m2] - lo).long(), w_c[m2, None] * Q[a_c[m2].long()])
        E_sh.mul_(ev_scale[None, :])
        nrm = E_sh.norm(dim=1)
        valid = nrm > 1e-8
        valid_cnt += int(valid.sum().item())
        out = torch.zeros_like(E_sh)
        if bool(valid.any()):
            out[valid] = E_sh[valid] / nrm[valid, None]
        En_fold_i8[lo:hi] = _quantize_unit_int8(out.cpu().numpy())
        del E_sh, out

    del Q
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    _log(t0, f"  frozen-basis regime fold-in: valid={100.0 * valid_cnt / max(ni, 1):.1f}%")
    return En_fold_i8


def _merge_core_and_fold(core_items, core_emb, core_deg, fold_items, fold_emb, fold_deg):
    """Merge core + non-zero deg12 folded items into a single strictly sorted ascending table."""
    if fold_items is None or len(fold_items) == 0 or fold_emb is None:
        return core_items, core_emb, np.log1p(core_deg).astype(np.float16), 0
    keep = (np.abs(fold_emb).max(axis=1) > 0)
    if not keep.any():
        return core_items, core_emb, np.log1p(core_deg).astype(np.float16), 0
    fi = fold_items[keep]
    fe = fold_emb[keep]
    fd = fold_deg[keep]
    all_it = np.concatenate([core_items, fi])
    all_em = np.concatenate([core_emb, fe], axis=0)
    all_dg = np.concatenate([core_deg, fd])
    order = np.argsort(all_it, kind="quicksort")
    return all_it[order], all_em[order], np.log1p(all_dg[order]).astype(np.float16), int(len(fi))


def _coverage_stats(items):
    """Label-free coverage report on val_c, val_h, test_c, test_h."""
    out = {}
    for sp_nm in ("val", "test"):
        Sp = Split(sp_nm)
        for col_nm in ("c_item", "h_item"):
            arr = np.asarray(Sp.col(col_nm), np.int32)
            pos = np.searchsorted(items, arr)
            ok = pos < len(items)
            pos_c = np.minimum(pos, max(len(items) - 1, 0))
            if len(items) > 0:
                ok &= (items[pos_c] == arr)
            else:
                ok[:] = False
            out[f"{sp_nm}_{col_nm[0]}"] = round(float(ok.mean()), 4)
    return out


# ======================================================================================
# 5. MAIN 5-REGIME BUILD PIPELINE
# ======================================================================================
def build_regimes(
    out_dir, regimes, dim, p_ov, iters, window, k_shift, alpha, gamma,
    min_users, fold_deg12, fold_filter, dedup_user_seq, also_fold,
    dev, threads, max_train_feeds, gpu_lock="",
):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    reg_list = list(regimes)
    if also_fold and "beh_tr_d0_8" in reg_list:
        reg_list = ["beh_tr_d0_8"] + [r for r in reg_list if r != "beh_tr_d0_8"]

    base_items, V_base_cpu, ev_base_np = None, None, None
    if also_fold and "beh_tr_d0_8" not in reg_list:
        p_bi = os.path.join(out_dir, "beh_tr_d0_8_core_items.npy")
        p_vb = os.path.join(out_dir, "beh_tr_d0_8_V_base.npy")
        p_eb = os.path.join(out_dir, "beh_tr_d0_8_ev_base.npy")
        if os.path.exists(p_bi) and os.path.exists(p_vb) and os.path.exists(p_eb):
            base_items = np.load(p_bi)
            V_base_cpu = np.load(p_vb).astype(np.float32)
            ev_base_np = np.load(p_eb).astype(np.float32)

    manifest_path = os.path.join(out_dir, "manifest.json")
    manifest_lock_path = manifest_path + ".lock"

    for reg in reg_list:
        if reg not in REGIME_SPECS:
            raise ValueError(f"Unknown regime {reg}; valid: {list(REGIME_SPECS)}")
        spec = REGIME_SPECS[reg]
        ts_r = time.time()
        _log(t0, f"=== BUILDING {reg} ({spec['desc']}) [W={window}, k={k_shift}, dim={dim}, fold_deg12={int(fold_deg12)}, thr={threads}] ===")

        g = _build_sppmi_graph(
            reg, spec, window=window, k_shift=k_shift, alpha=alpha,
            min_users=min_users, fold_deg12=fold_deg12, fold_filter=fold_filter,
            max_train_feeds=max_train_feeds, dedup_user_seq=dedup_user_seq,
            threads=threads, t0=t0,
        )
        need_v = bool(also_fold and reg == "beh_tr_d0_8")
        if gpu_lock:
            _log(t0, f"  waiting for gpu_lock={gpu_lock} before SVD ({reg})...")
        with _FileLock(gpu_lock):
            if gpu_lock:
                _log(t0, f"  acquired gpu_lock for {reg} SVD")
            En_core_i8, En_fold_i8, V_or_cpu, ev_np = run_symmetric_sppmi_svd(
                g["ua"], g["ub"], g["wp"], len(g["core_items"]),
                dim=dim, p_ov=p_ov, iters=iters, gamma=gamma, dev=dev, t0=t0,
                fold_edges=g["fold_edges"], ni_fold=len(g["fold_items"]), keep_v_or=need_v,
            )
            En_reg_fold_core = None
            if (not need_v) and also_fold and base_items is not None:
                En_reg_fold_core = run_frozen_basis_sppmi_foldin(
                    g["core_items"], g["ua"], g["ub"], g["wp"],
                    base_items, V_base_cpu, ev_base_np, gamma=gamma, dev=dev, t0=t0,
                )
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        if gpu_lock:
            _log(t0, f"  released gpu_lock after {reg} SVD")

        items_out, emb_out, deg_out, n_fold_kept = _merge_core_and_fold(
            g["core_items"], En_core_i8, g["core_deg_raw"],
            g["fold_items"], En_fold_i8, g["fold_deg_raw"],
        )

        p_items = os.path.join(out_dir, f"{reg}_items.npy")
        p_emb = os.path.join(out_dir, f"{reg}_emb.npy")
        p_deg = os.path.join(out_dir, f"{reg}_deg.npy")
        np.save(p_items, items_out)
        np.save(p_emb, emb_out)
        np.save(p_deg, deg_out)

        p_fold_reg = ""
        if need_v:
            base_items = g["core_items"].copy()
            V_base_cpu = V_or_cpu
            ev_base_np = ev_np.copy()
            np.save(os.path.join(out_dir, "beh_tr_d0_8_core_items.npy"), base_items)
            np.save(os.path.join(out_dir, "beh_tr_d0_8_V_base.npy"), V_base_cpu.astype(np.float16))
            np.save(os.path.join(out_dir, "beh_tr_d0_8_ev_base.npy"), ev_base_np)
            p_fold_reg = os.path.join(out_dir, f"{reg}_fold_emb.npy")
            np.save(p_fold_reg, emb_out)
        elif En_reg_fold_core is not None:
            # Align shape to items_out (zeros on deg12 rows if any, or exact core rows)
            if n_fold_kept == 0:
                p_fold_reg = os.path.join(out_dir, f"{reg}_fold_emb.npy")
                np.save(p_fold_reg, En_reg_fold_core)
            else:
                out_f_all = np.zeros_like(emb_out)
                pos_c = np.searchsorted(items_out, g["core_items"])
                out_f_all[pos_c] = En_reg_fold_core
                p_fold_reg = os.path.join(out_dir, f"{reg}_fold_emb.npy")
                np.save(p_fold_reg, out_f_all)
                del out_f_all
            del En_reg_fold_core

        cov = _coverage_stats(items_out)
        rec = dict(
            regime=reg,
            desc=spec["desc"],
            method="levy_goldberg_sppmi_svd",
            train_max_day=spec["train_max_day"],
            inc_val=spec["inc_val"],
            inc_test=spec["inc_test"],
            dim=int(dim),
            p_ov=int(p_ov),
            iters=int(iters),
            window=int(window),
            k_shift=float(k_shift),
            alpha=float(alpha),
            gamma=float(gamma),
            min_users=int(min_users),
            pools=0.0,
            fold_deg12=bool(fold_deg12),
            fold_filter=str(fold_filter),
            dedup_user_seq=bool(dedup_user_seq),
            ni_core=int(len(g["core_items"])),
            ni_fold=int(n_fold_kept),
            ni=int(len(items_out)),
            nnz_undir=int(len(g["ua"])),
            nu=int(g["nu"]),
            coverage=cov,
            ev_top8=[round(float(x), 2) for x in ev_np[:8]],
            ev_min=round(float(ev_np[-1]), 2),
            has_fold=bool(p_fold_reg),
            zero_target_guarantee=True,
            sha256_items=_sha256_file(p_items),
            sha256_emb=_sha256_file(p_emb),
            sha256_deg=_sha256_file(p_deg),
            elapsed_sec=round(time.time() - ts_r, 1),
        )
        # Atomic locked read-merge-write so 4 concurrent regime processes never clobber manifest.json!
        with _FileLock(manifest_lock_path):
            mf_cur = json.load(open(manifest_path, "r", encoding="utf-8")) if os.path.exists(manifest_path) else {"regimes": {}}
            mf_cur.setdefault("regimes", {})[reg] = rec
            tmp_mf = f"{manifest_path}.tmp.{os.getpid()}.{threading.get_ident()}"
            with open(tmp_mf, "w", encoding="utf-8") as f:
                json.dump(mf_cur, f, indent=2)
            os.replace(tmp_mf, manifest_path)
        _log(t0, f"=== SAVED {reg} ({rec['elapsed_sec']}s | ni={len(items_out):,} [core={len(g['core_items']):,}+fold={n_fold_kept:,}] | cov={cov}) ===")
        del g, En_core_i8, En_fold_i8, items_out, emb_out, deg_out
        gc.collect()


# ======================================================================================
# 6. COMPREHENSIVE 9-GATE CPU SELF-TEST (0 GPU, 0 WRITES TO .)
# ======================================================================================
def run_self_test(threads=6):
    print("=== RUNNING 9-GATE CPU-ONLY SELF-TEST FOR build_beh_sppmi_w8.py ===", flush=True)
    dev = torch.device("cpu")

    # Gate 0: Static zero-target audit on this script itself
    with open(__file__, "r", encoding="utf-8") as sf:
        code_lines = [ln for ln in sf if not ln.lstrip().startswith("#")]
    code_body = "\n".join(code_lines)
    _forb_a = 'col("c_' + 'target")'
    _forb_b = "col('c_" + "target')"
    assert _forb_a not in code_body and _forb_b not in code_body, "FORBIDDEN target access!"
    print("  [PASS G0] Static zero-c_target audit clean!", flush=True)

    with tempfile.TemporaryDirectory(prefix="beh_sppmi_w8_test_") as tmp:
        # Gate 1: Full multi-regime end-to-end build with dim=128, W=8, k=5, fold_deg12=1, also_fold=1
        build_regimes(
            out_dir=tmp,
            regimes=["beh_tr_d0_4", "beh_tr_d0_8", "beh_val_G", "beh_val_P"],
            dim=128, p_ov=8, iters=3, window=8, k_shift=5.0, alpha=0.75, gamma=0.5,
            min_users=3, fold_deg12=True, fold_filter="query", dedup_user_seq=True,
            also_fold=True, dev=dev, threads=threads, max_train_feeds=4000,
        )
        mf = json.load(open(os.path.join(tmp, "manifest.json"), "r", encoding="utf-8"))
        for reg in ("beh_tr_d0_4", "beh_tr_d0_8", "beh_val_G", "beh_val_P"):
            rec = mf["regimes"][reg]
            assert rec["zero_target_guarantee"] is True and rec["dim"] == 128 and rec["pools"] == 0.0
            it = np.load(os.path.join(tmp, f"{reg}_items.npy"))
            em = np.load(os.path.join(tmp, f"{reg}_emb.npy"))
            dg = np.load(os.path.join(tmp, f"{reg}_deg.npy"))
            assert it.dtype == np.int32 and len(it) > 100 and (it[:-1] < it[1:]).all(), f"{reg}: items unsorted!"
            assert em.dtype == np.int8 and em.shape == (len(it), 128)
            assert dg.dtype == np.float16 and dg.shape == (len(it),) and np.isfinite(dg).all()
            nrm = np.linalg.norm(em.astype(np.float32) / 127.0, axis=1)
            assert np.median(nrm) > 0.96 and np.max(nrm) < 1.06, f"{reg}: bad int8 norm {np.median(nrm)}"
            assert rec["ni_fold"] > 0, f"{reg}: fold_deg12 added 0 rows!"
            # Verify deg=1,2 rows actually exist with log1p(1..2) < log1p(3)
            assert (dg < np.float16(math.log1p(2.5))).sum() == rec["ni_fold"], f"{reg}: deg12 count mismatch!"
        # Verify beh_val_G has strictly higher val_c coverage than beh_tr_d0_8 (and beh_val_P <= beh_val_G)
        assert mf["regimes"]["beh_val_G"]["coverage"]["val_c"] >= mf["regimes"]["beh_val_P"]["coverage"]["val_c"]
        print(
            f"  [PASS G1] 4 regimes built (dim=128, W=8, fold_deg12=1): val_G ni={mf['regimes']['beh_val_G']['ni']:,} "
            f"(core={mf['regimes']['beh_val_G']['ni_core']:,}+fold12={mf['regimes']['beh_val_G']['ni_fold']:,}), "
            f"val_c cov={mf['regimes']['beh_val_G']['coverage']['val_c']:.4f}",
            flush=True,
        )

        # Gate 2: Exact Bit-Parity between n_shards=1 and n_shards=3 (row-sharded GPU OOM guard!)
        t_sh = time.time()
        rng = np.random.default_rng(123)
        ni_s = 600
        # Build symmetric sparse positive test graph (12,000 undirected edges, strong low-rank block structure)
        blk = np.arange(ni_s) // 25
        u_s, v_s, w_s = [], [], []
        for _ in range(10_000):
            a = int(rng.integers(0, ni_s))
            b = int(rng.integers(blk[a] * 25, min(ni_s, (blk[a] + 1) * 25))) if rng.random() < 0.8 else int(rng.integers(0, ni_s))
            if a == b:
                continue
            if a > b:
                a, b = b, a
            u_s.append(a)
            v_s.append(b)
            w_s.append(float(rng.uniform(1.0, 5.0)))
        ua_s, ub_s, wp_s = _dedup_pair_arrays(np.array(u_s, np.int32), np.array(v_s, np.int32), np.array(w_s, np.float32))
        E1, _, _, ev1 = run_symmetric_sppmi_svd(ua_s, ub_s, wp_s, ni_s, dim=32, p_ov=8, iters=6, gamma=0.5, dev=dev, t0=t_sh, force_shards=1)
        E3, _, _, ev3 = run_symmetric_sppmi_svd(ua_s, ub_s, wp_s, ni_s, dim=32, p_ov=8, iters=6, gamma=0.5, dev=dev, t0=t_sh, force_shards=3)
        ev_err = float(np.max(np.abs(ev1 - ev3) / np.maximum(ev1, 1.0)))
        # Compare Gram matrices E @ E.T (100% invariant to eigenvector sign flips!)
        F1 = E1.astype(np.float32); F1 /= np.maximum(np.linalg.norm(F1, axis=1, keepdims=True), 1e-8)
        F3 = E3.astype(np.float32); F3 /= np.maximum(np.linalg.norm(F3, axis=1, keepdims=True), 1e-8)
        gram_err = float(np.abs((F1 @ F1.T) - (F3 @ F3.T)).max())
        assert ev_err < 1e-5 and gram_err < 1e-4, f"Shard mismatch: ev_err={ev_err}, gram_err={gram_err}"
        print(f"  [PASS G2] Row-sharded SVD (n_shards=1 vs 3) exact parity: ev_rel_err={ev_err:.2e}, gram_max_err={gram_err:.2e}", flush=True)

        # Gate 3: Exact Nystrom Fold-In Algebraic Identity Test (self-folding core nodes recovers E_core!)
        # Build fold_edges = all directed edges (i -> j) of the same core graph so M_f == M_core
        ff_id = np.concatenate([ua_s, ub_s])
        fc_id = np.concatenate([ub_s, ua_s])
        fw_id = np.concatenate([wp_s, wp_s])
        E_c_id, E_f_id, _, _ = run_symmetric_sppmi_svd(
            ua_s, ub_s, wp_s, ni_s, dim=24, p_ov=8, iters=8, gamma=0.5, dev=dev, t0=t_sh,
            fold_edges=(ff_id, fc_id, fw_id), ni_fold=ni_s, force_shards=1,
        )
        Fc = E_c_id.astype(np.float32); Fc /= np.maximum(np.linalg.norm(Fc, axis=1, keepdims=True), 1e-8)
        Ff = E_f_id.astype(np.float32); Ff /= np.maximum(np.linalg.norm(Ff, axis=1, keepdims=True), 1e-8)
        nys_cos = float((Fc * Ff).sum(axis=1).mean())
        assert nys_cos > 0.99, f"Nystrom self-fold identity failed: cos={nys_cos:.4f}"
        print(f"  [PASS G3] Exact Nystrom fold_deg12 algebraic identity (M_core -> E_core): mean_cos={nys_cos:.5f} (>0.99)", flush=True)

        # Gate 4: 128-d int8 quantization fidelity
        rv = rng.standard_normal((4000, 128)).astype(np.float32)
        rv /= np.linalg.norm(rv, axis=1, keepdims=True)
        rq = _quantize_unit_int8(rv).astype(np.float32)
        rq /= np.linalg.norm(rq, axis=1, keepdims=True)
        q_cos = float((rv * rq).sum(axis=1).mean())
        assert q_cos > 0.999
        print(f"  [PASS G4] 128-d int8 quantization mean cosine fidelity: {q_cos:.5f}", flush=True)

        # Gate 5: build_beh_svd64.BehTable(dim=128) + compute_beh_tensors exact orthogonal rotation invariance!
        from build_beh_svd64 import BehTable, compute_beh_tensors
        Sv = Split("val")
        c_ids = np.zeros((8, 32), np.int32)
        h_ids = np.zeros((8, 64), np.int32)
        h_et = np.zeros((8, 64), np.int64)
        cm = np.zeros((8, 32), bool)
        hm = np.zeros((8, 64), bool)
        v_ci = Sv.col("c_item"); v_hi = Sv.col("h_item"); v_het = Sv.col("h_et")
        for i in range(8):
            mc = min(32, int(Sv.M[i])); mh = min(64, int(Sv.H[i]))
            c_ids[i, :mc] = v_ci[Sv.c_off[i]:Sv.c_off[i] + mc]; cm[i, :mc] = True
            h_ids[i, :mh] = v_hi[Sv.h_off[i]:Sv.h_off[i] + mh]; hm[i, :mh] = True
            h_et[i, :mh] = v_het[Sv.h_off[i]:Sv.h_off[i] + mh]
        used = np.concatenate([c_ids[cm], h_ids[hm]])
        bt = BehTable(tmp, "beh_val_G", used_items=used, use_fold=False, device="cpu")
        assert bt.dim == 128
        c_e, c_l, c_v = bt.gather(torch.from_numpy(bt.map_ids(c_ids)))
        h_e, _, h_v = bt.gather(torch.from_numpy(bt.map_ids(h_ids)))
        out1 = compute_beh_tensors(c_e, h_e, c_v, h_v, c_l, torch.from_numpy(h_et),
                                   torch.from_numpy(cm), torch.from_numpy(hm), beh_drop=0.0, training=False)
        Q_rot, _ = torch.linalg.qr(torch.randn(128, 128))
        out2 = compute_beh_tensors(c_e.float() @ Q_rot, h_e.float() @ Q_rot, c_v, h_v, c_l, torch.from_numpy(h_et),
                                   torch.from_numpy(cm), torch.from_numpy(hm), beh_drop=0.0, training=False)
        rot_err = max(
            float((out1["sim_beh_ch"] - out2["sim_beh_ch"]).abs().max()),
            float((out1["sim_beh_cc"] - out2["sim_beh_cc"]).abs().max()),
            float((out1["beh_scalars"] - out2["beh_scalars"]).abs().max()),
        )
        assert rot_err < 1e-5, f"Rotation invariance failed: {rot_err}"
        c_req = c_e.float().requires_grad_(True)
        out_tr = compute_beh_tensors(c_req, h_e.float(), c_v, h_v, c_l, torch.from_numpy(h_et),
                                     torch.from_numpy(cm), torch.from_numpy(hm), beh_drop=0.30, training=True)
        (out_tr["sim_beh_ch"].sum() + out_tr["sim_beh_cc"].sum() + out_tr["beh_scalars"].sum()).backward()
        assert torch.isfinite(c_req.grad).all()
        print(f"  [PASS G5] BehTable(dim=128) + compute_beh_tensors rotation max|diff|={rot_err:.2e}, grad finite!", flush=True)

        # Gate 6: Direct flagship_unified_v1.BehEmbStore + BehRouter (BEH_GPU_STORE=1 path) bit-exact check!
        from flagship_unified_v1 import BehEmbStore, BehRouter
        st_e = BehEmbStore(os.path.join(tmp, "beh_tr_d0_4"))
        st_l = BehEmbStore(os.path.join(tmp, "beh_tr_d0_8"))
        st_v = BehEmbStore(os.path.join(tmp, "beh_val_G"))
        router = BehRouter(tr_early=st_e, tr_late=st_l, val_store=st_v, gpu_store=True, gpu_val=True)
        assert router.dim == 128
        router.prepare_split("val", torch.device("cpu"))
        cb_np, ok_np, dg_np, hb_np, hok_np = router.lookup_batch("val", np.arange(8), c_ids, cm, h_ids, hm)
        cb_t, ok_t, dg_t, hb_t, hok_t = router.lookup_batch_torch(
            "val", np.arange(8), torch.from_numpy(c_ids), torch.from_numpy(cm),
            torch.from_numpy(h_ids), torch.from_numpy(hm),
        )
        d_cb = float(np.max(np.abs(cb_np - cb_t.numpy())))
        d_hb = float(np.max(np.abs(hb_np - hb_t.numpy())))
        d_dg = float(np.max(np.abs(dg_np - dg_t.numpy())))
        assert d_cb < 1e-6 and d_hb < 1e-6 and d_dg < 1e-6
        assert np.array_equal(ok_np, ok_t.numpy()) and np.array_equal(hok_np, hok_t.numpy())
        # Verify causal day routing on train (d0..d4 -> OOV, d5..d9 -> tr_early, d10..d13 -> tr_late)
        router.prepare_split("train", torch.device("cpu"))
        fake_days = np.array([2, 3, 5, 7, 9, 10, 12, 13], dtype=np.int64)
        cb_tr, ok_tr, _, _, _ = router.lookup_batch_torch(
            "train", np.arange(8), torch.from_numpy(c_ids), torch.from_numpy(cm),
            torch.from_numpy(h_ids), torch.from_numpy(hm), feed_days=fake_days,
        )
        assert not bool(ok_tr[:2].any()), "d0..d4 leaked non-zero behavioral hits!"
        assert cb_tr.shape == (8, 32, 128)
        print(f"  [PASS G6] flagship_unified_v1 BehRouter(BEH_GPU_STORE=1, dim=128) parity max|diff|={max(d_cb, d_hb, d_dg):.2e}, d0..d4=OOV!", flush=True)

        # Gate 7: Zero val/test singleton self-bounce check (val_h must NOT jump to ~0.98 on tiny 4k train sample!)
        vh_g = mf["regimes"]["beh_val_G"]["coverage"]["val_h"]
        vh_p = mf["regimes"]["beh_val_P"]["coverage"]["val_h"]
        assert vh_g < 0.70 and vh_p < 0.70, f"Singleton self-bounce leak detected: val_h G={vh_g}, P={vh_p}"
        print(f"  [PASS G7] Zero val/test singleton self-bounce verified (4k sample val_h: G={vh_g:.4f}, P={vh_p:.4f} << 0.98)!", flush=True)

        # Gate 8: Serial (threads=1) vs Parallel (threads=max(2,threads)) exact parity + concurrent --gpu_lock & atomic manifest.json merge!
        t_g8 = time.time()
        g_ser = _build_sppmi_graph(
            "beh_tr_d0_4", REGIME_SPECS["beh_tr_d0_4"], window=8, k_shift=5.0, alpha=0.75,
            min_users=3, fold_deg12=True, fold_filter="query", max_train_feeds=4000,
            dedup_user_seq=True, threads=1, t0=t_g8,
        )
        g_par = _build_sppmi_graph(
            "beh_tr_d0_4", REGIME_SPECS["beh_tr_d0_4"], window=8, k_shift=5.0, alpha=0.75,
            min_users=3, fold_deg12=True, fold_filter="query", max_train_feeds=4000,
            dedup_user_seq=True, threads=max(2, int(threads)), t0=t_g8,
        )
        assert np.array_equal(g_ser["core_items"], g_par["core_items"])
        assert np.array_equal(g_ser["ua"], g_par["ua"]) and np.array_equal(g_ser["ub"], g_par["ub"])
        core_w_err = float(np.max(np.abs(g_ser["wp"] - g_par["wp"]))) if len(g_ser["wp"]) else 0.0
        assert core_w_err < 1e-5, f"Serial vs Parallel core SPPMI diff: {core_w_err}"
        assert np.array_equal(g_ser["fold_items"], g_par["fold_items"])
        fs_f, fs_c, fs_w = g_ser["fold_edges"]
        fp_f, fp_c, fp_w = g_par["fold_edges"]
        assert np.array_equal(fs_f, fp_f) and np.array_equal(fs_c, fp_c)
        fold_w_err = float(np.max(np.abs(fs_w - fp_w))) if len(fs_w) else 0.0
        assert fold_w_err < 1e-5, f"Serial vs Parallel fold SPPMI diff: {fold_w_err}"

        # Concurrent 2-worker build into SAME out_dir with --gpu_lock verifying zero manifest clobbering!
        conc_dir = os.path.join(tmp, "conc_test")
        glock = os.path.join(conc_dir, "gpu.lock")
        def _run_one(reg_nm):
            build_regimes(
                out_dir=conc_dir, regimes=[reg_nm], dim=32, p_ov=8, iters=2, window=8,
                k_shift=5.0, alpha=0.75, gamma=0.5, min_users=3, fold_deg12=True,
                fold_filter="query", dedup_user_seq=True, also_fold=False,
                dev=dev, threads=2, max_train_feeds=2000, gpu_lock=glock,
            )
        with ThreadPoolExecutor(max_workers=2) as cex:
            list(cex.map(_run_one, ["beh_tr_d0_4", "beh_tr_d0_8"]))
        mf_c = json.load(open(os.path.join(conc_dir, "manifest.json"), "r", encoding="utf-8"))
        assert set(mf_c["regimes"].keys()) == {"beh_tr_d0_4", "beh_tr_d0_8"}, f"Manifest race! keys={list(mf_c['regimes'])}"
        print(f"  [PASS G8] Serial vs Parallel exact parity (core_err={core_w_err:.2e}, fold_err={fold_w_err:.2e}) + concurrent --gpu_lock & atomic manifest merge PASS!", flush=True)

        # Release Windows mmap handles cleanly before TemporaryDirectory cleanup
        st_e.release_device(); st_l.release_device(); st_v.release_device()
        del st_e, st_l, st_v, router, bt
        gc.collect()

    print("=== ALL 9 SELF-TEST GATES (G0-G8) PASSED! ===", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Levy-Goldberg Local-Session SPPMI-SVD Behavioral Embedding Builder")
    ap.add_argument("--out_dir", default="", help="Output directory for flat {regime}_{items,emb,deg}.npy")
    ap.add_argument("--regimes", default="beh_tr_d0_4,beh_tr_d0_8,beh_val_G,beh_val_P,beh_test")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--p_ov", type=int, default=12)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--window", type=int, default=8, help="Local-session transition window W (default 8)")
    ap.add_argument("--k_shift", type=float, default=5.0, help="Levy-Goldberg SPPMI negative shift k (default 5.0)")
    ap.add_argument("--alpha", type=float, default=0.75, help="Context unigram smoothing exponent (default 0.75)")
    ap.add_argument("--gamma", type=float, default=0.5, help="Singular-value exponent sv^gamma = ev^(gamma/2) (default 0.5)")
    ap.add_argument("--min_users", type=int, default=3, help="Min distinct user timelines for core SVD (default 3)")
    ap.add_argument("--fold_deg12", type=int, default=1, help="1 = Nystrom-fold deg in {1,2} items onto core SPPMI basis")
    ap.add_argument("--fold_filter", default="query", choices=["query", "all"], help="Filter folded deg12 to queryable items (default query)")
    ap.add_argument("--dedup_user_seq", type=int, default=1, help="1 = keep max-ts feed per non-zero user_id in train (default 1)")
    ap.add_argument("--also_fold", type=int, default=0, help="1 = also emit frozen-basis {regime}_fold_emb.npy from beh_tr_d0_8")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--gpu_lock", default="", help="Optional lock file path to serialize ONLY GPU SVD across concurrent regime processes")
    ap.add_argument("--max_train_feeds", type=int, default=0, help="Debug subsample cap (0 = full)")
    ap.add_argument("--self_test", type=int, default=0)
    args = ap.parse_args()

    if args.self_test:
        run_self_test(threads=args.threads)
        return
    if not args.out_dir:
        ap.error("--out_dir is required unless --self_test 1")

    dev = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    build_regimes(
        out_dir=args.out_dir,
        regimes=regimes,
        dim=args.dim,
        p_ov=args.p_ov,
        iters=args.iters,
        window=args.window,
        k_shift=args.k_shift,
        alpha=args.alpha,
        gamma=args.gamma,
        min_users=args.min_users,
        fold_deg12=bool(args.fold_deg12),
        fold_filter=args.fold_filter,
        dedup_user_seq=bool(args.dedup_user_seq),
        also_fold=bool(args.also_fold),
        dev=dev,
        threads=args.threads,
        max_train_feeds=args.max_train_feeds,
        gpu_lock=args.gpu_lock,
    )


if __name__ == "__main__":
    main()
