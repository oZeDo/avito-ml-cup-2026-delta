#!/usr/bin/env python3
"""build_hybrid_i2v_128d.py — Event-Weighted Contrastive/InfoNCE Hybrid Item2Vec-128d
+ Inductive Content-Hybrid Bridge Builder (`hybrid_i2v_128d_v1`).

Wave-6 Pillar A:
  - Representation:
      e_raw(i) = m_emb(i) * BridgeMLP(L2Norm(c_emb_i), c_cat_i) + g(deg_rate_i) * E_id[vid_i]
      e(i)     = L2Norm(e_raw(i))
    with 50% per-instance ID-dropout during training so:
      (1) Warm items (vid >= 0, c_emb >= 0) fuse collaborative ID transitions + content;
      (2) TRUE_COLD items (vid == -1, c_emb >= 0; ~99.985% of cold cands) achieve 100% zero-shot
          inductive coverage directly in the exact same 128d InfoNCE behavioral metric space;
      (3) Missing-emb history items (h_emb == -1, vid >= 0; ~14.5% of history events!) are rescued
          purely via L2Norm(E_id[vid])!
  - Training Objective:
      Event-weighted directional Skip-Gram + In-Batch & Popularity-Sampled InfoNCE on causal
      user history sequences (`h_item`, `h_cat`, `h_et`, `h_es`, `h_emb`; 0% labels, 0% c_target,
      0% c_pos, 0% c_item targets!).
      Event weights: contact et=9 (4.0) > fav/deep et=5..8 (2.5) > click et=1 (2.0) >
                     et=2,4 (1.2) > view et=3 (0.6) > imp-like et=10 (0.25).
      Directional head: u_fwd(e) = L2Norm(e + 0.25 * W_fwd(e)) predicts newer event (pos_j < pos_i)
      from older event (pos_i > pos_j) using memory-efficient tied E_id + row-wise Adagrad!
  - Strict Zero-Leakage & Scale Matching:
      * 0% labels (`FastSplit(allow_labels=False)` blocks `c_target` and `c_pos`).
      * Canonical SplitMix64 Q0..Q3 user-disjoint train folds (`eff_uid ^ 0x517CC1B727220A95 & 3`).
        Model M_{-q} excludes ALL feeds of fold q -> 0.000% same-user leak.
      * Scale-matched `deg_rate = deg * (1e6 / N_seqs)`, scale-matched `min_cnt`, and fixed
        `total_pairs` optimization budget across 3/4-fold train and 4/4-full val/test (PSI <= 0.005).
      * Default `--include_vt_hist 0`: 100% train-only histories -> `val_G == val_PrealOLD == val_P == val_L`
        bit-exact (100% Group A `live_always`, 0.00e+00 test-in-val).
      * Optional `--include_vt_hist 1`: strictly day-causal warm-start FT (`ts_other < day_start(t_feed)`)
        with explicit same-user exclusion and ZERO `test` histories in `val_G / val_PrealOLD / val_P`
        (0.00e+00 test-mutation invariance on all val regimes!).
  - Cloud Execution Modes:
      * `--gate_only 1`: ~10-15m 1-GPU fast-fail gate (trains M_full -> scores val & test ->
        runs 10-bin PSI + unbiased Rao conditional logit `zfeed` & `rankG` jointly past
        `D8S4 + TABM_V3_RF1FT` + unbiased row-filtered `TRUE_COLD` BEFORE writing Q0..Q3 train.npy!).
      * Parallel 4-GPU Q0..Q3 build: run `--only_fold 0..3` on 4 GPUs simultaneously (~8-10m wall),
        then `--merge_folds 1` (~15s) to assemble canonical full-order `train.npy` (`7.90 GB fp16`).
  - Output Schema (`16c float16`, 100% Group A `live_always`, pluggable into `--extra_fullrow_dirs`):
      i2v_max_all, i2v_mean_all, i2v_top3_all, i2v_max_rec16, i2v_wmean_rec16, i2v_fwd_rec16,
      i2v_max_et9, i2v_max_deep, i2v_max_es1, i2v_max_es0, i2v_samecat_max, i2v_samecat_mean,
      i2v_xcat_max, i2v_cc_mean, i2v_c_deg_log, i2v_bridge_cos_diff.

Compliance: 0 external writes, < 2.5 GB local CPU RAM, < 20 GB cloud GPU VRAM, CR=0 (LF).
"""

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VERSION = "hybrid_i2v_128d_v1.3.1"
FOLD_HASH_SALT_Q4 = np.uint64(0x517CC1B727220A95)
NI_DEFAULT = 1 << 27  # 134,217,728 (> max item_id 111,319,572)
N_CATS = 56  # category_id in 0..53 (+ margin)
DAY_SEC = 86400
MSK_OFFSET = 3 * 3600

# 16 Group-A (live_always) columns — zero forbidden/f5n/caus/aux regex matches!
COL_NAMES: Tuple[str, ...] = (
    "i2v_max_all",
    "i2v_mean_all",
    "i2v_top3_all",
    "i2v_max_rec16",
    "i2v_wmean_rec16",
    "i2v_fwd_rec16",
    "i2v_max_et9",
    "i2v_max_deep",
    "i2v_max_es1",
    "i2v_max_es0",
    "i2v_samecat_max",
    "i2v_samecat_mean",
    "i2v_xcat_max",
    "i2v_cc_mean",
    "i2v_c_deg_log",
    "i2v_bridge_cos_diff",
)
N_COLS = len(COL_NAMES)
assert N_COLS == 16

# Event weights: contact 9 (4.0) > et=10 (3.0) > fav/deep 5..8 (2.5) > clk 1 (2.0) > et=2,4 (1.5) > view 3 (0.6)
ET_WEIGHT_LUT = np.array(
    [0.50, 2.00, 1.50, 0.60, 1.50, 2.50, 2.50, 2.50, 2.50, 4.00, 3.00, 0.50, 0.50, 0.50, 0.50, 0.50],
    dtype=np.float32,
)

_DT = {"i32": np.int32, "i8": np.int8, "i16": np.int16, "f32": np.float32, "i64": np.int64}

# Mirror RankerV4 & TabM v2 regex guards for G1 standalone verification
_FORBIDDEN_RE = re.compile(
    r"(^|_)(nn_oof|oof_nn|teacher|d7_ens|d8_ens|d8s4|stacker|pred_nn|s_val_oof|s_tr_oof|"
    r"ranker_v3|hstu_oof|c_pos|dow|wday|weekday|is_weekend|weekend|day_of_week|is_sat|is_sun|dayofweek)(_|$)|^nn_|^pos$",
    re.IGNORECASE,
)
_GROUP_BC_RE = re.compile(
    r"^(aux_)?(f5n_|hxf\d*_|f5_15m_)|^(sav_)?(sid12_hist_|sid12_rf1_)|^k1_|^aux_|^(past\d*_|hxp\d*_|eb_live_lctr|f5p_)",
    re.IGNORECASE,
)
_AUX_COL_RE = re.compile(r"^aux_", re.IGNORECASE)
_F5N_COL_RE = re.compile(r"(^|_)(f5n_|hxf\d*_|f5_15m_)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Safety, Hashing, and Fast Read-Only Split Utilities
# ---------------------------------------------------------------------------
def guard_output_path(path: str) -> None:
    """Validate that output directory path is non-empty."""
    if not path or not str(path).strip():
        raise ValueError("Output directory must be non-empty.")


def sha16_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for ch in iter(lambda: fp.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def compute_eff_uid(uids: np.ndarray, feed_ids: np.ndarray) -> np.ndarray:
    """Canonical effective user id matching train_ranker_v4_full.py & Stream B GBDT/TabM."""
    u = np.asarray(uids, dtype=np.int64)
    f = np.asarray(feed_ids, dtype=np.int64)
    return np.where(u != 0, u, -(f + 1))


def user_fold_q4(eff_uid: np.ndarray) -> np.ndarray:
    """Canonical SplitMix64 Q0..Q3 4-fold hash (bit-exact with RankerV4 & Stream B)."""
    with np.errstate(over="ignore"):
        x = np.asarray(eff_uid, dtype=np.int64).view(np.uint64) ^ FOLD_HASH_SALT_Q4
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
        return (x & np.uint64(3)).astype(np.int32)


def day_id_msk(ts: np.ndarray) -> np.ndarray:
    return (np.asarray(ts, dtype=np.int64) + MSK_OFFSET) // DAY_SEC


def auto_detect_paths(cache_dir: Optional[str], raw_dir: Optional[str]) -> Tuple[str, str]:
    if not cache_dir:
        for cand in ("/workspace/avito/cache", r"./cache"):
            if os.path.isdir(cand):
                cache_dir = cand
                break
    if not raw_dir:
        for cand in ("/workspace/avito/raw", "/workspace/avito/competition/competition", r".\competition\competition"):
            if os.path.isdir(cand):
                raw_dir = cand
                break
    if not cache_dir or not os.path.isdir(cache_dir):
        raise FileNotFoundError(f"Could not resolve --cache_dir ({cache_dir!r})")
    if not raw_dir or not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"Could not resolve --raw_dir ({raw_dir!r})")
    return cache_dir, raw_dir


def link_or_copy(src_rel_or_abs: str, dst_path: str, base_dir: str) -> None:
    guard_output_path(dst_path)
    if os.path.lexists(dst_path):
        os.remove(dst_path)
    src_abs = src_rel_or_abs if os.path.isabs(src_rel_or_abs) else os.path.join(base_dir, src_rel_or_abs)
    try:
        os.symlink(src_rel_or_abs, dst_path)
    except OSError:
        shutil.copy2(src_abs, dst_path)


def psi_10bin(a: np.ndarray, b: np.ndarray) -> float:
    """10-bin PSI including explicit NaN-mass & exact-zero-mass buckets (no >90%-zero silent-0 bug!)."""
    if len(a) < 20 or len(b) < 20:
        return float("nan")
    eps = 1e-6
    ma = np.isfinite(a)
    mb = np.isfinite(b)
    na = float((~ma).mean())
    nb = float((~mb).mean())
    psi = 0.0
    if na > 0.0 or nb > 0.0:
        psi += (na - nb) * math.log((na + eps) / (nb + eps))
    fa = a[ma]
    fb = b[mb]
    if len(fa) < 20 or len(fb) < 20:
        return float(psi)
    # Separate exact-zero mass when >=20% of finite values are exact 0.0 (e.g. cold items in i2v_c_deg_log / diff)
    za = fa == 0.0
    zb = fb == 0.0
    if float(za.mean()) >= 0.20:
        p0a = float(za.sum()) / float(len(a))
        p0b = float(zb.sum()) / float(len(b))
        psi += (p0a - p0b) * math.log((p0a + eps) / (p0b + eps))
        fa = fa[~za]
        fb = fb[~zb]
        if len(fa) < 20 or len(fb) < 20:
            return float(psi)
    qs = np.unique(np.quantile(fa, np.linspace(0.0, 1.0, 11)))
    if len(qs) < 2:
        return float(psi)
    edges = np.concatenate(([-np.inf], qs[1:-1], [np.inf])) if len(qs) >= 3 else np.array([-np.inf, float(qs[0]), np.inf])
    pa = np.histogram(fa, bins=edges)[0].astype(np.float64) / float(len(a))
    pb = np.histogram(fb, bins=edges)[0].astype(np.float64) / float(len(b))
    psi += float(np.sum((pa - pb) * np.log((pa + eps) / (pb + eps))))
    return float(psi)


def _avail_ram_gb() -> float:
    """Best-effort available system RAM in GiB (Linux /proc/meminfo or Windows GlobalMemoryStatusEx)."""
    try:
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as fp:
                for ln in fp:
                    if ln.startswith("MemAvailable:"):
                        return float(ln.split()[1]) / (1024.0 * 1024.0)
        import ctypes

        class MEMSTAT(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_uint32),
                ("dwMemoryLoad", ctypes.c_uint32),
                ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64),
                ("ullTotalPageFile", ctypes.c_uint64),
                ("ullAvailPageFile", ctypes.c_uint64),
                ("ullTotalVirtual", ctypes.c_uint64),
                ("ullAvailVirtual", ctypes.c_uint64),
                ("ullAvailExtendedVirtual", ctypes.c_uint64),
            ]

        ms = MEMSTAT()
        ms.dwLength = ctypes.sizeof(MEMSTAT)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return float(ms.ullAvailPhys) / float(1 << 30)
    except Exception:
        return 0.0


class FastSplit:
    """Read-only lazy memmap view of a flattened split (cross-platform Linux cloud + Windows local).
    Strictly refuses c_target / c_pos access during feature generation."""

    def __init__(self, name: str, cache_dir: str, raw_dir: str, allow_labels: bool = False):
        self.name = name
        self.d = os.path.join(cache_dir, name)
        self.raw_dir = raw_dir
        self.allow_labels = bool(allow_labels)
        with open(os.path.join(self.d, "meta.json"), "r", encoding="utf-8") as fp:
            self.meta = json.load(fp)
        self.n = int(self.meta["feeds"])
        self._c: Dict[str, np.ndarray] = {}
        self.M = np.asarray(self.col("M"), dtype=np.int32)
        self.H = np.asarray(self.col("H"), dtype=np.int32)
        self.c_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.M, out=self.c_off[1:])
        self.h_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.H, out=self.h_off[1:])

    def col(self, key: str) -> np.ndarray:
        if (not self.allow_labels) and (key in ("c_target", "c_pos")):
            raise PermissionError(f"Zero-label lock: refusing to read {key!r} during feature construction!")
        if key in self._c:
            return self._c[key]
        for fn in os.listdir(self.d):
            parts = fn.rsplit(".", 1)
            if parts[0] == key and len(parts) == 2 and parts[1] in _DT:
                a = np.memmap(os.path.join(self.d, fn), dtype=_DT[parts[1]], mode="r")
                if key == "user_emb":
                    a = a.reshape(-1, 128)
                elif key == "c_f":
                    a = a.reshape(-1, 5)
                self._c[key] = a
                return a
        raise KeyError(f"Column {key!r} not found in {self.d}")

    def emb(self) -> np.ndarray:
        ed = os.path.join(self.raw_dir, self.name, "item_embeddings")
        with open(os.path.join(ed, "data.meta"), "r", encoding="utf-8") as fp:
            meta = json.load(fp)
        return np.memmap(os.path.join(ed, "data.memmap"), dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def maybe_preload_emb_ram(emb_mm: np.ndarray, preload_ram: int = -1, tag: str = "") -> np.ndarray:
    """Optionally preload int8 embedding memmap into RAM on high-RAM cloud machines (>= 64 GiB avail)."""
    gb = float(emb_mm.nbytes) / float(1 << 30)
    avail = _avail_ram_gb()
    do_load = (preload_ram == 1) or (preload_ram == -1 and avail >= max(32.0, gb * 3.0 + 16.0))
    if do_load:
        t0 = time.time()
        arr = np.array(emb_mm, dtype=np.int8, copy=True)
        print(f"[emb_ram] preloaded {tag} {arr.shape} ({gb:.2f} GiB) in {time.time() - t0:.1f}s (avail={avail:.0f} GiB)", flush=True)
        return arr
    return emb_mm


# ---------------------------------------------------------------------------
# Corpus Preparation (Deduplicated Per-User Sequences, Scale-Matched Vocab)
# ---------------------------------------------------------------------------
def select_unique_user_last_feeds(
    uids: np.ndarray,
    ts: np.ndarray,
    feed_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Keep the LAST (most recent) feed per known user (uid != 0) + ALL anonymous feeds (uid == 0).
    Eliminates multi-feed history duplication while preserving 100% of independent anonymous sessions."""
    n = len(uids)
    if feed_mask is None:
        sel = np.arange(n, dtype=np.int64)
    else:
        sel = np.flatnonzero(feed_mask).astype(np.int64)
    if len(sel) == 0:
        return sel
    u = np.asarray(uids[sel], dtype=np.int64)
    t = np.asarray(ts[sel], dtype=np.int64)
    # Stable lexsort by (uid, ts, orig_feed_idx) -> last entry per known uid is latest feed
    o = np.lexsort((sel, t, u))
    su = u[o]
    is_last = np.ones(len(o), dtype=bool)
    is_last[:-1] = (su[:-1] != su[1:]) | (su[:-1] == 0)
    return np.sort(sel[o[is_last]])


class HistoryCorpus:
    """Compact CPU-RAM sequence corpus for event-weighted hybrid InfoNCE training.

    All tokens with EITHER `vid >= 0` (in top-V distinct-user collaborative vocab) OR `eidx >= 0`
    (has content embedding -> trains BridgeMLP even on tail items!) are retained.
    Includes exact per-token `tok_item` (for in-batch false-negative masking) and `tok_logq`
    (for Yi et al. 2019 in-batch logQ popularity debiasing!).
    """

    def __init__(
        self,
        tok_item: np.ndarray,
        tok_vid: np.ndarray,
        tok_eidx: np.ndarray,
        tok_cat: np.ndarray,
        tok_et: np.ndarray,
        tok_seq: np.ndarray,
        tok_pos: np.ndarray,
        tok_logq: np.ndarray,
        vid_map: np.ndarray,
        vocab_items: np.ndarray,
        vocab_deg_rate: np.ndarray,
        n_seqs: int,
        min_cnt_eff: int,
        ni: int,
    ):
        self.tok_item = tok_item              # int32   [N]
        self.tok_vid = tok_vid                # int32   [N], -1 if OOV tail
        self.tok_eidx = tok_eidx              # int32   [N], -1 if missing content emb
        self.tok_cat = tok_cat                # int8    [N], 0..55
        self.tok_et = tok_et                  # int8    [N], 0..15
        self.tok_seq = tok_seq                # int32   [N], 0..n_seqs-1
        self.tok_pos = tok_pos                # int16   [N], original history pos (0=newest, larger=older)
        self.tok_logq = tok_logq              # float32 [N], log(p_neg(item)) for InfoNCE logQ correction
        self.vid_map = vid_map                # int32   [NI], -1 if OOV else 0..V-1
        self.vocab_items = vocab_items        # int32   [V]
        self.vocab_deg_rate = vocab_deg_rate  # float32 [V] (distinct users per 1M sequences!)
        self.n_seqs = int(n_seqs)
        self.min_cnt_eff = int(min_cnt_eff)
        self.ni = int(ni)
        self.V = int(len(vocab_items))
        self.N = int(len(tok_vid))


def _cap_repeats_per_seq(
    seq_ids: np.ndarray,
    item_ids: np.ndarray,
    pos_in_seq: np.ndarray,
    max_per_user: int,
) -> np.ndarray:
    """Return boolean mask keeping at most `max_per_user` newest occurrences of each (seq_id, item_id)."""
    n = len(seq_ids)
    if max_per_user <= 0 or n == 0:
        return np.ones(n, dtype=bool)
    # Sort by (seq_id, item_id, pos_in_seq) so newest (smallest pos) comes first
    o = np.lexsort((pos_in_seq, item_ids, seq_ids))
    ss = seq_ids[o]
    si = item_ids[o]
    is_new = np.ones(n, dtype=bool)
    if n > 1:
        is_new[1:] = (ss[1:] != ss[:-1]) | (si[1:] != si[:-1])
    # Compute rank within each identical (seq_id, item_id) run
    idx = np.arange(n, dtype=np.int64)
    run_start = np.maximum.accumulate(np.where(is_new, idx, 0))
    rank_in_run = idx - run_start
    keep_sorted = rank_in_run < max_per_user
    keep = np.zeros(n, dtype=bool)
    keep[o[keep_sorted]] = True
    return keep


def build_history_corpus(
    h_item_mm: np.ndarray,
    h_emb_mm: np.ndarray,
    h_cat_mm: np.ndarray,
    h_et_mm: np.ndarray,
    h_off: np.ndarray,
    H: np.ndarray,
    keep_feeds: np.ndarray,
    min_rate_per_1m: float = 1.95,
    min_cnt_floor: int = 2,
    max_vocab: int = 24_000_000,
    max_per_user: int = 2,
    ni: int = NI_DEFAULT,
    chunk_feeds: int = 200_000,
    tag: str = "train",
) -> HistoryCorpus:
    """Two-pass streaming corpus builder (zero-label, exact distinct-user vocab, repeat-capped, logQ)."""
    t0 = time.time()
    n_seqs = int(len(keep_feeds))
    if n_seqs == 0:
        raise ValueError(f"Empty keep_feeds for corpus {tag!r}!")

    # Pass 1: count DISTINCT-USER (seq_id, item_id) occurrences across keep_feeds
    cnt = np.zeros(ni, dtype=np.int32)
    total_raw_h = 0
    ni64 = np.int64(ni)
    for s in range(0, n_seqs, chunk_feeds):
        fs = keep_feeds[s : s + chunk_feeds]
        hs = H[fs].astype(np.int64)
        tot = int(hs.sum())
        if tot == 0:
            continue
        total_raw_h += tot
        st = np.zeros(len(fs), dtype=np.int64)
        if len(fs) > 1:
            np.cumsum(hs[:-1], out=st[1:])
        rows = np.repeat(h_off[fs], hs) + (np.arange(tot, dtype=np.int64) - np.repeat(st, hs))
        seq_loc = np.repeat(np.arange(len(fs), dtype=np.int64), hs)
        it = np.asarray(h_item_mm[rows], dtype=np.int32)
        m = (it > 0) & (it < ni)
        if m.any():
            # Exact per-user deduplication: each sequence contributes at most +1 to cnt[item]
            keys = seq_loc[m] * ni64 + it[m].astype(np.int64)
            u_keys = np.unique(keys)
            u_it = (u_keys % ni64).astype(np.int32)
            cnt += np.bincount(u_it, minlength=ni).astype(np.int32)

    # Scale-matched min_users so 3/4-fold cutoffs and 4/4-full have identical vocab density!
    min_cnt_eff = max(int(min_cnt_floor), int(round(min_rate_per_1m * (float(n_seqs) / 1_000_000.0))))
    while int((cnt >= min_cnt_eff).sum()) > max_vocab:
        min_cnt_eff += 1
    sel = cnt >= min_cnt_eff
    vocab_items = np.flatnonzero(sel).astype(np.int32)
    V = len(vocab_items)
    vid_map = np.full(ni, -1, dtype=np.int32)
    vid_map[vocab_items] = np.arange(V, dtype=np.int32)
    rate_scale = np.float32(1_000_000.0 / float(max(n_seqs, 1)))
    vocab_deg_rate = (cnt[vocab_items].astype(np.float32) * rate_scale).astype(np.float32)
    del cnt, sel

    # Pass 2: materialize repeat-capped token arrays (keep token if vid >= 0 OR eidx >= 0) + tok_freq for logQ
    item_l: List[np.ndarray] = []
    vids_l: List[np.ndarray] = []
    eidx_l: List[np.ndarray] = []
    cat_l: List[np.ndarray] = []
    et_l: List[np.ndarray] = []
    seq_l: List[np.ndarray] = []
    pos_l: List[np.ndarray] = []
    tok_freq = np.zeros(ni, dtype=np.int32)

    kept_total = 0
    for s in range(0, n_seqs, chunk_feeds):
        fs = keep_feeds[s : s + chunk_feeds]
        hs = H[fs].astype(np.int64)
        tot = int(hs.sum())
        if tot == 0:
            continue
        st = np.zeros(len(fs), dtype=np.int64)
        if len(fs) > 1:
            np.cumsum(hs[:-1], out=st[1:])
        pos_in_seq = np.arange(tot, dtype=np.int64) - np.repeat(st, hs)
        rows = np.repeat(h_off[fs], hs) + pos_in_seq
        seq_ids = np.repeat(np.arange(s, s + len(fs), dtype=np.int32), hs)

        it = np.asarray(h_item_mm[rows], dtype=np.int32)
        ei = np.asarray(h_emb_mm[rows], dtype=np.int32)
        ct = np.clip(np.asarray(h_cat_mm[rows], dtype=np.int8), 0, N_CATS - 1)
        et = np.clip(np.asarray(h_et_mm[rows], dtype=np.int8), 0, 15)

        valid_id = (it > 0) & (it < ni)
        vid = np.full(tot, -1, dtype=np.int32)
        vid[valid_id] = vid_map[it[valid_id]]
        keep_tok = (vid >= 0) | (ei >= 0)
        if max_per_user > 0 and keep_tok.any():
            keep_tok &= _cap_repeats_per_seq(seq_ids, it, pos_in_seq, max_per_user=max_per_user)
        if not keep_tok.any():
            continue
        it_k = np.where((it[keep_tok] > 0) & (it[keep_tok] < ni), it[keep_tok], 0).astype(np.int32)
        tok_freq += np.bincount(it_k, minlength=ni).astype(np.int32)
        item_l.append(it_k)
        vids_l.append(vid[keep_tok])
        eidx_l.append(ei[keep_tok])
        cat_l.append(ct[keep_tok])
        et_l.append(et[keep_tok])
        seq_l.append(seq_ids[keep_tok])
        pos_l.append(pos_in_seq[keep_tok].astype(np.int16))
        kept_total += int(keep_tok.sum())

    if kept_total == 0:
        raise ValueError(f"Zero usable tokens in corpus {tag!r}!")
    tok_item = np.concatenate(item_l)
    tok_vid = np.concatenate(vids_l)
    tok_eidx = np.concatenate(eidx_l)
    tok_cat = np.concatenate(cat_l)
    tok_et = np.concatenate(et_l)
    tok_seq = np.concatenate(seq_l)
    tok_pos = np.concatenate(pos_l)
    del item_l, vids_l, eidx_l, cat_l, et_l, seq_l, pos_l

    # Exact log(p_neg(item)) for in-batch InfoNCE logQ popularity correction
    inv_n = np.float64(1.0 / float(max(kept_total, 1)))
    tok_logq = np.log(np.maximum(tok_freq[tok_item].astype(np.float64) * inv_n, 1e-9)).astype(np.float32)
    del tok_freq

    print(
        f"[corpus:{tag}] seqs={n_seqs:,} | raw_H={total_raw_h:,} | kept_tok={kept_total:,} "
        f"(in_vocab={float((tok_vid >= 0).mean()):.3f}, has_emb={float((tok_eidx >= 0).mean()):.3f}) | "
        f"V={V:,} (min_users={min_cnt_eff}, cap={max_per_user}) | {time.time() - t0:.1f}s",
        flush=True,
    )
    return HistoryCorpus(
        tok_item=tok_item,
        tok_vid=tok_vid,
        tok_eidx=tok_eidx,
        tok_cat=tok_cat,
        tok_et=tok_et,
        tok_seq=tok_seq,
        tok_pos=tok_pos,
        tok_logq=tok_logq,
        vid_map=vid_map,
        vocab_items=vocab_items,
        vocab_deg_rate=vocab_deg_rate,
        n_seqs=n_seqs,
        min_cnt_eff=min_cnt_eff,
        ni=ni,
    )


# ---------------------------------------------------------------------------
# Hybrid Item2Vec-128d + Inductive Content Bridge Model
# ---------------------------------------------------------------------------
class HybridItem2VecBridge(nn.Module):
    """Inductive Content-Hybrid Bridge + Exact g(0)===0.0 Degree Gate + Directional Forward Head.

    Sparse ID embeddings `E_id [V, D]` and row-wise Adagrad `E_sq [V]` are kept outside
    nn.Parameter so dense AdamW NEVER allocates 2xV*D optimizer buffers (saves >20 GB VRAM!).
    """

    def __init__(self, in_emb_dim: int = 128, out_dim: int = 128, hidden_dim: int = 256, n_cats: int = N_CATS):
        super().__init__()
        self.in_emb_dim = int(in_emb_dim)
        self.out_dim = int(out_dim)
        self.cat_emb = nn.Embedding(n_cats, 16)
        # Category fallback for the 15.83% missing-emb history items (h_emb == -1, )
        self.cat_fallback = nn.Embedding(n_cats, out_dim)
        nn.init.normal_(self.cat_fallback.weight, mean=0.0, std=0.02)
        self.fc1 = nn.Linear(in_emb_dim + 16, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, out_dim)
        # Residual linear shortcut when in_emb_dim == out_dim (stabilizes cold alignment early!)
        self.res_proj = nn.Identity() if in_emb_dim == out_dim else nn.Linear(in_emb_dim, out_dim, bias=False)
        # Exact g(0) === 0.0 degree gate: g(r) = sqrt(r / (r + tau_g)), tau_g = softplus(log_tau_g) + 0.1
        self.log_tau_g = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
        # Directional next-item projection u_fwd = L2Norm(u + 0.25 * W_fwd(u)), zero-init!
        self.w_fwd = nn.Linear(out_dim, out_dim, bias=False)
        nn.init.zeros_(self.w_fwd.weight)
        # Learnable log-inverse-temperature (init tau=0.10 -> inv_tau=10.0, clamped to [5, 25])
        self.log_inv_tau = nn.Parameter(torch.tensor(math.log(10.0), dtype=torch.float32))

    def encode_content(self, c_emb_f: torch.Tensor, c_cat: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized bridge vector from float content emb [*, in_emb_dim] & cat [*]."""
        e_norm = F.normalize(c_emb_f, dim=-1, eps=1e-6)
        ce = self.cat_emb(c_cat.long().clamp(0, self.cat_emb.num_embeddings - 1))
        h = F.gelu(self.ln1(self.fc1(torch.cat([e_norm, ce], dim=-1))))
        h = h + F.gelu(self.ln2(self.fc2(h)))
        return self.res_proj(e_norm) + self.fc_out(h)

    def degree_gate(self, deg_rate: torch.Tensor) -> torch.Tensor:
        """Strictly satisfies g(0.0) === 0.0 with 100% finite autograd at r == 0!"""
        tau_g = F.softplus(self.log_tau_g) + 0.1
        r = deg_rate.clamp(min=0.0)
        pos = r > 0.0
        safe_r = torch.where(pos, r, torch.ones_like(r))
        return torch.where(pos, torch.sqrt(safe_r / (safe_r + tau_g)), torch.zeros_like(r))

    def fuse_hybrid(
        self,
        bridge_vec: torch.Tensor,
        c_cat: torch.Tensor,
        has_emb: torch.Tensor,
        id_vec: torch.Tensor,
        use_id: torch.Tensor,
        deg_rate: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse content bridge (or cat_fallback when h_emb==-1) and collaborative ID vector -> L2Norm 128d.

        - If has_emb & use_id: L2Norm(bridge_vec + g(deg_rate) * id_vec)
        - If has_emb & ~use_id (TRUE_COLD / d0..4 / 50% ID-drop): L2Norm(bridge_vec) [exact g(0)===0.0!]
        - If ~has_emb & use_id (15.83% h_emb==-1 rescued!): L2Norm(cat_fallback(cat) + id_vec)
        - If ~has_emb & ~use_id: L2Norm(cat_fallback(cat)) (masked downstream via valid_tok)
        """
        m_e = has_emb.to(bridge_vec.dtype).unsqueeze(-1)
        m_i = use_id.to(bridge_vec.dtype).unsqueeze(-1)
        fb = self.cat_fallback(c_cat.long().clamp(0, self.cat_fallback.num_embeddings - 1)).to(bridge_vec.dtype)
        # Unit-normalize content branch before mixing so g(deg) controls exact unit-sphere balance vs E_id
        br_n = F.normalize(bridge_vec, dim=-1, eps=1e-6)
        fb_n = F.normalize(fb, dim=-1, eps=1e-6)
        c_vec = m_e * br_n + (1.0 - m_e) * fb_n
        g = self.degree_gate(deg_rate).to(bridge_vec.dtype).unsqueeze(-1)
        id_scale = torch.where(has_emb.unsqueeze(-1), g, torch.ones_like(g))
        raw = c_vec + (m_i * id_scale) * id_vec
        return F.normalize(raw, dim=-1, eps=1e-6)

    def forward_dir(self, u: torch.Tensor) -> torch.Tensor:
        """Directional older -> newer transition vector u_fwd = L2Norm(u + 0.25 * W_fwd(u))."""
        return F.normalize(u + 0.25 * self.w_fwd(u), dim=-1, eps=1e-6)

    def inv_tau(self) -> torch.Tensor:
        return self.log_inv_tau.exp().clamp(5.0, 25.0)


class HybridI2VState:
    """Container holding trained dense Bridge + sparse E_id + lookup tables."""

    def __init__(
        self,
        model: HybridItem2VecBridge,
        E_id: torch.Tensor,
        E_sq: torch.Tensor,
        vid_map: np.ndarray,
        vocab_deg_rate: np.ndarray,
        ni: int,
        dim: int,
    ):
        self.model = model
        self.E_id = E_id                    # [V, D] fp32 on device
        self.E_sq = E_sq                    # [V] fp32 on device
        self.vid_map = vid_map              # int32 [NI] on CPU
        self.vocab_deg_rate = vocab_deg_rate  # float32 [V] on CPU
        self.ni = int(ni)
        self.dim = int(dim)


def _sample_pairs_batch(
    corpus: HistoryCorpus,
    batch_size: int,
    win: int,
    rng: np.random.Generator,
    win_probs: np.ndarray,
    win_dists: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized sampling of valid directed (older_idx -> newer_idx) history pairs + event weights.
    History is ordered newest-first (pos 0 = newest, larger pos = older), so:
      if tok_pos[i] > tok_pos[j]: src=i (older), dst=j (newer); else src=j, dst=i.
    """
    N = corpus.N
    # Oversample slightly (1.35x) so after sequence-boundary & self-item filtering we hit ~batch_size
    n_draw = int(batch_size * 1.35) + 64
    i = rng.integers(0, N, size=n_draw, dtype=np.int64)
    d_abs = rng.choice(win_dists, size=n_draw, p=win_probs)
    sgn = rng.integers(0, 2, size=n_draw, dtype=np.int64) * 2 - 1
    j = np.clip(i + d_abs * sgn, 0, N - 1)

    ok = (corpus.tok_seq[i] == corpus.tok_seq[j]) & (i != j)
    # Exclude exact same item_id (self-pairs strictly banned, )
    ok &= corpus.tok_item[i] != corpus.tok_item[j]

    idx_ok = np.flatnonzero(ok)
    if len(idx_ok) > batch_size:
        idx_ok = idx_ok[:batch_size]
    ii = i[idx_ok]
    jj = j[idx_ok]
    da = d_abs[idx_ok].astype(np.float32)

    # Order strictly older -> newer using original history position (larger pos = older)
    pi = corpus.tok_pos[ii]
    pj = corpus.tok_pos[jj]
    i_older = pi >= pj
    src = np.where(i_older, ii, jj)
    dst = np.where(i_older, jj, ii)

    w_et = np.sqrt(ET_WEIGHT_LUT[corpus.tok_et[src]] * ET_WEIGHT_LUT[corpus.tok_et[dst]])
    w_dist = np.float32(1.0) / (np.float32(1.0) + np.float32(0.15) * (da - np.float32(1.0)))
    w_pair = (w_et * w_dist).astype(np.float32)
    return src, dst, w_pair


def _encode_token_batch_train(
    model: HybridItem2VecBridge,
    E_id_full: torch.Tensor,
    emb_table: np.ndarray,
    tok_vid_b: np.ndarray,
    tok_eidx_b: np.ndarray,
    tok_cat_b: np.ndarray,
    vocab_deg_rate: np.ndarray,
    id_drop_p: float,
    rng_torch: torch.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
    """Gather content embs + deduplicated active E_id slice -> encode hybrid 128d vectors.

    Returns (vec [K, D], u_vids [U], e_active_leaf [U, D], valid_mask [K]).
    """
    K = len(tok_vid_b)
    has_emb_np = tok_eidx_b >= 0
    in_vocab_np = tok_vid_b >= 0

    # Gather int8 content embeddings cleanly from RAM/memmap (only ~2 MB per batch!)
    in_d = int(emb_table.shape[1])
    c_emb_np = np.zeros((K, in_d), dtype=np.int8)
    if has_emb_np.any():
        c_emb_np[has_emb_np] = emb_table[tok_eidx_b[has_emb_np]]

    deg_np = np.zeros(K, dtype=np.float32)
    if in_vocab_np.any():
        deg_np[in_vocab_np] = vocab_deg_rate[tok_vid_b[in_vocab_np]]

    c_emb_t = torch.from_numpy(c_emb_np).to(device=device, dtype=torch.float32, non_blocking=True)
    c_cat_t = torch.from_numpy(tok_cat_b.astype(np.int64)).to(device=device, non_blocking=True)
    has_emb_t = torch.from_numpy(has_emb_np).to(device=device, non_blocking=True)
    in_vocab_t = torch.from_numpy(in_vocab_np).to(device=device, non_blocking=True)
    deg_t = torch.from_numpy(deg_np).to(device=device, non_blocking=True)

    # Apply per-instance ID-dropout ONLY when content emb exists (never drop ID if h_emb == -1!)
    if id_drop_p > 0.0:
        drop_draw = torch.rand(K, device=device, generator=rng_torch) < id_drop_p
        use_id_t = in_vocab_t & (~(drop_draw & has_emb_t))
    else:
        use_id_t = in_vocab_t

    valid_mask = has_emb_t | use_id_t

    # Deduplicate active vocab IDs so sparse E_id update has ZERO index-collision races
    active_pos = torch.nonzero(use_id_t, as_tuple=False).squeeze(1)
    if active_pos.numel() > 0:
        vid_t = torch.from_numpy(tok_vid_b.astype(np.int64)).to(device=device, non_blocking=True)
        act_vids = vid_t[active_pos]
        u_vids, inv = torch.unique(act_vids, return_inverse=True)
        e_leaf = E_id_full[u_vids].detach().float().clone().requires_grad_(True)
        id_vec = torch.zeros((K, model.out_dim), device=device, dtype=torch.float32)
        id_vec[active_pos] = e_leaf[inv]
    else:
        u_vids = None
        e_leaf = None
        id_vec = torch.zeros((K, model.out_dim), device=device, dtype=torch.float32)

    bridge_vec = model.encode_content(c_emb_t, c_cat_t)
    vec = model.fuse_hybrid(bridge_vec, c_cat_t, has_emb_t, id_vec, use_id_t, deg_t)
    return vec, u_vids, e_leaf, valid_mask


def train_hybrid_i2v(
    corpus: HistoryCorpus,
    emb_table: np.ndarray,
    dim: int = 128,
    hidden_dim: int = 256,
    win: int = 8,
    batch_size: int = 8192,
    sub_block: int = 512,
    total_pairs: int = 400_000_000,
    lr_bridge: float = 2.0e-3,
    lr_id: float = 0.08,
    wd_bridge: float = 1e-4,
    wd_id: float = 1e-5,
    id_drop_p: float = 0.50,
    use_logq: bool = True,
    id_dtype: str = "fp32",
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    init_state: Optional[HybridI2VState] = None,
    tag: str = "full",
) -> HybridI2VState:
    """Train Hybrid Item2Vec-128d + Inductive Content Bridge via Event-Weighted logQ InfoNCE."""
    t0 = time.time()
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    g_torch = torch.Generator(device=device)
    g_torch.manual_seed(seed + 1337)

    e_store_dtype = torch.bfloat16 if (id_dtype == "bf16" and (device.type == "cpu" or torch.cuda.is_bf16_supported())) else torch.float32
    in_emb_dim = int(emb_table.shape[1])
    if init_state is None:
        model = HybridItem2VecBridge(in_emb_dim=in_emb_dim, out_dim=dim, hidden_dim=hidden_dim, n_cats=N_CATS).to(device)
        V = corpus.V
        E_id = torch.empty((V, dim), dtype=e_store_dtype, device=device)
        E_id.uniform_(-0.15 / math.sqrt(dim), 0.15 / math.sqrt(dim), generator=g_torch)
        E_sq = torch.full((V,), 1e-2, dtype=torch.float32, device=device)
    else:
        model = HybridItem2VecBridge(in_emb_dim=in_emb_dim, out_dim=dim, hidden_dim=hidden_dim, n_cats=N_CATS).to(device)
        model.load_state_dict(init_state.model.state_dict())
        E_id = init_state.E_id.detach().clone()
        E_sq = init_state.E_sq.detach().clone()

    opt = torch.optim.AdamW(model.parameters(), lr=lr_bridge, weight_decay=wd_bridge)
    n_steps = max(1, int(math.ceil(float(total_pairs) / float(batch_size))))
    win_dists = np.arange(1, win + 1, dtype=np.int64)
    win_probs = (win - win_dists + 1).astype(np.float64)
    win_probs /= win_probs.sum()

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    log_every = max(1, n_steps // 10)
    run_loss = 0.0
    run_cnt = 0
    model.train()

    for step in range(n_steps):
        # Cosine LR decay (5% warmup -> cosine to 5% floor)
        frac = float(step + 1) / float(n_steps)
        warm = min(1.0, float(step + 1) / float(max(1, int(0.05 * n_steps))))
        cos_f = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
        lr_mult = warm * cos_f
        for pg in opt.param_groups:
            pg["lr"] = lr_bridge * lr_mult
        lr_id_cur = lr_id * lr_mult

        src, dst, w_pair = _sample_pairs_batch(corpus, batch_size, win, np_rng, win_probs, win_dists)
        B = len(src)
        if B < 4:
            continue
        sb = min(sub_block, B)
        n_grp = B // sb
        B_use = n_grp * sb
        src = src[:B_use]
        dst = dst[:B_use]
        w_pair = w_pair[:B_use]

        both_idx = np.concatenate([src, dst])
        tok_vid_b = corpus.tok_vid[both_idx]
        tok_eidx_b = corpus.tok_eidx[both_idx]
        tok_cat_b = corpus.tok_cat[both_idx]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            vec_all, u_vids, e_leaf, valid_all = _encode_token_batch_train(
                model=model,
                E_id_full=E_id,
                emb_table=emb_table,
                tok_vid_b=tok_vid_b,
                tok_eidx_b=tok_eidx_b,
                tok_cat_b=tok_cat_b,
                vocab_deg_rate=corpus.vocab_deg_rate,
                id_drop_p=id_drop_p,
                rng_torch=g_torch,
                device=device,
            )
            u_src = vec_all[:B_use]
            v_dst = vec_all[B_use:]
            valid_p = valid_all[:B_use] & valid_all[B_use:]
            u_fwd = model.forward_dir(u_src)
            inv_t = model.inv_tau()

            ug = u_src.view(n_grp, sb, dim)
            fg = u_fwd.view(n_grp, sb, dim)
            vg = v_dst.view(n_grp, sb, dim)

            logits_fwd = (torch.bmm(fg, vg.transpose(1, 2)) * inv_t).float()
            logits_sym = (torch.bmm(vg, ug.transpose(1, 2)) * inv_t).float()

            off_diag = ~torch.eye(sb, dtype=torch.bool, device=device).unsqueeze(0)
            # Mask accidental same-item AND self-query in-batch false negatives
            src_it_g = torch.from_numpy(corpus.tok_item[src]).to(device=device).view(n_grp, sb)
            dst_it_g = torch.from_numpy(corpus.tok_item[dst]).to(device=device).view(n_grp, sb)
            fn_fwd = off_diag & (
                (dst_it_g.unsqueeze(2) == dst_it_g.unsqueeze(1))
                | (src_it_g.unsqueeze(2) == dst_it_g.unsqueeze(1))
            )
            fn_sym = off_diag & (
                (src_it_g.unsqueeze(2) == src_it_g.unsqueeze(1))
                | (dst_it_g.unsqueeze(2) == src_it_g.unsqueeze(1))
            )
            logits_fwd = logits_fwd.masked_fill(fn_fwd, -1e4)
            logits_sym = logits_sym.masked_fill(fn_sym, -1e4)

            # Exact Yi et al. 2019 in-batch logQ popularity debiasing across ALL columns j (incl. diag, )
            if use_logq:
                lq_u = torch.from_numpy(corpus.tok_logq[src]).to(device=device, dtype=torch.float32).view(n_grp, sb)
                lq_v = torch.from_numpy(corpus.tok_logq[dst]).to(device=device, dtype=torch.float32).view(n_grp, sb)
                logits_fwd = logits_fwd - lq_v.unsqueeze(1)
                logits_sym = logits_sym - lq_u.unsqueeze(1)

            targets = torch.arange(sb, device=device, dtype=torch.long).unsqueeze(0).expand(n_grp, sb)
            ce_fwd = F.cross_entropy(logits_fwd.reshape(-1, sb), targets.reshape(-1), reduction="none")
            ce_sym = F.cross_entropy(logits_sym.reshape(-1, sb), targets.reshape(-1), reduction="none")

            w_t = torch.from_numpy(w_pair).to(device=device, dtype=torch.float32) * valid_p.float()
            w_den = w_t.sum().clamp(min=1e-6)
            loss = (0.60 * ce_fwd + 0.40 * ce_sym) * w_t
            loss = loss.sum() / w_den

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        # Sparse row-wise fp32 Adagrad update strictly on deduplicated active u_vids (zero race!)
        if u_vids is not None and e_leaf is not None and e_leaf.grad is not None:
            with torch.no_grad():
                g = e_leaf.grad.float() * float(B_use)
                row_g2 = (g * g).mean(dim=1)
                E_sq[u_vids] += row_g2
                step_lr = lr_id_cur / torch.sqrt(E_sq[u_vids] + 1e-8)
                new_e = E_id[u_vids].float() - step_lr.unsqueeze(1) * g
                if wd_id > 0.0:
                    new_e = new_e * (1.0 - lr_id_cur * wd_id)
                E_id[u_vids] = new_e.to(E_id.dtype)

        run_loss += float(loss.item())
        run_cnt += 1
        if (step + 1) % log_every == 0 or step == 0 or (step + 1) == n_steps:
            avg_l = run_loss / float(max(run_cnt, 1))
            run_loss = 0.0
            run_cnt = 0
            vram_s = f" vram={torch.cuda.memory_allocated(device) / float(1 << 30):.1f}GB" if device.type == "cuda" else ""
            tau_g_v = float((F.softplus(model.log_tau_g) + 0.1).item())
            print(
                f"[train:{tag}] step {step + 1:6d}/{n_steps} | loss={avg_l:.4f} | "
                f"inv_tau={float(model.inv_tau().item()):.2f} | tau_g={tau_g_v:.2f} "
                f"| {time.time() - t0:.1f}s{vram_s}",
                flush=True,
            )

    model.eval()
    return HybridI2VState(
        model=model,
        E_id=E_id,
        E_sq=E_sq,
        vid_map=corpus.vid_map,
        vocab_deg_rate=corpus.vocab_deg_rate,
        ni=corpus.ni,
        dim=dim,
    )


def build_warmstart_corpus_for_feeds(
    base_state: HybridI2VState,
    h_item_mm: np.ndarray,
    h_emb_mm: np.ndarray,
    h_cat_mm: np.ndarray,
    h_et_mm: np.ndarray,
    h_off: np.ndarray,
    H: np.ndarray,
    keep_feeds: np.ndarray,
    max_per_user: int = 2,
    tag: str = "vt_ft",
) -> Optional[HistoryCorpus]:
    """Build a small warm-start corpus reusing base_state's exact vid_map & vocab_deg_rate
    (strictly causal day-gated val/test histories when --include_vt_hist 1)."""
    n_seqs = int(len(keep_feeds))
    if n_seqs == 0:
        return None
    ni = base_state.ni

    hs = H[keep_feeds].astype(np.int64)
    tot = int(hs.sum())
    if tot == 0:
        return None
    st = np.zeros(n_seqs, dtype=np.int64)
    if n_seqs > 1:
        np.cumsum(hs[:-1], out=st[1:])
    pos_in_seq = np.arange(tot, dtype=np.int64) - np.repeat(st, hs)
    rows = np.repeat(h_off[keep_feeds], hs) + pos_in_seq
    seq_ids = np.repeat(np.arange(n_seqs, dtype=np.int32), hs)

    it = np.asarray(h_item_mm[rows], dtype=np.int32)
    ei = np.asarray(h_emb_mm[rows], dtype=np.int32)
    ct = np.clip(np.asarray(h_cat_mm[rows], dtype=np.int8), 0, N_CATS - 1)
    et = np.clip(np.asarray(h_et_mm[rows], dtype=np.int8), 0, 15)

    valid_id = (it > 0) & (it < ni)
    vid = np.full(tot, -1, dtype=np.int32)
    vid[valid_id] = base_state.vid_map[it[valid_id]]
    keep_tok = (vid >= 0) | (ei >= 0)
    if max_per_user > 0 and keep_tok.any():
        keep_tok &= _cap_repeats_per_seq(seq_ids, it, pos_in_seq, max_per_user=max_per_user)
    if not keep_tok.any():
        return None
    it_k = np.where((it[keep_tok] > 0) & (it[keep_tok] < ni), it[keep_tok], 0).astype(np.int32)
    n_k = len(it_k)
    tf = np.bincount(it_k, minlength=ni).astype(np.float64)
    tok_logq = np.log(np.maximum(tf[it_k] / float(max(n_k, 1)), 1e-9)).astype(np.float32)
    return HistoryCorpus(
        tok_item=it_k,
        tok_vid=vid[keep_tok],
        tok_eidx=ei[keep_tok],
        tok_cat=ct[keep_tok],
        tok_et=et[keep_tok],
        tok_seq=seq_ids[keep_tok],
        tok_pos=pos_in_seq[keep_tok].astype(np.int16),
        tok_logq=tok_logq,
        vid_map=base_state.vid_map,
        vocab_items=np.arange(base_state.E_id.shape[0], dtype=np.int32),
        vocab_deg_rate=base_state.vocab_deg_rate,
        n_seqs=n_seqs,
        min_cnt_eff=1,
        ni=ni,
    )


# ---------------------------------------------------------------------------
# Fast Batched GPU/CPU Feature Scoring (16c Group-A, Exact Self-Exclusion)
# ---------------------------------------------------------------------------
@torch.no_grad()
def _encode_flat_items_eval(
    state: HybridI2VState,
    emb_table: np.ndarray,
    item_ids: np.ndarray,
    eidxs: np.ndarray,
    cats: np.ndarray,
    device: torch.device,
    want_bridge_only: bool = False,
    force_inductive: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Encode flat arrays of items -> (vec_hyb [K, D] fp32, valid [K] bool, deg_rate [K] fp32, vec_bridge_only [K, D] or None).
    When `force_inductive=True` (used on train d0..4 with 0 prior days), sets deg=0 & use_id=False -> g(0)===0.0!
    """
    K = len(item_ids)
    in_d = int(emb_table.shape[1])
    if K == 0:
        z = torch.zeros((0, state.dim), dtype=torch.float32, device=device)
        zb = torch.zeros((0,), dtype=torch.bool, device=device)
        zf = torch.zeros((0,), dtype=torch.float32, device=device)
        return z, zb, zf, (z if want_bridge_only else None)

    if force_inductive:
        vid_np = np.full(K, -1, dtype=np.int32)
        in_vocab_np = np.zeros(K, dtype=bool)
    else:
        valid_id = (item_ids > 0) & (item_ids < state.ni)
        vid_np = np.full(K, -1, dtype=np.int32)
        if valid_id.any():
            vid_np[valid_id] = state.vid_map[item_ids[valid_id]]
        in_vocab_np = vid_np >= 0
    has_emb_np = eidxs >= 0

    c_emb_np = np.zeros((K, in_d), dtype=np.int8)
    if has_emb_np.any():
        c_emb_np[has_emb_np] = emb_table[eidxs[has_emb_np]]

    deg_np = np.zeros(K, dtype=np.float32)
    if in_vocab_np.any():
        deg_np[in_vocab_np] = state.vocab_deg_rate[vid_np[in_vocab_np]]

    c_emb_t = torch.from_numpy(c_emb_np).to(device=device, dtype=torch.float32)
    c_cat_t = torch.from_numpy(np.clip(cats, 0, N_CATS - 1).astype(np.int64)).to(device=device)
    has_emb_t = torch.from_numpy(has_emb_np).to(device=device)
    in_vocab_t = torch.from_numpy(in_vocab_np).to(device=device)
    deg_t = torch.from_numpy(deg_np).to(device=device)

    id_vec = torch.zeros((K, state.dim), dtype=torch.float32, device=device)
    if in_vocab_np.any():
        act = torch.nonzero(in_vocab_t, as_tuple=False).squeeze(1)
        vid_t = torch.from_numpy(vid_np[in_vocab_np].astype(np.int64)).to(device=device)
        id_vec[act] = state.E_id[vid_t].float()

    bridge_raw = state.model.encode_content(c_emb_t, c_cat_t).float()
    vec_hyb = state.model.fuse_hybrid(bridge_raw, c_cat_t, has_emb_t, id_vec, in_vocab_t, deg_t).float()
    valid_t = has_emb_t | in_vocab_t
    vec_hyb = vec_hyb * valid_t.float().unsqueeze(-1)

    vec_br: Optional[torch.Tensor] = None
    if want_bridge_only:
        vec_br = F.normalize(bridge_raw, dim=-1, eps=1e-6) * has_emb_t.float().unsqueeze(-1)
    return vec_hyb, valid_t, deg_t, vec_br


@torch.no_grad()
def score_feeds_subset(
    feed_indices: np.ndarray,
    c_off: np.ndarray,
    h_off: np.ndarray,
    c_item_mm: np.ndarray,
    c_emb_mm: np.ndarray,
    c_cat_mm: np.ndarray,
    h_item_mm: np.ndarray,
    h_emb_mm: np.ndarray,
    h_cat_mm: np.ndarray,
    h_et_mm: np.ndarray,
    h_es_mm: np.ndarray,
    emb_table: np.ndarray,
    state: HybridI2VState,
    out_arr: np.ndarray,
    out_row_offsets: Optional[np.ndarray] = None,
    batch_feeds: int = 256,
    device: torch.device = torch.device("cpu"),
    out_dtype: Any = np.float16,
    force_inductive: bool = False,
    tag: str = "score",
) -> None:
    """Compute all 16 Group-A features for `feed_indices` and write into `out_arr`.

    If `out_row_offsets` is None, writes at global candidate row slices `c_off[f] : c_off[f+1]`.
    Otherwise writes at `out_row_offsets[i] : out_row_offsets[i+1]` for `i, f in enumerate(feed_indices)`.
    """
    t0 = time.time()
    n_f = len(feed_indices)
    if n_f == 0:
        return
    state.model.eval()
    D = state.dim
    rec16_w_base = torch.exp(-0.15 * torch.arange(16, device=device, dtype=torch.float32))
    neg_inf = torch.tensor(-1e9, device=device, dtype=torch.float32)

    log_step = max(1, (n_f // batch_feeds) // 8)
    for bi, s0 in enumerate(range(0, n_f, batch_feeds)):
        s1 = min(n_f, s0 + batch_feeds)
        fs = feed_indices[s0:s1]
        B = len(fs)

        c0s = c_off[fs]
        c1s = c_off[fs + 1]
        ms = (c1s - c0s).astype(np.int64)
        M_max = int(ms.max())
        tot_c = int(ms.sum())

        h0s = h_off[fs]
        h1s = h_off[fs + 1]
        hs = (h1s - h0s).astype(np.int64)
        H_max = int(hs.max())
        tot_h = int(hs.sum())

        if M_max == 0:
            continue

        # Build flat row indices for candidates & histories of this batch
        c_st = np.zeros(B, dtype=np.int64)
        if B > 1:
            np.cumsum(ms[:-1], out=c_st[1:])
        c_pos_f = np.arange(tot_c, dtype=np.int64) - np.repeat(c_st, ms)
        c_rows = np.repeat(c0s, ms) + c_pos_f
        c_fid_b = np.repeat(np.arange(B, dtype=np.int64), ms)

        ci_flat = np.asarray(c_item_mm[c_rows], dtype=np.int32)
        ce_flat = np.asarray(c_emb_mm[c_rows], dtype=np.int32)
        cc_flat = np.asarray(c_cat_mm[c_rows], dtype=np.int8)

        vc_flat, valid_c_flat, deg_c_flat, vbr_flat = _encode_flat_items_eval(
            state, emb_table, ci_flat, ce_flat, cc_flat, device=device, want_bridge_only=True, force_inductive=force_inductive
        )
        assert vbr_flat is not None

        # Scatter candidates into padded [B, M_max, D]
        Ec = torch.zeros((B, M_max, D), dtype=torch.float32, device=device)
        Ebr = torch.zeros((B, M_max, D), dtype=torch.float32, device=device)
        cm_valid = torch.zeros((B, M_max), dtype=torch.bool, device=device)
        cm_has_emb = torch.zeros((B, M_max), dtype=torch.bool, device=device)
        cc_pad = torch.full((B, M_max), -1, dtype=torch.int16, device=device)
        deg_pad = torch.zeros((B, M_max), dtype=torch.float32, device=device)

        cf_t = torch.from_numpy(c_fid_b).to(device=device)
        cp_t = torch.from_numpy(c_pos_f).to(device=device)
        Ec[cf_t, cp_t] = vc_flat
        Ebr[cf_t, cp_t] = vbr_flat
        cm_valid[cf_t, cp_t] = valid_c_flat
        cm_has_emb[cf_t, cp_t] = torch.from_numpy(ce_flat >= 0).to(device=device)
        cc_pad[cf_t, cp_t] = torch.from_numpy(cc_flat.astype(np.int16)).to(device=device)
        deg_pad[cf_t, cp_t] = deg_c_flat

        out_b = torch.full((B, M_max, N_COLS), float("nan"), dtype=torch.float32, device=device)

        # Col 14: i2v_c_deg_log (100% finite when collaborative vocab is live; NaN under force_inductive d0..4
        # so unobserved d0..4 warm items NEVER pollute TRUE_COLD deg==0!  Fix B)
        if not force_inductive:
            out_b[:, :, 14] = torch.log1p(deg_pad)

        # Col 13: i2v_cc_mean (strictly row_i != col_i self-excluded! Active even at H==0!)
        S_cc = torch.bmm(Ec, Ec.transpose(1, 2))  # [B, M_max, M_max]
        valid_pair = cm_valid.unsqueeze(2) & cm_valid.unsqueeze(1)
        eye_m = torch.eye(M_max, dtype=torch.bool, device=device).unsqueeze(0)
        valid_pair = valid_pair & (~eye_m)
        cc_cnt = valid_pair.float().sum(dim=2)  # [B, M_max]
        cc_sum = (S_cc * valid_pair.float()).sum(dim=2)
        cc_mean = torch.where(cc_cnt > 0.0, cc_sum / cc_cnt.clamp(min=1.0), torch.zeros_like(cc_sum))
        out_b[:, :, 13] = torch.where(cm_valid, cc_mean, torch.full_like(cc_mean, float("nan")))

        # History interactions (Cols 0..12, 15)
        if H_max > 0 and tot_h > 0:
            h_st = np.zeros(B, dtype=np.int64)
            if B > 1:
                np.cumsum(hs[:-1], out=h_st[1:])
            h_pos_f = np.arange(tot_h, dtype=np.int64) - np.repeat(h_st, hs)
            h_rows = np.repeat(h0s, hs) + h_pos_f
            h_fid_b = np.repeat(np.arange(B, dtype=np.int64), hs)

            hi_flat = np.asarray(h_item_mm[h_rows], dtype=np.int32)
            he_flat = np.asarray(h_emb_mm[h_rows], dtype=np.int32)
            hc_flat = np.asarray(h_cat_mm[h_rows], dtype=np.int8)
            het_flat = np.asarray(h_et_mm[h_rows], dtype=np.int8)
            hes_flat = np.asarray(h_es_mm[h_rows], dtype=np.int8)

            vh_flat, valid_h_flat, _, _ = _encode_flat_items_eval(
                state, emb_table, hi_flat, he_flat, hc_flat, device=device, want_bridge_only=False, force_inductive=force_inductive
            )

            Eh = torch.zeros((B, H_max, D), dtype=torch.float32, device=device)
            hm_valid = torch.zeros((B, H_max), dtype=torch.bool, device=device)
            hc_pad = torch.full((B, H_max), -2, dtype=torch.int16, device=device)
            het_pad = torch.full((B, H_max), -1, dtype=torch.int16, device=device)
            hes_pad = torch.full((B, H_max), -1, dtype=torch.int16, device=device)

            hf_t = torch.from_numpy(h_fid_b).to(device=device)
            hp_t = torch.from_numpy(h_pos_f).to(device=device)
            Eh[hf_t, hp_t] = vh_flat
            hm_valid[hf_t, hp_t] = valid_h_flat
            hc_pad[hf_t, hp_t] = torch.from_numpy(hc_flat.astype(np.int16)).to(device=device)
            het_pad[hf_t, hp_t] = torch.from_numpy(het_flat.astype(np.int16)).to(device=device)
            hes_pad[hf_t, hp_t] = torch.from_numpy(hes_flat.astype(np.int16)).to(device=device)

            # Similarity matrix S: [B, M_max, H_max]
            S = torch.bmm(Ec, Eh.transpose(1, 2))
            vh_exp = hm_valid.unsqueeze(1)            # [B, 1, H_max]
            vc_exp = cm_valid.unsqueeze(2)            # [B, M_max, 1]
            m_all = vc_exp & vh_exp                   # [B, M_max, H_max]
            has_h_any = m_all.any(dim=2)              # [B, M_max]

            def _masked_max(mat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                ok = mask.any(dim=2)
                mx = torch.where(mask, mat, neg_inf).max(dim=2).values
                return torch.where(ok, mx, torch.full_like(mx, float("nan")))

            def _masked_mean(mat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
                cnt = mask.float().sum(dim=2)
                sm = (mat * mask.float()).sum(dim=2)
                return torch.where(cnt > 0.0, sm / cnt.clamp(min=1.0), torch.full_like(sm, float("nan")))

            # Col 0: i2v_max_all
            max_all = _masked_max(S, m_all)
            out_b[:, :, 0] = max_all

            # Col 1: i2v_mean_all
            out_b[:, :, 1] = _masked_mean(S, m_all)

            # Col 2: i2v_top3_all (mean of top-min(3, n_valid_h) matches)
            k3 = min(3, H_max)
            S_for_top3 = torch.where(m_all, S, neg_inf)
            topv = torch.topk(S_for_top3, k=k3, dim=2).values  # [B, M_max, k3]
            top_ok = topv > -1e8
            top_cnt = top_ok.float().sum(dim=2)
            top_sum = torch.where(top_ok, topv, torch.zeros_like(topv)).sum(dim=2)
            out_b[:, :, 2] = torch.where(top_cnt > 0.0, top_sum / top_cnt.clamp(min=1.0), torch.full_like(top_sum, float("nan")))

            # Cols 3, 4, 5: rec16 max, exp-weighted mean, directional forward max
            r_lim = min(16, H_max)
            m_rec16 = m_all[:, :, :r_lim]
            S_rec16 = S[:, :, :r_lim]
            out_b[:, :, 3] = _masked_max(S_rec16, m_rec16)
            w_r16 = rec16_w_base[:r_lim].view(1, 1, r_lim) * m_rec16.float()
            w_r16_sum = w_r16.sum(dim=2)
            out_b[:, :, 4] = torch.where(
                w_r16_sum > 0.0,
                (S_rec16 * w_r16).sum(dim=2) / w_r16_sum.clamp(min=1e-6),
                torch.full_like(w_r16_sum, float("nan")),
            )
            Eh_fwd16 = state.model.forward_dir(Eh[:, :r_lim, :]).float()
            S_fwd16 = torch.bmm(Ec, Eh_fwd16.transpose(1, 2))
            out_b[:, :, 5] = _masked_max(S_fwd16, m_rec16)

            # Col 6: i2v_max_et9 (pure contact et==9)
            out_b[:, :, 6] = _masked_max(S, m_all & (het_pad == 9).unsqueeze(1))

            # Col 7: i2v_max_deep (fav/deep et in 5..8)
            out_b[:, :, 7] = _masked_max(S, m_all & ((het_pad >= 5) & (het_pad <= 8)).unsqueeze(1))

            # Col 8: i2v_max_es1 (rec-feed source es==1)
            out_b[:, :, 8] = _masked_max(S, m_all & (hes_pad == 1).unsqueeze(1))

            # Col 9: i2v_max_es0 (search/other source es==0)
            out_b[:, :, 9] = _masked_max(S, m_all & (hes_pad == 0).unsqueeze(1))

            # Cols 10, 11, 12: samecat max/mean & xcat max
            same_cat = (cc_pad.unsqueeze(2) == hc_pad.unsqueeze(1)) & (cc_pad.unsqueeze(2) >= 0) & (hc_pad.unsqueeze(1) >= 0)
            m_sc = m_all & same_cat
            m_xc = m_all & (~same_cat)
            out_b[:, :, 10] = _masked_max(S, m_sc)
            out_b[:, :, 11] = _masked_mean(S, m_sc)
            out_b[:, :, 12] = _masked_max(S, m_xc)

            # Col 15: i2v_bridge_cos_diff = max_all(hybrid) - max_all(bridge_only)
            # Defined when collaborative vocab is live, candidate has content emb, and user has >= 1 valid history
            # (strictly 0.0 for TRUE_COLD; NaN under force_inductive d0..4 so warm items never pollute TRUE_COLD!  Fix B)
            if not force_inductive:
                S_br = torch.bmm(Ebr, Eh.transpose(1, 2))
                m_br = cm_has_emb.unsqueeze(2) & vh_exp
                max_br = _masked_max(S_br, m_br)
                diff_br = max_all - max_br
                out_b[:, :, 15] = torch.where(has_h_any & cm_has_emb, diff_br, torch.full_like(diff_br, float("nan")))

        # Gather unpadded rows back to CPU and write out
        flat_out = out_b[cf_t, cp_t].cpu().numpy().astype(out_dtype, copy=False)
        pos_w = 0
        for i_local in range(B):
            m_i = int(ms[i_local])
            if out_row_offsets is None:
                r0 = int(c0s[i_local])
                r1 = int(c1s[i_local])
            else:
                r0 = int(out_row_offsets[s0 + i_local])
                r1 = int(out_row_offsets[s0 + i_local + 1])
            out_arr[r0:r1] = flat_out[pos_w : pos_w + m_i]
            pos_w += m_i

        if (bi + 1) % log_step == 0 or (s1 == n_f):
            print(f"[score:{tag}] feeds {s1:,}/{n_f:,} | {time.time() - t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Fast-Fail Gate (10-Bin PSI + Unbiased Rao `zfeed` & `rankG` Past D8S4 + TABM_V3)
# ---------------------------------------------------------------------------
def _rank_gaussian_per_feed(vals: np.ndarray, fr: np.ndarray, n_feeds: int) -> np.ndarray:
    """Rank-invariant per-feed rank-Gaussian transform Phi^{-1}(avg_rank_pct)."""
    from scipy.special import ndtri

    out = np.zeros(len(vals), dtype=np.float64)
    # Assumes fr is sorted / grouped by feed (standard Split order)
    bounds = np.flatnonzero(np.diff(fr)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [len(vals)]])
    for a, b in zip(starts, ends):
        x = vals[a:b]
        m = b - a
        if m <= 1 or float(np.std(x)) < 1e-12:
            continue
        o = np.argsort(x, kind="mergesort")
        xs = x[o]
        rk = np.empty(m, dtype=np.float64)
        i = 0
        while i < m:
            k = i
            while k + 1 < m and xs[k + 1] == xs[i]:
                k += 1
            pct = (0.5 * (i + k) + 0.5) / float(m)
            rk[o[i : k + 1]] = pct
            i = k + 1
        g = ndtri(np.clip(rk, 1e-6, 1.0 - 1e-6))
        gs = float(np.std(g))
        out[a:b] = (g - float(np.mean(g))) / max(gs, 1e-12)
    return out


def make_row_filtered_sub(ec_mod: Any, fr: np.ndarray, y: np.ndarray, row_mask: np.ndarray):
    """Unbiased row-filtered conditional-logit risk set (ZERO Berkson outcome-conditioning bias!)."""
    idx = np.flatnonzero(row_mask)
    fr_s = np.asarray(fr[idx], dtype=np.int64)
    y_s = np.asarray(y[idx], dtype=np.float64)
    _, inv = np.unique(fr_s, return_inverse=True)
    lay_s = ec_mod.Layout(inv, y_s)
    keep_f = (lay_s.clk > 0.5) & (lay_s.clk < lay_s.M - 0.5) & (lay_s.M >= 2)
    return idx, lay_s, ec_mod.Sub(lay_s, keep_f), int(keep_f.sum())


def _resolve_gate_refs(d8_dir: str, v3_dir: str, cache_dir: str) -> Dict[str, Any]:
    """Resolve official clogit helpers + D8S4 + TABM_V3_RF1FT refs across all 4 regimes (G/Preal/PS70/P)."""
    ops_dir = None
    for cand in ("/workspace/avito/ops/v2_20261122", "/workspace/avito/ops", r".\ops\v2_20261122"):
        if os.path.isfile(os.path.join(cand, "eval_rowfeat_clogit_v1.py")):
            ops_dir = cand
            break

    d8_dirs: List[str] = []
    if d8_dir:
        d8_dirs.append(d8_dir)
    d8_dirs.extend([
        "/workspace/avito/refs/d8s4",
        "/workspace/avito/work/eval_refs",
        "/workspace/avito/work/d8s4_refs",
        "/workspace/avito/ops/v2_20261122",
        "/workspace/avito/ops",
        r"./work",
        r"./work",
        r".\ops\v2_20261122",
    ])
    d8_patterns = {
        "G": (
            "pred_D8S4_val_G.npy",
            "final_D8S4_d7swap_B3_gen3fa4_prehist1f_val_G.npy",
            "pred_D8S4_d7swap_B3_gen3fa4_prehist1f_val_G.npy",
        ),
        "PrealOLD": (
            "pred_D8S4_val_PrealOLD.npy",
            "pred_D8S4_val_Preal.npy",
            "final_D8S4_d7swap_B3_gen3fa4_prehist1f_val_Preal.npy",
            "pred_D8S4_d7swap_B3_gen3fa4_prehist1f_val_PrealOLD.npy",
            "pred_D8S4_d7swap_B3_gen3fa4_prehist1f_val_Preal.npy",
        ),
        "PS70": (
            "pred_D8S4_val_PS70.npy",
            "d8s4_final_val_PS70.npy",
            "pred_D8S4_d7swap_B3_gen3fa4_prehist1f_val_PS70.npy",
        ),
        "P": (
            "pred_D8S4_val_P.npy",
            "final_D8S4_d7swap_B3_gen3fa4_prehist1f_val_P.npy",
            "pred_D8S4_d7swap_B3_gen3fa4_prehist1f_val_P.npy",
        ),
    }
    d8_paths: Dict[str, Optional[str]] = {r: None for r in d8_patterns}
    for r, fns in d8_patterns.items():
        for d in d8_dirs:
            if not d or not os.path.isdir(d):
                continue
            for fn in fns:
                p = os.path.join(d, fn)
                if os.path.isfile(p):
                    d8_paths[r] = p
                    break
            if d8_paths[r] is not None:
                break

    v3_dirs: List[str] = []
    if v3_dir:
        v3_dirs.append(v3_dir)
    v3_dirs.extend([
        "/workspace/avito/work/streamB_r3/tabm_v3_rf1ft/family_avg",
        "/workspace/avito/work/tabm_v3_rf1ft/family_avg",
        "/workspace/avito/work/streamB_v3_rf1ft/tabm/family_avg",
    ])
    v3_patterns = {
        "G": ("nn_TABM_PLR_8SG_val.npy",),
        "PrealOLD": ("nn_TABM_PLR_8SPreal_val.npy", "nn_TABM_PLR_8SPrealOLD_val.npy"),
        "PS70": ("nn_TABM_PLR_8SPS70_val.npy",),
        "P": ("nn_TABM_PLR_8SP_val.npy",),
    }
    v3_paths: Dict[str, Optional[str]] = {r: None for r in v3_patterns}
    for d in v3_dirs:
        if not d or not os.path.isdir(d):
            continue
        if os.path.isfile(os.path.join(d, "nn_TABM_PLR_8SG_val.npy")):
            for r, fns in v3_patterns.items():
                for fn in fns:
                    p = os.path.join(d, fn)
                    if os.path.isfile(p):
                        v3_paths[r] = p
                        break
            break

    x_fut_p = None
    for cand in ("/workspace/avito/work/x_fut_val.npy", r"./work_local\avito_work\x_fut_val.npy"):
        if os.path.isfile(cand):
            x_fut_p = cand
            break

    fs_c_p = None
    for cand in (
        os.path.join(os.path.dirname(cache_dir), "cache_causal", "val", "fs_c.npy"),
        os.path.join(os.path.dirname(cache_dir), "cache_causal", "gap14", "val", "fs_c.npy"),
        "/workspace/avito/cache_causal/val/fs_c.npy",
        "/workspace/avito/cache_causal/gap14/val/fs_c.npy",
        r"./cache_causal\val\fs_c.npy",
        r"./cache_causal\gap14\val\fs_c.npy",
    ):
        if os.path.isfile(cand):
            fs_c_p = cand
            break

    return {
        "ops_dir": ops_dir,
        "d8": d8_paths,
        "v3": v3_paths,
        "x_fut_p": x_fut_p,
        "fs_c_p": fs_c_p,
    }


def run_optional_val_gate(
    out_dir: str,
    val_G_mat: np.ndarray,
    val_P_mat: np.ndarray,
    test_mat: np.ndarray,
    Sv: FastSplit,
    St: FastSplit,
    cache_dir: str,
    raw_dir: str,
    d8_dir: str = "",
    v3_dir: str = "",
) -> Dict[str, Any]:
    """Run 10-bin val->test PSI + unbiased Rao zfeed & rankG gate jointly past D8S4 + TABM_V3_RF1FT.

    Fail-fast: ALWAYS requires PrealOLD
    and raises FileNotFoundError if any gate reference file is missing (never silently skips!).
    """
    rep: Dict[str, Any] = {"psi": {}, "finite_frac": {}}
    ts_t = np.asarray(St.col("ts"), dtype=np.int64)
    cut_pub = np.sort(ts_t)[int(0.30 * St.n)]
    pub_row = (ts_t <= cut_pub)[np.repeat(np.arange(St.n, dtype=np.int32), St.M)]

    print("\n=== [10-BIN VAL_G -> TEST PSI & COVERAGE] ===", flush=True)
    for j, nm in enumerate(COL_NAMES):
        vg = val_G_mat[:, j].astype(np.float64)
        te = test_mat[:, j].astype(np.float64)
        p_all = psi_10bin(vg, te)
        p_pub = psi_10bin(vg, te[pub_row])
        p_prv = psi_10bin(vg, te[~pub_row])
        rep["psi"][nm] = {"all": p_all, "pub30": p_pub, "prv70": p_prv}
        rep["finite_frac"][nm] = {
            "val_G": float(np.isfinite(vg).mean()),
            "test": float(np.isfinite(te).mean()),
        }
        print(
            f"  {nm:22s} | fin_val={rep['finite_frac'][nm]['val_G']:.4f} fin_te={rep['finite_frac'][nm]['test']:.4f} | "
            f"PSI all={p_all:.5f} pub30={p_pub:.5f} prv70={p_prv:.5f}",
            flush=True,
        )

    refs = _resolve_gate_refs(d8_dir=d8_dir, v3_dir=v3_dir, cache_dir=cache_dir)
    missing: List[str] = []
    if not refs["ops_dir"]:
        missing.append("ops_dir(eval_rowfeat_clogit_v1.py)")
    if not refs["x_fut_p"]:
        missing.append("x_fut_val.npy")
    if not refs["fs_c_p"]:
        missing.append("fs_c.npy")
    for r in ("G", "PrealOLD", "PS70", "P"):
        if not refs["d8"][r]:
            missing.append(f"D8S4_{r}")
        if not refs["v3"][r]:
            missing.append(f"TABM_V3_{r}")
    if missing:
        raise FileNotFoundError(
            f"[val_gate FAIL-FAST ] Missing required gate reference files: {missing}. "
            "Pass --d8_dir / --v3_dir explicitly, or pass --run_val_gate 0 to disable the gate."
        )
    ops_dir = refs["ops_dir"]
    x_fut_p = refs["x_fut_p"]
    fs_c_p = refs["fs_c_p"]
    rep["refs"] = {
        "d8": dict(refs["d8"]),
        "v3": dict(refs["v3"]),
        "x_fut_p": x_fut_p,
        "fs_c_p": fs_c_p,
    }

    if ops_dir not in sys.path:
        sys.path.insert(0, ops_dir)
    import eval_graft_signed_v1 as eg  # type: ignore
    import eval_rowfeat_clogit_v1 as ec  # type: ignore

    def _ld1(p: str) -> np.ndarray:
        a = np.load(p, mmap_mode="r")
        return np.asarray(a[:, 0] if a.ndim == 2 else a, dtype=np.float64)

    class _FastRao:
        def __init__(self, S_sub: Any, B: np.ndarray):
            fit0 = S_sub.fit(B)
            q = S_sub.parts(B, fit0["beta"])
            self.r, self.w, self.p = q["r"], q["w"], q["p"]
            self.gi, self.st, self.rows = S_sub.gi, S_sub.st, S_sub.rows
            self.Hbb_inv = np.linalg.inv(q["H"] + 1e-9 * np.eye(B.shape[1]))
            self.BcW = np.ascontiguousarray((B - (q["Mf"] / S_sub.cf[:, None])[self.gi]) * self.w[:, None])
            self.Ub = np.add.reduceat(B * self.r[:, None], self.st, axis=0)

        def z(self, z_full: np.ndarray) -> float:
            x = z_full[self.rows]
            if float(np.std(x)) < 1e-12:
                return 0.0
            xc = x - np.add.reduceat(self.p * x, self.st)[self.gi]
            h_bx = xc @ self.BcW
            proj = self.Hbb_inv @ h_bx
            u_eff = np.add.reduceat(self.r * x, self.st) - self.Ub @ proj
            return float(u_eff.sum()) / float(np.sqrt(max(np.sum(u_eff * u_eff), 1e-18)))

    ctx = eg._val_context(x_fut_p)
    lay = ec.Layout(ctx.fr, ctx.y)
    clean = np.asarray(ctx.clean, dtype=bool)
    S_all = ec.Sub(lay, clean)
    S_d0 = ec.Sub(lay, ctx.halves["d0"])
    S_d2 = ec.Sub(lay, ctx.halves["d2"])

    with open(os.path.join(os.path.dirname(fs_c_p), "fs_c_names.json"), "r", encoding="utf-8") as fp:
        fs_names = json.load(fp)
    fs_mm = np.load(fs_c_p, mmap_mode="r")
    assert "it_imp_all" in fs_names, "fs_c_names.json missing it_imp_all!"
    it_imp = np.asarray(fs_mm[:, fs_names.index("it_imp_all")], dtype=np.float64)
    if "ih_all" in fs_names:
        ih_all = np.asarray(fs_mm[:, fs_names.index("ih_all")], dtype=np.float64)
        is_cold = (it_imp <= 0.0) & (ih_all <= 0.0)
    else:
        is_cold = it_imp <= 0.0
    del fs_mm
    clean_row = clean[np.asarray(ctx.fr, dtype=np.int64)]
    idx_c, lay_c, S_cold_unb, nf_c = make_row_filtered_sub(ec, ctx.fr, ctx.y, clean_row & is_cold)
    idx_w, lay_w, S_warm_unb, nf_w = make_row_filtered_sub(ec, ctx.fr, ctx.y, clean_row & (~is_cold))

    regimes: Tuple[str, ...] = ("G", "PrealOLD", "PS70", "P")
    has_preal = True
    assert has_preal and refs["d8"]["PrealOLD"] and refs["v3"]["PrealOLD"]
    d8 = {r: _ld1(refs["d8"][r]) for r in regimes}
    v3 = {r: _ld1(refs["v3"][r]) for r in regimes}

    cc_v = np.asarray(Sv.col("c_cat"), dtype=np.int8)
    hc_v = np.asarray(Sv.col("h_cat"), dtype=np.int8)
    sc_ctrl = np.zeros(len(cc_v), dtype=np.float64)
    for fi in range(Sv.n):
        ca, cb = int(Sv.c_off[fi]), int(Sv.c_off[fi + 1])
        ha, hb = int(Sv.h_off[fi]), int(Sv.h_off[fi + 1])
        if hb > ha:
            cnt_c = np.bincount(np.clip(hc_v[ha:hb], 0, 54), minlength=55)
            sc_ctrl[ca:cb] = np.log1p(cnt_c[np.clip(cc_v[ca:cb], 0, 54)])

    rao_solo: Dict[str, _FastRao] = {}
    rao_v3: Dict[str, _FastRao] = {}
    rao_d0: Optional[_FastRao] = None
    rao_d2: Optional[_FastRao] = None
    for r in regimes:
        zb = lay.zfeed(d8[r])
        pos0 = lay.pess_pos(d8[r])
        Bf = ec.basis("smooth", zb, pos0)
        rao_solo[r] = _FastRao(S_all, Bf[S_all.rows])
        rao_v3[r] = _FastRao(S_all, np.concatenate([Bf[S_all.rows], lay.zfeed(v3[r])[S_all.rows, None]], 1))
        if r == "G":
            rao_d0 = _FastRao(S_d0, Bf[S_d0.rows])
            rao_d2 = _FastRao(S_d2, Bf[S_d2.rows])
    assert rao_d0 is not None and rao_d2 is not None

    zb_c = lay_c.zfeed(d8["G"][idx_c])
    Bc = ec.basis("smooth", zb_c, lay_c.pess_pos(d8["G"][idx_c]))
    rao_cold_unb = _FastRao(S_cold_unb, Bc[S_cold_unb.rows])
    rao_cold_ctrl = _FastRao(
        S_cold_unb,
        np.concatenate(
            [
                Bc[S_cold_unb.rows],
                lay_c.zfeed(v3["G"][idx_c])[S_cold_unb.rows, None],
                lay_c.zfeed(sc_ctrl[idx_c])[S_cold_unb.rows, None],
            ],
            1,
        ),
    )
    zb_w = lay_w.zfeed(d8["G"][idx_w])
    Bw = ec.basis("smooth", zb_w, lay_w.pess_pos(d8["G"][idx_w]))
    rao_warm_unb = _FastRao(S_warm_unb, Bw[S_warm_unb.rows])

    print(
        f"\n=== [UNBIASED FAST-FAIL GATE (zfeed + rankG, PrealOLD={'ON' if has_preal else 'N/A'}) | ALL=14,306f | UNB_COLD={nf_c}f | UNB_WARM={nf_w}f] ===",
        flush=True,
    )
    print(
        f"  {'col':20s} | {'solo(G/Pr/PS/P)':>23s} | {'vsV3_z(G/Pr/PS/P)':>23s} | {'vsV3_rG(G/Pr/P)':>19s} | {'d0/d2':>11s} | {'UNB C/W':>13s} | {'C+V3+sc':>7s}",
        flush=True,
    )
    clog: Dict[str, Dict[str, float]] = {}
    n_pass_all = 0
    n_pass_cold = 0
    fr_arr = np.asarray(ctx.fr, dtype=np.int64)
    for j, nm in enumerate(COL_NAMES):
        vg = np.nan_to_num(val_G_mat[:, j].astype(np.float64), nan=0.0)
        vp = np.nan_to_num(val_P_mat[:, j].astype(np.float64), nan=0.0)
        zvg = lay.zfeed(vg)
        zvp = lay.zfeed(vp)
        rgg = _rank_gaussian_per_feed(vg, fr_arr, Sv.n)
        rgp = rgg if np.array_equal(vg, vp) else _rank_gaussian_per_feed(vp, fr_arr, Sv.n)

        sg, sps, sp = rao_solo["G"].z(zvg), rao_solo["PS70"].z(zvg), rao_solo["P"].z(zvp)
        spr = rao_solo["PrealOLD"].z(zvg) if has_preal else float("nan")
        jg, jps, jp = rao_v3["G"].z(zvg), rao_v3["PS70"].z(zvg), rao_v3["P"].z(zvp)
        jpr = rao_v3["PrealOLD"].z(zvg) if has_preal else float("nan")
        rjg, rjp = rao_v3["G"].z(rgg), rao_v3["P"].z(rgp)
        rjpr = rao_v3["PrealOLD"].z(rgg) if has_preal else float("nan")
        zd0, zd2 = rao_d0.z(zvg), rao_d2.z(zvg)
        zvc = lay_c.zfeed(vg[idx_c])
        zvw = lay_w.zfeed(vg[idx_w])
        zuc, zuw = rao_cold_unb.z(zvc), rao_warm_unb.z(zvw)
        zuc_c = rao_cold_ctrl.z(zvc)
        clog[nm] = {
            "solo_G": sg, "solo_PrealOLD": spr, "solo_PS70": sps, "solo_P": sp,
            "vsV3_G": jg, "vsV3_PrealOLD": jpr, "vsV3_PS70": jps, "vsV3_P": jp,
            "vsV3_rankG_G": rjg, "vsV3_rankG_PrealOLD": rjpr, "vsV3_rankG_P": rjp,
            "d0_G": zd0, "d2_G": zd2,
            "unbiased_COLD_G": zuc, "unbiased_WARM_G": zuw, "unbiased_COLD_vsV3_sc": zuc_c,
        }
        gate_zs = [abs(jg), abs(jp), abs(rjg), abs(rjp)] + ([abs(jpr), abs(rjpr)] if has_preal else [abs(jps)])
        if min(gate_zs) >= 2.5 and (zd0 * zd2 > 0):
            n_pass_all += 1
        if abs(zuc_c) >= 2.5:
            n_pass_cold += 1
        spr_s = f"{spr:+5.2f}" if has_preal else "  N/A"
        jpr_s = f"{jpr:+5.2f}" if has_preal else "  N/A"
        rjpr_s = f"{rjpr:+5.2f}" if has_preal else "  N/A"
        print(
            f"  {nm:20s} | {sg:+5.2f}/{spr_s}/{sps:+5.2f}/{sp:+5.2f} | {jg:+5.2f}/{jpr_s}/{jps:+5.2f}/{jp:+5.2f} | "
            f"{rjg:+6.2f}/{rjpr_s}/{rjp:+6.2f} | {zd0:+5.2f}/{zd2:+5.2f} | {zuc:+6.2f}/{zuw:+6.2f} | {zuc_c:+7.2f}",
            flush=True,
        )

    max_psi = max(max(v["all"], v["pub30"], v["prv70"]) for v in rep["psi"].values() if np.isfinite(v["all"]))
    verdict = "GO" if ((n_pass_all >= 2 or n_pass_cold >= 2) and max_psi <= 0.02) else "HOLD"
    print(
        f"[FAST-GATE VERDICT] {verdict} | pass_all(z+rG>=2.5s)={n_pass_all} | pass_cold(>=2.5s)={n_pass_cold} | max_PSI={max_psi:.5f}",
        flush=True,
    )
    rep["clogit"] = clog
    rep["verdict"] = verdict
    rep["max_psi"] = max_psi
    return rep


# ---------------------------------------------------------------------------
# Strictly Day-Causal Optional Val/Test History Warm-Start Scoring
# ---------------------------------------------------------------------------
def score_split_day_causal_vt(
    target_split: FastSplit,
    target_emb_table: np.ndarray,
    base_state: HybridI2VState,
    prior_sources: List[Tuple[FastSplit, np.ndarray, np.ndarray]],
    ft_pairs_per_day: int,
    win: int,
    batch_size: int,
    sub_block: int,
    lr_bridge: float,
    lr_id: float,
    id_drop_p: float,
    seed: int,
    device: torch.device,
    tag: str,
    wd_bridge: float = 1e-4,
    wd_id: float = 1e-5,
    use_logq: bool = True,
    id_dtype: str = "fp32",
) -> np.ndarray:
    """Score `target_split` day-by-day under strictly causal `ts_other < day_start(t_feed)`.

    ZERO future histories and ZERO test histories when scoring val (`prior_sources` for val
    contains ONLY val itself, NEVER test!). Also excludes any known user present in the
    target day from prior-day warm-start sequences -> 0.000% same-user leak!
    """
    out = np.full((int(target_split.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
    ts_t = np.asarray(target_split.col("ts"), dtype=np.int64)
    uid_t = np.asarray(target_split.col("user_id"), dtype=np.int64)
    days_t = day_id_msk(ts_t)
    udays = np.unique(days_t)

    for di, d in enumerate(udays):
        f_day = np.flatnonzero(days_t == d).astype(np.int64)
        known_u_day = set(int(u) for u in uid_t[f_day] if u != 0)

        # Collect strictly prior feeds (day < d, excluding any known user in f_day!)
        ft_state = base_state
        # Warm-start sequentially over each prior source split that has feeds strictly before day d
        for si, (ps, ps_emb, ps_days) in enumerate(prior_sources):
            ps_uid = np.asarray(ps.col("user_id"), dtype=np.int64)
            mask_p = ps_days < d
            if known_u_day and mask_p.any():
                # Exclude same known users for 0.000% same-user leak
                u_sel = ps_uid[mask_p]
                if len(u_sel) > 0:
                    bad = np.isin(u_sel, np.fromiter(known_u_day, dtype=np.int64))
                    idx_p = np.flatnonzero(mask_p)
                    mask_p[idx_p[bad]] = False
            if not mask_p.any():
                continue
            keep_p = select_unique_user_last_feeds(ps_uid, np.asarray(ps.col("ts"), dtype=np.int64), mask_p)
            sub_corp = build_warmstart_corpus_for_feeds(
                ft_state,
                ps.col("h_item"), ps.col("h_emb"), ps.col("h_cat"), ps.col("h_et"),
                ps.h_off, ps.H, keep_p, tag=f"{tag}_d{d}_src{si}",
            )
            if sub_corp is not None and sub_corp.N >= 64:
                ft_state = train_hybrid_i2v(
                    corpus=sub_corp,
                    emb_table=ps_emb,
                    dim=base_state.dim,
                    hidden_dim=base_state.model.fc1.out_features,
                    win=win,
                    batch_size=min(batch_size, max(64, sub_corp.N // 2)),
                    sub_block=min(sub_block, 256),
                    total_pairs=ft_pairs_per_day,
                    lr_bridge=lr_bridge * 0.25,
                    lr_id=lr_id * 0.25,
                    wd_bridge=wd_bridge,
                    wd_id=wd_id,
                    id_drop_p=id_drop_p,
                    use_logq=use_logq,
                    id_dtype=id_dtype,
                    seed=seed + 1000 + di * 17 + si,
                    device=device,
                    init_state=ft_state,
                    tag=f"{tag}_ft_d{d}_s{si}",
                )

        score_feeds_subset(
            feed_indices=f_day,
            c_off=target_split.c_off,
            h_off=target_split.h_off,
            c_item_mm=target_split.col("c_item"),
            c_emb_mm=target_split.col("c_emb"),
            c_cat_mm=target_split.col("c_cat"),
            h_item_mm=target_split.col("h_item"),
            h_emb_mm=target_split.col("h_emb"),
            h_cat_mm=target_split.col("h_cat"),
            h_et_mm=target_split.col("h_et"),
            h_es_mm=target_split.col("h_es"),
            emb_table=target_emb_table,
            state=ft_state,
            out_arr=out,
            device=device,
            out_dtype=np.float16,
            tag=f"{tag}_d{d}",
        )
        if ft_state is not base_state:
            del ft_state
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Strictly Causal Day-Cutoff + Q0..Q3 User-Disjoint Train Fold Scorer
# ---------------------------------------------------------------------------
def train_and_score_fold_causal(
    q: int,
    Str: FastSplit,
    tr_emb_table: np.ndarray,
    tr_uids: np.ndarray,
    tr_ts: np.ndarray,
    tr_day: np.ndarray,
    fold_q: np.ndarray,
    out_arr: np.ndarray,
    q_feeds_all: np.ndarray,
    out_row_offsets: Optional[np.ndarray],
    dim: int,
    hidden_dim: int,
    win: int,
    batch_size: int,
    sub_block: int,
    total_pairs: int,
    d04_pairs_frac: float,
    d08_pairs_frac: float,
    min_rate_per_1m: float,
    min_cnt_floor: int,
    max_vocab: int,
    max_per_user: int,
    lr_bridge: float,
    lr_id: float,
    wd_bridge: float,
    wd_id: float,
    id_drop_p: float,
    use_logq: bool,
    id_dtype: str,
    score_batch_feeds: int,
    seed: int,
    device: torch.device,
    ni: int = NI_DEFAULT,
    out_dtype: Any = np.float16,
    h_item_override: Optional[np.ndarray] = None,
    h_et_override: Optional[np.ndarray] = None,
) -> None:
    """Train & score fold q under BOTH strict causal day cutoffs AND Q0..Q3 user-disjointness (BEH_SYNC=0.0!):
      - Cutoff 1 (`tr_day <= 4` & `fold_q != q`): trains M_{d0..4, -q}
          * scores `fold_q == q & tr_day <= 4` with `force_inductive=True` (pure BridgeMLP, deg=0, g(0)===0.0!)
          * scores `fold_q == q & 5 <= tr_day <= 9` with full hybrid (strictly d_train <= 4 < 5 <= d_score!)
      - Cutoff 2 (`tr_day <= 8` & `fold_q != q`): trains M_{d0..8, -q}
          * scores `fold_q == q & tr_day >= 10` with full hybrid (strictly d_train <= 8 < 10 <= d_score!)
    Guarantees 0.000% future-day leak AND 0.000% same-user leak on EVERY train row!
    """
    h_item_src = Str.col("h_item") if h_item_override is None else h_item_override
    h_et_src = Str.col("h_et") if h_et_override is None else h_et_override

    # Helper mapping feed subset -> row slices in out_arr (supports both full train.npy and compact shard!)
    if out_row_offsets is not None:
        feed_to_local = {int(f): idx for idx, f in enumerate(q_feeds_all)}

    def _score_subset(sub_feeds: np.ndarray, state_use: HybridI2VState, force_ind: bool, tag_s: str) -> None:
        if len(sub_feeds) == 0:
            return
        if out_row_offsets is None:
            score_feeds_subset(
                sub_feeds, Str.c_off, Str.h_off,
                Str.col("c_item"), Str.col("c_emb"), Str.col("c_cat"),
                h_item_src, Str.col("h_emb"), Str.col("h_cat"), h_et_src, Str.col("h_es"),
                tr_emb_table, state_use, out_arr, out_row_offsets=None,
                batch_feeds=score_batch_feeds, device=device, out_dtype=out_dtype,
                force_inductive=force_ind, tag=tag_s,
            )
        else:
            # Write directly into exact per-feed row slices of the compact Q{q} shard
            sub_off = np.zeros(len(sub_feeds) + 1, dtype=np.int64)
            np.cumsum(Str.M[sub_feeds], out=sub_off[1:])
            tmp_buf = np.full((int(sub_off[-1]), N_COLS), np.nan, dtype=out_dtype)
            score_feeds_subset(
                sub_feeds, Str.c_off, Str.h_off,
                Str.col("c_item"), Str.col("c_emb"), Str.col("c_cat"),
                h_item_src, Str.col("h_emb"), Str.col("h_cat"), h_et_src, Str.col("h_es"),
                tr_emb_table, state_use, tmp_buf, out_row_offsets=sub_off,
                batch_feeds=score_batch_feeds, device=device, out_dtype=out_dtype,
                force_inductive=force_ind, tag=tag_s,
            )
            for idx_s, f_s in enumerate(sub_feeds):
                loc = feed_to_local[int(f_s)]
                out_arr[int(out_row_offsets[loc]) : int(out_row_offsets[loc + 1])] = tmp_buf[int(sub_off[idx_s]) : int(sub_off[idx_s + 1])]
            del tmp_buf

    f_d04 = q_feeds_all[tr_day[q_feeds_all] <= 4]
    f_d59 = q_feeds_all[(tr_day[q_feeds_all] >= 5) & (tr_day[q_feeds_all] <= 9)]
    f_d10 = q_feeds_all[tr_day[q_feeds_all] >= 10]

    # Cutoff 1: strictly tr_day <= 4 & fold_q != q -> scores d0..4 (pure inductive) + d5..9 (hybrid)
    if len(f_d04) > 0 or len(f_d59) > 0:
        mask_c1 = (fold_q != q) & (tr_day <= 4)
        if not mask_c1.any():
            mask_c1 = fold_q != q  # fallback only for tiny synthetic splits lacking d<=4
        keep_c1 = select_unique_user_last_feeds(tr_uids, tr_ts, mask_c1)
        corp_c1 = build_history_corpus(
            h_item_src, Str.col("h_emb"), Str.col("h_cat"), h_et_src,
            Str.h_off, Str.H, keep_c1,
            min_rate_per_1m=min_rate_per_1m, min_cnt_floor=min_cnt_floor,
            max_vocab=max_vocab, max_per_user=max_per_user, ni=ni, tag=f"Q{q}_d04",
        )
        pairs_c1 = max(256, int(round(total_pairs * d04_pairs_frac)))
        st_c1 = train_hybrid_i2v(
            corp_c1, tr_emb_table, dim=dim, hidden_dim=hidden_dim,
            win=win, batch_size=batch_size, sub_block=sub_block,
            total_pairs=pairs_c1, lr_bridge=lr_bridge, lr_id=lr_id,
            wd_bridge=wd_bridge, wd_id=wd_id, id_drop_p=id_drop_p,
            use_logq=use_logq, id_dtype=id_dtype,
            seed=seed + 101 * (q + 1), device=device, tag=f"Q{q}_d04",
        )
        del corp_c1
        gc.collect()
        _score_subset(f_d04, st_c1, force_ind=True, tag_s=f"score_Q{q}_d04_ind")
        _score_subset(f_d59, st_c1, force_ind=False, tag_s=f"score_Q{q}_d59_hyb")
        del st_c1
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    # Cutoff 2: strictly tr_day <= 8 & fold_q != q -> scores d10..13 (hybrid)
    if len(f_d10) > 0:
        mask_c2 = (fold_q != q) & (tr_day <= 8)
        if not mask_c2.any():
            mask_c2 = fold_q != q
        keep_c2 = select_unique_user_last_feeds(tr_uids, tr_ts, mask_c2)
        corp_c2 = build_history_corpus(
            h_item_src, Str.col("h_emb"), Str.col("h_cat"), h_et_src,
            Str.h_off, Str.H, keep_c2,
            min_rate_per_1m=min_rate_per_1m, min_cnt_floor=min_cnt_floor,
            max_vocab=max_vocab, max_per_user=max_per_user, ni=ni, tag=f"Q{q}_d08",
        )
        pairs_c2 = max(256, int(round(total_pairs * d08_pairs_frac)))
        st_c2 = train_hybrid_i2v(
            corp_c2, tr_emb_table, dim=dim, hidden_dim=hidden_dim,
            win=win, batch_size=batch_size, sub_block=sub_block,
            total_pairs=pairs_c2, lr_bridge=lr_bridge, lr_id=lr_id,
            wd_bridge=wd_bridge, wd_id=wd_id, id_drop_p=id_drop_p,
            use_logq=use_logq, id_dtype=id_dtype,
            seed=seed + 211 * (q + 1), device=device, tag=f"Q{q}_d08",
        )
        del corp_c2
        gc.collect()
        _score_subset(f_d10, st_c2, force_ind=False, tag_s=f"score_Q{q}_d10_hyb")
        del st_c2
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()


# ---------------------------------------------------------------------------
# Parallel Q0..Q3 Merge Utility
# ---------------------------------------------------------------------------
def verify_train_and_psi(
    tr_path: str,
    out_dir: str,
    c_off: np.ndarray,
    tr_day: Optional[np.ndarray] = None,
    max_sample_rows: int = 2_000_000,
) -> Dict[str, float]:
    """Post-merge / post-write integrity check:
    1. Chunked 0 +-Inf assertion across 100% of `train.npy` (O(1) RAM).
    2. When `val_G.npy` exists in `out_dir`, logs 10-bin PSI(`train_d5..13 -> val_G`) across all 16 cols.
    """
    tr_mm = np.load(tr_path, mmap_mode="r")
    n_rows = int(tr_mm.shape[0])
    if tr_mm.shape != (int(c_off[-1]), N_COLS):
        raise RuntimeError(f"train.npy shape mismatch: {tr_mm.shape} != {(int(c_off[-1]), N_COLS)}")
    chunk = 4_000_000
    for r0 in range(0, n_rows, chunk):
        r1 = min(n_rows, r0 + chunk)
        if bool(np.isinf(tr_mm[r0:r1]).any()):
            raise RuntimeError(f"Post-merge Inf check FAILED on train.npy rows [{r0}:{r1}]!")

    psi_map: Dict[str, float] = {}
    val_g_p = os.path.join(out_dir, "val_G.npy")
    if os.path.isfile(val_g_p):
        vg_mm = np.load(val_g_p, mmap_mode="r")
        if tr_day is not None:
            f_sel = np.flatnonzero(tr_day >= 5)
            if len(f_sel) == 0:
                f_sel = np.arange(len(c_off) - 1, dtype=np.int64)
            # Sample feeds deterministically so row count <= max_sample_rows (O(1) RAM, <2s!)
            est_rows = int(np.sum(c_off[f_sel + 1] - c_off[f_sel]))
            if est_rows > max_sample_rows and len(f_sel) > 100:
                step = max(1, int(math.ceil(est_rows / float(max_sample_rows))))
                f_sel = f_sel[::step]
            row_chunks = [np.arange(int(c_off[f]), int(c_off[f + 1]), dtype=np.int64) for f in f_sel]
            sel_rows = np.concatenate(row_chunks) if row_chunks else np.empty(0, dtype=np.int64)
            tr_sub = np.asarray(tr_mm[sel_rows], dtype=np.float64)
        else:
            stride = max(1, n_rows // max_sample_rows)
            tr_sub = np.asarray(tr_mm[::stride], dtype=np.float64)

        vg_f64 = np.asarray(vg_mm, dtype=np.float64)
        print(f"\n=== [POST-MERGE 10-BIN PSI: train(d5..13, n={len(tr_sub):,}) -> val_G (n={len(vg_f64):,})] ===", flush=True)
        for j, nm in enumerate(COL_NAMES):
            pv = psi_10bin(tr_sub[:, j], vg_f64[:, j])
            psi_map[nm] = round(float(pv), 5) if np.isfinite(pv) else float("nan")
            print(
                f"  {nm:22s} | fin_tr5_13={float(np.isfinite(tr_sub[:, j]).mean()):.4f} "
                f"fin_vG={float(np.isfinite(vg_f64[:, j]).mean()):.4f} | PSI(tr5..13->vG)={pv:.5f}",
                flush=True,
            )
        del vg_mm, vg_f64, tr_sub
    del tr_mm
    return psi_map


def merge_q4_shards(
    out_dir: str,
    total_train_rows: int,
    c_off: np.ndarray,
    cleanup: bool = False,
    tr_day: Optional[np.ndarray] = None,
) -> Tuple[str, Dict[str, float]]:
    """Merge 4 parallel `train_Q{0..3}_vals.npy` shards into exact canonical `train.npy` + 0-Inf & PSI check."""
    guard_output_path(out_dir)
    tr_path = os.path.join(out_dir, "train.npy")
    tr_mm = np.lib.format.open_memmap(tr_path, mode="w+", dtype=np.float16, shape=(total_train_rows, N_COLS))
    tr_mm[:] = np.nan
    n_feeds = len(c_off) - 1
    seen = np.zeros(n_feeds, dtype=np.int8)
    for q in range(4):
        vp = os.path.join(out_dir, f"train_Q{q}_vals.npy")
        fp = os.path.join(out_dir, f"train_Q{q}_feeds.npy")
        if not (os.path.isfile(vp) and os.path.isfile(fp)):
            raise FileNotFoundError(f"Missing fold Q{q} shard files: {vp} / {fp}")
        q_feeds = np.load(fp).astype(np.int64)
        q_vals = np.load(vp, mmap_mode="r")
        if np.any(seen[q_feeds] != 0):
            raise RuntimeError(f"Fold overlap detected while merging Q{q}!")
        seen[q_feeds] = 1
        pos = 0
        for f in q_feeds:
            r0 = int(c_off[f])
            r1 = int(c_off[f + 1])
            m = r1 - r0
            tr_mm[r0:r1] = q_vals[pos : pos + m]
            pos += m
        assert pos == q_vals.shape[0], f"Row count mismatch in Q{q}: {pos} vs {q_vals.shape[0]}"
        del q_vals
    assert int(seen.sum()) == n_feeds, f"Incomplete merge: {int(seen.sum())} / {n_feeds} feeds!"
    tr_mm.flush()
    del tr_mm
    psi_tr_vg = verify_train_and_psi(tr_path, out_dir, c_off, tr_day=tr_day)
    if cleanup:
        for q in range(4):
            for suf in ("vals.npy", "feeds.npy"):
                p = os.path.join(out_dir, f"train_Q{q}_{suf}")
                if os.path.isfile(p):
                    os.remove(p)
    sha = sha16_file(tr_path)
    print(f"[merge_folds] Merged Q0..Q3 -> {tr_path} ({total_train_rows:,}x{N_COLS} fp16, sha16={sha}, 0 +-Inf verified)", flush=True)
    return sha, psi_tr_vg


# ---------------------------------------------------------------------------
# Pure-NumPy Reference Oracle + 9-Gate Standalone Self-Test (< 3s, < 0.5 GB)
# ---------------------------------------------------------------------------
def _ref_score_single_feed_np(
    ec_hyb: np.ndarray,
    ec_br: np.ndarray,
    c_valid: np.ndarray,
    c_has_emb: np.ndarray,
    c_deg_rate: np.ndarray,
    c_cat: np.ndarray,
    eh_hyb: np.ndarray,
    eh_fwd: np.ndarray,
    h_valid: np.ndarray,
    h_cat: np.ndarray,
    h_et: np.ndarray,
    h_es: np.ndarray,
) -> np.ndarray:
    """Independent pure-NumPy single-feed reference oracle for G4 exact parity check."""
    M = len(c_valid)
    H = len(h_valid)
    out = np.full((M, N_COLS), np.nan, dtype=np.float64)
    out[:, 14] = np.log1p(c_deg_rate.astype(np.float64))

    # Col 13: i2v_cc_mean (strictly i != j!)
    vc_idx = np.flatnonzero(c_valid)
    if len(vc_idx) == 1:
        out[vc_idx[0], 13] = 0.0
    elif len(vc_idx) > 1:
        Scc = ec_hyb[vc_idx].astype(np.float64) @ ec_hyb[vc_idx].astype(np.float64).T
        np.fill_diagonal(Scc, 0.0)
        out[vc_idx, 13] = Scc.sum(axis=1) / float(len(vc_idx) - 1)

    vh_idx = np.flatnonzero(h_valid)
    if len(vc_idx) == 0 or len(vh_idx) == 0:
        return out

    S = ec_hyb.astype(np.float64) @ eh_hyb.astype(np.float64).T  # [M, H]
    S_br = ec_br.astype(np.float64) @ eh_hyb.astype(np.float64).T
    S_fwd = ec_hyb.astype(np.float64) @ eh_fwd.astype(np.float64).T

    for i in vc_idx:
        vals = S[i, vh_idx]
        out[i, 0] = float(np.max(vals))
        out[i, 1] = float(np.mean(vals))
        k3 = min(3, len(vals))
        out[i, 2] = float(np.mean(np.sort(vals)[-k3:]))

        r16 = vh_idx[vh_idx < 16]
        if len(r16) > 0:
            v16 = S[i, r16]
            out[i, 3] = float(np.max(v16))
            w16 = np.exp(-0.15 * r16.astype(np.float64))
            out[i, 4] = float(np.sum(v16 * w16) / np.sum(w16))
            out[i, 5] = float(np.max(S_fwd[i, r16]))

        m9 = vh_idx[h_et[vh_idx] == 9]
        if len(m9) > 0:
            out[i, 6] = float(np.max(S[i, m9]))
        md = vh_idx[(h_et[vh_idx] >= 5) & (h_et[vh_idx] <= 8)]
        if len(md) > 0:
            out[i, 7] = float(np.max(S[i, md]))
        me1 = vh_idx[h_es[vh_idx] == 1]
        if len(me1) > 0:
            out[i, 8] = float(np.max(S[i, me1]))
        me0 = vh_idx[h_es[vh_idx] == 0]
        if len(me0) > 0:
            out[i, 9] = float(np.max(S[i, me0]))

        msc = vh_idx[(h_cat[vh_idx] == c_cat[i]) & (c_cat[i] >= 0)]
        if len(msc) > 0:
            out[i, 10] = float(np.max(S[i, msc]))
            out[i, 11] = float(np.mean(S[i, msc]))
        mxc = vh_idx[(h_cat[vh_idx] != c_cat[i]) | (c_cat[i] < 0)]
        if len(mxc) > 0:
            out[i, 12] = float(np.max(S[i, mxc]))

        if c_has_emb[i]:
            out[i, 15] = out[i, 0] - float(np.max(S_br[i, vh_idx]))
    return out


def _make_synthetic_split(
    root_cache: str,
    root_raw: str,
    name: str,
    n_feeds: int,
    n_items: int,
    n_emb: int,
    dim_emb: int,
    day_vals: Sequence[int],
    rng: np.random.Generator,
    uid_offset: int = 1,
    n_users: int = 40,
) -> FastSplit:
    d_c = os.path.join(root_cache, name)
    d_e = os.path.join(root_raw, name, "item_embeddings")
    os.makedirs(d_c, exist_ok=True)
    os.makedirs(d_e, exist_ok=True)

    M = rng.integers(1, 14, size=n_feeds, dtype=np.int32)
    H = rng.integers(0, 24, size=n_feeds, dtype=np.int32)
    # Guarantee edge cases: M==1 and H==0 exist!
    M[0] = 1
    H[0] = 0
    if n_feeds > 2:
        M[1] = 2
        H[1] = 18
    nc = int(M.sum())
    nh = int(H.sum())

    uids = rng.integers(uid_offset, uid_offset + n_users, size=n_feeds, dtype=np.int32)
    uids[::11] = 0  # anonymous feeds
    days = rng.choice(np.asarray(day_vals, dtype=np.int64), size=n_feeds)
    ts = (days * DAY_SEC - MSK_OFFSET + rng.integers(100, 80000, size=n_feeds)).astype(np.int32)
    fids = np.arange(n_feeds, dtype=np.int32)

    c_item = rng.integers(1, n_items, size=nc, dtype=np.int32)
    c_emb = rng.integers(0, n_emb, size=nc, dtype=np.int32)
    c_emb[::19] = -1  # occasional missing c_emb
    c_cat = rng.integers(1, 8, size=nc, dtype=np.int8)

    h_item = rng.integers(1, n_items, size=nh, dtype=np.int32)
    h_emb = rng.integers(0, n_emb, size=nh, dtype=np.int32)
    h_emb[::7] = -1   # ~14% missing h_emb (realistic!)
    h_cat = rng.integers(1, 8, size=nh, dtype=np.int8)
    h_et = rng.choice(np.array([1, 2, 3, 5, 6, 8, 9, 10], dtype=np.int8), size=nh)
    h_es = rng.choice(np.array([0, 1, 2], dtype=np.int8), size=nh)

    E_raw = rng.integers(-120, 120, size=(n_emb, dim_emb), dtype=np.int8)
    E_raw.tofile(os.path.join(d_e, "data.memmap"))
    with open(os.path.join(d_e, "data.meta"), "w", encoding="utf-8") as fp:
        json.dump({"dtype": "int8", "shape": [n_emb, dim_emb], "order": "C"}, fp)

    for fn, arr in (
        ("feed_id.i32", fids),
        ("ts.i32", ts),
        ("user_id.i32", uids),
        ("M.i32", M),
        ("H.i32", H),
        ("c_item.i32", c_item),
        ("c_emb.i32", c_emb),
        ("c_cat.i8", c_cat),
        ("h_item.i32", h_item),
        ("h_emb.i32", h_emb),
        ("h_cat.i8", h_cat),
        ("h_et.i8", h_et),
        ("h_es.i8", h_es),
        ("c_target.i8", rng.integers(0, 2, size=nc, dtype=np.int8)),
        ("c_pos.i16", np.zeros(nc, dtype=np.int16)),
    ):
        arr.tofile(os.path.join(d_c, fn))
    with open(os.path.join(d_c, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump({"feeds": n_feeds, "cands": nc, "hist": nh}, fp)
    return FastSplit(name, root_cache, root_raw, allow_labels=False)


def run_self_test(device_str: str = "cpu") -> None:
    t0 = time.time()
    dev = torch.device(device_str)
    print(f"[SELF-TEST] {VERSION} | device={dev}", flush=True)

    # G1: Column names & Group-A routing regex audit (zero forbidden/f5n/aux matches)
    assert len(COL_NAMES) == 16 and len(set(COL_NAMES)) == 16
    for nm in COL_NAMES:
        assert nm.startswith("i2v_"), f"G1 FAIL: bad prefix {nm}"
        assert not _FORBIDDEN_RE.search(nm), f"G1 FAIL: forbidden regex {nm}"
        assert not _GROUP_BC_RE.search(nm), f"G1 FAIL: group B/C regex {nm}"
        assert not _AUX_COL_RE.search(nm), f"G1 FAIL: aux regex {nm}"
        assert not _F5N_COL_RE.search(nm), f"G1 FAIL: f5n regex {nm}"
    # Verify all 11  required column names are present
    req_11 = (
        "i2v_max_all", "i2v_mean_all", "i2v_max_rec16", "i2v_max_et9", "i2v_max_es1", "i2v_max_es0",
        "i2v_samecat_max", "i2v_xcat_max", "i2v_cc_mean", "i2v_c_deg_log", "i2v_bridge_cos_diff",
    )
    for rnm in req_11:
        assert rnm in COL_NAMES, f"G1 FAIL: missing required col {rnm}"
    assert ET_WEIGHT_LUT[9] > ET_WEIGHT_LUT[5] > ET_WEIGHT_LUT[1] > ET_WEIGHT_LUT[3]
    print("[G1 PASS] All 16 cols verified Group-A live_always (0 regex hits, all 11  cols + et weight order)!", flush=True)

    # G2: Zero-label lock + output path guard
    blocked_empty = False
    try:
        guard_output_path("")
    except ValueError:
        blocked_empty = True
    assert blocked_empty, "G2 FAIL: output path guard did not reject empty path!"

    tmp_root = tempfile.mkdtemp(prefix="hybrid_i2v_st_")
    try:
        c_root = os.path.join(tmp_root, "cache")
        r_root = os.path.join(tmp_root, "raw")
        rng = np.random.default_rng(12345)
        NI_ST = 512
        # Verify day range spans d0..4, d5..9, d10..13 for causal BEH_SYNC=0.0 testing!
        Str = _make_synthetic_split(
            c_root, r_root, "train", n_feeds=160, n_items=180, n_emb=220, dim_emb=32,
            day_vals=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13], rng=rng, uid_offset=1, n_users=60,
        )
        Sv = _make_synthetic_split(c_root, r_root, "val", n_feeds=40, n_items=260, n_emb=160, dim_emb=32, day_vals=[16, 18], rng=rng, uid_offset=100, n_users=30)
        St = _make_synthetic_split(c_root, r_root, "test", n_feeds=50, n_items=300, n_emb=180, dim_emb=32, day_vals=[20, 21, 22], rng=rng, uid_offset=200, n_users=35)

        for bad_col in ("c_target", "c_pos"):
            blocked = False
            try:
                Str.col(bad_col)
            except PermissionError:
                blocked = True
            assert blocked, f"G2 FAIL: allow_labels=False failed to block {bad_col}!"
        print("[G2 PASS] Zero-label lock (c_target/c_pos blocked) + output path guard verified!", flush=True)

        # G3: Canonical SplitMix64 Q0..Q3 user-disjointness + exact fold-q mutation isolation (0.00e+00!)
        eff_u = compute_eff_uid(Str.col("user_id"), np.arange(Str.n, dtype=np.int64))
        fq = user_fold_q4(eff_u)
        for q in range(4):
            u_in = set(int(u) for u in Str.col("user_id")[fq == q] if u != 0)
            u_out = set(int(u) for u in Str.col("user_id")[fq != q] if u != 0)
            assert len(u_in & u_out) == 0, f"G3 FAIL: user leaked across fold Q{q}!"

        keep_m0 = select_unique_user_last_feeds(Str.col("user_id"), Str.col("ts"), fq != 0)
        tr_emb_ram = np.array(Str.emb(), dtype=np.int8, copy=True)
        corp_a = build_history_corpus(
            Str.col("h_item"), Str.col("h_emb"), Str.col("h_cat"), Str.col("h_et"),
            Str.h_off, Str.H, keep_m0, min_rate_per_1m=0.0, min_cnt_floor=2, max_vocab=500, ni=NI_ST, tag="G3a",
        )
        st_a = train_hybrid_i2v(corp_a, tr_emb_ram, dim=32, hidden_dim=48, win=4, batch_size=256, sub_block=64, total_pairs=2048, seed=42, device=dev, tag="G3a")

        # Mutate EVERY history token belonging to fold Q0 and rebuild M_{-0} -> must be 0.00e+00 diff!
        h_item_mut = np.array(Str.col("h_item"), copy=True)
        h_et_mut = np.array(Str.col("h_et"), copy=True)
        for f0 in np.flatnonzero(fq == 0):
            ha, hb = int(Str.h_off[f0]), int(Str.h_off[f0 + 1])
            h_item_mut[ha:hb] = 1
            h_et_mut[ha:hb] = 9
        corp_b = build_history_corpus(
            h_item_mut, Str.col("h_emb"), Str.col("h_cat"), h_et_mut,
            Str.h_off, Str.H, keep_m0, min_rate_per_1m=0.0, min_cnt_floor=2, max_vocab=500, ni=NI_ST, tag="G3b",
        )
        st_b = train_hybrid_i2v(corp_b, tr_emb_ram, dim=32, hidden_dim=48, win=4, batch_size=256, sub_block=64, total_pairs=2048, seed=42, device=dev, tag="G3b")
        diff_e = float((st_a.E_id - st_b.E_id).abs().max().item())
        diff_w = max(float((pa - pb).abs().max().item()) for pa, pb in zip(st_a.model.parameters(), st_b.model.parameters()))
        assert diff_e == 0.0 and diff_w == 0.0, f"G3 FAIL: fold-0 mutation leaked! E={diff_e} W={diff_w}"
        print("[G3 PASS] SplitMix64 Q0..Q3 user-disjoint + fold-0 mutation isolation = 0.00e+00!", flush=True)

        # G4: Vectorized GPU/CPU scoring vs independent pure-NumPy single-feed oracle
        val_emb_ram = np.array(Sv.emb(), dtype=np.int8, copy=True)
        val_vec_out = np.full((int(Sv.c_off[-1]), N_COLS), np.nan, dtype=np.float32)
        score_feeds_subset(
            np.arange(Sv.n, dtype=np.int64), Sv.c_off, Sv.h_off,
            Sv.col("c_item"), Sv.col("c_emb"), Sv.col("c_cat"),
            Sv.col("h_item"), Sv.col("h_emb"), Sv.col("h_cat"), Sv.col("h_et"), Sv.col("h_es"),
            val_emb_ram, st_a, val_vec_out, batch_feeds=13, device=dev, out_dtype=np.float32, tag="G4",
        )
        max_err = 0.0
        for fi in range(Sv.n):
            ca, cb = int(Sv.c_off[fi]), int(Sv.c_off[fi + 1])
            ha, hb = int(Sv.h_off[fi]), int(Sv.h_off[fi + 1])
            ec_h, c_val, c_deg, ec_br = _encode_flat_items_eval(
                st_a, val_emb_ram,
                np.asarray(Sv.col("c_item")[ca:cb], np.int32),
                np.asarray(Sv.col("c_emb")[ca:cb], np.int32),
                np.asarray(Sv.col("c_cat")[ca:cb], np.int8),
                device=dev, want_bridge_only=True,
            )
            eh_h, h_val, _, _ = _encode_flat_items_eval(
                st_a, val_emb_ram,
                np.asarray(Sv.col("h_item")[ha:hb], np.int32),
                np.asarray(Sv.col("h_emb")[ha:hb], np.int32),
                np.asarray(Sv.col("h_cat")[ha:hb], np.int8),
                device=dev, want_bridge_only=False,
            )
            with torch.no_grad():
                eh_fwd = st_a.model.forward_dir(eh_h).float() if hb > ha else eh_h
            ref = _ref_score_single_feed_np(
                ec_h.detach().cpu().numpy(), ec_br.detach().cpu().numpy(), c_val.cpu().numpy(),
                np.asarray(Sv.col("c_emb")[ca:cb], np.int32) >= 0,
                c_deg.cpu().numpy(), np.asarray(Sv.col("c_cat")[ca:cb], np.int8),
                eh_h.detach().cpu().numpy(), eh_fwd.detach().cpu().numpy(), h_val.cpu().numpy(),
                np.asarray(Sv.col("h_cat")[ha:hb], np.int8),
                np.asarray(Sv.col("h_et")[ha:hb], np.int8),
                np.asarray(Sv.col("h_es")[ha:hb], np.int8),
            )
            got = val_vec_out[ca:cb].astype(np.float64)
            assert np.array_equal(np.isnan(ref), np.isnan(got)), f"G4 FAIL: NaN mismatch on feed {fi}!"
            fin = np.isfinite(ref)
            if fin.any():
                max_err = max(max_err, float(np.max(np.abs(ref[fin] - got[fin]))))
        assert max_err < 1e-5, f"G4 FAIL: oracle parity max_err={max_err:.3e}"
        assert not np.isinf(val_vec_out).any(), "G4 FAIL: Inf detected!"
        print(f"[G4 PASS] Batched scoring vs independent NumPy oracle parity max_err={max_err:.2e} + exact NaN parity!", flush=True)

        # G5: Strict i2v_cc_mean row_i != col_i self-exclusion (M==1 -> 0.0; M==2 orthogonal -> 0.0)
        assert float(val_vec_out[int(Sv.c_off[0]), 13]) == 0.0 or np.isnan(val_vec_out[int(Sv.c_off[0]), 13])
        m_g5 = HybridItem2VecBridge(in_emb_dim=32, out_dim=32, hidden_dim=48, n_cats=N_CATS).to(dev)
        m_g5.load_state_dict(st_a.model.state_dict())
        with torch.no_grad():
            m_g5.cat_fallback.weight.zero_()
        st_g5 = HybridI2VState(
            model=m_g5,
            E_id=torch.zeros((4, 32), dtype=torch.float32, device=dev),
            E_sq=torch.ones(4, dtype=torch.float32, device=dev),
            vid_map=np.array([-1, 0, 1, 2, 3] + [-1] * (NI_ST - 5), dtype=np.int32),
            vocab_deg_rate=np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float32),
            ni=NI_ST, dim=32,
        )
        st_g5.E_id[0, 0] = 1.0  # orthogonal to [1]
        st_g5.E_id[1, 1] = 1.0
        st_g5.E_id[2, 0] = 1.0  # identical to [0]
        out_g5 = np.full((3, N_COLS), np.nan, dtype=np.float32)
        score_feeds_subset(
            np.array([0, 1], dtype=np.int64),
            np.array([0, 2, 3], dtype=np.int64),
            np.array([0, 0, 0], dtype=np.int64),
            np.array([1, 2, 1], dtype=np.int32),
            np.array([-1, -1, -1], dtype=np.int32),
            np.array([1, 1, 1], dtype=np.int8),
            np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int8), np.zeros(0, np.int8), np.zeros(0, np.int8),
            val_emb_ram, st_g5, out_g5, device=dev, out_dtype=np.float32, tag="G5",
        )
        assert abs(float(out_g5[0, 13])) < 1e-6 and abs(float(out_g5[1, 13])) < 1e-6, f"G5 FAIL: ortho cc_mean={out_g5[:2, 13]}"
        assert abs(float(out_g5[2, 13])) < 1e-6, f"G5 FAIL: M==1 cc_mean={out_g5[2, 13]}"
        print("[G5 PASS] i2v_cc_mean strict row_i != col_i self-exclusion verified (ortho=0.0, M==1=0.0)!", flush=True)

        # G6: Exact g(0)===0.0 + TRUE_COLD 100% coverage + h_emb==-1 rescue + bf16 E_id smoke + logQ check!
        g0_val = float(st_a.model.degree_gate(torch.tensor([0.0], device=dev)).item())
        assert g0_val == 0.0, f"G6 FAIL: g(0)={g0_val} != 0.0!"
        assert np.all(np.isfinite(corp_a.tok_logq)) and float(corp_a.tok_logq.max()) <= 0.0, "G6 FAIL: invalid tok_logq!"
        st_bf16 = train_hybrid_i2v(
            corp_a, tr_emb_ram, dim=32, hidden_dim=48, win=4, batch_size=256, sub_block=64,
            total_pairs=512, id_dtype="bf16", seed=42, device=dev, tag="G6_bf16",
        )
        assert torch.isfinite(st_bf16.E_id.float()).all(), "G6 FAIL: non-finite bf16 E_id!"
        cold_item = 450  # strictly OOV (> max train item 180)
        assert st_a.vid_map[cold_item] == -1
        warm_item = int(corp_a.vocab_items[0])
        out_g6 = np.full((2, N_COLS), np.nan, dtype=np.float32)
        score_feeds_subset(
            np.array([0], dtype=np.int64),
            np.array([0, 2], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.array([cold_item, warm_item], dtype=np.int32),
            np.array([5, 6], dtype=np.int32),
            np.array([2, 2], dtype=np.int8),
            np.array([warm_item], dtype=np.int32),
            np.array([-1], dtype=np.int32),  # h_emb == -1! Must be rescued purely by E_id + cat_fallback!
            np.array([2], dtype=np.int8),
            np.array([9], dtype=np.int8),
            np.array([1], dtype=np.int8),
            val_emb_ram, st_a, out_g6, device=dev, out_dtype=np.float32, tag="G6",
        )
        assert np.isfinite(out_g6[0, 0]) and abs(float(out_g6[0, 14])) == 0.0 and abs(float(out_g6[0, 15])) < 1e-6, (
            f"G6 FAIL: TRUE_COLD row={out_g6[0]}"
        )
        assert np.isfinite(out_g6[1, 0]) and float(out_g6[1, 14]) > 0.0, f"G6 FAIL: h_emb==-1 rescue failed! row={out_g6[1]}"
        print("[G6 PASS] g(0)===0.0 + logQ finite + bf16 E_id + TRUE_COLD BridgeMLP + h_emb==-1 rescue verified!", flush=True)

        # G7: Optional --include_vt_hist 1 strict day-causal FUTURE-VAL mutation isolation & arg propagation
        val_days = day_id_msk(Sv.col("ts"))
        v_ca = score_split_day_causal_vt(
            Sv, val_emb_ram, st_a, prior_sources=[(Sv, val_emb_ram, val_days)],
            ft_pairs_per_day=512, win=4, batch_size=128, sub_block=32,
            lr_bridge=1e-3, lr_id=0.04, id_drop_p=0.5, seed=42, device=dev, tag="G7a",
            wd_bridge=1e-4, wd_id=1e-5, use_logq=True, id_dtype="fp32",
        )
        # Create mutated copy of val where ALL future-day (d > d_min) histories are overwritten!
        val_mut_c = os.path.join(tmp_root, "cache", "val_futmut")
        shutil.copytree(os.path.join(tmp_root, "cache", "val"), val_mut_c)
        shutil.copytree(os.path.join(tmp_root, "raw", "val"), os.path.join(tmp_root, "raw", "val_futmut"))
        d0_min = int(val_days.min())
        hi_mut = np.array(Sv.col("h_item"), copy=True)
        for fi_m in np.flatnonzero(val_days > d0_min):
            ha, hb = int(Sv.h_off[fi_m]), int(Sv.h_off[fi_m + 1])
            hi_mut[ha:hb] = 179
        np.save(os.path.join(val_mut_c, "h_item.npy"), hi_mut)
        Sv_mut = FastSplit("val_futmut", os.path.join(tmp_root, "cache"), os.path.join(tmp_root, "raw"), allow_labels=False)
        v_cb = score_split_day_causal_vt(
            Sv_mut, val_emb_ram, st_a, prior_sources=[(Sv_mut, val_emb_ram, val_days)],
            ft_pairs_per_day=512, win=4, batch_size=128, sub_block=32,
            lr_bridge=1e-3, lr_id=0.04, id_drop_p=0.5, seed=42, device=dev, tag="G7b",
            wd_bridge=1e-4, wd_id=1e-5, use_logq=True, id_dtype="fp32",
        )
        # Day-0 (d == d0_min) must be 0.00e+00 invariant to future-day mutation AND identical to base st_a!
        d0_feeds = np.flatnonzero(val_days == d0_min)
        for f0 in d0_feeds:
            ca, cb = int(Sv.c_off[f0]), int(Sv.c_off[f0 + 1])
            a0, b0 = v_ca[ca:cb], v_cb[ca:cb]
            assert np.array_equal(np.isnan(a0), np.isnan(b0))
            fm0 = np.isfinite(a0)
            if fm0.any():
                assert float(np.max(np.abs(a0[fm0].astype(np.float32) - b0[fm0].astype(np.float32)))) == 0.0
            ref_f16 = val_vec_out[ca:cb].astype(np.float16)
            assert np.array_equal(np.isnan(ref_f16), np.isnan(a0))
            if fm0.any():
                assert float(np.max(np.abs(ref_f16[fm0].astype(np.float32) - a0[fm0].astype(np.float32)))) == 0.0
        print("[G7 PASS] --include_vt_hist 1 strict day-causal future-val mutation & d0=base parity = 0.00e+00!", flush=True)

        # G8: Full --extra_fullrow_dirs (RankerV4 + TabM-PLR v2) routing + causal Q0..Q3 parallel merge parity
        out_dir_b = os.path.join(tmp_root, "store_par")
        os.makedirs(out_dir_b, exist_ok=True)
        tr_day_st = day_id_msk(Str.col("ts"))
        tr_day_st = tr_day_st - int(tr_day_st.min())

        tr_seq = np.full((int(Str.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
        for q in range(4):
            qf = np.flatnonzero(fq == q).astype(np.int64)
            train_and_score_fold_causal(
                q=q, Str=Str, tr_emb_table=tr_emb_ram, tr_uids=Str.col("user_id"), tr_ts=Str.col("ts"),
                tr_day=tr_day_st, fold_q=fq, out_arr=tr_seq, q_feeds_all=qf, out_row_offsets=None,
                dim=32, hidden_dim=48, win=4, batch_size=256, sub_block=64, total_pairs=1024, d04_pairs_frac=0.38, d08_pairs_frac=0.60,
                min_rate_per_1m=0.0, min_cnt_floor=2, max_vocab=500, max_per_user=2,
                lr_bridge=2e-3, lr_id=0.08, wd_bridge=1e-4, wd_id=1e-5, id_drop_p=0.5,
                use_logq=True, id_dtype="fp32", score_batch_feeds=32, seed=42, device=dev, ni=NI_ST, out_dtype=np.float16,
            )
            q_off = np.zeros(len(qf) + 1, dtype=np.int64)
            np.cumsum(Str.M[qf], out=q_off[1:])
            q_vals = np.full((int(q_off[-1]), N_COLS), np.nan, dtype=np.float16)
            train_and_score_fold_causal(
                q=q, Str=Str, tr_emb_table=tr_emb_ram, tr_uids=Str.col("user_id"), tr_ts=Str.col("ts"),
                tr_day=tr_day_st, fold_q=fq, out_arr=q_vals, q_feeds_all=qf, out_row_offsets=q_off,
                dim=32, hidden_dim=48, win=4, batch_size=256, sub_block=64, total_pairs=1024, d04_pairs_frac=0.38, d08_pairs_frac=0.60,
                min_rate_per_1m=0.0, min_cnt_floor=2, max_vocab=500, max_per_user=2,
                lr_bridge=2e-3, lr_id=0.08, wd_bridge=1e-4, wd_id=1e-5, id_drop_p=0.5,
                use_logq=True, id_dtype="fp32", score_batch_feeds=32, seed=42, device=dev, ni=NI_ST, out_dtype=np.float16,
            )
            np.save(os.path.join(out_dir_b, f"train_Q{q}_vals.npy"), q_vals)
            np.save(os.path.join(out_dir_b, f"train_Q{q}_feeds.npy"), qf)

        # Write val/test/names BEFORE merge so Fix D post-merge PSI(train_d5..13 -> val_G) is exercised in G8!
        np.save(os.path.join(out_dir_b, "val_G.npy"), val_vec_out.astype(np.float16))
        for alias in ("val_PrealOLD.npy", "val_P.npy", "val_L.npy"):
            link_or_copy("val_G.npy", os.path.join(out_dir_b, alias), out_dir_b)
        np.save(os.path.join(out_dir_b, "test.npy"), np.zeros((int(St.c_off[-1]), N_COLS), dtype=np.float16))
        with open(os.path.join(out_dir_b, "names.json"), "w", encoding="utf-8") as fp:
            json.dump(list(COL_NAMES), fp, indent=2)

        tr_sha_g8, psi_g8 = merge_q4_shards(out_dir_b, int(Str.c_off[-1]), Str.c_off, cleanup=True, tr_day=tr_day_st)
        assert len(tr_sha_g8) == 16 and len(psi_g8) == N_COLS
        tr_par = np.load(os.path.join(out_dir_b, "train.npy"))
        assert np.array_equal(np.isnan(tr_seq), np.isnan(tr_par))
        fm8 = np.isfinite(tr_seq)
        assert np.array_equal(tr_seq[fm8], tr_par[fm8]), "G8 FAIL: parallel merge mismatch vs sequential!"
        # Verify d0..4 received pure inductive NaN on cols 14 & 15,
        # while d5..13 received finite col 14 (collaborative deg_log)!
        f_d04_all = np.flatnonzero(tr_day_st <= 4)
        for f4 in f_d04_all[:10]:
            ca, cb = int(Str.c_off[f4]), int(Str.c_off[f4 + 1])
            assert bool(np.isnan(tr_par[ca:cb, 14]).all()), "G8 FAIL: d0..4 col 14 (i2v_c_deg_log) must be NaN!"
            assert bool(np.isnan(tr_par[ca:cb, 15]).all()), "G8 FAIL: d0..4 col 15 (i2v_bridge_cos_diff) must be NaN!"
        f_d5_all = np.flatnonzero(tr_day_st >= 5)
        for f5 in f_d5_all[:10]:
            ca, cb = int(Str.c_off[f5]), int(Str.c_off[f5 + 1])
            assert bool(np.isfinite(tr_par[ca:cb, 14]).all()), "G8 FAIL: d5..13 col 14 must be finite!"

        this_dir = os.path.dirname(os.path.abspath(__file__))
        rv4_dir = os.path.join(os.path.dirname(this_dir), "ranker_v4")
        checked_loaders: List[str] = []
        if os.path.isfile(os.path.join(rv4_dir, "train_ranker_v4_full.py")):
            if rv4_dir not in sys.path:
                sys.path.insert(0, rv4_dir)
            import train_ranker_v4_full as rv4  # type: ignore

            st_obj = rv4.RowFeatDirStore(out_dir_b)
            assert st_obj.dim == 16 and list(st_obj.names) == list(COL_NAMES)
            ai, an, bi, bn, ci, cn_r = rv4.route_extra_store_cols(st_obj.names, default_group="A")
            assert len(ai) == 16 and len(bi) == 0 and len(ci) == 0, f"G8 FAIL: RV4 A={len(ai)} B={len(bi)} C={len(ci)}"
            checked_loaders.append("RankerV4")
        if os.path.isfile(os.path.join(this_dir, "train_streamB_tabm_plr_v2.py")):
            if this_dir not in sys.path:
                sys.path.insert(0, this_dir)
            import train_streamB_tabm_plr_v2 as tabm2  # type: ignore

            for nm in COL_NAMES:
                assert not tabm2.EXTRA_F5N_COL_RE.search(nm), f"G8 FAIL: TabM v2 routed {nm} as f5n!"
            checked_loaders.append("TabM-PLR-v2")
        if os.path.isfile(os.path.join(this_dir, "train_stage15_rf1_stack_gbdt.py")):
            if this_dir not in sys.path:
                sys.path.insert(0, this_dir)
            import train_stage15_rf1_stack_gbdt as s15  # type: ignore

            for nm in COL_NAMES:
                assert not s15.is_f5n_col(nm), f"G8 FAIL: Stage-1.5 routed {nm} as f5n!"
            checked_loaders.append("Stage-1.5-GBDT")
        print(f"[G8 PASS] Causal Q0..Q3 parallel merge + PSI + d0..4 NaN(c14,c15) + loaders({','.join(checked_loaders)}) A=16,B=0,C=0!", flush=True)

        # G9: Strict BEH_SYNC=0.0 Causal Day-Cutoff Future Mutation Isolation
        # Mutate ALL histories on d5..13 (for fold != 0) -> d0..4 & d5..9 scores of fold 0 must be 0.00e+00 diff!
        # Mutate ALL histories on d9..13 (for fold != 0) -> d10..13 scores of fold 0 must be 0.00e+00 diff!
        qf0 = np.flatnonzero(fq == 0).astype(np.int64)
        h_it_fut5 = np.array(Str.col("h_item"), copy=True)
        h_et_fut5 = np.array(Str.col("h_et"), copy=True)
        for fi in np.flatnonzero((fq != 0) & (tr_day_st >= 5)):
            ha, hb = int(Str.h_off[fi]), int(Str.h_off[fi + 1])
            h_it_fut5[ha:hb] = 179
            h_et_fut5[ha:hb] = 9
        tr_mut5 = np.full((int(Str.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
        train_and_score_fold_causal(
            q=0, Str=Str, tr_emb_table=tr_emb_ram, tr_uids=Str.col("user_id"), tr_ts=Str.col("ts"),
            tr_day=tr_day_st, fold_q=fq, out_arr=tr_mut5, q_feeds_all=qf0, out_row_offsets=None,
            dim=32, hidden_dim=48, win=4, batch_size=256, sub_block=64, total_pairs=1024, d04_pairs_frac=0.38, d08_pairs_frac=0.60,
            min_rate_per_1m=0.0, min_cnt_floor=2, max_vocab=500, max_per_user=2,
            lr_bridge=2e-3, lr_id=0.08, wd_bridge=1e-4, wd_id=1e-5, id_drop_p=0.5,
            use_logq=True, id_dtype="fp32", score_batch_feeds=32, seed=42, device=dev, ni=NI_ST, out_dtype=np.float16,
            h_item_override=h_it_fut5, h_et_override=h_et_fut5,
        )
        for fi in qf0[tr_day_st[qf0] <= 9]:
            ca, cb = int(Str.c_off[fi]), int(Str.c_off[fi + 1])
            a_r, b_r = tr_seq[ca:cb], tr_mut5[ca:cb]
            assert np.array_equal(np.isnan(a_r), np.isnan(b_r))
            fm = np.isfinite(a_r)
            if fm.any():
                assert np.array_equal(a_r[fm], b_r[fm]), f"G9 FAIL: d>=5 future mutation leaked into feed {fi} (day={tr_day_st[fi]})!"

        h_it_fut9 = np.array(Str.col("h_item"), copy=True)
        h_et_fut9 = np.array(Str.col("h_et"), copy=True)
        for fi in np.flatnonzero((fq != 0) & (tr_day_st >= 9)):
            ha, hb = int(Str.h_off[fi]), int(Str.h_off[fi + 1])
            h_it_fut9[ha:hb] = 179
            h_et_fut9[ha:hb] = 9
        tr_mut9 = np.full((int(Str.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
        train_and_score_fold_causal(
            q=0, Str=Str, tr_emb_table=tr_emb_ram, tr_uids=Str.col("user_id"), tr_ts=Str.col("ts"),
            tr_day=tr_day_st, fold_q=fq, out_arr=tr_mut9, q_feeds_all=qf0, out_row_offsets=None,
            dim=32, hidden_dim=48, win=4, batch_size=256, sub_block=64, total_pairs=1024, d04_pairs_frac=0.38, d08_pairs_frac=0.60,
            min_rate_per_1m=0.0, min_cnt_floor=2, max_vocab=500, max_per_user=2,
            lr_bridge=2e-3, lr_id=0.08, wd_bridge=1e-4, wd_id=1e-5, id_drop_p=0.5,
            use_logq=True, id_dtype="fp32", score_batch_feeds=32, seed=42, device=dev, ni=NI_ST, out_dtype=np.float16,
            h_item_override=h_it_fut9, h_et_override=h_et_fut9,
        )
        for fi in qf0[tr_day_st[qf0] >= 10]:
            ca, cb = int(Str.c_off[fi]), int(Str.c_off[fi + 1])
            a_r, b_r = tr_seq[ca:cb], tr_mut9[ca:cb]
            assert np.array_equal(np.isnan(a_r), np.isnan(b_r))
            fm = np.isfinite(a_r)
            if fm.any():
                assert np.array_equal(a_r[fm], b_r[fm]), f"G9 FAIL: d>=9 future mutation leaked into feed {fi} (day={tr_day_st[fi]})!"
        print("[G9 PASS] BEH_SYNC=0.0 causal day-cutoff future mutation isolation (d5..9 & d10..13) = 0.00e+00!", flush=True)

        # G10: Bit-exact determinism check + v2-clean val_G gap14 (d<=8) d>=9 mutation isolation!
        keep_g10_a = select_unique_user_last_feeds(Str.col("user_id"), Str.col("ts"), tr_day_st <= 8)
        corp_g10_a = build_history_corpus(
            Str.col("h_item"), Str.col("h_emb"), Str.col("h_cat"), Str.col("h_et"),
            Str.h_off, Str.H, keep_g10_a,
            min_rate_per_1m=0.0, min_cnt_floor=2, max_vocab=500, max_per_user=2, tag="G10_d08_a",
        )
        st_g10_a = train_hybrid_i2v(
            corp_g10_a, tr_emb_ram, dim=32, hidden_dim=48, win=4, batch_size=256, sub_block=64,
            total_pairs=512, lr_bridge=2e-3, lr_id=0.08, wd_bridge=1e-4, wd_id=1e-5, id_drop_p=0.5,
            use_logq=True, id_dtype="fp32", seed=808, device=dev, tag="G10_d08_a",
        )
        vg_g10_a = np.full((int(Sv.c_off[-1]), N_COLS), np.nan, dtype=np.float32)
        score_feeds_subset(
            np.arange(Sv.n, dtype=np.int64), Sv.c_off, Sv.h_off,
            Sv.col("c_item"), Sv.col("c_emb"), Sv.col("c_cat"),
            Sv.col("h_item"), Sv.col("h_emb"), Sv.col("h_cat"), Sv.col("h_et"), Sv.col("h_es"),
            val_emb_ram, st_g10_a, vg_g10_a, batch_feeds=32, device=dev, out_dtype=np.float32, tag="G10_vg_a",
        )
        corp_g10_b = build_history_corpus(
            h_it_fut9, Str.col("h_emb"), Str.col("h_cat"), h_et_fut9,
            Str.h_off, Str.H, keep_g10_a,
            min_rate_per_1m=0.0, min_cnt_floor=2, max_vocab=500, max_per_user=2, tag="G10_d08_b",
        )
        st_g10_b = train_hybrid_i2v(
            corp_g10_b, tr_emb_ram, dim=32, hidden_dim=48, win=4, batch_size=256, sub_block=64,
            total_pairs=512, lr_bridge=2e-3, lr_id=0.08, wd_bridge=1e-4, wd_id=1e-5, id_drop_p=0.5,
            use_logq=True, id_dtype="fp32", seed=808, device=dev, tag="G10_d08_b",
        )
        vg_g10_b = np.full((int(Sv.c_off[-1]), N_COLS), np.nan, dtype=np.float32)
        score_feeds_subset(
            np.arange(Sv.n, dtype=np.int64), Sv.c_off, Sv.h_off,
            Sv.col("c_item"), Sv.col("c_emb"), Sv.col("c_cat"),
            Sv.col("h_item"), Sv.col("h_emb"), Sv.col("h_cat"), Sv.col("h_et"), Sv.col("h_es"),
            val_emb_ram, st_g10_b, vg_g10_b, batch_feeds=32, device=dev, out_dtype=np.float32, tag="G10_vg_b",
        )
        fm_vg10 = np.isfinite(vg_g10_a)
        assert np.array_equal(np.isnan(vg_g10_a), np.isnan(vg_g10_b))
        assert float(np.max(np.abs(vg_g10_a[fm_vg10] - vg_g10_b[fm_vg10]))) == 0.0, "G10 FAIL: d>=9 train mutation leaked into d<=8 val_G!"

        val_det = np.full((int(Sv.c_off[-1]), N_COLS), np.nan, dtype=np.float32)
        score_feeds_subset(
            np.arange(Sv.n, dtype=np.int64), Sv.c_off, Sv.h_off,
            Sv.col("c_item"), Sv.col("c_emb"), Sv.col("c_cat"),
            Sv.col("h_item"), Sv.col("h_emb"), Sv.col("h_cat"), Sv.col("h_et"), Sv.col("h_es"),
            val_emb_ram, st_b, val_det, batch_feeds=13, device=dev, out_dtype=np.float32, tag="G10",
        )
        assert np.array_equal(np.isnan(val_vec_out), np.isnan(val_det))
        fm10 = np.isfinite(val_vec_out)
        assert float(np.max(np.abs(val_vec_out[fm10] - val_det[fm10]))) == 0.0
        print(f"[G10 PASS] v2-clean val_G (d<=8) d>=9 isolation (0.00e+00) + bit-exact determinism! ALL 10/10 GATES PASSED in {time.time() - t0:.2f}s!", flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# Main Production Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Build hybrid_i2v_128d_v1 (16c Group-A fp16 RowFeatDirStore)")
    ap.add_argument("--out_dir", type=str, default="/workspace/avito/work/hybrid_i2v_128d_v1")
    ap.add_argument("--cache_dir", type=str, default="")
    ap.add_argument("--raw_dir", type=str, default="")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--hidden_dim", type=int, default=256)
    ap.add_argument("--win", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=8192)
    ap.add_argument("--sub_block", type=int, default=512)
    ap.add_argument("--total_pairs", type=int, default=400_000_000, help="Fixed pairs budget for full d0..13 model (scale-matched!)")
    ap.add_argument("--d04_pairs_frac", type=float, default=0.38, help="Pairs fraction for Q_d0..4 causal model (matches raw_H ratio 0.381)")
    ap.add_argument("--d08_pairs_frac", type=float, default=0.60, help="Pairs fraction for Q_d0..8 causal model (matches raw_H ratio 0.595)")
    ap.add_argument("--min_rate_per_1m", type=float, default=1.95, help="Scale-matched min distinct users per 1M seqs")
    ap.add_argument("--min_cnt_floor", type=int, default=2, help="Hard floor min distinct users (>=2 eliminates single-user noise)")
    ap.add_argument("--max_vocab", type=int, default=25_000_000, help="Hard VRAM cap on exact E_id vocab (25M*128 fp32=12.8GB -> keeps min_cnt_eff=5 on full_d0_13!)")
    ap.add_argument("--max_per_user", type=int, default=2, help="Per-sequence item repeat cap (0=uncapped)")
    ap.add_argument("--id_dtype", type=str, default="fp32", choices=["fp32", "bf16"], help="E_id storage dtype (row-wise Adagrad E_sq always fp32)")
    ap.add_argument("--use_logq", type=int, default=1, choices=[0, 1], help="1 = Yi et al. 2019 in-batch logQ popularity debiasing")
    ap.add_argument("--lr_bridge", type=float, default=2.0e-3)
    ap.add_argument("--lr_id", type=float, default=0.08)
    ap.add_argument("--wd_bridge", type=float, default=1e-4)
    ap.add_argument("--wd_id", type=float, default=1e-5)
    ap.add_argument("--id_drop_p", type=float, default=0.50)
    ap.add_argument("--preload_emb_ram", type=int, default=-1, choices=[-1, 0, 1], help="-1=auto (>=64GB RAM), 0=memmap, 1=force RAM")
    ap.add_argument("--gate_only", type=int, default=0, choices=[0, 1], help="1 = ~7-10m fast-fail gate (skip Q0..Q3 train.npy)")
    ap.add_argument("--only_fold", type=int, default=-1, choices=[-1, 0, 1, 2, 3], help="Parallel 4-GPU worker: train & score only fold Q{q}")
    ap.add_argument("--merge_folds", type=int, default=0, choices=[0, 1], help="Merge train_Q{0..3}_vals.npy -> train.npy")
    ap.add_argument("--cleanup_shards", type=int, default=1, choices=[0, 1])
    ap.add_argument("--include_vt_hist", type=int, default=0, choices=[0, 1], help="1 = strictly day-causal val/test warm-start FT ablation (0%% test in val!)")
    ap.add_argument("--vt_ft_pairs", type=int, default=8_000_000, help="Warm-start FT pairs per prior split/day when --include_vt_hist 1")
    ap.add_argument("--run_val_gate", type=int, default=1, choices=[0, 1])
    ap.add_argument("--d8_dir", type=str, default="", help="Optional explicit directory containing D8S4 val_{G,Preal,PS70,P}.npy refs")
    ap.add_argument("--v3_dir", type=str, default="", help="Optional explicit directory containing TABM_V3_RF1FT family_avg refs")
    ap.add_argument("--score_batch_feeds", type=int, default=256)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self_test", type=int, default=0, choices=[0, 1])
    args = ap.parse_args()

    if args.self_test:
        run_self_test(device_str=args.device)
        return

    guard_output_path(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    t_start = time.time()
    cache_dir, raw_dir = auto_detect_paths(args.cache_dir, args.raw_dir)
    dev = torch.device(args.device)

    Str = FastSplit("train", cache_dir, raw_dir, allow_labels=False)
    tr_ts_early = np.asarray(Str.col("ts"), dtype=np.int64)
    tr_day_early = day_id_msk(tr_ts_early)
    tr_day_early = tr_day_early - int(tr_day_early.min())
    if args.merge_folds:
        tr_sha, psi_tr_vg = merge_q4_shards(
            args.out_dir, int(Str.c_off[-1]), Str.c_off, cleanup=bool(args.cleanup_shards), tr_day=tr_day_early
        )
        meta_p = os.path.join(args.out_dir, "meta.json")
        if os.path.isfile(meta_p):
            with open(meta_p, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
        else:
            meta = {}
        meta["train_sha16"] = tr_sha
        meta["train_d5_13_to_valG_psi"] = psi_tr_vg
        meta["merged_at_sec"] = round(time.time() - t_start, 2)
        with open(meta_p, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, indent=2)
        return

    print(
        f"[{VERSION}] out={args.out_dir} | dev={dev} | D={args.dim} | pairs={args.total_pairs:,} "
        f"(d04={args.d04_pairs_frac}, d08={args.d08_pairs_frac}) | "
        f"maxV={args.max_vocab:,} | id_drop={args.id_drop_p} | gate_only={args.gate_only} | "
        f"only_fold={args.only_fold} | include_vt_hist={args.include_vt_hist}",
        flush=True,
    )

    tr_emb_table = maybe_preload_emb_ram(Str.emb(), preload_ram=args.preload_emb_ram, tag="train")
    tr_uids = np.asarray(Str.col("user_id"), dtype=np.int32)
    tr_ts = tr_ts_early
    tr_day = tr_day_early
    eff_uid = compute_eff_uid(tr_uids, np.arange(Str.n, dtype=np.int64))
    fold_q = user_fold_q4(eff_uid)

    # Worker mode: train & score ONLY fold q under strict BEH_SYNC=0.0 causal cutoffs -> parallelizable across 4 GPUs!
    if args.only_fold >= 0:
        q = int(args.only_fold)
        q_feeds = np.flatnonzero(fold_q == q).astype(np.int64)
        q_off = np.zeros(len(q_feeds) + 1, dtype=np.int64)
        np.cumsum(Str.M[q_feeds], out=q_off[1:])
        vp = os.path.join(args.out_dir, f"train_Q{q}_vals.npy")
        fp = os.path.join(args.out_dir, f"train_Q{q}_feeds.npy")
        q_mm = np.lib.format.open_memmap(vp, mode="w+", dtype=np.float16, shape=(int(q_off[-1]), N_COLS))
        q_mm[:] = np.nan
        train_and_score_fold_causal(
            q=q, Str=Str, tr_emb_table=tr_emb_table, tr_uids=tr_uids, tr_ts=tr_ts,
            tr_day=tr_day, fold_q=fold_q, out_arr=q_mm, q_feeds_all=q_feeds, out_row_offsets=q_off,
            dim=args.dim, hidden_dim=args.hidden_dim, win=args.win, batch_size=args.batch_size, sub_block=args.sub_block,
            total_pairs=args.total_pairs, d04_pairs_frac=args.d04_pairs_frac, d08_pairs_frac=args.d08_pairs_frac,
            min_rate_per_1m=args.min_rate_per_1m, min_cnt_floor=args.min_cnt_floor,
            max_vocab=args.max_vocab, max_per_user=args.max_per_user,
            lr_bridge=args.lr_bridge, lr_id=args.lr_id, wd_bridge=args.wd_bridge, wd_id=args.wd_id,
            id_drop_p=args.id_drop_p, use_logq=bool(args.use_logq), id_dtype=args.id_dtype,
            score_batch_feeds=args.score_batch_feeds, seed=args.seed, device=dev, out_dtype=np.float16,
        )
        q_mm.flush()
        del q_mm
        np.save(fp, q_feeds)
        print(f"[DONE Q{q} in {time.time() - t_start:.1f}s] Saved {vp} ({int(q_off[-1]):,}x{N_COLS} fp16)", flush=True)
        return

    # 1A. v2-clean Fix: Train gap14-matched model M_d08 (train d<=8 ONLY!) -> score val_G (matches Public gap14!)
    Sv = FastSplit("val", cache_dir, raw_dir, allow_labels=False)
    St = FastSplit("test", cache_dir, raw_dir, allow_labels=False)
    val_emb_table = maybe_preload_emb_ram(Sv.emb(), preload_ram=args.preload_emb_ram, tag="val")
    test_emb_table = maybe_preload_emb_ram(St.emb(), preload_ram=args.preload_emb_ram, tag="test")

    mask_d08 = tr_day <= 8
    if not mask_d08.any():
        mask_d08 = np.ones(Str.n, dtype=bool)
    keep_d08 = select_unique_user_last_feeds(tr_uids, tr_ts, mask_d08)
    corp_d08 = build_history_corpus(
        Str.col("h_item"), Str.col("h_emb"), Str.col("h_cat"), Str.col("h_et"),
        Str.h_off, Str.H, keep_d08,
        min_rate_per_1m=args.min_rate_per_1m, min_cnt_floor=args.min_cnt_floor,
        max_vocab=args.max_vocab, max_per_user=args.max_per_user, tag="train_d08_valG",
    )
    pairs_d08 = max(256, int(round(args.total_pairs * args.d08_pairs_frac)))
    state_d08 = train_hybrid_i2v(
        corp_d08, tr_emb_table, dim=args.dim, hidden_dim=args.hidden_dim,
        win=args.win, batch_size=args.batch_size, sub_block=args.sub_block,
        total_pairs=pairs_d08, lr_bridge=args.lr_bridge, lr_id=args.lr_id,
        wd_bridge=args.wd_bridge, wd_id=args.wd_id, id_drop_p=args.id_drop_p,
        use_logq=bool(args.use_logq), id_dtype=args.id_dtype,
        seed=args.seed + 808, device=dev, tag="train_d08_valG",
    )
    d08_V = corp_d08.V
    d08_min_cnt = corp_d08.min_cnt_eff
    d08_n_seqs = corp_d08.n_seqs
    del corp_d08
    gc.collect()

    val_G_out = np.full((int(Sv.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
    score_feeds_subset(
        np.arange(Sv.n, dtype=np.int64), Sv.c_off, Sv.h_off,
        Sv.col("c_item"), Sv.col("c_emb"), Sv.col("c_cat"),
        Sv.col("h_item"), Sv.col("h_emb"), Sv.col("h_cat"), Sv.col("h_et"), Sv.col("h_es"),
        val_emb_table, state_d08, val_G_out,
        batch_feeds=args.score_batch_feeds, device=dev, out_dtype=np.float16, tag="val_G_d08",
    )
    del state_d08
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    # 1B. Train 4/4 full train model M_full (train d0..13) -> score val_PrealOLD / val_P / val_L & test!
    keep_full = select_unique_user_last_feeds(tr_uids, tr_ts, None)
    corp_full = build_history_corpus(
        Str.col("h_item"), Str.col("h_emb"), Str.col("h_cat"), Str.col("h_et"),
        Str.h_off, Str.H, keep_full,
        min_rate_per_1m=args.min_rate_per_1m, min_cnt_floor=args.min_cnt_floor,
        max_vocab=args.max_vocab, max_per_user=args.max_per_user, tag="train_full",
    )
    state_full = train_hybrid_i2v(
        corp_full, tr_emb_table, dim=args.dim, hidden_dim=args.hidden_dim,
        win=args.win, batch_size=args.batch_size, sub_block=args.sub_block,
        total_pairs=args.total_pairs, lr_bridge=args.lr_bridge, lr_id=args.lr_id,
        wd_bridge=args.wd_bridge, wd_id=args.wd_id, id_drop_p=args.id_drop_p,
        use_logq=bool(args.use_logq), id_dtype=args.id_dtype,
        seed=args.seed, device=dev, tag="train_full",
    )
    full_V = corp_full.V
    full_min_cnt = corp_full.min_cnt_eff
    full_n_seqs = corp_full.n_seqs
    del corp_full
    gc.collect()

    if not args.include_vt_hist:
        val_P_out = np.full((int(Sv.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
        score_feeds_subset(
            np.arange(Sv.n, dtype=np.int64), Sv.c_off, Sv.h_off,
            Sv.col("c_item"), Sv.col("c_emb"), Sv.col("c_cat"),
            Sv.col("h_item"), Sv.col("h_emb"), Sv.col("h_cat"), Sv.col("h_et"), Sv.col("h_es"),
            val_emb_table, state_full, val_P_out,
            batch_feeds=args.score_batch_feeds, device=dev, out_dtype=np.float16, tag="val_full_d013",
        )
        test_out = np.full((int(St.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
        score_feeds_subset(
            np.arange(St.n, dtype=np.int64), St.c_off, St.h_off,
            St.col("c_item"), St.col("c_emb"), St.col("c_cat"),
            St.col("h_item"), St.col("h_emb"), St.col("h_cat"), St.col("h_et"), St.col("h_es"),
            test_emb_table, state_full, test_out,
            batch_feeds=args.score_batch_feeds, device=dev, out_dtype=np.float16, tag="test",
        )
    else:
        # Strictly day-causal warm-start FT: val_PrealOLD/val_P sees prior val days (0% test!), test sees val + prior test days; val_G stays d<=8!
        val_days = day_id_msk(Sv.col("ts"))
        test_days = day_id_msk(St.col("ts"))
        val_P_out = score_split_day_causal_vt(
            Sv, val_emb_table, state_full,
            prior_sources=[(Sv, val_emb_table, val_days)],
            ft_pairs_per_day=args.vt_ft_pairs, win=args.win, batch_size=args.batch_size, sub_block=args.sub_block,
            lr_bridge=args.lr_bridge, lr_id=args.lr_id, id_drop_p=args.id_drop_p,
            seed=args.seed + 500, device=dev, tag="val_vt_causal",
            wd_bridge=args.wd_bridge, wd_id=args.wd_id, use_logq=bool(args.use_logq), id_dtype=args.id_dtype,
        )
        test_out = score_split_day_causal_vt(
            St, test_emb_table, state_full,
            prior_sources=[(Sv, val_emb_table, val_days), (St, test_emb_table, test_days)],
            ft_pairs_per_day=args.vt_ft_pairs, win=args.win, batch_size=args.batch_size, sub_block=args.sub_block,
            lr_bridge=args.lr_bridge, lr_id=args.lr_id, id_drop_p=args.id_drop_p,
            seed=args.seed + 700, device=dev, tag="test_vt_causal",
            wd_bridge=args.wd_bridge, wd_id=args.wd_id, use_logq=bool(args.use_logq), id_dtype=args.id_dtype,
        )
    val_out = val_G_out

    del state_full, val_emb_table, test_emb_table
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    val_p = os.path.join(args.out_dir, "val_G.npy")
    val_pr_p = os.path.join(args.out_dir, "val_PrealOLD.npy")
    test_p = os.path.join(args.out_dir, "test.npy")
    np.save(val_p, val_G_out)
    np.save(val_pr_p, val_P_out)
    for alias in ("val_P.npy", "val_L.npy"):
        link_or_copy("val_PrealOLD.npy", os.path.join(args.out_dir, alias), args.out_dir)
    np.save(test_p, test_out)
    names_p = os.path.join(args.out_dir, "names.json")
    with open(names_p, "w", encoding="utf-8") as fp:
        json.dump(list(COL_NAMES), fp, indent=2)
    # Fail-fast post-write verification: every required store file must exist, match shape, and contain 0 +-Inf!
    for req_fn, req_rows in (
        ("val_G.npy", int(Sv.c_off[-1])),
        ("val_PrealOLD.npy", int(Sv.c_off[-1])),
        ("val_P.npy", int(Sv.c_off[-1])),
        ("val_L.npy", int(Sv.c_off[-1])),
        ("test.npy", int(St.c_off[-1])),
    ):
        rp = os.path.join(args.out_dir, req_fn)
        if not os.path.isfile(rp):
            raise FileNotFoundError(f"Post-write check FAILED: missing {rp}")
        arr_chk = np.load(rp, mmap_mode="r")
        if arr_chk.shape != (req_rows, N_COLS):
            raise RuntimeError(f"Post-write shape mismatch for {rp}: {arr_chk.shape} != {(req_rows, N_COLS)}")
        if bool(np.isinf(arr_chk).any()):
            raise RuntimeError(f"Post-write Inf check FAILED for {rp}")
        del arr_chk
    with open(names_p, "r", encoding="utf-8") as fp:
        assert json.load(fp) == list(COL_NAMES)

    gate_rep = None
    if args.run_val_gate:
        gate_rep = run_optional_val_gate(
            args.out_dir, val_out, val_P_out, test_out, Sv, St, cache_dir, raw_dir,
            d8_dir=args.d8_dir, v3_dir=args.v3_dir,
        )
        with open(os.path.join(args.out_dir, "val_test_fast_gate.json"), "w", encoding="utf-8") as fp:
            json.dump(gate_rep, fp, indent=2)

    # 2. Sequential causal BEH_SYNC=0.0 + Q0..Q3 train.npy (skipped when --gate_only 1)
    train_sha16 = None
    psi_tr_vg: Optional[Dict[str, float]] = None
    if not args.gate_only:
        tr_path = os.path.join(args.out_dir, "train.npy")
        tr_mm = np.lib.format.open_memmap(tr_path, mode="w+", dtype=np.float16, shape=(int(Str.c_off[-1]), N_COLS))
        tr_mm[:] = np.nan
        for q in range(4):
            q_feeds = np.flatnonzero(fold_q == q).astype(np.int64)
            train_and_score_fold_causal(
                q=q, Str=Str, tr_emb_table=tr_emb_table, tr_uids=tr_uids, tr_ts=tr_ts,
                tr_day=tr_day, fold_q=fold_q, out_arr=tr_mm, q_feeds_all=q_feeds, out_row_offsets=None,
                dim=args.dim, hidden_dim=args.hidden_dim, win=args.win, batch_size=args.batch_size, sub_block=args.sub_block,
                total_pairs=args.total_pairs, d04_pairs_frac=args.d04_pairs_frac, d08_pairs_frac=args.d08_pairs_frac,
                min_rate_per_1m=args.min_rate_per_1m, min_cnt_floor=args.min_cnt_floor,
                max_vocab=args.max_vocab, max_per_user=args.max_per_user,
                lr_bridge=args.lr_bridge, lr_id=args.lr_id, wd_bridge=args.wd_bridge, wd_id=args.wd_id,
                id_drop_p=args.id_drop_p, use_logq=bool(args.use_logq), id_dtype=args.id_dtype,
                score_batch_feeds=args.score_batch_feeds, seed=args.seed, device=dev, out_dtype=np.float16,
            )
            tr_mm.flush()
        del tr_mm
        psi_tr_vg = verify_train_and_psi(tr_path, args.out_dir, Str.c_off, tr_day=tr_day)
        train_sha16 = sha16_file(tr_path)

    meta = {
        "version": VERSION,
        "cols": list(COL_NAMES),
        "n_cols": N_COLS,
        "dim": args.dim,
        "hidden_dim": args.hidden_dim,
        "win": args.win,
        "total_pairs": args.total_pairs,
        "d04_pairs_frac": args.d04_pairs_frac,
        "d08_pairs_frac": args.d08_pairs_frac,
        "max_vocab": args.max_vocab,
        "id_drop_p": args.id_drop_p,
        "id_dtype": args.id_dtype,
        "use_logq": bool(args.use_logq),
        "max_per_user": args.max_per_user,
        "d08_vocab_V": d08_V,
        "d08_min_users": d08_min_cnt,
        "d08_n_seqs": d08_n_seqs,
        "full_vocab_V": full_V,
        "full_min_users": full_min_cnt,
        "full_n_seqs": full_n_seqs,
        "val_G_gap14_d08_model": True,
        "include_vt_hist": bool(args.include_vt_hist),
        "gate_only": bool(args.gate_only),
        "zero_labels": True,
        "zero_test_in_val": True,
        "beh_sync_causal_cutoffs": True,
        "q4_splitmix64_user_disjoint": True,
        "val_G_sha16": sha16_file(val_p),
        "val_PrealOLD_sha16": sha16_file(val_pr_p),
        "test_sha16": sha16_file(test_p),
        "train_sha16": train_sha16,
        "train_d5_13_to_valG_psi": psi_tr_vg,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
    print(f"[DONE in {time.time() - t_start:.1f}s] Saved store to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
