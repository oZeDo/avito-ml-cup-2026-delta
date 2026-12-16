#!/usr/bin/env python3
r"""build_live_fresh_f13_v1.py — Full-Row (`246.7M × 15` fp16, `7.40 GB` NVMe) Modular Sidecar Builder
for Pillar B (`` + `` Reconciled Contract).

Directly pluggable into `--extra_fullrow_dirs` / `--extra_dirs` of:
  - `train_streamB_tabm_plr_v2.py` (TabM-PLR v4)
  - `train_stage15_rf1_stack_gbdt.py` (Stage-1.5 GBDT)
  - `train_ranker_v4_full.py` (RankerV4 v1.3 / v1.4)

Zero overlap with `extra_v4_unlocks`, ZERO `^aux_` prefix (` L139`), ZERO label leak,
ZERO same-user leak, ZERO past+future chimeras in Group A (``), ZERO dead `f13` cols (``),
and density-matched `100% rf==1` stratified `train` sensor grid (`~7,150 feeds/day`):

  Group A — Pure-Feed `0.000`-PSI Raw Group-A (`4` cols, `` / ``):
     0. lf_cat_frac_in_feed  cnt(c_cat in feed) / M (+5.00..+5.65s past D8+T3, +4.16s COLD!)
     1. lf_f5_is_ceil_61_62  I[f5 >= 0.9838] exact Winsorized ceiling spike (-2.31..-2.69s)
     2. lf_h_cos_old8_m_rec  mean_cos(c_emb, h[-8:]) - mean_cos(c_emb, h[:-8]) (NaN if H<=8; -3.80..-3.98s)
     3. lf_cc_cnt95_log      log1p(# OTHER feed cands j!=i with cos(c_i, c_j) > 0.95) (+3.47..+3.79s, +3.77s COLD!)

  Group A — Strictly Causal Past Cross-User (`7` cols, `t_other < t_feed` ONLY, BIT-EXACT val_G==val_PrealOLD==val_P):
     4. lf_cp_imp_k7         log1p(c_past_k7 / e_k7) — fresh ~1d (`K_1D=7,150`) candidate imp rate (-1.93..-2.27s, -3.30s COLD!)
     5. lf_cp_imp_k21        log1p(c_past_k21 / e_k21) — fresh ~3d (`K_3D=21,450`) candidate imp rate (-3.33s COLD!)
     6. lf_cp_imp_fresh_k21  I[0 prior hits before K_3D] * log1p(c_past_k21 / e_k21) — stationary cold over-exposure (-3.33s COLD!)
     7. lf_hp_conv_surp_k7   log1p(h_past_all_k7 / e_k7) - 0.5*log1p(c_past_k7 / e_k7) — ~1d conversion surprise (+2.15..+2.72s, +3.30s COLD!)
     8. lf_eb_ctr_k21        log((h_k21 + 2*mu_h)/(c_k21 + 2*mu_c)) - log(mu_h/mu_c) — exact Gamma-Poisson ~3d causal EB CTR (+2.24s, +3.31s COLD!)
     9. lf_hp_non1_k21       log1p(h_past_non1_k21 / e_k21) — ~3d non-feed (`h_es != 1`) history (+1.70..+2.16s)
    10. lf_c_recency_logh    -log1p(eff_active_hours_since_last_cand) in K_3D (gap-day immune; -2.30..-2.48s, -3.26s COLD!)

  Group C — Directed Future (`4` cols, `K_FUT=14,300` active feeds / `96h` gap-bridging cap, ALL `hxf_`-prefixed -> `f5n_local_idx`,
            `100% NaN` in `val_P`, `val`-ONLY in `val_PrealOLD`, `0% test` leak):
    11. hxf_cf_imp_k14       log1p(c_fut_k14 / e_fut) — future ~2d other-user candidate imp velocity (-3.11..-2.07s)
    12. hxf_cf_imp_fresh_k14 I[0 prior hits before K_3D] * log1p(c_fut_k14 / e_fut) — future cold over-exposure (-4.54..-4.17s)
    13. hxf_eb_fut_ctr_k14   log((h_fut + 2*mu_h)/(c_fut + 2*mu_c)) - log(mu_h/mu_c) — exact Gamma-Poisson future ~2d EB CTR (+4.85/+3.39/+3.45s)
    14. hxf_t8_k14           log1p(h_fut_pos8_any / e_fut) — ultra-fresh newest-8 future history hits (+2.11/+1.66/+2.79s)

Usage:
  CUDA_VISIBLE_DEVICES="" python build_live_fresh_f13_v1.py --self_test 1
  CUDA_VISIBLE_DEVICES="" python build_live_fresh_f13_v1.py --val_test_only 1 --eval_fable 1 \
    --out_dir ./work
  CUDA_VISIBLE_DEVICES="" python -u /workspace/avito/ops/cloud_v1_prep/build_live_fresh_f13_v1.py \
    --out_dir /workspace/avito/work/live_fresh_f13_v1 \
    --cache_dir /workspace/avito/cache --raw_dir /workspace/avito/competition/competition --threads 16
"""
import argparse
import gc
import hashlib
import json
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
from typing import Dict, List, Optional, Sequence, Tuple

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

VERSION = "live_fresh_f13_v1.4"

COL_NAMES: List[str] = [
    # Group A — Pure-feed 0.000-PSI raw signals (4 cols,  / )
    "lf_cat_frac_in_feed",
    "lf_f5_is_ceil_61_62",
    "lf_h_cos_old8_m_rec",
    "lf_cc_cnt95_log",
    # Group A — Strictly causal past cross-user signals (7 cols, t_other < t_feed ONLY!)
    "lf_cp_imp_k7",
    "lf_cp_imp_k21",
    "lf_cp_imp_fresh_k21",
    "lf_hp_conv_surp_k7",
    "lf_eb_ctr_k21",
    "lf_hp_non1_k21",
    "lf_c_recency_logh",
    # Group C — Directed future K_FUT=14,300 signals (4 cols, ALL `hxf_`-prefixed!)
    "hxf_cf_imp_k14",
    "hxf_cf_imp_fresh_k14",
    "hxf_eb_fut_ctr_k14",
    "hxf_t8_k14",
]
N_COLS = len(COL_NAMES)
GROUP_A_IDX = list(range(0, 11))
GROUP_C_IDX = list(range(11, 15))
GROUP_A_COLS = [COL_NAMES[i] for i in GROUP_A_IDX]
GROUP_C_COLS = [COL_NAMES[i] for i in GROUP_C_IDX]

TARGET_FEEDS_PER_DAY = 7150.0
K_1D = 7150
K_3D = 21450
K_OLD = 6 * K_1D           # 42,900 feeds (~6 active days): bounded lookback [p_end-K_OLD, p_end-K_3D) -> stationary P(fresh)!
K_FUT = 14300
MIN_FUT_FEEDS = 500
E_FUT_FLOOR = 0.75         # matches build_extra_v4_unlocks.py:691 (eliminates 28.6x edge amplification on val_PrealOLD / test_d3!)
DT_FUT_MAX_S = 96 * 3600   # 4d calendar cap (matches test span & bridges Sep 25 gap cleanly; active horizon capped at K_FUT=14,300 ~2d!)
F5_CEIL_THR = np.float32(0.9838)
CC_COS_THR = np.float32(0.95)
FP16_CLIP = np.float32(60000.0)
GRID_HASH_SALT = np.uint64(0x517CC1B727220A95)

FORBIDDEN_COL_RE = re.compile(
    r"(^|_)(nn_oof|oof_nn|teacher|d7_ens|d8_ens|d8s4|stacker|pred_nn|s_val_oof|s_tr_oof|"
    r"ranker_v3|hstu_oof|c_pos|dow|wday|weekday|weekend|day_of_week|is_sat|is_sun)(_|$)|^nn_|^pos$",
    re.IGNORECASE,
)
EXTRA_F5N_COL_RE = re.compile(r"^(f5n_|hxf\d*_|f5_15m_)", re.IGNORECASE)
ACCIDENTAL_AUX_RE = re.compile(r"^aux_", re.IGNORECASE)

_DT_MAP = {"i32": np.int32, "i8": np.int8, "i16": np.int16, "f32": np.float32}
_T0 = time.time()


def log(msg: str) -> None:
    print(f"[live_f13 {time.time() - _T0:6.1f}s] {msg}", flush=True)


def assert_safe_out_dir(out_dir: str) -> None:
    """Validate that output directory path is non-empty."""
    if not out_dir or not str(out_dir).strip():
        raise ValueError("Output directory must be non-empty.")


def sha16_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            b = fp.read(4 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def day_off_msk(ts: np.ndarray, t0_day: Optional[int] = None) -> np.ndarray:
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // 86400
    base = int(d.min()) if t0_day is None else int(t0_day)
    return (d - base).astype(np.int32)


class LocalSplit:
    """Zero-copy memmap split reader (exact parity with ./01_solution_code/feature_builders/01_raw_to_cache/common.py::Split)."""

    def __init__(self, cache_dir: str, raw_dir: str, name: str):
        self.name = name
        self.d = os.path.join(cache_dir, name)
        self.raw_d = os.path.join(raw_dir, name)
        with open(os.path.join(self.d, "meta.json"), "r", encoding="utf-8") as fp:
            self.meta = json.load(fp)
        self.n = int(self.meta["feeds"])
        self._c: Dict[str, np.memmap] = {}
        self.M = np.asarray(self.col("M"), dtype=np.int32)
        self.H = np.asarray(self.col("H"), dtype=np.int32)
        self.c_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.M, out=self.c_off[1:])
        self.h_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.H, out=self.h_off[1:])
        self._emb: Optional[np.memmap] = None

    def col(self, key: str) -> np.memmap:
        if key in self._c:
            return self._c[key]
        for fn in os.listdir(self.d):
            parts = fn.rsplit(".", 1)
            if parts[0] == key and len(parts) == 2 and parts[1] in _DT_MAP:
                a = np.memmap(os.path.join(self.d, fn), dtype=_DT_MAP[parts[1]], mode="r")
                if key == "user_emb":
                    a = a.reshape(-1, 128)
                elif key == "c_f":
                    a = a.reshape(-1, 5)
                self._c[key] = a
                return a
        raise KeyError(f"Column {key!r} not found in {self.d!r}")

    def emb(self) -> np.memmap:
        if self._emb is None:
            mp = os.path.join(self.raw_d, "item_embeddings", "data.meta")
            with open(mp, "r", encoding="utf-8") as fp:
                meta = json.load(fp)
            dp = os.path.join(self.raw_d, "item_embeddings", "data.memmap")
            self._emb = np.memmap(dp, dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
        return self._emb

    def feed_of_row(self) -> np.ndarray:
        return np.repeat(np.arange(self.n, dtype=np.int32), self.M)


def detect_train_rand_feeds(Str: LocalSplit, rand_feeds_path: Optional[str] = None) -> np.ndarray:
    candidates = []
    if rand_feeds_path:
        candidates.append(rand_feeds_path)
    candidates.extend([
        "./work_local/avito_work/train_rand_feeds.npy",
        "/workspace/avito/work/train_rand_feeds.npy",
        "/workspace/avito/avito_work/train_rand_feeds.npy",
        os.path.join(Str.d, "train_rand_feeds.npy"),
    ])
    for p in candidates:
        if p and os.path.isfile(p):
            arr = np.asarray(np.load(p), dtype=bool)
            if len(arr) != Str.n:
                raise ValueError(f"[v2-clean HARD LOCK] train_rand_feeds length mismatch in {p}: {len(arr)} != {Str.n}")
            log(f"Loaded train_rand_feeds from {p} (n_rf1={int(arr.sum()):,})")
            return arr

    raise FileNotFoundError(
        f"[v2-clean HARD LOCK] Mandatory train_rand_feeds.npy not found (searched {candidates}); "
        "refusing to guess rf==1 feeds from c_pos inversions!"
    )


def select_stratified_rgrid(
    ts: np.ndarray,
    feed_id: np.ndarray,
    rf1_mask: np.ndarray,
    target_per_day: float = TARGET_FEEDS_PER_DAY,
) -> np.ndarray:
    days = day_off_msk(ts)
    sel = np.zeros(len(ts), dtype=bool)
    x = np.asarray(feed_id, dtype=np.uint64) + GRID_HASH_SALT
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    u = (x >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))

    for d in np.unique(days):
        idx = np.flatnonzero((days == d) & rf1_mask)
        if len(idx) == 0:
            continue
        k = int(round(min(float(len(idx)), target_per_day)))
        if k >= len(idx):
            sel[idx] = True
        else:
            order = np.argsort(u[idx], kind="mergesort")
            sel[idx[order[:k]]] = True
    return np.flatnonzero(sel).astype(np.int64)


# ======================================================================================
# 2. COMPACT TIME-INDEXED SENSOR TABLES (NUMBA-COMPILED, ZERO-COPY & MEMORY-SAFE!)
# ======================================================================================
@njit(cache=False)
def _dedup_sensor_history_chunk(
    s_h_off: np.ndarray,
    s_h_item: np.ndarray,
    s_h_et: np.ndarray,
    s_h_es: np.ndarray,
    s_rank: np.ndarray,
    s_uid: np.ndarray,
    s_gid: np.ndarray,
):
    """Deduplicate each sensor feed's history by item_id, aggregating bitflags:
    bit0 = any (1), bit1 = es!=1 (non1), bit2 = deep (2<=et<=9), bit3 = pos<8 (t8).
    """
    ns = len(s_h_off) - 1
    tot = len(s_h_item)
    out_item = np.empty(tot, dtype=np.int32)
    out_rank = np.empty(tot, dtype=np.int32)
    out_uid = np.empty(tot, dtype=np.int32)
    out_gid = np.empty(tot, dtype=np.int32)
    out_fl = np.empty(tot, dtype=np.uint8)

    hmask = 1023
    ht_k = np.full(1024, -1, dtype=np.int32)
    ht_p = np.empty(1024, dtype=np.int64)
    used = np.empty(512, dtype=np.int32)

    p = 0
    for g in range(ns):
        a = s_h_off[g]; b = s_h_off[g + 1]
        rk = s_rank[g]; ug = s_uid[g]; gg = s_gid[g]
        nu = 0
        for i in range(a, b):
            it = s_h_item[i]
            if it <= 0:
                continue
            pos = i - a
            et = s_h_et[i]; es = s_h_es[i]
            fl = np.uint8(1)
            if es != 1:
                fl |= np.uint8(2)
            if 2 <= et <= 9:
                fl |= np.uint8(4)
            if pos < 8:
                fl |= np.uint8(8)
            slot = ((np.int64(it) * 2654435761) >> 12) & hmask
            while ht_k[slot] != -1 and ht_k[slot] != it:
                slot = (slot + 1) & hmask
            if ht_k[slot] == -1:
                ht_k[slot] = it
                ht_p[slot] = p
                used[nu] = slot
                nu += 1
                out_item[p] = it
                out_rank[p] = rk
                out_uid[p] = ug
                out_gid[p] = gg
                out_fl[p] = fl
                p += 1
            else:
                out_fl[ht_p[slot]] |= fl
        for u in range(nu):
            ht_k[used[u]] = -1

    return out_item[:p], out_rank[:p], out_uid[:p], out_gid[:p], out_fl[:p]


@njit(cache=False)
def _build_unique_ptr_i32(sorted_items: np.ndarray):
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


class SensorIndex:
    """Compact chronologically sorted posting lists for history (deduped per feed) & candidate impressions."""

    def __init__(
        self,
        s_ts: np.ndarray,
        s_uid: np.ndarray,
        s_gid: np.ndarray,
        s_h_off: np.ndarray,
        s_h_item: np.ndarray,
        s_h_et: np.ndarray,
        s_h_es: np.ndarray,
        s_c_off: np.ndarray,
        s_c_item: np.ndarray,
    ):
        ns = len(s_ts)
        ord_f = np.lexsort((s_gid, s_ts))
        self.s_ts = np.ascontiguousarray(s_ts[ord_f], dtype=np.int64)
        self.s_uid = np.ascontiguousarray(s_uid[ord_f], dtype=np.int32)
        self.s_gid = np.ascontiguousarray(s_gid[ord_f], dtype=np.int32)
        self.ns = ns

        inv_rank = np.empty(ns, dtype=np.int32)
        inv_rank[ord_f] = np.arange(ns, dtype=np.int32)

        hi, hrk, huid, hgid, hfl = _dedup_sensor_history_chunk(
            s_h_off.astype(np.int64), s_h_item.astype(np.int32),
            s_h_et.astype(np.int8), s_h_es.astype(np.int8),
            inv_rank, s_uid.astype(np.int32), s_gid.astype(np.int32),
        )
        hkey = (hi.astype(np.int64) << 24) | hrk.astype(np.int64)
        oh = np.argsort(hkey, kind="mergesort")
        del hkey
        hi_s = np.ascontiguousarray(hi[oh], dtype=np.int32)
        self.h_u, self.h_ptr = _build_unique_ptr_i32(hi_s)
        del hi, hi_s
        self.h_rank = np.ascontiguousarray(hrk[oh], dtype=np.int32)
        self.h_uid = np.ascontiguousarray(huid[oh], dtype=np.int32)
        self.h_gid = np.ascontiguousarray(hgid[oh], dtype=np.int32)
        self.h_fl = np.ascontiguousarray(hfl[oh], dtype=np.uint8)
        del hrk, huid, hgid, hfl, oh

        c_lens = np.diff(s_c_off)
        c_orig_f = np.repeat(np.arange(ns, dtype=np.int32), c_lens)
        ok_c = s_c_item > 0
        ci = s_c_item[ok_c].astype(np.int32)
        cf_idx = c_orig_f[ok_c]
        crk = inv_rank[cf_idx]
        cuid = s_uid[cf_idx].astype(np.int32)
        cgid = s_gid[cf_idx].astype(np.int32)
        del c_orig_f, cf_idx, ok_c

        ckey = (ci.astype(np.int64) << 24) | crk.astype(np.int64)
        oc = np.argsort(ckey, kind="mergesort")
        del ckey
        ci_s = np.ascontiguousarray(ci[oc], dtype=np.int32)
        self.c_u, self.c_ptr = _build_unique_ptr_i32(ci_s)
        del ci, ci_s
        self.c_rank = np.ascontiguousarray(crk[oc], dtype=np.int32)
        self.c_uid = np.ascontiguousarray(cuid[oc], dtype=np.int32)
        self.c_gid = np.ascontiguousarray(cgid[oc], dtype=np.int32)
        del crk, cuid, cgid, oc
        gc.collect()


def extract_split_sensor_raw(S: LocalSplit, fids: np.ndarray, gid_offset: int, chunk_feeds: int = 250_000) -> dict:
    """Sequentially stream selected sensor feeds from one split in contiguous chunks (10x faster on SSD, <350 MB RAM!)."""
    fids = np.sort(np.asarray(fids, dtype=np.int64))
    if len(fids) == 0:
        return {
            "ts": np.empty(0, dtype=np.int64), "uid": np.empty(0, dtype=np.int32), "gid": np.empty(0, dtype=np.int32),
            "h_lens": np.empty(0, dtype=np.int64), "h_item": np.empty(0, dtype=np.int32),
            "h_et": np.empty(0, dtype=np.int8), "h_es": np.empty(0, dtype=np.int8),
            "c_lens": np.empty(0, dtype=np.int64), "c_item": np.empty(0, dtype=np.int32),
        }
    ts = np.asarray(S.col("ts")[fids], dtype=np.int64)
    uid = np.asarray(S.col("user_id")[fids], dtype=np.int32)
    gid = (fids + gid_offset).astype(np.int32)
    h_lens = S.H[fids].astype(np.int64)
    c_lens = S.M[fids].astype(np.int64)
    nh = int(h_lens.sum()); nc = int(c_lens.sum())

    h_item = np.empty(nh, dtype=np.int32)
    h_et = np.empty(nh, dtype=np.int8)
    h_es = np.empty(nh, dtype=np.int8)
    c_item = np.empty(nc, dtype=np.int32)

    h_it_mm = S.col("h_item"); h_et_mm = S.col("h_et"); h_es_mm = S.col("h_es"); c_it_mm = S.col("c_item")
    hp = 0; cp = 0
    for f0 in range(0, S.n, chunk_feeds):
        f1 = min(S.n, f0 + chunk_feeds)
        lo = int(np.searchsorted(fids, f0))
        hi = int(np.searchsorted(fids, f1))
        if lo == hi:
            continue
        sub_f = fids[lo:hi]
        # Contiguous sequential read of chunk from memmap -> zero random-page SSD thrashing!
        hr0 = int(S.h_off[f0]); hr1 = int(S.h_off[f1])
        hl_sub = S.H[sub_f].astype(np.int64)
        nh_sub = int(hl_sub.sum())
        if nh_sub > 0:
            st = np.concatenate([[0], np.cumsum(hl_sub)[:-1]])
            pos = np.arange(nh_sub, dtype=np.int64) - np.repeat(st, hl_sub)
            loc_hr = np.repeat(S.h_off[sub_f] - hr0, hl_sub) + pos
            h_item[hp:hp + nh_sub] = np.asarray(h_it_mm[hr0:hr1], dtype=np.int32)[loc_hr]
            h_et[hp:hp + nh_sub] = np.asarray(h_et_mm[hr0:hr1], dtype=np.int8)[loc_hr]
            h_es[hp:hp + nh_sub] = np.asarray(h_es_mm[hr0:hr1], dtype=np.int8)[loc_hr]
            hp += nh_sub

        cr0 = int(S.c_off[f0]); cr1 = int(S.c_off[f1])
        cl_sub = S.M[sub_f].astype(np.int64)
        nc_sub = int(cl_sub.sum())
        if nc_sub > 0:
            st = np.concatenate([[0], np.cumsum(cl_sub)[:-1]])
            pos = np.arange(nc_sub, dtype=np.int64) - np.repeat(st, cl_sub)
            loc_cr = np.repeat(S.c_off[sub_f] - cr0, cl_sub) + pos
            c_item[cp:cp + nc_sub] = np.asarray(c_it_mm[cr0:cr1], dtype=np.int32)[loc_cr]
            cp += nc_sub

    return {
        "ts": ts, "uid": uid, "gid": gid,
        "h_lens": h_lens, "h_item": h_item, "h_et": h_et, "h_es": h_es,
        "c_lens": c_lens, "c_item": c_item,
    }


def build_sensor_index_from_raw_parts(parts: Sequence[dict]) -> SensorIndex:
    s_ts = np.concatenate([p["ts"] for p in parts])
    s_uid = np.concatenate([p["uid"] for p in parts])
    s_gid = np.concatenate([p["gid"] for p in parts])
    hl = np.concatenate([p["h_lens"] for p in parts])
    s_h_off = np.zeros(len(hl) + 1, dtype=np.int64); np.cumsum(hl, out=s_h_off[1:])
    cl = np.concatenate([p["c_lens"] for p in parts])
    s_c_off = np.zeros(len(cl) + 1, dtype=np.int64); np.cumsum(cl, out=s_c_off[1:])
    s_h_item = np.concatenate([p["h_item"] for p in parts])
    s_h_et = np.concatenate([p["h_et"] for p in parts])
    s_h_es = np.concatenate([p["h_es"] for p in parts])
    s_c_item = np.concatenate([p["c_item"] for p in parts])
    return SensorIndex(s_ts, s_uid, s_gid, s_h_off, s_h_item, s_h_et, s_h_es, s_c_off, s_c_item)


# ======================================================================================
# 3. PARALLEL NUMBA KERNELS (PURE-FEED + STRICTLY CAUSAL PAST + DIRECTED FUTURE)
# ======================================================================================
@njit(cache=False)
def _lb_i32(arr: np.ndarray, val: int) -> int:
    lo = 0; hi = len(arr)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=False)
def _lb_i64(arr: np.ndarray, val: int) -> int:
    lo = 0; hi = len(arr)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=False)
def _ub_i64(arr: np.ndarray, val: int) -> int:
    lo = 0; hi = len(arr)
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=False)
def _lb_i32_range(arr: np.ndarray, lo: int, hi: int, val: int) -> int:
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(parallel=True, cache=False)
def _query_pure_feed_kernel(
    q_c_off: np.ndarray,
    q_c_cat: np.ndarray,
    q_c_f5: np.ndarray,
    q_c_emb: np.ndarray,
    q_h_off: np.ndarray,
    q_h_emb: np.ndarray,
    emb_table: np.ndarray,
    out_f32: np.ndarray,
):
    """Compute cols 0..3 strictly from the feed's own raw arrays (0.000 PSI, zero cross-feed access!):
      0: lf_cat_frac_in_feed   cnt(c_cat in feed) / M
      1: lf_f5_is_ceil_61_62   I[f5 >= 0.9838]
      2: lf_h_cos_old8_m_rec   mean_cos(c_emb, h[-8:]) - mean_cos(c_emb, h[:-8]) (NaN if H<=8 or no valid emb)
      3: lf_cc_cnt95_log       log1p(# OTHER candidates j != i in feed with cos(c_i, c_j) > 0.95)
    """
    nf = len(q_c_off) - 1
    D = emb_table.shape[1]
    n_emb = emb_table.shape[0]
    NAN32 = np.float32(np.nan)
    ZERO32 = np.float32(0.0)
    ONE32 = np.float32(1.0)

    for f in prange(nf):
        ca = q_c_off[f]; cb = q_c_off[f + 1]
        m = cb - ca
        if m <= 0:
            continue

        # 0. Category fraction in feed (categories are 0..53 -> 64-bin stack array!)
        cat_cnt = np.zeros(64, dtype=np.int32)
        for r in range(ca, cb):
            ct = int(q_c_cat[r])
            if 0 <= ct < 64:
                cat_cnt[ct] += 1
        inv_m = np.float32(1.0 / float(m))
        for r in range(ca, cb):
            ct = int(q_c_cat[r])
            out_f32[r, 0] = np.float32(cat_cnt[ct]) * inv_m if (0 <= ct < 64) else ZERO32
            fv5 = q_c_f5[r]
            out_f32[r, 1] = ONE32 if (np.isfinite(fv5) and fv5 >= F5_CEIL_THR) else ZERO32
            out_f32[r, 2] = NAN32
            out_f32[r, 3] = ZERO32

        # 2. Mean unit vectors for h[:-8] (recent/mid) vs h[-8:] (oldest-8) -> O(H*D + M*D) exact!
        ha = q_h_off[f]; hb = q_h_off[f + 1]
        H = hb - ha
        has_h_diff = False
        diff_vec = np.zeros(D, dtype=np.float32)
        if H > 8:
            split_h = hb - 8
            v_rec = np.zeros(D, dtype=np.float32)
            v_old = np.zeros(D, dtype=np.float32)
            n_rec = 0; n_old = 0
            for i in range(ha, split_h):
                ei = q_h_emb[i]
                if 0 <= ei < n_emb:
                    s2 = ZERO32
                    for d in range(D):
                        val = np.float32(emb_table[ei, d])
                        s2 += val * val
                    if s2 > np.float32(1e-4):
                        inv = np.float32(1.0 / np.sqrt(s2))
                        for d in range(D):
                            v_rec[d] += np.float32(emb_table[ei, d]) * inv
                        n_rec += 1
            for i in range(split_h, hb):
                ei = q_h_emb[i]
                if 0 <= ei < n_emb:
                    s2 = ZERO32
                    for d in range(D):
                        val = np.float32(emb_table[ei, d])
                        s2 += val * val
                    if s2 > np.float32(1e-4):
                        inv = np.float32(1.0 / np.sqrt(s2))
                        for d in range(D):
                            v_old[d] += np.float32(emb_table[ei, d]) * inv
                        n_old += 1
            if n_rec > 0 and n_old > 0:
                inv_r = np.float32(1.0 / float(n_rec))
                inv_o = np.float32(1.0 / float(n_old))
                for d in range(D):
                    diff_vec[d] = v_old[d] * inv_o - v_rec[d] * inv_r
                has_h_diff = True

        # 3. L2-normalize all M candidate embeddings once per feed -> dot with diff_vec AND pairwise > 0.95!
        c_norm = np.zeros((m, D), dtype=np.float32)
        c_ok = np.zeros(m, dtype=np.uint8)
        for i in range(m):
            ei = q_c_emb[ca + i]
            if 0 <= ei < n_emb:
                s2 = ZERO32
                for d in range(D):
                    val = np.float32(emb_table[ei, d])
                    s2 += val * val
                if s2 > np.float32(1e-4):
                    inv = np.float32(1.0 / np.sqrt(s2))
                    for d in range(D):
                        c_norm[i, d] = np.float32(emb_table[ei, d]) * inv
                    c_ok[i] = np.uint8(1)
                    if has_h_diff:
                        dot = ZERO32
                        for d in range(D):
                            dot += c_norm[i, d] * diff_vec[d]
                        out_f32[ca + i, 2] = dot

        # Pairwise strictly i != j cosine > 0.95 count
        cnt95 = np.zeros(m, dtype=np.int32)
        for i in range(m):
            if c_ok[i] == 0:
                continue
            for j in range(i + 1, m):
                if c_ok[j] == 0:
                    continue
                dot = ZERO32
                for d in range(D):
                    dot += c_norm[i, d] * c_norm[j, d]
                if dot > CC_COS_THR:
                    cnt95[i] += 1
                    cnt95[j] += 1
        for i in range(m):
            out_f32[ca + i, 3] = np.float32(np.log1p(float(cnt95[i])))


@njit(parallel=True, cache=False)
def _query_cross_user_kernel(
    q_c_off: np.ndarray,
    q_c_item: np.ndarray,
    q_ts: np.ndarray,
    q_uid: np.ndarray,
    q_gid: np.ndarray,
    # Past SensorIndex arrays
    p_s_ts: np.ndarray,
    p_h_u: np.ndarray, p_h_ptr: np.ndarray, p_h_rank: np.ndarray, p_h_uid: np.ndarray, p_h_gid: np.ndarray, p_h_fl: np.ndarray,
    p_c_u: np.ndarray, p_c_ptr: np.ndarray, p_c_rank: np.ndarray, p_c_uid: np.ndarray, p_c_gid: np.ndarray,
    # Future SensorIndex arrays
    f_s_ts: np.ndarray,
    f_h_u: np.ndarray, f_h_ptr: np.ndarray, f_h_rank: np.ndarray, f_h_uid: np.ndarray, f_h_gid: np.ndarray, f_h_fl: np.ndarray,
    f_c_u: np.ndarray, f_c_ptr: np.ndarray, f_c_rank: np.ndarray, f_c_uid: np.ndarray, f_c_gid: np.ndarray,
    compute_future: bool,
    mu_h_k21: float, mu_c_k21: float,
    mu_h_fut: float, mu_c_fut: float,
    k_1d: int, k_3d: int, k_old: int, k_fut: int,
    min_fut: int, e_fut_floor: float, dt_fut_max_s: int,
    target_per_day: float,
    out_f32: np.ndarray,
):
    """Fill cols 4..10 (strictly causal past, exact full-window masking) & cols 11..14 (strictly future K_FUT)."""
    nf = len(q_c_off) - 1
    nf_s = len(f_s_ts)
    n_phu = len(p_h_u); n_pcu = len(p_c_u)
    n_fhu = len(f_h_u); n_fcu = len(f_c_u)
    NAN32 = np.float32(np.nan)
    log_prior_k21 = np.log(max(mu_h_k21, 1e-8) / max(mu_c_k21, 1e-8))
    log_prior_fut = np.log(max(mu_h_fut, 1e-8) / max(mu_c_fut, 1e-8))
    hours_per_feed = 24.0 / max(target_per_day, 1.0)

    for f in prange(nf):
        ca = q_c_off[f]; cb = q_c_off[f + 1]
        if ca == cb:
            continue
        tq = q_ts[f]; uq = q_uid[f]; gq = q_gid[f]

        # Strictly causal past windows: s_ts < tq, requiring exact full lookback (ZERO d0..d2 blowup & stationary P(fresh)!)
        p_end = _lb_i64(p_s_ts, tq)
        p_ok_k7 = p_end >= k_1d
        p_ok_k21 = p_end >= k_3d
        p_ok_old = p_end >= k_old
        p_lo_k7 = p_end - k_1d if p_ok_k7 else 0
        p_lo_k21 = p_end - k_3d if p_ok_k21 else 0
        p_lo_old = p_end - k_old if p_ok_old else 0

        # Strictly future window: tq < s_ts <= tq + dt_fut_max_s, capped at k_fut feeds, e_fut floored at e_fut_floor (0.75)
        f_ok = False
        f_lo = 0; f_hi = 0; e_fut = 1.0
        if compute_future and nf_s > 0:
            f_lo = _ub_i64(f_s_ts, tq)
            f_hi_t = _ub_i64(f_s_ts, tq + dt_fut_max_s)
            f_hi_k = f_lo + k_fut if (f_lo + k_fut) < nf_s else nf_s
            f_hi = f_hi_t if f_hi_t < f_hi_k else f_hi_k
            if (f_hi - f_lo) >= min_fut:
                f_ok = True
                e_raw = float(f_hi - f_lo) / float(k_fut)
                e_fut = e_raw if e_raw >= e_fut_floor else e_fut_floor

        for r in range(ca, cb):
            for j in range(4, 15):
                out_f32[r, j] = NAN32

            it = q_c_item[r]
            if it <= 0:
                continue

            has_older_hit = False
            if p_ok_k7:
                h_k7_any = 0.0
                h_k21_any = 0.0; h_k21_non1 = 0.0

                hi_i = _lb_i32(p_h_u, it)
                if hi_i < n_phu and p_h_u[hi_i] == it:
                    pa = p_h_ptr[hi_i]; pb = p_h_ptr[hi_i + 1]
                    pe = _lb_i32_range(p_h_rank, pa, pb, p_end)
                    if p_ok_k21:
                        pl21 = _lb_i32_range(p_h_rank, pa, pe, p_lo_k21)
                        if p_ok_old:
                            pl_old = _lb_i32_range(p_h_rank, pa, pl21, p_lo_old)
                            for k in range(pl_old, pl21):
                                if p_h_gid[k] != gq and (uq == 0 or p_h_uid[k] != uq):
                                    has_older_hit = True
                                    break
                        for k in range(pl21, pe):
                            if p_h_gid[k] == gq or (uq != 0 and p_h_uid[k] == uq):
                                continue
                            rk = p_h_rank[k]
                            fl = p_h_fl[k]
                            h_k21_any += 1.0
                            if (fl & np.uint8(2)) != 0:
                                h_k21_non1 += 1.0
                            if rk >= p_lo_k7:
                                h_k7_any += 1.0
                    else:
                        pl7 = _lb_i32_range(p_h_rank, pa, pe, p_lo_k7)
                        for k in range(pl7, pe):
                            if p_h_gid[k] == gq or (uq != 0 and p_h_uid[k] == uq):
                                continue
                            h_k7_any += 1.0

                c_k7 = 0.0; c_k21 = 0.0
                last_c_rk = -1
                ci_i = _lb_i32(p_c_u, it)
                if ci_i < n_pcu and p_c_u[ci_i] == it:
                    pa = p_c_ptr[ci_i]; pb = p_c_ptr[ci_i + 1]
                    pe = _lb_i32_range(p_c_rank, pa, pb, p_end)
                    if p_ok_k21:
                        pl21 = _lb_i32_range(p_c_rank, pa, pe, p_lo_k21)
                        if p_ok_old and (not has_older_hit):
                            pl_old = _lb_i32_range(p_c_rank, pa, pl21, p_lo_old)
                            for k in range(pl_old, pl21):
                                if p_c_gid[k] != gq and (uq == 0 or p_c_uid[k] != uq):
                                    has_older_hit = True
                                    break
                        for k in range(pl21, pe):
                            if p_c_gid[k] == gq or (uq != 0 and p_c_uid[k] == uq):
                                continue
                            rk = p_c_rank[k]
                            c_k21 += 1.0
                            if rk >= p_lo_k7:
                                c_k7 += 1.0
                            if rk > last_c_rk:
                                last_c_rk = rk
                    else:
                        pl7 = _lb_i32_range(p_c_rank, pa, pe, p_lo_k7)
                        for k in range(pl7, pe):
                            if p_c_gid[k] == gq or (uq != 0 and p_c_uid[k] == uq):
                                continue
                            c_k7 += 1.0

                # k7 cols (exact full K_1D exposure = 1.0)
                out_f32[r, 4] = np.float32(np.log1p(c_k7))
                out_f32[r, 7] = np.float32(np.log1p(h_k7_any) - 0.5 * np.log1p(c_k7))

                # k21 cols (exact full K_3D exposure = 1.0)
                if p_ok_k21:
                    out_f32[r, 5] = np.float32(np.log1p(c_k21))
                    if p_ok_old:
                        out_f32[r, 6] = np.float32(np.log1p(c_k21)) if (not has_older_hit) else np.float32(0.0)
                    # Exact Gamma-Poisson EB ratio: (e + 2) cancels identically!
                    out_f32[r, 8] = np.float32(
                        np.log((h_k21_any + 2.0 * mu_h_k21) / (c_k21 + 2.0 * mu_c_k21)) - log_prior_k21
                    )
                    out_f32[r, 9] = np.float32(np.log1p(h_k21_non1))
                    if last_c_rk >= 0:
                        eff_h = float(p_end - last_c_rk) * hours_per_feed
                        out_f32[r, 10] = np.float32(-np.log1p(eff_h))

            if f_ok:
                hf_any = 0.0; hf_t8 = 0.0
                hi_i = _lb_i32(f_h_u, it)
                if hi_i < n_fhu and f_h_u[hi_i] == it:
                    pa = f_h_ptr[hi_i]; pb = f_h_ptr[hi_i + 1]
                    f0 = _lb_i32_range(f_h_rank, pa, pb, f_lo)
                    f1 = _lb_i32_range(f_h_rank, f0, pb, f_hi)
                    for k in range(f0, f1):
                        if f_h_gid[k] == gq or (uq != 0 and f_h_uid[k] == uq):
                            continue
                        hf_any += 1.0
                        if (f_h_fl[k] & np.uint8(8)) != 0:
                            hf_t8 += 1.0

                cf_cnt = 0.0
                ci_i = _lb_i32(f_c_u, it)
                if ci_i < n_fcu and f_c_u[ci_i] == it:
                    pa = f_c_ptr[ci_i]; pb = f_c_ptr[ci_i + 1]
                    f0 = _lb_i32_range(f_c_rank, pa, pb, f_lo)
                    f1 = _lb_i32_range(f_c_rank, f0, pb, f_hi)
                    for k in range(f0, f1):
                        if f_c_gid[k] == gq or (uq != 0 and f_c_uid[k] == uq):
                            continue
                        cf_cnt += 1.0

                cf_r = cf_cnt / e_fut
                out_f32[r, 11] = np.float32(np.log1p(cf_r))
                if p_ok_old:
                    out_f32[r, 12] = np.float32(np.log1p(cf_r)) if (not has_older_hit) else np.float32(0.0)
                # Exact Gamma-Poisson EB ratio: (e_fut + 2) cancels identically (prevents 28.6x prior shrinkage on test_d2/d3 & val_PrealOLD!)
                out_f32[r, 13] = np.float32(
                    np.log((hf_any + 2.0 * mu_h_fut) / (cf_cnt + 2.0 * mu_c_fut)) - log_prior_fut
                )
                out_f32[r, 14] = np.float32(np.log1p(hf_t8 / e_fut))


def query_split_chunked(
    S: LocalSplit,
    gid_offset: int,
    past_idx: SensorIndex,
    fut_idx: Optional[SensorIndex],
    mu_h_k21: float, mu_c_k21: float,
    mu_h_fut: float, mu_c_fut: float,
    out_path: str,
    chunk_feeds: int = 80_000,
    compute_future: bool = True,
) -> None:
    n_rows = int(S.c_off[-1])
    mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(n_rows, N_COLS))
    ts_all = np.asarray(S.col("ts"), dtype=np.int64)
    uid_all = np.asarray(S.col("user_id"), dtype=np.int32)
    c_item_mm = S.col("c_item")
    c_cat_mm = S.col("c_cat")
    c_f_mm = S.col("c_f")
    c_emb_mm = S.col("c_emb")
    h_emb_mm = S.col("h_emb")
    emb_tab = S.emb()
    fi = past_idx if fut_idx is None else fut_idx

    for f0 in range(0, S.n, chunk_feeds):
        f1 = min(S.n, f0 + chunk_feeds)
        r0 = int(S.c_off[f0]); r1 = int(S.c_off[f1])
        h0 = int(S.h_off[f0]); h1 = int(S.h_off[f1])
        q_c_off = (S.c_off[f0:f1 + 1] - r0).astype(np.int64)
        q_h_off = (S.h_off[f0:f1 + 1] - h0).astype(np.int64)
        q_c_item = np.ascontiguousarray(c_item_mm[r0:r1], dtype=np.int32)
        q_c_cat = np.ascontiguousarray(c_cat_mm[r0:r1], dtype=np.int8)
        q_c_f5 = np.ascontiguousarray(c_f_mm[r0:r1, 4], dtype=np.float32)
        q_c_emb = np.ascontiguousarray(c_emb_mm[r0:r1], dtype=np.int32)
        q_h_emb = np.ascontiguousarray(h_emb_mm[h0:h1], dtype=np.int32)
        q_ts = np.ascontiguousarray(ts_all[f0:f1], dtype=np.int64)
        q_uid = np.ascontiguousarray(uid_all[f0:f1], dtype=np.int32)
        q_gid = (np.arange(f0, f1, dtype=np.int32) + np.int32(gid_offset))
        buf = np.empty((r1 - r0, N_COLS), dtype=np.float32)

        _query_pure_feed_kernel(q_c_off, q_c_cat, q_c_f5, q_c_emb, q_h_off, q_h_emb, emb_tab, buf)
        _query_cross_user_kernel(
            q_c_off, q_c_item, q_ts, q_uid, q_gid,
            past_idx.s_ts,
            past_idx.h_u, past_idx.h_ptr, past_idx.h_rank, past_idx.h_uid, past_idx.h_gid, past_idx.h_fl,
            past_idx.c_u, past_idx.c_ptr, past_idx.c_rank, past_idx.c_uid, past_idx.c_gid,
            fi.s_ts,
            fi.h_u, fi.h_ptr, fi.h_rank, fi.h_uid, fi.h_gid, fi.h_fl,
            fi.c_u, fi.c_ptr, fi.c_rank, fi.c_uid, fi.c_gid,
            compute_future,
            mu_h_k21, mu_c_k21, mu_h_fut, mu_c_fut,
            K_1D, K_3D, K_OLD, K_FUT, MIN_FUT_FEEDS, E_FUT_FLOOR, DT_FUT_MAX_S,
            TARGET_FEEDS_PER_DAY, buf,
        )
        np.clip(buf, -FP16_CLIP, FP16_CLIP, out=buf)
        mm[r0:r1] = buf.astype(np.float16)
        del q_c_item, q_c_cat, q_c_f5, q_c_emb, q_h_emb, buf
        if S.n >= 200_000 and ((f0 // chunk_feeds) % 6 == 0 or f1 == S.n):
            log(f"  {S.name}: {f1:,}/{S.n:,} feeds ({r1:,}/{n_rows:,} rows)")
    mm.flush()
    del mm


def sample_train_and_fit_priors(
    Str: LocalSplit,
    train_idx: SensorIndex,
    rf1_mask: np.ndarray,
    sample_feeds: int = 12_000,
    emb_sample_feeds: int = 2_000,
) -> Tuple[Tuple[float, float, float, float], np.ndarray]:
    """Sample contiguous d5..11 rf==1 train feeds -> fit train-only EB priors AND return
    scored sample matrix for exact `PSI(train -> val_G)` audit (zero 10.4 GB random SSD thrash!).
    """
    days = day_off_msk(Str.col("ts"))
    cand_f = np.flatnonzero(rf1_mask & (days >= 5) & (days <= 11))
    if len(cand_f) == 0:
        return (0.15, 0.35, 0.10, 0.25), np.zeros((0, N_COLS), dtype=np.float32)
    # Pick a single contiguous slice of ~sample_feeds rf==1 feeds from d8..d11 for sequential I/O!
    cand_late = np.flatnonzero(rf1_mask & (days >= 8) & (days <= 11))
    if len(cand_late) >= sample_feeds:
        fids = cand_late[:sample_feeds]
    else:
        fids = cand_f[:min(sample_feeds, len(cand_f))]

    c_lens = Str.M[fids].astype(np.int64)
    q_c_off = np.zeros(len(fids) + 1, dtype=np.int64); np.cumsum(c_lens, out=q_c_off[1:])
    nr = int(q_c_off[-1])
    f0_s = int(fids[0]); f1_s = int(fids[-1]) + 1
    cr0 = int(Str.c_off[f0_s]); cr1 = int(Str.c_off[f1_s])
    pos = np.arange(nr, dtype=np.int64) - np.repeat(q_c_off[:-1], c_lens)
    loc_r = np.repeat(Str.c_off[fids] - cr0, c_lens) + pos
    q_c_item = np.asarray(Str.col("c_item")[cr0:cr1], dtype=np.int32)[loc_r]
    q_c_cat = np.asarray(Str.col("c_cat")[cr0:cr1], dtype=np.int8)[loc_r]
    q_c_f5 = np.asarray(Str.col("c_f")[cr0:cr1, 4], dtype=np.float32)[loc_r]
    q_ts = np.asarray(Str.col("ts")[fids], dtype=np.int64)
    q_uid = np.asarray(Str.col("user_id")[fids], dtype=np.int32)
    q_gid = fids.astype(np.int32)
    buf = np.full((nr, N_COLS), np.nan, dtype=np.float32)

    # Compute cols 0..3 on first emb_sample_feeds (~2k feeds = ~200k rows) to avoid thrashing 10.4 GB train emb!
    ne = min(emb_sample_feeds, len(fids))
    fe = fids[:ne]
    ce_lens = Str.M[fe].astype(np.int64); q_ce_off = np.zeros(ne + 1, dtype=np.int64); np.cumsum(ce_lens, out=q_ce_off[1:])
    nre = int(q_ce_off[-1])
    he_lens = Str.H[fe].astype(np.int64); q_he_off = np.zeros(ne + 1, dtype=np.int64); np.cumsum(he_lens, out=q_he_off[1:])
    nhe = int(q_he_off[-1])
    f0_e = int(fe[0]); f1_e = int(fe[-1]) + 1
    cer0 = int(Str.c_off[f0_e]); cer1 = int(Str.c_off[f1_e])
    her0 = int(Str.h_off[f0_e]); her1 = int(Str.h_off[f1_e])
    epos = np.arange(nre, dtype=np.int64) - np.repeat(q_ce_off[:-1], ce_lens)
    eloc_r = np.repeat(Str.c_off[fe] - cer0, ce_lens) + epos
    hpos = np.arange(nhe, dtype=np.int64) - np.repeat(q_he_off[:-1], he_lens)
    hloc_r = np.repeat(Str.h_off[fe] - her0, he_lens) + hpos
    q_ce = np.asarray(Str.col("c_emb")[cer0:cer1], dtype=np.int32)[eloc_r]
    q_he = np.asarray(Str.col("h_emb")[her0:her1], dtype=np.int32)[hloc_r]
    buf_e = np.empty((nre, N_COLS), dtype=np.float32)
    _query_pure_feed_kernel(q_ce_off, q_c_cat[:nre], q_c_f5[:nre], q_ce, q_he_off, q_he, Str.emb(), buf_e)
    buf[:nre, :4] = buf_e[:, :4]
    del buf_e, q_ce, q_he

    _query_cross_user_kernel(
        q_c_off, q_c_item, q_ts, q_uid, q_gid,
        train_idx.s_ts,
        train_idx.h_u, train_idx.h_ptr, train_idx.h_rank, train_idx.h_uid, train_idx.h_gid, train_idx.h_fl,
        train_idx.c_u, train_idx.c_ptr, train_idx.c_rank, train_idx.c_uid, train_idx.c_gid,
        train_idx.s_ts,
        train_idx.h_u, train_idx.h_ptr, train_idx.h_rank, train_idx.h_uid, train_idx.h_gid, train_idx.h_fl,
        train_idx.c_u, train_idx.c_ptr, train_idx.c_rank, train_idx.c_uid, train_idx.c_gid,
        True, 0.15, 0.35, 0.10, 0.25,
        K_1D, K_3D, K_OLD, K_FUT, MIN_FUT_FEEDS, E_FUT_FLOOR, DT_FUT_MAX_S,
        TARGET_FEEDS_PER_DAY, buf,
    )
    # Exact per-row exposure to recover exact raw counts (even if any feed has e_fut < 1.0)
    f_lo_f = np.searchsorted(train_idx.s_ts, q_ts, side="right")
    f_hi_t_f = np.searchsorted(train_idx.s_ts, q_ts + DT_FUT_MAX_S, side="right")
    f_hi_f = np.minimum(f_hi_t_f, np.minimum(f_lo_f + K_FUT, len(train_idx.s_ts)))
    efut_raw_f = np.maximum(f_hi_f - f_lo_f, 0).astype(np.float64) / float(K_FUT)
    efut_eff_f = np.maximum(efut_raw_f, E_FUT_FLOOR)
    efut_raw_r = np.repeat(efut_raw_f, c_lens)
    efut_eff_r = np.repeat(efut_eff_f, c_lens)

    m_c21 = np.isfinite(buf[:, 5]) & np.isfinite(buf[:, 8])
    c_cnt21 = np.expm1(buf[m_c21, 5].astype(np.float64))
    ratio = np.exp(buf[m_c21, 8].astype(np.float64) + np.log(0.15 / 0.35))
    h_cnt21 = np.maximum(ratio * (c_cnt21 + 0.70) - 0.30, 0.0)
    mu_c_k21 = max(float(np.mean(c_cnt21)), 1e-4)
    mu_h_k21 = max(float(np.mean(h_cnt21)), 1e-4)

    m_cf = np.isfinite(buf[:, 11]) & np.isfinite(buf[:, 13])
    cf_cnt = np.expm1(buf[m_cf, 11].astype(np.float64)) * efut_eff_r[m_cf]
    ratio_f = np.exp(buf[m_cf, 13].astype(np.float64) + np.log(0.10 / 0.25))
    hf_cnt = np.maximum(ratio_f * (cf_cnt + 0.50) - 0.20, 0.0)
    ufut = efut_raw_r[m_cf] >= 0.9999
    if not ufut.any():
        ufut = np.ones_like(cf_cnt, dtype=bool)
    mu_c_fut = max(float(np.mean(cf_cnt[ufut] / np.maximum(efut_raw_r[m_cf][ufut], 1e-6))), 1e-4)
    mu_h_fut = max(float(np.mean(hf_cnt[ufut] / np.maximum(efut_raw_r[m_cf][ufut], 1e-6))), 1e-4)

    buf[m_c21, 8] = (np.log((h_cnt21 + 2.0 * mu_h_k21) / (c_cnt21 + 2.0 * mu_c_k21)) - np.log(mu_h_k21 / mu_c_k21)).astype(np.float32)
    buf[m_cf, 13] = (np.log((hf_cnt + 2.0 * mu_h_fut) / (cf_cnt + 2.0 * mu_c_fut)) - np.log(mu_h_fut / mu_c_fut)).astype(np.float32)
    np.clip(buf, -FP16_CLIP, FP16_CLIP, out=buf)
    return (mu_h_k21, mu_c_k21, mu_h_fut, mu_c_fut), buf[:nre].astype(np.float16)


def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    """TRUE PSI with explicit NaN bin + exact-zero bin + non-zero quantile bins (never silently zeros >90%-zero cols!)."""
    r_fin = np.isfinite(ref); c_fin = np.isfinite(cur)
    p_nan = float((~r_fin).mean()); q_nan = float((~c_fin).mean())
    eps = 1e-6
    psi = 0.0
    if p_nan > eps or q_nan > eps:
        psi += (p_nan - q_nan) * np.log((p_nan + eps) / (q_nan + eps))
    rv = ref[r_fin]; cv = cur[c_fin]
    if len(rv) == 0 or len(cv) == 0:
        return round(float(psi), 5)

    # Separate exact-zero mass when zero-inflated (>10% exact zeros) so >90%-zero continuous cols never collapse to 0 PSI!
    r_z = (rv == 0.0); c_z = (cv == 0.0)
    if float(r_z.mean()) > 0.10 or float(c_z.mean()) > 0.10:
        pr0 = float(r_z.sum()) / len(ref); pc0 = float(c_z.sum()) / len(cur)
        if pr0 > eps or pc0 > eps:
            psi += (pr0 - pc0) * np.log((pr0 + eps) / (pc0 + eps))
        rv_nz = rv[~r_z]; cv_nz = cv[~c_z]
        if len(rv_nz) == 0 and len(cv_nz) == 0:
            return round(float(psi), 5)
        if len(rv_nz) == 0 or len(cv_nz) == 0:
            prn = float(len(rv_nz)) / len(ref); pcn = float(len(cv_nz)) / len(cur)
            psi += (prn - pcn) * np.log((prn + eps) / (pcn + eps))
            return round(float(psi), 5)
        qs = np.unique(np.quantile(rv_nz, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(qs) <= 2:
            prn = float(len(rv_nz)) / len(ref); pcn = float(len(cv_nz)) / len(cur)
            psi += (prn - pcn) * np.log((prn + eps) / (pcn + eps))
            return round(float(psi), 5)
        edges = np.concatenate([[-np.inf], qs[1:-1], [np.inf]])
        hc = np.histogram(rv_nz, bins=edges)[0].astype(np.float64) / len(ref)
        ht = np.histogram(cv_nz, bins=edges)[0].astype(np.float64) / len(cur)
        psi += float(np.sum((hc - ht) * np.log((hc + eps) / (ht + eps))))
        return round(float(psi), 5)

    qs = np.unique(np.quantile(rv, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(qs) <= 2:
        uvals = np.unique(np.concatenate([rv[:100_000], cv[:100_000]]))
        if len(uvals) <= 8:
            for uv in uvals:
                pr = float((rv == uv).sum()) / len(ref)
                pc = float((cv == uv).sum()) / len(cur)
                if pr > eps or pc > eps:
                    psi += (pr - pc) * np.log((pr + eps) / (pc + eps))
        return round(float(psi), 5)
    edges = np.concatenate([[-np.inf], qs[1:-1], [np.inf]])
    hc = np.histogram(rv, bins=edges)[0].astype(np.float64) / len(ref)
    ht = np.histogram(cv, bins=edges)[0].astype(np.float64) / len(cur)
    psi += float(np.sum((hc - ht) * np.log((hc + eps) / (ht + eps))))
    return round(float(psi), 5)


def run_fable_gate(out_dir: str, cache_dir: str, raw_dir: str) -> Dict[str, Dict[str, float]]:
    """Official Rao score-z past D8S4 & (D8S4 + TABM_V3_RF1FT) across G / Preal / PS70 / P
    PLUS strictly unbiased row-filtered within-TRUE_COLD risk-set z!
    """
    for p in ("./01_solution_code/feature_builders/01_raw_to_cache", "./01_solution_code/feature_builders", "/workspace/avito/src", "/workspace/avito/ops/v2_20261122"):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    import eval_rowfeat_clogit_v1 as ec

    Sv = LocalSplit(cache_dir, raw_dir, "val")
    fr_v = Sv.feed_of_row()
    y_v = np.asarray(Sv.col("c_target"), dtype=np.float64)
    clean_p = "./work_local/avito_work/x_fut_val.npy"
    if not os.path.isfile(clean_p):
        clean_p = "/workspace/avito/work/x_fut_val.npy"
    clean_v = ~(np.load(clean_p, mmap_mode="r")[Sv.c_off[:-1], 0] > 0)
    lay_v = ec.Layout(fr_v, y_v)
    sub_all = ec.Sub(lay_v, clean_v)

    d8_tpl = os.environ.get("AVITO_D8_VAL_TPL", "/workspace/avito/work/d8s4/final_D8S4_val_%s.npy")
    d8_ps70 = os.environ.get("AVITO_D8_PS70", "/workspace/avito/work/d8s4/d8s4_final_val_PS70.npy")
    t3_tpl = os.environ.get("AVITO_TABM_V3_TPL", "/workspace/avito/work/streamB_r3/tabm_v3_rf1ft/family_avg/nn_TABM_PLR_8S%s_val.npy")
    if not os.path.isfile(d8_tpl % "G"):
        log("Skipping Rao gate (D8S4 val predictions not found locally).")
        return {}

    # Unbiased within-TRUE_COLD risk-set Layout (only TRUE_COLD rows compete against OTHER TRUE_COLD rows!)
    cc_dir = "./cache_causal" if os.path.isdir("./cache_causal") else "/workspace/avito/cache_causal"
    fs_v = np.load(os.path.join(cc_dir, "val", "fs_c.npy"), mmap_mode="r")
    with open(os.path.join(cc_dir, "val", "fs_c_names.json"), "r", encoding="utf-8") as fp:
        fs_names = json.load(fp)
    idx_imp = fs_names.index("it_imp_all"); idx_ih = fs_names.index("ih_all")
    true_cold_r = (np.asarray(fs_v[:, idx_imp], dtype=np.float32) <= 0.0) & (np.asarray(fs_v[:, idx_ih], dtype=np.float32) <= 0.0)
    cold_keep = true_cold_r & clean_v[fr_v]
    cold_rows = np.flatnonzero(cold_keep)
    # Remap feed ids on cold_rows to compact Layout
    u_cf, inv_cf = np.unique(fr_v[cold_rows], return_inverse=True)
    lay_cold = ec.Layout(inv_cf.astype(np.int32), y_v[cold_rows])
    sub_cold = ec.Sub(lay_cold, np.ones(len(u_cf), dtype=bool))

    bases = {}
    bases_cold = {}
    for reg, dp in (("G", d8_tpl % "G"), ("Preal", d8_tpl % "Preal"), ("PS70", d8_ps70), ("P", d8_tpl % "P")):
        b_d8 = np.load(dp).astype(np.float64)
        s_t3 = np.load(t3_tpl % reg).astype(np.float64)
        zb = lay_v.zfeed(b_d8); pos0 = lay_v.pess_pos(b_d8)
        B_d8 = ec.basis("smooth", zb, pos0)[sub_all.rows]
        f_d8 = sub_all.fit(B_d8)
        zt3 = lay_v.zfeed(s_t3)
        B_dt = np.concatenate([B_d8, sub_all.col(zt3)[:, None]], axis=1)
        f_dt = sub_all.fit(B_dt)
        bases[reg] = (B_d8, f_d8, B_dt, f_dt)
        if reg in ("G", "P"):
            B_c = np.column_stack([zb[cold_rows][sub_cold.rows], zt3[cold_rows][sub_cold.rows]])
            f_c = sub_cold.fit(B_c)
            bases_cold[reg] = (B_c, f_c)

    vG = np.load(os.path.join(out_dir, "val_G.npy")).astype(np.float64)
    vPr = np.load(os.path.join(out_dir, "val_PrealOLD.npy")).astype(np.float64)
    vP = np.load(os.path.join(out_dir, "val_P.npy")).astype(np.float64)
    dm70 = np.random.default_rng(2026).random(len(vG)) < 0.70
    vPS70 = vG.copy()
    for _j in GROUP_C_IDX:
        vPS70[dm70, _j] = np.nan
    reg_arrs = {"G": vG, "Preal": vPr, "PS70": vPS70, "P": vP}

    log(f"=== OFFICIAL Rao SCORE-Z PAST D8S4 & (D8S4 + TABM_V3_RF1FT) + UNBIASED COLD ({len(sub_cold.cf):,}f) ===")
    res: Dict[str, Dict[str, float]] = {}
    for j, nm in enumerate(COL_NAMES):
        ent: Dict[str, float] = {"fin_G": round(float(np.isfinite(vG[:, j]).mean()), 4)}
        for reg in ("G", "Preal", "PS70", "P"):
            arr = reg_arrs[reg][:, j]
            fin = np.isfinite(arr)
            if not fin.any():
                ent[f"d8_{reg}"] = 0.0; ent[f"dt_{reg}"] = 0.0
                if reg in ("G", "P"): ent[f"cold_{reg}"] = 0.0
                continue
            med = float(np.median(arr[fin]))
            x = np.where(fin, arr, med)
            sd = float(x.std())
            if sd < 1e-9:
                ent[f"d8_{reg}"] = 0.0; ent[f"dt_{reg}"] = 0.0
                if reg in ("G", "P"): ent[f"cold_{reg}"] = 0.0
                continue
            xn = (x - x.mean()) / sd
            xc = sub_all.col(xn)
            B_d8, f_d8, B_dt, f_dt = bases[reg]
            ent[f"d8_{reg}"] = round(float(sub_all.score_z(xc, B_d8, f_d8)), 2)
            ent[f"dt_{reg}"] = round(float(sub_all.score_z(xc, B_dt, f_dt)), 2)
            if reg in ("G", "P"):
                B_c, f_c = bases_cold[reg]
                xc_c = xn[cold_rows][sub_cold.rows]
                ent[f"cold_{reg}"] = round(float(sub_cold.score_z(xc_c, B_c, f_c)), 2) if float(xc_c.std()) > 1e-9 else 0.0
        res[nm] = ent
        log(f"  [{j:2d}] {nm:20s} finG={ent['fin_G']:.3f} | D8+T3: G={ent['dt_G']:+5.2f} Pr={ent['dt_Preal']:+5.2f} PS70={ent['dt_PS70']:+5.2f} P={ent['dt_P']:+5.2f} | COLD(G/P)={ent['cold_G']:+5.2f}/{ent['cold_P']:+5.2f}")
    return res


# ======================================================================================
# 4. 5-GATE ADVERSARIAL SELF-TEST (0 external writes, < 1 GB RAM, ZERO MOCK SHORTCUTS!)
# ======================================================================================
def _python_oracle_one_feed(
    f: int, s_feeds: List[dict], emb_table: np.ndarray,
    mu: Tuple[float, float, float, float],
    k1: int, k3: int, kold: int, kf: int, mf: int, ef_floor: float, dtm: int, tpd: float,
) -> np.ndarray:
    d_q = s_feeds[f]
    m = len(d_q["c"])
    out = np.full((m, N_COLS), np.nan, dtype=np.float32)
    cats = [c[1] for c in d_q["c"]]
    # Pure-feed cols 0..3
    for i, (it, ct, f5, ce) in enumerate(d_q["c"]):
        out[i, 0] = sum(1 for x in cats if x == ct) / float(m)
        out[i, 1] = 1.0 if (np.isfinite(f5) and f5 >= float(F5_CEIL_THR)) else 0.0
        out[i, 3] = 0.0
    # Col 2 & 3 embeddings
    def norm_e(ei):
        if ei < 0: return None
        v = emb_table[ei].astype(np.float32)
        n = float(np.sqrt(np.sum(v * v)))
        return v / n if n > 1e-2 else None

    h_list = d_q["h"]
    if len(h_list) > 8:
        rec_e = [norm_e(x[3]) for x in h_list[:-8]]
        rec_e = [v for v in rec_e if v is not None]
        old_e = [norm_e(x[3]) for x in h_list[-8:]]
        old_e = [v for v in old_e if v is not None]
        if rec_e and old_e:
            for i, (_, _, _, ce) in enumerate(d_q["c"]):
                vc = norm_e(ce)
                if vc is not None:
                    out[i, 2] = float(np.mean([np.dot(vc, v) for v in old_e]) - np.mean([np.dot(vc, v) for v in rec_e]))

    c_vecs = [norm_e(x[3]) for x in d_q["c"]]
    for i in range(m):
        if c_vecs[i] is None:
            continue
        cnt = 0
        for j in range(m):
            if i != j and c_vecs[j] is not None and float(np.dot(c_vecs[i], c_vecs[j])) > float(CC_COS_THR):
                cnt += 1
        out[i, 3] = np.log1p(float(cnt))

    # Cross-user cols 4..14
    tq = d_q["ts"]; uq = d_q["uid"]; gq = d_q["gid"]
    s_sorted = sorted(s_feeds, key=lambda d: (d["ts"], d["gid"]))
    past_all = [d for d in s_sorted if d["ts"] < tq]
    p_end = len(past_all)
    p_ok_k7 = p_end >= k1
    p_ok_k21 = p_end >= k3
    p_ok_old = p_end >= kold
    fut_all = [d for d in s_sorted if d["ts"] > tq]
    fut_w = [d for d in fut_all[:kf] if d["ts"] <= tq + dtm]
    f_ok = len(fut_w) >= mf

    def is_other(d): return d["gid"] != gq and (uq == 0 or d["uid"] != uq)
    for i, (it, _, _, _) in enumerate(d_q["c"]):
        def h_fl(d):
            fl = 0
            for pos, (hi, et, es, _) in enumerate(d["h"]):
                if hi == it:
                    fl |= 1
                    if es != 1: fl |= 2
                    if 2 <= et <= 9: fl |= 4
                    if pos < 8: fl |= 8
            return fl

        has_older = False
        if p_ok_k7:
            w7 = past_all[p_end - k1:p_end]
            h_k7 = sum(1.0 for d in w7 if is_other(d) and h_fl(d) != 0)
            c_k7 = sum(1.0 for d in w7 if is_other(d) for ci in d["c"] if ci[0] == it)
            out[i, 4] = np.log1p(c_k7)
            out[i, 7] = np.log1p(h_k7) - 0.5 * np.log1p(c_k7)
            if p_ok_k21:
                w21 = past_all[p_end - k3:p_end]
                if p_ok_old:
                    older = past_all[p_end - kold:p_end - k3]
                    has_older = any(is_other(d) and (h_fl(d) != 0 or any(ci[0] == it for ci in d["c"])) for d in older)
                h_k21 = sum(1.0 for d in w21 if is_other(d) and h_fl(d) != 0)
                h_non1 = sum(1.0 for d in w21 if is_other(d) and (h_fl(d) & 2) != 0)
                c_rks = [p_end - k3 + idx for idx, d in enumerate(w21) if is_other(d) for ci in d["c"] if ci[0] == it]
                c_k21 = float(len(c_rks))
                out[i, 5] = np.log1p(c_k21)
                if p_ok_old:
                    out[i, 6] = np.log1p(c_k21) if not has_older else 0.0
                out[i, 8] = np.log((h_k21 + 2.0 * mu[0]) / (c_k21 + 2.0 * mu[1])) - np.log(mu[0] / mu[1])
                out[i, 9] = np.log1p(h_non1)
                if c_rks:
                    out[i, 10] = -np.log1p((p_end - max(c_rks)) * (24.0 / tpd))
        if f_ok:
            e_fut = max(len(fut_w) / float(kf), ef_floor)
            hf = sum(1.0 for d in fut_w if is_other(d) and h_fl(d) != 0)
            hf8 = sum(1.0 for d in fut_w if is_other(d) and (h_fl(d) & 8) != 0)
            cf = sum(1.0 for d in fut_w if is_other(d) for ci in d["c"] if ci[0] == it)
            out[i, 11] = np.log1p(cf / e_fut)
            if p_ok_old:
                out[i, 12] = np.log1p(cf / e_fut) if not has_older else 0.0
            out[i, 13] = np.log((hf + 2.0 * mu[2]) / (cf + 2.0 * mu[3])) - np.log(mu[2] / mu[3])
            out[i, 14] = np.log1p(hf8 / e_fut)
    return out


def run_self_test() -> None:
    log(f"=== RUNNING 5-GATE ADVERSARIAL SELF-TEST ({VERSION}) ===")
    rng = np.random.default_rng(777)

    # Gate 5: Column hygiene, zero ^aux_, exact EXTRA_F5N_COL_RE, output path guard!
    for j, nm in enumerate(COL_NAMES):
        assert not FORBIDDEN_COL_RE.search(nm), f"Forbidden col: {nm}"
        assert not ACCIDENTAL_AUX_RE.search(nm), f"Accidental ^aux_ prefix: {nm}"
        if j in GROUP_C_IDX:
            assert EXTRA_F5N_COL_RE.search(nm), f"Group-C col {nm} missing hxf_ prefix!"
        else:
            assert not EXTRA_F5N_COL_RE.search(nm), f"Group-A col {nm} matched Group-C regex!"
    try:
        assert_safe_out_dir("")
        raise AssertionError("Output path guard failed!")
    except ValueError:
        pass
    log(f"  [PASS] G5: Column hygiene ({len(GROUP_A_IDX)}A + {len(GROUP_C_IDX)}C, 0 forbidden, 0 ^aux_, output guard)")

    # Synthetic embedding table (with deliberate near-duplicates >0.95 cosine!)
    emb_tab = rng.integers(-60, 61, size=(20, 128), dtype=np.int8)
    emb_tab[1] = emb_tab[0]  # exact cos=1.0 duplicate to test cc_cnt95_log (self excluded!)
    emb_tab[2] = emb_tab[0]

    ns = 40
    s_feeds = []
    for g in range(ns):
        ts = 100_000 + int(rng.integers(0, 80)) * 3600
        uid = 0 if (g % 7 == 0) else int(rng.integers(1, 9))
        nh = int(rng.integers(3, 18))
        h = [(int(rng.integers(1, 12)), int(rng.integers(1, 11)), int(rng.integers(0, 4)), -1 if rng.random() < 0.15 else int(rng.integers(0, 20))) for _ in range(nh)]
        nc = int(rng.integers(3, 9))
        c = [(int(rng.integers(1, 12)), int(rng.integers(1, 8)), float(0.99 if rng.random() < 0.15 else rng.uniform(0, 0.9)), -1 if rng.random() < 0.1 else int(rng.integers(0, 20))) for _ in range(nc)]
        s_feeds.append({"ts": ts, "uid": uid, "gid": g, "h": h, "c": c})

    def to_idx(feeds):
        s_ts = np.array([d["ts"] for d in feeds], dtype=np.int64)
        s_uid = np.array([d["uid"] for d in feeds], dtype=np.int32)
        s_gid = np.array([d["gid"] for d in feeds], dtype=np.int32)
        h_lens = np.array([len(d["h"]) for d in feeds], dtype=np.int64)
        s_h_off = np.zeros(len(feeds) + 1, dtype=np.int64); np.cumsum(h_lens, out=s_h_off[1:])
        s_h_item = np.array([x[0] for d in feeds for x in d["h"]], dtype=np.int32)
        s_h_et = np.array([x[1] for d in feeds for x in d["h"]], dtype=np.int8)
        s_h_es = np.array([x[2] for d in feeds for x in d["h"]], dtype=np.int8)
        c_lens = np.array([len(d["c"]) for d in feeds], dtype=np.int64)
        s_c_off = np.zeros(len(feeds) + 1, dtype=np.int64); np.cumsum(c_lens, out=s_c_off[1:])
        s_c_item = np.array([x[0] for d in feeds for x in d["c"]], dtype=np.int32)
        return SensorIndex(s_ts, s_uid, s_gid, s_h_off, s_h_item, s_h_et, s_h_es, s_c_off, s_c_item)

    idx = to_idx(s_feeds)
    q_c_off = np.zeros(ns + 1, dtype=np.int64); np.cumsum([len(d["c"]) for d in s_feeds], out=q_c_off[1:])
    q_h_off = np.zeros(ns + 1, dtype=np.int64); np.cumsum([len(d["h"]) for d in s_feeds], out=q_h_off[1:])
    q_c_item = np.array([x[0] for d in s_feeds for x in d["c"]], dtype=np.int32)
    q_c_cat = np.array([x[1] for d in s_feeds for x in d["c"]], dtype=np.int8)
    q_c_f5 = np.array([x[2] for d in s_feeds for x in d["c"]], dtype=np.float32)
    q_c_emb = np.array([x[3] for d in s_feeds for x in d["c"]], dtype=np.int32)
    q_h_emb = np.array([x[3] for d in s_feeds for x in d["h"]], dtype=np.int32)
    q_ts = np.array([d["ts"] for d in s_feeds], dtype=np.int64)
    q_uid = np.array([d["uid"] for d in s_feeds], dtype=np.int32)
    q_gid = np.array([d["gid"] for d in s_feeds], dtype=np.int32)
    out = np.empty((len(q_c_item), N_COLS), dtype=np.float32)
    k1, k3, kold, kf, mf, ef_floor, dtm, tpd = 5, 15, 22, 10, 3, 0.75, 48 * 3600, 10.0
    mu = (0.2, 0.4, 0.15, 0.3)

    _query_pure_feed_kernel(q_c_off, q_c_cat, q_c_f5, q_c_emb, q_h_off, q_h_emb, emb_tab, out)
    _query_cross_user_kernel(
        q_c_off, q_c_item, q_ts, q_uid, q_gid,
        idx.s_ts, idx.h_u, idx.h_ptr, idx.h_rank, idx.h_uid, idx.h_gid, idx.h_fl,
        idx.c_u, idx.c_ptr, idx.c_rank, idx.c_uid, idx.c_gid,
        idx.s_ts, idx.h_u, idx.h_ptr, idx.h_rank, idx.h_uid, idx.h_gid, idx.h_fl,
        idx.c_u, idx.c_ptr, idx.c_rank, idx.c_uid, idx.c_gid,
        True, mu[0], mu[1], mu[2], mu[3], k1, k3, kold, kf, mf, ef_floor, dtm, tpd, out,
    )

    max_diff = 0.0
    for f in range(ns):
        ref = _python_oracle_one_feed(f, s_feeds, emb_tab, mu, k1, k3, kold, kf, mf, ef_floor, dtm, tpd)
        a, b = int(q_c_off[f]), int(q_c_off[f + 1])
        for i in range(b - a):
            for j in range(N_COLS):
                if np.isnan(ref[i, j]):
                    assert np.isnan(out[a + i, j]), f"NaN mismatch f={f} i={i} j={j}"
                else:
                    assert np.isfinite(out[a + i, j]), f"Finite mismatch f={f} i={i} j={j}"
                    max_diff = max(max_diff, abs(float(out[a + i, j] - ref[i, j])))
    # Explicitly verify full-window masking (d0..d5) AND floored e_fut (< 0.75) + bounded k_old coverage in G1!
    n_lt_k1 = sum(1 for d in s_feeds if sum(x["ts"] < d["ts"] for x in s_feeds) < k1)
    n_k1_k3 = sum(1 for d in s_feeds if k1 <= sum(x["ts"] < d["ts"] for x in s_feeds) < k3)
    n_k3_kold = sum(1 for d in s_feeds if k3 <= sum(x["ts"] < d["ts"] for x in s_feeds) < kold)
    n_ge_kold = sum(1 for d in s_feeds if sum(x["ts"] < d["ts"] for x in s_feeds) >= kold)
    n_sub_ef = sum(1 for d in s_feeds if mf <= len([x for x in sorted(s_feeds, key=lambda z: (z["ts"], z["gid"])) if x["ts"] > d["ts"] and x["ts"] <= d["ts"] + dtm][:kf]) < int(ef_floor * kf))
    assert n_lt_k1 >= 2 and n_k1_k3 >= 2 and n_k3_kold >= 2 and n_ge_kold >= 5 and n_sub_ef >= 2
    assert max_diff < 1e-5, f"Oracle mismatch: {max_diff}"
    # Also verify compute_psi does NOT silently return 0 on >90%-zero continuous vectors!
    z_a = np.zeros(10_000, dtype=np.float32); z_a[:500] = np.linspace(0.5, 2.0, 500)
    z_b = np.zeros(10_000, dtype=np.float32); z_b[:800] = np.linspace(1.0, 4.0, 800)
    assert compute_psi(z_a, z_b) > 0.01, "compute_psi silently returned ~0 on >90%-zero continuous shift!"
    log(f"  [PASS] G1: Pure-Feed + Cross-User Numba vs Oracle exact (max_diff={max_diff:.2e}, k_stages={n_lt_k1}/{n_k1_k3}/{n_k3_kold}/{n_ge_kold}, floored_ef={n_sub_ef}f, true_PSI_nz OK)")

    # Gate 2: Zero future leak in Group A + Zero same-user leak across ALL cols!
    q_idx = [f for f in range(ns) if s_feeds[f]["uid"] != 0 and sum(d["ts"] < s_feeds[f]["ts"] for d in s_feeds) >= kold + 1][0]
    tq0 = s_feeds[q_idx]["ts"]; uq0 = s_feeds[q_idx]["uid"]
    pert_fut = []
    for d in s_feeds:
        d2 = dict(d)
        if d["ts"] >= tq0 and d["gid"] != s_feeds[q_idx]["gid"]:
            d2["h"] = [(it, 9, 2, 0) for it in range(1, 12)]
            d2["c"] = [(it, 1, 0.99, 0) for it in range(1, 12)]
        pert_fut.append(d2)
    idx_pf = to_idx(pert_fut); out_pf = out.copy()
    _query_cross_user_kernel(
        q_c_off, q_c_item, q_ts, q_uid, q_gid,
        idx_pf.s_ts, idx_pf.h_u, idx_pf.h_ptr, idx_pf.h_rank, idx_pf.h_uid, idx_pf.h_gid, idx_pf.h_fl,
        idx_pf.c_u, idx_pf.c_ptr, idx_pf.c_rank, idx_pf.c_uid, idx_pf.c_gid,
        idx_pf.s_ts, idx_pf.h_u, idx_pf.h_ptr, idx_pf.h_rank, idx_pf.h_uid, idx_pf.h_gid, idx_pf.h_fl,
        idx_pf.c_u, idx_pf.c_ptr, idx_pf.c_rank, idx_pf.c_uid, idx_pf.c_gid,
        True, mu[0], mu[1], mu[2], mu[3], k1, k3, kold, kf, mf, ef_floor, dtm, tpd, out_pf,
    )
    a0, b0 = int(q_c_off[q_idx]), int(q_c_off[q_idx + 1])
    diff_fut_A = float(np.nanmax(np.abs(np.nan_to_num(out[a0:b0, GROUP_A_IDX], nan=-999.0) - np.nan_to_num(out_pf[a0:b0, GROUP_A_IDX], nan=-999.0))))
    assert diff_fut_A == 0.0

    pert_su = []
    for d in s_feeds:
        d2 = dict(d)
        if d["uid"] == uq0:
            d2["h"] = [(it, 9, 2, 0) for it in range(1, 12)]
            d2["c"] = [(it, 1, 0.99, 0) for it in range(1, 12)]
        pert_su.append(d2)
    idx_su = to_idx(pert_su); out_su = out.copy()
    _query_cross_user_kernel(
        q_c_off, q_c_item, q_ts, q_uid, q_gid,
        idx_su.s_ts, idx_su.h_u, idx_su.h_ptr, idx_su.h_rank, idx_su.h_uid, idx_su.h_gid, idx_su.h_fl,
        idx_su.c_u, idx_su.c_ptr, idx_su.c_rank, idx_su.c_uid, idx_su.c_gid,
        idx_su.s_ts, idx_su.h_u, idx_su.h_ptr, idx_su.h_rank, idx_su.h_uid, idx_su.h_gid, idx_su.h_fl,
        idx_su.c_u, idx_su.c_ptr, idx_su.c_rank, idx_su.c_uid, idx_su.c_gid,
        True, mu[0], mu[1], mu[2], mu[3], k1, k3, kold, kf, mf, ef_floor, dtm, tpd, out_su,
    )
    diff_su_all = float(np.nanmax(np.abs(np.nan_to_num(out[a0:b0, :], nan=-999.0) - np.nan_to_num(out_su[a0:b0, :], nan=-999.0))))
    assert diff_su_all == 0.0
    log(f"  [PASS] G2: Strict Causality & Same-User Exclusion (fut_leak_A={diff_fut_A:.1e}, same_user_leak_ALL={diff_su_all:.1e})")

    # Gate 3 & 4: Regime isolation + live cross-import of ALL 3 consumers (TabM-PLR v2, Stage-1.5 GBDT, RankerV4 v1.4)!
    tmp = tempfile.mkdtemp(prefix="test_lf13_")
    try:
        vG = out.astype(np.float16)
        vP = vG.copy(); vP[:, GROUP_C_IDX] = np.nan
        vPr = vG.copy(); vPr[:, GROUP_C_IDX] = vG[:, GROUP_C_IDX] * np.float16(0.5)
        for fn, arr in (("train.npy", vG), ("val_G.npy", vG), ("val_PrealOLD.npy", vPr), ("val_P.npy", vP), ("test.npy", vG)):
            np.save(os.path.join(tmp, fn), arr)
        with open(os.path.join(tmp, "names.json"), "w", encoding="utf-8") as fp:
            json.dump(COL_NAMES, fp, indent=2)
        with open(os.path.join(tmp, "meta.json"), "w", encoding="utf-8") as fp:
            json.dump({"version": VERSION, "cols": COL_NAMES, "group_a_cols": GROUP_A_COLS, "group_c_cols": GROUP_C_COLS, "group_c": GROUP_C_COLS}, fp, indent=2)
        assert np.all(np.isnan(np.load(os.path.join(tmp, "val_P.npy"))[:, GROUP_C_IDX]))
        assert np.array_equal(np.nan_to_num(vG[:, GROUP_A_IDX], nan=-1e4), np.nan_to_num(vP[:, GROUP_A_IDX], nan=-1e4))
        log("  [PASS] G3: val_G / val_PrealOLD / val_P regime isolation contract exact")

        here = os.path.dirname(os.path.abspath(__file__))
        verified_consumers: List[str] = []

        # Consumer 1: TabM-PLR v2
        if os.path.isfile(os.path.join(here, "train_streamB_tabm_plr_v2.py")):
            if here not in sys.path:
                sys.path.insert(0, here)
            import train_streamB_tabm_plr_v2 as tv2
            for st in ("train", "val_G", "val_PrealOLD", "val_P", "test"):
                p_res, c_res, mf5 = tv2._resolve_extra_fullrow_dir(tmp, st)
                assert os.path.isfile(p_res) and c_res == COL_NAMES
                f5_det = [nm for nm in c_res if tv2.is_active_f5n_col(nm, extra_f5n_cols=mf5)]
                assert f5_det == GROUP_C_COLS, f"TabM Group-C mismatch: {f5_det} != {GROUP_C_COLS}"
            verified_consumers.append("TabM-PLR-v2")

        # Consumer 2: Stage-1.5 GBDT
        if os.path.isfile(os.path.join(here, "train_stage15_rf1_stack_gbdt.py")):
            if here not in sys.path:
                sys.path.insert(0, here)
            import train_stage15_rf1_stack_gbdt as s15
            class _DummyS:
                def __init__(self, m_arr):
                    self.M = np.asarray(m_arr, dtype=np.int32)
                    self.n = len(self.M)
                    self.c_off = np.zeros(self.n + 1, dtype=np.int64)
                    np.cumsum(self.M, out=self.c_off[1:])
            ds = _DummyS([len(d["c"]) for d in s_feeds])
            for sp_nm, rg_nm, c_fids in (("train", "G", np.arange(ns, dtype=np.int64)), ("val", "G", None), ("val", "Preal", None), ("val", "P", None), ("test", "G", None)):
                arr_s, nms_s = s15.load_extra_dir_for_split(tmp, sp_nm, rg_nm, ds, common_fids=c_fids)
                assert nms_s == COL_NAMES and arr_s.shape == (len(q_c_item), N_COLS)
            f5_s15 = [nm for nm in COL_NAMES if s15.is_f5n_col(nm)]
            assert f5_s15 == GROUP_C_COLS, f"Stage1.5 Group-C mismatch: {f5_s15}"
            verified_consumers.append("Stage-1.5-GBDT")

        # Consumer 3: RankerV4 v1.4
        rv4_dir = os.path.join(os.path.dirname(here), "ranker_v4")
        if os.path.isfile(os.path.join(rv4_dir, "train_ranker_v4_full.py")):
            if rv4_dir not in sys.path:
                sys.path.insert(0, rv4_dir)
            import train_ranker_v4_full as rv4
            st_rv4 = rv4.RowFeatDirStore(tmp)
            assert st_rv4.names == COL_NAMES and st_rv4.dim == N_COLS
            for sp_nm, rg_nm in (("train", "G"), ("val", "G"), ("val", "L"), ("val", "Preal"), ("val", "P"), ("test", "G")):
                p_rv4 = st_rv4._resolve_file(sp_nm, rg_nm)
                assert p_rv4 is not None and os.path.isfile(p_rv4), f"RankerV4 missing {sp_nm}/{rg_nm}"
            f5_rv4 = [nm for nm in COL_NAMES if rv4.is_f5n_col(nm)]
            assert f5_rv4 == GROUP_C_COLS, f"RankerV4 Group-C mismatch: {f5_rv4}"
            assert not any(rv4.AUX_COL_RE.search(nm) or rv4.AUX_GROUP_B_RE.search(nm) for nm in COL_NAMES)
            assert not any(rv4.EXTRA_CAUS_COL_RE.search(nm) for nm in COL_NAMES)
            assert not any(nm in rv4.BANNED_COLS or rv4.CAL_FORBIDDEN_RE.search(nm) or rv4.FORBIDDEN_NN_OOF_RE.search(nm) for nm in COL_NAMES)
            verified_consumers.append("RankerV4-v1.4")

        log(f"  [PASS] G4: Live cross-import verified ({len(verified_consumers)} consumers: {', '.join(verified_consumers) or 'standalone'}) — exact {len(GROUP_A_IDX)}A + {len(GROUP_C_IDX)}C!")

        # Gate 5 (v2-clean): Hard FileNotFoundError when train_rand_feeds.npy is missing (ZERO c_pos guessing!)
        class _DummyTrainSplit:
            def __init__(self, d_path: str, n_feeds: int):
                self.d = d_path
                self.n = n_feeds

        # Use an uncommon feed count (n=17) so even if a global 3,151,208-feed file exists on host,
        # missing explicit file raises ValueError/FileNotFoundError instead of falling back to c_pos!
        dummy_tr = _DummyTrainSplit(tmp, 17)
        caught_missing_rf = False
        try:
            detect_train_rand_feeds(dummy_tr, os.path.join(tmp, "nonexistent_rf.npy"))
        except (FileNotFoundError, ValueError):
            caught_missing_rf = True
        assert caught_missing_rf, "G5 FAIL: detect_train_rand_feeds did not fail fast when train_rand_feeds.npy was missing!"
        rf_ok_p = os.path.join(tmp, "valid_rf17.npy")
        np.save(rf_ok_p, np.array([i % 2 == 0 for i in range(17)], dtype=bool))
        rf_loaded = detect_train_rand_feeds(dummy_tr, rf_ok_p)
        assert rf_loaded.shape == (17,) and int(rf_loaded.sum()) == 9
        log("  [PASS] G5: v2-clean hard fail-fast on missing/mismatched train_rand_feeds.npy (zero c_pos guessing!)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log("=== ALL 5/5 SELF-TEST GATES PASS! ===")


# ======================================================================================
# 5. MAIN BUILDER CLI
# ======================================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Build live_fresh_f13_v1 full-row modular sidecar store.")
    ap.add_argument("--self_test", type=int, default=0)
    ap.add_argument("--val_test_only", type=int, default=0, help="1: build val_{G,PrealOLD,P} + test only (30s gate!)")
    ap.add_argument("--eval_fable", type=int, default=0, help="1: run official Rao score-z past D8S4 & D8S4+TABM_V3_RF1FT + COLD")
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--cache_dir", type=str, default="./cache" if os.path.isdir("./cache") else "/workspace/avito/cache")
    ap.add_argument("--raw_dir", type=str, default="./competition" if os.path.isdir("./competition") else "/workspace/avito/competition/competition")
    ap.add_argument("--rand_feeds", type=str, default="")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--chunk_feeds", type=int, default=80_000)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.out_dir:
        raise ValueError("--out_dir is required unless --self_test 1")
    assert_safe_out_dir(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    numba.set_num_threads(int(args.threads))

    log(f"Starting {VERSION} | out_dir={args.out_dir} | cache_dir={args.cache_dir} | threads={args.threads} | val_test_only={args.val_test_only}")
    Str = LocalSplit(args.cache_dir, args.raw_dir, "train")
    Sv = LocalSplit(args.cache_dir, args.raw_dir, "val")
    St = LocalSplit(args.cache_dir, args.raw_dir, "test")

    rf1_mask = detect_train_rand_feeds(Str, args.rand_feeds or None)
    tr_grid = select_stratified_rgrid(Str.col("ts"), Str.col("feed_id"), rf1_mask, TARGET_FEEDS_PER_DAY)
    log(f"Selected 100% rf==1 stratified train sensor grid: {len(tr_grid):,} feeds ({len(tr_grid)/14.0:.1f}/day)")

    gid_tr_off = 0; gid_v_off = Str.n; gid_t_off = Str.n + Sv.n

    log("Streaming train_rgrid, val, test raw sensor arrays ONCE sequentially...")
    raw_tr = extract_split_sensor_raw(Str, tr_grid, gid_tr_off)
    raw_v = extract_split_sensor_raw(Sv, np.arange(Sv.n, dtype=np.int64), gid_v_off)
    raw_t = extract_split_sensor_raw(St, np.arange(St.n, dtype=np.int64), gid_t_off)
    log(f"Streamed sensors: tr={len(raw_tr['ts']):,}f, val={len(raw_v['ts']):,}f, test={len(raw_t['ts']):,}f")

    log("Building train-only SensorIndex (0% val/test touch)...")
    idx_tr = build_sensor_index_from_raw_parts([raw_tr])
    (mu_h_k21, mu_c_k21, mu_h_fut, mu_c_fut), tr_sample = sample_train_and_fit_priors(Str, idx_tr, rf1_mask)
    log(f"Train-fitted EB priors: mu_h_k21={mu_h_k21:.4f}, mu_c_k21={mu_c_k21:.4f}, mu_h_fut={mu_h_fut:.4f}, mu_c_fut={mu_c_fut:.4f}")

    if not args.val_test_only:
        log("Building train.npy (246.7M rows, train-only sensors)...")
        query_split_chunked(
            Str, gid_tr_off, idx_tr, idx_tr,
            mu_h_k21, mu_c_k21, mu_h_fut, mu_c_fut,
            os.path.join(args.out_dir, "train.npy"),
            chunk_feeds=args.chunk_feeds, compute_future=True,
        )
    del idx_tr
    gc.collect()

    log("Building (train_rgrid + val) SensorIndex (0% test touch)...")
    idx_tv = build_sensor_index_from_raw_parts([raw_tr, raw_v])
    log("Building val_PrealOLD.npy (Group A: train+val causal; Group C: val-ONLY future, 0% test)...")
    query_split_chunked(
        Sv, gid_v_off, idx_tv, idx_tv,
        mu_h_k21, mu_c_k21, mu_h_fut, mu_c_fut,
        os.path.join(args.out_dir, "val_PrealOLD.npy"),
        chunk_feeds=args.chunk_feeds, compute_future=True,
    )

    log("Building val_P.npy (Group A: BIT-EXACT val_PrealOLD; Group C: 100% NaN)...")
    vPr = np.load(os.path.join(args.out_dir, "val_PrealOLD.npy"))
    vP = vPr.copy(); vP[:, GROUP_C_IDX] = np.nan
    np.save(os.path.join(args.out_dir, "val_P.npy"), vP)
    del vP

    log("Building (train_rgrid + val + test) SensorIndex...")
    idx_tvt = build_sensor_index_from_raw_parts([raw_tr, raw_v, raw_t])
    del raw_tr, raw_v, raw_t
    gc.collect()
    log("Building val_G.npy (Group A: train+val causal [bit-exact val_PrealOLD]; Group C: val+test future)...")
    query_split_chunked(
        Sv, gid_v_off, idx_tv, idx_tvt,
        mu_h_k21, mu_c_k21, mu_h_fut, mu_c_fut,
        os.path.join(args.out_dir, "val_G.npy"),
        chunk_feeds=args.chunk_feeds, compute_future=True,
    )
    del idx_tv
    gc.collect()

    log("Building test.npy (Group A: train+val+test causal; Group C: test future)...")
    query_split_chunked(
        St, gid_t_off, idx_tvt, idx_tvt,
        mu_h_k21, mu_c_k21, mu_h_fut, mu_c_fut,
        os.path.join(args.out_dir, "test.npy"),
        chunk_feeds=args.chunk_feeds, compute_future=True,
    )
    del idx_tvt
    gc.collect()

    vG = np.load(os.path.join(args.out_dir, "val_G.npy"))
    vP_chk = np.load(os.path.join(args.out_dir, "val_P.npy"))
    assert np.array_equal(np.nan_to_num(vG[:, GROUP_A_IDX], nan=-1e4), np.nan_to_num(vPr[:, GROUP_A_IDX], nan=-1e4)), "Group-A val_G != val_PrealOLD!"
    assert np.array_equal(np.nan_to_num(vG[:, GROUP_A_IDX], nan=-1e4), np.nan_to_num(vP_chk[:, GROUP_A_IDX], nan=-1e4)), "Group-A val_G != val_P!"
    assert np.all(np.isnan(vP_chk[:, GROUP_C_IDX])), "Group-C in val_P not 100% NaN!"
    del vP_chk

    with open(os.path.join(args.out_dir, "names.json"), "w", encoding="utf-8") as fp:
        json.dump(COL_NAMES, fp, indent=2)

    # Hard post-write integrity verification
    expected_mats = [
        ("val_G.npy", int(Sv.c_off[-1])),
        ("val_PrealOLD.npy", int(Sv.c_off[-1])),
        ("val_P.npy", int(Sv.c_off[-1])),
        ("test.npy", int(St.c_off[-1])),
    ]
    if not args.val_test_only:
        expected_mats.insert(0, ("train.npy", int(Str.c_off[-1])))
    assert os.path.isfile(os.path.join(args.out_dir, "names.json")), "Missing names.json!"
    for fn, exp_rows in expected_mats:
        fp_m = os.path.join(args.out_dir, fn)
        assert os.path.isfile(fp_m), f"Missing output file: {fp_m}"
        mm_chk = np.load(fp_m, mmap_mode="r")
        assert mm_chk.shape == (exp_rows, N_COLS), f"Shape mismatch on {fn}: {mm_chk.shape} != {(exp_rows, N_COLS)}"
        assert mm_chk.dtype == np.float16, f"Dtype mismatch on {fn}: {mm_chk.dtype} != float16"
        for r0 in range(0, exp_rows, 5_000_000):
            r1 = min(exp_rows, r0 + 5_000_000)
            assert not np.any(np.isinf(mm_chk[r0:r1])), f"Found +-Inf in {fn}[{r0}:{r1}]!"
        del mm_chk
    log(f"  [PASS] Post-write integrity: {len(expected_mats)} matrices + names.json verified (exact shapes, float16, 0 +-Inf)")

    te = np.load(os.path.join(args.out_dir, "test.npy"))
    dt_te = day_off_msk(St.col("ts"))[St.feed_of_row()]
    psi_rep: Dict[str, Dict[str, float]] = {}
    log("=== FULL PSI AUDIT (tr->vG | vG->te | td0->td2 | td0->td3 | vPr->td3) ===")
    for j, nm in enumerate(COL_NAMES):
        tr_col = tr_sample[:, j].astype(np.float32) if len(tr_sample) else np.zeros(0, dtype=np.float32)
        g_col = vG[:, j].astype(np.float32)
        pr_col = vPr[:, j].astype(np.float32)
        t_col = te[:, j].astype(np.float32)
        psi_tr_vg = compute_psi(tr_col, g_col) if len(tr_col) else -1.0
        psi_vg_te = compute_psi(g_col, t_col)
        psi_vg_d0 = compute_psi(g_col, t_col[dt_te == 0])
        psi_d0_d2 = compute_psi(t_col[dt_te == 0], t_col[dt_te == 2])
        psi_d0_d3 = compute_psi(t_col[dt_te == 0], t_col[dt_te == 3])
        psi_pr_d3 = compute_psi(pr_col, t_col[dt_te == 3])
        psi_rep[nm] = {
            "fin_tr": round(float(np.isfinite(tr_col).mean()), 4) if len(tr_col) else 0.0,
            "fin_valG": round(float(np.isfinite(g_col).mean()), 4),
            "fin_valPr": round(float(np.isfinite(pr_col).mean()), 4),
            "fin_test": round(float(np.isfinite(t_col).mean()), 4),
            "psi_tr_to_vG": psi_tr_vg,
            "psi_vG_to_test": psi_vg_te,
            "psi_vG_to_td0": psi_vg_d0,
            "psi_td0_to_td2": psi_d0_d2,
            "psi_td0_to_td3": psi_d0_d3,
            "psi_vPr_to_td3": psi_pr_d3,
        }
        log(f"  [{j:2d}] {nm:20s} fin tr/vG/te={psi_rep[nm]['fin_tr']:.3f}/{psi_rep[nm]['fin_valG']:.3f}/{psi_rep[nm]['fin_test']:.3f} | PSI tr->vG={psi_tr_vg:.4f} vG->te={psi_vg_te:.4f} d0->d2={psi_d0_d2:.4f} d0->d3={psi_d0_d3:.4f} vPr->d3={psi_pr_d3:.4f}")
    del vG, vPr, te, tr_sample

    fable_rep = run_fable_gate(args.out_dir, args.cache_dir, args.raw_dir) if args.eval_fable else {}

    meta = {
        "version": VERSION,
        "cols": COL_NAMES,
        "n_cols": N_COLS,
        "group_a_cols": GROUP_A_COLS,
        "group_c_cols": GROUP_C_COLS,
        "group_c": GROUP_C_COLS,
        "val_test_only": bool(args.val_test_only),
        "n_train_rgrid_feeds": int(len(tr_grid)),
        "eb_priors_train_only": {
            "mu_h_k21": round(mu_h_k21, 5),
            "mu_c_k21": round(mu_c_k21, 5),
            "mu_h_fut": round(mu_h_fut, 5),
            "mu_c_fut": round(mu_c_fut, 5),
        },
        "psi_audit": psi_rep,
        "fable_rao_gate": fable_rep,
        "files_sha16": {
            fn: sha16_file(os.path.join(args.out_dir, fn))
            for fn in ("train.npy", "val_G.npy", "val_PrealOLD.npy", "val_P.npy", "test.npy", "names.json")
            if os.path.isfile(os.path.join(args.out_dir, fn))
        },
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
    log(f"DONE! Wrote {args.out_dir}/meta.json")


if __name__ == "__main__":
    main()
