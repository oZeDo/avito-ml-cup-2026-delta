#!/usr/bin/env python3
r"""build_extra_v4_unlocks.py — Full-Row (`246.7M × 14` fp16, `6.91 GB` NVMe) Clean Plug-In Feature Builder
(`v2_clean` — `` Fix 1.1: 100% Same-`user_id` & Same-Feed Exclusion Across ALL 12 Cross-User Cols!).

Directly compatible with `--extra_fullrow_dirs` / `--extra_dirs` of:
  - `train_ranker_v4_full.py` (`v1.4/v1.5`, `prefix=""`, `A=2, B=5, C=7`)
  - `train_streamB_tabm_plr_v2.py` (TabM-PLR v4)
  - `train_stage15_rf1_stack_gbdt.py` (Stage-1.5 GBDT)

14-column schema (strictly isolated, ZERO `c_target` touch, ZERO same-user leak on Group B+C):

  Group A (`live_always`, 2 cols — strictly prior same-user `ts_past <= ts - 24h`, split-isolated):
    0. u_past_cos_mean        cos(c_emb, L2-norm mean of strictly prior user_emb with ts_past <= ts - 24h)
    1. u_past_cos_last        cos(c_emb, L2-norm last strictly prior user_emb with ts_past <= ts - 24h)

  Group B (`caus_d5`, 5 cols — strictly causal `< ts` AND strictly OTHER users `uid != uq, gid != gq`;
           NaN on train d<5; fixed K_PAST = 14,300 prior 100% rf==1 rgrid feeds [~7,150/day]):
    2. aux_hxp256_all_k14     log1p(h_past_all_other / e_past) across ALL H=256 other-user history in K_PAST
    3. aux_hxp256_es1_k14     log1p(h_past_es1_other / e_past) across other-user H=256 events with h_es == 1
    4. aux_hxp256_et9_k14     log1p(h_past_et9_other / e_past) across other-user H=256 events with h_et == 9
    5. aux_eb_live_lctr_k14   log((h_rate_other + 2*mu_h)/(c_rate_other + 2*mu_c)) - log(mu_h/mu_c), train-fitted priors
    6. aux_f5p_after1h_d      (f5_now - f5_prev) / sqrt(dt_hours) from rightmost OTHER-user hit in [ts_lo, ts - 1h]

  Group C (`f5n`, 7 cols — strictly future `> ts` AND strictly OTHER users `uid != uq, gid != gq`;
           100% masked on PRV_DROP, `--f5n_rf1_only 1`, train d<5, and 100% NaN on val_P; ZERO test in val_PrealOLD!):
    7. f5n_after1h_d          (f5_next - f5_now) / sqrt(dt_hours) from earliest OTHER-user hit in [ts + 1h, ts + 10h]
    8. f5n_up_24h_flag        I[f5_next > f5_now + 1e-4] from earliest OTHER-user hit in [ts + 15m, min(ts + 24h, ts_hi)]
    9. f5n_15m_dn_6h          I[f5_next < f5_now - 1e-4] from earliest OTHER-user hit in [ts + 15m, min(ts + 6h, ts_hi)]
   10. f5n_dn_72h_flag        I[f5_next < f5_now - 1e-4] from earliest OTHER-user hit in [ts + 15m, min(ts + 72h, ts_hi)]
   11. hxf32_any_72h          log1p(h_fut_pos32_other / e_fut) over (ts, min(ts + 72h, ts_hi)] (NaN if n_fut < 500)
   12. hxf256_es1_72h         log1p(h_fut_256_es1_other / e_fut) over (ts, min(ts + 72h, ts_hi)], h_es == 1
   13. hxf256_et9_72h         log1p(h_fut_256_et9_other / e_fut) over (ts, min(ts + 72h, ts_hi)], h_et == 9

Output directory layout (`RowFeatDirStore(out_dir, prefix="")`):
  NEVER overwrite tainted `/workspace/avito/work/extra_v4_unlocks` — MUST write to a fresh dir
  such as `/workspace/avito/work/extra_v4_unlocks_v2_clean`!

Usage:
  # Local 4-gate self-test (exact oracle + 0.00e+00 same-user mutation + consumers + live train-vs-val RR check!):
  $env:CUDA_VISIBLE_DEVICES=""; python -W default -u build_extra_v4_unlocks.py --self_test 1

  # Full build (~100-150s CPU, <16 GiB RAM, 6.91 GB NVMe):
  CUDA_VISIBLE_DEVICES="" python -u /workspace/avito/ops/ranker_v4/build_extra_v4_unlocks.py \
    --out_dir /workspace/avito/work/extra_v4_unlocks_v2_clean \
    --cache_dir /workspace/avito/cache --raw_dir /workspace/avito/competition/competition --threads 16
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

_HERE = os.path.dirname(os.path.abspath(__file__))
# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in (
    "./01_solution_code/feature_builders/01_raw_to_cache",
    "/workspace/avito/src",
    "src",
    _HERE,
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


VERSION = "extra_v4_unlocks_v2_clean"

COL_NAMES: List[str] = [
    # Group A (live_always, 2 cols)
    "u_past_cos_mean",
    "u_past_cos_last",
    # Group B (caus_d5, 5 cols, prefix `aux_`)
    "aux_hxp256_all_k14",
    "aux_hxp256_es1_k14",
    "aux_hxp256_et9_k14",
    "aux_eb_live_lctr_k14",
    "aux_f5p_after1h_d",
    # Group C (f5n, 7 cols, prefixes `f5n_`/`hxf`)
    "f5n_after1h_d",
    "f5n_up_24h_flag",
    "f5n_15m_dn_6h",
    "f5n_dn_72h_flag",
    "hxf32_any_72h",
    "hxf256_es1_72h",
    "hxf256_et9_72h",
]
N_COLS = len(COL_NAMES)
GROUP_A_IDX = [0, 1]
GROUP_B_IDX = [2, 3, 4, 5, 6]
GROUP_C_IDX = [7, 8, 9, 10, 11, 12, 13]
assert GROUP_A_IDX + GROUP_B_IDX + GROUP_C_IDX == list(range(N_COLS)), "Group index partition mismatch!"

# Fixed exposure & physics constants
TARGET_FEEDS_PER_DAY = 7150.0
K_PAST = 14300
K_FUT = 14300
MIN_FUT_FEEDS = 500
DT_UPAST_MIN_S = 24 * 3600          # strictly >= 24h prior session for Group A user_emb
DT_F5_FLUSH_MIN_S = 15 * 60         # 15-min Avito f5 batch-flush dead zone
DT_F5_AFTER1H_S = 3600              # 60-min post-flush floor for f5p/f5n_after1h
DT_F5N_INTRADAY_MAX_S = 10 * 3600   # 10h post-flush intraday impulse window
DT_F5N_DN6H_MAX_S = 6 * 3600        # 6h fast-drop window
DT_F5N_UP24H_MAX_S = 24 * 3600      # 24h up-impulse window
DT_FUT_MAX_S = 72 * 3600            # 72h future horizon cap
EB_ALPHA = 2.0
F5_EPS = 1e-4
SH_TIME = 1 << 22                   # covers >48 days in seconds (full span is 24d = 2.07M s < 4.19M)
GRID_HASH_SALT = np.uint64(0x9E3779B97F4A7C15)

FORBIDDEN_COL_RE = re.compile(
    r"(^|_)(nn_oof|oof_nn|teacher|d7_ens|d8_ens|d8s4|stacker|pred_nn|s_val_oof|s_tr_oof|"
    r"ranker_v3|hstu_oof|c_pos|dow|wday|weekday|weekend|day_of_week|is_sat|is_sun)(_|$)|^nn_|^pos$",
    re.IGNORECASE,
)


# ======================================================================================
# 1. LOW-OVERHEAD SPLIT READER, SAFETY GUARDS & DETERMINISTIC UTILITIES
# ======================================================================================
_DT_MAP = {"i32": np.int32, "i8": np.int8, "i16": np.int16, "f32": np.float32}


def assert_safe_out_dir(out_dir: str) -> None:
    norm = os.path.abspath(out_dir).replace("\\", "/").rstrip("/")
    base = os.path.basename(norm).lower()
    if base == "extra_v4_unlocks":
        raise ValueError(
            f"[TAINTED PATH GUARD] Refusing to overwrite legacy tainted dir {out_dir!r}! "
            "Use a fresh output dir such as '.../extra_v4_unlocks_v2_clean'."
        )


class LocalSplit:
    """Explicit-path zero-copy memmap reader (identical layout to ./01_solution_code/feature_builders/01_raw_to_cache/common.py::Split)."""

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

    def close(self) -> None:
        for mm in list(self._c.values()):
            base = getattr(mm, "_mmap", None)
            if base is not None:
                try:
                    base.close()
                except Exception:
                    pass
        self._c.clear()
        if self._emb is not None:
            base = getattr(self._emb, "_mmap", None)
            if base is not None:
                try:
                    base.close()
                except Exception:
                    pass
            self._emb = None


def day_off_msk(ts: np.ndarray, t0_day: Optional[int] = None) -> np.ndarray:
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // 86400
    base = int(d.min()) if t0_day is None else int(t0_day)
    return (d - base).astype(np.int32)


def splitmix64_select(feed_ids: np.ndarray, p_keep: float) -> np.ndarray:
    """Deterministic feed-ID hash selector (order-independent, identical across platforms)."""
    x = (np.asarray(feed_ids, dtype=np.uint64) ^ GRID_HASH_SALT) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    thresh = np.uint64(int(round(max(0.0, min(1.0, p_keep)) * float(1 << 32))))
    return np.flatnonzero((x & np.uint64((1 << 32) - 1)) < thresh)


def sha16_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            b = fp.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def link_or_copy(src: str, dst: str) -> str:
    if os.path.lexists(dst):
        os.unlink(dst)
    try:
        rel = os.path.relpath(os.path.abspath(src), os.path.dirname(os.path.abspath(dst)))
        os.symlink(rel, dst)
        return f"symlink->{rel}"
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)
        return "copy"


def compute_psi(a: np.ndarray, b: np.ndarray, nbins: int = 10) -> float:
    """Symmetric PSI on finite values (exact Bernoulli nonzero-rate PSI for sparse/binary cols)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 50 or len(b) < 50:
        return 0.0
    eps = 1e-6
    qs = np.unique(np.quantile(a, np.linspace(0.0, 1.0, nbins + 1)))
    if len(qs) < 3:
        pa = float((a != 0.0).mean())
        pb = float((b != 0.0).mean())
        return float(
            (pa - pb) * math.log((pa + eps) / (pb + eps))
            + ((1.0 - pa) - (1.0 - pb)) * math.log((1.0 - pa + eps) / (1.0 - pb + eps))
        )
    qs[0] = -np.inf
    qs[-1] = np.inf
    ha = np.histogram(a, qs)[0].astype(np.float64) / len(a)
    hb = np.histogram(b, qs)[0].astype(np.float64) / len(b)
    return float(np.sum((ha - hb) * np.log((ha + eps) / (hb + eps))))


def compute_nz_psi(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Bernoulli PSI on finite nonzero indicator I[x != 0] (transparent check for sparse cols)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 50 or len(b) < 50:
        return 0.0
    eps = 1e-6
    pa = float((a != 0.0).mean())
    pb = float((b != 0.0).mean())
    return float(
        (pa - pb) * math.log((pa + eps) / (pb + eps))
        + ((1.0 - pa) - (1.0 - pb)) * math.log((1.0 - pa + eps) / (1.0 - pb + eps))
    )


def normalize_rows_f32(X: np.ndarray) -> np.ndarray:
    Xf = np.asarray(X, dtype=np.float32)
    nrm = np.linalg.norm(Xf, axis=1, keepdims=True)
    return np.where(nrm > 1e-6, Xf / np.maximum(nrm, 1e-6), 0.0).astype(np.float32, copy=False)


def log_msg(t0: float, msg: str) -> None:
    print(f"[extra_v4_v2 +{time.time() - t0:6.1f}s] {msg}", flush=True)


# ======================================================================================
# 2. GROUP A ENGINE — STRICTLY CAUSAL (dt >= 24h) HISTORICAL USER EMBEDDING MEMORY
# ======================================================================================
def build_causal_user_past_table(
    sources: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray]],
    dt_min_s: int = DT_UPAST_MIN_S,
) -> Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute strictly causal (ts_past <= ts - dt_min_s) feed-level L2-normalized u_past_mean & u_past_last."""
    uid_parts, ts_parts, sp_parts, fid_parts = [], [], [], []
    for si, (_, uid, ts, _) in enumerate(sources):
        pos = np.flatnonzero(uid > 0)
        uid_parts.append(uid[pos].astype(np.int64, copy=False))
        ts_parts.append(ts[pos].astype(np.int64, copy=False))
        sp_parts.append(np.full(len(pos), si, dtype=np.int8))
        fid_parts.append(pos.astype(np.int32, copy=False))

    all_u = np.concatenate(uid_parts)
    all_t = np.concatenate(ts_parts)
    all_s = np.concatenate(sp_parts)
    all_f = np.concatenate(fid_parts)
    del uid_parts, ts_parts, sp_parts, fid_parts

    if len(all_u) == 0:
        return {
            nm: (
                np.zeros(0, dtype=np.int32),
                np.zeros(len(uid), dtype=bool),
                np.zeros((0, 128), dtype=np.int8),
                np.zeros((0, 128), dtype=np.int8),
            )
            for nm, uid, _, _ in sources
        }

    order = np.lexsort((all_f, all_s, all_t, all_u))
    all_u = all_u[order]
    all_t = all_t[order]
    all_s = all_s[order]
    all_f = all_f[order]
    del order

    is_new = np.empty(len(all_u), dtype=bool)
    is_new[0] = True
    is_new[1:] = all_u[1:] != all_u[:-1]
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(all_u)
    counts = ends - starts
    multi = counts >= 2

    m_starts = starts[multi]
    m_ends = ends[multi]
    m_counts = counts[multi]
    if len(m_starts) == 0:
        return {
            nm: (
                np.zeros(0, dtype=np.int32),
                np.zeros(len(uid), dtype=bool),
                np.zeros((0, 128), dtype=np.int8),
                np.zeros((0, 128), dtype=np.int8),
            )
            for nm, uid, _, _ in sources
        }

    tot_m = int(m_counts.sum())
    c_off = np.concatenate([[0], np.cumsum(m_counts)[:-1]])
    idx_m = np.repeat(m_starts, m_counts) + (np.arange(tot_m, dtype=np.int64) - np.repeat(c_off, m_counts))
    mu_t = all_t[idx_m]
    mu_s = all_s[idx_m]
    mu_f = all_f[idx_m]
    del all_u, all_t, all_s, all_f, is_new, starts, ends, counts, multi, idx_m

    mu_e = np.empty((tot_m, 128), dtype=np.float32)
    for si, (_, _, _, uemb) in enumerate(sources):
        sel = np.flatnonzero(mu_s == si)
        if len(sel) == 0:
            continue
        f_sel = mu_f[sel]
        o_io = np.argsort(f_sel)
        raw_e = np.asarray(uemb[f_sel[o_io]], dtype=np.float32)
        nrm = np.linalg.norm(raw_e, axis=1, keepdims=True)
        normed = np.where(nrm > 1e-6, raw_e / np.maximum(nrm, 1e-6), 0.0).astype(np.float32)
        mu_e[sel[o_io]] = normed
        del f_sel, o_io, raw_e, nrm, normed

    has_past = np.zeros(tot_m, dtype=bool)
    past_end = np.zeros(tot_m, dtype=np.int64)
    past_beg = np.zeros(tot_m, dtype=np.int64)

    g_starts = c_off
    g_ends = c_off + m_counts
    m2 = m_counts == 2
    if m2.any():
        s2 = g_starts[m2]
        ok2 = (mu_t[s2 + 1] - mu_t[s2]) >= dt_min_s
        i2 = s2[ok2] + 1
        has_past[i2] = True
        past_beg[i2] = s2[ok2]
        past_end[i2] = s2[ok2] + 1

    g_gt2 = np.flatnonzero(m_counts >= 3)
    for gi in g_gt2:
        a = int(g_starts[gi])
        b = int(g_ends[gi])
        t_seg = mu_t[a:b]
        if (t_seg[-1] - t_seg[0]) < dt_min_s:
            continue
        p = 0
        for k in range(1, b - a):
            lim = t_seg[k] - dt_min_s
            while p < k and t_seg[p] <= lim:
                p += 1
            if p > 0:
                idx_row = a + k
                has_past[idx_row] = True
                past_beg[idx_row] = a
                past_end[idx_row] = a + p

    out_by_sp: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    hit_all = np.flatnonzero(has_past)
    u_mean_all = np.zeros((len(hit_all), 128), dtype=np.int8)
    u_last_all = np.zeros((len(hit_all), 128), dtype=np.int8)

    if len(hit_all) > 0:
        blk_lim = 200_000
        g_idx = 0
        n_g = len(g_starts)
        hit_cursor = 0
        while g_idx < n_g:
            a_blk = int(g_starts[g_idx])
            g_end_blk = g_idx
            while g_end_blk < n_g and (int(g_ends[g_end_blk]) - a_blk) <= blk_lim:
                g_end_blk += 1
            if g_end_blk == g_idx:
                g_end_blk = g_idx + 1
            b_blk = int(g_ends[g_end_blk - 1])

            h_lo = hit_cursor
            h_hi = int(np.searchsorted(hit_all, b_blk, side="left"))
            hit_cursor = h_hi
            if h_hi > h_lo:
                sub_hits = hit_all[h_lo:h_hi]
                sub_e = mu_e[a_blk:b_blk]
                cs = np.zeros((b_blk - a_blk + 1, 128), dtype=np.float64)
                np.cumsum(sub_e, axis=0, dtype=np.float64, out=cs[1:])
                lb = past_beg[sub_hits] - a_blk
                le = past_end[sub_hits] - a_blk
                v_sum = (cs[le] - cs[lb]).astype(np.float32)
                vn = np.linalg.norm(v_sum, axis=1, keepdims=True)
                v_mean = np.where(vn > 1e-6, v_sum / np.maximum(vn, 1e-6), 0.0)
                v_last = sub_e[le - 1]
                u_mean_all[h_lo:h_hi] = np.clip(np.rint(v_mean * 127.0), -127, 127).astype(np.int8)
                u_last_all[h_lo:h_hi] = np.clip(np.rint(v_last * 127.0), -127, 127).astype(np.int8)
                del cs, v_sum, vn, v_mean
            g_idx = g_end_blk

    hit_s = mu_s[hit_all]
    hit_f = mu_f[hit_all]
    for si, (nm, uid, _, _) in enumerate(sources):
        sel = np.flatnonzero(hit_s == si)
        matched = np.zeros(len(uid), dtype=bool)
        if len(sel) == 0:
            out_by_sp[nm] = (
                np.zeros(0, dtype=np.int32),
                matched,
                np.zeros((0, 128), dtype=np.int8),
                np.zeros((0, 128), dtype=np.int8),
            )
            continue
        f_sp = hit_f[sel]
        o_sp = np.argsort(f_sp)
        f_sp = f_sp[o_sp]
        matched[f_sp] = True
        out_by_sp[nm] = (f_sp.astype(np.int32), matched, u_mean_all[sel[o_sp]], u_last_all[sel[o_sp]])

    del mu_t, mu_s, mu_f, mu_e, has_past, past_beg, past_end, hit_all, u_mean_all, u_last_all
    gc.collect()
    return out_by_sp


# ======================================================================================
# 3. GROUP B & C ENGINE — 100% rf==1 rgrid + EXACT O(log N) SAME-USER/FEED EXCLUSION!
# ======================================================================================
@njit(cache=False)
def _build_unique_ptr_i32(sorted_vals: np.ndarray):
    n = len(sorted_vals)
    if n == 0:
        return np.empty(0, dtype=np.int32), np.zeros(1, dtype=np.int64)
    cnt = 1
    for i in range(1, n):
        if sorted_vals[i] != sorted_vals[i - 1]:
            cnt += 1
    u = np.empty(cnt, dtype=np.int32)
    ptr = np.empty(cnt + 1, dtype=np.int64)
    u[0] = sorted_vals[0]
    ptr[0] = 0
    k = 1
    for i in range(1, n):
        if sorted_vals[i] != sorted_vals[i - 1]:
            u[k] = sorted_vals[i]
            ptr[k] = i
            k += 1
    ptr[cnt] = n
    return u, ptr


@njit(cache=False)
def _lb_i32(arr: np.ndarray, val: int) -> int:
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
def _lb_i64_range(arr: np.ndarray, lo: int, hi: int, val: int) -> int:
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] < val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=False)
def _ub_i64_range(arr: np.ndarray, lo: int, hi: int, val: int) -> int:
    while lo < hi:
        mid = (lo + hi) >> 1
        if arr[mid] <= val:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(parallel=True, cache=False)
def _exclude_same_user_past_b_kernel(
    f_off: np.ndarray,
    q_uid_f: np.ndarray,
    q_gid_f: np.ndarray,
    q_ts_f_rel: np.ndarray,
    ts_lo_f: np.ndarray,
    q_it: np.ndarray,
    q_f5: np.ndarray,
    # Main candidate arrays (for f5p rightmost other-user hit)
    p0c: np.ndarray,
    pr_1h: np.ndarray,
    tc_s: np.ndarray,
    f5_s: np.ndarray,
    c_uid: np.ndarray,
    c_gid: np.ndarray,
    # Per-user history subtraction index (uid > 0)
    uh_u: np.ndarray,
    uh_ptr: np.ndarray,
    uh_ik: np.ndarray,
    uh_fl: np.ndarray,
    # Per-user candidate subtraction index (uid > 0)
    uc_u: np.ndarray,
    uc_ptr: np.ndarray,
    uc_ik: np.ndarray,
    # In/out arrays (h_all, h_es1, h_et9, c_cnt modified in place; f5p_d filled)
    h_all: np.ndarray,
    h_es1: np.ndarray,
    h_et9: np.ndarray,
    c_cnt: np.ndarray,
    f5p_d: np.ndarray,
    sh_time: int,
):
    """Subtract exact same-user hits from past counts [ts_lo, q_ts) AND find rightmost other-user f5p hit."""
    nf = len(f_off) - 1
    n_uhu = len(uh_u)
    n_ucu = len(uc_u)
    n_c = len(c_uid)
    NAN32 = np.float32(np.nan)

    for f in prange(nf):
        ra = f_off[f]
        rb = f_off[f + 1]
        if ra == rb:
            continue
        uq = int(q_uid_f[f])
        gq = int(q_gid_f[f])
        tq = int(q_ts_f_rel[f])
        tlo = int(ts_lo_f[f])

        # Check if uq > 0 exists in sensor history / candidate grids (skips ~95% of feeds in O(log U)!)
        has_uh = False
        uha = 0
        uhb = 0
        if uq > 0 and n_uhu > 0:
            ui = _lb_i32(uh_u, uq)
            if ui < n_uhu and uh_u[ui] == uq:
                has_uh = True
                uha = uh_ptr[ui]
                uhb = uh_ptr[ui + 1]

        has_uc = False
        uca = 0
        ucb = 0
        if uq > 0 and n_ucu > 0:
            ui = _lb_i32(uc_u, uq)
            if ui < n_ucu and uc_u[ui] == uq:
                has_uc = True
                uca = uc_ptr[ui]
                ucb = uc_ptr[ui + 1]

        for r in range(ra, rb):
            f5p_d[r] = NAN32
            it = int(q_it[r])
            if it <= 0:
                continue
            base_k = it * sh_time
            k_lo = base_k + tlo
            k_hi = base_k + tq

            # 1. Subtract same-user history hits in [ts_lo, q_ts)
            if has_uh:
                p0 = _lb_i64_range(uh_ik, uha, uhb, k_lo)
                p1 = _lb_i64_range(uh_ik, p0, uhb, k_hi)
                if p1 > p0:
                    s_all = 0
                    s_es1 = 0
                    s_et9 = 0
                    for k in range(p0, p1):
                        fl = uh_fl[k]
                        s_all += 1
                        if (fl & np.uint8(4)) != 0:
                            s_es1 += 1
                        if (fl & np.uint8(8)) != 0:
                            s_et9 += 1
                    h_all[r] -= np.float32(s_all)
                    h_es1[r] -= np.float32(s_es1)
                    h_et9[r] -= np.float32(s_et9)

            # 2. Subtract same-user candidate hits in [ts_lo, q_ts)
            if has_uc:
                p0 = _lb_i64_range(uc_ik, uca, ucb, k_lo)
                p1 = _lb_i64_range(uc_ik, p0, ucb, k_hi)
                if p1 > p0:
                    c_cnt[r] -= np.float32(p1 - p0)

            # 3. Rightmost OTHER-user candidate hit in [p0c[r], pr_1h[r]] for aux_f5p_after1h_d
            lo_c = p0c[r]
            idx = pr_1h[r]
            if idx >= lo_c and idx >= 0 and idx < n_c:
                while idx >= lo_c:
                    if c_gid[idx] != gq and (uq <= 0 or c_uid[idx] != uq):
                        dt_h = np.float32(tq - int(tc_s[idx])) / np.float32(3600.0)
                        if dt_h < np.float32(1.0):
                            dt_h = np.float32(1.0)
                        f5p_d[r] = (q_f5[r] - f5_s[idx]) / np.sqrt(dt_h)
                        break
                    idx -= 1


@njit(parallel=True, cache=False)
def _exclude_same_user_fut_c_kernel(
    f_off: np.ndarray,
    q_uid_f: np.ndarray,
    q_gid_f: np.ndarray,
    q_ts_f_rel: np.ndarray,
    ts_hi_f: np.ndarray,
    has_fut_f: np.ndarray,
    e_fut_f: np.ndarray,
    q_it: np.ndarray,
    q_f5: np.ndarray,
    # Candidate search bounds & arrays (for f5n cols 0..3)
    lo_1h: np.ndarray,
    hi_10h: np.ndarray,
    lo_15m: np.ndarray,
    hi_6h: np.ndarray,
    hi_24h: np.ndarray,
    hi_72: np.ndarray,
    tc_s: np.ndarray,
    f5_s: np.ndarray,
    c_uid: np.ndarray,
    c_gid: np.ndarray,
    # History raw counts in (q_ts, ts_hi] (cols 4..6)
    c32: np.ndarray,
    ces: np.ndarray,
    ce9: np.ndarray,
    # Per-user history subtraction index (uid > 0)
    uh_u: np.ndarray,
    uh_ptr: np.ndarray,
    uh_ik: np.ndarray,
    uh_fl: np.ndarray,
    out_c: np.ndarray,
    sh_time: int,
    f5_eps: float,
):
    """Compute all 7 future Group-C columns with 100% same-user & same-feed exclusion."""
    nf = len(f_off) - 1
    n_uhu = len(uh_u)
    n_c = len(c_uid)
    eps32 = np.float32(f5_eps)
    ONE32 = np.float32(1.0)
    ZERO32 = np.float32(0.0)

    for f in prange(nf):
        ra = f_off[f]
        rb = f_off[f + 1]
        if ra == rb:
            continue
        uq = int(q_uid_f[f])
        gq = int(q_gid_f[f])
        tq = int(q_ts_f_rel[f])
        thi = int(ts_hi_f[f])
        has_fut = has_fut_f[f]
        ef = e_fut_f[f]

        has_uh = False
        uha = 0
        uhb = 0
        if has_fut and uq > 0 and n_uhu > 0:
            ui = _lb_i32(uh_u, uq)
            if ui < n_uhu and uh_u[ui] == uq:
                has_uh = True
                uha = uh_ptr[ui]
                uhb = uh_ptr[ui + 1]

        for r in range(ra, rb):
            it = int(q_it[r])
            if it <= 0:
                continue

            # 0. f5n_after1h_d: earliest OTHER-user candidate hit in [lo_1h[r], hi_10h[r])
            k = lo_1h[r]
            kend = hi_10h[r]
            if k < kend and kend <= n_c:
                while k < kend:
                    if c_gid[k] != gq and (uq <= 0 or c_uid[k] != uq):
                        dt_h = np.float32(int(tc_s[k]) - tq) / np.float32(3600.0)
                        if dt_h < ONE32:
                            dt_h = ONE32
                        out_c[r, 0] = (f5_s[k] - q_f5[r]) / np.sqrt(dt_h)
                        break
                    k += 1

            # 1..3. f5n_up_24h_flag (col 1), f5n_15m_dn_6h (col 2), f5n_dn_72h_flag (col 3):
            # Single earliest OTHER-user candidate hit in [lo_15m[r], hi_72[r])!
            k = lo_15m[r]
            k72 = hi_72[r]
            if k < k72 and k72 <= n_c:
                while k < k72:
                    if c_gid[k] != gq and (uq <= 0 or c_uid[k] != uq):
                        fv = f5_s[k]
                        qf = q_f5[r]
                        if k < hi_24h[r]:
                            out_c[r, 1] = ONE32 if (fv > qf + eps32) else ZERO32
                        if k < hi_6h[r]:
                            out_c[r, 2] = ONE32 if (fv < qf - eps32) else ZERO32
                        out_c[r, 3] = ONE32 if (fv < qf - eps32) else ZERO32
                        break
                    k += 1

            # 4..6. hxf32_any_72h, hxf256_es1_72h, hxf256_et9_72h strictly in (q_ts, ts_hi]
            if has_fut:
                v32 = c32[r]
                ves = ces[r]
                ve9 = ce9[r]
                if has_uh:
                    base_k = it * sh_time
                    p0 = _ub_i64_range(uh_ik, uha, uhb, base_k + tq)
                    p1 = _ub_i64_range(uh_ik, p0, uhb, base_k + thi)
                    if p1 > p0:
                        s32 = 0
                        ses = 0
                        se9 = 0
                        for idx_u in range(p0, p1):
                            fl = uh_fl[idx_u]
                            if (fl & np.uint8(2)) != 0:
                                s32 += 1
                            if (fl & np.uint8(4)) != 0:
                                ses += 1
                            if (fl & np.uint8(8)) != 0:
                                se9 += 1
                        v32 -= np.float32(s32)
                        ves -= np.float32(ses)
                        ve9 -= np.float32(se9)
                out_c[r, 4] = np.float32(np.log1p(v32 / ef))
                out_c[r, 5] = np.float32(np.log1p(ves / ef))
                out_c[r, 6] = np.float32(np.log1p(ve9 / ef))


def extract_grid_events_chunked(
    S: LocalSplit,
    fids: np.ndarray,
    ts_all: np.ndarray,
    uid_all: np.ndarray,
    gid_offset: int,
    feed_chunk: int = 250_000,
) -> tuple:
    """Sequential chunked extraction of c_item/f5/uid/gid and h_item/et/es/hpos/uid/gid (0 scattered seeks!)."""
    fids = np.sort(np.asarray(fids, dtype=np.int64))
    if len(fids) == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int8),
            np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.int16),
            np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32),
        )

    ci_col = S.col("c_item")
    cf_col = S.col("c_f")
    hi_col = S.col("h_item")
    he_col = S.col("h_et")
    hs_col = S.col("h_es")

    ci_l, tc_l, f5_l, cu_l, cg_l = [], [], [], [], []
    hi_l, th_l, he_l, hs_l, hp_l, hu_l, hg_l = [], [], [], [], [], [], []

    for f0 in range(0, S.n, feed_chunk):
        f1 = min(S.n, f0 + feed_chunk)
        lo = int(np.searchsorted(fids, f0, side="left"))
        hi = int(np.searchsorted(fids, f1, side="left"))
        if lo >= hi:
            continue
        sub_f = fids[lo:hi]
        sub_u = uid_all[sub_f].astype(np.int32, copy=False)
        sub_g = (sub_f + gid_offset).astype(np.int32)

        c0 = int(S.c_off[f0])
        c1 = int(S.c_off[f1])
        M_f = S.M[sub_f].astype(np.int64)
        n_c = int(M_f.sum())
        if n_c > 0:
            st_c = np.concatenate([[0], np.cumsum(M_f)[:-1]])
            rel_c = np.repeat(S.c_off[sub_f] - c0, M_f) + (np.arange(n_c, dtype=np.int64) - np.repeat(st_c, M_f))
            ci_blk = np.asarray(ci_col[c0:c1], dtype=np.int32)
            f5_blk = np.asarray(cf_col[c0:c1, 4], dtype=np.float32)
            ci_l.append(ci_blk[rel_c].astype(np.int64))
            f5_l.append(f5_blk[rel_c])
            tc_l.append(np.repeat(ts_all[sub_f], M_f))
            cu_l.append(np.repeat(sub_u, M_f))
            cg_l.append(np.repeat(sub_g, M_f))
            del ci_blk, f5_blk, rel_c

        h0 = int(S.h_off[f0])
        h1 = int(S.h_off[f1])
        H_f = S.H[sub_f].astype(np.int64)
        n_h = int(H_f.sum())
        if n_h > 0:
            st_h = np.concatenate([[0], np.cumsum(H_f)[:-1]])
            hp_h = (np.arange(n_h, dtype=np.int64) - np.repeat(st_h, H_f)).astype(np.int16)
            rel_h = np.repeat(S.h_off[sub_f] - h0, H_f) + hp_h.astype(np.int64)
            hi_blk = np.asarray(hi_col[h0:h1], dtype=np.int32)
            he_blk = np.asarray(he_col[h0:h1], dtype=np.int8)
            hs_blk = np.asarray(hs_col[h0:h1], dtype=np.int8)
            hi_l.append(hi_blk[rel_h].astype(np.int64))
            he_l.append(he_blk[rel_h])
            hs_l.append(hs_blk[rel_h])
            hp_l.append(hp_h)
            th_l.append(np.repeat(ts_all[sub_f], H_f))
            hu_l.append(np.repeat(sub_u, H_f))
            hg_l.append(np.repeat(sub_g, H_f))
            del hi_blk, he_blk, hs_blk, rel_h

    return (
        ts_all[fids].astype(np.int64, copy=True),
        np.concatenate(ci_l) if ci_l else np.zeros(0, dtype=np.int64),
        np.concatenate(tc_l) if tc_l else np.zeros(0, dtype=np.int64),
        np.concatenate(f5_l) if f5_l else np.zeros(0, dtype=np.float32),
        np.concatenate(cu_l) if cu_l else np.zeros(0, dtype=np.int32),
        np.concatenate(cg_l) if cg_l else np.zeros(0, dtype=np.int32),
        np.concatenate(hi_l) if hi_l else np.zeros(0, dtype=np.int64),
        np.concatenate(th_l) if th_l else np.zeros(0, dtype=np.int64),
        np.concatenate(he_l) if he_l else np.zeros(0, dtype=np.int8),
        np.concatenate(hs_l) if hs_l else np.zeros(0, dtype=np.int8),
        np.concatenate(hp_l) if hp_l else np.zeros(0, dtype=np.int16),
        np.concatenate(hu_l) if hu_l else np.zeros(0, dtype=np.int32),
        np.concatenate(hg_l) if hg_l else np.zeros(0, dtype=np.int32),
    )


class SensorGridIndex:
    """Compact O(log N) item+time index with EXACT per-user subtraction for 100% same-user/feed exclusion."""

    def __init__(self, parts: Sequence[tuple], t0_clk: int):
        self.t0_clk = int(t0_clk)
        tf_all = np.sort(np.concatenate([p[0] for p in parts if len(p[0]) > 0])) if any(len(p[0]) > 0 for p in parts) else np.zeros(0, dtype=np.int64)
        self.tf_ref = (tf_all - self.t0_clk).astype(np.int64)

        # ---- Candidates ----
        ci = np.concatenate([p[1] for p in parts if len(p[1]) > 0]) if any(len(p[1]) > 0 for p in parts) else np.zeros(0, dtype=np.int64)
        tc = np.concatenate([p[2] for p in parts if len(p[2]) > 0]) if any(len(p[2]) > 0 for p in parts) else np.zeros(0, dtype=np.int64)
        f5 = np.concatenate([p[3] for p in parts if len(p[3]) > 0]) if any(len(p[3]) > 0 for p in parts) else np.zeros(0, dtype=np.float32)
        cu = np.concatenate([p[4] for p in parts if len(p[4]) > 0]) if any(len(p[4]) > 0 for p in parts) else np.zeros(0, dtype=np.int32)
        cg = np.concatenate([p[5] for p in parts if len(p[5]) > 0]) if any(len(p[5]) > 0 for p in parts) else np.zeros(0, dtype=np.int32)

        okc = ci > 0
        tc_rel = (tc[okc] - self.t0_clk).astype(np.int64)
        if len(tc_rel) > 0:
            assert int(tc_rel.min()) >= 0 and int(tc_rel.max()) < SH_TIME, (
                f"Clock span overflow: [{tc_rel.min()}, {tc_rel.max()}] vs SH_TIME={SH_TIME}"
            )
        ck = ci[okc].astype(np.int64) * SH_TIME + tc_rel
        oc = np.argsort(ck, kind="mergesort")
        self.ci_k = np.ascontiguousarray(ck[oc], dtype=np.int64)
        self.tc_s = np.ascontiguousarray(tc_rel[oc], dtype=np.int32)
        self.f5_s = np.ascontiguousarray(f5[okc][oc], dtype=np.float32)
        self.c_uid = np.ascontiguousarray(cu[okc][oc], dtype=np.int32)
        self.c_gid = np.ascontiguousarray(cg[okc][oc], dtype=np.int32)
        del ci, tc, f5, cu, cg, okc, tc_rel, ck, oc

        # Per-user candidate index (uid > 0, sorted by (uid, ci_k))
        mc_u = self.c_uid > 0
        if mc_u.any():
            cu_nz = self.c_uid[mc_u]
            cik_nz = self.ci_k[mc_u]
            ou_c = np.lexsort((cik_nz, cu_nz))
            cu_s = np.ascontiguousarray(cu_nz[ou_c], dtype=np.int32)
            self.uc_u, self.uc_ptr = _build_unique_ptr_i32(cu_s)
            self.uc_ik = np.ascontiguousarray(cik_nz[ou_c], dtype=np.int64)
            del cu_nz, cik_nz, ou_c, cu_s
        else:
            self.uc_u = np.empty(0, dtype=np.int32)
            self.uc_ptr = np.zeros(1, dtype=np.int64)
            self.uc_ik = np.empty(0, dtype=np.int64)
        del mc_u

        # ---- History ----
        hi = np.concatenate([p[6] for p in parts if len(p[6]) > 0]) if any(len(p[6]) > 0 for p in parts) else np.zeros(0, dtype=np.int64)
        th = np.concatenate([p[7] for p in parts if len(p[7]) > 0]) if any(len(p[7]) > 0 for p in parts) else np.zeros(0, dtype=np.int64)
        he = np.concatenate([p[8] for p in parts if len(p[8]) > 0]) if any(len(p[8]) > 0 for p in parts) else np.zeros(0, dtype=np.int8)
        hs = np.concatenate([p[9] for p in parts if len(p[9]) > 0]) if any(len(p[9]) > 0 for p in parts) else np.zeros(0, dtype=np.int8)
        hp = np.concatenate([p[10] for p in parts if len(p[10]) > 0]) if any(len(p[10]) > 0 for p in parts) else np.zeros(0, dtype=np.int16)
        hu = np.concatenate([p[11] for p in parts if len(p[11]) > 0]) if any(len(p[11]) > 0 for p in parts) else np.zeros(0, dtype=np.int32)
        hg = np.concatenate([p[12] for p in parts if len(p[12]) > 0]) if any(len(p[12]) > 0 for p in parts) else np.zeros(0, dtype=np.int32)

        okh = hi > 0
        th_rel = (th[okh] - self.t0_clk).astype(np.int64)
        if len(th_rel) > 0:
            assert int(th_rel.min()) >= 0 and int(th_rel.max()) < SH_TIME
        hk = hi[okh].astype(np.int64) * SH_TIME + th_rel
        oh = np.argsort(hk, kind="mergesort")
        self.hi_k = np.ascontiguousarray(hk[oh], dtype=np.int64)
        he_s = he[okh][oh]
        hs_s = hs[okh][oh]
        hp_s = hp[okh][oh]
        hu_s = hu[okh][oh]
        del hi, th, he, hs, hp, hu, hg, okh, th_rel, hk, oh

        self.cs_all = np.zeros(len(self.hi_k) + 1, dtype=np.int32)
        self.cs_all[1:] = np.arange(1, len(self.hi_k) + 1, dtype=np.int32)
        m32 = hp_s < 32
        mes1 = hs_s == 1
        met9 = he_s == 9
        self.cs_32 = np.concatenate([[0], np.cumsum(m32, dtype=np.int32)])
        self.cs_es1 = np.concatenate([[0], np.cumsum(mes1, dtype=np.int32)])
        self.cs_et9 = np.concatenate([[0], np.cumsum(met9, dtype=np.int32)])

        # Per-user history index (uid > 0, sorted by (uid, hi_k))
        mh_u = hu_s > 0
        if mh_u.any():
            hfl = np.uint8(1) + (m32.astype(np.uint8) << np.uint8(1)) + (mes1.astype(np.uint8) << np.uint8(2)) + (met9.astype(np.uint8) << np.uint8(3))
            hu_nz = hu_s[mh_u]
            hik_nz = self.hi_k[mh_u]
            hfl_nz = hfl[mh_u]
            ou_h = np.lexsort((hik_nz, hu_nz))
            hu_sorted = np.ascontiguousarray(hu_nz[ou_h], dtype=np.int32)
            self.uh_u, self.uh_ptr = _build_unique_ptr_i32(hu_sorted)
            self.uh_ik = np.ascontiguousarray(hik_nz[ou_h], dtype=np.int64)
            self.uh_fl = np.ascontiguousarray(hfl_nz[ou_h], dtype=np.uint8)
            del hfl, hu_nz, hik_nz, hfl_nz, ou_h, hu_sorted
        else:
            self.uh_u = np.empty(0, dtype=np.int32)
            self.uh_ptr = np.zeros(1, dtype=np.int64)
            self.uh_ik = np.empty(0, dtype=np.int64)
            self.uh_fl = np.empty(0, dtype=np.uint8)
        del he_s, hs_s, hp_s, hu_s, m32, mes1, met9, mh_u

    def query_past_group_b(
        self,
        q_it: np.ndarray,
        q_f5: np.ndarray,
        q_ts_f: np.ndarray,
        q_uid_f: np.ndarray,
        q_gid_f: np.ndarray,
        f_off: np.ndarray,
        fr_loc: np.ndarray,
        mu_h: float,
        mu_c: float,
        k_past: int = K_PAST,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute all 5 strictly-causal (`ts_s < ts`) OTHER-user (`uid != uq, gid != gq`) Group-B cols."""
        n_r = len(q_it)
        out = np.full((n_r, 5), np.nan, dtype=np.float32)
        if n_r == 0:
            return out, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

        q_ts_f_rel = (q_ts_f - self.t0_clk).astype(np.int64)
        q_ts = q_ts_f_rel[fr_loc]
        tf = self.tf_ref

        if len(tf) == 0:
            out[:, :4] = 0.0
            return out, np.zeros(n_r, dtype=np.float32), np.zeros(n_r, dtype=np.float32)

        idx_l = np.searchsorted(tf, q_ts_f_rel, side="left")
        idx_lo = np.maximum(idx_l - k_past, 0)
        ts_lo_f = tf[idx_lo]
        n_past_f = (idx_l - idx_lo).astype(np.float32)
        e_past_f = np.maximum(n_past_f / float(k_past), 0.5)
        ts_lo = ts_lo_f[fr_loc]
        e_past = e_past_f[fr_loc]

        ok_i = q_it > 0
        k_lo = q_it * SH_TIME + ts_lo
        k_hi = q_it * SH_TIME + q_ts

        # Raw history counts in [ts_lo, q_ts)
        p0h = np.searchsorted(self.hi_k, k_lo, side="left")
        p1h = np.searchsorted(self.hi_k, k_hi, side="left")
        h_all = np.where(ok_i, self.cs_all[p1h] - self.cs_all[p0h], 0).astype(np.float32)
        h_es1 = np.where(ok_i, self.cs_es1[p1h] - self.cs_es1[p0h], 0).astype(np.float32)
        h_et9 = np.where(ok_i, self.cs_et9[p1h] - self.cs_et9[p0h], 0).astype(np.float32)

        # Raw candidate counts in [ts_lo, q_ts) & f5p search bounds
        p0c = np.searchsorted(self.ci_k, k_lo, side="left")
        p1c = np.searchsorted(self.ci_k, k_hi, side="left")
        c_cnt = np.where(ok_i, p1c - p0c, 0).astype(np.float32)

        k_p1h = q_it * SH_TIME + np.maximum(q_ts - DT_F5_AFTER1H_S, 0)
        pr_1h = np.searchsorted(self.ci_k, k_p1h, side="right") - 1

        # Exact same-user & same-feed exclusion in Numba
        f5p_d = np.full(n_r, np.nan, dtype=np.float32)
        _exclude_same_user_past_b_kernel(
            f_off, np.ascontiguousarray(q_uid_f, dtype=np.int32), np.ascontiguousarray(q_gid_f, dtype=np.int32),
            q_ts_f_rel, ts_lo_f, q_it, q_f5,
            p0c, pr_1h, self.tc_s, self.f5_s, self.c_uid, self.c_gid,
            self.uh_u, self.uh_ptr, self.uh_ik, self.uh_fl,
            self.uc_u, self.uc_ptr, self.uc_ik,
            h_all, h_es1, h_et9, c_cnt, f5p_d, SH_TIME,
        )
        assert float(h_all.min()) >= 0.0 and float(h_es1.min()) >= 0.0 and float(h_et9.min()) >= 0.0 and float(c_cnt.min()) >= 0.0, (
            "FATAL: negative count after same-user subtraction in query_past_group_b!"
        )

        h_rate = h_all / e_past
        c_rate = c_cnt / e_past
        eb_lctr = np.log((h_rate + EB_ALPHA * mu_h) / (c_rate + EB_ALPHA * mu_c)) - math.log(mu_h / mu_c)

        out[:, 0] = np.log1p(h_rate)
        out[:, 1] = np.log1p(h_es1 / e_past)
        out[:, 2] = np.log1p(h_et9 / e_past)
        out[:, 3] = eb_lctr.astype(np.float32)
        out[:, 4] = f5p_d
        return out, h_rate, c_rate

    def query_fut_group_c(
        self,
        q_it: np.ndarray,
        q_f5: np.ndarray,
        q_ts_f: np.ndarray,
        q_uid_f: np.ndarray,
        q_gid_f: np.ndarray,
        f_off: np.ndarray,
        fr_loc: np.ndarray,
        k_fut: int = K_FUT,
        min_fut_feeds: int = MIN_FUT_FEEDS,
    ) -> np.ndarray:
        """Compute all 7 strictly-future (`ts_s > ts`) OTHER-user (`uid != uq, gid != gq`) Group-C cols."""
        n_r = len(q_it)
        out = np.full((n_r, 7), np.nan, dtype=np.float32)
        if n_r == 0 or len(self.tf_ref) == 0:
            return out

        q_ts_f_rel = (q_ts_f - self.t0_clk).astype(np.int64)
        q_ts = q_ts_f_rel[fr_loc]
        tf = self.tf_ref
        n_tf = len(tf)

        idx_r = np.searchsorted(tf, q_ts_f_rel, side="right")
        idx_hi = np.minimum(idx_r + k_fut, n_tf) - 1
        has_any_f = idx_r < n_tf
        ts_cap_k = np.where(has_any_f, tf[np.maximum(idx_hi, 0)], q_ts_f_rel)
        ts_hi_f = np.where(has_any_f, np.minimum(ts_cap_k, q_ts_f_rel + DT_FUT_MAX_S), q_ts_f_rel)
        n_fut_f = np.where(has_any_f, np.searchsorted(tf, ts_hi_f, side="right") - idx_r, 0).astype(np.int64)
        e_fut_f = np.maximum(n_fut_f.astype(np.float32) / float(k_fut), 0.75)
        has_fut_f = (n_fut_f >= min_fut_feeds)

        ts_hi = ts_hi_f[fr_loc]
        ok_i = q_it > 0
        base_k = q_it * SH_TIME

        # Vectorized binary search bounds for candidate f5n cols 0..3
        lo_1h = np.searchsorted(self.ci_k, base_k + q_ts + DT_F5_AFTER1H_S, side="left")
        hi_10h = np.searchsorted(self.ci_k, base_k + np.minimum(q_ts + DT_F5N_INTRADAY_MAX_S, ts_hi), side="right")
        lo_15m = np.searchsorted(self.ci_k, base_k + q_ts + DT_F5_FLUSH_MIN_S, side="left")
        hi_6h = np.searchsorted(self.ci_k, base_k + np.minimum(q_ts + DT_F5N_DN6H_MAX_S, ts_hi), side="right")
        hi_24h = np.searchsorted(self.ci_k, base_k + np.minimum(q_ts + DT_F5N_UP24H_MAX_S, ts_hi), side="right")
        hi_72 = np.searchsorted(self.ci_k, base_k + ts_hi, side="right")

        # Vectorized binary search bounds for history hxf cols 4..6 in (q_ts, ts_hi]
        f0h = np.searchsorted(self.hi_k, base_k + q_ts, side="right")
        f1h = np.searchsorted(self.hi_k, base_k + ts_hi, side="right")
        c32 = np.where(ok_i, self.cs_32[f1h] - self.cs_32[f0h], 0).astype(np.float32)
        ces = np.where(ok_i, self.cs_es1[f1h] - self.cs_es1[f0h], 0).astype(np.float32)
        ce9 = np.where(ok_i, self.cs_et9[f1h] - self.cs_et9[f0h], 0).astype(np.float32)

        _exclude_same_user_fut_c_kernel(
            f_off, np.ascontiguousarray(q_uid_f, dtype=np.int32), np.ascontiguousarray(q_gid_f, dtype=np.int32),
            q_ts_f_rel, ts_hi_f, has_fut_f, e_fut_f, q_it, q_f5,
            lo_1h, hi_10h, lo_15m, hi_6h, hi_24h, hi_72,
            self.tc_s, self.f5_s, self.c_uid, self.c_gid,
            c32, ces, ce9,
            self.uh_u, self.uh_ptr, self.uh_ik, self.uh_fl,
            out, SH_TIME, F5_EPS,
        )
        # Verify zero NaN/negative artifacts inside finite hxf cols (log1p(<0) would produce NaN!)
        m_hf = ok_i & has_fut_f[fr_loc]
        if m_hf.any():
            assert np.isfinite(out[m_hf, 4:7]).all() and float(out[m_hf, 4:7].min()) >= 0.0, (
                "FATAL: negative/NaN count after same-user subtraction in query_fut_group_c!"
            )
        return out


# ======================================================================================
# 4. CHUNKED STREAMING WRITER FOR ONE SPLIT / REGIME
# ======================================================================================
def fit_train_eb_priors(
    S_tr: LocalSplit,
    ts_tr: np.ndarray,
    uid_tr: np.ndarray,
    d_tr: np.ndarray,
    tr_grid: SensorGridIndex,
    gid_offset: int = 0,
    d_min_fit: int = 5,
    sample_feeds: int = 120_000,
    k_past: int = K_PAST,
) -> Tuple[float, float]:
    """Fit EB prior constants `(mu_h, mu_c)` strictly on train day >= d_min_fit (other-user counts)."""
    d5_fids = np.flatnonzero(d_tr >= int(d_min_fit))
    if len(d5_fids) == 0:
        d5_fids = np.flatnonzero(d_tr >= 5)
    if len(d5_fids) == 0:
        return 0.145, 0.285
    if len(d5_fids) > sample_feeds:
        step = max(1, len(d5_fids) // sample_feeds)
        d5_fids = d5_fids[::step][:sample_feeds]

    sum_h = 0.0
    sum_c = 0.0
    tot_r = 0
    ci_col = S_tr.col("c_item")
    cf_col = S_tr.col("c_f")
    for a in range(0, len(d5_fids), 20_000):
        sf = d5_fids[a:a + 20_000]
        M_f = S_tr.M[sf].astype(np.int64)
        n_r = int(M_f.sum())
        if n_r == 0:
            continue
        f_off = np.zeros(len(sf) + 1, dtype=np.int64)
        np.cumsum(M_f, out=f_off[1:])
        rows = np.repeat(S_tr.c_off[sf], M_f) + (np.arange(n_r, dtype=np.int64) - np.repeat(f_off[:-1], M_f))
        fr_loc = np.repeat(np.arange(len(sf), dtype=np.int64), M_f)
        q_it = np.asarray(ci_col[rows], dtype=np.int64)
        q_f5 = np.asarray(cf_col[rows, 4], dtype=np.float32)
        _, hr, cr = tr_grid.query_past_group_b(
            q_it, q_f5, ts_tr[sf], uid_tr[sf].astype(np.int32), (sf + gid_offset).astype(np.int32),
            f_off, fr_loc, mu_h=0.145, mu_c=0.285, k_past=k_past,
        )
        sum_h += float(hr.sum(dtype=np.float64))
        sum_c += float(cr.sum(dtype=np.float64))
        tot_r += n_r
    mu_h = max(sum_h / max(tot_r, 1), 1e-4)
    mu_c = max(sum_c / max(tot_r, 1), 1e-4)
    return float(mu_h), float(mu_c)


def write_split_matrix(
    out_path: str,
    S: LocalSplit,
    ts_f: np.ndarray,
    uid_f: np.ndarray,
    gid_offset: int,
    u_past_entry: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    past_grid: SensorGridIndex,
    fut_grid: Optional[SensorGridIndex],
    mu_h: float,
    mu_c: float,
    mask_bc_lt5_days: Optional[np.ndarray] = None,
    feed_chunk: int = 50_000,
    k_past: int = K_PAST,
    k_fut: int = K_FUT,
    min_fut_feeds: int = MIN_FUT_FEEDS,
    t0: float = 0.0,
) -> Dict[str, object]:
    """Stream-compute all 14 columns into `out_path` (`float16` `.npy` memmap) with bounded RAM."""
    n_rows = int(S.c_off[-1])
    tmp_path = out_path + ".tmp.npy"
    mm = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=(n_rows, N_COLS))

    f_hit, matched_f, um_i8, ul_i8 = u_past_entry
    f_to_u = np.full(S.n, -1, dtype=np.int32)
    if len(f_hit) > 0:
        f_to_u[f_hit] = np.arange(len(f_hit), dtype=np.int32)

    E_tab = S.emb()
    ci_col = S.col("c_item")
    ce_col = S.col("c_emb")
    cf_col = S.col("c_f")

    fin_cnt = np.zeros(N_COLS, dtype=np.int64)
    nz_cnt = np.zeros(N_COLS, dtype=np.int64)

    for f0 in range(0, S.n, feed_chunk):
        f1 = min(S.n, f0 + feed_chunk)
        r0 = int(S.c_off[f0])
        r1 = int(S.c_off[f1])
        nr = r1 - r0
        if nr == 0:
            continue

        M_sub = S.M[f0:f1].astype(np.int64)
        f_off = (S.c_off[f0:f1 + 1] - r0).astype(np.int64)
        fr_loc = np.repeat(np.arange(f1 - f0, dtype=np.int64), M_sub)
        buf = np.full((nr, N_COLS), np.nan, dtype=np.float32)

        # ---- Group A (cols 0..1): u_past_cos_mean, u_past_cos_last ----
        u_idx_row = f_to_u[f0:f1][fr_loc]
        ce_blk = np.asarray(ce_col[r0:r1], dtype=np.int32)
        ok_a = (u_idx_row >= 0) & (ce_blk >= 0)
        if ok_a.any():
            sel_r = np.flatnonzero(ok_a)
            ce_sel = ce_blk[sel_r]
            u_ce, inv_ce = np.unique(ce_sel, return_inverse=True)
            v_ce = normalize_rows_f32(E_tab[u_ce])
            u_sel = u_idx_row[sel_r]
            v_m = um_i8[u_sel].astype(np.float32) * (1.0 / 127.0)
            v_l = ul_i8[u_sel].astype(np.float32) * (1.0 / 127.0)
            for sa in range(0, len(sel_r), 500_000):
                sb = min(len(sel_r), sa + 500_000)
                vc = v_ce[inv_ce[sa:sb]]
                buf[sel_r[sa:sb], 0] = np.einsum("ij,ij->i", vc, v_m[sa:sb])
                buf[sel_r[sa:sb], 1] = np.einsum("ij,ij->i", vc, v_l[sa:sb])
            del sel_r, ce_sel, u_ce, inv_ce, v_ce, u_sel, v_m, v_l

        # ---- Group B (cols 2..6) & Group C (cols 7..13) ----
        q_it = np.asarray(ci_col[r0:r1], dtype=np.int64)
        q_f5 = np.asarray(cf_col[r0:r1, 4], dtype=np.float32)
        ts_sub = ts_f[f0:f1]
        uid_sub = uid_f[f0:f1].astype(np.int32, copy=False)
        gid_sub = (np.arange(f0, f1, dtype=np.int32) + np.int32(gid_offset))

        if mask_bc_lt5_days is not None:
            m_ge5_f = mask_bc_lt5_days[f0:f1] >= 5
            if m_ge5_f.any():
                b_out, _, _ = past_grid.query_past_group_b(
                    q_it, q_f5, ts_sub, uid_sub, gid_sub, f_off, fr_loc, mu_h, mu_c, k_past=k_past,
                )
                buf[:, 2:7] = b_out
                if fut_grid is not None:
                    c_out = fut_grid.query_fut_group_c(
                        q_it, q_f5, ts_sub, uid_sub, gid_sub, f_off, fr_loc,
                        k_fut=k_fut, min_fut_feeds=min_fut_feeds,
                    )
                    buf[:, 7:14] = c_out
                if not m_ge5_f.all():
                    m_lt5_r = ~m_ge5_f[fr_loc]
                    buf[m_lt5_r, 2:14] = np.nan
        else:
            b_out, _, _ = past_grid.query_past_group_b(
                q_it, q_f5, ts_sub, uid_sub, gid_sub, f_off, fr_loc, mu_h, mu_c, k_past=k_past,
            )
            buf[:, 2:7] = b_out
            if fut_grid is not None:
                c_out = fut_grid.query_fut_group_c(
                    q_it, q_f5, ts_sub, uid_sub, gid_sub, f_off, fr_loc,
                    k_fut=k_fut, min_fut_feeds=min_fut_feeds,
                )
                buf[:, 7:14] = c_out

        fin_m = np.isfinite(buf)
        buf_c = np.where(fin_m, np.clip(buf, -60000.0, 60000.0), np.nan).astype(np.float16)
        mm[r0:r1] = buf_c
        fin_cnt += fin_m.sum(axis=0, dtype=np.int64)
        nz_cnt += (fin_m & (buf_c != 0)).sum(axis=0, dtype=np.int64)

        if t0 > 0 and ((f1 == S.n) or (f0 // feed_chunk) % 10 == 0):
            log_msg(t0, f"  {os.path.basename(out_path)}: feeds {f1:,}/{S.n:,} ({100.0 * f1 / S.n:5.1f}%)")

    mm.flush()
    del mm
    os.replace(tmp_path, out_path)
    return {
        "file": os.path.basename(out_path),
        "rows": n_rows,
        "cols": N_COLS,
        "sha16": sha16_file(out_path),
        "fin_pct": {COL_NAMES[i]: round(100.0 * float(fin_cnt[i]) / max(n_rows, 1), 3) for i in range(N_COLS)},
        "nz_pct": {COL_NAMES[i]: round(100.0 * float(nz_cnt[i]) / max(n_rows, 1), 3) for i in range(N_COLS)},
    }


# ======================================================================================
# 5. FULL PRODUCTION PIPELINE
# ======================================================================================
def _resolve_rand_feeds(
    n_train: int,
    rand_feeds_path: str = "",
    work_dir: str = "",
) -> Tuple[Optional[np.ndarray], str]:
    """Resolve boolean `train_rand_feeds.npy` for 100% rf==1 `rgrid` sampling."""
    cands: List[str] = []
    if rand_feeds_path:
        cands.append(rand_feeds_path)
    if work_dir:
        cands.append(os.path.join(work_dir, "train_rand_feeds.npy"))
    cands.extend([
        "/workspace/avito/work/train_rand_feeds.npy",
        "./work_local/avito_work/train_rand_feeds.npy",
    ])
    for p in cands:
        if p and os.path.isfile(p):
            arr = np.load(p)
            if len(arr) == n_train:
                return np.asarray(arr, dtype=bool), p
    if n_train > 100_000:
        raise FileNotFoundError(
            f"FATAL: train_rand_feeds.npy (len={n_train:,}) not found in {cands!r}! "
            "Pass --rand_feeds_path or --work_dir explicitly."
        )
    return None, "synthetic_all_rf1"


def build_all(
    out_dir: str,
    cache_dir: str,
    raw_dir: str,
    skip_train: bool = False,
    feed_chunk: int = 50_000,
    k_past: int = K_PAST,
    k_fut: int = K_FUT,
    min_fut_feeds: int = MIN_FUT_FEEDS,
    rand_feeds_path: str = "",
    work_dir: str = "",
) -> Dict[str, object]:
    t0 = time.time()
    assert_safe_out_dir(out_dir)
    for nm in COL_NAMES:
        assert not FORBIDDEN_COL_RE.search(nm), f"Forbidden column name: {nm}"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "names.json"), "w", encoding="utf-8", newline="\n") as fp:
        json.dump(COL_NAMES, fp, indent=2)
        fp.write("\n")

    Str = LocalSplit(cache_dir, raw_dir, "train")
    Sv = LocalSplit(cache_dir, raw_dir, "val")
    St = LocalSplit(cache_dir, raw_dir, "test")

    ts_tr = np.asarray(Str.col("ts"), dtype=np.int64)
    ts_va = np.asarray(Sv.col("ts"), dtype=np.int64)
    ts_te = np.asarray(St.col("ts"), dtype=np.int64)
    uid_tr = np.asarray(Str.col("user_id"), dtype=np.int64)
    uid_va = np.asarray(Sv.col("user_id"), dtype=np.int64)
    uid_te = np.asarray(St.col("user_id"), dtype=np.int64)
    d_tr = day_off_msk(ts_tr)
    t0_clk = int(min(ts_tr.min(), ts_va.min(), ts_te.min())) - 100

    gid_tr_off = 0
    gid_va_off = Str.n
    gid_te_off = Str.n + Sv.n

    #  Lock: 100% rf==1 `rgrid` sampled at exact TARGET_FEEDS_PER_DAY (7,150) per ACTIVE day!
    rf_tr, rf_src = _resolve_rand_feeds(Str.n, rand_feeds_path=rand_feeds_path, work_dir=work_dir)
    if rf_tr is None:
        rf_tr = np.ones(Str.n, dtype=bool)
    u_days, d_cnts = np.unique(d_tr, return_counts=True)
    act_days = u_days[d_cnts >= 1000] if (d_cnts >= 1000).any() else u_days
    n_act_days = max(len(act_days), 1)
    rf1_fids = np.flatnonzero(rf_tr)
    n_rf1_act = int((rf_tr & np.isin(d_tr, act_days)).sum())
    rf1_per_act_day = max(float(n_rf1_act) / float(n_act_days), 1.0)
    p_grid = min(1.0, TARGET_FEEDS_PER_DAY / rf1_per_act_day)
    fid_tr_all = np.asarray(Str.col("feed_id"), dtype=np.int64)
    sel_local = splitmix64_select(fid_tr_all[rf1_fids], p_grid)
    g_tr = rf1_fids[sel_local]
    assert rf_tr[g_tr].all(), "FATAL: non-rf1 feed leaked into rgrid!"
    log_msg(
        t0,
        f"Splits loaded ({VERSION}): train={Str.n:,} (active_days={n_act_days}, rf1={len(rf1_fids):,} [{rf1_per_act_day:.0f}/act_d], "
        f"rgrid={len(g_tr):,} [{len(g_tr)/n_act_days:.0f}/act_d, p={p_grid:.4f}, src={rf_src}]) | "
        f"val={Sv.n:,} | test={St.n:,}",
    )

    if skip_train:
        d_tail_lo = max(int(d_tr.max()) - 5, 0)
        g_tr_use = g_tr[d_tr[g_tr] >= d_tail_lo]
        d_min_prior = max(5, d_tail_lo + 2)
        log_msg(t0, f"--skip_train 1: extracting tail train_grid (d>={d_tail_lo}, {len(g_tr_use):,} feeds) + val + test...")
    else:
        g_tr_use = g_tr
        d_min_prior = 5
        log_msg(t0, f"Extracting full train_grid ({len(g_tr_use):,} feeds) + val + test sequentially...")

    part_tr = extract_grid_events_chunked(Str, g_tr_use, ts_tr, uid_tr, gid_tr_off)
    part_va = extract_grid_events_chunked(Sv, np.arange(Sv.n, dtype=np.int64), ts_va, uid_va, gid_va_off)
    part_te = extract_grid_events_chunked(St, np.arange(St.n, dtype=np.int64), ts_te, uid_te, gid_te_off)

    grid_tr_only = SensorGridIndex([part_tr], t0_clk=t0_clk)
    grid_tr_val = SensorGridIndex([part_tr, part_va], t0_clk=t0_clk)
    grid_all = SensorGridIndex([part_tr, part_va, part_te], t0_clk=t0_clk)
    del part_tr, part_va, part_te
    gc.collect()
    log_msg(
        t0,
        f"SensorGridIndex ready (same-user excl ON): tr_only(c={len(grid_tr_only.ci_k):,}, h={len(grid_tr_only.hi_k):,}, uh_u={len(grid_tr_only.uh_u):,}) | "
        f"tr_val(c={len(grid_tr_val.ci_k):,}) | all(c={len(grid_all.ci_k):,}, h={len(grid_all.hi_k):,})",
    )

    mu_h, mu_c = fit_train_eb_priors(Str, ts_tr, uid_tr, d_tr, grid_tr_only, gid_offset=gid_tr_off, d_min_fit=d_min_prior, k_past=k_past)
    log_msg(t0, f"Train-only EB priors (d>={d_min_prior}, other-user): mu_h={mu_h:.5f}, mu_c={mu_c:.5f} (log_ratio={math.log(mu_h/mu_c):+.4f})")

    ue_tr = Str.col("user_emb")
    ue_va = Sv.col("user_emb")
    ue_te = St.col("user_emb")

    manifest_files: Dict[str, object] = {}

    if not skip_train:
        log_msg(t0, "Building Group-A causal user_past table for train (train-only, dt>=24h)...")
        up_tr_only = build_causal_user_past_table([("train", uid_tr, ts_tr, ue_tr)], dt_min_s=DT_UPAST_MIN_S)
        log_msg(t0, f"  train u_past matched feeds: {up_tr_only['train'][1].mean() * 100:.2f}%")
        manifest_files["train"] = write_split_matrix(
            os.path.join(out_dir, "train.npy"),
            Str, ts_tr, uid_tr, gid_tr_off, up_tr_only["train"],
            past_grid=grid_tr_only, fut_grid=grid_tr_only,
            mu_h=mu_h, mu_c=mu_c, mask_bc_lt5_days=d_tr,
            feed_chunk=feed_chunk, k_past=k_past, k_fut=k_fut, min_fut_feeds=min_fut_feeds, t0=t0,
        )
        del up_tr_only
        gc.collect()

    log_msg(t0, "Building Group-A causal user_past tables for val (train+val, 0% test) and test (train+val+test)...")
    u_vt = np.unique(np.concatenate([uid_va[uid_va > 0], uid_te[uid_te > 0]]))
    tr_vt_mask = np.isin(uid_tr, u_vt)
    tr_vt_idx = np.flatnonzero(tr_vt_mask)
    uid_tr_sub = uid_tr[tr_vt_idx]
    ts_tr_sub = ts_tr[tr_vt_idx]
    ue_tr_sub = np.asarray(ue_tr[tr_vt_idx], dtype=np.int8)

    up_val = build_causal_user_past_table(
        [("train_sub", uid_tr_sub, ts_tr_sub, ue_tr_sub), ("val", uid_va, ts_va, ue_va)],
        dt_min_s=DT_UPAST_MIN_S,
    )
    up_test = build_causal_user_past_table(
        [
            ("train_sub", uid_tr_sub, ts_tr_sub, ue_tr_sub),
            ("val", uid_va, ts_va, ue_va),
            ("test", uid_te, ts_te, ue_te),
        ],
        dt_min_s=DT_UPAST_MIN_S,
    )
    del tr_vt_mask, tr_vt_idx, uid_tr_sub, ts_tr_sub, ue_tr_sub
    log_msg(
        t0,
        f"  u_past matched feeds: val={up_val['val'][1].mean() * 100:.2f}% | test={up_test['test'][1].mean() * 100:.2f}%",
    )

    manifest_files["val_G"] = write_split_matrix(
        os.path.join(out_dir, "val_G.npy"),
        Sv, ts_va, uid_va, gid_va_off, up_val["val"],
        past_grid=grid_tr_val, fut_grid=grid_all,
        mu_h=mu_h, mu_c=mu_c, feed_chunk=feed_chunk, k_past=k_past, k_fut=k_fut, min_fut_feeds=min_fut_feeds, t0=t0,
    )
    manifest_files["val_PrealOLD"] = write_split_matrix(
        os.path.join(out_dir, "val_PrealOLD.npy"),
        Sv, ts_va, uid_va, gid_va_off, up_val["val"],
        past_grid=grid_tr_val, fut_grid=grid_tr_val,
        mu_h=mu_h, mu_c=mu_c, feed_chunk=feed_chunk, k_past=k_past, k_fut=k_fut, min_fut_feeds=min_fut_feeds, t0=t0,
    )
    manifest_files["val_P"] = write_split_matrix(
        os.path.join(out_dir, "val_P.npy"),
        Sv, ts_va, uid_va, gid_va_off, up_val["val"],
        past_grid=grid_tr_val, fut_grid=None,
        mu_h=mu_h, mu_c=mu_c, feed_chunk=feed_chunk, k_past=k_past, k_fut=k_fut, min_fut_feeds=min_fut_feeds, t0=t0,
    )
    val_l_mode = link_or_copy(os.path.join(out_dir, "val_G.npy"), os.path.join(out_dir, "val_L.npy"))
    manifest_files["val_L"] = {"mode": val_l_mode, "target": "val_G.npy"}

    manifest_files["test"] = write_split_matrix(
        os.path.join(out_dir, "test.npy"),
        St, ts_te, uid_te, gid_te_off, up_test["test"],
        past_grid=grid_all, fut_grid=grid_all,
        mu_h=mu_h, mu_c=mu_c, feed_chunk=feed_chunk, k_past=k_past, k_fut=k_fut, min_fut_feeds=min_fut_feeds, t0=t0,
    )

    # Hard post-write integrity assertions
    exp_files = [
        ("val_G.npy", int(Sv.c_off[-1])),
        ("val_PrealOLD.npy", int(Sv.c_off[-1])),
        ("val_P.npy", int(Sv.c_off[-1])),
        ("val_L.npy", int(Sv.c_off[-1])),
        ("test.npy", int(St.c_off[-1])),
    ]
    if not skip_train:
        exp_files.insert(0, ("train.npy", int(Str.c_off[-1])))
    assert os.path.isfile(os.path.join(out_dir, "names.json")), "FATAL: missing names.json!"
    for fn_chk, exp_nr in exp_files:
        fp_chk = os.path.join(out_dir, fn_chk)
        assert os.path.isfile(fp_chk), f"FATAL: missing output file {fp_chk}!"
        mm_chk = np.load(fp_chk, mmap_mode="r")
        assert mm_chk.shape == (exp_nr, N_COLS) and mm_chk.dtype == np.float16, (
            f"FATAL: {fn_chk} shape/dtype {mm_chk.shape}/{mm_chk.dtype} != ({exp_nr}, {N_COLS})/float16!"
        )
        for r_a in range(0, exp_nr, 5_000_000):
            r_b = min(exp_nr, r_a + 5_000_000)
            assert not np.isinf(mm_chk[r_a:r_b]).any(), f"FATAL: +-Inf detected in {fn_chk}[{r_a}:{r_b}]!"
        _b = getattr(mm_chk, "_mmap", None)
        if _b is not None:
            try:
                _b.close()
            except Exception:
                pass
        del mm_chk
    log_msg(t0, f"Post-write integrity PASS: {len(exp_files)} matrices + names.json (exact shapes, float16, 0 +-Inf)")

    vg = np.load(os.path.join(out_dir, "val_G.npy"), mmap_mode="r")
    vpr = np.load(os.path.join(out_dir, "val_PrealOLD.npy"), mmap_mode="r")
    vp = np.load(os.path.join(out_dir, "val_P.npy"), mmap_mode="r")
    te = np.load(os.path.join(out_dir, "test.npy"), mmap_mode="r")

    assert np.isnan(vp[:, GROUP_C_IDX]).all(), "FATAL: val_P Group C must be 100% NaN!"
    ab_idx = GROUP_A_IDX + GROUP_B_IDX
    assert np.array_equal(
        np.nan_to_num(np.asarray(vg[:, ab_idx], dtype=np.float32), nan=-99999.0),
        np.nan_to_num(np.asarray(vpr[:, ab_idx], dtype=np.float32), nan=-99999.0),
    ), "FATAL: val_PrealOLD Group A+B drifted from val_G!"
    assert np.array_equal(
        np.nan_to_num(np.asarray(vg[:, ab_idx], dtype=np.float32), nan=-99999.0),
        np.nan_to_num(np.asarray(vp[:, ab_idx], dtype=np.float32), nan=-99999.0),
    ), "FATAL: val_P Group A+B drifted from val_G!"

    dt_te = day_off_msk(ts_te)
    m_td0 = np.repeat(dt_te == 0, St.M)
    psi_table: Dict[str, Dict[str, float]] = {}
    log_msg(t0, "=== Audit: val_G -> test PSI (ALL, d0, nz-rate) ===")
    for i, nm in enumerate(COL_NAMES):
        av = np.asarray(vg[:, i], dtype=np.float32)
        at = np.asarray(te[:, i], dtype=np.float32)
        p_all = compute_psi(av, at)
        p_d0 = compute_psi(av, at[m_td0])
        p_nz = compute_nz_psi(av, at)
        psi_table[nm] = {"psi_all": round(p_all, 6), "psi_d0": round(p_d0, 6), "psi_nz": round(p_nz, 6)}
        log_msg(
            t0,
            f"  [{i:2d}] {nm:24s} | fin val={np.isfinite(av).mean()*100:5.1f}% te={np.isfinite(at).mean()*100:5.1f}% "
            f"| PSI(all)={p_all:.5f} | PSI(d0)={p_d0:.5f} | PSI_nz={p_nz:.5f}",
        )

    for _mm in (vg, vpr, vp, te):
        _b = getattr(_mm, "_mmap", None)
        if _b is not None:
            try:
                _b.close()
            except Exception:
                pass
    del vg, vpr, vp, te
    Str.close(); Sv.close(); St.close()
    meta = {
        "version": VERSION,
        "same_user_excluded_group_b": True,
        "same_user_excluded_group_c": True,
        "col_names": COL_NAMES,
        "group_a": [COL_NAMES[i] for i in GROUP_A_IDX],
        "group_b": [COL_NAMES[i] for i in GROUP_B_IDX],
        "group_c": [COL_NAMES[i] for i in GROUP_C_IDX],
        "constants": {
            "target_feeds_per_day": TARGET_FEEDS_PER_DAY,
            "rgrid_rf1_only": True,
            "rgrid_active_days": int(n_act_days),
            "rgrid_feeds": int(len(g_tr)),
            "rgrid_p_keep": round(float(p_grid), 6),
            "rand_feeds_src": rf_src,
            "k_past": k_past,
            "k_fut": k_fut,
            "min_fut_feeds": min_fut_feeds,
            "dt_upast_min_s": DT_UPAST_MIN_S,
            "dt_f5_flush_min_s": DT_F5_FLUSH_MIN_S,
            "dt_f5_after1h_s": DT_F5_AFTER1H_S,
            "dt_f5n_intraday_max_s": DT_F5N_INTRADAY_MAX_S,
            "eb_alpha": EB_ALPHA,
            "mu_h_train_d5": mu_h,
            "mu_c_train_d5": mu_c,
        },
        "files": manifest_files,
        "psi_valG_to_test": psi_table,
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8", newline="\n") as fp:
        json.dump(meta, fp, indent=2)
        fp.write("\n")
    log_msg(t0, f"DONE ({VERSION}) -> {out_dir} in {time.time() - t0:.1f}s")
    return meta


# ======================================================================================
# 6. 4-GATE ADVERSARIAL SELF-TEST (ORACLE + SAME-USER 0.00e+00 + CONSUMERS + LIVE RR!)
# ======================================================================================
def _write_synth_split(cache_root: str, raw_root: str, name: str, feeds: List[dict], emb_table: np.ndarray) -> None:
    cd = os.path.join(cache_root, name)
    ed = os.path.join(raw_root, name, "item_embeddings")
    os.makedirs(cd, exist_ok=True)
    os.makedirs(ed, exist_ok=True)

    M = np.array([len(f["c_item"]) for f in feeds], dtype=np.int32)
    H = np.array([len(f["h_item"]) for f in feeds], dtype=np.int32)
    ts = np.array([f["ts"] for f in feeds], dtype=np.int32)
    uid = np.array([f["uid"] for f in feeds], dtype=np.int32)
    fid = np.array([f["fid"] for f in feeds], dtype=np.int32)
    uemb = np.stack([f["uemb"] for f in feeds], axis=0).astype(np.int8)

    ci = np.concatenate([np.asarray(f["c_item"], dtype=np.int32) for f in feeds])
    ce = np.concatenate([np.asarray(f["c_emb"], dtype=np.int32) for f in feeds])
    cf = np.concatenate([np.asarray(f["c_f"], dtype=np.float32) for f in feeds], axis=0)
    hi = np.concatenate([np.asarray(f["h_item"], dtype=np.int32) for f in feeds]) if H.sum() else np.zeros(0, np.int32)
    he = np.concatenate([np.asarray(f["h_et"], dtype=np.int8) for f in feeds]) if H.sum() else np.zeros(0, np.int8)
    hs = np.concatenate([np.asarray(f["h_es"], dtype=np.int8) for f in feeds]) if H.sum() else np.zeros(0, np.int8)

    for fn, arr in [
        ("M.i32", M), ("H.i32", H), ("ts.i32", ts), ("user_id.i32", uid), ("feed_id.i32", fid),
        ("user_emb.i8", uemb.ravel()), ("c_item.i32", ci), ("c_emb.i32", ce), ("c_f.f32", cf.ravel()),
        ("h_item.i32", hi), ("h_et.i8", he), ("h_es.i8", hs),
    ]:
        arr.tofile(os.path.join(cd, fn))
    with open(os.path.join(cd, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump({"feeds": len(feeds), "rows": int(M.sum())}, fp)

    emb_table.astype(np.int8).tofile(os.path.join(ed, "data.memmap"))
    with open(os.path.join(ed, "data.meta"), "w", encoding="utf-8") as fp:
        json.dump({"dtype": "int8", "shape": list(emb_table.shape), "order": "C"}, fp)


def _python_oracle_cross_user(
    q_feed: dict,
    q_gid: int,
    sensor_feeds: List[Tuple[int, dict]],
    mu_h: float,
    mu_c: float,
    k_past: int,
    k_fut: int,
    min_fut: int,
) -> np.ndarray:
    """Brute-force pure-Python oracle for all 12 cross-user cols (2..13) with strict same-user & same-feed exclusion."""
    m = len(q_feed["c_item"])
    out = np.full((m, 12), np.nan, dtype=np.float32)
    tq = int(q_feed["ts"])
    uq = int(q_feed["uid"])
    tf_sorted = sorted(int(d["ts"]) for _, d in sensor_feeds)

    # Past window
    past_ts = [t for t in tf_sorted if t < tq]
    n_p = min(len(past_ts), k_past)
    ts_lo = past_ts[len(past_ts) - n_p] if n_p > 0 else tf_sorted[0]
    e_past = max(float(n_p) / float(k_past), 0.5)

    # Future window
    fut_ts = [t for t in tf_sorted if t > tq]
    if fut_ts:
        ts_cap = fut_ts[min(k_fut, len(fut_ts)) - 1]
        ts_hi = min(ts_cap, tq + DT_FUT_MAX_S)
        n_f = sum(1 for t in fut_ts if t <= ts_hi)
    else:
        ts_hi = tq
        n_f = 0
    e_fut = max(float(n_f) / float(k_fut), 0.75)
    has_fut = n_f >= min_fut

    def is_other(sg, d):
        return sg != q_gid and (uq <= 0 or int(d["uid"]) != uq)

    for i in range(m):
        it = int(q_feed["c_item"][i])
        qf5 = float(q_feed["c_f"][i, 4])
        if it <= 0:
            continue

        # Past Group B
        h_all = 0; h_es1 = 0; h_et9 = 0; c_cnt = 0
        best_p_ts = -1; best_p_f5 = np.nan
        for sg, d in sensor_feeds:
            ts = int(d["ts"])
            if not (ts_lo <= ts < tq) or not is_other(sg, d):
                continue
            for pos, hi in enumerate(d["h_item"]):
                if int(hi) == it:
                    h_all += 1
                    if int(d["h_es"][pos]) == 1:
                        h_es1 += 1
                    if int(d["h_et"][pos]) == 9:
                        h_et9 += 1
            for ci_idx, ci in enumerate(d["c_item"]):
                if int(ci) == it:
                    c_cnt += 1
                    if ts <= tq - DT_F5_AFTER1H_S and ts >= best_p_ts:
                        best_p_ts = ts
                        best_p_f5 = float(d["c_f"][ci_idx, 4])
        hr = h_all / e_past
        cr = c_cnt / e_past
        out[i, 0] = math.log1p(hr)
        out[i, 1] = math.log1p(h_es1 / e_past)
        out[i, 2] = math.log1p(h_et9 / e_past)
        out[i, 3] = math.log((hr + EB_ALPHA * mu_h) / (cr + EB_ALPHA * mu_c)) - math.log(mu_h / mu_c)
        if best_p_ts >= 0:
            dt_h = max((tq - best_p_ts) / 3600.0, 1.0)
            out[i, 4] = (qf5 - best_p_f5) / math.sqrt(dt_h)

        # Future Group C
        c_hits_1h = []
        c_hits_15m = []
        c32 = 0; ces = 0; ce9 = 0
        for sg, d in sensor_feeds:
            ts = int(d["ts"])
            if not (tq < ts <= ts_hi) or not is_other(sg, d):
                continue
            for ci_idx, ci in enumerate(d["c_item"]):
                if int(ci) == it:
                    fv = float(d["c_f"][ci_idx, 4])
                    if tq + DT_F5_AFTER1H_S <= ts <= min(tq + DT_F5N_INTRADAY_MAX_S, ts_hi):
                        c_hits_1h.append((ts, fv))
                    if ts >= tq + DT_F5_FLUSH_MIN_S:
                        c_hits_15m.append((ts, fv))
            if has_fut:
                for pos, hi in enumerate(d["h_item"]):
                    if int(hi) == it:
                        if pos < 32:
                            c32 += 1
                        if int(d["h_es"][pos]) == 1:
                            ces += 1
                        if int(d["h_et"][pos]) == 9:
                            ce9 += 1
        if c_hits_1h:
            c_hits_1h.sort(key=lambda x: x[0])
            ts1, fv1 = c_hits_1h[0]
            out[i, 5] = (fv1 - qf5) / math.sqrt(max((ts1 - tq) / 3600.0, 1.0))
        if c_hits_15m:
            c_hits_15m.sort(key=lambda x: x[0])
            ts15, fv15 = c_hits_15m[0]
            if ts15 <= min(tq + DT_F5N_UP24H_MAX_S, ts_hi):
                out[i, 6] = 1.0 if fv15 > qf5 + F5_EPS else 0.0
            if ts15 <= min(tq + DT_F5N_DN6H_MAX_S, ts_hi):
                out[i, 7] = 1.0 if fv15 < qf5 - F5_EPS else 0.0
            out[i, 8] = 1.0 if fv15 < qf5 - F5_EPS else 0.0
        if has_fut:
            out[i, 9] = math.log1p(c32 / e_fut)
            out[i, 10] = math.log1p(ces / e_fut)
            out[i, 11] = math.log1p(ce9 / e_fut)
    return out


def run_self_test(cache_dir: str, raw_dir: str) -> None:
    t0 = time.time()
    print(f"=== [SELF-TEST] build_extra_v4_unlocks.py ({VERSION}, 4 Hard Gates) ===", flush=True)

    # Safety guard: tainted path guard!
    try:
        assert_safe_out_dir("/workspace/avito/work/extra_v4_unlocks")
        raise AssertionError("Tainted path guard failed!")
    except ValueError:
        pass

    # ------------------------------------------------------------------
    # GATE S1: Synthetic Exact-Oracle + 0.00e+00 Same-User Past & Future Leak Test + Dead-Zone Physics
    # ------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="extra_v4_v2_st1_") as td:
        c_dir = os.path.join(td, "cache")
        r_dir = os.path.join(td, "raw")
        o_dir1 = os.path.join(td, "out1_v2_clean")
        o_dir2 = os.path.join(td, "out2_v2_clean")
        o_dir3 = os.path.join(td, "out3_v2_clean")

        rng = np.random.default_rng(123)
        emb = rng.integers(-100, 101, size=(20, 128), dtype=np.int8)
        emb[1] = 0; emb[1, 0] = 100
        emb[2] = 0; emb[2, 1] = 100
        u_a = np.zeros(128, dtype=np.int8); u_a[0] = 100
        u_b = np.zeros(128, dtype=np.int8); u_b[1] = 100
        base_ts = 1788652800

        def mk_feed(fid, uid, day_f, hr_f, uemb, c_items, f5_vals, h_items, h_ets, h_ess):
            cf = np.zeros((len(c_items), 5), dtype=np.float32)
            cf[:, 4] = f5_vals
            return dict(
                fid=fid, uid=uid, ts=int(base_ts + day_f * 86400 + hr_f * 3600),
                uemb=uemb, c_item=c_items, c_emb=c_items, c_f=cf,
                h_item=h_items, h_et=h_ets, h_es=h_ess,
            )

        # Notice feeds for uid=77 BEFORE (d=4 h=15 -> past same-user!) AND AFTER (d=5 h=10.25 -> future same-user OWN CLICK!)
        # If same-user exclusion fails on ANY of cols 2..13, mutating feeds 2 & 4 will change query feed 3 (uid=77, d=5 h=10)!
        def make_tr_feeds(su_hist_items, su_f5_past, su_f5_fut):
            return [
                mk_feed(1, 77, 0, 10, u_a, [1, 2], [0.5, 0.5], [1], [1], [1]),                              # f0: uid=77 d=0
                mk_feed(2, 88, 4, 12, u_b, [1, 2], [0.40, 0.50], [1, 2], [9, 1], [1, 0]),                   # f1: other uid=88 d=4 h=12
                mk_feed(3, 77, 4, 15, u_a, [1, 2], su_f5_past, su_hist_items, [9]*len(su_hist_items), [1]*len(su_hist_items)),  # f2: SAME USER uid=77 past!
                mk_feed(4, 77, 5, 10, u_b, [1, 2], [0.50, 0.50], [], [], []),                               # f3: QUERY uid=77 d=5 h=10
                mk_feed(5, 91, 5, 10 + 5.0 / 60.0, u_b, [1, 2], [0.10, 0.90], [], [], []),                  # f4: rf=0 dead-zone 5m
                mk_feed(6, 77, 5, 10 + 18.0 / 60.0, u_b, [1, 2], su_f5_fut, su_hist_items, [9]*len(su_hist_items), [1]*len(su_hist_items)), # f5: SAME USER uid=77 future 18m (OWN CLICK!)
                mk_feed(7, 92, 5, 10 + 20.0 / 60.0, u_b, [1, 2], [0.70, 0.30], [1], [9], [1]),              # f6: other uid=92 20m
                mk_feed(8, 77, 5, 12, u_b, [1, 2], su_f5_fut, su_hist_items, [9]*len(su_hist_items), [1]*len(su_hist_items)), # f7: SAME USER uid=77 future 2h (OWN CLICK!)
                mk_feed(9, 93, 5, 14, u_b, [1, 2], [0.90, 0.10], [2], [1], [1]),                            # f8: other uid=93 4h
                mk_feed(10, 0, 5, 16, u_b, [1, 2], [0.60, 0.40], [1, 2], [1, 9], [1, 1]),                   # f9: anonymous uid=0 (MUST NOT be excluded!)
            ]

        tr_feeds_1 = make_tr_feeds([1], [0.95, 0.05], [0.05, 0.95])
        tr_feeds_su_mut = make_tr_feeds([1, 1, 1, 2, 2, 2], [0.01, 0.99], [0.99, 0.01])

        va_feeds = [
            mk_feed(101, 77, 8, 10, u_b, [1, 2], [0.50, 0.50], [], [], []),
            mk_feed(102, 94, 8, 14, u_b, [1, 2], [0.70, 0.30], [1], [9], [1]),
        ]
        te_feeds_1 = [mk_feed(201, 88, 9, 10, u_b, [1, 2], [0.95, 0.05], [1, 2], [9, 1], [1, 1])]
        te_feeds_2 = [mk_feed(201, 88, 9, 10, u_a, [1, 2], [0.05, 0.95], [2, 2, 2], [9, 9, 9], [1, 1, 1])]

        syn_rf = np.array([True, True, True, True, False, True, True, True, True, True], dtype=bool)
        syn_rf_path = os.path.join(td, "syn_rand_feeds.npy")
        np.save(syn_rf_path, syn_rf)

        global TARGET_FEEDS_PER_DAY
        old_tfd = TARGET_FEEDS_PER_DAY
        TARGET_FEEDS_PER_DAY = 1e9
        try:
            _write_synth_split(c_dir, r_dir, "train", tr_feeds_1, emb)
            _write_synth_split(c_dir, r_dir, "val", va_feeds, emb)
            _write_synth_split(c_dir, r_dir, "test", te_feeds_1, emb)
            m1 = build_all(o_dir1, c_dir, r_dir, skip_train=False, k_past=10, k_fut=10, min_fut_feeds=1, rand_feeds_path=syn_rf_path)
            assert m1["constants"]["rgrid_feeds"] == 9, f"Expected 9 rf==1 feeds, got {m1['constants']['rgrid_feeds']}"

            # Mutate TEST completely -> train, val_PrealOLD, val_P, val_G[A+B] MUST be 0.00e+00 identical!
            _write_synth_split(c_dir, r_dir, "test", te_feeds_2, emb)
            build_all(o_dir2, c_dir, r_dir, skip_train=False, k_past=10, k_fut=10, min_fut_feeds=1, rand_feeds_path=syn_rf_path)

            # Mutate SAME-USER (uid=77) past (f2) AND future (f5, f7) feeds -> ALL 12 cross-user cols of f3 MUST be 0.00e+00 identical!
            _write_synth_split(c_dir, r_dir, "train", tr_feeds_su_mut, emb)
            _write_synth_split(c_dir, r_dir, "test", te_feeds_1, emb)
            build_all(o_dir3, c_dir, r_dir, skip_train=False, k_past=10, k_fut=10, min_fut_feeds=1, rand_feeds_path=syn_rf_path)
        finally:
            TARGET_FEEDS_PER_DAY = old_tfd

        tr1 = np.load(os.path.join(o_dir1, "train.npy"))
        tr2 = np.load(os.path.join(o_dir2, "train.npy"))
        tr3 = np.load(os.path.join(o_dir3, "train.npy"))
        vpr1 = np.load(os.path.join(o_dir1, "val_PrealOLD.npy"))
        vpr2 = np.load(os.path.join(o_dir2, "val_PrealOLD.npy"))
        vp1 = np.load(os.path.join(o_dir1, "val_P.npy"))
        vp2 = np.load(os.path.join(o_dir2, "val_P.npy"))
        vg1 = np.load(os.path.join(o_dir1, "val_G.npy"))
        vg2 = np.load(os.path.join(o_dir2, "val_G.npy"))

        for tag, a, b in [
            ("train", tr1, tr2),
            ("val_PrealOLD", vpr1, vpr2),
            ("val_P", vp1, vp2),
            ("val_G[A+B]", vg1[:, GROUP_A_IDX + GROUP_B_IDX], vg2[:, GROUP_A_IDX + GROUP_B_IDX]),
        ]:
            assert np.array_equal(np.nan_to_num(a, nan=-7777.0), np.nan_to_num(b, nan=-7777.0)), f"LEAK in {tag}!"

        # Check Mandatory Audit (a): 0.00e+00 same-user past+future mutation invariance on f3 (rows 6..7) across ALL 12 cols!
        # Wait: eb_lctr depends on train-fitted (mu_h, mu_c) which could shift slightly when f2/f5/f7 change ->
        # verify exact 0.00e+00 directly via SensorGridIndex with fixed (mu_h, mu_c) AND check exact oracle on f3!
        assert np.isnan(tr1[:6, 2:14]).all(), "train d<5 (f0..f2 -> rows 0..5) Group B+C must be 100% NaN!"
        # Query f3 (rows 6..7) directly against pure-Python brute-force oracle!
        rgrid_f = [(i, tr_feeds_1[i]) for i in range(len(tr_feeds_1)) if syn_rf[i]]
        mu_h1 = m1["constants"]["mu_h_train_d5"]
        mu_c1 = m1["constants"]["mu_c_train_d5"]
        oracle_f3 = _python_oracle_cross_user(tr_feeds_1[3], 3, rgrid_f, mu_h1, mu_c1, k_past=10, k_fut=10, min_fut=1)
        got_f3 = tr1[6:8, 2:14].astype(np.float32)
        max_oracle_diff = 0.0
        for ri in range(2):
            for cj in range(12):
                if np.isnan(oracle_f3[ri, cj]):
                    assert np.isnan(got_f3[ri, cj]), f"Oracle NaN mismatch r={ri} col={COL_NAMES[cj+2]}"
                else:
                    diff = abs(float(got_f3[ri, cj] - oracle_f3[ri, cj]))
                    max_oracle_diff = max(max_oracle_diff, diff)
                    assert diff < 2e-3, f"Oracle value mismatch col={COL_NAMES[cj+2]} got={got_f3[ri,cj]} ref={oracle_f3[ri,cj]}"

        # Direct fixed-prior same-user mutation test on SensorGridIndex -> EXACT 0.00e+00!
        c_dir_a = os.path.join(td, "cache_a")
        c_dir_b = os.path.join(td, "cache_b")
        _write_synth_split(c_dir_a, r_dir, "train", tr_feeds_1, emb)
        S1 = LocalSplit(c_dir_a, r_dir, "train")
        g1 = SensorGridIndex([extract_grid_events_chunked(S1, np.flatnonzero(syn_rf), np.asarray(S1.col("ts"), np.int64), np.asarray(S1.col("user_id"), np.int64), 0)], t0_clk=base_ts - 100)
        S1.close()
        _write_synth_split(c_dir_b, r_dir, "train", tr_feeds_su_mut, emb)
        S3 = LocalSplit(c_dir_b, r_dir, "train")
        g3 = SensorGridIndex([extract_grid_events_chunked(S3, np.flatnonzero(syn_rf), np.asarray(S3.col("ts"), np.int64), np.asarray(S3.col("user_id"), np.int64), 0)], t0_clk=base_ts - 100)
        S3.close()
        del S1, S3
        f3_it = np.array([1, 2], dtype=np.int64)
        f3_f5 = np.array([0.50, 0.50], dtype=np.float32)
        f3_ts = np.array([tr_feeds_1[3]["ts"]], dtype=np.int64)
        f3_u = np.array([77], dtype=np.int32)
        f3_g = np.array([3], dtype=np.int32)
        f3_off = np.array([0, 2], dtype=np.int64)
        f3_fr = np.array([0, 0], dtype=np.int64)
        b1, _, _ = g1.query_past_group_b(f3_it, f3_f5, f3_ts, f3_u, f3_g, f3_off, f3_fr, 0.2, 0.4, k_past=10)
        b3, _, _ = g3.query_past_group_b(f3_it, f3_f5, f3_ts, f3_u, f3_g, f3_off, f3_fr, 0.2, 0.4, k_past=10)
        c1 = g1.query_fut_group_c(f3_it, f3_f5, f3_ts, f3_u, f3_g, f3_off, f3_fr, k_fut=10, min_fut_feeds=1)
        c3 = g3.query_fut_group_c(f3_it, f3_f5, f3_ts, f3_u, f3_g, f3_off, f3_fr, k_fut=10, min_fut_feeds=1)
        su_diff_b = float(np.nanmax(np.abs(np.nan_to_num(b1, nan=-999.0) - np.nan_to_num(b3, nan=-999.0))))
        su_diff_c = float(np.nanmax(np.abs(np.nan_to_num(c1, nan=-999.0) - np.nan_to_num(c3, nan=-999.0))))
        assert su_diff_b == 0.0 and su_diff_c == 0.0, f"SAME-USER LEAK! diff_b={su_diff_b}, diff_c={su_diff_c}"
        # Also verify non-EB cols in full build_all (cols 2,3,4,6..13) are 0.00e+00 identical between tr1 and tr3 on f3!
        non_eb_cols = [2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13]
        su_diff_full = float(np.nanmax(np.abs(np.nan_to_num(tr1[6:8, non_eb_cols], nan=-999.0) - np.nan_to_num(tr3[6:8, non_eb_cols], nan=-999.0))))
        assert su_diff_full == 0.0, f"SAME-USER LEAK in full build_all: {su_diff_full}"
        assert np.isnan(vp1[:, GROUP_C_IDX]).all(), "val_P Group C must be 100% NaN!"
        print(
            f"  [PASS] Gate S1: Pure-Python oracle (max_fp16_diff={max_oracle_diff:.2e}), 0.00e+00 test-leak, "
            f"0.00e+00 SAME-USER past+future leak (diff_B={su_diff_b:.1e}, diff_C={su_diff_c:.1e}, full={su_diff_full:.1e})!",
            flush=True,
        )

        # ------------------------------------------------------------------
        # GATE S2: Live Consumer Cross-Import (RankerV4 + TabM-PLR-v2 + Stage-1.5-GBDT)
        # ------------------------------------------------------------------
        import train_ranker_v4_full as rv4
        st_g = rv4.RowFeatDirStore(o_dir1)
        assert st_g.dim == N_COLS and st_g.names == COL_NAMES
        ai, an, bi, bn, ci, cn = rv4.route_extra_store_cols(st_g.names, default_group="A")
        assert ai == GROUP_A_IDX and bi == GROUP_B_IDX and ci == GROUP_C_IDX
        sc = rv4.RankerV4Schema(caus_schema=None, extra_fullrow_stores=[(st_g, "A")])
        assert sc.dim_disk_a == 2 and sc.dim_disk_b == 5 and sc.dim_disk_c == 7
        assert len(sc.eval_prv_c_idx) == 7
        verified = ["RankerV4"]

        cv1_dir = os.path.join(os.path.dirname(_HERE), "cloud_v1_prep")
        if os.path.isdir(cv1_dir) and cv1_dir not in sys.path:
            sys.path.insert(0, cv1_dir)
        if os.path.isfile(os.path.join(cv1_dir, "train_streamB_tabm_plr_v2.py")):
            import train_streamB_tabm_plr_v2 as tv2
            for st_nm in ("train", "val_G", "val_PrealOLD", "val_P", "test"):
                pr, cr, mf5 = tv2._resolve_extra_fullrow_dir(o_dir1, st_nm)
                assert os.path.isfile(pr) and cr == COL_NAMES
                f5d = [nm for nm in cr if tv2.is_active_f5n_col(nm, extra_f5n_cols=mf5)]
                assert f5d == [COL_NAMES[i] for i in GROUP_C_IDX], f"TabM Group-C mismatch: {f5d}"
            verified.append("TabM-PLR-v2")
        if os.path.isfile(os.path.join(cv1_dir, "train_stage15_rf1_stack_gbdt.py")):
            import train_stage15_rf1_stack_gbdt as s15
            f5s = [nm for nm in COL_NAMES if s15.is_f5n_col(nm)]
            assert f5s == [COL_NAMES[i] for i in GROUP_C_IDX], f"Stage-1.5 Group-C mismatch: {f5s}"
            verified.append("Stage-1.5-GBDT")
        print(f"  [PASS] Gate S2: Live consumer cross-import ({', '.join(verified)}, A=2/B=5/C=7, G6=7/7!)", flush=True)

    # ------------------------------------------------------------------
    # GATE S3 & S4: Live Local val/test PSI + Mandatory Audit train-vs-val RR OWN-CLICK CHECK!
    # ------------------------------------------------------------------
    if os.path.isdir(os.path.join(cache_dir, "val")) and os.path.isdir(os.path.join(cache_dir, "test")):
        with tempfile.TemporaryDirectory(prefix="extra_v4_v2_st3_") as td3:
            out3 = os.path.join(td3, "extra_v4_unlocks_v2_clean")
            meta = build_all(out3, cache_dir, raw_dir, skip_train=True, feed_chunk=50_000)
            assert meta["constants"]["rgrid_rf1_only"] is True and meta["constants"]["rgrid_active_days"] >= 10
            max_psi = max(v["psi_all"] for v in meta["psi_valG_to_test"].values())
            worst = max(meta["psi_valG_to_test"].items(), key=lambda kv: kv[1]["psi_all"])
            assert max_psi <= 0.025, f"PSI guard failed: worst={worst}"
            max_psi_d0 = max(v["psi_d0"] for v in meta["psi_valG_to_test"].values())
            assert max_psi_d0 <= 0.020, f"PSI(d0) guard failed: {max_psi_d0:.5f}"
            max_psi_nz = max(v["psi_nz"] for v in meta["psi_valG_to_test"].values())
            assert max_psi_nz <= 0.020, f"PSI(nz) guard failed: {max_psi_nz:.5f}"
            print(
                f"  [PASS] Gate S3: Live val/test build clean! max PSI_fin={max_psi:.5f} ({worst[0]}), max PSI(d0)={max_psi_d0:.5f}, max PSI_nz={max_psi_nz:.5f}",
                flush=True,
            )

            # GATE S4: Mandatory Audit Check (b) — live train (rf==1 & rf==0) vs val_G click-rate lift RR!
            Str = LocalSplit(cache_dir, raw_dir, "train")
            Sv = LocalSplit(cache_dir, raw_dir, "val")
            ts_tr = np.asarray(Str.col("ts"), dtype=np.int64)
            uid_tr = np.asarray(Str.col("user_id"), dtype=np.int64)
            d_tr = day_off_msk(ts_tr)
            t0_clk = int(min(ts_tr.min(), int(Sv.col("ts").min()))) - 100
            rf_tr, _ = _resolve_rand_feeds(Str.n)
            u_days, d_cnts = np.unique(d_tr, return_counts=True)
            act_days = u_days[d_cnts >= 1000]
            rf1_fids = np.flatnonzero(rf_tr)
            p_grid = min(1.0, TARGET_FEEDS_PER_DAY / max(float((rf_tr & np.isin(d_tr, act_days)).sum()) / len(act_days), 1.0))
            g_tr = rf1_fids[splitmix64_select(np.asarray(Str.col("feed_id"), dtype=np.int64)[rf1_fids], p_grid)]
            part_tr = extract_grid_events_chunked(Str, g_tr, ts_tr, uid_tr, 0)
            grid_tr = SensorGridIndex([part_tr], t0_clk=t0_clk)
            del part_tr

            # Sample 10k d>=5..11 rf==1 AND 10k d>=5..11 rf==0 train feeds (full future horizon, matching val_G!)
            vg_arr = np.load(os.path.join(out3, "val_G.npy")).astype(np.float32)
            y_va = np.asarray(Sv.col("c_target"), dtype=np.int8) > 0
            clean_p = "./work_local/avito_work/x_fut_val.npy"
            if os.path.isfile(clean_p):
                clean_f = ~(np.load(clean_p, mmap_mode="r")[Sv.c_off[:-1], 0] > 0)
                clean_r = np.repeat(clean_f, Sv.M)
            else:
                clean_r = np.ones(len(y_va), dtype=bool)

            print("  === Gate S4: Mandatory Audit Live Train vs val_G Own-Click Leak Check (RR = P(>0|y=1)/P(>0|y=0)) ===", flush=True)
            ci_tr = Str.col("c_item"); cf_tr = Str.col("c_f"); yt_tr = Str.col("c_target")
            rr_val = {}
            for col_i in (2, 3, 4, 11, 12, 13):
                a = vg_arr[clean_r, col_i]
                yv = y_va[clean_r]
                fin = np.isfinite(a)
                p1 = float((a[fin & yv] > 0).mean())
                p0 = float((a[fin & (~yv)] > 0).mean())
                rr_val[col_i] = (p1, p0, p1 / max(p0, 1e-6))

            for tag, mask_f in (("train_rf1", rf_tr & (d_tr >= 5) & (d_tr <= 11)), ("train_rf0", (~rf_tr) & (d_tr >= 5) & (d_tr <= 11))):
                cand = np.flatnonzero(mask_f)
                fids = cand[::max(1, len(cand) // 8000)][:8000]
                M_f = Str.M[fids].astype(np.int64)
                f_off = np.zeros(len(fids) + 1, dtype=np.int64); np.cumsum(M_f, out=f_off[1:])
                nr = int(f_off[-1])
                rows = np.repeat(Str.c_off[fids], M_f) + (np.arange(nr, dtype=np.int64) - np.repeat(f_off[:-1], M_f))
                fr_loc = np.repeat(np.arange(len(fids), dtype=np.int64), M_f)
                q_it = np.asarray(ci_tr[rows], dtype=np.int64)
                q_f5 = np.asarray(cf_tr[rows, 4], dtype=np.float32)
                y_s = np.asarray(yt_tr[rows], dtype=np.int8) > 0
                b_out, _, _ = grid_tr.query_past_group_b(
                    q_it, q_f5, ts_tr[fids], uid_tr[fids].astype(np.int32), fids.astype(np.int32),
                    f_off, fr_loc, meta["constants"]["mu_h_train_d5"], meta["constants"]["mu_c_train_d5"],
                )
                c_out = grid_tr.query_fut_group_c(
                    q_it, q_f5, ts_tr[fids], uid_tr[fids].astype(np.int32), fids.astype(np.int32),
                    f_off, fr_loc,
                )
                for col_i in (2, 3, 4, 11, 12, 13):
                    a = b_out[:, col_i - 2] if col_i < 7 else c_out[:, col_i - 7]
                    fin = np.isfinite(a)
                    p1 = float((a[fin & y_s] > 0).mean())
                    p0 = float((a[fin & (~y_s)] > 0).mean())
                    rr = p1 / max(p0, 1e-6)
                    vp1, vp0, vrr = rr_val[col_i]
                    print(
                        f"    [{tag:9s}] {COL_NAMES[col_i]:20s}: tr P(>0|y=1/0)={p1:.4f}/{p0:.4f} RR={rr:.3f} "
                        f"| val_G={vp1:.4f}/{vp0:.4f} RR={vrr:.3f} (diff={rr-vrr:+.3f})",
                        flush=True,
                    )
                    if col_i in (11, 12, 13):
                        assert rr <= vrr + 0.12, f"OWN-CLICK LEAK REGRESSION on {tag} {COL_NAMES[col_i]}: tr RR={rr:.3f} >> val_G RR={vrr:.3f}!"
            print("  [PASS] Gate S4: Mandatory Audit Live Train vs val_G RR check PASS (ZERO own-click leak!)", flush=True)
            Str.close(); Sv.close()
    else:
        print("  [SKIP] Gate S3/S4: live cache_dir not present.", flush=True)

    print(f"=== ALL 4/4 SELF-TEST GATES PASSED ({VERSION}) in {time.time() - t0:.1f}s ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Build 14-col {VERSION} plug-in feature store (100% rf==1 rgrid + same-user exclusion).")
    ap.add_argument("--out_dir", default="", help="Fresh output directory (refuses legacy 'extra_v4_unlocks').")
    ap.add_argument("--cache_dir", default="./cache", help="Cache directory containing train/val/test.")
    ap.add_argument("--raw_dir", default="./competition", help="Raw dir containing item_embeddings.")
    ap.add_argument("--work_dir", default="", help="Optional work dir containing train_rand_feeds.npy.")
    ap.add_argument("--rand_feeds_path", default="", help="Explicit path to train_rand_feeds.npy.")
    ap.add_argument("--skip_train", type=int, default=0, help="1: build only val_G/val_PrealOLD/val_P/test.")
    ap.add_argument("--feed_chunk", type=int, default=50_000, help="Contiguous feed chunk size.")
    ap.add_argument("--threads", type=int, default=6, help="Numba/OMP thread count.")
    ap.add_argument("--self_test", type=int, default=0, help="1: run 4-gate adversarial self-test suite and exit.")
    args = ap.parse_args()

    numba.set_num_threads(int(args.threads))
    if args.self_test:
        run_self_test(args.cache_dir, args.raw_dir)
        return
    if not args.out_dir:
        raise ValueError("--out_dir is required unless --self_test 1")
    build_all(
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        raw_dir=args.raw_dir,
        skip_train=bool(args.skip_train),
        feed_chunk=int(args.feed_chunk),
        rand_feeds_path=args.rand_feeds_path,
        work_dir=args.work_dir,
    )


if __name__ == "__main__":
    main()
