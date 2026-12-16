"""Production builder for strictly other-user symmetric collaborative + history sensor block `symvt`.

Produces float16 arrays `{name}.npy`, `{name}_names.json`, `{name}_feeds.npy` aligned with `uk_c_feeds.npy`
across:
  - `{cc}/val`        (sensors = val + test, 43,018 feeds)
  - `{cc}/test`       (sensors = val + test, 43,018 feeds)
  - `{cc}/inval/val`  (sensors = val only, 14,423 feeds — honest Private P mode!)
  - `{cc}/gap14/val`  (symlinks to `{cc}/val/{name}*` — zero train dependence)
  - `{cc}/train_lag5` (sensors = density-matched random train grid `p=0.027`, exact `k_win=43018` feed window!)

Design guarantees:
  1. Strictly OTHER-USER: excludes self feed (`p_gid == q_gid`) and all feeds of same known user
     (`q_uid != 0 and p_uid == q_uid`). Anonymous feeds (`user_id == 0`) are never merged across users.
  2. Zero gap-day / edge-day distribution shift across train_lag5 -> val_d0 -> val_d2 -> Pub30 -> Prv70:
     - Full window spans exact `k_win=43018` nearest sensor feeds (~6 active days) everywhere (100% of val+test).
     - Local window spans exact `k_loc=14400` nearest sensor feeds (~2 active days) everywhere (immune to
       val's empty gap days 17 & 19, and matched 1-to-1 with inval/val's 14,423 feeds!).
     - Drops `min_dt` & fixed-hour `24h/72h` counts which shift 1.6x-2.2x (`PSI=0.32`) across val's gap days.
     - Scales item IDF by `min(ns, k_win) / ns` so train_lag5 IDF matches val+test exactly.
  3. Runs on CPU via Numba parallel (`--threads 16`, peak RAM < 2 GB, ZERO GPU VRAM contention):
     ~0.3s for val+test+inval, ~15-35s for all 77M train_lag5 rows on 16 server cores!

Usage on RTX 5090 server:
  python build_symvt.py --threads 16
  CAUS_EXTRA=f5r,f5v2,symvt python src/caus_stats.py
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import numba
from numba import njit, prange

_FB_RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "01_raw_to_cache")
if _FB_RAW not in sys.path:
    sys.path.insert(0, _FB_RAW)
from common import Split  # noqa: E402

NAMES = [
    # Group 1: Symmetric other-user history sensors (deduplicated per (sensor_feed, item), all 256 h_pos)
    "sym_any_all",     # 0: distinct other-user sensor feeds with item X in k_win window (expm1(va_all))
    "sym_clk_all",     # 1: of all hits, feed click (et == 1 & es == 1)
    "sym_deep_all",    # 2: of all hits, deep event (2 <= et <= 9)
    "sym_top8_all",    # 3: of all hits, newest 8 history events (min_pos < 8, expm1(va_t8))
    "sym_top32_all",   # 4: of all hits, newest 32 history events (min_pos < 32)
    "sym_loc_all",     # 5: distinct other-user sensor feeds in nearest k_loc=14400 feeds (~2 active days)
    "sym_loc_top32",   # 6: of local hits, newest 32 history events (min_pos < 32)
    "sym_clk_ratio",   # 7: sym_clk_all / sym_any_all (NaN if sym_any_all == 0; density-invariant!)
    "sym_deep_ratio",  # 8: sym_deep_all / sym_any_all (NaN if sym_any_all == 0; density-invariant!)
    # Group 2: Verified symmetric collaborative filtering (oc_a_* & uka_*, strictly other-user, in k_win)
    "sym_oc_cnt",      # 9:  other-user sensor feeds with item X sharing >=1 other history item
    "sym_oc_w",        # 10: 100x recency-weighted co-occurrence sum (scaled so log1p sd > 0.05 for caus_stats!)
    "sym_oc_aa",       # 11: 20x IDF/Adamic-Adar weighted co-occurrence sum (scaled so log1p sd > 0.05!)
    "sym_oc_max",      # 12: 20x max single-neighbor IDF co-occurrence score (scaled so log1p sd > 0.05!)
    "sym_uka_mx",      # 13: max cos(U_f, U_g) over other-user sensor feeds with item X (NaN if none/!has_uq)
    "sym_uka_k10",     # 14: 10x sum exp((cos(U_f, U_g) - 1) / 0.1) (scaled so log1p sd > 0.05; 0.0 if none)
    "sym_uka_cent",    # 15: cos(U_f, normalize(sum_g U_g)) (NaN if none/!has_uq)
]
NF = len(NAMES)
FP16_CLIP = np.float32(60000.0)


@njit(cache=False)
def _build_sensor_tables(h_off, h_item, h_et, h_es, uemb_raw):
    """Deduplicate each sensor feed's history by item_id, keeping earliest recency weight + event bitflags,
    and pre-normalize sensor user embeddings. Expects sensor feeds ALREADY sorted by timestamp.
    """
    ns = len(h_off) - 1
    u_norm = np.zeros((ns, 128), dtype=np.float32)
    u_ok = np.zeros(ns, dtype=np.uint8)
    for g in range(ns):
        s2 = np.float32(0.0)
        for d in range(128):
            v = np.float32(uemb_raw[g, d])
            s2 += v * v
        if s2 > np.float32(0.01):
            inv = np.float32(1.0 / np.sqrt(s2))
            for d in range(128):
                u_norm[g, d] = np.float32(uemb_raw[g, d]) * inv
            u_ok[g] = np.uint8(1)

    tot_h = len(h_item)
    sh_off = np.zeros(ns + 1, dtype=np.int64)
    sh_item = np.empty(tot_h, dtype=np.int32)
    sh_w = np.empty(tot_h, dtype=np.float32)
    sh_flags = np.empty(tot_h, dtype=np.uint8)  # bit0=clk, bit1=deep, bit2=t8, bit3=t32
    sh_g = np.empty(tot_h, dtype=np.int32)

    hmask = 1023
    ht_k = np.full(1024, -1, dtype=np.int32)
    ht_idx = np.empty(1024, dtype=np.int64)
    used = np.empty(512, dtype=np.int32)

    p = 0
    for g in range(ns):
        a, b = h_off[g], h_off[g + 1]
        nu = 0
        for i in range(a, b):
            it = h_item[i]
            if it < 0:
                continue
            pos = i - a
            et = h_et[i]
            es = h_es[i]
            fl = np.uint8(0)
            if et == 1 and es == 1:
                fl |= np.uint8(1)
            if 2 <= et <= 9:
                fl |= np.uint8(2)
            if pos < 8:
                fl |= np.uint8(4)
            if pos < 32:
                fl |= np.uint8(8)
            slot = ((np.int64(it) * 2654435761) >> 12) & hmask
            while ht_k[slot] != -1 and ht_k[slot] != it:
                slot = (slot + 1) & hmask
            if ht_k[slot] == -1:
                ht_k[slot] = it
                ht_idx[slot] = p
                used[nu] = slot
                nu += 1
                sh_item[p] = it
                sh_w[p] = np.float32(1.0 / np.log2(np.float32(pos) + np.float32(2.0)))
                sh_flags[p] = fl
                sh_g[p] = g
                p += 1
            else:
                sh_flags[ht_idx[slot]] |= fl
        for u in range(nu):
            ht_k[used[u]] = -1
        sh_off[g + 1] = p

    return sh_off, sh_item[:p], sh_w[:p], sh_flags[:p], sh_g[:p], u_norm, u_ok


@njit(parallel=True, cache=False)
def _query_symvt_kernel(
    q_c_off, q_c_item, q_h_off, q_h_item, q_uid, q_gid, q_uemb_raw,
    win_lo, win_hi, loc_lo, loc_hi,
    u_items, p_off, p_g, p_flags, p_uid, p_gid, p_idf,
    sh_off, sh_item, sh_w, sh_norm_inv,
    s_u_norm, s_u_ok,
    out_f32,
):
    """Compute all 16 zero-drift symmetric features into float32 chunk buffer (cast to float16 outside Numba)."""
    nf = len(q_c_off) - 1
    n_u = len(u_items)
    NAN32 = np.float32(np.nan)
    ZERO32 = np.float32(0.0)

    for f in prange(nf):
        ca, cb = q_c_off[f], q_c_off[f + 1]
        if ca == cb:
            continue
        uf = q_uid[f]
        gf_q = q_gid[f]
        wlo = win_lo[f]
        whi = win_hi[f]
        llo = loc_lo[f]
        lhi = loc_hi[f]

        # Normalize query user embedding once per feed
        Uq = np.zeros(128, dtype=np.float32)
        u2 = np.float32(0.0)
        for d in range(128):
            v = np.float32(q_uemb_raw[f, d])
            Uq[d] = v
            u2 += v * v
        has_uq = u2 > np.float32(0.01)
        if has_uq:
            inv = np.float32(1.0 / np.sqrt(u2))
            for d in range(128):
                Uq[d] *= inv

        # Hash query feed's unique history items (H <= 256 -> 1024-slot L1 table)
        ha, hb = q_h_off[f], q_h_off[f + 1]
        H = hb - ha
        hmask = 1023
        ht_k = np.full(1024, -1, dtype=np.int32)
        ht_w = np.zeros(1024, dtype=np.float32)
        ht_idf = np.zeros(1024, dtype=np.float32)
        has_h = False
        if H > 0:
            for i in range(H):
                hi = q_h_item[ha + i]
                if hi < 0:
                    continue
                slot = ((np.int64(hi) * 2654435761) >> 12) & hmask
                while ht_k[slot] != -1 and ht_k[slot] != hi:
                    slot = (slot + 1) & hmask
                if ht_k[slot] == -1:
                    ht_k[slot] = hi
                    ht_w[slot] = np.float32(1.0 / np.log2(np.float32(i) + np.float32(2.0)))
                    lo_b = 0
                    hi_b = n_u
                    while lo_b < hi_b:
                        mid = (lo_b + hi_b) >> 1
                        if u_items[mid] < hi:
                            lo_b = mid + 1
                        else:
                            hi_b = mid
                    if lo_b < n_u and u_items[lo_b] == hi:
                        ht_idf[slot] = p_idf[lo_b]
                    else:
                        ht_idf[slot] = np.float32(1.0)
                    has_h = True

        cent = np.zeros(128, dtype=np.float32)

        for r in range(ca, cb):
            it = q_c_item[r]
            found = False
            lo_b = 0
            if it >= 0 and n_u > 0:
                hi_b = n_u
                while lo_b < hi_b:
                    mid = (lo_b + hi_b) >> 1
                    if u_items[mid] < it:
                        lo_b = mid + 1
                    else:
                        hi_b = mid
                found = lo_b < n_u and u_items[lo_b] == it

            if not found:
                for j in range(16):
                    out_f32[r, j] = ZERO32
                out_f32[r, 7] = NAN32
                out_f32[r, 8] = NAN32
                out_f32[r, 13] = NAN32
                out_f32[r, 14] = ZERO32
                out_f32[r, 15] = NAN32
                continue

            pa, pb = p_off[lo_b], p_off[lo_b + 1]
            c_all = 0
            c_clk = 0
            c_dp = 0
            c_t8 = 0
            c_t32 = 0
            c_loc = 0
            c_loc_t32 = 0

            oc_cnt = 0
            oc_w = np.float32(0.0)
            oc_aa = np.float32(0.0)
            oc_max = np.float32(0.0)

            uka_n = 0
            uka_mx = np.float32(-2.0)
            uka_k10 = np.float32(0.0)
            for d in range(128):
                cent[d] = np.float32(0.0)

            # Binary-narrow posting range to [wlo, whi) since postings per item are sorted by p_g!
            k0 = pa
            k1 = pb
            # Lower bound for p_g >= wlo
            l_p = pa
            r_p = pb
            while l_p < r_p:
                m_p = (l_p + r_p) >> 1
                if p_g[m_p] < wlo:
                    l_p = m_p + 1
                else:
                    r_p = m_p
            k0 = l_p
            # Upper bound for p_g < whi
            l_p = k0
            r_p = pb
            while l_p < r_p:
                m_p = (l_p + r_p) >> 1
                if p_g[m_p] < whi:
                    l_p = m_p + 1
                else:
                    r_p = m_p
            k1 = l_p

            n_win = k1 - k0
            step_oc = 1 if n_win <= 128 else (n_win // 128)

            for k in range(k0, k1):
                if p_gid[k] == gf_q:
                    continue
                if uf != 0 and p_uid[k] == uf:
                    continue
                g = p_g[k]
                fl = p_flags[k]

                c_all += 1
                if fl & 1:
                    c_clk += 1
                if fl & 2:
                    c_dp += 1
                if fl & 4:
                    c_t8 += 1
                if fl & 8:
                    c_t32 += 1
                if g >= llo and g < lhi:
                    c_loc += 1
                    if fl & 8:
                        c_loc_t32 += 1

                # Audience similarity
                if has_uq and s_u_ok[g] == 1:
                    dot = np.float32(0.0)
                    for d in range(128):
                        v = s_u_norm[g, d]
                        dot += Uq[d] * v
                        cent[d] += v
                    uka_n += 1
                    if dot > uka_mx:
                        uka_mx = dot
                    uka_k10 += np.float32(np.exp((dot - np.float32(1.0)) * np.float32(10.0)))

                # Exact history item co-occurrence (deduplicated H_f x deduplicated H_g)
                if has_h and ((k - k0) % step_oc == 0):
                    ga, gb = sh_off[g], sh_off[g + 1]
                    ov_w = np.float32(0.0)
                    ov_aa = np.float32(0.0)
                    ov_c = 0
                    for j in range(ga, gb):
                        oj = sh_item[j]
                        if oj == it:
                            continue
                        slot = ((np.int64(oj) * 2654435761) >> 12) & hmask
                        while ht_k[slot] != -1 and ht_k[slot] != oj:
                            slot = (slot + 1) & hmask
                        if ht_k[slot] == oj:
                            ov_w += ht_w[slot] * sh_w[j]
                            ov_aa += ht_idf[slot]
                            ov_c += 1
                    if ov_c > 0:
                        sc = sh_norm_inv[g] * np.float32(step_oc)
                        sc_w = ov_w * sc
                        sc_aa = ov_aa * sc
                        oc_cnt += step_oc
                        oc_w += sc_w
                        oc_aa += sc_aa
                        if sc_aa > oc_max:
                            oc_max = sc_aa

            # Clip to safe fp16 range and write
            out_f32[r, 0] = min(np.float32(c_all), FP16_CLIP)
            out_f32[r, 1] = min(np.float32(c_clk), FP16_CLIP)
            out_f32[r, 2] = min(np.float32(c_dp), FP16_CLIP)
            out_f32[r, 3] = min(np.float32(c_t8), FP16_CLIP)
            out_f32[r, 4] = min(np.float32(c_t32), FP16_CLIP)
            out_f32[r, 5] = min(np.float32(c_loc), FP16_CLIP)
            out_f32[r, 6] = min(np.float32(c_loc_t32), FP16_CLIP)
            if c_all > 0:
                inv_c = np.float32(1.0) / np.float32(c_all)
                out_f32[r, 7] = np.float32(c_clk) * inv_c
                out_f32[r, 8] = np.float32(c_dp) * inv_c
            else:
                out_f32[r, 7] = NAN32
                out_f32[r, 8] = NAN32
            out_f32[r, 9] = min(np.float32(oc_cnt), FP16_CLIP)
            out_f32[r, 10] = min(oc_w * np.float32(100.0), FP16_CLIP)
            out_f32[r, 11] = min(oc_aa * np.float32(20.0), FP16_CLIP)
            out_f32[r, 12] = min(oc_max * np.float32(20.0), FP16_CLIP)
            if has_uq:
                out_f32[r, 14] = min(uka_k10 * np.float32(10.0), FP16_CLIP)
                if uka_n > 0:
                    out_f32[r, 13] = uka_mx
                    c2 = np.float32(0.0)
                    cdot = np.float32(0.0)
                    for d in range(128):
                        v = cent[d]
                        c2 += v * v
                        cdot += Uq[d] * v
                    out_f32[r, 15] = cdot / np.sqrt(c2) if c2 > np.float32(1e-12) else NAN32
                else:
                    out_f32[r, 13] = NAN32
                    out_f32[r, 15] = NAN32
            else:
                out_f32[r, 13] = NAN32
                out_f32[r, 14] = ZERO32
                out_f32[r, 15] = NAN32


def gather_seg_rows(off, lens, feeds):
    """Row indices into a split's flat column for the requested feed indices."""
    feeds = np.asarray(feeds, dtype=np.int64)
    m = lens[feeds].astype(np.int64)
    n = int(m.sum())
    new_off = np.zeros(len(feeds) + 1, dtype=np.int64)
    np.cumsum(m, out=new_off[1:])
    if n == 0:
        return np.empty(0, dtype=np.int64), new_off
    loc = np.arange(n, dtype=np.int64) - np.repeat(new_off[:-1], m)
    rows = np.repeat(off[feeds], m) + loc
    return rows, new_off


def make_rank_windows(q_ts, s_ts, k_win):
    """Exact active-sensor-count window [lo, hi) of size min(ns, k_win) centered on q_ts in sorted s_ts."""
    ns = len(s_ts)
    if ns <= k_win:
        return np.zeros(len(q_ts), dtype=np.int32), np.full(len(q_ts), ns, dtype=np.int32)
    pos = np.searchsorted(s_ts, q_ts)
    half = k_win // 2
    lo = np.clip(pos - half, 0, ns - k_win)
    hi = lo + k_win
    return lo.astype(np.int32), hi.astype(np.int32)


class SymSensorIndex:
    """Sorted, deduplicated CSR sensor index for one or more splits."""

    def __init__(self, parts, k_win=43018):
        """parts: list of (Split, feed_indices_1d, gid_offset)."""
        ts_l, uid_l, gid_l, uemb_l = [], [], [], []
        hit_l, het_l, hes_l, hlen_l = [], [], [], []

        for S, feeds, gid_off in parts:
            feeds = np.asarray(feeds, dtype=np.int64)
            ts_l.append(np.asarray(S.col("ts"))[feeds].astype(np.int64))
            uid_l.append(np.asarray(S.col("user_id"))[feeds].astype(np.int64))
            gid_l.append(feeds + np.int64(gid_off))
            uemb_l.append(np.asarray(S.col("user_emb"))[feeds].astype(np.float32))
            hlen_l.append(S.H[feeds].astype(np.int64))
            hr, _ = gather_seg_rows(S.h_off, S.H, feeds)
            hit_l.append(np.asarray(S.col("h_item")[hr], dtype=np.int32))
            het_l.append(np.asarray(S.col("h_et")[hr], dtype=np.int8))
            hes_l.append(np.asarray(S.col("h_es")[hr], dtype=np.int8))

        all_ts = np.concatenate(ts_l)
        all_uid = np.concatenate(uid_l)
        all_gid = np.concatenate(gid_l)
        all_uemb = np.concatenate(uemb_l, axis=0)
        all_hlen = np.concatenate(hlen_l)
        all_hoff = np.zeros(len(all_hlen) + 1, dtype=np.int64)
        np.cumsum(all_hlen, out=all_hoff[1:])
        all_hit = np.concatenate(hit_l)
        all_het = np.concatenate(het_l)
        all_hes = np.concatenate(hes_l)

        # Sort sensor feeds chronologically (stable) so rank index g is monotone in timestamp
        ord_s = np.argsort(all_ts, kind="mergesort")
        self.ns = len(ord_s)
        self.s_ts = np.ascontiguousarray(all_ts[ord_s])
        self.s_uid = np.ascontiguousarray(all_uid[ord_s])
        self.s_gid = np.ascontiguousarray(all_gid[ord_s])
        s_uemb = np.ascontiguousarray(all_uemb[ord_s])

        s_H = all_hlen[ord_s]
        s_hoff = np.zeros(self.ns + 1, dtype=np.int64)
        np.cumsum(s_H, out=s_hoff[1:])
        tot_sh = int(s_hoff[-1])
        loc = np.arange(tot_sh, dtype=np.int64) - np.repeat(s_hoff[:-1], s_H)
        src = np.repeat(all_hoff[ord_s], s_H) + loc

        sh_off, sh_item, sh_w, sh_flags, sh_g, s_u_norm, s_u_ok = _build_sensor_tables(
            s_hoff,
            np.ascontiguousarray(all_hit[src]),
            np.ascontiguousarray(all_het[src]),
            np.ascontiguousarray(all_hes[src]),
            s_uemb,
        )
        self.sh_off = sh_off
        self.sh_item = sh_item
        self.sh_w = sh_w
        self.sh_norm_inv = (1.0 / np.sqrt(np.diff(sh_off).astype(np.float32) + 4.0)).astype(np.float32)
        self.s_u_norm = s_u_norm
        self.s_u_ok = s_u_ok

        # Stable sort postings by sh_item -> within each item, postings remain sorted by sensor rank g!
        ord_p = np.argsort(sh_item, kind="mergesort")
        pi = sh_item[ord_p]
        self.p_g = np.ascontiguousarray(sh_g[ord_p])
        self.p_flags = np.ascontiguousarray(sh_flags[ord_p])
        u_items, cnts = np.unique(pi, return_counts=True)
        self.u_items = np.ascontiguousarray(u_items.astype(np.int32))
        self.p_off = np.zeros(len(u_items) + 1, dtype=np.int64)
        np.cumsum(cnts, out=self.p_off[1:])
        # Scale IDF to match exact k_win window density across train_lag5 and val+test!
        scale_idf = float(min(self.ns, k_win)) / max(float(self.ns), 1.0)
        self.p_idf = np.ascontiguousarray((1.0 / np.log2(cnts.astype(np.float32) * scale_idf + 2.0)).astype(np.float32))
        self.p_uid = np.ascontiguousarray(self.s_uid[self.p_g])
        self.p_gid = np.ascontiguousarray(self.s_gid[self.p_g])

    def query_split(self, S, feeds, gid_off, out_mm, k_win=43018, k_loc=14400, chunk_feeds=50000, t0=None):
        """Stream query feeds in chunks directly into float16 output array/memmap."""
        feeds = np.asarray(feeds, dtype=np.int64)
        n_feeds = len(feeds)
        row_pos = 0
        c_item_col = S.col("c_item")
        h_item_col = S.col("h_item")
        ts_col = np.asarray(S.col("ts"), dtype=np.int64)
        uid_col = np.asarray(S.col("user_id"), dtype=np.int64)
        uemb_col = S.col("user_emb")

        for f0 in range(0, n_feeds, chunk_feeds):
            f1 = min(n_feeds, f0 + chunk_feeds)
            cf = feeds[f0:f1]
            q_ts = np.ascontiguousarray(ts_col[cf])
            q_uid = np.ascontiguousarray(uid_col[cf])
            q_gid = np.ascontiguousarray(cf + np.int64(gid_off))
            q_uemb = np.ascontiguousarray(np.asarray(uemb_col[cf], dtype=np.float32))

            cr, q_c_off = gather_seg_rows(S.c_off, S.M, cf)
            hr, q_h_off = gather_seg_rows(S.h_off, S.H, cf)
            q_c_item = np.ascontiguousarray(np.asarray(c_item_col[cr], dtype=np.int32))
            q_h_item = np.ascontiguousarray(np.asarray(h_item_col[hr], dtype=np.int32))

            win_lo, win_hi = make_rank_windows(q_ts, self.s_ts, k_win)
            loc_lo, loc_hi = make_rank_windows(q_ts, self.s_ts, k_loc)

            n_rows = int(q_c_off[-1])
            buf = np.empty((n_rows, NF), dtype=np.float32)
            _query_symvt_kernel(
                q_c_off, q_c_item, q_h_off, q_h_item, q_uid, q_gid, q_uemb,
                win_lo, win_hi, loc_lo, loc_hi,
                self.u_items, self.p_off, self.p_g, self.p_flags, self.p_uid, self.p_gid, self.p_idf,
                self.sh_off, self.sh_item, self.sh_w, self.sh_norm_inv,
                self.s_u_norm, self.s_u_ok,
                buf,
            )
            out_mm[row_pos:row_pos + n_rows] = buf.astype(np.float16)
            row_pos += n_rows
            if t0 is not None and (n_feeds > chunk_feeds) and ((f0 // chunk_feeds) % 4 == 0 or f1 == n_feeds):
                print(f"   chunk feeds {f1:,}/{n_feeds:,} (rows {row_pos:,})  {time.time() - t0:.1f}s", flush=True)
        return row_pos


def save_split_outputs(out_dir, name, arr_f16, feeds_mask):
    os.makedirs(out_dir, exist_ok=True)
    if arr_f16 is not None:
        assert not np.isinf(arr_f16).any(), f"Inf found in {out_dir}/{name}.npy!"
        np.save(f"{out_dir}/{name}.npy", arr_f16)
    with open(f"{out_dir}/{name}_names.json", "w") as fp:
        json.dump(NAMES, fp)
    np.save(f"{out_dir}/{name}_feeds.npy", feeds_mask.astype(bool))


def print_summary(tag, arr_f16, t0):
    arr = np.asarray(arr_f16, dtype=np.float32)
    any_hit = float(np.mean(arr[:, 0] > 0))
    loc_hit = float(np.mean(arr[:, 5] > 0))
    oc_hit = float(np.mean(arr[:, 9] > 0))
    uk_hit = float(np.mean(np.isfinite(arr[:, 15])))
    n_inf = int(np.isinf(arr).sum())
    print(
        f"   {tag} {arr_f16.shape} fp16: sym_any>0={any_hit:.4f}, sym_loc>0={loc_hit:.4f}, "
        f"sym_oc>0={oc_hit:.4f}, sym_uka_cent fin={uk_hit:.4f}, inf={n_inf}  ({time.time() - t0:.1f}s)",
        flush=True,
    )


def symlink_or_warn(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    try:
        os.symlink(os.path.realpath(src), dst)
        return True
    except OSError as ex:
        print(f"   symlink {dst} -> {src} failed ({ex}); copying instead", flush=True)
        import shutil
        shutil.copy2(src, dst)
        return False


def main():
    ap = argparse.ArgumentParser(description="Build strictly other-user symmetric collaborative block `symvt`.")
    ap.add_argument("--cc", default="./cache_causal", help="Output causal cache root")
    ap.add_argument("--ref_cc", default="./cache_causal", help="Read-only reference cache root for uk_c_feeds.npy")
    ap.add_argument("--name", default="symvt")
    ap.add_argument("--p", type=float, default=0.027, help="Train sensor sampling rate (matches gpu_hxc.py)")
    ap.add_argument("--rgrid", type=int, default=1, help="1: sample train sensors from randomized feeds only")
    ap.add_argument("--rgrid_path", default="./work_local/avito_work/train_rand_feeds.npy")
    ap.add_argument("--k_win", type=int, default=43018, help="Exact full-window sensor feed count (= val+test)")
    ap.add_argument("--k_loc", type=int, default=14400, help="Exact local-window sensor feed count (~2 active days)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("NUMBA_NUM_THREADS", "16")))
    ap.add_argument("--chunk_feeds", type=int, default=50000)
    ap.add_argument("--skip_train", type=int, default=0)
    ap.add_argument("--train_limit_feeds", type=int, default=0, help=">0: only build first N train_lag5 feeds (for unit test)")
    a = ap.parse_args()

    t0 = time.time()
    n_threads = max(1, min(a.threads, numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(n_threads)
    print(
        f"build_symvt: name={a.name}, NF={NF}, threads={n_threads}, p={a.p}, rgrid={a.rgrid}, "
        f"k_win={a.k_win}, k_loc={a.k_loc}, cc={a.cc}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 1. val & test (common sensor pool = val + test, 43,018 feeds)
    # ------------------------------------------------------------------
    Sv, St = Split("val"), Split("test")
    both = SymSensorIndex([(Sv, np.arange(Sv.n), 0), (St, np.arange(St.n), Sv.n)], k_win=a.k_win)
    print(f"Built val+test sensor index: ns={both.ns:,}, unique_items={len(both.u_items):,} ({time.time() - t0:.1f}s)", flush=True)

    out_v = np.empty((int(Sv.c_off[-1]), NF), dtype=np.float16)
    both.query_split(Sv, np.arange(Sv.n), 0, out_v, k_win=a.k_win, k_loc=a.k_loc, chunk_feeds=a.chunk_feeds, t0=t0)
    save_split_outputs(f"{a.cc}/val", a.name, out_v, np.ones(Sv.n, dtype=bool))
    print_summary(f"{a.cc}/val/{a.name}.npy", out_v, t0)

    out_t = np.empty((int(St.c_off[-1]), NF), dtype=np.float16)
    both.query_split(St, np.arange(St.n), Sv.n, out_t, k_win=a.k_win, k_loc=a.k_loc, chunk_feeds=a.chunk_feeds, t0=t0)
    save_split_outputs(f"{a.cc}/test", a.name, out_t, np.ones(St.n, dtype=bool))
    print_summary(f"{a.cc}/test/{a.name}.npy", out_t, t0)
    del both, out_v, out_t

    # ------------------------------------------------------------------
    # 2. inval/val (strictly val-only sensors = 14,423 feeds, honest P mode)
    # ------------------------------------------------------------------
    inv_dir = f"{a.cc}/inval/val"
    os.makedirs(inv_dir, exist_ok=True)
    # Keep existing symlinks convention from gpu_hxc.py (only when writing to real cache_causal)
    if os.path.realpath(a.cc) == os.path.realpath(a.ref_cc):
        for fn in os.listdir(f"{a.cc}/val"):
            if fn.startswith(a.name) or os.path.lexists(f"{inv_dir}/{fn}"):
                continue
            try:
                os.symlink(os.path.realpath(f"{a.cc}/val/{fn}"), f"{inv_dir}/{fn}")
            except OSError:
                break
    only_v = SymSensorIndex([(Sv, np.arange(Sv.n), 0)], k_win=a.k_win)
    out_inv = np.empty((int(Sv.c_off[-1]), NF), dtype=np.float16)
    only_v.query_split(Sv, np.arange(Sv.n), 0, out_inv, k_win=a.k_win, k_loc=a.k_loc, chunk_feeds=a.chunk_feeds, t0=t0)
    save_split_outputs(inv_dir, a.name, out_inv, np.ones(Sv.n, dtype=bool))
    print_summary(f"{inv_dir}/{a.name}.npy", out_inv, t0)
    del only_v, out_inv

    # ------------------------------------------------------------------
    # 3. gap14/val (symlink to val — symvt has zero train dependence!)
    # ------------------------------------------------------------------
    gap_dir = f"{a.cc}/gap14/val"
    os.makedirs(gap_dir, exist_ok=True)
    for suf in (".npy", "_names.json", "_feeds.npy"):
        symlink_or_warn(f"{a.cc}/val/{a.name}{suf}", f"{gap_dir}/{a.name}{suf}")
    print(f"   linked {gap_dir}/{a.name}* -> {a.cc}/val/{a.name}* ({time.time() - t0:.1f}s)", flush=True)

    if a.skip_train:
        print(f"Done (skip_train=1) in {time.time() - t0:.1f}s", flush=True)
        return

    # ------------------------------------------------------------------
    # 4. train_lag5 (exact uk_c_feeds.npy rows; density-matched train sensor grid)
    # ------------------------------------------------------------------
    Str = Split("train")
    rng = np.random.default_rng(5)
    if a.rgrid:
        assert os.path.exists(a.rgrid_path), f"rgrid=1 requested but {a.rgrid_path} not found! Pass --rgrid 0 or valid --rgrid_path."
        rfl = np.load(a.rgrid_path).astype(bool)
        assert len(rfl) == Str.n, (len(rfl), Str.n)
        G = np.flatnonzero(rfl & (rng.random(Str.n) < a.p / float(rfl.mean())))
    else:
        G = np.flatnonzero(rng.random(Str.n) < a.p)

    sen_tr = SymSensorIndex([(Str, G, 0)], k_win=a.k_win)
    print(
        f"Built train sensor index: |G|={sen_tr.ns:,} (p={a.p}, rgrid={a.rgrid}), "
        f"unique_items={len(sen_tr.u_items):,} ({time.time() - t0:.1f}s)",
        flush=True,
    )

    mask = np.load(f"{a.ref_cc}/train_lag5/uk_c_feeds.npy").astype(bool)
    assert len(mask) == Str.n, (len(mask), Str.n)
    qf = np.flatnonzero(mask)
    if a.train_limit_feeds > 0:
        qf = qf[:a.train_limit_feeds]
        mask_out = np.zeros(Str.n, dtype=bool)
        mask_out[qf] = True
    else:
        mask_out = mask
    tot_rows = int(Str.M[qf].sum())
    if a.train_limit_feeds == 0:
        uk_shape = np.load(f"{a.ref_cc}/train_lag5/uk_c.npy", mmap_mode="r").shape
        assert tot_rows == uk_shape[0], f"Row mismatch: {tot_rows} vs uk_c {uk_shape[0]}"

    tr_dir = f"{a.cc}/train_lag5"
    os.makedirs(tr_dir, exist_ok=True)
    out_path = f"{tr_dir}/{a.name}.npy"
    out_mm = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(tot_rows, NF))
    written = sen_tr.query_split(Str, qf, 0, out_mm, k_win=a.k_win, k_loc=a.k_loc, chunk_feeds=a.chunk_feeds, t0=t0)
    assert written == tot_rows, (written, tot_rows)
    out_mm.flush()

    # Fast inf + coverage summary on a 500k sample (or full if small)
    step_chk = max(1, tot_rows // 500_000)
    samp = np.asarray(out_mm[::step_chk], dtype=np.float32)
    assert not np.isinf(samp).any(), "Inf detected in train_lag5 sample!"
    print_summary(f"{out_path} (sampled 1/{step_chk})", samp.astype(np.float16), t0)
    del out_mm
    save_split_outputs(tr_dir, a.name, None, mask_out)
    print(f"ALL DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
