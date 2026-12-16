"""Exact Infinite-Rank Graph I2I v3:
Strictly ZERO c_target labels, ZERO val/test multi-feed same-user future leak, ZERO 2-hop or pool self-bounce!

Fixes verified vs v1 & v2:
  1. Chronological Direction: h_item[0] is MOST RECENT -> i < j means tok[j] occurred BEFORE tok[i]
     (causal transition tok[j] -> tok[i]). Forward `h -> c` and backward `c -> h` are causally aligned.
  2. Swing Recency Window: Keeps MOST RECENT 128 events (`b = a + 128`, not `a = b - 128`).
  3. Cross-Split User Dedup & True Multi-User Guard:
     Deduplicates sequences by non-zero user_id across train + val + test (keeping latest causal timeline per user
     while preserving has_train=1 if the user appeared in train d<=train_max_day), tracks distinct sequence IDs
     (`first_seq != seq_id`) so repeated pairs inside 1 sequence never count as pair_cnt>=2, and enforces
     `act_uid != q_uid` in Swing & Conjunctive U2U CF.
  4. Strictly External 2-Hop Bridge Table:
     Excludes any bridge item `bid in H(f)` (`h_ht_k` lookup) when populating `ht_k`, guaranteeing every 2-hop
     bridge in Block 3 (`ex2_*`) and Block 5b (`pb2_spm_*`) satisfies `b not in H(f)` (zero 1-hop/self-history bounce).
  5. Exact Leave-One-Feed-Out Pool-Bridge Subtraction & On-the-Fly L2 Re-Norm:
     Enforces `(has_train == 1) | (distinct_feeds >= 2)` during pool CSR construction, stores raw summed pool
     weights `dw`, and during scoring subtracts the query feed's exact self-pool weight `1 / sqrt(M_f)` whenever
     `bid in cand(f)` (`self_pool_sub == 1`) before L2-normalizing over surviving `w_ext > 1e-5` external bridges.
     Eliminates 100% of single-feed pool self-bounce while preserving external co-impressions when `b in cand(f)`.
  6. SPPMI-Scaled Directional Transitions:
     Decomposes positive SPPMI `pmi` directionally via `wf = pmi * (dfwd / dwu)` and `wb = pmi * (dbwd / dwu)`,
     keeping forward/backward transitions on the exact popularity-debiased, corpus-depth-invariant SPPMI scale.
  7. Full Causal `train_lag5` Support:
     Builds `train_d5_8` (from `train_max_day=4, inc_val=False, inc_test=False`) and `train_d9_13` (from
     `train_max_day=8, inc_val=False, inc_test=False`) and stitches them into `{out_dir}/train_lag5/exact_i2i.npy`
     (+ `exact_i2i_feeds.npy` + `exact_i2i_names.json` + flat `exact_i2i_train_lag5.npy`).

Usage (on 63149117 with 64+ CPU threads):
  python build_exact_graph_i2i_v3.py --out_dir /workspace/avito/repr_exact_i2i_v3 --regimes val_G,val_P,test,train_lag5 --threads 64
"""
import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        os.environ["OMP_NUM_THREADS"] = sys.argv[_i + 1]
        os.environ["MKL_NUM_THREADS"] = sys.argv[_i + 1]
        os.environ["NUMBA_NUM_THREADS"] = sys.argv[_i + 1]

import numpy as np
from numba import njit, prange

# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in ("/workspace/avito/ops", "/workspace/avito/src", "./01_solution_code/feature_builders", "./01_solution_code/feature_builders/01_raw_to_cache", "./01_solution_code/feature_builders", "./01_solution_code/feature_builders/01_raw_to_cache"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from common import Split  # noqa: E402
from nn3_data import day_off  # noqa: E402
import build_beh_sppmi_w8 as spm  # noqa: E402

IB = 1 << 27
ET_W = np.array([0.8, 1.0, 1.3, 1.3, 1.3, 1.3, 2.0, 1.0, 2.0, 0.8, 2.0], dtype=np.float32)

FEAT_NAMES = [
    # Block 1: Exact 1-hop uncompressed SPPMI (7)
    "ex1_sum", "ex1_max", "ex1_top3", "ex1_rec", "ex1_hi", "ex1_nz", "ex1_mean_nz",
    # Block 2: Exact Directed Next-Item Transitions (8, SPPMI-scaled & PSI-safe!)
    "dir_pfwd_sum", "dir_pfwd_max", "dir_pfwd_rec", "dir_pfwd_hi",
    "dir_pbwd_sum", "dir_log_asym", "dir_asym_ratio", "dir_fwd_nz",
    # Block 3: Exact 2-hop Infinite-Rank SPPMI + Same-Cat Gate (9, strictly b not in H(f)!)
    "ex2_sum", "ex2_rec", "ex2_hi", "ex2_last5", "ex2_maxb", "ex2_nbridge",
    "ex2_sc_sum", "ex2_sc_rec", "ex2_sc_nbridge",
    # Block 4: Exact Alibaba Swing (5, cross-split user-deduped & uid != q_uid!)
    "sw_sum", "sw_max", "sw_rec", "sw_hi", "sw_nz",
    # Block 5: Exact Candidate-Pool Co-Impression Bridge (8, exact -1/sqrt(M) self-pool subtraction + L2 renorm!)
    "pb1_dir_sum", "pb1_dir_rec", "pb1_dir_hi", "pb1_dir_nz",
    "pb2_spm_sum", "pb2_spm_rec", "pb2_spm_hi", "pb2_spm_nz",
    # Block 6: Exact Candidate-to-Candidate Within-Feed SPPMI (4)
    "c2c_spm_mean", "c2c_spm_max", "c2c_spm_top3", "c2c_spm_nz",
    # Block 7: Conjunctive User-User Top-K CF (|H_f cap H_v| >= 2, uid != q_uid!) (3)
    "u2u_score_sum", "u2u_score_max", "u2u_n_users",
]
NF = len(FEAT_NAMES)

REGIME_SPECS = {
    "train_d5_8":  dict(split="train", q_min_day=5,  q_max_day=9,  train_max_day=4,  inc_val=False, inc_test=False),
    "train_d9_13": dict(split="train", q_min_day=10, q_max_day=99, train_max_day=8,  inc_val=False, inc_test=False),
    "val_G":       dict(split="val",   q_min_day=-1, q_max_day=99, train_max_day=8,  inc_val=True,  inc_test=True),
    "val_P":       dict(split="val",   q_min_day=-1, q_max_day=99, train_max_day=8,  inc_val=True,  inc_test=False),
    "test":        dict(split="test",  q_min_day=-1, q_max_day=99, train_max_day=13, inc_val=True,  inc_test=True),
}


def log(t0, *a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)


def _select_dedup_split_feeds(sp):
    """Keep ONLY the latest (max-ts) feed per non-zero user_id in val/test (blocks multi-feed self-leak!).
    Anonymous (user_id == 0) feeds are all kept as distinct timelines.
    """
    uid = np.asarray(sp.col("user_id"), np.int64)
    ts = np.asarray(sp.col("ts"), np.int64)
    fids = np.arange(sp.n, dtype=np.int64)
    key_u = np.where(uid != 0, uid, -(fids + 1))
    ord_ts = np.argsort(ts, kind="mergesort")
    f_t = fids[ord_ts]
    ku_t = key_u[ord_ts]
    ord_u = np.argsort(ku_t, kind="mergesort")
    f_s = f_t[ord_u]
    ku_s = ku_t[ord_u]
    keep = np.empty(len(ku_s), dtype=bool)
    keep[-1] = True
    keep[:-1] = ku_s[:-1] != ku_s[1:]
    return np.sort(f_s[keep])


def _collect_cross_split_dedup_sequences(Sr, fsel_tr_seq, inc_val, inc_test):
    """Collect causal history sequences across train + optional val + optional test:
    - All train sequences keep seq_is_tr=1; all val/test sequences have seq_is_tr=0.
    - Computes `swing_keep[s]` (True only on the single latest sequence per non-zero user_id across
      train + val + test) so no user ever appears twice in Swing/U2U postings.
    """
    val_fids = _select_dedup_split_feeds(Split("val")) if inc_val else np.empty(0, dtype=np.int64)
    test_fids = _select_dedup_split_feeds(Split("test")) if inc_test else np.empty(0, dtype=np.int64)

    it_parts, et_parts, off_parts, uid_parts, tr_parts = [], [], [], [], []
    cur_off = 0
    tr_uids_all = np.asarray(Sr.col("user_id"), np.int64)
    H_r = np.asarray(Sr.H, np.int64)
    hoff_r = Sr.h_off
    hi_r = Sr.col("h_item")
    he_r = Sr.col("h_et")
    for s in range(0, len(fsel_tr_seq), 250_000):
        fc = fsel_tr_seq[s:s + 250_000]
        hc = H_r[fc]
        n = int(hc.sum())
        if n == 0:
            continue
        so = np.zeros(len(fc) + 1, dtype=np.int64)
        np.cumsum(hc, out=so[1:])
        rows = np.repeat(hoff_r[fc], hc) + (np.arange(n, dtype=np.int64) - np.repeat(so[:-1], hc))
        it_parts.append(np.clip(np.asarray(hi_r[rows], np.int32), 0, IB - 1))
        et_parts.append(np.clip(np.asarray(he_r[rows], np.int8), 0, len(ET_W) - 1))
        off_parts.append(so[:-1] + cur_off)
        uid_parts.append(tr_uids_all[fc])
        tr_parts.append(np.ones(len(fc), dtype=np.int8))
        cur_off += n

    for sp_nm, inc, fs_d in (("val", inc_val, val_fids), ("test", inc_test, test_fids)):
        if not inc or len(fs_d) == 0:
            continue
        Sp = Split(sp_nm)
        Hs = np.asarray(Sp.H, np.int64)
        hs_c = Hs[fs_d]
        n = int(hs_c.sum())
        if n == 0:
            continue
        so = np.zeros(len(fs_d) + 1, dtype=np.int64)
        np.cumsum(hs_c, out=so[1:])
        rows = np.repeat(Sp.h_off[fs_d], hs_c) + (np.arange(n, dtype=np.int64) - np.repeat(so[:-1], hs_c))
        it_parts.append(np.clip(np.asarray(Sp.col("h_item")[rows], np.int32), 0, IB - 1))
        et_parts.append(np.clip(np.asarray(Sp.col("h_et")[rows], np.int8), 0, len(ET_W) - 1))
        off_parts.append(so[:-1] + cur_off)
        u_sp = np.asarray(Sp.col("user_id"), np.int64)[fs_d]
        uid_parts.append(u_sp)
        #  Fix 2: val/test sequences MUST have seq_is_tr=0 so edges occurring only in val/test require >=2 distinct users!
        tr_parts.append(np.zeros(len(fs_d), dtype=np.int8))
        cur_off += n

    if len(it_parts) == 0:
        return (
            np.empty(0, np.int32),
            np.empty(0, np.int8),
            np.zeros(1, np.int64),
            np.empty(0, np.int64),
            np.empty(0, np.int8),
            np.empty(0, np.bool_),
        )
    tok_it = np.concatenate(it_parts)
    tok_et = np.concatenate(et_parts)
    seq_uid = np.concatenate(uid_parts)
    seq_is_tr = np.concatenate(tr_parts)
    seq_off = np.empty(len(seq_uid) + 1, dtype=np.int64)
    p = 0
    for x in off_parts:
        seq_off[p:p + len(x)] = x
        p += len(x)
    seq_off[-1] = cur_off

    # Cross-split user dedup mask for Swing/U2U: keep ONLY the latest (last) sequence per non-zero user_id!
    n_s = len(seq_uid)
    idx_rev = np.arange(n_s - 1, -1, -1, dtype=np.int64)
    u_rev = seq_uid[idx_rev]
    key_rev = np.where(u_rev != 0, u_rev, -(idx_rev + 1))
    _, first_in_rev = np.unique(key_rev, return_index=True)
    swing_keep = np.zeros(n_s, dtype=np.bool_)
    swing_keep[idx_rev[first_in_rev]] = True
    return tok_it, tok_et, seq_off, seq_uid, seq_is_tr, swing_keep


@njit(nogil=True)
def _extract_query_directed_pairs_v3(tok_it, tok_et, seq_off, seq_is_tr, seq_base_id, q_flag, et_w, win):
    """Extract pairs touching q_flag.
    NOTE: index 0 is MOST RECENT, so for i < j, tok[j] happened BEFORE tok[i] (causal direction tok[j] -> tok[i]!).
    Stores (u < v, w_undir, w_causal_u_to_v_signed, signed_seq_id) where signed_seq_id = +(gid+1) if train else -(gid+1).
    """
    n_seq = len(seq_off) - 1
    cnt = 0
    for s in range(n_seq):
        a = seq_off[s]
        b = seq_off[s + 1]
        m = b - a
        if m > 512:
            m = 512
        for i in range(m):
            ti = tok_it[a + i]
            qi = q_flag[ti]
            lim = i + win + 1
            if lim > m:
                lim = m
            for j in range(i + 1, lim):
                tj = tok_it[a + j]
                if tj != ti and (qi or q_flag[tj]):
                    cnt += 1
    out_u = np.empty(cnt, dtype=np.int32)
    out_v = np.empty(cnt, dtype=np.int32)
    out_wu = np.empty(cnt, dtype=np.float32)
    out_wf = np.empty(cnt, dtype=np.float32)  # +w if u BEFORE v (u->v); -w if v BEFORE u (v->u)
    out_sid = np.empty(cnt, dtype=np.int32)   # +(global_seq+1) if train else -(global_seq+1)
    k = 0
    for s in range(n_seq):
        a = seq_off[s]
        b = seq_off[s + 1]
        gid = np.int32(seq_base_id + s + 1)
        signed_sid = gid if seq_is_tr[s] == 1 else -gid
        m = b - a
        if m > 512:
            m = 512
        for i in range(m):
            ti = tok_it[a + i]
            qi = q_flag[ti]
            wi = et_w[tok_et[a + i]]
            lim = i + win + 1
            if lim > m:
                lim = m
            for j in range(i + 1, lim):
                tj = tok_it[a + j]
                if tj == ti or not (qi or q_flag[tj]):
                    continue
                dist = float(j - i)
                w = math.sqrt(wi * et_w[tok_et[a + j]]) / dist
                w5 = w if (j - i) <= 5 else 0.0
                # i < j => tok[j] is OLDER (happened BEFORE tok[i]), so causal arrow is tj -> ti!
                if ti < tj:
                    # u = ti (newer), v = tj (older) => causal arrow is v -> u => negative!
                    out_u[k] = ti
                    out_v[k] = tj
                    out_wu[k] = w
                    out_wf[k] = -w5
                    out_sid[k] = signed_sid
                else:
                    # u = tj (older), v = ti (newer) => causal arrow is u -> v => positive!
                    out_u[k] = tj
                    out_v[k] = ti
                    out_wu[k] = w
                    out_wf[k] = w5
                    out_sid[k] = signed_sid
                k += 1
    return out_u, out_v, out_wu, out_wf, out_sid


@njit(nogil=True)
def _dedup_dir_pairs_v3(u_arr, v_arr, wu_arr, wf_arr, sid_arr):
    """Aggregate (u, v) pairs tracking total weight, fwd (u->v), bwd (v->u), multi_user (distinct seqs >= 2), and has_tr."""
    n = len(u_arr)
    if n == 0:
        z32 = np.empty(0, np.int32)
        zf = np.empty(0, np.float32)
        z8 = np.empty(0, np.int8)
        return z32, z32, zf, zf, zf, z8, z8
    keys = np.empty(n, dtype=np.int64)
    for i in range(n):
        keys[i] = (np.int64(u_arr[i]) << np.int64(28)) | np.int64(v_arr[i])
    order = np.argsort(keys)
    n_uniq = 1
    prev = keys[order[0]]
    for i in range(1, n):
        k = keys[order[i]]
        if k != prev:
            n_uniq += 1
            prev = k
    out_u = np.empty(n_uniq, dtype=np.int32)
    out_v = np.empty(n_uniq, dtype=np.int32)
    out_wu = np.empty(n_uniq, dtype=np.float32)
    out_fwd = np.empty(n_uniq, dtype=np.float32)
    out_bwd = np.empty(n_uniq, dtype=np.float32)
    out_multi = np.empty(n_uniq, dtype=np.int8)
    out_tr = np.empty(n_uniq, dtype=np.int8)
    mask28 = np.int64((1 << 28) - 1)
    idx0 = order[0]
    cur_k = keys[idx0]
    su = np.float64(wu_arr[idx0])
    fv0 = wf_arr[idx0]
    sf = np.float64(fv0) if fv0 > 0.0 else 0.0
    sb = np.float64(-fv0) if fv0 < 0.0 else 0.0
    s0 = sid_arr[idx0]
    first_sid = s0 if s0 >= 0 else -s0
    multi = np.int8(0)
    htr = np.int8(1 if s0 > 0 else 0)
    j = 0
    for i in range(1, n):
        idx = order[i]
        k = keys[idx]
        si = sid_arr[idx]
        abs_s = si if si >= 0 else -si
        if k == cur_k:
            su += np.float64(wu_arr[idx])
            fv = wf_arr[idx]
            if fv > 0.0:
                sf += np.float64(fv)
            elif fv < 0.0:
                sb += np.float64(-fv)
            if abs_s != first_sid:
                multi = np.int8(1)
            if si > 0:
                htr = np.int8(1)
        else:
            out_u[j] = np.int32(cur_k >> np.int64(28))
            out_v[j] = np.int32(cur_k & mask28)
            out_wu[j] = np.float32(su)
            out_fwd[j] = np.float32(sf)
            out_bwd[j] = np.float32(sb)
            out_multi[j] = multi
            out_tr[j] = htr
            j += 1
            cur_k = k
            su = np.float64(wu_arr[idx])
            fv = wf_arr[idx]
            sf = np.float64(fv) if fv > 0.0 else 0.0
            sb = np.float64(-fv) if fv < 0.0 else 0.0
            first_sid = abs_s
            multi = np.int8(0)
            htr = np.int8(1 if si > 0 else 0)
    out_u[j] = np.int32(cur_k >> np.int64(28))
    out_v[j] = np.int32(cur_k & mask28)
    out_wu[j] = np.float32(su)
    out_fwd[j] = np.float32(sf)
    out_bwd[j] = np.float32(sb)
    out_multi[j] = multi
    out_tr[j] = htr
    return out_u, out_v, out_wu, out_fwd, out_bwd, out_multi, out_tr


@njit(nogil=True)
def _build_topk_csr_v3(ua, ub, wp, wf_sppmi, wb_sppmi, q_map, n_q, topk):
    """Build 1-hop sorted CSR + top-K L2-normed SPPMI CSR.
    wf_sppmi and wb_sppmi are already SPPMI-scaled directional weights in [0, wp].
    """
    deg = np.zeros(n_q, dtype=np.int32)
    n_e = len(ua)
    for i in range(n_e):
        qa = q_map[ua[i]]
        qb = q_map[ub[i]]
        if qa >= 0:
            deg[qa] += 1
        if qb >= 0:
            deg[qb] += 1
    off = np.zeros(n_q + 1, dtype=np.int64)
    for q in range(n_q):
        off[q + 1] = off[q] + deg[q]
    tot = off[n_q]
    nb_id = np.empty(tot, dtype=np.int32)
    nb_w = np.empty(tot, dtype=np.float32)
    nb_fwd = np.empty(tot, dtype=np.float32)  # SPPMI-scaled causal q -> nb
    nb_bwd = np.empty(tot, dtype=np.float32)  # SPPMI-scaled causal nb -> q
    cur = off[:-1].copy()
    for i in range(n_e):
        a = ua[i]
        b = ub[i]
        w = wp[i]
        f = wf_sppmi[i]   # causal a -> b
        bw = wb_sppmi[i]  # causal b -> a
        qa = q_map[a]
        if qa >= 0:
            p = cur[qa]
            nb_id[p] = b
            nb_w[p] = w
            nb_fwd[p] = f
            nb_bwd[p] = bw
            cur[qa] = p + 1
        qb = q_map[b]
        if qb >= 0:
            p = cur[qb]
            nb_id[p] = a
            nb_w[p] = w
            nb_fwd[p] = bw
            nb_bwd[p] = f
            cur[qb] = p + 1

    tk_off = np.zeros(n_q + 1, dtype=np.int64)
    for q in range(n_q):
        cnt = deg[q]
        tk_off[q + 1] = tk_off[q] + (cnt if cnt < topk else topk)
    tk_id = np.empty(tk_off[n_q], dtype=np.int32)
    tk_wn = np.empty(tk_off[n_q], dtype=np.float32)
    for q in range(n_q):
        a = off[q]
        b = off[q + 1]
        cnt = b - a
        if cnt == 0:
            continue
        sl_w = nb_w[a:b]
        sl_id = nb_id[a:b]
        sl_f = nb_fwd[a:b]
        sl_bw = nb_bwd[a:b]
        ik = np.arange(cnt, dtype=np.int64) if cnt <= topk else np.argsort(-sl_w)[:topk]
        s2 = 0.0
        for t in range(len(ik)):
            v = float(sl_w[ik[t]])
            s2 += v * v
        inv_n = 1.0 / math.sqrt(s2) if s2 > 1e-12 else 0.0
        ta = tk_off[q]
        for t in range(len(ik)):
            ii = ik[t]
            tk_id[ta + t] = sl_id[ii]
            tk_wn[ta + t] = np.float32(float(sl_w[ii]) * inv_n)
        ord_id = np.argsort(sl_id)
        nb_id[a:b] = sl_id[ord_id].copy()
        nb_w[a:b] = sl_w[ord_id].copy()
        nb_fwd[a:b] = sl_f[ord_id].copy()
        nb_bwd[a:b] = sl_bw[ord_id].copy()
    return off, nb_id, nb_w, nb_fwd, nb_bwd, tk_off, tk_id, tk_wn


@njit(nogil=True)
def _extract_pool_pairs_v3(c_item, M_arr, c_off, fids, c_qmap, pb_q_allow, hist_active, is_tr_val, fid_base):
    """Extract candidate-pool co-impression pairs strictly for cold/low-history query candidates (pb_q_allow[ci])
    and history-active bridge items (hist_active[bj]), eliminating 95%+ redundant popular-item pairs.
    """
    nf = len(fids)
    hb_buf = np.empty(300, dtype=np.int32)
    q_buf = np.empty(300, dtype=np.int32)
    q_c_buf = np.empty(300, dtype=np.int32)
    cnt = 0
    for idx in range(nf):
        f = fids[idx]
        m = int(M_arr[f])
        if m <= 1:
            continue
        r0 = c_off[f]
        nq = 0
        nhb = 0
        for i in range(m):
            it = c_item[r0 + i]
            if pb_q_allow[it]:
                nq += 1
            if hist_active[it] and nhb < 96:
                nhb += 1
        if nq > 0 and nhb > 0:
            cnt += nq * nhb
    out_q = np.empty(cnt, dtype=np.int32)
    out_b = np.empty(cnt, dtype=np.int32)
    out_w = np.empty(cnt, dtype=np.float32)
    out_fid = np.empty(cnt, dtype=np.int32)
    k = 0
    for idx in range(nf):
        f = fids[idx]
        m = int(M_arr[f])
        if m <= 1:
            continue
        r0 = c_off[f]
        nq = 0
        nhb = 0
        for i in range(m):
            it = c_item[r0 + i]
            if pb_q_allow[it]:
                q_buf[nq] = c_qmap[it]
                q_c_buf[nq] = it
                nq += 1
            if hist_active[it] and nhb < 96:
                hb_buf[nhb] = it
                nhb += 1
        if nq == 0 or nhb == 0:
            continue
        w = np.float32(1.0 / math.sqrt(float(m)))
        gfid = np.int32(fid_base + int(f) + 1)
        sfid = gfid if is_tr_val == 1 else -gfid
        for i in range(nq):
            qi = q_buf[i]
            ci = q_c_buf[i]
            for j in range(nhb):
                bj = hb_buf[j]
                if bj == ci:
                    continue
                out_q[k] = qi
                out_b[k] = bj
                out_w[k] = w
                out_fid[k] = sfid
                k += 1
    return out_q[:k], out_b[:k], out_w[:k], out_fid[:k]


@njit(nogil=True)
def _dedup_pool_bkt_topk_nb(pq, pb, pw, pfid, topk):
    """Deduplicate (cq_idx, bridge_item) within one hash bucket, enforce (has_tr | distinct_feeds >= 2),
    and return compact top-K raw weights per unique cq_idx in this bucket.
    """
    n = len(pq)
    if n == 0:
        z32 = np.empty(0, np.int32)
        zf = np.empty(0, np.float32)
        return z32, z32, z32, zf
    keys = np.empty(n, dtype=np.int64)
    for i in range(n):
        keys[i] = (np.int64(pq[i]) << np.int64(28)) | np.int64(pb[i])
    order = np.argsort(keys)
    f0 = pfid[order[0]]
    cur_k = keys[order[0]]
    first_fid = f0 if f0 >= 0 else -f0
    multi = False
    htr = f0 > 0
    n_keep = 0
    for i in range(1, n):
        idx = order[i]
        k = keys[idx]
        fi = pfid[idx]
        abs_f = fi if fi >= 0 else -fi
        if k == cur_k:
            if abs_f != first_fid:
                multi = True
            if fi > 0:
                htr = True
        else:
            if htr or multi:
                n_keep += 1
            cur_k = k
            first_fid = abs_f
            multi = False
            htr = fi > 0
    if htr or multi:
        n_keep += 1
    if n_keep == 0:
        z32 = np.empty(0, np.int32)
        zf = np.empty(0, np.float32)
        return z32, z32, z32, zf
    du = np.empty(n_keep, dtype=np.int32)
    dv = np.empty(n_keep, dtype=np.int32)
    dw = np.empty(n_keep, dtype=np.float32)
    mask28 = np.int64((1 << 28) - 1)
    idx0 = order[0]
    cur_k = keys[idx0]
    acc = np.float64(pw[idx0])
    f0 = pfid[idx0]
    first_fid = f0 if f0 >= 0 else -f0
    multi = False
    htr = f0 > 0
    j = 0
    for i in range(1, n):
        idx = order[i]
        k = keys[idx]
        fi = pfid[idx]
        abs_f = fi if fi >= 0 else -fi
        if k == cur_k:
            acc += np.float64(pw[idx])
            if abs_f != first_fid:
                multi = True
            if fi > 0:
                htr = True
        else:
            if htr or multi:
                du[j] = np.int32(cur_k >> np.int64(28))
                dv[j] = np.int32(cur_k & mask28)
                dw[j] = np.float32(acc)
                j += 1
            cur_k = k
            acc = np.float64(pw[idx])
            first_fid = abs_f
            multi = False
            htr = fi > 0
    if htr or multi:
        du[j] = np.int32(cur_k >> np.int64(28))
        dv[j] = np.int32(cur_k & mask28)
        dw[j] = np.float32(acc)

    # Extract top-K per unique du run inside this bucket
    n_u = 1
    for i in range(1, n_keep):
        if du[i] != du[i - 1]:
            n_u += 1
    u_ids = np.empty(n_u, dtype=np.int32)
    u_cnts = np.empty(n_u, dtype=np.int32)
    tot_tk = 0
    i = 0
    ui = 0
    while i < n_keep:
        q = du[i]
        e = i + 1
        while e < n_keep and du[e] == q:
            e += 1
        c = e - i
        kc = c if c < topk else topk
        u_ids[ui] = q
        u_cnts[ui] = kc
        tot_tk += kc
        ui += 1
        i = e
    tk_id = np.empty(tot_tk, dtype=np.int32)
    tk_w = np.empty(tot_tk, dtype=np.float32)
    i = 0
    pos = 0
    while i < n_keep:
        q = du[i]
        e = i + 1
        while e < n_keep and du[e] == q:
            e += 1
        c = e - i
        sl_id = dv[i:e]
        sl_w = dw[i:e]
        ik = np.arange(c, dtype=np.int64) if c <= topk else np.argsort(-sl_w)[:topk]
        for t in range(len(ik)):
            ii = ik[t]
            tk_id[pos + t] = sl_id[ii]
            tk_w[pos + t] = np.float32(sl_w[ii])
        pos += len(ik)
        i = e
    return u_ids, u_cnts, tk_id, tk_w


@njit(nogil=True)
def _build_user_postings_v3(tok_it, seq_off, seq_uid, swing_keep, q_map, n_q, max_u_per_item=96):
    """Build per-query-item posting list of active sequences (strictly cross-split user-deduped via swing_keep!)
    + their user_id (for strict s_uid != q_uid!) and keep MOST RECENT 128 events (`b = a + 128`, BUG 2 FIXED!).
    """
    n_seq = len(seq_off) - 1
    cnt = np.zeros(n_q, dtype=np.int32)
    seen = np.full(n_q, -1, dtype=np.int32)
    for s in range(n_seq):
        if not swing_keep[s]:
            continue
        a = seq_off[s]
        b = seq_off[s + 1]
        for p in range(a, b):
            q = q_map[tok_it[p]]
            if q >= 0 and seen[q] != s:
                seen[q] = s
                cnt[q] += 1

    off = np.zeros(n_q + 1, dtype=np.int64)
    for q in range(n_q):
        c = cnt[q]
        off[q + 1] = off[q] + (c if c < max_u_per_item else max_u_per_item)
    u_post = np.empty(off[n_q], dtype=np.int32)
    cur = off[:-1].copy()
    seen[:] = -1
    for s in range(n_seq - 1, -1, -1):
        if not swing_keep[s]:
            continue
        a = seq_off[s]
        b = seq_off[s + 1]
        for p in range(a, b):
            q = q_map[tok_it[p]]
            if q >= 0 and seen[q] != s:
                seen[q] = s
                if cur[q] < off[q + 1]:
                    u_post[cur[q]] = s
                    cur[q] += 1
    for q in range(n_q):
        a = off[q]
        b = off[q + 1]
        if b - a > 1:
            u_post[a:b].sort()

    active_seq = np.zeros(n_seq, dtype=np.bool_)
    for i in range(len(u_post)):
        active_seq[u_post[i]] = True
    seq_map = np.full(n_seq, -1, dtype=np.int32)
    n_act = 0
    for s in range(n_seq):
        if active_seq[s]:
            seq_map[s] = n_act
            n_act += 1
    for i in range(len(u_post)):
        u_post[i] = seq_map[u_post[i]]

    act_uid = np.empty(n_act, dtype=np.int64)
    s_off = np.zeros(n_act + 1, dtype=np.int64)
    for s in range(n_seq):
        as_id = seq_map[s]
        if as_id >= 0:
            act_uid[as_id] = seq_uid[s]
            m = seq_off[s + 1] - seq_off[s]
            if m > 128:
                m = 128
            s_off[as_id + 1] = m
    for a_i in range(n_act):
        s_off[a_i + 1] += s_off[a_i]
    s_items = np.empty(s_off[n_act], dtype=np.int32)
    s_len = np.empty(n_act, dtype=np.int32)
    for s in range(n_seq):
        as_id = seq_map[s]
        if as_id < 0:
            continue
        a = seq_off[s]
        b = seq_off[s + 1]
        # BUG 2 FIXED: index 0 (a) is MOST RECENT -> keep [a : a + 128]!
        m = b - a
        if m > 128:
            b = a + 128
            m = 128
        dst = s_off[as_id]
        tmp = tok_it[a:b].copy()
        tmp.sort()
        prev = -1
        k = 0
        for i in range(m):
            v = tmp[i]
            if v != prev:
                s_items[dst + k] = v
                prev = v
                k += 1
        s_len[as_id] = k
    return off, u_post, act_uid, s_off, s_len, s_items


@njit(nogil=True)
def _bsearch_i32(arr, lo, hi, target):
    l = lo
    r = hi - 1
    while l <= r:
        mid = (l + r) >> 1
        v = arr[mid]
        if v == target:
            return mid
        elif v < target:
            l = mid + 1
        else:
            r = mid - 1
    return -1


@njit(nogil=True)
def _sorted_inter_cnt(a, a0, alen, b, b0, blen):
    i = 0
    j = 0
    c = 0
    while i < alen and j < blen:
        va = a[a0 + i]
        vb = b[b0 + j]
        if va == vb:
            c += 1
            i += 1
            j += 1
        elif va < vb:
            i += 1
        else:
            j += 1
    return c


@njit(parallel=True, nogil=True)
def _score_feeds_v3(
    q_fids, q_row_off, c_off, h_off, c_item, h_item, h_et, c_cat, h_cat, q_uid_arr, q_map, c_qmap,
    e1_off, e1_id, e1_w, e1_fwd, e1_bwd,
    tk_off, tk_id, tk_wn,
    up_off, u_post, act_uid, s_off, s_len, s_items,
    pb_off, pb_id, pb_w,
    self_pool_sub,
    out
):
    HT_SZ = 32768
    HT_MASK = HT_SZ - 1
    C_SZ = 1024
    C_MASK = C_SZ - 1
    U_SZ = 8192
    U_MASK = U_SZ - 1
    nqf = len(q_fids)

    for q_idx in prange(nqf):
        f = q_fids[q_idx]
        c0 = c_off[f]
        c1 = c_off[f + 1]
        m = c1 - c0
        out_r0 = q_row_off[q_idx]
        h0 = h_off[f]
        h1 = h_off[f + 1]
        nh = h1 - h0
        if m == 0 or nh == 0:
            continue
        uf = q_uid_arr[f]

        # 1. Own candidate hash set (for exact -1/sqrt(M_f) self-pool subtraction!)
        cand_ht = np.full(C_SZ, -1, dtype=np.int32)
        for j in range(m):
            ci = c_item[c0 + j]
            sl = ((np.uint32(ci) * np.uint32(2654435761)) >> np.uint32(22)) & C_MASK
            while cand_ht[sl] != -1 and cand_ht[sl] != ci:
                sl = (sl + 1) & C_MASK
            cand_ht[sl] = ci

        # 2. Deduplicate user history (s=0 is MOST RECENT!)
        uh_id = np.empty(nh, dtype=np.int32)
        uh_q = np.empty(nh, dtype=np.int32)
        uh_rec = np.empty(nh, dtype=np.float32)
        uh_hi = np.empty(nh, dtype=np.float32)
        uh_l5 = np.empty(nh, dtype=np.float32)
        uh_cat = np.empty(nh, dtype=np.int8)
        uh_cnt = 0
        h_ht_k = np.full(1024, -1, dtype=np.int32)
        h_ht_v = np.zeros(1024, dtype=np.int32)
        for s in range(nh):
            hi = h_item[h0 + s]
            et = h_et[h0 + s]
            hc = h_cat[h0 + s]
            is_hi = 1.0 if (et != 1 and et != 10) else 0.0
            rw = math.exp(-float(s) / 12.0)
            l5 = 1.0 if s < 5 else 0.0
            sl = ((np.uint32(hi) * np.uint32(2654435761)) >> np.uint32(22)) & 1023
            while h_ht_k[sl] != -1 and h_ht_k[sl] != hi:
                sl = (sl + 1) & 1023
            if h_ht_k[sl] == -1:
                h_ht_k[sl] = hi
                h_ht_v[sl] = uh_cnt
                uh_id[uh_cnt] = hi
                uh_q[uh_cnt] = q_map[hi]
                uh_rec[uh_cnt] = np.float32(rw)
                uh_hi[uh_cnt] = np.float32(is_hi)
                uh_l5[uh_cnt] = np.float32(l5)
                uh_cat[uh_cnt] = hc
                uh_cnt += 1
            else:
                idx = h_ht_v[sl]
                if rw > uh_rec[idx]:
                    uh_rec[idx] = np.float32(rw)
                if is_hi > uh_hi[idx]:
                    uh_hi[idx] = np.float32(is_hi)
                if l5 > uh_l5[idx]:
                    uh_l5[idx] = np.float32(l5)

        # 3. Build user's 1-hop SPPMI bridge hash table STRICTLY excluding b in H(f)
        ht_k = np.full(HT_SZ, -1, dtype=np.int32)
        ht_sum = np.zeros(HT_SZ, dtype=np.float32)
        ht_rec = np.zeros(HT_SZ, dtype=np.float32)
        ht_hi = np.zeros(HT_SZ, dtype=np.float32)
        ht_l5 = np.zeros(HT_SZ, dtype=np.float32)
        ht_max = np.zeros(HT_SZ, dtype=np.float32)
        ht_cmask = np.zeros(HT_SZ, dtype=np.uint64)
        used_n = 0
        for u_i in range(uh_cnt):
            qh = uh_q[u_i]
            if qh < 0:
                continue
            ta = tk_off[qh]
            tb = tk_off[qh + 1]
            rw = uh_rec[u_i]
            hw = uh_hi[u_i]
            l5 = uh_l5[u_i]
            hc = uh_cat[u_i]
            cbit = np.uint64(1) << np.uint64(hc & 63) if hc >= 0 else np.uint64(0)
            for p in range(ta, tb):
                bid = tk_id[p]
                #  SURGICAL FIX 1: Skip any bridge item bid that is already in feed f's direct history H(f)!
                hsl = ((np.uint32(bid) * np.uint32(2654435761)) >> np.uint32(22)) & 1023
                while h_ht_k[hsl] != -1 and h_ht_k[hsl] != bid:
                    hsl = (hsl + 1) & 1023
                if h_ht_k[hsl] == bid:
                    continue
                w = tk_wn[p]
                sl = ((np.uint32(bid) * np.uint32(2654435761)) >> np.uint32(17)) & HT_MASK
                probes = 0
                while ht_k[sl] != -1 and ht_k[sl] != bid and probes < 64:
                    sl = (sl + 1) & HT_MASK
                    probes += 1
                if probes >= 64:
                    continue
                if ht_k[sl] == -1:
                    if used_n >= 24000:
                        continue
                    ht_k[sl] = bid
                    used_n += 1
                ht_sum[sl] += w
                ht_rec[sl] += w * rw
                ht_cmask[sl] |= cbit
                if hw > 0.0:
                    ht_hi[sl] += w
                if l5 > 0.0:
                    ht_l5[sl] += w
                if w > ht_max[sl]:
                    ht_max[sl] = w

        # 4. Build Conjunctive User-User neighbor map (neighbor users v != uf with >= 2 shared history items!)
        u_ht_k = np.full(U_SZ, -1, dtype=np.int32)
        u_ht_cnt = np.zeros(U_SZ, dtype=np.int16)
        u_ht_w = np.zeros(U_SZ, dtype=np.float32)
        u_used = 0
        h_lim = uh_cnt if uh_cnt < 32 else 32
        for u_i in range(h_lim):
            qh = uh_q[u_i]
            if qh < 0:
                continue
            ua0 = up_off[qh]
            ua1 = up_off[qh + 1]
            idf_h = 1.0 / math.log(float(ua1 - ua0) + 3.0)
            rw = float(uh_rec[u_i])
            for p in range(ua0, ua1):
                as_id = u_post[p]
                if uf != 0 and act_uid[as_id] == uf:
                    continue
                sl = ((np.uint32(as_id) * np.uint32(2654435761)) >> np.uint32(19)) & U_MASK
                probes = 0
                while u_ht_k[sl] != -1 and u_ht_k[sl] != as_id and probes < 32:
                    sl = (sl + 1) & U_MASK
                    probes += 1
                if probes >= 32:
                    continue
                if u_ht_k[sl] == -1:
                    if u_used >= 6000:
                        continue
                    u_ht_k[sl] = as_id
                    u_used += 1
                u_ht_cnt[sl] += 1
                u_ht_w[sl] += np.float32(idf_h * (0.5 + 0.5 * rw))

        shared_u = np.empty(32, dtype=np.int32)
        w_self_pool = (1.0 / math.sqrt(float(m))) if (self_pool_sub == 1 and m > 1) else 0.0

        # 5. Score EVERY candidate c in feed f!
        for j in range(m):
            src_row = c0 + j
            row = out_r0 + j
            ci = c_item[src_row]
            qc = q_map[ci]
            cqi = c_qmap[ci]
            cc = c_cat[src_row]
            cc_bit = np.uint64(1) << np.uint64(cc & 63) if cc >= 0 else np.uint64(0)

            if qc >= 0:
                # ---- Block 1 & Block 2: Exact 1-Hop SPPMI & SPPMI-Scaled Causal Directed Transitions ----
                ea = e1_off[qc]
                eb = e1_off[qc + 1]
                if eb > ea:
                    s1 = 0.0; m1 = 0.0; t1 = 0.0; t2 = 0.0; t3 = 0.0; r1 = 0.0; hi1 = 0.0; nz1 = 0
                    fs = 0.0; fm = 0.0; fr = 0.0; fhi = 0.0; bs = 0.0; fnz = 0
                    for u_i in range(uh_cnt):
                        hi = uh_id[u_i]
                        if hi == ci:
                            continue
                        pos = _bsearch_i32(e1_id, ea, eb, hi)
                        if pos >= 0:
                            w = float(e1_w[pos])
                            s1 += w
                            if w > m1:
                                m1 = w
                            if w > t1:
                                t3 = t2; t2 = t1; t1 = w
                            elif w > t2:
                                t3 = t2; t2 = w
                            elif w > t3:
                                t3 = w
                            rw = float(uh_rec[u_i])
                            r1 += w * rw
                            if uh_hi[u_i] > 0.0:
                                hi1 += w
                            nz1 += 1
                            # In CSR for qc, e1_bwd[pos] = SPPMI-scaled causal (hi -> qc) = forward!
                            wf = float(e1_bwd[pos])
                            wb = float(e1_fwd[pos])
                            if wf > 0.0:
                                fs += wf
                                if wf > fm:
                                    fm = wf
                                fr += wf * rw
                                if uh_hi[u_i] > 0.0:
                                    fhi += wf
                                fnz += 1
                            if wb > 0.0:
                                bs += wb
                    out[row, 0] = math.log1p(s1)
                    out[row, 1] = m1
                    out[row, 2] = (t1 + t2 + t3) / 3.0
                    out[row, 3] = math.log1p(r1)
                    out[row, 4] = math.log1p(hi1)
                    out[row, 5] = float(nz1)
                    out[row, 6] = s1 / float(nz1) if nz1 > 0 else 0.0
                    out[row, 7] = math.log1p(fs)
                    out[row, 8] = math.log1p(fm)
                    out[row, 9] = math.log1p(fr)
                    out[row, 10] = math.log1p(fhi)
                    out[row, 11] = math.log1p(bs)
                    out[row, 12] = math.log((fs + 0.5) / (bs + 0.5))
                    out[row, 13] = (fs - bs) / (fs + bs + 0.5)
                    out[row, 14] = float(fnz)

                    # ---- Block 6: Exact Candidate-to-Candidate Within-Feed SPPMI (c2c) ----
                    cs = 0.0; cmx = 0.0; ct1 = 0.0; ct2 = 0.0; ct3 = 0.0; cnz = 0
                    for j2 in range(m):
                        if j2 == j:
                            continue
                        cj = c_item[c0 + j2]
                        if cj == ci:
                            continue
                        pos2 = _bsearch_i32(e1_id, ea, eb, cj)
                        if pos2 >= 0:
                            w2 = float(e1_w[pos2])
                            cs += w2
                            if w2 > cmx:
                                cmx = w2
                            if w2 > ct1:
                                ct3 = ct2; ct2 = ct1; ct1 = w2
                            elif w2 > ct2:
                                ct3 = ct2; ct2 = w2
                            elif w2 > ct3:
                                ct3 = w2
                            cnz += 1
                    out[row, 37] = cs / float(m - 1) if m > 1 else 0.0
                    out[row, 38] = cmx
                    out[row, 39] = (ct1 + ct2 + ct3) / 3.0
                    out[row, 40] = float(cnz) / float(m - 1) if m > 1 else 0.0

                # ---- Block 3: Exact 2-Hop Infinite-Rank SPPMI + Same-Category Gate ----
                ta = tk_off[qc]
                tb = tk_off[qc + 1]
                if tb > ta:
                    s2 = 0.0; r2 = 0.0; h2 = 0.0; l52 = 0.0; mb2 = 0.0; nb2 = 0
                    sc_s2 = 0.0; sc_r2 = 0.0; sc_nb = 0
                    for p in range(ta, tb):
                        bid = tk_id[p]
                        if bid == ci:
                            continue
                        w = float(tk_wn[p])
                        sl = ((np.uint32(bid) * np.uint32(2654435761)) >> np.uint32(17)) & HT_MASK
                        probes = 0
                        while ht_k[sl] != -1 and ht_k[sl] != bid and probes < 64:
                            sl = (sl + 1) & HT_MASK
                            probes += 1
                        if probes < 64 and ht_k[sl] == bid:
                            s2 += w * float(ht_sum[sl])
                            r2 += w * float(ht_rec[sl])
                            h2 += w * float(ht_hi[sl])
                            l52 += w * float(ht_l5[sl])
                            v = w * float(ht_max[sl])
                            if v > mb2:
                                mb2 = v
                            nb2 += 1
                            if (ht_cmask[sl] & cc_bit) != np.uint64(0):
                                sc_s2 += w * float(ht_sum[sl])
                                sc_r2 += w * float(ht_rec[sl])
                                sc_nb += 1
                    out[row, 15] = math.log1p(s2)
                    out[row, 16] = math.log1p(r2)
                    out[row, 17] = math.log1p(h2)
                    out[row, 18] = math.log1p(l52)
                    out[row, 19] = mb2
                    out[row, 20] = float(nb2)
                    out[row, 21] = math.log1p(sc_s2)
                    out[row, 22] = math.log1p(sc_r2)
                    out[row, 23] = float(sc_nb)

                # ---- Block 4 (Swing) + Block 7 (Conjunctive User-User CF |H_f cap H_v| >= 2) ----
                ua0 = up_off[qc]
                ua1 = up_off[qc + 1]
                if ua1 > ua0:
                    u2u_s = 0.0; u2u_m = 0.0; u2u_n = 0
                    for p in range(ua0, ua1):
                        as_id = u_post[p]
                        if uf != 0 and act_uid[as_id] == uf:
                            continue
                        sl = ((np.uint32(as_id) * np.uint32(2654435761)) >> np.uint32(19)) & U_MASK
                        probes = 0
                        while u_ht_k[sl] != -1 and u_ht_k[sl] != as_id and probes < 32:
                            sl = (sl + 1) & U_MASK
                            probes += 1
                        if probes < 32 and u_ht_k[sl] == as_id and u_ht_cnt[sl] >= 2:
                            sc_u = float(u_ht_w[sl]) * float(u_ht_cnt[sl]) / math.sqrt(float(s_len[as_id]) + 5.0)
                            u2u_s += sc_u
                            if sc_u > u2u_m:
                                u2u_m = sc_u
                            u2u_n += 1
                    out[row, 41] = math.log1p(u2u_s)
                    out[row, 42] = math.log1p(u2u_m)
                    out[row, 43] = float(u2u_n)

                if ua1 - ua0 >= 2:
                    sw_s = 0.0; sw_m = 0.0; sw_r = 0.0; sw_h = 0.0; sw_n = 0
                    for u_i in range(uh_cnt):
                        qh = uh_q[u_i]
                        if qh < 0 or uh_id[u_i] == ci:
                            continue
                        ub0 = up_off[qh]
                        ub1 = up_off[qh + 1]
                        if ub1 - ub0 < 2:
                            continue
                        i1 = ua0; i2 = ub0; ns = 0
                        while i1 < ua1 and i2 < ub1:
                            u1 = u_post[i1]
                            u2 = u_post[i2]
                            if u1 == u2:
                                if (uf == 0 or act_uid[u1] != uf) and ns < 24:
                                    shared_u[ns] = u1
                                    ns += 1
                                i1 += 1
                                i2 += 1
                            elif u1 < u2:
                                i1 += 1
                            else:
                                i2 += 1
                        if ns >= 2:
                            sc = 0.0
                            for a_idx in range(ns):
                                u_a = shared_u[a_idx]
                                sa0 = s_off[u_a]
                                sal = s_len[u_a]
                                for b_idx in range(a_idx + 1, ns):
                                    u_b = shared_u[b_idx]
                                    inter = _sorted_inter_cnt(s_items, sa0, sal, s_items, s_off[u_b], s_len[u_b])
                                    sc += 1.0 / (1.0 + float(inter))
                            sw_s += sc
                            if sc > sw_m:
                                sw_m = sc
                            sw_r += sc * float(uh_rec[u_i])
                            if uh_hi[u_i] > 0.0:
                                sw_h += sc
                            sw_n += 1
                    out[row, 24] = math.log1p(sw_s)
                    out[row, 25] = math.log1p(sw_m)
                    out[row, 26] = math.log1p(sw_r)
                    out[row, 27] = math.log1p(sw_h)
                    out[row, 28] = float(sw_n)

            # ---- Block 5: Exact Candidate-Pool Co-Impression Bridge subtraction + L2 renorm!) ----
            if cqi >= 0:
                pa = pb_off[cqi]
                pb = pb_off[cqi + 1]
                if pb > pa:
                    # Pass 1: compute L2 norm strictly over external co-impression weight (raw - w_self_pool if in_self)!
                    s2_ext = 0.0
                    for p in range(pa, pb):
                        bid = pb_id[p]
                        w_ext = float(pb_w[p])
                        if w_self_pool > 0.0:
                            csl = ((np.uint32(bid) * np.uint32(2654435761)) >> np.uint32(22)) & C_MASK
                            in_self = False
                            while cand_ht[csl] != -1:
                                if cand_ht[csl] == bid:
                                    in_self = True
                                    break
                                csl = (csl + 1) & C_MASK
                            if in_self:
                                w_ext -= w_self_pool
                        if w_ext > 1e-5:
                            s2_ext += w_ext * w_ext

                    if s2_ext > 1e-12:
                        inv_n = 1.0 / math.sqrt(s2_ext)
                        d_s = 0.0; d_r = 0.0; d_h = 0.0; d_n = 0
                        p_s = 0.0; p_r = 0.0; p_h = 0.0; p_n = 0
                        for p in range(pa, pb):
                            bid = pb_id[p]
                            w_ext = float(pb_w[p])
                            if w_self_pool > 0.0:
                                csl = ((np.uint32(bid) * np.uint32(2654435761)) >> np.uint32(22)) & C_MASK
                                in_self = False
                                while cand_ht[csl] != -1:
                                    if cand_ht[csl] == bid:
                                        in_self = True
                                        break
                                    csl = (csl + 1) & C_MASK
                                if in_self:
                                    w_ext -= w_self_pool
                            if w_ext <= 1e-5:
                                continue
                            w = w_ext * inv_n
                            hsl = ((np.uint32(bid) * np.uint32(2654435761)) >> np.uint32(22)) & 1023
                            while h_ht_k[hsl] != -1 and h_ht_k[hsl] != bid:
                                hsl = (hsl + 1) & 1023
                            if h_ht_k[hsl] == bid:
                                uidx = h_ht_v[hsl]
                                d_s += w
                                d_r += w * float(uh_rec[uidx])
                                if uh_hi[uidx] > 0.0:
                                    d_h += w
                                d_n += 1
                            sl = ((np.uint32(bid) * np.uint32(2654435761)) >> np.uint32(17)) & HT_MASK
                            probes = 0
                            while ht_k[sl] != -1 and ht_k[sl] != bid and probes < 64:
                                sl = (sl + 1) & HT_MASK
                                probes += 1
                            if probes < 64 and ht_k[sl] == bid:
                                p_s += w * float(ht_sum[sl])
                                p_r += w * float(ht_rec[sl])
                                p_h += w * float(ht_hi[sl])
                                p_n += 1
                        out[row, 29] = math.log1p(d_s)
                        out[row, 30] = math.log1p(d_r)
                        out[row, 31] = math.log1p(d_h)
                        out[row, 32] = float(d_n)
                        out[row, 33] = math.log1p(p_s)
                        out[row, 34] = math.log1p(p_r)
                        out[row, 35] = math.log1p(p_h)
                        out[row, 36] = float(p_n)


def build_one_regime(
    reg_name, out_dir, threads, window=8, k_shift=5.0, alpha=0.75, topk=64,
    max_train_feeds=0, query_fids_override=None, save_file=True
):
    t0 = time.time()
    spec = REGIME_SPECS[reg_name]
    sp_q = Split(spec["split"])
    Sr = Split("train")
    r_day = day_off(np.asarray(Sr.col("ts"), np.int64))

    if query_fids_override is not None:
        q_fids = np.sort(np.asarray(query_fids_override, dtype=np.int64))
    elif spec["split"] == "train":
        q_fids = np.flatnonzero((r_day >= spec["q_min_day"]) & (r_day <= spec["q_max_day"])).astype(np.int64)
    else:
        q_fids = np.arange(sp_q.n, dtype=np.int64)

    q_M = np.asarray(sp_q.M, np.int64)[q_fids]
    q_H = np.asarray(sp_q.H, np.int64)[q_fids]
    q_row_off = np.zeros(len(q_fids) + 1, dtype=np.int64)
    np.cumsum(q_M, out=q_row_off[1:])
    n_out_rows = int(q_row_off[-1])

    log(t0, f"=== EXACT GRAPH I2I v3: {reg_name} (split={spec['split']}, q_feeds={len(q_fids):,}, q_rows={n_out_rows:,}, train_d<={spec['train_max_day']}, val={spec['inc_val']}, test={spec['inc_test']}, thr={threads}) ===")

    q_ci_all = np.clip(np.asarray(sp_q.col("c_item"), np.int32), 0, IB - 1)
    q_hi_all = np.clip(np.asarray(sp_q.col("h_item"), np.int32), 0, IB - 1)
    q_het_all = np.clip(np.asarray(sp_q.col("h_et"), np.int8), 0, len(ET_W) - 1)
    q_ccat_all = np.asarray(sp_q.col("c_cat"), np.int8)
    q_hcat_all = np.asarray(sp_q.col("h_cat"), np.int8)
    q_uid_all = np.asarray(sp_q.col("user_id"), np.int64)

    if len(q_fids) == sp_q.n:
        q_c_uniq = np.unique(q_ci_all)
        q_all_uniq = np.unique(np.concatenate([q_ci_all, q_hi_all]))
    else:
        c_rows = np.repeat(sp_q.c_off[q_fids], q_M) + (np.arange(n_out_rows, dtype=np.int64) - np.repeat(q_row_off[:-1], q_M))
        n_h_rows = int(q_H.sum())
        h_off_sub = np.zeros(len(q_fids) + 1, dtype=np.int64)
        np.cumsum(q_H, out=h_off_sub[1:])
        h_rows = np.repeat(sp_q.h_off[q_fids], q_H) + (np.arange(n_h_rows, dtype=np.int64) - np.repeat(h_off_sub[:-1], q_H))
        q_c_uniq = np.unique(q_ci_all[c_rows])
        q_all_uniq = np.unique(np.concatenate([q_c_uniq, q_hi_all[h_rows]]))
        del c_rows, h_rows, h_off_sub

    n_cq = len(q_c_uniq)
    n_q = len(q_all_uniq)
    q_flag = np.zeros(IB, dtype=np.bool_)
    q_flag[q_all_uniq] = True
    q_map = np.full(IB, -1, dtype=np.int32)
    q_map[q_all_uniq] = np.arange(n_q, dtype=np.int32)
    c_qmap = np.full(IB, -1, dtype=np.int32)
    c_qmap[q_c_uniq] = np.arange(n_cq, dtype=np.int32)

    fsel_tr_seq = spm._select_train_feeds(Sr, spec["train_max_day"], max_train_feeds=max_train_feeds, dedup_user_seq=True)
    fsel_tr_all = np.flatnonzero(r_day <= spec["train_max_day"])
    # Strictly exclude any queried train feeds (e.g. d0..d4 held-out s1 feeds) from the train graph corpus!
    if spec["split"] == "train" and len(q_fids) > 0:
        q_tr_mask = np.zeros(Sr.n, dtype=bool)
        q_tr_mask[q_fids] = True
        fsel_tr_seq = fsel_tr_seq[~q_tr_mask[fsel_tr_seq]]
        fsel_tr_all = fsel_tr_all[~q_tr_mask[fsel_tr_all]]
        del q_tr_mask
    if max_train_feeds > 0 and len(fsel_tr_all) > max_train_feeds:
        rng = np.random.default_rng(42)
        fsel_tr_all = np.sort(rng.choice(fsel_tr_all, size=max_train_feeds, replace=False))

    # Step 1: Collect causal history sequences + cross-split Swing dedup mask
    tok_it, tok_et, seq_off, seq_uid, seq_is_tr, swing_keep = _collect_cross_split_dedup_sequences(
        Sr, fsel_tr_seq, spec["inc_val"], spec["inc_test"]
    )
    log(t0, f"  loaded causal histories: seqs={len(seq_uid):,} (swing_uniq={int(swing_keep.sum()):,}), tokens={len(tok_it):,}")

    # Step 2: Global item weighted degrees for SPPMI & Pool-Bridge cold/low-history filter
    d_global = np.bincount(tok_it, weights=ET_W[tok_et].astype(np.float64), minlength=IB)
    hist_active = d_global > 0.0
    pb_q_allow = (c_qmap >= 0) & (d_global <= 15.0)
    p_pow = np.where(d_global > 0, d_global ** float(alpha), 0.0)
    Z_alpha = float(p_pow.sum())
    log_p = np.log(np.maximum(p_pow / max(Z_alpha, 1e-12), 1e-18)).astype(np.float32)
    W_tot_approx = max(float(d_global.sum()) * 2.0 * sum(1.0 / k for k in range(1, window + 1)), 1e-12)
    log_W = math.log(W_tot_approx)
    log_k = math.log(max(float(k_shift), 1e-6))
    del d_global, p_pow

    # Step 3: Extract query-incident pairs in parallel with signed sequence IDs
    n_workers = min(max(1, threads), 32)
    n_seq = len(seq_uid)
    step = max(1, (n_seq + n_workers - 1) // n_workers)
    subs = []
    for s0 in range(0, n_seq, step):
        s1 = min(s0 + step, n_seq)
        t_a, t_b = int(seq_off[s0]), int(seq_off[s1])
        subs.append((tok_it[t_a:t_b], tok_et[t_a:t_b], seq_off[s0:s1 + 1] - t_a, seq_is_tr[s0:s1], s0))
    _extract_query_directed_pairs_v3(
        np.empty(0, np.int32), np.empty(0, np.int8), np.zeros(1, np.int64), np.empty(0, np.int8), 0, q_flag, ET_W, window
    )
    _dedup_dir_pairs_v3(
        np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.int32)
    )

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        res = list(ex.map(lambda sub: _extract_query_directed_pairs_v3(sub[0], sub[1], sub[2], sub[3], sub[4], q_flag, ET_W, window), subs))
    del subs
    raw_u = np.concatenate([r[0] for r in res]) if res else np.empty(0, np.int32)
    raw_v = np.concatenate([r[1] for r in res]) if res else np.empty(0, np.int32)
    raw_wu = np.concatenate([r[2] for r in res]) if res else np.empty(0, np.float32)
    raw_wf = np.concatenate([r[3] for r in res]) if res else np.empty(0, np.float32)
    raw_sid = np.concatenate([r[4] for r in res]) if res else np.empty(0, np.int32)
    del res
    log(t0, f"  extracted {len(raw_u):,} raw query-incident pairs -> 32-bucket dedup + multi-user guard...")

    N_BKT = 32
    bkt_id = ((raw_u.astype(np.uint32) * np.uint32(2654435761)) >> np.uint32(27)) & (N_BKT - 1)
    ord_b = np.argsort(bkt_id, kind="quicksort")
    b_off = np.zeros(N_BKT + 1, dtype=np.int64)
    np.cumsum(np.bincount(bkt_id, minlength=N_BKT), out=b_off[1:])
    ru_s = raw_u[ord_b]
    rv_s = raw_v[ord_b]
    rwu_s = raw_wu[ord_b]
    rwf_s = raw_wf[ord_b]
    rsid_s = raw_sid[ord_b]
    del raw_u, raw_v, raw_wu, raw_wf, raw_sid, bkt_id, ord_b
    gc.collect()

    def _dedup_and_sppmi_bkt(b):
        a, e = int(b_off[b]), int(b_off[b + 1])
        if e <= a:
            z32 = np.empty(0, np.int32)
            zf = np.empty(0, np.float32)
            return z32, z32, zf, zf, zf
        du, dv, dwu, dfwd, dbwd, dmulti, dhtr = _dedup_dir_pairs_v3(
            ru_s[a:e], rv_s[a:e], rwu_s[a:e], rwf_s[a:e], rsid_s[a:e]
        )
        pmi = np.log(np.maximum(dwu, 1e-9)) - log_W - log_p[du] - log_p[dv] - log_k
        # Strict multi-sequence / train guard: (has_train == 1) | (distinct_sequences >= 2)
        keep = (pmi > 0.0) & ((dhtr == 1) | (dmulti == 1))
        pmi_k = pmi[keep].astype(np.float32)
        denom_w = np.maximum(dwu[keep], np.float32(1e-9))
        #  SURGICAL FIX 3a: Decompose SPPMI directionally so wf and wb share exact SPPMI scale!
        wf_sp = (pmi_k * (dfwd[keep] / denom_w)).astype(np.float32)
        wb_sp = (pmi_k * (dbwd[keep] / denom_w)).astype(np.float32)
        return du[keep], dv[keep], pmi_k, wf_sp, wb_sp

    with ThreadPoolExecutor(max_workers=N_BKT) as ex:
        b_res = list(ex.map(_dedup_and_sppmi_bkt, range(N_BKT)))
    del ru_s, rv_s, rwu_s, rwf_s, rsid_s
    ua = np.concatenate([x[0] for x in b_res])
    ub = np.concatenate([x[1] for x in b_res])
    wp = np.concatenate([x[2] for x in b_res])
    wf = np.concatenate([x[3] for x in b_res])
    wb = np.concatenate([x[4] for x in b_res])
    del b_res
    gc.collect()
    log(t0, f"  leak-safe SPPMI query edges: {len(ua):,} (mean={float(wp.mean()) if len(wp) else 0:.2f})")

    e1_off, e1_id, e1_w, e1_fwd, e1_bwd, tk_off, tk_id, tk_wn = _build_topk_csr_v3(
        ua, ub, wp, wf, wb, q_map, n_q, topk
    )
    del ua, ub, wp, wf, wb
    gc.collect()
    log(t0, f"  built 1-hop CSR ({len(e1_id):,}) & top-{topk} SPPMI CSR ({len(tk_id):,})")

    up_off, u_post, act_uid, s_off, s_len, s_items = _build_user_postings_v3(
        tok_it, seq_off, seq_uid, swing_keep, q_map, n_q, max_u_per_item=96
    )
    del tok_it, tok_et, seq_off, seq_uid, seq_is_tr, swing_keep
    gc.collect()
    log(t0, f"  built Swing/U2U postings: {len(u_post):,} entries across {len(s_len):,} active users")

    # Step 6: Pool-Bridge with STRICT (has_tr | distinct_feeds >= 2), 32-bucket parallel dedup, & raw weight storage
    pq_list, pb_list, pw_list, pfid_list = [], [], [], []
    tr_ci = np.asarray(Sr.col("c_item"), np.int32)
    tr_M = np.asarray(Sr.M, np.int64)
    tr_coff = Sr.c_off
    ch_tr = np.array_split(fsel_tr_all, n_workers) if len(fsel_tr_all) > 0 else []
    _extract_pool_pairs_v3(tr_ci, tr_M, tr_coff, np.empty(0, np.int64), c_qmap, pb_q_allow, hist_active, np.int8(1), 0)
    _dedup_pool_bkt_topk_nb(np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32), np.empty(0, np.int32), topk)
    if len(ch_tr) > 0:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            pres = list(ex.map(lambda fids: _extract_pool_pairs_v3(tr_ci, tr_M, tr_coff, fids, c_qmap, pb_q_allow, hist_active, np.int8(1), 0), ch_tr))
        for qa, ba, wa, fa in pres:
            if len(qa):
                pq_list.append(qa)
                pb_list.append(ba)
                pw_list.append(wa)
                pfid_list.append(fa)
        del pres
    del tr_ci
    if spec["inc_val"]:
        Sv = Split("val")
        v_ci = np.asarray(Sv.col("c_item"), np.int32)
        qa, ba, wa, fa = _extract_pool_pairs_v3(
            v_ci, np.asarray(Sv.M, np.int64), Sv.c_off, np.arange(Sv.n, dtype=np.int64), c_qmap, pb_q_allow, hist_active, np.int8(0), 10_000_000
        )
        if len(qa):
            pq_list.append(qa); pb_list.append(ba); pw_list.append(wa); pfid_list.append(fa)
        del v_ci
    if spec["inc_test"]:
        St = Split("test")
        t_ci = np.asarray(St.col("c_item"), np.int32)
        qa, ba, wa, fa = _extract_pool_pairs_v3(
            t_ci, np.asarray(St.M, np.int64), St.c_off, np.arange(St.n, dtype=np.int64), c_qmap, pb_q_allow, hist_active, np.int8(0), 20_000_000
        )
        if len(qa):
            pq_list.append(qa); pb_list.append(ba); pw_list.append(wa); pfid_list.append(fa)
        del t_ci
    del pb_q_allow, hist_active
    if len(pq_list) > 0:
        pq_all = np.concatenate(pq_list)
        pb_all = np.concatenate(pb_list)
        pw_all = np.concatenate(pw_list)
        pfid_all = np.concatenate(pfid_list)
    else:
        pq_all = np.empty(0, np.int32)
        pb_all = np.empty(0, np.int32)
        pw_all = np.empty(0, np.float32)
        pfid_all = np.empty(0, np.int32)
    del pq_list, pb_list, pw_list, pfid_list
    log(t0, f"  extracted {len(pq_all):,} raw cold/low-hist pool pairs -> 32-bucket parallel dedup...")

    pb_bkt_id = (pq_all & (N_BKT - 1)).astype(np.int32)
    pb_ord = np.argsort(pb_bkt_id, kind="quicksort")
    pb_boff = np.zeros(N_BKT + 1, dtype=np.int64)
    np.cumsum(np.bincount(pb_bkt_id, minlength=N_BKT), out=pb_boff[1:])
    pqs = pq_all[pb_ord]
    pbs = pb_all[pb_ord]
    pws = pw_all[pb_ord]
    pfs = pfid_all[pb_ord]
    del pq_all, pb_all, pw_all, pfid_all, pb_bkt_id, pb_ord
    gc.collect()

    def _run_pool_bkt(b):
        a, e = int(pb_boff[b]), int(pb_boff[b + 1])
        if e <= a:
            z32 = np.empty(0, np.int32)
            zf = np.empty(0, np.float32)
            return z32, z32, z32, zf
        return _dedup_pool_bkt_topk_nb(pqs[a:e], pbs[a:e], pws[a:e], pfs[a:e], topk)

    with ThreadPoolExecutor(max_workers=N_BKT) as ex:
        pb_res = list(ex.map(_run_pool_bkt, range(N_BKT)))
    del pqs, pbs, pws, pfs
    gc.collect()

    pb_deg = np.zeros(n_cq, dtype=np.int32)
    for u_ids, u_cnts, _, _ in pb_res:
        if len(u_ids) > 0:
            pb_deg[u_ids] = u_cnts
    pb_off = np.zeros(n_cq + 1, dtype=np.int64)
    np.cumsum(pb_deg, out=pb_off[1:])
    pb_id = np.empty(int(pb_off[-1]), dtype=np.int32)
    pb_w = np.empty(int(pb_off[-1]), dtype=np.float32)
    for u_ids, u_cnts, b_id, b_w in pb_res:
        if len(u_ids) == 0:
            continue
        loc_off = np.zeros(len(u_cnts) + 1, dtype=np.int64)
        np.cumsum(u_cnts, out=loc_off[1:])
        n_el = int(loc_off[-1])
        if n_el > 0:
            dst_idx = np.repeat(pb_off[u_ids], u_cnts) + (np.arange(n_el, dtype=np.int64) - np.repeat(loc_off[:-1], u_cnts))
            pb_id[dst_idx] = b_id
            pb_w[dst_idx] = b_w
    del pb_res, pb_deg
    gc.collect()
    log(t0, f"  built leak-safe Pool-Bridge top-{topk} CSR ({len(pb_id):,}, non-empty cands={float((np.diff(pb_off)>0).mean()) if n_cq else 0:.4f})")

    self_pool_sub = 1 if (
        (spec["split"] == "val" and spec["inc_val"]) or (spec["split"] == "test" and spec["inc_test"])
    ) else 0

    out = np.zeros((n_out_rows, NF), dtype=np.float32)
    _score_feeds_v3(
        q_fids, q_row_off, sp_q.c_off, sp_q.h_off,
        q_ci_all, q_hi_all, q_het_all, q_ccat_all, q_hcat_all, q_uid_all, q_map, c_qmap,
        e1_off, e1_id, e1_w, e1_fwd, e1_bwd,
        tk_off, tk_id, tk_wn,
        up_off, u_post, act_uid, s_off, s_len, s_items,
        pb_off, pb_id, pb_w,
        self_pool_sub,
        out,
    )
    out_f16 = out.astype(np.float16)
    nz = {FEAT_NAMES[k]: round(float((out_f16[:, k] != 0).mean()), 4) if len(out_f16) else 0.0 for k in [0, 7, 15, 21, 24, 29, 33, 37, 41]}
    if save_file:
        os.makedirs(out_dir, exist_ok=True)
        np.save(os.path.join(out_dir, f"exact_i2i_{reg_name}.npy"), out_f16)
        json.dump(FEAT_NAMES, open(os.path.join(out_dir, "feat_names.json"), "w"), indent=2)
        log(t0, f"=== SAVED exact_i2i_{reg_name}.npy {out_f16.shape} | nz={nz} ===")
    else:
        log(t0, f"=== SCORED {reg_name} {out_f16.shape} | nz={nz} ===")
    return out_f16


def _resolve_train_lag5_feed_mask(Sr, caus_dir=""):
    """Resolve exact boolean feed mask for train_lag5 (matches uk_c_feeds.npy in cache_causal)."""
    cand_paths = []
    if caus_dir:
        cand_paths.extend([
            os.path.join(caus_dir, "train_lag5", "uk_c_feeds.npy"),
            os.path.join(caus_dir, "uk_c_feeds.npy"),
            os.path.join(caus_dir, "train_lag5", "oc_c_feeds.npy"),
        ])
    cand_paths.extend([
        "./cache_causal/all5/train_lag5/uk_c_feeds.npy",
        "/workspace/avito/cache_causal/all5/train_lag5/uk_c_feeds.npy",
        "./cache_causal/all5/train_lag5/uk_c_feeds.npy",
        "./cache_causal/train_lag5/uk_c_feeds.npy",
        "./cache_causal/train_lag5/uk_c_feeds.npy",
    ])
    for p in cand_paths:
        if os.path.isfile(p):
            mk = np.load(p).astype(bool)
            if len(mk) == Sr.n:
                return mk, p
    r_day = day_off(np.asarray(Sr.col("ts"), np.int64))
    mk = (r_day >= 5)
    return mk, "fallback_d5_onward"


def build_train_lag5_stitched(out_dir, threads, window=8, k_shift=5.0, alpha=0.75, topk=64, max_train_feeds=0, caus_dir=""):
    """Build causal train_d5_8 (from d<=4) + train_d9_13 (from d<=8) and stitch into train_lag5/exact_i2i.npy!"""
    t0 = time.time()
    Sr = Split("train")
    feed_mask, mask_src = _resolve_train_lag5_feed_mask(Sr, caus_dir=caus_dir)
    r_day = day_off(np.asarray(Sr.col("ts"), np.int64))

    if max_train_feeds > 0:
        # In smoke mode (--max_train_feeds > 0), also cap active query train feeds (strictly d>=5) so CPU smoke finishes in seconds!
        act_all = np.flatnonzero(feed_mask & (r_day >= 5))
        if len(act_all) > max_train_feeds:
            d58_all = np.flatnonzero(feed_mask & (r_day >= 5) & (r_day <= 9))
            d913_all = np.flatnonzero(feed_mask & (r_day >= 10))
            n58 = min(len(d58_all), max(1, max_train_feeds // 2))
            n913 = min(len(d913_all), max(1, max_train_feeds - n58))
            sub_mask = np.zeros(Sr.n, dtype=bool)
            sub_mask[d58_all[:n58]] = True
            sub_mask[d913_all[:n913]] = True
            feed_mask = sub_mask
            mask_src += f" (smoke_capped={int(feed_mask.sum())})"

    act_fids = np.flatnonzero(feed_mask)
    act_M = np.asarray(Sr.M, np.int64)[act_fids]
    act_row_off = np.zeros(len(act_fids) + 1, dtype=np.int64)
    np.cumsum(act_M, out=act_row_off[1:])
    tot_rows = int(act_row_off[-1])

    #  Fix 1 +  Fix: d<=4 rows in feed_mask stay strictly NaN (so miss=1.0 on ALL d0..d4 feeds -> zero s1/rf=1 exposure leak!);
    # d5..d9 scored against train_max_day=4; d>=10 scored against train_max_day=8!
    act_days = r_day[act_fids]
    is_d04 = act_days <= 4
    is_d58 = (act_days >= 5) & (act_days <= 9)
    is_d913 = act_days >= 10
    fids_58 = act_fids[is_d58]
    fids_913 = act_fids[is_d913]
    log(t0, f"=== STITCHED CAUSAL train_lag5: active_feeds={len(act_fids):,} (d<=4 NaN-masked: {int(is_d04.sum()):,}, d5..9: {len(fids_58):,}, d>=10: {len(fids_913):,}), rows={tot_rows:,}, mask={mask_src} ===")

    out_stitched = np.full((tot_rows, NF), np.nan, dtype=np.float16)

    if len(fids_58) > 0:
        part_58 = build_one_regime(
            "train_d5_8", out_dir, threads, window=window, k_shift=k_shift, alpha=alpha, topk=topk,
            max_train_feeds=max_train_feeds, query_fids_override=fids_58, save_file=False
        )
        idx_58 = np.flatnonzero(is_d58)
        m_58 = act_M[idx_58]
        n_58 = int(m_58.sum())
        st_58 = np.zeros(len(idx_58) + 1, dtype=np.int64)
        np.cumsum(m_58, out=st_58[1:])
        dst_rows_58 = np.repeat(act_row_off[idx_58], m_58) + (np.arange(n_58, dtype=np.int64) - np.repeat(st_58[:-1], m_58))
        out_stitched[dst_rows_58] = part_58
        del part_58, dst_rows_58

    if len(fids_913) > 0:
        part_913 = build_one_regime(
            "train_d9_13", out_dir, threads, window=window, k_shift=k_shift, alpha=alpha, topk=topk,
            max_train_feeds=max_train_feeds, query_fids_override=fids_913, save_file=False
        )
        idx_913 = np.flatnonzero(is_d913)
        m_913 = act_M[idx_913]
        n_913 = int(m_913.sum())
        st_913 = np.zeros(len(idx_913) + 1, dtype=np.int64)
        np.cumsum(m_913, out=st_913[1:])
        dst_rows_913 = np.repeat(act_row_off[idx_913], m_913) + (np.arange(n_913, dtype=np.int64) - np.repeat(st_913[:-1], m_913))
        out_stitched[dst_rows_913] = part_913
        del part_913, dst_rows_913

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "exact_i2i_train_lag5.npy"), out_stitched)
    json.dump(FEAT_NAMES, open(os.path.join(out_dir, "feat_names.json"), "w"), indent=2)

    lag5_dir = os.path.join(out_dir, "train_lag5")
    os.makedirs(lag5_dir, exist_ok=True)
    np.save(os.path.join(lag5_dir, "exact_i2i.npy"), out_stitched)
    np.save(os.path.join(lag5_dir, "exact_i2i_feeds.npy"), feed_mask)
    json.dump(FEAT_NAMES, open(os.path.join(lag5_dir, "exact_i2i_names.json"), "w"), indent=2)

    nz = {
        FEAT_NAMES[k]: round(float((np.isfinite(out_stitched[:, k]) & (out_stitched[:, k] != 0)).mean()), 4)
        if len(out_stitched) else 0.0
        for k in [0, 7, 15, 21, 24, 29, 33, 37, 41]
    }
    log(t0, f"=== SAVED exact_i2i_train_lag5.npy & train_lag5/exact_i2i.npy {out_stitched.shape} | nz={nz} ===")
    return out_stitched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--regimes", default="val_G,val_P")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--k_shift", type=float, default=5.0)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--max_train_feeds", type=int, default=0)
    ap.add_argument("--caus_dir", default="")
    args = ap.parse_args()
    for reg in [r.strip() for r in args.regimes.split(",") if r.strip()]:
        if reg == "train_lag5":
            build_train_lag5_stitched(
                args.out_dir, args.threads, window=args.window, k_shift=args.k_shift,
                topk=args.topk, max_train_feeds=args.max_train_feeds, caus_dir=args.caus_dir
            )
        else:
            build_one_regime(
                reg, args.out_dir, args.threads, window=args.window, k_shift=args.k_shift,
                topk=args.topk, max_train_feeds=args.max_train_feeds
            )


if __name__ == "__main__":
    main()
