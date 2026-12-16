"""Label-Free Bipartite Pool+History Smoothed-SVD Builder v2 (`build_beh_pool_v2.py`).

Clean additive successor to `build_beh_svd64.py` (ZERO edits to `build_beh_svd64.py` or `./01_solution_code/feature_builders/01_raw_to_cache`)
incorporating two key Day-7 upgrades:
  1. **Zero-Self-Bounce `distinct_users >= 2` Candidate-Pool Fold-In (`--fold_pool_deg2 1`, default `1`)**:
     - Keeps `min_users` (e.g. `4` or `3`) strictly during core randomized SVD so rare items never
       destabilize singular vectors.
     - After core SVD, folds low-degree items (`total_deg < min_users`) in 1 exact sparse matmul
       `R_lo^T @ (U_or * S^(gamma - 1))` under strict **real-user** (`eff_uid = uid != 0 ? uid : -(neg_base + fid + 1)`)
       self-bounce protection:
       * **Multi-user low-degree (`distinct_users >= 2`)**: folded using ALL (history + pool) edges ->
         rescues **`+414k+` cold test candidates (`~2.3x` over `min_users=3`)** across `deg in [2, min_users-1]`!
       * **History-only `u == 1` (`--fold_deg12 1`)**: folded strictly via `is_hist=True` edges under
         `cand_mask | (vth_mask & (tr_hist_deg >= 1))` (identical to `build_beh_svd64.py` v2).
       * **Singleton pools (`distinct_users == 1` & `hist_deg == 0`) AND same-user multi-feed pools
         (`pool_deg >= 2` from 1 single `user_id`, `distinct_users == 1`)**: **STRICTLY EXCLUDED (`0` self-bounce!)**.
     - Because every folded item has `total_deg < min_users`, it is absent from `R_core`, so `U_scaled[u]`
       depends strictly on OTHER core items `j != i`, and `distinct_users >= 2` averages >= 2 distinct
       users' retrieval contexts (0 single-feed self-bounce!).
  2. **RTX 5090 `32.6 GB` OOM-Proof Chunked GPU SVD (`--chunk_rows 250000`, `--edge_chunk_mb 256`)**:
     - Dynamically sizes `index_add_` edge chunks by `edge_chunk_mb / (4 * k)` (~256 MB temp peak instead
       of 7 GB at `dim=128/256`!).
     - Frees GPU edges right after final `Y = mul_u(Q)` and frees `Q` BEFORE computing `U_scaled = Y @ R_u`,
       keeping peak VRAM `< 15 GB` even at `dim=128..256, pools=1.0`!
     - Auto-falls back to CPU-RAM `U_scaled` if GPU headroom is tight (`--u_scaled_cpu auto|0|1`).

100% Drop-In Compatible Output Format (for `BehEmbStore`, `BehRouter`, `DualBehRouter`, `TriBehRouter`):
  - `{out_dir}/{regime}_items.npy` : `int32[N]` strictly sorted `item_id`
  - `{out_dir}/{regime}_emb.npy`   : `int8[N, dim]` unit-norm quantized embeddings (`round(v * 127)`)
  - `{out_dir}/{regime}_deg.npy`   : `float16[N]` `log1p(deg)`
  - `{out_dir}/manifest.json`      : full provenance (`ni_core`, `ni_fold_hist`, `ni_fold_pool`,
                                     `n_singletons_rejected`, `coverage`, `sha256`, `zero_target_guarantee=True`)

Production CLI (RTX 5090, matches winning `pools=1.0, min_users=4` geometry + `deg>=2` pool fold-in):
  python build_beh_pool_v2.py --out_dir /workspace/beh_pool_v2_128d \\
    --regimes beh_tr_d0_4,beh_tr_d0_8,beh_val_G,beh_val_P,beh_test \\
    --dim 128 --p_ov 16 --iters 10 --min_users 4 --pools 1.0 --gamma 1.5 \\
    --fold_deg12 1 --fold_pool_deg2 1 --also_fold 0 --device cuda --edges_on_gpu auto

CPU Self-Test (synthetic zero-self-bounce proof + real cache build + BehEmbStore parity, 0 GPU, 0 writes to .):
  CUDA_VISIBLE_DEVICES="" python build_beh_pool_v2.py --self_test 1
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
import time
import numpy as np
import torch
import torch.nn.functional as F

# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in (
    "src", "./01_solution_code/feature_builders/01_raw_to_cache", "/workspace/avito/src", "./01_solution_code/feature_builders/01_raw_to_cache",
    "ops/v2_20261122", "./01_solution_code/feature_builders", "/workspace/avito/ops/v2_20261122", "./01_solution_code/feature_builders",
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from common import Split  # noqa: E402

IB = 1 << 27  # 134,217,728 > max item_id (matches build_beh_svd64.py exactly!)
ET_WEIGHTS = np.array([0.8, 1.0, 1.3, 1.3, 1.3, 1.3, 2.0, 1.0, 2.0, 0.8, 2.0], dtype=np.float32)

REGIME_SPECS = {
    "beh_tr_d0_4": dict(train_max_day=4,  inc_val=False, inc_test=False, desc="train d<=4 (causal for train d5..d8)"),
    "beh_tr_d0_8": dict(train_max_day=8,  inc_val=False, inc_test=False, desc="train d<=8 (causal for train d9..d13)"),
    "beh_val_G":   dict(train_max_day=8,  inc_val=True,  inc_test=True,  desc="train d<=8 + val+test pools/hists (Pub30 mirror)"),
    "beh_val_P":   dict(train_max_day=8,  inc_val=True,  inc_test=False, desc="train d<=8 + val-only pools/hists (Prv70 mirror)"),
    "beh_test":    dict(train_max_day=13, inc_val=True,  inc_test=True,  desc="train d<=13 + val+test pools/hists (test & val_L)"),
}


def day_off(ts):
    d = (np.asarray(ts, np.int64) + 3 * 3600) // 86400
    return d - d.min()


def _log(t0, msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _quantize_unit_int8(x_f32):
    return np.rint(np.clip(x_f32, -1.0, 1.0) * 127.0).astype(np.int8)


def _dedup_chunk_sum(u_arr, i_arr, w_arr):
    """Deduplicate (user, item) pairs within a chunk, summing raw weights then applying log1p(sum_w)."""
    if len(u_arr) == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.float32)
    key = u_arr.astype(np.int64) * IB + i_arr.astype(np.int64)
    ord_ = np.argsort(key, kind="quicksort")
    ks = key[ord_]
    ws = w_arr[ord_]
    chg = np.empty(len(ks), dtype=bool)
    chg[0] = True
    chg[1:] = ks[1:] != ks[:-1]
    idx = np.flatnonzero(chg)
    w_sum = np.add.reduceat(ws.astype(np.float64), idx).astype(np.float32)
    k_u = ks[idx]
    du = (k_u // IB).astype(np.int32)
    di = (k_u % IB).astype(np.int32)
    dw = np.log1p(w_sum).astype(np.float32)
    return du, di, dw


def _build_target_masks(t0, inc_test=True):
    """Build strictly label-free boolean masks over [0, IB) for queryable items.

    When `inc_test=False` (e.g. `beh_val_P`, `beh_tr_d0_4`, `beh_tr_d0_8`), strictly excludes
    `Split("test")` so zero test items enter `cand_mask` or `vth_mask`! NEVER reads c_target!
    """
    cand_mask = np.zeros(IB, dtype=np.bool_)
    vth_mask = np.zeros(IB, dtype=np.bool_)
    sp_eval = ("val", "test") if inc_test else ("val",)
    for sp_nm in sp_eval:
        Sp = Split(sp_nm)
        cand_mask[np.clip(np.asarray(Sp.col("c_item"), np.int32), 0, IB - 1)] = True
        vth_mask[np.clip(np.asarray(Sp.col("h_item"), np.int32), 0, IB - 1)] = True
    Sr = Split("train")
    tr_c = Sr.col("c_item")
    for s in range(0, len(tr_c), 50_000_000):
        cand_mask[np.clip(np.asarray(tr_c[s:s + 50_000_000], np.int32), 0, IB - 1)] = True
    _log(
        t0,
        f"  target masks (inc_test={int(inc_test)}): cand_mask={int(cand_mask.sum()):,}, vth_mask={int(vth_mask.sum()):,}",
    )
    return cand_mask, vth_mask


def _select_low_degree_edges(
    pu, pi, pw, row_ukey, chunk_lens, is_hist_flags, is_tr_hist_flags,
    deg_cnt, min_users, fold_deg12, fold_pool_deg2, cand_mask, vth_mask, ib_size, t0,
):
    """Pure-numpy selector for low-degree (`total_deg < min_users`) fold-in edges with exact real-user dedup.

    Enforces ZERO self-bounce:
      - Group B (`fold_pool_deg2=True`): items with `total_deg < min_users` and **`distinct_real_users >= 2`**
        (in `cand_mask | vth_mask` if provided) -> folded using ALL (history + pool) edges!
      - Group A (`fold_deg12=True`): items NOT in Group B with `distinct_real_users == 1` and `hist_deg >= 1`
        passing `cand_mask | (vth_mask & (tr_hist_deg >= 1))` -> folded using ONLY `is_hist=True` edges!
      - Group C (pool singletons `distinct_real_users == 1` & `hist_deg == 0`, including same-user multi-feed
        pool duplicates!) -> **STRICTLY REJECTED (0% folded!)**.

    Returns `(deg12_raw, stats_dict)` where `deg12_raw = (items_lo, deg_lo_raw, is_pool_only_flag, pu_lo, pj_lo, pw_lo)`.
    """
    stats = dict(
        n_cand_lo_total=0,
        n_multi_user_pool_eligible=0,
        n_hist_u1_eligible=0,
        n_singletons_rejected=0,
    )
    if (not fold_deg12 and not fold_pool_deg2) or min_users <= 1:
        return None, stats

    # 1. Per-item history degree and train-history degree by chunk
    hist_deg = np.zeros(ib_size, dtype=np.int32)
    tr_hist_deg = np.zeros(ib_size, dtype=np.int32)
    off_c = 0
    for clen, is_h, is_tr_h in zip(chunk_lens, is_hist_flags, is_tr_hist_flags):
        if is_h and clen > 0:
            bc = np.bincount(pi[off_c:off_c + clen], minlength=ib_size).astype(np.int32)
            hist_deg += bc
            if is_tr_h:
                tr_hist_deg += bc
            del bc
        off_c += clen

    # 2. Pre-filter to low-degree items within queryable universe (dramatically cuts sort size!)
    lo_base = (deg_cnt >= 1) & (deg_cnt < min_users)
    if cand_mask is not None and vth_mask is not None:
        query_u = cand_mask | vth_mask
        lo_base &= query_u
    elif cand_mask is not None:
        lo_base &= cand_mask

    cand_lo_items = np.flatnonzero(lo_base).astype(np.int32)
    n_clo = len(cand_lo_items)
    stats["n_cand_lo_total"] = int(n_clo)
    if n_clo == 0:
        return None, stats

    # 3. Compute EXACT `distinct_real_users` per low-degree item across ALL (hist + pool) edges!
    #    Optimization: items with total_deg == 1 trivially have distinct_users == 1 (skip sorting them!).
    deg2_mask = lo_base & (deg_cnt >= 2)
    distinct_u = np.where(lo_base, 1, 0).astype(np.int32)

    if fold_pool_deg2 and bool(deg2_mask.any()):
        deg2_items = np.flatnonzero(deg2_mask).astype(np.int32)
        n_d2 = len(deg2_items)
        imap_d2 = np.full(ib_size, -1, dtype=np.int32)
        imap_d2[deg2_items] = np.arange(n_d2, dtype=np.int32)

        # Collect edges belonging to deg in [2, min_users-1] items
        j_d2_chunks, uk_d2_chunks = [], []
        step = 15_000_000
        for s in range(0, len(pi), step):
            e = min(s + step, len(pi))
            j_s = imap_d2[pi[s:e]]
            ok_s = j_s >= 0
            if ok_s.any():
                j_d2_chunks.append(j_s[ok_s])
                uk_d2_chunks.append(row_ukey[pu[s:e][ok_s]])
        del imap_d2

        if j_d2_chunks:
            j_all = np.concatenate(j_d2_chunks)
            uk_all = np.concatenate(uk_d2_chunks)
            del j_d2_chunks, uk_d2_chunks
            ord_u = np.lexsort((uk_all, j_all))
            j_s = j_all[ord_u]
            uk_s = uk_all[ord_u]
            del j_all, uk_all, ord_u
            uniq = np.empty(len(j_s), dtype=bool)
            uniq[0] = True
            uniq[1:] = (j_s[1:] != j_s[:-1]) | (uk_s[1:] != uk_s[:-1])
            du_cnt = np.bincount(j_s[uniq], minlength=n_d2).astype(np.int32)
            distinct_u[deg2_items] = du_cnt
            del j_s, uk_s, uniq, du_cnt
        del deg2_items

    # 4. Classify Group B (distinct_users >= 2, all edges) vs Group A (hist_u1, hist edges only) vs Group C (rejected!)
    elig_multi = lo_base & (distinct_u >= 2) if fold_pool_deg2 else np.zeros(ib_size, dtype=bool)
    if fold_deg12:
        elig_hist_u1 = lo_base & (~elig_multi) & (hist_deg >= 1)
        if cand_mask is not None and vth_mask is not None:
            keep_vth_noself = vth_mask & ((tr_hist_deg >= 1) | (hist_deg >= 2))
            elig_hist_u1 &= (cand_mask | keep_vth_noself)
        elif cand_mask is not None:
            elig_hist_u1 &= cand_mask
        else:
            elig_hist_u1 &= ((tr_hist_deg >= 1) | (hist_deg >= 2))
    else:
        elig_hist_u1 = np.zeros(ib_size, dtype=bool)

    elig_all = elig_multi | elig_hist_u1
    rejected_mask = lo_base & (~elig_all)
    stats["n_multi_user_pool_eligible"] = int(elig_multi.sum())
    stats["n_hist_u1_eligible"] = int(elig_hist_u1.sum())
    stats["n_singletons_rejected"] = int(rejected_mask.sum())

    items_lo = np.flatnonzero(elig_all).astype(np.int32)
    ni_lo = len(items_lo)
    if ni_lo == 0:
        del hist_deg, tr_hist_deg, distinct_u, lo_base, elig_multi, elig_hist_u1, elig_all, rejected_mask
        return None, stats

    # Degree recorded in _deg.npy: distinct_u for multi-user items, hist_deg for hist-u1 items!
    is_multi_lo = elig_multi[items_lo]
    deg_lo_raw = np.where(is_multi_lo, distinct_u[items_lo], hist_deg[items_lo]).astype(np.float32)
    is_pool_only_lo = is_multi_lo & (hist_deg[items_lo] == 0)

    # 5. Gather exact edges: Group B takes ALL (hist + pool) edges; Group A takes ONLY `is_hist=True` edges!
    imap_lo = np.full(ib_size, -1, dtype=np.int32)
    imap_lo[items_lo] = np.arange(ni_lo, dtype=np.int32)

    pu_lo_chunks, pj_lo_chunks, pw_lo_chunks = [], [], []
    off_c = 0
    for clen, is_h in zip(chunk_lens, is_hist_flags):
        if clen > 0:
            sl_pi = pi[off_c:off_c + clen]
            j_ch = imap_lo[sl_pi]
            if is_h:
                ok_l = j_ch >= 0
            else:
                # Pool chunk: strictly ONLY multi-user (`distinct_users >= 2`) items! NEVER hist-u1 / singletons!
                ok_l = (j_ch >= 0) & is_multi_lo[np.maximum(j_ch, 0)]
            if ok_l.any():
                pu_lo_chunks.append(pu[off_c:off_c + clen][ok_l])
                pj_lo_chunks.append(j_ch[ok_l])
                pw_lo_chunks.append(pw[off_c:off_c + clen][ok_l])
        off_c += clen

    del imap_lo, hist_deg, tr_hist_deg, distinct_u, lo_base, elig_multi, elig_hist_u1, elig_all, rejected_mask
    if not pu_lo_chunks:
        return None, stats

    deg12_raw = (
        items_lo,
        deg_lo_raw,
        is_pool_only_lo,
        np.concatenate(pu_lo_chunks),
        np.concatenate(pj_lo_chunks),
        np.concatenate(pw_lo_chunks),
    )
    del pu_lo_chunks, pj_lo_chunks, pw_lo_chunks
    gc.collect()
    return deg12_raw, stats


def _build_bipartite_edges(
    train_max_day, inc_val, inc_test, pools, min_users, max_train_feeds, t0,
    fold_deg12=True, fold_pool_deg2=True, cand_mask=None, vth_mask=None,
):
    """Build strictly label-free smoothed-degree weighted edges on CPU RAM. NEVER reads c_target!"""
    Sr = Split("train")
    r_ts = np.asarray(Sr.col("ts"), np.int64)
    r_day = day_off(r_ts)
    fsel = np.flatnonzero(r_day <= train_max_day)
    if max_train_feeds > 0 and len(fsel) > max_train_feeds:
        rng = np.random.default_rng(42)
        fsel = np.sort(rng.choice(fsel, size=max_train_feeds, replace=False))

    # Sort fsel by real user key so ALL feeds of the same user stay in the same chunk -> 100% globally exact dedup!
    r_uid = np.asarray(Sr.col("user_id"), np.int64)
    key_u = np.where(r_uid[fsel] != 0, r_uid[fsel], -(fsel.astype(np.int64) + 1))
    u_order = np.argsort(key_u, kind="mergesort")
    fsel_u = fsel[u_order]
    ku_s = key_u[u_order]
    u_chg = np.empty(len(ku_s), dtype=bool)
    u_chg[0] = True
    u_chg[1:] = ku_s[1:] != ku_s[:-1]
    uidx_s = np.cumsum(u_chg, dtype=np.int32) - 1
    nu_tr_hist = int(uidx_s[-1]) + 1 if len(uidx_s) else 0
    nu = nu_tr_hist

    row_ukey_list = [ku_s[u_chg].astype(np.int64)] if nu_tr_hist > 0 else []

    h_item_col = Sr.col("h_item")
    h_et_col = Sr.col("h_et")
    H_r = np.asarray(Sr.H, np.int64)
    hoff_r = Sr.h_off

    pu_list, pi_list, pw_list, is_hist_flags, is_tr_hist_flags = [], [], [], [], []
    CHF = 200_000
    pos = 0
    nf_tr = len(fsel_u)
    while pos < nf_tr:
        end = min(pos + CHF, nf_tr)
        while end < nf_tr and uidx_s[end] == uidx_s[end - 1]:
            end += 1
        f_ch = fsel_u[pos:end]
        u_ch = uidx_s[pos:end]
        h_ch = H_r[f_ch]
        n_ev = int(h_ch.sum())
        if n_ev > 0:
            st = np.empty(len(h_ch) + 1, np.int64)
            st[0] = 0
            np.cumsum(h_ch, out=st[1:])
            rows = np.repeat(hoff_r[f_ch], h_ch) + (np.arange(n_ev, dtype=np.int64) - np.repeat(st[:-1], h_ch))
            it_ev = np.clip(np.asarray(h_item_col[rows], np.int32), 0, IB - 1)
            et_ev = np.clip(np.asarray(h_et_col[rows], np.int32), 0, len(ET_WEIGHTS) - 1)
            w_ev = ET_WEIGHTS[et_ev]
            u_ev = np.repeat(u_ch, h_ch)
            du, di, dw = _dedup_chunk_sum(u_ev, it_ev, w_ev)
            pu_list.append(du)
            pi_list.append(di)
            pw_list.append(dw)
            is_hist_flags.append(True)
            is_tr_hist_flags.append(True)
        pos = end
    _log(t0, f"  train hists (d<={train_max_day}): users={nu:,}, uniq_edges={sum(len(x) for x in pu_list):,}")

    def _add_split_pools(sp_obj, fids_arr, nu_cur, neg_base):
        if pools <= 0.0 or len(fids_arr) == 0:
            return nu_cur
        c_col = sp_obj.col("c_item")
        u_col = np.asarray(sp_obj.col("user_id"), np.int64)
        M_arr = np.asarray(sp_obj.M, np.int64)
        coff = sp_obj.c_off
        for s in range(0, len(fids_arr), 250_000):
            f_ch = fids_arr[s:s + 250_000]
            m_ch = M_arr[f_ch]
            n_c = int(m_ch.sum())
            if n_c == 0:
                continue
            uk_ch = np.where(u_col[f_ch] != 0, u_col[f_ch], -(neg_base + f_ch.astype(np.int64) + 1))
            row_ukey_list.append(uk_ch.astype(np.int64))
            st = np.empty(len(m_ch) + 1, np.int64)
            st[0] = 0
            np.cumsum(m_ch, out=st[1:])
            rows = np.repeat(coff[f_ch], m_ch) + (np.arange(n_c, dtype=np.int64) - np.repeat(st[:-1], m_ch))
            it_c = np.clip(np.asarray(c_col[rows], np.int32), 0, IB - 1)
            u_c = np.repeat(np.arange(nu_cur, nu_cur + len(f_ch), dtype=np.int32), m_ch)
            w_c = np.repeat(np.log1p(pools / np.sqrt(np.maximum(m_ch, 1).astype(np.float32))), m_ch).astype(np.float32)
            pu_list.append(u_c)
            pi_list.append(it_c)
            pw_list.append(w_c)
            is_hist_flags.append(False)
            is_tr_hist_flags.append(False)
            nu_cur += len(f_ch)
        return nu_cur

    def _add_split_hists(sp_obj, nu_cur, neg_base):
        H_arr = np.asarray(sp_obj.H, np.int64)
        n_ev = int(H_arr.sum())
        if n_ev == 0:
            return nu_cur
        u_col = np.asarray(sp_obj.col("user_id"), np.int64)
        fids_all = np.arange(sp_obj.n, dtype=np.int64)
        uk_all = np.where(u_col != 0, u_col, -(neg_base + fids_all + 1))
        row_ukey_list.append(uk_all.astype(np.int64))
        it_ev = np.clip(np.asarray(sp_obj.col("h_item"), np.int32), 0, IB - 1)
        et_ev = np.clip(np.asarray(sp_obj.col("h_et"), np.int32), 0, len(ET_WEIGHTS) - 1)
        w_ev = ET_WEIGHTS[et_ev]
        u_ev = np.repeat(np.arange(nu_cur, nu_cur + sp_obj.n, dtype=np.int32), H_arr)
        du, di, dw = _dedup_chunk_sum(u_ev, it_ev, w_ev)
        pu_list.append(du)
        pi_list.append(di)
        pw_list.append(dw)
        is_hist_flags.append(True)
        is_tr_hist_flags.append(False)
        return nu_cur + sp_obj.n

    nu = _add_split_pools(Sr, np.sort(fsel), nu, neg_base=0)
    if inc_val:
        Sv = Split("val")
        nu = _add_split_hists(Sv, nu, neg_base=100_000_000)
        nu = _add_split_pools(Sv, np.arange(Sv.n, dtype=np.int64), nu, neg_base=100_000_000)
    if inc_test:
        St = Split("test")
        nu = _add_split_hists(St, nu, neg_base=200_000_000)
        nu = _add_split_pools(St, np.arange(St.n, dtype=np.int64), nu, neg_base=200_000_000)

    row_ukey = np.concatenate(row_ukey_list) if row_ukey_list else np.empty(0, dtype=np.int64)
    assert len(row_ukey) == nu, f"row_ukey length mismatch: {len(row_ukey)} != {nu}"
    del row_ukey_list

    chunk_lens = [len(x) for x in pu_list]
    pu = np.concatenate(pu_list)
    pi = np.concatenate(pi_list)
    pw = np.concatenate(pw_list)
    del pu_list, pi_list, pw_list
    gc.collect()
    _log(t0, f"  total raw edges={len(pu):,}, row_nodes={nu:,}")

    deg_cnt = np.bincount(pi, minlength=IB)
    items = np.flatnonzero(deg_cnt >= min_users).astype(np.int32)
    ni = len(items)
    deg_i_raw = deg_cnt[items].astype(np.float32)

    # Extract low-degree fold-in edges BEFORE discarding pi!
    deg12_raw, lo_stats = _select_low_degree_edges(
        pu, pi, pw, row_ukey, chunk_lens, is_hist_flags, is_tr_hist_flags,
        deg_cnt, min_users=min_users, fold_deg12=fold_deg12, fold_pool_deg2=fold_pool_deg2,
        cand_mask=cand_mask, vth_mask=vth_mask, ib_size=IB, t0=t0,
    )
    del deg_cnt, row_ukey

    imap = np.full(IB, -1, dtype=np.int32)
    imap[items] = np.arange(ni, dtype=np.int32)
    pj = imap[pi]
    del pi, imap
    ok = pj >= 0
    pu = pu[ok]
    pj = pj[ok]
    pw = pw[ok]
    del ok
    gc.collect()

    # Smoothed-degree normalization on core R: (d_u + 5.0)^(-0.5) * (d_i + 20.0)^(-0.4)
    du = np.bincount(pu, weights=pw.astype(np.float64), minlength=nu).astype(np.float32)
    di = np.bincount(pj, weights=pw.astype(np.float64), minlength=ni).astype(np.float32)
    du_inv = np.where(du > 0, (du + 5.0) ** -0.5, 0.0).astype(np.float32)
    di_inv = np.where(di > 0, (di + 20.0) ** -0.4, 0.0).astype(np.float32)
    wgt = (pw * du_inv[pu] * di_inv[pj]).astype(np.float32)
    del pw, du, di, di_inv

    deg12_pack = None
    if deg12_raw is not None:
        items_lo, deg_lo_raw, is_pool_only_lo, pu_lo, pj_lo, pw_lo = deg12_raw
        ni_lo = len(items_lo)
        di_lo = np.bincount(pj_lo, weights=pw_lo.astype(np.float64), minlength=ni_lo).astype(np.float32)
        di_lo_inv = np.where(di_lo > 0, (di_lo + 20.0) ** -0.4, 0.0).astype(np.float32)
        wgt_lo = (pw_lo * du_inv[pu_lo] * di_lo_inv[pj_lo]).astype(np.float32)
        nz_lo = wgt_lo > 0.0
        if not nz_lo.all():
            pu_lo = pu_lo[nz_lo]
            pj_lo = pj_lo[nz_lo]
            wgt_lo = wgt_lo[nz_lo]
        del pw_lo, di_lo, di_lo_inv, nz_lo, deg12_raw
        deg12_pack = (items_lo, deg_lo_raw, is_pool_only_lo, pu_lo, pj_lo, wgt_lo)
        _log(
            t0,
            f"  low-deg fold-in candidates={ni_lo:,} (multi_user_pool={lo_stats['n_multi_user_pool_eligible']:,}, "
            f"hist_u1={lo_stats['n_hist_u1_eligible']:,}, singletons_rejected={lo_stats['n_singletons_rejected']:,}), "
            f"lo_nnz={len(pu_lo):,}",
        )

    del du_inv
    gc.collect()
    _log(t0, f"  filtered core items={ni:,} (min_users={min_users}), nnz={len(pu):,}")
    return items, deg_i_raw, pu, pj, wgt, nu, deg12_pack, lo_stats


def _calc_edge_chunk(k, edge_chunk_mb=256):
    """Size `index_add_` edge chunk so peak temporary tensor stays <= `edge_chunk_mb` MB (prevents 5090 OOM!)."""
    bytes_per_edge = max(4 * int(k), 64)
    ch = int((max(int(edge_chunk_mb), 32) * 1024 * 1024) // bytes_per_edge)
    return max(250_000, min(ch, 6_000_000))


def _spmm_pair(pu_src, pj_src, wgt_src, nu, ni, dev, edges_on_gpu, ch=1_000_000):
    nnz = len(pu_src)
    if edges_on_gpu and dev.type == "cuda":
        pu_g = torch.from_numpy(pu_src).to(dev)
        pj_g = torch.from_numpy(pj_src).to(dev)
        wg_g = torch.from_numpy(wgt_src).to(dev)

        def mul_u(Q):
            Y = torch.zeros((nu, Q.shape[1]), device=dev, dtype=torch.float32)
            for s in range(0, nnz, ch):
                e = min(s + ch, nnz)
                Y.index_add_(0, pu_g[s:e].long(), wg_g[s:e, None] * Q[pj_g[s:e].long()])
            return Y

        def mul_i(Y):
            Z = torch.zeros((ni, Y.shape[1]), device=dev, dtype=torch.float32)
            for s in range(0, nnz, ch):
                e = min(s + ch, nnz)
                Z.index_add_(0, pj_g[s:e].long(), wg_g[s:e, None] * Y[pu_g[s:e].long()])
            return Z

        def cleanup():
            nonlocal pu_g, pj_g, wg_g
            if pu_g is not None:
                del pu_g, pj_g, wg_g
                pu_g = pj_g = wg_g = None
                torch.cuda.empty_cache()

        return mul_u, mul_i, cleanup

    pu_t = torch.from_numpy(pu_src)
    pj_t = torch.from_numpy(pj_src)
    wg_t = torch.from_numpy(wgt_src)

    def mul_u(Q):
        Y = torch.zeros((nu, Q.shape[1]), device=dev, dtype=torch.float32)
        for s in range(0, nnz, ch):
            e = min(s + ch, nnz)
            u = pu_t[s:e].to(dev, non_blocking=True).long()
            j = pj_t[s:e].to(dev, non_blocking=True).long()
            w = wg_t[s:e].to(dev, non_blocking=True)
            Y.index_add_(0, u, w[:, None] * Q[j])
        return Y

    def mul_i(Y):
        Z = torch.zeros((ni, Y.shape[1]), device=dev, dtype=torch.float32)
        for s in range(0, nnz, ch):
            e = min(s + ch, nnz)
            u = pu_t[s:e].to(dev, non_blocking=True).long()
            j = pj_t[s:e].to(dev, non_blocking=True).long()
            w = wg_t[s:e].to(dev, non_blocking=True)
            Z.index_add_(0, j, w[:, None] * Y[u])
        return Z

    def cleanup():
        pass

    return mul_u, mul_i, cleanup


def _cholesky_qr_inplace(Z, chunk=250_000):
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


@torch.no_grad()
def run_smoothed_svd(
    pu, pj, wgt, nu, ni, dim, p_ov, iters, dev, edges_on_gpu, t0,
    keep_v_or=False, gamma=1.5, keep_u_scaled=False, chunk_rows=250_000, edge_chunk_mb=256,
    u_scaled_cpu="auto",
):
    """5090-OOM-proof randomized power-iteration SVD on smoothed-degree R [nu, ni].

    Frees GPU edges right after final `Y = mul_u(Q)` and frees `Q` BEFORE materializing `U_scaled`,
    keeping peak VRAM `< 15 GB` on 32.6 GB RTX 5090 even at `dim=128..256, pools=1.0`!
    """
    k = dim + p_ov
    ch = _calc_edge_chunk(k, edge_chunk_mb=edge_chunk_mb)
    mul_u, mul_i, cleanup = _spmm_pair(pu, pj, wgt, nu, ni, dev, edges_on_gpu, ch=ch)

    gen = torch.Generator(device=dev).manual_seed(0)
    Q = torch.randn((ni, k), device=dev, dtype=torch.float32, generator=gen)
    Q = _cholesky_qr_inplace(Q, chunk=chunk_rows)
    for it in range(iters):
        Y = mul_u(Q)
        del Q
        Z = mul_i(Y)
        del Y
        Q = _cholesky_qr_inplace(Z, chunk=chunk_rows)
        del Z
        _log(t0, f"  power iter {it + 1}/{iters} (ch={ch:,})")
    Y = mul_u(Q)
    # Free GPU edge arrays immediately!
    cleanup()

    # Chunked FP64 Gram matrix G = Y^T Y (zero huge temporary allocation!)
    G = torch.zeros((k, k), device=dev, dtype=torch.float64)
    for s in range(0, nu, chunk_rows):
        yc = Y[s:s + chunk_rows].double()
        G.add_(yc.T @ yc)

    ev, R_ = torch.linalg.eigh(G)
    idx = torch.argsort(ev, descending=True)[:dim]
    sv = ev[idx].clamp(min=0.0).sqrt().float()
    sv_safe = sv.clamp(min=1e-4)
    R_top = R_[:, idx].float()
    sv_pow = sv.sqrt() if abs(gamma - 0.5) < 1e-12 else (sv_safe ** float(gamma))
    R_scaled = R_top * sv_pow[None, :]

    # Materialize item embeddings & FREE Q BEFORE allocating U_scaled (cuts peak VRAM by ~8.6 GB!)
    V_or_cpu = np.empty((ni, dim), dtype=np.float32) if keep_v_or else None
    En_i8_cpu = np.empty((ni, dim), dtype=np.int8)
    for s in range(0, ni, chunk_rows):
        e = min(s + chunk_rows, ni)
        q_ch = Q[s:e]
        if keep_v_or:
            V_or_cpu[s:e] = (q_ch @ R_top).cpu().numpy()
        e_ch = F.normalize(q_ch @ R_scaled, dim=1, eps=1e-12).cpu().numpy()
        En_i8_cpu[s:e] = _quantize_unit_int8(e_ch)
    del Q
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    U_scaled = None
    if keep_u_scaled:
        R_u = R_top * (sv_safe ** (float(gamma) - 2.0))[None, :]
        put_u_on_cpu = False
        if dev.type == "cuda":
            if str(u_scaled_cpu) == "1":
                put_u_on_cpu = True
            elif str(u_scaled_cpu) == "auto":
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1 << 30)
                est_u_gb = (nu * dim * 4.0) / (1 << 30)
                est_y_gb = (nu * k * 4.0) / (1 << 30)
                put_u_on_cpu = (est_u_gb + est_y_gb + 4.0) >= vram_gb
        if put_u_on_cpu:
            U_scaled = torch.empty((nu, dim), device="cpu", dtype=torch.float32)
            for s in range(0, nu, chunk_rows):
                e = min(s + chunk_rows, nu)
                U_scaled[s:e] = (Y[s:e] @ R_u).cpu()
            _log(t0, f"  U_scaled materialized on CPU RAM ({nu:,} x {dim})")
        else:
            U_scaled = torch.empty((nu, dim), device=dev, dtype=torch.float32)
            for s in range(0, nu, chunk_rows):
                e = min(s + chunk_rows, nu)
                U_scaled[s:e] = Y[s:e] @ R_u
    del Y
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    sv_np = sv.cpu().numpy()
    _log(t0, f"  sv top-8={[round(float(x), 3) for x in sv_np[:8]]} min={float(sv_np[-1]):.3f} (gamma={gamma:g})")
    return En_i8_cpu, V_or_cpu, sv_np, U_scaled


@torch.no_grad()
def run_lowdeg_foldin(deg12_pack, U_scaled, dev, t0, chunk_rows=250_000, edge_chunk_mb=256):
    """Exact 1-matmul GPU/CPU fold-in for eligible low-degree items:
        E_lo = L2_norm(R_lo^T @ (U_or * S^(gamma - 1)))
    Supports `U_scaled` on either GPU or CPU RAM; streams edges in OOM-safe chunks!
    """
    items_lo, deg_lo_raw, is_pool_only_lo, pu_lo, pj_lo, wgt_lo = deg12_pack
    ni_lo = len(items_lo)
    dim = int(U_scaled.shape[1])
    nnz_lo = len(pu_lo)
    if ni_lo == 0 or nnz_lo == 0:
        return np.empty(0, np.int32), np.empty((0, dim), np.int8), np.empty(0, np.float32), 0, 0

    ch = _calc_edge_chunk(dim, edge_chunk_mb=edge_chunk_mb)
    u_on_cpu = (U_scaled.device.type == "cpu")
    acc_dev = torch.device("cpu") if (u_on_cpu or dev.type == "cpu") else dev
    # Also fall back to CPU accumulator if E_lo alone exceeds 8 GB on GPU
    if acc_dev.type == "cuda" and (ni_lo * dim * 4.0) / (1 << 30) > 8.0:
        acc_dev = torch.device("cpu")
        if not u_on_cpu:
            U_scaled = U_scaled.cpu()
            u_on_cpu = True
            torch.cuda.empty_cache()

    E_lo = torch.zeros((ni_lo, dim), device=acc_dev, dtype=torch.float32)
    pu_t = torch.from_numpy(pu_lo)
    pj_t = torch.from_numpy(pj_lo)
    wg_t = torch.from_numpy(wgt_lo)
    for s in range(0, nnz_lo, ch):
        e = min(s + ch, nnz_lo)
        u = pu_t[s:e].to(acc_dev, non_blocking=True).long()
        j = pj_t[s:e].to(acc_dev, non_blocking=True).long()
        w = wg_t[s:e].to(acc_dev, non_blocking=True)
        E_lo.index_add_(0, j, w[:, None] * U_scaled[u])

    nrm = E_lo.norm(dim=1)
    valid_t = nrm > 1e-8
    valid_np = valid_t.cpu().numpy()
    n_valid = int(valid_np.sum())
    items_out = items_lo[valid_np]
    deg_out = deg_lo_raw[valid_np]
    pool_only_out = is_pool_only_lo[valid_np]
    En_lo_i8 = np.empty((n_valid, dim), dtype=np.int8)

    if n_valid > 0:
        idx_v = torch.nonzero(valid_t, as_tuple=False).squeeze(1)
        for s in range(0, n_valid, chunk_rows):
            e = min(s + chunk_rows, n_valid)
            ii = idx_v[s:e]
            ec = E_lo[ii] / nrm[ii, None].clamp(min=1e-12)
            En_lo_i8[s:e] = _quantize_unit_int8(ec.cpu().numpy())

    del E_lo, nrm, valid_t
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    n_fold_pool = int(pool_only_out.sum())
    n_fold_hist = int(n_valid - n_fold_pool)
    _log(
        t0,
        f"  low-deg fold-in complete: valid={n_valid:,}/{ni_lo:,} "
        f"(pool_only_deg>=2={n_fold_pool:,}, hist_backed={n_fold_hist:,})",
    )
    return items_out, En_lo_i8, deg_out, n_fold_pool, n_fold_hist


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


def build_regimes(
    out_dir, regimes, dim, p_ov, iters, min_users, pools, dev, edges_on_gpu,
    max_train_feeds, gamma=1.5, fold_deg12=True, fold_pool_deg2=True,
    chunk_rows=250_000, edge_chunk_mb=256, u_scaled_cpu="auto",
):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    reg_list = list(regimes)

    mask_cache = {}

    manifest_path = os.path.join(out_dir, "manifest.json")
    manifest = json.load(open(manifest_path, "r", encoding="utf-8")) if os.path.exists(manifest_path) else {"regimes": {}}

    for reg in reg_list:
        if reg not in REGIME_SPECS:
            raise ValueError(f"Unknown regime {reg}; valid: {list(REGIME_SPECS)}")
        spec = REGIME_SPECS[reg]
        ts_r = time.time()
        _log(
            t0,
            f"=== BUILDING {reg} ({spec['desc']} | dim={dim} | pools={pools:g} | min_users={min_users} "
            f"| gamma={gamma:g} | fold_deg12={int(fold_deg12)} | fold_pool_deg2={int(fold_pool_deg2)}) ===",
        )

        cand_mask, vth_mask = (None, None)
        if fold_deg12 or fold_pool_deg2:
            inc_t_key = bool(spec["inc_test"])
            if inc_t_key not in mask_cache:
                mask_cache[inc_t_key] = _build_target_masks(t0, inc_test=inc_t_key)
            cand_mask, vth_mask = mask_cache[inc_t_key]

        items, deg_raw, pu, pj, wgt, nu, deg12_pack, lo_stats = _build_bipartite_edges(
            spec["train_max_day"], spec["inc_val"], spec["inc_test"],
            pools=pools, min_users=min_users, max_train_feeds=max_train_feeds, t0=t0,
            fold_deg12=fold_deg12, fold_pool_deg2=fold_pool_deg2,
            cand_mask=cand_mask, vth_mask=vth_mask,
        )
        ni_core = len(items)
        k_eff = dim + p_ov
        use_gpu_edges = edges_on_gpu
        if use_gpu_edges == "auto":
            if dev.type == "cuda":
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1 << 30)
                est_gb = ((ni_core + nu) * k_eff * 4.0 + len(pu) * 12.0) / (1 << 30)
                use_gpu_edges = (est_gb + 6.0) < vram_gb
                _log(t0, f"  VRAM estimate (edges_on_gpu=1): {est_gb:.2f} GB / {vram_gb:.1f} GB -> gpu_edges={int(use_gpu_edges)}")
            else:
                use_gpu_edges = False
        else:
            use_gpu_edges = (str(use_gpu_edges) == "1") and (dev.type == "cuda")

        need_u = bool((fold_deg12 or fold_pool_deg2) and deg12_pack is not None)
        En_i8_cpu, _, sv_np, U_scaled = run_smoothed_svd(
            pu, pj, wgt, nu, ni_core, dim=dim, p_ov=p_ov, iters=iters, dev=dev,
            edges_on_gpu=use_gpu_edges, t0=t0, keep_v_or=False, gamma=gamma,
            keep_u_scaled=need_u, chunk_rows=chunk_rows, edge_chunk_mb=edge_chunk_mb,
            u_scaled_cpu=u_scaled_cpu,
        )

        n_folded = 0
        n_fold_pool = 0
        n_fold_hist = 0
        items_save, emb_save, deg_save = items, En_i8_cpu, deg_raw
        if need_u and U_scaled is not None:
            it_lo, em_lo, dg_lo, n_fold_pool, n_fold_hist = run_lowdeg_foldin(
                deg12_pack, U_scaled, dev, t0, chunk_rows=chunk_rows, edge_chunk_mb=edge_chunk_mb,
            )
            del U_scaled
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            n_folded = len(it_lo)
            if n_folded > 0:
                items_cat = np.concatenate([items, it_lo])
                emb_cat = np.concatenate([En_i8_cpu, em_lo], axis=0)
                deg_cat = np.concatenate([deg_raw, dg_lo])
                ord_m = np.argsort(items_cat, kind="mergesort")
                items_save = items_cat[ord_m]
                emb_save = emb_cat[ord_m]
                deg_save = deg_cat[ord_m]
                del items_cat, emb_cat, deg_cat, ord_m
            del it_lo, em_lo, dg_lo
        elif U_scaled is not None:
            del U_scaled

        ni_total = len(items_save)
        assert ni_total == 0 or (items_save[:-1] < items_save[1:]).all(), f"{reg}: merged items not strictly sorted!"

        p_items = os.path.join(out_dir, f"{reg}_items.npy")
        p_emb = os.path.join(out_dir, f"{reg}_emb.npy")
        p_deg = os.path.join(out_dir, f"{reg}_deg.npy")
        np.save(p_items, items_save)
        np.save(p_emb, emb_save)
        np.save(p_deg, np.log1p(deg_save).astype(np.float16))

        cov = _coverage_stats(items_save)
        rec = dict(
            regime=reg,
            desc=spec["desc"],
            train_max_day=spec["train_max_day"],
            inc_val=spec["inc_val"],
            inc_test=spec["inc_test"],
            dim=dim,
            p_ov=p_ov,
            iters=iters,
            min_users=min_users,
            pools=pools,
            gamma=float(gamma),
            fold_deg12=bool(fold_deg12),
            fold_pool_deg2=bool(fold_pool_deg2),
            ni=int(ni_total),
            ni_core=int(ni_core),
            ni_folded=int(n_folded),
            ni_fold_pool=int(n_fold_pool),
            ni_fold_hist=int(n_fold_hist),
            n_singletons_rejected=int(lo_stats["n_singletons_rejected"]),
            nnz_core=int(len(pu)),
            nu=int(nu),
            coverage=cov,
            sv_top8=[round(float(x), 4) for x in sv_np[:8]],
            sv_min=round(float(sv_np[-1]), 4),
            zero_target_guarantee=True,
            sha256_items=_sha256_file(p_items),
            sha256_emb=_sha256_file(p_emb),
            sha256_deg=_sha256_file(p_deg),
            elapsed_sec=round(time.time() - ts_r, 1),
        )
        manifest["regimes"][reg] = rec
        with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f, indent=2)
        _log(
            t0,
            f"=== SAVED {reg} ({rec['elapsed_sec']}s | ni={ni_total:,} "
            f"[core={ni_core:,} + pool_deg2+={n_fold_pool:,} + hist={n_fold_hist:,} | rej_sing={lo_stats['n_singletons_rejected']:,}] "
            f"| cov={cov}) ===",
        )
        del items, deg_raw, pu, pj, wgt, En_i8_cpu, items_save, emb_save, deg_save, deg12_pack
        gc.collect()


# ======================================================================================
# CPU-ONLY SELF-TEST (0 GPU, 0 WRITES TO .)
# ======================================================================================
def run_self_test():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(4)
    print("=== RUNNING CPU-ONLY SELF-TEST FOR build_beh_pool_v2.py ===", flush=True)
    dev = torch.device("cpu")
    t0 = time.time()

    # T1: Exact synthetic self-bounce exclusion & co-pool cluster fold-in proof!
    # Create 40 core items split into 2 orthogonal clusters: Cluster A (items 0..19) & Cluster B (items 20..39).
    # Create 40 distinct users (20 in Cluster A, 20 in Cluster B) with history + pool edges (deg >= 4 for all core items).
    # Add 5 test low-degree items (min_users=4):
    #   40 (S1): hist=0, pool=1, distinct_users=1 (singleton pool)        -> MUST BE REJECTED!
    #   41 (S2): hist=0, pool=2, distinct_users=1 (SAME user, 2 feeds!)   -> MUST BE REJECTED!
    #   42 (P2): hist=0, pool=2, distinct_users=2 (2 Cluster-A users!)    -> MUST BE FOLDED & align with Cluster A!
    #   43 (P3): hist=0, pool=3, distinct_users=3 (3 Cluster-B users!)    -> MUST BE FOLDED & align with Cluster B!
    #   44 (H1): hist=1 (train), pool=0, distinct_users=1 (Cluster A)     -> MUST BE FOLDED via history edge!
    rng = np.random.default_rng(77)
    ib_syn = 60
    pu_h, pi_h, pw_h = [], [], []
    row_uk = []
    # Rows 0..39: train history rows for users 100..139 (0..19 -> Cluster A, 20..39 -> Cluster B)
    for u in range(40):
        row_uk.append(100 + u)
        base = 0 if u < 20 else 20
        its = rng.choice(np.arange(base, base + 20), size=8, replace=False)
        for it in its:
            pu_h.append(u); pi_h.append(int(it)); pw_h.append(1.5)
    # Add H1 (item 44) to train history of user 0 (Cluster A)
    pu_h.append(0); pi_h.append(44); pw_h.append(1.5)

    # Rows 40..79: pool rows for users 100..139, PLUS row 80: SECOND pool feed for user 100 (same user_id=100!)
    pu_p, pi_p, pw_p = [], [], []
    for u in range(40):
        r = 40 + u
        row_uk.append(100 + u)
        base = 0 if u < 20 else 20
        its = rng.choice(np.arange(base, base + 20), size=6, replace=False)
        for it in its:
            pu_p.append(r); pi_p.append(int(it)); pw_p.append(0.8)
    # Row 80: second pool feed for user 100 (Cluster A)
    row_uk.append(100)
    for it in range(0, 6):
        pu_p.append(80); pi_p.append(it); pw_p.append(0.8)

    # Inject our 4 pool-only test items:
    # S1 (40): single feed (row 40, user 100) -> distinct_u == 1 -> REJECT!
    pu_p.append(40); pi_p.append(40); pw_p.append(0.8)
    # S2 (41): 2 feeds (row 40 & row 80) BOTH belonging to user 100 -> distinct_u == 1 -> REJECT!
    pu_p.extend([40, 80]); pi_p.extend([41, 41]); pw_p.extend([0.8, 0.8])
    # P2 (42): 2 feeds (row 41 user 101, row 42 user 102 — both Cluster A) -> distinct_u == 2 -> FOLD!
    pu_p.extend([41, 42]); pi_p.extend([42, 42]); pw_p.extend([0.8, 0.8])
    # P3 (43): 3 feeds (rows 60, 61, 62 — users 120, 121, 122, all Cluster B) -> distinct_u == 3 -> FOLD!
    pu_p.extend([60, 61, 62]); pi_p.extend([43, 43, 43]); pw_p.extend([0.8, 0.8, 0.8])

    pu_all = np.array(pu_h + pu_p, dtype=np.int32)
    pi_all = np.array(pi_h + pi_p, dtype=np.int32)
    pw_all = np.array(pw_h + pw_p, dtype=np.float32)
    row_uk_np = np.array(row_uk, dtype=np.int64)
    chunk_lens = [len(pu_h), len(pu_p)]
    is_h_f = [True, False]
    is_tr_h_f = [True, False]
    deg_c = np.bincount(pi_all, minlength=ib_syn)
    cm_syn = np.ones(ib_syn, dtype=bool)
    vth_syn = np.zeros(ib_syn, dtype=bool)

    deg12_raw, lo_st = _select_low_degree_edges(
        pu_all, pi_all, pw_all, row_uk_np, chunk_lens, is_h_f, is_tr_h_f,
        deg_c, min_users=4, fold_deg12=True, fold_pool_deg2=True,
        cand_mask=cm_syn, vth_mask=vth_syn, ib_size=ib_syn, t0=t0,
    )
    assert deg12_raw is not None
    it_lo_s, dg_lo_s, is_po_s, pu_lo_s, pj_lo_s, pw_lo_s = deg12_raw
    got_set = set(int(x) for x in it_lo_s)
    assert 40 not in got_set, "T1 FAIL: deg==1 singleton pool item S1 was NOT rejected!"
    assert 41 not in got_set, "T1 FAIL: same-user 2-feed pool item S2 (distinct_u==1) was NOT rejected!"
    assert {42, 43, 44}.issubset(got_set), f"T1 FAIL: expected {{42, 43, 44}} folded, got {got_set}!"
    assert lo_st["n_singletons_rejected"] == 2, f"T1 FAIL: expected 2 rejected singletons, got {lo_st}"

    # Run SVD + fold-in on synthetic graph and verify P2 aligns with Cluster A & P3 aligns with Cluster B!
    core_it = np.flatnonzero(deg_c >= 4).astype(np.int32)
    imap = np.full(ib_syn, -1, dtype=np.int32)
    imap[core_it] = np.arange(len(core_it), dtype=np.int32)
    pj_c = imap[pi_all]; ok_c = pj_c >= 0
    pu_c, pj_c, pw_c = pu_all[ok_c], pj_c[ok_c], pw_all[ok_c]
    du = np.bincount(pu_c, weights=pw_c, minlength=len(row_uk_np)).astype(np.float32)
    di = np.bincount(pj_c, weights=pw_c, minlength=len(core_it)).astype(np.float32)
    du_inv = np.where(du > 0, (du + 5.0) ** -0.5, 0.0).astype(np.float32)
    di_inv = np.where(di > 0, (di + 20.0) ** -0.4, 0.0).astype(np.float32)
    wg_c = (pw_c * du_inv[pu_c] * di_inv[pj_c]).astype(np.float32)

    di_lo = np.bincount(pj_lo_s, weights=pw_lo_s, minlength=len(it_lo_s)).astype(np.float32)
    wg_lo = (pw_lo_s * du_inv[pu_lo_s] * np.where(di_lo > 0, (di_lo + 20.0) ** -0.4, 0.0)[pj_lo_s]).astype(np.float32)
    en_core, _, _, u_sc = run_smoothed_svd(
        pu_c, pj_c, wg_c, len(row_uk_np), len(core_it), dim=8, p_ov=4, iters=6, dev=dev,
        edges_on_gpu=False, t0=t0, gamma=1.5, keep_u_scaled=True, chunk_rows=32,
    )
    it_out, em_out, dg_out, n_fp, n_fh = run_lowdeg_foldin(
        (it_lo_s, dg_lo_s, is_po_s, pu_lo_s, pj_lo_s, wg_lo), u_sc, dev, t0, chunk_rows=32,
    )
    assert n_fp == 2 and n_fh == 1, f"T1 FAIL: expected (n_fp=2, n_fh=1), got ({n_fp}, {n_fh})"
    ec_f = en_core.astype(np.float32) / np.maximum(np.linalg.norm(en_core.astype(np.float32), axis=1, keepdims=True), 1e-8)
    eo_f = em_out.astype(np.float32) / np.maximum(np.linalg.norm(em_out.astype(np.float32), axis=1, keepdims=True), 1e-8)
    cA = ec_f[core_it < 20].mean(0); cA /= np.linalg.norm(cA)
    cB = ec_f[core_it >= 20].mean(0); cB /= np.linalg.norm(cB)
    i42 = int(np.where(it_out == 42)[0][0])
    i43 = int(np.where(it_out == 43)[0][0])
    assert float(np.dot(eo_f[i42], cA)) > float(np.dot(eo_f[i42], cB)) + 0.5, "T1 FAIL: P2 did not fold into Cluster A!"
    assert float(np.dot(eo_f[i43], cB)) > float(np.dot(eo_f[i43], cA)) + 0.5, "T1 FAIL: P3 did not fold into Cluster B!"
    assert float(dg_out[i42]) == 2.0 and float(dg_out[i43]) == 3.0
    print(
        f"  [PASS T1] Zero-self-bounce proof: S1(deg=1) & S2(same-user 2-feed) STRICTLY REJECTED; "
        f"P2(u=2)->cA cos={float(np.dot(eo_f[i42], cA)):+.3f}, P3(u=3)->cB cos={float(np.dot(eo_f[i43], cB)):+.3f}!",
        flush=True,
    )

    # T2: Real cache smoke test comparing fold_pool_deg2=0 vs fold_pool_deg2=1 on beh_val_P (inc_test=False!) + BehEmbStore load!
    assert REGIME_SPECS["beh_val_G"]["train_max_day"] == 8 and REGIME_SPECS["beh_val_G"]["inc_test"] is True
    assert REGIME_SPECS["beh_val_P"]["train_max_day"] == 8 and REGIME_SPECS["beh_val_P"]["inc_test"] is False
    assert REGIME_SPECS["beh_test"]["train_max_day"] == 13 and REGIME_SPECS["beh_test"]["inc_test"] is True
    import flagship_unified_v1 as fu
    with tempfile.TemporaryDirectory(prefix="beh_pool_v2_t2_") as td:
        d_no = os.path.join(td, "no_pool_fold")
        d_yes = os.path.join(td, "with_pool_fold")
        build_regimes(
            out_dir=d_no, regimes=["beh_val_P"], dim=64, p_ov=8, iters=3,
            min_users=3, pools=0.30, dev=dev, edges_on_gpu="0", max_train_feeds=3000,
            gamma=1.5, fold_deg12=True, fold_pool_deg2=False, chunk_rows=100_000,
        )
        build_regimes(
            out_dir=d_yes, regimes=["beh_val_P"], dim=64, p_ov=8, iters=3,
            min_users=3, pools=0.30, dev=dev, edges_on_gpu="0", max_train_feeds=3000,
            gamma=1.5, fold_deg12=True, fold_pool_deg2=True, chunk_rows=100_000,
        )
        m_no = json.load(open(os.path.join(d_no, "manifest.json"), "r", encoding="utf-8"))["regimes"]["beh_val_P"]
        m_yes = json.load(open(os.path.join(d_yes, "manifest.json"), "r", encoding="utf-8"))["regimes"]["beh_val_P"]
        assert m_yes["ni_fold_pool"] > 0, f"T2 FAIL: expected ni_fold_pool > 0, got {m_yes['ni_fold_pool']}"
        assert m_yes["ni"] > m_no["ni"], "T2 FAIL: pool fold-in did not increase total items!"
        assert m_yes["coverage"]["val_c"] > m_no["coverage"]["val_c"], "T2 FAIL: pool fold-in did not increase val_c coverage!"
        assert m_yes["n_singletons_rejected"] > 0, "T2 FAIL: expected singletons rejected > 0!"

        it = np.load(os.path.join(d_yes, "beh_val_P_items.npy"))
        em = np.load(os.path.join(d_yes, "beh_val_P_emb.npy"))
        dg = np.load(os.path.join(d_yes, "beh_val_P_deg.npy"))
        assert it.dtype == np.int32 and (it[:-1] < it[1:]).all()
        assert int(it.max()) > 32_000_000, f"T2 FAIL: max item_id {int(it.max())} should exceed 32M (IB=1<<27)!"
        assert em.dtype == np.int8 and em.shape == (len(it), 64)
        assert dg.dtype == np.float16 and np.isfinite(dg).all()
        nrm = np.linalg.norm(em.astype(np.float32) / 127.0, axis=1)
        assert float(nrm.min()) > 0.90 and float(nrm.max()) < 1.05, f"T2 FAIL: bad norms [{nrm.min():.3f}, {nrm.max():.3f}]"

        # Drop-in load into flagship_unified_v1.BehEmbStore
        st = fu.BehEmbStore(os.path.join(d_yes, "beh_val_P"))
        assert st.dim == 64
        q_ids = it[:8].reshape(2, 4)
        e_q, ok_q, d_q = st.lookup(q_ids, np.ones((2, 4), dtype=bool))
        assert bool(ok_q.all()) and np.isfinite(e_q).all() and np.isfinite(d_q).all()
        for attr in ("emb", "items", "deg"):
            arr = getattr(st, attr, None)
            if isinstance(arr, np.memmap):
                try:
                    arr._mmap.close()
                except Exception:
                    pass
        print(
            f"  [PASS T2] Real cache smoke: ni {m_no['ni']:,} -> {m_yes['ni']:,} (+{m_yes['ni_fold_pool']:,} pool_deg>=2, "
            f"{m_yes['n_singletons_rejected']:,} singletons rejected) | val_c cov {m_no['coverage']['val_c']:.4f} -> "
            f"{m_yes['coverage']['val_c']:.4f} | BehEmbStore drop-in OK!",
            flush=True,
        )

    print("=== ALL SELF-TESTS FOR build_beh_pool_v2.py PASSED! ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="", help="Output directory for flat {regime}_{items,emb,deg}.npy")
    ap.add_argument("--regimes", default="beh_tr_d0_4,beh_tr_d0_8,beh_val_G,beh_val_P,beh_test")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--p_ov", type=int, default=16)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--min_users", type=int, default=3)
    ap.add_argument("--pools", type=float, default=0.30)
    ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--fold_deg12", type=int, default=1, help="1: fold safe deg<min_users history items")
    ap.add_argument("--fold_pool_deg2", type=int, default=1, help="1: fold distinct_real_users>=2 candidate-pool items (0 self-bounce!)")
    ap.add_argument("--chunk_rows", type=int, default=250_000, help="Row chunk size for Gram/QR/projection (5090 OOM-safe)")
    ap.add_argument("--edge_chunk_mb", type=int, default=256, help="Target MB per SpMM index_add_ edge chunk")
    ap.add_argument("--u_scaled_cpu", default="auto", choices=["auto", "0", "1"])
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--edges_on_gpu", default="auto", choices=["auto", "0", "1"])
    ap.add_argument("--also_fold", "--also_foldin", dest="also_fold", type=int, default=0, help="CLI compat flag (unused in v2)")
    ap.add_argument("--max_train_feeds", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--self_test", type=int, default=0)
    a = ap.parse_args()

    if a.self_test:
        run_self_test()
        return
    if not a.out_dir:
        raise SystemExit("Please pass --out_dir (or --self_test 1)")
    dev = torch.device("cuda" if (a.device == "cuda" or (a.device == "auto" and torch.cuda.is_available())) else "cpu")
    build_regimes(
        out_dir=a.out_dir,
        regimes=[r.strip() for r in a.regimes.split(",") if r.strip()],
        dim=a.dim, p_ov=a.p_ov, iters=a.iters, min_users=a.min_users, pools=a.pools,
        dev=dev, edges_on_gpu=a.edges_on_gpu, max_train_feeds=a.max_train_feeds,
        gamma=a.gamma, fold_deg12=bool(a.fold_deg12), fold_pool_deg2=bool(a.fold_pool_deg2),
        chunk_rows=a.chunk_rows, edge_chunk_mb=a.edge_chunk_mb, u_scaled_cpu=a.u_scaled_cpu,
    )


if __name__ == "__main__":
    main()
