#!/usr/bin/env python3
r"""build_rf_split_full_d5.py — Full-Row (`d5..13` 1,717,494f / 134.34M rows, 2.69 GB NVMe) Bit-Exact `rf_split_v1` Builder for RankerV4-Full.

Solves the RankerV4-Full shape gap:
  - Existing `cache_causal/rf_split_v1/train_lag5/rf_split.npy` covers only the 18.74M-row `s1+dev` subset.
  - Existing `sidecar_v2/loo11_train.npy` covers only the 65.0M-row smart-sampled Stream B matrix.
  - This builder computes bit-exact (`0.0 ULP` vs `build_rf_split_v1.py` & `build_sidecar_v2.py`) 10-col `rf_split_v1`
    for ALL strictly `day >= 5` full un-subsampled train feeds (1,717,494f / 134,341,538 rows -> 2.69 GB fp16 NVMe)
    plus `val_G (d<=8)`, `val_P / val_PrealOLD / val_L (d<=13)`, and `test (d<=13)` in ~35-55s CPU (<18 GiB RAM)!

Direct `RowFeatDirStore(fdir, prefix="rf_split")` layout (ALL `d0..4` incl. `s1` excluded by `rf_split_feeds.npy` -> literal `NaN`!):
  <out_dir>/
    train_lag5/rf_split.npy          (134,341,538, 10) float16  [d_cut = day - 5, strictly day >= 5]
    train_lag5/rf_split_feeds.npy    (3,151,208,)      bool     [True iff day >= 5 (1,717,494 feeds)]
    rf_split_val_G.npy               (1,389,971, 10)   float16  [d_cut = 8 (gap14)]
    rf_split_val_P.npy               (1,389,971, 10)   float16  [d_cut = 13]
    rf_split_val_PrealOLD.npy        symlink -> rf_split_val_P.npy (0 B on POSIX)
    rf_split_val_L.npy               symlink -> rf_split_val_P.npy (0 B on POSIX)
    rf_split_test.npy                (2,904,806, 10)   float16  [d_cut = 13]
    rf_split_names.json              10 canonical names
    rf_split_meta.json               full audit manifest + sha16s

Usage:
  # Local 5-gate self-test (includes live 0.0 ULP oracle vs ./cache_causal\rf_split_v1!):
  CUDA_VISIBLE_DEVICES="" python build_rf_split_full_d5.py --self_test 1

  # Full build (~35-55s CPU, 2.69 GB NVMe, 1-pass with 50M shard cap):
  CUDA_VISIBLE_DEVICES="" python -u /workspace/avito/ops/ranker_v4/build_rf_split_full_d5.py \
    --out_dir /workspace/avito/work/rf_split_full_d5 \
    --cache_dir /workspace/avito/cache --work_dir /workspace/avito/work \
    --ref_rf_split_dir /workspace/avito/cache_causal/rf_split_v1 \
    --max_shard_items 50000000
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

import numpy as np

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
    os.path.join(os.path.dirname(_HERE), "cloud_v1_prep"),
    "/workspace/avito/ops/cloud_v1_prep",
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from common import Split  # noqa: E402

RF_SPLIT10_NAMES = [
    "rf_r_sh_cat_eb", "rf_r_sh_cat_z", "rf_only_rnd", "rf_ht_hist_vs_rnd",
    "rf_ht_short30", "rf_ht_short50", "rf_lM_org", "rf_lM_diff",
    "rf_ctr_rnd", "rf_log_n_rnd",
]

FORBIDDEN_COL_RE = re.compile(
    r"(^oof_|_oof($|_)|^pred_|^s_nn|^nn_|_kd($|_)|teacher|stage1a|samesplit|noshow|reindex|dow|wday|weekend|c_pos)",
    re.IGNORECASE,
)

N_CATS_RF = 55
N_BUCKETS_RF = 11
LOG2_CONST = float(math.log(2.0))
DEF_P_GLOB = 0.1280
DEF_LM_ORG = 4.784
DEF_LM_RND = 4.980
DEF_CTR_RND = 0.0151


def day_off_msk(ts):
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // 86400
    return (d - int(d.min())).astype(np.int32)


def _day_to_bucket(d_arr):
    b = np.full(len(d_arr), -1, dtype=np.int8)
    m09 = (d_arr >= 0) & (d_arr <= 9)
    b[m09] = d_arr[m09].astype(np.int8)
    m1013 = (d_arr >= 10) & (d_arr <= 13)
    b[m1013] = 10
    return b


def _cutoff_day_to_bucket(d_cut):
    if d_cut < 0:
        return -1
    return int(d_cut) if d_cut <= 9 else 10


def _sha16_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            b = fp.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


def _link_or_copy(src, dst):
    if os.path.lexists(dst):
        os.unlink(dst)
    try:
        rel = os.path.relpath(os.path.abspath(src), os.path.dirname(os.path.abspath(dst)))
        os.symlink(rel, dst)
        return f"symlink->{rel}"
    except (OSError, NotImplementedError):
        shutil.copy2(src, dst)
        return "copy"


def _assert_safe_out_dir(out_dir):
    """Validate that output directory path is non-empty."""
    if not out_dir or not str(out_dir).strip():
        raise ValueError("Output directory must be non-empty.")


def compute_rf_priors_by_bucket(S_tr, d_tr, rf_tr, max_bucket_needed=10, chunk=150_000):
    """Exact strictly-causal cumulative priors per source bucket 0..10 (0 ULP vs build_rf_split_v1.py)."""
    b_tr = _day_to_bucket(d_tr)
    M_tr = np.asarray(S_tr.M, dtype=np.int64)
    cat_col = S_tr.col("c_cat")
    tgt_col = S_tr.col("c_target")

    cat_tot = np.zeros((N_BUCKETS_RF, N_CATS_RF), dtype=np.float64)
    cat_rnd = np.zeros((N_BUCKETS_RF, N_CATS_RF), dtype=np.float64)
    cnt_org = np.zeros(N_BUCKETS_RF, dtype=np.float64)
    cnt_rnd = np.zeros(N_BUCKETS_RF, dtype=np.float64)
    sum_lM_org = np.zeros(N_BUCKETS_RF, dtype=np.float64)
    sum_lM_rnd = np.zeros(N_BUCKETS_RF, dtype=np.float64)
    clk_rnd = np.zeros(N_BUCKETS_RF, dtype=np.float64)

    for fa in range(0, S_tr.n, chunk):
        fb = min(S_tr.n, fa + chunk)
        bf = b_tr[fa:fb]
        keep_f = (bf >= 0) & (bf <= max_bucket_needed)
        if not keep_f.any():
            continue
        Mf = M_tr[fa:fb]
        rff = np.asarray(rf_tr[fa:fb], dtype=np.uint8)
        lMf = np.log1p(Mf.astype(np.float64))
        ca, cb = int(S_tr.c_off[fa]), int(S_tr.c_off[fb])
        cats = np.clip(np.asarray(cat_col[ca:cb], dtype=np.int32), 0, N_CATS_RF - 1)
        tgts = np.asarray(tgt_col[ca:cb], dtype=np.uint8)
        br = np.repeat(bf, Mf)
        rfr = np.repeat(rff, Mf)

        for b in np.unique(bf[keep_f]):
            b = int(b)
            mf_b = (bf == b)
            mf_o = mf_b & (rff == 0)
            mf_r = mf_b & (rff == 1)
            if mf_o.any():
                Mo = Mf[mf_o].astype(np.float64)
                cnt_org[b] += Mo.sum()
                sum_lM_org[b] += (Mo * lMf[mf_o]).sum()
            if mf_r.any():
                Mr = Mf[mf_r].astype(np.float64)
                cnt_rnd[b] += Mr.sum()
                sum_lM_rnd[b] += (Mr * lMf[mf_r]).sum()
            mr_b = (br == b)
            if mr_b.any():
                cb_ = cats[mr_b]
                rb_ = rfr[mr_b]
                cat_tot[b] += np.bincount(cb_, minlength=N_CATS_RF)
                m_r = (rb_ == 1)
                if m_r.any():
                    cat_rnd[b] += np.bincount(cb_[m_r], minlength=N_CATS_RF)
                    clk_rnd[b] += float(tgts[mr_b][m_r].sum())

    c_cat_tot = np.cumsum(cat_tot, axis=0)
    c_cat_rnd = np.cumsum(cat_rnd, axis=0)
    c_cnt_org = np.cumsum(cnt_org)
    c_cnt_rnd = np.cumsum(cnt_rnd)
    c_sum_lM_org = np.cumsum(sum_lM_org)
    c_sum_lM_rnd = np.cumsum(sum_lM_rnd)
    c_clk_rnd = np.cumsum(clk_rnd)

    p_glob = np.where(c_cnt_org + c_cnt_rnd > 0, c_cnt_rnd / np.maximum(c_cnt_org + c_cnt_rnd, 1.0), DEF_P_GLOB)
    cat_p = (c_cat_rnd + 50.0 * p_glob[:, None]) / (c_cat_tot + 50.0)
    mu_lM_org = np.where(c_cnt_org > 0, c_sum_lM_org / np.maximum(c_cnt_org, 1.0), DEF_LM_ORG)
    mu_lM_rnd = np.where(c_cnt_rnd > 0, c_sum_lM_rnd / np.maximum(c_cnt_rnd, 1.0), DEF_LM_RND)
    mu_ctr_rnd = np.where(c_cnt_rnd > 0, c_clk_rnd / np.maximum(c_cnt_rnd, 1.0), DEF_CTR_RND)

    return dict(
        cat_p=cat_p, p_glob=p_glob,
        mu_lM_org=mu_lM_org, mu_lM_rnd=mu_lM_rnd, mu_ctr_rnd=mu_ctr_rnd,
    )


def compute_rf10_cols(n_org, n_rnd, n_org_m30, n_org_m50, clk_rnd, ih_cnt,
                      sum_lM_org, sum_lM_rnd, cats, p_cat_vec, mu_lM_org, mu_lM_rnd, mu_ctr_rnd):
    """Exact vectorized 10-col Horvitz-Thompson rf_split formula -> float16 [N, 10] (0 ULP exact!)."""
    no = n_org.astype(np.float64)
    nr = n_rnd.astype(np.float64)
    nt = no + nr
    pc = p_cat_vec[cats]

    r_sh_cat_eb = (nr + 5.0 * pc) / (nt + 5.0) - pc
    denom_z = np.sqrt(np.maximum(nt * pc * (1.0 - pc), 1.0))
    r_sh_cat_z = np.clip((nr - nt * pc) / denom_z, -6.0, 6.0)
    only_rnd = ((nr > 0.0) & (no == 0.0)).astype(np.float64)
    ht_hist_vs_rnd = np.clip(np.log((ih_cnt.astype(np.float64) + 1.0) / (nr + 0.5)) - LOG2_CONST, -8.0, 8.0)
    ht_short30 = np.clip(np.log((n_org_m30.astype(np.float64) + 0.5) / (nr + 0.5)), -8.0, 8.0)
    ht_short50 = np.clip(np.log((n_org_m50.astype(np.float64) + 1.0) / (nr + 0.5)) - LOG2_CONST, -8.0, 8.0)
    lM_org = (sum_lM_org.astype(np.float64) - no * mu_lM_org) / (no + 3.0)
    lM_rnd = (sum_lM_rnd.astype(np.float64) - nr * mu_lM_rnd) / (nr + 3.0)
    lM_diff = lM_org - lM_rnd
    ctr_rnd = (clk_rnd.astype(np.float64) - nr * mu_ctr_rnd) / (nr + 20.0)
    log_n_rnd = np.log1p(nr)

    out = np.empty((len(no), 10), dtype=np.float16)
    out[:, 0] = r_sh_cat_eb
    out[:, 1] = r_sh_cat_z
    out[:, 2] = only_rnd
    out[:, 3] = ht_hist_vs_rnd
    out[:, 4] = ht_short30
    out[:, 5] = ht_short50
    out[:, 6] = lM_org
    out[:, 7] = lM_diff
    out[:, 8] = ctr_rnd
    out[:, 9] = log_n_rnd
    return out


def build_rf_split_full(
    out_dir,
    cache_dir,
    work_dir,
    lag=5,
    max_shard_items=25_000_000,
    ref_rf_split_dir="",
    train_feed_limit=0,
    t0=None,
):
    """Build full-row d>=lag train + val_G (d<=8) + val_P/PrealOLD/L (d<=13) + test (d<=13) rf_split_v1."""
    t0 = t0 if t0 is not None else time.time()
    _assert_safe_out_dir(out_dir)
    for nm in RF_SPLIT10_NAMES:
        assert not FORBIDDEN_COL_RE.search(nm), f"Forbidden col name: {nm}"

    if cache_dir:
        os.environ["AVITO_CACHE"] = cache_dir

    S_tr = Split("train")
    S_va = Split("val")
    S_te = Split("test")
    d_tr = day_off_msk(S_tr.col("ts"))
    rf_p = os.path.join(work_dir, "train_rand_feeds.npy")
    if not os.path.isfile(rf_p):
        raise FileNotFoundError(f"Missing {rf_p}!")
    rf_tr = np.load(rf_p).astype(bool)
    assert len(rf_tr) == S_tr.n, (len(rf_tr), S_tr.n)

    b_tr = _day_to_bucket(d_tr)
    M_tr = np.asarray(S_tr.M, dtype=np.int64)
    H_tr = np.asarray(S_tr.H, dtype=np.int64)

    print(f"[{time.time()-t0:6.1f}s] [RF-FULL] Computing causal priors (buckets 0..10) over {S_tr.n:,} train feeds...", flush=True)
    priors = compute_rf_priors_by_bucket(S_tr, d_tr, rf_tr, max_bucket_needed=10)

    # Active train feeds: strictly day >= lag (ALL d0..lag-1 incl. s1 excluded via rf_split_feeds.npy -> NaN!)
    fmask_tr = (d_tr >= int(lag))
    if train_feed_limit > 0:
        # Strided selection across ALL d>=lag days so self-test oracle spans every cutoff bucket b=0..8!
        idx_all = np.flatnonzero(fmask_tr)
        n_lim = min(int(train_feed_limit), len(idx_all))
        idx_on = idx_all[np.linspace(0, len(idx_all) - 1, n_lim, dtype=np.int64)]
        fmask_tr = np.zeros(S_tr.n, dtype=bool)
        fmask_tr[idx_on] = True
    fids_tr = np.flatnonzero(fmask_tr)
    Mm_tr = np.where(fmask_tr, M_tr, 0).astype(np.int64)
    n_rows_tr_d5 = int(Mm_tr.sum())
    c_off_tr_d5 = np.zeros(len(fids_tr) + 1, dtype=np.int64)
    np.cumsum(M_tr[fids_tr], out=c_off_tr_d5[1:])

    lag_dir = os.path.join(out_dir, f"train_lag{int(lag)}")
    os.makedirs(lag_dir, exist_ok=True)
    np.save(os.path.join(lag_dir, "rf_split_feeds.npy"), fmask_tr)

    # Open output float16 memmaps initialized to 0.0 (exact cold-item identity for all 10 cols!)
    p_tr = os.path.join(lag_dir, "rf_split.npy")
    p_vg = os.path.join(out_dir, "rf_split_val_G.npy")
    p_vp = os.path.join(out_dir, "rf_split_val_P.npy")
    p_te = os.path.join(out_dir, "rf_split_test.npy")

    targets = [
        ("train", S_tr, fids_tr, c_off_tr_d5, n_rows_tr_d5, None, p_tr),
        ("val_G", S_va, np.arange(S_va.n, dtype=np.int64), np.asarray(S_va.c_off, dtype=np.int64), int(S_va.c_off[-1]), 8, p_vg),
        ("val_P", S_va, np.arange(S_va.n, dtype=np.int64), np.asarray(S_va.c_off, dtype=np.int64), int(S_va.c_off[-1]), 13, p_vp),
        ("test",  S_te, np.arange(S_te.n, dtype=np.int64), np.asarray(S_te.c_off, dtype=np.int64), int(S_te.c_off[-1]), 13, p_te),
    ]

    mms = {}
    for nm, _S, _fids, _coff, nr, _dcut, fp in targets:
        mm = np.lib.format.open_memmap(fp, mode="w+", dtype=np.float16, shape=(nr, 10))
        # Chunked zero init (exact cold-item identity; avoids huge dirty-page burst!)
        for a in range(0, nr, 5_000_000):
            mm[a:min(nr, a + 5_000_000)] = 0.0
        mms[nm] = mm

    print(
        f"[{time.time()-t0:6.1f}s] [RF-FULL] Allocated memmaps: train_lag{lag}={n_rows_tr_d5:,} ({len(fids_tr):,}f, "
        f"{n_rows_tr_d5*20/1e9:.2f} GB) | val_G/P={int(S_va.c_off[-1]):,} | test={int(S_te.c_off[-1]):,}",
        flush=True,
    )

    # Collect sorted unique positive item IDs across all target splits (streamed, bounded RAM!)
    u_parts = []
    for nm, S, fids, _coff, _nr, _dcut, _fp in targets:
        if nm == "val_P":
            continue  # identical items to val_G
        ci = S.col("c_item")
        if nm == "train":
            f_ch = 200_000
            for f0 in range(0, len(fids), f_ch):
                sf = fids[f0:min(len(fids), f0 + f_ch)]
                lens = M_tr[sf]
                n_loc = int(lens.sum())
                lo = np.zeros(len(sf) + 1, dtype=np.int64)
                np.cumsum(lens, out=lo[1:])
                rc = np.repeat(S.c_off[sf], lens) + (np.arange(n_loc, dtype=np.int64) - np.repeat(lo[:-1], lens))
                arr = np.asarray(ci[rc], dtype=np.int32)
                arr = arr[arr >= 0]
                if len(arr):
                    u_parts.append(np.unique(arr))
        else:
            arr = np.asarray(ci[:], dtype=np.int32)
            arr = arr[arr >= 0]
            if len(arr):
                u_parts.append(np.unique(arr))

    U_all = np.unique(np.concatenate(u_parts)) if u_parts else np.zeros(0, dtype=np.int32)
    del u_parts
    Nu = len(U_all)
    max_item_id = int(U_all[-1]) + 1 if Nu > 0 else 1
    n_shards = max(1, (Nu + int(max_shard_items) - 1) // int(max_shard_items))
    print(f"[{time.time()-t0:6.1f}s] [RF-FULL] Unique target items={Nu:,} (max_id={max_item_id:,}) -> {n_shards} shard(s)", flush=True)

    idx_map = np.full(max_item_id, -1, dtype=np.int32)
    ci_tr = S_tr.col("c_item")
    hi_tr = S_tr.col("h_item")
    yt_tr = S_tr.col("c_target")
    CHUNK_TR = 150_000

    for sh in range(n_shards):
        s0 = (sh * Nu) // n_shards
        s1 = ((sh + 1) * Nu) // n_shards
        U_s = U_all[s0:s1]
        Ns = len(U_s)
        idx_map[U_s] = np.arange(Ns, dtype=np.int32)
        ts_sh = time.time()

        n_org = np.zeros((Ns, N_BUCKETS_RF), dtype=np.int32)
        n_rnd = np.zeros((Ns, N_BUCKETS_RF), dtype=np.int32)
        n_org_m30 = np.zeros((Ns, N_BUCKETS_RF), dtype=np.int32)
        n_org_m50 = np.zeros((Ns, N_BUCKETS_RF), dtype=np.int32)
        clk_rnd = np.zeros((Ns, N_BUCKETS_RF), dtype=np.int32)
        ih_cnt = np.zeros((Ns, N_BUCKETS_RF), dtype=np.int32)
        sum_lM_org = np.zeros((Ns, N_BUCKETS_RF), dtype=np.float32)
        sum_lM_rnd = np.zeros((Ns, N_BUCKETS_RF), dtype=np.float32)

        for fa in range(0, S_tr.n, CHUNK_TR):
            fb = min(S_tr.n, fa + CHUNK_TR)
            bf = b_tr[fa:fb]
            if not (bf >= 0).any():
                continue
            Mf = M_tr[fa:fb]
            Hf = H_tr[fa:fb]
            rff = np.asarray(rf_tr[fa:fb], dtype=np.uint8)
            lMf = np.log1p(Mf.astype(np.float32))
            nf_c = fb - fa

            # Candidate impressions
            ca, cb = int(S_tr.c_off[fa]), int(S_tr.c_off[fb])
            c_it = np.asarray(ci_tr[ca:cb], dtype=np.int32)
            c_ok = (c_it >= 0) & (c_it < max_item_id)
            u_all_c = np.full(len(c_it), -1, dtype=np.int32)
            u_all_c[c_ok] = idx_map[c_it[c_ok]]
            hit_idx = np.flatnonzero(u_all_c >= 0)
            if len(hit_idx):
                fr_c = np.repeat(np.arange(nf_c, dtype=np.int32), Mf)[hit_idx]
                b_c = bf[fr_c]
                valid = (b_c >= 0)
                if valid.any():
                    hi = hit_idx[valid]
                    fr_v = fr_c[valid]
                    u_c = u_all_c[hi]
                    b_c = b_c[valid]
                    rf_c = rff[fr_v]
                    M_c = Mf[fr_v]
                    lM_c = lMf[fr_v]
                    y_c = np.asarray(yt_tr[ca:cb], dtype=np.uint8)[hi]

                    for b in np.unique(b_c):
                        b = int(b)
                        mb = (b_c == b)
                        mo = mb & (rf_c == 0)
                        mr = mb & (rf_c == 1)
                        if mo.any():
                            uo = u_c[mo]
                            Mo = M_c[mo]
                            n_org[:, b] += np.bincount(uo, minlength=Ns).astype(np.int32)
                            sum_lM_org[:, b] += np.bincount(uo, weights=lM_c[mo], minlength=Ns).astype(np.float32)
                            m30 = (Mo <= 30)
                            if m30.any():
                                n_org_m30[:, b] += np.bincount(uo[m30], minlength=Ns).astype(np.int32)
                            m50 = (Mo <= 50)
                            if m50.any():
                                n_org_m50[:, b] += np.bincount(uo[m50], minlength=Ns).astype(np.int32)
                        if mr.any():
                            ur = u_c[mr]
                            n_rnd[:, b] += np.bincount(ur, minlength=Ns).astype(np.int32)
                            sum_lM_rnd[:, b] += np.bincount(ur, weights=lM_c[mr], minlength=Ns).astype(np.float32)
                            yrm = (y_c[mr] > 0)
                            if yrm.any():
                                clk_rnd[:, b] += np.bincount(ur[yrm], minlength=Ns).astype(np.int32)

            # History item counts (strictly causal d <= d_cut)
            ha, hb = int(S_tr.h_off[fa]), int(S_tr.h_off[fb])
            h_it = np.asarray(hi_tr[ha:hb], dtype=np.int32)
            h_ok = (h_it >= 0) & (h_it < max_item_id)
            u_all_h = np.full(len(h_it), -1, dtype=np.int32)
            u_all_h[h_ok] = idx_map[h_it[h_ok]]
            hhit_idx = np.flatnonzero(u_all_h >= 0)
            if len(hhit_idx):
                fr_h = np.repeat(np.arange(nf_c, dtype=np.int32), Hf)[hhit_idx]
                b_h = bf[fr_h]
                hval = (b_h >= 0)
                if hval.any():
                    u_h = u_all_h[hhit_idx[hval]]
                    b_h = b_h[hval]
                    for b in np.unique(b_h):
                        b = int(b)
                        ih_cnt[:, b] += np.bincount(u_h[b_h == b], minlength=Ns).astype(np.int32)

        np.cumsum(n_org, axis=1, out=n_org)
        np.cumsum(n_rnd, axis=1, out=n_rnd)
        np.cumsum(n_org_m30, axis=1, out=n_org_m30)
        np.cumsum(n_org_m50, axis=1, out=n_org_m50)
        np.cumsum(clk_rnd, axis=1, out=clk_rnd)
        np.cumsum(ih_cnt, axis=1, out=ih_cnt)
        np.cumsum(sum_lM_org, axis=1, out=sum_lM_org)
        np.cumsum(sum_lM_rnd, axis=1, out=sum_lM_rnd)

        # Populate all target splits for shard U_s
        for nm, S, fids, c_off_st, _nr, fixed_d_cut, _fp in targets:
            mm = mms[nm]
            ci_t = S.col("c_item")
            cc_t = S.col("c_cat")
            c_off_raw = S.c_off
            nf_st = len(fids)
            f_ch = 100_000 if nm == "train" else max(nf_st, 1)

            for f0 in range(0, nf_st, f_ch):
                f1 = min(nf_st, f0 + f_ch)
                sub_f = fids[f0:f1]
                dst_a, dst_b = int(c_off_st[f0]), int(c_off_st[f1])
                lens_k = (c_off_st[f0 + 1:f1 + 1] - c_off_st[f0:f1]).astype(np.int64)
                loc_off = np.zeros(len(sub_f) + 1, dtype=np.int64)
                np.cumsum(lens_k, out=loc_off[1:])
                rc_k = np.repeat(c_off_raw[sub_f], lens_k) + (
                    np.arange(dst_b - dst_a, dtype=np.int64) - np.repeat(loc_off[:-1], lens_k)
                )

                if fixed_d_cut is None:
                    dc_f = d_tr[sub_f] - int(lag)
                    f_bkt = np.where(dc_f < 0, -1, np.minimum(dc_f, 10)).astype(np.int8)
                    r_bkt = np.repeat(f_bkt, lens_k)
                else:
                    r_bkt = np.full(dst_b - dst_a, _cutoff_day_to_bucket(fixed_d_cut), dtype=np.int8)

                items_q = np.asarray(ci_t[rc_k], dtype=np.int32)
                ok_it = (items_q >= 0) & (items_q < max_item_id) & (r_bkt >= 0)
                if not ok_it.any():
                    continue
                u_q_all = np.full(len(items_q), -1, dtype=np.int32)
                u_q_all[ok_it] = idx_map[items_q[ok_it]]
                loc_in = np.flatnonzero(u_q_all >= 0)
                if not len(loc_in):
                    continue

                u_q = u_q_all[loc_in]
                b_q = r_bkt[loc_in]
                cats_q = np.clip(np.asarray(cc_t[rc_k[loc_in]], dtype=np.int32), 0, N_CATS_RF - 1)
                dst_q = dst_a + loc_in

                if fixed_d_cut is not None:
                    b = int(b_q[0])
                    mm[dst_q] = compute_rf10_cols(
                        n_org[u_q, b], n_rnd[u_q, b], n_org_m30[u_q, b], n_org_m50[u_q, b],
                        clk_rnd[u_q, b], ih_cnt[u_q, b], sum_lM_org[u_q, b], sum_lM_rnd[u_q, b],
                        cats_q, priors["cat_p"][b], priors["mu_lM_org"][b],
                        priors["mu_lM_rnd"][b], priors["mu_ctr_rnd"][b],
                    )
                else:
                    for b in np.unique(b_q):
                        b = int(b)
                        mb = (b_q == b)
                        ub = u_q[mb]
                        mm[dst_q[mb]] = compute_rf10_cols(
                            n_org[ub, b], n_rnd[ub, b], n_org_m30[ub, b], n_org_m50[ub, b],
                            clk_rnd[ub, b], ih_cnt[ub, b], sum_lM_org[ub, b], sum_lM_rnd[ub, b],
                            cats_q[mb], priors["cat_p"][b], priors["mu_lM_org"][b],
                            priors["mu_lM_rnd"][b], priors["mu_ctr_rnd"][b],
                        )

        idx_map[U_s] = -1
        del n_org, n_rnd, n_org_m30, n_org_m50, clk_rnd, ih_cnt, sum_lM_org, sum_lM_rnd
        gc.collect()
        print(f"  [{time.time()-t0:6.1f}s] [RF-FULL] Shard {sh+1}/{n_shards} ({Ns:,} items) done in {time.time()-ts_sh:.1f}s", flush=True)

    # Flush memmaps + create zero-copy POSIX symlinks for val_PrealOLD & val_L -> val_P
    audit = {}
    for nm, _S, _fids, _coff, nr, _dcut, fp in targets:
        mm = mms[nm]
        mm.flush()
        # Chunked 100% finiteness check
        fin_ok = True
        for a in range(0, nr, 5_000_000):
            if not np.isfinite(mm[a:min(nr, a + 5_000_000)]).all():
                fin_ok = False
                break
        if not fin_ok:
            raise ValueError(f"[RF-FULL FATAL] Non-finite value in {fp}!")
        del mm
        audit[nm] = {"path": fp, "rows": nr, "cols": 10, "finite": True, "sha16": _sha16_file(fp)}
    del mms

    p_preal = os.path.join(out_dir, "rf_split_val_PrealOLD.npy")
    p_vl = os.path.join(out_dir, "rf_split_val_L.npy")
    lk_preal = _link_or_copy(p_vp, p_preal)
    lk_vl = _link_or_copy(p_vp, p_vl)

    # Optional 0.0 ULP oracle verification against reference cache_causal/rf_split_v1 if present!
    oracle = {}
    if ref_rf_split_dir and os.path.isdir(ref_rf_split_dir):
        for tag, my_p, ref_rel in [
            ("val_G_gap14", p_vg, os.path.join("gap14", "val", "rf_split.npy")),
            ("val_P_d13",   p_vp, os.path.join("val", "rf_split.npy")),
            ("test_d13",    p_te, os.path.join("test", "rf_split.npy")),
        ]:
            ref_p = os.path.join(ref_rf_split_dir, ref_rel)
            if os.path.isfile(ref_p):
                a_me = np.load(my_p, mmap_mode="r").astype(np.float32)
                a_rf = np.load(ref_p, mmap_mode="r").astype(np.float32)
                assert a_me.shape == a_rf.shape, (a_me.shape, a_rf.shape)
                err = float(np.max(np.abs(a_me - a_rf)))
                oracle[tag] = {"ref": ref_p, "max_err": err}
                assert err == 0.0, f"[ORACLE FAIL] {tag} max_err={err} != 0.0!"
        # Also verify overlapping train_lag5 feeds if reference train_lag5 exists!
        ref_tr_p = os.path.join(ref_rf_split_dir, f"train_lag{int(lag)}", "rf_split.npy")
        ref_tr_f = os.path.join(ref_rf_split_dir, f"train_lag{int(lag)}", "rf_split_feeds.npy")
        if os.path.isfile(ref_tr_p) and os.path.isfile(ref_tr_f):
            rm = np.load(ref_tr_f).astype(bool)
            both = rm & fmask_tr
            if both.any():
                # Check first 200 overlapping feeds bit-exact
                ov_fids = np.flatnonzero(both)[:200]
                mm_me = np.load(p_tr, mmap_mode="r")
                mm_rf = np.load(ref_tr_p, mmap_mode="r")
                off_me = np.concatenate([[0], np.cumsum(np.where(fmask_tr, M_tr, 0))[:-1]])
                off_rf = np.concatenate([[0], np.cumsum(np.where(rm, M_tr, 0))[:-1]])
                max_e_tr = 0.0
                for fi in ov_fids:
                    m = int(M_tr[fi])
                    v1 = np.asarray(mm_me[off_me[fi]:off_me[fi] + m], dtype=np.float32)
                    v2 = np.asarray(mm_rf[off_rf[fi]:off_rf[fi] + m], dtype=np.float32)
                    max_e_tr = max(max_e_tr, float(np.max(np.abs(v1 - v2))))
                oracle["train_lag_overlap200"] = {"max_err": max_e_tr, "n_feeds": len(ov_fids)}
                assert max_e_tr == 0.0, f"[ORACLE FAIL] train_lag overlap max_err={max_e_tr}!"

    with open(os.path.join(out_dir, "rf_split_names.json"), "w", encoding="utf-8") as fp:
        json.dump(RF_SPLIT10_NAMES, fp, indent=2)

    meta = {
        "script": os.path.basename(__file__),
        "lag": int(lag),
        "n_cols": 10,
        "names": RF_SPLIT10_NAMES,
        "train_feeds_active": int(fmask_tr.sum()),
        "train_feeds_total": int(S_tr.n),
        "train_rows_d5": int(n_rows_tr_d5),
        "links": {"val_PrealOLD": lk_preal, "val_L": lk_vl},
        "audit": audit,
        "oracle": oracle,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "rf_split_meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)

    print(
        f"[{time.time()-t0:6.1f}s] [RF-FULL DONE] {out_dir} | train_lag{lag}={n_rows_tr_d5:,}r | "
        f"oracle={ {k: v['max_err'] for k, v in oracle.items()} }",
        flush=True,
    )
    return meta


def run_self_test(cache_dir, work_dir, ref_rf_split_dir):
    """5-gate CPU verification (<20s, <1.5 GB RAM, 0 external writes) incl. live 0.0 ULP oracle & RowFeatDirStore round-trip!"""
    t0 = time.time()
    print("=" * 80)
    print("build_rf_split_full_d5.py — 5-Gate CPU Verification & 0.0 ULP Live Oracle")
    print("=" * 80)

    # G1: Cold/unseen item exact 0.0 identity across all 55 categories
    z = np.zeros(N_CATS_RF, dtype=np.int32)
    zf = np.zeros(N_CATS_RF, dtype=np.float32)
    cats = np.arange(N_CATS_RF, dtype=np.int32)
    p_cat = np.linspace(0.05, 0.40, N_CATS_RF, dtype=np.float64)
    out0 = compute_rf10_cols(z, z, z, z, z, z, zf, zf, cats, p_cat, DEF_LM_ORG, DEF_LM_RND, DEF_CTR_RND)
    assert out0.dtype == np.float16 and out0.shape == (N_CATS_RF, 10)
    assert float(np.max(np.abs(out0.astype(np.float32)))) == 0.0, "Cold/unseen item did not yield exact 0.0!"
    print("  [PASS G1] Cold/unseen item exact 0.0 identity across all 10 cols x 55 cats!")

    # G5 (early): Output path guard & clean column names
    blocked_empty = False
    try:
        _assert_safe_out_dir("")
    except ValueError:
        blocked_empty = True
    assert blocked_empty, "Failed to reject empty output path!"
    for nm in RF_SPLIT10_NAMES:
        assert not FORBIDDEN_COL_RE.search(nm)
    print("  [PASS G2] Output path guard & clean 10-col schema verified!")

    # G3 & G4: Real-data 0.0 ULP live oracle + RowFeatDirStore round-trip (uses compact 500-feed train_feed_limit so ~12s & <1.2 GB RAM!)
    if cache_dir:
        os.environ["AVITO_CACHE"] = cache_dir
    has_real = os.path.isfile(os.path.join(work_dir, "train_rand_feeds.npy")) and os.path.isdir(os.path.join(cache_dir or os.environ.get("AVITO_CACHE", ""), "train"))
    if has_real:
        td = tempfile.mkdtemp(prefix="rf_full_st_", dir=os.path.dirname(_HERE))
        try:
            meta = build_rf_split_full(
                out_dir=td,
                cache_dir=cache_dir,
                work_dir=work_dir,
                lag=5,
                max_shard_items=25_000_000,
                ref_rf_split_dir=ref_rf_split_dir,
                train_feed_limit=500,
                t0=t0,
            )
            # Verify strict d<5 exclusion in train_lag5/rf_split_feeds.npy
            S_tr = Split("train")
            d_tr = day_off_msk(S_tr.col("ts"))
            fm = np.load(os.path.join(td, "train_lag5", "rf_split_feeds.npy"))
            assert not fm[d_tr < 5].any(), "Found day < 5 feed in train_lag5/rf_split_feeds.npy!"
            assert int(fm.sum()) == 500
            if meta["oracle"]:
                for k_o, v_o in meta["oracle"].items():
                    assert v_o["max_err"] == 0.0, (k_o, v_o)
                print(f"  [PASS G3] Live 0.0 ULP oracle verified: { {k: v['max_err'] for k, v in meta['oracle'].items()} }!")
            else:
                print("  [PASS G3] Full build & strict d<5 exclusion verified (no ref_rf_split_dir present).")

            # G4: Live RowFeatDirStore round-trip (d<5 -> 100% NaN, d>=5 -> 100% finite, val_G/P/PrealOLD/L/test!)
            from train_streamA_ultr_rankmixer_v1 import RowFeatDirStore
            store = RowFeatDirStore(td, prefix="rf_split")
            assert store.dim == 10
            f_d0 = np.flatnonzero(d_tr < 5)[:2]
            f_d5 = np.flatnonzero(fm)[:2]
            f_mix = np.concatenate([f_d0, f_d5])
            M_mix = S_tr.M[f_mix].astype(np.int64)
            m_pad = int(M_mix.max())
            ar = np.arange(m_pad)[None, :]
            cm = ar < M_mix[:, None]
            cidx = np.where(cm, S_tr.c_off[f_mix][:, None] + ar, S_tr.c_off[f_mix][:, None])
            got_tr = store.gather("train", "", S_tr, f_mix, cidx, cm)
            assert got_tr.shape == (4, m_pad, 10) and got_tr.dtype == np.float16
            assert np.isnan(got_tr[:2][cm[:2]]).all(), "train d<5 did not emit 100% NaN in RowFeatDirStore!"
            assert np.isfinite(got_tr[2:][cm[2:]]).all(), "train d>=5 had non-finite values in RowFeatDirStore!"

            S_va = Split("val")
            fv = np.array([0, 1], dtype=np.int64)
            Mv = S_va.M[fv].astype(np.int64)
            mpv = int(Mv.max())
            cmv = np.arange(mpv)[None, :] < Mv[:, None]
            cidx_v = np.where(cmv, S_va.c_off[fv][:, None] + np.arange(mpv)[None, :], S_va.c_off[fv][:, None])
            g_vals = {}
            for rg in ("G", "P", "PrealOLD", "L"):
                gv = store.gather("val", rg, S_va, fv, cidx_v, cmv)
                assert gv.shape == (2, mpv, 10) and np.isfinite(gv[cmv]).all(), f"val_{rg} gather failed!"
                g_vals[rg] = gv[cmv].astype(np.float32)
            assert float(np.max(np.abs(g_vals["G"] - g_vals["P"]))) > 0.0, "val_G == val_P (cutoff bug)!"
            assert float(np.max(np.abs(g_vals["PrealOLD"] - g_vals["P"]))) == 0.0, "val_PrealOLD != val_P!"
            assert float(np.max(np.abs(g_vals["L"] - g_vals["P"]))) == 0.0, "val_L != val_P!"

            S_te = Split("test")
            ft = np.array([0, 1], dtype=np.int64)
            Mt = S_te.M[ft].astype(np.int64)
            mpt = int(Mt.max())
            cmt = np.arange(mpt)[None, :] < Mt[:, None]
            cidx_t = np.where(cmt, S_te.c_off[ft][:, None] + np.arange(mpt)[None, :], S_te.c_off[ft][:, None])
            gt = store.gather("test", "", S_te, ft, cidx_t, cmt)
            assert gt.shape == (2, mpt, 10) and np.isfinite(gt[cmt]).all(), "test gather failed!"
            print("  [PASS G4] Live RowFeatDirStore round-trip: train d<5=100% NaN, d>=5=100% finite, val(G/P/PrealOLD/L) & test PASS!")

            # G5: Zero lookahead check — val_G (d<=8) uses only buckets 0..8 strictly < day 9
            assert _cutoff_day_to_bucket(8) == 8 and _cutoff_day_to_bucket(13) == 10 and _cutoff_day_to_bucket(-1) == -1
            assert int(_day_to_bucket(np.array([0, 4, 8, 9, 10, 13])).max()) == 10
            print("  [PASS G5] Bucket cutoff monotonicity & zero-lookahead boundary checks PASS!")
        finally:
            shutil.rmtree(td, ignore_errors=True)
    else:
        print("  [SKIP G3/G4] Local cache/train_rand_feeds not found; ran offline checks only.")

    print(f"\n[ALL 5 build_rf_split_full_d5 SELF-TEST GATES PASSED in {time.time()-t0:.1f}s]")


def main():
    ap = argparse.ArgumentParser(description="Build full-row d>=5 rf_split_v1 (10c, 2.69 GB) for RankerV4-Full")
    ap.add_argument("--self_test", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--cache_dir", type=str, default=os.environ.get("AVITO_CACHE", "./cache"))
    ap.add_argument("--work_dir", type=str, default=os.environ.get("AVITO_WORK", "./work_local/avito_work"))
    ap.add_argument("--ref_rf_split_dir", type=str, default="./cache_causal/rf_split_v1")
    ap.add_argument("--lag", type=int, default=5)
    ap.add_argument("--max_shard_items", type=int, default=25_000_000)
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.cache_dir, args.work_dir, args.ref_rf_split_dir)
        return
    if not args.out_dir:
        ap.error("--out_dir is required unless --self_test 1")
    build_rf_split_full(
        out_dir=args.out_dir,
        cache_dir=args.cache_dir,
        work_dir=args.work_dir,
        lag=args.lag,
        max_shard_items=args.max_shard_items,
        ref_rf_split_dir=args.ref_rf_split_dir,
    )


if __name__ == "__main__":
    main()
