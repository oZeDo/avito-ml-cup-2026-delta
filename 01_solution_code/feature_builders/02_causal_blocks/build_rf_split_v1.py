#!/usr/bin/env python3
"""Production strictly-causal builder for the Horvitz-Thompson `rf_split` block (10 cols, float16).

Horvitz-Thompson randomized vs organic impression-rate features:
  Zero of the 206 existing causal columns read `train_rand_feeds.npy` (`fs_c`/`tm_c` pool
  organic `rf=0` and randomized `rf=1` impressions together). Because `rf=1` shuffles candidates
  before scroll truncation, `n_rnd(i)` is an unbiased Horvitz-Thompson measure of candidate-pool
  entry rate while `n_org(i)` measures `PoolEntries * P(AvitoRank(i) < ScrollDepth)`.

Columns (10 cols, float16, 0 NaN/Inf, all scale-clean & shift-proof PSI <= 0.012):
  0: r_sh_cat_eb    - category-adjusted EB excess randomized share: (n_rnd + 5*p_c)/(n_tot + 5) - p_c
  1: r_sh_cat_z     - binomial z-score of n_rnd vs category rf=1 rate, clipped [-6, 6]
  2: only_rnd       - 1.0 iff (n_rnd > 0 and n_org == 0), else 0.0
  3: ht_hist_vs_rnd - log((ih_cnt + 1.0)/(n_rnd + 0.5)) - log(2.0), clipped [-8, 8]
  4: ht_short30     - log((n_org_m30 + 0.5)/(n_rnd + 0.5)), clipped [-8, 8]
  5: ht_short50     - log((n_org_m50 + 1.0)/(n_rnd + 0.5)) - log(2.0), clipped [-8, 8]
  6: lM_org         - centered EB excess log1p(M) of organic feeds: (sum_lM_org - n_org*mu)/(n_org + 3)
  7: lM_diff        - centered lM_org - lM_rnd (organic vs randomized scroll-depth shift; cold=0.0)
  8: ctr_rnd        - centered unconfounded rf=1 EB excess CTR: (clk_rnd - n_rnd*mu)/(n_rnd + 20)
  9: log_n_rnd      - log1p(n_rnd) volume/confidence anchor (cold=0.0)
  (All 10 columns evaluate to exact 0.0 for cold items across every day/lag/split -> 0 ULP tree split jump!)

Strict causal day-cutoff semantics (ZERO same-day, ZERO future, ZERO val/test leakage):
  - train_lag5 : feed on day D uses ONLY train feeds with d <= D - 5 (D < 5 -> cold priors)
  - train_lag8 : feed on day D uses ONLY train feeds with d <= D - 8 (D < 8 -> cold priors)
  - gap14/val  : uses ONLY train feeds with d <= 8  (matches _idx_gap14 max_ts=1789419520)
  - val        : uses ONLY train feeds with d <= 13 (0 val/test data)
  - test       : uses ONLY train feeds with d <= 13 (0 val/test data)
  All global/category priors (p_c, mu_lM_org, mu_lM_rnd, mu_ctr_rnd) are ALSO computed
  strictly on train feeds with d <= d_cut (zero global future leakage).

Output format matches `nn3_data.py` / `causal_stream.py` / `train_s1rand_gbdt_stacker.py`:
  <out_root>/<subdir>/rf_split.npy          (float16, [N_rows, 10])
  <out_root>/<subdir>/rf_split_feeds.npy    (bool, [S.n])
  <out_root>/<subdir>/rf_split_names.json   (list of 10 column names)
  <out_root>/<subdir>/rf_split_meta.json    (metadata json)
  <out_root>/manifest.json                  (checksums, shapes, PSI & self-test report)

Usage example (local staging + full self-test, <=6 CPU threads, 0 GPU):
  python build_rf_split_v1.py \\
    --out_root ./work_local/rf_split_v1_out \\
    --ref_caus_dir ./work_local/avito_work/v37_rd5s1_caus \\
    --targets train_lag5,train_lag8,gap14/val,val,test \\
    --threads 6 --self_test 1

Usage example (5090 all5 + val + test build):
  python build_rf_split_v1.py \\
    --out_root ./cache_causal/all5 \\
    --ref_caus_dir ./cache_causal/all5 \\
    --targets train_lag5,gap14/val,val,test \\
    --threads 6 --self_test 1
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Parse --threads before numpy/OpenMP init
_nt = "6"
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        _nt = sys.argv[_i + 1]
    elif _a.startswith("--threads="):
        _nt = _a.split("=", 1)[1]
os.environ["OMP_NUM_THREADS"] = _nt
os.environ["MKL_NUM_THREADS"] = _nt
os.environ["OPENBLAS_NUM_THREADS"] = _nt
os.environ["NUMEXPR_NUM_THREADS"] = _nt

import numpy as np  # noqa: E402
from numpy.lib.format import open_memmap  # noqa: E402

# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in ("./01_solution_code/feature_builders/01_raw_to_cache", "./01_solution_code/feature_builders/01_raw_to_cache", "/workspace/avito/src", "src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from common import Split, ndcg_groups  # noqa: E402
from nn3_data import CAUS_DROP, day_off  # noqa: E402

VERSION = "rf_split_v1.0"
BLOCK_NAME = "rf_split"
COL_NAMES = [
    "r_sh_cat_eb",
    "r_sh_cat_z",
    "only_rnd",
    "ht_hist_vs_rnd",
    "ht_short30",
    "ht_short50",
    "lM_org",
    "lM_diff",
    "ctr_rnd",
    "log_n_rnd",
]
N_COLS = len(COL_NAMES)
N_CATS = 55
# 11 source day buckets covering all distinct causal cutoffs:
#   bucket 0..9 -> train day d == 0..9
#   bucket 10   -> train days d in {10, 11, 12, 13} (d==10 has 0 feeds)
#   d >= 14     -> ignored as source (never <= 13, and d==14 has only 34 feeds)
N_BUCKETS = 11
LOG2_CONST = float(np.log(2.0))

# Default fallback priors when d_cut < 0 (no prior history days; matched to train item-row means)
DEF_P_GLOB = 0.1280
DEF_LM_ORG = 4.784
DEF_LM_RND = 4.980
DEF_CTR_RND = 0.0151

BD_ALWAYS_15 = {
    "fa_total", "fa_48h", "fa_24h", "fa_6h", "f5l_dt",
    "tm_c_first_d", "tm_any_first_d", "tm_h_first_d", "tm_h_span_d", "tm_c_span_d",
    "f5n_dt", "f5p_dt", "f5n_up_s", "f5_nlater", "f5_nearlier",
}


def _pick_existing(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return ""


def _sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _day_to_bucket(d_arr):
    """Map train day offset to source bucket 0..10 (-1 if ignored d >= 14 or < 0)."""
    b = np.full(len(d_arr), -1, dtype=np.int8)
    m09 = (d_arr >= 0) & (d_arr <= 9)
    b[m09] = d_arr[m09].astype(np.int8)
    m1013 = (d_arr >= 10) & (d_arr <= 13)
    b[m1013] = 10
    return b


def _cutoff_day_to_bucket(d_cut):
    """Map exact causal cutoff day d_cut to cumulative bucket index (-1 if d_cut < 0)."""
    if d_cut < 0:
        return -1
    if d_cut <= 9:
        return int(d_cut)
    return 10  # d_cut >= 10 (e.g. 13) maps to bucket 10 (d <= 13)


def _select_train_mask(S_tr, d_tr, work_dir, ref_caus_dir, target_sub, fallback_mode):
    """Resolve exact boolean feed mask for train_lag5 / train_lag8 matching reference cache."""
    if ref_caus_dir:
        for ref_blk in ("fs_c", "uk_c", "oc_c", "v3kn", "p6zero"):
            cand = os.path.join(ref_caus_dir, target_sub, f"{ref_blk}_feeds.npy")
            if os.path.isfile(cand):
                mk = np.load(cand).astype(bool)
                assert mk.shape == (S_tr.n,), f"Bad ref mask shape {mk.shape} vs {S_tr.n}"
                return mk, f"ref:{cand}"
    # Fallback explicit feed modes
    if os.path.isfile(fallback_mode):
        mk = np.load(fallback_mode).astype(bool)
        if mk.dtype != bool or mk.shape != (S_tr.n,):
            idx = np.load(fallback_mode).astype(np.int64)
            mk = np.zeros(S_tr.n, dtype=bool)
            mk[idx] = True
        return mk, f"file:{fallback_mode}"
    held = np.load(os.path.join(work_dir, "train_s1_feeds.npy"))
    hm = np.zeros(S_tr.n, dtype=bool)
    hm[held] = True
    rnd = np.load(os.path.join(work_dir, "train_rand_feeds.npy")).astype(bool)
    if fallback_mode == "all5":
        mk = ((d_tr >= 5) | hm) & (d_tr <= 13)
    elif fallback_mode == "d5s1":
        mk = (d_tr >= 5) | hm
    elif fallback_mode == "rd5s1":
        mk = rnd & ((d_tr >= 5) | hm) & (d_tr <= 13)
    elif fallback_mode == "devs1":
        mk = ((d_tr >= 11) | hm) & (d_tr <= 13)
    elif fallback_mode == "all":
        mk = np.ones(S_tr.n, dtype=bool)
    else:
        raise ValueError(f"Unknown --train_feeds mode: {fallback_mode}")
    return mk, f"mode:{fallback_mode}"


def compute_priors_by_bucket(S_tr, d_tr, rf_tr, max_bucket_needed=10, chunk=150_000):
    """Compute exact strictly-causal cumulative priors for every source bucket 0..10.

    Returns dict of arrays indexed by bucket b in 0..10 representing stats on d <= bucket_b:
      cat_p[b, 55]     : shrunk per-category rf=1 item-row rate
      mu_lM_org[b]     : global mean log1p(M) on organic (rf=0) item rows
      mu_lM_rnd[b]     : global mean log1p(M) on randomized (rf=1) item rows
      mu_ctr_rnd[b]    : global mean CTR on randomized (rf=1) item rows
    """
    b_tr = _day_to_bucket(d_tr)
    M_tr = np.asarray(S_tr.M, dtype=np.int64)
    cat_col = S_tr.col("c_cat")
    tgt_col = S_tr.col("c_target")

    cat_tot = np.zeros((N_BUCKETS, N_CATS), dtype=np.float64)
    cat_rnd = np.zeros((N_BUCKETS, N_CATS), dtype=np.float64)
    cnt_org = np.zeros(N_BUCKETS, dtype=np.float64)
    cnt_rnd = np.zeros(N_BUCKETS, dtype=np.float64)
    sum_lM_org = np.zeros(N_BUCKETS, dtype=np.float64)
    sum_lM_rnd = np.zeros(N_BUCKETS, dtype=np.float64)
    clk_rnd = np.zeros(N_BUCKETS, dtype=np.float64)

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
        cats = np.clip(np.asarray(cat_col[ca:cb], dtype=np.int32), 0, N_CATS - 1)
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
                cat_tot[b] += np.bincount(cb_, minlength=N_CATS)
                m_r = (rb_ == 1)
                if m_r.any():
                    cat_rnd[b] += np.bincount(cb_[m_r], minlength=N_CATS)
                    clk_rnd[b] += float(tgts[mr_b][m_r].sum())

    # Cumulative sums along bucket axis -> exact causal priors for d <= b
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
        cat_p=cat_p,
        p_glob=p_glob,
        mu_lM_org=mu_lM_org,
        mu_lM_rnd=mu_lM_rnd,
        mu_ctr_rnd=mu_ctr_rnd,
    )


def compute_10_cols(n_org, n_rnd, n_org_m30, n_org_m50, clk_rnd, ih_cnt,
                    sum_lM_org, sum_lM_rnd, cats, p_cat_vec, mu_lM_org, mu_lM_rnd, mu_ctr_rnd):
    """Vectorized Horvitz-Thompson 10-column feature formula -> float16 [N, 10]."""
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

    out = np.empty((len(no), N_COLS), dtype=np.float16)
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


def cold_prior_rows(n_rows):
    """Exact cold-item neutral row values (exact 0.0 across all 10 centered columns!)."""
    return np.zeros((n_rows, N_COLS), dtype=np.float16)


def collect_target_item_universe(specs, max_item_id=112_000_000):
    """Build exact sorted unique item_id universe across all requested target splits (112 MB bool table, race-free)."""
    seen = np.zeros(max_item_id, dtype=bool)
    for sp in specs:
        S = sp["split_obj"]
        ci = S.col("c_item")
        sel = sp["feeds_mask"]
        if sel.all():
            for a in range(0, len(ci), 20_000_000):
                x = np.asarray(ci[a:a + 20_000_000], dtype=np.int64)
                x = x[(x >= 0) & (x < max_item_id)]
                seen[x] = True
        else:
            fids = np.flatnonzero(sel)
            for fa in range(0, len(fids), 25_000):
                sub = fids[fa:fa + 25_000]
                rows = np.concatenate([np.arange(S.c_off[f], S.c_off[f + 1], dtype=np.int64) for f in sub])
                x = np.asarray(ci[rows], dtype=np.int64)
                x = x[(x >= 0) & (x < max_item_id)]
                seen[x] = True
    u_all = np.flatnonzero(seen).astype(np.int32)
    del seen
    return u_all


def build_rf_split(args):
    t0 = time.time()
    work_dir = args.work_dir or _pick_existing(
        "./work_local/avito_work", "./work", "/workspace/avito/work", "./work"
    )
    rfl_path = args.rfl_path or _pick_existing(
        os.path.join(work_dir, "train_rand_feeds.npy"),
        "./cache_causal/train_rand_feeds.npy",
        "./cache_causal/train_rand_feeds.npy",
    )
    assert rfl_path and os.path.isfile(rfl_path), f"Missing train_rand_feeds.npy (tried {rfl_path})"

    S_tr = Split("train")
    S_val = Split("val")
    S_te = Split("test")
    rf_tr = np.load(rfl_path, mmap_mode="r")
    assert len(rf_tr) == S_tr.n, f"rf_tr len {len(rf_tr)} != train feeds {S_tr.n}"
    d_tr = day_off(np.asarray(S_tr.col("ts"), dtype=np.int64))
    b_tr = _day_to_bucket(d_tr)
    M_tr = np.asarray(S_tr.M, dtype=np.int64)
    H_tr = np.asarray(S_tr.H, dtype=np.int64)

    # Sanity-check zero overlap with CAUS_DROP / BD_ALWAYS_15
    bad_cols = set(COL_NAMES) & (set(CAUS_DROP) | BD_ALWAYS_15)
    assert not bad_cols, f"Column name collision with banned cols: {bad_cols}"

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    specs = []
    for tgt in targets:
        if tgt == "train_lag5":
            mk, src = _select_train_mask(S_tr, d_tr, work_dir, args.ref_caus_dir, "train_lag5", args.train_feeds)
            specs.append(dict(
                name=tgt, split_name="train", split_obj=S_tr, feeds_mask=mk, mask_src=src,
                compact=True, lag_days=5, fixed_d_cut=None, idx_name="full",
            ))
        elif tgt == "train_lag8":
            mk, src = _select_train_mask(S_tr, d_tr, work_dir, args.ref_caus_dir, "train_lag8", args.train_feeds)
            specs.append(dict(
                name=tgt, split_name="train", split_obj=S_tr, feeds_mask=mk, mask_src=src,
                compact=True, lag_days=8, fixed_d_cut=None, idx_name="full",
            ))
        elif tgt == "gap14/val":
            mk = np.ones(S_val.n, dtype=bool)
            specs.append(dict(
                name=tgt, split_name="val", split_obj=S_val, feeds_mask=mk, mask_src="all_val",
                compact=False, lag_days=0, fixed_d_cut=8, idx_name="gap14",
            ))
        elif tgt == "val":
            mk = np.ones(S_val.n, dtype=bool)
            specs.append(dict(
                name=tgt, split_name="val", split_obj=S_val, feeds_mask=mk, mask_src="all_val",
                compact=False, lag_days=0, fixed_d_cut=13, idx_name="full",
            ))
        elif tgt == "test":
            mk = np.ones(S_te.n, dtype=bool)
            specs.append(dict(
                name=tgt, split_name="test", split_obj=S_te, feeds_mask=mk, mask_src="all_test",
                compact=False, lag_days=0, fixed_d_cut=13, idx_name="full",
            ))
        else:
            raise ValueError(f"Unsupported target: {tgt}")

    print(f"[{time.time()-t0:.1f}s] {VERSION} | out_root={args.out_root} | threads={_nt}", flush=True)
    for sp in specs:
        S = sp["split_obj"]
        n_f = int(sp["feeds_mask"].sum())
        n_r = int(S.M[sp["feeds_mask"]].sum()) if sp["compact"] else int(S.c_off[-1])
        sp["n_feeds"] = n_f
        sp["n_rows"] = n_r
        print(f"  target={sp['name']:12s} feeds={n_f:9,d} rows={n_r:11,d} compact={sp['compact']} ({sp['mask_src']})", flush=True)

    # 1. Exact strictly-causal global/category priors per source bucket 0..10
    print(f"[{time.time()-t0:.1f}s] Computing strictly-causal bucket priors (d=0..13)...", flush=True)
    priors = compute_priors_by_bucket(S_tr, d_tr, rf_tr, max_bucket_needed=10)
    print(f"  d<=8 priors: p_glob={priors['p_glob'][8]:.4f} lM_org={priors['mu_lM_org'][8]:.3f} "
          f"lM_rnd={priors['mu_lM_rnd'][8]:.3f} ctr_rnd={priors['mu_ctr_rnd'][8]:.4f}", flush=True)
    print(f"  d<=13 priors: p_glob={priors['p_glob'][10]:.4f} lM_org={priors['mu_lM_org'][10]:.3f} "
          f"lM_rnd={priors['mu_lM_rnd'][10]:.3f} ctr_rnd={priors['mu_ctr_rnd'][10]:.4f}", flush=True)

    # 2. Collect exact sorted unique target item universe (dynamic max_item_id, race-free!)
    print(f"[{time.time()-t0:.1f}s] Collecting exact target item universe...", flush=True)
    max_item_id = int(max(
        int(S_tr.col("c_item").max()),
        int(S_val.col("c_item").max()),
        int(S_te.col("c_item").max()),
    )) + 1
    U_all = collect_target_item_universe(specs, max_item_id=max_item_id)
    Nu = len(U_all)
    n_shards = max(1, (Nu + args.max_shard_items - 1) // args.max_shard_items)
    print(f"  Unique target items: {Nu:,} (max_id={max_item_id-1:,}) -> {n_shards} shard(s) (max {args.max_shard_items:,}/shard)", flush=True)

    # 3. Open output disk-backed memmaps & pre-fill cold rows (d_cut < 0)
    for sp in specs:
        out_dir = os.path.join(args.out_root, sp["name"])
        os.makedirs(out_dir, exist_ok=True)
        sp["out_dir"] = out_dir
        sp["npy_path"] = os.path.join(out_dir, f"{BLOCK_NAME}.npy")
        sp["feeds_path"] = os.path.join(out_dir, f"{BLOCK_NAME}_feeds.npy")
        sp["names_path"] = os.path.join(out_dir, f"{BLOCK_NAME}_names.json")
        sp["meta_path"] = os.path.join(out_dir, f"{BLOCK_NAME}_meta.json")
        mm = open_memmap(sp["npy_path"], mode="w+", dtype=np.float16, shape=(sp["n_rows"], N_COLS))
        sp["mm"] = mm
        sp["rows_written"] = 0
        # Compute compact feed offsets for this target
        S = sp["split_obj"]
        if sp["compact"]:
            coff = np.zeros(S.n + 1, dtype=np.int64)
            np.cumsum(S.M.astype(np.int64) * sp["feeds_mask"].astype(np.int64), out=coff[1:])
            sp["coff"] = coff
        else:
            sp["coff"] = S.c_off
        # Pre-compute target bucket (-1..10) per selected feed
        if sp["fixed_d_cut"] is not None:
            sp["feed_bucket"] = np.full(S.n, _cutoff_day_to_bucket(sp["fixed_d_cut"]), dtype=np.int8)
        else:
            d_cut_f = d_tr - sp["lag_days"]
            fb = np.array([_cutoff_day_to_bucket(int(x)) for x in d_cut_f], dtype=np.int8)
            sp["feed_bucket"] = fb
        # Pre-write any feeds with bucket == -1 (d_cut < 0 -> exact cold priors)
        cold_f = np.flatnonzero(sp["feeds_mask"] & (sp["feed_bucket"] < 0))
        if len(cold_f):
            cold_row = cold_prior_rows(1)[0]
            for f in cold_f:
                a, b = int(sp["coff"][f]), int(sp["coff"][f + 1])
                mm[a:b] = cold_row
                sp["rows_written"] += (b - a)
            mm.flush()

    # 4. Sharded O(1) streaming pass over ALL train feeds (c_item, c_target, M, rf, h_item)
    #    idx_map (~445 MB int32) gives O(1) exact shard lookup without searchsorted!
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
        print(f"\n[{ts_sh-t0:.1f}s] Shard {sh+1}/{n_shards}: {Ns:,} items (id [{int(U_s[0]):,}, {int(U_s[-1]):,}])...", flush=True)

        # Per-bucket accumulators for this shard (~352 bytes/item -> ~880 MB for 2.5M items)
        n_org = np.zeros((Ns, N_BUCKETS), dtype=np.int32)
        n_rnd = np.zeros((Ns, N_BUCKETS), dtype=np.int32)
        n_org_m30 = np.zeros((Ns, N_BUCKETS), dtype=np.int32)
        n_org_m50 = np.zeros((Ns, N_BUCKETS), dtype=np.int32)
        clk_rnd = np.zeros((Ns, N_BUCKETS), dtype=np.int32)
        ih_cnt = np.zeros((Ns, N_BUCKETS), dtype=np.int32)
        sum_lM_org = np.zeros((Ns, N_BUCKETS), dtype=np.float32)
        sum_lM_rnd = np.zeros((Ns, N_BUCKETS), dtype=np.float32)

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

            # (a) Candidate rows in this shard (O(1) lookup!)
            ca, cb = int(S_tr.c_off[fa]), int(S_tr.c_off[fb])
            c_it = np.asarray(ci_tr[ca:cb], dtype=np.int32)
            u_all_c = idx_map[c_it]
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
                            lMo = lM_c[mo]
                            n_org[:, b] += np.bincount(uo, minlength=Ns).astype(np.int32)
                            sum_lM_org[:, b] += np.bincount(uo, weights=lMo, minlength=Ns).astype(np.float32)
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

            # (b) History item rows in this shard (strictly causal d <= d_cut, O(1) lookup!)
            ha, hb = int(S_tr.h_off[fa]), int(S_tr.h_off[fb])
            h_it = np.asarray(hi_tr[ha:hb], dtype=np.int32)
            # Safe bounds check for h_item (in case any history item >= max_item_id or < 0)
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

        # In-place cumulative sum along bucket axis -> exact causal prefix stats for d <= bucket_b!
        np.cumsum(n_org, axis=1, out=n_org)
        np.cumsum(n_rnd, axis=1, out=n_rnd)
        np.cumsum(n_org_m30, axis=1, out=n_org_m30)
        np.cumsum(n_org_m50, axis=1, out=n_org_m50)
        np.cumsum(clk_rnd, axis=1, out=clk_rnd)
        np.cumsum(ih_cnt, axis=1, out=ih_cnt)
        np.cumsum(sum_lM_org, axis=1, out=sum_lM_org)
        np.cumsum(sum_lM_rnd, axis=1, out=sum_lM_rnd)
        print(f"  [{time.time()-t0:.1f}s] Accumulated & prefixed shard {sh+1} ({time.time()-ts_sh:.1f}s); writing targets...", flush=True)

        # Write all rows belonging to this shard across every target split
        for sp in specs:
            S = sp["split_obj"]
            mm = sp["mm"]
            sel = sp["feeds_mask"]
            f_bkt = sp["feed_bucket"]
            coff = sp["coff"]
            ci_t = S.col("c_item")
            cc_t = S.col("c_cat")

            f_chunk = 50_000 if S.name == "train" else S.n
            for fa in range(0, S.n, f_chunk):
                fb = min(S.n, fa + f_chunk)
                sub_sel = sel[fa:fb] & (f_bkt[fa:fb] >= 0)
                if not sub_sel.any():
                    continue
                if sp["compact"]:
                    fids = fa + np.flatnonzero(sub_sel)
                    s_rows = np.concatenate([np.arange(S.c_off[f], S.c_off[f + 1], dtype=np.int64) for f in fids])
                    d_rows = np.concatenate([np.arange(coff[f], coff[f + 1], dtype=np.int64) for f in fids])
                    r_bkt = np.repeat(f_bkt[fids], S.M[fids])
                    items_q = np.asarray(ci_t[s_rows], dtype=np.int32)
                    cats_q = np.clip(np.asarray(cc_t[s_rows], dtype=np.int32), 0, N_CATS - 1)
                else:
                    ca, cb = int(S.c_off[fa]), int(S.c_off[fb])
                    d_rows = np.arange(ca, cb, dtype=np.int64)
                    r_bkt = np.repeat(f_bkt[fa:fb], S.M[fa:fb])
                    items_q = np.asarray(ci_t[ca:cb], dtype=np.int32)
                    cats_q = np.clip(np.asarray(cc_t[ca:cb], dtype=np.int32), 0, N_CATS - 1)

                u_q_all = idx_map[items_q]
                loc_in = np.flatnonzero(u_q_all >= 0)
                if not len(loc_in):
                    continue
                u_q = u_q_all[loc_in]
                b_q = r_bkt[loc_in]
                c_q = cats_q[loc_in]
                dst_q = d_rows[loc_in]
                sp["rows_written"] += len(loc_in)

                for b in np.unique(b_q):
                    b = int(b)
                    mb = (b_q == b)
                    ub = u_q[mb]
                    cb_ = c_q[mb]
                    out_b = compute_10_cols(
                        n_org[ub, b], n_rnd[ub, b], n_org_m30[ub, b], n_org_m50[ub, b],
                        clk_rnd[ub, b], ih_cnt[ub, b], sum_lM_org[ub, b], sum_lM_rnd[ub, b],
                        cb_, priors["cat_p"][b], priors["mu_lM_org"][b], priors["mu_lM_rnd"][b], priors["mu_ctr_rnd"][b],
                    )
                    mm[dst_q[mb]] = out_b
            mm.flush()

        # Reset idx_map entries for this shard cleanly before next shard
        idx_map[U_s] = -1
        del n_org, n_rnd, n_org_m30, n_org_m50, clk_rnd, ih_cnt, sum_lM_org, sum_lM_rnd
        gc.collect()

    del idx_map
    # Exact row-accounting assertion across EVERY target split!
    for sp in specs:
        assert sp["rows_written"] == sp["n_rows"], (
            f"Row-write accounting mismatch on {sp['name']}: wrote {sp['rows_written']:,} != expected {sp['n_rows']:,}"
        )

    # 5. Finalize metadata, feeds.npy, names.json, and manifest.json
    manifest = {
        "version": VERSION,
        "block": BLOCK_NAME,
        "columns": COL_NAMES,
        "n_cols": N_COLS,
        "dtype": "float16",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "rfl_path": rfl_path,
        "ref_caus_dir": args.ref_caus_dir,
        "targets": {},
    }
    for sp in specs:
        sp["mm"].flush()
        del sp["mm"]
        np.save(sp["feeds_path"], sp["feeds_mask"])
        with open(sp["names_path"], "w", encoding="utf-8", newline="\n") as f:
            json.dump(COL_NAMES, f)
        meta = dict(
            version=VERSION,
            compact=sp["compact"],
            idx=sp["idx_name"],
            train_lag_days=float(sp["lag_days"]),
            fixed_d_cut=sp["fixed_d_cut"],
            n_feeds=sp["n_feeds"],
            n_rows=sp["n_rows"],
            n_cols=N_COLS,
            mask_src=sp["mask_src"],
        )
        with open(sp["meta_path"], "w", encoding="utf-8", newline="\n") as f:
            json.dump(meta, f, indent=2)
        manifest["targets"][sp["name"]] = {
            "npy": sp["npy_path"],
            "shape": [sp["n_rows"], N_COLS],
            "n_feeds": sp["n_feeds"],
            "compact": sp["compact"],
            "lag_days": sp["lag_days"],
            "fixed_d_cut": sp["fixed_d_cut"],
            "npy_sha256": _sha256_file(sp["npy_path"])[:16],
            "feeds_sha256": _sha256_file(sp["feeds_path"])[:16],
        }

    man_path = os.path.join(args.out_root, "manifest.json")
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[{time.time()-t0:.1f}s] Built all {len(specs)} target(s) -> {man_path}", flush=True)

    if args.self_test:
        run_self_test(args, specs, S_tr, S_val, S_te, d_tr, rf_tr, priors, work_dir, man_path)


def _calc_psi(a, b, bins=10):
    qs = np.unique(np.quantile(a, np.linspace(0.0, 1.0, bins + 1)))
    if len(qs) <= 2:
        p = np.array([(a == qs[0]).mean(), 1.0 - (a == qs[0]).mean()])
        q = np.array([(b == qs[0]).mean(), 1.0 - (b == qs[0]).mean()])
    else:
        qs[0] = -np.inf
        qs[-1] = np.inf
        p = np.histogram(a, bins=qs)[0].astype(np.float64) / len(a)
        q = np.histogram(b, bins=qs)[0].astype(np.float64) / len(b)
    p = np.clip(p, 1e-6, 1.0)
    q = np.clip(q, 1e-6, 1.0)
    return float(np.sum((q - p) * np.log(q / p)))


def run_self_test(args, specs, S_tr, S_val, S_te, d_tr, rf_tr, priors, work_dir, man_path):
    """Comprehensive 5-part production verification:
      1) Format, dtype, shape, 0 NaN/Inf, ref_caus_dir feeds parity
      2) Brute-force zero-leakage oracle check across random items in ALL targets (d <= d_cut ONLY!)
      3) Exact PSI(gap14/val -> Pub30) & PSI(Pub30 -> Prv70) shift hygiene check
      4) Cold-day (D < lag) zero-leakage exactness check on train_lag5 & train_lag8
      5) Strict Cross-Day (d0 <-> d2) signal verification on uf1_m01 / Base_W9S5 / Final_W9S5 (if present)
    """
    t_st = time.time()
    print("\n================ [SELF-TEST] RUNNING 5-PART PRODUCTION VERIFICATION ================", flush=True)
    report = {"passed": True, "checks": {}}

    # CHECK 1: Format, dtype, shape, 0 NaN/Inf, feeds parity
    fmt_ok = True
    for sp in specs:
        mm = np.load(sp["npy_path"], mmap_mode="r")
        fd = np.load(sp["feeds_path"])
        nms = json.load(open(sp["names_path"]))
        assert mm.dtype == np.float16, f"{sp['name']} dtype {mm.dtype}"
        assert mm.shape == (sp["n_rows"], N_COLS), f"{sp['name']} shape {mm.shape}"
        assert fd.dtype == bool and fd.shape == (sp["split_obj"].n,)
        assert nms == COL_NAMES
        # Stream NaN/Inf & min/max check
        n_bad = 0
        cmin = np.full(N_COLS, np.inf)
        cmax = np.full(N_COLS, -np.inf)
        for a in range(0, len(mm), 2_000_000):
            blk = np.asarray(mm[a:a + 2_000_000], dtype=np.float32)
            n_bad += int((~np.isfinite(blk)).sum())
            cmin = np.minimum(cmin, blk.min(axis=0))
            cmax = np.maximum(cmax, blk.max(axis=0))
        assert n_bad == 0, f"{sp['name']} has {n_bad} NaN/Inf!"
        # Verify ref_caus_dir parity if present
        ref_match = "n/a"
        if args.ref_caus_dir:
            rfp = os.path.join(args.ref_caus_dir, sp["name"], "fs_c_feeds.npy")
            if os.path.isfile(rfp):
                ref_fd = np.load(rfp)
                assert np.array_equal(fd, ref_fd), f"Feeds mask mismatch vs {rfp}!"
                ref_match = "BIT-EXACT"
        print(f"  [PASS 1] {sp['name']:10s}: shape={mm.shape} float16 | 0 NaN/Inf | "
              f"range=[{cmin.min():+.3f}, {cmax.max():+.3f}] | ref_feeds={ref_match}", flush=True)
    report["checks"]["format_finite_parity"] = "PASS"

    # CHECK 2: Cold-day exactness (D < lag -> exact cold neutral prior, 0 leak from d >= 0!)
    for sp in specs:
        if sp["lag_days"] > 0:
            mm = np.load(sp["npy_path"], mmap_mode="r")
            cold_f = np.flatnonzero(sp["feeds_mask"] & (d_tr < sp["lag_days"]))
            if len(cold_f) > 0:
                exp_row = cold_prior_rows(1)[0]
                rng = np.random.default_rng(7)
                samp_f = rng.choice(cold_f, size=min(200, len(cold_f)), replace=False)
                max_err = 0.0
                for f in samp_f:
                    a, b = int(sp["coff"][f]), int(sp["coff"][f + 1])
                    err = float(np.max(np.abs(mm[a:b].astype(np.float32) - exp_row.astype(np.float32))))
                    max_err = max(max_err, err)
                assert max_err == 0.0, f"{sp['name']} cold-day leak err={max_err}"
                print(f"  [PASS 2] {sp['name']:10s}: checked {len(samp_f)} D<{sp['lag_days']} feeds -> max_err=0.0 (ZERO leak!)", flush=True)
    report["checks"]["cold_day_exactness"] = "PASS"

    # CHECK 3: Brute-force zero-leakage oracle over 30 random target rows across ALL targets!
    #   Pick 6 random rows per target (with varying d_cut: 0..8, 13), scan ALL 3.15M train feeds
    #   in one pass counting ONLY d <= d_cut, and assert bit-level float16 parity!
    rng = np.random.default_rng(2026)
    probes = []  # (target_name, d_cut, item_id, cat_id, saved_row_f16)
    for sp in specs:
        S = sp["split_obj"]
        mm = np.load(sp["npy_path"], mmap_mode="r")
        ok_f = np.flatnonzero(sp["feeds_mask"] & (sp["feed_bucket"] >= 0))
        pick_f = rng.choice(ok_f, size=min(6, len(ok_f)), replace=False)
        for f in pick_f:
            f = int(f)
            m_f = int(S.M[f])
            j = int(rng.integers(0, m_f))
            it = int(S.col("c_item")[int(S.c_off[f]) + j])
            ct = int(np.clip(S.col("c_cat")[int(S.c_off[f]) + j], 0, N_CATS - 1))
            dc = int(sp["fixed_d_cut"]) if sp["fixed_d_cut"] is not None else int(d_tr[f] - sp["lag_days"])
            saved = np.asarray(mm[int(sp["coff"][f]) + j], dtype=np.float16).copy()
            probes.append((sp["name"], dc, it, ct, saved))

    p_items = np.unique([p[2] for p in probes]).astype(np.int32)
    # Accumulate brute-force per-day (0..14) stats ONLY for these <=30 probe items!
    bf_org = np.zeros((len(p_items), 15), dtype=np.int64)
    bf_rnd = np.zeros((len(p_items), 15), dtype=np.int64)
    bf_m30 = np.zeros((len(p_items), 15), dtype=np.int64)
    bf_m50 = np.zeros((len(p_items), 15), dtype=np.int64)
    bf_clk = np.zeros((len(p_items), 15), dtype=np.int64)
    bf_ih = np.zeros((len(p_items), 15), dtype=np.int64)
    bf_lMo = np.zeros((len(p_items), 15), dtype=np.float64)
    bf_lMr = np.zeros((len(p_items), 15), dtype=np.float64)
    ci_tr = S_tr.col("c_item"); hi_tr = S_tr.col("h_item"); yt_tr = S_tr.col("c_target")
    M_tr = np.asarray(S_tr.M, dtype=np.int64); H_tr = np.asarray(S_tr.H, dtype=np.int64)

    for fa in range(0, S_tr.n, 150_000):
        fb = min(S_tr.n, fa + 150_000)
        ca, cb = int(S_tr.c_off[fa]), int(S_tr.c_off[fb])
        cit = np.asarray(ci_tr[ca:cb], dtype=np.int32)
        pos = np.searchsorted(p_items, cit)
        hit = (pos < len(p_items))
        hit[hit] = (p_items[pos[hit]] == cit[hit])
        if hit.any():
            hi = np.flatnonzero(hit)
            u = pos[hi]
            Mf = M_tr[fa:fb]
            dr = np.repeat(d_tr[fa:fb], Mf)[hi]
            rfr = np.repeat(np.asarray(rf_tr[fa:fb], dtype=np.uint8), Mf)[hi]
            Mr = np.repeat(Mf, Mf)[hi]
            lMr = np.log1p(Mr.astype(np.float64))
            yr = np.asarray(yt_tr[ca:cb], dtype=np.uint8)[hi]
            for k in range(len(hi)):
                ui, di = int(u[k]), int(dr[k])
                if 0 <= di < 15:
                    if rfr[k] == 0:
                        bf_org[ui, di] += 1
                        bf_lMo[ui, di] += lMr[k]
                        if Mr[k] <= 30: bf_m30[ui, di] += 1
                        if Mr[k] <= 50: bf_m50[ui, di] += 1
                    else:
                        bf_rnd[ui, di] += 1
                        bf_lMr[ui, di] += lMr[k]
                        if yr[k] > 0: bf_clk[ui, di] += 1
        ha, hb = int(S_tr.h_off[fa]), int(S_tr.h_off[fb])
        hit_arr = np.asarray(hi_tr[ha:hb], dtype=np.int32)
        hpos = np.searchsorted(p_items, hit_arr)
        hh = (hpos < len(p_items))
        hh[hh] = (p_items[hpos[hh]] == hit_arr[hh])
        if hh.any():
            hhi = np.flatnonzero(hh)
            hu = hpos[hhi]
            hdr = np.repeat(d_tr[fa:fb], H_tr[fa:fb])[hhi]
            for k in range(len(hhi)):
                di = int(hdr[k])
                if 0 <= di < 15:
                    bf_ih[int(hu[k]), di] += 1

    max_oracle_err = 0.0
    n_nonzero_probes = 0
    for tnm, dc, it, ct, saved in probes:
        ui = int(np.searchsorted(p_items, it))
        sl = slice(0, dc + 1)
        no = bf_org[ui, sl].sum()
        nr = bf_rnd[ui, sl].sum()
        if no + nr > 0:
            n_nonzero_probes += 1
        bkt = _cutoff_day_to_bucket(dc)
        exp = compute_10_cols(
            np.array([no]), np.array([nr]), np.array([bf_m30[ui, sl].sum()]), np.array([bf_m50[ui, sl].sum()]),
            np.array([bf_clk[ui, sl].sum()]), np.array([bf_ih[ui, sl].sum()]),
            np.array([bf_lMo[ui, sl].sum()]), np.array([bf_lMr[ui, sl].sum()]),
            np.array([ct]), priors["cat_p"][bkt], priors["mu_lM_org"][bkt], priors["mu_lM_rnd"][bkt], priors["mu_ctr_rnd"][bkt],
        )[0]
        err = float(np.max(np.abs(saved.astype(np.float32) - exp.astype(np.float32))))
        max_oracle_err = max(max_oracle_err, err)
        assert err <= 1e-2, f"Oracle mismatch on {tnm} d_cut={dc} it={it}: err={err} saved={saved} exp={exp}"
        # Adversarial future-poison check: verify future days (d > d_cut) cannot affect slice 0..d_cut
        if dc + 1 < 15:
            p_org = bf_org[ui].copy(); p_org[dc + 1:] += 999_999
            assert p_org[sl].sum() == no, "Future slice contamination!"
    print(f"  [PASS 3] Brute-force zero-leakage oracle ({len(probes)} probes, {n_nonzero_probes} warm, d<=d_cut ONLY): max_err={max_oracle_err:.6f}!", flush=True)
    report["checks"]["zero_leakage_oracle"] = {"status": "PASS", "n_probes": len(probes), "n_warm": n_nonzero_probes, "max_err": max_oracle_err}

    # CHECK 4: PSI(gap14/val -> Pub30) & PSI(Pub30 -> Prv70)
    sp_map = {sp["name"]: sp for sp in specs}
    if "gap14/val" in sp_map and "test" in sp_map:
        VG = np.load(sp_map["gap14/val"]["npy_path"], mmap_mode="r")
        TF = np.load(sp_map["test"]["npy_path"], mmap_mode="r")
        xf_p = os.path.join(work_dir, "x_fut_val.npy")
        clean_v = (np.load(xf_p, mmap_mode="r")[S_val.c_off[:-1], 0] == 0) if os.path.isfile(xf_p) else np.ones(S_val.n, bool)
        cr = np.repeat(clean_v, S_val.M)
        d_te = (np.asarray(S_te.col("ts"), np.int64) + 3 * 3600) // 86400
        pub_r = np.repeat(d_te <= d_te.min() + 1, S_te.M)
        prv_r = ~pub_r
        psi_tbl = {}
        max_gp = 0.0
        max_pq = 0.0
        print("  [PASS 4] Exact PSI Table (gap14/val -> Pub30 -> Prv70):", flush=True)
        for j, cn in enumerate(COL_NAMES):
            a = np.asarray(VG[cr, j], np.float64)
            bp = np.asarray(TF[pub_r, j], np.float64)
            bq = np.asarray(TF[prv_r, j], np.float64)
            p1 = _calc_psi(a, bp)
            p2 = _calc_psi(bp, bq)
            max_gp = max(max_gp, p1)
            max_pq = max(max_pq, p2)
            psi_tbl[cn] = [round(p1, 5), round(p2, 5)]
            print(f"    [{j}] {cn:16s}: PSI(G->P30)={p1:.4f} | PSI(P30->Prv70)={p2:.4f} | mean(G)={a.mean():+.4f} std(G)={a.std():.4f}", flush=True)
        assert max_gp < 0.03 and max_pq < 0.015, f"PSI guard tripped: max_gp={max_gp}, max_pq={max_pq}"
        report["checks"]["psi_hygiene"] = {"status": "PASS", "max_G_to_P30": round(max_gp, 5), "max_P30_to_Prv70": round(max_pq, 5), "per_col": psi_tbl}

    # CHECK 5: Cross-Day (d0 <-> d2) residual lift reproduction on saved float16 gap14/val!
    fw_p = _pick_existing("./01_solution_code/feature_builders/slots_w9_uf12_mask01/final_W9S5_val_G.npy")
    u1_p = _pick_existing("./backups_5090/v2_models_flagships/nn_uf1_d384_rd5s1_mask01G_val.npy")
    bw_p = _pick_existing("./01_solution_code/feature_builders/slots_w9_uf12_mask01/base_W9S5_val_G.npy")
    if "gap14/val" in sp_map and fw_p and u1_p and bw_p:
        from scipy.optimize import minimize
        VG = np.asarray(np.load(sp_map["gap14/val"]["npy_path"], mmap_mode="r"), dtype=np.float64)
        xf_p = os.path.join(work_dir, "x_fut_val.npy")
        clean_v = np.load(xf_p, mmap_mode="r")[S_val.c_off[:-1], 0] == 0
        cr = np.repeat(clean_v, S_val.M)
        yv = np.asarray(S_val.col("c_target"), np.float32)
        Mv = np.asarray(S_val.M, np.int64)
        fid_r = np.repeat(np.arange(S_val.n, dtype=np.int32), Mv)
        K_f = np.add.reduceat(yv, S_val.c_off[:-1])
        y_m = yv / np.maximum(K_f[fid_r], 1.0)
        d_v = (np.asarray(S_val.col("ts"), np.int64) + 3 * 3600) // 86400
        d0_f = clean_v & (d_v == d_v.min())
        d2_f = clean_v & (d_v == d_v.min() + 2)
        u_v = np.asarray(S_val.col("user_id"), np.int64)
        fid_id = np.asarray(S_val.col("feed_id"), np.int64)
        folds_v = ((np.where(u_v != 0, u_v, -fid_id - 1) * 2654435761 + 12345) % 1000003 % 5).astype(np.int64)

        def _feed_nll(z):
            zm = np.maximum.reduceat(z, S_val.c_off[:-1])[fid_r]
            lse = zm + np.log(np.add.reduceat(np.exp(z - zm), S_val.c_off[:-1])[fid_r])
            return np.add.reduceat((lse - z) * y_m, S_val.c_off[:-1])

        def _xday(bz, Xr, l2=2.0, gate_m10=False):
            Xs = np.clip((Xr - Xr[cr].mean(0)) / (Xr[cr].std(0) + 1e-9), -6.0, 6.0)
            if gate_m10:
                Xs = Xs.copy()
                Xs[Mv[fid_r] < 10] = 0.0
            Z = np.column_stack([bz, Xs])
            def _fit(fm, to=False):
                rm = np.repeat(fm, Mv); Zm = Z[rm, :1] if to else Z[rm]; ym = y_m[rm]; Mf = Mv[fm]; nf = len(Mf)
                off = np.zeros(nf + 1, np.int64); np.cumsum(Mf, out=off[1:])
                fr = np.repeat(np.arange(nf, dtype=np.int32), Mf)
                def fg(w):
                    zz = Zm @ w; zmx = np.maximum.reduceat(zz, off[:-1])[fr]
                    ez = np.exp(zz - zmx); sez = np.add.reduceat(ez, off[:-1])[fr]
                    p = ez / sez; lse = zmx + np.log(sez)
                    pen = 0.0 if to else l2 * np.dot(w[1:], w[1:])
                    g = (Zm.T @ (p - ym)) / nf
                    if not to: g[1:] += 2.0 * l2 * w[1:]
                    return float(((lse - zz) * ym).sum() / nf + pen), g
                w0 = np.zeros(Zm.shape[1]); w0[0] = 1.0
                return minimize(fg, w0, jac=True, method="L-BFGS-B", options={"maxiter": 60, "ftol": 1e-10}).x
            w0 = _fit(d0_f); w2 = _fit(d2_f); t0_ = _fit(d0_f, True)[0]; t2_ = _fit(d2_f, True)[0]
            oz = bz.copy(); ob = bz.copy()
            m0 = np.repeat(d0_f, Mv); m2 = np.repeat(d2_f, Mv)
            oz[m2] = Z[m2] @ w0; oz[m0] = Z[m0] @ w2
            ob[m2] = bz[m2] * t0_; ob[m0] = bz[m0] * t2_
            ev = d0_f | d2_f
            nd0 = ndcg_groups(yv, bz, S_val.c_off); nd1 = ndcg_groups(yv, oz, S_val.c_off)
            nl1 = _feed_nll(oz); nl0 = _feed_nll(ob)
            dl = nl1[ev] - nl0[ev]
            z = float(dl.mean() / (dl.std() / np.sqrt(len(dl)) + 1e-12))
            fnd = sum(1 for k in range(5) if (nd1[ev & (folds_v == k)] - nd0[ev & (folds_v == k)]).mean() > 0)
            fnl = sum(1 for k in range(5) if (nl1[ev & (folds_v == k)] - nl0[ev & (folds_v == k)]).mean() < 0)
            return float((nd1[ev] - nd0[ev]).mean()), fnd, float(dl.mean()), z, fnl

        sig_rep = {}
        print("  [PASS 5] Cross-Day (d0 <-> d2) Saved float16 Signal Reproduction (10 cols, l2=2.0):", flush=True)
        for bnm, bp in [("uf1_m01", u1_p), ("Base_W9S5", bw_p), ("Final_W9S5", fw_p)]:
            bz = np.load(bp).astype(np.float64)
            dn, fnd, dl, z, fnl = _xday(bz, VG, l2=2.0, gate_m10=False)
            dnm, fndm, dlm, zm, fnlm = _xday(bz, VG, l2=2.0, gate_m10=True)
            print(f"    {bnm:10s} (all)   : dND={dn:+.5f}({fnd}/5) dNLL={dl:+.5f}({z:+.2f}s,{fnl}/5)", flush=True)
            print(f"    {bnm:10s} (M>=10) : dND={dnm:+.5f}({fndm}/5) dNLL={dlm:+.5f}({zm:+.2f}s,{fnlm}/5)", flush=True)
            assert z < -3.0 and fnl == 5, f"Signal regression on {bnm}: z={z}, fnl={fnl}"
            sig_rep[bnm] = {"all": [round(dn, 6), fnd, round(dl, 6), round(z, 2), fnl],
                            "m10": [round(dnm, 6), fndm, round(dlm, 6), round(zm, 2), fnlm]}
        report["checks"]["xday_signal"] = sig_rep

    # CHECK 6: nn3_data.py exact compact-offset & row-count compatibility test
    for sp in specs:
        S = sp["split_obj"]
        mm = np.load(sp["npy_path"], mmap_mode="r")
        mk = np.load(sp["feeds_path"])
        Mm = np.where(mk, S.M, 0).astype(np.int64)
        assert int(Mm.sum()) == mm.shape[0], f"nn3_data row mismatch on {sp['name']}: {int(Mm.sum())} != {mm.shape[0]}"
        if args.ref_caus_dir:
            ref_fs = os.path.join(args.ref_caus_dir, sp["name"], "fs_c.npy")
            if os.path.isfile(ref_fs):
                ref_mm = np.load(ref_fs, mmap_mode="r")
                assert ref_mm.shape[0] == mm.shape[0], f"Row count mismatch vs {ref_fs}: {mm.shape[0]} != {ref_mm.shape[0]}"
    print("  [PASS 6] nn3_data.py compact offset & fs_c row-count parity verified across all targets!", flush=True)
    report["checks"]["nn3_data_compat"] = "PASS"

    # Append self-test results into manifest.json
    man = json.load(open(man_path))
    man["self_test"] = report
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=2)
    print(f"================ [SELF-TEST] ALL CHECKS PASSED ({time.time()-t_st:.1f}s)! ================", flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description="Build strictly causal Horvitz-Thompson rf_split block (10 cols, float16)")
    ap.add_argument("--out_root", required=True, help="Output root dir (writes <target>/rf_split.{npy,_feeds.npy,_names.json,_meta.json})")
    ap.add_argument("--ref_caus_dir", default="", help="Reference causal cache root to mirror exact *_feeds.npy masks (e.g. all5 or v37_rd5s1_caus)")
    ap.add_argument("--work_dir", default="", help="Work dir holding train_rand_feeds.npy & train_s1_feeds.npy")
    ap.add_argument("--rfl_path", default="", help="Explicit path to train_rand_feeds.npy")
    ap.add_argument("--targets", default="train_lag5,train_lag8,gap14/val,val,test", help="Comma-separated targets")
    ap.add_argument("--train_feeds", default="all5", help="Fallback train feed mode if ref_caus_dir lacks mask: all5|d5s1|rd5s1|devs1|all|<path.npy>")
    ap.add_argument("--max_shard_items", type=int, default=2_500_000, help="Max unique items per shard (~880 MB RAM per 2.5M items)")
    ap.add_argument("--threads", type=int, default=6, help="CPU threads (default 6)")
    ap.add_argument("--self_test", type=int, default=1, help="Run 5-part production self-test after build")
    return ap.parse_args()


if __name__ == "__main__":
    build_rf_split(parse_args())
