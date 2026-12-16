#!/usr/bin/env python3
"""BT6 / Bridge Q Dataset Extractor (CPU-only, <3 GB RAM, strict 0-leakage).

Streams `$AVITO_CACHE_DIR/train/{h_item,h_et,h_es,h_emb,h_cat,H}` across all
583,586,378 behavioral history events in 50M-row chunks to build a 12-target
unsupervised behavioral action-quality profile strictly for train-only items
(`tot >= 15`, `eidx >= 0`, `0` overlap with `val/test` `c_item`).
"""

import gc
import json
import os
import time
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

CACHE_ROOT = os.environ.get("AVITO_CACHE_DIR", "./cache")
RAW_ROOT = os.environ.get("AVITO_RAW_DIR", "./competition")
TR_DIR = os.path.join(CACHE_ROOT, "train")
VA_DIR = os.path.join(CACHE_ROOT, "val")
TE_DIR = os.path.join(CACHE_ROOT, "test")
EMB_DIR = os.path.join(RAW_ROOT, "train", "item_embeddings")
OUT_DIR = os.environ.get("AVITO_BT6_OUT_DIR", os.path.dirname(os.path.abspath(__file__)))
OUT_NPZ = os.path.join(OUT_DIR, "bridge_q_dataset.npz")

CHUNK_ROWS = 50_000_000
MIN_TOT = 15
N_TR = 1_000_000
N_VA = 100_000
SEED = 20261208
M_EB = 10.0
ALPHA_ENT = 5.0
N_CAT_SLOTS = 64

TARGET_NAMES = [
    "log1p_tot",
    "p_et_ge2_given_tot",
    "p_et_ge6_given_tot",
    "p_et_ge8_given_tot",
    "p_et_ge9_given_tot",
    "p_et_eq10_given_tot",
    "p_et_ge6_given_et_ge2",
    "p_et_ge8_given_et_ge2",
    "p_et_ge9_given_et_ge2",
    "p_es_ge6_given_tot",
    "p_recent10_given_tot",
    "et_entropy",
]


def recent10_mask_for_chunk(h_off: np.ndarray, H: np.ndarray, lo: int, hi: int) -> np.ndarray:
    """Exact within-feed `h_pos < 10` boolean mask (h_pos=0 is most recent) for slice [lo, hi)."""
    rec10 = np.zeros(hi - lo, dtype=np.bool_)
    f_lo = int(np.searchsorted(h_off, lo, side="right")) - 1
    if f_lo < 0:
        f_lo = 0
    f_hi = int(np.searchsorted(h_off, hi - 1, side="right"))
    s = h_off[f_lo:f_hi]
    k = np.minimum(H[f_lo:f_hi], 10)
    for offset in range(10):
        pos = s[k > offset] + offset
        if pos.size:
            m = (pos >= lo) & (pos < hi)
            rec10[pos[m] - lo] = True
    return rec10


def verify_recent10_helper(h_off: np.ndarray, H: np.ndarray) -> None:
    """Unit check recent10_mask_for_chunk against brute-force on first 2000 feeds (incl. mid-feed splits)."""
    n_f = 2000
    n_rows = int(h_off[n_f])
    ref = np.zeros(n_rows, dtype=np.bool_)
    for f in range(n_f):
        s = int(h_off[f])
        L = int(H[f])
        ref[s : s + min(L, 10)] = True
    # Test across awkward mid-feed chunk boundaries
    splits = [0, 777, 15003, 99991, n_rows]
    got = np.concatenate([recent10_mask_for_chunk(h_off, H, splits[i], splits[i + 1]) for i in range(len(splits) - 1)])
    assert np.array_equal(ref, got), "recent10_mask_for_chunk mismatch vs reference!"


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    with open(os.path.join(TR_DIR, "meta.json"), "r", encoding="utf-8") as f:
        tr_meta = json.load(f)
    n_hist = int(tr_meta["hist"])
    n_feeds = int(tr_meta["feeds"])
    print(f"[BT6] train feeds={n_feeds:,} hist={n_hist:,}", flush=True)

    h_item = np.memmap(os.path.join(TR_DIR, "h_item.i32"), dtype=np.int32, mode="r")
    h_et = np.memmap(os.path.join(TR_DIR, "h_et.i8"), dtype=np.int8, mode="r")
    h_es = np.memmap(os.path.join(TR_DIR, "h_es.i8"), dtype=np.int8, mode="r")
    h_emb = np.memmap(os.path.join(TR_DIR, "h_emb.i32"), dtype=np.int32, mode="r")
    h_cat = np.memmap(os.path.join(TR_DIR, "h_cat.i8"), dtype=np.int8, mode="r")
    H = np.asarray(np.memmap(os.path.join(TR_DIR, "H.i32"), dtype=np.int32, mode="r"))

    assert len(h_item) == n_hist and len(h_et) == n_hist and len(h_es) == n_hist
    assert len(h_emb) == n_hist and len(h_cat) == n_hist and len(H) == n_feeds
    h_off = np.zeros(n_feeds + 1, dtype=np.int64)
    np.cumsum(H, dtype=np.int64, out=h_off[1:])
    assert int(h_off[-1]) == n_hist, f"sum(H)={h_off[-1]} != {n_hist}"
    verify_recent10_helper(h_off, H)
    print(f"[BT6] recent10 helper unit check PASS ({time.time() - t0:.1f}s)", flush=True)

    # Scan max item_id (fast chunked max)
    max_id = 0
    min_id = 1 << 30
    for lo in range(0, n_hist, CHUNK_ROWS):
        hi = min(lo + CHUNK_ROWS, n_hist)
        it = h_item[lo:hi]
        cmax = int(it.max())
        cmin = int(it.min())
        if cmax > max_id:
            max_id = cmax
        if cmin < min_id:
            min_id = cmin
    assert min_id >= 0, f"Unexpected negative h_item min={min_id}"
    n_id = max_id + 1
    print(f"[BT6] h_item range=[{min_id}, {max_id:,}] -> n_id={n_id:,} ({time.time() - t0:.1f}s)", flush=True)

    # Pass 1: total counts + valid embedding flag across ALL 583.59M history events
    tot_all = np.zeros(n_id, dtype=np.uint32)
    has_emb = np.zeros(n_id, dtype=np.bool_)
    for lo in range(0, n_hist, CHUNK_ROWS):
        hi = min(lo + CHUNK_ROWS, n_hist)
        it = np.asarray(h_item[lo:hi], dtype=np.int32)
        emb = np.asarray(h_emb[lo:hi], dtype=np.int32)
        bc = np.bincount(it, minlength=n_id)
        tot_all += bc.astype(np.uint32, copy=False)
        del bc
        m_emb = emb >= 0
        if m_emb.any():
            has_emb[it[m_emb]] = True
        del it, emb, m_emb
    print(f"[BT6] Pass 1 done ({time.time() - t0:.1f}s): items_tot>=15={int((tot_all >= MIN_TOT).sum()):,}", flush=True)

    # Strict leak guard: exclude ALL val & test candidate item_ids
    val_c = np.asarray(np.memmap(os.path.join(VA_DIR, "c_item.i32"), dtype=np.int32, mode="r"))
    test_c = np.asarray(np.memmap(os.path.join(TE_DIR, "c_item.i32"), dtype=np.int32, mode="r"))
    banned_ids = np.unique(np.concatenate([val_c, test_c]))
    del val_c, test_c

    is_banned = np.zeros(n_id, dtype=np.bool_)
    b_in = banned_ids[(banned_ids >= 0) & (banned_ids < n_id)]
    is_banned[b_in] = True

    elig_mask = (tot_all >= MIN_TOT) & has_emb & (~is_banned)
    elig_ids = np.flatnonzero(elig_mask).astype(np.int32)
    n_elig = int(elig_ids.size)
    n_banned_hit = int(((tot_all >= MIN_TOT) & has_emb & is_banned).sum())
    print(
        f"[BT6] Leak guard: banned_uniq={banned_ids.size:,}, excluded_elig={n_banned_hit:,}, "
        f"clean_elig(tot>={MIN_TOT}&emb)={n_elig:,} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    del tot_all, has_emb, is_banned, elig_mask, b_in
    gc.collect()

    n_need = N_TR + N_VA
    assert n_elig >= n_need, f"Only {n_elig:,} eligible items < required {n_need:,}"

    rng = np.random.default_rng(SEED)
    sampled_ids = rng.choice(elig_ids, size=n_need, replace=False).astype(np.int32)
    del elig_ids

    # HARD ASSERT: zero overlap with val/test c_item and zero train/val overlap
    tr_ids = sampled_ids[:N_TR]
    va_ids = sampled_ids[N_TR:]
    ov_banned = int(np.intersect1d(sampled_ids, banned_ids, assume_unique=True).size)
    ov_tr_va = int(np.intersect1d(tr_ids, va_ids, assume_unique=True).size)
    assert ov_banned == 0, f"LEAKAGE DETECTED: {ov_banned} overlap with val/test c_item!"
    assert ov_tr_va == 0, f"SPLIT LEAKAGE: {ov_tr_va} overlap between tr and va!"
    print(f"[BT6] HARD ASSERT PASS: val/test_overlap=0, tr/va_overlap=0 ({time.time() - t0:.1f}s)", flush=True)

    # Pass 2: exact per-item counts for the 1.1M sampled items (compact LUT = 445 MB)
    lut = np.full(n_id, -1, dtype=np.int32)
    lut[sampled_ids] = np.arange(n_need, dtype=np.int32)

    c_tot = np.zeros(n_need, dtype=np.uint32)
    c_et = np.zeros((10, n_need), dtype=np.uint32)  # exact et=1..10
    c_es_ge6 = np.zeros(n_need, dtype=np.uint32)
    c_rec10 = np.zeros(n_need, dtype=np.uint32)
    last_eidx = np.full(n_need, -1, dtype=np.int32)
    last_cat = np.full(n_need, -1, dtype=np.int8)

    for lo in range(0, n_hist, CHUNK_ROWS):
        hi = min(lo + CHUNK_ROWS, n_hist)
        it = np.asarray(h_item[lo:hi], dtype=np.int32)
        idx = lut[it]
        del it
        m = idx >= 0
        if not m.any():
            del idx, m
            continue
        idx_m = idx[m]
        del idx

        et_m = np.asarray(h_et[lo:hi], dtype=np.int8)[m]
        es_m = np.asarray(h_es[lo:hi], dtype=np.int8)[m]
        emb_m = np.asarray(h_emb[lo:hi], dtype=np.int32)[m]
        cat_m = np.asarray(h_cat[lo:hi], dtype=np.int8)[m]
        rec_full = recent10_mask_for_chunk(h_off, H, lo, hi)
        rec_m = rec_full[m]
        del m, rec_full

        c_tot += np.bincount(idx_m, minlength=n_need).astype(np.uint32, copy=False)
        for k in range(1, 11):
            mk = et_m == k
            if mk.any():
                c_et[k - 1] += np.bincount(idx_m[mk], minlength=n_need).astype(np.uint32, copy=False)
        mes = es_m >= 6
        if mes.any():
            c_es_ge6 += np.bincount(idx_m[mes], minlength=n_need).astype(np.uint32, copy=False)
        if rec_m.any():
            c_rec10 += np.bincount(idx_m[rec_m], minlength=n_need).astype(np.uint32, copy=False)

        memb = emb_m >= 0
        if memb.any():
            last_eidx[idx_m[memb]] = emb_m[memb]
        mcat = cat_m >= 0
        if mcat.any():
            last_cat[idx_m[mcat]] = cat_m[mcat]

        del idx_m, et_m, es_m, emb_m, cat_m, rec_m, mes, memb, mcat

    del lut
    gc.collect()

    # Integrity checks on aggregated counts
    assert int(c_tot.min()) >= MIN_TOT, f"min c_tot={c_tot.min()} < {MIN_TOT}"
    assert int(last_eidx.min()) >= 0, f"missing eidx count={(last_eidx < 0).sum()}"
    assert int(last_cat.min()) >= 0 and int(last_cat.max()) < N_CAT_SLOTS, f"cat range [{last_cat.min()}, {last_cat.max()}]"
    assert np.array_equal(c_et.sum(axis=0, dtype=np.uint32), c_tot), "sum(c_et) != c_tot!"
    print(
        f"[BT6] Pass 2 done ({time.time() - t0:.1f}s): tot med={np.median(c_tot):.1f} "
        f"p95={np.percentile(c_tot, 95):.1f} max={int(c_tot.max()):,}",
        flush=True,
    )

    # Sequential read of content embeddings from train/item_embeddings/data.memmap
    with open(os.path.join(EMB_DIR, "data.meta"), "r", encoding="utf-8") as f:
        emb_meta = json.load(f)
    emb_shape = tuple(emb_meta["shape"])
    assert emb_meta["dtype"] == "int8" and emb_shape[1] == 128
    assert int(last_eidx.max()) < emb_shape[0], f"eidx out of range: {last_eidx.max()} >= {emb_shape[0]}"
    emb_mm = np.memmap(os.path.join(EMB_DIR, "data.memmap"), dtype=np.int8, mode="r", shape=emb_shape)

    order = np.argsort(last_eidx, kind="mergesort")
    sorted_eidx = last_eidx[order]
    X_all = np.empty((n_need, 128), dtype=np.int8)
    step = 50_000
    for i in range(0, n_need, step):
        j = min(i + step, n_need)
        X_all[order[i:j]] = emb_mm[sorted_eidx[i:j]]
    del order, sorted_eidx, emb_mm

    # Sanity-check embedding norms on sample
    sample_norms = np.linalg.norm(X_all[:4096].astype(np.float32), axis=1)
    print(
        f"[BT6] Sequential embedding read done ({time.time() - t0:.1f}s): "
        f"norm mean={sample_norms.mean():.2f} min={sample_norms.min():.2f} max={sample_norms.max():.2f}",
        flush=True,
    )

    # Compute 12d EB-smoothed targets (priors strictly fit on train slice [:N_TR])
    cat_all = last_cat.astype(np.int64)
    cat_tr_i = cat_all[:N_TR]

    tot_f = c_tot.astype(np.float64)
    c_ge2 = c_et[1:].sum(axis=0, dtype=np.uint64).astype(np.float64)
    c_ge6 = c_et[5:].sum(axis=0, dtype=np.uint64).astype(np.float64)
    c_ge8 = c_et[7:].sum(axis=0, dtype=np.uint64).astype(np.float64)
    c_ge9 = c_et[8:].sum(axis=0, dtype=np.uint64).astype(np.float64)
    c_eq10 = c_et[9].astype(np.float64)
    c_es6 = c_es_ge6.astype(np.float64)
    c_r10 = c_rec10.astype(np.float64)

    def cat_eb_rate(num: np.ndarray, den: np.ndarray, m_eb: float = M_EB) -> np.ndarray:
        g_num = float(num[:N_TR].sum())
        g_den = max(float(den[:N_TR].sum()), 1.0)
        p_glob = g_num / g_den
        c_num = np.bincount(cat_tr_i, weights=num[:N_TR], minlength=N_CAT_SLOTS)
        c_den = np.bincount(cat_tr_i, weights=den[:N_TR], minlength=N_CAT_SLOTS)
        p_cat = np.where(c_den >= 100.0, c_num / np.maximum(c_den, 1.0), p_glob)
        p0 = p_cat[cat_all]
        return (num + m_eb * p0) / (den + m_eb)

    # Dirichlet-smoothed 10-class et_entropy (cat-specific prior strictly from train)
    c_tot_cat = np.bincount(cat_tr_i, weights=tot_f[:N_TR], minlength=N_CAT_SLOTS)
    g_tot_tr = max(float(tot_f[:N_TR].sum()), 1.0)
    p0_et_cat = np.zeros((N_CAT_SLOTS, 10), dtype=np.float64)
    for k in range(10):
        ck_tr = c_et[k, :N_TR].astype(np.float64)
        p_g = float(ck_tr.sum()) / g_tot_tr
        c_k = np.bincount(cat_tr_i, weights=ck_tr, minlength=N_CAT_SLOTS)
        p0_et_cat[:, k] = np.where(c_tot_cat >= 100.0, c_k / np.maximum(c_tot_cat, 1.0), p_g)
    # Normalize rows strictly to sum=1
    p0_et_cat /= np.maximum(p0_et_cat.sum(axis=1, keepdims=True), 1e-12)

    ent = np.zeros(n_need, dtype=np.float64)
    denom_ent = tot_f + ALPHA_ENT
    for k in range(10):
        pk = (c_et[k].astype(np.float64) + ALPHA_ENT * p0_et_cat[cat_all, k]) / denom_ent
        pk = np.clip(pk, 1e-12, 1.0)
        ent -= pk * np.log(pk)

    Y_raw = np.stack(
        [
            np.log1p(tot_f),
            cat_eb_rate(c_ge2, tot_f),
            cat_eb_rate(c_ge6, tot_f),
            cat_eb_rate(c_ge8, tot_f),
            cat_eb_rate(c_ge9, tot_f),
            cat_eb_rate(c_eq10, tot_f),
            cat_eb_rate(c_ge6, c_ge2),
            cat_eb_rate(c_ge8, c_ge2),
            cat_eb_rate(c_ge9, c_ge2),
            cat_eb_rate(c_es6, tot_f),
            cat_eb_rate(c_r10, tot_f),
            ent,
        ],
        axis=1,
    ).astype(np.float32)

    assert Y_raw.shape == (n_need, len(TARGET_NAMES))
    assert np.isfinite(Y_raw).all(), "Non-finite values in Y_raw!"

    # Category-residualize & z-score strictly using train-split category mean/std
    Y_tr_raw = Y_raw[:N_TR]
    Y_va_raw = Y_raw[N_TR:]

    n_t = Y_raw.shape[1]
    g_mean = Y_tr_raw.mean(axis=0, dtype=np.float64)
    g_std = np.maximum(Y_tr_raw.std(axis=0, dtype=np.float64), 1e-4)
    cat_mean = np.broadcast_to(g_mean, (N_CAT_SLOTS, n_t)).copy()
    cat_std = np.broadcast_to(g_std, (N_CAT_SLOTS, n_t)).copy()

    cat_cnt = np.bincount(cat_tr_i, minlength=N_CAT_SLOTS)
    for c in range(N_CAT_SLOTS):
        if cat_cnt[c] >= 20:
            sub = Y_tr_raw[cat_tr_i == c]
            cat_mean[c] = sub.mean(axis=0, dtype=np.float64)
            cat_std[c] = np.maximum(sub.std(axis=0, dtype=np.float64), 1e-4)

    cat_mean_f32 = cat_mean.astype(np.float32)
    cat_std_f32 = cat_std.astype(np.float32)

    Y_tr = ((Y_tr_raw - cat_mean_f32[cat_all[:N_TR]]) / cat_std_f32[cat_all[:N_TR]]).astype(np.float32)
    Y_va = ((Y_va_raw - cat_mean_f32[cat_all[N_TR:]]) / cat_std_f32[cat_all[N_TR:]]).astype(np.float32)

    assert np.isfinite(Y_tr).all() and np.isfinite(Y_va).all(), "Non-finite values in residualized Y!"

    # Summary stats
    target_stats = []
    print("\n=== TARGET SUMMARY (RAW mean/std | RESID tr_std / va_mean / va_std) ===", flush=True)
    for j, name in enumerate(TARGET_NAMES):
        s = dict(
            name=name,
            raw_mean=round(float(Y_tr_raw[:, j].mean()), 5),
            raw_std=round(float(Y_tr_raw[:, j].std()), 5),
            tr_z_mean=round(float(Y_tr[:, j].mean()), 5),
            tr_z_std=round(float(Y_tr[:, j].std()), 5),
            va_z_mean=round(float(Y_va[:, j].mean()), 5),
            va_z_std=round(float(Y_va[:, j].std()), 5),
            va_z_p01=round(float(np.percentile(Y_va[:, j], 1)), 3),
            va_z_p99=round(float(np.percentile(Y_va[:, j], 99)), 3),
        )
        target_stats.append(s)
        print(
            f"  [{j:2d}] {name:22s} | raw={s['raw_mean']:.4f}±{s['raw_std']:.4f} "
            f"| resid_va={s['va_z_mean']:+.4f}±{s['va_z_std']:.4f} [{s['va_z_p01']:+.2f}, {s['va_z_p99']:+.2f}]",
            flush=True,
        )

    meta = dict(
        version="bt6_bridge_q_v1",
        seed=SEED,
        min_tot=MIN_TOT,
        m_eb=M_EB,
        alpha_ent=ALPHA_ENT,
        n_train=N_TR,
        n_val=N_VA,
        n_eligible_clean=n_elig,
        n_banned_uniq=int(banned_ids.size),
        n_banned_elig_excluded=n_banned_hit,
        val_test_overlap=ov_banned,
        tr_va_overlap=ov_tr_va,
        target_names=TARGET_NAMES,
        y_default="category_residualized_zscore_fit_on_train_only",
        y_raw_key="Y_tr_raw / Y_va_raw",
        n_active_cats=int((cat_cnt >= 20).sum()),
        elapsed_sec=round(time.time() - t0, 2),
        target_stats=target_stats,
    )

    np.savez(
        OUT_NPZ,
        X_tr_i8=X_all[:N_TR],
        cat_tr=last_cat[:N_TR],
        Y_tr=Y_tr,
        Y_tr_raw=Y_tr_raw,
        X_va_i8=X_all[N_TR:],
        cat_va=last_cat[N_TR:],
        Y_va=Y_va,
        Y_va_raw=Y_va_raw,
        target_names=np.array(TARGET_NAMES),
        cat_mean=cat_mean_f32,
        cat_std=cat_std_f32,
        item_id_tr=tr_ids,
        item_id_va=va_ids,
        tot_tr=c_tot[:N_TR],
        tot_va=c_tot[N_TR:],
        meta_json=np.array(json.dumps(meta)),
    )
    sz_mb = os.path.getsize(OUT_NPZ) / (1024 * 1024)
    print(f"\n[BT6] Saved {OUT_NPZ} ({sz_mb:.1f} MB) in {time.time() - t0:.1f}s — ALL CHECKS PASS!", flush=True)


if __name__ == "__main__":
    main()
