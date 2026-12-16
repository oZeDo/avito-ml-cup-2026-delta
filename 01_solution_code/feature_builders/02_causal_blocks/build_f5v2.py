"""GPU/CPU builder for the verified zero-shift f5v2 causal block (7 columns: f5_v2_core7).

Produces float16 feature arrays in the exact format of gpu_f5w_caus.py / gpu_hxc.py:
  {out_root}/val/{name}.npy          [val rows, 7]        dense train d<=8  + sparse val+test sensors (Mode L)
  {out_root}/gap14/val/{name}.npy    [val rows, 7]        identical to val (gap14 IS train d<=8; Mode G)
  {out_root}/inval/val/{name}.npy    [val rows, 7]        dense train d<=8  + sparse val-ONLY sensors (Mode P / Private)
  {out_root}/test/{name}.npy         [test rows, 7]       dense train d<=12 (excl. shifted Sat d=13!) + sparse val+test
  {out_root}/{tr_dir}/{name}.npy     [uk_c_feeds rows, 7] strictly causal dense train (< t_F - lag_days) + rgrid sparse sensors

Every directory receives: {name}.npy (float16), {name}_names.json, {name}_feeds.npy (exact bool feed mask).

7 verified zero-shift columns (independent verifier PASS, 0 shift alerts val->Pub30/Prv70):
  0. f5v2_comb_sgn_nofut : sign(f5_now - f5_comb_past) when (~has_fut & has_comb_past), else NaN
  1. f5v2_comb_pd_nofut  : probit(f5_now) - probit(f5_comb_past) when (~has_fut & has_comb_past), else NaN
  2. f5v2_tr_trend       : f5_last_tr - f5_first_tr (dense train strictly < t_cut) when has_tr, else NaN
  3. f5v2_stay_floor     : 1.0 if (f5_now==1/62 & f5_next==1/62), 0.0 if has_fut & not, else NaN
  4. f5v2_leave_floor    : 1.0 if (f5_now==1/62 & f5_next>1/62),  0.0 if has_fut & not, else NaN
  5. f5v2_eq_gt6         : 1.0 if (|f5_next - f5_now|<=1e-5 & f5n_dt>6h), 0.0 if has_fut & not, else NaN
  6. f5v2_f5_ceil        : 1.0 if (|f5_now - 61/62|<1e-4), else 0.0  (100% finite)

Usage on RTX 5090 server (GPU <2GB VRAM, or --device cpu --threads 16):
  python build_f5v2.py
  CAUS_EXTRA=f5r,f5v2,symvt python src/caus_stats.py

Usage for local CPU parity + smoke test (strictly read-only on .):
  python build_f5v2.py --device cpu --threads 6 --out_root <tmp_dir> --max_train_feeds 15000 --rgrid 0
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch

# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in ("./01_solution_code/feature_builders/01_raw_to_cache", "./01_solution_code/feature_builders/01_raw_to_cache", "src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)
from common import Split  # noqa: E402

FL = 1.0 / 62.0
CEIL = 61.0 / 62.0
SH = 1 << 22
DAY = 86400
NAMES = [
    "f5v2_comb_sgn_nofut",
    "f5v2_comb_pd_nofut",
    "f5v2_tr_trend",
    "f5v2_stay_floor",
    "f5v2_leave_floor",
    "f5v2_eq_gt6",
    "f5v2_f5_ceil",
]


def _default_cc():
    for p in (os.environ.get("AVITO_CAUS", ""), "./cache_causal", "./cache_causal"):
        if p and os.path.isdir(p):
            return p
    return "./cache_causal"


def _default_w():
    for p in (os.environ.get("W", ""), "./work_local/avito_work", "./work_local/avito_work"):
        if p and os.path.isdir(p):
            return p
    return "./work_local/avito_work"


def probit_t(x):
    return torch.special.ndtri(x.double().clamp(0.005, 0.995))


def build_sparse_index(s_item, s_ts_rel, s_f5, dev):
    """Deduplicated sorted sparse sensor table by key = item * SH + ts_rel (item > 0)."""
    m = s_item > 0
    si = torch.from_numpy(np.ascontiguousarray(s_item[m], dtype=np.int64)).to(dev)
    st = torch.from_numpy(np.ascontiguousarray(s_ts_rel[m], dtype=np.int64)).to(dev)
    sf = torch.from_numpy(np.ascontiguousarray(s_f5[m], dtype=np.float32)).to(dev)
    key = si * SH + st
    del si, st
    sk, o = torch.sort(key, stable=True)
    sf = sf[o]
    del key, o
    keep = torch.ones(len(sk), dtype=torch.bool, device=dev)
    if len(sk) > 1:
        keep[1:] = sk[1:] != sk[:-1]
    sk = sk[keep].contiguous()
    sf = sf[keep].contiguous()
    return sk, sf


def query_sparse_and_combine(
    q_item_np, q_ts_rel_np, q_f5_np,
    sk, sf,
    tr_has_np, tr_lf5_np, tr_ff5_np, tr_lts_rel_np,
    dev,
):
    """Compute all 7 f5v2 columns for one query chunk on `dev`, returning float32 numpy [n, 7]."""
    n = len(q_item_np)
    qi = torch.from_numpy(np.ascontiguousarray(q_item_np, dtype=np.int64)).to(dev)
    qt = torch.from_numpy(np.ascontiguousarray(q_ts_rel_np, dtype=np.int64)).to(dev)
    qf = torch.from_numpy(np.ascontiguousarray(q_f5_np, dtype=np.float64)).to(dev)
    tr_has = torch.from_numpy(np.ascontiguousarray(tr_has_np, dtype=np.bool_)).to(dev)
    tr_lf5 = torch.from_numpy(np.ascontiguousarray(tr_lf5_np, dtype=np.float64)).to(dev)
    tr_ff5 = torch.from_numpy(np.ascontiguousarray(tr_ff5_np, dtype=np.float64)).to(dev)
    tr_lts = torch.from_numpy(np.ascontiguousarray(tr_lts_rel_np, dtype=np.int64)).to(dev)

    Ns = len(sk)
    kq = qi * SH + qt
    b0 = torch.searchsorted(sk, qi * SH, right=False)
    b1 = torch.searchsorted(sk, (qi + 1) * SH, right=False)
    inx = torch.searchsorted(sk, kq, right=True)
    ipv = torch.searchsorted(sk, kq, right=False) - 1

    ok_item = qi > 0
    hn = ok_item & (inx < b1)
    hp = ok_item & (ipv >= b0)
    nx = inx.clamp(max=max(Ns - 1, 0))
    pv = ipv.clamp(min=0)

    nan64 = torch.full((n,), float("nan"), dtype=torch.float64, device=dev)
    nan32 = torch.full((n,), float("nan"), dtype=torch.float32, device=dev)
    out = torch.full((n, len(NAMES)), float("nan"), dtype=torch.float32, device=dev)

    # Future sensor features (strictly ts_s > ts_q)
    if Ns > 0:
        fn = sf[nx].double()
        dtn_h = (sk[nx] % SH - qt).double() / 3600.0
        dn = fn - qf
        p_f5 = sf[pv].double()
        p_ts = sk[pv] % SH
    else:
        fn = nan64
        dtn_h = nan64
        dn = nan64
        p_f5 = nan64
        p_ts = torch.full((n,), -1, dtype=torch.int64, device=dev)

    at_fl = (qf - FL).abs() < 1e-4
    stay_fl = (at_fl & ((fn - FL).abs() < 1e-4)).float()
    leave_fl = (at_fl & (fn > FL + 1e-4)).float()
    eq_gt6 = ((dn.abs() <= 1e-5) & (dtn_h > 6.0)).float()

    out[:, 3] = torch.where(hn, stay_fl, nan32)
    out[:, 4] = torch.where(hn, leave_fl, nan32)
    out[:, 5] = torch.where(hn, eq_gt6, nan32)
    out[:, 6] = ((qf - CEIL).abs() < 1e-4).float()

    # Dense train trend (strictly < t_cut)
    tr_ok = ok_item & tr_has
    tr_trend = (tr_lf5 - tr_ff5).float()
    out[:, 2] = torch.where(tr_ok, tr_trend, nan32)

    # Combined strictly past (prefer most recent between sparse < t_F and dense train < t_cut)
    hc = hp | tr_ok
    use_sp = hp & ((~tr_ok) | (p_ts > tr_lts))
    cf5 = torch.where(use_sp, p_f5, tr_lf5)
    cd = qf - cf5
    csgn = torch.where(cd > 1e-5, 1.0, torch.where(cd < -1e-5, -1.0, 0.0)).float()
    cpd = (probit_t(qf) - probit_t(torch.where(hc, cf5, torch.full_like(cf5, 0.5)))).float()

    nofut_hc = (~hn) & hc
    out[:, 0] = torch.where(nofut_hc, csgn, nan32)
    out[:, 1] = torch.where(nofut_hc, cpd, nan32)

    return out.cpu().numpy()


def scan_train_for_vt(Str, uniq_vt, val_max_day, test_max_day, dev, t0_):
    """Single contiguous chunked scan over train days 0..max(val_max_day, test_max_day) for val U test items."""
    nu = len(uniq_vt)
    u_t = torch.from_numpy(np.ascontiguousarray(uniq_vt, dtype=np.int64)).to(dev)
    tr_ts = np.asarray(Str.col("ts"), dtype=np.int64)
    tr_day0 = int(((tr_ts + 3 * 3600) // DAY).min())
    tr_doff = ((tr_ts + 3 * 3600) // DAY) - tr_day0
    max_d = max(val_max_day, test_max_day)

    def alloc():
        return dict(
            last_ts=torch.full((nu,), -1, dtype=torch.int64, device=dev),
            first_ts=torch.full((nu,), 10**12, dtype=torch.int64, device=dev),
            last_f5=torch.full((nu,), float("nan"), dtype=torch.float32, device=dev),
            first_f5=torch.full((nu,), float("nan"), dtype=torch.float32, device=dev),
        )

    st_v = alloc()
    st_t = alloc() if test_max_day != val_max_day else st_v

    c_item_tr = Str.col("c_item")
    c_f_tr = Str.col("c_f")
    off_tr = Str.c_off
    M_tr = np.asarray(Str.M, dtype=np.int64)
    CHUNK = 250_000

    for f0 in range(0, Str.n, CHUNK):
        f1 = min(Str.n, f0 + CHUNK)
        d_chunk = tr_doff[f0:f1]
        if not (d_chunk <= max_d).any():
            continue
        r0, r1 = int(off_tr[f0]), int(off_tr[f1])
        it_np = np.asarray(c_item_tr[r0:r1], dtype=np.int64)
        f5_np = np.ascontiguousarray(np.asarray(c_f_tr[r0:r1, 4], dtype=np.float32))
        m_f = M_tr[f0:f1]
        ts_r_np = np.repeat(tr_ts[f0:f1], m_f)
        d_r_np = np.repeat(d_chunk, m_f)

        keep_r = (d_r_np <= max_d) & (it_np > 0)
        if not keep_r.any():
            continue
        it_g = torch.from_numpy(it_np[keep_r]).to(dev)
        idx = torch.searchsorted(u_t, it_g)
        ok = (idx < nu) & (u_t[idx.clamp(max=nu - 1)] == it_g)
        if not ok.any():
            continue
        ui_all = idx[ok]
        ok_np = ok.cpu().numpy()
        ts_all = torch.from_numpy(ts_r_np[keep_r][ok_np]).to(dev)
        f5_all = torch.from_numpy(f5_np[keep_r][ok_np]).to(dev)
        d_all = torch.from_numpy(d_r_np[keep_r][ok_np]).to(dev)

        targets = [(st_v, val_max_day)]
        if st_t is not st_v:
            targets.append((st_t, test_max_day))

        for st, dmax in targets:
            m = d_all <= dmax
            if not m.any():
                continue
            ui = ui_all[m]
            tsr = ts_all[m]
            f5r = f5_all[m]
            # Sort by (ui, tsr) stably so first & last per ui are exact earliest/latest timestamps
            ts_min_c = tsr.min()
            k_sort = ui * SH + (tsr - ts_min_c)
            o = torch.argsort(k_sort, stable=True)
            ui = ui[o]
            tsr = tsr[o]
            f5r = f5r[o]
            is_first = torch.ones(len(ui), dtype=torch.bool, device=dev)
            is_last = torch.ones(len(ui), dtype=torch.bool, device=dev)
            if len(ui) > 1:
                is_first[1:] = ui[1:] != ui[:-1]
                is_last[:-1] = ui[:-1] != ui[1:]

            uf, tf, f5f = ui[is_first], tsr[is_first], f5r[is_first]
            upf = tf < st["first_ts"][uf]
            st["first_ts"][uf[upf]] = tf[upf]
            st["first_f5"][uf[upf]] = f5f[upf]

            ul, tl, f5l = ui[is_last], tsr[is_last], f5r[is_last]
            upl = tl >= st["last_ts"][ul]
            st["last_ts"][ul[upl]] = tl[upl]
            st["last_f5"][ul[upl]] = f5l[upl]

        if (f0 // CHUNK) % 4 == 0:
            print(f"   vt dense scan {f1:,}/{Str.n:,} feeds [{time.time() - t0_:.1f}s]", flush=True)

    def to_np(st):
        return {k: v.cpu().numpy() for k, v in st.items()}

    return to_np(st_v), to_np(st_t)


def rows_of(S, feeds):
    m = np.asarray(S.M, dtype=np.int64)[feeds]
    n = int(m.sum())
    st = np.concatenate([[0], np.cumsum(m)])
    rq = np.repeat(S.c_off[feeds], m) + (np.arange(n) - np.repeat(st[:-1], m))
    fq = np.repeat(feeds, m)
    return rq, fq


def save_block(d, name, arr, feeds_mask):
    os.makedirs(d, exist_ok=True)
    n_inf = int(np.isinf(arr).sum())
    assert n_inf == 0, f"{d}/{name} has {n_inf} Inf values!"
    arr16 = arr.astype(np.float16)
    assert int(np.isinf(arr16).sum()) == 0, f"{d}/{name} overflowed float16!"
    np.save(f"{d}/{name}.npy", arr16)
    with open(f"{d}/{name}_names.json", "w") as fp:
        json.dump(NAMES, fp)
    np.save(f"{d}/{name}_feeds.npy", feeds_mask.astype(np.bool_))
    fin = np.isfinite(arr16)
    print(
        f"   saved {d}/{name}.npy {arr16.shape} | cov: "
        + ", ".join(f"{NAMES[j].replace('f5v2_','')}={fin[:, j].mean():.3f}" for j in range(len(NAMES))),
        flush=True,
    )


def ensure_symlinks(src_dir, dst_dir, skip_prefix):
    os.makedirs(dst_dir, exist_ok=True)
    if not os.path.isdir(src_dir):
        return
    for fn in os.listdir(src_dir):
        if fn.startswith(skip_prefix) or os.path.lexists(f"{dst_dir}/{fn}"):
            continue
        try:
            os.symlink(os.path.realpath(f"{src_dir}/{fn}"), f"{dst_dir}/{fn}")
        except OSError:
            break


def main():
    t0_ = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="f5v2")
    ap.add_argument("--cc", default=_default_cc(), help="source cache_causal root (for uk_c_feeds.npy)")
    ap.add_argument("--out_root", default="", help="output cache_causal root (defaults to --cc)")
    ap.add_argument("--tr_dir", default="train_lag5", help="train causal subdir with uk_c_feeds.npy (e.g. train_lag5 or all5)")
    ap.add_argument("--w", default=_default_w(), help="avito_work dir containing train_rand_feeds.npy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=6 if os.name == "nt" else 16, help="CPU torch threads (cap <=16 on 5090 alongside GPU jobs)")
    ap.add_argument("--p", type=float, default=0.02, help="thinned sensor share on train (matches gpu_f5w_caus.py)")
    ap.add_argument("--rgrid", type=int, default=1, help="1: randomized train feeds only for sparse train sensor grid")
    ap.add_argument("--lag_days", type=float, default=5.0, help="strict causal lag for train dense past")
    ap.add_argument("--val_tr_max_day", type=int, default=8, help="dense train cutoff for val/inval/gap14 (8-10d gap)")
    ap.add_argument("--test_tr_max_day", type=int, default=12, help="dense train cutoff for test (excl. shifted Sat d=13!)")
    ap.add_argument("--n_shards", type=int, default=4, help="item_id shards for train dense past (<2GB VRAM)")
    ap.add_argument("--chunk", type=int, default=3_000_000)
    ap.add_argument("--skip_vt", type=int, default=0)
    ap.add_argument("--skip_train", type=int, default=0)
    ap.add_argument("--max_train_feeds", type=int, default=0, help=">0: stratified smoke-test subset of train feeds")
    a = ap.parse_args()

    if a.threads > 0:
        torch.set_num_threads(a.threads)

    out_root = a.out_root if a.out_root else a.cc
    dev = a.device
    print(
        f"build_f5v2: name={a.name} dev={dev} threads={a.threads} cc={a.cc} out_root={out_root} "
        f"tr_dir={a.tr_dir} val_d<={a.val_tr_max_day} test_d<={a.test_tr_max_day} lag={a.lag_days}d",
        flush=True,
    )

    Str = Split("train")

    # =========================================================================
    # 1. VAL, GAP14/VAL, INVAL/VAL, TEST
    # =========================================================================
    if not a.skip_vt:
        Sv, St = Split("val"), Split("test")
        ts_tr_min = int(np.asarray(Str.col("ts")).min())
        ts_v_f = np.asarray(Sv.col("ts"), dtype=np.int64)
        ts_t_f = np.asarray(St.col("ts"), dtype=np.int64)
        ts0_all = min(ts_tr_min, int(ts_v_f.min()), int(ts_t_f.min()))
        assert int(ts_t_f.max()) - ts0_all < SH, "ts range exceeds SH!"

        c_item_v = np.asarray(Sv.col("c_item"), dtype=np.int64)
        c_item_t = np.asarray(St.col("c_item"), dtype=np.int64)
        f5_v = np.asarray(Sv.col("c_f")[:, 4], dtype=np.float32)
        f5_t = np.asarray(St.col("c_f")[:, 4], dtype=np.float32)
        ts_rv_rel = ts_v_f[Sv.feed_of_row()] - ts0_all
        ts_rt_rel = ts_t_f[St.feed_of_row()] - ts0_all

        uniq_vt = np.unique(np.concatenate([c_item_v[c_item_v > 0], c_item_t[c_item_t > 0]]))
        print(f"val rows={len(c_item_v):,}, test rows={len(c_item_t):,}, uniq_vt={len(uniq_vt):,} [{time.time() - t0_:.1f}s]", flush=True)

        st_v, st_t = scan_train_for_vt(Str, uniq_vt, a.val_tr_max_day, a.test_tr_max_day, dev, t0_)

        def map_dense(c_item, st):
            n = len(c_item)
            ok = c_item > 0
            idx = np.searchsorted(uniq_vt, c_item)
            has = np.zeros(n, dtype=np.bool_)
            has[ok] = st["last_ts"][idx[ok]] >= 0
            lf5 = np.full(n, np.nan, dtype=np.float32)
            ff5 = np.full(n, np.nan, dtype=np.float32)
            lts_rel = np.full(n, -1, dtype=np.int64)
            lf5[has] = st["last_f5"][idx[has]]
            ff5[has] = st["first_f5"][idx[has]]
            lts_rel[has] = st["last_ts"][idx[has]] - ts0_all
            return has, lf5, ff5, lts_rel

        v_tr = map_dense(c_item_v, st_v)
        t_tr = map_dense(c_item_t, st_t)

        # Sparse val+test sensors (Mode L for val & gap14, and test)
        sk_vt, sf_vt = build_sparse_index(
            np.concatenate([c_item_v, c_item_t]),
            np.concatenate([ts_rv_rel, ts_rt_rel]),
            np.concatenate([f5_v, f5_t]),
            dev,
        )
        arr_val_L = query_sparse_and_combine(c_item_v, ts_rv_rel, f5_v, sk_vt, sf_vt, *v_tr, dev)
        arr_test = query_sparse_and_combine(c_item_t, ts_rt_rel, f5_t, sk_vt, sf_vt, *t_tr, dev)
        del sk_vt, sf_vt

        # Sparse val-ONLY sensors (Mode P / Private-like for inval/val)
        sk_v, sf_v = build_sparse_index(c_item_v, ts_rv_rel, f5_v, dev)
        arr_val_P = query_sparse_and_combine(c_item_v, ts_rv_rel, f5_v, sk_v, sf_v, *v_tr, dev)
        del sk_v, sf_v, v_tr, t_tr, st_v, st_t, uniq_vt
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

        val_mask = np.ones(Sv.n, dtype=np.bool_)
        test_mask = np.ones(St.n, dtype=np.bool_)
        save_block(f"{out_root}/val", a.name, arr_val_L, val_mask)
        save_block(f"{out_root}/test", a.name, arr_test, test_mask)

        if os.path.normpath(out_root) == os.path.normpath(a.cc):
            ensure_symlinks(f"{out_root}/val", f"{out_root}/inval/val", a.name)
        save_block(f"{out_root}/inval/val", a.name, arr_val_P, val_mask)

        # gap14/val uses exact same train d<=8 cutoff + val+test sensors as val; never symlink non-gap14 val blocks!
        save_block(f"{out_root}/gap14/val", a.name, arr_val_L, val_mask)

        del arr_val_L, arr_val_P, arr_test
        print(f"val / gap14 / inval / test done in {time.time() - t0_:.1f}s", flush=True)

    if a.skip_train:
        return

    # =========================================================================
    # 2. TRAIN_LAG5 (strictly causal lag-5 dense past + rgrid sparse sensors)
    # =========================================================================
    ts_tr_f = np.asarray(Str.col("ts"), dtype=np.int64)
    ts0_tr = int(ts_tr_f.min())
    ts_tr_rel_f = ts_tr_f - ts0_tr
    assert int(ts_tr_rel_f.max()) < SH
    lag_sec = int(round(a.lag_days * DAY))

    mask = np.load(f"{a.cc}/{a.tr_dir}/uk_c_feeds.npy")
    if a.max_train_feeds > 0:
        qf_all = np.flatnonzero(mask)
        pick = qf_all[np.linspace(0, len(qf_all) - 1, min(a.max_train_feeds, len(qf_all)), dtype=int)]
        mask = np.zeros(Str.n, dtype=np.bool_)
        mask[pick] = True
    qf = np.flatnonzero(mask)
    rq, fq = rows_of(Str, qf)
    nq = len(rq)
    print(f"{a.tr_dir} queries: {len(qf):,} feeds, {nq:,} rows, lag={lag_sec}s [{time.time() - t0_:.1f}s]", flush=True)

    # Exact randomized sparse sensor grid matching gpu_f5w_caus.py --rgrid 1 --p 0.02
    if a.rgrid:
        rfl = np.load(f"{a.w}/train_rand_feeds.npy")
        G = np.flatnonzero(rfl & (np.random.default_rng(5).random(Str.n) < a.p / rfl.mean()))
    else:
        G = np.flatnonzero(np.random.default_rng(5).random(Str.n) < a.p)
    rs, fs_ = rows_of(Str, G)
    citem_tr = Str.col("c_item")
    cF_tr = Str.col("c_f")
    sk_g, sf_g = build_sparse_index(
        np.asarray(citem_tr[rs], dtype=np.int64),
        ts_tr_rel_f[fs_],
        np.ascontiguousarray(np.asarray(cF_tr[rs, 4], dtype=np.float32)),
        dev,
    )
    print(f"   sparse train grid G: {len(G):,} feeds, {len(sk_g):,} unique (item,ts) [{time.time() - t0_:.1f}s]", flush=True)
    del rs, fs_

    # Precompute strictly causal dense past (ts_obs < ts_q - lag_sec) via ONE contiguous pass + item_id sharding (<2GB VRAM!)
    q_item_all = np.asarray(citem_tr[rq], dtype=np.int64)
    q_ts_all = ts_tr_rel_f[fq]
    uniq_q = np.unique(q_item_all[q_item_all > 0])
    nu_q = len(uniq_q)

    tr_has = np.zeros(nq, dtype=np.bool_)
    tr_lf5 = np.full(nq, np.nan, dtype=np.float32)
    tr_ff5 = np.full(nq, np.nan, dtype=np.float32)
    tr_lts = np.full(nq, -1, dtype=np.int64)

    max_dense_ts_rel = int(q_ts_all.max()) - lag_sec if nq > 0 else -1
    n_sh = a.n_shards
    if max_dense_ts_rel > 0 and nu_q > 0:
        sh_i = [[] for _ in range(n_sh)]
        sh_t = [[] for _ in range(n_sh)]
        sh_f = [[] for _ in range(n_sh)]
        u_q_t = torch.from_numpy(uniq_q).to(dev)
        off_tr = Str.c_off
        M_tr = np.asarray(Str.M, dtype=np.int64)
        CHUNK = 250_000
        kept_tot = 0

        for f0 in range(0, Str.n, CHUNK):
            f1 = min(Str.n, f0 + CHUNK)
            ts_c = ts_tr_rel_f[f0:f1]
            if not (ts_c < max_dense_ts_rel).any():
                continue
            r0, r1 = int(off_tr[f0]), int(off_tr[f1])
            it_np = np.asarray(citem_tr[r0:r1], dtype=np.int64)
            f5_np = np.ascontiguousarray(np.asarray(cF_tr[r0:r1, 4], dtype=np.float32))
            ts_r_np = np.repeat(ts_c, M_tr[f0:f1])

            m_el = (ts_r_np < max_dense_ts_rel) & (it_np > 0)
            if not m_el.any():
                continue
            it_el = it_np[m_el]
            it_g = torch.from_numpy(it_el).to(dev)
            idx = torch.searchsorted(u_q_t, it_g)
            in_q = ((idx < nu_q) & (u_q_t[idx.clamp(max=nu_q - 1)] == it_g)).cpu().numpy()
            if not in_q.any():
                continue
            it_k = it_el[in_q]
            ts_k = ts_r_np[m_el][in_q]
            f5_k = f5_np[m_el][in_q]
            kept_tot += len(it_k)
            mod = it_k % n_sh
            for sh in range(n_sh):
                ms = mod == sh
                if ms.any():
                    sh_i[sh].append(it_k[ms])
                    sh_t[sh].append(ts_k[ms])
                    sh_f[sh].append(f5_k[ms])
            if (f0 // CHUNK) % 4 == 0:
                print(f"   train dense scan {f1:,}/{Str.n:,} feeds, kept={kept_tot:,} [{time.time() - t0_:.1f}s]", flush=True)

        del u_q_t
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

        for sh in range(n_sh):
            if not sh_i[sh]:
                continue
            di = np.concatenate(sh_i[sh]); sh_i[sh] = None
            dt = np.concatenate(sh_t[sh]); sh_t[sh] = None
            df = np.concatenate(sh_f[sh]); sh_f[sh] = None

            sk_d, sf_d = build_sparse_index(di, dt, df, dev)
            del di, dt, df
            Nd = len(sk_d)

            q_pos = np.flatnonzero((q_item_all > 0) & ((q_item_all % n_sh) == sh))
            for c0 in range(0, len(q_pos), a.chunk):
                qp = q_pos[c0 : c0 + a.chunk]
                qi = torch.from_numpy(np.ascontiguousarray(q_item_all[qp], dtype=np.int64)).to(dev)
                qt_cut = torch.from_numpy(np.ascontiguousarray(q_ts_all[qp] - lag_sec, dtype=np.int64)).to(dev)
                b0 = torch.searchsorted(sk_d, qi * SH, right=False)
                il = torch.searchsorted(sk_d, qi * SH + qt_cut.clamp(min=0), right=False) - 1
                il_c = il.clamp(min=0, max=max(Nd - 1, 0))
                b0_c = b0.clamp(max=max(Nd - 1, 0))
                ok = (qt_cut > 0) & (il >= b0) & (il < Nd) & ((sk_d[il_c] // SH) == qi)
                ok_np = ok.cpu().numpy()
                if ok_np.any():
                    qp_ok = qp[ok_np]
                    tr_has[qp_ok] = True
                    tr_lf5[qp_ok] = sf_d[il_c[ok]].cpu().numpy()
                    tr_ff5[qp_ok] = sf_d[b0_c[ok]].cpu().numpy()
                    tr_lts[qp_ok] = (sk_d[il_c[ok]] % SH).cpu().numpy()
            del sk_d, sf_d
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"   shard {sh + 1}/{n_sh} done, cum has_tr={tr_has.mean():.3f} [{time.time() - t0_:.1f}s]", flush=True)

    # Assemble final float16 train_lag5 memmap chunk by chunk
    tr_dir = f"{out_root}/{a.tr_dir}"
    os.makedirs(tr_dir, exist_ok=True)
    out_mm = np.lib.format.open_memmap(f"{tr_dir}/{a.name}.npy", mode="w+", dtype=np.float16, shape=(nq, len(NAMES)))
    fin_cnt = np.zeros(len(NAMES), dtype=np.int64)
    for s0 in range(0, nq, a.chunk):
        s1 = min(nq, s0 + a.chunk)
        r_ = rq[s0:s1]
        qf5_c = np.ascontiguousarray(np.asarray(cF_tr[r_, 4], dtype=np.float32))
        blk = query_sparse_and_combine(
            q_item_all[s0:s1], q_ts_all[s0:s1], qf5_c,
            sk_g, sf_g,
            tr_has[s0:s1], tr_lf5[s0:s1], tr_ff5[s0:s1], tr_lts[s0:s1],
            dev,
        )
        assert int(np.isinf(blk).sum()) == 0
        blk16 = blk.astype(np.float16)
        assert int(np.isinf(blk16).sum()) == 0
        out_mm[s0:s1] = blk16
        fin_cnt += np.isfinite(blk16).sum(axis=0)
        if (s0 // a.chunk) % 5 == 0:
            print(f"   {a.tr_dir} write {s1:,}/{nq:,} [{time.time() - t0_:.1f}s]", flush=True)
    out_mm.flush()
    del out_mm
    with open(f"{tr_dir}/{a.name}_names.json", "w") as fp:
        json.dump(NAMES, fp)
    np.save(f"{tr_dir}/{a.name}_feeds.npy", mask.astype(np.bool_))
    print(
        f"   saved {tr_dir}/{a.name}.npy ({nq}, {len(NAMES)}) | cov: "
        + ", ".join(f"{NAMES[j].replace('f5v2_','')}={fin_cnt[j] / max(nq, 1):.3f}" for j in range(len(NAMES)))
        + f" | total {time.time() - t0_:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
