"""GPU/CPU production builder for the verified zero-shift `v3kn` causal block (12 float16 columns).

Satisfies all Phase-3 verified guardrails:
  - Excludes shifting/redundant f5_fut_pdm3 (12 razor-clean zero-shift cols, 0 CAUS_DROP collisions).
  - Constant physical scaling so every col has caus_stats signed_log1p sd in [0.08, 0.29] >> 0.05 floor.
  - Pool-moment-normalized v3kn_limp (exact 1.0000 identity on val/test d=5..13; eliminates d=0..6/d=0..4 volume shift).
  - Pool-internal affine-normalized v3kn_vt_f4 (eliminates train-vs-val raw f4 variance drift, r=1.0000 within every split).
  - 100% strictly causal train_lag5 kNN (ZERO future-day touch, ZERO target labels):
      * dev (d >= 11): strictly past train d=0..6 (>=4..7d lag, 7 active days, 147.6M rows)
      * s1 late (5 <= d <= 9): strictly past train d=0..4 (strictly ts < ts0+5d <= t_F, 5 active days, 112.4M rows)
      * s1 early (d <= 4): NaN on dense/train-kNN cols (matches uk_c/oc_c/fs_c/tm_c/f5v2), 100% finite on live vt_kn!
  - All 5 splits built in a single run (~2 min on RTX 5090 GPU, <4 GB VRAM):
      {out_root}/val/{name}.npy          [val rows, 12]
      {out_root}/gap14/val/{name}.npy    [val rows, 12]   (strictly d<=8 archive: d=0..6 kNN + d<=8 f1/f3)
      {out_root}/inval/val/{name}.npy    [val rows, 12]   (strictly val-only live catalog, zero test touch)
      {out_root}/test/{name}.npy         [test rows, 12]  (d=5..13 kNN, val+test live catalog, d<=12 f1/f3 excl. Sat d=13!)
      {out_root}/{tr_dir}/{name}.npy     [uk_c_feeds, 12] (strict causal d=0..6 / d=0..4 kNN, 3.4M live catalog, < t_F - 5d f1/f3)

12 verified zero-shift columns:
  0.  v3kn_cos1_gap     : 10*(1 - kn_cos1)        train 128d embedding kNN (j != i, 0 target labels)
  1.  v3kn_cos32_gap    : 10*(1 - kn_cos_mean)    mean cosine gap to top-32 train neighbors
  2.  v3kn_n90          : frac(cos > 0.90)        near-clone density in top-32 train neighbors
  3.  v3kn_lpos_c       : 2*(kn_lpos - 4.0)       weighted neighbor mean log1p(c_pos), centered & scaled
  4.  v3kn_top15_x10    : 10*kn_top15             weighted neighbor frac(c_pos < 15) x 10
  5.  v3kn_limp         : rate-norm kn_limp       weighted neighbor log1p(imp * CANON_ROWS / pool_rows)
  6.  v3kn_vt_cos1_gap  : 10*(1 - vt_cos1)        live catalog (~3.40M items, j != i, 0 train staleness!)
  7.  v3kn_vt_cos32_gap : 10*(1 - vt_cos_mean)    mean cosine gap to top-32 live catalog clones
  8.  v3kn_vt_n90       : frac(cos > 0.90)        live catalog near-clone density
  9.  v3kn_vt_f4        : weighted mean f4 (age)  average age of top-32 live catalog semantic clones
  10. v3kn_f1_tr        : dense-train item mean(f1) (val/inval/gap14 d<=8; test d<=12; train < t_F - 5d)
  11. v3kn_f3_tr        : dense-train item mean(f3)

Usage on RTX 5090 server (~2 min total, <4 GB VRAM):
  python build_kn_f13_v3.py
  CAUS_EXTRA=f5r,f5v2,symvt,symcand,v3kn python src/caus_stats.py

Usage for local CPU verification (strictly read-only on ., 0 VRAM):
  python build_kn_f13_v3.py --device cpu --threads 6 --out_root <tmp_dir> --rgrid 0 --max_val_feeds 250 --max_test_feeds 250 --max_train_feeds 800
"""
import os
import sys
import json
import time
import argparse
import numpy as np
import torch
from numba import njit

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

SH = 1 << 22
DAY = 86400
# Exact log1p(imp)-weighted moments of the canonical train d=5..13 pool (7 active days, 14.47M items, 0 target/val/test touch):
# Moment-matching every train kNN pool to these two constants is exact 1.0000 identity on val/test (d=5..13)
# while eliminating window-length/gap shift on train_lag5 dev (d=0..6) and s1_late (d=0..4)!
CANON_LIMP_MU = 2.10792
CANON_LIMP_SD = 0.93209
# Canonical live-catalog f4 target moments (pool-internal standardization eliminates train-vs-val raw f4 std drift):
CANON_VTF4_MU = 0.50600
CANON_VTF4_SD = 0.27450
NAMES = [
    "v3kn_cos1_gap",
    "v3kn_cos32_gap",
    "v3kn_n90",
    "v3kn_lpos_c",
    "v3kn_top15_x10",
    "v3kn_limp",
    "v3kn_vt_cos1_gap",
    "v3kn_vt_cos32_gap",
    "v3kn_vt_n90",
    "v3kn_vt_f4",
    "v3kn_f1_tr",
    "v3kn_f3_tr",
]


def _default_cc():
    for p in (os.environ.get("AVITO_CAUS", ""), "./cache_causal", "./cache_causal"):
        if p and os.path.isdir(p):
            return p
    return "./cache_causal"


def _default_w():
    for p in (os.environ.get("W", ""), "./work_local/avito_work", "./work_local/avito_work", "./work"):
        if p and os.path.isdir(p):
            return p
    return "./work_local/avito_work"


def day_off_arr(ts, day0=None):
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // DAY
    return d - (int(d.min()) if day0 is None else int(day0))


def rows_of(S, feeds):
    m = np.asarray(S.M, dtype=np.int64)[feeds]
    n = int(m.sum())
    st = np.concatenate([[0], np.cumsum(m)])
    rq = np.repeat(S.c_off[feeds], m) + (np.arange(n, dtype=np.int64) - np.repeat(st[:-1], m))
    fq = np.repeat(feeds, m)
    return rq, fq


def gather_emb_i8(S, rows):
    """Sequential chunked read of int8 embeddings for arbitrary row indices."""
    em = S.emb()
    u, inv = np.unique(rows, return_inverse=True)
    out = np.empty((len(u), 128), dtype=np.int8)
    CH = 4_000_000
    for a in range(0, em.shape[0], CH):
        lo, hi = np.searchsorted(u, [a, a + CH])
        if hi > lo:
            out[lo:hi] = np.asarray(em[a:a + CH])[u[lo:hi] - a]
    return out[inv]


def prep_unique_queries(S, rq):
    """Extract unique items, category, int8 embeddings, and inverse row mapping for query rows `rq`."""
    it = np.asarray(S.col("c_item")[rq], dtype=np.int64)
    ct = np.asarray(S.col("c_cat")[rq], dtype=np.int64)
    eb = np.asarray(S.col("c_emb")[rq], dtype=np.int64)
    u, first, inv = np.unique(it, return_index=True, return_inverse=True)
    uc = ct[first]
    ue = eb[first]
    ok = (u > 0) & (ue >= 0)
    E_i8 = np.zeros((len(u), 128), dtype=np.int8)
    if ok.any():
        E_i8[ok] = gather_emb_i8(S, ue[ok])
    return dict(u=u, uc=uc, ok=ok, E_i8=E_i8, inv=inv)


@njit
def _acc_train_pool(it, pos, cat, emb, imp, lpos_s, top15_s, icat, iemb):
    for r in range(len(it)):
        i = it[r]
        if i <= 0:
            continue
        imp[i] += 1
        p = pos[r]
        if p < 0:
            p = 0
        elif p > 300:
            p = 300
        lpos_s[i] += np.log1p(float(p))
        if p < 15:
            top15_s[i] += 1.0
        icat[i] = cat[r]
        iemb[i] = emb[r]


def build_train_knn_pool(Str, d_lo, d_hi, min_imp=2, excl_feeds_mask=None, t0_=0.0):
    """Build unlabeled train kNN pool (c_emb & c_pos only, sorted by (cat, item_id), rate-normalized limp)."""
    M = np.asarray(Str.M, dtype=np.int64)
    doff = day_off_arr(Str.col("ts")).astype(np.int8)
    off = Str.c_off
    c_item = Str.col("c_item")
    c_pos = Str.col("c_pos")
    c_cat = Str.col("c_cat")
    c_emb = Str.col("c_emb")
    NI = int(np.asarray(c_item).max()) + 1
    imp = np.zeros(NI, dtype=np.int32)
    lpos_s = np.zeros(NI, dtype=np.float64)
    top15_s = np.zeros(NI, dtype=np.float64)
    icat = np.zeros(NI, dtype=np.int8)
    iemb = np.full(NI, -1, dtype=np.int32)
    pool_rows = 0

    for f0 in range(0, Str.n, 300_000):
        f1 = min(Str.n, f0 + 300_000)
        m_f = (doff[f0:f1] >= d_lo) & (doff[f0:f1] <= d_hi)
        if excl_feeds_mask is not None:
            m_f &= ~excl_feeds_mask[f0:f1]
        if not m_f.any():
            continue
        r0, r1 = int(off[f0]), int(off[f1])
        loc = np.flatnonzero(np.repeat(m_f, M[f0:f1]))
        pool_rows += len(loc)
        _acc_train_pool(
            np.asarray(c_item[r0:r1], dtype=np.int64)[loc],
            np.asarray(c_pos[r0:r1], dtype=np.int16)[loc],
            np.asarray(c_cat[r0:r1], dtype=np.int8)[loc],
            np.asarray(c_emb[r0:r1], dtype=np.int32)[loc],
            imp, lpos_s, top15_s, icat, iemb,
        )

    ids = np.flatnonzero((imp >= min_imp) & (iemb >= 0))
    cat_p = icat[ids].astype(np.int64)
    emb_p = iemb[ids].astype(np.int64)
    im = imp[ids].astype(np.float32)
    l_raw = np.log1p(im).astype(np.float64)
    w_p = l_raw / max(float(l_raw.sum()), 1.0)
    w_mu = float((w_p * l_raw).sum())
    w_sd = float(np.sqrt(max(float((w_p * (l_raw - w_mu) ** 2).sum()), 1e-12)))
    limp_norm = ((l_raw - w_mu) * (CANON_LIMP_SD / w_sd) + CANON_LIMP_MU).astype(np.float32)
    # V: [lpos, top15, moment_norm_limp, raw_limp_weight]
    V = np.column_stack([
        (lpos_s[ids] / im).astype(np.float32),
        (top15_s[ids] / im).astype(np.float32),
        limp_norm,
        l_raw.astype(np.float32),
    ])
    o = np.lexsort((ids, cat_p))
    ids, cat_p, emb_p, V = ids[o], cat_p[o], emb_p[o], V[o]
    E_i8 = gather_emb_i8(Str, emb_p)
    print(
        f"   train kNN pool d={d_lo}..{d_hi}: {len(ids):,} items, rows={pool_rows:,} "
        f"(w_mu={w_mu:.4f}->{CANON_LIMP_MU:.4f}, w_sd={w_sd:.4f}->{CANON_LIMP_SD:.4f}, {E_i8.nbytes / 1e9:.2f}GB int8) [{time.time() - t0_:.1f}s]",
        flush=True,
    )
    return ids, cat_p, E_i8, V


def build_live_vt_pool(sources, t0_=0.0):
    """Build live semantic-clone catalog from list of (Split, rows_or_None) tuples.
    Returns (ids, cat_p, E_i8, V=[f4_mean, limp])."""
    its, cts, f4s, ebs, srcs = [], [], [], [], []
    for si, (S, rq) in enumerate(sources):
        if rq is None:
            it = np.asarray(S.col("c_item"), dtype=np.int64)
            ct = np.asarray(S.col("c_cat"), dtype=np.int64)
            f4 = np.asarray(S.col("c_f")[:, 3], dtype=np.float32)
            eb = np.asarray(S.col("c_emb"), dtype=np.int64)
        else:
            it = np.asarray(S.col("c_item")[rq], dtype=np.int64)
            ct = np.asarray(S.col("c_cat")[rq], dtype=np.int64)
            f4 = np.asarray(S.col("c_f")[rq, 3], dtype=np.float32)
            eb = np.asarray(S.col("c_emb")[rq], dtype=np.int64)
        m = (it > 0) & (eb >= 0)
        its.append(it[m]); cts.append(ct[m]); f4s.append(f4[m]); ebs.append(eb[m])
        srcs.append(np.full(int(m.sum()), si, dtype=np.int8))

    s_it = np.concatenate(its); s_ct = np.concatenate(cts); s_f4 = np.concatenate(f4s)
    s_eb = np.concatenate(ebs); s_src = np.concatenate(srcs)
    del its, cts, f4s, ebs, srcs

    o = np.argsort(s_it, kind="stable")
    s_it, s_ct, s_f4, s_eb, s_src = s_it[o], s_ct[o], s_f4[o], s_eb[o], s_src[o]
    st = np.flatnonzero(np.r_[True, s_it[1:] != s_it[:-1]])
    ids = s_it[st]; cat_p = s_ct[st]; eb_p = s_eb[st]; src_p = s_src[st]
    cnt = np.diff(np.r_[st, len(s_it)]).astype(np.float32)
    f4_mean = (np.add.reduceat(s_f4.astype(np.float64), st) / cnt).astype(np.float64)
    l_cnt = np.log1p(cnt).astype(np.float64)
    w_f4 = l_cnt / max(float(l_cnt.sum()), 1.0)
    f4_mu = float((w_f4 * f4_mean).sum())
    f4_sd = float(np.sqrt(max(float((w_f4 * (f4_mean - f4_mu) ** 2).sum()), 1e-12)))
    f4_norm = ((f4_mean - f4_mu) * (CANON_VTF4_SD / f4_sd) + CANON_VTF4_MU).astype(np.float32)
    V = np.column_stack([f4_norm, l_cnt.astype(np.float32)])

    o2 = np.lexsort((ids, cat_p))
    ids, cat_p, eb_p, src_p, V = ids[o2], cat_p[o2], eb_p[o2], src_p[o2], V[o2]
    E_i8 = np.empty((len(ids), 128), dtype=np.int8)
    for si, (S, _) in enumerate(sources):
        ms = src_p == si
        if ms.any():
            E_i8[ms] = gather_emb_i8(S, eb_p[ms])
    print(f"   live catalog pool: {len(ids):,} unique items ({E_i8.nbytes / 1e9:.2f}GB int8) [{time.time() - t0_:.1f}s]", flush=True)
    return ids, cat_p, E_i8, V


def query_knn_pool(Q_list, ids, cat_p, E_i8, V_p, mode, dev, k=32, temp=0.04, cells_gpu=2.5e8, cells_cpu=6.0e7):
    """Exact per-category 128d cosine kNN excluding self item (j != i).
    mode == 'train': V_p=[lpos, top15, rate_norm_limp, raw_limp] -> 6 scaled cols:
        [10*(1-cos1), 10*(1-cos_mean), n90, 2*(lpos-4.0), 10*top15, rate_norm_limp]
    mode == 'vt':    V_p=[f4_mean, limp] -> 4 scaled cols:
        [10*(1-cos1), 10*(1-cos_mean), n90, vt_f4]
    """
    is_cuda = dev.startswith("cuda")
    nc = 6 if mode == "train" else 4
    outs = [np.full((len(Q["u"]), nc), np.nan, dtype=np.float32) for Q in Q_list]
    cstart = np.searchsorted(cat_p, np.arange(65))
    cells = cells_gpu if is_cuda else cells_cpu

    for c in range(64):
        a, b = int(cstart[c]), int(cstart[c + 1])
        if b - a < 2:
            continue
        qis = [np.flatnonzero(Q["ok"] & (Q["uc"] == c)) for Q in Q_list]
        if sum(len(x) for x in qis) == 0:
            continue

        P_f = torch.from_numpy(E_i8[a:b]).to(dev, non_blocking=is_cuda).float()
        P_f = torch.nn.functional.normalize(P_f, dim=1)
        P = P_f.half() if is_cuda else P_f
        del P_f
        Vc = torch.from_numpy(V_p[a:b]).to(dev, non_blocking=is_cuda)
        ids_c = ids[a:b]
        kk = min(k, b - a - 1)
        step = max(32, min(4096 if is_cuda else 1024, int(cells // max(b - a, 1))))

        for qi_idx, (Q, qi) in enumerate(zip(Q_list, qis)):
            if len(qi) == 0:
                continue
            u = Q["u"]
            E_q_i8 = Q["E_i8"]
            out = outs[qi_idx]
            for s in range(0, len(qi), step):
                j = qi[s:s + step]
                Qt_f = torch.from_numpy(E_q_i8[j]).to(dev, non_blocking=is_cuda).float()
                Qt_f = torch.nn.functional.normalize(Qt_f, dim=1)
                Qt = Qt_f.half() if is_cuda else Qt_f
                del Qt_f
                sim = Qt @ P.T
                pos_self = np.searchsorted(ids_c, u[j])
                hit = (pos_self < len(ids_c)) & (ids_c[np.minimum(pos_self, len(ids_c) - 1)] == u[j])
                if hit.any():
                    hi_t = torch.from_numpy(np.flatnonzero(hit)).to(dev)
                    ps_t = torch.from_numpy(pos_self[hit]).to(dev)
                    sim[hi_t, ps_t] = -2.0
                cs, ix = sim.topk(kk, dim=1)
                cs = cs.float()
                nb = Vc[ix]
                if mode == "train":
                    w = torch.softmax(cs / temp, dim=1) * nb[..., 3].clamp(min=0.05)
                    w = w / w.sum(1, keepdim=True).clamp(min=1e-9)
                    wa = (w[..., None] * nb[..., :3]).sum(1)
                    res = torch.stack([
                        10.0 * (1.0 - cs[:, 0]).clamp(min=0.0),
                        10.0 * (1.0 - cs.mean(1)).clamp(min=0.0),
                        (cs > 0.90).float().mean(1),
                        2.0 * (wa[:, 0] - 4.0),
                        10.0 * wa[:, 1],
                        wa[:, 2],
                    ], dim=1)
                else:
                    w = torch.softmax(cs / temp, dim=1) * nb[..., 1].clamp(min=0.05)
                    w = w / w.sum(1, keepdim=True).clamp(min=1e-9)
                    vt_f4 = (w * nb[..., 0]).sum(1)
                    res = torch.stack([
                        10.0 * (1.0 - cs[:, 0]).clamp(min=0.0),
                        10.0 * (1.0 - cs.mean(1)).clamp(min=0.0),
                        (cs > 0.90).float().mean(1),
                        vt_f4,
                    ], dim=1)
                out[j] = res.cpu().numpy()
        del P, Vc
        if is_cuda:
            torch.cuda.empty_cache()

    return [out[Q["inv"]] for Q, out in zip(Q_list, outs)]


@njit
def _acc_f13(ui, day, f1, f3, dmax, cnt, s1, s3):
    for r in range(len(ui)):
        if day[r] <= dmax:
            u = ui[r]
            cnt[u] += 1
            s1[u] += f1[r]
            s3[u] += f3[r]


def scan_train_f13_for_vt(Str, uniq_vt, val_max_day, test_max_day, dev, t0_):
    """Single contiguous scan over train days 0..max_d for item mean(f1) and mean(f3)."""
    nu = len(uniq_vt)
    u_t = torch.from_numpy(np.ascontiguousarray(uniq_vt, dtype=np.int64)).to(dev)
    tr_doff = day_off_arr(Str.col("ts")).astype(np.int64)
    max_d = max(val_max_day, test_max_day)

    c_v = np.zeros(nu, dtype=np.int32); s1_v = np.zeros(nu, dtype=np.float64); s3_v = np.zeros(nu, dtype=np.float64)
    c_t = np.zeros(nu, dtype=np.int32); s1_t = np.zeros(nu, dtype=np.float64); s3_t = np.zeros(nu, dtype=np.float64)

    c_item = Str.col("c_item"); c_f = Str.col("c_f"); off = Str.c_off; M = np.asarray(Str.M, dtype=np.int64)
    CHUNK = 250_000
    for f0 in range(0, Str.n, CHUNK):
        f1_ = min(Str.n, f0 + CHUNK)
        dc = tr_doff[f0:f1_]
        if not (dc <= max_d).any():
            continue
        r0, r1 = int(off[f0]), int(off[f1_])
        it_np = np.asarray(c_item[r0:r1], dtype=np.int64)
        dr = np.repeat(dc, M[f0:f1_])
        keep = (dr <= max_d) & (it_np > 0)
        if not keep.any():
            continue
        it_k = it_np[keep]
        it_g = torch.from_numpy(it_k).to(dev)
        idx = torch.searchsorted(u_t, it_g)
        ok = ((idx < nu) & (u_t[idx.clamp(max=nu - 1)] == it_g)).cpu().numpy()
        if not ok.any():
            continue
        loc = np.flatnonzero(keep)[ok]
        ui_k = idx.cpu().numpy()[ok].astype(np.int64)
        d_k = dr[loc]
        F_k = np.asarray(c_f[r0 + loc], dtype=np.float32)
        f1_k = np.ascontiguousarray(F_k[:, 0])
        f3_k = np.ascontiguousarray(F_k[:, 2])
        _acc_f13(ui_k, d_k, f1_k, f3_k, val_max_day, c_v, s1_v, s3_v)
        _acc_f13(ui_k, d_k, f1_k, f3_k, test_max_day, c_t, s1_t, s3_t)
        if (f0 // CHUNK) % 4 == 0:
            print(f"   vt f1/f3 dense scan {f1_:,}/{Str.n:,} feeds [{time.time() - t0_:.1f}s]", flush=True)

    def finalize(c, s1, s3):
        h = c > 0
        cs = np.maximum(c, 1)
        m1 = np.where(h, s1 / cs, np.nan).astype(np.float32)
        m3 = np.where(h, s3 / cs, np.nan).astype(np.float32)
        return m1, m3

    return finalize(c_v, s1_v, s3_v), finalize(c_t, s1_t, s3_t)


def save_block(d, name, arr, feeds_mask):
    os.makedirs(d, exist_ok=True)
    assert int(np.isinf(arr).sum()) == 0, f"{d}/{name} has Inf!"
    arr16 = arr.astype(np.float16)
    assert int(np.isinf(arr16).sum()) == 0, f"{d}/{name} overflowed float16!"
    np.save(f"{d}/{name}.npy", arr16)
    with open(f"{d}/{name}_names.json", "w", newline="\n") as fp:
        json.dump(NAMES, fp)
    np.save(f"{d}/{name}_feeds.npy", feeds_mask.astype(np.bool_))
    fin = np.isfinite(arr16)
    print(
        f"   saved {d}/{name}.npy {arr16.shape} | cov: "
        + ", ".join(f"{NAMES[j].replace('v3kn_','')}={fin[:, j].mean():.3f}" for j in range(len(NAMES))),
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
    ap.add_argument("--name", default="v3kn")
    ap.add_argument("--cc", default=_default_cc())
    ap.add_argument("--out_root", default="")
    ap.add_argument("--tr_dir", default="train_lag5")
    ap.add_argument("--w", default=_default_w())
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=6 if os.name == "nt" else 16)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--min_imp", type=int, default=2)
    ap.add_argument("--rgrid", type=int, default=1, help="1: randomized train feeds for live vt catalog")
    ap.add_argument("--lag_days", type=float, default=5.0)
    ap.add_argument("--val_tr_max_day", type=int, default=8)
    ap.add_argument("--test_tr_max_day", type=int, default=12)
    ap.add_argument("--n_shards", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=3_000_000)
    ap.add_argument("--skip_vt", type=int, default=0)
    ap.add_argument("--skip_train", type=int, default=0)
    ap.add_argument("--max_val_feeds", type=int, default=0, help=">0: smoke subset of val feeds")
    ap.add_argument("--max_test_feeds", type=int, default=0, help=">0: smoke subset of test feeds")
    ap.add_argument("--max_train_feeds", type=int, default=0, help=">0: stratified smoke subset of train_lag5 feeds")
    a = ap.parse_args()

    if a.threads > 0:
        torch.set_num_threads(a.threads)

    out_root = a.out_root if a.out_root else a.cc
    dev = a.device
    print(
        f"build_kn_f13_v3: name={a.name} ({len(NAMES)} cols) dev={dev} threads={a.threads} "
        f"cc={a.cc} out_root={out_root} tr_dir={a.tr_dir} rgrid={a.rgrid}",
        flush=True,
    )

    Str, Sv, St = Split("train"), Split("val"), Split("test")
    target_vt_rows = int(Sv.c_off[-1]) + int(St.c_off[-1])

    # Pre-load query handles for val/test AND train_lag5 so d=0..6 pool is built ONCE for both gap14/val & train_lag5!
    Qv = Qt = None
    val_mask = test_mask = rv = rt = None
    if not a.skip_vt:
        if a.max_val_feeds > 0:
            vf = np.linspace(0, Sv.n - 1, min(a.max_val_feeds, Sv.n), dtype=np.int64)
            val_mask = np.zeros(Sv.n, dtype=np.bool_); val_mask[vf] = True
            rv, _ = rows_of(Sv, vf)
        else:
            val_mask = np.ones(Sv.n, dtype=np.bool_)
            rv = np.arange(int(Sv.c_off[-1]), dtype=np.int64)

        if a.max_test_feeds > 0:
            tf = np.linspace(0, St.n - 1, min(a.max_test_feeds, St.n), dtype=np.int64)
            test_mask = np.zeros(St.n, dtype=np.bool_); test_mask[tf] = True
            rt, _ = rows_of(St, tf)
        else:
            test_mask = np.ones(St.n, dtype=np.bool_)
            rt = np.arange(int(St.c_off[-1]), dtype=np.int64)

        Qv = prep_unique_queries(Sv, rv)
        Qt = prep_unique_queries(St, rt)
        print(f"vt queries: val_rows={len(rv):,} (u={len(Qv['u']):,}), test_rows={len(rt):,} (u={len(Qt['u']):,}) [{time.time() - t0_:.1f}s]", flush=True)

    # Prepare train_lag5 queries early so we can share the d=0..6 pool with gap14/val!
    mask_tr = qf = rq = fq = is_dev_row = is_s1_late_row = Qtr_dev = Qtr_s1l = Qtr_all = None
    ts_tr_f = ts0_tr = ts_tr_rel_f = doff_tr = None
    if not a.skip_train:
        ts_tr_f = np.asarray(Str.col("ts"), dtype=np.int64)
        ts0_tr = int(ts_tr_f.min())
        ts_tr_rel_f = ts_tr_f - ts0_tr
        assert int(ts_tr_rel_f.max()) < SH
        doff_tr = day_off_arr(ts_tr_f).astype(np.int8)

        mask_tr = np.load(f"{a.cc}/{a.tr_dir}/uk_c_feeds.npy").astype(np.bool_)
        if a.max_train_feeds > 0:
            qf_all = np.flatnonzero(mask_tr)
            pick = qf_all[np.linspace(0, len(qf_all) - 1, min(a.max_train_feeds, len(qf_all)), dtype=int)]
            mask_tr = np.zeros(Str.n, dtype=np.bool_)
            mask_tr[pick] = True
        qf = np.flatnonzero(mask_tr)
        rq, fq = rows_of(Str, qf)
        d_q = doff_tr[fq]
        is_dev_row = d_q >= 11
        is_s1_late_row = (d_q >= 5) & (d_q < 11)
        Qtr_all = prep_unique_queries(Str, rq)
        Qtr_dev = prep_unique_queries(Str, rq[is_dev_row]) if is_dev_row.any() else None
        Qtr_s1l = prep_unique_queries(Str, rq[is_s1_late_row]) if is_s1_late_row.any() else None
        print(
            f"{a.tr_dir} queries: {len(qf):,} feeds, {len(rq):,} rows "
            f"(dev={is_dev_row.mean():.3f}, s1_d5..9={is_s1_late_row.mean():.3f}, s1_d0..4={(d_q<5).mean():.3f}) [{time.time() - t0_:.1f}s]",
            flush=True,
        )

    # =========================================================================
    # 1. SHARED d=0..6 POOL (gap14/val + train_lag5 dev d>=11) & d=0..4 POOL (train_lag5 s1 d=5..9)
    # =========================================================================
    kn_g14 = None
    kn_tr_all = np.full((len(rq), 6), np.nan, dtype=np.float32) if not a.skip_train else None

    if (not a.skip_vt) or (Qtr_dev is not None):
        # Strictly past unlabeled train d=0..6 pool (ts < ts0+7d; dev queries have ts >= ts0+11d -> >=4..7d causal lag!)
        p06 = build_train_knn_pool(Str, 0, 6, min_imp=a.min_imp, excl_feeds_mask=None, t0_=t0_)
        ql = []
        if not a.skip_vt:
            ql.append(Qv)
        if Qtr_dev is not None:
            ql.append(Qtr_dev)
        outs06 = query_knn_pool(ql, *p06, mode="train", dev=dev, k=a.k)
        del p06
        idx_o = 0
        if not a.skip_vt:
            kn_g14 = outs06[idx_o]; idx_o += 1
        if Qtr_dev is not None:
            kn_tr_all[is_dev_row] = outs06[idx_o]
            del Qtr_dev
        del outs06
        print(f"   shared d=0..6 kNN done [{time.time() - t0_:.1f}s]", flush=True)

    if Qtr_s1l is not None:
        # Strictly past unlabeled train d=0..4 pool (ts < ts0+5d; s1_late queries have ts >= ts0+5d -> ZERO overlap/future touch!)
        p04 = build_train_knn_pool(Str, 0, 4, min_imp=a.min_imp, excl_feeds_mask=None, t0_=t0_)
        (kn_s1l,) = query_knn_pool([Qtr_s1l], *p04, mode="train", dev=dev, k=a.k)
        del p04, Qtr_s1l
        kn_tr_all[is_s1_late_row] = kn_s1l
        del kn_s1l
        print(f"   strict causal d=0..4 kNN for s1 d=5..9 done [{time.time() - t0_:.1f}s]", flush=True)

    # =========================================================================
    # 2. VAL, GAP14/VAL, INVAL/VAL, TEST
    # =========================================================================
    if not a.skip_vt:
        p513 = build_train_knn_pool(Str, 5, 13, min_imp=a.min_imp, t0_=t0_)
        kn_v, kn_t = query_knn_pool([Qv, Qt], *p513, mode="train", dev=dev, k=a.k)
        del p513
        print(f"   train d=5..13 kNN for val+test done [{time.time() - t0_:.1f}s]", flush=True)

        # Live val+test catalog (3.40M items) for val, test, gap14/val; val-only catalog for inval/val
        pvt = build_live_vt_pool([(Sv, None), (St, None)], t0_=t0_)
        vt_vL, vt_t = query_knn_pool([Qv, Qt], *pvt, mode="vt", dev=dev, k=a.k)
        del pvt

        pv_only = build_live_vt_pool([(Sv, None)], t0_=t0_)
        (vt_vP,) = query_knn_pool([Qv], *pv_only, mode="vt", dev=dev, k=a.k)
        del pv_only, Qv, Qt

        # Dense-train item mean(f1), mean(f3) (d<=8 for val/inval/gap14; d<=12 excl. Sat d=13 for test!)
        c_item_v = np.asarray(Sv.col("c_item")[rv], dtype=np.int64)
        c_item_t = np.asarray(St.col("c_item")[rt], dtype=np.int64)
        uniq_vt = np.unique(np.concatenate([c_item_v[c_item_v > 0], c_item_t[c_item_t > 0]]))
        (m1_v, m3_v), (m1_t, m3_t) = scan_train_f13_for_vt(Str, uniq_vt, a.val_tr_max_day, a.test_tr_max_day, dev, t0_)

        def map_f13(c_it, m1, m3):
            ok = c_it > 0
            idx = np.searchsorted(uniq_vt, c_it)
            o1 = np.full(len(c_it), np.nan, dtype=np.float32)
            o3 = np.full(len(c_it), np.nan, dtype=np.float32)
            o1[ok] = m1[idx[ok]]
            o3[ok] = m3[idx[ok]]
            return o1[:, None], o3[:, None]

        f1_v, f3_v = map_f13(c_item_v, m1_v, m3_v)
        f1_t, f3_t = map_f13(c_item_t, m1_t, m3_t)
        del uniq_vt, m1_v, m3_v, m1_t, m3_t

        arr_val_L = np.hstack([kn_v, vt_vL, f1_v, f3_v])
        arr_val_P = np.hstack([kn_v, vt_vP, f1_v, f3_v])
        arr_gap14 = np.hstack([kn_g14, vt_vL, f1_v, f3_v])
        arr_test = np.hstack([kn_t, vt_t, f1_t, f3_t])

        save_block(f"{out_root}/val", a.name, arr_val_L, val_mask)
        save_block(f"{out_root}/test", a.name, arr_test, test_mask)
        if os.path.normpath(out_root) == os.path.normpath(a.cc):
            ensure_symlinks(f"{out_root}/val", f"{out_root}/inval/val", a.name)
        save_block(f"{out_root}/inval/val", a.name, arr_val_P, val_mask)
        save_block(f"{out_root}/gap14/val", a.name, arr_gap14, val_mask)
        del arr_val_L, arr_val_P, arr_gap14, arr_test, kn_v, kn_t, kn_g14, vt_vL, vt_vP, vt_t
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()
        print(f"val / gap14 / inval / test done in {time.time() - t0_:.1f}s", flush=True)

    if a.skip_train:
        return

    # =========================================================================
    # 3. TRAIN_LAG5 LIVE CATALOG (vt_kn) + STRICT CAUSAL (< t_F - lag_sec) f1/f3
    # =========================================================================
    nq = len(rq)
    lag_sec = int(round(a.lag_days * DAY))

    # Density-matched live catalog (~3.40M unique items matching val+test 4.29M rows!)
    rng_vt = np.random.default_rng(42)
    rfl_path = f"{a.w}/train_rand_feeds.npy"
    if a.rgrid:
        assert os.path.exists(rfl_path), f"--rgrid 1 requires {rfl_path} (pass --w <dir> or --rgrid 0 for local smoke test)"
        rfl = np.load(rfl_path).astype(np.bool_)
        cand_f = np.flatnonzero(rfl)
        row_mult = 1.00
    else:
        cand_f = np.arange(Str.n, dtype=np.int64)
        row_mult = 1.07  # ordered feeds have ~7% lower unique-item ratio than randomized feeds
    perm_f = rng_vt.permutation(cand_f)
    cs_m = np.cumsum(np.asarray(Str.M, dtype=np.int64)[perm_f])
    n_pick = int(np.searchsorted(cs_m, int(target_vt_rows * row_mult))) + 1
    vt_tr_feeds = np.sort(perm_f[: min(n_pick, len(perm_f))])
    r_vt_tr, _ = rows_of(Str, vt_tr_feeds)
    pvt_tr = build_live_vt_pool([(Str, r_vt_tr)], t0_=t0_)
    del r_vt_tr
    (vt_tr_all,) = query_knn_pool([Qtr_all], *pvt_tr, mode="vt", dev=dev, k=a.k)
    del pvt_tr, Qtr_all
    print(f"   train_lag5 live vt_kn done [{time.time() - t0_:.1f}s]", flush=True)

    # Strictly causal (< t_F - lag_sec) dense-train item mean(f1) & mean(f3) via single contiguous scan + prefix sums
    citem_tr = Str.col("c_item"); cF_tr = Str.col("c_f")
    q_item_all = np.asarray(citem_tr[rq], dtype=np.int64)
    q_ts_all = ts_tr_rel_f[fq]
    uniq_q = np.unique(q_item_all[q_item_all > 0])
    nu_q = len(uniq_q)

    f1_tr_out = np.full(nq, np.nan, dtype=np.float32)
    f3_tr_out = np.full(nq, np.nan, dtype=np.float32)
    max_dense_ts_rel = int(q_ts_all.max()) - lag_sec if nq > 0 else -1
    n_sh = a.n_shards

    if max_dense_ts_rel > 0 and nu_q > 0:
        sh_i = [[] for _ in range(n_sh)]
        sh_t = [[] for _ in range(n_sh)]
        sh_f1 = [[] for _ in range(n_sh)]
        sh_f3 = [[] for _ in range(n_sh)]
        u_q_t = torch.from_numpy(uniq_q).to(dev)
        off_tr = Str.c_off; M_tr = np.asarray(Str.M, dtype=np.int64)
        CHUNK = 250_000
        for f0 in range(0, Str.n, CHUNK):
            f1_ = min(Str.n, f0 + CHUNK)
            ts_c = ts_tr_rel_f[f0:f1_]
            if not (ts_c < max_dense_ts_rel).any():
                continue
            r0, r1 = int(off_tr[f0]), int(off_tr[f1_])
            it_np = np.asarray(citem_tr[r0:r1], dtype=np.int64)
            ts_r_np = np.repeat(ts_c, M_tr[f0:f1_])
            m_el = (ts_r_np < max_dense_ts_rel) & (it_np > 0)
            if not m_el.any():
                continue
            it_el = it_np[m_el]
            it_g = torch.from_numpy(it_el).to(dev)
            idx = torch.searchsorted(u_q_t, it_g)
            in_q = ((idx < nu_q) & (u_q_t[idx.clamp(max=nu_q - 1)] == it_g)).cpu().numpy()
            if not in_q.any():
                continue
            loc = np.flatnonzero(m_el)[in_q]
            it_k = it_el[in_q]
            ts_k = ts_r_np[loc]
            F_k = np.asarray(cF_tr[r0 + loc], dtype=np.float32)
            f1_k = np.ascontiguousarray(F_k[:, 0])
            f3_k = np.ascontiguousarray(F_k[:, 2])
            mod = it_k % n_sh
            for sh in range(n_sh):
                ms = mod == sh
                if ms.any():
                    sh_i[sh].append(it_k[ms])
                    sh_t[sh].append(ts_k[ms])
                    sh_f1[sh].append(f1_k[ms])
                    sh_f3[sh].append(f3_k[ms])
            if (f0 // CHUNK) % 4 == 0:
                print(f"   train_lag5 f1/f3 dense scan {f1_:,}/{Str.n:,} feeds [{time.time() - t0_:.1f}s]", flush=True)
        del u_q_t
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

        for sh in range(n_sh):
            if not sh_i[sh]:
                continue
            di = np.concatenate(sh_i[sh]); sh_i[sh] = None
            dt = np.concatenate(sh_t[sh]); sh_t[sh] = None
            df1 = np.concatenate(sh_f1[sh]); sh_f1[sh] = None
            df3 = np.concatenate(sh_f3[sh]); sh_f3[sh] = None

            sk_d = torch.from_numpy(di).to(dev) * SH + torch.from_numpy(dt).to(dev)
            sk_d, o = torch.sort(sk_d, stable=True)
            o_np = o.cpu().numpy()
            cs1 = torch.zeros(len(sk_d) + 1, dtype=torch.float64, device=dev)
            cs3 = torch.zeros(len(sk_d) + 1, dtype=torch.float64, device=dev)
            cs1[1:] = torch.cumsum(torch.from_numpy(df1[o_np]).to(dev, dtype=torch.float64), dim=0)
            cs3[1:] = torch.cumsum(torch.from_numpy(df3[o_np]).to(dev, dtype=torch.float64), dim=0)
            del di, dt, df1, df3, o, o_np

            q_pos = np.flatnonzero((q_item_all > 0) & ((q_item_all % n_sh) == sh))
            for c0 in range(0, len(q_pos), a.chunk):
                qp = q_pos[c0:c0 + a.chunk]
                qi = torch.from_numpy(np.ascontiguousarray(q_item_all[qp], dtype=np.int64)).to(dev)
                qt_cut = torch.from_numpy(np.ascontiguousarray(q_ts_all[qp] - lag_sec, dtype=np.int64)).to(dev)
                b0 = torch.searchsorted(sk_d, qi * SH, right=False)
                b1 = torch.searchsorted(sk_d, qi * SH + qt_cut.clamp(min=0), right=False)
                cnt = b1 - b0
                ok = (qt_cut > 0) & (cnt > 0)
                ok_np = ok.cpu().numpy()
                if ok_np.any():
                    qp_ok = qp[ok_np]
                    b0k = b0[ok]; b1k = b1[ok]; ck = cnt[ok].double()
                    f1_tr_out[qp_ok] = ((cs1[b1k] - cs1[b0k]) / ck).float().cpu().numpy()
                    f3_tr_out[qp_ok] = ((cs3[b1k] - cs3[b0k]) / ck).float().cpu().numpy()
            del sk_d, cs1, cs3
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"   f1/f3 shard {sh + 1}/{n_sh} done, cum has_f1={np.isfinite(f1_tr_out).mean():.3f} [{time.time() - t0_:.1f}s]", flush=True)

    # Stream final float16 train_lag5 memmap chunk by chunk
    tr_dir = f"{out_root}/{a.tr_dir}"
    os.makedirs(tr_dir, exist_ok=True)
    out_mm = np.lib.format.open_memmap(f"{tr_dir}/{a.name}.npy", mode="w+", dtype=np.float16, shape=(nq, len(NAMES)))
    fin_cnt = np.zeros(len(NAMES), dtype=np.int64)
    for s0 in range(0, nq, a.chunk):
        s1 = min(nq, s0 + a.chunk)
        blk = np.hstack([
            kn_tr_all[s0:s1],
            vt_tr_all[s0:s1],
            f1_tr_out[s0:s1, None],
            f3_tr_out[s0:s1, None],
        ])
        assert int(np.isinf(blk).sum()) == 0
        blk16 = blk.astype(np.float16)
        assert int(np.isinf(blk16).sum()) == 0
        out_mm[s0:s1] = blk16
        fin_cnt += np.isfinite(blk16).sum(axis=0)
    out_mm.flush()
    del out_mm
    with open(f"{tr_dir}/{a.name}_names.json", "w", newline="\n") as fp:
        json.dump(NAMES, fp)
    np.save(f"{tr_dir}/{a.name}_feeds.npy", mask_tr.astype(np.bool_))
    print(
        f"   saved {tr_dir}/{a.name}.npy ({nq}, {len(NAMES)}) | cov: "
        + ", ".join(f"{NAMES[j].replace('v3kn_','')}={fin_cnt[j] / max(nq, 1):.3f}" for j in range(len(NAMES)))
        + f" | total {time.time() - t0_:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
