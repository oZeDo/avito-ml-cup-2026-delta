"""Fork (CPU): memory-lean, chunkable feature assembly for the val stacker (float32 numpy, no pandas).
build(split, env, blocks, l1, f0, f1) -> (X [rows of feeds f0..f1), names).  env: 'fresh' | 'stale' (val only)."""
import json, numpy as np, sys

sys.path.insert(0, "E:/avito/src")
from common import Split

W0 = "C:/Users/xkito/avito_work"
ENV = {"fresh": ("E:/avito/cache", W0), "stale": ("E:/avito/cache_stale", W0 + "/stale")}
INFEED = ["f1", "f2", "f3", "f4", "f5", "ue_dot", "ue_cos", "hs_max", "hs_top3", "hs_wmean", "hs_meanvec", "hs_max_samecat", "hs_max_l5", "hs_max_l20", "cat_share",
          "fd_csim_mean", "i_norm", "it_hall", "it_imp", "it_ctr_adj", "it_ctr", "it_h_per_imp", "it_meanpos", "oc_wall_nsum", "oc_wd_rec", "uk_h_max", "uk_h_top5",
          "uk_imp_mean", "f5n_d", "f5p_d", "nb_wsim", "nb_cat_score"]
DROP = ("oc_occ", "emb_missing", "u_norm", "oc_hlen", "fut_")


def _infeed(x, off, M):
    fl = np.repeat(np.arange(len(M)), M); xx = np.nan_to_num(x).astype(np.float64)
    mu = (np.add.reduceat(xx, off[:-1]) / M)[fl]; sd = np.sqrt(np.add.reduceat((xx - mu) ** 2, off[:-1]) / M)[fl]
    o = np.lexsort((np.nan_to_num(x, nan=-1e30), fl)); r = np.empty(len(x)); r[o] = np.arange(len(x)); r = (r - off[:-1][fl]) / np.maximum(M[fl] - 1, 1)
    return ((xx - mu) / (sd + 1e-6)).astype(np.float32), r.astype(np.float32), mu.astype(np.float32)


def _l1(m, split, env, sl):
    C, Wd = ENV[env]
    if m.startswith("nn:"): p = np.load(f"{W0}/nn_{m[3:]}_{split}.npy", mmap_mode="r")[sl]; p = p if p.ndim == 2 else p[:, None]; return [(f"{m.replace(':', '_')}_{k}", np.asarray(p[:, k])) for k in range(p.shape[1])]
    return [(f"l1_{m}", np.asarray(np.load(f"{Wd}/pred_{m}_{split}.npy", mmap_mode="r")[sl]))]


def build(split, env, blocks, l1, f0=0, f1=None):
    C, Wd = ENV[env]; S = Split(split); f1 = S.n if f1 is None else f1
    r0, r1 = int(S.c_off[f0]), int(S.c_off[f1]); sl = slice(r0, r1); M = S.M[f0:f1].astype(np.int64); off = S.c_off[f0:f1 + 1] - r0
    cols = []
    if "base" in blocks:
        F = np.asarray(S.col("c_f")[sl]); cols += [(f"f{k + 1}", F[:, k]) for k in range(5)] + [("cat", np.asarray(S.col("c_cat")[sl]).astype(np.float32))]
    if "fh" in blocks:
        a = np.load(f"E:/avito/cache/{split}/fh.npy", mmap_mode="r")[sl]; nm = json.load(open(f"E:/avito/cache/{split}/fh_names.json")); cols += [(n, np.asarray(a[:, i])) for i, n in enumerate(nm)]
    if "fs" in blocks:
        a = np.load(f"{C}/{split}/fs.npy", mmap_mode="r")[sl]; nm = json.load(open("E:/avito/cache/fs_names.json")); cols += [(n, np.asarray(a[:, i])) for i, n in enumerate(nm)]
    for b in blocks:
        if b.startswith("x:"):
            a = np.load(f"{Wd}/x_{b[2:]}_{split}.npy", mmap_mode="r")[sl]; nm = json.load(open(f"{W0}/x_{b[2:]}_names.json")); cols += [(n, np.asarray(a[:, i])) for i, n in enumerate(nm)]
    ts = np.asarray(S.col("ts")).astype(np.int64)[f0:f1] + 3 * 3600
    cols.append(("hour", np.repeat(((ts // 3600) % 24).astype(np.float32), M)))
    l1cols = []
    for m in l1:
        for n, v in _l1(m, split, env, sl): cols.append((n, v)); l1cols.append(n)
    d = dict(cols); extra = []
    for c in INFEED + l1cols:
        if c in d:
            z, r, mu = _infeed(d[c], off, M); extra += [(c + "_z", z), (c + "_rk", r)]
            if c not in l1cols: extra.append((c + "_fm", mu))
    cols += extra
    cols = [(n, v) for n, v in cols if not any(n == dd or (dd.endswith("_") and n.startswith(dd)) for dd in DROP)]
    X = np.empty((r1 - r0, len(cols)), np.float32)
    for i, (n, v) in enumerate(cols): X[:, i] = v
    return S, X, [n for n, _ in cols]
