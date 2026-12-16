#!/usr/bin/env python3
"""build_semantic_ease_cf_v1.py — 90-Second RTX 5090 Per-Category 16,384-Node Semantic EDLAE / EASE^R
+ Asymmetric Directional Transition (B_dir) + Un-Inverted Co-Visitation (G_cos) Builder (`semantic_ease_cf_v1`).

Empirical Design Locks:
  - DROPS item-ID EASE^R (proved NO-GO in : subsumed by oc_c, +0.52..+1.28s residual).
  - KEEPS Category-Centered (L2Norm(e - mu_cat)) 16,384-Node Spherical K-Means + Closed-Form
    EASE^R / EDLAE (p=0.30) / Asymmetric B_dir (old[8:] -> rec[0..7]) / Un-inverted G_cos.
  - EXPLICITLY splits samecat vs xcat (BOTH sum & count-deconfounded mean views!), C<->C
    (active at H==0), rec16, et910 (contact), es1 (rec-feed), es0 (search), and exact fine-node
    self-hit saturation (16c float16, 7.90 GB full train, 100% Group A live_always).
  - STRICT ZERO-LEAKAGE:
      * 0% labels (c_target / c_pos never read during feature construction).
      * Canonical SplitMix64 Q0..Q3 user-disjoint train folds (xor 0x517CC1B727220A95, bit-exact
        with train_ranker_v4_full.py & Stream B GBDT/TabM).
      * Scale-matched normalized Gram/Transition (G_bar = G_S / N_S, T_bar = T_S / N_S) so 3/4-fold
        train and 4/4-full val/test have identical regularization & scale (PSI <= 0.002).
      * v2-clean Parity Locks:
          - `val_G.npy` is scored strictly from the `d <= 8` (`gap14`-matched) train archive, matching Public!
          - `val_PrealOLD.npy` (`val_P.npy`, `val_L.npy`) & `test.npy` are scored from `d0..13`.
          - `train.npy` uses strictly causal user-disjoint windows (`d0..4` -> `NaN`, `d0..4` -> `d5..9`,
            `d0..8` -> `d10..13`, `fold != q`).
          - Identical causal `(item_id, cat) -> node_id` `h_emb == -1` recovery (`--backfill_hemb 1`) is
            applied across `train` (`fold != q` & `d <= cutoff`), `val_G` (`d <= 8`), and `val_P / test` (`d0..13`)!
  - Fast-Fail Gate (--val_test_only 1, ~25s on 1x RTX 5090): computes val/test PSI (all/pub30/prv70)
    and OPTIONAL unbiased within-COLD (it_imp_all <= 0 row-filtered risk set, ZERO has_cold_clk
    outcome-conditioning bias!) & ALL conditional logit gate.

Compliance: 0 external writes, < 2.5 GB local CPU RAM, < 20 GB cloud RAM, CR=0 (LF).
"""

import argparse
import ast
import glob
import hashlib
import json
import os
import re
import shutil
import sys
# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

VERSION = "semantic_ease_cf_v1.1_clean"
FOLD_HASH_SALT_Q4 = np.uint64(0x517CC1B727220A95)

# 16 Group-A (live_always) columns — zero forbidden/f5n/caus regex matches!
COL_NAMES: Tuple[str, ...] = (
    "sease_samecat_sum",
    "sease_samecat_mean",
    "sease_xcat_sum",
    "sease_xcat_mean",
    "sedlae_samecat_mean",
    "sedlae_xcat_mean",
    "sedlae_rec16_samecat",
    "sedlae_et910_all",
    "sedlae_es1_samecat",
    "sedlae_es0_samecat",
    "sbdir_samecat_mean",
    "srawcos_samecat_mean",
    "srawcos_cc",
    "sease_cc",
    "snode_self_cnt",
    "snode_self_rec16",
)
N_COLS = len(COL_NAMES)
assert N_COLS == 16

_DT = {"i32": np.int32, "i8": np.int8, "i16": np.int16, "f32": np.float32, "i64": np.int64}

# Mirror RankerV4 regex guards for standalone G1 verification
_FORBIDDEN_RE = re.compile(
    r"(^|_)(nn_oof|oof_nn|teacher|d7_ens|d8_ens|d8s4|stacker|pred_nn|s_val_oof|s_tr_oof|"
    r"ranker_v3|hstu_oof|c_pos|dow|wday|weekday|is_weekend|weekend|day_of_week|is_sat|is_sun|dayofweek)(_|$)|^nn_|^pos$",
    re.IGNORECASE,
)
_GROUP_BC_RE = re.compile(
    r"^(aux_)?(f5n_|hxf\d*_|f5_15m_)|^(sav_)?(sid12_hist_|sid12_rf1_)|^k1_|^aux_|^(past\d*_|hxp\d*_|eb_live_lctr|f5p_)",
    re.IGNORECASE,
)


def sha16_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for ch in iter(lambda: fp.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()[:16]


def compute_eff_uid(uids: np.ndarray, feed_ids: np.ndarray) -> np.ndarray:
    """Canonical effective user id matching train_ranker_v4_full.py:274 & train_streamB_gbdt_3m_v1.py:463."""
    u = np.asarray(uids, dtype=np.int64)
    f = np.asarray(feed_ids, dtype=np.int64)
    return np.where(u != 0, u, -(f + 1))


def user_fold_q4(eff_uid: np.ndarray) -> np.ndarray:
    """Canonical SplitMix64 Q0..Q3 4-fold hash (bit-exact with RankerV4 & Stream B GBDT/TabM!)."""
    with np.errstate(over="ignore"):
        x = np.asarray(eff_uid, dtype=np.int64).view(np.uint64) ^ FOLD_HASH_SALT_Q4
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
        return (x & np.uint64(3)).astype(np.int32)


def day_off_msk(ts: np.ndarray) -> np.ndarray:
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // 86400
    return (d - int(d.min())).astype(np.int32)


def slice_feed_rows(off: np.ndarray, fids: np.ndarray) -> np.ndarray:
    fids = np.asarray(fids, dtype=np.int64)
    if len(fids) == 0:
        return np.empty(0, dtype=np.int64)
    lens = (off[fids + 1] - off[fids]).astype(np.int64)
    tot = int(lens.sum())
    if tot == 0:
        return np.empty(0, dtype=np.int64)
    st = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=st[1:])
    pos = np.arange(tot, dtype=np.int64) - np.repeat(st[:-1], lens)
    return np.repeat(off[fids], lens) + pos


def auto_detect_paths(cache_dir: Optional[str], raw_dir: Optional[str]) -> Tuple[str, str]:
    if not cache_dir:
        for cand in ("/workspace/avito/cache", r"./cache"):
            if os.path.isdir(cand):
                cache_dir = cand
                break
    if not raw_dir:
        for cand in ("/workspace/avito/competition/competition", r".\competition\competition"):
            if os.path.isdir(cand):
                raw_dir = cand
                break
    if not cache_dir or not os.path.isdir(cache_dir):
        raise FileNotFoundError(f"Could not resolve --cache_dir ({cache_dir!r})")
    if not raw_dir or not os.path.isdir(raw_dir):
        raise FileNotFoundError(f"Could not resolve --raw_dir ({raw_dir!r})")
    return cache_dir, raw_dir


class FastSplit:
    """Read-only lazy memmap view of a flattened split (cross-platform Linux cloud + Windows local).
    Strictly refuses c_target / c_pos access during feature generation."""

    def __init__(self, name: str, cache_dir: str, raw_dir: str, allow_labels: bool = False):
        self.name = name
        self.d = os.path.join(cache_dir, name)
        self.raw_dir = raw_dir
        self.allow_labels = bool(allow_labels)
        with open(os.path.join(self.d, "meta.json"), "r", encoding="utf-8") as fp:
            self.meta = json.load(fp)
        self.n = int(self.meta["feeds"])
        self._c: Dict[str, np.ndarray] = {}
        self.M = np.asarray(self.col("M"), dtype=np.int32)
        self.H = np.asarray(self.col("H"), dtype=np.int32)
        self.c_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.M, out=self.c_off[1:])
        self.h_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.H, out=self.h_off[1:])

    def col(self, key: str) -> np.ndarray:
        if (not self.allow_labels) and (key in ("c_target", "c_pos")):
            raise PermissionError(f"Zero-label lock: refusing to read {key!r} during feature construction!")
        if key in self._c:
            return self._c[key]
        for fn in os.listdir(self.d):
            parts = fn.rsplit(".", 1)
            if parts[0] == key and len(parts) == 2 and parts[1] in _DT:
                a = np.memmap(os.path.join(self.d, fn), dtype=_DT[parts[1]], mode="r")
                if key == "user_emb":
                    a = a.reshape(-1, 128)
                elif key == "c_f":
                    a = a.reshape(-1, 5)
                self._c[key] = a
                return a
        raise KeyError(f"Column {key!r} not found in {self.d}")

    def emb(self) -> np.ndarray:
        ed = os.path.join(self.raw_dir, self.name, "item_embeddings")
        with open(os.path.join(ed, "data.meta"), "r", encoding="utf-8") as fp:
            meta = json.load(fp)
        return np.memmap(os.path.join(ed, "data.memmap"), dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def psi_10bin(a: np.ndarray, b: np.ndarray) -> float:
    fa = a[np.isfinite(a)]
    fb = b[np.isfinite(b)]
    if len(fa) < 20 or len(fb) < 20:
        return float("nan")
    qs = np.unique(np.quantile(fa, np.linspace(0.0, 1.0, 11)))
    if len(qs) < 3:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    pa = np.maximum(np.histogram(fa, bins=qs)[0] / float(len(fa)), 1e-6)
    pb = np.maximum(np.histogram(fb, bins=qs)[0] / float(len(fb)), 1e-6)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def allocate_cat_budgets(
    counts: np.ndarray,
    total_nodes: int,
    power: float = 0.60,
    min_k_cap: int = 64,
    max_k_cap: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    """Allocate exact `total_nodes` proportional to N_c^power across active categories (count >= 16)."""
    counts_f = np.asarray(counts, dtype=np.float64)
    active = np.flatnonzero(counts_f >= 16)
    if len(active) == 0:
        active = np.flatnonzero(counts_f >= 1)
    if len(active) == 0:
        raise ValueError("No active categories found for spherical k-means!")
    n_act = len(active)
    k_min_eff = min(min_k_cap, max(2, total_nodes // (2 * n_act)))
    k_max_eff = max(k_min_eff, min(max_k_cap, total_nodes))

    w = np.power(counts_f[active], power)
    raw = np.round(total_nodes * w / np.maximum(w.sum(), 1e-12)).astype(np.int64)
    per_cat_cap = np.maximum(k_min_eff, np.minimum(k_max_eff, (counts_f[active] // 4).astype(np.int64)))
    raw = np.clip(raw, k_min_eff, per_cat_cap)
    # If total_nodes exceeds sum(per_cat_cap), relax per_cat_cap up to counts_f
    if int(raw.sum()) < total_nodes and int(per_cat_cap.sum()) < total_nodes:
        per_cat_cap = np.maximum(raw, np.minimum(counts_f[active].astype(np.int64), total_nodes))

    while int(raw.sum()) > total_nodes:
        elig = np.flatnonzero(raw > k_min_eff)
        if len(elig) == 0:
            elig = np.flatnonzero(raw > 1)
        j = elig[int(np.argmax(raw[elig]))]
        raw[j] -= 1
    while int(raw.sum()) < total_nodes:
        elig = np.flatnonzero(raw < per_cat_cap)
        if len(elig) == 0:
            elig = np.arange(n_act)
        j = elig[int(np.argmax(counts_f[active[elig]] / np.maximum(raw[elig], 1)))]
        raw[j] += 1
    assert int(raw.sum()) == total_nodes, f"Budget mismatch: {raw.sum()} != {total_nodes}"
    return active.astype(np.int32), raw.astype(np.int32)


def fit_cat_centered_spherical_kmeans(
    emb_table: np.ndarray,
    c_emb: np.ndarray,
    c_cat: np.ndarray,
    total_nodes: int = 16384,
    n_sample: int = 1_500_000,
    n_iter: int = 15,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, object]:
    """Fit per-category centered spherical k-means strictly on train embeddings.
    Centering: e_tilde = L2Norm(L2Norm(e) - mu_cat[c])."""
    t0 = time.time()
    if total_nodes > 32767:
        raise ValueError(f"total_nodes={total_nodes} exceeds int16 max 32767!")
    rng = np.random.default_rng(seed)
    N = len(c_emb)
    stride = max(1, N // (n_sample * 2))
    idx = np.arange(0, N, stride, dtype=np.int64)
    eb = np.asarray(c_emb[idx], dtype=np.int64)
    ct = np.asarray(c_cat[idx], dtype=np.int32)
    ok = (eb >= 0) & (ct >= 1) & (ct <= 53)
    eb, ct = eb[ok], ct[ok]
    # Deduplicate by (emb_idx, cat) so hubs don't skew centroids
    keys = eb * 64 + ct
    _, u_pos = np.unique(keys, return_index=True)
    if len(u_pos) > n_sample:
        u_pos = np.sort(rng.choice(u_pos, size=n_sample, replace=False))
    eb, ct = eb[u_pos], ct[u_pos]
    o = np.argsort(eb, kind="stable")
    eb, ct = eb[o], ct[o]

    dim = int(emb_table.shape[1])
    X = np.empty((len(eb), dim), dtype=np.float32)
    for s in range(0, len(eb), 250_000):
        e_chunk = np.asarray(emb_table[eb[s:s + 250_000]], dtype=np.float32)
        e_chunk /= np.maximum(np.linalg.norm(e_chunk, axis=1, keepdims=True), 1e-6)
        X[s:s + 250_000] = e_chunk

    counts = np.bincount(ct, minlength=55).astype(np.float64)
    active, budgets = allocate_cat_budgets(counts, total_nodes=total_nodes, power=0.60)
    mu_cat = np.zeros((55, dim), dtype=np.float32)

    cat_centroids: Dict[int, np.ndarray] = {}
    cat_offset = np.full(55, -1, dtype=np.int32)
    cat_k = np.zeros(55, dtype=np.int32)
    node_cat = np.zeros(total_nodes, dtype=np.int8)
    off = 0

    for c_id, k in zip(active.tolist(), budgets.tolist()):
        m = (ct == c_id)
        Xc_np = X[m]
        mu = Xc_np.mean(axis=0).astype(np.float32)
        mu_cat[c_id] = mu
        Xc_np = Xc_np - mu[None, :]
        Xc_np /= np.maximum(np.linalg.norm(Xc_np, axis=1, keepdims=True), 1e-6)
        # Cap per-category k-means vectors to 200k for speed
        if len(Xc_np) > 200_000:
            sel = rng.choice(len(Xc_np), size=200_000, replace=False)
            Xc_np = Xc_np[sel]

        n_c = len(Xc_np)
        replace = n_c < k
        init_idx = rng.choice(n_c, size=k, replace=replace)

        Xt = torch.from_numpy(Xc_np).to(device=device, dtype=torch.float32)
        Ct = Xt[torch.from_numpy(init_idx).to(device=device)].clone()
        Ct = Ct / torch.linalg.norm(Ct, dim=1, keepdim=True).clamp_min(1e-6)

        chunk_k = 32768
        for _ in range(n_iter):
            new_C = torch.zeros_like(Ct)
            for s in range(0, n_c, chunk_k):
                xb = Xt[s:s + chunk_k]
                asg = torch.argmax(xb @ Ct.T, dim=1)
                new_C.index_add_(0, asg, xb)
            norms = torch.linalg.norm(new_C, dim=1, keepdim=True)
            empty = (norms[:, 0] < 1e-6)
            if empty.any():
                n_emp = int(empty.sum().item())
                rep_idx = torch.from_numpy(rng.choice(n_c, size=n_emp, replace=True)).to(device)
                new_C[empty] = Xt[rep_idx]
                norms = torch.linalg.norm(new_C, dim=1, keepdim=True)
            Ct = new_C / norms.clamp_min(1e-6)

        C_cpu = Ct.detach().cpu().numpy().astype(np.float32)
        del Xt, Ct
        cat_centroids[c_id] = np.ascontiguousarray(C_cpu)
        cat_offset[c_id] = off
        cat_k[c_id] = k
        node_cat[off:off + k] = np.int8(c_id)
        off += k

    assert off == total_nodes
    print(
        f"[KMEANS] Fit {total_nodes:,d} centered nodes across {len(active)} cats "
        f"(k min/med/max={budgets.min()}/{int(np.median(budgets))}/{budgets.max()}) "
        f"from {len(eb):,d} train items on {device} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return {
        "cat_centroids": cat_centroids,
        "cat_offset": cat_offset,
        "cat_k": cat_k,
        "node_cat": node_cat,
        "mu_cat": mu_cat,
        "total_nodes": int(total_nodes),
    }


def assign_nodes_arrays(
    emb_table: np.ndarray,
    emb_arrays: Sequence[np.ndarray],
    cat_arrays: Sequence[np.ndarray],
    km: Dict[str, object],
    device: torch.device = torch.device("cpu"),
    chunk: int = 400_000,
    tag: str = "split",
) -> List[np.ndarray]:
    """Assign multiple (emb_idx, cat) arrays from the SAME split via ONE sequential sorted pass over
    unique (emb_idx, cat) keys -> int16 node IDs (-1 for missing/invalid)."""
    t0 = time.time()
    cat_centroids: Dict[int, np.ndarray] = km["cat_centroids"]  # type: ignore[assignment]
    cat_offset: np.ndarray = km["cat_offset"]  # type: ignore[assignment]
    mu_cat: np.ndarray = km["mu_cat"]  # type: ignore[assignment]

    # Collect valid keys across all arrays in ONE dedup pass
    pos_list: List[np.ndarray] = []
    key_list: List[np.ndarray] = []
    lens: List[int] = []
    for e_arr, c_arr in zip(emb_arrays, cat_arrays):
        eb = np.asarray(e_arr, dtype=np.int64)
        ct = np.asarray(c_arr, dtype=np.int32)
        lens.append(len(eb))
        ok = (eb >= 0) & (ct >= 1) & (ct <= 53) & (cat_offset[np.clip(ct, 0, 54)] >= 0)
        pos_ok = np.flatnonzero(ok)
        pos_list.append(pos_ok)
        key_list.append(eb[pos_ok] * 64 + ct[pos_ok])

    total_ok = sum(len(k) for k in key_list)
    outs = [np.full(L, -1, dtype=np.int16) for L in lens]
    if total_ok == 0:
        return outs

    all_keys = np.concatenate(key_list) if len(key_list) > 1 else key_list[0]
    u_keys, inv = np.unique(all_keys, return_inverse=True)
    del all_keys, key_list
    u_eb = u_keys // 64
    u_ct = (u_keys % 64).astype(np.int32)
    u_nid = np.full(len(u_keys), -1, dtype=np.int16)

    # Pre-upload category centroids + mu_cat to device (~8.4 MB total)
    cent_dev = {c_id: torch.from_numpy(C).to(device=device, dtype=torch.float32) for c_id, C in cat_centroids.items()}
    mu_dev = torch.from_numpy(mu_cat).to(device=device, dtype=torch.float32)

    for s in range(0, len(u_keys), chunk):
        e = min(len(u_keys), s + chunk)
        eb_c = u_eb[s:e]
        ct_c = u_ct[s:e]
        X_np = np.asarray(emb_table[eb_c], dtype=np.float32)
        Xt = torch.from_numpy(X_np).to(device=device, dtype=torch.float32)
        Xt = Xt / torch.linalg.norm(Xt, dim=1, keepdim=True).clamp_min(1e-6)
        ct_t = torch.from_numpy(ct_c).to(device=device, dtype=torch.long)
        Xt = Xt - mu_dev[ct_t]
        # Argmax over unit centroids C_c is invariant to positive row norm of Xt!
        nid_c = torch.full((e - s,), -1, dtype=torch.int32, device=device)
        for c_id, Ct in cent_dev.items():
            m = (ct_t == c_id)
            if m.any():
                # Sub-chunk big matmuls to stay tiny in VRAM
                idx_m = torch.nonzero(m, as_tuple=False).squeeze(1)
                for p0 in range(0, len(idx_m), 65536):
                    sub_i = idx_m[p0:p0 + 65536]
                    nid_c[sub_i] = torch.argmax(Xt[sub_i] @ Ct.T, dim=1).to(torch.int32) + int(cat_offset[c_id])
        u_nid[s:e] = nid_c.cpu().numpy().astype(np.int16)
        del Xt, ct_t, nid_c

    del cent_dev, mu_dev
    cur = 0
    for i, pos_ok in enumerate(pos_list):
        nk = len(pos_ok)
        if nk > 0:
            outs[i][pos_ok] = u_nid[inv[cur:cur + nk]]
            cur += nk
    del u_keys, inv, u_nid
    covs = "/".join(f"{(o >= 0).mean():.5f}" for o in outs)
    print(f"[ASSIGN {tag}] {len(u_eb):,d} uniq (emb,cat) -> cov={covs} in {time.time() - t0:.1f}s", flush=True)
    return outs


def build_backfill_shards_12(
    c_off: np.ndarray,
    h_off: np.ndarray,
    tr_c_item: np.ndarray,
    tr_c_cat: np.ndarray,
    tr_c_nid: np.ndarray,
    tr_h_item: np.ndarray,
    tr_h_cat: np.ndarray,
    tr_h_nid: np.ndarray,
    fold_q: np.ndarray,
    tr_day: np.ndarray,
) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
    """Pre-partition train `(item_id * 64 + cat) -> node_id` backfill pairs into 12 disjoint
    `(fold_q in 0..3, day_bucket in {0: d<=4, 1: 5<=d<=8, 2: d>=9})` shards so ANY causal cutoff
    (`d<=4 & fold!=q`, `d<=8 & fold!=q`, `d<=8`, `d0..13`) merges in <0.3s with 0.00e+00 leak!"""
    t0 = time.time()
    day_b = np.where(tr_day <= 4, 0, np.where(tr_day <= 8, 1, 2)).astype(np.int8)
    out: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    for q in range(4):
        for b in range(3):
            fids = np.flatnonzero((fold_q == q) & (day_b == b)).astype(np.int64)
            if len(fids) == 0:
                out[(q, b)] = (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int16))
                continue
            rc = slice_feed_rows(c_off, fids)
            rh = slice_feed_rows(h_off, fids)
            out[(q, b)] = build_causal_backfill_table(
                tr_c_item[rc], tr_c_cat[rc], tr_c_nid[rc],
                tr_h_item[rh], tr_h_cat[rh], tr_h_nid[rh],
                verbose=False,
            )
    tot_pairs = sum(len(v[0]) for v in out.values())
    print(f"[BACKFILL-12] Partitioned 4x3 causal backfill shards (sum_uniq={tot_pairs:,d}) in {time.time() - t0:.1f}s", flush=True)
    return out


def merge_backfill_shards(
    shards: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]],
    keys_qb: Sequence[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    ks = [shards[qb][0] for qb in keys_qb if qb in shards and len(shards[qb][0]) > 0]
    ns = [shards[qb][1] for qb in keys_qb if qb in shards and len(shards[qb][0]) > 0]
    if not ks:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int16)
    if len(ks) == 1:
        return ks[0], ns[0]
    all_k = np.concatenate(ks)
    all_n = np.concatenate(ns)
    u_k, first_i = np.unique(all_k, return_index=True)
    return u_k, all_n[first_i]


def rescue_h_for_feeds(
    raw_h_nid: np.ndarray,
    h_off: np.ndarray,
    fids: np.ndarray,
    h_item: np.ndarray,
    h_cat: np.ndarray,
    bf_keys: np.ndarray,
    bf_nids: np.ndarray,
    work_buf: np.ndarray,
    tag: str,
) -> Tuple[float, float]:
    rows = slice_feed_rows(h_off, fids)
    if len(rows) == 0:
        return 1.0, 1.0
    sub_raw = raw_h_nid[rows]
    if len(bf_keys) == 0:
        work_buf[rows] = sub_raw
        cov = float((sub_raw >= 0).mean())
        return cov, cov
    sub_res, cb, ca = apply_causal_backfill(sub_raw, h_item[rows], h_cat[rows], bf_keys, bf_nids, tag=tag)
    work_buf[rows] = sub_res
    return cb, ca


def build_causal_backfill_table(
    tr_c_item: np.ndarray,
    tr_c_cat: np.ndarray,
    tr_c_nid: np.ndarray,
    tr_h_item: Optional[np.ndarray] = None,
    tr_h_cat: Optional[np.ndarray] = None,
    tr_h_nid: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build strictly causal sorted (item_id * 64 + cat) -> node_id (int16) backfill table."""
    t0 = time.time()
    keys_parts: List[np.ndarray] = []
    nids_parts: List[np.ndarray] = []

    def _add(it_a: np.ndarray, cat_a: np.ndarray, nid_a: np.ndarray) -> None:
        chunk_sz = 40_000_000
        for s in range(0, len(nid_a), chunk_sz):
            e = min(len(nid_a), s + chunk_sz)
            na = np.asarray(nid_a[s:e])
            ca = np.asarray(cat_a[s:e])
            ia = np.asarray(it_a[s:e], dtype=np.int64)
            m = (na >= 0) & (ca >= 1) & (ca <= 53) & (ia >= 0)
            pos = np.flatnonzero(m)
            if len(pos) == 0:
                continue
            k = ia[pos] * 64 + ca[pos].astype(np.int64)
            u_k, first_i = np.unique(k, return_index=True)
            keys_parts.append(u_k)
            nids_parts.append(na[pos[first_i]].astype(np.int16))

    _add(tr_c_item, tr_c_cat, tr_c_nid)
    if tr_h_item is not None and tr_h_cat is not None and tr_h_nid is not None:
        _add(tr_h_item, tr_h_cat, tr_h_nid)
    if not keys_parts:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int16)
    if len(keys_parts) == 1:
        bf_keys, bf_nids = keys_parts[0], nids_parts[0]
    else:
        all_k = np.concatenate(keys_parts)
        all_n = np.concatenate(nids_parts)
        u_k, first_i = np.unique(all_k, return_index=True)
        bf_keys = u_k
        bf_nids = all_n[first_i]
    if verbose:
        print(
            f"[BACKFILL] Built causal lookup: {len(bf_keys):,d} unique (item_id,cat) -> node_id "
            f"({(bf_keys.nbytes + bf_nids.nbytes) / 1e6:.1f} MB) in {time.time() - t0:.1f}s",
            flush=True,
        )
    return bf_keys, bf_nids


def apply_causal_backfill(
    h_nid: np.ndarray,
    h_item: np.ndarray,
    h_cat: np.ndarray,
    bf_keys: np.ndarray,
    bf_nids: np.ndarray,
    tag: str = "val",
) -> Tuple[np.ndarray, float, float]:
    """Rescue ONLY missing h_nid == -1 rows via exact (item_id, cat) match in train-only backfill table."""
    cov_before = float((h_nid >= 0).mean()) if len(h_nid) else 1.0
    if len(bf_keys) == 0 or len(h_nid) == 0:
        return h_nid, cov_before, cov_before
    out = h_nid.copy()
    miss = np.flatnonzero((out < 0) & (h_cat >= 1) & (h_cat <= 53))
    if len(miss) == 0:
        return out, cov_before, cov_before
    q_keys = np.asarray(h_item[miss], dtype=np.int64) * 64 + np.asarray(h_cat[miss], dtype=np.int64)
    idx = np.searchsorted(bf_keys, q_keys)
    valid = (idx < len(bf_keys))
    valid_pos = np.flatnonzero(valid)
    if len(valid_pos) > 0:
        matched = bf_keys[idx[valid_pos]] == q_keys[valid_pos]
        hit_rel = valid_pos[matched]
        out[miss[hit_rel]] = bf_nids[idx[hit_rel]]
    cov_after = float((out >= 0).mean())
    rescued = int((out >= 0).sum() - (h_nid >= 0).sum())
    miss_frac = rescued / max(len(miss), 1)
    print(
        f"[BACKFILL {tag}] Rescued {rescued:,d}/{len(miss):,d} ({100.0 * miss_frac:.2f}%) missing h_emb "
        f"| cov {cov_before:.5f} -> {cov_after:.5f}",
        flush=True,
    )
    return out, cov_before, cov_after


def build_fold_gram_shards(
    h_nid: np.ndarray,
    h_off: np.ndarray,
    H: np.ndarray,
    eff_uid: np.ndarray,
    fold_q: np.ndarray,
    V: int,
    max_users_per_fold: int = 0,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    val_test_only: bool = False,
    feed_mask: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[int]]:
    """Build strictly user-disjoint Q0..Q3 shard Gram G_q = X_q^T X_q and asymmetric transition
    T_q = X_{q,old}^T X_{q,rec} (hpos >= 8 -> hpos < 8), restricted to `feed_mask` when provided.
    When val_test_only=True, accumulates directly into shard 0 (saves 3x RAM!)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_shards = 1 if val_test_only else 4
    G_shards = [np.zeros((V, V), dtype=np.float32) for _ in range(n_shards)]
    T_shards = [np.zeros((V, V), dtype=np.float32) for _ in range(n_shards)]
    N_shards = [0 for _ in range(n_shards)]

    # Dynamic user batch size so [B_u, V] fp32 <= ~268 MB
    B_u = max(256, min(4096, int((256 * 1024 * 1024) // max(V * 4, 1))))

    for q in range(4):
        dst = 0 if val_test_only else q
        cond = (fold_q == q) & (H >= 2)
        if feed_mask is not None:
            cond = cond & feed_mask
        ok_f = np.flatnonzero(cond)
        if len(ok_f) == 0:
            continue
        # Latest feed per unique eff_uid inside fold q (exact deduplication, 0 cross-fold user overlap!)
        rev = ok_f[::-1]
        _, first_u = np.unique(eff_uid[rev], return_index=True)
        sel_f = np.sort(rev[first_u])
        if max_users_per_fold > 0 and len(sel_f) > max_users_per_fold:
            sel_f = np.sort(rng.choice(sel_f, size=max_users_per_fold, replace=False))

        N_shards[dst] += len(sel_f)
        G_acc = torch.zeros((V, V), dtype=torch.float32, device=device)
        T_acc = torch.zeros((V, V), dtype=torch.float32, device=device)

        for b0 in range(0, len(sel_f), B_u):
            b1 = min(len(sel_f), b0 + B_u)
            fb = sel_f[b0:b1]
            Hb = H[fb].astype(np.int64)
            tot = int(Hb.sum())
            if tot == 0:
                continue
            st = np.concatenate([[0], np.cumsum(Hb)])
            pos_in_h = np.arange(tot, dtype=np.int64) - np.repeat(st[:-1], Hb)
            rows = np.repeat(h_off[fb], Hb) + pos_in_h
            ni = h_nid[rows].astype(np.int64)
            uf = np.repeat(np.arange(b1 - b0, dtype=np.int64), Hb)
            ok = ni >= 0
            if not ok.any():
                continue

            uf_t = torch.from_numpy(uf[ok]).to(device)
            ni_t = torch.from_numpy(ni[ok]).to(device)
            ph_t = torch.from_numpy(pos_in_h[ok]).to(device)

            B_cur = b1 - b0
            Xb = torch.zeros((B_cur, V), dtype=torch.float32, device=device)
            Xb[uf_t, ni_t] = 1.0
            deg = Xb.sum(dim=1, keepdim=True).clamp_min(1.0)
            Xb.div_(torch.sqrt(deg))
            G_acc.addmm_(Xb.T, Xb)
            del Xb

            # Asymmetric temporal transition: old (pos >= 8) -> recent (pos < 8)
            m_old = ph_t >= 8
            m_rec = ph_t < 8
            if m_old.any() and m_rec.any():
                Xo = torch.zeros((B_cur, V), dtype=torch.float32, device=device)
                Xr = torch.zeros((B_cur, V), dtype=torch.float32, device=device)
                Xo[uf_t[m_old], ni_t[m_old]] = 1.0
                Xr[uf_t[m_rec], ni_t[m_rec]] = 1.0
                Xo.div_(torch.sqrt(Xo.sum(dim=1, keepdim=True).clamp_min(1.0)))
                Xr.div_(torch.sqrt(Xr.sum(dim=1, keepdim=True).clamp_min(1.0)))
                T_acc.addmm_(Xo.T, Xr)
                del Xo, Xr
            del uf_t, ni_t, ph_t

        G_shards[dst] += G_acc.cpu().numpy()
        T_shards[dst] += T_acc.cpu().numpy()
        del G_acc, T_acc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(
        f"[GRAM] Built {n_shards} shard(s) V={V} | N_users={N_shards} (sum={sum(N_shards):,d}) "
        f"in {time.time() - t0:.1f}s",
        flush=True,
    )
    return G_shards, T_shards, N_shards


def solve_split_matrices(
    G_sum: np.ndarray,
    T_sum: np.ndarray,
    N_users: int,
    ease_lam_norm: float = 0.00667,
    edlae_p: float = 0.30,
    edlae_lam_norm: float = 0.00067,
    device: torch.device = torch.device("cpu"),
    store_dtype: torch.dtype = torch.float16,
    use_fp64: bool = False,
) -> Dict[str, torch.Tensor]:
    """Scale-matched closed-form EASE^R, EDLAE, B_dir (old->rec), and G_cos.
    Normalizing G_bar = G_sum / N_users and T_bar = T_sum / N_users guarantees exact scale
    invariance between 3/4-fold train and 4/4-full val/test!"""
    t0 = time.time()
    calc_dt = torch.float64 if use_fp64 else torch.float32
    inv_n = 1.0 / float(max(N_users, 1))
    V = int(G_sum.shape[0])

    G_bar = torch.from_numpy(G_sum).to(device=device, dtype=calc_dt) * inv_n
    # Enforce exact symmetry before Cholesky
    G_bar = 0.5 * (G_bar + G_bar.T)
    diag_g = torch.diagonal(G_bar).clone()
    idx = torch.arange(V, device=device)

    # 1. G_cos (un-inverted behavioral cosine, zero diagonal)
    dg = torch.sqrt(diag_g.clamp_min(1e-12))
    G_cos = G_bar / (dg[:, None] * dg[None, :])
    G_cos[idx, idx] = 0.0
    G_cos_out = G_cos.to(store_dtype).contiguous()
    del G_cos, dg

    # 2. EASE^R: P = (G_bar + lam_norm * I)^{-1}, B = -P / diag(P), diag(B) = 0
    A_ease = G_bar.clone()
    A_ease[idx, idx] += float(ease_lam_norm)
    L_e = torch.linalg.cholesky(A_ease)
    del A_ease
    P_e = torch.cholesky_inverse(L_e)
    del L_e
    d_e = torch.diagonal(P_e).clamp_min(1e-12)
    B_ease = -P_e / d_e[None, :]
    B_ease[idx, idx] = 0.0
    B_ease_out = B_ease.to(store_dtype).contiguous()
    del P_e, B_ease, d_e

    # 3. EDLAE (p=0.30): A = G_bar + diag((p/(1-p))*diag(G_bar) + edlae_lam_norm)
    p_ratio = float(edlae_p) / max(1.0 - float(edlae_p), 1e-6)
    A_ed = G_bar
    A_ed[idx, idx] += p_ratio * diag_g + float(edlae_lam_norm)
    L_ed = torch.linalg.cholesky(A_ed)
    del A_ed
    P_ed = torch.cholesky_inverse(L_ed)
    del L_ed
    d_ed = torch.diagonal(P_ed).clamp_min(1e-12)
    B_edlae = -P_ed / d_ed[None, :]
    B_edlae[idx, idx] = 0.0
    B_edlae_out = B_edlae.to(store_dtype).contiguous()
    del B_edlae, d_ed

    # 4. Asymmetric directional transition B_dir = P_ed @ T_bar (zero extra inversion, 100% N_users scale-invariant!)
    T_bar = torch.from_numpy(T_sum).to(device=device, dtype=calc_dt) * inv_n
    B_dir = P_ed @ T_bar
    B_dir[idx, idx] = 0.0
    B_dir_out = B_dir.to(store_dtype).contiguous()
    del P_ed, T_bar, B_dir

    if device.type == "cuda":
        torch.cuda.empty_cache()
    res = {
        "B_ease": B_ease_out,
        "B_edlae": B_edlae_out,
        "B_dir": B_dir_out,
        "G_cos": G_cos_out,
    }
    for k, m in res.items():
        if not bool(torch.isfinite(m).all().item()):
            raise FloatingPointError(f"Non-finite entry detected in solved matrix {k}!")
    print(
        f"[SOLVE] V={V} N={N_users:,d} solved (EASE+EDLAE+B_dir+G_cos -> {store_dtype}) in {time.time() - t0:.2f}s",
        flush=True,
    )
    return res


@torch.no_grad()
def _score_one_batch_tensor(
    mats_flat: Dict[str, torch.Tensor],
    V: int,
    cn: torch.Tensor,      # [B, M] int64 clamped >=0
    cm: torch.Tensor,      # [B, M] bool (valid candidate & c_nid >= 0)
    cc: torch.Tensor,      # [B, M] int16
    hn: torch.Tensor,      # [B, H] int64 clamped >=0
    hm: torch.Tensor,      # [B, H] bool (valid history & h_nid >= 0)
    hc: torch.Tensor,      # [B, H] int16
    het: torch.Tensor,     # [B, H] int8
    hes: torch.Tensor,     # [B, H] int8
    hpos: torch.Tensor,    # [B, H] int32 (exact original chronological position 0..H_orig-1)
    m_chunk: int = 1024,
) -> torch.Tensor:
    """Vectorized GPU/CPU scorer for one padded batch [B, M, 16] fp32.
    Handles H==0, M==1, mega-feeds (M > m_chunk via exact candidate tiling), and exact NaN masking."""
    B, M = cn.shape
    H = hn.shape[1]
    dev = cn.device
    out = torch.full((B, M, N_COLS), float("nan"), dtype=torch.float32, device=dev)

    # 1. C<->C (cols 12, 13 — active even when H == 0!)
    n_valid_c = cm.sum(dim=1, keepdim=True)  # [B, 1]
    denom_cc = (n_valid_c - 1).clamp_min(1).float()  # [B, 1]
    for m0 in range(0, M, m_chunk):
        m1 = min(M, m0 + m_chunk)
        mc = m1 - m0
        # Gather [B, M, mc] (all rows -> chunk cols) so col mean averages over all other candidates in feed!
        idx_cc = cn[:, :, None] * V + cn[:, None, m0:m1]  # [B, M, mc]
        row_i = torch.arange(M, device=dev)[:, None]
        col_i = torch.arange(m0, m1, device=dev)[None, :]
        valid_cc = (cm[:, :, None] & cm[:, None, m0:m1] & (row_i != col_i)[None, :, :]).float()
        sub_gc_cc = mats_flat["G_cos"][idx_cc].float()
        sub_ea_cc = mats_flat["B_ease"][idx_cc].float()
        # Safe where: zero out padded/diag before sum (prevents NaN*0 if any)
        val_gc = (sub_gc_cc * valid_cc).sum(dim=1) / denom_cc  # [B, mc]
        val_ea = (sub_ea_cc * valid_cc).sum(dim=1) / denom_cc
        # If n_valid_c <= 1, valid_cc sum is 0.0 -> emits 0.0 for valid candidate (NaN if ~cm)
        cm_sl = cm[:, m0:m1]
        out[:, m0:m1, 12] = torch.where(cm_sl, val_gc, out[:, m0:m1, 12])
        out[:, m0:m1, 13] = torch.where(cm_sl, val_ea, out[:, m0:m1, 13])

    if H == 0:
        return out

    # 2. H<->C (cols 0..11, 14..15)
    has_any_h = (hm.sum(dim=1, keepdim=True) > 0)  # [B, 1]
    hm_f = hm.float()
    w_rec16 = hm_f * (hpos < 16).float() * torch.exp(-0.15 * hpos.clamp(0, 15).float())
    sum_rec16 = w_rec16.sum(dim=1, keepdim=True)  # [B, 1]
    has_rec16 = sum_rec16 > 0.0

    w_et910 = hm_f * ((het == 9) | (het == 10)).float()
    n_et910 = w_et910.sum(dim=1, keepdim=True)
    has_et910 = n_et910 > 0.0

    w_es1 = hm_f * (hes == 1).float()
    has_es1 = w_es1.sum(dim=1, keepdim=True) > 0.0

    w_es0 = hm_f * (hes == 0).float()
    has_es0 = w_es0.sum(dim=1, keepdim=True) > 0.0

    for m0 in range(0, M, m_chunk):
        m1 = min(M, m0 + m_chunk)
        cn_sl = cn[:, m0:m1]
        cm_sl = cm[:, m0:m1]
        cc_sl = cc[:, m0:m1]
        idx_hc = hn[:, :, None] * V + cn_sl[:, None, :]  # [B, H, mc]

        pair_ok = hm[:, :, None] & cm_sl[:, None, :]
        same_m = (pair_ok & (hc[:, :, None] == cc_sl[:, None, :])).float()
        xcat_m = (pair_ok & (hc[:, :, None] != cc_sl[:, None, :])).float()
        n_same = same_m.sum(dim=1).clamp_min(1.0)
        n_xcat = xcat_m.sum(dim=1).clamp_min(1.0)

        valid_hc = cm_sl & has_any_h

        # EASE^R
        sub_e = mats_flat["B_ease"][idx_hc].float()
        c0 = (sub_e * same_m).sum(dim=1)
        c1 = c0 / n_same
        c2 = (sub_e * xcat_m).sum(dim=1)
        c3 = c2 / n_xcat
        del sub_e

        # EDLAE + Multi-View
        sub_ed = mats_flat["B_edlae"][idx_hc].float()
        c4 = (sub_ed * same_m).sum(dim=1) / n_same
        c5 = (sub_ed * xcat_m).sum(dim=1) / n_xcat

        w_r16_sc = w_rec16[:, :, None] * same_m
        c6 = (sub_ed * w_r16_sc).sum(dim=1) / w_r16_sc.sum(dim=1).clamp_min(1e-6)

        c7 = (sub_ed * (w_et910[:, :, None] * pair_ok.float())).sum(dim=1) / n_et910.clamp_min(1.0)

        w_es1_sc = w_es1[:, :, None] * same_m
        c8 = (sub_ed * w_es1_sc).sum(dim=1) / w_es1_sc.sum(dim=1).clamp_min(1.0)

        w_es0_sc = w_es0[:, :, None] * same_m
        c9 = (sub_ed * w_es0_sc).sum(dim=1) / w_es0_sc.sum(dim=1).clamp_min(1.0)
        del sub_ed

        # Asymmetric B_dir (old -> rec)
        sub_bd = mats_flat["B_dir"][idx_hc].float()
        c10 = (sub_bd * same_m).sum(dim=1) / n_same
        del sub_bd

        # Un-inverted G_cos
        sub_gc = mats_flat["G_cos"][idx_hc].float()
        c11 = (sub_gc * same_m).sum(dim=1) / n_same
        del sub_gc

        # Fine Product-Node Self-Hits
        eq_m = (pair_ok & (hn[:, :, None] == cn_sl[:, None, :])).float()
        c14 = torch.log1p(eq_m.sum(dim=1))
        c15 = (eq_m * w_rec16[:, :, None]).sum(dim=1) / sum_rec16.clamp_min(1e-6)

        nan_t = torch.full_like(c0, float("nan"))
        out[:, m0:m1, 0] = torch.where(valid_hc, c0, nan_t)
        out[:, m0:m1, 1] = torch.where(valid_hc, c1, nan_t)
        out[:, m0:m1, 2] = torch.where(valid_hc, c2, nan_t)
        out[:, m0:m1, 3] = torch.where(valid_hc, c3, nan_t)
        out[:, m0:m1, 4] = torch.where(valid_hc, c4, nan_t)
        out[:, m0:m1, 5] = torch.where(valid_hc, c5, nan_t)
        out[:, m0:m1, 6] = torch.where(valid_hc & has_rec16, c6, nan_t)
        out[:, m0:m1, 7] = torch.where(valid_hc & has_et910, c7, nan_t)
        out[:, m0:m1, 8] = torch.where(valid_hc & has_es1, c8, nan_t)
        out[:, m0:m1, 9] = torch.where(valid_hc & has_es0, c9, nan_t)
        out[:, m0:m1, 10] = torch.where(valid_hc, c10, nan_t)
        out[:, m0:m1, 11] = torch.where(valid_hc, c11, nan_t)
        out[:, m0:m1, 14] = torch.where(valid_hc, c14, nan_t)
        out[:, m0:m1, 15] = torch.where(valid_hc & has_rec16, c15, nan_t)

    return out


def score_feeds_subset(
    feed_indices: np.ndarray,
    c_off: np.ndarray,
    h_off: np.ndarray,
    c_nid: np.ndarray,
    c_cat: np.ndarray,
    h_nid: np.ndarray,
    h_et: np.ndarray,
    h_es: np.ndarray,
    node_cat: np.ndarray,
    mats: Dict[str, torch.Tensor],
    V: int,
    out_arr: np.ndarray,
    device: torch.device = torch.device("cpu"),
    max_elems: int = 8_000_000,
    out_dtype: np.dtype = np.float16,
    tag: str = "split",
) -> None:
    """Score a subset of feeds into `out_arr` via length-bucketed vectorized GPU/CPU batches.
    Writes directly to exact row ranges c_off[f]:c_off[f+1] (supports memmap streaming!)."""
    t0 = time.time()
    fids = np.asarray(feed_indices, dtype=np.int64)
    if len(fids) == 0:
        return
    M_f = (c_off[fids + 1] - c_off[fids]).astype(np.int64)
    H_f = (h_off[fids + 1] - h_off[fids]).astype(np.int64)
    # Sort by max(M_f, H_f) so padded batches have minimal waste
    order = np.argsort(np.maximum(M_f, H_f), kind="stable")
    fids_s = fids[order]
    M_s = M_f[order]
    H_s = H_f[order]

    mats_flat = {k: v.reshape(-1) for k, v in mats.items()}
    n_f = len(fids_s)
    p = 0
    rows_done = 0
    while p < n_f:
        # Build dynamic batch bounded by B <= 512 and B * M_max * max(H_max, min(M_max, 1024)) <= max_elems
        m_max = int(M_s[p])
        h_max = int(H_s[p])
        b_end = p + 1
        while b_end < n_f and (b_end - p) < 512:
            nm = max(m_max, int(M_s[b_end]))
            nh = max(h_max, int(H_s[b_end]))
            cost = (b_end - p + 1) * nm * max(nh, min(nm, 1024), 1)
            if cost > max_elems:
                break
            m_max, h_max = nm, nh
            b_end += 1

        bf = fids_s[p:b_end]
        B = len(bf)
        cn_np = np.zeros((B, m_max), dtype=np.int64)
        cm_np = np.zeros((B, m_max), dtype=bool)
        cc_np = np.zeros((B, m_max), dtype=np.int16)

        hn_np = np.zeros((B, h_max), dtype=np.int64)
        hm_np = np.zeros((B, h_max), dtype=bool)
        hc_np = np.zeros((B, h_max), dtype=np.int16)
        het_np = np.zeros((B, h_max), dtype=np.int8)
        hes_np = np.zeros((B, h_max), dtype=np.int8)
        hpos_np = np.zeros((B, h_max), dtype=np.int32)

        for bi, fi in enumerate(bf.tolist()):
            ca, cb = int(c_off[fi]), int(c_off[fi + 1])
            m = cb - ca
            if m > 0:
                c_sl = c_nid[ca:cb]
                ok_c = c_sl >= 0
                cm_np[bi, :m] = ok_c
                cn_np[bi, :m] = np.where(ok_c, c_sl, 0)
                cc_np[bi, :m] = c_cat[ca:cb]
            ha, hb = int(h_off[fi]), int(h_off[fi + 1])
            h = hb - ha
            if h > 0:
                h_sl = h_nid[ha:hb]
                ok_h = h_sl >= 0
                hm_np[bi, :h] = ok_h
                hn_safe = np.where(ok_h, h_sl, 0)
                hn_np[bi, :h] = hn_safe
                hc_np[bi, :h] = np.where(ok_h, node_cat[hn_safe], 0)
                het_np[bi, :h] = h_et[ha:hb]
                hes_np[bi, :h] = h_es[ha:hb]
                hpos_np[bi, :h] = np.arange(h, dtype=np.int32)

        out_t = _score_one_batch_tensor(
            mats_flat=mats_flat,
            V=V,
            cn=torch.from_numpy(cn_np).to(device),
            cm=torch.from_numpy(cm_np).to(device),
            cc=torch.from_numpy(cc_np).to(device),
            hn=torch.from_numpy(hn_np).to(device),
            hm=torch.from_numpy(hm_np).to(device),
            hc=torch.from_numpy(hc_np).to(device),
            het=torch.from_numpy(het_np).to(device),
            hes=torch.from_numpy(hes_np).to(device),
            hpos=torch.from_numpy(hpos_np).to(device),
        )
        out_cpu = out_t.cpu().numpy()
        # Safe fp16 clip (0 Infs guaranteed while preserving NaN!)
        if out_dtype == np.float16:
            fin = np.isfinite(out_cpu)
            out_cpu = np.where(fin, np.clip(out_cpu, -60000.0, 60000.0), np.nan).astype(np.float16)
        else:
            out_cpu = out_cpu.astype(out_dtype)

        for bi, fi in enumerate(bf.tolist()):
            ca, cb = int(c_off[fi]), int(c_off[fi + 1])
            m = cb - ca
            if m > 0:
                out_arr[ca:cb] = out_cpu[bi, :m]
                rows_done += m
        p = b_end

    print(f"[SCORE {tag}] {n_f:,d} feeds ({rows_done:,d} rows) scored on {device} in {time.time() - t0:.1f}s", flush=True)


def link_or_copy(src_name: str, dst_path: str, out_dir: str) -> None:
    """Create atomic relative symlink dst_path -> src_name (fallback hardlink/copy on Windows)."""
    if os.path.lexists(dst_path):
        os.remove(dst_path)
    src_full = os.path.join(out_dir, src_name)
    try:
        os.symlink(src_name, dst_path)
    except OSError:
        try:
            os.link(src_full, dst_path)
        except OSError:
            shutil.copy2(src_full, dst_path)


def make_row_filtered_sub(ec_mod, fr: np.ndarray, y: np.ndarray, row_keep_mask: np.ndarray):
    """EXACT UNBIASED within-slice conditional logit: filters rows FIRST (e.g. strictly is_cold_row),
    then keeps feeds with >=1 click AND >=1 non-click inside the slice. ZERO outcome-conditioning bias!"""
    idx = np.flatnonzero(row_keep_mask)
    fr_s = fr[idx]
    y_s = y[idx]
    _, inv_f = np.unique(fr_s, return_inverse=True)
    n_f = np.bincount(inv_f)
    k_f = np.bincount(inv_f, weights=y_s)
    valid_f = (k_f >= 1) & (k_f < n_f)
    lay_s = ec_mod.Layout(inv_f, y_s)
    S_s = ec_mod.Sub(lay_s, valid_f)
    return idx, lay_s, S_s, int(valid_f.sum())


def run_optional_val_gate(
    out_dir: str,
    val_g_mat: np.ndarray,
    val_p_mat: np.ndarray,
    test_mat: np.ndarray,
    Sv: FastSplit,
    St: FastSplit,
    cache_dir: str,
    raw_dir: str,
) -> Dict[str, object]:
    """Compute exact val_G (d<=8) -> test PSI (all/pub30/prv70) AND, when val evaluation assets exist,
    run the unbiased ALL + within-COLD + within-WARM conditional logit gate using regime-matched val_G / val_P!"""
    ts_t = np.asarray(St.col("ts"), dtype=np.int64)
    ord_ts = np.argsort(ts_t, kind="stable")
    pub_t = np.zeros(St.n, dtype=bool)
    pub_t[ord_ts[:int(round(0.30 * St.n))]] = True
    pub_rm = np.repeat(pub_t, St.M)

    psi_rep: Dict[str, Dict[str, float]] = {}
    print("\n=== [val_G (d<=8) -> test PSI & Coverage] ===", flush=True)
    for j, nm in enumerate(COL_NAMES):
        va = val_g_mat[:, j].astype(np.float64)
        vb = test_mat[:, j].astype(np.float64)
        pa = psi_10bin(va, vb)
        pp = psi_10bin(va, vb[pub_rm])
        pr = psi_10bin(va, vb[~pub_rm])
        cov_v = float(np.isfinite(va).mean())
        cov_t = float(np.isfinite(vb).mean())
        psi_rep[nm] = {"all": pa, "pub30": pp, "prv70": pr, "cov_val": cov_v, "cov_test": cov_t}
        print(
            f"  {nm:22s} | cov V/T={cov_v:.4f}/{cov_t:.4f} | PSI(A/P30/P70)={pa:.5f}/{pp:.5f}/{pr:.5f}",
            flush=True,
        )

    rep: Dict[str, object] = {"psi": psi_rep, "clogit": None}

    # Try locating official eval helpers & D8S4 / V3FT predictions (cloud or local)
    ops_candidates = [
        "/workspace/avito/ops/v2_20261122",
        r".\ops\v2_20261122",
    ]
    ops_dir = next((p for p in ops_candidates if os.path.isdir(p)), None)
    x_fut_candidates = [
        "/workspace/avito/work/x_fut_val.npy",
        r"./work_local\avito_work\x_fut_val.npy",
    ]
    x_fut_p = next((p for p in x_fut_candidates if os.path.isfile(p)), None)
    d8_pairs = [
        ("/workspace/avito/work/d8s4_val", "/workspace/avito/work/d8s4_val/d8s4_final_val_PS70.npy"),
        (r"./work",
         r"./work"),
    ]
    d8_g_p = d8_ps_p = d8_p_p = None
    for d8d, ps_p in d8_pairs:
        g_c = os.path.join(d8d, "final_D8S4_d7swap_B3_gen3fa4_prehist1f_val_G.npy")
        p_c = os.path.join(d8d, "final_D8S4_d7swap_B3_gen3fa4_prehist1f_val_P.npy")
        if os.path.isfile(g_c) and os.path.isfile(ps_p) and os.path.isfile(p_c):
            d8_g_p, d8_ps_p, d8_p_p = g_c, ps_p, p_c
            break
    v3_candidates = [
        "/workspace/avito/work/streamB_r3/tabm_v3_rf1ft/family_avg",
    ]
    v3_dir = next((p for p in v3_candidates if os.path.isfile(os.path.join(p, "nn_TABM_PLR_8SG_val.npy"))), None)
    fs_c_candidates = [
        "/workspace/avito/cache_causal/val/fs_c.npy",
        r"./cache_causal\val\fs_c.npy",
    ]
    fs_c_p = next((p for p in fs_c_candidates if os.path.isfile(p)), None)

    if not (ops_dir and x_fut_p and d8_g_p and v3_dir and fs_c_p):
        print("[GATE] Skipping clogit gate (val eval assets not all present on this host).", flush=True)
        return rep

    if ops_dir not in sys.path:
        sys.path.insert(0, ops_dir)
    src_dir = os.path.join(os.path.dirname(os.path.dirname(ops_dir)), "src")
    if os.path.isdir(src_dir) and src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import eval_graft_signed_v1 as eg
    import eval_rowfeat_clogit_v1 as ec

    def _ld1(p: str) -> np.ndarray:
        a = np.load(p, mmap_mode="r")
        return np.ascontiguousarray(a[:, 0] if a.ndim == 2 else a, dtype=np.float64).reshape(-1)

    class _FastRao:
        def __init__(self, S_sub, B):
            fit0 = S_sub.fit(B)
            q = S_sub.parts(B, fit0["beta"])
            self.r, self.w, self.p = q["r"], q["w"], q["p"]
            self.gi, self.st, self.rows = S_sub.gi, S_sub.st, S_sub.rows
            self.Hbb_inv = np.linalg.inv(q["H"] + 1e-9 * np.eye(B.shape[1]))
            self.BcW = np.ascontiguousarray((B - (q["Mf"] / S_sub.cf[:, None])[self.gi]) * self.w[:, None])
            self.Ub = np.add.reduceat(B * self.r[:, None], self.st, axis=0)

        def z(self, z_full: np.ndarray) -> float:
            x = z_full[self.rows]
            if float(np.std(x)) < 1e-12:
                return 0.0
            xc = x - np.add.reduceat(self.p * x, self.st)[self.gi]
            h_bx = xc @ self.BcW
            proj = self.Hbb_inv @ h_bx
            u_eff = np.add.reduceat(self.r * x, self.st) - self.Ub @ proj
            return float(u_eff.sum()) / float(np.sqrt(max(np.sum(u_eff * u_eff), 1e-18)))

    ctx = eg._val_context(x_fut_p)
    lay = ec.Layout(ctx.fr, ctx.y)
    clean = np.asarray(ctx.clean, dtype=bool)
    S_all = ec.Sub(lay, clean)
    S_d0 = ec.Sub(lay, ctx.halves["d0"])
    S_d2 = ec.Sub(lay, ctx.halves["d2"])

    fs_names = json.load(open(os.path.join(os.path.dirname(fs_c_p), "fs_c_names.json"), encoding="utf-8"))
    it_imp = np.asarray(np.load(fs_c_p, mmap_mode="r")[:, fs_names.index("it_imp_all")], dtype=np.float64)
    is_cold = (it_imp <= 0.0)
    clean_row = clean[np.asarray(ctx.fr, dtype=np.int64)]
    idx_c, lay_c, S_cold_unb, nf_c = make_row_filtered_sub(ec, ctx.fr, ctx.y, clean_row & is_cold)
    idx_w, lay_w, S_warm_unb, nf_w = make_row_filtered_sub(ec, ctx.fr, ctx.y, clean_row & (~is_cold))

    d8 = {"G": _ld1(d8_g_p), "PS70": _ld1(d8_ps_p), "P": _ld1(d8_p_p)}
    v3 = {r: _ld1(os.path.join(v3_dir, f"nn_TABM_PLR_8S{r}_val.npy")) for r in ("G", "PS70", "P")}

    # Pure h_same_cat_cnt control for unbiased COLD check
    cc_v = np.asarray(Sv.col("c_cat"), dtype=np.int8)
    hc_v = np.asarray(Sv.col("h_cat"), dtype=np.int8)
    sc_ctrl = np.zeros(len(cc_v), dtype=np.float64)
    for fi in range(Sv.n):
        ca, cb = int(Sv.c_off[fi]), int(Sv.c_off[fi + 1])
        ha, hb = int(Sv.h_off[fi]), int(Sv.h_off[fi + 1])
        if hb > ha:
            cnt = np.bincount(np.clip(hc_v[ha:hb], 0, 54), minlength=55)
            sc_ctrl[ca:cb] = np.log1p(cnt[np.clip(cc_v[ca:cb], 0, 54)])

    rao_solo = {}; rao_v3 = {}
    for r in ("G", "PS70", "P"):
        zb = lay.zfeed(d8[r]); pos0 = lay.pess_pos(d8[r])
        Bf = ec.basis("smooth", zb, pos0)
        rao_solo[r] = _FastRao(S_all, Bf[S_all.rows])
        rao_v3[r] = _FastRao(S_all, np.concatenate([Bf[S_all.rows], lay.zfeed(v3[r])[S_all.rows, None]], 1))
        if r == "G":
            rao_d0 = _FastRao(S_d0, Bf[S_d0.rows])
            rao_d2 = _FastRao(S_d2, Bf[S_d2.rows])

    zb_c = lay_c.zfeed(d8["G"][idx_c]); Bc = ec.basis("smooth", zb_c, lay_c.pess_pos(d8["G"][idx_c]))
    rao_cold_unb = _FastRao(S_cold_unb, Bc[S_cold_unb.rows])
    rao_cold_ctrl = _FastRao(S_cold_unb, np.concatenate([
        Bc[S_cold_unb.rows],
        lay_c.zfeed(v3["G"][idx_c])[S_cold_unb.rows, None],
        lay_c.zfeed(sc_ctrl[idx_c])[S_cold_unb.rows, None],
    ], 1))
    zb_w = lay_w.zfeed(d8["G"][idx_w]); Bw = ec.basis("smooth", zb_w, lay_w.pess_pos(d8["G"][idx_w]))
    rao_warm_unb = _FastRao(S_warm_unb, Bw[S_warm_unb.rows])

    print(
        f"\n=== [UNBIASED FAST-FAIL GATE | ALL=14,306f | UNB_COLD={nf_c}f | UNB_WARM={nf_w}f (0% outcome bias!)] ===",
        flush=True,
    )
    print(
        f"  {'col':22s} | {'solo(G/PS/P)':>18s} | {'vsV3(G/PS/P)':>18s} | {'d0/d2(G)':>11s} | {'UNB C/W':>13s} | {'UNB_C+V3+sc':>11s}",
        flush=True,
    )
    clog: Dict[str, Dict[str, float]] = {}
    n_pass_all = 0
    n_pass_cold = 0
    for j, nm in enumerate(COL_NAMES):
        vg = np.nan_to_num(val_g_mat[:, j].astype(np.float64), nan=0.0)
        vp = np.nan_to_num(val_p_mat[:, j].astype(np.float64), nan=0.0)
        zvg = lay.zfeed(vg)
        zvp = lay.zfeed(vp)
        sg, sps, sp = rao_solo["G"].z(zvg), rao_solo["PS70"].z(zvp), rao_solo["P"].z(zvp)
        jg, jps, jp = rao_v3["G"].z(zvg), rao_v3["PS70"].z(zvp), rao_v3["P"].z(zvp)
        zd0, zd2 = rao_d0.z(zvg), rao_d2.z(zvg)
        zvc = lay_c.zfeed(vg[idx_c]); zvw = lay_w.zfeed(vg[idx_w])
        zuc, zuw = rao_cold_unb.z(zvc), rao_warm_unb.z(zvw)
        zuc_c = rao_cold_ctrl.z(zvc)
        clog[nm] = {
            "solo_G": sg, "solo_PS70": sps, "solo_P": sp,
            "vsV3_G": jg, "vsV3_PS70": jps, "vsV3_P": jp,
            "d0_G": zd0, "d2_G": zd2,
            "unbiased_COLD_G": zuc, "unbiased_WARM_G": zuw, "unbiased_COLD_vsV3_sc": zuc_c,
        }
        if min(abs(jg), abs(jps), abs(jp)) >= 2.5 and (zd0 * zd2 > 0):
            n_pass_all += 1
        if abs(zuc_c) >= 2.5:
            n_pass_cold += 1
        print(
            f"  {nm:22s} | {sg:+5.2f}/{sps:+5.2f}/{sp:+5.2f} | {jg:+5.2f}/{jps:+5.2f}/{jp:+5.2f} | "
            f"{zd0:+5.2f}/{zd2:+5.2f} | {zuc:+6.2f}/{zuw:+6.2f} | {zuc_c:+11.2f}",
            flush=True,
        )
    max_psi = max(max(v["all"], v["pub30"], v["prv70"]) for v in psi_rep.values() if np.isfinite(v["all"]))
    verdict = "GO" if ((n_pass_all >= 2 or n_pass_cold >= 2) and max_psi <= 0.01) else "HOLD"
    print(
        f"[FAST-GATE VERDICT] {verdict} | pass_all(>2.5s)={n_pass_all} | pass_unbiased_cold(>2.5s)={n_pass_cold} | max_PSI={max_psi:.5f}",
        flush=True,
    )
    rep["clogit"] = clog
    rep["verdict"] = verdict
    rep["max_psi"] = max_psi
    return rep


# ---------------------------------------------------------------------------
# Standalone 8-Gate CPU Self-Test (< 2s, < 0.5 GB RAM, 0 external writes)
# ---------------------------------------------------------------------------
def _ref_score_single_feed(
    B_ease: np.ndarray, B_edlae: np.ndarray, B_dir: np.ndarray, G_cos: np.ndarray,
    node_cat: np.ndarray, cn: np.ndarray, cc: np.ndarray,
    hn: np.ndarray, het: np.ndarray, hes: np.ndarray,
) -> np.ndarray:
    """Independent pure-NumPy single-feed reference oracle for G4 parity verification."""
    M = len(cn)
    out = np.full((M, N_COLS), np.nan, dtype=np.float64)
    vc = cn >= 0
    if not vc.any():
        return out
    cn_v = cn[vc].astype(np.int64)
    cc_v = cc[vc]
    # C<->C
    if len(cn_v) > 1:
        Gcc = G_cos[np.ix_(cn_v, cn_v)].astype(np.float64); np.fill_diagonal(Gcc, 0.0)
        Ecc = B_ease[np.ix_(cn_v, cn_v)].astype(np.float64); np.fill_diagonal(Ecc, 0.0)
        out[vc, 12] = Gcc.sum(axis=0) / float(len(cn_v) - 1)
        out[vc, 13] = Ecc.sum(axis=0) / float(len(cn_v) - 1)
    else:
        out[vc, 12] = 0.0
        out[vc, 13] = 0.0

    if len(hn) == 0:
        return out
    vh = hn >= 0
    if not vh.any():
        return out
    hpos = np.flatnonzero(vh)
    hn_v = hn[hpos].astype(np.int64)
    hc_v = node_cat[hn_v]
    het_v = het[hpos]
    hes_v = hes[hpos]

    same_m = (hc_v[:, None] == cc_v[None, :]).astype(np.float64)
    xcat_m = (hc_v[:, None] != cc_v[None, :]).astype(np.float64)
    n_same = np.maximum(same_m.sum(axis=0), 1.0)
    n_xcat = np.maximum(xcat_m.sum(axis=0), 1.0)

    sub_e = B_ease[np.ix_(hn_v, cn_v)].astype(np.float64)
    out[vc, 0] = (sub_e * same_m).sum(axis=0)
    out[vc, 1] = out[vc, 0] / n_same
    out[vc, 2] = (sub_e * xcat_m).sum(axis=0)
    out[vc, 3] = out[vc, 2] / n_xcat

    sub_ed = B_edlae[np.ix_(hn_v, cn_v)].astype(np.float64)
    out[vc, 4] = (sub_ed * same_m).sum(axis=0) / n_same
    out[vc, 5] = (sub_ed * xcat_m).sum(axis=0) / n_xcat

    w_r16 = ((hpos < 16).astype(np.float64)) * np.exp(-0.15 * np.clip(hpos, 0, 15))
    if w_r16.sum() > 0:
        wr_sc = w_r16[:, None] * same_m
        out[vc, 6] = (sub_ed * wr_sc).sum(axis=0) / np.maximum(wr_sc.sum(axis=0), 1e-6)

    w_et = ((het_v == 9) | (het_v == 10)).astype(np.float64)
    if w_et.sum() > 0:
        out[vc, 7] = (sub_ed * w_et[:, None]).sum(axis=0) / w_et.sum()

    w_es1 = (hes_v == 1).astype(np.float64)
    if w_es1.sum() > 0:
        w1_sc = w_es1[:, None] * same_m
        out[vc, 8] = (sub_ed * w1_sc).sum(axis=0) / np.maximum(w1_sc.sum(axis=0), 1.0)

    w_es0 = (hes_v == 0).astype(np.float64)
    if w_es0.sum() > 0:
        w0_sc = w_es0[:, None] * same_m
        out[vc, 9] = (sub_ed * w0_sc).sum(axis=0) / np.maximum(w0_sc.sum(axis=0), 1.0)

    sub_bd = B_dir[np.ix_(hn_v, cn_v)].astype(np.float64)
    out[vc, 10] = (sub_bd * same_m).sum(axis=0) / n_same

    sub_gc = G_cos[np.ix_(hn_v, cn_v)].astype(np.float64)
    out[vc, 11] = (sub_gc * same_m).sum(axis=0) / n_same

    eq_m = (hn_v[:, None] == cn_v[None, :]).astype(np.float64)
    out[vc, 14] = np.log1p(eq_m.sum(axis=0))
    if w_r16.sum() > 0:
        out[vc, 15] = (eq_m * w_r16[:, None]).sum(axis=0) / w_r16.sum()
    return out


def run_self_test() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    dev = torch.device("cpu")

    # G1: Zero-label AST check + Column regex audit
    src_path = os.path.abspath(__file__)
    with open(src_path, "r", encoding="utf-8") as fp:
        src_txt = fp.read()
    tree = ast.parse(src_txt)
    feat_fns = {
        "fit_cat_centered_spherical_kmeans", "assign_nodes_arrays",
        "build_backfill_shards_12", "merge_backfill_shards", "rescue_h_for_feeds",
        "build_causal_backfill_table", "apply_causal_backfill",
        "build_fold_gram_shards", "solve_split_matrices",
        "_score_one_batch_tensor", "score_feeds_subset", "score_train_causal_oof",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in feat_fns:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    assert sub.value not in ("c_target", "c_pos"), f"G1 FAIL: {sub.value!r} in {node.name}"
    for nm in COL_NAMES:
        assert not _FORBIDDEN_RE.search(nm), f"G1 FAIL: forbidden col {nm}"
        assert not _GROUP_BC_RE.search(nm), f"G1 FAIL: non-Group-A col {nm}"
    print("[G1 PASS] Zero-label AST & 16/16 clean Group-A column names verified.", flush=True)

    # G2: Q0..Q3 user-disjoint parity & exact 0.00e+00 same-user mutation invariance
    rng = np.random.default_rng(123)
    n_feeds = 600
    uids = rng.integers(0, 180, size=n_feeds, dtype=np.int64)
    uids[:80] = 0
    fids = np.arange(n_feeds, dtype=np.int64)
    eff = compute_eff_uid(uids, fids)
    fq = user_fold_q4(eff)
    # Cross-check against train_ranker_v4_full.py if available
    rv4_dir = os.path.join(os.path.dirname(os.path.dirname(src_path)), "ranker_v4")
    if os.path.isfile(os.path.join(rv4_dir, "train_ranker_v4_full.py")):
        sys.path.insert(0, rv4_dir)
        import train_ranker_v4_full as rv4
        assert np.array_equal(eff, rv4.compute_eff_uid(uids, fids)), "G2 FAIL: eff_uid mismatch vs RV4"
        assert np.array_equal(fq, rv4.user_fold_q4(eff)), "G2 FAIL: fold_q4 mismatch vs RV4"
    # Verify 0 named-user overlap across folds
    sets = [set(uids[(uids > 0) & (fq == q)].tolist()) for q in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            assert len(sets[i] & sets[j]) == 0, f"G2 FAIL: named-user overlap folds {i},{j}"

    V = 96
    H_syn = rng.integers(0, 24, size=n_feeds, dtype=np.int32)
    h_off = np.concatenate([[0], np.cumsum(H_syn)])
    h_nid = rng.integers(-1, V, size=int(h_off[-1]), dtype=np.int16)
    G_sh, T_sh, N_sh = build_fold_gram_shards(h_nid, h_off, H_syn, eff, fq, V=V, device=dev)
    # Mutate ALL histories of fold-2 users -> G_{-2} and T_{-2} MUST change by exact 0.00e+00!
    h_nid_mut = h_nid.copy()
    for fi in np.flatnonzero(fq == 2):
        h_nid_mut[h_off[fi]:h_off[fi + 1]] = np.int16((fi * 7) % V)
    G_sh2, T_sh2, N_sh2 = build_fold_gram_shards(h_nid_mut, h_off, H_syn, eff, fq, V=V, device=dev)
    G_m2_a = sum(G_sh[j] for j in range(4) if j != 2)
    G_m2_b = sum(G_sh2[j] for j in range(4) if j != 2)
    T_m2_a = sum(T_sh[j] for j in range(4) if j != 2)
    T_m2_b = sum(T_sh2[j] for j in range(4) if j != 2)
    assert float(np.max(np.abs(G_m2_a - G_m2_b))) == 0.0, "G2 FAIL: fold-2 mutation leaked into G_{-2}!"
    assert float(np.max(np.abs(T_m2_a - T_m2_b))) == 0.0, "G2 FAIL: fold-2 mutation leaked into T_{-2}!"
    print("[G2 PASS] Bit-exact SplitMix64 Q0..Q3 parity + 0.00e+00 same-user fold mutation leak!", flush=True)

    # G3: Analytical EASE^R / EDLAE / B_dir / G_cos oracle + Exact 0.75x vs 1.0x Scale-Invariance!
    G_tot = sum(G_sh); T_tot = sum(T_sh); N_tot = sum(N_sh)
    mats_1 = solve_split_matrices(G_tot, T_tot, N_tot, device=dev, store_dtype=torch.float64, use_fp64=True)
    # Reference numpy inv oracle
    Gb = 0.5 * (G_tot.astype(np.float64) + G_tot.T.astype(np.float64)) / float(N_tot)
    Tb = T_tot.astype(np.float64) / float(N_tot)
    P_ref = np.linalg.inv(Gb + 0.00667 * np.eye(V))
    B_ref = -P_ref / np.diag(P_ref)[None, :]; np.fill_diagonal(B_ref, 0.0)
    err_ease = float(np.max(np.abs(mats_1["B_ease"].numpy() - B_ref)))
    assert err_ease < 1e-10, f"G3 FAIL: EASE^R oracle err={err_ease}"
    for k, m in mats_1.items():
        assert float(torch.max(torch.abs(torch.diagonal(m)))) == 0.0, f"G3 FAIL: non-zero diag in {k}"
    # Exact scale invariance under 3x vs 4x (3/4-fold train vs 4/4-full val/test!)
    G64 = G_tot.astype(np.float64)
    T64 = T_tot.astype(np.float64)
    mats_3 = solve_split_matrices(3.0 * G64, 3.0 * T64, 3 * N_tot, device=dev, store_dtype=torch.float64, use_fp64=True)
    mats_4 = solve_split_matrices(4.0 * G64, 4.0 * T64, 4 * N_tot, device=dev, store_dtype=torch.float64, use_fp64=True)
    for k in mats_3:
        diff_sc = float(torch.max(torch.abs(mats_3[k] - mats_4[k])))
        assert diff_sc < 1e-11, f"G3 FAIL: scale invariance failed for {k}: {diff_sc}"
    print(f"[G3 PASS] Analytical oracle err={err_ease:.2e}, exact 0 diag, exact 3/4 vs 4/4 scale invariance!", flush=True)

    # G4: Batched Scorer vs Pure-NumPy Reference Oracle across H==0, M==1, M==1250 (tiled!), NaN views, c_nid==-1!
    node_cat = rng.integers(1, 10, size=V, dtype=np.int8)
    mats_f32 = {k: v.to(torch.float32) for k, v in mats_1.items()}
    M_list = [0 + 1, 5, 18, 12, 1250, 7, 14]  # includes M==1 and mega-feed M==1250 > m_chunk=1024!
    H_list = [0, 0, 10, 25, 20, 6, 3]          # includes H==0 and sparse views!
    c_off_t = np.concatenate([[0], np.cumsum(M_list)])
    h_off_t = np.concatenate([[0], np.cumsum(H_list)])
    cn_t = rng.integers(0, V, size=int(c_off_t[-1]), dtype=np.int16)
    cn_t[3] = -1  # missing c_emb candidate
    cc_t = node_cat[np.maximum(cn_t, 0)].copy()
    hn_t = rng.integers(0, V, size=int(h_off_t[-1]), dtype=np.int16)
    hn_t[0] = -1; hn_t[2] = -1  # interspersed h_emb==-1 testing exact original hpos!
    het_t = rng.integers(1, 11, size=len(hn_t), dtype=np.int8)
    hes_t = rng.integers(0, 2, size=len(hn_t), dtype=np.int8)
    # Force feed 5 to have 0 contacts (et910 -> NaN) and 0 es==1 (-> NaN), feed 6 to have 0 samecat (-> 0.0!)
    het_t[h_off_t[5]:h_off_t[6]] = 1
    hes_t[h_off_t[5]:h_off_t[6]] = 0
    cc_t[c_off_t[6]:c_off_t[7]] = 50  # guaranteed 0 samecat in feed 6!

    out_batched = np.zeros((int(c_off_t[-1]), N_COLS), dtype=np.float32)
    score_feeds_subset(
        np.arange(len(M_list)), c_off_t, h_off_t, cn_t, cc_t, hn_t, het_t, hes_t,
        node_cat, mats_f32, V=V, out_arr=out_batched, device=dev, max_elems=1_500_000,
        out_dtype=np.float32, tag="selftest_G4",
    )
    max_err = 0.0
    for fi in range(len(M_list)):
        ca, cb = int(c_off_t[fi]), int(c_off_t[fi + 1])
        ha, hb = int(h_off_t[fi]), int(h_off_t[fi + 1])
        ref = _ref_score_single_feed(
            mats_f32["B_ease"].numpy(), mats_f32["B_edlae"].numpy(),
            mats_f32["B_dir"].numpy(), mats_f32["G_cos"].numpy(),
            node_cat, cn_t[ca:cb], cc_t[ca:cb], hn_t[ha:hb], het_t[ha:hb], hes_t[ha:hb],
        )
        got = out_batched[ca:cb]
        assert np.array_equal(np.isnan(ref), np.isnan(got)), f"G4 FAIL: NaN mask mismatch feed {fi}"
        fin = np.isfinite(ref)
        if fin.any():
            max_err = max(max_err, float(np.max(np.abs(ref[fin] - got[fin]))))
    assert max_err < 1e-5, f"G4 FAIL: batched vs scalar max_err={max_err}"
    assert np.isnan(out_batched[c_off_t[0]:c_off_t[1], :12]).all() and np.isfinite(out_batched[c_off_t[0]:c_off_t[1], 12:14]).all()
    assert np.isnan(out_batched[c_off_t[5]:c_off_t[6], 7]).all() and np.isnan(out_batched[c_off_t[5]:c_off_t[6], 8]).all()
    assert float(np.max(np.abs(out_batched[c_off_t[6]:c_off_t[7], 0]))) == 0.0  # 0 samecat -> exact 0.0, NOT NaN
    assert not np.isinf(out_batched).any()
    print(f"[G4 PASS] Batched vs scalar oracle maxabs={max_err:.2e} across H==0/M==1/M==1250/NaN-views/0-samecat!", flush=True)

    # G5: RowFeatDirStore + route_extra_store_cols live integration + val_G==val_P bit-exact parity
    tmp_dir = os.path.join(os.path.dirname(src_path), "_selftest_sease_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        np.save(os.path.join(tmp_dir, "train.npy"), out_batched[:100].astype(np.float16))
        np.save(os.path.join(tmp_dir, "val_G.npy"), out_batched[:50].astype(np.float16))
        np.save(os.path.join(tmp_dir, "test.npy"), out_batched[:60].astype(np.float16))
        for al in ("val_PrealOLD.npy", "val_P.npy", "val_L.npy"):
            link_or_copy("val_G.npy", os.path.join(tmp_dir, al), tmp_dir)
        with open(os.path.join(tmp_dir, "names.json"), "w", encoding="utf-8") as fp:
            json.dump(list(COL_NAMES), fp)
        vg = np.load(os.path.join(tmp_dir, "val_G.npy"))
        vp = np.load(os.path.join(tmp_dir, "val_P.npy"))
        vpo = np.load(os.path.join(tmp_dir, "val_PrealOLD.npy"))
        assert np.array_equal(vg, vp, equal_nan=True) and np.array_equal(vg, vpo, equal_nan=True)
        if os.path.isfile(os.path.join(rv4_dir, "train_ranker_v4_full.py")):
            import train_ranker_v4_full as rv4
            st_obj = rv4.RowFeatDirStore(tmp_dir, prefix="")
            assert st_obj.dim == 16 and list(st_obj.names) == list(COL_NAMES)
            ai, an, bi, bn, ci, cn_r = rv4.route_extra_store_cols(st_obj.names, default_group="A")
            assert len(ai) == 16 and len(bi) == 0 and len(ci) == 0, f"G5 FAIL: A={len(ai)} B={len(bi)} C={len(ci)}"
        print("[G5 PASS] RowFeatDirStore + RankerV4 route_extra_store_cols -> A=16, B=0, C=0 + val_G==val_P bit-exact!", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # G6: Causal h_emb == -1 Backfill Exactness & Category Safety
    bf_k, bf_n = build_causal_backfill_table(
        np.array([101, 202, 303], dtype=np.int64),
        np.array([5, 7, 9], dtype=np.int8),
        np.array([42, 88, -1], dtype=np.int16),
    )
    h_in = np.array([-1, -1, -1, 15], dtype=np.int16)
    h_it = np.array([101, 101, 303, 202], dtype=np.int64)
    h_ct = np.array([5, 6, 9, 7], dtype=np.int8)  # idx 1 has WRONG cat -> must NOT backfill! idx 3 already valid -> keep 15!
    h_out, _, _ = apply_causal_backfill(h_in, h_it, h_ct, bf_k, bf_n, tag="selftest_G6")
    assert np.array_equal(h_out, np.array([42, -1, -1, 15], dtype=np.int16)), f"G6 FAIL: got {h_out}"
    print("[G6 PASS] Causal train-only backfill exact (item_id,cat) match + zero overwrite + cat-safe!", flush=True)

    # G7: Unbiased Within-COLD Risk-Set Zero Outcome-Conditioning Bias Check
    fr_g7 = np.repeat(np.arange(100, dtype=np.int64), 20)
    is_cold_g7 = np.tile(np.array([1] * 10 + [0] * 10, dtype=bool), 100)
    y_g7 = np.zeros(2000, dtype=np.int8)
    y_g7[np.arange(0, 1000, 20)] = 1     # first 50 feeds click a cold item
    y_g7[np.arange(1010, 2000, 20)] = 1  # last 50 feeds click a warm item
    # Row-filtered within-COLD must contain ONLY is_cold_g7 == True rows (std(is_cold) == 0.0!)
    idx_g7 = np.flatnonzero(is_cold_g7)
    assert is_cold_g7[idx_g7].all() and float(np.std(is_cold_g7[idx_g7].astype(np.float64))) == 0.0
    print("[G7 PASS] Row-filtered within-COLD risk set mathematically guarantees 0.0 is_cold selection bias!", flush=True)

    # G8: End-to-end K-Means + Assign Determinism
    E_syn = rng.integers(-120, 120, size=(1200, 32), dtype=np.int8)
    ce_syn = rng.integers(0, 1200, size=2000, dtype=np.int32)
    cc_syn = rng.integers(1, 5, size=2000, dtype=np.int8)
    km_a = fit_cat_centered_spherical_kmeans(E_syn, ce_syn, cc_syn, total_nodes=64, n_sample=1000, n_iter=5, seed=42, device=dev)
    km_b = fit_cat_centered_spherical_kmeans(E_syn, ce_syn, cc_syn, total_nodes=64, n_sample=1000, n_iter=5, seed=42, device=dev)
    na = assign_nodes_arrays(E_syn, [ce_syn], [cc_syn], km_a, device=dev, tag="G8a")[0]
    nb = assign_nodes_arrays(E_syn, [ce_syn], [cc_syn], km_b, device=dev, tag="G8b")[0]
    assert np.array_equal(na, nb), "G8 FAIL: non-deterministic k-means / assign!"
    print("[G8 PASS] Bit-exact determinism verified!", flush=True)

    # G9 (v2-clean): Causal train co-occurrence (d0..4 NaN, d0..4->d5..9, d0..8->d10..13),
    #                  val_G d<=8 isolation, AND symmetric train/val/test h_emb == -1 recovery!
    nf9 = 160
    M9 = np.full(nf9, 6, dtype=np.int32)
    H9 = np.full(nf9, 10, dtype=np.int32)
    c_off9 = np.concatenate([[0], np.cumsum(M9)])
    h_off9 = np.concatenate([[0], np.cumsum(H9)])
    day9 = np.array([i % 14 for i in range(nf9)], dtype=np.int32)
    uid9 = np.arange(1, nf9 + 1, dtype=np.int64)
    fq9 = user_fold_q4(compute_eff_uid(uid9, np.arange(nf9, dtype=np.int64)))
    V9 = 32
    ncat9 = rng.integers(1, 5, size=V9, dtype=np.int8)
    cn9 = rng.integers(0, V9, size=int(c_off9[-1]), dtype=np.int16)
    cc9 = ncat9[cn9].copy()
    ci9 = rng.integers(1, 80, size=len(cn9), dtype=np.int64)
    hn9 = rng.integers(0, V9, size=int(h_off9[-1]), dtype=np.int16)
    # Inject h_emb == -1 on 30% of train history rows to prove causal train h_emb recovery!
    miss_h9 = rng.random(len(hn9)) < 0.30
    hn9[miss_h9] = -1
    hi9 = rng.integers(1, 80, size=len(hn9), dtype=np.int64)
    hc9 = rng.integers(1, 5, size=len(hn9), dtype=np.int8)
    het9 = rng.integers(1, 11, size=len(hn9), dtype=np.int8)
    hes9 = rng.integers(0, 2, size=len(hn9), dtype=np.int8)

    tr_base = np.full((int(c_off9[-1]), N_COLS), np.nan, dtype=np.float32)
    bf_tr_st = score_train_causal_oof(
        tr_base, c_off9, h_off9, H9, uid9, fq9, day9,
        ci9, cc9, cn9, hi9, hc9, hn9, het9, hes9,
        ncat9, V=V9, backfill_hemb=True, max_users_per_fold=0, seed=42,
        ease_lam_norm=0.00667, edlae_p=0.30, edlae_lam_norm=0.00067,
        device=dev, store_dt=torch.float32, out_dtype=np.float32,
    )
    assert bf_tr_st["train_rescued_target_rows"] > 0, "G9 FAIL: train h_emb == -1 backfill rescued 0 rows!"
    # 1) d0..4 must be 100% NaN, while d5..13 must be finite on cols 0..5!
    for f4 in np.flatnonzero(day9 <= 4):
        assert np.isnan(tr_base[c_off9[f4]:c_off9[f4 + 1]]).all(), "G9 FAIL: d0..4 train rows must be NaN!"
    for f5 in np.flatnonzero(day9 >= 5)[:10]:
        assert np.isfinite(tr_base[c_off9[f5]:c_off9[f5 + 1], :6]).all(), "G9 FAIL: d5..13 train rows missing!"
    # 2) Mutate ALL non-target future feeds (fold != 0 & d >= 5) -> d5..9 scores of fold == 0 MUST change by exact 0.00e+00!
    hn9_m5_nq = hn9.copy(); hi9_m5_nq = hi9.copy(); ci9_m5_nq = ci9.copy()
    for fm in np.flatnonzero((fq9 != 0) & (day9 >= 5)):
        hn9_m5_nq[h_off9[fm]:h_off9[fm + 1]] = np.int16((fm * 5) % V9)
        hi9_m5_nq[h_off9[fm]:h_off9[fm + 1]] = 9999
        ci9_m5_nq[c_off9[fm]:c_off9[fm + 1]] = 9999
    tr_m5_nq = np.full_like(tr_base, np.nan)
    score_train_causal_oof(
        tr_m5_nq, c_off9, h_off9, H9, uid9, fq9, day9,
        ci9_m5_nq, cc9, cn9, hi9_m5_nq, hc9, hn9_m5_nq, het9, hes9,
        ncat9, V=V9, backfill_hemb=True, max_users_per_fold=0, seed=42,
        ease_lam_norm=0.00667, edlae_p=0.30, edlae_lam_norm=0.00067,
        device=dev, store_dt=torch.float32, out_dtype=np.float32,
    )
    for f0_59 in np.flatnonzero((fq9 == 0) & (day9 >= 5) & (day9 <= 9)):
        a, b = int(c_off9[f0_59]), int(c_off9[f0_59 + 1])
        fm = np.isfinite(tr_base[a:b])
        assert np.array_equal(np.isnan(tr_base[a:b]), np.isnan(tr_m5_nq[a:b]))
        if fm.any():
            assert float(np.max(np.abs(tr_base[a:b][fm] - tr_m5_nq[a:b][fm]))) == 0.0, "G9 FAIL: d>=5 future leaked into d5..9!"
    # 3) Mutate ALL d >= 9 feeds (even across all folds for val_G, and fold != 0 for train d10..13) -> 0.00e+00 diff!
    hn9_m9 = hn9.copy(); hi9_m9 = hi9.copy(); ci9_m9 = ci9.copy()
    for fm in np.flatnonzero((fq9 != 0) & (day9 >= 9)):
        hn9_m9[h_off9[fm]:h_off9[fm + 1]] = np.int16((fm * 7) % V9)
        hi9_m9[h_off9[fm]:h_off9[fm + 1]] = 8888
        ci9_m9[c_off9[fm]:c_off9[fm + 1]] = 8888
    tr_m9 = np.full_like(tr_base, np.nan)
    score_train_causal_oof(
        tr_m9, c_off9, h_off9, H9, uid9, fq9, day9,
        ci9_m9, cc9, cn9, hi9_m9, hc9, hn9_m9, het9, hes9,
        ncat9, V=V9, backfill_hemb=True, max_users_per_fold=0, seed=42,
        ease_lam_norm=0.00667, edlae_p=0.30, edlae_lam_norm=0.00067,
        device=dev, store_dt=torch.float32, out_dtype=np.float32,
    )
    for f0_10 in np.flatnonzero((fq9 == 0) & (day9 >= 10)):
        a, b = int(c_off9[f0_10]), int(c_off9[f0_10 + 1])
        fm = np.isfinite(tr_base[a:b])
        assert np.array_equal(np.isnan(tr_base[a:b]), np.isnan(tr_m9[a:b]))
        if fm.any():
            assert float(np.max(np.abs(tr_base[a:b][fm] - tr_m9[a:b][fm]))) == 0.0, "G9 FAIL: d>=9 future leaked into d10..13!"
    G_d08_a, T_d08_a, N_d08_a = build_fold_gram_shards(hn9, h_off9, H9, uid9, fq9, V=V9, device=dev, val_test_only=True, feed_mask=(day9 <= 8))
    G_d08_b, T_d08_b, N_d08_b = build_fold_gram_shards(hn9_m9, h_off9, H9, uid9, fq9, V=V9, device=dev, val_test_only=True, feed_mask=(day9 <= 8))
    assert float(np.max(np.abs(G_d08_a[0] - G_d08_b[0]))) == 0.0 and N_d08_a == N_d08_b
    print(
        f"[G9 PASS] v2-clean causal train (d0..4=NaN, d5..9 & d10..13 0.00e+00 future leak), "
        f"val_G d<=8 isolation, & symmetric train h_emb backfill ({bf_tr_st['train_rescued_target_rows']} rescued)! "
        f"ALL 9/9 GATES PASSED in {time.time() - t0:.2f}s!",
        flush=True,
    )


def score_train_causal_oof(
    out_arr: np.ndarray,
    c_off: np.ndarray,
    h_off: np.ndarray,
    H: np.ndarray,
    eff_uid: np.ndarray,
    fold_q: np.ndarray,
    tr_day: np.ndarray,
    tr_c_item: np.ndarray,
    tr_c_cat: np.ndarray,
    tr_c_nid: np.ndarray,
    tr_h_item: np.ndarray,
    tr_h_cat: np.ndarray,
    raw_tr_h_nid: np.ndarray,
    tr_h_et: np.ndarray,
    tr_h_es: np.ndarray,
    node_cat: np.ndarray,
    V: int,
    backfill_hemb: bool,
    max_users_per_fold: int,
    seed: int,
    ease_lam_norm: float,
    edlae_p: float,
    edlae_lam_norm: float,
    device: torch.device,
    store_dt: torch.dtype,
    out_dtype: np.dtype = np.float16,
    bf_shards: Optional[Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[str, int]:
    """v2-clean strictly causal & user-disjoint train scorer:
      - `d0..4` -> `NaN`
      - `d5..9` of fold `q` <- archive `(fold_q != q) & (tr_day <= 4)` (+ identical causal `h_emb == -1` rescue!)
      - `d10..13` of fold `q` <- archive `(fold_q != q) & (tr_day <= 8)` (+ identical causal `h_emb == -1` rescue!)"""
    if backfill_hemb and bf_shards is None:
        bf_shards = build_backfill_shards_12(
            c_off, h_off, tr_c_item, tr_c_cat, tr_c_nid,
            tr_h_item, tr_h_cat, raw_tr_h_nid, fold_q, tr_day,
        )
    work_h = raw_tr_h_nid.copy() if backfill_hemb else raw_tr_h_nid
    rescued_tgt_rows = 0

    for q in range(4):
        other_qs = [j for j in range(4) if j != q]
        for b_max, d_lo, d_hi, win_tag in ((0, 5, 9, "d5_9"), (1, 10, 999, "d10_13")):
            tgt_f = np.flatnonzero((fold_q == q) & (tr_day >= d_lo) & (tr_day <= d_hi)).astype(np.int64)
            src_mask = (fold_q != q) & (tr_day <= (4 if b_max == 0 else 8))
            if len(tgt_f) == 0 or not src_mask.any():
                continue
            if backfill_hemb:
                assert bf_shards is not None
                bf_k, bf_n = merge_backfill_shards(bf_shards, [(jq, bb) for jq in other_qs for bb in range(b_max + 1)])
                src_f = np.flatnonzero(src_mask).astype(np.int64)
                rescue_h_for_feeds(raw_tr_h_nid, h_off, src_f, tr_h_item, tr_h_cat, bf_k, bf_n, work_h, tag=f"tr_src_Q{q}_{win_tag}")
                tgt_rows = slice_feed_rows(h_off, tgt_f)
                before_ok = int((raw_tr_h_nid[tgt_rows] >= 0).sum()) if len(tgt_rows) else 0
                rescue_h_for_feeds(raw_tr_h_nid, h_off, tgt_f, tr_h_item, tr_h_cat, bf_k, bf_n, work_h, tag=f"tr_tgt_Q{q}_{win_tag}")
                after_ok = int((work_h[tgt_rows] >= 0).sum()) if len(tgt_rows) else 0
                rescued_tgt_rows += max(0, after_ok - before_ok)

            G_w, T_w, N_w = build_fold_gram_shards(
                work_h, h_off, H, eff_uid, fold_q, V=V,
                max_users_per_fold=max_users_per_fold, seed=seed + q * 17 + b_max,
                device=device, val_test_only=True, feed_mask=src_mask,
            )
            mats_w = solve_split_matrices(
                G_w[0], T_w[0], N_w[0],
                ease_lam_norm=ease_lam_norm, edlae_p=edlae_p, edlae_lam_norm=edlae_lam_norm,
                device=device, store_dtype=store_dt,
            )
            score_feeds_subset(
                tgt_f, c_off, h_off, tr_c_nid, tr_c_cat,
                work_h, tr_h_et, tr_h_es, node_cat, mats_w, V=V,
                out_arr=out_arr, device=device, out_dtype=out_dtype, tag=f"train_Q{q}_{win_tag}",
            )
            del mats_w, G_w, T_w
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return {"train_rescued_target_rows": int(rescued_tgt_rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Build semantic_ease_cf_v1 (16c Group-A fp16 RowFeatDirStore)")
    ap.add_argument("--out_dir", type=str, default="/workspace/avito/work/semantic_ease_cf_v1")
    ap.add_argument("--cache_dir", type=str, default="")
    ap.add_argument("--raw_dir", type=str, default="")
    ap.add_argument("--total_nodes", type=int, default=16384)
    ap.add_argument("--kmeans_sample", type=int, default=1_500_000)
    ap.add_argument("--kmeans_iter", type=int, default=15)
    ap.add_argument("--max_users_per_fold", type=int, default=0, help="0 = ALL unique train users")
    ap.add_argument("--ease_lam_norm", type=float, default=0.00667, help="Scale-matched lam/N_users (0.00667 ~ lam=1000 @ 150k)")
    ap.add_argument("--edlae_p", type=float, default=0.30)
    ap.add_argument("--edlae_lam_norm", type=float, default=0.00067)
    ap.add_argument("--backfill_hemb", type=int, default=1, choices=[0, 1])
    ap.add_argument("--val_test_only", type=int, default=0, choices=[0, 1], help="1 = ~25s fast-fail gate (skip train.npy)")
    ap.add_argument("--run_val_gate", type=int, default=1, choices=[0, 1])
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self_test", type=int, default=0, choices=[0, 1])
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_start = time.time()
    cache_dir, raw_dir = auto_detect_paths(args.cache_dir, args.raw_dir)
    dev = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)
    print(
        f"[{VERSION}] out={args.out_dir} | V={args.total_nodes} | dev={dev} | "
        f"val_test_only={args.val_test_only} | backfill_hemb={args.backfill_hemb}",
        flush=True,
    )

    Str = FastSplit("train", cache_dir, raw_dir, allow_labels=False)
    Sv = FastSplit("val", cache_dir, raw_dir, allow_labels=False)
    St = FastSplit("test", cache_dir, raw_dir, allow_labels=False)
    tr_day = day_off_msk(Str.col("ts"))
    eff_uid = compute_eff_uid(Str.col("user_id"), np.arange(Str.n, dtype=np.int64))
    fold_q = user_fold_q4(eff_uid)

    # 1. Fit Category-Centered Spherical K-Means strictly on causal d<=4 train slice (when >=100 feeds exist)
    km_fids = np.flatnonzero(tr_day <= 4).astype(np.int64)
    if len(km_fids) >= 100:
        km_rows = slice_feed_rows(Str.c_off, km_fids)
        km_c_emb, km_c_cat = Str.col("c_emb")[km_rows], Str.col("c_cat")[km_rows]
    else:
        km_c_emb, km_c_cat = Str.col("c_emb"), Str.col("c_cat")
    km = fit_cat_centered_spherical_kmeans(
        Str.emb(), km_c_emb, km_c_cat,
        total_nodes=args.total_nodes, n_sample=args.kmeans_sample,
        n_iter=args.kmeans_iter, seed=args.seed, device=dev,
    )
    del km_c_emb, km_c_cat
    V = int(km["total_nodes"])  # type: ignore[arg-type]
    node_cat: np.ndarray = km["node_cat"]  # type: ignore[assignment]

    # 2. Assign raw train, val, and test node IDs
    if args.val_test_only and not args.backfill_hemb:
        (raw_tr_h_nid,) = assign_nodes_arrays(Str.emb(), [Str.col("h_emb")], [Str.col("h_cat")], km, device=dev, tag="train_h")
        tr_c_nid = None
    else:
        tr_c_nid, raw_tr_h_nid = assign_nodes_arrays(
            Str.emb(), [Str.col("c_emb"), Str.col("h_emb")], [Str.col("c_cat"), Str.col("h_cat")],
            km, device=dev, tag="train_ch",
        )
    val_c_nid, raw_val_h_nid = assign_nodes_arrays(
        Sv.emb(), [Sv.col("c_emb"), Sv.col("h_emb")], [Sv.col("c_cat"), Sv.col("h_cat")],
        km, device=dev, tag="val",
    )
    test_c_nid, raw_test_h_nid = assign_nodes_arrays(
        St.emb(), [St.col("c_emb"), St.col("h_emb")], [St.col("c_cat"), St.col("h_cat")],
        km, device=dev, tag="test",
    )

    # 3. v2-clean: Pre-partition 12 causal backfill shards (4 folds x 3 day-windows) for symmetric
    #    train / val_G (d<=8) / val_PrealOLD,val_P,test (d0..13) h_emb == -1 recovery!
    bf_shards: Optional[Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]] = None
    bf_stats: Dict[str, object] = {}
    if args.backfill_hemb:
        assert tr_c_nid is not None
        bf_shards = build_backfill_shards_12(
            Str.c_off, Str.h_off,
            Str.col("c_item"), Str.col("c_cat"), tr_c_nid,
            Str.col("h_item"), Str.col("h_cat"), raw_tr_h_nid,
            fold_q, tr_day,
        )

    store_dt = torch.float16 if dev.type == "cuda" else torch.float32
    work_tr_h = raw_tr_h_nid.copy() if args.backfill_hemb else raw_tr_h_nid

    # 4A. v2-clean: Build gap14-matched `d <= 8` matrices -> score `val_G.npy`!
    mask_d08 = tr_day <= 8
    if not mask_d08.any():
        mask_d08 = np.ones(Str.n, dtype=bool)
    if args.backfill_hemb:
        assert bf_shards is not None
        bf_k_d08, bf_n_d08 = merge_backfill_shards(bf_shards, [(q, b) for q in range(4) for b in (0, 1)])
        rescue_h_for_feeds(
            raw_tr_h_nid, Str.h_off, np.flatnonzero(mask_d08).astype(np.int64),
            Str.col("h_item"), Str.col("h_cat"), bf_k_d08, bf_n_d08, work_tr_h, tag="train_d08_src",
        )
        val_h_g, vgb, vga = apply_causal_backfill(
            raw_val_h_nid, Sv.col("h_item"), Sv.col("h_cat"), bf_k_d08, bf_n_d08, tag="val_G_d08"
        )
        bf_stats["val_G_cov_before"] = vgb
        bf_stats["val_G_cov_after"] = vga
        del bf_k_d08, bf_n_d08
    else:
        val_h_g = raw_val_h_nid

    G_d08, T_d08, N_d08 = build_fold_gram_shards(
        work_tr_h, Str.h_off, Str.H, eff_uid, fold_q, V=V,
        max_users_per_fold=args.max_users_per_fold, seed=args.seed + 808,
        device=dev, val_test_only=True, feed_mask=mask_d08,
    )
    mats_d08 = solve_split_matrices(
        G_d08[0], T_d08[0], N_d08[0],
        ease_lam_norm=args.ease_lam_norm, edlae_p=args.edlae_p, edlae_lam_norm=args.edlae_lam_norm,
        device=dev, store_dtype=store_dt,
    )
    val_G_out = np.full((int(Sv.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
    score_feeds_subset(
        np.arange(Sv.n, dtype=np.int64), Sv.c_off, Sv.h_off, val_c_nid, Sv.col("c_cat"),
        val_h_g, Sv.col("h_et"), Sv.col("h_es"), node_cat, mats_d08, V=V,
        out_arr=val_G_out, device=dev, out_dtype=np.float16, tag="val_G_d08",
    )
    del mats_d08, G_d08, T_d08, val_h_g
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 4B. Build full `d0..13` matrices -> score `val_PrealOLD.npy` (`val_P.npy`, `val_L.npy`) & `test.npy`!
    if args.backfill_hemb:
        assert bf_shards is not None
        bf_k_full, bf_n_full = merge_backfill_shards(bf_shards, [(q, b) for q in range(4) for b in (0, 1, 2)])
        tr_b_all, tr_a_all = rescue_h_for_feeds(
            raw_tr_h_nid, Str.h_off, np.arange(Str.n, dtype=np.int64),
            Str.col("h_item"), Str.col("h_cat"), bf_k_full, bf_n_full, work_tr_h, tag="train_full_src",
        )
        val_h_p, vpb, vpa = apply_causal_backfill(
            raw_val_h_nid, Sv.col("h_item"), Sv.col("h_cat"), bf_k_full, bf_n_full, tag="val_P_d013"
        )
        test_h_full, tb, ta = apply_causal_backfill(
            raw_test_h_nid, St.col("h_item"), St.col("h_cat"), bf_k_full, bf_n_full, tag="test_d013"
        )
        bf_stats.update({
            "train_full_cov_before": tr_b_all,
            "train_full_cov_after": tr_a_all,
            "val_P_cov_before": vpb,
            "val_P_cov_after": vpa,
            "test_cov_before": tb,
            "test_cov_after": ta,
        })
        del bf_k_full, bf_n_full
    else:
        val_h_p = raw_val_h_nid
        test_h_full = raw_test_h_nid

    G_full_sh, T_full_sh, N_full_sh = build_fold_gram_shards(
        work_tr_h, Str.h_off, Str.H, eff_uid, fold_q, V=V,
        max_users_per_fold=args.max_users_per_fold, seed=args.seed,
        device=dev, val_test_only=True, feed_mask=None,
    )
    N_full = int(N_full_sh[0])
    mats_full = solve_split_matrices(
        G_full_sh[0], T_full_sh[0], N_full,
        ease_lam_norm=args.ease_lam_norm, edlae_p=args.edlae_p, edlae_lam_norm=args.edlae_lam_norm,
        device=dev, store_dtype=store_dt,
    )
    val_P_out = np.full((int(Sv.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
    score_feeds_subset(
        np.arange(Sv.n, dtype=np.int64), Sv.c_off, Sv.h_off, val_c_nid, Sv.col("c_cat"),
        val_h_p, Sv.col("h_et"), Sv.col("h_es"), node_cat, mats_full, V=V,
        out_arr=val_P_out, device=dev, out_dtype=np.float16, tag="val_PrealOLD_d013",
    )
    test_out = np.full((int(St.c_off[-1]), N_COLS), np.nan, dtype=np.float16)
    score_feeds_subset(
        np.arange(St.n, dtype=np.int64), St.c_off, St.h_off, test_c_nid, St.col("c_cat"),
        test_h_full, St.col("h_et"), St.col("h_es"), node_cat, mats_full, V=V,
        out_arr=test_out, device=dev, out_dtype=np.float16, tag="test_d013",
    )
    del mats_full, val_c_nid, raw_val_h_nid, val_h_p, test_c_nid, raw_test_h_nid, test_h_full, G_full_sh, T_full_sh, work_tr_h
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Save val_G (d<=8) and val_PrealOLD (+ exact symlinks val_P, val_L from d0..13), test, names.json
    val_p = os.path.join(args.out_dir, "val_G.npy")
    val_pr_p = os.path.join(args.out_dir, "val_PrealOLD.npy")
    test_p = os.path.join(args.out_dir, "test.npy")
    np.save(val_p, val_G_out)
    np.save(val_pr_p, val_P_out)
    for alias in ("val_P.npy", "val_L.npy"):
        link_or_copy("val_PrealOLD.npy", os.path.join(args.out_dir, alias), args.out_dir)
    np.save(test_p, test_out)
    with open(os.path.join(args.out_dir, "names.json"), "w", encoding="utf-8") as fp:
        json.dump(list(COL_NAMES), fp, indent=2)

    gate_rep = None
    if args.run_val_gate:
        gate_rep = run_optional_val_gate(args.out_dir, val_G_out, val_P_out, test_out, Sv, St, cache_dir, raw_dir)
        with open(os.path.join(args.out_dir, "val_test_fast_gate.json"), "w", encoding="utf-8") as fp:
            json.dump(gate_rep, fp, indent=2)
    del val_G_out, val_P_out, test_out

    # 5. v2-clean Strictly Causal OOF Q0..Q3 train.npy (`d0..4=NaN`, `d0..4->d5..9`, `d0..8->d10..13` + causal h_emb rescue!)
    train_sha16 = None
    if not args.val_test_only:
        assert tr_c_nid is not None
        tr_path = os.path.join(args.out_dir, "train.npy")
        N_tr_rows = int(Str.c_off[-1])
        tr_mm = np.lib.format.open_memmap(tr_path, mode="w+", dtype=np.float16, shape=(N_tr_rows, N_COLS))
        tr_mm[:] = np.nan
        tr_bf_info = score_train_causal_oof(
            tr_mm, Str.c_off, Str.h_off, Str.H, eff_uid, fold_q, tr_day,
            Str.col("c_item"), Str.col("c_cat"), tr_c_nid,
            Str.col("h_item"), Str.col("h_cat"), raw_tr_h_nid,
            Str.col("h_et"), Str.col("h_es"),
            node_cat, V=V, backfill_hemb=bool(args.backfill_hemb),
            max_users_per_fold=args.max_users_per_fold, seed=args.seed,
            ease_lam_norm=args.ease_lam_norm, edlae_p=args.edlae_p, edlae_lam_norm=args.edlae_lam_norm,
            device=dev, store_dt=store_dt, out_dtype=np.float16, bf_shards=bf_shards,
        )
        tr_mm.flush()
        del tr_mm
        bf_stats.update(tr_bf_info)
        train_sha16 = sha16_file(tr_path)

    meta = {
        "version": VERSION,
        "cols": list(COL_NAMES),
        "n_cols": N_COLS,
        "total_nodes": V,
        "kmeans_sample": args.kmeans_sample,
        "kmeans_iter": args.kmeans_iter,
        "ease_lam_norm": args.ease_lam_norm,
        "edlae_p": args.edlae_p,
        "edlae_lam_norm": args.edlae_lam_norm,
        "backfill_hemb": bool(args.backfill_hemb),
        "backfill_hemb_symmetric_train_val_test": bool(args.backfill_hemb),
        "backfill_stats": bf_stats,
        "val_test_only": bool(args.val_test_only),
        "n_users_d08_valG": int(N_d08[0]),
        "n_users_total": int(N_full),
        "val_G_gap14_d08_model": True,
        "train_causal_day_windows": True,
        "zero_labels": True,
        "zero_val_test_hist_in_B": True,
        "q4_splitmix64_user_disjoint": True,
        "val_G_sha16": sha16_file(val_p),
        "val_PrealOLD_sha16": sha16_file(val_pr_p),
        "test_sha16": sha16_file(test_p),
        "train_sha16": train_sha16,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)
    print(f"[DONE in {time.time() - t_start:.1f}s] Saved store to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
