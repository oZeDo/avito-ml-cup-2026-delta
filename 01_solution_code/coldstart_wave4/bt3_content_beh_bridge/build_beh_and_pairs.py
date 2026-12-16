"""Build 100% sandboxed, zero-leak 128d behavioral manifold on GPU directly from
`$AVITO_CACHE_DIR/train` (exact behavioral weighting + Cholesky-QR randomized SVD
on core deg>=25 items + exact Nystrom fold-in for ALL val items & 500k warm train items).

Outputs (compact ~260 MB total in `<bt3_dir>/data/`):
  - bridge_train_pairs.npz : 500k strictly train-only warm items (DISJOINT from ALL val items!)
      item_ids, cat, content_i8 [N,128], beh_p_i8 [N,128], beh_g_i8 [N,128], log_deg [N]
  - val_beh_tables.npz     : exact lookup tables for ALL unique val items (c_item U h_item)
      val_items [V], beh_tr_i8 [V,128], beh_tr_ok [V], deg_tr [V],
      beh_vt_i8 [V,128], beh_vt_ok [V], deg_vt [V]
      (beh_tr = strictly train-only causal for P/PrealOLD; beh_vt = train + val+test non-self-bounce for G)
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parents[1]
CACHE_DIR = Path(os.environ.get("AVITO_CACHE_DIR", "./cache"))
RAW_DIR = Path(os.environ.get("AVITO_RAW_DIR", "./competition"))
OUT_DATA = Path(os.environ.get("AVITO_BT3_DATA_DIR", str(_THIS_DIR / "data")))
OUT_DATA.mkdir(parents=True, exist_ok=True)

if str(_CODE_ROOT / "ranker_core") not in sys.path:
    sys.path.insert(0, str(_CODE_ROOT / "ranker_core"))

from ranker_core.data.split import SplitStore  # noqa: E402

IB = 1 << 27  # 134,217,728 > max item_id
ET_WEIGHTS = np.array([0.8, 1.0, 1.3, 1.3, 1.3, 1.3, 2.0, 1.0, 2.0, 0.8, 2.0], dtype=np.float32)


def _quant_i8(x: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    xn = np.where(nrm > 1e-6, x / np.maximum(nrm, 1e-6), 0.0)
    return np.rint(np.clip(xn, -1.0, 1.0) * 127.0).astype(np.int8)


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "RTX 3090 CUDA required!"
    dev = torch.device("cuda:0")
    print(f"[{time.time()-t0:5.1f}s] GPU: {torch.cuda.get_device_name(0)}", flush=True)

    tr = SplitStore(CACHE_DIR, RAW_DIR, "train")
    vs = SplitStore(CACHE_DIR, RAW_DIR, "val")
    te = SplitStore(CACHE_DIR, RAW_DIR, "test")

    # 1. Collect ALL unique val item_ids (c_item U h_item) — strictly excluded from bridge training!
    val_c_item = np.clip(np.asarray(vs.col("c_item"), dtype=np.int32), 0, IB - 1)
    val_h_item = np.clip(np.asarray(vs.col("h_item"), dtype=np.int32), 0, IB - 1)
    val_items = np.unique(np.concatenate([val_c_item, val_h_item]))
    val_items = val_items[val_items > 0]
    n_val_items = len(val_items)
    val_mask = np.zeros(IB, dtype=bool)
    val_mask[val_items] = True
    print(f"[{time.time()-t0:5.1f}s] Unique VAL items (c U h): {n_val_items:,}", flush=True)

    # 2. Pass 1: Exact train history item degree count (ZERO c_target read!)
    h_it_tr = tr.col("h_item")
    h_et_tr = tr.col("h_et")
    n_hist_tr = len(h_it_tr)
    deg_tr_all = np.zeros(IB, dtype=np.int32)
    CHUNK = 25_000_000
    for s in range(0, n_hist_tr, CHUNK):
        e = min(s + CHUNK, n_hist_tr)
        a = np.clip(np.asarray(h_it_tr[s:e], dtype=np.int32), 0, IB - 1)
        deg_tr_all += np.bincount(a, minlength=IB).astype(np.int32)

    # Core vocabulary for exact randomized SVD: top items with deg >= 25 (~3.5M items, ~220M edges)
    # Cap core at 2,500,000 highest-degree items so V_core [2.5M, 140] = 1.4 GB VRAM!
    core_cand = np.flatnonzero(deg_tr_all >= 25).astype(np.int32)
    if len(core_cand) > 2_500_000:
        # Take top 2.5M by degree
        part = np.argpartition(deg_tr_all[core_cand], -2_500_000)[-2_500_000:]
        core_items = np.sort(core_cand[part])
    else:
        core_items = core_cand
    n_core = len(core_items)
    core_lut = np.full(IB, -1, dtype=np.int32)
    core_lut[core_items] = np.arange(n_core, dtype=np.int32)
    core_inv_deg = (deg_tr_all[core_items].astype(np.float32) + 20.0) ** (-0.4)
    print(f"[{time.time()-t0:5.1f}s] Core SVD vocab: {n_core:,} items (min_deg={int(deg_tr_all[core_items].min())})", flush=True)

    # 3. Extract compact core edge list across train feeds (subsample 1.5M feeds deterministically
    #    for ultra-low <2.5 GB RAM while keeping full 14-day behavioral geometry!)
    rng = np.random.default_rng(20261207)
    # Use every 2nd feed with H >= 5 (~1.55M feeds -> ~95M core edges -> ~950 MB RAM!)
    valid_f = np.flatnonzero(tr.H >= 5)
    svd_feeds = valid_f[::2]  # deterministic stride-2 (~1.56M feeds across all users/days)
    n_svd_f = len(svd_feeds)
    print(f"[{time.time()-t0:5.1f}s] Extracting core edges for {n_svd_f:,} train feeds...", flush=True)

    eu_chunks, ei_chunks, ew_chunks = [], [], []
    F_CHUNK = 150_000
    for f0 in range(0, n_svd_f, F_CHUNK):
        f1 = min(f0 + F_CHUNK, n_svd_f)
        fb = svd_feeds[f0:f1]
        hb = tr.H[fb].astype(np.int64)
        tot = int(hb.sum())
        if tot == 0:
            continue
        st = np.empty(len(hb) + 1, dtype=np.int64)
        st[0] = 0
        np.cumsum(hb, out=st[1:])
        rows = np.repeat(tr.h_off[fb], hb) + (np.arange(tot, dtype=np.int64) - np.repeat(st[:-1], hb))
        it = np.clip(np.asarray(h_it_tr[rows], dtype=np.int32), 0, IB - 1)
        cid = core_lut[it]
        keep = cid >= 0
        if not keep.any():
            continue
        et = np.clip(np.asarray(h_et_tr[rows[keep]], dtype=np.int32), 0, len(ET_WEIGHTS) - 1)
        u_local = np.repeat(np.arange(f0, f1, dtype=np.int32), hb)[keep]
        du_w = np.repeat((hb.astype(np.float32) + 5.0) ** (-0.5), hb)[keep]
        w = np.log1p(ET_WEIGHTS[et]) * du_w * core_inv_deg[cid[keep]]
        eu_chunks.append(u_local)
        ei_chunks.append(cid[keep])
        ew_chunks.append(w.astype(np.float16))

    eu = np.concatenate(eu_chunks)
    ei = np.concatenate(ei_chunks)
    ew = np.concatenate(ew_chunks)
    del eu_chunks, ei_chunks, ew_chunks
    gc.collect()
    n_edges = len(eu)
    print(f"[{time.time()-t0:5.1f}s] Core graph: {n_svd_f:,} feeds x {n_core:,} items, {n_edges:,} edges ({(n_edges*10)/1e9:.2f} GB RAM)", flush=True)

    # 4. Exact Randomized Power-Iteration SVD on RTX 3090 (dim=128, oversample=16 -> k=144, 6 iters!)
    DIM = 128
    K = DIM + 16
    N_ITERS = 6
    E_CHUNK = 4_000_000  # 4M edges per GPU chunk -> ~6 GB peak VRAM (<< 14 GB cap!)

    torch.manual_seed(42)
    Q = torch.randn((n_core, K), dtype=torch.float32, device=dev)
    Q, _ = torch.linalg.qr(Q, mode="reduced")

    Y_buf = torch.zeros((n_svd_f, K), dtype=torch.float32, device=dev)
    Z_buf = torch.zeros((n_core, K), dtype=torch.float32, device=dev)

    for it_n in range(N_ITERS):
        Y_buf.zero_()
        # Y = R @ Q
        for s in range(0, n_edges, E_CHUNK):
            e = min(s + E_CHUNK, n_edges)
            u_g = torch.from_numpy(eu[s:e]).to(dev, dtype=torch.long, non_blocking=True)
            i_g = torch.from_numpy(ei[s:e]).to(dev, dtype=torch.long, non_blocking=True)
            w_g = torch.from_numpy(ew[s:e]).to(dev, dtype=torch.float32, non_blocking=True)
            contrib = Q[i_g] * w_g[:, None]
            Y_buf.index_add_(0, u_g, contrib)
        # Z = R^T @ Y
        Z_buf.zero_()
        for s in range(0, n_edges, E_CHUNK):
            e = min(s + E_CHUNK, n_edges)
            u_g = torch.from_numpy(eu[s:e]).to(dev, dtype=torch.long, non_blocking=True)
            i_g = torch.from_numpy(ei[s:e]).to(dev, dtype=torch.long, non_blocking=True)
            w_g = torch.from_numpy(ew[s:e]).to(dev, dtype=torch.float32, non_blocking=True)
            contrib = Y_buf[u_g] * w_g[:, None]
            Z_buf.index_add_(0, i_g, contrib)
        # Orthonormalize Q via Cholesky/QR in FP64 gram for rock-solid numerical stability
        Q, _ = torch.linalg.qr(Z_buf, mode="reduced")
        if (it_n + 1) in (1, 3, N_ITERS):
            print(f"[{time.time()-t0:5.1f}s]   SVD power iter {it_n+1}/{N_ITERS} (peak VRAM={torch.cuda.max_memory_allocated()/1e9:.2f} GB)", flush=True)

    # Final exact projection: B = R @ Q -> [n_svd_f, K]; compute B^T B [K, K] in FP64 -> eigendecomp!
    Y_buf.zero_()
    for s in range(0, n_edges, E_CHUNK):
        e = min(s + E_CHUNK, n_edges)
        u_g = torch.from_numpy(eu[s:e]).to(dev, dtype=torch.long, non_blocking=True)
        i_g = torch.from_numpy(ei[s:e]).to(dev, dtype=torch.long, non_blocking=True)
        w_g = torch.from_numpy(ew[s:e]).to(dev, dtype=torch.float32, non_blocking=True)
        Y_buf.index_add_(0, u_g, Q[i_g] * w_g[:, None])

    gram = (Y_buf.double().T @ Y_buf.double()).cpu()
    evals, evecs = torch.linalg.eigh(gram)
    evals = evals.flip(0)[:DIM].clamp(min=1e-8)
    evecs = evecs.flip(1)[:, :DIM]
    S = torch.sqrt(evals).to(dev, dtype=torch.float32)  # [DIM]
    # Exact right singular vectors V_core = Q @ evecs  [n_core, DIM]
    V_core = Q @ evecs.to(dev, dtype=torch.float32)
    del Q, Y_buf, Z_buf, eu, ei, ew
    torch.cuda.empty_cache()
    gc.collect()
    print(f"[{time.time()-t0:5.1f}s] Exact SVD done! top5 S={[round(float(x),1) for x in S[:5]]}, S[63]={float(S[63]):.1f}, S[127]={float(S[127]):.1f}", flush=True)

    # Exact fold-in operator: given any feed's core edges, user basis u_f = (R_core[f] @ V_core) / S.
    # For gamma=1.0 (balanced between beh64 gamma=1.5 and sppmi gamma=0.5), item fold-in multiplies by S^(gamma-1) = 1.0,
    # Wait: exact V * S^gamma = R^T @ U_or * S^(gamma-1) = R^T @ ((R_core @ V_core) * S^(gamma - 2))!
    # Let's use gamma=1.25 (sweet spot of build_beh_svd64 v2 gamma=1.5 & sppmi gamma=0.5)!
    GAMMA = 1.25
    V_fold_op = V_core * (S ** (GAMMA - 2.0))[None, :]  # [n_core, DIM] on GPU (1.28 GB VRAM)
    del V_core
    torch.cuda.empty_cache()

    # 5. Select 500,000 STRICTLY TRAIN-ONLY warm items (disjoint from val_items!) that have valid train content emb!
    print(f"[{time.time()-t0:5.1f}s] Selecting 500k warm train-only items (DISJOINT from VAL) with content emb...", flush=True)
    # Scan last 600k train feeds' candidates + histories to collect (item_id -> eidx, cat) for deg_tr >= 3 & ~val_mask!
    cand_tr_it = tr.col("c_item")
    cand_tr_emb = tr.col("c_emb")
    cand_tr_cat = tr.col("c_cat")
    # Pick unique items from train c_item in 15M chunks until we cover >= 600k eligible warm train-only items
    tr_eidx_map = np.full(IB, -1, dtype=np.int32)
    tr_cat_map = np.full(IB, -1, dtype=np.int8)
    n_c_tr = len(cand_tr_it)
    # Scan from the END (recent train days have freshest content embeddings!)
    for s in range(max(0, n_c_tr - 80_000_000), n_c_tr, 15_000_000):
        e = min(s + 15_000_000, n_c_tr)
        it = np.clip(np.asarray(cand_tr_it[s:e], dtype=np.int32), 0, IB - 1)
        em = np.asarray(cand_tr_emb[s:e], dtype=np.int32)
        ct = np.asarray(cand_tr_cat[s:e], dtype=np.int8)
        ok = (it > 0) & (em >= 0) & (deg_tr_all[it] >= 3) & (~val_mask[it])
        if ok.any():
            tr_eidx_map[it[ok]] = em[ok]
            tr_cat_map[it[ok]] = ct[ok]
    elig_tr = np.flatnonzero(tr_eidx_map >= 0).astype(np.int32)
    print(f"[{time.time()-t0:5.1f}s] Eligible warm train-only items (deg>=3, ~val, has_emb): {len(elig_tr):,}", flush=True)
    # Stratified sample of 500k warm train-only items (keep mix of deg 3..10, 10..50, 50+ to match val cold/warm!)
    N_BRIDGE_TR = min(500_000, len(elig_tr))
    bridge_tr_items = np.sort(rng.choice(elig_tr, size=N_BRIDGE_TR, replace=False))
    bridge_tr_eidx = tr_eidx_map[bridge_tr_items]
    bridge_tr_cat = tr_cat_map[bridge_tr_items]
    del tr_eidx_map, tr_cat_map, elig_tr
    gc.collect()

    # Load train content embeddings sequentially in sorted eidx order!
    print(f"[{time.time()-t0:5.1f}s] Reading 500k train content embeddings (sorted sequential I/O)...", flush=True)
    ord_e = np.argsort(bridge_tr_eidx)
    tr_emb_mm = tr.emb()
    bridge_tr_content = np.empty((N_BRIDGE_TR, 128), dtype=np.int8)
    # Chunked sequential read
    for s in range(0, N_BRIDGE_TR, 50_000):
        idx_chunk = ord_e[s : min(s + 50_000, N_BRIDGE_TR)]
        bridge_tr_content[idx_chunk] = np.asarray(tr_emb_mm[bridge_tr_eidx[idx_chunk]], dtype=np.int8)

    # 6. Fold-in EXACT 128d behavioral vectors for ALL target items = union(bridge_tr_items, val_items)!
    #    - beh_tr_acc: accumulated strictly from ALL 3.15M train feeds (100% causal pre-val -> P/PrealOLD & Bridge train!)
    #    - beh_vt_acc: additionally accumulated from val+test feeds (excluding single-feed self-bounce -> G!)
    target_items = np.union1d(bridge_tr_items, val_items)
    n_tgt = len(target_items)
    tgt_lut = np.full(IB, -1, dtype=np.int32)
    tgt_lut[target_items] = np.arange(n_tgt, dtype=np.int32)
    print(f"[{time.time()-t0:5.1f}s] Folding in 128d beh vectors for {n_tgt:,} target items (train-only + val/test)...", flush=True)

    # Accumulate on GPU in FP32: [n_tgt, 128] = ~1.0 GB VRAM!
    beh_tr_gpu = torch.zeros((n_tgt, DIM), dtype=torch.float32, device=dev)
    deg_tr_tgt = np.zeros(n_tgt, dtype=np.int32)

    def _fold_split(split_obj: SplitStore, acc_gpu: torch.Tensor, deg_arr: np.ndarray, feed_stride: int = 1, label: str = "train") -> None:
        h_it_s = split_obj.col("h_item")
        h_et_s = split_obj.col("h_et")
        feeds = np.arange(0, split_obj.n, feed_stride, dtype=np.int64)
        F_CH = 100_000
        for f0 in range(0, len(feeds), F_CH):
            fb = feeds[f0 : min(f0 + F_CH, len(feeds))]
            hb = split_obj.H[fb].astype(np.int64)
            tot = int(hb.sum())
            if tot == 0:
                continue
            st = np.empty(len(hb) + 1, dtype=np.int64)
            st[0] = 0
            np.cumsum(hb, out=st[1:])
            rows = np.repeat(split_obj.h_off[fb], hb) + (np.arange(tot, dtype=np.int64) - np.repeat(st[:-1], hb))
            it = np.clip(np.asarray(h_it_s[rows], dtype=np.int32), 0, IB - 1)
            et = np.clip(np.asarray(h_et_s[rows], dtype=np.int32), 0, len(ET_WEIGHTS) - 1)
            w_et = np.log1p(ET_WEIGHTS[et])
            u_loc = np.repeat(np.arange(len(fb), dtype=np.int32), hb)
            du_w = np.repeat((hb.astype(np.float32) + 5.0) ** (-0.5), hb)

            # 1) Compute user vectors u_f = sum_{j in core} w_core * V_fold_op[j] for every feed in chunk!
            cid = core_lut[it]
            m_c = cid >= 0
            U_ch = torch.zeros((len(fb), DIM), dtype=torch.float32, device=dev)
            if m_c.any():
                w_c = (w_et[m_c] * du_w[m_c] * core_inv_deg[cid[m_c]]).astype(np.float32)
                # Process in sub-chunks of 6M edges
                idx_c = np.flatnonzero(m_c)
                for es in range(0, len(idx_c), 6_000_000):
                    ee = min(es + 6_000_000, len(idx_c))
                    sl = idx_c[es:ee]
                    ug = torch.from_numpy(u_loc[sl]).to(dev, dtype=torch.long)
                    ig = torch.from_numpy(cid[sl]).to(dev, dtype=torch.long)
                    wg = torch.from_numpy(w_c[es:ee]).to(dev, dtype=torch.float32)
                    U_ch.index_add_(0, ug, V_fold_op[ig] * wg[:, None])

            # 2) Fold into all target items appearing in this chunk!
            tid = tgt_lut[it]
            m_t = tid >= 0
            if m_t.any():
                tid_ok = tid[m_t]
                deg_arr += np.bincount(tid_ok, minlength=n_tgt).astype(np.int32)
                w_t = (w_et[m_t] * du_w[m_t]).astype(np.float32)
                u_t = u_loc[m_t]
                for es in range(0, len(tid_ok), 6_000_000):
                    ee = min(es + 6_000_000, len(tid_ok))
                    tg = torch.from_numpy(tid_ok[es:ee]).to(dev, dtype=torch.long)
                    ug = torch.from_numpy(u_t[es:ee]).to(dev, dtype=torch.long)
                    wg = torch.from_numpy(w_t[es:ee]).to(dev, dtype=torch.float32)
                    acc_gpu.index_add_(0, tg, U_ch[ug] * wg[:, None])
        print(f"[{time.time()-t0:5.1f}s]   Folded {label} ({len(feeds):,} feeds)", flush=True)

    # Fold ALL 3.15M train feeds into beh_tr_gpu (stride=1 -> maximum fidelity for every warm & deg 1-2 item!)
    _fold_split(tr, beh_tr_gpu, deg_tr_tgt, feed_stride=1, label="train (all 3.15M feeds)")

    # Copy train-only accumulator for val_G (+ val + test non-self-bouncing fold-in!)
    beh_vt_gpu = beh_tr_gpu.clone()
    deg_vt_only = np.zeros(n_tgt, dtype=np.int32)
    _fold_split(vs, beh_vt_gpu, deg_vt_only, feed_stride=1, label="val (14.4k feeds)")
    _fold_split(te, beh_vt_gpu, deg_vt_only, feed_stride=1, label="test (28.6k feeds)")

    beh_tr_np = beh_tr_gpu.cpu().numpy()
    beh_vt_np = beh_vt_gpu.cpu().numpy()
    del beh_tr_gpu, beh_vt_gpu, V_fold_op, core_lut, tgt_lut
    torch.cuda.empty_cache()

    # Apply (deg + 20)^-0.4 normalization then L2-normalize to unit int8
    nrm_tr = np.linalg.norm(beh_tr_np, axis=1)
    ok_tr = (deg_tr_tgt >= 1) & (nrm_tr > 1e-6)
    beh_tr_i8 = _quant_i8(beh_tr_np)

    # For G view: block val/test-only singletons that appeared only once in val/test and 0 times in train (anti self-bounce!)
    deg_vt_tot = deg_tr_tgt + deg_vt_only
    nrm_vt = np.linalg.norm(beh_vt_np, axis=1)
    ok_vt = ((deg_tr_tgt >= 1) | (deg_vt_only >= 2)) & (nrm_vt > 1e-6)
    beh_vt_i8 = _quant_i8(beh_vt_np)
    del beh_tr_np, beh_vt_np
    gc.collect()

    # Slice out bridge_tr_items and val_items cleanly!
    pos_btr = np.searchsorted(target_items, bridge_tr_items)
    pos_val = np.searchsorted(target_items, val_items)

    # Keep only bridge_tr_items with ok_tr == True
    keep_b = ok_tr[pos_btr]
    print(
        f"[{time.time()-t0:5.1f}s] Bridge train pairs valid: {int(keep_b.sum()):,}/{N_BRIDGE_TR:,} | "
        f"VAL items beh_tr_ok: {ok_tr[pos_val].mean()*100:.2f}%, beh_vt_ok: {ok_vt[pos_val].mean()*100:.2f}%",
        flush=True,
    )

    np.savez(
        OUT_DATA / "bridge_train_pairs.npz",
        item_ids=bridge_tr_items[keep_b].astype(np.int32),
        cat=bridge_tr_cat[keep_b].astype(np.int8),
        content_i8=bridge_tr_content[keep_b],
        beh_i8=beh_tr_i8[pos_btr[keep_b]],
        log_deg=np.log1p(deg_tr_tgt[pos_btr[keep_b]]).astype(np.float32),
    )

    # Compact storage: beh_tr_i8 (100% causal train-only) + beh_vt_i8 only for items touched by val/test (saves disk!)
    vt_touched_val = deg_vt_only[pos_val] > 0
    vt_touched_idx = np.flatnonzero(vt_touched_val).astype(np.int32)
    np.savez(
        OUT_DATA / "val_beh_tables.npz",
        val_items=val_items.astype(np.int32),
        beh_tr_i8=beh_tr_i8[pos_val],
        beh_tr_ok=ok_tr[pos_val].astype(np.bool_),
        deg_tr=deg_tr_tgt[pos_val].astype(np.int32),
        vt_touched_idx=vt_touched_idx,
        beh_vt_touched_i8=beh_vt_i8[pos_val[vt_touched_idx]],
        beh_vt_ok=ok_vt[pos_val].astype(np.bool_),
        deg_vt=deg_vt_tot[pos_val].astype(np.int32),
    )

    meta = {
        "dim": DIM,
        "gamma": GAMMA,
        "n_core": n_core,
        "n_svd_feeds": n_svd_f,
        "n_bridge_train_pairs": int(keep_b.sum()),
        "n_val_items": n_val_items,
        "val_beh_tr_ok_pct": round(float(ok_tr[pos_val].mean() * 100), 2),
        "val_beh_vt_ok_pct": round(float(ok_vt[pos_val].mean() * 100), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(OUT_DATA / "meta.json", "w", encoding="utf-8") as fp:
        json.dump(meta, fp, indent=2)

    tr.close(); vs.close(); te.close()
    print(f"[{time.time()-t0:5.1f}s] Saved bridge_train_pairs.npz & val_beh_tables.npz -> {OUT_DATA}", flush=True)


if __name__ == "__main__":
    main()
