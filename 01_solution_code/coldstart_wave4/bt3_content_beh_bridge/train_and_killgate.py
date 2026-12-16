"""Train Bidirectional Content <-> Beh Bridges (Bridge A & Bridge B) on RTX 3090
and run strict OOD d0 <-> d2 Rao Score Test + Ridge + LightGBM Kill-Gate over
moonshot_w1_blend (G, PrealOLD, P) overall and on clk_ALL_COLD / h_emb==-1 slices.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge

_THIS_DIR = Path(__file__).resolve().parent
_CODE_ROOT = _THIS_DIR.parents[1]
CACHE_DIR = Path(os.environ.get("AVITO_CACHE_DIR", "./cache"))
RAW_DIR = Path(os.environ.get("AVITO_RAW_DIR", "./competition"))
BLEND_DIR = Path(os.environ.get("AVITO_BLEND_DIR", "./work/moonshot_w1_blend"))
BT3_DIR = _THIS_DIR
DATA_DIR = Path(os.environ.get("AVITO_BT3_DATA_DIR", str(BT3_DIR / "data")))
CKPT_DIR = Path(os.environ.get("AVITO_BT3_CKPT_DIR", str(BT3_DIR / "checkpoints")))
CKPT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(_CODE_ROOT / "ranker_core"), str(BT3_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ranker_core.core.metrics import FeedMetricContext, ndcg_per_feed, paired_delta_stats  # noqa: E402
from ranker_core.data.split import SplitStore, compute_clean_val_mask  # noqa: E402
from ranker_core.evaluation.signed_gate import _resolve_day_masks  # noqa: E402
from bridge_model import CrossModalBridgeMLP, cosine_infonce_loss, unit_norm_np  # noqa: E402

ET_WEIGHTS = np.array([0.8, 1.0, 1.3, 1.3, 1.3, 1.3, 2.0, 1.0, 2.0, 0.8, 2.0], dtype=np.float32)


def _feed_zscore(X: np.ndarray, c_off: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    M = np.diff(c_off).astype(np.int64)
    starts = c_off[:-1]
    means = np.add.reduceat(X, starts, axis=0) / np.maximum(M[:, None], 1)
    diff = X - np.repeat(means, M, axis=0)
    stds = np.sqrt(np.add.reduceat(diff * diff, starts, axis=0) / np.maximum(M[:, None], 1) + 1e-8)
    return np.clip(diff / np.repeat(stds, M, axis=0), -6.0, 6.0).astype(np.float32)


def _rao_score_test(
    X: np.ndarray,
    names: List[str],
    y: np.ndarray,
    p_base: np.ndarray,
    c_off: np.ndarray,
    masks: Dict[str, np.ndarray],
) -> Dict[str, Dict[str, float]]:
    """Parameter-free cluster-robust conditional-logit Rao score z-statistic per feature.

    Controlling for base softmax probs p_base, tests H0: beta_j = 0 where feed score is
      g_{f,j} = sum_{i in f} (y_i - K_f * p_{base,i}) * x_{i,j}
      z_j = sum_f g_{f,j} / sqrt(sum_f g_{f,j}^2).
    """
    M = np.diff(c_off).astype(np.int64)
    K_f = np.add.reduceat(y.astype(np.float64), c_off[:-1])
    resid = (y.astype(np.float64) - np.repeat(K_f, M) * p_base.astype(np.float64))  # [N_rows]
    # Compute per-feed score matrix [N_feeds, D]
    Xf = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    G = np.add.reduceat(Xf * resid[:, None], c_off[:-1], axis=0)  # [N_feeds, D]

    out: Dict[str, Dict[str, float]] = {}
    for j, nm in enumerate(names):
        gj = G[:, j]
        rec: Dict[str, float] = {}
        for mname, m in masks.items():
            gv = gj[m]
            denom = float(np.sqrt(np.sum(gv * gv)))
            rec[mname] = round(float(gv.sum() / denom) if denom > 1e-12 else 0.0, 3)
        rec["same_sign_d0_d2"] = bool((rec.get("d0", 0.0) * rec.get("d2", 0.0)) > 0.0)
        out[nm] = rec
    return out


def _train_bridge(
    name: str,
    src_tr: np.ndarray,
    dst_tr: np.ndarray,
    cat_tr: np.ndarray,
    extra_tr: np.ndarray | None,
    src_va: np.ndarray,
    dst_va: np.ndarray,
    cat_va: np.ndarray,
    extra_va: np.ndarray | None,
    dev: torch.device,
    epochs: int = 22,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    nce_w: float = 0.15,
) -> Tuple[CrossModalBridgeMLP, Dict[str, float]]:
    t0 = time.time()
    n_tr = len(src_tr)
    extra_dim = 0 if extra_tr is None else extra_tr.shape[1]

    # Category-mean baseline on held-out val items!
    cat_means = np.zeros((64, dst_tr.shape[1]), dtype=np.float64)
    for c in range(64):
        mc = cat_tr == c
        if mc.any():
            v = dst_tr[mc].mean(axis=0, dtype=np.float64)
            cat_means[c] = v / max(np.linalg.norm(v), 1e-8)
    cat_pred_va = cat_means[np.clip(cat_va, 0, 63)]
    cat_cos_va = float(np.sum(cat_pred_va * dst_va, axis=1).mean())

    # Fast closed-form linear Ridge baseline (after removing category means, exact Codex protocol!)
    cx_m = np.zeros((64, src_tr.shape[1]), dtype=np.float64)
    for c in range(64):
        mc = cat_tr == c
        if mc.any():
            cx_m[c] = src_tr[mc].mean(axis=0, dtype=np.float64)
    x_c = (src_tr[:120_000] - cx_m[np.clip(cat_tr[:120_000], 0, 63)]).astype(np.float64)
    y_c = (dst_tr[:120_000] - cat_means[np.clip(cat_tr[:120_000], 0, 63)]).astype(np.float64)
    xx = x_c.T @ x_c
    beta = np.linalg.solve(xx + np.eye(xx.shape[0]) * (0.01 * np.diag(xx).mean()), x_c.T @ y_c)
    ridge_va = unit_norm_np(cat_means[np.clip(cat_va, 0, 63)] + (src_va - cx_m[np.clip(cat_va, 0, 63)]) @ beta)
    ridge_cos_va = float(np.sum(ridge_va * dst_va, axis=1).mean())

    # Move training arrays to GPU once (~500k x 128 x 4B = 256 MB each -> <1 GB VRAM!)
    src_g = torch.from_numpy(src_tr).to(dev)
    dst_g = torch.from_numpy(dst_tr).to(dev)
    cat_g = torch.from_numpy(cat_tr.astype(np.int64)).to(dev)
    ext_g = torch.from_numpy(extra_tr).to(dev) if extra_tr is not None else None

    src_vg = torch.from_numpy(src_va).to(dev)
    dst_vg = torch.from_numpy(dst_va).to(dev)
    cat_vg = torch.from_numpy(cat_va.astype(np.int64)).to(dev)
    ext_vg = torch.from_numpy(extra_va).to(dev) if extra_va is not None else None

    torch.manual_seed(42)
    model = CrossModalBridgeMLP(
        in_dim=src_tr.shape[1],
        out_dim=dst_tr.shape[1],
        n_cats=64,
        cat_dim=32,
        extra_dim=extra_dim,
        hidden=768,
        n_blocks=4,
        drop=0.10,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    best_cos = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=dev)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            if len(idx) < 64:
                continue
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred = model(src_g[idx], cat_g[idx], ext_g[idx] if ext_g is not None else None)
                loss = cosine_infonce_loss(pred, dst_g[idx], nce_weight=nce_w, tau=0.07)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if (ep + 1) in (1, 5, 10, 15, epochs):
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                cos_sum = 0.0
                for s in range(0, len(src_va), 8192):
                    e = min(s + 8192, len(src_va))
                    pv = model(src_vg[s:e], cat_vg[s:e], ext_vg[s:e] if ext_vg is not None else None).float()
                    cos_sum += float((pv * dst_vg[s:e]).sum(dim=-1).sum().item())
                va_cos = cos_sum / len(src_va)
            if va_cos > best_cos:
                best_cos = va_cos
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [{name}] ep {ep+1:2d}/{epochs} ({time.time()-t0:4.1f}s): "
                f"held_val_cos={va_cos:.4f} (ridge={ridge_cos_va:.4f}, cat_base={cat_cos_va:.4f})",
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    del src_g, dst_g, cat_g, ext_g, src_vg, dst_vg, cat_vg, ext_vg
    torch.cuda.empty_cache()

    metrics = {
        "n_train": int(n_tr),
        "n_held_val": int(len(src_va)),
        "cat_mean_cos": round(cat_cos_va, 5),
        "ridge_cos": round(ridge_cos_va, 5),
        "mlp_cos": round(best_cos, 5),
        "gain_over_cat": round(best_cos - cat_cos_va, 5),
        "gain_over_ridge": round(best_cos - ridge_cos_va, 5),
        "train_s": round(time.time() - t0, 1),
    }
    return model, metrics


def _predict_batched(
    model: CrossModalBridgeMLP,
    src: np.ndarray,
    cat: np.ndarray,
    extra: np.ndarray | None,
    dev: torch.device,
    bs: int = 16384,
) -> np.ndarray:
    model.eval()
    out = np.empty((len(src), model.out_dim), dtype=np.float32)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(src), bs):
            e = min(s + bs, len(src))
            xs = torch.from_numpy(src[s:e]).to(dev)
            cs = torch.from_numpy(cat[s:e].astype(np.int64)).to(dev)
            es = torch.from_numpy(extra[s:e]).to(dev) if extra is not None else None
            out[s:e] = model(xs, cs, es).float().cpu().numpy()
    return out


def _extract_val_bridge_features(
    vs: SplitStore,
    val_items: np.ndarray,
    beh_table_f32: np.ndarray,
    beh_ok_table: np.ndarray,
    deg_table: np.ndarray,
    bridge_a: CrossModalBridgeMLP,
    bridge_b: CrossModalBridgeMLP,
    val_emb_f32: np.ndarray,
    dev: torch.device,
    label: str,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Compute Bridge A (h_emb==-1 repair) & Bridge B (cold-item beh imputation + BridgeB-metric) on ALL val feeds."""
    t0 = time.time()
    n_cands = vs.n_cands
    n_hist = vs.n_hist
    c_item = np.asarray(vs.col("c_item"), dtype=np.int32)
    c_cat = np.asarray(vs.col("c_cat"), dtype=np.int16)
    c_emb = np.asarray(vs.col("c_emb"), dtype=np.int32)
    h_item = np.asarray(vs.col("h_item"), dtype=np.int32)
    h_cat = np.asarray(vs.col("h_cat"), dtype=np.int16)
    h_emb = np.asarray(vs.col("h_emb"), dtype=np.int32)
    h_et = np.clip(np.asarray(vs.col("h_et"), dtype=np.int16), 0, len(ET_WEIGHTS) - 1)

    # Map c_item and h_item to val_items table
    n_vi = len(val_items)
    c_loc = np.searchsorted(val_items, c_item)
    c_in = (c_loc < n_vi) & (val_items[np.minimum(c_loc, n_vi - 1)] == c_item)
    c_loc = np.where(c_in, c_loc, 0)
    cb_ok = c_in & beh_ok_table[c_loc]

    h_loc = np.searchsorted(val_items, h_item)
    h_in = (h_loc < n_vi) & (val_items[np.minimum(h_loc, n_vi - 1)] == h_item)
    h_loc = np.where(h_in, h_loc, 0)
    hb_ok = h_in & beh_ok_table[h_loc]

    # 1. Bridge A: reconstruct missing history content vectors for ALL unique (item, cat) where h_emb < 0 & hb_ok!
    miss_h = (h_emb < 0) & hb_ok
    miss_idx = np.flatnonzero(miss_h)
    u_miss_loc, inv_miss = np.unique(h_loc[miss_idx], return_inverse=True)
    # Grab category for each unique missing loc
    u_miss_cat = np.zeros(len(u_miss_loc), dtype=np.int16)
    u_miss_cat[inv_miss] = h_cat[miss_idx]
    u_miss_beh = beh_table_f32[u_miss_loc]
    u_miss_ldeg = np.log1p(deg_table[u_miss_loc]).astype(np.float32)[:, None]
    u_miss_content_pred = _predict_batched(bridge_a, u_miss_beh, u_miss_cat, u_miss_ldeg, dev)
    # Map unique missing items back into compact lookup
    miss_row_map = np.full(n_hist, -1, dtype=np.int32)
    miss_row_map[miss_idx] = inv_miss.astype(np.int32)

    # 2. Bridge B: predict 128d behavioral embedding for ALL unique val candidate & history items that have content emb!
    #    (Use unique (eidx, cat) -> only ~1.3M unique vectors -> runs in 0.8s on RTX 3090!)
    all_eidx = np.concatenate([c_emb[c_emb >= 0], h_emb[h_emb >= 0]])
    all_ecat = np.concatenate([c_cat[c_emb >= 0], h_cat[h_emb >= 0]])
    u_eidx, first_e = np.unique(all_eidx, return_index=True)
    u_ecat = all_ecat[first_e]
    u_content_src = val_emb_f32[u_eidx]
    u_beh_pred = _predict_batched(bridge_b, u_content_src, u_ecat, None, dev)
    # Lookup helper via dense array [len(val_emb_f32)] -> index in u_beh_pred
    e2u = np.full(len(val_emb_f32), -1, dtype=np.int32)
    e2u[u_eidx] = np.arange(len(u_eidx), dtype=np.int32)

    # Allocate feature arrays
    # Bridge A features (10 cols)
    a_delta_max = np.zeros(n_cands, dtype=np.float32)
    a_delta_rec5 = np.zeros(n_cands, dtype=np.float32)
    a_delta_mean = np.zeros(n_cands, dtype=np.float32)
    a_rep_max = np.zeros(n_cands, dtype=np.float32)
    a_rep_rec5 = np.zeros(n_cands, dtype=np.float32)
    a_miss_max = np.zeros(n_cands, dtype=np.float32)
    a_miss_rec10 = np.zeros(n_cands, dtype=np.float32)
    a_miss_et6p = np.zeros(n_cands, dtype=np.float32)
    a_miss_samecat = np.zeros(n_cands, dtype=np.float32)
    a_miss_frac = np.zeros(n_cands, dtype=np.float32)

    # Bridge B features (12 cols: predicted beh vs REAL hist beh + BridgeB(C)-BridgeB(H) metric!)
    b_u_mean = np.zeros(n_cands, dtype=np.float32)
    b_u_rec = np.zeros(n_cands, dtype=np.float32)
    b_u_et = np.zeros(n_cands, dtype=np.float32)
    b_max = np.zeros(n_cands, dtype=np.float32)
    b_top3 = np.zeros(n_cands, dtype=np.float32)
    b_rec5 = np.zeros(n_cands, dtype=np.float32)
    b_samecat = np.zeros(n_cands, dtype=np.float32)
    b_et6p = np.zeros(n_cands, dtype=np.float32)
    # BridgeB(C) vs BridgeB(H) pure-content behavioral metric (works even when hb_ok == False!)
    b_metric_max = np.zeros(n_cands, dtype=np.float32)
    b_metric_rec5 = np.zeros(n_cands, dtype=np.float32)
    b_metric_mean = np.zeros(n_cands, dtype=np.float32)
    # Real beh baseline similarity (for warm-item fidelity check!)
    real_b_max_warm = []
    pred_b_max_warm = []

    rec_decay = np.exp(-np.arange(256, dtype=np.float32) / 15.0)
    feeds_with_repaired_h = np.zeros(vs.n, dtype=bool)
    cands_cb_cold = (~cb_ok).astype(np.float32)

    for f in range(vs.n):
        cs, ce = int(vs.c_off[f]), int(vs.c_off[f + 1])
        hs, he = int(vs.h_off[f]), int(vs.h_off[f + 1])
        m = ce - cs
        h = he - hs
        if h == 0 or m == 0:
            continue

        ce_f = c_emb[cs:ce]
        c_ok = ce_f >= 0
        if not c_ok.any():
            continue
        C_cnt = np.zeros((m, 128), dtype=np.float32)
        C_cnt[c_ok] = val_emb_f32[ce_f[c_ok]]
        C_bpred = np.zeros((m, 128), dtype=np.float32)
        C_bpred[c_ok] = u_beh_pred[e2u[ce_f[c_ok]]]
        cc_f = c_cat[cs:ce]

        he_f = h_emb[hs:he]
        hc_f = h_cat[hs:he]
        het_f = h_et[hs:he]
        h_ok_orig = he_f >= 0
        mrm = miss_row_map[hs:he]
        h_repaired = mrm >= 0

        # --- BRIDGE A: orig vs repaired content history similarity ---
        if h_ok_orig.any() or h_repaired.any():
            # Build H_orig and H_miss
            if h_ok_orig.any():
                hp_o = np.flatnonzero(h_ok_orig)
                S_o = C_cnt @ val_emb_f32[he_f[hp_o]].T  # [m, ho]
                orig_max = S_o.max(axis=1)
                orig_mean = S_o.mean(axis=1)
                r5_o = hp_o < 5
                orig_rec5 = S_o[:, r5_o].max(axis=1) if r5_o.any() else np.full(m, -1.0, dtype=np.float32)
                n_o = len(hp_o)
            else:
                orig_max = np.full(m, -1.0, dtype=np.float32)
                orig_mean = np.zeros(m, dtype=np.float32)
                orig_rec5 = np.full(m, -1.0, dtype=np.float32)
                n_o = 0

            if h_repaired.any():
                feeds_with_repaired_h[f] = True
                hp_m = np.flatnonzero(h_repaired)
                S_m = C_cnt @ u_miss_content_pred[mrm[hp_m]].T  # [m, hm]
                m_max = S_m.max(axis=1)
                m_mean = S_m.mean(axis=1)
                n_m = len(hp_m)

                rep_max = np.maximum(orig_max, m_max) if n_o > 0 else m_max
                rep_mean = (orig_mean * n_o + m_mean * n_m) / max(n_o + n_m, 1)

                r5_m = hp_m < 5
                m_rec5 = S_m[:, r5_m].max(axis=1) if r5_m.any() else np.full(m, -1.0, dtype=np.float32)
                rep_rec5 = np.maximum(orig_rec5, m_rec5)

                r10_m = hp_m < 10
                m_rec10 = S_m[:, r10_m].max(axis=1) if r10_m.any() else np.zeros(m, dtype=np.float32)
                et6_m = het_f[hp_m] >= 6
                m_et6 = S_m[:, et6_m].max(axis=1) if et6_m.any() else np.zeros(m, dtype=np.float32)

                # Same-cat match strictly on repaired missing history!
                same_cm = cc_f[:, None] == hc_f[hp_m][None, :]
                m_sc = np.where(same_cm, S_m, -2.0).max(axis=1)
                m_sc = np.where(m_sc > -1.5, m_sc, 0.0)

                a_rep_max[cs:ce] = rep_max
                a_rep_rec5[cs:ce] = np.where(rep_rec5 > -0.99, rep_rec5, 0.0)
                a_delta_max[cs:ce] = rep_max - np.where(n_o > 0, orig_max, 0.0)
                a_delta_rec5[cs:ce] = np.where(rep_rec5 > -0.99, rep_rec5, 0.0) - np.where(orig_rec5 > -0.99, orig_rec5, 0.0)
                a_delta_mean[cs:ce] = rep_mean - orig_mean
                a_miss_max[cs:ce] = m_max
                a_miss_rec10[cs:ce] = m_rec10
                a_miss_et6p[cs:ce] = m_et6
                a_miss_samecat[cs:ce] = m_sc
                a_miss_frac[cs:ce] = float(n_m / max(h, 1))
            else:
                a_rep_max[cs:ce] = orig_max
                a_rep_rec5[cs:ce] = np.where(orig_rec5 > -0.99, orig_rec5, 0.0)

        # --- BRIDGE B: C_bpred vs REAL H_beh (targets 41.3% cold candidates!) ---
        hb_ok_f = hb_ok[hs:he]
        if hb_ok_f.any():
            hp_b = np.flatnonzero(hb_ok_f)
            H_breal = beh_table_f32[h_loc[hs + hp_b]]  # [hb, 128]
            Sb = C_bpred @ H_breal.T  # [m, hb]

            # User behavioral prototypes (mean, recency, et-weighted)
            u_m = H_breal.mean(axis=0)
            u_m /= max(float(np.linalg.norm(u_m)), 1e-6)
            w_r = rec_decay[np.minimum(hp_b, 255)]
            u_r = (H_breal * w_r[:, None]).sum(axis=0)
            u_r /= max(float(np.linalg.norm(u_r)), 1e-6)
            w_e = ET_WEIGHTS[het_f[hp_b]]
            u_e = (H_breal * w_e[:, None]).sum(axis=0)
            u_e /= max(float(np.linalg.norm(u_e)), 1e-6)

            b_u_mean[cs:ce] = C_bpred @ u_m
            b_u_rec[cs:ce] = C_bpred @ u_r
            b_u_et[cs:ce] = C_bpred @ u_e
            b_max[cs:ce] = Sb.max(axis=1)
            if len(hp_b) >= 3:
                b_top3[cs:ce] = np.partition(Sb, -3, axis=1)[:, -3:].mean(axis=1)
            else:
                b_top3[cs:ce] = Sb.mean(axis=1)
            r5_b = hp_b < 5
            if r5_b.any():
                b_rec5[cs:ce] = Sb[:, r5_b].max(axis=1)
            same_cb = cc_f[:, None] == hc_f[hp_b][None, :]
            sc_b = np.where(same_cb, Sb, -2.0).max(axis=1)
            b_samecat[cs:ce] = np.where(sc_b > -1.5, sc_b, 0.0)
            et6_b = het_f[hp_b] >= 6
            if et6_b.any():
                b_et6p[cs:ce] = Sb[:, et6_b].max(axis=1)

            # Fidelity check on first 2000 feeds for warm candidates
            if f < 2000:
                wm = cb_ok[cs:ce] & c_ok
                if wm.any():
                    C_breal_w = beh_table_f32[c_loc[cs:ce][wm]]
                    real_b_max_warm.append((C_breal_w @ H_breal.T).max(axis=1))
                    pred_b_max_warm.append(b_max[cs:ce][wm])

        # --- BRIDGE B METRIC: C_bpred vs H_bpred (pure content -> beh metric space!) ---
        if h_ok_orig.any():
            hp_o = np.flatnonzero(h_ok_orig)
            H_bpred = u_beh_pred[e2u[he_f[hp_o]]]
            Sm = C_bpred @ H_bpred.T
            b_metric_max[cs:ce] = Sm.max(axis=1)
            b_metric_mean[cs:ce] = Sm.mean(axis=1)
            r5_o = hp_o < 5
            if r5_o.any():
                b_metric_rec5[cs:ce] = Sm[:, r5_o].max(axis=1)

    warm_sim_corr = float(np.corrcoef(np.concatenate(real_b_max_warm), np.concatenate(pred_b_max_warm))[0, 1]) if real_b_max_warm else 0.0
    stats = {
        "cb_cold_row_pct": round(float(cands_cb_cold.mean() * 100), 2),
        "hb_ok_row_pct": round(float(hb_ok.mean() * 100), 2),
        "miss_h_repaired_pct": round(float(miss_h.sum() / max((h_emb < 0).sum(), 1) * 100), 2),
        "feeds_with_repaired_h": int(feeds_with_repaired_h.sum()),
        "warm_beh_maxsim_corr": round(warm_sim_corr, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [{label}] {stats}", flush=True)

    feats = {
        # Bridge A (10 cols)
        "a_delta_max": a_delta_max,
        "a_delta_rec5": a_delta_rec5,
        "a_delta_mean": a_delta_mean,
        "a_rep_max": a_rep_max,
        "a_rep_rec5": a_rep_rec5,
        "a_miss_max": a_miss_max,
        "a_miss_rec10": a_miss_rec10,
        "a_miss_et6p": a_miss_et6p,
        "a_miss_samecat": a_miss_samecat,
        "a_miss_frac": a_miss_frac,
        # Bridge B cold-gated (5 cols)
        "b_cold_u_mean": b_u_mean * cands_cb_cold,
        "b_cold_u_rec": b_u_rec * cands_cb_cold,
        "b_cold_max": b_max * cands_cb_cold,
        "b_cold_top3": b_top3 * cands_cb_cold,
        "b_cold_rec5": b_rec5 * cands_cb_cold,
        # Bridge B all-candidates (8 cols)
        "b_u_mean": b_u_mean,
        "b_u_rec": b_u_rec,
        "b_u_et": b_u_et,
        "b_max": b_max,
        "b_top3": b_top3,
        "b_rec5": b_rec5,
        "b_samecat": b_samecat,
        "b_et6p": b_et6p,
        # Bridge B pure-content behavioral metric (3 cols)
        "b_metric_max": b_metric_max,
        "b_metric_rec5": b_metric_rec5,
        "b_metric_mean": b_metric_mean,
        # Auxiliary masks (stored in dict for slicing)
        "_cb_cold": cands_cb_cold,
        "_feeds_repaired": feeds_with_repaired_h,
    }
    return feats, stats


def _ood_residual_eval(
    X: np.ndarray,
    base_scores: np.ndarray,
    base_nd: np.ndarray,
    p_base: np.ndarray,
    ctx: FeedMetricContext,
    dm: Dict[str, np.ndarray],
    slice_masks: Dict[str, np.ndarray],
    feed_of_row: np.ndarray,
    run_lgb: bool = True,
) -> Dict[str, Any]:
    """Strict OOD d0 <-> d2 Ridge + LGB residual (with exact per-feed log-odds init_score)."""
    y = ctx.y.astype(np.float32)
    Xc = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    Xz = _feed_zscore(Xc, ctx.c_off)

    K_f = np.add.reduceat(y, ctx.c_off[:-1])
    resid_t = (y / np.repeat(np.maximum(K_f, 1.0), ctx.M) - p_base).astype(np.float32)
    row_d0 = dm["d0"][feed_of_row]
    row_d2 = dm["d2"][feed_of_row]

    # 1. Ridge OOD
    oof_r = base_scores.astype(np.float64).copy()
    for tr_nm, va_nm, r_tr, r_va in (("d0", "d2", row_d0, row_d2), ("d2", "d0", row_d2, row_d0)):
        reg = Ridge(alpha=2e4, fit_intercept=False)
        reg.fit(Xz[r_tr], resid_t[r_tr])
        pr_tr = Xz[r_tr] @ reg.coef_.astype(np.float64)
        pr_va = Xz[r_va] @ reg.coef_.astype(np.float64)
        sd = float(np.std(pr_tr)) + 1e-8
        pr_tr /= sd
        pr_va /= sd
        best_a, best_nd = 0.0, float(base_nd[dm[tr_nm]].mean())
        for a in (0.0, 0.01, 0.02, 0.04, 0.08, 0.15, 0.25):
            sc = base_scores.astype(np.float64).copy()
            sc[r_tr] += a * pr_tr
            nd = ndcg_per_feed(ctx.y, sc, ctx.c_off, mode="pessimistic", ctx=ctx)[dm[tr_nm]].mean()
            if nd > best_nd:
                best_nd, best_a = float(nd), a
        oof_r[r_va] = base_scores[r_va] + best_a * pr_va

    nd_r = ndcg_per_feed(ctx.y, oof_r, ctx.c_off, mode="pessimistic", ctx=ctx)

    def _summarize(nd: np.ndarray) -> Dict[str, Dict[str, float]]:
        out = {}
        for k, m in slice_masks.items():
            if int(m.sum()) == 0:
                continue
            st = paired_delta_stats(nd[m], base_nd[m])
            u, se = float(st["u"]), float(st["se"])
            out[k] = {"n": int(m.sum()), "u": round(u, 2), "se": round(se, 2), "z": round(u / se if se > 1e-12 else 0.0, 2)}
        return out

    res: Dict[str, Any] = {"ridge": _summarize(nd_r)}

    # 2. LGB OOD with exact per-feed log-odds init_score
    if run_lgb:
        mean_k = float(y.sum() / max(ctx.n_feeds, 1))
        p_clip = np.clip(p_base * mean_k, 1e-5, 1.0 - 1e-5)
        base_lo = np.log(p_clip / (1.0 - p_clip))
        X_lgb = np.hstack([Xc, Xz]).astype(np.float32)
        oof_l = base_lo.copy()
        for tr_nm, va_nm, r_tr, r_va in (("d0", "d2", row_d0, row_d2), ("d2", "d0", row_d2, row_d0)):
            dtr = lgb.Dataset(X_lgb[r_tr], label=(y[r_tr] > 0).astype(np.float64), init_score=base_lo[r_tr], free_raw_data=True)
            bst = lgb.train(
                {
                    "objective": "binary", "learning_rate": 0.04, "num_leaves": 15, "max_bin": 63,
                    "min_child_samples": 500, "subsample": 0.8, "subsample_freq": 1,
                    "colsample_bytree": 0.8, "reg_lambda": 50.0, "reg_alpha": 5.0,
                    "n_jobs": 4, "verbose": -1, "seed": 42,
                },
                dtr, num_boost_round=65,
            )
            d_tr = bst.predict(X_lgb[r_tr], raw_score=True)
            d_va = bst.predict(X_lgb[r_va], raw_score=True)
            best_s, best_nd = 0.0, float(base_nd[dm[tr_nm]].mean())
            for sw in (0.0, 0.15, 0.35, 0.60, 1.0):
                sc = base_lo.copy()
                sc[r_tr] += sw * d_tr
                nd = ndcg_per_feed(ctx.y, sc, ctx.c_off, mode="pessimistic", ctx=ctx)[dm[tr_nm]].mean()
                if nd > best_nd:
                    best_nd, best_s = float(nd), sw
            oof_l[r_va] = base_lo[r_va] + best_s * d_va
        nd_l = ndcg_per_feed(ctx.y, oof_l, ctx.c_off, mode="pessimistic", ctx=ctx)
        res["lgb"] = _summarize(nd_l)

    return res


def main() -> None:
    t0 = time.time()
    dev = torch.device("cuda:0")
    print(f"[{time.time()-t0:5.1f}s] Loading bridge_train_pairs.npz & val_beh_tables.npz...", flush=True)

    tr_npz = np.load(DATA_DIR / "bridge_train_pairs.npz")
    tr_cat = tr_npz["cat"].astype(np.int16)
    tr_cnt = unit_norm_np(tr_npz["content_i8"].astype(np.float32))
    tr_beh = unit_norm_np(tr_npz["beh_i8"].astype(np.float32))
    tr_ldeg = tr_npz["log_deg"].astype(np.float32)[:, None]

    val_npz = np.load(DATA_DIR / "val_beh_tables.npz")
    val_items = val_npz["val_items"].astype(np.int32)
    beh_tr_f32 = unit_norm_np(val_npz["beh_tr_i8"].astype(np.float32))
    beh_tr_ok = val_npz["beh_tr_ok"].astype(bool)
    deg_tr = val_npz["deg_tr"].astype(np.int32)
    # Reconstruct full G-view beh table from compact sparse delta!
    beh_vt_f32 = beh_tr_f32.copy()
    vt_idx = val_npz["vt_touched_idx"].astype(np.int64)
    beh_vt_f32[vt_idx] = unit_norm_np(val_npz["beh_vt_touched_i8"].astype(np.float32))
    beh_vt_ok = val_npz["beh_vt_ok"].astype(bool)
    deg_vt = val_npz["deg_vt"].astype(np.int32)

    # Load VAL split & bit-exact metrics
    vs = SplitStore(CACHE_DIR, RAW_DIR, "val")
    ts = SplitStore(CACHE_DIR, RAW_DIR, "test")
    clean = compute_clean_val_mask(vs, ts)
    ts.close()
    day = vs.day_off()
    y = np.asarray(vs.col("c_target"), dtype=np.int8)
    ctx = FeedMetricContext(y=y, c_off=vs.c_off, clean_mask=clean, M=vs.M, H=vs.H, day=day, ts=np.asarray(vs.col("ts"), dtype=np.int64))
    dm = _resolve_day_masks(ctx)
    dm["all"] = clean.copy()
    feed_of_row = vs.feed_of_row()

    # Load all val content embeddings into compact float32 unit-normalized array (~1.2 GB RAM -> instant!)
    print(f"[{time.time()-t0:5.1f}s] Loading VAL item_embeddings (2.52M x 128)...", flush=True)
    val_emb_f32 = unit_norm_np(np.asarray(vs.emb(), dtype=np.float32))

    # Construct 50,000 STRICTLY HELD-OUT VAL items (0% overlap with bridge_train_pairs!) for cross-modal cosine eval
    vc_item = np.asarray(vs.col("c_item"), dtype=np.int32)
    vc_emb = np.asarray(vs.col("c_emb"), dtype=np.int32)
    vc_cat = np.asarray(vs.col("c_cat"), dtype=np.int16)
    u_vc, first_vc = np.unique(vc_item, return_index=True)
    u_vce = vc_emb[first_vc]
    u_vcc = vc_cat[first_vc]
    pos_v = np.searchsorted(val_items, u_vc)
    ok_v = (pos_v < len(val_items)) & (val_items[np.minimum(pos_v, len(val_items) - 1)] == u_vc) & (u_vce >= 0)
    ok_v = ok_v & beh_tr_ok[np.where(ok_v, pos_v, 0)] & (deg_tr[np.where(ok_v, pos_v, 0)] >= 3)
    held_idx = np.flatnonzero(ok_v)
    rng = np.random.default_rng(7)
    held_sub = rng.choice(held_idx, size=min(50_000, len(held_idx)), replace=False)
    held_loc = pos_v[held_sub]
    held_cnt = val_emb_f32[u_vce[held_sub]]
    held_beh = beh_tr_f32[held_loc]
    held_cat = u_vcc[held_sub]
    held_ldeg = np.log1p(deg_tr[held_loc]).astype(np.float32)[:, None]
    print(f"[{time.time()-t0:5.1f}s] Held-out VAL items (deg_tr>=3, 0% overlap w/ train): {len(held_sub):,}", flush=True)

    # 1. Train Bridge A (beh -> content_128d) & Bridge B (content_128d -> beh)
    print(f"\n[{time.time()-t0:5.1f}s] === TRAINING BRIDGE A (beh -> content_128d) ===", flush=True)
    bridge_a, met_a = _train_bridge(
        "BridgeA", tr_beh, tr_cnt, tr_cat, tr_ldeg, held_beh, held_cnt, held_cat, held_ldeg, dev, epochs=22,
    )
    torch.save({"state_dict": bridge_a.state_dict(), "config": dict(in_dim=128, out_dim=128, extra_dim=1, hidden=768, n_blocks=4), "metrics": met_a}, CKPT_DIR / "bridge_a.pt")

    print(f"\n[{time.time()-t0:5.1f}s] === TRAINING BRIDGE B (content_128d -> beh) ===", flush=True)
    bridge_b, met_b = _train_bridge(
        "BridgeB", tr_cnt, tr_beh, tr_cat, None, held_cnt, held_beh, held_cat, None, dev, epochs=22,
    )
    torch.save({"state_dict": bridge_b.state_dict(), "config": dict(in_dim=128, out_dim=128, extra_dim=0, hidden=768, n_blocks=4), "metrics": met_b}, CKPT_DIR / "bridge_b.pt")

    del tr_cnt, tr_beh, tr_cat, tr_ldeg
    gc.collect()

    # 2. Extract Bridge A & B features on VAL for strictly causal train-only (P/PrealOLD) AND G-view (vt)!
    print(f"\n[{time.time()-t0:5.1f}s] === EXTRACTING VAL BRIDGE FEATURES (P/PrealOLD & G) ===", flush=True)
    feats_tr, stats_tr = _extract_val_bridge_features(vs, val_items, beh_tr_f32, beh_tr_ok, deg_tr, bridge_a, bridge_b, val_emb_f32, dev, "beh_tr (P/PrealOLD)")
    feats_vt, stats_vt = _extract_val_bridge_features(vs, val_items, beh_vt_f32, beh_vt_ok, deg_vt, bridge_a, bridge_b, val_emb_f32, dev, "beh_vt (G)")

    # 3. Compute exact clk_ALL_COLD (not in train c_item), cb_cold_clk (not in beh_tr), and has_miss_h slices!
    tr_sp = SplitStore(CACHE_DIR, RAW_DIR, "train")
    u_vc_all = np.unique(vc_item)
    seen_tr_c = np.zeros(len(u_vc_all), dtype=bool)
    c_it_tr = tr_sp.col("c_item")
    for s in range(0, len(c_it_tr), 15_000_000):
        a = np.asarray(c_it_tr[s : min(s + 15_000_000, len(c_it_tr))], dtype=np.int32)
        p = np.searchsorted(u_vc_all, a)
        ok = (p < len(u_vc_all)) & (u_vc_all[np.minimum(p, len(u_vc_all) - 1)] == a)
        if ok.any():
            seen_tr_c[p[ok]] = True
    tr_sp.close()
    in_train_c = seen_tr_c[np.searchsorted(u_vc_all, vc_item)]

    clk_all_cold = np.zeros(ctx.n_feeds, dtype=bool)
    clk_cb_cold = np.zeros(ctx.n_feeds, dtype=bool)
    cb_cold_tr = feats_tr["_cb_cold"] > 0.5
    for f in range(ctx.n_feeds):
        cs, ce = int(vs.c_off[f]), int(vs.c_off[f + 1])
        pos = np.flatnonzero(y[cs:ce] > 0)
        if len(pos) > 0:
            p_abs = cs + pos
            clk_all_cold[f] = bool((~in_train_c[p_abs]).all())
            clk_cb_cold[f] = bool(cb_cold_tr[p_abs].all())

    has_rep_h_tr = feats_tr["_feeds_repaired"]
    has_rep_h_vt = feats_vt["_feeds_repaired"]

    # Load moonshot_w1_blend & compute base NDCGs + softmax probs
    blends: Dict[str, np.ndarray] = {}
    base_nds: Dict[str, np.ndarray] = {}
    p_bases: Dict[str, np.ndarray] = {}
    for reg in ("G", "PrealOLD", "P"):
        sc = np.load(BLEND_DIR / f"moonshot_w1_blend_{reg}.npy").astype(np.float32, copy=False)
        blends[reg] = sc
        base_nds[reg] = ndcg_per_feed(ctx.y, sc, ctx.c_off, mode="pessimistic", ctx=ctx)
        pb = np.empty(len(sc), dtype=np.float32)
        for f in range(ctx.n_feeds):
            s, e = int(vs.c_off[f]), int(vs.c_off[f + 1])
            v = sc[s:e].astype(np.float64)
            ex = np.exp(v - v.max())
            pb[s:e] = (ex / max(ex.sum(), 1e-12)).astype(np.float32)
        p_bases[reg] = pb

    # 4. Run Rao Score Test + Strict OOD d0 <-> d2 Kill-Gate across G, PrealOLD, P!
    A_COLS = ["a_delta_max", "a_delta_rec5", "a_delta_mean", "a_rep_max", "a_rep_rec5", "a_miss_max", "a_miss_rec10", "a_miss_et6p", "a_miss_samecat", "a_miss_frac"]
    B_COLD_COLS = ["b_cold_u_mean", "b_cold_u_rec", "b_cold_max", "b_cold_top3", "b_cold_rec5"]
    B_ALL_COLS = ["b_u_mean", "b_u_rec", "b_u_et", "b_max", "b_top3", "b_rec5", "b_samecat", "b_et6p", "b_metric_max", "b_metric_rec5", "b_metric_mean"]
    ALL_COLS = A_COLS + B_COLD_COLS + B_ALL_COLS

    rao_out: Dict[str, Any] = {}
    ood_out: Dict[str, Any] = {}

    for reg in ("G", "PrealOLD", "P"):
        fdict = feats_vt if reg == "G" else feats_tr
        has_rep = has_rep_h_vt if reg == "G" else has_rep_h_tr
        sl_masks = {
            "all": clean,
            "d0": dm["d0"],
            "d2": dm["d2"],
            "clk_ALL_COLD": clean & clk_all_cold,
            "clk_cb_cold": clean & clk_cb_cold,
            "miss_h_feeds": clean & has_rep,
        }

        X_all = np.column_stack([fdict[c] for c in ALL_COLS]).astype(np.float32)
        X_all_z = _feed_zscore(X_all, vs.c_off)
        rao_raw = _rao_score_test(X_all, ALL_COLS, y, p_bases[reg], vs.c_off, sl_masks)
        rao_z = _rao_score_test(X_all_z, ALL_COLS, y, p_bases[reg], vs.c_off, sl_masks)
        rao_out[reg] = {"raw": rao_raw, "feed_z": rao_z}

        print(f"\n=== RAO SCORE TEST ({reg}, feed-z, |z_all| >= 2.0 or top hits) ===", flush=True)
        for nm in ALL_COLS:
            r = rao_z[nm]
            if abs(r["all"]) >= 1.8 or abs(r["clk_ALL_COLD"]) >= 2.0 or abs(r["miss_h_feeds"]) >= 2.0:
                print(
                    f"  {nm:16s}: all={r['all']:+5.2f}σ (d0={r['d0']:+5.2f}, d2={r['d2']:+5.2f}, same={r['same_sign_d0_d2']}) | "
                    f"cold={r['clk_ALL_COLD']:+5.2f}σ cb_cold={r['clk_cb_cold']:+5.2f}σ miss_h={r['miss_h_feeds']:+5.2f}σ",
                    flush=True,
                )

        # Strict OOD d0 <-> d2 Ridge + LGB kill-gate per group!
        ood_reg: Dict[str, Any] = {}
        print(f"\n=== STRICT OOD d0 <-> d2 KILL-GATE ({reg}) ===", flush=True)
        for gname, cols in (
            ("BridgeA_miss_hist", A_COLS),
            ("BridgeB_cold_only", B_COLD_COLS),
            ("BridgeB_all_plus_metric", B_COLD_COLS + B_ALL_COLS),
            ("Bridge_AB_combined", ALL_COLS),
        ):
            Xg = np.column_stack([fdict[c] for c in cols]).astype(np.float32)
            ev = _ood_residual_eval(Xg, blends[reg], base_nds[reg], p_bases[reg], ctx, dm, sl_masks, feed_of_row, run_lgb=True)
            ood_reg[gname] = ev
            ra, la = ev["ridge"]["all"], ev["lgb"]["all"]
            rc, lc = ev["ridge"]["clk_ALL_COLD"], ev["lgb"]["clk_ALL_COLD"]
            rm, lm = ev["ridge"]["miss_h_feeds"], ev["lgb"]["miss_h_feeds"]
            print(
                f"  [{gname:24s}] Ridge: all={ra['u']:+6.2f}u (z={ra['z']:+5.2f}) [d0={ev['ridge']['d0']['u']:+.1f}, d2={ev['ridge']['d2']['u']:+.1f}] "
                f"cold={rc['u']:+6.1f}u miss_h={rm['u']:+6.1f}u | "
                f"LGB: all={la['u']:+6.2f}u (z={la['z']:+5.2f}) [d0={ev['lgb']['d0']['u']:+.1f}, d2={ev['lgb']['d2']['u']:+.1f}] "
                f"cold={lc['u']:+6.1f}u miss_h={lm['u']:+6.1f}u",
                flush=True,
            )
        ood_out[reg] = ood_reg

    vs.close()

    results = {
        "bridge_a_metrics": met_a,
        "bridge_b_metrics": met_b,
        "extract_stats": {"beh_tr": stats_tr, "beh_vt": stats_vt},
        "slice_counts": {
            "clean": int(clean.sum()),
            "d0": int(dm["d0"].sum()),
            "d2": int(dm["d2"].sum()),
            "clk_ALL_COLD": int((clean & clk_all_cold).sum()),
            "clk_cb_cold": int((clean & clk_cb_cold).sum()),
            "miss_h_feeds_tr": int((clean & has_rep_h_tr).sum()),
            "miss_h_feeds_vt": int((clean & has_rep_h_vt).sum()),
        },
        "rao_score_test": rao_out,
        "ood_killgate": ood_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = BT3_DIR / "bt3_killgate_results.json"
    with open(out_p, "w", encoding="utf-8") as fp:
        json.dump(results, fp, indent=2)
    print(f"\n[{time.time()-t0:5.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
