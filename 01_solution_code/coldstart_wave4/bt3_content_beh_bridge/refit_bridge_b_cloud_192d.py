"""Cloud Refit Script for Upgraded 192d BT3 Bridge B (beh64_v2 [64d] + sppmi_128d [128d]).

Designed for MS-3 / MS-4 at 03:00 MSK (~60-90s on 1x RTX PRO 6000 96GB):
  - Loads strictly TRAIN-only behavioral tables (`beh_tr_d0_8` by default, ZERO val/test histories!)
    from `/dev/shm/cache_beh64_v2` (64d) + `/dev/shm/cache_beh_sppmi_w8_128d` (128d).
  - Strictly excludes 100% of `val` and `test` item_ids (`c_item U h_item`) from training pairs
    (asserts exact `0` overlap!).
  - Samples up to 2,000,000 warm train items (present in both manifolds with deg >= min_deg),
    reads content_128d sequentially in sorted `eidx` order, and trains `CrossModalBridgeMLP`
    (in_dim=128, out_dim=192, hidden=768, n_blocks=4) with equal-energy [beh64/sqrt(2), sppmi128/sqrt(2)]
    unit targets and Cosine + InfoNCE loss.
  - Enforces a strict fail-closed held-out cosine parity gate on strictly unseen VAL warm items
    (overall 192d + beh64 sub-cos + sppmi128 sub-cos vs category-mean & Ridge baselines) before
    atomically writing `bridge_b_cloud_192d.pt` + SHA-256 receipt.

100% plug-compatible (dynamic `out_dim=192` from checkpoint `config`) with:
  - `bt3_content_beh_bridge/bt3_plugin.py::BT3BehMetricModule`
  - `wave4_pack/wave4_fixes_and_trainval_plan.py::Wave4BT3BehMetricModule`
  - `neural_s15/neural_s15_model.py::NeuralSetMetaRanker` (12th M x M pairwise channel)
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
_AVITO_ROOT = _HERE.parents[1]
for _p in (str(_HERE), str(_AVITO_ROOT / "ranker_core"), "/workspace/avito/ranker_core"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from ranker_core.data.split import SplitStore  # noqa: E402
from bridge_model import CrossModalBridgeMLP, cosine_infonce_loss, unit_norm_np  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            buf = fp.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _atomic_torch_save(payload: Dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}_", suffix=".pt", dir=str(dst.parent))
    os.close(fd)
    try:
        torch.save(payload, tmp_name)
        os.replace(tmp_name, dst)
    except BaseException:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _atomic_write_json(payload: Dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}_", suffix=".json", dir=str(dst.parent))
    os.close(fd)
    try:
        with open(tmp_name, "w", encoding="utf-8", newline="\n") as fp:
            json.dump(payload, fp, indent=2, sort_keys=True)
            fp.write("\n")
        os.replace(tmp_name, dst)
    except BaseException:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def _load_beh_table(beh_dir: Path, table_prefix: str) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Open read-only sorted `{table_prefix}_{items,emb,deg}.npy` arrays."""
    it_p = beh_dir / f"{table_prefix}_items.npy"
    em_p = beh_dir / f"{table_prefix}_emb.npy"
    dg_p = beh_dir / f"{table_prefix}_deg.npy"
    if not it_p.is_file() or not em_p.is_file():
        raise FileNotFoundError(f"Missing behavioral table files under {beh_dir} for prefix {table_prefix!r}")
    items = np.load(it_p, mmap_mode="r")
    emb = np.load(em_p, mmap_mode="r")
    deg = np.load(dg_p, mmap_mode="r") if dg_p.is_file() else None
    if len(items) != len(emb):
        raise ValueError(f"Length mismatch in {beh_dir}/{table_prefix}: items={len(items)} != emb={len(emb)}")
    if len(items) >= 2 and not bool(np.all(items[:-1] < items[1:])):
        raise ValueError(f"Behavioral items array {it_p} is not strictly sorted ascending!")
    return items, emb, deg


def _lookup_sorted(table_items: np.ndarray, query_items: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (hit_mask, row_idx) via binary search against strictly sorted table_items."""
    n = len(table_items)
    if n == 0 or len(query_items) == 0:
        return np.zeros(len(query_items), dtype=bool), np.zeros(len(query_items), dtype=np.int64)
    pos = np.searchsorted(table_items, query_items)
    pos_clip = np.minimum(pos, n - 1)
    hit = (pos < n) & (table_items[pos_clip] == query_items)
    return hit, np.where(hit, pos_clip, 0)


def _concat_equal_energy(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """L2-normalize each manifold separately, then concatenate with equal 50/50 energy."""
    u1 = unit_norm_np(v1.astype(np.float32, copy=False))
    u2 = unit_norm_np(v2.astype(np.float32, copy=False))
    inv_s2 = np.float32(1.0 / math.sqrt(2.0))
    comb = np.concatenate([u1 * inv_s2, u2 * inv_s2], axis=1)
    return unit_norm_np(comb)


def _gather_unique_split_items(
    split: SplitStore,
    *,
    max_scan_rows: Optional[int] = None,
    from_end: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect unique (item_id, eidx, cat) with valid eidx >= 0 from split c_item (and h_item if small)."""
    c_it = split.col("c_item")
    c_em = split.col("c_emb")
    c_ct = split.col("c_cat")
    tot = len(c_it)
    start = max(0, tot - int(max_scan_rows)) if (max_scan_rows is not None and from_end) else 0
    end = tot if from_end or max_scan_rows is None else min(tot, int(max_scan_rows))

    # Collect in chunks and deduplicate
    it_parts, em_parts, ct_parts = [], [], []
    CHUNK = 15_000_000
    for s in range(start, end, CHUNK):
        e = min(s + CHUNK, end)
        it = np.asarray(c_it[s:e], dtype=np.int32)
        em = np.asarray(c_em[s:e], dtype=np.int32)
        ct = np.asarray(c_ct[s:e], dtype=np.int8)
        ok = (it > 0) & (em >= 0)
        if not ok.any():
            continue
        it_ok, em_ok, ct_ok = it[ok], em[ok], ct[ok]
        u_it, first = np.unique(it_ok, return_index=True)
        it_parts.append(u_it)
        em_parts.append(em_ok[first])
        ct_parts.append(ct_ok[first])

    if not it_parts:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int8)
    all_it = np.concatenate(it_parts)
    all_em = np.concatenate(em_parts)
    all_ct = np.concatenate(ct_parts)
    u_it, first = np.unique(all_it, return_index=True)
    return u_it, all_em[first], all_ct[first]


def _collect_excluded_items(cache_dir: Path, raw_dir: Path, splits: Sequence[str] = ("val", "test")) -> np.ndarray:
    """Collect sorted unique item_ids across val & test (c_item U h_item) for strict zero-leak exclusion."""
    parts = []
    for sp_name in splits:
        if not (cache_dir / sp_name / "meta.json").is_file():
            continue
        sp = SplitStore(cache_dir, raw_dir, sp_name)
        try:
            for col_name in ("c_item", "h_item"):
                if sp.has_col(col_name):
                    arr = np.asarray(sp.col(col_name), dtype=np.int32)
                    parts.append(np.unique(arr[arr > 0]))
        finally:
            sp.close()
    if not parts:
        return np.empty(0, dtype=np.int32)
    return np.unique(np.concatenate(parts))


def _sequential_read_embs(split: SplitStore, eidx: np.ndarray) -> np.ndarray:
    """Read int8 embeddings in sorted eidx order (minimizes disk page faults) and return unit float32."""
    n = len(eidx)
    if n == 0:
        return np.empty((0, 128), dtype=np.float32)
    ord_e = np.argsort(eidx)
    mm = split.emb()
    out_i8 = np.empty((n, mm.shape[1]), dtype=np.int8)
    for s in range(0, n, 100_000):
        idx_c = ord_e[s : min(s + 100_000, n)]
        out_i8[idx_c] = np.asarray(mm[eidx[idx_c]], dtype=np.int8)
    return unit_norm_np(out_i8.astype(np.float32))


def _fit_baselines_and_eval(
    src_tr: np.ndarray,
    dst_tr: np.ndarray,
    cat_tr: np.ndarray,
    src_va: np.ndarray,
    dst_va: np.ndarray,
    cat_va: np.ndarray,
    d1: int,
) -> Dict[str, float]:
    """Compute category-mean and closed-form Ridge baselines on held-out val items (192d + sub-manifolds)."""
    out_d = dst_tr.shape[1]
    cat_means_y = np.zeros((64, out_d), dtype=np.float64)
    cat_means_x = np.zeros((64, src_tr.shape[1]), dtype=np.float64)
    for c in range(64):
        mc = cat_tr == c
        if mc.any():
            vy = dst_tr[mc].mean(axis=0, dtype=np.float64)
            cat_means_y[c] = vy / max(np.linalg.norm(vy), 1e-8)
            cat_means_x[c] = src_tr[mc].mean(axis=0, dtype=np.float64)

    c_va_clip = np.clip(cat_va, 0, 63)
    cat_pred = cat_means_y[c_va_clip].astype(np.float32)
    cat_cos = float(np.sum(cat_pred * dst_va, axis=1).mean())
    cat_cos_b1 = float(np.sum(unit_norm_np(cat_pred[:, :d1]) * unit_norm_np(dst_va[:, :d1]), axis=1).mean())
    cat_cos_b2 = float(np.sum(unit_norm_np(cat_pred[:, d1:]) * unit_norm_np(dst_va[:, d1:]), axis=1).mean())

    n_r = min(len(src_tr), 150_000)
    c_tr_clip = np.clip(cat_tr[:n_r], 0, 63)
    xc = (src_tr[:n_r] - cat_means_x[c_tr_clip]).astype(np.float64)
    yc = (dst_tr[:n_r] - cat_means_y[c_tr_clip]).astype(np.float64)
    xx = xc.T @ xc
    reg_eye = np.eye(xx.shape[0], dtype=np.float64) * max(0.01 * float(np.diag(xx).mean()), 1e-6)
    beta = np.linalg.solve(xx + reg_eye, xc.T @ yc)
    ridge_pred = unit_norm_np(cat_means_y[c_va_clip] + (src_va - cat_means_x[c_va_clip]) @ beta)
    ridge_cos = float(np.sum(ridge_pred * dst_va, axis=1).mean())
    ridge_cos_b1 = float(np.sum(unit_norm_np(ridge_pred[:, :d1]) * unit_norm_np(dst_va[:, :d1]), axis=1).mean())
    ridge_cos_b2 = float(np.sum(unit_norm_np(ridge_pred[:, d1:]) * unit_norm_np(dst_va[:, d1:]), axis=1).mean())

    return {
        "cat_mean_cos": round(cat_cos, 5),
        "cat_mean_beh1_cos": round(cat_cos_b1, 5),
        "cat_mean_beh2_cos": round(cat_cos_b2, 5),
        "ridge_cos": round(ridge_cos, 5),
        "ridge_beh1_cos": round(ridge_cos_b1, 5),
        "ridge_beh2_cos": round(ridge_cos_b2, 5),
    }


def refit_bridge_b_192d(
    *,
    cache_dir: Path,
    raw_dir: Path,
    beh1_dir: Path,
    beh2_dir: Path,
    out_ckpt: Path,
    table_prefix: str = "beh_tr_d0_8",
    max_train_items: int = 2_000_000,
    max_val_items: int = 50_000,
    max_scan_rows: int = 120_000_000,
    min_log_deg: float = math.log1p(3.0) - 1e-4,
    hidden: int = 768,
    n_blocks: int = 4,
    drop: float = 0.10,
    epochs: int = 20,
    batch_size: int = 4096,
    lr: float = 1.5e-3,
    nce_w: float = 0.15,
    tau: float = 0.07,
    min_gain_over_cat: float = 0.020,
    min_gain_over_ridge: float = 0.005,
    device_str: str = "auto",
    seed: int = 42,
    force_save: bool = False,
) -> Dict[str, Any]:
    """Train & gate the upgraded 192d (beh64_v2 + sppmi_128d) Bridge B checkpoint."""
    t0 = time.time()
    if device_str == "auto":
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device_str)
    use_amp = dev.type == "cuda"
    print(f"[{time.time()-t0:5.1f}s] refit_bridge_b_cloud_192d | dev={dev} | table={table_prefix}", flush=True)

    # 1. Load both strictly train-only behavioral tables (same SVD frame for train & held-out val eval!)
    b1_items, b1_emb, b1_deg = _load_beh_table(beh1_dir, table_prefix)
    b2_items, b2_emb, b2_deg = _load_beh_table(beh2_dir, table_prefix)
    d1 = int(b1_emb.shape[1])
    d2 = int(b2_emb.shape[1])
    out_dim = d1 + d2
    print(
        f"[{time.time()-t0:5.1f}s] Loaded beh1={b1_emb.shape} ({beh1_dir.name}) + "
        f"beh2={b2_emb.shape} ({beh2_dir.name}) -> out_dim={out_dim}",
        flush=True,
    )

    # 2. Collect ALL val + test items for strict zero-leak exclusion from training!
    excluded_vt = _collect_excluded_items(cache_dir, raw_dir, ("val", "test"))
    print(f"[{time.time()-t0:5.1f}s] Excluded val U test unique items: {len(excluded_vt):,}", flush=True)

    # 3. Collect warm train items strictly disjoint from val U test and present in BOTH beh1 & beh2!
    tr_sp = SplitStore(cache_dir, raw_dir, "train")
    tr_it, tr_em, tr_ct = _gather_unique_split_items(tr_sp, max_scan_rows=max_scan_rows, from_end=True)

    ex_hit, _ = _lookup_sorted(excluded_vt, tr_it)
    keep_tr = ~ex_hit
    h1, idx1 = _lookup_sorted(b1_items, tr_it)
    h2, idx2 = _lookup_sorted(b2_items, tr_it)
    keep_tr &= h1 & h2
    if b1_deg is not None and min_log_deg > 0.0:
        keep_tr &= np.asarray(b1_deg[idx1], dtype=np.float32) >= float(min_log_deg)
    if b2_deg is not None and min_log_deg > 0.0:
        keep_tr &= np.asarray(b2_deg[idx2], dtype=np.float32) >= float(min_log_deg)

    elig_idx = np.flatnonzero(keep_tr)
    if len(elig_idx) == 0:
        tr_sp.close()
        raise RuntimeError("Zero eligible warm train items found after beh1 & beh2 & ~val/test filtering!")

    rng = np.random.default_rng(seed)
    if len(elig_idx) > max_train_items:
        elig_idx = np.sort(rng.choice(elig_idx, size=max_train_items, replace=False))

    sel_tr_items = tr_it[elig_idx]
    # Hard safety invariant: ZERO overlap with val/test!
    chk_ov, _ = _lookup_sorted(excluded_vt, sel_tr_items)
    n_ov = int(chk_ov.sum())
    if n_ov != 0:
        tr_sp.close()
        raise RuntimeError(f"LEAKAGE GUARD TRIPPED: {n_ov} train bridge items overlap val/test!")

    src_tr = _sequential_read_embs(tr_sp, tr_em[elig_idx])
    cat_tr = tr_ct[elig_idx].astype(np.int16)
    dst_tr = _concat_equal_energy(
        np.asarray(b1_emb[idx1[elig_idx]], dtype=np.float32),
        np.asarray(b2_emb[idx2[elig_idx]], dtype=np.float32),
    )
    tr_sp.close()
    print(f"[{time.time()-t0:5.1f}s] Built {len(src_tr):,} train pairs (0 val/test overlap) -> {src_tr.shape} => {dst_tr.shape}", flush=True)

    # 4. Collect strictly unseen VAL warm items (evaluated in the EXACT SAME `table_prefix` SVD basis!)
    va_sp = SplitStore(cache_dir, raw_dir, "val")
    va_it, va_em, va_ct = _gather_unique_split_items(va_sp, max_scan_rows=None, from_end=True)
    vh1, vidx1 = _lookup_sorted(b1_items, va_it)
    vh2, vidx2 = _lookup_sorted(b2_items, va_it)
    keep_va = vh1 & vh2
    if b1_deg is not None and min_log_deg > 0.0:
        keep_va &= np.asarray(b1_deg[vidx1], dtype=np.float32) >= float(min_log_deg)
    if b2_deg is not None and min_log_deg > 0.0:
        keep_va &= np.asarray(b2_deg[vidx2], dtype=np.float32) >= float(min_log_deg)
    va_elig = np.flatnonzero(keep_va)
    if len(va_elig) == 0:
        va_sp.close()
        raise RuntimeError("Zero eligible held-out VAL warm items found in beh1 & beh2!")
    if len(va_elig) > max_val_items:
        va_elig = np.sort(rng.choice(va_elig, size=max_val_items, replace=False))

    src_va = _sequential_read_embs(va_sp, va_em[va_elig])
    cat_va = va_ct[va_elig].astype(np.int16)
    dst_va = _concat_equal_energy(
        np.asarray(b1_emb[vidx1[va_elig]], dtype=np.float32),
        np.asarray(b2_emb[vidx2[va_elig]], dtype=np.float32),
    )
    va_sp.close()
    print(f"[{time.time()-t0:5.1f}s] Held-out VAL eval items: {len(src_va):,}", flush=True)

    # 5. Baselines (Category-mean & Ridge)
    base_metrics = _fit_baselines_and_eval(src_tr, dst_tr, cat_tr, src_va, dst_va, cat_va, d1)
    print(
        f"[{time.time()-t0:5.1f}s] Baselines: cat={base_metrics['cat_mean_cos']:.4f} "
        f"(b1={base_metrics['cat_mean_beh1_cos']:.4f}, b2={base_metrics['cat_mean_beh2_cos']:.4f}) | "
        f"ridge={base_metrics['ridge_cos']:.4f} "
        f"(b1={base_metrics['ridge_beh1_cos']:.4f}, b2={base_metrics['ridge_beh2_cos']:.4f})",
        flush=True,
    )

    # 6. Train CrossModalBridgeMLP(in_dim=128, out_dim=192) on GPU (or CPU in unit test)
    in_dim = int(src_tr.shape[1])
    torch.manual_seed(seed)
    cfg = {
        "in_dim": in_dim,
        "out_dim": out_dim,
        "n_cats": 64,
        "cat_dim": 32,
        "extra_dim": 0,
        "hidden": int(hidden),
        "n_blocks": int(n_blocks),
        "drop": float(drop),
    }
    model = CrossModalBridgeMLP(**cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

    n_tr = len(src_tr)
    # Keep training data on GPU if it fits comfortably (< 4 GB -> 2M x 320 x 4B = 2.56 GB, fits easily on 96GB PRO 6000!)
    on_gpu_data = dev.type == "cuda" and (src_tr.nbytes + dst_tr.nbytes) < int(12e9)
    if on_gpu_data:
        src_t = torch.from_numpy(src_tr).to(dev)
        dst_t = torch.from_numpy(dst_tr).to(dev)
        cat_t = torch.from_numpy(cat_tr.astype(np.int64)).to(dev)
    else:
        src_t = torch.from_numpy(src_tr)
        dst_t = torch.from_numpy(dst_tr)
        cat_t = torch.from_numpy(cat_tr.astype(np.int64))

    src_vt = torch.from_numpy(src_va).to(dev)
    dst_vt = torch.from_numpy(dst_va).to(dev)
    cat_vt = torch.from_numpy(cat_va.astype(np.int64)).to(dev)

    best_cos = -2.0
    best_b1 = -2.0
    best_b2 = -2.0
    best_state: Optional[Dict[str, torch.Tensor]] = None

    eff_bs = min(batch_size, max(8, n_tr))
    eval_epochs = {1, max(1, epochs // 4), max(1, epochs // 2), max(1, (3 * epochs) // 4), epochs}

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=dev if on_gpu_data else "cpu")
        for s in range(0, n_tr, eff_bs):
            idx = perm[s : s + eff_bs]
            if len(idx) < 8 and n_tr >= 8:
                continue
            xs = src_t[idx] if on_gpu_data else src_t[idx].to(dev, non_blocking=True)
            ys = dst_t[idx] if on_gpu_data else dst_t[idx].to(dev, non_blocking=True)
            cs = cat_t[idx] if on_gpu_data else cat_t[idx].to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(xs, cs)
                    loss = cosine_infonce_loss(pred, ys, nce_weight=nce_w, tau=tau)
            else:
                pred = model(xs, cs)
                loss = cosine_infonce_loss(pred, ys, nce_weight=nce_w, tau=tau)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep in eval_epochs:
            model.eval()
            c_all = c_b1 = c_b2 = 0.0
            with torch.no_grad():
                for s in range(0, len(src_va), 8192):
                    e = min(s + 8192, len(src_va))
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pv = model(src_vt[s:e], cat_vt[s:e]).float()
                    else:
                        pv = model(src_vt[s:e], cat_vt[s:e]).float()
                    tv = dst_vt[s:e].float()
                    c_all += float((pv * tv).sum(dim=-1).sum().item())
                    p1 = torch.nn.functional.normalize(pv[:, :d1], dim=-1)
                    t1 = torch.nn.functional.normalize(tv[:, :d1], dim=-1)
                    p2 = torch.nn.functional.normalize(pv[:, d1:], dim=-1)
                    t2 = torch.nn.functional.normalize(tv[:, d1:], dim=-1)
                    c_b1 += float((p1 * t1).sum(dim=-1).sum().item())
                    c_b2 += float((p2 * t2).sum(dim=-1).sum().item())
            va_cos = c_all / len(src_va)
            va_b1 = c_b1 / len(src_va)
            va_b2 = c_b2 / len(src_va)
            if va_cos > best_cos:
                best_cos, best_b1, best_b2 = va_cos, va_b1, va_b2
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(
                f"  [BridgeB-{out_dim}d] ep {ep:2d}/{epochs} ({time.time()-t0:5.1f}s): "
                f"cos={va_cos:.4f} (b1={va_b1:.4f}, b2={va_b2:.4f}) | "
                f"ridge={base_metrics['ridge_cos']:.4f}, cat={base_metrics['cat_mean_cos']:.4f}",
                flush=True,
            )

    assert best_state is not None
    all_finite = all(bool(torch.isfinite(v).all()) for v in best_state.values())
    gain_cat = best_cos - base_metrics["cat_mean_cos"]
    gain_ridge = best_cos - base_metrics["ridge_cos"]
    gate_pass = bool(
        all_finite
        and gain_cat >= float(min_gain_over_cat)
        and gain_ridge >= float(min_gain_over_ridge)
        and best_b1 > base_metrics["cat_mean_beh1_cos"]
        and best_b2 > base_metrics["cat_mean_beh2_cos"]
    )

    metrics = {
        **base_metrics,
        "mlp_cos": round(best_cos, 5),
        "mlp_beh1_cos": round(best_b1, 5),
        "mlp_beh2_cos": round(best_b2, 5),
        "gain_over_cat": round(gain_cat, 5),
        "gain_over_ridge": round(gain_ridge, 5),
        "n_train_items": int(n_tr),
        "n_val_items": int(len(src_va)),
        "n_val_test_overlap": 0,
        "all_weights_finite": all_finite,
        "gate_pass": gate_pass,
        "elapsed_s": round(time.time() - t0, 1),
    }

    receipt: Dict[str, Any] = {
        "out_ckpt": str(out_ckpt),
        "table_prefix": table_prefix,
        "beh1_dir": str(beh1_dir),
        "beh2_dir": str(beh2_dir),
        "d1": d1,
        "d2": d2,
        "out_dim": out_dim,
        "config": cfg,
        "metrics": metrics,
        "saved": False,
        "sha256": None,
    }

    if gate_pass or force_save:
        payload = {
            "state_dict": best_state,
            "config": cfg,
            "metrics": metrics,
            "manifold_meta": {
                "table_prefix": table_prefix,
                "beh1_dim": d1,
                "beh2_dim": d2,
                "fusion": "equal_energy_l2_concat",
            },
        }
        _atomic_torch_save(payload, out_ckpt)
        receipt["saved"] = True
        receipt["sha256"] = _sha256_file(out_ckpt)
        print(f"[{time.time()-t0:5.1f}s] GATE={'PASS' if gate_pass else 'FORCED'} -> Saved {out_ckpt} (sha256={receipt['sha256'][:16]})", flush=True)
    else:
        print(
            f"[{time.time()-t0:5.1f}s] GATE FAIL (gain_cat={gain_cat:+.4f}, gain_ridge={gain_ridge:+.4f}) -> Refusing to write {out_ckpt}!",
            flush=True,
        )

    receipt_path = out_ckpt.with_suffix(".receipt.json")
    _atomic_write_json(receipt, receipt_path)

    del src_t, dst_t, cat_t, src_vt, dst_vt, cat_vt
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Cloud refit for upgraded 192d BT3 Bridge B (beh64_v2 + sppmi_128d).")
    ap.add_argument("--cache-dir", type=Path, default=Path("/workspace/avito/cache"))
    ap.add_argument("--raw-dir", type=Path, default=Path("/workspace/avito/raw"))
    ap.add_argument("--beh1-dir", type=Path, default=Path("/dev/shm/cache_beh64_v2"))
    ap.add_argument("--beh2-dir", type=Path, default=Path("/dev/shm/cache_beh_sppmi_w8_128d"))
    ap.add_argument("--table-prefix", type=str, default="beh_tr_d0_8")
    ap.add_argument(
        "--out-ckpt",
        type=Path,
        default=Path("/workspace/avito/coldstart_wave4/bt3_content_beh_bridge/checkpoints/bridge_b_cloud_192d.pt"),
    )
    ap.add_argument("--max-train-items", type=int, default=2_000_000)
    ap.add_argument("--max-val-items", type=int, default=50_000)
    ap.add_argument("--max-scan-rows", type=int, default=120_000_000)
    ap.add_argument("--min-deg", type=float, default=3.0)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--n-blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--nce-w", type=float, default=0.15)
    ap.add_argument("--min-gain-over-cat", type=float, default=0.020)
    ap.add_argument("--min-gain-over-ridge", type=float, default=0.005)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-save", action="store_true")
    args = ap.parse_args(argv)

    receipt = refit_bridge_b_192d(
        cache_dir=args.cache_dir,
        raw_dir=args.raw_dir,
        beh1_dir=args.beh1_dir,
        beh2_dir=args.beh2_dir,
        out_ckpt=args.out_ckpt,
        table_prefix=args.table_prefix,
        max_train_items=args.max_train_items,
        max_val_items=args.max_val_items,
        max_scan_rows=args.max_scan_rows,
        min_log_deg=math.log1p(args.min_deg) - 1e-4 if args.min_deg > 0 else 0.0,
        hidden=args.hidden,
        n_blocks=args.n_blocks,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        nce_w=args.nce_w,
        min_gain_over_cat=args.min_gain_over_cat,
        min_gain_over_ridge=args.min_gain_over_ridge,
        device_str=args.device,
        seed=args.seed,
        force_save=args.force_save,
    )
    return 0 if receipt["saved"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
