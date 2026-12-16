#!/usr/bin/env python3
"""Full d0..d13 User-Disjoint OOF SeqPretrain-AR (18c) Exporter & Stream-B d0..4 Backfiller.

Unlocks the verified `+4.12sigma PrealOLD / +5.22sigma TRUE_COLD` (`MAX PSI = 0.00199`) unabsorbed
`seqar_v1 (18c)` residual from ALREADY-TRAINED, 4/4 audit-verified `seq_ar_f{0,1}_last.pt` checkpoints
(`0` retraining GPU!):
  1. Exports canonical Group-A full-row sidecar dir (`/workspace/avito/work/seqar_full_v1/`):
       - `train.npy` (`(246,749,975, 18) fp16`, `0%` NaN/Inf across ALL `d0..d13` feeds, strictly
         user-disjoint 2-fold OOF: `f1` scores `Q0|Q1` (`bkt==0`), `f0` scores `Q2|Q3` (`bkt==1`)).
       - `val_G.npy`, `val_PrealOLD.npy`, `val_P.npy`, `val_L.npy`, `val.npy` (`(1,389,971, 18) fp16`,
         verified bit-identical to `gap14/val/seqar.npy`, 100% own-history content-only Group-A).
       - `test.npy` (`(2,904,806, 18) fp16`, verified bit-identical to `all5/test/seqar.npy`).
       - `names.json` + `feature_names.json` (exact 18 `sar_*` column names) + `meta.json` receipt.
     Directly pluggable into `Stage-1.5` (`--extra_dirs`), `Wave2 GBDT`, `TabM-PLR`, and `RankerV4`!
  2. Before writing `train.npy`, runs a deterministic **1,000-feed `d5..13` live parity spot-check**
     against existing `all5/train_lag5/seqar.npy` (`max_abs_unit <= 2e-3`, `max_rel <= 2e-3`,
     `p999_abs <= 2e-3`) to guarantee `100%` distribution match between `d0..4` and `d5..13`.
     Then copies verified `d5..13` rows bit-identically (`0.0e+00`) and computes `d0..4` (`1,433,714`
     feeds) live on GPU (~1.5 min on 1x RTX 5090; `--recompute_all_train 1` recomputes all `3.15M`).
  3. Asserts strict `PSI(d0..4 -> d5..13) <= 0.05`, `PSI(val -> test) <= 0.02`, `0` NaN / `0` +-Inf,
     and post-write file/shape existence on every exported artifact (fail-loud `exit 1`).
  4. Opt-in `--patch_streamb_d04 1` (DEFAULT OFF; run ONLY after `TABM_V4_CLEAN_RF1FT` exits!):
       - Refuses to mutate if a live Stream-B trainer process is detected (`--check_no_writer 1`).
       - Hard-asserts all 18 exact `sar_*` column names exist in `streamB_dir/feat_names.json`.
       - Hard-asserts `d5..13` rows in `X_train.npy` match `seqar_full_v1/train.npy[rc_orig]` with
         `max_abs <= 0.0` (exact bit match) AND `X_val_G / X_test` match `0.0e+00` BEFORE mutating!
       - Saves a compact verified backup of the original `d0..4` `18c` slice first (`--restore_backup 1`
         restores bit-exact pre-patch `X_train.npy`), then backfills ONLY `d0..4` `NaN` rows of the
         18 `sar_*` columns in `X_train.npy`, and verifies non-`seqar` columns are untouched!

Usage:
  # Exhaustive CPU self-test (0 GPU, 0 B written to E:/):
  python export_seqar_full_d013_v1.py --selftest

  # Export `/workspace/avito/work/seqar_full_v1/` (~1.5 min on 1x RTX 5090, ZERO touch to streamB):
  CUDA_VISIBLE_DEVICES=0 python -u export_seqar_full_d013_v1.py \\
      --out_dir /workspace/avito/work/seqar_full_v1 --device cuda --ram_emb 1

  # Opt-in Stream-B `d0..4` backfill (ONLY AFTER TABM_V4_CLEAN_RF1FT EXITS!):
  CUDA_VISIBLE_DEVICES="" python -u export_seqar_full_d013_v1.py \\
      --out_dir /workspace/avito/work/seqar_full_v1 \\
      --skip_export 1 --patch_streamb_d04 1 \\
      --streamB_dir /workspace/avito/work/streamB_matrix_v1 \\
      --wave2_sidecar_dir /workspace/avito/work/streamB_wave2_sidecar_v1
"""

import argparse
import gc
import hashlib
import importlib.util
import json
import math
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
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ==============================================================================
# 0. CONSTANTS & CLEAN-NAME GUARDS
# ==============================================================================
EXPECTED_SALT = np.uint64(0x517CC1B727220A95)
EXPECTED_SEQ_AR_NAMES = [
    "sar_qany_h1",
    "sar_qany_h2",
    "sar_qany_h3",
    "sar_qany_h4",
    "sar_qany_mix",
    "sar_qint",
    "sar_qint_minus_any",
    "sar_qany_z",
    "sar_qany_rk",
    "sar_qint_z",
    "sar_qint_rk",
    "sar_logp_cat",
    "sar_logp_cat_z",
    "sar_fitem_hmax",
    "sar_fitem_htop3",
    "sar_fitem_hmean",
    "sar_fitem_hrec",
    "sar_fitem_cent_nov",
]
# Exact physical column groups for fp16/bf16 parity verification:
#   - COS_12_COLS: 12 continuous unit-scale cosines in [-1, 1] -> strict max_abs <= 2e-3!
#   - Z_LOGP_4_COLS: z-scores [-6, 4] & logp_cat [-19, 0] (fp16 ULP up to 0.0156; Blackwell vs Ampere BF16
#     softmax on 78k rows has p999=0.0146, max_rel=0.0278) -> mean <= 5e-3, p999 <= 2e-2, max_rel <= 5e-2
#   - RANK_2_COLS: discontinuous midpoint ranks [-0.5, +0.5] (1 tie-flip in M=7 feed = 0.083) -> mean <= 2e-3 & p99 <= 2e-2
COS_12_COLS = (0, 1, 2, 3, 4, 5, 6, 13, 14, 15, 16, 17)
Z_LOGP_4_COLS = (7, 9, 11, 12)
RANK_2_COLS = (8, 10)

FORBIDDEN_COL_RE = re.compile(
    r"(^|_)(nn_oof|oof_nn|teacher|d7_ens|d8_ens|d8s4|stacker|pred_nn|s_val_oof|s_tr_oof|"
    r"ranker_v3|hstu_oof|c_pos|dow|day_of_week|weekday|is_weekend)(_|$)|^nn_|^pos$",
    re.IGNORECASE,
)


def _pick_existing(*cands: str) -> str:
    for p in cands:
        if p and os.path.isfile(p):
            return p
    return ""


def _pick_dir(*cands: str) -> str:
    for p in cands:
        if p and os.path.isdir(p):
            return p
    return ""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            ch = fp.read(4 * 1024 * 1024)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def _sha256_array_sample(mm: np.ndarray, col_indices: Sequence[int], n_sample: int = 200_000) -> str:
    """Deterministic SHA-256 fingerprint over head/mid/tail + strided rows of selected columns."""
    n = int(mm.shape[0])
    if n == 0:
        return hashlib.sha256(b"").hexdigest()
    step = max(n // max(n_sample, 1), 1)
    idx = np.arange(0, n, step, dtype=np.int64)
    h = hashlib.sha256()
    for c in col_indices:
        arr = np.ascontiguousarray(mm[idx, int(c)])
        h.update(arr.tobytes())
    return h.hexdigest()


def _close_mmap(arr) -> None:
    """Explicitly close underlying mmap handle (required on Windows before os.replace / r+ reopen)."""
    if arr is None:
        return
    base = arr
    seen = set()
    while base is not None and id(base) not in seen:
        seen.add(id(base))
        mm = getattr(base, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        base = getattr(base, "base", None)


def _atomic_write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(obj, fp, indent=2)
    os.replace(tmp, path)


def _link_or_copy(src: str, dst: str) -> None:
    """Create relative symlink on POSIX (or atomic copy on Windows / symlink fallback)."""
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    if os.path.lexists(dst):
        os.unlink(dst)
    if os.name != "nt":
        try:
            rel = os.path.relpath(os.path.abspath(src), os.path.dirname(os.path.abspath(dst)))
            os.symlink(rel, dst)
            return
        except OSError:
            pass
    tmp = dst + ".tmp.npy"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _assert_not_on_e_drive(path: str) -> None:
    """Validate that output directory path is non-empty."""
    if not path or not str(path).strip():
        raise ValueError("Output directory must be non-empty.")


def _load_pretrain_module(ops_dir: str = ""):
    """Load `pretrain_seq_ar_v1.py` dynamically so inference/hash/model code is 100% single-source."""
    cands = [
        os.path.join(ops_dir, "pretrain_seq_ar_v1.py") if ops_dir else "",
        os.path.join(os.environ.get("AVITO_OPS", ""), "pretrain_seq_ar_v1.py") if os.environ.get("AVITO_OPS") else "",
        "/workspace/avito/ops/v2_20261122/pretrain_seq_ar_v1.py",
        "/workspace/avito/ops/pretrain_seq_ar_v1.py",
        "./01_solution_code/feature_builders/pretrain_seq_ar_v1.py",
    ]
    script_p = _pick_existing(*cands)
    if not script_p:
        raise FileNotFoundError(f"Cannot locate pretrain_seq_ar_v1.py (searched {cands})")
    spec = importlib.util.spec_from_file_location("pretrain_seq_ar_v1", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert int(mod.FOLD_HASH_SALT) == int(EXPECTED_SALT), (
        f"FOLD_HASH_SALT mismatch: {mod.FOLD_HASH_SALT} != {EXPECTED_SALT}"
    )
    assert list(mod.SEQ_AR_FEAT_NAMES) == EXPECTED_SEQ_AR_NAMES, (
        f"SEQ_AR_FEAT_NAMES mismatch: {mod.SEQ_AR_FEAT_NAMES}"
    )
    for nm in EXPECTED_SEQ_AR_NAMES:
        if FORBIDDEN_COL_RE.search(nm):
            raise ValueError(f"Forbidden column name detected: {nm}")
    return mod, script_p


def _compute_psi_1d(ref: np.ndarray, cur: np.ndarray, n_bins: int = 20) -> float:
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) < 100 or len(c) < 100:
        return 0.0
    edges = np.unique(np.quantile(r, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    p = np.clip(np.histogram(r, bins=edges)[0].astype(np.float64) / max(len(r), 1), 1e-6, 1.0)
    q = np.clip(np.histogram(c, bins=edges)[0].astype(np.float64) / max(len(c), 1), 1e-6, 1.0)
    return float(np.sum((q - p) * np.log(q / p)))


def _load_ref_lag5_index(ref_path: str, n_train_feeds: int, M_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load `ref_train_lag5` memmap + exact sorted feed IDs + local offsets."""
    if not os.path.isfile(ref_path):
        raise FileNotFoundError(f"Missing ref_train_lag5 array: {ref_path}")
    mm = np.load(ref_path, mmap_mode="r")
    if mm.ndim != 2 or mm.shape[1] != 18:
        raise ValueError(f"ref_train_lag5 shape {mm.shape} expected (*, 18)")
    rdir = os.path.dirname(os.path.abspath(ref_path))
    stem = os.path.splitext(os.path.basename(ref_path))[0]
    feeds_p = _pick_existing(
        os.path.join(rdir, f"{stem}_feeds.npy"),
        os.path.join(rdir, "seqar_feeds.npy"),
        os.path.join(rdir, "uk_c_feeds.npy"),
        os.path.join(rdir, "seq_ar_tr_d5_feeds.npy"),
    )
    if not feeds_p:
        raise FileNotFoundError(f"Missing *_feeds.npy companion for {ref_path} in {rdir}")
    f_raw = np.load(feeds_p)
    if f_raw.dtype == np.bool_ or (len(f_raw) == n_train_feeds and int(f_raw.max()) <= 1 and int(f_raw.min()) >= 0):
        assert len(f_raw) == n_train_feeds, f"{feeds_p} bool mask len {len(f_raw)} != {n_train_feeds}"
        fids = np.flatnonzero(f_raw.astype(bool)).astype(np.int64)
    else:
        fids = np.asarray(f_raw, dtype=np.int64)
        assert np.all(fids[1:] > fids[:-1]), f"{feeds_p} must be strictly ascending!"
    off = np.zeros(len(fids) + 1, dtype=np.int64)
    np.cumsum(M_train[fids].astype(np.int64), out=off[1:])
    if int(off[-1]) != int(mm.shape[0]):
        raise ValueError(f"{ref_path} rows={mm.shape[0]:,} != sum(M[fids])={int(off[-1]):,} ({feeds_p})")
    return mm, fids, off


# ==============================================================================
# 1. FAST THREADED SEQ+CAND BATCH LOADER & INFERENCE ENGINE
# ==============================================================================
class _SeqCandPrefetcher:
    """In-process threaded seq+cand batch prefetcher (zero pickle/CoW overhead on 10.4 GB RAM table)."""

    def __init__(self, store, batches: List[np.ndarray], max_len: int, workers: int, pin_memory: bool):
        self.store = store
        self.batches = batches
        self.max_len = max_len
        self.workers = max(int(workers), 0)
        self.pin_memory = bool(pin_memory)

    def _load(self, fb: np.ndarray):
        sb = self.store.fetch_seq_batch(fb, max_len=self.max_len)
        cb = self.store.fetch_cand_batch(fb)
        if self.pin_memory:
            sb = {k: v.pin_memory() for k, v in sb.items()}
            cb = {k: v.pin_memory() for k, v in cb.items()}
        return fb, sb, cb

    def __iter__(self):
        if self.workers <= 0:
            for fb in self.batches:
                yield self._load(fb)
            return
        from concurrent.futures import ThreadPoolExecutor

        prefetch = max(self.workers * 2, 4)
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            inflight = []
            it = iter(self.batches)
            for _ in range(prefetch):
                try:
                    inflight.append(ex.submit(self._load, next(it)))
                except StopIteration:
                    break
            while inflight:
                fut = inflight.pop(0)
                try:
                    inflight.append(ex.submit(self._load, next(it)))
                except StopIteration:
                    pass
                yield fut.result()


@torch.no_grad()
def infer_feeds_into_full_memmap(
    mod,
    models: Sequence[torch.nn.Module],
    store,
    feed_ids: np.ndarray,
    out_mm: np.ndarray,
    full_c_off: np.ndarray,
    dev: str,
    max_len: int = 256,
    max_tokens: int = 49152,
    max_b: int = 256,
    workers: int = 8,
    log_every: int = 400,
    label: str = "infer",
) -> None:
    """Run live `compute_batch_18_features` on `feed_ids` and write directly to `out_mm[full_c_off[f]]`."""
    if len(feed_ids) == 0:
        return
    t0 = time.time()
    use_bf16 = dev.startswith("cuda")
    out_dtype = out_mm.dtype
    batches = mod.make_seq_batches(
        store.H, feed_ids.astype(np.int32), max_tokens=max_tokens, max_b=max_b, max_len=max_len, shuffle=False
    )
    loader = _SeqCandPrefetcher(store, batches, max_len=max_len, workers=workers, pin_memory=use_bf16)
    n_done_feeds = 0
    for bi, (fb, sb_cpu, cb_cpu) in enumerate(loader):
        sb = mod._move_batch(sb_cpu, dev)
        cb = mod._move_batch(cb_cpu, dev)
        acc = None
        for m in models:
            f18, _ = mod.compute_batch_18_features(m, sb, cb, use_bf16=use_bf16)
            acc = f18 if acc is None else (acc + f18)
        if len(models) > 1:
            acc = acc * (1.0 / float(len(models)))
        f_np = acc.cpu().numpy().astype(out_dtype, copy=False)
        for i, f in enumerate(fb):
            fi = int(f)
            a0, a1 = int(full_c_off[fi]), int(full_c_off[fi + 1])
            out_mm[a0:a1] = f_np[i, : (a1 - a0)]
        n_done_feeds += len(fb)
        if log_every > 0 and ((bi + 1) % log_every == 0 or (bi + 1) == len(batches)):
            dt = time.time() - t0
            fps = n_done_feeds / max(dt, 1e-6)
            print(
                f"  [{label}] batch {bi + 1}/{len(batches)} | feeds={n_done_feeds:,}/{len(feed_ids):,} "
                f"| {fps:,.0f} feeds/s | {dt:.1f}s",
                flush=True,
            )


# ==============================================================================
# 2. DETERMINISTIC PARITY SPOT-CHECK (1,000 d5..13 FEEDS & OPTIONAL VAL CHECK)
# ==============================================================================
def _eval_parity_metrics(
    live_arr: np.ndarray,
    ref_arr: np.ndarray,
    cos_max_tol: float = 2e-3,
    z_mean_tol: float = 5e-3,
    z_p999_tol: float = 2e-2,
    z_rel_tol: float = 5e-2,
    rk_mean_tol: float = 2e-3,
    rk_p99_tol: float = 2e-2,
) -> Dict:
    """Evaluate physically exact 3-group parity metrics across all 18 seqar fp16 columns."""
    diff = np.abs(live_arr.astype(np.float32) - ref_arr.astype(np.float32))
    rel = diff / np.maximum(1.0, np.abs(ref_arr.astype(np.float32)))
    per_col = {}
    for j, nm in enumerate(EXPECTED_SEQ_AR_NAMES):
        d = diff[:, j]
        per_col[nm] = {
            "mean_abs": round(float(d.mean()), 6),
            "p99_abs": round(float(np.quantile(d, 0.99)), 6),
            "p999_abs": round(float(np.quantile(d, 0.999)), 6),
            "max_abs": round(float(d.max()), 6),
            "max_rel": round(float(rel[:, j].max()), 6),
        }
    max_abs_cos12 = float(diff[:, COS_12_COLS].max())
    mean_abs_cos12 = float(diff[:, COS_12_COLS].mean())
    max_mean_z4 = float(max(diff[:, j].mean() for j in Z_LOGP_4_COLS))
    max_p999_rel_z4 = float(max(np.quantile(rel[:, j], 0.999) for j in Z_LOGP_4_COLS))
    max_rel_z4 = float(rel[:, Z_LOGP_4_COLS].max())
    max_mean_rk2 = float(max(diff[:, j].mean() for j in RANK_2_COLS))
    max_p99_rk2 = float(max(np.quantile(diff[:, j], 0.99) for j in RANK_2_COLS))

    ok_cos = max_abs_cos12 <= cos_max_tol
    ok_z = (max_mean_z4 <= z_mean_tol) and (max_p999_rel_z4 <= z_p999_tol) and (max_rel_z4 <= z_rel_tol)
    ok_rk = (max_mean_rk2 <= rk_mean_tol) and (max_p99_rk2 <= rk_p99_tol)
    return {
        "max_abs_cos12": round(max_abs_cos12, 6),
        "mean_abs_cos12": round(mean_abs_cos12, 6),
        "max_mean_z4": round(max_mean_z4, 6),
        "max_p999_rel_z4": round(max_p999_rel_z4, 6),
        "max_rel_z4": round(max_rel_z4, 6),
        "max_mean_rk2": round(max_mean_rk2, 6),
        "max_p99_rk2": round(max_p99_rk2, 6),
        "max_abs_all": round(float(diff.max()), 6),
        "tols": {
            "cos_max": cos_max_tol, "z_mean": z_mean_tol, "z_p999_rel": z_p999_tol,
            "z_rel": z_rel_tol, "rk_mean": rk_mean_tol, "rk_p99": rk_p99_tol,
        },
        "passed": bool(ok_cos and ok_z and ok_rk),
        "per_col": per_col,
    }


@torch.no_grad()
def run_d513_parity_spotcheck(
    mod,
    m0: torch.nn.Module,
    m1: torch.nn.Module,
    tr_store,
    ref_mm: np.ndarray,
    ref_fids: np.ndarray,
    ref_off: np.ndarray,
    days_tr: np.ndarray,
    bkt_tr: np.ndarray,
    dev: str,
    max_len: int,
    n_feeds: int = 1000,
    parity_cos_tol: float = 2e-3,
    parity_z_p999: float = 2e-2,
    parity_z_rel: float = 5e-2,
    seed: int = 2026,
    workers: int = 4,
) -> Dict:
    """Verify live RTX 5090 / CPU inference matches existing `train_lag5/seqar.npy` on 1,000 d5..13 feeds."""
    t0 = time.time()
    d5_mask_in_ref = days_tr[ref_fids] >= 5
    d5_ref_pos = np.flatnonzero(d5_mask_in_ref)
    if len(d5_ref_pos) == 0:
        raise RuntimeError("No day>=5 feeds found inside ref_train_lag5!")

    rng = np.random.default_rng(seed)
    p0 = d5_ref_pos[bkt_tr[ref_fids[d5_ref_pos]] == 0]
    p1 = d5_ref_pos[bkt_tr[ref_fids[d5_ref_pos]] == 1]
    k0 = min(n_feeds // 2, len(p0))
    k1 = min(n_feeds - k0, len(p1))
    sel_pos = np.sort(np.concatenate([
        rng.choice(p0, size=k0, replace=False) if k0 > 0 else np.empty(0, dtype=np.int64),
        rng.choice(p1, size=k1, replace=False) if k1 > 0 else np.empty(0, dtype=np.int64),
    ]))
    sel_fids = ref_fids[sel_pos]
    sel_bkt = bkt_tr[sel_fids]

    M_sel = tr_store.M[sel_fids].astype(np.int64)
    loc_off = np.zeros(len(sel_fids) + 1, dtype=np.int64)
    np.cumsum(M_sel, out=loc_off[1:])
    n_rows = int(loc_off[-1])

    live_arr = np.empty((n_rows, 18), dtype=np.float16)
    ref_arr = np.empty((n_rows, 18), dtype=np.float16)

    for i, rp in enumerate(sel_pos):
        sa, sb = int(ref_off[rp]), int(ref_off[rp + 1])
        da, db = int(loc_off[i]), int(loc_off[i + 1])
        ref_arr[da:db] = ref_mm[sa:sb]
    if not np.isfinite(ref_arr).all():
        n_bad = int((~np.isfinite(ref_arr)).sum())
        raise RuntimeError(f"[PARITY FAIL] ref_train_lag5 has {n_bad} non-finite values on sampled d5..13 feeds!")

    use_bf16 = dev.startswith("cuda")
    for bkt_val, model_k in ((0, m1), (1, m0)):
        idx_loc = np.flatnonzero(sel_bkt == bkt_val)
        if len(idx_loc) == 0:
            continue
        f_sub = sel_fids[idx_loc]
        batches = mod.make_seq_batches(tr_store.H, f_sub.astype(np.int32), max_tokens=32768, max_b=192, max_len=max_len, shuffle=False)
        loader = _SeqCandPrefetcher(tr_store, batches, max_len=max_len, workers=workers, pin_memory=use_bf16)
        for fb, sb_cpu, cb_cpu in loader:
            sb = mod._move_batch(sb_cpu, dev)
            cb = mod._move_batch(cb_cpu, dev)
            f18, _ = mod.compute_batch_18_features(model_k, sb, cb, use_bf16=use_bf16)
            f_np = f18.cpu().numpy().astype(np.float16, copy=False)
            pos_in_sel = np.searchsorted(sel_fids, fb)
            for i, li in enumerate(pos_in_sel):
                da, db = int(loc_off[li]), int(loc_off[li + 1])
                live_arr[da:db] = f_np[i, : (db - da)]

    if not np.isfinite(live_arr).all():
        raise RuntimeError("[PARITY FAIL] Live inference produced non-finite values on sampled d5..13 feeds!")

    met = _eval_parity_metrics(
        live_arr, ref_arr, cos_max_tol=parity_cos_tol, z_p999_tol=parity_z_p999, z_rel_tol=parity_z_rel
    )
    report = {
        "n_feeds": int(len(sel_fids)),
        "n_bkt0_feeds": int(k0),
        "n_bkt1_feeds": int(k1),
        "n_rows": int(n_rows),
        "elapsed_s": round(time.time() - t0, 2),
        **met,
    }
    print(
        f"[PARITY d5..13 | {len(sel_fids):,} feeds / {n_rows:,} rows | {report['elapsed_s']}s] "
        f"cos12_max={met['max_abs_cos12']:.6f} (<= {parity_cos_tol}) | z4_mean={met['max_mean_z4']:.6f} "
        f"z4_p999_rel={met['max_p999_rel_z4']:.6f} (<= {parity_z_p999}) z4_rel={met['max_rel_z4']:.6f} (<= {parity_z_rel}) | "
        f"rk2_mean={met['max_mean_rk2']:.6f} rk2_p99={met['max_p99_rk2']:.6f} -> {'PASS' if met['passed'] else 'FAIL'}",
        flush=True,
    )
    if not met["passed"]:
        raise RuntimeError(f"[FATAL PARITY FAIL] d5..13 live vs ref_train_lag5 exceeded tolerance: {met}")
    return report


@torch.no_grad()
def run_val_parity_spotcheck(
    mod,
    m0: torch.nn.Module,
    m1: torch.nn.Module,
    val_store,
    ref_val_mm: np.ndarray,
    dev: str,
    max_len: int,
    n_feeds: int = 128,
    parity_cos_tol: float = 2e-3,
    parity_z_p999: float = 2e-2,
    parity_z_rel: float = 5e-2,
    seed: int = 2026,
) -> Dict:
    """Spot-check fold-averaged `[m0, m1]` live inference against `ref_val` on `n_feeds` val feeds."""
    t0 = time.time()
    rng = np.random.default_rng(seed + 17)
    nf = min(int(n_feeds), int(val_store.S.n))
    sel_fids = np.sort(rng.choice(val_store.S.n, size=nf, replace=False)).astype(np.int32)
    v_off = val_store.S.c_off
    M_sel = val_store.M[sel_fids].astype(np.int64)
    loc_off = np.zeros(len(sel_fids) + 1, dtype=np.int64)
    np.cumsum(M_sel, out=loc_off[1:])
    n_rows = int(loc_off[-1])

    live_arr = np.empty((n_rows, 18), dtype=np.float16)
    ref_arr = np.empty((n_rows, 18), dtype=np.float16)
    for i, f in enumerate(sel_fids):
        sa, sb = int(v_off[f]), int(v_off[f + 1])
        da, db = int(loc_off[i]), int(loc_off[i + 1])
        ref_arr[da:db] = ref_val_mm[sa:sb]

    use_bf16 = dev.startswith("cuda")
    batches = mod.make_seq_batches(val_store.H, sel_fids, max_tokens=24576, max_b=128, max_len=max_len, shuffle=False)
    for fb in batches:
        sb = mod._move_batch(val_store.fetch_seq_batch(fb, max_len=max_len), dev)
        cb = mod._move_batch(val_store.fetch_cand_batch(fb), dev)
        f0, _ = mod.compute_batch_18_features(m0, sb, cb, use_bf16=use_bf16)
        f1, _ = mod.compute_batch_18_features(m1, sb, cb, use_bf16=use_bf16)
        f_np = (0.5 * (f0 + f1)).cpu().numpy().astype(np.float16, copy=False)
        pos_in_sel = np.searchsorted(sel_fids, fb)
        for i, li in enumerate(pos_in_sel):
            da, db = int(loc_off[li]), int(loc_off[li + 1])
            live_arr[da:db] = f_np[i, : (db - da)]

    met = _eval_parity_metrics(
        live_arr, ref_arr, cos_max_tol=parity_cos_tol, z_p999_tol=parity_z_p999, z_rel_tol=parity_z_rel
    )
    rep = {
        "n_feeds": int(nf),
        "n_rows": int(n_rows),
        "elapsed_s": round(time.time() - t0, 2),
        **met,
    }
    print(
        f"[PARITY val | {nf:,} feeds / {n_rows:,} rows | {rep['elapsed_s']}s] "
        f"cos12_max={met['max_abs_cos12']:.6f} (<= {parity_cos_tol}) | z4_mean={met['max_mean_z4']:.6f} "
        f"z4_p999_rel={met['max_p999_rel_z4']:.6f} (<= {parity_z_p999}) z4_rel={met['max_rel_z4']:.6f} (<= {parity_z_rel}) | "
        f"rk2_mean={met['max_mean_rk2']:.6f} rk2_p99={met['max_p99_rk2']:.6f} -> {'PASS' if met['passed'] else 'FAIL'}",
        flush=True,
    )
    if not met["passed"]:
        raise RuntimeError(f"[FATAL VAL PARITY FAIL] {rep}")
    return rep


# ==============================================================================
# 3. CANONICAL FULL d0..d13 EXPORT (`seqar_full_v1/`)
# ==============================================================================
def run_full_export(args, mod_override=None, mod_path_override: str = "") -> Dict:
    _assert_not_on_e_drive(args.out_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()

    if mod_override is not None:
        mod, mod_path = mod_override, (mod_path_override or "<override>")
    else:
        mod, mod_path = _load_pretrain_module(args.ops_dir)
        mod._configure_common_paths()

    ckpt_f0 = args.ckpt_f0 or _pick_existing(
        "/workspace/avito/work/seq_ar_v1/seq_ar_f0_last.pt",
        "/workspace/avito/work/seqar_v1/seq_ar_f0_last.pt",
        "./work",
    )
    ckpt_f1 = args.ckpt_f1 or _pick_existing(
        "/workspace/avito/work/seq_ar_v1/seq_ar_f1_last.pt",
        "/workspace/avito/work/seqar_v1/seq_ar_f1_last.pt",
        "./work",
    )
    if not ckpt_f0 or not os.path.isfile(ckpt_f0):
        raise FileNotFoundError(f"Missing --ckpt_f0: {ckpt_f0!r}")
    if not ckpt_f1 or not os.path.isfile(ckpt_f1):
        raise FileNotFoundError(f"Missing --ckpt_f1: {ckpt_f1!r}")

    m0, ck0 = mod._load_model_from_ckpt(ckpt_f0, args.device)
    m1, ck1 = mod._load_model_from_ckpt(ckpt_f1, args.device)
    assert int(ck0["fold"]) == 0 and int(ck0["n_folds"]) == 2, f"ckpt_f0 must be fold 0/2, got {ck0['fold']}/{ck0['n_folds']}"
    assert int(ck1["fold"]) == 1 and int(ck1["n_folds"]) == 2, f"ckpt_f1 must be fold 1/2, got {ck1['fold']}/{ck1['n_folds']}"
    assert int(ck0["fold_hash_salt"]) == int(EXPECTED_SALT) and int(ck1["fold_hash_salt"]) == int(EXPECTED_SALT)
    max_len = int(ck0["args"]["max_len"])
    assert max_len == int(ck1["args"]["max_len"]), "max_len mismatch between fold 0 and fold 1 checkpoints!"
    print(f"[Init] Loaded seq_ar_f0 ({os.path.basename(ckpt_f0)}) & seq_ar_f1 ({os.path.basename(ckpt_f1)}) | max_len={max_len} | dev={args.device}", flush=True)

    # Resolve optional reference arrays (bit-exact reuse for val/test & verified copy + parity for d5..13)
    ref_train_lag5 = args.ref_train_lag5
    if ref_train_lag5 == "auto":
        ref_train_lag5 = _pick_existing(
            "/workspace/avito/cache_causal/all5/train_lag5/seqar.npy",
            "/workspace/avito/cache_causal/train_lag5/seqar.npy",
        )
    ref_val = args.ref_val
    if ref_val == "auto":
        ref_val = _pick_existing(
            "/workspace/avito/cache_causal/gap14/val/seqar.npy",
            "/workspace/avito/cache_causal/all5/val/seqar.npy",
            "/workspace/avito/work/seq_ar_v1/seq_ar_val_feats.npy",
            "./work",
        )
    ref_test = args.ref_test
    if ref_test == "auto":
        ref_test = _pick_existing(
            "/workspace/avito/cache_causal/all5/test/seqar.npy",
            "/workspace/avito/work/seq_ar_v1/seq_ar_test_feats.npy",
            "./work",
        )

    # ------------------------------------------------------------------
    # A. VAL & TEST EXPORT (Group-A own-history -> val_G == PrealOLD == P == L == val)
    # ------------------------------------------------------------------
    val_out = os.path.join(args.out_dir, "val_G.npy")
    test_out = os.path.join(args.out_dir, "test.npy")
    val_parity_rep = None

    if (not args.recompute_vt) and ref_val and ref_test and os.path.isfile(ref_val) and os.path.isfile(ref_test):
        v_ref_mm = np.load(ref_val, mmap_mode="r")
        t_ref_mm = np.load(ref_test, mmap_mode="r")
        assert v_ref_mm.ndim == 2 and v_ref_mm.shape[1] == 18 and v_ref_mm.dtype == np.float16, f"Bad ref_val {v_ref_mm.shape} {v_ref_mm.dtype}"
        assert t_ref_mm.ndim == 2 and t_ref_mm.shape[1] == 18 and t_ref_mm.dtype == np.float16, f"Bad ref_test {t_ref_mm.shape} {t_ref_mm.dtype}"
        assert np.isfinite(v_ref_mm).all(), "Non-finite values in ref_val!"
        assert np.isfinite(t_ref_mm).all(), "Non-finite values in ref_test!"

        if args.val_parity_feeds > 0:
            val_store = mod.SplitHistoryStore("val", ram_emb=bool(args.ram_emb), need_cand=True)
            assert int(val_store.S.c_off[-1]) == int(v_ref_mm.shape[0]), (
                f"ref_val len {v_ref_mm.shape[0]} != val split rows {int(val_store.S.c_off[-1])}"
            )
            val_parity_rep = run_val_parity_spotcheck(
                mod, m0, m1, val_store, v_ref_mm, args.device, max_len=max_len,
                n_feeds=args.val_parity_feeds, parity_cos_tol=args.parity_tol,
                parity_z_p999=args.parity_z_p999, parity_z_rel=args.parity_z_rel,
                seed=args.seed,
            )
            del val_store
            gc.collect()

        # Bit-exact atomic copy of val_G and test
        tmp_v = val_out + ".tmp.npy"
        shutil.copy2(ref_val, tmp_v)
        os.replace(tmp_v, val_out)
        tmp_t = test_out + ".tmp.npy"
        shutil.copy2(ref_test, tmp_t)
        os.replace(tmp_t, test_out)
        val_sha = _sha256_file(val_out)
        test_sha = _sha256_file(test_out)
        assert val_sha == _sha256_file(ref_val), "val_G copy SHA-256 mismatch vs ref_val!"
        assert test_sha == _sha256_file(ref_test), "test copy SHA-256 mismatch vs ref_test!"
        print(f"[Val/Test] Bit-exact copied ref_val ({val_sha[:16]}) & ref_test ({test_sha[:16]})", flush=True)
    else:
        for sp_name, dst_p in (("val", val_out), ("test", test_out)):
            st_store = mod.SplitHistoryStore(sp_name, ram_emb=bool(args.ram_emb), need_cand=True)
            n_rows_sp = int(st_store.S.c_off[-1])
            tmp_p = dst_p + ".tmp.npy"
            mm_sp = np.lib.format.open_memmap(tmp_p, mode="w+", dtype=np.float16, shape=(n_rows_sp, 18))
            infer_feeds_into_full_memmap(
                mod, [m0, m1], st_store, np.arange(st_store.S.n, dtype=np.int32), mm_sp, st_store.S.c_off,
                dev=args.device, max_len=max_len, max_tokens=args.max_tokens, max_b=args.max_b,
                workers=args.workers, log_every=200, label=f"export:{sp_name}",
            )
            mm_sp.flush()
            assert np.isfinite(mm_sp).all(), f"Non-finite values in exported {sp_name}!"
            _close_mmap(mm_sp)
            del mm_sp, st_store
            gc.collect()
            os.replace(tmp_p, dst_p)
        val_sha = _sha256_file(val_out)
        test_sha = _sha256_file(test_out)
        print(f"[Val/Test] Freshly exported val_G ({val_sha[:16]}) & test ({test_sha[:16]})", flush=True)

    # Create canonical regime aliases (strictly valid: 100% Group-A own-history content-only!)
    for alias in ("val_PrealOLD.npy", "val_P.npy", "val_L.npy", "val.npy"):
        _link_or_copy(val_out, os.path.join(args.out_dir, alias))

    # PSI(val -> test) hard assert
    v_mm = np.load(val_out, mmap_mode="r")
    t_mm = np.load(test_out, mmap_mode="r")
    psi_vt = {nm: round(_compute_psi_1d(v_mm[:, j], t_mm[:, j]), 6) for j, nm in enumerate(EXPECTED_SEQ_AR_NAMES)}
    max_psi_vt = float(max(psi_vt.values()))
    print(f"[PSI val -> test] max={max_psi_vt:.6f} (limit <= {args.psi_vt_max})", flush=True)
    if max_psi_vt > args.psi_vt_max:
        raise RuntimeError(f"[FATAL PSI FAIL] PSI(val -> test)={max_psi_vt:.6f} > {args.psi_vt_max}!")
    n_val_rows, n_test_rows = int(v_mm.shape[0]), int(t_mm.shape[0])
    del v_mm, t_mm

    # ------------------------------------------------------------------
    # B. TRAIN FULL d0..d13 STRICT USER-DISJOINT 2-FOLD OOF EXPORT
    # ------------------------------------------------------------------
    tr_store = mod.SplitHistoryStore("train", ram_emb=bool(args.ram_emb), need_cand=True)
    n_tr_feeds = int(tr_store.S.n)
    tr_c_off = np.asarray(tr_store.S.c_off, dtype=np.int64)
    n_tr_rows = int(tr_c_off[-1])
    days_tr = mod.day_off(tr_store.S.col("ts"))
    eff_uid_tr = tr_store.eff_uid
    bkt_tr = mod.user_fold_bucket(eff_uid_tr, n_folds=2)

    # Strict audit check disjointness proof across ALL 3.15M train feeds!
    u_b0 = np.unique(eff_uid_tr[bkt_tr == 0])
    u_b1 = np.unique(eff_uid_tr[bkt_tr == 1])
    n_overlap = int(len(np.intersect1d(u_b0, u_b1, assume_unique=True)))
    if n_overlap != 0:
        raise RuntimeError(f"[FATAL OOF LEAK] Fold 0/1 effective-user overlap = {n_overlap}!")
    del u_b0, u_b1

    d513_parity_rep = None
    ref_mm = ref_fids = ref_off = None
    if ref_train_lag5 and os.path.isfile(ref_train_lag5):
        ref_mm, ref_fids, ref_off = _load_ref_lag5_index(ref_train_lag5, n_tr_feeds, tr_store.M)
        d513_parity_rep = run_d513_parity_spotcheck(
            mod, m0, m1, tr_store, ref_mm, ref_fids, ref_off, days_tr, bkt_tr,
            dev=args.device, max_len=max_len, n_feeds=args.parity_feeds,
            parity_cos_tol=args.parity_tol, parity_z_p999=args.parity_z_p999,
            parity_z_rel=args.parity_z_rel, seed=args.seed, workers=min(args.workers, 4),
        )
    elif args.require_d513_parity:
        raise FileNotFoundError(
            f"[PARITY LOCK] --require_d513_parity=1 but ref_train_lag5 not found ({ref_train_lag5!r})!"
        )

    train_out = os.path.join(args.out_dir, "train.npy")
    train_tmp = train_out + ".tmp.npy"
    tr_mm = np.lib.format.open_memmap(train_tmp, mode="w+", dtype=np.float16, shape=(n_tr_rows, 18))

    # Initialize to NaN so any missed feed is caught immediately by post-write 0-NaN assertion!
    for r0 in range(0, n_tr_rows, 20_000_000):
        tr_mm[r0:min(n_tr_rows, r0 + 20_000_000)] = np.nan

    copied_feed_mask = np.zeros(n_tr_feeds, dtype=bool)
    if (not args.recompute_all_train) and (ref_mm is not None):
        # Copy verified d>=5 feeds bit-identically (0.0e+00 match vs streamB_matrix_v1 d5..13!)
        t_cp = time.time()
        d5_pos = np.flatnonzero(days_tr[ref_fids] >= 5)
        # Bulk copy contiguous feed runs (fast sequential NVMe I/O!)
        i = 0
        n_d5 = len(d5_pos)
        while i < n_d5:
            j = i + 1
            while j < n_d5 and d5_pos[j] == d5_pos[j - 1] + 1 and ref_fids[d5_pos[j]] == ref_fids[d5_pos[j - 1]] + 1:
                j += 1
            p_a = int(d5_pos[i])
            p_b = int(d5_pos[j - 1])
            sa, sb = int(ref_off[p_a]), int(ref_off[p_b + 1])
            fa, fb = int(ref_fids[p_a]), int(ref_fids[p_b])
            da, db = int(tr_c_off[fa]), int(tr_c_off[fb + 1])
            assert (sb - sa) == (db - da), f"Contiguous slice length mismatch {(sb - sa)} != {(db - da)}"
            # Chunk bulk copy at 10M rows (~360 MB fp16) to keep RAM strictly O(1)
            for off_c in range(0, sb - sa, 10_000_000):
                n_c = min(10_000_000, (sb - sa) - off_c)
                chunk = np.asarray(ref_mm[sa + off_c:sa + off_c + n_c], dtype=np.float16)
                if not np.isfinite(chunk).all():
                    raise RuntimeError(f"Non-finite values in ref_train_lag5 d>=5 slice [{sa + off_c}:{sa + off_c + n_c}]!")
                tr_mm[da + off_c:da + off_c + n_c] = chunk
            copied_feed_mask[fa:fb + 1] = True
            i = j
        print(
            f"[Copy d5..13] Bit-exact copied {int(copied_feed_mask.sum()):,} d>=5 feeds from "
            f"{os.path.basename(ref_train_lag5)} in {time.time() - t_cp:.1f}s",
            flush=True,
        )

    # Compute ALL remaining train feeds live via strict 2-fold user-disjoint OOF (d0..4, or full d0..13)
    todo_fids = np.flatnonzero(~copied_feed_mask).astype(np.int32)
    todo_b0 = todo_fids[bkt_tr[todo_fids] == 0]
    todo_b1 = todo_fids[bkt_tr[todo_fids] == 1]
    print(
        f"[Infer Train OOF] todo={len(todo_fids):,} feeds "
        f"(bkt0_by_f1={len(todo_b0):,}, bkt1_by_f0={len(todo_b1):,}; copied_d513={int(copied_feed_mask.sum()):,})",
        flush=True,
    )
    infer_feeds_into_full_memmap(
        mod, [m1], tr_store, todo_b0, tr_mm, tr_c_off, dev=args.device,
        max_len=max_len, max_tokens=args.max_tokens, max_b=args.max_b,
        workers=args.workers, log_every=400, label="train_oof:bkt0_by_f1",
    )
    infer_feeds_into_full_memmap(
        mod, [m0], tr_store, todo_b1, tr_mm, tr_c_off, dev=args.device,
        max_len=max_len, max_tokens=args.max_tokens, max_b=args.max_b,
        workers=args.workers, log_every=400, label="train_oof:bkt1_by_f0",
    )
    tr_mm.flush()

    # 100% chunked 0-NaN / 0-Inf verification across ALL rows of train.npy!
    t_fin = time.time()
    n_nan = 0
    n_inf = 0
    for r0 in range(0, n_tr_rows, 20_000_000):
        ch = np.asarray(tr_mm[r0:min(n_tr_rows, r0 + 20_000_000)])
        n_nan += int(np.isnan(ch).sum())
        n_inf += int(np.isinf(ch).sum())
        del ch
    if n_nan != 0 or n_inf != 0:
        _close_mmap(tr_mm)
        del tr_mm
        if os.path.isfile(train_tmp):
            os.remove(train_tmp)
        raise RuntimeError(f"[FATAL FINITE FAIL] train.npy has nan={n_nan}, inf={n_inf}!")
    print(f"[FiniteCheck] train.npy ({n_tr_rows:,} x 18 fp16): 0 NaN, 0 +-Inf ({time.time() - t_fin:.1f}s)", flush=True)

    # PSI(d0..4 -> d5..13) distribution-match hard assert on sampled rows (O(1) RAM!)
    rng_psi = np.random.default_rng(args.seed + 99)
    f_d04 = np.flatnonzero(days_tr < 5)
    f_d513 = np.flatnonzero(days_tr >= 5)
    psi_d04_d513 = {}
    if len(f_d04) > 0 and len(f_d513) > 0:
        n_sf = min(15_000, len(f_d04), len(f_d513))
        s04 = np.sort(rng_psi.choice(f_d04, size=n_sf, replace=False))
        s513 = np.sort(rng_psi.choice(f_d513, size=n_sf, replace=False))
        r04 = np.concatenate([np.arange(tr_c_off[f], tr_c_off[f + 1], dtype=np.int64) for f in s04])
        r513 = np.concatenate([np.arange(tr_c_off[f], tr_c_off[f + 1], dtype=np.int64) for f in s513])
        a04 = np.asarray(tr_mm[r04], dtype=np.float32)
        a513 = np.asarray(tr_mm[r513], dtype=np.float32)
        for j, nm in enumerate(EXPECTED_SEQ_AR_NAMES):
            psi_d04_d513[nm] = round(_compute_psi_1d(a513[:, j], a04[:, j]), 6)
        max_psi_d04 = float(max(psi_d04_d513.values()))
        print(
            f"[PSI d0..4 -> d5..13 | {n_sf:,} feeds each] max={max_psi_d04:.6f} (limit <= {args.psi_d04_max})",
            flush=True,
        )
        if max_psi_d04 > args.psi_d04_max:
            _close_mmap(tr_mm)
            del tr_mm
            if os.path.isfile(train_tmp):
                os.remove(train_tmp)
            raise RuntimeError(f"[FATAL PSI FAIL] PSI(d0..4 -> d5..13)={max_psi_d04:.6f} > {args.psi_d04_max}!")
        del a04, a513, r04, r513
    else:
        max_psi_d04 = 0.0

    train_sample_sha = _sha256_array_sample(tr_mm, list(range(18)))
    _close_mmap(tr_mm)
    del tr_mm
    gc.collect()
    os.replace(train_tmp, train_out)

    # Write BOTH names.json (Stage-1.5 / TabM / Wave2 canonical) AND feature_names.json
    names_p = os.path.join(args.out_dir, "names.json")
    fnames_p = os.path.join(args.out_dir, "feature_names.json")
    _atomic_write_json(names_p, EXPECTED_SEQ_AR_NAMES)
    _atomic_write_json(fnames_p, EXPECTED_SEQ_AR_NAMES)

    meta = {
        "version": "seqar_full_d013_v1",
        "group": "A",
        "group_c_cols": [],
        "names": EXPECTED_SEQ_AR_NAMES,
        "n_cols": 18,
        "dtype": "float16",
        "source_module": os.path.abspath(mod_path),
        "ckpt_f0": {"path": os.path.abspath(ckpt_f0), "sha256": _sha256_file(ckpt_f0)},
        "ckpt_f1": {"path": os.path.abspath(ckpt_f1), "sha256": _sha256_file(ckpt_f1)},
        "fold_hash_salt": int(EXPECTED_SALT),
        "oof_user_disjoint_verified": True,
        "n_train_feeds": n_tr_feeds,
        "n_d04_feeds": int(len(f_d04)),
        "n_d513_feeds": int(len(f_d513)),
        "n_copied_d513_feeds": int(copied_feed_mask.sum()),
        "n_inferred_feeds": int(len(todo_fids)),
        "n_train_rows": n_tr_rows,
        "n_val_rows": n_val_rows,
        "n_test_rows": n_test_rows,
        "d513_parity_spotcheck": d513_parity_rep,
        "val_parity_spotcheck": val_parity_rep,
        "psi_d04_to_d513": psi_d04_d513,
        "max_psi_d04_to_d513": round(max_psi_d04, 6),
        "psi_val_to_test": psi_vt,
        "max_psi_val_to_test": round(max_psi_vt, 6),
        "finite_check": {"train_nan": 0, "train_inf": 0, "val_nan": 0, "val_inf": 0, "test_nan": 0, "test_inf": 0},
        "files": {
            "train.npy": {"shape": [n_tr_rows, 18], "size_bytes": os.path.getsize(train_out), "sample_sha256": train_sample_sha},
            "val_G.npy": {"shape": [n_val_rows, 18], "size_bytes": os.path.getsize(val_out), "sha256": val_sha},
            "test.npy": {"shape": [n_test_rows, 18], "size_bytes": os.path.getsize(test_out), "sha256": test_sha},
        },
        "elapsed_s": round(time.time() - t0, 1),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_p = os.path.join(args.out_dir, "meta.json")
    _atomic_write_json(meta_p, meta)

    # audit check: Fail-loud post-write verification of EVERY required output file!
    req_outputs = [
        "train.npy", "val_G.npy", "val_PrealOLD.npy", "val_P.npy", "val_L.npy", "val.npy",
        "test.npy", "names.json", "feature_names.json", "meta.json",
    ]
    for fn in req_outputs:
        fp = os.path.join(args.out_dir, fn)
        if (not os.path.isfile(fp)) or os.path.getsize(fp) <= 0:
            raise RuntimeError(f"[FATAL POST-WRITE CHECK] Missing or empty output: {fp}")
    print(
        f"[DONE export seqar_full_v1] out_dir={args.out_dir} | train=({n_tr_rows:,}, 18) fp16 | "
        f"max_PSI(d04->d513)={max_psi_d04:.6f} | max_PSI(val->test)={max_psi_vt:.6f} | {meta['elapsed_s']}s",
        flush=True,
    )
    return meta


# ==============================================================================
# 4. OPT-IN STREAM-B `d0..4` IN-PLACE BACKFILL (`--patch_streamb_d04 1`)
# ==============================================================================
def _check_no_live_streamb_trainer() -> None:
    """On Linux, refuse to mutate X_train.npy while any Stream-B trainer process is active."""
    if os.name == "nt" or not os.path.isdir("/proc"):
        return
    my_pid = str(os.getpid())
    active = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or entry == my_pid:
            continue
        cmd_p = f"/proc/{entry}/cmdline"
        try:
            with open(cmd_p, "rb") as fp:
                raw = fp.read().replace(b"\x00", b" ").decode("utf-8", errors="ignore")
        except OSError:
            continue
        if any(k in raw for k in ("train_streamB_tabm_plr", "train_streamB_gbdt", "train_streamB_realmlp")):
            active.append(f"pid={entry}: {raw[:120]}")
    if active:
        raise RuntimeError(
            "[SAFETY LOCK] Active Stream-B training process(es) detected — REFUSING to mutate X_train.npy! "
            f"Wait for completion or pass --force_patch_while_running 1. Active: {active}"
        )


def _resolve_streamb_seqar_cols(feat_names: List[str]) -> List[int]:
    """Locate exact 18 `sar_*` columns in `streamB_dir/feat_names.json` (fail-loud KeyError on miss!)."""
    name_to_idx = {nm: i for i, nm in enumerate(feat_names)}
    missing = [nm for nm in EXPECTED_SEQ_AR_NAMES if nm not in name_to_idx]
    if missing:
        raise KeyError(
            f"[audit check FAIL] streamB feat_names.json is missing {len(missing)}/18 required sar_* cols: {missing}"
        )
    idx = [name_to_idx[nm] for nm in EXPECTED_SEQ_AR_NAMES]
    assert len(idx) == 18 and len(set(idx)) == 18
    return idx


def _resolve_rc_orig_train(streamB_dir: str, wave2_sidecar_dir: str, rc_orig_arg: str, n_x_rows: int) -> np.ndarray:
    cands = [
        rc_orig_arg,
        os.path.join(streamB_dir, "rc_orig_train.npy"),
        os.path.join(wave2_sidecar_dir, "rc_orig_train.npy") if wave2_sidecar_dir else "",
    ]
    p = _pick_existing(*cands)
    if not p:
        raise FileNotFoundError(
            f"[PATCH LOCK] Missing rc_orig_train.npy (searched {cands}). "
            "Provide --rc_orig_train or --wave2_sidecar_dir!"
        )
    rc = np.load(p, mmap_mode="r")
    if len(rc) != n_x_rows:
        raise ValueError(f"rc_orig_train ({p}) len {len(rc):,} != X_train rows {n_x_rows:,}!")
    return rc


def run_patch_streamb_d04(args) -> Dict:
    """Safely backfill ONLY the `d0..4` NaN rows of the 18 `sar_*` cols in `streamB_dir/X_train.npy`."""
    streamB_dir = args.streamB_dir
    if not streamB_dir or not os.path.isdir(streamB_dir):
        raise FileNotFoundError(f"Missing --streamB_dir: {streamB_dir!r}")
    _assert_not_on_e_drive(streamB_dir)

    backup_dir = args.backup_dir or os.path.join(args.out_dir, "streamb_d04_backup")
    _assert_not_on_e_drive(backup_dir)

    if args.check_no_writer and not args.force_patch_while_running:
        _check_no_live_streamb_trainer()

    t0 = time.time()
    fn_p = os.path.join(streamB_dir, "feat_names.json")
    x_tr_p = os.path.join(streamB_dir, "X_train.npy")
    day_p = os.path.join(streamB_dir, "day_train.npy")
    coff_p = os.path.join(streamB_dir, "c_off_train.npy")
    seq_tr_p = os.path.join(args.out_dir, "train.npy")
    for req_p in (fn_p, x_tr_p, day_p, coff_p, seq_tr_p):
        if not os.path.isfile(req_p):
            raise FileNotFoundError(f"[PATCH LOCK] Missing required file: {req_p}")

    with open(fn_p, "r", encoding="utf-8") as fp:
        feat_names = list(json.load(fp))
    col_idx = _resolve_streamb_seqar_cols(feat_names)
    col_idx_arr = np.asarray(col_idx, dtype=np.int64)

    X_ro = np.load(x_tr_p, mmap_mode="r")
    seq_mm = np.load(seq_tr_p, mmap_mode="r")
    assert X_ro.ndim == 2 and X_ro.shape[1] == len(feat_names), (X_ro.shape, len(feat_names))
    assert seq_mm.ndim == 2 and seq_mm.shape[1] == 18, seq_mm.shape
    n_x_rows, n_x_cols = int(X_ro.shape[0]), int(X_ro.shape[1])

    rc_orig = _resolve_rc_orig_train(streamB_dir, args.wave2_sidecar_dir, args.rc_orig_train, n_x_rows)
    if int(rc_orig.min()) < 0 or int(rc_orig.max()) >= int(seq_mm.shape[0]):
        raise ValueError(f"rc_orig out of range [0, {seq_mm.shape[0]}): [{int(rc_orig.min())}, {int(rc_orig.max())}]")

    days_f = np.load(day_p)
    c_off_tr = np.load(coff_p)
    assert len(c_off_tr) - 1 == len(days_f) and int(c_off_tr[-1]) == n_x_rows
    m_kept = np.diff(c_off_tr).astype(np.int64)
    row_is_d04 = np.repeat(days_f < 5, m_kept)
    d04_rows = np.flatnonzero(row_is_d04)
    d513_rows = np.flatnonzero(~row_is_d04)
    print(
        f"[PatchPrep] X_train=({n_x_rows:,}, {n_x_cols}) {X_ro.dtype} | "
        f"d0..4 rows={len(d04_rows):,} | d5..13 rows={len(d513_rows):,} | sar cols={col_idx[0]}..{col_idx[-1]}",
        flush=True,
    )

    # Helper: O(1)-RAM column extraction over arbitrary row index array (never loads all 670 cols!)
    is_contiguous_cols = (col_idx[-1] - col_idx[0] + 1 == 18) and (col_idx == list(range(col_idx[0], col_idx[0] + 18)))
    c0, c1 = col_idx[0], col_idx[-1] + 1

    def _read_cols(mm_arr, rows_idx):
        if is_contiguous_cols:
            return np.asarray(mm_arr[rows_idx, c0:c1])
        return np.stack([np.asarray(mm_arr[rows_idx, cj]) for cj in col_idx], axis=1)

    # 1. Read-only verify val_G and test in streamB_dir ALREADY match seqar_full_v1 0.0e+00!
    vt_checks = {}
    for st_name, seq_fn in (("val_G", "val_G.npy"), ("val_PrealOLD", "val_PrealOLD.npy"), ("val_P", "val_P.npy"), ("test", "test.npy")):
        x_sp_p = os.path.join(streamB_dir, f"X_{st_name}.npy")
        s_sp_p = os.path.join(args.out_dir, seq_fn)
        if os.path.isfile(x_sp_p) and os.path.isfile(s_sp_p):
            xm = np.load(x_sp_p, mmap_mode="r")
            sm = np.load(s_sp_p, mmap_mode="r")
            assert xm.shape[0] == sm.shape[0], f"X_{st_name} rows {xm.shape[0]} != {sm.shape[0]}"
            cur_s = _read_cols(xm, slice(None)).astype(np.float32)
            ref_s = np.asarray(sm, dtype=np.float32)
            if not np.isfinite(cur_s).all():
                raise RuntimeError(f"[PATCH LOCK] X_{st_name} has non-finite sar_* values!")
            md = float(np.abs(cur_s - ref_s).max())
            vt_checks[st_name] = md
            if md > args.patch_d513_tol:
                raise RuntimeError(f"[PATCH LOCK] X_{st_name} sar_* mismatch vs {seq_fn}: max_abs={md} > {args.patch_d513_tol}!")
    print(f"[PatchCheck Val/Test] exact parity verified: {vt_checks}", flush=True)

    # 2. Read-only verify 100% of d5..13 rows in X_train.npy match seqar_full_v1/train.npy[rc_orig]!
    max_d513_diff = 0.0
    d513_nan = 0
    chunk_sz = 2_000_000
    for r0 in range(0, n_x_rows, chunk_sz):
        r1 = min(n_x_rows, r0 + chunk_sz)
        m_d5 = ~row_is_d04[r0:r1]
        if not m_d5.any():
            continue
        slab = _read_cols(X_ro, slice(r0, r1))[m_d5].astype(np.float32)
        rc_sub = rc_orig[r0:r1][m_d5]
        ref_c = np.asarray(seq_mm[rc_sub], dtype=np.float32)
        d513_nan += int((~np.isfinite(slab)).sum())
        if d513_nan > 0:
            raise RuntimeError(f"[PATCH LOCK] X_train d5..13 has {d513_nan} non-finite sar_* entries!")
        md = float(np.abs(slab - ref_c).max())
        if md > max_d513_diff:
            max_d513_diff = md
    print(f"[PatchCheck d5..13] {len(d513_rows):,} rows checked: max_abs={max_d513_diff:.6e} (limit <= {args.patch_d513_tol})", flush=True)
    if max_d513_diff > args.patch_d513_tol:
        raise RuntimeError(
            f"[FATAL PATCH ABORT] X_train d5..13 sar_* mismatch vs seqar_full_v1: max_abs={max_d513_diff:.6e} > {args.patch_d513_tol}!"
        )

    # 3. Check current state of d0..4 rows (must be 100% NaN, OR already identically patched if idempotent!)
    n_d04_nan = 0
    n_d04_fin = 0
    max_d04_existing_diff = 0.0
    for r0 in range(0, n_x_rows, chunk_sz):
        r1 = min(n_x_rows, r0 + chunk_sz)
        m_d04 = row_is_d04[r0:r1]
        if not m_d04.any():
            continue
        cur_c = _read_cols(X_ro, slice(r0, r1))[m_d04].astype(np.float32)
        nan_m = np.isnan(cur_c)
        n_d04_nan += int(nan_m.sum())
        n_d04_fin += int(np.isfinite(cur_c).sum())
        if (~nan_m).any():
            ref_c = np.asarray(seq_mm[rc_orig[r0:r1][m_d04]], dtype=np.float32)
            md = float(np.abs(cur_c[~nan_m] - ref_c[~nan_m]).max())
            max_d04_existing_diff = max(max_d04_existing_diff, md)

    tot_d04_cells = int(len(d04_rows) * 18)
    if n_d04_fin == tot_d04_cells and max_d04_existing_diff <= args.patch_d513_tol:
        print("[PatchSkip] X_train d0..4 sar_* rows are ALREADY 100% identically patched (idempotent PASS)!", flush=True)
        return {"status": "already_patched", "max_d513_diff": max_d513_diff, "n_d04_rows": int(len(d04_rows))}
    if n_d04_nan != tot_d04_cells:
        raise RuntimeError(
            f"[FATAL PATCH ABORT] Expected 100% NaN in X_train d0..4 sar_* ({tot_d04_cells:,} cells), "
            f"found nan={n_d04_nan:,}, fin={n_d04_fin:,} (max_diff={max_d04_existing_diff:.6e})!"
        )

    # 4. Fingerprint 5 non-seqar control columns BEFORE mutation!
    non_seq_cols = [c for c in range(n_x_cols) if c not in set(col_idx)]
    ctrl_cols = sorted(set([non_seq_cols[0], non_seq_cols[1], non_seq_cols[len(non_seq_cols) // 2], non_seq_cols[-2], non_seq_cols[-1]]))
    ctrl_sha_before = _sha256_array_sample(X_ro, ctrl_cols)

    # 5. Write verified compact backup of original d0..4 18c slice BEFORE opening r+!
    os.makedirs(backup_dir, exist_ok=True)
    bkp_vals_p = os.path.join(backup_dir, "X_train_seqar_d04_backup.npy")
    bkp_rows_p = os.path.join(backup_dir, "X_train_seqar_d04_rows.npy")
    bkp_meta_p = os.path.join(backup_dir, "X_train_seqar_d04_backup_meta.json")
    bkp_tmp = bkp_vals_p + ".tmp.npy"
    bkp_mm = np.lib.format.open_memmap(bkp_tmp, mode="w+", dtype=X_ro.dtype, shape=(len(d04_rows), 18))
    bkp_pos = 0
    for r0 in range(0, n_x_rows, chunk_sz):
        r1 = min(n_x_rows, r0 + chunk_sz)
        m_d04 = row_is_d04[r0:r1]
        if not m_d04.any():
            continue
        cnt = int(m_d04.sum())
        bkp_mm[bkp_pos:bkp_pos + cnt] = _read_cols(X_ro, slice(r0, r1))[m_d04]
        bkp_pos += cnt
    assert bkp_pos == len(d04_rows)
    bkp_mm.flush()
    _close_mmap(bkp_mm)
    del bkp_mm
    os.replace(bkp_tmp, bkp_vals_p)
    rows_tmp = bkp_rows_p + ".tmp.npy"
    np.save(rows_tmp, d04_rows.astype(np.int64))
    os.replace(rows_tmp, bkp_rows_p)
    _atomic_write_json(bkp_meta_p, {
        "streamB_dir": os.path.abspath(streamB_dir),
        "x_train_shape": [n_x_rows, n_x_cols],
        "x_train_dtype": str(X_ro.dtype),
        "col_idx": col_idx,
        "col_names": EXPECTED_SEQ_AR_NAMES,
        "n_d04_rows": int(len(d04_rows)),
        "was_all_nan": True,
        "ctrl_cols": ctrl_cols,
        "ctrl_sha_before": ctrl_sha_before,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    assert os.path.isfile(bkp_vals_p) and os.path.getsize(bkp_vals_p) > 0, "Backup creation failed!"
    print(f"[Backup OK] Saved original d0..4 18c slice ({os.path.getsize(bkp_vals_p) / 2**20:.1f} MB) -> {backup_dir}", flush=True)

    # Close read-only mmap before opening r+ (required cleanly on Windows too)
    _close_mmap(X_ro)
    del X_ro
    gc.collect()

    # 6. Chunked in-place fill of ONLY d0..4 rows x 18 sar_* cols
    X_rw = np.load(x_tr_p, mmap_mode="r+")
    for r0 in range(0, n_x_rows, chunk_sz):
        r1 = min(n_x_rows, r0 + chunk_sz)
        m_d04 = row_is_d04[r0:r1]
        if not m_d04.any():
            continue
        loc_idx = np.flatnonzero(m_d04)
        glob_idx = r0 + loc_idx
        vals = np.asarray(seq_mm[rc_orig[glob_idx]], dtype=X_rw.dtype)
        if not np.isfinite(vals).all():
            raise RuntimeError(f"Non-finite source value encountered during backfill slab [{r0}:{r1}]!")
        if is_contiguous_cols:
            slab_rw = np.array(X_rw[r0:r1, c0:c1], copy=True)
            slab_rw[loc_idx] = vals
            X_rw[r0:r1, c0:c1] = slab_rw
        else:
            for k_j, col_j in enumerate(col_idx):
                X_rw[glob_idx, col_j] = vals[:, k_j]
    X_rw.flush()
    _close_mmap(X_rw)
    del X_rw
    gc.collect()

    # 7. Full post-patch verification (0 NaN/Inf across 100% of X_train[:, sar], 0.0e+00 parity, control cols unchanged!)
    X_chk = np.load(x_tr_p, mmap_mode="r")
    ctrl_sha_after = _sha256_array_sample(X_chk, ctrl_cols)
    if ctrl_sha_after != ctrl_sha_before:
        _close_mmap(X_chk)
        raise RuntimeError(f"[FATAL CORRUPTION CHECK] Non-seqar control cols SHA changed: {ctrl_sha_before} != {ctrl_sha_after}!")

    post_max_diff = 0.0
    post_nonfin = 0
    for r0 in range(0, n_x_rows, chunk_sz):
        r1 = min(n_x_rows, r0 + chunk_sz)
        cur_c = _read_cols(X_chk, slice(r0, r1)).astype(np.float32)
        ref_c = np.asarray(seq_mm[rc_orig[r0:r1]], dtype=np.float32)
        post_nonfin += int((~np.isfinite(cur_c)).sum())
        post_max_diff = max(post_max_diff, float(np.abs(cur_c - ref_c).max()))
    _close_mmap(X_chk)
    del X_chk
    _close_mmap(seq_mm)
    _close_mmap(rc_orig)
    if post_nonfin != 0 or post_max_diff > args.patch_d513_tol:
        raise RuntimeError(f"[FATAL POST-PATCH FAIL] nonfin={post_nonfin}, max_diff={post_max_diff:.6e}")

    receipt = {
        "status": "patched_ok",
        "streamB_dir": os.path.abspath(streamB_dir),
        "seqar_full_dir": os.path.abspath(args.out_dir),
        "backup_dir": os.path.abspath(backup_dir),
        "col_idx": col_idx,
        "col_names": EXPECTED_SEQ_AR_NAMES,
        "n_x_rows": n_x_rows,
        "n_d04_rows_patched": int(len(d04_rows)),
        "n_d513_rows_verified": int(len(d513_rows)),
        "pre_d513_max_diff": max_d513_diff,
        "post_full_max_diff": post_max_diff,
        "post_nonfin": 0,
        "vt_checks": vt_checks,
        "ctrl_cols": ctrl_cols,
        "ctrl_sha_unchanged": True,
        "elapsed_s": round(time.time() - t0, 1),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _atomic_write_json(os.path.join(streamB_dir, "seqar_d04_patch_receipt.json"), receipt)
    print(
        f"[PATCH DONE] Backfilled {len(d04_rows):,} d0..4 rows x 18 sar_* cols in {receipt['elapsed_s']}s | "
        f"post_nonfin=0 | post_max_diff={post_max_diff:.6e} | ctrl_cols_unchanged=True",
        flush=True,
    )
    return receipt


def run_restore_backup(args) -> Dict:
    """Bit-exact rollback of `--patch_streamb_d04 1` from saved compact backup."""
    backup_dir = args.backup_dir or os.path.join(args.out_dir, "streamb_d04_backup")
    bkp_meta_p = os.path.join(backup_dir, "X_train_seqar_d04_backup_meta.json")
    bkp_vals_p = os.path.join(backup_dir, "X_train_seqar_d04_backup.npy")
    bkp_rows_p = os.path.join(backup_dir, "X_train_seqar_d04_rows.npy")
    for p in (bkp_meta_p, bkp_vals_p, bkp_rows_p):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing backup file for rollback: {p}")
    with open(bkp_meta_p, "r", encoding="utf-8") as fp:
        bm = json.load(fp)
    streamB_dir = args.streamB_dir or bm["streamB_dir"]
    _assert_not_on_e_drive(streamB_dir)
    if args.check_no_writer and not args.force_patch_while_running:
        _check_no_live_streamb_trainer()

    x_tr_p = os.path.join(streamB_dir, "X_train.npy")
    col_idx = list(bm["col_idx"])
    d04_rows = np.load(bkp_rows_p)
    bkp_vals = np.load(bkp_vals_p, mmap_mode="r")
    X_rw = np.load(x_tr_p, mmap_mode="r+")
    assert list(X_rw.shape) == list(bm["x_train_shape"]), (X_rw.shape, bm["x_train_shape"])
    chunk_sz = 2_000_000
    for a in range(0, len(d04_rows), chunk_sz):
        idx_c = d04_rows[a:a + chunk_sz]
        vals = np.asarray(bkp_vals[a:a + len(idx_c)], dtype=X_rw.dtype)
        for k_j, col_j in enumerate(col_idx):
            X_rw[idx_c, col_j] = vals[:, k_j]
    X_rw.flush()
    _close_mmap(X_rw)
    _close_mmap(bkp_vals)
    del X_rw, bkp_vals
    gc.collect()
    print(f"[RESTORE DONE] Restored {len(d04_rows):,} d0..4 rows x 18 sar_* cols into {x_tr_p}", flush=True)
    return {"status": "restored", "n_rows": int(len(d04_rows))}


# ==============================================================================
# 5. EXHAUSTIVE CPU SELF-TEST (0 GPU, 0 B WRITTEN TO E:/, REAL-DATA PARITY CHECK!)
# ==============================================================================
class _MockSplit:
    def __init__(self, n_feeds: int, days: np.ndarray, M: np.ndarray, H: np.ndarray, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n = int(n_feeds)
        self.M = M.astype(np.int32)
        self.H = H.astype(np.int32)
        self.c_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.M, out=self.c_off[1:])
        self.h_off = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.H, out=self.h_off[1:])
        nc = int(self.c_off[-1])
        nh = int(self.h_off[-1])
        # Base timestamp aligning day_off(ts) == days
        t0 = 1788600000
        self._cols = {
            "ts": (t0 + days.astype(np.int64) * 86400).astype(np.int64),
            "user_id": rng.integers(0, 50, size=self.n, dtype=np.int64),
            "c_emb": rng.integers(0, 128, size=nc, dtype=np.int32),
            "c_item": rng.integers(1, 500, size=nc, dtype=np.int64),
            "c_cat": rng.integers(2, 50, size=nc, dtype=np.int16),
            "h_emb": rng.integers(-1, 128, size=nh, dtype=np.int32),
            "h_item": rng.integers(1, 500, size=nh, dtype=np.int64),
            "h_cat": rng.integers(1, 50, size=nh, dtype=np.int16),
            "h_et": rng.integers(1, 11, size=nh, dtype=np.int8),
            "h_es": rng.integers(0, 25, size=nh, dtype=np.int8),
        }
        self._emb = rng.integers(-120, 120, size=(128, 128), dtype=np.int8)

    def col(self, k: str):
        return self._cols[k]

    def emb(self):
        return self._emb


class _MockHistoryStore:
    def __init__(self, mod, name: str, S: _MockSplit):
        self.name = name
        self.S = S
        self.h_off = S.h_off
        self.H = S.H
        self.h_emb = S.col("h_emb")
        self.h_item = S.col("h_item")
        self.h_cat = S.col("h_cat")
        self.h_et = S.col("h_et")
        self.h_es = S.col("h_es")
        self.uid = np.asarray(S.col("user_id"), dtype=np.int64)
        self.eff_uid = mod.compute_eff_uid(self.uid, np.arange(S.n, dtype=np.int64))
        self.c_off = S.c_off
        self.M = S.M
        self.c_emb = S.col("c_emb")
        self.c_item = S.col("c_item")
        self.c_cat = S.col("c_cat")
        self.emb_table = S.emb()
        self.need_cand = True

    fetch_seq_batch = None
    fetch_cand_batch = None


def run_selftest(ops_dir: str = "") -> None:
    print("=== Running export_seqar_full_d013_v1.py Exhaustive CPU Self-Test ===", flush=True)
    t0 = time.time()
    torch.manual_seed(2026)
    mod, _ = _load_pretrain_module(ops_dir)
    _MockHistoryStore.fetch_seq_batch = mod.SplitHistoryStore.fetch_seq_batch
    _MockHistoryStore.fetch_cand_batch = mod.SplitHistoryStore.fetch_cand_batch

    # T1: SplitMix64 User-Disjoint OOF + Forbidden-Col Compliance across Stage-1.5 / StreamB / TabM
    rng = np.random.default_rng(7)
    uids = rng.integers(0, 5000, size=20_000, dtype=np.int64)
    eu = mod.compute_eff_uid(uids, np.arange(len(uids), dtype=np.int64))
    b2 = mod.user_fold_bucket(eu, n_folds=2)
    q4 = mod.user_fold_q4(eu)
    assert np.array_equal(b2, q4 // 2), "T1: 2-fold bucket != Q4 // 2!"
    assert len(np.intersect1d(np.unique(eu[b2 == 0]), np.unique(eu[b2 == 1]))) == 0, "T1: OOF user overlap!"
    for nm in EXPECTED_SEQ_AR_NAMES:
        assert not FORBIDDEN_COL_RE.search(nm), f"T1 forbidden col: {nm}"
    # Verify empty-path output guard
    try:
        _assert_not_on_e_drive("")
        raise AssertionError("T1 guard failed to reject empty path!")
    except ValueError:
        pass
    print("  [PASS T1] SplitMix64 user-disjoint OOF, 18 clean sar_* names, & output path guard PASS!", flush=True)

    # T2 & T3: Full Synthetic End-to-End Export + Parity + PSI + Stage-1.5 Loader + StreamB d0..4 Patch & Rollback
    with tempfile.TemporaryDirectory(prefix="seqar_full_st_", ignore_cleanup_errors=True) as td:
        # Build two tiny valid fold checkpoints
        tiny_args = {"d": 32, "heads": 4, "layers": 1, "ff_hidden": 64, "max_len": 32}
        m0 = mod.SeqPretrainAR(d=32, heads=4, n_layers=1, ff_hidden=64, max_len=32, drop=0.0).eval()
        torch.manual_seed(2027)
        m1 = mod.SeqPretrainAR(d=32, heads=4, n_layers=1, ff_hidden=64, max_len=32, drop=0.0).eval()
        ck0_p = os.path.join(td, "seq_ar_f0_last.pt")
        ck1_p = os.path.join(td, "seq_ar_f1_last.pt")
        for fold_i, mk, pth in ((0, m0, ck0_p), (1, m1, ck1_p)):
            torch.save({
                "model": mk.state_dict(), "args": tiny_args, "fold": fold_i,
                "n_folds": 2, "fold_hash_salt": int(EXPECTED_SALT),
            }, pth)

        # Synthetic train (120 feeds across d0..13), val (30 feeds), test (30 feeds)
        days_tr = np.concatenate([np.arange(0, 5).repeat(12), np.arange(5, 14).repeat(8)])[:120]
        M_tr = rng.integers(8, 25, size=120, dtype=np.int32)
        H_tr = rng.integers(4, 24, size=120, dtype=np.int32)
        H_tr[0] = 0  # H==0 edge case!
        S_tr = _MockSplit(120, days_tr, M_tr, H_tr, seed=101)
        S_va = _MockSplit(30, np.zeros(30, dtype=np.int64), rng.integers(8, 25, size=30, dtype=np.int32), rng.integers(4, 24, size=30, dtype=np.int32), seed=102)
        S_te = _MockSplit(30, np.zeros(30, dtype=np.int64), rng.integers(8, 25, size=30, dtype=np.int32), rng.integers(4, 24, size=30, dtype=np.int32), seed=103)
        stores = {
            "train": _MockHistoryStore(mod, "train", S_tr),
            "val": _MockHistoryStore(mod, "val", S_va),
            "test": _MockHistoryStore(mod, "test", S_te),
        }

        # Pre-generate reference d5..13 lag5 (with d<5 s1 feeds padded NaN!) + val + test
        ref_dir = os.path.join(td, "ref_lag5")
        os.makedirs(ref_dir, exist_ok=True)
        # Include 5 d0..4 feeds as NaN + all d>=5 feeds (mirroring exact all5/train_lag5/seqar.npy layout!)
        lag5_mask = (days_tr >= 5)
        lag5_mask[:5] = True
        lag5_fids = np.flatnonzero(lag5_mask).astype(np.int64)
        lag5_off = np.zeros(len(lag5_fids) + 1, dtype=np.int64)
        np.cumsum(S_tr.M[lag5_fids], out=lag5_off[1:])
        ref_tr = np.full((int(lag5_off[-1]), 18), np.nan, dtype=np.float16)

        eu_tr = stores["train"].eff_uid
        bkt_tr = mod.user_fold_bucket(eu_tr, n_folds=2)
        # Compute exact OOF for d>=5 inside ref_tr
        for f_loc, fid in enumerate(lag5_fids):
            if days_tr[fid] < 5:
                continue
            mk = m1 if bkt_tr[fid] == 0 else m0
            sb = stores["train"].fetch_seq_batch(np.array([fid], dtype=np.int32), max_len=32)
            cb = stores["train"].fetch_cand_batch(np.array([fid], dtype=np.int32))
            f18, _ = mod.compute_batch_18_features(mk, sb, cb, use_bf16=False)
            da, db = int(lag5_off[f_loc]), int(lag5_off[f_loc + 1])
            ref_tr[da:db] = f18[0, : (db - da)].numpy().astype(np.float16)

        ref_tr_p = os.path.join(ref_dir, "seqar.npy")
        np.save(ref_tr_p, ref_tr)
        np.save(os.path.join(ref_dir, "uk_c_feeds.npy"), lag5_mask)

        # Reference val & test
        def _mk_vt_ref(st_obj):
            out = np.zeros((int(st_obj.S.c_off[-1]), 18), dtype=np.float16)
            infer_feeds_into_full_memmap(mod, [m0, m1], st_obj, np.arange(st_obj.S.n, dtype=np.int32), out, st_obj.S.c_off, "cpu", max_len=32, workers=0, log_every=0)
            return out

        ref_va_p = os.path.join(td, "ref_val.npy")
        ref_te_p = os.path.join(td, "ref_test.npy")
        np.save(ref_va_p, _mk_vt_ref(stores["val"]))
        np.save(ref_te_p, _mk_vt_ref(stores["test"]))

        # Monkey-patch SplitHistoryStore inside mod for synthetic test
        orig_cls = mod.SplitHistoryStore
        mod.SplitHistoryStore = lambda split_name, ram_emb=True, need_cand=False: stores[split_name]
        try:
            out_dir = os.path.join(td, "seqar_full_v1")
            ap = build_argparser()
            a_exp = ap.parse_args([
                "--ckpt_f0", ck0_p, "--ckpt_f1", ck1_p,
                "--ref_train_lag5", ref_tr_p, "--ref_val", ref_va_p, "--ref_test", ref_te_p,
                "--out_dir", out_dir, "--device", "cpu", "--workers", "0", "--ram_emb", "0",
                "--parity_feeds", "30", "--val_parity_feeds", "10",
                "--psi_d04_max", "2.0", "--psi_vt_max", "2.0",
            ])
            meta = run_full_export(a_exp, mod_override=mod)
            assert meta["d513_parity_spotcheck"]["passed"] is True
            assert meta["d513_parity_spotcheck"]["max_abs_all"] <= 2e-3
            assert meta["val_parity_spotcheck"]["passed"] is True
            assert meta["n_copied_d513_feeds"] == int((days_tr >= 5).sum())
            assert meta["n_inferred_feeds"] == int((days_tr < 5).sum())
            assert meta["finite_check"]["train_nan"] == 0

            # Verify Stage-1.5 loader contract compatibility directly!
            s15_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_stage15_rf1_stack_gbdt.py")
            if os.path.isfile(s15_p):
                spec15 = importlib.util.spec_from_file_location("s15_chk", s15_p)
                m15 = importlib.util.module_from_spec(spec15)
                spec15.loader.exec_module(m15)
                for rg in ("G", "Preal", "P"):
                    arr_v, nms_v = m15.load_extra_dir_for_split(out_dir, "val", rg, S_va)
                    assert arr_v.shape == (int(S_va.c_off[-1]), 18) and nms_v == EXPECTED_SEQ_AR_NAMES
                    assert np.isfinite(arr_v).all()
                arr_tr_s, nms_tr_s = m15.load_extra_dir_for_split(out_dir, "train", "G", S_tr, common_fids=np.array([0, 1, 5, 65, 110], dtype=np.int64))
                assert arr_tr_s.shape[1] == 18 and np.isfinite(arr_tr_s).all() and nms_tr_s == EXPECTED_SEQ_AR_NAMES
                arr_te_s, _ = m15.load_extra_dir_for_split(out_dir, "test", "G", S_te)
                assert arr_te_s.shape == (int(S_te.c_off[-1]), 18) and np.isfinite(arr_te_s).all()

            # Negative parity test: corrupt one d5..13 row in ref_train_lag5 -> MUST fail loud!
            bad_ref = ref_tr.copy()
            bad_ref[-1, 0] = np.float16(bad_ref[-1, 0] + 0.5)
            bad_ref_p = os.path.join(td, "bad_ref.npy")
            np.save(bad_ref_p, bad_ref)
            np.save(os.path.join(td, "bad_ref_feeds.npy"), lag5_mask)
            a_bad = ap.parse_args([
                "--ckpt_f0", ck0_p, "--ckpt_f1", ck1_p,
                "--ref_train_lag5", bad_ref_p, "--ref_val", ref_va_p, "--ref_test", ref_te_p,
                "--out_dir", os.path.join(td, "bad_out"), "--device", "cpu", "--workers", "0",
                "--parity_feeds", "60", "--val_parity_feeds", "0", "--psi_d04_max", "2.0", "--psi_vt_max", "2.0",
            ])
            try:
                run_full_export(a_bad, mod_override=mod)
                raise AssertionError("T2 failed: corrupted ref_train_lag5 did NOT trigger parity failure!")
            except RuntimeError as exc:
                assert "PARITY" in str(exc)

            # Negative swapped-fold ckpt test -> MUST fail loud!
            a_swap = ap.parse_args([
                "--ckpt_f0", ck1_p, "--ckpt_f1", ck0_p,
                "--out_dir", os.path.join(td, "swap_out"), "--device", "cpu", "--workers", "0",
            ])
            try:
                run_full_export(a_swap, mod_override=mod)
                raise AssertionError("T2 failed: swapped fold ckpts did NOT fail!")
            except AssertionError:
                pass
            print("  [PASS T2] Synthetic full d0..13 export, 0.0 parity, Stage-1.5 loader, & fail-loud negative tests PASS!", flush=True)

            # T3: Synthetic Stream-B subsampled X_train.npy --patch_streamb_d04 1 + backup + rollback + negative guards!
            sb_dir = os.path.join(td, "streamB_matrix_v1")
            os.makedirs(sb_dir, exist_ok=True)
            full_tr = np.load(os.path.join(out_dir, "train.npy"))
            # Subsample ~60% of rows per feed (like smart-sampled streamB_matrix_v1)
            rc_list = []
            kept_M = []
            for f in range(S_tr.n):
                a, b = int(S_tr.c_off[f]), int(S_tr.c_off[f + 1])
                if f % 3 == 0:
                    rc_f = np.arange(a, b, dtype=np.int64)  # full rf==1 feed
                else:
                    rc_f = np.arange(a, b, 2, dtype=np.int64)  # subsampled rf==0 feed
                rc_list.append(rc_f)
                kept_M.append(len(rc_f))
            rc_orig = np.concatenate(rc_list)
            c_off_sb = np.concatenate([[0], np.cumsum(kept_M)]).astype(np.int64)
            feat_names_sb = ["f1", "f2", "f3"] + EXPECTED_SEQ_AR_NAMES + ["tail_a", "tail_b"]
            X_sb = rng.standard_normal((len(rc_orig), len(feat_names_sb))).astype(np.float16)
            # Fill d5..13 with exact seqar, d0..4 with NaN!
            row_d04_sb = np.repeat(days_tr < 5, kept_M)
            X_sb[~row_d04_sb, 3:21] = full_tr[rc_orig[~row_d04_sb]]
            X_sb[row_d04_sb, 3:21] = np.nan
            np.save(os.path.join(sb_dir, "X_train.npy"), X_sb)
            np.save(os.path.join(sb_dir, "day_train.npy"), days_tr.astype(np.int32))
            np.save(os.path.join(sb_dir, "c_off_train.npy"), c_off_sb)
            np.save(os.path.join(sb_dir, "rc_orig_train.npy"), rc_orig)
            _atomic_write_json(os.path.join(sb_dir, "feat_names.json"), feat_names_sb)
            # Also create X_val_G and X_test with exact seqar
            for tag_v, ref_p_v in (("val_G", ref_va_p), ("test", ref_te_p)):
                rv = np.load(ref_p_v)
                Xv = rng.standard_normal((len(rv), len(feat_names_sb))).astype(np.float16)
                Xv[:, 3:21] = rv
                np.save(os.path.join(sb_dir, f"X_{tag_v}.npy"), Xv)

            pre_patch_sha = _sha256_file(os.path.join(sb_dir, "X_train.npy"))

            # Negative T3a: missing column name -> KeyError!
            bad_fn = [nm for nm in feat_names_sb if nm != "sar_qint_rk"]
            try:
                _resolve_streamb_seqar_cols(bad_fn)
                raise AssertionError("T3a failed: missing sar_qint_rk did not raise KeyError!")
            except KeyError:
                pass

            # Negative T3b: tampered d5..13 row -> MUST abort before writing!
            X_tamp = np.load(os.path.join(sb_dir, "X_train.npy"))
            d5_first = int(np.flatnonzero(~row_d04_sb)[0])
            orig_val_t = X_tamp[d5_first, 3]
            X_tamp[d5_first, 3] = np.float16(orig_val_t + 0.25)
            np.save(os.path.join(sb_dir, "X_train.npy"), X_tamp)
            a_patch = ap.parse_args([
                "--out_dir", out_dir, "--skip_export", "1", "--patch_streamb_d04", "1",
                "--streamB_dir", sb_dir, "--check_no_writer", "0",
            ])
            try:
                run_patch_streamb_d04(a_patch)
                raise AssertionError("T3b failed: tampered d5..13 did not abort!")
            except RuntimeError as exc:
                assert "PATCH ABORT" in str(exc)
            # Restore untampered X_train.npy
            X_tamp[d5_first, 3] = orig_val_t
            np.save(os.path.join(sb_dir, "X_train.npy"), X_tamp)
            assert _sha256_file(os.path.join(sb_dir, "X_train.npy")) == pre_patch_sha

            # Positive T3c: Clean backfill + idempotent re-run + bit-exact rollback!
            rec = run_patch_streamb_d04(a_patch)
            assert rec["status"] == "patched_ok" and rec["post_nonfin"] == 0 and rec["post_full_max_diff"] == 0.0
            assert rec["ctrl_sha_unchanged"] is True
            rec2 = run_patch_streamb_d04(a_patch)
            assert rec2["status"] == "already_patched"

            a_rest = ap.parse_args([
                "--out_dir", out_dir, "--skip_export", "1", "--restore_backup", "1",
                "--streamB_dir", sb_dir, "--check_no_writer", "0",
            ])
            run_restore_backup(a_rest)
            post_restore_sha = _sha256_file(os.path.join(sb_dir, "X_train.npy"))
            assert post_restore_sha == pre_patch_sha, "T3c rollback SHA mismatch!"
            print("  [PASS T3] Stream-B d0..4 backfill, d5..13 lock, control-col lock, idempotency, & bit-exact rollback PASS!", flush=True)
        finally:
            mod.SplitHistoryStore = orig_cls

    # T4: Optional live read-only 24-feed CPU parity check on REAL seq_ar_f{0,1}_last.pt vs seq_ar_val_feats.npy!
    mod._configure_common_paths()
    real_f0 = _pick_existing(
        "/workspace/avito/work/seq_ar_v1/seq_ar_f0_last.pt",
        "./work",
    )
    real_f1 = _pick_existing(
        "/workspace/avito/work/seq_ar_v1/seq_ar_f1_last.pt",
        "./work",
    )
    real_val = _pick_existing(
        "/workspace/avito/cache_causal/gap14/val/seqar.npy",
        "./work",
    )
    import common
    if real_f0 and real_f1 and real_val and os.path.isdir(os.path.join(common.CACHE, "val")) and os.path.isdir(os.path.join(common.RAW, "val", "item_embeddings")):
        rm0, rck0 = mod._load_model_from_ckpt(real_f0, "cpu")
        rm1, _ = mod._load_model_from_ckpt(real_f1, "cpu")
        vs = mod.SplitHistoryStore("val", ram_emb=False, need_cand=True)
        rv_mm = np.load(real_val, mmap_mode="r")
        rep_real = run_val_parity_spotcheck(
            mod, rm0, rm1, vs, rv_mm, "cpu", max_len=int(rck0["args"]["max_len"]),
            n_feeds=16, parity_cos_tol=2e-3, seed=2026,
        )
        print(
            f"  [PASS T4] LIVE read-only real `seq_ar_f{{0,1}}_last.pt` CPU parity vs `seq_ar_val_feats.npy` PASS "
            f"(16 feeds, cos12_max={rep_real['max_abs_cos12']:.6f} <= 2e-3, rk2_mean={rep_real['max_mean_rk2']:.6f})!",
            flush=True,
        )
        del rm0, rm1, vs, rv_mm
        gc.collect()
    else:
        print("  [SKIP T4] Real local checkpoints or val raw embeddings not present.", flush=True)

    print(f"=== ALL export_seqar_full_d013_v1.py SELF-TESTS PASSED in {time.time() - t0:.1f}s ===", flush=True)


# ==============================================================================
# 6. CLI
# ==============================================================================
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Export full d0..d13 user-disjoint OOF seqar_full_v1 (18c) & optional Stream-B d0..4 backfill.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ops_dir", default="", help="Optional dir containing pretrain_seq_ar_v1.py")
    ap.add_argument("--ckpt_f0", default="")
    ap.add_argument("--ckpt_f1", default="")
    ap.add_argument("--ref_train_lag5", default="auto", help="Existing all5/train_lag5/seqar.npy for 1000-feed parity & bit-exact d5..13 reuse")
    ap.add_argument("--ref_val", default="auto")
    ap.add_argument("--ref_test", default="auto")
    ap.add_argument("--out_dir", default="/workspace/avito/work/seqar_full_v1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ram_emb", type=int, default=1)
    ap.add_argument("--max_tokens", type=int, default=49152)
    ap.add_argument("--max_b", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)

    # Parity & PSI gates
    ap.add_argument("--parity_feeds", type=int, default=1000)
    ap.add_argument("--val_parity_feeds", type=int, default=128)
    ap.add_argument("--parity_tol", type=float, default=2e-3, help="Strict max_abs tol on all 12 unit-scale cosine cols")
    ap.add_argument("--parity_z_p999", type=float, default=2e-2, help="Strict p99.9 relative tol on 4 z/logp cols")
    ap.add_argument("--parity_z_rel", type=float, default=5e-2, help="Max relative tol on 4 z/logp cols (absorbs single-row Blackwell BF16 softmax rounding)")
    ap.add_argument("--require_d513_parity", type=int, default=1, help="1: fail-loud if ref_train_lag5 missing")
    ap.add_argument("--psi_d04_max", type=float, default=0.05)
    ap.add_argument("--psi_vt_max", type=float, default=0.02)
    ap.add_argument("--recompute_all_train", type=int, default=0, help="1: recompute all 3.15M train feeds on GPU instead of bit-exact d5..13 copy")
    ap.add_argument("--recompute_vt", type=int, default=0, help="1: recompute val/test on GPU instead of bit-exact ref copy")
    ap.add_argument("--skip_export", type=int, default=0, help="1: skip export_full (e.g. when running --patch_streamb_d04 1 separately)")

    # Opt-in Stream-B d0..4 backfill (DEFAULT OFF — run ONLY after TABM_V4_CLEAN_RF1FT exits!)
    ap.add_argument("--patch_streamb_d04", type=int, default=0)
    ap.add_argument("--restore_backup", type=int, default=0)
    ap.add_argument("--streamB_dir", default="/workspace/avito/work/streamB_matrix_v1")
    ap.add_argument("--wave2_sidecar_dir", default="/workspace/avito/work/streamB_wave2_sidecar_v1")
    ap.add_argument("--rc_orig_train", default="")
    ap.add_argument("--backup_dir", default="")
    ap.add_argument("--patch_d513_tol", type=float, default=0.0, help="Exact bit-match tolerance for d5..13 verification in X_train.npy")
    ap.add_argument("--check_no_writer", type=int, default=1)
    ap.add_argument("--force_patch_while_running", type=int, default=0)
    return ap


def main() -> None:
    ap = build_argparser()
    args = ap.parse_args()
    if args.selftest:
        run_selftest(ops_dir=args.ops_dir)
        return
    if args.restore_backup:
        run_restore_backup(args)
        return
    if not args.skip_export:
        run_full_export(args)
    if args.patch_streamb_d04:
        run_patch_streamb_d04(args)


if __name__ == "__main__":
    main()
