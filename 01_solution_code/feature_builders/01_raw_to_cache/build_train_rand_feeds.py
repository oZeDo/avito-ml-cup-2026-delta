#!/usr/bin/env python3
"""Detect randomized (unbiased, `rf == 1`) feeds inside the training split (`train_rand_feeds.npy`).

In the Avito ML Cup 2026 training split, ~13% of feeds have displayed positions (`pos`)
randomized independently of item features (matching `val`/`test`). Two clean modes are
supported:

1. `--ckpt <ranker_core_ckpt.pt> --config <cfg.json>`:
   Runs a trained `ranker_core` checkpoint's auxiliary position-prediction head (`aux_tau5`)
   across all training feeds and marks feeds with `std_within_feed(aux_tau5) < thr`
   (`thr = 0.1` by default) as randomized (`True`).
2. `--bootstrap-probe`:
   Self-contained bootstrap requiring ZERO pre-existing checkpoints or causal stores:
   trains a fast lightweight LightGBM probe predicting `pos` from raw candidate features
   (`f1..f5`, `category_id`, feed size `M`, history length `H`) on a subsample of training
   feeds, then classifies each feed by the within-feed Spearman/Pearson correlation between
   predicted production rank and displayed `pos` (randomized feeds have near-zero
   correlation, whereas production-ordered feeds correlate strongly).

Outputs:
  - `<out-dir>/train_rand_feeds.npy` (`bool`, shape `(N_train_feeds,)`)
  - `<out-dir>/train_rand_feeds_meta.json` (summary statistics)

Example:
    python -B 01_solution_code/feature_builders/01_raw_to_cache/build_train_rand_feeds.py \
        --bootstrap-probe \
        --cache-dir ./cache \
        --out-dir ./work
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve()
_CODE_ROOT = _THIS.parents[2]
for _p in (str(_THIS.parent), str(_CODE_ROOT / "ranker_core")):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def detect_via_bootstrap_probe(
    cache_dir: Path,
    out_dir: Path,
    *,
    sample_feeds: int = 80_000,
    target_frac: float = 0.13,
    seed: int = 42,
    num_threads: int = 8,
) -> dict[str, float]:
    """Self-contained CPU probe to detect randomized (`rf == 1`) feeds from flattened cache."""
    import lightgbm as lgb
    from numba import njit, prange

    t0 = time.perf_counter()
    tr_dir = cache_dir / "train"
    meta = json.loads((tr_dir / "meta.json").read_text(encoding="utf-8"))
    n_feeds = int(meta["feeds"])

    m_arr = np.asarray(np.memmap(tr_dir / "M.i32", dtype=np.int32, mode="r"), dtype=np.int64)
    h_arr = np.asarray(np.memmap(tr_dir / "H.i32", dtype=np.int32, mode="r"), dtype=np.int64)
    c_off = np.zeros(n_feeds + 1, dtype=np.int64)
    np.cumsum(m_arr, out=c_off[1:])

    c_f = np.memmap(tr_dir / "c_f.f32", dtype=np.float32, mode="r").reshape(-1, 5)
    c_cat = np.memmap(tr_dir / "c_cat.i8", dtype=np.int8, mode="r")
    c_pos = np.memmap(tr_dir / "c_pos.i16", dtype=np.int16, mode="r")

    def _build_contiguous(f0: int, f1: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ms = m_arr[f0:f1]
        r0, r1 = int(c_off[f0]), int(c_off[f1])
        tot = r1 - r0
        offs = c_off[f0 : f1 + 1] - r0
        x = np.empty((tot, 8), dtype=np.float32)
        x[:, :5] = c_f[r0:r1]
        x[:, 5] = c_cat[r0:r1]
        x[:, 6] = np.repeat(ms.astype(np.float32), ms)
        x[:, 7] = np.repeat(h_arr[f0:f1].astype(np.float32), ms)
        y = np.log1p(np.maximum(np.asarray(c_pos[r0:r1], dtype=np.float32), 0.0))
        return x, y, offs

    # Sample contiguous blocks for training the fast position probe (zero random seek overhead).
    block_f = min(int(sample_feeds), n_feeds)
    stride = max(1, (n_feeds - block_f) // 4) if n_feeds > block_f else 1
    xs_tr, ys_tr = [], []
    sub_b = max(1, block_f // 4)
    for k in range(4):
        s0 = min(k * stride, max(0, n_feeds - sub_b))
        s1 = min(s0 + sub_b, n_feeds)
        xb, yb, _ = _build_contiguous(s0, s1)
        xs_tr.append(xb)
        ys_tr.append(yb)
    x_tr = np.concatenate(xs_tr, axis=0)
    y_tr = np.concatenate(ys_tr, axis=0)
    del xs_tr, ys_tr

    dtr = lgb.Dataset(x_tr, label=y_tr, free_raw_data=True)
    bst = lgb.train(
        {
            "objective": "regression",
            "learning_rate": 0.12,
            "num_leaves": 31,
            "min_data_in_leaf": 200,
            "feature_fraction": 0.9,
            "num_threads": int(num_threads),
            "seed": int(seed),
            "verbosity": -1,
        },
        dtr,
        num_boost_round=40,
    )
    del x_tr, y_tr, dtr

    @njit(cache=False)
    def _feed_corr(pred: np.ndarray, pos: np.ndarray, offs: np.ndarray) -> np.ndarray:
        nf = len(offs) - 1
        out = np.zeros(nf, dtype=np.float32)
        for k in range(nf):
            a, b = int(offs[k]), int(offs[k + 1])
            m = b - a
            if m < 3:
                continue
            sp = 0.0
            sy = 0.0
            for i in range(a, b):
                sp += float(pred[i])
                sy += float(pos[i])
            mp = sp / m
            my = sy / m
            num = 0.0
            dp = 0.0
            dy = 0.0
            for i in range(a, b):
                xp = float(pred[i]) - mp
                xy = float(pos[i]) - my
                num += xp * xy
                dp += xp * xp
                dy += xy * xy
            denom = np.sqrt(dp * dy)
            out[k] = np.float32(num / denom) if denom > 1e-9 else np.float32(0.0)
        return out

    corrs = np.zeros(n_feeds, dtype=np.float32)
    chunk_f = 100_000
    for f0 in range(0, n_feeds, chunk_f):
        f1 = min(f0 + chunk_f, n_feeds)
        x_ch, y_ch, off_ch = _build_contiguous(f0, f1)
        preds = bst.predict(x_ch, num_threads=int(num_threads)).astype(np.float32)
        corrs[f0:f1] = _feed_corr(preds, y_ch, off_ch)
        if f0 == 0 or f1 == n_feeds or (f0 // chunk_f) % 8 == 0:
            print(f"  [detect_rand_feeds] scored {f1:,}/{n_feeds:,} feeds ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Randomized feeds have correlation near 0 (lowest positive correlation with production order).
    thr = float(np.quantile(corrs[m_arr >= 10], target_frac))
    rnd = (corrs <= thr).astype(np.bool_)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "train_rand_feeds.npy", rnd)
    summary = {
        "mode": "bootstrap_probe",
        "n_feeds": n_feeds,
        "n_rand_feeds": int(rnd.sum()),
        "rand_share": float(rnd.mean()),
        "corr_threshold": thr,
        "elapsed_s": float(time.perf_counter() - t0),
    }
    (out_dir / "train_rand_feeds_meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[detect_rand_feeds] Saved {out_dir / 'train_rand_feeds.npy'} | "
        f"rand={summary['n_rand_feeds']:,}/{n_feeds:,} ({100.0 * summary['rand_share']:.2f}%) | "
        f"elapsed={summary['elapsed_s']:.1f}s",
        flush=True,
    )
    return summary


def detect_via_ranker_core_ckpt(
    ckpt_path: Path,
    config_path: Path,
    out_dir: Path,
    *,
    thr: float = 0.1,
    workers: int = 4,
) -> dict[str, float]:
    """Exact production `rf == 1` detector using an `ranker_core` checkpoint's aux head (`std(aux5) < thr`)."""
    import torch
    from ranker_core.cli import _build_runtime_components, _close_runtime, _ensure_builtin_registries, _load_config
    from ranker_core.data.batcher import LengthBucketBatcher

    t0 = time.perf_counter()
    _ensure_builtin_registries()
    cfg = _load_config(str(config_path), overrides=[])
    cfg.data.workers = int(workers)
    rt = _build_runtime_components(cfg, mode="train")
    try:
        dev = torch.device(cfg.train.device if (str(cfg.train.device).startswith("cuda") and torch.cuda.is_available()) else "cpu")
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ckpt.get("ema") or ckpt.get("model") or ckpt.get("raw") or ckpt
        rt["model"].load_state_dict(sd, strict=False)
        model = rt["model"].to(dev).eval()
        sp = rt["tr_split"]
        ds = rt["tr_ds"]
        out_std = np.full((sp.n, 2), np.nan, dtype=np.float32)
        batcher = LengthBucketBatcher(sp.M, np.arange(sp.n, dtype=np.int64), cells=30000, shuffle=False, max_b=384)
        with torch.no_grad():
            for i, batch in enumerate(ds.iter_batches(batcher)):
                fids = batch["fid"].numpy()
                gb = rt["transfer_fn"](batch)
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                    res = model(gb)
                aux = res["aux"] if isinstance(res, dict) else res[1]
                r = aux.float()
                cm = gb["cm"].float()[..., None]
                n = cm.sum(1).clamp(min=1.0)
                mu = (r * cm).sum(1, keepdim=True) / n[:, None]
                out_std[fids] = torch.sqrt((((r - mu) ** 2) * cm).sum(1) / n).cpu().numpy()
                if i % 2000 == 0:
                    print(f"  [detect_rand_feeds] batch {i}/{len(batcher)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    finally:
        _close_runtime(rt)

    rnd = (out_std[:, 0] < float(thr)).astype(np.bool_)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "train_flat_std.npy", out_std)
    np.save(out_dir / "train_rand_feeds.npy", rnd)
    summary = {
        "mode": "ranker_core_ckpt",
        "ckpt": str(ckpt_path),
        "thr": float(thr),
        "n_feeds": int(len(rnd)),
        "n_rand_feeds": int(rnd.sum()),
        "rand_share": float(rnd.mean()),
        "elapsed_s": float(time.perf_counter() - t0),
    }
    (out_dir / "train_rand_feeds_meta.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[detect_rand_feeds] Saved {out_dir / 'train_rand_feeds.npy'} | "
        f"rand={summary['n_rand_feeds']:,}/{summary['n_feeds']:,} ({100.0 * summary['rand_share']:.2f}%)",
        flush=True,
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Detect randomized (`rf == 1`) feeds in train -> train_rand_feeds.npy.")
    ap.add_argument("--bootstrap-probe", action="store_true", help="Self-contained CPU LightGBM probe (no ckpt required).")
    ap.add_argument("--ckpt", type=Path, default=None, help="Trained ranker_core checkpoint with aux head.")
    ap.add_argument("--config", type=Path, default=None, help="ExperimentConfig JSON matching --ckpt.")
    ap.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("AVITO_CACHE_DIR", "./cache")))
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("AVITO_WORK_DIR", "./work")))
    ap.add_argument("--thr", type=float, default=0.1, help="Within-feed aux_tau5 std threshold (default: 0.1).")
    ap.add_argument("--sample-feeds", type=int, default=80_000, help="Subsample size for --bootstrap-probe.")
    ap.add_argument("--target-frac", type=float, default=0.13, help="Expected randomized feed fraction for --bootstrap-probe.")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()

    if args.bootstrap_probe:
        detect_via_bootstrap_probe(
            args.cache_dir,
            args.out_dir,
            sample_feeds=args.sample_feeds,
            target_frac=args.target_frac,
            num_threads=args.threads,
        )
        return 0
    if args.ckpt is not None and args.config is not None:
        detect_via_ranker_core_ckpt(args.ckpt, args.config, args.out_dir, thr=args.thr)
        return 0
    ap.error("Specify either --bootstrap-probe OR both --ckpt and --config.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
