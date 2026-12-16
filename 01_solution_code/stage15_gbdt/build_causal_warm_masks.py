#!/usr/bin/env python3
"""Build strictly-causal warm-item masks (`causal_warm_c_masks.npz`) for Stage-1.5 GBDT stacking.

For every candidate item in `val` and `test`, marks `1` iff that `item_id` appeared as a
candidate (`c_item`) anywhere in the training split (`cache/train/c_item.i32`), and `0`
otherwise (cold-start item unseen during training).

Strictly causal: reads ONLY `train` candidate IDs to define the warm vocabulary (zero
`target`, zero `val`/`test` cross-contamination, zero future window features).

Usage:
    python -B 01_solution_code/stage15_gbdt/build_causal_warm_masks.py \
        --cache-dir ./cache \
        --out ./work/causal_warm_c_masks.npz
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np


def build_causal_warm_masks(cache_dir: Path, out_path: Path) -> dict[str, float]:
    t0 = time.perf_counter()
    tr_path = cache_dir / "train" / "c_item.i32"
    va_path = cache_dir / "val" / "c_item.i32"
    te_path = cache_dir / "test" / "c_item.i32"
    for p in (tr_path, va_path, te_path):
        if not p.is_file():
            raise FileNotFoundError(f"Missing flattened cache array: {p}")

    tr_items = np.memmap(tr_path, dtype=np.int32, mode="r")
    tr_unique = np.unique(np.asarray(tr_items))
    va_items = np.asarray(np.memmap(va_path, dtype=np.int32, mode="r"))
    te_items = np.asarray(np.memmap(te_path, dtype=np.int32, mode="r"))

    va_warm_c = np.isin(va_items, tr_unique).astype(np.uint8)
    te_warm_c = np.isin(te_items, tr_unique).astype(np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, va_warm_c=va_warm_c, te_warm_c=te_warm_c)
    elapsed = time.perf_counter() - t0
    stats = {
        "n_train_unique_items": int(tr_unique.size),
        "val_warm_pct": float(va_warm_c.mean() * 100.0),
        "test_warm_pct": float(te_warm_c.mean() * 100.0),
        "elapsed_s": float(elapsed),
    }
    print(
        f"Saved {out_path} in {elapsed:.1f}s | train_unique={stats['n_train_unique_items']:,} | "
        f"val_warm={stats['val_warm_pct']:.2f}% | test_warm={stats['test_warm_pct']:.2f}%",
        flush=True,
    )
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build strictly-causal warm-item masks for Stage-1.5 GBDT.")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ.get("AVITO_CACHE_DIR", "./cache")),
        help="Flattened cache directory containing train/val/test `c_item.i32` files.",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(os.environ.get("AVITO_WARM_NPZ", "./work/causal_warm_c_masks.npz")),
        help="Output `.npz` path (`va_warm_c`, `te_warm_c`).",
    )
    args = ap.parse_args()
    build_causal_warm_masks(args.cache_dir, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
