"""Lazy memmap split access, validation masks, deterministic user folds, and feed selection.

Replaces legacy global-path ``src/common.py::Split`` and ``src/nn3_data.py::select_feeds``
with explicit paths, Windows-safe memmap cleanup, picklability across ``spawn`` workers,
and bit-exact clean-val and SplitMix64 user-fold semantics.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from ..core.config import parse_user_fold_spec
from ..core.types import (
    VALID_FEED_SETS,
    ContractViolationError,
    SchemaError,
    SplitName,
)

# Canonical uint64 SplitMix64 salt (bit-identical with patch_wave5_arch_fold_v1.py & GBDT Q0..Q3).
FOLD_HASH_SALT: np.uint64 = np.uint64(0x517CC1B727220A95)

_EXT_TO_DTYPE: Dict[str, np.dtype] = {
    "i8": np.dtype(np.int8),
    "i16": np.dtype(np.int16),
    "i32": np.dtype(np.int32),
    "i64": np.dtype(np.int64),
    "u8": np.dtype(np.uint8),
    "f16": np.dtype(np.float16),
    "f32": np.dtype(np.float32),
    "f64": np.dtype(np.float64),
    "b1": np.dtype(np.bool_),
}

_RESHAPE_2D: Dict[str, int] = {
    "user_emb": 128,
    "c_f": 5,
}


def _close_memmap(arr: Any) -> None:
    if isinstance(arr, np.memmap):
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


def _atomic_save_npy(path: Union[str, Path], arr: np.ndarray) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp.npy"
    try:
        np.save(tmp, arr)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return dst


def day_off_from_ts(ts: np.ndarray, t0: Optional[int] = None) -> np.ndarray:
    """Compute MSK (UTC+3) integer day offsets from Unix timestamps."""
    ts_i64 = np.asarray(ts, dtype=np.int64)
    days = (ts_i64 + 3 * 3600) // 86400
    if len(days) == 0:
        return days
    base = int(days.min()) if t0 is None else int(t0)
    return (days - base).astype(np.int64)


class SplitStore:
    """Lazy, picklable read-only memmap accessor for one flattened Avito split."""

    def __init__(
        self,
        cache_dir: Union[str, Path],
        raw_dir: Union[str, Path],
        split_name: Union[str, SplitName],
    ) -> None:
        try:
            sp = SplitName(split_name).value if not isinstance(split_name, SplitName) else split_name.value
        except ValueError as exc:
            raise SchemaError(
                f"Invalid split_name={split_name!r}; expected one of {[s.value for s in SplitName]}"
            ) from exc

        self.cache_dir: Path = Path(cache_dir)
        self.raw_dir: Path = Path(raw_dir)
        self.split_name: str = sp
        self.name: str = sp
        self.dir: Path = self.cache_dir / sp

        meta_path = self.dir / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Split metadata not found: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as fp:
            self.meta: Dict[str, Any] = json.load(fp)

        self.n: int = int(self.meta["feeds"])
        self._cols: Dict[str, np.ndarray] = {}
        self._emb: Optional[np.memmap] = None
        self._col_files: Dict[str, Tuple[Path, Optional[np.dtype]]] = {}
        self._scan_columns()

        self.M: np.ndarray = np.array(self.col("M"), copy=True)
        self.H: np.ndarray = np.array(self.col("H"), copy=True)
        if len(self.M) != self.n or len(self.H) != self.n:
            raise SchemaError(
                f"Split {sp!r} meta feeds={self.n} disagrees with len(M)={len(self.M)}, len(H)={len(self.H)}"
            )
        self.c_off: np.ndarray = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.M, out=self.c_off[1:])
        self.h_off: np.ndarray = np.zeros(self.n + 1, dtype=np.int64)
        np.cumsum(self.H, out=self.h_off[1:])

    def _scan_columns(self) -> None:
        self._col_files = {}
        if not self.dir.is_dir():
            raise FileNotFoundError(f"Split cache directory not found: {self.dir}")
        for entry in os.scandir(self.dir):
            if not entry.is_file():
                continue
            parts = entry.name.rsplit(".", 1)
            if len(parts) != 2:
                continue
            stem, ext = parts[0], parts[1]
            if ext in _EXT_TO_DTYPE:
                self._col_files[stem] = (Path(entry.path), _EXT_TO_DTYPE[ext])
            elif ext == "npy" and stem not in self._col_files:
                self._col_files[stem] = (Path(entry.path), None)

    @property
    def n_cands(self) -> int:
        return int(self.c_off[-1])

    @property
    def n_hist(self) -> int:
        return int(self.h_off[-1])

    def has_col(self, key: str) -> bool:
        return key in self._col_files

    def col(self, key: str) -> np.ndarray:
        """Lazily open a flattened split column as a read-only memmap."""
        if key in self._cols:
            return self._cols[key]
        if key not in self._col_files:
            raise KeyError(f"Column {key!r} not found in split {self.split_name!r} ({self.dir})")
        path, dt = self._col_files[key]
        if dt is None:
            arr = np.load(path, mmap_mode="r")
        else:
            if path.stat().st_size == 0:
                if key in _RESHAPE_2D:
                    arr = np.empty((0, _RESHAPE_2D[key]), dtype=dt)
                else:
                    arr = np.empty((0,), dtype=dt)
            else:
                arr = np.memmap(path, dtype=dt, mode="r")
                if key in _RESHAPE_2D:
                    arr = arr.reshape(-1, _RESHAPE_2D[key])
        self._cols[key] = arr
        return arr

    def _resolve_emb_dir(self) -> Path:
        candidates = (
            self.raw_dir / self.split_name / "item_embeddings",
            self.raw_dir / "item_embeddings",
            self.cache_dir / self.split_name / "item_embeddings",
        )
        for cand in candidates:
            if (cand / "data.meta").is_file() and (cand / "data.memmap").is_file():
                return cand
        raise FileNotFoundError(
            f"item_embeddings (data.meta + data.memmap) not found for split {self.split_name!r}; "
            f"checked {[str(c) for c in candidates]}"
        )

    def emb(self) -> np.memmap:
        """Lazily open item_embeddings/data.memmap using data.meta shape/dtype."""
        if self._emb is not None:
            return self._emb
        emb_dir = self._resolve_emb_dir()
        meta_path = emb_dir / "data.meta"
        mm_path = emb_dir / "data.memmap"
        with open(meta_path, "r", encoding="utf-8") as fp:
            emeta = json.load(fp)
        shape = tuple(int(v) for v in emeta["shape"])
        dtype = np.dtype(emeta.get("dtype", "int8"))
        order = str(emeta.get("order", "C"))
        self._emb = np.memmap(mm_path, dtype=dtype, mode="r", shape=shape, order=order)
        return self._emb

    def feed_of_row(self) -> np.ndarray:
        """Return int32 array mapping each candidate row to its feed index."""
        return np.repeat(np.arange(self.n, dtype=np.int32), self.M)

    def day_off(self, t0: Optional[int] = None) -> np.ndarray:
        """Return per-feed integer day offsets in MSK (UTC+3)."""
        return day_off_from_ts(self.col("ts"), t0=t0)

    def hour_msk(self) -> np.ndarray:
        """Return per-feed hour of day [0..23] in MSK (UTC+3) as float32."""
        ts_i64 = np.asarray(self.col("ts"), dtype=np.int64)
        return (((ts_i64 + 3 * 3600) // 3600) % 24).astype(np.float32)

    def close(self) -> None:
        """Close all open read-only memmap handles (important on Windows)."""
        for arr in self._cols.values():
            _close_memmap(arr)
        self._cols.clear()
        _close_memmap(self._emb)
        self._emb = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "SplitStore":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __getstate__(self) -> Dict[str, Any]:
        return {
            "cache_dir": str(self.cache_dir),
            "raw_dir": str(self.raw_dir),
            "split_name": self.split_name,
        }

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__init__(state["cache_dir"], state["raw_dir"], state["split_name"])


def compute_clean_val_mask(
    val_split: SplitStore,
    test_split: Optional[SplitStore] = None,
) -> np.ndarray:
    """Compute canonical clean validation feed mask (exact ``build_submission_v3.py:167-183``).

    Excludes:
      1. Non-last feeds per non-zero ``user_id`` within ``val`` (ordered by ``(user_id, ts, feed_id)``).
      2. Validation feeds whose non-zero ``user_id`` also appears in ``test_split`` (when provided).

    On real Avito data this yields exact ``14,306 / 14,423`` clean feeds.
    """
    u = np.asarray(val_split.col("user_id"), dtype=np.int64)
    ts = np.asarray(val_split.col("ts"), dtype=np.int64)
    fid = np.asarray(val_split.col("feed_id"), dtype=np.int64)

    clean = np.ones(val_split.n, dtype=bool)
    if val_split.n == 0:
        return clean

    ord_v = np.lexsort((fid, ts, u))
    us = u[ord_v]
    not_last = (us != 0) & np.r_[us[:-1] == us[1:], False]
    clean[ord_v[not_last]] = False

    if test_split is not None and test_split.n > 0:
        tu = np.unique(np.asarray(test_split.col("user_id"), dtype=np.int64))
        tu = tu[tu != 0]
        if len(tu) > 0:
            nz = u != 0
            if nz.any():
                u_nz = u[nz]
                idx_te = np.searchsorted(tu, u_nz)
                in_te = (idx_te < len(tu)) & (tu[np.minimum(idx_te, len(tu) - 1)] == u_nz)
                clean[np.flatnonzero(nz)[in_te]] = False

    return clean


def compute_train_maxpos(
    train_split: SplitStore,
    cache_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Compute (or load cached) per-feed max ``c_pos`` as int16 array of length ``train_split.n``."""
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.is_file():
            loaded = np.load(cp)
            if len(loaded) == train_split.n:
                return np.asarray(loaded, dtype=np.int16)

    n = train_split.n
    if n == 0:
        out = np.zeros(0, dtype=np.int16)
    else:
        pos = np.asarray(train_split.col("c_pos"))
        if np.all(train_split.M > 0):
            out = np.maximum.reduceat(pos, train_split.c_off[:-1]).astype(np.int16)
        else:
            out = np.zeros(n, dtype=np.int16)
            nz = np.flatnonzero(train_split.M > 0)
            for f in nz:
                a, b = int(train_split.c_off[f]), int(train_split.c_off[f + 1])
                out[f] = np.int16(pos[a:b].max())

    if cache_path is not None:
        _atomic_save_npy(cache_path, out)
    return out


def compute_eff_uid(user_id: np.ndarray, feed_idx: np.ndarray) -> np.ndarray:
    """Canonical effective user key: nonzero user_id stays intact; uid==0 isolated per feed."""
    u = np.asarray(user_id, dtype=np.int64)
    f = np.asarray(feed_idx, dtype=np.int64)
    return np.where(u != 0, u, -(f + 1))


def user_fold_q4(eff_uid: np.ndarray) -> np.ndarray:
    """Deterministic uint64 SplitMix64 finalizer mapping effective user keys to quartiles {0,1,2,3}."""
    x = np.asarray(eff_uid, dtype=np.int64).view(np.uint64) ^ FOLD_HASH_SALT
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x & np.uint64(3)).astype(np.int32)


def user_fold_bucket(eff_uid: np.ndarray, n_folds: int = 4) -> np.ndarray:
    """Map effective user keys to {0..n_folds-1} with exact nesting (0/2 == Q0|Q1, 1/2 == Q2|Q3)."""
    n_folds = int(n_folds)
    if n_folds < 2:
        raise SchemaError(f"n_folds must be >= 2, got {n_folds}")
    if n_folds == 4:
        return user_fold_q4(eff_uid)
    if n_folds == 2:
        return (user_fold_q4(eff_uid) >> 1).astype(np.int32)
    x = np.asarray(eff_uid, dtype=np.int64).view(np.uint64) ^ FOLD_HASH_SALT
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(n_folds)).astype(np.int32)


def user_fold_mask(split: SplitStore, fold_spec: str) -> np.ndarray:
    """Return boolean feed mask selecting feeds belonging to ``fold_spec`` via SplitMix64."""
    info = parse_user_fold_spec(fold_spec)
    if info is None:
        return np.ones(split.n, dtype=bool)
    eff_uid = compute_eff_uid(split.col("user_id"), np.arange(split.n, dtype=np.int64))
    buckets = user_fold_bucket(eff_uid, n_folds=int(info["n_folds"]))
    return np.isin(buckets, list(info["keep_sorted"]))


def _load_optional_npy(path: Optional[Path], required: bool, desc: str) -> Optional[np.ndarray]:
    if path is not None and path.is_file():
        return np.load(path)
    if required:
        raise FileNotFoundError(
            f"Required {desc} file not found: {path if path is not None else '<work_dir unset>'}"
        )
    return None


def select_feeds(
    train_split: SplitStore,
    feed_set: str,
    work_dir: Union[str, Path] = "",
    user_fold: str = "",
    max_feeds: int = 0,
    seed: int = 1,
) -> np.ndarray:
    """Select sorted train feed indices for ``feed_set`` with optional user-fold & cap.

    Supported ``feed_set`` values:
      - ``"full"`` / ``"synthetic"``: all ``train_split.n`` feeds (matches ``TRAIN_FEEDS_FULL`` / Contract #1).
      - ``"d5"`` / ``"d5s1"``: feeds with ``day_off >= 5`` (minus / union ``train_s1_feeds.npy``).
      - ``"dev"`` / ``"devs1"``: feeds with ``day_off >= 11`` (minus / union ``train_s1_feeds.npy``).
      - ``"rfull"`` / ``"rdev"`` / ``"rdevs1"`` / ``"rd5s1"`` / ``"devs1r"``: randomized feed subsets
        using ``train_rand_feeds.npy`` (and ``train_s1_feeds.npy``).
    """
    if feed_set not in VALID_FEED_SETS:
        raise SchemaError(f"Unknown feed_set={feed_set!r}; expected one of {VALID_FEED_SETS}")

    wdir = Path(work_dir) if str(work_dir).strip() else None
    s1_path = (wdir / "train_s1_feeds.npy") if wdir is not None else None
    rnd_path = (wdir / "train_rand_feeds.npy") if wdir is not None else None

    needs_rand = feed_set in ("rfull", "rdev", "rdevs1", "rd5s1", "devs1r")
    needs_s1_strict = feed_set in ("d5s1", "devs1", "rdevs1", "rd5s1", "devs1r")

    if feed_set in ("full", "synthetic"):
        feeds = np.arange(train_split.n, dtype=np.int64)
    else:
        days = train_split.day_off()
        held_raw = _load_optional_npy(s1_path, required=needs_s1_strict, desc="train_s1_feeds.npy")
        held = np.asarray(held_raw, dtype=np.int64) if held_raw is not None else np.zeros(0, dtype=np.int64)
        hm = np.zeros(train_split.n, dtype=bool)
        if len(held) > 0:
            if int(held.min()) < 0 or int(held.max()) >= train_split.n:
                raise ContractViolationError(
                    f"train_s1_feeds indices [{int(held.min())}, {int(held.max())}] out of range [0, {train_split.n})"
                )
            hm[held] = True

        if needs_rand:
            rnd_raw = _load_optional_npy(rnd_path, required=True, desc="train_rand_feeds.npy")
            rnd = np.asarray(rnd_raw, dtype=bool)
            if len(rnd) != train_split.n:
                raise ContractViolationError(
                    f"train_rand_feeds.npy length {len(rnd)} != train_split.n ({train_split.n})"
                )
            late = days >= 11
            if feed_set == "rfull":
                m = rnd & (~hm)
            elif feed_set == "rdev":
                m = rnd & late & (~hm)
            elif feed_set == "rdevs1":
                m = rnd & (late | hm)
            elif feed_set == "rd5s1":
                m = rnd & ((days >= 5) | hm)
            elif feed_set == "devs1r":
                r5 = rnd & ((days >= 5) | hm)
                m = r5 | late | hm
            else:
                raise SchemaError(f"Unhandled randomized feed_set={feed_set!r}")
            feeds = np.flatnonzero(m).astype(np.int64)
        elif feed_set == "dev":
            f = np.flatnonzero(days >= 11).astype(np.int64)
            feeds = np.setdiff1d(f, held)
        elif feed_set == "devs1":
            f = np.flatnonzero(days >= 11).astype(np.int64)
            feeds = np.union1d(f, held)
        elif feed_set == "d5":
            f = np.flatnonzero(days >= 5).astype(np.int64)
            feeds = np.setdiff1d(f, held)
        elif feed_set == "d5s1":
            f = np.flatnonzero(days >= 5).astype(np.int64)
            feeds = np.union1d(f, held)
        else:
            raise SchemaError(f"Unhandled feed_set={feed_set!r}")

    if user_fold and str(user_fold).strip():
        fmask = user_fold_mask(train_split, user_fold)
        feeds = feeds[fmask[feeds]]

    if max_feeds > 0 and len(feeds) > max_feeds:
        rng = np.random.default_rng(int(seed))
        feeds = np.sort(rng.choice(feeds, size=int(max_feeds), replace=False)).astype(np.int64)
    else:
        feeds = np.sort(feeds).astype(np.int64)

    return feeds


__all__ = [
    "FOLD_HASH_SALT",
    "SplitStore",
    "day_off_from_ts",
    "compute_clean_val_mask",
    "compute_train_maxpos",
    "compute_eff_uid",
    "user_fold_q4",
    "user_fold_bucket",
    "user_fold_mask",
    "select_feeds",
]
