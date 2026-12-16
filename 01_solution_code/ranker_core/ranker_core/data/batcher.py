"""Length-bucketed batching, compact GPU/CPU embedding tables, picklable FeedDataset, and BatchTransfer.

Supports:
  - Length-bucketed mega-chunk packing (``B * max(M) <= cells``, ``B <= max_b``).
  - Compact embedding tables on both ``"cpu"`` and ``"cuda"``.
  - Synchronized multi-lag sampling (one lag index per feed applied consistently across all causal blocks).
  - Windows ``spawn``-safe multiprocessing with optional NumPy-pipe transport (``np_batch=True``).
  - Clean structured batch transfer including behavioral manifolds, extra features, and distillation teacher logits.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..core.types import ContractViolationError
from .beh_store import MultiBehRouter
from .feature_store import CausalBlockStore, CausalSplitView, ExtraFeatureStore
from .split import SplitStore, compute_train_maxpos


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


def _close_memmap(arr: Any) -> None:
    if isinstance(arr, np.memmap):
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass


class LengthBucketBatcher:
    """Length-bucketed feed batcher: sorts by ``M`` inside random mega-chunks so ``B * max(M) <= cells``."""

    def __init__(
        self,
        M: np.ndarray,
        feed_ids: np.ndarray,
        cells: int,
        shuffle: bool,
        seed: int = 0,
        max_b: int = 1024,
        chunk: int = 60_000,
    ) -> None:
        self.M = np.asarray(M, dtype=np.int64)
        self.feed_ids = np.asarray(feed_ids, dtype=np.int64)
        self.cells = int(cells)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.max_b = int(max_b)
        self.chunk = int(chunk)
        self._batches: List[np.ndarray] = self.build(self.seed)

    def build(self, seed: Optional[int] = None) -> List[np.ndarray]:
        """Build (or rebuild with a new epoch seed) the list of feed-id batches."""
        if len(self.feed_ids) == 0:
            return []
        m_sel = self.M[self.feed_ids]
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        if self.shuffle:
            perm = rng.permutation(len(self.feed_ids))
            parts = [
                perm[a : a + self.chunk][np.argsort(m_sel[perm[a : a + self.chunk]], kind="stable")]
                for a in range(0, len(perm), self.chunk)
            ]
            order = np.concatenate(parts)
        else:
            order = np.argsort(m_sel, kind="stable")

        out: List[np.ndarray] = []
        i = 0
        n = len(order)
        while i < n:
            j = i
            mx = 0
            while j < n and (j - i) < self.max_b:
                mx2 = max(mx, int(m_sel[order[j]]))
                if (j - i + 1) * mx2 > self.cells and j > i:
                    break
                mx = mx2
                j += 1
            out.append(self.feed_ids[order[i:j]])
            i = j

        if self.shuffle and len(out) > 1:
            out = [out[int(k)] for k in rng.permutation(len(out))]
        self._batches = out
        return out

    @property
    def batches(self) -> List[np.ndarray]:
        return self._batches

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, idx: int) -> np.ndarray:
        return self._batches[idx]

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter(self._batches)


def compute_used_emb(
    train_split: SplitStore,
    feed_ids: np.ndarray,
    cache_path: Optional[Union[str, Path]] = None,
) -> np.ndarray:
    """Return sorted unique non-negative embedding row indices referenced by ``feed_ids``."""
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.is_file():
            return np.asarray(np.load(cp), dtype=np.int64)

    n_emb = int(train_split.emb().shape[0])
    mask = np.zeros(n_emb, dtype=bool)
    fm = np.zeros(train_split.n, dtype=bool)
    fids = np.asarray(feed_ids, dtype=np.int64)
    if len(fids) > 0:
        fm[fids] = True

    chunk_rows = 50_000_000
    for col_name, lengths in (("c_emb", train_split.M), ("h_emb", train_split.H)):
        arr = train_split.col(col_name)
        row_mask = np.repeat(fm, lengths)
        for a in range(0, len(arr), chunk_rows):
            b = min(len(arr), a + chunk_rows)
            x = np.asarray(arr[a:b])[row_mask[a:b]]
            valid = x[x >= 0]
            if len(valid) > 0:
                mask[valid] = True
        del row_mask

    used = np.flatnonzero(mask).astype(np.int64)
    if cache_path is not None:
        _atomic_save_npy(cache_path, used)
    return used


class GpuEmbeddingTable:
    """int8 item-embedding table resident on ``"cpu"`` or ``"cuda"``; optionally compacted to ``used_indices``."""

    def __init__(
        self,
        split_store: SplitStore,
        device: Union[str, torch.device] = "cuda",
        used_indices: Optional[np.ndarray] = None,
        chunk_rows: int = 4_000_000,
    ) -> None:
        self.device = torch.device(device)
        em = split_store.emb()
        n_total, dim = int(em.shape[0]), int(em.shape[1])
        self.n_total = n_total
        self.dim = dim
        self.remap: Optional[torch.Tensor] = None

        if used_indices is None:
            self.E = torch.empty((n_total, dim), dtype=torch.int8, device=self.device)
            for a in range(0, n_total, chunk_rows):
                b = min(n_total, a + chunk_rows)
                self.E[a:b] = torch.from_numpy(np.array(em[a:b], copy=True)).to(self.device)
        else:
            used = np.unique(np.asarray(used_indices, dtype=np.int64))
            if len(used) > 0 and (int(used[0]) < 0 or int(used[-1]) >= n_total):
                raise ContractViolationError(
                    f"used_indices range [{int(used[0])}, {int(used[-1])}] out of bounds [0, {n_total})"
                )
            self.remap = torch.full((n_total,), -1, dtype=torch.int32, device=self.device)
            if len(used) > 0:
                self.remap[torch.from_numpy(used).to(self.device)] = torch.arange(
                    len(used), dtype=torch.int32, device=self.device
                )
            self.E = torch.empty((len(used), dim), dtype=torch.int8, device=self.device)
            for a in range(0, n_total, chunk_rows):
                b = min(n_total, a + chunk_rows)
                lo, hi = np.searchsorted(used, [a, b])
                if hi > lo:
                    chunk_np = np.array(em[a:b], copy=True)
                    self.E[lo:hi] = torch.from_numpy(chunk_np[used[lo:hi] - a]).to(self.device)

    @property
    def n_rows(self) -> int:
        return int(self.E.shape[0])

    @torch.no_grad()
    def lookup(
        self,
        emb_idx: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Lookup int8 embeddings -> ``(vec_float32 [..., dim], ok_bool [...])``."""
        idx = emb_idx.long()
        if self.remap is not None:
            in_bounds = (idx >= 0) & (idx < self.n_total)
            remapped = self.remap[idx.clamp(0, max(self.n_total - 1, 0))].long()
            idx = torch.where(in_bounds, remapped, torch.full_like(idx, -1))
        ok = mask.bool() & (idx >= 0) & (idx < self.n_rows)
        if self.n_rows == 0:
            vec = torch.zeros((*idx.shape, self.dim), dtype=torch.float32, device=self.device)
            return vec, ok
        vec = self.E[idx.clamp(min=0, max=self.n_rows - 1)].float() * ok.unsqueeze(-1)
        return vec, ok


class FeedDataset(Dataset):
    """Picklable feed batch builder & PyTorch Dataset with synchronized multi-lag causal support."""

    def __init__(
        self,
        split_store: SplitStore,
        *,
        causal_store: Optional[CausalBlockStore] = None,
        regime: Optional[str] = None,
        hist_max: int = 256,
        sub_p: float = 0.0,
        sub_mode: int = 2,
        sub_exp: float = 0.7,
        sub_min: int = 60,
        work_dir: Union[str, Path] = "",
        teacher_path: Union[str, Path] = "",
        maxpos_path: Optional[Union[str, Path]] = None,
        val_M: Optional[np.ndarray] = None,
        batches: Optional[Sequence[np.ndarray]] = None,
        seed: int = 0,
        as_np: bool = False,
        allow_all_rf1: bool = False,
    ) -> None:
        self.cache_dir: str = str(split_store.cache_dir)
        self.raw_dir: str = str(split_store.raw_dir)
        self.split_name: str = split_store.split_name
        self.causal_store: Optional[CausalBlockStore] = causal_store
        self.regime: Optional[str] = regime
        self.hist_max: int = int(hist_max)
        self.sub_p: float = float(sub_p)
        self.sub_mode: int = int(sub_mode)
        self.sub_exp: float = float(sub_exp)
        self.sub_min: int = int(sub_min)
        self.work_dir: str = str(work_dir) if str(work_dir).strip() else ""
        self.teacher_path: str = str(teacher_path) if str(teacher_path).strip() else ""
        self.maxpos_path: Optional[str] = str(maxpos_path) if maxpos_path is not None else None
        self.val_M: Optional[np.ndarray] = np.asarray(val_M, dtype=np.int64) if val_M is not None else None
        self.batches: Optional[List[np.ndarray]] = (
            [np.asarray(b, dtype=np.int64) for b in batches] if batches is not None else None
        )
        self.seed: int = int(seed)
        self.as_np: bool = bool(as_np)
        self.allow_all_rf1: bool = bool(allow_all_rf1)

        # Transient lazily opened handles (stripped on pickle for Windows spawn workers).
        self._split: Optional[SplitStore] = None
        self._cols: Optional[Dict[str, Any]] = None
        self._caus_view: Optional[CausalSplitView] = None
        self._teacher_mm: Optional[np.ndarray] = None

    def __getstate__(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["_split"] = None
        d["_cols"] = None
        d["_caus_view"] = None
        d["_teacher_mm"] = None
        return d

    def open(self) -> "FeedDataset":
        if self._split is not None:
            return self
        sp = SplitStore(self.cache_dir, self.raw_dir, self.split_name)
        self._split = sp
        lean = self.split_name == "train"
        load_fn = (lambda k: sp.col(k)) if lean else (lambda k: np.array(sp.col(k), copy=True))

        cols: Dict[str, Any] = {
            k: load_fn(k)
            for k in ("c_emb", "h_emb", "c_item", "h_item", "c_cat", "h_cat", "h_et", "h_es", "user_emb", "c_f")
        }
        cols["tgt"] = load_fn("c_target") if sp.has_col("c_target") else None
        cols["pos"] = load_fn("c_pos") if sp.has_col("c_pos") else None
        cols["ts"] = load_fn("ts") if sp.has_col("ts") else None
        cols["hour"] = sp.hour_msk()
        cols["day"] = sp.day_off()

        if cols["ts"] is not None and len(cols["ts"]) > 0:
            ts_arr = np.asarray(cols["ts"], dtype=np.int64)
            reg_str = str(self.regime) if self.regime is not None else self.split_name
            if self.split_name in ("train", "test") or reg_str in ("P", "PrealOLD", "PrealGAP"):
                t_end = int(ts_arr.max())
            else:
                # Val L / G: closing horizon is test snapshot end (fallback: val_max + 120h).
                t_end = int(ts_arr.max()) + 120 * 3600
                te_dir = Path(self.cache_dir) / "test"
                if te_dir.is_dir():
                    te_sp = None
                    try:
                        te_sp = SplitStore(self.cache_dir, self.raw_dir, "test")
                        if te_sp.has_col("ts") and te_sp.n > 0:
                            t_end = int(np.asarray(te_sp.col("ts"), dtype=np.int64).max())
                    finally:
                        if te_sp is not None:
                            te_sp.close()
            cols["horizon_h"] = np.maximum(
                (float(t_end) - ts_arr.astype(np.float64)) / 3600.0, 0.0
            ).astype(np.float32)
        else:
            cols["horizon_h"] = None

        if self.split_name == "train":
            if sp.has_col("rf"):
                rf = np.asarray(sp.col("rf"), dtype=bool)
                if len(rf) != sp.n:
                    raise ContractViolationError(
                        f"Split 'rf' length {len(rf)} != train split feeds {sp.n}"
                    )
                cols["rf"] = rf
            elif self.work_dir and (Path(self.work_dir) / "train_rand_feeds.npy").is_file():
                rf_path = Path(self.work_dir) / "train_rand_feeds.npy"
                raw_rf = np.load(rf_path)
                if raw_rf.dtype == np.bool_:
                    if len(raw_rf) != sp.n:
                        raise ContractViolationError(
                            f"train_rand_feeds.npy length {len(raw_rf)} != train split feeds {sp.n}"
                        )
                    cols["rf"] = raw_rf.astype(bool, copy=False)
                else:
                    idx = np.asarray(raw_rf, dtype=np.int64)
                    if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= sp.n):
                        raise ContractViolationError(
                            f"train_rand_feeds.npy indices out of bounds [0, {sp.n}): "
                            f"min={int(idx.min())}, max={int(idx.max())}"
                        )
                    rf_mask = np.zeros(sp.n, dtype=bool)
                    rf_mask[idx] = True
                    cols["rf"] = rf_mask
            elif self.allow_all_rf1:
                cols["rf"] = np.ones(sp.n, dtype=bool)
            else:
                raise FileNotFoundError(
                    f"Train FeedDataset requires train_rand_feeds.npy in work_dir={self.work_dir!r} "
                    "(or split 'rf' column); silent fallback to all rf==1 is forbidden. "
                    "Pass allow_all_rf1=True only for synthetic/smoke tests."
                )
        else:
            cols["rf"] = np.ones(sp.n, dtype=bool)

        if cols["pos"] is not None:
            mp_cache = Path(self.maxpos_path) if self.maxpos_path else (
                Path(self.work_dir) / "train_maxpos.npy" if self.work_dir else None
            )
            cols["maxpos"] = compute_train_maxpos(sp, cache_path=mp_cache)

        if self.teacher_path:
            tp = Path(self.teacher_path)
            if not tp.is_file():
                raise FileNotFoundError(f"Teacher logits file not found: {tp}")
            self._teacher_mm = np.load(tp, mmap_mode="r")
            if len(self._teacher_mm) != sp.n_cands:
                raise ContractViolationError(
                    f"Teacher logits length {len(self._teacher_mm):,} != split n_cands {sp.n_cands:,}"
                )

        if self.causal_store is not None:
            self._caus_view = self.causal_store.open_split(
                self.split_name,
                regime=self.regime,
                split_store=sp,
            )

        self._cols = cols
        return self

    def close(self) -> None:
        if self._caus_view is not None:
            self._caus_view.close()
            self._caus_view = None
        _close_memmap(self._teacher_mm)
        self._teacher_mm = None
        if self._split is not None:
            self._split.close()
            self._split = None
        self._cols = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def cpu_batch(self, fid: np.ndarray, seed: int = 0) -> Dict[str, torch.Tensor]:
        """Assemble one padded CPU batch dict of torch.Tensors for feed indices ``fid``."""
        self.open()
        assert self._split is not None and self._cols is not None
        sp = self._split
        c = self._cols
        fid_s = np.sort(np.asarray(fid, dtype=np.int64))
        M = sp.M[fid_s].astype(np.int64)
        H = np.minimum(sp.H[fid_s].astype(np.int64), self.hist_max)
        mH = max(int(H.max()), 1) if len(H) > 0 else 1
        off = sp.c_off[fid_s]

        if self.sub_p > 0.0 and c["pos"] is not None and c["tgt"] is not None:
            rng = np.random.default_rng(int(seed))
            lists: List[np.ndarray] = []
            for m_val, a0_val in zip(M, off):
                m = int(m_val)
                a0 = int(a0_val)
                if self.sub_mode == 3:
                    if m > 12 and rng.random() < self.sub_p:
                        yy = np.asarray(c["tgt"][a0 : a0 + m])
                        ps = np.flatnonzero(yy == 1)
                        ng = np.flatnonzero(yy == 0)
                        if len(ps) > 2:
                            ps = rng.choice(ps, 2, replace=False)
                        kn = min(max(int(rng.integers(5, 13)) - len(ps), 3), len(ng))
                        if kn > 0:
                            lists.append(a0 + np.sort(np.concatenate([ps, rng.choice(ng, kn, replace=False)])))
                            continue
                    lists.append(np.arange(a0, a0 + m, dtype=np.int64))
                    continue

                if m > self.sub_min and rng.random() < self.sub_p:
                    if self.sub_mode == 2 or self.val_M is None or len(self.val_M) == 0:
                        lo_k = min(20, max(5, self.sub_min))
                        hi_k = min(m, 140)
                        k = int(rng.integers(lo_k, hi_k + 1)) if hi_k >= lo_k else m
                    else:
                        k = max(5, int(round(m * int(self.val_M[rng.integers(len(self.val_M))]) / 300.0)))
                    yy = np.asarray(c["tgt"][a0 : a0 + m]) if k < m else None
                    if k < m and yy is not None and (yy == 0).any():
                        ps = np.flatnonzero(yy == 1)
                        ng = np.flatnonzero(yy == 0)
                        kn = min(max(k - len(ps), 4), len(ng))
                        if self.sub_mode == 2 and self.sub_exp > 0.0:
                            w = (np.asarray(c["pos"][a0 : a0 + m])[ng].astype(np.float64) + 20.0) ** self.sub_exp
                            key = np.log(w) + rng.gumbel(size=len(ng))
                            sel = ng[np.argpartition(-key, kn - 1)[:kn]]
                        else:
                            sel = rng.choice(ng, kn, replace=False)
                        lists.append(a0 + np.sort(np.concatenate([ps, sel])))
                        continue
                lists.append(np.arange(a0, a0 + m, dtype=np.int64))

            M = np.array([len(lst) for lst in lists], dtype=np.int64)
            mM = max(int(M.max()), 1)
            cm = np.arange(mM)[None, :] < M[:, None]
            cidx = np.repeat(off[:, None], mM, axis=1)
            cidx[cm] = np.concatenate(lists)
        else:
            mM = max(int(M.max()), 1) if len(M) > 0 else 1
            ar = np.arange(mM, dtype=np.int64)[None, :]
            cm = ar < M[:, None]
            cidx = np.where(cm, off[:, None] + ar, np.minimum(off[:, None], max(sp.n_cands - 1, 0)))

        arh = np.arange(mH, dtype=np.int64)[None, :]
        hm = arh < H[:, None]
        h_len = max(len(c["h_emb"]), 1)
        hidx = np.where(hm, sp.h_off[fid_s][:, None] + arh, np.minimum(sp.h_off[fid_s][:, None], h_len - 1))

        if len(c["h_emb"]) > 0:
            he = c["h_emb"][hidx]
            hi = c["h_item"][hidx]
            hc = c["h_cat"][hidx]
            et = c["h_et"][hidx]
            es = c["h_es"][hidx]
        else:
            he = np.full((len(fid_s), mH), -1, dtype=np.int32)
            hi = np.full((len(fid_s), mH), -1, dtype=np.int32)
            hc = np.zeros((len(fid_s), mH), dtype=np.int8)
            et = np.zeros((len(fid_s), mH), dtype=np.int8)
            es = np.zeros((len(fid_s), mH), dtype=np.int8)

        b: Dict[str, np.ndarray] = {
            "cm": cm,
            "hm": hm,
            "ce": c["c_emb"][cidx],
            "he": he,
            "ci": c["c_item"][cidx],
            "hi": hi,
            "cc": c["c_cat"][cidx],
            "hc": hc,
            "et": et,
            "es": es,
            "f": np.asarray(c["c_f"][cidx], dtype=np.float32),
            "U": np.asarray(c["user_emb"][fid_s]),
            "hour": c["hour"][fid_s],
            "day": c["day"][fid_s],
            "rf": c["rf"][fid_s],
            "rows": cidx[cm].astype(np.int64),
            "fid": fid_s,
            "_cidx": cidx.astype(np.int64),
            "_off": off.astype(np.int64),
        }

        if c.get("ts") is not None:
            b["ts"] = np.asarray(c["ts"][fid_s], dtype=np.int64)
        if c.get("horizon_h") is not None:
            b["horizon_h"] = np.asarray(c["horizon_h"][fid_s], dtype=np.float32)

        if self._caus_view is not None:
            lag_pick: Optional[np.ndarray] = None
            if self._caus_view.n_lags > 1:
                lag_pick = np.random.default_rng(int(seed) + 7919).integers(
                    0, self._caus_view.n_lags, size=len(fid_s)
                )
            b["ca"] = self._caus_view.gather(fid_s, cidx, off, lag_pick=lag_pick)

        if c["tgt"] is not None:
            b["y"] = c["tgt"][cidx]

        if self._teacher_mm is not None:
            tz = np.asarray(self._teacher_mm[cidx], dtype=np.float32)
            tz = np.where(cm, tz, np.nan).astype(np.float32)
            b["tz"] = tz

        if c["pos"] is not None:
            p = np.asarray(c["pos"][cidx], dtype=np.int64)
            p[~cm] = -1
            b["pos"] = np.clip(p, 0, 300).astype(np.int16)
            b["last"] = (p == c["maxpos"][fid_s][:, None].astype(np.int64)) & cm

        return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items()}

    def __len__(self) -> int:
        if self.batches is None:
            raise TypeError("FeedDataset has no batches bound; pass batches=... or use make_loader(feeds, batches).")
        return len(self.batches)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.batches is None:
            raise TypeError("FeedDataset has no batches bound; pass batches=... or use make_loader(feeds, batches).")
        b = self.cpu_batch(self.batches[idx], seed=self.seed * 1_000_003 + int(idx))
        return {k: v.numpy() for k, v in b.items()} if self.as_np else b


class _BatchDataset(Dataset):
    def __init__(self, feeds: FeedDataset, batches: Sequence[np.ndarray], seed: int = 0, as_np: bool = False) -> None:
        self.feeds = feeds
        self.batches = list(batches)
        self.seed = int(seed)
        self.as_np = bool(as_np)

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        b = self.feeds.cpu_batch(self.batches[idx], seed=self.seed * 1_000_003 + int(idx))
        return {k: v.numpy() for k, v in b.items()} if self.as_np else b


def _identity_collate(x: Any) -> Any:
    return x


class _NpLoader:
    """Wraps a DataLoader whose workers emit numpy-array dicts (for small ``/dev/shm`` containers)."""

    def __init__(self, dl: DataLoader) -> None:
        self.dl = dl

    def __len__(self) -> int:
        return len(self.dl)

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        for batch in self.dl:
            yield {k: torch.from_numpy(v) for k, v in batch.items()}


def make_loader(
    feeds: FeedDataset,
    batches: Union[LengthBucketBatcher, Sequence[np.ndarray]],
    seed: int = 0,
    workers: int = 0,
    np_batch: bool = False,
    *,
    prefetch_factor: int = 4,
    pin_memory: Optional[bool] = None,
) -> Union[DataLoader, _NpLoader]:
    """Create a Windows-spawn-safe DataLoader yielding CPU batch dicts."""
    batch_list = batches.batches if isinstance(batches, LengthBucketBatcher) else list(batches)
    use_pin = bool(torch.cuda.is_available()) if pin_memory is None else bool(pin_memory)
    if workers <= 0:
        ds = _BatchDataset(feeds, batch_list, seed=seed, as_np=False)
        return DataLoader(ds, batch_size=None, shuffle=False, num_workers=0, pin_memory=use_pin)
    if np_batch:
        ds = _BatchDataset(feeds, batch_list, seed=seed, as_np=True)
        dl = DataLoader(
            ds,
            batch_size=None,
            shuffle=False,
            num_workers=int(workers),
            pin_memory=False,
            prefetch_factor=int(prefetch_factor),
            multiprocessing_context="spawn",
            collate_fn=_identity_collate,
        )
        return _NpLoader(dl)
    ds = _BatchDataset(feeds, batch_list, seed=seed, as_np=False)
    return DataLoader(
        ds,
        batch_size=None,
        shuffle=False,
        num_workers=int(workers),
        pin_memory=use_pin,
        prefetch_factor=int(prefetch_factor),
        multiprocessing_context="spawn",
    )


def _split_from_regime(regime: str) -> str:
    if regime == "train":
        return "train"
    if regime == "test":
        return "test"
    return "val"


@torch.no_grad()
def to_device(
    batch: Dict[str, torch.Tensor],
    emb_table: GpuEmbeddingTable,
    beh_router: Optional[MultiBehRouter] = None,
    extra_stores: Sequence[ExtraFeatureStore] = (),
    teacher_mm: Optional[np.ndarray] = None,
    regime: str = "train",
    device: Union[str, torch.device] = "cuda",
    *,
    split_store: Optional[SplitStore] = None,
) -> Dict[str, Any]:
    """Transfer one CPU batch to ``device`` and assemble the canonical model batch dictionary.

    Always produces keys:
      ``cm, hm, c_ok, h_ok, C, H, U, cc, hc, et, es, f, hour, rf, day, ci, hi, rows, fid``
    Plus optional keys:
      ``y, pos, last, ca, beh, extra_feats, tz``.
    """
    dev = torch.device(device)
    non_blocking = dev.type == "cuda"

    # Extract CPU numpy views for main-process lookups before moving tensors to GPU.
    cm_cpu = batch["cm"]
    hm_cpu = batch["hm"]
    ci_cpu = batch["ci"]
    hi_cpu = batch["hi"]
    fid_cpu = batch["fid"]
    rows_cpu = batch["rows"]
    day_cpu = batch["day"]
    cidx_cpu = batch.get("_cidx")
    off_cpu = batch.get("_off")

    cm = cm_cpu.to(dev, non_blocking=non_blocking).bool()
    hm = hm_cpu.to(dev, non_blocking=non_blocking).bool()
    ce = batch["ce"].to(dev, non_blocking=non_blocking)
    he = batch["he"].to(dev, non_blocking=non_blocking)

    C, c_ok = emb_table.lookup(ce, cm)
    H, h_ok = emb_table.lookup(he, hm)

    out: Dict[str, Any] = {
        "cm": cm,
        "hm": hm,
        "c_ok": c_ok,
        "h_ok": h_ok,
        "C": C,
        "H": H,
        "U": batch["U"].to(dev, non_blocking=non_blocking).float(),
        "cc": batch["cc"].to(dev, non_blocking=non_blocking).long() * cm.long(),
        "hc": batch["hc"].to(dev, non_blocking=non_blocking).long() * hm.long(),
        "et": batch["et"].to(dev, non_blocking=non_blocking).long().clamp(0, 15) * hm.long(),
        "es": batch["es"].to(dev, non_blocking=non_blocking).long().clamp(0, 31) * hm.long(),
        "f": batch["f"].to(dev, non_blocking=non_blocking).float(),
        "hour": batch["hour"].to(dev, non_blocking=non_blocking).float(),
        "rf": batch["rf"].to(dev, non_blocking=non_blocking).bool(),
        "day": day_cpu.to(dev, non_blocking=non_blocking).long(),
        "ci": ci_cpu.to(dev, non_blocking=non_blocking).long(),
        "hi": hi_cpu.to(dev, non_blocking=non_blocking).long(),
        "rows": rows_cpu.to(dev, non_blocking=non_blocking).long(),
        "fid": fid_cpu.to(dev, non_blocking=non_blocking).long(),
    }

    if "y" in batch:
        out["y"] = batch["y"].to(dev, non_blocking=non_blocking).float() * cm.float()
    if "pos" in batch:
        out["pos"] = batch["pos"].to(dev, non_blocking=non_blocking).long()
    if "last" in batch:
        out["last"] = batch["last"].to(dev, non_blocking=non_blocking).long()
    if "ca" in batch:
        out["ca"] = batch["ca"].to(dev, non_blocking=non_blocking).float()
    if "ts" in batch:
        out["ts"] = batch["ts"].to(dev, non_blocking=non_blocking).long()
    if "horizon_h" in batch:
        out["horizon_h"] = batch["horizon_h"].to(dev, non_blocking=non_blocking).float()

    # Behavioral manifolds (0..N)
    if beh_router is not None and len(beh_router) > 0:
        out["beh"] = beh_router.lookup_batch(
            c_items=ci_cpu,
            cm=cm_cpu,
            h_items=hi_cpu,
            hm=hm_cpu,
            regime=regime,
            days=day_cpu if regime == "train" else None,
            device=dev,
        )

    # Extra row-aligned feature stores
    if extra_stores:
        split_name = _split_from_regime(regime)
        fid_np = fid_cpu.numpy()
        cm_np = cm_cpu.numpy().astype(np.bool_)
        rows_np = rows_cpu.numpy()
        cidx_np = cidx_cpu.numpy() if cidx_cpu is not None else None
        off_np = off_cpu.numpy() if off_cpu is not None else None
        extra_dict: Dict[str, torch.Tensor] = {}
        for store in extra_stores:
            arr = store.gather_batch(
                split=split_name,
                regime=regime,
                fid=fid_np,
                cm=cm_np,
                rows=rows_np,
                split_store=split_store,
                cidx=cidx_np,
                off=off_np,
            )
            extra_dict[store.name] = torch.from_numpy(np.ascontiguousarray(arr)).to(dev, non_blocking=non_blocking)
        out["extra_feats"] = extra_dict

    # Distillation teacher logits
    if "tz" in batch:
        out["tz"] = batch["tz"].to(dev, non_blocking=non_blocking).float()
    elif teacher_mm is not None:
        cm_np = cm_cpu.numpy().astype(np.bool_)
        if cidx_cpu is not None:
            tz_np = np.asarray(teacher_mm[cidx_cpu.numpy()], dtype=np.float32)
            tz_np = np.where(cm_np, tz_np, np.nan).astype(np.float32)
        else:
            tz_np = np.full(cm_np.shape, np.nan, dtype=np.float32)
            rows_np = rows_cpu.numpy()
            if len(rows_np) > 0:
                tz_np[cm_np] = np.asarray(teacher_mm[rows_np], dtype=np.float32)
        out["tz"] = torch.from_numpy(np.ascontiguousarray(tz_np)).to(dev, non_blocking=non_blocking)

    return out


class BatchTransfer:
    """Reusable callable wrapper around ``to_device`` with bound embedding/beh/extra/teacher stores."""

    def __init__(
        self,
        emb_table: GpuEmbeddingTable,
        beh_router: Optional[MultiBehRouter] = None,
        extra_stores: Sequence[ExtraFeatureStore] = (),
        teacher_mm: Optional[np.ndarray] = None,
        regime: str = "train",
        device: Union[str, torch.device] = "cuda",
        *,
        split_store: Optional[SplitStore] = None,
    ) -> None:
        self.emb_table = emb_table
        self.beh_router = beh_router
        self.extra_stores = tuple(extra_stores)
        self.teacher_mm = teacher_mm
        self.regime = str(regime)
        self.device = torch.device(device)
        self.split_store = split_store

    def __call__(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        regime: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Dict[str, Any]:
        return to_device(
            batch=batch,
            emb_table=self.emb_table,
            beh_router=self.beh_router,
            extra_stores=self.extra_stores,
            teacher_mm=self.teacher_mm,
            regime=self.regime if regime is None else str(regime),
            device=self.device if device is None else device,
            split_store=self.split_store,
        )


__all__ = [
    "LengthBucketBatcher",
    "compute_used_emb",
    "GpuEmbeddingTable",
    "FeedDataset",
    "make_loader",
    "to_device",
    "BatchTransfer",
]
