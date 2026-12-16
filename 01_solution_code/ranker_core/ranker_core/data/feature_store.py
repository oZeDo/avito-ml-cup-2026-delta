"""Explicit-regime causal feature block store and row-aligned extra feature store.

Eliminates substring-based regime guessing, validates column schemas strictly
(catching stale ``"f5v2_stay"`` typos and missing ``prv_drop_cols`` immediately),
checks row counts across ALL active blocks and ALL lags, and verifies ``symcand``
head-1MiB SHA-256 fingerprints on demand.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.config import CausalConfig, ExperimentConfig, ExtraFeatureConfig
from ..core.provenance import head1m_sha16
from ..core.types import (
    BASE_CORE_BLOCKS,
    BD_ALWAYS_15,
    CAUS_206,
    CAUS_DROP_DEFAULT,
    PRV_DROP_COLS_DEFAULT,
    ContractViolationError,
    SchemaError,
    SplitName,
)
from .split import SplitStore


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


def default_regime_roots(causal_root: Union[str, Path], lag: str = "5") -> Dict[str, str]:
    """Build standard explicit regime directory mapping from a causal cache root.

    Note: ``PrealGAP`` is intentionally NOT aliased to ``inval/val``; it must be
    assembled explicitly via ``build_preal_gap_view`` (inval + gap14 + val_sym).
    """
    root = Path(causal_root)
    return {
        "train": (root / f"train_lag{lag}").as_posix(),
        "L": (root / "val").as_posix(),
        "G": (root / "gap14" / "val").as_posix(),
        "P": (root / "inval" / "val").as_posix(),
        "PrealOLD": (root / "inval" / "val").as_posix(),
        "test": (root / "test").as_posix(),
    }


def _infer_owner_block(col_name: str) -> Optional[str]:
    if col_name.startswith("f5v2_"):
        return "f5v2"
    if col_name.startswith(("f5", "f4n_", "fa_")):
        return "f5r"
    if col_name.startswith("tm_"):
        return "tm_c"
    if col_name.startswith("uk_"):
        return "uk_c"
    if col_name.startswith("oc_"):
        return "oc_c"
    if col_name.startswith(("it_", "ih_", "up_", "lab_stale", "u_known")):
        return "fs_c"
    return None


class CausalSplitView:
    """Opened read-only causal block view for one split/regime (with optional multi-lag sets)."""

    def __init__(
        self,
        *,
        split: str,
        regime: str,
        blocks: Tuple[str, ...],
        lags: Tuple[str, ...],
        lag_sets: List[List[Tuple[np.ndarray, np.ndarray]]],
        feed_mask: np.ndarray,
        feed_offsets: np.ndarray,
        caus_dim: int,
        symcand_sha: Optional[str] = None,
    ) -> None:
        self.split = split
        self.regime = regime
        self.blocks = blocks
        self.lags = lags
        self.lag_sets = lag_sets
        self.feed_mask = feed_mask
        self.feed_offsets = feed_offsets
        self.caus_dim = int(caus_dim)
        self.symcand_sha = symcand_sha

    @property
    def n_lags(self) -> int:
        return len(self.lag_sets)

    def gather(
        self,
        fid: np.ndarray,
        cidx: np.ndarray,
        off: np.ndarray,
        lag_pick: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Gather ``[B, M, caus_dim]`` float32 causal features with synchronized per-feed lag choice.

        Uncovered feeds (``~feed_mask[fid]``) are filled with ``NaN``.
        """
        fid_i = np.asarray(fid, dtype=np.int64)
        cidx_i = np.asarray(cidx, dtype=np.int64)
        off_i = np.asarray(off, dtype=np.int64)
        ok = self.feed_mask[fid_i]
        ci = np.where(ok[:, None], cidx_i - off_i[:, None] + self.feed_offsets[fid_i][:, None], 0)

        out = np.concatenate(
            [np.asarray(arr[ci][..., keep], dtype=np.float32) for arr, keep in self.lag_sets[0]],
            axis=-1,
        )
        if len(self.lag_sets) > 1 and lag_pick is not None:
            pick = np.asarray(lag_pick, dtype=np.int64)
            if len(pick) != len(fid_i):
                raise ValueError(f"lag_pick length {len(pick)} != batch size {len(fid_i)}")
            for j in range(1, len(self.lag_sets)):
                sel = pick == j
                if sel.any():
                    out[sel] = np.concatenate(
                        [
                            np.asarray(arr[ci[sel]][..., keep], dtype=np.float32)
                            for arr, keep in self.lag_sets[j]
                        ],
                        axis=-1,
                    )
        if not ok.all():
            out[~ok] = np.nan
        return out

    def close(self) -> None:
        for cs in self.lag_sets:
            for arr, _ in cs:
                _close_memmap(arr)
        self.lag_sets.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "CausalSplitView":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class CausalBlockStore:
    """Schema-validated, explicit-regime causal feature block store.

    Every regime path is resolved explicitly from ``regime_roots`` (no substring
    path guessing). All active block schemas are validated up-front against
    ``prv_drop_cols`` and forbidden stale typos (such as ``"f5v2_stay"``).
    """

    def __init__(
        self,
        regime_roots: Mapping[str, Union[str, Path, Mapping[str, Any]]],
        blocks: Sequence[str] = BASE_CORE_BLOCKS + CAUS_206,
        *,
        drop_cols: Sequence[str] = tuple(sorted(CAUS_DROP_DEFAULT)),
        prv_drop_cols: Sequence[str] = PRV_DROP_COLS_DEFAULT,
        bd_always_cols: Sequence[str] = BD_ALWAYS_15,
        bd_blocks: Sequence[str] = ("f5r", "f5v2"),
        lags: Sequence[str] = ("5",),
        expected_symcand_sha: Optional[str] = None,
        verify_symcand: bool = False,
        strict_drop_cols: bool = False,
        strict_bd_always: bool = False,
        schema_regime: Optional[str] = None,
    ) -> None:
        if not regime_roots:
            raise SchemaError("CausalBlockStore requires non-empty regime_roots mapping")
        norm_roots: Dict[str, Union[str, Dict[str, str]]] = {}
        for k, v in regime_roots.items():
            rk = str(k)
            if isinstance(v, Mapping):
                raw_bdirs = v["block_dirs"] if "block_dirs" in v and isinstance(v["block_dirs"], Mapping) else v
                norm_roots[rk] = {str(bk): Path(bv).as_posix() for bk, bv in raw_bdirs.items()}
            else:
                vp = Path(v)
                if vp.suffix.lower() == ".json" and vp.is_file():
                    with open(vp, "r", encoding="utf-8") as fp:
                        manifest = json.load(fp)
                    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("block_dirs"), Mapping):
                        raise SchemaError(
                            f"Causal regime manifest {vp} for {rk!r} must contain a 'block_dirs' mapping"
                        )
                    norm_roots[rk] = {
                        str(bk): Path(bv).as_posix() for bk, bv in manifest["block_dirs"].items()
                    }
                else:
                    norm_roots[rk] = vp.as_posix()
        self.regime_roots: Dict[str, Union[str, Dict[str, str]]] = norm_roots
        self.blocks: Tuple[str, ...] = tuple(str(b) for b in blocks)
        if not self.blocks:
            raise SchemaError("CausalBlockStore requires at least one block")
        if len(set(self.blocks)) != len(self.blocks):
            raise SchemaError(f"Duplicate blocks in CausalBlockStore: {self.blocks}")

        self.drop_cols: Tuple[str, ...] = tuple(str(c) for c in drop_cols)
        self.prv_drop_cols: Tuple[str, ...] = tuple(str(c) for c in prv_drop_cols)
        self.bd_always_cols: Tuple[str, ...] = tuple(str(c) for c in bd_always_cols)
        self.bd_blocks: Tuple[str, ...] = tuple(str(b) for b in bd_blocks)
        self.lags: Tuple[str, ...] = tuple(str(lg) for lg in lags)
        if not self.lags:
            raise SchemaError("CausalBlockStore requires at least one lag")
        self.expected_symcand_sha: Optional[str] = expected_symcand_sha
        self.verify_symcand: bool = bool(verify_symcand)
        self.strict_drop_cols: bool = bool(strict_drop_cols)
        self.strict_bd_always: bool = bool(strict_bd_always)
        self.schema_regime: Optional[str] = schema_regime

        # Hard ban on stale typo "f5v2_stay" anywhere in column lists.
        for label, cols in (
            ("prv_drop_cols", self.prv_drop_cols),
            ("bd_always_cols", self.bd_always_cols),
            ("drop_cols", self.drop_cols),
        ):
            if "f5v2_stay" in cols:
                raise SchemaError(
                    f"Stale column typo 'f5v2_stay' is strictly forbidden in {label}; "
                    "use ('f5v2_stay_floor', 'f5v2_comb_sgn_nofut', 'f5v2_comb_pd_nofut')."
                )

        self.block_all_names: Dict[str, Tuple[str, ...]] = {}
        self.keep_map: Dict[str, np.ndarray] = {}
        self.block_slices: Dict[str, slice] = {}
        self.kept_col_names: Tuple[str, ...] = ()
        self.caus_dim: int = 0
        self.prv_drop_indices: np.ndarray = np.zeros(0, dtype=np.int64)
        self.bd_always_indices: np.ndarray = np.zeros(0, dtype=np.int64)
        self.bd_block_indices: np.ndarray = np.zeros(0, dtype=np.int64)
        self.symcand_sha: Optional[str] = None

        self._load_and_validate_schema()

    @classmethod
    def from_config(
        cls,
        cfg: ExperimentConfig,
        *,
        verify_symcand: bool = False,
        strict_bd_always: bool = False,
    ) -> "CausalBlockStore":
        """Build a ``CausalBlockStore`` from an ``ExperimentConfig``."""
        reg_roots = dict(cfg.paths.regime_roots)
        if not reg_roots:
            reg_roots = default_regime_roots(cfg.paths.causal_root, lag=cfg.data.lags[0])
        full_blocks: List[str] = list(BASE_CORE_BLOCKS)
        for blk in cfg.causal.blocks:
            if blk not in full_blocks:
                full_blocks.append(blk)
        return cls(
            regime_roots=reg_roots,
            blocks=tuple(full_blocks),
            drop_cols=cfg.causal.drop_cols,
            prv_drop_cols=cfg.causal.prv_drop_cols if cfg.causal.prv_drop > 0.0 else (),
            bd_always_cols=cfg.causal.resolved_bd_always_cols(),
            bd_blocks=cfg.causal.bd_blocks,
            lags=cfg.data.lags,
            expected_symcand_sha=cfg.expected_symcand_sha,
            verify_symcand=verify_symcand,
            strict_bd_always=strict_bd_always,
        )

    def _resolve_train_lag_dir(self, lag: str) -> Path:
        explicit_key = f"train_lag{lag}"
        if explicit_key in self.regime_roots:
            return Path(self.regime_roots[explicit_key])
        if "train" not in self.regime_roots:
            raise KeyError(
                f"No 'train' or {explicit_key!r} key in regime_roots={sorted(self.regime_roots)}"
            )
        base = Path(self.regime_roots["train"])
        if lag == self.lags[0]:
            sub = base / f"train_lag{lag}"
            if sub.is_dir():
                return sub
            return base
        # Secondary lag directory: sibling train_lag{lag} or child train_lag{lag}.
        for cand in (base.parent / f"train_lag{lag}", base / f"train_lag{lag}"):
            if cand.is_dir():
                return cand
        raise FileNotFoundError(
            f"Train lag directory for lag={lag!r} not found under {base} or {base.parent}"
        )

    def _resolve_schema_entry(self) -> Union[Path, Dict[str, str]]:
        order: List[str] = []
        if self.schema_regime is not None:
            if self.schema_regime not in self.regime_roots:
                raise KeyError(
                    f"schema_regime={self.schema_regime!r} not in regime_roots={sorted(self.regime_roots)}"
                )
            order.append(self.schema_regime)
        else:
            for pref in ("train", "L", "G", "P", "PrealOLD", "PrealGAP", "test"):
                if pref in self.regime_roots:
                    order.append(pref)
            for k in self.regime_roots:
                if k not in order:
                    order.append(k)

        for key in order:
            entry = self.regime_roots[key]
            if isinstance(entry, Mapping):
                if entry and all(Path(d).is_dir() for d in entry.values()):
                    return dict(entry)
                continue
            p = self._resolve_train_lag_dir(self.lags[0]) if key == "train" else Path(entry)
            if p.is_dir():
                return p
        raise FileNotFoundError(
            f"None of the configured regime_roots directories exist on disk: {self.regime_roots}"
        )

    def _resolve_schema_dir(self) -> Path:
        entry = self._resolve_schema_entry()
        if isinstance(entry, Mapping):
            first_dir = next(iter(entry.values()))
            return Path(first_dir)
        return entry

    def _load_and_validate_schema(self) -> None:
        schema_entry = self._resolve_schema_entry()
        drop_set = set(self.drop_cols)
        kept_names: List[str] = []
        all_names_union: set[str] = set()
        loaded_blocks_set = set(self.blocks)
        offset = 0

        for blk in self.blocks:
            if isinstance(schema_entry, Mapping):
                if blk not in schema_entry:
                    raise FileNotFoundError(
                        f"Block {blk!r} missing from per-block regime manifest (available={sorted(schema_entry)})"
                    )
                names_path = Path(schema_entry[blk]) / f"{blk}_names.json"
            else:
                names_path = schema_entry / f"{blk}_names.json"
            if not names_path.is_file():
                raise FileNotFoundError(
                    f"Block column schema file missing: {names_path} (block={blk!r})"
                )
            with open(names_path, "r", encoding="utf-8") as fp:
                raw_names = json.load(fp)
            if not isinstance(raw_names, list) or not all(isinstance(n, str) for n in raw_names):
                raise SchemaError(f"Expected list[str] in {names_path}, got {type(raw_names).__name__}")
            self.block_all_names[blk] = tuple(raw_names)
            all_names_union.update(raw_names)

            keep_idx = np.array([i for i, n in enumerate(raw_names) if n not in drop_set], dtype=np.int64)
            self.keep_map[blk] = keep_idx
            blk_kept = [raw_names[i] for i in keep_idx]
            self.block_slices[blk] = slice(offset, offset + len(blk_kept))
            kept_names.extend(blk_kept)
            offset += len(blk_kept)

        self.kept_col_names = tuple(kept_names)
        self.caus_dim = len(self.kept_col_names)
        name_to_kept_idx: Dict[str, int] = {n: i for i, n in enumerate(self.kept_col_names)}

        # Strict validation: EVERY column in prv_drop_cols MUST exist in the union of loaded block names!
        if self.prv_drop_cols:
            missing_prv = [c for c in self.prv_drop_cols if c not in all_names_union]
            if missing_prv:
                raise SchemaError(
                    f"Unknown prv_drop_cols not found in loaded blocks {self.blocks}: {missing_prv}"
                )
            self.prv_drop_indices = np.array(
                sorted({name_to_kept_idx[c] for c in self.prv_drop_cols if c in name_to_kept_idx}),
                dtype=np.int64,
            )

        # Validate bd_always_cols: always reject typos for columns whose owning block is loaded,
        # and require all columns when strict_bd_always=True.
        if self.bd_always_cols:
            missing_bd: List[str] = []
            for c in self.bd_always_cols:
                if c not in all_names_union:
                    owner = _infer_owner_block(c)
                    if self.strict_bd_always or (owner is None) or (owner in loaded_blocks_set):
                        missing_bd.append(c)
            if missing_bd:
                raise SchemaError(
                    f"Unknown bd_always_cols not found in loaded blocks {self.blocks}: {missing_bd}"
                )
            self.bd_always_indices = np.array(
                sorted({name_to_kept_idx[c] for c in self.bd_always_cols if c in name_to_kept_idx}),
                dtype=np.int64,
            )

        if self.strict_drop_cols and self.drop_cols:
            missing_drop = [c for c in self.drop_cols if c not in all_names_union]
            if missing_drop:
                raise SchemaError(
                    f"Unknown drop_cols not found in loaded blocks {self.blocks}: {missing_drop}"
                )

        # Block-dropout column indices across all active blocks present in bd_blocks.
        bd_idx: List[int] = []
        for blk in self.bd_blocks:
            if blk in self.block_slices:
                sl = self.block_slices[blk]
                bd_idx.extend(range(sl.start, sl.stop))
        self.bd_block_indices = np.array(sorted(set(bd_idx)), dtype=np.int64)

        # Optional eager symcand SHA check if train dir is available and verify_symcand=True.
        if self.verify_symcand and "symcand" in loaded_blocks_set and "train" in self.regime_roots:
            tr_dir = self._resolve_train_lag_dir(self.lags[0])
            sc_path = tr_dir / "symcand.npy"
            if sc_path.is_file():
                self._check_symcand_sha(sc_path)

    def _check_symcand_sha(self, symcand_path: Path) -> str:
        sha = head1m_sha16(symcand_path)
        self.symcand_sha = sha
        if os.environ.get("AVITO_SKIP_SYMCAND_SHA", "").strip().lower() in ("1", "true", "yes"):
            return sha
        if self.expected_symcand_sha is not None and sha != self.expected_symcand_sha:
            raise ContractViolationError(
                f"symcand.npy head-1MiB SHA-256 mismatch at {symcand_path}: "
                f"got {sha!r}, expected {self.expected_symcand_sha!r}"
            )
        return sha

    def schema_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable schema metadata for checkpoint provenance and preflight."""
        return {
            "blocks": list(self.blocks),
            "caus_dim": int(self.caus_dim),
            "kept_col_names": list(self.kept_col_names),
            "block_slices": {k: [v.start, v.stop] for k, v in self.block_slices.items()},
            "drop_cols": list(self.drop_cols),
            "prv_drop_cols": list(self.prv_drop_cols),
            "prv_drop_indices": [int(i) for i in self.prv_drop_indices],
            "bd_always_cols": list(self.bd_always_cols),
            "bd_always_indices": [int(i) for i in self.bd_always_indices],
            "bd_blocks": list(self.bd_blocks),
            "bd_block_indices": [int(i) for i in self.bd_block_indices],
            "lags": list(self.lags),
            "symcand_sha": self.symcand_sha,
        }

    def open_split(
        self,
        split: Union[str, SplitName],
        regime: Optional[str] = None,
        split_store: Optional[SplitStore] = None,
    ) -> CausalSplitView:
        """Open read-only memmaps for ``split`` under explicit ``regime``, validating ALL blocks and lags."""
        sp = SplitName(split).value if not isinstance(split, SplitName) else split.value
        if regime is None:
            if sp == "train":
                reg = "train"
            elif sp == "test":
                reg = "test"
            else:
                raise SchemaError(
                    "CausalBlockStore.open_split('val', regime=...) requires an explicit regime "
                    "('L', 'G', 'P', 'PrealOLD', or 'PrealGAP'); silent fallback is forbidden."
                )
        else:
            reg = str(regime)

        if reg == "train":
            active_lags = self.lags
            lag_specs: List[Union[Path, Dict[str, str]]] = [
                self._resolve_train_lag_dir(lg) for lg in active_lags
            ]
        else:
            if reg not in self.regime_roots:
                raise KeyError(
                    f"Regime {reg!r} not configured in regime_roots={sorted(self.regime_roots)}"
                )
            raw_entry = self.regime_roots[reg]
            if isinstance(raw_entry, Mapping):
                missing_blks = [b for b in self.blocks if b not in raw_entry]
                if missing_blks:
                    raise FileNotFoundError(
                        f"Per-block regime {reg!r} missing required blocks {missing_blks} "
                        f"(configured={sorted(raw_entry)})"
                    )
                for b in self.blocks:
                    bd = Path(raw_entry[b])
                    if not bd.is_dir():
                        raise FileNotFoundError(
                            f"Causal directory not found for regime={reg!r}, block={b!r}: {bd}"
                        )
                lag_specs = [dict(raw_entry)]
            else:
                d = Path(raw_entry)
                if not d.is_dir():
                    raise FileNotFoundError(f"Causal regime directory not found for {reg!r}: {d}")
                lag_specs = [d]
            active_lags = ("eval",)

        spec0 = lag_specs[0]
        lag_sets: List[List[Tuple[np.ndarray, np.ndarray]]] = []
        ref_mask: Optional[np.ndarray] = None
        symcand_sha: Optional[str] = None

        def _blk_dir_for(spec: Union[Path, Dict[str, str]], blk: str) -> Path:
            return Path(spec[blk]) if isinstance(spec, Mapping) else spec

        for idx_lg, spec in enumerate(lag_specs):
            if isinstance(spec, Path) and not spec.is_dir():
                raise FileNotFoundError(f"Causal directory not found: {spec}")

            # Resolve feed coverage mask for this lag/view and verify consistency across blocks/lags.
            lg_mask: Optional[np.ndarray] = None
            for blk in self.blocks:
                bd = _blk_dir_for(spec, blk)
                fp = bd / f"{blk}_feeds.npy"
                if not fp.is_file() and idx_lg > 0:
                    fp = _blk_dir_for(spec0, blk) / f"{blk}_feeds.npy"
                if fp.is_file():
                    mk = np.asarray(np.load(fp), dtype=bool)
                    if lg_mask is None:
                        lg_mask = mk
                    elif not np.array_equal(mk, lg_mask):
                        raise ContractViolationError(
                            f"Feed coverage mask mismatch within {bd}: {blk}_feeds.npy differs from earlier block mask"
                        )

            if lg_mask is None:
                if split_store is not None:
                    lg_mask = np.ones(split_store.n, dtype=bool)
                else:
                    raise FileNotFoundError(
                        f"No '{{block}}_feeds.npy' found in {spec} and split_store was not provided"
                    )

            if ref_mask is None:
                ref_mask = lg_mask
            elif not np.array_equal(lg_mask, ref_mask):
                raise ContractViolationError(
                    f"Lag directory {spec} feed mask does not match lag-0 directory {spec0}"
                )

            if split_store is not None:
                if len(lg_mask) != split_store.n:
                    raise ContractViolationError(
                        f"Feed mask length {len(lg_mask)} in {spec} != split_store.n ({split_store.n})"
                    )
                expected_rows: Optional[int] = int(np.where(lg_mask, split_store.M, 0).astype(np.int64).sum())
            else:
                expected_rows = None

            blk_entries: List[Tuple[np.ndarray, np.ndarray]] = []
            for blk in self.blocks:
                p = _blk_dir_for(spec, blk) / f"{blk}.npy"
                if not p.is_file() and idx_lg > 0:
                    p = _blk_dir_for(spec0, blk) / f"{blk}.npy"
                if not p.is_file():
                    raise FileNotFoundError(f"Causal block file missing: {p} (regime={reg!r}, block={blk!r})")

                if self.verify_symcand and blk == "symcand" and sp == "train" and idx_lg == 0:
                    symcand_sha = self._check_symcand_sha(p)

                arr = np.load(p, mmap_mode="r")
                if arr.ndim != 2:
                    _close_memmap(arr)
                    raise ContractViolationError(
                        f"Expected 2D causal block array in {p}, got shape {arr.shape}"
                    )
                exp_cols = len(self.block_all_names[blk])
                if int(arr.shape[1]) != exp_cols:
                    _close_memmap(arr)
                    raise ContractViolationError(
                        f"Column count mismatch in {p}: array has {arr.shape[1]} cols, "
                        f"{blk}_names.json has {exp_cols} cols"
                    )
                if expected_rows is None:
                    expected_rows = int(arr.shape[0])
                elif int(arr.shape[0]) != expected_rows:
                    _close_memmap(arr)
                    raise ContractViolationError(
                        f"Row count mismatch on block {blk!r} in {p}: got {arr.shape[0]:,} rows, "
                        f"expected {expected_rows:,} (sum(M[feed_mask]))!"
                    )
                blk_entries.append((arr, self.keep_map[blk]))

            lag_sets.append(blk_entries)

        assert ref_mask is not None
        if split_store is not None:
            mm = np.where(ref_mask, split_store.M, 0).astype(np.int64)
            feed_offsets = np.concatenate([[0], np.cumsum(mm)[:-1]]) if len(mm) > 0 else np.zeros(0, dtype=np.int64)
        else:
            feed_offsets = np.zeros(len(ref_mask), dtype=np.int64)

        return CausalSplitView(
            split=sp,
            regime=reg,
            blocks=self.blocks,
            lags=active_lags,
            lag_sets=lag_sets,
            feed_mask=ref_mask,
            feed_offsets=feed_offsets,
            caus_dim=self.caus_dim,
            symcand_sha=symcand_sha or self.symcand_sha,
        )

    @staticmethod
    def compute_or_load_stats(
        train_dir: Union[str, Path],
        blocks: Sequence[str],
        keep_map: Mapping[str, np.ndarray],
        out_path: Optional[Union[str, Path]] = None,
        seed: int = 0,
        n_chunks: int = 60,
        chunk_size: int = 20_000,
    ) -> np.ndarray:
        """Compute or load ``(2, caus_dim)`` float32 signed-log1p ``[mu, sd]`` stats (0.05 sd floor)."""
        return compute_or_load_stats(
            train_dir=train_dir,
            blocks=blocks,
            keep_map=keep_map,
            out_path=out_path,
            seed=seed,
            n_chunks=n_chunks,
            chunk_size=chunk_size,
        )


def compute_or_load_stats(
    train_dir: Union[str, Path],
    blocks: Sequence[str],
    keep_map: Mapping[str, np.ndarray],
    out_path: Optional[Union[str, Path]] = None,
    seed: int = 0,
    n_chunks: int = 60,
    chunk_size: int = 20_000,
) -> np.ndarray:
    """Compute or load global signed-log1p normalization stats ``(2, caus_dim)`` float32.

    Matches ``src/caus_stats.py`` exactly: ``sign(x) * log1p(|x|)``, ignoring non-finite values,
    with ``sd = np.maximum(sd, 0.05)``. Handles small/synthetic datasets where ``n <= chunk_size``.
    """
    blocks_t = tuple(blocks)
    caus_dim = int(sum(len(keep_map[bl]) for bl in blocks_t))
    if out_path is not None:
        op = Path(out_path)
        if op.is_file():
            st = np.asarray(np.load(op), dtype=np.float32)
            if st.shape == (2, caus_dim):
                return st
            raise SchemaError(
                f"Cached causal stats at {op} have shape {st.shape}, expected (2, {caus_dim})"
            )

    tdir = Path(train_dir)
    if not blocks_t:
        return np.zeros((2, 0), dtype=np.float32)

    first = np.load(tdir / f"{blocks_t[0]}.npy", mmap_mode="r")
    n = int(first.shape[0])
    _close_memmap(first)
    if n == 0:
        stats = np.stack([np.zeros(caus_dim, dtype=np.float32), np.full(caus_dim, 0.05, dtype=np.float32)])
        if out_path is not None:
            _atomic_save_npy(out_path, stats)
        return stats

    if n <= chunk_size:
        starts = None
    else:
        rng = np.random.default_rng(int(seed))
        starts = np.sort(rng.integers(0, n - chunk_size, size=int(n_chunks)))

    mu_parts: List[np.ndarray] = []
    sd_parts: List[np.ndarray] = []
    for bl in blocks_t:
        arr = np.load(tdir / f"{bl}.npy", mmap_mode="r")
        try:
            k_idx = np.asarray(keep_map[bl], dtype=np.int64)
            if len(k_idx) == 0:
                continue
            if starts is None:
                x = np.asarray(arr[:, k_idx], dtype=np.float32)
            else:
                x = np.concatenate(
                    [np.asarray(arr[s : s + chunk_size], dtype=np.float32) for s in starts],
                    axis=0,
                )[:, k_idx]
        finally:
            _close_memmap(arr)

        bad = ~np.isfinite(x)
        t = np.sign(x) * np.log1p(np.abs(np.where(bad, 0.0, x)))
        t[bad] = np.nan
        with np.errstate(invalid="ignore", divide="ignore"):
            mu_b = np.nanmean(t, axis=0)
            sd_b = np.nanstd(t, axis=0)
        mu_parts.append(np.nan_to_num(mu_b, nan=0.0, posinf=0.0, neginf=0.0))
        sd_parts.append(np.nan_to_num(sd_b, nan=0.0, posinf=0.0, neginf=0.0))

    mu = np.concatenate(mu_parts) if mu_parts else np.zeros(0, dtype=np.float32)
    sd = np.maximum(np.concatenate(sd_parts) if sd_parts else np.zeros(0, dtype=np.float32), 0.05)
    stats = np.stack([mu, sd], axis=0).astype(np.float32)

    if out_path is not None:
        _atomic_save_npy(out_path, stats)
    return stats


class _ExtraSplitHandle:
    """Opened read-only mmap handle for one extra feature matrix (full or compact feed-masked)."""

    def __init__(
        self,
        path: Path,
        *,
        prefix: str,
        split_store: Optional[SplitStore] = None,
        feed_level: bool = False,
    ) -> None:
        self.path = path
        self.arr = np.load(path, mmap_mode="r")
        if self.arr.ndim != 2:
            _close_memmap(self.arr)
            raise ContractViolationError(f"ExtraFeatureStore expected 2D array in {path}, got {self.arr.shape}")
        self.n_rows = int(self.arr.shape[0])
        self.dim = int(self.arr.shape[1])
        self.feed_level = bool(feed_level)
        self.feed_off: Optional[np.ndarray] = None

        if self.feed_level:
            if split_store is not None and self.n_rows != split_store.n:
                _close_memmap(self.arr)
                raise ContractViolationError(
                    f"Feed-level ExtraFeatureStore {path} has {self.n_rows:,} rows != split feed count "
                    f"{split_store.n:,}."
                )
        elif split_store is not None and self.n_rows != split_store.n_cands:
            feeds_path = self._find_feeds_sidecar(path, prefix=prefix)
            if feeds_path is None:
                _close_memmap(self.arr)
                raise ContractViolationError(
                    f"ExtraFeatureStore {path} has {self.n_rows:,} rows != split total "
                    f"{split_store.n_cands:,} rows, and no companion '*_feeds.npy' sidecar was found."
                )
            raw_f = np.load(feeds_path)
            if raw_f.dtype == np.bool_ and len(raw_f) == split_store.n:
                feeds = np.flatnonzero(raw_f).astype(np.int64)
            else:
                feeds = np.asarray(raw_f, dtype=np.int64)
            m_sel = np.asarray(split_store.M[feeds], dtype=np.int64)
            exp_rows = int(m_sel.sum())
            if exp_rows != self.n_rows:
                _close_memmap(self.arr)
                raise ContractViolationError(
                    f"ExtraFeatureStore {path} rows ({self.n_rows:,}) != sum(M[feeds]) ({exp_rows:,}) "
                    f"from {feeds_path}"
                )
            foff = np.full(split_store.n, -1, dtype=np.int64)
            if len(feeds) > 0:
                cs = np.empty(len(feeds), dtype=np.int64)
                cs[0] = 0
                if len(feeds) > 1:
                    np.cumsum(m_sel[:-1], out=cs[1:])
                foff[feeds] = cs
            self.feed_off = foff

    @staticmethod
    def _find_feeds_sidecar(npy_path: Path, prefix: str) -> Optional[Path]:
        stem = npy_path.with_suffix("")
        d = npy_path.parent
        cands = (
            Path(f"{stem}_feeds.npy"),
            d / f"{prefix}_feeds.npy",
            d / "feeds.npy",
        )
        for c in cands:
            if c.is_file():
                return c
        return None

    def gather(
        self,
        fid: np.ndarray,
        cm: np.ndarray,
        rows: np.ndarray,
        *,
        cidx: Optional[np.ndarray] = None,
        off: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return contiguous ``[B, M, K]`` (or ``[B, K]`` when ``feed_level=True``) float32 array."""
        B, M = cm.shape
        if self.feed_level:
            out = np.full((B, self.dim), np.nan, dtype=np.float32)
            fid_arr = np.asarray(fid, dtype=np.int64)
            valid_f = (fid_arr >= 0) & (fid_arr < self.n_rows)
            if valid_f.any():
                out[valid_f] = np.asarray(self.arr[fid_arr[valid_f]], dtype=np.float32)
            return out
        out = np.full((B, M, self.dim), np.nan, dtype=np.float32)
        if self.feed_off is None:
            if rows is not None and len(rows) > 0:
                out[cm] = np.asarray(self.arr[rows], dtype=np.float32)
            return out

        foff = self.feed_off
        arr = self.arr
        for i in range(B):
            f = int(fid[i])
            if 0 <= f < len(foff):
                o = int(foff[f])
                if o >= 0:
                    mi = int(cm[i].sum())
                    if mi > 0:
                        if cidx is not None and off is not None:
                            rel = np.asarray(cidx[i, :mi], dtype=np.int64) - int(off[i])
                            out[i, :mi] = np.asarray(arr[o + rel], dtype=np.float32)
                        else:
                            out[i, :mi] = np.asarray(arr[o : o + mi], dtype=np.float32)
        return out

    def close(self) -> None:
        _close_memmap(self.arr)
        self.arr = None


class ExtraFeatureStore:
    """Explicit-regime row-aligned extra feature store (full or compact feed-masked)."""

    def __init__(self, cfg: ExtraFeatureConfig) -> None:
        self.cfg = cfg
        self.name: str = cfg.name
        self.prefix: str = cfg.prefix
        self.dir_path: Optional[Path] = Path(cfg.dir_path) if cfg.dir_path.strip() else None
        self.regime_paths: Dict[str, str] = dict(cfg.regime_paths)
        self.feed_level: bool = bool(cfg.feed_level)
        self._handles: Dict[Tuple[str, str], _ExtraSplitHandle] = {}
        self._dim: Optional[int] = None

    @property
    def dim(self) -> int:
        if self._dim is not None:
            return self._dim
        # Probe first existing path to discover K dynamically.
        for k, p in self.regime_paths.items():
            fp = Path(p)
            if fp.is_file():
                arr = np.load(fp, mmap_mode="r")
                try:
                    self._dim = int(arr.shape[1])
                    return self._dim
                finally:
                    _close_memmap(arr)
        if self.dir_path is not None and self.dir_path.is_dir():
            for cand in (
                self.dir_path / f"{self.prefix}_train.npy",
                self.dir_path / f"{self.prefix}_train_lag5.npy",
                self.dir_path / f"{self.prefix}_val_G.npy",
                self.dir_path / f"{self.prefix}_val_P.npy",
                self.dir_path / f"{self.prefix}_test.npy",
                self.dir_path / "train.npy",
                self.dir_path / "val_G.npy",
                self.dir_path / "val_P.npy",
                self.dir_path / "test.npy",
            ):
                if cand.is_file():
                    arr = np.load(cand, mmap_mode="r")
                    try:
                        self._dim = int(arr.shape[1])
                        return self._dim
                    finally:
                        _close_memmap(arr)
        raise FileNotFoundError(
            f"ExtraFeatureStore({self.name!r}) could not find any .npy matrix in "
            f"dir_path={self.cfg.dir_path!r} or regime_paths={self.regime_paths}"
        )

    def resolve_path(self, split: str, regime: Optional[str] = None) -> Path:
        """Resolve exact ``.npy`` file for ``(split, regime)``, failing fast if missing."""
        reg = str(regime) if regime is not None else str(split)

        # 1. Explicit regime_paths overrides (never falls back from P to G).
        explicit_keys: List[str] = [reg, f"{split}_{reg}"]
        if split in ("train", "test") and split not in explicit_keys:
            explicit_keys.append(split)
        for k in explicit_keys:
            p = self.regime_paths.get(k, "").strip()
            if p:
                fp = Path(p)
                if not fp.is_file():
                    raise FileNotFoundError(
                        f"ExtraFeatureStore({self.name!r}) explicit path for {k!r} not found: {fp}"
                    )
                return fp

        # 2. Directory candidates matching explicit split/regime (fail-fast, NO P->G leak!).
        d = self.dir_path
        pfx = self.prefix
        cands: List[Path] = []
        if d is not None:
            if split == "train" or reg == "train":
                cands = [
                    d / f"{pfx}_train.npy",
                    d / f"{pfx}_train_lag5.npy",
                    d / "train" / f"{pfx}.npy",
                    d / "train_lag5" / f"{pfx}.npy",
                    d / "train.npy",
                ]
            elif split == "test" or reg == "test":
                cands = [
                    d / f"{pfx}_test.npy",
                    d / "test" / f"{pfx}.npy",
                    d / "test.npy",
                ]
            elif reg == "PrealGAP":
                cands = [
                    d / f"{pfx}_val_PrealGAP.npy",
                    d / f"{pfx}_PrealGAP.npy",
                    d / "val_PrealGAP" / f"{pfx}.npy",
                    d / "val_PrealGAP.npy",
                ]
            elif reg == "PrealOLD":
                cands = [
                    d / f"{pfx}_val_PrealOLD.npy",
                    d / f"{pfx}_PrealOLD.npy",
                    d / "val_PrealOLD" / f"{pfx}.npy",
                    d / "val_PrealOLD.npy",
                    d / f"{pfx}_val_Preal.npy",
                    d / f"{pfx}_Preal.npy",
                ]
            elif reg == "P":
                cands = [
                    d / f"{pfx}_val_P.npy",
                    d / f"{pfx}_P.npy",
                    d / "val_P" / f"{pfx}.npy",
                    d / "val_P.npy",
                ]
            elif reg == "G":
                cands = [
                    d / f"{pfx}_val_G.npy",
                    d / f"{pfx}_G.npy",
                    d / "val_G" / f"{pfx}.npy",
                    d / "val_G.npy",
                ]
            elif reg == "L":
                cands = [
                    d / f"{pfx}_val_L.npy",
                    d / f"{pfx}_L.npy",
                    d / "val_L" / f"{pfx}.npy",
                    d / "val_L.npy",
                ]
            else:
                cands = [
                    d / f"{pfx}_{reg}.npy",
                    d / f"{pfx}_{split}_{reg}.npy",
                ]

        for c in cands:
            if c.is_file():
                return c

        raise FileNotFoundError(
            f"ExtraFeatureStore({self.name!r}) missing matrix for split={split!r}, regime={reg!r} "
            f"(implicit cross-regime fallback is forbidden; declare explicit regime_paths if sharing a past-only file); "
            f"checked {[str(c) for c in cands]}"
        )

    def available_regimes(self) -> List[str]:
        """Return validation/test regimes resolvable without error for this extra feature store."""
        found: List[str] = []
        for reg in ("L", "G", "P", "PrealOLD", "PrealGAP", "test"):
            sp = "test" if reg == "test" else "val"
            try:
                self.resolve_path(split=sp, regime=reg)
                found.append(reg)
            except FileNotFoundError:
                continue
        return found

    def verify_regimes(
        self,
        regimes: Sequence[str],
        *,
        include_train: bool = True,
        include_test: bool = False,
    ) -> Dict[str, Any]:
        """Strictly verify file presence, 2D shape, and consistent width across all requested regimes.

        Raises ``FileNotFoundError`` on any missing regime and ``ContractViolationError`` on
        shape/width mismatches. Explicitly declared ``regime_paths`` aliases (e.g. ``PrealGAP``
        pointing to ``val_PrealOLD.npy`` for past-only features) are permitted and returned in
        ``explicit_aliases`` with a warning log.
        """
        checks: List[Tuple[str, str]] = []
        if include_train:
            checks.append(("train", "train"))
        seen_regs: set[str] = set()
        for r in regimes:
            reg = str(r)
            if reg in seen_regs:
                continue
            seen_regs.add(reg)
            sp = "test" if reg == "test" else "val"
            checks.append((sp, reg))
        if include_test and "test" not in seen_regs:
            checks.append(("test", "test"))

        resolved_paths: Dict[str, str] = {}
        by_resolved: Dict[Path, List[str]] = {}
        expected_dim: Optional[int] = self._dim

        for sp, reg in checks:
            fp = self.resolve_path(split=sp, regime=reg)
            rp = fp.resolve()
            arr = np.load(fp, mmap_mode="r")
            try:
                if arr.ndim != 2:
                    raise ContractViolationError(
                        f"ExtraFeatureStore({self.name!r}) expected 2D array for regime {reg!r} at {fp}, got shape={arr.shape}"
                    )
                dim_here = int(arr.shape[1])
                if expected_dim is None:
                    expected_dim = dim_here
                elif dim_here != expected_dim:
                    raise ContractViolationError(
                        f"ExtraFeatureStore({self.name!r}) width mismatch for regime {reg!r} at {fp}: "
                        f"got {dim_here}, expected {expected_dim}"
                    )
            finally:
                _close_memmap(arr)

            resolved_paths[reg] = rp.as_posix()
            if reg != "train":
                by_resolved.setdefault(rp, []).append(reg)

        if self._dim is None and expected_dim is not None:
            self._dim = expected_dim

        aliases: List[str] = []
        for rp, regs_sharing in by_resolved.items():
            if len(regs_sharing) > 1:
                desc = f"{' == '.join(regs_sharing)} -> {rp.as_posix()}"
                aliases.append(desc)

        if aliases:
            logging.getLogger("ranker_core.data").warning(
                "ExtraFeatureStore(%r) explicit regime path aliases active: %s",
                self.name,
                "; ".join(aliases),
            )

        return {
            "name": self.name,
            "dim": int(expected_dim or 0),
            "resolved": resolved_paths,
            "explicit_aliases": aliases,
        }

    def open_split(
        self,
        split: str,
        regime: Optional[str] = None,
        split_store: Optional[SplitStore] = None,
    ) -> _ExtraSplitHandle:
        reg = str(regime) if regime is not None else str(split)
        key = (str(split), reg)
        if key in self._handles:
            return self._handles[key]
        path = self.resolve_path(split=str(split), regime=reg)
        handle = _ExtraSplitHandle(
            path,
            prefix=self.prefix,
            split_store=split_store,
            feed_level=self.feed_level,
        )
        if self._dim is None:
            self._dim = handle.dim
        elif handle.dim != self._dim:
            handle.close()
            raise ContractViolationError(
                f"ExtraFeatureStore({self.name!r}) dim mismatch for {key}: got {handle.dim}, expected {self._dim}"
            )
        self._handles[key] = handle
        return handle

    def gather_batch(
        self,
        split: str,
        regime: Optional[str],
        fid: np.ndarray,
        cm: np.ndarray,
        rows: np.ndarray,
        *,
        split_store: Optional[SplitStore] = None,
        cidx: Optional[np.ndarray] = None,
        off: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Gather ``[B, M, K]`` float32 extra features for one batch."""
        handle = self.open_split(split=split, regime=regime, split_store=split_store)
        return handle.gather(fid=fid, cm=cm, rows=rows, cidx=cidx, off=off)

    def close(self) -> None:
        for h in self._handles.values():
            h.close()
        self._handles.clear()


__all__ = [
    "default_regime_roots",
    "CausalSplitView",
    "CausalBlockStore",
    "compute_or_load_stats",
    "ExtraFeatureStore",
]
