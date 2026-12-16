"""Declarative multi-regime ensemble assembly with strict fail-fast & nested cross-day calibration.

Guarantees:
  - Strict fail-fast file verification: raises ``FileNotFoundError`` upfront if ANY
    configured validation regime OR ``test`` member file is missing (never skips ``test``).
  - Per-stream within-feed centering, optional in-feed rank-Gaussianization, per-stream
    ``invT`` calibration fitted strictly on clean feeds of ``calibration_regime`` (``G``)
    and applied identically across all regimes and ``test``.
  - Optional ``delta_transfers`` and ``preserve_first`` (anchor top-1 preservation).
  - Primary headline reported via ``nested_auto`` (out-of-day cross-validated calibration:
    fit ``invT`` on ``d0`` -> eval on ``d2``, fit on ``d2`` -> eval on ``d0``), eliminating
    in-sample selection optimism.
  - Synchronized val + test ``.npy`` outputs + JSON manifest containing full SHA-256 hashes
    of every member file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime as _dt
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import norm

from ..core.metrics import (
    FeedMetricContext,
    fit_cal_nll,
    ndcg_per_feed,
    psi_ks_1d,
    summarize_predictions,
)
from ..core.provenance import atomic_write_json, sha256_file
from ..core.types import SchemaError, VALID_REGIMES
from .signed_gate import _resolve_day_masks

PathSpec = Union[str, Tuple[str, ...]]


def _coerce_path_spec(raw: Any, label: str) -> PathSpec:
    if isinstance(raw, (str, Path)):
        s = str(raw).strip()
        if not s:
            raise SchemaError(f"{label} path cannot be empty")
        return s
    if isinstance(raw, (list, tuple)) and len(raw) > 0:
        out: List[str] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, (str, Path)) or not str(item).strip():
                raise SchemaError(f"{label}[{idx}] must be a non-empty path string")
            out.append(str(item).strip())
        return tuple(out)
    raise SchemaError(
        f"{label} must be a path string or non-empty list of paths, got {type(raw).__name__}"
    )


def _iter_path_spec(spec: PathSpec) -> Tuple[str, ...]:
    if isinstance(spec, str):
        return (spec,)
    return tuple(spec)


def _resolve_path(p: str, work_dir: Optional[Path]) -> Path:
    path = Path(p)
    if path.is_absolute() or work_dir is None:
        return path
    return work_dir / path


def _atomic_save_npy(path: Path, arr: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp.npy"
    try:
        np.save(tmp, arr)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return path


def _infeed_center(scores: np.ndarray, c_off: np.ndarray) -> np.ndarray:
    """Zero-mean center scores within each feed in float64."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_feeds = len(c_off) - 1
    if n_feeds == 0 or s.size == 0:
        return s.copy()
    m = np.diff(c_off).astype(np.int64)
    starts = c_off[:-1]
    means = np.add.reduceat(s, starts) / np.maximum(m, 1)
    return s - np.repeat(means, m)


def _infeed_rank_gaussian(scores: np.ndarray, c_off: np.ndarray) -> np.ndarray:
    """In-feed rank-Gaussian transform ``Phi^{-1}((rank + 0.5) / M)`` in float64."""
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_feeds = len(c_off) - 1
    if n_feeds == 0 or s.size == 0:
        return s.copy()
    m = np.diff(c_off).astype(np.int64)
    feed_of_row = np.repeat(np.arange(n_feeds, dtype=np.int64), m)
    # Ascending sort within each feed so larger scores get larger quantiles.
    order = np.lexsort((s, feed_of_row))
    ranks_in_sorted = np.arange(s.size, dtype=np.int64) - np.repeat(c_off[:-1], m)
    ranks = np.empty(s.size, dtype=np.float64)
    ranks[order] = ranks_in_sorted.astype(np.float64)
    m_row = np.repeat(m.astype(np.float64), m)
    u = np.clip((ranks + 0.5) / np.maximum(m_row, 1.0), 1e-6, 1.0 - 1e-6)
    return norm.ppf(u).astype(np.float64)


def _preserve_first_top1_detailed(
    blended: np.ndarray,
    anchor: np.ndarray,
    c_off: np.ndarray,
    eps: float = 1e-4,
    *,
    margin_tau: float = 0.0,
    min_h: int = 0,
    H: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Ensure every feed's top-1 matches ``anchor`` unless I-15 margin protection unlocks it.

    When ``margin_tau <= 0.0`` this is 100% bit-exact identical to strict top-1 preservation.
    When ``margin_tau > 0.0``, a feed's top-1 is allowed to switch from ``anchor``'s top-1
    ``i0`` to ``blended``'s top-1 ``i1`` IFF ``(H[f] >= min_h if min_h > 0 else True)`` AND
    ``(blended[i1] - blended[i0]) > margin_tau``; otherwise ``i0`` is nudged above ``i1``.
    """
    out = np.asarray(blended, dtype=np.float64).ravel().copy()
    anc = np.asarray(anchor, dtype=np.float64).ravel()
    n_feeds = len(c_off) - 1
    tau = float(margin_tau)
    mh = int(min_h)
    h_arr: Optional[np.ndarray] = None
    if tau > 0.0 and mh > 0:
        if H is None:
            raise ValueError(
                f"H (feed history length) is required when margin_protect_tau={tau} > 0 "
                f"and margin_protect_min_h={mh} > 0"
            )
        h_arr = np.asarray(H, dtype=np.int64).ravel()
        if h_arr.shape != (n_feeds,):
            raise ValueError(f"H shape {h_arr.shape} != expected ({n_feeds},)")
    elif H is not None:
        h_arr = np.asarray(H, dtype=np.int64).ravel()
        if h_arr.shape != (n_feeds,):
            raise ValueError(f"H shape {h_arr.shape} != expected ({n_feeds},)")

    n_nudged = 0
    n_swapped = 0
    n_h_zero_swaps = 0
    swapped_mask = np.zeros(n_feeds, dtype=bool)
    for f in range(n_feeds):
        a, b = int(c_off[f]), int(c_off[f + 1])
        if b - a <= 1:
            continue
        anc_top = a + int(np.argmax(anc[a:b]))
        cur_seg = out[a:b]
        cur_top = a + int(np.argmax(cur_seg))
        if cur_top != anc_top:
            allow_swap = False
            if tau > 0.0:
                h_ok = True if mh <= 0 else (int(h_arr[f]) >= mh)
                margin = float(cur_seg[cur_top - a] - cur_seg[anc_top - a])
                if h_ok and (margin > tau):
                    allow_swap = True
            if allow_swap:
                n_swapped += 1
                swapped_mask[f] = True
                if h_arr is not None and int(h_arr[f]) == 0:
                    n_h_zero_swaps += 1
            else:
                out[anc_top] = float(cur_seg[cur_top - a]) + eps
                n_nudged += 1
        else:
            # Guard against exact tie with second-best item.
            top_val = out[anc_top]
            local_idx = anc_top - a
            other_max = -np.inf
            if local_idx > 0:
                other_max = max(other_max, float(cur_seg[:local_idx].max()))
            if local_idx + 1 < (b - a):
                other_max = max(other_max, float(cur_seg[local_idx + 1 :].max()))
            if other_max >= top_val:
                out[anc_top] = other_max + eps
                n_nudged += 1
    stats = {
        "n_nudged": int(n_nudged),
        "n_swapped": int(n_swapped),
        "n_feeds": int(n_feeds),
        "top1_swap_rate": float(n_swapped / max(n_feeds, 1)),
        "n_h_zero_swaps": int(n_h_zero_swaps),
        "swapped_mask": swapped_mask,
    }
    return out, stats


def _preserve_first_top1(
    blended: np.ndarray,
    anchor: np.ndarray,
    c_off: np.ndarray,
    eps: float = 1e-4,
    *,
    margin_tau: float = 0.0,
    min_h: int = 0,
    H: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Ensure every feed's top-1 item matches ``anchor``'s top-1 item (or I-15 gated)."""
    out, stats = _preserve_first_top1_detailed(
        blended,
        anchor,
        c_off,
        eps=eps,
        margin_tau=margin_tau,
        min_h=min_h,
        H=H,
    )
    return out, int(stats["n_nudged"])


@dataclass
class StreamSpec:
    """One named ensemble stream (single file or family-equal list of member files)."""

    name: str
    weight: float
    paths: Dict[str, PathSpec]
    calibrate: bool = True
    inv_t: Optional[float] = None
    rank_gaussian: bool = False
    center: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SchemaError(f"StreamSpec.name must be non-empty str, got {self.name!r}")
        if not isinstance(self.weight, (int, float)) or isinstance(self.weight, bool):
            raise SchemaError(f"StreamSpec[{self.name}].weight must be numeric")
        self.weight = float(self.weight)
        if not np.isfinite(self.weight) or self.weight < 0.0:
            raise SchemaError(f"StreamSpec[{self.name}].weight must be finite >= 0, got {self.weight}")
        if not isinstance(self.paths, Mapping) or not self.paths:
            raise SchemaError(f"StreamSpec[{self.name}].paths must be a non-empty mapping")
        cleaned: Dict[str, PathSpec] = {}
        for reg, raw_spec in self.paths.items():
            cleaned[str(reg)] = _coerce_path_spec(raw_spec, f"streams[{self.name}].paths[{reg}]")
        self.paths = cleaned
        self.calibrate = bool(self.calibrate)
        if self.inv_t is not None:
            self.inv_t = float(self.inv_t)
            if not np.isfinite(self.inv_t) or self.inv_t <= 0.0:
                raise SchemaError(f"StreamSpec[{self.name}].inv_t must be > 0, got {self.inv_t}")
        self.rank_gaussian = bool(self.rank_gaussian)
        self.center = bool(self.center)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StreamSpec":
        if not isinstance(data, Mapping):
            raise SchemaError(f"StreamSpec expects dict, got {type(data).__name__}")
        paths_raw = data.get("paths")
        if paths_raw is None:
            # Allow flat regime keys directly on the stream dict (e.g. "G", "P", "test").
            paths_raw = {}
            for k in list(VALID_REGIMES) + ["val"]:
                if k in data and data[k] is not None:
                    reg_key = "L" if k == "val" else k
                    paths_raw[reg_key] = data[k]
        return cls(
            name=str(data["name"]),
            weight=float(data.get("weight", 1.0)),
            paths=paths_raw,
            calibrate=bool(data.get("calibrate", True)),
            inv_t=data.get("inv_t", data.get("invT")),
            rank_gaussian=bool(data.get("rank_gaussian", False)),
            center=bool(data.get("center", True)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "weight": self.weight,
            "paths": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in self.paths.items()
            },
            "calibrate": self.calibrate,
            "inv_t": self.inv_t,
            "rank_gaussian": self.rank_gaussian,
            "center": self.center,
        }


@dataclass
class DeltaTransferSpec:
    """Declarative residual transfer ``alpha * (cand - invT_base * base)``."""

    name: str
    alpha: float
    cand_paths: Dict[str, PathSpec]
    base_paths: Dict[str, PathSpec]
    calibrate_base: bool = True
    anon_zero: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SchemaError(f"DeltaTransferSpec.name must be non-empty str, got {self.name!r}")
        self.alpha = float(self.alpha)
        if not np.isfinite(self.alpha):
            raise SchemaError(f"DeltaTransferSpec[{self.name}].alpha must be finite")
        self.cand_paths = {
            str(k): _coerce_path_spec(v, f"delta_transfers[{self.name}].cand_paths[{k}]")
            for k, v in self.cand_paths.items()
        }
        self.base_paths = {
            str(k): _coerce_path_spec(v, f"delta_transfers[{self.name}].base_paths[{k}]")
            for k, v in self.base_paths.items()
        }
        self.calibrate_base = bool(self.calibrate_base)
        self.anon_zero = bool(self.anon_zero)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DeltaTransferSpec":
        return cls(
            name=str(data["name"]),
            alpha=float(data.get("alpha", 1.0)),
            cand_paths=data["cand_paths"],
            base_paths=data["base_paths"],
            calibrate_base=bool(data.get("calibrate_base", True)),
            anon_zero=bool(data.get("anon_zero", False)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "alpha": self.alpha,
            "cand_paths": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in self.cand_paths.items()
            },
            "base_paths": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in self.base_paths.items()
            },
            "calibrate_base": self.calibrate_base,
            "anon_zero": self.anon_zero,
        }


@dataclass
class EnsembleRecipe:
    """Declarative JSON recipe for synchronized multi-regime + test ensemble assembly."""

    name: str
    streams: Tuple[StreamSpec, ...]
    regimes: Tuple[str, ...] = ("L", "G", "P", "PrealOLD")
    delta_transfers: Tuple[DeltaTransferSpec, ...] = ()
    calibration_regime: str = "G"
    rank_gaussian: bool = False
    preserve_first: bool = False
    margin_protect_tau: float = 0.0
    margin_protect_min_h: int = 0
    work_dir: str = ""
    require_test: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SchemaError(f"EnsembleRecipe.name must be non-empty str, got {self.name!r}")
        if not self.streams:
            raise SchemaError("EnsembleRecipe must define at least one stream")
        self.streams = tuple(
            s if isinstance(s, StreamSpec) else StreamSpec.from_dict(s) for s in self.streams
        )
        names = [s.name for s in self.streams]
        if len(set(names)) != len(names):
            raise SchemaError(f"Duplicate stream names in EnsembleRecipe: {names}")
        if sum(s.weight for s in self.streams) <= 0.0:
            raise SchemaError("Sum of stream weights must be strictly positive")

        self.regimes = tuple(str(r) for r in self.regimes)
        if not self.regimes:
            raise SchemaError("EnsembleRecipe.regimes must be non-empty")
        bad_regs = [r for r in self.regimes if r not in VALID_REGIMES or r == "test"]
        if bad_regs:
            raise SchemaError(
                f"EnsembleRecipe.regimes must be validation regimes from {VALID_REGIMES} "
                f"(excluding 'test'); got invalid {bad_regs}"
            )
        if self.calibration_regime not in self.regimes:
            raise SchemaError(
                f"calibration_regime={self.calibration_regime!r} must be in regimes={self.regimes}"
            )
        self.delta_transfers = tuple(
            d if isinstance(d, DeltaTransferSpec) else DeltaTransferSpec.from_dict(d)
            for d in self.delta_transfers
        )
        self.rank_gaussian = bool(self.rank_gaussian)
        self.preserve_first = bool(self.preserve_first)
        if isinstance(self.margin_protect_tau, bool) or not isinstance(
            self.margin_protect_tau, (int, float)
        ):
            raise SchemaError(
                f"EnsembleRecipe.margin_protect_tau must be numeric, got {self.margin_protect_tau!r}"
            )
        self.margin_protect_tau = float(self.margin_protect_tau)
        if not np.isfinite(self.margin_protect_tau) or self.margin_protect_tau < 0.0:
            raise SchemaError(
                f"EnsembleRecipe.margin_protect_tau must be finite >= 0.0, got {self.margin_protect_tau}"
            )
        if isinstance(self.margin_protect_min_h, bool) or not isinstance(
            self.margin_protect_min_h, (int, np.integer)
        ):
            raise SchemaError(
                f"EnsembleRecipe.margin_protect_min_h must be int >= 0, got {self.margin_protect_min_h!r}"
            )
        self.margin_protect_min_h = int(self.margin_protect_min_h)
        if self.margin_protect_min_h < 0:
            raise SchemaError(
                f"EnsembleRecipe.margin_protect_min_h must be >= 0, got {self.margin_protect_min_h}"
            )
        self.work_dir = str(self.work_dir)
        self.require_test = bool(self.require_test)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EnsembleRecipe":
        if not isinstance(data, Mapping):
            raise SchemaError(f"EnsembleRecipe expects dict, got {type(data).__name__}")
        return cls(
            name=str(data["name"]),
            streams=tuple(StreamSpec.from_dict(s) for s in data["streams"]),
            regimes=tuple(data.get("regimes", ("L", "G", "P", "PrealOLD"))),
            delta_transfers=tuple(
                DeltaTransferSpec.from_dict(d) for d in data.get("delta_transfers", ())
            ),
            calibration_regime=str(data.get("calibration_regime", "G")),
            rank_gaussian=bool(data.get("rank_gaussian", False)),
            preserve_first=bool(data.get("preserve_first", False)),
            margin_protect_tau=float(data.get("margin_protect_tau", 0.0)),
            margin_protect_min_h=int(data.get("margin_protect_min_h", 0)),
            work_dir=str(data.get("work_dir", "")),
            require_test=bool(data.get("require_test", True)),
        )

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "EnsembleRecipe":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Ensemble recipe file not found: {p}")
        with open(p, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "regimes": list(self.regimes),
            "calibration_regime": self.calibration_regime,
            "rank_gaussian": self.rank_gaussian,
            "preserve_first": self.preserve_first,
            "margin_protect_tau": self.margin_protect_tau,
            "margin_protect_min_h": self.margin_protect_min_h,
            "work_dir": self.work_dir,
            "require_test": self.require_test,
            "streams": [s.to_dict() for s in self.streams],
            "delta_transfers": [d.to_dict() for d in self.delta_transfers],
        }

    def to_json(self, path: Optional[Union[str, Path]] = None) -> str:
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        if path is not None:
            atomic_write_json(path, self.to_dict())
        return text


class OfficialEnsembleAssembler:
    """Fail-fast multi-regime ensemble assembler with nested cross-day calibration."""

    def __init__(
        self,
        recipe: EnsembleRecipe,
        *,
        work_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.recipe = recipe
        if work_dir is not None:
            self.work_dir: Optional[Path] = Path(work_dir)
        elif recipe.work_dir:
            self.work_dir = Path(recipe.work_dir)
        else:
            self.work_dir = None

    def _required_splits(self) -> Tuple[str, ...]:
        splits = list(self.recipe.regimes)
        if self.recipe.require_test:
            splits.append("test")
        return tuple(splits)

    def validate_files(self) -> Dict[str, str]:
        """Strictly verify every required val regime and test file exists on disk.

        Raises:
            FileNotFoundError: Immediately if ANY required regime key or member file
                is missing (never skips ``test`` silently!).

        Returns:
            Mapping ``{resolved_posix_path: full_sha256}`` for all member files.
        """
        splits = self._required_splits()
        missing: List[str] = []
        unique_files: List[Path] = []
        seen: set[Path] = set()

        def _check_spec_map(
            owner: str, spec_map: Mapping[str, PathSpec]
        ) -> None:
            for sp in splits:
                if sp not in spec_map:
                    missing.append(f"{owner}: missing regime key {sp!r}")
                    continue
                for raw_p in _iter_path_spec(spec_map[sp]):
                    resolved = _resolve_path(raw_p, self.work_dir)
                    if not resolved.is_file():
                        missing.append(f"{owner}[{sp}]: missing file {resolved}")
                    else:
                        rp = resolved.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            unique_files.append(rp)

        for stream in self.recipe.streams:
            _check_spec_map(f"stream:{stream.name}", stream.paths)

        for dt in self.recipe.delta_transfers:
            _check_spec_map(f"delta_transfer:{dt.name}.cand", dt.cand_paths)
            _check_spec_map(f"delta_transfer:{dt.name}.base", dt.base_paths)

        if missing:
            raise FileNotFoundError(
                f"EnsembleRecipe {self.recipe.name!r} failed strict file validation "
                f"({len(missing)} missing entries; zero silent skips allowed):\n  - "
                + "\n  - ".join(missing)
            )

        return {p.as_posix(): sha256_file(p) for p in unique_files}

    def _load_path_spec_members(
        self,
        spec: PathSpec,
        expected_len: Optional[int],
        label: str,
    ) -> List[np.ndarray]:
        """Load each individual ``.npy`` member of a ``PathSpec`` as a validated 1D float64 array."""
        arrays: List[np.ndarray] = []
        for raw_p in _iter_path_spec(spec):
            fp = _resolve_path(raw_p, self.work_dir)
            if not fp.is_file():
                raise FileNotFoundError(f"Missing prediction file for {label}: {fp}")
            arr = np.load(fp, mmap_mode="r")
            arr_1d = np.asarray(arr[:, 0] if arr.ndim == 2 else arr, dtype=np.float64).ravel()
            if not np.isfinite(arr_1d).all():
                raise ValueError(f"Non-finite values in prediction file {fp} ({label})")
            if expected_len is not None and arr_1d.size != expected_len:
                raise ValueError(
                    f"Length mismatch in {fp} ({label}): got {arr_1d.size}, expected {expected_len}"
                )
            arrays.append(arr_1d.copy())
        return arrays

    def _load_path_spec(
        self,
        spec: PathSpec,
        expected_len: Optional[int],
        label: str,
    ) -> np.ndarray:
        """Load one ``.npy`` file or family-equal average of a list of ``.npy`` files."""
        arrays = self._load_path_spec_members(spec, expected_len, label)
        if len(arrays) == 1:
            return arrays[0]
        return np.mean(arrays, axis=0, dtype=np.float64)

    def _preprocess_stream_array(
        self,
        arr: np.ndarray,
        stream: StreamSpec,
        c_off: Optional[np.ndarray],
    ) -> np.ndarray:
        out = arr
        use_rg = stream.rank_gaussian or self.recipe.rank_gaussian
        if use_rg:
            if c_off is None:
                raise ValueError(
                    f"c_off is required for rank_gaussian transform on stream {stream.name!r}"
                )
            out = _infeed_rank_gaussian(out, c_off)
        elif stream.center and c_off is not None:
            out = _infeed_center(out, c_off)
        return out

    def _fit_calibration_params(
        self,
        stream_raw: Mapping[str, Mapping[str, List[np.ndarray]]],
        dt_cand_raw: Mapping[str, Mapping[str, np.ndarray]],
        dt_base_raw: Mapping[str, Mapping[str, np.ndarray]],
        val_ctx: FeedMetricContext,
        fit_mask: np.ndarray,
    ) -> Tuple[Dict[str, Union[float, List[float]]], Dict[str, float]]:
        cal_reg = self.recipe.calibration_regime
        stream_inv_t: Dict[str, Union[float, List[float]]] = {}
        for stream in self.recipe.streams:
            members = stream_raw[stream.name][cal_reg]
            if len(members) == 1:
                if stream.inv_t is not None:
                    stream_inv_t[stream.name] = float(stream.inv_t)
                elif stream.calibrate:
                    inv_t, _ = fit_cal_nll(
                        members[0],
                        val_ctx.y,
                        val_ctx.c_off,
                        fit_mask,
                        ctx=val_ctx,
                    )
                    stream_inv_t[stream.name] = float(inv_t)
                else:
                    stream_inv_t[stream.name] = 1.0
            else:
                # Calibrate EACH individual seed BEFORE equal-averaging across seeds!
                per_member_inv_t: List[float] = []
                for mem_arr in members:
                    if stream.inv_t is not None:
                        per_member_inv_t.append(float(stream.inv_t))
                    elif stream.calibrate:
                        inv_t, _ = fit_cal_nll(
                            mem_arr,
                            val_ctx.y,
                            val_ctx.c_off,
                            fit_mask,
                            ctx=val_ctx,
                        )
                        per_member_inv_t.append(float(inv_t))
                    else:
                        per_member_inv_t.append(1.0)
                stream_inv_t[stream.name] = per_member_inv_t

        dt_base_inv_t: Dict[str, float] = {}
        for dt in self.recipe.delta_transfers:
            if dt.calibrate_base:
                inv_t, _ = fit_cal_nll(
                    dt_base_raw[dt.name][cal_reg],
                    val_ctx.y,
                    val_ctx.c_off,
                    fit_mask,
                    ctx=val_ctx,
                )
                dt_base_inv_t[dt.name] = float(inv_t)
            else:
                dt_base_inv_t[dt.name] = 1.0
        return stream_inv_t, dt_base_inv_t

    def _blend_split(
        self,
        split: str,
        stream_raw: Mapping[str, Mapping[str, List[np.ndarray]]],
        dt_cand_raw: Mapping[str, Mapping[str, np.ndarray]],
        dt_base_raw: Mapping[str, Mapping[str, np.ndarray]],
        stream_inv_t: Mapping[str, Union[float, List[float]]],
        dt_base_inv_t: Mapping[str, float],
        *,
        c_off: Optional[np.ndarray],
        anon_row_mask: Optional[np.ndarray] = None,
        H: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        w_sum = sum(s.weight for s in self.recipe.streams)
        first_stream_name = self.recipe.streams[0].name
        n_rows = stream_raw[first_stream_name][split][0].size
        blended = np.zeros(n_rows, dtype=np.float64)
        first_calibrated: Optional[np.ndarray] = None

        for stream in self.recipe.streams:
            w = stream.weight / w_sum
            members = stream_raw[stream.name][split]
            inv_spec = stream_inv_t[stream.name]
            if len(members) == 1:
                inv_val = float(inv_spec[0] if isinstance(inv_spec, list) else inv_spec)
                contrib = inv_val * members[0]
            else:
                inv_list = inv_spec if isinstance(inv_spec, list) else [float(inv_spec)] * len(members)
                contrib = np.zeros(n_rows, dtype=np.float64)
                inv_k = 1.0 / float(len(members))
                for mem_arr, mem_inv in zip(members, inv_list):
                    contrib += (inv_k * float(mem_inv)) * mem_arr
            if stream.name == first_stream_name:
                first_calibrated = contrib
            blended += w * contrib

        for dt in self.recipe.delta_transfers:
            delta = dt_cand_raw[dt.name][split] - (
                dt_base_inv_t[dt.name] * dt_base_raw[dt.name][split]
            )
            if dt.anon_zero and anon_row_mask is not None and split != "test":
                delta = delta.copy()
                delta[anon_row_mask] = 0.0
            blended += dt.alpha * delta

        pf_stats: Dict[str, Any] = {
            "n_nudged": 0,
            "n_swapped": 0,
            "n_feeds": int(len(c_off) - 1) if c_off is not None else 0,
            "top1_swap_rate": 0.0,
            "n_h_zero_swaps": 0,
            "swapped_mask": None,
        }
        if self.recipe.preserve_first:
            if c_off is None:
                raise ValueError(
                    f"c_off is required for preserve_first on split {split!r}"
                )
            assert first_calibrated is not None
            blended, pf_stats = _preserve_first_top1_detailed(
                blended,
                first_calibrated,
                c_off,
                margin_tau=self.recipe.margin_protect_tau,
                min_h=self.recipe.margin_protect_min_h,
                H=H,
            )

        return blended, pf_stats

    def assemble(
        self,
        val_ctx: FeedMetricContext,
        *,
        test_c_off: Optional[np.ndarray] = None,
        out_dir: Optional[Union[str, Path]] = None,
        anon_mask: Optional[np.ndarray] = None,
        expected_test_rows: Optional[int] = None,
        test_H: Optional[np.ndarray] = None,
        test_day: Optional[np.ndarray] = None,
        test_ts: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Validate, calibrate, assemble synchronized val+test scores, and emit manifest.

        Args:
            val_ctx: Precomputed ``FeedMetricContext`` for the validation split.
            test_c_off: Optional int64 feed offsets for ``test`` (required if centering,
                ``rank_gaussian``, or ``preserve_first`` is enabled on ``test``).
            out_dir: Optional directory to write ``<name>_<regime>.npy``, ``<name>_test.npy``,
                and ``<name>_manifest.json``.
            anon_mask: Optional feed-level or row-level boolean mask for ``anon_zero`` delta
                transfers on validation splits.
            expected_test_rows: Optional expected row count for ``test`` predictions
                (inferred from ``test_c_off[-1]`` when provided).

        Returns:
            Dict with keys ``scores``, ``manifest``, ``nested_auto``, ``member_hashes``,
            and ``output_files``.
        """
        # 1. Fail-fast file verification + SHA-256 provenance of every member file.
        member_hashes = self.validate_files()

        splits = self._required_splits()
        exp_test_len = expected_test_rows
        if exp_test_len is None and test_c_off is not None:
            exp_test_len = int(test_c_off[-1])

        anon_row_mask: Optional[np.ndarray] = None
        if anon_mask is not None:
            am = np.asarray(anon_mask, dtype=bool)
            if am.shape == (val_ctx.n_feeds,):
                anon_row_mask = am[val_ctx.feed_of_row]
            elif am.shape == (val_ctx.n_rows,):
                anon_row_mask = am
            else:
                raise ValueError(
                    f"anon_mask shape {am.shape} matches neither n_feeds={val_ctx.n_feeds} "
                    f"nor n_rows={val_ctx.n_rows}"
                )

        # 2. Load & preprocess all streams (per-member before invT!) and delta-transfer ingredients.
        stream_raw: Dict[str, Dict[str, List[np.ndarray]]] = {}
        for stream in self.recipe.streams:
            stream_raw[stream.name] = {}
            expected_n_members: Optional[int] = None
            for sp in splits:
                exp_len = exp_test_len if sp == "test" else val_ctx.n_rows
                c_off_sp = test_c_off if sp == "test" else val_ctx.c_off
                mem_arrs = self._load_path_spec_members(
                    stream.paths[sp], exp_len, f"stream:{stream.name}[{sp}]"
                )
                if expected_n_members is None:
                    expected_n_members = len(mem_arrs)
                elif len(mem_arrs) != expected_n_members:
                    raise SchemaError(
                        f"Stream {stream.name!r} split {sp!r} has {len(mem_arrs)} member files, "
                        f"expected {expected_n_members} to match other splits"
                    )
                if sp == "test" and exp_test_len is None:
                    exp_test_len = int(mem_arrs[0].size)
                stream_raw[stream.name][sp] = [
                    self._preprocess_stream_array(arr, stream, c_off_sp) for arr in mem_arrs
                ]

        dt_cand_raw: Dict[str, Dict[str, np.ndarray]] = {}
        dt_base_raw: Dict[str, Dict[str, np.ndarray]] = {}
        for dt in self.recipe.delta_transfers:
            dt_cand_raw[dt.name] = {}
            dt_base_raw[dt.name] = {}
            for sp in splits:
                exp_len = exp_test_len if sp == "test" else val_ctx.n_rows
                dt_cand_raw[dt.name][sp] = self._load_path_spec(
                    dt.cand_paths[sp], exp_len, f"dt:{dt.name}.cand[{sp}]"
                )
                dt_base_raw[dt.name][sp] = self._load_path_spec(
                    dt.base_paths[sp], exp_len, f"dt:{dt.name}.base[{sp}]"
                )

        clean_mask = (
            np.asarray(val_ctx.clean_mask, dtype=bool)
            if val_ctx.clean_mask is not None
            else np.ones(val_ctx.n_feeds, dtype=bool)
        )

        # 3. Nested cross-day calibration report (`nested_auto` = primary headline!).
        day_masks = _resolve_day_masks(val_ctx)
        nested_auto: Dict[str, Any] = {
            "primary_headline": True,
            "calibration_regime": self.recipe.calibration_regime,
            "available": False,
            "regimes": {},
        }
        if (
            "d0" in day_masks
            and "d2" in day_masks
            and int(day_masks["d0"].sum()) > 0
            and int(day_masks["d2"].sum()) > 0
        ):
            m_d0 = day_masks["d0"]
            m_d2 = day_masks["d2"]
            s_inv_d0, dt_inv_d0 = self._fit_calibration_params(
                stream_raw, dt_cand_raw, dt_base_raw, val_ctx, m_d0
            )
            s_inv_d2, dt_inv_d2 = self._fit_calibration_params(
                stream_raw, dt_cand_raw, dt_base_raw, val_ctx, m_d2
            )
            nested_auto["available"] = True
            nested_auto["fold_invT"] = {
                "fit_d0": {"streams": s_inv_d0, "delta_bases": dt_inv_d0},
                "fit_d2": {"streams": s_inv_d2, "delta_bases": dt_inv_d2},
            }
            for reg in self.recipe.regimes:
                sc_from_d0, _ = self._blend_split(
                    reg,
                    stream_raw,
                    dt_cand_raw,
                    dt_base_raw,
                    s_inv_d0,
                    dt_inv_d0,
                    c_off=val_ctx.c_off,
                    anon_row_mask=anon_row_mask,
                    H=val_ctx.H,
                )
                sc_from_d2, _ = self._blend_split(
                    reg,
                    stream_raw,
                    dt_cand_raw,
                    dt_base_raw,
                    s_inv_d2,
                    dt_inv_d2,
                    c_off=val_ctx.c_off,
                    anon_row_mask=anon_row_mask,
                    H=val_ctx.H,
                )
                nd_eval_d2 = ndcg_per_feed(
                    val_ctx.y, sc_from_d0, val_ctx.c_off, mode="pessimistic", ctx=val_ctx
                )
                nd_eval_d0 = ndcg_per_feed(
                    val_ctx.y, sc_from_d2, val_ctx.c_off, mode="pessimistic", ctx=val_ctx
                )
                pooled = np.concatenate([nd_eval_d0[m_d0], nd_eval_d2[m_d2]])
                nested_auto["regimes"][reg] = {
                    "ndcg_pess": float(pooled.mean()),
                    "d0_ndcg_pess": float(nd_eval_d0[m_d0].mean()),
                    "d2_ndcg_pess": float(nd_eval_d2[m_d2].mean()),
                    "n_d0": int(m_d0.sum()),
                    "n_d2": int(m_d2.sum()),
                    "n_pooled": int(pooled.size),
                }
        else:
            nested_auto["note"] = (
                "Both d0 and d2 clean feeds are required for cross-day nested_auto; "
                "day breakdown unavailable."
            )

        # 4. Fit full clean-val calibration on calibration_regime and apply synchronously.
        full_stream_inv_t, full_dt_inv_t = self._fit_calibration_params(
            stream_raw, dt_cand_raw, dt_base_raw, val_ctx, clean_mask
        )

        scores_out: Dict[str, np.ndarray] = {}
        preserve_first_nudged: Dict[str, int] = {}
        preserve_first_stats: Dict[str, Any] = {"by_split": {}}
        val_metrics: Dict[str, Dict[str, Any]] = {}

        # Resolve optional test PUB/PRV split mask:
        #   - If test_ts is given (and test_day is None): earliest 30% chronological feeds = PUB, rest = PRV.
        #   - If test_day is given explicitly: day <= 1 = PUB, day >= 2 = PRV.
        te_pub_mask: Optional[np.ndarray] = None
        if test_day is not None:
            td = np.asarray(test_day, dtype=np.int64).ravel()
            te_pub_mask = td <= 1
        elif test_ts is not None:
            tts = np.asarray(test_ts, dtype=np.int64).ravel()
            n_te_f = int(tts.size)
            n_pub = int(round(0.30 * n_te_f))
            ord_ts = np.argsort(tts, kind="mergesort")
            te_pub_mask = np.zeros(n_te_f, dtype=bool)
            te_pub_mask[ord_ts[:n_pub]] = True

        for sp in splits:
            c_off_sp = test_c_off if sp == "test" else val_ctx.c_off
            h_sp = test_H if sp == "test" else val_ctx.H
            blended, pf_st = self._blend_split(
                sp,
                stream_raw,
                dt_cand_raw,
                dt_base_raw,
                full_stream_inv_t,
                full_dt_inv_t,
                c_off=c_off_sp,
                anon_row_mask=anon_row_mask,
                H=h_sp,
            )
            scores_out[sp] = blended
            preserve_first_nudged[sp] = int(pf_st["n_nudged"])
            sw_mask = pf_st.pop("swapped_mask", None)
            if sp != "test":
                val_metrics[sp] = summarize_predictions(blended, val_ctx, regime=sp)
                if sw_mask is not None:
                    n_cl = int(clean_mask.sum())
                    n_sw_cl = int(sw_mask[clean_mask].sum())
                    pf_st["n_clean_feeds"] = n_cl
                    pf_st["n_swapped_clean"] = n_sw_cl
                    pf_st["top1_swap_rate_clean"] = float(n_sw_cl / max(n_cl, 1))
                    if val_ctx.H is not None:
                        pf_st["n_h_zero_swaps_clean"] = int(
                            (sw_mask & clean_mask & (np.asarray(val_ctx.H, dtype=np.int64) == 0)).sum()
                        )
                    if sp == self.recipe.calibration_regime:
                        preserve_first_stats["top1_swap_rate_val"] = pf_st["top1_swap_rate_clean"]
                        preserve_first_stats["n_h_zero_swaps_val"] = int(
                            pf_st.get("n_h_zero_swaps_clean", pf_st["n_h_zero_swaps"])
                        )
                        # Log mean within-feed std on clean calibration feeds for explicit tau scale audit.
                        cl_fids = np.flatnonzero(clean_mask)
                        if cl_fids.size > 0:
                            sds = [
                                float(np.std(blended[int(val_ctx.c_off[f]) : int(val_ctx.c_off[f + 1])]))
                                for f in cl_fids
                                if int(val_ctx.c_off[f + 1]) - int(val_ctx.c_off[f]) >= 2
                            ]
                            if sds:
                                preserve_first_stats["s_blend_mean_sd_f_val"] = float(np.mean(sds))
            else:
                preserve_first_stats["n_h_zero_swaps_test"] = int(pf_st["n_h_zero_swaps"])
                if sw_mask is not None and te_pub_mask is not None and te_pub_mask.shape == sw_mask.shape:
                    m_pub = te_pub_mask
                    m_prv = ~te_pub_mask
                    pf_st["n_pub_feeds"] = int(m_pub.sum())
                    pf_st["n_pub_swapped"] = int(sw_mask[m_pub].sum())
                    pf_st["top1_swap_rate_pub"] = float(sw_mask[m_pub].sum() / max(int(m_pub.sum()), 1))
                    pf_st["n_prv_feeds"] = int(m_prv.sum())
                    pf_st["n_prv_swapped"] = int(sw_mask[m_prv].sum())
                    pf_st["top1_swap_rate_prv"] = float(sw_mask[m_prv].sum() / max(int(m_prv.sum()), 1))
                    preserve_first_stats["top1_swap_rate_pub"] = pf_st["top1_swap_rate_pub"]
                    preserve_first_stats["top1_swap_rate_prv"] = pf_st["top1_swap_rate_prv"]
            preserve_first_stats["by_split"][sp] = pf_st

        psi_val_to_test: Optional[Dict[str, float]] = None
        if "test" in scores_out:
            psi_val_to_test = psi_ks_1d(
                scores_out[self.recipe.calibration_regime], scores_out["test"]
            )

        # 5. Write synchronized val + test arrays + manifest if out_dir is given.
        output_files: Dict[str, str] = {}
        if out_dir is not None:
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            for sp, arr in scores_out.items():
                fname = (
                    f"{self.recipe.name}_test.npy"
                    if sp == "test"
                    else f"{self.recipe.name}_val_{sp}.npy"
                )
                fpath = out_path / fname
                _atomic_save_npy(fpath, arr.astype(np.float32))
                output_files[sp] = fpath.resolve().as_posix()

        manifest: Dict[str, Any] = {
            "name": self.recipe.name,
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "recipe": self.recipe.to_dict(),
            "nested_auto": nested_auto,
            "calibration": {
                "regime": self.recipe.calibration_regime,
                "stream_inv_t": full_stream_inv_t,
                "delta_base_inv_t": full_dt_inv_t,
            },
            "preserve_first_nudged": preserve_first_nudged,
            "preserve_first_stats": preserve_first_stats,
            "val_metrics_full_fit": val_metrics,
            "psi_val_to_test": psi_val_to_test,
            "member_hashes": member_hashes,
            "output_files": output_files,
        }

        if out_dir is not None:
            manifest_path = Path(out_dir) / f"{self.recipe.name}_manifest.json"
            atomic_write_json(manifest_path, manifest)
            output_files["manifest"] = manifest_path.resolve().as_posix()

        return {
            "scores": scores_out,
            "manifest": manifest,
            "nested_auto": nested_auto,
            "member_hashes": member_hashes,
            "output_files": output_files,
        }


__all__ = [
    "StreamSpec",
    "DeltaTransferSpec",
    "EnsembleRecipe",
    "OfficialEnsembleAssembler",
]
