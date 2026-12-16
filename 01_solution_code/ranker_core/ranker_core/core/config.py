"""Typed declarative experiment configuration and 8 hard contract invariants.

All configurations validate on construction via ``__post_init__`` and
``ExperimentConfig.validate()`` so invalid, leaky, or mismatched training
recipes fail fast before touching disk or GPU memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type, TypeVar, Union

from .types import (
    ALLOWED_INIT_FRESH,
    BD_ALWAYS_10,
    BD_ALWAYS_12,
    BD_ALWAYS_15,
    CAUS_206,
    CAUS_DROP_DEFAULT,
    EMB_ROWS_D5S1,
    EMB_ROWS_FULL,
    F5V2_TRIO,
    PRV_DROP_COLS_DEFAULT,
    SYMCAND_SHA_OLD,
    SYMCAND_SHA_RF1FIX,
    TRAIN_FEEDS_D5S1,
    TRAIN_FEEDS_FULL,
    VALID_ARCHS,
    VALID_FAMILIES,
    VALID_FEED_SETS,
    VALID_REGIMES,
    ContractViolationError,
    LeakageDetectedError,
    SchemaError,
    compute_caus_dim,
)

T = TypeVar("T")

_VALID_OPTIM_KINDS = ("adamw", "muon", "muon_wsd")
_VALID_SCHEDULES = ("cosine", "wsd", "constant")
_VALID_PRV_MODES = ("row", "f5_feed", "zc_horizon")
_VALID_NDCG_RANK_MODES = ("s", "r", "y", "detached")
_CAUS_DROP_DEFAULT_SORTED: Tuple[str, ...] = tuple(sorted(CAUS_DROP_DEFAULT))
_NEW_BLOCKS_DEFAULT: Tuple[str, ...] = tuple(sorted(ALLOWED_INIT_FRESH))


def _coerce_str_tuple(value: Any, field_name: str, *, allow_csv: bool = False) -> Tuple[str, ...]:
    if isinstance(value, str):
        if not allow_csv:
            raise SchemaError(f"{field_name} must be a sequence of strings, not a bare str: {value!r}")
        return tuple(tok.strip() for tok in value.split(",") if tok.strip())
    if isinstance(value, (tuple, list, set, frozenset)):
        out: List[str] = []
        for item in value:
            if not isinstance(item, str):
                item = str(item)
            out.append(item)
        return tuple(out)
    raise SchemaError(f"{field_name} must be a sequence of strings, got {type(value).__name__}")


def _coerce_int_tuple(value: Any, field_name: str) -> Tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise SchemaError(f"{field_name} must be a sequence of ints, got {type(value).__name__}")
    out: List[int] = []
    seen: set[int] = set()
    for item in value:
        idx = _as_int(item, field_name)
        if idx < 0:
            raise SchemaError(f"{field_name} indices must be >= 0, got {idx}")
        if idx in seen:
            raise SchemaError(f"{field_name} contains duplicate column index {idx}")
        seen.add(idx)
        out.append(idx)
    return tuple(out)


def _coerce_str_dict(value: Any, field_name: str) -> Dict[str, str]:
    if not isinstance(value, Mapping):
        raise SchemaError(f"{field_name} must be a mapping, got {type(value).__name__}")
    return {str(k): str(v) for k, v in value.items()}


def _coerce_any_dict(value: Any, field_name: str) -> Dict[str, Any]:
    if not isinstance(value, Mapping):
        raise SchemaError(f"{field_name} must be a mapping, got {type(value).__name__}")
    return {str(k): v for k, v in value.items()}


def _as_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise SchemaError(f"{field_name} must be bool, got {type(value).__name__} ({value!r})")


def _as_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SchemaError(f"{field_name} must be int, got {type(value).__name__} ({value!r})")
    return int(value)


def _as_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SchemaError(f"{field_name} must be float, got {type(value).__name__} ({value!r})")
    val = float(value)
    if val != val or val in (float("inf"), float("-inf")):
        raise SchemaError(f"{field_name} must be finite, got {value!r}")
    return val


def _construct_dataclass(cls: Type[T], data: Any, field_name: str) -> T:
    if isinstance(data, cls):
        return data
    if not isinstance(data, Mapping):
        raise SchemaError(f"{field_name} must be {cls.__name__} or dict, got {type(data).__name__}")
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(data.keys()) - allowed)
    if unknown:
        raise SchemaError(f"Unknown fields for {cls.__name__} ({field_name}): {unknown}")
    return cls(**dict(data))


def _to_plain(obj: Any) -> Any:
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (tuple, list)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_plain(v) for v in obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    return obj


def _deep_copy_json_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _deep_copy_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deep_copy_json_obj(v) for v in obj]
    return obj


def _apply_override_key(target: Dict[str, Any], key: str, value: Any) -> None:
    if "." in key:
        parts = key.split(".")
        cur: Any = target
        for idx, part in enumerate(parts[:-1]):
            nxt = parts[idx + 1]
            if isinstance(cur, list):
                try:
                    pos = int(part)
                except ValueError as exc:
                    raise SchemaError(f"Expected list index in override path {key!r}, got {part!r}") from exc
                if not (0 <= pos < len(cur)):
                    raise SchemaError(f"List index {pos} out of range in override path {key!r}")
                cur = cur[pos]
            elif isinstance(cur, dict):
                if part not in cur or cur[part] is None:
                    cur[part] = [] if nxt.isdigit() else {}
                cur = cur[part]
            else:
                raise SchemaError(f"Cannot traverse non-container at {part!r} in override path {key!r}")
        last = parts[-1]
        if isinstance(cur, list):
            try:
                pos = int(last)
            except ValueError as exc:
                raise SchemaError(f"Expected list index in override path {key!r}, got {last!r}") from exc
            if not (0 <= pos < len(cur)):
                raise SchemaError(f"List index {pos} out of range in override path {key!r}")
            if isinstance(value, Mapping) and isinstance(cur[pos], dict):
                for sub_k, sub_v in value.items():
                    _apply_override_key(cur[pos], str(sub_k), sub_v)
            else:
                cur[pos] = _to_plain(value)
        elif isinstance(cur, dict):
            if isinstance(value, Mapping) and isinstance(cur.get(last), dict):
                for sub_k, sub_v in value.items():
                    _apply_override_key(cur[last], str(sub_k), sub_v)
            else:
                cur[last] = _to_plain(value)
        else:
            raise SchemaError(f"Cannot assign {last!r} on non-container in override path {key!r}")
        return

    if isinstance(value, Mapping) and isinstance(target.get(key), dict):
        for sub_k, sub_v in value.items():
            _apply_override_key(target[key], str(sub_k), sub_v)
    else:
        target[key] = _to_plain(value)


def parse_user_fold_spec(spec: str) -> Optional[Dict[str, Any]]:
    """Parse ``data.user_fold`` specification (matches ``patch_wave5_arch_fold_v1.py``).

    Examples: ``"0/2"``, ``"1/2"``, ``"0/4"``, ``"0,1/4"``, ``"!0/4"``.
    """
    s = str(spec).strip()
    if not s:
        return None
    negate = s.startswith("!")
    if negate:
        s = s[1:].strip()
    if "/" not in s:
        raise SchemaError(
            f"Invalid user_fold={spec!r}; expected '<idx[,idx]>/<N>' (e.g. '0/2', '0,1/4', '!0/4')"
        )
    lhs, rhs = s.split("/", 1)
    try:
        n_folds = int(rhs.strip())
    except ValueError as exc:
        raise SchemaError(f"Invalid fold count in user_fold={spec!r}") from exc
    if n_folds < 2:
        raise SchemaError(f"Invalid n_folds={n_folds} in user_fold={spec!r} (must be >= 2)")
    idxs: set[int] = set()
    for tok in lhs.split(","):
        tok = tok.strip()
        if not tok:
            continue
        try:
            v = int(tok)
        except ValueError as exc:
            raise SchemaError(f"Invalid fold index {tok!r} in user_fold={spec!r}") from exc
        if not (0 <= v < n_folds):
            raise SchemaError(f"Fold index {v} out of range [0, {n_folds - 1}] in user_fold={spec!r}")
        idxs.add(v)
    if not idxs:
        raise SchemaError(f"Empty fold indices in user_fold={spec!r}")
    keep = (set(range(n_folds)) - idxs) if negate else idxs
    if not keep or len(keep) == n_folds:
        raise SchemaError(
            f"user_fold={spec!r} selects empty or full dataset (keep={sorted(keep)}/{n_folds})"
        )
    keep_sorted = tuple(sorted(keep))
    tag = "_".join(str(k) for k in keep_sorted) + f"of{n_folds}"
    return {
        "raw": str(spec).strip(),
        "keep": frozenset(keep_sorted),
        "keep_sorted": keep_sorted,
        "n_folds": n_folds,
        "tag": tag,
    }


def _has_boundary_marker(text: str, marker: str) -> bool:
    return re.search(rf"(?:^|[^a-z0-9]){re.escape(marker.lower())}(?:$|[^a-z0-9])", text) is not None


def _fold_markers_for_guard(fold_info: Mapping[str, Any]) -> set[str]:
    tag = str(fold_info["tag"])
    n_folds = int(fold_info["n_folds"])
    ks = tuple(fold_info["keep_sorted"])
    markers = {tag.lower(), f"uf{tag}".lower()}
    is_half0 = (n_folds == 2 and ks == (0,)) or (n_folds == 4 and ks == (0, 1))
    is_half1 = (n_folds == 2 and ks == (1,)) or (n_folds == 4 and ks == (2, 3))
    if is_half0:
        markers.update(
            {"f0", "fa", "fold0", "fold_0", "folda", "fold_a", "q01", "q0_1", "0of2", "uf0of2", "0_1of4", "uf0_1of4"}
        )
    elif is_half1:
        markers.update(
            {"f1", "fb", "fold1", "fold_1", "foldb", "fold_b", "q23", "q2_3", "1of2", "uf1of2", "2_3of4", "uf2_3of4"}
        )
    elif len(ks) == 1:
        k = ks[0]
        markers.update({f"f{k}", f"fold{k}", f"fold_{k}", f"{k}of{n_folds}", f"uf{k}of{n_folds}"})
        if n_folds == 4:
            markers.add(f"q{k}")
    return markers


def _opp_markers_for_guard(fold_info: Mapping[str, Any]) -> set[str]:
    n_folds = int(fold_info["n_folds"])
    ks = tuple(fold_info["keep_sorted"])
    is_half0 = (n_folds == 2 and ks == (0,)) or (n_folds == 4 and ks == (0, 1))
    is_half1 = (n_folds == 2 and ks == (1,)) or (n_folds == 4 and ks == (2, 3))
    if is_half0:
        return {
            "f1", "fb", "fold1", "fold_1", "foldb", "fold_b",
            "q23", "q2_3", "1of2", "uf1of2", "2_3of4", "uf2_3of4", "q2", "q3",
        }
    if is_half1:
        return {
            "f0", "fa", "fold0", "fold_0", "folda", "fold_a",
            "q01", "q0_1", "0of2", "uf0of2", "0_1of4", "uf0_1of4", "q0", "q1",
        }
    if len(ks) == 1:
        k = ks[0]
        opp: set[str] = set()
        for j in range(n_folds):
            if j != k:
                opp.update({f"f{j}", f"fold{j}", f"fold_{j}", f"{j}of{n_folds}", f"uf{j}of{n_folds}"})
                if n_folds == 4:
                    opp.add(f"q{j}")
        return opp
    return set()


@dataclass
class PathConfig:
    cache_dir: str = "./cache"
    raw_dir: str = "./competition"
    causal_root: str = "./cache_causal"
    regime_roots: Dict[str, str] = field(default_factory=dict)
    work_dir: str = "./work"
    out_dir: str = "./runs"
    sample_sub_path: str = "./competition/sample_submission.parquet"
    ideas_dir: str = "./01_solution_code/ranker_core/ideas"
    ledger_path: str = "./runs/ledger.jsonl"

    def __post_init__(self) -> None:
        for attr in (
            "cache_dir",
            "raw_dir",
            "causal_root",
            "work_dir",
            "out_dir",
            "sample_sub_path",
            "ideas_dir",
            "ledger_path",
        ):
            val = getattr(self, attr)
            if isinstance(val, Path):
                setattr(self, attr, val.as_posix())
            elif not isinstance(val, str):
                raise SchemaError(f"paths.{attr} must be str or Path, got {type(val).__name__}")
        self.regime_roots = _coerce_str_dict(self.regime_roots, "paths.regime_roots")


@dataclass
class DataConfig:
    feed_set: str = "d5s1"
    feeds_all: bool = False
    max_feeds: int = 0
    hist_max: int = 256
    cells: int = 10000
    max_b: int = 448
    workers: int = 4
    np_batch: bool = False
    user_fold: str = ""
    lags: Tuple[str, ...] = ("5",)
    sub_p: float = 0.0
    sub_mode: int = 2
    sub_exp: float = 0.7
    sub_min: int = 60

    def __post_init__(self) -> None:
        if not isinstance(self.feed_set, str) or self.feed_set not in VALID_FEED_SETS:
            raise SchemaError(
                f"data.feed_set={self.feed_set!r} invalid; expected one of {VALID_FEED_SETS}"
            )
        self.feeds_all = _as_bool(self.feeds_all, "data.feeds_all")
        self.max_feeds = _as_int(self.max_feeds, "data.max_feeds")
        self.hist_max = _as_int(self.hist_max, "data.hist_max")
        self.cells = _as_int(self.cells, "data.cells")
        self.max_b = _as_int(self.max_b, "data.max_b")
        self.workers = _as_int(self.workers, "data.workers")
        self.np_batch = _as_bool(self.np_batch, "data.np_batch")
        if not isinstance(self.user_fold, str):
            raise SchemaError(f"data.user_fold must be str, got {type(self.user_fold).__name__}")
        self.lags = _coerce_str_tuple(self.lags, "data.lags", allow_csv=True)
        self.sub_p = _as_float(self.sub_p, "data.sub_p")
        self.sub_mode = _as_int(self.sub_mode, "data.sub_mode")
        self.sub_exp = _as_float(self.sub_exp, "data.sub_exp")
        self.sub_min = _as_int(self.sub_min, "data.sub_min")

        if self.max_feeds < 0:
            raise SchemaError(f"data.max_feeds must be >= 0, got {self.max_feeds}")
        if self.hist_max < 1:
            raise SchemaError(f"data.hist_max must be >= 1, got {self.hist_max}")
        if self.cells < 1:
            raise SchemaError(f"data.cells must be >= 1, got {self.cells}")
        if self.max_b < 1:
            raise SchemaError(f"data.max_b must be >= 1, got {self.max_b}")
        if self.workers < 0:
            raise SchemaError(f"data.workers must be >= 0, got {self.workers}")
        if not self.lags:
            raise SchemaError("data.lags must contain at least one lag")
        if not (0.0 <= self.sub_p <= 1.0):
            raise SchemaError(f"data.sub_p must be in [0, 1], got {self.sub_p}")
        if self.sub_mode not in (1, 2, 3):
            raise SchemaError(f"data.sub_mode must be 1, 2, or 3, got {self.sub_mode}")
        if self.sub_min < 0:
            raise SchemaError(f"data.sub_min must be >= 0, got {self.sub_min}")
        if self.user_fold.strip():
            parse_user_fold_spec(self.user_fold)


@dataclass
class CausalConfig:
    enabled: bool = False
    blocks: Tuple[str, ...] = CAUS_206
    expected_caus_dim: int = 0
    symcand_mode: str = "rf1fix"
    drop_cols: Tuple[str, ...] = _CAUS_DROP_DEFAULT_SORTED
    prv_drop: float = 0.0
    prv_drop_mode: str = "row"
    prv_drop_cols: Tuple[str, ...] = PRV_DROP_COLS_DEFAULT
    bd_always: str = "auto15"
    bd_p: float = 0.0
    bd_blocks: Tuple[str, ...] = ("f5r", "f5v2")
    crank: bool = True
    cbins: int = 8
    cdeep: bool = True
    chead: bool = True
    grad_mask_rf0: bool = False

    def __post_init__(self) -> None:
        self.enabled = _as_bool(self.enabled, "causal.enabled")
        self.blocks = _coerce_str_tuple(self.blocks, "causal.blocks", allow_csv=True)
        self.expected_caus_dim = _as_int(self.expected_caus_dim, "causal.expected_caus_dim")
        if not isinstance(self.symcand_mode, str) or self.symcand_mode not in ("rf1fix", "oldsym"):
            raise SchemaError(
                f"causal.symcand_mode must be 'rf1fix' or 'oldsym', got {self.symcand_mode!r}"
            )
        self.drop_cols = _coerce_str_tuple(self.drop_cols, "causal.drop_cols", allow_csv=True)
        self.prv_drop = _as_float(self.prv_drop, "causal.prv_drop")
        if not isinstance(self.prv_drop_mode, str) or self.prv_drop_mode not in _VALID_PRV_MODES:
            raise SchemaError(
                f"causal.prv_drop_mode must be one of {_VALID_PRV_MODES}, got {self.prv_drop_mode!r}"
            )
        self.prv_drop_cols = _coerce_str_tuple(
            self.prv_drop_cols, "causal.prv_drop_cols", allow_csv=True
        )
        if not isinstance(self.bd_always, str):
            raise SchemaError(f"causal.bd_always must be str, got {type(self.bd_always).__name__}")
        self.bd_p = _as_float(self.bd_p, "causal.bd_p")
        self.bd_blocks = _coerce_str_tuple(self.bd_blocks, "causal.bd_blocks", allow_csv=True)
        self.crank = _as_bool(self.crank, "causal.crank")
        self.cbins = _as_int(self.cbins, "causal.cbins")
        self.cdeep = _as_bool(self.cdeep, "causal.cdeep")
        self.chead = _as_bool(self.chead, "causal.chead")
        self.grad_mask_rf0 = _as_bool(self.grad_mask_rf0, "causal.grad_mask_rf0")

        if self.expected_caus_dim < 0:
            raise SchemaError(f"causal.expected_caus_dim must be >= 0, got {self.expected_caus_dim}")
        if not (0.0 <= self.prv_drop <= 0.95):
            raise ContractViolationError(
                f"[CONTRACT #5] causal.prv_drop must be in [0.0, 0.95], got {self.prv_drop}"
            )
        if not (0.0 <= self.bd_p <= 1.0):
            raise SchemaError(f"causal.bd_p must be in [0.0, 1.0], got {self.bd_p}")
        if self.cbins < 0:
            raise SchemaError(f"causal.cbins must be >= 0, got {self.cbins}")
        if "f5v2_stay" in self.prv_drop_cols:
            raise ContractViolationError(
                "[CONTRACT #5] Stale column typo 'f5v2_stay' is forbidden in causal.prv_drop_cols; "
                f"use F5V2_TRIO={F5V2_TRIO}."
            )

    @property
    def computed_dim(self) -> int:
        return compute_caus_dim(self.blocks) if self.enabled else 0

    def resolved_bd_always_cols(self) -> Tuple[str, ...]:
        spec = self.bd_always.strip()
        if not spec or spec.lower() in ("0", "none", "off"):
            return ()
        if spec == "auto10":
            return BD_ALWAYS_10
        if spec == "auto12":
            return BD_ALWAYS_12
        if spec == "auto15":
            return BD_ALWAYS_15
        return tuple(tok.strip() for tok in spec.split(",") if tok.strip())


@dataclass
class BehManifoldConfig:
    name: str = "beh1"
    dir_path: str = ""
    dim: int = 64
    required_gamma: Optional[float] = None
    use_gpu_store: bool = False
    use_fast_lut: bool = True
    allow_slow_lut: bool = False
    fc_center: bool = True
    same_cat_only: bool = False
    drop_row: float = 0.30
    drop_feed: float = 0.10
    drop_indep: float = 0.05

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SchemaError(f"beh_manifold.name must be non-empty str, got {self.name!r}")
        if isinstance(self.dir_path, Path):
            self.dir_path = self.dir_path.as_posix()
        elif not isinstance(self.dir_path, str):
            raise SchemaError(f"beh_manifold.dir_path must be str, got {type(self.dir_path).__name__}")
        self.dim = _as_int(self.dim, f"beh_manifolds[{self.name}].dim")
        if self.dim <= 0:
            raise SchemaError(f"beh_manifolds[{self.name}].dim must be > 0, got {self.dim}")
        if self.required_gamma is not None:
            self.required_gamma = _as_float(
                self.required_gamma, f"beh_manifolds[{self.name}].required_gamma"
            )
            if self.required_gamma <= 0.0:
                raise SchemaError(
                    f"beh_manifolds[{self.name}].required_gamma must be > 0, got {self.required_gamma}"
                )
        self.use_gpu_store = _as_bool(self.use_gpu_store, f"beh_manifolds[{self.name}].use_gpu_store")
        self.use_fast_lut = _as_bool(self.use_fast_lut, f"beh_manifolds[{self.name}].use_fast_lut")
        self.allow_slow_lut = _as_bool(
            self.allow_slow_lut, f"beh_manifolds[{self.name}].allow_slow_lut"
        )
        self.fc_center = _as_bool(self.fc_center, f"beh_manifolds[{self.name}].fc_center")
        self.same_cat_only = _as_bool(self.same_cat_only, f"beh_manifolds[{self.name}].same_cat_only")
        self.drop_row = _as_float(self.drop_row, f"beh_manifolds[{self.name}].drop_row")
        self.drop_feed = _as_float(self.drop_feed, f"beh_manifolds[{self.name}].drop_feed")
        self.drop_indep = _as_float(self.drop_indep, f"beh_manifolds[{self.name}].drop_indep")
        for attr in ("drop_row", "drop_feed", "drop_indep"):
            v = getattr(self, attr)
            if not (0.0 <= v < 1.0):
                raise SchemaError(f"beh_manifolds[{self.name}].{attr} must be in [0, 1), got {v}")


@dataclass
class ExtraFeatureConfig:
    name: str = "extra1"
    dir_path: str = ""
    prefix: str = "exact_i2i"
    drop_feed: float = 0.15
    regime_paths: Dict[str, str] = field(default_factory=dict)
    mask_cols: Tuple[int, ...] = ()
    mask_cols_p: float = 1.0
    feed_level: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SchemaError(f"extra_feature.name must be non-empty str, got {self.name!r}")
        if isinstance(self.dir_path, Path):
            self.dir_path = self.dir_path.as_posix()
        elif not isinstance(self.dir_path, str):
            raise SchemaError(f"extra_feature.dir_path must be str, got {type(self.dir_path).__name__}")
        if not isinstance(self.prefix, str) or not self.prefix.strip():
            raise SchemaError(f"extra_feature.prefix must be non-empty str, got {self.prefix!r}")
        self.drop_feed = _as_float(self.drop_feed, f"extra_features[{self.name}].drop_feed")
        if not (0.0 <= self.drop_feed < 1.0):
            raise SchemaError(
                f"extra_features[{self.name}].drop_feed must be in [0, 1), got {self.drop_feed}"
            )
        self.regime_paths = _coerce_str_dict(
            self.regime_paths, f"extra_features[{self.name}].regime_paths"
        )
        self.mask_cols = _coerce_int_tuple(
            self.mask_cols, f"extra_features[{self.name}].mask_cols"
        )
        self.mask_cols_p = _as_float(
            self.mask_cols_p, f"extra_features[{self.name}].mask_cols_p"
        )
        if not (0.0 <= self.mask_cols_p <= 1.0):
            raise SchemaError(
                f"extra_features[{self.name}].mask_cols_p must be in [0, 1], got {self.mask_cols_p}"
            )
        self.feed_level = _as_bool(
            self.feed_level, f"extra_features[{self.name}].feed_level"
        )
        if self.feed_level and (self.mask_cols or self.mask_cols_p < 1.0):
            raise SchemaError(
                f"extra_features[{self.name}] cannot combine feed_level=True with "
                f"mask_cols={self.mask_cols}, mask_cols_p={self.mask_cols_p}"
            )
        if not self.mask_cols and self.mask_cols_p < 1.0:
            raise SchemaError(
                f"extra_features[{self.name}].mask_cols_p={self.mask_cols_p} requires non-empty mask_cols"
            )


@dataclass
class ModelConfig:
    arch: str = "diff"
    family: str = "gen3"
    d: int = 256
    heads: int = 8
    hist_layers: int = 1
    cand_layers: int = 6
    drop: float = 0.10
    simx: bool = True
    feat2: bool = True
    ta: bool = True
    ta2: int = 128
    ta2k: int = 1
    ta2nl: bool = True
    ta2f: bool = False
    dcn: bool = False
    dcn_out_ln: bool = False
    norm: bool = False
    rtok: int = 1
    auxp: bool = False
    aux_layer: int = 0
    aux_x: bool = False
    rep: int = 2
    cgeo: int = 3
    trace: int = 0
    query_gate: bool = False
    tabr16: bool = False
    tabr_k: int = 16
    ctx_comp: bool = False
    beh_impute: bool = False
    pairformer_2d: bool = False
    pairformer_v2: bool = False
    pf_ch_dim: int = 16
    pf_cc_dim: int = 16
    grad_ckpt: bool = True
    extra_input_modules: Tuple[str, ...] = ()
    extra_input_kwargs: Dict[str, Any] = field(default_factory=dict)
    custom_backbone_kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from .registry import ARCHITECTURES

        if not isinstance(self.arch, str) or (
            self.arch not in VALID_ARCHS and not ARCHITECTURES.contains(self.arch)
        ):
            raise SchemaError(
                f"model.arch={self.arch!r} invalid; expected one of {VALID_ARCHS} "
                f"or a registered ARCHITECTURES plugin ({ARCHITECTURES.list()})"
            )
        if not isinstance(self.family, str) or self.family not in VALID_FAMILIES:
            raise SchemaError(
                f"model.family={self.family!r} invalid; expected one of {VALID_FAMILIES}"
            )
        self.d = _as_int(self.d, "model.d")
        self.heads = _as_int(self.heads, "model.heads")
        self.hist_layers = _as_int(self.hist_layers, "model.hist_layers")
        self.cand_layers = _as_int(self.cand_layers, "model.cand_layers")
        self.drop = _as_float(self.drop, "model.drop")
        self.simx = _as_bool(self.simx, "model.simx")
        self.feat2 = _as_bool(self.feat2, "model.feat2")
        self.ta = _as_bool(self.ta, "model.ta")
        self.ta2 = _as_int(self.ta2, "model.ta2")
        self.ta2k = _as_int(self.ta2k, "model.ta2k")
        self.ta2nl = _as_bool(self.ta2nl, "model.ta2nl")
        self.ta2f = _as_bool(self.ta2f, "model.ta2f")
        self.dcn = _as_bool(self.dcn, "model.dcn")
        self.dcn_out_ln = _as_bool(self.dcn_out_ln, "model.dcn_out_ln")
        self.norm = _as_bool(self.norm, "model.norm")
        self.rtok = _as_int(self.rtok, "model.rtok")
        self.auxp = _as_bool(self.auxp, "model.auxp")
        self.aux_layer = _as_int(self.aux_layer, "model.aux_layer")
        self.aux_x = _as_bool(self.aux_x, "model.aux_x")
        self.rep = _as_int(self.rep, "model.rep")
        self.cgeo = _as_int(self.cgeo, "model.cgeo")
        self.trace = _as_int(self.trace, "model.trace")
        self.query_gate = _as_bool(self.query_gate, "model.query_gate")
        self.tabr16 = _as_bool(self.tabr16, "model.tabr16")
        self.tabr_k = _as_int(self.tabr_k, "model.tabr_k")
        self.ctx_comp = _as_bool(self.ctx_comp, "model.ctx_comp")
        self.beh_impute = _as_bool(self.beh_impute, "model.beh_impute")
        self.pairformer_2d = _as_bool(self.pairformer_2d, "model.pairformer_2d")
        self.pairformer_v2 = _as_bool(self.pairformer_v2, "model.pairformer_v2")
        self.pf_ch_dim = _as_int(self.pf_ch_dim, "model.pf_ch_dim")
        self.pf_cc_dim = _as_int(self.pf_cc_dim, "model.pf_cc_dim")
        self.grad_ckpt = _as_bool(self.grad_ckpt, "model.grad_ckpt")
        self.extra_input_modules = _coerce_str_tuple(
            self.extra_input_modules, "model.extra_input_modules"
        )
        self.extra_input_kwargs = _coerce_any_dict(
            self.extra_input_kwargs, "model.extra_input_kwargs"
        )
        self.custom_backbone_kwargs = _coerce_any_dict(
            self.custom_backbone_kwargs, "model.custom_backbone_kwargs"
        )

        if self.d <= 0 or self.heads <= 0 or (self.d % self.heads != 0):
            raise SchemaError(
                f"model.d ({self.d}) must be > 0 and divisible by model.heads ({self.heads})"
            )
        if self.hist_layers < 0 or self.cand_layers < 1:
            raise SchemaError(
                f"Invalid layer counts: hist_layers={self.hist_layers}, cand_layers={self.cand_layers}"
            )
        if not (0.0 <= self.drop < 1.0):
            raise SchemaError(f"model.drop must be in [0, 1), got {self.drop}")
        if self.ta2 < 0 or self.ta2k < 1:
            raise SchemaError(f"Invalid ta2={self.ta2}, ta2k={self.ta2k}")
        if self.tabr_k < 1:
            raise SchemaError(f"model.tabr_k must be >= 1, got {self.tabr_k}")
        if self.pf_ch_dim <= 0 or self.pf_cc_dim <= 0:
            raise SchemaError(
                f"model.pf_ch_dim ({self.pf_ch_dim}) and pf_cc_dim ({self.pf_cc_dim}) must be > 0"
            )


@dataclass
class PosBiasConfig:
    kind: str = "hybrid_v15"
    mode: int = 3
    conf_g: bool = True
    conf_detach_h: bool = True
    conf_reg: float = 0.03
    anchor_m_cond: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or not self.kind.strip():
            raise SchemaError(f"pos_bias.kind must be non-empty str, got {self.kind!r}")
        self.mode = _as_int(self.mode, "pos_bias.mode")
        if self.mode not in (0, 1, 2, 3):
            raise SchemaError(f"pos_bias.mode must be 0, 1, 2, or 3, got {self.mode}")
        self.conf_g = _as_bool(self.conf_g, "pos_bias.conf_g")
        self.conf_detach_h = _as_bool(self.conf_detach_h, "pos_bias.conf_detach_h")
        self.conf_reg = _as_float(self.conf_reg, "pos_bias.conf_reg")
        if self.conf_reg < 0.0:
            raise SchemaError(f"pos_bias.conf_reg must be >= 0, got {self.conf_reg}")
        self.anchor_m_cond = _as_bool(self.anchor_m_cond, "pos_bias.anchor_m_cond")


@dataclass
class LossConfig:
    primary: str = "idcg_ce"
    idcg_norm: float = 1.133
    w_below: float = 1.0
    wl: float = 1.0
    lam: float = 1.5
    ndcg_loss: str = "l2top"
    ndcg_gamma: float = 1.0
    ndcg_rank_mode: str = "s"
    aux: float = 2.0
    aux_mask: bool = True
    aux_end: Optional[float] = None
    distill_w: float = 0.0
    distill_t: float = 1.0
    teacher_path: str = ""
    distill_on_s: bool = True
    rf_w: float = 2.5
    recency_alpha: float = 0.08
    feedw: bool = True
    z_loss_w: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.primary, str) or not self.primary.strip():
            raise SchemaError(f"loss.primary must be non-empty str, got {self.primary!r}")
        self.idcg_norm = _as_float(self.idcg_norm, "loss.idcg_norm")
        self.w_below = _as_float(self.w_below, "loss.w_below")
        self.wl = _as_float(self.wl, "loss.wl")
        self.lam = _as_float(self.lam, "loss.lam")
        if not isinstance(self.ndcg_loss, str):
            raise SchemaError(f"loss.ndcg_loss must be str, got {type(self.ndcg_loss).__name__}")
        self.ndcg_gamma = _as_float(self.ndcg_gamma, "loss.ndcg_gamma")
        if not isinstance(self.ndcg_rank_mode, str) or self.ndcg_rank_mode not in _VALID_NDCG_RANK_MODES:
            raise SchemaError(
                f"loss.ndcg_rank_mode must be one of {_VALID_NDCG_RANK_MODES}, got {self.ndcg_rank_mode!r}"
            )
        self.aux = _as_float(self.aux, "loss.aux")
        self.aux_mask = _as_bool(self.aux_mask, "loss.aux_mask")
        if self.aux_end is not None:
            self.aux_end = _as_float(self.aux_end, "loss.aux_end")
        self.distill_w = _as_float(self.distill_w, "loss.distill_w")
        self.distill_t = _as_float(self.distill_t, "loss.distill_t")
        if isinstance(self.teacher_path, Path):
            self.teacher_path = self.teacher_path.as_posix()
        elif not isinstance(self.teacher_path, str):
            raise SchemaError(f"loss.teacher_path must be str, got {type(self.teacher_path).__name__}")
        self.distill_on_s = _as_bool(self.distill_on_s, "loss.distill_on_s")
        self.rf_w = _as_float(self.rf_w, "loss.rf_w")
        self.recency_alpha = _as_float(self.recency_alpha, "loss.recency_alpha")
        self.feedw = _as_bool(self.feedw, "loss.feedw")
        self.z_loss_w = _as_float(self.z_loss_w, "loss.z_loss_w")

        if self.idcg_norm <= 0.0:
            raise SchemaError(f"loss.idcg_norm must be > 0, got {self.idcg_norm}")
        if self.w_below < 0.0 or self.wl < 0.0 or self.lam < 0.0 or self.ndcg_gamma < 0.0:
            raise SchemaError("loss weights (w_below, wl, lam, ndcg_gamma) must be >= 0")
        if self.aux < 0.0:
            raise SchemaError(f"loss.aux must be >= 0, got {self.aux}")
        if self.aux_end is not None and self.aux_end < 0.0:
            raise SchemaError(f"loss.aux_end must be >= 0, got {self.aux_end}")
        if not (0.0 <= self.distill_w <= 1.0):
            raise SchemaError(f"loss.distill_w must be in [0, 1], got {self.distill_w}")
        if self.distill_t <= 0.0:
            raise SchemaError(f"loss.distill_t must be > 0, got {self.distill_t}")
        if self.rf_w <= 0.0:
            raise SchemaError(f"loss.rf_w must be > 0, got {self.rf_w}")
        if self.recency_alpha < 0.0:
            raise SchemaError(f"loss.recency_alpha must be >= 0, got {self.recency_alpha}")
        if self.z_loss_w < 0.0:
            raise SchemaError(f"loss.z_loss_w must be >= 0, got {self.z_loss_w}")

    @property
    def effective_aux_end(self) -> float:
        return float(self.aux) if self.aux_end is None else float(self.aux_end)


@dataclass
class OptimConfig:
    kind: str = "adamw"
    lr: float = 5e-4
    lr_trunk: float = 0.0
    wd: float = 0.02
    warm: int = 500
    sched: str = "cosine"
    wsd_cd_frac: float = 0.20
    wsd_floor: float = 0.03
    allow_long_wsd: bool = False
    muon_mom: float = 0.95
    new_blocks: Tuple[str, ...] = _NEW_BLOCKS_DEFAULT
    freeze_steps: int = 0
    grad_clip: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.kind, str) or self.kind not in _VALID_OPTIM_KINDS:
            raise SchemaError(
                f"optim.kind must be one of {_VALID_OPTIM_KINDS}, got {self.kind!r}"
            )
        self.lr = _as_float(self.lr, "optim.lr")
        self.lr_trunk = _as_float(self.lr_trunk, "optim.lr_trunk")
        self.wd = _as_float(self.wd, "optim.wd")
        self.warm = _as_int(self.warm, "optim.warm")
        if not isinstance(self.sched, str) or self.sched not in _VALID_SCHEDULES:
            raise SchemaError(
                f"optim.sched must be one of {_VALID_SCHEDULES}, got {self.sched!r}"
            )
        self.wsd_cd_frac = _as_float(self.wsd_cd_frac, "optim.wsd_cd_frac")
        self.wsd_floor = _as_float(self.wsd_floor, "optim.wsd_floor")
        self.allow_long_wsd = _as_bool(self.allow_long_wsd, "optim.allow_long_wsd")
        self.muon_mom = _as_float(self.muon_mom, "optim.muon_mom")
        self.new_blocks = _coerce_str_tuple(self.new_blocks, "optim.new_blocks", allow_csv=True)
        self.freeze_steps = _as_int(self.freeze_steps, "optim.freeze_steps")
        self.grad_clip = _as_float(self.grad_clip, "optim.grad_clip")

        if self.lr <= 0.0:
            raise SchemaError(f"optim.lr must be > 0, got {self.lr}")
        if self.lr_trunk < 0.0:
            raise SchemaError(f"optim.lr_trunk must be >= 0, got {self.lr_trunk}")
        if self.wd < 0.0:
            raise SchemaError(f"optim.wd must be >= 0, got {self.wd}")
        if self.warm < 0:
            raise SchemaError(f"optim.warm must be >= 0, got {self.warm}")
        if not (0.0 < self.wsd_cd_frac < 1.0):
            raise SchemaError(f"optim.wsd_cd_frac must be in (0, 1), got {self.wsd_cd_frac}")
        if not (0.0 <= self.wsd_floor <= 1.0):
            raise SchemaError(f"optim.wsd_floor must be in [0, 1], got {self.wsd_floor}")
        if not (0.0 <= self.muon_mom < 1.0):
            raise SchemaError(f"optim.muon_mom must be in [0, 1), got {self.muon_mom}")
        if self.freeze_steps < 0:
            raise SchemaError(f"optim.freeze_steps must be >= 0, got {self.freeze_steps}")
        if self.grad_clip < 0.0:
            raise SchemaError(f"optim.grad_clip must be >= 0, got {self.grad_clip}")


@dataclass
class TrainConfig:
    epochs: float = 1.0
    stop_step: int = 0
    seed: int = 0
    ema: float = 0.999
    eval_every: int = 2500
    ckpt_every: int = 1000
    resume_auto: bool = True
    fp32_head: bool = True
    allow_bf16_head: bool = False
    vram_frac: float = 0.92
    device: str = "cuda"
    init_tag: str = ""
    init_ckpt: str = ""
    max_collapse_u: float = 150.0
    min_collapse_step: int = 4000
    allow_cross_fold_init: bool = False

    def __post_init__(self) -> None:
        self.epochs = _as_float(self.epochs, "train.epochs")
        self.stop_step = _as_int(self.stop_step, "train.stop_step")
        self.seed = _as_int(self.seed, "train.seed")
        self.ema = _as_float(self.ema, "train.ema")
        self.eval_every = _as_int(self.eval_every, "train.eval_every")
        self.ckpt_every = _as_int(self.ckpt_every, "train.ckpt_every")
        self.resume_auto = _as_bool(self.resume_auto, "train.resume_auto")
        self.fp32_head = _as_bool(self.fp32_head, "train.fp32_head")
        self.allow_bf16_head = _as_bool(self.allow_bf16_head, "train.allow_bf16_head")
        self.vram_frac = _as_float(self.vram_frac, "train.vram_frac")
        if not isinstance(self.device, str) or not self.device.strip():
            raise SchemaError(f"train.device must be non-empty str, got {self.device!r}")
        if not isinstance(self.init_tag, str):
            raise SchemaError(f"train.init_tag must be str, got {type(self.init_tag).__name__}")
        if isinstance(self.init_ckpt, Path):
            self.init_ckpt = self.init_ckpt.as_posix()
        elif not isinstance(self.init_ckpt, str):
            raise SchemaError(f"train.init_ckpt must be str, got {type(self.init_ckpt).__name__}")
        self.max_collapse_u = _as_float(self.max_collapse_u, "train.max_collapse_u")
        self.min_collapse_step = _as_int(self.min_collapse_step, "train.min_collapse_step")
        self.allow_cross_fold_init = _as_bool(
            self.allow_cross_fold_init, "train.allow_cross_fold_init"
        )

        if self.epochs <= 0.0:
            raise SchemaError(f"train.epochs must be > 0, got {self.epochs}")
        if self.stop_step < 0:
            raise SchemaError(f"train.stop_step must be >= 0, got {self.stop_step}")
        if not (0.0 <= self.ema < 1.0):
            raise SchemaError(f"train.ema must be in [0, 1), got {self.ema}")
        if self.eval_every < 0 or self.ckpt_every < 0:
            raise SchemaError("train.eval_every and train.ckpt_every must be >= 0")
        if not (0.0 < self.vram_frac <= 1.0):
            raise SchemaError(f"train.vram_frac must be in (0, 1], got {self.vram_frac}")
        if self.max_collapse_u <= 0.0:
            raise SchemaError(f"train.max_collapse_u must be > 0, got {self.max_collapse_u}")
        if self.min_collapse_step < 0:
            raise SchemaError(f"train.min_collapse_step must be >= 0, got {self.min_collapse_step}")


@dataclass
class EvalConfig:
    regimes: Tuple[str, ...] = ("L", "G", "P", "PrealOLD")
    eval_test: bool = False
    # G1 contract / OOF-intent marker read by G1.full_export_s1_leak and cmd_export_oof (not a training-loop switch).
    export_s1: bool = False
    cells: int = 16000
    max_b: int = 256

    def __post_init__(self) -> None:
        self.regimes = _coerce_str_tuple(self.regimes, "eval.regimes", allow_csv=True)
        bad = [r for r in self.regimes if r not in VALID_REGIMES]
        if bad:
            raise SchemaError(
                f"eval.regimes contains invalid regimes {bad}; expected subset of {VALID_REGIMES}"
            )
        self.eval_test = _as_bool(self.eval_test, "eval.eval_test")
        self.export_s1 = _as_bool(self.export_s1, "eval.export_s1")
        self.cells = _as_int(self.cells, "eval.cells")
        self.max_b = _as_int(self.max_b, "eval.max_b")
        if self.cells < 1 or self.max_b < 1:
            raise SchemaError(f"eval.cells ({self.cells}) and eval.max_b ({self.max_b}) must be >= 1")


@dataclass
class GateConfig:
    gate_regime: str = "G"
    private_regimes: Tuple[str, ...] = ("PrealOLD", "P")
    min_A_se: float = 2.0
    min_plus_se: float = 1.0
    require_both_days_pos: bool = True
    max_member_g_drop_u: float = 20.0
    max_psi: float = 0.002

    def __post_init__(self) -> None:
        if not isinstance(self.gate_regime, str) or self.gate_regime not in VALID_REGIMES:
            raise SchemaError(
                f"gate.gate_regime={self.gate_regime!r} invalid; expected one of {VALID_REGIMES}"
            )
        self.private_regimes = _coerce_str_tuple(
            self.private_regimes, "gate.private_regimes", allow_csv=True
        )
        bad = [r for r in self.private_regimes if r not in VALID_REGIMES]
        if bad:
            raise SchemaError(
                f"gate.private_regimes contains invalid regimes {bad}; expected subset of {VALID_REGIMES}"
            )
        self.min_A_se = _as_float(self.min_A_se, "gate.min_A_se")
        self.min_plus_se = _as_float(self.min_plus_se, "gate.min_plus_se")
        self.require_both_days_pos = _as_bool(
            self.require_both_days_pos, "gate.require_both_days_pos"
        )
        self.max_member_g_drop_u = _as_float(self.max_member_g_drop_u, "gate.max_member_g_drop_u")
        self.max_psi = _as_float(self.max_psi, "gate.max_psi")
        if self.min_A_se < 0.0 or self.min_plus_se < 0.0 or self.max_member_g_drop_u < 0.0:
            raise SchemaError("gate SE and drop thresholds must be >= 0")
        if self.max_psi <= 0.0:
            raise SchemaError(f"gate.max_psi must be > 0, got {self.max_psi}")


@dataclass
class ExperimentConfig:
    tag: str = "exp_default"
    description: str = ""
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    causal: CausalConfig = field(default_factory=CausalConfig)
    beh_manifolds: Tuple[BehManifoldConfig, ...] = ()
    extra_features: Tuple[ExtraFeatureConfig, ...] = ()
    model: ModelConfig = field(default_factory=ModelConfig)
    pos_bias: PosBiasConfig = field(default_factory=PosBiasConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    ideas: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.tag, str) or not self.tag or any(ch.isspace() for ch in self.tag):
            raise SchemaError(f"tag must be a non-empty string without whitespace, got {self.tag!r}")
        if not isinstance(self.description, str):
            raise SchemaError(f"description must be str, got {type(self.description).__name__}")

        self.paths = _construct_dataclass(PathConfig, self.paths, "paths")
        self.data = _construct_dataclass(DataConfig, self.data, "data")
        self.causal = _construct_dataclass(CausalConfig, self.causal, "causal")
        self.model = _construct_dataclass(ModelConfig, self.model, "model")
        self.pos_bias = _construct_dataclass(PosBiasConfig, self.pos_bias, "pos_bias")
        self.loss = _construct_dataclass(LossConfig, self.loss, "loss")
        self.optim = _construct_dataclass(OptimConfig, self.optim, "optim")
        self.train = _construct_dataclass(TrainConfig, self.train, "train")
        self.eval = _construct_dataclass(EvalConfig, self.eval, "eval")
        self.gate = _construct_dataclass(GateConfig, self.gate, "gate")

        if not isinstance(self.beh_manifolds, (tuple, list)):
            raise SchemaError(
                f"beh_manifolds must be a list or tuple, got {type(self.beh_manifolds).__name__}"
            )
        self.beh_manifolds = tuple(
            _construct_dataclass(BehManifoldConfig, item, f"beh_manifolds[{i}]")
            for i, item in enumerate(self.beh_manifolds)
        )
        bm_names = [b.name for b in self.beh_manifolds]
        if len(set(bm_names)) != len(bm_names):
            raise SchemaError(f"Duplicate beh_manifolds names: {bm_names}")

        if not isinstance(self.extra_features, (tuple, list)):
            raise SchemaError(
                f"extra_features must be a list or tuple, got {type(self.extra_features).__name__}"
            )
        self.extra_features = tuple(
            _construct_dataclass(ExtraFeatureConfig, item, f"extra_features[{i}]")
            for i, item in enumerate(self.extra_features)
        )
        ef_names = [e.name for e in self.extra_features]
        if len(set(ef_names)) != len(ef_names):
            raise SchemaError(f"Duplicate extra_features names: {ef_names}")

        self.ideas = _coerce_str_tuple(self.ideas, "ideas")
        self.validate()

    def validate(self) -> "ExperimentConfig":
        """Enforce all 8 cross-section contract invariants.

        Contracts:
          1. ``data.feeds_all`` <-> ``data.feed_set == "full"`` bijection
             (prevents silently zeroing 28.8M content embeddings on days 0..4).
          2. Exact ``causal.expected_caus_dim`` match against ``compute_caus_dim(causal.blocks)``
             plus mandatory ``prehist`` & ``seqar`` (236c parity) for ``gen3`` / ``gen4_w2``.
          3. WSD schedule (``optim.sched == "wsd"`` or ``optim.kind == "muon_wsd"``) on non-full
             data (``feeds_all=False``) hard-caps ``train.epochs <= 3.5`` unless
             ``optim.allow_long_wsd=True`` (prevents W6_FV -1,565u collapse).
          4. ``use_fast_lut=True`` mandatory for every active CPU behavioral manifold
             (``dir_path`` non-empty, ``use_gpu_store=False``) unless ``allow_slow_lut=True``.
          5. ``causal.prv_drop`` requires ``F5V2_TRIO`` in ``prv_drop_cols``, forbids stale
             ``"f5v2_stay"``, caps ``prv_drop <= 0.95``, and ``loss.distill_w > 0`` requires
             ``loss.teacher_path``.
          6. ``train.fp32_head=True`` mandatory unless ``train.allow_bf16_head=True``
             (prevents BF16 logit ties and pessimistic NDCG collapse).
          7. Zero-leak user-fold init guard: when ``data.user_fold`` is set and
             ``train.init_tag`` / ``train.init_ckpt`` is provided, blocks opposite-fold or
             unfolded warm-starts with ``LeakageDetectedError`` unless
             ``train.allow_cross_fold_init=True``.
          8. Forbids silent no-op ``loss.aux_end != loss.aux`` under non-WSD schedules
             (``LRScheduler.cooldown_aux_weight`` only anneals during WSD cooldown).
        """
        # Contract #1: feeds_all <-> feed_set == "full"
        if self.data.feeds_all and self.data.feed_set != "full":
            raise ContractViolationError(
                f"[CONTRACT #1] data.feeds_all=True strictly requires data.feed_set='full' "
                f"({EMB_ROWS_FULL:,} emb rows), got feed_set={self.data.feed_set!r} "
                "(would silently zero 28.8M content embeddings on days 0..4)!"
            )
        if (not self.data.feeds_all) and self.data.feed_set == "full":
            raise ContractViolationError(
                "[CONTRACT #1] data.feed_set='full' strictly requires data.feeds_all=True "
                f"({TRAIN_FEEDS_FULL:,} feeds, {EMB_ROWS_FULL:,} emb rows)!"
            )

        # Contract #2: Causal blocks, exact expected_caus_dim, and gen3/gen4_w2 236c parity
        if self.causal.enabled:
            calc_dim = compute_caus_dim(self.causal.blocks)
            if self.causal.expected_caus_dim != 0 and self.causal.expected_caus_dim != calc_dim:
                raise ContractViolationError(
                    f"[CONTRACT #2] causal.expected_caus_dim={self.causal.expected_caus_dim} != "
                    f"computed {calc_dim} from causal.blocks={self.causal.blocks}"
                )
            if self.model.family in ("gen3", "gen4_w2"):
                has_prehist = "prehist" in self.causal.blocks
                has_seqar = ("seqar" in self.causal.blocks) or ("seq_ar" in self.causal.blocks)
                if not (has_prehist and has_seqar):
                    missing = []
                    if not has_prehist:
                        missing.append("prehist")
                    if not has_seqar:
                        missing.append("seqar")
                    raise ContractViolationError(
                        f"[CONTRACT #2] model.family={self.model.family!r} requires {missing} in "
                        f"causal.blocks (236c parity; got {self.causal.blocks})"
                    )
        elif self.causal.expected_caus_dim != 0:
            raise ContractViolationError(
                f"[CONTRACT #2] causal.expected_caus_dim={self.causal.expected_caus_dim} requires "
                "causal.enabled=True"
            )

        # Contract #3: WSD schedule collapse cap on d5s1 / non-full feeds
        uses_wsd = (self.optim.sched == "wsd") or (self.optim.kind == "muon_wsd")
        if (
            uses_wsd
            and (not self.data.feeds_all)
            and self.train.epochs > 3.5
            and (not self.optim.allow_long_wsd)
        ):
            raise ContractViolationError(
                f"[CONTRACT #3] WSD schedule (kind={self.optim.kind!r}, sched={self.optim.sched!r}) "
                f"on non-full feeds (feed_set={self.data.feed_set!r}, feeds_all=False) with "
                f"train.epochs={self.train.epochs} > 3.5 caused W6_FV -1,565u collapse. "
                "Use epochs <= 3.5 or set optim.allow_long_wsd=True explicitly."
            )

        # Contract #4: FAST_BEH_LUT mandatory for active CPU behavioral manifolds
        for bm in self.beh_manifolds:
            if bm.dir_path and (not bm.use_fast_lut) and (not bm.allow_slow_lut) and (not bm.use_gpu_store):
                raise ContractViolationError(
                    f"[CONTRACT #4] beh_manifolds[{bm.name!r}] has dir_path={bm.dir_path!r} with "
                    "use_fast_lut=False and use_gpu_store=False (~3x slower CPU lookup). "
                    "Set use_fast_lut=True or explicitly allow_slow_lut=True."
                )

        # Contract #5: PRV_DROP + F5V2_TRIO + no stale "f5v2_stay" + distillation teacher_path
        if "f5v2_stay" in self.causal.prv_drop_cols:
            raise ContractViolationError(
                "[CONTRACT #5] Stale typo 'f5v2_stay' forbidden in causal.prv_drop_cols; "
                f"use F5V2_TRIO={F5V2_TRIO}."
            )
        if not (0.0 <= self.causal.prv_drop <= 0.95):
            raise ContractViolationError(
                f"[CONTRACT #5] causal.prv_drop={self.causal.prv_drop} out of [0.0, 0.95]"
            )
        if self.causal.enabled and self.causal.prv_drop > 0.0:
            missing_trio = [c for c in F5V2_TRIO if c not in self.causal.prv_drop_cols]
            if missing_trio:
                raise ContractViolationError(
                    f"[CONTRACT #5] causal.prv_drop={self.causal.prv_drop} > 0 requires all "
                    f"F5V2_TRIO columns in causal.prv_drop_cols; missing {missing_trio}"
                )
        if self.loss.distill_w > 0.0 and not self.loss.teacher_path.strip():
            raise ContractViolationError(
                f"[CONTRACT #5] loss.distill_w={self.loss.distill_w} > 0 requires loss.teacher_path"
            )

        # Contract #6: FP32 ranking output head mandatory unless explicitly overridden
        if (not self.train.fp32_head) and (not self.train.allow_bf16_head):
            raise ContractViolationError(
                "[CONTRACT #6] train.fp32_head=False risks BF16 score ties and pessimistic NDCG "
                "degradation. Keep train.fp32_head=True or set train.allow_bf16_head=True explicitly."
            )

        # Contract #7: Zero-leak user-fold warm-start guard
        if self.data.user_fold.strip():
            fold_info = parse_user_fold_spec(self.data.user_fold)
            init_ref = self.train.init_tag.strip() or (
                Path(self.train.init_ckpt.strip()).stem if self.train.init_ckpt.strip() else ""
            )
            if fold_info is not None and init_ref and (not self.train.allow_cross_fold_init):
                init_l = init_ref.lower()
                markers = _fold_markers_for_guard(fold_info)
                opp = _opp_markers_for_guard(fold_info)
                hit_opp = [m for m in sorted(opp) if _has_boundary_marker(init_l, m)]
                if hit_opp:
                    raise LeakageDetectedError(
                        f"[CONTRACT #7] Cross-fold init leak detected: data.user_fold="
                        f"{fold_info['raw']!r} received opposite-fold init {init_ref!r} "
                        f"(matched {hit_opp}). Set train.allow_cross_fold_init=True to override."
                    )
                if not any(_has_boundary_marker(init_l, m) for m in markers):
                    raise LeakageDetectedError(
                        f"[CONTRACT #7] Fold-leak guard blocked unfolded/mismatched init "
                        f"{init_ref!r} for data.user_fold={fold_info['raw']!r} "
                        f"(expected a marker in {sorted(markers)}). Train a fold-isolated "
                        "Stage-1 checkpoint, clear init_tag/init_ckpt, or set "
                        "train.allow_cross_fold_init=True."
                    )

        # Contract #8: Forbid silent no-op loss.aux_end under non-WSD schedules
        if (
            self.optim.sched != "wsd"
            and self.loss.aux_end is not None
            and abs(self.loss.aux_end - self.loss.aux) > 1e-12
        ):
            raise SchemaError(
                f"[CONTRACT #8] loss.aux_end={self.loss.aux_end} != loss.aux={self.loss.aux} "
                f"is a silent no-op under non-WSD schedule optim.sched={self.optim.sched!r} "
                "(LRScheduler.cooldown_aux_weight only anneals during WSD cooldown). "
                "Set loss.aux_end=None, match loss.aux_end == loss.aux, or use optim.sched='wsd'."
            )

        return self

    @property
    def effective_caus_dim(self) -> int:
        return self.causal.computed_dim

    @property
    def expected_train_feeds(self) -> Optional[int]:
        if self.data.feeds_all:
            return TRAIN_FEEDS_FULL
        if self.data.feed_set == "d5s1":
            return TRAIN_FEEDS_D5S1
        return None

    @property
    def expected_emb_rows(self) -> Optional[int]:
        if self.data.feeds_all:
            return EMB_ROWS_FULL
        if self.data.feed_set == "d5s1":
            return EMB_ROWS_D5S1
        return None

    @property
    def expected_symcand_sha(self) -> str:
        return SYMCAND_SHA_RF1FIX if self.causal.symcand_mode == "rf1fix" else SYMCAND_SHA_OLD

    def to_dict(self) -> Dict[str, Any]:
        """Convert this config into a plain JSON-serializable nested dict."""
        d = _to_plain(self)
        # Preserve bit-exact config_hash() on all existing configs when opt-in z_loss_w == 0.0.
        loss_d = d.get("loss")
        if isinstance(loss_d, dict) and float(loss_d.get("z_loss_w", 0.0)) == 0.0:
            loss_d.pop("z_loss_w", None)
        # Preserve bit-exact config_hash() on all existing configs when opt-in mask_cols/mask_cols_p/feed_level are defaults.
        ef_list = d.get("extra_features")
        if isinstance(ef_list, list):
            for ef_d in ef_list:
                if isinstance(ef_d, dict):
                    if not ef_d.get("mask_cols"):
                        ef_d.pop("mask_cols", None)
                    if float(ef_d.get("mask_cols_p", 1.0)) == 1.0:
                        ef_d.pop("mask_cols_p", None)
                    if not bool(ef_d.get("feed_level", False)):
                        ef_d.pop("feed_level", None)
        # Preserve bit-exact config_hash() on all existing configs when opt-in dcn_out_ln is False.
        model_d = d.get("model")
        if isinstance(model_d, dict) and not bool(model_d.get("dcn_out_ln", False)):
            model_d.pop("dcn_out_ln", None)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExperimentConfig":
        """Construct and validate an ``ExperimentConfig`` from a nested dict."""
        if not isinstance(data, Mapping):
            raise SchemaError(f"ExperimentConfig.from_dict expects a mapping, got {type(data).__name__}")
        allowed = {f.name for f in fields(cls)}
        unknown = sorted(set(data.keys()) - allowed)
        if unknown:
            raise SchemaError(f"Unknown top-level ExperimentConfig fields: {unknown}")
        return cls(**dict(data))

    def to_json(self, path: Optional[Union[str, Path]] = None) -> str:
        """Serialize to formatted JSON; optionally write atomically to ``path``."""
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"
        if path is not None:
            dst = Path(path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.parent / f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp"
            try:
                with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
                    fp.write(text)
                    fp.flush()
                    os.fsync(fp.fileno())
                os.replace(tmp, dst)
            except BaseException:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                raise
        return text

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ExperimentConfig":
        """Load and strictly validate an ``ExperimentConfig`` from a JSON file."""
        p = Path(path)
        with open(p, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        return cls.from_dict(data)

    def with_overrides(self, patch_dict: Mapping[str, Any]) -> "ExperimentConfig":
        """Return a new validated config with dot-notation and/or nested overrides applied."""
        if not isinstance(patch_dict, Mapping):
            raise SchemaError(f"with_overrides expects a mapping, got {type(patch_dict).__name__}")
        merged = _deep_copy_json_obj(self.to_dict())
        for k, v in patch_dict.items():
            _apply_override_key(merged, str(k), v)
        return type(self).from_dict(merged)

    def config_hash(self) -> str:
        """Return deterministic 16-hex SHA-256 fingerprint of this config."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "PathConfig",
    "DataConfig",
    "CausalConfig",
    "BehManifoldConfig",
    "ExtraFeatureConfig",
    "ModelConfig",
    "PosBiasConfig",
    "LossConfig",
    "OptimConfig",
    "TrainConfig",
    "EvalConfig",
    "GateConfig",
    "ExperimentConfig",
    "parse_user_fold_spec",
]
