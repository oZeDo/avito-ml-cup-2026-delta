"""Multi-regime checkpoint evaluation and explicit ``PrealGAP`` view builder.

Zero silent fallbacks: every requested evaluation regime MUST resolve to an
explicit, existing directory or block manifest on disk. Missing roots or files
raise ``FileNotFoundError`` immediately rather than substituting ``G`` for ``P``
or silently skipping ``test``.
"""

from __future__ import annotations

import datetime as _dt
import gc
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.config import ExperimentConfig
from ..core.metrics import FeedMetricContext, summarize_predictions
from ..core.provenance import atomic_write_json, head1m_sha16
from ..core.types import BASE_CORE_BLOCKS, LeakageDetectedError, SchemaError, VALID_REGIMES

_LOG = logging.getLogger(__name__)

# Canonical block routing for the explicit PrealGAP validation view.
PREAL_GAP_INVAL_BLOCKS: Tuple[str, ...] = ("f5r", "f5v2", "v3kn", "p4live")
PREAL_GAP_GAP14_BLOCKS: Tuple[str, ...] = ("uk_c", "oc_c", "fs_c", "tm_c", "prehist")
PREAL_GAP_SYM_BLOCKS: Tuple[str, ...] = ("symvt", "symcand")
PREAL_GAP_OPTIONAL_BASE_BLOCKS: Tuple[str, ...] = (
    "p4own",
    "p5own",
    "p6zero",
    "seqar",
    "rf_split",
)


def _resolve_block_file(root: Path, block: str) -> Tuple[Path, Path]:
    """Locate ``<block>.npy`` inside ``root`` or ``root/val`` without silent fallback."""
    direct = root / f"{block}.npy"
    if direct.is_file():
        return root.resolve(), direct.resolve()
    val_sub = root / "val" / f"{block}.npy"
    if val_sub.is_file():
        return (root / "val").resolve(), val_sub.resolve()
    raise FileNotFoundError(
        f"PrealGAP block {block!r} not found at {direct} or {val_sub}"
    )


def _is_within_root(child: Path, parent: Path) -> bool:
    """Return True iff resolved ``child`` equals or lies inside resolved ``parent``."""
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def build_preal_gap_view(
    base_causal_root: Union[str, Path],
    inval_root: Union[str, Path],
    gap14_root: Union[str, Path],
    val_sym_root: Optional[Union[str, Path]] = None,
    *,
    allow_val_sym_leak: bool = True,
    zero_sym_blocks: bool = False,
) -> Dict[str, Any]:
    """Build an explicit ``PrealGAP`` block-to-path manifest with zero silent fallbacks.

    Block routing:
      - ``f5r, f5v2, v3kn, p4live`` -> ``inval_root``
      - ``uk_c, oc_c, fs_c, tm_c, prehist`` -> ``gap14_root``
      - ``symvt, symcand`` -> ``val_sym_root`` (defaults to ``<base_causal_root>/val``)
      - Optional remaining blocks (``p4own, p5own, p6zero, seqar, rf_split``) are
        included from ``<base_causal_root>/val`` when present.

    Leakage guard:
      - Whenever ``symvt/symcand`` resolve outside ``gap14_root`` (e.g., ``all5/val``,
        which spans ``val+test 26-29.09``) and ``zero_sym_blocks=False``, the manifest
        sets ``sym_leak_warning=True`` and ``sym_source="val_outside_gap14"``.
      - Setting ``allow_val_sym_leak=False`` raises ``LeakageDetectedError`` in that
        case unless ``zero_sym_blocks=True`` (``PrealGAP_CLEAN``: masks ``symvt/symcand``
        to ``NaN`` at inference time) or ``val_sym_root`` lies inside ``gap14_root``.

    Raises:
        FileNotFoundError: If any required root or required block ``.npy`` file is missing.
        LeakageDetectedError: If ``allow_val_sym_leak=False``, ``zero_sym_blocks=False``,
            and ``symvt/symcand`` resolve outside ``gap14_root``.
    """
    base_root = Path(base_causal_root)
    inv_root = Path(inval_root)
    g14_root = Path(gap14_root)
    sym_root = Path(val_sym_root) if val_sym_root is not None else (base_root / "val")

    for label, path_obj in (
        ("base_causal_root", base_root),
        ("inval_root", inv_root),
        ("gap14_root", g14_root),
        ("val_sym_root", sym_root),
    ):
        if not path_obj.is_dir():
            raise FileNotFoundError(
                f"PrealGAP {label} directory does not exist: {path_obj}"
            )

    block_dirs: Dict[str, str] = {}
    block_paths: Dict[str, str] = {}
    groups: Dict[str, List[str]] = {
        "inval": [],
        "gap14": [],
        "val_sym": [],
        "base_val": [],
    }

    for blk in PREAL_GAP_INVAL_BLOCKS:
        bdir, bpath = _resolve_block_file(inv_root, blk)
        block_dirs[blk] = bdir.as_posix()
        block_paths[blk] = bpath.as_posix()
        groups["inval"].append(blk)

    for blk in PREAL_GAP_GAP14_BLOCKS:
        bdir, bpath = _resolve_block_file(g14_root, blk)
        block_dirs[blk] = bdir.as_posix()
        block_paths[blk] = bpath.as_posix()
        groups["gap14"].append(blk)

    sym_resolved_dirs: List[Path] = []
    for blk in PREAL_GAP_SYM_BLOCKS:
        bdir, bpath = _resolve_block_file(sym_root, blk)
        block_dirs[blk] = bdir.as_posix()
        block_paths[blk] = bpath.as_posix()
        groups["val_sym"].append(blk)
        sym_resolved_dirs.append(bdir)

    sym_in_gap14 = all(_is_within_root(d, g14_root) for d in sym_resolved_dirs)
    if zero_sym_blocks:
        sym_source = "zeroed_nan"
        sym_leak_warning = False
    elif sym_in_gap14:
        sym_source = "gap14"
        sym_leak_warning = False
    else:
        sym_source = "val_outside_gap14"
        sym_leak_warning = True
        if not allow_val_sym_leak:
            raise LeakageDetectedError(
                f"PrealGAP symvt/symcand resolved outside gap14_root ({g14_root.resolve()}): "
                f"{[d.as_posix() for d in sym_resolved_dirs]}. "
                "Provide a gap14-built val_sym_root, pass zero_sym_blocks=True for leak-free "
                "PrealGAP_CLEAN evaluation, or explicitly opt in with allow_val_sym_leak=True."
            )
        _LOG.warning(
            "PrealGAP symvt/symcand resolved outside gap14_root (%s -> %s); "
            "treat PrealGAP as an optimistic upper-bound proxy or enable zero_sym_blocks=True.",
            g14_root.resolve().as_posix(),
            sym_root.resolve().as_posix(),
        )

    base_val_dir = (base_root / "val") if (base_root / "val").is_dir() else base_root
    for blk in PREAL_GAP_OPTIONAL_BASE_BLOCKS:
        cand = base_val_dir / f"{blk}.npy"
        if cand.is_file():
            block_dirs[blk] = base_val_dir.resolve().as_posix()
            block_paths[blk] = cand.resolve().as_posix()
            groups["base_val"].append(blk)

    return {
        "regime": "PrealGAP",
        "base_causal_root": base_root.resolve().as_posix(),
        "inval_root": inv_root.resolve().as_posix(),
        "gap14_root": g14_root.resolve().as_posix(),
        "val_sym_root": sym_root.resolve().as_posix(),
        "sym_source": sym_source,
        "sym_leak_warning": bool(sym_leak_warning),
        "zero_sym_blocks": bool(zero_sym_blocks),
        "zero_blocks": list(PREAL_GAP_SYM_BLOCKS) if zero_sym_blocks else [],
        "block_dirs": block_dirs,
        "block_paths": block_paths,
        "groups": groups,
    }


def _atomic_save_npy(path: Path, arr: np.ndarray) -> Path:
    """Atomically write a numpy array via sibling temp file + ``os.replace``."""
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


def _summarize_test_predictions(scores: np.ndarray, regime: str = "test") -> Dict[str, Any]:
    sf = np.asarray(scores, dtype=np.float64).ravel()
    if sf.size > 0 and not np.isfinite(sf).all():
        raise ValueError(f"Non-finite values in {regime!r} predictions")
    if sf.size > 0:
        qs = np.quantile(sf, [0.0, 0.0001, 0.01, 0.5, 0.99, 0.9999, 1.0])
        logits_q = [float(x) for x in qs]
        spike_warn = bool((qs[0] < -12.0) or (qs[-1] > 12.0))
        mean_v = float(sf.mean())
        std_v = float(sf.std())
    else:
        logits_q = [float("nan")] * 7
        spike_warn = False
        mean_v = float("nan")
        std_v = float("nan")
    return {
        "regime": str(regime),
        "n_rows": int(sf.size),
        "mean": mean_v,
        "std": std_v,
        "logits_q": logits_q,
        "spike_warn": spike_warn,
    }


class MultiRegimeEvaluator:
    """Evaluate a checkpoint or model across explicit regimes with zero silent fallbacks.

    Writes ``<tag>_<regime>.npy`` (float32) and ``<tag>_<regime>.meta.json`` for every
    evaluated regime, recording ``ckpt_sha16``, ``config_hash``, ``regime``, ``rows``,
    ``metrics``, and UTC ``timestamp``.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        ckpt_path: Optional[Union[str, Path]] = None,
        model: Any = None,
        out_dir: Optional[Union[str, Path]] = None,
        regime_roots: Optional[Mapping[str, Union[str, Path, Mapping[str, Any]]]] = None,
        predict_fn: Optional[Callable[[str, Any], np.ndarray]] = None,
        device: Optional[str] = None,
        allow_val_sym_leak: bool = True,
        zero_sym_blocks: bool = False,
    ) -> None:
        self.config = config
        self.ckpt_path: Optional[Path] = Path(ckpt_path) if ckpt_path is not None else None
        self.model = model
        self.out_dir: Path = Path(out_dir) if out_dir is not None else Path(config.paths.out_dir)
        self.predict_fn = predict_fn
        self.device = device or config.train.device
        self.allow_val_sym_leak: bool = bool(allow_val_sym_leak)
        self.zero_sym_blocks: bool = bool(zero_sym_blocks)

        # Merge explicit regime_roots (explicit arg takes precedence over config.paths.regime_roots).
        merged_roots: Dict[str, Union[str, Dict[str, Any]]] = {}
        for k, v in config.paths.regime_roots.items():
            merged_roots[str(k)] = str(v)
        if regime_roots is not None:
            for k, v in regime_roots.items():
                if isinstance(v, Mapping):
                    merged_roots[str(k)] = dict(v)
                else:
                    merged_roots[str(k)] = Path(v).as_posix()
        self.regime_roots: Dict[str, Union[str, Dict[str, Any]]] = merged_roots

    def resolve_regime_root(self, regime: str) -> Union[Path, Dict[str, Any]]:
        """Resolve and strictly verify the root/manifest for ``regime``.

        Never substitutes one regime for another (e.g. ``G`` -> ``P``). Raises
        ``FileNotFoundError`` immediately if the regime root or any required file
        is missing.
        """
        if regime not in VALID_REGIMES:
            raise SchemaError(
                f"Invalid regime {regime!r}; expected one of {VALID_REGIMES}"
            )

        if regime in self.regime_roots:
            entry = self.regime_roots[regime]
            if isinstance(entry, str) and entry.lower().endswith(".json"):
                jp = Path(entry)
                if not jp.is_file():
                    raise FileNotFoundError(
                        f"Configured JSON manifest for regime {regime!r} does not exist: {jp}"
                    )
                with open(jp, "r", encoding="utf-8") as fp:
                    entry = json.load(fp)
            if isinstance(entry, Mapping):
                block_paths = entry.get("block_paths")
                if not isinstance(block_paths, Mapping) or not block_paths:
                    raise FileNotFoundError(
                        f"Regime {regime!r} manifest is missing non-empty 'block_paths'"
                    )
                missing = [
                    f"{blk}:{fp}"
                    for blk, fp in block_paths.items()
                    if not Path(str(fp)).is_file()
                ]
                if missing:
                    raise FileNotFoundError(
                        f"Regime {regime!r} manifest has missing block files: {missing}"
                    )
                out_entry = dict(entry)
                if regime == "PrealGAP":
                    out_entry = self._enforce_preal_gap_manifest_guard(out_entry)
                return out_entry
            p = Path(entry)
            if not p.exists():
                raise FileNotFoundError(
                    f"Configured root for regime {regime!r} does not exist: {p} "
                    "(zero silent fallbacks permitted)"
                )
            resolved_p = p.resolve()
            if regime == "PrealGAP" and self.config.causal.enabled:
                self._enforce_preal_gap_dir_guard(resolved_p)
            return resolved_p

        if self.config.causal.enabled:
            if regime == "PrealGAP" and self.config.paths.causal_root:
                base_root = Path(self.config.paths.causal_root)
                return build_preal_gap_view(
                    base_causal_root=base_root,
                    inval_root=base_root / "inval",
                    gap14_root=base_root / "gap14",
                    val_sym_root=base_root / "val",
                    allow_val_sym_leak=self.allow_val_sym_leak,
                    zero_sym_blocks=self.zero_sym_blocks,
                )
            raise FileNotFoundError(
                f"No explicit regime_root configured for causal regime {regime!r}. "
                f"Configured regimes: {sorted(self.regime_roots)}. "
                "Silent fallback between regimes is strictly forbidden."
            )

        # Non-causal model: verify the underlying cache split directory exists explicitly.
        split_name = "test" if regime == "test" else "val"
        split_dir = Path(self.config.paths.cache_dir) / split_name
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Cache split directory for regime {regime!r} ({split_name}) "
                f"does not exist: {split_dir}"
            )
        return split_dir.resolve()

    def _enforce_preal_gap_manifest_guard(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Validate/normalize symvt/symcand leak metadata on an explicit PrealGAP manifest."""
        out = dict(entry)
        if self.zero_sym_blocks or out.get("zero_sym_blocks", False):
            out["zero_sym_blocks"] = True
            out["zero_blocks"] = list(out.get("zero_blocks") or PREAL_GAP_SYM_BLOCKS)
            out["sym_source"] = "zeroed_nan"
            out["sym_leak_warning"] = False
            return out

        g14_root: Optional[Path] = None
        if out.get("gap14_root"):
            g14_root = Path(str(out["gap14_root"]))
        elif self.config.paths.causal_root:
            g14_root = Path(self.config.paths.causal_root) / "gap14"

        bdirs = out.get("block_dirs") if isinstance(out.get("block_dirs"), Mapping) else {}
        bpaths = out.get("block_paths") if isinstance(out.get("block_paths"), Mapping) else {}
        sym_dirs: List[Path] = []
        for blk in PREAL_GAP_SYM_BLOCKS:
            if blk in bdirs:
                sym_dirs.append(Path(str(bdirs[blk])))
            elif blk in bpaths:
                sym_dirs.append(Path(str(bpaths[blk])).parent)

        if sym_dirs:
            if g14_root is not None:
                sym_in_gap14 = all(_is_within_root(d, g14_root) for d in sym_dirs)
            else:
                sym_in_gap14 = all("gap14" in d.resolve().parts for d in sym_dirs)
        else:
            sym_in_gap14 = not bool(out.get("sym_leak_warning", False))

        leaked = bool(out.get("sym_leak_warning", False)) or (not sym_in_gap14)
        out["zero_sym_blocks"] = False
        out["zero_blocks"] = []
        if leaked:
            out["sym_leak_warning"] = True
            out["sym_source"] = str(out.get("sym_source") or "val_outside_gap14")
            if not self.allow_val_sym_leak:
                raise LeakageDetectedError(
                    f"Explicit PrealGAP manifest resolves symvt/symcand outside gap14 "
                    f"(sym_dirs={[d.as_posix() for d in sym_dirs]}, sym_source={out['sym_source']!r}) "
                    "while allow_val_sym_leak=False. Pass zero_sym_blocks=True or gap14 sym blocks."
                )
            _LOG.warning(
                "Explicit PrealGAP manifest resolves symvt/symcand outside gap14 (%s); "
                "treat PrealGAP as an optimistic upper-bound proxy or pass zero_sym_blocks=True.",
                [d.as_posix() for d in sym_dirs],
            )
        else:
            out["sym_leak_warning"] = False
            out["sym_source"] = str(out.get("sym_source") or "gap14")
        return out

    def _enforce_preal_gap_dir_guard(self, resolved_dir: Path) -> bool:
        """Guard plain directory regime_roots={'PrealGAP': '...'} against sym leak bypass.

        Returns True iff sym_leak_warning applies (outside gap14 and not zero_sym_blocks).
        """
        if self.zero_sym_blocks:
            return False
        g14_root = (
            (Path(self.config.paths.causal_root) / "gap14")
            if self.config.paths.causal_root
            else None
        )
        if g14_root is not None:
            in_gap14 = _is_within_root(resolved_dir, g14_root)
        else:
            in_gap14 = "gap14" in resolved_dir.resolve().parts
        if not in_gap14:
            if not self.allow_val_sym_leak:
                raise LeakageDetectedError(
                    f"Explicit PrealGAP directory root {resolved_dir.as_posix()!r} lies outside "
                    f"gap14 ({g14_root.resolve().as_posix() if g14_root is not None else 'gap14'}) "
                    "while allow_val_sym_leak=False. Pass zero_sym_blocks=True or a gap14 directory."
                )
            _LOG.warning(
                "Explicit PrealGAP directory root %s lies outside gap14; "
                "treat PrealGAP as an optimistic upper-bound proxy or pass zero_sym_blocks=True.",
                resolved_dir.as_posix(),
            )
            return True
        return False

    def _detect_preal_gap_extra_aliases(self) -> Dict[str, str]:
        """Return {extra_name: aliased_path} for extra_features aliasing PrealGAP to another regime."""
        aliased: Dict[str, str] = {}
        for ef in self.config.extra_features:
            rp = getattr(ef, "regime_paths", None) or {}
            pg_raw = rp.get("PrealGAP")
            if not pg_raw:
                continue
            pg_path = Path(str(pg_raw))
            pg_low = pg_path.name.lower()
            is_alias = ("prealold" in pg_low) or pg_low.endswith(("_val_g.npy", "_val_l.npy", "_val_p.npy"))
            if not is_alias:
                try:
                    pg_res = pg_path.resolve()
                except OSError:
                    pg_res = pg_path
                for other_reg in ("PrealOLD", "P", "G", "L"):
                    o_raw = rp.get(other_reg)
                    if o_raw:
                        try:
                            if Path(str(o_raw)).resolve() == pg_res:
                                is_alias = True
                                break
                        except OSError:
                            if str(o_raw) == str(pg_raw):
                                is_alias = True
                                break
            if is_alias:
                aliased[str(ef.name)] = pg_path.as_posix()
        return aliased

    def _validate_all_regimes_upfront(
        self, regimes: Sequence[str]
    ) -> Dict[str, Union[Path, Dict[str, Any]]]:
        resolved: Dict[str, Union[Path, Dict[str, Any]]] = {}
        for r in regimes:
            resolved[r] = self.resolve_regime_root(r)
        return resolved

    @staticmethod
    def _close_runtime_cache(cache: Optional[Dict[str, Any]]) -> None:
        if not cache:
            return
        objs: List[Any] = []
        if cache.get("beh_router") is not None:
            objs.append(cache["beh_router"])
        for es in cache.get("extra_stores") or ():
            objs.append(es)
        for sp in (cache.get("splits") or {}).values():
            objs.append(sp)
        for obj in objs:
            close_fn = getattr(obj, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if isinstance(cache.get("splits"), dict):
            cache["splits"].clear()
        if isinstance(cache.get("emb_tables"), dict):
            cache["emb_tables"].clear()
        if isinstance(cache.get("batchers"), dict):
            cache["batchers"].clear()
        cache["beh_router"] = None
        cache["extra_stores"] = ()
        cache["val_ctx"] = None
        gc.collect()

    def _predict_with_runtime(
        self,
        regime: str,
        resolved_root: Union[Path, Dict[str, Any]],
        *,
        _cache: Optional[Dict[str, Any]] = None,
        need_val_ctx: bool = True,
    ) -> Tuple[np.ndarray, Optional[FeedMetricContext]]:
        """Lazy runtime prediction bridge using ``ranker_core.{data,models,training}``."""
        import torch

        from ..data.batcher import (
            BatchTransfer,
            FeedDataset,
            GpuEmbeddingTable,
            LengthBucketBatcher,
            make_loader,
        )
        from ..data.beh_store import MultiBehRouter
        from ..data.feature_store import CausalBlockStore, ExtraFeatureStore
        from ..data.split import SplitStore, compute_clean_val_mask
        from ..models.head import build_model
        from ..training.trainer import Predictor

        split_name = "test" if regime == "test" else "val"
        owns_cache = _cache is None
        cache: Dict[str, Any] = (
            {
                "beh_initialized": False,
                "beh_router": None,
                "extra_initialized": False,
                "extra_stores": (),
                "extra_dims": None,
                "splits": {},
                "emb_tables": {},
                "batchers": {},
                "val_ctx": None,
            }
            if owns_cache
            else _cache
        )
        ds: Optional[FeedDataset] = None
        causal_store: Optional[CausalBlockStore] = None
        try:
            splits: Dict[str, SplitStore] = cache["splits"]
            if split_name not in splits:
                splits[split_name] = SplitStore(
                    self.config.paths.cache_dir,
                    self.config.paths.raw_dir,
                    split_name,
                )
            split = splits[split_name]

            if not cache["beh_initialized"]:
                cache["beh_router"] = (
                    MultiBehRouter(self.config.beh_manifolds)
                    if self.config.beh_manifolds
                    else None
                )
                cache["beh_initialized"] = True
            beh_router: Optional[MultiBehRouter] = cache["beh_router"]

            if not cache["extra_initialized"]:
                extra_stores_t = tuple(
                    ExtraFeatureStore(ef) for ef in self.config.extra_features
                )
                cache["extra_stores"] = extra_stores_t
                cache["extra_dims"] = (
                    {es.cfg.name: es.dim for es in extra_stores_t}
                    if extra_stores_t
                    else None
                )
                cache["extra_initialized"] = True
            extra_stores: Tuple[ExtraFeatureStore, ...] = cache["extra_stores"]
            extra_dims = cache["extra_dims"]

            # Load or build model once if needed.
            model = self.model
            ckpt_obj: Optional[Dict[str, Any]] = None
            if model is None:
                if self.ckpt_path is None:
                    raise ValueError(
                        "MultiRegimeEvaluator requires `predict_fn`, `model`, or `ckpt_path`"
                    )
                ckpt_obj = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
                caus_schema = ckpt_obj.get("caus_schema") if isinstance(ckpt_obj, dict) else None
                model = build_model(
                    self.config,
                    caus_schema=caus_schema,
                    extra_dims=extra_dims,
                )
                state = (
                    ckpt_obj.get("model", ckpt_obj)
                    if isinstance(ckpt_obj, dict)
                    else ckpt_obj
                )
                model.load_state_dict(state, strict=True)
                model = model.to(self.device)
                self.model = model

            if self.config.causal.enabled:
                if isinstance(resolved_root, Mapping) and "block_dirs" in resolved_root:
                    reg_map: Dict[str, Any] = {regime: dict(resolved_root["block_dirs"])}
                else:
                    root_str = (
                        resolved_root.as_posix()
                        if isinstance(resolved_root, Path)
                        else str(resolved_root.get("base_causal_root", ""))
                    )
                    reg_map = {regime: root_str}
                all_blocks = BASE_CORE_BLOCKS + tuple(
                    b for b in self.config.causal.blocks if b not in BASE_CORE_BLOCKS
                )
                causal_store = CausalBlockStore(
                    regime_roots=reg_map,
                    blocks=all_blocks,
                    drop_cols=self.config.causal.drop_cols,
                    prv_drop_cols=self.config.causal.prv_drop_cols,
                    bd_always_cols=self.config.causal.resolved_bd_always_cols(),
                    bd_blocks=self.config.causal.bd_blocks,
                    lags=self.config.data.lags,
                )

            batchers: Dict[str, LengthBucketBatcher] = cache["batchers"]
            if split_name not in batchers:
                feed_ids = np.arange(split.n, dtype=np.int64)
                batchers[split_name] = LengthBucketBatcher(
                    split.M,
                    feed_ids,
                    cells=self.config.eval.cells,
                    shuffle=False,
                    max_b=self.config.eval.max_b,
                )
            batches = batchers[split_name]

            ds = FeedDataset(
                split,
                causal_store=causal_store,
                regime=regime,
                hist_max=self.config.data.hist_max,
            )
            loader = make_loader(
                ds,
                batches,
                seed=self.config.train.seed,
                workers=self.config.data.workers,
                np_batch=self.config.data.np_batch,
            )

            emb_tables: Dict[str, GpuEmbeddingTable] = cache["emb_tables"]
            if split_name not in emb_tables:
                emb_tables[split_name] = GpuEmbeddingTable(split, device=self.device)
            emb_table = emb_tables[split_name]

            transfer_fn: Callable[[Mapping[str, Any]], Dict[str, Any]] = BatchTransfer(
                emb_table,
                beh_router=beh_router,
                extra_stores=extra_stores,
                regime=regime,
                device=self.device,
                split_store=split,
            )
            zero_blocks: Tuple[str, ...] = ()
            if isinstance(resolved_root, Mapping) and resolved_root.get("zero_sym_blocks", False):
                zero_blocks = tuple(resolved_root.get("zero_blocks", PREAL_GAP_SYM_BLOCKS))
            elif self.zero_sym_blocks and regime == "PrealGAP":
                zero_blocks = PREAL_GAP_SYM_BLOCKS
            if zero_blocks and causal_store is not None:
                zero_slices = [
                    causal_store.block_slices[blk]
                    for blk in zero_blocks
                    if blk in causal_store.block_slices
                ]
                if zero_slices:
                    base_transfer = transfer_fn

                    def _masked_transfer(raw_batch: Mapping[str, Any]) -> Dict[str, Any]:
                        tb = base_transfer(raw_batch)
                        if "ca" in tb and tb["ca"] is not None:
                            ca = tb["ca"].clone()
                            for sl in zero_slices:
                                ca[..., sl] = float("nan")
                            tb = dict(tb)
                            tb["ca"] = ca
                        return tb

                    transfer_fn = _masked_transfer
            predictor = Predictor(model, device=self.device)
            out = predictor.predict(
                loader,
                transfer_fn=transfer_fn,
                n_rows=int(split.c_off[-1]),
            )
            scores = out["score"] if isinstance(out, Mapping) else out
            scores_f32 = np.asarray(scores, dtype=np.float32).ravel()

            val_ctx: Optional[FeedMetricContext] = None
            if regime != "test" and need_val_ctx:
                if cache.get("val_ctx") is None:
                    test_split: Optional[SplitStore] = splits.get("test")
                    if test_split is None:
                        test_dir = Path(self.config.paths.cache_dir) / "test"
                        if test_dir.is_dir():
                            test_split = SplitStore(
                                self.config.paths.cache_dir,
                                self.config.paths.raw_dir,
                                "test",
                            )
                            splits["test"] = test_split
                    clean_mask = compute_clean_val_mask(split, test_split)
                    target_col = "c_target" if split.has_col("c_target") else "y"
                    cache["val_ctx"] = FeedMetricContext(
                        y=np.asarray(split.col(target_col), dtype=np.float64),
                        c_off=np.asarray(split.c_off, dtype=np.int64),
                        clean_mask=clean_mask,
                        M=np.asarray(split.M, dtype=np.int64),
                        H=np.asarray(split.H, dtype=np.int64),
                        ts=np.asarray(split.col("ts"), dtype=np.int64),
                    )
                val_ctx = cache["val_ctx"]
            return scores_f32, val_ctx
        finally:
            for obj in (ds, causal_store):
                close_fn = getattr(obj, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception:
                        pass
            if owns_cache:
                self._close_runtime_cache(cache)

    def evaluate(
        self,
        regimes: Optional[Sequence[str]] = None,
        *,
        ctx: Optional[FeedMetricContext] = None,
        verify_ndcg: bool = False,
        tag: Optional[str] = None,
        save_outputs: bool = True,
    ) -> Dict[str, Dict[str, Any]]:
        """Evaluate across all requested regimes and write ``.npy`` + ``.meta.json``.

        Args:
            regimes: Explicit sequence of regimes to evaluate. Defaults to
                ``config.eval.regimes`` (plus ``"test"`` if ``config.eval.eval_test``).
            ctx: Optional prebuilt ``FeedMetricContext`` for validation splits.
            verify_ndcg: If True, cross-check vectorized NDCG via scalar loop.
            tag: Artifact prefix; defaults to ``config.tag``.
            save_outputs: If True, writes ``<tag>_<regime>.npy`` and ``.meta.json``.

        Returns:
            Mapping ``{regime: metadata_dict}``.
        """
        if regimes is None:
            reg_list: List[str] = list(self.config.eval.regimes)
            if self.config.eval.eval_test and "test" not in reg_list:
                reg_list.append("test")
        else:
            reg_list = list(regimes)

        if not reg_list:
            raise SchemaError("MultiRegimeEvaluator.evaluate received an empty regimes list")

        if self.ckpt_path is not None:
            if not self.ckpt_path.is_file():
                raise FileNotFoundError(f"Checkpoint file not found: {self.ckpt_path}")
            ckpt_sha16 = head1m_sha16(self.ckpt_path)
            ckpt_str = self.ckpt_path.resolve().as_posix()
        else:
            ckpt_sha16 = "in_memory"
            ckpt_str = ""

        # Fail fast BEFORE running any inference if ANY regime root/file is missing.
        resolved_roots = self._validate_all_regimes_upfront(reg_list)

        eff_tag = tag or self.config.tag
        cfg_hash = self.config.config_hash()
        results: Dict[str, Dict[str, Any]] = {}

        if save_outputs:
            self.out_dir.mkdir(parents=True, exist_ok=True)

        runtime_cache: Optional[Dict[str, Any]] = (
            {
                "beh_initialized": False,
                "beh_router": None,
                "extra_initialized": False,
                "extra_stores": (),
                "extra_dims": None,
                "splits": {},
                "emb_tables": {},
                "batchers": {},
                "val_ctx": None,
            }
            if self.predict_fn is None
            else None
        )

        try:
            for reg_idx, regime in enumerate(reg_list):
                resolved_root = resolved_roots[regime]
                val_ctx = ctx

                if self.predict_fn is not None:
                    raw_scores = self.predict_fn(regime, resolved_root)
                    scores_f32 = np.asarray(raw_scores, dtype=np.float32).ravel()
                else:
                    scores_f32, runtime_ctx = self._predict_with_runtime(
                        regime,
                        resolved_root,
                        _cache=runtime_cache,
                        need_val_ctx=(val_ctx is None and regime != "test"),
                    )
                    if val_ctx is None:
                        val_ctx = runtime_ctx

                    # Release per-split GPU embedding table once no remaining regime uses this split,
                    # preventing peak VRAM from holding both val_emb and test_emb simultaneously.
                    if runtime_cache is not None:
                        cur_split = "test" if regime == "test" else "val"
                        rem_splits = {
                            "test" if r == "test" else "val"
                            for r in reg_list[reg_idx + 1 :]
                        }
                        if cur_split not in rem_splits:
                            runtime_cache["emb_tables"].pop(cur_split, None)
                            runtime_cache["batchers"].pop(cur_split, None)
                            if cur_split == "val":
                                sp_old = runtime_cache["splits"].pop("val", None)
                                if sp_old is not None and hasattr(sp_old, "close"):
                                    try:
                                        sp_old.close()
                                    except Exception:
                                        pass
                                gc.collect()

                if scores_f32.ndim != 1:
                    raise ValueError(
                        f"Expected 1D predictions for regime {regime!r}, got shape {scores_f32.shape}"
                    )
                if scores_f32.size > 0 and not np.isfinite(scores_f32).all():
                    raise ValueError(
                        f"Predictions for regime {regime!r} contain non-finite (NaN/Inf) values"
                    )

                if regime == "test":
                    metrics = _summarize_test_predictions(scores_f32, regime="test")
                else:
                    if val_ctx is None:
                        raise ValueError(
                            f"FeedMetricContext is required to score validation regime {regime!r}"
                        )
                    metrics = summarize_predictions(
                        scores_f32,
                        val_ctx,
                        regime=regime,
                        verify=verify_ndcg,
                    )

                npy_path = self.out_dir / f"{eff_tag}_{regime}.npy"
                meta_path = self.out_dir / f"{eff_tag}_{regime}.meta.json"
                score_sha16 = ""
                if save_outputs:
                    _atomic_save_npy(npy_path, scores_f32)
                    score_sha16 = head1m_sha16(npy_path)

                meta_record: Dict[str, Any] = {
                    "tag": eff_tag,
                    "ckpt_path": ckpt_str,
                    "ckpt_sha16": ckpt_sha16,
                    "config_hash": cfg_hash,
                    "regime": regime,
                    "regime_root": (
                        resolved_root.as_posix()
                        if isinstance(resolved_root, Path)
                        else resolved_root
                    ),
                    "rows": int(scores_f32.size),
                    "dtype": str(scores_f32.dtype),
                    "npy_path": npy_path.as_posix() if save_outputs else "",
                    "score_sha16": score_sha16,
                    "metrics": metrics,
                    "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                }
                if regime == "PrealGAP":
                    if isinstance(resolved_root, Mapping):
                        sym_warn = bool(resolved_root.get("sym_leak_warning", False))
                        zero_sym = bool(resolved_root.get("zero_sym_blocks", False))
                        sym_src = str(resolved_root.get("sym_source", ""))
                    else:
                        zero_sym = bool(self.zero_sym_blocks)
                        if zero_sym:
                            sym_warn = False
                            sym_src = "zeroed_nan"
                        else:
                            g14_r = (
                                (Path(self.config.paths.causal_root) / "gap14")
                                if self.config.paths.causal_root
                                else None
                            )
                            in_g14 = (
                                _is_within_root(resolved_root, g14_r)
                                if g14_r is not None
                                else ("gap14" in resolved_root.resolve().parts)
                            )
                            sym_warn = not in_g14
                            sym_src = "gap14" if in_g14 else "val_outside_gap14"
                    aliased_extras = self._detect_preal_gap_extra_aliases()
                    if aliased_extras:
                        _LOG.warning(
                            "PrealGAP extra_features alias detected (%d features -> PrealOLD/other): %s",
                            len(aliased_extras),
                            sorted(aliased_extras.keys()),
                        )
                    meta_record["sym_leak_warning"] = sym_warn
                    meta_record["sym_source"] = sym_src
                    meta_record["zero_sym_blocks"] = zero_sym
                    meta_record["p04_alias_warning"] = bool(aliased_extras)
                    meta_record["p04_aliased_features"] = aliased_extras

                if save_outputs:
                    atomic_write_json(meta_path, meta_record)

                results[regime] = meta_record
        finally:
            self._close_runtime_cache(runtime_cache)

        if save_outputs:
            summary_path = self.out_dir / f"{eff_tag}_multi_regime_summary.json"
            atomic_write_json(
                summary_path,
                {
                    "tag": eff_tag,
                    "ckpt_path": ckpt_str,
                    "ckpt_sha16": ckpt_sha16,
                    "config_hash": cfg_hash,
                    "regimes": reg_list,
                    "results": results,
                    "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                },
            )

        return results


__all__ = [
    "PREAL_GAP_INVAL_BLOCKS",
    "PREAL_GAP_GAP14_BLOCKS",
    "PREAL_GAP_SYM_BLOCKS",
    "PREAL_GAP_OPTIONAL_BASE_BLOCKS",
    "build_preal_gap_view",
    "MultiRegimeEvaluator",
]
