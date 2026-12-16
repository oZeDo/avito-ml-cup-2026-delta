"""Unified command-line interface for ``ranker_core``.

Uses Python 3.12 stdlib ``argparse`` (no ``click``, ``pydantic``, ``yaml``, or ``pytest``)
with clean stdout output.
"""

from __future__ import annotations

import argparse
import gc
import glob
import importlib
import json
import os
from pathlib import Path
import platform
import re
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import unittest

# Cap thread pools by default to prevent 8-GPU x 128-CPU Numba/OMP thrashing storms.
for _thr_var in (
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
):
    os.environ.setdefault(_thr_var, "4")

import numpy as np

from ranker_core import __version__
from ranker_core.core.config import ExperimentConfig, GateConfig
from ranker_core.core.metrics import FeedMetricContext
from ranker_core.core.provenance import atomic_write_json
from ranker_core.core.registry import ALL_REGISTRIES, discover_idea_plugins
from ranker_core.core.types import (
    ContractViolationError,
    GateBlockedError,
    LeakageDetectedError,
    SchemaError,
)


def _pkg_root() -> Path:
    return Path(__file__).resolve().parent


def _repo_root() -> Path:
    return _pkg_root().parent


def _print_line(text: str = "") -> None:
    print(text, flush=True)


def _print_json(data: Any) -> None:
    print(json.dumps(data, indent=2, ensure_ascii=False, default=str), flush=True)


def parse_override_value(raw: str) -> Any:
    """Parse a CLI override value via JSON (numbers/bools/lists/dicts/null), falling back to str."""
    text = raw.strip()
    if not text:
        return ""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        low = text.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low == "none":
            return None
        return raw


def parse_overrides(items: Optional[Sequence[str]]) -> Dict[str, Any]:
    """Parse repeatable ``--override key=val`` items into a dot-notation dict."""
    overrides: Dict[str, Any] = {}
    if not items:
        return overrides
    for item in items:
        if "=" not in item:
            raise SchemaError(f"Invalid --override {item!r}: expected KEY=VALUE")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise SchemaError(f"Empty key in --override {item!r}")
        overrides[key] = parse_override_value(raw_val)
    return overrides


def _load_config(config_path: str, overrides: Optional[Sequence[str]] = None) -> ExperimentConfig:
    cfg = ExperimentConfig.from_json(config_path)
    patch = parse_overrides(overrides)
    if patch:
        cfg = cfg.with_overrides(patch)
    return cfg


def _ensure_builtin_registries() -> List[str]:
    """Import built-in model/training modules (if present) and discover idea/promoted plugins."""
    for mod_name in ("ranker_core.models", "ranker_core.training"):
        try:
            importlib.import_module(mod_name)
        except ModuleNotFoundError:
            pass
    loaded = list(discover_idea_plugins())
    pkg_ideas = _pkg_root() / "ideas"
    if pkg_ideas.is_dir():
        for p in discover_idea_plugins(ideas_root=pkg_ideas):
            if p not in loaded:
                loaded.append(p)
    return loaded


def _split_col(split: Any, *names: str) -> np.ndarray:
    for name in names:
        if split.has_col(name):
            return np.asarray(split.col(name))
    raise KeyError(f"None of columns {names!r} found in split {split.split_name!r}")


def _make_val_ctx(va_split: Any, te_split: Optional[Any] = None) -> FeedMetricContext:
    from ranker_core.data.split import compute_clean_val_mask

    clean_mask = compute_clean_val_mask(va_split, te_split)
    ts = np.asarray(va_split.col("ts"), dtype=np.int64) if va_split.has_col("ts") else None
    day = va_split.day_off() if va_split.has_col("ts") else None
    return FeedMetricContext(
        y=np.asarray(_split_col(va_split, "c_target", "y"), dtype=np.float64),
        c_off=va_split.c_off,
        clean_mask=clean_mask,
        M=va_split.M,
        H=va_split.H,
        day=day,
        ts=ts,
    )


def _close_runtime(rt: Dict[str, Any]) -> None:
    """Release all Windows memmap handles before cleaning up temporary workspaces."""
    for key in ("tr_ds", "va_ds", "tr_split", "va_split", "te_split", "beh_router"):
        obj = rt.get(key)
        if obj is not None and hasattr(obj, "close"):
            try:
                obj.close()
            except Exception:
                pass
    for es in rt.get("extra_stores") or ():
        if hasattr(es, "close"):
            try:
                es.close()
            except Exception:
                pass
    gc.collect()
    tmp_ctx = rt.get("tmp_ctx")
    if tmp_ctx is not None:
        tmp_ctx.cleanup()


def _resolve_regime_path(dir_or_tpl: str, regime: str) -> Path:
    """Resolve a regime file from either a format template or a directory."""
    if "{regime}" in dir_or_tpl:
        return Path(dir_or_tpl.format(regime=regime))
    base = Path(dir_or_tpl)
    if base.is_file():
        return base
    candidates = [
        base / f"{regime}.npy",
        base / f"val_{regime}.npy",
        base / f"s_val_{regime}.npy",
    ]
    for p in candidates:
        if p.is_file():
            return p
    matches = sorted(base.glob(f"*_{regime}.npy"))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(
        f"Could not resolve regime {regime!r} prediction file under {dir_or_tpl!r} "
        f"(tried {[str(c) for c in candidates]} and '*_{regime}.npy')"
    )


def _build_runtime_components(
    cfg: ExperimentConfig,
    *,
    use_real_data: bool,
    max_feeds_cap: Optional[int] = None,
) -> Dict[str, Any]:
    """Assemble splits, stores, model, pos_bias, and optional temp synthetic workspace."""
    import torch
    from ranker_core.data.batcher import (
        BatchTransfer,
        FeedDataset,
        GpuEmbeddingTable,
        LengthBucketBatcher,
        make_loader,
    )
    from ranker_core.data.beh_store import MultiBehRouter
    from ranker_core.data.feature_store import (
        CausalBlockStore,
        ExtraFeatureStore,
        compute_or_load_stats,
        default_regime_roots,
    )
    from ranker_core.data.split import SplitStore, select_feeds
    from ranker_core.data.synthetic import build_synthetic_workspace, write_synthetic_extra_store
    from ranker_core.models.head import build_model
    from ranker_core.models.pos_bias import build_pos_bias

    device = cfg.train.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    if (not use_real_data) or cfg.data.feed_set == "synthetic":
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ranker_core_syn_", ignore_cleanup_errors=True)
        n_train = max(32, min(cfg.data.max_feeds or 64, 128))
        ws = build_synthetic_workspace(
            tmp_ctx.name,
            n_train=n_train,
            n_val=32,
            n_test=32,
            seed=cfg.train.seed,
            include_causal=cfg.causal.enabled,
            include_beh=bool(cfg.beh_manifolds),
            include_extra=bool(cfg.extra_features),
            include_teacher=cfg.loss.distill_w > 0.0,
        )
        cache_dir = str(ws["cache_dir"])
        raw_dir = str(ws["raw_dir"])
        work_dir = str(ws["work_dir"])
        causal_root = str(ws.get("causal_root", ""))
        regime_roots = dict(ws.get("regime_roots", {}))
        if not regime_roots and causal_root:
            regime_roots = default_regime_roots(causal_root, lag=cfg.data.lags[0])
        beh_cfgs = [
            type(bm)(**{**bm.__dict__, "dir_path": str(ws.get("beh_dir", bm.dir_path))})
            for bm in cfg.beh_manifolds
        ]
        extra_cfgs = []
        for ef_i, ef in enumerate(cfg.extra_features):
            if ef.feed_level:
                syn_dim = 64
                for _kw in cfg.model.extra_input_kwargs.values():
                    if isinstance(_kw, Mapping) and str(_kw.get("extra_key", "")) == ef.name:
                        if "in_dim" in _kw:
                            syn_dim = int(_kw["in_dim"])
                        elif "dim" in _kw:
                            syn_dim = int(_kw["dim"])
                        elif "traj_dim" in _kw or "scalar_dim" in _kw:
                            syn_dim = int(_kw.get("traj_dim", 56)) + int(_kw.get("scalar_dim", 8))
                        break
                syn_dir = write_synthetic_extra_store(
                    Path(ws["root"]) / "extra_feed" / f"{ef_i}_{ef.name}",
                    n_train_rows=int(ws["n_train"]),
                    n_val_rows=int(ws["n_val"]),
                    n_test_rows=int(ws["n_test"]),
                    dim=syn_dim,
                    seed=int(cfg.train.seed) + 1009 + ef_i,
                )
                extra_cfgs.append(
                    type(ef)(**{**ef.__dict__, "dir_path": syn_dir.as_posix(), "regime_paths": {}})
                )
            elif ef.regime_paths or ef.prefix != "exact_i2i" or (
                ef.mask_cols and max(ef.mask_cols) >= int(ws.get("extra_dim", 16))
            ):
                syn_dim = max(
                    int(ws.get("extra_dim", 16)),
                    (max(ef.mask_cols) + 1) if ef.mask_cols else 16,
                )
                syn_dir = write_synthetic_extra_store(
                    Path(ws["root"]) / "extra_cand" / f"{ef_i}_{ef.name}",
                    n_train_rows=int(ws["n_train_cands"]),
                    n_val_rows=int(ws["n_val_cands"]),
                    n_test_rows=int(ws["n_test_cands"]),
                    dim=syn_dim,
                    seed=int(cfg.train.seed) + 2003 + ef_i,
                )
                extra_cfgs.append(
                    type(ef)(**{**ef.__dict__, "dir_path": syn_dir.as_posix(), "regime_paths": {}})
                )
            else:
                extra_cfgs.append(
                    type(ef)(**{**ef.__dict__, "dir_path": str(ws.get("extra_dir", ef.dir_path)), "regime_paths": {}})
                )
        teacher_path = str(ws.get("teacher_path", "")) if cfg.loss.distill_w > 0.0 else ""
        feed_set = "synthetic"
    else:
        cache_dir = cfg.paths.cache_dir
        raw_dir = cfg.paths.raw_dir
        work_dir = cfg.paths.work_dir
        causal_root = cfg.paths.causal_root
        regime_roots = dict(cfg.paths.regime_roots)
        if not regime_roots and causal_root:
            regime_roots = default_regime_roots(causal_root, lag=cfg.data.lags[0])
        beh_cfgs = list(cfg.beh_manifolds)
        extra_cfgs = list(cfg.extra_features)
        teacher_path = cfg.loss.teacher_path if cfg.loss.distill_w > 0.0 else ""
        feed_set = cfg.data.feed_set

    tr_split = SplitStore(cache_dir, raw_dir, "train")
    va_split = SplitStore(cache_dir, raw_dir, "val") if (Path(cache_dir) / "val").is_dir() else None
    te_split = SplitStore(cache_dir, raw_dir, "test") if (Path(cache_dir) / "test").is_dir() else None

    eff_max_feeds = cfg.data.max_feeds
    if max_feeds_cap is not None:
        eff_max_feeds = min(eff_max_feeds or max_feeds_cap, max_feeds_cap)

    feed_ids = select_feeds(
        tr_split,
        feed_set=feed_set,
        work_dir=work_dir,
        user_fold=cfg.data.user_fold,
        max_feeds=eff_max_feeds,
        seed=cfg.train.seed,
    )
    if len(feed_ids) < 2:
        feed_ids = np.arange(min(4, tr_split.n), dtype=np.int64)

    causal_store = None
    caus_stats = None
    caus_schema = None
    if cfg.causal.enabled:
        cfg_for_causal = cfg.with_overrides(
            {
                "paths.causal_root": causal_root,
                "paths.regime_roots": regime_roots,
            }
        )
        causal_store = CausalBlockStore.from_config(
            cfg_for_causal,
            verify_symcand=use_real_data,
        )
        caus_schema = causal_store.schema_dict()
        train_dir = regime_roots.get("train", "")
        if train_dir and Path(train_dir).is_dir():
            caus_stats = compute_or_load_stats(
                train_dir,
                causal_store.blocks,
                causal_store.keep_map,
                seed=cfg.train.seed,
            )

    beh_router = MultiBehRouter(beh_cfgs) if beh_cfgs else None
    extra_stores = tuple(ExtraFeatureStore(ef) for ef in extra_cfgs) if extra_cfgs else ()
    extra_dims = {es.cfg.name: es.dim for es in extra_stores} if extra_stores else None

    tr_emb = GpuEmbeddingTable(tr_split, device=device)
    tr_transfer = BatchTransfer(
        tr_emb,
        beh_router=beh_router,
        extra_stores=extra_stores,
        regime="train",
        device=device,
        split_store=tr_split,
    )
    tr_ds = FeedDataset(
        tr_split,
        causal_store=causal_store,
        regime="train",
        hist_max=cfg.data.hist_max,
        sub_p=cfg.data.sub_p,
        sub_mode=cfg.data.sub_mode,
        sub_exp=cfg.data.sub_exp,
        sub_min=cfg.data.sub_min,
        work_dir=work_dir,
        teacher_path=teacher_path,
        seed=cfg.train.seed,
    )

    val_ctx = None
    val_batches_fn = None
    val_transfer = None
    va_ds = None
    if va_split is not None:
        val_ctx = _make_val_ctx(va_split, te_split)
        val_emb = GpuEmbeddingTable(va_split, device=device)
        val_regime = "G" if "G" in regime_roots else "L"
        val_transfer = BatchTransfer(
            val_emb,
            beh_router=beh_router,
            extra_stores=extra_stores,
            regime=val_regime,
            device=device,
            split_store=va_split,
        )
        va_ds = FeedDataset(
            va_split,
            causal_store=causal_store,
            regime=val_regime,
            hist_max=cfg.data.hist_max,
            work_dir=work_dir,
            seed=cfg.train.seed,
        )
        va_fids = np.arange(va_split.n, dtype=np.int64)
        va_batches = LengthBucketBatcher(
            va_split.M,
            va_fids,
            cells=cfg.eval.cells,
            shuffle=False,
            seed=cfg.train.seed,
            max_b=cfg.eval.max_b,
        ).batches

        def _make_val_loader() -> Any:
            return make_loader(va_ds, va_batches, seed=cfg.train.seed, workers=0, np_batch=False)

        val_batches_fn = _make_val_loader

    def _make_train_loader(epoch: int) -> Any:
        batcher = LengthBucketBatcher(
            tr_split.M,
            feed_ids,
            cells=cfg.data.cells,
            shuffle=True,
            seed=cfg.train.seed + epoch,
            max_b=cfg.data.max_b,
        )
        return make_loader(
            tr_ds,
            batcher.batches,
            seed=cfg.train.seed + epoch,
            workers=cfg.data.workers if use_real_data else 0,
            np_batch=cfg.data.np_batch if use_real_data else False,
        )

    model = build_model(
        cfg,
        caus_stats=caus_stats,
        caus_schema=caus_schema,
        extra_dims=extra_dims,
    )
    if cfg.train.init_ckpt.strip():
        model.init_from_checkpoint(
            cfg.train.init_ckpt.strip(),
            allowed_fresh=cfg.optim.new_blocks,
            strict=False,
            map_location="cpu",
        )
    model = model.to(device)
    pos_bias = build_pos_bias(cfg.pos_bias, h_dim=cfg.model.d).to(device)
    if cfg.train.init_ckpt.strip():
        _init_payload = torch.load(cfg.train.init_ckpt.strip(), map_location="cpu", weights_only=False)
        if isinstance(_init_payload, dict) and isinstance(_init_payload.get("pos_bias"), dict):
            try:
                pos_bias.load_state_dict(_init_payload["pos_bias"], strict=True)
            except Exception as _pb_exc:
                _print_line(f"[WARN] Skipped pos_bias restore from {cfg.train.init_ckpt}: {_pb_exc}")

    return {
        "device": device,
        "tmp_ctx": tmp_ctx,
        "tr_split": tr_split,
        "va_split": va_split,
        "te_split": te_split,
        "feed_ids": feed_ids,
        "causal_store": causal_store,
        "caus_schema": caus_schema,
        "beh_router": beh_router,
        "extra_stores": extra_stores,
        "tr_ds": tr_ds,
        "va_ds": va_ds,
        "tr_transfer": tr_transfer,
        "train_batches_fn": _make_train_loader,
        "val_ctx": val_ctx,
        "val_batches_fn": val_batches_fn,
        "val_transfer": val_transfer,
        "model": model,
        "pos_bias": pos_bias,
    }


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check Python, PyTorch, CUDA GPU, Numba, packages, data paths, and registries."""
    report: Dict[str, Any] = {
        "ranker_core_version": __version__,
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": {},
        "cuda": {},
        "data_paths": {},
        "registries": {},
        "plugins": [],
    }

    pkg_names = [
        "numpy",
        "scipy",
        "torch",
        "pyarrow",
        "polars",
        "numba",
        "rich",
        "catboost",
        "lightgbm",
        "sklearn",
    ]
    for name in pkg_names:
        try:
            mod = importlib.import_module(name)
            report["packages"][name] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            report["packages"][name] = f"MISSING ({type(exc).__name__})"

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        gpus = []
        if cuda_ok:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpus.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_vram_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
        report["cuda"] = {
            "available": cuda_ok,
            "torch_cuda": torch.version.cuda,
            "device_count": len(gpus),
            "devices": gpus,
        }
    except Exception as exc:
        report["cuda"] = {"available": False, "error": str(exc)}

    data_root = Path(args.data_root)
    for rel in ("cache", "cache_causal", "cache_beh64_v2", "competition"):
        p = data_root / rel
        report["data_paths"][rel] = {
            "path": str(p),
            "exists": p.exists(),
        }

    plugins = _ensure_builtin_registries()
    report["plugins"] = plugins
    for reg_name, reg in ALL_REGISTRIES.items():
        report["registries"][reg_name] = reg.list()

    if args.json:
        _print_json(report)
        return 0

    _print_line(f"ranker_core v{__version__} | Python {report['python']} ({report['executable']})")
    _print_line(f"Platform: {report['platform']}")

    _print_line("\n[Packages]")
    for k, v in report["packages"].items():
        _print_line(f"  {k:12s}: {v}")

    _print_line("\n[CUDA / GPU]")
    cuda_info = report["cuda"]
    _print_line(
        f"  available={cuda_info.get('available')} | torch.version.cuda={cuda_info.get('torch_cuda')}"
    )
    for g in cuda_info.get("devices", []):
        _print_line(f"  GPU {g['index']}: {g['name']} ({g['total_vram_gb']} GB)")

    _print_line("\n[Data Paths]")
    for rel, info in report["data_paths"].items():
        mark = "OK" if info["exists"] else "MISSING"
        _print_line(f"  {rel:16s}: [{mark:7s}] {info['path']}")

    _print_line("\n[Registries]")
    for reg_name, items in report["registries"].items():
        _print_line(f"  {reg_name:18s} ({len(items)}): {', '.join(items) if items else '(none)'}")

    _print_line(f"\n[Plugins] ({len(plugins)})")
    for p in plugins:
        _print_line(f"  - {p}")

    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    """Run G1-G5 preflight checks on an ExperimentConfig."""
    _ensure_builtin_registries()
    cfg = _load_config(args.config, args.override)

    from ranker_core.guards.preflight import run_preflight

    rt = _build_runtime_components(cfg, use_real_data=args.check_data, max_feeds_cap=16)
    try:
        raw_batch = next(iter(rt["train_batches_fn"](0)))
        sample_batch = rt["tr_transfer"](raw_batch)
        report = run_preflight(
            cfg,
            model=rt["model"],
            sample_batch=sample_batch,
            causal_store=rt["causal_store"],
            beh_router=rt["beh_router"],
            extra_stores=rt["extra_stores"],
            run_model_invariants=True,
            check_hardware=args.check_hardware,
            pos_bias=rt["pos_bias"],
            check_preal_root=bool(args.check_data),
            check_train_rf=bool(args.check_data and cfg.data.feed_set != "synthetic"),
            raise_on_fail=False,
        )
    finally:
        _close_runtime(rt)

    if args.json:
        _print_json(
            {
                "passed": report.passed,
                "summary": report.summary,
                "checks": [
                    {"name": c.name, "passed": c.passed, "detail": c.detail}
                    for c in report.checks
                ],
            }
        )
    else:
        status = "PASS" if report.passed else "FAIL"
        _print_line(f"[PREFLIGHT {status}] tag={cfg.tag} hash={cfg.config_hash()}")
        for chk in report.checks:
            mark = "PASS" if chk.passed else "FAIL"
            _print_line(f"  [{mark}] {chk.name}: {chk.detail}")
        _print_line(f"Summary: {report.summary}")

    return 0 if report.passed else 1


def _load_feature_names(names_arg: Optional[str], block_dir: Optional[str], ncols: int) -> List[str]:
    if names_arg:
        p = Path(names_arg)
        if p.is_file():
            with open(p, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            if isinstance(data, list):
                return [str(x) for x in data]
            if isinstance(data, dict) and "names" in data:
                return [str(x) for x in data["names"]]
        return [tok.strip() for tok in names_arg.split(",") if tok.strip()]
    if block_dir:
        bd = Path(block_dir)
        for cand in sorted(bd.glob("*_names.json")):
            with open(cand, "r", encoding="utf-8") as fp:
                data = json.load(fp)
            if isinstance(data, list) and len(data) == ncols:
                return [str(x) for x in data]
    return [f"f{i}" for i in range(ncols)]


def cmd_audit_feature(args: argparse.Namespace) -> int:
    """Audit feature block for click sign flip, own-user leakage, PSI, and optional clogit residual."""
    from ranker_core.data.split import SplitStore, compute_clean_val_mask
    from ranker_core.guards.feature_audit import (
        audit_click_sign,
        audit_distribution_and_psi,
        audit_own_user_leakage,
        screen_conditional_logit_residual,
    )

    if args.block_dir:
        bd = Path(args.block_dir)
        block_name = args.block_name or bd.name
        train_path = Path(args.train) if args.train else (bd / f"{block_name}_train.npy")
        val_g_path = Path(args.val_g) if args.val_g else (bd / f"{block_name}_val_G.npy")
        val_p_path = Path(args.val_p) if args.val_p else (bd / f"{block_name}_val_P.npy")
        val_preal_path = (
            Path(args.val_preal) if args.val_preal else (bd / f"{block_name}_val_PrealOLD.npy")
        )
        val_preal_gap_path = (
            Path(args.val_preal_gap)
            if args.val_preal_gap
            else (bd / f"{block_name}_val_PrealGAP.npy")
        )
    else:
        if not args.train or not args.val_g:
            raise SchemaError("audit-feature requires --block-dir or both --train and --val-g")
        train_path = Path(args.train)
        val_g_path = Path(args.val_g)
        val_p_path = Path(args.val_p) if args.val_p else None
        val_preal_path = Path(args.val_preal) if args.val_preal else None
        val_preal_gap_path = Path(args.val_preal_gap) if args.val_preal_gap else None

    train_vals = np.load(train_path, mmap_mode="r")
    val_g_vals = np.load(val_g_path, mmap_mode="r")
    if train_vals.ndim == 1:
        train_vals = train_vals[:, None]
    if val_g_vals.ndim == 1:
        val_g_vals = val_g_vals[:, None]

    val_by_regime: Dict[str, np.ndarray] = {"G": val_g_vals}
    if val_p_path is not None and val_p_path.is_file():
        arr = np.load(val_p_path, mmap_mode="r")
        val_by_regime["P"] = arr[:, None] if arr.ndim == 1 else arr
    if val_preal_path is not None and val_preal_path.is_file():
        arr = np.load(val_preal_path, mmap_mode="r")
        val_by_regime["PrealOLD"] = arr[:, None] if arr.ndim == 1 else arr
    if val_preal_gap_path is not None and val_preal_gap_path.is_file():
        arr = np.load(val_preal_gap_path, mmap_mode="r")
        val_by_regime["PrealGAP"] = arr[:, None] if arr.ndim == 1 else arr

    test_pub_vals = None
    if args.test_pub:
        arr = np.load(args.test_pub, mmap_mode="r")
        test_pub_vals = arr[:, None] if arr.ndim == 1 else arr
    test_prv_vals = None
    if args.test_prv:
        arr = np.load(args.test_prv, mmap_mode="r")
        test_prv_vals = arr[:, None] if arr.ndim == 1 else arr

    feat_names = _load_feature_names(args.names, args.block_dir, int(train_vals.shape[1]))

    tr_split = SplitStore(args.cache_dir, args.raw_dir, "train")
    va_split = SplitStore(args.cache_dir, args.raw_dir, "val")
    te_split = SplitStore(args.cache_dir, args.raw_dir, "test") if (Path(args.cache_dir) / "test").is_dir() else None
    clean_mask = compute_clean_val_mask(va_split, te_split)

    train_y = _split_col(tr_split, "c_target", "y")
    if tr_split.has_col("rf"):
        train_rf = np.asarray(tr_split.col("rf"), dtype=bool)
    else:
        rf_path = Path(args.work_dir) / "train_rand_feeds.npy" if args.work_dir else None
        if rf_path is not None and rf_path.is_file():
            raw_rf = np.load(rf_path)
            if raw_rf.dtype == np.bool_ and len(raw_rf) == tr_split.n:
                train_rf = raw_rf.astype(bool, copy=False)
            else:
                train_rf = np.zeros(tr_split.n, dtype=bool)
                train_rf[np.asarray(raw_rf, dtype=np.int64)] = True
        elif args.allow_all_rf1:
            train_rf = np.ones(tr_split.n, dtype=bool)
        else:
            raise FileNotFoundError(
                "Cannot run audit-feature without train rf mask: split lacks 'rf' column and "
                f"train_rand_feeds.npy was not found under --work-dir={args.work_dir!r} "
                "(silent fallback to all-rf1 is forbidden; pass --work-dir or --allow-all-rf1)."
            )
    train_uid = _split_col(tr_split, "user_id")
    val_y = _split_col(va_split, "c_target", "y")
    val_uid = _split_col(va_split, "user_id")

    sign_res = audit_click_sign(
        feat_names=feat_names,
        train_vals=train_vals,
        train_y=train_y,
        train_c_off=tr_split.c_off,
        train_rf=train_rf,
        val_vals_by_regime=val_by_regime,
        val_y=val_y,
        val_c_off=va_split.c_off,
        clean_mask=clean_mask,
    )
    leak_res = audit_own_user_leakage(
        feat_names=feat_names,
        train_vals=train_vals,
        train_y=train_y,
        train_c_off=tr_split.c_off,
        train_user_id=train_uid,
        val_vals=val_g_vals,
        val_y=val_y,
        val_c_off=va_split.c_off,
        val_user_id=val_uid,
    )

    train_rf_row = np.repeat(train_rf.astype(bool), tr_split.M)
    psi_res = audit_distribution_and_psi(
        feat_names=feat_names,
        train_rf1_vals=train_vals[train_rf_row],
        val_g_vals=val_g_vals,
        test_pub_vals=test_pub_vals,
        test_prv_vals=test_prv_vals,
    )

    all_passed = bool(sign_res["passed"] and leak_res["passed"] and psi_res["passed"])
    out: Dict[str, Any] = {
        "passed": all_passed,
        "feat_names": feat_names,
        "train_rf1_feeds": int(train_rf.sum()),
        "click_sign": sign_res,
        "own_user_leakage": leak_res,
        "distribution_psi": psi_res,
    }

    if args.base_scores:
        base_scores = np.load(args.base_scores)
        clogit_res = {}
        for idx, name in enumerate(feat_names):
            clogit_res[name] = screen_conditional_logit_residual(
                base_scores=base_scores,
                feat_vec=np.asarray(val_g_vals[:, idx], dtype=np.float64),
                y=val_y,
                c_off=va_split.c_off,
                mask=clean_mask,
                n_perm=args.n_perm,
            )
        out["conditional_logit_residual"] = clogit_res

    if args.json_out:
        atomic_write_json(args.json_out, out)
    _print_json(out)
    return 0 if all_passed else 1


def cmd_train(args: argparse.Namespace) -> int:
    """Run preflight -> Trainer -> watchdogs -> checkpoint -> ledger."""
    _ensure_builtin_registries()
    cfg = _load_config(args.config, args.override)

    from ranker_core.training.trainer import Trainer

    use_real = cfg.data.feed_set != "synthetic"
    rt = _build_runtime_components(cfg, use_real_data=use_real)
    try:
        trainer = Trainer(
            cfg,
            rt["model"],
            pos_bias=rt["pos_bias"],
            causal_store=rt["causal_store"],
            beh_router=rt["beh_router"],
            extra_stores=rt["extra_stores"],
            caus_schema=rt["caus_schema"],
            skip_preflight=args.skip_preflight,
            device=rt["device"],
        )
        emb_rows = int(rt["tr_split"].emb().shape[0])
        from ranker_core.data.batcher import LengthBucketBatcher

        steps_per_ep = len(
            LengthBucketBatcher(
                rt["tr_split"].M,
                rt["feed_ids"],
                cells=cfg.data.cells,
                shuffle=False,
                seed=cfg.train.seed,
                max_b=cfg.data.max_b,
            ).batches
        )
        total_steps = (
            int(cfg.train.stop_step)
            if cfg.train.stop_step > 0
            else max(1, int(round(steps_per_ep * cfg.train.epochs)))
        )
        b_ref = float(len(rt["feed_ids"])) / float(max(steps_per_ep, 1))
        result = trainer.fit(
            rt["train_batches_fn"],
            val_batches_fn=rt["val_batches_fn"],
            val_ctx=rt["val_ctx"],
            transfer_fn=rt["tr_transfer"],
            val_transfer_fn=rt["val_transfer"],
            total_steps=total_steps,
            n_train_feeds=int(len(rt["feed_ids"])),
            emb_rows=emb_rows,
            b_ref=b_ref,
            log_ledger=True,
            eval_step0=args.eval_step0,
        )
    finally:
        _close_runtime(rt)

    _print_json(result)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    """Evaluate a trained checkpoint across configured regimes."""
    _ensure_builtin_registries()
    cfg = _load_config(args.config, args.override)
    regimes = tuple(r.strip() for r in args.regimes.split(",") if r.strip()) if args.regimes else cfg.eval.regimes
    out_dir = args.out_dir or str(Path(cfg.paths.out_dir) / cfg.tag / "eval")

    from ranker_core.data.split import SplitStore
    from ranker_core.evaluation.multi_regime import MultiRegimeEvaluator

    va_split = SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "val")
    te_split = (
        SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "test")
        if (Path(cfg.paths.cache_dir) / "test").is_dir()
        else None
    )
    val_ctx = _make_val_ctx(va_split, te_split)

    evaluator = MultiRegimeEvaluator(
        cfg,
        ckpt_path=args.ckpt,
        out_dir=out_dir,
        allow_val_sym_leak=not bool(getattr(args, "no_allow_val_sym_leak", False)),
        zero_sym_blocks=bool(getattr(args, "zero_sym_blocks", False)),
    )
    result = evaluator.evaluate(
        regimes=regimes,
        ctx=val_ctx,
        save_outputs=True,
    )
    _print_json(result)
    return 0


def _canonical_caus_schema_key(schema: Mapping[str, Any]) -> Tuple[int, Tuple[str, ...]]:
    return int(schema.get("caus_dim", 0)), tuple(str(c) for c in (schema.get("kept_col_names") or ()))


def _oof_loader_kwargs(cfg: ExperimentConfig) -> Dict[str, Any]:
    use_real = cfg.data.feed_set != "synthetic"
    return {
        "workers": int(cfg.data.workers) if use_real else 0,
        "np_batch": bool(cfg.data.np_batch) if use_real else False,
    }


def cmd_export_oof(args: argparse.Namespace) -> int:
    """Export strictly user-fold-isolated float32 OOF predictions on train split (+ optional stitching)."""
    _ensure_builtin_registries()
    cfg = _load_config(args.config, args.override)

    from ranker_core.core.config import parse_user_fold_spec

    train_fold = cfg.data.user_fold.strip()
    if not train_fold:
        raise SchemaError(
            "export-oof requires a non-empty data.user_fold in the config (e.g. '0/2' or '1/2')"
        )
    tr_info = parse_user_fold_spec(train_fold)
    assert tr_info is not None

    oof_fold = str(args.oof_fold or "").strip()
    if not oof_fold:
        if int(tr_info["n_folds"]) == 2 and len(tr_info["keep_sorted"]) == 1:
            opp = 1 - int(tr_info["keep_sorted"][0])
            oof_fold = f"{opp}/2"
        else:
            raise SchemaError(
                f"Cannot auto-infer --oof-fold from data.user_fold={train_fold!r}; "
                "pass --oof-fold explicitly"
            )
    oof_info = parse_user_fold_spec(oof_fold)
    assert oof_info is not None

    if oof_fold == train_fold or (
        int(tr_info["n_folds"]) == int(oof_info["n_folds"])
        and bool(set(tr_info["keep_sorted"]) & set(oof_info["keep_sorted"]))
    ):
        raise LeakageDetectedError(
            f"[OOF LEAK] --oof-fold={oof_fold!r} overlaps with train data.user_fold={train_fold!r}"
        )

    stitch_with = [str(p).strip() for p in (args.stitch_with or ()) if str(p).strip()]
    stitch_out = str(args.stitch_out or "").strip()
    if stitch_with and not stitch_out:
        raise SchemaError("--stitch-out is required when --stitch-with is provided")

    import torch
    from ranker_core.data.batcher import (
        BatchTransfer,
        FeedDataset,
        GpuEmbeddingTable,
        LengthBucketBatcher,
        make_loader,
    )
    from ranker_core.data.beh_store import MultiBehRouter
    from ranker_core.data.feature_store import (
        CausalBlockStore,
        ExtraFeatureStore,
        default_regime_roots,
    )
    from ranker_core.data.split import SplitStore, compute_eff_uid, user_fold_mask
    from ranker_core.models.head import build_model
    from ranker_core.training.trainer import Trainer, stitch_oof_arrays

    device = cfg.train.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    tr_split: Optional[SplitStore] = None
    tr_ds: Optional[FeedDataset] = None
    beh_router: Optional[MultiBehRouter] = None
    extra_stores: Tuple[ExtraFeatureStore, ...] = ()
    try:
        tr_split = SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "train")

        causal_store = None
        store_caus_schema = None
        if cfg.causal.enabled:
            regime_roots = dict(cfg.paths.regime_roots)
            if not regime_roots and cfg.paths.causal_root:
                regime_roots = default_regime_roots(cfg.paths.causal_root, lag=cfg.data.lags[0])
            cfg_for_causal = cfg.with_overrides({"paths.regime_roots": regime_roots})
            causal_store = CausalBlockStore.from_config(
                cfg_for_causal,
                verify_symcand=(cfg.data.feed_set != "synthetic"),
            )
            store_caus_schema = causal_store.schema_dict()

        beh_router = MultiBehRouter(cfg.beh_manifolds) if cfg.beh_manifolds else None
        extra_stores = tuple(ExtraFeatureStore(ef) for ef in cfg.extra_features) if cfg.extra_features else ()
        extra_dims = {es.cfg.name: es.dim for es in extra_stores} if extra_stores else None

        ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ckpt_obj, dict):
            ckpt_cfg = ckpt_obj.get("config_dict")
            if isinstance(ckpt_cfg, Mapping) and isinstance(ckpt_cfg.get("data"), Mapping):
                ckpt_fold = str(ckpt_cfg["data"].get("user_fold", "")).strip()
                if ckpt_fold != train_fold:
                    raise LeakageDetectedError(
                        f"[OOF LEAK] Checkpoint {ckpt_path.name!r} was trained on "
                        f"data.user_fold={ckpt_fold!r}, which mismatches config "
                        f"data.user_fold={train_fold!r} (refusing swapped-fold OOF export)"
                    )
            ckpt_hash = ckpt_obj.get("config_hash")
            if isinstance(ckpt_hash, str) and ckpt_hash.strip():
                if ckpt_hash.strip() != cfg.config_hash():
                    raise ContractViolationError(
                        f"[OOF CONTRACT] Checkpoint {ckpt_path.name!r} "
                        f"config_hash={ckpt_hash.strip()!r} != config hash {cfg.config_hash()!r}"
                    )
            ckpt_schema = ckpt_obj.get("caus_schema")
            if ckpt_schema is not None and store_caus_schema is not None:
                if (not isinstance(ckpt_schema, Mapping)) or (
                    _canonical_caus_schema_key(ckpt_schema) != _canonical_caus_schema_key(store_caus_schema)
                ):
                    raise ContractViolationError(
                        f"[OOF CONTRACT] Checkpoint {ckpt_path.name!r} caus_schema does not match "
                        "CausalBlockStore schema for this config"
                    )

        caus_schema = (
            ckpt_obj.get("caus_schema")
            if isinstance(ckpt_obj, dict) and ckpt_obj.get("caus_schema") is not None
            else store_caus_schema
        )
        model = build_model(
            cfg,
            caus_schema=caus_schema,
            extra_dims=extra_dims,
        )
        state = ckpt_obj.get("model", ckpt_obj) if isinstance(ckpt_obj, dict) else ckpt_obj
        model.load_state_dict(state, strict=True)
        model = model.to(device)
        model.eval()

        eff_uid = compute_eff_uid(tr_split.col("user_id"), np.arange(tr_split.n, dtype=np.int64))
        train_mask = user_fold_mask(tr_split, train_fold)
        oof_mask = user_fold_mask(tr_split, oof_fold)
        train_fids = np.flatnonzero(train_mask).astype(np.int64)
        oof_fids = np.flatnonzero(oof_mask).astype(np.int64)
        train_eff_uids = eff_uid[train_fids]
        oof_eff_uids = eff_uid[oof_fids]

        tr_emb = GpuEmbeddingTable(tr_split, device=device)
        tr_transfer = BatchTransfer(
            tr_emb,
            beh_router=beh_router,
            extra_stores=extra_stores,
            regime="train",
            device=device,
            split_store=tr_split,
        )
        tr_ds = FeedDataset(
            tr_split,
            causal_store=causal_store,
            regime="train",
            hist_max=cfg.data.hist_max,
            work_dir=cfg.paths.work_dir,
            allow_all_rf1=(cfg.data.feed_set == "synthetic"),
            seed=cfg.train.seed,
        )
        batches = LengthBucketBatcher(
            tr_split.M,
            oof_fids,
            cells=cfg.eval.cells,
            shuffle=False,
            seed=cfg.train.seed,
            max_b=cfg.eval.max_b,
        ).batches
        loader_kw = _oof_loader_kwargs(cfg)
        loader = make_loader(
            tr_ds,
            batches,
            seed=cfg.train.seed,
            workers=loader_kw["workers"],
            np_batch=loader_kw["np_batch"],
        )
        n_batches = len(batches)
        if cfg.data.feed_set != "synthetic" and n_batches > 0:
            log_every = max(1, min(500, n_batches // 10))
            t_start = time.monotonic()

            def _iter_with_progress(inner: Any) -> Any:
                for idx, batch in enumerate(inner, start=1):
                    yield batch
                    if idx % log_every == 0 or idx == n_batches:
                        pct = 100.0 * float(idx) / float(n_batches)
                        elapsed = time.monotonic() - t_start
                        print(
                            f"[EXPORT-OOF] fold={oof_fold} batch={idx}/{n_batches} "
                            f"({pct:.1f}%) elapsed={elapsed:.1f}s",
                            file=sys.stderr,
                            flush=True,
                        )

            oof_iter: Any = _iter_with_progress(loader)
        else:
            oof_iter = loader

        trainer = Trainer(cfg, model, skip_preflight=True, device=device)
        export_meta = trainer.export_oof_predictions(
            args.out,
            oof_iter,
            train_eff_uids=train_eff_uids,
            oof_eff_uids=oof_eff_uids,
            transfer_fn=tr_transfer,
            n_rows=int(tr_split.c_off[-1]),
        )

        out_path = Path(args.out)
        sidecar_path = out_path.with_suffix(".meta.json")
        sidecar: Dict[str, Any] = {
            **export_meta,
            "train_fold": train_fold,
            "oof_fold": oof_fold,
            "ckpt_path": ckpt_path.as_posix(),
            "config_hash": cfg.config_hash(),
            "n_oof_feeds": int(oof_fids.size),
        }
        atomic_write_json(sidecar_path, sidecar)

        result: Dict[str, Any] = {
            **sidecar,
            "meta_path": sidecar_path.as_posix(),
        }
        if stitch_with:
            _, stitch_meta = stitch_oof_arrays(
                [args.out, *stitch_with],
                out_path=stitch_out,
                require_complete=True,
                require_disjoint=True,
            )
            result["stitch"] = stitch_meta

        _print_json(result)
        return 0
    finally:
        _close_runtime(
            {
                "tr_ds": tr_ds,
                "tr_split": tr_split,
                "beh_router": beh_router,
                "extra_stores": extra_stores,
            }
        )


def cmd_compare(args: argparse.Namespace) -> int:
    """Run tightened SignedPromotionGate comparing candidate vs base predictions."""
    from ranker_core.data.split import SplitStore
    from ranker_core.evaluation.signed_gate import SignedPromotionGate

    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    va_split = SplitStore(args.cache_dir, args.raw_dir, "val")
    te_split = SplitStore(args.cache_dir, args.raw_dir, "test") if (Path(args.cache_dir) / "test").is_dir() else None
    ctx = _make_val_ctx(va_split, te_split)

    base_by_regime: Dict[str, np.ndarray] = {}
    cand_by_regime: Dict[str, np.ndarray] = {}
    for reg in regimes:
        base_by_regime[reg] = np.load(_resolve_regime_path(args.base_dir, reg))
        cand_by_regime[reg] = np.load(_resolve_regime_path(args.cand_dir, reg))

    gate_cfg = GateConfig(
        gate_regime=regimes[0],
        private_regimes=tuple(regimes[1:]) if len(regimes) > 1 else (),
    )
    gate = SignedPromotionGate(gate_cfg)
    verdict = gate.evaluate(
        ctx=ctx,
        base_by_regime=base_by_regime,
        cand_or_delta_by_regime=cand_by_regime,
        is_delta=False,
        a=args.a,
    )
    payload = verdict.to_dict() if hasattr(verdict, "to_dict") else verdict.__dict__
    if args.json_out:
        atomic_write_json(args.json_out, payload)
    _print_json(payload)
    return 0 if getattr(verdict, "passed", False) else 1


def cmd_blend(args: argparse.Namespace) -> int:
    """Assemble an ensemble from a declarative JSON recipe via OfficialEnsembleAssembler."""
    from ranker_core.data.split import SplitStore
    from ranker_core.evaluation.ensemble import EnsembleRecipe, OfficialEnsembleAssembler

    recipe = EnsembleRecipe.from_json(args.recipe)
    va_split = SplitStore(args.cache_dir, args.raw_dir, "val")
    te_split = SplitStore(args.cache_dir, args.raw_dir, "test") if (Path(args.cache_dir) / "test").is_dir() else None
    val_ctx = _make_val_ctx(va_split, te_split)
    test_c_off = te_split.c_off if te_split is not None else None

    assembler = OfficialEnsembleAssembler(recipe)
    result = assembler.assemble(
        val_ctx,
        test_c_off=test_c_off,
        out_dir=args.out_dir or None,
    )
    _print_json(result)
    return 0


def cmd_ship(args: argparse.Namespace) -> int:
    """Run SubmissionShipper.ship (gate + PSI + tie-break + verified parquet export)."""
    from ranker_core.data.split import SplitStore
    from ranker_core.evaluation.submission import SubmissionShipper

    va_split = SplitStore(args.cache_dir, args.raw_dir, "val")
    te_split = SplitStore(args.cache_dir, args.raw_dir, "test")
    val_ctx = _make_val_ctx(va_split, te_split)

    priv_regimes = tuple(r.strip() for r in args.private_regimes.split(",") if r.strip())
    if "PrealOLD" in priv_regimes and not args.val_preal:
        raise SchemaError(
            "--private-regimes includes 'PrealOLD' but --val-preal was not provided"
        )
    if "PrealGAP" in priv_regimes and not args.val_preal_gap:
        raise SchemaError(
            "--private-regimes includes 'PrealGAP' but --val-preal-gap was not provided "
            "(silent fallback to --val-preal is forbidden)"
        )

    base_val_by_regime: Dict[str, np.ndarray] = {
        "G": np.load(_resolve_regime_path(args.inc_tpl, "G")),
        "P": np.load(_resolve_regime_path(args.inc_tpl, "P")),
    }
    cand_val_by_regime: Dict[str, np.ndarray] = {
        "G": np.load(args.val_g),
        "P": np.load(args.val_p),
    }
    if args.val_preal:
        base_val_by_regime["PrealOLD"] = np.load(_resolve_regime_path(args.inc_tpl, "PrealOLD"))
        cand_val_by_regime["PrealOLD"] = np.load(args.val_preal)
    if args.val_preal_gap:
        base_val_by_regime["PrealGAP"] = np.load(_resolve_regime_path(args.inc_tpl, "PrealGAP"))
        cand_val_by_regime["PrealGAP"] = np.load(args.val_preal_gap)
    test_scores = np.load(args.test_npy)

    if args.d8_tpl:
        _resolve_regime_path(args.d8_tpl, "G")

    member_deltas: Optional[Dict[str, Any]] = None
    if args.member_deltas_json:
        md_path = Path(args.member_deltas_json)
        if not md_path.is_file():
            raise FileNotFoundError(f"--member-deltas-json file not found: {md_path}")
        with open(md_path, "r", encoding="utf-8") as fp:
            loaded_md = json.load(fp)
        if not isinstance(loaded_md, dict):
            raise SchemaError("--member-deltas-json must decode to a JSON object")
        member_deltas = loaded_md

    extra_meta = {"d8_tpl": args.d8_tpl, "inc_tpl": args.inc_tpl}
    shipper = SubmissionShipper(GateConfig(private_regimes=priv_regimes))
    result = shipper.ship(
        tag=args.tag,
        val_ctx=val_ctx,
        base_val_by_regime=base_val_by_regime,
        cand_val_by_regime=cand_val_by_regime,
        test_scores=test_scores,
        sample_sub_path=args.sample_sub,
        test_feed_ids=np.asarray(_split_col(te_split, "feed_id"), dtype=np.int64),
        test_item_ids=np.asarray(_split_col(te_split, "c_item", "item_id"), dtype=np.int64),
        test_M=te_split.M,
        test_c_off=te_split.c_off,
        out_dir=args.out_dir,
        incumbent_pq_path=args.incumbent_pq or None,
        override_reason=args.override_reason or None,
        member_deltas=member_deltas,
        extra_metadata=extra_meta,
    )
    _print_json(result)
    return 0


def _candidate_ideas_roots(ideas_dir: str = "") -> List[Path]:
    """Return ordered idea root directories (supporting both repo ``ideas/`` and package ``ranker_core/ideas/``)."""
    if ideas_dir and str(ideas_dir).strip():
        return [Path(ideas_dir)]
    roots: List[Path] = []
    seen: set[Path] = set()
    for cand in (_repo_root() / "ideas", _pkg_root() / "ideas"):
        if cand.is_dir():
            rc = cand.resolve()
            if rc not in seen:
                seen.add(rc)
                roots.append(cand)
    return roots or [_pkg_root() / "ideas"]


def _resolve_idea_root_for_name(name: str, ideas_dir: str = "") -> Path:
    """Locate the root containing ``<root>/<name>/idea.json`` across candidate roots."""
    roots = _candidate_ideas_roots(ideas_dir)
    for r in roots:
        if (r / name / "idea.json").is_file():
            return r
    raise FileNotFoundError(
        f"Idea {name!r} not found in searched ideas directories: {[str(r) for r in roots]}"
    )


def cmd_new_idea(args: argparse.Namespace) -> int:
    """Scaffold a new idea directory under ``ideas/<name>/``."""
    from ranker_core.ideas.protocol import scaffold_idea

    if args.ideas_dir:
        ideas_root = Path(args.ideas_dir)
    elif (_repo_root() / "ideas").is_dir():
        ideas_root = _repo_root() / "ideas"
    else:
        ideas_root = _pkg_root() / "ideas"
    out = scaffold_idea(
        ideas_root=ideas_root,
        name=args.name,
        kind=args.kind,
        hypothesis=args.hypothesis,
        base_preset=args.base_preset,
    )
    _print_json(out if isinstance(out, dict) else {"created": str(out)})
    return 0


def cmd_list_ideas(args: argparse.Namespace) -> int:
    """List ideas and their verification/promotion status across active idea roots."""
    from ranker_core.ideas.protocol import list_ideas

    roots = _candidate_ideas_roots(args.ideas_dir)
    merged: List[Any] = []
    seen_names: set[str] = set()
    for r in roots:
        for meta in list_ideas(r):
            if meta.name not in seen_names:
                seen_names.add(meta.name)
                merged.append(meta)
    merged.sort(key=lambda m: m.name)
    if args.json:
        _print_json([i.to_dict() if hasattr(i, "to_dict") else i.__dict__ for i in merged])
        return 0
    if not merged:
        _print_line(f"No ideas found in {[str(r) for r in roots]}")
        return 0
    for meta in merged:
        _print_line(
            f"  {meta.name:28s} | {meta.kind:15s} | {meta.status:10s} | preset={meta.base_preset} | {meta.hypothesis}"
        )
    return 0


def cmd_verify_idea(args: argparse.Namespace) -> int:
    """Verify an idea (unit tests + Preflight G1-G4 + optional synthetic A/B)."""
    from ranker_core.ideas.protocol import verify_idea

    ideas_root = _resolve_idea_root_for_name(args.name, args.ideas_dir)
    res = verify_idea(
        ideas_root=ideas_root,
        name=args.name,
        run_smoke_ab=not args.no_ab,
        out_dir=args.out_dir or None,
    )
    _print_json(res)
    return 0 if res.get("passed", False) else 1


def cmd_promote_idea(args: argparse.Namespace) -> int:
    """Promote a verified idea into ranker_core/plugins/promoted/."""
    from ranker_core.ideas.protocol import promote_idea

    ideas_root = _resolve_idea_root_for_name(args.name, args.ideas_dir)
    res = promote_idea(
        ideas_root=ideas_root,
        core_root=_pkg_root(),
        name=args.name,
        force=args.force,
    )
    _print_json(res)
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    """Run unittest discovery across ranker_core/tests."""
    tests_dir = _repo_root() / "tests"
    if not tests_dir.is_dir():
        _print_line(f"Tests directory not found: {tests_dir}")
        return 1
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(tests_dir), pattern=args.pattern)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


# ---------------------------------------------------------------------------
# Wave Config Diff Matrix (Rule #3)
# ---------------------------------------------------------------------------

_DIFF_PRIORITY_COLS: Tuple[str, ...] = (
    "model.arch",
    "model.d",
    "model.cand_layers",
    "train.epochs",
    "train.stop_step",
    "train.seed",
    "train.init_ckpt",
    "optim.sched",
    "optim.lr",
    "optim.wsd_cd_frac",
    "loss.distill_w",
    "loss.aux",
    "loss.aux_end",
    "ideas",
    "model.extra_input_modules",
    "causal.expected_caus_dim",
    "causal.blocks",
    "extra_features",
    "data.cells",
    "data.max_b",
)

_DIFF_SHORT_PATH_LEAVES = frozenset({"init_ckpt", "teacher_path"})
_IDEA_VER_RE = re.compile(r"^(?P<stem>.+)_v(?P<ver>\d+)$")


def _expand_config_inputs(inputs: Sequence[str]) -> List[Path]:
    """Expand explicit JSON paths, directories (``*.json`` sorted), and glob patterns."""
    out: List[Path] = []
    seen: set[Path] = set()

    def _add_file(path: Path) -> None:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            out.append(path)

    for raw in inputs:
        text = str(raw).strip()
        if not text:
            continue
        if glob.has_magic(text):
            matches = sorted(glob.glob(text, recursive=True))
            for m in matches:
                mp = Path(m)
                if mp.is_dir():
                    for jf in sorted(mp.glob("*.json")):
                        if jf.is_file():
                            _add_file(jf)
                elif mp.is_file():
                    _add_file(mp)
        else:
            p = Path(text)
            if p.is_dir():
                for jf in sorted(p.glob("*.json")):
                    if jf.is_file():
                        _add_file(jf)
            elif p.is_file():
                _add_file(p)
            else:
                raise FileNotFoundError(f"Config path not found: {text}")

    if not out:
        raise FileNotFoundError(f"No config JSON files matched inputs: {list(inputs)!r}")
    return out


def _basename_for_display(path_str: str) -> str:
    s = str(path_str).strip()
    if not s:
        return ""
    norm = s.replace("\\", "/").rstrip("/")
    return norm.rsplit("/", 1)[-1] if "/" in norm else norm


def _canonical_value(val: Any) -> str:
    return json.dumps(val, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _format_scalar_display(val: Any, key: str = "") -> str:
    leaf = key.rsplit(".", 1)[-1]
    if val is None:
        return "-"
    if isinstance(val, bool):
        return "True" if val else "False"
    if isinstance(val, str):
        if leaf in _DIFF_SHORT_PATH_LEAVES and val.strip():
            return _basename_for_display(val)
        return val if val != "" else '""'
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        if not val:
            return "[]"
        if all(not isinstance(x, (dict, list)) for x in val):
            return "[" + ",".join(str(x) for x in val) + "]"
        return json.dumps(val, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    if isinstance(val, dict):
        if not val:
            return "{}"
        return json.dumps(val, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)
    return str(val)


def _summarize_extra_features(efs: Sequence[Mapping[str, Any]]) -> str:
    names = [str(ef.get("name", "?")) for ef in efs]
    return f"{len(efs)}:[{','.join(names)}]"


def _summarize_beh_manifolds(bms: Sequence[Mapping[str, Any]]) -> str:
    parts: List[str] = []
    for bm in bms:
        name = str(bm.get("name", "?"))
        dim = bm.get("dim", "?")
        gamma = bm.get("required_gamma")
        g_str = "-" if gamma is None else str(gamma)
        parts.append(f"{name}({dim},g={g_str})")
    return f"{len(bms)}:[{','.join(parts)}]"


def _summarize_causal_blocks(blocks: Sequence[str]) -> str:
    return f"{len(blocks)}:[{','.join(str(b) for b in blocks)}]"


def _flatten_config_dict(
    raw_dict: Mapping[str, Any],
    *,
    include_meta: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Flatten ``cfg.to_dict()`` into (compare_map, display_map) with compact summaries."""
    cmp_map: Dict[str, Any] = {}
    disp_map: Dict[str, str] = {}

    def _walk(obj: Any, prefix: str) -> None:
        if prefix in ("tag", "description") and not include_meta:
            return
        if prefix == "extra_features" and isinstance(obj, list):
            cmp_map[prefix] = obj
            disp_map[prefix] = _summarize_extra_features(obj)
            return
        if prefix == "beh_manifolds" and isinstance(obj, list):
            cmp_map[prefix] = obj
            disp_map[prefix] = _summarize_beh_manifolds(obj)
            return
        if prefix == "causal.blocks" and isinstance(obj, list):
            cmp_map[prefix] = obj
            disp_map[prefix] = _summarize_causal_blocks(obj)
            return
        if prefix == "model.extra_input_kwargs" and isinstance(obj, dict):
            for mod_name, mod_kwargs in sorted(obj.items()):
                sub_key = f"{prefix}.{mod_name}"
                cmp_map[sub_key] = mod_kwargs
                disp_map[sub_key] = _format_scalar_display(mod_kwargs, sub_key)
            return
        if isinstance(obj, Mapping):
            if not obj and prefix:
                cmp_map[prefix] = {}
                disp_map[prefix] = "{}"
                return
            for k in sorted(obj.keys()):
                child = f"{prefix}.{k}" if prefix else str(k)
                _walk(obj[k], child)
            return
        cmp_map[prefix] = obj
        disp_map[prefix] = _format_scalar_display(obj, prefix)

    _walk(raw_dict, "")
    return cmp_map, disp_map


def _discover_latest_idea_versions(ideas_dir: str = "") -> Dict[str, int]:
    """Scan candidate ideas roots for ``<stem>_v<m>`` directories and return max version per stem."""
    max_ver: Dict[str, int] = {}
    for root in _candidate_ideas_roots(ideas_dir):
        if not root.is_dir():
            continue
        for entry in root.iterdir():
            if not entry.is_dir() or entry.name.startswith((".", "__")):
                continue
            if not ((entry / "idea.json").is_file() or (entry / "plugin.py").is_file()):
                continue
            m = _IDEA_VER_RE.match(entry.name)
            if m:
                stem = m.group("stem")
                ver = int(m.group("ver"))
                if ver > max_ver.get(stem, -1):
                    max_ver[stem] = ver
    return max_ver


def compute_config_diff_matrix(
    config_paths: Sequence[Union[str, Path]],
    *,
    include_all: bool = False,
    include_meta: bool = False,
    ideas_dir: str = "",
) -> Dict[str, Any]:
    """Validate configs, compute wave diff matrix (only differing cols by default), and emit warnings."""
    _ensure_builtin_registries()
    paths = _expand_config_inputs([str(p) for p in config_paths])

    loaded: List[Tuple[Path, ExperimentConfig, Dict[str, Any]]] = []
    for p in paths:
        try:
            cfg = ExperimentConfig.from_json(p)
        except Exception as exc:
            raise type(exc)(f"{p}: {exc}") from exc
        loaded.append((p, cfg, cfg.to_dict()))

    cmp_maps: List[Dict[str, Any]] = []
    disp_maps: List[Dict[str, str]] = []
    all_keys: set[str] = set()
    for _, _, raw_d in loaded:
        cm, dm = _flatten_config_dict(raw_d, include_meta=include_meta)
        cmp_maps.append(cm)
        disp_maps.append(dm)
        all_keys.update(cm.keys())

    # Detect per-store diffs in extra_features (e.g. drop_feed, regime_paths, dir_path, prefix)
    # across configs that share the same store name, without exploding columns when one config omits extra_features.
    store_entries: Dict[str, List[Tuple[int, Mapping[str, Any]]]] = {}
    for idx, (_, _, raw_d) in enumerate(loaded):
        for ef in raw_d.get("extra_features", []) or []:
            if isinstance(ef, Mapping):
                sname = str(ef.get("name", "?"))
                store_entries.setdefault(sname, []).append((idx, ef))

    for sname, occurrences in sorted(store_entries.items()):
        if len(occurrences) < 2:
            continue
        sub_keys_all: set[str] = set()
        per_occ_flat: List[Tuple[int, Dict[str, Any], Dict[str, str]]] = []
        for idx, ef in occurrences:
            s_cmp: Dict[str, Any] = {}
            s_disp: Dict[str, str] = {}
            for fk, fv in sorted(ef.items()):
                if fk == "name":
                    continue
                if fk == "regime_paths" and isinstance(fv, Mapping):
                    for reg, rpath in sorted(fv.items()):
                        k = f"extra_features.{sname}.regime_paths.{reg}"
                        s_cmp[k] = rpath
                        s_disp[k] = _basename_for_display(str(rpath)) if str(rpath).strip() else '""'
                else:
                    k = f"extra_features.{sname}.{fk}"
                    s_cmp[k] = fv
                    s_disp[k] = _format_scalar_display(fv, k)
            sub_keys_all.update(s_cmp.keys())
            per_occ_flat.append((idx, s_cmp, s_disp))

        for sk in sorted(sub_keys_all):
            vals_present = {_canonical_value(s_cmp.get(sk)) for _, s_cmp, _ in per_occ_flat}
            if len(vals_present) >= 2:
                all_keys.add(sk)
                for idx, s_cmp, s_disp in per_occ_flat:
                    if sk in s_cmp:
                        cmp_maps[idx][sk] = s_cmp[sk]
                        disp_maps[idx][sk] = s_disp[sk]

    # Determine differing vs common columns
    diff_set: set[str] = set()
    common_count = 0
    _MISSING = object()
    for key in all_keys:
        canon_vals = set()
        for cm in cmp_maps:
            v = cm.get(key, _MISSING)
            canon_vals.add("<MISSING>" if v is _MISSING else _canonical_value(v))
        if len(canon_vals) >= 2:
            diff_set.add(key)
        else:
            common_count += 1

    selected_set = set(all_keys) if include_all else diff_set
    priority_present = [c for c in _DIFF_PRIORITY_COLS if c in selected_set]
    remaining = sorted(selected_set - set(priority_present))
    diff_columns = priority_present + remaining

    rows: List[Dict[str, Any]] = []
    for (p, cfg, _), dm in zip(loaded, disp_maps):
        row_vals = {col: dm.get(col, "-") for col in diff_columns}
        rows.append(
            {
                "config": p.name,
                "path": p.as_posix(),
                "tag": cfg.tag,
                "hash": cfg.config_hash(),
                "values": row_vals,
            }
        )

    # Structured warnings
    warnings: List[str] = []
    latest_ideas = _discover_latest_idea_versions(ideas_dir)

    # (a) Deprecated idea version & (b) uf2_pf with 2D PairFormer disabled
    for p, cfg, _ in loaded:
        seen_refs: set[str] = set()
        refs: List[str] = []
        for item in list(cfg.ideas) + list(cfg.model.extra_input_modules):
            s = str(item).strip()
            if s and s not in seen_refs:
                seen_refs.add(s)
                refs.append(s)
        for ref in refs:
            m = _IDEA_VER_RE.match(ref)
            if m:
                stem = m.group("stem")
                ver = int(m.group("ver"))
                latest = latest_ideas.get(stem, ver)
                if latest > ver:
                    warnings.append(
                        f"[DEPRECATED_IDEA] {p.name} ({cfg.tag}): references {ref!r} "
                        f"while newer {stem}_v{latest} exists"
                    )

        if cfg.model.arch == "uf2_pf" and (not cfg.model.pairformer_2d) and (not cfg.model.pairformer_v2):
            warnings.append(
                f"[UF2_PF_NO_2D] {p.name} ({cfg.tag}): model.arch='uf2_pf' has "
                "pairformer_2d=False and pairformer_v2=False (2D PairFormer disabled)"
            )

    # (c) Multi-seed experimental idea
    idea_groups: Dict[Tuple[Tuple[str, ...], str, float], List[Tuple[Path, ExperimentConfig]]] = {}
    for p, cfg, _ in loaded:
        if cfg.ideas:
            gkey = (tuple(sorted(cfg.ideas)), str(cfg.model.arch), float(cfg.loss.distill_w))
            idea_groups.setdefault(gkey, []).append((p, cfg))
    for (ideas_t, arch, distill_w), members in sorted(idea_groups.items()):
        seeds = sorted({int(c.train.seed) for _, c in members})
        if len(members) > 1 and len(seeds) > 1:
            tags = [c.tag for _, c in members]
            warnings.append(
                f"[MULTI_SEED_IDEA] ideas={list(ideas_t)} arch={arch} distill_w={distill_w}: "
                f"{len(members)} configs run with multiple seeds={seeds} ({', '.join(tags)})"
            )

    return {
        "count": len(loaded),
        "configs": [p.as_posix() for p, _, _ in loaded],
        "diff_columns": diff_columns,
        "common_count": common_count,
        "rows": rows,
        "warnings": warnings,
    }


def _format_config_diff_table(matrix: Mapping[str, Any]) -> str:
    """Render a compact ASCII table + warnings section for ``compute_config_diff_matrix``."""
    count = int(matrix.get("count", 0))
    diff_cols = list(matrix.get("diff_columns", ()))
    common_count = int(matrix.get("common_count", 0))
    rows = list(matrix.get("rows", ()))
    warnings = list(matrix.get("warnings", ()))

    lines: List[str] = [
        f"Config Diff Matrix: {count} configs | {len(diff_cols)} differing cols | {common_count} common cols hidden"
    ]

    if not rows:
        lines.append("(no configs)")
    elif not diff_cols:
        lines.append("(all compared fields are identical across configs)")
        for r in rows:
            lines.append(f"  - {r.get('config', r.get('tag', ''))} (hash={r.get('hash', '')})")
    else:
        headers = ["config"] + diff_cols
        table_rows: List[List[str]] = []
        for r in rows:
            vals = r.get("values", {})
            table_rows.append([str(r.get("config", ""))] + [str(vals.get(c, "-")) for c in diff_cols])

        widths = [len(h) for h in headers]
        for tr in table_rows:
            for idx, cell in enumerate(tr):
                if len(cell) > widths[idx]:
                    widths[idx] = len(cell)

        fmt_row = lambda cells: " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells))
        lines.append(fmt_row(headers))
        lines.append("-+-".join("-" * w for w in widths))
        for tr in table_rows:
            lines.append(fmt_row(tr))

    if warnings:
        lines.append("")
        lines.append(f"Warnings ({len(warnings)}):")
        for w in warnings:
            lines.append(f"  [WARN] {w}")

    return "\n".join(lines)


def cmd_diff_configs(args: argparse.Namespace) -> int:
    """Compare multiple ExperimentConfig JSON files and print differing fields + wave warnings."""
    paths = _expand_config_inputs(args.configs)
    matrix = compute_config_diff_matrix(
        paths,
        include_all=bool(args.all_fields),
        include_meta=bool(args.include_meta),
        ideas_dir=str(args.ideas_dir or ""),
    )
    if args.json:
        _print_json(matrix)
    else:
        _print_line(_format_config_diff_table(matrix))
    if args.strict_warnings and matrix["warnings"]:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Parser construction & entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ranker-core",
        description="Modular CTR & ranking experimentation lab for Avito.",
    )
    parser.add_argument("--version", action="version", version=f"ranker_core {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check Python, PyTorch, CUDA, Numba, data paths, and registries.")
    p_doc.add_argument("--data-root", default=os.environ.get("AVITO_DATA_ROOT", "."), help="Root directory containing cache/competition folders.")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_doc.set_defaults(func=cmd_doctor)

    # preflight
    p_pf = sub.add_parser("preflight", help="Run G1-G5 preflight checks for an ExperimentConfig.")
    p_pf.add_argument("--config", required=True, help="Path to ExperimentConfig JSON.")
    p_pf.add_argument("--override", action="append", default=[], help="Dot-notation override KEY=VAL (repeatable).")
    p_pf.add_argument("--check-data", action="store_true", help="Validate against real disk data instead of synthetic.")
    p_pf.add_argument("--check-hardware", action="store_true", help="Run G5 CUDA/VRAM/RAM hardware check.")
    p_pf.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_pf.set_defaults(func=cmd_preflight)

    # audit-feature
    p_af = sub.add_parser("audit-feature", help="Audit a feature block for sign flip, leakage, PSI, and clogit residual.")
    p_af.add_argument("--block-dir", default="", help="Directory containing block .npy files and *_names.json.")
    p_af.add_argument("--block-name", default="", help="Optional block stem name inside --block-dir.")
    p_af.add_argument("--train", default="", help="Path to train feature .npy.")
    p_af.add_argument("--val-g", default="", help="Path to val G feature .npy.")
    p_af.add_argument("--val-p", default="", help="Optional path to val P feature .npy.")
    p_af.add_argument("--val-preal", default="", help="Optional path to val PrealOLD feature .npy.")
    p_af.add_argument("--val-preal-gap", default="", help="Optional path to val PrealGAP feature .npy.")
    p_af.add_argument("--test-pub", default="", help="Optional path to test public feature .npy for PSI.")
    p_af.add_argument("--test-prv", default="", help="Optional path to test private feature .npy for PSI.")
    p_af.add_argument("--work-dir", default=os.environ.get("AVITO_WORK_DIR", "./work"), help="Directory containing train_rand_feeds.npy.")
    p_af.add_argument("--allow-all-rf1", action="store_true", help="Explicitly allow treating all train feeds as rf==1 (synthetic only).")
    p_af.add_argument("--names", default="", help="Path to names JSON or comma-separated feature names.")
    p_af.add_argument("--cache-dir", default=os.environ.get("AVITO_CACHE_DIR", "./cache"), help="Cache directory with train/val splits.")
    p_af.add_argument("--raw-dir", default=os.environ.get("AVITO_RAW_DIR", "./competition"), help="Raw competition directory.")
    p_af.add_argument("--base-scores", default="", help="Optional incumbent val_G scores .npy for clogit residual screen.")
    p_af.add_argument("--n-perm", type=int, default=100, help="Permutations for conditional logit screen.")
    p_af.add_argument("--json-out", default="", help="Optional path to write JSON audit report.")
    p_af.set_defaults(func=cmd_audit_feature)

    # train
    p_tr = sub.add_parser("train", help="Train a model with preflight, watchdogs, safe checkpoints, and ledger.")
    p_tr.add_argument("--config", required=True, help="Path to ExperimentConfig JSON.")
    p_tr.add_argument("--override", action="append", default=[], help="Dot-notation override KEY=VAL (repeatable).")
    p_tr.add_argument("--skip-preflight", action="store_true", help="Skip automatic preflight before step 0.")
    p_tr.add_argument(
        "--eval-step0",
        dest="eval_step0",
        action="store_true",
        default=None,
        help="Force step-0 validation evaluation before step 1 (default: auto when train.init_ckpt is set).",
    )
    p_tr.add_argument(
        "--no-eval-step0",
        dest="eval_step0",
        action="store_false",
        help="Disable automatic step-0 validation evaluation when train.init_ckpt is set.",
    )
    p_tr.set_defaults(func=cmd_train)

    # diff-configs
    p_dc = sub.add_parser(
        "diff-configs",
        help="Compare multiple ExperimentConfig JSON files and print differing fields + wave warnings.",
    )
    p_dc.add_argument(
        "configs",
        nargs="+",
        help="Config JSON paths, directories (*.json), or glob patterns.",
    )
    p_dc.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_dc.add_argument("--all-fields", action="store_true", help="Include common/identical fields in the matrix.")
    p_dc.add_argument("--include-meta", action="store_true", help="Include tag and description metadata columns.")
    p_dc.add_argument("--ideas-dir", default="", help="Optional custom ideas root directory.")
    p_dc.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Return exit code 1 if any wave warnings are emitted.",
    )
    p_dc.set_defaults(func=cmd_diff_configs)

    # eval
    p_ev = sub.add_parser("eval", help="Evaluate a checkpoint across explicit regimes.")
    p_ev.add_argument("--ckpt", required=True, help="Path to model checkpoint (.pt).")
    p_ev.add_argument("--config", required=True, help="Path to ExperimentConfig JSON.")
    p_ev.add_argument("--override", action="append", default=[], help="Dot-notation override KEY=VAL (repeatable).")
    p_ev.add_argument("--regimes", default="L,G,P,PrealOLD", help="Comma-separated regimes to evaluate.")
    p_ev.add_argument("--out-dir", default="", help="Output directory for .npy scores and .meta.json.")
    p_ev.add_argument(
        "--zero-sym-blocks",
        action="store_true",
        default=False,
        help="Mask symvt/symcand blocks to NaN during PrealGAP evaluation (leak-free PrealGAP_CLEAN).",
    )
    p_ev.add_argument(
        "--no-allow-val-sym-leak",
        action="store_true",
        default=False,
        help="Raise LeakageDetectedError if PrealGAP symvt/symcand resolve outside gap14_root (unless --zero-sym-blocks).",
    )
    p_ev.set_defaults(func=cmd_eval)

    # export-oof
    p_oof = sub.add_parser(
        "export-oof",
        help="Export strictly user-fold-isolated float32 OOF predictions on train split (+ optional stitching).",
    )
    p_oof.add_argument("--config", required=True, help="Path to ExperimentConfig JSON.")
    p_oof.add_argument("--ckpt", required=True, help="Path to trained model checkpoint (.pt).")
    p_oof.add_argument("--override", action="append", default=[], help="Dot-notation override KEY=VAL (repeatable).")
    p_oof.add_argument(
        "--oof-fold",
        default="",
        help="Target OOF user-fold spec (e.g. '1/2'); auto-inferred as opposite fold for 2-fold configs when omitted.",
    )
    p_oof.add_argument("--out", required=True, help="Output .npy path for float32 OOF scores.")
    p_oof.add_argument(
        "--stitch-with",
        action="append",
        default=[],
        help="Optional additional fold .npy file(s) to stitch with --out (repeatable).",
    )
    p_oof.add_argument(
        "--stitch-out",
        default="",
        help="Output .npy path for stitched float32 OOF teacher (required when --stitch-with is provided).",
    )
    p_oof.set_defaults(func=cmd_export_oof)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare candidate vs base via tightened SignedPromotionGate.")
    p_cmp.add_argument("--base-dir", required=True, help="Base directory or template with {regime}.")
    p_cmp.add_argument("--cand-dir", required=True, help="Candidate directory or template with {regime}.")
    p_cmp.add_argument("--regimes", default="G,PrealOLD,P", help="Comma-separated regimes (first is gate_regime).")
    p_cmp.add_argument("--a", type=float, default=1.0, help="Step size alpha for signed test.")
    p_cmp.add_argument("--cache-dir", default=os.environ.get("AVITO_CACHE_DIR", "./cache"), help="Cache directory containing val/test splits.")
    p_cmp.add_argument("--raw-dir", default=os.environ.get("AVITO_RAW_DIR", "./competition"), help="Raw competition directory.")
    p_cmp.add_argument("--json-out", default="", help="Optional path to save JSON verdict.")
    p_cmp.set_defaults(func=cmd_compare)

    # blend
    p_bl = sub.add_parser("blend", help="Assemble an official ensemble from a JSON recipe.")
    p_bl.add_argument("--recipe", required=True, help="Path to EnsembleRecipe JSON.")
    p_bl.add_argument("--out-dir", default="", help="Output directory for assembled predictions and manifest.")
    p_bl.add_argument("--cache-dir", default=os.environ.get("AVITO_CACHE_DIR", "./cache"), help="Cache directory containing val/test splits.")
    p_bl.add_argument("--raw-dir", default=os.environ.get("AVITO_RAW_DIR", "./competition"), help="Raw competition directory.")
    p_bl.set_defaults(func=cmd_blend)

    # ship
    p_sh = sub.add_parser("ship", help="Gate, tie-break, export, and verify a submission parquet.")
    p_sh.add_argument("--tag", required=True, help="Submission tag.")
    p_sh.add_argument("--val-g", required=True, help="Candidate val G scores .npy.")
    p_sh.add_argument("--val-preal", default="", help="Candidate val PrealOLD scores .npy.")
    p_sh.add_argument("--val-preal-gap", default="", help="Candidate val PrealGAP scores .npy (required when private-regimes includes PrealGAP).")
    p_sh.add_argument("--private-regimes", default="PrealOLD,P", help="Comma-separated private-like regimes for SignedPromotionGate (e.g. PrealGAP,P or PrealOLD,PrealGAP,P).")
    p_sh.add_argument("--val-p", required=True, help="Candidate val P scores .npy.")
    p_sh.add_argument("--test-npy", required=True, help="Candidate test scores .npy.")
    p_sh.add_argument("--d8-tpl", default="", help="Optional D8S4 reference template with {regime} (validated if provided).")
    p_sh.add_argument("--inc-tpl", required=True, help="Incumbent reference template with {regime}.")
    p_sh.add_argument("--incumbent-pq", required=True, help="Incumbent submission parquet for correlation check.")
    p_sh.add_argument("--member-deltas-json", default="", help="Optional JSON mapping member->val_G delta_u for audit_member_swaps.")
    p_sh.add_argument("--out-dir", required=True, help="Output directory for parquet and ship manifest.")
    p_sh.add_argument("--sample-sub", default=os.environ.get("AVITO_SAMPLE_SUB", "./competition/sample_submission.parquet"), help="Sample submission parquet.")
    p_sh.add_argument("--cache-dir", default=os.environ.get("AVITO_CACHE_DIR", "./cache"), help="Cache directory.")
    p_sh.add_argument("--raw-dir", default=os.environ.get("AVITO_RAW_DIR", "./competition"), help="Raw competition directory.")
    p_sh.add_argument("--override-reason", default="", help="Explicit reason to override a blocked gate.")
    p_sh.set_defaults(func=cmd_ship)

    # new-idea
    p_ni = sub.add_parser("new-idea", help="Scaffold a new idea plugin under ideas/<name>/.")
    p_ni.add_argument("--name", required=True, help="Idea identifier (snake_case).")
    p_ni.add_argument(
        "--kind",
        required=True,
        choices=("input_module", "backbone", "loss", "pos_bias", "feature_builder", "postprocessor"),
        help="Idea registry kind.",
    )
    p_ni.add_argument("--hypothesis", required=True, help="Short testable hypothesis.")
    p_ni.add_argument("--base-preset", default="smoke_synthetic", help="Base preset name.")
    p_ni.add_argument("--ideas-dir", default="", help="Optional custom ideas root directory.")
    p_ni.set_defaults(func=cmd_new_idea)

    # list-ideas
    p_li = sub.add_parser("list-ideas", help="List all ideas and their statuses.")
    p_li.add_argument("--ideas-dir", default="", help="Optional custom ideas root directory.")
    p_li.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    p_li.set_defaults(func=cmd_list_ideas)

    # verify-idea
    p_vi = sub.add_parser("verify-idea", help="Verify an idea (tests + G1-G4 preflight + synthetic A/B).")
    p_vi.add_argument("--name", required=True, help="Idea name to verify.")
    p_vi.add_argument("--no-ab", action="store_true", help="Skip synthetic A/B smoke comparison.")
    p_vi.add_argument("--ideas-dir", default="", help="Optional custom ideas root directory.")
    p_vi.add_argument("--out-dir", default="", help="Optional output directory for verification artifacts.")
    p_vi.set_defaults(func=cmd_verify_idea)

    # promote-idea
    p_pi = sub.add_parser("promote-idea", help="Promote a verified idea into ranker_core/plugins/promoted/.")
    p_pi.add_argument("--name", required=True, help="Idea name to promote.")
    p_pi.add_argument("--force", action="store_true", help="Promote even without passing verification receipt.")
    p_pi.add_argument("--ideas-dir", default="", help="Optional custom ideas root directory.")
    p_pi.set_defaults(func=cmd_promote_idea)

    # selftest
    p_st = sub.add_parser("selftest", help="Run unittest discovery across ranker_core/tests.")
    p_st.add_argument("--pattern", default="test_*.py", help="Test filename pattern.")
    p_st.set_defaults(func=cmd_selftest)

    return parser


def _configure_cuda_tf32() -> None:
    """Enable CUDA TF32 matmul/cuDNN fast path when CUDA is available (no-op on CPU)."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    except Exception:
        pass


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_cuda_tf32()
    try:
        return int(args.func(args))
    except (ContractViolationError, LeakageDetectedError, GateBlockedError, SchemaError) as exc:
        print(f"ERROR [{type(exc).__name__}]: {exc}", file=sys.stderr, flush=True)
        return 2
    except FileNotFoundError as exc:
        print(f"ERROR [FileNotFoundError]: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
