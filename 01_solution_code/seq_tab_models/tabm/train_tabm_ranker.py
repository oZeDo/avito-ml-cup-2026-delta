"""Dynamic training, config presets, and strict-contract evaluation runner for TabM-PLR.

Zero edits to ``01_solution_code/ranker_core``:
  - Registers ``"tabm_plr"`` dynamically via ``tabm_plr`` import before loading configs.
  - Builds ``TabMOutputHead`` + ``build_pos_bias(..., h_dim=d_tabm)`` (strict contract).
  - Reloads checkpoints ``strict=True`` via ``build_tabm_model`` and passes ``model=loaded_model``
    explicitly to ``MultiRegimeEvaluator`` (prevents stock ``FP32OutputHead`` crash).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import logging
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

try:
    from ..hstu.async_prefetch_hstu import (
        enable_fast_cuda_math,
        explain_async_prefetch_bypass,
        wrap_train_loop_async_prefetch,
    )
    from .plr import ensure_seq_tab_paths, fit_plr_quantiles
    from .procrustes_beh import ProcrustesBehRouter, ProcrustesMultiRegimeEvaluator, patched_multi_beh_router
    from .specops import XpImpC50Store, build_xp_imp_c50, patched_eval_batch_transfer_xp, wrap_transfer_with_xp_imp
    from .tabm_plr import TabMPLRBackbone, build_tabm_model  # registers "tabm_plr" & "moonshot_stop" dynamically
    from .tabm_loss_and_runner import TabMCompositeLoss, build_tabm_optimizer, tabm_grad_diagnostics
except ImportError:
    _tabm_dir = Path(__file__).resolve().parent
    _mroot = _tabm_dir.parent
    for _p in (str(_mroot.parent), str(_mroot)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from seq_tab_models.hstu.async_prefetch_hstu import (
        enable_fast_cuda_math,
        explain_async_prefetch_bypass,
        wrap_train_loop_async_prefetch,
    )
    from seq_tab_models.tabm.plr import ensure_seq_tab_paths, fit_plr_quantiles
    from seq_tab_models.tabm.procrustes_beh import ProcrustesBehRouter, ProcrustesMultiRegimeEvaluator, patched_multi_beh_router
    from seq_tab_models.tabm.specops import XpImpC50Store, build_xp_imp_c50, patched_eval_batch_transfer_xp, wrap_transfer_with_xp_imp
    from seq_tab_models.tabm.tabm_plr import TabMPLRBackbone, build_tabm_model  # registers "tabm_plr" & "moonshot_stop" dynamically
    from seq_tab_models.tabm.tabm_loss_and_runner import TabMCompositeLoss, build_tabm_optimizer, tabm_grad_diagnostics

SEQ_TAB_ROOT, AVITO_REPO = ensure_seq_tab_paths()

from ranker_core.cli import (  # noqa: E402
    _build_runtime_components,
    _ensure_builtin_registries,
    _load_config,
    cmd_export_oof,
    parse_overrides,
)
from ranker_core.core.config import ExperimentConfig  # noqa: E402
from ranker_core.core.types import ContractViolationError  # noqa: E402
from ranker_core.data.feature_store import compute_or_load_stats  # noqa: E402
from ranker_core.evaluation.multi_regime import MultiRegimeEvaluator  # noqa: E402
from ranker_core.guards.preflight import run_preflight  # noqa: E402
from ranker_core.models.pos_bias import build_pos_bias  # noqa: E402
from ranker_core.training.optim import LRScheduler  # noqa: E402
from ranker_core.training.trainer import Predictor, Trainer  # noqa: E402

_ensure_builtin_registries()


TABM_PRESETS: Tuple[str, ...] = (
    "no_kd",
    "teacher_g35",
    "oof_p06_v3",
    "m4p25",
    "mc_rescue",
)


def create_tabm_experiment_config(
    base_config: Union[ExperimentConfig, Mapping[str, Any], str, Path],
    *,
    tag: Optional[str] = None,
    preset: Optional[str] = None,
    quantiles_path: str = "",
    teacher_path: str = "",
    user_fold: Optional[str] = None,
    d_enc: int = 256,
    d_tabm: int = 512,
    k_ensembles: int = 32,
    n_blocks: int = 4,
    n_bins: int = 24,
    d_e: int = 16,
    d_ctx: int = 64,
    alpha_mc: Optional[float] = None,
    mc_bce_w: Optional[float] = None,
    use_beh_history: bool = True,
    require_quantiles: bool = False,
    use_v2_signals: Optional[bool] = None,
    procrustes_q_path: Optional[str] = None,
    use_procrustes_coords: Optional[bool] = None,
    procrustes_coord_manifolds: Optional[Sequence[int]] = None,
    procrustes_manifolds: Optional[Sequence[str]] = None,
    sync_input_masks: Optional[bool] = None,
    chunk_k: Optional[int] = None,
    rdrop_cd_w: Optional[float] = None,
    rdrop_cd_frac: Optional[float] = None,
    rdrop_temp: Optional[float] = None,
    sl_trunc_n1: Optional[Any] = None,
    sl_long_th: Optional[int] = None,
    use_pop_light: Optional[bool] = None,
    pop_light_blocks: Optional[Sequence[str]] = None,
    pop_light_fs_prefixes: Optional[Sequence[str]] = None,
    use_xp_imp: Optional[bool] = None,
    xp_imp_dir: Optional[str] = None,
    require_xp_imp: Optional[bool] = None,
    xp_imp_auto_build: Optional[bool] = None,
    pos_bias_kind: Optional[str] = None,
    rtok: Optional[int] = None,
    overrides: Optional[Mapping[str, Any]] = None,
) -> ExperimentConfig:
    """Create a validated TabM-PLR ``ExperimentConfig`` from a base template + optional preset."""
    if preset is not None and preset not in TABM_PRESETS:
        raise ContractViolationError(f"Unknown TabM preset {preset!r}; expected one of {TABM_PRESETS} or None")

    if isinstance(base_config, (str, Path)):
        cfg = ExperimentConfig.from_json(base_config)
    elif isinstance(base_config, Mapping):
        cfg = ExperimentConfig.from_dict(base_config)
    else:
        cfg = base_config

    bb_kw = dict(cfg.model.custom_backbone_kwargs or {})
    bb_kw.update(
        {
            "d_tabm": int(d_tabm),
            "k": int(k_ensembles),
            "n_blocks": int(n_blocks),
            "n_bins": int(n_bins),
            "d_e": int(d_e),
            "d_ctx": int(d_ctx),
            "use_beh_history": bool(use_beh_history),
            "use_c_side": False,
            "require_quantiles": bool(require_quantiles),
        }
    )
    if quantiles_path.strip():
        bb_kw["quantiles_path"] = str(quantiles_path).strip()

    patch: Dict[str, Any] = {
        "model.arch": "tabm_plr",
        "model.family": str(cfg.model.family),
        "model.d": int(d_enc),
        # Enforce exact ModelConfig.ta2 types (`ta2` int bottleneck rank, no `ta2_heads`).
        "model.ta2": 128 if int(cfg.model.ta2) <= 1 else int(cfg.model.ta2),
        "model.ta2k": 1,
        "model.ta2nl": True,
        "model.custom_backbone_kwargs": bb_kw,
        # Enforce use_c_side=False -> chead=False.
        "causal.chead": False,
        "train.fp32_head": True,
        "loss.z_loss_w": float(cfg.loss.z_loss_w) if float(cfg.loss.z_loss_w) > 0.0 else 1e-4,
    }
    # Isolate artifacts & ledger strictly inside seq_tab_models (never write into ranker_core/runs).
    default_moonshot_runs = (SEQ_TAB_ROOT / "runs" / "tabm").as_posix()
    raw_out = str(cfg.paths.out_dir).strip()
    if raw_out in ("", "runs", "runs/"):
        patch["paths.out_dir"] = default_moonshot_runs
    eff_out = str(patch.get("paths.out_dir", raw_out or default_moonshot_runs))
    raw_ledger = str(cfg.paths.ledger_path).strip()
    if raw_ledger in ("", "runs/ledger.jsonl") or "ranker_core" in raw_ledger:
        patch["paths.ledger_path"] = f"{eff_out.rstrip('/')}/ledger.jsonl"
    if tag:
        patch["tag"] = str(tag)
    if user_fold is not None:
        patch["data.user_fold"] = str(user_fold)

    if preset == "no_kd":
        patch["loss.distill_w"] = 0.0
        patch["loss.teacher_path"] = ""
    elif preset in ("teacher_g35", "oof_p06_v3"):
        eff_tp = teacher_path.strip() or cfg.loss.teacher_path.strip()
        if eff_tp:
            patch["loss.teacher_path"] = eff_tp
            patch["loss.distill_w"] = float(cfg.loss.distill_w) if float(cfg.loss.distill_w) > 0.0 else 0.10
            patch["loss.distill_on_s"] = True
    elif preset == "m4p25":
        # m4p25 is live_fresh mask_cols=[11..14], mask_cols_p=0.25 with causal.prv_drop=0.0 (mask-sync invariant).
        patch["causal.prv_drop"] = 0.0
        if cfg.extra_features:
            upd_extras = []
            for ef in cfg.extra_features:
                ef_d = {
                    "name": ef.name,
                    "dir_path": ef.dir_path,
                    "prefix": ef.prefix,
                    "drop_feed": float(ef.drop_feed),
                    "regime_paths": dict(ef.regime_paths),
                    "mask_cols": list(ef.mask_cols),
                    "mask_cols_p": float(ef.mask_cols_p),
                    "feed_level": bool(ef.feed_level),
                }
                if ef.name == "live_fresh":
                    ef_d["mask_cols"] = [11, 12, 13, 14]
                    ef_d["mask_cols_p"] = 0.25
                upd_extras.append(ef_d)
            patch["extra_features"] = upd_extras
    elif preset == "mc_rescue":
        if teacher_path.strip():
            patch["loss.teacher_path"] = teacher_path.strip()
            patch["loss.distill_w"] = float(cfg.loss.distill_w) if float(cfg.loss.distill_w) > 0.0 else 0.10
        else:
            patch["loss.distill_w"] = 0.0
            patch["loss.teacher_path"] = ""
        bb_kw["alpha_mc"] = float(0.025 if alpha_mc is None else alpha_mc)
        bb_kw["mc_bce_w"] = float(0.05 if mc_bce_w is None else mc_bce_w)

    if alpha_mc is not None:
        bb_kw["alpha_mc"] = float(alpha_mc)
    if mc_bce_w is not None:
        bb_kw["mc_bce_w"] = float(mc_bce_w)
    if use_v2_signals is not None:
        bb_kw["use_v2_signals"] = bool(use_v2_signals)
    if procrustes_q_path is not None:
        bb_kw["procrustes_q_path"] = str(procrustes_q_path).strip()
    if use_procrustes_coords is not None:
        bb_kw["use_procrustes_coords"] = bool(use_procrustes_coords)
    if procrustes_coord_manifolds is not None:
        bb_kw["procrustes_coord_manifolds"] = [int(i) for i in procrustes_coord_manifolds]
    if procrustes_manifolds is not None:
        bb_kw["procrustes_manifolds"] = [str(m) for m in procrustes_manifolds]
    if sync_input_masks is not None:
        bb_kw["sync_input_masks"] = bool(sync_input_masks)
    if chunk_k is not None:
        bb_kw["chunk_k"] = int(chunk_k)
    if rdrop_cd_w is not None:
        bb_kw["rdrop_cd_w"] = float(rdrop_cd_w)
    if rdrop_cd_frac is not None:
        bb_kw["rdrop_cd_frac"] = float(rdrop_cd_frac)
    if rdrop_temp is not None:
        bb_kw["rdrop_temp"] = float(rdrop_temp)
    if sl_trunc_n1 is not None:
        bb_kw["sl_trunc_n1"] = sl_trunc_n1
    if sl_long_th is not None:
        bb_kw["sl_long_th"] = int(sl_long_th)
    if use_pop_light is not None:
        bb_kw["use_pop_light"] = bool(use_pop_light)
    if pop_light_blocks is not None:
        bb_kw["pop_light_blocks"] = [str(x) for x in pop_light_blocks]
    if pop_light_fs_prefixes is not None:
        bb_kw["pop_light_fs_prefixes"] = [str(x) for x in pop_light_fs_prefixes]
    if use_xp_imp is not None:
        bb_kw["use_xp_imp"] = bool(use_xp_imp)
    if xp_imp_dir is not None:
        bb_kw["xp_imp_dir"] = str(xp_imp_dir).strip()
    if require_xp_imp is not None:
        bb_kw["require_xp_imp"] = bool(require_xp_imp)
    if xp_imp_auto_build is not None:
        bb_kw["xp_imp_auto_build"] = bool(xp_imp_auto_build)
    if pos_bias_kind is not None:
        patch["pos_bias.kind"] = str(pos_bias_kind).strip()
    if rtok is not None:
        patch["model.rtok"] = int(rtok)

    if overrides:
        for k, v in overrides.items():
            patch[str(k)] = v

    return cfg.with_overrides(patch)


def _estimate_total_steps(cfg: ExperimentConfig, train_batches_fn: Any) -> int:
    loader0 = train_batches_fn(0)
    try:
        steps_per_epoch = max(1, len(loader0))
    except TypeError:
        steps_per_epoch = max(1, sum(1 for _ in loader0))
    est = max(1, int(round(float(cfg.train.epochs) * float(steps_per_epoch))))
    if int(cfg.train.stop_step) > 0:
        return min(est, int(cfg.train.stop_step))
    return est


def _enable_cuda_tf32() -> None:
    enable_fast_cuda_math()


def _resolve_xp_imp_dir(cfg: ExperimentConfig) -> str:
    """Resolve the causal ``xp_imp_c50`` sidecar directory when ``use_xp_imp`` is enabled."""
    bb_kw = cfg.model.custom_backbone_kwargs or {}
    if not bool(bb_kw.get("use_xp_imp", False)):
        return ""
    raw = str(bb_kw.get("xp_imp_dir", "")).strip()
    return raw or str(Path(cfg.paths.out_dir) / "xp_imp_c50")


def build_tabm_runtime_bundle(
    cfg: ExperimentConfig,
    *,
    use_real_data: bool = True,
    max_feeds_cap: Optional[int] = None,
    chunk_k: Optional[int] = None,
    alpha_mc: Optional[float] = None,
    mc_bce_w: Optional[float] = None,
    total_steps: Optional[int] = None,
    need_optimizer: bool = True,
) -> Dict[str, Any]:
    """Build runtime loaders, TabM model, PosBias(h_dim=d_tabm), TabMCompositeLoss, optimizer, scheduler.

    Uses a lightweight tiny ``ranker_v3`` stub for ``_build_runtime_components`` so we never
    double-allocate full ``TabMPLR(512, k=32)`` weights or reload ``.npz`` quantiles twice.
    """
    _ensure_builtin_registries()
    _enable_cuda_tf32()
    cfg_stores = cfg.with_overrides(
        {
            "model.arch": "ranker_v3",
            "model.d": 16,
            "model.heads": 2,
            "model.hist_layers": 1,
            "model.cand_layers": 1,
            "model.ta": False,
            "model.ta2": 0,
            "model.tabr16": False,
            "model.ctx_comp": False,
            "model.beh_impute": False,
            "model.custom_backbone_kwargs": {},
            "causal.chead": False,
        }
    )
    bundle = _build_runtime_components(
        cfg_stores,
        use_real_data=use_real_data,
        max_feeds_cap=max_feeds_cap,
    )
    dev = bundle["device"]

    caus_stats = None
    caus_schema = bundle.get("caus_schema")
    if cfg.causal.enabled and bundle.get("causal_store") is not None:
        cs = bundle["causal_store"]
        caus_schema = cs.schema_dict() if caus_schema is None else caus_schema
        ce_prev = getattr(bundle["model"].encoder, "caus_enc", None)
        if ce_prev is not None and hasattr(ce_prev, "c_mu") and hasattr(ce_prev, "c_sd"):
            caus_stats = np.stack(
                [ce_prev.c_mu.detach().cpu().numpy(), ce_prev.c_sd.detach().cpu().numpy()],
                axis=0,
            ).astype(np.float32)
        else:
            train_lag_dir = cs._resolve_train_lag_dir(cs.lags[0])
            caus_stats = compute_or_load_stats(train_lag_dir, cs.blocks, cs.keep_map)

    # Free tiny dummy model before allocating full TabMPLR.
    bundle.pop("model", None)
    bundle.pop("pos_bias", None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    extra_dims = {st.name: int(st.dim) for st in (bundle.get("extra_stores") or ())}
    model = build_tabm_model(
        cfg,
        caus_stats=caus_stats,
        caus_schema=caus_schema,
        extra_dims=extra_dims,
    ).to(dev)

    d_tabm = int(getattr(model.backbone, "d_tabm", 512))
    pos_bias = build_pos_bias(cfg.pos_bias, h_dim=d_tabm).to(dev)

    loss_fn = TabMCompositeLoss(
        cfg,
        chunk_k=chunk_k,
        alpha_mc=alpha_mc,
        mc_bce_w=mc_bce_w,
    ).to(dev)

    if need_optimizer:
        optimizer = build_tabm_optimizer(
            model,
            pos_bias,
            cfg,
            use_torch_muon=True,
        )
        eff_steps = int(total_steps) if total_steps is not None else _estimate_total_steps(cfg, bundle["train_batches_fn"])
        scheduler = LRScheduler(cfg.optim, eff_steps)
    else:
        optimizer = None
        eff_steps = 0
        scheduler = None

    # Wrap behavioral router with regime-routed Procrustes O(d) alignment when configured.
    bb_kw_cfg = cfg.model.custom_backbone_kwargs or {}
    proc_q_path = str(bb_kw_cfg.get("procrustes_q_path", "")).strip()
    proc_allowed = bb_kw_cfg.get("procrustes_manifolds")
    if proc_q_path and bundle.get("beh_router") is not None and len(bundle["beh_router"]) > 0:
        wrapped_beh = ProcrustesBehRouter(bundle["beh_router"], proc_q_path, allowed_manifolds=proc_allowed)
        bundle["beh_router"] = wrapped_beh
        for tf_key in ("tr_transfer", "val_transfer"):
            tf = bundle.get(tf_key)
            if tf is not None and hasattr(tf, "beh_router"):
                tf.beh_router = wrapped_beh

    # Attach optional xp_imp_c50 causal exposure sidecar when HIV_POP_LIGHT is enabled.
    xp_store: Optional[XpImpC50Store] = None
    xp_imp_dir = _resolve_xp_imp_dir(cfg)
    if xp_imp_dir:
        need_splits = ("train", "val", "test") if (use_real_data or bool(cfg.eval.eval_test)) else ("train", "val")
        missing_xp = [sp for sp in need_splits if not (Path(xp_imp_dir) / f"xp_imp_c50_{sp}.npy").is_file()]
        if missing_xp and bool(bb_kw_cfg.get("xp_imp_auto_build", False)):
            tr_sp = bundle.get("tr_split")
            eff_cache = tr_sp.cache_dir if tr_sp is not None else cfg.paths.cache_dir
            eff_raw = tr_sp.raw_dir if tr_sp is not None else cfg.paths.raw_dir
            build_xp_imp_c50(xp_imp_dir, eff_cache, eff_raw, splits=need_splits)
            missing_xp = [sp for sp in need_splits if not (Path(xp_imp_dir) / f"xp_imp_c50_{sp}.npy").is_file()]
        if not missing_xp:
            xp_store = XpImpC50Store(xp_imp_dir)
            for tf_key, def_reg in (("tr_transfer", "train"), ("val_transfer", "G")):
                if bundle.get(tf_key) is not None:
                    bundle[tf_key] = wrap_transfer_with_xp_imp(
                        bundle[tf_key],
                        xp_store,
                        default_regime=def_reg,
                    )
        elif bool(bb_kw_cfg.get("require_xp_imp", False)):
            raise FileNotFoundError(
                f"require_xp_imp=True missing xp_imp_c50 files {missing_xp} under {xp_imp_dir}"
            )
    bundle["xp_store"] = xp_store

    # Bind live step tracking for opt-in cooldown-only R-Drop (`rdrop_cd_w > 0`).
    if loss_fn.rdrop_cd_w > 0.0:
        loss_fn.bind_rdrop_runtime(model, scheduler)

    bundle["model"] = model
    bundle["pos_bias"] = pos_bias
    bundle["loss_fn"] = loss_fn
    bundle["optimizer"] = optimizer
    bundle["scheduler"] = scheduler
    bundle["caus_stats"] = caus_stats
    bundle["caus_schema"] = caus_schema
    bundle["extra_dims"] = extra_dims
    bundle["total_steps"] = eff_steps
    return bundle


def load_tabm_checkpoint_strict(
    cfg: ExperimentConfig,
    ckpt_path: Union[str, Path],
    *,
    caus_stats: Optional[Any] = None,
    caus_schema: Optional[Mapping[str, Any]] = None,
    extra_dims: Optional[Mapping[str, int]] = None,
    device: str = "cpu",
    use_ema: bool = True,
) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """Load TabM model + PosBias strictly (`strict=True`) for strict-contract evaluation."""
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    model = build_tabm_model(
        cfg,
        caus_stats=caus_stats,
        caus_schema=caus_schema,
        extra_dims=extra_dims,
    ).to(device)
    d_tabm = int(getattr(model.backbone, "d_tabm", 512))
    pos_bias = build_pos_bias(cfg.pos_bias, h_dim=d_tabm).to(device)

    # SafeCheckpointer (callbacks.py:422-425) saves EMA eval weights under "model" and un-EMA under "raw".
    state_dict: Optional[Mapping[str, Any]] = None
    if use_ema:
        state_dict = ckpt.get("ema_state_dict") or ckpt.get("ema") or ckpt.get("model")
    else:
        state_dict = ckpt.get("raw") or ckpt.get("model_state_dict") or ckpt.get("model")
    if state_dict is None:
        raise ContractViolationError(f"Checkpoint {ckpt_path} missing model/ema state dict keys: {sorted(ckpt.keys())}")
    model.load_state_dict(state_dict, strict=True)

    pb_sd = ckpt.get("pos_bias_state_dict") or ckpt.get("pos_bias")
    if pb_sd is not None:
        pos_bias.load_state_dict(pb_sd, strict=True)

    model.eval()
    pos_bias.eval()
    return model, pos_bias


def _eval_ckpt_multi_regime(
    cfg: ExperimentConfig,
    ckpt_path: Union[str, Path],
    *,
    bundle: Mapping[str, Any],
    sub_dir: str,
    eval_regimes: Optional[Sequence[str]],
    allow_val_sym_leak: bool,
    zero_sym_blocks: bool,
    use_ema: bool = True,
) -> Dict[str, Any]:
    loaded_model, _ = load_tabm_checkpoint_strict(
        cfg,
        ckpt_path,
        caus_stats=bundle.get("caus_stats"),
        caus_schema=bundle.get("caus_schema"),
        extra_dims=bundle.get("extra_dims"),
        device=str(bundle["device"]),
        use_ema=use_ema,
    )
    # ALWAYS pass `model=loaded_model` explicitly; pass `regimes=eval_regimes`
    # (`None` -> auto-appends "test" when eval_test=True). ALWAYS leave `ctx=None` because
    # MultiRegimeEvaluator predicts full va_split (while `bundle["val_ctx"]` may be filtered by `user_fold`).
    pass_ctx = None
    eval_out_dir = Path(cfg.paths.out_dir) / cfg.tag / sub_dir
    bb_kw_cfg = cfg.model.custom_backbone_kwargs or {}
    proc_q_path = str(bb_kw_cfg.get("procrustes_q_path", "")).strip()
    proc_allowed = bb_kw_cfg.get("procrustes_manifolds")
    xp_imp_dir = _resolve_xp_imp_dir(cfg)
    if proc_q_path or xp_imp_dir:
        evaluator: MultiRegimeEvaluator = ProcrustesMultiRegimeEvaluator(
            cfg,
            model=loaded_model,
            out_dir=eval_out_dir,
            device=str(bundle["device"]),
            allow_val_sym_leak=bool(allow_val_sym_leak),
            zero_sym_blocks=bool(zero_sym_blocks),
            procrustes_q_path=proc_q_path,
            allowed_manifolds=proc_allowed,
            xp_imp_dir=xp_imp_dir,
        )
    else:
        evaluator = MultiRegimeEvaluator(
            cfg,
            model=loaded_model,
            out_dir=eval_out_dir,
            device=str(bundle["device"]),
            allow_val_sym_leak=bool(allow_val_sym_leak),
            zero_sym_blocks=bool(zero_sym_blocks),
        )
    return evaluator.evaluate(regimes=eval_regimes, ctx=pass_ctx, save_outputs=True)


_BUILD_MODEL_PATCH_LOCK = threading.RLock()


@contextlib.contextmanager
def patched_tabm_build_model() -> Iterator[None]:
    """Thread-safe context manager routing ``ranker_core.models.head.build_model`` to ``build_tabm_model``."""
    import ranker_core.models.head as head_mod

    with _BUILD_MODEL_PATCH_LOCK:
        orig_build = head_mod.build_model

        def _tabm_build_model(
            config: ExperimentConfig,
            caus_stats: Optional[Any] = None,
            caus_schema: Optional[Any] = None,
            extra_dims: Optional[Mapping[str, int]] = None,
        ) -> Any:
            if getattr(getattr(config, "model", None), "arch", "") == "tabm_plr":
                return build_tabm_model(
                    config,
                    caus_stats=caus_stats,
                    caus_schema=caus_schema,
                    extra_dims=extra_dims,
                )
            return orig_build(
                config,
                caus_stats=caus_stats,
                caus_schema=caus_schema,
                extra_dims=extra_dims,
            )

        head_mod.build_model = _tabm_build_model  # type: ignore[assignment]
        try:
            yield
        finally:
            head_mod.build_model = orig_build  # type: ignore[assignment]


def run_tabm_export_oof(
    cfg_or_path: Union[ExperimentConfig, str, Path],
    ckpt_path: Union[str, Path],
    out_path: Union[str, Path],
    *,
    oof_fold: str = "",
    stitch_with: Sequence[Union[str, Path]] = (),
    stitch_out: Union[str, Path] = "",
    override: Sequence[str] = (),
) -> Dict[str, Any]:
    """Export strictly user-fold-isolated train-split OOF predictions via read-only ``cmd_export_oof``.

    Patches ``ranker_core.models.head.build_model`` -> ``build_tabm_model`` (for ``TabMOutputHead`` +
    ``SyncedRankerModel``) and wraps ``MultiBehRouter`` via ``patched_multi_beh_router`` so
    ``ProcrustesBehRouter`` (`beh1`-only) aligns train fold lookups cleanly while enforcing
    ``train_eff_uids`` vs ``oof_eff_uids`` disjointness, ``ckpt_fold == train_fold``,
    ``config_hash`` parity, and optional lossless OOF fold stitching.
    """
    _enable_cuda_tf32()
    _ensure_builtin_registries()

    ov_list = [str(x) for x in (override or ()) if str(x).strip()]
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if str(stitch_out or "").strip():
        Path(stitch_out).parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tabm_oof_cfg_") as td:
        if isinstance(cfg_or_path, ExperimentConfig):
            eff_cfg = cfg_or_path
            if ov_list:
                patch = parse_overrides(ov_list)
                if patch:
                    eff_cfg = eff_cfg.with_overrides(patch)
            cfg_file = Path(td) / "tabm_oof_cfg.json"
            eff_cfg.to_json(cfg_file)
            cfg_path_s = str(cfg_file)
            cmd_ov: List[str] = []
        else:
            cfg_path_s = str(cfg_or_path)
            eff_cfg = _load_config(cfg_path_s, ov_list)
            cmd_ov = ov_list

        bb_kw = dict(eff_cfg.model.custom_backbone_kwargs or {})
        proc_q_path = str(bb_kw.get("procrustes_q_path", "")).strip()
        proc_allowed = bb_kw.get("procrustes_manifolds")
        xp_imp_dir = _resolve_xp_imp_dir(eff_cfg)
        xp_store = XpImpC50Store(xp_imp_dir) if xp_imp_dir else None
        oof_ns = argparse.Namespace(
            config=cfg_path_s,
            override=cmd_ov,
            ckpt=str(ckpt_path),
            oof_fold=str(oof_fold or "").strip(),
            out=str(out_p),
            stitch_with=[str(p) for p in (stitch_with or ()) if str(p).strip()],
            stitch_out=str(stitch_out or "").strip(),
        )
        try:
            with patched_tabm_build_model(), patched_multi_beh_router(
                proc_q_path, allowed_manifolds=proc_allowed
            ), patched_eval_batch_transfer_xp(xp_store):
                rc = int(cmd_export_oof(oof_ns))
        finally:
            if xp_store is not None:
                xp_store.close()
        if rc != 0:
            raise RuntimeError(f"cmd_export_oof exited with non-zero code {rc}")

    sidecar_path = out_p.with_suffix(".meta.json")
    result: Dict[str, Any] = {}
    if sidecar_path.is_file():
        with open(sidecar_path, "r", encoding="utf-8") as fp:
            result = json.load(fp)
    result.setdefault("out_path", str(out_p))
    result["meta_path"] = str(sidecar_path)
    if str(stitch_out or "").strip():
        result["stitch_out"] = str(stitch_out)
    result["rc"] = 0
    return result


def run_tabm_eval(
    cfg: ExperimentConfig,
    ckpt_path: Union[str, Path],
    *,
    use_real_data: bool = True,
    eval_regimes: Optional[Sequence[str]] = None,
    allow_val_sym_leak: bool = False,
    zero_sym_blocks: bool = True,
    use_ema: bool = True,
    sub_dir: str = "eval",
) -> Dict[str, Any]:
    """Standalone strict-reload MultiRegimeEvaluator runner for an existing TabM checkpoint."""
    bundle = build_tabm_runtime_bundle(cfg, use_real_data=use_real_data, need_optimizer=False)
    try:
        return _eval_ckpt_multi_regime(
            cfg,
            ckpt_path,
            bundle=bundle,
            sub_dir=sub_dir,
            eval_regimes=eval_regimes,
            allow_val_sym_leak=allow_val_sym_leak,
            zero_sym_blocks=zero_sym_blocks,
            use_ema=use_ema,
        )
    finally:
        for k_store in ("tr_ds", "va_ds", "beh_router", "xp_store", "tr_split", "va_split", "te_split"):
            obj = bundle.get(k_store)
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        for st in bundle.get("extra_stores") or ():
            if hasattr(st, "close"):
                try:
                    st.close()
                except Exception:
                    pass


def run_tabm_preflight(
    cfg: ExperimentConfig,
    *,
    use_real_data: bool = True,
    check_hardware: bool = False,
    max_feeds_cap: int = 16,
    fit_quantiles_if_missing: bool = False,
    quantile_max_feeds: int = 100_000,
) -> Dict[str, Any]:
    """Run ranker_core G1-G5 preflight checks on a TabM-PLR config and runtime bundle."""
    eff_cfg = cfg
    bb_kw = dict(eff_cfg.model.custom_backbone_kwargs or {})
    q_path = str(bb_kw.get("quantiles_path", "")).strip()
    if use_real_data:
        if fit_quantiles_if_missing and q_path and not Path(q_path).is_file():
            fit_plr_quantiles(
                eff_cfg,
                q_path,
                max_feeds=int(quantile_max_feeds),
                n_bins=int(bb_kw.get("n_bins", 24)),
                seed=int(eff_cfg.train.seed),
                use_real_data=(eff_cfg.data.feed_set != "synthetic"),
                device="cpu",
            )
    else:
        # Pure synthetic smoke preflight (e.g. checking a cloud config locally without /workspace files):
        # relax missing cloud-only sidecar paths and fall back to CPU when CUDA is unavailable.
        patch: Dict[str, Any] = {"data.feed_set": "synthetic", "data.feeds_all": False}
        bb_changed = False
        if q_path and not Path(q_path).is_file():
            bb_kw["quantiles_path"] = ""
            bb_kw["require_quantiles"] = False
            bb_changed = True
        proc_q = str(bb_kw.get("procrustes_q_path", "")).strip()
        if proc_q and not Path(proc_q).is_file():
            bb_kw["procrustes_q_path"] = ""
            bb_kw["use_procrustes_coords"] = False
            bb_changed = True
        if bb_changed:
            patch["model.custom_backbone_kwargs"] = bb_kw
        if eff_cfg.beh_manifolds:
            # ranker_core's synthetic workspace writes a single 64d beh dir; align manifold dims in smoke mode only.
            patch["beh_manifolds"] = [
                {
                    **bm.__dict__,
                    "dim": 64,
                    "use_fast_lut": False,
                    "allow_slow_lut": True,
                }
                for bm in eff_cfg.beh_manifolds
            ]
        if (not torch.cuda.is_available()) and str(eff_cfg.train.device).startswith("cuda"):
            patch["train.device"] = "cpu"
        if patch:
            eff_cfg = eff_cfg.with_overrides(patch)

    bundle = build_tabm_runtime_bundle(
        eff_cfg,
        use_real_data=use_real_data,
        max_feeds_cap=max_feeds_cap,
        need_optimizer=False,
    )
    try:
        sample_raw = next(iter(bundle["train_batches_fn"](0)))
        sample_batch = bundle["tr_transfer"](sample_raw)
        is_real_disk = bool(use_real_data and eff_cfg.data.feed_set != "synthetic")
        report = run_preflight(
            eff_cfg,
            model=bundle["model"],
            sample_batch=sample_batch,
            causal_store=bundle.get("causal_store"),
            beh_router=bundle.get("beh_router"),
            extra_stores=bundle.get("extra_stores") or (),
            run_model_invariants=True,
            check_hardware=bool(check_hardware),
            pos_bias=bundle["pos_bias"],
            check_preal_root=is_real_disk,
            check_train_rf=is_real_disk,
            raise_on_fail=False,
        )
        return report.to_dict()
    finally:
        for k_store in ("tr_ds", "va_ds", "beh_router", "xp_store", "tr_split", "va_split", "te_split"):
            obj = bundle.get(k_store)
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        for st in bundle.get("extra_stores") or ():
            if hasattr(st, "close"):
                try:
                    st.close()
                except Exception:
                    pass


def run_tabm_experiment(
    cfg: ExperimentConfig,
    *,
    use_real_data: bool = True,
    max_feeds_cap: Optional[int] = None,
    chunk_k: Optional[int] = None,
    alpha_mc: Optional[float] = None,
    mc_bce_w: Optional[float] = None,
    fit_quantiles_if_missing: bool = False,
    quantile_max_feeds: int = 100_000,
    eval_regimes: Optional[Sequence[str]] = None,
    allow_val_sym_leak: bool = False,
    zero_sym_blocks: bool = True,
    skip_preflight: bool = False,
    log_ledger: bool = True,
) -> Dict[str, Any]:
    """Train, optionally fit train-only quantiles, and run strict MultiRegimeEvaluator."""
    q_path = str((cfg.model.custom_backbone_kwargs or {}).get("quantiles_path", "")).strip()
    if fit_quantiles_if_missing and q_path and not Path(q_path).is_file():
        fit_plr_quantiles(
            cfg,
            q_path,
            max_feeds=int(quantile_max_feeds),
            n_bins=int((cfg.model.custom_backbone_kwargs or {}).get("n_bins", 24)),
            seed=int(cfg.train.seed),
            use_real_data=use_real_data,
            device="cpu",
        )

    bundle = build_tabm_runtime_bundle(
        cfg,
        use_real_data=use_real_data,
        max_feeds_cap=max_feeds_cap,
        chunk_k=chunk_k,
        alpha_mc=alpha_mc,
        mc_bce_w=mc_bce_w,
    )

    trainer = Trainer(
        cfg,
        bundle["model"],
        pos_bias=bundle["pos_bias"],
        optimizer=bundle["optimizer"],
        scheduler=bundle["scheduler"],
        loss_fn=bundle["loss_fn"],
        causal_store=bundle.get("causal_store"),
        beh_router=bundle.get("beh_router"),
        extra_stores=bundle.get("extra_stores") or (),
        caus_schema=bundle.get("caus_schema"),
        skip_preflight=bool(skip_preflight),
        device=str(bundle["device"]),
    )

    sample_raw = next(iter(bundle["train_batches_fn"](0)))
    sample_batch = bundle["tr_transfer"](sample_raw)

    # Check step-0 grad diagnostics cleanly before fit loop.
    bundle["model"].train()
    bundle["optimizer"].zero_grad(set_to_none=True)
    step0_out = bundle["model"](sample_batch)
    step0_loss = bundle["loss_fn"](step0_out, sample_batch, pos_bias=bundle["pos_bias"], is_train=True)
    step0_loss.total.backward()
    step0_diag = tabm_grad_diagnostics(
        bundle["model"],
        bundle["pos_bias"],
        member_scores=step0_out.member_scores,
        cm=sample_batch["cm"],
    )
    bundle["optimizer"].zero_grad(set_to_none=True)

    try:
        n_train_feeds = int(bundle["tr_split"].M.shape[0])
        emb_rows = int(bundle["tr_split"].emb().shape[0])
        try:
            n_batches_ep0 = max(1, len(bundle["train_batches_fn"](0)))
        except TypeError:
            n_batches_ep0 = max(1, sum(1 for _ in bundle["train_batches_fn"](0)))
        b_ref = float(n_train_feeds) / float(n_batches_ep0)

        train_batches_fn, tr_transfer, val_transfer, pf_active = wrap_train_loop_async_prefetch(
            bundle["train_batches_fn"],
            bundle["tr_transfer"],
            bundle["val_transfer"],
            prefetch_size=1,
        )
        if pf_active:
            print(
                "[tabm_async_prefetch] ACTIVE "
                "(1-batch-ahead pure-CPU BatchTransfer prefetch; W4_ASYNC_PREFETCH=0 to disable)",
                flush=True,
            )
        else:
            pf_reason = explain_async_prefetch_bypass(bundle["tr_transfer"])
            print(f"[tabm_async_prefetch] BYPASSED (reason={pf_reason})", flush=True)

        fit_summary = trainer.fit(
            train_batches_fn,
            val_batches_fn=bundle["val_batches_fn"],
            val_ctx=bundle["val_ctx"],
            transfer_fn=tr_transfer,
            val_transfer_fn=val_transfer,
            sample_batch=sample_batch,
            total_steps=bundle["total_steps"],
            n_train_feeds=n_train_feeds,
            emb_rows=emb_rows,
            b_ref=b_ref,
            log_ledger=bool(log_ledger),
        )

        ckpt_best = fit_summary.get("best_ckpt") or fit_summary.get("best_ckpt_path")
        ckpt_last = fit_summary.get("last_ckpt") or fit_summary.get("last_ckpt_path")

        # Evaluate val regimes on both best and last, then run `"test"` ONLY on the winning ckpt.
        auto_append_test = (eval_regimes is None) and bool(cfg.eval.eval_test)
        val_only_regs = (
            tuple(r for r in (cfg.eval.regimes or ("G", "PrealOLD", "P")) if r != "test")
            if eval_regimes is None
            else tuple(r for r in eval_regimes if r != "test")
        )
        run_test_explicit = (eval_regimes is not None) and ("test" in eval_regimes)

        eval_best: Dict[str, Any] = {}
        eval_last: Dict[str, Any] = {}
        if ckpt_best and Path(ckpt_best).is_file() and val_only_regs:
            eval_best = _eval_ckpt_multi_regime(
                cfg,
                ckpt_best,
                bundle=bundle,
                sub_dir="eval_best",
                eval_regimes=val_only_regs,
                allow_val_sym_leak=allow_val_sym_leak,
                zero_sym_blocks=zero_sym_blocks,
                use_ema=True,
            )
        if ckpt_last and Path(ckpt_last).is_file() and str(ckpt_last) != str(ckpt_best) and val_only_regs:
            eval_last = _eval_ckpt_multi_regime(
                cfg,
                ckpt_last,
                bundle=bundle,
                sub_dir="eval_last",
                eval_regimes=val_only_regs,
                allow_val_sym_leak=allow_val_sym_leak,
                zero_sym_blocks=zero_sym_blocks,
                use_ema=True,
            )
        elif eval_best:
            eval_last = dict(eval_best)

        def _val_g_score(ev: Mapping[str, Any]) -> float:
            return float(ev.get("G", {}).get("metrics", {}).get("ndcg_pess", float("-inf")))

        if eval_best and (not eval_last or _val_g_score(eval_best) >= _val_g_score(eval_last)):
            primary_eval, win_ckpt, win_sub = eval_best, ckpt_best, "eval_best"
        elif eval_last:
            primary_eval, win_ckpt, win_sub = eval_last, ckpt_last, "eval_last"
        else:
            primary_eval, win_ckpt, win_sub = {}, ckpt_best or ckpt_last, "eval_best"

        if (auto_append_test or run_test_explicit) and win_ckpt and Path(win_ckpt).is_file():
            test_only = _eval_ckpt_multi_regime(
                cfg,
                win_ckpt,
                bundle=bundle,
                sub_dir=f"{win_sub}_test",
                eval_regimes=("test",),
                allow_val_sym_leak=allow_val_sym_leak,
                zero_sym_blocks=zero_sym_blocks,
                use_ema=True,
            )
            if "test" in test_only:
                primary_eval["test"] = test_only["test"]

        eval_results: Dict[str, Any] = dict(primary_eval)
        if eval_best:
            eval_results["eval_best"] = eval_best
        if eval_last:
            eval_results["eval_last"] = eval_last

        return {
            "config_hash": cfg.config_hash(),
            "step0_diag": step0_diag,
            "fit_summary": fit_summary,
            "eval_results": eval_results,
        }
    finally:
        for k_store in ("tr_ds", "va_ds", "beh_router", "xp_store", "tr_split", "va_split", "te_split"):
            obj = bundle.get(k_store)
            if obj is not None and hasattr(obj, "close"):
                try:
                    obj.close()
                except Exception:
                    pass
        for st in bundle.get("extra_stores") or ():
            if hasattr(st, "close"):
                try:
                    st.close()
                except Exception:
                    pass


def _parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Moonshot #2: TabM-PLR ranker trainer & evaluator")
    ap.add_argument("--config", required=True, help="Path to base or TabM ExperimentConfig JSON")
    ap.add_argument(
        "--mode",
        default="train",
        choices=("train", "eval", "preflight", "fit_quantiles", "export-oof", "export_oof"),
    )
    ap.add_argument("--ckpt", default="", help="Checkpoint path for --mode eval / export-oof")
    ap.add_argument("--override", action="append", default=[], help="Dot-notation KEY=VAL config override")
    ap.add_argument("--eval-regimes", default=None, help="Optional comma-separated regime list (default None keeps eval_test auto-append)")
    ap.add_argument("--allow-val-sym-leak", action="store_true", default=False)
    ap.add_argument("--zero-sym-blocks", action="store_true", default=True)
    ap.add_argument("--no-zero-sym-blocks", action="store_false", dest="zero_sym_blocks")
    ap.add_argument("--no-ema", action="store_false", dest="use_ema", default=True)
    ap.add_argument("--oof-fold", default="", help="For --mode export-oof: held-out train user fold (e.g. '1/2')")
    ap.add_argument("--out", default="", help="For --mode export-oof: output .npy path")
    ap.add_argument("--stitch-with", action="append", default=[], help="For --mode export-oof: sibling fold .npy path(s)")
    ap.add_argument("--stitch-out", default="", help="For --mode export-oof: stitched full OOF .npy output path")
    ap.add_argument("--tag", default=None, help="Experiment tag override")
    ap.add_argument("--preset", default=None, choices=TABM_PRESETS, help="Optional preset; defaults to preserving --config JSON verbatim")
    ap.add_argument("--quantiles-path", default="", help="Train-only PLR quantiles .npz path")
    ap.add_argument("--fit-quantiles", action="store_true", help="Fit PLR quantiles on train split only")
    ap.add_argument("--quantile-max-feeds", type=int, default=100_000)
    ap.add_argument("--teacher-path", default="", help="Teacher logits / OOF P06-CLEAN v3 path")
    ap.add_argument("--user-fold", default=None)
    ap.add_argument("--alpha-mc", type=float, default=None)
    ap.add_argument("--mc-bce-w", type=float, default=None)
    ap.add_argument("--chunk-k", type=int, default=None)
    ap.add_argument("--use-real-data", action="store_true", default=True)
    ap.add_argument("--no-real-data", action="store_false", dest="use_real_data")
    ap.add_argument("--skip-preflight", action="store_true")
    ap.add_argument("--check-hardware", action="store_true", help="For --mode preflight: check hardware guards")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
        force=True,
    )
    args = _parse_args(argv)
    if args.mode in ("export-oof", "export_oof"):
        if not args.ckpt.strip():
            raise ContractViolationError("--mode export-oof requires --ckpt")
        if not args.out.strip():
            raise ContractViolationError("--mode export-oof requires --out")
        run_tabm_export_oof(
            args.config,
            args.ckpt.strip(),
            args.out.strip(),
            oof_fold=args.oof_fold.strip(),
            stitch_with=args.stitch_with,
            stitch_out=args.stitch_out.strip(),
            override=args.override,
        )
        return 0

    raw_cfg = _load_config(args.config, args.override)
    bb_kw = dict(raw_cfg.model.custom_backbone_kwargs or {})
    if args.preset is None and raw_cfg.model.arch == "tabm_plr" and not (
        args.tag or args.quantiles_path or args.teacher_path or args.user_fold is not None
        or args.alpha_mc is not None or args.mc_bce_w is not None
    ):
        cfg = raw_cfg
    else:
        cfg = create_tabm_experiment_config(
            raw_cfg,
            tag=args.tag,
            preset=args.preset,
            quantiles_path=args.quantiles_path,
            teacher_path=args.teacher_path,
            user_fold=args.user_fold,
            d_enc=int(raw_cfg.model.d),
            d_tabm=int(bb_kw.get("d_tabm", 512)),
            k_ensembles=int(bb_kw.get("k", 32)),
            n_blocks=int(bb_kw.get("n_blocks", 4)),
            n_bins=int(bb_kw.get("n_bins", 24)),
            d_e=int(bb_kw.get("d_e", 16)),
            d_ctx=int(bb_kw.get("d_ctx", 64)),
            alpha_mc=args.alpha_mc,
            mc_bce_w=args.mc_bce_w,
            use_beh_history=bool(bb_kw.get("use_beh_history", True)),
            require_quantiles=bool(bb_kw.get("require_quantiles", False)),
        )

    eval_regimes = (
        tuple(r.strip() for r in str(args.eval_regimes).split(",") if r.strip())
        if args.eval_regimes
        else None
    )
    if args.mode == "fit_quantiles":
        q_dst = args.quantiles_path.strip() or str((cfg.model.custom_backbone_kwargs or {}).get("quantiles_path", "")).strip()
        if not q_dst:
            raise ContractViolationError("--mode fit_quantiles requires --quantiles-path or custom_backbone_kwargs['quantiles_path']")
        saved_q = fit_plr_quantiles(
            cfg,
            q_dst,
            max_feeds=int(args.quantile_max_feeds),
            n_bins=int((cfg.model.custom_backbone_kwargs or {}).get("n_bins", 24)),
            seed=int(cfg.train.seed),
            use_real_data=bool(args.use_real_data),
            device="cpu",
        )
        print(json.dumps({"mode": "fit_quantiles", "quantiles_path": str(saved_q)}, indent=2), flush=True)
        return 0

    if args.mode == "preflight":
        rep = run_tabm_preflight(
            cfg,
            use_real_data=bool(args.use_real_data),
            check_hardware=bool(args.check_hardware),
            fit_quantiles_if_missing=bool(args.fit_quantiles),
            quantile_max_feeds=int(args.quantile_max_feeds),
        )
        print(json.dumps(rep, indent=2, default=str), flush=True)
        return 0 if bool(rep.get("passed", False)) else 1

    if args.mode == "eval":
        if not args.ckpt.strip():
            raise ContractViolationError("--mode eval requires --ckpt")
        res = run_tabm_eval(
            cfg,
            args.ckpt.strip(),
            use_real_data=bool(args.use_real_data),
            eval_regimes=eval_regimes,
            allow_val_sym_leak=bool(args.allow_val_sym_leak),
            zero_sym_blocks=bool(args.zero_sym_blocks),
            use_ema=bool(args.use_ema),
        )
        print(json.dumps(res, indent=2, default=str), flush=True)
        return 0

    eff_chunk_k = args.chunk_k if args.chunk_k is not None else int(bb_kw.get("chunk_k", 8))
    res = run_tabm_experiment(
        cfg,
        use_real_data=bool(args.use_real_data),
        chunk_k=eff_chunk_k,
        alpha_mc=args.alpha_mc,
        mc_bce_w=args.mc_bce_w,
        fit_quantiles_if_missing=bool(args.fit_quantiles),
        quantile_max_feeds=int(args.quantile_max_feeds),
        eval_regimes=eval_regimes,
        allow_val_sym_leak=bool(args.allow_val_sym_leak),
        zero_sym_blocks=bool(args.zero_sym_blocks),
        skip_preflight=bool(args.skip_preflight),
    )
    print(json.dumps(res, indent=2, default=str), flush=True)
    return 0


__all__ = [
    "TABM_PRESETS",
    "build_tabm_runtime_bundle",
    "create_tabm_experiment_config",
    "load_tabm_checkpoint_strict",
    "main",
    "patched_tabm_build_model",
    "run_tabm_eval",
    "run_tabm_experiment",
    "run_tabm_export_oof",
    "run_tabm_preflight",
]

if __name__ == "__main__":
    raise SystemExit(main())
