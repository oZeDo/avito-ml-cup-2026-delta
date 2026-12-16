#!/usr/bin/env python3
"""Stage-2 HSTU-Joint Ranker Runner (`train`, `eval`, `preflight`) — ZERO edits to ``ranker_core``.

Dynamically registers ``HSTUJointBackbone`` as ``"hstu_joint"`` in
``ranker_core.core.registry.ARCHITECTURES`` at runtime, loads Stage-1 weights 1-to-1
via ``load_stage1_into_ranker`` (zeroing ``encoder.hpos_emb`` and asserting
``encoder.h_norm_proj is None``), builds ``build_hstu_optimizer`` (routing ``xb_*``
and ``log_scale`` strictly to AdamW with ``wd=0.0`` while preserving differential
trunk/fresh LR scaling), verifies ``PosBias`` ``h_dim == config.model.d``, and
delegates training/evaluation cleanly to read-only ``ranker_core`` ``Trainer`` and
``MultiRegimeEvaluator``.

Usage:
  # Preflight check on synthetic data:
  python seq_tab_models/hstu/train_hstu_ranker.py --mode preflight --config <cfg.json>

  # Stage-2 training from Stage-1 foundation checkpoint:
  python seq_tab_models/hstu/train_hstu_ranker.py --mode train \\
      --config seq_tab_models/configs/hstu/ms1_hstu512_l8_p06kd_s6001.json \\
      --stage1-ckpt /workspace/seq_tab_models/runs/stage1_hstu512_l8/stage1_hstu512_l8.pt

  # Multi-regime evaluation (L, G, P, PrealOLD, PrealGAP + test):
  python seq_tab_models/hstu/train_hstu_ranker.py --mode eval \\
      --config seq_tab_models/configs/hstu/ms1_hstu512_l8_p06kd_s6001.json \\
      --ckpt /workspace/seq_tab_models/runs/hstu/ms1_hstu512_l8_p06kd_s6001/ms1_hstu512_l8_p06kd_s6001_last.pt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Union

for _thr_var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "4")

import torch

try:
    from .async_prefetch_hstu import (
        enable_fast_cuda_math,
        explain_async_prefetch_bypass,
        wrap_train_loop_async_prefetch,
    )
    from .joint_bf16 import (
        build_hstu_optimizer,
        ensure_ranker_core_on_path,
        load_stage1_into_ranker,
        register_hstu_joint,
    )
except ImportError:
    _hstu_dir = Path(__file__).resolve().parent
    _mroot = _hstu_dir.parent
    for _p in (str(_mroot.parent), str(_mroot)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from seq_tab_models.hstu.async_prefetch_hstu import (
        enable_fast_cuda_math,
        explain_async_prefetch_bypass,
        wrap_train_loop_async_prefetch,
    )
    from seq_tab_models.hstu.joint_bf16 import (
        build_hstu_optimizer,
        ensure_ranker_core_on_path,
        load_stage1_into_ranker,
        register_hstu_joint,
    )

ensure_ranker_core_on_path()
register_hstu_joint()

from ranker_core.cli import (
    _build_runtime_components,
    _close_runtime,
    _ensure_builtin_registries,
    _load_config,
    _make_val_ctx,
    cmd_export_oof,
)
from ranker_core.core.types import ContractViolationError
from ranker_core.data.batcher import LengthBucketBatcher
from ranker_core.data.feature_store import ExtraFeatureStore
from ranker_core.data.split import SplitStore
from ranker_core.evaluation.multi_regime import MultiRegimeEvaluator
from ranker_core.guards.preflight import run_preflight
from ranker_core.models.head import build_model
from ranker_core.training.losses import CompositeLoss, LossOutput
from ranker_core.training.optim import LRScheduler
from ranker_core.training.trainer import Trainer

from seq_tab_models.tabm.procrustes_beh import (
    ProcrustesBehRouter,
    ProcrustesMultiRegimeEvaluator,
    patched_multi_beh_router,
)


def _enable_tf32() -> None:
    enable_fast_cuda_math()


def _load_raw_non_ema_model(cfg: Any, ckpt_path: str) -> torch.nn.Module:
    """Load non-EMA ``raw`` weights strictly from checkpoint for ``--no-ema`` evaluation."""
    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt_obj, dict) or ckpt_obj.get("raw") is None:
        raise ContractViolationError(
            f"--no-ema requested, but checkpoint {ckpt_path!r} does not contain a 'raw' state_dict!"
        )
    extra_stores = tuple(ExtraFeatureStore(ef) for ef in cfg.extra_features) if cfg.extra_features else ()
    try:
        extra_dims = {es.cfg.name: es.dim for es in extra_stores} if extra_stores else None
        model = build_model(cfg, caus_schema=ckpt_obj.get("caus_schema"), extra_dims=extra_dims)
        model.load_state_dict(ckpt_obj["raw"], strict=True)
    finally:
        for es in extra_stores:
            try:
                es.close()
            except Exception:
                pass
    dev = cfg.train.device if (str(cfg.train.device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
    return model.to(dev).eval()


def _extract_eval_g_ndcg(eval_res: Mapping[str, Any], *, require_g: bool = True) -> float:
    """Extract clean G-regime pessimistic NDCG from ``MultiRegimeEvaluator.evaluate()`` output."""
    g_rec = eval_res.get("G")
    if not isinstance(g_rec, Mapping):
        if require_g:
            raise ContractViolationError(
                f"auto_eval expected 'G' regime record in evaluate() result, got keys={sorted(eval_res.keys())}"
            )
        return -1.0
    metrics = g_rec.get("metrics")
    if not isinstance(metrics, Mapping) or "ndcg_pess" not in metrics:
        raise ContractViolationError(
            f"auto_eval 'G' record missing metrics['ndcg_pess'], got {sorted(metrics.keys()) if isinstance(metrics, Mapping) else type(metrics).__name__}"
        )
    val = float(metrics["ndcg_pess"])
    if val < 0.0 or val != val:
        raise ContractViolationError(f"auto_eval invalid G ndcg_pess={val}")
    return val


def _select_winner_checkpoint(
    eval_by_label: Mapping[str, Mapping[str, Any]],
    *,
    require_g: bool = True,
) -> tuple[str, float]:
    """Select the checkpoint label with strictly highest G-regime ``ndcg_pess`` (ties keep first, i.e. 'best')."""
    best_label = ""
    best_g = -1.0
    for lbl, res in eval_by_label.items():
        g_val = _extract_eval_g_ndcg(res, require_g=require_g)
        if not best_label or g_val > best_g:
            best_g = g_val
            best_label = lbl
    return best_label, best_g


def _build_evaluator(
    cfg: Any,
    *,
    ckpt_path: str,
    out_dir: str,
    allow_val_sym_leak: bool,
    zero_sym_blocks: bool,
    no_ema: bool = False,
) -> MultiRegimeEvaluator:
    proc_q_path = str((cfg.model.custom_backbone_kwargs or {}).get("procrustes_q_path", "")).strip()
    loaded_model = _load_raw_non_ema_model(cfg, ckpt_path) if no_ema else None
    if proc_q_path:
        return ProcrustesMultiRegimeEvaluator(
            cfg,
            ckpt_path=ckpt_path,
            model=loaded_model,
            out_dir=out_dir,
            allow_val_sym_leak=allow_val_sym_leak,
            zero_sym_blocks=zero_sym_blocks,
            procrustes_q_path=proc_q_path,
        )
    return MultiRegimeEvaluator(
        cfg,
        ckpt_path=ckpt_path,
        model=loaded_model,
        out_dir=out_dir,
        allow_val_sym_leak=allow_val_sym_leak,
        zero_sym_blocks=zero_sym_blocks,
    )


def _maybe_wrap_procrustes_runtime(cfg: Any, rt: Dict[str, Any]) -> None:
    """Wrap ``rt['beh_router']`` and transfer hooks with Procrustes O(d) alignment when configured."""
    proc_q_path = str((cfg.model.custom_backbone_kwargs or {}).get("procrustes_q_path", "")).strip()
    if not proc_q_path:
        return
    base_router = rt.get("beh_router")
    if base_router is None or len(base_router) == 0:
        return
    wrapped = ProcrustesBehRouter(base_router, proc_q_path)
    rt["beh_router"] = wrapped
    for tf_key in ("tr_transfer", "val_transfer"):
        tf = rt.get(tf_key)
        if tf is not None and hasattr(tf, "beh_router"):
            tf.beh_router = wrapped


class HSTUScaledCompositeLoss(CompositeLoss):
    """CompositeLoss applying equal-feed ``B / b_ref`` uniformly to ALL training terms.

    Unpatched ``ranker_core.training.losses.CompositeLoss`` scales only ``rank_total`` by
    ``B / b_ref`` and leaves ``eff_aux_w*l_aux + l_extra + l_pb_reg + l_z`` unscaled
    (creating a ~3.5x aux/z_loss skew on long feeds ``M >= 150``). Passing ``b_ref=None``
    to ``super().forward`` and scaling ``out.total`` once avoids double-scaling with
    zero edits to ``ranker_core``.
    """

    def forward(
        self,
        model_out: Any,
        batch: Mapping[str, torch.Tensor],
        *,
        pos_bias: Optional[torch.nn.Module] = None,
        is_train: bool = True,
        aux_weight: Optional[float] = None,
        b_ref: Optional[float] = None,
        day_max: Optional[float] = None,
        compute_metrics: bool = True,
    ) -> LossOutput:
        out = super().forward(
            model_out,
            batch,
            pos_bias=pos_bias,
            is_train=is_train,
            aux_weight=aux_weight,
            b_ref=None,
            day_max=day_max,
            compute_metrics=compute_metrics,
        )
        if is_train and self.cfg.feedw and b_ref is not None and b_ref > 0.0:
            bsz = int(batch["cm"].shape[0])
            scale = float(bsz) / float(b_ref)
            scaled_total = out.total * scale
            if compute_metrics:
                metrics = dict(out.metrics)
                metrics["loss"] = float(scaled_total.detach().item())
                metrics["batch_scale"] = scale
            else:
                metrics = {}
            kw: Dict[str, Any] = {
                "total": scaled_total,
                "primary": out.primary,
                "ndcg": out.ndcg,
                "distill": out.distill,
                "aux": out.aux,
                "extra": out.extra,
                "pos_bias_reg": out.pos_bias_reg,
                "metrics": metrics,
            }
            if hasattr(out, "z_loss"):
                kw["z_loss"] = out.z_loss
            return LossOutput(**kw)
        return out


def _verify_differential_lr_partition(
    model: torch.nn.Module,
    optimizer: Any,
    loaded_keys: Sequence[str],
    expected_trunk_scale: float,
) -> Dict[str, int]:
    """Assert that every Stage-1 loaded param — and ONLY those params — received ``trunk_scale``."""
    name_by_id = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    loaded_set = set(loaded_keys)
    expected_trunk_ids = {
        id(p) for n, p in model.named_parameters() if p.requires_grad and n in loaded_set
    }

    actual_trunk_ids: set[int] = set()
    for pg in optimizer.param_groups:
        sc = float(pg.get("scale", 1.0))
        if abs(sc - expected_trunk_scale) < 1e-9:
            for p in pg["params"]:
                if id(p) in name_by_id:
                    actual_trunk_ids.add(id(p))

    missed = sorted(name_by_id[i] for i in (expected_trunk_ids - actual_trunk_ids))
    leaked = sorted(name_by_id[i] for i in (actual_trunk_ids - expected_trunk_ids))
    if missed or leaked:
        raise ContractViolationError(
            f"[HSTU-JOINT DIFF-LR PARTITION MISMATCH] missed_trunk={missed[:10]} (n={len(missed)}), "
            f"leaked_fresh={leaked[:10]} (n={len(leaked)})"
        )
    return {
        "n_trunk_params": len(actual_trunk_ids),
        "n_fresh_model_params": len(name_by_id) - len(actual_trunk_ids),
    }


def _verify_pos_bias_h_dim(pos_bias: Any, expected_d: int) -> None:
    """Guardrail  / : verify HybridV15PosBias h_dim matches model.d (512)."""
    pb_hdim = getattr(pos_bias, "h_dim", None)
    if pb_hdim is not None and int(pb_hdim) != int(expected_d):
        raise ContractViolationError(
            f"[HSTU-JOINT GUARD ] PosBias h_dim={pb_hdim} != config.model.d={expected_d} "
            "(would silently zero HybridV15PosBias.h_proj gradients!)."
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp.json"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
            json.dump(payload, fp, indent=2, sort_keys=True, default=str)
            fp.write("\n")
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return path


def _peek_cooldown_checkpoint(ckpt_path: Union[str, Path]) -> Dict[str, Any]:
    """Validate and inspect a source checkpoint for exact optimizer+EMA+raw WSD cooldown."""
    src = Path(ckpt_path)
    if not src.is_file():
        raise FileNotFoundError(f"[COOLDOWN] Source checkpoint not found: {src}")
    obj = torch.load(str(src), map_location="cpu", weights_only=False)
    if not isinstance(obj, Mapping):
        raise ContractViolationError(
            f"[COOLDOWN] Invalid checkpoint payload type={type(obj).__name__} in {src}"
        )
    missing_keys = [k for k in ("model", "raw", "opt") if not isinstance(obj.get(k), Mapping)]
    if missing_keys:
        raise ContractViolationError(
            f"[COOLDOWN] Source checkpoint {src} missing required state dict(s) {missing_keys} "
            "(pass *_last.pt or *_resume.pt with full optimizer state, NOT *_best.pt!)"
        )
    step = int(obj.get("step", 0))
    if step < 1:
        raise ContractViolationError(
            f"[COOLDOWN] Source checkpoint {src} has invalid step={step} (must be >= 1)"
        )
    best_raw = obj.get("best", None)
    best_val = float(best_raw) if (best_raw is not None and math.isfinite(float(best_raw))) else None
    return {
        "path": str(src.resolve()),
        "step": step,
        "best": best_val,
        "has_pos_bias": isinstance(obj.get("pos_bias"), Mapping),
        "config_hash": obj.get("config_hash"),
        "sha256": _sha256_file(src),
    }


def _explicit_override_keys(raw_overrides: Sequence[str]) -> set[str]:
    keys: set[str] = set()
    for item in raw_overrides or ():
        if "=" in str(item):
            keys.add(str(item).split("=", 1)[0].strip())
    return keys


def _build_cooldown_config_overrides(
    cfg: Any,
    *,
    start_step: int,
    cooldown_steps: int,
    raw_overrides: Sequence[str] = (),
    eval_every_override: int = 0,
) -> Dict[str, Any]:
    """Compute exact WSD cooldown overrides preserving 0.0 LR discontinuity at ``start_step``."""
    if int(start_step) < 1:
        raise ValueError(f"start_step must be >= 1, got {start_step}")
    if int(cooldown_steps) < 1:
        raise ValueError(f"cooldown_steps must be >= 1, got {cooldown_steps}")
    cd_steps = int(cooldown_steps)
    target_stop = int(start_step) + cd_steps
    explicit = _explicit_override_keys(raw_overrides)

    overrides: Dict[str, Any] = {
        "train.stop_step": target_stop,
        "optim.sched": "wsd",
        "optim.warm": min(int(cfg.optim.warm), int(start_step)),
        "optim.wsd_cd_frac": float(cd_steps) / float(target_stop),
    }
    if "tag" not in explicit:
        overrides["tag"] = f"{cfg.tag}_cd{cd_steps}"
    if "train.seed" not in explicit:
        overrides["train.seed"] = int(cfg.train.seed) + 1
    default_ev = int(eval_every_override) if int(eval_every_override) > 0 else max(1, cd_steps // 2)
    if "train.eval_every" not in explicit:
        overrides["train.eval_every"] = default_ev
    if "train.ckpt_every" not in explicit:
        overrides["train.ckpt_every"] = default_ev
    return overrides


def _count_optimizer_state_tensors(optimizer: Any) -> int:
    """Count non-empty tensor buffers stored inside optimizer state_dict (Muon+AdamW or AdamW)."""
    sd = optimizer.state_dict()
    total = 0

    def _count_state_map(state_map: Any) -> int:
        cnt = 0
        if not isinstance(state_map, Mapping):
            return 0
        for entry in state_map.values():
            if isinstance(entry, Mapping):
                for v in entry.values():
                    if torch.is_tensor(v) and v.numel() > 0:
                        cnt += 1
        return cnt

    if isinstance(sd, Mapping) and sd.get("type") == "MuonWSDCompositeOptimizer":
        for sub_k in ("muon", "adamw"):
            sub = sd.get(sub_k)
            if isinstance(sub, Mapping):
                total += _count_state_map(sub.get("state"))
    elif isinstance(sd, Mapping):
        total += _count_state_map(sd.get("state"))
    return total


def run_preflight_mode(args: argparse.Namespace) -> int:
    _enable_tf32()
    _ensure_builtin_registries()
    register_hstu_joint()
    cfg = _load_config(args.config, args.override)
    rt = _build_runtime_components(cfg, use_real_data=bool(args.check_data), max_feeds_cap=16)
    try:
        _maybe_wrap_procrustes_runtime(cfg, rt)
        _verify_pos_bias_h_dim(rt["pos_bias"], cfg.model.d)
        if args.stage1_ckpt:
            load_stage1_into_ranker(rt["model"], args.stage1_ckpt, map_location="cpu")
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
            check_hardware=bool(args.check_hardware),
            pos_bias=rt["pos_bias"],
            check_preal_root=bool(args.check_data),
            check_train_rf=bool(args.check_data and cfg.data.feed_set != "synthetic"),
            raise_on_fail=False,
        )
    finally:
        _close_runtime(rt)

    print(json.dumps(report.to_dict(), indent=2), flush=True)
    return 0 if report.passed else 1


def run_train_mode(args: argparse.Namespace) -> int:
    _enable_tf32()
    _ensure_builtin_registries()
    register_hstu_joint()
    cfg = _load_config(args.config, args.override)
    if cfg.model.arch != "hstu_joint":
        raise ContractViolationError(f"train_hstu_ranker.py requires model.arch='hstu_joint', got {cfg.model.arch!r}")
    if cfg.model.norm:
        raise ContractViolationError("[HSTU-JOINT GUARD ] model.norm must be False.")

    cooldown_from = str(getattr(args, "cooldown_from", "") or "").strip()
    cooldown_steps = int(getattr(args, "cooldown_steps", 2500))
    cooldown_eval_every = int(getattr(args, "cooldown_eval_every", 0))
    cd_meta: Optional[Dict[str, Any]] = None
    if cooldown_from:
        if str(getattr(args, "stage1_ckpt", "") or "").strip():
            raise ContractViolationError(
                "[COOLDOWN] Cannot combine --cooldown-from with --stage1-ckpt (would overwrite Stage-2 weights!)"
            )
        cd_meta = _peek_cooldown_checkpoint(cooldown_from)
        cd_overrides = _build_cooldown_config_overrides(
            cfg,
            start_step=int(cd_meta["step"]),
            cooldown_steps=cooldown_steps,
            raw_overrides=args.override,
            eval_every_override=cooldown_eval_every,
        )
        cfg = cfg.with_overrides(cd_overrides).validate()
        src_parent = Path(cooldown_from).resolve().parent
        dst_dir = (Path(cfg.paths.out_dir) / cfg.tag).resolve()
        if dst_dir == src_parent:
            raise ContractViolationError(
                f"[COOLDOWN NON-OVERWRITE LOCK] Destination out_dir {dst_dir} matches source checkpoint "
                f"dir {src_parent}! Use a distinct tag so original checkpoints are NEVER overwritten."
            )

    use_real = cfg.data.feed_set != "synthetic"
    rt = _build_runtime_components(cfg, use_real_data=use_real)
    try:
        _maybe_wrap_procrustes_runtime(cfg, rt)
        _verify_pos_bias_h_dim(rt["pos_bias"], cfg.model.d)
        out_dir = Path(cfg.paths.out_dir) / cfg.tag
        out_dir.mkdir(parents=True, exist_ok=True)

        emb_rows = int(rt["tr_split"].emb().shape[0])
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
        if cd_meta is not None:
            min_ep = max(1, int(math.ceil(float(cooldown_steps) / float(max(steps_per_ep, 1)))))
            if int(math.ceil(cfg.train.epochs)) < min_ep:
                ep_patch: Dict[str, Any] = {"train.epochs": float(min_ep)}
                if (not cfg.data.feeds_all) and float(min_ep) > 3.5:
                    ep_patch["optim.allow_long_wsd"] = True
                cfg = cfg.with_overrides(ep_patch).validate()

        total_steps = (
            int(cfg.train.stop_step)
            if cfg.train.stop_step > 0
            else max(1, int(round(steps_per_ep * cfg.train.epochs)))
        )
        b_ref = float(len(rt["feed_ids"])) / float(max(steps_per_ep, 1))

        receipt: Optional[Dict[str, Any]] = None
        if args.stage1_ckpt:
            receipt = load_stage1_into_ranker(
                rt["model"],
                args.stage1_ckpt,
                map_location="cpu",
                out_receipt_path=out_dir / "stage1_transfer_receipt.json",
            )
            rt["model"] = rt["model"].to(rt["device"])
            print(
                f"[Stage-1 -> Stage-2 Loaded] keys={receipt['n_loaded_keys']} "
                f"params={receipt['n_loaded_params']:,} hpos_max={receipt['hpos_emb_max_abs']:.1f} "
                f"sha={receipt['stage1_sha256'][:12]}",
                flush=True,
            )

        # Build HSTU-Joint optimizer
        optimizer = build_hstu_optimizer(rt["model"], rt["pos_bias"], cfg.optim)

        if receipt is not None and cfg.optim.lr_trunk > 0.0:
            trunk_scale = float(cfg.optim.lr_trunk) / float(cfg.optim.lr)
            part_info = _verify_differential_lr_partition(
                rt["model"], optimizer, receipt["loaded_keys"], trunk_scale
            )
            print(
                f"[Diff-LR Verified] trunk_scale={trunk_scale:.4f} "
                f"trunk_tensors={part_info['n_trunk_params']} fresh_tensors={part_info['n_fresh_model_params']}",
                flush=True,
            )

        explicit_scheduler: Optional[LRScheduler] = None
        if cd_meta is not None:
            explicit_scheduler = LRScheduler(cfg.optim, total_steps=total_steps)
            start_step = int(cd_meta["step"])
            if explicit_scheduler.cooldown_start != start_step or explicit_scheduler.cooldown_steps != cooldown_steps:
                raise ContractViolationError(
                    f"[COOLDOWN SCHED MISMATCH] Expected cooldown_start={start_step}, "
                    f"cooldown_steps={cooldown_steps}, got ({explicit_scheduler.cooldown_start}, "
                    f"{explicit_scheduler.cooldown_steps}) for total_steps={total_steps}"
                )
            mult_start = float(explicit_scheduler.lr_mult(start_step))
            if abs(mult_start - 1.0) > 1e-12:
                raise ContractViolationError(
                    f"[COOLDOWN LR DISCONTINUITY] Expected lr_mult({start_step})==1.0, got {mult_start}"
                )

        trainer = Trainer(
            cfg,
            rt["model"],
            pos_bias=rt["pos_bias"],
            optimizer=optimizer,
            scheduler=explicit_scheduler,
            loss_fn=HSTUScaledCompositeLoss(cfg.loss),
            causal_store=rt["causal_store"],
            beh_router=rt["beh_router"],
            extra_stores=rt["extra_stores"],
            caus_schema=rt["caus_schema"],
            skip_preflight=bool(args.skip_preflight),
            device=rt["device"],
        )

        if cd_meta is not None and not (cfg.train.resume_auto and trainer.checkpointer.resume_path.is_file()):
            cd_loaded = trainer.checkpointer.load(
                cooldown_from,
                model=trainer.ema if trainer.ema is not None else trainer.model,
                raw_model=trainer.model,
                pos_bias=trainer.pos_bias,
                optimizer=trainer.optimizer,
                verify_config_hash=False,
                verify_caus_schema=True,
                map_location=rt["device"],
            )
            trainer._rebuild_ema_groups()
            n_opt_tensors = _count_optimizer_state_tensors(trainer.optimizer)
            if n_opt_tensors <= 0:
                raise ContractViolationError(
                    f"[COOLDOWN] Restored optimizer from {cooldown_from} has 0 state tensors!"
                )
            trainer.step = int(cd_loaded["step"])
            # Reset best_clean in the NEW cooldown out_dir so cooldown always saves its own _best.pt
            # (never fails SWA-50 / auto_eval with Missing best checkpoint); preserve source best in receipt.
            trainer.best_clean = -math.inf
            cd_receipt = {
                "source_ckpt": cd_meta["path"],
                "source_sha256": cd_meta["sha256"],
                "source_step": int(trainer.step),
                "source_best_clean": cd_meta["best"],
                "cooldown_steps": int(cooldown_steps),
                "target_stop_step": int(total_steps),
                "wsd_cd_frac": float(cfg.optim.wsd_cd_frac),
                "eval_every": int(cfg.train.eval_every),
                "ckpt_every": int(cfg.train.ckpt_every),
                "seed": int(cfg.train.seed),
                "tag": str(cfg.tag),
                "n_opt_state_tensors": int(n_opt_tensors),
                "lr_mult_at_start": float(explicit_scheduler.lr_mult(trainer.step)) if explicit_scheduler else None,
                "lr_mult_at_end": float(explicit_scheduler.lr_mult(total_steps)) if explicit_scheduler else None,
                "lr_at_start": float(explicit_scheduler.get_lr(trainer.step)) if explicit_scheduler else None,
                "lr_at_end": float(explicit_scheduler.get_lr(total_steps)) if explicit_scheduler else None,
            }
            _atomic_write_json(out_dir / "cooldown_from_receipt.json", cd_receipt)
            print(
                f"[HSTU WSD Cooldown Loaded] src={cd_meta['path']} step={trainer.step}->{total_steps} "
                f"wsd_cd_frac={cfg.optim.wsd_cd_frac:.6f} eval_every={cfg.train.eval_every} "
                f"seed={cfg.train.seed} opt_tensors={n_opt_tensors} "
                f"lr={cd_receipt['lr_at_start']:.6g}->{cd_receipt['lr_at_end']:.6g} "
                f"sha={cd_meta['sha256'][:12]}",
                flush=True,
            )

        train_batches_fn, tr_transfer, val_transfer, pf_active = wrap_train_loop_async_prefetch(
            rt["train_batches_fn"],
            rt["tr_transfer"],
            rt["val_transfer"],
            prefetch_size=1,
        )
        if pf_active:
            print(
                "[hstu_async_prefetch] ACTIVE "
                "(1-batch-ahead pure-CPU BatchTransfer prefetch; W4_ASYNC_PREFETCH=0 to disable)",
                flush=True,
            )
        else:
            pf_reason = explain_async_prefetch_bypass(rt["tr_transfer"])
            print(f"[hstu_async_prefetch] BYPASSED (reason={pf_reason})", flush=True)
        result = trainer.fit(
            train_batches_fn,
            val_batches_fn=rt["val_batches_fn"],
            val_ctx=rt["val_ctx"],
            transfer_fn=tr_transfer,
            val_transfer_fn=val_transfer,
            total_steps=total_steps,
            n_train_feeds=int(len(rt["feed_ids"])),
            emb_rows=emb_rows,
            b_ref=b_ref,
            log_ledger=True,
            eval_step0=bool(args.eval_step0),
        )
    finally:
        _close_runtime(rt)

    # Automatic post-train multi-regime eval on real data (evals val on best & last, runs 'test' ONLY on winner).
    if use_real and not bool(getattr(args, "no_auto_eval", False)):
        out_run = Path(cfg.paths.out_dir) / cfg.tag
        best_ck = out_run / f"{cfg.tag}_best.pt"
        last_ck = out_run / f"{cfg.tag}_last.pt"
        candidates: Dict[str, Path] = {}
        if best_ck.is_file():
            candidates["best"] = best_ck
        if last_ck.is_file():
            candidates["last"] = last_ck
        if candidates:
            val_regimes = tuple(r for r in cfg.eval.regimes if r != "test")
            va_sp = SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "val")
            te_sp = (
                SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "test")
                if (Path(cfg.paths.cache_dir) / "test").is_dir()
                else None
            )
            auto_eval: Dict[str, Any] = {}
            try:
                val_ctx = _make_val_ctx(va_sp, te_sp)
                val_results_by_lbl: Dict[str, Any] = {}
                for lbl, ck_p in candidates.items():
                    ev_dir = str(out_run / f"eval_{lbl}")
                    ev = _build_evaluator(
                        cfg,
                        ckpt_path=str(ck_p),
                        out_dir=ev_dir,
                        allow_val_sym_leak=bool(getattr(args, "allow_val_sym_leak", False)),
                        zero_sym_blocks=not bool(getattr(args, "no_zero_sym_blocks", False)),
                        no_ema=False,
                    )
                    res_lbl = ev.evaluate(regimes=val_regimes, ctx=val_ctx, save_outputs=True)
                    auto_eval[lbl] = res_lbl
                    val_results_by_lbl[lbl] = res_lbl
                best_label, best_g = _select_winner_checkpoint(
                    val_results_by_lbl, require_g=("G" in val_regimes)
                )
                auto_eval["winner_for_test"] = best_label
                auto_eval["winner_G_ndcg_pess"] = best_g
                if cfg.eval.eval_test and te_sp is not None and best_label:
                    # Save test outputs in dedicated subdir so eval_{best_label} multi_regime_summary.json is preserved!
                    ev_test = _build_evaluator(
                        cfg,
                        ckpt_path=str(candidates[best_label]),
                        out_dir=str(out_run / f"eval_{best_label}_test"),
                        allow_val_sym_leak=bool(getattr(args, "allow_val_sym_leak", False)),
                        zero_sym_blocks=not bool(getattr(args, "no_zero_sym_blocks", False)),
                        no_ema=False,
                    )
                    auto_eval[f"{best_label}_test"] = ev_test.evaluate(
                        regimes=("test",), ctx=None, save_outputs=True
                    )
            finally:
                va_sp.close()
                if te_sp is not None:
                    te_sp.close()
            result["auto_eval"] = auto_eval

    print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


def run_eval_mode(args: argparse.Namespace) -> int:
    _enable_tf32()
    _ensure_builtin_registries()
    register_hstu_joint()
    cfg = _load_config(args.config, args.override)
    # Pass None when --regimes is omitted so MultiRegimeEvaluator auto-appends 'test' when cfg.eval.eval_test=True.
    regimes = (
        tuple(r.strip() for r in args.regimes.split(",") if r.strip())
        if args.regimes
        else None
    )
    default_sub = "eval_raw" if bool(getattr(args, "no_ema", False)) else "eval"
    out_dir = args.out_dir or str(Path(cfg.paths.out_dir) / cfg.tag / default_sub)

    only_test = regimes is not None and tuple(regimes) == ("test",)
    va_split = None if only_test else SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "val")
    te_split = (
        SplitStore(cfg.paths.cache_dir, cfg.paths.raw_dir, "test")
        if (Path(cfg.paths.cache_dir) / "test").is_dir()
        else None
    )
    try:
        val_ctx = None if only_test else _make_val_ctx(va_split, te_split)
        evaluator = _build_evaluator(
            cfg,
            ckpt_path=args.ckpt,
            out_dir=out_dir,
            allow_val_sym_leak=bool(getattr(args, "allow_val_sym_leak", False)),
            zero_sym_blocks=not bool(getattr(args, "no_zero_sym_blocks", False)),
            no_ema=bool(getattr(args, "no_ema", False)),
        )
        result = evaluator.evaluate(
            regimes=regimes,
            ctx=val_ctx,
            save_outputs=True,
        )
    finally:
        if va_split is not None:
            va_split.close()
        if te_split is not None:
            te_split.close()

    print(json.dumps(result, indent=2, default=str), flush=True)
    return 0


def run_export_oof_mode(args: argparse.Namespace) -> int:
    """Export strictly user-fold-isolated OOF predictions via read-only ``ranker_core.cli.cmd_export_oof``."""
    _enable_tf32()
    _ensure_builtin_registries()
    register_hstu_joint()
    cfg = _load_config(args.config, args.override)
    proc_q_path = str((cfg.model.custom_backbone_kwargs or {}).get("procrustes_q_path", "")).strip()
    oof_ns = argparse.Namespace(
        config=args.config,
        override=list(args.override or ()),
        ckpt=args.ckpt,
        oof_fold=args.oof_fold,
        out=args.out,
        stitch_with=list(args.stitch_with or ()),
        stitch_out=args.stitch_out,
    )
    with patched_multi_beh_router(proc_q_path):
        return int(cmd_export_oof(oof_ns))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-2 HSTU-Joint Ranker Runner (Zero ranker_core edits)")
    p.add_argument("--mode", choices=("train", "eval", "preflight", "export-oof"), required=True)
    p.add_argument("--config", required=True, help="Path to ExperimentConfig JSON")
    p.add_argument("--stage1-ckpt", default="", help="Path to Stage-1 foundation checkpoint (.pt)")
    p.add_argument(
        "--cooldown-from",
        default="",
        help="Path to Stage-2 *_last.pt / *_resume.pt checkpoint for exact optimizer+EMA+raw WSD cooldown",
    )
    p.add_argument(
        "--cooldown-steps",
        type=int,
        default=2500,
        help="Number of fast WSD cooldown steps after --cooldown-from (default: 2500)",
    )
    p.add_argument(
        "--cooldown-eval-every",
        type=int,
        default=0,
        help="Optional eval/ckpt cadence during --cooldown-from (0 -> cooldown_steps // 2, i.e. 1250)",
    )
    p.add_argument("--override", action="append", default=[], help="Dot-notation KEY=VAL override")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--eval-step0", action="store_true")
    p.add_argument("--no-auto-eval", action="store_true", help="Disable automatic post-train multi-regime eval")
    p.add_argument("--check-data", action="store_true", help="For --mode preflight: check real data stores")
    p.add_argument("--check-hardware", action="store_true")
    p.add_argument("--ckpt", default="", help="For --mode eval/export-oof: Stage-2 checkpoint path")
    p.add_argument("--no-ema", action="store_true", help="For --mode eval: evaluate non-EMA 'raw' weights")
    p.add_argument("--regimes", default="", help="Comma-separated eval regimes override")
    p.add_argument("--out-dir", default="", help="Eval output directory override")
    # Default to strict PrealGAP_CLEAN (allow_val_sym_leak=False, zero_sym_blocks=True, ).
    # Keep legacy --no-allow-val-sym-leak / --zero-sym-blocks as backward-compatible no-ops.
    p.add_argument("--allow-val-sym-leak", action="store_true", help="Opt-in: allow leaky val sym blocks on PrealGAP")
    p.add_argument("--no-zero-sym-blocks", action="store_true", help="Opt-in: disable zeroing sym blocks on PrealGAP")
    p.add_argument("--no-allow-val-sym-leak", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--zero-sym-blocks", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--oof-fold", default="", help="For --mode export-oof: held-out user fold spec")
    p.add_argument("--out", default="", help="For --mode export-oof: output .npy path")
    p.add_argument("--stitch-with", action="append", default=[], help="For --mode export-oof: sibling fold .npy(s)")
    p.add_argument("--stitch-out", default="", help="For --mode export-oof: stitched full OOF .npy path")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
        force=True,
    )
    args = build_arg_parser().parse_args(argv)
    if args.mode == "preflight":
        return run_preflight_mode(args)
    if args.mode == "train":
        return run_train_mode(args)
    if args.mode == "eval":
        if not args.ckpt:
            raise SystemExit("--ckpt is required for --mode eval")
        return run_eval_mode(args)
    if args.mode == "export-oof":
        if not args.ckpt:
            raise SystemExit("--ckpt is required for --mode export-oof")
        return run_export_oof_mode(args)
    raise SystemExit(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
