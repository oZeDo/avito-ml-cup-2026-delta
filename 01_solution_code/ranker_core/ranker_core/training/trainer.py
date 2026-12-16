"""Clean training and evaluation loops with automatic preflight, EMA, and OOF leak guards."""

from __future__ import annotations

import copy
import inspect
import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from ..core.config import ExperimentConfig
from ..core.metrics import FeedMetricContext, summarize_predictions
from ..core.provenance import ExperimentLedger, atomic_write_json
from ..core.types import ContractViolationError, LeakageDetectedError
from .callbacks import (
    CollapseWatchdog,
    GradientAndLogitGuard,
    SafeCheckpointer,
    Step0ContractGuard,
)
from .losses import CompositeLoss, build_loss
from .optim import LRScheduler, build_optimizer

_LOGGER = logging.getLogger("ranker_core.trainer")


def _supports_compute_metrics_kwarg(loss_fn: Any) -> bool:
    """Return True iff calling ``loss_fn(...)`` accepts keyword ``compute_metrics``."""
    target = loss_fn.forward if isinstance(loss_fn, nn.Module) else loss_fn
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return False
    if "compute_metrics" in params:
        return params["compute_metrics"].kind != inspect.Parameter.POSITIONAL_ONLY
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


def _extract_model_output(
    out: Any,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
    """Normalize ``ModelOutput``, ``(score, aux)``, or bare ``Tensor`` outputs."""
    if hasattr(out, "score"):
        return out.score, getattr(out, "aux", None), dict(getattr(out, "extra_losses", None) or {})
    if isinstance(out, tuple):
        score = out[0]
        aux = out[1] if len(out) > 1 else None
        extra = dict(out[2]) if len(out) > 2 and isinstance(out[2], Mapping) else {}
        return score, aux, extra
    return out, None, {}


def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
    if torch.is_tensor(batch):
        return batch.to(device, non_blocking=(device.type == "cuda"))
    if isinstance(batch, dict):
        return {k: _move_batch_to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, list):
        return [_move_batch_to_device(v, device) for v in batch]
    if isinstance(batch, tuple):
        return tuple(_move_batch_to_device(v, device) for v in batch)
    return batch


def _atomic_save_npy(path: Union[str, Path], arr: np.ndarray) -> Path:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.stem}.{os.getpid()}.{time.time_ns()}.tmp.npy"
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


def _is_new_block_param(name: str, new_blocks: Sequence[str]) -> bool:
    if not new_blocks:
        return False
    parts = name.split(".")
    nb_set = set(new_blocks)
    return any(part in nb_set for part in parts)


class Predictor:
    """Clean ``eval()`` predictor returning strictly ``float32`` scores (and optional aux).

    Guarantees:
      - ``model.eval()`` and ``torch.no_grad()``.
      - Never invokes ``pos_bias`` or train-only augmentations.
      - Enforces ``score.dtype == torch.float32`` when ``fp32_head=True``.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        device: Union[str, torch.device] = "cpu",
        use_amp: bool = True,
        fp32_head: bool = True,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.use_amp = bool(use_amp)
        self.fp32_head = bool(fp32_head)

    @torch.no_grad()
    def predict(
        self,
        batches: Iterable[Mapping[str, Any]],
        *,
        transfer_fn: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        n_rows: Optional[int] = None,
        return_aux: bool = False,
        fill_value: float = float("nan"),
    ) -> Union[np.ndarray, Tuple[np.ndarray, Optional[np.ndarray]]]:
        """Run inference over ``batches`` and assemble a flat ``float32`` score array.

        When ``n_rows`` and batch ``rows`` indices are provided, output arrays are
        initialized with ``fill_value`` (default ``np.nan``) so unvisited rows in
        partial/fold exports are never silently filled with ``0.0``.
        """
        was_training = self.model.training
        self.model.eval()
        amp_enabled = self.use_amp and self.device.type == "cuda"

        scores_by_row: Optional[np.ndarray] = None
        aux_by_row: Optional[np.ndarray] = None
        seq_scores: List[np.ndarray] = []
        seq_aux: List[np.ndarray] = []
        used_row_scatter = False

        try:
            for raw_batch in batches:
                batch = (
                    transfer_fn(raw_batch)
                    if transfer_fn is not None
                    else _move_batch_to_device(raw_batch, self.device)
                )
                cm = batch["cm"].bool()
                if amp_enabled:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out = self.model(batch)
                else:
                    out = self.model(batch)

                score, aux, _ = _extract_model_output(out)
                if self.fp32_head and score.dtype != torch.float32:
                    raise ContractViolationError(
                        f"[PREDICT] Expected float32 output score with fp32_head=True, "
                        f"got dtype={score.dtype}"
                    )
                s_flat = score.float()[cm].detach().cpu().numpy().astype(np.float32, copy=False)
                if not np.isfinite(s_flat).all():
                    raise ContractViolationError("[PREDICT] Model produced non-finite eval scores")

                a_flat: Optional[np.ndarray] = None
                if return_aux and aux is not None:
                    a_flat = aux.float()[cm].detach().cpu().numpy().astype(np.float32, copy=False)

                rows_val = batch.get("rows", raw_batch.get("rows") if isinstance(raw_batch, Mapping) else None)
                if rows_val is not None and n_rows is not None:
                    used_row_scatter = True
                    rows_np = (
                        rows_val.detach().cpu().numpy()
                        if torch.is_tensor(rows_val)
                        else np.asarray(rows_val)
                    )
                    if rows_np.ndim == 2:
                        cm_np = cm.detach().cpu().numpy()
                        rows_np = rows_np[cm_np]
                    rows_np = rows_np.astype(np.int64, copy=False)
                    if scores_by_row is None:
                        scores_by_row = np.full(
                            int(n_rows), np.float32(fill_value), dtype=np.float32
                        )
                    scores_by_row[rows_np] = s_flat
                    if a_flat is not None:
                        if aux_by_row is None:
                            aux_by_row = np.full(
                                (int(n_rows), a_flat.shape[-1]),
                                np.float32(fill_value),
                                dtype=np.float32,
                            )
                        aux_by_row[rows_np] = a_flat
                else:
                    seq_scores.append(s_flat)
                    if a_flat is not None:
                        seq_aux.append(a_flat)
        finally:
            if was_training:
                self.model.train()

        if used_row_scatter:
            final_scores = (
                scores_by_row
                if scores_by_row is not None
                else np.full(int(n_rows or 0), np.float32(fill_value), dtype=np.float32)
            )
            final_aux = aux_by_row
        else:
            final_scores = (
                np.concatenate(seq_scores, axis=0).astype(np.float32, copy=False)
                if seq_scores
                else np.empty(0, dtype=np.float32)
            )
            final_aux = (
                np.concatenate(seq_aux, axis=0).astype(np.float32, copy=False)
                if seq_aux
                else None
            )

        if return_aux:
            return final_scores, final_aux
        return final_scores


class Trainer:
    """End-to-end training orchestrator with preflight, EMA buffer sync, freeze guard, and OOF guard."""

    def __init__(
        self,
        config: ExperimentConfig,
        model: nn.Module,
        pos_bias: Optional[nn.Module] = None,
        *,
        optimizer: Optional[Any] = None,
        scheduler: Optional[LRScheduler] = None,
        loss_fn: Optional[CompositeLoss] = None,
        causal_store: Optional[Any] = None,
        beh_router: Optional[Any] = None,
        extra_stores: Sequence[Any] = (),
        caus_schema: Optional[Mapping[str, Any]] = None,
        skip_preflight: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        self.config = config.validate()
        req_dev = device if device is not None else self.config.train.device
        if isinstance(req_dev, str) and req_dev.startswith("cuda") and not torch.cuda.is_available():
            req_dev = "cpu"
        self.device = torch.device(req_dev)

        self.model = model.to(self.device)
        self.pos_bias = pos_bias.to(self.device) if pos_bias is not None else None
        self.causal_store = causal_store
        self.beh_router = beh_router
        self.extra_stores = tuple(extra_stores)
        self.skip_preflight = bool(skip_preflight)

        if caus_schema is not None:
            self.caus_schema: Optional[Dict[str, Any]] = dict(caus_schema)
        elif causal_store is not None and hasattr(causal_store, "schema_dict"):
            self.caus_schema = dict(causal_store.schema_dict())
        else:
            self.caus_schema = None

        # EMA tracks both parameters and buffers (FeedStats running variance, etc.).
        if self.config.train.ema > 0.0:
            self.ema: Optional[nn.Module] = copy.deepcopy(self.model).to(self.device).eval()
            for p in self.ema.parameters():
                p.requires_grad_(False)
        else:
            self.ema = None
        self._ema_cached_id: int = -1
        self._ema_fp_groups: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []
        self._ema_other_params: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._ema_buf_groups: List[Tuple[List[torch.Tensor], List[torch.Tensor]]] = []
        self._ema_other_bufs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._rebuild_ema_groups()

        # Capture originally-trainable trunk parameters so freeze_steps NEVER flips
        # requires_grad=False parameters/buffers like fbins to True!
        self._trainable_trunk_params: List[nn.Parameter] = [
            p
            for n, p in self.model.named_parameters()
            if p.requires_grad and not _is_new_block_param(n, self.config.optim.new_blocks)
        ]
        self._trunk_frozen: bool = False

        self.loss_fn = loss_fn if loss_fn is not None else build_loss(self.config.loss)
        self._loss_supports_deferred_metrics: bool = _supports_compute_metrics_kwarg(
            self.loss_fn
        )
        self.optimizer = (
            optimizer
            if optimizer is not None
            else build_optimizer(self.model, self.pos_bias, self.config.optim)
        )
        self.scheduler = scheduler

        self.out_dir = Path(self.config.paths.out_dir) / self.config.tag
        self.checkpointer = SafeCheckpointer(
            self.out_dir,
            self.config.tag,
            self.config,
            caus_schema=self.caus_schema,
        )
        self.step0_guard = Step0ContractGuard(self.config)
        self.watchdog = CollapseWatchdog(
            max_collapse_u=self.config.train.max_collapse_u,
            min_collapse_step=self.config.train.min_collapse_step,
        )
        self.grad_logit_guard = GradientAndLogitGuard(
            max_abs_logit=12.0,
            raise_on_nan_grad=True,
            raise_on_logit_spike=False,
            raise_on_eval_ties=False,
        )
        self.step: int = 0
        self.best_clean: float = -math.inf
        self.history: List[Dict[str, Any]] = []

    @property
    def eval_model(self) -> nn.Module:
        """Return EMA model if active (synced), otherwise raw model."""
        if self.ema is not None:
            self._sync_ema_buffers()
            return self.ema
        return self.model

    def _rebuild_ema_groups(self) -> None:
        self._ema_fp_groups = []
        self._ema_other_params = []
        self._ema_buf_groups = []
        self._ema_other_bufs = []
        if self.ema is None:
            self._ema_cached_id = -1
            return
        self._ema_cached_id = id(self.ema)
        fp_by_key: Dict[Tuple[torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
        for p_ema, p_raw in zip(self.ema.parameters(), self.model.parameters()):
            if p_ema.is_floating_point() and p_ema.dtype == p_raw.dtype and p_ema.device == p_raw.device:
                key = (p_ema.device, p_ema.dtype)
                if key not in fp_by_key:
                    fp_by_key[key] = ([], [])
                fp_by_key[key][0].append(p_ema)
                fp_by_key[key][1].append(p_raw)
            else:
                self._ema_other_params.append((p_ema, p_raw))
        self._ema_fp_groups = list(fp_by_key.values())

        buf_by_key: Dict[Tuple[torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
        for b_ema, b_raw in zip(self.ema.buffers(), self.model.buffers()):
            if b_ema.dtype == b_raw.dtype and b_ema.device == b_raw.device:
                key = (b_ema.device, b_ema.dtype)
                if key not in buf_by_key:
                    buf_by_key[key] = ([], [])
                buf_by_key[key][0].append(b_ema)
                buf_by_key[key][1].append(b_raw)
            else:
                self._ema_other_bufs.append((b_ema, b_raw))
        self._ema_buf_groups = list(buf_by_key.values())

    @torch.no_grad()
    def _sync_ema_buffers(self) -> None:
        if self.ema is None:
            return
        if self._ema_cached_id != id(self.ema):
            self._rebuild_ema_groups()
        has_foreach_copy = hasattr(torch, "_foreach_copy_")
        for ema_grp, raw_grp in self._ema_buf_groups:
            if has_foreach_copy and len(ema_grp) > 1:
                torch._foreach_copy_(ema_grp, raw_grp)
            else:
                for b_ema, b_raw in zip(ema_grp, raw_grp):
                    b_ema.copy_(b_raw)
        for b_ema, b_raw in self._ema_other_bufs:
            b_ema.copy_(b_raw)

    @torch.no_grad()
    def _update_ema(self, step: int) -> None:
        if self.ema is None:
            return
        if self._ema_cached_id != id(self.ema):
            self._rebuild_ema_groups()
        has_init_ckpt = bool(self.config.train.init_ckpt.strip())
        dcy = (
            float(self.config.train.ema)
            if has_init_ckpt
            else min(float(self.config.train.ema), float(1 + step) / float(10 + step))
        )
        weight = 1.0 - dcy
        for ema_grp, raw_grp in self._ema_fp_groups:
            torch._foreach_lerp_(ema_grp, raw_grp, weight)
        for p_ema, p_raw in self._ema_other_params:
            if p_ema.is_floating_point():
                p_ema.lerp_(p_raw, weight)
            else:
                p_ema.copy_(p_raw)
        self._sync_ema_buffers()

    def _apply_freeze_schedule(self, step: int) -> None:
        freeze_steps = self.config.optim.freeze_steps
        if freeze_steps <= 0 or not self._trainable_trunk_params:
            return
        should_freeze = step < freeze_steps
        if should_freeze and not self._trunk_frozen:
            for p in self._trainable_trunk_params:
                p.requires_grad_(False)
            self._trunk_frozen = True
        elif (not should_freeze) and self._trunk_frozen:
            for p in self._trainable_trunk_params:
                p.requires_grad_(True)
            self._trunk_frozen = False

    def _run_preflight(self, sample_batch: Optional[Mapping[str, Any]]) -> Any:
        from ..guards.preflight import run_preflight

        return run_preflight(
            self.config,
            model=self.model,
            sample_batch=sample_batch,
            causal_store=self.causal_store,
            beh_router=self.beh_router,
            extra_stores=self.extra_stores,
            pos_bias=self.pos_bias,
            run_model_invariants=(sample_batch is not None),
            check_hardware=False,
            raise_on_fail=True,
        )

    def _collect_trainable_params(self) -> List[torch.Tensor]:
        params = [p for p in self.model.parameters() if p.requires_grad]
        if self.pos_bias is not None:
            params.extend(p for p in self.pos_bias.parameters() if p.requires_grad)
        return params

    def evaluate(
        self,
        val_batches: Iterable[Mapping[str, Any]],
        val_ctx: FeedMetricContext,
        *,
        val_transfer_fn: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        regime: str = "G",
        save_artifacts: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate current ``eval_model``, update watchdog, and save matching best/last artifacts."""
        predictor = Predictor(
            self.eval_model,
            device=self.device,
            use_amp=(self.device.type == "cuda"),
            fp32_head=self.config.train.fp32_head,
        )
        scores = predictor.predict(
            val_batches,
            transfer_fn=val_transfer_fn,
            n_rows=val_ctx.n_rows,
            return_aux=False,
        )
        assert isinstance(scores, np.ndarray)
        summary = summarize_predictions(scores, val_ctx, regime=regime)
        summary["step"] = int(self.step)

        logit_chk = self.grad_logit_guard.check_logits(
            torch.from_numpy(scores), is_eval=True, step=self.step
        )
        if summary.get("spike_warn", False) or logit_chk.get("spike", False):
            _LOGGER.warning(
                "[EVAL SPIKE] step=%d regime=%s max_abs=%.3f logits_q=%s",
                self.step,
                regime,
                float(logit_chk.get("max_abs", 0.0)),
                summary.get("logits_q"),
            )
        pties = int(summary.get("pties", 0))
        if pties > 0:
            total_pairs = max(int(scores.size) - int(val_ctx.n_feeds), 1)
            tie_frac = float(pties) / float(total_pairs)
            _LOGGER.warning(
                "[EVAL TIES] step=%d regime=%s pties=%d (tie_frac=%.4f%%)",
                self.step,
                regime,
                pties,
                tie_frac * 100.0,
            )
            if (
                self.grad_logit_guard.raise_on_eval_ties
                and tie_frac > self.grad_logit_guard.max_eval_tie_frac
            ):
                raise ContractViolationError(
                    f"[LOGIT GUARD] Unexpected eval score ties at step {self.step}: "
                    f"{pties}/{total_pairs} adjacent pairs tied ({tie_frac:.4%})"
                )

        clean_ndcg = float(summary["ndcg_pess"])

        wd_info = self.watchdog.update(self.step, clean_ndcg)
        summary["best_clean"] = wd_info["best_clean"]
        summary["drop_u"] = wd_info["drop_u"]
        self.history.append(summary)

        if save_artifacts:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            _atomic_save_npy(self.out_dir / f"{self.config.tag}_val_last.npy", scores)
            self.checkpointer.save(
                self.checkpointer.last_path,
                model=self.eval_model,
                raw_model=self.model,
                pos_bias=self.pos_bias,
                optimizer=self.optimizer,
                step=self.step,
                best=max(self.best_clean, clean_ndcg),
                extra={"val_summary": summary},
            )
            if clean_ndcg > self.best_clean:
                self.best_clean = clean_ndcg
                _atomic_save_npy(self.out_dir / f"{self.config.tag}_val_best.npy", scores)
                self.checkpointer.save(
                    self.checkpointer.best_path,
                    model=self.eval_model,
                    raw_model=self.model,
                    pos_bias=self.pos_bias,
                    optimizer=None,
                    step=self.step,
                    best=self.best_clean,
                    extra={"val_summary": summary},
                )
        elif clean_ndcg > self.best_clean:
            self.best_clean = clean_ndcg

        return summary

    def fit(
        self,
        train_batches: Union[Iterable[Mapping[str, Any]], Callable[[int], Iterable[Mapping[str, Any]]]],
        *,
        val_batches_fn: Optional[Callable[[], Iterable[Mapping[str, Any]]]] = None,
        val_ctx: Optional[FeedMetricContext] = None,
        transfer_fn: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        val_transfer_fn: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        sample_batch: Optional[Mapping[str, Any]] = None,
        total_steps: Optional[int] = None,
        n_train_feeds: Optional[int] = None,
        emb_rows: Optional[int] = None,
        b_ref: Optional[float] = None,
        log_ledger: bool = True,
        eval_step0: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run full training loop with automatic preflight, watchdogs, and atomic checkpointing."""
        t0 = time.time()
        torch.manual_seed(self.config.train.seed)
        np.random.seed(self.config.train.seed)

        # Resolve sample_batch for preflight if caller supplied a batch factory / reusable iterable.
        preflight_batch = sample_batch
        buffered_first_epoch: Optional[List[Mapping[str, Any]]] = None
        if not self.skip_preflight:
            if preflight_batch is None:
                if callable(train_batches):
                    for b0 in train_batches(0):
                        preflight_batch = transfer_fn(b0) if transfer_fn is not None else b0
                        break
                else:
                    buffered_first_epoch = list(train_batches)
                    if buffered_first_epoch:
                        b0 = buffered_first_epoch[0]
                        preflight_batch = transfer_fn(b0) if transfer_fn is not None else b0
            self._run_preflight(preflight_batch)

        # Auto-resume with strict config_hash & caus_schema verification.
        if self.config.train.resume_auto and self.checkpointer.resume_path.is_file():
            ckpt = self.checkpointer.load(
                self.checkpointer.resume_path,
                model=self.ema if self.ema is not None else self.model,
                raw_model=self.model,
                pos_bias=self.pos_bias,
                optimizer=self.optimizer,
                verify_config_hash=True,
                verify_caus_schema=True,
                map_location=self.device,
            )
            self.step = int(ckpt.get("step", 0))
            self.best_clean = float(ckpt.get("best", -math.inf))

        # Optional step-0 baseline evaluation (defaults to True when warm-starting from init_ckpt).
        do_eval_step0 = (
            bool(self.config.train.init_ckpt.strip())
            if eval_step0 is None
            else bool(eval_step0)
        )
        if do_eval_step0 and self.step == 0 and val_batches_fn is not None and val_ctx is not None:
            _LOGGER.info(
                "[STEP0 EVAL] tag=%s init_ckpt=%r running baseline validation before step 0",
                self.config.tag,
                self.config.train.init_ckpt,
            )
            step0_summary = self.evaluate(
                val_batches_fn(),
                val_ctx,
                val_transfer_fn=val_transfer_fn,
                save_artifacts=True,
            )
            _LOGGER.info(
                "[STEP0 EVAL] tag=%s step=0 ndcg_pess=%.6f best_clean=%.6f",
                self.config.tag,
                float(step0_summary.get("ndcg_pess", 0.0)),
                float(self.best_clean),
            )

        n_epochs = max(1, int(math.ceil(self.config.train.epochs)))
        est_total = total_steps
        ep0_pre_iter: Optional[Iterable[Mapping[str, Any]]] = None
        has_known_epoch_len = False
        if est_total is None:
            if self.config.train.stop_step > 0:
                est_total = int(self.config.train.stop_step)
            elif buffered_first_epoch is not None:
                has_known_epoch_len = True
                est_total = max(1, int(round(len(buffered_first_epoch) * self.config.train.epochs)))
            elif callable(train_batches):
                ep0_pre_iter = train_batches(0)
                if hasattr(ep0_pre_iter, "__len__"):
                    steps_per_ep = int(len(ep0_pre_iter))  # type: ignore[arg-type]
                    has_known_epoch_len = True
                    est_total = max(1, int(round(steps_per_ep * self.config.train.epochs)))
                else:
                    est_total = max(1, n_epochs * 1000)
            elif hasattr(train_batches, "__len__"):
                steps_per_ep = int(len(train_batches))  # type: ignore[arg-type]
                has_known_epoch_len = True
                est_total = max(1, int(round(steps_per_ep * self.config.train.epochs)))
            else:
                est_total = max(1, n_epochs * 1000)

        if self.scheduler is None:
            self.scheduler = LRScheduler(self.config.optim, total_steps=est_total)

        # Enforce explicit stop_step or exact fractional-epoch budget when epoch length is known.
        # NEVER silently cap full-epoch runs at 1000 steps!
        if self.config.train.stop_step > 0:
            stop_step: Optional[int] = int(self.config.train.stop_step)
        elif total_steps is not None or has_known_epoch_len:
            stop_step = int(est_total)
        else:
            stop_step = None

        amp_enabled = self.device.type == "cuda"
        last_metrics: Dict[str, float] = {}
        last_loss_out: Optional[Any] = None
        last_lr: float = 0.0
        last_aux_w: float = 0.0

        def _materialize_last_metrics() -> Dict[str, float]:
            nonlocal last_metrics
            if last_loss_out is None:
                return last_metrics
            if hasattr(last_loss_out, "materialize_metrics"):
                m = dict(last_loss_out.materialize_metrics())
            else:
                m = dict(last_loss_out.metrics)
            m["lr"] = last_lr
            m["aux_w"] = last_aux_w
            last_metrics = m
            return last_metrics

        for ep in range(n_epochs):
            if stop_step is not None and self.step >= stop_step:
                break
            if ep == 0 and buffered_first_epoch is not None:
                ep_iter: Iterable[Mapping[str, Any]] = buffered_first_epoch
            elif ep == 0 and ep0_pre_iter is not None:
                ep_iter = ep0_pre_iter
                ep0_pre_iter = None
            elif callable(train_batches):
                ep_iter = train_batches(ep)
            else:
                ep_iter = train_batches

            for raw_batch in ep_iter:
                if stop_step is not None and self.step >= stop_step:
                    break

                batch = (
                    transfer_fn(raw_batch)
                    if transfer_fn is not None
                    else _move_batch_to_device(raw_batch, self.device)
                )

                if not self.step0_guard.checked:
                    self.step0_guard.check(
                        batch,
                        n_feeds=n_train_feeds,
                        emb_rows=emb_rows,
                    )

                self._apply_freeze_schedule(self.step)
                cur_lr = self.scheduler.step_optimizer(self.optimizer, self.step)
                cur_aux_w = self.scheduler.cooldown_aux_weight(
                    self.step, self.config.loss.aux, self.config.loss.effective_aux_end
                )

                self.model.train()
                if self.pos_bias is not None:
                    self.pos_bias.train()

                if amp_enabled:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out = self.model(batch)
                else:
                    out = self.model(batch)

                score, _, _ = _extract_model_output(out)
                if self.config.train.fp32_head and score.dtype != torch.float32:
                    raise ContractViolationError(
                        f"[TRAIN] Step {self.step}: fp32_head=True but score.dtype={score.dtype}"
                    )
                self.grad_logit_guard.check_logits(
                    score, batch.get("cm"), is_eval=False, step=self.step
                )

                if self._loss_supports_deferred_metrics:
                    loss_out = self.loss_fn(
                        out,
                        batch,
                        pos_bias=self.pos_bias,
                        is_train=True,
                        aux_weight=cur_aux_w,
                        b_ref=b_ref,
                        compute_metrics=False,
                    )
                else:
                    loss_out = self.loss_fn(
                        out,
                        batch,
                        pos_bias=self.pos_bias,
                        is_train=True,
                        aux_weight=cur_aux_w,
                        b_ref=b_ref,
                    )

                self.optimizer.zero_grad(set_to_none=True)
                loss_out.total.backward()

                if self.config.optim.grad_clip > 0.0:
                    trainable = self._collect_trainable_params()
                    if trainable:
                        try:
                            total_norm = torch.nn.utils.clip_grad_norm_(
                                trainable,
                                self.config.optim.grad_clip,
                                error_if_nonfinite=self.grad_logit_guard.raise_on_nan_grad,
                                foreach=True,
                            )
                        except RuntimeError:
                            # Slow path on NaN/Inf: clip_grad_norm_(error_if_nonfinite=True)
                            # raises BEFORE mutating any p.grad, so exact bad parameter names
                            # are preserved and reported via ContractViolationError.
                            chk = self.grad_logit_guard.check_gradients(
                                self.model, self.pos_bias, step=self.step
                            )
                            if chk.get("ok", True):
                                raise
                        else:
                            if not torch.isfinite(total_norm).item():
                                self.grad_logit_guard.check_gradients(
                                    self.model, self.pos_bias, step=self.step
                                )
                    else:
                        self.grad_logit_guard.check_gradients(
                            self.model, self.pos_bias, step=self.step
                        )
                else:
                    self.grad_logit_guard.check_gradients(
                        self.model, self.pos_bias, step=self.step
                    )

                self.optimizer.step()
                self._update_ema(self.step)

                self.step += 1
                last_loss_out = loss_out
                last_lr = cur_lr
                last_aux_w = cur_aux_w

                if (
                    self.config.train.ckpt_every > 0
                    and self.step % self.config.train.ckpt_every == 0
                ):
                    _materialize_last_metrics()
                    self.checkpointer.save(
                        self.checkpointer.resume_path,
                        model=self.eval_model,
                        raw_model=self.model,
                        pos_bias=self.pos_bias,
                        optimizer=self.optimizer,
                        step=self.step,
                        best=self.best_clean if math.isfinite(self.best_clean) else 0.0,
                        extra={"last_metrics": last_metrics},
                    )

                if (
                    val_batches_fn is not None
                    and val_ctx is not None
                    and self.config.train.eval_every > 0
                    and self.step % self.config.train.eval_every == 0
                    and (stop_step is None or self.step < stop_step)
                ):
                    self.evaluate(
                        val_batches_fn(),
                        val_ctx,
                        val_transfer_fn=val_transfer_fn,
                    )

        _materialize_last_metrics()

        # Final evaluation & checkpoint.
        final_eval: Optional[Dict[str, Any]] = None
        if val_batches_fn is not None and val_ctx is not None:
            final_eval = self.evaluate(
                val_batches_fn(),
                val_ctx,
                val_transfer_fn=val_transfer_fn,
            )
        else:
            self.checkpointer.save(
                self.checkpointer.last_path,
                model=self.eval_model,
                raw_model=self.model,
                pos_bias=self.pos_bias,
                optimizer=self.optimizer,
                step=self.step,
                best=self.best_clean if math.isfinite(self.best_clean) else 0.0,
                extra={"last_metrics": last_metrics},
            )

        elapsed_sec = time.time() - t0
        result = {
            "tag": self.config.tag,
            "config_hash": self.config.config_hash(),
            "steps": self.step,
            "best_clean": self.best_clean if math.isfinite(self.best_clean) else None,
            "last_metrics": last_metrics,
            "final_eval": final_eval,
            "history": self.history,
            "elapsed_sec": elapsed_sec,
            "last_ckpt": str(self.checkpointer.last_path),
            "best_ckpt": str(self.checkpointer.best_path) if self.checkpointer.best_path.is_file() else None,
        }

        if log_ledger and self.config.paths.ledger_path:
            ledger = ExperimentLedger(self.config.paths.ledger_path)
            ledger.append(
                {
                    "tag": self.config.tag,
                    "config_hash": self.config.config_hash(),
                    "steps": self.step,
                    "best_clean": result["best_clean"],
                    "final_eval": final_eval,
                    "elapsed_sec": elapsed_sec,
                }
            )
        return result

    def export_oof_predictions(
        self,
        out_path: Union[str, Path],
        oof_batches: Iterable[Mapping[str, Any]],
        *,
        train_eff_uids: np.ndarray,
        oof_eff_uids: np.ndarray,
        transfer_fn: Optional[Callable[[Mapping[str, Any]], Mapping[str, Any]]] = None,
        n_rows: Optional[int] = None,
        return_aux: bool = False,
    ) -> Dict[str, Any]:
        """Export zero-leak OOF predictions after verifying disjoint effective user IDs.

        Raises:
            LeakageDetectedError: If ANY effective user ID overlaps between
                ``train_eff_uids`` and ``oof_eff_uids``.
        """
        tr_u = np.asarray(train_eff_uids, dtype=np.int64).ravel()
        oof_u = np.asarray(oof_eff_uids, dtype=np.int64).ravel()
        overlap = np.intersect1d(tr_u, oof_u)
        if overlap.size != 0:
            raise LeakageDetectedError(
                f"[OOF LEAK] Refusing to export OOF predictions: {overlap.size} overlapping "
                f"effective user IDs between train and OOF (sample={overlap[:5].tolist()})"
            )

        predictor = Predictor(
            self.eval_model,
            device=self.device,
            use_amp=(self.device.type == "cuda"),
            fp32_head=self.config.train.fp32_head,
        )
        pred = predictor.predict(
            oof_batches,
            transfer_fn=transfer_fn,
            n_rows=n_rows,
            return_aux=return_aux,
            fill_value=float("nan"),
        )
        if return_aux:
            assert isinstance(pred, tuple)
            scores, aux = pred
        else:
            assert isinstance(pred, np.ndarray)
            scores, aux = pred, None

        scores_f32 = scores.astype(np.float32, copy=False)
        if np.isinf(scores_f32).any():
            raise ContractViolationError(
                "[OOF EXPORT] Refusing to export OOF predictions containing +/-Inf values"
            )
        finite_mask = np.isfinite(scores_f32)
        finite_rows = int(finite_mask.sum())
        nan_rows = int(np.isnan(scores_f32).sum())
        if finite_rows >= 2:
            fin_vals = scores_f32[finite_mask]
            tie_rate = float(np.mean(fin_vals[1:] == fin_vals[:-1]))
        else:
            tie_rate = 0.0

        dst = _atomic_save_npy(out_path, scores_f32)
        meta = {
            "tag": self.config.tag,
            "config_hash": self.config.config_hash(),
            "step": int(self.step),
            "n_train_eff_uids": int(np.unique(tr_u).size),
            "n_oof_eff_uids": int(np.unique(oof_u).size),
            "uid_overlap": 0,
            "n_rows": int(scores_f32.shape[0]),
            "finite_rows": finite_rows,
            "nan_rows": nan_rows,
            "tie_rate": tie_rate,
            "out_path": str(dst),
            "has_aux": aux is not None,
        }
        atomic_write_json(dst.with_suffix(".meta.json"), meta)
        if aux is not None:
            _atomic_save_npy(dst.with_name(dst.stem + "_aux.npy"), aux.astype(np.float32, copy=False))
        return meta


def stitch_oof_arrays(
    arrays_or_paths: Sequence[Union[np.ndarray, str, Path]],
    *,
    out_path: Optional[Union[str, Path]] = None,
    require_complete: bool = True,
    require_disjoint: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Combine fold OOF ``float32`` arrays into one stitched teacher array with leak/completeness guards.

    Args:
        arrays_or_paths: Sequence of 1D fold prediction arrays or ``.npy`` file paths.
            Unvisited rows in each fold must be ``np.nan``.
        out_path: Optional destination ``.npy`` path; written atomically as ``float32``.
        require_complete: If True, raises ``ContractViolationError`` if any row remains ``NaN``.
        require_disjoint: If True, raises ``LeakageDetectedError`` if any row is finite in >=2 folds.

    Returns:
        ``(stitched, meta)`` where ``stitched`` is the combined ``float32`` 1D array and
        ``meta`` summarizes row counts, per-fold finite counts, and optional ``out_path``.
    """
    items = list(arrays_or_paths)
    if not items:
        raise ContractViolationError("[OOF STITCH] Expected at least one fold array or path")

    stitched: Optional[np.ndarray] = None
    occupied: Optional[np.ndarray] = None
    n_rows = 0
    fold_finite_counts: List[int] = []

    for idx, item in enumerate(items):
        if isinstance(item, (str, Path)):
            raw = np.load(Path(item))
        else:
            raw = np.asarray(item)

        if raw.ndim != 1:
            raise ContractViolationError(
                f"[OOF STITCH] Fold {idx} must be a 1D array, got shape={raw.shape}"
            )
        if np.isinf(raw).any():
            n_inf = int(np.isinf(raw).sum())
            raise ContractViolationError(
                f"[OOF STITCH] Fold {idx} contains {n_inf} +/-Inf values"
            )
        arr_f32 = raw.astype(np.float32, copy=False)
        if np.isinf(arr_f32).any():
            n_inf = int(np.isinf(arr_f32).sum())
            raise ContractViolationError(
                f"[OOF STITCH] Fold {idx} overflowed to {n_inf} +/-Inf values in float32"
            )

        if stitched is None:
            n_rows = int(arr_f32.shape[0])
            stitched = np.full(n_rows, np.nan, dtype=np.float32)
            occupied = np.zeros(n_rows, dtype=bool)
        elif int(arr_f32.shape[0]) != n_rows:
            raise ContractViolationError(
                f"[OOF STITCH] Fold {idx} length {arr_f32.shape[0]} != expected {n_rows}"
            )

        assert occupied is not None
        fin = np.isfinite(arr_f32)
        fold_finite_counts.append(int(fin.sum()))

        if require_disjoint:
            overlap_mask = occupied & fin
            n_overlap = int(overlap_mask.sum())
            if n_overlap > 0:
                sample_idx = np.flatnonzero(overlap_mask)[:5].tolist()
                raise LeakageDetectedError(
                    f"[OOF STITCH LEAK] Fold {idx} has {n_overlap} overlapping finite rows "
                    f"with earlier fold(s) (sample rows={sample_idx})"
                )

        stitched[fin] = arr_f32[fin]
        occupied |= fin

    assert stitched is not None
    if np.isinf(stitched).any():
        raise ContractViolationError("[OOF STITCH] Stitched OOF array contains +/-Inf values")

    finite_rows = int(np.isfinite(stitched).sum())
    nan_rows = int(np.isnan(stitched).sum())
    if require_complete and nan_rows > 0:
        sample_nan = np.flatnonzero(np.isnan(stitched))[:5].tolist()
        raise ContractViolationError(
            f"[OOF STITCH] Stitched OOF array is incomplete: {nan_rows}/{n_rows} rows remain NaN "
            f"(sample rows={sample_nan})"
        )

    saved_path: Optional[str] = None
    if out_path is not None:
        dst = _atomic_save_npy(out_path, stitched)
        saved_path = str(dst)

    meta: Dict[str, Any] = {
        "n_rows": n_rows,
        "finite_rows": finite_rows,
        "nan_rows": nan_rows,
        "n_folds": len(items),
        "fold_finite_counts": fold_finite_counts,
        "out_path": saved_path,
    }
    return stitched, meta


__all__ = [
    "Predictor",
    "Trainer",
    "stitch_oof_arrays",
]
