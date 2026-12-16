"""Runtime guards, watchdogs, and schema-verified atomic checkpointing."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from ..core.config import ExperimentConfig
from ..core.provenance import sha256_dict
from ..core.types import ContractViolationError

CHECKPOINT_VERSION = "ranker_core_ckpt_v1"

_DEFAULT_LOGGER = logging.getLogger("ranker_core.training")


def _check_finite_tensor(name: str, tensor: torch.Tensor, *, allow_nan: bool = False) -> None:
    if not torch.is_floating_point(tensor):
        return
    if allow_nan:
        if torch.isinf(tensor).any().item():
            raise ContractViolationError(f"[STEP0] Batch tensor {name!r} contains +/-Inf values")
    else:
        if not torch.isfinite(tensor).all().item():
            raise ContractViolationError(f"[STEP0] Batch tensor {name!r} contains NaN/Inf values")


class Step0ContractGuard:
    """Verifies batch-0 data shapes, finiteness, and active modes before step 0."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        expected_feeds: Optional[int] = None,
        expected_emb_rows: Optional[int] = None,
        expected_caus_dim: Optional[int] = None,
    ) -> None:
        self.config = config
        self.expected_feeds = (
            expected_feeds
            if expected_feeds is not None
            else (
                config.expected_train_feeds
                if (config.data.max_feeds == 0 and not config.data.user_fold.strip())
                else None
            )
        )
        self.expected_emb_rows = (
            expected_emb_rows
            if expected_emb_rows is not None
            else (
                config.expected_emb_rows
                if (config.data.max_feeds == 0 and not config.data.user_fold.strip())
                else None
            )
        )
        self.expected_caus_dim = (
            expected_caus_dim
            if expected_caus_dim is not None
            else config.effective_caus_dim
        )
        self.checked: bool = False
        self.last_summary: Dict[str, Any] = {}

    def check(
        self,
        batch: Mapping[str, Any],
        *,
        n_feeds: Optional[int] = None,
        emb_rows: Optional[int] = None,
        log_fn: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Validate batch-0 invariants and log active runtime modes."""
        if (
            self.expected_feeds is not None
            and n_feeds is not None
            and int(n_feeds) != int(self.expected_feeds)
        ):
            raise ContractViolationError(
                f"[STEP0] Train feed count mismatch: got {n_feeds:,}, "
                f"expected {self.expected_feeds:,} for feed_set={self.config.data.feed_set!r}"
            )
        if (
            self.expected_emb_rows is not None
            and emb_rows is not None
            and int(emb_rows) != int(self.expected_emb_rows)
        ):
            raise ContractViolationError(
                f"[STEP0] Embedding table row count mismatch: got {emb_rows:,}, "
                f"expected {self.expected_emb_rows:,} for feed_set={self.config.data.feed_set!r}"
            )

        if "cm" not in batch:
            raise ContractViolationError("[STEP0] Batch missing required candidate mask 'cm'")
        cm = batch["cm"].bool()
        if cm.ndim != 2 or cm.shape[0] < 1 or cm.shape[1] < 1:
            raise ContractViolationError(f"[STEP0] Invalid batch 'cm' shape: {tuple(cm.shape)}")
        if not cm.any().item():
            raise ContractViolationError("[STEP0] Batch 'cm' has zero valid candidates")

        # Causal dimension check.
        actual_caus_dim = 0
        if self.config.causal.enabled:
            if "ca" not in batch or batch["ca"] is None:
                raise ContractViolationError(
                    "[STEP0] causal.enabled=True but batch is missing 'ca' tensor"
                )
            ca = batch["ca"]
            if ca.ndim != 3:
                raise ContractViolationError(
                    f"[STEP0] Expected 3D 'ca' [B, M, D_caus], got shape={tuple(ca.shape)}"
                )
            actual_caus_dim = int(ca.shape[-1])
            if self.expected_caus_dim > 0 and actual_caus_dim != self.expected_caus_dim:
                raise ContractViolationError(
                    f"[STEP0] Batch caus_dim={actual_caus_dim} != expected {self.expected_caus_dim}"
                )
            _check_finite_tensor("ca", ca, allow_nan=True)
        elif "ca" in batch and batch["ca"] is not None:
            actual_caus_dim = int(batch["ca"].shape[-1])
            _check_finite_tensor("ca", batch["ca"], allow_nan=True)

        # Finiteness checks on dense inputs.
        for key in ("C", "H", "U", "f", "y", "hour"):
            if key in batch and torch.is_tensor(batch[key]):
                _check_finite_tensor(key, batch[key], allow_nan=False)
        if "tz" in batch and torch.is_tensor(batch["tz"]):
            _check_finite_tensor("tz", batch["tz"], allow_nan=True)
        if "extra_feats" in batch and isinstance(batch["extra_feats"], Mapping):
            for ef_name, ef_t in batch["extra_feats"].items():
                if torch.is_tensor(ef_t):
                    _check_finite_tensor(f"extra_feats[{ef_name}]", ef_t, allow_nan=True)

        summary = {
            "tag": self.config.tag,
            "arch": self.config.model.arch,
            "family": self.config.model.family,
            "feed_set": self.config.data.feed_set,
            "feeds_all": self.config.data.feeds_all,
            "n_feeds": n_feeds,
            "emb_rows": emb_rows,
            "batch_shape": tuple(int(x) for x in cm.shape),
            "caus_enabled": self.config.causal.enabled,
            "caus_dim": actual_caus_dim,
            "prv_drop": self.config.causal.prv_drop,
            "grad_mask_rf0": self.config.causal.grad_mask_rf0,
            "fp32_head": self.config.train.fp32_head,
            "optim_kind": self.config.optim.kind,
            "sched": self.config.optim.sched,
            "primary_loss": self.config.loss.primary,
            "ndcg_loss": self.config.loss.ndcg_loss,
            "lam": self.config.loss.lam,
            "distill_w": self.config.loss.distill_w,
            "distill_on_s": self.config.loss.distill_on_s,
            "rf_w": self.config.loss.rf_w,
            "recency_alpha": self.config.loss.recency_alpha,
            "n_beh_manifolds": len(self.config.beh_manifolds),
            "n_extra_features": len(self.config.extra_features),
        }
        self.checked = True
        self.last_summary = summary

        msg = (
            f"[STEP0 OK] tag={summary['tag']} arch={summary['arch']} family={summary['family']} "
            f"feed_set={summary['feed_set']} batch={summary['batch_shape']} "
            f"caus_dim={summary['caus_dim']} fp32_head={summary['fp32_head']} "
            f"optim={summary['optim_kind']}/{summary['sched']} "
            f"loss={summary['primary_loss']}+{summary['lam']}*{summary['ndcg_loss']} "
            f"distill_w={summary['distill_w']} rf_w={summary['rf_w']} "
            f"recency={summary['recency_alpha']}"
        )
        if log_fn is not None:
            log_fn(msg)
        else:
            _DEFAULT_LOGGER.info(msg)
        return summary


class CollapseWatchdog:
    """Monitors validation clean NDCG and aborts if training collapses beyond threshold."""

    def __init__(
        self,
        max_collapse_u: float = 150.0,
        min_collapse_step: int = 4000,
    ) -> None:
        if max_collapse_u <= 0.0:
            raise ValueError(f"max_collapse_u must be > 0, got {max_collapse_u}")
        if min_collapse_step < 0:
            raise ValueError(f"min_collapse_step must be >= 0, got {min_collapse_step}")
        self.max_collapse_u = float(max_collapse_u)
        self.min_collapse_step = int(min_collapse_step)
        self.best_clean: float = -math.inf
        self.best_step: int = -1
        self.history: List[Tuple[int, float]] = []

    def update(self, step: int, clean_ndcg: float) -> Dict[str, float]:
        """Record an evaluation point and raise ``ContractViolationError`` on collapse."""
        val = float(clean_ndcg)
        st = int(step)
        if not math.isfinite(val):
            raise ContractViolationError(
                f"[COLLAPSE] Non-finite clean NDCG={val!r} at step {st}"
            )
        self.history.append((st, val))
        if val > self.best_clean:
            self.best_clean = val
            self.best_step = st

        drop_u = (self.best_clean - val) * 1e5
        if st >= self.min_collapse_step and drop_u > self.max_collapse_u:
            raise ContractViolationError(
                f"[COLLAPSE] Validation clean NDCG collapsed by {drop_u:.1f}u "
                f"(> {self.max_collapse_u:.1f}u) at step {st}: "
                f"last={val:.6f}, best={self.best_clean:.6f} (step {self.best_step})"
            )
        return {
            "step": float(st),
            "clean_ndcg": val,
            "best_clean": self.best_clean,
            "best_step": float(self.best_step),
            "drop_u": drop_u,
        }


class GradientAndLogitGuard:
    """Detects NaN/Inf gradients, logit spikes (``|s| > 12``), and eval score ties."""

    def __init__(
        self,
        *,
        max_abs_logit: float = 12.0,
        raise_on_nan_grad: bool = True,
        raise_on_logit_spike: bool = False,
        raise_on_eval_ties: bool = False,
        max_eval_tie_frac: float = 0.01,
    ) -> None:
        self.max_abs_logit = float(max_abs_logit)
        self.raise_on_nan_grad = bool(raise_on_nan_grad)
        self.raise_on_logit_spike = bool(raise_on_logit_spike)
        self.raise_on_eval_ties = bool(raise_on_eval_ties)
        self.max_eval_tie_frac = float(max_eval_tie_frac)

    def check_gradients(
        self,
        model: nn.Module,
        pos_bias: Optional[nn.Module] = None,
        *,
        step: int = 0,
    ) -> Dict[str, Any]:
        """Inspect parameter gradients for NaN/Inf and compute global L2 norm."""
        grads: List[torch.Tensor] = []
        for p in model.parameters():
            if p.grad is not None:
                grads.append(p.grad.detach())
        if pos_bias is not None:
            for p in pos_bias.parameters():
                if p.grad is not None:
                    grads.append(p.grad.detach())

        n_grads = len(grads)
        if n_grads == 0:
            return {
                "step": int(step),
                "ok": True,
                "n_grads": 0,
                "grad_norm": 0.0,
                "bad_params": [],
            }

        # Fast path: single fused _foreach_norm per (device, dtype) -> 1 sync instead of 2*N syncs.
        grouped: Dict[Tuple[torch.device, torch.dtype], List[torch.Tensor]] = {}
        for g in grads:
            gf = g.float() if g.dtype == torch.float16 else g
            key = (gf.device, gf.dtype)
            grouped.setdefault(key, []).append(gf)

        norm_sq_total = 0.0
        all_finite = True
        for grp in grouped.values():
            try:
                gnorms = torch._foreach_norm(grp, 2.0)
                grp_norm = float(torch.stack([n.float() for n in gnorms]).norm(2.0).item())
            except Exception:
                grp_norm = math.sqrt(sum(float(g.float().norm().item()) ** 2 for g in grp))
            if not math.isfinite(grp_norm):
                all_finite = False
                break
            norm_sq_total += grp_norm * grp_norm

        if all_finite:
            return {
                "step": int(step),
                "ok": True,
                "n_grads": n_grads,
                "grad_norm": math.sqrt(norm_sq_total),
                "bad_params": [],
            }

        # Slow path (only hit on NaN/Inf): identify exact offending parameter names.
        bad_params: List[str] = []

        def _scan_bad(prefix: str, mod: nn.Module) -> None:
            for name, p in mod.named_parameters():
                if p.grad is None:
                    continue
                g = p.grad.detach()
                if not torch.isfinite(g).all().item():
                    bad_params.append(f"{prefix}{name}")

        _scan_bad("", model)
        if pos_bias is not None:
            _scan_bad("pos_bias.", pos_bias)

        if bad_params and self.raise_on_nan_grad:
            raise ContractViolationError(
                f"[GRAD GUARD] Non-finite gradients at step {step} in {len(bad_params)} params: "
                f"{bad_params[:8]}"
            )
        return {
            "step": int(step),
            "ok": len(bad_params) == 0,
            "n_grads": n_grads,
            "grad_norm": float("nan") if bad_params else math.sqrt(norm_sq_total),
            "bad_params": bad_params,
        }

    def check_logits(
        self,
        scores: torch.Tensor,
        cm: Optional[torch.Tensor] = None,
        *,
        is_eval: bool = False,
        step: int = 0,
    ) -> Dict[str, Any]:
        """Check finiteness, ``|s| > max_abs_logit`` spikes, and eval within-feed ties."""
        s = scores.detach()
        if cm is not None:
            cm_b = cm.bool()
            valid = s[cm_b]
        else:
            cm_b = None
            valid = s.reshape(-1)

        if valid.numel() == 0:
            return {
                "step": int(step),
                "finite": True,
                "max_abs": 0.0,
                "spike": False,
                "tied_pairs": 0,
                "total_pairs": 0,
                "tie_frac": 0.0,
            }

        # Single reduction + single .item() sync: PyTorch max propagates NaN and preserves +Inf.
        max_abs = float(valid.float().abs().max().item())
        if not math.isfinite(max_abs):
            raise ContractViolationError(
                f"[LOGIT GUARD] Non-finite scores detected at step {step} (is_eval={is_eval})"
            )

        spike = max_abs > self.max_abs_logit
        if spike and self.raise_on_logit_spike:
            raise ContractViolationError(
                f"[LOGIT GUARD] Logit spike detected at step {step}: "
                f"max|s|={max_abs:.3f} > {self.max_abs_logit:.3f}"
            )

        tied_pairs = 0
        total_pairs = 0
        if is_eval and s.ndim == 2:
            for b in range(s.shape[0]):
                row = s[b, cm_b[b]] if cm_b is not None else s[b]
                m = int(row.numel())
                if m < 2:
                    continue
                sr = torch.sort(row.float()).values
                tied_pairs += int((sr[1:] == sr[:-1]).sum().item())
                total_pairs += m - 1

        tie_frac = float(tied_pairs) / float(max(total_pairs, 1)) if total_pairs > 0 else 0.0
        if is_eval and self.raise_on_eval_ties and tie_frac > self.max_eval_tie_frac:
            raise ContractViolationError(
                f"[LOGIT GUARD] Unexpected eval score ties at step {step}: "
                f"{tied_pairs}/{total_pairs} adjacent pairs tied ({tie_frac:.4%})"
            )

        return {
            "step": int(step),
            "finite": True,
            "max_abs": max_abs,
            "spike": spike,
            "tied_pairs": tied_pairs,
            "total_pairs": total_pairs,
            "tie_frac": tie_frac,
        }


def _canonical_schema_fingerprint(schema: Optional[Mapping[str, Any]]) -> Optional[str]:
    if schema is None:
        return None
    return sha256_dict(schema, length=16)


class SafeCheckpointer:
    """Atomic, schema- and config-hash-verified checkpointer.

    Stores ``model``, ``raw``, ``pos_bias``, ``opt``, ``step``, ``best``,
    ``config_dict``, ``config_hash``, ``caus_schema``, and ``version``.
    On resume, refuses to load with ``ContractViolationError`` if ``config_hash``
    or ``caus_schema`` mismatches.
    """

    def __init__(
        self,
        out_dir: Union[str, Path],
        tag: str,
        config: ExperimentConfig,
        caus_schema: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.tag = str(tag)
        self.config = config
        self.config_dict = config.to_dict()
        self.config_hash = config.config_hash()
        self.caus_schema = dict(caus_schema) if caus_schema is not None else None

    @property
    def last_path(self) -> Path:
        return self.out_dir / f"{self.tag}_last.pt"

    @property
    def best_path(self) -> Path:
        return self.out_dir / f"{self.tag}_best.pt"

    @property
    def resume_path(self) -> Path:
        return self.out_dir / f"{self.tag}_resume.pt"

    def save(
        self,
        path: Union[str, Path],
        *,
        model: nn.Module,
        raw_model: Optional[nn.Module] = None,
        pos_bias: Optional[nn.Module] = None,
        optimizer: Optional[Any] = None,
        step: int,
        best: float,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Atomically save checkpoint via sibling temp file + ``os.replace``."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "model": model.state_dict(),
            "raw": (raw_model if raw_model is not None else model).state_dict(),
            "pos_bias": pos_bias.state_dict() if pos_bias is not None else None,
            "opt": optimizer.state_dict() if optimizer is not None else None,
            "step": int(step),
            "best": float(best),
            "config_dict": self.config_dict,
            "config_hash": self.config_hash,
            "caus_schema": self.caus_schema,
            "version": CHECKPOINT_VERSION,
        }
        if extra is not None:
            payload["extra"] = dict(extra)

        tmp = dst.parent / f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp"
        try:
            torch.save(payload, tmp)
            os.replace(tmp, dst)
        except BaseException:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            raise
        return dst

    def load(
        self,
        path: Union[str, Path],
        *,
        model: Optional[nn.Module] = None,
        raw_model: Optional[nn.Module] = None,
        pos_bias: Optional[nn.Module] = None,
        optimizer: Optional[Any] = None,
        verify_config_hash: bool = True,
        verify_caus_schema: bool = True,
        map_location: Union[str, torch.device] = "cpu",
    ) -> Dict[str, Any]:
        """Load and strictly verify checkpoint config_hash and caus_schema before restoring state."""
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {src}")

        ckpt = torch.load(src, map_location=map_location, weights_only=False)
        if not isinstance(ckpt, Mapping):
            raise ContractViolationError(
                f"[CKPT] Invalid checkpoint payload type={type(ckpt).__name__} in {src}"
            )

        if verify_config_hash:
            ckpt_hash = ckpt.get("config_hash")
            if ckpt_hash != self.config_hash:
                raise ContractViolationError(
                    f"[CKPT] Refusing to resume {src}: config_hash mismatch "
                    f"(ckpt={ckpt_hash!r} != current={self.config_hash!r})"
                )

        if verify_caus_schema:
            ckpt_schema = ckpt.get("caus_schema")
            cur_fp = _canonical_schema_fingerprint(self.caus_schema)
            ckpt_fp = _canonical_schema_fingerprint(ckpt_schema)
            if cur_fp != ckpt_fp:
                raise ContractViolationError(
                    f"[CKPT] Refusing to resume {src}: caus_schema mismatch "
                    f"(ckpt_fp={ckpt_fp!r} != current_fp={cur_fp!r})"
                )

        if model is not None and ckpt.get("model") is not None:
            model.load_state_dict(ckpt["model"], strict=True)
        if raw_model is not None and ckpt.get("raw") is not None:
            raw_model.load_state_dict(ckpt["raw"], strict=True)
        if pos_bias is not None and ckpt.get("pos_bias") is not None:
            pos_bias.load_state_dict(ckpt["pos_bias"], strict=True)
        if optimizer is not None and ckpt.get("opt") is not None:
            optimizer.load_state_dict(ckpt["opt"])

        return dict(ckpt)


__all__ = [
    "CHECKPOINT_VERSION",
    "Step0ContractGuard",
    "CollapseWatchdog",
    "GradientAndLogitGuard",
    "SafeCheckpointer",
]
