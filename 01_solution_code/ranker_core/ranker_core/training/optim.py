"""Optimizers (AdamW and Muon+WSD composite) and LR/cooldown schedulers."""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..core.config import OptimConfig
from ..core.types import SchemaError


def _newton_schulz_orthogonalize(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    coeffs: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalization of a 2D gradient matrix."""
    if grad.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D tensor, got shape={tuple(grad.shape)}")
    a, b, c = coeffs
    x = grad.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        b_mat = b * gram + c * (gram @ gram)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(dtype=grad.dtype)


class _FallbackMuonOptimizer(torch.optim.Optimizer):
    """Built-in Newton-Schulz Muon optimizer fallback for 2D hidden Linear weights."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.02,
        nesterov: bool = True,
        ns_steps: int = 5,
        eps: float = 1e-7,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            eps=float(eps),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            mom = float(group["momentum"])
            wd = float(group["weight_decay"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.is_sparse:
                    raise RuntimeError("Muon optimizer does not support sparse gradients")
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(mom).add_(g)
                upd = g.add(buf, alpha=mom) if nesterov else buf
                orth = _newton_schulz_orthogonalize(upd, steps=ns_steps, eps=eps)
                # Standard Muon aspect-ratio RMS scaling.
                aspect = math.sqrt(max(1.0, float(p.shape[0]) / float(max(p.shape[1], 1))))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * aspect)
        return loss


def _should_decay(name: str, param: torch.Tensor) -> bool:
    if param.ndim < 2:
        return False
    low = name.lower()
    if "bias" in low or "emb" in low or "norm" in low or "bn" in low or "ln" in low:
        return False
    return True


def _is_new_block(name: str, new_blocks: Sequence[str]) -> bool:
    if not new_blocks:
        return False
    parts = name.split(".")
    nb_set = set(new_blocks)
    return any(part in nb_set for part in parts)


def _collect_embedding_and_norm_param_ids(module: nn.Module) -> set[int]:
    excluded: set[int] = set()
    for sub in module.modules():
        if isinstance(
            sub,
            (
                nn.Embedding,
                nn.EmbeddingBag,
                nn.LayerNorm,
                nn.BatchNorm1d,
                nn.BatchNorm2d,
                nn.GroupNorm,
            ),
        ):
            for p in sub.parameters(recurse=False):
                excluded.add(id(p))
    return excluded


def _is_muon_eligible(
    name: str,
    param: torch.Tensor,
    *,
    is_pos_bias: bool,
    excluded_ids: set[int],
) -> bool:
    """Return True iff ``param`` is a 2D hidden Linear matrix suitable for Muon.

    Excludes:
      - All ``PosBias`` parameters.
      - Embeddings, norms, and 1D/bias parameters.
      - Matrices with ``min(shape) <= 1``.
      - 1-2 row output / auxiliary projection heads (``shape[0] <= 2`` on head/out/aux).
    """
    if is_pos_bias or not param.requires_grad:
        return False
    if id(param) in excluded_ids:
        return False
    if param.ndim != 2:
        return False
    if min(param.shape) <= 1:
        return False
    low = name.lower()
    if "emb" in low or "norm" in low or "bias" in low:
        return False
    if param.shape[0] <= 2 and any(tok in low for tok in ("out", "head", "aux", "score", "logit")):
        return False
    return True


class MuonWSDCompositeOptimizer:
    """Composite Muon (2D hidden matrices) + AdamW (remaining params) optimizer.

    Uses ``torch.optim.Muon`` when available (PyTorch 2.9+) and cleanly falls back to
    ``_FallbackMuonOptimizer`` (Newton-Schulz orthogonalization) otherwise. Supports
    full ``state_dict()`` / ``load_state_dict()`` round-tripping and unified
    ``param_groups`` for ``LRScheduler``.
    """

    def __init__(
        self,
        muon_groups: List[Dict[str, Any]],
        adamw_groups: List[Dict[str, Any]],
        *,
        lr: float,
        wd: float,
        muon_mom: float = 0.95,
        betas: Tuple[float, float] = (0.9, 0.98),
        use_torch_muon: bool = True,
    ) -> None:
        self.lr = float(lr)
        self.wd = float(wd)
        self.muon_mom = float(muon_mom)
        self.betas = betas

        self.muon_opt: Optional[torch.optim.Optimizer] = None
        self.adamw_opt: Optional[torch.optim.Optimizer] = None

        non_empty_muon = [g for g in muon_groups if g.get("params")]
        non_empty_adamw = [g for g in adamw_groups if g.get("params")]

        if non_empty_muon:
            has_torch_muon = hasattr(torch.optim, "Muon")
            if use_torch_muon and has_torch_muon:
                muon_kw: Dict[str, Any] = {
                    "lr": self.lr,
                    "weight_decay": self.wd,
                    "momentum": self.muon_mom,
                    "nesterov": True,
                }
                try:
                    sig = inspect.signature(torch.optim.Muon.__init__)
                    if "adjust_lr_fn" in sig.parameters:
                        muon_kw["adjust_lr_fn"] = "match_rms_adamw"
                except (TypeError, ValueError):
                    pass
                self.muon_opt = torch.optim.Muon(non_empty_muon, **muon_kw)
                self.muon_backend = "torch.optim.Muon"
            else:
                self.muon_opt = _FallbackMuonOptimizer(
                    non_empty_muon,
                    lr=self.lr,
                    momentum=self.muon_mom,
                    weight_decay=self.wd,
                    nesterov=True,
                )
                self.muon_backend = "fallback_newton_schulz"
        else:
            self.muon_backend = "none"

        if non_empty_adamw:
            all_cuda = all(
                p.is_cuda and p.is_floating_point()
                for g in non_empty_adamw
                for p in g["params"]
            )
            self.adamw_opt = torch.optim.AdamW(
                non_empty_adamw,
                lr=self.lr,
                betas=self.betas,
                fused=all_cuda,
            )

    @property
    def param_groups(self) -> List[Dict[str, Any]]:
        groups: List[Dict[str, Any]] = []
        if self.muon_opt is not None:
            groups.extend(self.muon_opt.param_groups)
        if self.adamw_opt is not None:
            groups.extend(self.adamw_opt.param_groups)
        return groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.muon_opt is not None:
            self.muon_opt.zero_grad(set_to_none=set_to_none)
        if self.adamw_opt is not None:
            self.adamw_opt.zero_grad(set_to_none=set_to_none)

    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self.muon_opt is not None:
            self.muon_opt.step()
        if self.adamw_opt is not None:
            self.adamw_opt.step()
        return loss

    def state_dict(self) -> Dict[str, Any]:
        return {
            "type": "MuonWSDCompositeOptimizer",
            "muon_backend": self.muon_backend,
            "muon": self.muon_opt.state_dict() if self.muon_opt is not None else None,
            "adamw": self.adamw_opt.state_dict() if self.adamw_opt is not None else None,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if state_dict.get("type") != "MuonWSDCompositeOptimizer":
            raise ValueError(
                f"Incompatible optimizer state_dict type={state_dict.get('type')!r} "
                "for MuonWSDCompositeOptimizer"
            )
        if self.muon_opt is not None and state_dict.get("muon") is not None:
            self.muon_opt.load_state_dict(state_dict["muon"])
        if self.adamw_opt is not None and state_dict.get("adamw") is not None:
            self.adamw_opt.load_state_dict(state_dict["adamw"])


def build_optimizer(
    model: nn.Module,
    pos_bias: Optional[nn.Module],
    cfg: OptimConfig,
    *,
    betas: Tuple[float, float] = (0.9, 0.98),
    use_torch_muon: bool = True,
) -> Any:
    """Build ``AdamW`` or ``MuonWSDCompositeOptimizer`` from ``OptimConfig``.

    Excludes embeddings, biases, and norms from weight decay, separates trunk vs
    ``new_blocks`` LR scales when ``lr_trunk > 0`` or ``freeze_steps > 0``, and
    excludes ``PosBias`` and 1-2 row output heads from Muon orthogonalization.
    """
    excluded_ids = _collect_embedding_and_norm_param_ids(model)
    if pos_bias is not None:
        excluded_ids.update(_collect_embedding_and_norm_param_ids(pos_bias))

    named_entries: List[Tuple[str, torch.Tensor, bool]] = []
    seen_ids: set[int] = set()
    for n, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen_ids:
            continue
        seen_ids.add(id(p))
        named_entries.append((n, p, False))
    if pos_bias is not None:
        for n, p in pos_bias.named_parameters():
            if not p.requires_grad or id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            named_entries.append((f"pos_bias.{n}", p, True))

    trunk_scale = (cfg.lr_trunk / cfg.lr) if cfg.lr_trunk > 0.0 else 1.0
    split_new = (cfg.lr_trunk > 0.0) or (cfg.freeze_steps > 0)

    def _scale_for(name: str, is_pb: bool) -> float:
        if not split_new:
            return 1.0
        if is_pb or _is_new_block(name, cfg.new_blocks):
            return 1.0
        return trunk_scale

    if cfg.kind == "adamw":
        buckets: Dict[Tuple[bool, float], List[torch.Tensor]] = {}
        for name, param, is_pb in named_entries:
            dec = _should_decay(name, param) and (id(param) not in excluded_ids)
            sc = _scale_for(name, is_pb)
            buckets.setdefault((dec, sc), []).append(param)

        groups = [
            {
                "params": params,
                "lr": cfg.lr * sc,
                "base_lr": cfg.lr,
                "scale": sc,
                "weight_decay": cfg.wd if dec else 0.0,
            }
            for (dec, sc), params in buckets.items()
            if params
        ]
        all_cuda = bool(groups) and all(
            p.is_cuda and p.is_floating_point() for g in groups for p in g["params"]
        )
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=betas, fused=all_cuda)

    if cfg.kind in ("muon_wsd", "muon"):
        muon_buckets: Dict[float, List[torch.Tensor]] = {}
        adamw_buckets: Dict[Tuple[bool, float], List[torch.Tensor]] = {}
        for name, param, is_pb in named_entries:
            sc = _scale_for(name, is_pb)
            if _is_muon_eligible(name, param, is_pos_bias=is_pb, excluded_ids=excluded_ids):
                muon_buckets.setdefault(sc, []).append(param)
            else:
                dec = _should_decay(name, param) and (id(param) not in excluded_ids)
                adamw_buckets.setdefault((dec, sc), []).append(param)

        muon_groups = [
            {
                "params": params,
                "lr": cfg.lr * sc,
                "base_lr": cfg.lr,
                "scale": sc,
                "weight_decay": cfg.wd,
            }
            for sc, params in muon_buckets.items()
            if params
        ]
        adamw_groups = [
            {
                "params": params,
                "lr": cfg.lr * sc,
                "base_lr": cfg.lr,
                "scale": sc,
                "weight_decay": cfg.wd if dec else 0.0,
            }
            for (dec, sc), params in adamw_buckets.items()
            if params
        ]
        return MuonWSDCompositeOptimizer(
            muon_groups=muon_groups,
            adamw_groups=adamw_groups,
            lr=cfg.lr,
            wd=cfg.wd,
            muon_mom=cfg.muon_mom,
            betas=betas,
            use_torch_muon=use_torch_muon,
        )

    raise SchemaError(f"Unsupported optim.kind={cfg.kind!r}; expected 'adamw', 'muon', or 'muon_wsd'")


class LRScheduler:
    """Stateless step-indexed LR scheduler supporting ``cosine``, ``wsd``, and ``constant``.

    WSD schedule:
      1. Linear warmup for ``step < warm``.
      2. Constant plateau at ``1.0`` until ``cooldown_start = int(round(total_steps * (1 - wsd_cd_frac)))``.
      3. ``1 - sqrt(progress)`` cooldown down to ``wsd_floor``.
    """

    def __init__(self, cfg: OptimConfig, total_steps: int) -> None:
        if total_steps < 1:
            raise SchemaError(f"total_steps must be >= 1, got {total_steps}")
        self.cfg = cfg
        self.total_steps = int(total_steps)
        self.warm = int(cfg.warm)
        self.sched = str(cfg.sched)
        self.wsd_floor = float(cfg.wsd_floor)
        self.cosine_floor = 0.02

        if self.sched == "wsd":
            cd_steps = max(1, int(round(self.total_steps * float(cfg.wsd_cd_frac))))
            self.cooldown_start = max(self.warm, self.total_steps - cd_steps)
            self.cooldown_steps = max(1, self.total_steps - self.cooldown_start)
        else:
            self.cooldown_start = self.total_steps
            self.cooldown_steps = 1

    def in_cooldown(self, step: int) -> bool:
        """Return True iff ``sched == 'wsd'`` and ``step`` is in the cooldown phase."""
        return self.sched == "wsd" and int(step) >= self.cooldown_start

    def cooldown_progress(self, step: int) -> float:
        """Return cooldown progress in ``[0.0, 1.0]`` (0.0 before cooldown)."""
        if not self.in_cooldown(step):
            return 0.0
        prog = float(int(step) - self.cooldown_start) / float(self.cooldown_steps)
        return max(0.0, min(1.0, prog))

    def lr_mult(self, step: int) -> float:
        """Compute scalar LR multiplier in ``(0, 1]`` for ``step``."""
        s = max(0, int(step))
        warm_mult = min(1.0, float(s + 1) / float(self.warm)) if self.warm > 0 else 1.0

        if self.sched == "constant":
            return warm_mult

        if self.sched == "cosine":
            prog = min(float(s) / float(self.total_steps), 1.0)
            cos_mult = 0.5 * (1.0 + math.cos(math.pi * prog)) * (1.0 - self.cosine_floor) + self.cosine_floor
            return warm_mult * cos_mult

        if self.sched == "wsd":
            if s < self.warm:
                return warm_mult
            if s < self.cooldown_start:
                return 1.0
            prog = self.cooldown_progress(s)
            decay = 1.0 - math.sqrt(prog)
            return self.wsd_floor + (1.0 - self.wsd_floor) * decay

        raise SchemaError(f"Unsupported schedule={self.sched!r}")

    def get_lr(self, step: int) -> float:
        """Return effective base LR at ``step``."""
        return float(self.cfg.lr) * self.lr_mult(step)

    def cooldown_aux_weight(self, step: int, aux_start: float, aux_end: float) -> float:
        """Interpolate auxiliary position loss weight during WSD cooldown.

        Returns ``aux_start`` outside cooldown, and smoothly decays to ``aux_end``
        using ``1 - sqrt(progress)`` during WSD cooldown.
        """
        a0 = float(aux_start)
        a1 = float(aux_end)
        if not self.in_cooldown(step):
            return a0
        prog = self.cooldown_progress(step)
        decay = 1.0 - math.sqrt(prog)
        return a1 + (a0 - a1) * decay

    def step_optimizer(self, optimizer: Any, step: int) -> float:
        """Apply LR multiplier at ``step`` to all param groups of ``optimizer``."""
        mult = self.lr_mult(step)
        for pg in optimizer.param_groups:
            base = float(pg.get("base_lr", self.cfg.lr))
            scale = float(pg.get("scale", 1.0))
            pg["lr"] = base * scale * mult
        return float(self.cfg.lr) * mult


__all__ = [
    "MuonWSDCompositeOptimizer",
    "build_optimizer",
    "LRScheduler",
]
