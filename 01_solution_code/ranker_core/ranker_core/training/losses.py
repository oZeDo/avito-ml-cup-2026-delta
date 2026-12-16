"""Strictly FP32 ranking losses, smooth NDCG surrogates, distillation, and composition.

All loss computations disable mixed-precision autocast internally and cast logits
to ``torch.float32`` so ranking gradients, tie-sensitive sorts (``stable=True``),
and exposure-bias separation remain numerically exact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.config import LossConfig
from ..core.registry import LOSSES
from ..core.types import SchemaError


def _fp32_autocast_ctx(tensor: torch.Tensor):
    device_type = "cuda" if tensor.is_cuda else "cpu"
    return torch.autocast(device_type=device_type, enabled=False)


def _idcg_binary(y_f32: torch.Tensor, max_m: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return exact binary ``(idcg, has_pos)`` for per-feed targets ``[B, M]``."""
    k = y_f32.sum(dim=1).round().long()
    has_pos = k > 0
    if max_m <= 0:
        return torch.ones_like(k, dtype=torch.float32), has_pos
    disc = 1.0 / torch.log2(
        torch.arange(2, max_m + 2, device=y_f32.device, dtype=torch.float32)
    )
    cdisc = torch.cat([torch.zeros(1, device=y_f32.device, dtype=torch.float32), disc.cumsum(0)])
    k_idx = k.clamp(min=0, max=max_m)
    idcg = cdisc[k_idx].clamp(min=1e-6)
    return idcg, has_pos


def neg_weights(batch: Mapping[str, torch.Tensor], w_below: float = 1.0) -> torch.Tensor:
    """Compute per-candidate negative weights ``[B, M]`` in FP32.

    Valid negatives above or at the deepest click receive weight ``1.0``; negatives
    strictly below the deepest click receive ``w_below`` when ``pos`` is present.
    Positives and padded slots receive ``0.0``.
    """
    y = batch["y"].float()
    cm = batch["cm"].bool()
    w = (cm & (y < 0.5)).float()
    if w_below != 1.0 and "pos" in batch:
        pos = batch["pos"]
        pmax = torch.where(y > 0.5, pos, torch.full_like(pos, -1)).max(dim=1, keepdim=True).values
        below = pos > pmax
        w = w * torch.where(below, torch.full_like(w, float(w_below)), torch.ones_like(w))
    return w


@LOSSES.register("idcg_ce", overwrite=True)
def idcg_ce(
    z: torch.Tensor,
    y: torch.Tensor,
    cm: torch.Tensor,
    wneg: Optional[torch.Tensor] = None,
    *,
    idcg_norm: float = 1.133,
) -> torch.Tensor:
    """Bayes-optimal binary NDCG listwise softmax CE (strictly FP32).

    Computes ``-(log_softmax(z) * y).sum(1) / IDCG(K) / idcg_norm`` per feed.
    Feeds with zero positives return ``0.0``.
    """
    del wneg  # Unused by full-feed softmax CE; accepted for uniform registry signature.
    with _fp32_autocast_ctx(z):
        zf = z.float()
        cm_b = cm.bool()
        yf = y.float() * cm_b.float()
        _, m = zf.shape
        if m == 0:
            return (zf * 0.0).sum(dim=1)
        idcg, has_pos = _idcg_binary(yf, m)
        lp = F.log_softmax(zf.masked_fill(~cm_b, -1e4), dim=1)
        scale = max(float(idcg_norm), 1e-6)
        loss = -(lp * yf).sum(dim=1) / idcg / scale
        return loss * has_pos.float()


@LOSSES.register("ce", overwrite=True)
def ce(
    z: torch.Tensor,
    y: torch.Tensor,
    cm: torch.Tensor,
    wneg: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Standard listwise softmax cross-entropy averaged over positives per feed (FP32)."""
    del wneg
    with _fp32_autocast_ctx(z):
        zf = z.float()
        cm_b = cm.bool()
        yf = y.float() * cm_b.float()
        if zf.shape[1] == 0:
            return (zf * 0.0).sum(dim=1)
        npos = yf.sum(dim=1)
        has_pos = (npos > 0.5).float()
        lp = F.log_softmax(zf.masked_fill(~cm_b, -1e4), dim=1)
        return (-(lp * yf).sum(dim=1) / npos.clamp(min=1.0)) * has_pos


@LOSSES.register("mce", overwrite=True)
def mce(
    z: torch.Tensor,
    y: torch.Tensor,
    cm: torch.Tensor,
    wneg: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Masked-negative listwise cross-entropy (each positive vs weighted negatives, FP32)."""
    with _fp32_autocast_ctx(z):
        zf = z.float()
        cm_b = cm.bool()
        yf = y.float() * cm_b.float()
        if zf.shape[1] == 0:
            return (zf * 0.0).sum(dim=1)
        if wneg is None:
            wn = (cm_b & (yf < 0.5)).float()
        else:
            wn = wneg.float() * cm_b.float()
        npos = yf.sum(dim=1)
        has_pos = (npos > 0.5).float()
        zn = torch.where(
            wn > 0.0,
            zf + torch.log(wn.clamp(min=1e-12)),
            torch.full_like(zf, -1e4),
        )
        den = torch.logaddexp(zf, torch.logsumexp(zn, dim=1, keepdim=True))
        return (((den - zf) * yf).sum(dim=1) / npos.clamp(min=1.0)) * has_pos


_VALID_SMOOTH_MODES = ("l2top", "normlam", "l2pp", "approx")
_VALID_RANK_MODES = ("s", "z", "r", "y", "detached")


@LOSSES.register("smooth_ndcg", overwrite=True)
class SmoothNDCGLoss(nn.Module):
    """Strictly FP32, stable-sorted Top-Rank NDCG surrogate loss.

    Computes pair weights using bias-free serving ranks ``s`` (when ``rank_mode="s"``)
    to prevent exposure / PBE rank hijacking, while computing pairwise logit margins
    ``dz`` on exposure-adjusted logits ``z`` so gradients remain calibrated to clicks.

    Supported modes:
      - ``"l2top"``: Top-rank focused LambdaLoss2 surrogate weighted by ``(1/log2(r_min+2))^gamma``.
      - ``"normlam"``: Feed-length normalized LambdaLoss (`dG / (M/10)^m_pow`).
      - ``"l2pp"``: Hybrid ``l2top + mu * normlam(0.75)`` surrogate.
      - ``"approx"``: Smooth sigmoid ApproxNDCG on ``z``.
    """

    def __init__(
        self,
        mode: str = "l2top",
        gamma: float = 1.0,
        tau: float = 1.0,
        m_pow: float = 0.5,
        mu: float = 0.3,
        rank_mode: str = "s",
    ) -> None:
        super().__init__()
        if mode not in _VALID_SMOOTH_MODES:
            raise SchemaError(
                f"Unknown SmoothNDCGLoss mode={mode!r}; expected one of {_VALID_SMOOTH_MODES}"
            )
        if rank_mode not in _VALID_RANK_MODES:
            raise SchemaError(
                f"Unknown SmoothNDCGLoss rank_mode={rank_mode!r}; expected one of {_VALID_RANK_MODES}"
            )
        self.mode = str(mode)
        self.gamma = float(gamma)
        self.tau = max(float(tau), 1e-3)
        self.m_pow = float(m_pow)
        self.mu = float(mu)
        self.rank_mode = str(rank_mode)

    def forward(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        cm: torch.Tensor,
        wneg: Optional[torch.Tensor] = None,
        s: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        with _fp32_autocast_ctx(z):
            zf = z.float()
            cm_b = cm.bool()
            yf = y.float() * cm_b.float()
            wn = (cm_b & (yf < 0.5)).float() if wneg is None else (wneg.float() * cm_b.float())
            b, m = zf.shape
            if m <= 1:
                return (zf * 0.0).sum(dim=1)

            idcg, has_pos = _idcg_binary(yf, m)
            tau = self.tau

            if self.mode == "approx":
                diff = ((zf[:, None, :] - zf[:, :, None]) / tau).clamp(-30.0, 30.0)
                eye = torch.eye(m, dtype=torch.bool, device=zf.device)[None]
                valid_j = cm_b[:, None, :] & ~eye
                r_hat = (torch.sigmoid(diff) * valid_j.float()).sum(dim=2)
                approx_dcg = (yf * (1.0 / torch.log2(r_hat + 2.0))).sum(dim=1)
                loss = (1.0 - approx_dcg / idcg).clamp(min=0.0) * has_pos.float()
                return loss

            with torch.no_grad():
                if self.rank_mode in ("s", "r") and s is not None:
                    rk_src = s.float()
                elif self.rank_mode == "y":
                    rk_src = yf
                else:
                    # "z", "detached", or fallback when s is None
                    rk_src = zf.detach()

                # stable=True guarantees deterministic batch-size invariance on ties.
                rank = (
                    rk_src.masked_fill(~cm_b, -1e9)
                    .argsort(dim=1, descending=True, stable=True)
                    .argsort(dim=1, stable=True)
                    .float()
                )

                if self.mode == "l2top":
                    dr = (rank[:, :, None] - rank[:, None, :]).abs().clamp(min=1.0)
                    rho = (1.0 / torch.log2(dr + 1.0) - 1.0 / torch.log2(dr + 2.0)).clamp(min=0.0)
                    if self.gamma > 0.0:
                        rmin = torch.minimum(rank[:, :, None], rank[:, None, :])
                        rho = rho * (1.0 / torch.log2(rmin + 2.0)).pow(self.gamma)
                    w_sym = rho
                elif self.mode == "normlam":
                    g_disc = 1.0 / torch.log2(rank + 2.0)
                    dg = (g_disc[:, :, None] - g_disc[:, None, :]).abs()
                    m_cnt = cm_b.sum(dim=1).float().clamp(min=2.0)[:, None, None]
                    w_sym = dg / (m_cnt / 10.0).pow(self.m_pow)
                elif self.mode == "l2pp":
                    dr = (rank[:, :, None] - rank[:, None, :]).abs().clamp(min=1.0)
                    rho = (1.0 / torch.log2(dr + 1.0) - 1.0 / torch.log2(dr + 2.0)).clamp(min=0.0)
                    if self.gamma > 0.0:
                        rmin = torch.minimum(rank[:, :, None], rank[:, None, :])
                        rho = rho * (1.0 / torch.log2(rmin + 2.0)).pow(self.gamma)
                    g_disc = 1.0 / torch.log2(rank + 2.0)
                    dg = (g_disc[:, :, None] - g_disc[:, None, :]).abs()
                    m_cnt = cm_b.sum(dim=1).float().clamp(min=2.0)[:, None, None]
                    w_sym = rho + self.mu * dg / (m_cnt / 10.0).pow(0.75)
                else:
                    raise SchemaError(f"Unsupported SmoothNDCGLoss mode={self.mode!r}")

                pair_w = yf[:, :, None] * wn[:, None, :] * w_sym

            dz = ((zf[:, :, None] - zf[:, None, :]) / tau).clamp(-40.0, 40.0)
            l_pair = (pair_w * F.softplus(-dz) * tau).sum(dim=(1, 2)) / idcg
            return l_pair * has_pos.float()


# Register mode aliases in LOSSES for convenient registry creation.
for _mode_name in _VALID_SMOOTH_MODES:
    LOSSES.register(
        _mode_name,
        lambda _m=_mode_name, **kw: SmoothNDCGLoss(mode=_m, **kw),
        overwrite=True,
    )


@LOSSES.register("aux_pos_masked", overwrite=True)
def aux_pos_loss_masked(
    r: torch.Tensor,
    pos: torch.Tensor,
    cm: torch.Tensor,
    keep: torch.Tensor,
    taus: Sequence[float] = (5.0, 30.0),
) -> torch.Tensor:
    """Masked ListNet production-position distillation loss (strictly FP32).

    Evaluated only on feeds where ``keep`` is True (ordered feeds; randomized feeds
    have noise positions and are masked out).
    """
    with _fp32_autocast_ctx(r):
        rf = r.float()
        cm_b = cm.bool()
        keep_f = keep.bool().float()
        if rf.shape[1] == 0 or len(taus) == 0:
            return (rf * 0.0).sum()
        big = torch.where(cm_b, pos.float(), torch.full_like(pos, 10000.0, dtype=torch.float32))
        rank = (
            big.argsort(dim=1, stable=True)
            .argsort(dim=1, stable=True)
            .float()
        )
        loss_feed = torch.zeros(rf.shape[0], device=rf.device, dtype=torch.float32)
        for k, tau in enumerate(taus):
            tgt = torch.softmax((-rank / float(tau)).masked_fill(~cm_b, -1e4), dim=1)
            lp = F.log_softmax(rf[..., k].masked_fill(~cm_b, -1e4), dim=1)
            loss_feed = loss_feed - (tgt * lp).sum(dim=1)
        denom = keep_f.sum().clamp(min=1.0)
        return ((loss_feed * keep_f).sum() / denom) / float(len(taus))


@LOSSES.register("aux_pos_x", overwrite=True)
def aux_pos_loss_x(
    r: torch.Tensor,
    pos: torch.Tensor,
    cm: torch.Tensor,
    keep: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Extended 5-head production-rank auxiliary loss (strictly FP32).

    Heads:
      - 0, 1: near ListNet (tau=5, 30)
      - 2: far ListNet (tau=100)
      - 3: reversed ListNet (deepest positions, tau=50)
      - 4: Huber regression of ``log1p(pos) / log1p(300)`` (delta=0.2)
    """
    with _fp32_autocast_ctx(r):
        rf = r.float()
        cm_b = cm.bool()
        if rf.shape[1] == 0:
            return (rf * 0.0).sum()
        keep_b = torch.ones(rf.shape[0], dtype=torch.bool, device=rf.device) if keep is None else keep.bool()
        keep_f = keep_b.float()
        keep_denom = keep_f.sum().clamp(min=1.0)

        big = torch.where(cm_b, pos.float(), torch.full_like(pos, 10000.0, dtype=torch.float32))
        rank = big.argsort(dim=1, stable=True).argsort(dim=1, stable=True).float()
        n = cm_b.sum(dim=1, keepdim=True).float()

        def _listnet(k: int, logit: torch.Tensor) -> torch.Tensor:
            tgt = torch.softmax(logit.masked_fill(~cm_b, -1e4), dim=1)
            lp = F.log_softmax(rf[..., k].masked_fill(~cm_b, -1e4), dim=1)
            per_feed = -(tgt * lp).sum(dim=1)
            return (per_feed * keep_f).sum() / keep_denom

        near = 0.5 * (_listnet(0, -rank / 5.0) + _listnet(1, -rank / 30.0))
        far = 0.5 * (_listnet(2, -rank / 100.0) + _listnet(3, (rank - n) / 50.0))
        tgt = torch.log1p(pos.clamp(min=0).float()) / math.log1p(300.0)
        cm_keep = cm_b & keep_b[:, None]
        hub_num = (F.huber_loss(rf[..., 4], tgt, reduction="none", delta=0.2) * cm_keep.float()).sum()
        hub = hub_num / cm_keep.float().sum().clamp(min=1.0)
        return near + 0.5 * far + 5.0 * hub


@LOSSES.register("bias_free_distill", overwrite=True)
def bias_free_distill_loss(
    s: torch.Tensor,
    tz: torch.Tensor,
    cm: torch.Tensor,
    temp: float = 1.0,
    *,
    clip_tz: float = 0.0,
    return_mask: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """FP32 additive KL distillation directly on bias-free serving scores ``s``.

    Computes ``T^2 * KL(softmax(center(tz) / T) || softmax(s / T))`` per feed ``[B]``.
    Because it depends strictly on ``s`` (never on ``z = s + pos_bias``), it injects
    exact zero gradient into ``PosBias`` and avoids position-bias crushing.
    """
    with _fp32_autocast_ctx(s):
        sf = s.float()
        tzf = tz.float()
        cm_b = cm.bool()
        cm_f = cm_b.float()
        t_val = max(float(temp), 1e-4)

        has_teacher = (torch.isfinite(tzf) | ~cm_b).all(dim=1) & (cm_b.sum(dim=1) >= 2)
        tz_clean = torch.where(cm_b & torch.isfinite(tzf), tzf, torch.zeros_like(tzf))
        cnt = cm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        tz_mean = (tz_clean * cm_f).sum(dim=1, keepdim=True) / cnt
        tz_centered = (tz_clean - tz_mean) * cm_f
        if clip_tz > 0.0:
            tz_centered = tz_centered.clamp(-float(clip_tz), float(clip_tz))

        t_logits = (tz_centered / t_val).masked_fill(~cm_b, -1e4)
        s_logits = (sf / t_val).masked_fill(~cm_b, -1e4)
        p_t = torch.softmax(t_logits, dim=1)
        log_p_t = F.log_softmax(t_logits, dim=1)
        log_p_s = F.log_softmax(s_logits, dim=1)

        kl = (p_t * (log_p_t - log_p_s) * cm_f).sum(dim=1).clamp(min=0.0) * (t_val * t_val)
        kl = kl * has_teacher.float()
        if return_mask:
            return kl, has_teacher
        return kl


@dataclass
class LossOutput:
    """Structured loss output carrying differentiable total and detached component metrics."""

    total: torch.Tensor
    primary: torch.Tensor
    ndcg: torch.Tensor
    distill: torch.Tensor
    aux: torch.Tensor
    extra: torch.Tensor
    pos_bias_reg: torch.Tensor
    metrics: Dict[str, float] = field(default_factory=dict)
    z_loss: Optional[torch.Tensor] = None

    def materialize_metrics(self) -> Dict[str, float]:
        """Convert detached scalar tensors to Python floats (cached into ``self.metrics``)."""
        if self.metrics:
            return dict(self.metrics)
        m: Dict[str, float] = {
            "loss": float(self.total.detach().item()),
            "primary": float(self.primary.detach().item()),
            "ndcg": float(self.ndcg.detach().item()),
            "distill": float(self.distill.detach().item()),
            "aux": float(self.aux.detach().item()),
            "extra": float(self.extra.detach().item()),
            "pos_bias_reg": float(self.pos_bias_reg.detach().item()),
        }
        if self.z_loss is not None:
            m["z_loss"] = float(self.z_loss.detach().item())
        self.metrics = m
        return dict(m)


_POS_BIAS_CALL_MODE_CACHE: Dict[Any, str] = {}


def _resolve_pos_bias_call_mode(pos_bias: Any) -> str:
    target = pos_bias.forward if isinstance(pos_bias, nn.Module) else pos_bias
    cache_key = getattr(target, "__func__", target)
    try:
        cached = _POS_BIAS_CALL_MODE_CACHE.get(cache_key)
        if cached is not None:
            return cached
    except TypeError:
        cache_key = None

    mode = "batch"
    try:
        sig = inspect.signature(target)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        param_names = list(params.keys())
        if param_names and param_names[0] == "pos":
            mode = "pos"
        elif "h_cand" in params or has_varkw:
            mode = "h_cand"
        elif "h" in params:
            mode = "h"
    except (TypeError, ValueError):
        mode = "batch"

    if cache_key is not None:
        _POS_BIAS_CALL_MODE_CACHE[cache_key] = mode
    return mode


def _call_pos_bias(
    pos_bias: nn.Module,
    batch: Mapping[str, torch.Tensor],
    h_cand: Optional[torch.Tensor] = None,
) -> Any:
    """Invoke ``pos_bias`` passing ``h_cand`` (or ``h``) whenever its signature accepts it."""
    mode = _resolve_pos_bias_call_mode(pos_bias)
    if mode == "pos" and "pos" in batch:
        return pos_bias(batch["pos"])
    if mode == "h_cand":
        return pos_bias(batch, h_cand=h_cand)
    if mode == "h":
        return pos_bias(batch, h=h_cand)
    return pos_bias(batch)


class CompositeLoss(nn.Module):
    """Composable FP32 training objective matching ``LossConfig``.

    Combines:
      1. Primary listwise loss (``idcg_ce``, ``ce``, ``mce``, or registered custom loss).
      2. Optional SmoothNDCG loss (`lam * SmoothNDCGLoss(z, y, cm, wneg, s=s)`).
      3. Optional bias-free additive distillation (`distill_w * bias_free_distill_loss(s, tz, cm, T)`).
      4. Train-only feed weights: ``rf_w`` (randomized-feed emphasis), ``recency_alpha``
         (exponential day recency), and ``feedw`` equal-feed batch normalization.
      5. Optional masked/extended production-position auxiliary loss.
      6. Model ``extra_losses`` (e.g. ``beh_impute`` or plugin losses) and ``pos_bias.reg_loss()``.
    """

    def __init__(self, cfg: LossConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if not LOSSES.contains(cfg.primary):
            raise SchemaError(
                f"Unknown loss.primary={cfg.primary!r}; registered losses: {LOSSES.list()}"
            )
        raw_primary = LOSSES.get(cfg.primary)
        self.primary_fn = raw_primary() if isinstance(raw_primary, type) else raw_primary
        self._primary_sig_params, self._primary_has_varkw = self._inspect_primary(self.primary_fn)
        ndcg_mode = cfg.ndcg_loss.strip().lower()
        if cfg.lam > 0.0 and ndcg_mode and ndcg_mode not in ("0", "none", "off"):
            self.ndcg_module: Optional[SmoothNDCGLoss] = SmoothNDCGLoss(
                mode=ndcg_mode,
                gamma=cfg.ndcg_gamma,
                rank_mode=cfg.ndcg_rank_mode,
            )
        else:
            self.ndcg_module = None

    @staticmethod
    def _inspect_primary(fn: Any) -> Tuple[Tuple[str, ...], bool]:
        target = fn.forward if isinstance(fn, nn.Module) else fn
        try:
            sig = inspect.signature(target)
        except (TypeError, ValueError):
            return (), False
        names = tuple(sig.parameters.keys())
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        return names, has_varkw

    def _compute_primary(
        self,
        z: torch.Tensor,
        y: torch.Tensor,
        cm: torch.Tensor,
        wneg: torch.Tensor,
        *,
        s: Optional[torch.Tensor] = None,
        pos_bias_val: Optional[torch.Tensor] = None,
        pos_bias: Optional[nn.Module] = None,
        batch: Optional[Mapping[str, torch.Tensor]] = None,
        model_out: Optional[Any] = None,
        is_train: bool = True,
    ) -> torch.Tensor:
        if self.cfg.primary == "idcg_ce":
            return idcg_ce(z, y, cm, wneg, idcg_norm=self.cfg.idcg_norm)
        opt_kw: Dict[str, Any] = {}
        avail = {
            "s": s,
            "pb": pos_bias_val,
            "pos_bias_val": pos_bias_val,
            "pos_bias": pos_bias,
            "batch": batch,
            "model_out": model_out,
            "is_train": is_train,
            "idcg_norm": self.cfg.idcg_norm,
        }
        for k, v in avail.items():
            if self._primary_has_varkw or k in self._primary_sig_params:
                opt_kw[k] = v
        # Support 3-arg plugin templates `(logits, y, cm, **kwargs)` as well as 4-arg `(z, y, cm, wneg, ...)`.
        if (
            not self._primary_has_varkw
            and len(self._primary_sig_params) == 3
            and "wneg" not in self._primary_sig_params
        ):
            return self.primary_fn(z, y, cm)
        if "wneg" in self._primary_sig_params or len(self._primary_sig_params) >= 4:
            return self.primary_fn(z, y, cm, wneg, **opt_kw)
        return self.primary_fn(z, y, cm, **opt_kw)

    def forward(
        self,
        model_out: Any,
        batch: Mapping[str, torch.Tensor],
        *,
        pos_bias: Optional[nn.Module] = None,
        is_train: bool = True,
        aux_weight: Optional[float] = None,
        b_ref: Optional[float] = None,
        day_max: Optional[float] = None,
        compute_metrics: bool = True,
    ) -> LossOutput:
        # Accept ModelOutput, (score, aux) tuple, or bare score tensor.
        extra_losses: Mapping[str, torch.Tensor] = {}
        aux_pred: Optional[torch.Tensor] = None
        h_cand: Optional[torch.Tensor] = None
        if hasattr(model_out, "score"):
            s_raw = model_out.score
            aux_pred = getattr(model_out, "aux", None)
            extra_losses = getattr(model_out, "extra_losses", None) or {}
            h_cand = getattr(model_out, "h_cand", None)
        elif isinstance(model_out, tuple):
            s_raw = model_out[0]
            aux_pred = model_out[1] if len(model_out) > 1 else None
            if len(model_out) > 2 and isinstance(model_out[2], Mapping):
                extra_losses = model_out[2]
        else:
            s_raw = model_out

        with _fp32_autocast_ctx(s_raw):
            s = s_raw.float()
            cm = batch["cm"].bool()
            y = batch["y"].float()
            bsz = s.shape[0]
            zero_scalar = torch.zeros((), device=s.device, dtype=torch.float32)

            has_pos_col = "pos" in batch
            pb_val: Optional[torch.Tensor] = None
            if is_train and pos_bias is not None and has_pos_col:
                pb_raw = _call_pos_bias(pos_bias, batch, h_cand=h_cand)
                pb_val = (
                    pb_raw.float()
                    if torch.is_tensor(pb_raw)
                    else torch.full_like(s, float(pb_raw))
                )
                z = s + pb_val
            else:
                z = s

            wneg = neg_weights(batch, self.cfg.w_below)
            l_primary = self._compute_primary(
                z,
                y,
                cm,
                wneg,
                s=s,
                pos_bias_val=pb_val,
                pos_bias=pos_bias,
                batch=batch,
                model_out=model_out,
                is_train=is_train,
            )

            if self.ndcg_module is not None and self.cfg.lam > 0.0:
                l_ndcg = self.ndcg_module(z, y, cm, wneg, s=s)
            else:
                l_ndcg = torch.zeros_like(l_primary)

            l_distill = torch.zeros_like(l_primary)
            l_list_term = self.cfg.wl * l_primary
            if is_train and self.cfg.distill_w > 0.0 and "tz" in batch:
                tz = batch["tz"]
                if self.cfg.distill_on_s:
                    # Strictly additive KL on bias-free s -> zero gradient into PosBias.
                    l_distill = bias_free_distill_loss(s, tz, cm, temp=self.cfg.distill_t)
                    l_feed = l_list_term + self.cfg.lam * l_ndcg + self.cfg.distill_w * l_distill
                else:
                    # Legacy exposure-matched KL blend on z.
                    t_val = max(float(self.cfg.distill_t), 1e-4)
                    has_t = (torch.isfinite(tz) | ~cm).all(dim=1).float()
                    pb_det = (z - s).detach()
                    tl = ((tz.float().nan_to_num(0.0) + pb_det) / t_val).masked_fill(~cm, -1e4)
                    l_d = -(
                        torch.softmax(tl, dim=1)
                        * F.log_softmax((z / t_val).masked_fill(~cm, -1e4), dim=1)
                    ).sum(dim=1) * (t_val * t_val)
                    l_distill = l_d * has_t
                    l_mix = (1.0 - self.cfg.distill_w * has_t) * l_primary + self.cfg.distill_w * l_distill
                    l_feed = self.cfg.wl * l_mix + self.cfg.lam * l_ndcg
            else:
                l_feed = l_list_term + self.cfg.lam * l_ndcg

            # Train-only per-feed weighting (rf_w and recency_alpha).
            w_feed = torch.ones(bsz, device=s.device, dtype=torch.float32)
            if is_train:
                if self.cfg.rf_w != 1.0 and "rf" in batch:
                    rf_f = batch["rf"].float()
                    w_feed = w_feed * (1.0 + (float(self.cfg.rf_w) - 1.0) * rf_f)
                if self.cfg.recency_alpha > 0.0 and "day" in batch:
                    day_f = batch["day"].float()
                    ref_day = float(day_max) if day_max is not None else float(day_f.max().item())
                    # Numerically bounded exponential recency (scale cancels in weighted mean).
                    w_rec = torch.exp((float(self.cfg.recency_alpha) * (day_f - ref_day)).clamp(-20.0, 20.0))
                    w_feed = w_feed * w_rec

            w_sum = w_feed.sum().clamp(min=1e-6)
            rank_total = (l_feed * w_feed).sum() / w_sum

            # Equal-feed normalization scales batch contribution by B / b_ref.
            if is_train and self.cfg.feedw and b_ref is not None and b_ref > 0.0:
                rank_total = rank_total * (float(bsz) / float(b_ref))

            # Auxiliary production-position loss (train-only).
            eff_aux_w = float(self.cfg.aux if aux_weight is None else aux_weight)
            l_aux = zero_scalar
            if is_train and eff_aux_w > 0.0 and aux_pred is not None and has_pos_col:
                keep = (~batch["rf"].bool()) if (self.cfg.aux_mask and "rf" in batch) else torch.ones(
                    bsz, dtype=torch.bool, device=s.device
                )
                if aux_pred.shape[-1] >= 5:
                    l_aux = aux_pos_loss_x(aux_pred, batch["pos"], cm, keep=keep)
                else:
                    l_aux = aux_pos_loss_masked(aux_pred[..., :2], batch["pos"], cm, keep)
                    if aux_pred.shape[-1] >= 4:
                        l_aux = l_aux + aux_pos_loss_masked(aux_pred[..., 2:4], batch["pos"], cm, keep)

            # Extra model/plugin losses (e.g. beh_impute).
            l_extra = zero_scalar
            if is_train and extra_losses:
                for val in extra_losses.values():
                    if torch.is_tensor(val):
                        l_extra = l_extra + val.float()

            # Train-only PosBias regularization (e.g. confounding head L2 penalty).
            l_pb_reg = zero_scalar
            if is_train and pos_bias is not None and hasattr(pos_bias, "reg_loss"):
                reg_val = pos_bias.reg_loss()
                if torch.is_tensor(reg_val):
                    l_pb_reg = reg_val.float()
                elif reg_val is not None:
                    l_pb_reg = torch.tensor(float(reg_val), device=s.device, dtype=torch.float32)

            # Opt-in logit z-loss stabilization (train-only; strictly 0.0 no-op when z_loss_w == 0.0).
            l_z = zero_scalar
            if is_train and self.cfg.z_loss_w > 0.0 and cm.any():
                l_z = float(self.cfg.z_loss_w) * (s[cm].float().pow(2)).mean()

            total = rank_total + eff_aux_w * l_aux + l_extra + l_pb_reg + l_z

            primary_m = l_primary.detach().mean()
            ndcg_m = l_ndcg.detach().mean()
            distill_m = l_distill.detach().mean()
            aux_m = l_aux.detach()
            extra_m = l_extra.detach()
            pb_reg_m = l_pb_reg.detach()
            z_loss_m = l_z.detach() if self.cfg.z_loss_w > 0.0 else None

            out = LossOutput(
                total=total,
                primary=primary_m,
                ndcg=ndcg_m,
                distill=distill_m,
                aux=aux_m,
                extra=extra_m,
                pos_bias_reg=pb_reg_m,
                metrics={},
                z_loss=z_loss_m,
            )
            if compute_metrics:
                out.materialize_metrics()
            return out


def build_loss(cfg: LossConfig) -> CompositeLoss:
    """Instantiate a validated ``CompositeLoss`` from ``LossConfig``."""
    return CompositeLoss(cfg)


__all__ = [
    "neg_weights",
    "idcg_ce",
    "ce",
    "mce",
    "SmoothNDCGLoss",
    "aux_pos_loss_masked",
    "aux_pos_loss_x",
    "bias_free_distill_loss",
    "LossOutput",
    "CompositeLoss",
    "build_loss",
]
