"""Vectorized k=32 TabMCompositeLoss, explicit-allowlist Muon/AdamW optimizer, and step diagnostics.

Enforces:
  - Fail-closed `ContractViolationError` if `model_out.member_scores` is absent.
  - Independent `k=32` `idcg_ce` (`[B*k, M]`), chunked `chunk_k=8` `SmoothNDCGLoss(l2top)` with
    each member's OWN bias-free `s_chunk` (`stability invariant`), `bias_free_distill_loss` (`0` grad on `PosBias`),
    and all-head `z_loss` over all valid `[B, k, M]` entries.
  - Opt-in Multi-Click rescue (`alpha_mc`, `mc_bce_w`) using `pb.detach()` so `K<=1` feeds are
    bit-exact untouched and `PosBias` receives exact `0.0` gradient from `mc_bce`.
  - Explicit Muon allowlist (`BatchEnsembleLinear.weight`, `proj_enc.weight`, `InputEncoder`
    2D Linear weights only); routes `proj_plr`, `proj_skip`, `MaskedSetContext`,
    `BehHistoryInjector`, and all `*_emb` strictly to AdamW (`stability invariant`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .plr import ensure_seq_tab_paths

ensure_seq_tab_paths()

from ranker_core.core.config import ExperimentConfig  # noqa: E402
from ranker_core.core.types import ContractViolationError  # noqa: E402
from ranker_core.models.layers import FP32Linear, RMSNorm  # noqa: E402
from ranker_core.training.losses import (  # noqa: E402
    LossOutput,
    SmoothNDCGLoss,
    _call_pos_bias,
    aux_pos_loss_masked,
    aux_pos_loss_x,
    bias_free_distill_loss,
    idcg_ce,
    neg_weights,
)
from ranker_core.training.optim import MuonWSDCompositeOptimizer  # noqa: E402


@dataclass
class TabMLossOutput(LossOutput):
    """Lazy zero-sync ``LossOutput`` supporting deferred ``materialize_metrics()`` in ``Trainer``."""

    mc_bce_t: Optional[torch.Tensor] = None
    rdrop_t: Optional[torch.Tensor] = None
    max_head_abs_t: Optional[torch.Tensor] = None
    member_std_t: Optional[torch.Tensor] = None

    def materialize_metrics(self) -> Dict[str, float]:
        if self.metrics:
            return dict(self.metrics)
        m = super().materialize_metrics()
        if self.mc_bce_t is not None:
            m["mc_bce"] = float(self.mc_bce_t.detach().item())
        if self.rdrop_t is not None:
            m["rdrop"] = float(self.rdrop_t.detach().item())
        if self.max_head_abs_t is not None:
            m["max_head_abs"] = float(self.max_head_abs_t.detach().item())
        if self.member_std_t is not None:
            m["member_std"] = float(self.member_std_t.detach().item())
        self.metrics = m
        return dict(m)


class TabMCompositeLoss(nn.Module):
    """Independent vectorized per-member composite ranking + distill + z-loss + opt-in Multi-Click loss."""

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        chunk_k: Optional[int] = None,
        alpha_mc: Optional[float] = None,
        mc_bce_w: Optional[float] = None,
        z_loss_w: Optional[float] = None,
        rdrop_cd_w: Optional[float] = None,
        rdrop_cd_frac: Optional[float] = None,
        rdrop_temp: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.cfg = config.loss
        kw = dict(config.model.custom_backbone_kwargs or {})

        eff_ck = int(kw.get("chunk_k", 8)) if chunk_k is None else int(chunk_k)
        self.chunk_k = max(1, eff_ck)
        self.alpha_mc = float(kw.get("alpha_mc", 0.0) if alpha_mc is None else alpha_mc)
        self.mc_bce_w = float(kw.get("mc_bce_w", 0.0) if mc_bce_w is None else mc_bce_w)
        if z_loss_w is not None:
            self.z_loss_w = float(z_loss_w)
        else:
            cfg_zw = float(self.cfg.z_loss_w)
            self.z_loss_w = cfg_zw if cfg_zw > 0.0 else 1e-4

        # Opt-in cooldown-only symmetric listwise R-Drop (default 0.0 OFF; active strictly on final WSD cooldown).
        self.rdrop_cd_w = float(kw.get("rdrop_cd_w", 0.0) if rdrop_cd_w is None else rdrop_cd_w)
        self.rdrop_cd_frac = float(kw.get("rdrop_cd_frac", 0.20) if rdrop_cd_frac is None else rdrop_cd_frac)
        self.rdrop_temp = max(1e-3, float(kw.get("rdrop_temp", 1.0) if rdrop_temp is None else rdrop_temp))

        # Store non-module refs in plain dict so PyTorch never registers `model` as a child submodule.
        self._rdrop_ctx: Dict[str, Any] = {
            "model": None,
            "scheduler": None,
            "step": 0,
            "total_steps": 0,
            "in_wsd_cd": False,
        }

        self.ndcg_module = SmoothNDCGLoss(
            mode=str(self.cfg.ndcg_loss),
            gamma=float(self.cfg.ndcg_gamma),
            tau=1.0,
            m_pow=0.5,
            mu=0.3,
            rank_mode=str(self.cfg.ndcg_rank_mode),
        )

    def bind_rdrop_runtime(self, model: nn.Module, scheduler: Any) -> None:
        """Attach live model + LRScheduler hook so cooldown-only R-Drop tracks exact step."""
        self._rdrop_ctx["model"] = model
        self._rdrop_ctx["scheduler"] = scheduler
        if scheduler is None:
            return
        self._rdrop_ctx["total_steps"] = int(getattr(scheduler, "total_steps", 0))
        if getattr(scheduler, "_tabm_rdrop_hooked", False):
            return
        orig_step_opt = scheduler.step_optimizer
        ctx_ref = self._rdrop_ctx

        def _hooked_step_optimizer(optimizer: Any, step: int) -> float:
            lr_val = orig_step_opt(optimizer, step)
            ctx_ref["step"] = int(step)
            ctx_ref["total_steps"] = int(getattr(scheduler, "total_steps", ctx_ref["total_steps"]))
            ctx_ref["in_wsd_cd"] = bool(scheduler.in_cooldown(int(step))) if hasattr(scheduler, "in_cooldown") else False
            return lr_val

        scheduler.step_optimizer = _hooked_step_optimizer
        scheduler._tabm_rdrop_hooked = True

    def _is_rdrop_cooldown_active(
        self,
        *,
        step: Optional[int] = None,
        total_steps: Optional[int] = None,
    ) -> bool:
        if self.rdrop_cd_w <= 0.0:
            return False
        sched = self._rdrop_ctx.get("scheduler")
        eff_step = int(self._rdrop_ctx.get("step", 0)) if step is None else int(step)
        eff_tot = int(self._rdrop_ctx.get("total_steps", 0)) if total_steps is None else int(total_steps)
        if eff_tot <= 0:
            return False
        if sched is not None and hasattr(sched, "in_cooldown"):
            in_wsd = bool(sched.in_cooldown(eff_step))
        elif step is not None and total_steps is not None:
            in_wsd = str(getattr(self.config.optim, "sched", "")).lower() == "wsd"
        else:
            in_wsd = bool(self._rdrop_ctx.get("in_wsd_cd", False))
        if not in_wsd:
            return False
        cd_frac = max(0.0, min(1.0, float(self.rdrop_cd_frac)))
        cd_gate = int(round(float(eff_tot) * (1.0 - cd_frac)))
        return eff_step >= cd_gate

    def _compute_feed_weights(
        self,
        batch: Mapping[str, Any],
        b: int,
        cm: torch.Tensor,
        *,
        is_train: bool,
        day_max: Optional[float],
        dev: torch.device,
    ) -> torch.Tensor:
        fw = torch.ones((b,), dtype=torch.float32, device=dev)
        if not is_train:
            return fw

        rf_w = float(self.cfg.rf_w)
        if rf_w != 1.0 and "rf" in batch:
            rf = batch["rf"].to(dev).long().view(-1)
            fw = fw * torch.where(rf == 1, torch.full_like(fw, rf_w), torch.ones_like(fw))

        rec_alpha = float(self.cfg.recency_alpha)
        if rec_alpha > 0.0 and "day" in batch:
            days = batch["day"].to(dev).float().view(-1)
            dmax = torch.as_tensor(float(day_max), device=dev, dtype=torch.float32) if day_max is not None else days.max()
            age = torch.clamp(dmax - days, min=0.0)
            fw = fw * torch.exp(-rec_alpha * age)

        raw_feedw = self.cfg.feedw
        if isinstance(raw_feedw, bool):
            mode = "none"
        else:
            mode = str(raw_feedw).lower().strip()
        if mode not in ("none", "", "false", "0"):
            m_cnt = cm.float().sum(dim=1).clamp(min=1.0)
            if mode in ("sqrt", "m_sqrt"):
                fw = fw * torch.sqrt(m_cnt)
            elif mode in ("log", "log1p"):
                fw = fw * torch.log1p(m_cnt)
            elif mode in ("linear", "m"):
                fw = fw * m_cnt
            mean_fw = fw.mean().clamp(min=1e-6)
            fw = fw / mean_fw

        return fw

    def _eval_pass_terms(
        self,
        model_out: Any,
        batch: Mapping[str, torch.Tensor],
        *,
        pos_bias: Optional[nn.Module],
        is_train: bool,
        eff_aux_w: float,
        fw: torch.Tensor,
        fw_sum: torch.Tensor,
        y: torch.Tensor,
        cm: torch.Tensor,
        wneg_feed: torch.Tensor,
        k_clicks: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        member_scores = getattr(model_out, "member_scores", None)
        if member_scores is None:
            raise ContractViolationError(
                "TabMCompositeLoss requires model_out.member_scores [B, k, M]; got None"
            )
        if member_scores.ndim != 3:
            raise ContractViolationError(
                f"TabMCompositeLoss expected member_scores [B, k, M], got shape {tuple(member_scores.shape)}"
            )

        ms = member_scores.float()
        b, k, m = ms.shape
        dev = ms.device
        cm_k = cm.unsqueeze(1)
        cm_kf = cm_k.float()

        # Evaluate PosBias once during training on ensemble-mean h_cand (no bias inside distill / mc_bce / z_loss).
        if is_train and pos_bias is not None:
            pb = _call_pos_bias(pos_bias, batch, h_cand=getattr(model_out, "h_cand", None)).to(dev).float()
        else:
            pb = torch.zeros((b, m), dtype=torch.float32, device=dev)

        z_m = ms + pb.unsqueeze(1)  # [B, k, M]
        y_flat = y.unsqueeze(1).expand(b, k, m).reshape(b * k, m)
        cm_flat = cm_k.expand(b, k, m).reshape(b * k, m)
        wneg_flat = wneg_feed.unsqueeze(1).expand(b, k, m).reshape(b * k, m)

        # Opt-in Multi-Click temperature smoothing (`SPEC §2.2`): soften idcg_ce on K >= 2 feeds, bit-exact 1.0 on K <= 1.
        if is_train and self.alpha_mc > 0.0:
            tau_k = 1.0 + self.alpha_mc * torch.clamp(k_clicks - 1.0, min=0.0, max=3.0) * (k_clicks >= 2.0).float()
            z_m_ce = z_m / tau_k.view(b, 1, 1)
        else:
            z_m_ce = z_m

        # 1) Independent vectorized idcg_ce over all k=32 members.
        ce_per_feed = idcg_ce(
            z_m_ce.reshape(b * k, m),
            y_flat,
            cm_flat,
            wneg=wneg_flat,
            idcg_norm=float(self.cfg.idcg_norm),
        ).view(b, k).mean(dim=1)

        # 2) Chunked SmoothNDCGLoss(l2top) with EACH member's OWN bias-free s_chunk (stability invariant).
        lam = float(self.cfg.lam)
        if lam > 0.0:
            nd_chunks: List[torch.Tensor] = []
            for c0 in range(0, k, self.chunk_k):
                c1 = min(k, c0 + self.chunk_k)
                kc = c1 - c0
                z_ch = z_m[:, c0:c1, :].reshape(b * kc, m)
                s_ch = ms[:, c0:c1, :].reshape(b * kc, m)
                y_ch = y.unsqueeze(1).expand(b, kc, m).reshape(b * kc, m)
                cm_ch = cm_k.expand(b, kc, m).reshape(b * kc, m)
                wn_ch = wneg_feed.unsqueeze(1).expand(b, kc, m).reshape(b * kc, m)
                nd_ch = self.ndcg_module(z_ch, y_ch, cm_ch, wneg=wn_ch, s=s_ch).view(b, kc)
                nd_chunks.append(nd_ch)
            nd_per_feed = torch.cat(nd_chunks, dim=1).mean(dim=1)
        else:
            nd_per_feed = torch.zeros((b,), dtype=torch.float32, device=dev)

        primary = (ce_per_feed * fw).sum() / fw_sum
        ndcg = (nd_per_feed * fw).sum() / fw_sum

        if not is_train:
            z0 = torch.zeros((), dtype=torch.float32, device=dev)
            return {
                "ms": ms,
                "pb": pb,
                "primary": primary,
                "ndcg": ndcg,
                "mc_bce": z0,
                "distill": z0,
                "z_loss": z0,
                "aux": z0,
                "extra": z0,
                "pb_reg": z0,
            }

        # 3) Multi-Click feed-centered prior-offset auxiliary BCE (zero mean-shift & zero pb grad).
        if self.mc_bce_w > 0.0:
            mc_mask = (k_clicks >= 2.0).float()
            z_det = ms + pb.detach().unsqueeze(1)
            n_cm = cm.float().sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_z = (z_det * cm_kf).sum(dim=2, keepdim=True) / n_cm.unsqueeze(1)
            z_cen = (z_det - mean_z) * cm_kf
            off_b = torch.log(
                (k_clicks + 0.5) / torch.clamp(n_cm.squeeze(1) - k_clicks + 0.5, min=0.5)
            )
            logits_mc = z_cen + off_b.view(b, 1, 1)
            y_bin = (y > 0.5).float().unsqueeze(1).expand(b, k, m)
            bce_el = F.binary_cross_entropy_with_logits(logits_mc, y_bin, reduction="none") * cm_kf
            mc_bce_per_feed = (bce_el.sum(dim=(1, 2)) / (n_cm.squeeze(1) * float(k))) * mc_mask
            mc_bce = (mc_bce_per_feed * fw).sum() / fw_sum
        else:
            mc_bce = torch.zeros((), dtype=torch.float32, device=dev)

        # 4) Partial-teacher bias-free distillation divided by `fw_sum` (prevents mixed-batch amplification, strict contract).
        distill_w = float(self.cfg.distill_w)
        tz = batch.get("tz")
        if tz is None:
            tz = batch.get("teacher_z")
        if distill_w > 0.0 and tz is not None:
            tz_f = tz.to(dev).float()
            tz_flat = tz_f.unsqueeze(1).expand(b, k, m).reshape(b * k, m)
            dist_raw, has_t = bias_free_distill_loss(
                ms.reshape(b * k, m),
                tz_flat,
                cm_flat,
                temp=float(self.cfg.distill_t),
                return_mask=True,
            )
            dist_feed = dist_raw.view(b, k).mean(dim=1)
            has_feed = has_t.view(b, k).float().mean(dim=1)
            distill = (dist_feed * fw * has_feed).sum() / fw_sum
        else:
            distill = torch.zeros((), dtype=torch.float32, device=dev)

        # 5) All-head per-member logit regularization z_loss across valid [B, k, M].
        valid_cnt_k = cm_kf.sum().clamp(min=1.0)
        z_loss = ((ms * ms) * cm_kf).sum() / valid_cnt_k

        # 6) Auxiliary position loss (keeps head.aux active in DDP even when eff_aux_w == 0).
        aux_out = getattr(model_out, "aux", None)
        if aux_out is not None:
            if eff_aux_w > 0.0 and "pos" in batch:
                pos = batch["pos"].to(dev)
                keep = (batch["rf"].to(dev).long() == 0) if "rf" in batch else torch.ones((b,), dtype=torch.bool, device=dev)
                if bool(self.config.model.aux_x):
                    aux_vec = aux_pos_loss_x(aux_out.float(), pos, cm, keep=keep)
                else:
                    aux_vec = aux_pos_loss_masked(aux_out.float(), pos, cm, keep)
                aux_loss = aux_vec.mean()
            else:
                aux_loss = 0.0 * aux_out.float().sum()
        else:
            aux_loss = torch.zeros((), dtype=torch.float32, device=dev)

        # 7) Extra encoder losses + PosBias regularization.
        extra_map = getattr(model_out, "extra_losses", None) or {}
        extra_loss = torch.zeros((), dtype=torch.float32, device=dev)
        for v in extra_map.values():
            if torch.is_tensor(v) and torch.isfinite(v).all():
                extra_loss = extra_loss + v.to(dev).float()

        if pos_bias is not None and hasattr(pos_bias, "reg_loss"):
            pb_reg = pos_bias.reg_loss().to(dev).float()
        else:
            pb_reg = torch.zeros((), dtype=torch.float32, device=dev)

        return {
            "ms": ms,
            "pb": pb,
            "primary": primary,
            "ndcg": ndcg,
            "mc_bce": mc_bce,
            "distill": distill,
            "z_loss": z_loss,
            "aux": aux_loss,
            "extra": extra_loss,
            "pb_reg": pb_reg,
        }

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
        step: Optional[int] = None,
        total_steps: Optional[int] = None,
        compute_metrics: bool = True,
    ) -> LossOutput:
        member_scores = getattr(model_out, "member_scores", None)
        if member_scores is None:
            raise ContractViolationError(
                "TabMCompositeLoss requires model_out.member_scores [B, k, M]; got None"
            )
        if member_scores.ndim != 3:
            raise ContractViolationError(
                f"TabMCompositeLoss expected member_scores [B, k, M], got shape {tuple(member_scores.shape)}"
            )

        b, _, _ = member_scores.shape
        dev = member_scores.device
        cm = batch["cm"].to(dev).bool()
        cm_k = cm.unsqueeze(1)
        cm_kf = cm_k.float()
        y = batch["y"].to(dev).float()
        wneg_feed = neg_weights(batch, w_below=float(self.cfg.w_below)).to(dev).float()
        k_clicks = ((y > 0.5) & cm).float().sum(dim=1)
        fw = self._compute_feed_weights(
            batch, b, cm, is_train=is_train, day_max=day_max, dev=dev
        )
        fw_sum = fw.sum().clamp(min=1e-6)
        lam = float(self.cfg.lam)
        distill_w = float(self.cfg.distill_w)
        eff_aux_w = float(aux_weight if aux_weight is not None else self.cfg.aux)

        t1 = self._eval_pass_terms(
            model_out,
            batch,
            pos_bias=pos_bias,
            is_train=is_train,
            eff_aux_w=eff_aux_w,
            fw=fw,
            fw_sum=fw_sum,
            y=y,
            cm=cm,
            wneg_feed=wneg_feed,
            k_clicks=k_clicks,
        )
        ms = t1["ms"]
        primary = t1["primary"]
        ndcg = t1["ndcg"]
        mc_bce = t1["mc_bce"]
        distill = t1["distill"]
        z_loss = t1["z_loss"]
        aux_loss = t1["aux"]
        extra_loss = t1["extra"]
        pb_reg = t1["pb_reg"]
        rdrop_loss = torch.zeros((), dtype=torch.float32, device=dev)

        if is_train:
            model_ref = self._rdrop_ctx.get("model")
            if (
                model_ref is not None
                and bool(getattr(model_ref, "training", True))
                and self._is_rdrop_cooldown_active(step=step, total_steps=total_steps)
            ):
                if dev.type == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        out2 = model_ref(batch)
                else:
                    out2 = model_ref(batch)
                t2 = self._eval_pass_terms(
                    out2,
                    batch,
                    pos_bias=pos_bias,
                    is_train=True,
                    eff_aux_w=eff_aux_w,
                    fw=fw,
                    fw_sum=fw_sum,
                    y=y,
                    cm=cm,
                    wneg_feed=wneg_feed,
                    k_clicks=k_clicks,
                )
                primary = 0.5 * (primary + t2["primary"])
                ndcg = 0.5 * (ndcg + t2["ndcg"])
                mc_bce = 0.5 * (mc_bce + t2["mc_bce"])
                distill = 0.5 * (distill + t2["distill"])
                z_loss = 0.5 * (z_loss + t2["z_loss"])
                aux_loss = 0.5 * (aux_loss + t2["aux"])
                extra_loss = 0.5 * (extra_loss + t2["extra"])
                pb_reg = 0.5 * (pb_reg + t2["pb_reg"])

                # Bias-free symmetric listwise KL scaled by T^2 (stability invariant: PosBias excluded).
                z1_r = (ms / self.rdrop_temp).masked_fill(~cm_k, -1e9)
                z2_r = (t2["ms"] / self.rdrop_temp).masked_fill(~cm_k, -1e9)
                lp1 = F.log_softmax(z1_r, dim=-1)
                lp2 = F.log_softmax(z2_r, dim=-1)
                p1 = lp1.exp() * cm_kf
                p2 = lp2.exp() * cm_kf
                has_m2 = (cm.sum(dim=1) >= 2).float()
                kl_12 = (p1 * (lp1 - lp2)).sum(dim=-1).mean(dim=1)
                kl_21 = (p2 * (lp2 - lp1)).sum(dim=-1).mean(dim=1)
                rdrop_feed = 0.5 * (kl_12 + kl_21) * has_m2 * (float(self.rdrop_temp) ** 2)
                rdrop_loss = (rdrop_feed * fw).sum() / fw_sum

            # Apply batch-size feedw scaling (`B / b_ref`) AFTER normalizing by `fw_sum` (matches CompositeLoss).
            batch_scale = 1.0
            if bool(self.cfg.feedw) and b_ref is not None and float(b_ref) > 0.0:
                batch_scale = float(b) / float(b_ref)

            total = batch_scale * (
                primary
                + lam * ndcg
                + distill_w * distill
                + self.mc_bce_w * mc_bce
                + eff_aux_w * aux_loss
                + self.z_loss_w * z_loss
                + extra_loss
                + pb_reg
                + self.rdrop_cd_w * rdrop_loss
            )
        else:
            total = primary + lam * ndcg

        with torch.no_grad():
            ms_masked = ms.detach().masked_fill(~cm_k, 0.0)
            if ms_masked.numel() > 0:
                max_head_abs_t = ms_masked.abs().max()
                valid_c_cnt = cm.float().sum().clamp(min=1.0)
                member_std_t = (ms_masked.std(dim=1, unbiased=False) * cm.float()).sum() / valid_c_cnt
            else:
                max_head_abs_t = torch.zeros((), dtype=torch.float32, device=dev)
                member_std_t = torch.zeros((), dtype=torch.float32, device=dev)

        out = TabMLossOutput(
            total=total,
            primary=primary.detach(),
            ndcg=ndcg.detach(),
            distill=distill.detach(),
            aux=aux_loss.detach(),
            extra=extra_loss.detach(),
            pos_bias_reg=pb_reg.detach(),
            metrics={},
            z_loss=z_loss.detach(),
            mc_bce_t=mc_bce.detach(),
            rdrop_t=rdrop_loss.detach(),
            max_head_abs_t=max_head_abs_t,
            member_std_t=member_std_t,
        )
        if compute_metrics:
            out.materialize_metrics()
        return out


def _owner_module_map(model: nn.Module) -> Dict[int, nn.Module]:
    """Map parameter ``id(p)`` -> direct owning ``nn.Module``."""
    out: Dict[int, nn.Module] = {}
    for mod in model.modules():
        for p in mod.parameters(recurse=False):
            out[id(p)] = mod
    return out


def _is_norm_or_embedding_module(mod: Optional[nn.Module]) -> bool:
    if mod is None:
        return False
    if isinstance(mod, (nn.Embedding, nn.EmbeddingBag, nn.LayerNorm, RMSNorm)):
        return True
    return type(mod).__name__.endswith("Norm")


def _is_explicit_muon_allowlisted(name: str, param: torch.Tensor, owner: Optional[nn.Module]) -> bool:
    """Explicit Muon allowlist per stability invariant (NEVER a heuristic blacklist).

    Allowed ONLY:
      1. ``BatchEnsembleLinear.weight`` (``backbone.be_blocks.*.weight``)
      2. ``TabMPLRBackbone.proj_enc.weight`` (``backbone.proj_enc.weight``)
      3. ``InputEncoder`` 2D ``Linear`` / ``FP32Linear`` weights excluding embeddings,
         norms, biases, and scalar attention-bias tables (``xb_*`` / ``attn_bias``).
    """
    if param.ndim != 2 or min(param.shape) <= 1:
        return False
    if _is_norm_or_embedding_module(owner):
        return False
    lname = name.lower()
    if any(tok in lname for tok in ("emb", "norm", "bias", "xb_", "attn_bias", "ctx_down", "ctx_out", "beh_hist", "proj_plr", "proj_skip", "proj_v2", "proj_proc", "proj_xp", "xp_norm")):
        return False

    if name.startswith("backbone.be_blocks.") and name.endswith(".weight"):
        return True
    if name in ("backbone.proj_enc.weight", "backbone.proj_mem.weight"):
        return True
    if name.startswith("encoder.") and isinstance(owner, (nn.Linear, FP32Linear)):
        return True
    return False


def build_tabm_optimizer(
    model: nn.Module,
    pos_bias: Optional[nn.Module],
    config: ExperimentConfig,
    *,
    betas: Tuple[float, float] = (0.9, 0.98),
    use_torch_muon: bool = True,
) -> MuonWSDCompositeOptimizer:
    """Build explicit-allowlist Muon+AdamW composite optimizer (all `*_emb`, `proj_plr`, `proj_skip`, `SetContext`, `BehHist` -> AdamW)."""
    cfg_opt = config.optim
    lr = float(cfg_opt.lr)
    lr_trunk = float(cfg_opt.lr_trunk) if float(cfg_opt.lr_trunk) > 0.0 else lr
    wd = float(cfg_opt.wd)

    owner_map = _owner_module_map(model)
    muon_params: List[nn.Parameter] = []
    adamw_decay: List[nn.Parameter] = []
    adamw_nodecay: List[nn.Parameter] = []
    seen: Set[int] = set()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        owner = owner_map.get(pid)

        if _is_explicit_muon_allowlisted(name, p, owner):
            muon_params.append(p)
            continue

        lname = name.lower()
        is_emb_or_bias = (
            p.ndim < 2
            or _is_norm_or_embedding_module(owner)
            or ("emb" in lname)
            or ("norm" in lname)
            or ("bias" in lname)
        )
        if is_emb_or_bias:
            adamw_nodecay.append(p)
        else:
            adamw_decay.append(p)

    if pos_bias is not None:
        for p in pos_bias.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                adamw_nodecay.append(p)

    # Hard verification assertions (stability invariant).
    muon_ids = {id(p) for p in muon_params}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if any(
            bad in lname
            for bad in ("_emb", "plr_", "proj_plr", "proj_skip", "proj_v2", "proj_proc", "proj_xp", "xp_norm", "set_contexts", "ctx_down", "ctx_out", "beh_hist", "head.")
        ):
            if id(p) in muon_ids:
                raise ContractViolationError(
                    f"[OPTIM GUARD] Parameter {name!r} leaked into Muon allowlist!"
                )

    muon_groups: List[Dict[str, Any]] = []
    if muon_params:
        muon_groups.append(
            {
                "params": muon_params,
                "lr": lr_trunk,
                "base_lr": lr_trunk,
                "scale": (lr_trunk / lr) if lr > 0.0 else 1.0,
                "weight_decay": wd,
                "group_name": "tabm_muon_trunk",
            }
        )

    adamw_groups: List[Dict[str, Any]] = []
    if adamw_decay:
        adamw_groups.append(
            {
                "params": adamw_decay,
                "lr": lr,
                "base_lr": lr,
                "scale": 1.0,
                "weight_decay": wd,
                "group_name": "tabm_adamw_decay",
            }
        )
    if adamw_nodecay:
        adamw_groups.append(
            {
                "params": adamw_nodecay,
                "lr": lr,
                "base_lr": lr,
                "scale": 1.0,
                "weight_decay": 0.0,
                "group_name": "tabm_adamw_nodecay",
            }
        )

    return MuonWSDCompositeOptimizer(
        muon_groups=muon_groups,
        adamw_groups=adamw_groups,
        lr=lr,
        wd=wd,
        muon_mom=float(cfg_opt.muon_mom),
        betas=betas,
        use_torch_muon=use_torch_muon,
    )


def classify_tabm_param_group(name: str) -> str:
    """Classify a TabM model parameter name into diagnostic gradient-balance groups."""
    if name.startswith("encoder."):
        return "InputEncoder"
    if name.startswith("backbone.plr.") or name.startswith("backbone.proj_") or name.startswith("backbone.stem_norm.") or name.startswith("backbone.xp_norm."):
        return "PLR_Stem"
    if name.startswith("backbone.beh_hist."):
        return "BehHistory"
    if name.startswith("backbone.be_blocks."):
        return "BE_Adapters" if ("_emb" in name) else "BE_Weights"
    if name.startswith("backbone.set_contexts."):
        return "SetContext"
    if name.startswith("backbone.block_norms."):
        return "BE_Adapters"
    if name.startswith("head."):
        return "Output_Head"
    return "Other"


def tabm_grad_diagnostics(
    model: nn.Module,
    pos_bias: Optional[nn.Module] = None,
    *,
    member_scores: Optional[torch.Tensor] = None,
    cm: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute per-group gradient L2 norms, % shares (<=55% balance check), and `max_head_abs`."""
    group_sq: Dict[str, float] = {
        "InputEncoder": 0.0,
        "PLR_Stem": 0.0,
        "BehHistory": 0.0,
        "BE_Weights": 0.0,
        "BE_Adapters": 0.0,
        "SetContext": 0.0,
        "Output_Head": 0.0,
        "PosBias": 0.0,
    }
    dead_params: List[str] = []
    nan_params: List[str] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            dead_params.append(name)
            continue
        if not torch.isfinite(p.grad).all():
            nan_params.append(name)
            continue
        g = classify_tabm_param_group(name)
        group_sq[g] = group_sq.get(g, 0.0) + float((p.grad.detach().float() ** 2).sum().item())

    if pos_bias is not None:
        for name, p in pos_bias.named_parameters():
            if not p.requires_grad:
                continue
            if p.grad is None:
                dead_params.append(f"pos_bias.{name}")
                continue
            if not torch.isfinite(p.grad).all():
                nan_params.append(f"pos_bias.{name}")
                continue
            group_sq["PosBias"] += float((p.grad.detach().float() ** 2).sum().item())

    group_norms = {k: float(v ** 0.5) for k, v in group_sq.items()}
    total_norm = float(sum(group_norms.values()))
    shares = {k: (v / total_norm if total_norm > 0.0 else 0.0) for k, v in group_norms.items()}
    max_share = float(max(shares.values())) if shares else 0.0

    max_head_abs = 0.0
    if member_scores is not None:
        with torch.no_grad():
            ms = member_scores.float()
            if cm is not None:
                ms = ms.masked_fill(~cm.bool().unsqueeze(1), 0.0)
            max_head_abs = float(ms.abs().max().item()) if ms.numel() > 0 else 0.0

    return {
        "group_norms": group_norms,
        "group_shares": shares,
        "max_share": max_share,
        "total_norm": total_norm,
        "dead_params": dead_params,
        "nan_params": nan_params,
        "max_head_abs": max_head_abs,
    }


__all__ = [
    "TabMCompositeLoss",
    "build_tabm_optimizer",
    "classify_tabm_param_group",
    "tabm_grad_diagnostics",
]
