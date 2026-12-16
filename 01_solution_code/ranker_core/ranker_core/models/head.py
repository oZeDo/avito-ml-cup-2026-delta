"""FP32 ranking output head, :class:`RankerModel`, and :func:`build_model`.

Enforces Contract #6: output scores are strictly computed in FP32 outside BF16/FP16
autocast unless BOTH ``train.fp32_head=False`` AND ``train.allow_bf16_head=True``
are explicitly configured for negative-control testing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from ..core.config import ExperimentConfig
from ..core.registry import ARCHITECTURES
from ..core.types import ALLOWED_INIT_FRESH, ContractViolationError
from .backbones import BackboneOutput, BaseBackbone
from .inputs import EncodedFeed, InputEncoder
from .layers import (
    DCNHead,
    FP32LayerNorm,
    FP32Linear,
    FP32Sequential,
    fp32_autocast_disabled,
)


@dataclass
class ModelOutput:
    """Structured output returned by :class:`RankerModel`."""

    score: Tensor
    aux: Optional[Tensor]
    extra_losses: Dict[str, Tensor] = field(default_factory=dict)
    h_cand: Optional[Tensor] = None


class FP32OutputHead(nn.Module):
    """Ranking output head strictly executed in FP32 (unless explicitly disabled for negative control).

    Supports ``DCNHead``, causal highway ``c_side``, ``rtok == 2`` randomized score head,
    multi-head ``aux`` (on ``xa`` when ``aux_layer > 0`` else ``xo``), and ``auxp``.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        mcfg = config.model
        tcfg = config.train
        self.d = int(mcfg.d)
        self.use_dcn = bool(mcfg.dcn)
        self.rtok = int(mcfg.rtok)
        self.auxp = bool(mcfg.auxp)
        self.aux_layer = int(mcfg.aux_layer)
        self.aux_n = 5 if mcfg.aux_x else 2

        # Enforce FP32 head unless BOTH fp32_head=False AND allow_bf16_head=True are explicitly set.
        if (not tcfg.fp32_head) and (not tcfg.allow_bf16_head):
            raise ContractViolationError(
                "[CONTRACT #6] FP32OutputHead requires train.fp32_head=True unless train.allow_bf16_head=True."
            )
        self.fp32_head = bool(tcfg.fp32_head)

        if self.fp32_head:
            self.norm_o: nn.Module = FP32LayerNorm(self.d)
            self.out: nn.Module = FP32Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, 1))
            self.aux: nn.Module = FP32Sequential(
                nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, self.aux_n)
            )
            self.out_r: Optional[nn.Module] = (
                FP32Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, 1))
                if self.rtok == 2
                else None
            )
            self.auxp_out: Optional[nn.Module] = FP32Linear(2, 1) if self.auxp else None
        else:
            self.norm_o = nn.LayerNorm(self.d)
            self.out = nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, 1))
            self.aux = nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, self.aux_n))
            self.out_r = (
                nn.Sequential(nn.Linear(self.d, self.d), nn.GELU(), nn.Linear(self.d, 1))
                if self.rtok == 2
                else None
            )
            self.auxp_out = nn.Linear(2, 1) if self.auxp else None

        if self.auxp_out is not None:
            nn.init.zeros_(self.auxp_out.weight)
            nn.init.zeros_(self.auxp_out.bias)

        if self.use_dcn:
            self.dcn_head: Optional[DCNHead] = DCNHead(
                2 * self.d,
                r=32,
                layers=3,
                drop=mcfg.drop,
                out_ln=bool(mcfg.dcn_out_ln),
            )
        else:
            self.dcn_head = None

    def forward(
        self,
        bb: BackboneOutput,
        enc: EncodedFeed,
        batch: Mapping[str, Any],
    ) -> ModelOutput:
        cm = (~enc.cpad)
        extra_losses: Dict[str, Tensor] = {}
        extra_losses.update(enc.extra_losses)
        extra_losses.update(bb.extra_losses)

        if self.fp32_head:
            with fp32_autocast_disabled(bb.xo):
                cmf = cm.float()
                xo = self.norm_o(bb.xo.float()) * cmf[..., None]
                s = self.out(xo).squeeze(-1)
                if self.out_r is not None and "rf" in batch:
                    rf = batch["rf"].bool()[:, None]
                    s = torch.where(rf, self.out_r(xo).squeeze(-1), s)
                if enc.c_side is not None:
                    s = s + enc.c_side.float()
                if self.dcn_head is not None:
                    dcn_in = torch.cat([xo, enc.xnum.float()], dim=-1)
                    s = s + self.dcn_head(dcn_in).float()
                if self.auxp_out is not None and enc.auxp_det is not None:
                    s = s + self.auxp_out(enc.auxp_det.float()).squeeze(-1)
                s = s * cmf

                aux_in = xo if bb.xa is None else (bb.xa.float() * cmf[..., None])
                r = self.aux(aux_in)
                if self.auxp and enc.auxp_raw is not None:
                    r = torch.cat([r, enc.auxp_raw.float()], dim=-1)
                r = r * cmf[..., None]
                h_cand = xo
        else:
            cm_t = cm.to(bb.xo.dtype)
            xo = self.norm_o(bb.xo) * cm_t[..., None]
            s = self.out(xo).squeeze(-1)
            if self.out_r is not None and "rf" in batch:
                rf = batch["rf"].bool()[:, None]
                s = torch.where(rf, self.out_r(xo).squeeze(-1), s)
            if enc.c_side is not None:
                s = s + enc.c_side.to(s.dtype)
            if self.dcn_head is not None:
                dcn_in = torch.cat([xo, enc.xnum.to(xo.dtype)], dim=-1)
                s = s + self.dcn_head(dcn_in).to(s.dtype)
            if self.auxp_out is not None and enc.auxp_det is not None:
                s = s + self.auxp_out(enc.auxp_det.to(s.dtype)).squeeze(-1)
            s = s * cm.to(s.dtype)

            aux_in = xo if bb.xa is None else (bb.xa.to(xo.dtype) * cm_t[..., None])
            r = self.aux(aux_in)
            if self.auxp and enc.auxp_raw is not None:
                r = torch.cat([r, enc.auxp_raw.to(r.dtype)], dim=-1)
            r = r * cm.to(r.dtype)[..., None]
            h_cand = xo

        return ModelOutput(score=s, aux=r, extra_losses=extra_losses, h_cand=h_cand)


def _is_key_allowed_fresh(key: str, allowed_fresh: Iterable[str]) -> bool:
    allowed = set(allowed_fresh)
    if key in allowed:
        return True
    parts = key.split(".")
    for p in parts:
        if p in allowed:
            return True
    for pref in allowed:
        if key.startswith(pref + ".") or key.startswith(pref):
            return True
    return False


class RankerModel(nn.Module):
    """End-to-end composable ranking model: ``InputEncoder -> Backbone -> FP32OutputHead``."""

    def __init__(
        self,
        config: ExperimentConfig,
        encoder: InputEncoder,
        backbone: BaseBackbone,
        head: FP32OutputHead,
    ) -> None:
        super().__init__()
        self.config = config
        self.arch = config.model.arch
        self.d = int(config.model.d)
        self.encoder = encoder
        self.backbone = backbone
        self.head = head

    def forward(self, batch: Mapping[str, Any]) -> ModelOutput:
        enc = self.encoder(batch)
        bb = self.backbone(enc, batch)
        return self.head(bb, enc, batch)

    def init_from_checkpoint(
        self,
        ckpt_path: Union[str, Path],
        allowed_fresh: Optional[Iterable[str]] = ALLOWED_INIT_FRESH,
        *,
        strict: bool = False,
        map_location: Union[str, torch.device] = "cpu",
    ) -> Dict[str, List[str]]:
        """Safely warm-start or reload weights from a checkpoint file.

        Any missing model key not matching ``allowed_fresh`` raises :class:`ContractViolationError`
        (preventing silent random re-initialization of trunk weights).
        """
        path = Path(ckpt_path)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        payload = torch.load(path, map_location=map_location, weights_only=False)
        if isinstance(payload, Mapping):
            if "model" in payload and isinstance(payload["model"], Mapping):
                src_sd = payload["model"]
            elif "state_dict" in payload and isinstance(payload["state_dict"], Mapping):
                src_sd = payload["state_dict"]
            else:
                src_sd = payload
        else:
            raise ContractViolationError(f"Unrecognized checkpoint payload type: {type(payload).__name__}")

        if strict:
            self.load_state_dict(src_sd, strict=True)
            return {"loaded": sorted(src_sd.keys()), "fresh": [], "unexpected": []}

        own_sd = self.state_dict()
        loaded: List[str] = []
        fresh: List[str] = []
        disallowed_missing: List[str] = []
        shape_mismatches: List[str] = []
        unexpected = sorted(k for k in src_sd.keys() if k not in own_sd)

        to_load: Dict[str, Tensor] = {}
        for k, dst_t in own_sd.items():
            # Non-learned causal schema index buffers MUST stay bound to the target model's caus_schema.
            if k.endswith((".bd_always_idx", ".prv_drop_idx")):
                fresh.append(k)
                continue
            if k not in src_sd:
                if allowed_fresh is not None and not _is_key_allowed_fresh(k, allowed_fresh):
                    disallowed_missing.append(k)
                else:
                    fresh.append(k)
                continue
            src_t = src_sd[k]
            if not torch.is_tensor(src_t) or tuple(src_t.shape) != tuple(dst_t.shape):
                if allowed_fresh is not None and _is_key_allowed_fresh(k, allowed_fresh):
                    fresh.append(k)
                else:
                    shape_mismatches.append(
                        f"{k}: ckpt={tuple(src_t.shape) if torch.is_tensor(src_t) else type(src_t)} vs model={tuple(dst_t.shape)}"
                    )
                continue
            to_load[k] = src_t
            loaded.append(k)

        if disallowed_missing or shape_mismatches:
            raise ContractViolationError(
                f"init_from_checkpoint blocked for {path}: "
                f"disallowed_missing={disallowed_missing[:10]} (total {len(disallowed_missing)}), "
                f"shape_mismatches={shape_mismatches[:10]} (total {len(shape_mismatches)})"
            )

        self.load_state_dict(to_load, strict=False)
        return {"loaded": sorted(loaded), "fresh": sorted(fresh), "unexpected": unexpected}


def build_model(
    config: ExperimentConfig,
    caus_stats: Optional[np.ndarray] = None,
    caus_schema: Optional[Any] = None,
    extra_dims: Optional[Mapping[str, int]] = None,
) -> RankerModel:
    """Validate ``config`` and construct a complete :class:`RankerModel`."""
    config.validate()
    encoder = InputEncoder(
        config=config,
        caus_stats=caus_stats,
        caus_schema=caus_schema,
        extra_dims=extra_dims,
    )
    backbone_kw = dict(config.model.custom_backbone_kwargs)
    backbone = ARCHITECTURES.create(config.model.arch, config=config, **backbone_kw)
    head = FP32OutputHead(config=config)
    return RankerModel(config=config, encoder=encoder, backbone=backbone, head=head)


__all__ = [
    "ModelOutput",
    "FP32OutputHead",
    "RankerModel",
    "build_model",
]
