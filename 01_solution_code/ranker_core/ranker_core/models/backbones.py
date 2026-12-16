"""All 7 orthogonal ranking backbones registered in ``ARCHITECTURES``.

Registered architectures:
  1. ``ranker_v3``: Pre-LN Cross-Attn + Self-Attn + FFN ``CandLayer`` with optional ``QueryGate``.
  2. ``joint``: Unified bidirectional ``[USER, HIST, CANDS]`` Transformer (``JointBlock``).
  3. ``alt_v3``: ``MaskedHistTCN`` + dual-scale user pool + ``SetCompV3`` (ZERO candidate QKV).
  4. ``diff``: ``MaskedHistTCN`` + QK-Norm xattn + Differential Candidate Self-Attention.
  5. ``slotsub``: ``MaskedHistTCN`` + QK-Norm xattn + ``K=16`` Induced-Set Slots + ``heads``-generalized Local Substitute Contrast.
  6. ``uf1``: ``UnifiedFlagshipV1`` (Pre-RMSNorm + SwiGLU + Bounded Cosine QK-Norm + 4-quadrant biases).
  7. ``uf2_pf``: ``UnifiedFlagshipV2`` (Masked Hist Conv + Hist Self-Attn + HSTU + HybridRankBlock + Cold-Native PairFormer-2D v2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from ..core.config import ExperimentConfig
from ..core.registry import ARCHITECTURES
from .inputs import EncodedFeed
from .layers import (
    LowRankDCNv2,
    MaskedHistTCN,
    QKNormCrossAttn,
    QKNormSelfAttn,
    QueryGate,
    RMSNorm,
    SwiGLU,
    fp32_autocast_disabled,
)


@dataclass
class BackboneOutput:
    """Output produced by any :class:`BaseBackbone`."""

    xo: Tensor
    xa: Optional[Tensor] = None
    extra_losses: Dict[str, Tensor] = field(default_factory=dict)


class BaseBackbone(nn.Module):
    """Base class for all ranking backbones."""

    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        mcfg = config.model
        self.d = int(mcfg.d)
        self.heads = int(mcfg.heads)
        self.hist_layers = int(mcfg.hist_layers)
        self.cand_layers = int(mcfg.cand_layers)
        self.drop_p = float(mcfg.drop)
        self.aux_layer = int(mcfg.aux_layer)
        self.query_gate = bool(mcfg.query_gate)
        self.grad_ckpt = bool(mcfg.grad_ckpt)
        self.n_beh = len(config.beh_manifolds) + (1 if (mcfg.beh_impute and len(config.beh_manifolds) > 0) else 0)

    def _use_ckpt(self) -> bool:
        return self.grad_ckpt and self.training and torch.is_grad_enabled()

    def forward(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> BackboneOutput:
        raise NotImplementedError


def _compute_ff_dim(d: int, ff_mult: float = 0.0) -> int:
    if ff_mult > 0.0:
        ff = int(round((d * ff_mult) / 64.0)) * 64
    else:
        ff = int(round((8.0 * d / 3.0) / 64.0)) * 64
    return max(ff, 64)


# ======================================================================================
# 1. RANKER_V3 BACKBONE (CandLayer + optional HistEncoder + native QueryGate)
# ======================================================================================
class HistTransformerLayer(nn.Module):
    """Pre-LN history self-attention block with explicit padding masking (batch-invariant)."""

    def __init__(self, d: int, heads: int, drop: float = 0.1, ff: int = 2, query_gate: bool = False) -> None:
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.self_attn = QKNormSelfAttn(d, heads, drop=drop, max_scale=24.0, query_gate=query_gate)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ff * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, mem: Tensor, mpad: Tensor) -> Tensor:
        valid_f = (~mpad)[..., None].to(mem.dtype)
        h = self.n1(mem) * valid_f
        mem = (mem + self.drop(self.self_attn(h, key_padding_mask=mpad))) * valid_f
        mem = (mem + self.drop(self.ff(self.n2(mem)))) * valid_f
        return mem


class CandLayer(nn.Module):
    """Candidate cross-attention to ``mem``, candidate self-attention, and FFN (+ optional ``QueryGate``)."""

    def __init__(
        self,
        d: int,
        heads: int,
        drop: float = 0.1,
        ff: int = 2,
        query_gate: bool = False,
        n_beh: int = 0,
    ) -> None:
        super().__init__()
        self.heads = int(heads)
        self.n_beh = int(n_beh)
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.n3 = nn.LayerNorm(d)
        self.cross = QKNormCrossAttn(d, heads, drop=drop, max_scale=24.0, query_gate=query_gate)
        self.self_ = QKNormSelfAttn(d, heads, drop=drop, max_scale=24.0, query_gate=query_gate)
        self.ff = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ff * d, d))
        self.drop = nn.Dropout(drop)
        if self.n_beh > 0:
            self.w_beh_ch = nn.Parameter(torch.zeros(self.n_beh, self.heads))
            self.w_beh_cc = nn.Parameter(torch.zeros(self.n_beh, self.heads))
        else:
            self.w_beh_ch = None
            self.w_beh_cc = None

    def forward(
        self,
        x: Tensor,
        mem: Tensor,
        cpad: Tensor,
        mpad: Tensor,
        beh_ch_bias: Optional[Tensor] = None,
        beh_cc_bias: Optional[Tensor] = None,
    ) -> Tensor:
        cm_f = (~cpad)[..., None].to(x.dtype)
        B, M, _ = x.shape
        H = mem.shape[1] - 1

        ch_bias: Optional[Tensor] = None
        if self.w_beh_ch is not None and beh_ch_bias is not None and H > 0:
            k = min(beh_ch_bias.shape[1], self.n_beh)
            w = self.w_beh_ch[:k].float() * 10.0
            b_h = torch.einsum("bkmn,kh->bhmn", beh_ch_bias[:, :k].float(), w)
            ch_bias = F.pad(b_h, (1, 0), value=0.0)

        cc_bias: Optional[Tensor] = None
        if self.w_beh_cc is not None and beh_cc_bias is not None:
            k = min(beh_cc_bias.shape[1], self.n_beh)
            w = self.w_beh_cc[:k].float() * 10.0
            cc_bias = torch.einsum("bkmj,kh->bhmj", beh_cc_bias[:, :k].float(), w)

        h = self.n1(x) * cm_f
        x = (x + self.drop(self.cross(h, mem, mpad=mpad, bias=ch_bias))) * cm_f
        h = self.n2(x) * cm_f
        x = (x + self.drop(self.self_(h, key_padding_mask=cpad, bias=cc_bias))) * cm_f
        x = (x + self.drop(self.ff(self.n3(x)))) * cm_f
        return x


@ARCHITECTURES.register("ranker_v3", overwrite=True)
class RankerV3Backbone(BaseBackbone):
    """Standard cross-attention + candidate self-attention ranker backbone."""

    def __init__(self, config: ExperimentConfig, **kwargs: Any) -> None:
        super().__init__(config)
        self.hist = nn.ModuleList(
            [
                HistTransformerLayer(self.d, self.heads, drop=self.drop_p, query_gate=self.query_gate)
                for _ in range(self.hist_layers)
            ]
        )
        self.layers = nn.ModuleList(
            [
                CandLayer(
                    self.d,
                    self.heads,
                    drop=self.drop_p,
                    query_gate=self.query_gate,
                    n_beh=self.n_beh,
                )
                for _ in range(self.cand_layers)
            ]
        )
        self.norm_a = nn.LayerNorm(self.d) if self.aux_layer > 0 else None

    def forward(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> BackboneOutput:
        x = enc.x
        mem = enc.mem
        cpad = enc.cpad
        mpad = enc.mpad

        for hlayer in self.hist:
            if self._use_ckpt():
                mem = _grad_ckpt(hlayer, mem, mpad, use_reentrant=False)
            else:
                mem = hlayer(mem, mpad)

        xa: Optional[Tensor] = None
        for li, layer in enumerate(self.layers):
            if self._use_ckpt():
                x = _grad_ckpt(layer, x, mem, cpad, mpad, enc.beh_ch_bias, enc.beh_cc_bias, use_reentrant=False)
            else:
                x = layer(x, mem, cpad, mpad, beh_ch_bias=enc.beh_ch_bias, beh_cc_bias=enc.beh_cc_bias)
            if self.aux_layer == li + 1 and self.norm_a is not None:
                xa = self.norm_a(x) * (~cpad)[..., None].to(x.dtype)

        return BackboneOutput(xo=x, xa=xa)


# ======================================================================================
# 2. JOINT BACKBONE (Unified Bidirectional [USER, HIST, CANDS] Transformer)
# ======================================================================================
class JointBlock(nn.Module):
    """Bidirectional ``[USER, HIST, CANDS]`` Transformer block with pairwise cross/history biases."""

    def __init__(
        self,
        d: int,
        heads: int,
        drop: float = 0.1,
        ff: int = 2,
        query_gate: bool = False,
        n_beh: int = 0,
    ) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        self.drop_p = float(drop)
        self.n_beh = int(n_beh)

        self.n1 = nn.LayerNorm(self.d)
        self.qkv = nn.Linear(self.d, 3 * self.d)
        self.q_gate = QueryGate(self.d) if query_gate else None
        self.o_proj = nn.Linear(self.d, self.d)
        self.drop = nn.Dropout(self.drop_p)

        self.n2 = nn.LayerNorm(self.d)
        self.ff = nn.Sequential(nn.Linear(self.d, ff * self.d), nn.GELU(), nn.Dropout(self.drop_p), nn.Linear(ff * self.d, self.d))

        self.xb_ch = nn.Parameter(torch.zeros(3, self.heads))
        self.xb_hc = nn.Parameter(torch.zeros(3, self.heads))
        self.w_rep_ch = nn.Parameter(torch.ones(self.heads))
        self.w_rep_hh = nn.Parameter(torch.ones(self.heads))
        self.type_bias = nn.Parameter(torch.zeros(self.heads, 3, 3))
        if self.n_beh > 0:
            self.xb_beh_ch = nn.Parameter(torch.zeros(self.n_beh, self.heads))
            self.xb_beh_hc = nn.Parameter(torch.zeros(self.n_beh, self.heads))
            self.xb_beh_cc = nn.Parameter(torch.zeros(self.n_beh, self.heads))
        else:
            self.xb_beh_ch = None
            self.xb_beh_hc = None
            self.xb_beh_cc = None

    def _build_bias_fp32(
        self,
        B: int,
        H: int,
        M: int,
        sim2_ch: Tensor,
        sim_ch: Tensor,
        same_ch_f: Tensor,
        log_rep: Optional[Tensor],
        valid: Tensor,
        beh_ch_bias: Optional[Tensor],
        beh_cc_bias: Optional[Tensor],
    ) -> Tensor:
        tb = self.type_bias.float()
        b_uu = tb[:, 0:1, 0:1][None].expand(B, self.heads, 1, 1)
        b_uc = tb[:, 0:1, 2:3][None].expand(B, self.heads, 1, M)
        b_cu = tb[:, 2:3, 0:1][None].expand(B, self.heads, M, 1)
        b_cc = tb[:, 2:3, 2:3][None].expand(B, self.heads, M, M)

        if self.xb_beh_cc is not None and beh_cc_bias is not None:
            k = min(beh_cc_bias.shape[1], self.n_beh)
            b_cc = b_cc + torch.einsum("bkmj,kh->bhmj", beh_cc_bias[:, :k].float(), self.xb_beh_cc[:k].float() * 10.0)

        if H > 0:
            b_uh = tb[:, 0:1, 1:2][None].expand(B, self.heads, 1, H)
            b_hu = tb[:, 1:2, 0:1][None].expand(B, self.heads, H, 1)
            b_hh = tb[:, 1:2, 1:2][None].expand(B, self.heads, H, H)

            wch = self.xb_ch.float() * 10.0
            b_ch = (
                tb[:, 2:3, 1:2][None]
                + sim2_ch.float()[:, None] * wch[0][None, :, None, None]
                + sim_ch.float()[:, None] * wch[1][None, :, None, None]
                + same_ch_f.float()[:, None] * wch[2][None, :, None, None]
            )
            if log_rep is not None:
                lr = log_rep.float()
                b_ch = b_ch - lr[:, None, None, :] * self.w_rep_ch.float()[None, :, None, None]
                b_hh = b_hh - lr[:, None, None, :] * self.w_rep_hh.float()[None, :, None, None]

            whc = self.xb_hc.float() * 10.0
            b_hc = (
                tb[:, 1:2, 2:3][None]
                + sim2_ch.transpose(1, 2).float()[:, None] * whc[0][None, :, None, None]
                + sim_ch.transpose(1, 2).float()[:, None] * whc[1][None, :, None, None]
                + same_ch_f.transpose(1, 2).float()[:, None] * whc[2][None, :, None, None]
            )
            if self.xb_beh_ch is not None and self.xb_beh_hc is not None and beh_ch_bias is not None:
                k = min(beh_ch_bias.shape[1], self.n_beh)
                b_ch = b_ch + torch.einsum(
                    "bkmn,kh->bhmn", beh_ch_bias[:, :k].float(), self.xb_beh_ch[:k].float() * 10.0
                )
                b_hc = b_hc + torch.einsum(
                    "bkmn,kh->bhnm", beh_ch_bias[:, :k].float(), self.xb_beh_hc[:k].float() * 10.0
                )

            row_u = torch.cat([b_uu, b_uh, b_uc], dim=-1)
            row_h = torch.cat([b_hu, b_hh, b_hc], dim=-1)
            row_c = torch.cat([b_cu, b_ch, b_cc], dim=-1)
            bias = torch.cat([row_u, row_h, row_c], dim=-2)
        else:
            row_u = torch.cat([b_uu, b_uc], dim=-1)
            row_c = torch.cat([b_cu, b_cc], dim=-1)
            bias = torch.cat([row_u, row_c], dim=-2)
        return bias.clamp(-50.0, 50.0).masked_fill(~valid[:, None, None, :], -1e4)

    def forward(
        self,
        z: Tensor,
        H: int,
        M: int,
        sim2_ch: Tensor,
        sim_ch: Tensor,
        same_ch_f: Tensor,
        log_rep: Optional[Tensor],
        valid: Tensor,
        beh_ch_bias: Optional[Tensor] = None,
        beh_cc_bias: Optional[Tensor] = None,
    ) -> Tensor:
        B, L, D = z.shape
        vf = valid[..., None].to(z.dtype)
        x = self.n1(z) * vf
        with fp32_autocast_disabled(z):
            xf = x.float()
            qkv = F.linear(xf, self.qkv.weight.float(), self.qkv.bias.float()).view(B, L, 3, self.heads, self.dh)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            bias = self._build_bias_fp32(
                B, H, M, sim2_ch, sim_ch, same_ch_f, log_rep, valid, beh_ch_bias, beh_cc_bias
            )
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, dropout_p=self.drop_p if self.training else 0.0
            )
            out_flat = out.transpose(1, 2).contiguous().view(B, L, D)
            if self.q_gate is not None:
                out_flat = self.q_gate(out_flat, xf)
            out_proj = F.linear(out_flat.float(), self.o_proj.weight.float(), self.o_proj.bias.float())

        z = (z + self.drop(out_proj.to(z.dtype))) * vf
        z = (z + self.drop(self.ff(self.n2(z)))) * vf
        return z


@ARCHITECTURES.register("joint", overwrite=True)
class JointBackbone(BaseBackbone):
    """Unified bidirectional ``[USER, HIST, CANDS]`` Transformer backbone."""

    def __init__(self, config: ExperimentConfig, **kwargs: Any) -> None:
        super().__init__(config)
        self.tok_type = nn.Embedding(3, self.d)
        nn.init.normal_(self.tok_type.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [
                JointBlock(
                    d=self.d,
                    heads=self.heads,
                    drop=self.drop_p,
                    ff=2,
                    query_gate=self.query_gate,
                    n_beh=self.n_beh,
                )
                for _ in range(self.cand_layers)
            ]
        )
        self.norm_a = nn.LayerNorm(self.d) if self.aux_layer > 0 else None

    def forward(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> BackboneOutput:
        ctx = enc.ctx
        cm = ctx["cm"]
        hm = ctx["hm"]
        B, M = cm.shape
        H = hm.shape[1]

        xu = ctx["xu"] + self.tok_type.weight[0].to(enc.x.dtype)
        xh = ctx["xh"] + self.tok_type.weight[1].to(enc.x.dtype)
        xc = enc.x + self.tok_type.weight[2].to(enc.x.dtype)

        valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=cm.device), hm, cm], dim=1)
        z = torch.cat([xu[:, None, :], xh, xc], dim=1) * valid[..., None].to(enc.x.dtype)

        sim2_ch = ctx["sim2_ch"]
        sim_ch = enc.sim_ch
        same_ch_f = ctx["same_ch_f"]
        log_rep = ctx["log_rep"]

        xa: Optional[Tensor] = None
        for li, blk in enumerate(self.blocks):
            if self._use_ckpt():
                z = _grad_ckpt(
                    blk,
                    z,
                    H,
                    M,
                    sim2_ch,
                    sim_ch,
                    same_ch_f,
                    log_rep,
                    valid,
                    enc.beh_ch_bias,
                    enc.beh_cc_bias,
                    use_reentrant=False,
                )
            else:
                z = blk(
                    z,
                    H,
                    M,
                    sim2_ch,
                    sim_ch,
                    same_ch_f,
                    log_rep,
                    valid,
                    beh_ch_bias=enc.beh_ch_bias,
                    beh_cc_bias=enc.beh_cc_bias,
                )
            if self.aux_layer == li + 1 and self.norm_a is not None:
                xa = self.norm_a(z[:, 1 + H :]) * cm[..., None].to(z.dtype)

        cand_out = z[:, 1 + H :] * cm[..., None].to(z.dtype)
        return BackboneOutput(xo=cand_out, xa=xa)


# ======================================================================================
# SHARED HELPER FOR TCN-BASED BACKBONES (alt_v3, diff, slotsub)
# ======================================================================================
class _TCNCrossAttnFront(nn.Module):
    """Shared ``MaskedHistTCN`` + dual-scale ``upool`` + Bounded QK-Norm Cross-Attn."""

    def __init__(self, d: int, heads: int, drop: float, query_gate: bool, n_beh: int) -> None:
        super().__init__()
        self.d = int(d)
        self.heads = int(heads)
        self.n_beh = int(n_beh)
        self.hist_tcn = MaskedHistTCN(self.d, drop=drop)
        self.upool = nn.Sequential(nn.Linear(3 * self.d, self.d), nn.GELU())
        self.norm_u = nn.LayerNorm(self.d)
        self.norm_q = nn.LayerNorm(self.d)
        self.xattn = QKNormCrossAttn(self.d, self.heads, drop=drop, max_scale=24.0, query_gate=query_gate)
        self.xdrop = nn.Dropout(drop)
        self.xb = nn.Parameter(torch.zeros(3, self.heads))
        self.w_rep_cross = nn.Parameter(torch.ones(self.heads))
        if self.n_beh > 0:
            self.xb_beh_ch = nn.Parameter(torch.zeros(self.n_beh, self.heads))
        else:
            self.xb_beh_ch = None

    def forward(self, enc: EncodedFeed) -> Tuple[Tensor, Tensor, Tensor]:
        ctx = enc.ctx
        cm = ctx["cm"]
        hm = ctx["hm"]
        B = cm.shape[0]
        H = hm.shape[1]

        h_enc, hmean, hmean8 = self.hist_tcn(ctx["xh_raw"], hm, h_rep=ctx["h_rep"])
        u = self.upool(torch.cat([ctx["u_base"], hmean, hmean8], dim=-1))
        u_norm = self.norm_u(u)

        mem = torch.cat([u_norm[:, None, :], h_enc], dim=1)
        mpad = torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=hm.device), ~hm], dim=1)

        xq = self.norm_q(enc.x) * cm[..., None].to(enc.x.dtype)
        w = self.xb.float() * 10.0
        bias = (
            ctx["sim2_ch"].float()[:, None] * w[0][None, :, None, None]
            + enc.sim_ch.float()[:, None] * w[1][None, :, None, None]
            + ctx["same_ch_f"].float()[:, None] * w[2][None, :, None, None]
        )
        if ctx["log_rep"] is not None and H > 0:
            bias = bias - ctx["log_rep"].float()[:, None, None, :] * self.w_rep_cross.float()[None, :, None, None]
        if self.xb_beh_ch is not None and enc.beh_ch_bias is not None and H > 0:
            k = min(enc.beh_ch_bias.shape[1], self.n_beh)
            bias = bias + torch.einsum("bkmn,kh->bhmn", enc.beh_ch_bias[:, :k].float(), self.xb_beh_ch[:k].float() * 10.0)
        bias_pad = F.pad(bias, (1, 0), value=0.0)

        x = (enc.x + self.xdrop(self.xattn(xq, mem, mpad=mpad, bias=bias_pad))) * cm[..., None].to(enc.x.dtype)
        return x, u, u_norm


# ======================================================================================
# 3. ALT_V3 BACKBONE (MaskedHistTCN + Dual-Scale User Pool + SetCompV3, ZERO QKV!)
# ======================================================================================
class SetCompV3Layer(nn.Module):
    """Exact FP32 set-comparison margins vs ``(mx, mx2, mean, catmax, catmean, cosine-substitute w_cc@hf) + u``."""

    def __init__(self, d: int, drop: float = 0.1) -> None:
        super().__init__()
        self.d = int(d)
        self.norm = nn.LayerNorm(self.d)
        self.gate = nn.Linear(8 * self.d, self.d)
        self.mlp = nn.Sequential(
            nn.Linear(8 * self.d, 2 * self.d),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(2 * self.d, self.d),
        )
        self.drop = nn.Dropout(drop)

    def forward(
        self,
        x: Tensor,
        cm: Tensor,
        cc: Tensor,
        u: Tensor,
        w_cc: Tensor,
        has_nb: Tensor,
    ) -> Tensor:
        h = self.norm(x) * cm[..., None].to(x.dtype)
        B, M, d = h.shape
        with fp32_autocast_disabled(h):
            hf = h.float()
            cmf = cm.float()[..., None]
            neg = -1e4
            hm = hf.masked_fill(~cm[..., None], neg)
            top = hm.topk(min(2, M), dim=1).values
            mx = top[:, :1]
            mx2 = top[:, 1:2] if M >= 2 else mx
            mx2 = torch.where(mx2 <= neg / 2.0, mx, mx2)
            mean = (hf * cmf).sum(dim=1, keepdim=True) / cmf.sum(dim=1, keepdim=True).clamp(min=1.0)

            idx = cc.long().clamp(0, 63)[..., None].expand(B, M, d)
            cmax = torch.full((B, 64, d), neg, dtype=torch.float32, device=hf.device).scatter_reduce(
                1, idx, hm, "amax", include_self=True
            )
            catmax = cmax.gather(1, idx)
            catmax = torch.where(catmax <= neg / 2.0, hf, catmax)

            csum = torch.zeros((B, 64, d), dtype=torch.float32, device=hf.device).scatter_add(1, idx, hf * cmf)
            ccnt = torch.zeros((B, 64, 1), dtype=torch.float32, device=hf.device).scatter_add(
                1, cc.long().clamp(0, 63)[..., None], cmf
            )
            catmean = csum.gather(1, idx) / ccnt.gather(1, cc.long().clamp(0, 63)[..., None]).clamp(min=1.0)

            nb_h = torch.einsum("bmj,bjd->bmd", w_cc.float(), hf)
            diff_nb = (hf - nb_h) * has_nb.float()

            z = (
                torch.cat(
                    [
                        hf,
                        hf - mx,
                        hf - mx2,
                        hf - mean,
                        hf - catmax,
                        hf - catmean,
                        diff_nb,
                        u.float()[:, None, :].expand(B, M, d),
                    ],
                    dim=-1,
                )
                * cmf
            )
        z_t = z.to(h.dtype)
        return (x + self.drop(torch.sigmoid(self.gate(z_t)) * self.mlp(z_t))) * cm[..., None].to(x.dtype)


@ARCHITECTURES.register("alt_v3", overwrite=True)
class AltV3Backbone(BaseBackbone):
    """Cross-topology ``MaskedHistTCN`` + ``SetCompV3`` backbone (ZERO candidate QKV!)."""

    def __init__(self, config: ExperimentConfig, **kwargs: Any) -> None:
        super().__init__(config)
        self.front = _TCNCrossAttnFront(
            self.d, self.heads, drop=self.drop_p, query_gate=self.query_gate, n_beh=self.n_beh
        )
        self.layers = nn.ModuleList([SetCompV3Layer(self.d, drop=self.drop_p) for _ in range(self.cand_layers)])
        self.norm_a = nn.LayerNorm(self.d) if self.aux_layer > 0 else None

    def forward(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> BackboneOutput:
        ctx = enc.ctx
        cm = ctx["cm"]
        cc = ctx["cc"]
        w_cc = ctx["w_cc"]
        has_nb = ctx["has_nb"]

        x, u, _ = self.front(enc)
        xa: Optional[Tensor] = None
        for li, layer in enumerate(self.layers):
            if self._use_ckpt():
                x = _grad_ckpt(layer, x, cm, cc, u, w_cc, has_nb, use_reentrant=False)
            else:
                x = layer(x, cm, cc, u, w_cc, has_nb)
            if self.aux_layer == li + 1 and self.norm_a is not None:
                xa = self.norm_a(x) * cm[..., None].to(x.dtype)
        return BackboneOutput(xo=x, xa=xa)


# ======================================================================================
# 4. DIFF BACKBONE (MaskedHistTCN + QK-Norm xattn + Differential Candidate Self-Attn)
# ======================================================================================
class DiffCandBlock(nn.Module):
    """Differential Candidate Self-Attention: ``SubLN((softmax(Q1 K1^T + B1) - lam * softmax(Q2 K2^T + B2)) @ V)``."""

    def __init__(
        self,
        d: int,
        heads: int,
        drop: float = 0.1,
        ff: int = 2,
        max_scale: float = 24.0,
        query_gate: bool = False,
        n_beh: int = 0,
        sub_ln_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        self.drop_p = float(drop)
        self.max_log_scale = math.log(float(max_scale))
        self.n_beh = int(n_beh)

        self.n1 = nn.LayerNorm(self.d)
        self.q1 = nn.Linear(self.d, self.d, bias=False)
        self.k1 = nn.Linear(self.d, self.d, bias=False)
        self.q2 = nn.Linear(self.d, self.d, bias=False)
        self.k2 = nn.Linear(self.d, self.d, bias=False)
        self.v_proj = nn.Linear(self.d, self.d)
        self.log_scale1 = nn.Parameter(torch.full((1, self.heads, 1, 1), math.log(math.sqrt(self.dh))))
        self.log_scale2 = nn.Parameter(torch.full((1, self.heads, 1, 1), math.log(math.sqrt(self.dh))))
        self.eb1 = nn.Parameter(torch.zeros(3, self.heads))
        self.eb2 = nn.Parameter(torch.zeros(3, self.heads))
        if self.n_beh > 0:
            self.eb_beh1 = nn.Parameter(torch.zeros(self.n_beh, self.heads))
            self.eb_beh2 = nn.Parameter(torch.zeros(self.n_beh, self.heads))
        else:
            self.eb_beh1 = None
            self.eb_beh2 = None
        self.lam_logit = nn.Parameter(torch.zeros(1, self.heads, 1, 1))
        sub_eps = float(sub_ln_eps)
        if not math.isfinite(sub_eps) or sub_eps <= 0.0:
            raise ValueError(f"diff_sub_ln_eps must be finite and > 0, got {sub_ln_eps}")
        self.sub_ln = nn.LayerNorm(self.dh, eps=sub_eps)
        self.q_gate = QueryGate(self.d) if query_gate else None
        self.o_proj = nn.Linear(self.d, self.d)
        self.drop = nn.Dropout(self.drop_p)

        self.n2 = nn.LayerNorm(self.d)
        self.ff = nn.Sequential(nn.Linear(self.d, ff * self.d), nn.GELU(), nn.Dropout(self.drop_p), nn.Linear(ff * self.d, self.d))

    def forward(
        self,
        x: Tensor,
        cm: Tensor,
        S_cc: Tensor,
        same_cc_f: Tensor,
        neg_df1: Tensor,
        beh_cc_bias: Optional[Tensor] = None,
    ) -> Tensor:
        B, M, D = x.shape
        cmf = cm[..., None].to(x.dtype)
        h = self.n1(x) * cmf
        with fp32_autocast_disabled(x):
            hf = h.float()
            q1 = F.linear(hf, self.q1.weight.float()).view(B, M, self.heads, self.dh).transpose(1, 2)
            k1 = F.linear(hf, self.k1.weight.float()).view(B, M, self.heads, self.dh).transpose(1, 2)
            q2 = F.linear(hf, self.q2.weight.float()).view(B, M, self.heads, self.dh).transpose(1, 2)
            k2 = F.linear(hf, self.k2.weight.float()).view(B, M, self.heads, self.dh).transpose(1, 2)
            v = F.linear(hf, self.v_proj.weight.float(), self.v_proj.bias.float()).view(
                B, M, self.heads, self.dh
            ).transpose(1, 2)

            q1 = (
                q1
                * torch.rsqrt((q1 * q1).sum(dim=-1, keepdim=True) + 1e-6)
                * self.log_scale1.float().clamp(-2.0, self.max_log_scale).exp()
            )
            k1 = k1 * torch.rsqrt((k1 * k1).sum(dim=-1, keepdim=True) + 1e-6)
            q2 = (
                q2
                * torch.rsqrt((q2 * q2).sum(dim=-1, keepdim=True) + 1e-6)
                * self.log_scale2.float().clamp(-2.0, self.max_log_scale).exp()
            )
            k2 = k2 * torch.rsqrt((k2 * k2).sum(dim=-1, keepdim=True) + 1e-6)

            w1 = self.eb1.float() * 10.0
            w2 = self.eb2.float() * 10.0
            b1 = (
                S_cc.float()[:, None] * w1[0][None, :, None, None]
                + same_cc_f.float()[:, None] * w1[1][None, :, None, None]
                + neg_df1.float()[:, None] * w1[2][None, :, None, None]
            )
            b2 = (
                S_cc.float()[:, None] * w2[0][None, :, None, None]
                + same_cc_f.float()[:, None] * w2[1][None, :, None, None]
                + neg_df1.float()[:, None] * w2[2][None, :, None, None]
            )
            if self.eb_beh1 is not None and self.eb_beh2 is not None and beh_cc_bias is not None:
                k = min(beh_cc_bias.shape[1], self.n_beh)
                b1 = b1 + torch.einsum("bkmj,kh->bhmj", beh_cc_bias[:, :k].float(), self.eb_beh1[:k].float() * 10.0)
                b2 = b2 + torch.einsum("bkmj,kh->bhmj", beh_cc_bias[:, :k].float(), self.eb_beh2[:k].float() * 10.0)

            b1 = b1.clamp(-50.0, 50.0).masked_fill(~cm[:, None, None, :], -1e4)
            b2 = b2.clamp(-50.0, 50.0).masked_fill(~cm[:, None, None, :], -1e4)

            dp = self.drop_p if self.training else 0.0
            o1 = F.scaled_dot_product_attention(q1, k1, v, attn_mask=b1, dropout_p=dp, scale=1.0)
            o2 = F.scaled_dot_product_attention(q2, k2, v, attn_mask=b2, dropout_p=dp, scale=1.0)
            lam = torch.sigmoid(self.lam_logit.float())
            diff = (
                F.layer_norm(
                    o1 - lam * o2,
                    self.sub_ln.normalized_shape,
                    self.sub_ln.weight.float(),
                    self.sub_ln.bias.float(),
                    self.sub_ln.eps,
                )
                * 0.5
            )
            out_flat = diff.transpose(1, 2).contiguous().view(B, M, D)
            if self.q_gate is not None:
                out_flat = self.q_gate(out_flat, hf)
            out = F.linear(out_flat.float(), self.o_proj.weight.float(), self.o_proj.bias.float())

        x = (x + self.drop(out.to(x.dtype))) * cmf
        x = (x + self.drop(self.ff(self.n2(x)))) * cmf
        return x


@ARCHITECTURES.register("diff", overwrite=True)
class DiffBackbone(BaseBackbone):
    """``MaskedHistTCN`` + Bounded QK-Norm xattn + Differential Candidate Self-Attention."""

    def __init__(self, config: ExperimentConfig, **kwargs: Any) -> None:
        super().__init__(config)
        sub_ln_eps = float(
            kwargs.get(
                "diff_sub_ln_eps",
                config.model.custom_backbone_kwargs.get("diff_sub_ln_eps", 1e-5),
            )
        )
        self.front = _TCNCrossAttnFront(
            self.d, self.heads, drop=self.drop_p, query_gate=self.query_gate, n_beh=self.n_beh
        )
        self.layers = nn.ModuleList(
            [
                DiffCandBlock(
                    d=self.d,
                    heads=self.heads,
                    drop=self.drop_p,
                    ff=2,
                    max_scale=24.0,
                    query_gate=self.query_gate,
                    n_beh=self.n_beh,
                    sub_ln_eps=sub_ln_eps,
                )
                for _ in range(self.cand_layers)
            ]
        )
        self.norm_a = nn.LayerNorm(self.d) if self.aux_layer > 0 else None

    def forward(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> BackboneOutput:
        ctx = enc.ctx
        cm = ctx["cm"]
        S_cc = ctx["sim_cc"]
        same_cc_f = ctx["same_cc_f"]
        neg_df1 = ctx["neg_df1"]

        x, _, _ = self.front(enc)
        xa: Optional[Tensor] = None
        for li, layer in enumerate(self.layers):
            if self._use_ckpt():
                x = _grad_ckpt(layer, x, cm, S_cc, same_cc_f, neg_df1, enc.beh_cc_bias, use_reentrant=False)
            else:
                x = layer(x, cm, S_cc, same_cc_f, neg_df1, beh_cc_bias=enc.beh_cc_bias)
            if self.aux_layer == li + 1 and self.norm_a is not None:
                xa = self.norm_a(x) * cm[..., None].to(x.dtype)
        return BackboneOutput(xo=x, xa=xa)


# ======================================================================================
# 5. SLOTSUB BACKBONE (K=16 Induced-Set Competitive Slots + heads-Generalized Substitute)
# ======================================================================================
class SlotSubBlock(nn.Module):
    """``K=16`` Induced-Set Competitive Slots (O(M*K), ZERO M x M QKV) + ``heads``-generalized Local Substitute Contrast."""

    def __init__(
        self,
        d: int,
        heads: int,
        n_slots: int = 16,
        drop: float = 0.1,
        ff: int = 2,
        max_scale: float = 24.0,
        query_gate: bool = False,
        n_beh: int = 0,
        sub_ln_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        self.n_slots = int(n_slots)
        self.n_beh = int(n_beh)

        self.slots = nn.Parameter(torch.randn(1, self.n_slots, self.d) * 0.02)
        self.u_to_slot = nn.Linear(self.d, self.d)
        self.ns_in = nn.LayerNorm(self.d)
        self.nc_in = nn.LayerNorm(self.d)
        self.s_from_c = QKNormCrossAttn(self.d, self.heads, drop=drop, max_scale=max_scale, query_gate=query_gate)
        self.ns_self = nn.LayerNorm(self.d)
        self.s_self = QKNormSelfAttn(self.d, self.heads, drop=drop, max_scale=max_scale, query_gate=query_gate)
        self.ns_out = nn.LayerNorm(self.d)
        self.c_from_s = QKNormCrossAttn(self.d, self.heads, drop=drop, max_scale=max_scale, query_gate=query_gate)

        # Generalized to ANY `heads` (e.g. 2, 4, 6, 8, 12, 16) — never truncates to 4!
        sim_pattern = [4.0, 12.0, 24.0, 2.0]
        cat_pattern = [0.0, 0.0, 0.0, 4.0]
        tab_pattern = [0.0, 2.0, 4.0, 2.0]
        self.w_sim = nn.Parameter(torch.tensor([sim_pattern[i % 4] for i in range(self.heads)], dtype=torch.float32))
        self.w_cat = nn.Parameter(torch.tensor([cat_pattern[i % 4] for i in range(self.heads)], dtype=torch.float32))
        self.w_tab = nn.Parameter(torch.tensor([tab_pattern[i % 4] for i in range(self.heads)], dtype=torch.float32))
        if self.n_beh > 0:
            self.w_beh_sub = nn.Parameter(torch.zeros(self.n_beh, self.heads))
        else:
            self.w_beh_sub = None
        self.v_sub = nn.Linear(self.d, self.d)
        self.prod_ln = nn.LayerNorm(self.d)

        self.c_fuse = nn.Sequential(nn.LayerNorm(5 * self.d), nn.Linear(5 * self.d, self.d))
        self.drop = nn.Dropout(drop)

        self.nc_ff = nn.LayerNorm(self.d)
        self.c_ff = nn.Sequential(
            nn.Linear(self.d, ff * self.d), nn.GELU(), nn.Dropout(drop), nn.Linear(ff * self.d, self.d)
        )

    def forward(
        self,
        x: Tensor,
        cm: Tensor,
        u_norm: Tensor,
        S_cc: Tensor,
        same_cc_f: Tensor,
        neg_df1: Tensor,
        ok: Tensor,
        has_nb: Tensor,
        beh_cc_bias: Optional[Tensor] = None,
    ) -> Tensor:
        B, M, D = x.shape
        nh, dh = self.heads, self.dh
        cmf = cm[..., None].to(x.dtype)
        hq = self.nc_in(x) * cmf

        s = self.slots.expand(B, -1, -1) + self.u_to_slot(u_norm)[:, None, :]
        s = s + self.drop(self.s_from_c(self.ns_in(s), hq, mpad=~cm))
        s = s + self.drop(self.s_self(self.ns_self(s), key_padding_mask=None))
        sm = self.c_from_s(hq, self.ns_out(s), mpad=None)

        with fp32_autocast_disabled(hq):
            hf = hq.float()
            e_logit = (
                S_cc.float()[..., None] * self.w_sim.float()
                + same_cc_f.float()[..., None] * self.w_cat.float()
                + neg_df1.float()[..., None] * self.w_tab.float()
            )
            if self.w_beh_sub is not None and beh_cc_bias is not None:
                k = min(beh_cc_bias.shape[1], self.n_beh)
                e_logit = e_logit + torch.einsum(
                    "bkmj,kh->bmjh", beh_cc_bias[:, :k].float(), self.w_beh_sub[:k].float() * 10.0
                )
            e_logit = e_logit.clamp(-50.0, 50.0).masked_fill(~ok[..., None], -1e4)
            A = torch.softmax(e_logit, dim=2) * ok[..., None].float()
            V = F.linear(hf, self.v_sub.weight.float(), self.v_sub.bias.float()).view(B, M, nh, dh)
            nb_v = torch.einsum("bmjn,bjnv->bmnv", A, V)
            diff_sub = (V - nb_v).reshape(B, M, D) * has_nb.float()
            prod_raw = (V * nb_v).reshape(B, M, D)
            prod_sub = (
                F.layer_norm(
                    prod_raw,
                    self.prod_ln.normalized_shape,
                    self.prod_ln.weight.float(),
                    self.prod_ln.bias.float(),
                    self.prod_ln.eps,
                )
                * has_nb.float()
            )

        comb = torch.cat([sm, hq - sm, hq * sm, diff_sub.to(hq.dtype), prod_sub.to(hq.dtype)], dim=-1)
        x = (x + self.drop(self.c_fuse(comb))) * cmf
        x = (x + self.drop(self.c_ff(self.nc_ff(x)))) * cmf
        return x


@ARCHITECTURES.register("slotsub", overwrite=True)
class SlotSubBackbone(BaseBackbone):
    """``MaskedHistTCN`` + Bounded QK-Norm xattn + Induced-Set Slots + Local Substitute Contrast."""

    def __init__(self, config: ExperimentConfig, n_slots: int = 16, **kwargs: Any) -> None:
        super().__init__(config)
        self.front = _TCNCrossAttnFront(
            self.d, self.heads, drop=self.drop_p, query_gate=self.query_gate, n_beh=self.n_beh
        )
        self.layers = nn.ModuleList(
            [
                SlotSubBlock(
                    d=self.d,
                    heads=self.heads,
                    n_slots=int(n_slots),
                    drop=self.drop_p,
                    ff=2,
                    max_scale=24.0,
                    query_gate=self.query_gate,
                    n_beh=self.n_beh,
                )
                for _ in range(self.cand_layers)
            ]
        )
        self.norm_a = nn.LayerNorm(self.d) if self.aux_layer > 0 else None

    def forward(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> BackboneOutput:
        ctx = enc.ctx
        cm = ctx["cm"]
        S_cc = ctx["sim_cc"]
        same_cc_f = ctx["same_cc_f"]
        neg_df1 = ctx["neg_df1"]
        ok = ctx["ok_cc"]
        has_nb = ctx["has_nb"]

        x, _, u_norm = self.front(enc)
        xa: Optional[Tensor] = None
        for li, layer in enumerate(self.layers):
            if self._use_ckpt():
                x = _grad_ckpt(
                    layer, x, cm, u_norm, S_cc, same_cc_f, neg_df1, ok, has_nb, enc.beh_cc_bias, use_reentrant=False
                )
            else:
                x = layer(x, cm, u_norm, S_cc, same_cc_f, neg_df1, ok, has_nb, beh_cc_bias=enc.beh_cc_bias)
            if self.aux_layer == li + 1 and self.norm_a is not None:
                xa = self.norm_a(x) * cm[..., None].to(x.dtype)
        return BackboneOutput(xo=x, xa=xa)


# ======================================================================================
# 6. UF1 BACKBONE (UnifiedFlagshipV1: Pre-RMSNorm + SwiGLU + Bounded Cosine QK-Norm + 4-Quad Biases)
# ======================================================================================
class UnifiedFlagshipV1Block(nn.Module):
    """Pre-RMSNorm + Bounded Cosine QK-Norm FP32 SDPA + SwiGLU FFN over ``[USER, HIST, CAND]``."""

    def __init__(
        self,
        d: int,
        heads: int,
        ff_dim: int,
        drop: float = 0.1,
        n_layers: int = 6,
        max_scale: float = 24.0,
        n_beh: int = 0,
        query_gate: bool = False,
    ) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        self.drop_p = float(drop)
        self.max_log_scale = math.log(float(max_scale))
        self.n_beh = int(n_beh)

        self.n1 = RMSNorm(self.d)
        self.q_proj = nn.Linear(self.d, self.d, bias=False)
        self.k_proj = nn.Linear(self.d, self.d, bias=False)
        self.v_proj = nn.Linear(self.d, self.d)
        self.q_gate = QueryGate(self.d) if query_gate else None
        self.o_proj = nn.Linear(self.d, self.d)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(max(2 * int(n_layers), 1)))
        nn.init.zeros_(self.o_proj.bias)

        self.log_scale = nn.Parameter(torch.full((1, self.heads, 1, 1), math.log(math.sqrt(self.dh))))
        self.drop = nn.Dropout(self.drop_p)

        self.n2 = RMSNorm(self.d)
        self.ff = SwiGLU(self.d, ff_dim, drop=self.drop_p, n_layers=n_layers)

        self.type_bias = nn.Parameter(torch.zeros(self.heads, 3, 3))
        self.xb_ch = nn.Parameter(torch.zeros(3, self.heads))
        self.xb_hc = nn.Parameter(torch.zeros(3, self.heads))
        self.xb_cc = nn.Parameter(torch.zeros(4, self.heads))
        self.w_rep_ch = nn.Parameter(torch.ones(self.heads))
        self.w_rep_hh = nn.Parameter(torch.ones(self.heads))
        self.decay_hh = nn.Parameter(torch.zeros(self.heads))
        if self.n_beh > 0:
            self.xb_beh_ch = nn.Parameter(torch.zeros(self.n_beh, self.heads))
            self.xb_beh_hc = nn.Parameter(torch.zeros(self.n_beh, self.heads))
            self.xb_beh_cc = nn.Parameter(torch.zeros(self.n_beh, self.heads))
        else:
            self.xb_beh_ch = None
            self.xb_beh_hc = None
            self.xb_beh_cc = None

    def _build_bias_fp32(
        self,
        B: int,
        H: int,
        M: int,
        sim2_ch: Tensor,
        sim_ch: Tensor,
        same_ch_f: Tensor,
        sim2_cc: Tensor,
        sim_cc: Tensor,
        same_cc_f: Tensor,
        neg_df1: Tensor,
        log_rep: Optional[Tensor],
        hh_dist: Optional[Tensor],
        valid: Tensor,
        beh_ch_bias: Optional[Tensor],
        beh_cc_bias: Optional[Tensor],
    ) -> Tensor:
        tb = self.type_bias.float()
        b_uu = tb[:, 0:1, 0:1][None].expand(B, self.heads, 1, 1)
        b_uc = tb[:, 0:1, 2:3][None].expand(B, self.heads, 1, M)
        b_cu = tb[:, 2:3, 0:1][None].expand(B, self.heads, M, 1)

        wcc = self.xb_cc.float() * 10.0
        b_cc = (
            tb[:, 2:3, 2:3][None]
            + sim2_cc.float()[:, None] * wcc[0][None, :, None, None]
            + sim_cc.float()[:, None] * wcc[1][None, :, None, None]
            + same_cc_f.float()[:, None] * wcc[2][None, :, None, None]
            + neg_df1.float()[:, None] * wcc[3][None, :, None, None]
        )
        if self.xb_beh_cc is not None and beh_cc_bias is not None:
            k = min(beh_cc_bias.shape[1], self.n_beh)
            b_cc = b_cc + torch.einsum("bkmj,kh->bhmj", beh_cc_bias[:, :k].float(), self.xb_beh_cc[:k].float() * 10.0)

        if H > 0:
            b_uh = tb[:, 0:1, 1:2][None].expand(B, self.heads, 1, H)
            b_hu = tb[:, 1:2, 0:1][None].expand(B, self.heads, H, 1)
            b_hh = tb[:, 1:2, 1:2][None].expand(B, self.heads, H, H)
            if hh_dist is not None:
                b_hh = b_hh - hh_dist[None, None, :, :] * F.softplus(self.decay_hh.float())[None, :, None, None]
            if log_rep is not None:
                b_hh = b_hh - log_rep.float()[:, None, None, :] * self.w_rep_hh.float()[None, :, None, None]

            wch = self.xb_ch.float() * 10.0
            b_ch = (
                tb[:, 2:3, 1:2][None]
                + sim2_ch.float()[:, None] * wch[0][None, :, None, None]
                + sim_ch.float()[:, None] * wch[1][None, :, None, None]
                + same_ch_f.float()[:, None] * wch[2][None, :, None, None]
            )
            if log_rep is not None:
                b_ch = b_ch - log_rep.float()[:, None, None, :] * self.w_rep_ch.float()[None, :, None, None]

            whc = self.xb_hc.float() * 10.0
            b_hc = (
                tb[:, 1:2, 2:3][None]
                + sim2_ch.transpose(1, 2).float()[:, None] * whc[0][None, :, None, None]
                + sim_ch.transpose(1, 2).float()[:, None] * whc[1][None, :, None, None]
                + same_ch_f.transpose(1, 2).float()[:, None] * whc[2][None, :, None, None]
            )

            if self.xb_beh_ch is not None and self.xb_beh_hc is not None and beh_ch_bias is not None:
                k = min(beh_ch_bias.shape[1], self.n_beh)
                b_ch = b_ch + torch.einsum(
                    "bkmn,kh->bhmn", beh_ch_bias[:, :k].float(), self.xb_beh_ch[:k].float() * 10.0
                )
                b_hc = b_hc + torch.einsum(
                    "bkmn,kh->bhnm", beh_ch_bias[:, :k].float(), self.xb_beh_hc[:k].float() * 10.0
                )

            row_u = torch.cat([b_uu, b_uh, b_uc], dim=-1)
            row_h = torch.cat([b_hu, b_hh, b_hc], dim=-1)
            row_c = torch.cat([b_cu, b_ch, b_cc], dim=-1)
            bias = torch.cat([row_u, row_h, row_c], dim=-2)
        else:
            row_u = torch.cat([b_uu, b_uc], dim=-1)
            row_c = torch.cat([b_cu, b_cc], dim=-1)
            bias = torch.cat([row_u, row_c], dim=-2)

        return bias.clamp(-50.0, 50.0).masked_fill(~valid[:, None, None, :], -1e4)

    def forward(
        self,
        z: Tensor,
        H: int,
        M: int,
        sim2_ch: Tensor,
        sim_ch: Tensor,
        same_ch_f: Tensor,
        sim2_cc: Tensor,
        sim_cc: Tensor,
        same_cc_f: Tensor,
        neg_df1: Tensor,
        log_rep: Optional[Tensor],
        hh_dist: Optional[Tensor],
        valid: Tensor,
        beh_ch_bias: Optional[Tensor] = None,
        beh_cc_bias: Optional[Tensor] = None,
    ) -> Tensor:
        B, S, D = z.shape
        vf = valid[..., None].to(z.dtype)
        x = self.n1(z) * vf
        dp = self.drop_p if self.training else 0.0

        with fp32_autocast_disabled(z):
            xf = x.float()
            bias_fp32 = self._build_bias_fp32(
                B,
                H,
                M,
                sim2_ch,
                sim_ch,
                same_ch_f,
                sim2_cc,
                sim_cc,
                same_cc_f,
                neg_df1,
                log_rep,
                hh_dist,
                valid,
                beh_ch_bias,
                beh_cc_bias,
            )
            q = F.linear(xf, self.q_proj.weight.float()).view(B, S, self.heads, self.dh).transpose(1, 2)
            k = F.linear(xf, self.k_proj.weight.float()).view(B, S, self.heads, self.dh).transpose(1, 2)
            v = F.linear(xf, self.v_proj.weight.float(), self.v_proj.bias.float()).view(
                B, S, self.heads, self.dh
            ).transpose(1, 2)
            qf = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
            kf = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            sc = self.log_scale.float().clamp(-2.0, self.max_log_scale).exp()
            out = F.scaled_dot_product_attention(qf * sc, kf, v, attn_mask=bias_fp32, dropout_p=dp, scale=1.0)
            out_flat = out.transpose(1, 2).contiguous().view(B, S, D)
            if self.q_gate is not None:
                out_flat = self.q_gate(out_flat, xf)
            out_proj = F.linear(out_flat.float(), self.o_proj.weight.float(), self.o_proj.bias.float())

        z = (z + self.drop(out_proj.to(z.dtype))) * vf
        z = (z + self.drop(self.ff(self.n2(z)))) * vf
        return z


@ARCHITECTURES.register("uf1", overwrite=True)
class UnifiedFlagshipV1Backbone(BaseBackbone):
    """``UnifiedFlagshipV1``: Pre-RMSNorm + SwiGLU + Bounded Cosine QK-Norm + 4-quadrant biases."""

    def __init__(self, config: ExperimentConfig, ff_mult: float = 0.0, **kwargs: Any) -> None:
        super().__init__(config)
        ff_dim = _compute_ff_dim(self.d, ff_mult=ff_mult)
        self.tok_type = nn.Embedding(3, self.d)
        nn.init.normal_(self.tok_type.weight, std=0.02)
        self.blocks = nn.ModuleList(
            [
                UnifiedFlagshipV1Block(
                    d=self.d,
                    heads=self.heads,
                    ff_dim=ff_dim,
                    drop=self.drop_p,
                    n_layers=self.cand_layers,
                    max_scale=24.0,
                    n_beh=self.n_beh,
                    query_gate=self.query_gate,
                )
                for _ in range(self.cand_layers)
            ]
        )
        self.norm_a = RMSNorm(self.d) if self.aux_layer > 0 else None

    def forward(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> BackboneOutput:
        ctx = enc.ctx
        cm = ctx["cm"]
        hm = ctx["hm"]
        B, M = cm.shape
        H = hm.shape[1]

        xu = ctx["xu"] + self.tok_type.weight[0].to(enc.x.dtype)
        xh = ctx["xh"] + self.tok_type.weight[1].to(enc.x.dtype)
        xc = enc.x + self.tok_type.weight[2].to(enc.x.dtype)

        valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=cm.device), hm, cm], dim=1)
        z = torch.cat([xu[:, None, :], xh, xc], dim=1) * valid[..., None].to(enc.x.dtype)

        xa: Optional[Tensor] = None
        for li, blk in enumerate(self.blocks):
            if self._use_ckpt():
                z = _grad_ckpt(
                    blk,
                    z,
                    H,
                    M,
                    ctx["sim2_ch"],
                    enc.sim_ch,
                    ctx["same_ch_f"],
                    ctx["sim2_cc"],
                    ctx["sim_cc"],
                    ctx["same_cc_f"],
                    ctx["neg_df1"],
                    ctx["log_rep"],
                    ctx["hh_dist"],
                    valid,
                    enc.beh_ch_bias,
                    enc.beh_cc_bias,
                    use_reentrant=False,
                )
            else:
                z = blk(
                    z,
                    H,
                    M,
                    ctx["sim2_ch"],
                    enc.sim_ch,
                    ctx["same_ch_f"],
                    ctx["sim2_cc"],
                    ctx["sim_cc"],
                    ctx["same_cc_f"],
                    ctx["neg_df1"],
                    ctx["log_rep"],
                    ctx["hh_dist"],
                    valid,
                    beh_ch_bias=enc.beh_ch_bias,
                    beh_cc_bias=enc.beh_cc_bias,
                )
            if self.aux_layer == li + 1 and self.norm_a is not None:
                xa = self.norm_a(z[:, 1 + H :]) * cm[..., None].to(z.dtype)

        cand_out = z[:, 1 + H :] * cm[..., None].to(z.dtype)
        return BackboneOutput(xo=cand_out, xa=xa)


# ======================================================================================
# 7. UF2_PF BACKBONE (UnifiedFlagshipV2 + HSTU + Cold-Native PairFormer-2D v2)
# ======================================================================================
class MaskedHistConvBlock(nn.Module):
    """Multi-scale 1D temporal convolution (k=3 + k=7) over history sequence, strictly masked by ``hm``."""

    def __init__(self, d: int, drop: float = 0.1, n_layers: int = 2) -> None:
        super().__init__()
        self.norm = RMSNorm(d)
        h1 = d // 2
        h2 = d - h1
        self.conv3 = nn.Conv1d(d, h1, kernel_size=3, padding=1)
        self.conv7 = nn.Conv1d(d, h2, kernel_size=7, padding=3)
        self.mix = nn.Linear(d, d)
        nn.init.normal_(self.mix.weight, mean=0.0, std=0.02 / math.sqrt(max(2 * int(n_layers), 1)))
        nn.init.zeros_(self.mix.bias)
        self.drop = nn.Dropout(drop)

    def forward(self, xh: Tensor, hm: Tensor) -> Tensor:
        if xh.shape[1] == 0:
            return xh
        hmf = hm[..., None].to(xh.dtype)
        h = (self.norm(xh) * hmf).transpose(1, 2)
        c = torch.cat([self.conv3(h), self.conv7(h)], dim=1).transpose(1, 2)
        out = self.mix(F.silu(c))
        return (xh + self.drop(out)) * hmf


class HistSelfAttnBlock(nn.Module):
    """Pre-RMSNorm Bounded-Cosine QK-Norm FP32 SDPA + SwiGLU over ``[USER (1), HIST (H)]``."""

    def __init__(
        self,
        d: int,
        heads: int,
        ff_dim: int,
        drop: float = 0.1,
        n_layers: int = 1,
        max_scale: float = 24.0,
        query_gate: bool = False,
    ) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        self.drop_p = float(drop)
        self.max_log_scale = math.log(float(max_scale))

        self.n1 = RMSNorm(self.d)
        self.q_proj = nn.Linear(self.d, self.d, bias=False)
        self.k_proj = nn.Linear(self.d, self.d, bias=False)
        self.v_proj = nn.Linear(self.d, self.d)
        self.q_gate = QueryGate(self.d) if query_gate else None
        self.o_proj = nn.Linear(self.d, self.d)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(max(2 * int(n_layers), 1)))
        nn.init.zeros_(self.o_proj.bias)
        self.log_scale = nn.Parameter(torch.full((1, self.heads, 1, 1), math.log(math.sqrt(self.dh))))
        self.drop = nn.Dropout(self.drop_p)

        self.n2 = RMSNorm(self.d)
        self.ff = SwiGLU(self.d, ff_dim, drop=self.drop_p, n_layers=max(int(n_layers), 1))

        self.type_bias = nn.Parameter(torch.zeros(self.heads, 2, 2))
        self.w_rep_hh = nn.Parameter(torch.ones(self.heads))
        self.decay_hh = nn.Parameter(torch.zeros(self.heads))

    def _build_bias_fp32(
        self,
        B: int,
        H: int,
        log_rep: Optional[Tensor],
        hh_dist: Optional[Tensor],
        mem_valid: Tensor,
    ) -> Tensor:
        tb = self.type_bias.float()
        b_uu = tb[:, 0:1, 0:1][None].expand(B, self.heads, 1, 1)
        if H > 0:
            b_uh = tb[:, 0:1, 1:2][None].expand(B, self.heads, 1, H)
            b_hu = tb[:, 1:2, 0:1][None].expand(B, self.heads, H, 1)
            b_hh = tb[:, 1:2, 1:2][None].expand(B, self.heads, H, H)
            if hh_dist is not None:
                b_hh = b_hh - hh_dist[None, None, :, :] * F.softplus(self.decay_hh.float())[None, :, None, None]
            if log_rep is not None:
                b_hh = b_hh - log_rep.float()[:, None, None, :] * self.w_rep_hh.float()[None, :, None, None]
            bias = torch.cat([torch.cat([b_uu, b_uh], dim=-1), torch.cat([b_hu, b_hh], dim=-1)], dim=-2)
        else:
            bias = b_uu
        return bias.clamp(-50.0, 50.0).masked_fill(~mem_valid[:, None, None, :], -1e4)

    def forward(
        self,
        mem: Tensor,
        H: int,
        log_rep: Optional[Tensor],
        hh_dist: Optional[Tensor],
        mem_valid: Tensor,
    ) -> Tensor:
        B, S, D = mem.shape
        mvf = mem_valid[..., None].to(mem.dtype)
        x = self.n1(mem) * mvf
        dp = self.drop_p if self.training else 0.0
        with fp32_autocast_disabled(mem):
            xf = x.float()
            bias_fp32 = self._build_bias_fp32(B, H, log_rep, hh_dist, mem_valid)
            q = F.linear(xf, self.q_proj.weight.float()).view(B, S, self.heads, self.dh).transpose(1, 2)
            k = F.linear(xf, self.k_proj.weight.float()).view(B, S, self.heads, self.dh).transpose(1, 2)
            v = F.linear(xf, self.v_proj.weight.float(), self.v_proj.bias.float()).view(
                B, S, self.heads, self.dh
            ).transpose(1, 2)
            qf = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
            kf = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            sc = self.log_scale.float().clamp(-2.0, self.max_log_scale).exp()
            out = F.scaled_dot_product_attention(qf * sc, kf, v, attn_mask=bias_fp32, dropout_p=dp, scale=1.0)
            out_flat = out.transpose(1, 2).contiguous().view(B, S, D)
            if self.q_gate is not None:
                out_flat = self.q_gate(out_flat, xf)
            out_proj = F.linear(out_flat.float(), self.o_proj.weight.float(), self.o_proj.bias.float())

        mem = (mem + self.drop(out_proj.to(mem.dtype))) * mvf
        mem = (mem + self.drop(self.ff(self.n2(mem)))) * mvf
        return mem


def _build_pf_edges(
    enc: EncodedFeed,
    use_v2: bool,
) -> Tuple[Optional[Tensor], Tensor]:
    """Build PairFormer-2D ``e_ch`` (10 or 11 channels) and ``e_cc`` (8 or 13 cold-native channels)."""
    ctx = enc.ctx
    cm = ctx["cm"]
    hm = ctx["hm"]
    B, M = cm.shape
    H = hm.shape[1]
    dev = cm.device
    ok_cc = ctx["ok_cc"]
    ok_f = ok_cc.float()
    per_m: List[Dict[str, Any]] = ctx["beh_per_manifold"]

    def _m_ch(idx: int) -> Tensor:
        if idx < len(per_m):
            return per_m[idx]["sim_ch"].float()
        return torch.zeros((B, M, H), dtype=torch.float32, device=dev)

    def _m_cc(idx: int) -> Tensor:
        if idx < len(per_m):
            return per_m[idx]["sim_cc"].float()
        return torch.zeros((B, M, M), dtype=torch.float32, device=dev)

    def _m_rec6(idx: int) -> Optional[Tensor]:
        if idx < len(per_m):
            return per_m[idx]["u_rec6"].float()
        return None

    def _m_cb_ok(idx: int) -> Tensor:
        if idx < len(per_m):
            return per_m[idx]["cb_ok"].bool()
        return torch.zeros((B, M), dtype=torch.bool, device=dev)

    def _m_hb_ok(idx: int) -> Tensor:
        if idx < len(per_m):
            return per_m[idx]["hb_ok"].bool()
        return torch.zeros((B, H), dtype=torch.bool, device=dev)

    e_ch: Optional[Tensor] = None
    if H > 0:
        b1_ch, b2_ch, b3_ch = _m_ch(0), _m_ch(1), _m_ch(2)
        with torch.no_grad():
            h_pos = (torch.log1p(torch.arange(H, device=dev, dtype=torch.float32)) / 5.5)[None, None, :].expand(
                B, M, H
            )
            et = ctx["et"]
            et_hi_f = ((et == 6) | (et == 8) | (et == 10)).float()[:, None, :].expand(B, M, H)
            et1_f = (et == 1).float()[:, None, :].expand(B, M, H)
            ok_any = torch.zeros((B, M, H), dtype=torch.bool, device=dev)
            for idx in range(min(3, len(per_m))):
                ok_any = ok_any | (_m_cb_ok(idx)[:, :, None] & _m_hb_ok(idx)[:, None, :])
            pair_mask = (cm[:, :, None] & hm[:, None, :]).float()

        ch_list = [
            enc.sim_ch.float(),
            ctx["sim2_ch"].float(),
            b1_ch,
            b2_ch,
            b3_ch,
            ctx["same_ch_f"].float(),
            h_pos,
            et_hi_f,
            et1_f,
            ok_any.float(),
        ]
        if use_v2:
            ch_list.append(ctx["h_is_pre_f"][:, None, :].expand(B, M, H))
        e_ch = torch.stack(ch_list, dim=-1) * pair_mask[..., None]

    # Build e_cc (8 base + 5 cold-native in v2)
    z_mm = torch.zeros((B, M, M), dtype=torch.float32, device=dev)
    b2_cc = _m_cc(1)
    b3_cc = _m_cc(2)
    r2 = _m_rec6(1)
    r3 = _m_rec6(2)
    d_r2 = ((r2[:, :, None] - r2[:, None, :]) * ok_f) if r2 is not None else z_mm
    d_r3 = ((r3[:, :, None] - r3[:, None, :]) * ok_f) if r3 is not None else z_mm
    sc_b3 = ctx["same_cc_f"].float() * b3_cc

    with torch.no_grad():
        c1 = _m_cb_ok(0).float()
        c2 = _m_cb_ok(1).float()
        c3 = _m_cb_ok(2).float()
        any_c = ((c1 > 0.5) | (c2 > 0.5) | (c3 > 0.5)).float()
        d_c1 = (c1[:, :, None] - c1[:, None, :]) * ok_f
        d_c2 = (c2[:, :, None] - c2[:, None, :]) * ok_f
        both_cold = ((1.0 - any_c[:, :, None]) * (1.0 - any_c[:, None, :])) * ok_f

    cc_list = [b2_cc, b3_cc, d_r2, d_r3, sc_b3, d_c1, d_c2, both_cold]
    if use_v2:
        with torch.no_grad():
            ff = ctx["f"].float()
            f1, f4, f5 = ff[..., 0], ff[..., 3], ff[..., 4]
            df5 = (f5[:, :, None] - f5[:, None, :]).clamp(-4.0, 4.0) * ok_f
            adf4 = (f4[:, :, None] - f4[:, None, :]).abs().clamp(0.0, 4.0) * ok_f
            adf1 = (f1[:, :, None] - f1[:, None, :]).abs().clamp(0.0, 4.0) * ok_f
        cc_list += [ctx["sim_cc"].float(), ctx["same_cc_f"].float(), df5, adf4, adf1]
    e_cc = torch.stack(cc_list, dim=-1) * ok_f[..., None]
    return e_ch, e_cc


class HybridRankBlock(nn.Module):
    """UnifiedFlagshipV2 Hybrid Candidate Block with HSTU + Signed-Diff [C<->C] + Cold-Native PairFormer-2D v2."""

    def __init__(
        self,
        d: int,
        heads: int,
        ff_dim: int,
        drop: float = 0.1,
        n_layers: int = 6,
        max_scale: float = 24.0,
        n_beh: int = 0,
        hstu: bool = True,
        query_gate: bool = False,
        use_pf: bool = True,
        use_pf_v2: bool = True,
        pf_ch_dim: int = 16,
        pf_cc_dim: int = 16,
    ) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        self.drop_p = float(drop)
        self.max_log_scale = math.log(float(max_scale))
        self.n_beh = int(n_beh)
        self.hstu = bool(hstu)
        self.use_pf = bool(use_pf)
        self.use_pf_v2 = bool(use_pf_v2)

        # Sub-layer 1: [CAND -> USER+HIST] Softmax + HSTU Pointwise SiLU
        self.n_ch = RMSNorm(self.d)
        self.n_mem = RMSNorm(self.d)
        self.q_ch = nn.Linear(self.d, self.d, bias=False)
        self.k_ch = nn.Linear(self.d, self.d, bias=False)
        self.v_ch = nn.Linear(self.d, self.d)
        self.ch_gate = QueryGate(self.d) if query_gate else None
        self.o_ch = nn.Linear(self.d, self.d)
        nn.init.normal_(self.o_ch.weight, mean=0.0, std=0.02 / math.sqrt(max(3 * int(n_layers), 1)))
        nn.init.zeros_(self.o_ch.bias)

        self.log_scale_ch = nn.Parameter(torch.full((1, self.heads, 1, 1), math.log(math.sqrt(self.dh))))
        self.b_cu = nn.Parameter(torch.zeros(self.heads))
        self.b_ch0 = nn.Parameter(torch.zeros(self.heads))
        self.xb_ch = nn.Parameter(torch.zeros(3, self.heads))
        self.w_rep_ch = nn.Parameter(torch.ones(self.heads))
        if self.n_beh > 0:
            self.xb_beh_ch = nn.Parameter(torch.zeros(self.n_beh, self.heads))
        else:
            self.xb_beh_ch = None

        if self.hstu:
            self.log_scale_hstu = nn.Parameter(torch.full((1, self.heads, 1, 1), math.log(math.sqrt(self.dh))))
            self.b_hstu_shift = nn.Parameter(torch.full((self.heads,), -1.0))
            self.xb_hstu_ch = nn.Parameter(torch.zeros(3, self.heads))
            self.w_rep_hstu = nn.Parameter(torch.ones(self.heads))
            if self.n_beh > 0:
                self.xb_beh_hstu = nn.Parameter(torch.zeros(self.n_beh, self.heads))
            else:
                self.xb_beh_hstu = None
            self.hstu_norm = RMSNorm(self.d)
            self.o_hstu = nn.Linear(self.d, self.d)
            nn.init.zeros_(self.o_hstu.weight)
            nn.init.zeros_(self.o_hstu.bias)

        # Sub-layer 2: Competitive [CAND <-> CAND] Signed-Dominance Differential Self-Attention
        self.n_cc = RMSNorm(self.d)
        self.q_cc = nn.Linear(self.d, self.d, bias=False)
        self.k_cc = nn.Linear(self.d, self.d, bias=False)
        self.v_cc = nn.Linear(self.d, self.d)
        self.cc_gate = QueryGate(self.d) if query_gate else None
        self.o_cc = nn.Linear(self.d, self.d)
        nn.init.normal_(self.o_cc.weight, mean=0.0, std=0.02 / math.sqrt(max(3 * int(n_layers), 1)))
        nn.init.zeros_(self.o_cc.bias)

        self.diff_norm = RMSNorm(self.d)
        self.o_diff = nn.Linear(self.d, self.d)
        nn.init.zeros_(self.o_diff.weight)
        nn.init.zeros_(self.o_diff.bias)
        self.log_scale_cc = nn.Parameter(torch.full((1, self.heads, 1, 1), math.log(math.sqrt(self.dh))))
        self.xb_cc = nn.Parameter(torch.zeros(6, self.heads))
        self.evo_mlp = nn.Sequential(nn.Linear(13, 32), nn.SiLU(), nn.Linear(32, self.heads))
        nn.init.zeros_(self.evo_mlp[2].weight)
        nn.init.zeros_(self.evo_mlp[2].bias)
        if self.n_beh > 0:
            self.xb_beh_cc = nn.Parameter(torch.zeros(self.n_beh, self.heads))
        else:
            self.xb_beh_cc = None

        # Cold-Native PairFormer-2D (v1: 10/8 cols, v2: 11/13 cols)
        if self.use_pf:
            ch_in_c = 11 if self.use_pf_v2 else 10
            cc_in_c = 13 if self.use_pf_v2 else 8
            self.pf_ch_in = nn.Linear(ch_in_c, int(pf_ch_dim))
            self.pf_ch_soft = nn.Linear(int(pf_ch_dim), self.heads)
            nn.init.zeros_(self.pf_ch_soft.weight)
            nn.init.zeros_(self.pf_ch_soft.bias)
            if self.hstu:
                self.pf_ch_hstu = nn.Linear(int(pf_ch_dim), self.heads)
                nn.init.zeros_(self.pf_ch_hstu.weight)
                nn.init.zeros_(self.pf_ch_hstu.bias)
            else:
                self.pf_ch_hstu = None

            self.pf_val_gate = nn.Linear(int(pf_ch_dim), 1)
            self.pf_val_norm = RMSNorm(int(pf_ch_dim))
            self.pf_val_out = nn.Linear(int(pf_ch_dim), self.d)
            nn.init.zeros_(self.pf_val_out.weight)
            nn.init.zeros_(self.pf_val_out.bias)

            self.pf_cc_in = nn.Linear(cc_in_c, int(pf_cc_dim))
            self.pf_cc_out = nn.Linear(int(pf_cc_dim), self.heads)
            nn.init.zeros_(self.pf_cc_out.weight)
            nn.init.zeros_(self.pf_cc_out.bias)

        # Sub-layer 3: SwiGLU FFN
        self.n_ff = RMSNorm(self.d)
        self.ff = SwiGLU(self.d, ff_dim, drop=self.drop_p, n_layers=n_layers)
        self.drop = nn.Dropout(self.drop_p)

    def forward(
        self,
        xc: Tensor,
        mem: Tensor,
        H: int,
        M: int,
        sim2_ch: Tensor,
        sim_ch: Tensor,
        same_ch_f: Tensor,
        sim2_cc: Tensor,
        sim_cc: Tensor,
        same_cc_f: Tensor,
        neg_df1: Tensor,
        same_f2_f: Tensor,
        same_f1_f: Tensor,
        e_cc_13: Tensor,
        ok_cc: Tensor,
        log_rep: Optional[Tensor],
        cm: Tensor,
        hm: Tensor,
        mem_valid: Tensor,
        beh_ch_bias: Optional[Tensor] = None,
        beh_cc_bias: Optional[Tensor] = None,
        pf_e_ch: Optional[Tensor] = None,
        pf_e_cc: Optional[Tensor] = None,
    ) -> Tensor:
        B, _, D = xc.shape
        S_mem = mem.shape[1]
        dp = self.drop_p if self.training else 0.0
        cmf = cm[..., None].to(xc.dtype)

        # PairFormer-2D [M x H] edge MLP
        p_ch_act: Optional[Tensor] = None
        pf_b_soft: Optional[Tensor] = None
        pf_b_hstu: Optional[Tensor] = None
        if self.use_pf and H > 0 and pf_e_ch is not None:
            p_ch_act = F.silu(self.pf_ch_in(pf_e_ch.to(self.pf_ch_in.weight.dtype)))
            pf_b_soft = self.pf_ch_soft(p_ch_act).float().permute(0, 3, 1, 2)
            if self.pf_ch_hstu is not None:
                pf_b_hstu = self.pf_ch_hstu(p_ch_act).float().permute(0, 3, 1, 2)

        # Sub-layer 1: Decoupled [CAND -> USER+HIST] Softmax + HSTU + Edge Readout
        q_in = self.n_ch(xc) * cmf
        kv_in = self.n_mem(mem) * mem_valid[..., None].to(mem.dtype)

        out_edge: Optional[Tensor] = None
        out_hstu: Optional[Tensor] = None
        with fp32_autocast_disabled(xc):
            qf_in = q_in.float()
            kvf_in = kv_in.float()
            q = F.linear(qf_in, self.q_ch.weight.float()).view(B, M, self.heads, self.dh).transpose(1, 2)
            k = F.linear(kvf_in, self.k_ch.weight.float()).view(B, S_mem, self.heads, self.dh).transpose(1, 2)
            v_ch = F.linear(kvf_in, self.v_ch.weight.float(), self.v_ch.bias.float()).view(
                B, S_mem, self.heads, self.dh
            ).transpose(1, 2)

            b_cu = self.b_cu.float()[None, :, None, None].expand(B, self.heads, M, 1)
            if H > 0:
                wch = self.xb_ch.float() * 10.0
                b_ch = (
                    self.b_ch0.float()[None, :, None, None]
                    + sim2_ch.float()[:, None] * wch[0][None, :, None, None]
                    + sim_ch.float()[:, None] * wch[1][None, :, None, None]
                    + same_ch_f.float()[:, None] * wch[2][None, :, None, None]
                )
                if log_rep is not None:
                    b_ch = b_ch - log_rep.float()[:, None, None, :] * self.w_rep_ch.float()[None, :, None, None]
                if self.xb_beh_ch is not None and beh_ch_bias is not None:
                    kk = min(beh_ch_bias.shape[1], self.n_beh)
                    b_ch = b_ch + torch.einsum(
                        "bkmn,kh->bhmn", beh_ch_bias[:, :kk].float(), self.xb_beh_ch[:kk].float() * 10.0
                    )
                if pf_b_soft is not None:
                    b_ch = b_ch + pf_b_soft * hm[:, None, None, :].float()
                bias_ch = torch.cat([b_cu, b_ch], dim=-1)
            else:
                b_ch = None
                bias_ch = b_cu
            bias_ch = bias_ch.clamp(-50.0, 50.0).masked_fill(~mem_valid[:, None, None, :], -1e4)

            qf_n = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
            kf_n = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            sc_ch = self.log_scale_ch.float().clamp(-2.0, self.max_log_scale).exp()
            out_soft = F.scaled_dot_product_attention(
                qf_n * sc_ch, kf_n, v_ch, attn_mask=bias_ch, dropout_p=dp, scale=1.0
            )
            out_soft_flat = out_soft.transpose(1, 2).contiguous().view(B, M, D)
            if self.ch_gate is not None:
                out_soft_flat = self.ch_gate(out_soft_flat, qf_in)
            ch_upd_f = F.linear(out_soft_flat.float(), self.o_ch.weight.float(), self.o_ch.bias.float())

            if self.hstu and H > 0:
                kf_h = kf_n[:, :, 1:, :]
                vf_h = v_ch[:, :, 1:, :]
                sc_h = self.log_scale_hstu.float().clamp(-2.0, self.max_log_scale).exp()
                wh = self.xb_hstu_ch.float() * 10.0
                s_h = (
                    torch.einsum("bhmd,bhnd->bhmn", qf_n * sc_h, kf_h)
                    + self.b_hstu_shift.float()[None, :, None, None]
                    + sim2_ch.float()[:, None] * wh[0][None, :, None, None]
                    + sim_ch.float()[:, None] * wh[1][None, :, None, None]
                    + same_ch_f.float()[:, None] * wh[2][None, :, None, None]
                )
                if log_rep is not None:
                    s_h = s_h - log_rep.float()[:, None, None, :] * self.w_rep_hstu.float()[None, :, None, None]
                if self.xb_beh_hstu is not None and beh_ch_bias is not None:
                    kk = min(beh_ch_bias.shape[1], self.n_beh)
                    s_h = s_h + torch.einsum(
                        "bkmn,kh->bhmn", beh_ch_bias[:, :kk].float(), self.xb_beh_hstu[:kk].float() * 10.0
                    )
                if pf_b_hstu is not None:
                    s_h = s_h + pf_b_hstu * hm[:, None, None, :].float()
                a_h = F.silu(s_h.clamp(-20.0, 20.0)) * hm[:, None, None, :].float()
                h_denom = (hm.sum(dim=1).float() + 4.0).sqrt()[:, None, None, None]
                has_h = hm.any(dim=1).float()[:, None, None]
                raw_h = (torch.einsum("bhmn,bhnd->bhmd", a_h, vf_h) / h_denom).transpose(1, 2).contiguous().view(
                    B, M, D
                )
                h_nrm = self.hstu_norm(raw_h).float()
                out_hstu = F.linear(h_nrm, self.o_hstu.weight.float(), self.o_hstu.bias.float()) * has_h

            if self.use_pf and H > 0 and p_ch_act is not None and b_ch is not None:
                b_ch_mean = b_ch.mean(dim=1)
                g_edge = (
                    F.linear(p_ch_act.float(), self.pf_val_gate.weight.float(), self.pf_val_gate.bias.float()).squeeze(
                        -1
                    )
                    + b_ch_mean
                )
                g_edge = g_edge.clamp(-30.0, 30.0).masked_fill(~hm[:, None, :], -1e4)
                w_edge = torch.softmax(g_edge, dim=-1) * hm[:, None, :].float()
                has_h_m = hm.any(dim=1).float()[:, None, None]
                pooled_e = torch.einsum("bmh,bmhc->bmc", w_edge, p_ch_act.float()) * has_h_m
                normed_e = self.pf_val_norm(pooled_e).float()
                out_edge = (
                    F.linear(normed_e, self.pf_val_out.weight.float(), self.pf_val_out.bias.float()) * has_h_m
                )

            if out_hstu is not None:
                ch_upd_f = ch_upd_f + out_hstu
            if out_edge is not None:
                ch_upd_f = ch_upd_f + out_edge

        xc = (xc + self.drop(ch_upd_f.to(xc.dtype))) * cmf

        # Sub-layer 2: Pure Competitive [CAND <-> CAND] Signed-Dominance Differential Self-Attention
        x_cc = self.n_cc(xc) * cmf
        pf_b_cc: Optional[Tensor] = None
        if self.use_pf and pf_e_cc is not None:
            pf_b_cc = self.pf_cc_out(F.silu(self.pf_cc_in(pf_e_cc.to(self.pf_cc_in.weight.dtype)))).float().permute(
                0, 3, 1, 2
            )

        with fp32_autocast_disabled(xc):
            x_ccf = x_cc.float()
            q_c = F.linear(x_ccf, self.q_cc.weight.float()).view(B, M, self.heads, self.dh).transpose(1, 2)
            k_c = F.linear(x_ccf, self.k_cc.weight.float()).view(B, M, self.heads, self.dh).transpose(1, 2)
            v_c = F.linear(x_ccf, self.v_cc.weight.float(), self.v_cc.bias.float()).view(
                B, M, self.heads, self.dh
            ).transpose(1, 2)

            wcc = self.xb_cc.float() * 10.0
            b_cc = (
                sim2_cc.float()[:, None] * wcc[0][None, :, None, None]
                + sim_cc.float()[:, None] * wcc[1][None, :, None, None]
                + same_cc_f.float()[:, None] * wcc[2][None, :, None, None]
                + neg_df1.float()[:, None] * wcc[3][None, :, None, None]
                + same_f2_f.float()[:, None] * wcc[4][None, :, None, None]
                + same_f1_f.float()[:, None] * wcc[5][None, :, None, None]
            )
            evo_h = F.silu(
                F.linear(e_cc_13.float(), self.evo_mlp[0].weight.float(), self.evo_mlp[0].bias.float())
            )
            evo_b = F.linear(evo_h, self.evo_mlp[2].weight.float(), self.evo_mlp[2].bias.float()).permute(0, 3, 1, 2)
            b_cc = b_cc + evo_b * ok_cc[:, None, :, :].float()

            if self.xb_beh_cc is not None and beh_cc_bias is not None:
                kk = min(beh_cc_bias.shape[1], self.n_beh)
                b_cc = b_cc + torch.einsum(
                    "bkmj,kh->bhmj", beh_cc_bias[:, :kk].float(), self.xb_beh_cc[:kk].float() * 10.0
                )
            if pf_b_cc is not None:
                b_cc = b_cc + pf_b_cc * ok_cc[:, None, :, :].float()

            bias_cc = b_cc.clamp(-50.0, 50.0).masked_fill(~cm[:, None, None, :], -1e4)
            sc_cc = self.log_scale_cc.float().clamp(-2.0, self.max_log_scale).exp()
            qcf_n = q_c * torch.rsqrt((q_c * q_c).sum(dim=-1, keepdim=True) + 1e-6) * sc_cc
            kcf_n = k_c * torch.rsqrt((k_c * k_c).sum(dim=-1, keepdim=True) + 1e-6)
            out_cc = F.scaled_dot_product_attention(qcf_n, kcf_n, v_c, attn_mask=bias_cc, dropout_p=dp, scale=1.0)

            out_cc_flat = out_cc.transpose(1, 2).contiguous().view(B, M, D)
            if self.cc_gate is not None:
                out_cc_flat = self.cc_gate(out_cc_flat, x_ccf)
            diff_vec = self.diff_norm(x_ccf - out_cc_flat).float()
            cc_upd_f = F.linear(out_cc_flat.float(), self.o_cc.weight.float(), self.o_cc.bias.float()) + F.linear(
                diff_vec, self.o_diff.weight.float(), self.o_diff.bias.float()
            )

        xc = (xc + self.drop(cc_upd_f.to(xc.dtype))) * cmf
        xc = (xc + self.drop(self.ff(self.n_ff(xc)))) * cmf
        return xc


@ARCHITECTURES.register("uf2_pf", overwrite=True)
class UnifiedFlagshipV2Backbone(BaseBackbone):
    """``UnifiedFlagshipV2``: Masked Hist Conv + Hist Self-Attn + HSTU + Cold-Native PairFormer-2D v2."""

    def __init__(
        self,
        config: ExperimentConfig,
        hist_convs: int = 2,
        hstu: bool = True,
        ff_mult: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(config)
        mcfg = config.model
        ff_dim = _compute_ff_dim(self.d, ff_mult=ff_mult)
        self.use_pf = bool(mcfg.pairformer_2d or mcfg.pairformer_v2)
        self.use_pf_v2 = bool(mcfg.pairformer_v2)

        self.hist_convs = nn.ModuleList(
            [MaskedHistConvBlock(self.d, drop=self.drop_p, n_layers=max(int(hist_convs), 1)) for _ in range(max(int(hist_convs), 0))]
        )
        self.hist_blocks = nn.ModuleList(
            [
                HistSelfAttnBlock(
                    d=self.d,
                    heads=self.heads,
                    ff_dim=ff_dim,
                    drop=self.drop_p,
                    n_layers=max(self.hist_layers, 1),
                    max_scale=24.0,
                    query_gate=self.query_gate,
                )
                for _ in range(self.hist_layers)
            ]
        )
        self.blocks = nn.ModuleList(
            [
                HybridRankBlock(
                    d=self.d,
                    heads=self.heads,
                    ff_dim=ff_dim,
                    drop=self.drop_p,
                    n_layers=self.cand_layers,
                    max_scale=24.0,
                    n_beh=self.n_beh,
                    hstu=hstu,
                    query_gate=self.query_gate,
                    use_pf=self.use_pf,
                    use_pf_v2=self.use_pf_v2,
                    pf_ch_dim=mcfg.pf_ch_dim,
                    pf_cc_dim=mcfg.pf_cc_dim,
                )
                for _ in range(self.cand_layers)
            ]
        )
        self.dcn = LowRankDCNv2(self.d, r=min(64, max(16, self.d // 4)), layers=2, drop=self.drop_p)
        self.norm_a = RMSNorm(self.d) if self.aux_layer > 0 else None

    def forward(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> BackboneOutput:
        ctx = enc.ctx
        cm = ctx["cm"]
        hm = ctx["hm"]
        B, M = cm.shape
        H = hm.shape[1]

        xh = ctx["xh"]
        if H > 0:
            for cblk in self.hist_convs:
                xh = cblk(xh, hm)

        mem_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=cm.device), hm], dim=1)
        mem = torch.cat([ctx["xu"][:, None, :], xh], dim=1) * mem_valid[..., None].to(enc.x.dtype)
        for hblk in self.hist_blocks:
            if self._use_ckpt():
                mem = _grad_ckpt(hblk, mem, H, ctx["log_rep"], ctx["hh_dist"], mem_valid, use_reentrant=False)
            else:
                mem = hblk(mem, H, ctx["log_rep"], ctx["hh_dist"], mem_valid)

        pf_e_ch: Optional[Tensor] = None
        pf_e_cc: Optional[Tensor] = None
        if self.use_pf:
            pf_e_ch, pf_e_cc = _build_pf_edges(enc, use_v2=self.use_pf_v2)

        xc = enc.x
        same_f2_f = ctx["same_f2_f"]
        same_f1_f = ctx["same_f1_f"]
        e_cc_13 = ctx["e_cc_13"]
        if same_f2_f is None:
            same_f2_f = torch.zeros((B, M, M), dtype=torch.float32, device=cm.device)
        if same_f1_f is None:
            same_f1_f = torch.zeros((B, M, M), dtype=torch.float32, device=cm.device)
        if e_cc_13 is None:
            e_cc_13 = torch.zeros((B, M, M, 13), dtype=torch.float32, device=cm.device)

        xa: Optional[Tensor] = None
        for li, blk in enumerate(self.blocks):
            if self._use_ckpt():
                xc = _grad_ckpt(
                    blk,
                    xc,
                    mem,
                    H,
                    M,
                    ctx["sim2_ch"],
                    enc.sim_ch,
                    ctx["same_ch_f"],
                    ctx["sim2_cc"],
                    ctx["sim_cc"],
                    ctx["same_cc_f"],
                    ctx["neg_df1"],
                    same_f2_f,
                    same_f1_f,
                    e_cc_13,
                    ctx["ok_cc"],
                    ctx["log_rep"],
                    cm,
                    hm,
                    mem_valid,
                    enc.beh_ch_bias,
                    enc.beh_cc_bias,
                    pf_e_ch,
                    pf_e_cc,
                    use_reentrant=False,
                )
            else:
                xc = blk(
                    xc,
                    mem,
                    H,
                    M,
                    ctx["sim2_ch"],
                    enc.sim_ch,
                    ctx["same_ch_f"],
                    ctx["sim2_cc"],
                    ctx["sim_cc"],
                    ctx["same_cc_f"],
                    ctx["neg_df1"],
                    same_f2_f,
                    same_f1_f,
                    e_cc_13,
                    ctx["ok_cc"],
                    ctx["log_rep"],
                    cm,
                    hm,
                    mem_valid,
                    beh_ch_bias=enc.beh_ch_bias,
                    beh_cc_bias=enc.beh_cc_bias,
                    pf_e_ch=pf_e_ch,
                    pf_e_cc=pf_e_cc,
                )
            if self.aux_layer == li + 1 and self.norm_a is not None:
                xa = self.norm_a(xc) * cm[..., None].to(xc.dtype)

        xc = self.dcn(xc, cm)
        return BackboneOutput(xo=xc, xa=xa)


__all__ = [
    "BackboneOutput",
    "BaseBackbone",
    "HistTransformerLayer",
    "CandLayer",
    "RankerV3Backbone",
    "JointBlock",
    "JointBackbone",
    "SetCompV3Layer",
    "AltV3Backbone",
    "DiffCandBlock",
    "DiffBackbone",
    "SlotSubBlock",
    "SlotSubBackbone",
    "UnifiedFlagshipV1Block",
    "UnifiedFlagshipV1Backbone",
    "MaskedHistConvBlock",
    "HistSelfAttnBlock",
    "HybridRankBlock",
    "UnifiedFlagshipV2Backbone",
]
