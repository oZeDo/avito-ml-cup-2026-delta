"""Core neural primitives, feature extractors, and attention layers for ``ranker_core.models``.

All modules in this file are strictly composable, hook-free, ``copy.deepcopy`` EMA safe,
``strict=True`` checkpoint reloadable, candidate-permutation equivariant, and batch-size
invariant in ``eval()``.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

NEG: float = -2.0
ETG_VALUES: Tuple[int, ...] = (0, 0, 1, 2, 3, 4, 4, 5, 6, 6, 7)
ETG: Tensor = torch.tensor(ETG_VALUES, dtype=torch.long)

N_SIM: int = 27
N_SIMX: int = 10
N_LM: int = 26
N_F2X: int = 12
N_F2: int = N_F2X * 6 + 2  # 74


def fp32_autocast_disabled(ref: Tensor):
    """Return a device-appropriate ``torch.autocast(..., enabled=False)`` context manager."""
    return torch.autocast(device_type="cuda" if ref.is_cuda else "cpu", enabled=False)


class RMSNorm(nn.Module):
    """Strict FP32 RMSNorm immune to BF16 precision loss and zero/padded tokens."""

    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d = int(d)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.d))

    def forward(self, x: Tensor) -> Tensor:
        with fp32_autocast_disabled(x):
            xf = x.float()
            y = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)
            out = y * self.weight.float()
        return out.to(x.dtype)


class SwiGLU(nn.Module):
    """Fused SwiGLU FFN with residual-depth scaling on output projection."""

    def __init__(self, d: int, ff_dim: int, drop: float = 0.1, n_layers: int = 6) -> None:
        super().__init__()
        self.d = int(d)
        self.ff_dim = int(ff_dim)
        self.w12 = nn.Linear(self.d, 2 * self.ff_dim, bias=False)
        self.w3 = nn.Linear(self.ff_dim, self.d, bias=False)
        self.drop = nn.Dropout(float(drop))
        nn.init.normal_(self.w3.weight, mean=0.0, std=0.02 / math.sqrt(max(2 * int(n_layers), 1)))

    def forward(self, x: Tensor) -> Tensor:
        gate, val = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(gate) * val))


class FP32Linear(nn.Linear):
    """``nn.Linear`` executing strictly in FP32 outside BF16/FP16 autocast."""

    def forward(self, input: Tensor) -> Tensor:
        with fp32_autocast_disabled(input):
            return F.linear(
                input.float(),
                self.weight.float(),
                self.bias.float() if self.bias is not None else None,
            )


class FP32LayerNorm(nn.LayerNorm):
    """``nn.LayerNorm`` executing strictly in FP32 outside BF16/FP16 autocast."""

    def forward(self, input: Tensor) -> Tensor:
        with fp32_autocast_disabled(input):
            return F.layer_norm(
                input.float(),
                self.normalized_shape,
                self.weight.float() if self.weight is not None else None,
                self.bias.float() if self.bias is not None else None,
                self.eps,
            )


class FP32Sequential(nn.Sequential):
    """``nn.Sequential`` executing strictly in FP32 outside BF16/FP16 autocast."""

    def forward(self, input: Tensor) -> Tensor:
        with fp32_autocast_disabled(input):
            x = input.float()
            for module in self:
                if isinstance(module, nn.Linear):
                    x = F.linear(
                        x,
                        module.weight.float(),
                        module.bias.float() if module.bias is not None else None,
                    )
                elif isinstance(module, nn.LayerNorm):
                    x = F.layer_norm(
                        x,
                        module.normalized_shape,
                        module.weight.float() if module.weight is not None else None,
                        module.bias.float() if module.bias is not None else None,
                        module.eps,
                    )
                else:
                    x = module(x)
            return x


class ProjMiss(nn.Linear):
    """Linear projection with a learned zero-init missing-embedding vector."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__(in_features, out_features, bias=bias)
        self.miss = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: Tensor) -> Tensor:
        is_zero = (x.abs().sum(dim=-1, keepdim=True) == 0).to(x.dtype)
        return F.linear(x, self.weight, self.bias) + is_zero * self.miss.to(x.dtype)


class QueryGate(nn.Module):
    """Native query-gated attention modulation: ``out * sigmoid(Linear(d -> d)(x_norm))``."""

    def __init__(self, d: int, init_bias: float = 0.0) -> None:
        super().__init__()
        self.d = int(d)
        self.gate = nn.Linear(self.d, self.d)
        if abs(float(init_bias)) > 1e-8:
            nn.init.constant_(self.gate.bias, float(init_bias))

    def forward(self, out: Tensor, x_norm: Tensor) -> Tensor:
        g = torch.sigmoid(self.gate(x_norm.to(self.gate.weight.dtype)))
        return out * g.to(out.dtype)


class QKNormCrossAttn(nn.Module):
    """Bounded Cosine QK-Norm FP32 SDPA Cross-Attention with native opt-in ``QueryGate``."""

    def __init__(
        self,
        d: int,
        heads: int,
        drop: float = 0.1,
        max_scale: float = 24.0,
        query_gate: bool = False,
        gate_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if d % heads != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        self.drop_p = float(drop)
        self.max_log_scale = math.log(float(max_scale))
        self.use_query_gate = bool(query_gate)

        self.q_proj = nn.Linear(self.d, self.d, bias=False)
        self.k_proj = nn.Linear(self.d, self.d, bias=False)
        self.v_proj = nn.Linear(self.d, self.d)
        self.o_proj = nn.Linear(self.d, self.d)
        self.log_scale = nn.Parameter(
            torch.full((1, self.heads, 1, 1), math.log(math.sqrt(self.dh)), dtype=torch.float32)
        )
        self.q_gate = QueryGate(self.d, init_bias=gate_init_bias) if self.use_query_gate else None

    def forward(
        self,
        xq: Tensor,
        mem: Tensor,
        mpad: Optional[Tensor] = None,
        bias: Optional[Tensor] = None,
    ) -> Tensor:
        B, M, _ = xq.shape
        L = mem.shape[1]
        with fp32_autocast_disabled(xq):
            xqf = xq.float()
            memf = mem.float()
            q = F.linear(xqf, self.q_proj.weight.float()).view(B, M, self.heads, self.dh).transpose(1, 2)
            k = F.linear(memf, self.k_proj.weight.float()).view(B, L, self.heads, self.dh).transpose(1, 2)
            v = F.linear(
                memf,
                self.v_proj.weight.float(),
                self.v_proj.bias.float() if self.v_proj.bias is not None else None,
            ).view(B, L, self.heads, self.dh).transpose(1, 2)

            qf = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
            kf = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            sc = self.log_scale.float().clamp(min=-2.0, max=self.max_log_scale).exp()
            qf = qf * sc

            attn_mask: Optional[Tensor]
            if bias is not None:
                attn_mask = bias.float().clamp(-50.0, 50.0)
                if mpad is not None:
                    attn_mask = attn_mask.masked_fill(mpad[:, None, None, :], -1e4)
            elif mpad is not None:
                attn_mask = torch.zeros((B, 1, 1, L), dtype=torch.float32, device=xq.device).masked_fill(
                    mpad[:, None, None, :], -1e4
                )
            else:
                attn_mask = None

            out = F.scaled_dot_product_attention(
                qf,
                kf,
                v,
                attn_mask=attn_mask,
                dropout_p=self.drop_p if self.training else 0.0,
                scale=1.0,
            )
            out_flat = out.transpose(1, 2).contiguous().view(B, M, self.d)
            if self.q_gate is not None:
                out_flat = self.q_gate(out_flat, xqf)
            out_proj = F.linear(
                out_flat.float(),
                self.o_proj.weight.float(),
                self.o_proj.bias.float() if self.o_proj.bias is not None else None,
            )
        return out_proj.to(xq.dtype)


class QKNormSelfAttn(nn.Module):
    """Bounded Cosine QK-Norm FP32 SDPA Self-Attention with native opt-in ``QueryGate``."""

    def __init__(
        self,
        d: int,
        heads: int,
        drop: float = 0.1,
        max_scale: float = 24.0,
        query_gate: bool = False,
        gate_init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn = QKNormCrossAttn(
            d=d,
            heads=heads,
            drop=drop,
            max_scale=max_scale,
            query_gate=query_gate,
            gate_init_bias=gate_init_bias,
        )

    def forward(
        self,
        x: Tensor,
        key_padding_mask: Optional[Tensor] = None,
        bias: Optional[Tensor] = None,
    ) -> Tensor:
        return self.attn(x, x, mpad=key_padding_mask, bias=bias)


class MaskedHistTCN(nn.Module):
    """3-block dilated (dil=1, 2, 4) multi-scale (k=3, k=7) 1D Conv TCN + dual-scale user pooling.

    Strictly masks padded history positions at every residual step and cleanly handles ``H == 0``.
    """

    def __init__(self, d: int, drop: float = 0.1) -> None:
        super().__init__()
        self.d = int(d)
        self.drop = nn.Dropout(float(drop))

        self.norm_h0 = nn.LayerNorm(self.d)
        self.conv3 = nn.Conv1d(self.d, self.d, kernel_size=3, padding=1, dilation=1)
        self.conv7 = nn.Conv1d(self.d, self.d, kernel_size=7, padding=3, dilation=1)
        self.hmix = nn.Sequential(nn.Linear(3 * self.d, self.d), nn.GELU())
        self.norm_h = nn.LayerNorm(self.d)

        self.conv3_2 = nn.Conv1d(self.d, self.d, kernel_size=3, padding=2, dilation=2)
        self.conv7_2 = nn.Conv1d(self.d, self.d, kernel_size=7, padding=6, dilation=2)
        self.hmix2 = nn.Sequential(nn.Linear(3 * self.d, self.d), nn.GELU(), nn.Linear(self.d, self.d))
        nn.init.zeros_(self.hmix2[2].weight)
        nn.init.zeros_(self.hmix2[2].bias)
        self.norm_h2 = nn.LayerNorm(self.d)

        self.conv3_3 = nn.Conv1d(self.d, self.d, kernel_size=3, padding=4, dilation=4)
        self.conv7_3 = nn.Conv1d(self.d, self.d, kernel_size=7, padding=12, dilation=4)
        self.hmix3 = nn.Sequential(nn.Linear(3 * self.d, self.d), nn.GELU(), nn.Linear(self.d, self.d))
        nn.init.zeros_(self.hmix3[2].weight)
        nn.init.zeros_(self.hmix3[2].bias)
        self.norm_h3 = nn.LayerNorm(self.d)

    def pool_user(
        self,
        h: Tensor,
        hm: Tensor,
        h_rep: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Dual-scale (full dedup + recency-8 dedup) user history pooling."""
        B, H, D = h.shape
        if H == 0:
            z = torch.zeros((B, D), device=h.device, dtype=h.dtype)
            return z, z
        rec8 = (torch.arange(H, device=hm.device)[None, :] < 8) & hm
        with fp32_autocast_disabled(h):
            hf = h.float()
            if h_rep is not None:
                inv_r = (hm.float() / h_rep.float().clamp(min=1.0))[..., None]
                hmean = (hf * inv_r).sum(dim=1) / inv_r.sum(dim=1).clamp(min=1.0)
                inv_r8 = (rec8.float() / h_rep.float().clamp(min=1.0))[..., None]
                hmean8 = (hf * inv_r8).sum(dim=1) / inv_r8.sum(dim=1).clamp(min=1.0)
            else:
                hmf = hm.float()[..., None]
                hmean = (hf * hmf).sum(dim=1) / hmf.sum(dim=1).clamp(min=1.0)
                rec8f = rec8.float()[..., None]
                hmean8 = (hf * rec8f).sum(dim=1) / rec8f.sum(dim=1).clamp(min=1.0)
        return hmean.to(h.dtype), hmean8.to(h.dtype)

    def forward(
        self,
        h_in: Tensor,
        hm: Tensor,
        h_rep: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        B, H, _ = h_in.shape
        hmf = hm[..., None].to(h_in.dtype)
        h = self.norm_h0(h_in) * hmf
        if H > 0:
            ht = h.transpose(1, 2)
            upd1 = self.hmix(torch.cat([h, self.conv3(ht).transpose(1, 2), self.conv7(ht).transpose(1, 2)], dim=-1))
            h = self.norm_h(h + self.drop(upd1)) * hmf

            ht2 = h.transpose(1, 2)
            upd2 = self.hmix2(torch.cat([h, self.conv3_2(ht2).transpose(1, 2), self.conv7_2(ht2).transpose(1, 2)], dim=-1))
            h = self.norm_h2(h + self.drop(upd2)) * hmf

            ht3 = h.transpose(1, 2)
            upd3 = self.hmix3(torch.cat([h, self.conv3_3(ht3).transpose(1, 2), self.conv7_3(ht3).transpose(1, 2)], dim=-1))
            h = self.norm_h3(h + self.drop(upd3)) * hmf

        hmean, hmean8 = self.pool_user(h, hm, h_rep=h_rep)
        return h, hmean, hmean8


class LowRankDCNv2(nn.Module):
    """Zero-init residual Low-Rank DCNv2 cross network executed strictly in FP32."""

    def __init__(self, d_in: int, r: int = 32, layers: int = 3, drop: float = 0.1) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.r = min(int(r), max(8, self.d_in))
        self.n_layers = int(layers)
        self.norm0 = RMSNorm(self.d_in)
        self.U = nn.ModuleList([nn.Linear(self.d_in, self.r, bias=False) for _ in range(self.n_layers)])
        self.V = nn.ModuleList([nn.Linear(self.r, self.d_in, bias=True) for _ in range(self.n_layers)])
        self.drop = nn.Dropout(float(drop))
        for v in self.V:
            nn.init.zeros_(v.weight)
            nn.init.zeros_(v.bias)

    def forward(self, x: Tensor, cm: Optional[Tensor] = None) -> Tensor:
        with fp32_autocast_disabled(x):
            x0 = self.norm0(x.float())
            xl = x0
            for u, v in zip(self.U, self.V):
                h = F.linear(xl, u.weight.float())
                h = self.drop(h)
                step = F.linear(h, v.weight.float(), v.bias.float())
                xl = xl + x0 * step
            delta = (xl - x0).to(x.dtype)
        out = x + delta
        if cm is not None:
            out = out * cm[..., None].to(out.dtype)
        return out


class DCNHead(nn.Module):
    """Low-rank DCNv2 cross network in parallel with a deep MLP; output layer starts at zero."""

    def __init__(
        self,
        d_in: int,
        r: int = 32,
        layers: int = 3,
        drop: float = 0.1,
        *,
        out_ln: bool = False,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.r = min(int(r), max(8, self.d_in))
        self.norm = FP32LayerNorm(self.d_in)
        self.U = nn.ModuleList([FP32Linear(self.d_in, self.r, bias=False) for _ in range(int(layers))])
        self.V = nn.ModuleList([FP32Linear(self.r, self.d_in) for _ in range(int(layers))])
        self.deep = FP32Sequential(
            nn.Linear(self.d_in, self.d_in),
            nn.GELU(),
            nn.Dropout(float(drop)),
            nn.Linear(self.d_in, max(self.d_in // 2, 1)),
            nn.GELU(),
        )
        d_cat = self.d_in + max(self.d_in // 2, 1)
        self.use_out_ln = bool(out_ln)
        if self.use_out_ln:
            self.out_ln: Optional[nn.Module] = FP32LayerNorm(d_cat)
            self.out_scale: float = 1.0 / math.sqrt(float(d_cat))
        else:
            self.out_ln = None
            self.out_scale = 1.0
        self.out = FP32Linear(d_cat, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x0: Tensor) -> Tensor:
        with fp32_autocast_disabled(x0):
            xn = self.norm(x0.float())
            x = xn
            for u, v in zip(self.U, self.V):
                x = xn * v(u(x)) + x
            h_cat = torch.cat([x, self.deep(xn)], dim=-1)
            if self.out_ln is not None:
                h_cat = self.out_ln(h_cat) * self.out_scale
            return self.out(h_cat).squeeze(-1)


def sim_features(
    Cn: Tensor,
    Hn: Tensor,
    c_ok: Tensor,
    h_ok: Tensor,
    cc: Tensor,
    hc: Tensor,
    et: Tensor,
    U: Tensor,
    Craw_norm: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Hand-crafted content/history similarity features (``N_SIM = 27``).

    Handles ``H == 0`` cleanly without crashes or NaNs.
    """
    B, M, _ = Cn.shape
    H = Hn.shape[1]
    dev = Cn.device
    Cn_f = Cn.float()
    Hn_f = Hn.float()

    if H > 0:
        sim = torch.einsum("bmd,bhd->bmh", Cn_f, Hn_f)
        hk = h_ok[:, None, :]

        def mx(mask: Tensor) -> Tensor:
            v = sim.masked_fill(~mask, NEG).max(dim=-1).values
            return torch.where(v <= NEG + 0.5, torch.full_like(v, -1.0), v)

        Hc = h_ok.sum(dim=1).float().clamp(min=1.0)[:, None]
        f = [mx(hk), (sim * hk).sum(dim=-1) / Hc]
        k = min(10, H)
        top = sim.masked_fill(~hk, NEG).topk(k, dim=-1).values.clamp(min=0.0)
        f += [top[..., : min(3, k)].sum(dim=-1) / 3.0, top.sum(dim=-1) / 10.0]
        for L in (5, 20):
            mk = h_ok.clone()
            if L < H:
                mk[:, L:] = False
            f.append(mx(mk[:, None, :]))
        w = torch.exp(-torch.arange(H, device=dev, dtype=torch.float32) / 20.0)[None, :] * h_ok.float()
        f.append((sim * w[:, None, :]).sum(dim=-1) / w.sum(dim=-1).clamp(min=1e-6)[:, None])
        g = ETG.to(dev)[et.long().clamp(0, 10)]
        for e in range(8):
            f.append(mx((h_ok & (g == e))[:, None, :]))
        same = (cc[:, :, None] == hc[:, None, :]) & hk
        sc = same.sum(dim=-1).float()
        f += [
            torch.log1p(sc) / 5.5,
            sc / Hc,
            torch.log1p(same[:, :, : min(20, H)].sum(dim=-1).float()) / 3.0,
            mx(same),
        ]
        deep = h_ok & (g >= 1) & (g <= 6)
        f += [
            mx(same & deep[:, None, :]),
            torch.log1p((same & deep[:, None, :]).sum(dim=-1).float()) / 5.5,
        ]
        for th in (0.9, 0.75):
            f.append(torch.log1p(((sim > th) & hk).sum(dim=-1).float()) / 5.5)
    else:
        sim = torch.zeros((B, M, 0), dtype=torch.float32, device=dev)
        m1 = torch.full((B, M), -1.0, dtype=torch.float32, device=dev)
        z0 = torch.zeros((B, M), dtype=torch.float32, device=dev)
        f = [
            m1, z0, z0, z0, m1, m1, z0,
            m1, m1, m1, m1, m1, m1, m1, m1,
            z0, z0, z0, m1,
            m1, z0,
            z0, z0,
        ]

    Un = F.normalize(U.float(), dim=-1)
    f += [torch.einsum("bmd,bd->bm", Cn_f, Un), Craw_norm.float() / 300.0]

    cm_f = c_ok.float()
    n = cm_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    for v in (f[0], f[-2]):
        mu = (v * cm_f).sum(dim=1, keepdim=True) / n
        sd = (((v - mu) ** 2 * cm_f).sum(dim=1, keepdim=True) / n).sqrt()
        f.append(((v - mu) / (sd + 1e-3)) * cm_f)

    out = torch.stack(f, dim=-1)
    return out, sim


def sim_extra(sim: Tensor, h_ok: Tensor, es: Tensor) -> Tensor:
    """Extra similarity features (``N_SIMX = 10``): last 1/3/10, per event-source 0..4, best pos, 2nd best."""
    B, M, H = sim.shape
    dev = sim.device
    if H == 0:
        m1 = torch.full((B, M), -1.0, dtype=torch.float32, device=dev)
        z0 = torch.zeros((B, M), dtype=torch.float32, device=dev)
        return torch.stack([m1, m1, m1, m1, m1, m1, m1, m1, z0, m1], dim=-1)

    sim_f = sim.float()
    hp = torch.arange(H, device=dev)[None, :]

    def mx(mask: Tensor) -> Tensor:
        v = sim_f.masked_fill(~mask[:, None, :], NEG).max(dim=-1).values
        return torch.where(v <= NEG + 0.5, torch.full_like(v, -1.0), v)

    f = [mx(h_ok & (hp < L)) for L in (1, 3, 10)] + [mx(h_ok & (es == k)) for k in range(5)]
    sm = sim_f.masked_fill(~h_ok[:, None, :], NEG)
    best = sm.argmax(dim=-1).float()
    f.append(torch.log1p(best) / 5.5)
    if H >= 2:
        sec = sm.topk(2, dim=-1).values.clamp(min=-1.0)[..., -1]
    else:
        sec = torch.full((B, M), -1.0, dtype=torch.float32, device=dev)
    f.append(sec)
    return torch.stack(f, dim=-1)


def sim_feats_lm(
    sim: Tensor,
    Cf: Tensor,
    Uf: Tensor,
    h_ok: Tensor,
    et: Tensor,
    es: Tensor,
) -> Tensor:
    """Differentiable similarity features in a learned metric (``N_LM = 26``)."""
    B, M, H = sim.shape
    dev = sim.device
    cos_u = torch.einsum("bmd,bd->bm", Cf, Uf)
    has_h = (h_ok.sum(dim=1).float()[:, None] > 0).float()

    if H == 0:
        m1 = torch.full((B, M), -1.0, dtype=Cf.dtype, device=dev)
        z0 = torch.zeros((B, M), dtype=Cf.dtype, device=dev)
        f = [m1, z0, m1, m1, m1, z0] + [m1] * 5 + [m1] * 8 + [m1] * 5 + [cos_u, cos_u * 0.0 + has_h]
        return torch.stack(f, dim=-1)

    hk = h_ok[:, None, :]
    hp = torch.arange(H, device=dev)[None, :]

    def mx(mask: Tensor) -> Tensor:
        v = sim.masked_fill(~mask, NEG).max(dim=-1).values
        return torch.where(v <= NEG + 0.5, torch.full_like(v, -1.0), v)

    Hc = h_ok.sum(dim=1).float().clamp(min=1.0)[:, None]
    f = [mx(hk), (sim * hk).sum(dim=-1) / Hc]
    k = min(10, H)
    top = sim.masked_fill(~hk, NEG).topk(k, dim=-1).values.clamp(min=-1.0)
    if k < 10:
        top = F.pad(top, (0, 10 - k), value=-1.0)
    f += [top[..., :3].mean(dim=-1), top.mean(dim=-1), top[..., 1]]
    w = torch.exp(-torch.arange(H, device=dev, dtype=torch.float32) / 20.0)[None, :] * h_ok.float()
    f.append((sim * w[:, None, :]).sum(dim=-1) / w.sum(dim=-1).clamp(min=1e-6)[:, None])
    f += [mx((h_ok & (hp < L))[:, None, :]) for L in (1, 3, 5, 10, 20)]
    g = ETG.to(dev)[et.long().clamp(0, 10)]
    f += [mx((h_ok & (g == e))[:, None, :]) for e in range(8)]
    f += [mx((h_ok & (es == q))[:, None, :]) for q in range(5)]
    f += [cos_u, cos_u * 0.0 + has_h]
    return torch.stack(f, dim=-1)


class FeedStats(nn.Module):
    """Order statistics of ``k`` per-candidate features inside feed and (feed, category).

    Returns ``6 * k + 2`` features (``N_F2 = 74`` for ``k = 12``). Running variance ``gvar``
    is updated strictly when ``self.training`` is True so ``eval()`` is 100% batch-size invariant.
    """

    def __init__(self, k: int = N_F2X) -> None:
        super().__init__()
        self.k = int(k)
        self.register_buffer("gvar", torch.ones(self.k, dtype=torch.float32))
        self.register_buffer("inited", torch.zeros((), dtype=torch.float32))
        self._inited_flag: bool = False

    def _load_from_state_dict(
        self,
        state_dict: Any,
        prefix: str,
        local_metadata: Any,
        strict: bool,
        missing_keys: List[str],
        unexpected_keys: List[str],
        error_msgs: List[str],
    ) -> None:
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        # Re-read buffer once on next training step so fresh/resumed state_dicts stay exact.
        self._inited_flag = False

    @torch.no_grad()
    def forward(self, X: Tensor, cm: Tensor, cc: Tensor) -> Tensor:
        X = X.float()
        B, M, _ = X.shape
        c = cm.float()
        c3 = c[..., None]
        n = c.sum(dim=1).clamp(min=1.0)[:, None, None]
        mean = (X * c3).sum(dim=1, keepdim=True) / n
        var = (((X - mean) ** 2) * c3).sum(dim=1, keepdim=True) / n
        if self.training:
            bv = var.mean(dim=0).flatten()
            if not self._inited_flag and self.inited.item() == 0.0:
                self.gvar.copy_(bv)
                self.inited.fill_(1.0)
                self._inited_flag = True
            else:
                self._inited_flag = True
                self.gvar.lerp_(bv, 0.01)
        zs = (X - mean) / torch.sqrt(((n - 1.0) * var + 10.0 * self.gvar) / (n + 9.0) + 1e-8)
        top = X.masked_fill(~cm[..., None], -1e4).topk(min(2, M), dim=1).values
        mx1 = top[:, :1]
        mx2 = top[:, 1:2] if M >= 2 else mx1
        mx2 = torch.where(mx2 <= -5e3, mx1, mx2)
        d1 = X - mx1
        d2 = X - mx2
        tol = 1e-5
        diff_cmp = X[:, :, None, :] - X[:, None, :, :]  # [B, M_i, M_j, K]: X_i - X_j
        lt = (diff_cmp > tol).float()
        eq = (diff_cmp.abs() <= tol).float()
        score_cmp = lt + 0.5 * eq  # self (j==i) has eq=1 -> +0.5, exact tie-safe midpoint rank
        same = (cc[:, :, None] == cc[:, None, :]) & cm[:, None, :]
        r_all = (score_cmp * cm[:, None, :, None].float()).sum(dim=2) / n
        ncat = same.sum(dim=2).float().clamp(min=1.0)[..., None]
        r_cat = (score_cmp * same[..., None].float()).sum(dim=2) / ncat
        cmean = torch.einsum("bij,bjk->bik", same.float(), X) / ncat
        out = torch.cat([r_all, d1, d2, zs, X - cmean, r_cat, ncat / n, torch.log1p(ncat) / 5.7], dim=-1)
        return out * c3


class HistoryRepDedup(nn.Module):
    """REP=1/2 history multiplicity deduplication computed from ``hi`` and ``hm``."""

    def __init__(self, d: int, rep: int = 2) -> None:
        super().__init__()
        self.d = int(d)
        self.rep = int(rep)
        if self.rep >= 1:
            self.h_rep_proj = nn.Linear(2, self.d)
            nn.init.zeros_(self.h_rep_proj.weight)
            nn.init.zeros_(self.h_rep_proj.bias)
        else:
            self.h_rep_proj = None

    @staticmethod
    @torch.no_grad()
    def compute_rep_tensors(
        hm: Tensor,
        hi: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Return ``(h_rep, log_rep, h_first)`` all float32 ``[B, H]``."""
        B, H = hm.shape
        dev = hm.device
        if H == 0 or hi is None:
            return (
                torch.ones((B, H), device=dev, dtype=torch.float32),
                torch.zeros((B, H), device=dev, dtype=torch.float32),
                hm.float(),
            )
        eq = (hi[:, :, None] == hi[:, None, :]) & hm[:, None, :] & hm[:, :, None]
        h_rep = eq.sum(dim=2).float().clamp(min=1.0)
        log_rep = torch.log(h_rep) * hm.float()
        tri = torch.tril(torch.ones((H, H), dtype=torch.bool, device=dev), diagonal=-1)
        h_first = (~(eq & tri[None, :, :]).any(dim=2) & hm).float()
        return h_rep, log_rep, h_first

    def forward(
        self,
        hm: Tensor,
        hi: Optional[Tensor] = None,
    ) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
        """Return ``(h_rep, log_rep, h_first, h_rep_emb)`` (all ``None`` when ``rep == 0``)."""
        if self.rep <= 0:
            return None, None, None, None
        h_rep, log_rep, h_first = self.compute_rep_tensors(hm, hi=hi)
        if hm.shape[1] == 0 or self.h_rep_proj is None:
            h_rep_emb = torch.zeros(
                (hm.shape[0], hm.shape[1], self.d),
                device=hm.device,
                dtype=self.h_rep_proj.weight.dtype if self.h_rep_proj is not None else torch.float32,
            )
        else:
            rfeat = torch.stack([torch.log1p(h_rep) / 3.0, h_first], dim=-1) * hm[..., None].float()
            h_rep_emb = self.h_rep_proj(rfeat.to(self.h_rep_proj.weight.dtype)) * hm[..., None].to(
                self.h_rep_proj.weight.dtype
            )
        return h_rep, log_rep, h_first, h_rep_emb


class TargetAttn(nn.Module):
    """DIN-style target attention on similarity with TAV and REP=1/2 support."""

    def __init__(
        self,
        d: int,
        nh: int = 8,
        dv: int = 32,
        tav: bool = True,
        rep_attn: int = 0,
        zero_init_out: bool = False,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.nh = int(nh)
        self.dv = int(dv)
        self.tav = bool(tav)
        self.rep_attn = int(rep_attn)

        w_base = [4.0, 8.0, 16.0, 32.0, 4.0, 8.0, 16.0, 32.0]
        d_base = [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.5, 2.0]
        w_init = [w_base[i % len(w_base)] for i in range(self.nh)]
        d_init = [d_base[i % len(d_base)] for i in range(self.nh)]

        self.w = nn.Parameter(torch.tensor(w_init, dtype=torch.float32))
        self.decay = nn.Parameter(torch.tensor(d_init, dtype=torch.float32))
        self.b_et = nn.Embedding(16, self.nh)
        self.b_es = nn.Embedding(32, self.nh)
        self.b_same = nn.Parameter(torch.zeros(self.nh))
        nn.init.zeros_(self.b_et.weight)
        nn.init.zeros_(self.b_es.weight)

        self.hv = nn.Linear(128, self.nh * self.dv)
        self.cv = nn.Linear(128, self.nh * self.dv)
        if self.tav:
            self.v_et = nn.Embedding(16, self.nh * self.dv)
            self.v_es = nn.Embedding(32, self.nh * self.dv)
            self.v_pos = nn.Linear(1, self.nh * self.dv)
            for p in (self.v_et.weight, self.v_es.weight, self.v_pos.weight, self.v_pos.bias):
                nn.init.zeros_(p)

        self.out = nn.Sequential(
            nn.Linear(2 * self.nh * self.dv + 2 * self.nh, 2 * self.d),
            nn.GELU(),
            nn.Linear(2 * self.d, self.d),
        )
        if zero_init_out:
            nn.init.zeros_(self.out[2].weight)
            nn.init.zeros_(self.out[2].bias)

        if self.rep_attn >= 1:
            self.w_rep = nn.Parameter(torch.ones(self.nh))
            self.v_rep = nn.Linear(2, self.nh * self.dv, bias=False)
            nn.init.zeros_(self.v_rep.weight)
            n_rf = 2 * self.nh + (7 if self.rep_attn >= 2 else 3)
            self.rep_out = nn.Linear(n_rf, self.d)
            nn.init.zeros_(self.rep_out.weight)
            nn.init.zeros_(self.rep_out.bias)
            if self.rep_attn >= 2:
                self.b_old = nn.Parameter(torch.zeros(self.nh))

    def forward(
        self,
        sim: Tensor,
        Cn: Tensor,
        Hn: Tensor,
        h_ok: Tensor,
        et: Tensor,
        es: Tensor,
        same: Tensor,
        h_rep: Optional[Tensor] = None,
        log_rep: Optional[Tensor] = None,
    ) -> Tensor:
        B, M, H = sim.shape
        nh, dv = self.nh, self.dv
        if H == 0:
            return torch.zeros((B, M, self.d), device=Cn.device, dtype=Cn.dtype)

        et_c = et.long().clamp(0, 15)
        es_c = es.long().clamp(0, 31)
        t = torch.log1p(torch.arange(H, device=sim.device, dtype=torch.float32))

        with fp32_autocast_disabled(sim):
            sim_f = sim.float()
            logit = (
                sim_f[..., None] * self.w.float()
                + (self.b_et(et_c).float() + self.b_es(es_c).float())[:, None]
                + same[..., None].float() * self.b_same.float()
                - self.decay.float() * t[None, None, :, None]
            )
            if self.rep_attn >= 1 and log_rep is not None:
                logit = logit - log_rep.float()[:, None, :, None] * self.w_rep.float()
                if self.rep_attn >= 2:
                    old_m = (torch.arange(H, device=sim.device) >= 20).float()
                    logit = logit + old_m[None, None, :, None] * self.b_old.float()
            h_ok4 = h_ok[:, None, :, None]
            logit_m = logit.masked_fill(~h_ok4, -1e4)
            attn_f = torch.softmax(logit_m, dim=2) * h_ok4.float()
            ssoft = (attn_f * sim_f[..., None]).sum(dim=2)

        hv = self.hv(Hn.to(self.hv.weight.dtype))
        if self.tav:
            hv = hv + (
                self.v_et(et_c)
                + self.v_es(es_c)
                + self.v_pos((t / 5.5)[None, :, None].expand(B, H, 1).to(self.v_pos.weight.dtype))
            ).to(hv.dtype)
        if self.rep_attn >= 1 and h_rep is not None and log_rep is not None:
            r_in = torch.stack([log_rep.float() / 2.0, (h_rep.float() < 1.5).float()], dim=-1) * h_ok[..., None].float()
            hv = hv + self.v_rep(r_in.to(self.v_rep.weight.dtype)).to(hv.dtype)

        attn = attn_f.to(hv.dtype)
        pooled = torch.einsum("bmhn,bhnv->bmnv", attn, hv.view(B, H, nh, dv))
        prod = pooled * self.cv(Cn.to(self.cv.weight.dtype)).view(B, M, nh, dv).to(pooled.dtype)
        out_in = torch.cat([pooled.flatten(2), prod.flatten(2), ssoft.to(pooled.dtype), prod.sum(dim=-1)], dim=-1)
        y = self.out(out_in.to(self.out[0].weight.dtype))

        if self.rep_attn >= 1 and h_rep is not None and log_rep is not None:
            with fp32_autocast_disabled(sim):
                inv_rep = h_ok.float() / h_rep.float().clamp(min=1.0)
                n_uniq = inv_rep.sum(dim=1).clamp(min=1.0)
                has_h = h_ok.any(dim=1).float()[:, None, None]
                lse_ded = (
                    (torch.logsumexp(logit_m, dim=2) - torch.log(n_uniq)[:, None, None]).clamp(-15.0, 25.0)
                ) * has_h
                w_lrep = (attn_f * log_rep.float()[:, None, :, None]).sum(dim=2)
                with torch.no_grad():
                    u75 = torch.log1p(((sim_f > 0.75).float() * inv_rep[:, None, :]).sum(dim=-1)) / 3.0
                    u85 = torch.log1p(((sim_f > 0.85).float() * inv_rep[:, None, :]).sum(dim=-1)) / 3.0
                    once_m = h_ok & (h_rep < 1.5)
                    sm_o = sim_f.masked_fill(~once_m[:, None, :], NEG).max(dim=-1).values
                    sm_o = torch.where(sm_o <= NEG + 0.5, torch.full_like(sm_o, -1.0), sm_o)
                    extra_list = [u75[..., None], u85[..., None], sm_o[..., None]]
                    if self.rep_attn >= 2:
                        hp = torch.arange(H, device=sim.device)[None, :]

                        def _mx(msk: Tensor) -> Tensor:
                            v = sim_f.masked_fill(~msk[:, None, :], NEG).max(dim=-1).values
                            return torch.where(v <= NEG + 0.5, torch.full_like(v, -1.0), v)

                        sim_old20 = _mx(h_ok & (hp >= 20))
                        sim_old50 = _mx(h_ok & (hp >= 50))
                        sim_once_deep = _mx(once_m & (et_c >= 2))
                        mean_all = (sim_f * h_ok[:, None, :].float()).sum(dim=-1) / h_ok.sum(dim=1).float().clamp(
                            min=1.0
                        )[:, None]
                        mean_uniq = (sim_f * inv_rep[:, None, :]).sum(dim=-1) / n_uniq[:, None]
                        extra_list += [
                            sim_old20[..., None],
                            sim_old50[..., None],
                            sim_once_deep[..., None],
                            (mean_uniq - mean_all)[..., None],
                        ]
                rep_feats = torch.cat([lse_ded / 10.0, w_lrep / 2.0] + extra_list, dim=-1)
            y = y + self.rep_out(rep_feats.to(self.rep_out.weight.dtype)).to(y.dtype)
        has_any_h = h_ok.any(dim=1).float()[:, None, None].to(y.dtype)
        return (y * has_any_h).to(Cn.dtype)


class CleanCandGeo(nn.Module):
    """Clean in-feed candidate-to-candidate geometry (CGEO=1/2/3) strictly inside trunk."""

    def __init__(
        self,
        d: int,
        nh: int = 8,
        dv: int = 16,
        r: int = 64,
        version: int = 3,
        d_uc: int = 64,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.nh = int(nh)
        self.dv = int(dv)
        self.version = int(version)

        w_base = [4.0, 8.0, 16.0, 32.0, 4.0, 8.0, 16.0, 32.0]
        self.w = nn.Parameter(torch.tensor([w_base[i % len(w_base)] for i in range(self.nh)], dtype=torch.float32))
        self.b_same = nn.Parameter(torch.zeros(self.nh))
        self.gA = nn.Linear(128, r, bias=False)
        nn.init.orthogonal_(self.gA.weight)
        self.gB = nn.Linear(r, 128, bias=False)
        nn.init.zeros_(self.gB.weight)
        self.hv = nn.Linear(128, self.nh * self.dv)
        self.cv = nn.Linear(128, self.nh * self.dv)

        if self.version >= 3:
            self.uC_A = nn.Linear(128, r, bias=False)
            nn.init.orthogonal_(self.uC_A.weight)
            self.uC_B = nn.Linear(r, 128, bias=False)
            nn.init.zeros_(self.uC_B.weight)
            self.uU_A = nn.Linear(128, r, bias=False)
            nn.init.orthogonal_(self.uU_A.weight)
            self.uU_B = nn.Linear(r, 128, bias=False)
            nn.init.zeros_(self.uU_B.weight)
            self.u_had = nn.Linear(128, d_uc, bias=False)
            self.c_had = nn.Linear(128, d_uc, bias=False)
            self.uc_norm = nn.LayerNorm(d_uc + 4)
            self.uc_out = nn.Sequential(nn.Linear(d_uc + 4, self.d), nn.GELU(), nn.Linear(self.d, self.d))
            nn.init.zeros_(self.uc_out[2].weight)
            nn.init.zeros_(self.uc_out[2].bias)
            k = 2 * self.nh * self.dv + 5 * self.nh + 2 + 5 * self.nh + 11
        else:
            k = 2 * self.nh * self.dv + 3 * self.nh + 2 + 5 * self.nh + (0 if self.version >= 2 else 1)

        self.norm = nn.LayerNorm(k)
        self.out = nn.Sequential(nn.Linear(k, 2 * self.d), nn.GELU(), nn.Linear(2 * self.d, self.d))
        nn.init.zeros_(self.out[2].weight)
        nn.init.zeros_(self.out[2].bias)

    def forward(
        self,
        Cn: Tensor,
        simh: Tensor,
        h_ok: Tensor,
        cm: Tensor,
        cc: Tensor,
        f: Tensor,
        c_ok: Tensor,
        U: Tensor,
    ) -> Tensor:
        B, M = cm.shape
        nh, dv = self.nh, self.dv
        with fp32_autocast_disabled(Cn):
            ff = f.float() * cm.float()[..., None]
            Cf = Cn.float() * cm.float()[..., None]
            Cl = Cf + 0.1 * F.linear(F.gelu(F.linear(Cf, self.gA.weight.float())), self.gB.weight.float())
            Cl = Cl * torch.rsqrt((Cl * Cl).sum(dim=-1, keepdim=True) + 1e-8)
            S_pair = torch.stack([Cf @ Cf.transpose(1, 2), Cl @ Cl.transpose(1, 2)], dim=-1)
            S = S_pair.repeat_interleave(max(nh // 2, 1), dim=-1)[..., :nh]
            ok = cm[:, :, None] & cm[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=cm.device)[None]
            same_cc = cc[:, :, None] == cc[:, None, :]
            logit = (S * self.w.float() + same_cc.float()[..., None] * self.b_same.float()).masked_fill(
                ~ok[..., None], -1e4
            )
            n = ok.sum(dim=2).clamp(min=1).float()[..., None]
            attn = torch.softmax(logit, dim=2) * ok[..., None].float()
            dens = ((torch.logsumexp(logit, dim=2) - torch.log(n)) / self.w.float().abs().clamp(min=1.0)).clamp(
                min=-5.0
            )
            ssoft = (attn * S).sum(dim=2)
            mxS = S[..., [0, min(nh // 2, nh - 1)]].masked_fill(~ok[..., None], -1.0).max(dim=2).values
            df = ff[:, :, None, :] - torch.einsum("bmjn,bjk->bmnk", attn, ff)

            if simh.shape[2] > 0:
                hmx = simh.float().masked_fill(~h_ok[:, None, :], -1.0).max(dim=2).values
            else:
                hmx = torch.full((B, M), -1.0, device=Cf.device, dtype=torch.float32)
            dh = hmx[..., None] - torch.einsum("bmjn,bj->bmn", attn, hmx)

            hv_f = F.linear(Cf, self.hv.weight.float(), self.hv.bias.float()).view(B, M, nh, dv)
            cv_f = F.linear(Cf, self.cv.weight.float(), self.cv.bias.float()).view(B, M, nh, dv)
            pooled = torch.einsum("bmjn,bjnv->bmnv", attn, hv_f)
            prod = pooled * cv_f
            has_nb = ok.any(dim=2).float()[..., None]
            c3 = cm.float()[..., None]

            if self.version >= 3:
                c_ok_f = (c_ok & cm).float()
                nc = c3.sum(dim=1, keepdim=True).clamp(min=1.0)
                Uf = F.normalize(U.float(), dim=-1)

                sim_u = (Cf * Uf[:, None, :]).sum(dim=-1) * c_ok_f
                Cu = Cf + 0.1 * F.linear(F.gelu(F.linear(Cf, self.uC_A.weight.float())), self.uC_B.weight.float())
                Cu = Cu * torch.rsqrt((Cu * Cu).sum(dim=-1, keepdim=True) + 1e-8)
                Uu = Uf + 0.1 * F.linear(F.gelu(F.linear(Uf, self.uU_A.weight.float())), self.uU_B.weight.float())
                Uu = Uu * torch.rsqrt((Uu * Uu).sum(dim=-1, keepdim=True) + 1e-8)
                sim_u2 = (Cu * Uu[:, None, :]).sum(dim=-1) * c_ok_f

                n_cok = c_ok_f.sum(dim=1, keepdim=True).clamp(min=1.0)
                u_mu = (sim_u * c_ok_f).sum(dim=1, keepdim=True) / n_cok
                u_sd = (((sim_u - u_mu) ** 2 * c_ok_f).sum(dim=1, keepdim=True) / n_cok + 1e-6).sqrt()
                sim_u_z = ((sim_u - u_mu) / (u_sd + 1e-2)) * c_ok_f
                u2_mu = (sim_u2 * c_ok_f).sum(dim=1, keepdim=True) / n_cok
                u2_sd = (((sim_u2 - u2_mu) ** 2 * c_ok_f).sum(dim=1, keepdim=True) / n_cok + 1e-6).sqrt()
                sim_u2_z = ((sim_u2 - u2_mu) / (u2_sd + 1e-2)) * c_ok_f

                uh = (F.linear(Uf, self.u_had.weight.float())[:, None, :] * F.linear(Cf, self.c_had.weight.float())) * c_ok_f[..., None]
                uc_in = torch.cat(
                    [uh, sim_u[..., None], sim_u2[..., None], sim_u_z[..., None], sim_u2_z[..., None]], dim=-1
                )
                uc_n = F.layer_norm(uc_in, self.uc_norm.normalized_shape, self.uc_norm.weight.float(), self.uc_norm.bias.float(), self.uc_norm.eps)
                o_uc = F.linear(
                    F.gelu(F.linear(uc_n, self.uc_out[0].weight.float(), self.uc_out[0].bias.float())),
                    self.uc_out[2].weight.float(),
                    self.uc_out[2].bias.float(),
                ) * c3

                du = sim_u[..., None] - torch.einsum("bmjn,bj->bmn", attn, sim_u)
                du2 = sim_u2[..., None] - torch.einsum("bmjn,bj->bmn", attn, sim_u2)

                sc_ok = same_cc & ok
                n_sc = sc_ok.sum(dim=2).float()
                sc_gate = (n_sc / (n_sc + 3.0)) * (n_sc > 0).float()
                w_sc = sc_ok.float() / n_sc.clamp(min=1.0)[..., None]
                cat_df = (ff - torch.einsum("bmj,bjk->bmk", w_sc, ff)) * sc_gate[..., None]
                cat_dh = (hmx - torch.einsum("bmj,bj->bm", w_sc, hmx)) * sc_gate
                cat_du = (sim_u - torch.einsum("bmj,bj->bm", w_sc, sim_u)) * sc_gate
                cat_du2 = (sim_u2 - torch.einsum("bmj,bj->bm", w_sc, sim_u2)) * sc_gate
                cat_share = (n_sc + 1.0) / (n.squeeze(-1) + 1.0)
                cat_share_c = (cat_share - (cat_share * cm.float()).sum(dim=1, keepdim=True) / nc.squeeze(-1)) * cm.float()
                has_sc = (n_sc > 0).float()

                c_valid = Cf * c_ok_f[..., None]
                cent = c_valid.sum(dim=1, keepdim=True) - c_valid
                cent = cent * torch.rsqrt((cent * cent).sum(dim=-1, keepdim=True) + 1e-8)
                cent_sim = (Cf * cent).sum(dim=-1) * c_ok_f
                cent_sim_c = (cent_sim - (cent_sim * c_ok_f).sum(dim=1, keepdim=True) / n_cok) * c_ok_f

                dens = (dens - (dens * c3).sum(dim=1, keepdim=True) / nc) * c3
                ssoft = (ssoft - (ssoft * c3).sum(dim=1, keepdim=True) / nc) * c3
                mxS = (mxS - (mxS * c3).sum(dim=1, keepdim=True) / nc) * c3

                feat = torch.cat(
                    [
                        pooled.flatten(2),
                        prod.flatten(2),
                        ssoft,
                        dens,
                        mxS,
                        df.flatten(2),
                        dh,
                        du,
                        du2,
                        cat_df,
                        cat_dh[..., None],
                        cat_du[..., None],
                        cat_du2[..., None],
                        cat_share_c[..., None],
                        has_sc[..., None],
                        cent_sim_c[..., None],
                    ],
                    dim=-1,
                ) * has_nb
                fn = F.layer_norm(feat, self.norm.normalized_shape, self.norm.weight.float(), self.norm.bias.float(), self.norm.eps)
                o_geo = F.linear(
                    F.gelu(F.linear(fn, self.out[0].weight.float(), self.out[0].bias.float())),
                    self.out[2].weight.float(),
                    self.out[2].bias.float(),
                )
                gate = n / (n + 20.0)
                o = o_geo * gate * has_nb * c3 + o_uc
            elif self.version >= 2:
                nc = c3.sum(dim=1, keepdim=True).clamp(min=1.0)
                dens = (dens - (dens * c3).sum(dim=1, keepdim=True) / nc) * c3
                ssoft = (ssoft - (ssoft * c3).sum(dim=1, keepdim=True) / nc) * c3
                mxS = (mxS - (mxS * c3).sum(dim=1, keepdim=True) / nc) * c3
                feat = torch.cat([pooled.flatten(2), prod.flatten(2), ssoft, dens, mxS, df.flatten(2), dh], dim=-1) * has_nb
                fn = F.layer_norm(feat, self.norm.normalized_shape, self.norm.weight.float(), self.norm.bias.float(), self.norm.eps)
                o_geo = F.linear(
                    F.gelu(F.linear(fn, self.out[0].weight.float(), self.out[0].bias.float())),
                    self.out[2].weight.float(),
                    self.out[2].bias.float(),
                )
                gate = n / (n + 20.0)
                o = o_geo * gate * has_nb * c3
            else:
                feat = (
                    torch.cat(
                        [pooled.flatten(2), prod.flatten(2), ssoft, dens, mxS, df.flatten(2), dh, torch.log(n) / 5.0],
                        dim=-1,
                    )
                    * has_nb
                )
                fn = F.layer_norm(feat, self.norm.normalized_shape, self.norm.weight.float(), self.norm.bias.float(), self.norm.eps)
                o_geo = F.linear(
                    F.gelu(F.linear(fn, self.out[0].weight.float(), self.out[0].bias.float())),
                    self.out[2].weight.float(),
                    self.out[2].bias.float(),
                )
                o = o_geo * has_nb * c3
        return o.to(Cn.dtype)


class MatchTrace(nn.Module):
    """1D dilated conv trace over ``[M, H]`` similarity trajectories."""

    def __init__(
        self,
        d: int,
        c: int = 32,
        dil: Sequence[int] = (1, 2, 4, 8),
        with_rep: bool = False,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.c = int(c)
        self.with_rep = bool(with_rep)
        self.et = nn.Embedding(16, 8)
        self.es = nn.Embedding(32, 4)
        self.inp = nn.Linear(3 + 8 + 4 + 1 + (1 if self.with_rep else 0), self.c)
        self.convs = nn.ModuleList([nn.Conv1d(self.c, self.c, 5, padding=2 * int(k), dilation=int(k)) for k in dil])
        self.pw = nn.Linear(self.c, 1)
        self.out = nn.Sequential(
            nn.LayerNorm(3 * self.c),
            nn.Linear(3 * self.c, 2 * self.d),
            nn.GELU(),
            nn.Linear(2 * self.d, self.d),
        )
        nn.init.zeros_(self.out[3].weight)
        nn.init.zeros_(self.out[3].bias)

    def forward(
        self,
        sim2: Tensor,
        Cn: Tensor,
        Hn: Tensor,
        h_ok: Tensor,
        et: Tensor,
        es: Tensor,
        same: Tensor,
        log_rep: Optional[Tensor] = None,
    ) -> Tensor:
        B, M, H = sim2.shape
        if H == 0:
            return torch.zeros((B, M, self.d), device=Cn.device, dtype=Cn.dtype)

        c = self.c
        et_c = et.long().clamp(0, 15)
        es_c = es.long().clamp(0, 31)
        sim = torch.einsum("bmd,bhd->bmh", Cn.float(), Hn.float())
        hp = (torch.log1p(torch.arange(H, device=sim.device, dtype=torch.float32)) / 5.5)[None, :, None].expand(
            B, H, 1
        )
        ed = self.et.weight.dtype
        parts = [self.et(et_c), self.es(es_c), hp.to(ed)]
        if self.with_rep:
            lr = (log_rep.float() / 2.0)[..., None].to(ed) if log_rep is not None else torch.zeros_like(hp, dtype=ed)
            parts.append(lr)
        e = torch.cat(parts, dim=-1)
        x = torch.cat(
            [
                sim2[..., None].to(ed),
                sim[..., None].to(ed),
                same[..., None].to(ed),
                e[:, None].expand(B, M, H, e.shape[-1]),
            ],
            dim=-1,
        )
        mk = h_ok[:, None, :].expand(B, M, H).reshape(B * M, 1, H)
        mk_f = mk.to(ed)
        x = self.inp(x).reshape(B * M, H, c).transpose(1, 2) * mk_f
        for conv in self.convs:
            x = x + F.gelu(conv(x)) * mk_f
        mx = x.masked_fill(~mk, -1e4).max(dim=2).values
        mean = x.sum(dim=2) / mk_f.sum(dim=2).clamp(min=1.0)
        with fp32_autocast_disabled(x):
            logits = self.pw(x.transpose(1, 2)).squeeze(-1).float().masked_fill(~mk[:, 0], -1e4)
            a = torch.softmax(logits, dim=-1).to(x.dtype)
        at = (x * a[:, None, :]).sum(dim=2)
        has = mk.any(dim=2).to(x.dtype)
        out = self.out(torch.cat([mx * has, mean, at * has], dim=-1)).view(B, M, self.d)
        has_any_h = h_ok.any(dim=1).float()[:, None, None].to(out.dtype)
        return (out * has_any_h).to(Cn.dtype)


__all__ = [
    "NEG",
    "ETG",
    "ETG_VALUES",
    "N_SIM",
    "N_SIMX",
    "N_LM",
    "N_F2X",
    "N_F2",
    "fp32_autocast_disabled",
    "RMSNorm",
    "SwiGLU",
    "FP32Linear",
    "FP32LayerNorm",
    "FP32Sequential",
    "ProjMiss",
    "QueryGate",
    "QKNormCrossAttn",
    "QKNormSelfAttn",
    "MaskedHistTCN",
    "LowRankDCNv2",
    "DCNHead",
    "sim_features",
    "sim_extra",
    "sim_feats_lm",
    "FeedStats",
    "HistoryRepDedup",
    "TargetAttn",
    "CleanCandGeo",
    "MatchTrace",
]
