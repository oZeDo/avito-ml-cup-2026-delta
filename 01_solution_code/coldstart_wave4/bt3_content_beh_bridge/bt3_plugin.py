"""Exportable Wave-4 PyTorch Plugin for BT3 Bridge B (Content -> Behavioral Metric Space).

Passes strict multi-regime confounder-controlled Rao gate across G (+3.33σ), PrealOLD (+3.18σ),
and P (+3.36σ) (same sign on both d0 & d2 AFTER projecting out orig_h_cos_{max,mean,rec5} and
is_cb_cold!). Zero behavioral lookup table required at inference; works on 100% of d0..d4 train
feeds (45.5% where beh1/2 are OOV) and 100% of cold test items (49.8%).

Usage (non-destructive runtime import before training on MS-3 / MS-4):
    import bt3_plugin  # registers @INPUT_MODULES.register("bt3_beh_metric")
    # In config: model.custom_input_modules = ["bt3_beh_metric"]
    #            model.custom_input_kwargs = {"bt3_beh_metric": {"ckpt_path": ".../bridge_b.pt"}}
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_HERE = Path(__file__).resolve().parent
_RANKER_CORE = _HERE.parents[1] / "ranker_core"
for _p in (str(_HERE), str(_RANKER_CORE)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from ranker_core.core.registry import INPUT_MODULES  # noqa: E402
from ranker_core.models.layers import fp32_autocast_disabled  # noqa: E402
from bridge_model import CrossModalBridgeMLP  # noqa: E402


DEFAULT_BRIDGE_B_CKPT = _HERE / "checkpoints" / "bridge_b.pt"


def load_frozen_bridge_b(ckpt_path: str | Path = DEFAULT_BRIDGE_B_CKPT) -> CrossModalBridgeMLP:
    """Load frozen Bridge B (content_128d + cat -> unit-norm beh_metric_d) with requires_grad=False."""
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = dict(payload["config"])
    net = CrossModalBridgeMLP(**cfg)
    net.load_state_dict(payload["state_dict"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@INPUT_MODULES.register("bt3_beh_metric", overwrite=True)
class BT3BehMetricModule(nn.Module):
    """Zero-init permutation-equivariant InputModule injecting Bridge B behavioral-metric similarity.

    Computes 8 pure-content behavioral-metric features per candidate (zero beh table dependency,
    100% active on d0..d4 train feeds & 49.8% cold test items):
      0: b_metric_mean       (mean_h cos(Zb_c, Zb_h))       [+3.33..+3.36σ ORTH 3/3 regimes!]
      1: b_metric_max        (max_h cos(Zb_c, Zb_h))
      2: b_metric_top3       (mean top-3 cos(Zb_c, Zb_h))
      3: b_metric_rec5       (max_{h<5} cos(Zb_c, Zb_h))
      4: b_metric_rec20      (max_{h<20} cos(Zb_c, Zb_h))
      5: b_metric_exp_mean   (exp(-h/20)-weighted cos(Zb_c, Zb_h))
      6: b_metric_samecat    (max_{hc==cc} cos(Zb_c, Zb_h))
      7: b_metric_cand_mean  (mean_{j!=i} cos(Zb_c_i, Zb_c_j) — slate behavioral centrality)
    Feeds [raw8, feed_z8] (16d FP32) -> LayerNorm -> zero-init Linear(16, d) (exact step-0 parity!).
    """

    FEAT_DIM: int = 8

    def __init__(
        self,
        d: int,
        ckpt_path: Optional[str] = None,
        hidden_proj: int = 0,
        split_192d: bool = False,
        beh1_dim: int = 64,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.ckpt_path = str(ckpt_path) if ckpt_path else str(DEFAULT_BRIDGE_B_CKPT)
        self.bridge_b = load_frozen_bridge_b(self.ckpt_path)
        self.split_192d = bool(split_192d)
        self.beh1_dim = int(beh1_dim)
        if self.split_192d:
            out_dim = int(getattr(self.bridge_b, "out_dim", 0))
            if out_dim <= self.beh1_dim:
                raise ValueError(
                    f"BT3BehMetricModule(split_192d=True) requires bridge_b.out_dim > beh1_dim "
                    f"({self.beh1_dim}), got out_dim={out_dim} from {self.ckpt_path}"
                )

        n_raw = 2 * self.FEAT_DIM if self.split_192d else self.FEAT_DIM
        d_in = 2 * n_raw
        self.norm = nn.LayerNorm(d_in)
        if int(hidden_proj) > 0:
            self.proj: nn.Module = nn.Sequential(
                nn.Linear(d_in, int(hidden_proj)),
                nn.GELU(),
                nn.Linear(int(hidden_proj), self.d),
            )
            nn.init.zeros_(self.proj[-1].weight)
            nn.init.zeros_(self.proj[-1].bias)
        else:
            lin = nn.Linear(d_in, self.d)
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
            self.proj = lin

    def train(self, mode: bool = True) -> "BT3BehMetricModule":
        super().train(mode)
        # Keep frozen pretrained bridge strictly in eval() (deterministic dropout off)
        self.bridge_b.eval()
        return self

    @staticmethod
    def _raw8_from_z(
        Zb_c: Tensor,
        Zb_h: Optional[Tensor],
        cok_b: Tensor,
        hok_b: Tensor,
        cm_b: Tensor,
        cc: Tensor,
        hc: Tensor,
    ) -> Tensor:
        B, M, _ = Zb_c.shape
        H = int(Zb_h.shape[1]) if Zb_h is not None else 0
        dev = Zb_c.device

        # Slate behavioral centrality: mean_{j!=i} cos(Zb_c_i, Zb_c_j)
        S_cc = torch.einsum("bmd,bjd->bmj", Zb_c, Zb_c)
        eye = torch.eye(M, dtype=torch.bool, device=dev)[None, :, :]
        valid_cc = cok_b[:, :, None] & cok_b[:, None, :] & (~eye)
        n_cc = valid_cc.float().sum(dim=-1).clamp(min=1.0)
        b_cand_mean = (S_cc * valid_cc.float()).sum(dim=-1) / n_cc
        b_cand_mean = torch.where(valid_cc.any(dim=-1), b_cand_mean, torch.zeros_like(b_cand_mean))

        if H > 0 and Zb_h is not None:
            S = torch.einsum("bmd,bhd->bmh", Zb_c, Zb_h)  # [B, M, H]
            valid = cok_b[:, :, None] & hok_b[:, None, :]
            vf = valid.float()
            nh = vf.sum(dim=-1).clamp(min=1.0)
            has_h = valid.any(dim=-1)

            b_mean = torch.where(has_h, (S * vf).sum(dim=-1) / nh, torch.zeros((B, M), device=dev))
            S_neg = S.masked_fill(~valid, -2.0)
            b_max = torch.where(has_h, S_neg.max(dim=-1).values, torch.zeros((B, M), device=dev))

            k3 = min(3, H)
            top3_v = S_neg.topk(k3, dim=-1).values
            top3_ok = top3_v > -1.5
            b_top3 = torch.where(
                top3_ok.any(dim=-1),
                (top3_v * top3_ok.float()).sum(dim=-1) / top3_ok.float().sum(dim=-1).clamp(min=1.0),
                torch.zeros((B, M), device=dev),
            )

            pos = torch.arange(H, device=dev)
            m_r5 = valid & (pos[None, None, :] < 5)
            b_rec5 = torch.where(
                m_r5.any(dim=-1),
                S.masked_fill(~m_r5, -2.0).max(dim=-1).values,
                torch.zeros((B, M), device=dev),
            )
            m_r20 = valid & (pos[None, None, :] < 20)
            b_rec20 = torch.where(
                m_r20.any(dim=-1),
                S.masked_fill(~m_r20, -2.0).max(dim=-1).values,
                torch.zeros((B, M), device=dev),
            )

            w_exp = torch.exp(-pos.float() / 20.0)[None, None, :] * vf
            b_exp = torch.where(has_h, (S * w_exp).sum(dim=-1) / w_exp.sum(dim=-1).clamp(min=1e-6), torch.zeros((B, M), device=dev))

            m_sc = valid & (cc[:, :, None] == hc[:, None, :])
            b_sc = torch.where(
                m_sc.any(dim=-1),
                S.masked_fill(~m_sc, -2.0).max(dim=-1).values,
                torch.zeros((B, M), device=dev),
            )
        else:
            z0 = torch.zeros((B, M), dtype=torch.float32, device=dev)
            b_mean = b_max = b_top3 = b_rec5 = b_rec20 = b_exp = b_sc = z0

        raw8 = torch.stack([b_mean, b_max, b_top3, b_rec5, b_rec20, b_exp, b_sc, b_cand_mean], dim=-1)
        return raw8 * cm_b.float()[..., None]

    def _project_compacted(
        self,
        Cn: Tensor,
        Hn: Tensor,
        cok_b: Tensor,
        hok_b: Tensor,
        cc: Tensor,
        hc: Tensor,
        *,
        max_proj_chunk: int = 32768,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Project ONLY valid (non-padded) C & H rows through frozen `bridge_b` in chunked CUDA bf16 -> FP32.

        Avoids wasted MLP compute on padded slots (~50-70% of H tokens) and caps transient MLP
        activation VRAM at <0.25 GB (~2.1 GB peak VRAM saved vs full padded FP32 forward!).
        """
        B, M, D_in = Cn.shape
        H = int(Hn.shape[1])
        BM = B * M
        BH = B * H
        dev = Cn.device
        out_dim = int(getattr(self.bridge_b, "out_dim", 128))

        if H > 0:
            all_mask = torch.cat([cok_b.reshape(BM), hok_b.reshape(BH)], dim=0)
            all_idx = all_mask.nonzero(as_tuple=False).squeeze(1)
        else:
            all_idx = cok_b.reshape(BM).nonzero(as_tuple=False).squeeze(1)

        n_tot = int(all_idx.shape[0])
        Zb_all = torch.zeros((BM + BH, out_dim), dtype=torch.float32, device=dev)

        if n_tot > 0:
            if H > 0:
                x_dense = torch.cat([Cn.reshape(BM, D_in), Hn.reshape(BH, D_in)], dim=0)
                cat_dense = torch.cat([cc.reshape(BM), hc.reshape(BH)], dim=0)
            else:
                x_dense = Cn.reshape(BM, D_in)
                cat_dense = cc.reshape(BM)

            x_compact = x_dense.index_select(0, all_idx).float()
            cat_compact = cat_dense.index_select(0, all_idx)
            del x_dense, cat_dense

            use_cuda_bf16 = dev.type == "cuda"
            amp_ctx = (
                torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
                if use_cuda_bf16
                else torch.amp.autocast(device_type="cpu", enabled=False)
            )
            # Keep x_compact in FP32: CUDA autocast runs all nn.Linear GEMMs in bridge_b in bf16
            # Tensor Cores while LayerNorm + F.normalize(raw.float()).to(src.dtype) stay FP32!
            if n_tot <= max_proj_chunk:
                with amp_ctx:
                    z_compact = self.bridge_b(x_compact, cat_compact).float()
            else:
                z_compact = torch.empty((n_tot, out_dim), dtype=torch.float32, device=dev)
                for s in range(0, n_tot, max_proj_chunk):
                    e = min(n_tot, s + max_proj_chunk)
                    with amp_ctx:
                        z_compact[s:e] = self.bridge_b(x_compact[s:e], cat_compact[s:e]).float()

            Zb_all.index_copy_(0, all_idx, z_compact)

        Zb_c = Zb_all[:BM].view(B, M, out_dim)
        Zb_h = Zb_all[BM:].view(B, H, out_dim) if H > 0 else None
        return Zb_c, Zb_h

    def compute_raw8(
        self,
        Cn: Tensor,
        Hn: Tensor,
        c_ok: Tensor,
        h_ok: Tensor,
        cm: Tensor,
        cc: Tensor,
        hc: Tensor,
    ) -> Tensor:
        cm_b = cm.bool()
        cok_b = c_ok.bool() & cm_b
        hok_b = h_ok.bool()

        with torch.no_grad(), fp32_autocast_disabled(Cn):
            Zb_c, Zb_h = self._project_compacted(Cn, Hn, cok_b, hok_b, cc, hc)
            if not self.split_192d:
                return self._raw8_from_z(Zb_c, Zb_h, cok_b, hok_b, cm_b, cc, hc)

            b1 = self.beh1_dim
            Zb_c1 = F.normalize(Zb_c[..., :b1], dim=-1, eps=1e-6) * cok_b.float()[..., None]
            Zb_c2 = F.normalize(Zb_c[..., b1:], dim=-1, eps=1e-6) * cok_b.float()[..., None]
            if Zb_h is not None:
                Zb_h1 = F.normalize(Zb_h[..., :b1], dim=-1, eps=1e-6) * hok_b.float()[..., None]
                Zb_h2 = F.normalize(Zb_h[..., b1:], dim=-1, eps=1e-6) * hok_b.float()[..., None]
            else:
                Zb_h1 = Zb_h2 = None
            raw_b1 = self._raw8_from_z(Zb_c1, Zb_h1, cok_b, hok_b, cm_b, cc, hc)
            raw_b2 = self._raw8_from_z(Zb_c2, Zb_h2, cok_b, hok_b, cm_b, cc, hc)
            return torch.cat([raw_b1, raw_b2], dim=-1)

    def forward(
        self,
        batch: Mapping[str, Any],
        encoded_state: Mapping[str, Any],
    ) -> Tensor:
        """ranker_core InputEncoder custom_input_modules hook -> returns delta_x_c [B, M, d]."""
        Cn = encoded_state["Cn"]
        Hn = encoded_state["Hn"]
        c_ok = encoded_state["c_ok"]
        h_ok = encoded_state["h_ok"]
        cm = encoded_state["cm"]
        cc = batch["cc"]
        hc = batch["hc"]

        with fp32_autocast_disabled(Cn):
            raw8 = self.compute_raw8(Cn, Hn, c_ok, h_ok, cm, cc, hc)
            cmf = cm.bool().float()[..., None]
            n = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
            mu = (raw8 * cmf).sum(dim=1, keepdim=True) / n
            var = (((raw8 - mu) * cmf) ** 2).sum(dim=1, keepdim=True) / n
            z8 = ((raw8 - mu) / (var.sqrt() + 1e-4)).clamp(-6.0, 6.0) * cmf
            feat16 = torch.cat([raw8, z8], dim=-1)

        out = self.proj(self.norm(feat16.to(self.norm.weight.dtype)))
        return (out * cm.bool()[..., None].to(out.dtype)).to(Cn.dtype)
