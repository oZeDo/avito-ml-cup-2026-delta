"""Isolated Stage-1/Stage-2 shared primitives and BF16-SDPA ``HSTUJointBackbone``.

Implements Moonshot #1 (``HSTU-Joint architecture spec`` §1, §3, §4) strictly inside
``seq_tab_models/hstu/`` with ZERO mutations to ``ranker_core``.

Key guarantees:
  1. Exact 1-to-1 parameter bijection between ``HSTUStage1Pretrain`` and
     Stage-2 ``RankerModel(InputEncoder, HSTUJointBackbone, FP32OutputHead)``.
  2. Exact Chronological <-> Newest-First ``RotaryEmbedding1D`` identity:
       Stage-1: pos = [0, 1, ..., L-1]
       Stage-2: pos = [+1 (USER), 0, -1, ..., -(H-1) (HIST), +1..+1 (CAND)]
     Preserves relative history angles bit-for-bit, aligns [CAND -> HIST]
     with lag p + 1, and guarantees exact G4.1 permutation equivariance &
     G4.2 batch-size invariance.
  3. ``I-14`` ``HistBehRescueBridge`` rescuing ``h_emb == -1`` history tokens
     via synchronized post-dropout ``hb_ok`` with zero-init SiLU gating, exact
     ``0.0`` perturbation on warm tokens (``miss_only``), exact ``0.0`` on
     ``H == 0``, and 100% NaN-safety on padded slots.
  4. Fast BF16 Tensor-Core SDPA under CUDA autocast while keeping
     ``_build_bias_fp32``, Bounded Cosine QK-Norm, and RoPE strictly in FP32,
     and keeping ``FP32OutputHead`` (Contract #6) strictly in FP32.
  5. Hard-coded postmortem guards blocking ``use_xray=True``, ``use_f_sent=True``,
     ``model.norm=True``, ``pairformer_2d/v2``, and ``horizon_censor_v3``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint as _grad_ckpt


def ensure_ranker_core_on_path() -> None:
    """Add read-only ``ranker_core`` and ``seq_tab_models`` roots to ``sys.path`` if absent."""
    here = Path(__file__).resolve()
    seq_tab_root = here.parents[1]
    parent_root = here.parents[2]
    candidates = [
        os.environ.get("RANKER_CORE_ROOT", "").strip(),
        str(parent_root / "ranker_core"),
        "./01_solution_code/ranker_core",
        "/workspace/avito/ranker_core",
    ]
    for cand in candidates:
        if cand and os.path.isdir(os.path.join(cand, "ranker_core")):
            if cand not in sys.path:
                sys.path.insert(0, cand)
            break
    mroot = str(seq_tab_root)
    mparent = str(seq_tab_root.parent)
    if mparent not in sys.path:
        sys.path.insert(0, mparent)
    if mroot not in sys.path:
        sys.path.insert(0, mroot)


ensure_ranker_core_on_path()

from ranker_core.core.config import BehManifoldConfig, ExperimentConfig
from ranker_core.core.registry import ARCHITECTURES
from ranker_core.core.types import ContractViolationError
from ranker_core.models.backbones import BackboneOutput, BaseBackbone
from ranker_core.models.inputs import EncodedFeed
from ranker_core.models.layers import (
    QueryGate,
    RMSNorm,
    SwiGLU,
    fp32_autocast_disabled,
)


# Exact 38-token fresh-parameter partition for Stage-2 differential LR & freeze_steps.
# Every parameter whose dot-delimited name contains none of these tokens belongs
# strictly to the Stage-1 pretrained trunk (item_proj, cat_emb, et_emb, es_emb,
# norm_h, hist_beh_bridge, blocks.{i}.{n1,qkv,log_scale,q_gate,o_proj,n2,ff}).
HSTU_NEW_BLOCKS: Tuple[str, ...] = (
    "user_proj",
    "hpos_emb",
    "num",
    "f_emb",
    "ctx",
    "r_emb",
    "r_u",
    "r_c",
    "fstats",
    "rep_dedup",
    "tattn",
    "mA",
    "mB",
    "mAx",
    "mBx",
    "tattn2",
    "tattn2x",
    "num2",
    "trace",
    "cgeo",
    "caus_enc",
    "beh_enc",
    "extra_enc",
    "ctx_comp",
    "auxp_head",
    "auxp_in",
    "tabr16",
    "norm_c",
    "norm_u",
    "plugin_modules",
    "tok_type",
    "type_bias",
    "xb_ch",
    "xb_hc",
    "xb_cc",
    "w_rep_ch",
    "w_rep_hh",
    "decay_hh",
    "xb_beh_ch",
    "xb_beh_hc",
    "xb_beh_cc",
    "xb_beh_hh",
    "norm_a",
    "head",
)
assert len(HSTU_NEW_BLOCKS) == 44

# Wave-2 superset adding Procrustes coordinate bridge tokens while keeping Wave-1
# HSTU_NEW_BLOCKS (44 tokens) and Wave-1 config_hash() 100% bit-identical!
HSTU_V2_NEW_BLOCKS: Tuple[str, ...] = HSTU_NEW_BLOCKS + (
    "coord_in",
    "coord_norm",
    "coord_out",
    "cand_beh_coord",
)
assert len(HSTU_V2_NEW_BLOCKS) == 48


# ==============================================================================
# 1. EXACT CHRONOLOGICAL <-> NEWEST-FIRST 1D ROTARY EMBEDDING
# ==============================================================================
def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply interleaved FP32 1D RoPE to ``x: [B, heads, S, dh]``."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


def stage1_positions(seq_len: int, device: torch.device) -> Tensor:
    """Chronological Stage-1 positions ``[0, 1, ..., L-1]`` (oldest -> newest)."""
    return torch.arange(int(seq_len), dtype=torch.float32, device=device)


def stage2_positions(h_len: int, m_len: int, device: torch.device) -> Tensor:
    """Stage-2 unified positions ``[+1 (USER), 0..-H+1 (HIST newest-first), +1..+1 (CAND)]``."""
    pos_u = torch.ones((1,), dtype=torch.float32, device=device)
    pos_c = torch.ones((int(m_len),), dtype=torch.float32, device=device)
    if int(h_len) > 0:
        pos_h = -torch.arange(int(h_len), dtype=torch.float32, device=device)
        return torch.cat([pos_u, pos_h, pos_c], dim=0)
    return torch.cat([pos_u, pos_c], dim=0)


class RotaryEmbedding1D(nn.Module):
    """Exact 1D RoPE with non-persistent FP32 ``inv_freq`` buffer."""

    def __init__(self, dh: int, base: float = 10000.0) -> None:
        super().__init__()
        if int(dh) <= 0 or (int(dh) % 2 != 0):
            raise ValueError(f"RotaryEmbedding1D requires positive even head dim, got {dh}")
        self.dh = int(dh)
        self.base = float(base)
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dh, 2, dtype=torch.float32) / float(self.dh)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, pos: Tensor) -> Tuple[Tensor, Tensor]:
        """Compute FP32 ``(cos, sin)`` broadcastable to ``[1, 1, S, dh // 2]``."""
        freqs = torch.outer(pos.float(), self.inv_freq.to(device=pos.device, dtype=torch.float32))
        return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


# ==============================================================================
# 2. I-14: SURGICAL h_emb == -1 HISTORY BEHAVIORAL RESCUE BRIDGE
# ==============================================================================
class HistBehRescueBridge(nn.Module):
    """100% O(d)-invariant zero-init SiLU-gated behavioral history rescue bridge (``I-14``).

    Because behavioral SVD manifolds (``beh_tr_d0_4``, ``beh_tr_d0_8``, ``beh_val_P``,
    ``beh_val_G``, ``beh_test``) are independent per-regime SVDs with arbitrary orthogonal
    rotations ``Q in O(d_m)``, this module NEVER projects raw ``hb_m`` coordinates.
    Instead, for each missing-content history slot (``hm & ~h_ok & hb_ok_m`` under default
    ``i14_mode="miss_only"``), it computes strictly O(d)-invariant within-sequence Gram
    similarities ``G_m[i, j] = <hb_m[i], hb_m[j]>`` against warm content-bearing history
    siblings (``h_ok & hb_ok_m``), pools their ``R^d`` content states ``xh[j]`` via
    ``softmax(tau_m * G_m)``, and injects a zero-init SiLU-gated residual.

    Supports ``causal_dir``:
      - ``"past_oldest_first"``: Stage-1 chronological order (only pools strictly past ``j < i``).
      - ``"past_newest_first"``: Stage-2 newest-first causal parity (only pools strictly older ``j > i``).
      - ``"none"``: Stage-2 bidirectional history (pools all warm siblings ``j != i``).
    """

    def __init__(
        self,
        d: int,
        beh_dims: Sequence[int] = (64, 128),
        i14_mode: str = "miss_only",
        coord_manifolds: Sequence[int] = (),
    ) -> None:
        super().__init__()
        if i14_mode not in ("miss_only", "gated_all"):
            raise ValueError(f"Unsupported i14_mode={i14_mode!r}; expected 'miss_only' or 'gated_all'")
        self.d = int(d)
        self.beh_dims: Tuple[int, ...] = tuple(int(x) for x in beh_dims)
        self.n_manifolds: int = len(self.beh_dims)
        self.i14_mode: str = str(i14_mode)
        self.ind_dim: int = 1 + 2 * self.n_manifolds

        cm_tuple = tuple(int(m) for m in coord_manifolds)
        if len(set(cm_tuple)) != len(cm_tuple):
            raise ValueError(f"Duplicate indices in coord_manifolds={cm_tuple}")
        for m in cm_tuple:
            if m < 0 or m >= self.n_manifolds:
                raise ValueError(f"coord_manifolds index {m} out of range for n_manifolds={self.n_manifolds}")
        self.coord_manifolds: Tuple[int, ...] = cm_tuple

        if self.n_manifolds > 0:
            self.raw_tau: Optional[nn.Parameter] = nn.Parameter(
                torch.full((self.n_manifolds,), math.log(math.expm1(8.0)), dtype=torch.float32)
            )
        else:
            self.raw_tau = None
        self.val_proj = nn.ModuleList([nn.Linear(self.d, self.d, bias=False) for _ in range(self.n_manifolds)])
        self.beh_norm = RMSNorm(self.d)
        self.gate_proj = nn.Linear(self.d + self.ind_dim, self.d)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

        # Opt-in Procrustes-aligned coordinate projection branch.
        # Registered ONLY when coord_manifolds is non-empty so Wave-1 state_dict is 100% untouched.
        if self.coord_manifolds:
            self.coord_in: Optional[nn.ModuleList] = nn.ModuleList(
                [nn.Linear(self.beh_dims[m], self.d, bias=False) for m in self.coord_manifolds]
            )
            self.coord_norm: Optional[nn.ModuleList] = nn.ModuleList(
                [RMSNorm(self.d) for _ in self.coord_manifolds]
            )
            self.coord_out: Optional[nn.ModuleList] = nn.ModuleList(
                [nn.Linear(self.d, self.d, bias=False) for _ in self.coord_manifolds]
            )
            for lin_in, lin_out in zip(self.coord_in, self.coord_out):
                nn.init.normal_(lin_in.weight, mean=0.0, std=0.02)
                nn.init.zeros_(lin_out.weight)
        else:
            self.coord_in = None
            self.coord_norm = None
            self.coord_out = None

    def forward(
        self,
        xh: Tensor,
        hm: Tensor,
        h_ok: Tensor,
        hb_list: Optional[Sequence[Optional[Tuple[Tensor, Tensor]]]] = None,
        *,
        causal_dir: str = "none",
    ) -> Tensor:
        B, H, _ = xh.shape
        if H == 0 or self.n_manifolds == 0:
            return xh

        dev = xh.device
        hb_seq = hb_list if hb_list is not None else ()
        hm_b = hm.bool()
        h_ok_b = h_ok.bool() & hm_b
        miss_h = hm_b & (~h_ok_b)
        active_base = miss_h if self.i14_mode == "miss_only" else hm_b

        idx = torch.arange(H, device=dev)
        if causal_dir == "past_oldest_first":
            dir_mask = (idx[None, :] < idx[:, None])[None, :, :]
        elif causal_dir == "past_newest_first":
            dir_mask = (idx[None, :] > idx[:, None])[None, :, :]
        elif causal_dir == "none":
            dir_mask = (~torch.eye(H, dtype=torch.bool, device=dev))[None, :, :]
        else:
            raise ValueError(f"Unsupported causal_dir={causal_dir!r}")

        out_dtype = xh.dtype
        v_beh = torch.zeros_like(xh)
        delta_coord = torch.zeros_like(xh)
        a_any = torch.zeros((B, H), dtype=torch.bool, device=dev)
        ind_cols: List[Tensor] = [miss_h.to(out_dtype)]
        xh_f_det_mask = xh.float()
        coord_slot = {m: k for k, m in enumerate(self.coord_manifolds)}

        for m in range(self.n_manifolds):
            assert self.raw_tau is not None
            tau_m = F.softplus(self.raw_tau[m].float()).clamp(0.5, 24.0)
            entry = hb_seq[m] if m < len(hb_seq) else None
            c_idx = coord_slot.get(m)
            if entry is not None:
                hb_m, hb_ok_m = entry
                hb_fin = torch.isfinite(hb_m).all(dim=-1)
                hb_valid_m = hm_b & hb_ok_m.bool() & hb_fin
                q_active = active_base & hb_valid_m
                k_warm = h_ok_b & hb_valid_m

                with fp32_autocast_disabled(xh):
                    # Strict torch.where ensures NaN in ~hm/~valid slots never enters forward OR backward,
                    # and guarantees exact 0.0 grad to hb_m[~hm].
                    hb_q = torch.where(q_active[..., None], hb_m, torch.zeros_like(hb_m)).float()
                    hb_k = torch.where(k_warm[..., None], hb_m, torch.zeros_like(hb_m)).float()
                    hb_qu = hb_q * torch.rsqrt((hb_q * hb_q).sum(dim=-1, keepdim=True) + 1e-8) * q_active.float()[..., None]
                    hb_ku = hb_k * torch.rsqrt((hb_k * hb_k).sum(dim=-1, keepdim=True) + 1e-8) * k_warm.float()[..., None]
                    gram = torch.einsum("bid,bjd->bij", hb_qu, hb_ku)

                    pair_ok = q_active[:, :, None] & k_warm[:, None, :] & dir_mask
                    has_sib = pair_ok.any(dim=2)
                    sim_m = gram.masked_fill(~pair_ok, -2.0)
                    max_sim = torch.where(
                        has_sib,
                        sim_m.max(dim=2).values.clamp(-1.0, 1.0),
                        torch.zeros((B, H), dtype=torch.float32, device=dev),
                    )
                    logits = (gram * tau_m).masked_fill(~pair_ok, -1e4)
                    logits_safe = torch.where(has_sib[:, :, None], logits, torch.zeros_like(logits))
                    attn_w = torch.softmax(logits_safe, dim=2) * pair_ok.float()
                    xh_k = xh_f_det_mask * k_warm.float()[..., None]
                    pooled_f = torch.einsum("bij,bjd->bid", attn_w, xh_k)

                proj_m = self.val_proj[m](pooled_f.to(self.val_proj[m].weight.dtype)).to(out_dtype)
                # Keep raw_tau[m] attached with 0.0 anchor when pair_ok is empty (DDP safety).
                v_beh = v_beh + proj_m * has_sib[..., None].to(out_dtype) + (0.0 * tau_m).to(out_dtype)
                a_any = a_any | has_sib
                ind_cols.append(has_sib.to(out_dtype))
                ind_cols.append(max_sim.to(out_dtype))

                if c_idx is not None:
                    assert self.coord_in is not None and self.coord_norm is not None and self.coord_out is not None
                    cin = self.coord_in[c_idx]
                    cnorm = self.coord_norm[c_idx]
                    cout = self.coord_out[c_idx]
                    ch = F.silu(cnorm(cin(hb_qu.to(cin.weight.dtype))))
                    delta_coord = delta_coord + cout(ch.to(cout.weight.dtype)).to(out_dtype) * q_active[..., None].to(out_dtype)
            else:
                z_in = torch.zeros((B, H, self.d), dtype=self.val_proj[m].weight.dtype, device=dev)
                v_beh = v_beh + (self.val_proj[m](z_in) * 0.0).to(out_dtype) + (0.0 * tau_m).to(out_dtype)
                z_ind = torch.zeros((B, H), dtype=out_dtype, device=dev)
                ind_cols.append(z_ind)
                ind_cols.append(z_ind)
                if c_idx is not None:
                    assert self.coord_in is not None and self.coord_norm is not None and self.coord_out is not None
                    cin = self.coord_in[c_idx]
                    cnorm = self.coord_norm[c_idx]
                    cout = self.coord_out[c_idx]
                    zc = torch.zeros((B, H, self.beh_dims[m]), dtype=cin.weight.dtype, device=dev)
                    delta_coord = delta_coord + (cout(F.silu(cnorm(cin(zc)))) * 0.0).to(out_dtype)

        a_any_f = a_any[..., None].to(out_dtype)
        v_norm = self.beh_norm(v_beh) * a_any_f
        hm_f = hm_b[..., None].to(out_dtype)
        ind = torch.stack(ind_cols, dim=-1)
        gate_in = torch.cat([xh * hm_f, ind], dim=-1)
        gate = F.silu(self.gate_proj(gate_in.to(self.gate_proj.weight.dtype))).to(out_dtype)
        delta = gate * v_norm * a_any_f
        return (xh + delta + delta_coord) * hm_f


# ==============================================================================
# 3. SHARED STAGE-1 / STAGE-2 HSTU-JOINT BLOCK (BF16 SDPA + FP32 BIAS/QK-NORM/ROPE)
# ==============================================================================
class HSTUJointBlock(nn.Module):
    """Unified Transformer block shared verbatim between Stage-1 causal and Stage-2 joint.

    Stage-1 transferred weights:
      ``n1``, ``qkv``, ``log_scale``, ``q_gate``, ``o_proj``, ``n2``, ``ff``.
    Stage-2-only linear pairwise edge biases (present when ``include_stage2_biases=True``):
      ``type_bias``, ``xb_ch``, ``xb_hc``, ``xb_cc``, ``w_rep_ch``, ``w_rep_hh``,
      ``decay_hh``, and ``xb_beh_{ch,hc,cc}``.
    """

    def __init__(
        self,
        d: int = 512,
        heads: int = 16,
        ff_dim: int = 1024,
        drop: float = 0.10,
        n_layers: int = 8,
        max_scale: float = 24.0,
        query_gate: bool = True,
        n_beh: int = 0,
        use_bf16_sdpa: bool = True,
        include_stage2_biases: bool = True,
        split_qkv: bool = False,
    ) -> None:
        super().__init__()
        if int(d) % int(heads) != 0:
            raise ValueError(f"d ({d}) must be divisible by heads ({heads})")
        self.d = int(d)
        self.heads = int(heads)
        self.dh = self.d // self.heads
        self.ff_dim = int(ff_dim)
        self.drop_p = float(drop)
        self.n_layers = int(n_layers)
        self.max_log_scale = math.log(float(max_scale))
        self.n_beh = int(n_beh)
        self.use_bf16_sdpa = bool(use_bf16_sdpa)
        self.include_stage2_biases = bool(include_stage2_biases)
        self.split_qkv = bool(split_qkv)

        # ---- Pretrained Stage-1 -> Stage-2 1-to-1 weights ----
        self.n1 = RMSNorm(self.d)
        if self.split_qkv:
            # Separate [d, d] projections so Muon Newton-Schulz orthogonalizes Q, K, V independently.
            self.qkv: Optional[nn.Linear] = None
            self.q_proj: Optional[nn.Linear] = nn.Linear(self.d, self.d, bias=False)
            self.k_proj: Optional[nn.Linear] = nn.Linear(self.d, self.d, bias=False)
            self.v_proj: Optional[nn.Linear] = nn.Linear(self.d, self.d, bias=False)
        else:
            self.qkv = nn.Linear(self.d, 3 * self.d, bias=False)
            self.q_proj = None
            self.k_proj = None
            self.v_proj = None
        self.log_scale = nn.Parameter(
            torch.full((1, self.heads, 1, 1), math.log(math.sqrt(self.dh)), dtype=torch.float32)
        )
        self.q_gate: Optional[QueryGate] = QueryGate(self.d, init_bias=1.0) if query_gate else None
        self.o_proj = nn.Linear(self.d, self.d)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=0.02 / math.sqrt(max(2 * self.n_layers, 1)))
        nn.init.zeros_(self.o_proj.bias)
        self.drop = nn.Dropout(self.drop_p)

        self.n2 = RMSNorm(self.d)
        self.ff = SwiGLU(self.d, self.ff_dim, drop=self.drop_p, n_layers=self.n_layers)

        # ---- Stage-2-only clean linear pairwise edge biases (NO PairFormer-2D!) ----
        if self.include_stage2_biases:
            tb_init = torch.zeros(self.heads, 3, 3, dtype=torch.float32)
            # Shield pretrained HIST representations from random initial CAND/USER noise at step 0.
            tb_init[:, 1, 2] = -2.0  # HIST -> CAND
            tb_init[:, 1, 0] = -2.0  # HIST -> USER
            self.type_bias: Optional[nn.Parameter] = nn.Parameter(tb_init)
            self.xb_ch: Optional[nn.Parameter] = nn.Parameter(torch.zeros(3, self.heads))
            self.xb_hc: Optional[nn.Parameter] = nn.Parameter(torch.zeros(3, self.heads))
            self.xb_cc: Optional[nn.Parameter] = nn.Parameter(torch.zeros(4, self.heads))
            self.w_rep_ch: Optional[nn.Parameter] = nn.Parameter(torch.ones(self.heads))
            self.w_rep_hh: Optional[nn.Parameter] = nn.Parameter(torch.ones(self.heads))
            self.decay_hh: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.heads))
            if self.n_beh > 0:
                self.xb_beh_ch: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.n_beh, self.heads))
                self.xb_beh_hc: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.n_beh, self.heads))
                self.xb_beh_cc: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.n_beh, self.heads))
                self.xb_beh_hh: Optional[nn.Parameter] = nn.Parameter(torch.zeros(self.n_beh, self.heads))
            else:
                self.xb_beh_ch = None
                self.xb_beh_hc = None
                self.xb_beh_cc = None
                self.xb_beh_hh = None
        else:
            self.type_bias = None
            self.xb_ch = None
            self.xb_hc = None
            self.xb_cc = None
            self.w_rep_ch = None
            self.w_rep_hh = None
            self.decay_hh = None
            self.xb_beh_ch = None
            self.xb_beh_hc = None
            self.xb_beh_cc = None
            self.xb_beh_hh = None

    def _build_bias_fp32(
        self,
        B: int,
        H: int,
        M: int,
        sim2_ch_f: Tensor,
        sim_ch_f: Tensor,
        same_ch_ff: Tensor,
        sim2_hc_f: Tensor,
        sim_hc_f: Tensor,
        same_hc_ff: Tensor,
        sim2_cc_f: Tensor,
        sim_cc_f: Tensor,
        same_cc_ff: Tensor,
        neg_df1_f: Tensor,
        log_rep_f: Optional[Tensor],
        hh_dist_f: Optional[Tensor],
        valid: Tensor,
        beh_ch_f: Optional[Tensor],
        beh_cc_f: Optional[Tensor],
        beh_hh_f: Optional[Tensor] = None,
    ) -> Tensor:
        assert self.type_bias is not None
        assert self.xb_ch is not None and self.xb_hc is not None and self.xb_cc is not None
        assert self.w_rep_ch is not None and self.w_rep_hh is not None and self.decay_hh is not None

        tb = self.type_bias.float()
        b_uu = tb[:, 0:1, 0:1][None].expand(B, self.heads, 1, 1)
        b_uc = tb[:, 0:1, 2:3][None].expand(B, self.heads, 1, M)
        b_cu = tb[:, 2:3, 0:1][None].expand(B, self.heads, M, 1)

        wcc = self.xb_cc.float() * 10.0
        b_cc = (
            tb[:, 2:3, 2:3][None]
            + sim2_cc_f[:, None] * wcc[0][None, :, None, None]
            + sim_cc_f[:, None] * wcc[1][None, :, None, None]
            + same_cc_ff[:, None] * wcc[2][None, :, None, None]
            + neg_df1_f[:, None] * wcc[3][None, :, None, None]
        )
        if self.xb_beh_cc is not None and beh_cc_f is not None:
            k = min(beh_cc_f.shape[1], self.n_beh)
            b_cc = b_cc + torch.einsum("bkmj,kh->bhmj", beh_cc_f[:, :k], self.xb_beh_cc[:k].float() * 10.0)

        if H > 0:
            b_uh = tb[:, 0:1, 1:2][None].expand(B, self.heads, 1, H)
            b_hu = tb[:, 1:2, 0:1][None].expand(B, self.heads, H, 1)
            b_hh = tb[:, 1:2, 1:2][None].expand(B, self.heads, H, H)
            if hh_dist_f is not None:
                # softplus(decay_hh - 4.0) ~ 0.018 at init=0 -> preserves Stage-1 HIST<->HIST geometry!
                b_hh = b_hh - hh_dist_f[None, None, :, :] * F.softplus(self.decay_hh.float() - 4.0)[None, :, None, None]
            if log_rep_f is not None:
                b_hh = b_hh - log_rep_f[:, None, None, :] * self.w_rep_hh.float()[None, :, None, None]
            if self.xb_beh_hh is not None and beh_hh_f is not None:
                k_hh = min(beh_hh_f.shape[1], self.n_beh)
                b_hh = b_hh + torch.einsum("bkij,kh->bhij", beh_hh_f[:, :k_hh], self.xb_beh_hh[:k_hh].float() * 10.0)

            wch = self.xb_ch.float() * 10.0
            b_ch = (
                tb[:, 2:3, 1:2][None]
                + sim2_ch_f[:, None] * wch[0][None, :, None, None]
                + sim_ch_f[:, None] * wch[1][None, :, None, None]
                + same_ch_ff[:, None] * wch[2][None, :, None, None]
            )
            if log_rep_f is not None:
                b_ch = b_ch - log_rep_f[:, None, None, :] * self.w_rep_ch.float()[None, :, None, None]

            whc = self.xb_hc.float() * 10.0
            b_hc = (
                tb[:, 1:2, 2:3][None]
                + sim2_hc_f[:, None] * whc[0][None, :, None, None]
                + sim_hc_f[:, None] * whc[1][None, :, None, None]
                + same_hc_ff[:, None] * whc[2][None, :, None, None]
            )

            if self.xb_beh_ch is not None and self.xb_beh_hc is not None and beh_ch_f is not None:
                k = min(beh_ch_f.shape[1], self.n_beh)
                b_ch = b_ch + torch.einsum("bkmn,kh->bhmn", beh_ch_f[:, :k], self.xb_beh_ch[:k].float() * 10.0)
                b_hc = b_hc + torch.einsum("bkmn,kh->bhnm", beh_ch_f[:, :k], self.xb_beh_hc[:k].float() * 10.0)

            row_u = torch.cat([b_uu, b_uh, b_uc], dim=-1)
            row_h = torch.cat([b_hu, b_hh, b_hc], dim=-1)
            row_c = torch.cat([b_cu, b_ch, b_cc], dim=-1)
            bias = torch.cat([row_u, row_h, row_c], dim=-2)
        else:
            row_u = torch.cat([b_uu, b_uc], dim=-1)
            row_c = torch.cat([b_cu, b_cc], dim=-1)
            bias = torch.cat([row_u, row_c], dim=-2)

        return bias.clamp(-50.0, 50.0).masked_fill(~valid[:, None, None, :], -1e4)

    def _attn_and_ffn(
        self,
        z: Tensor,
        valid: Tensor,
        cos: Tensor,
        sin: Tensor,
        bias_fp32: Optional[Tensor],
        *,
        is_causal: bool,
    ) -> Tensor:
        B, S, D = z.shape
        vf = valid[..., None].to(z.dtype)
        x = self.n1(z) * vf
        dp = self.drop_p if self.training else 0.0

        if self.split_qkv:
            assert self.q_proj is not None and self.k_proj is not None and self.v_proj is not None
            q = self.q_proj(x).view(B, S, self.heads, self.dh).transpose(1, 2)
            k = self.k_proj(x).view(B, S, self.heads, self.dh).transpose(1, 2)
            v = self.v_proj(x).view(B, S, self.heads, self.dh).transpose(1, 2)
        else:
            assert self.qkv is not None
            qkv = self.qkv(x).view(B, S, 3, self.heads, self.dh)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)

        # Bounded Cosine QK-Norm + RoPE strictly in FP32
        with fp32_autocast_disabled(z):
            qf = q.float()
            kf = k.float()
            qn = qf * torch.rsqrt((qf * qf).sum(dim=-1, keepdim=True) + 1e-6)
            kn = kf * torch.rsqrt((kf * kf).sum(dim=-1, keepdim=True) + 1e-6)
            sc = self.log_scale.float().clamp(-2.0, self.max_log_scale).exp()
            q_r = apply_rope(qn * sc, cos, sin)
            k_r = apply_rope(kn, cos, sin)

        # Fast BF16 SDPA under CUDA autocast; exact FP32 SDPA outside autocast (passes G4.1/G4.2!)
        use_bf16 = self.use_bf16_sdpa and z.is_cuda and torch.is_autocast_enabled()
        attn_dt = torch.bfloat16 if use_bf16 else torch.float32
        attn_mask = None if bias_fp32 is None else bias_fp32.to(attn_dt)
        out = F.scaled_dot_product_attention(
            q_r.to(attn_dt),
            k_r.to(attn_dt),
            v.to(attn_dt),
            attn_mask=attn_mask,
            dropout_p=dp,
            is_causal=(attn_mask is None and is_causal),
            scale=1.0,
        )
        out_flat = out.transpose(1, 2).contiguous().view(B, S, D).to(x.dtype)

        if self.q_gate is not None:
            out_flat = self.q_gate(out_flat, x)
        z = (z + self.drop(self.o_proj(out_flat))) * vf
        z = (z + self.drop(self.ff(self.n2(z)))) * vf
        return z

    def forward_causal(
        self,
        z: Tensor,
        valid: Tensor,
        cos: Tensor,
        sin: Tensor,
        attn_mask_fp32: Optional[Tensor] = None,
    ) -> Tensor:
        """Pure causal Stage-1 forward (FlashAttention-2 ``is_causal=True`` when ``attn_mask_fp32=None``)."""
        return self._attn_and_ffn(
            z,
            valid,
            cos,
            sin,
            bias_fp32=attn_mask_fp32,
            is_causal=(attn_mask_fp32 is None),
        )

    def forward(
        self,
        z: Tensor,
        H: int,
        M: int,
        cos: Tensor,
        sin: Tensor,
        sim2_ch_f: Tensor,
        sim_ch_f: Tensor,
        same_ch_ff: Tensor,
        sim2_hc_f: Tensor,
        sim_hc_f: Tensor,
        same_hc_ff: Tensor,
        sim2_cc_f: Tensor,
        sim_cc_f: Tensor,
        same_cc_ff: Tensor,
        neg_df1_f: Tensor,
        log_rep_f: Optional[Tensor],
        hh_dist_f: Optional[Tensor],
        valid: Tensor,
        beh_ch_f: Optional[Tensor] = None,
        beh_cc_f: Optional[Tensor] = None,
        beh_hh_f: Optional[Tensor] = None,
    ) -> Tensor:
        B = z.shape[0]
        with fp32_autocast_disabled(z):
            bias_fp32 = self._build_bias_fp32(
                B=B,
                H=H,
                M=M,
                sim2_ch_f=sim2_ch_f,
                sim_ch_f=sim_ch_f,
                same_ch_ff=same_ch_ff,
                sim2_hc_f=sim2_hc_f,
                sim_hc_f=sim_hc_f,
                same_hc_ff=same_hc_ff,
                sim2_cc_f=sim2_cc_f,
                sim_cc_f=sim_cc_f,
                same_cc_ff=same_cc_ff,
                neg_df1_f=neg_df1_f,
                log_rep_f=log_rep_f,
                hh_dist_f=hh_dist_f,
                valid=valid,
                beh_ch_f=beh_ch_f,
                beh_cc_f=beh_cc_f,
                beh_hh_f=beh_hh_f,
            )
        return self._attn_and_ffn(z, valid, cos, sin, bias_fp32=bias_fp32, is_causal=False)


# ==============================================================================
# 4. STAGE-2 UNIFIED HSTU-JOINT BACKBONE (REGISTERED DYNAMICALLY AS "hstu_joint")
# ==============================================================================
def _extract_hb_list(
    enc: EncodedFeed,
    batch: Mapping[str, Any],
    beh_configs: Sequence[BehManifoldConfig],
    hm: Tensor,
) -> List[Optional[Tuple[Tensor, Tensor]]]:
    """Extract ``(hb_m, post_dropout_hb_ok_m)`` synchronized with ``BehavioralEncoder``."""
    n_m = len(beh_configs)
    if n_m == 0 or hm.shape[1] == 0:
        return []

    per_m = enc.ctx.get("beh_per_manifold") or []
    beh_field = batch.get("beh")
    raw_entries: List[Optional[Mapping[str, Any]]] = []

    if isinstance(beh_field, Mapping):
        for bm in beh_configs:
            e = beh_field.get(bm.name)
            raw_entries.append(e if isinstance(e, Mapping) else None)
    elif isinstance(beh_field, (list, tuple)):
        for i in range(n_m):
            e = beh_field[i] if i < len(beh_field) else None
            raw_entries.append(e if isinstance(e, Mapping) else None)
    else:
        suffixes = ("", "2", "3")
        for i in range(n_m):
            sfx = suffixes[i] if i < len(suffixes) else str(i + 1)
            hk = f"H_beh{sfx}"
            if hk in batch:
                raw_entries.append(
                    {
                        "hb": batch[hk],
                        "hb_ok": batch.get(f"h_beh{sfx}_ok", hm),
                    }
                )
            else:
                raw_entries.append(None)

    if all(e is None for e in raw_entries):
        return []

    out: List[Optional[Tuple[Tensor, Tensor]]] = []
    for i, entry in enumerate(raw_entries):
        if entry is None or "hb" not in entry:
            out.append(None)
            continue
        hb_t = entry["hb"]
        # Strictly prefer post-dropout hb_ok from BehavioralEncoder (0% dropout at eval()).
        if i < len(per_m) and isinstance(per_m[i], Mapping) and "hb_ok" in per_m[i]:
            hb_ok_t = per_m[i]["hb_ok"].bool() & hm
        else:
            hb_ok_t = entry.get("hb_ok", hm).bool() & hm
        out.append((hb_t, hb_ok_t))
    return out


def _extract_cb_list(
    enc: EncodedFeed,
    batch: Mapping[str, Any],
    beh_configs: Sequence[BehManifoldConfig],
    cm: Tensor,
) -> List[Optional[Tuple[Tensor, Tensor]]]:
    """Extract ``(cb_m, post_dropout_cb_ok_m)`` synchronized with ``BehavioralEncoder``."""
    n_m = len(beh_configs)
    if n_m == 0 or cm.shape[1] == 0:
        return []

    per_m = enc.ctx.get("beh_per_manifold") or []
    beh_field = batch.get("beh")
    raw_entries: List[Optional[Mapping[str, Any]]] = []

    if isinstance(beh_field, Mapping):
        for bm in beh_configs:
            e = beh_field.get(bm.name)
            raw_entries.append(e if isinstance(e, Mapping) else None)
    elif isinstance(beh_field, (list, tuple)):
        for i in range(n_m):
            e = beh_field[i] if i < len(beh_field) else None
            raw_entries.append(e if isinstance(e, Mapping) else None)
    else:
        suffixes = ("", "2", "3")
        for i in range(n_m):
            sfx = suffixes[i] if i < len(suffixes) else str(i + 1)
            ck = f"C_beh{sfx}"
            if ck in batch:
                raw_entries.append(
                    {
                        "cb": batch[ck],
                        "cb_ok": batch.get(f"c_beh{sfx}_ok", cm),
                    }
                )
            else:
                raw_entries.append(None)

    if all(e is None for e in raw_entries):
        return []

    out: List[Optional[Tuple[Tensor, Tensor]]] = []
    for i, entry in enumerate(raw_entries):
        if entry is None or "cb" not in entry:
            out.append(None)
            continue
        cb_t = entry["cb"]
        if i < len(per_m) and isinstance(per_m[i], Mapping) and "cb_ok" in per_m[i]:
            cb_ok_t = per_m[i]["cb_ok"].bool() & cm
        else:
            cb_ok_t = entry.get("cb_ok", cm).bool() & cm
        out.append((cb_t, cb_ok_t))
    return out


class ProcrustesCandBehBridge(nn.Module):
    """Zero-init Procrustes-aligned candidate behavioral coordinate bridge.

    Projects Procrustes-aligned candidate coordinates strictly for verified-aligned
    manifolds (e.g. ``beh1`` 64d, ``med cos 0.884-0.928``), leaving drifted manifolds
    (``beh2`` 128d) strictly O(d)-invariant. Gated strictly by ``cb_ok & cm`` so
    ``d <= 4`` OOV, cold candidates, and ``~cm`` padding stay exact ``0.0`` (NaN-safe).
    """

    def __init__(
        self,
        d: int,
        beh_dims: Sequence[int],
        coord_manifolds: Sequence[int],
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.beh_dims: Tuple[int, ...] = tuple(int(x) for x in beh_dims)
        self.coord_manifolds: Tuple[int, ...] = tuple(int(m) for m in coord_manifolds)
        self.in_proj = nn.ModuleList(
            [nn.Linear(self.beh_dims[m], self.d, bias=False) for m in self.coord_manifolds]
        )
        self.norms = nn.ModuleList([RMSNorm(self.d) for _ in self.coord_manifolds])
        self.out_proj = nn.ModuleList([nn.Linear(self.d, self.d, bias=False) for _ in self.coord_manifolds])
        for lin_in, lin_out in zip(self.in_proj, self.out_proj):
            nn.init.normal_(lin_in.weight, mean=0.0, std=0.02)
            nn.init.zeros_(lin_out.weight)

    def forward(
        self,
        cb_list: Sequence[Optional[Tuple[Tensor, Tensor]]],
        cm: Tensor,
        out_dtype: torch.dtype,
    ) -> Tensor:
        B, M = cm.shape
        dev = cm.device
        cm_b = cm.bool()
        delta = torch.zeros((B, M, self.d), dtype=out_dtype, device=dev)
        for k_idx, m in enumerate(self.coord_manifolds):
            lin_in = self.in_proj[k_idx]
            norm = self.norms[k_idx]
            lin_out = self.out_proj[k_idx]
            entry = cb_list[m] if m < len(cb_list) else None
            if entry is not None:
                cb_m, cb_ok_m = entry
                cb_fin = torch.isfinite(cb_m).all(dim=-1)
                ok_m = cm_b & cb_ok_m.bool() & cb_fin
                with fp32_autocast_disabled(cb_m):
                    cb_clean = torch.where(ok_m[..., None], cb_m, torch.zeros_like(cb_m)).float()
                    ok_f = ok_m.float()[..., None]
                    cb_u = cb_clean * torch.rsqrt((cb_clean * cb_clean).sum(dim=-1, keepdim=True) + 1e-8) * ok_f
                    # Pure feed-centered warm coordinates (NO constant ok_f concat,  PSI guard):
                    # eliminates warm-vs-cold constant offset under 71% -> 61% val->test coverage decay;
                    # 1-warm-candidate feeds and d<=4 OOV / cold slots produce exact 0.0 delta!
                    n_ok = ok_f.sum(dim=1, keepdim=True).clamp(min=1.0)
                    cb_mean = (cb_u * ok_f).sum(dim=1, keepdim=True) / n_ok
                    cb_ctr = (cb_u - cb_mean) * ok_f
                h = F.silu(norm(lin_in(cb_ctr.to(lin_in.weight.dtype))))
                delta = delta + lin_out(h.to(lin_out.weight.dtype)).to(out_dtype) * ok_m[..., None].to(out_dtype)
            else:
                z_in = torch.zeros((B, M, self.beh_dims[m]), dtype=lin_in.weight.dtype, device=dev)
                delta = delta + (lin_out(F.silu(norm(lin_in(z_in)))) * 0.0).to(out_dtype)
        return delta * cm_b[..., None].to(out_dtype)


@ARCHITECTURES.register("hstu_joint", overwrite=True)
class HSTUJointBackbone(BaseBackbone):
    """Stage-2 Unified ``[USER, HIST, CAND]`` BF16-SDPA HSTU-Joint Backbone.

    Class attributes read by ``ranker_core.models.inputs.InputEncoder``:
      - ``use_xray = False`` (D-28 hard lock: prevents -1,591u H==0 crash)
      - ``use_f_sent = False`` (D-32 hard lock)
      - ``use_rms = True`` (exact Stage-1 ``RMSNorm`` parity for ``encoder.norm_h``)
    """

    use_xray: bool = False
    use_f_sent: bool = False
    use_rms: bool = True

    def __init__(self, config: ExperimentConfig, **kwargs: Any) -> None:
        super().__init__(config)
        mcfg = config.model
        cbk = dict(mcfg.custom_backbone_kwargs)
        cbk.update(kwargs)

        # ---- Hard-coded postmortem guards (SPEC §4.4 + ) ----
        if bool(cbk.get("use_xray", False)):
            raise ContractViolationError(
                "[HSTU-JOINT GUARD D-28] use_xray=True is strictly forbidden on 'hstu_joint' "
                "(-1,591u H==0 LayerNorm(5) distribution jump on Joint architectures)."
            )
        if bool(cbk.get("use_f_sent", False)):
            raise ContractViolationError(
                "[HSTU-JOINT GUARD D-32] use_f_sent=True is strictly forbidden on 'hstu_joint'."
            )
        if "horizon_censor_v3" in mcfg.extra_input_modules:
            raise ContractViolationError(
                "[HSTU-JOINT GUARD D-32] 'horizon_censor_v3' (I-02v3) is strictly forbidden on "
                "'hstu_joint' (-538u clk_ALL_COLD crash). Use promoted 'horizon_censor_v2' instead."
            )
        if bool(mcfg.pairformer_2d) or bool(mcfg.pairformer_v2):
            raise ContractViolationError(
                "[HSTU-JOINT GUARD D-31] pairformer_2d/pairformer_v2 is strictly forbidden on "
                "'hstu_joint' (-339u cold warm-over-cold edge MLP shortcut)."
            )
        if bool(mcfg.norm):
            raise ContractViolationError(
                "[HSTU-JOINT GUARD ] model.norm=True is forbidden on 'hstu_joint' "
                "(creates unpretrained encoder.h_norm_proj breaking Stage-1 step-0 parity)."
            )
        if "use_rms" in cbk and not bool(cbk["use_rms"]):
            raise ContractViolationError(
                "[HSTU-JOINT GUARD] use_rms=False is forbidden on 'hstu_joint' "
                "(Stage-1 norm_h requires RMSNorm parity)."
            )

        self.use_bf16_sdpa = bool(cbk.get("use_bf16_sdpa", True))
        self.split_qkv = bool(cbk.get("split_qkv", False))
        self.i14_mode = str(cbk.get("i14_mode", "miss_only"))
        self.ff_dim = int(cbk.get("ff_dim", 2 * self.d))
        self.procrustes_q_path: str = str(cbk.get("procrustes_q_path", "")).strip()
        raw_cm = cbk.get("procrustes_coord_manifolds", ())
        self.procrustes_coord_manifolds: Tuple[int, ...] = tuple(int(m) for m in (raw_cm or ()))

        # Fail-closed Procrustes guard:
        # 1. Never allow raw-coordinate projection without an explicit Procrustes alignment file.
        # 2. Never allow a vacuous procrustes_q_path with zero coordinate-consuming manifolds.
        if self.procrustes_coord_manifolds and not self.procrustes_q_path:
            raise ContractViolationError(
                "[HSTU-JOINT GUARD ] procrustes_coord_manifolds requires non-empty procrustes_q_path!"
            )
        if self.procrustes_q_path and not self.procrustes_coord_manifolds:
            raise ContractViolationError(
                "[HSTU-JOINT GUARD ] procrustes_q_path set with empty procrustes_coord_manifolds "
                "(Procrustes would be a mathematical no-op on purely O(d)-invariant terms; set e.g. [0] for beh1)."
            )

        self.beh_configs: Tuple[BehManifoldConfig, ...] = tuple(config.beh_manifolds)
        beh_dims = tuple(int(bm.dim) for bm in self.beh_configs)
        if "beh_dims" in cbk and cbk["beh_dims"] is not None:
            req_dims = tuple(int(x) for x in cbk["beh_dims"])
            if beh_dims and req_dims != beh_dims:
                raise ContractViolationError(
                    f"[HSTU-JOINT] custom_backbone_kwargs.beh_dims={req_dims} != config.beh_manifolds dims={beh_dims}"
                )
            beh_dims = req_dims

        # Zero-init tok_type so Stage-2 step-0 preserves Stage-1 xh geometry exactly!
        self.tok_type = nn.Embedding(3, self.d)
        nn.init.zeros_(self.tok_type.weight)

        self.hist_beh_bridge = HistBehRescueBridge(
            d=self.d,
            beh_dims=beh_dims,
            i14_mode=self.i14_mode,
            coord_manifolds=self.procrustes_coord_manifolds,
        )
        self.cand_beh_coord: Optional[ProcrustesCandBehBridge] = (
            ProcrustesCandBehBridge(
                d=self.d,
                beh_dims=beh_dims,
                coord_manifolds=self.procrustes_coord_manifolds,
            )
            if self.procrustes_coord_manifolds
            else None
        )
        self.rope = RotaryEmbedding1D(self.d // self.heads)
        self.blocks = nn.ModuleList(
            [
                HSTUJointBlock(
                    d=self.d,
                    heads=self.heads,
                    ff_dim=self.ff_dim,
                    drop=self.drop_p,
                    n_layers=self.cand_layers,
                    query_gate=self.query_gate,
                    n_beh=self.n_beh,
                    use_bf16_sdpa=self.use_bf16_sdpa,
                    include_stage2_biases=True,
                    split_qkv=self.split_qkv,
                )
                for _ in range(self.cand_layers)
            ]
        )
        self.norm_a: Optional[RMSNorm] = RMSNorm(self.d) if self.aux_layer > 0 else None

    def forward_causal_hist_only(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> Tensor:
        """Run newest-first history through the exact Stage-1 causal mask (step-0 parity verification).

        In newest-first order (``p = 0`` newest, ``p = H-1`` oldest), causal attention
        allows token ``p_q`` to attend ONLY to ``p_k >= p_q`` (same or older events)
        that are valid (``hm[:, p_k]``). Returns ``[B, H, d]`` masked by ``hm``.
        """
        ctx = enc.ctx
        hm = ctx["hm"].bool()
        h_ok = ctx["h_ok"].bool() & hm
        xh = ctx["xh"]
        B, H, _ = xh.shape
        dev = xh.device
        if H == 0:
            return xh

        hb_list = _extract_hb_list(enc, batch, self.beh_configs, hm)
        xh = self.hist_beh_bridge(xh, hm, h_ok, hb_list, causal_dir="past_newest_first")

        pos_h = -torch.arange(H, dtype=torch.float32, device=dev)
        cos, sin = self.rope.cos_sin(pos_h)

        idx = torch.arange(H, device=dev)
        # Newest-first causal: query p_q attends to key p_k iff p_k >= p_q and hm[b, p_k].
        # On padded query rows (~hm[b, p_q]), unmask diagonal to prevent all-(-1e4) NaN softmax;
        # output is strictly multiplied by hm[..., None].
        allowed = (idx[None, :] >= idx[:, None])[None, :, :] & hm[:, None, :]
        diag = torch.eye(H, dtype=torch.bool, device=dev)[None, :, :]
        allowed = torch.where(hm[:, :, None], allowed, diag)
        attn_mask = torch.zeros((B, 1, H, H), dtype=torch.float32, device=dev).masked_fill(
            ~allowed[:, None, :, :], -1e4
        )

        z = xh * hm[..., None].to(xh.dtype)
        for blk in self.blocks:
            z = blk.forward_causal(z, hm, cos, sin, attn_mask_fp32=attn_mask)
        return z * hm[..., None].to(z.dtype)

    def forward(self, enc: EncodedFeed, batch: Mapping[str, Any]) -> BackboneOutput:
        ctx = enc.ctx
        cm = ctx["cm"].bool()
        hm = ctx["hm"].bool()
        h_ok = ctx["h_ok"].bool() & hm
        B, M = cm.shape
        H = hm.shape[1]
        dev = cm.device
        dt = enc.x.dtype

        # I-14: O(d)-invariant surgical h_emb == -1 history behavioral rescue (synchronized dropout via enc.ctx)
        hb_list = _extract_hb_list(enc, batch, self.beh_configs, hm)
        xh = self.hist_beh_bridge(ctx["xh"], hm, h_ok, hb_list, causal_dir="none")

        xu = ctx["xu"] + self.tok_type.weight[0].to(dt)
        xh = (xh + self.tok_type.weight[1].to(dt)) * hm[..., None].to(dt)
        xc_in = enc.x
        if self.cand_beh_coord is not None:
            cb_list = _extract_cb_list(enc, batch, self.beh_configs, cm)
            xc_in = xc_in + self.cand_beh_coord(cb_list, cm, dt)
        xc = (xc_in + self.tok_type.weight[2].to(dt)) * cm[..., None].to(dt)

        valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), hm, cm], dim=1)
        z = torch.cat([xu[:, None, :], xh, xc], dim=1) * valid[..., None].to(dt)

        # Precompute FP32 RoPE + static pairwise bias inputs (including O(d)-inv beh_hh_f) ONCE outside loop.
        with fp32_autocast_disabled(z):
            pos = stage2_positions(H, M, dev)
            cos, sin = self.rope.cos_sin(pos)
            sim2_ch_f = ctx["sim2_ch"].float()
            sim_ch_f = enc.sim_ch.float()
            # Bug #3 fix: h_cat is valid on 99.997% of history even when h_emb == -1 (~h_ok).
            # Gate same_ch on (cm & hm), NOT h_ok (keep h_ok strictly on cosine sim_ch / sim2_ch).
            if "cc" in batch and "hc" in batch:
                cc_b = (batch["cc"].long() * cm.long()).clamp(0, 63)
                hc_b = (batch["hc"].long() * hm.long()).clamp(0, 63)
                same_ch_ff = ((cc_b[:, :, None] == hc_b[:, None, :]) & cm[:, :, None] & hm[:, None, :]).float()
            else:
                same_ch_ff = ctx["same_ch_f"].float()
            sim2_hc_f = sim2_ch_f.transpose(1, 2)
            sim_hc_f = sim_ch_f.transpose(1, 2)
            same_hc_ff = same_ch_ff.transpose(1, 2)
            sim2_cc_f = ctx["sim2_cc"].float()
            sim_cc_f = ctx["sim_cc"].float()
            same_cc_ff = ctx["same_cc_f"].float()
            neg_df1_f = ctx["neg_df1"].float()
            log_rep_f = ctx["log_rep"].float() if ctx["log_rep"] is not None else None
            hh_dist_f = ctx["hh_dist"].float() if ctx["hh_dist"] is not None else None
            beh_ch_f = enc.beh_ch_bias.float() if enc.beh_ch_bias is not None else None
            beh_cc_f = enc.beh_cc_bias.float() if enc.beh_cc_bias is not None else None

            beh_hh_f: Optional[Tensor] = None
            if H > 0 and hb_list:
                hh_sims: List[Tensor] = []
                for entry in hb_list:
                    if entry is None:
                        hh_sims.append(torch.zeros((B, H, H), dtype=torch.float32, device=dev))
                        continue
                    hb_m, hb_ok_m = entry
                    hb_fin = torch.isfinite(hb_m).all(dim=-1)
                    ok_m = hm & hb_ok_m.bool() & hb_fin
                    hb_clean = torch.where(ok_m[..., None], hb_m, torch.zeros_like(hb_m)).float()
                    hb_u = hb_clean * torch.rsqrt((hb_clean * hb_clean).sum(dim=-1, keepdim=True) + 1e-8) * ok_m.float()[..., None]
                    sim_hh = torch.einsum("bid,bjd->bij", hb_u, hb_u) * (ok_m[:, :, None] & ok_m[:, None, :]).float()
                    hh_sims.append(sim_hh)
                if hh_sims:
                    beh_hh_f = torch.stack(hh_sims, dim=1)

        xa: Optional[Tensor] = None
        for li, blk in enumerate(self.blocks):
            if self._use_ckpt():
                z = _grad_ckpt(
                    blk,
                    z,
                    H,
                    M,
                    cos,
                    sin,
                    sim2_ch_f,
                    sim_ch_f,
                    same_ch_ff,
                    sim2_hc_f,
                    sim_hc_f,
                    same_hc_ff,
                    sim2_cc_f,
                    sim_cc_f,
                    same_cc_ff,
                    neg_df1_f,
                    log_rep_f,
                    hh_dist_f,
                    valid,
                    beh_ch_f,
                    beh_cc_f,
                    beh_hh_f,
                    use_reentrant=False,
                )
            else:
                z = blk(
                    z,
                    H,
                    M,
                    cos,
                    sin,
                    sim2_ch_f,
                    sim_ch_f,
                    same_ch_ff,
                    sim2_hc_f,
                    sim_hc_f,
                    same_hc_ff,
                    sim2_cc_f,
                    sim_cc_f,
                    same_cc_ff,
                    neg_df1_f,
                    log_rep_f,
                    hh_dist_f,
                    valid,
                    beh_ch_f=beh_ch_f,
                    beh_cc_f=beh_cc_f,
                    beh_hh_f=beh_hh_f,
                )
            if self.aux_layer == li + 1 and self.norm_a is not None:
                xa = self.norm_a(z[:, 1 + H :]) * cm[..., None].to(z.dtype)

        cand_out = z[:, 1 + H :] * cm[..., None].to(z.dtype)
        return BackboneOutput(xo=cand_out, xa=xa)


def register_hstu_joint() -> None:
    """Idempotently register ``HSTUJointBackbone`` in ``ranker_core.core.registry.ARCHITECTURES``."""
    ARCHITECTURES.register("hstu_joint", HSTUJointBackbone, overwrite=True)


# ==============================================================================
# 5. EXACT 1-TO-1 STAGE-1 -> STAGE-2 CHECKPOINT LOADER
# ==============================================================================
def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        while True:
            chunk = fp.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
            json.dump(data, fp, indent=2, sort_keys=True)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def build_stage1_to_stage2_key_map(model: nn.Module) -> Dict[str, str]:
    """Return the exact mandatory ``stage1_key -> stage2_key`` bijection (§1.1)."""
    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, HSTUJointBackbone):
        raise ContractViolationError(
            f"Expected RankerModel with HSTUJointBackbone, got {type(backbone).__name__}"
        )
    key_map: Dict[str, str] = {
        "item_proj.weight": "encoder.item_proj.weight",
        "item_proj.bias": "encoder.item_proj.bias",
        "item_proj.miss": "encoder.item_proj.miss",
        "cat_emb.weight": "encoder.cat_emb.weight",
        "et_emb.weight": "encoder.et_emb.weight",
        "es_emb.weight": "encoder.es_emb.weight",
        "norm_h.weight": "encoder.norm_h.weight",
    }
    for sub_k in backbone.hist_beh_bridge.state_dict().keys():
        if sub_k.split(".")[0] in ("coord_in", "coord_norm", "coord_out"):
            continue
        key_map[f"hist_beh_bridge.{sub_k}"] = f"backbone.hist_beh_bridge.{sub_k}"

    for li, blk in enumerate(backbone.blocks):
        key_map[f"blocks.{li}.n1.weight"] = f"backbone.blocks.{li}.n1.weight"
        if getattr(blk, "split_qkv", False):
            key_map[f"blocks.{li}.q_proj.weight"] = f"backbone.blocks.{li}.q_proj.weight"
            key_map[f"blocks.{li}.k_proj.weight"] = f"backbone.blocks.{li}.k_proj.weight"
            key_map[f"blocks.{li}.v_proj.weight"] = f"backbone.blocks.{li}.v_proj.weight"
        else:
            key_map[f"blocks.{li}.qkv.weight"] = f"backbone.blocks.{li}.qkv.weight"
        key_map[f"blocks.{li}.log_scale"] = f"backbone.blocks.{li}.log_scale"
        if blk.q_gate is not None:
            key_map[f"blocks.{li}.q_gate.gate.weight"] = f"backbone.blocks.{li}.q_gate.gate.weight"
            key_map[f"blocks.{li}.q_gate.gate.bias"] = f"backbone.blocks.{li}.q_gate.gate.bias"
        key_map[f"blocks.{li}.o_proj.weight"] = f"backbone.blocks.{li}.o_proj.weight"
        key_map[f"blocks.{li}.o_proj.bias"] = f"backbone.blocks.{li}.o_proj.bias"
        key_map[f"blocks.{li}.n2.weight"] = f"backbone.blocks.{li}.n2.weight"
        key_map[f"blocks.{li}.ff.w12.weight"] = f"backbone.blocks.{li}.ff.w12.weight"
        key_map[f"blocks.{li}.ff.w3.weight"] = f"backbone.blocks.{li}.ff.w3.weight"
    return key_map


def load_stage1_into_ranker(
    model: nn.Module,
    stage1_ckpt_path: Union[str, Path],
    *,
    map_location: Union[str, torch.device] = "cpu",
    out_receipt_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Strictly load Stage-1 ``HSTUStage1Pretrain`` weights 1-to-1 into Stage-2 ``RankerModel``.

    Enforces:
      - ``model.encoder.h_norm_proj is None`` (guardrail ````).
      - ``isinstance(model.encoder.norm_h, RMSNorm)`` (exact norm parity).
      - 100% presence, exact shape match, and finiteness of every key in §1.1.
      - Explicit zero-initialization of ``model.encoder.hpos_emb.weight``
        (preventing default ``N(0, 1)`` norm ~22.6 from destroying step-0 geometry).
    """
    encoder = getattr(model, "encoder", None)
    if encoder is None:
        raise ContractViolationError("Target model has no 'encoder' attribute")
    if getattr(encoder, "h_norm_proj", None) is not None:
        raise ContractViolationError(
            "[HSTU-JOINT GUARD ] encoder.h_norm_proj must be None (model.norm=False, use_xray=False) "
            "before loading Stage-1 checkpoint."
        )
    if not isinstance(getattr(encoder, "norm_h", None), RMSNorm):
        raise ContractViolationError(
            f"[HSTU-JOINT GUARD] encoder.norm_h must be RMSNorm for Stage-1 parity, got "
            f"{type(getattr(encoder, 'norm_h', None)).__name__}"
        )

    path = Path(stage1_ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Stage-1 checkpoint not found: {path}")

    payload = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(payload, Mapping) and isinstance(payload.get("model"), Mapping):
        src_sd = payload["model"]
    elif isinstance(payload, Mapping) and isinstance(payload.get("state_dict"), Mapping):
        src_sd = payload["state_dict"]
    elif isinstance(payload, Mapping):
        src_sd = payload
    else:
        raise ContractViolationError(f"Unrecognized Stage-1 checkpoint payload type: {type(payload).__name__}")

    key_map = build_stage1_to_stage2_key_map(model)
    own_sd = model.state_dict()

    # Build a shallow resolved source view that supports exact 1-to-1 fused <-> split QKV conversion
    # without mutating the checkpoint dict: fused [3*d, d] chunks cleanly into (q_proj, k_proj, v_proj)
    # and split (q_proj, k_proj, v_proj) concatenates cleanly into fused qkv [3*d, d].
    resolved_src: Dict[str, Any] = dict(src_sd)
    qkv_converted = False
    backbone = getattr(model, "backbone", None)
    if isinstance(backbone, HSTUJointBackbone):
        for li, blk in enumerate(backbone.blocks):
            fused_k = f"blocks.{li}.qkv.weight"
            q_k = f"blocks.{li}.q_proj.weight"
            k_k = f"blocks.{li}.k_proj.weight"
            v_k = f"blocks.{li}.v_proj.weight"
            if getattr(blk, "split_qkv", False):
                if (q_k not in resolved_src or k_k not in resolved_src or v_k not in resolved_src) and fused_k in resolved_src:
                    w_qkv = resolved_src[fused_k]
                    if torch.is_tensor(w_qkv) and tuple(w_qkv.shape) == (3 * blk.d, blk.d):
                        wq, wk, wv = w_qkv.chunk(3, dim=0)
                        resolved_src[q_k] = wq.contiguous()
                        resolved_src[k_k] = wk.contiguous()
                        resolved_src[v_k] = wv.contiguous()
                        qkv_converted = True
            else:
                if fused_k not in resolved_src and all(kk in resolved_src for kk in (q_k, k_k, v_k)):
                    wq, wk, wv = resolved_src[q_k], resolved_src[k_k], resolved_src[v_k]
                    if (
                        torch.is_tensor(wq)
                        and torch.is_tensor(wk)
                        and torch.is_tensor(wv)
                        and tuple(wq.shape) == (blk.d, blk.d)
                        and tuple(wk.shape) == (blk.d, blk.d)
                        and tuple(wv.shape) == (blk.d, blk.d)
                    ):
                        resolved_src[fused_k] = torch.cat([wq, wk, wv], dim=0).contiguous()
                        qkv_converted = True

    missing: List[str] = []
    shape_mismatches: List[str] = []
    non_finite: List[str] = []
    to_load: Dict[str, Tensor] = {}
    n_loaded_params = 0

    for s1_k, s2_k in key_map.items():
        if s2_k not in own_sd:
            missing.append(f"target_missing:{s2_k}")
            continue
        if s1_k not in resolved_src:
            missing.append(f"ckpt_missing:{s1_k}")
            continue
        src_t = resolved_src[s1_k]
        dst_t = own_sd[s2_k]
        if (not torch.is_tensor(src_t)) or tuple(src_t.shape) != tuple(dst_t.shape):
            shape_mismatches.append(
                f"{s1_k}->{s2_k}: ckpt={tuple(src_t.shape) if torch.is_tensor(src_t) else type(src_t)} "
                f"vs model={tuple(dst_t.shape)}"
            )
            continue
        if not bool(torch.isfinite(src_t).all().item()):
            non_finite.append(s1_k)
            continue
        to_load[s2_k] = src_t.to(dtype=dst_t.dtype)
        n_loaded_params += int(dst_t.numel())

    if missing or shape_mismatches or non_finite:
        raise ContractViolationError(
            f"Stage-1 -> Stage-2 weight transfer blocked for {path}: "
            f"missing={missing[:8]} (total {len(missing)}), "
            f"shape_mismatches={shape_mismatches[:8]} (total {len(shape_mismatches)}), "
            f"non_finite={non_finite[:8]} (total {len(non_finite)})"
        )

    model.load_state_dict(to_load, strict=False)

    # CRITICAL STEP-0 ZEROING RULE: eliminate default N(0, 1) hpos_emb noise!
    with torch.no_grad():
        encoder.hpos_emb.weight.zero_()
    hpos_max = float(encoder.hpos_emb.weight.abs().max().item())
    if hpos_max != 0.0:
        raise ContractViolationError(f"Failed to zero encoder.hpos_emb.weight: max_abs={hpos_max}")

    loaded_set = set(to_load.keys())
    fresh_keys = sorted(k for k in own_sd.keys() if k not in loaded_set)
    receipt: Dict[str, Any] = {
        "stage1_ckpt_path": str(path),
        "stage1_sha256": _sha256_file(path),
        "stage1_epoch": payload.get("epoch") if isinstance(payload, Mapping) else None,
        "stage1_step": payload.get("step") if isinstance(payload, Mapping) else None,
        "stage1_gate0": payload.get("gate0") if isinstance(payload, Mapping) else None,
        "n_loaded_keys": len(to_load),
        "n_loaded_params": n_loaded_params,
        "n_fresh_keys": len(fresh_keys),
        "loaded_keys": sorted(loaded_set),
        "fresh_keys": fresh_keys,
        "hpos_emb_max_abs": hpos_max,
        "h_norm_proj_is_none": True,
        "split_qkv_target": bool(isinstance(backbone, HSTUJointBackbone) and backbone.split_qkv),
        "qkv_converted_during_load": bool(qkv_converted),
    }
    if out_receipt_path is not None:
        _atomic_write_json(Path(out_receipt_path), receipt)
    return receipt


# ==============================================================================
# 6. HSTU-JOINT OPTIMIZER BUILDER
# ==============================================================================
def _is_hstu_adamw_no_wd(name: str) -> bool:
    """Return True for scalar/per-head attention bias tables (xb_*) and QK log_scale."""
    parts = name.split(".")
    for p in parts:
        if p == "log_scale" or p.startswith("xb_"):
            return True
    return False


def _is_hstu_adamw_adapter(name: str) -> bool:
    """Return True for Procrustes coordinate adapters routed to AdamW (excluded from Muon, )."""
    parts = name.split(".")
    for p in parts:
        if p in ("coord_in", "coord_out", "cand_beh_coord"):
            return True
    return False


def build_hstu_optimizer(
    model: nn.Module,
    pos_bias: Optional[nn.Module],
    cfg: Any,
    *,
    betas: Tuple[float, float] = (0.9, 0.98),
    use_torch_muon: bool = True,
) -> Any:
    """Build Stage-2 optimizer preserving exact trunk/fresh differential LR scales while
    routing ``xb_*`` attention-bias tables and ``log_scale`` strictly to AdamW with ``wd=0.0``
    (per ``audit``  blocker #4).
    """
    from ranker_core.core.types import SchemaError
    from ranker_core.training.optim import (
        MuonWSDCompositeOptimizer,
        _collect_embedding_and_norm_param_ids,
        _is_muon_eligible,
        _is_new_block,
        _should_decay,
    )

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

    trunk_scale = (float(cfg.lr_trunk) / float(cfg.lr)) if float(cfg.lr_trunk) > 0.0 else 1.0
    split_new = (float(cfg.lr_trunk) > 0.0) or (int(cfg.freeze_steps) > 0)

    def _scale_for(name: str, is_pb: bool) -> float:
        if not split_new:
            return 1.0
        if is_pb or _is_new_block(name, cfg.new_blocks):
            return 1.0
        return trunk_scale

    if cfg.kind == "adamw":
        buckets: Dict[Tuple[bool, float], List[torch.Tensor]] = {}
        for name, param, is_pb in named_entries:
            force_no_wd = _is_hstu_adamw_no_wd(name)
            dec = (not force_no_wd) and _should_decay(name, param) and (id(param) not in excluded_ids)
            sc = _scale_for(name, is_pb)
            buckets.setdefault((dec, sc), []).append(param)

        groups = [
            {
                "params": params,
                "lr": float(cfg.lr) * sc,
                "base_lr": float(cfg.lr),
                "scale": sc,
                "weight_decay": float(cfg.wd) if dec else 0.0,
            }
            for (dec, sc), params in buckets.items()
            if params
        ]
        all_cuda = bool(groups) and all(
            p.is_cuda and p.is_floating_point() for g in groups for p in g["params"]
        )
        return torch.optim.AdamW(groups, lr=float(cfg.lr), betas=betas, fused=all_cuda)

    if cfg.kind in ("muon_wsd", "muon"):
        muon_buckets: Dict[float, List[torch.Tensor]] = {}
        adamw_buckets: Dict[Tuple[bool, float], List[torch.Tensor]] = {}
        for name, param, is_pb in named_entries:
            sc = _scale_for(name, is_pb)
            if _is_hstu_adamw_no_wd(name):
                adamw_buckets.setdefault((False, sc), []).append(param)
            elif _is_hstu_adamw_adapter(name):
                dec = _should_decay(name, param) and (id(param) not in excluded_ids)
                adamw_buckets.setdefault((dec, sc), []).append(param)
            elif _is_muon_eligible(name, param, is_pos_bias=is_pb, excluded_ids=excluded_ids):
                muon_buckets.setdefault(sc, []).append(param)
            else:
                dec = _should_decay(name, param) and (id(param) not in excluded_ids)
                adamw_buckets.setdefault((dec, sc), []).append(param)

        muon_groups = [
            {
                "params": params,
                "lr": float(cfg.lr) * sc,
                "base_lr": float(cfg.lr),
                "scale": sc,
                "weight_decay": float(cfg.wd),
            }
            for sc, params in muon_buckets.items()
            if params
        ]
        adamw_groups = [
            {
                "params": params,
                "lr": float(cfg.lr) * sc,
                "base_lr": float(cfg.lr),
                "scale": sc,
                "weight_decay": float(cfg.wd) if dec else 0.0,
            }
            for (dec, sc), params in adamw_buckets.items()
            if params
        ]
        return MuonWSDCompositeOptimizer(
            muon_groups=muon_groups,
            adamw_groups=adamw_groups,
            lr=float(cfg.lr),
            wd=float(cfg.wd),
            muon_mom=float(cfg.muon_mom),
            betas=betas,
            use_torch_muon=use_torch_muon,
        )

    raise SchemaError(f"Unsupported optim.kind={cfg.kind!r}; expected 'adamw', 'muon', or 'muon_wsd'")


__all__ = [
    "HSTU_NEW_BLOCKS",
    "HSTU_V2_NEW_BLOCKS",
    "RotaryEmbedding1D",
    "apply_rope",
    "stage1_positions",
    "stage2_positions",
    "HistBehRescueBridge",
    "ProcrustesCandBehBridge",
    "HSTUJointBlock",
    "HSTUJointBackbone",
    "ensure_ranker_core_on_path",
    "register_hstu_joint",
    "build_stage1_to_stage2_key_map",
    "load_stage1_into_ranker",
    "build_hstu_optimizer",
]
