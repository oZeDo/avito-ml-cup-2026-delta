#!/usr/bin/env python3
"""Stage-1 Multi-GPU DDP Causal Foundation Pretrainer for Moonshot #1 (HSTU-Joint d=512 L=8).

Implements ``HSTU-Joint architecture spec`` §2 + ````/````/```` guardrails strictly inside
``seq_tab_models/hstu/`` with ZERO edits to ``ranker_core``:
  1. 100% Leak-Free User-Deduped Union Corpus (``train + val + test`` pre-feed histories,
     ~460.7M tokens): dedupes FIRST by earliest ``(ts, split_id, local_fid)`` per effective user,
     THEN filters ``H >= 2``; strictly forbids opening any candidate/target column
     (``c_target``, ``c_item``, ``c_emb``, ``c_cat``, ``c_f``, ``c_pos``, ``user_emb``).
  2. Strict Causal Behavioral Routing:
       - ``train``: ``day <= 4 -> OOV``, ``5 <= day <= 9 -> beh_tr_d0_4``, ``day >= 10 -> beh_tr_d0_8``.
       - ``val`` / ``test``: strictly ``beh_val_P`` (NEVER ``beh_val_G`` or ``beh_test``).
       - Each split indexes strictly its OWN ``emb.i8`` embedding table.
  3. Exact 1-to-1 Weight Bijection with Stage-2 ``RankerModel(InputEncoder, HSTUJointBackbone)``:
     ``item_proj (ProjMiss)``, ``cat_emb``, ``et_emb``, ``es_emb``, ``norm_h (RMSNorm)``,
     ``hist_beh_bridge (I-14)``, and ``8x HSTUJointBlock`` (pure BF16 FlashAttention-2
     ``is_causal=True`` in Stage-1).
  4. Multi-Horizon Dual Hard-Cat + All-Bank InfoNCE (16k global DDP negative bank) +
     ``q_intent`` + Next ``cat/et/es`` CE + Next-Step ``beh64_v2 / sppmi_128d`` aux loss
     (supervising 65.6% of ``h_emb == -1`` transitions) + DDP ``find_unused_parameters=False``
     OOV crash guard.
  5. Built-in Gate-0 Zero-Shot ``val`` NDCG Evaluator (content-only, ``beh_val_P`` blend,
     train-cold NDCG & ROC-AUC lift, ``I-14`` heavy-missing ablation lift) AND ````
     ``PSI(val -> test) <= 0.020`` + 3-way ``td0..td3`` temporal drift gate.

Usage (4x RTX PRO 6000 96GB):
  torchrun --nproc_per_node=4 seq_tab_models/hstu/pretrain_hstu_512.py \\
      --cache-dir /workspace/avito/cache \\
      --raw-dir /workspace/avito/raw \\
      --beh1-dir /dev/shm/cache_beh64_v2 \\
      --beh2-dir /dev/shm/cache_beh_sppmi_w8_128d \\
      --out-dir /workspace/seq_tab_models/runs/stage1_hstu512_l8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

# Cap CPU thread pools before importing Numba / NumPy / Torch to avoid 4-rank thrashing.
for _thr_var in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "4")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    from .joint_bf16 import (
        HSTUJointBlock,
        HistBehRescueBridge,
        RotaryEmbedding1D,
        ensure_ranker_core_on_path,
        stage1_positions,
    )
except ImportError:
    _hstu_dir = Path(__file__).resolve().parent
    _mroot = _hstu_dir.parent
    for _p in (str(_mroot.parent), str(_mroot)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from seq_tab_models.hstu.joint_bf16 import (
        HSTUJointBlock,
        HistBehRescueBridge,
        RotaryEmbedding1D,
        ensure_ranker_core_on_path,
        stage1_positions,
    )

ensure_ranker_core_on_path()

from ranker_core.core.config import BehManifoldConfig
from ranker_core.core.metrics import ndcg_per_feed
from ranker_core.core.types import LeakageDetectedError
from ranker_core.data.beh_store import MultiBehRouter
from ranker_core.data.split import SplitStore, compute_clean_val_mask, day_off_from_ts
from ranker_core.models.layers import ProjMiss, RMSNorm


# ==============================================================================
# 1. CONSTANTS & FORBIDDEN-COLUMN ZERO-LEAK GUARD
# ==============================================================================
HORIZONS: Tuple[int, ...] = (1, 2, 3, 4)
HORIZON_WEIGHTS: Tuple[float, ...] = (0.55, 0.20, 0.15, 0.10)
HIGH_INTENT_ETS: Tuple[int, ...] = (6, 8, 10)
ET_LOSS_WEIGHTS: Tuple[float, ...] = (
    1.0,  # 0
    1.0,  # 1
    1.5,  # 2
    1.5,  # 3
    1.5,  # 4
    1.5,  # 5
    2.5,  # 6 (high-intent)
    1.0,  # 7
    2.5,  # 8 (high-intent)
    1.0,  # 9
    2.5,  # 10 (high-intent)
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
)

FORBIDDEN_STAGE1_COLS = frozenset(
    {
        "c_target",
        "y",
        "c_item",
        "c_emb",
        "c_cat",
        "c_f",
        "c_pos",
        "c_last",
        "user_emb",
        "rf",
    }
)


class HistoryOnlySplitGuard:
    """Read-only proxy over ``SplitStore`` that strictly blocks ANY candidate/target column access."""

    def __init__(self, split: Any) -> None:
        self._split = split
        self.split_name: str = str(getattr(split, "split_name", getattr(split, "name", "unknown")))
        self.n: int = int(split.n)
        self.H: np.ndarray = np.asarray(split.H, dtype=np.int64)
        self.h_off: np.ndarray = np.asarray(split.h_off, dtype=np.int64)

    def col(self, key: str) -> np.ndarray:
        if key in FORBIDDEN_STAGE1_COLS:
            raise LeakageDetectedError(
                f"[STAGE-1 ZERO-LEAK GUARD] Forbidden column {key!r} accessed on split {self.split_name!r}!"
            )
        return self._split.col(key)

    def emb(self) -> np.ndarray:
        return self._split.emb()

    def close(self) -> None:
        if hasattr(self._split, "close"):
            self._split.close()


def _atomic_write_json(path: Union[str, Path], obj: Mapping[str, Any]) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
            json.dump(obj, fp, indent=2, sort_keys=True)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def _atomic_torch_save(path: Union[str, Path], obj: Any) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        torch.save(obj, tmp)
        os.replace(tmp, dst)
    except BaseException:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


# ==============================================================================
# 2. STAGE-1 CAUSAL MODEL (1-TO-1 WEIGHT BIJECTION WITH STAGE-2 HSTU-JOINT)
# ==============================================================================
class HSTUStage1Pretrain(nn.Module):
    """Causal Stage-1 Foundation Model (`d=512, heads=16, L=8`, pure BF16 FA-2).

    Transferred verbatim 1-to-1 into Stage-2 ``RankerModel``:
      - ``item_proj`` (``ProjMiss(128, d)``)
      - ``cat_emb`` (``[64, d]``), ``et_emb`` (``[16, d]``), ``es_emb`` (``[32, d]``)
      - ``norm_h`` (``RMSNorm(d)``)
      - ``hist_beh_bridge`` (``HistBehRescueBridge``, ``I-14``)
      - ``blocks.{0..L-1}`` (``HSTUJointBlock`` with ``include_stage2_biases=False``)
    """

    def __init__(
        self,
        d: int = 512,
        heads: int = 16,
        n_layers: int = 8,
        ff_dim: int = 1024,
        drop: float = 0.05,
        n_cats: int = 64,
        n_ets: int = 16,
        n_ess: int = 32,
        beh_dims: Sequence[int] = (64, 128),
        i14_mode: str = "miss_only",
        use_bf16_sdpa: bool = True,
        beh_drop_feed: float = 0.10,
        beh_drop_indep: float = 0.05,
        beh_drop_row: float = 0.30,
        use_raw_beh_heads: bool = False,
        beh_loss_manifolds: Optional[Sequence[int]] = None,
        split_qkv: bool = False,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.heads = int(heads)
        self.n_layers = int(n_layers)
        self.ff_dim = int(ff_dim)
        self.n_horizons = len(HORIZONS)
        self.beh_dims: Tuple[int, ...] = tuple(int(x) for x in beh_dims)
        self.i14_mode = str(i14_mode)
        self.beh_drop_feed = float(beh_drop_feed)
        self.beh_drop_indep = float(beh_drop_indep)
        self.beh_drop_row = float(beh_drop_row)
        self.use_raw_beh_heads: bool = bool(use_raw_beh_heads)
        if self.use_raw_beh_heads:
            if beh_loss_manifolds is None:
                self.beh_loss_manifolds: Tuple[int, ...] = tuple(range(len(self.beh_dims)))
            else:
                self.beh_loss_manifolds = tuple(int(m) for m in beh_loss_manifolds if 0 <= int(m) < len(self.beh_dims))
        else:
            self.beh_loss_manifolds = ()
        self.split_qkv: bool = bool(split_qkv)

        # ---- 1-to-1 Transferred Stage-1 -> Stage-2 Backbone & Input Projections ----
        self.item_proj = ProjMiss(128, self.d)
        self.cat_emb = nn.Embedding(n_cats, self.d)
        self.et_emb = nn.Embedding(n_ets, self.d)
        self.es_emb = nn.Embedding(n_ess, self.d)
        nn.init.normal_(self.cat_emb.weight, std=0.02)
        nn.init.normal_(self.et_emb.weight, std=0.02)
        nn.init.normal_(self.es_emb.weight, std=0.02)
        self.norm_h = RMSNorm(self.d)

        self.hist_beh_bridge = HistBehRescueBridge(
            d=self.d,
            beh_dims=self.beh_dims,
            i14_mode=self.i14_mode,
        )
        self.rope = RotaryEmbedding1D(self.d // self.heads)
        self.blocks = nn.ModuleList(
            [
                HSTUJointBlock(
                    d=self.d,
                    heads=self.heads,
                    ff_dim=self.ff_dim,
                    drop=drop,
                    n_layers=self.n_layers,
                    query_gate=True,
                    n_beh=0,
                    use_bf16_sdpa=use_bf16_sdpa,
                    include_stage2_biases=False,
                    split_qkv=self.split_qkv,
                )
                for _ in range(self.n_layers)
            ]
        )

        # ---- Stage-1-only Pretraining Heads ----
        self.key_norm = RMSNorm(self.d)
        self.key_proj = nn.Linear(self.d, self.d, bias=False)
        self.out_norm = RMSNorm(self.d)

        self.q_any_proj = nn.Linear(self.d, self.n_horizons * self.d, bias=False)
        self.q_int_proj = nn.Linear(self.d, self.d, bias=False)
        self.cat_head = nn.Linear(self.d, n_cats)
        self.et_head = nn.Linear(self.d, n_ets)
        self.es_head = nn.Linear(self.d, n_ess)
        # Disabled by default: raw SVD bases are unaligned across regimes;
        # when Procrustes-aligned (--procrustes-npz), only verified manifolds (e.g. beh1=0) get heads.
        self.beh_heads = (
            nn.ModuleList([nn.Linear(self.d, self.beh_dims[m], bias=False) for m in self.beh_loss_manifolds])
            if (self.use_raw_beh_heads and self.beh_loss_manifolds)
            else nn.ModuleList()
        )

        self.log_tau_any = nn.Parameter(torch.tensor(math.log(0.07), dtype=torch.float32))
        self.log_tau_int = nn.Parameter(torch.tensor(math.log(0.07), dtype=torch.float32))

    def encode_item_keys(
        self,
        emb: Tensor,
        emb_ok: Tensor,
        cat: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Compute shared ``e_item = item_proj(L2Norm(emb)*emb_ok) + cat_emb(cat)`` and FP32 unit ``k_unit``."""
        ok_b = emb_ok.bool()
        ef = torch.where(ok_b[..., None], torch.nan_to_num(emb.float(), nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(emb, dtype=torch.float32))
        enorm = ef.norm(dim=-1, keepdim=True)
        en = (ef / enorm.clamp(min=1e-6)) * ok_b.float()[..., None]
        cc = cat.long().clamp(0, 63)
        e_item = self.item_proj(en.to(self.item_proj.weight.dtype)) + self.cat_emb(cc)
        k_unit = F.normalize(self.key_proj(self.key_norm(e_item)).float(), dim=-1, eps=1e-6)
        return e_item, k_unit

    def _apply_stage1_beh_dropout(
        self,
        hb_list: Sequence[Optional[Tuple[Tensor, Tensor]]],
        valid: Tensor,
    ) -> List[Optional[Tuple[Tensor, Tensor]]]:
        """Apply Stage-2-matched train-only dropout to ``hb_list`` (0% in eval)."""
        n_m = len(self.beh_dims)
        if not hb_list:
            return []
        if not self.training:
            return [
                (hb_m, hb_ok_m.bool() & valid) if entry is not None else None
                for entry in hb_list
                for hb_m, hb_ok_m in ([entry] if entry is not None else [(None, None)])
            ]

        B, L = valid.shape
        dev = valid.device
        u_joint = torch.rand((B, 1), device=dev)
        out: List[Optional[Tuple[Tensor, Tensor]]] = []
        for entry in hb_list:
            if entry is None:
                out.append(None)
                continue
            hb_m, hb_ok_m = entry
            hb_ok = hb_ok_m.bool() & valid
            feed_p = self.beh_drop_feed
            indep_p = self.beh_drop_indep if n_m > 1 else 0.0
            eff_feed_p = 1.0 - (1.0 - feed_p) * (1.0 - indep_p)
            item_p = max(0.0, (self.beh_drop_row - eff_feed_p) / max(1.0 - eff_feed_p, 1e-6))

            keep = torch.ones((B, 1), dtype=torch.bool, device=dev)
            if feed_p > 0.0:
                keep = keep & (u_joint >= feed_p)
            if indep_p > 0.0:
                keep = keep & (torch.rand((B, 1), device=dev) >= indep_p)
            hb_ok = hb_ok & keep
            if item_p > 0.0:
                hb_ok = hb_ok & (torch.rand((B, L), device=dev) >= item_p)
            out.append((hb_m, hb_ok))
        return out

    def encode_sequence(
        self,
        h_emb: Tensor,
        h_emb_ok: Tensor,
        h_cat: Tensor,
        h_et: Tensor,
        h_es: Tensor,
        valid: Tensor,
        hb_list: Optional[Sequence[Optional[Tuple[Tensor, Tensor]]]] = None,
        *,
        apply_beh_dropout: bool = True,
        disable_i14: bool = False,
        return_pre_norm: bool = False,
    ) -> Union[Tuple[Tensor, Tensor], Tuple[Tensor, Tensor, Tensor]]:
        """Forward chronological right-padded history (``oldest -> newest``)."""
        valid_b = valid.bool()
        h_ok_b = h_emb_ok.bool() & valid_b
        e_item, k_items = self.encode_item_keys(h_emb, h_ok_b, h_cat)
        et = h_et.long().clamp(0, 15)
        es = h_es.long().clamp(0, 31)
        xh_raw = e_item + self.et_emb(et) + self.es_emb(es)
        xh = self.norm_h(xh_raw) * valid_b[..., None].to(xh_raw.dtype)

        if (not disable_i14) and self.hist_beh_bridge.n_manifolds > 0:
            if hb_list is not None:
                hb_in = self._apply_stage1_beh_dropout(hb_list, valid_b) if apply_beh_dropout else [
                    (e[0], e[1].bool() & valid_b) if e is not None else None for e in hb_list
                ]
            else:
                hb_in = None
            xh = self.hist_beh_bridge(xh, valid_b, h_ok_b, hb_in, causal_dir="past_oldest_first")

        L = valid_b.shape[1]
        pos = stage1_positions(L, xh.device)
        cos, sin = self.rope.cos_sin(pos)

        z = xh
        for blk in self.blocks:
            z = blk.forward_causal(z, valid_b, cos, sin)

        seq_out = self.out_norm(z) * valid_b[..., None].to(z.dtype)
        if return_pre_norm:
            return seq_out, k_items, z
        return seq_out, k_items

    def project_queries(
        self,
        h_state: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, List[Tensor]]:
        """Project ``[..., d]`` -> ``(q_any [...,4,d], q_int [...,d], cat_logits, et_logits, es_logits, q_beh_list)``."""
        q_any = self.q_any_proj(h_state).view(*h_state.shape[:-1], self.n_horizons, self.d)
        q_any = F.normalize(q_any.float(), dim=-1, eps=1e-6)
        q_int = F.normalize(self.q_int_proj(h_state).float(), dim=-1, eps=1e-6)
        cat_logits = self.cat_head(h_state).float()
        et_logits = self.et_head(h_state).float()
        es_logits = self.es_head(h_state).float()
        q_beh = [F.normalize(head(h_state).float(), dim=-1, eps=1e-6) for head in self.beh_heads]
        return q_any, q_int, cat_logits, et_logits, es_logits, q_beh

    def tau_any(self) -> Tensor:
        return self.log_tau_any.float().clamp(math.log(0.05), math.log(0.20)).exp()

    def tau_int(self) -> Tensor:
        return self.log_tau_int.float().clamp(math.log(0.05), math.log(0.20)).exp()


# ==============================================================================
# 3. NOVEL-ITEM MASK, COLLISION MASK, GLOBAL DDP BANK, & STAGE-1 LOSS
# ==============================================================================
def compute_first_occurrence(item_id: Tensor) -> Tensor:
    """Return earliest index ``s <= j`` matching ``item_id[b, j]`` (`L` on zero/pad)."""
    _, L = item_id.shape
    dev = item_id.device
    pos = torch.arange(L, device=dev)
    tri = pos[None, :] <= pos[:, None]
    pos_id = item_id > 0
    eq = (item_id[:, :, None] == item_id[:, None, :]) & pos_id[:, :, None] & tri[None, :, :]
    return torch.where(eq, pos[None, None, :], L).amin(dim=2)


def compute_novel_target_mask(
    item_id: Tensor,
    valid: Tensor,
    delta: int,
    *,
    emb_ok: Optional[Tensor] = None,
    first_occ: Optional[Tensor] = None,
) -> Tensor:
    """Boolean mask ``[B, L - delta]`` True iff ``t + delta`` is valid, has ``item_id > 0``,
    optionally satisfies ``emb_ok``, AND never appeared in prefix ``0..t``.
    """
    B, L = item_id.shape
    if L <= delta:
        return torch.zeros((B, 0), dtype=torch.bool, device=item_id.device)
    if first_occ is None:
        first_occ = compute_first_occurrence(item_id)
    t_idx = torch.arange(L - delta, device=item_id.device)[None, :]
    src_ok = valid[:, : L - delta]
    tgt_ok = valid[:, delta:] & (item_id[:, delta:] > 0)
    if emb_ok is not None:
        tgt_ok = tgt_ok & emb_ok[:, delta:]
    is_novel = first_occ[:, delta:] > t_idx
    return src_ok & tgt_ok & is_novel


def build_negative_collision_mask(
    seq_item_id: Tensor,
    seq_uid: Tensor,
    bank_item: Tensor,
    bank_uid: Tensor,
) -> Tensor:
    """Return ``[B, N_neg]`` bool mask True where bank negative collides with sequence ``b``
    (``bank_item <= 0`` OR ``bank_uid == seq_uid`` OR ``bank_item`` appears anywhere in ``seq_item_id[b]``).
    """
    B, L = seq_item_id.shape
    sorted_items, _ = torch.sort(seq_item_id, dim=1)
    bi_exp = bank_item[None, :].expand(B, -1).contiguous()
    idx = torch.searchsorted(sorted_items, bi_exp).clamp(max=max(L - 1, 0))
    in_seq = (sorted_items.gather(1, idx) == bi_exp) & (bi_exp > 0)
    same_u = bank_uid[None, :] == seq_uid[:, None]
    pad_neg = bank_item[None, :] <= 0
    return in_seq | same_u | pad_neg


def compute_dual_infonce_chunked(
    q_vec: Tensor,
    k_pos: Tensor,
    q_b: Tensor,
    q_cat: Tensor,
    q_w: Tensor,
    bank_k: Tensor,
    bank_cat: Tensor,
    bad_neg: Tensor,
    tau: Tensor,
    hard_cat_weight: float = 0.50,
    chunk_size: int = 4096,
) -> Tuple[Tensor, float, float]:
    """FP32 chunked Dual InfoNCE: ``(1-w)*L_all_bank + w*L_same_cat_hard``."""
    Q = int(q_vec.shape[0])
    if Q == 0 or bank_k.shape[0] == 0:
        return q_vec.sum() * 0.0, 0.0, 0.0

    bk_t = bank_k.float().T
    inv_tau = 1.0 / tau.float()
    total_loss = q_vec.new_zeros((), dtype=torch.float32)
    total_w = q_vec.new_zeros((), dtype=torch.float32)
    sum_all = 0.0
    sum_cat = 0.0
    n_cat_ok = 0

    for a in range(0, Q, chunk_size):
        b = min(Q, a + chunk_size)
        qv = q_vec[a:b].float()
        kp = k_pos[a:b].float()
        qb = q_b[a:b]
        qc = q_cat[a:b]
        qw = q_w[a:b].float()

        pos_logit = (qv * kp).sum(dim=-1, keepdim=True) * inv_tau
        neg_logits = (qv @ bk_t) * inv_tau
        q_bad = bad_neg[qb]

        all_neg = neg_logits.masked_fill(q_bad, -1e4)
        l_all = -F.log_softmax(torch.cat([pos_logit, all_neg], dim=1), dim=1)[:, 0]

        same_cat_ok = (~q_bad) & (bank_cat[None, :] == qc[:, None])
        has_cat = same_cat_ok.any(dim=1)
        cat_neg = neg_logits.masked_fill(~same_cat_ok, -1e4)
        l_cat = -F.log_softmax(torch.cat([pos_logit, cat_neg], dim=1), dim=1)[:, 0]

        l_dual = torch.where(has_cat, (1.0 - hard_cat_weight) * l_all + hard_cat_weight * l_cat, l_all)
        total_loss = total_loss + (l_dual * qw).sum()
        total_w = total_w + qw.sum()

        sum_all += float(l_all.detach().sum().item())
        if bool(has_cat.any()):
            sum_cat += float(l_cat.detach()[has_cat].sum().item())
            n_cat_ok += int(has_cat.sum().item())

    loss = total_loss / total_w.clamp(min=1e-6)
    return loss, sum_all / max(Q, 1), sum_cat / max(n_cat_ok, 1)


def compute_beh_next_step_loss(
    q_beh: Tensor,
    raw_hb: Tensor,
    raw_hb_ok: Tensor,
    h_item: Tensor,
    valid: Tensor,
    seq_uid: Tensor,
    first_occ: Tensor,
    *,
    n_neg: int = 4096,
    max_queries: int = 16384,
    tau: float = 0.07,
    chunk_size: int = 4096,
) -> Tuple[Tensor, int]:
    """Next-step collaborative sphere loss: ``0.50 * (1 - cos) + 0.50 * InfoNCE(tau=0.07)``.

    Does NOT filter by ``h_emb_ok``, directly supervising ``h_emb == -1`` transitions!
    """
    B, L, D = q_beh.shape
    dev = q_beh.device
    if L <= 1:
        return q_beh.sum() * 0.0, 0

    hb_fin = torch.isfinite(raw_hb).all(dim=-1)
    hb_ok = valid & raw_hb_ok.bool() & hb_fin
    m_nov = compute_novel_target_mask(h_item, valid, delta=1, emb_ok=hb_ok, first_occ=first_occ)
    if not bool(m_nov.any()):
        return q_beh.sum() * 0.0, 0

    b_idx, t_idx = m_nov.nonzero(as_tuple=True)
    if max_queries > 0 and b_idx.numel() > max_queries:
        perm = torch.randperm(b_idx.numel(), device=dev)[:max_queries]
        b_idx = b_idx[perm]
        t_idx = t_idx[perm]
    j_idx = t_idx + 1

    qv = q_beh[b_idx, t_idx].float()
    tgt_raw = torch.nan_to_num(raw_hb[b_idx, j_idx].float(), nan=0.0, posinf=0.0, neginf=0.0)
    kp = F.normalize(tgt_raw, dim=-1, eps=1e-6)

    cos_loss = (1.0 - (qv * kp).sum(dim=-1)).mean()

    # Local collision-free negative bank of raw_hb vectors
    bank_mask = hb_ok & (h_item > 0)
    flat_idx = bank_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    n_avail = int(flat_idx.numel())
    if n_avail < 4:
        return cos_loss, int(b_idx.numel())

    sel = flat_idx[torch.randperm(n_avail, device=dev)[:n_neg]] if n_avail > n_neg else flat_idx
    hb_flat = torch.nan_to_num(raw_hb.reshape(-1, D).float(), nan=0.0, posinf=0.0, neginf=0.0)
    bank_k = F.normalize(hb_flat[sel], dim=-1, eps=1e-6).detach()
    bank_item = h_item.reshape(-1)[sel]
    bank_uid = seq_uid[:, None].expand(B, L).reshape(-1)[sel]
    bad_neg = build_negative_collision_mask(h_item, seq_uid, bank_item, bank_uid)

    bk_t = bank_k.T
    inv_tau = 1.0 / float(tau)
    Q = int(qv.shape[0])
    nce_sum = qv.new_zeros((), dtype=torch.float32)
    for a in range(0, Q, chunk_size):
        b = min(Q, a + chunk_size)
        q_c = qv[a:b]
        k_c = kp[a:b]
        qb_c = b_idx[a:b]
        pos_l = (q_c * k_c).sum(dim=-1, keepdim=True) * inv_tau
        neg_l = (q_c @ bk_t) * inv_tau
        neg_l = neg_l.masked_fill(bad_neg[qb_c], -1e4)
        l_nce = -F.log_softmax(torch.cat([pos_l, neg_l], dim=1), dim=1)[:, 0]
        nce_sum = nce_sum + l_nce.sum()
    nce_loss = nce_sum / float(max(Q, 1))
    return 0.50 * cos_loss + 0.50 * nce_loss, Q


def _gather_ddp_negative_bank(
    local_k: Tensor,
    local_item: Tensor,
    local_cat: Tensor,
    local_uid: Tensor,
    n_neg_local: int,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Gather global negative bank across DDP ranks while preserving local gradients."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return local_k, local_item, local_cat, local_uid

    world = dist.get_world_size()
    rank = dist.get_rank()
    dev = local_k.device
    d = local_k.shape[1]
    n_cur = int(local_k.shape[0])

    # Pad to fixed n_neg_local so all_gather shapes match on every rank (never deadlock!).
    if n_cur < n_neg_local:
        pad_n = n_neg_local - n_cur
        lk_pad = torch.cat([local_k, torch.zeros((pad_n, d), dtype=local_k.dtype, device=dev)], dim=0)
        li_pad = torch.cat([local_item, torch.zeros((pad_n,), dtype=local_item.dtype, device=dev)], dim=0)
        lc_pad = torch.cat([local_cat, torch.zeros((pad_n,), dtype=local_cat.dtype, device=dev)], dim=0)
        lu_pad = torch.cat([local_uid, torch.full((pad_n,), -(1 << 60), dtype=local_uid.dtype, device=dev)], dim=0)
    else:
        lk_pad = local_k[:n_neg_local]
        li_pad = local_item[:n_neg_local]
        lc_pad = local_cat[:n_neg_local]
        lu_pad = local_uid[:n_neg_local]

    k_list = [torch.empty_like(lk_pad) for _ in range(world)]
    i_list = [torch.empty_like(li_pad) for _ in range(world)]
    c_list = [torch.empty_like(lc_pad) for _ in range(world)]
    u_list = [torch.empty_like(lu_pad) for _ in range(world)]

    with torch.no_grad():
        dist.all_gather(k_list, lk_pad.detach().contiguous())
        dist.all_gather(i_list, li_pad.contiguous())
        dist.all_gather(c_list, lc_pad.contiguous())
        dist.all_gather(u_list, lu_pad.contiguous())

    # Replace local rank slot with live tensor so local negatives keep exact gradients.
    k_list[rank] = lk_pad
    return (
        torch.cat(k_list, dim=0),
        torch.cat(i_list, dim=0),
        torch.cat(c_list, dim=0),
        torch.cat(u_list, dim=0),
    )


def stage1_step_loss(
    model: HSTUStage1Pretrain,
    batch: Mapping[str, Any],
    *,
    n_neg_local: int = 4096,
    max_queries: int = 32768,
    intent_w: float = 0.50,
    aux_w: float = 0.15,
    beh_w: float = 0.0,
    hard_cat_weight: float = 0.50,
) -> Tuple[Tensor, Dict[str, float]]:
    """Compute full Stage-1 loss: ``L_any + 0.50*L_int + 0.15*L_aux (+ beh_w*L_beh if >0)``."""
    return stage1_step_loss_ddp(
        model,
        model,
        batch,
        n_neg_local=n_neg_local,
        max_queries=max_queries,
        intent_w=intent_w,
        aux_w=aux_w,
        beh_w=beh_w,
        hard_cat_weight=hard_cat_weight,
    )


# ==============================================================================
# 4. ZERO-LEAK UNION CORPUS & MULTI-SPLIT HISTORY STORE
# ==============================================================================
@dataclass
class CorpusSelection:
    split_ids: np.ndarray     # int8 [N_sel]: 0=train, 1=val, 2=test
    local_fids: np.ndarray    # int32 [N_sel]: feed index within split_id
    eff_uids: np.ndarray      # int64 [N_sel]: unique effective user key
    H_lens: np.ndarray        # int32 [N_sel]: raw H length
    train_days: np.ndarray    # int16 [N_sel]: MSK day offset for split 0; -1 for val/test
    info: Dict[str, Any]


def build_union_earliest_corpus(
    splits: Sequence[Tuple[int, Any]],
    *,
    min_h: int = 2,
    max_users: int = 0,
) -> CorpusSelection:
    """Build 100% leak-free union earliest-feed corpus across ``(train, val, test)``.

    Strictly reads ONLY ``(ts, user_id, H)`` via ``HistoryOnlySplitGuard`` (NEVER opens
    ``c_target``, ``c_item``, ``c_emb``, ``c_cat``, ``c_f``, ``c_pos``, or ``user_emb``).
    Deduplicates FIRST by earliest ``(ts, split_id, local_fid)`` per ``eff_uid`` and
    filters ``H >= min_h`` SECOND so a ``train``-seen user with ``H < min_h`` can NEVER
    leak via a later ``val``/``test`` feed!
    """
    guarded = [(int(sid), sp if isinstance(sp, HistoryOnlySplitGuard) else HistoryOnlySplitGuard(sp)) for sid, sp in splits]
    if not guarded:
        raise ValueError("build_union_earliest_corpus requires at least one split")

    sid_parts, lfid_parts, ts_parts, uid_parts, h_parts = [], [], [], [], []
    train_t0: Optional[int] = None
    per_split_raw: Dict[int, int] = {}

    for sid, sp in guarded:
        n = int(sp.n)
        per_split_raw[sid] = n
        ts = np.asarray(sp.col("ts"), dtype=np.int64)
        uid = np.asarray(sp.col("user_id"), dtype=np.int64)
        h_arr = np.asarray(sp.H, dtype=np.int32)
        if sid == 0 and len(ts) > 0:
            train_t0 = int(((ts + 3 * 3600) // 86400).min())
        sid_parts.append(np.full(n, sid, dtype=np.int8))
        lfid_parts.append(np.arange(n, dtype=np.int32))
        ts_parts.append(ts)
        uid_parts.append(uid)
        h_parts.append(h_arr)

    all_sid = np.concatenate(sid_parts)
    all_lfid = np.concatenate(lfid_parts)
    all_ts = np.concatenate(ts_parts)
    all_uid = np.concatenate(uid_parts)
    all_h = np.concatenate(h_parts)
    n_total = len(all_sid)

    global_fidx = np.arange(n_total, dtype=np.int64)
    eff_u = np.where(all_uid != 0, all_uid, -(global_fidx + 1))

    # Stable lexsort: primary=eff_uid, secondary=ts, tertiary=split_id (train<val<test), quaternary=local_fid
    order = np.lexsort((all_lfid, all_sid, all_ts, eff_u))
    su = eff_u[order]
    is_first = np.empty(n_total, dtype=bool)
    is_first[0] = True
    if n_total > 1:
        is_first[1:] = su[1:] != su[:-1]
    first_idx = order[is_first]

    # Filter H >= min_h STRICTLY AFTER deduplication!
    ok_h = all_h[first_idx] >= int(min_h)
    sel_idx = first_idx[ok_h]

    if max_users > 0 and len(sel_idx) > int(max_users):
        sel_idx = sel_idx[: int(max_users)]

    sel_sid = all_sid[sel_idx]
    sel_lfid = all_lfid[sel_idx]
    sel_eu = eff_u[sel_idx]
    sel_h = all_h[sel_idx]
    sel_ts = all_ts[sel_idx]

    # Sort by (split_id, local_fid) for sequential memmap I/O locality
    io_ord = np.lexsort((sel_lfid, sel_sid))
    sel_sid = sel_sid[io_ord].astype(np.int8, copy=False)
    sel_lfid = sel_lfid[io_ord].astype(np.int32, copy=False)
    sel_eu = sel_eu[io_ord].astype(np.int64, copy=False)
    sel_h = sel_h[io_ord].astype(np.int32, copy=False)
    sel_ts = sel_ts[io_ord].astype(np.int64, copy=False)

    sel_days = np.full(len(sel_sid), -1, dtype=np.int16)
    tr_m = sel_sid == 0
    if tr_m.any():
        d_tr = day_off_from_ts(sel_ts[tr_m], t0=train_t0)
        sel_days[tr_m] = d_tr.astype(np.int16)

    total_events_le256 = int(np.minimum(sel_h, 256).sum())
    per_split_sel = {int(s): int((sel_sid == s).sum()) for s in sorted(per_split_raw.keys())}
    info: Dict[str, Any] = {
        "n_total_raw_feeds": int(n_total),
        "n_unique_eff_users_all": int(len(first_idx)),
        "n_selected_users": int(len(sel_sid)),
        "min_h": int(min_h),
        "total_events_le256": total_events_le256,
        "per_split_raw_feeds": per_split_raw,
        "per_split_selected_feeds": per_split_sel,
        "train_t0_msk_day": train_t0,
    }
    return CorpusSelection(
        split_ids=sel_sid,
        local_fids=sel_lfid,
        eff_uids=sel_eu,
        H_lens=sel_h,
        train_days=sel_days,
        info=info,
    )


def make_union_seq_batches(
    H_lens: np.ndarray,
    *,
    max_tokens: int = 65536,
    max_b: int = 512,
    max_len: int = 256,
    shuffle: bool = True,
    seed: int = 0,
    chunk: int = 60000,
    world_size: int = 1,
    rank: int = 0,
) -> List[np.ndarray]:
    """Length-bucketed batches over corpus indices ``0..N-1`` with exact DDP rank sharding."""
    n = len(H_lens)
    Ls = np.minimum(H_lens.astype(np.int64), int(max_len))
    rng = np.random.default_rng(int(seed))
    if shuffle:
        perm = rng.permutation(n)
        parts = [
            perm[a : a + chunk][np.argsort(Ls[perm[a : a + chunk]], kind="stable")]
            for a in range(0, n, chunk)
        ]
        order = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
    else:
        order = np.argsort(Ls, kind="stable")

    batches: List[np.ndarray] = []
    i = 0
    while i < n:
        j = i
        mx = 0
        while j < n and (j - i) < max_b:
            mx2 = max(mx, int(Ls[order[j]]))
            if (j - i + 1) * mx2 > max_tokens and j > i:
                break
            mx = mx2
            j += 1
        batches.append(order[i:j].astype(np.int32))
        i = j

    if shuffle and len(batches) > 1:
        batches = [batches[k] for k in rng.permutation(len(batches))]

    if world_size > 1 and len(batches) > 0:
        # Pad batch list to exact multiple of world_size so all DDP ranks execute identical step counts!
        rem = len(batches) % world_size
        if rem != 0:
            need = world_size - rem
            batches.extend(batches[:need])
        batches = batches[rank::world_size]
    return batches


class UnionHistoryStore:
    """Fast multi-split history reader with per-split ``emb_table`` and strict causal ``beh`` routing."""

    def __init__(
        self,
        splits: Mapping[int, Any],
        corpus: CorpusSelection,
        *,
        beh_router: Optional[MultiBehRouter] = None,
        ram_emb: bool = True,
    ) -> None:
        self.corpus = corpus
        self.beh_router = beh_router
        self.splits: Dict[int, HistoryOnlySplitGuard] = {}
        self.h_off: Dict[int, np.ndarray] = {}
        self.H: Dict[int, np.ndarray] = {}
        self.h_emb: Dict[int, np.ndarray] = {}
        self.h_item: Dict[int, np.ndarray] = {}
        self.h_cat: Dict[int, np.ndarray] = {}
        self.h_et: Dict[int, np.ndarray] = {}
        self.h_es: Dict[int, np.ndarray] = {}
        self.emb_table: Dict[int, np.ndarray] = {}

        for sid, sp in splits.items():
            g = sp if isinstance(sp, HistoryOnlySplitGuard) else HistoryOnlySplitGuard(sp)
            self.splits[int(sid)] = g
            self.h_off[int(sid)] = g.h_off
            self.H[int(sid)] = g.H
            self.h_emb[int(sid)] = g.col("h_emb")
            self.h_item[int(sid)] = g.col("h_item")
            self.h_cat[int(sid)] = g.col("h_cat")
            self.h_et[int(sid)] = g.col("h_et")
            self.h_es[int(sid)] = g.col("h_es")
            emb_mm = g.emb()
            self.emb_table[int(sid)] = np.ascontiguousarray(emb_mm) if ram_emb else emb_mm

    def _lookup_causal_beh(
        self,
        hi: np.ndarray,
        valid: np.ndarray,
        sids: np.ndarray,
        days: np.ndarray,
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Strictly causal behavioral lookup:
          - ``split_id == 0`` (train): ``day <= 4 -> OOV``, ``5..9 -> beh_tr_d0_4``, ``>=10 -> beh_tr_d0_8``.
          - ``split_id in (1, 2)`` (val/test): strictly ``beh_val_P`` (NEVER ``beh_val_G``/``beh_test``).
        """
        if self.beh_router is None or len(self.beh_router) == 0:
            return []

        B, mL = hi.shape
        tr_early = (sids == 0) & (days >= 5) & (days <= 9)
        tr_late = (sids == 0) & (days >= 10)
        val_or_test = sids != 0

        out: List[Tuple[torch.Tensor, torch.Tensor]] = []
        q_per_store = getattr(self.beh_router, "q_per_store_np", None)
        for s_idx, store in enumerate(self.beh_router.stores):
            hb_np = np.zeros((B, mL, store.dim), dtype=np.float32)
            hb_ok_np = np.zeros((B, mL), dtype=np.bool_)
            for mask_b, tname in (
                (tr_early, "beh_tr_d0_4"),
                (tr_late, "beh_tr_d0_8"),
                (val_or_test, "beh_val_P"),
            ):
                if not mask_b.any():
                    continue
                tbl = store.get_table(tname)
                if mask_b.all():
                    sub_hb, sub_ok, _ = tbl.lookup(hi, valid)
                    if q_per_store is not None:
                        q_np = q_per_store[s_idx][tname]
                        sub_hb = np.ascontiguousarray(
                            (np.nan_to_num(sub_hb, nan=0.0, posinf=0.0, neginf=0.0) @ q_np)
                            * sub_ok[..., None].astype(np.float32),
                            dtype=np.float32,
                        )
                    hb_np, hb_ok_np = sub_hb, sub_ok
                else:
                    sub_hb, sub_ok, _ = tbl.lookup(hi[mask_b], valid[mask_b])
                    if q_per_store is not None:
                        q_np = q_per_store[s_idx][tname]
                        sub_hb = np.ascontiguousarray(
                            (np.nan_to_num(sub_hb, nan=0.0, posinf=0.0, neginf=0.0) @ q_np)
                            * sub_ok[..., None].astype(np.float32),
                            dtype=np.float32,
                        )
                    hb_np[mask_b], hb_ok_np[mask_b] = sub_hb, sub_ok
            out.append((torch.from_numpy(hb_np), torch.from_numpy(hb_ok_np)))
        return out

    def fetch_seq_batch(self, corpus_indices: np.ndarray, max_len: int = 256) -> Dict[str, Any]:
        """Extract chronological (oldest -> newest) right-padded batch for ``corpus_indices``."""
        idx = np.asarray(corpus_indices, dtype=np.int64)
        sids = self.corpus.split_ids[idx]
        lfids = self.corpus.local_fids[idx]
        eus = self.corpus.eff_uids[idx]
        days = self.corpus.train_days[idx]
        hs = np.minimum(self.corpus.H_lens[idx].astype(np.int64), int(max_len))

        B = len(idx)
        mL = max(int(hs.max()), 1)

        emb_f = np.zeros((B, mL, 128), dtype=np.float32)
        emb_ok = np.zeros((B, mL), dtype=np.bool_)
        hi = np.zeros((B, mL), dtype=np.int64)
        hc = np.zeros((B, mL), dtype=np.int64)
        het = np.zeros((B, mL), dtype=np.int64)
        hes = np.zeros((B, mL), dtype=np.int64)
        valid = np.zeros((B, mL), dtype=np.bool_)

        for i in range(B):
            sid = int(sids[i])
            f = int(lfids[i])
            l = int(hs[i])
            if l <= 0:
                continue
            a = int(self.h_off[sid][f])
            b = a + l
            # Reverse newest-first [a:b] -> chronological oldest-first [0..l-1]
            he_idx = np.asarray(self.h_emb[sid][a:b][::-1], dtype=np.int64)
            hi[i, :l] = self.h_item[sid][a:b][::-1]
            hc[i, :l] = self.h_cat[sid][a:b][::-1]
            het[i, :l] = self.h_et[sid][a:b][::-1]
            hes[i, :l] = self.h_es[sid][a:b][::-1]
            valid[i, :l] = True

            ok_i = he_idx >= 0
            emb_ok[i, :l] = ok_i
            if ok_i.any():
                # Strictly index THIS split's own emb_table[sid]!
                tab = self.emb_table[sid]
                scale = (1.0 / 127.0) if tab.dtype == np.int8 else 1.0
                emb_f[i, :l][ok_i] = np.asarray(tab[he_idx[ok_i]], dtype=np.float32) * scale

        hb_list = self._lookup_causal_beh(hi, valid, sids, days)
        return {
            "h_emb": torch.from_numpy(emb_f),
            "h_emb_ok": torch.from_numpy(emb_ok),
            "h_item": torch.from_numpy(hi),
            "h_cat": torch.from_numpy(hc),
            "h_et": torch.from_numpy(het),
            "h_es": torch.from_numpy(hes),
            "valid": torch.from_numpy(valid),
            "seq_len": torch.from_numpy(hs),
            "eff_uid": torch.from_numpy(eus.copy()),
            "split_id": torch.from_numpy(sids.astype(np.int64)),
            "hb_list": hb_list,
        }


class _ThreadedPrefetchLoader:
    """In-process threaded batch prefetcher (zero CoW/pickle overhead on RAM emb tables)."""

    def __init__(
        self,
        store: UnionHistoryStore,
        batches: List[np.ndarray],
        *,
        max_len: int = 256,
        workers: int = 4,
        prefetch: int = 8,
        pin_memory: bool = False,
    ) -> None:
        self.store = store
        self.batches = batches
        self.max_len = int(max_len)
        self.workers = max(int(workers), 0)
        self.prefetch = max(int(prefetch), 2)
        self.pin_memory = bool(pin_memory)

    def _pin(self, obj: Any) -> Any:
        if torch.is_tensor(obj):
            return obj.pin_memory()
        if isinstance(obj, list):
            return [self._pin(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(self._pin(x) for x in obj)
        if isinstance(obj, dict):
            return {k: self._pin(v) for k, v in obj.items()}
        return obj

    def _load_one(self, idxs: np.ndarray) -> Dict[str, Any]:
        b = self.store.fetch_seq_batch(idxs, max_len=self.max_len)
        return self._pin(b) if self.pin_memory else b

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        if self.workers <= 0:
            for idxs in self.batches:
                yield self._load_one(idxs)
            return
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            inflight = []
            it = iter(self.batches)
            for _ in range(self.prefetch):
                try:
                    inflight.append(ex.submit(self._load_one, next(it)))
                except StopIteration:
                    break
            while inflight:
                fut = inflight.pop(0)
                try:
                    inflight.append(ex.submit(self._load_one, next(it)))
                except StopIteration:
                    pass
                yield fut.result()


def _move_to_device(obj: Any, device: Union[str, torch.device]) -> Any:
    dev = torch.device(device)
    nb = dev.type == "cuda"
    if torch.is_tensor(obj):
        return obj.to(dev, non_blocking=nb)
    if isinstance(obj, dict):
        return {k: _move_to_device(v, dev) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_move_to_device(v, dev) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_move_to_device(v, dev) for v in obj)
    return obj


# ==============================================================================
# 5. GATE-0 ZERO-SHOT VAL EVALUATOR +  PSI(VAL -> TEST) <= 0.02 DRIFT GATE
# ==============================================================================
def compute_psi_20bin(ref: np.ndarray, cur: np.ndarray, n_bins: int = 20) -> float:
    """20-bin quantile Population Stability Index (PSI) from ``ref`` to ``cur``."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) < 50 or len(c) < 50:
        return 0.0
    qs = np.linspace(0.0, 1.0, int(n_bins) + 1)
    edges = np.quantile(r, qs)
    edges[0] = -np.inf
    edges[-1] = np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    p = np.histogram(r, bins=edges)[0].astype(np.float64)
    q = np.histogram(c, bins=edges)[0].astype(np.float64)
    p = np.clip(p / max(p.sum(), 1.0), 1e-6, 1.0)
    q = np.clip(q / max(q.sum(), 1.0), 1e-6, 1.0)
    return float(np.sum((q - p) * np.log(q / p)))


def eval_stage1_psi_gate(
    val_signals: Mapping[str, np.ndarray],
    test_signals: Mapping[str, np.ndarray],
    *,
    val_masks: Optional[Mapping[str, np.ndarray]] = None,
    test_masks: Optional[Mapping[str, np.ndarray]] = None,
    test_q_masks: Optional[Mapping[str, np.ndarray]] = None,
    test_ts: Optional[np.ndarray] = None,
    test_row_feed_idx: Optional[np.ndarray] = None,
    psi_limit: float = 0.020,
    ep1_psi_limit: float = 0.030,
) -> Dict[str, Any]:
    """Compute `` Stage-1 ``PSI(val -> test) <= 0.020`` + 3-way ``td0..td3`` drift gate.

    Supports optional per-signal boolean ``val_masks`` / ``test_masks`` (to filter active warm
    rows for ``s_beh*_valP`` and ``H > 0`` rows/feeds so pure ``beh_val_P`` cold-coverage decay
    from ``d14..15`` to ``d16..19`` never triggers a false drift abort) as well as pre-filtered
    arrays paired with ``test_q_masks``.
    """
    per_metric_psi: Dict[str, float] = {}
    three_way: Dict[str, Dict[str, float]] = {}

    # Determine chronological test quartiles (td0..td3) if timestamps provided
    feed_q: Optional[np.ndarray] = None
    if test_ts is not None and len(test_ts) >= 4:
        order = np.argsort(np.asarray(test_ts, dtype=np.int64), kind="mergesort")
        q_idx = np.empty(len(test_ts), dtype=np.int8)
        splits = np.array_split(order, 4)
        for qi, sp in enumerate(splits):
            q_idx[sp] = qi
        feed_q = q_idx

    row_q: Optional[np.ndarray] = None
    if feed_q is not None and test_row_feed_idx is not None:
        row_q = feed_q[np.asarray(test_row_feed_idx, dtype=np.int64)]

    for key in sorted(val_signals.keys()):
        if key not in test_signals:
            continue
        v_raw = np.asarray(val_signals[key], dtype=np.float64)
        t_raw = np.asarray(test_signals[key], dtype=np.float64)

        v_arr = v_raw[np.asarray(val_masks[key], dtype=bool)] if (val_masks is not None and key in val_masks) else v_raw

        # Resolve test quartile indices BEFORE masking t_raw so td0..td3 stay aligned!
        t_mask = np.asarray(test_masks[key], dtype=bool) if (test_masks is not None and key in test_masks) else None
        q_mask_arr = None
        if feed_q is not None and len(t_raw) == len(feed_q):
            q_mask_arr = feed_q
        elif row_q is not None and len(t_raw) == len(row_q):
            q_mask_arr = row_q

        if t_mask is not None:
            t_arr = t_raw[t_mask]
            if q_mask_arr is not None:
                q_mask_arr = q_mask_arr[t_mask]
        else:
            t_arr = t_raw
            if q_mask_arr is None and test_q_masks is not None and key in test_q_masks:
                qm = np.asarray(test_q_masks[key], dtype=bool)
                if feed_q is not None and len(qm) == len(feed_q):
                    q_mask_arr = feed_q[qm]
                elif row_q is not None and len(qm) == len(row_q):
                    q_mask_arr = row_q[qm]
                if q_mask_arr is not None and len(q_mask_arr) != len(t_arr):
                    q_mask_arr = None

        psi_vt = compute_psi_20bin(v_arr, t_arr)
        per_metric_psi[key] = round(psi_vt, 6)

        if q_mask_arr is not None and len(q_mask_arr) == len(t_arr):
            td0 = t_arr[q_mask_arr == 0]
            td2 = t_arr[q_mask_arr == 2]
            td3 = t_arr[q_mask_arr == 3]
            three_way[key] = {
                "val_to_td0": round(compute_psi_20bin(v_arr, td0), 6),
                "td0_to_td2": round(compute_psi_20bin(td0, td2), 6),
                "td0_to_td3": round(compute_psi_20bin(td0, td3), 6),
            }

    max_psi = max(per_metric_psi.values()) if per_metric_psi else 0.0
    worst_key = max(per_metric_psi, key=per_metric_psi.get) if per_metric_psi else ""
    return {
        "max_psi": round(float(max_psi), 6),
        "worst_metric": worst_key,
        "psi_limit": float(psi_limit),
        "ep1_psi_limit": float(ep1_psi_limit),
        "psi_pass": bool(max_psi <= float(psi_limit)),
        "ep1_psi_pass": bool(max_psi <= float(ep1_psi_limit)),
        "per_metric_psi": per_metric_psi,
        "three_way_psi": three_way,
    }


def _per_feed_roc_auc(y: np.ndarray, s: np.ndarray, off: np.ndarray, mask_rows: np.ndarray) -> Tuple[float, int]:
    """Mean within-feed tie-symmetric ROC-AUC over masked rows."""
    aucs: List[float] = []
    for f in range(len(off) - 1):
        a, b = int(off[f]), int(off[f + 1])
        m = mask_rows[a:b]
        if not m.any():
            continue
        yf = y[a:b][m]
        sf = s[a:b][m]
        n_pos = int(yf.sum())
        n_neg = len(yf) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        o1 = np.argsort(sf, kind="mergesort")
        r1 = np.empty_like(o1, dtype=np.float64)
        r1[o1] = np.arange(len(sf), dtype=np.float64)
        o2 = np.argsort(sf[::-1], kind="mergesort")
        r2 = np.empty_like(o2, dtype=np.float64)
        r2[len(sf) - 1 - o2] = np.arange(len(sf), dtype=np.float64)
        ranks = 0.5 * (r1 + r2) + 1.0
        auc = (ranks[yf > 0.5].sum() - n_pos * (n_pos + 1) * 0.5) / float(n_pos * n_neg)
        aucs.append(auc)
    return (float(np.mean(aucs)) if aucs else float("nan")), len(aucs)


def _fetch_eval_split_batch(
    split: SplitStore,
    emb_table: np.ndarray,
    fids: np.ndarray,
    *,
    beh_router: Optional[MultiBehRouter],
    max_len: int = 256,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Fetch chronological history + candidates for Gate-0 / PSI eval using strictly ``beh_val_P``."""
    B = len(fids)
    hs = np.minimum(split.H[fids].astype(np.int64), int(max_len))
    ms = split.M[fids].astype(np.int64)
    mL = max(int(hs.max()), 1)
    mM = max(int(ms.max()), 1)
    scale = (1.0 / 127.0) if emb_table.dtype == np.int8 else 1.0

    h_emb_f = np.zeros((B, mL, 128), dtype=np.float32)
    h_emb_ok = np.zeros((B, mL), dtype=np.bool_)
    hi = np.zeros((B, mL), dtype=np.int64)
    hc = np.zeros((B, mL), dtype=np.int64)
    het = np.zeros((B, mL), dtype=np.int64)
    hes = np.zeros((B, mL), dtype=np.int64)
    valid = np.zeros((B, mL), dtype=np.bool_)

    h_emb_col = split.col("h_emb")
    h_item_col = split.col("h_item")
    h_cat_col = split.col("h_cat")
    h_et_col = split.col("h_et")
    h_es_col = split.col("h_es")

    for i, (f, l) in enumerate(zip(fids, hs)):
        l_i = int(l)
        if l_i <= 0:
            continue
        a = int(split.h_off[int(f)])
        b = a + l_i
        he_idx = np.asarray(h_emb_col[a:b][::-1], dtype=np.int64)
        hi[i, :l_i] = h_item_col[a:b][::-1]
        hc[i, :l_i] = h_cat_col[a:b][::-1]
        het[i, :l_i] = h_et_col[a:b][::-1]
        hes[i, :l_i] = h_es_col[a:b][::-1]
        valid[i, :l_i] = True
        ok_i = he_idx >= 0
        h_emb_ok[i, :l_i] = ok_i
        if ok_i.any():
            h_emb_f[i, :l_i][ok_i] = np.asarray(emb_table[he_idx[ok_i]], dtype=np.float32) * scale

    c_emb_f = np.zeros((B, mM, 128), dtype=np.float32)
    c_emb_ok = np.zeros((B, mM), dtype=np.bool_)
    ci = np.zeros((B, mM), dtype=np.int64)
    cc = np.zeros((B, mM), dtype=np.int64)
    cm = np.zeros((B, mM), dtype=np.bool_)

    c_emb_col = split.col("c_emb")
    c_item_col = split.col("c_item")
    c_cat_col = split.col("c_cat")

    for i, (f, m) in enumerate(zip(fids, ms)):
        m_i = int(m)
        if m_i <= 0:
            continue
        a = int(split.c_off[int(f)])
        b = a + m_i
        ce_idx = np.asarray(c_emb_col[a:b], dtype=np.int64)
        ci[i, :m_i] = c_item_col[a:b]
        cc[i, :m_i] = c_cat_col[a:b]
        cm[i, :m_i] = True
        ok_c = ce_idx >= 0
        c_emb_ok[i, :m_i] = ok_c
        if ok_c.any():
            c_emb_f[i, :m_i][ok_c] = np.asarray(emb_table[ce_idx[ok_c]], dtype=np.float32) * scale

    hb_list: List[Tuple[torch.Tensor, torch.Tensor]] = []
    cb_list: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if beh_router is not None and len(beh_router) > 0:
        q_per_store = getattr(beh_router, "q_per_store_np", None)
        for s_idx, store in enumerate(beh_router.stores):
            # Strictly beh_val_P (zero val/test graph leak!)
            tbl = store.get_table("beh_val_P")
            hb_np, hb_ok_np, _ = tbl.lookup(hi, valid)
            cb_np, cb_ok_np, _ = tbl.lookup(ci, cm)
            if q_per_store is not None:
                q_np = q_per_store[s_idx]["beh_val_P"]
                hb_np = np.ascontiguousarray(
                    (np.nan_to_num(hb_np, nan=0.0, posinf=0.0, neginf=0.0) @ q_np)
                    * hb_ok_np[..., None].astype(np.float32),
                    dtype=np.float32,
                )
                cb_np = np.ascontiguousarray(
                    (np.nan_to_num(cb_np, nan=0.0, posinf=0.0, neginf=0.0) @ q_np)
                    * cb_ok_np[..., None].astype(np.float32),
                    dtype=np.float32,
                )
            hb_list.append((torch.from_numpy(hb_np), torch.from_numpy(hb_ok_np)))
            cb_list.append((torch.from_numpy(cb_np), torch.from_numpy(cb_ok_np)))

    seq_b = {
        "h_emb": torch.from_numpy(h_emb_f),
        "h_emb_ok": torch.from_numpy(h_emb_ok),
        "h_item": torch.from_numpy(hi),
        "h_cat": torch.from_numpy(hc),
        "h_et": torch.from_numpy(het),
        "h_es": torch.from_numpy(hes),
        "valid": torch.from_numpy(valid),
        "seq_len": torch.from_numpy(hs),
        "hb_list": hb_list,
    }
    cand_b = {
        "c_emb": torch.from_numpy(c_emb_f),
        "c_emb_ok": torch.from_numpy(c_emb_ok),
        "c_cat": torch.from_numpy(cc),
        "cm": torch.from_numpy(cm),
        "cb_list": cb_list,
    }
    return seq_b, cand_b


@torch.no_grad()
def _score_split_zero_shot(
    model: HSTUStage1Pretrain,
    split: SplitStore,
    emb_table: np.ndarray,
    device: Union[str, torch.device],
    *,
    beh_router: Optional[MultiBehRouter] = None,
    max_feeds: int = 0,
    max_len: int = 256,
    disable_i14: bool = False,
    feed_subset: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Run zero-shot Stage-1 scoring on a split and collect score + embedding-stat arrays."""
    dev = torch.device(device)
    use_bf16 = dev.type == "cuda"
    model.eval()

    if feed_subset is not None:
        fids = np.asarray(feed_subset, dtype=np.int32)
    else:
        n_f = min(int(max_feeds), split.n) if max_feeds > 0 else split.n
        fids = np.arange(n_f, dtype=np.int32)

    n_f = len(fids)
    off = np.zeros(n_f + 1, dtype=np.int64)
    np.cumsum(split.M[fids].astype(np.int64), out=off[1:])
    n_rows = int(off[-1])

    s_h1 = np.zeros(n_rows, dtype=np.float32)
    s_mix = np.zeros(n_rows, dtype=np.float32)
    s_int = np.zeros(n_rows, dtype=np.float32)
    s_blend = np.zeros(n_rows, dtype=np.float32)
    z_logp_cat = np.zeros(n_rows, dtype=np.float32)
    s_raw_rec = np.zeros(n_rows, dtype=np.float32)
    n_m = len(model.beh_heads)
    s_beh_list = [np.zeros(n_rows, dtype=np.float32) for _ in range(n_m)]
    s_beh_ok_list = [np.zeros(n_rows, dtype=np.bool_) for _ in range(n_m)]

    emb_norm = np.zeros(n_f, dtype=np.float32)
    emb_mean = np.zeros(n_f, dtype=np.float32)
    emb_std = np.zeros(n_f, dtype=np.float32)
    emb_rp = np.zeros((n_f, 4), dtype=np.float32)

    # Deterministic fixed seed-0 unit random projection for embedding geometry PSI
    rng_rp = np.random.default_rng(0)
    rp_mat_np = rng_rp.standard_normal((4, model.d)).astype(np.float32)
    rp_mat_np /= np.maximum(np.linalg.norm(rp_mat_np, axis=1, keepdims=True), 1e-6)
    rp_mat = torch.from_numpy(rp_mat_np).to(dev)

    # Map local position inside `fids`
    fid_to_pos = {int(f): idx for idx, f in enumerate(fids.tolist())}
    batches = make_union_seq_batches(
        split.H[fids],
        max_tokens=24576,
        max_b=192,
        max_len=max_len,
        shuffle=False,
    )

    for b_local_idx in batches:
        fb = fids[b_local_idx]
        sb_cpu, cb_cpu = _fetch_eval_split_batch(
            split, emb_table, fb, beh_router=beh_router, max_len=max_len
        )
        sb = _move_to_device(sb_cpu, dev)
        cb = _move_to_device(cb_cpu, dev)

        valid = sb["valid"]
        seq_len = sb["seq_len"]
        cm = cb["cm"]
        B, M = cm.shape
        L = valid.shape[1]

        ctx_mgr = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16
            else torch.autocast("cpu", enabled=False)
        )
        with ctx_mgr:
            # Guard empty-history feeds (H == 0) cleanly for causal FA-2 by passing a dummy valid[:, 0]=True
            # and masking output via has_h = (seq_len > 0)!
            has_h = seq_len > 0
            valid_safe = valid.clone()
            if not bool(has_h.all().item()):
                valid_safe[~has_h, 0] = True
            seq_out, _ = model.encode_sequence(
                sb["h_emb"],
                sb["h_emb_ok"],
                sb["h_cat"],
                sb["h_et"],
                sb["h_es"],
                valid_safe,
                hb_list=sb["hb_list"],
                apply_beh_dropout=False,
                disable_i14=disable_i14,
            )
            _, k_cand = model.encode_item_keys(cb["c_emb"], cb["c_emb_ok"] & cm, cb["c_cat"])
            last_pos = (seq_len - 1).clamp(min=0)
            h_last = seq_out[torch.arange(B, device=dev), last_pos] * has_h.to(seq_out.dtype)[:, None]
            q_any, q_int, cat_logits, _, _, q_beh_list = model.project_queries(h_last)

        has_hf = has_h.float()[:, None]
        cmf = cm.float()
        s_any_t = torch.einsum("bmd,bhd->bmh", k_cand, q_any) * has_hf[:, :, None] * cmf[:, :, None]
        h1_t = s_any_t[..., 0]
        mix_t = (
            HORIZON_WEIGHTS[0] * s_any_t[..., 0]
            + HORIZON_WEIGHTS[1] * s_any_t[..., 1]
            + HORIZON_WEIGHTS[2] * s_any_t[..., 2]
            + HORIZON_WEIGHTS[3] * s_any_t[..., 3]
        )
        int_t = torch.einsum("bmd,bd->bm", k_cand, q_int) * has_hf * cmf
        blend_t = 0.5 * mix_t + 0.5 * int_t

        logp_all = F.log_softmax(cat_logits, dim=-1)
        logp_cat = logp_all.gather(1, cb["c_cat"].long().clamp(0, 63)) * has_hf * cmf
        cnt = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu_c = (logp_cat * cmf).sum(dim=1, keepdim=True) / cnt
        sd_c = (((logp_cat - mu_c) ** 2 * cmf).sum(dim=1, keepdim=True) / cnt + 1e-6).sqrt()
        z_cat_t = ((logp_cat - mu_c) / (sd_c + 1e-2)).clamp(-6.0, 6.0) * has_hf * cmf

        # Raw 128-d recency-weighted cosine baseline
        h_ok = valid & sb["h_emb_ok"]
        h_ok_f = h_ok.float()
        has_hok = (h_ok_f.sum(dim=1, keepdim=True) > 0).float()
        cn = F.normalize(cb["c_emb"].float(), dim=-1, eps=1e-6) * (cb["c_emb_ok"] & cm).float()[..., None]
        hn = F.normalize(sb["h_emb"].float(), dim=-1, eps=1e-6) * h_ok_f[..., None]
        raw_sim = torch.einsum("bmd,bld->bml", cn, hn)
        age = (last_pos[:, None] - torch.arange(L, device=dev)[None, :]).clamp(min=0).float()
        w_rec = (0.85 ** age) * h_ok_f
        raw_rec_t = (
            (raw_sim * w_rec[:, None, :]).sum(dim=2) / w_rec.sum(dim=1, keepdim=True).clamp(min=1.0)
        ) * has_hok * cmf

        # Behavioral head scores (strictly beh_val_P on model.beh_loss_manifolds)
        beh_scores_t: List[Tuple[Tensor, Tensor]] = []
        cb_list_dev = cb["cb_list"]
        for head_i, q_bm in enumerate(q_beh_list):
            m_i = model.beh_loss_manifolds[head_i] if head_i < len(model.beh_loss_manifolds) else head_i
            if m_i < len(cb_list_dev):
                cb_m, cb_ok_m = cb_list_dev[m_i]
                cb_ok_b = cb_ok_m.bool() & cm
                cb_u = F.normalize(cb_m.float(), dim=-1, eps=1e-6) * cb_ok_b.float()[..., None]
                sb_m = torch.einsum("bmd,bd->bm", cb_u, q_bm) * has_hf * cb_ok_b.float()
                beh_scores_t.append((sb_m, cb_ok_b))

        h_last_f = h_last.float()
        en_t = h_last_f.norm(dim=-1).cpu().numpy()
        em_t = h_last_f.mean(dim=-1).cpu().numpy()
        es_t = h_last_f.std(dim=-1, unbiased=False).cpu().numpy()
        erp_t = (h_last_f @ rp_mat.T).cpu().numpy()

        h1_np = h1_t.cpu().numpy()
        mix_np = mix_t.cpu().numpy()
        int_np = int_t.cpu().numpy()
        blend_np = blend_t.cpu().numpy()
        zcat_np = z_cat_t.cpu().numpy()
        raw_np = raw_rec_t.cpu().numpy()
        beh_nps = [(s_t.cpu().numpy(), ok_t.cpu().numpy()) for s_t, ok_t in beh_scores_t]

        for i, f in enumerate(fb.tolist()):
            p = fid_to_pos[f]
            a0, a1 = int(off[p]), int(off[p + 1])
            m = a1 - a0
            s_h1[a0:a1] = h1_np[i, :m]
            s_mix[a0:a1] = mix_np[i, :m]
            s_int[a0:a1] = int_np[i, :m]
            s_blend[a0:a1] = blend_np[i, :m]
            z_logp_cat[a0:a1] = zcat_np[i, :m]
            s_raw_rec[a0:a1] = raw_np[i, :m]
            for m_i, (sb_np, sok_np) in enumerate(beh_nps):
                s_beh_list[m_i][a0:a1] = sb_np[i, :m]
                s_beh_ok_list[m_i][a0:a1] = sok_np[i, :m]
            emb_norm[p] = en_t[i]
            emb_mean[p] = em_t[i]
            emb_std[p] = es_t[i]
            emb_rp[p] = erp_t[i]

    out: Dict[str, np.ndarray] = {
        "off": off,
        "fids": fids,
        "s_h1": s_h1,
        "s_mix": s_mix,
        "s_int": s_int,
        "s_blend": s_blend,
        "z_logp_cat": z_logp_cat,
        "s_raw_rec": s_raw_rec,
        "emb_norm": emb_norm,
        "emb_mean": emb_mean,
        "emb_std": emb_std,
        "emb_rp0": emb_rp[:, 0],
        "emb_rp1": emb_rp[:, 1],
        "emb_rp2": emb_rp[:, 2],
        "emb_rp3": emb_rp[:, 3],
    }
    for m_i in range(n_m):
        out[f"s_beh{m_i + 1}_valP"] = s_beh_list[m_i]
        out[f"s_beh{m_i + 1}_ok"] = s_beh_ok_list[m_i]
    return out


def build_train_seen_item_bitset(tr_split: SplitStore) -> np.ndarray:
    """Compact boolean bitset of train-seen item IDs (for train-cold val slice reporting ONLY)."""
    n_id = 1 << 27
    seen = np.zeros(n_id, dtype=bool)
    for col in ("h_item", "c_item"):
        if not tr_split.has_col(col):
            continue
        arr = tr_split.col(col)
        for i in range(0, len(arr), 40_000_000):
            ch = np.asarray(arr[i : i + 40_000_000])
            ch = ch[(ch > 0) & (ch < n_id)]
            seen[ch] = True
    return seen


@torch.no_grad()
def eval_gate0_val(
    model: HSTUStage1Pretrain,
    va_split: SplitStore,
    va_emb: np.ndarray,
    device: Union[str, torch.device],
    *,
    te_split: Optional[SplitStore] = None,
    te_emb: Optional[np.ndarray] = None,
    beh_router: Optional[MultiBehRouter] = None,
    train_seen_mask: Optional[np.ndarray] = None,
    max_feeds: int = 0,
    max_len: int = 256,
    epoch: int = 1,
) -> Dict[str, Any]:
    """Run full Gate-0 Zero-Shot ``val`` evaluation + ```` ``PSI(val -> test)`` drift gate."""
    t0 = time.time()
    n_f = min(int(max_feeds), va_split.n) if max_feeds > 0 else va_split.n
    clean_full = compute_clean_val_mask(va_split, te_split)
    clean_mask = clean_full[:n_f]

    val_pack = _score_split_zero_shot(
        model,
        va_split,
        va_emb,
        device,
        beh_router=beh_router,
        max_feeds=n_f,
        max_len=max_len,
        disable_i14=False,
    )
    off = val_pack["off"]
    n_rows = int(off[-1])
    y_all = np.asarray(va_split.col("c_target")[:n_rows], dtype=np.float64)
    c_item_all = np.asarray(va_split.col("c_item")[:n_rows], dtype=np.int64)

    s_h1 = val_pack["s_h1"]
    s_mix = val_pack["s_mix"]
    s_int = val_pack["s_int"]
    s_blend = val_pack["s_blend"]
    s_blend_cat = s_blend + 0.10 * val_pack["z_logp_cat"]
    s_raw_rec = val_pack["s_raw_rec"]

    n_beh_heads = len(model.beh_heads)
    beh_p_nd: Optional[float] = None
    if n_beh_heads > 0:
        beh_sum = np.zeros(n_rows, dtype=np.float32)
        beh_cnt = np.zeros(n_rows, dtype=np.float32)
        for m_i in range(n_beh_heads):
            k_s = f"s_beh{m_i + 1}_valP"
            k_ok = f"s_beh{m_i + 1}_ok"
            if k_s in val_pack and k_ok in val_pack:
                ok_f = val_pack[k_ok].astype(np.float32)
                beh_sum += val_pack[k_s] * ok_f
                beh_cnt += ok_f
        s_beh_avg = np.where(beh_cnt > 0.5, beh_sum / np.maximum(beh_cnt, 1.0), 0.0)
        s_with_beh_p = s_blend + 0.35 * s_beh_avg
        nd_with_beh_p = ndcg_per_feed(y_all, s_with_beh_p, off)
        beh_p_nd = float(nd_with_beh_p[clean_mask].mean())

    nd_h1 = ndcg_per_feed(y_all, s_h1, off)
    nd_mix = ndcg_per_feed(y_all, s_mix, off)
    nd_int = ndcg_per_feed(y_all, s_int, off)
    nd_blend = ndcg_per_feed(y_all, s_blend, off)
    nd_blend_cat = ndcg_per_feed(y_all, s_blend_cat, off)
    nd_raw_rec = ndcg_per_feed(y_all, s_raw_rec, off)

    best_ar_nd = max(
        float(nd_h1[clean_mask].mean()),
        float(nd_mix[clean_mask].mean()),
        float(nd_int[clean_mask].mean()),
        float(nd_blend[clean_mask].mean()),
    )

    # Cold-item metrics (train-cold candidate rows)
    if train_seen_mask is not None:
        valid_id = (c_item_all > 0) & (c_item_all < len(train_seen_mask))
        cold_row = valid_id & (~train_seen_mask[np.clip(c_item_all, 0, len(train_seen_mask) - 1)])
    else:
        cold_row = np.ones(n_rows, dtype=bool)

    has_cold_pos = np.zeros(n_f, dtype=bool)
    for f in range(n_f):
        a0, a1 = int(off[f]), int(off[f + 1])
        if clean_mask[f] and bool(((y_all[a0:a1] > 0.5) & cold_row[a0:a1]).any()):
            has_cold_pos[f] = True

    cold_nd_ar = float(nd_blend[has_cold_pos].mean()) if has_cold_pos.any() else float("nan")
    cold_nd_raw = float(nd_raw_rec[has_cold_pos].mean()) if has_cold_pos.any() else float("nan")
    cold_nd_lift_u = (
        (cold_nd_ar - cold_nd_raw) * 1e5
        if (math.isfinite(cold_nd_ar) and math.isfinite(cold_nd_raw))
        else float("nan")
    )

    clean_row = np.repeat(clean_mask, va_split.M[:n_f])
    auc_cold_int, n_auc_f = _per_feed_roc_auc(y_all, s_int, off, cold_row & clean_row)
    auc_cold_blend, _ = _per_feed_roc_auc(y_all, s_blend, off, cold_row & clean_row)
    auc_cold_raw, _ = _per_feed_roc_auc(y_all, s_raw_rec, off, cold_row & clean_row)
    auc_cold_best = max(auc_cold_int, auc_cold_blend)
    auc_cold_lift = auc_cold_best - auc_cold_raw

    # I-14 heavy-missing history slice (>= 25% h_emb == -1) ablation check
    heavy_miss_fids: List[int] = []
    h_emb_va = va_split.col("h_emb")
    for f in range(n_f):
        if not clean_mask[f]:
            continue
        hl = min(int(va_split.H[f]), max_len)
        if hl <= 0:
            continue
        a = int(va_split.h_off[f])
        miss_frac = float((np.asarray(h_emb_va[a : a + hl]) < 0).mean())
        if miss_frac >= 0.25:
            heavy_miss_fids.append(f)

    i14_lift_u: Optional[float] = None
    if heavy_miss_fids and model.hist_beh_bridge.n_manifolds > 0 and beh_router is not None:
        hm_arr = np.asarray(heavy_miss_fids, dtype=np.int32)
        abl_pack = _score_split_zero_shot(
            model,
            va_split,
            va_emb,
            device,
            beh_router=beh_router,
            max_len=max_len,
            disable_i14=True,
            feed_subset=hm_arr,
        )
        # Extract y strictly for hm_arr feeds
        y_hm_parts = [y_all[int(off[f]) : int(off[f + 1])] for f in hm_arr.tolist()]
        y_hm = np.concatenate(y_hm_parts) if y_hm_parts else np.empty(0, dtype=np.float64)
        nd_abl = ndcg_per_feed(y_hm, abl_pack["s_blend"], abl_pack["off"])
        nd_act = nd_blend[hm_arr]
        i14_lift_u = float((nd_act.mean() - nd_abl.mean()) * 1e5)

    #  Stage-1 PSI(val -> test) <= 0.020 + 3-way td0..td3 drift gate
    psi_report: Optional[Dict[str, Any]] = None
    if te_split is not None and te_emb is not None:
        te_n = min(int(max_feeds), te_split.n) if max_feeds > 0 else te_split.n
        test_pack = _score_split_zero_shot(
            model,
            te_split,
            te_emb,
            device,
            beh_router=beh_router,
            max_feeds=te_n,
            max_len=max_len,
            disable_i14=False,
        )
        content_row_keys = ("s_h1", "s_mix", "s_int", "s_blend", "z_logp_cat")
        feed_emb_keys = ("emb_norm", "emb_mean", "emb_std", "emb_rp0", "emb_rp1", "emb_rp2", "emb_rp3")
        beh_row_keys = tuple(f"s_beh{m_i + 1}_valP" for m_i in range(n_beh_heads))

        # Mask feed-level signals to H > 0 feeds, content rows to H > 0 rows, and behavioral
        # rows strictly to active warm rows (cb_ok & has_h) so natural d13-frozen beh_val_P
        # cold-coverage decay (71% val -> 61% test) never causes a false PSI abort!
        va_has_h = np.asarray(va_split.H[:n_f], dtype=np.int64) > 0
        va_has_h_row = np.repeat(va_has_h, va_split.M[:n_f])
        te_has_h = np.asarray(te_split.H[:te_n], dtype=np.int64) > 0
        te_has_h_row = np.repeat(te_has_h, te_split.M[:te_n])

        val_sig: Dict[str, np.ndarray] = {}
        test_sig: Dict[str, np.ndarray] = {}
        val_masks: Dict[str, np.ndarray] = {}
        test_masks: Dict[str, np.ndarray] = {}
        beh_ok_frac_val: Dict[str, float] = {}
        beh_ok_frac_test: Dict[str, float] = {}

        for k in content_row_keys:
            if k in val_pack and k in test_pack:
                val_sig[k] = val_pack[k]
                test_sig[k] = test_pack[k]
                val_masks[k] = va_has_h_row
                test_masks[k] = te_has_h_row

        for k in feed_emb_keys:
            if k in val_pack and k in test_pack:
                val_sig[k] = val_pack[k]
                test_sig[k] = test_pack[k]
                val_masks[k] = va_has_h
                test_masks[k] = te_has_h

        for m_i, k in enumerate(beh_row_keys):
            ok_k = f"s_beh{m_i + 1}_ok"
            if k in val_pack and k in test_pack and ok_k in val_pack and ok_k in test_pack:
                vm = np.asarray(val_pack[ok_k], dtype=bool) & va_has_h_row
                tm = np.asarray(test_pack[ok_k], dtype=bool) & te_has_h_row
                val_sig[k] = val_pack[k]
                test_sig[k] = test_pack[k]
                val_masks[k] = vm
                test_masks[k] = tm
                beh_ok_frac_val[f"beh{m_i + 1}"] = round(float(vm.mean()), 4) if len(vm) else 0.0
                beh_ok_frac_test[f"beh{m_i + 1}"] = round(float(tm.mean()), 4) if len(tm) else 0.0

        te_ts = np.asarray(te_split.col("ts")[:te_n], dtype=np.int64) if te_split.has_col("ts") else None
        te_row_fidx = np.repeat(np.arange(te_n, dtype=np.int64), te_split.M[:te_n])
        psi_report = eval_stage1_psi_gate(
            val_sig,
            test_sig,
            val_masks=val_masks,
            test_masks=test_masks,
            test_ts=te_ts,
            test_row_feed_idx=te_row_fidx,
            psi_limit=0.020,
            ep1_psi_limit=0.030,
        )
        psi_report["beh_ok_frac_val"] = beh_ok_frac_val
        psi_report["beh_ok_frac_test"] = beh_ok_frac_test

    g_ndcg = best_ar_nd >= 0.3650
    g_ep1_ndcg = best_ar_nd >= 0.3480
    g_cold_nd = (not math.isfinite(cold_nd_lift_u)) or (cold_nd_lift_u >= 150.0)
    g_cold_auc = (not math.isfinite(auc_cold_lift)) or (auc_cold_lift >= 0.020)
    g_i14 = (i14_lift_u is None) or (i14_lift_u >= 20.0)
    g_psi = (psi_report is None) or bool(psi_report["psi_pass"])
    g_ep1_psi = (psi_report is None) or bool(psi_report["ep1_psi_pass"])

    res: Dict[str, Any] = {
        "epoch": int(epoch),
        "n_clean": int(clean_mask.sum()),
        "ndcg_qany_h1": round(float(nd_h1[clean_mask].mean()), 5),
        "ndcg_qany_mix": round(float(nd_mix[clean_mask].mean()), 5),
        "ndcg_qint": round(float(nd_int[clean_mask].mean()), 5),
        "ndcg_blend": round(float(nd_blend[clean_mask].mean()), 5),
        "ndcg_blend_cat": round(float(nd_blend_cat[clean_mask].mean()), 5),
        "ndcg_with_beh_p": round(beh_p_nd, 5) if beh_p_nd is not None else None,
        "ndcg_raw_rec": round(float(nd_raw_rec[clean_mask].mean()), 5),
        "best_ar_ndcg": round(best_ar_nd, 5),
        "n_cold_pos_feeds": int(has_cold_pos.sum()),
        "cold_ndcg_ar": round(cold_nd_ar, 5) if math.isfinite(cold_nd_ar) else None,
        "cold_ndcg_raw_rec": round(cold_nd_raw, 5) if math.isfinite(cold_nd_raw) else None,
        "cold_ndcg_lift_u": round(cold_nd_lift_u, 1) if math.isfinite(cold_nd_lift_u) else None,
        "n_cold_auc_feeds": int(n_auc_f),
        "cold_auc_best": round(auc_cold_best, 5) if math.isfinite(auc_cold_best) else None,
        "cold_auc_raw_rec": round(auc_cold_raw, 5) if math.isfinite(auc_cold_raw) else None,
        "cold_auc_lift": round(auc_cold_lift, 5) if math.isfinite(auc_cold_lift) else None,
        "n_heavy_miss_feeds": len(heavy_miss_fids),
        "i14_missing_ndcg_lift_u": round(i14_lift_u, 1) if i14_lift_u is not None else None,
        "psi_gate": psi_report,
        "ep1_floor_pass": bool(g_ep1_ndcg and g_ep1_psi),
        "gate0_pass": bool(g_ndcg and g_cold_nd and g_cold_auc and g_i14 and g_psi),
        "elapsed_s": round(time.time() - t0, 1),
    }

    psi_s = (
        f"max_PSI={psi_report['max_psi']:.5f} ({psi_report['worst_metric']}, <=0.020: {'OK' if g_psi else 'MISS'})"
        if psi_report is not None
        else "PSI=skipped"
    )
    beh_p_str = f" +behP={res['ndcg_with_beh_p']:.5f}" if res["ndcg_with_beh_p"] is not None else ""
    print(
        f"=== [GATE-0 EP {epoch} | {'PASS' if res['gate0_pass'] else 'HOLD'}] ({res['elapsed_s']}s, n_clean={res['n_clean']}) ===\n"
        f"    NDCG: h1={res['ndcg_qany_h1']:.5f} mix={res['ndcg_qany_mix']:.5f} int={res['ndcg_qint']:.5f} "
        f"blend={res['ndcg_blend']:.5f} +cat={res['ndcg_blend_cat']:.5f}{beh_p_str} "
        f"| raw_rec={res['ndcg_raw_rec']:.5f} (best_ar={res['best_ar_ndcg']:.5f}, gate>=0.3650)\n"
        f"    COLD: lift={res['cold_ndcg_lift_u']}u (gate>=+150u) | AUC_lift={res['cold_auc_lift']} (gate>=+0.020)\n"
        f"    I-14: heavy_miss_feeds={res['n_heavy_miss_feeds']} lift={res['i14_missing_ndcg_lift_u']}u (gate>=+20u)\n"
        f"    DRIFT: {psi_s}",
        flush=True,
    )
    return res


# ==============================================================================
# 6. STAGE-1 OPTIMIZER
# ==============================================================================
def build_stage1_optimizer(
    model: HSTUStage1Pretrain,
    *,
    lr: float = 1e-3,
    wd: float = 0.02,
    betas: Tuple[float, float] = (0.9, 0.95),
    use_cuda: bool = False,
) -> torch.optim.AdamW:
    """Build Stage-1 AdamW explicitly excluding ``log_scale``, ``log_tau_*``, norms, biases,
    embeddings, and ``ProjMiss.miss`` from weight decay (```` blocker #4).
    """
    dec_p: List[nn.Parameter] = []
    nodec_p: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        low = name.lower()
        no_wd = (
            p.ndim < 2
            or "emb" in low
            or "norm" in low
            or "bias" in low
            or "log_scale" in low
            or "log_tau" in low
            or "raw_tau" in low
            or low.endswith(".miss")
            or low == "miss"
        )
        if no_wd:
            nodec_p.append(p)
        else:
            dec_p.append(p)

    groups = []
    if dec_p:
        groups.append({"params": dec_p, "weight_decay": float(wd), "group_name": "decay"})
    if nodec_p:
        groups.append({"params": nodec_p, "weight_decay": 0.0, "group_name": "no_decay"})
    return torch.optim.AdamW(groups, lr=float(lr), betas=betas, fused=bool(use_cuda))


# ==============================================================================
# 7. DDP TRAINING LOOP (`torchrun --nproc_per_node=4 hstu/pretrain_hstu_512.py`)
# ==============================================================================
def _setup_ddp() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")
            return rank, world, local_rank, torch.device("cuda", local_rank)
        dist.init_process_group(backend="gloo")
        return rank, world, local_rank, torch.device("cpu")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def run_pretrain(args: argparse.Namespace) -> None:
    rank, world, local_rank, device = _setup_ddp()
    is_main = rank == 0
    t0 = time.time()

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world > 1:
        dist.barrier()

    # Load splits read-only; wrap strictly in HistoryOnlySplitGuard for training corpus!
    tr_raw = SplitStore(args.cache_dir, args.raw_dir, "train")
    splits_for_corpus: List[Tuple[int, Any]] = [(0, HistoryOnlySplitGuard(tr_raw))]
    va_raw: Optional[SplitStore] = None
    te_raw: Optional[SplitStore] = None
    if (Path(args.cache_dir) / "val").is_dir():
        va_raw = SplitStore(args.cache_dir, args.raw_dir, "val")
        if args.include_val_test:
            splits_for_corpus.append((1, HistoryOnlySplitGuard(va_raw)))
    if (Path(args.cache_dir) / "test").is_dir():
        te_raw = SplitStore(args.cache_dir, args.raw_dir, "test")
        if args.include_val_test:
            splits_for_corpus.append((2, HistoryOnlySplitGuard(te_raw)))

    corpus = build_union_earliest_corpus(
        splits_for_corpus,
        min_h=args.min_h,
        max_users=args.max_users,
    )
    if is_main:
        print(f"[Stage-1 Corpus world={world}] {json.dumps(corpus.info)}", flush=True)

    beh_cfgs: List[BehManifoldConfig] = []
    if args.beh1_dir and Path(args.beh1_dir).is_dir():
        beh_cfgs.append(
            BehManifoldConfig(
                name="beh1",
                dir_path=args.beh1_dir,
                dim=64,
                required_gamma=1.5 if args.require_beh1_gamma else None,
                use_fast_lut=True,
                use_gpu_store=False,
            )
        )
    if args.beh2_dir and Path(args.beh2_dir).is_dir():
        beh_cfgs.append(
            BehManifoldConfig(
                name="beh2",
                dir_path=args.beh2_dir,
                dim=128,
                required_gamma=None,
                use_fast_lut=True,
                use_gpu_store=False,
            )
        )
    beh_router: Any = MultiBehRouter(beh_cfgs) if beh_cfgs else None
    proc_npz = str(getattr(args, "procrustes_npz", "") or "").strip()
    if args.beh_w > 0.0 and not proc_npz:
        raise ValueError(
            "[STAGE-1 GUARD ] --beh-w > 0 requires --procrustes-npz (raw SVD bases are unaligned across regimes!)."
        )
    if proc_npz and beh_router is not None and len(beh_router) > 0:
        from seq_tab_models.tabm.procrustes_beh import ProcrustesBehRouter
        beh_router = ProcrustesBehRouter(beh_router, proc_npz)
    beh_dims = tuple(bm.dim for bm in beh_cfgs)
    beh_loss_m = tuple(
        int(x.strip())
        for x in str(getattr(args, "beh_loss_manifolds", "0") or "").split(",")
        if x.strip()
    )

    store_map = {sid: sp for sid, sp in splits_for_corpus}
    union_store = UnionHistoryStore(
        store_map,
        corpus,
        beh_router=beh_router,
        ram_emb=bool(args.ram_emb),
    )

    model = HSTUStage1Pretrain(
        d=args.d,
        heads=args.heads,
        n_layers=args.layers,
        ff_dim=args.ff_dim,
        drop=args.drop,
        beh_dims=beh_dims,
        i14_mode=args.i14_mode,
        use_bf16_sdpa=(device.type == "cuda"),
        use_raw_beh_heads=(args.beh_w > 0.0),
        beh_loss_manifolds=beh_loss_m if args.beh_w > 0.0 else (),
        split_qkv=bool(args.split_qkv),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    if is_main:
        print(
            f"[Stage-1 Model] HSTUStage1Pretrain d={args.d} h={args.heads} L={args.layers} "
            f"ff={args.ff_dim} beh_dims={beh_dims} beh_w={args.beh_w:.2f} raw_beh_heads={args.beh_w > 0.0} "
            f"params={n_params:,} device={device}",
            flush=True,
        )

    ddp_model: nn.Module = (
        nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
        if world > 1
        else model
    )

    opt = build_stage1_optimizer(
        model,
        lr=args.lr,
        wd=args.wd,
        betas=(0.9, 0.95),
        use_cuda=(device.type == "cuda"),
    )

    batches_ep0 = make_union_seq_batches(
        corpus.H_lens,
        max_tokens=args.max_tokens,
        max_b=args.max_b,
        max_len=args.max_len,
        shuffle=True,
        seed=args.seed,
        world_size=world,
        rank=rank,
    )
    spe = max(len(batches_ep0), 1)
    total_steps = int(args.stop_step) if args.stop_step > 0 else max(int(round(spe * args.epochs)), 1)
    warm = min(int(args.warm), max(total_steps // 10, 1))

    def _lr_mult(s: int) -> float:
        if s < warm:
            return float(s + 1) / float(max(warm, 1))
        prog = min(1.0, float(s - warm) / float(max(total_steps - warm, 1)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    ckpt_best = out_dir / "stage1_hstu512_l8.pt"
    ckpt_last = out_dir / "stage1_hstu512_l8_last.pt"
    ckpt_resume = out_dir / "stage1_hstu512_l8_resume.pt"
    log_path = out_dir / "stage1_hstu512_l8_log.json"

    step = 0
    ep0 = 0
    best_ndcg = -1.0
    history_log: List[Dict[str, Any]] = []

    if args.resume and ckpt_resume.is_file():
        ck = torch.load(ckpt_resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        ep0 = int(ck["ep"])
        best_ndcg = float(ck.get("best_ndcg", -1.0))
        history_log = list(ck.get("log", []))
        if is_main:
            print(f"[Resume] Loaded {ckpt_resume} at ep={ep0} step={step}/{total_steps}", flush=True)

    train_seen = build_train_seen_item_bitset(tr_raw) if (is_main and args.eval_cold_mask) else None
    va_emb = union_store.emb_table.get(1) if 1 in union_store.emb_table else (np.ascontiguousarray(va_raw.emb()) if (is_main and va_raw is not None) else None)
    te_emb = union_store.emb_table.get(2) if 2 in union_store.emb_table else (np.ascontiguousarray(te_raw.emb()) if (is_main and te_raw is not None) else None)

    use_bf16 = device.type == "cuda"
    if use_bf16:
        torch.cuda.reset_peak_memory_stats(device)

    n_epochs_ceil = math.ceil(args.epochs)
    for ep in range(ep0, n_epochs_ceil):
        if step >= total_steps:
            break
        batches = (
            batches_ep0
            if ep == 0
            else make_union_seq_batches(
                corpus.H_lens,
                max_tokens=args.max_tokens,
                max_b=args.max_b,
                max_len=args.max_len,
                shuffle=True,
                seed=args.seed + ep * 131,
                world_size=world,
                rank=rank,
            )
        )
        dl = _ThreadedPrefetchLoader(
            union_store,
            batches,
            max_len=args.max_len,
            workers=args.workers,
            prefetch=max(args.workers * 2, 4),
            pin_memory=use_bf16,
        )

        ddp_model.train()
        r_loss = r_any = r_int = r_aux = r_beh = 0.0
        r_n = 0
        t_log = time.time()

        for b_cpu in dl:
            if step >= total_steps:
                break
            b = _move_to_device(b_cpu, device)
            lr_now = args.lr * _lr_mult(step)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            ctx_mgr = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else torch.autocast("cpu", enabled=False)
            )
            with ctx_mgr:
                # Invoke ddp_model.module via a clean forward wrapper or direct DDP forward
                if world > 1:
                    loss, st = _ddp_stage1_loss(ddp_model, model, b, args)
                else:
                    loss, st = stage1_step_loss(
                        model,
                        b,
                        n_neg_local=args.n_neg,
                        max_queries=args.max_queries,
                        intent_w=args.intent_w,
                        aux_w=args.aux_w,
                        beh_w=args.beh_w,
                        hard_cat_weight=args.hard_cat_w,
                    )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

            r_loss += st["loss"]
            r_any += st["l_any"]
            r_int += st["l_int"]
            r_aux += st["l_aux"]
            r_beh += st["l_beh"]
            r_n += 1
            step += 1

            if is_main and (step % args.log_every == 0 or step == total_steps):
                dt = time.time() - t_log
                vram = torch.cuda.max_memory_allocated(device) / (1024**3) if use_bf16 else 0.0
                print(
                    f"ep {ep + 1}/{n_epochs_ceil} step {step}/{total_steps} | "
                    f"loss={r_loss / max(r_n, 1):.4f} (any={r_any / max(r_n, 1):.4f} "
                    f"int={r_int / max(r_n, 1):.4f} aux={r_aux / max(r_n, 1):.4f} beh={r_beh / max(r_n, 1):.4f}) | "
                    f"tau={st['tau_any']:.4f}/{st['tau_int']:.4f} | lr={lr_now:.2e} | "
                    f"{1000.0 * dt / max(r_n, 1):.1f}ms/step | vram={vram:.1f}GB | {time.time() - t0:.0f}s",
                    flush=True,
                )
                r_loss = r_any = r_int = r_aux = r_beh = 0.0
                r_n = 0
                t_log = time.time()

        # Rank-0 Gate-0 zero-shot val + PSI(val -> test) eval & atomic checkpointing
        stop_early = 0
        if is_main:
            g0: Optional[Dict[str, Any]] = None
            if va_raw is not None and va_emb is not None:
                g0 = eval_gate0_val(
                    model,
                    va_raw,
                    va_emb,
                    device,
                    te_split=te_raw,
                    te_emb=te_emb,
                    beh_router=beh_router,
                    train_seen_mask=train_seen,
                    max_feeds=args.val_max_feeds,
                    max_len=args.max_len,
                    epoch=ep + 1,
                )
                g0["step"] = step
                history_log.append(g0)

            ck_obj = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "args": vars(args),
                "beh_dims": list(beh_dims),
                "corpus_info": corpus.info,
                "step": step,
                "epoch": ep + 1,
                "gate0": g0,
            }
            _atomic_torch_save(ckpt_last, ck_obj)
            cur_nd = float(g0["best_ar_ndcg"]) if g0 is not None else 0.0
            if g0 is None or cur_nd >= best_ndcg:
                best_ndcg = cur_nd
                _atomic_torch_save(ckpt_best, ck_obj)
                print(f"[Saved BEST] {ckpt_best} (ep={ep + 1}, best_ar_ndcg={best_ndcg:.5f})", flush=True)

            _atomic_torch_save(
                ckpt_resume,
                {
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "opt": opt.state_dict(),
                    "step": step,
                    "ep": ep + 1,
                    "best_ndcg": best_ndcg,
                    "log": history_log,
                },
            )
            _atomic_write_json(log_path, {"args": vars(args), "corpus_info": corpus.info, "epochs": history_log})

            if args.fail_fast_ep1 and ep == 0 and g0 is not None and (not g0["ep1_floor_pass"]):
                print(
                    "!!! [FAST-FAIL EP-1 TRIGGERED] Missed Ep-1 NDCG>=0.3480 or PSI<=0.030 floor! Stopping early. !!!",
                    flush=True,
                )
                stop_early = 1

        if world > 1:
            flag_t = torch.tensor([stop_early], dtype=torch.int64, device=device)
            dist.broadcast(flag_t, src=0)
            stop_early = int(flag_t.item())
            dist.barrier()
        if stop_early:
            break

    if is_main and ckpt_resume.is_file():
        ckpt_resume.unlink()
    if beh_router is not None:
        beh_router.close()
    tr_raw.close()
    if va_raw is not None:
        va_raw.close()
    if te_raw is not None:
        te_raw.close()
    if world > 1:
        dist.destroy_process_group()
    if is_main:
        print(f"[DONE Stage-1] elapsed={time.time() - t0:.1f}s best_ckpt={ckpt_best}", flush=True)


def _ddp_stage1_loss(
    ddp_model: nn.Module,
    raw_model: HSTUStage1Pretrain,
    batch: Mapping[str, Any],
    args: argparse.Namespace,
) -> Tuple[Tensor, Dict[str, float]]:
    """Run DDP-synchronized forward pass + full Stage-1 loss so DDP buckets synchronize cleanly."""
    return stage1_step_loss_ddp(
        ddp_model,
        raw_model,
        batch,
        n_neg_local=args.n_neg,
        max_queries=args.max_queries,
        intent_w=args.intent_w,
        aux_w=args.aux_w,
        beh_w=args.beh_w,
        hard_cat_weight=args.hard_cat_w,
    )


def _hstu_stage1_forward(
    self: HSTUStage1Pretrain,
    h_emb: Tensor,
    h_emb_ok: Tensor,
    h_cat: Tensor,
    h_et: Tensor,
    h_es: Tensor,
    valid: Tensor,
    hb_list: Optional[Sequence[Optional[Tuple[Tensor, Tensor]]]] = None,
) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, List[Tensor]]:
    seq_out, k_items = self.encode_sequence(
        h_emb, h_emb_ok, h_cat, h_et, h_es, valid, hb_list=hb_list, apply_beh_dropout=True
    )
    q_any, q_int, cat_logits, et_logits, es_logits, q_beh = self.project_queries(seq_out)
    return seq_out, k_items, q_any, q_int, cat_logits, et_logits, es_logits, q_beh


HSTUStage1Pretrain.forward = _hstu_stage1_forward  # type: ignore[method-assign]


def stage1_step_loss_ddp(
    ddp_model: nn.Module,
    raw_model: HSTUStage1Pretrain,
    batch: Mapping[str, Any],
    *,
    n_neg_local: int = 4096,
    max_queries: int = 32768,
    intent_w: float = 0.50,
    aux_w: float = 0.15,
    beh_w: float = 0.0,
    hard_cat_weight: float = 0.50,
) -> Tuple[Tensor, Dict[str, float]]:
    """Compute Stage-1 loss via ``ddp_model(...)`` so DDP gradient all-reduce hooks execute."""
    h_emb = batch["h_emb"]
    h_emb_ok = batch["h_emb_ok"].bool()
    h_item = batch["h_item"].long()
    h_cat = batch["h_cat"].long()
    h_et = batch["h_et"].long()
    h_es = batch["h_es"].long()
    valid = batch["valid"].bool()
    seq_uid = batch["eff_uid"].long()
    raw_hb_list: Sequence[Optional[Tuple[Tensor, Tensor]]] = batch.get("hb_list") or ()

    B, L = valid.shape
    dev = valid.device
    if B > 0 and L > 0:
        if not bool(valid[:, 0].all().item()):
            raise ValueError("[STAGE-1 FA-2 GUARD] Empty sequence (valid[:, 0] == False) in batch!")
        if L > 1 and not bool((valid.int().diff(dim=1) <= 0).all().item()):
            raise ValueError("[STAGE-1 FA-2 GUARD] Non-contiguous right-padding violates causal attention!")

    seq_out, k_items, q_any, q_int, cat_logits, et_logits, es_logits, q_beh_list = ddp_model(
        h_emb, h_emb_ok, h_cat, h_et, h_es, valid, raw_hb_list
    )

    ddp_zero_anchor = (
        0.0
        * (
            q_any.sum()
            + q_int.sum()
            + cat_logits.sum()
            + et_logits.sum()
            + es_logits.sum()
            + k_items.sum()
            + raw_model.log_tau_any.float().sum()
            + raw_model.log_tau_int.float().sum()
        )
    )
    for qb in q_beh_list:
        ddp_zero_anchor = ddp_zero_anchor + 0.0 * qb.sum()

    cand_mask = valid & h_emb_ok & (h_item > 0)
    flat_idx = cand_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    n_avail = int(flat_idx.numel())
    if n_avail > 0:
        sel = flat_idx[torch.randperm(n_avail, device=dev)[:n_neg_local]] if n_avail > n_neg_local else flat_idx
        local_k = k_items.reshape(-1, raw_model.d)[sel]
        local_item = h_item.reshape(-1)[sel]
        local_cat = h_cat.reshape(-1)[sel]
        local_uid = seq_uid[:, None].expand(B, L).reshape(-1)[sel]
    else:
        local_k = torch.zeros((0, raw_model.d), dtype=torch.float32, device=dev)
        local_item = torch.zeros((0,), dtype=torch.long, device=dev)
        local_cat = torch.zeros((0,), dtype=torch.long, device=dev)
        local_uid = torch.zeros((0,), dtype=torch.long, device=dev)

    bank_k, bank_item, bank_cat, bank_uid = _gather_ddp_negative_bank(
        local_k, local_item, local_cat, local_uid, n_neg_local=n_neg_local
    )
    has_bank = int((bank_item > 0).sum().item()) >= 4
    first_occ = compute_first_occurrence(h_item)

    et_w_lut = torch.tensor(ET_LOSS_WEIGHTS, dtype=torch.float32, device=dev)
    hi_et_lut = torch.zeros(16, dtype=torch.bool, device=dev)
    for e_code in HIGH_INTENT_ETS:
        hi_et_lut[e_code] = True

    q_any_list, kp_any_list, qb_any_list, qc_any_list, qw_any_list = [], [], [], [], []
    q_int_list, kp_int_list, qb_int_list, qc_int_list, qw_int_list = [], [], [], [], []

    for h_i, (delta, hw) in enumerate(zip(HORIZONS, HORIZON_WEIGHTS)):
        if L <= delta:
            continue
        m_nov = compute_novel_target_mask(h_item, valid, delta=delta, emb_ok=h_emb_ok, first_occ=first_occ)
        if not bool(m_nov.any()):
            continue
        b_idx, t_idx = m_nov.nonzero(as_tuple=True)
        j_idx = t_idx + delta
        tgt_et = h_et[b_idx, j_idx].clamp(0, 15)
        tgt_cat = h_cat[b_idx, j_idx].clamp(0, 63)
        w_pos = et_w_lut[tgt_et] * float(hw)

        q_any_list.append(q_any[b_idx, t_idx, h_i])
        kp_any_list.append(k_items[b_idx, j_idx])
        qb_any_list.append(b_idx)
        qc_any_list.append(tgt_cat)
        qw_any_list.append(w_pos)

        m_hi = hi_et_lut[tgt_et]
        if bool(m_hi.any()):
            q_int_list.append(q_int[b_idx[m_hi], t_idx[m_hi]])
            kp_int_list.append(k_items[b_idx[m_hi], j_idx[m_hi]])
            qb_int_list.append(b_idx[m_hi])
            qc_int_list.append(tgt_cat[m_hi])
            qw_int_list.append(torch.full((int(m_hi.sum().item()),), float(hw), device=dev))

    def _cat_and_cap(ql, kpl, qbl, qcl, qwl, cap):
        if not ql:
            return None
        qv = torch.cat(ql, dim=0)
        kp = torch.cat(kpl, dim=0)
        qb = torch.cat(qbl, dim=0)
        qc = torch.cat(qcl, dim=0)
        qw = torch.cat(qwl, dim=0)
        if cap > 0 and qv.shape[0] > cap:
            perm = torch.randperm(qv.shape[0], device=dev)[:cap]
            qv, kp, qb, qc, qw = qv[perm], kp[perm], qb[perm], qc[perm], qw[perm]
        return qv, kp, qb, qc, qw

    any_pack = _cat_and_cap(q_any_list, kp_any_list, qb_any_list, qc_any_list, qw_any_list, max_queries)
    int_pack = _cat_and_cap(
        q_int_list,
        kp_int_list,
        qb_int_list,
        qc_int_list,
        qw_int_list,
        max(max_queries // 2, 2048) if max_queries > 0 else 0,
    )

    bad_neg = build_negative_collision_mask(h_item, seq_uid, bank_item, bank_uid) if has_bank else None
    if has_bank and any_pack is not None and bad_neg is not None:
        l_any, l_any_all, l_any_cat = compute_dual_infonce_chunked(
            *any_pack, bank_k, bank_cat, bad_neg, raw_model.tau_any(), hard_cat_weight=hard_cat_weight
        )
        n_q = float(any_pack[0].shape[0])
    else:
        l_any = seq_out.new_zeros((), dtype=torch.float32)
        l_any_all = l_any_cat = 0.0
        n_q = 0.0

    if has_bank and int_pack is not None and bad_neg is not None:
        l_int, _, _ = compute_dual_infonce_chunked(
            *int_pack, bank_k, bank_cat, bad_neg, raw_model.tau_int(), hard_cat_weight=hard_cat_weight
        )
        n_qi = float(int_pack[0].shape[0])
    else:
        l_int = seq_out.new_zeros((), dtype=torch.float32)
        n_qi = 0.0

    aux_loss = seq_out.new_zeros((), dtype=torch.float32)
    n_aux = 0
    if L > 1:
        m_aux = compute_novel_target_mask(h_item, valid, delta=1, emb_ok=None, first_occ=first_occ)
        if bool(m_aux.any()):
            ab, at = m_aux.nonzero(as_tuple=True)
            aj = at + 1
            n_aux = int(ab.numel())
            l_cat = F.cross_entropy(cat_logits[ab, at], h_cat[ab, aj].clamp(0, 63))
            l_et = F.cross_entropy(et_logits[ab, at], h_et[ab, aj].clamp(0, 15))
            l_es = F.cross_entropy(es_logits[ab, at], h_es[ab, aj].clamp(0, 31))
            aux_loss = 0.50 * l_cat + 0.30 * l_et + 0.20 * l_es

    beh_losses: List[Tensor] = []
    n_beh_q = 0
    if beh_w > 0.0 and q_beh_list and raw_hb_list:
        for head_i, q_bm in enumerate(q_beh_list):
            m_i = raw_model.beh_loss_manifolds[head_i] if head_i < len(raw_model.beh_loss_manifolds) else head_i
            if m_i >= len(raw_hb_list) or raw_hb_list[m_i] is None:
                continue
            raw_hb_m, raw_hb_ok_m = raw_hb_list[m_i]  # type: ignore[misc]
            l_bm, n_q_m = compute_beh_next_step_loss(
                q_bm,
                raw_hb_m,
                raw_hb_ok_m,
                h_item,
                valid,
                seq_uid,
                first_occ,
                n_neg=n_neg_local,
                max_queries=max(max_queries // 2, 4096) if max_queries > 0 else 0,
            )
            if n_q_m > 0:
                beh_losses.append(l_bm)
                n_beh_q += n_q_m

    beh_loss = sum(beh_losses) / float(len(beh_losses)) if beh_losses else seq_out.new_zeros((), dtype=torch.float32)
    loss = l_any + float(intent_w) * l_int + float(aux_w) * aux_loss + float(beh_w) * beh_loss + ddp_zero_anchor
    stats = {
        "loss": float(loss.detach().item()),
        "l_any": float(l_any.detach().item()),
        "l_any_all": float(l_any_all),
        "l_any_cat": float(l_any_cat),
        "l_int": float(l_int.detach().item()),
        "l_aux": float(aux_loss.detach().item()),
        "l_beh": float(beh_loss.detach().item()),
        "tau_any": float(raw_model.tau_any().detach().item()),
        "tau_int": float(raw_model.tau_int().detach().item()),
        "n_q": n_q,
        "n_qi": n_qi,
        "n_aux": float(n_aux),
        "n_beh_q": float(n_beh_q),
        "n_bank": float(bank_k.shape[0]),
    }
    return loss, stats


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-1 DDP HSTU-Joint (d=512, L=8) Pretrainer")
    p.add_argument("--cache-dir", default="/workspace/avito/cache")
    p.add_argument("--raw-dir", default="/workspace/avito/raw")
    p.add_argument("--beh1-dir", default="/dev/shm/cache_beh64_v2")
    p.add_argument("--beh2-dir", default="/dev/shm/cache_beh_sppmi_w8_128d")
    p.add_argument("--procrustes-npz", default="", help="Optional Procrustes O(d) alignment .npz for Stage-1 v3")
    p.add_argument("--beh-loss-manifolds", default="0", help="Comma-separated manifold indices for L_beh when --beh-w > 0")
    p.add_argument("--require-beh1-gamma", type=int, default=1)
    p.add_argument("--out-dir", default="/workspace/seq_tab_models/runs/stage1_hstu512_l8")
    p.add_argument("--include-val-test", type=int, default=1)
    p.add_argument("--ram-emb", type=int, default=1)
    p.add_argument("--d", type=int, default=512)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--ff-dim", type=int, default=1024)
    p.add_argument("--drop", type=float, default=0.05)
    p.add_argument("--i14-mode", default="miss_only", choices=("miss_only", "gated_all"))
    p.add_argument("--split-qkv", type=int, default=0)
    p.add_argument("--min-h", type=int, default=2)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--max-tokens", type=int, default=65536)
    p.add_argument("--max-b", type=int, default=512)
    p.add_argument("--max-users", type=int, default=0)
    p.add_argument("--epochs", type=float, default=10.0)
    p.add_argument("--stop-step", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.02)
    p.add_argument("--warm", type=int, default=500)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--n-neg", type=int, default=4096)
    p.add_argument("--max-queries", type=int, default=32768)
    p.add_argument("--intent-w", type=float, default=0.50)
    p.add_argument("--aux-w", type=float, default=0.15)
    p.add_argument("--beh-w", type=float, default=0.0)
    p.add_argument("--hard-cat-w", type=float, default=0.50)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=6000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--val-max-feeds", type=int, default=0)
    p.add_argument("--eval-cold-mask", type=int, default=1)
    p.add_argument("--fail-fast-ep1", type=int, default=1)
    p.add_argument("--resume", type=int, default=1)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    run_pretrain(args)


if __name__ == "__main__":
    main()
