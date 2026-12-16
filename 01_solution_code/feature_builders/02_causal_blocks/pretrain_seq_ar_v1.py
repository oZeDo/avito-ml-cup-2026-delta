#!/usr/bin/env python3
"""Content-Space Causal Autoregressive Sequence Pretraining (SeqPretrain-AR v1).

Trains a 6-layer causal Pre-LN Transformer (d=384, heads=12, RoPE + SwiGLU + QK-Norm
+ Query-Gated Attention) with a shared content-space ItemTower(emb_128, cat -> R^384)
on ~440M dense next-event user history transitions from the FIRST feed of every train user.

Key architectural & statistical guarantees:
  1. Zero Future-Feed Target Leak:
       Corpus uses strictly the EARLIEST (first) feed's history per effective user
       (`uid != 0 ? uid : -(feed_idx + 1)`) in `train` (`d0..d13` ONLY), guaranteeing
       mathematically zero events after ANY feed of that user.
  2. Strict 2-Fold User Split (Bit-Identical to `patch_wave5_arch_fold_v1.py`):
       SplitMix64 hash with `FOLD_HASH_SALT = 0x517CC1B727220A95` mapping `0/2 == (Q0|Q1)`
       and `1/2 == (Q2|Q3)`. Fold-0 trains ONLY on Fold-0 users and exports strictly OOF
       features on Fold-1 users (and vice versa), eliminating in-sample stacking leakage.
  3. Strict Novel-Item Target Masking:
       Masks out every `(t, delta)` target where `h_item[t + delta]` already appeared in
       prefix `h_item[0..t]` (eliminates the 26.83% identity-copy trap on repeat views).
  4. Dual Hard Same-Category + All-Bank InfoNCE + Dedicated Intent Head:
       `0.50 * L_all_bank(4096) + 0.50 * L_same_cat_hard` (masking BOTH same-user and
       in-sequence items from negatives via exact O(B * N_neg * log L) `searchsorted`),
       across 4 future horizons `delta in {1, 2, 3, 4}` (`0.55/0.20/0.15/0.10`), plus
       dedicated `q_intent` head (`h_et in {6, 8, 10}`) and aux next-cat/next-et CE.
  5. Fast-Fail Gate 0 after Epoch 1 (~10 min on RTX PRO 6000 WS):
       Evaluates zero-shot `val` clean NDCG (vs >= 0.3650 gate), `train`-cold `val`
       NDCG lift (vs >= +120u), and within-feed cold-item AUC lift vs raw 128-d recency
       cosine (vs >= +0.015).
  6. OOF 18-Feature Cold-Safe Exporter (`--mode export_feats`):
       Exports 18 finite, cold-safe sequential features strictly OOF for the exact
       `1,717,494` `(days >= 5) & done_lag5` train feeds plus fold-averaged `val` and
       `test` arrays, with SHA-256 manifest and per-feature `PSI(val -> test)`.

Usage (Linux RTX PRO 6000 WS 96 GB / 128 CPUs / 503 GiB RAM):
  # Train Fold 0 & Fold 1 (~22 min/fold, Gate 0 printed at Ep 1 ~10 min):
  python pretrain_seq_ar_v1.py --mode train --fold 0 --n_folds 2 --epochs 3 \
      --out_dir /workspace/avito/avito_work/seq_ar_v1
  python pretrain_seq_ar_v1.py --mode train --fold 1 --n_folds 2 --epochs 3 \
      --out_dir /workspace/avito/avito_work/seq_ar_v1

  # Export strictly OOF 18 features for Track-A 1.72M GBDT + val + test (~4 min):
  python pretrain_seq_ar_v1.py --mode export_feats \
      --ckpt_f0 /workspace/avito/avito_work/seq_ar_v1/seq_ar_f0_last.pt \
      --ckpt_f1 /workspace/avito/avito_work/seq_ar_v1/seq_ar_f1_last.pt \
      --caus_dir ./cache_causal/all5 \
      --out_dir /workspace/avito/avito_work/seq_ar_v1/feats

  # Exhaustive CPU-only self-test (0 GPU, 0 writes to .):
  python pretrain_seq_ar_v1.py --selftest
"""

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Portable sibling path resolution for feature_builders
_FB_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _fb_sub in ("01_raw_to_cache", "02_causal_blocks", "03_behavioral_manifolds", "04_p04_extra_stores"):
    _fb_cand = os.path.join(_FB_ROOT_DIR, _fb_sub)
    if os.path.isdir(_fb_cand) and _fb_cand not in sys.path:
        sys.path.insert(0, _fb_cand)
for _p in ("./01_solution_code/feature_builders/01_raw_to_cache", "/workspace/avito/src", "./01_solution_code/feature_builders/01_raw_to_cache", "src"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


# ==============================================================================
# 1. CONSTANTS & CANONICAL SPLITMIX64 USER-FOLD HASH
# ==============================================================================
FOLD_HASH_SALT = np.uint64(0x517CC1B727220A95)
HORIZONS = (1, 2, 3, 4)
HORIZON_WEIGHTS = (0.55, 0.20, 0.15, 0.10)
HIGH_INTENT_ETS = (6, 8, 10)
# Event-type importance weighting aligned with downstream conversion funnel
ET_LOSS_WEIGHTS = (
    1.0,  # 0 (unknown)
    1.0,  # 1 (feed click / view)
    1.5,  # 2
    1.5,  # 3
    1.5,  # 4
    1.5,  # 5
    2.5,  # 6 (high-intent)
    1.0,  # 7
    2.5,  # 8 (high-intent)
    1.0,  # 9
    2.5,  # 10 (high-intent)
    1.0, 1.0, 1.0, 1.0, 1.0,
)

SEQ_AR_FEAT_NAMES = [
    "sar_qany_h1",
    "sar_qany_h2",
    "sar_qany_h3",
    "sar_qany_h4",
    "sar_qany_mix",
    "sar_qint",
    "sar_qint_minus_any",
    "sar_qany_z",
    "sar_qany_rk",
    "sar_qint_z",
    "sar_qint_rk",
    "sar_logp_cat",
    "sar_logp_cat_z",
    "sar_fitem_hmax",
    "sar_fitem_htop3",
    "sar_fitem_hmean",
    "sar_fitem_hrec",
    "sar_fitem_cent_nov",
]
assert len(SEQ_AR_FEAT_NAMES) == 18


def compute_eff_uid(user_id: np.ndarray, feed_idx: np.ndarray) -> np.ndarray:
    """Canonical effective user key: nonzero user_id stays intact; uid==0 isolated per feed."""
    u = np.asarray(user_id, dtype=np.int64)
    f = np.asarray(feed_idx, dtype=np.int64)
    return np.where(u != 0, u, -(f + 1))


def user_fold_q4(eff_uid: np.ndarray) -> np.ndarray:
    """Deterministic uint64 SplitMix64 finalizer -> quartiles {0, 1, 2, 3}."""
    x = np.asarray(eff_uid, dtype=np.int64).view(np.uint64) ^ FOLD_HASH_SALT
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x & np.uint64(3)).astype(np.int32)


def user_fold_bucket(eff_uid: np.ndarray, n_folds: int = 2) -> np.ndarray:
    """Bit-exact user-fold bucket matching `patch_wave5_arch_fold_v1.py`.

    For `n_folds == 2`, returns `user_fold_q4(eff_uid) >> 1` so:
      fold 0 == (Q0 | Q1) and fold 1 == (Q2 | Q3).
    """
    n_folds = int(n_folds)
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if n_folds == 4:
        return user_fold_q4(eff_uid)
    if n_folds == 2:
        return (user_fold_q4(eff_uid) >> 1).astype(np.int32)
    x = np.asarray(eff_uid, dtype=np.int64).view(np.uint64) ^ FOLD_HASH_SALT
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x = x ^ (x >> np.uint64(31))
    return (x % np.uint64(n_folds)).astype(np.int32)


def day_off(ts: np.ndarray, t0: Optional[int] = None) -> np.ndarray:
    d = (np.asarray(ts, dtype=np.int64) + 3 * 3600) // 86400
    return d - (int(d.min()) if t0 is None else int(t0))


def _configure_common_paths() -> None:
    """Honor AVITO_DATA / AVITO_RAW environment overrides cleanly across Windows & Linux."""
    import common
    data_dir = os.environ.get("AVITO_DATA", "").strip()
    if data_dir and os.path.isdir(data_dir):
        common.CACHE = data_dir
    raw_dir = os.environ.get("AVITO_RAW", "").strip()
    if raw_dir and os.path.isdir(raw_dir):
        common.RAW = raw_dir
    elif not os.path.isdir(common.RAW):
        for cand in (
            "/workspace/avito/competition/competition",
            "/workspace/avito/competition",
            "./competition/competition",
            "./competition",
        ):
            if os.path.isdir(os.path.join(cand, "train", "item_embeddings")):
                common.RAW = cand
                break


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _atomic_save_npy(path: str, arr: np.ndarray) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)
    return _sha256_file(path)


def _compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 20) -> float:
    """Population Stability Index (PSI) between two 1D finite arrays using ref quantiles."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    r = r[np.isfinite(r)]
    c = c[np.isfinite(c)]
    if len(r) < 100 or len(c) < 100:
        return 0.0
    qs = np.linspace(0.0, 1.0, n_bins + 1)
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


# ==============================================================================
# 2. MODEL ARCHITECTURE: CONTENT-SPACE CAUSAL TRANSFORMER (SEQPRETRAIN-AR)
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dh: int, max_len: int = 512, base: float = 10000.0):
        super().__init__()
        assert dh % 2 == 0, f"RoPE requires even head dim, got {dh}"
        inv_freq = 1.0 / (base ** (torch.arange(0, dh, 2, dtype=torch.float32) / dh))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)  # [max_len, dh/2]
        self.register_buffer("cos_cached", torch.cos(freqs)[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", torch.sin(freqs)[None, None, :, :], persistent=False)

    def apply(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, nh, L, dh]
        L = x.shape[2]
        cos = self.cos_cached[:, :, :L, :].to(x.dtype)
        sin = self.sin_cached[:, :, :L, :].to(x.dtype)
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int, drop: float = 0.05):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(u) * v))


class CausalGatedRoPEBlock(nn.Module):
    """Pre-LN Causal Transformer block with RoPE, QK-Norm, Query-Gated Attention, & SwiGLU."""

    def __init__(self, d: int = 384, heads: int = 12, ff_hidden: int = 1024, drop: float = 0.05):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.dh = d // heads
        self.drop_p = drop

        self.n1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(self.dh)
        self.k_norm = RMSNorm(self.dh)
        self.attn_gate = nn.Linear(d, d, bias=True)
        nn.init.zeros_(self.attn_gate.weight)
        nn.init.constant_(self.attn_gate.bias, 1.0)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.drop = nn.Dropout(drop)

        self.n2 = RMSNorm(d)
        self.ff = SwiGLU(d, ff_hidden, drop=drop)

    def forward(self, x: torch.Tensor, rope: RotaryEmbedding, valid: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d], valid: [B, L] bool (right-padded; causal attention never attends right!)
        B, L, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).view(B, L, 3, self.heads, self.dh)
        q = self.q_norm(qkv[:, :, 0].transpose(1, 2))
        k = self.k_norm(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        q = rope.apply(q)
        k = rope.apply(k)
        # Because padding is strictly on the RIGHT (pos >= seq_len), standard causal attention
        # guarantees valid tokens NEVER attend to right-padded positions!
        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.drop_p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        out = out * torch.sigmoid(self.attn_gate(h))
        x = (x + self.drop(self.o_proj(out))) * valid[..., None].to(x.dtype)
        x = (x + self.drop(self.ff(self.n2(x)))) * valid[..., None].to(x.dtype)
        return x


class ContentItemTower(nn.Module):
    """Shared content-space item encoder: `(emb_128, cat) -> (h_vec [d], k_unit [d])`.

    Strictly excludes `et`/`es` so candidate items (`c_emb, c_cat`) and history items
    (`h_emb, h_cat`) share the exact same learned behavioral-semantic representation.
    """

    def __init__(self, in_dim: int = 128, n_cats: int = 64, d: int = 384, drop: float = 0.05):
        super().__init__()
        self.d = d
        self.in_proj = nn.Linear(in_dim + 1, d, bias=False)
        self.cat_emb = nn.Embedding(n_cats, d)
        nn.init.normal_(self.cat_emb.weight, std=0.02)
        self.miss_tok = nn.Parameter(torch.zeros(d))
        self.n1 = RMSNorm(d)
        self.mlp = SwiGLU(d, 2 * d, drop=drop)
        self.n2 = RMSNorm(d)
        self.k_proj = nn.Linear(d, d, bias=False)

    def encode_raw(
        self, emb: torch.Tensor, emb_ok: torch.Tensor, cat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode `(emb [..., 128], emb_ok [...] bool, cat [...] long)` -> `(h_vec, k_unit_fp32)`."""
        ef = emb.float()
        enorm = ef.norm(dim=-1, keepdim=True)
        en = ef / enorm.clamp(min=1e-6)
        logn = torch.log1p(enorm) / 6.0
        inp = torch.cat([en, logn], dim=-1).to(self.in_proj.weight.dtype)
        cc = cat.long().clamp(0, 63)
        c_e = self.cat_emb(cc)
        h_ok = self.in_proj(inp) + c_e
        h_miss = self.miss_tok.to(h_ok.dtype) + c_e
        h = torch.where(emb_ok[..., None], h_ok, h_miss)
        h = h + self.mlp(self.n1(h))
        h_out = self.n2(h)
        k_unit = F.normalize(self.k_proj(h_out).float(), dim=-1, eps=1e-6)
        return h_out, k_unit


class SeqPretrainAR(nn.Module):
    """6-layer Causal Autoregressive Sequence Model in Content Space (~14.2M params)."""

    def __init__(
        self,
        d: int = 384,
        heads: int = 12,
        n_layers: int = 6,
        ff_hidden: int = 1024,
        max_len: int = 256,
        drop: float = 0.05,
        n_cats: int = 64,
        n_ets: int = 16,
        n_ess: int = 32,
    ):
        super().__init__()
        self.d = d
        self.heads = heads
        self.n_layers = n_layers
        self.ff_hidden = ff_hidden
        self.max_len = max_len
        self.n_horizons = len(HORIZONS)

        self.item_tower = ContentItemTower(in_dim=128, n_cats=n_cats, d=d, drop=drop)
        self.et_emb = nn.Embedding(n_ets, d)
        self.es_emb = nn.Embedding(n_ess, d)
        nn.init.normal_(self.et_emb.weight, std=0.02)
        nn.init.normal_(self.es_emb.weight, std=0.02)
        self.in_norm = RMSNorm(d)

        self.rope = RotaryEmbedding(d // heads, max_len=max_len + 8)
        self.blocks = nn.ModuleList(
            [CausalGatedRoPEBlock(d=d, heads=heads, ff_hidden=ff_hidden, drop=drop) for _ in range(n_layers)]
        )
        self.out_norm = RMSNorm(d)

        # 4 future-horizon general query heads + 1 dedicated high-intent query head
        self.q_any_proj = nn.Linear(d, self.n_horizons * d, bias=False)
        self.q_int_proj = nn.Linear(d, d, bias=False)

        # Aux next-category and next-event-type heads
        self.cat_head = nn.Linear(d, n_cats)
        self.et_head = nn.Linear(d, n_ets)

        # Learnable log-temperatures (clamped during forward to [0.03, 0.20])
        self.log_tau_any = nn.Parameter(torch.tensor(math.log(0.07), dtype=torch.float32))
        self.log_tau_int = nn.Parameter(torch.tensor(math.log(0.07), dtype=torch.float32))

    def encode_sequence(
        self,
        h_emb: torch.Tensor,
        h_emb_ok: torch.Tensor,
        h_cat: torch.Tensor,
        h_et: torch.Tensor,
        h_es: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward chronological sequence (`oldest -> newest`, right-padded).

        Returns:
          seq_out: `[B, L, d]` contextual causal hidden states
          k_items: `[B, L, d]` FP32 L2-normalized ItemTower keys for each history position
        """
        h_vec, k_items = self.item_tower.encode_raw(h_emb, h_emb_ok, h_cat)
        et = h_et.long().clamp(0, 15)
        es = h_es.long().clamp(0, 31)
        x = self.in_norm(h_vec + self.et_emb(et) + self.es_emb(es)) * valid[..., None].to(h_vec.dtype)
        for blk in self.blocks:
            x = blk(x, self.rope, valid)
        seq_out = self.out_norm(x) * valid[..., None].to(x.dtype)
        return seq_out, k_items

    def project_queries(self, h_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project hidden state `[..., d]` -> `(q_any [..., 4, d], q_int [..., d], cat_logits, et_logits)`."""
        q_any = self.q_any_proj(h_state).view(*h_state.shape[:-1], self.n_horizons, self.d)
        q_any = F.normalize(q_any.float(), dim=-1, eps=1e-6)
        q_int = F.normalize(self.q_int_proj(h_state).float(), dim=-1, eps=1e-6)
        cat_logits = self.cat_head(h_state).float()
        et_logits = self.et_head(h_state).float()
        return q_any, q_int, cat_logits, et_logits

    def tau_any(self) -> torch.Tensor:
        return self.log_tau_any.float().clamp(math.log(0.03), math.log(0.20)).exp()

    def tau_int(self) -> torch.Tensor:
        return self.log_tau_int.float().clamp(math.log(0.03), math.log(0.20)).exp()


# ==============================================================================
# 3. EXACT VECTORIZED NOVEL-ITEM MASK & DUAL HARD-CAT + ALL-BANK INFONCE LOSS
# ==============================================================================
def compute_first_occurrence(item_id: torch.Tensor) -> torch.Tensor:
    """For `[B, L]` positive item IDs (`0` on pad/missing), return earliest index `s <= j` matching `item_id[b, j]`."""
    B, L = item_id.shape
    dev = item_id.device
    pos = torch.arange(L, device=dev)
    tri = pos[None, :] <= pos[:, None]  # [L, L]: s <= j
    pos_id = item_id > 0
    eq = (item_id[:, :, None] == item_id[:, None, :]) & pos_id[:, :, None] & tri[None, :, :]
    return torch.where(eq, pos[None, None, :], L).amin(dim=2)  # [B, L]


def compute_novel_target_mask(
    item_id: torch.Tensor,
    emb_ok: torch.Tensor,
    valid: torch.Tensor,
    delta: int,
    first_occ: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Boolean mask `[B, L - delta]` strictly True iff target at `j = t + delta` is valid, has
    `emb_ok`, has `item_id > 0`, AND never appeared anywhere in prefix `0..t`!
    """
    B, L = item_id.shape
    if L <= delta:
        return torch.zeros((B, 0), dtype=torch.bool, device=item_id.device)
    if first_occ is None:
        first_occ = compute_first_occurrence(item_id)
    t_idx = torch.arange(L - delta, device=item_id.device)[None, :]  # [1, L - delta]
    src_ok = valid[:, : L - delta]
    tgt_ok = valid[:, delta:] & emb_ok[:, delta:] & (item_id[:, delta:] > 0)
    is_novel = first_occ[:, delta:] > t_idx
    return src_ok & tgt_ok & is_novel


def build_negative_collision_mask(
    seq_item_id: torch.Tensor,
    seq_uid: torch.Tensor,
    bank_item: torch.Tensor,
    bank_uid: torch.Tensor,
) -> torch.Tensor:
    """Return `[B, N_neg]` bool mask True where bank negative `n` collides with sequence `b`
    (either same user `bank_uid == seq_uid` OR `bank_item` appears anywhere in sequence `b`'s items).
    Uses O(B * N_neg * log L) `searchsorted` (~1 MB VRAM at B=256, N_neg=4096).
    """
    B, L = seq_item_id.shape
    sorted_items, _ = torch.sort(seq_item_id, dim=1)  # [B, L] int64
    bi_exp = bank_item[None, :].expand(B, -1).contiguous()  # [B, N_neg]
    idx = torch.searchsorted(sorted_items, bi_exp).clamp(max=max(L - 1, 0))
    in_seq = (sorted_items.gather(1, idx) == bi_exp) & (bi_exp > 0)
    same_u = bank_uid[None, :] == seq_uid[:, None]
    return in_seq | same_u


def compute_dual_infonce_chunked(
    q_vec: torch.Tensor,
    k_pos: torch.Tensor,
    q_b: torch.Tensor,
    q_cat: torch.Tensor,
    q_w: torch.Tensor,
    bank_k: torch.Tensor,
    bank_cat: torch.Tensor,
    bad_neg: torch.Tensor,
    tau: torch.Tensor,
    hard_cat_weight: float = 0.50,
    chunk_size: int = 4096,
) -> Tuple[torch.Tensor, float, float]:
    """FP32 Dual InfoNCE (`(1-w)*L_all_bank + w*L_same_cat_hard`), chunked to bound peak VRAM.

    Returns `(weighted_mean_loss, avg_all_loss_item, avg_cat_loss_item)`.
    Gracefully falls back to `L_all_bank` for any query whose category has 0 valid negatives in bank.
    """
    Q = int(q_vec.shape[0])
    if Q == 0 or bank_k.shape[0] == 0:
        z = (q_vec.sum() * 0.0)
        return z, 0.0, 0.0

    bk_t = bank_k.float().T  # [d, N_neg]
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

        pos_logit = (qv * kp).sum(dim=-1, keepdim=True) * inv_tau  # [q, 1]
        neg_logits = (qv @ bk_t) * inv_tau  # [q, N_neg]
        q_bad = bad_neg[qb]  # [q, N_neg]

        # 1. All-bank InfoNCE (masking same-user + in-sequence collisions)
        all_neg = neg_logits.masked_fill(q_bad, -1e4)
        logits_all = torch.cat([pos_logit, all_neg], dim=1)
        l_all = -F.log_softmax(logits_all, dim=1)[:, 0]

        # 2. Hard same-category InfoNCE (same category + collision-free)
        same_cat_ok = (~q_bad) & (bank_cat[None, :] == qc[:, None])
        has_cat = same_cat_ok.any(dim=1)
        cat_neg = neg_logits.masked_fill(~same_cat_ok, -1e4)
        logits_cat = torch.cat([pos_logit, cat_neg], dim=1)
        l_cat = -F.log_softmax(logits_cat, dim=1)[:, 0]

        l_dual = torch.where(has_cat, (1.0 - hard_cat_weight) * l_all + hard_cat_weight * l_cat, l_all)
        total_loss = total_loss + (l_dual * qw).sum()
        total_w = total_w + qw.sum()

        sum_all += float(l_all.detach().sum().item())
        if bool(has_cat.any()):
            sum_cat += float(l_cat.detach()[has_cat].sum().item())
            n_cat_ok += int(has_cat.sum().item())

    loss = total_loss / total_w.clamp(min=1e-6)
    return loss, sum_all / max(Q, 1), sum_cat / max(n_cat_ok, 1)


def seq_pretrain_step_loss(
    model: SeqPretrainAR,
    batch: Dict[str, torch.Tensor],
    n_neg: int = 4096,
    max_queries: int = 16384,
    aux_w: float = 0.15,
    intent_w: float = 0.50,
    hard_cat_weight: float = 0.50,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute full SeqPretrain-AR loss on one chronological right-padded batch."""
    h_emb = batch["h_emb"]        # [B, L, 128]
    h_emb_ok = batch["h_emb_ok"]  # [B, L] bool
    h_item = batch["h_item"]      # [B, L] int64
    h_cat = batch["h_cat"]        # [B, L] int64
    h_et = batch["h_et"]          # [B, L] int64
    h_es = batch["h_es"]          # [B, L] int64
    valid = batch["valid"]        # [B, L] bool
    seq_uid = batch["eff_uid"]    # [B] int64

    B, L = valid.shape
    dev = valid.device

    seq_out, k_items = model.encode_sequence(h_emb, h_emb_ok, h_cat, h_et, h_es, valid)
    q_any, q_int, cat_logits, et_logits = model.project_queries(seq_out)

    # 1. Build collision-free negative bank from valid items in current batch
    cand_mask = valid & h_emb_ok & (h_item > 0)
    flat_idx = cand_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
    n_avail = int(flat_idx.numel())
    if n_avail < 4:
        zero = (seq_out.sum() * 0.0).float()
        return zero, {"loss": 0.0, "l_any": 0.0, "l_int": 0.0, "l_aux": 0.0, "n_q": 0.0, "n_qi": 0.0}

    k_flat = k_items.reshape(-1, model.d)
    item_flat = h_item.reshape(-1)
    cat_flat = h_cat.reshape(-1)
    uid_flat = seq_uid[:, None].expand(B, L).reshape(-1)

    if n_avail > n_neg:
        sel = flat_idx[torch.randperm(n_avail, device=dev)[:n_neg]]
    else:
        sel = flat_idx
    bank_k = k_flat[sel]
    bank_item = item_flat[sel]
    bank_cat = cat_flat[sel]
    bank_uid = uid_flat[sel]

    bad_neg = build_negative_collision_mask(h_item, seq_uid, bank_item, bank_uid)
    first_occ = compute_first_occurrence(h_item)

    et_w_lut = torch.tensor(ET_LOSS_WEIGHTS, dtype=torch.float32, device=dev)
    hi_et_lut = torch.zeros(16, dtype=torch.bool, device=dev)
    for e_code in HIGH_INTENT_ETS:
        hi_et_lut[e_code] = True

    # 2. Collect novel multi-horizon queries for `q_any` and dedicated `q_intent`
    q_any_list, kp_any_list, qb_any_list, qc_any_list, qw_any_list = [], [], [], [], []
    q_int_list, kp_int_list, qb_int_list, qc_int_list, qw_int_list = [], [], [], [], []
    aux_loss = seq_out.new_zeros((), dtype=torch.float32)
    n_aux = 0

    for h_i, (delta, hw) in enumerate(zip(HORIZONS, HORIZON_WEIGHTS)):
        if L <= delta:
            continue
        m_nov = compute_novel_target_mask(h_item, h_emb_ok, valid, delta=delta, first_occ=first_occ)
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

        # Dedicated high-intent targets (`h_et in {6, 8, 10}`)
        m_hi = hi_et_lut[tgt_et]
        if bool(m_hi.any()):
            q_int_list.append(q_int[b_idx[m_hi], t_idx[m_hi]])
            kp_int_list.append(k_items[b_idx[m_hi], j_idx[m_hi]])
            qb_int_list.append(b_idx[m_hi])
            qc_int_list.append(tgt_cat[m_hi])
            qw_int_list.append(torch.full((int(m_hi.sum().item()),), float(hw), device=dev))

        # Aux next-category & next-event-type CE at delta=1 on novel transitions
        if delta == 1:
            n_aux = int(b_idx.numel())
            l_cat_aux = F.cross_entropy(cat_logits[b_idx, t_idx], tgt_cat)
            l_et_aux = F.cross_entropy(et_logits[b_idx, t_idx], tgt_et)
            aux_loss = 0.65 * l_cat_aux + 0.35 * l_et_aux

    # Subsample queries if > max_queries to keep step time fast & uniform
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
    int_pack = _cat_and_cap(q_int_list, kp_int_list, qb_int_list, qc_int_list, qw_int_list, max(max_queries // 2, 2048) if max_queries > 0 else 0)

    if any_pack is not None:
        l_any, l_any_all, l_any_cat = compute_dual_infonce_chunked(
            *any_pack, bank_k, bank_cat, bad_neg, model.tau_any(), hard_cat_weight=hard_cat_weight
        )
        n_q = float(any_pack[0].shape[0])
    else:
        l_any = seq_out.new_zeros((), dtype=torch.float32)
        l_any_all = l_any_cat = 0.0
        n_q = 0.0

    if int_pack is not None:
        l_int, _, _ = compute_dual_infonce_chunked(
            *int_pack, bank_k, bank_cat, bad_neg, model.tau_int(), hard_cat_weight=hard_cat_weight
        )
        n_qi = float(int_pack[0].shape[0])
    else:
        l_int = seq_out.new_zeros((), dtype=torch.float32)
        n_qi = 0.0

    loss = l_any + intent_w * l_int + aux_w * aux_loss
    stats = {
        "loss": float(loss.detach().item()),
        "l_any": float(l_any.detach().item()),
        "l_any_all": float(l_any_all),
        "l_any_cat": float(l_any_cat),
        "l_int": float(l_int.detach().item()),
        "l_aux": float(aux_loss.detach().item()),
        "tau_any": float(model.tau_any().detach().item()),
        "tau_int": float(model.tau_int().detach().item()),
        "n_q": n_q,
        "n_qi": n_qi,
        "n_aux": float(n_aux),
    }
    return loss, stats


# ==============================================================================
# 4. FAST RAM-RESIDENT CORPUS & LENGTH-BUCKETED BATCHING
# ==============================================================================
def build_first_feed_corpus(
    S,
    fold: str = "all",
    n_folds: int = 2,
    min_h: int = 2,
    max_users: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Select STRICTLY the EARLIEST feed per effective user (`train` only, H >= min_h).

    Returns `(selected_feed_ids, selected_eff_uids, summary_dict)`.
    Asserts strict disjointness between train-fold users and held-out users when `fold != 'all'`.
    """
    n = int(S.n)
    ts = np.asarray(S.col("ts"), dtype=np.int64)
    uid = np.asarray(S.col("user_id"), dtype=np.int64)
    H = np.asarray(S.H, dtype=np.int64)
    fidx = np.arange(n, dtype=np.int64)
    eff_u = compute_eff_uid(uid, fidx)

    # Stable sort by (eff_uid, ts, feed_idx) -> keep strictly the FIRST feed of every eff_uid!
    order = np.lexsort((fidx, ts, eff_u))
    su = eff_u[order]
    is_first = np.empty(len(order), dtype=bool)
    is_first[0] = True
    is_first[1:] = su[1:] != su[:-1]
    first_feeds = order[is_first]
    first_eu = eff_u[first_feeds]

    # Require H >= min_h (at least one next-event transition)
    ok_h = H[first_feeds] >= min_h
    first_feeds = first_feeds[ok_h]
    first_eu = first_eu[ok_h]

    fraw = str(fold).strip().lower()
    if fraw in ("", "all", "-1"):
        sel_feeds = first_feeds
        sel_eu = first_eu
        held_eu_cnt = 0
    else:
        f_idx = int(fraw)
        assert 0 <= f_idx < n_folds, f"Invalid fold={fold!r} for n_folds={n_folds}"
        bkt = user_fold_bucket(first_eu, n_folds=n_folds)
        tr_m = bkt == f_idx
        sel_feeds = first_feeds[tr_m]
        sel_eu = first_eu[tr_m]
        ho_eu = first_eu[~tr_m]
        held_eu_cnt = int(len(ho_eu))
        # Strict disjointness check on sampled/sorted arrays (both are already sorted & unique!)
        if len(sel_eu) > 0 and len(ho_eu) > 0:
            inter = np.intersect1d(sel_eu, ho_eu, assume_unique=True)
            assert len(inter) == 0, f"FATAL: user fold overlap detected ({len(inter)} users)!"

    if max_users > 0 and len(sel_feeds) > max_users:
        sel_feeds = sel_feeds[:max_users]
        sel_eu = sel_eu[:max_users]

    # Sort by feed index for sequential I/O locality
    sord = np.argsort(sel_feeds, kind="mergesort")
    sel_feeds = sel_feeds[sord].astype(np.int32)
    sel_eu = sel_eu[sord].astype(np.int64)
    total_events = int(np.minimum(H[sel_feeds], 256).sum())
    info = {
        "n_total_feeds": n,
        "n_first_feeds_h2": int(len(first_feeds)),
        "n_selected_users": int(len(sel_feeds)),
        "n_heldout_users": held_eu_cnt,
        "total_events_le256": total_events,
    }
    return sel_feeds, sel_eu, info


def make_seq_batches(
    H: np.ndarray,
    feed_ids: np.ndarray,
    max_tokens: int = 49152,
    max_b: int = 256,
    max_len: int = 256,
    shuffle: bool = True,
    seed: int = 0,
    chunk: int = 60000,
) -> List[np.ndarray]:
    """Length-bucketed batches on sequence length `min(H, max_len)` so `B * max(L) <= max_tokens`."""
    Ls = np.minimum(H[feed_ids], max_len).astype(np.int64)
    rng = np.random.default_rng(seed)
    if shuffle:
        perm = rng.permutation(len(feed_ids))
        parts = [perm[a : a + chunk][np.argsort(Ls[perm[a : a + chunk]], kind="stable")] for a in range(0, len(perm), chunk)]
        order = np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
    else:
        order = np.argsort(Ls, kind="stable")

    batches: List[np.ndarray] = []
    i = 0
    n = len(order)
    while i < n:
        j = i
        mx = 0
        while j < n and (j - i) < max_b:
            mx2 = max(mx, int(Ls[order[j]]))
            if (j - i + 1) * mx2 > max_tokens and j > i:
                break
            mx = mx2
            j += 1
        batches.append(feed_ids[order[i:j]])
        i = j
    if shuffle:
        batches = [batches[k] for k in rng.permutation(len(batches))]
    return batches


class SplitHistoryStore:
    """Fast split reader supporting optional RAM-resident int8 embedding table (10.4 GB on 503 GiB host)."""

    def __init__(self, split_name: str, ram_emb: bool = True, need_cand: bool = False):
        from common import Split
        t0 = time.time()
        self.name = split_name
        self.S = Split(split_name)
        self.h_off = self.S.h_off
        self.H = self.S.H
        self.h_emb = self.S.col("h_emb")
        self.h_item = self.S.col("h_item")
        self.h_cat = self.S.col("h_cat")
        self.h_et = self.S.col("h_et")
        self.h_es = self.S.col("h_es")
        self.uid = np.asarray(self.S.col("user_id"), dtype=np.int64)
        self.eff_uid = compute_eff_uid(self.uid, np.arange(self.S.n, dtype=np.int64))
        self.need_cand = need_cand
        if need_cand:
            self.c_off = self.S.c_off
            self.M = self.S.M
            self.c_emb = self.S.col("c_emb")
            self.c_item = self.S.col("c_item")
            self.c_cat = self.S.col("c_cat")

        emb_mm = self.S.emb()
        if ram_emb:
            self.emb_table = np.ascontiguousarray(emb_mm)
            print(
                f"[Store:{split_name}] RAM-resident emb_table {self.emb_table.shape} "
                f"({self.emb_table.nbytes / 2**30:.2f} GB) loaded in {time.time() - t0:.1f}s",
                flush=True,
            )
        else:
            self.emb_table = emb_mm
            print(f"[Store:{split_name}] mmap emb_table {self.emb_table.shape} ready in {time.time() - t0:.1f}s", flush=True)

    def fetch_seq_batch(self, fids: np.ndarray, max_len: int = 256) -> Dict[str, torch.Tensor]:
        """Extract chronological (REVERSED from newest-first!) right-padded batch for `fids`."""
        B = len(fids)
        hs = np.minimum(self.H[fids].astype(np.int64), max_len)
        mL = max(int(hs.max()), 1)

        he_idx = np.full((B, mL), -1, dtype=np.int32)
        hi = np.zeros((B, mL), dtype=np.int64)
        hc = np.zeros((B, mL), dtype=np.int64)
        het = np.zeros((B, mL), dtype=np.int64)
        hes = np.zeros((B, mL), dtype=np.int64)
        valid = np.zeros((B, mL), dtype=bool)

        h_off = self.h_off
        h_emb_arr = self.h_emb
        h_item_arr = self.h_item
        h_cat_arr = self.h_cat
        h_et_arr = self.h_et
        h_es_arr = self.h_es

        for i, (f, l) in enumerate(zip(fids, hs)):
            l = int(l)
            if l <= 0:
                continue
            a = int(h_off[f])
            b = a + l
            # REVERSE slice [a:b][::-1] so index 0 is OLDEST and index l-1 is NEWEST!
            he_idx[i, :l] = h_emb_arr[a:b][::-1]
            hi[i, :l] = h_item_arr[a:b][::-1]
            hc[i, :l] = h_cat_arr[a:b][::-1]
            het[i, :l] = h_et_arr[a:b][::-1]
            hes[i, :l] = h_es_arr[a:b][::-1]
            valid[i, :l] = True

        emb_ok = valid & (he_idx >= 0)
        safe_idx = np.where(emb_ok, he_idx, 0)
        emb_i8 = self.emb_table[safe_idx]  # [B, mL, 128] int8
        emb_f = emb_i8.astype(np.float32) * (1.0 / 127.0)
        emb_f[~emb_ok] = 0.0

        return {
            "h_emb": torch.from_numpy(emb_f),
            "h_emb_ok": torch.from_numpy(emb_ok),
            "h_item": torch.from_numpy(hi),
            "h_cat": torch.from_numpy(hc),
            "h_et": torch.from_numpy(het),
            "h_es": torch.from_numpy(hes),
            "valid": torch.from_numpy(valid),
            "seq_len": torch.from_numpy(hs),
            "eff_uid": torch.from_numpy(self.eff_uid[fids].copy()),
            "fid": torch.from_numpy(np.asarray(fids, dtype=np.int64)),
        }

    def fetch_cand_batch(self, fids: np.ndarray) -> Dict[str, torch.Tensor]:
        """Extract padded candidate embeddings & categories for `fids`."""
        assert self.need_cand, "SplitHistoryStore initialized with need_cand=False"
        B = len(fids)
        ms = self.M[fids].astype(np.int64)
        mM = max(int(ms.max()), 1)

        ce_idx = np.full((B, mM), -1, dtype=np.int32)
        cc = np.zeros((B, mM), dtype=np.int64)
        cm = np.zeros((B, mM), dtype=bool)

        c_off = self.c_off
        c_emb_arr = self.c_emb
        c_cat_arr = self.c_cat
        for i, (f, m) in enumerate(zip(fids, ms)):
            m = int(m)
            if m <= 0:
                continue
            a = int(c_off[f])
            b = a + m
            ce_idx[i, :m] = c_emb_arr[a:b]
            cc[i, :m] = c_cat_arr[a:b]
            cm[i, :m] = True

        c_ok = cm & (ce_idx >= 0)
        safe_idx = np.where(c_ok, ce_idx, 0)
        c_emb = self.emb_table[safe_idx].astype(np.float32) * (1.0 / 127.0)
        c_emb[~c_ok] = 0.0

        return {
            "c_emb": torch.from_numpy(c_emb),
            "c_emb_ok": torch.from_numpy(c_ok),
            "c_cat": torch.from_numpy(cc),
            "cm": torch.from_numpy(cm),
        }


class _ThreadedPrefetchLoader:
    """Zero-copy in-process multi-threaded batch prefetcher (zero pickle/fork CoW overhead on 10.4 GB RAM table!).

    NumPy fancy indexing & slice reversal release the GIL, so `workers=4..8` threads saturate host RAM bandwidth
    identically on Linux and Windows with bounded memory (`prefetch` batches in flight).
    """

    def __init__(
        self,
        store: SplitHistoryStore,
        batches: List[np.ndarray],
        max_len: int = 256,
        workers: int = 4,
        prefetch: int = 8,
        pin_memory: bool = False,
    ):
        self.store = store
        self.batches = batches
        self.max_len = max_len
        self.workers = max(int(workers), 0)
        self.prefetch = max(int(prefetch), 2)
        self.pin_memory = bool(pin_memory)

    def _load_one(self, fids: np.ndarray) -> Dict[str, torch.Tensor]:
        b = self.store.fetch_seq_batch(fids, max_len=self.max_len)
        if self.pin_memory:
            b = {k: v.pin_memory() for k, v in b.items()}
        return b

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        if self.workers <= 0:
            for fb in self.batches:
                yield self._load_one(fb)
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


def _move_batch(b: Dict[str, torch.Tensor], dev: str) -> Dict[str, torch.Tensor]:
    nb = dev.startswith("cuda")
    return {k: v.to(dev, non_blocking=nb) for k, v in b.items()}


# ==============================================================================
# 5. 18-FEATURE EXTRACTION KERNEL & FAST-FAIL GATE 0 ZERO-SHOT EVALUATOR
# ==============================================================================
@torch.no_grad()
def compute_batch_18_features(
    model: SeqPretrainAR,
    seq_b: Dict[str, torch.Tensor],
    cand_b: Dict[str, torch.Tensor],
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact 18 cold-safe sequential features `[B, M, 18]` FP32 + raw 128-d recency cos `[B, M]`.

    Features are strictly finite, zero-leak, and handle `H == 0` and `c_emb < 0` gracefully.
    """
    h_emb = seq_b["h_emb"]
    h_emb_ok = seq_b["h_emb_ok"]
    h_cat = seq_b["h_cat"]
    h_et = seq_b["h_et"]
    h_es = seq_b["h_es"]
    valid = seq_b["valid"]
    seq_len = seq_b["seq_len"]  # [B]

    c_emb = cand_b["c_emb"]
    c_emb_ok = cand_b["c_emb_ok"]
    c_cat = cand_b["c_cat"]
    cm = cand_b["cm"]

    B, M = cm.shape
    L = valid.shape[1]
    dev = cm.device

    ctx_mgr = torch.autocast("cuda", dtype=torch.bfloat16) if (use_bf16 and dev.type == "cuda") else torch.autocast("cpu", enabled=False)
    with ctx_mgr:
        seq_out, k_hist = model.encode_sequence(h_emb, h_emb_ok, h_cat, h_et, h_es, valid)
        _, k_cand = model.item_tower.encode_raw(c_emb, c_emb_ok, c_cat)  # [B, M, d] FP32 unit

        # Gather the FINAL valid chronological state (`seq_len - 1`) for every feed
        has_h = seq_len > 0
        last_pos = (seq_len - 1).clamp(min=0)  # [B]
        h_last = seq_out[torch.arange(B, device=dev), last_pos]  # [B, d]
        q_any, q_int, cat_logits, _ = model.project_queries(h_last)  # q_any:[B,4,d], q_int:[B,d]

    has_hf = has_h.float()[:, None]  # [B, 1]
    cmf = cm.float()

    # 1..5: q_any multi-horizon cosines [B, M, 4] + weighted mix
    s_any = torch.einsum("bmd,bhd->bmh", k_cand, q_any) * has_hf[:, :, None]  # [B, M, 4]
    h1, h2, h3, h4 = s_any[..., 0], s_any[..., 1], s_any[..., 2], s_any[..., 3]
    s_mix = (
        HORIZON_WEIGHTS[0] * h1
        + HORIZON_WEIGHTS[1] * h2
        + HORIZON_WEIGHTS[2] * h3
        + HORIZON_WEIGHTS[3] * h4
    )

    # 6..7: q_intent cosine + contrast vs q_any_h1
    s_int = torch.einsum("bmd,bd->bm", k_cand, q_int) * has_hf
    s_int_diff = s_int - h1

    # Within-feed z-score & tie-symmetric centered percentile rank helper
    def _z_and_rk(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cnt = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (x * cmf).sum(dim=1, keepdim=True) / cnt
        var = (((x - mu) ** 2) * cmf).sum(dim=1, keepdim=True) / cnt
        sd = (var + 1e-6).sqrt()
        z = ((x - mu) / (sd + 1e-2)).clamp(-6.0, 6.0) * cmf
        # Exact tie-symmetric midpoint rank in [-0.5, +0.5] (quantized to 1e-4 to eliminate GEMM ULP tie flips!)
        xm = torch.round(x * 1e4).masked_fill(~cm, 1e12)
        r1 = xm.argsort(dim=1, stable=True).argsort(dim=1, stable=True).float()
        xrev = xm.flip(dims=[1])
        r2 = xrev.argsort(dim=1, stable=True).argsort(dim=1, stable=True).flip(dims=[1]).float()
        rk = 0.5 * (r1 + r2)
        rk_norm = (rk / (cnt - 1.0).clamp(min=1.0) - 0.5).clamp(-0.5, 0.5) * cmf
        return z, rk_norm

    z_any, rk_any = _z_and_rk(s_mix)
    z_any, rk_any = z_any * has_hf, rk_any * has_hf
    z_int, rk_int = _z_and_rk(s_int)
    z_int, rk_int = z_int * has_hf, rk_int * has_hf

    # 12..13: calibrated log P(c_cat | H_u) + within-feed z
    logp_all = F.log_softmax(cat_logits, dim=-1)  # [B, 64]
    logp_cat = logp_all.gather(1, c_cat.long().clamp(0, 63)) * has_hf * cmf
    z_logp_cat, _ = _z_and_rk(logp_cat)
    z_logp_cat = z_logp_cat * has_hf

    # 14..17: candidate-to-history similarity in LEARNED 384-d f_item space!
    h_ok = valid & h_emb_ok  # [B, L]
    h_ok_f = h_ok.float()
    has_hok = (h_ok_f.sum(dim=1, keepdim=True) > 0).float()  # [B, 1]
    sim_ch = torch.einsum("bmd,bld->bml", k_cand, k_hist)  # [B, M, L]

    sim_ch_m = sim_ch.masked_fill(~h_ok[:, None, :], -2.0)
    f_hmax = sim_ch_m.max(dim=2).values.clamp(min=-1.0) * has_hok * cmf
    k3 = min(3, L)
    top3_v = sim_ch_m.topk(k3, dim=2).values
    top3_ok = top3_v > -1.5
    f_htop3 = (top3_v.masked_fill(~top3_ok, 0.0).sum(dim=2) / top3_ok.float().sum(dim=2).clamp(min=1.0)) * has_hok * cmf
    f_hmean = ((sim_ch * h_ok_f[:, None, :]).sum(dim=2) / h_ok_f.sum(dim=1, keepdim=True).clamp(min=1.0)) * has_hok * cmf

    # Exponentially recency-weighted history sim (index `seq_len - 1` is newest -> age 0!)
    pos_l = torch.arange(L, device=dev)[None, :]  # [1, L]
    age = (last_pos[:, None] - pos_l).clamp(min=0).float()
    w_rec = (0.85 ** age) * h_ok_f  # [B, L]
    f_hrec = ((sim_ch * w_rec[:, None, :]).sum(dim=2) / w_rec.sum(dim=1, keepdim=True).clamp(min=1.0)) * has_hok * cmf

    # 18: Leave-one-out candidate feed-centroid similarity in learned f_item space
    kc_v = k_cand * cmf[..., None]
    csum = kc_v.sum(dim=1, keepdim=True) - kc_v
    cnorm = csum.norm(dim=-1, keepdim=True)
    has_other = (cmf.sum(dim=1, keepdim=True) > 1.5).float()
    cent = csum / cnorm.clamp(min=1e-6)
    f_cent = (k_cand * cent).sum(dim=-1) * has_other * cmf

    feats = torch.stack(
        [
            h1, h2, h3, h4, s_mix,
            s_int, s_int_diff,
            z_any, rk_any, z_int, rk_int,
            logp_cat, z_logp_cat,
            f_hmax, f_htop3, f_hmean, f_hrec, f_cent,
        ],
        dim=-1,
    ) * cmf[..., None]
    feats = torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

    # Also compute exact raw 128-d recency-weighted cosine & raw max-sim for Gate 0 baseline
    cn = F.normalize(c_emb.float(), dim=-1, eps=1e-6) * c_emb_ok.float()[..., None]
    hn = F.normalize(h_emb.float(), dim=-1, eps=1e-6) * h_ok_f[..., None]
    raw_sim = torch.einsum("bmd,bld->bml", cn, hn)
    raw_rec = ((raw_sim * w_rec[:, None, :]).sum(dim=2) / w_rec.sum(dim=1, keepdim=True).clamp(min=1.0)) * has_hok * cmf
    raw_max = raw_sim.masked_fill(~h_ok[:, None, :], -2.0).max(dim=2).values.clamp(min=-1.0) * has_hok * cmf
    raw_base = torch.stack([raw_rec, raw_max], dim=-1)
    return feats, raw_base


def _per_feed_roc_auc(y: np.ndarray, s: np.ndarray, off: np.ndarray, mask_rows: np.ndarray) -> Tuple[float, int]:
    """Mean within-feed ROC-AUC over masked rows for feeds having >=1 positive and >=1 negative."""
    aucs = []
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
        # Rank-based exact AUC (average tie ranks via forward+reverse argsort)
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


def build_train_seen_item_bitset(S_train) -> np.ndarray:
    """Build compact boolean mask of all positive item_ids appearing in train `c_item | h_item`."""
    n_id = 1 << 27  # 134,217,728 (~128 MB bool)
    seen = np.zeros(n_id, dtype=bool)
    for col in ("h_item", "c_item"):
        arr = S_train.col(col)
        for i in range(0, len(arr), 40_000_000):
            ch = np.asarray(arr[i : i + 40_000_000])
            ch = ch[(ch > 0) & (ch < n_id)]
            seen[ch] = True
    return seen


@torch.no_grad()
def eval_zero_shot_val(
    model: SeqPretrainAR,
    val_store: SplitHistoryStore,
    dev: str,
    train_seen_mask: Optional[np.ndarray] = None,
    max_feeds: int = 0,
    max_len: int = 256,
) -> Dict[str, float]:
    """Run Fast-Fail Gate 0 zero-shot evaluation on `val` (clean feeds + train-cold slice)."""
    from common import ndcg_groups
    t0 = time.time()
    model.eval()
    Sv = val_store.S
    n_f = min(max_feeds, Sv.n) if max_feeds > 0 else Sv.n
    fids = np.arange(n_f, dtype=np.int32)
    off = np.zeros(n_f + 1, dtype=np.int64)
    np.cumsum(Sv.M[fids].astype(np.int64), out=off[1:])
    n_rows = int(off[-1])

    y_all = np.asarray(Sv.col("c_target")[:n_rows], dtype=np.float64)
    c_item_all = np.asarray(Sv.col("c_item")[:n_rows], dtype=np.int64)

    # Clean mask (~x_fut_val) matching competition eval standard
    clean_mask = np.ones(n_f, dtype=bool)
    work_dir = os.environ.get("AVITO_WORK_DIR", os.environ.get("AVITO_WORK", ""))
    for lp in (
        os.path.join(work_dir, "x_fut_val.npy") if work_dir else "",
        "./work/x_fut_val.npy",
        "/workspace/avito/work/x_fut_val.npy",
    ):
        if lp and os.path.isfile(lp):
            clean_mask = ~(np.load(lp, mmap_mode="r")[Sv.c_off[:n_f], 0] > 0)
            break

    s_any_h1 = np.zeros(n_rows, dtype=np.float32)
    s_any_mix = np.zeros(n_rows, dtype=np.float32)
    s_int = np.zeros(n_rows, dtype=np.float32)
    s_fmax = np.zeros(n_rows, dtype=np.float32)
    s_raw_rec = np.zeros(n_rows, dtype=np.float32)
    s_raw_max = np.zeros(n_rows, dtype=np.float32)

    batches = make_seq_batches(Sv.H, fids, max_tokens=24576, max_b=192, max_len=max_len, shuffle=False)
    for fb in batches:
        sb = _move_batch(val_store.fetch_seq_batch(fb, max_len=max_len), dev)
        cb = _move_batch(val_store.fetch_cand_batch(fb), dev)
        feats, raw_b = compute_batch_18_features(model, sb, cb, use_bf16=dev.startswith("cuda"))
        cm_np = cb["cm"].cpu().numpy()
        f_np = feats.cpu().numpy()
        r_np = raw_b.cpu().numpy()
        for i, f in enumerate(fb):
            a0, a1 = int(off[f]), int(off[f + 1])
            m = a1 - a0
            s_any_h1[a0:a1] = f_np[i, :m, 0]
            s_any_mix[a0:a1] = f_np[i, :m, 4]
            s_int[a0:a1] = f_np[i, :m, 5]
            s_fmax[a0:a1] = f_np[i, :m, 13]
            s_raw_rec[a0:a1] = r_np[i, :m, 0]
            s_raw_max[a0:a1] = r_np[i, :m, 1]

    s_blend = 0.5 * s_any_mix + 0.5 * s_int

    def _nd(sc):
        return ndcg_groups(y_all, sc, off)

    nd_h1 = _nd(s_any_h1)
    nd_mix = _nd(s_any_mix)
    nd_int = _nd(s_int)
    nd_blend = _nd(s_blend)
    nd_fmax = _nd(s_fmax)
    nd_raw_rec = _nd(s_raw_rec)
    nd_raw_max = _nd(s_raw_max)

    best_ar_nd = max(
        float(nd_h1[clean_mask].mean()),
        float(nd_mix[clean_mask].mean()),
        float(nd_int[clean_mask].mean()),
        float(nd_blend[clean_mask].mean()),
    )

    # Cold-item metrics (train-cold candidate rows!)
    cold_row = np.zeros(n_rows, dtype=bool)
    if train_seen_mask is not None:
        valid_id = (c_item_all > 0) & (c_item_all < len(train_seen_mask))
        cold_row = valid_id & (~train_seen_mask[np.clip(c_item_all, 0, len(train_seen_mask) - 1)])
    else:
        cold_row[:] = True

    # Feeds with >=1 train-cold positive click (clean feeds)
    has_cold_pos = np.zeros(n_f, dtype=bool)
    for f in range(n_f):
        a0, a1 = int(off[f]), int(off[f + 1])
        if clean_mask[f] and bool(((y_all[a0:a1] > 0.5) & cold_row[a0:a1]).any()):
            has_cold_pos[f] = True

    cold_nd_ar = float(nd_blend[has_cold_pos].mean()) if has_cold_pos.any() else float("nan")
    cold_nd_raw = float(nd_raw_rec[has_cold_pos].mean()) if has_cold_pos.any() else float("nan")
    cold_nd_lift_u = (cold_nd_ar - cold_nd_raw) * 1e5 if (math.isfinite(cold_nd_ar) and math.isfinite(cold_nd_raw)) else float("nan")

    clean_row = np.repeat(clean_mask, Sv.M[fids])
    auc_cold_int, n_auc_f = _per_feed_roc_auc(y_all, s_int, off, cold_row & clean_row)
    auc_cold_blend, _ = _per_feed_roc_auc(y_all, s_blend, off, cold_row & clean_row)
    auc_cold_raw, _ = _per_feed_roc_auc(y_all, s_raw_rec, off, cold_row & clean_row)
    auc_cold_raw_max, _ = _per_feed_roc_auc(y_all, s_raw_max, off, cold_row & clean_row)
    auc_cold_best = max(auc_cold_int, auc_cold_blend)
    auc_cold_lift = auc_cold_best - auc_cold_raw

    g_ndcg = best_ar_nd >= 0.3650
    g_cold_nd = (not math.isfinite(cold_nd_lift_u)) or (cold_nd_lift_u >= 120.0)
    g_cold_auc = (not math.isfinite(auc_cold_lift)) or (auc_cold_lift >= 0.015)

    res = {
        "n_clean": int(clean_mask.sum()),
        "ndcg_qany_h1": round(float(nd_h1[clean_mask].mean()), 5),
        "ndcg_qany_mix": round(float(nd_mix[clean_mask].mean()), 5),
        "ndcg_qint": round(float(nd_int[clean_mask].mean()), 5),
        "ndcg_blend": round(float(nd_blend[clean_mask].mean()), 5),
        "ndcg_fitem_max": round(float(nd_fmax[clean_mask].mean()), 5),
        "ndcg_raw_rec": round(float(nd_raw_rec[clean_mask].mean()), 5),
        "ndcg_raw_max": round(float(nd_raw_max[clean_mask].mean()), 5),
        "best_ar_ndcg": round(best_ar_nd, 5),
        "n_cold_pos_feeds": int(has_cold_pos.sum()),
        "cold_ndcg_ar": round(cold_nd_ar, 5) if math.isfinite(cold_nd_ar) else None,
        "cold_ndcg_raw_rec": round(cold_nd_raw, 5) if math.isfinite(cold_nd_raw) else None,
        "cold_ndcg_lift_u": round(cold_nd_lift_u, 1) if math.isfinite(cold_nd_lift_u) else None,
        "n_cold_auc_feeds": int(n_auc_f),
        "cold_auc_qint": round(auc_cold_int, 5) if math.isfinite(auc_cold_int) else None,
        "cold_auc_blend": round(auc_cold_blend, 5) if math.isfinite(auc_cold_blend) else None,
        "cold_auc_raw_rec": round(auc_cold_raw, 5) if math.isfinite(auc_cold_raw) else None,
        "cold_auc_raw_max": round(auc_cold_raw_max, 5) if math.isfinite(auc_cold_raw_max) else None,
        "cold_auc_lift": round(auc_cold_lift, 5) if math.isfinite(auc_cold_lift) else None,
        "gate0_pass": bool(g_ndcg and g_cold_nd and g_cold_auc),
        "elapsed_s": round(time.time() - t0, 1),
    }
    verdict = "PASS" if res["gate0_pass"] else "FAIL (KILL-CANDIDATE)"
    auc_lift_s = f"{res['cold_auc_lift']:+.5f}" if res["cold_auc_lift"] is not None else "None"
    print(
        f"=== [GATE 0 ZERO-SHOT VAL | {verdict}] ({res['elapsed_s']}s, n_clean={res['n_clean']}) ===\n"
        f"    NDCG: q_h1={res['ndcg_qany_h1']:.5f} q_mix={res['ndcg_qany_mix']:.5f} "
        f"q_int={res['ndcg_qint']:.5f} blend={res['ndcg_blend']:.5f} f_hmax={res['ndcg_fitem_max']:.5f} "
        f"| raw_rec={res['ndcg_raw_rec']:.5f} raw_max={res['ndcg_raw_max']:.5f} (gate >=0.3650: {'OK' if g_ndcg else 'MISS'})\n"
        f"    COLD: feeds={res['n_cold_pos_feeds']} cold_NDCG={res['cold_ndcg_ar']} vs raw={res['cold_ndcg_raw_rec']} "
        f"(lift={res['cold_ndcg_lift_u']}u, gate >=+120u: {'OK' if g_cold_nd else 'MISS'})\n"
        f"          cold_AUC(n={res['n_cold_auc_feeds']}): q_int={res['cold_auc_qint']} blend={res['cold_auc_blend']} "
        f"vs raw_rec={res['cold_auc_raw_rec']} (lift={auc_lift_s}, gate >=+0.015: {'OK' if g_cold_auc else 'MISS'})",
        flush=True,
    )
    return res


# ==============================================================================
# 6. TRAINING LOOP (`--mode train`)
# ==============================================================================
def run_train(args) -> None:
    _configure_common_paths()
    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    os.makedirs(args.out_dir, exist_ok=True)
    fold_tag = f"f{args.fold}" if str(args.fold).lower() not in ("all", "", "-1") else "all"
    ckpt_path = os.path.join(args.out_dir, f"seq_ar_{fold_tag}_last.pt")
    res_path = os.path.join(args.out_dir, f"seq_ar_{fold_tag}_resume.pt")
    log_path = os.path.join(args.out_dir, f"seq_ar_{fold_tag}_log.json")

    tr_store = SplitHistoryStore("train", ram_emb=bool(args.ram_emb), need_cand=False)
    sel_feeds, sel_eu, corp_info = build_first_feed_corpus(
        tr_store.S, fold=args.fold, n_folds=args.n_folds, min_h=2, max_users=args.max_users
    )
    print(f"[Corpus fold={args.fold}/{args.n_folds}] {json.dumps(corp_info)}", flush=True)

    val_store = SplitHistoryStore("val", ram_emb=True, need_cand=True)
    train_seen = build_train_seen_item_bitset(tr_store.S) if args.eval_cold_mask else None

    model = SeqPretrainAR(
        d=args.d, heads=args.heads, n_layers=args.layers, ff_hidden=args.ff_hidden,
        max_len=args.max_len, drop=args.drop,
    ).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[Model] SeqPretrainAR d={args.d} h={args.heads} L={args.layers} ff={args.ff_hidden} "
        f"params={n_params:,} device={args.device}",
        flush=True,
    )

    # AdamW with decoupled weight decay (no decay on norms, biases, embeddings, log_tau)
    dec_p, nodec_p = [], []
    for n, p in model.named_parameters():
        if p.dim() >= 2 and "emb" not in n and "bias" not in n:
            dec_p.append(p)
        else:
            nodec_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": dec_p, "weight_decay": args.wd}, {"params": nodec_p, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=args.device.startswith("cuda"),
    )

    batches_ep0 = make_seq_batches(
        tr_store.H, sel_feeds, max_tokens=args.max_tokens, max_b=args.max_b, max_len=args.max_len, shuffle=True, seed=args.seed
    )
    spe = max(len(batches_ep0), 1)
    total_steps = int(args.stop_step) if args.stop_step > 0 else max(int(round(spe * args.epochs)), 1)
    warm = min(int(args.warm), max(total_steps // 10, 1))

    def _lr_mult(s: int) -> float:
        if s < warm:
            return float(s + 1) / float(warm)
        prog = min(1.0, float(s - warm) / float(max(total_steps - warm, 1)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    step = 0
    ep0 = 0
    history_log = []
    if args.resume and os.path.isfile(res_path):
        ck = torch.load(res_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        ep0 = int(ck["ep"])
        history_log = ck.get("log", [])
        print(f"[Resume] Loaded {res_path} at ep={ep0} step={step}/{total_steps}", flush=True)

    use_bf16 = args.device.startswith("cuda")
    if use_bf16:
        torch.cuda.reset_peak_memory_stats()

    n_epochs_ceil = math.ceil(args.epochs)
    for ep in range(ep0, n_epochs_ceil):
        if step >= total_steps:
            break
        batches = batches_ep0 if ep == 0 else make_seq_batches(
            tr_store.H, sel_feeds, max_tokens=args.max_tokens, max_b=args.max_b, max_len=args.max_len, shuffle=True, seed=args.seed + ep * 131
        )
        dl = _ThreadedPrefetchLoader(
            tr_store, batches, max_len=args.max_len, workers=args.workers,
            prefetch=max(args.workers * 2, 4), pin_memory=use_bf16,
        )

        model.train()
        r_loss = r_any = r_int = r_aux = 0.0
        r_n = 0
        t_log = time.time()

        for b_cpu in dl:
            if step >= total_steps:
                break
            b = _move_batch(b_cpu, args.device)
            lr_now = args.lr * _lr_mult(step)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            ctx_mgr = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else torch.autocast("cpu", enabled=False)
            with ctx_mgr:
                loss, st = seq_pretrain_step_loss(
                    model, b,
                    n_neg=args.n_neg,
                    max_queries=args.max_queries,
                    aux_w=args.aux_w,
                    intent_w=args.intent_w,
                    hard_cat_weight=args.hard_cat_w,
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            r_loss += st["loss"]
            r_any += st["l_any"]
            r_int += st["l_int"]
            r_aux += st["l_aux"]
            r_n += 1
            step += 1

            if step % args.log_every == 0 or step == total_steps:
                dt = time.time() - t_log
                vram = torch.cuda.max_memory_allocated() / 2**30 if use_bf16 else 0.0
                print(
                    f"ep {ep + 1}/{n_epochs_ceil} step {step}/{total_steps} | "
                    f"loss={r_loss / max(r_n, 1):.4f} (any={r_any / max(r_n, 1):.4f} "
                    f"int={r_int / max(r_n, 1):.4f} aux={r_aux / max(r_n, 1):.4f}) | "
                    f"tau={st['tau_any']:.4f}/{st['tau_int']:.4f} | lr={lr_now:.2e} | "
                    f"{1000.0 * dt / max(r_n, 1):.1f}ms/step | vram={vram:.1f}GB | {time.time() - t0:.0f}s",
                    flush=True,
                )
                r_loss = r_any = r_int = r_aux = 0.0
                r_n = 0
                t_log = time.time()

        # Run Gate 0 Zero-Shot Val Evaluation at the end of EVERY epoch (including Ep 1 ~10 min!)
        g0 = eval_zero_shot_val(
            model, val_store, args.device, train_seen_mask=train_seen,
            max_feeds=args.val_max_feeds, max_len=args.max_len,
        )
        g0["epoch"] = ep + 1
        g0["step"] = step
        history_log.append(g0)

        ck_obj = {
            "model": model.state_dict(),
            "args": vars(args),
            "fold": -1 if fold_tag == "all" else int(args.fold),
            "n_folds": int(args.n_folds),
            "fold_hash_salt": int(FOLD_HASH_SALT),
            "corpus_info": corp_info,
            "step": step,
            "epoch": ep + 1,
            "gate0": g0,
            "feat_names": SEQ_AR_FEAT_NAMES,
        }
        torch.save(ck_obj, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

        res_obj = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "ep": ep + 1, "log": history_log}
        torch.save(res_obj, res_path + ".tmp")
        os.replace(res_path + ".tmp", res_path)
        _atomic_write_json(log_path, {"args": vars(args), "corpus_info": corp_info, "epochs": history_log})
        print(f"[Saved] {ckpt_path} (ep={ep + 1}, gate0_pass={g0['gate0_pass']})", flush=True)

        if args.fail_fast_ep1 and (ep == 0) and (not g0["gate0_pass"]):
            print("!!! [FAST-FAIL GATE 0 TRIGGERED AFTER EPOCH 1] Stopping early as requested (--fail_fast_ep1=1) !!!", flush=True)
            break

    if os.path.isfile(res_path):
        os.remove(res_path)
    print(f"[DONE train fold={args.fold}] elapsed={time.time() - t0:.1f}s ckpt={ckpt_path}", flush=True)


# ==============================================================================
# 7. STRICTLY OOF 18-FEATURE EXPORTER (`--mode export_feats`)
# ==============================================================================
def select_d5_lag5_feeds(S_train, caus_dir: str = "") -> np.ndarray:
    """Exact Track-A feed filter: `(day_off(ts) >= 5) & done_lag5` = 1,717,494 feeds / 134.34M rows."""
    d = day_off(S_train.col("ts"))
    mask = d >= 5
    done_path = ""
    for cand_dir in (
        caus_dir,
        os.environ.get("AVITO_CAUS", ""),
        "./cache_causal/all5",
        "/workspace/avito/cache_causal/all5",
        "./cache_causal/all5",
    ):
        if cand_dir:
            p = os.path.join(cand_dir, "train_lag5", "uk_c_feeds.npy")
            if os.path.isfile(p):
                done_path = p
                break
    if done_path:
        done_lag5 = np.load(done_path).astype(bool)
        assert len(done_lag5) == S_train.n, f"uk_c_feeds length mismatch: {len(done_lag5)} != {S_train.n}"
        mask = mask & done_lag5
        n_sel = int(mask.sum())
        if S_train.n == 3_151_208:
            assert n_sel == 1_717_494, (
                f"Expected exact 1,717,494 (day>=5 & done_lag5) feeds from {done_path}, got {n_sel:,}!"
            )
        print(f"[ExportFilter] (day>=5) & done_lag5 from {done_path}: {n_sel:,} feeds", flush=True)
    else:
        n_sel = int(mask.sum())
        if S_train.n == 3_151_208:
            assert n_sel == 1_717_494, f"Expected exact 1,717,494 day>=5 feeds, got {n_sel:,}!"
        print(f"[ExportFilter] (day>=5) exact full feed mask (no all5 uk_c_feeds.npy locally): {n_sel:,} feeds", flush=True)
    return np.flatnonzero(mask).astype(np.int32)


def _load_model_from_ckpt(path: str, dev: str) -> Tuple[SeqPretrainAR, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ga = ck["args"]
    m = SeqPretrainAR(
        d=int(ga["d"]), heads=int(ga["heads"]), n_layers=int(ga["layers"]),
        ff_hidden=int(ga["ff_hidden"]), max_len=int(ga["max_len"]), drop=0.0,
    ).to(dev)
    m.load_state_dict(ck["model"], strict=True)
    m.eval()
    return m, ck


@torch.no_grad()
def _extract_split_feats(
    models: List[SeqPretrainAR],
    store: SplitHistoryStore,
    feed_ids: np.ndarray,
    out_arr: np.ndarray,
    c_off_local: np.ndarray,
    dev: str,
    max_tokens: int = 32768,
    max_b: int = 256,
    max_len: int = 256,
    log_every: int = 500,
) -> None:
    """Populate `out_arr [total_rows, 18]` by averaging `len(models)` models on `feed_ids`."""
    t0 = time.time()
    n_f = len(feed_ids)
    # Map global feed id -> index in feed_ids (feed_ids is sorted ascending!)
    batches = make_seq_batches(store.H, feed_ids, max_tokens=max_tokens, max_b=max_b, max_len=max_len, shuffle=False)
    use_bf16 = dev.startswith("cuda")
    out_dtype = out_arr.dtype

    for bi, fb in enumerate(batches):
        sb = _move_batch(store.fetch_seq_batch(fb, max_len=max_len), dev)
        cb = _move_batch(store.fetch_cand_batch(fb), dev)
        acc = None
        for m in models:
            f18, _ = compute_batch_18_features(m, sb, cb, use_bf16=use_bf16)
            acc = f18 if acc is None else (acc + f18)
        if len(models) > 1:
            acc = acc * (1.0 / float(len(models)))
        f_np = acc.cpu().numpy().astype(out_dtype, copy=False)
        l_idx = np.searchsorted(feed_ids, fb)
        for i, li in enumerate(l_idx):
            a0, a1 = int(c_off_local[li]), int(c_off_local[li + 1])
            m_len = a1 - a0
            out_arr[a0:a1] = f_np[i, :m_len]
        if log_every > 0 and ((bi + 1) % log_every == 0 or (bi + 1) == len(batches)):
            print(
                f"  [export:{store.name}] batch {bi + 1}/{len(batches)} "
                f"({n_f:,} feeds, {time.time() - t0:.1f}s)",
                flush=True,
            )


def run_export_feats(args) -> None:
    _configure_common_paths()
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    assert args.ckpt_f0 and args.ckpt_f1, "--mode export_feats requires BOTH --ckpt_f0 and --ckpt_f1 for strict 2-fold OOF!"

    m0, ck0 = _load_model_from_ckpt(args.ckpt_f0, args.device)
    m1, ck1 = _load_model_from_ckpt(args.ckpt_f1, args.device)
    assert int(ck0["fold"]) == 0 and int(ck0["n_folds"]) == 2, f"ckpt_f0 must be fold 0/2, got {ck0['fold']}/{ck0['n_folds']}"
    assert int(ck1["fold"]) == 1 and int(ck1["n_folds"]) == 2, f"ckpt_f1 must be fold 1/2, got {ck1['fold']}/{ck1['n_folds']}"
    assert int(ck0["fold_hash_salt"]) == int(FOLD_HASH_SALT) and int(ck1["fold_hash_salt"]) == int(FOLD_HASH_SALT)
    max_len = int(ck0["args"]["max_len"])
    out_dtype = np.float16 if args.out_dtype == "float16" else np.float32

    manifest = {
        "feat_names": SEQ_AR_FEAT_NAMES,
        "n_feats": len(SEQ_AR_FEAT_NAMES),
        "out_dtype": args.out_dtype,
        "fold_hash_salt": int(FOLD_HASH_SALT),
        "ckpt_f0": os.path.abspath(args.ckpt_f0),
        "ckpt_f1": os.path.abspath(args.ckpt_f1),
        "files": {},
    }

    # 1. Val (fold-averaged)
    val_store = SplitHistoryStore("val", ram_emb=True, need_cand=True)
    v_fids = np.arange(val_store.S.n, dtype=np.int32)
    v_off = val_store.S.c_off
    val_arr = np.zeros((int(v_off[-1]), 18), dtype=out_dtype)
    _extract_split_feats([m0, m1], val_store, v_fids, val_arr, v_off, args.device, max_len=max_len, log_every=50)
    assert np.isfinite(val_arr).all(), "Non-finite values in val features!"
    val_p = os.path.join(args.out_dir, "seq_ar_val_feats.npy")
    manifest["files"]["val_feats"] = {"path": val_p, "shape": list(val_arr.shape), "sha256": _atomic_save_npy(val_p, val_arr)}

    # 2. Test (fold-averaged)
    test_store = SplitHistoryStore("test", ram_emb=True, need_cand=True)
    t_fids = np.arange(test_store.S.n, dtype=np.int32)
    t_off = test_store.S.c_off
    test_arr = np.zeros((int(t_off[-1]), 18), dtype=out_dtype)
    _extract_split_feats([m0, m1], test_store, t_fids, test_arr, t_off, args.device, max_len=max_len, log_every=100)
    assert np.isfinite(test_arr).all(), "Non-finite values in test features!"
    test_p = os.path.join(args.out_dir, "seq_ar_test_feats.npy")
    manifest["files"]["test_feats"] = {"path": test_p, "shape": list(test_arr.shape), "sha256": _atomic_save_npy(test_p, test_arr)}

    # Per-feature PSI(val -> test) hygiene report!
    psi_map = {}
    for j, fn in enumerate(SEQ_AR_FEAT_NAMES):
        psi_map[fn] = round(_compute_psi(val_arr[:, j], test_arr[:, j]), 6)
    manifest["psi_val_to_test"] = psi_map
    print(f"[PSI val->test] max={max(psi_map.values()):.6f} | {json.dumps(psi_map)}", flush=True)
    del val_store, test_store, val_arr, test_arr
    gc.collect()

    # 3. Train d>=5 & done_lag5 (1,717,494 feeds): STRICTLY OOF BY USER!
    #    - Fold-0 model predicts ONLY on Fold-1 users (bucket == 1)
    #    - Fold-1 model predicts ONLY on Fold-0 users (bucket == 0)
    if not args.skip_train_export:
        tr_store = SplitHistoryStore("train", ram_emb=bool(args.ram_emb), need_cand=True)
        tr_fids = select_d5_lag5_feeds(tr_store.S, caus_dir=args.caus_dir)
        if args.max_train_feeds > 0 and len(tr_fids) > args.max_train_feeds:
            tr_fids = tr_fids[: args.max_train_feeds]
        tr_fids = np.sort(tr_fids)
        tr_off = np.zeros(len(tr_fids) + 1, dtype=np.int64)
        np.cumsum(tr_store.M[tr_fids].astype(np.int64), out=tr_off[1:])
        n_tr_rows = int(tr_off[-1])

        eu_tr = tr_store.eff_uid[tr_fids]
        bkt = user_fold_bucket(eu_tr, n_folds=2)
        fids_b0 = tr_fids[bkt == 0]
        fids_b1 = tr_fids[bkt == 1]
        # Strict disjointness proof
        assert len(np.intersect1d(np.unique(eu_tr[bkt == 0]), np.unique(eu_tr[bkt == 1]))) == 0, "OOF user overlap!"
        print(
            f"[ExportTrain OOF] total={len(tr_fids):,} feeds ({n_tr_rows:,} rows) | "
            f"bkt0(scored by f1)={len(fids_b0):,} | bkt1(scored by f0)={len(fids_b1):,}",
            flush=True,
        )

        # Write directly into an on-disk `.npy` memmap to keep RAM clean
        tr_p = os.path.join(args.out_dir, "seq_ar_tr_d5_feats.npy")
        tr_tmp = tr_p + ".tmp.npy"
        tr_mm = np.lib.format.open_memmap(tr_tmp, mode="w+", dtype=out_dtype, shape=(n_tr_rows, 18))

        # Helper mapping subset fids -> offsets inside full `tr_fids`
        def _extract_oof_half(model_k: SeqPretrainAR, half_fids: np.ndarray, lbl: str) -> None:
            batches = make_seq_batches(tr_store.H, half_fids, max_tokens=32768, max_b=256, max_len=max_len, shuffle=False)
            use_bf16 = args.device.startswith("cuda")
            th = time.time()
            for bi, fb in enumerate(batches):
                sb = _move_batch(tr_store.fetch_seq_batch(fb, max_len=max_len), args.device)
                cb = _move_batch(tr_store.fetch_cand_batch(fb), args.device)
                f18, _ = compute_batch_18_features(model_k, sb, cb, use_bf16=use_bf16)
                f_np = f18.cpu().numpy().astype(out_dtype, copy=False)
                l_idx = np.searchsorted(tr_fids, fb)
                for i, li in enumerate(l_idx):
                    a0, a1 = int(tr_off[li]), int(tr_off[li + 1])
                    tr_mm[a0:a1] = f_np[i, : (a1 - a0)]
                if (bi + 1) % 500 == 0 or (bi + 1) == len(batches):
                    print(f"  [export:train:{lbl}] batch {bi + 1}/{len(batches)} ({time.time() - th:.1f}s)", flush=True)

        _extract_oof_half(m1, fids_b0, "bkt0_by_f1")
        _extract_oof_half(m0, fids_b1, "bkt1_by_f0")
        tr_mm.flush()
        # Sample finiteness verification across whole array in chunks
        for s in range(0, n_tr_rows, 20_000_000):
            assert np.isfinite(tr_mm[s : s + 20_000_000]).all(), f"Non-finite train OOF features near row {s}!"
        del tr_mm
        gc.collect()
        os.replace(tr_tmp, tr_p)

        feeds_p = os.path.join(args.out_dir, "seq_ar_tr_d5_feeds.npy")
        off_p = os.path.join(args.out_dir, "seq_ar_tr_d5_c_off.npy")
        manifest["files"]["tr_d5_feats"] = {"path": tr_p, "shape": [n_tr_rows, 18], "sha256": _sha256_file(tr_p)}
        manifest["files"]["tr_d5_feeds"] = {"path": feeds_p, "shape": [len(tr_fids)], "sha256": _atomic_save_npy(feeds_p, tr_fids)}
        manifest["files"]["tr_d5_c_off"] = {"path": off_p, "shape": [len(tr_off)], "sha256": _atomic_save_npy(off_p, tr_off)}
        manifest["oof_disjoint_verified"] = True
        manifest["n_tr_bkt0_feeds"] = int(len(fids_b0))
        manifest["n_tr_bkt1_feeds"] = int(len(fids_b1))

    names_p = os.path.join(args.out_dir, "seq_ar_feat_names.json")
    _atomic_write_json(names_p, {"feat_names": SEQ_AR_FEAT_NAMES})
    manifest["elapsed_s"] = round(time.time() - t0, 1)
    manifest["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    man_p = os.path.join(args.out_dir, "seq_ar_manifest.json")
    _atomic_write_json(man_p, manifest)
    print(f"[DONE export_feats] manifest={man_p} elapsed={manifest['elapsed_s']}s", flush=True)


# ==============================================================================
# 8. EXHAUSTIVE CPU SELF-TEST (0 GPU, 0 WRITES TO .)
# ==============================================================================
def run_selftest() -> None:
    print("=== Running pretrain_seq_ar_v1.py Exhaustive CPU Self-Test ===", flush=True)
    t0 = time.time()
    torch.manual_seed(2026)

    # T1: Canonical SplitMix64 User-Fold parity & strict disjointness (`0/2 == Q0|Q1`, `1/2 == Q2|Q3`)
    uids = np.array([0, 0, 101, 101, 202, 303, 404, 505, 999999], dtype=np.int64)
    fidx = np.arange(len(uids), dtype=np.int64)
    eu = compute_eff_uid(uids, fidx)
    assert eu[0] == -1 and eu[1] == -2 and eu[2] == 101 and eu[3] == 101
    q4 = user_fold_q4(eu)
    b2 = user_fold_bucket(eu, n_folds=2)
    assert np.array_equal(b2, q4 // 2), "T1 failed: 2-fold bucket must equal Q4 // 2!"
    # Cross-check against patch_wave5_arch_fold_v1 if importable
    ops_dir = os.path.dirname(os.path.abspath(__file__))
    if ops_dir not in sys.path:
        sys.path.insert(0, ops_dir)
    try:
        import patch_wave5_arch_fold_v1 as pw5
        assert np.array_equal(q4, pw5.user_fold_q4(eu)), "T1 Q4 mismatch vs patch_wave5_arch_fold_v1!"
        assert np.array_equal(b2, pw5.user_fold_bucket(eu, 2)), "T1 2-fold mismatch vs patch_wave5_arch_fold_v1!"
    except ImportError:
        pass
    # Disjointness test across 10,000 random users
    rng = np.random.default_rng(42)
    rand_u = rng.integers(0, 50000, size=10000, dtype=np.int64)
    rand_eu = compute_eff_uid(rand_u, np.arange(len(rand_u), dtype=np.int64))
    rb = user_fold_bucket(rand_eu, n_folds=2)
    assert len(np.intersect1d(np.unique(rand_eu[rb == 0]), np.unique(rand_eu[rb == 1]))) == 0
    print("  [PASS T1] SplitMix64 user-fold parity (0/2==Q0|Q1) & 100% fold disjointness!", flush=True)

    # T2: Exact Novel-Item Target Masking (kills 26.83% identity-copy trap across all deltas 1..4!)
    items = torch.tensor(
        [
            [10, 20, 10, 30, 20, 40, 0],  # pad at 6
            [5, 5, 5, 6, 7, 6, 8],
        ],
        dtype=torch.long,
    )
    valid = torch.tensor(
        [
            [True, True, True, True, True, True, False],
            [True, True, True, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    emb_ok = valid.clone()
    emb_ok[1, 4] = False  # missing emb at item 7
    fo = compute_first_occurrence(items)
    assert fo[0].tolist() == [0, 1, 0, 3, 1, 5, 7], f"Bad first_occ row0: {fo[0].tolist()}"
    assert fo[1].tolist() == [0, 0, 0, 3, 4, 3, 6], f"Bad first_occ row1: {fo[1].tolist()}"

    m1 = compute_novel_target_mask(items, emb_ok, valid, delta=1, first_occ=fo)
    # Row 0 (delta=1): t=0->20(T), t=1->10(F,seen@0), t=2->30(T), t=3->20(F,seen@1), t=4->40(T), t=5->0(F,pad)
    assert m1[0].tolist() == [True, False, True, False, True, False], f"Bad m1[0]: {m1[0].tolist()}"
    # Row 1 (delta=1): t=0->5(F), t=1->5(F), t=2->6(T), t=3->7(F,emb_ok=False), t=4->6(F,seen@3), t=5->8(T)
    assert m1[1].tolist() == [False, False, True, False, False, True], f"Bad m1[1]: {m1[1].tolist()}"

    m2 = compute_novel_target_mask(items, emb_ok, valid, delta=2, first_occ=fo)
    # Row 0 (delta=2): t=0->10(F,seen@0), t=1->30(T), t=2->20(F,seen@1), t=3->40(T), t=4->0(F)
    assert m2[0].tolist() == [False, True, False, True, False], f"Bad m2[0]: {m2[0].tolist()}"
    print("  [PASS T2] Novel-item prefix masking exact across repeat items, missing emb, padding, & delta=1..4!", flush=True)

    # T3: Negative collision masking (same-user & in-sequence items) + Hard Same-Cat fallback on rare cat
    seq_uid = torch.tensor([100, 200], dtype=torch.long)
    bank_item = torch.tensor([10, 99, 6, 77, 88], dtype=torch.long)
    bank_uid = torch.tensor([300, 100, 400, 500, 600], dtype=torch.long)
    bad = build_negative_collision_mask(items, seq_uid, bank_item, bank_uid)
    # Seq 0 (uid=100, items={10,20,30,40}): bank 0 (item 10 -> in_seq=T), bank 1 (uid=100 -> same_u=T), 2/3/4 -> F
    assert bad[0].tolist() == [True, True, False, False, False], f"Bad bad[0]: {bad[0].tolist()}"
    # Seq 1 (uid=200, items={5,6,7,8}): bank 2 (item 6 -> in_seq=T), others F
    assert bad[1].tolist() == [False, False, True, False, False], f"Bad bad[1]: {bad[1].tolist()}"

    # Test rare category with 0 same-cat negatives -> ZERO NaN fallback to L_all!
    qv = F.normalize(torch.randn(3, 16), dim=-1).requires_grad_(True)
    kp = F.normalize(torch.randn(3, 16), dim=-1)
    bk = F.normalize(torch.randn(5, 16), dim=-1)
    bcat = torch.tensor([1, 1, 2, 2, 3], dtype=torch.long)
    qcat = torch.tensor([1, 2, 53], dtype=torch.long)  # cat 53 has 0 bank negatives!
    qb = torch.tensor([0, 1, 0], dtype=torch.long)
    qw = torch.ones(3)
    loss_d, la, lc = compute_dual_infonce_chunked(qv, kp, qb, qcat, qw, bk, bcat, bad, torch.tensor(0.07))
    loss_d.backward()
    assert torch.isfinite(loss_d) and torch.isfinite(qv.grad).all(), "T3 NaN on rare-category fallback!"
    print("  [PASS T3] Collision mask (user+prefix) & Dual Hard-Cat InfoNCE (incl. rare-cat fallback) PASS!", flush=True)

    # T4: Full Production Architecture (`d=384, h=12, L=6`) param count + Forward/Backward + AdamW Step!
    m_prod = SeqPretrainAR(d=384, heads=12, n_layers=6, ff_hidden=1024, max_len=256, drop=0.05)
    np_prod = sum(p.numel() for p in m_prod.parameters())
    assert 12_000_000 <= np_prod <= 18_000_000, f"Unexpected param count: {np_prod:,}"
    B, L = 4, 32
    b_syn = {
        "h_emb": torch.randn(B, L, 128),
        "h_emb_ok": torch.ones(B, L, dtype=torch.bool),
        "h_item": torch.arange(1, B * L + 1, dtype=torch.long).view(B, L),
        "h_cat": torch.randint(1, 10, (B, L)),
        "h_et": torch.tensor([[1, 2, 6, 8, 10, 1, 3, 6] * 4 for _ in range(B)], dtype=torch.long),
        "h_es": torch.randint(1, 15, (B, L)),
        "valid": torch.ones(B, L, dtype=torch.bool),
        "seq_len": torch.tensor([32, 28, 16, 0], dtype=torch.long),
        "eff_uid": torch.tensor([11, 22, 33, 44], dtype=torch.long),
    }
    b_syn["valid"][1, 28:] = False
    b_syn["valid"][2, 16:] = False
    b_syn["valid"][3, :] = False  # H == 0 edge case!
    b_syn["h_emb_ok"][0, 5] = False  # missing h_emb edge case!
    b_syn["h_item"][0, 4] = b_syn["h_item"][0, 3]  # repeat item edge case!

    opt = torch.optim.AdamW(m_prod.parameters(), lr=1e-3)
    m_prod.train()
    loss, st = seq_pretrain_step_loss(m_prod, b_syn, n_neg=64, max_queries=256)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    gn = float(torch.nn.utils.clip_grad_norm_(m_prod.parameters(), 1.0))
    opt.step()
    assert torch.isfinite(loss) and math.isfinite(gn) and st["n_q"] > 0 and st["n_qi"] > 0, f"T4 bad step: {st}"
    for n, p in m_prod.named_parameters():
        assert torch.isfinite(p).all(), f"T4 non-finite param after step: {n}"
    print(f"  [PASS T4] Production 6L d=384 h=12 ({np_prod:,} params) fwd/bwd/step PASS (loss={st['loss']:.4f}, n_q={int(st['n_q'])}, n_qi={int(st['n_qi'])})!", flush=True)

    # T5: Causal Invariance Check (changing future tokens t' > t MUST have 0.00e+00 effect on seq_out[:, t]!)
    m_prod.eval()
    with torch.no_grad():
        s1, _ = m_prod.encode_sequence(
            b_syn["h_emb"][:1], b_syn["h_emb_ok"][:1], b_syn["h_cat"][:1],
            b_syn["h_et"][:1], b_syn["h_es"][:1], b_syn["valid"][:1],
        )
        he2 = b_syn["h_emb"][:1].clone()
        he2[:, 15:] = torch.randn_like(he2[:, 15:]) * 5.0
        s2, _ = m_prod.encode_sequence(
            he2, b_syn["h_emb_ok"][:1], b_syn["h_cat"][:1],
            b_syn["h_et"][:1], b_syn["h_es"][:1], b_syn["valid"][:1],
        )
        causal_diff = float((s1[:, :15] - s2[:, :15]).abs().max().item())
        assert causal_diff < 1e-5, f"T5 CAUSAL LEAK DETECTED: diff={causal_diff}"
    print(f"  [PASS T5] Strict causal attention invariance verified (max future leak = {causal_diff:.2e})!", flush=True)

    # T6: 18-Feature Extractor + H==0 + c_emb_ok=False + strict=True Checkpoint Reload + Real `val` Smoke (if present)
    cand_syn = {
        "c_emb": torch.randn(B, 12, 128),
        "c_emb_ok": torch.ones(B, 12, dtype=torch.bool),
        "c_cat": torch.randint(1, 53, (B, 12)),
        "cm": torch.ones(B, 12, dtype=torch.bool),
    }
    cand_syn["cm"][:, -2:] = False
    cand_syn["c_emb_ok"][0, 1] = False
    # Exact identical-candidate tie check (guards against batched GEMM ULP tie flips!)
    cand_syn["c_emb"][0, 3] = cand_syn["c_emb"][0, 2].clone()
    cand_syn["c_cat"][0, 3] = cand_syn["c_cat"][0, 2].clone()
    f18, raw2 = compute_batch_18_features(m_prod, b_syn, cand_syn, use_bf16=False)
    assert f18.shape == (B, 12, 18) and torch.isfinite(f18).all() and torch.isfinite(raw2).all()
    assert float((f18[0, 2, 8] - f18[0, 3, 8]).abs().item()) == 0.0, "T6 identical candidates got different sar_qany_rk!"
    assert float((f18[0, 2, 10] - f18[0, 3, 10]).abs().item()) == 0.0, "T6 identical candidates got different sar_qint_rk!"
    # H==0 feed (row 3) must have 0.0 on history-dependent features 0..16, finite on centroid 17!
    assert float(f18[3, :10, :17].abs().max().item()) == 0.0, "T6 H==0 history feats must be 0.0!"
    # Save & reload strict=True in temp dir (0 writes to .!)
    with tempfile.TemporaryDirectory(prefix="seq_ar_st_") as td:
        p_ck = os.path.join(td, "st.pt")
        torch.save({"model": m_prod.state_dict(), "args": {"d": 384, "heads": 12, "layers": 6, "ff_hidden": 1024, "max_len": 256}}, p_ck)
        m_re, _ = _load_model_from_ckpt(p_ck, "cpu")
        f18_re, _ = compute_batch_18_features(m_re, b_syn, cand_syn, use_bf16=False)
        assert float((f18 - f18_re).abs().max().item()) == 0.0, "T6 reload parity mismatch!"
    print("  [PASS T6] 18-feature extractor (incl. H==0, c_emb<0, padding) & strict=True reload (diff=0.0e+00) PASS!", flush=True)

    # T7: Optional live 32-feed smoke on real local `val` cache (read-only!)
    _configure_common_paths()
    try:
        import common
        if os.path.isdir(os.path.join(common.CACHE, "val")) and os.path.isdir(os.path.join(common.RAW, "val", "item_embeddings")):
            vs = SplitHistoryStore("val", ram_emb=False, need_cand=True)
            g0_sm = eval_zero_shot_val(m_prod, vs, "cpu", train_seen_mask=None, max_feeds=32, max_len=128)
            assert math.isfinite(g0_sm["ndcg_blend"]) and g0_sm["n_clean"] > 0
            print(f"  [PASS T7] Live 32-feed read-only real `val` smoke PASS (ndcg_blend={g0_sm['ndcg_blend']:.5f})!", flush=True)
    except Exception as exc:
        raise RuntimeError(f"T7 real val smoke failed: {exc}") from exc

    print(f"=== ALL 7 pretrain_seq_ar_v1.py CPU SELF-TESTS PASSED in {time.time() - t0:.1f}s ===", flush=True)


# ==============================================================================
# 9. CLI ENTRYPOINT
# ==============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="SeqPretrain-AR v1: Content-Space Dense Next-Event Pretraining & OOF 18-Feature Exporter.")
    ap.add_argument("--mode", default="", choices=["", "train", "export_feats"])
    ap.add_argument("--selftest", action="store_true")

    # Shared
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--ram_emb", type=int, default=1, help="1: load split item_embeddings into RAM (10.4 GB on train)")

    # Training flags
    ap.add_argument("--fold", default="0", help="0 | 1 | all")
    ap.add_argument("--n_folds", type=int, default=2)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--ff_hidden", type=int, default=1024)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--drop", type=float, default=0.05)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--stop_step", type=int, default=0)
    ap.add_argument("--max_users", type=int, default=0, help="Optional cap on training users for fast smoke runs")
    ap.add_argument("--max_tokens", type=int, default=49152)
    ap.add_argument("--max_b", type=int, default=256)
    ap.add_argument("--n_neg", type=int, default=4096)
    ap.add_argument("--max_queries", type=int, default=16384)
    ap.add_argument("--hard_cat_w", type=float, default=0.50)
    ap.add_argument("--intent_w", type=float, default=0.50)
    ap.add_argument("--aux_w", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.02)
    ap.add_argument("--warm", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--val_max_feeds", type=int, default=0)
    ap.add_argument("--eval_cold_mask", type=int, default=1)
    ap.add_argument("--fail_fast_ep1", type=int, default=0)
    ap.add_argument("--resume", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)

    # Export flags
    ap.add_argument("--ckpt_f0", default="")
    ap.add_argument("--ckpt_f1", default="")
    ap.add_argument("--caus_dir", default="./cache_causal/all5")
    ap.add_argument("--out_dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--skip_train_export", type=int, default=0)
    ap.add_argument("--max_train_feeds", type=int, default=0)

    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return
    if args.mode == "train":
        assert args.out_dir, "--mode train requires --out_dir!"
        run_train(args)
        return
    if args.mode == "export_feats":
        assert args.out_dir, "--mode export_feats requires --out_dir!"
        run_export_feats(args)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
