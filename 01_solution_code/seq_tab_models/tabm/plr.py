"""Train-only Piecewise-Linear Embeddings (PLR) and continuous feature extraction for TabM-PLR.

Strictly guarantees:
  1. Zero ``val`` / ``test`` / ``all5`` / ``gap14`` touch during ``fit_plr_quantiles``,
     with explicit path rejection (`LeakageDetectedError`) and SplitMix64 ``user_fold`` filtering.
  2. Canonical sorted non-``feed_level`` extra-store ordering across ``fit_plr_quantiles``
     and runtime forward passes, with dynamic config-driven masking (``0%`` at ``eval()``).
  3. Step-0 NaN-freedom (``0.0 * NaN = NaN`` backward guard) and exact ``0.0`` pad isolation.
  4. ``O(1)``-in-``B`` vectorized cumulative-vertex PLR lookup algebraically equivalent (<1e-5)
     to ``SiLU(Linear(B, d_e)(PLE(x)))``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def ensure_seq_tab_paths() -> Tuple[Path, Path]:
    """Ensure ``ranker_core`` (package root) and ``seq_tab_models`` resolve without shadowing."""
    seq_tab_root = Path(__file__).resolve().parents[1]
    seq_tab_parent = seq_tab_root.parent

    candidates: List[Path] = []
    env_root = os.environ.get("RANKER_CORE_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root))
    candidates.extend(
        [
            seq_tab_parent / "ranker_core",
            seq_tab_parent / "avito" / "ranker_core",
            Path("/workspace/avito/ranker_core"),
            Path("/workspace/avito"),
        ]
    )

    avito_repo: Optional[Path] = None
    for cand in candidates:
        if (cand / "ranker_core" / "__init__.py").is_file():
            avito_repo = cand
            break
    if avito_repo is None:
        raise ImportError(
            "Unable to locate ranker_core package root (expected ranker_core/__init__.py in one of "
            f"{[str(c) for c in candidates]})."
        )

    existing_mod = sys.modules.get("ranker_core")
    if existing_mod is not None and getattr(existing_mod, "__file__", None) is None:
        del sys.modules["ranker_core"]

    for p_str in (str(seq_tab_parent), str(seq_tab_root), str(avito_repo)):
        if p_str in sys.path:
            sys.path.remove(p_str)
    # Prepend avito_repo first so `import ranker_core` resolves to the real package, not workspace subdir.
    sys.path.insert(0, str(seq_tab_parent))
    sys.path.insert(0, str(seq_tab_root))
    sys.path.insert(0, str(avito_repo))
    return seq_tab_root, avito_repo


ensure_seq_tab_paths()

from ranker_core.core.config import BehManifoldConfig, ExperimentConfig, ExtraFeatureConfig  # noqa: E402
from ranker_core.core.types import (  # noqa: E402
    ContractViolationError,
    LeakageDetectedError,
    SchemaError,
    compute_caus_dim,
)
from ranker_core.models.layers import N_F2, N_SIM, N_SIMX, fp32_autocast_disabled  # noqa: E402
from ranker_core.data.batcher import (  # noqa: E402
    BatchTransfer,
    FeedDataset,
    GpuEmbeddingTable,
    make_loader,
)
from ranker_core.data.beh_store import MultiBehRouter  # noqa: E402
from ranker_core.data.feature_store import (  # noqa: E402
    CausalBlockStore,
    ExtraFeatureStore,
    compute_or_load_stats,
)
from ranker_core.data.split import SplitStore, user_fold_mask  # noqa: E402
from ranker_core.models.inputs import InputEncoder  # noqa: E402


_FORBIDDEN_QUANTILE_TOKENS: Tuple[str, ...] = (
    "val",
    "test",
    "inval",
    "all5",
    "gap14",
    "preal",
    "prealold",
    "prealgap",
    "beh_val",
    "beh_test",
)

D_SKIP: int = 20
DEFAULT_PLR_BINS: int = 24
DEFAULT_PLR_DIM: int = 16


def assert_train_only_path(path: Union[str, Path], *, context: str = "quantile_fit") -> Path:
    """Fail closed if any input path references val/test/all5/gap14 splits or tables."""
    raw_str = str(path).strip()
    if not raw_str:
        return Path(raw_str)
    p = Path(raw_str)
    # Inspect the last 3 path segments + stem tokens to avoid false positives on parent system paths.
    tail_parts = [part.lower() for part in p.parts[-3:]]
    tokens: List[str] = []
    for part in tail_parts:
        tokens.extend(tok for tok in re.split(r"[/\\._\-]+", part) if tok)

    for tok in tokens:
        if tok in _FORBIDDEN_QUANTILE_TOKENS or tok.startswith("beh_val") or tok.startswith("beh_test"):
            raise LeakageDetectedError(
                f"[{context}] Train-only guard rejected forbidden non-train path token {tok!r} in {raw_str!r}"
            )
    joined_tail = "/".join(tail_parts)
    if any(m in joined_tail for m in ("/val/", "/test/", "/inval/", "/all5/", "/gap14/", "beh_val_", "beh_test")):
        raise LeakageDetectedError(
            f"[{context}] Train-only guard rejected non-train split reference in {raw_str!r}"
        )
    return p


def safe_signed_log1p(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Compute NaN-safe ``sign(x) * log1p(|x|)`` strictly zeroed where ``~valid``."""
    v_f = valid.float()
    x_clean = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0) * v_f
    return (torch.sign(x_clean) * torch.log1p(torch.abs(x_clean))) * v_f


def active_beh_configs(config: ExperimentConfig) -> Tuple[BehManifoldConfig, ...]:
    """Return configured behavioral manifolds with non-empty ``dir_path`` in config order."""
    return tuple(bm for bm in config.beh_manifolds if bm.dir_path.strip())


def canonical_extra_configs(config: ExperimentConfig) -> Tuple[ExtraFeatureConfig, ...]:
    """Return non-``feed_level`` extra feature configs sorted canonically by ``name``."""
    return tuple(
        sorted(
            (ef for ef in config.extra_features if (not ef.feed_level) and ef.dir_path.strip()),
            key=lambda e: e.name,
        )
    )


@dataclass(frozen=True)
class TabMFeatureSchema:
    """Canonical schema of TabM-PLR continuous inputs and unbinned skip connections."""

    n_plr: int
    d_skip: int
    caus_dim: int
    nums_tail_dim: int
    k_beh: int
    extra_feature_names: Tuple[str, ...]
    extra_dims: Tuple[Tuple[str, int], ...]
    feature_names: Tuple[str, ...]
    skip_names: Tuple[str, ...]

    def to_metadata(self) -> Dict[str, Any]:
        return {
            "n_plr": self.n_plr,
            "d_skip": self.d_skip,
            "caus_dim": self.caus_dim,
            "nums_tail_dim": self.nums_tail_dim,
            "k_beh": self.k_beh,
            "extra_feature_names": list(self.extra_feature_names),
            "extra_dims": [[n, int(d)] for n, d in self.extra_dims],
            "feature_names": list(self.feature_names),
            "skip_names": list(self.skip_names),
        }


def describe_tabm_feature_schema(
    config: ExperimentConfig,
    *,
    caus_dim: Optional[int] = None,
    extra_dims: Optional[Mapping[str, int]] = None,
    extra_stores: Sequence[Any] = (),
) -> TabMFeatureSchema:
    """Build deterministic continuous feature schema from ``ExperimentConfig`` and store widths."""
    nums_tail_dim = int(N_SIM + (N_SIMX if config.model.simx else 0) + (N_F2 if config.model.feat2 else 0))

    if caus_dim is not None:
        eff_caus_dim = int(caus_dim)
    elif config.causal.enabled:
        eff_caus_dim = int(
            config.causal.expected_caus_dim
            if config.causal.expected_caus_dim > 0
            else compute_caus_dim(config.causal.blocks)
        )
    else:
        eff_caus_dim = 0

    beh_cfgs = active_beh_configs(config)
    k_beh = len(beh_cfgs)

    store_dim_map: Dict[str, int] = {}
    for st in extra_stores:
        sname = getattr(st, "name", None)
        sdim = getattr(st, "dim", None)
        if isinstance(sname, str) and sdim is not None:
            store_dim_map[sname] = int(sdim)
    if extra_dims:
        for k, v in extra_dims.items():
            store_dim_map[str(k)] = int(v)

    sorted_extras = canonical_extra_configs(config)
    resolved_extras: List[Tuple[str, int]] = []
    for ef in sorted_extras:
        if ef.name not in store_dim_map:
            # Infer column width cleanly from train extra .npy header without reading val/test.
            tmp_st = ExtraFeatureStore(ef)
            handle = tmp_st.open_split("train", regime="train")
            try:
                store_dim_map[ef.name] = int(handle.dim)
            finally:
                tmp_st.close()
        resolved_extras.append((ef.name, int(store_dim_map[ef.name])))

    names: List[str] = []
    for i in range(5):
        names.append(f"f_raw_{i}")
    for i in range(5):
        names.append(f"f_ctr_{i}")
    names.extend(
        [
            "hs_max",
            "hs_mean",
            "hs_deep_64p",
            "hs_exp64",
            "sim2_max",
            "sim2_deep_64p",
            "sim_u",
            "log1p_cn",
        ]
    )
    for j in range(5, 5 + nums_tail_dim):
        names.append(f"nums_{j}")
    for i, bm in enumerate(beh_cfgs):
        pfx = f"beh{i}_{bm.name}"
        names.extend(
            [
                f"{pfx}_sim_max",
                f"{pfx}_sim_mean",
                f"{pfx}_sim_last",
                f"{pfx}_u_rec6",
                f"{pfx}_sim_rec16",
                f"{pfx}_sim_exp",
                f"{pfx}_sim_std",
                f"{pfx}_log1p_c_deg",
                f"{pfx}_log1p_hb_cnt",
            ]
        )
    for c in range(eff_caus_dim):
        names.append(f"ca_{c}")
    for ename, edim in resolved_extras:
        for k in range(edim):
            names.append(f"extra_{ename}_{k}")

    skip_names = tuple(names[:18] + ["skip_beh0_sim_max", "skip_beh0_u_rec6"])
    return TabMFeatureSchema(
        n_plr=len(names),
        d_skip=D_SKIP,
        caus_dim=eff_caus_dim,
        nums_tail_dim=nums_tail_dim,
        k_beh=k_beh,
        extra_feature_names=tuple(n for n, _ in resolved_extras),
        extra_dims=tuple(resolved_extras),
        feature_names=tuple(names),
        skip_names=skip_names,
    )


def _masked_stats_1d(
    vals: torch.Tensor,
    mask: torch.Tensor,
    *,
    exp_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute masked (max, mean, std, exp_mean, has_any) across trailing axis ``H`` in FP32."""
    b, m, h = vals.shape
    dev = vals.device
    if h == 0:
        z = torch.zeros((b, m), dtype=torch.float32, device=dev)
        f = torch.zeros((b, m), dtype=torch.bool, device=dev)
        return z, z, z, z, f

    m_f = mask.float()
    v_safe = torch.nan_to_num(vals.float(), nan=0.0, posinf=0.0, neginf=0.0) * m_f
    has_any = mask.any(dim=-1)
    cnt = m_f.sum(dim=-1).clamp(min=1.0)

    v_mean = v_safe.sum(dim=-1) / cnt
    v_mean = torch.where(has_any, v_mean, torch.zeros_like(v_mean))

    diff = (v_safe - v_mean.unsqueeze(-1)) * m_f
    has_two = m_f.sum(dim=-1) >= 2.0
    v_std = torch.sqrt((diff * diff).sum(dim=-1) / cnt + 1e-12)
    v_std = torch.where(has_two, v_std, torch.zeros_like(v_std))

    v_neg = v_safe.masked_fill(~mask, -1e9)
    v_max = torch.where(has_any, v_neg.max(dim=-1).values, torch.zeros_like(v_mean))

    if exp_weights is not None:
        w = exp_weights.view(1, 1, h).float() * m_f
        w_sum = w.sum(dim=-1).clamp(min=1e-12)
        v_exp = (v_safe * w).sum(dim=-1) / w_sum
        v_exp = torch.where(has_any, v_exp, torch.zeros_like(v_mean))
    else:
        v_exp = v_mean

    return v_max, v_mean, v_std, v_exp, has_any


def _extract_c_deg(
    batch: Mapping[str, Any],
    manifold_idx: int,
    cm: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract behavioral candidate degree safely without mutating missingness."""
    beh_batch = batch.get("beh")
    c_deg_raw: Optional[torch.Tensor] = None
    if isinstance(beh_batch, (list, tuple)) and manifold_idx < len(beh_batch):
        bitem = beh_batch[manifold_idx]
        if isinstance(bitem, Mapping):
            c_deg_raw = bitem.get("c_deg")
    if c_deg_raw is None:
        sfx = "" if manifold_idx == 0 else str(manifold_idx + 1)
        legacy = batch.get(f"c_beh{sfx}_deg")
        if isinstance(legacy, torch.Tensor):
            c_deg_raw = legacy

    if c_deg_raw is None:
        zeros = torch.zeros_like(cm, dtype=torch.float32)
        false_m = torch.zeros_like(cm, dtype=torch.bool)
        return zeros, false_m

    fin = torch.isfinite(c_deg_raw) & cm
    safe = torch.nan_to_num(c_deg_raw.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0) * fin.float()
    return torch.log1p(safe) * fin.float(), fin


def _causal_effective_and_mask(
    batch: Mapping[str, Any],
    enc_ctx: Mapping[str, Any],
    config: ExperimentConfig,
    cm: torch.Tensor,
    *,
    caus_enc: Optional[Any] = None,
    caus_dim: int = 0,
    training: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply identical causal drop rules (BD_ALWAYS_15, bd_p, prv_drop) with 0% eval masking."""
    b, m = cm.shape
    dev = cm.device
    if caus_dim == 0 or not config.causal.enabled:
        return (
            torch.zeros((b, m, 0), dtype=torch.float32, device=dev),
            torch.zeros((b, m, 0), dtype=torch.bool, device=dev),
        )

    ca_raw = batch.get("ca")
    if ca_raw is None:
        return (
            torch.zeros((b, m, caus_dim), dtype=torch.float32, device=dev),
            torch.ones((b, m, caus_dim), dtype=torch.bool, device=dev),
        )

    ca_f = ca_raw.float()
    if ca_f.shape[-1] != caus_dim:
        raise ContractViolationError(
            f"Causal feature width mismatch: batch ca has {ca_f.shape[-1]}, expected {caus_dim}"
        )

    valid = cm.unsqueeze(-1) & torch.isfinite(ca_f)

    # 1) Always-dropped baseline blocks (BD_ALWAYS_15 + config.causal.drop_cols + opt-in HIV_POP_LIGHT) in both train and eval.
    if caus_enc is not None:
        bd_always_idx = getattr(caus_enc, "bd_always_idx", None)
        if isinstance(bd_always_idx, torch.Tensor) and bd_always_idx.numel() > 0:
            valid = valid.clone()
            valid[:, :, bd_always_idx.to(dev)] = False
        pop_light_idx = getattr(caus_enc, "pop_light_idx", None)
        if isinstance(pop_light_idx, torch.Tensor) and pop_light_idx.numel() > 0:
            valid = valid.clone()
            valid[:, :, pop_light_idx.to(dev)] = False

        # 2) Train-only stochastic block/feature masking (`0%` at eval or when synced masks already applied!).
        if training and not bool(batch.get("_tabm_synced_masks", False)):
            bd_p = float(config.causal.bd_p)
            bd_spans = getattr(caus_enc, "bd_block_spans", ())
            if bd_p > 0.0 and bd_spans:
                valid = valid.clone()
                for s, e in bd_spans:
                    if e > s:
                        keep = (torch.rand((b, 1, 1), device=dev) >= bd_p).expand(b, m, e - s)
                        valid[:, :, s:e] = valid[:, :, s:e] & keep

            prv_drop = float(config.causal.prv_drop)
            prv_idx = getattr(caus_enc, "prv_drop_idx", None)
            if prv_drop > 0.0 and isinstance(prv_idx, torch.Tensor) and prv_idx.numel() > 0:
                prv_mode = str(getattr(caus_enc, "prv_drop_mode", config.causal.prv_drop_mode))
                valid = valid.clone()
                if prv_mode in ("feed", "f5_feed"):
                    p_feed = torch.rand((b, 1), device=dev) * prv_drop
                    rdrop = (torch.rand((b, 1), device=dev) < p_feed).expand(b, m)
                elif prv_mode == "zc_horizon":
                    # Sample closing horizon H_feed in [2h, 72h] (log-uniform) for prv_drop feeds;
                    # mask future-sensor cols whenever f5n_dt > H_feed (inputs.py:274-285).
                    apply_h = torch.rand((b, 1), device=dev) < prv_drop
                    f5n_dt_idx = int(getattr(caus_enc, "f5n_dt_idx", -1))
                    if 0 <= f5n_dt_idx < caus_dim:
                        f5n_dt = ca_f[:, :, f5n_dt_idx]
                        log_h = math.log(2.0) + torch.rand((b, 1), device=dev) * (math.log(72.0) - math.log(2.0))
                        h_cut = torch.exp(log_h)
                        rdrop = apply_h & ((~torch.isfinite(f5n_dt)) | (f5n_dt > h_cut))
                    else:
                        rdrop = apply_h.expand(b, m)
                else:
                    p_feed = torch.rand((b, 1), device=dev) * prv_drop
                    rdrop = torch.rand((b, m), device=dev) < p_feed
                rdrop = rdrop & cm
                if rdrop.any():
                    keep_p = (~rdrop).unsqueeze(-1).expand(b, m, int(prv_idx.numel()))
                    valid[:, :, prv_idx.to(dev)] = valid[:, :, prv_idx.to(dev)] & keep_p

            if bool(config.causal.grad_mask_rf0) and "rf" in batch and isinstance(batch["rf"], torch.Tensor):
                rf_b = batch["rf"].to(dev).bool().view(b, 1, 1)
                if not bool(rf_b.all()):
                    valid = valid & rf_b

    x_ca = safe_signed_log1p(ca_f, valid)
    return x_ca, (~valid)


def _extra_effective_and_mask(
    batch: Mapping[str, Any],
    sorted_extras: Sequence[ExtraFeatureConfig],
    extra_dims: Mapping[str, int],
    cm: torch.Tensor,
    *,
    training: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather canonical sorted non-``feed_level`` extras with dynamic config masking."""
    b, m = cm.shape
    dev = cm.device
    if not sorted_extras:
        return (
            torch.zeros((b, m, 0), dtype=torch.float32, device=dev),
            torch.zeros((b, m, 0), dtype=torch.bool, device=dev),
        )

    raw_dict = batch.get("extra_feats")
    if raw_dict is None:
        raw_dict = batch.get("extra") or {}
    xs: List[torch.Tensor] = []
    misses: List[torch.Tensor] = []

    eff_tr_stoch = bool(training) and not bool(batch.get("_tabm_synced_masks", False))
    for ef in sorted_extras:
        k_dim = int(extra_dims[ef.name])
        t = raw_dict.get(ef.name) if isinstance(raw_dict, Mapping) else None
        if t is None:
            xs.append(torch.zeros((b, m, k_dim), dtype=torch.float32, device=dev))
            misses.append(torch.ones((b, m, k_dim), dtype=torch.bool, device=dev))
            continue

        tf = t.float()
        if tf.shape[-1] != k_dim:
            raise ContractViolationError(
                f"Extra store {ef.name!r} width mismatch: got {tf.shape[-1]}, expected {k_dim}"
            )
        valid = cm.unsqueeze(-1) & torch.isfinite(tf)

        if ef.mask_cols and float(ef.mask_cols_p) > 0.0:
            cols = [int(c) for c in ef.mask_cols if 0 <= int(c) < k_dim]
            if cols:
                col_idx = torch.as_tensor(cols, dtype=torch.long, device=dev)
                if float(ef.mask_cols_p) >= 1.0:
                    valid = valid.clone()
                    valid[:, :, col_idx] = False
                elif eff_tr_stoch:
                    valid = valid.clone()
                    # Single joint feed-level Bernoulli mask matching ExtraFeatureBranch (`inputs.py:1194`).
                    keep_cols = (torch.rand((b, 1, 1), device=dev) >= float(ef.mask_cols_p)).expand(
                        b, tf.shape[1], len(cols)
                    )
                    valid[:, :, col_idx] = valid[:, :, col_idx] & keep_cols

        if eff_tr_stoch and float(ef.drop_feed) > 0.0:
            keep_feed = torch.rand((b, 1, 1), device=dev) >= float(ef.drop_feed)
            valid = valid & keep_feed

        xs.append(safe_signed_log1p(tf, valid))
        misses.append(~valid)

    return torch.cat(xs, dim=-1), torch.cat(misses, dim=-1)


def extract_tabm_continuous_features(
    batch: Mapping[str, Any],
    enc_out: Any,
    config: ExperimentConfig,
    *,
    schema: Optional[TabMFeatureSchema] = None,
    encoder: Optional[nn.Module] = None,
    training: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, TabMFeatureSchema]:
    """Extract `(x_tab [B,M,N_PLR], miss_tab [B,M,N_PLR], x_skip [B,M,20], schema)` safely.

    All raw tensors are sanitized and masked by ``cm`` prior to arithmetic so ``NaN`` or ``Inf``
    entries in padded/missing slots can never leak into values or backward gradients.
    """
    ctx = enc_out.ctx
    cm: torch.Tensor = ctx["cm"].bool()
    hm: torch.Tensor = ctx["hm"].bool()
    c_ok: torch.Tensor = ctx["c_ok"].bool() & cm
    h_ok: torch.Tensor = ctx["h_ok"].bool() & hm
    b, m = cm.shape
    dev = cm.device

    if schema is None:
        extra_dims_inferred: Dict[str, int] = {}
        raw_extra = batch.get("extra_feats") or batch.get("extra") or {}
        if isinstance(raw_extra, Mapping):
            for k, v in raw_extra.items():
                if isinstance(v, torch.Tensor):
                    extra_dims_inferred[str(k)] = int(v.shape[-1])
        caus_dim_inferred = int(batch["ca"].shape[-1]) if "ca" in batch and isinstance(batch["ca"], torch.Tensor) else None
        schema = describe_tabm_feature_schema(
            config, caus_dim=caus_dim_inferred, extra_dims=extra_dims_inferred
        )

    # 1) Core f1..f5 (raw + feed-centered) with strict pre-math sanitization.
    f_raw = batch["f"].float()
    f_valid = cm.unsqueeze(-1) & torch.isfinite(f_raw)
    f_safe = torch.nan_to_num(f_raw, nan=0.0, posinf=0.0, neginf=0.0) * f_valid.float()
    f_cnt = f_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    f_mean = (f_safe.sum(dim=1, keepdim=True) / f_cnt) * f_valid.any(dim=1, keepdim=True).float()
    f_ctr = (f_safe - f_mean) * f_valid.float()

    # 2) History similarity & deep-history (H>=64) features + sim_u + log1p_cn.
    sim_ch: torch.Tensor = ctx["sim_ch"]
    sim2_ch: torch.Tensor = ctx.get("sim2_ch", sim_ch)
    if sim2_ch is None:
        sim2_ch = sim_ch
    h = int(hm.shape[1]) if hm.ndim == 2 else 0
    ch_mask = c_ok.unsqueeze(-1) & h_ok.unsqueeze(1) if h > 0 else torch.zeros((b, m, 0), dtype=torch.bool, device=dev)

    hs_max, hs_mean, _, _, hs_has = _masked_stats_1d(sim_ch, ch_mask)
    sim2_max, _, _, _, sim2_has = _masked_stats_1d(sim2_ch, ch_mask)

    if h > 64:
        ch_64 = ch_mask[:, :, 64:]
        h64_len = int(ch_64.shape[-1])
        exp_w64 = torch.exp(-torch.arange(h64_len, device=dev, dtype=torch.float32) / 32.0)
        hs_deep_64p, _, _, hs_exp64, h64_has = _masked_stats_1d(
            sim_ch[:, :, 64:], ch_64, exp_weights=exp_w64
        )
        sim2_deep_64p, _, _, _, sim2_64_has = _masked_stats_1d(sim2_ch[:, :, 64:], ch_64)
    else:
        zeros_bm = torch.zeros((b, m), dtype=torch.float32, device=dev)
        false_bm = torch.zeros((b, m), dtype=torch.bool, device=dev)
        hs_deep_64p = zeros_bm
        hs_exp64 = zeros_bm
        sim2_deep_64p = zeros_bm
        h64_has = false_bm
        sim2_64_has = false_bm

    cn = torch.nan_to_num(ctx["Cn"].float(), nan=0.0, posinf=0.0, neginf=0.0)
    un = torch.nan_to_num(ctx["Un"].float(), nan=0.0, posinf=0.0, neginf=0.0)
    cn_fin = torch.isfinite(ctx["Cn"]).all(dim=-1)
    un_fin = torch.isfinite(ctx["Un"]).all(dim=-1).unsqueeze(1)
    sim_u_valid = c_ok & cn_fin & un_fin
    sim_u = (cn * un.unsqueeze(1)).sum(dim=-1) * sim_u_valid.float()

    c_raw = batch["C"].float()
    c_raw_fin = c_ok & torch.isfinite(c_raw).all(dim=-1)
    c_raw_safe = torch.nan_to_num(c_raw, nan=0.0, posinf=0.0, neginf=0.0) * c_raw_fin.unsqueeze(-1).float()
    log1p_cn = torch.log1p(torch.linalg.vector_norm(c_raw_safe, dim=-1)) * c_raw_fin.float()

    core8 = torch.stack(
        [hs_max, hs_mean, hs_deep_64p, hs_exp64, sim2_max, sim2_deep_64p, sim_u, log1p_cn],
        dim=-1,
    )
    core8_miss = ~torch.stack(
        [hs_has, hs_has, h64_has, h64_has, sim2_has, sim2_64_has, sim_u_valid, c_raw_fin],
        dim=-1,
    )

    # 3) Tail of enc.ctx["nums"][..., 5:] (sim27 + simx10 + feat2_74 = 111d).
    nums_tail_raw = ctx["nums"][:, :, 5:].float()
    if nums_tail_raw.shape[-1] != schema.nums_tail_dim:
        raise ContractViolationError(
            f"nums[..., 5:] width mismatch: got {nums_tail_raw.shape[-1]}, expected {schema.nums_tail_dim}"
        )
    nums_valid = cm.unsqueeze(-1) & torch.isfinite(nums_tail_raw)
    nums_tail = torch.nan_to_num(nums_tail_raw, nan=0.0, posinf=0.0, neginf=0.0) * nums_valid.float()
    nums_miss = ~nums_valid

    # 4) Behavioral manifolds (9d x K_beh).
    beh_per_manifold = ctx.get("beh_per_manifold") or []
    if len(beh_per_manifold) != schema.k_beh:
        raise ContractViolationError(
            f"Behavioral manifold count mismatch: ctx has {len(beh_per_manifold)}, schema expects {schema.k_beh}"
        )
    beh_feats: List[torch.Tensor] = []
    beh_misses: List[torch.Tensor] = []
    beh0_sim_max = torch.zeros((b, m), dtype=torch.float32, device=dev)
    beh0_u_rec6 = torch.zeros((b, m), dtype=torch.float32, device=dev)

    for idx_m, bctx in enumerate(beh_per_manifold):
        cb_ok = bctx["cb_ok"].bool() & cm
        hb_ok = bctx["hb_ok"].bool() & hm
        sim_b = bctx["sim_ch"].float()
        bh_mask = cb_ok.unsqueeze(-1) & hb_ok.unsqueeze(1) if h > 0 else torch.zeros((b, m, 0), dtype=torch.bool, device=dev)

        exp_w_b = torch.pow(0.85, torch.arange(h, device=dev, dtype=torch.float32)) if h > 0 else None
        b_max, b_mean, b_std, b_exp, b_has = _masked_stats_1d(sim_b, bh_mask, exp_weights=exp_w_b)

        if h > 0:
            # Index 0 is newest valid behavioral item; pick smallest t where hb_ok is True.
            t_idx = torch.arange(h, device=dev, dtype=torch.long).unsqueeze(0).expand(b, h)
            newest_t = torch.where(hb_ok, t_idx, torch.full_like(t_idx, h)).min(dim=1).values.clamp(max=max(h - 1, 0))
            b_last = torch.gather(
                torch.nan_to_num(sim_b, nan=0.0, posinf=0.0, neginf=0.0),
                2,
                newest_t.view(b, 1, 1).expand(b, m, 1),
            ).squeeze(-1)
            b_last = torch.where(b_has, b_last, torch.zeros_like(b_last))

            rec16_slice = min(h, 16)
            _, b_rec16, _, _, b_rec16_has = _masked_stats_1d(
                sim_b[:, :, :rec16_slice], bh_mask[:, :, :rec16_slice]
            )
            hb_cnt_valid = b_has
            hb_cnt = torch.log1p(hb_ok.float().sum(dim=1, keepdim=True)).expand(b, m) * cb_ok.float()
        else:
            b_last = torch.zeros((b, m), dtype=torch.float32, device=dev)
            b_rec16 = torch.zeros((b, m), dtype=torch.float32, device=dev)
            b_rec16_has = torch.zeros((b, m), dtype=torch.bool, device=dev)
            hb_cnt_valid = torch.zeros((b, m), dtype=torch.bool, device=dev)
            hb_cnt = torch.zeros((b, m), dtype=torch.float32, device=dev)

        u_rec6_raw = bctx["u_rec6"].float()
        u_rec6_valid = cb_ok & torch.isfinite(u_rec6_raw) & (hb_ok.any(dim=1, keepdim=True) if h > 0 else torch.zeros((b, 1), dtype=torch.bool, device=dev))
        u_rec6 = torch.nan_to_num(u_rec6_raw, nan=0.0, posinf=0.0, neginf=0.0) * u_rec6_valid.float()

        log1p_deg, deg_valid = _extract_c_deg(batch, idx_m, cb_ok)
        b_has_two = bh_mask.sum(dim=-1) >= 2

        b_vec = torch.stack(
            [b_max, b_mean, b_last, u_rec6, b_rec16, b_exp, b_std, log1p_deg, hb_cnt],
            dim=-1,
        )
        b_miss = ~torch.stack(
            [b_has, b_has, b_has, u_rec6_valid, b_rec16_has, b_has, b_has_two, deg_valid, cb_ok & hb_cnt_valid],
            dim=-1,
        )
        beh_feats.append(b_vec)
        beh_misses.append(b_miss)
        if idx_m == 0:
            beh0_sim_max = b_max
            beh0_u_rec6 = u_rec6

    beh_cat = (
        torch.cat(beh_feats, dim=-1)
        if beh_feats
        else torch.zeros((b, m, 0), dtype=torch.float32, device=dev)
    )
    beh_miss_cat = (
        torch.cat(beh_misses, dim=-1)
        if beh_misses
        else torch.zeros((b, m, 0), dtype=torch.bool, device=dev)
    )

    # 5) Causal tabular block (`ca`, shared signed_log1p + exact train/eval masking).
    caus_enc = getattr(encoder, "caus_enc", None) if encoder is not None else None
    ca_vec, ca_miss = _causal_effective_and_mask(
        batch,
        ctx,
        config,
        cm,
        caus_enc=caus_enc,
        caus_dim=schema.caus_dim,
        training=training,
    )

    # 6) Canonical sorted non-feed_level extra stores with dynamic masking.
    sorted_extras = canonical_extra_configs(config)
    extra_dim_map = dict(schema.extra_dims)
    ex_vec, ex_miss = _extra_effective_and_mask(
        batch,
        sorted_extras,
        extra_dim_map,
        cm,
        training=training,
    )

    x_tab = torch.cat([f_safe, f_ctr, core8, nums_tail, beh_cat, ca_vec, ex_vec], dim=-1)
    miss_tab = torch.cat([~f_valid, ~f_valid, core8_miss, nums_miss, beh_miss_cat, ca_miss, ex_miss], dim=-1)

    if x_tab.shape[-1] != schema.n_plr:
        raise ContractViolationError(
            f"Assembled x_tab width {x_tab.shape[-1]} != schema.n_plr {schema.n_plr}"
        )

    # Zero padded candidate rows unconditionally for G4.5 safety.
    cm3 = cm.unsqueeze(-1)
    x_tab = x_tab * cm3.float()
    miss_tab = miss_tab | (~cm3)

    x_skip = torch.cat(
        [f_safe, f_ctr, core8, beh0_sim_max.unsqueeze(-1), beh0_u_rec6.unsqueeze(-1)],
        dim=-1,
    ) * cm3.float()

    return x_tab, miss_tab, x_skip, schema


def extract_tabm_v2_signals(
    batch: Mapping[str, Any],
    enc_out: Any,
    cm: torch.Tensor,
) -> torch.Tensor:
    """Wave-2 signals [B, M, 4]: (same_cat_hm_log1p, same_cat_hm_rec, repost_cliff_sim, same_item_hm).

    1. ``same_cat_hm_log1p``: ``log1p(count_h(cm & hm & (cc == hc)))`` (rescues `h_emb == -1` hits).
    2. ``same_cat_hm_rec``: ``log1p(sum_h exp(-h/16) * 1[cm & hm & (cc == hc)])``.
    3. ``repost_cliff_sim``: ``1.0`` iff ``max_{h in hm & h_ok} sim_ch >= 0.9999`` (repost-cliff flag).
    4. ``same_item_hm``: ``1.0`` iff ``ci >= 0`` matches any ``hi`` in ``hm``.
    """
    b, m = cm.shape
    dev = cm.device
    ctx = enc_out.ctx
    hm = ctx["hm"].bool()
    h_len = int(hm.shape[1]) if hm.ndim == 2 else 0
    cm_f = cm.float()

    zeros_bm = torch.zeros((b, m), dtype=torch.float32, device=dev)
    if h_len == 0:
        return torch.zeros((b, m, 4), dtype=torch.float32, device=dev)

    cc = batch.get("cc")
    hc = batch.get("hc")
    if isinstance(cc, torch.Tensor) and isinstance(hc, torch.Tensor):
        cc_l = cc.to(dev).long().unsqueeze(-1)
        hc_l = hc.to(dev).long().unsqueeze(1)
        same_f = ((cc_l == hc_l) & cm.unsqueeze(-1) & hm.unsqueeze(1)).float()
        same_cat_hm_log1p = torch.log1p(same_f.sum(dim=-1)) * cm_f
        rec_w = torch.exp(-torch.arange(h_len, device=dev, dtype=torch.float32) / 16.0).view(1, 1, h_len)
        same_cat_hm_rec = torch.log1p((same_f * rec_w).sum(dim=-1)) * cm_f
    else:
        same_cat_hm_log1p = zeros_bm
        same_cat_hm_rec = zeros_bm

    c_ok = ctx["c_ok"].bool() & cm
    h_ok = ctx["h_ok"].bool() & hm
    # strict contract: strictly IEEE-754 FP32 cosine (immune to BF16 autocast AND TF32 Tensor Cores!) so 0.9985 doesn't round to 1.0.
    with fp32_autocast_disabled(cm):
        c_src = batch.get("C")
        h_src = batch.get("H")
        if not (isinstance(c_src, torch.Tensor) and isinstance(h_src, torch.Tensor)):
            c_src = ctx.get("Cn")
            h_src = ctx.get("Hn")
        ch_mask = c_ok.unsqueeze(-1) & h_ok.unsqueeze(1)
        if isinstance(c_src, torch.Tensor) and isinstance(h_src, torch.Tensor) and int(c_src.shape[0]) == b:
            cf = torch.nan_to_num(c_src.to(dev).float(), nan=0.0, posinf=0.0, neginf=0.0)
            hf = torch.nan_to_num(h_src.to(dev).float(), nan=0.0, posinf=0.0, neginf=0.0)
            cn_f = cf * torch.rsqrt((cf * cf).sum(dim=-1, keepdim=True).clamp(min=1e-12))
            hn_f = hf * torch.rsqrt((hf * hf).sum(dim=-1, keepdim=True).clamp(min=1e-12))
            dist = torch.cdist(cn_f, hn_f, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
            sim_fp32 = 1.0 - 0.5 * (dist * dist)
            hs_max, _, _, _, hs_has = _masked_stats_1d(sim_fp32, ch_mask)
            repost_cliff_sim = (hs_has & (hs_max >= 0.9999)).float() * cm_f
        else:
            sim_ch = ctx.get("sim_ch")
            if isinstance(sim_ch, torch.Tensor):
                hs_max, _, _, _, hs_has = _masked_stats_1d(sim_ch.float(), ch_mask)
                repost_cliff_sim = (hs_has & (hs_max >= 0.9999)).float() * cm_f
            else:
                repost_cliff_sim = zeros_bm

    ci = batch.get("ci")
    hi = batch.get("hi")
    if isinstance(ci, torch.Tensor) and isinstance(hi, torch.Tensor):
        ci_l = ci.to(dev).long().unsqueeze(-1)
        hi_l = hi.to(dev).long().unsqueeze(1)
        # stability invariant: strictly ci > 0 so item_id == 0 pad/OOV never creates false same_item hits.
        same_item_hm = ((ci_l == hi_l) & cm.unsqueeze(-1) & hm.unsqueeze(1) & (ci_l > 0)).any(dim=-1).float() * cm_f
    else:
        same_item_hm = zeros_bm

    return torch.stack(
        [same_cat_hm_log1p, same_cat_hm_rec, repost_cliff_sim, same_item_hm],
        dim=-1,
    ) * cm_f.unsqueeze(-1)


def apply_canonical_input_masks(
    batch: Mapping[str, Any],
    config: ExperimentConfig,
    *,
    caus_enc: Optional[Any] = None,
    training: bool = True,
) -> Dict[str, Any]:
    """Draw ONE canonical train mask on shallow-copied `ca` + `extra_feats` shared by encoder & PLR.

    Eliminates independent double-dropout between `InputEncoder` (`inputs.py`) and `plr.py`
    (e.g. turning `m4p25` from `0.25^2 = 6.25%` into exact lockstep `25.0%` across `h_enc + h_plr`).
    """
    if not training:
        return dict(batch)

    out: Dict[str, Any] = dict(batch)
    cm = batch["cm"].bool()
    b, m = cm.shape
    dev = cm.device

    if config.causal.enabled and isinstance(batch.get("ca"), torch.Tensor):
        ca_t = batch["ca"]
        ca_f = ca_t.float()
        caus_dim = int(ca_f.shape[-1])
        drop_mask = torch.zeros((b, m, caus_dim), dtype=torch.bool, device=dev)

        bd_p = float(config.causal.bd_p)
        bd_spans = getattr(caus_enc, "bd_block_spans", ()) if caus_enc is not None else ()
        if bd_p > 0.0 and bd_spans:
            for s, e in bd_spans:
                if e > s:
                    drop_f = (torch.rand((b, 1, 1), device=dev) < bd_p).expand(b, m, e - s)
                    drop_mask[:, :, s:e] = drop_mask[:, :, s:e] | drop_f

        prv_drop = float(config.causal.prv_drop)
        prv_idx = getattr(caus_enc, "prv_drop_idx", None) if caus_enc is not None else None
        if prv_drop > 0.0 and isinstance(prv_idx, torch.Tensor) and prv_idx.numel() > 0:
            prv_mode = str(getattr(caus_enc, "prv_drop_mode", config.causal.prv_drop_mode))
            if prv_mode in ("feed", "f5_feed"):
                p_feed = torch.rand((b, 1), device=dev) * prv_drop
                rdrop = (torch.rand((b, 1), device=dev) < p_feed).expand(b, m)
            elif prv_mode == "zc_horizon":
                apply_h = torch.rand((b, 1), device=dev) < prv_drop
                f5n_dt_idx = int(getattr(caus_enc, "f5n_dt_idx", -1))
                if 0 <= f5n_dt_idx < caus_dim:
                    f5n_dt = ca_f[:, :, f5n_dt_idx]
                    log_h = math.log(2.0) + torch.rand((b, 1), device=dev) * (math.log(72.0) - math.log(2.0))
                    h_cut = torch.exp(log_h)
                    rdrop = apply_h & ((~torch.isfinite(f5n_dt)) | (f5n_dt > h_cut))
                else:
                    rdrop = apply_h.expand(b, m)
            else:
                p_feed = torch.rand((b, 1), device=dev) * prv_drop
                rdrop = torch.rand((b, m), device=dev) < p_feed
            rdrop = rdrop & cm
            if rdrop.any():
                cmask = torch.zeros(caus_dim, dtype=torch.bool, device=dev)
                cmask[prv_idx.to(dev)] = True
                drop_mask = drop_mask | (rdrop.unsqueeze(-1) & cmask.view(1, 1, caus_dim))

        if bool(config.causal.grad_mask_rf0) and isinstance(batch.get("rf"), torch.Tensor):
            rf_b = batch["rf"].to(dev).bool().view(b, 1, 1)
            if not bool(rf_b.all()):
                drop_mask = drop_mask | (~rf_b)

        if bool(drop_mask.any()):
            out["ca"] = ca_f.masked_fill(drop_mask, float("nan")).to(dtype=ca_t.dtype)

    ex_key = "extra_feats" if isinstance(batch.get("extra_feats"), Mapping) else ("extra" if isinstance(batch.get("extra"), Mapping) else None)
    if ex_key is not None and config.extra_features:
        ex_copy = dict(batch[ex_key])
        for ef in config.extra_features:
            if ef.feed_level:
                continue
            t = ex_copy.get(ef.name)
            if not isinstance(t, torch.Tensor):
                continue
            k_dim = int(t.shape[-1])
            t_cur = t
            cloned = False
            if ef.mask_cols and 0.0 < float(ef.mask_cols_p) < 1.0:
                cols = [int(c) for c in ef.mask_cols if 0 <= int(c) < k_dim]
                if cols:
                    drop_c = (torch.rand((b, 1, 1), device=t.device) < float(ef.mask_cols_p)).expand(b, t.shape[1], len(cols))
                    if bool(drop_c.any()):
                        col_idx = torch.as_tensor(cols, dtype=torch.long, device=t.device)
                        t_cur = t_cur.float().clone()
                        cloned = True
                        sub = t_cur[:, :, col_idx]
                        t_cur[:, :, col_idx] = torch.where(drop_c, torch.full_like(sub, float("nan")), sub)
            if float(ef.drop_feed) > 0.0:
                drop_f = torch.rand((b, 1, 1), device=t.device) < float(ef.drop_feed)
                if bool(drop_f.any()):
                    t_cur = t_cur if cloned else t_cur.float().clone()
                    cloned = True
                    t_cur = torch.where(drop_f, torch.full_like(t_cur, float("nan")), t_cur)
            if cloned:
                ex_copy[ef.name] = t_cur.to(dtype=t.dtype)
        out[ex_key] = ex_copy

    out["_tabm_synced_masks"] = True
    return out


def _make_strict_monotonic_edges(
    edges_raw: np.ndarray,
    n_eff: np.ndarray,
    n_bins: int,
) -> np.ndarray:
    """Fill unused upper boundary slots strictly increasing so searchsorted never divides by zero."""
    n_feat = int(edges_raw.shape[0])
    out = np.zeros((n_feat, n_bins + 1), dtype=np.float32)
    for c in range(n_feat):
        m = int(n_eff[c])
        if m <= 0:
            out[c] = np.arange(n_bins + 1, dtype=np.float32)
        else:
            out[c, : m + 1] = edges_raw[c, : m + 1]
            tail_base = float(edges_raw[c, m])
            for k in range(m + 1, n_bins + 1):
                out[c, k] = tail_base + float(k - m)
    return out


class PiecewiseLinearEmbeddings(nn.Module):
    """Memory-``O(1)`` vectorized Piecewise-Linear Embeddings + SiLU (``B`` bins -> ``d_e``).

    Mathematically identical (``< 1e-5``) to computing dense ``PLE(x) in [0, 1]^B`` and
    applying ``SiLU(W @ PLE(x) + bias)``, using cumulative vertex weights ``U[c, 0..B, d_e]``.
    """

    def __init__(
        self,
        n_features: int,
        n_bins: int = DEFAULT_PLR_BINS,
        d_e: int = DEFAULT_PLR_DIM,
        *,
        edges: Optional[np.ndarray] = None,
        n_eff: Optional[np.ndarray] = None,
        schema: Optional[TabMFeatureSchema] = None,
        user_fold: str = "",
        train_sha16: str = "",
    ) -> None:
        super().__init__()
        self.n_features = int(n_features)
        self.n_bins = int(n_bins)
        self.d_e = int(d_e)
        self.schema = schema
        self.user_fold = str(user_fold)
        self.train_sha16 = str(train_sha16)

        if edges is None:
            grid = np.linspace(-3.0, 3.0, self.n_bins + 1, dtype=np.float32)
            edges_init = np.broadcast_to(grid[None, :], (self.n_features, self.n_bins + 1)).copy()
            n_eff_init = np.full(self.n_features, self.n_bins, dtype=np.int64)
        else:
            edges_arr = np.asarray(edges, dtype=np.float32)
            if edges_arr.shape != (self.n_features, self.n_bins + 1):
                raise ContractViolationError(
                    f"PLR edges shape {edges_arr.shape} != expected ({self.n_features}, {self.n_bins + 1})"
                )
            if not np.isfinite(edges_arr).all():
                raise ContractViolationError("PLR edges contain NaN/Inf values")
            if n_eff is None:
                # Infer active bins directly from consecutive boundaries > 1e-6 apart.
                inferred = []
                for c in range(self.n_features):
                    diffs = np.diff(edges_arr[c])
                    inferred.append(int(np.sum(diffs > 1e-6)))
                n_eff_init = np.asarray(inferred, dtype=np.int64)
            else:
                n_eff_init = np.asarray(n_eff, dtype=np.int64)
                if n_eff_init.shape != (self.n_features,):
                    raise ContractViolationError(
                        f"PLR n_eff shape {n_eff_init.shape} != expected ({self.n_features},)"
                    )
            edges_init = _make_strict_monotonic_edges(edges_arr, n_eff_init, self.n_bins)

        e_min = edges_init[:, 0].copy()
        idx_max = np.clip(n_eff_init, 0, self.n_bins)
        e_max = edges_init[np.arange(self.n_features), idx_max].copy()

        self.register_buffer("edges", torch.from_numpy(edges_init))
        self.register_buffer("n_eff", torch.from_numpy(n_eff_init.astype(np.int64)))
        self.register_buffer("e_min", torch.from_numpy(e_min))
        self.register_buffer("e_max", torch.from_numpy(e_max))
        self.register_buffer("feat_offsets", torch.arange(self.n_features, dtype=torch.long) * (self.n_bins + 1))

        # Parameter names intentionally end with `_emb` so optimizer placement keeps them in AdamW (wd=0.0).
        scale = 1.0 / max(1.0, float(self.n_bins) ** 0.5)
        self.plr_w_emb = nn.Parameter(torch.randn(self.n_features, self.n_bins, self.d_e) * scale)
        self.plr_bias_emb = nn.Parameter(torch.zeros(self.n_features, self.d_e))
        self.plr_miss_emb = nn.Parameter(torch.randn(self.n_features, self.d_e) * 0.02)

    @property
    def out_dim(self) -> int:
        return self.n_features * self.d_e

    @classmethod
    def from_npz(
        cls,
        npz_path: Union[str, Path],
        *,
        expected_schema: TabMFeatureSchema,
        expected_user_fold: str = "",
        expected_bins: Optional[int] = None,
        d_e: int = DEFAULT_PLR_DIM,
    ) -> "PiecewiseLinearEmbeddings":
        """Load quantile artifacts with strict schema, feature-order, and user-fold verification."""
        p = Path(npz_path)
        if not p.is_file():
            raise FileNotFoundError(f"PLR quantile file not found: {p}")
        with np.load(p, allow_pickle=False) as data:
            for req in ("edges", "n_eff", "n_bins", "n_plr", "feature_names", "extra_feature_names", "user_fold"):
                if req not in data:
                    raise ContractViolationError(f"PLR quantile file {p} missing required field {req!r}")

            npz_bins = int(data["n_bins"])
            npz_plr = int(data["n_plr"])
            npz_feat_names = tuple(str(x) for x in data["feature_names"].tolist())
            npz_extra_names = tuple(str(x) for x in data["extra_feature_names"].tolist())
            npz_fold = str(data["user_fold"].item() if hasattr(data["user_fold"], "item") else data["user_fold"])
            npz_sha = str(data["train_sha16"].item()) if "train_sha16" in data else ""

            if expected_bins is not None and npz_bins != int(expected_bins):
                raise ContractViolationError(
                    f"PLR n_bins mismatch in {p}: got {npz_bins}, expected {expected_bins}"
                )
            if npz_plr != expected_schema.n_plr:
                raise ContractViolationError(
                    f"PLR N_PLR mismatch in {p}: got {npz_plr}, expected {expected_schema.n_plr}"
                )
            if npz_feat_names != expected_schema.feature_names:
                raise ContractViolationError(
                    f"PLR feature_names mismatch in {p} (length {len(npz_feat_names)} vs {len(expected_schema.feature_names)})"
                )
            if npz_extra_names != expected_schema.extra_feature_names:
                raise ContractViolationError(
                    f"PLR extra_feature_names mismatch in {p}: got {npz_extra_names}, "
                    f"expected {expected_schema.extra_feature_names}"
                )
            exp_fold = str(expected_user_fold).strip()
            if exp_fold and npz_fold != exp_fold:
                raise LeakageDetectedError(
                    f"[FOLD GUARD] PLR quantiles {p} were fit on user_fold={npz_fold!r}, "
                    f"cannot use with data.user_fold={exp_fold!r}"
                )

            return cls(
                n_features=npz_plr,
                n_bins=npz_bins,
                d_e=d_e,
                edges=data["edges"],
                n_eff=data["n_eff"],
                schema=expected_schema,
                user_fold=npz_fold,
                train_sha16=npz_sha,
            )

    def forward(self, x_tab: torch.Tensor, miss_tab: torch.Tensor) -> torch.Tensor:
        """Embed ``x_tab [B, M, C]`` + ``miss_tab [B, M, C]`` into ``[B, M, C * d_e]``."""
        orig_shape = x_tab.shape[:-1]
        c_dim = int(x_tab.shape[-1])
        if c_dim != self.n_features:
            raise ContractViolationError(f"PLR expected {self.n_features} features, got {c_dim}")

        n_rows = int(x_tab.numel() // max(c_dim, 1))
        x_flat = x_tab.reshape(n_rows, c_dim)
        m_flat = miss_tab.reshape(n_rows, c_dim).bool()

        # Sanitize before ANY clamp/searchsorted/division (stability invariant 0.0 * NaN guard!).
        active_bins = self.n_eff > 0  # [C]
        valid = (~m_flat) & torch.isfinite(x_flat) & active_bins.unsqueeze(0)
        x_safe = torch.nan_to_num(x_flat.float(), nan=0.0, posinf=0.0, neginf=0.0) * valid.float()
        x_clamped = torch.minimum(torch.maximum(x_safe, self.e_min.unsqueeze(0)), self.e_max.unsqueeze(0))

        # Vectorized batched searchsorted: boundaries [C, B+1], values [C, N] -> [C, N].
        x_cn = x_clamped.transpose(0, 1).contiguous()
        raw_idx = torch.searchsorted(self.edges, x_cn, right=True) - 1
        max_k = (self.n_eff - 1).clamp(min=0).unsqueeze(1)
        k_cn = torch.clamp(raw_idx, min=torch.zeros_like(raw_idx), max=max_k)
        k_nc = k_cn.transpose(0, 1)  # [N, C]

        b_lo = torch.gather(self.edges, 1, k_cn).transpose(0, 1)  # [N, C]
        b_hi = torch.gather(self.edges, 1, k_cn + 1).transpose(0, 1)  # [N, C]
        denom = (b_hi - b_lo).clamp(min=1e-6)
        alpha = ((x_clamped - b_lo) / denom).clamp(0.0, 1.0)
        alpha = torch.where(active_bins.unsqueeze(0), alpha, torch.zeros_like(alpha))

        # Build cumulative prefix sums U: [C, B+1, d_e], U[:, 0] = 0.
        w_f = self.plr_w_emb.float()
        zero_col = torch.zeros((c_dim, 1, self.d_e), dtype=torch.float32, device=w_f.device)
        u_tbl = torch.cat([zero_col, torch.cumsum(w_f, dim=1)], dim=1).reshape(-1, self.d_e)

        flat_lo = (self.feat_offsets.unsqueeze(0) + k_nc).reshape(-1)
        u_lo = u_tbl[flat_lo].view(n_rows, c_dim, self.d_e)
        u_hi = u_tbl[flat_lo + 1].view(n_rows, c_dim, self.d_e)

        a_3 = alpha.unsqueeze(-1)
        interp = (1.0 - a_3) * u_lo + a_3 * u_hi
        pre_act = interp + self.plr_bias_emb.float().unsqueeze(0)
        miss_val = self.plr_miss_emb.float().unsqueeze(0).expand(n_rows, c_dim, self.d_e)

        # Degenerate n_eff == 0 with non-missing constant value gets `0 + bias`, missing gets `plr_miss_emb`.
        is_miss = (m_flat | (~torch.isfinite(x_flat))).unsqueeze(-1)
        pre_final = torch.where(is_miss, miss_val, pre_act)
        act = F.silu(pre_final).to(dtype=self.plr_w_emb.dtype)
        return act.reshape(*orig_shape, c_dim * self.d_e)


def fit_plr_quantiles(
    config: ExperimentConfig,
    out_path: Union[str, Path],
    *,
    max_feeds: int = 100_000,
    n_bins: int = DEFAULT_PLR_BINS,
    seed: int = 42,
    use_real_data: bool = True,
    batch_cells: Optional[int] = None,
    device: str = "cpu",
) -> Path:
    """Fit ``B``-bin PLR quantiles strictly on the ``train`` split and save atomic ``.npz``.

    Reads ONLY ``train`` split metadata, ``cache_causal/train*``, ``beh_tr_d0_4``/``beh_tr_d0_8``,
    and ``extra_features`` ``train`` stores. Never constructs val/test datasets or routers.
    """
    # 1. Fail-closed path validation BEFORE touching any data on disk.
    for ef in config.extra_features:
        if ef.dir_path.strip():
            assert_train_only_path(ef.dir_path, context=f"extra:{ef.name}.dir_path")
        if isinstance(ef.regime_paths, Mapping) and "train" in ef.regime_paths:
            assert_train_only_path(ef.regime_paths["train"], context=f"extra:{ef.name}.regime_paths[train]")
        tmp_st = ExtraFeatureStore(ef)
        try:
            train_resolved = tmp_st.resolve_path(split="train", regime="train")
            assert_train_only_path(train_resolved, context=f"extra:{ef.name}.resolved_train")
        finally:
            tmp_st.close()

    tr_split = SplitStore(config.paths.cache_dir, config.paths.raw_dir, "train")
    caus_store: Optional[CausalBlockStore] = None
    beh_router: Optional[MultiBehRouter] = None
    extra_stores: List[ExtraFeatureStore] = []

    tr_ds = None
    try:
        # Enforce user_fold parity cleanly when set.
        n_train_feeds = int(tr_split.M.shape[0])
        if config.data.user_fold.strip():
            fmask = user_fold_mask(tr_split, config.data.user_fold)
            eligible_fids = np.flatnonzero(fmask).astype(np.int64)
        else:
            eligible_fids = np.arange(n_train_feeds, dtype=np.int64)

        if eligible_fids.size == 0:
            raise ContractViolationError(
                f"fit_plr_quantiles found 0 eligible train feeds for user_fold={config.data.user_fold!r}"
            )

        rng = np.random.default_rng(int(seed))
        if eligible_fids.size > int(max_feeds):
            chosen_fids = np.sort(rng.choice(eligible_fids, size=int(max_feeds), replace=False))
        else:
            chosen_fids = np.sort(eligible_fids)

        if config.causal.enabled:
            if not config.paths.causal_root.strip():
                raise ContractViolationError("causal.enabled=True requires paths.causal_root")
            assert_train_only_path(config.paths.causal_root, context="causal_root")
            caus_store = CausalBlockStore.from_config(
                config,
                verify_symcand=bool(use_real_data),
                strict_bd_always=bool(use_real_data),
            )
            caus_schema = caus_store.schema_dict()
            train_lag_dir = caus_store._resolve_train_lag_dir(caus_store.lags[0])
            assert_train_only_path(train_lag_dir, context="causal_train_lag_dir")
            out_parent = Path(out_path).parent
            out_parent.mkdir(parents=True, exist_ok=True)
            stats_out = out_parent / f"caus_stats_{config.tag}.npy"
            caus_stats = compute_or_load_stats(
                train_lag_dir,
                caus_store.blocks,
                caus_store.keep_map,
                out_path=stats_out,
                seed=int(seed),
            )
        else:
            caus_stats, caus_schema = None, None

        beh_cfgs = active_beh_configs(config)
        for bm in beh_cfgs:
            assert_train_only_path(bm.dir_path, context=f"beh:{bm.name}.dir_path")
        beh_router = MultiBehRouter(beh_cfgs) if beh_cfgs else None

        active_extras = [ef for ef in config.extra_features if ef.dir_path.strip()]
        for ef in active_extras:
            st = ExtraFeatureStore(ef)
            st.open_split("train", regime="train", split_store=tr_split)
            extra_stores.append(st)
        all_extra_dims = {st.name: int(st.dim) for st in extra_stores}

        schema = describe_tabm_feature_schema(
            config,
            caus_dim=(int(caus_schema.get("caus_dim", caus_schema.get("dim", 0))) if caus_schema is not None else 0),
            extra_stores=extra_stores,
        )

        # Build length-sorted feed batches strictly over chosen train feeds.
        m_chosen = tr_split.M[chosen_fids]
        order = chosen_fids[np.argsort(m_chosen, kind="mergesort")]
        cell_cap = int(batch_cells or min(int(config.data.cells), 8192))
        max_b = int(min(int(config.data.max_b), 256))
        batches_idx: List[np.ndarray] = []
        cur_fids: List[int] = []
        cur_max_m = 0
        for fid in order:
            m_f = int(tr_split.M[fid])
            next_max = max(cur_max_m, m_f)
            if cur_fids and (len(cur_fids) >= max_b or (len(cur_fids) + 1) * next_max > cell_cap):
                batches_idx.append(np.asarray(cur_fids, dtype=np.int64))
                cur_fids = [int(fid)]
                cur_max_m = m_f
            else:
                cur_fids.append(int(fid))
                cur_max_m = next_max
        if cur_fids:
            batches_idx.append(np.asarray(cur_fids, dtype=np.int64))

        tr_ds = FeedDataset(
            tr_split,
            causal_store=caus_store,
            regime="train",
            hist_max=config.data.hist_max,
            sub_p=0.0,
            work_dir=str(Path(out_path).parent),
            allow_all_rf1=True,
        )
        emb_table = GpuEmbeddingTable(
            tr_split,
            device=device,
        )
        transfer = BatchTransfer(
            emb_table,
            beh_router=beh_router,
            extra_stores=tuple(extra_stores),
            regime="train",
            device=device,
            split_store=tr_split,
        )

        # Evaluate InputEncoder strictly in eval() mode (zero stochastic dropout) for feature extraction.
        encoder = InputEncoder(
            config,
            caus_stats=caus_stats,
            caus_schema=caus_schema,
            extra_dims=all_extra_dims,
        ).to(device)
        encoder.eval()

        loader = make_loader(tr_ds, batches_idx, seed=int(seed), workers=0)
        x_chunks: List[np.ndarray] = []
        miss_chunks: List[np.ndarray] = []

        with torch.no_grad():
            for raw_batch in loader:
                batch = transfer(raw_batch, regime="train")
                enc_out = encoder(batch)
                x_tab, miss_tab, _, _ = extract_tabm_continuous_features(
                    batch,
                    enc_out,
                    config,
                    schema=schema,
                    encoder=encoder,
                    training=False,
                )
                cm_flat = batch["cm"].bool().reshape(-1)
                x_valid = x_tab.reshape(-1, schema.n_plr)[cm_flat].cpu().numpy().astype(np.float32)
                m_valid = miss_tab.reshape(-1, schema.n_plr)[cm_flat].cpu().numpy().astype(np.bool_)
                if x_valid.shape[0] > 0:
                    x_chunks.append(x_valid)
                    miss_chunks.append(m_valid)

        if not x_chunks:
            raise ContractViolationError("fit_plr_quantiles collected 0 valid candidate rows")

        x_all = np.concatenate(x_chunks, axis=0)
        miss_all = np.concatenate(miss_chunks, axis=0)

        q_grid = np.linspace(0.0, 1.0, int(n_bins) + 1)
        edges = np.zeros((schema.n_plr, int(n_bins) + 1), dtype=np.float32)
        n_eff = np.zeros((schema.n_plr,), dtype=np.int32)

        for c in range(schema.n_plr):
            valid_c = (~miss_all[:, c]) & np.isfinite(x_all[:, c])
            vals_c = x_all[valid_c, c]
            if vals_c.size < 2 or float(np.max(vals_c) - np.min(vals_c)) <= 1e-6:
                n_eff[c] = 0
                edges[c] = np.arange(int(n_bins) + 1, dtype=np.float32)
                continue

            raw_e = np.quantile(vals_c.astype(np.float64), q_grid)
            uniq = [float(raw_e[0])]
            for v in raw_e[1:]:
                fv = float(v)
                if fv - uniq[-1] > 1e-6:
                    uniq.append(fv)
            if len(uniq) < 2:
                n_eff[c] = 0
                edges[c] = np.arange(int(n_bins) + 1, dtype=np.float32)
            else:
                m_bins = min(int(n_bins), len(uniq) - 1)
                n_eff[c] = m_bins
                edges[c, : m_bins + 1] = np.asarray(uniq[: m_bins + 1], dtype=np.float32)
                tail_base = float(edges[c, m_bins])
                for k in range(m_bins + 1, int(n_bins) + 1):
                    edges[c, k] = tail_base + float(k - m_bins)

        h = hashlib.sha256()
        h.update(chosen_fids.tobytes())
        h.update(edges.tobytes())
        h.update(json.dumps(schema.to_metadata(), sort_keys=True).encode("utf-8"))
        train_sha16 = h.hexdigest()[:16]

        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}_", suffix=".npz", dir=str(dst.parent))
        os.close(tmp_fd)
        try:
            np.savez(
                tmp_name,
                edges=edges,
                n_eff=n_eff,
                n_bins=np.int32(n_bins),
                n_plr=np.int32(schema.n_plr),
                feature_names=np.asarray(schema.feature_names, dtype=str),
                extra_feature_names=np.asarray(schema.extra_feature_names, dtype=str),
                user_fold=np.asarray(config.data.user_fold),
                train_sha16=np.asarray(train_sha16),
                n_feeds_sampled=np.int64(chosen_fids.size),
                n_rows_sampled=np.int64(x_all.shape[0]),
            )
            os.replace(tmp_name, dst)
        except BaseException:
            if os.path.exists(tmp_name):
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            raise
        return dst
    finally:
        if tr_ds is not None and hasattr(tr_ds, "close"):
            tr_ds.close()
        tr_split.close()
        if beh_router is not None:
            beh_router.close()
        for st in extra_stores:
            st.close()


__all__ = [
    "D_SKIP",
    "DEFAULT_PLR_BINS",
    "DEFAULT_PLR_DIM",
    "TabMFeatureSchema",
    "active_beh_configs",
    "apply_canonical_input_masks",
    "assert_train_only_path",
    "canonical_extra_configs",
    "describe_tabm_feature_schema",
    "ensure_seq_tab_paths",
    "extract_tabm_continuous_features",
    "extract_tabm_v2_signals",
    "fit_plr_quantiles",
    "PiecewiseLinearEmbeddings",
    "safe_signed_log1p",
]
