#!/usr/bin/env python3
"""Wave-4 Non-Destructive Runtime Fixes & Config Generator (`03:00 MSK` Deployment Pack).

Strictly isolated inside `01_solution_code/coldstart_wave4/wave4_pack\\` (ZERO edits to `ranker_core/`
or `seq_tab_models/`). Registers all runtime upgrades dynamically via `ranker_core`'s plugin registries:

  1. `Wave4TerminalStopPosBias` (`@POS_BIASES.register("wave4_stop_terminal")`):
     - Fixes the HUGE unmodeled `27x` terminal-click spike (`de == 0` on `M >= 30` `rf == 1` feeds,
       `0.33813 nats/feed` log-loss reduction!) AND `I-10b` learnable buffer/stop boundaries
       (`mx <= 29 & de < 1.5`, `mx <= 29 & de == 2`, `mx == 30 & de <= 2`, `mx >= 31 & de == 0`)
       while keeping stock `idcg_ce` and exact `0.0` eval behavior (`pos` absent at eval).
  2. `Wave4InputFixesModule` (`@INPUT_MODULES.register("wave4_input_fixes")`):
     - Zero-init, G4.1 permutation-equivariant, G4.2 batch-size-invariant, G4.5 zero-pad-grad
       module plugging into ALL architectures (`HSTU-Joint`, `TabM-PLR`, `uf2_pf`, `slotsub`, `M3`):
         (a) Fixes `InputEncoder`'s broken `same_ch = (cc==hc) & h_ok` (`inputs.py:2005`) by
             recovering `14-16%` of `h_emb == -1` category matches (`hm & ~h_ok`).
         (b) Recovers ignored `event_source 5..30` history matches (`layers.py:530` stops at `es<=4`).
       *(Raw `||H||/||U||` int8 norm terms stripped after Probe B proved raw int8 embeddings are
       already constant L2 norm `256.0 ± 0.5` — pure `-15..-90u` rounding jitter!)*
  3. `wrap_train_transfer_wave4(...)`:
     - Train-only `SL_Hist_v2` compaction (`et==1` down to `[100, 109]` when `n1 >= 116`, `0%` eval!).
     - Optional **train-only stochastic `pop_light` dropout** (`pop_light_drop_p`, `0%` in `eval()`,
       instead of permanent `eval()` amputation of `uk_c/oc_c/tm_c/it_*/ih_*`!).
  4. `generate_wave4_configs(out_dir)`:
     - Emits validated Wave-4 `P07`-KD configs (`HSTU-Joint d=512`, `TabM-PLR d=512 grad_ckpt=False`,
       `uf2_pf d=512`, `slotsub+I-02v2 d=512`), **`E-02a` (`seqar_dense64_v1`)**, and clean
       **`I-06` (`2-Stage PF -> FA`)** configs (fixing old `parts[:2]` & `max_b=96` bugs!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

_THIS_FILE = Path(__file__).resolve()
_AVITO_ROOT = _THIS_FILE.parents[2]
for _cand in (
    _AVITO_ROOT / "ranker_core",
    _AVITO_ROOT,
    Path("/workspace/avito/ranker_core"),
    Path("/workspace/seq_tab_models"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from ranker_core.cli import _ensure_builtin_registries  # noqa: E402
from ranker_core.core.config import ExperimentConfig, PosBiasConfig  # noqa: E402
from ranker_core.core.registry import INPUT_MODULES, POS_BIASES  # noqa: E402
from ranker_core.core.types import ContractViolationError  # noqa: E402
from ranker_core.models.layers import fp32_autocast_disabled  # noqa: E402
from ranker_core.models.pos_bias import HybridV15PosBias  # noqa: E402
from seq_tab_models.hstu.joint_bf16 import register_hstu_joint  # noqa: E402
import seq_tab_models.tabm.tabm_plr as _tabm_plr_reg  # noqa: E402, F401
from seq_tab_models.tabm.specops import (  # noqa: E402
    POP_LIGHT_DROP_BLOCKS_DEFAULT,
    POP_LIGHT_DROP_FS_PREFIXES_DEFAULT,
    compact_history_sl_v2,
    compute_stop_masks,
    resolve_pop_light_caus_indices,
)

DEFAULT_P07_TEACHER = "/workspace/avito/work/oof_p07_3p/teacher_p07_3p.npy"
DEFAULT_SEQAR64_DIR = "/workspace/avito/work/seqar_dense64_v1"
DEFAULT_STAGE1_HSTU_V2 = "/workspace/seq_tab_models/runs/hstu_stage1_v2/stage1_hstu512_l8.pt"
DEFAULT_BT3_BRIDGE_B_CKPT = "/workspace/avito/coldstart_wave4/bt3_content_beh_bridge/checkpoints/bridge_b.pt"
_LOCAL_BT3_DIR = _THIS_FILE.parent.parent / "bt3_content_beh_bridge"
_LOCAL_BT3_CKPT = _LOCAL_BT3_DIR / "checkpoints" / "bridge_b.pt"

I02V2_KWARGS: Dict[str, Any] = {
    "censor_f5l_case2": True,
    "censor_fa_totals": True,
    "h_min_h": 0.5,
    "h_short_max_h": 12.0,
    "h_test_max_h": 96.0,
    "hidden": 128,
    "mask_nofut_on_censored_feed": True,
    "max_eval_horizon_h": 192.0,
    "p_long_keep": 0.35,
    "p_short_tail": 0.15,
    "p_test_uniform": 0.5,
    "pool_drop_short_p": 0.0,
}


# ==============================================================================
# 1. PosBias Fix: I-10b + 27x Terminal-Truncation Spike (de == 0 on M >= 30 rf==1)
# ==============================================================================
@POS_BIASES.register("wave4_stop_terminal", overwrite=True)
class Wave4TerminalStopPosBias(HybridV15PosBias):
    """HybridV15PosBias + I-10b stop boundaries + M>=30 de==0 terminal-click spike fix (0.338 nats!).

    Strictly activates on `rf == 1` training feeds only (`0.0` at eval where `pos` is absent).
    Does NOT perturb `rf == 0` feeds or stock `idcg_ce`.
    """

    def __init__(
        self,
        cfg: PosBiasConfig,
        anchor_table: Optional[np.ndarray] = None,
        h_dim: int = 256,
        stop_clip: float = 6.0,
        buf_pen_min: float = -8.0,
        buf_pen_max: float = 2.0,
        mask_de01_pen: float = -3.5,
        init_gt30_terminal: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            cfg,
            anchor_table=anchor_table,
            h_dim=h_dim,
            mask_de01_pen=mask_de01_pen,
            **kwargs,
        )
        self.stop_clip = float(stop_clip)
        self.buf_pen_min = float(buf_pen_min)
        self.buf_pen_max = float(buf_pen_max)
        if self.mode != 0:
            self.rf1_buf_pen: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(float(mask_de01_pen), dtype=torch.float32)
            )
            self.b_rf1_stop_lt30: Optional[nn.Parameter] = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.b_rf1_stop_eq30: Optional[nn.Parameter] = nn.Parameter(torch.zeros((), dtype=torch.float32))
            self.b_rf1_stop_gt30: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(float(init_gt30_terminal), dtype=torch.float32)
            )
            # Explicit separate de==0 vs de==1..2 boundary on M>=30 (captures exact 27x de==0 spike!)
            self.b_rf1_m30_de0_exact: Optional[nn.Parameter] = nn.Parameter(
                torch.tensor(float(init_gt30_terminal), dtype=torch.float32)
            )
        else:
            for pnm in (
                "rf1_buf_pen",
                "b_rf1_stop_lt30",
                "b_rf1_stop_eq30",
                "b_rf1_stop_gt30",
                "b_rf1_m30_de0_exact",
            ):
                self.register_parameter(pnm, None)

    def forward(self, batch: Mapping[str, Any], h_cand: Optional[Tensor] = None) -> Tensor:
        out = super().forward(batch, h_cand=h_cand)
        if self.mode == 0 or ("pos" not in batch) or self.rf1_buf_pen is None:
            return out

        cm = batch["cm"].bool()
        B = cm.shape[0]
        rf = batch["rf"].bool() if "rf" in batch else torch.zeros((B,), dtype=torch.bool, device=cm.device)

        with fp32_autocast_disabled(cm):
            assert self.b_rf1_stop_lt30 is not None
            assert self.b_rf1_stop_eq30 is not None
            assert self.b_rf1_stop_gt30 is not None
            assert self.b_rf1_m30_de0_exact is not None

            buf_p = self.rf1_buf_pen.float().clamp(self.buf_pen_min, self.buf_pen_max)
            b_lt = self.b_rf1_stop_lt30.float().clamp(-self.stop_clip, self.stop_clip)
            b_eq = self.b_rf1_stop_eq30.float().clamp(-self.stop_clip, self.stop_clip)
            b_gt = self.b_rf1_stop_gt30.float().clamp(-self.stop_clip, self.stop_clip)
            b_m30_de0 = self.b_rf1_m30_de0_exact.float().clamp(-self.stop_clip, self.stop_clip)

            # Branchless masked computation (ZERO per-step GPU-CPU `.any()` sync!).
            # When rf is all-False, rf_m is all-False -> buf_delta & stop_add are exact 0.0
            # while remaining cleanly attached to autograd.
            cmf = cm.float()
            pos_f = batch["pos"].float().clamp(min=0.0) * cmf
            mx = pos_f.masked_fill(~cm, -1.0).max(dim=1, keepdim=True).values.clamp(min=0.0)
            de = (mx - pos_f).clamp(min=0.0) * cmf
            m_lt30_buf = (mx <= 29.5) & (de < 1.5) & cm
            m_ge30_de0 = (mx >= 29.5) & (de < 0.5) & cm
            _, stop_gt30, stop_lt30, stop_eq30 = compute_stop_masks(batch["pos"], cm)

            rf_m = rf[:, None] & cm
            buf_delta = (m_lt30_buf & rf_m).float() * (buf_p - float(self.mask_de01_pen))
            stop_add = (
                (stop_lt30 & rf_m).float() * b_lt
                + (stop_eq30 & rf_m).float() * b_eq
                + (stop_gt30 & rf_m).float() * b_gt
                + (m_ge30_de0 & rf_m).float() * b_m30_de0
            )
            return (out.float() + buf_delta + stop_add) * cmf


# ==============================================================================
# 2. Input Fixes Module: same_ch (h_emb==-1) + es 5..30 (ZERO dead int8 norms!)
# ==============================================================================
@INPUT_MODULES.register("wave4_input_fixes", overwrite=True)
class Wave4InputFixesModule(nn.Module):
    """Zero-init, permutation-equivariant fix for 2 verified InputEncoder blind spots.

    Recovers 8 clean per-candidate signals across ALL architectures (HSTU, TabM, ranker_core):
      - 5 dims: `same_ch` category match signals strictly on `hm & ~h_ok` (`h_emb == -1`,
        14-16% of history events zeroed by `inputs.py:2005` & `layers.py:473`).
      - 3 dims: `event_source` in `[5..15]` and `[16..30]` category matches (`layers.py:530`
        stops at `es <= 4`).

    NOTE: Raw `||H||/||U||` int8 norm features were deliberately stripped after BT2 Probe B
    verified raw int8 embeddings are already unit-sphere normalized to `256.0 ± 0.5` (`-15..-90u`
    OOD rounding jitter).

    Invariants:
      - Exact `0.0` output at step 0 (`out_proj` zero-initialized) -> safe for warm-starts & I-06!
      - Exact `0.0` on `~cm` padded candidates (G4.5) and finite on `H == 0`.
      - Strictly candidate-permutation equivariant (G4.1) and batch-size invariant (G4.2).
      - Strictly invariant to `C / H / U` embedding norm jitter.
    """

    FEAT_DIM = 8

    def __init__(self, d: int, config: Any = None, *, hidden: int = 64, drop: float = 0.05) -> None:
        super().__init__()
        self.d = int(d)
        self.hidden = int(hidden)
        self.norm = nn.LayerNorm(self.FEAT_DIM)
        self.fc1 = nn.Linear(self.FEAT_DIM, self.hidden)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(float(drop))
        self.out_proj = nn.Linear(self.hidden, self.d)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def extract_features(batch: Mapping[str, Any]) -> Tensor:
        """Compute `[B, M, 8]` FP32 features strictly per feed (G4.1/G4.2/G4.5 safe, 0 int8 norms)."""
        cm = batch["cm"].bool()
        B, M = cm.shape
        dev = cm.device
        cmf = cm.float()

        cc = batch["cc"].long()
        hm = batch.get("hm")
        if hm is None or hm.shape[1] == 0:
            return torch.zeros((B, M, Wave4InputFixesModule.FEAT_DIM), dtype=torch.float32, device=dev)

        hm_b = hm.bool()
        H = hm_b.shape[1]
        h_ok = batch["h_ok"].bool() & hm_b
        hc = batch["hc"].long()
        et = batch["et"].long()
        es = batch["es"].long()

        # 1. Missing-embedding history category match signals (hm & ~h_ok)
        h_miss = hm_b & (~h_ok)
        h_cnt = hm_b.float().sum(dim=1, keepdim=True).clamp(min=1.0)
        miss_frac = (h_miss.float().sum(dim=1, keepdim=True) / h_cnt).expand(B, M)

        same_cat_all = (cc[:, :, None] == hc[:, None, :]) & hm_b[:, None, :] & cm[:, :, None]
        same_miss = same_cat_all & h_miss[:, None, :]
        same_miss_f = same_miss.float()

        miss_same_any = same_miss.any(dim=-1).float()
        miss_same_cnt = torch.log1p(same_miss_f.sum(dim=-1)) / 5.5

        hp = torch.arange(H, dtype=torch.float32, device=dev)[None, None, :]
        rec_w = torch.exp(-hp / 20.0)
        miss_same_rec = (same_miss_f * rec_w).sum(dim=-1).clamp(max=10.0) / 10.0

        deep_et = ((et == 6) | (et == 8) | (et == 9) | (et == 10)) & h_miss
        miss_same_deep = torch.log1p((same_miss & deep_et[:, None, :]).float().sum(dim=-1)) / 5.5

        # 2. event_source 5..30 signals (layers.py:530 stops at es <= 4)
        es_5_15 = (es >= 5) & (es <= 15) & hm_b
        es_16_30 = (es >= 16) & (es <= 30) & hm_b
        es_ge5_frac = (((es >= 5) & hm_b).float().sum(dim=1, keepdim=True) / h_cnt).expand(B, M)
        sc_es_5_15 = torch.log1p((same_cat_all & es_5_15[:, None, :]).float().sum(dim=-1)) / 5.5
        sc_es_16_30 = torch.log1p((same_cat_all & es_16_30[:, None, :]).float().sum(dim=-1)) / 5.5

        feats = torch.stack(
            [
                miss_same_any,
                miss_same_cnt,
                miss_same_rec,
                miss_same_deep,
                miss_frac,
                sc_es_5_15,
                sc_es_16_30,
                es_ge5_frac,
            ],
            dim=-1,
        )
        return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0) * cmf[..., None]

    def forward(
        self,
        x_or_batch: Any,
        batch: Optional[Mapping[str, Any]] = None,
        enc_ctx: Optional[Mapping[str, Any]] = None,
    ) -> Tensor:
        """Accept both live InputEncoder 3-arg `(x, batch, enc_ctx)` AND direct 1-arg `(batch,)`."""
        eff_batch = x_or_batch if isinstance(x_or_batch, Mapping) else batch
        if eff_batch is None:
            raise ContractViolationError("Wave4InputFixesModule.forward requires a batch mapping")
        cm = eff_batch["cm"].bool()
        with fp32_autocast_disabled(cm):
            feats = self.extract_features(eff_batch)
            h = self.drop(self.act(self.fc1(self.norm(feats))))
            dx = self.out_proj(h) * cm.float()[..., None]
        if isinstance(x_or_batch, Tensor):
            return dx.to(x_or_batch.dtype)
        return dx


# ==============================================================================
# 2b. BT3 Bridge B (`bt3_beh_metric`) InputEncoder 3-Arg Adapter
# ==============================================================================
def _resolve_bt3_ckpt_path(ckpt_path: Optional[str]) -> str:
    cands: List[Path] = []
    if ckpt_path:
        cands.append(Path(str(ckpt_path)))
    cands.extend(
        [
            _LOCAL_BT3_DIR / "checkpoints" / "bridge_b_cloud_192d.pt",
            _LOCAL_BT3_CKPT,
            Path(DEFAULT_BT3_BRIDGE_B_CKPT),
        ]
    )
    for c in cands:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(f"BT3 bridge_b.pt not found in {[str(c) for c in cands]}")


def register_bt3_beh_metric_wave4() -> bool:
    """Register `bt3_beh_metric` with exact InputEncoder 3-arg `(x, batch, enc_ctx)` compatibility.

    Non-destructively wraps `bt3_content_beh_bridge/bt3_plugin.py:BT3BehMetricModule` (which uses
    a 2-arg `(batch, encoded_state)` signature) so live `ranker_core.models.inputs.InputEncoder.forward`
    (`mod(x, batch, enc_ctx)` at `inputs.py:2358`) executes cleanly with ZERO edits to `bt3_plugin.py`.
    """
    for bt3_dir in (
        Path("/workspace/avito/coldstart_wave4/bt3_content_beh_bridge"),
        _LOCAL_BT3_DIR,
    ):
        if bt3_dir.is_dir() and str(bt3_dir) not in sys.path:
            sys.path.insert(0, str(bt3_dir))
    try:
        from bt3_plugin import BT3BehMetricModule  # type: ignore[import-not-found]
    except ImportError:
        return False

    @INPUT_MODULES.register("bt3_beh_metric", overwrite=True)
    class Wave4BT3BehMetricModule(BT3BehMetricModule):  # type: ignore[misc, valid-type]
        def __init__(
            self,
            d: int,
            config: Any = None,
            ckpt_path: Optional[str] = None,
            hidden_proj: int = 0,
            **kwargs: Any,
        ) -> None:
            resolved = _resolve_bt3_ckpt_path(ckpt_path)
            super().__init__(d=d, ckpt_path=resolved, hidden_proj=hidden_proj, **kwargs)

        def forward(
            self,
            x_or_batch: Any,
            batch_or_state: Any,
            enc_ctx: Optional[Mapping[str, Any]] = None,
        ) -> Tensor:
            if isinstance(x_or_batch, Mapping):
                return super().forward(x_or_batch, batch_or_state)
            if enc_ctx is None:
                raise ContractViolationError(
                    "Wave4BT3BehMetricModule.forward(x, batch, enc_ctx) requires enc_ctx"
                )
            dx = super().forward(batch_or_state, enc_ctx)
            return dx.to(x_or_batch.dtype) if isinstance(x_or_batch, Tensor) else dx

    return True


register_bt3_beh_metric_wave4()


# ==============================================================================
# 2c. BT6 Bridge Q (`bt6_bridge_q`) InputEncoder 3-Arg Adapter (Default Q12!)
# ==============================================================================
DEFAULT_BT6_BRIDGE_Q_CKPT = "/workspace/avito/coldstart_wave4/bt6_bridge_q/checkpoints/bridge_q_mse_mlp.pt"
DEFAULT_BT6_Q_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 6, 11)
_LOCAL_BT6_DIR = _THIS_FILE.parent.parent / "bt6_bridge_q"
_LOCAL_BT6_CKPT = _LOCAL_BT6_DIR / "checkpoints" / "bridge_q_mse_mlp.pt"


def _resolve_bt6_ckpt_path(ckpt_path: Optional[str]) -> str:
    cands: List[Path] = []
    if ckpt_path:
        cands.append(Path(str(ckpt_path)))
    cands.extend(
        [
            _LOCAL_BT6_CKPT,
            Path(DEFAULT_BT6_BRIDGE_Q_CKPT),
        ]
    )
    for c in cands:
        if c.is_file():
            return str(c)
    raise FileNotFoundError(f"BT6 bridge_q_mse_mlp.pt not found in {[str(c) for c in cands]}")


def register_bt6_bridge_q_wave4() -> bool:
    """Register `bt6_bridge_q` with exact InputEncoder 3-arg `(x, batch, enc_ctx)` compatibility.

    Non-destructively wraps `bt6_bridge_q/bt6_bridge_q_plugin.py:BT6BridgeQModule` with default
    cloud/local checkpoint resolution and default `keep_indices=(0,1,2,3,6,11)` (`Q12`).
    """
    for bt6_dir in (
        Path("/workspace/avito/coldstart_wave4/bt6_bridge_q"),
        _LOCAL_BT6_DIR,
    ):
        if bt6_dir.is_dir() and str(bt6_dir) not in sys.path:
            sys.path.insert(0, str(bt6_dir))
    try:
        from bt6_bridge_q_plugin import BT6BridgeQModule  # type: ignore[import-not-found]
    except ImportError:
        return False

    @INPUT_MODULES.register("bt6_bridge_q", overwrite=True)
    class Wave4BT6BridgeQModule(BT6BridgeQModule):  # type: ignore[misc, valid-type]
        def __init__(
            self,
            d: int,
            config: Any = None,
            ckpt_path: Optional[str] = None,
            keep_indices: Optional[Sequence[int]] = DEFAULT_BT6_Q_INDICES,
            hidden_proj: int = 0,
            **kwargs: Any,
        ) -> None:
            resolved = _resolve_bt6_ckpt_path(ckpt_path)
            super().__init__(
                d=d,
                ckpt_path=resolved,
                keep_indices=keep_indices,
                hidden_proj=hidden_proj,
                **kwargs,
            )

        def forward(
            self,
            x_or_batch: Any,
            batch_or_state: Any,
            enc_ctx: Optional[Mapping[str, Any]] = None,
        ) -> Tensor:
            if isinstance(x_or_batch, Mapping):
                return super().forward(x_or_batch, batch_or_state)
            if enc_ctx is None:
                raise ContractViolationError(
                    "Wave4BT6BridgeQModule.forward(x, batch, enc_ctx) requires enc_ctx"
                )
            dx = super().forward(batch_or_state, enc_ctx)
            return dx.to(x_or_batch.dtype) if isinstance(x_or_batch, Tensor) else dx

    return True


register_bt6_bridge_q_wave4()


# ==============================================================================
# 3. Train-Only Batch Wrapper: SL_Hist_v2 + stochastic horizon-masking Stochastic Pop-Light Dropout
# ==============================================================================
def apply_stochastic_pop_light_dropout(
    batch: Mapping[str, Any],
    pop_light_indices: Sequence[int],
    *,
    drop_p: float = 0.25,
    training: bool = True,
) -> Dict[str, Any]:
    """stochastic horizon-masking compliant train-only per-feed stochastic dropout of stale popularity cols (0% in eval!)."""
    out = dict(batch)
    if (not training) or float(drop_p) <= 0.0 or not pop_light_indices:
        return out
    ca = out.get("ca")
    if not isinstance(ca, Tensor) or ca.ndim != 3:
        return out
    B = int(ca.shape[0])
    idx = [int(i) for i in pop_light_indices if 0 <= int(i) < int(ca.shape[-1])]
    if not idx:
        return out
    # Branchless fused masked_fill (ZERO `.any()` or `nonzero` GPU-CPU sync!).
    drop_feed = torch.rand((B,), device=ca.device) < float(drop_p)
    col_mask = torch.zeros((int(ca.shape[-1]),), dtype=torch.bool, device=ca.device)
    col_mask[idx] = True
    mask_3d = drop_feed[:, None, None] & col_mask[None, None, :]
    out["ca"] = ca.masked_fill(mask_3d, float("nan"))
    return out


def wrap_train_transfer_wave4(
    base_transfer: Callable[[Mapping[str, Any]], Dict[str, Any]],
    *,
    sl_trunc_n1: Tuple[int, int] = (100, 109),
    sl_long_th: int = 116,
    caus_schema: Optional[Mapping[str, Any]] = None,
    pop_light_drop_p: float = 0.0,
    training: bool = True,
) -> Callable[[Mapping[str, Any]], Dict[str, Any]]:
    """Wrap any `BatchTransfer` (HSTU / TabM / ranker_core) with train-only SL_Hist_v2 + optional stochastic pop drop."""
    pop_idx: List[int] = []
    if caus_schema is not None and float(pop_light_drop_p) > 0.0:
        pop_idx = resolve_pop_light_caus_indices(
            caus_schema,
            drop_blocks=POP_LIGHT_DROP_BLOCKS_DEFAULT,
            drop_fs_prefixes=POP_LIGHT_DROP_FS_PREFIXES_DEFAULT,
        )

    def _wrapped(raw_batch: Mapping[str, Any]) -> Dict[str, Any]:
        b = base_transfer(raw_batch)
        if not training:
            return b
        lo_cap, hi_cap = int(sl_trunc_n1[0]), int(sl_trunc_n1[1])
        if lo_cap > 0:
            b = compact_history_sl_v2(
                b,
                lo_cap=lo_cap,
                hi_cap=hi_cap,
                long_th=int(sl_long_th),
                training=True,
            )
        if pop_idx and float(pop_light_drop_p) > 0.0:
            b = apply_stochastic_pop_light_dropout(
                b,
                pop_idx,
                drop_p=float(pop_light_drop_p),
                training=True,
            )
        return b

    return _wrapped


# ==============================================================================
# 4. Wave-4 + E-02a + I-06 (2-Stage PF -> FA) Config Generator
# ==============================================================================
def _load_template(rel_path: str) -> Dict[str, Any]:
    for root in (_AVITO_ROOT, Path("/workspace/avito"), Path(".")):
        cand = root / rel_path
        if cand.is_file():
            return json.loads(cand.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Could not find base template {rel_path!r}")


def _set_m4p25(d: Dict[str, Any]) -> None:
    for ef in d.get("extra_features", []):
        ef.pop("mask_cols", None)
        ef.pop("mask_cols_p", None)
        if ef.get("name") == "live_fresh":
            ef["mask_cols"] = [11, 12, 13, 14]
            ef["mask_cols_p"] = 0.25


def _attach_wave4_fixes(
    d: Dict[str, Any],
    *,
    use_terminal_stop: bool = True,
    use_input_fixes: bool = True,
    pop_light_drop_p: float = 0.0,
) -> None:
    if use_terminal_stop:
        d["pos_bias"]["kind"] = "wave4_stop_terminal"
    if use_input_fixes:
        mods = list(d["model"].get("extra_input_modules", []))
        if "wave4_input_fixes" not in mods:
            mods.append("wave4_input_fixes")
        d["model"]["extra_input_modules"] = mods
        kw = dict(d["model"].get("extra_input_kwargs", {}))
        kw["wave4_input_fixes"] = {"hidden": 64, "drop": 0.05}
        d["model"]["extra_input_kwargs"] = kw
    bb_kw = dict(d["model"].get("custom_backbone_kwargs", {}))
    bb_kw["sl_trunc_n1"] = [100, 109]
    bb_kw["sl_long_th"] = 116
    bb_kw["pop_light_drop_p"] = float(pop_light_drop_p)
    bb_kw["use_pop_light"] = False  # stochastic horizon-masking invariant: NEVER permanently amputate uk_c/oc_c/tm_c at eval()!
    d["model"]["custom_backbone_kwargs"] = bb_kw


def _write_validated_cfg(d: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    cfg = ExperimentConfig.from_dict(d)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{cfg.tag}.json"
    text = json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n"
    dst.write_bytes(text.encode("utf-8"))
    raw = dst.read_bytes()
    assert b"\r" not in raw, f"{dst} contains CR!"
    return {
        "tag": cfg.tag,
        "path": str(dst),
        "arch": cfg.model.arch,
        "d": cfg.model.d,
        "pos_bias": cfg.pos_bias.kind,
        "grad_ckpt": cfg.model.grad_ckpt,
        "distill_w": cfg.loss.distill_w,
        "teacher": cfg.loss.teacher_path,
        "extra_input_modules": list(cfg.model.extra_input_modules),
        "config_hash": cfg.config_hash(),
        "sha16": hashlib.sha256(raw).hexdigest()[:16],
    }


def generate_wave4_configs(
    out_dir: Union[str, Path],
    *,
    p07_teacher_path: str = DEFAULT_P07_TEACHER,
    seqar64_dir: str = DEFAULT_SEQAR64_DIR,
    stage1_hstu_ckpt: str = DEFAULT_STAGE1_HSTU_V2,
    bt3_bridge_b_ckpt: str = DEFAULT_BT3_BRIDGE_B_CKPT,
) -> List[Dict[str, Any]]:
    """Generate and strictly validate all 9 Wave-4 / E-02a / I-06 / BT3 cloud configs."""
    _ensure_builtin_registries()
    register_hstu_joint()
    register_bt3_beh_metric_wave4()
    register_bt6_bridge_q_wave4()
    out_p = Path(out_dir)
    emitted: List[Dict[str, Any]] = []

    # 1. Wave-4 HSTU-Joint d=512 L=8 (P07 3-paradigm KD + TerminalStop + InputFixes + SL_Hist_v2 + Procrustes)
    hstu_d = _load_template("seq_tab_models/configs/hstu/ms1_v2_hstu512_l8_proc_p06kd_s6014.json")
    hstu_d["tag"] = "w4_p07_hstu512_l8_s6041"
    hstu_d["description"] = (
        f"Wave-4 HSTU-Joint d=512 L=8 + P07 3-Paradigm Super-Teacher KD + wave4_stop_terminal (0.338 nats) "
        f"+ wave4_input_fixes (same_ch/es5..30, 0 dead norms) + SL_Hist_v2 + Procrustes(beh1) + m4p25; "
        f"launch with --stage1-ckpt {stage1_hstu_ckpt}."
    )
    _set_m4p25(hstu_d)
    _attach_wave4_fixes(hstu_d, pop_light_drop_p=0.0)
    hstu_d["loss"]["distill_w"] = 1.0
    hstu_d["loss"]["teacher_path"] = p07_teacher_path
    hstu_d["train"]["seed"] = 6041
    emitted.append(_write_validated_cfg(hstu_d, out_p))

    # 2. Wave-4 TabM-PLR d=512 k=32 (P07 KD + grad_ckpt=False! + TerminalStop + InputFixes + SL_Hist_v2 + train-only stochastic pop_light drop!)
    tabm_d = _load_template("seq_tab_models/configs/tabm/ms1_v2_tabm512_k32_proc_p06kd_s7012.json")
    tabm_d["tag"] = "w4_p07_tabm512_k32_s7041"
    tabm_d["description"] = (
        "Wave-4 TabM-PLR d=512 k=32 (grad_ckpt=False for 96GB PRO6000!) + P07 3-Paradigm KD + "
        "wave4_stop_terminal + wave4_input_fixes + SL_Hist_v2 + train-only pop_light_drop_p=0.25 (0% eval drop!) + m4p25."
    )
    _set_m4p25(tabm_d)
    _attach_wave4_fixes(tabm_d, pop_light_drop_p=0.25)
    tabm_d["model"]["grad_ckpt"] = False
    tabm_d["loss"]["distill_w"] = 1.0
    tabm_d["loss"]["teacher_path"] = p07_teacher_path
    tabm_d["train"]["seed"] = 7041
    emitted.append(_write_validated_cfg(tabm_d, out_p))

    # 3. Wave-4 ranker_core M3 uf2_pf d=512 (P07 KD + TerminalStop + InputFixes + SL_Hist_v2 + m4p25)
    uf2_d = _load_template("ranker_core/configs/experiments/m3_m4p25_kd10_g35_stab_uf2pf_d512_ep2_s2006.json")
    uf2_d["tag"] = "w4_p07_uf2pf_d512_s8041"
    uf2_d["description"] = (
        "Wave-4 ranker_core uf2_pf d=512 h=16 (60M) + P07 3-Paradigm KD + wave4_stop_terminal + "
        "wave4_input_fixes + SL_Hist_v2 + m4p25."
    )
    _set_m4p25(uf2_d)
    _attach_wave4_fixes(uf2_d, pop_light_drop_p=0.0)
    uf2_d["loss"]["distill_w"] = 1.0
    uf2_d["loss"]["teacher_path"] = p07_teacher_path
    uf2_d["train"]["seed"] = 8041
    emitted.append(_write_validated_cfg(uf2_d, out_p))

    # 4. Wave-4 ranker_core M3 slotsub d=512 + I-02v2 (P07 KD + TerminalStop + InputFixes + SL_Hist_v2 + m4p25)
    ss_d = _load_template("ranker_core/configs/experiments/m3_m4p25_kd10_g35_stab_i02v2_slotsub_d512_ep2_s2004.json")
    ss_d["tag"] = "w4_p07_slotsub_i02v2_d512_s8042"
    ss_d["description"] = (
        "Wave-4 ranker_core slotsub d=512 + I-02v2 (72M) + P07 3-Paradigm KD + wave4_stop_terminal + "
        "wave4_input_fixes + SL_Hist_v2 + m4p25."
    )
    _set_m4p25(ss_d)
    _attach_wave4_fixes(ss_d, pop_light_drop_p=0.0)
    ss_d["ideas"] = ["horizon_censor_v2"]
    ss_d["model"]["extra_input_kwargs"]["horizon_censor_v2"] = dict(I02V2_KWARGS)
    ss_d["loss"]["distill_w"] = 1.0
    ss_d["loss"]["teacher_path"] = p07_teacher_path
    ss_d["train"]["seed"] = 8042
    emitted.append(_write_validated_cfg(ss_d, out_p))

    # 5. E-02a (`seqar_dense64_v1`) clean 1-factor + Wave-4 upgrade on uf2_pf d=384
    e02a_d = _load_template("ranker_core/configs/experiments/m3_m4p25_kd10_g35_stab_uf2pf_d384_ep165_s1002.json")
    e02a_d["tag"] = "w4_e02a_seqar64_uf2pf_d384_s8051"
    e02a_d["description"] = (
        "Wave-4 E-02a (seqar_dense64_v1 64d feed-level Procrustes+PCA trajectory) + P07 KD + "
        "wave4_stop_terminal + wave4_input_fixes + SL_Hist_v2 + m4p25."
    )
    _set_m4p25(e02a_d)
    _attach_wave4_fixes(e02a_d, pop_light_drop_p=0.0)
    e02a_d["extra_features"].append(
        {
            "dir_path": seqar64_dir,
            "drop_feed": 0.0,
            "feed_level": True,
            "name": "seqar_dense64",
            "prefix": "seqar_dense64",
            "regime_paths": {
                "G": f"{seqar64_dir}/val_G.npy",
                "L": f"{seqar64_dir}/val_L.npy",
                "P": f"{seqar64_dir}/val_P.npy",
                "PrealGAP": f"{seqar64_dir}/val_PrealGAP.npy",
                "PrealOLD": f"{seqar64_dir}/val_PrealOLD.npy",
                "test": f"{seqar64_dir}/test.npy",
                "train": f"{seqar64_dir}/train.npy",
            },
        }
    )
    e02a_d["ideas"] = ["seqar_dense64_v1"]
    e02a_d["model"]["extra_input_modules"].append("seqar_dense64_v1")
    e02a_d["model"]["extra_input_kwargs"]["seqar_dense64_v1"] = {
        "cat_dim": 32,
        "drop": 0.1,
        "drop_feed": 0.1,
        "extra_key": "seqar_dense64",
        "hidden": 128,
        "n_cats": 64,
        "scalar_dim": 8,
        "traj_dim": 56,
    }
    e02a_d["loss"]["distill_w"] = 1.0
    e02a_d["loss"]["teacher_path"] = p07_teacher_path
    e02a_d["train"]["epochs"] = 2.0
    e02a_d["train"]["seed"] = 8051
    emitted.append(_write_validated_cfg(e02a_d, out_p))

    # 6. I-06 Stage-1 (PF caus=0 backbone pretrain, clean max_b=512 — NO old max_b=96 / parts[:2] bugs!)
    i06_s1 = _load_template("ranker_core/configs/experiments/m3_m4p25_kd10_g35_stab_uf2pf_d384_ep165_s1002.json")
    i06_s1["tag"] = "w4_i06_stage1_pf_uf2pf_d384_s8061"
    i06_s1["description"] = (
        "Wave-4 I-06 Stage-1 (2-Stage PF->FA un-confounded re-test): caus=0, extra_features=[], "
        "max_b=512 (fixes D-28/max_b=96), wave4_stop_terminal + wave4_input_fixes + SL_Hist_v2, 1.0 ep."
    )
    i06_s1["causal"]["enabled"] = False
    i06_s1["causal"]["expected_caus_dim"] = 0
    i06_s1["extra_features"] = []
    _attach_wave4_fixes(i06_s1, pop_light_drop_p=0.0)
    i06_s1["loss"]["distill_w"] = 0.5
    i06_s1["loss"]["teacher_path"] = p07_teacher_path
    i06_s1["train"]["epochs"] = 1.0
    i06_s1["train"]["seed"] = 8061
    emitted.append(_write_validated_cfg(i06_s1, out_p))

    # 7. I-06 Stage-2 (FA 218c + P-04 transfer from Stage-1 PF ckpt using fixed trainer.py:89 new_blocks!)
    i06_s2 = _load_template("ranker_core/configs/experiments/m3_m4p25_kd10_g35_stab_uf2pf_d384_ep165_s1002.json")
    i06_s2["tag"] = "w4_i06_stage2_fa_uf2pf_d384_s8061"
    i06_s2["description"] = (
        "Wave-4 I-06 Stage-2 (FA 218c + P-04 transfer from Stage-1 PF ckpt): uses fixed _is_new_block_param "
        "(trainer.py:89), freeze_steps=300, lr=0.0008 / lr_trunk=0.0004, max_b=512, m4p25, 1.5 ep."
    )
    _set_m4p25(i06_s2)
    _attach_wave4_fixes(i06_s2, pop_light_drop_p=0.0)
    i06_s2["train"]["init_ckpt"] = "/workspace/avito/work/wave4_i06/w4_i06_stage1_pf_uf2pf_d384_s8061/ckpt_last.pt"
    i06_s2["train"]["epochs"] = 1.5
    i06_s2["train"]["seed"] = 8061
    i06_s2["optim"]["lr"] = 0.0008
    i06_s2["optim"]["lr_trunk"] = 0.0004
    i06_s2["optim"]["freeze_steps"] = 300
    i06_s2["optim"]["new_blocks"] = ["caus_enc", "extra_enc", "c_side", "c_hw"]
    i06_s2["loss"]["distill_w"] = 1.0
    i06_s2["loss"]["teacher_path"] = p07_teacher_path
    emitted.append(_write_validated_cfg(i06_s2, out_p))

    # 8. Wave-4 BT3 Bridge B on ranker_core uf2_pf d=512 (`s8045`: TerminalStop + InputFixes + bt3_beh_metric + SL_Hist_v2)
    bt3_uf2 = _load_template("ranker_core/configs/experiments/m3_m4p25_kd10_g35_stab_uf2pf_d512_ep2_s2006.json")
    bt3_uf2["tag"] = "w4_p07_bt3_uf2pf_d512_s8045"
    bt3_uf2["description"] = (
        "Wave-4 BT3 Bridge B (`bt3_beh_metric` +3.18..+3.36s ORTH 3/3 regimes x 2/2 days) on uf2_pf d=512 + "
        "P07 KD + wave4_stop_terminal + wave4_input_fixes (8d) + SL_Hist_v2 + m4p25."
    )
    _set_m4p25(bt3_uf2)
    _attach_wave4_fixes(bt3_uf2, use_terminal_stop=True, use_input_fixes=True, pop_light_drop_p=0.0)
    bt3_uf2["model"]["extra_input_modules"].append("bt3_beh_metric")
    bt3_uf2["model"]["extra_input_kwargs"]["bt3_beh_metric"] = {
        "ckpt_path": bt3_bridge_b_ckpt,
        "hidden_proj": 0,
    }
    bt3_uf2["loss"]["distill_w"] = 1.0
    bt3_uf2["loss"]["teacher_path"] = p07_teacher_path
    bt3_uf2["train"]["seed"] = 8045
    emitted.append(_write_validated_cfg(bt3_uf2, out_p))

    # 9. Wave-4 BT3 Bridge B on HSTU-Joint d=512 L=8 (`s6042`: TerminalStop + bt3_beh_metric + SL_Hist_v2 + Procrustes)
    bt3_hstu = _load_template("seq_tab_models/configs/hstu/ms1_v2_hstu512_l8_proc_p06kd_s6014.json")
    bt3_hstu["tag"] = "w4_p07_bt3_hstu512_l8_s6042"
    bt3_hstu["description"] = (
        f"Wave-4 BT3 Bridge B (`bt3_beh_metric` +3.18..+3.36s ORTH) on HSTU-Joint d=512 L=8 + P07 KD + "
        f"wave4_stop_terminal + SL_Hist_v2 + Procrustes(beh1) + m4p25; launch with --stage1-ckpt {stage1_hstu_ckpt}."
    )
    _set_m4p25(bt3_hstu)
    _attach_wave4_fixes(bt3_hstu, use_terminal_stop=True, use_input_fixes=False, pop_light_drop_p=0.0)
    bt3_hstu["model"]["extra_input_modules"] = ["bt3_beh_metric"]
    bt3_hstu["model"]["extra_input_kwargs"] = {
        "bt3_beh_metric": {
            "ckpt_path": bt3_bridge_b_ckpt,
            "hidden_proj": 0,
        }
    }
    bt3_hstu["loss"]["distill_w"] = 1.0
    bt3_hstu["loss"]["teacher_path"] = p07_teacher_path
    bt3_hstu["train"]["seed"] = 6042
    emitted.append(_write_validated_cfg(bt3_hstu, out_p))

    manifest_path = out_p / "wave4_config_manifest.json"
    manifest_path.write_bytes((json.dumps(emitted, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return emitted


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate Wave-4 / E-02a / I-06 / BT3 configs.")
    ap.add_argument(
        "--out-dir",
        default=str(_THIS_FILE.parent / "generated_configs"),
        help="Output directory for generated JSON configs",
    )
    ap.add_argument("--p07-teacher", default=DEFAULT_P07_TEACHER)
    ap.add_argument("--seqar64-dir", default=DEFAULT_SEQAR64_DIR)
    ap.add_argument("--stage1-hstu-ckpt", default=DEFAULT_STAGE1_HSTU_V2)
    ap.add_argument("--bt3-bridge-b-ckpt", default=DEFAULT_BT3_BRIDGE_B_CKPT)
    args = ap.parse_args(argv)
    res = generate_wave4_configs(
        args.out_dir,
        p07_teacher_path=args.p07_teacher,
        seqar64_dir=args.seqar64_dir,
        stage1_hstu_ckpt=args.stage1_hstu_ckpt,
        bt3_bridge_b_ckpt=args.bt3_bridge_b_ckpt,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
