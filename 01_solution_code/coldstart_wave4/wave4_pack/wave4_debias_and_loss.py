#!/usr/bin/env python3
"""Wave-4 Orthogonal Debiasing & Loss Upgrades (`DualHeadRF1` + `Cascade w_below` + `K>=2 MC-BCE`).

Strictly isolated inside `01_solution_code/coldstart_wave4/wave4_pack\\` (ZERO edits to `ranker_core/`,
`seq_tab_models/`, or the existing 7 Wave-4 configs!).

Provides two genuinely orthogonal debiasing/loss mechanisms attacking the two largest remaining
shared handicaps found in Round-2 audits (#14, #17):

  1. `DualHeadRF1OutputHead` (Decoupled `rf==1` Residual Adapter Head):
     - `s_rf1 = s_shared + zero_init_mlp(h_cand)` (strictly FP32, Contract #6).
     - Trained jointly from step 0:
         * `rf == 0` (ordered) feeds update ONLY `s_shared` + `PosBias` (exact `0.0` gradient
           into `rf1_adapter` — directly defeats the `78.3%` `rf==0` confounding gradient
           without `F-03`'s 3rd-pass memorization!).
         * `rf == 1` (randomized) feeds update BOTH `s_shared` AND `rf1_adapter`.
         * At `eval()`, ALWAYS outputs `s_rf1 = s_shared + delta_rf1` (100% unbiased target).
     - Exact `0.0` delta at step 0 (`rf1_out` zero-init), optional L2 reg `rf1_delta_reg`,
       G4.1 permutation-equivariant, G4.2 batch-size invariant, G4.5 exact `0.0` pad grad.

  2. `wave4_cascade_mc` (`@LOSSES.register("wave4_cascade_mc")`) & `Wave4DebiasedCompositeLoss`:
     - **Cascade `w_below` (`w_below_rf0 = 0.50`, strictly `1.0` on `rf == 1`!):**
       Fixes `losses.py:76` (`del wneg`) by down-weighting unclicked items strictly below the
       deepest click (`pos > last_click_pos`) ONLY on `rf == 0` ordered feeds via exact weighted
       listwise softmax CE (`logsumexp(z_scaled + log(item_w))`), while keeping `w_neg == 1.0`
       bit-exact on `rf == 1` randomized feeds (and bit-exact stock `idcg_ce` when `w_below_rf0=1`).
     - **`K >= 2` Conditional Temperature Smoothing + Calibrated Multi-Label BCE:**
       Fixes Probe D's `K >= 2` over-sharpening (`cal_invT: 1.035 (K=1) -> 0.938 (K>=3)` on `25.5%`
       of feeds) via `tau_K = 1 + alpha_mc * clamp(K-1, 0, 3) * I[K>=2]` + feed-centered `K>=2`
       multi-label BCE on `s + pb.detach()` (**exact `0.0` grad into `PosBias`**, **exact `0.0`
       effect on `K == 1`**!).

  3. `generate_wave4_debias_configs(out_dir)`:
     - Emits 2 clean opt-in configs (`w4_p07_dualhead_uf2pf_d512_s8043.json` and
       `w4_p07_cascade_mc_uf2pf_d512_s8044.json`) validated by `ExperimentConfig.from_dict()`
       with ZERO impact on existing Wave-4 configs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

_THIS_FILE = Path(__file__).resolve()
_WAVE4_ROOT = _THIS_FILE.parents[1]
_AVITO_ROOT = _THIS_FILE.parents[2]
for _cand in (
    _WAVE4_ROOT,
    _AVITO_ROOT / "ranker_core",
    _AVITO_ROOT,
    Path("/workspace/avito/ranker_core"),
    Path("/workspace/seq_tab_models"),
):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from ranker_core.cli import _ensure_builtin_registries  # noqa: E402
from ranker_core.core.config import ExperimentConfig, LossConfig  # noqa: E402
from ranker_core.core.registry import LOSSES  # noqa: E402
from ranker_core.core.types import ContractViolationError  # noqa: E402
from ranker_core.models.backbones import BackboneOutput  # noqa: E402
from ranker_core.models.head import FP32OutputHead, ModelOutput, RankerModel  # noqa: E402
from ranker_core.models.inputs import EncodedFeed  # noqa: E402
from ranker_core.models.layers import FP32LayerNorm, FP32Linear, fp32_autocast_disabled  # noqa: E402
from ranker_core.training.losses import CompositeLoss, _idcg_binary  # noqa: E402

from wave4_pack.wave4_fixes_and_trainval_plan import (  # noqa: E402
    DEFAULT_P07_TEACHER,
    _attach_wave4_fixes,
    _load_template,
    _set_m4p25,
    _write_validated_cfg,
)


# ==============================================================================
# 1. Decoupled rf==1 Residual Adapter Output Head
# ==============================================================================
class DualHeadRF1OutputHead(FP32OutputHead):
    """FP32OutputHead + zero-init decoupled `rf==1` residual adapter (`s_rf1 = s_shared + delta_rf1`).

    Guarantees:
      - Step-0 parity: `rf1_out` is zero-initialized (`delta_rf1 == 0.0` identically at step 0).
      - Joint step-0 training with ZERO `rf==0` contamination:
          * During `train()`, `rf1_adapter` executes ONLY on `rf == 1` feeds -> mathematically
            exact `0.0` gradient into `rf1_adapter` from `rf == 0` feeds!
          * During `eval()`, ALWAYS applies `s_rf1 = s_shared + delta_rf1` (unbiased `rf==1` target).
      - Contract #6 FP32 output, G4.1 permutation equivariant, G4.2 batch-size invariant,
        G4.5 exact `0.0` on `~cm`.
    """

    def __init__(
        self,
        config: ExperimentConfig,
        *,
        rf1_hidden: int = 128,
        rf1_drop: float = 0.05,
        rf1_delta_reg: float = 1e-3,
        rf1_delta_clip: float = 4.0,
        ddp_zero_touch: bool = False,
    ) -> None:
        super().__init__(config)
        if int(rf1_hidden) <= 0:
            raise ContractViolationError(f"rf1_hidden must be > 0, got {rf1_hidden}")
        if float(rf1_delta_reg) < 0.0:
            raise ContractViolationError(f"rf1_delta_reg must be >= 0, got {rf1_delta_reg}")

        self.rf1_hidden = int(rf1_hidden)
        self.rf1_delta_reg = float(rf1_delta_reg)
        self.rf1_delta_clip = float(rf1_delta_clip)
        self.ddp_zero_touch = bool(ddp_zero_touch)

        self.rf1_norm = FP32LayerNorm(self.d)
        self.rf1_fc1 = FP32Linear(self.d, self.rf1_hidden)
        self.rf1_act = nn.SiLU()
        self.rf1_drop = nn.Dropout(float(rf1_drop))
        self.rf1_out = FP32Linear(self.rf1_hidden, 1)
        nn.init.zeros_(self.rf1_out.weight)
        nn.init.zeros_(self.rf1_out.bias)

    def _rf1_adapter_params(self) -> Tuple[nn.Parameter, ...]:
        return (
            self.rf1_norm.weight,
            self.rf1_norm.bias,
            self.rf1_fc1.weight,
            self.rf1_fc1.bias,
            self.rf1_out.weight,
            self.rf1_out.bias,
        )

    def _compute_rf1_delta(self, h_sub: Tensor, cm_sub: Tensor) -> Tensor:
        cmf = cm_sub.float()
        x = self.rf1_norm(h_sub.float()) * cmf[..., None]
        x = self.rf1_drop(self.rf1_act(self.rf1_fc1(x)))
        delta = self.rf1_out(x).squeeze(-1)
        if self.rf1_delta_clip > 0.0:
            delta = delta.clamp(-self.rf1_delta_clip, self.rf1_delta_clip)
        return delta * cmf

    def forward(
        self,
        bb: BackboneOutput,
        enc: EncodedFeed,
        batch: Mapping[str, Any],
    ) -> ModelOutput:
        base_out = super().forward(bb, enc, batch)
        cm = (~enc.cpad).bool()
        s_shared = base_out.score
        h_cand = base_out.h_cand
        if h_cand is None:
            raise ContractViolationError("DualHeadRF1OutputHead requires non-None h_cand from FP32OutputHead")

        extra_losses = dict(base_out.extra_losses)
        B = int(s_shared.shape[0])

        with fp32_autocast_disabled(s_shared):
            s_f = s_shared.float()
            cmf = cm.float()

            if not self.training:
                # At eval (val / test = 100% unbiased shuffled feeds), ALWAYS serve s_rf1!
                delta_all = self._compute_rf1_delta(h_cand, cm)
                s_out = (s_f + delta_all) * cmf
                return ModelOutput(score=s_out, aux=base_out.aux, extra_losses=extra_losses, h_cand=h_cand)

            # During training: strictly isolate rf1_adapter to rf == 1 feeds ONLY!
            if "rf" in batch:
                rf_mask = batch["rf"].bool().view(B)
            else:
                rf_mask = torch.zeros((B,), dtype=torch.bool, device=s_f.device)

            rf_idx = torch.nonzero(rf_mask, as_tuple=False).squeeze(-1)
            if rf_idx.numel() == 0:
                if self.ddp_zero_touch:
                    z_touch = sum(p.sum() for p in self._rf1_adapter_params()) * 0.0
                    s_out = (s_f + z_touch) * cmf
                else:
                    s_out = s_f * cmf
                return ModelOutput(score=s_out, aux=base_out.aux, extra_losses=extra_losses, h_cand=h_cand)

            h_sub = h_cand.index_select(0, rf_idx)
            cm_sub = cm.index_select(0, rf_idx)
            delta_sub = self._compute_rf1_delta(h_sub, cm_sub)

            # Scatter delta ONLY into rf==1 rows so rf==0 rows have 0 graph path into rf1_adapter!
            s_out = s_f.clone()
            s_out.index_copy_(0, rf_idx, s_f.index_select(0, rf_idx) + delta_sub)
            s_out = s_out * cmf

            if self.rf1_delta_reg > 0.0 and bool(cm_sub.any()):
                cm_sub_f = cm_sub.float()
                reg_val = self.rf1_delta_reg * ((delta_sub * delta_sub) * cm_sub_f).sum() / cm_sub_f.sum().clamp(min=1.0)
                extra_losses["rf1_delta_reg"] = reg_val

            return ModelOutput(score=s_out, aux=base_out.aux, extra_losses=extra_losses, h_cand=h_cand)


def upgrade_ranker_to_dualhead_rf1(
    model: RankerModel,
    *,
    rf1_hidden: int = 128,
    rf1_drop: float = 0.05,
    rf1_delta_reg: float = 1e-3,
    rf1_delta_clip: float = 4.0,
    ddp_zero_touch: bool = False,
) -> RankerModel:
    """Non-destructively upgrade any `RankerModel.head` to `DualHeadRF1OutputHead` preserving all weights."""
    if isinstance(model.head, DualHeadRF1OutputHead):
        return model
    if not isinstance(model.head, FP32OutputHead):
        raise ContractViolationError(f"Expected FP32OutputHead, got {type(model.head).__name__}")
    old_sd = model.head.state_dict()
    new_head = DualHeadRF1OutputHead(
        model.config,
        rf1_hidden=rf1_hidden,
        rf1_drop=rf1_drop,
        rf1_delta_reg=rf1_delta_reg,
        rf1_delta_clip=rf1_delta_clip,
        ddp_zero_touch=ddp_zero_touch,
    )
    missing, unexpected = new_head.load_state_dict(old_sd, strict=False)
    if unexpected:
        raise ContractViolationError(f"Unexpected keys when upgrading to DualHeadRF1OutputHead: {unexpected}")
    bad_missing = [k for k in missing if not k.startswith("rf1_")]
    if bad_missing:
        raise ContractViolationError(f"Missing non-rf1 keys when upgrading head: {bad_missing}")
    dev = next(model.head.parameters()).device
    model.head = new_head.to(dev)
    return model


# ==============================================================================
# 2. Cascade w_below (strictly rf==0) + K>=2 Calibrated Multi-Label BCE Loss
# ==============================================================================
def cascade_rf0_item_weights(
    y: Tensor,
    cm: Tensor,
    *,
    batch: Optional[Mapping[str, Any]] = None,
    w_below_rf0: float = 0.50,
) -> Tensor:
    """Return per-candidate softmax weights `[B, M]` in FP32.

    Exact Cascade Stopping Physics:
      - Positives (`y > 0.5`): weight = `1.0`.
      - All valid candidates on `rf == 1` feeds (or when `pos` absent): weight = **`1.0` strictly**.
      - Unclicked candidates strictly below the deepest click (`pos > max_{y=1} pos`) on `rf == 0`
        ordered feeds: weight = `w_below_rf0` (default `0.50`).
      - Padded slots (`~cm`): weight = `0.0`.
    """
    if float(w_below_rf0) <= 0.0 or float(w_below_rf0) > 1.0:
        raise ContractViolationError(f"w_below_rf0 must be in (0, 1], got {w_below_rf0}")

    cm_b = cm.bool()
    yf = y.float() * cm_b.float()
    w = cm_b.float()
    if float(w_below_rf0) == 1.0 or batch is None or ("pos" not in batch):
        return w

    B = int(cm_b.shape[0])
    pos = batch["pos"].to(cm_b.device).float()
    if "rf" in batch:
        is_rf0 = (~batch["rf"].to(cm_b.device).bool().view(B))[:, None]
    else:
        is_rf0 = torch.ones((B, 1), dtype=torch.bool, device=cm_b.device)

    pos_valid = torch.where(yf > 0.5, pos, torch.full_like(pos, -1e9))
    last_click_pos = pos_valid.max(dim=1, keepdim=True).values
    has_pos = (yf > 0.5).any(dim=1, keepdim=True)

    below_last_click = is_rf0 & has_pos & cm_b & (yf < 0.5) & (pos > last_click_pos)
    return torch.where(below_last_click, torch.full_like(w, float(w_below_rf0)), w)


def calibrated_multiclick_bce_per_feed(
    s_or_z: Tensor,
    y: Tensor,
    cm: Tensor,
    *,
    pb: Optional[Tensor] = None,
    mc_bce_w: float = 0.05,
) -> Tensor:
    """Feed-centered calibrated multi-label BCE strictly on `K >= 2` feeds (exact `0.0` on `K == 1`).

    Uses `z_det = s + pb.detach()` when `pb` is provided so `PosBias` receives exact `0.0` gradient!
    """
    cm_b = cm.bool()
    cmf = cm_b.float()
    yf = y.float() * cmf
    B = int(cm_b.shape[0])
    if float(mc_bce_w) <= 0.0 or cm_b.shape[1] == 0:
        return torch.zeros((B,), dtype=torch.float32, device=cm_b.device)

    with fp32_autocast_disabled(s_or_z):
        if pb is not None:
            z_det = s_or_z.float() + pb.detach().float()
        else:
            z_det = s_or_z.float()
        n_cm = cmf.sum(dim=1, keepdim=True).clamp(min=1.0)
        k_pos = yf.sum(dim=1)  # [B]
        is_mc = (k_pos >= 1.5).float()  # exact 0.0 for K <= 1!

        mu_f = (z_det * cmf).sum(dim=1, keepdim=True) / n_cm
        z_cen = (z_det - mu_f) * cmf
        # Smooth empirical per-feed base-rate offset log((K + 0.5) / (M - K + 0.5))
        neg_cnt = (n_cm.squeeze(1) - k_pos).clamp(min=0.5)
        off_b = torch.log((k_pos + 0.5) / (neg_cnt + 0.5))
        logits = (z_cen + off_b[:, None]) * cmf
        bce = F.binary_cross_entropy_with_logits(logits, yf, reduction="none") * cmf
        l_feed = bce.sum(dim=1) / n_cm.squeeze(1)
        return l_feed * is_mc * float(mc_bce_w)


@LOSSES.register("wave4_cascade_mc", overwrite=True)
def wave4_cascade_mc(
    z: Tensor,
    y: Tensor,
    cm: Tensor,
    wneg: Optional[Tensor] = None,
    *,
    s: Optional[Tensor] = None,
    pb: Optional[Tensor] = None,
    batch: Optional[Mapping[str, Any]] = None,
    is_train: bool = True,
    idcg_norm: float = 1.133,
    w_below_rf0: float = 0.50,
    alpha_mc: float = 0.025,
    mc_bce_w: float = 0.05,
) -> Tensor:
    """Weighted Cascade (`rf==0` `w_below`) + `K>=2` Temp-Smoothed IDCG-CE + Calibrated `K>=2` BCE.

    Bit-exact identity with stock `idcg_ce` when `w_below_rf0=1.0, alpha_mc=0.0, mc_bce_w=0.0`.
    """
    del wneg  # Replaced with rf-aware cascade_rf0_item_weights (strictly 1.0 on rf==1!)
    with fp32_autocast_disabled(z):
        zf = z.float()
        cm_b = cm.bool()
        cmf = cm_b.float()
        yf = y.float() * cmf
        B, M = zf.shape
        if M == 0:
            return (zf * 0.0).sum(dim=1)

        idcg, has_pos = _idcg_binary(yf, M)
        k_pos = yf.sum(dim=1)
        is_mc = (k_pos >= 1.5).float()

        # 1. Conditional K>=2 temperature smoothing (K==1 untouched: tau == 1.000)
        if float(alpha_mc) > 0.0:
            tau_k = 1.0 + float(alpha_mc) * (k_pos - 1.0).clamp(0.0, 3.0) * is_mc
            z_sc = zf / tau_k[:, None]
        else:
            z_sc = zf

        # 2. Exact Cascade w_below weighting on rf==0 ONLY (1.0 on rf==1 & positives!)
        eff_w_below = float(w_below_rf0) if is_train else 1.0
        item_w = cascade_rf0_item_weights(yf, cm_b, batch=batch, w_below_rf0=eff_w_below)
        log_w = torch.log(item_w.clamp(min=1e-6)) * cmf
        log_denom = torch.logsumexp((z_sc + log_w).masked_fill(~cm_b, -1e4), dim=1, keepdim=True)
        lp_weighted = z_sc - log_denom
        scale = max(float(idcg_norm), 1e-6)
        l_ce = -(lp_weighted * yf).sum(dim=1) / idcg / scale
        l_ce = l_ce * has_pos.float()

        # 3. K>=2 feed-centered calibrated multi-label BCE (0.0 on K==1, 0.0 PosBias grad!)
        if float(mc_bce_w) > 0.0:
            base_s = s.float() if s is not None else zf
            l_mc = calibrated_multiclick_bce_per_feed(base_s, yf, cm_b, pb=pb, mc_bce_w=float(mc_bce_w))
            return l_ce + l_mc * has_pos.float()
        return l_ce


class Wave4DebiasedCompositeLoss(CompositeLoss):
    """Configurable CompositeLoss subclass wiring `w_below_rf0`, `alpha_mc`, and `mc_bce_w`."""

    def __init__(
        self,
        cfg: LossConfig,
        *,
        w_below_rf0: float = 0.50,
        alpha_mc: float = 0.025,
        mc_bce_w: float = 0.05,
    ) -> None:
        super().__init__(cfg)
        self.w_below_rf0 = float(w_below_rf0)
        self.alpha_mc = float(alpha_mc)
        self.mc_bce_w = float(mc_bce_w)

    def _compute_primary(
        self,
        z: Tensor,
        y: Tensor,
        cm: Tensor,
        wneg: Tensor,
        *,
        s: Optional[Tensor] = None,
        pos_bias_val: Optional[Tensor] = None,
        pos_bias: Optional[nn.Module] = None,
        batch: Optional[Mapping[str, Tensor]] = None,
        model_out: Optional[Any] = None,
        is_train: bool = True,
    ) -> Tensor:
        return wave4_cascade_mc(
            z,
            y,
            cm,
            wneg,
            s=s,
            pb=pos_bias_val,
            batch=batch,
            is_train=is_train,
            idcg_norm=self.cfg.idcg_norm,
            w_below_rf0=self.w_below_rf0,
            alpha_mc=self.alpha_mc,
            mc_bce_w=self.mc_bce_w,
        )


# ==============================================================================
# 3. Opt-In Wave-4 Debiasing / Loss Config Generator (Zero Impact on Existing 7!)
# ==============================================================================
def generate_wave4_debias_configs(
    out_dir: Union[str, Path],
    *,
    p07_teacher_path: str = DEFAULT_P07_TEACHER,
) -> List[Dict[str, Any]]:
    """Generate the 2 clean opt-in Wave-4 debiasing/loss configs (`s8043`, `s8044`)."""
    _ensure_builtin_registries()
    out_p = Path(out_dir)
    emitted: List[Dict[str, Any]] = []

    # Opt-In Arm 1: Decoupled rf==1 Residual Adapter Head on uf2_pf d=512 (`s8043`)
    dh_d = _load_template("ranker_core/configs/experiments/m3_m4p25_kd10_g35_stab_uf2pf_d512_ep2_s2006.json")
    dh_d["tag"] = "w4_p07_dualhead_uf2pf_d512_s8043"
    dh_d["description"] = (
        "Wave-4 Opt-In Arm 1: Decoupled rf==1 Residual Adapter Head (s_rf1 = s_shared + zero_init_mlp(h), "
        "0 grad from rf==0) on uf2_pf d=512 + P07 KD + wave4_stop_terminal + wave4_input_fixes + SL_Hist_v2 + m4p25."
    )
    _set_m4p25(dh_d)
    _attach_wave4_fixes(dh_d, pop_light_drop_p=0.0)
    dh_d["model"]["custom_backbone_kwargs"]["dualhead_rf1"] = {
        "enabled": True,
        "rf1_hidden": 128,
        "rf1_drop": 0.05,
        "rf1_delta_reg": 1e-3,
        "rf1_delta_clip": 4.0,
    }
    dh_d["loss"]["distill_w"] = 1.0
    dh_d["loss"]["teacher_path"] = p07_teacher_path
    dh_d["train"]["seed"] = 8043
    emitted.append(_write_validated_cfg(dh_d, out_p))

    # Opt-In Arm 2: Cascade w_below=0.50 (rf==0 only!) + K>=2 Calibrated MC-BCE on uf2_pf d=512 (`s8044`)
    cm_d = _load_template("ranker_core/configs/experiments/m3_m4p25_kd10_g35_stab_uf2pf_d512_ep2_s2006.json")
    cm_d["tag"] = "w4_p07_cascade_mc_uf2pf_d512_s8044"
    cm_d["description"] = (
        "Wave-4 Opt-In Arm 2: Cascade w_below_rf0=0.50 (1.0 on rf==1) + K>=2 Temp-Smooth & Calibrated Multi-Label BCE "
        "(alpha_mc=0.025, mc_bce_w=0.05, 0 PosBias grad) on uf2_pf d=512 + P07 KD + wave4_stop_terminal + "
        "wave4_input_fixes + SL_Hist_v2 + m4p25."
    )
    _set_m4p25(cm_d)
    _attach_wave4_fixes(cm_d, pop_light_drop_p=0.0)
    cm_d["loss"]["primary"] = "wave4_cascade_mc"
    cm_d["loss"]["w_below"] = 1.0  # Keep stock SmoothNDCGLoss untouched on rf==1; wave4_cascade_mc enforces rf0-only 0.50!
    cm_d["loss"]["distill_w"] = 1.0
    cm_d["loss"]["teacher_path"] = p07_teacher_path
    cm_d["model"]["custom_backbone_kwargs"]["wave4_debiased_loss"] = {
        "w_below_rf0": 0.50,
        "alpha_mc": 0.025,
        "mc_bce_w": 0.05,
    }
    cm_d["train"]["seed"] = 8044
    emitted.append(_write_validated_cfg(cm_d, out_p))

    manifest_path = out_p / "wave4_debias_config_manifest.json"
    manifest_path.write_bytes((json.dumps(emitted, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return emitted


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate opt-in Wave-4 DualHeadRF1 & Cascade+MC-BCE configs.")
    ap.add_argument(
        "--out-dir",
        default=str(_THIS_FILE.parent / "generated_configs"),
        help="Output directory for generated JSON configs",
    )
    ap.add_argument("--p07-teacher", default=DEFAULT_P07_TEACHER)
    args = ap.parse_args(argv)
    res = generate_wave4_debias_configs(args.out_dir, p07_teacher_path=args.p07_teacher)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
