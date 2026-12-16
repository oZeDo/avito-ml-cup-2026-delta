#!/usr/bin/env python3
"""Generate & schema-validate the Wave-2 (`P07` + `v3_ep10` trunk + `P08`-OOF) 6-config pack.

Writes strictly into `01_solution_code/coldstart_wave4/wave4_pack\\generated_configs_w2\\`
(leaving `generated_configs/` untouched!).

Emits 6 validated configs:
  1. `w4_w2_p07_v3trunk_bt3s32_bt6q12_hstu512_proc_s6051.json` — HSTU-Joint d=512 L=8 Procrustes + v3_ep10 trunk + P07 + BT3s32 + BT6q12 + wave4_input_fixes
  2. `w4_w2_p07_v3trunk_bt3s32_bt6q12_hstu512_lupi_s6052.json` — HSTU-Joint d=512 L=8 LUPI (`zc_horizon=0.45`, `m4p50`) + v3_ep10 trunk + P07 + BT3s32 + BT6q12 + wave4_input_fixes
  3. `w4_w2_p07_bt3s32_bt6q12_tabm512_lupi_s7051.json` — TabM-PLR d=512 k=32 LUPI+MC (`s7011` clone + `cells=16000`, `grad_ckpt=false`, `chunk_k=32`, `alpha_mc=0.025`, `mc_bce_w=0.05`) + P07 + BT3s32 + BT6q12 + wave4_input_fixes
  4. `w4_w2_p07_bt3s32_bt6q12_e02a_seqar64_s8053.json` — E-02a `seqar_dense64` uf2_pf d=384 + P07 + BT3s32 + BT6q12 + wave4_input_fixes
  5. `w4_w2_nokd_bt3s32_bt6q12_uf2pf_dualhead_oof0_s8061.json` — P08 4th-paradigm `0%-KD` OOF Fold 0/2 (`uf2_pf d=512 DualHead` + BT3s32 + BT6q12 + wave4_input_fixes)
  6. `w4_w2_nokd_bt3s32_bt6q12_uf2pf_dualhead_oof1_s8062.json` — P08 4th-paradigm `0%-KD` OOF Fold 1/2 (`uf2_pf d=512 DualHead` + BT3s32 + BT6q12 + wave4_input_fixes)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List

_THIS_DIR = Path(__file__).resolve().parent
_AVITO_ROOT = _THIS_DIR.parents[1]
_RANKER_CORE_PKG = _AVITO_ROOT / "ranker_core"
for _p in (str(_AVITO_ROOT), str(_RANKER_CORE_PKG), str(_THIS_DIR.parent), str(_THIS_DIR)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import wave4_pack.wave4_fixes_and_trainval_plan as _w4_fixes  # noqa: E402, F401
import wave4_pack.wave4_debias_and_loss as _w4_debias  # noqa: E402, F401
from ranker_core.cli import _ensure_builtin_registries  # noqa: E402
from ranker_core.core.config import ExperimentConfig  # noqa: E402

try:
    from seq_tab_models.hstu.joint_bf16 import register_hstu_joint

    register_hstu_joint()
except Exception:
    pass
try:
    import seq_tab_models.tabm.tabm_plr  # noqa: F401
except Exception:
    pass

CLOUD_RUNS_DIR = "/workspace/avito/coldstart_wave4/cloud_runs"
CLOUD_LEDGER = f"{CLOUD_RUNS_DIR}/ledger.jsonl"
DEFAULT_P07_TEACHER = "/workspace/avito/coldstart_wave4/work/oof_p07_3p/teacher_p07_3p.npy"
DEFAULT_STAGE1_V3_CKPT = f"{CLOUD_RUNS_DIR}/hstu_stage1_v3_ep10/stage1_hstu512_l8.pt"
DEFAULT_BT3_192D_CKPT = "/workspace/avito/coldstart_wave4/bt3_content_beh_bridge/checkpoints/bridge_b_cloud_192d.pt"
DEFAULT_BT6_Q_CKPT = "/workspace/avito/coldstart_wave4/bt6_bridge_q/checkpoints/bridge_q_mse_mlp.pt"
DEFAULT_PROCRUSTES_Q = "/workspace/seq_tab_models/runs/procrustes_q.npz"


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing template config: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _sha16_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _apply_bt3_bt6_w4fixes(
    d: Dict[str, Any],
    *,
    bt3_ckpt: str = DEFAULT_BT3_192D_CKPT,
    bt6_ckpt: str = DEFAULT_BT6_Q_CKPT,
    preserve_modules: List[str] | None = None,
) -> None:
    m = d["model"]
    mods: List[str] = ["wave4_input_fixes"]
    for pm in (preserve_modules or []):
        if pm not in mods:
            mods.append(pm)
    for add_m in ("bt3_beh_metric", "bt6_bridge_q"):
        if add_m not in mods:
            mods.append(add_m)
    m["extra_input_modules"] = mods

    eik = dict(m.get("extra_input_kwargs") or {})
    eik["wave4_input_fixes"] = {"drop": 0.05, "hidden": 64}
    eik["bt3_beh_metric"] = {
        "ckpt_path": str(bt3_ckpt),
        "split_192d": True,
        "beh1_dim": 64,
        "hidden_proj": 0,
    }
    eik["bt6_bridge_q"] = {
        "ckpt_path": str(bt6_ckpt),
        "keep_indices": [0, 1, 2, 3, 6, 11],
        "hidden_proj": 0,
    }
    m["extra_input_kwargs"] = eik


def _set_live_fresh_mask(d: Dict[str, Any], mask_cols_p: float) -> None:
    for ef in d.get("extra_features", []):
        if ef.get("name") == "live_fresh":
            ef["mask_cols"] = [11, 12, 13, 14]
            ef["mask_cols_p"] = float(mask_cols_p)


def _apply_common_w2_settings(
    d: Dict[str, Any],
    *,
    tag: str,
    seed: int,
    description: str,
    out_dir: str = CLOUD_RUNS_DIR,
    eval_every: int = 10000,
    ckpt_every: int = 10000,
) -> None:
    d["tag"] = str(tag)
    d["description"] = str(description)
    d["paths"]["out_dir"] = str(out_dir)
    d["paths"]["ledger_path"] = f"{str(out_dir).rstrip('/')}/ledger.jsonl"
    d["pos_bias"] = {
        "anchor_m_cond": True,
        "conf_detach_h": True,
        "conf_g": True,
        "conf_reg": 0.03,
        "kind": "wave4_stop_terminal",
        "mode": 3,
    }
    d["model"]["grad_ckpt"] = False
    d["train"]["seed"] = int(seed)
    d["train"]["eval_every"] = int(eval_every)
    d["train"]["ckpt_every"] = int(ckpt_every)
    d["train"]["resume_auto"] = True
    d["train"]["fp32_head"] = True
    d["train"]["device"] = "cuda"


def generate_w2_configs(
    out_dir: Path,
    *,
    p07_teacher: str = DEFAULT_P07_TEACHER,
    stage1_v3_ckpt: str = DEFAULT_STAGE1_V3_CKPT,
    bt3_ckpt: str = DEFAULT_BT3_192D_CKPT,
    bt6_ckpt: str = DEFAULT_BT6_Q_CKPT,
    cloud_runs_dir: str = CLOUD_RUNS_DIR,
) -> List[Dict[str, Any]]:
    _ensure_builtin_registries()
    out_dir.mkdir(parents=True, exist_ok=True)

    ms_hstu_dir = _AVITO_ROOT / "seq_tab_models" / "configs" / "hstu"
    ms_tabm_dir = _AVITO_ROOT / "seq_tab_models" / "configs" / "tabm"
    w4_cfg_dir = _THIS_DIR / "generated_configs"

    tpl_s6014 = _load_json(ms_hstu_dir / "ms1_v2_hstu512_l8_proc_p06kd_s6014.json")
    tpl_s6012 = _load_json(ms_hstu_dir / "ms1_v2_hstu512_l8_lupi_p06kd_s6012.json")
    tpl_s7011 = _load_json(ms_tabm_dir / "ms1_v2_tabm512_k32_lupi_p06kd_s7011.json")
    tpl_s8051 = _load_json(w4_cfg_dir / "w4_e02a_seqar64_uf2pf_d384_s8051.json")
    tpl_s8043 = _load_json(w4_cfg_dir / "w4_p07_dualhead_uf2pf_d512_s8043.json")

    specs: List[Dict[str, Any]] = []

    # 1. HSTU-Joint d=512 L=8 Procrustes + v3_ep10 trunk + P07 + BT3s32 + BT6q12 + wave4_input_fixes
    c1 = copy.deepcopy(tpl_s6014)
    _apply_common_w2_settings(
        c1,
        tag="w4_w2_p07_v3trunk_bt3s32_bt6q12_hstu512_proc_s6051",
        seed=6051,
        description=(
            "Wave-2 HSTU-Joint d=512 L=8 Procrustes (beh1) + Stage-1 v3_ep10 trunk + P07 3-paradigm KD + "
            "BT3 split32 (192d) + BT6 Q12 + wave4_input_fixes (8d) + wave4_stop_terminal + SL_Hist_v2 + m4p25."
        ),
        out_dir=cloud_runs_dir,
    )
    c1["loss"]["distill_w"] = 1.0
    c1["loss"]["distill_t"] = 1.0
    c1["loss"]["distill_on_s"] = True
    c1["loss"]["teacher_path"] = str(p07_teacher)
    _set_live_fresh_mask(c1, 0.25)
    c1["model"]["custom_backbone_kwargs"].update(
        {
            "procrustes_q_path": DEFAULT_PROCRUSTES_Q,
            "procrustes_coord_manifolds": [0],
            "stage1_ckpt": str(stage1_v3_ckpt),
            "sl_trunc_n1": [100, 109],
            "sl_long_th": 116,
            "pop_light_drop_p": 0.0,
            "use_pop_light": False,
        }
    )
    _apply_bt3_bt6_w4fixes(c1, bt3_ckpt=bt3_ckpt, bt6_ckpt=bt6_ckpt)
    specs.append(c1)

    # 2. HSTU-Joint d=512 L=8 LUPI (s6012 clone) + v3_ep10 trunk + P07 + BT3s32 + BT6q12 + wave4_input_fixes
    c2 = copy.deepcopy(tpl_s6012)
    _apply_common_w2_settings(
        c2,
        tag="w4_w2_p07_v3trunk_bt3s32_bt6q12_hstu512_lupi_s6052",
        seed=6052,
        description=(
            "Wave-2 HSTU-Joint d=512 L=8 Asymmetric LUPI (s6012 clone: zc_horizon=0.45 + m4p50, grad_mask_rf0=False) + "
            "Stage-1 v3_ep10 trunk + Procrustes(beh1) + P07 3-paradigm KD + BT3 split32 + BT6 Q12 + "
            "wave4_input_fixes (8d) + wave4_stop_terminal + SL_Hist_v2."
        ),
        out_dir=cloud_runs_dir,
    )
    c2["causal"]["prv_drop"] = 0.45
    c2["causal"]["prv_drop_mode"] = "zc_horizon"
    c2["causal"]["grad_mask_rf0"] = False
    _set_live_fresh_mask(c2, 0.50)
    c2["loss"]["distill_w"] = 1.0
    c2["loss"]["distill_t"] = 1.0
    c2["loss"]["distill_on_s"] = True
    c2["loss"]["teacher_path"] = str(p07_teacher)
    c2["model"]["custom_backbone_kwargs"].update(
        {
            "procrustes_q_path": DEFAULT_PROCRUSTES_Q,
            "procrustes_coord_manifolds": [0],
            "stage1_ckpt": str(stage1_v3_ckpt),
            "sl_trunc_n1": [100, 109],
            "sl_long_th": 116,
            "pop_light_drop_p": 0.0,
            "use_pop_light": False,
        }
    )
    _apply_bt3_bt6_w4fixes(c2, bt3_ckpt=bt3_ckpt, bt6_ckpt=bt6_ckpt)
    specs.append(c2)

    # 3. TabM-PLR d=512 k=32 LUPI+MC (s7011 clone + cells=16000 + grad_ckpt=False + chunk_k=32) + P07 + BT3s32 + BT6q12
    c3 = copy.deepcopy(tpl_s7011)
    _apply_common_w2_settings(
        c3,
        tag="w4_w2_p07_bt3s32_bt6q12_tabm512_lupi_s7051",
        seed=7051,
        description=(
            "Wave-2 TabM-PLR d_tabm=512 k=32 LUPI+MC (s7011 clone: zc_horizon=0.45 + m4p50 + Procrustes(beh1) + "
            "sync_masks + v2_signals + cd R-Drop 0.30 + alpha_mc=0.025/mc_bce_w=0.05; fast cells=16000 grad_ckpt=False "
            "chunk_k=32) + P07 3-paradigm KD + BT3 split32 + BT6 Q12 + wave4_input_fixes + wave4_stop_terminal + SL_Hist_v2."
        ),
        out_dir=cloud_runs_dir,
    )
    c3["data"]["cells"] = 16000
    c3["causal"]["prv_drop"] = 0.45
    c3["causal"]["prv_drop_mode"] = "zc_horizon"
    c3["causal"]["grad_mask_rf0"] = False
    _set_live_fresh_mask(c3, 0.50)
    c3["loss"]["distill_w"] = 1.0
    c3["loss"]["distill_t"] = 1.0
    c3["loss"]["distill_on_s"] = True
    c3["loss"]["teacher_path"] = str(p07_teacher)
    c3["model"]["custom_backbone_kwargs"].update(
        {
            "chunk_k": 32,
            "alpha_mc": 0.025,
            "mc_bce_w": 0.05,
            "sl_trunc_n1": [100, 109],
            "sl_long_th": 116,
            "pop_light_drop_p": 0.0,
            "use_pop_light": False,
        }
    )
    _apply_bt3_bt6_w4fixes(c3, bt3_ckpt=bt3_ckpt, bt6_ckpt=bt6_ckpt)
    specs.append(c3)

    # 4. E-02a seqar_dense64 uf2_pf d=384 + P07 + BT3s32 + BT6q12 + wave4_input_fixes
    c4 = copy.deepcopy(tpl_s8051)
    _apply_common_w2_settings(
        c4,
        tag="w4_w2_p07_bt3s32_bt6q12_e02a_seqar64_s8053",
        seed=8053,
        description=(
            "Wave-2 E-02a seqar_dense64_v1 (64d feed-level trajectory) uf2_pf d=384 + P07 3-paradigm KD + "
            "BT3 split32 + BT6 Q12 + wave4_input_fixes (8d) + wave4_stop_terminal + SL_Hist_v2 + m4p25."
        ),
        out_dir=cloud_runs_dir,
    )
    c4["loss"]["distill_w"] = 1.0
    c4["loss"]["distill_t"] = 1.0
    c4["loss"]["distill_on_s"] = True
    c4["loss"]["teacher_path"] = str(p07_teacher)
    _apply_bt3_bt6_w4fixes(c4, bt3_ckpt=bt3_ckpt, bt6_ckpt=bt6_ckpt, preserve_modules=["seqar_dense64_v1"])
    specs.append(c4)

    # 5 & 6. P08 4th-Paradigm 0%-KD Disjoint 2-Fold OOF Pair (uf2_pf d=512 DualHead + BT3s32 + BT6q12)
    for fold_idx, seed_val in ((0, 8061), (1, 8062)):
        co = copy.deepcopy(tpl_s8043)
        _apply_common_w2_settings(
            co,
            tag=f"w4_w2_nokd_bt3s32_bt6q12_uf2pf_dualhead_oof{fold_idx}_s{seed_val}",
            seed=seed_val,
            description=(
                f"Wave-2 P08 4th-Paradigm 0%-KD OOF Fold {fold_idx}/2: ranker_core uf2_pf d=512 + DualHeadRF1 "
                f"(rf==1 decoupled residual adapter) + BT3 split32 + BT6 Q12 + wave4_input_fixes (8d) + "
                f"wave4_stop_terminal + SL_Hist_v2 + m4p25 (strict user_fold={fold_idx}/2, distill_w=0.0)."
            ),
            out_dir=cloud_runs_dir,
        )
        co["data"]["user_fold"] = f"{fold_idx}/2"
        co["loss"]["distill_w"] = 0.0
        co["loss"]["teacher_path"] = ""
        _apply_bt3_bt6_w4fixes(co, bt3_ckpt=bt3_ckpt, bt6_ckpt=bt6_ckpt)
        specs.append(co)

    manifest: List[Dict[str, Any]] = []
    for cfg_d in specs:
        # Strict schema validation via ExperimentConfig
        cfg_obj = ExperimentConfig.from_dict(cfg_d)
        dst = out_dir / f"{cfg_obj.tag}.json"
        raw_text = json.dumps(cfg_d, indent=2, sort_keys=True) + "\n"
        raw_bytes = raw_text.encode("utf-8")
        dst.write_bytes(raw_bytes)
        manifest.append(
            {
                "tag": cfg_obj.tag,
                "path": str(dst),
                "arch": cfg_obj.model.arch,
                "d": int(cfg_obj.model.d),
                "grad_ckpt": bool(cfg_obj.model.grad_ckpt),
                "cells": int(cfg_obj.data.cells),
                "user_fold": str(cfg_obj.data.user_fold),
                "prv_drop": float(cfg_obj.causal.prv_drop),
                "prv_drop_mode": str(cfg_obj.causal.prv_drop_mode),
                "distill_w": float(cfg_obj.loss.distill_w),
                "teacher_path": str(cfg_obj.loss.teacher_path),
                "extra_input_modules": list(cfg_obj.model.extra_input_modules),
                "stage1_ckpt": str((cfg_obj.model.custom_backbone_kwargs or {}).get("stage1_ckpt", "")),
                "config_hash": cfg_obj.config_hash(),
                "sha16": _sha16_bytes(raw_bytes),
            }
        )

    mf_path = out_dir / "wave2_config_manifest.json"
    mf_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Wave-2 P07 + P08-OOF validated configs.")
    ap.add_argument("--out-dir", type=Path, default=_THIS_DIR / "generated_configs_w2")
    ap.add_argument("--p07-teacher", type=str, default=DEFAULT_P07_TEACHER)
    ap.add_argument("--stage1-v3-ckpt", type=str, default=DEFAULT_STAGE1_V3_CKPT)
    ap.add_argument("--bt3-ckpt", type=str, default=DEFAULT_BT3_192D_CKPT)
    ap.add_argument("--bt6-ckpt", type=str, default=DEFAULT_BT6_Q_CKPT)
    ap.add_argument("--cloud-runs-dir", type=str, default=CLOUD_RUNS_DIR)
    args = ap.parse_args()

    mf = generate_w2_configs(
        args.out_dir,
        p07_teacher=args.p07_teacher,
        stage1_v3_ckpt=args.stage1_v3_ckpt,
        bt3_ckpt=args.bt3_ckpt,
        bt6_ckpt=args.bt6_ckpt,
        cloud_runs_dir=args.cloud_runs_dir,
    )
    print(json.dumps(mf, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
