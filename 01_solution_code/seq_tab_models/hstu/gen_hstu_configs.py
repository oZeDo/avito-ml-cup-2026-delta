#!/usr/bin/env python3
"""anti-leakage invariant Base+Delta Config Generator for Moonshot #1 (4-GPU Stage-2 HSTU-Joint Matrix).

Generates and validates all 4 Stage-2 ``HSTU-Joint d=512 L=8`` configs from
``HSTU-Joint architecture spec`` §3.3-§3.4 + ````/````/```` guardrails:
  - GPU 0: ``ms1_hstu512_l8_p06kd_s6001.json``       (P06-CLEAN v3 KD, STD, seed 6001)
  - GPU 1: ``ms1_hstu512_l8_nokd_s6002.json``        (0% No-KD max orthogonality, STD, seed 6002)
  - GPU 2: ``ms1_hstu512_l8_i02v2_p06kd_s6003.json`` (P06-CLEAN v3 KD, I-02v2, seed 6003)
  - GPU 3: ``ms1_hstu512_l8_p06kd_s6004.json``       (P06-CLEAN v3 KD, STD, seed 6004 — paired seed 2)
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

try:
    from .joint_bf16 import (
        HSTU_NEW_BLOCKS,
        HSTU_V2_NEW_BLOCKS,
        ensure_ranker_core_on_path,
        register_hstu_joint,
    )
except ImportError:
    _hstu_dir = Path(__file__).resolve().parent
    _mroot = _hstu_dir.parent
    for _p in (str(_mroot.parent), str(_mroot)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from seq_tab_models.hstu.joint_bf16 import (
        HSTU_NEW_BLOCKS,
        HSTU_V2_NEW_BLOCKS,
        ensure_ranker_core_on_path,
        register_hstu_joint,
    )

ensure_ranker_core_on_path()
register_hstu_joint()

from ranker_core.core.config import ExperimentConfig
from ranker_core.core.types import CAUS_206, CAUS_DROP_DEFAULT, PRV_DROP_COLS_DEFAULT


DEFAULT_TEACHER_P06_V3 = "/workspace/avito/work/oof_p06_clean_v3/teacher_p06_clean_v3.npy"
DEFAULT_TEACHER_P08_4P = "/workspace/avito/coldstart_wave4/work/oof_p08/teacher_p08_4p.npy"
DEFAULT_PROCRUSTES_Q = "/workspace/seq_tab_models/runs/procrustes_q.npz"

HORIZON_CENSOR_V2_KWARGS: Dict[str, Any] = {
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


def build_base_hstu_config_dict(
    *,
    avito_root: str = "/workspace/avito",
    moonshot_out_dir: str = "/workspace/seq_tab_models/runs/hstu",
    beh1_dir: str = "/dev/shm/cache_beh64_v2",
    beh2_dir: str = "/dev/shm/cache_beh_sppmi_w8_128d",
    epochs: float = 2.0,
) -> Dict[str, Any]:
    """Return canonical anti-leakage invariant base dict for Stage-2 HSTU-Joint (d=512, h=16, L=8)."""
    av = avito_root.rstrip("/")
    work = f"{av}/work"
    return {
        "tag": "ms1_hstu512_l8_base",
        "description": "Moonshot #1 Base: Pretrained HSTU-Joint d=512 L=8 (BF16 SDPA, I-14, W3-STAB, m4p25).",
        "paths": {
            "cache_dir": f"{av}/cache",
            "raw_dir": f"{av}/raw",
            "causal_root": f"{av}/cache_causal",
            "regime_roots": {
                "G": f"{av}/d8s4fix/roots/root_G/val",
                "L": f"{av}/d8s4fix/roots/root_L/val",
                "P": f"{av}/d8s4fix/roots/root_P/val",
                "PrealOLD": f"{av}/d8s4fix/roots/root_Preal/val",
                "test": f"{av}/d8s4fix/roots/root_G/test",
                "train": f"{av}/d8s4fix/roots/root_G/train_lag5",
            },
            "work_dir": work,
            "out_dir": moonshot_out_dir,
            "sample_sub_path": f"{av}/raw/sample_submission.parquet",
            "ideas_dir": f"{av}/ranker_core/ideas",
            "ledger_path": f"{moonshot_out_dir}/ledger.jsonl",
        },
        "data": {
            "feed_set": "full",
            "feeds_all": True,
            "max_feeds": 0,
            "hist_max": 256,
            "cells": 20000,
            "max_b": 256,
            "workers": 4,
            "np_batch": False,
            "user_fold": "",
            "lags": ["5"],
            "sub_p": 0.0,
            "sub_mode": 2,
            "sub_exp": 0.7,
            "sub_min": 60,
        },
        "causal": {
            "enabled": True,
            "blocks": list(CAUS_206) + ["prehist"],
            "expected_caus_dim": 218,
            "symcand_mode": "rf1fix",
            "drop_cols": sorted(CAUS_DROP_DEFAULT),
            "prv_drop": 0.0,
            "prv_drop_mode": "row",
            "prv_drop_cols": list(PRV_DROP_COLS_DEFAULT),
            "bd_always": "auto15",
            "bd_p": 0.10,
            "bd_blocks": ["f5r", "f5v2"],
            "crank": True,
            "cbins": 8,
            "cdeep": True,
            "chead": True,
            "grad_mask_rf0": False,
        },
        "beh_manifolds": [
            {
                "name": "beh1",
                "dir_path": beh1_dir,
                "dim": 64,
                "required_gamma": 1.5,
                "use_gpu_store": False,
                "use_fast_lut": True,
                "allow_slow_lut": False,
                "fc_center": True,
                "same_cat_only": False,
                "drop_row": 0.30,
                "drop_feed": 0.10,
                "drop_indep": 0.05,
            },
            {
                "name": "beh2",
                "dir_path": beh2_dir,
                "dim": 128,
                "required_gamma": None,
                "use_gpu_store": False,
                "use_fast_lut": True,
                "allow_slow_lut": False,
                "fc_center": True,
                "same_cat_only": False,
                "drop_row": 0.30,
                "drop_feed": 0.10,
                "drop_indep": 0.05,
            },
        ],
        "extra_features": [
            {
                "name": "live_fresh",
                "dir_path": f"{work}/live_fresh_f13_v1",
                "prefix": "live_fresh",
                "drop_feed": 0.15,
                "mask_cols": [11, 12, 13, 14],
                "mask_cols_p": 0.25,
                "regime_paths": {
                    "G": f"{work}/live_fresh_f13_v1/val_G.npy",
                    "L": f"{work}/live_fresh_f13_v1/val_G.npy",
                    "P": f"{work}/live_fresh_f13_v1/val_P.npy",
                    "PrealGAP": f"{work}/live_fresh_f13_v1/val_PrealOLD.npy",
                    "PrealOLD": f"{work}/live_fresh_f13_v1/val_PrealOLD.npy",
                    "test": f"{work}/live_fresh_f13_v1/test.npy",
                    "train": f"{work}/live_fresh_f13_v1/train.npy",
                },
            },
            {
                "name": "hybrid_i2v",
                "dir_path": f"{work}/hybrid_i2v_128d_v1",
                "prefix": "hybrid_i2v",
                "drop_feed": 0.10,
                "regime_paths": {
                    "G": f"{work}/hybrid_i2v_128d_v1/val_G.npy",
                    "L": f"{work}/hybrid_i2v_128d_v1/val_L.npy",
                    "P": f"{work}/hybrid_i2v_128d_v1/val_P.npy",
                    "PrealGAP": f"{work}/hybrid_i2v_128d_v1/val_PrealOLD.npy",
                    "PrealOLD": f"{work}/hybrid_i2v_128d_v1/val_PrealOLD.npy",
                    "test": f"{work}/hybrid_i2v_128d_v1/test.npy",
                    "train": f"{work}/hybrid_i2v_128d_v1/train.npy",
                },
            },
            {
                "name": "semantic_ease",
                "dir_path": f"{work}/semantic_ease_cf_v1",
                "prefix": "semantic_ease",
                "drop_feed": 0.10,
                "regime_paths": {
                    "G": f"{work}/semantic_ease_cf_v1/val_G.npy",
                    "L": f"{work}/semantic_ease_cf_v1/val_L.npy",
                    "P": f"{work}/semantic_ease_cf_v1/val_P.npy",
                    "PrealGAP": f"{work}/semantic_ease_cf_v1/val_PrealOLD.npy",
                    "PrealOLD": f"{work}/semantic_ease_cf_v1/val_PrealOLD.npy",
                    "test": f"{work}/semantic_ease_cf_v1/test.npy",
                    "train": f"{work}/semantic_ease_cf_v1/train.npy",
                },
            },
            {
                "name": "extra_v4",
                "dir_path": f"{work}/extra_v4_unlocks_v2_clean",
                "prefix": "extra_v4",
                "drop_feed": 0.10,
                "mask_cols": [],
                "regime_paths": {
                    "G": f"{work}/extra_v4_unlocks_v2_clean/val_G.npy",
                    "L": f"{work}/extra_v4_unlocks_v2_clean/val_L.npy",
                    "P": f"{work}/extra_v4_unlocks_v2_clean/val_P.npy",
                    "PrealGAP": f"{work}/extra_v4_unlocks_v2_clean/val_PrealOLD.npy",
                    "PrealOLD": f"{work}/extra_v4_unlocks_v2_clean/val_PrealOLD.npy",
                    "test": f"{work}/extra_v4_unlocks_v2_clean/test.npy",
                    "train": f"{work}/extra_v4_unlocks_v2_clean/train.npy",
                },
            },
            {
                "name": "seqar_full",
                "dir_path": f"{work}/seqar_full_v1",
                "prefix": "seqar_full",
                "drop_feed": 0.10,
                "regime_paths": {
                    "G": f"{work}/seqar_full_v1/val_G.npy",
                    "L": f"{work}/seqar_full_v1/val_L.npy",
                    "P": f"{work}/seqar_full_v1/val_P.npy",
                    "PrealGAP": f"{work}/seqar_full_v1/val_PrealOLD.npy",
                    "PrealOLD": f"{work}/seqar_full_v1/val_PrealOLD.npy",
                    "test": f"{work}/seqar_full_v1/test.npy",
                    "train": f"{work}/seqar_full_v1/train.npy",
                },
            },
            {
                "name": "rf_split",
                "dir_path": f"{work}/rf_split_full_d5",
                "prefix": "rf_split",
                "drop_feed": 0.05,
                "regime_paths": {
                    "G": f"{work}/rf_split_full_d5/rf_split_val_G.npy",
                    "L": f"{work}/rf_split_full_d5/rf_split_val_L.npy",
                    "P": f"{work}/rf_split_full_d5/rf_split_val_P.npy",
                    "PrealGAP": f"{work}/rf_split_full_d5/rf_split_val_PrealOLD.npy",
                    "PrealOLD": f"{work}/rf_split_full_d5/rf_split_val_PrealOLD.npy",
                    "test": f"{work}/rf_split_full_d5/rf_split_test.npy",
                    "train": f"{work}/rf_split_full_d5/train_lag5/rf_split.npy",
                },
            },
            {
                "name": "exact_i2i",
                "dir_path": f"{av}/repr_exact_i2i_v3",
                "prefix": "exact_i2i",
                "drop_feed": 0.05,
                "regime_paths": {
                    "G": f"{av}/repr_exact_i2i_v3/exact_i2i_val_G.npy",
                    "L": f"{av}/repr_exact_i2i_v3/exact_i2i_val_G.npy",
                    "P": f"{av}/repr_exact_i2i_v3/exact_i2i_val_P.npy",
                    "PrealGAP": f"{av}/repr_exact_i2i_v3/exact_i2i_val_P.npy",
                    "PrealOLD": f"{av}/repr_exact_i2i_v3/exact_i2i_val_P.npy",
                    "test": f"{av}/repr_exact_i2i_v3/exact_i2i_test.npy",
                    "train": f"{av}/repr_exact_i2i_v3/train_lag5/exact_i2i.npy",
                },
            },
        ],
        "model": {
            "arch": "hstu_joint",
            "family": "w7_ml",
            "d": 512,
            "heads": 16,
            "hist_layers": 0,
            "cand_layers": 8,
            "drop": 0.10,
            "simx": True,
            "feat2": True,
            "ta": True,
            "ta2": 128,
            "ta2k": 1,
            "ta2nl": True,
            "ta2f": False,
            "dcn": False,
            "dcn_out_ln": False,
            "norm": False,
            "rtok": 1,
            "auxp": False,
            "aux_layer": 0,
            "aux_x": False,
            "rep": 2,
            "cgeo": 3,
            "trace": 0,
            "query_gate": True,
            "tabr16": True,
            "tabr_k": 16,
            "ctx_comp": True,
            "beh_impute": True,
            "pairformer_2d": False,
            "pairformer_v2": False,
            "pf_ch_dim": 16,
            "pf_cc_dim": 16,
            "grad_ckpt": False,
            "extra_input_modules": [],
            "extra_input_kwargs": {},
            "custom_backbone_kwargs": {
                "c_hw_ln": True,
                "use_xray": False,
                "use_f_sent": False,
                "use_rms": True,
                "use_bf16_sdpa": True,
                "i14_mode": "miss_only",
            },
        },
        "pos_bias": {
            "kind": "hybrid_v15",
            "mode": 3,
            "conf_g": True,
            "conf_detach_h": True,
            "conf_reg": 0.03,
            "anchor_m_cond": True,
        },
        "loss": {
            "primary": "idcg_ce",
            "idcg_norm": 1.133,
            "w_below": 1.0,
            "wl": 1.0,
            "lam": 1.5,
            "ndcg_loss": "l2top",
            "ndcg_gamma": 1.0,
            "ndcg_rank_mode": "s",
            "aux": 2.0,
            "aux_mask": True,
            "aux_end": 0.2,
            "distill_w": 0.0,
            "distill_t": 1.0,
            "teacher_path": "",
            "distill_on_s": True,
            "rf_w": 2.5,
            "recency_alpha": 0.08,
            "feedw": True,
            "z_loss_w": 1e-4,
        },
        "optim": {
            "kind": "muon_wsd",
            "lr": 0.00070,
            "lr_trunk": 0.00035,
            "wd": 0.02,
            "warm": 600,
            "sched": "wsd",
            "wsd_cd_frac": 0.38,
            "wsd_floor": 0.01,
            "allow_long_wsd": False,
            "muon_mom": 0.95,
            "new_blocks": list(HSTU_NEW_BLOCKS),
            "freeze_steps": 400,
            "grad_clip": 1.0,
        },
        "train": {
            "epochs": float(epochs),
            "stop_step": 0,
            "seed": 6001,
            "ema": 0.999,
            "eval_every": 4000,
            "ckpt_every": 4000,
            "resume_auto": True,
            "fp32_head": True,
            "allow_bf16_head": False,
            "vram_frac": 0.92,
            "device": "cuda",
            "init_tag": "",
            "init_ckpt": "",
            "max_collapse_u": 150.0,
            "min_collapse_step": 4000,
            "allow_cross_fold_init": False,
        },
        "eval": {
            "regimes": ["L", "G", "P", "PrealOLD", "PrealGAP"],
            "eval_test": True,
            "export_s1": False,
            "cells": 10000,
            "max_b": 192,
        },
        "gate": {
            "gate_regime": "G",
            "private_regimes": ["PrealOLD", "PrealGAP", "P"],
            "min_A_se": 2.0,
            "min_plus_se": 1.0,
            "require_both_days_pos": True,
            "max_member_g_drop_u": 20.0,
            "max_psi": 0.002,
        },
        "ideas": [],
    }


def generate_hstu_configs(
    out_dir: Path,
    *,
    teacher_path: str = DEFAULT_TEACHER_P06_V3,
    avito_root: str = "/workspace/avito",
    moonshot_out_dir: str = "/workspace/seq_tab_models/runs/hstu",
    epochs: float = 2.0,
) -> List[Path]:
    """Generate and strictly validate all 4 Stage-2 HSTU-Joint matrix configs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = ExperimentConfig.from_dict(
        build_base_hstu_config_dict(
            avito_root=avito_root,
            moonshot_out_dir=moonshot_out_dir,
            epochs=epochs,
        )
    )

    deltas: List[Dict[str, Any]] = [
        {
            "tag": "ms1_hstu512_l8_p06kd_s6001",
            "description": "GPU0: Pretrained HSTU-Joint d=512 L=8 + P06-CLEAN v3 KD (1.0/1.0) + STD + W3-STAB + m4p25 (seed 6001).",
            "loss.distill_w": 1.0,
            "loss.distill_t": 1.0,
            "loss.teacher_path": teacher_path,
            "train.seed": 6001,
        },
        {
            "tag": "ms1_hstu512_l8_nokd_s6002",
            "description": "GPU1: Pretrained HSTU-Joint d=512 L=8 + 0% No-KD (max orthogonality) + STD + W3-STAB + m4p25 (seed 6002).",
            "loss.distill_w": 0.0,
            "loss.teacher_path": "",
            "train.seed": 6002,
        },
        {
            "tag": "ms1_hstu512_l8_i02v2_p06kd_s6003",
            "description": "GPU2: Pretrained HSTU-Joint d=512 L=8 + P06-CLEAN v3 KD (1.0/1.0) + I-02v2 (horizon_censor_v2) + W3-STAB + m4p25 (seed 6003).",
            "loss.distill_w": 1.0,
            "loss.distill_t": 1.0,
            "loss.teacher_path": teacher_path,
            "ideas": ["horizon_censor_v2"],
            "model.extra_input_modules": ["horizon_censor_v2"],
            "model.extra_input_kwargs": {"horizon_censor_v2": copy.deepcopy(HORIZON_CENSOR_V2_KWARGS)},
            "train.seed": 6003,
        },
        {
            "tag": "ms1_hstu512_l8_p06kd_s6004",
            "description": "GPU3: Pretrained HSTU-Joint d=512 L=8 + P06-CLEAN v3 KD (1.0/1.0) + STD + W3-STAB + m4p25 (paired seed 6004).",
            "loss.distill_w": 1.0,
            "loss.distill_t": 1.0,
            "loss.teacher_path": teacher_path,
            "train.seed": 6004,
        },
    ]

    written: List[Path] = []
    for delta in deltas:
        cfg = base_cfg.with_overrides(delta)
        # Hard guard assertions
        assert cfg.model.arch == "hstu_joint"
        assert cfg.model.norm is False
        assert cfg.model.custom_backbone_kwargs.get("use_xray") is False
        assert cfg.model.custom_backbone_kwargs.get("use_f_sent") is False
        assert cfg.model.custom_backbone_kwargs.get("c_hw_ln") is True
        assert cfg.data.max_b == 256
        assert cfg.train.fp32_head is True
        assert cfg.loss.z_loss_w == 1e-4
        assert "horizon_censor_v3" not in cfg.model.extra_input_modules
        lf = [ef for ef in cfg.extra_features if ef.name == "live_fresh"][0]
        assert tuple(lf.mask_cols) == (11, 12, 13, 14) and abs(lf.mask_cols_p - 0.25) < 1e-9

        dst = out_dir / f"{cfg.tag}.json"
        cfg.to_json(dst)
        written.append(dst)
    return written


def generate_hstu_v2_configs(
    out_dir: Path,
    *,
    teacher_path: str = DEFAULT_TEACHER_P06_V3,
    procrustes_q_path: str = DEFAULT_PROCRUSTES_Q,
    avito_root: str = "/workspace/avito",
    moonshot_out_dir: str = "/workspace/seq_tab_models/runs/hstu",
    epochs: float = 2.0,
) -> List[Path]:
    """Generate and strictly validate all 4 Wave-2 HSTU-Joint configs.

    Wave-2 upgrades (leaving all 4 Wave-1 configs 100% untouched):
      - ``split_qkv=True`` (independent [512, 512] Q/K/V Muon Newton-Schulz orthogonalization,
        1-to-1 compatible with Ep-4 ``stage1_hstu512_l8.pt`` via fused->split loader).
      - ``optim.grad_clip=5.0`` (spike-only guard preserving ``B / b_ref`` weighting).
      - ``s6011``: P06-CLEAN v3 KD control (pure O(d)-invariant).
      - ``s6012``: Asymmetric LUPI Private-Censored Student (full P06-CLEAN v3 teacher ->
        ``zc_horizon(0.45) + grad_mask_rf0 + live_fresh m4p50`` targeting 70% Private LB).
      - ``s6013``: I-02v2 (``horizon_censor_v2``) + P06-CLEAN v3 KD.
      - ``s6014``: Procrustes ``beh1``-only (64d, 4/4 PASSED med 0.884-0.928) aligned coordinate
        bridges + P06-CLEAN v3 KD (keeping drifted ``beh2`` 128d 100% O(d)-invariant!).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dict = build_base_hstu_config_dict(
        avito_root=avito_root,
        moonshot_out_dir=moonshot_out_dir,
        epochs=epochs,
    )
    base_dict["model"]["custom_backbone_kwargs"]["split_qkv"] = True
    base_dict["optim"]["grad_clip"] = 5.0
    base_dict["optim"]["new_blocks"] = list(HSTU_V2_NEW_BLOCKS)
    base_dict["eval"]["cells"] = 32000
    base_dict["eval"]["max_b"] = 512
    base_cfg = ExperimentConfig.from_dict(base_dict)

    def _with_live_fresh_p(p_mask: float) -> List[Dict[str, Any]]:
        efs = copy.deepcopy(base_dict["extra_features"])
        for ef in efs:
            if ef["name"] == "live_fresh":
                ef["mask_cols_p"] = float(p_mask)
        return efs

    proc_cbk = copy.deepcopy(base_dict["model"]["custom_backbone_kwargs"])
    proc_cbk["procrustes_q_path"] = str(procrustes_q_path)
    proc_cbk["procrustes_coord_manifolds"] = [0]  # beh1 (64d, 4/4 PASSED) ONLY; beh2 stays O(d)-inv!

    deltas: List[Dict[str, Any]] = [
        {
            "tag": "ms1_v2_hstu512_l8_p06kd_s6011",
            "description": "Wave-2 GPU0: HSTU-Joint v2 (split_qkv, gc=5.0) + P06-CLEAN v3 KD (1.0/1.0) + m4p25 (seed 6011).",
            "loss.distill_w": 1.0,
            "loss.distill_t": 1.0,
            "loss.teacher_path": teacher_path,
            "train.seed": 6011,
        },
        {
            "tag": "ms1_v2_hstu512_l8_lupi_p06kd_s6012",
            "description": "Wave-2 GPU1: HSTU-Joint v2 Asymmetric LUPI (full P06-CLEAN v3 teacher -> zc_horizon 0.45 + m4p50, grad_mask_rf0=False, split_qkv, gc=5.0, seed 6012).",
            "loss.distill_w": 1.0,
            "loss.distill_t": 1.0,
            "loss.teacher_path": teacher_path,
            "causal.prv_drop": 0.45,
            "causal.prv_drop_mode": "zc_horizon",
            "causal.grad_mask_rf0": False,
            "extra_features": _with_live_fresh_p(0.50),
            "train.seed": 6012,
        },
        {
            "tag": "ms1_v2_hstu512_l8_i02v2_p06kd_s6013",
            "description": "Wave-2 GPU2: HSTU-Joint v2 (split_qkv, gc=5.0) + I-02v2 (horizon_censor_v2) + P06-CLEAN v3 KD (1.0/1.0) + m4p25 (seed 6013).",
            "loss.distill_w": 1.0,
            "loss.distill_t": 1.0,
            "loss.teacher_path": teacher_path,
            "ideas": ["horizon_censor_v2"],
            "model.extra_input_modules": ["horizon_censor_v2"],
            "model.extra_input_kwargs": {"horizon_censor_v2": copy.deepcopy(HORIZON_CENSOR_V2_KWARGS)},
            "train.seed": 6013,
        },
        {
            "tag": "ms1_v2_hstu512_l8_proc_p06kd_s6014",
            "description": "Wave-2 GPU3: HSTU-Joint v2 Procrustes (beh1-only 64d coord bridges, beh2 O(d)-inv, split_qkv, gc=5.0) + P06-CLEAN v3 KD (1.0/1.0) + m4p25 (seed 6014).",
            "loss.distill_w": 1.0,
            "loss.distill_t": 1.0,
            "loss.teacher_path": teacher_path,
            "model.custom_backbone_kwargs": proc_cbk,
            "train.seed": 6014,
        },
        {
            "tag": "ms1_v2_hstu512_l8_nokd_f0_s6021",
            "description": "Wave-2 OOF Fold 0/2: HSTU-Joint v2 (split_qkv, gc=5.0) + 0% No-KD for S15_V4_CLEAN [D15] stacking (seed 6021).",
            "data.user_fold": "0/2",
            "loss.distill_w": 0.0,
            "loss.teacher_path": "",
            "train.seed": 6021,
        },
        {
            "tag": "ms1_v2_hstu512_l8_nokd_f1_s6022",
            "description": "Wave-2 OOF Fold 1/2: HSTU-Joint v2 (split_qkv, gc=5.0) + 0% No-KD for S15_V4_CLEAN [D15] stacking (seed 6022).",
            "data.user_fold": "1/2",
            "loss.distill_w": 0.0,
            "loss.teacher_path": "",
            "train.seed": 6022,
        },
    ]

    written: List[Path] = []
    for delta in deltas:
        cfg = base_cfg.with_overrides(delta)
        assert cfg.model.arch == "hstu_joint"
        assert cfg.model.norm is False
        assert cfg.model.custom_backbone_kwargs.get("split_qkv") is True
        assert cfg.model.custom_backbone_kwargs.get("use_xray") is False
        assert cfg.model.custom_backbone_kwargs.get("use_f_sent") is False
        assert cfg.model.custom_backbone_kwargs.get("c_hw_ln") is True
        assert cfg.data.max_b == 256
        assert cfg.train.fp32_head is True
        assert cfg.loss.z_loss_w == 1e-4
        assert cfg.optim.grad_clip == 5.0
        assert cfg.eval.cells == 32000 and cfg.eval.max_b == 512
        assert "horizon_censor_v3" not in cfg.model.extra_input_modules
        lf = [ef for ef in cfg.extra_features if ef.name == "live_fresh"][0]
        exp_p = 0.50 if "lupi" in cfg.tag else 0.25
        assert tuple(lf.mask_cols) == (11, 12, 13, 14) and abs(lf.mask_cols_p - exp_p) < 1e-9

        dst = out_dir / f"{cfg.tag}.json"
        cfg.to_json(dst)
        written.append(dst)
    return written


def generate_hstu_v3_oof_configs(
    out_dir: Path,
    *,
    procrustes_q_path: str = DEFAULT_PROCRUSTES_Q,
    avito_root: str = "/workspace/avito",
    moonshot_out_dir: str = "/workspace/seq_tab_models/runs/hstu",
    epochs: float = 2.0,
) -> List[Path]:
    """Generate the 2 Wave-3 MS-3 HSTU-Joint v2 Procrustes beh1 0%-KD OOF configs.

    Leaves all Wave-1 (4) and Wave-2 (6) configs 100% untouched.
    Bakes native ``cells=20000``, ``split_qkv=True``, ``beh1``-only Procrustes
    (``procrustes_coord_manifolds=[0]``, ``beh2`` stays O(d)-invariant), ``0%-KD``,
    ``grad_clip=5.0``, and ``eval_every=8000 / ckpt_every=8000`` directly into the JSON
    so ``--mode train`` and ``--mode export-oof`` share identical ``config_hash`` with zero overrides.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dict = build_base_hstu_config_dict(
        avito_root=avito_root,
        moonshot_out_dir=moonshot_out_dir,
        epochs=epochs,
    )
    base_dict["model"]["custom_backbone_kwargs"]["split_qkv"] = True
    base_dict["model"]["custom_backbone_kwargs"]["procrustes_q_path"] = str(procrustes_q_path)
    base_dict["model"]["custom_backbone_kwargs"]["procrustes_coord_manifolds"] = [0]
    base_dict["optim"]["grad_clip"] = 5.0
    base_dict["optim"]["new_blocks"] = list(HSTU_V2_NEW_BLOCKS)
    base_dict["eval"]["cells"] = 32000
    base_dict["eval"]["max_b"] = 512
    base_dict["train"]["eval_every"] = 8000
    base_dict["train"]["ckpt_every"] = 8000
    base_cfg = ExperimentConfig.from_dict(base_dict)

    deltas: List[Dict[str, Any]] = [
        {
            "tag": "ms1_v2_hstu512_l8_oof0_s6021",
            "description": "Wave-3 MS-3 GPU0 OOF Fold 0/2: HSTU-Joint v2 (split_qkv, beh1 Procrustes, native cells=20000, eval_every=8000, gc=5.0) + 0% No-KD for S15_V4_CLEAN [D15 v3] stacking (seed 6021).",
            "data.user_fold": "0/2",
            "loss.distill_w": 0.0,
            "loss.teacher_path": "",
            "train.seed": 6021,
        },
        {
            "tag": "ms1_v2_hstu512_l8_oof1_s6022",
            "description": "Wave-3 MS-3 GPU1 OOF Fold 1/2: HSTU-Joint v2 (split_qkv, beh1 Procrustes, native cells=20000, eval_every=8000, gc=5.0) + 0% No-KD for S15_V4_CLEAN [D15 v3] stacking (seed 6022).",
            "data.user_fold": "1/2",
            "loss.distill_w": 0.0,
            "loss.teacher_path": "",
            "train.seed": 6022,
        },
    ]

    written: List[Path] = []
    for delta in deltas:
        cfg = base_cfg.with_overrides(delta)
        assert cfg.model.arch == "hstu_joint"
        assert cfg.model.norm is False
        assert cfg.data.cells == 20000 and cfg.data.max_b == 256
        assert cfg.loss.distill_w == 0.0 and cfg.loss.teacher_path == ""
        assert cfg.model.custom_backbone_kwargs.get("split_qkv") is True
        assert cfg.model.custom_backbone_kwargs.get("procrustes_q_path") == str(procrustes_q_path)
        assert cfg.model.custom_backbone_kwargs.get("procrustes_coord_manifolds") == [0]
        assert cfg.model.custom_backbone_kwargs.get("use_xray") is False
        assert cfg.model.custom_backbone_kwargs.get("use_f_sent") is False
        assert cfg.model.custom_backbone_kwargs.get("c_hw_ln") is True
        assert cfg.train.fp32_head is True
        assert cfg.train.eval_every == 8000 and cfg.train.ckpt_every == 8000
        assert cfg.loss.z_loss_w == 1e-4
        assert cfg.optim.grad_clip == 5.0
        assert cfg.eval.cells == 32000 and cfg.eval.max_b == 512
        dst = out_dir / f"{cfg.tag}.json"
        cfg.to_json(dst)
        written.append(dst)
    return written


def generate_hstu_v3_nolf_configs(
    out_dir: Path,
    *,
    procrustes_q_path: str = DEFAULT_PROCRUSTES_Q,
    teacher_p08_path: str = DEFAULT_TEACHER_P08_4P,
    avito_root: str = "/workspace/avito",
    moonshot_out_dir: str = "/workspace/seq_tab_models/runs/hstu",
    epochs: float = 1.5,
) -> List[Path]:
    """Generate the 4 Track-M2 MS-4/MS-5 0%-live_fresh fast HSTU-Joint configs.

    Leaves all 12 existing Wave-1 / Wave-2 / Wave-3 configs 100% untouched.
      - ``ms4_v3_hstu512_l8_nolf_nokd_proc_s6051.json`` (cloned from ``s6014`` Procrustes ``beh1``):
        0 ``live_fresh`` (6 extra features kept), ``0%-KD``, ``cells=20000``, ``max_b=256``,
        ``epochs=1.5``, ``eval_every=12000``, ``ckpt_every=12000``, ``seed=6051``.
      - ``ms4_v3_hstu512_l8_nolf_nokd_lupi_s6052.json`` (cloned from ``s6012`` LUPI ``zc_horizon``):
        0 ``live_fresh`` (6 extra features kept), ``0%-KD``, ``causal.prv_drop=0.45``,
        ``prv_drop_mode="zc_horizon"``, ``grad_mask_rf0=False``, ``cells=20000``, ``max_b=256``,
        ``epochs=1.5``, ``eval_every=12000``, ``ckpt_every=12000``, ``seed=6052``.
      - ``ms5_v3_hstu512_l8_nolf_nokd_proc_s6053.json`` (cloned from ``s6051`` Procrustes ``beh1``):
        0 ``live_fresh`` (6 extra features kept), ``0%-KD``, ``cells=20000``, ``max_b=256``,
        ``epochs=1.5``, ``eval_every=12000``, ``ckpt_every=12000``, ``seed=6053``.
      - ``ms5_v3_hstu512_l8_nolf_p08kd05_proc_s6054.json`` (cloned from ``s6051`` Procrustes ``beh1``):
        0 ``live_fresh`` (6 extra features kept), light ``P08`` 4-paradigm KD (``distill_w=0.5``,
        ``teacher_p08_4p.npy``), ``cells=20000``, ``max_b=256``, ``epochs=1.5``,
        ``eval_every=12000``, ``ckpt_every=12000``, ``seed=6054``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dict = build_base_hstu_config_dict(
        avito_root=avito_root,
        moonshot_out_dir=moonshot_out_dir,
        epochs=epochs,
    )
    # Remove live_fresh completely; keep exact 6 clean extra features.
    base_dict["extra_features"] = [
        ef for ef in base_dict["extra_features"] if ef["name"] != "live_fresh"
    ]
    base_dict["data"]["cells"] = 20000
    base_dict["data"]["max_b"] = 256
    base_dict["loss"]["distill_w"] = 0.0
    base_dict["loss"]["teacher_path"] = ""
    base_dict["model"]["custom_backbone_kwargs"]["split_qkv"] = True
    base_dict["optim"]["grad_clip"] = 5.0
    base_dict["optim"]["new_blocks"] = list(HSTU_V2_NEW_BLOCKS)
    base_dict["train"]["epochs"] = float(epochs)
    base_dict["train"]["eval_every"] = 12000
    base_dict["train"]["ckpt_every"] = 12000
    base_dict["eval"]["cells"] = 32000
    base_dict["eval"]["max_b"] = 512
    base_dict["eval"]["eval_test"] = True
    base_dict["eval"]["regimes"] = ["L", "G", "P", "PrealOLD", "PrealGAP"]
    base_cfg = ExperimentConfig.from_dict(base_dict)

    proc_cbk = copy.deepcopy(base_dict["model"]["custom_backbone_kwargs"])
    proc_cbk["procrustes_q_path"] = str(procrustes_q_path)
    proc_cbk["procrustes_coord_manifolds"] = [0]

    deltas: List[Dict[str, Any]] = [
        {
            "tag": "ms4_v3_hstu512_l8_nolf_nokd_proc_s6051",
            "description": "Track-M2 MS-4: 0%-live_fresh, 0%-KD fast HSTU-Joint v3 Procrustes (beh1-only 64d coord bridges, beh2 O(d)-inv, split_qkv, gc=5.0, cells=20000, max_b=256, epochs=1.5, seed 6051).",
            "model.custom_backbone_kwargs": proc_cbk,
            "train.seed": 6051,
        },
        {
            "tag": "ms4_v3_hstu512_l8_nolf_nokd_lupi_s6052",
            "description": "Track-M2 MS-4: 0%-live_fresh, 0%-KD fast HSTU-Joint v3 LUPI (zc_horizon 0.45, grad_mask_rf0=False, split_qkv, gc=5.0, cells=20000, max_b=256, epochs=1.5, seed 6052).",
            "causal.prv_drop": 0.45,
            "causal.prv_drop_mode": "zc_horizon",
            "causal.grad_mask_rf0": False,
            "train.seed": 6052,
        },
        {
            "tag": "ms5_v3_hstu512_l8_nolf_nokd_proc_s6053",
            "description": "Track-M2 MS-5: 0%-live_fresh, 0%-KD fast HSTU-Joint v3 Procrustes (beh1-only 64d coord bridges, beh2 O(d)-inv, split_qkv, gc=5.0, cells=20000, max_b=256, epochs=1.5, seed 6053).",
            "model.custom_backbone_kwargs": proc_cbk,
            "train.seed": 6053,
        },
        {
            "tag": "ms5_v3_hstu512_l8_nolf_p08kd05_proc_s6054",
            "description": "Track-M2 MS-5: 0%-live_fresh, light P08 4-paradigm KD (distill_w=0.5) fast HSTU-Joint v3 Procrustes (beh1-only 64d coord bridges, beh2 O(d)-inv, split_qkv, gc=5.0, cells=20000, max_b=256, epochs=1.5, seed 6054).",
            "model.custom_backbone_kwargs": proc_cbk,
            "loss.distill_w": 0.5,
            "loss.distill_t": 1.0,
            "loss.teacher_path": str(teacher_p08_path),
            "train.seed": 6054,
        },
    ]

    expected_extra_names = (
        "hybrid_i2v",
        "semantic_ease",
        "extra_v4",
        "seqar_full",
        "rf_split",
        "exact_i2i",
    )
    written: List[Path] = []
    for delta in deltas:
        cfg = base_cfg.with_overrides(delta)
        assert cfg.model.arch == "hstu_joint"
        assert cfg.model.norm is False
        assert cfg.data.cells == 20000 and cfg.data.max_b == 256
        if "p08kd05" in cfg.tag:
            assert abs(cfg.loss.distill_w - 0.5) < 1e-9
            assert abs(cfg.loss.distill_t - 1.0) < 1e-9
            assert cfg.loss.teacher_path == str(teacher_p08_path)
        else:
            assert cfg.loss.distill_w == 0.0 and cfg.loss.teacher_path == ""
        assert tuple(ef.name for ef in cfg.extra_features) == expected_extra_names
        assert all(ef.name != "live_fresh" for ef in cfg.extra_features)
        assert cfg.model.custom_backbone_kwargs.get("split_qkv") is True
        assert cfg.model.custom_backbone_kwargs.get("use_xray") is False
        assert cfg.model.custom_backbone_kwargs.get("use_f_sent") is False
        assert cfg.model.custom_backbone_kwargs.get("c_hw_ln") is True
        assert cfg.train.fp32_head is True
        assert abs(cfg.train.epochs - float(epochs)) < 1e-9
        assert cfg.train.eval_every == 12000 and cfg.train.ckpt_every == 12000
        assert cfg.loss.z_loss_w == 1e-4
        assert cfg.optim.grad_clip == 5.0
        assert cfg.eval.cells == 32000 and cfg.eval.max_b == 512
        assert cfg.eval.eval_test is True
        assert tuple(cfg.eval.regimes) == ("L", "G", "P", "PrealOLD", "PrealGAP")
        assert cfg.paths.out_dir == moonshot_out_dir
        assert cfg.paths.ledger_path == f"{moonshot_out_dir}/ledger.jsonl"
        if "proc" in cfg.tag:
            assert cfg.model.custom_backbone_kwargs.get("procrustes_q_path") == str(procrustes_q_path)
            assert cfg.model.custom_backbone_kwargs.get("procrustes_coord_manifolds") == [0]
        else:
            assert abs(cfg.causal.prv_drop - 0.45) < 1e-9
            assert cfg.causal.prv_drop_mode == "zc_horizon"
            assert cfg.causal.grad_mask_rf0 is False

        dst = out_dir / f"{cfg.tag}.json"
        cfg.to_json(dst)
        written.append(dst)
    return written


def generate_hstu_v3_lfm25_configs(
    out_dir: Path,
    *,
    procrustes_q_path: str = DEFAULT_PROCRUSTES_Q,
    teacher_p08_path: str = DEFAULT_TEACHER_P08_4P,
    avito_root: str = "/workspace/avito",
    moonshot_out_dir: str = "/workspace/seq_tab_models/runs/hstu",
    epochs: float = 1.5,
) -> List[Path]:
    """Generate the 2 `MS-5` `live_fresh m4p25` fast HSTU-Joint configs for the 2+2 split.

    Restores the EXACT `s6014` `live_fresh` entry (`drop_feed=0.15`, `mask_cols=[11,12,13,14]`,
    `mask_cols_p=0.25`, `0%` in `eval()`) in `extra_features` (all 7 extras identical to `s6014`),
    keeping fast `cells=20000`, `max_b=256`, `epochs=1.5`, `eval_every=12000`, `ckpt_every=12000`:
      - ``ms5_v3_hstu512_l8_lfm25_nokd_proc_s6053.json`` (Procrustes `beh1`, `0%-KD`, `seed=6053`).
      - ``ms5_v3_hstu512_l8_lfm25_p08kd05_proc_s6054.json`` (Procrustes `beh1`, `P08 KD 0.5`, `seed=6054`).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dict = build_base_hstu_config_dict(
        avito_root=avito_root,
        moonshot_out_dir=moonshot_out_dir,
        epochs=epochs,
    )
    # Keep ALL 7 extra_features identically to s6014 (live_fresh m4p25 + 6 clean extras)
    base_dict["data"]["cells"] = 20000
    base_dict["data"]["max_b"] = 256
    base_dict["loss"]["distill_w"] = 0.0
    base_dict["loss"]["teacher_path"] = ""
    base_dict["model"]["custom_backbone_kwargs"]["split_qkv"] = True
    base_dict["model"]["custom_backbone_kwargs"]["procrustes_q_path"] = str(procrustes_q_path)
    base_dict["model"]["custom_backbone_kwargs"]["procrustes_coord_manifolds"] = [0]
    base_dict["optim"]["grad_clip"] = 5.0
    base_dict["optim"]["new_blocks"] = list(HSTU_V2_NEW_BLOCKS)
    base_dict["train"]["epochs"] = float(epochs)
    base_dict["train"]["eval_every"] = 12000
    base_dict["train"]["ckpt_every"] = 12000
    base_dict["eval"]["cells"] = 32000
    base_dict["eval"]["max_b"] = 512
    base_dict["eval"]["eval_test"] = True
    base_dict["eval"]["regimes"] = ["L", "G", "P", "PrealOLD", "PrealGAP"]
    base_cfg = ExperimentConfig.from_dict(base_dict)

    deltas: List[Dict[str, Any]] = [
        {
            "tag": "ms5_v3_hstu512_l8_lfm25_nokd_proc_s6053",
            "description": "Track-M2 MS-5 (2+2 split): live_fresh m4p25 + 0%-KD fast HSTU-Joint v3 Procrustes (beh1-only 64d coord bridges, beh2 O(d)-inv, split_qkv, gc=5.0, cells=20000, max_b=256, epochs=1.5, seed 6053).",
            "loss.distill_w": 0.0,
            "loss.teacher_path": "",
            "train.seed": 6053,
        },
        {
            "tag": "ms5_v3_hstu512_l8_lfm25_p08kd05_proc_s6054",
            "description": "Track-M2 MS-5 (2+2 split): live_fresh m4p25 + light P08 4-paradigm KD (distill_w=0.5) fast HSTU-Joint v3 Procrustes (beh1-only 64d coord bridges, beh2 O(d)-inv, split_qkv, gc=5.0, cells=20000, max_b=256, epochs=1.5, seed 6054).",
            "loss.distill_w": 0.5,
            "loss.distill_t": 1.0,
            "loss.teacher_path": str(teacher_p08_path),
            "train.seed": 6054,
        },
    ]

    expected_extra_names = (
        "live_fresh",
        "hybrid_i2v",
        "semantic_ease",
        "extra_v4",
        "seqar_full",
        "rf_split",
        "exact_i2i",
    )
    written: List[Path] = []
    for delta in deltas:
        cfg = base_cfg.with_overrides(delta)
        assert cfg.model.arch == "hstu_joint"
        assert cfg.model.norm is False
        assert cfg.data.cells == 20000 and cfg.data.max_b == 256
        assert tuple(ef.name for ef in cfg.extra_features) == expected_extra_names
        lf = [ef for ef in cfg.extra_features if ef.name == "live_fresh"][0]
        assert lf.dir_path == f"{avito_root.rstrip('/')}/work/live_fresh_f13_v1"
        assert abs(lf.drop_feed - 0.15) < 1e-9
        assert tuple(lf.mask_cols) == (11, 12, 13, 14) and abs(lf.mask_cols_p - 0.25) < 1e-9
        if "p08kd05" in cfg.tag:
            assert abs(cfg.loss.distill_w - 0.5) < 1e-9
            assert abs(cfg.loss.distill_t - 1.0) < 1e-9
            assert cfg.loss.teacher_path == str(teacher_p08_path)
        else:
            assert cfg.loss.distill_w == 0.0 and cfg.loss.teacher_path == ""
        assert cfg.model.custom_backbone_kwargs.get("split_qkv") is True
        assert cfg.model.custom_backbone_kwargs.get("procrustes_q_path") == str(procrustes_q_path)
        assert cfg.model.custom_backbone_kwargs.get("procrustes_coord_manifolds") == [0]
        assert cfg.model.custom_backbone_kwargs.get("use_xray") is False
        assert cfg.model.custom_backbone_kwargs.get("use_f_sent") is False
        assert cfg.model.custom_backbone_kwargs.get("c_hw_ln") is True
        assert cfg.train.fp32_head is True
        assert abs(cfg.train.epochs - float(epochs)) < 1e-9
        assert cfg.train.eval_every == 12000 and cfg.train.ckpt_every == 12000
        assert cfg.loss.z_loss_w == 1e-4
        assert cfg.optim.grad_clip == 5.0
        assert cfg.eval.cells == 32000 and cfg.eval.max_b == 512
        assert cfg.eval.eval_test is True
        assert tuple(cfg.eval.regimes) == ("L", "G", "P", "PrealOLD", "PrealGAP")
        assert cfg.paths.out_dir == moonshot_out_dir
        assert cfg.paths.ledger_path == f"{moonshot_out_dir}/ledger.jsonl"

        dst = out_dir / f"{cfg.tag}.json"
        cfg.to_json(dst)
        written.append(dst)
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    default_out = Path(__file__).resolve().parents[1] / "configs" / "hstu"
    p = argparse.ArgumentParser(description="Generate Moonshot #1 Stage-2 HSTU-Joint configs (anti-leakage invariant)")
    p.add_argument("--out-dir", default=str(default_out))
    p.add_argument("--teacher-path", default=DEFAULT_TEACHER_P06_V3)
    p.add_argument("--procrustes-q-path", default=DEFAULT_PROCRUSTES_Q)
    p.add_argument("--avito-root", default="/workspace/avito")
    p.add_argument("--moonshot-out-dir", default="/workspace/seq_tab_models/runs/hstu")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--nolf-epochs", type=float, default=1.5)
    args = p.parse_args(argv)

    paths = generate_hstu_configs(
        Path(args.out_dir),
        teacher_path=args.teacher_path,
        avito_root=args.avito_root,
        moonshot_out_dir=args.moonshot_out_dir,
        epochs=args.epochs,
    ) + generate_hstu_v2_configs(
        Path(args.out_dir),
        teacher_path=args.teacher_path,
        procrustes_q_path=args.procrustes_q_path,
        avito_root=args.avito_root,
        moonshot_out_dir=args.moonshot_out_dir,
        epochs=args.epochs,
    ) + generate_hstu_v3_oof_configs(
        Path(args.out_dir),
        procrustes_q_path=args.procrustes_q_path,
        avito_root=args.avito_root,
        moonshot_out_dir=args.moonshot_out_dir,
        epochs=args.epochs,
    ) + generate_hstu_v3_nolf_configs(
        Path(args.out_dir),
        procrustes_q_path=args.procrustes_q_path,
        avito_root=args.avito_root,
        moonshot_out_dir=args.moonshot_out_dir,
        epochs=args.nolf_epochs,
    ) + generate_hstu_v3_lfm25_configs(
        Path(args.out_dir),
        procrustes_q_path=args.procrustes_q_path,
        avito_root=args.avito_root,
        moonshot_out_dir=args.moonshot_out_dir,
        epochs=args.nolf_epochs,
    )
    print(json.dumps({"generated": [str(p) for p in paths], "count": len(paths)}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
