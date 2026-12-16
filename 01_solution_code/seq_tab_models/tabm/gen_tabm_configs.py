"""Generate and validate canonical MS-1 production configs for Moonshot #2 (TabM-PLR k=32)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    from .plr import ensure_seq_tab_paths
    from .tabm_plr import TabMPLRBackbone  # noqa: F401 - ensures "tabm_plr" registered dynamically
    from .train_tabm_ranker import create_tabm_experiment_config
except ImportError:
    _tabm_dir = Path(__file__).resolve().parent
    _mroot = _tabm_dir.parent
    for _p in (str(_mroot.parent), str(_mroot)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    from seq_tab_models.tabm.plr import ensure_seq_tab_paths
    from seq_tab_models.tabm.tabm_plr import TabMPLRBackbone  # noqa: F401 - ensures "tabm_plr" registered dynamically
    from seq_tab_models.tabm.train_tabm_ranker import create_tabm_experiment_config

SEQ_TAB_ROOT, AVITO_REPO = ensure_seq_tab_paths()

MS1_BASE_HSTU_REF = SEQ_TAB_ROOT / "configs" / "hstu" / "ms1_hstu512_l8_p06kd_s6001.json"
DEFAULT_OUT_DIR = SEQ_TAB_ROOT / "configs" / "tabm"
DEFAULT_QUANTILES_FULL = "/workspace/seq_tab_models/runs/tabm/plr_quantiles_full.npz"
DEFAULT_QUANTILES_NOLF_M1_FULL = "/workspace/seq_tab_models/runs/tabm/plr_quantiles_nolf_m1_full.npz"
DEFAULT_QUANTILES_F0 = "/workspace/seq_tab_models/runs/tabm/plr_quantiles_f0of2.npz"
DEFAULT_QUANTILES_F1 = "/workspace/seq_tab_models/runs/tabm/plr_quantiles_f1of2.npz"
DEFAULT_PROCRUSTES_Q = "/workspace/seq_tab_models/runs/procrustes_q.npz"
DEFAULT_M1_FEATS_DIR = "/workspace/seq_tab_models/artifacts/m1_feats"
DEFAULT_TEACHER_G35 = "/workspace/avito/work/teacher_g35_strong_neural.npy"
DEFAULT_TEACHER_P06 = "/workspace/avito/work/oof_p06_clean_v3/teacher_p06_clean_v3.npy"


def _load_ms1_base_template() -> Dict[str, Any]:
    with open(MS1_BASE_HSTU_REF, "r", encoding="utf-8") as fp:
        base = json.load(fp)
    # Remove HSTU-specific model/optim settings and replace cleanly with TabM-PLR MS-1 topology.
    base["paths"]["out_dir"] = "/workspace/seq_tab_models/runs/tabm"
    base["paths"]["ledger_path"] = "/workspace/seq_tab_models/runs/tabm/ledger.jsonl"
    base["data"]["hist_max"] = 256
    base["data"]["cells"] = 16000
    base["data"]["max_b"] = 256
    base["causal"]["chead"] = False
    base["causal"]["prv_drop"] = 0.0
    base["causal"]["prv_drop_mode"] = "row"

    # Match TabM-PLR InputEncoder (d_enc=256, 0% transformer layers in backbone, ta2=128).
    m = base["model"]
    m["family"] = "w7_ml"
    m["arch"] = "tabm_plr"
    m["d"] = 256
    m["heads"] = 8
    m["hist_layers"] = 1
    m["cand_layers"] = 1
    m["ta2"] = 128
    m["ta2k"] = 1
    m["ta2nl"] = True
    m["custom_backbone_kwargs"] = {
        "d_tabm": 512,
        "k": 32,
        "n_blocks": 4,
        "n_bins": 24,
        "d_e": 16,
        "d_ctx": 64,
        "quantiles_path": DEFAULT_QUANTILES_FULL,
        "use_beh_history": True,
        "use_c_side": False,
        "use_f_sent": False,
        "use_xray": False,
        "require_quantiles": True,
    }

    opt = base["optim"]
    opt["kind"] = "muon_wsd"
    opt["sched"] = "wsd"
    opt["lr"] = 0.0005
    opt["lr_trunk"] = 0.0005
    opt["wd"] = 0.02
    opt["warm"] = 800
    opt["freeze_steps"] = 0
    opt["new_blocks"] = [
        "proj_enc",
        "proj_mem",
        "proj_plr",
        "proj_skip",
        "plr",
        "be_blocks",
        "set_contexts",
        "beh_hist",
        "head",
    ]
    base["train"]["epochs"] = 2.0
    base["train"]["eval_every"] = 4000
    base["train"]["ckpt_every"] = 4000
    return base


def generate_ms1_tabm_configs(out_dir: Path = DEFAULT_OUT_DIR) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    base = _load_ms1_base_template()

    specs = [
        {
            "tag": "ms1_tabm512_k32_nokd_s7001",
            "desc": "TabM-PLR k=32 (4x512 BE + O(M) SetContext + I-14, 0% attn), No-KD + m4p25 (seed 7001).",
            "preset": "no_kd",
            "teacher": "",
            "seed": 7001,
            "alpha_mc": 0.0,
            "mc_bce_w": 0.0,
        },
        {
            "tag": "ms1_tabm512_k32_p06kd_s7002",
            "desc": "TabM-PLR k=32 + OOF P06-CLEAN v3 KD (1.0/1.0) + m4p25 (seed 7002).",
            "preset": "oof_p06_v3",
            "teacher": DEFAULT_TEACHER_P06,
            "seed": 7002,
            "alpha_mc": 0.0,
            "mc_bce_w": 0.0,
        },
        {
            "tag": "ms1_tabm512_k32_g35kd_s7003",
            "desc": "TabM-PLR k=32 + teacher_g35 KD (1.0/1.0) + m4p25 (seed 7003).",
            "preset": "teacher_g35",
            "teacher": DEFAULT_TEACHER_G35,
            "seed": 7003,
            "alpha_mc": 0.0,
            "mc_bce_w": 0.0,
        },
        {
            "tag": "ms1_tabm512_k32_nokd_mc_s7004",
            "desc": "TabM-PLR k=32 No-KD + Multi-Click A/B rescue (alpha_mc=0.025, mc_bce_w=0.05) + m4p25 (seed 7004).",
            "preset": "mc_rescue",
            "teacher": "",
            "seed": 7004,
            "alpha_mc": 0.025,
            "mc_bce_w": 0.05,
        },
    ]

    written: List[Path] = []
    for sp in specs:
        cfg = create_tabm_experiment_config(
            base,
            tag=sp["tag"],
            preset=sp["preset"],
            quantiles_path=DEFAULT_QUANTILES_FULL,
            teacher_path=sp["teacher"],
            d_enc=256,
            d_tabm=512,
            k_ensembles=32,
            n_blocks=4,
            n_bins=24,
            d_e=16,
            d_ctx=64,
            alpha_mc=sp["alpha_mc"],
            mc_bce_w=sp["mc_bce_w"],
            use_beh_history=True,
            require_quantiles=True,
            overrides={
                "description": sp["desc"],
                "train.seed": sp["seed"],
                "causal.prv_drop": 0.0,
                "causal.chead": False,
                "paths.out_dir": "/workspace/seq_tab_models/runs/tabm",
                "paths.ledger_path": "/workspace/seq_tab_models/runs/tabm/ledger.jsonl",
                **(
                    {"loss.distill_w": 0.0, "loss.teacher_path": ""}
                    if sp["preset"] in ("no_kd", "mc_rescue")
                    else {}
                ),
            },
        )
        dst = out_dir / f"{sp['tag']}.json"
        cfg.to_json(dst)
        written.append(dst)
    return written


def generate_ms1_tabm_v2_configs(out_dir: Path = DEFAULT_OUT_DIR) -> List[Path]:
    """Generate Wave-2 + 2-Fold 0%-KD OOF configs (Procrustes beh1, v2_signals, synced masks, LUPI, cd R-Drop)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = _load_ms1_base_template()

    def _with_live_fresh_mask(p_mask: float) -> List[Dict[str, Any]]:
        res: List[Dict[str, Any]] = []
        for ef in base["extra_features"]:
            ef_c = dict(ef)
            if ef_c.get("name") == "live_fresh":
                ef_c["mask_cols"] = [11, 12, 13, 14]
                ef_c["mask_cols_p"] = float(p_mask)
            res.append(ef_c)
        return res

    v2_new_blocks = list(base["optim"]["new_blocks"]) + ["proj_v2_net", "proj_proc_beh"]
    specs = [
        {
            "tag": "ms1_v2_tabm512_k32_lupi_p06kd_s7011",
            "desc": (
                "TabM-PLR v2 LUPI: full P06-CLEAN v3 KD (1.0/1.0) -> student with zc_horizon(0.45) + "
                "m4p50 + synced_masks + Procrustes(beh1) + v2_signals + cd R-Drop(0.30) + grad_ckpt, gc=5.0."
            ),
            "preset": "oof_p06_v3",
            "teacher": DEFAULT_TEACHER_P06,
            "quantiles": DEFAULT_QUANTILES_FULL,
            "user_fold": "",
            "seed": 7011,
            "alpha_mc": 0.0,
            "mc_bce_w": 0.0,
            "prv_drop": 0.45,
            "prv_drop_mode": "zc_horizon",
            "grad_mask_rf0": False,
            "m4_p": 0.50,
            "rdrop_cd_w": 0.30,
        },
        {
            "tag": "ms1_v2_tabm512_k32_proc_p06kd_s7012",
            "desc": (
                "TabM-PLR v2 Procrustes+MC: P06-CLEAN v3 KD (1.0/1.0, rf_w=1.75, alpha=0.04) + synced_masks + "
                "Procrustes(beh1) + v2_signals + m4p25 + MC(0.025/0.05) + cd R-Drop(0.30) + grad_ckpt, gc=5.0."
            ),
            "preset": "oof_p06_v3",
            "teacher": DEFAULT_TEACHER_P06,
            "quantiles": DEFAULT_QUANTILES_FULL,
            "user_fold": "",
            "seed": 7012,
            "alpha_mc": 0.025,
            "mc_bce_w": 0.05,
            "prv_drop": 0.0,
            "prv_drop_mode": "row",
            "grad_mask_rf0": False,
            "m4_p": 0.25,
            "rdrop_cd_w": 0.30,
            "rf_w": 1.75,
            "recency_alpha": 0.04,
        },
        {
            "tag": "ms1_v2_tabm512_k32_oof_f0_s7021",
            "desc": (
                "TabM-PLR v2 OOF fold 0/2 (0% No-KD for S15_V4_CLEAN [D15] stacking): synced_masks + "
                "Procrustes(beh1) + v2_signals + m4p25 + cd R-Drop(0.30) + grad_ckpt, gc=5.0."
            ),
            "preset": "no_kd",
            "teacher": "",
            "quantiles": DEFAULT_QUANTILES_F0,
            "user_fold": "0/2",
            "seed": 7021,
            "alpha_mc": 0.0,
            "mc_bce_w": 0.0,
            "prv_drop": 0.0,
            "prv_drop_mode": "row",
            "grad_mask_rf0": False,
            "m4_p": 0.25,
            "rdrop_cd_w": 0.30,
        },
        {
            "tag": "ms1_v2_tabm512_k32_oof_f1_s7022",
            "desc": (
                "TabM-PLR v2 OOF fold 1/2 (0% No-KD for S15_V4_CLEAN [D15] stacking): synced_masks + "
                "Procrustes(beh1) + v2_signals + m4p25 + cd R-Drop(0.30) + grad_ckpt, gc=5.0."
            ),
            "preset": "no_kd",
            "teacher": "",
            "quantiles": DEFAULT_QUANTILES_F1,
            "user_fold": "1/2",
            "seed": 7022,
            "alpha_mc": 0.0,
            "mc_bce_w": 0.0,
            "prv_drop": 0.0,
            "prv_drop_mode": "row",
            "grad_mask_rf0": False,
            "m4_p": 0.25,
            "rdrop_cd_w": 0.30,
        },
    ]

    written: List[Path] = []
    for sp in specs:
        overrides_d: Dict[str, Any] = {
            "description": sp["desc"],
            "train.seed": sp["seed"],
            "data.cells": 12000,
            "data.max_b": 256,
            "eval.cells": 32000,
            "eval.max_b": 512,
            "causal.prv_drop": sp["prv_drop"],
            "causal.prv_drop_mode": sp["prv_drop_mode"],
            "causal.grad_mask_rf0": sp["grad_mask_rf0"],
            "causal.chead": False,
            "model.grad_ckpt": True,
            "extra_features": _with_live_fresh_mask(sp["m4_p"]),
            "optim.grad_clip": 5.0,
            "optim.new_blocks": v2_new_blocks,
            "paths.out_dir": "/workspace/seq_tab_models/runs/tabm",
            "paths.ledger_path": "/workspace/seq_tab_models/runs/tabm/ledger.jsonl",
        }
        if "rf_w" in sp:
            overrides_d["loss.rf_w"] = float(sp["rf_w"])
        if "recency_alpha" in sp:
            overrides_d["loss.recency_alpha"] = float(sp["recency_alpha"])
        if sp["preset"] == "no_kd":
            overrides_d["loss.distill_w"] = 0.0
            overrides_d["loss.teacher_path"] = ""
        cfg = create_tabm_experiment_config(
            base,
            tag=sp["tag"],
            preset=sp["preset"],
            quantiles_path=sp["quantiles"],
            teacher_path=sp["teacher"],
            user_fold=sp["user_fold"],
            d_enc=256,
            d_tabm=512,
            k_ensembles=32,
            n_blocks=4,
            n_bins=24,
            d_e=16,
            d_ctx=64,
            alpha_mc=sp["alpha_mc"],
            mc_bce_w=sp["mc_bce_w"],
            use_beh_history=True,
            require_quantiles=True,
            use_v2_signals=True,
            procrustes_q_path=DEFAULT_PROCRUSTES_Q,
            use_procrustes_coords=True,
            procrustes_coord_manifolds=(0,),
            procrustes_manifolds=("beh1",),
            sync_input_masks=True,
            chunk_k=32,
            rdrop_cd_w=sp["rdrop_cd_w"],
            rdrop_cd_frac=0.20,
            rdrop_temp=1.0,
            overrides=overrides_d,
        )
        dst = out_dir / f"{sp['tag']}.json"
        cfg.to_json(dst)
        written.append(dst)
    return written


def generate_ms1_tabm_v3_configs(out_dir: Path = DEFAULT_OUT_DIR) -> List[Path]:
    """Generate Wave-3 Spec-Ops Private Specialist config (`s7031`) without touching Wave-1/Wave-2 files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base = _load_ms1_base_template()

    def _with_live_fresh_mask(p_mask: float) -> List[Dict[str, Any]]:
        res: List[Dict[str, Any]] = []
        for ef in base["extra_features"]:
            ef_c = dict(ef)
            if ef_c.get("name") == "live_fresh":
                ef_c["mask_cols"] = [11, 12, 13, 14]
                ef_c["mask_cols_p"] = float(p_mask)
            res.append(ef_c)
        return res

    v3_new_blocks = list(base["optim"]["new_blocks"]) + [
        "proj_v2_net",
        "proj_proc_beh",
        "proj_xp",
        "xp_norm",
    ]
    tag = "ms1_v3_tabm512_k32_specops_s7031"
    desc = (
        "TabM-PLR v3 Spec-Ops Private Specialist: P06-CLEAN v3 KD (1.0, rf_w=1.75, alpha=0.04) + "
        "SL_Hist_v2(100..109) + I-10b(moonshot_stop, rtok=0, grad_mask_rf0=False) + "
        "HIV_POP_LIGHT(Opt1: uk_c/oc_c/tm_c/it_*/ih_* + xp_imp_c50) + Procrustes(beh1) + "
        "v2_signals + MC(0.025/0.05) + cd R-Drop(0.15) + grad_ckpt, gc=5.0."
    )
    overrides_d: Dict[str, Any] = {
        "description": desc,
        "train.seed": 7031,
        "train.eval_every": 8000,
        "train.ckpt_every": 8000,
        "data.cells": 16000,
        "data.max_b": 256,
        "eval.cells": 32000,
        "eval.max_b": 512,
        "causal.prv_drop": 0.0,
        "causal.prv_drop_mode": "row",
        "causal.grad_mask_rf0": False,
        "causal.chead": False,
        "model.grad_ckpt": True,
        "model.rtok": 0,
        "pos_bias.kind": "moonshot_stop",
        "loss.distill_w": 1.0,
        "loss.distill_t": 1.0,
        "loss.distill_on_s": True,
        "loss.rf_w": 1.75,
        "loss.recency_alpha": 0.04,
        "extra_features": _with_live_fresh_mask(0.25),
        "optim.grad_clip": 5.0,
        "optim.new_blocks": v3_new_blocks,
        "paths.out_dir": "/workspace/seq_tab_models/runs/tabm",
        "paths.ledger_path": "/workspace/seq_tab_models/runs/tabm/ledger.jsonl",
    }
    cfg = create_tabm_experiment_config(
        base,
        tag=tag,
        preset="oof_p06_v3",
        quantiles_path=DEFAULT_QUANTILES_FULL,
        teacher_path=DEFAULT_TEACHER_P06,
        user_fold="",
        d_enc=256,
        d_tabm=512,
        k_ensembles=32,
        n_blocks=4,
        n_bins=24,
        d_e=16,
        d_ctx=64,
        alpha_mc=0.025,
        mc_bce_w=0.05,
        use_beh_history=True,
        require_quantiles=True,
        use_v2_signals=True,
        procrustes_q_path=DEFAULT_PROCRUSTES_Q,
        use_procrustes_coords=True,
        procrustes_coord_manifolds=(0,),
        procrustes_manifolds=("beh1",),
        sync_input_masks=True,
        chunk_k=32,
        rdrop_cd_w=0.15,
        rdrop_cd_frac=0.20,
        rdrop_temp=1.0,
        sl_trunc_n1=[100, 109],
        sl_long_th=116,
        use_pop_light=True,
        pop_light_blocks=("uk_c", "oc_c", "tm_c"),
        pop_light_fs_prefixes=("it_", "ih_"),
        use_xp_imp=True,
        xp_imp_dir="/workspace/seq_tab_models/runs/tabm/xp_imp_c50",
        require_xp_imp=True,
        xp_imp_auto_build=True,
        pos_bias_kind="moonshot_stop",
        rtok=0,
        overrides=overrides_d,
    )
    dst = out_dir / f"{tag}.json"
    cfg.to_json(dst)
    return [dst]


def generate_ms5_tabm_nolf_fast_configs(
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    base_s7012_path: Path = DEFAULT_OUT_DIR / "ms1_v2_tabm512_k32_proc_p06kd_s7012.json",
) -> List[Path]:
    """Generate fast ~50-min 0%-live_fresh, 0%-KD TabM-PLR v3 + m1_feats config (`s7091`).

    Clones `ms1_v2_tabm512_k32_proc_p06kd_s7012.json` surgically, leaving all prior
    TabM configs 100% untouched. Because removing `live_fresh` (15d) and adding `m1_feats`
    (21d) changes `N_PLR` (+6) and `extra_feature_names`, `s7091` targets its dedicated
    train-only quantiles file `plr_quantiles_nolf_m1_full.npz` (fit via `--fit-quantiles`
    or `--mode fit_quantiles` before training).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(base_s7012_path, "r", encoding="utf-8") as fp:
        cfg_d = json.load(fp)

    clean_extras: List[Dict[str, Any]] = [
        dict(ef) for ef in cfg_d["extra_features"] if str(ef.get("name", "")) != "live_fresh"
    ]
    m1_dir = DEFAULT_M1_FEATS_DIR.rstrip("/")
    clean_extras.append(
        {
            "name": "m1_feats",
            "dir_path": m1_dir,
            "prefix": "m1_feats",
            "drop_feed": 0.1,
            "regime_paths": {
                "L": f"{m1_dir}/val_L.npy",
                "G": f"{m1_dir}/val_G.npy",
                "P": f"{m1_dir}/val_P.npy",
                "PrealOLD": f"{m1_dir}/val_PrealOLD.npy",
                "PrealGAP": f"{m1_dir}/val_PrealGAP.npy",
                "test": f"{m1_dir}/test.npy",
                "train": f"{m1_dir}/train.npy",
            },
        }
    )

    tag = "ms5_v3_tabm512_k32_nolf_nokd_proc_m1_s7091"
    bb_kw = dict(cfg_d["model"]["custom_backbone_kwargs"])
    bb_kw["rdrop_cd_w"] = 0.0
    bb_kw["quantiles_path"] = DEFAULT_QUANTILES_NOLF_M1_FULL
    bb_kw["require_quantiles"] = True

    cfg = create_tabm_experiment_config(
        cfg_d,
        tag=tag,
        preset="no_kd",
        quantiles_path=DEFAULT_QUANTILES_NOLF_M1_FULL,
        teacher_path="",
        d_enc=int(cfg_d["model"]["d"]),
        d_tabm=int(bb_kw["d_tabm"]),
        k_ensembles=int(bb_kw["k"]),
        n_blocks=int(bb_kw["n_blocks"]),
        n_bins=int(bb_kw["n_bins"]),
        d_e=int(bb_kw["d_e"]),
        d_ctx=int(bb_kw["d_ctx"]),
        alpha_mc=float(bb_kw.get("alpha_mc", 0.025)),
        mc_bce_w=float(bb_kw.get("mc_bce_w", 0.05)),
        use_beh_history=bool(bb_kw.get("use_beh_history", True)),
        require_quantiles=True,
        use_v2_signals=bool(bb_kw.get("use_v2_signals", True)),
        procrustes_q_path=str(bb_kw.get("procrustes_q_path", DEFAULT_PROCRUSTES_Q)),
        use_procrustes_coords=bool(bb_kw.get("use_procrustes_coords", True)),
        procrustes_coord_manifolds=tuple(int(i) for i in bb_kw.get("procrustes_coord_manifolds", (0,))),
        procrustes_manifolds=tuple(str(x) for x in bb_kw.get("procrustes_manifolds", ("beh1",))),
        sync_input_masks=bool(bb_kw.get("sync_input_masks", True)),
        chunk_k=int(bb_kw.get("chunk_k", 32)),
        rdrop_cd_w=0.0,
        rdrop_cd_frac=float(bb_kw.get("rdrop_cd_frac", 0.2)),
        rdrop_temp=float(bb_kw.get("rdrop_temp", 1.0)),
        overrides={
            "description": (
                "TabM-PLR v3 fast 0%-live_fresh, 0%-KD + m1_feats (128d cold-kNN) + "
                "Procrustes(beh1) + v2_signals + synced_masks + MC(0.025/0.05) + "
                "grad_ckpt=False + rdrop_cd_w=0.0 + cells=20000 + max_b=256 + 1.5ep (seed 7091)."
            ),
            "extra_features": clean_extras,
            "loss.distill_w": 0.0,
            "loss.teacher_path": "",
            "model.grad_ckpt": False,
            "data.cells": 20000,
            "data.max_b": 256,
            "train.epochs": 1.5,
            "train.eval_every": 12000,
            "train.ckpt_every": 12000,
            "train.seed": 7091,
            "eval.regimes": ["L", "G", "P", "PrealOLD", "PrealGAP"],
            "eval.eval_test": True,
        },
    )
    cfg.validate()
    dst = out_dir / f"{tag}.json"
    cfg.to_json(dst)
    return [dst]


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Generate Moonshot TabM-PLR MS-1/MS-5 configs.")
    ap.add_argument("--wave", choices=("all", "v1", "v2", "v3", "ms5"), default="all")
    args = ap.parse_args()
    paths: List[Path] = []
    if args.wave in ("all", "v1"):
        paths.extend(generate_ms1_tabm_configs())
    if args.wave in ("all", "v2"):
        paths.extend(generate_ms1_tabm_v2_configs())
    if args.wave in ("all", "v3"):
        paths.extend(generate_ms1_tabm_v3_configs())
    if args.wave in ("all", "ms5"):
        paths.extend(generate_ms5_tabm_nolf_fast_configs())
    for p in paths:
        print(f"Wrote {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
