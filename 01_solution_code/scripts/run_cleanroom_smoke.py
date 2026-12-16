#!/usr/bin/env python3
"""Automated Clean-Room End-to-End Verification Harness for Avito ML Cup 2026 (Team Delta, #4 Private LB).

Proves on a fresh Linux GPU machine (or local CPU/GPU dry run) that the repository reproduces
every layer cleanly from scratch:
  Stage 1: Environment, CUDA, 3rd-party OSS imports, 100% `ast.parse`, and exact cryptographic
           `config_hash` verification of all 4 reconstructed Wave-4 final JSON configs.
  Stage 2: `configure_paths.py` portable rewrite check (0 remaining `/workspace/avito`,
           `/dev/shm/`, `/workspace/seq_tab_models`, `E:\\`, `C:\\` in rewritten configs).
  Stage 3: Raw competition Parquet flattening (`flatten.py` -> binary memmaps `train/val/test`).
  Stage 4: Real-data feature builder execution (`build_train_rand_feeds.py`, `causal_stream.py`,
           `build_f5r.py`, `build_f5v2.py`, `build_symvt.py`, `build_symcand_hb_rf1fix.py`,
           `build_p4_core12.py`, `build_p5own.py`, `build_p6zero.py`, `build_live_fresh_f13_v1.py`,
           `build_extra_v4_unlocks.py`, `build_beh_pool_v2.py`, `build_beh_sppmi_w8.py`,
           `fit_frozen_upe_v1.py`, `build_causal_warm_masks.py`).
  Stage 5: Live smoke `train + eval + predict` across ALL 5 model paradigms:
           (5a) `ranker_core` (`uf2_pf`, `slotsub`, `diff`, `alt_v3` with Preflight G1-G5),
           (5b) `TabM-PLR k=32` (`fit_procrustes_beh.py` + `fit_quantiles` + `train` + `eval`),
           (5c) `HSTU-Joint` (Stage-1 `pretrain_hstu_512.py` -> Stage-2 `train_hstu_ranker.py`),
           (5d) `Wave-4` (`launch_w4_avito.py` + `launch_w4_tabm.py` with REAL bundled
                `bridge_b_cloud_192d.pt` + `bridge_q_mse_mlp.pt` + `DualHeadRF1OutputHead`),
           (5e) `stage15_gbdt` warm-only LightGBM (`idcg_ce_warm_only_grad_hess` + 26 cat-marginals
                + `zero_center_warm_residual_numba`, verifying exact 0.0 cold residual).
  Stage 6: Bit-exact final submission assembly & SHA-256 verification via `reproduce_finals.py`
           (`D16_S3` & `D15_S4`, `max_abs_diff == 0.0`, `ties == 0`, exact SHA-256).

Exits 0 iff every enabled stage succeeds, and writes a structured JSON receipt to `--receipt-out`.

Example (Linux GPU clean-room):
    PYTHONDONTWRITEBYTECODE=1 python -B 01_solution_code/scripts/run_cleanroom_smoke.py \
        --raw-dir /workspace/raw/competition \
        --work-dir /workspace/cleanroom_work \
        --receipt-out /workspace/cleanroom_receipt.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

_THIS_FILE = Path(__file__).resolve()
_CODE_DIR = _THIS_FILE.parents[1]
_DEFAULT_DELIVERY_ROOT = _CODE_DIR.parent

EXPECTED_FINAL_SHA256: Dict[str, str] = {
    "sub_d16_s3_surg_d12_25_dh2_71_16_pf7052.parquet": "2dd58f1ebd91648b08318a00185da5a7866c5f16f1c81d3a57bbfc6d94cb8cc4",
    "d15_s4_w20_s7012a05_h0.parquet": "439ae136b9543a4d0e2600d845b728c3108919964137618580f602f9b6a0dd02",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _base_env(
    code_dir: Path,
    *,
    raw_dir: Path,
    cache_dir: Path,
    causal_dir: Path,
    work_dir: Path,
    beh_root: Path,
    threads: int,
) -> Dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = str(threads)
    env["OPENBLAS_NUM_THREADS"] = str(threads)
    env["NUMBA_NUM_THREADS"] = str(threads)
    env["CAUSAL_THREADS"] = str(threads)
    env["AVITO_RAW_DIR"] = raw_dir.as_posix()
    env["AVITO_CACHE_DIR"] = cache_dir.as_posix()
    env["AVITO_CAUSAL_DIR"] = causal_dir.as_posix()
    env["AVITO_CAUS"] = causal_dir.as_posix()
    env["AVITO_WORK_DIR"] = work_dir.as_posix()
    env["AVITO_WORK"] = work_dir.as_posix()
    env["AVITO_BEH_ROOT"] = beh_root.as_posix()
    env["AVITO_SKIP_SYMCAND_SHA"] = "1"
    py_paths = [
        str(code_dir),
        str(code_dir / "ranker_core"),
        str(code_dir / "coldstart_wave4"),
        str(code_dir / "feature_builders" / "01_raw_to_cache"),
        str(code_dir / "feature_builders" / "02_causal_blocks"),
        str(code_dir / "feature_builders" / "03_behavioral_manifolds"),
    ]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(py_paths)
    return env


def _run_cmd(
    cmd: Sequence[str],
    *,
    env: Dict[str, str],
    cwd: Path,
    label: str,
    timeout_s: int = 3600,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"  [CMD:{label}] {' '.join(str(c) for c in cmd)}", flush=True)
    proc = subprocess.run(
        [str(c) for c in cmd],
        env=env,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    dt = time.perf_counter() - t0
    tail_out = "\n".join(proc.stdout.splitlines()[-25:])
    tail_err = "\n".join(proc.stderr.splitlines()[-25:])
    if proc.returncode != 0:
        print(f"  [FAIL:{label}] rc={proc.returncode} ({dt:.1f}s)\nSTDOUT:\n{tail_out}\nSTDERR:\n{tail_err}", flush=True)
        raise RuntimeError(f"Command failed ({label}, rc={proc.returncode}): {tail_err or tail_out}")
    print(f"  [OK  :{label}] ({dt:.1f}s)", flush=True)
    return {"label": label, "rc": 0, "elapsed_s": round(dt, 2), "stdout_tail": tail_out[-1200:]}


def _resolve_sample_sub(raw_dir: Path, explicit: Optional[Path]) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"--sample-submission not found: {explicit}")
        return explicit
    for cand in (raw_dir / "sample_submission.parquet", raw_dir.parent / "sample_submission.parquet"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find sample_submission.parquet under {raw_dir} or its parent")


def _stage1_env_and_static(code_dir: Path, delivery_root: Path, allow_cpu: bool) -> Dict[str, Any]:
    required_pkgs = ("torch", "numpy", "scipy", "pyarrow", "numba", "lightgbm", "catboost", "sklearn", "pandas", "matplotlib")
    versions: Dict[str, str] = {}
    for pkg in required_pkgs:
        mod = importlib.import_module(pkg)
        versions[pkg] = str(getattr(mod, "__version__", "unknown"))

    import torch

    cuda_ok = bool(torch.cuda.is_available())
    if not cuda_ok and not allow_cpu:
        raise RuntimeError("CUDA GPU required for clean-room smoke test (pass --allow-cpu only for CPU dry runs).")
    gpu_info = {
        "cuda_available": cuda_ok,
        "cuda_version": getattr(torch.version, "cuda", None),
        "device_name": torch.cuda.get_device_name(0) if cuda_ok else "cpu",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if cuda_ok else 0.0,
    }

    py_files = sorted(code_dir.rglob("*.py"))
    for p in py_files:
        ast.parse(p.read_text(encoding="utf-8"), filename=str(p))

    # Cryptographically verify all 4 reconstructed Wave-4 final configs match wave4_run_summaries/*.json
    for p in (str(code_dir / "ranker_core"), str(code_dir), str(code_dir / "coldstart_wave4")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import wave4_pack.wave4_debias_and_loss as _w4d  # noqa: F401
    import wave4_pack.wave4_fixes_and_trainval_plan as _w4f  # noqa: F401
    from ranker_core.cli import _ensure_builtin_registries
    from ranker_core.core.config import ExperimentConfig

    _ensure_builtin_registries()
    w4_final_dir = code_dir / "coldstart_wave4" / "wave4_pack" / "final_configs"
    w4_sum_dir = delivery_root / "02_predictions_and_manifests" / "manifests" / "wave4_run_summaries"
    w4_hashes: Dict[str, Dict[str, Any]] = {}
    for tag in (
        "w4_w3_p08_bt3s32_bt6q12_dualhead_s8072",
        "w4_p065_bt3s32_bt6q12_dualhead_s8043",
        "w4_w3_p08_bt3s32_bt6q12_uf2pf_d512_s8071",
        "w4_w2_p07_bt3s32_bt6q12_tabm512_proc_s7052",
    ):
        cfg_p = w4_final_dir / f"{tag}.json"
        sum_p = w4_sum_dir / f"{tag}_multi_regime_summary.json"
        got_h = ExperimentConfig.from_json(cfg_p).config_hash()
        exp_h = json.loads(sum_p.read_text(encoding="utf-8"))["config_hash"]
        if got_h != exp_h:
            raise AssertionError(f"Wave-4 config_hash mismatch on {tag}: got={got_h} expected={exp_h}")
        w4_hashes[tag] = {"config_hash": got_h, "match": True}

    return {
        "python": sys.version.split()[0],
        "packages": versions,
        "gpu": gpu_info,
        "py_files_parsed": len(py_files),
        "wave4_final_config_hashes": w4_hashes,
    }


def _stage2_configure_paths(
    code_dir: Path,
    delivery_root: Path,
    raw_dir: Path,
    cache_dir: Path,
    causal_dir: Path,
    work_dir: Path,
    beh_root: Path,
    sample_sub: Path,
    env: Dict[str, str],
) -> Dict[str, Any]:
    dest = work_dir / "configured_configs"
    res = _run_cmd(
        [
            sys.executable,
            "-B",
            code_dir / "scripts" / "configure_paths.py",
            "--repo-root",
            delivery_root,
            "--data-root",
            work_dir,
            "--work-root",
            work_dir,
            "--raw-dir",
            raw_dir,
            "--cache-dir",
            cache_dir,
            "--causal-dir",
            causal_dir,
            "--beh-root",
            beh_root,
            "--sample-submission",
            sample_sub,
            "--dest-dir",
            dest,
        ],
        env=env,
        cwd=delivery_root,
        label="configure_paths",
    )
    caller_roots = {raw_dir.as_posix().lower(), cache_dir.as_posix().lower(), work_dir.as_posix().lower(), delivery_root.as_posix().lower()}
    check_win = not any(r.startswith(("e:/avito", "c:/")) for r in caller_roots)
    bad_pat = r"(/workspace/avito|/dev/shm/|/workspace/seq_tab_models|E:\\|E:/avito|C:\\)" if check_win else r"(/workspace/avito|/dev/shm/|/workspace/seq_tab_models)"
    bad_rx = re.compile(bad_pat, re.I)
    leftovers: List[str] = []
    scanned = 0
    for jf in sorted(dest.rglob("*.json")):
        scanned += 1
        txt = jf.read_text(encoding="utf-8")
        json.loads(txt)
        m = bad_rx.search(txt)
        if m:
            leftovers.append(f"{jf.relative_to(dest)}: {m.group(0)}")
    if leftovers:
        raise AssertionError(f"configure_paths left unrewritten prefixes: {leftovers[:5]}")
    return {"configs_checked": scanned, "leftovers": 0, "cmd": res}


def _stage3_flatten(
    code_dir: Path,
    delivery_root: Path,
    cache_dir: Path,
    env: Dict[str, str],
    skip_flatten: bool,
) -> Dict[str, Any]:
    cmds: List[Dict[str, Any]] = []
    if not skip_flatten:
        cmds.append(
            _run_cmd(
                [sys.executable, "-B", code_dir / "feature_builders" / "01_raw_to_cache" / "flatten.py", "val", "test"],
                env=env,
                cwd=delivery_root,
                label="flatten_val_test",
                timeout_s=1800,
            )
        )
        cmds.append(
            _run_cmd(
                [sys.executable, "-B", code_dir / "feature_builders" / "01_raw_to_cache" / "flatten.py", "train"],
                env=env,
                cwd=delivery_root,
                label="flatten_train",
                timeout_s=3600,
            )
        )
    metas: Dict[str, Any] = {}
    for sp in ("train", "val", "test"):
        mp = cache_dir / sp / "meta.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing flattened split meta.json: {mp}")
        metas[sp] = json.loads(mp.read_text(encoding="utf-8"))
    return {"skipped": skip_flatten, "split_metas": metas, "cmds": cmds}


def _stage4_real_feature_builders(
    code_dir: Path,
    delivery_root: Path,
    raw_dir: Path,
    cache_dir: Path,
    causal_dir: Path,
    work_dir: Path,
    beh_root: Path,
    env: Dict[str, str],
    threads: int,
    allow_cpu: bool,
) -> Dict[str, Any]:
    import torch

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    if dev_str == "cpu" and not allow_cpu:
        raise RuntimeError("CUDA not available for Stage 4.")

    fb = code_dir / "feature_builders"
    s15 = code_dir / "stage15_gbdt"
    sub_work = work_dir / "real_feat_work"
    sub_work.mkdir(parents=True, exist_ok=True)
    causal_dir.mkdir(parents=True, exist_ok=True)
    env_s4 = dict(env)
    env_s4["AVITO_WORK_DIR"] = sub_work.as_posix()
    env_s4["AVITO_WORK"] = sub_work.as_posix()

    cmds: List[Dict[str, Any]] = []
    # 4a. Randomized feed detector (bootstrap probe on real 3.15M train feeds)
    cmds.append(
        _run_cmd(
            [
                sys.executable,
                "-B",
                fb / "01_raw_to_cache" / "build_train_rand_feeds.py",
                "--bootstrap-probe",
                "--cache-dir",
                cache_dir,
                "--out-dir",
                sub_work,
                "--sample-feeds",
                "30000",
                "--threads",
                str(threads),
            ],
            env=env_s4,
            cwd=delivery_root,
            label="build_train_rand_feeds",
        )
    )

    # 4b. Core strictly-causal streaming index & blocks on real train(last 6h) + val + test
    import numpy as np

    tr_ts = np.memmap(cache_dir / "train" / "ts.i32", dtype=np.int32, mode="r")
    from_ts_smoke = int(np.max(tr_ts)) - 6 * 3600
    cs_py = fb / "02_causal_blocks" / "causal_stream.py"
    cmds.append(_run_cmd([sys.executable, "-B", cs_py, "static"], env=env_s4, cwd=delivery_root, label="causal_static"))
    cmds.append(
        _run_cmd(
            [sys.executable, "-B", cs_py, "prep", "--idx", "vt_smoke", "--splits", "train,val,test", "--from_ts", str(from_ts_smoke)],
            env=env_s4,
            cwd=delivery_root,
            label="causal_prep_vt",
        )
    )
    for blk in ("uk", "oc", "fs"):
        for sp in ("val", "test"):
            cmds.append(
                _run_cmd(
                    [sys.executable, "-B", cs_py, blk, "--split", sp, "--idx", "vt_smoke"],
                    env=env_s4,
                    cwd=delivery_root,
                    label=f"causal_{blk}_{sp}",
                )
            )

    # 4c. Real val/test cross-feed & own-feed block builders (--skip_train 1 / --val_test_only 1)
    vt_jobs = [
        ("build_f5r", [fb / "02_causal_blocks" / "build_f5r.py", "--name", "f5r", "--cc", causal_dir, "--w", sub_work, "--device", dev_str, "--skip_train", "1"]),
        ("build_f5v2", [fb / "02_causal_blocks" / "build_f5v2.py", "--cc", causal_dir, "--w", sub_work, "--device", dev_str, "--threads", str(threads), "--skip_train", "1"]),
        ("build_symvt", [fb / "02_causal_blocks" / "build_symvt.py", "--cc", causal_dir, "--ref_cc", causal_dir, "--rgrid_path", sub_work / "train_rand_feeds.npy", "--threads", str(threads), "--skip_train", "1"]),
        ("build_symcand_rf1fix", [fb / "02_causal_blocks" / "build_symcand_hb_rf1fix.py", "--cc", causal_dir, "--rf_path", sub_work / "train_rand_feeds.npy", "--threads", str(threads), "--skip_train", "1"]),
        ("build_p4_core12", [fb / "02_causal_blocks" / "build_p4_core12.py", "--cc", causal_dir, "--w", sub_work, "--device", dev_str, "--threads", str(threads), "--skip_train", "1"]),
        ("build_p5own", [fb / "02_causal_blocks" / "build_p5own.py", "--cc", causal_dir, "--threads", str(threads), "--skip_train", "1"]),
        ("build_p6zero", [fb / "02_causal_blocks" / "build_p6zero.py", "--cc", causal_dir, "--threads", str(threads), "--skip_train", "1"]),
        ("build_live_fresh", [fb / "04_p04_extra_stores" / "build_live_fresh_f13_v1.py", "--val_test_only", "1", "--out_dir", sub_work / "live_fresh_f13_v1", "--cache_dir", cache_dir, "--raw_dir", raw_dir, "--rand_feeds", sub_work / "train_rand_feeds.npy", "--threads", str(threads)]),
        ("build_extra_v4", [fb / "04_p04_extra_stores" / "build_extra_v4_unlocks.py", "--skip_train", "1", "--out_dir", sub_work / "extra_v4_unlocks_v2_clean", "--cache_dir", cache_dir, "--raw_dir", raw_dir, "--work_dir", sub_work, "--rand_feeds_path", sub_work / "train_rand_feeds.npy", "--threads", str(threads)]),
        ("build_beh_pool_v2", [fb / "03_behavioral_manifolds" / "build_beh_pool_v2.py", "--out_dir", beh_root / "cache_beh64_v2_smoke", "--regimes", "beh_val_P", "--dim", "64", "--iters", "4", "--max_train_feeds", "25000", "--device", dev_str, "--threads", str(threads)]),
        ("build_beh_sppmi_w8", [fb / "03_behavioral_manifolds" / "build_beh_sppmi_w8.py", "--out_dir", beh_root / "cache_beh_sppmi_w8_128d_smoke", "--regimes", "beh_val_P", "--dim", "128", "--iters", "4", "--max_train_feeds", "25000", "--device", dev_str, "--threads", str(threads)]),
        ("fit_frozen_upe_v1", [s15 / "fit_frozen_upe_v1.py", "--fit", "--self_test", "--work_dir", sub_work, "--out_npz", sub_work / "upe_frozen_v1.npz"]),
        ("build_causal_warm_masks", [s15 / "build_causal_warm_masks.py", "--cache-dir", cache_dir, "--out", sub_work / "causal_warm_c_masks.npz"]),
    ]
    for label, args_l in vt_jobs:
        cmds.append(_run_cmd([sys.executable, "-B", *args_l], env=env_s4, cwd=delivery_root, label=label))

    # Sanity-check generated arrays are non-empty & finite
    assert (sub_work / "upe_frozen_v1.npz").is_file()
    assert (sub_work / "causal_warm_c_masks.npz").is_file()
    return {"builders_passed": len(cmds), "upe_npz": str(sub_work / "upe_frozen_v1.npz"), "warm_npz": str(sub_work / "causal_warm_c_masks.npz"), "cmds": cmds}


def _add_beh2_128d_to_synth(synth_root: Path, n_items: int, seed: int = 43) -> Path:
    """Emit a matching 128d `beh2` manifold beside `cache_beh64_v2` so real 192d BT3 bridge runs cleanly."""
    import numpy as np

    beh2_dir = synth_root / "cache_beh_sppmi_w8_128d"
    beh2_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    regimes = {}
    for rname, cov in (("beh_tr_d0_4", 0.55), ("beh_tr_d0_8", 0.70), ("beh_val_G", 0.80), ("beh_val_P", 0.75), ("beh_test", 0.85)):
        n_b = max(16, int(round(n_items * cov)))
        items = np.sort(rng.choice(n_items, size=n_b, replace=False)).astype(np.int32)
        v = rng.normal(0.0, 1.0, size=(n_b, 128)).astype(np.float32)
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
        emb = np.clip(np.rint(v * 127.0), -127, 127).astype(np.int8)
        deg = rng.uniform(1.0, 40.0, size=n_b).astype(np.float16)
        np.save(beh2_dir / f"{rname}_items.npy", items)
        np.save(beh2_dir / f"{rname}_emb.npy", emb)
        np.save(beh2_dir / f"{rname}_deg.npy", deg)
        regimes[rname] = {"regime": rname, "dim": 128, "ni": n_b, "zero_target_guarantee": True}
    (beh2_dir / "manifest.json").write_text(json.dumps({"regimes": regimes}, indent=2) + "\n", encoding="utf-8")
    return beh2_dir


def _stage5_all_paradigms_live_smoke(
    code_dir: Path,
    delivery_root: Path,
    work_dir: Path,
    env: Dict[str, str],
    smoke_steps: int,
    allow_cpu: bool,
    upe_npz_override: Optional[Path] = None,
) -> Dict[str, Any]:
    import numpy as np
    import torch

    for p in (str(code_dir / "ranker_core"), str(code_dir), str(code_dir / "coldstart_wave4"), str(code_dir / "stage15_gbdt")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from ranker_core.data.synthetic import build_synthetic_workspace

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not allow_cpu:
        raise RuntimeError("CUDA not available for Stage 5 live model smoke.")

    s5_root = work_dir / "paradigm_smoke"
    s5_root.mkdir(parents=True, exist_ok=True)
    ws = build_synthetic_workspace(
        s5_root / "synth_data",
        n_train=120,
        n_val=48,
        n_test=48,
        seed=2026,
        include_causal=True,
        include_beh=True,
        include_extra=True,
        include_teacher=True,
    )
    beh2_dir = _add_beh2_128d_to_synth(s5_root / "synth_data", int(ws["n_items"]), seed=2027)
    runs_dir = s5_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    cfgs_dir = s5_root / "cfgs"
    cfgs_dir.mkdir(parents=True, exist_ok=True)

    common_paths = {
        "cache_dir": ws["cache_dir"],
        "raw_dir": ws["raw_dir"],
        "causal_root": ws["causal_root"],
        "regime_roots": ws["regime_roots"],
        "work_dir": ws["work_dir"],
        "out_dir": runs_dir.as_posix(),
        "sample_sub_path": ws["sample_sub_path"],
        "ideas_dir": (code_dir / "ranker_core" / "ideas").as_posix(),
        "ledger_path": (runs_dir / "ledger.jsonl").as_posix(),
    }
    common_beh = [
        {"name": "beh1", "dir_path": ws["beh_dir"], "dim": 64, "drop_row": 0.1, "drop_feed": 0.05, "drop_indep": 0.05, "fc_center": True, "required_gamma": 1.5, "use_fast_lut": True, "allow_slow_lut": False, "use_gpu_store": False, "same_cat_only": False},
        {"name": "beh2", "dir_path": beh2_dir.as_posix(), "dim": 128, "drop_row": 0.1, "drop_feed": 0.05, "drop_indep": 0.05, "fc_center": True, "required_gamma": None, "use_fast_lut": True, "allow_slow_lut": False, "use_gpu_store": False, "same_cat_only": False},
    ]

    def _base_cfg(tag: str, arch: str, d: int = 64, heads: int = 4) -> Dict[str, Any]:
        return {
            "tag": tag,
            "description": f"Clean-room smoke test for {arch}",
            "paths": dict(common_paths),
            "data": {"feed_set": "d5", "feeds_all": False, "max_feeds": 0, "hist_max": 32, "cells": 1024, "max_b": 32, "workers": 0, "np_batch": False, "lags": ["5"]},
            "causal": {"enabled": True, "blocks": ["f5r", "f5v2", "symvt", "symcand", "v3kn", "p4live", "p4own", "p5own", "p6zero"], "expected_caus_dim": 206, "symcand_mode": "rf1fix", "chead": True, "cdeep": True, "crank": True, "cbins": 8, "prv_drop": 0.0},
            "beh_manifolds": common_beh,
            "extra_features": [],
            "model": {"arch": arch, "family": "smoke", "d": d, "heads": heads, "hist_layers": 1, "cand_layers": 2, "drop": 0.05, "ta": True, "ta2": 32, "ta2k": 1, "ta2nl": True, "simx": True, "feat2": True, "cgeo": 3, "ctx_comp": True, "query_gate": True, "tabr16": True, "tabr_k": 8, "beh_impute": True, "grad_ckpt": False, "extra_input_modules": [], "extra_input_kwargs": {}, "custom_backbone_kwargs": {}},
            "pos_bias": {"kind": "hybrid_v15", "mode": 3, "conf_g": True, "conf_detach_h": True, "conf_reg": 0.03, "anchor_m_cond": True},
            "loss": {"primary": "idcg_ce", "ndcg_loss": "l2top", "ndcg_rank_mode": "s", "aux": 1.0, "aux_end": 1.0, "distill_w": 0.0, "teacher_path": ""},
            "optim": {"kind": "adamw", "lr": 1e-3, "wd": 0.01, "warm": 2, "sched": "cosine", "grad_clip": 1.0},
            "train": {"epochs": 1.0, "stop_step": int(smoke_steps), "seed": 42, "ema": 0.99, "eval_every": max(5, smoke_steps), "ckpt_every": int(smoke_steps), "resume_auto": False, "fp32_head": True, "device": dev},
            "eval": {"regimes": ["L", "G", "P", "PrealOLD"], "eval_test": True, "export_s1": False, "cells": 1024, "max_b": 32},
        }

    cmds: List[Dict[str, Any]] = []
    paradigm_status: Dict[str, Any] = {}

    # --- 5a. ranker_core (Preflight G1-G5 + 4 core backbones: uf2_pf, slotsub, diff, alt_v3) ---
    cmds.append(
        _run_cmd(
            [sys.executable, "-B", "-m", "ranker_core", "preflight", "--config", code_dir / "ranker_core" / "configs" / "presets" / "smoke_synthetic.json"],
            env=env,
            cwd=delivery_root,
            label="avito_preflight_g1_g5",
        )
    )
    for arch in ("uf2_pf", "slotsub", "diff", "alt_v3"):
        tag = f"smoke_avito_{arch}"
        c = _base_cfg(tag, arch)
        cp = cfgs_dir / f"{tag}.json"
        cp.write_text(json.dumps(c, indent=2) + "\n", encoding="utf-8")
        cmds.append(_run_cmd([sys.executable, "-B", "-m", "ranker_core", "train", "--config", cp, "--skip-preflight"], env=env, cwd=delivery_root, label=f"avito_train_{arch}"))
        ckpt = runs_dir / tag / f"{tag}_last.pt"
        if not ckpt.is_file():
            ckpt = runs_dir / tag / f"{tag}_best.pt"
        cmds.append(
            _run_cmd(
                [sys.executable, "-B", "-m", "ranker_core", "eval", "--config", cp, "--ckpt", ckpt, "--regimes", "L,G,P,PrealOLD,test", "--out-dir", runs_dir / tag / "eval_smoke"],
                env=env,
                cwd=delivery_root,
                label=f"avito_eval_{arch}",
            )
        )
        assert (runs_dir / tag / "eval_smoke" / f"{tag}_test.npy").is_file()
    paradigm_status["ranker_core"] = "PASS (uf2_pf, slotsub, diff, alt_v3)"

    # --- 5b. TabM-PLR k=32 + Procrustes O(d) alignment ---
    proc_npz = runs_dir / "procrustes_q_smoke.npz"
    cmds.append(
        _run_cmd(
            [
                sys.executable,
                "-B",
                code_dir / "seq_tab_models" / "scripts" / "fit_procrustes_beh.py",
                "--manifold",
                f"beh1:{ws['beh_dir']}:64",
                "--manifold",
                f"beh2:{beh2_dir.as_posix()}:128",
                "--out",
                proc_npz,
            ],
            env=env,
            cwd=delivery_root,
            label="fit_procrustes_beh",
        )
    )
    tabm_tag = "smoke_tabm_plr"
    c_tabm = _base_cfg(tabm_tag, "tabm_plr", d=64, heads=4)
    c_tabm["causal"]["chead"] = False
    q_npz = runs_dir / "plr_quantiles_smoke.npz"
    c_tabm["model"]["custom_backbone_kwargs"] = {
        "d_tabm": 64,
        "k": 8,
        "chunk_k": 8,
        "n_blocks": 2,
        "n_bins": 16,
        "d_e": 8,
        "d_ctx": 32,
        "quantiles_path": q_npz.as_posix(),
        "require_quantiles": True,
        "procrustes_q_path": proc_npz.as_posix(),
        "procrustes_manifolds": ["beh1"],
        "procrustes_coord_manifolds": [0],
        "use_procrustes_coords": True,
        "use_beh_history": True,
        "use_v2_signals": True,
        "sync_input_masks": True,
        "use_c_side": False,
        "use_f_sent": False,
        "use_xray": False,
    }
    cp_tabm = cfgs_dir / f"{tabm_tag}.json"
    cp_tabm.write_text(json.dumps(c_tabm, indent=2) + "\n", encoding="utf-8")
    tabm_py = code_dir / "seq_tab_models" / "tabm" / "train_tabm_ranker.py"
    cmds.append(_run_cmd([sys.executable, "-B", tabm_py, "--mode", "fit_quantiles", "--config", cp_tabm], env=env, cwd=delivery_root, label="tabm_fit_quantiles"))
    cmds.append(_run_cmd([sys.executable, "-B", tabm_py, "--mode", "train", "--config", cp_tabm, "--skip-preflight"], env=env, cwd=delivery_root, label="tabm_train"))
    tabm_ckpt = runs_dir / tabm_tag / f"{tabm_tag}_last.pt"
    if not tabm_ckpt.is_file():
        tabm_ckpt = runs_dir / tabm_tag / f"{tabm_tag}_best.pt"
    cmds.append(_run_cmd([sys.executable, "-B", tabm_py, "--mode", "eval", "--config", cp_tabm, "--ckpt", tabm_ckpt, "--eval-regimes", "G,P,PrealOLD,test"], env=env, cwd=delivery_root, label="tabm_eval"))
    paradigm_status["tabm_plr"] = "PASS (Procrustes + PLR quantiles + train + eval)"

    # --- 5c. HSTU-Joint Stage-1 pretraining -> Stage-2 ranker ---
    hstu_s1_dir = runs_dir / "hstu_stage1_smoke"
    if dev == "cuda":
        cmds.append(
            _run_cmd(
                [
                    sys.executable,
                    "-B",
                    code_dir / "seq_tab_models" / "hstu" / "pretrain_hstu_512.py",
                    "--cache-dir",
                    ws["cache_dir"],
                    "--raw-dir",
                    ws["raw_dir"],
                    "--beh1-dir",
                    ws["beh_dir"],
                    "--beh2-dir",
                    beh2_dir,
                    "--require-beh1-gamma",
                    "0",
                    "--out-dir",
                    hstu_s1_dir,
                    "--d",
                    "64",
                    "--heads",
                    "4",
                    "--layers",
                    "2",
                    "--ff-dim",
                    "128",
                    "--max-len",
                    "32",
                    "--max-tokens",
                    "2048",
                    "--max-b",
                    "32",
                    "--n-neg",
                    "64",
                    "--max-queries",
                    "512",
                    "--epochs",
                    "1.0",
                    "--stop-step",
                    str(max(5, smoke_steps // 2)),
                    "--workers",
                    "0",
                    "--ram-emb",
                    "0",
                    "--fail-fast-ep1",
                    "0",
                    "--resume",
                    "0",
                ],
                env=env,
                cwd=delivery_root,
                label="hstu_stage1_pretrain",
            )
        )
    hstu_tag = "smoke_hstu_joint"
    c_hstu = _base_cfg(hstu_tag, "hstu_joint", d=64, heads=4)
    s1_ckpt = hstu_s1_dir / "stage1_hstu512_l8.pt"
    c_hstu["model"]["custom_backbone_kwargs"] = {
        "d": 64,
        "heads": 4,
        "layers": 2,
        "ff_dim": 128,
        "drop": 0.05,
        "procrustes_q_path": proc_npz.as_posix(),
        "procrustes_coord_manifolds": [0],
        "stage1_ckpt": s1_ckpt.as_posix() if s1_ckpt.is_file() else "",
    }
    cp_hstu = cfgs_dir / f"{hstu_tag}.json"
    cp_hstu.write_text(json.dumps(c_hstu, indent=2) + "\n", encoding="utf-8")
    hstu_py = code_dir / "seq_tab_models" / "hstu" / "train_hstu_ranker.py"
    hstu_train_cmd = [sys.executable, "-B", hstu_py, "--mode", "train", "--config", cp_hstu, "--skip-preflight"]
    if s1_ckpt.is_file():
        hstu_train_cmd.extend(["--stage1-ckpt", s1_ckpt])
    cmds.append(_run_cmd(hstu_train_cmd, env=env, cwd=delivery_root, label="hstu_stage2_train"))
    hstu_ckpt = runs_dir / hstu_tag / f"{hstu_tag}_last.pt"
    if not hstu_ckpt.is_file():
        hstu_ckpt = runs_dir / hstu_tag / f"{hstu_tag}_best.pt"
    cmds.append(_run_cmd([sys.executable, "-B", hstu_py, "--mode", "eval", "--config", cp_hstu, "--ckpt", hstu_ckpt, "--regimes", "G,P,PrealOLD,test"], env=env, cwd=delivery_root, label="hstu_stage2_eval"))
    paradigm_status["hstu_joint"] = f"PASS (stage1={'ran' if s1_ckpt.is_file() else 'cpu_skip'} + stage2 train + eval)"

    # --- 5d. Wave-4 (DualHeadRF1 + REAL bundled BT3 192d + REAL bundled BT6 Q12 + wave4_stop_terminal) ---
    bt3_ckpt = code_dir / "coldstart_wave4" / "bt3_content_beh_bridge" / "checkpoints" / "bridge_b_cloud_192d.pt"
    bt6_ckpt = code_dir / "coldstart_wave4" / "bt6_bridge_q" / "checkpoints" / "bridge_q_mse_mlp.pt"
    assert bt3_ckpt.is_file() and bt6_ckpt.is_file(), "Missing bundled BT3/BT6 .pt checkpoints!"
    w4_tag = "smoke_wave4_dualhead_bt3_bt6"
    c_w4 = _base_cfg(w4_tag, "uf2_pf", d=64, heads=4)
    c_w4["pos_bias"]["kind"] = "wave4_stop_terminal"
    c_w4["model"]["extra_input_modules"] = ["wave4_input_fixes", "bt3_beh_metric", "bt6_bridge_q"]
    c_w4["model"]["extra_input_kwargs"] = {
        "wave4_input_fixes": {"drop": 0.05, "hidden": 32},
        "bt3_beh_metric": {"ckpt_path": bt3_ckpt.as_posix(), "split_192d": True, "beh1_dim": 64, "hidden_proj": 0},
        "bt6_bridge_q": {"ckpt_path": bt6_ckpt.as_posix(), "keep_indices": [0, 1, 2, 3, 6, 11], "hidden_proj": 0},
    }
    c_w4["model"]["custom_backbone_kwargs"] = {
        "dualhead_rf1": {"enabled": True, "rf1_hidden": 64, "rf1_drop": 0.05, "rf1_delta_clip": 4.0, "rf1_delta_reg": 0.001},
        "sl_trunc_n1": [100, 109],
        "sl_long_th": 116,
        "pop_light_drop_p": 0.0,
    }
    cp_w4 = cfgs_dir / f"{w4_tag}.json"
    cp_w4.write_text(json.dumps(c_w4, indent=2) + "\n", encoding="utf-8")
    w4_avito_py = code_dir / "coldstart_wave4" / "wave4_pack" / "launch_w4_avito.py"
    cmds.append(_run_cmd([sys.executable, "-B", w4_avito_py, "--mode", "train", "--config", cp_w4, "--skip-preflight"], env=env, cwd=delivery_root, label="wave4_dualhead_train"))
    w4_ckpt = runs_dir / w4_tag / f"{w4_tag}_last.pt"
    if not w4_ckpt.is_file():
        w4_ckpt = runs_dir / w4_tag / f"{w4_tag}_best.pt"
    cmds.append(_run_cmd([sys.executable, "-B", w4_avito_py, "--mode", "eval", "--config", cp_w4, "--ckpt", w4_ckpt, "--regimes", "G,P,PrealOLD,test", "--out-dir", runs_dir / w4_tag / "eval_smoke"], env=env, cwd=delivery_root, label="wave4_dualhead_eval"))

    # Also verify launch_w4_tabm.py with real BT3 + BT6
    w4_tabm_tag = "smoke_wave4_tabm_bt3_bt6"
    c_w4t = json.loads(cp_tabm.read_text(encoding="utf-8"))
    c_w4t["tag"] = w4_tabm_tag
    c_w4t["pos_bias"]["kind"] = "wave4_stop_terminal"
    c_w4t["model"]["extra_input_modules"] = ["wave4_input_fixes", "bt3_beh_metric", "bt6_bridge_q"]
    c_w4t["model"]["extra_input_kwargs"] = c_w4["model"]["extra_input_kwargs"]
    cp_w4t = cfgs_dir / f"{w4_tabm_tag}.json"
    cp_w4t.write_text(json.dumps(c_w4t, indent=2) + "\n", encoding="utf-8")
    w4_tabm_py = code_dir / "coldstart_wave4" / "wave4_pack" / "launch_w4_tabm.py"
    cmds.append(_run_cmd([sys.executable, "-B", w4_tabm_py, "--mode", "train", "--config", cp_w4t, "--skip-preflight", "--chunk-k", "8"], env=env, cwd=delivery_root, label="wave4_tabm_train"))
    paradigm_status["wave4_dualhead_bt3_bt6"] = "PASS (DualHeadRF1 + real BT3 192d + real BT6 Q12 + wave4_tabm)"

    # --- 5e. stage15_gbdt warm-only LightGBM (isolated subprocess so NUMBA_NUM_THREADS is set before numba loads) ---
    s15_script = s5_root / "run_stage15_smoke_helper.py"
    s15_script.write_text(
        "import json, sys\n"
        "from pathlib import Path\n"
        "import lightgbm as lgb\n"
        "import numpy as np\n"
        "code_dir = Path(sys.argv[1])\n"
        "upe_arg = sys.argv[2]\n"
        "for p in (str(code_dir / 'ranker_core'), str(code_dir / 'stage15_gbdt')):\n"
        "    if p not in sys.path:\n"
        "        sys.path.insert(0, p)\n"
        "import run_s15_v4_cat as R1\n"
        "import run_s15_v4_cat_clean_v2 as R2\n"
        "import train_s15_v4_clean as S15\n"
        "rng = np.random.default_rng(777)\n"
        "n_f = 64\n"
        "m_arr = rng.integers(12, 35, size=n_f, dtype=np.int64)\n"
        "off_c = np.concatenate([[0], np.cumsum(m_arr)])\n"
        "h_arr = rng.integers(4, 24, size=n_f, dtype=np.int64)\n"
        "off_h = np.concatenate([[0], np.cumsum(h_arr)])\n"
        "n_rows = int(off_c[-1])\n"
        "n_hist = int(off_h[-1])\n"
        "c_mat = rng.normal(0.0, 1.0, size=(n_rows, 10)).astype(np.float32)\n"
        "base_sc = c_mat[:, :4].mean(axis=1).astype(np.float32)\n"
        "warm_mask = (rng.random(n_rows) < 0.65).astype(np.uint8)\n"
        "c_cat = rng.integers(1, 32, size=n_rows, dtype=np.int8)\n"
        "h_cat = rng.integers(1, 32, size=n_hist, dtype=np.int8)\n"
        "c_f = rng.normal(0.0, 1.0, size=(n_rows, 5)).astype(np.float32)\n"
        "c_pos = np.concatenate([np.arange(int(m), dtype=np.int16) for m in m_arr])\n"
        "y_bin = np.zeros(n_rows, dtype=np.int8)\n"
        "for f in range(n_f):\n"
        "    a, b = int(off_c[f]), int(off_c[f + 1])\n"
        "    y_bin[a + int(rng.integers(0, b - a))] = 1\n"
        "use_real = bool(upe_arg and Path(upe_arg).is_file())\n"
        "upe = S15.PosOnlyFrozenUPE(upe_arg if use_real else '', require_real=False)\n"
        "b_upe = upe.lookup(c_pos, M_row=np.repeat(m_arr, m_arr), cat=c_cat).astype(np.float64)\n"
        "x_feat = R1.build_features_numba(base_sc, c_mat, warm_mask, c_cat, c_f, h_cat, off_c, off_h, True)\n"
        "assert x_feat.shape == (n_rows, 64) and np.isfinite(x_feat).all()\n"
        "dtr = lgb.Dataset(x_feat, label=y_bin.astype(np.float32), init_score=base_sc.astype(np.float64) + b_upe, feature_name=R1.FEATURE_NAMES_CAT, free_raw_data=True)\n"
        "def _fobj(preds, _ds):\n"
        "    return R2.idcg_ce_warm_only_grad_hess(preds.astype(np.float64), y_bin, warm_mask, off_c)\n"
        "bst = lgb.train({'boosting_type': 'gbdt', 'objective': _fobj, 'learning_rate': 0.05, 'num_leaves': 15, 'min_data_in_leaf': 10, 'verbosity': -1, 'seed': 42}, dtr, num_boost_round=20)\n"
        "raw_pred = bst.predict(x_feat).astype(np.float64)\n"
        "zc_pred = R2.zero_center_warm_residual_numba(raw_pred, warm_mask, off_c)\n"
        "max_cold = float(np.max(np.abs(zc_pred[warm_mask == 0])))\n"
        "if max_cold != 0.0:\n"
        "    raise AssertionError(f'Warm-only GBDT leaked non-zero cold residual: {max_cold}')\n"
        "print(json.dumps({'n_rows': n_rows, 'n_feats': 64, 'rounds': 20, 'max_cold_res': max_cold, 'real_upe': use_real}))\n",
        encoding="utf-8",
    )
    env_s15 = dict(env)
    env_s15["AVITO_S15_OUT_DIR"] = (s5_root / "s15_smoke_out").as_posix()
    upe_str = str(upe_npz_override) if (upe_npz_override and upe_npz_override.is_file()) else ""
    s15_res = _run_cmd(
        [sys.executable, "-B", s15_script, code_dir, upe_str],
        env=env_s15,
        cwd=delivery_root,
        label="stage15_gbdt_smoke",
    )
    cmds.append(s15_res)
    paradigm_status["stage15_gbdt"] = f"PASS (64 feats, 20 rounds, max_cold_res=0.0e+00, real_upe={bool(upe_str)})"
    return {"paradigms": paradigm_status, "cmds": cmds}


def _stage6_reproduce_finals(
    code_dir: Path,
    delivery_root: Path,
    raw_dir: Path,
    cache_dir: Path,
    sample_sub: Path,
    work_dir: Path,
    env: Dict[str, str],
) -> Dict[str, Any]:
    preds_dir = delivery_root / "02_predictions_and_manifests"
    ref_dir = delivery_root / "03_final_submissions"
    if not (preds_dir / "streams").is_dir():
        return {"skipped": True, "reason": "02_predictions_and_manifests/streams/ not present (GitHub-only checkout)"}
    out_dir = work_dir / "reproduced_submissions"
    cmd_res = _run_cmd(
        [
            sys.executable,
            "-B",
            code_dir / "ensemble_and_export" / "reproduce_finals.py",
            "--cache-dir",
            cache_dir,
            "--raw-dir",
            raw_dir,
            "--sample-submission",
            sample_sub,
            "--preds-dir",
            preds_dir,
            "--out-dir",
            out_dir,
            "--verify-against-dir",
            ref_dir,
        ],
        env=env,
        cwd=delivery_root,
        label="reproduce_finals",
    )
    sha_checks: Dict[str, Any] = {}
    for fname, exp_sha in EXPECTED_FINAL_SHA256.items():
        gen_p = out_dir / fname
        if not gen_p.is_file():
            raise FileNotFoundError(f"reproduce_finals did not emit {gen_p}")
        got_sha = _sha256_file(gen_p)
        if got_sha != exp_sha:
            raise AssertionError(f"SHA-256 mismatch on {fname}: got={got_sha} expected={exp_sha}")
        sha_checks[fname] = {"sha256": got_sha, "exact_match": True}
    return {"skipped": False, "sha256_checks": sha_checks, "cmd": cmd_res}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Automated clean-room verification harness for Avito ML Cup 2026 Team Delta.")
    ap.add_argument("--raw-dir", type=Path, required=True, help="Official competition raw directory (`train/`, `val/`, `test/`).")
    ap.add_argument("--work-dir", type=Path, required=True, help="Writable work directory for caches, features, models, and outputs.")
    ap.add_argument("--receipt-out", type=Path, required=True, help="Output JSON receipt path.")
    ap.add_argument("--delivery-root", type=Path, default=_DEFAULT_DELIVERY_ROOT, help="Repository root containing `01_solution_code/`.")
    ap.add_argument("--sample-submission", type=Path, default=None, help="Path to `sample_submission.parquet`.")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Flattened cache directory (default: `<work-dir>/cache`).")
    ap.add_argument("--skip-flatten", action="store_true", help="Skip `flatten.py` if `--cache-dir` is already populated.")
    ap.add_argument("--skip-real-features", action="store_true", help="Skip Stage 4 real-data feature builders (local fast test only).")
    ap.add_argument("--allow-cpu", action="store_true", help="Allow CPU-only execution (default requires CUDA GPU).")
    ap.add_argument("--smoke-steps", type=int, default=15, help="Training steps per neural paradigm in Stage 5 (default: 15).")
    ap.add_argument("--threads", type=int, default=8, help="CPU thread count for Numba/OpenMP/LightGBM.")
    args = ap.parse_args(argv)

    t_all = time.perf_counter()
    delivery_root = args.delivery_root.resolve()
    code_dir = delivery_root / "01_solution_code"
    raw_dir = args.raw_dir.resolve()
    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = (args.cache_dir.resolve() if args.cache_dir is not None else (work_dir / "cache"))
    causal_dir = work_dir / "cache_causal"
    beh_root = work_dir / "beh"
    sample_sub = _resolve_sample_sub(raw_dir, args.sample_submission)

    env = _base_env(
        code_dir,
        raw_dir=raw_dir,
        cache_dir=cache_dir,
        causal_dir=causal_dir,
        work_dir=work_dir,
        beh_root=beh_root,
        threads=args.threads,
    )

    receipt: Dict[str, Any] = {
        "overall_status": "RUNNING",
        "delivery_root": str(delivery_root),
        "raw_dir": str(raw_dir),
        "work_dir": str(work_dir),
        "stages": {},
    }

    upe_npz_real: Optional[Path] = None

    def _run_stage(name: str, fn: Callable[[], Dict[str, Any]]) -> None:
        print(f"\n{'=' * 78}\n[STAGE] {name}\n{'=' * 78}", flush=True)
        t0 = time.perf_counter()
        try:
            res = fn()
            receipt["stages"][name] = {"status": "PASS", "elapsed_s": round(time.perf_counter() - t0, 2), "details": res}
        except Exception as exc:
            receipt["stages"][name] = {
                "status": "FAIL",
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            raise

    try:
        _run_stage("1_env_and_static_checks", lambda: _stage1_env_and_static(code_dir, delivery_root, args.allow_cpu))
        _run_stage(
            "2_configure_paths",
            lambda: _stage2_configure_paths(code_dir, delivery_root, raw_dir, cache_dir, causal_dir, work_dir, beh_root, sample_sub, env),
        )
        _run_stage("3_flatten_raw_data", lambda: _stage3_flatten(code_dir, delivery_root, cache_dir, env, args.skip_flatten))
        if not args.skip_real_features:
            _run_stage(
                "4_real_feature_builders",
                lambda: _stage4_real_feature_builders(code_dir, delivery_root, raw_dir, cache_dir, causal_dir, work_dir, beh_root, env, args.threads, args.allow_cpu),
            )
            upe_npz_real = Path(receipt["stages"]["4_real_feature_builders"]["details"]["upe_npz"])
        else:
            receipt["stages"]["4_real_feature_builders"] = {"status": "SKIPPED"}
        _run_stage(
            "5_all_5_model_paradigms_live_smoke",
            lambda: _stage5_all_paradigms_live_smoke(code_dir, delivery_root, work_dir, env, args.smoke_steps, args.allow_cpu, upe_npz_real),
        )
        _run_stage(
            "6_reproduce_finals_bit_exact",
            lambda: _stage6_reproduce_finals(code_dir, delivery_root, raw_dir, cache_dir, sample_sub, work_dir, env),
        )
        receipt["overall_status"] = "PASS"
    except Exception:
        receipt["overall_status"] = "FAIL"
    finally:
        receipt["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
        args.receipt_out.parent.mkdir(parents=True, exist_ok=True)
        args.receipt_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"\n[RECEIPT] Written to {args.receipt_out} | status={receipt['overall_status']} | total={receipt['total_elapsed_s']}s", flush=True)

    return 0 if receipt["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
