#!/usr/bin/env bash
# ==============================================================================
# Avito ML Cup 2026 — Team Delta (#4 Private LB: 0.4031893604)
# Full End-to-End Training & Export Pipeline (Steps 1–8)
# ==============================================================================
# Usage:
#   RAW_DIR=/data/competition \
#   DATA_ROOT=/data/avito \
#   WORK_ROOT=/work/avito \
#   bash 01_solution_code/scripts/run_full_pipeline.sh
#
# Notes:
#   - Full from-scratch training of all 24 neural models + Stage-1.5 GBDT takes
#     ~150-200 GPU-hours on RTX PRO 6000 / H100 class GPUs.
#   - For fast (<1h) automated clean-room verification of every pipeline stage,
#     run `01_solution_code/scripts/run_cleanroom_smoke.py`.
#   - For bit-exact (<30s CPU) reproduction of BOTH final `.parquet` files from
#     the bundled prediction streams (`02_predictions_and_manifests/`), jump
#     directly to Step 8 (`reproduce_finals.py`).
# ==============================================================================
set -euo pipefail

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-16}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${CODE_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# Portable data / work roots (override via environment variables)
RAW_DIR="${RAW_DIR:-${REPO_ROOT}/competition}"
DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/data}"
WORK_ROOT="${WORK_ROOT:-${REPO_ROOT}/work}"
CACHE_DIR="${CACHE_DIR:-${DATA_ROOT}/cache}"
CAUSAL_DIR="${CAUSAL_DIR:-${DATA_ROOT}/cache_causal}"
BEH_ROOT="${BEH_ROOT:-${WORK_ROOT}/beh}"
CFG_DIR="${CFG_DIR:-${WORK_ROOT}/configured_configs}"
SAMPLE_SUB="${SAMPLE_SUB:-${RAW_DIR}/sample_submission.parquet}"
THREADS="${THREADS:-16}"

export AVITO_RAW_DIR="${RAW_DIR}"
export AVITO_CACHE_DIR="${CACHE_DIR}"
export AVITO_CAUSAL_DIR="${CAUSAL_DIR}"
export AVITO_CAUS="${CAUSAL_DIR}"
export AVITO_WORK_DIR="${WORK_ROOT}"
export AVITO_WORK="${WORK_ROOT}"
export AVITO_BEH_ROOT="${BEH_ROOT}"
export AVITO_SKIP_SYMCAND_SHA="${AVITO_SKIP_SYMCAND_SHA:-1}"
export PYTHONPATH="${CODE_DIR}:${CODE_DIR}/ranker_core:${CODE_DIR}/coldstart_wave4:${CODE_DIR}/feature_builders/01_raw_to_cache:${CODE_DIR}/feature_builders/02_causal_blocks:${CODE_DIR}/feature_builders/03_behavioral_manifolds:${PYTHONPATH:-}"

FB="${CODE_DIR}/feature_builders"
ALAB="${CODE_DIR}/ranker_core"
MLAB="${CODE_DIR}/seq_tab_models"
W4="${CODE_DIR}/coldstart_wave4"
S15="${CODE_DIR}/stage15_gbdt"

mkdir -p "${CACHE_DIR}" "${CAUSAL_DIR}" "${BEH_ROOT}" "${WORK_ROOT}"

echo "=== [STEP 1/8] Flatten official competition Parquets -> binary memmap cache ==="
"${PYTHON_BIN}" -B "${FB}/01_raw_to_cache/flatten.py" train val test

echo "=== [STEP 2/8] Detect randomized (rf == 1) training feeds -> train_rand_feeds.npy ==="
"${PYTHON_BIN}" -B "${FB}/01_raw_to_cache/build_train_rand_feeds.py" \
  --bootstrap-probe \
  --cache-dir "${CACHE_DIR}" \
  --out-dir "${WORK_ROOT}" \
  --threads "${THREADS}"

echo "=== [STEP 3/8] Build causal & cross-feed feature blocks (02_causal_blocks) ==="
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/causal_stream.py" static
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/causal_stream.py" prep --idx full --splits train,val,test
for blk in uk oc fs; do
  "${PYTHON_BIN}" -B "${FB}/02_causal_blocks/causal_stream.py" "${blk}" --split val   --idx full
  "${PYTHON_BIN}" -B "${FB}/02_causal_blocks/causal_stream.py" "${blk}" --split test  --idx full
  "${PYTHON_BIN}" -B "${FB}/02_causal_blocks/causal_stream.py" "${blk}" --split train --idx full --train_lag_days 5 --all
done

# Gap-14 validation regime (cut training history at day <= 8) & Private-like P (val-only)
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_f5r.py" --name f5r --rgrid 1 --p 0.02 --cc "${CAUSAL_DIR}" --w "${WORK_ROOT}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_f5v2.py" --cc "${CAUSAL_DIR}" --w "${WORK_ROOT}" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_symvt.py" --cc "${CAUSAL_DIR}" --ref_cc "${CAUSAL_DIR}" --rgrid_path "${WORK_ROOT}/train_rand_feeds.npy" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_symcand_hb_rf1fix.py" --cc "${CAUSAL_DIR}" --rf_path "${WORK_ROOT}/train_rand_feeds.npy" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_kn_f13_v3.py" --cc "${CAUSAL_DIR}" --w "${WORK_ROOT}" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_p4_core12.py" --cc "${CAUSAL_DIR}" --w "${WORK_ROOT}" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_p5own.py" --cc "${CAUSAL_DIR}" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_p6zero.py" --cc "${CAUSAL_DIR}" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_pre256_own_hist_v1.py" --caus_root "${CAUSAL_DIR}" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_rf_split_full_d5.py" --out_dir "${WORK_ROOT}/rf_split_full_d5" --cache_dir "${CACHE_DIR}" --work_dir "${WORK_ROOT}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/pretrain_seq_ar_v1.py" --mode train --fold 0 --out_dir "${WORK_ROOT}/seq_ar_v1"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/pretrain_seq_ar_v1.py" --mode train --fold 1 --out_dir "${WORK_ROOT}/seq_ar_v1"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/export_seqar_full_d013_v1.py" \
  --ckpt_f0 "${WORK_ROOT}/seq_ar_v1/seq_ar_v1_fold0.pt" \
  --ckpt_f1 "${WORK_ROOT}/seq_ar_v1/seq_ar_v1_fold1.pt" \
  --out_dir "${WORK_ROOT}/seqar_full_v1"

echo "=== [STEP 4/8] Build behavioral manifolds & P-04 extra stores (03 & 04) ==="
"${PYTHON_BIN}" -B "${FB}/03_behavioral_manifolds/build_beh_pool_v2.py" \
  --out_dir "${BEH_ROOT}/cache_beh64_v2" --dim 64 --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/03_behavioral_manifolds/build_beh_sppmi_w8.py" \
  --out_dir "${BEH_ROOT}/cache_beh_sppmi_w8_128d" --dim 128 --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/02_causal_blocks/build_exact_graph_i2i_v3.py" \
  --out_dir "${WORK_ROOT}/repr_exact_i2i_v3" --threads "${THREADS}"

"${PYTHON_BIN}" -B "${FB}/04_p04_extra_stores/build_live_fresh_f13_v1.py" \
  --out_dir "${WORK_ROOT}/live_fresh_f13_v1" --cache_dir "${CACHE_DIR}" --raw_dir "${RAW_DIR}" \
  --rand_feeds "${WORK_ROOT}/train_rand_feeds.npy" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/04_p04_extra_stores/build_extra_v4_unlocks.py" \
  --out_dir "${WORK_ROOT}/extra_v4_unlocks_v2_clean" --cache_dir "${CACHE_DIR}" --raw_dir "${RAW_DIR}" \
  --work_dir "${WORK_ROOT}" --rand_feeds_path "${WORK_ROOT}/train_rand_feeds.npy" --threads "${THREADS}"
"${PYTHON_BIN}" -B "${FB}/04_p04_extra_stores/build_hybrid_i2v_128d.py" \
  --out_dir "${WORK_ROOT}/hybrid_i2v_128d_v1" --cache_dir "${CACHE_DIR}" --raw_dir "${RAW_DIR}"
"${PYTHON_BIN}" -B "${FB}/04_p04_extra_stores/build_semantic_ease_cf_v1.py" \
  --out_dir "${WORK_ROOT}/semantic_ease_cf_v1" --cache_dir "${CACHE_DIR}" --raw_dir "${RAW_DIR}"

echo "=== [STEP 5/8] Rewrite training JSON configs to local paths ==="
"${PYTHON_BIN}" -B "${SCRIPT_DIR}/configure_paths.py" \
  --data-root "${DATA_ROOT}" \
  --work-root "${WORK_ROOT}" \
  --raw-dir "${RAW_DIR}" \
  --cache-dir "${CACHE_DIR}" \
  --causal-dir "${CAUSAL_DIR}" \
  --beh-root "${BEH_ROOT}" \
  --sample-submission "${SAMPLE_SUB}" \
  --dest-dir "${CFG_DIR}"

echo "=== [STEP 6/8] Train neural model families (ranker_core, TabM-PLR, HSTU-Joint, Wave-4) ==="
# 6a. ranker_core (14 Wave-1/2 + 2 M3-LT d=512 configs)
for cfg in "${CFG_DIR}"/ranker_core/configs/experiments/*.json; do
  "${PYTHON_BIN}" -B -m ranker_core train --config "${cfg}"
done

# 6b. Procrustes O(d) alignment + Moonshot TabM-PLR k=32 & HSTU-Joint d=512 L=8
"${PYTHON_BIN}" -B "${MLAB}/scripts/fit_procrustes_beh.py" \
  --manifold "beh1:${BEH_ROOT}/cache_beh64_v2:64" \
  --manifold "beh2:${BEH_ROOT}/cache_beh_sppmi_w8_128d:128" \
  --out "${WORK_ROOT}/runs/seq_tab_models/procrustes_q.npz"

for cfg in "${CFG_DIR}"/seq_tab_models/configs/tabm/*.json; do
  "${PYTHON_BIN}" -B "${MLAB}/tabm/train_tabm_ranker.py" --mode fit_quantiles --config "${cfg}"
  "${PYTHON_BIN}" -B "${MLAB}/tabm/train_tabm_ranker.py" --mode train --config "${cfg}"
done

"${PYTHON_BIN}" -B "${MLAB}/hstu/pretrain_hstu_512.py" \
  --cache-dir "${CACHE_DIR}" --raw-dir "${RAW_DIR}" \
  --beh1-dir "${BEH_ROOT}/cache_beh64_v2" \
  --beh2-dir "${BEH_ROOT}/cache_beh_sppmi_w8_128d" \
  --procrustes-npz "${WORK_ROOT}/runs/seq_tab_models/procrustes_q.npz" \
  --out-dir "${WORK_ROOT}/runs/wave4/hstu_stage1_v3_ep10"
"${PYTHON_BIN}" -B "${MLAB}/hstu/train_hstu_ranker.py" \
  --mode train --config "${CFG_DIR}/seq_tab_models/configs/hstu/ms1_hstu512_l8_nokd_s6002.json" \
  --stage1-ckpt "${WORK_ROOT}/runs/wave4/hstu_stage1_v3_ep10/stage1_hstu512_l8.pt"

# 6c. Wave-4 Breakthrough Models (BT3 192d + BT6 Q12 + DualHeadRF1, 4 final configs)
for cfg in \
  "${CFG_DIR}/coldstart_wave4/wave4_pack/final_configs/w4_w3_p08_bt3s32_bt6q12_dualhead_s8072.json" \
  "${CFG_DIR}/coldstart_wave4/wave4_pack/final_configs/w4_p065_bt3s32_bt6q12_dualhead_s8043.json" \
  "${CFG_DIR}/coldstart_wave4/wave4_pack/final_configs/w4_w3_p08_bt3s32_bt6q12_uf2pf_d512_s8071.json"; do
  "${PYTHON_BIN}" -B "${W4}/wave4_pack/launch_w4_avito.py" --mode train --config "${cfg}"
done
"${PYTHON_BIN}" -B "${W4}/wave4_pack/launch_w4_tabm.py" \
  --mode train \
  --config "${CFG_DIR}/coldstart_wave4/wave4_pack/final_configs/w4_w2_p07_bt3s32_bt6q12_tabm512_proc_s7052.json" \
  --chunk-k 32

echo "=== [STEP 7/8] Stage-1.5 Warm-Only LightGBM Residual Stacker (CPU) ==="
"${PYTHON_BIN}" -B "${S15}/fit_frozen_upe_v1.py" --fit --self_test \
  --work_dir "${WORK_ROOT}" --out_npz "${WORK_ROOT}/upe_frozen_v1.npz"
"${PYTHON_BIN}" -B "${S15}/build_causal_warm_masks.py" \
  --cache-dir "${CACHE_DIR}" --out "${WORK_ROOT}/causal_warm_c_masks.npz"
export AVITO_UPE_NPZ="${WORK_ROOT}/upe_frozen_v1.npz"
export AVITO_WARM_NPZ="${WORK_ROOT}/causal_warm_c_masks.npz"
# Requires 10 upstream rf==1 OOF streams in AVITO_P06_RF1_DIR & AVITO_LEGACY_STREAMS_DIR:
"${PYTHON_BIN}" -B "${S15}/s15_v4_cat_step1_linear.py"
"${PYTHON_BIN}" -B "${S15}/run_s15_v4_cat_clean_v2.py"

echo "=== [STEP 8/8] Bit-Exact Final Ensemble Calibration, Verification & Parquet Export ==="
"${PYTHON_BIN}" -B "${CODE_DIR}/ensemble_and_export/reproduce_finals.py" \
  --cache-dir "${CACHE_DIR}" \
  --raw-dir "${RAW_DIR}" \
  --sample-submission "${SAMPLE_SUB}" \
  --out-dir "${REPO_ROOT}/reproduced_submissions"

echo "=== FULL PIPELINE COMPLETE ==="
