"""Wave-4 Deployment Pack (`01_solution_code/coldstart_wave4/wave4_pack/`).

Provides non-destructive Wave-4 extensions on top of `ranker_core/` and `seq_tab_models/`:
  - `build_p07_super_teacher.py` & `ensemble_geometry_calibrator.py`: Multi-paradigm teacher
    calibration and assembly utilities.
  - `wave4_fixes_and_trainval_plan.py`: Runtime hooks (`Wave4TerminalStopPosBias`,
    `wave4_input_fixes` for `h_emb==-1` / `es 5..30`, `bt3_beh_metric` 192d `split_192d`,
    `bt6_bridge_q` 12d unary quality module, train-only `SL_Hist_v2` & `pop_light` dropout).
  - `wave4_debias_and_loss.py`: Decoupled `rf==1` output head (`DualHeadRF1OutputHead`) and
    multi-click / cascade loss components.
  - `async_prefetch.py`: 1-batch-ahead CPU async prefetch and TF32/cuDNN helper.
  - `launch_w4_avito.py`, `launch_w4_tabm.py`, `launch_w4_hstu.py`: Production launchers that
    attach all Wave-4 hooks and cold-start bridge modules (`BT3`, `BT6`) without modifying core
    packages.
  - `generate_w2_configs.py`: Config generator for Wave-4 multi-paradigm training runs.
"""
