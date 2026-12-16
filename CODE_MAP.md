# Структура кода

Краткая справка по папкам, скриптам, конфигам и порядку запуска решения (Avito ML Cup 2026, команда Delta, Public `#7` `0.4042779327`, Private `#4` `0.4031893604`).

---

## 1. Корневые файлы и папки

| Путь | Где лежит | Что внутри |
|---|---|---|
| `README.md` | GitHub | Инструкция по установке, быстрой CPU-проверке и запуску с нуля |
| `SOLUTION_DESCRIPTION_RU.md` | GitHub | Описание решения: данные, валидация, признаки, модели, метрики |
| `FEATURES.md` | GitHub | Справочник по всем блокам признаков, названиям колонок и маскам |
| `walkthrough.ipynb` | GitHub | Выполненный ноутбук с разбором данных, весов и живой проверкой `reproduce_finals.py` |
| `requirements.txt`, `.gitignore` | GitHub | Зафиксированные OSS-зависимости и исключение бинарных `.npy`/`.parquet` из Git |
| `01_solution_code/` | GitHub (~55 МиБ) | Весь код (`122` `.py`), конфиги (`65` `.json`) и 3 `.pt`-моста (`BT3`, `BT6`) |
| `02_predictions_and_manifests/manifests/` | GitHub + архив | Манифесты `D16_S3`/`D15_S4`, `model_inventory.csv`, сводки Wave-4, лог Linux GPU-проверки |
| `02_predictions_and_manifests/streams/` | Архив (~675 МиБ) | 100 `.npy`-массивов `float32` (25 потоков × `PrealOLD`/`P`/`G`/`test`) + `gap14_cold_mask_val_G.npy` |
| `03_final_submissions/` | `SHA256SUMS.txt` в GitHub, `.parquet` в архиве | Два финальных `.parquet` (`D16_S3`, `D15_S4`) и SHA-256 |

---

## 2. Содержимое `01_solution_code/`

| Папка | Основные файлы | Назначение |
|---|---|---|
| `scripts/` | `configure_paths.py`, `run_full_pipeline.sh`, `run_cleanroom_smoke.py` | Перенастройка путей в JSON-конфигах, полный пайплайн и сквозной GPU smoke-тест |
| `feature_builders/01_raw_to_cache/` | `flatten.py`, `build_train_rand_feeds.py`, `common.py`, `nn3_data.py` | Распаковка `impressions/*.parquet` в memmap-кэш и разметка `rf == 1` в `train` |
| `feature_builders/02_causal_blocks/` | `causal_stream.py`, `build_f5r.py`, `build_f5v2.py`, `build_symvt.py`, `build_symcand_hb_rf1fix.py`, `build_kn_f13_v3.py`, `build_p4_core12.py`, `build_p5own.py`, `build_p6zero.py`, `build_pre256_own_hist_v1.py`, `build_exact_graph_i2i_v3.py`, `build_rf_split_full_d5.py`, `pretrain_seq_ar_v1.py`, `export_seqar_full_d013_v1.py` | Табличные блоки `cache_causal/`, `exact_i2i`, `rf_split`, `seqar_full` (подробная разбивка по доступности данных — в `SOLUTION_DESCRIPTION_RU.md` §4) |
| `feature_builders/03_behavioral_manifolds/` | `build_beh_pool_v2.py`, `build_beh_sppmi_w8.py` | Поведенческие эмбеддинги `beh64_v2` (64d SVD) и `sppmi_w8_128d` (128d SPPMI-SVD) без `target` |
| `feature_builders/04_p04_extra_stores/` | `build_live_fresh_f13_v1.py`, `build_hybrid_i2v_128d.py`, `build_semantic_ease_cf_v1.py`, `build_extra_v4_unlocks.py` | Четыре дополнительных фиче-стора (`live_fresh`, `hybrid_i2v`, `semantic_ease`, `extra_v4`) |
| `ranker_core/` | `cli.py`, `core/`, `data/`, `models/`, `training/`, `guards/`, `evaluation/`, `ideas/`, `configs/experiments/` (16 конфигов) | Фреймворк трансформеров (`slotsub`, `uf2_pf`, `diff`, `alt_v3`), контракты и тесты `G1–G5`; схема модулей — в `ranker_core/docs/ARCHITECTURE.md` |
| `seq_tab_models/` | `hstu/{pretrain_hstu_512,train_hstu_ranker,joint_bf16}.py`, `tabm/{train_tabm_ranker,tabm_plr,plr,procrustes_beh}.py`, `scripts/fit_procrustes_beh.py`, `configs/` (5 конфигов) | `HSTU-Joint d=512 L=8` (Stage-1/2) и `TabM-PLR k=32` (без self-attention + прокрустово выравнивание) |
| `coldstart_wave4/` | `bt3_content_beh_bridge/` (+2 `.pt`), `bt6_bridge_q/` (+1 `.pt`), `wave4_pack/` (`wave4_debias_and_loss.py`, `launch_w4_{avito,tabm}.py`, `build_p07_super_teacher.py`, `final_configs/` [4 конфига]) | Мосты `BT3`/`BT6`, голова `DualHeadRF1OutputHead`, 4 модели Wave-4 (`s8072`, `s8043`, `s8071`, `s7052`) |
| `stage15_gbdt/` | `fit_frozen_upe_v1.py`, `build_causal_warm_masks.py`, `s15_v4_cat_step1_linear.py`, `run_s15_v4_cat.py`, `run_s15_v4_cat_clean_v2.py`, `train_s15_v4_clean.py` | Stage-1.5 2-fold CPU LightGBM warm-only residual (`m3_warmonly_cat_res`) на `rf == 1` OOF |
| `ensemble_and_export/` | `reproduce_finals.py` | Сборка `D16_S3` и `D15_S4`, кросс-дневная калибровка, `H == 0` якорь, снятие ничьих, SHA-256 проверка |

---

## 3. Порядок запуска с нуля

```text
0. Сырые данные competition/{train,val,test} + sample_submission.parquet
   └─ scripts/configure_paths.py --data-root ... --work-root ...

1. Плоский кэш и разметка rf == 1 в train (CPU)
   ├─ feature_builders/01_raw_to_cache/flatten.py train val test
   └─ feature_builders/01_raw_to_cache/build_train_rand_feeds.py

2. Признаки, манифолды и extra-сторы
   ├─ causal_stream.py (static -> prep -> uk/oc/fs) -> build_f5r.py, build_f5v2.py, build_symvt.py
   ├─ build_symcand_hb_rf1fix.py (после symvt), build_kn_f13_v3.py, build_p4_core12.py,
   │  build_p5own.py, build_p6zero.py, build_pre256_own_hist_v1.py
   ├─ 03_behavioral_manifolds/{build_beh_pool_v2.py, build_beh_sppmi_w8.py}
   └─ 04_p04_extra_stores/* + build_rf_split_full_d5.py + build_exact_graph_i2i_v3.py
      + pretrain_seq_ar_v1.py -> export_seqar_full_d013_v1.py

3. Претрейн, Procrustes и cold-start мосты (GPU/CPU)
   ├─ seq_tab_models/hstu/pretrain_hstu_512.py
   ├─ seq_tab_models/scripts/fit_procrustes_beh.py
   ├─ bt3_content_beh_bridge/refit_bridge_b_cloud_192d.py   (чекпоинт уже в репо)
   └─ bt6_bridge_q/extract_bridge_q_dataset.py              (чекпоинт уже в репо)

4. Базовые модели Stage-2 (GPU)
   ├─ ranker_core (16 конфигов)       -> python -m ranker_core train --config ...
   ├─ TabM-PLR k=32 (4 конфига)     -> seq_tab_models/tabm/train_tabm_ranker.py
   ├─ HSTU-Joint d=512 (1 конфиг)   -> seq_tab_models/hstu/train_hstu_ranker.py
   └─ Wave-4 (4 конфига)            -> wave4_pack/launch_w4_{avito,tabm}.py

5. Stage-1.5 LightGBM residual (CPU, rf == 1 OOF)
   └─ stage15_gbdt/{fit_frozen_upe_v1.py, build_causal_warm_masks.py}
      -> s15_v4_cat_step1_linear.py -> run_s15_v4_cat.py -> run_s15_v4_cat_clean_v2.py

6. Сборка финалов и проверка (CPU, ~25-30 сек)
   └─ ensemble_and_export/reproduce_finals.py
```

---

## 4. Привязка 25 потоков к конфигам

- `00_d12s4_anchor` (1 поток): базовый якорь `D12S4` (готовые `.npy` в `streams/00_d12s4_anchor/`).
- `01_a5_wave1_2_ranker_core` (14 потоков) + `02_m3_lt_d512` (2 потока): 16 конфигов в `01_solution_code/ranker_core/configs/experiments/`.
- `03_seq_tab_hstu` (3 потока = 5 моделей): `tabm_w1_blend` (`s7003`/`s7001`/`s7004`), `s7012_s36k` (снапшот шага 32k конфига `s7012`) и `s6002` — конфиги в `01_solution_code/seq_tab_models/configs/`.
- `04_stage15_lgbm_warmonly_res` (1 поток): `m3_warmonly_cat_res` (`01_solution_code/stage15_gbdt/run_s15_v4_cat_clean_v2.py`).
- `05_wave4_bt3_bt6_dualhead` (4 потока в `D16_S3`): `s8072` (`80570972dea73318`), `s8043` (`891b9c4081f1fe3a`), `s8071` (`eda94908233d01c9`), `s7052` (`5811c4131efc7327`) — конфиги в `01_solution_code/coldstart_wave4/wave4_pack/final_configs/`, отчёты в `02_predictions_and_manifests/manifests/wave4_run_summaries/`.
