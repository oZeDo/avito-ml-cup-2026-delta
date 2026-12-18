# Архив ранних экспериментов (18–19 ноября 2026)

По запросу организаторов здесь собраны исходные скрипты ранних сабмитов `pilot16`, `wsp5` и базовой сборки `v19b` от 18–19 ноября 2026 года, их транзитивное замыкание локальных модулей (`src/`), манифесты (`manifests/`) и журнал экспериментов за 18–19 ноября (`experiment_logs/experiments_log_20261118_20261119.txt`).

**Важно:**
- Эти модели от 18–19 ноября (`~0.3949` Public) были закрыты 19 ноября и **не используются** в финальных сабмитах `D16_S3` / `D15_S4` (`0.4031893604` Private), которые обучались с нуля в конце конкурса (код финала лежит в [`../01_solution_code/`](../01_solution_code/)).
- Сборочный скрипт `vt1x8` от 20 ноября не был выгружен с раннего арендованного сервера; в архиве приведены базовые скрипты `v19b` (`codex_modern_stack_v19b.py`, `codex_modern_stack_v19b_test.py`, `codex_independent_tree_v19b.py`) и полный журнал экспериментов за 18–19 ноября.
- Все файлы в `src/`, `manifests/` и `experiment_logs/` скопированы побитово без изменений из исходного рабочего дерева (поэтому в дефолтах CLI встречаются локальные пути того времени).
- Журнал `experiment_logs/experiments_log_20261118_20261119.txt` и скрипты `codex_*.py` велись с помощью локального ИИ-ассистента (Codex CLI) как сводка для ревью гипотез в другой LLM. Из-за этого в тексте ассистент писал обо мне в третьем лице («участник», «владелец»), а промпт-роль языковой модели называл «экспертом» (то же упоминание в неиспользуемом файле `src/nn_alt.py`, который подтянулся по импорту). Сторонние люди в этих экспериментах не участвовали.
- Раннее ноябрьское правило постобработки по повторным лентам пользователя (`src/fk_rule.py`, 106 лент теста) и старый стэкер `rjl4` (использовавший часть `val`) были полностью отброшены 19 ноября и нигде не используются в финальном решении (`../01_solution_code/`, сабмиты `D15_S4` и `D16_S3`).

---

## Состав архива

### Основные скрипты (`src/`, 10 входных файлов)

| Группа | Файл | Назначение |
|---|---|---|
| `pilot16` / `All35` | `codex_all35_physical_wsp_pilot_build.py` | Сборка пилота `pilot16` (16 фиксированных моделей `S5` с правкой `WSP5`) |
| `pilot16` / `All35` | `codex_all35_physical_wsp.py` | Применение весовой правки `WSP5` ко всем 35 моделям `S5` с фиксированными весами |
| `pilot16` / `All35` | `codex_all35_physical_wsp_eval.py` | Оценка физической правки `All35` и сборка `test`-сабмита с гейтом |
| `pilot16` / `All35` | `codex_all35_physical_pilot_horizons.py` | Проверка `pilot16` на двух временных горизонтах архива `All35` |
| `wsp5` | `codex_branch_candidate.py` | Сборка и прогон `wsp5` на двух горизонтах валидации + экспорт `.parquet` |
| `wsp5` | `codex_wsp_all35_blend.py` | Проверка равновесного бленда `WSP5 + All35` на обеих датах и горизонтах |
| `wsp5` | `codex_wsp_rank_scale_fusion.py` | Сравнение ранговой и логит-калибровки на замороженных горизонтах |
| `v19b` | `codex_modern_stack_v19b.py` | Базовая сборка `v19b` (8 нейросетей + замена стэкера `rjl4`) |
| `v19b` | `codex_modern_stack_v19b_test.py` | Экспорт `test`-предсказаний `v19b` после переобучения стэкера |
| `v19b` | `codex_independent_tree_v19b.py` | Проверка добавления 10% независимого LightGBM поверх `v19b` |

### Вспомогательные модули (`src/`, 54 файла — полное замыкание локальных импортов)

- **Ядро данных, ранние нейросети и постобработка (10):** `common.py`, `fk_feats.py`, `fk_rule.py`, `nn_model.py`, `nn_alt.py`, `nn3_data.py`, `nn3_arch.py`, `nn3_model.py`, `nn3_train.py`, `experiment_item_archive.py`.
- **Правка весов `WSP` / `branch` / `metric` (7):** `codex_branch_weight_program.py`, `codex_cut15_branch_program.py`, `codex_metric_common_direction.py`, `codex_f5_missing_weight_steer.py`, `codex_peer_consistency.py`, `codex_prefix_preference.py`, `codex_stage35_feed_gate.py`.
- **Оценка горизонтов, `f5`, ничьих и форензика (17):** `codex_evaluate_frozen.py`, `codex_coverage_horizons.py`, `codex_public_f5_horizon.py`, `codex_stack_f5_horizon.py`, `codex_v20a_horizons.py`, `codex_v20a_sensor_audit.py`, `codex_f5_density_pack.py`, `codex_f5_density_screen.py`, `codex_quick_rank_screen.py`, `codex_exact18_family_eval.py`, `codex_exact_tie_audit.py`, `codex_tie_metrics.py`, `codex_three_parquet_forensics.py`, `codex_cut13_raw_personalization_eval.py`, `codex_weekend_cut13_prepare.py`, `codex_temporal_refit_stand.py`, `codex_cumulative_choice_data.py`.
- **Входы стэка, `v19` / `ndcgw` / `staged` / `j2` и сборка когорт (20):** `codex_modern_stack_inputs.py`, `codex_modern_stack_eval.py`, `codex_v19_approx.py`, `codex_v19_fp32_head.py`, `codex_v19_fp32_eval.py`, `codex_ndcgw_train.py`, `codex_ndcgw_full_train.py`, `codex_staged_oos_screen.py`, `codex_staged_oos_eval.py`, `codex_stage_s1_surrogate.py`, `codex_temporal_j2.py`, `codex_embedding_repair.py`, `codex_joint_features.py`, `codex_history_category_prior.py`, `codex_prior_user_oof.py`, `codex_recent_embedding_residual.py`, `codex_semantic_groups.py`, `codex_export_cohort_families.py`, `codex_coverage_weighted_blend.py`, `codex_complete_cohort_blend.py`.

### Манифесты и журнал экспериментов

- `manifests/codex_all35_manifest.json` — замороженный манифест ансамбля All35 (35 моделей `S5`, 3 `j2`, веса стэкеров `sbl6`/`rjl4`, контрольные метрики и SHA-256).
- `manifests/codex_j2_data_batch_evaluation.json` — протокол и спецификации прогонов `j2` (читается модулем `codex_coverage_weighted_blend.py`).
- `experiment_logs/experiments_log_20261118_20261119.txt` — хронологический журнал проверок и метрик за 18–19 ноября 2026 года (`wsp5`, `All35`, `pilot16`, `v19b` и десятки гипотез поверх них).
