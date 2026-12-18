# Avito ML Cup 2026 — Delta (4-е место Private LB, `NDCG = 0.4031893604`)

Код, конфиги и описание решения **Avito ML Cup 2026** (команда **Delta**, Public `#7` `0.4042779327`, Private `#4` `0.4031893604` из 843 команд).

С чего удобнее начать просмотр:
- [`SOLUTION_DESCRIPTION_RU.md`](SOLUTION_DESCRIPTION_RU.md) — описание решения, данных, признаков, моделей и метрик.
- [`FEATURES.md`](FEATURES.md) — справочник по всем блокам признаков, названиям колонок и спискам маскировок.
- [`walkthrough.ipynb`](walkthrough.ipynb) — выполненный ноутбук с разбором схемы ODS, весов ансамбля, проверкой `BT3`/`BT6` и побитовым воспроизведением сабмитов.
- [`CODE_MAP.md`](CODE_MAP.md) — короткий список папок, скриптов и порядок запуска.
- [`04_early_experiments_nov18_19/`](04_early_experiments_nov18_19/README.md) — архив ранних скриптов (`pilot16`, `wsp5`, базовая ветка `v19b`) и журнал экспериментов от 18–19 ноября (добавлено по запросу организаторов; в финальных сабмитах не используется).

---

## Финальные сабмиты

| Сабмит | Файл | Public LB | Private LB | Строк / лент / ties | SHA-256 |
|---|---|---:|---:|---|---|
| **Final 1 (`D16_S3`)** | `sub_d16_s3_surg_d12_25_dh2_71_16_pf7052.parquet` | `0.4042779327` (#7) | **`0.4031893604`** *(best of 2)* | `2,904,806` / `28,595` / `0` | `2dd58f1ebd91648b08318a00185da5a7866c5f16f1c81d3a57bbfc6d94cb8cc4` |
| **Final 2 (`D15_S4`)** | `d15_s4_w20_s7012a05_h0.parquet` | `0.4042206827` | *(второй выбранный финал)* | `2,904,806` / `28,595` / `0` | `439ae136b9543a4d0e2600d845b728c3108919964137618580f602f9b6a0dd02` |

---

## Структура репозитория

В GitHub лежит весь код, конфиги, документация, ноутбук, манифесты и 3 компактных `.pt`-моста холодного старта (`209` файлов, `~55.3 МиБ`, без файлов > 20 МиБ). Тяжёлые предрасчитанные `.npy`-потоки (`676 МиБ`) и два финальных `.parquet` (`49.5 МиБ`) исключены через `.gitignore` и передаются отдельным архивом (~725 МиБ), если нужно прогнать `reproduce_finals.py` без переобучения.

```text
├── README.md
├── SOLUTION_DESCRIPTION_RU.md         # Подробное описание решения
├── FEATURES.md                        # Справочник по всем блокам признаков, колонкам и маскам
├── CODE_MAP.md                        # Список папок, скриптов и порядок запуска
├── walkthrough.ipynb                  # Выполненный Jupyter Notebook с графиками и проверками
├── requirements.txt                   # Зависимости
├── .gitignore
├── 01_solution_code/
│   ├── scripts/                       # configure_paths.py, run_full_pipeline.sh, run_cleanroom_smoke.py
│   ├── ranker_core/                   # Фреймворк трансформеров ранжирования + 16 конфигов
│   ├── seq_tab_models/                # HSTU-Joint (Stage-1/2) и TabM-PLR k=32 + 5 конфигов
│   ├── coldstart_wave4/               # DualHeadRF1, 4 финальных конфига Wave-4, мосты BT3/BT6 (.pt)
│   ├── stage15_gbdt/                  # 2-fold CPU LightGBM warm-only residual + вспомогательные скрипты
│   ├── feature_builders/              # flatten, табличные блоки, beh-манифолды, extra-сторы
│   └── ensemble_and_export/           # reproduce_finals.py
├── 02_predictions_and_manifests/
│   ├── manifests/                     # Портативные манифесты D16_S3/D15_S4, model_inventory.csv, wave4_run_summaries/, cleanroom_gpu_verification.json
│   ├── streams/                       # [в отдельном архиве] 100 .npy-массивов (25 потоков × 4 режима)
│   └── gap14_cold_mask_val_G.npy      # [в отдельном архиве] маска cold-строк val_G для оценки r3_v1
├── 03_final_submissions/
│   └── SHA256SUMS.txt                 # Контрольные суммы обоих финальных .parquet
└── 04_early_experiments_nov18_19/     # Архив ранних скриптов (pilot16, wsp5, v19b) и журнал 18–19 нояб. (не в финалах)
```

**Про веса `.pt` и якорь `D12S4`:**
- 24 нейросети обучались на арендованных GPU-серверах (RTX PRO 6000 / H100), которые я выключил после дедлайна, поэтому их тяжёлые `.pt`-чекпоинты не выгружались. В репо сохранены весь код, конфиги, веса 3 cold-start моделей `BT3`/`BT6` (`bridge_b_cloud_192d.pt`, `bridge_b.pt`, `bridge_q_mse_mlp.pt`), а в архиве — все 100 `.npy`-предсказаний. Если понадобятся свежие `.pt`-веса, готов переобучить по запросу.
- Поток `D12S4` (`sub_d12s2_w7_preserve_first`, Public `0.4030110`) — сохранённый ансамбль середины соревнования; его старые сборочные скрипты в чистый репо не вошли, сами предсказания лежат в `streams/00_d12s4_anchor/`.

---

## Быстрая проверка сборки финальных `.parquet` (CPU, ~25–30 сек)

1. Установить зависимости:
```bash
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Для GPU-обучения на Linux (CUDA 12.8):
# pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
```

2. Распаковать архив с `02_predictions_and_manifests/` и `03_final_submissions/` в корень репозитория и развернуть `val`/`test` из официального `competition.zip`:
```bash
AVITO_RAW_DIR=/path/to/competition AVITO_CACHE_DIR=/path/to/cache \
  python -B 01_solution_code/feature_builders/01_raw_to_cache/flatten.py val test
```

3. Запустить сборку и проверку совпадения с эталонами:
```bash
python -B 01_solution_code/ensemble_and_export/reproduce_finals.py \
  --cache-dir /path/to/cache \
  --raw-dir /path/to/competition \
  --sample-submission /path/to/competition/sample_submission.parquet \
  --out-dir ./reproduced_submissions
```

Скрипт заново подбирает кросс-дневную температурную калибровку `nested_auto`, добавляет Stage-1.5 LightGBM residual (`+0.35`), применяет защиту `H == 0` (`preserve_first`), снимает float32-ничьи, выравнивает строки по `sample_submission.parquet` и проверяет `max_abs_diff == 0.0` и совпадение `SHA-256` обоих `.parquet`.

---

## Запуск обучения с нуля

Все пути в 53 тренировочных JSON-конфигах можно переписать под свою машину одним скриптом (оригиналы в репо не меняются):
```bash
python -B 01_solution_code/scripts/configure_paths.py \
  --data-root /path/to/data \
  --work-root /path/to/work \
  --raw-dir /path/to/competition \
  --sample-submission /path/to/competition/sample_submission.parquet \
  --dest-dir /path/to/work/configs
```

Полная последовательность команд (от `flatten.py` и билдеров признаков до обучения всех семейств и Stage-1.5 LightGBM) записана в [`01_solution_code/scripts/run_full_pipeline.sh`](01_solution_code/scripts/run_full_pipeline.sh).

Для быстрой сквозной проверки на чистой Linux GPU-машине есть скрипт [`01_solution_code/scripts/run_cleanroom_smoke.py`](01_solution_code/scripts/run_cleanroom_smoke.py):
```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B 01_solution_code/scripts/run_cleanroom_smoke.py \
  --raw-dir /path/to/competition \
  --sample-submission /path/to/competition/sample_submission.parquet \
  --work-dir /path/to/cleanroom_work \
  --receipt-out ./cleanroom_receipt.json \
  --smoke-steps 10 --threads 16
```

Перед открытием репозитория я прогнал этот скрипт целиком на чистом контейнере `Ubuntu 24.04 + CUDA 12.8 + RTX PRO 6000` (12 мин 47 сек): `pip install`, скачивание `competition.zip`, полный `flatten.py`, 22 билдера признаков, короткое CUDA/CPU обучение всех 5 семейств, побитовая проверка `reproduce_finals.py` и прогон `walkthrough.ipynb` (55 сек) прошли без ошибок. Подробный JSON-лог лежит в [`02_predictions_and_manifests/manifests/cleanroom_gpu_verification.json`](02_predictions_and_manifests/manifests/cleanroom_gpu_verification.json).
