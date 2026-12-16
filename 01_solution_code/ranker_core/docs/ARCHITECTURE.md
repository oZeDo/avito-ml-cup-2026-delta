# Архитектура `ranker_core`

Этот документ описывает поток данных, модульную структуру, точки расширения через `Registry` и полную матрицу структурной защиты от исторических багов ранних итераций пайплайна.

---

## 1. Общая архитектурная схема и поток данных

```mermaid
flowchart TD
    CFG["ExperimentConfig (JSON)\n7 Hard Contracts + config_hash"] --> PF["Preflight G1-G5\nSchema / SHA / Invariants / HW"]
    CFG --> DATA["Data Layer\nSplitStore + CausalBlockStore\n+ MultiBehRouter + ExtraFeatureStore"]
    DATA --> BATCH["LengthBucketBatcher\n+ Sync Multi-Lag + BatchTransfer"]
    BATCH --> ENC["InputEncoder (Zero Hooks)\nContent/Sim + CausalTabular\n+ Behavioral + Extra + TabR16/CtxComp\n+ INPUT_MODULES plugins"]
    ENC --> BB["Backbone (ARCHITECTURES)\nranker_v3 | joint | alt_v3 | diff\nslotsub | uf1 | uf2_pf"]
    BB --> HEAD["FP32OutputHead\n(autocast disabled, 0 ties)"]
    HEAD --> PB["PosBias (POS_BIASES)\nTrain-only confounding/anchor"]
    HEAD --> LOSS["CompositeLoss (LOSSES, FP32)\nIDCG-CE + SmoothNDCG(rank on s)\n+ Bias-Free Distill + Aux"]
    PB --> LOSS
    LOSS --> TR["Trainer + Watchdogs\nStep0Guard / CollapseWatchdog\nGradLogitGuard / SafeCheckpointer"]
    PF --> TR
    TR --> LEDGER["ExperimentLedger (ledger.jsonl)\n+ Atomic Checkpoints"]
    TR --> EVAL["MultiRegimeEvaluator\nL | G | P | PrealOLD | PrealGAP | test\n(Zero silent fallbacks)"]
    EVAL --> GATE["SignedPromotionGate\nA >= 2 SE, +a >= 1 SE\nd0 & d2 both > 0"]
    EVAL --> ENS["OfficialEnsembleAssembler\nJSON Recipe + nested_auto"]
    ENS --> GATE
    GATE --> SHIP["SubmissionShipper\nPSI check + SplitMix64 tie-break\n+ Verified Parquet Bijection"]
```

Текстовая (ASCII) проекция потока:

```text
ExperimentConfig (7 contracts)
  └─> Preflight (G1-G5) ──[fail fast]──X
  └─> Data (SplitStore / CausalBlockStore / MultiBehRouter / ExtraFeatureStore)
        └─> LengthBucketBatcher (sync multi-lag) -> BatchTransfer
              └─> InputEncoder (zero forward-hooks; + INPUT_MODULES plugins)
                    └─> Backbone (ARCHITECTURES: 7 orthogonal families)
                          └─> FP32OutputHead (strict float32 scores)
                                ├─[train only]─> PosBias (POS_BIASES) -> CompositeLoss (LOSSES, FP32)
                                │                  └─> Trainer + Watchdogs -> SafeCheckpointer + Ledger
                                └─[eval only]──> Predictor (strict eval(), no PosBias / no train drop)
                                                   └─> MultiRegimeEvaluator (L, G, P, PrealOLD, PrealGAP, test)
                                                         └─> OfficialEnsembleAssembler (JSON recipe)
                                                               └─> SignedPromotionGate (d0 & d2, SE)
                                                                     └─> SubmissionShipper (parquet)
```

---

## 2. Слои системы

| Слой | Пакет | Назначение |
|---|---|---|
| Core | `ranker_core.core` | Типизированные конфиги, 7 жёстких контрактов, `Registry`, `ExperimentLedger`, векторизованные метрики NDCG/PSI/paired SE |
| Data | `ranker_core.data` | Lazy memmap `SplitStore`, `CausalBlockStore` с явным `regime_roots`, `MultiBehRouter` (Numba LUT + gamma-lock), `LengthBucketBatcher`, генератор `synthetic` |
| Models | `ranker_core.models` | Компонуемый `InputEncoder`, 7 ортогональных бэкбонов, `FP32OutputHead`, изолированные train-only `PosBias` |
| Training | `ranker_core.training` | FP32-потери, `AdamW` / `MuonWSDCompositeOptimizer`, `LRScheduler`, `Step0ContractGuard`, `CollapseWatchdog`, `SafeCheckpointer`, `Trainer`, `Predictor` |
| Guards | `ranker_core.guards` | `run_preflight` (`G1–G5`), `feature_audit` (знак `target`, утечка собственного пользователя, PSI, clogit residual), `CanonicalSensorSampler` |
| Evaluation | `ranker_core.evaluation` | `MultiRegimeEvaluator`, `build_preal_gap_view`, `SignedPromotionGate`, `OfficialEnsembleAssembler`, `SubmissionShipper` |
| Ideas | `ranker_core.ideas` | Протокол `scaffold_idea` / `list_ideas` / `verify_idea` / `promote_idea` и плагины в `ideas/` |

---

## 3. Точки расширения через `Registry`

Все 6 глобальных реестров объявлены в `ranker_core.core.registry` (`ALL_REGISTRIES`). Повторная регистрация без `overwrite=True` запрещена (`SchemaError`), что исключает тихую перезапись компонентов.

| Реестр | Куда подключается | Контракт / интерфейс |
|---|---|---|
| `ARCHITECTURES` | `build_model(config)` -> `config.model.arch` | Подкласс `BaseBackbone(d, config, ...)` -> `forward(enc: EncodedFeed) -> BackboneOutput(xo, xa, extra_losses)` |
| `INPUT_MODULES` | `InputEncoder` -> `config.model.extra_input_modules` | `nn.Module` с `forward(x, batch, enc_ctx) -> (dx, optional_loss)` |
| `LOSSES` | `CompositeLoss` -> `config.loss.primary` | Функция или `nn.Module` в FP32, принимающая `(z, s, y, cm, ...)` -> тензор потерь по лентам `[B]` |
| `POS_BIASES` | `build_pos_bias(config.pos_bias)` -> `config.pos_bias.kind` | Модуль train-only позиционного смещения с `forward(batch, h=...) -> bias` и `reg_loss()` |
| `FEATURE_BUILDERS` | Сборщики и аудит признаков | Фабрика/билдер признаков, использующий `CanonicalSensorSampler` и валидируемый через `feature_audit` |
| `POSTPROCESSORS` | `OfficialEnsembleAssembler` / инференс-постобработка | Функция `(scores, ctx, **kwargs) -> scores_f32` (сохраняет форму и отсутствие NaN/Inf) |

### Безопасное автообнаружение плагинов

`discover_idea_plugins(ideas_root=None, promoted_root=None)` загружает:
1. `ideas/<name>/plugin.py` для всех неархивных идей (пропускает `_archive`, `archive`, `_template`, каталоги с файлом `ARCHIVED`/`.archived` или `"status": "archived"` в `meta.json`).
2. `ranker_core/plugins/<name>.py` и `ranker_core/plugins/<name>/plugin.py` (включая промоученные плагины).

Импорты дедуплицируются по каноническому пути (`_LOADED_PLUGINS`), поэтому повторный вызов строго идемпотентен.

---

## 4. Матрица «Исторический баг -> Структурная защита в `ranker_core`»

Ниже перечислены ключевые баги, выявленные в ходе инженерного аудита ранних версий пайплайна, и механизмы, которые делают их повторение невозможным.

| # | Исторический баг и последствие | Структурная защита в `ranker_core` |
|---|---|---|
| 1 | **Опечатка `f5v2_stay` в `PRV_DROP`** (в ранних скриптах оценки): имя столбца не проверялось, `f5v2_stay_floor` никогда не выбрасывался, PS70 завышался на 50–90u. | **Contract #5** (`config.py`) запрещает `"f5v2_stay"` и требует полный `F5V2_TRIO` при `prv_drop > 0`. **`CausalBlockStore`** (`feature_store.py`) и **Preflight G2** поднимают `SchemaError`, если хотя бы одно имя из `prv_drop_cols` отсутствует в реальных `{blk}_names.json`. |
| 2 | **`HIV_FEEDS_ALL=1` с `--feeds d5s1`** (Wave 1): обнулял 28.8M контентных эмбеддингов на днях 0–4 (66.48M строк вместо 81.56M). | **Contract #1** (`config.py`) требует строгую биекцию `data.feeds_all <-> data.feed_set == "full"`. **`Step0ContractGuard`** проверяет `expected_train_feeds` и `expected_emb_rows` на батче 0. |
| 3 | **Рассинхрон 206 vs 236 колонок в GEN3** (забытые `prehist` и `seqar` в `CAUS_EXTRA`). | **Contract #2** (`config.py`) сверяет `causal.expected_caus_dim` с `compute_caus_dim(blocks)` и требует `prehist` + `seqar` для семейств `gen3` / `gen4_w2`. `CausalBlockStore.open_split` проверяет число строк на **всех** блоках, а не только на первом. |
| 4 | **Инверсия знака в `symcand`** (первая версия сборщика): сенсоры train собирались по всем лентам (преимущественно упорядоченным), а val/test — по рандомизированным → обратный знак `sc_dead_loc14k` (+65.9u G / +110.5u P после фикса). | **`CanonicalSensorSampler(train_randomized_only=True)`** (`sensor_sampler.py`) принудительно фильтрует доноров train по `rf==1`. **`audit_click_sign`** (`feature_audit.py`) ловит инверсию знака до обучения. **Preflight G3** проверяет SHA-16 (`SYMCAND_SHA_RF1FIX = "ba184296d1d36537"`). |
| 5 | **Утечка собственного `target` в `hxf*`** (`build_extra_v4_unlocks.py` v1): более поздние ленты того же пользователя попадали в окно `(t, t+72h]`, давая 98.4% подсказку `target` на train. | **`CanonicalSensorSampler(exclude_own_user=True)`** исключает `donor_uid == target_uid` для ненулевых пользователей. **`audit_own_user_leakage`** сравнивает разрыв `target=1` / `target=0` у пользователей с поздними лентами и без них. |
| 6 | **Утечка градиента при `f5n_rf1_only`** (RankerV4): на лентах `rf==0` параметр `feed_f5n_cov=0` всё равно проталкивал градиент в энкодер. | Флаг **`causal.grad_mask_rf0=True`** + **Preflight G4.5** (*Masked-Branch Zero-Grad Check*) проверяет реальным `backward()`, что замаскированные кандидаты (`~cm`) и замаскированная ветка `ca` на `rf==0` дают строго нулевой градиент. |
| 7 | **BF16-ничьи в выходе** (RealMLP / одиночные TabM, −15..−50u по пессимистичному NDCG). | **Contract #6** (`train.fp32_head=True`), **`FP32OutputHead`** под `torch.autocast(enabled=False)`, **Preflight G4.4** (проверка `score.dtype == float32` и 0 ничьих), **`break_ties_splitmix64_f32`** перед экспортом parquet. |
| 8 | **Утечка train-окружения в eval** (`RF_W`, дропауты `PRV_DROP`/`BD_P`/`beh_drop`, `PosBias`). | Нет env-переменных; все дропауты и `PosBias` жёстко завязаны на `self.training`; отдельный **`Predictor`** работает строго в `eval()` без `pos_bias`; **Preflight G4.3** (*Train-vs-Eval Isolation*) проверяет детерминизм и независимость от `pos_bias`. |
| 9 | **Коллапс `W6_FV` на 6 эпохах с WSD** (−1 565u при `lr=2e-3` на `d5s1`). | **Contract #3** ограничивает `train.epochs <= 3.5` для WSD на неполных данных (`feeds_all=False`), если не задан `allow_long_wsd=True`. **`CollapseWatchdog`** останавливает обучение при падении `> max_collapse_u` (150u) от пика. |
| 10 | **Отсутствие `FAST_BEH_LUT`** (замедление CPU-выборки ~3×, 757–926 мс/шаг). | **Contract #4** требует `use_fast_lut=True` для каждого активного CPU-манифолда. **`BehavioralManifoldStore`** имеет встроенный Numba O(1) LUT с верифицированным паритетом `< 1e-6` против `np.searchsorted`. |
| 11 | **Неверная `gamma` в `beh64_v2`** (0.5 вместо 1.5) и неполный `_prep_jwork`. | **`BehavioralManifoldStore`** проверяет `required_gamma` по **всем 5 режимам** в `manifest.json` + **Preflight G3**. |
| 12 | **Перехват рангов `PosBias` (`PBE` rank hijack) и подавление дистилляции.** | **`SmoothNDCGLoss`** по умолчанию использует `ndcg_rank_mode="s"` (ранги по bias-free скору `s`, градиент по `z`) и `stable=True`. **`bias_free_distill_loss`** применяется напрямую к `s`, не искажая `PosBias`. |
| 13 | **Тихая подмена пропавших файлов val/test** (`P = Preal = G`, пропуск `test` в ансамбле, угадывание режима PreHist по подстроке пути). | Явный словарь `paths.regime_roots` (никакого угадывания по подстроке). **`MultiRegimeEvaluator`**, **`ExtraFeatureStore`** и **`OfficialEnsembleAssembler`** падают немедленно с `FileNotFoundError` при отсутствии любого требуемого режима или файла `test`. |
| 14 | **Непроверенный `--resume`** (продолжение старого запуска после патча с теми же формами тензоров). | **`SafeCheckpointer`** сохраняет `config_hash`, `caus_schema`, `version` атомарно (`tmp + os.replace`) и отказывается загружать чекпойнт (`ContractViolationError`) при любом несовпадении. |
| 15 | **Однодневное переобучение на val и смещение отбора** (`D13_S1` −27u Public, `WSP5`, `+20% numeric` −67.6u, best-of-5 заголовок ансамбля). | **`SignedPromotionGate`** требует `A >= 2 SE`, `+a >= 1 SE` и строго положительный прирост отдельно во вторник (`d0`) и четверг (`d2`). **`audit_member_swaps`** (порог `-20u` по G), **`cross_day_selection_check`** и **`nested_auto`** в `OfficialEnsembleAssembler`. |
| 16 | **Искажение Private-оценки: `PS70` и `PrealOLD` vs `PrealGAP`.** `PS70` повторяет `PRV_DROP`; в `PrealOLD` базовые причинные блоки свежее теста, а `symvt`/`symcand` видят будущее. | **`build_preal_gap_view`** собирает `PrealGAP` (`f5r/f5v2/v3kn/p4live` из `inval`, базовые блоки + `prehist` из `gap14`, `symvt/symcand` только по val). `PrealGAP` — первоклассный режим в `RegimeName` и `MultiRegimeEvaluator`. |
| 17 | **Утечки между фолдами пользователей и `--feeds full --pred_s1 1`.** | **Contract #7** блокирует cross-fold и unfolded `--init` (`LeakageDetectedError`). **Preflight G1** запрещает `feed_set="full"` с `export_s1=True`. **`Trainer.export_oof_predictions`** проверяет нулевое пересечение `eff_uid`. |
| 18 | **Разморозка `fbins` при `--freeze_steps`, несовпадение шага val/test, нестабильные ранги `--crank`.** | **`Trainer`** сохраняет исходную маску `requires_grad` перед заморозкой; **`MultiRegimeEvaluator`** фиксирует `ckpt_sha16` в `.meta.json` каждого режима; **`CausalTabularEncoder`** ранжирует с `stable=True`. |
