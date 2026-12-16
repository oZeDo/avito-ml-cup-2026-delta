# Признаки

Описание всех блоков признаков, которые идут на вход финальным моделям: где каждый блок считается, из каких данных строится и какие колонки внутри.

---

## Общая таблица

Все 25 финальных нейросетевых конфигов (`16` в `ranker_core`, `5` в `seq_tab_models`, `4` в `coldstart_wave4`) используют общий набор предрасчитанных сторов (`218` колонок `cache_causal/` + `133` колонки `extra_features` + `2` поведенческих манифолда) поверх сырых полей и онлайн-признаков.

| Слой | Блоки / модули | Колонок | Уровень данных | Где считается |
|---|---|---:|---|---|
| Сырые поля + онлайн-признаки | `f1..f5`, `category_id`, эмбеддинги, `sim_*`, `FeedStats`, `f_sent17`, `xray5`, `CleanCandGeo`, `TabR16`, `CtxComp` | на лету | Текущая лента | `ranker_core/ranker_core/models/inputs.py`, `layers.py` |
| Базовые блоки `cache_causal/` | `uk_c` (36), `oc_c` (27), `fs_c` (46), `tm_c` (8) — после `CAUS_DROP_14` | `117` (из `127`) | Прошлое | `feature_builders/02_causal_blocks/causal_stream.py` |
| Расширенные блоки `cache_causal/` | `f5r`, `f5v2`, `symvt`, `symcand`, `v3kn`, `p4live`, `p4own`, `p5own`, `p6zero`, `prehist` | `101` | Смешанный (см. §3) | `feature_builders/02_causal_blocks/build_*.py` |
| Дополнительные сторы `extra_features` | `live_fresh`, `hybrid_i2v`, `semantic_ease`, `extra_v4`, `seqar_full`, `rf_split`, `exact_i2i` | `133` | Смешанный (см. §4) | `feature_builders/04_p04_extra_stores/`, `02_causal_blocks/` |
| Поведенческие манифолды | `beh64_v2` (`64d`), `sppmi_w8_128d` (`128d`) | `2 × 15` скаляров + attention bias | Прошлое (`train`) / межленточные без `target` (`val`/`test`) | `feature_builders/03_behavioral_manifolds/` |
| Плагины и мосты `Wave-4` | `bt3s32` (32), `bt6q12` (12), `wave4_input_fixes`, `horizon_censor_v2`, `deep_hist_256_v1` | `44` (`Wave-4`) / `28` (`deep_hist`) | Прошлое (мосты) / текущая лента | `coldstart_wave4/`, `ranker_core/ideas/` |
| Stage-1.5 LightGBM residual | 10 OOF-потоков + контекст (38) + 26 `category-marginal` контрастов | `64` | Текущая лента (поверх OOF-потоков) | `stage15_gbdt/run_s15_v4_cat.py` |

Обозначения уровней данных ниже:
- **`Прошлое`** — строго `< t_F` или прошлые дни `train` (`d <= d_cut`), без доступа к будущим окнам и другим сплитам.
- **`Текущая лента`** — только кандидаты и история текущей ленты (`same-feed`), `0` межленточных обращений.
- **`Межленточные без target`** — неразмеченные наблюдения других пользователей и лент внутри сплита (`target` не читается; в стресс-режиме `val_P` обрезаются до `val`-only или `NaN`).

---

## 1. Сырые поля и онлайн-признаки нейросетей

- **Где считается:** `01_solution_code/ranker_core/ranker_core/models/inputs.py` и `layers.py` (для `TabM-PLR` — `01_solution_code/seq_tab_models/tabm/plr.py`).
- **Уровень данных:** `Текущая лента`.
- **Идея:** на GPU прямо во время `forward()` строятся геометрические и внутриленточные взаимодействия между 128-мерным эмбеддингом кандидата `Cn`, историей `Hn`, эмбеддингом пользователя `Un`, категорией `category_id` и признаками `f1..f5`. Все pad-позиции обнуляются на входе; `pos` в `eval()` не подаётся.

Основные группы онлайн-признаков в `InputEncoder`:
- **Сырые `f1..f5` + RBF-кодирование:** сами `f1..f5` (`5d`) и их разложение по гауссовым RBF-бинам (`fbins`).
- **`sim_features` (`27d`, `layers.py:429`):** косинусная близость кандидата к истории `cand × hist` — `max`, `mean`, средние `top-3` и `top-10`, `max` по последним `5` и `20` событиям, экспоненциальное затухание (`tau=20`), `max` отдельно по 8 группам `event_type`, 4 признака совпадения категории `samecat` (`log_cnt`, доля, `log_cnt` в последних 20, `max cos`), 2 признака `samecat & deep_et`, счётчики близких событий (`cos > 0.90`, `cos > 0.75`), `cos(Cn, Un)`, норма сырого вектора `/ 300`, и внутриленточные z-score для `max_hist_cos` и `cos(Cn, Un)`.
- **`sim_extra` (`10d`, `layers.py:514`):** `max cos` по последним `1 / 3 / 10` событиям, `max cos` отдельно по `event_source ∈ 0..4`, `log1p(best_pos) / 5.5` (насколько давно было лучшее совпадение) и вторая максимальная близость (`2nd best`).
- **`FeedStats` (`74d = 6 × 12 + 2`, `layers.py:586`):** порядковые и групповые статистики внутри ленты и внутри `(лента, категория)` по 12 базовым сигналам (`f1..f5`, `log1p(f5 / (f4 + 0.02)) / 4`, `f1 * f3`, `max_hist_cos`, `top3_hist_cos`, `cos(Cn, Un)`, `exp_hist_cos`, `max_last3_cos`).
- **`f_sent17` (`17d`, `inputs.py:2055`, когда включено):** 7 граничных флагов для `f1, f2, f3, f5` (`f1_min`, `f2_zero`, `f2_max`, `f3_min`, `f5_zero`, `f5_min`, `f5_max`), два кросса (`f1 - f3`, `f1_min * f3`), внутриленточный z-score по `(f1, f3, f4, f5)` (`4d`) и внутрикатегорийный z-score по `(f1, f2, f4, f5)` (`4d`).
- **`xray5` (`5d`, `inputs.py:2039`, когда включено):** контраст нормы кандидата к средней норме категории и ближайших соседей в ленте, норма лучшего матча в истории, сфокусированность истории пользователя `user_focus` и произведение `user_focus * hmx0`.
- **Обучаемая метрика `ta2` + `sim_feats_lm` (`26d`, `layers.py:542`) + `TargetAttn` (`layers.py:720`):** низкоранговая нелинейная проекция `(Cn, Hn, Un)` с пересчётом 26 дифференцируемых скаляров близости и многоголовым target-attention с дедупликацией повторов в истории (`HistoryRepDedup`).
- **`CleanCandGeo` (`cgeo=3`, `layers.py:879`):** геометрия `cand × cand` внутри ленты (локальная плотность конкурентов в исходной и обученной метрике, взаимодействия `U × C`).
- **`TabR16Module` (`inputs.py:1275`):** attention-агрегация по `top-16` ближайшим событиям истории с учётом `event_type`, `event_source`, бакета давности и `sink`-слота.
- **`CtxCompModule` (`compute_ctx_comp_13`, `inputs.py:1540` — `13` сырых + `13` feed-z = `26d`):** конкуренция кандидатов внутри ленты за пользователя и за слоты истории (`ctx_nd_top5u`, `ctx_nd_top5h`, `ctx_nd_hcent`, жёсткая и мягкая конкуренция по последним 32/128 событиям и отдельно по `et == 1`: `hn_top1w`, `hn_rrw`, `hn_bestrk`, `hn_margin`, `hn_soft05`, `hn_e1_rrw`, `hs_t10`, `hs_mutual`, `hs_k128`, `hs_e1`).
- **Унифицированное 4K-кодирование `extra_features` (`compute_extra_feat_4k`, `inputs.py:1114`):** каждый из 7 extra-сторов размерности `K` на входе превращается в `[signed_log1p, feed_z, stable_rank, is_missing]` (`4K` каналов в FP32) и подаётся через zero-init MLP.
- **Кодирование в `TabM-PLR` (`seq_tab_models/tabm/plr.py`):** собирает те же непрерывные признаки (`f1..f5`, онлайн-сходства, `cache_causal/`, `extra_features`, `beh`-скаляры — суммарно ~498 скаляров) и пропускает через train-only квантильный 24-биновый `PLR`-энкодер (`O(1)` по памяти).

---

## 2. Базовые блоки `cache_causal/` (`BASE_CORE_BLOCKS`: `127` сырых -> `117` активных)

Все 4 блока строятся одним файлом **`01_solution_code/feature_builders/02_causal_blocks/causal_stream.py`** через отсортированные по времени постинговые списки (`rank < thr(F)`, где `thr(F) = #{G : ts_G < t_F - lag}`). Для `train` задаются лаги (`lag5`/`lag8`/`lag10`), чтобы имитировать временной разрыв до `val`/`test`. В `val` и `test` колонка `target` никогда не читается.

### 2.1. `uk_c` — коллаборативная близость пользователей (`36` колонок, удалено `0`)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/causal_stream.py` (`UK_NAMES`)
- **Уровень данных:** `Прошлое` (строго `< t_F - lag`, `uid != uq`).
- **Идея:** ищет прошлых других пользователей, которые взаимодействовали с кандидатом (в истории, по `target == 1`, по пропускам в `train`), и измеряет косинусную близость их `user_embedding` к текущему пользователю.
- **Колонки (`36`):**
  - Все прошлые события истории с этим объявлением (`7`): `uk_h_n`, `uk_h_mean`, `uk_h_max`, `uk_h_top5`, `uk_h_cent`, `uk_h_kern`, `uk_h_cnt50` (число, среднее, макс, top-5, центроид, ядерная сумма, доля с `cos > 0.50`).
  - Прошлые события истории по группам `event_type` (`9`): `uk_hv1_{n,mean,max}` (просмотры/поверхностные), `uk_hv2_{n,mean,max}` (промежуточные), `uk_hvo_{n,mean,max}` (прочие).
  - Глубокие события истории (`4`): `uk_hd_n`, `uk_hd_mean`, `uk_hd_max`, `uk_hd_cent`.
  - Прошлые положительные `target == 1` в `train` (`5`): `uk_c_n`, `uk_c_mean`, `uk_c_max`, `uk_c_top3`, `uk_c_cent`.
  - Прошлые показы без целевого действия в `train` (`5`): `uk_s_n`, `uk_s_mean`, `uk_s_max`, `uk_s_top5`, `uk_s_cent`.
  - Ядерные контрасты и оценки вероятности (`6`): `uk_kctr10`, `uk_kctr04` (ядерный сглаженный rate положительных `target` при `tau = 0.10 / 0.04`), `uk_c_m_s`, `uk_cent_c_m_s` (разница близости к положительным и отрицательным), `uk_h_m_s`, `uk_cent_h_m_s` (близость к взаимодействовавшим в истории минус пропустившим).

### 2.2. `oc_c` — совместная встречаемость (item-item co-occurrence, `28` сырых -> `27` активных)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/causal_stream.py` (`OC_NAMES`)
- **Уровень данных:** `Прошлое` (`uid != uq`).
- **Идея:** считает пересечение истории текущего пользователя с прошлыми историями других пользователей, у которых встречался кандидат (взвешенно по давности, направлению, IDF/Adamic-Adar и BM25).
- **Колонки (`27` активных + `1` удалённая):**
  - Агрегаты `sum / nsum / nmax` по 4 режимам весов (`12`): `oc_all_{sum,nsum,nmax}` (все события), `oc_d_{sum,nsum,nmax}` (глубокие события), `oc_w3_{sum,nsum,nmax}` (узкое окно по позиции), `oc_fwd_{sum,nsum,nmax}` (направленные переходы).
  - Ресенси и классические веса коллаборативной фильтрации (`4`): `oc_all_rec`, `oc_d_rec`, `oc_aa` (Adamic-Adar), `oc_bm25` (BM25).
  - Статистики по перекрытию (`11`): `oc_cmax`, `oc_csum`, `oc_nz`, `oc_nzshare`, `oc_first`, `oc_n3`, `oc_n10`, `oc_qdeep`, `oc_occ`, `oc_used`, `oc_tdeep`.
  - *Удалена через `CAUS_DROP_14` (`1`):* `oc_hlen`.

### 2.3. `fs_c` — частоты, сглаженные конверсии и профили пользователя (`49` сырых -> `46` активных)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/causal_stream.py` (`FS_NAMES`)
- **Уровень данных:** `Прошлое` (`target` читается строго из прошлого `train`, окна обрезаются по `t_lab = min(t_F - lag, end_of_train)`).
- **Идея:** исторические счётчики показов и `target == 1` кандидата в `train`, структура его прошлых появлений в чужих историях по `event_type`/`event_source`, а также профиль самого пользователя (`user_id != 0`).
- **Колонки (`46` активных + `3` удалённых):**
  - Показы, положительные `target` и пропуски кандидата в `train` (`16`): `it_imp_{all,7d,3d,1d}`, `it_clk_{all,7d,3d,1d}`, `it_skip_{all,7d}`, `it_ctr_{all,7d,3d}`, `it_ctrs_{all,7d}` (сглаженные), `it_imp_3d_share`.
  - Появления кандидата в прошлых историях (`19`): `ih_{all,7d,3d,1d}`, по типам событий `ih_et0..ih_et7` (`8`), по источникам `ih_es1..ih_es5` (`5`), `ih_deep_share`, `ih_per_imp`.
  - Профиль пользователя в прошлом (`11`): `up_nfeeds_any`, `up_nfeeds_tr`, `up_imp_tr`, `up_clk_tr`, `up_ctr_tr`, `up_cat_imp`, `up_cat_clk`, `up_cat_ctr`, `up_it_cnt`, `up_it_flag`, `u_known`.
  - *Удалены через `CAUS_DROP_14` (`3`):* `lab_stale_d`, `up_dt_any_h`, `up_it_dt_h`.

### 2.4. `tm_c` — временные интервалы и интенсивность появлений (`14` сырых -> `8` активных)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/causal_stream.py` (`TM_NAMES`)
- **Уровень данных:** `Прошлое`.
- **Идея:** возраст, размах жизни и частота появлений объявления в лентах и историях.
- **Колонки (`8` активных + `6` удалённых):**
  - Активные (`8`): `tm_c_n`, `tm_c_first_d`, `tm_c_span_d`, `tm_h_first_d`, `tm_h_span_d`, `tm_any_first_d`, `tm_c_rate`, `tm_h_rate` *(из них 5 календарных колонок `tm_c_first_d`, `tm_c_span_d`, `tm_h_first_d`, `tm_h_span_d`, `tm_any_first_d` всегда маскируются через `BD_ALWAYS_15`, см. §8)*.
  - *Удалены через `CAUS_DROP_14` (`6`):* `tm_vt_n1d`, `tm_vt_n3d`, `tm_c_last_h`, `tm_h_last_h`, `tm_vt_n`, `tm_hvt_n`.

---

## 3. Десять расширенных блоков `cache_causal/` (`+101` колонка -> итого `218`)

Все 10 блоков подключены в `causal.blocks` каждого из 25 финальных конфигов (`117 + 101 = 218`).

### 3.1. `f5r` — траектория вещественного признака `f5` по лентам (`22` колонки)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_f5r.py` (`BASE_F5_NAMES`)
- **Уровень данных:** `Межленточные без target` (`0` обращений к `target`; на `train` берутся разреженные `rf == 1` донорные ленты, на `val`/`test` — `val+test`, на `inval/val` — только `val`). Текущая лента исключена (`s_ts != q_ts`, дедупликация по `(item_id, ts_rel)`).
- **Идея:** отслеживает, как меняется нормализованный признак `f5` (и соседний `f4`) у того же объявления в предыдущем, следующем и последнем его появлении в сенсорной сетке, плюс счётчики будущих появлений. Из 22 колонок 11 входят в `PRV_DROP_17` и 10 — в `BD_ALWAYS_15` (см. §8).
- **Колонки (`22`):**
  - Следующее появление (`8`): `f5n_d` (`s5_next - q5`), `f5n_dt` (лаг в часах), `f5n_rel`, `f5n_up_s` (знак изменения), `f4n_d` (`s4_next - q4`), `f5n_slope` (`dn / dt`), `f5n_frommin` (выход с минимума), `f5n2_d` (второе следующее появление).
  - Предыдущее появление (`3`): `f5p_d`, `f5p_dt`, `f5p_rel`.
  - Последнее и экстремумы в окне (`4`): `f5l_d`, `f5l_dt`, `f5max_d`, `f5min_d`.
  - Счётчики и флаги (`7`): `f5_nlater`, `f5_nearlier`, `f5_atmin`, `fa_6h`, `fa_24h`, `fa_48h`, `fa_total`.

### 3.2. `f5v2` — уточнённые переходы `f5` с нулевым сдвигом (`7` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_f5v2.py` (`NAMES`)
- **Уровень данных:** смешанный — кол. `2` (`f5v2_tr_trend`): `Прошлое`; кол. `6` (`f5v2_f5_ceil`): `Текущая лента`; кол. `0, 1, 3, 4, 5`: `Межленточные без target` (все 5 входят в `PRV_DROP_17`).
- **Идея:** разделяет случаи «будущего появления нет» (`nofut`) и переходы от нижней/верхней границы шкалы `f5` (`1/62` и `61/62`), плюс чистый тренд в плотном `train`.
- **Колонки (`7`):**
  - `f5v2_comb_sgn_nofut`, `f5v2_comb_pd_nofut` (знак и probit-разница `f5_now` к прошлому наблюдению, когда будущих нет), `f5v2_tr_trend` (`f5_last_tr - f5_first_tr` в `train < t_cut`), `f5v2_stay_floor`, `f5v2_leave_floor` (осталось на минимуме `1/62` / ушло вверх), `f5v2_eq_gt6` (`f5` не менялось дольше 6 часов), `f5v2_f5_ceil` (значение на верхнем потолке `61/62`).

### 3.3. `symvt` — симметричные межпользовательские сенсоры и коллаборация (`16` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_symvt.py` (`NAMES`)
- **Уровень данных:** `Межленточные без target` (строго другие пользователи `p_uid != q_uid`, `p_gid != q_gid`; фиксированное окно `k_win = 43,018` ближайших лент и локальное `k_loc = 14,400`, чтобы убрать сдвиг от пропущенных дней; в `val_P` — только `val`).
- **Идея:** замеряет свежую активность объявления в историях других пользователей и коллаборативное пересечение с историей/эмбеддингом текущего пользователя без устаревания `train`.
- **Колонки (`16`):**
  - Счётчики и доли в чужих историях (`9`): `sym_any_all`, `sym_clk_all` (`et == 1 & es == 1`), `sym_deep_all` (`2 <= et <= 9`), `sym_top8_all`, `sym_top32_all`, `sym_loc_all`, `sym_loc_top32`, `sym_clk_ratio`, `sym_deep_ratio`.
  - Симметричная коллаборация (`7`): `sym_oc_cnt`, `sym_oc_w`, `sym_oc_aa`, `sym_oc_max` (пересечение историй), `sym_uka_mx`, `sym_uka_k10`, `sym_uka_cent` (близость `user_embedding` к пользователям, у которых встречался товар).

### 3.4. `symcand` — симметричная «выгораемость» и контекст показов (`4` колонки)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_symcand_hb_rf1fix.py` (`SYMCAND_NAMES`)
- **Уровень данных:** `Межленточные без target` (строго `rf == 1` донорные ленты в `train`, чтобы исключить инверсию знака между `rf == 0` и `rf == 1`; строго `uid != uq` и `gid != gq`).
- **Идея:** сопоставляет число показов кандидата другим пользователям с числом его попаданий в их истории (выявляет объявления с частыми показами без отклика).
- **Колонки (`4`):** `sc_dead_loc14k`, `sc_dead_loc14k_allh` (индикаторы показов без отклика в локальном окне 14.4k лент), `sc_pers_ctr` (сглаженная доля попаданий в чужие истории на показ), `sc_cand_f2z_mean` (средний z-score `f2` кандидата в других лентах).
- *(Скрипт также умеет собирать 6-колоночный блок `hb`, но в финальные конфиги входит только `symcand`.)*

### 3.5. `v3kn` — семантические kNN-соседи в `train` и живом каталоге (`12` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_kn_f13_v3.py` (`NAMES`)
- **Уровень данных:** кол. `0..5, 10..11` — `Прошлое` (`0 target`); кол. `6..9` (`v3kn_vt_*`) — `Межленточные без target` (неразмеченный каталог `val+test` или `val`-only в `P`, `j != i`).
- **Идея:** находит `top-32` ближайших по 128d контентному эмбеддингу соседей в прошлом `train` и в текущем каталоге, чтобы перенести плотность клонов и средние характеристики на холодные объявления.
- **Колонки (`12`):**
  - kNN по `train` (`6`): `v3kn_cos1_gap`, `v3kn_cos32_gap`, `v3kn_n90` (доля близких клонов `cos > 0.90`), `v3kn_lpos_c`, `v3kn_top15_x10` (средняя позиция и доля топ-15 у `train`-соседей), `v3kn_limp` (нормированная экспозиция соседей).
  - kNN по живому каталогу (`4`): `v3kn_vt_cos1_gap`, `v3kn_vt_cos32_gap`, `v3kn_vt_n90`, `v3kn_vt_f4` (взвешенное среднее `f4` у топ-32 клонов).
  - Исторические средние `f1`/`f3` самого объявления в `train` (`2`): `v3kn_f1_tr`, `v3kn_f3_tr`.

### 3.6. `p4live` — живые межпользовательские клоны и `event_type == 9` (`6` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_p4_core12.py` (`P4LIVE_NAMES`)
- **Уровень данных:** `Межленточные без target` (строго `j != i` и точный leave-one-user-out `u_g != u_f`).
- **Идея:** близость кандидата к объявлениям с множественными глубокими взаимодействиями в живом каталоге, контраст `user_embedding` «покупатели минус просмотрщики» и пропущенный в `fs_c` счётчик `h_et == 9`.
- **Колонки (`6`):** `p4l_dp2_ldeep`, `p4l_ukcl_hmc_max`, `p4l_ukcl_hmc_wcos`, `p4l_ukcl_c_wcos`, `p4l_fc2_cos32_gap`, `p4l_sym_et9`.

### 3.7. `p4own` — внутриленточные центрированные сходства с собственной историей (`6` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_p4_core12.py` (`P4OWN_NAMES`)
- **Уровень данных:** `Текущая лента`.
- **Идея:** центрирование и z-нормировка косинусов внутри ленты убирают сдвиг среднего косинуса между `train` и `val`/`test`.
- **Колонки (`6`):** `p4o_uh_cos_sc_top3` (top-3 внутри той же категории), `p4o_uh_argmax_deep` (глубокое ли событие дало `argmax`), `p4o_uh_cos_sc_m_dc` (разница косинуса к своей и чужим категориям), `p4o_fd_centroid_sim` (близость к центроиду ленты), `p4o_hs_max_et2`, `p4o_hs_max_et3` (макс по `h_et == 2` и `h_et == 3`).

### 3.8. `p5own` — внутриленточная конкуренция заменителей и усталость от повторов (`8` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_p5own.py` (`P5OWN_NAMES`)
- **Уровень данных:** `Текущая лента`.
- **Идея:** сравнивает кандидата не со всей лентой, а с ближайшими товарами-заменителями внутри этой же ленты (`S[i,j] > 0.80` / top-5 клонов), а также отделяет узкий пик интереса от широкого и измеряет насыщение по самым свежим `h[0:4]`.
- **Колонки (`8`):** `p5o_sub_m_ue80`, `p5o_sub_m_ue_soft05`, `p5o_sub_d_uedot`, `p5o_sub_d_hstop10`, `p5o_cat_cent_m_fd`, `p5o_hs_top3_m_top10`, `p5o_rec4_max_m_all`, `p5o_rec4_max_m_mean`.

### 3.9. `p6zero` — переходы категорий, локальные всплески и ортогональный `es == 0` (`8` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_p6zero.py` (`P6ZERO_NAMES`)
- **Уровень данных:** `Прошлое` (статические матрицы `64 × 64` по категориям считаются строго по `train` без `target`) + `Текущая лента`.
- **Идея:** марковская матрица переходов категорий из `train`, размер локального кластера вокруг лучшего совпадения в истории `best_j`, асимметрия «до и после `best_j`», ортогонализированное направление `es == 0` (Грам–Шмидт) и синергия `f5 × ue_cos` (работает и при `H == 0`).
- **Колонки (`8`):** `p6z_mk_h0_et1`, `p6z_am_crun`, `p6z_am_nxt_m_prv`, `p6z_orth_cat_es0`, `p6z_orth_glob_es0`, `p6z_am_aft_m_bef`, `p6z_cat_ctr_prior`, `p6z_agree_f5_ue`.

### 3.10. `prehist` — выбывшая до-ленточная история пользователя (`12` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_pre256_own_hist_v1.py` (`PREHIST_FEAT_NAMES`)
- **Уровень данных:** `Прошлое` (строго более ранние ленты того же `user_id != 0` в `train`, `0 target`, строго дедуплицировано от текущего окна `H <= 256`).
- **Идея:** у 28.25% лент `test` часть старых событий уже выпала за лимит `H = 256` или TTL, но сохранилась в более ранних лентах `train` этого пользователя. Блок измеряет близость кандидата именно к выбывшим событиям.
- **Колонки (`12`):** `pre_has_hist`, `pre_relu_top3_raw`, `pre_relu_top3_z`, `pre_relu_max_raw`, `pre_relu_max_z` (насколько старое совпадение сильнее текущего окна), `pre_cos_max_raw`, `pre_cos_max_z`, `pre_cos_top3_z`, `pre_cos_rec64_max_z`, `pre_cos_soft15_z`, `pre_cat_ratio_z`, `pre_item_exact_hit`.

---

## 4. Семь дополнительных фиче-сторов `extra_features` (`133` колонки)

Подключаются в `extra_features` всех 25 финальных конфигов с feed-дропаутом `drop_feed = 0.05..0.15` во время `train()`.

### 4.1. `live_fresh` — свежие краткосрочные счётчики и 4 horizon-колонки (`15` колонок)
- **Файл:** `01_solution_code/feature_builders/04_p04_extra_stores/build_live_fresh_f13_v1.py` (`COL_NAMES`)
- **Уровень данных:** кол. `0..3` — `Текущая лента`; кол. `4..10` — `Прошлое` (`t_other < t_feed`, `uid != uq`, `100% rf == 1` сетка); кол. `11..14` (`hxf_*`) — `Межленточные без target` (будущее окно `K_FUT = 14,300` лент, `uid != uq`, `100% NaN` в `val_P`, в обучении маскируются с вероятностью `0.25` — `m4p25`).
- **Идея:** добавляет к базовым блокам быстрые ~1-дневные и ~3-дневные окна (вместо 7–14 дней), чистый сигнал «перепоказа» холодных товаров и сглаженный эмпирический байес по чужим историям.
- **Колонки (`15`):**
  - Внутриленточные (`4`): `lf_cat_frac_in_feed`, `lf_f5_is_ceil_61_62`, `lf_h_cos_old8_m_rec`, `lf_cc_cnt95_log`.
  - Прошлое `1d / 3d` (`7`): `lf_cp_imp_k7`, `lf_cp_imp_k21`, `lf_cp_imp_fresh_k21`, `lf_hp_conv_surp_k7`, `lf_eb_ctr_k21`, `lf_hp_non1_k21`, `lf_c_recency_logh`.
  - Будущее окно `K_FUT` (`4`, под маской `m4p25`): `hxf_cf_imp_k14`, `hxf_cf_imp_fresh_k14`, `hxf_eb_fut_ctr_k14`, `hxf_t8_k14`.

### 4.2. `hybrid_i2v` — индуктивный гибридный Item2Vec 128d (`16` колонок)
- **Файл:** `01_solution_code/feature_builders/04_p04_extra_stores/build_hybrid_i2v_128d.py` (`COL_NAMES`)
- **Уровень данных:** `Прошлое` (по умолчанию `--include_vt_hist 0`: строго истории `train`, 4 user-disjoint фолда `SplitMix64`, `allow_labels=False`, `0 target`).
- **Идея:** объединяет контентный мост `BridgeMLP(c_emb, category_id)` и ID-эмбеддинг с 50% ID-дропаутом под взвешенным по `event_type` направленным InfoNCE — за счёт этого холодные товары (`vid == -1`) проецируются в то же 128d пространство, что и тёплые, а события с `h_emb == -1` восстанавливаются по ID.
- **Колонки (`16`):** `i2v_max_all`, `i2v_mean_all`, `i2v_top3_all`, `i2v_max_rec16`, `i2v_wmean_rec16`, `i2v_fwd_rec16` (направленный прогноз), `i2v_max_et9`, `i2v_max_deep`, `i2v_max_es1`, `i2v_max_es0`, `i2v_samecat_max`, `i2v_samecat_mean`, `i2v_xcat_max`, `i2v_cc_mean` (среднее по ленте, работает при `H == 0`), `i2v_c_deg_log`, `i2v_bridge_cos_diff`.

### 4.3. `semantic_ease` — семантический EASE^R / EDLAE по 16 384 кластерам (`16` колонок)
- **Файл:** `01_solution_code/feature_builders/04_p04_extra_stores/build_semantic_ease_cf_v1.py` (`COL_NAMES`)
- **Уровень данных:** `Прошлое` (4 user-disjoint фолда `train`, строгие дневные отсечки, `0 target`).
- **Идея:** кластеризует центрированные по категориям контентные эмбеддинги в 16 384 семантических узла и решает замкнутый EASE^R / EDLAE + асимметричные переходы `old -> rec` + ко-визиты, поэтому коллаборативная фильтрация обобщается на редкие и холодные товары.
- **Колонки (`16`):** `sease_samecat_sum`, `sease_samecat_mean`, `sease_xcat_sum`, `sease_xcat_mean`, `sedlae_samecat_mean`, `sedlae_xcat_mean`, `sedlae_rec16_samecat`, `sedlae_et910_all`, `sedlae_es1_samecat`, `sedlae_es0_samecat`, `sbdir_samecat_mean`, `srawcos_samecat_mean`, `srawcos_cc`, `sease_cc`, `snode_self_cnt`, `snode_self_rec16`.

### 4.4. `extra_v4` — прошлый вектор пользователя и чистые `uid != uq` окна (`14` колонок)
- **Файл:** `01_solution_code/feature_builders/04_p04_extra_stores/build_extra_v4_unlocks.py` (`COL_NAMES`)
- **Уровень данных:** кол. `0..1` (прошлый `user_embedding` `<= ts - 24h`) и кол. `2..6` (`< ts`, `uid != uq`) — `Прошлое`; кол. `7..13` (`f5n_*`, `hxf*`) — `Межленточные без target` (строго `> ts` и строго `uid != uq`, `100% NaN` на `val_P`, только `val` на `val_PrealOLD`).
- **Идея:** фиксирует эволюцию интересов пользователя по его прошлым `user_embedding`, добавляет `uid != uq` счётчики по полной истории `H = 256` и чистые (без утечки собственного пользователя) бинарные флаги движения `f5`.
- **Колонки (`14`):**
  - Прошлый `user_embedding` (`2`): `u_past_cos_mean`, `u_past_cos_last`.
  - Прошлые окна других пользователей (`5`): `aux_hxp256_all_k14`, `aux_hxp256_es1_k14`, `aux_hxp256_et9_k14`, `aux_eb_live_lctr_k14`, `aux_f5p_after1h_d`.
  - Будущие окна других пользователей (`7`): `f5n_after1h_d`, `f5n_up_24h_flag`, `f5n_15m_dn_6h`, `f5n_dn_72h_flag`, `hxf32_any_72h`, `hxf256_es1_72h`, `hxf256_et9_72h`.

### 4.5. `seqar_full` — скоры авторегрессионного next-item трансформера (`18` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/pretrain_seq_ar_v1.py` + `export_seqar_full_d013_v1.py` (`SEQ_AR_FEAT_NAMES`)
- **Уровень данных:** `Прошлое` (2 user-disjoint фолда `SplitMix64`, обучение строго на первых лентах пользователей `train`, `0 target`, `0 pos`, с маскированием повторных товаров).
- **Идея:** 6-слойный каузальный трансформер (`d=384`) предсказывает следующее новое событие на горизонтах `delta ∈ {1, 2, 3, 4}` и отдельно высокоинтентные события (`h_et ∈ {6, 8, 10}`) в контентном пространстве, поэтому даёт сильный сигнал и на холодных товарах.
- **Колонки (`18`):**
  - Прогнозы следующих событий (`7`): `sar_qany_h1`, `sar_qany_h2`, `sar_qany_h3`, `sar_qany_h4`, `sar_qany_mix`, `sar_qint` (высокоинтентная голова), `sar_qint_minus_any`.
  - Внутриленточные нормировки и вероятности категории (`6`): `sar_qany_z`, `sar_qany_rk`, `sar_qint_z`, `sar_qint_rk`, `sar_logp_cat`, `sar_logp_cat_z`.
  - Близость в пространстве обученной башни товаров `ItemTower` (`5`): `sar_fitem_hmax`, `sar_fitem_htop3`, `sar_fitem_hmean`, `sar_fitem_hrec`, `sar_fitem_cent_nov`.

### 4.6. `rf_split` — разделённые статистики `rf == 1` vs `rf == 0` (`10` колонок)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_rf_split_full_d5.py` (`RF_SPLIT10_NAMES`)
- **Уровень данных:** `Прошлое` (строго `d <= D - 5` для `train`, `d <= 8` для `val_G`, `d <= 13` для `val_P`/`test`; все холодные товары = `0.0`).
- **Идея:** в базовых блоках `rf == 0` и `rf == 1` смешаны. Разделение по `train_rand_feeds.npy` даёт несмещённую частоту попадания в случайный пул `n_rnd`, чистый `rf == 1` rate положительных `target` и разницу глубины показа между продакшн-выдачей и случайной.
- **Колонки (`10`):** `rf_r_sh_cat_eb`, `rf_r_sh_cat_z` (доля случайных показов vs средняя по категории), `rf_only_rnd`, `rf_ht_hist_vs_rnd`, `rf_ht_short30`, `rf_ht_short50` (отношение коротких органических лент к `n_rnd`), `rf_lM_org`, `rf_lM_diff`, `rf_ctr_rnd` (сглаженный `rf == 1` rate положительных `target`), `rf_log_n_rnd`.

### 4.7. `exact_i2i` — точный несжатый граф переходов и Swing (`44` колонки)
- **Файл:** `01_solution_code/feature_builders/02_causal_blocks/build_exact_graph_i2i_v3.py` (`FEAT_NAMES`)
- **Уровень данных:** `Межленточные без target` (`0 target`; для `train_lag5` — строго `train_max_day = 4 / 8`, для `val_P` — `train + val`, для `val_G`/`test` — `train + val + test`, с кросс-сплитовой дедупликацией пользователей, `uid != q_uid`, внешними 2-hop мостами `b not in H(f)` и точным вычитанием self-pool `-1 / sqrt(M)`).
- **Идея:** в отличие от низкорангового SVD, сохраняет точные парные веса графа (1-hop SPPMI, направленные переходы, 2-hop мосты, Alibaba Swing, ко-показы кандидатов и конъюнктивный User-User CF).
- **Колонки (`44`, 7 подблоков):**
  - 1-hop SPPMI (`7`): `ex1_sum`, `ex1_max`, `ex1_top3`, `ex1_rec`, `ex1_hi`, `ex1_nz`, `ex1_mean_nz`.
  - Направленные переходы `h -> c` и асимметрия (`8`): `dir_pfwd_sum`, `dir_pfwd_max`, `dir_pfwd_rec`, `dir_pfwd_hi`, `dir_pbwd_sum`, `dir_log_asym`, `dir_asym_ratio`, `dir_fwd_nz`.
  - 2-hop SPPMI + внутрикатегорийный гейт (`9`): `ex2_sum`, `ex2_rec`, `ex2_hi`, `ex2_last5`, `ex2_maxb`, `ex2_nbridge`, `ex2_sc_sum`, `ex2_sc_rec`, `ex2_sc_nbridge`.
  - Alibaba Swing (`5`): `sw_sum`, `sw_max`, `sw_rec`, `sw_hi`, `sw_nz`.
  - Ко-показные мосты пула кандидатов (`8`): `pb1_dir_{sum,rec,hi,nz}`, `pb2_spm_{sum,rec,hi,nz}`.
  - Внутриленточный `cand × cand` SPPMI (`4`): `c2c_spm_mean`, `c2c_spm_max`, `c2c_spm_top3`, `c2c_spm_nz`.
  - Конъюнктивный User-User CF (`|H_f ∩ H_v| >= 2`, `3`): `u2u_score_sum`, `u2u_score_max`, `u2u_n_users`.

---

## 5. Два поведенческих манифолда (`beh1`, `beh2`)

- **Где считается:** `01_solution_code/feature_builders/03_behavioral_manifolds/build_beh_pool_v2.py` (`beh64_v2`, `64d`) и `build_beh_sppmi_w8.py` (`sppmi_w8_128d`, `128d`).
- **Уровень данных:** для `train` (`beh_tr_d0_4`, `beh_tr_d0_8`) — `Прошлое`; для `val_P` — неразмеченный пул `train + val`; для `val_G`/`test` — `Межленточные без target` (`0 target`, защита от самоотскока `distinct_users >= 2`).
- **Идея:** `beh64_v2` строит сглаженную SVD-факторизацию двудольной матрицы «пользователь–объявление» (пулы + истории с весами по `event_type`, `gamma = 1.5`); `sppmi_w8_128d` строит 128d спектральные эмбеддинги на сдвинутой матрице PPMI по локальным окнам `w = 8` в историях.
- **Как подаются в модели (`ranker_core/models/inputs.py` — `BehavioralEncoder` и `compute_beh_scalars`):**
  - Для каждого из 2 манифолдов на лету считаются **15 инвариантных к повороту скаляров**: `9` сырых (`cb_ok`, `deg_feat`, `u_rec6`, `u_rec16`, `beh_sub_contrast`, `max_all`, `max10`, `top3`, `deep_mx`) + `6` центрированных по тёплым кандидатам ленты (`fc_center = True`).
  - Попарные косинусы `beh_sim_ch` и `beh_sim_cc` подаются как обучаемые attention bias в cross-attention и self-attention трансформеров.
  - `BehImputeModule` (включён в `ranker_core`) проецирует контентные эмбеддинги холодных объявлений внутрь модели, а в `TabM-PLR v2` (`s7012`, `s7052`) дополнительно применяется ортогональное прокрустово выравнивание базиса (`seq_tab_models/scripts/fit_procrustes_beh.py`) между режимами.

---

## 6. Плагины и cold-start мосты (`Wave-4`, `horizon_censor_v2`, `deep_hist_256_v1`)

### 6.1. `BT3` (`bt3s32`, `32` признака — во всех 4 моделях `Wave-4`)
- **Файл:** `01_solution_code/coldstart_wave4/bt3_content_beh_bridge/bt3_plugin.py` + замороженные веса `checkpoints/bridge_b_cloud_192d.pt` (`5.04M` параметров).
- **Уровень данных:** `Прошлое` (обучен строго на warm-товарах `train`, `0%` пересечения с `val`/`test`, `0 target`, заморожен).
- **Идея:** проецирует `(Content_128d, category_id)` на единичную сферу объединённого 192d поведенческого пространства (`64d beh64_v2` + `128d sppmi_w8_128d`) — работает на 100% холодных товаров `test` и ранних дней `d0..d4` без ID-таблиц.
- **Признаки (`32d` = `8` метрик × `2` подпространства [`64d`, `128d`] × `[raw, feed_z]`):**
  `b_metric_mean`, `b_metric_max`, `b_metric_top3`, `b_metric_rec5`, `b_metric_rec20`, `b_metric_exp_mean` (`exp(-h/20)`), `b_metric_samecat`, `b_metric_cand_mean` (центральность среди кандидатов ленты).

### 6.2. `BT6` (`bt6q12`, `12` признаков — во всех 4 моделях `Wave-4`)
- **Файл:** `01_solution_code/coldstart_wave4/bt6_bridge_q/bt6_bridge_q_plugin.py` + `extract_bridge_q_dataset.py` + замороженные веса `checkpoints/bridge_q_mse_mlp.pt` (`3.24M` параметров).
- **Уровень данных:** `Прошлое` (обучен строго на warm-товарах `train` с `tot >= 15`, `0%` пересечения с `val`/`test`, `0 target`, заморожен).
- **Идея:** по чистому `(Content_128d, category_id)` предсказывает унарный профиль поведенческого качества объявления (работает и при `H == 0`, где нет истории пользователя).
- **Полные 12 выходов `BridgeQMLP` (`TARGET_NAMES`) и выбранные 6 (`keep_indices = [0, 1, 2, 3, 6, 11]`):**
  - **Выбраны в плагине (`6 raw + 6 feed_z = 12d`):** [0] `log1p_tot`, [1] `p_et_ge2_given_tot`, [2] `p_et_ge6_given_tot`, [3] `p_et_ge8_given_tot`, [6] `p_et_ge6_given_et_ge2`, [11] `et_entropy`.
  - *Остальные 6 выходов чекпойнта (в `bt6q12` не подаются):* [4] `p_et_ge9_given_tot`, [5] `p_et_eq10_given_tot`, [7] `p_et_ge8_given_et_ge2`, [8] `p_et_ge9_given_et_ge2`, [9] `p_es_ge6_given_tot`, [10] `p_recent10_given_tot`.

### 6.3. Прочие модули-плагины
- **`wave4_input_fixes` (`coldstart_wave4/wave4_pack/wave4_fixes_and_trainval_plan.py`, все 4 модели `Wave-4`):** `Текущая лента` — возвращает в `same_ch` совпадения категорий для 14–16% событий истории без эмбеддинга (`h_emb == -1`) и добавляет совпадения по источникам `event_source ∈ 5..30` (базовый `sim_extra` покрывал только `0..4`).
- **`deep_hist_256_v1` (`ranker_core/ideas/deep_hist_256_v1/plugin.py`, 2 модели `slotsub`):** `Текущая лента` — `28` FP32-скаляров + slow-decay target-attention по всей длине истории до `H = 256` без обрезания на 128 (глубокие события `et != 1` в 51–65% случаев лежат при `pos >= 128`).
- **`horizon_censor_v2` (`ranker_core/ideas/horizon_censor_v2/plugin.py`, 3 модели `ranker_core`):** на этапе `train()` синтетически цензурирует будущие колонки `f5r`/`f5v2` и `fa_*` под случайный горизонт `H_eff` (сохраняя 35% лент нецензурированными), чтобы модель не опиралась на длину доступного окна.

---

## 7. Признаки Stage-1.5 LightGBM (`64` колонки)

- **Файл:** `01_solution_code/stage15_gbdt/run_s15_v4_cat.py` (`FEATURE_NAMES_NOCAT`, `FEATURE_NAMES_CAT`) + обучение в `run_s15_v4_cat_clean_v2.py`.
- **Уровень данных:** `Текущая лента` (считается поверх 10 RMS-нормализованных OOF-потоков на чистых `rf == 1` лентах: 4 базовые нейросети `P1..P4` + 2 `TabM` + `RealMLP` + 3 `GBDT`). Замороженный позиционный байас `upe_frozen_v1` (`fit_frozen_upe_v1.py`) подаётся только как `init_score` при обучении и равен `0.0` на инференсе; строго каузальная маска `causal_warm_c_masks.npz` (`build_causal_warm_masks.py`) используется только для обнуления контрастов на `cold`-строках и никогда не подаётся как признак.
- **Идея:** собирает внутриленточные разрывы, softmax-вероятности и `category-marginal` контрасты (вероятностную массу категории в ленте и согласие разных семейств моделей по доминирующей категории). Обучается с кастомным объективом `idcg_ce_warm_only_grad_hess` строго по `warm`-строкам (`0.0` residual на `cold`).
- **Колонки (`64` = `38` базовых + `26` `category-marginal`):**
  - Базовый линейный скор `base` (`6`): `base_sc`, `base_z`, `base_gap1`, `base_loo1`, `base_prob`, `base_fstd`.
  - Четыре базовые нейросети `P1..P4` (`16`): `p{1..4}_z`, `p{1..4}_gap1`, `p{1..4}_loo1`, `p{1..4}_prob`.
  - Разброс и разницы между нейросетями (`4`): `p06_z_std`, `p06_z_span`, `p2_m_p1`, `p3_m_p1`.
  - Warm-центрированные отклонения других семейств (`5`): `tabm_w_dw`, `tabm_s_dw`, `rmlp_dw`, `gbdt_dw`, `tabm_prob_dw`.
  - Простой контекст ленты (`7`): `c_cat_feed_share`, `h_same_cat_logcnt`, `h_same_cat_share`, `feed_M_log`, `feed_H_log`, `f1_z`, `f5_z`.
  - **26 `category-marginal` контрастов:**
    - Распределение вероятностной массы по категориям в `base` (`8`): `cat_prob_mass`, `cat_max_vs_feed_max`, `gap_samecat_max`, `cat_log_lift`, `cat_within_share`, `top2_cat_mass_gap`, `cat_rank_of_max`, `cat_entropy_feed`.
    - Согласие и разброс `P1..P4` по массам категорий (`8`): `p06_cat_mass_mean`, `p06_cat_mass_std`, `p06_cat_mass_min`, `p06_cat_mass_max`, `p06_frac_top1_same_cat`, `p06_cat_maxgap_mean`, `p06_cat_maxgap_std`, `p2_m_p1_cat_mass`.
    - Кросс-семейные расхождения `TabM` и `GBDT` против `P1..P4` по категориям (`6`): `tabm_m_p06_cat_mass`, `gbdt_m_p06_cat_mass`, `tabm_m_p06_cat_maxgap`, `gbdt_m_p06_cat_maxgap`, `all6_frac_top1_same_cat`, `p3_m_p1_cat_mass`.
    - Взаимодействие с историей пользователя и конкуренцией в категории (`4`): `cat_mass_x_h_cat_share`, `cat_mass_m_h_cat_share`, `gap_sc_x_cat_mass`, `feed_cat_div_ratio`.

---

## 8. Маскируемые и удаляемые колонки

Все списки зафиксированы в `01_solution_code/ranker_core/ranker_core/core/types.py` и проверяются контрактами при загрузке (`feature_store.py`):

1. **`CAUS_DROP_DEFAULT` (`14` имён — жёстко удаляются при загрузке `BASE_CORE_BLOCKS`):**
   - `oc_hlen` (`oc_c`), `lab_stale_d`, `up_dt_any_h`, `up_it_dt_h` (`fs_c`), `tm_vt_n1d`, `tm_vt_n3d`, `tm_c_last_h`, `tm_h_last_h`, `tm_vt_n`, `tm_hvt_n` (`tm_c`), плюс 4 устаревших имени вне этих 4 блоков (`emb_missing`, `fd_M`, `u_H`, `u_norm`).
   - *Зачем:* нестабильные колонки с сильным сдвигом `train -> test`. Из 127 сырых колонок `BASE_CORE_BLOCKS` после удаления 10 совпадений остаётся ровно `117`.

2. **`BD_ALWAYS_15` (`15` колонок — включено во всех 25 финальных конфигах через `bd_always = "auto15"`):**
   - `fa_total`, `fa_48h`, `fa_24h`, `fa_6h`, `f5l_dt`, `tm_c_first_d`, `tm_any_first_d`, `tm_h_first_d`, `tm_h_span_d`, `tm_c_span_d`, `f5n_dt`, `f5p_dt`, `f5n_up_s`, `f5_nlater`, `f5_nearlier`.
   - *Зачем:* календарные спаны и абсолютные счётчики/лаги, распределение которых дрифтует между 14-дневным `train`, 3-дневным `val` и 4-дневным `test`. Дополнительно во время `train()` блоки `bd_blocks = ["f5r", "f5v2"]` целиком дропаются с вероятностью `bd_p = 0.10`.

3. **`PRV_DROP_COLS_DEFAULT` (`17` колонок — обнуляются в стресс-режиме `P` и доступны для тренировочного дропа):**
   - `f5n_d`, `f5n_rel`, `f5n_frommin`, `f5n_slope`, `f5n2_d`, `f5l_d`, `f5max_d`, `f5min_d`, `f4n_d`, **`f5v2_stay_floor`, `f5v2_comb_sgn_nofut`, `f5v2_comb_pd_nofut`** *(обязательное трио `F5V2_TRIO`)*, `f5v2_leave_floor`, `f5v2_eq_gt6`, `f5n_dt`, `f5_nlater`, `f5n_up_s`.
   - *Зачем:* имитирует просадку будущих `f5`-признаков к концу Private; проверка в `config.py` отдельно ловит старую опечатку `"f5v2_stay"`.

4. **Стохастическая маскировка `m4p25` на `live_fresh[11:15]` (`mask_cols = [11, 12, 13, 14]`, `mask_cols_p = 0.25` только в `train()`):**
   - Маскируемые 4 колонки: `hxf_cf_imp_k14`, `hxf_cf_imp_fresh_k14`, `hxf_eb_fut_ctr_k14`, `hxf_t8_k14`.
   - *Где включена:* в обоих `M3-LT d=512`, во всех 5 моделях `seq_tab_models` (`HSTU-Joint` и 4× `TabM-PLR`) и во всех 4 моделях `coldstart_wave4` (11 из 25 финальных конфигов). Не даёт моделям переобучаться на будущие окна, которые теряют покрытие на последних днях Private.
