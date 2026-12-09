# 03. Карта немерженных изменений upstream NInfer

> **Позиция в наборе.** Документ отвечает на вопрос 1 задачи (см. `01_TASK.md`): что
> изменилось в upstream `Neroued__ninfer` master после последней синхронизации с форком и
> что из этого может касаться 2×V100 sm_70 TP2. Топология и базовая линия — `02_SOURCES.md`.
>
> **Происхождение.** Классификация всех 869 коммитов дельты `d9dbe1ce..dc60e8e9`
> выполнена субагентом по git-первичным данным: subject-грепы по всей дельте, `git grep`
> по дереву на `dc60e8e9`, diff-сверки отдельных коммитов; 194 цитируемых хеша
> верифицированы как входящие в диапазон (3 — намеренно вне: базовая линия `d9dbe1ce`,
> fork-тег `0f5a0e26`, nvtx `89e297e1`). Интегральная проверка: сумма категорий = 869.
>
> **Ключевой вывод (полный анализ — §1).** Upstream master после точки синхронизации —
> **Blackwell-only проект**: система сборки допускает только `rtx5090` (sm_120a) и
> `dgx_spark` (sm_121a); упоминаний `volta`/`sm_70`/`v100`/`nvlink` в дереве и в дельте —
> ноль. Единственная «TP2»-потока — Spark TP2 MoE (GB10), не V100. Применим к форку
> только слой платформы (P): constrained decoding, адаптивный speculative-контроллер,
> MoE offload, preemption, dashboard и др. — см. `06_DECISIONS.md` для вердиктов.
>
> Далее следует полный текст карты.

---

# A. Классификация немерженных коммитов upstream NInfer: карта платформенной архитектуры

**Субъект анализа:** upstream-клон `Neroued__ninfer.git` (ветка `master`, тег-точка `dc60e8e9`).
**Форк:** `7dir__ninfer-v100xN-ui.git` (ветка `master2master`, тег-точка `0f5a0e26`), 2×Tesla V100-SXM2 16GB (sm_70 Volta), NVLink v2, TP2, CUDA 12.8; модели: Qwen3.8-27B (основная, QUASAR NVFP4 v3, MTP4, INT8 group-64 KV, CUDA graphs), Qwen3.6-27B, Qwen3.6-35B-A3B (MoE).

---

## 1. Сводка

**fork последний раз синхронизирован с upstream master ~2026-08-29/30; дельта = 869 коммитов d9dbe1ce..dc60e8e9.**

Точка синхронизации — `d9dbe1ce` (2026-08-30, `chore(repo): clean obsolete peripheral tooling`). Дельта покрывает 2026-08-31 … 2026-12-07 (по датам коммитов; по author-date два коммита уходят в 2026-08-20, это поздно смерженные ветки). Пиковая активность — декабрь: 2026-12-05 (17), 2026-12-06 (21), 2026-12-07 (3).

### Итоговые счётчики (869)

| Категория | Коммитов | Доля | Суть |
|---|---:|---:|---|
| **H** | 137 | 15.8% | DGX Spark / GB10 (sm_121a, 48 SM) |
| **R** | 57 | 6.6% | RTX 5090 (sm_120a, TMA, NVFP4 W4A4) |
| **M** | 160 | 18.4% | Семейства моделей: qwen4, glm5next, qwen3_5/gdn, inkling2, qwen3.8, dflash2 |
| **P** | 305 | 35.1% | Платформа: engine / runtime / архитектура (model- и hardware-agnostic) |
| **F** | 210 | 24.2% | fix / test / bench / docs / build / chore / style / revert |
| **X** | 0 | 0% | Смешанные (см. §2.5 — почему) |
| **Итого** | **869** | 100% | |

### Решающие факты (подтверждено в дереве на `dc60e8e9`)

1. **Upstream — строго Blackwell-only проект.** `cmake/NinferPlatform.cmake` объявляет ровно два целевых профиля: `rtx5090` → `sm_120a` и `dgx_spark` → `sm_121a`; любое иное `CMAKE_CUDA_ARCHITECTURES` — hard error. В дереве **ноль** упоминаний `volta`/`sm_70`/`v100`/`nvlink` (git grep по `.cu/.cuh/.cpp/.h/.cmake`), и **ноль** по всем 869 subject'ам.
2. **V100-специфичных kernel-работ в дельте нет.** Единственная «TP2»-потока — Spark TP2 MoE (GB10-TP2, 48 SM, NVFP4) — это не V100-TP2 (см. §4).
3. **Модели пользователя присутствуют upstream:** `model-cards/` содержит `Qwen3.8-27B`, `Qwen3.8-27B-nvfp4`, `Qwen3.6-27B`, `Qwen3.6-27B-nvfp4`, `Qwen3.6-35B-A3B` (а также Qwen4-35B-A3B, GLM-5.3-Flash, Inkling-2-Mini, Qwen3.8-Flash-Next).
4. **NVTX-профилирование:** в дельте — 0 упоминаний; профиль-коммит `89e297e1` (`feat(profiling): instrument engine execution with nvtx`) лежит ДО точки синхронизации (окно 2026-08-28…30). У форка своё NVTX: `src/core/nvtx.h`.

### Вердикт для 2×V100 sm_70 TP2

- **Кернели (H, R, большая часть M и C11/C12/C13): неприменимы** — пишутся под TMA / WGMMA / NVFP4 / MXFP8 / PDL / 48-SM тейлинг; на sm_70 (нет FP8, нет TMA, нет NVFP4/MXFP8, нет WGMMA) работают только bf16/fp16/int8 тензор-ядра и q4/q5-логика.
- **Платформа (P): применима частями** — engine-идеи (preemption, water-filling, constrained decoding, dashboard, speculative-контроллер) аппаратно-независимы и являются **кандидатами на портирование**; «as-is» ничего не подхватывается, т.к. форк имеет собственную реализацию ядра (`src/{core,runtime,serve,ops}` без `src/models`, без `src/distributed`).
- **Ни один из 869 коммитов не «ломает» форк** — дельта целиком additive по отношению к форку; риск лишь в том, что upstream движется в другую (Blackwell) сторону.

---

## 2. Категории H / R / M (компактно)

### 2.1 H — DGX Spark / GB10 (137)

Состав: 128 × «spark» в subject, 1 × «gb10», 8 × TP2-MoE-потока (spark не в subject — см. §4). Все даты — сентябрь–декабрь 2026, ядро потока — 2026-10-28.

Под-потоки:
- **NVFP4/W4A4 MoE-кернели под 48 SM** (PDL, rowmajor down, tiling 48 SM, contiguous k-burst): `4bee6dd7` (TP2 clamped NVFP4 MoE), `b71f318e`, `339a5e12`, `077640c0`, `7cf712e2`, `4648eec3`, `9e10e002`, `28558906`, `b2d599ad`, `23946086`.
- **Квант/linear под Spark**: `05d22681` (hc: 48 sms prefill), `2c1db3b3` (qsa: double-buffered k/v tiles).
- **Single-Spark serving qwen4**: `c64a4600` (docs: single-spark support), `218171ca` (single-spark performance), `dc60e8e9` (модельная карта 1207 MTP weights).
- **TP2 expert parallelism** (GB10-TP2, qwen4_exp): `dd1a8a70` (`feat(models): integrate expert tensor parallelism` — трогает `src/models/qwen4_exp/parallel/{preparation,startup,wire}.cpp`), `08825cd7` (`perf(moe): optimize tensor-parallel expert execution` — `tests/ops/moe/tp2_*`).

**Применимость к sm_70: НЕТ.** sm_121a, NVFP4/FP8, WGMMA, TMA, PDL — всё отсутствует в Volta. Даже «TP2»-обозначение совпадает по названию, но это 48-SM GB10-конфигурация, а не NVLink-TP2 V100.

### 2.2 R — RTX 5090 / sm_120a (57)

Состав: 35 × «5090», 23 × «tma», 3 × «w4a4» (одни коммиты пересекаются). Под-потоки:
- **NVFP4 W4A4 TMA-маршруты**: `ee9d5192` (rasterise w4a4 tma ctas), `1d8587bc` (activation scales one tile per tma), `05507ab0` (silu in fused swiglu tma epilogue), `5f5fccab` (partial last m tile).
- **TMA-тейлинг fp8/mxfp8 linear**: `909fb087`, `7489500d`, `b3f018ab`, `7ede9b44`, `40bfe7dc`, `c66c1ed3` (mxfp8 tma tail stalls), `fa54ba4d`, `d4b0cd24`, `84add709` (kda pair tma).
- **Смешанные (R+M)**: `8c7f058a` (`perf(hc): … on 5090` — HCH/MHC-кернели под RTX 5090), `605b4582` (kv-cache).

**Применимость к sm_70: НЕТ.** sm_120a-геометрия и TMA-инструкции.

### 2.3 M — семейства моделей (160)

| Под-семейство | Коммитов | Ядро |
|---|---:|---|
| qwen4 (включая qsa — sparse GQA, ple) | 76 | src/models/qwen4_exp, src/ops/{qsa,ple,linear_attention} |
| glm5next (kda, mhc/hc, kpool, kimi) | 36 | src/models/glm5next, src/ops/{kda,mhc,kpool} |
| dflash2 / spec-совместное + qwen-base | 23 | src/ops/{dflash,dynamic_grouped_conv}, src/models/common |
| qwen3_5 (gdn — Gated Delta Net) | 13 | src/ops/gdn |
| inkling2 | 5 | src/models/inkling2 |
| qwen3.8 | 2 | `3b77ea12` (bind optional dflash2 weights), `4df5e0b4` (converter: qwen3.8 dflash2 weights) |
| mtp (не поглощённые семействами выше) | 2 | `mtp_*` ops |
| прочее (qwen/glm-ресурсы, foundation) | 3 | `9cfd5646`, `08ee5cff`, `138d76ae` |

Всего MTP-связанных коммитов в дельте — 16; большинство поглощено строками семейств (qwen4_exp/qwen3_5/glm5next), т.к. MTP у upstream реализуется внутри модельных пакетов.

Примечания:
- **qwen3.8** (модель пользователя): в дельте всего 5 коммитов — `3b77ea12`, `4df5e0b4` (M, dflash2-веса), `ec8b6a25` (bench gpqa campaign, F), `36f23d79` (docs benchmarks, F), `d23835c1` (bench, F). Substantive-работы по qwen3.8 в дельте нет — модель в upstream стабилизирована, развитие идёт через общий dflash2-поток.
- **dflash2-поток** (декабрь): variable-width/variable-column-серия (dynamic grouped conv, selector paths, draft qkv/swiglu/top-k) — ядро эволюции draft-механизма; у форка уже есть DFlash2-опы (PR#24, `src/ops/launcher/{dflash_selector,speculative_round,dflash_conv}.*`) — дельта продолжает этот же путь.
- **MTP-поток** (16 коммитов; большинство — модельно-специфичные): `7c4c5e3e` (artifact: nvfp4 banks + block-fp8 mtp import), `439e1075` (qwen4-exp: eager mtp), `2507d770` (Q4 MTP head), `e07307e0`, `7131c0b9` (qwen4exp MTP KV/history), `48e6305b` (perf(linear): MTP split A8), `b846f087` (qwen3_5: dynamic speculative across mtp/dflash/dflash2), `9073da51` (qwen4_exp: dynamic speculative + fused mtp graph gating), `35c70243` (glm5next: то же), `f137bad8` (qwen4: decouple FFN/PLE/MTP), `7525a87e` (fix: restore global RMSNorm MTP pre_fc_norm_hidden). У форка уже MTP4 (`src/ops/{launcher/mtp_round.cu, kernel/mtp_round.cuh, kernel/mtp_pack.cuh}`).
- **HC/MHC** (`src/ops/mhc`, есть `dgx_spark/` подкаталог и `unsupported.cpp`, опсы на TMA) = M (glm5next), не платформа.
- **kpool** (sparse MLA latent KV pool): `451c1ed9`, `95054e6d`, `b0e3b156`, `edcda1c6`, `3d0e7fa5`, `520d9ce6`, `1c4cc3db`.

**Применимость к sm_70: НЕТ как kerнели** (Blackwell-only), кроме:
- dflash2-потока — **кандидат-порты** для форка (форк уже на DFlash2, логика CPU-парт планирования/контроллера переносима);
- MTP-варианты — **кандидат** (форк MTP4).

### 2.4 F — maintenance (210)

fix = 94, docs = 66, test = 24, chore/build/style/revert/ci = 19, perf(bench) = 7. Отдельной ценности не имеют, но значимые fix'и учтены в описаниях кластеров §3 (например, `8e464812` — backport-фиксы constrained decoding; `77c2e5e2`, `41da21f4`, `452c3f5f` — фиксы preemption).

### 2.5 X — смешанные: 0 (обоснование)

Механические правила классификации (приоритет: явные H-хеши TP2-MoE → F-префиксы → H (spark|gb10) → R (sm_120|5090|tma|w4a4) → M (model-ключевые слова) → P) дают ровно одну категорию на коммит, X=0. «Гибридные» коммиты разрешены правилом **доминирующей подсистемы** с пометкой:
- `dd1a8a70` (expert TP в qwen4_exp) — H+M → **H** (Spark TP2 MoE-потока, файл-доказательство §4);
- `8c7f058a` (perf(hc) … on 5090) — M+R → **R** (ядро hc, но тюнинг под 5090; hc-логика в M);
- `ba078e63` (observability: speculative bypass) — P+C07 → **P** (observability-слой);
- `520d9ce6` (kpool_indexer → contextbucket) — M+P → **M** (kpool-подсистема доминирует);
- `feat(models): adapt model execution to contextbucket` (`cbd9cded`) и `feat(models): add flat kernel-slice graph patching and unified DecodeGraphSuite` (`2d26188b`) — **P** (C06): префикс `feat(models)` не означает model-specific — это платформенный контракт исполнения, модельные слои лишь адаптируются.

---

## 3. Платформенные кластеры (P = 305)

Легенда вердиктов: **as-is** = подхватывается без изменений; **портирование** = идея/логика переносится на архитектуру форка; **нет** = неприменимо к sm_70 TP2; **кандидат** = новая фича, стоит рассмотреть.

### 3.1 C01 — Artifact v3 (коммитов: 3 + связные F)

**Коммиты:** `168fdd81` (refactor(converter): switch artifact production to v3), `4cde7ad0` (refactor(loader): switch C++ weight loading to v3), `04350ba9` (refactor(engine): run v3 models from bound instance parameters), + `9b884034`, `469f014c` и fix'и.
**Файлы upstream:** `src/artifact/`, `src/core/` (loader), `apps/{cli,perplexity}`, `bench/`, `tests/artifact/`.
**Аналог в форке:** `src/artifact/reader.cpp` — v3-совместимость **только как shim**: «NInfer v3 compatibility is limited to qwen3.8-27b», «v3 has no weights-profile field», «requires a single-file artifact». Полный v3-конвейер (converter, banks, upgrade-инструменты) у форка отсутствует.
**Применимость к sm_70 TP2:** hardware-agnostic (CPU-схема хранения/чтения весов).
**Вердикт:** **частичный аналог + кандидат.** Форк уже читает v3 для qwen3.8 (QUASAR) — фундамент есть; полный upstream-v3 (banks, profile field) — кандидат для форка при переходе на другие модели.

### 3.2 C02 — Constrained decoding: xgrammar / GBNF / JSON / tool calling (9 + F)

**Коммиты:** `08902f73` (gbnf across generation backends), `eb6696ae` (json mode + schema), `41e50d0d` (constrained tool calling), `8ffa3131` (choice + regex), `2734a56e` (composition + diagnostics), `1407c62f` (perf: tool strings как терминальные автоматы), `bc70d7c8` (stream native tool call args), `98dada0e` (jinja chat templates), `52e7cd7e` (perf jinja) + `7e2973ee` (build: vendor xgrammar cpu core), F: `8e464812`, `13ebb92f`, `b9219f3f`, `f6e8f9b8`, `71648463`, `7ae7dc26`.
**Файлы upstream:** `third_party/xgrammar/`, `src/serve/`, `src/text/`, `apps/cli/`, `bench/inference/`.
**Аналог в форке:** только `src/serve/tool_call_parser.cpp`; xgrammar/gbnf/json-mode/regex — **нет**.
**Применимость:** ядро xgrammar — чистый C++ (CPU), аппаратно-независим; инсталляция в pipeline — работа форка.
**Вердикт:** **кандидат (новая фича).** Самый «чистый» порт из всей дельты.

### 3.3 C03 — Единый контекст/стат-пул и планирование capacity (9)

**Коммиты:** `2705a728` (unify state and kv storage), `48d8d185` (unify state images and continuation ownership), `ee5a5ffa` (own async migration and pool resources), `4423e0ac` (finish state migration cleanup), `049d5fb4` (jointly plan cache capacity + prefix checkpoints), `bea5a04e` (compact shared metadata storage), `5cc161ca` (attention dp placement foundations), `1fcc6dc5` (perf: admission/reclaim overhead), `cbe31803` (eliminate quadratic reclaim stalls).
**Файлы upstream:** `src/models/common` (context), `src/core/`, `src/runtime/`, `bench/context_cost/`.
**Аналог в форке:** собственная схема: `src/core/arena`, `src/core/cyclic_kv_cache.*`; единого «context pool» с capacity planning и prefix checkpoints **нет**.
**Применимость:** CPU-архитектура состояния инференса — аппаратно-независима.
**Вердикт:** **кандидат-портирование** (концепт единого state+KV пула и совместного capacity-планирования), as-is — нет.

### 3.4 C04 — Preemptive scheduling / reclaim (3 + F)

**Коммиты:** `b9114396` (feat(runtime): replace context cache and add preemptive scheduling), + F `77c2e5e2`, `41da21f4`, `452c3f5f`.
**Файлы upstream:** `src/runtime/`, `src/models/common`, `bench/context_cost/`, `apps/cli`.
**Аналог в форке:** **ноль** (admission_policy есть, preemption/reclaim — нет).
**Применимость:** логика планировщика — аппаратно-независима; на 2×16GB под TP2 актуальна при давлении памяти.
**Вердикт:** **кандидат (новая фича).**

### 3.5 C05 — KV-cache форматы и циклические окна (12)

**Коммиты:** `4ac73c47` (nvfp4 + k8v4 modes), `21a0e85f` (fp16 V storage + PV compute), `35c28b50` (unify D128 bf16/fp8 paged+cyclic), `3ba9d4a6` (2048 cyclic kv append), `9f61a0ca` + `04983e9f` (2048 / block-wide sliding window, профиль (24,8)), `eef7467d` (cyclic prefix append), `a637f28f` (k8v4 causal attn), `7f6aafed` (fp8+k8v4 split-kv prefill), `a2761ec1` (format contracts), `c4390d74` (native ragged d128 kv append), `6733be72` (organize rope+kv families) (+ R `605b4582`).
**Файлы upstream:** `src/core/cyclic_kv_cache.{h,cpp}`, `src/core/paged_kv_storage.h`, `src/ops/kv_cache/`, `src/ops/attention/`, `tests/ops/kv_cache/`.
**Аналог в форке:** `src/core/cyclic_kv_cache.{h,cpp}` — **своя** циклическая KV (QUASAR INT8 group-64); nvfp4-kv/k8v4/fp16-V — нет.
**Применимость:** nvfp4-KV — НЕТ (нет FP8 на sm_70); D128-унификация paged/cyclic, 2048-циклическое добавление, SWA (24,8) — концепты независимы от ISA; **k8v4** (int8-KV + fp16-V) — потенциально применим (форк уже int8-KV).
**Вердикт:** **смешанно: нет (kv-форматы fp8/nvfp4) + кандидат (k8v4-идея, 2048-cyclic/SWA-геометрия) для собственного kv-кода форка.**

### 3.6 C06 — DecodeGraphSuite / ContextBucket / flat kernel-slice patching (4)

**Коммиты:** `2d26188b` (flat kernel-slice graph patching + unified DecodeGraphSuite), `22f2e08f` (ContextBucket contract + flat-graph patch harness), `934994d5` (migrate sliding_window+context attention to contextbucket), `cbd9cded` (adapt model execution to contextbucket).
**Файлы upstream:** `src/core/decode_graph.{h,cpp}`, `include/ninfer/ops/`, `src/ops/common/`, `src/models/common/`, `tests/ops/graph_patch_check.*`.
**Аналог в форке:** **свой** механизм: `src/core/decode_graph.{h,cpp}` — двух-устройственный TP-декод-граф через `DecodeGraphPeerBridge` (event на origin-стриме, peer join capture, `gate_launch()` для replay). Flat kernel-slice patching и DecodeGraphSuite у форка **нет** — иная механика.
**Применимость:** upstream-механика заточена под Blackwell-графы; форк-механика (TP2 peer bridge) решают ту же задачу (разные batch-формы в одном графе) иначе.
**Вердикт:** **as-is — нет; паттерн «patching графа по слайсам» — кандидат** для форка при усложнении batch-форм.

### 3.7 C07 — Speculative: адаптивный контроллер (8)

**Коммиты:** `58a54998` (physical cost model + corner calibration + adaptive controller), `d1e00f8b` (wire cross-round controller across models), `e1852c20` (split-proposal narrowing, kv-gated mid-width graphs, survival shrinkage), `df59d316` (length policy + startup calibration + session helpers), `706c896c` (context reservations + deterministic round geometry), `90bae8dd` (probability confidence readouts), `ba078e63` (observability: bypass vs fallback), `66b7fefc` (generalize sparse draft speculative_accept).
**Файлы upstream:** `src/models/common` (speculative), `tests/models/common/`.
**Аналог в форке:** **есть** speculative-rounds и DFlash2-опы (`src/ops/launcher/{speculative_round,dflash_selector,dflash_conv}.*`, PR#24); адаптивного контроллера / cost-модели / length policy **нет** (по grep по форку — подтверждено).
**Применимость:** контроллер/калибровка — CPU-логика, аппаратно-независима; графы — свои (см. C06).
**Вердикт:** **кандидат (новая фича)** — прямой смысл для MTP4-потока форка (адаптивная глубина MTP).

### 3.8 C08 — Distributed / multi-rank (6 + H-клон)

**Коммиты:** `fd1baa04` (multi-rank execution foundations), `71cdd615` (separate native sessions and rank execution), `23d6de50` (separate communication backends), `fff36c40` (expand native communication coverage), `d6c26471` (automatic native communication), `acb05ebf` (bench: distributed serving campaigns); H-клон: `a1df8b38` (native Spark collectives).
**Файлы upstream:** `src/distributed/` (bootstrap, backends), `docs/distributed-execution-design.md`, `include/ninfer/observability/`, `bench/distributed/`.
**Аналог в форке:** `src/distributed` **нет**; TP2 — ручной NVLink-allreduce (`src/ops/common/allreduce.cu` + `split_launch.h`).
**Применимость:** NCCL-слой теоретически работает на 2×V100 (NVLink v2), но форк уже реализовал свой allreduce под TP2; native-communication upstream — NVLink-C2C (Spark).
**Вердикт:** **as-is — нет (форк имеет свой TP2-транспорт); фреймворк — не нужен** форку при текущей 2-GPU конфигурации.

### 3.9 C09 — Observability / dashboard / telemetria (11)

**Коммиты:** `697979a4` (unify engine statistics and reporting), `5b834fc3` (engine monitoring snapshots and events), `43fda581`, `b1388224`, `e70ff85a`, `c5627cdd`, `b57eaddc`, `9ebb72ed`, + `ba078e63` (C07), + F-дополнения.
**Файлы upstream:** `include/ninfer/observability/`, `src/serve/`, `apps/serve/`, dashboard-ассеты.
**Аналог в форке:** `apps/` = {cli, serve} (http_server); dashboard/prometheus/мониторинг-снапшоты **нет** (есть только `src/core/nvtx.h` — своё).
**Применимость:** полностью аппаратно-независима (HTTP + JSON-снапшоты).
**Вердикт:** **кандидат (новая фича).**

### 3.10 C10 — Water-filling prefill-планировщик / ragged prefill / session transactions (4)

**Коммиты:** `2b375f7d` (multi-request prefill water-filling scheduler + session transactions), `74d0c827` (ragged sequence prefill contracts + reference tests), `cb90980e` (scatter_ragged_last_columns, remove packed tail copies), `113b9a49` (parallelize ragged feature prefix prep).
**Файлы upstream:** `src/runtime/contract/`, `src/ops/{sequence,common,softmax_attention,linear_attention,ple}/`, `src/models/{common,glm5next,qwen3_5,qwen4_exp}/`.
**Аналог в форке:** **частичный**: `src/ops/launcher/prepare_ragged_prefix.{cu,h}` + `src/ops/kernel/prepare_ragged_prefix.cuh` (ragged prefix-подготовка есть); water-filling-планировщик и session transactions — **нет** (форк: `src/runtime/engine/{admission_policy,concurrent_executor,kv_capacity,request_memory}`).
**Применимость:** планировщик — CPU-логика; ragged-контракты — generic.
**Вердикт:** **частичный аналог + кандидат** (water-filling для multi-request prefill на TP2).

### 3.11 C11 — Generic linear-кернели: q4/q5/q6/q8/bf16/fp8/mxfp8/nvfp4 (135)

**Коммиты (выборка из 135):** `5499799d` (fused linear top-k), `67a90a5c` (k5120 linear pair routes), `6d1da9ce` (q5 linear add cliff), `1c8f8acc` (fuse nvfp4 swiglu t96), `0f0899c9` (fused target swiglu + q4 column templates), `1cf237f8` (unify q8 shape dispatch), `ad36f438` (q5 shape selection), `7d50a0eb` (q6 shape routes), `40d7744b` (q4 capacity dispatch), `5f38ce81` (bf16 capacity schedules), `c491cd15` (nvfp4 by matrix shape), `73e5732d` (fp8 residual schedules), + fp4-local weights-серия, swiglu-серия.
**Файлы upstream:** `src/ops/linear/`, `src/ops/{elementwise,reduction,swiglu}/`, `bench/ops/`.
**Аналог в форке:** **свои** sm_70-кернели (q4/q5/w8, nvfp4-stubs под QUASAR) — полная параллельная семья.
**Применимость:** тюнинг под sm_120/121 (TMA, mxfp8-инструкции, 128-SM тейлинг, 48-SM тейлинг) — **НЕТ**; алгоритмические идеи q4/q5/q8 shape-dispatch — частично.
**Вердикт:** **нет (as-is); отдельные алгоритмические идеи — кандидат** (shape-owned dispatch, capacity scheduling).

### 3.12 C12 — Attention-кернели generic (13)

**Коммиты:** `4b0eb36c` (h24 verify attention small t), `47f9d121` (variable-width sliding), `f6a658ef` (variable-width target projections), `a7818988` (variable-width causal cache), `5a5dbfb6` (share sliding kernels across windows), `c71795e1` (prompt thresholds), `20a36378` (int8 causal attention), `1737ca11` (share causal primitives), `d44ab584` (grouped small prefill), `e621c7d6` (launch plans from device sm count), `6eb6056b` (d64 noncausal profiles), `9be36f5d` (sliding head geometry), `f05ec5cc` ((24,8) g=3 profile).
**Файлы upstream:** `src/ops/{softmax_attention,linear_attention}/`, `bench/ops/`.
**Аналог в форке:** **своя** attention-семья под sm_70 (gqa_attention_decode i8, qpn, verify5 volta).
**Применимость:** Blackwell-геометрия/инструкции — НЕТ; идея «launch plans from device sm count» (`e621c7d6`) — аппаратно-независима и **полезна форку** (80 SM V100).
**Вердикт:** **нет (as-is); отдельные CPU-идеи планирования — кандидат.**

### 3.13 C13 — MoE: sparse_moe / expert offload / EP (22)

**Коммиты:** `0a204aee` (routed gate/up from x), `487f8977` (one cta per token small-t s2), `437e9f98` (pipeline depth by route), `ce954918` (prefetch shared-expert down), `7f14d963` (warm l2 from moe down tail), `417eb3d6` (norm/moe launches from sm count), `610f79e9` (routed expert interfaces), `c18d72db` (**expert weight sources + gpu replica cache**), `c7c36e88` (**eager offload + reusable expert windows**), `7ff78ee8` (reduce cpu offload scheduling), `545a171a` (share execution+offload infra), `17bea0bc` (**cuda graphs for offloaded execution**), `c996baa8` (calibrate 35b expert priorities), `98d52545`, `759fe084` (csf experts streaming), `d30af2d3` (a16 products + tp tiles), `f083cbf8` (a16 ep experts), `38e1559d` (shared ffn cliff m128), `a08d5133`, `5323fad5`, `e6585d15` (+ 2, всего 22).
**Файлы upstream:** `src/ops/moe/`, `src/core/` (expert sources), `tests/ops/moe/`.
**Аналог в форке:** **частичный**: собственная `sparse_moe` + offload в `src/serve/generation_service.*` (QUASAR offload); expert replica cache / offloaded cuda graphs — нет.
**Применимость:** kerнели — Spark/5090 (НЕТ); CPU-архитектура offload (reusable expert windows, replica cache, cuda graphs for offload) — аппаратно-независима, актуальна для Qwen3.6-35B-A3B (MoE) на 2×16GB.
**Вердикт:** **нет (kerнели as-is) + кандидат (offload-архитектура) для MoE-модели форка.**

### 3.14 C14 — Вспомогательные опсы: rmsnorm/rope/sampling/text/frontend/conv (34)

**Коммиты (выборка):** `9954867a` (rmsnorm weight before reduction), `b1dbbcfe` (widen rmsnorm rope + parallelize head groups), `feat: add sigmoid gated rmsnorm`, `844333ea` (variable-width rmsnorm tail packing), `feat(reduction): add partitioned vocabulary logprobs`, `feat(sampling): add partitioned vocabulary decisions`, `feat(text): add o200k bpe pre-tokenizer split mode`, `perf(frontend): bpe merge rules in flat open-addressed table`, `feat(normalization): add paired/residual rmsnorm`, `feat(rope): fused d64 axial rmsnorm+rope`, dynamic grouped conv-серия (dflash2): `0af0b79a`, `96a83127`, `99627b30`, `99b6084e`, `012d5be2`, `feat(ops): extend dynamic prepare to h4096`.
**Файлы upstream:** `src/ops/{rmsnorm,rope,sampling,reduction,text,frontend,normalization,elementwise,conv,dynamic_grouped_conv}/`.
**Аналог в форке:** **свои** aux-опы; dynamic_grouped_conv-серия — dflash2 (см. C14/M).
**Применимость:** generic-опсы — форк имеет параллели; dflash2-conv-серия — относится к DFlash2-потоку форка.
**Вердикт:** **частично (dflash2-conv/draft-опы — кандидат-порт; остальное — форк уже реализовано).**

### 3.15 C15 — Core/runtime plumbing (32)

**Коммиты (выборка):** `perf(core): block on cuda synchronization instead of spin-waiting` / `perf(core): default to spin with configurable cuda synchronization`, `refactor(core): separate memory ownership and cuda execution`, `feat(core): add unified cpu execution foundations`, `refactor(runtime): clarify resource scheduling ownership`, `refactor(runtime): streamline decode dataflow and state commits`, `feat(runtime): expand concurrent execution capacity`, `refactor(platform): unify target capabilities and roofline references`, `feat(config): unify cli and serve startup configuration`, `feat(config): make startup memory headroom configurable`, `refactor(build): share ops and core libraries`, `refactor(kv): require explicit publication streams`, `feat: support mixed row spans in paged kv`, `feat(ops): add block_attn_res op`, `perf(ops): eliminate fp64 rms fallback…`.
**Файлы upstream:** `src/core/`, `src/runtime/`, `src/platform/`, `cmake/`, `include/ninfer/`.
**Аналог в форке:** свой `src/core` (arena, memory, cuda), свой engine (`admission_policy`, `concurrent_executor`).
**Применимость:** CPU-парт — аппаратно-независим; cuda-sync-политики (spin vs block) — актуальны и для V100.
**Вердикт:** **частично: идеи (cuda-sync-конфигурация, memory-ownership, headroom-конфиг) — кандидат; as-is — нет (свои реализации).**

---

## 4. Иски по sm_70 / volta / v100 / tp2 / nvlink

### 4.1 Subject-поиск по всем 869

Единственные попадания — **8 коммитов Spark TP2 MoE-потока** (все 2026-10-28):

| Hash | Subject |
|---|---|
| `4bee6dd7` | feat(ops): add TP2 clamped NVFP4 MoE |
| `b71f318e` | feat(ops): add TP2 clamped FP8 MoE |
| `339a5e12` | feat(ops): add TP2 softmax NVFP4 MoE |
| `077640c0` | feat(ops): add TP2 block64 FP8 MoE |
| `7cf712e2` | perf(ops): tune TP2 FP8 expert load scheduling |
| `4648eec3` | style(ops): tidy TP2 MoE integration |
| `dd1a8a70` | feat(models): integrate expert tensor parallelism |
| `08825cd7` | perf(moe): optimize tensor-parallel expert execution |

(+ `573a6b16`, `458863be` — явные «Spark TP2» в subject, учтены в H.)

### 4.2 Доказательство: это Spark-TP2, не V100-TP2

- Diff `4bee6dd7`: файлы `bench/ops/moe/tp2.cu`, `src/ops/moe/…/dgx_spark/launch.cu`, `tests/ops/moe/`; сообщение: «Spark correctness passes; pointwise measurements … under `.agent-tmp/tp2-moe`». NVFP4-квант + 48-SM тейлинг = GB10.
- Diff `dd1a8a70`: `src/models/qwen4_exp/parallel/{preparation,startup,wire}.cpp` (39 файлов, +700/−247) — TP-wiring qwen4 (Qwen4-35B-A3B) под Spark-конфигурацию.
- Diff `08825cd7`: `tests/ops/moe/tp2_{fixture,oracle}.*` (29 файлов).

### 4.3 Дерево и build-система (на `dc60e8e9`)

- `git grep -iE "volta|sm_70|v100|nvlink"` по `.cu/.cuh/.cpp/.h/.cmake` → **0 совпадений**.
- `cmake/NinferPlatform.cmake`: `NINFER_TARGET` ∈ {`rtx5090` → `sm_120a`, `dgx_spark` → `sm_121a`}; любое другое `CMAKE_CUDA_ARCHITECTURES` — **hard error**.
- В diff'ах коммитов, трогающих `src/distributed`, упоминаний Volta/V100/NVLink v2 — **0** (native communication = NVLink-C2C Spark; NCCL — общий транспорт).

**Вывод:** V100-специфичной работы в дельте **нет** — ни kerнелей, ни build-таргета, ни тестов. Для форка sm_70 TP2 вся дельта — либо Blackwell-only (H/R/большинство M), либо аппаратно-независимая платформа (P, §3).

---

## 5. Итоговая таблица

| Кластер | Коммитов | Что это | Применить к форку V100 TP2? | Почему |
|---|---:|---|---|---|
| **H** (Spark/GB10) | 137 | NVFP4/W4A4 MoE, 48-SM тейлинг, PDL, TP2 MoE (GB10) | **Нет** | sm_121a, TMA/WGMMA/NVFP4/PDL отсутствуют на sm_70 |
| **R** (RTX 5090) | 57 | sm_120a TMA-тейлинг, NVFP4 W4A4 | **Нет** | TMA и sm_120a-геометрия |
| **M** (модели) | 160 | qwen4/glm5next/qwen3.5/inkling2/dflash2/MTP kerнели | **Нет (kerнели); частично кандидат** | Blackwell-kerнели; исключение — dflash2/MTP CPU-логика (форк уже на DFlash2/MTP4) |
| **F** (maintenance) | 210 | fix/test/docs/build | **Нет** | привязаны к upstream-коду |
| **C01** Artifact v3 | 3+F | v3-конвертер/лоадер/банк | **Частичный аналог + кандидат** | форк уже читает v3 (qwen3.8 QUASAR shim) |
| **C02** Constrained decoding | 9+F | xgrammar/GBNF/JSON/regex/tool calling | **Кандидат (фича)** | CPU-ядро аппаратно-независимо; форку — новая фича |
| **C03** Context pool | 9 | единый state+KV-пул, capacity planning, prefix checkpoints | **Кандидат (порт концепта)** | CPU-архитектура; форк — своя более простая схема |
| **C04** Preemption | 3+F | preemptive scheduling, reclaim | **Кандидат (фича)** | актуально на 2×16GB под давлением памяти |
| **C05** KV форматы | 12 | nvfp4/k8v4/fp16-V KV, D128 paged+cyclic, 2048 cyclic, SWA | **Смешанно** | nvfp4-KV — нет; k8v4/2048-cyclic/SWA — кандидат для собственного kv-кода форка |
| **C06** DecodeGraphSuite/ContextBucket | 4 | flat kernel-slice patching, unified decode-графы | **Нет as-is; паттерн — кандидат** | форк — свой TP2 peer-bridge decode graph |
| **C07** Speculative адаптивный | 8 | cost model, калибровка, adaptive controller, length policy | **Кандидат (фича)** | CPU-контроллер; форку — адаптивная глубина MTP4 |
| **C08** Distributed | 6+H | multi-rank фреймворк, native comm (NVLink-C2C) | **Нет** | форк — ручной NVLink allreduce (TP2), фреймворк не нужен |
| **C09** Observability | 11 | dashboard, снапшоты, телеметрия | **Кандидат (фича)** | полностью аппаратно-независимо |
| **C10** Water-filling/ragged | 4 | water-filling prefill-планировщик, session transactions, ragged-контракты | **Частичный аналог + кандидат** | форк — prepare_ragged_prefix есть; water-filling нет |
| **C11** Linear kerнели | 135 | q4/q5/q6/q8/bf16/fp8/mxfp8/nvfp4 GEMM-семья | **Нет as-is; идеи — кандидат** | Blackwell-тюнинг; shape-dispatch-идеи переносимы |
| **C12** Attention generic | 13 | causal/sliding/noncausal attention-тюнинг | **Нет as-is; идеи — кандидат** | Blackwell-геометрия; «launch plans from sm count» — полезно (80 SM) |
| **C13** MoE | 22 | sparse_moe, expert offload, EP, replica cache, offload-графы | **Нет (kerнели) + кандидат (offload)** | offload-архитектура актуальна для Qwen3.6-35B-A3B на 2×16GB |
| **C14** Aux-опы | 34 | rmsnorm/rope/sampling/text/bpe/conv | **Частично** | dflash2-conv-серия — кандидат; остальное у форка есть |
| **C15** Core/runtime plumbing | 32 | cuda-sync-политики, memory ownership, config, platform | **Частично** | CPU-парт идеи переносимы; реализации свои |

**Приоритеты для форка (по соотношению ценность/стоимость):**
1. **C02 Constrained decoding** (xgrammar/GBNF/JSON) — чистый CPU-порт, новая фича.
2. **C07 Speculative адаптивный контроллер** — CPU-логика поверх существующего MTP4/DFlash2.
3. **C13 MoE offload-архитектура** (reusable expert windows, replica cache) — для Qwen3.6-35B-A3B на 2×16GB.
4. **C04 Preemption** + **C03** capacity planning — защита от OOM на 16GB.
5. **C09 Dashboard/observability** — независимая фича.
6. **C01** полный v3 (banks) — только при переходе на новые модели.

---

## Приложение. Методология

1. **Диапазон:** `git log --reverse d9dbe1ce..dc60e8e9` в upstream-клоне `Neroued__ninfer.git` → ровно 869 коммитов (список `h|date|subject`). Сравнение форка и upstream — **только по подсистемам/subject'ам**, никогда по хешам (линии разошлись после PR#15: hash- и patch-id-перекрытия нулевые).
2. **Правила классификации (приоритет сверху вниз):**
   - 8 явных хешей Spark-TP2-MoE-потока → **H**;
   - subject-префикс `fix|test|bench|doc|chore|build|style|revert|ci|perf(bench)` → **F**;
   - `spark|gb10` → **H**;
   - `sm_120|sm120|5090|blackwell|tma|w4a4` → **R**;
   - `qwen4|glm5|glm-5|inkling|qwen3_5|qwen3.5|qwen3.8|qsa|kda|kpool|ple|mhc|gdn|dflash|mtp|kimi|hc` → **M**;
   - `feat/refactor/perf/style/docs`-префиксы без model/чип-ключей → **P**;
   - ручные переключения: 13 коммитов dflash2-потока (variable-*/selector-серия) и `b31539c3` (perf(hc)) перенесены P→M; `2d26188b`/`cbd9cded` (contextbucket) оставлены P (платформенный контракт).
3. **Проверки:** сумма по категориям = 869; суммарные subject-грепы (sm_70/volta/v100/tp2/nvlink) → 8 попаданий, все в §4; дерево на `dc60e8e9` → 0 упоминаний Volta; model-cards сверены с моделями пользователя.
4. **Граничные условия:**
   - 12 коммитов окна 2026-08-28…30 до `d9dbe1ce` (включая `89e297e1` nvtx) — часть sync-окна, в дельту не входят (базовая линия лида).
   - X=0 обосновано в §2.5.
   - qwen3.8-коммиты учитываются как M (модель пользователя, а не «новое семейство»).

*Отчёт сгенерирован субагентом upstream-map по состоянию upstream-клона на `dc60e8e9` (2026-12-07).*
