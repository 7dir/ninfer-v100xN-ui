# Сводный diff по подсистемам: fork V100xN vs upstream NInfer

- **Fork:** `/home/user/src/00_LLM/A_prod/DEV_ninfer/7dir__ninfer-v100xN-ui.git`, ветка `master2master`, HEAD `0f5a0e26` (1064 коммита). Продукт: Qwen3.8-27B / Qwen3.6 на 2×V100-SXM2 16GB (sm_70), NVLink v2, TP2, CUDA 12.8; эксперименты TP4 / PP2 / RAM-KV / WSL2.
- **Upstream:** `/home/user/src/00_LLM/A_prod/DEV_ninfer/Neroued__ninfer.git`, ветка `master`, HEAD `dc60e8e9`. Продукт: RTX 5090 (sm_120a, x86-64) и DGX Spark (sm_121a, aarch64).
- **База синхронизации (по исправлению лида):** последняя точка синхронизации fork с upstream ≈ 2026-08-30, границей служит upstream-коммит **`d9dbe1ce`** («chore(repo): clean obsolete peripheral tooling», 2026-08-30; `git merge-base --is-ancestor d9dbe1ce dc60e8e9` = да). Несинхронизированный дельта upstream = **869 коммитов** в диапазоне `d9dbe1ce..dc60e8e9` (проверено `git rev-list --count` в clone Neroued). Везде далее: «с 2026-08-30 (d9dbe1ce)».
- **Сторона fork:** **130 коммитов** после базовой точки линии `93cdc264` (2026-08-28, «perf(ops): widen w8 rowsplit weight decode to eight codes per thread»; хэш подтверждён в fork-репозитории), диапазон дат 2026-08-13…2026-12-09 (`git rev-list --count 93cdc264..HEAD` = 130).
- **Исправленные хэши задач:** `24ac73c47` → фактически **`4ac73c47`** (feat(kv-cache): add nvfp4 and k8v4 modes, 2026-09-01, 85 файлов, +6149/−1151); `d6c26f71` → фактически **`d6c26471`** (feat(distributed): enable automatic native communication, 2026-11-08, 13 файлов). Остальные 37 хэшей из списка задач подтверждены в upstream (`git show --stat` по каждому).
- **Метод:** только чтение исходников и `git log/show` в обеих копиях; ни один исходный файл не изменялся (записан лишь этот отчёт). Каждое утверждение снабжено путём и/или хэшем.

**Решающий архитектурный факт (важен для всех вердиктов):** upstream собирается ТОЛЬКО для двух целей — `NINFER_TARGET=rtx5090` (CMAKE_CUDA_ARCHITECTURES=120a, x86_64) и `NINFER_TARGET=dgx_spark` (121a, aarch64) — см. `cmake/NinferPlatform.cmake` (функции `ninfer_validate_cuda_architecture`, `ninfer_validate_platform` — FATAL_ERROR при ином значении). В upstream `src/` нет ни одного упоминания volta/sm_70 (проверено поиском). Поэтому **upstream не собирается под sm_70 вовсе**: любой upstream-фиче-код, чтобы исполняться на V100, потребует отдельного sm_70-кодового пути независимо от логической применимости фичи.

**Качественные якоря fork (критерии приёмки при любом порте):**
- QUASAR TP2 85K/MTP4 ≈ 198.1 tok/s (кампания 2026-10-19; профиль `volta_fast_decode`+`volta_long_attention`), `docs/performance.md`;
- DFlash7 TP2 167.5/168.1 tok/s (2026-11-15); TP4 283.2→322.2 tok/s @300W (2026-10-24);
- контрол 1Cat MTP4 mean 100.379 tok/s (same-host, `docs/performance.md`);
- NVFP4 v3 official 78.4 tok/s @85K MTP3 (приёмка 79.12%); v0.3.0 TP4 single-request MTP4 = 326.23 tok/s @85K (`docs/performance.md` §v0.3.0 TP4 matrix);
- приёмочные прогоны — 512/512 совпадение ID на фиксированных фикстурах.

---

## 0. Общий архитектурный раскол

### 0.1 Организация кода

| Аспект | Fork (V100xN, 0f5a0e26) | Upstream (dc60e8e9) |
|---|---|---|
| Модели | `src/targets/{qwen3_6,…}` — «цель» = связка «архитектура + продуктовые профили» (`runtime/impl/export` внутри цели) | `src/models/{qwen3_5, qwen4, glm5next, inkling2, common}` — «модель» = архитектура; регистр `enum class Architecture { Qwen3_5, Qwen3_5Moe, Qwen4, Glm5Next, Inkling2 }` + `resolve_architecture(const artifact::Directory&)` в `src/models/registry.h` |
| Общие механизмы | разнесены по `src/core/`, `src/runtime/`, `src/ops/common/` | `src/models/common/`: `speculative/`, `graph/`, `batch.{h,cpp}`, `bindings.{h,cpp}`, `context/`, `dflash/`, `frontend/`, `graph_preparation/`, `moe/`, `parallel_execution.{h,cpp}`, `parallel_weights`, `parallel_wire`, `qwen/`, `startup.h`, `token_input.{h,cpp}`, `vision/`, `vocabulary.{h,cpp}` |
| Операции | `src/ops/{kernel, launcher, wrapper}` — трёхслойная (ядро .cuh → лаунчер .cu → хост-обёртка .cpp) + каталоги-опы (`attn_input_proj`, `common`, `gdn_gating_proj`, `gdn_input_proj`, `host`, `linear`, `linear_add`, `linear_attention`, `linear_pair`, `linear_swiglu`, `nvfp4_sm86_stubs.cpp`, `proposal_argmax`, `sparse_moe`) | `src/ops/` — каталог на опыт (`block_attn_res`, `collective`, `common`, `dynamic_grouped_conv`, `elementwise`, `embedding`, `gated_residual`, `indexing`, `kv_cache`, `linear`, `linear_attention`, `loop_message`, `mhc`, `moe`, `normalization`, `ple`, `reduction`, `rope`, `sampling`, `sequence`, `short_conv`, `softmax_attention`) без явной kernel/launcher/wrapper-триады |
| Распределённое | отсутствует; TP2/TP4 — прямые UVA P2P-коды: `src/ops/common/allreduce.cu`, `src/core/peer_copy.{h,cpp}`, `src/core/decode_graph.{h,cpp}` | `src/distributed/`: {bootstrap, communication (+`implementation.h`, `native/`, `nccl.cpp`, preparation, selection), deployment, launch, startup, topology, transport, wire} |
| Верхний состав `src/` | {artifact, core, media, ops, product, runtime, serve, targets, text} | {artifact, core, **distributed**, media, **models**, ops, product, runtime, serve, text} |
| Каталог `text/` | только `unicode.{cpp,h}` | `grammar.{h,cpp}` (92+484 строк) + `unicode` — см. §3 |

**Ключевое событие дельты:** upstream **удалил `src/targets/`** (164 файла — все изменения каталога в диапазоне `d9dbe1ce..dc60e8e9` имеют флаг `D`) в коммите **`04350ba9`** (2026-09-14, «refactor(engine): run v3 models from bound instance parameters»; message: «Connect fixed Qwen execution, Program resources, frontend, and the public Engine to immutable v3 model data. **Remove target/profile dispatch** while preserving native fused paths and existing state transactions»). Перенос начался в **`4cde7ad0`** (2026-09-14, «refactor(loader): switch C++ weight loading to v3» — добавлены `src/models/registry.h`, generic framing, логические bindings, per-use входы и owned storage); первое появление `src/models/common/speculative/` — `706c896c`. Т.е. **именно та директория, на которой построен fork (`src/targets/qwen3_6`), в upstream прекратила существование 2026-09-14**.

Плотность файловых изменений в дельте (869 коммитов, `git log --name-only d9dbe1ce..dc60e8e9`, группировка по `$1/$2`):

| Каталог | Файловых изменений (сумма по коммитам) | Коммитов, тронувших каталог |
|---|---|---|
| `src/ops/` | 7492 | 537 |
| `src/models/` | 4336 | 194 |
| `tests/ops/` | 1769 | — |
| `bench/ops/` | 989 | — |
| `tests/models/` | 654 | — |
| `src/runtime/` | 549 | — |
| `include/ninfer/` | 549 | — |
| `docs/maintainer/` | 527 | — |
| `src/serve/` | 318 | — |
| `src/core/` | 251 | — |
| `src/targets/` | 164 (все — удаления) | см. выше |
| `third_party/xgrammar/` | 152 | см. §3 |
| `src/distributed/` | 114 | 18 |
| `src/artifact/` | 83 | см. §1 |
| `src/text/` | 68 | см. §3 |

Вывод: основная масса дельты — **`src/ops/` (7492) и `src/models/` (4336)**; расхождение сосредоточено в ядре, а не в периферии.

### 0.2 Семантика расхождения

1. **targets/ vs models/.** В fork «target» = продуктовая единица: зарегистрированные идентичности артефактов, storage-профили, binder, семейный runtime (Program/SequencePlan/RequestPlan) и три закрытые leaf-семейства (attention-projection, GDN-projection/control, post-mixer) — см. раздел «Product and ownership boundaries» в `AGENTS.md`. В upstream «model» = архитектура с модельно-агностическим common-ядром (speculative controller, graph suite, batch, parallel execution), а продуктовые различия — в конфиге/регистрации. Это принципиально разные уровни абстракции: прямой перенос файлов невозможен, требуется реорганизация владения.
2. **ops-реорганизация.** Fork-триада kernel/launcher/wrapper — целевая специализация (запуск на 90 SM sm_70, UVA-пакетные каналы); upstream-каталоги-опы — универсальные контракты с `collective/`-подкаталогом (RDMA/NCCL-агностичные на уровне API, реализация — см. §5).
3. **src/distributed** существует только в upstream (§5) — в fork распределённые примитивы встроены в ops/core.
4. **Контракт продукта fork** (`AGENTS.md`): один Engine = один resident-модель, один device / TP2 / экспериментальный PP2 / TP4, C=1..8 (запуск-фиксировано), bounded FIFO без preemption; «large-scale or preemptive continuous batching, priority/QoS, additional checkpoint targets, additional execution platforms — out of scope». Любой catch-up-порт обязан укладываться в этот контракт либо явно менять его.

### 0.3 «Catch-up merge» без реорганизации моделей — осуществимость

- **Прямой git-merge: нет.** 869 upstream-коммитов vs 130 fork-коммитов; верхние каталоги `src/` расходятся (`targets` vs `models`+`distributed`; `ops`-триада vs каталоги-опы) — конфликт затронет практически каждый затронный файл; история не пересекается (fork слил патч-линию с несовпадающими хэшами, `5820660d` в upstream отсутствует).
- **Реализуемая форма — трансплантация подсистем** в текущую структуру fork (разделы 1–7). Сводка применимых: constrained decoding (M–L), адаптивный speculative-контроллер (M–L), k8v4/nvfp4 KV (L–XL), host-backing offload (M), `DecodeGraphKernelPatch` (L, исследовательский). Не портируются: distributed (XL, нет выигрыша), DecodeGraphSuite целиком (XL), packed ragged prefill (XL, против продуктового режима C≤8).
- **Оценка.** Прагматичный набор из 4 пунктов ≈ **2–3 календарных месяца** при последовательной приёмке на якорях fork (512/512 ID, 1Cat 100.379). Полный catch-up по всем применимым подсистемам ≈ **3–4 квартала**.
- **Риск модели приёмки:** upstream-коды калиброваны/профилированы на sm_120a (RTX 5090: ~170 SM, крупный L2, FP4/FP8-тензорные ядра) и aarch64 Spark; на sm_70 (V100: 90 SM, 6 МБ L2, без FP8/FP4) требуются отдельные запуски/расписания и повторная квалификация точности. Самокалибрующиеся механизмы (speculative cost model — стартовая калибровка; grammar-компилер — по-модели кэш) переносятся без перенастройки.

---

## 1. ARTIFACT CONTAINER (`.ninfer`)

### 1.1 Состояние fork (a)

- Контейнер **v2**: 16-байтовый префикс (магия `NINFER\0\002` + u64 LE `json_bytes`) + JSON-каталог + 4096-выровненные payload'ы; спецификация — `docs/maintainer/artifact-container.md` (462 строки, «NInfer Artifact Container Version 2», §2.3 — узкая v3-соесть).
- Чтение: `src/artifact/reader.cpp` (1319 строк) — основной путь v2.
- **Target-приватный адаптер v3** — `Qwen38Nvfp4V3Adapter` (`reader.cpp:283–710`): `V3CompatibilityDirectory` проецирует v3-объекты/bindings/uses в v2-логический каталог, сохраняя смещения payload; `require_v3_unsigned`; жёсткое требование `metadata.name == "qwen3.8-27b"`; single-file контейнер.
- **QUASAR-детект:** 16-байтный константный `quasar_id` = `{0x39,0xbe,0x22,0x99,0xc2,0xb9,0x45,0x12,0xab,0xd5,0x1f,0xfe,0x07,0x98,0x30,0xf2}` сравнивается со сдвигом 16 файла (`reader.cpp:305–310`, `std::equal`); при совпадении identity = `qwen3.8-27b/quasar-nvfp4` (`reader.cpp:521`, `{"weights_id", quasar_ ? "quasar-nvfp4" : "nvfp4"}`); состояние — член `bool quasar_` (`reader.cpp:731`).
- Введён коммитом **`f7466f5c`** (2026-09-30, «feat(artifact): support qwen3.8 nvfp4 v3 container», +411 `reader.cpp` + docs): v3 = контейнер **23.72 GB, 1246 объектов**; результаты на V100X2 (INT8 KV, MTP3): 512/512 = 1344.24 prefill / 98.831 decode tok/s; 85K = 1277.61 / 78.424 tok/s, приёмка MTP3 79.12%.
- Продуктовые идентичности fork: `qwen3.6-27b/{groupwise-int,nvfp4}`, `qwen3.8-27b/{groupwise-int,nvfp4,fp8,gguf-q4-k-m}`, `qwen3.6-35b-a3b/groupwise-int`, `qwen3.8-27b/quasar-nvfp4` (256 NVFP4 parent'ов + FP32 activation divisors, W8 vocab/MTP, BF16 GDN, опциональный W8/BF16 DFlash2, draft window ≤ 7; TP1/TP2/эксп. TP4/эксп. PP2).
- Владельцы контракта (по `docs/maintainer/artifact-container.md`): каталог / storage layout / compiled model contract / conversion spec.

### 1.2 Состояние upstream (b)

- Пакет `src/artifact/` (12 модулей):
  - `backing.{h,cpp}` — `FileBacking`/`FileObjectView` (move-only иммутабельный backing; `prepare_file_backing(Reader&, span<const ObjectHandle>)`, `map_file_range`);
  - `binder.{h,cpp}` — связывание объектов по (component, role) через каталожные `bindings{}`;
  - `csf_selection`, `encoded_slice`, `formats/`, `framing.{h,cpp}`, `layouts/`, `materializer.{h,cpp}`, `placement.{h,cpp}`, `reader.{h,cpp}`, `schema.{h,cpp}`, `views/`.
- **Оформление v3** (`src/artifact/framing.h`): 32-байтовый заголовок; магии `NINFER\0\003` (entry) и `NINPRT\0\003` (part); `kPayloadAlignment = 4096`; `ArtifactId = std::array<std::byte,16>` — лежит на сдвиге 16 файла, **ровно там, где fork ищет `quasar_id`**.
- `Reader` (`src/artifact/reader.h`): `ReadSegment{file_index, file_offset, destination_offset, bytes}`, `directory()`, `artifact_id()`, `find(id)`, `geometry`, `segments`, `read_into`, `read_object`, `open_file`.
- `schema.cpp`: обязательные объекты `metadata` и `provenance`; `metadata.name` валидируется `require_id`.
- Погрузка моделей через `artifact::Binder`: `binder.resource(component, role)` — строгое связывание. Пример — `src/models/qwen3_5/load/`: `resources.cpp` (33 строки: tokenizer/chat-template/generation-config, DFlash2 `selector_top_k`-проверка), `text.cpp` (145 строк), `mtp.cpp`, `bindings.h`.
- Рецепты конвертации (`docs/weight-conversion.md`): `qwen3_6_27b`, `qwen3_8_27b`, `qwen3_8_27b_nvfp4`, `qwen3_6_35b_a3b`, `qwen4_35b_a3b/_a16`, `glm5next`, `glm5next_fp4_local`, `inkling2`, …; флаги `--components text,vision,mtp,dflash2`, `--source quantized=/dflash2=`, `--proposal`; «Engine loads only the ones selected at startup, including at most one speculative backend».

### 1.3 Изменения upstream с 2026-08-30 (d9dbe1ce) (c)

- **`cde57e48`** — maintainer-документация под v3-контейнер (docs-only).
- **`fddba033`** — **host-backing offload**: часть объектов контейнера держится на host (файл/маппинг) вместо резидентности в VRAM.
- **`7c4c5e3e`** — nvfp4 expert banks + импорт block-fp8 MTP (преимущественно qwen4_exp/MoE-конверсии).
- Остальные коммиты диапазона каталог `src/artifact/` почти не трогали: v3-формат стабилен (проверено `git log --stat d9dbe1ce..dc60e8e9 -- src/artifact`).

### 1.4 Ответ на вопрос лида и вердикт (d)

**«Загрузит ли upstream QUASAR v3?»** — в части парсинга: **да**. QUASAR `.ninfer` — штатный upstream v3-контейнер (магия `NINFER\0\003`, 32B-заголовок, 16B artifact id на сдвиге 16, `metadata.name == "qwen3.8-27b"` проходит `require_id`, `bindings{}` в контейнере есть). Общий `Reader`/`Binder` upstream его разберут и свяжут: требования `qwen3_5`-загрузчика (text-ресурсы: tokenizer.json/chat_template.jinja/generation_config.json; mtp-объекты) в QUASAR присутствуют; dflash2-объекты опциональны («at most one speculative backend»). **Но исполнять распарсенный каталог на sm_70 нечем** — build-target'а нет (§0).

- Формат v3 и загрузка QUASAR: **applies as-is** — уже реализованы в fork через `Qwen38Nvfp4V3Adapter` (`reader.cpp:283–710`); QUASAR — приёмочный артефакт релиза 0.1.2 Vision, работает (512/512 ID).
- Upstream-ридер в целом: **not applicable to sm_70 (почему)** — upstream не собирается под sm_70 (`cmake/NinferPlatform.cmake`: только 120a/121a; NVFP4-линейные ядра и qwen3_5-опы требуют sm_120a); портировать ридер ради формата нет смысла — формат уже у fork.
- Опциональный бэкопорт **`fddba033`** (host-backing offload): **needs porting (что работа)** — маппинг «холодных» объектов (vision-башня/dflash2/резервы) в host-mmap с lazy-подгрузкой поверх fork-ридера; оценка **M**, риск **M** (влияние на время загрузки и VRAM-бюджет 16GB; приёмка — повтор 512/512 ID). Ценность: высвобождение VRAM под KV в 85K-сценариях (конкурирует с RAM-KV, но статичнее).
- **`7c4c5e3e`** (nvfp4 expert banks): **needs porting** (L, риск M), но для dense 27B QUASAR ценности почти нет — это MoE-bank-механика qwen4_exp; отложить.
- Итоговый вердикт подсистемы: **applies as-is** (формат и загрузка QUASAR уже в fork), плюс 1 опциональный **needs porting (M)** — host-backing.

---

## 2. SPECULATIVE DECODING (MTP / DFlash2)

### 2.1 Состояние fork (a)

- Бэкенды: **MTP** (MTP3 на 3.8, **MTP4 на QUASAR**, draft window ≤ 7), **DFlash2** (TP2/TP4; в QUASAR — опциональный пакет W8/BF16; 27B/35B), **DFlash** (35B text-only).
- Код: `src/ops/launcher/{mtp_round, dflash_selector, speculative_round, dflash_conv, mtp_pack}.cu(+.h)`, `src/ops/kernel/{speculative_round, mtp_round, mtp_pack}.cuh`, `src/ops/wrapper/*`; target-часть: `src/targets/qwen3_6/impl/runtime/{mtp_impl.h, speculative_target_impl.h, dflash_context.h, dflash_context_impl.h, dflash_impl.h}`, `src/product/speculative_options.h`.
- **TP2-механика** (`mtp_impl.h`): `MtpRoundView` — слайс `MtpDecodeState` по рангу (anchors, frontiers, budgets, current_extents, draft_limits, current_drafts, verify_ids, target_logits, **proposal_logits**, accepted, next_extents, next_drafts, `const ops::SamplingConfig* sampling` и т.д.); оба ранга режутся одной функцией — OOB-запись ранга-1 в буфер на чужой GPU молча проходит, поэтому срез централизован. Операции раунда: mtp_round → gdn_replay → scatter → scalar.
- **Приёмка** (`speculative_target_impl.h`): `target_verify_accept` требует `frame.replay_records` (ReplaySSM, `GdnStateAction::RecordForReplay`); greedy → `speculative_accept_greedy_tokens`, sampling → `speculative_accept_drafts(…, frame.draft_distribution, …)`; затем `speculative_select_accepted_hidden`; параллельный verify — по фрейму на peer (`rank_views`).
- **Фиксированная геометрия + самодельная адаптация** (ключевой факт подсистемы):
  - флаг `adaptive_mtp` — `program.h:380` (`const bool adaptive_mtp;`), передаётся в реализацию `program_impl.h:308` (`adaptive_mtp(plan.adaptive_mtp)`);
  - эвристика streak: `request.mtp_acceptance_streak` — 3 подряд полных приёмки → `mtp_draft_limit = min(proposed+1, draft_window)`; дважды `2*accepted < proposed` → `max(proposed-1, 1)` (`program_impl.h:1206–1232`);
  - `proposal_window = adaptive_mtp ? mtp_draft_limit : draft_window` с clamp (мин. 1) — `program_impl.h:3266`;
  - при смене ключа `(profile, proposal_window)` **пересобирается** `adaptive_mtp_graph` (`DecodeGraphExecutable`, `program.h:457–458`: `DecodeGraphExecutable adaptive_mtp_graph; std::optional<std::pair<std::size_t,std::uint32_t>> adaptive_mtp_graph_key;`) — `program_impl.h:3337–3346`;
  - профили граф — `layouts_impl.h`: `mtp_graph_profiles(capacity, draft_window)` (граф на каждую ширину), `instance.h:53` `Variant::mtp_graph_profiles(capacity, draft_window)`.
- Якоря: QUASAR TP2 85K MTP4 ≈ 198 tok/s (2026-10-19); DFlash7 167.5/168.1 (2026-11-15).

### 2.2 Состояние upstream (b)

- **Модельно-агностический адаптивный контроллер** — `src/models/common/speculative/`: `controller.{cpp(528),h(57)}`, `cost_model.{cpp(235),h(99)}`, `calibration.{cpp(123),h(34)}`, `cost_query.h(99)` + тест `tests/models/common/test_speculative_controller.cpp` (533 строки) — ~1000 строк ядра.
- Контракт (из `controller.h`): `kMaxSpeculativeDrafts = 15`; `SequenceSpeculativeState` (`static_assert ≤ 160` байт: `attempts_`/`accepts_` float[15], `last_draft_confidences_` unorm16, `last_draft_count_`) — по последовательности, а не по модели; API: `observe_speculative_round(attempted_extent, accepted_drafts, draft_confidences)`, `observe_ordinary_round(top1_prob)`, `predict_conditional_survival(backend, max_drafts, out)`, `draft_attempt_weight(position)`.
- **Ширина раунда:** `select_adaptive_round(backend, max_drafts, owner_count, PhysicalBatchShape, ExecutionPath, const DecodeGraphRoutes*, const SpeculativeCostModel&, span<const AdaptiveRowInput>, max_context) → DecodeRoundPlan` — выбор среди **презахваченного набора** `DecodeGraphRoutes` (графы по ширинам); `DecodeRoundRequest{budgets, extents, route, record_online_cost}`; **одноколесное сужение** `narrow_after_proposal(…) → NarrowedTargetPlan{target_route, verify_drafts}` — до целевого forward, по довериям draft'ов (`W_exec <= W_init`, `proposed_tokens >= drafted_tokens`).
- `cost_query.h`: бакет контекста `log_context(ContextBucket) = std::bit_width(context_bucket_tokens(bucket)) - 12`; `RouteCost` — вогнутая функция нагрузки, скалярное произведение признаков вынесено в модель; бакет proposal: MTP = `mtp_steps − 1`, DFlash* = `head_columns + 1`.
- **Структура физической модели** (`cost_model.{h,cpp}`): признаки раунда = (ширина proposal, число owner-последовательностей, контекст-бакет, путь исполнения); стоимость = линейная комбинация признаков с вогнутостью по ширине (условное ожидание выживших draft'ов убывает, стоимость forward — растёт); параметры — `std::vector` коэффициентов, **заполняются стартовой калибровкой** (`calibration.{h,cpp}`: 123+34 строки): короткая серия фиксированных угловых расписаний (corner schedules — фиксированные сочетания ширины/контекста/нагрузки), замеры времени + принятые токены → решение по коэффициентам. Калибровка — **device-агностична** (ничего про sm-коды, L2 или SM-число не зашито).
- **Граф-связка** (`DecodeGraphRoutes`): контроллер принимает указатель на **набег заранее захваченных** маршрутов (по ширинам; KV-gated mid-width: ширина N-граф «включается» только когда KV-резерв позволяет); `select_adaptive_round` возвращает `DecodeRoundPlan` с выбранным маршрутом; `narrow_after_proposal` может сузить до уже захваченного узкого target-маршрута — новых захватов в рантайме нет (совпадает с fork-политикой «no runtime graph capture» — `docs/maintainer/concurrent-inference-architecture.md` §1.2).
- Документация `docs/maintainer/speculative-decoding.md` (149 строк): тир **C** (междуровневое, экспоненциальное затухание, иерархическая сужающая оценка условного выживания), тир **S** (одноколесное сужение до forward); **чтение доверия**: TP-шардировка vocab → AllGather FP32 max + log-sum-exp → `p_top1` по полному словарю и top-1 MTP draft head; MTP proposal = argmax one-hot; **физическая модель стоимости, стартовая калибровка, «узкое» граф-гейтирование** (KV-gated mid-width graphs); `draft_tokens` задаёт окно K, `W_max = K + 1`; `SpeculativeLengthPolicy` Fixed/Adaptive; «granted_limit» — необязательное выделение под draft без эвакуации кэша/преэмции; «необходимо гарантировать отсутствие смещения в случайной приёмке — q/p-контракт».
- Модельная интеграция: `b846f087` (динамический speculative через mtp/dflash/dflash2 в qwen3_5), `706c896c` (опциональные context-резервы + детерминированная геометрия раунда); DFlash2 — `src/models/qwen3_5/execution/draft.cpp` (701 строка).

### 2.3 Изменения upstream с 2026-08-30 (d9dbe1ce) (c)

Цепочка (все в `src/models/common/speculative/` + qwen3_5): `58a54998` → `d1e00f8b` → `e1852c20` → `df59d316` → `706c896c` → `b846f087` → `9073da51` → `35c70243` → `ba3e4163` → `19d23a91` → `66b7fefc` → `90bae8dd` (confidence readouts) → `03177b91` → `edee5429` → `afeab9fc` → `a3a3dd5b` (docs). Итог: полностью готовый адаптивный контроллер + физическая модель стоимости + стартовая калибровка + граф-связка + документация.

### 2.4 Ответ на вопрос лида и вердикт (d)

**«Переносится ли адаптивный MTP-контроллер на fork MTP4 на V100?»** — **да, в принципе**; ключевые совпадения:

1. Контроллер **не зависит от модели/ядер** — оперирует абстрактными `PhysicalBatchShape`, `ExecutionPath`, `DecodeGraphRoutes`, `SpeculativeCostModel`; ~1000 строк + 533 строки теста портируются в `src/core/` (или `src/runtime/speculative/`) почти как есть.
2. **Выбор ширины уже частично есть в fork**: `adaptive_mtp` пересобирает графу под `(profile, proposal_window)` — ручной аналог «KV-gated mid-width graph». Upstream-контроллер заменяет streak-эвристику стоимостью; **стартовая калибровка сама измеряет углы (corner schedule) на устройстве — модель стоимости самокалибруется на V100**, жёсткой привязки к 5090 нет.
3. Разрывы, которые нужно закрыть:
   - fork захватывает графу по текущему ключу и пересобирает (`cudaGraphExecUpdate`/instantiate), а контроллер ждёт **набор** `DecodeGraphRoutes` по ширинам, захваченных заранее — расширить `mtp_graph_profiles` на набор MTP1/2/3/4 (M; VRAM: QUASAR MTP4 @C=2 уже ~150 MiB не-ранг-0 — набор из 4 граф заметно дороже → лимит C для адаптивного режима);
   - **чтение доверия draft'ов**: MTP в fork — argmax one-hot, top-1 доверие читается из `MtpRoundView.proposal_logits` — тривиально; DFlash2 — `draft_distribution` уже в `speculative_target_impl.h`;
   - встраивание в `MtpBatchContext`/`schedule::mtp_decode_batch` и в `SequenceState` (160B state на последовательность — влезает);
   - одноколесное сужение требует доступа к довериям ДО целевого forward в одной раунд-транзакции — вставка в `target_verify_accept`-поток; TP2-словарные доверия уже на ранге-0 через logit all-gather (128 reduces + 1 logit all-gather — `docs/maintainer/tp2-yarn-1m.md:71`).
4. Приёмка: обязателен повтор якорей (QUASAR TP2 85K MTP4 512/512 ID, 1Cat 100.379) — смена ширины меняет граф-геометрию и траекторию.

- Вердикт: **needs porting (какая работа)**: (а) перенос `models/common/speculative`-ядра в `src/core/` — M; (б) захват набора граф по ширинам — M, с VRAM-лимитом C; (в) встраивание в MTP4-ранд + TP2-доверия — M; (г) калибровка на V100 TP2 + квалификация — M. Итог **L** (M, если оставить только модель стоимости поверх существующего `adaptive_mtp`, без одноколесного сужения). Риск **M** (изменение ширины меняет траекторию; якоря строгие, но присутствуют).
- Ожидаемый выигрыш: приёмка QUASAR MTP4 падает с длиной (68.38% @2K → ниже @85K, `docs/performance.md`) — адаптивное сокращение ширины на длинных контекстах должно вернуть часть 198 tok/s, теряемых на «пустых» draft'ах; точную оценку даст только калибровка на V100.

---

## 3. CONSTRAINED DECODING (gbnf / JSON / tool calls)

### 3.1 Состояние fork (a)

- **Отсутствует полностью**: `grep -r "gbnf|xgrammar" src/ docs/ AGENTS.md` — ноль совпадений. `src/text/` = только `unicode.{cpp,h}`.
- `src/serve/openai_schema.{h,cpp}` не описывает `response_format`/structured outputs; `generation_service` не знает о ограничениях. `src/serve/` = {anthropic_schema, console_log, external_vision, generation_service, http_server, openai_schema, request, request_log, responses_http, responses_schema, response_store}.
- Смежные механики уже есть: `src/serve/anthropic_schema.{h,cpp}` (tool-call схемы), сохранение кавычек в tool-тегах (`78b14595` fix(serve): preserve quoted tags in tool calls).

### 3.2 Состояние upstream (b)

- **Вендоринг ядра**: `third_party/xgrammar/` (CPU-core xgrammar + dlpack + picojson + converter_ext; `CMakeLists.txt` 41 строка) — коммит **`7e2973ee`** (2026-10-05, «build: vendor xgrammar cpu core»).
- **Фасад**: `src/text/grammar.{h(92),cpp(484)}`:
  - `GrammarVocabulary` — общий raw-token словарь + ленивые byte→pieces индексы (модельно-агностично: работает по токенам словаря);
  - `GrammarStateConstraint` — интерфейс, который модель предоставляет грамматике: `filter(mask)` / `accept(bytes)` / `confirm()` / `discard()`;
  - `GrammarSession` — по-запросу транзакционный матчер: `masks(drafts, words)`, `accept(token|tokens)`, `confirm`, `discard`, `observe`, `uploaded`;
  - `GrammarCompiler` — по-модели компилятор с ограниченным кэшем грамматик.
- **Интеграция в исполнение** — **`08902f73`** (2026-10-06, «gbnf across backends»): `models/qwen3_5/program/grammar_masks.cpp` (+31), `decode.cpp` (+158), `draft.cpp` (+130), `graphs.cpp` (+226 — маски внутри CUDA-графов), `frontend/output_session.cpp` (+72), `execution_context.h` (+19), `planning/startup.cpp` (+17).
- **Функциональность поверх**: `eb6696ae` (10-06) JSON mode + schema; `41e50d0d` (10-06) constrained tool calling; `8ffa3131` (10-07) choice + regex; `2734a56e` (10-07) композиция ограничений + диагностика; serve: параметр `structured_outputs.grammar` (`src/serve/generation_service.h:69`).
- **Семантика** (`docs/maintainer/speculative-decoding.md`): «Grammar, penalty и truncation действуют в собственных математических позициях; нельзя подрезать q, имитируя другой proposal» — маски применяются к целевым/черновым логитам на их месте, не искажая proposal-распределение; при случайной приёмке `q != p` — безbias-контракт сохраняется.

### 3.3 Ответ на вопрос лида и вердикт (d)

- **Модельно-агностичность, включая QUASAR:** **да** — механизм работает через **маскировку токенов словаря** (по индексу), а не через внутренние веса; `GrammarVocabulary` строится от любого tokenizer'а. QUASAR (словарь Qwen3.8, W8 vocab/MTP, v3-контейнер) поддерживается так же, как любая другая модель fork. Это ровно критерий «model-agnostic, incl. QUASAR» из задачи.
- **Характер:** новая фича для fork (в fork её нет), портируемая слоями:
  1. `third_party/xgrammar` — **as-is, S**;
  2. `src/text/grammar.{h,cpp}` — **as-is, S** (использует только xgrammar + vocabulary, ни одного kernel'а);
  3. интеграция в fork — **M**: `openai_schema`/`generation_service` (response_format json / json_schema / grammar), target-путь (маска перед сэмплированием в `mtp_round`/`speculative_round`/DFlash-приёмке; в CUDA-графах — загрузка маски как граф-параметра, по образцу upstream `graphs.cpp` +226), per-request `GrammarSession` в lane/RequestControl.
- **Риски:** взаимодействие с MTP-приёмкой (см. §3.2: не подрезать q; у fork greedy MTP — просто, sampling — нужно повторить residual-контракт); TP2 (маски на логитах — после all-gather vocab, т.е. на ранге-0 — просто); маски draft'а на шагах MTP (per-step, по образцу `draft.cpp` +130).
- Вердикт: **new feature candidate**. Оценка **M–L**, риск **M**. Продуктовая ценность высокая (JSON-mode/tool-calls в headless/TUI/GUI serve — прямое требование интеграций; QUASAR — флагманский артефакт). Рекомендую **первым** в очереди трансплантаций.

---

## 4. KV CACHE

### 4.1 Состояние fork (a)

- **INT8 group-64 пэйджированный KV** — базовый формат: 1 байт/элемент + FP16 group-64-масштабы; бюджет: `head_dim × 2 (K+V) × 1 byte = 16 KiB/token, plus 0.5 KiB FP16 group-64 quantization-scale` (`docs/maintainer/tp2-yarn-1m.md:145`).
- Спецификация — `docs/maintainer/paged-kv-cache.md`; форматы — `docs/maintainer/tensor-formats.md`; MTP4-режим — «INT8 per-token-head KV» (`docs/performance.md`).
- Эксперимент **RAM-KV** (AGENTS.md, §15 `paged-kv-cache.md`): пины страниц волны + Q/K cosine mean-128 retrieval + хронологические resident page tables; обход 16GB-лифта — доказательство KV-давления в 85K-режиме.
- Attention: собственные Volta-ядра (`volta_long_attention`/`volta_fast_decode`), GDN-состояния, ReplaySSM.

### 4.2 Состояние upstream (b)

- **Централизованный контракт форматов** — `include/ninfer/kv_cache_format.h` (введён `a2761ec1`):
  - векторные форматы: `BFloat16`, `Float16`, `Int8Group64F16` (8 бит, G64, FP16-масштаб — **класс формата fork'а**), `Fp8E4m3fnGroup128Ue8m0` (8 бит, G128, UE8M0), `Nvfp4Group16Ue4m3` (4 бит, G16, UE4M3);
  - профили хранения `KvCacheStorage`: `bf16`, `int8`, `fp8`, `nvfp4`, **`k8v4`**.
- **Что такое k8v4** (ответ на вопрос лида): `Fp8KeyNvfp4Value` — **асимметричное KV-кодирование: K = FP8 (E4M3, group-128, UE8M0), V = NVFP4 (E2M1, group-16, UE4M3)**; оба операнда проходят фиксированное **FP32 D256 Hadamard-вращение** перед квантованием (`src/ops/kv_cache/kernels/write/k8v4.cuh`: «Asymmetric K8V4 append kernel. K uses the existing G128 E4M3/UE8M0 cache codec; V uses the group-16 packed E2M1 cache codec. Both operands receive the fixed FP32 D256 Hadamard rotation»).
- **Требует ли NVFP4 KV FP4-тензорных ядер? — нет для референсного пути.** Attention-ядро k8v4 (`src/ops/softmax_attention/kernels/causal/k8v4/grouped_mma.{cuh,inl}`) — producer/consumer-варп-пайплайн с **программной деквантизацией** `nvfp4_dequant_f16x8` и FP32 FMA (`__fmaf_rn`, строки ~421–441) — CUDA-core путь, исполняемый на любом sm; запись (`kernels/write/k8v4.cuh`, `nvfp4_group16_codec.cuh`) — CUDA-core group-16 NVFP4-квантование. FP4-тензорные ядра нужны только *альтернативному* tiled/nvfp4 MMA-пути, тюнированному под sm_120a. У V100 нет FP4 (и FP8) тензорных ядер (sm_70) — это блокирует только tiled-MMA-вариант, **не само k8v4-хранилище**.
- Сравнение байт/токен (head_dim 128, K+V, 64 хэда — Qwen3.8-27B; масштабы учтены):

| Профиль | K | V | Итого/токен (без масштабов) | С масштабами | Относительно fork INT8 G64 |
|---|---|---|---|---|---|
| fork INT8 G64 (статус-кво) | 8 бит | 8 бит | 16 KiB | +0.5 KiB FP16-масштабы | 100% |
| upstream `fp8` (K8/V8) | 8 бит G128 UE8M0 | 8 бит G128 UE8M0 | 16 KiB | +0.25 KiB UE8M0 | ≈100% (только точность) |
| **upstream `k8v4`** | 8 бит G128 UE8M0 | **4 бит G16 UE4M3** | **12 KiB** | +≈0.3 KiB | **−25%** |
| upstream `nvfp4` | 4 бит G16 UE4M3 | 4 бит G16 UE4M3 | 8 KiB | +≈0.25 KiB | **−50%** |

  (масса K/V при 64 хэдах × dim 128 = 8192 элементов; 16 бит/эл → 16 KiB, 12+4 бит/эл → 12 KiB; точные значения по `kv_cache_format.h` и `paged_kv_cache.{h,cpp}`.)
- Пэйдж/cyclic унификация и mixed-спаны — см. §4.3.

### 4.3 Изменения upstream с 2026-08-30 (d9dbe1ce) (c)

- **`4ac73c47`** (2026-09-01, «feat(kv-cache): add nvfp4 and k8v4 modes»; 85 файлов, +6149/−1151): `nvfp4_group16_codec.cuh` (132 строк), `append/k8v4_kernel.cuh` (130), `append/nvfp4_kernel.cuh` (121), лаунчеры, `paged_kv_cache.{h,cpp}`, bench, тесты (+423).
- **`a2761ec1`** (2026-09-02, «centralize format contracts»; 27 файлов, +120/−1123): вся информация о форматах вынесена в `include/ninfer/kv_cache_format.h`, model-cards обновлены.
- **`21a0e85f`** (2026-09-02, «use fp16 V storage and PV compute in bf16 profile»): V-страницы bf16-профиля храним/считаем FP16 (PV-точность).
- **`a0d27b22`** (2026-10-08): mixed row spans в paged kv (одна страница — разные форматы по строкам).
- **`35c28b50`** (2026-11-26, «unify D128 BF16/FP8 paged and cyclic KV storage»): единая D128-база для paged и cyclic (ring) хранилищ.
- **`77c2e5e2`/`d0896e1f`/`279b11bd`** (см. §7.3): нативные ragged-ядра (`kv_cache_append` +300 строк, `scatter_ragged_last_columns`, varlen causal softmax) — часть prefill-стека, но сами по себе полезны и для fork-чанков (1024-токенные prefill-чанки могут стать ragged-батчами при C>1); оценивать вместе с §7.
- Пейдж-хранилище upstream: `src/ops/kv_cache/` — `paged_kv_cache.{h,cpp}` (пэйджированные страницы + append/read), `cyclic_kv_cache` (ring), mixed-spans (`a0d27b22`), формат-контракт в `include/ninfer/kv_cache_format.h`. Документация paged KV (`docs/maintainer/paged-kv-cache.md`) после `4ac73c47` переехала в `docs/maintainer/context-management.md`.
- Численная база upstream: bench/ops `kv_append_bench` и `causal_attn_bench` с FP64-оракулами; тесты `tests/ops/test_kv_cache*` (+423 строки в `4ac73c47`).

### 4.4 Ответ на вопрос лида и вердикт (d)

- Текущий INT8 G64 KV fork совпадает с upstream-профилем `int8` **классом формата** (8 бит, group-64, FP16-масштаб) — контракт `kv_cache_format.h` (`a2761ec1`) **applies as-is** (заголовочный, S) и полезен как общий словарь форматов.
- **k8v4 (K8+V4):** **needs porting (какая работа)**:
  - (а) `nvfp4_group16_codec` + write-ядро — CUDA-core, почти as-is, но retune под sm_70 (6 МБ L2, 90 SM);
  - (б) attention-ядро k8v4 — producer/consumer-расписание пересчитывается; `nvfp4_dequant_f16x8` + FMA исполняются на sm_70;
  - (в) D256 Hadamard-ротация — FP32, как есть (числа на sm_70 повторить);
  - (г) встраивание в fork-paged KV: 16 KiB/token → **12 KiB/token (K 8 KiB + V 4 KiB + масштабы)**, т.е. **−25% KV-буфер** при сохранённом качестве K; качество V — новое, требует perplexity-прогона.
  - Для полного `nvfp4` (K4+V4, 8 KiB/token, **−50%**) — качество V ещё ниже, риск выше; начать с k8v4.
  - Оценка **L–XL**, риск **M** (численная приёмка: 512/512 ID на QUASAR + perplexity; Hadamard-числовые эффекты на sm_70).
- Ценность: 85K-контекст на 16GB — KV-лифт (RAM-KV — доказательство боли). −25…50% KV даёт +33…100% вместимости при том же C — реальный продуктовый выигрыш.
- Tiled-MMA nvfp4-attention (sm_120a): **not applicable to sm_70 (почему)** — требует FP4/FP8 тензорных ядер (sm_89+/sm_120a); V100 их не имеет; референсный CUDA-core путь этого не требует.
- Итоговый вердикт подсистемы: **needs porting** (k8v4: L–XL, риск M) + 1 applies as-is (контракт форматов) + 1 not applicable (tiled-MMA).

---

## 5. TP2 / DISTRIBUTED

### 5.1 Состояние fork (a)

- **UVA P2P-транспорт** (NVLink v2, V100 SXM2) — `src/ops/common/allreduce.cu`:
  - host-side composition: DMA = **`cudaMemcpyAsync` D2D по UVA-указателям, намеренно НЕ `cudaMemcpyPeerAsync`** — последний отклоняется внутри stream-capture (`cudaErrorStreamCaptureUnsupported`; измерено на CUDA 13.1 / driver 580.178.04, probe `tools/tp2/capture_probe.cu` + `tools/tp2/transport_probe.cu`);
  - трёхфазная event-хореография: A — record `inputs_ready[r]`; B — wait `inputs_ready[1-r]` → pull/sum → record `pull_done[r]`; C — wait `pull_done[1-r]` → combine/publish;
  - локальный combine переиспользует тело qualified residual_add (BF16 x+=y, FP32-накопление, единственное RNE-запись); small SM70 P2P-суммы читают оба операнда в rank-local staging.
- `src/core/peer_copy.{h,cpp}`: `peer_copy_begin/copy/end` — UVA D2D копирования с event-зажимами, граф-захватываемые.
- `src/core/decode_graph.{h,cpp}`: `DecodeGraphPeerBridge` (:28), `DecodeGraphDefinition` (:69), `DecodeGraphExecutable` (:97); заголовок `decode_graph.cpp` документирует **5 измеренных многоустройственных ограничений capture** (см. §6.1).
- Замеренные малые сообщения: **10 KiB `allreduce_sum` ≈ 16 µs**; на одно-токеновый target-forward — **128 reduces + 1 logit all-gather** (`docs/maintainer/tp2-yarn-1m.md:70–71`).
- Продукт: TP2 (базовый), экспериментальный TP4 (4×V100 NVLink, пакетные каналы 640 KiB, T9..64), эксперимент PP2 C=1.

### 5.2 Состояние upstream (b)

- `src/distributed/`: `bootstrap`, `communication` (+`implementation.h` — внутренний интерфейс `Backend`; `nccl.cpp` (316 строк) — NCCL-бэкенд; `native/` — `backend.cpp`, `collective.cu` (450), `protocol.h`, `rdma.{h,cpp}` (534)), `deployment`, `launch`, `startup`, `topology`, `transport`, `wire`.
- `native/protocol.h`: **lane/rail RDMA message protocol** — `kMaxLanes=16`, `kMaxRails=2`, `kSlots=2`, `kHeaderBytes=64`, **`kSmallBytes=8192`** (порог «маленького» сообщения), `kTileBytes=131072`, `kPeerTileBytes=65536`, `kPeerOperation=4`; `Control` — сигналы ready/reusable/received/consumed/expected per lane. Это протокол под interconnect Spark (Ethernet/RoCE: 16 lanes × 2 rails — у Spark NVLink нет).
- **Выбор бэкендов** (`communication/selection.cpp`): `preference()` — `CommunicationPolicy::{Native,Nccl}` принудительный; иначе **2-rank Spark → Native** («Two-rank Spark measurements favor native across the supported payload range»), всё остальное → NCCL; `select_collectives` — **маршрутизация по каждому коллективу** (`supports({operation, dtype, count, reduction, root})`).
- README: two-rank Spark groups предпочитают Native RDMA (нужны NCCL + libibverbs dev headers).
- Распределённые программы моделей: qwen4_exp 2-rank (`27df5a34` prepare shards, `dcc576ba` activate prepared rank programs, `56a8cf90` enable two-rank inference and decode graphs); DP-плейсмент (`5cc161ca`).

### 5.3 Изменения upstream с 2026-08-30 (d9dbe1ce) (c)

- **`5cc161ca`** (2026-10-24, «feat(context): add attention DP placement foundations»; 100 файлов, +4450/−965).
- **`27df5a34`** (10-19, 75 файлов, +2426/−267), **`dcc576ba`** (10-19, 36 файлов, +877/−288), **`56a8cf90`** (10-19, 80 файлов, +2771/−394) — цепочка 2-rank qwen4_exp: подготовка шардов → активация rank-программ → decode-графы.
- **`23d6de50`** (2026-11-08, «feat(distributed): separate communication backends»; 22 файла): вынос `implementation.h`, `nccl.cpp` (316), `preparation.{h,cpp}`, `selection.{h,cpp}`; `communication.cpp` переписан (~565 строк diff).
- **`a1df8b38`** (11-08, native Spark collectives), **`fff36c40`** (11-08, «expand native communication coverage»: `collective.cu` 450-строчный diff, `backend.cpp` 329, `rdma.cpp` 534, `protocol.h` 82 — lanes/rails/слоты из §5.2), **`d6c26471`** (11-08, «enable automatic native communication»; 13 файлов).
- Цепочка 2-rank qwen4_exp (см. выше): `27df5a34` (подготовка шардов) → `dcc576ba` (активация rank-программ) → `56a8cf90` (2-rank inference + decode-графы); плюс DP-плейсмент `5cc161ca`. Итог — полный цикл «шард → rank-программа → граф → исполнение» на RDMA-транспорте Spark; **ни одна из этих цепочек не имеет NVLink-аналога**.

### 5.4 Ответ на вопросы лида и вердикт (d)

**«Чистое ли разделение бэкендов или Spark-specific?»** — ответ двучленный:

1. **Абстракция чистая и не Spark-specific на уровне интерфейса**: `Backend` (`implementation.h`) + пер-коллектив маршрутизация (`select_collectives`) + политика выбора (`selection.cpp`) — NVLink-UVA-бэкенд мог бы быть написан по этому же интерфейсу. Но **реализация только одна не-NCCL — RDMA message-passing** (`native/`), спроектированная под interconnect Spark (Ethernet/RoCE, lanes/rails). NVLink-бэкенда нет.
2. **Улучшений NVLink P2P малых сообщений в upstream нет.** Малый путь (≤ `kSmallBytes` = 8 KiB) — тот же пакетный RDMA-протокол; ничего про UVA peer-reads/zero-staging. Fork-дизайн (16 µs на 10 KiB, 3-фазная хореография, граф-захватываемость, 128 reduces/forward) — именно NVLink-native решение той же задачи и уже лучше того, что upstream предлагает для своего interconnect.

- Вердикт: **not applicable to sm_70 (почему)** — upstream-distributed целевое железо = Spark RDMA + 5090 DP (и build-target'а sm_70 нет); V100 TP2 NVLink не входит в его матрицу. Портирование = **XL** без продуктового выигрыша (fork-транспорт быстрее по малым сообщениям и граф-совместим).
- Единственная заимствование-кандидата: **концепция per-collective бэкенд-маршрутизации** (документационная, S) — для будущего TP4/PP2 выбора путей; кода не нужно.
- Итоговый вердикт подсистемы: **not applicable to sm_70 (почему)** + 0 кодовых портов.

---

## 6. CUDA GRAPHS

### 6.1 Состояние fork (a)

- `src/core/decode_graph.{h,cpp}`: `DecodeGraphPeerBridge` (:28), `DecodeGraphDefinition` (:69), `DecodeGraphExecutable` (:97). Заголовок `decode_graph.cpp` документирует **5 измеренных многоустройственных ограничений** (измерены через `tools/tp2/capture_probe.cu` + `transport_probe.cu`):
  1. два живых capture нельзя связать (`cudaErrorStreamCaptureMerge`) → **ОДИН граф содержит узлы обоих устройств**, peer-stream форкнётся в origin capture (`DecodeGraphPeerBridge`);
  2. memcpy-узлы обязаны называть память **UVA-указателями** (peer-копирование — `cudaMemcpyAsync` D2D);
  3. `cudaGraphExecUpdate` требует ту же топологию **включая резидентность устройств** → профиль-свапы работают внутри семейства (одно тело, два DeviceContext) — проверено в `tests/targets/qwen3_6_27b/test_graph_tp2.cpp`;
  4. instantiate с флагами 0 — без device-launch (кросс-устройственные графы принимают single-device launch);
  5. event record/wait становятся **рёбрами, не узлами** (хореография 4 event-коллективов = 0 узлов).
- Профили: `mtp_graph_profiles(capacity, draft_window)` / `dflash_graph_profiles(capacity, draft_window, batch_size, long_attention)` (`instance.h:53–61`) — набор захватывается при подготовке программы; `layouts_impl.h` строит профили на каждую ширину.
- Адаптивный режим — пересборка `adaptive_mtp_graph` под ключ `(profile, proposal_window)` (`program_impl.h:3337–3346`).
- Весь TP2 decode-программ граф-захватывается — это основа 198 tok/s QUASAR (и TP4: 322.2 tok/s @300W).

### 6.2 Состояние upstream (b)

- `src/models/common/graph/`: `graph.{h,cpp}`, `suite.{h(100),cpp(241)}`, `kernel_patch.{h,cpp}` (в т.ч. `DecodeGraphKernelPatch`), `target_body.h` — **unified flat `DecodeGraphSuite`**.
- `DecodeGraphSuite(DeviceContext&, MemoryArena&, SpeculativeBackend, bool proposal_handoff, ParallelExecution* = nullptr, moe::Schedule* = nullptr)`; `prepare(BatchExecutionPlan, speculative::DecodeGraphRoutes, GraphPreparation, DecodeGraphBindings)` — **набег с захватом набора маршрутов**; затем `launch_proposal(RoundRoute)`, `start_target(RoundRoute, TargetReplay) → TargetProgress`, `decide`, `commit(repair, counts)`; `ProposalTopology { FusedGatedMtp, FusedBlock, SplitProposal, FusedMtpPrefix }`; `DecodeGraphBindings{fuse_mtp_prefix, stage(TargetReplay), warmup_proposal, warmup_target, proposal(ProposalCapture), target(TargetCapture), decision, commit(...)}`; ProposalGraph/DecisionGraph/CommitGraph — на `RoundRoute`; workspace-учёт (`workspace_peak`).
- Привязанность к models/реорганизации: `GraphBody`, `TargetReplay`, `speculative::RoundRoute`, `ParallelExecution` (RDMA-группы Spark), MoE-schedule; модели используют suite через `models/<m>/{decode,prefill}.cpp`.

### 6.3 Изменения upstream с 2026-08-30 (d9dbe1ce) (c)

- **`73db35ee`** (2026-11-23, qwen3_5: миграция decode-графов на DecodeGraphSuite, удаление legacy child-graph hooks), **`2d46299c`** (11-23, qwen4_exp: объединение device и host-PLE графов в flat suite), **`6befabca`** (11-23, glm5next: миграция на unified flat suite) — три модели на одном фреймворке.
- **`40dec5ff`** (2026-11-25, fix): передача `CudaExecutionView` в граф-захват callbacks.
- **`da2c3929`** (2026-11-26, fix: «support programmatic edges in DecodeGraphKernelPatch») — **программные рёбра**: патч уже захваченного графа (рёбра/узлы) без пересборки.
- **`a012e2bc`** (2026-09-28, fix): согласование attention-квалификации и граф-планирования движка.

### 6.4 Ответ на вопрос лида и вердикт (d)

- **Wholesale-порт DecodeGraphSuite: not applicable to sm_70 (почему)** — suite привязана к models/-реорганизации (GraphBody/TargetReplay/RoundRoute/ParallelExecution) и целевым топологиям (одно устройство + RDMA 2-rank группы Spark/NCCL); fork-стек решает **более жёсткую** задачу — граф на **два** NVLink-связанных устройства с UVA-узлами и event-рёбрами — что upstream в своём продукте не встречал. Пересборка fork-стека под upstream-suite = **XL** с потерей уже квалифицированного TP2-захвата (512/512 ID, 198/322 tok/s якоря).
- **Точечное заимствование — `DecodeGraphKernelPatch` (`da2c3929`): needs porting (исследовательское)** — работа: портовать механизм программных рёбер в `src/core/decode_graph.*`; выгода: замена пересборки `adaptive_mtp_graph` (`cudaGraphExecUpdate`/instantiate при смене `(profile, window)`) на патч рёбер/узлов → потенциально быстрое переключение ширины MTP без стоимости реинстанциации (ускоряет §2). Оценка **L**, риск **M** (топологические ограничения `cudaGraphExecUpdate` — §6.1(3) — нужно проверить на sm_70/CUDA 12.8 отдельно).
- Остальные suite-коммиты (миграции моделей, CudaExecutionView) — следствия реорганизации, портировать нечего.
- Итоговый вердикт подсистемы: **not applicable to sm_70 (почему)** (стек целиком) + 1 **needs porting (L, исследовательское)** — KernelPatch.

---

## 7. CONCURRENCY / PREFILL

### 7.1 Состояние fork (a)

- `docs/maintainer/concurrent-inference-architecture.md`: режим **C=2..8** (typical), один resident-инстанс, device domain: single GPU / 27B TP2 / SM70 NVFP4/native FP8 / Text / MTP / TP4; цель — **настоящий batched decode**: все decode-запросы волны — **один обход модели, ОДИН CUDA Graph replay**, batched-операторы.
- Prefill: **чанки по 1024 токена**, prefix-reuse (ветвления префиксов, `c7b1c81f` feat(runtime): retain prefix branches and enable long-context concurrency); bounded FIFO-ингесс (1–8 активных), **без preemption**.
- **Явные non-goals** (§1.2): request preemption/swap/pause-resume; **multi-request batched prefill или mixed prefill/decode forward**; cross-node; priority/QoS; continuous batching на десятки/сотни запросов; **захват CUDA Graph во время serving на новые shape**.
- Эксперимент PP2 C=1 (§1.2.1): tp=1, pp=2; device 1 — первые 32 слоя, device 0 — последние 32 + final norm + vocab + MTP; `pipeline_chunks` 1..8 на волну; RAM-KV пинует write-страницы волны.
- AGENTS.md: «The Engine forms one compact decode batch at every round boundary and uses bounded FIFO ingress with no request preemption. Large-scale or preemptive continuous batching, priority/QoS scheduling, additional checkpoint targets, and additional execution platforms beyond those named above are outside the current product».

### 7.2 Состояние upstream (b)

- `docs/maintainer/engine-architecture.md` + `concurrent-execution.md`: полный request lifecycle (wait/bind/execute/**pause/resume**/end); **session transactions** (неотзываемое разрешение: Context-резерв + Executor-квота до начала подготовки; COW-резервы отзываются до принятия, обязательны после); **water-filling** распределение бюджета prefill по `PrefillBudgetPolicy` + placement-фэйр-вотерлайн: «главный запрос держит жёсткий Context-резерв; остальные prefill-запросы едут „попутно“ (piggyback) только при наличной вместимости, без вытеснения кэша/миграции/преэмции; bounded short wait для слияния упаковки».
- **Packed ragged prefill** (по модели): ragged-батчи с разными длинами в одном forward; нативные ragged-ядра (§7.3); preemption recovery без остановки волны; Vision/Replay —独占 (exclusive) single-request execution step.
- Расписание живёт в per-model session-коде (`models/<m>/session/{execution,commit,request,session}.cpp`) + `models/common/context/wire.h` — отдельного scheduler-каталога нет.
- **Развёрнутая семантика water-filling** (`docs/maintainer/engine-architecture.md`, §water-filling, ~87-й абзац; китайский текст):
  - «главный запрос волны» (frontier) резервирует жёсткий Context-бюджет до начала подготовки;
  - остальные prefill-запросы волны допускаются «попутно» (piggyback) **только** при наличной свободной вместимости — без вытеснения кэша, без миграции, без preemption;
  - «bounded short wait» — ограниченное ожидание, чтобы сгруппировать (упаковать) несколько prefill-запросов в один forward (packed ragged);
  - `PrefillBudgetPolicy` — параметризуемая политика: верхняя граница prefill-токенов на волну, приоритет decode; placement-вотерлайн — фэйр-распределение по рангам/устройствам.
- **COW context reservation**: резервы context/executor создаются как copy-on-write — отзываются до «принятия» (accept) волны, после принятия становятся обязательными; это даёт атомарность «либо вся волна, либо ни одна» без блокировки.
- **Exclusive execution step**: Vision-обход и Replay (MTP-верификация с полным историческим KV) исполняются как эксклюзивный single-request шаг — не батчатся с текстовым decode; аналог fork-«ReplaySSM/GDN»-механики, но на уровне расписания.
- **Preemption recovery без остановки волны** (`77c2e5e2`): вытеснённый запрос восстанавливается на следующем доступном слоте, decode-поток не останавливается.

### 7.3 Изменения upstream с 2026-08-30 (d9dbe1ce) (c)

- **`2b375f7d`** (2026-11-24, «water-filling scheduler + session transactions»): `models/{qwen3_5,qwen4_exp,glm5next}/session/{commit,execution,request,session}.{h,cpp}` + `models/common/context/wire.h` — ~+300 строк на модель.
- **`74d0c827`** (11-24, ragged-контракты + reference-тесты), **`c90f2112`** (11-24, ragged qwen3_5), **`c39c171c`** (11-24, ragged qwen4_exp), **`ad99d8c2`** (11-24, ragged glm5next) — ragged packed prefill по всем моделям.
- **`d0896e1f`** (2026-11-25, нативный ragged `kv_cache_append` + миграция qwen3_5 mtp на ragged), **`cb90980e`** (11-25, `scatter_ragged_last_columns`), **`279b11bd`** (11-25, нативная varlen causal softmax attention).
- **`77c2e5e2`** (2026-11-07, preemption recovery без остановки волны), **`41da21f4`** (11-09, разблокировка prefill-capture при фрагментации), **`049d5fb4`** (10-21, совместное планирование cache-вместимости + prefix checkpoints), **`1fcc6dc5`** (10-23, снижение overhead admission/reclaim).

### 7.4 Ответ на вопрос лида и вердикт (d)

**«Полезен ли packed ragged prefill или overkill для режима C≤8 TP2 V100?»** — **overkill для текущего продуктового контракта**, аргументы:

1. Режим fork — **C=2..8**, и multi-request prefill — **заявленный non-goal** (§1.2 concurrent-inference-architecture.md; AGENTS.md); волны fork = decode-batch на фиксированных графах + чанкованный одиночный prefill 1024.
2. Upstream-стек оптимизирован под **throughput C>>8** (Spark/5090, десятки-сотни запросов): water-filling имеет смысл, когда есть очередь prefill; при C≤8 очередь коротка, а выигрыш от упаковки не окупает: (а) разрушение волнового граф-моделя (fork захватывает фиксированные shape'ы; runtime-capture — non-goal; ragged-батчи = динамические shape'ы), (б) per-model session-транзакции + COW-контур, которого в fork нет, (в) preemption-механика, запрещённая продуктом.
3. **Но** частичные идеи имеют ценность при будущем росте C: `049d5fb4` (capacity planning: совместно считать KV-вместимость prefill/decode — прямо бьёт по 16GB-лифту fork) и `1fcc6dc5` (дешёвый admission/reclaim) — переносимы как **концепции** в fork-планировщик (M, риск M), без ragged-ядер.
- Вердикт: **new feature candidate** — полный стек: **XL**, риск высокий, текущей продуктовой потребности нет (отложить до расширения C>8, например при публичном TP4-serving); концепции `049d5fb4`/`1fcc6dc5`: **M**. Не «not applicable to sm_70» — ограничение не аппаратное, а продуктовое/архитектурное.

---

## 8. Сводная таблица вердиктов

| # | Подсистема | Вердикт (базовый) | Работа | Оценка | Риск |
|---|---|---|---|---|---|
| 1 | Artifact container | **applies as-is** (v3 уже в fork через `Qwen38Nvfp4V3Adapter`, `reader.cpp:283–710`); опц. host-backing `fddba033` — **needs porting** | маппинг cold-объектов в host-mmap | M | M |
| 2 | Speculative decoding | **needs porting** (контроллер `models/common/speculative` ~1000 строк + граф-набор по ширинам + встраивание в MTP4 + калибровка на V100) | см. §2.4 | L (M без одноколесного сужения) | M |
| 3 | Constrained decoding | **new feature candidate** (model-agnostic, incl. QUASAR: маски словаря; xgrammar + фасад as-is, интеграция M) | см. §3.3 | M–L | M |
| 4 | KV cache | **needs porting** (k8v4 = K FP8 G128 + V NVFP4 G16 + D256 Hadamard; CUDA-core путь, FP4-TC не нужны; −25% KV-буфер); tiled-MMA nvfp4 — **not applicable to sm_70** (нет FP4-ядер) | см. §4.4 | L–XL | M |
| 5 | TP2 / distributed | **not applicable to sm_70 (почему)** (upstream = Spark RDMA/NCCL; NVLink-UVA-бэкенда нет; fork-транспорт уже лучше: 10KiB≈16µс, 128 reduces/forward) | 0 (только идея per-collective routing, S) | — | — |
| 6 | CUDA graphs | **not applicable to sm_70 (почему)** (suite привязана к models/+RDMA; fork решает более жёсткую 2-устройственную задачу); `DecodeGraphKernelPatch` — **needs porting** (исслед.) | программные рёбра в `core/decode_graph` | L | M |
| 7 | Concurrency / prefill | **new feature candidate** (overkill при C≤8: water-filling/ragged/preemption против non-goals fork); концепции `049d5fb4`/`1fcc6dc5` — M | см. §7.4 | XL (полный), M (концепции) | M–высокий |

### 8.1 Приоритет трансплантаций (рекомендация)

1. **Constrained decoding** (§3) — M–L, высокий продуктовый выигрыш (JSON/tool-calls в serve), модельно-агностично, QUASAR-совместимо; меньше всего ядро.
2. **Адаптивный speculative-контроллер** (§2) — L; потенциальный возврат части 198 tok/s на длинных контекстах (приёмка MTP4 падает с длиной: 68.38% @2K).
3. **k8v4 KV** (§4) — L–XL; −25% KV-буфер против 16GB-лифта (85K-режим, RAM-KV-боли).
4. **host-backing offload** (§1) — M; VRAM-экономия.
5. **DecodeGraphKernelPatch** (§6) — L, исследовательский (ускоряет адаптивные переключения ширины, §2).

### 8.2 Общее замечание о приёмке

Каждый порт требует повторной квалификации по fork-якорям: 512/512 совпадение ID (QUASAR TP2 85K), контрол 1Cat MTP4 100.379 tok/s, DFlash7 167.5/168.1, TP4 283.2→322.2 @300W, плюс perplexity для KV-квантования. Upstream-числа (калибровка/тюнинг на sm_120a) **не переносимы** на sm_70 — переносятся только самокалибрующиеся механизмы (speculative cost model, grammar-компилер). Числовая политика fork (AGENTS.md, «Numerical correctness»): каждый плавающий Op — один независимый FP32/FP64-оракул, точные кодексы — точный оракул; попарный parity — лишь дополнительное свидетельство.

*Отчёт составлен на основании чтения исходников обеих копий (пути и хэши указаны в разделах) и `git log/show` в clone Neroued (`d9dbe1ce..dc60e8e9`, 869 коммитов) и fork (`93cdc264..HEAD`, 130 коммитов). Ни один исходный файл не изменялся.*

---

## Приложение A. Ограничения отчёта

1. **Не выполнялась сборка/запуск** ни upstream, ни fork: все выводы — статические (код + доки + git). Вывод «upstream не собирается под sm_70» основан на `cmake/NinferPlatform.cmake` (FATAL_ERROR вне 120a/121a) и отсутствии volta/sm_70 в upstream `src/` — это факт конфигурации, а не результат сборки.
2. **Upstream-замеры** (RTX 5090 / DGX Spark) цитируются только как характеристики контр-платформы; для V100 переносимы лишь механизмы с самокалибровкой (speculative cost model, grammar-компилер) — см. §8.2.
3. **Числа fork** (198.1 tok/s QUASAR TP2 85K, 322.2 tok/s TP4 @300W, 100.379 1Cat, 16 µs allreduce, 128 reduces + 1 logit all-gather) — из `docs/performance.md`, `docs/tp4.md`, `docs/maintainer/tp2-yarn-1m.md` fork; не перепроверялись прогонами.
4. **Оценки трудоспособности (S/M/L/XL)** — экспертные, по объёму кода и разрывам; не являются планом. Перед включением в спринт требуется уточнение по конкретным файлам.
5. **Исправления исходного задания** (зафиксированы лида): хэши `4ac73c47` (за `24ac73c47`) и `d6c26471` (за `d6c26f71`); `5820660d` отсутствует в upstream — для «после синхронизации» использован диапазон `d9dbe1ce..dc60e8e9` (869 коммитов); граница — 2026-08-30.

## Приложение B. Ключевые файлы-доказательства (индекс)

| # | Путь | Факт, который несёт |
|---|---|---|
| B1 | fork `src/artifact/reader.cpp` :283–710, :305–310, :521, :731 | v3-адаптер, quasar_id-детект, identity, `bool quasar_` |
| B2 | fork `src/targets/qwen3_6/impl/runtime/program_impl.h` :308, :1206–1232, :3266, :3337–3346; `program.h` :380, :457–458 | `adaptive_mtp`, streak-эвристика, `proposal_window`, пересборка графа |
| B3 | fork `src/ops/common/allreduce.cu`, `src/core/peer_copy.{h,cpp}`, `src/core/decode_graph.{h,cpp}` | UVA 3-фазный allreduce, peer-copy, 5 ограничений capture |
| B4 | fork `docs/maintainer/tp2-yarn-1m.md` :70–71, :145 | 10 KiB ≈ 16 µs; 128 reduces + 1 logit all-gather; KV 16 KiB/token + 0.5 KiB |
| B5 | fork `docs/maintainer/concurrent-inference-architecture.md` | C=2..8, non-goals, PP2 C=1 |
| B6 | fork `AGENTS.md` | продуктовый контракт (C≤8, без preemption; numerical policy; TP4/PP2/RAM-KV) |
| B7 | upstream `cmake/NinferPlatform.cmake` | только rtx5090(120a)/dgx_spark(121a); FATAL_ERROR |
| B8 | upstream `include/ninfer/kv_cache_format.h` | форматы/профили BF16/INT8-G64/FP8-G128/NVFP4-G16/k8v4 |
| B9 | upstream `src/ops/kv_cache/kernels/write/k8v4.cuh`, `src/ops/softmax_attention/kernels/causal/k8v4/grouped_mma.{cuh,inl}` (~:421–441) | D256 Hadamard; `nvfp4_dequant_f16x8` + `__fmaf_rn` — CUDA-core, без FP4-TC |
| B10 | upstream `src/models/common/speculative/` (controller 528/57, cost_model 235/99, calibration 123/34, cost_query 99; тест 533) | адаптивный контроллер, `kMaxSpeculativeDrafts=15`, state ≤160B |
| B11 | upstream `docs/maintainer/speculative-decoding.md` (149 строк) | тиры C/S, доверия, W_max=K+1, q/p-контракт, KV-gated graphs |
| B12 | upstream `src/text/grammar.{h,cpp}` (92/484) + `third_party/xgrammar/` (7e2973ee) + `08902f73` | grammar-фасад, xgrammar, интеграция (decode +158, draft +130, graphs +226) |
| B13 | upstream `src/distributed/communication/` (implementation.h, native/{backend.cpp, collective.cu 450, protocol.h, rdma.cpp 534}, nccl.cpp 316, selection.cpp) | Backend-абстракция; lane/rail RDMA (kMaxLanes=16, kMaxRails=2, kSmallBytes=8192); 2-rank Spark → Native |
| B14 | upstream `src/models/common/graph/suite.{h,cpp}` (100/241) + `kernel_patch.{h,cpp}` | DecodeGraphSuite (flat, per-route графы), DecodeGraphKernelPatch |
| B15 | upstream `src/models/qwen3_5/load/` (bindings.h, resources.cpp, text.cpp, mtp.cpp) | строгое binder-связывание; QUASAR v3 связуем |
| B16 | upstream `04350ba9` / `4cde7ad0` (2026-09-14) | удаление `src/targets/`, переход на `src/models/` |
