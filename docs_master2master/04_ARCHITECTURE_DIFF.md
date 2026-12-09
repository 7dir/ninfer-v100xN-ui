# 04 · Архитектурный diff: fork V100xN vs upstream NInfer (сводный раскол)

> **Позиция в наборе.** Документ отвечает на вопрос 1 задачи (см. `01_TASK.md`): в чём
> архитектурно различаются fork и upstream и можно ли «догнать» upstream. Ниже — сводный
> мета-блок сравнения и общий архитектурный раскол (§0). Детальный разбор по семи
> подсистемам — в `05_FEATURE_REVIEW.md`; вердикты — в `06_DECISIONS.md`.
>
> **Происхождение.** Анализ выполнен субагентом по git-первичным данным обеих копий
> (`git log/show/grep`, чтение исходников только для чтения — ни один исходный файл не
> изменялся). Два хеша исходного задания исправлены: `24ac73c47` → `4ac73c47`,
> `d6c26f71` → `d6c26471`. Граница синхронизации — `d9dbe1ce` (2026-08-30), дельта —
> 869 коммитов, сторона fork — 130 коммитов после `93cdc264`.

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

