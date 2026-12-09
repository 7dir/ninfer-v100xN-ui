# JOURNAL · Журнал работы (docs_master2master)

## Заход 1 — 2026-12-09 (подготовка, топология)

- Постановка задачи зафиксирована (`01_TASK.md`): 4 вопроса, ограничения
  (docs-only, без коммитов, без чужих метрик), критерии готовности.
- Установлена git-топология (`02_SOURCES.md`):
  - merge-base `93cdc264` (2026-08-28); fork 130 коммитов впереди после него;
  - PR#15 форка = `75d94eab` (родители `ef6ecc3c` + `5820660d`);
  - **`5820660d` отсутствует в истории upstream** (patched/параллельная линейка) —
    сравнение ведётся по подсистемам/предметам/датам, не по хэшами;
  - граница синхронизации — последний upstream-коммит до расхождения, `d9dbe1ce`
    (2026-08-30); **дельта = `d9dbe1ce..dc60e8e9` = 869 коммитов**;
  - анализ на upstream `dc60e8e9` (2026-12-07/08), fork `0f5a0e26`.
- Созданы `01_TASK.md`, `02_SOURCES.md`; зафиксировано железо и каталог моделей.

## Заход 2 — 2026-12-09 (pass A: карта upstream)

- Субагент `upstream-map`: полная классификация 869 коммитов дельты.
- Итог (`tmp_A_upstream_classification.md` → `03_UPSTREAM_MAP.md`, 316 строк + шапка
  происхождения):
  - **H=137 (15.8%)** — Spark/GB10; **R=57 (6.6%)** — RTX 5090 sm_120a (TMA/W4A4);
    **M=160 (18.4%)** — модели (qwen4/qsa/ple 76, glm5next 36, dflash2+qwen-base 23,
    qwen3_5/gdn 13, inkling2 5, qwen3.8 2, mtp 2, other 3); **P=305 (35.1%)** —
    платформенные кластеры C01–C15; **F=210 (24.2%)** — fix 94/docs 66/test 24/
    build-chore 19/bench 7; X=0. Сумма = 869 ✓.
  - **194 цитируемых хеша верифицировано** `git cat-file` (3 исключения — граничные
    `d9dbe1ce`, `0f5a0e26` и `89e297e1` — осознаны).
  - Главный вердикт: upstream **Blackwell-only** (`cmake/NinferPlatform.cmake`:
    FATAL_ERROR при `NINFER_TARGET` ≠ rtx5090/dgx_spark; ноль volta/sm_70/v100/nvlink
    в дереве и в 869 субъектах).
  - Доказательства, что TP2-потока дельты = Spark MoE (8 хешей от 2026-10-28) — §4.
- **Исправление задания:** два хеша исходного списка были опечатками:
  `24ac73c47` → **`4ac73c47`** (feat(kv-cache): add nvfp4 and k8v4 modes, 2026-09-01,
  85 файлов), `d6c26f71` → **`d6c26471`** (feat(distributed): enable automatic native
  communication, 2026-11-08). Остальные 37 хеша списка подтверждены.

## Заход 3 — 2026-12-09 (pass B: наследие llama.cpp)

- Субагент `llama-appl`: применимость техник `docs_llama.cpp/` к ninfer-v100xN.
- Итог (`tmp_C_llama_applicability.md` → `07_LLAMA_CPP_APPLICABILITY.md`, 581 строка +
  шапка): 10 техник **уже в ninfer** (вкл. TC-декод QPN — направление переноса
  ninfer → llama.cpp), 8 применимых с приоритетами (step profiler HIGH; детерминизм
  A/B; TP2 AR microbench; GEMM-zeroed prefill-limit; device-side seqlens; B01-чеклист),
  список «не трогать»; **числа никогда не переносятся**.

## Заход 4 — 2026-12-09 (pass C: попарный diff подсистем)

- Субагент `subsystem-diff`: 7 подсистем по блокам (a) fork / (b) upstream /
  (c) дельта с 2026-08-30 / (d) вердикт + труд/риск.
- Итог (`tmp_B_subsystem_diff.md`, 427 строк; §0–§8 + приложения):
  - **Artifact:** v3 + QUASAR load — уже в fork (512/512); upstream-ридер не нужен;
    host-backing `fddba033` — порт M/M; nvfp4 expert banks `7c4c5e3e` — defer (MoE).
  - **Speculative:** fork = фиксированная геометрия + streak-эвристика; upstream =
    ~1000-строчный model-agnostic controller + width-graphs → порт M–L/риск M.
  - **Constrained decoding:** xgrammar + `src/text/grammar.{h,cpp}` (92/484 строк) —
    почти as-is; интеграция по `08902f73`; **M–L/M; приоритет №1**.
  - **KV:** fork INT8 G64 ≈ upstream `int8` (16 KiB/tok); **k8v4** (12 KiB/tok, −25%)
    — референсный путь на CUDA-ядрах (`nvfp4_dequant_f16x8` + FP32 FMA,
    `grouped_mma.{cuh,inl}`) **исполним на sm_70, FP4-тензорные ядра не нужны**;
    полный nvfp4 K4V4 (−50%) — позже, риск выше; `kv_cache_format.h` — as-is (S).
  - **TP2/distributed:** upstream `src/distributed` = Spark lane/rail RDMA,
    NVLink-v2-бэкенда нет → не применимо; fork-UVA лучше по малым сообщениям
    (10 KiB allreduce ≈ 16 µs); 0 ядер для переноса; per-collective routing — S-идея.
  - **CUDA graphs:** `DecodeGraphSuite` целиком — не применимо (привязка к models/+
    RDMA-группам); `DecodeGraphKernelPatch` (`da2c3929`) — порт L/риск M,
    исследовательский.
  - **Concurrency:** water-filling + packed ragged + preemption — XL/high, против
    контракта C≤8 (AGENTS.md non-goals); capacity planning `049d5fb4` + дешёвый
    admission/reclaim `1fcc6dc5` — M; продуктовое ограничение, не аппаратное.
- Очередь портов (tmp_B §8.1, совпадает с tmp_A §5): constrained decoding →
  adaptive speculative controller → k8v4 KV → host-backing → DecodeGraphKernelPatch.

## Заход 5 — 2026-12-09 (интеграция — завершение серии)

- `03_UPSTREAM_MAP.md` — из pass A (+ шапка происхождения: 194 хеша, Blackwell-only).
- `07_LLAMA_CPP_APPLICABILITY.md` — из pass B (+ шапка: 1Cat-vLLM cross-verification,
  направление переносов, дисклеймер о непереносимости чисел).
- `04_ARCHITECTURE_DIFF.md` — §0 tmp_B (общий раскол, catch-up-merge = нет).
- `05_FEATURE_REVIEW.md` — §1–§8 tmp_B (7 подсистем + очередь портов).
- `06_DECISIONS.md` — **синтез**: прямые ответы на 4 вопроса, матрица
  adopt/defer/reject/keep, очередь 1–7 с трудом/риском/приёмкой, якоря.
- `00_INDEX.md` — роутер (по образцу `docs_llama.cpp/00_INDEX.md`): промпт, состояние,
  порядок чтения, оглавление «задача → документ» (4 таблицы), план, правила AGENTS.md.
- `readme.md` — обложка; `98_NEW_WINDOW_PROMPT.md` — вердикты заменены на итоговые.
- `01_TASK.md` — критерии готовности: все [x].
- Рабочие файлы `tmp_A/tmp_B/tmp_C` сохраняются как источники-артефакты (ссылаются
  00_INDEX «Быстрая карта» и шапки происхождения 03/05/07); в активные авторитеты не
  входят (doc-lifecycle: параллельных final/v2 нет — tmp_ помечены «рабочие отчёты»).

## Решения по спорным точкам

- **Граница дельты** — по дате (2026-08-30, `d9dbe1ce`), не по merge-base:
  форк-PR#15 слил патч-линию, хэши которой нет в upstream; merge-base-дельта
  содержала бы уже присутствующее в форке.
- **Вердикт «нет фундаментальных различий»** — подтверждён двусторонне:
  (а) cmake-запрет + ноль sm_70-строк в дельте; (б) все 8 TP2-коммитов = Spark MoE;
  (в) ядро дельты (H+R = 82%) аппаратно-специфично; (г) fork 130 коммитов впереди
  по продуктовым фичам, которых в upstream нет.
- **Модели** — каталог эталонных NVLink-P2P не меняется: upstream не добавил ни одной
  sm_70-модели; qwen4/glm5next/inkling2 у пользователя отсутствуют — «не применимо».
- **Чужие метрики** — ни одно число upstream (5090/Spark) или 1Cat/llama.cpp не
  введено как своё; только якоря fork (198.1 / 167.5–168.1 / 283.2→322.2 / 100.379 /
  512/512).

## Ограничения (статусные)

- Новые измерения не проводились (GPU не трогали); все цифры — уже задокументированные
  результаты форка (`docs/performance.md`, `docs/tp4.md`, `docs/performance-v100.md`).
- Оценки труда/риска портов — экспертные (по объёму кода и связям), не замеренные.
- Порт k8v4: референсный путь исполним на sm_70 (CUDA-ядра), но tiled-MMA nvfp4-вариант
  к sm_70 неприменим; квалификация 512/512 + perplexity обязательна перед приёмкой.
