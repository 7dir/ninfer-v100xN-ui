# md-files-dev.md — инвентарь .md документов docs_qwen4/

> Справочник: где что лежит и зачем. Статус: 2026-12-08. `project_example/` — шаблон формата
> (sm70), не часть набора; здесь не инвентаризуется.

## START/ — точка входа агента и человека

| Файл | Роль | Частота чтения |
|---|---|---|
| `START/SPEC-qwen4.md` | **файл истины по задачам**: сводка статусов, G00–G05 (HUMAN), T01–T22 (AGENT) по слоям L0–L4, `проверка:` у каждой | каждый запуск |
| `START/ARCHITECTURE-qwen4.md` | **файл истины по устройству**: целевое дерево, mermaid (family/TP2/decode-поток), окружение, §7 — 8 фактических семейных диффов, §9 — provenance | при задачах L0/L2 |
| `START/BLOCKS-qwen4.md` | быстрая справка: L0–L4 (файлы/задачи/гейт/статус/эффект) + симптом→блок | при отладке |
| `START/RALPH-LOOP.md` | **промпт для нового окна** (копировать целиком) + жёсткие запреты + что писать в сессии + сборка/запуск (HUMAN) | при каждом запуске агента |

## REFERENCE-FORK/ — разбор форков и решения

| Файл | Роль |
|---|---|
| `REFERENCE-FORK/ADOPT-DECISIONS.md` | **матрица решений**: 19 строк adopt/adapt/skip (один выбор на технику) + 5 разрешённых противоречий + 5 правил применения |
| `REFERENCE-FORK/SUISHIXINGKONG-QWEN4.md` | SRC1: 14 коммитов (13 qwen4), 7 ops, geometry, expert_stream, VRAM, ready-to-merge, риски, провенанс (upstream-порт) |
| `REFERENCE-FORK/KINOYU-QWEN4.md` | SRC2: техник-донор (src/models — не мержится); ngram Q5_1/prefetch/hot-row, expert residency, WMMA indexer, router sort, DFlash2 3×, 1M-рецепт, sm70 tier; Приложение A — errata hash |

## DEEP-DIVES/ — разборы тем

| Файл | Роль | Статус |
|---|---|---|
| `DEEP-DIVES/BASELINE-OUR-REPO.md` | наша база: family runtime qwen3_6, 27b/35b-a3b, ops (closed sparse_moe), MTP/DFlash, expert_storage, VRAM TP1/TP2, identity `.ninfer` v2, AGENTS.md-правила | готово |
| `DEEP-DIVES/qwen4-model.md` | геометрия: параметры, HC/PLE/QSA-математика, oracle-узлы (T04), family-распределение, TP2-срез весов | готово |
| `DEEP-DIVES/qwen4-memory-v100x2.md` | VRAM/RAM-бюджеты: TP2/ранк 7.5–8.5 GiB @262K INT8-KV, TP1 golden, host RAM, VRAM-гейты | готово |
| `DEEP-DIVES/qwen4-expert-streaming.md` | Q2G64-банк, residency-матрица TP1/TP2, SRC1 expert_stream vs SRC2 doorbell/CPU-share/hybrid, план T07/T19 | готово |
| `DEEP-DIVES/qwen4-sparse-attention.md` | QSA-математика, SRC1 ops, SRC2 WMMA/kSelectSlice/FlashDecoding, TP2-план, 1M-профиль | готово |
| `DEEP-DIVES/qwen4-ple-ngram.md` | PLE-математика, FNV-1a hash-spec, формат-матрица таблицы (Q5_1 14.30 ГиБ = 15 360 344 064 B), prefetch/hot-row, TP2-план | готово |
| `DEEP-DIVES/qwen4-dflash2-v100.md` | RadixArk-драфтер: архитектура, почему 3×, наша DFlash2-инфра, план T18, MTP-vs-DFlash2 матрица | готово |

## HISTORY/ — история

| Файл | Роль |
|---|---|
| `HISTORY/JOURNAL-qwen4.md` | датированный журнал (append-only, новое сверху): 2026-12-08 запуск анализа → вечер: документальный набор завершён |
| `HISTORY/CHANGELOG-qwen4.md` | решения D-01…D-08, errata E-01/E-02, Q-мост, провенанс-таблица (компонент→hash), таблица коммитов (пока пуста — R3) |
| `HISTORY/BLOCKED.md` | реестр блокеров + открытые вопросы: Q1 CLOSED, Q2 OPEN (чекпоинт), Q3 OPEN (топология), Q4 CLOSED, Q5 OPEN (пакет DFlash2), Q6 OPEN (QSA-расписание) |

## Корень

| Файл | Роль |
|---|---|
| `README.md` | карта набора: кто для чего, порядок чтения, статус, сводка решения D-01 |

## Правило жизненного цикла (AGENTS.md)

- Активные авторитеты репо (`docs/maintainer/*`) обновляются **только после G05** (T22):
  `docs/maintainer/qwen4-35b-a3b-model.md` + `-artifact.md` + README `--help`.
- `docs_qwen4/` — временный план; при стабилизации интегрируется в активные доки,
  параллельных `v2/new-design` не создавать; завершенные планы — удаляются (не архивируются).
- `project_example/` — форматный шаблон (sm70); после G05 удалить вместе с `docs_qwen4/`.