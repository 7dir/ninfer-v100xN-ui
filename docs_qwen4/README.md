# Карта входа — документация интеграции Qwen4-35B-A3B (2026-12-08)

Документация описывает **интеграцию поддержки модели Qwen4-35B-A3B**
(`Qwen4ExpForCausalLM`) в наш форк NInfer V100xN. Источники наработок — два внешних
форка, проанализированных отдельно:

```
DST  = /home/user/src/00_LLM/A_prod/DEV_ninfer/7dir__ninfer-v100xN-ui.git
       (ветка qwen4, база 6e454d33 = master = v0.3.1; сюда интегрируем)
SRC1 = /home/user/src/00_LLM/A_prod/DEV_ninfer/qwen4__suishixingkong__ninfer-v100xN.git
       (ветка master = 6e454d33 + 14 коммитов; ПРЯМОЕ продолжение нашего кода,
        та же структура src/targets → merge/cherry-pick возможен)
SRC2 = /home/user/src/00_LLM/A_prod/DEV_ninfer/qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git
       (ветка qwen4-35b-a3b-v100, tip e227fb0a7; БОЛЬШОЕ расхожденное дерево
        src/models/… → merge невозможен, переносим ТЕХНИКИ)
```

Стенд: 2× Tesla V100-SXM2 16 GB (sm_70, CUDA 12.8, NVLink v2 / PCIe x8x8 P2P),
основная конфигурация TP2. Продуктовая форма результата — `.ninfer`-артефакт.

## Структура docs_qwen4

```
docs_qwen4/
├── README.md, md-files-dev.md      ← индексы (этот файл + инвентаризация)
├── START/
│   ├── RALPH-LOOP.md               ← цикл агента (кодовое окно: старт/стоп, HUMAN-сборка)
│   ├── SPEC-qwen4.md               ← СВОДКА СТАТУСОВ + задачи T01…Txx [AGENT] + гейты G01…Gxx [HUMAN]
│   ├── ARCHITECTURE-qwen4.md       ← АРХИТЕКТУРА: как будет работать qwen4_exp в нашем дереве
│   └── BLOCKS-qwen4.md             ← реестр блоков A…N: файлы/задачи/гейты/статус + «симптом → блок»
├── HISTORY/
│   ├── CHANGELOG-qwen4.md          ← append-only: коммиты, решения D-xx, errata E-xx
│   ├── JOURNAL-qwen4.md            ← датированный журнал процесса (анализ 2026-12-08, решения)
│   └── BLOCKED.md                  ← реестр блокеров B01…
├── REFERENCE-FORK/
│   ├── SUISHIXINGKONG-QWEN4.md     ← разбор SRC1: 14 коммитов, компоненты, провенанс, VRAM-бюджет
│   ├── KINOYU-QWEN4.md             ← разбор SRC2: qwen4_exp, n-gram, expert streaming, V100-наработки
│   └── ADOPT-DECISIONS.md          ← матрица решений: техника | у SRC1 | у SRC2 | решение (adopt/adapt/skip)
├── DEEP-DIVES/
│   ├── BASELINE-OUR-REPO.md        ← наша база: family runtime, 35B-A3B, ops, конвертеры
│   ├── qwen4-model.md              ← геометрия и математика Qwen4-35B-A3B
│   ├── qwen4-expert-streaming.md   ← experts с диска (two-bit bank, read pool, cache, misses)
│   ├── qwen4-sparse-attention.md   ← QSA indexer + sparse attention в 10 слоях
│   ├── qwen4-ple-ngram.md          ← PLE: n-gram таблица (hash, форматы, prefetch)
│   ├── qwen4-dflash2-v100.md       ← DFlash2 drafter на V100 sm_70 TP2
│   └── qwen4-memory-v100x2.md      ← VRAM-бюджет на 2×16GB: что резидентно, что на диске
└── project_example/                ← форматный шаблон (sm70); не часть набора, удалить после G05
```

## Краткая сводка решения (2026-12-08)

- **Каркас** = слияние **SRC1** (`suishixingkong`, 13 qwen4-коммитов, без Bonsai-`554eb556`):
  та же `src/targets`-структура, 8 новых ops, Q2G64-банк, конвертер — прямо продолжение нашей ветки.
- **Техники** = адаптация **SRC2** (`kinoyu`, чужой каркас `src/models` — не мержится): Q5_1 ngram
  (14.30 ГиБ), prefetch/hot-row, WMMA indexer, router sort+loop, DFlash2 RadixArk (335.6 tok/s ≈ 3×),
  1M-рецепт (INT8 KV + 10.24 GiB pinned host), sm_70 tier.
- **TP2** = наша работа (SRC1-шов + SRC2-идеи): Q2-банк резидентен 128/ранк (4.33 GiB),
  HC/allreduce-карта, шардированный indexer — см. `START/ARCHITECTURE-qwen4.md` §4/§7.
- **Слои**: L0 слияние → G01 сборка/регрессия → L1 oracle/golden 1×V100 → G02 → L2 TP2 → G03
  (пре-гейт: `nvidia-smi topo -m`, Q3) → L3 техники SRC2 → G04 → L4 квалификация (262144, INT8-KV,
  MTP5) + доки → G05. 22 задачи + 6 гейтов — `START/SPEC-qwen4.md`.
- **Открытые вопросы** (HISTORY/BLOCKED.md): Q2 чекпоинт+таблица (блокирует T03), Q3 топология
  (пре-G03), Q5 пакет DFlash2 RadixArk (блокирует T18), Q6 per-layer QSA-расписание (ловит T03).

## Файлы истины (START)

| Файл | Для чего смотреть |
|---|---|
| `START/RALPH-LOOP.md` | **СТАРТ СЮДА**: скопировать «Промпт для нового окна» в новое окно агента; протокол `старт`/`стоп`; сборка — только HUMAN (`build-v100/`) |
| `START/SPEC-qwen4.md` | **Список задач**: сводка статусов (Txx, Gxx) + каждая задача с проверкой; порядок слоёв |
| `START/ARCHITECTURE-qwen4.md` | **АРХИТЕКТУРА**: как qwen4_exp работает в family runtime, диаграммы, компоненты по блокам, §7 — фактические семейные диффы, §8 — как добавить фичу/баг, §9 — провенанс (что откуда) |
| `START/BLOCKS-qwen4.md` | **Реестр блоков**: файлы/задачи/гейты/статус/эффект + таблица «симптом → блок» для отладки |

## Референсы (REFERENCE-FORK)

| Файл | Статус |
|---|---|
| `REFERENCE-FORK/SUISHIXINGKONG-QWEN4.md` | SRC1: полный разбор 14 коммитов, геометрия модели, компоненты, что готово/не готово, VRAM-бюджет |
| `REFERENCE-FORK/KINOYU-QWEN4.md` | SRC2: инвентарь qwen4_exp (132 коммита), n-gram форматы (UD-Q5_K_XL/Q5_1), expert streaming, Volta/su_70-наработки, карта переноса |
| `REFERENCE-FORK/ADOPT-DECISIONS.md` | **Ключевой документ стратегии**: по каждой технике — adopt (дословно)/adapt (адаптация)/skip (не переносить) + почему; без дублирования, лучшие техники каждого |

## Быстрые действия

- **Новое окно агента** → скопировать `START/RALPH-LOOP.md` (блок «Промпт для нового окна»).
- **Статус «что ещё не сделано»** → `START/SPEC-qwen4.md` (сводка статусов).
- **Почему именно так** → `REFERENCE-FORK/ADOPT-DECISIONS.md` + `ARCHITECTURE-qwen4.md` §провенанс.
- **Сборка** — только HUMAN, `build-v100/`, CUDA 12.8 sm_70 (см. `START/RALPH-LOOP.md`); агент не собирает.
- **Коммиты** — только по явному запросу пользователя (AGENTS.md).