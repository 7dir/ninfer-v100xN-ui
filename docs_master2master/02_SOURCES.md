# 02 · ИСТОЧНИКИ И ТОЧКИ СРАВНЕНИЯ

Все пути — относительно каталога `DEV_ninfer/` (родителя обоих клонов).

## 1. Репозитории

| Источник | Путь | Ветка | Точка анализа | Примечание |
|---|---|---|---|---|
| Форк (продукт пользователя) | `7dir__ninfer-v100xN-ui.git` | `master2master` | `0f5a0e26` | «ninfer-v100xN», релиз v0.3.1 |
| Upstream (основной автор) | `Neroued__ninfer.git` | `master` | `dc60e8e9` | github.com/Neroued/ninfer, 1815 коммитов истории |
| Наследие llama.cpp | `7dir__ninfer-v100xN-ui.git/docs_llama.cpp/` | — | полный набор | документация V100 sm_70-порта llama.cpp; эталон стиля и источник техник |

Клоны рядом, полные (upstream — не shallow, история от первого scaffolding-коммита
`c7619424`).

## 2. Топология слияния

```text
upstream master:
  ... 93cdc264 (2026-08-28, merge-base) ... d9dbe1ce (2026-08-30) ... dc60e8e9 (tip)
                                                     ▲
                                     форк синхронизирован здесь
                                             (PR#15, 2026-08-31)
fork master2master:
  ... 93cdc264 ... [130 коммитов форка] ... 75d94eab (merge PR#15) ... 0f5a0e26 (tip)
```

- **merge-base** = `93cdc264` (2026-08-28) — последняя общая точка, через которую
  идёт вся история.
- **Точка последней синхронизации форка с upstream** — PR#15
  (`75d94eab`, «Merge upstream Neroued/ninfer master into ninfer-3090»,
  коммит 2026-08-31; upstream-родитель в линейке форка — `5820660d`,
  committed 2026-08-29).
  ВАЖНО: `5820660d` отсутствует в истории upstream — форк слил параллельную
  (patched) линейку с другим набором хэшей. Поэтому граница дельты в координатах
  upstream определяется по дате: последний коммит master с committed date
  2026-08-30 = **`d9dbe1ce`**.
- **Дельта, которой нет в форке:** `d9dbe1ce..dc60e8e9` = **869 коммитов**
  (2026-08-31 … 2026-12-09).
- **АHEAD форка** (того, чего нет в upstream master по хэшам): 130 коммитов
  `93cdc264..0f5a0e26` — V100/QUASAR/TP2/TP4/RAM-KV/WSL2/GUI-TUI линия.
  Часть этой работы тематически пересекается с более поздним upstream
  (например, v3-контейнер, DFlash2), поэтому классификация ведётся
  по подсистемам, а не по хэшам.

### Ветки upstream — все слиты

`dev`, `feat/qwen4`, `feat/qwen4-27b-ops`, `feat/video-delta-attention`,
`refactor/multi-gpu-engine` — каждая даёт `git log master..<branch>` = 0
(на момент `dc60e8e9`). Отдельного анализа веток не требуется.

## 3. Железо и целевые модели (контракт форка, AGENTS.md)

| Параметр | Значение |
|---|---|
| Основная конфигурация | 2 × Tesla V100-SXM2 16 GB, `sm_70`, NVLink v2 SlimSAS x8x8, TP2, CUDA 12.8 |
| Отдельный 4-картый узел | 4 × V100-SXM2 NVLink (TP4), лимиты 220 W/1200 MHz и 300 W на разных узлах |
| CPU/ОЗУ | AMD 1920x, 32 GB |
| Эксперименты | TP4 (4×V100), PP2, RAM-KV, WSL2 без P2P, Vision (CPU/GPU), ESP |

Модели, стабильные в NVLink P2P тензорном режиме (интересующие пользователя):

| Идентичность | Формат весов | Замечание |
|---|---|---|
| `qwen3.8-27b/quasar-nvfp4` | NVFP4 (QUASAR v3-контейнер, W8 codebook) | **основная, эталон**: 198.105/198.097 tok/s @85K, MTP4, INT8 G64 KV, CUDA Graphs (кампания 2026-10-19) |
| `qwen3.8-27b/groupwise-int` | groupwise INT8 | |
| `qwen3.8-27b/nvfp4` | NVFP4 official v3 | |
| `qwen3.8-27b/fp8` | native block-128 FP8 | |
| `qwen3.8-27b/gguf-q4-k-m` | GGUF Q4_K_M (LM Studio) | контрольная Q4_K_M линия, DFlash2 |
| `qwen3.6-27b/{groupwise-int,nvfp4}` | INT8/NVFP4 | |
| `qwen3.6-35b-a3b/groupwise-int` | INT8 MoE | text-only DFlash |

Эталонные измерения (форк, docs/performance.md, docs/tp4.md):
TP2 QUASAR MTP4 @ 85K/180K — **198.101 tok/s в среднем** (2026-10-19);
TP4 QUASAR MTP4 @ 85K — **322.178 tok/s** (300 W узел) / 283.242 (220 W узел);
контроль llama.cpp/LM Studio Q4_K_M @85K — 50.68 tok/s (docs/llama-comparison.md).

## 4. Ключевые документы форка (использованы при анализе)

| Документ | Роль |
|---|---|
| `AGENTS.md` | продуктовый контракт: SM70 TP2, QUASAR, ограничения (CPU <85%, без коммитов без запроса) |
| `docs/README.md` | карта документации |
| `docs/performance.md` | методика и результаты (TP2/TP4 кампании) |
| `docs/tp4.md` | TP4-кампании и 1Cat-контроли |
| `docs/llama-comparison.md` | исторические замеры против llama.cpp/LM Studio |
| `docs/v100-decode-survey.md` | обзор 47+ внешних V100-проектов (llama.cpp-форки, HOOLIGAN, voltattn, 1Cat-vLLM, …) |
| `docs/v100-implementation.md` | текущее состояние V100-ядер (CUTLASS, QPN, split-KV, NVFP4 A4 не поддерживается) |
| `docs/maintainer/*.md` | контрактные ссылки: artifact-container (v2 + v3), tensor-formats, storage-layouts, paged-kv-cache, concurrent-inference-architecture, tp2-yarn-1m, op-development |

## 5. Ключевые документы upstream (использованы при анализе)

`README.md`, `docs/weight-conversion.md` (v3-конвертация), `docs/serving.md`,
`docs/performance.md` (RTX 5090/Spark кампании), `docs/startup-configuration.md`,
`dashboard/`, `ninfer.example.toml`, `src/models/{qwen3_5,qwen4,glm5next,inkling2}`,
`src/distributed/`, `docs/designs/`.

## 6. docs_llama.cpp — структура (для [07](07_LLAMA_CPP_APPLICABILITY.md))

`00_INDEX.md` (роутер, 429 строк) + 13 нумерованных документов
(`01_overview.md` … `13_sm70_integration.md`) + папки:
`migrate_to_v1.1.1/` (readme, 00_PLAN, 10_FILE_MAP, 11_HOOKS, 98_NEW_WINDOW_PROMPT,
99_CHECKLIST_ROLLBACK) и `sm70/` (START, DEEP-DIVES, HISTORY, REFERENCE-FORK, ARCHIVE).
Сюда переносится и ФОРМАТ (роутер → план → карта файлов → чек-листы → журнал),
и ВЕЩЕСТВО (техники sm_70-порта).
