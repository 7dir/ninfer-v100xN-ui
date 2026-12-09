# BLOCKS-qwen4.md — реестр блоков интеграции Qwen4-35B-A3B (быстрая справка)

> **Файл истины: «что в каком блоке».** Одна строка на блок: файлы, задачи, гейт, статус, эффект.
> Детали — [ARCHITECTURE-qwen4.md](ARCHITECTURE-qwen4.md) · задачи — [SPEC-qwen4.md](SPEC-qwen4.md) ·
> решения — [ADOPT-DECISIONS.md](../REFERENCE-FORK/ADOPT-DECISIONS.md) ·
> история — [CHANGELOG-qwen4.md](../HISTORY/CHANGELOG-qwen4.md). Статус на 2026-12-08: **код не начат**.

## 1. Блоки

| Блок | Назначение | Файлы (ключевые) | Задачи | Гейт | Статус | Эффект (референс) |
|---|---|---|---|---|---|---|
| **L0** | Слияние SRC1: 13 qwen4-коммитов → таргет `qwen4_exp` + 7 ops + sm_70 tier + семейные диффы | `src/targets/qwen4_exp/*`, `src/ops/{hyper_connection,ple_inject,ngram_rows,qsa_indexer,sparse_attention,kv_stream,moe_route,moe_experts}`, `src/core/expert_stream`, `src/targets/qwen3_6` (HC-изолация) | T01, T02 | **G01 ⏳** (регрессия 27b/35b-a3b) | план | каркас: «связан, но никогда не запущен» (SRC1) → после G01: собрана база |
| **L1** | Первый запуск 1×V100: конвертер + oracles + golden (TP1, text-only) | `tools/convert/qwen4_exp/*` (конвертер, `ngram.py`), `tests/ops/*` (8 oracles), `tests/targets/qwen4_exp/*` | T03, T04, T05 | **G02 ⏳** (golden + logit-parity) | план | single-GPU baseline; VRAM @32K: dense 3.26 GiB + пул free/2 (~60% резидентности) |
| **L2** | TP2 (основная работа): план/веса per-rank, Q2-банк резидентен 4.33 GiB/ранк, HC/PLE/indexer/KV/MTP по ранкам, allreduce | `src/targets/qwen3_6/impl/{planner,allreduce.h,*.cu}` (TP2-листья по образцу 27b), `src/core/expert_stream` (TP1-путь остаётся) | T06–T13 | **G03 ⏳** (пре-гейт `nvidia-smi topo -m` = Q3; parity с TP1-golden) | план | 7.5–8.5 GiB/ранк @262K ctx; ни один форк не дал готового TP2 |
| **L3** | Техники SRC2 (adapt, каждая с замером): Q5_1 ngram, prefetch/hot-row, MoE-роут, WMMA-индексер, **DFlash2-драфтер**, 1M-рецепт, sm_70-приёмы | `src/ops/ngram/table*` (+q5_1), draft-план qwen3_6 (prefetch), `sparse_moe`-ядра, `qsa_indexer` (WMMA), `src/ops` (ring-lane), `tools/convert/qwen4_exp` (attach DFlash2) | T14–T20 | **G04 ⏳** (per-task: сборка + oracle + замер до/после) | план | Q5_1: 40.96 ГБ→14.30 ГиB; WMMA ≈8× prefill-индекса; DFlash2 ≈3× (SRC2: 113→330 tok/s) |
| **L4** | Квалификация + документация: 262K/INT8-G64/MTP5(+DFlash2), модель/артефакт-доки, identity в --help | `docs/maintainer/qwen4-35b-a3b-{model,artifact}.md`, README | T21, T22 | **G05 ⏳** (финал) | план | committed tok/s на 85K ctx (методика AGENTS.md) |

## 2. Симптом → блок (для отладки и фиксов)

| Если… | Смотреть блок | Первое, что проверить |
|---|---|---|
| после слияния падают C++-тесты 27b/35b-a3b | **L0** | семейные диффы: `post_mixer`+`const void* model`, `GatedNormGate` (default Silu!), новые поля `DecoderStateSpec`/`PagedKVCacheLayout` (indexer_pooled/tail, ple_history, mtp_indexer_*); `if constexpr (Variant::hyper_connected)` не просочился в одноместные варианты |
| конвертер падает на EXPECTED_* | **L1** | Q2 (чекпоинт/таблица на месте?), Q6 (per-layer расписание QSA против чекпоинта), payload 12 781 410 720 B, 32760 объектов |
| golden-токены 1×V100 расходятся с референсом | **L1** | T04-oracles: сначала `moe_experts` Q2-декод (точный) и `qsa_indexer` (FP32), потом HC/PLE; page-cache PLE-таблицы (40.96 ГБ на 32 ГБ RAM) |
| TP2 краш при plan_load | **L2** | T06: `device_count=2, tp=2, pp=1, max_concurrency=1`; single-device отказы сняты только для qwen4_exp (27b/35b-a3b не тронуты) |
| TP2: логиты/токены ≠ TP1-golden | **L2** | allreduce-точки (T13): HC-миксер, QSA-attention, PLE-проекция, MTP-миксер; per-rank expert-срез (T07): 128/ранк, глобальные индексы |
| TP2: prefill медленный | **L2/L3** | T10: gather выбранного KV (1 МиБ/слой) — NVLink (Q3) vs PCIe-P2P; T17: WMMA-индексер ещё не перенесён (FP32-путь ≈15.7 TFLOPS — норма до T17) |
| decode медленный (85K ctx) | **L3** | T16 (MoE-роут: 7.8 vs 11.9 µs гипотеза), T15 (ngram-prefetch), T18 (DFlash2 не подключён → только MTP5: ~113 tok/s ожидаем как baseline) |
| accept-rate низкий при длинном ctx | **L3** | T18: DFlash2 (S=2048 окно, K=7) — при 1M ctx DFlash2 слабее MTP (профиль по длине, §6 д.д.) |
| VRAM > 16 GiB/ранк | **L2** | Q2-банк: 128×41×884 736 B = 4.33 GiB должен быть резидентен (не стриминг!); KV-бюджет: INT8-G64; индексер 1.28 KiB/токен |
| таблица ngram «съела» RAM / page-in-джиттер | **L3** | T14: Q5_1 (14.30 ГиБ) вместо BF16 (40.96 ГБ); fadvise(DONTNEED); hot-row профиль T15 |

## 3. Порядок слоёв (как интегрируется; для rollback — обратный)

```
Layer 0: слияние SRC1 (13 коммитов, без 554eb556)          → G01 ⏳ (регрессия)
Layer 1: конвертер + oracles + golden 1×V100 (TP1)         → G02 ⏳
Layer 2: TP2 (план/веса/банк/HC/PLE/indexer/KV/MTP/AR)     → G03 ⏳ (пре-гейт Q3: nvidia-smi topo)
Layer 3: техники SRC2 (Q5_1, prefetch, MoE, WMMA, DFlash2, 1M, sm70) → G04 ⏳ (per-task)
Layer 4: квалификация 262K + документация                  → G05 ⏳ (финал)
```

Правила: слои не перемешиваются (L3 не до L2-гейта — иначе TP2-баг переплетётся с
перформанс-шумом); каждая L3-задача — отдельный замер, нулевой эффект → `[~]`
(путь не живёт «на потом»). Q3 (`nvidia-smi topo -m`) — до G03, влияет на T10.