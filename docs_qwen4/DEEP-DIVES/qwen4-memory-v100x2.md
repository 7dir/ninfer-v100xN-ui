# qwen4-memory-v100x2.md — VRAM/RAM-бюджет Qwen4-35B-A3B на 2×V100-SXM2 16 GB

> **Файл истины: «сколько влезает» (для G01–G03 VRAM-гейтов и T19 1M-рецепта).**
> Задачи — [../START/SPEC-qwen4.md](../START/SPEC-qwen4.md) ·
> expert-банки — [qwen4-expert-streaming.md](qwen4-expert-streaming.md) ·
> KV/QSA — [qwen4-sparse-attention.md](qwen4-sparse-attention.md) ·
> ngram-таблица — [qwen4-ple-ngram.md](qwen4-ple-ngram.md).
> Все цифры — оценки по подтверждённой геометрии (qwen4-model.md); проверка = VRAM-замер в гейтах.

## 1. Конфигурации

| Конфигурация | Назначение | Статус |
|---|---|---|
| **TP2** (2×16 GB) | основной (D-01/L2): capacity 262144, C=1 | цель G03 |
| **TP1** (1×16 GB) | golden-прогон L1 (T05/G02): capacity ≤ 32K (пул free/2) | цель G02 |
| **TP2 + 1M-рецепт** | experimental (T19): INT8 KV + host-RAM KV + sliced indexer | G04 |
| TP2 Q8_0-DFlash2 | опция VRAM (T18): −251 МБ drafter'а | G04 |

## 2. TP2 /ранк — целевой бюджет (D-03)

| Компонент | Размер | Основание |
|---|---|---|
| dense (embed/proj/norms/HC low-rank, split) | ~1.7–2.0 GiB | 40 слоёв: QSA ~20M params + GDN ~29M/слой; embed+head 508M×2 (split); HC low-rank 336 MiB (split) → ~1.7–2.0/ранк (точная = T03-отчёт) |
| **Q2-банк (резидентный!)** | **4.33 GiB** | 128 экспертов/ранк × 41 слой × 884 736 B (Q2G64_F16S) — D-03, T07 |
| KV 10 QSA-слоёв: 1 KV head/ранк × 256 hd | 262144 ctx: **1.34 GiB BF16** / **~0.7 GiB INT8-G64** | (10 × 1 × 512 B) × ctx; INT8-G64 (release) |
| QSA-индексер (поул-планы, FP32) | 1.28 KiB/токен/ранк → **320 MiB** @262K | halved FP16 pooled (T17) → 160 MiB |
| GDN state (FP32, 30 слоёв) | ~30 MiB/ранк | S = Σ k vᵀ, 128×128/голову × 16 v-head/ранк × 4B × 30 слоёв = ~1 MiB/слой |
| PLE history + MTP state | ~0.1 MiB/ранк | 8 head/ранк × 128 × 4B; MTP state_rows 4096 × 5 draft |
| workspace + arena + CUDA Graph | ~0.3–0.7 GiB | low-rank staging (8 МиБ), radix-select, graph-резерв (замер G03) |
| **ИТОГО @262K, INT8-KV** | **≈ 7.5–8.5 GiB/ранк** | из 16 GiB → headroom ~7.5–8.5 GiB |
| @1M ctx (device-only) | ≈ 10.5–11.5 GiB/ранк (INT8-KV) / ~13 (BF16-KV) | KV 2.6–3.0 GiB INT8 (5.24 BF16) + индексер 1.28 GiB |
| @1M (рецепт T19) | ≈ 9–10 GiB/ранк device + **10.24 GiB pinned host** | host-RAM KV QSA-слоёв (SRC2) |

**Почему банк резидентен (D-03):** TP1 1×16 GB: dense 3.26 GiB + полный банк **8.65 GiB**
(10 496 × 884 736 B) + KV + workspace > 16 GiB → не влезает → пул free/2 + стриминг (SRC1).
TP2: 128/ранк × 41 × 884 736 B = 4.33 GiB — влезает с запасом; стриминг на TP2 только
усложняет (page-cache, CLOCK, fadvise) без выигрыша. Стриминг-код (SRC1 2086db77) остаётся
для TP1-пути.

## 3. TP1 (golden, L1) — бюджет 1×16 GB

| Компонент | Размер |
|---|---|
| dense (целиком) | ~3.26 GiB |
| Q2-банк: **пул free/2** (стриминг) | ≈ 6,300 слотов из 10 496 (SRC1-оценка) — ~60% резидентности @32K ctx, ~43% @1M |
| KV (все KV-головы, 10 QSA-слоёв × 2 KV × 256) | 262144: ~2.7 GiB BF16 (не влезает с пулом → capacity L1 = 32K) |
| QSA-индексер (все планы) | 1.28 KiB/токен → 320 MiB @262K (не используется при 32K: ~40 MiB) |
| PLE-таблица (mmap, host) | **40.96 ГБ BF16 — НЕ влезает в 32 GB RAM резидентной** (page-in/page-out; Q5_1 14.30 ГиБ = T14) |
| workspace/CUDA Graph | ~0.5–1 GiB |

Golden (T05): ctx ~8K–32K, C=1, TP1 text-only; VRAM-замер фиксирует baseline.

## 4. Host RAM (32 GB) — таблица-конкуренты

| Данные | Размер | Статус |
|---|---|---|
| ngram-таблица BF16 (mmap) | 40.96 ГБ | page-in/page-out (не резидентно; T14 → Q5_1 14.30 ГиБ) |
| ngram-таблица Q5_1 (T14) | 14.30 ГиБ (15 360 344 064 B) | целевое; hot-row профиль T15 (RamHot) + prefetch |
| host-RAM KV (T19, 1M-рецепт) | 10.24 GiB pinned | только в 1M-профиле |
| артефакт-стрейджинг/конвертер | ~54 ГБ на диске; RAM-пик конвертера — замер | не в рантайме |
| OS/сессия/сборка | ~4–8 ГБ | CPU-хост ≤ 85% (AGENTS.md) |

## 5. VRAM-гейты (что проверяем где)

| Гейт | Проверка |
|---|---|
| G01 | (VRAM не нужен — сборка) |
| G02 (TP1) | `nvidia-smi --query-gpu=memory.used` в steady-state @32K: dense+пул+KV ≤ 16 GiB; фиксируем baseline |
| G03 (TP2) | per-rank @262K INT8-KV ≤ 9.5 GiB (headroom ≥ 6.5 GiB); банк резидентен (0 misses — counter T07) |
| G04 (T19) | 1M-рецепт: device ≤ 10 GiB/ранк, host pinned 10.24 GiB, throughput-профиль (не quality-gate) |

## 6. Риски бюджета

1. **Q2-банк при росте слоя-счёта**: если конвертер T03 покажет >41 слоёв-экспертов (MTP-слой
   входит уже в 41) — пересчёт; верхний предел резидентности = ~6.5 GiB/ранк до 1M-режима.
2. **KV INT8-G64**: у SRC1 paged_kv_storage ограничен BF16/Int8Group64 — INT8-G64 поддерживается
   (наш 27b уже использует); сверка лимитов = T03-отчёт.
3. **FP32-планы индексера** @1M = 1.28 GiB/ранк — T17 (FP16 pooled) режет вдвое;
   workspace radix-select — kSelectSlice=64 (T17: 64 МиБ vs 1 ГиБ).
4. **Q8_0-вариант drafter'а (T18)**: −251 МБ/ранк (или rank-0) — опция при tight-бюджете 1M.
5. **CUDA Graph**: резерв граф-памяти (per-seq) входит в строку «workspace + arena + CUDA Graph»
   (оценка 0.3–0.7 GiB включает ~0.2–0.5 GiB graph-резерва при C=1); точное значение — замер G03.