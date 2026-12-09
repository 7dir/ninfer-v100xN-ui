# ARCHITECTURE-qwen4.md — как работает: Qwen4-35B-A3B в NInfer V100xN (ветка `qwen4`)

> **Файл истины: «как работает» (после интеграции).** Задачи — [SPEC-qwen4.md](SPEC-qwen4.md) ·
> блоки — [BLOCKS-qwen4.md](BLOCKS-qwen4.md) · чью технику берём —
> [ADOPT-DECISIONS.md](../REFERENCE-FORK/ADOPT-DECISIONS.md) ·
> модель/математика — [DEEP-DIVES/qwen4-model.md](../DEEP-DIVES/qwen4-model.md) ·
> память — [DEEP-DIVES/qwen4-memory-v100x2.md](../DEEP-DIVES/qwen4-memory-v100x2.md).
> Статус на 2026-12-08: **описание целевого состояния** (код не начат; фактическое дерево = $DST @ `6e454d33`).

## 1. Обзор

Qwen4-35B-A3B — новая цель NInfer V100xN: семейство `qwen4_exp` (таргет `src/targets/qwen4_exp`),
только текст, TP2 primary (2×V100-SXM2 16 GB, sm_70, CUDA 12.8, 32 GB RAM), capacity первого
релиза **262 144** токенов (1M — экспериментальный профиль), спекулятивное декодирование
MTP(5) + опционально DFlash2-драфтер RadixArk (пакет ~790 МБ BF16 / ~539 МБ Q8_0).

Интеграция = **слияние** (SRC1 `suishixingkong`, 13 коммитов — каркас уже на нашей базе
`src/targets/<package>`) + **адаптация техник** (SRC2 `kinoyu` — чужой каркас `src/models`,
переносим только техники с замерами). Двойных путей нет: на каждую технику один выбор
(ADOPT-DECISIONS), старый путь при принятии удаляется.

Ключевые свойства (отличия от наших 27b/35b-a3b):

| Свойство | Qwen4-35B-A3B | Наследие (27b/35b-a3b) |
|---|---|---|
| резидуальное соединение | **hyper-connection**: 4 потока × 2048 (стек 8192), low-rank 256, `hc_rows` 8192 | прямой residual stream |
| специфическое внимание | **PLE n-gram** (trigram FNV-1a, 16 head, таблица 160 003 584 × 128; Q5_1 = 14.30 ГиБ) | — |
| sparse-внимание | **QSA** на 10 из 40 слоёв (indexer: 4 q / 1 k head, 128 dim, compression 4, budget 2048 = 512 блоков) | — (GQA-везде или GDN-везде) |
| MoE-банк | 256 экспертов top-8 + shared (width 512); **Q2G64_F16S**: 884 736 B/эксперт; TP2: 128/ранк резидентны (4.33 GiB/ранк) | expert_storage (35b-a3b): Q4G64/Q5G64, 17.28 GiB, TP1-only |
| спекуляция | MTP-1-слой на 4-потоковом стеке (max 5) + DFlash2 RadixArk (5 слоёв, feature `attention_read`, тэпы [19,23,27,31,35]) | MTP/DFlash (feature = hidden) |
| context | native 1 048 576; релиз 262 144 (INT8-G64 KV); 1M experimental | 262144 (35b-a3b), 180000 (27b V100X2) |

## 2. Дерево (целевое состояние после L0–L3)

```
src/targets/qwen4_exp/            ← НОВЫЙ (SRC1 1028fde3…c6d0df7b)
  impl/
    config.h                      # геометрия: hidden 2048, 40 слоёв (10 QSA + 30 GDN),
                                  #   GQA 16:2×256, rot 64, HC 4×2048/256/8192, PLE spec,
                                  #   Q2G64-банк 256×41, QSA indexer, MTP-1, DFlash2 RadixArk (T18)
    planner.*                     # per-rank карта (TP2): dense split, bank 128/ранк, HC/PLE реплика
    binder.cpp                    # .ninfer v2: новые model_id/weights_id, RECIPE_ID qwen4_exp-v1
    leaves.*                      # ровно 3 закрытые семейства листьев (семейные)
  model.*                         # LoadedModel, весовые схемы (семейный view), frontend (общие 6)
  tests/ (Python)                 # конвертер/таблица (4 теста SRC1) + oracles T04 (C++, tests/ops)

src/ops/                          ← НОВЫЕ ops (SRC1; семантически закрытые)
  hyper_connection/               # low-rank 256 mixer, 4 потока, hc_rows 8192 (1122 строк в SRC1)
  ple_inject/                     # инъекция ngram-эмбеддинга 2048 на ple_layer=1
  ngram_rows/                     # FNV-1a 64 lookup, 16 head; + Q5_1-декод (T14)
  qsa_indexer/                    # append поул-ключей (1/4 токена) + tail 2048, select 512 блоков
                                  #   + WMMA FP16 (T17) + kSelectSlice=64 (T17)
  sparse_attention/               # attention по выбранным 4-токенным блокам + tail; BF16/INT8-G64
  kv_stream/                      # whole paged KV в pinned host + residency map (TP1-путь;
                                  #   TP2: резидентный device KV, стриминг — 1M-профиль T19)
  moe_route/                      # top-8 из 256 + shared-гейт; сортировка logits в lane (T16)
  moe_experts/ (Q2)               # Q2G64_F16S 3 проекции/эксперт (884 736 B); per-rank срез (T07)

src/core/expert_stream/           ← SRC1 2086db77: disk-пул, стрейджинг, page cache, CLOCK
                                    (TP1-путь: free/2; TP2: НЕ используется — банк резидентен)

src/targets/qwen3_6/              ← СЕМЕЙНЫЕ диффы (SRC1, изолированы if constexpr)
  impl/variant.h                  # + Variant::qwen4_exp (hyper_connected, ple, qsa) — тритий peer
  impl/post_mixer                 # + `const void* model` (для HC-гейтов)
  ops::gated_rmsnorm              # + GatedNormGate (default Silu; qwen4_exp: sigmoid — Т03/T23-сверка)
  DecoderStateSpec / PagedKVCacheLayout  # новые регионы: indexer_pooled/tail, ple_history,
                                          #   mtp_indexer_*; paged_kv_storage: +INT8-G64 (уже есть)
  allreduce.h                     # шов TP2-редакций (наш, по 27b-линии) — точки: T08/T09/T10/T11/T12/T13
  draft-план (MTP/DFlash)         # + prefetch ngram-строк (T15) + DFlash2 RadixArk (T18)

sm_70 tier (SRC1): device_tier.h / pre_sm80.cuh / sm70_emulation.cuh / radix_select.cuh
  + SMEM Split-K 8-way HC (T20), WMMA (T17), MoE-приёмы (T20)

tools/convert/qwen4_exp/          ← SRC1 2412ef52: конвертер релизного текстового чекпоинта
  convert.py, ngram.py (NgramHashSpec; форматы bf16/fp8/iq4_nl/q8_0 + q5_1 T14),
  attach_dflash2.py (T18: пакет RadixArk → артефакт)
tests/ops/*                       ← T04: 8 oracles (FP32/FP64 naive; Q2/хэши — точные)
tests/targets/qwen4_exp/*         ← 4 Python-теста SRC1 (конвертер/таблица)

docs/maintainer/qwen4-35b-a3b-{model,artifact}.md   ← T22 (T22-доки)
```

## 3. Семейная схема (после L0)

```mermaid
graph LR
  subgraph family["src/targets/qwen3_6 (семейный рантайм, identity-free)"]
    SP["SequencePlan&lt;V&gt;"] --> RP["RequestPlan&lt;V&gt;"] --> PG["Program&lt;V&gt;"]
    PG --> SCHED["Text/Vision/spec schedules, state transactions, CUDA Graphs"]
  end
  subgraph variants["compile-time Variant'ы (peers)"]
    V27["qwen3_6_27b (27b: TP2-листья)"]
    V35["qwen3_6_35b_a3b (TP1-only, expert_storage)"]
    VQ4["qwen4_exp (NEW: HC + PLE + QSA + Q2-банк + MTP + DFlash2)"]
  end
  family --> variants
  VQ4 --> OPS["src/ops: hyper_connection, ple_inject, ngram_rows,
qsa_indexer, sparse_attention, kv_stream, moe_route, moe_experts(Q2)"]
  OPS --> OPS2["src/ops: закрытые семейства (attention/GDN/post-mixer) — те же, что у 27b/35b-a3b"]
```

Дисциплина (AGENTS.md): таргет `qwen4_exp` **алиасит** семейные типы (Program/Plan/schedules),
не копирует их; в таргете — identity/binder/LoadedModel/конфиг/3 семейства листьев.
В семейном рантайме — только общие инварианты; `if constexpr (Variant::…)` изолирует
HC/PLE/QSA, одноместные варианты не получают HC-код (проверка = G01-регрессия).

## 4. TP2-схема (после L2)

```mermaid
graph TB
  subgraph R0["rank 0 (16 GB)"]
    D0["dense split (row/column) ~1.7–2.0 GiB"]
    B0["Q2-банк 128/256 × 41 слой = 4.33 GiB (резидентен)"]
    H0["HC-стек 4096/8192 (low-rank 256)"]
    P0["PLE: 8/16 head; ngram mmap (общая, host)"]
    K0["QSA: 1 KV head/10 слоёв + indexer 2/4 q-head"]
    G0["GDN 30 слоёв (state ~30 МиБ)"]
    M0["MTP-стек 4096 + DFlash2 (rank0: drafter, T18)"]
  end
  subgraph R1["rank 1 (16 GB)"]
    D1["dense split"]
    B1["Q2-банк 128/256"]
    H1["HC-стек"]
    P1["PLE 8/16 head"]
    K1["QSA 1 KV head + indexer"]
    G1["GDN"]
    M1["MTP-стек"]
  end
  AR["allreduce (allreduce.h; P2P NVLink — Q3 / UVA-staging WSL2)"]
  R0 <-->|HC-миксер · QSA-out · PLE-проекция · MTP-миксер · proposal| AR
  R1 <--> AR
  R0 -.->|gather выбранного KV: 2048 ток × 512 B = 1 МиБ/слой (T10)| R1
```

Бюджет/ранк @262K ctx ≈ 7.5–8.5 GiB (16 GB — ~7.5–8.5 GiB headroom); @1M ≈ 10.5–11.5 GiB device
или ~9–10 GiB + 10 GiB pinned host (рецепт T19, experimental). Детали —
[qwen4-memory-v100x2.md](../DEEP-DIVES/qwen4-memory-v100x2.md).

## 5. Поток токена (decode, 1 request)

```
токен → PLE-lookup (ngram-строки, prefetch на aux-потоке — T15)
      → embed 2048 → 40 слоёв:
           каждый 4-й (4,8,…,40) = QSA:
              HC-миксер (4 потока, low-rank 256; allreduce — T08)
              PLE-инъекция (только ple_layer=1 — T11)
              indexer: append поул-ключ + select 512 блоков (WMMA — T17)
              sparse-attention по выбранным блокам + tail (T10; TP2-gather)
              GDN off
           остальные 30 = GDN (chunked prefill у SRC1 не заявлен — stock)
           post-mixer: gated RMSNorm (sigmoid-гейт) → MoE:
              route top-8 + shared (side-stream — T16)
              эксперты: per-rank Q2-срез (резидентный — T07)
      → MTP (1 слой на 4-потоковом стеке; verify teacher-forced) → accept ≤5
      → (опц. T18) DFlash2 RadixArk: feature attention_read из блоков l+1,
        тэпы [19,23,27,31,35], K=7, coupled acceptance
      → argmax (шардированный proposal — T09) → токен
```

## 6. Окружение и точки входа

| Ресурс | Путь/значение |
|---|---|
| репо | `7dir__ninfer-v100xN-ui.git` (ветка `qwen4`) |
| форки | `$SRC1` = `qwen4__suishixingkong__ninfer-v100xN.git` @ `c6d0df7b`; `$SRC2` = `qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git` @ `e227fb0a7` |
| сборка | `build-v100/` (HUMAN; полный rebuild после C++-изменений) |
| Python | `PYTHON=python3` (3.11) |
| чекпоинт Qwen4 | **Q2 в BLOCKED.md** (нужен: релизный BF16-чекпоинт + ngram-таблица) |
| пакет DFlash2 | **Q5 в BLOCKED.md** (RadixArk/Qwen4-35B-A3B-Dflash2) |
| артефакт | `/Models/ninfer-V100X2/qwen4_35b_a3b.ninfer` (~53.7 ГБ) + `.conversion.json` (T03) |
| identity | `qwen4-35b-a3b/groupwise-int` (реестр `.ninfer` v2: новые model_id/weights_id) |
| профили | `profiles/{ncu,nsys,bench}/` |

## 7. Интеграционные точки (фактические семейные диффы SRC1)

> Изолированы `if constexpr`, но эти файлы реально правятся — G01-регрессия обязана их
> покрыть (ответ на Q4):

1. `impl/variant.h` — новый `Variant::qwen4_exp` (флаги: hyper_connected, ple, qsa, moe_q2).
2. `impl/post_mixer` — сигнатура +`const void* model` (HC-гейты читают модельный view).
3. `ops::gated_rmsnorm` — `GatedNormGate` (default Silu; qwen4_exp = sigmoid).
4. `DecoderStateSpec` — новые регионы: `indexer_pooled`, `indexer_tail`, `ple_history`.
5. `PagedKVCacheLayout` — регионы `mtp_indexer_*` (MTP-индексер).
6. `paged_kv_storage.h` — лимит BF16/Int8Group64 (INT8-G64 уже поддерживается; QSA-слои).
7. `src/artifact/reader.cpp` — `.ninfer` v2: новые model_id/weights_id (реестр).
8. `tools/artifact/storage_layouts` — новый layout identity Q2G64_F16S (конфликт при
   cherry-pick T01 — разрешать в сторону qwen4).

## 8. Как добавить фичу / зафиксировать баг

- **Новая техника** (L3-адапт): гипотеза → oracle (FP32/FP64 naive; точный для codecs) →
  замер до/после (методика: 1 request, 85K ctx, MTP5; записать tok/s/accept/VRAM/CPU) →
  принятие (`[x]`, строка CHANGELOG) или отказ (`[~]` + причина). Промежуточных состояний
  «подключено, но не решено» нет.
- **Баг**: сначала — какой слой (BLOCKS §2 «симптом → блок»), затем oracle-минимизация,
  затем фикс + запись в JOURNAL + (при коммите) CHANGELOG.
- **Противоречие форков**: решение — только в ADOPT-DECISIONS (один выбор на технику,
  причина + замер); SPEC/BLOCKS не дублируют решение.
- **Новый формат данных** (таблицы, банки): layout identity — явный (новый код в
  `tools/artifact/storage_layouts` + C++-парность), конвертер проверяет EXPECTED_*.
- **Доки**: активные `docs/maintainer/*` — после G05 (T22); до — только `docs_qwen4/`.

## 9. Provenance: компонент → источник

| Компонент (целевое) | Источник | Коммит($SRC1/$SRC2) | Примечание |
|---|---|---|---|
| `src/targets/qwen4_exp` (каркас) | SRC1 | 1028fde3…c6d0df7b (13) | без 554eb556 (Bonsai — skip #18) |
| hyper_connection op + семейный HC | SRC1 + SRC2 (SMEM Split-K 8-way — T20) | 1028fde3, e6f4544a; e227fb0a7 | #3 |
| ple_inject + ngram_rows (FNV-1a) | SRC1 | 1028fde3, 1367e647, 37b9b7f9 | #4 |
| ngram Q5_1 + prefetch + hot-row | SRC2 | e227fb0a7 (ngram_rows.h/.cu, formats.py); 3255f5b71 | #9, #4 (T14/T15) |
| qsa_indexer + radix_select | SRC1 + SRC2 (WMMA, kSelectSlice=64 — T17) | 1028fde3; e227fb0a7 | #5 |
| sparse_attention + kv_stream | SRC1 | 9039bb49, 966e3bbb | #6 |
| moe_route | SRC1 + SRC2 (sort+loop, side-stream shared — T16) | 09eb5e17; b1501daee/09d8227db/1c919bf67 | #7 |
| moe_experts Q2G64_F16S | SRC1 | bab91c00, 2086db77 | #8 (GGUF-семья — skip) |
| expert_stream (TP1-путь) | SRC1 | 2086db77 | #10 (TP2: резидентный банк) |
| expert-резиденции (doorbell/CPU-share) | SRC2 (idea; TP1/fallback) | 5d8f7cea9 | #10 |
| MTP на HC-стеке | SRC1 | c6d0df7b | #12 |
| DFlash2 RadixArk-драфтер | SRC2 (адапт) | 3255f5b71, 5d8f7cea9, e227fb0a7; dflash.md:378-416 | #13 (T18; Q5) |
| 1M-рецепт (INT8 KV, host KV, sliced) | SRC2 (адапт, experimental) | e227fb0a7 | #15 (T19) |
| sm_70 tier | SRC1 (+ SRC2 idea-only sm70/*) | 1028fde3 (device_tier, sm70_emulation, radix_select) | #16 (T20) |
| TP2 (план/веса/банк/allreduce) | **наша работа** (шов $SRC1 + идеи $SRC2) | — | #17 (T06–T13) |
| MoE-decode-приёмы (FP16-TC pair, Q5_K 4-slice, dp4a) | SRC2 (idea/adapt per kernel) | a304be7c2, ba98d6642 | #19 (T20) |