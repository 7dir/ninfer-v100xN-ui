# ADOPT-DECISIONS — кто что даёт: SRC1 (suishixingkong) vs SRC2 (kinoyu-ai)

**Файл истины для решений «чью технику берём».** Каждая дублируемая техника имеет
ровно одно решение: **adopt** (берём как есть из SRC1), **adapt** (переносим технику
SRC2 на нашу структуру — всегда с замером на 2×V100 перед принятием, аксиома
AGENTS.md «константа тюнинга из upstream — гипотеза, пока не измерена на конкретной
карте»), **skip** (не берём; причина записана). Двойных треков не оставляем
(AGENTS.md: удалённые пути убираются, а не живут рядом).

- **SRC1** = `qwen4__suishixingkong__ninfer-v100xN.git`, ветка `master`, tip `c6d0df7b`
  (14 коммитов поверх нашего `6e454d33`). Полный разбор: [SUISHIXINGKONG-QWEN4.md](SUISHIXINGKONG-QWEN4.md).
- **SRC2** = `qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git`, ветка
  `qwen4-35b-a3b-v100`, tip `e227fb0a7`. Полный разбор: [KINOYU-QWEN4.md](KINOYU-QWEN4.md).
- Задачи, в которые каждое решение превращается: [SPEC-qwen4.md](../START/SPEC-qwen4.md) (Txx/Gxx).

**Провенанс (важно для атрибуции):** ни одной строки «kinoyu» в SRC1 нет, но 4 коммита
SRC1 прямо называют «upstream ninfer tree» источником ops (sparse attention/kv_stream,
moe_route, native experts, expert streaming). Это и есть линия SRC2, названная в SRC1
«upstream». Т.е. оба форка дублируют работу одного апстримного NInfer по Qwen4; SRC1
вдобавок уже сидит на нашей архитектуре `src/targets`, SRC2 — на чужом каркасе
`src/models` + `runtime/engine`.

---

## 1. Матрица решений

| # | Техника / компонент | SRC1 | SRC2 | Решение | Основание | Задача SPEC |
|---|---|---|---|---|---|---|
| 1 | Каркас таргета `qwen4_exp` (config/variant/bindings/package/регистрация в `src/targets`) | есть, на нашей базе, 1367e647 | есть, в чужом `src/models`-каркасе | **adopt SRC1** | SRC1 = наша архитектура; каркас SRC2 не переносится (его `runtime/engine/qwen4_exp_core`, Program/Graphs/Plans-владение — skip целиком) | T01 |
| 2 | Геометрия модели (hidden 2048, 40 слоёв 10 QSA/30 GDN, MoE 256/8/512, HC 4×2048 rank-256, PLE n-gram order-3 16 heads, ctx 1 048 576, vocab 248 320) | зафиксирована в `impl/config.h` (58a0bd29) | та же, `src/models/qwen4_exp/config.h` | **adopt SRC1** (сверено с SRC2 и прямым чтением; окончательный арбитр — жёсткие `EXPECTED_*` конвертера против реального чекпоинта) | два независимых прочтения совпадают; блок Q6 — проверка per-layer расписания | T03 |
| 3 | op `hyper_connection` (4-stream residual, low-rank 256, гейты) | есть (1028fde3), 1122 строк, 0 C++-тестов | есть; **SMEM Split-K 8-way + group_done atomic** (e227fb0a7: 2–4 KiB staging/CTA против 34.8 → occupancy на Volta) | **adopt SRC1** + **adapt SRC2** (Split-K-ядро — идея, замер) | SRC1 даёт контракт на нашей базе; SRC2 даёт Volta-occupancy | T04 / T20 |
| 4 | ops `ple_inject` + `ngram_rows` (FNV-1a 64 хэш, head-преобразования) | есть (1028fde3) | есть; **prefetch строк драфта на aux-потоке**, **hot-row профиль NFNGHOT1/RamHot** | **adopt SRC1** + **adapt SRC2** (prefetch/profile — в наш draft-план) | prefetch — единственный способ не платить цену таблицы в критическом пути | T04 / T15 |
| 5 | op `qsa_indexer` (append поул-ключей по 4 токена + tail, select radix, budget 2048→512 блоков) | есть (1028fde3, radix_select) | есть; **Volta WMMA m16n16k16, FP16-пул-ключи** (125 TFLOPS против 15.7 FP32, ≈8×; половина bandwidth), **kSelectSlice=64** (workspace 64 МиБ против 1 ГиБ на 1M ctx) | **adopt SRC1** + **adapt SRC2** (Volta-ядро — обязательный перенос для sm_70; slice — обязательный для длинного ctx) | sm_70: FP32-путь индексера — узкое место prefill длинных prompt'ов; SRC2 измерил 8× | T04 / T17 |
| 6 | ops `sparse_attention` + `kv_stream` (attention по выбранным 4-токенным блокам + tail; whole paged KV в pinned host, device-пул 4-токенных страниц + residency map, device I32-позиция → graph-стабильно) | есть (9039bb49, «ported from upstream, restricted to BF16/INT8-G64») | есть; мелкие приёмы (uint4 `__ldcg`, kSplitTokens 16) | **adopt SRC1** (+ мелкие приёмы SRC2, если замер положительный) | схема residency — общая ценность обоих форков; в SRC1 уже на нашей базе | T04 / T19 |
| 7 | op `moe_route` (top-8 из 256, bias shared-гейта, стабильный порядок) | есть (09eb5e17) | есть; **сортировка logits в lane + циклы по lane-heads** (b1501daee/09d8227db: 7.8 µs против 11.9; полная развёртка ХУЖЕ — 9.2 µs, антипример) + **side-stream shared expert «за» роутером** (e227fb0a7) | **adopt SRC1** + **adapt SRC2** (sort+loop и side-stream — замер) | измеренный эффект SRC2 на 3090 переносим в качестве гипотезы | T04 / T16 |
| 8 | op `moe_experts` native + **2-bit формат Q2G64_F16S** (16 кодовых байт + b16 scale / 64 значения, two's complement [−2,1), 4 кода/байт low-first, 0.28125 B/value) | есть (bab91c00), новый layout identity в `tools/artifact` | MoE-операция в GGUF-семье форматов (Q4_K/Q5_K/Q8_0) — другая семья | **adopt SRC1** (наш формат — Q2G64; GGUF-семья SRC2 — skip как формат, но её decode-приёмы — см. #19) | Q2G64 — родной формат нашего дерева («keeps this tree's vocabulary»); GGUF-кодирование в `.ninfer` не вводится | T04 / T20 |
| 9 | ngram-таблица: mmap 40.96 ГБ (160 003 584 строк × 128 значений), 4 формата (bf16/fp8_e4m3/iq4_nl/q8_0), проверка `NgramHashSpec` | есть (1367e647, `impl/ngram/table.{h,cpp}`) | есть; **Q5_1-строки → 14.30 ГиБ** = 15 360 344 064 B (e227fb0a7: `ngram_rows.h/.cu`, `formats.py`), построчный disk-resident + `posix_fadvise` | **adopt SRC1** + **adapt SRC2** (Q5_1 — приоритет 1: 2.67× меньше файл, disk-resident становится рабочим) | 40.96 ГБ BF16-таблица — непрактично на нашем сервере (32 ГБ RAM); Q5_1 — 14.30 ГиБ (14 648 МиB; «14.65 ГиB» в исходном отчёте — ошибка единиц, E-03) | T14 |
| 10 | disk-стриминг экспертов (стрейджинг-кольцо, page cache, CLOCK/empty→released evict) | есть (2086db77, `src/core/expert_stream`), single-device, «no rank bookkeeping» | есть; **per-rank пулы, host-резидент + doorbell-миссы под одним CUDA Graph, CPU-share bit-for-bit, hybrid (кэш+DMA+CPU-воркеры)** | **adopt SRC1** (TP1-путь) + **adapt SRC2** (per-rank пул — в TP2-план). **Решение-ядро: TP2 по умолчанию = банк резидентен на ранке целиком (128 экспертов × 41 слой × 884 736 B = 4.33 GiB/ранк — влезает в 16 ГБ); стриминг остаётся TP1-конфигурацией и fallback** | в TP2 стриминг не нужен — bank/rank резидентен; TP1 (1×16GB) не тянет весь банк (8.65 GiB + dense + KV) → пул free/2, ~60% резидентности | T07 / T19 |
| 11 | hyper-connection **в семейном рантайме** (`if constexpr (Variant::hyper_connected)`; одноместные модели «выполняют ровно тот же код» — e6f4544a) | есть, изменения `qwen3_6` 38 файлов, изолированы | нет (их HC — внутри executor'а) | **adopt SRC1** + **обязательный регрессионный гейт G01** (C++-сьюты 27b/35b-a3b; реальные диффы общего кода: сигнатура `post_mixer` (+`const void* model`), `GatedNormGate` в `ops::gated_rmsnorm`, новые поля `PagedKVCacheLayout`/`DecoderStateSpec`) | изоляция доказана конструктивно, но проверена только компиляцией | T01 / G01 |
| 12 | MTP-блок **на собственном 4-потоковом стеке** (MTP = обычный QSA-слой: indexer + 256-банк + HC; state = стек, не hidden-строка; `target_state`/`draft_state`/`ar_state`) | есть, выполняется (c6d0df7b) | MTP проще (без HC/indexer в конфиге) | **adopt SRC1** (SRC2 — skip) | вариант SRC1 функционально шире и на нашей базе | T01 |
| 13 | **DFlash2-драфтер для Qwen4-35B-A3B** (RadixArk: 790 МБ, 5 локальных слоёв, feature `attention_read` из блоков [19,23,27,31,35], окно S=2048, K=7, ring-lane 40 МиБ/seq, CUDA Graph на seq, coupled acceptance, min-p; 2×V100: **335.6/330.3 против 113.1 tok/s ≈ 3×**, byte-exact) | **отсутствует**: `DFlashConfig::supported = false`, «Qwen4-35B-A3B has no DFlash head» | есть, измерен на 2×V100 (3255f5b71, 5d8f7cea9, e227fb0a7, `docs/maintainer/dflash.md:378-416`) | **adapt SRC2** (единственный источник; каркас — наш: DFlash2-опыты и TP2-квалификация уже в нашей базе `6e454d33`) | разрешение противоречия №1 (§2): у модели нет draft-головы, но в SGLang-релизе есть **отдельный** пакет-драфтер — как наш DFlash2-пакет у 27B | T18 |
| 14 | Vision (27 блоков × 1152, patch 16, merger → 2048) | bound, но `supports_vision = false` (text-only таргет; backbone никогда не биндится) | есть | **adopt SRC1** (text-only; Vision-объекты — validation-only, как у GGUF-идентичности 27B) | наша продуктовая линия Qwen4 = text-first; Vision не в первом релизе | T01 |
| 15 | **1M-контекст** (нативный ctx = 1 048 576) | константа + стрим-KV (kv_stream) | полный рецепт: INT8 KV (−15% prompt, 0% decode), host-RAM KV QSA-слоёв, слайс-индексер, page-cache drop; 2×V100 TP2 до 512K, prefill ≈1.0–1.2k tok/s | **adapt SRC2** (рецепт) как **экспериментальный профиль**; **продуктовая capacity первого релиза = 262 144** (линия нашего 35B-A3B), 1M — experimental, задокументировано | 262144 — квалификация по методике продукта (180K-линия 27B, INT8 KV, MTP); 1M — цель SRC2 на Blackwell, на V100 — только experimental | T19 |
| 16 | sm_70 tier-слой (`device_tier.h`, `pre_sm80.cuh`, `sm70_emulation.cuh`, `sm75_mma.cuh`, `radix_select.cuh`; cp.async→plain, redux.sync→shuffle, **фиксированный порядок суммирования = bit-identical между arch**) | есть (1028fde3), полезен независимо от Qwen4 | своя семья `src/ops/linear/sm70/*` (FP16 TC малые T, dp4a ≤8 колонок, широкий cuBLAS-путь) — другая семья ядер | **adopt SRC1** + SRC2 — **idea-only** для наших CUTLASS-путей (приёмы: power-of-2-scale, mirrored-B, no-SMEM-веса, kWideColumns — гипотезы с замером) | tier-слой SRC1 уже на нашей базе и нужен самому qwen4_exp | T01 / T20 |
| 17 | **TP2-механика** (plan_load/create_program, per-rank пулы, HC/PLE/indexer/KV по ранкам, allreduce) | **отсутствует**: `tp ≠ 1, pp ≠ 1, device_count ≠ 1, max_concurrency ≠ 1` отклоняются; шов есть (`allreduce.h` в variant.h, MTP peer-wiring в TextContext) | есть (position-split tensor-ранги 12aaf40cc, per-layer TP b93b6c4f4, joint QSA-indexer + sharded proposal head, side-stream shared, TP-срез experts в `prepare()`) | **наша работа** (основная масса Layer 2): шов SRC1 + идеи SRC2 (#13, joint indexer; #17b, TP-срез; #16, side-stream) | ни один форк не дал готового TP2 для Qwen4; объём — ~1–2 недели по оценке SRC1 | T06–T13 / G03 |
| 18 | **Bonsai 2.5 27B + Windows-сборки** (554eb556, 48 файлов, общие: artifact reader +179, storage_layouts +141, CMake) | первый коммит линейки | — | **skip** (исключить из cherry-pick; конфликтующие общие файлы — разрешать в сторону qwen4) | не Qwen4; чужой шум в линейке | T01 |
| 19 | decode-приёмы MoE-ядер (Q5_K 4-slice-half fast path, Q8_0 34B 5×64bit 2-byte-phase, FP16-TC pair-колонки power-of-2 scale) | — | есть (e227fb0a7, a304be7c2) | **idea/adapt** (на наши Q2-ядра — только как гипотезы, каждый замер отдельно) | форматы differ (Q2G64 vs GGUF), переносится только приём, не код | T20 |

---

## 2. Противоречия между форками и их разрешение

| № | Противоречие | Разрешение |
|---|---|---|
| 1 | **DFlash:** SRC1 «Qwen4-35B-A3B has no DFlash head» (`supported = false`); SRC2 — «Volta sm_70 TP2 DFlash2 optimizations» для этой же модели с 3× ускорением | Не противоречие: в **чекпоинте модели** draft-головы нет; **RadixArk/Qwen4-35B-A3B-Dflash2** (790 МБ) — **отдельный релизный пакет** (аналог нашего DFlash2-пакета у Qwen3.8-27B). Берём пакет + порт механики (T18). До получения пакета — MTP (5 draft) как единственный speculative-путь |
| 2 | **GDN output gate:** SRC1 жёстко `sigmoid` (релиз; SiLU-чекпоинт конвертер отвергает); конфиг SRC2 допускает и `silu` | Согласовано: релиз = `sigmoid` (`gdn_gate_silu = false` в обоих). SRC1 строгий — оставляем строгость |
| 3 | **Per-layer расписание QSA/GDN:** SRC1 использует семейное `is_full_attention_layer` (каждый 4-й от 4-го: 1-indexed 4,8,12,…,40; static_assert только на счёт 10/30); в отчёте SRC2 есть неуверенность в точном списке layer_types | Арбитр — конфиг реального чекпоинта; конвертер SRC1 сверяет формы блоков и **лопнет при неверном расписании** (блок другого типа = другие формы). Проверка вынесена в Q6 / T03 |
| 4 | **DFlash-тэпы:** наш 35B-A3B — 8 тэпов {1,6,11,16,22,27,32,37}; SRC2 RadixArk — 5 тэпов [19,23,27,31,35] 0-indexed | Не противоречие: разные модели/драфтеры. Тэпы RadixArk — свойство **его** пакета; сверить с фактическим расписанием (Q6) при T18 |
| 5 | **Источник «upstream»:** коммиты SRC1 называют источник «upstream ninfer tree»; имя «kinoyu» в SRC1 отсутствует | «upstream» = линия SRC2 (см. провенанс в шапке). Атрибуция в ARCHITECTURE §9 ведётся по фактическим коммитам обоих форков |

---

## 3. Правила применения матрицы

1. **Один выбор на технику.** Если на этапе работы окажется, что «adapt» не оправдался
   замером — решение меняется в этом файле (строка помечается датой и причиной), а
   непройденный путь **удаляется** (нет двойных треков).
2. **Каждый adapt — с замером на 2×V100** (G04): до — после, тот же артефакт, та же
   методика (AGENTS.md: уровень утверждения = уровень замера). CPU хоста ≤ ~85%,
   power/clock не трогаем.
3. **Каждый FP-оп — один независимый naive FP32/FP64 oracle** (AGENTS.md); Q2G64-декод —
   точный oracle. Орacles из T04 покрывают ops-набор SRC1; техники SRC2 — орacles в своих Txx.
4. **Провенанс** — в [ARCHITECTURE-qwen4.md](../START/ARCHITECTURE-qwen4.md) §9
   (компонент → коммит SRC1/SRC2).
5. **Коммиты** — только по явному запросу пользователя (R3); каждый коммит
   регистрируется в [CHANGELOG-qwen4.md](../HISTORY/CHANGELOG-qwen4.md).