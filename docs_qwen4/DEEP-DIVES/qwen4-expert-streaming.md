# Qwen4-35B-A3B: Expert Streaming и Резидентность Экспертного Банка — Deep-Dive (T07/T19)

Статус: документ (2026-12-08; задачи SPEC — `[ ]`, код не начат). Наша ветка `qwen4`, база `6e454d33`.
Источники: SRC1 = `qwen4__suishixingkong__ninfer-v100xN.git` (tip `c6d0df7b`), SRC2 = `qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git` (tip `e227fb0a7`).

## 1. Зачем этот файл

- Фиксирует резидентность экспертного банка Qwen4-35B-A3B: **ADOPT-DECISIONS #10** — по умолчанию на TP2 банк Q2 резидентен на ранке целиком (4.33 GiB/ранк), стриминг НЕ нужен; `src/core/expert_stream` — путь TP1-конфигурации («тот же код, другой бюджет: free/2», SPEC L163–164).
- Покрывает **SPEC T07** (эксперты на TP2), **T19** (длинный контекст — экспериментальный профиль) и формат банка **T04** (Q2G64_F16S, ADOPT #8).
- Отвечает на два вопроса: сколько банка помещается в VRAM в каждой конфигурации и какой механизм из каждого форка берём (adopt/adapt/skip — по правилу 1: один выбор на технику).

## 2. Формат банка Q2G64_F16S (SRC1 `bab91c00`)

| Параметр | Значение | Источник |
|---|---|---|
| Группа | 64 значения → 16 кодовых байт + 1 FP16 (b16) scale = 18 B/группу | ADOPT-DECISIONS #8 (L36); сообщение `bab91c00` |
| Код | 2-битный, two's complement [−2,1), 4 кода/байт, low-first | сообщение `bab91c00` |
| Плотность | 18/64 = **0.28125 B/value** (вдвое плотнее Q4: 0.5625) | `bab91c00`: «18 bytes, 0.28 B/value — half of Q4» |
| Слот | 1 эксперт = 3 проекции (gate/up/down) × 1 048 576 значений = **884 736 B** (864 KiB); проекция = 294 912 B (288 KiB) | SPEC L130, L149, L161 |
| Банк целиком | 256 экспертов × 41 слой = 10 496 слотов ≈ 9.29 GB (8.65 GiB) на диске | `2086db77`; SPEC L149 |
| Python | `tools/artifact/layouts.py`: `_pack_two_bit_codes` (L394), `_dequant2` (L782), dispatch (L830) | SRC1 tree |
| C++ | `moe_experts_native` (ядро по формату/профилю банка), `prepare_native_expert` — принимает только RowSplit | `bab91c00` |
| Кernels | prompt ≥16 токенов — группировка рут по эксперту, тайлы m16n8k32 / m16n8k16; decode — warp на выходную строку (token, slot); ядро выбирается форматом и A8/A16-профилем банка | `bab91c00` |
| Семья форматов | `NumericFormat` пополнена: BF16_CTRL, Q2G64_F16S, Q4G64_F16S, Q5G64_F16S, Q6G64_F16S, W8G32_F16S; ядро выбирает формат + A8/A16-профиль банка, `parts` может исключить руту | `bab91c00` |

Почему новый layout identity (T04, SPEC L117–132):

- Пакетирование Q2G64 отсутствует в storage layouts `.ninfer`; Python-конвертер — источник истины, C++ обязан читать те же байты: **парный C++/Python check на одном слоте** (1 эксперт = 884 736 B, SPEC L130).
- Decode Q2G64 — **точный FP32-оракел** (AGENTS.md: точные трансформации → точный оракул); байтовые упаковки Q4/Q5/Q6/W8 сверены в `bab91c00` с row-split-декодерами этого дерева.
- Почему Q2, а не Q4: при Q4 слой 256 экспертов = 407 MiB, стек из 40 слоёв ≈ 16 GiB до dense/KV — банк не «влезает» (`2086db77`); Q2 даёт резидентность: TP2 4.33 GiB/ранк, TP1 — стриминг.
- Контраст с базой (наш 35B-A3B, BASELINE-OUR-REPO §3.5): routed-банк 17.28 GiB (Q4G64, 0.53125 B/e), 8.64 GiB/карта через VMM 50/50 (GPU1 = расширение памяти, не TP); Qwen4 Q2-банк в ~2× плотнее по B/value.

## 3. Матрица резидентности (банк = 10 496 слотов × 884 736 B)

| Конфигурация | Банк | Пул / покрытие | Мисс | Бюджет/решение |
|---|---|---|---|---|
| **TP1, 1×16 GB** (стриминг) | на диске (файл артефакта); резидентные веса 3.26 GiB | пул = free/2 (`impl/package.cpp` L197) ≈ **6.3k слотов** (оценка) | ≈60% банка @32K ctx; ≈43% @1M ctx (оценка, SRC1 §9 #6: «43–60%») | чтение с NVMe через OS page cache | T07 (TP1-путь), ADOPT #10 |
| **TP2, 2×16 GB** (по умолчанию) | **резидентен на ранке целиком**: 128 экспертов × 41 × 884 736 B = **4 643 094 528 B ≈ 4.33 GiB/ранк** | без пула — стриминга нет | — | dense ~1.7–2.0 GiB + KV (1 KV head/ранк на QSA-слой) + indexer 320 MiB @262K + GDN ~30 MiB + workspace ≈ **7.5–8.5 GiB/ранк** (детали: `qwen4-memory-v100x2.md`) | T07 L161–168; SPEC L146–152 |
| **TP2, 1M ctx** (эксперимент) | как в TP2 | host-RAM KV (рецепт SRC2: 10.24 GiB pinned, prefill ≈1.0–1.2k tok/s, TP2→512K); INT8 KV на QSA-слоях | — | слайс-индексер: 1.28 KiB/token/ранк → 320 MiB @262K, **1.28 GiB/ранк @1M** | T19 L257–264; ADOPT #15: продуктовая capacity = **262 144** |

- 41 слой = 40 слоёв модели + MTP (MTP = обычный QSA-слой со своим 256-банком — ADOPT #12).
- Артефакт SRC1: 53.7 GB, из них ngram-таблица 40.96 GB — mmap и «резидентна никогда»; device-арена 12.78 GB, резидентные веса 3.26 GB, Q2-банк 9.29 GB в стрим-режиме не материализуется (SRC1 §8).
- TP1 весь банк на одну карту не тянет: 8.65 GiB (Q2) + 3.26 GiB dense + KV > 16 GB → слотовый пул обязателен; бюджет free/2 — собственный расчёт SRC1.
- 1M ctx — эксперимент, задокументирован, **не в продуктовом контракте** (T19; ADOPT #15: на V100 — только experimental).

## 4. SRC1 `expert_stream` (single-device) — что внутри

Коммит `2086db77` («port disk-resident expert streaming over native banks», 7 файлов, +893):

| Компонент | Что делает | Цитата (SRC1) |
|---|---|---|
| `ExpertStreamLayer` | 3× (file location, operand template, table) по проекциям, `widest_call` для prompt-вызовов, флаг `own_pool` | `expert_stream.h` L43–55 |
| Слот | одно device-выделение на пул; слот = 3 проекции эксперта с фиксированными смещениями; таблица слоя — `Weight` per (projection, expert), чьи qdata/qhigh/scales указывают в слот (NativeExpertTable) → стрим-банк кормит `moe_experts_native` без репака | `expert_stream.h` L22–40; сообщение `2086db77` |
| Staging-кольцо | две page-locked половины по 128 MiB: одна заполняется, другая копируется в VRAM; переключение за копирами через event (байт, читаемый запланированной копией, не переиспользуется) | `expert_stream.cpp` L37 (`kStagingHalf`), L194–197, L281, L369–384 |
| Чтение | через OS page cache; несколько чтений в полёте (8 — по `2086db77`); `posix_fadvise(POSIX_FADV_RANDOM)` на дескрипторах файлов | `expert_stream.cpp` L38, L64–65; `expert_read_pool.{h,cpp}` (93 стр.) |
| Eviction | пустые слоты → released → CLOCK (слот, использовавшийся с последнего прохода руки, получает ещё один круг; слоты, нужные этому вызову, не вытесняются) | `expert_stream.cpp` L143 (`hand`), L462; `2086db77` |
| `grow()` | один раз после старт-аллокаций: доп. слоты из бюджета, берутся раньше занятых | `expert_stream.cpp` L337–356 |
| `release_others` | последний чанк prompt-span'а: резиденты, не вошедшие в `ids`, — первые кандидаты на вытеснение | `expert_stream.h` L79–82; `expert_stream.cpp` L516 |
| Бюджет | `budget = free_bytes / 2` после загрузки | `impl/package.cpp` L146 (`bind_expert_banks`), L196–197 |

Ограничения, важные для нашей интеграции:

- **Single-device**: «pools are laid out for the calling device and no rank bookkeeping is carried» (`expert_stream.h` L33–34; `2086db77`: «Scoped to the single V100 16 GiB target on purpose»). Для TP2 этот путь обходится (банк резидентен, T07); per-rank пулы — наша работа (ADOPT #17).
- **Ни одного device-прогона**: «compile-checked only» (SRC1, `37b9b7f9`); C++-тестов 0 → device-проверка = G02/G03.
- Не перенесено из upstream: direct NVMe→BAR1 (`expert_direct.h`), двухдисковое зеркало (`expert_mirror.h`), stall-watchdog — не нужны при покрытии page cache free/2.
- `own_pool` — для слоёв с широкими экспертами (MTP): свои слоты, если бюджет позволяет (`expert_stream.h` L52–54, L28–30).

Что меняется под нашу TP1-конфигурацию (1×16 GB) — в самом `ExpertStream` ничего структурного, adopt; наша часть:

1. Артефакт: Q2G64-банк в `.ninfer` (новый layout, T04) + смещения экспертов в файлах (`core/expert_location.h`); банк не материализуется в VRAM.
2. Binder: dense → arena, банк → файл; ближайшие существующие точки — `TensorPlacement::{Host, MappedHost}` (BASELINE-OUR-REPO L536). Не путать с `expert_storage` нашего 35B-A3B (VMM 50/50) — это другой механизм, не стриминг.
3. Wiring: `prepare(layer, ids, release_others)` перед op `moe_experts_native`; ids = top-8 от роутера `moe_route` (`09eb5e17`); таблица стрим-банка — нативные операнды, без второй копии (`2086db77`).
4. Диагностика: `ExpertStreamStats` (routes/hits/read_bytes/slots/read_seconds, `expert_stream.h` L57–63) — в отчёт прогона.

## 5. Приёмы SRC2 (tip `e227fb0a7`, ветка `qwen4-35b-a3b-v100`)

| № | Приём (что это) | Порт? | SPEC-задача |
|---|---|---|---|
| 5.1 | **Narrow-миссы через doorbell под одним CUDA Graph** (`expert_misses.h` L9–10, L90 `kNarrowMissTokens=8`; `expert_misses.cu` L68 — doorbell в pinned host, L1289 — сервис смотрит doorbells во сне): decode ≤8 токенов — ядро пишет список миссов в pinned host без host-sync (event-синхронизация), router + MoE + обслуживание — в одном графе; host-тред: копия через copy engine или `admit` сразу в слот | **adapt** (опциональный TP1-путь): в наш Program добавляются сервис-тред + pinned doorbell; graph-безопасно | T07 (TP1-профиль), T19; замер G04 |
| 5.2 | **CPU-share, bit-for-bit (CPU==GPU на смешении)** (`expert_misses.h` L26, L88, L93 `kCpuMissTokens`; ≤пары — векторное ядро, иначе матричное; `route_bias()` L191 — роутер получает bias к уже кэшированным блокам: top-8 не меняется, при равенстве — кэш): CPU вычисляет свою долю миссов из RAM/файла, expert не пересекает шину и не занимает слот; смешение с GPU-результатом — побайтово | **adapt идею, не код**: форматы различаются (GGUF Q5_K/Q8_0 vs наш Q2G64) — переносится механизм (сплит доли, vector/matrix, bit-exact), Q2G64 CPU-ядро пишем с точным оракулом (ADOPT #19: «переносится только приём, не код») | T19 (host/CPU fallback — experimental), T20 (гипотезы ядер); G04 |
| 5.3 | **Hybrid**: program-owned cache + bounded DMA + CPU workers (`hybrid_experts.h` L31–35: auto-cache ≈ половина свободного VRAM на устройство; L50–51 — capturable CPU-supervisor exchange: одно расписание eager и в графах, finish() дренирует и прокидывает отказы воркеров) | **adapt**: архитектурный образ нашего TP1-fallback; auto-cache ≈ free/2 совпадает с бюджетом SRC1 — одна согласованная величина | T07/T19; G04 |
| 5.4 | **Per-rank TP-срез в `prepare()` + side-stream shared expert** (`moe_experts_gguf.cu` L849–862: `expert_begin/expert_end` в prepare; L936–944: shared gate/up на side stream через event fork/join «за» роутером; per-rank пул слотов — KINOYU-QWEN4 §5): каждый ранк держит только свой срез банка, индексы экспертов — глобальные | **напрямую**: `expert_begin/expert_end` — это и есть per-rank срез T07 (128 из 256); side-stream shared — ADOPT #7 (перенос как гипотеза с замером) | T06/T07 (TP2), T16 (side-stream); G03/G04 |

| 5.5 | **Wide-path (>8 токенов)** (`expert_misses.cu` L448, L1342): миссы обслуживаются раундами, half staging перекрывается; ≤`kGgufMoeVectorPairs` — векторное ядро, иначе матричное; CPU-доля ≤`kCpuMissTokens` (`expert_misses.h` L9, L26) | **adapt** (вместе с 5.2; отдельного TP2-аналога нет — пул резидентен) | T19; G04 |

Измеренный контекст (SRC2, RTX 3090, 65 130 prompt, `docs/qwen4-35b-a3b.md:449`): host-эксперты дают −15..18% на decode, но открывают 1M ctx → host/CPU-путь — **рычаг capacity, а не скорости** (позиционирование T19).

## 6. План интеграции (порядок: TP2-resident → TP1-streaming → host/CPU fallback)

| Компонент | Решение (ADOPT #) | Задача | Гейт |
|---|---|---|---|
| Layout Q2G64_F16S: identity в `layouts.py` + C++-ридер + slot 884 736 B | adopt SRC1 (`bab91c00`) + точный FP32-оракел | T04 | G02 |
| TP2: банк резидентен на ранке, 128/256 экспертов, глобальные индексы, `expert_begin/end` | наша работа: шов SRC1 + срез SRC2 (#10, #17) | T06, T07 | G03 |
| `moe_route` top-8 + side-stream shared expert | adopt SRC1 + adapt SRC2 (замер) (#7) | T04, T16 | G04 |
| TP1: `ExpertStream` (free/2, staging-кольцо, CLOCK) + `bind_expert_banks` | adopt SRC1 (`2086db77`) | T07 | G03/G04 |
| TP1: doorbell narrow-миссы (один CUDA Graph) | adapt SRC2 (опционально) | T07 | G04 |
| CPU-share Q2G64 bit-for-bit (vector/matrix, ≤`kCpuMissTokens`) | adapt идею SRC2 (Q2-ядро наше) (#19) | T19, T20 | G04 |
| Hybrid-профиль: cache ≈ free/2 + bounded DMA + CPU workers | adapt SRC2 | T19 (experimental) | G04 |
| 1M ctx: INT8 KV QSA, host-RAM KV (10.24 GiB), слайс-индексер, fadvise drop | adapt рецепт SRC2; продуктовая capacity = 262 144 (#15) | T19 | G04 + 1M-смоук |
| Финал: end-to-end TP2, 262K, MTP + опционально DFlash2 | — | G05 [HUMAN] | — |

Дисциплина: один выбор на технику — если «adapt» не оправдался замером, решение меняется в ADOPT-DECISIONS (строка помечается датой и причиной), непройденный путь **удаляется** (правило 1); каждый adapt — замер на 2×V100 (G04), CPU хоста ≤ ~85% (правило 2).

## 7. Риски и открытые вопросы

| Риск | Числа | Источник | Митигация |
|---|---|---|---|
| Точность Q2G64 (0.28125 B/value — агрессивно) | Fallback на Q4: 407 MiB/слой (Q4) − 216 MiB (Q2) = +191 MiB × 41 ≈ **+7.7 GiB** arena; TP1: банк 16.3 GiB + dense + KV > 16 GB — не влезает | SRC1 §9 #13; `2086db77` (Q4-слой = 407 MiB, 40 слоёв ≈ 16 GiB) | точный оракул + golden (T04/T05); Q4 — только как TP2-опция / меньший пул (Q4-формат уже в дереве, `bab91c00`) |
| TP1 miss-latency | пул ≈60% банка @32K → до ~40% рутин могут миссить; мисс = чтение NVMe через page cache; decode (top-8 × 40 слоёв) зависит от hit-rate | SRC1 §9 #6 («43–60% резидентности») | doorbell (5.1), CPU-share (5.2), `route_bias` (5.2); замер на 2×V100 (G04) |
| Host RAM 32 GB | 1M-KV-стрим требует 20 GiB host + page cache (банк 8.65 GiB; ngram 40.96 GB mmap — резидентен никогда) → суммарно сверх бюджета | SRC1 §9 #8; SPEC T05 (проверить поведение page cache) | 1M — только experimental; `POSIX_FADV_RANDOM` (SRC1) / drop после device-load; pinned 10.24 GiB по рецепту SRC2 (TP2→512K) |
| 1M-бюджет: indexer + KV | 1.28 KiB/token/ранк → 320 MiB @262K, 1.28 GiB/ранк @1M; Layer-2 @262K ≈ 7.5–8.5 GiB/ранк (влезает с запасом), @1M закрывается только INT8 KV + host-RAM | SRC1 §9 #7; SPEC L146–152 | рецепт T19; 262 144 — продуктовая capacity |
| Single-device стриминг | «no rank bookkeeping» — per-rank пулы в TP2 = наша работа (~1–2 недели по оценке SRC1); 0 тестов, device-прогонов не было | `expert_stream.h` L33–34; ADOPT #17; SRC1 §9 #1–2 | G02/G03 — device-проверка adopt-пути |
| Провенанс | 4 коммита SRC1 (`9039bb49`, `09eb5e17`, `bab91c00`, `2086db77`) называют источник «upstream ninfer tree» = линия SRC2; форки дублируют одну upstream-разработку Qwen4 | ADOPT-DECISIONS §2.5 | атрибуция по фактическим коммитам обоих форков (ARCHITECTURE-qwen4 §9) |

Открытые вопросы (закрываются в задачах):

- Q6: расписание layer_types (GDN/QSA) реального чекпоинта — арбитр: конвертер SRC1 «лопнет при неверном расписании» (ADOPT §2.3); влияет на счёт слоёв в арифметике банка (40/41).
- TP1-пул: free/2 — финальный бюджет, либо hybrid auto-cache (≈ free/2) — решается замером G04.
- CPU-share на Q2G64: bit-for-bit смешение достижимо при точном оракуле, или это tolerance-гейт — решение при проектировании оракела T20.
- `route_bias` (5.2): adopt или skip — отдельный замер hit-rate/throughput на 2×V100 (G04); до замера не включать.
- MTP-слой: свой `own_pool` (широкие эксперты) — сколько слотов выдать из free/2-бюджета TP1 — определяется golden-прогоном (T05).

Сверено с: ADOPT-DECISIONS #8, #10, #15, #17, #19; SPEC-qwen4 T04, T06, T07, T19, T20 (G02–G05).