# SPEC-qwen4.md — список задач (SPEC): Qwen4-35B-A3B → NInfer V100xN (ветка `qwen4`)

> **Файл истины: «что делать».** Единственный источник задач и гейтов.
> Формат для агента (НЕ ломать): первая строка задачи `- [ ] **Txx [AGENT]**` = grep-якорь.
> `[x]` выполнено · `[~]` пропущено по аудиту · `[ ]` не начато. Гейт `[HUMAN]` — человек
> (сборка/прогоны/приёмка); агент его чекбоксы не трогает и не запускает. Гейт красный →
> НЕ отмечать; перед ним вписать задачу-фикс с буквой (напр. `T04a`) — цикл подхватит.
>
> Файлы истины: [ARCHITECTURE-qwen4.md](ARCHITECTURE-qwen4.md) (как работает) ·
> [BLOCKS-qwen4.md](BLOCKS-qwen4.md) (реестр блоков) · [ADOPT-DECISIONS.md](../REFERENCE-FORK/ADOPT-DECISIONS.md) (чью технику берём) ·
> [CHANGELOG-qwen4.md](../HISTORY/CHANGELOG-qwen4.md) (коммиты/решения) ·
> [RALPH-LOOP.md](RALPH-LOOP.md) (цикл агента) · [JOURNAL-qwen4.md](../HISTORY/JOURNAL-qwen4.md) (архив процесса) ·
> [BLOCKED.md](../HISTORY/BLOCKED.md) (блокировки) · разборы форков:
> [SUISHIXINGKONG-QWEN4.md](../REFERENCE-FORK/SUISHIXINGKONG-QWEN4.md) / [KINOYU-QWEN4.md](../REFERENCE-FORK/KINOYU-QWEN4.md) ·
> базовый разбор: [BASELINE-OUR-REPO.md](../DEEP-DIVES/BASELINE-OUR-REPO.md).

## Сводка статусов (2026-12-08) — документация готова, код НЕ начат

> Р3: коммиты — только по явному запросу пользователя; поэтому колонка «Коммит» пуста
> до первого явного запроса. Статусы форков: SRC1 (suishixingkong) — «связан, но никогда
> не запущен» (только компиляция; 0 C++-тестов на новые ops; single-device by design);
> SRC2 (kinoyu) — измерен на 2×V100 (DFlash2 ≈ 3×, Q5_1 14.30 ГиБ, WMMA 125 TFLOPS),
> но на чужом каркасе — переносим только техники.

| Задача | Статус | Коммит | Блок | Гейт | Задача | Статус | Коммит | Блок | Гейт |
|---|---|---|---|---|---|---|---|---|---|
| T01 | [ ] | — | L0 | G01 ⏳ | T06 | [ ] | — | L2 | G03 ⏳ |
| T02 | [ ] | — | L0 | G01 ⏳ | T07 | [ ] | — | L2 | G03 ⏳ |
| G00 | [ ] | — | prep | — | T08 | [ ] | — | L2 | G03 ⏳ |
| T03 | [ ] | — | L1 | G02 ⏳ | T09 | [ ] | — | L2 | G03 ⏳ |
| T04 | [ ] | — | L1 | G02 ⏳ | T10 | [ ] | — | L2 | G03 ⏳ |
| T05 | [ ] | — | L1 | G02 ⏳ | T11 | [ ] | — | L2 | G03 ⏳ |
| | | | | | T12 | [ ] | — | L2 | G03 ⏳ |
| | | | | | T13 | [ ] | — | L2 | G03 ⏳ |
| T14 | [ ] | — | L3 | G04 ⏳ | T18 | [ ] | — | L3 | G04 ⏳ |
| T15 | [ ] | — | L3 | G04 ⏳ | T19 | [ ] | — | L3 | G04 ⏳ |
| T16 | [ ] | — | L3 | G04 ⏳ | T20 | [ ] | — | L3 | G04 ⏳ |
| T17 | [ ] | — | L3 | G04 ⏳ | T21 | [ ] | — | L4 | G05 ⏳ |
| | | | | | T22 | [ ] | — | L4 | G05 ⏳ |
| | | | | | **G05 [HUMAN]** ⏳ финал | | | | |

**Открытые [AGENT]-задачи: T01–T05 (Layer 0/1) — текущая точка входа.**
Гейты G00–G05 — все ⏳ (HUMAN). Аксиома всех adapt-задач (L3): «константа тюнинга из
upstream — гипотеза, пока не измерена на наших картах» (AGENTS.md).

## Подготовка

- [ ] **G00 [HUMAN]** — стенд и факты окружения:
      чек-ауты на месте: `git -C qwen4__suishixingkong__ninfer-v100xN.git log -1 --oneline` = `c6d0df7b`;
      `git -C qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git log -1 --oneline` = `e227fb0a7`;
      наша ветка: `git -C 7dir__ninfer-v100xN-ui.git log -1 --oneline` = `6e454d33` (ветка `qwen4`/`master`).
      `nvidia-smi -L` = 2× V100-SXM2 16 GB; **`nvidia-smi topo -m`** → ответ Q3 в BLOCKED.md
      (NVLink m2 vs PCIe-P2P) — записать в BLOCKED/CHANGELOG, влияет на T10 (сборка KV).
      `nvcc --version` = CUDA 12.8; `nproc`; свободные GB RAM (нужно ≥ 32 ГБ для L1-таблицы).

## Layer 0 — слияние SRC1 (каркас qwen4_exp на нашей базе) → G01

> SRC1 = `qwen4__suishixingkong__ninfer-v100xN.git`, tip `c6d0df7b` = наш `6e454d33` + 14 коммитов.
> Берём 13 qwen4-коммитов, **исключая `554eb556`** (Bonsai 2.5 + Windows — не Qwen4, skip;
> ADOPT-DECISIONS #18). Конфликты ожидаются в общих файлах (artifact reader, storage_layouts,
> CMake) — разрешать в сторону qwen4 (без Bonsai-кода).

- [ ] **T01 [AGENT]** Cherry-pick 13 qwen4-коммитов SRC1 на ветку `qwen4` в хронологическом порядке:
      `1028fde3 → 9039bb49 → 09eb5e17 → bab91c00 → 2086db77 → 58a0bd29 → 1367e647 → e6f4544a →
      966e3bbb → 37b9b7f9 → 2412ef52 → 067b839d → c6d0df7b`
      (`git -C $SRC1 log --oneline 6e454d33..master` — канонический список; `554eb556` НЕ брать).
      Конфликты: разрешать так, чтобы Bonsai/Windows-изменения НЕ появлялись
      (CMake, `docs/bonsai.md`, `docs/windows.md`, `build.bat` — отбросить).
      Что прилетает: `src/targets/qwen4_exp/` (новый таргет), 7 новых ops в `src/ops`
      (hyper_connection, ple_inject, ngram_rows, qsa_indexer, sparse_attention, kv_stream,
      moe_route, moe_experts Q2), `src/core/expert_stream` (disk-пул), sm_70 tier-слой,
      семейные диффы `src/targets/qwen3_6` (HC-изолация `if constexpr`, `post_mixer`+`model`,
      `GatedNormGate`, `DecoderStateSpec`/`PagedKVCacheLayout`), конвертер `tools/convert/qwen4_exp`,
      реестр `.ninfer` v2 (новые model_id/weights_id), `tests/targets/qwen4_exp` (4 Python-теста).
      Файлы: всё по cherry-pick; конфликтные: CMakeLists.txt, src/artifact/reader.cpp,
      tools/artifact/storage_layouts.*.
      проверка: `git log --oneline 6e454d33..HEAD | wc -l` = 13;
      `git grep -l -i bonsai` → пусто (или только упоминания в логах-истории, не в коде);
      `ls src/targets/qwen4_exp` существует.
- [ ] **T02 [AGENT]** Сделать после слияния состояние собируемым и зарегистрированным (если
      cherry-pick оставил конфликты/обрывки): CMake (новые ops/expert_stream/tier в целе),
      реестр: identity `qwen4-35b-a3b/groupwise-int` виден в списке таргетов, `.ninfer` v2
      reader принимает новый weights_id. Vision — bound, но `supports_vision = false`
      (text-only таргет; ADOPT-DECISIONS #14). GDN-гейт: `sigmoid` жёстко для qwen4_exp
      (релизный формат; ADOPT-DECISIONS #2).
      проверка: `grep -rn "qwen4" include/ninfer/engine.h src/artifact/registry*` показывает
      регистрацию; `git status` чистый.
- [ ] **G01 [HUMAN]** — сборка + регрессия общего рантайма (КРИТИЧЕСКИЙ гейт: семейные диффы
      затронули общий код 27b/35b-a3b — SRC1 проверил только компиляцией):
      сборка `build-v100/` (H2, полный rebuild); затем C++-тесты наших целей:
      `ctest --test-dir build-v100 -R "qwen3_6_27b|qwen3_6_35b_a3b"` → все GREEN
      (ответ на Q4: `if constexpr`-изоляция HC не сломала одноместные варианты);
      Python: `PYTHON=python3 -m pytest tests/targets/qwen4_exp` (4 теста SRC1: конвертер/таблица).
      Красный → задачи-фиксы `T01a/T02a…` перед гейтом.

## Layer 1 — первый запуск 1×V100 (TP1, text-only) → G02

> SRC1 никогда не запускался на устройстве: 7 ops без единого C++-теста. Сначала oracle +
> golden-прогон, потом TP2. VRAM-бюджет 1×16 ГБ: dense ~3.26 GiB + expert-пул free/2
> (стриминг, ~60% резидентности @32K ctx) + KV/индексер (короткий ctx) — влезает
> (подробно: DEEP-DIVES/qwen4-memory-v100x2.md).

- [ ] **T03 [AGENT]** Чекпоинт и артефакт. Локализовать/забрать релизный чекпоинт
      Qwen4-35B-A3B (BF16, ~70 ГБ) + ngram-таблицу из релиза (Q2 в BLOCKED.md) в локальное
      хранилище (путь зафиксировать в BLOCKED.md/CHANGELOG). Прогнать конвертер SRC1:
      `PYTHON=python3 tools/convert/qwen4_exp/convert.py --checkpoint <path> --ngram <path>
      --out /Models/ninfer-V100X2/qwen4_35b_a3b.ninfer`
      → артефакт ~53.7 ГБ (payload 12 781 410 720 B, RECIPE_ID `qwen4_exp-v1`) +
      `.conversion.json`. Жёсткие сверки: `EXPECTED_OBJECT_COUNT = 32760`, payload-байт,
      **per-layer расписание QSA/GDN против конфига чекпоинта** (Q6: SRC1 предполагает
      семейное `is_full_attention_layer` — каждый 4-й от 4-го; при ином расписании в
      релизе формы блоков не сойдутся и конвертер лопнет — зафиксировать факт).
      Ngram-хэш: `NgramHashSpec` (vocab 248320, base 1e7, divisible 512, seed 1234,
      table 160 003 584 строк) сверить с метаданными таблицы релиза.
      проверка: артефакт на диске; `PYTHON=python3` reader-инвентарь артефакта = 32760
      объектов; расписание QSA (список слоёв) записано в CHANGELOG (D-xx).
- [ ] **T04 [AGENT]** Независимые oracles на новые ops (AGENTS.md: у каждого FP-опа один
      naive FP32/FP64 oracle; у Q2-декода — точный). Новые тесты под `tests/ops/`:
      `hyper_connection` (low-rank 256, 4 потока, 8192 rows, гейты; shape T=1/64/2048),
      `ple_inject` (инжекция ngram-эмбеддинга 2048 на ple_layer=1), `ngram_rows`
      (FNV-1a 64, 16 head-преобразований; точный oracle хэшей + FP32-сборка),
      `qsa_indexer` (append поул-ключей 1/4 токена + tail 2048, select budget 512 блоков;
      FP32-oracle scoring), `sparse_attention` (BF16 + INT8-G64 KV, 4-токенные блоки + tail;
      FP32-softmax-oracle), `kv_stream` (residency map, page-выбор; точный oracle),
      `moe_route` (top-8 из 256 + bias shared-гейта, стабильный порядок; точный oracle),
      `moe_experts` Q2G64_F16S (декод: 16 кодовых байт + b16 scale / 64 значения,
      two's complement [−2,1), 4 кода/байт low-first → **точный** FP32-оракел).
      Формат Q2G64 — новый layout identity (`tools/artifact/layouts.py`,
      `_pack_two_bit_codes`/`_dequant2`): C++-сторона должна читать ровно тот же layout
      (парный C++/Python check на одном слоте = 1 эксперт = 884 736 B).
      проверка: `ctest --test-dir build-v100 -R "qsa|hyper_conn|ple|ngram|moe_route|expert_q2"`
      PASS (HUMAN-запуск в G02).
- [ ] **T05 [AGENT]** Golden-прогон 1×V100 (TP1, text-only, device_count=1, ~8K ctx):
      запуск движка на артефакте T03 (команду/флаги зафиксировать в CHANGELOG);
      референс — HF transformers BF16 (или сборка SRC2, если есть — Q5 в BLOCKED.md),
      greedy: первые 100 токенов + teacher-forced logit-parity на фикс-префиксе
      (критерий по контракту: логиты в FP-допуске, токен-ID совпадают).
      Ожидаются баги (0 device-прогонов в SRC1): фиксы вписывать как `T05a/T05b…`,
      каждый фикс — в CHANGELOG с причиной. ПLE-таблица 40.96 ГБ mmap'ится — НЕ резидентна;
      проверить page-cache поведение (32 ГБ RAM).
      проверка: отчёт golden (токены + логит-таблица) сохранён; парность с референсом
      подтверждена в допуске.
- [ ] **G02 [HUMAN]** — запуск T04-тестов + golden-прогона (T05), сверка с референсом,
      приёмка single-GPU baseline. Красный → T05x-фиксы.

## Layer 2 — TP2 (основная работа; ни один форк не дал готового TP2) → G03

> Бюджет/ранк (16 ГБ): dense ~1.7–2.0 GiB + **Q2-банк резидентен целиком: 128 экспертов/ранк
> × 41 слой × 884 736 B = 4.33 GiB (стриминг на TP2 НЕ нужен)** + KV (1 KV head/ранк на QSA-слой)
> + индексер (1.28 KiB/токен/ранк → 320 МиБ @262K) + GDN-стейт ~30 МиБ + workspace.
> Итого @262K ctx ≈ 7.5–8.5 GiB/ранк → влезает с запасом (детали — DEEP-DIVES/qwen4-memory-v100x2.md).
> Референс TP2-листей — наши 27b (`src/targets/qwen3_6_27b`); 35b-a3b у нас TP1-only.

- [ ] **T06 [AGENT]** TP2-план: `plan_load`/`create_program` qwen4_exp принимают
      `device_count=2, tp=2, pp=1, max_concurrency=1` (сейчас отклоняются — убрать
      single-device отказы для qwen4_exp; семейный SequencePlan/RequestPlan/Program уже
      TP2-способны по 27b-линии). Dense-веса: row/column-сплит по ранкам (как 27b TP2);
      HC/PLE/norms — реплицированы (веса малы: HC rank-256 матрицы ~4 MiB); per-rank
      модель-вью (неделимый общий мутабельный state — правило семьи).
      проверка: `plan_load` принят; план печатает per-rank карту весов.
- [ ] **T07 [AGENT]** Эксперты на TP2: банк Q2 шардирован 128/ранк (каждый ранк владеет
      128 из 256, индексы экспертов глобальные); **по умолчанию — резидентный банк на ранке
      (4.33 GiB), без стриминга** (ADOPT-DECISIONS #10); `src/core/expert_stream` остаётся
      путём для TP1-конфигурации (тот же код, другой бюджет: free/2). MoE-операция: per-rank
      срез `expert_begin/expert_end` (идея SRC2 `prepare()`, KINOYU-QWEN4 §7).
      Shared expert (width 512) — реплицирована, side-stream «за» роутером (T16, замер).
      проверка: oracle MoE-TP2: два ранка × 128 экспертов дают тот же top-8-результат, что
      FP64-оракел с 256 экспертами; VRAM-отчёт: bank = 4.33 GiB/ранк.
- [ ] **T08 [AGENT]** Hyper-connection на TP2: стек 8192 (4×2048) — per-rank срез активации
      (4096/ранк); low-rank-миксер (rank 256): вариант A — реплицированные матрицы +
      allreduce выхода (простое; 8192-редукция/слой); вариант B — шarding матриц.
      Решение выбрать в DEEP-DIVES/qwen4-model.md после oracle-замера (A — базовый).
      FP32/FP64-оракел HC-TP2 (сложение/порядок — как в SRC1, фиксированный association).
      проверка: oracle PASS; allreduce-точки в профиле (не узкие место).
- [ ] **T09 [AGENT]** QSA-индексер на TP2: поул-ключи (head_dim 128, 1 поул-ключ / 4 токена) —
      per-rank половина пула; query heads 4 → 2/ранк; **глобальный список выбранных блоков**
      (512 блоков × 4 токена = бюджет 2048) — идея SRC2: joint `index_query`+`index_key` в
      один `linear_together` (вместо 2 GEMV + 2 memcpy) + шардированный proposal head
      (row_offset top-K без полных logits) — замер в G04, если эффект положительный.
      проверка: oracle indexer-TP2: глобальный select совпадает с FP64-оракелем.
- [ ] **T10 [AGENT]** QSA-спарс-attention на TP2: GQA 16:2 → 1 KV head/ранк на QSA-слой;
      выбранные блоки — глобальные (T09); attention: вариант A — P2P-gather выбранного KV
      (2048 ток × 256 head_dim × 2 B = 1 МиБ/слой — на NVLink дёшево; если Q3=PCIe-P2P —
      замерить, возможен вариант B: репликация списка + локальное attention по обоим KV
      heads). Финальный attention-вывод — allreduce.
      проверка: oracle attention-TP2; замер gather (nsys) — записать в CHANGELOG.
- [ ] **T11 [AGENT]** PLE на TP2: ngram-таблица — общая host mmap (без TP-проблем);
      16 hash-head → 8/ранк (ngram_width 128 → проекции по ранкам, инъекция на ple_layer=1:
      per-rank срез эмбеддинга 2048 → 1024 + allreduce, либо репликация lookup — решить по
      замеру: lookup в host-таблице не bottleneck). Prefetch/hot-row (T15) — на TP2
      по ранкам независимо.
      проверка: oracle PLE-TP2; parity токенов с TP1-golden (в допуске).
- [ ] **T12 [AGENT]** MTP на TP2 (блок работает на 4-потоковом стеке — state = hc_rows 8192):
      per-rank state 4096; allreduce на финальном миксере MTP-блока; MTP-indexer-планы
      per-rank; max 5 draft-токенов (конфиг SRC1: 1 MTP-слой, 4-потоковый стек).
      Peer-wiring — шов уже в TextContext (e6f4544a/c6d0df7b).
      проверка: oracle MTP-TP2; draft-acceptance > 0 на golden-прогоне.
- [ ] **T13 [AGENT]** Allreduce-проводка: `src/targets/qwen3_6/impl/allreduce.h` (шов уже в
      variant.h) — точки: HC-миксер (T08), QSA-attention (T10), PLE-проекция (T11), MTP-миксер
      (T12), proposal-argmax (T09/T12). Транспорт — наш TP2-транспорт 27b (P2P/WSL2-стидж).
      проверка: TP2-смоук (text, 1 request, короткий prompt) стартует и генерирует.
- [ ] **G03 [HUMAN]** — **пре-гейт: `nvidia-smi topo -m` (Q3)** — записать факт
      (NVLink m2 / PCIe P2P) в BLOCKED.md — влияет на T10-вариант и ожидаемый оверхед.
      Затем: сборка `build-v100/`; TP2-смоук (text, 1 request, ~4K ctx) + **parity с
      TP1-golden (G02)**: первые 100 токенов совпадают (FP-допуск логи́тов),
      draft-acceptance (MTP) в пределах разумного; VRAM-отчёт на ранк (ожидание ≤ 9 GiB @4K).
      Красный → T0x-фиксы.

## Layer 3 — техники SRC2 (киною) поверх слитой базы → G04

> Каждая задача — **adapt**: переносим технику, не код (другие каркасы); каждый эффект —
> замер «до/после» на 2×V100, тот же артефакт, методика AGENTS.md (уровень утверждения =
> уровень замера). CPU хоста ≤ ~85%, power/clock — не трогаем. Ноль эффекта → `[~]` +
> причина в CHANGELOG (путь не оставляем «на потом»).

- [ ] **T14 [AGENT]** Ngram-таблица **Q5_1** (SRC2 `e227fb0a7`: `ngram_rows.h/.cu`,
      `formats.py`, GGUF Q5_1): таблица 40.96 ГБ BF16 → **14.30 ГиБ** (15 360 344 064 B;
      160 003 584 строк × 96 B/строку); row-wise
      disk-resident (`posix_fadvise(DONTNEED)` после загрузки). Расширить формат-набор
      `impl/ngram/table.{h,cpp}` (bf16/fp8/iq4_nl/q8_0 → + q5_1), `ngram_rows` op — Q5_1-декод
      (точный oracle), конвертер `ngram.py` — Q5_1-кодирование из исходной таблицы.
      проверка: round-trip тест (кодирование→декод = исходные строки в FP-допуске Q5_1);
      размер файла таблицы = 15 360 344 064 B (14.30 ГиБ) ± 1%.
- [ ] **T15 [AGENT]** Ngram hot-row профиль + draft/verify prefetch (SRC2
      `ngram_profile.{h,cpp}` — NFNGHOT1/RamHot residency, `check_ngram_profile`;
      `ngram_draft_prefetch.*` — prefetch строк драфта на aux-потоке до verify):
      адаптация в наш draft-план (qwen3_6-рантайм, MTP/DFlash-планировщик).
      проверка: замер decode tok/s до/после (85K ctx, 1 request, MTP5) — эффект > 0
      (иначе `[~]`); prefetch не создаёт race (CUDA-граф-стабильность адресов).
- [ ] **T16 [AGENT]** MoE-роут/decode производительность (SRC2 `b1501daee`/`09d8227db` —
      сортировка logits в lane + циклы по lane-heads: 7.8 µs против 11.9 µs; **полная
      развёртка ХУЖЕ (9.2 µs) — антипример**; `1c919bf67` — уже суженная развёртка;
      `e227fb0a7` — side-stream shared expert). Применить к нашим `sparse_moe`-ядрам
      (Q2G64-семья — адаптировать, не копировать).
      проверка: route-микробенч (µs/роут) до/после; decode tok/s до/после (85K, MTP5).
- [ ] **T17 [AGENT]** QSA-индексер sm_70 (SRC2 `e227fb0a7`): **Volta WMMA m16n16k16 с
      FP16-пул-ключами (125 TFLOPS против 15.7 FP32 ≈ 8×)** + **kSelectSlice=64**
      (workspace на 1M ctx: 64 МиБ против 1 ГиБ). Перенос в наш `qsa_indexer` op
      (FP16-ключи — изменение представимого входа: зафиксировать как implementation profile,
      oracle FP32-наивный на исходных ключах).
      проверка: TFLOPS-замер index-query GEMM до/после (ожидание ~8× на prefill);
      workspace @1M ctx = 64 МиБ; oracle PASS.
- [ ] **T18 [AGENT]** **DFlash2-драфтер для qwen4_exp** (SRC2 `3255f5b71`/`5d8f7cea9`/
      `e227fb0a7`, `docs/maintainer/dflash.md:378-416`; ADOPT-DECISIONS #13). Пакет
      **RadixArk/Qwen4-35B-A3B-Dflash2** (BF16 790 МБ; опция `--matrix-format q8_0` → −251 МБ):
      5 локальных causal-слоёв (H 2048, inter 6144, 16 Q / 2 KV × 128), feature =
      `attention_read` (блок l+1 читает 4 HC-потока), тэпы блоков [19,23,27,31,35] 0-indexed
      (**сверить с фактическим расписанием Q6**), окно S=2048, K=7 (RadixArk; SRC2 мерял K 1..15),
      ring-lane контекст 40 МиБ/seq, CUDA Graph на seq, coupled acceptance (byte-exact у SRC2),
      min-p-ранее-стоп. Чекпоинт пакета — Q5 в BLOCKED.md. Конвертер: `attach_dflash2.py` →
      наш `tools/convert/qwen4_exp` (пакет в артефакт, как наш DFlash2-пакет у 27B).
      Рантайм: DFlash2-опыт qwen3_6-семьи (TP2-квалифицирован у нас на `6e454d33`);
      ring-lane window-ядро (Volta SIMT FlashDecoding) — порт в `src/ops`.
      **Связанность**: до T18 единственный speculative-путь = MTP(5).
      проверка: oracle draft-математики (FP32-наивный); byte-exact coupled acceptance
      (draft-токены == teacher-forced target-токены на фикс-префиксе); замер accept-rate
      и tok/s (MTP-only vs MTP+DFlash2) — записать в CHANGELOG (референс SRC2: 113→330–336).
- [ ] **T19 [AGENT]** Длинный контекст (экспериментальный профиль; продуктовая capacity
      первого релиза = **262 144**): INT8 KV опция для QSA-слоёв (SRC1 `kv_stream` уже
      ограничена BF16/INT8-G64 — расширить/подтвердить), host-RAM KV-стриминг QSA-слоёв
      (рецепт SRC2: 10.24 GiB pinned host, TP2 до 512K; prefill ≈1.0–1.2k tok/s у SRC2),
      page-cache drop артефакта после device-загрузки (fadvise), sliced indexer (T17).
      1M ctx — experimental, задокументирован, НЕ в продуктовом контракте.
      проверка: квалификация 262144 (KV-бюджет, INT8-G64); 1M-смоук (если Q2-чекпоинты
      позволяют) — записать лимиты в CHANGELOG/деп-див.
- [ ] **T20 [AGENT]** sm_70-ядровые приёмы SRC2 (каждый — отдельный замер, `[~]` при нуле):
      FP16-TC MoE pair-колонки power-of-2 scale (`a304be7c2`), Q5_K 4-slice-half fast path,
      Q8_0 34B 5×64bit 2-byte-phase decode, no-SMEM-веса (idea для наших Q2-ядер);
      SMEM Split-K 8-way HC (group_done atomic, 2–4 КиБ staging/CTA против 34.8) на
      kLowrank==256/ширина 8192 (`e227fb0a7`); dp4a ≤8 колонок (`ba98d6642`).
      SRC2 `src/ops/linear/sm70/*` (FP16 TC малые T / широкий cuBLAS) — idea-only для
      наших CUTLASS-путей (ADOPT-DECISIONS #16/#19).
      проверка: per-ядро замер до/после (tok/s или µs), oracle-парность каждого принятого.
- [ ] **G04 [HUMAN]** — после каждой T14–T20: сборка `build-v100/` + oracle-тесты +
      замер «до/после» (методика: 1 request, 85K ctx, MTP5; записывать tok/s, accept,
      VRAM, CPU-хост). Нулевой/отрицательный эффект → агент ставит `[~]` с причиной;
      HUMAN утверждает приёмку.

## Layer 4 — квалификация и документация → G05

- [ ] **T21 [AGENT]** End-to-end квалификация TP2: capacity 262 144, INT8-G64 KV,
      MTP5 (DFlash2 K=7 опционально, если T18 принят); методика — по линии 27B V100X2
      (AGENTS.md: фикс prompt-IDs, output budget, sampling, draft window, concurrency;
      записывать committed tok/s, acceptance, TTFT). Референс: SRC2 113.1 → 330–335.6 tok/s
      (AIME-high, 2×V100) — **порядок величины, НЕ критерий приёмки** (наш артефакт/
      форматы иные). Baseline-сравнение: MTP-only vs MTP+DFlash2, 262K vs 85K ctx.
      проверка: отчёт квалификаций (tok/s, acceptance, VRAM/ранк) — в DEEP-DIVES/
      qwen4-memory-v100x2.md §результаты.
- [ ] **T22 [AGENT]** Документация продукта: `docs/maintainer/qwen4-35b-a3b-model.md`
      (математика: QSA/HC/PLE/GDN/MTP — по DEEP-DIVES); `docs/maintainer/
      qwen4-35b-a3b-artifact.md` (инвентарь, конвертация, биндинг — починить устаревший
      черновик SRC1: MTP/DFlash-интро); `README.md`/`--help` — новая identity
      `qwen4-35b-a3b/groupwise-int`; `docs/README.md` — карта. Удалить устаревшие
      комментарии/пути (4 stale comments в отчёте SRC1; Bonsai-следы).
      проверка: `git diff --check`; ссылки в docs/README.md живые; `--help` показывает identity.
- [ ] **G05 [HUMAN]** — финальная приёмка: артефакт работает end-to-end (TP2, 262K,
      MTP+опц. DFlash2), документация точна, решения зафиксированы (CHANGELOG),
      [ ]/⏳ в SPEC сводке закрыты или отложены HUMAN-решением.

## Правила цикла (кратко; подробно — RALPH-LOOP.md)

- Задачи — по очереди, первая `[ ]` сверху; `проверка:` — обязательна до `[x]`.
- Сборка и прогоны — HUMAN (`build-v100/`); агент — только grep/ls/diff/copy/pytest-dry.
- Коммиты — только по явному запросу пользователя (AGENTS.md); каждый — Conventional Commit
  (`feat(qwen4): …`) + строка в CHANGELOG §1.
- BLOCKED.md `[OPEN]` блокирует следующую задачу → СТОП с цитатой.
- Двойные пути запрещены: принятый adapt → старый путь удаляется.