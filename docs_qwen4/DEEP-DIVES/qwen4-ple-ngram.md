# Qwen4-35B-A3B PLE n-gram: deep-dive (T04 / T11 / T14 / T15)

> Статус: только документ — без сборок, тестов и замеров (2026-12-08), ветка `qwen4`; все цифры —
> статический анализ исходников, решения по замерам помечены явно. **SRC1** =
> `qwen4__suishixingkong__ninfer-v100xN.git` (tip `c6d0df7b`; `1028fde3`, `1367e647`,
> `37b9b7f9` — последний "compile-checked only", single-device по дизайну). **SRC2** =
> `qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git` (tip `e227fb0a7`, измерен на 2×V100, DFlash2 ≈ 3×).

## 1. Назначение и границы

Qwen4-35B-A3B (Flash-Next, hidden 2048) имеет один PLE-слой: эмбеддинг по хэшированным n-граммам,
который движок реализует сам. Документ объединяет **T04** (ops `ple_inject` + `ngram_rows`,
ADOPT-DECISIONS #4: «prefetch — единственный способ не платить цену таблицы в критическом пути»),
**T11** (PLE на TP2, §6), **T14** (Q5_1-таблица, §4), **T15** (NFNGHOT1/RamHot + prefetch, §5).
В репозитории ngram-пропозеров нет; семейный рантайм — `src/targets/qwen3_6`; точка allreduce для PLE вводится этим планом.

## 2. Математика PLE: как считается эмбеддинг

Константы (SRC1 `src/targets/qwen4_exp/impl/config.h:32,75-95`): `ple_layer = 1`,
`ple_embedding = 2048` (hidden), `ngram_heads = 16`, `ngram_head_dim = 128`, `ngram_order = 3`,
`ngram_heads_per_order = 8`, `ngram_conv_kernel = 4`, `ple_conv_dilation = 3`, `ngram_seed = 1234`,
`ngram_vocab_base = 10 000 000`, `ngram_divisible_by = 512`, `vocab_size = 248 320`.

Для каждого токена:

1. скользящее окно из трёх токенов (t−2, t−1, t); последовательность начинается после `order − 1` EOS,
   EOS-предшественник обрезает всё более старое контекст (`ngram_hash.cpp:135-137, 161-167`);
2. 16 row id: на каждый порядок 2..3 — бегущее `mixed = w0·m0 ⊕ w1·m1 ⊕ w2·m2` (нечётные множители,
   `ngram_hash.cpp:85-93, 168-176`), на каждый из 8 head: `row = mixed % head_vocab[h] + head_offset[h]`;
3. декод 16 строк шириной 128 (Q5_1 либо др. формат) в 2048-вектор: head h — непересекающийся срез
   `[h·128, (h+1)·128)` (SRC2 `include/ninfer/ops/ngram_rows.h`);
4. добавление к residual-стэку **до входа в блок 2** (`ple_layer = 1`, 0-indexed;
   `impl/variant.h:77-79`: "before block TextConfig::ple_layer").

Сам PLE-слой включает каузальную свёртку по стэку: 4 тапа с dilation 3 — по последним
`(4 − 1) × 3 = 9` нормализованным позициям стэка полной ширины (`ple_history_depth`, `variant.h:78-84`).
Вектор на токен = 16 × 128 = 2048 = полное эмбеддинг, значит табличное чтение на токен — 16 строк.

```mermaid
flowchart LR
    A["токены (окно 3)"] --> B["rolling-хэш: mixed = w0·m0 ⊕ w1·m1 ⊕ w2·m2; FNV-1a — только fingerprint"]
    B --> C["16 row id из таблицы 160 003 584 строк"]
    C --> D["декод 16 head × 128 (Q5_1) → 2048 (сцепка, не сумма)"]
    D --> E["+ в residual до блока 2 (ple_layer = 1), conv 4/3 по стэку"]
```

## 3. Хэш-спецификация: константы и почему их нельзя трогать

| Поле | Значение |
|---|---|
| vocab_size | 248 320 |
| ngram_size (order) | 3 (биграммы + триграммы) |
| heads_per_ngram | 8 на порядок |
| всего head | 16 = (3 − 1) × 8 |
| ple_layer_index | 0 (у модели один PLE-слой) |
| vocab_base | 10 000 000 |
| divisible_by | 512 |
| seed | 1234 |
| ngram_width | 128 = 2048 / 16 |
| rows | 160 003 584 |

Вывод констант детерминирован (SRC1 `ngram_hash.cpp:76-114`; построчно идентично SRC2
`src/models/qwen4_exp/ngram_hash.h` и Python `tools/convert/qwen4_exp/ngram.py`, `ngram.py:1-8`):
`m_i = 2·(splitmix64(seed + 10007·ple_layer_index + 0x9E3779B9…·(i+1)) % half) + 1`, `half = (INT64_MAX/vocab)/2`
— нечётные, `token·m_i < 2^63` (знаковые произведения совпадают с референсом); head h —
(global_head + 1)-е простое ≥ `vocab_base` (Miller–Rabin, 12 оснований, `ngram_hash.cpp:38-65, 97-103`);
`rows` = сумма head-словарей, округлённая до кратного 512 → **160 003 584**.

Почему жёстко: лоадер сравнивает константы, **записанные в таблице** (объект `ngram/hash`), со своим выводом
и **отказывается грузить при несовпадении** (SRC1 `impl/ngram/table.cpp:130-135`; SRC2 — `check_hash_constants`,
`qwen4_exp_gguf.py:1115`). Fingerprint (FNV-1a 64 по LE-u64 константам, `ngram_hash.cpp:116-133`) связывает
профиль и таблицу с конкретным хэшем: смена spec = несовместимые таблица/профиль/артефакт; seed/число head — только перегенерацией checkpoint.

## 4. Хранение таблицы: форматы, размеры, механика

### 4.1 Матрица форматов

Ширина 128, 160 003 584 строк; байты строки — `ngram_row_bytes` (SRC2
`src/ops/ple_inject/ngram_rows.cu:117-135`):

| Формат | Б/строку | Вся таблица | Декод (BF16 выход; у packed — одно округление nearest-even) |
|---|---|---|---|
| Bf16 | 256 | 40 960 917 504 B = 40.96 ГБ (38.2 GiB) | побайтовое копирование; кодирование checkpoint — референс и oracle |
| Fp8E4M3RowScale | 130 = width+2 | 20 800 465 920 B = 20.80 ГБ (19.38 GiB) | `e4m3(code) × scale(FP16)` |
| Iq4Nl | 72 = 4 × 18 | 11 520 258 048 B = 11.52 ГБ (10.73 GiB) | `d(FP16) × kvalues[nibble]` |
| Q8_0 | 136 = 4 × 34 | 21 760 487 024 B = 21.76 ГБ (20.27 GiB) | `d(FP16) × code(int8)` |
| **Q5_1** | **96 = 4 × 24** | **15 360 344 064 B = 15.36 ГБ (14.30 GiB)** | `d(FP16) × code5 + m(FP16)`; code5 = nibble + 5-й бит из `qh` |

Блок Q5_1 — 24 B на 32 значения: `d` (FP16), `m` (FP16), `qh` (u32, бит j = 5-й бит значения j),
16 байт nibbles (0..15 — младшие, 16..31 — старшие). Подтверждено в трёх местах: `src/core/qtype.h:107`
(`gguf_block_shape = {32, 24}`), `ngram_rows.cu:80` (`kQ5_1BlockBytes = 24`), `tools/artifact/formats.py:112`
(`GgufFormat("gguf_q5_1", 7, 32, 24)`); Python-референс — `dequantize_q5_1` (`gguf_blocks.py:430-447`).
**Не путать** `qtype.h:71` `GGUF_Q5_1 = 36` — ординал enum, не байты (KINOYU-QWEN4.md строка 128
читает неверно; не тиражировать). Q5_1 — только SRC2; у SRC1 — 4 формата (bf16/fp8_e4m3/iq4_nl/q8_0).

> **Единичная ошибка в наших документах (важно для T14).** «14.65 ГиB» в SPEC T14
> (`SPEC-qwen4.md:217, 222`), ADOPT-DECISIONS #9 (строка 37), KINOYU-QWEN4.md 449/557 — это
> 14 648 **MiB**, подписанное как GiB: 15 360 344 064 B = 14 648.75 MiB = **14.30 GiB**
> (KINOYU строка 134 сама пишет правильно: «14 648 МиБ»). Проверка приёма T14 «размер файла
> таблицы = 14.65 ГиБ ± 1%» калибрована с ошибкой ~2.4% и отклонит корректную таблицу —
> критерий пересчитать до прогона. «2.8× меньше файл» в той же строке ADOPT-DECISIONS —
> фактически 40 960 917 504 / 15 360 344 064 = **2.67×**.

### 4.2 Механика SRC1: mmap файла, gather, staging

SRC1 держит таблицу **в файле артефакта**: «она никогда не резидентна» (40.96 ГБ BF16 не влезает
в RAM) — таблица — второе маппингом файла, `NgramTable::gather` — memcpy нужных строк в host-staging
(`impl/ngram/table.h:5-8`, `table.cpp:182`); что живёт в RAM — решает OS page cache. `NgramRowStager`
(`table.h:89+`) носит хэш-контекст между вызовами; хэш-запись — `16 + 8·order + 16·heads` байт
(`ngram.py:48-49`). Артефакт в BF16 ≈ 53.74 ГБ (40 960 917 504 + 12 781 410 720 B; SUISHIXINGKONG-QWEN4.md).

Для нашего хоста (32 ГБ RAM): 40.96 ГБ BF16 **не влезает** ни в page cache, ни с payload
(11.91 GiB). Разовый 1×16 ГБ golden-прогон допустим (последовательное чтение, без
переиспользования); интерактив — нет: thrashing page cache, вытеснение экспертов/KV.

### 4.3 Решение: Q5_1 — целевой формат первого релиза (T14)

- **Q5_1 (96 Б/стр, 14.30 GiB)** — формат строк первого релиза: 2.67× меньше BF16, укладывается
  в бюджет 32 ГБ вместе с RamHot (4 GiB, §5) и page cache;
- **BF16 (40.96 ГБ) — только для oracle-проверок**: независимый FP64-декод, round-trip T14
  «в FP-допуске», golden-token сравнение; релизным форматом не является;
- путь GGUF-биндинга принимает в ngram-шарде только IQ4_NL / Q5_1 / Q8_0
  (`configure_ngram_gguf`, `qwen4_exp_gguf.py:1076-1090`): хранимые байты не меняются, таблица
  хэшируется as-is (`table_sha256`); BF16/FP8 на этом пути отсутствуют;
- Q5_1 — 5.5 бит/значение (IQ4_NL 4.5, Q8_0 8): ожидаемое падение точности ≤ у IQ4_NL — гипотеза,
  решают гейты T14/T15 (§7).

Рабочие шаги T14: расширение форматов `impl/ngram/table.{h,cpp}` на +Q5_1, Q5_1-декод в
`ngram_rows`-опе с точным oracle, Q5_1-кодирование в `ngram.py`-конвертере.

## 5. Техники SRC2, которые адаптируем (T04/T15)

### 5.1 NFNGHOT1 hot-row профиль и RamHot-резидентность

**Профиль генерируется из корпуса, а не поставляется статикой** (риск провенанса закрыт):
`ninfer-ngram-profile` (`apps/ngram_profile/main.cpp`) считает частоты строк по токенам корпуса — строка
зависит только от токена и предшественников, модель не запускается; `--evaluate` даёт долю held-out
row-reads, закрываемую лидирующими строками, при различных RAM-бюджетах. Файл: magic `"NFNGHOT1"` +
u64 rows + u64 fingerprint + u64 tokens + u64 count + u32 row ids (LE). Пайплайн: `ngram_profile_broad`
(корпус → профиль) → `ngram_profile_engine` (квалификация + held-out) → `ngram_profile_attach`
(прибавление к артефакту, все байты таблицы сохраняются) → `ngram_profile_publish` (только при
status=passed и совпадении sha256; профиль per-release, привязан к дигесту таблицы).

**RamHot** (`ngram_table.cpp:819+`): в anon-RAM резидентны лидирующие по профилю строки, сколько
влезает в бюджет, остальное — из файла; индекс ≈ 20.3 MiB, **бюджет по умолчанию 4 GiB**
(`qwen4_exp_core.cpp:295-354`): Q5_1 ≈ 44.5 млн строк ≈ **27.8% таблицы**, BF16 ≈ 16.7 млн ≈ 10.4%.
Без профиля режим не стартует (`--ngram-hot-profile PATH` или профиль из артефакта);
`check_ngram_profile` проверяет размер, fingerprint, дубли/диапазон (`ngram_profile.cpp:62-79`;
row id — u32, строки ≤ 2^32).

Для нашего рантайма (T15): профиль генерируем на собственном корпусе, прицепляем к артефакту (или путь),
включаем RamHot + `check_ngram_profile`; held-out покрытие от выбора корпуса — измеряемая величина (`--evaluate`).

### 5.2 Draft/verify prefetch на aux-потоке

`NgramDraftPrefetch` (`ngram_draft_prefetch.h`): собственные хэш-контексты (спекулятивные токены не
трогают committed-состояние), aux CUDA-поток; на завершённый шаг — device event + callback:
pinned-копия токенов, затем row-hints `prefetch`/`prefetch_verification` в table-reader.
`enqueue` граф-захватываемый (device I32 [batch]); верификационные hints — на **фактический**
верифицированный префикс; `join` обязателен до конца multi-stream capture. Эффект: латентность
disk-таблицы скрывается в draft-окне (ширина ngram-draft ≤ 63 при C=1, ≤ 15 при C>1, `docs/ngram.md`).

Для нас — **adapt**: в репо нет ngram-таблицы, prefetch нужен вход в draft-план `qwen3_6` (MTP/DFlash)
по порт-карте KINOYU (строки 506–508). Гейт T15: tok/s до/после (85K, 1 req, MTP5) > 0, иначе `[~]`; без race, стабильность CUDA-graph.

### 5.3 fadvise DONTNEED

`load_resident` (`ngram_table.cpp:803-817`): после загрузки всей таблицы в anon-RAM — `POSIX_FADV_DONTNEED`
по fd не-Direct сегментов: сбрасывает дублирующую копию в page cache, защищает `resident_`.
`POSIX_FADV_RANDOM` при open для не-Direct (:159), fadvise по офсетам (:341). Для нас — к RamHot на
32 ГБ хосте: горячие строки не должны жить в anon-RAM и page cache одновременно.

## 6. TP2 (T11): PLE на 2×V100

Позиция SRC1 (SUISHIXINGKONG-QWEN4.md, раздел TP2): хэш/staging — host-side, **реплицируются**:
«40GB mmap общий, без ранков» — page cache дедуплицирует чтения двух ранков. Гипер-connection стэк (в который
PLE инжектится) не rank-параллелен (allreduce-write), поэтому полный 2048-вектор нужен каждому ранку.

| Элемент | Вариант A: 8 head/ранк | Вариант B: репликация lookup |
|---|---|---|
| Host-чтение на токен | 8 строк (Q5_1: 768 Б) | 16 строк (1536 Б; дедуп через page cache) |
| Локальный расчёт | gather 8×128 → срез 1024 | gather 16×128 → весь 2048 |
| Коммуникация | allreduce 2048 (ранк держит свой 1024-срез, остальное нули; срезы не пересекаются, сумма = точная сцепка) | PLE-специфичных нет |
| Prefetch | `NgramDraftPrefetch` на свои 8 строк, host-контекст реплицирован | аналогично, на все 16 |
| Риск | лишний allreduce на токен (~4 KiB — пренебрежимо) | двойная host-полоса при холодном кэше |

**Решение — по замеру на 2×V100** (проверки T11): oracle PLE-TP2 (независимый наивный FP32/FP64),
parity с TP1-golden в допуске, decode tok/s варианта A и B. Разница не выходит за шум — берём более
простой (B, репликация), A помечаем `[~]` с причиной, путь удаляется (аксиома adapt: один выбор,
пересмотр только по замеру с датой и причиной).

## 7. Риски и открытые вопросы

1. **Точность Q5_1 против oracle** — T14: round-trip в FP-допуске + точный oracle; T15: tok/s
   до/после (85K, 1 req, MTP5) > 0, иначе `[~]`; 5.5 бит грубее Q8_0 (8 бит) — потеря ≤ IQ4_NL (гипотеза).
2. **Артефакт при добавлении форматов** — новый артефакт с новым дигестом (Q5_1 ≈ 28.14 ГБ
   против 53.74 ГБ у BF16); профиль прибавляется per-release без изменения байтов таблицы.
3. **32 ГБ page cache против 40.96 ГБ BF16** — для интерактива не рекомендуем; допустимы только
   разовые golden-прогоны. Бюджет в Q5_1: таблица 14.30 GiB + RamHot 4 GiB + payload 11.91 GiB
   ≈ 30.2 GiB — впритык: page cache остаётся ≈ 1–2 GiB, холодный старт без hot-строк уйдёт на диск.
4. **Провенанс hot-row профиля** — закрыт: генерация из корпуса (без запуска модели),
   fingerprint-привязка, `check_ngram_profile`; профиль генерируем сами, выбор корпуса — измеряемое решение.
5. **«14.65 ГиB» в SPEC/ADOPT/KINOYU** — ошибка единиц (§4.1): 15 360 344 064 B = **14.30 GiB**;
   критерий T14 пересчитать до прогона, иначе корректную таблицу отклонят.
6. **В репо нет ngram-пропозеров** — T15: `ngram_draft_prefetch` встраивать в draft-план
   `qwen3_6` (MTP5/DFlash); к проверкам T15 — отсутствие race и стабильность адресов CUDA-graph.

Сверено с: SRC1 `c6d0df7b` — `src/core/ngram_hash.{h,cpp}:76-182`, `src/targets/qwen4_exp/impl/config.h:32,75-95`,
`impl/variant.h:70-120`, `impl/ngram/table.{h:5-8,89-101,cpp:130-135,182,233-257}`, `include/ninfer/ops/ngram_rows.h`,
`tools/convert/qwen4_exp/ngram.py`; SRC2 `e227fb0a7` — `src/models/qwen4_exp/ngram_hash.h`,
`ngram_profile.{h,cpp:39-79}`, `ngram_table.{h,cpp:159,341,803-834}`, `ngram_draft_prefetch.h`,
`include/ninfer/model_enums.h:159-170`, `src/ops/ple_inject/ngram_rows.cu:80,117-155`,
`src/core/qtype.h:71,107`, `tools/artifact/formats.py:112`, `tools/convert/gguf_blocks.py:430-457`,
`tools/convert/qwen4_exp_gguf.py:1076-1149`, `src/runtime/engine/qwen4_exp_core.cpp:295-354`,
`apps/ngram_profile/main.cpp`, `scripts/pods/ngram_profile_*`, `docs/ngram.md`; наш репо —
`docs_qwen4/START/SPEC-qwen4.md:22,217-222`, `docs_qwen4/REFERENCE-FORK/ADOPT-DECISIONS.md:37`,
`docs_qwen4/REFERENCE-FORK/KINOYU-QWEN4.md:128-140,449,506-508,557`,
`docs_qwen4/REFERENCE-FORK/SUISHIXINGKONG-QWEN4.md` (раздел TP2, таблица VRAM).