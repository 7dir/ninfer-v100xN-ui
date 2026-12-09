# Qwen4-35B-A3B в форке kinoyu-ai/ninfer: разбор техник (REFERENCE-FORK)

Объект анализа: `qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git`, ветка `qwen4-35b-a3b-v100`,
tip `e227fb0a7` («faster Qwen4-35B-A3B decoding and drafting», 2026-12-07), 71 файл в tip,
+6295/−1161. Анализ только чтение (`git log/show`, файлы); в репозиторий kinoyu ничего не менялось.
Путь киную-файлов в таблицах — относительно корня этого репозитория.

Связь с нашей линией: киную — форк той же базы (Neroued/ninfer), что и наша `7dir__ninfer-v100xN-ui`
и порт suishixingkong; но у них архитектура `src/models/* + src/runtime/engine/*`, у нас —
`src/targets/qwen3_6/*` (общий рантайм). Раздел 10 — карта переноса на нашу структуру, раздел 11 —
сравнение с портом suishixingkong (он уже стоит на нашей архитектуре).

---

## 1. Резюме

- Киную поддерживают Qwen4-35B-A3B (`Qwen4ExpForCausalLM`, «форма Qwen3.8-Flash-Next») целиком:
  40 слоёв (30 Gated DeltaNet + 10 QSA), MoE 256×512/8+shared, 4-поточная гипер-связь, хэшированная
  n-gram PLE-таблица 160 003 584 строки, MTP-блок, Vision, TP, residency экспертов device/host/disk.
- Главная ценность для нас (V100) — **отдельный sm_70-уровень**: эмуляция примитивов Ampere
  (`sm70_emulation.cuh`), свой набор `src/ops/linear/sm70/` (FP16 TC-путь малых T, dp4a-путь ≤8
  колонок, широкий FP16-cuBLAS-путь), FP16 TC-ядро MoE, WMMA-индексер QSA с FP16-пул-ключами
  (125 TFLOPS против 15.7 FP32), SIMT FlashDecoding-слухающее окно для DFlash2, kSelectSlice=64
  (1M-контекст в 64 МиБ workspace вместо 1 ГиБ).
- n-gram таблица: любой декодируемый формат строк (BF16/FP8/IQ4_NL/Q8_0/**Q5_1**), диск-резидент
  построчно, hot-row профиль (RamHot), prefetch строк драфта на вспомогательном потоке; Q5_1 —
  14.7 ГиБ против 40.96 ГБ BF16.
- Эксперты: device-кэш слотов + host-резидент с doorbell-миссами под одним CUDA Graph + CPU-share
  (bit-for-bit), disk-стриминг (LRU/CLOCK, page cache), hybrid (кэш+DMA+CPU-воркеры).
- DFlash2-драфтер RadixArk (5 локальных слоёв, feature = attention_read из блоков [19,23,27,31,35],
  K=7, top-16 селектор, ring-lane контекст 40 МиБ/seq, CUDA Graph на seq) — на 2×V100 даёт
  **330–336 tok/s против 113 без драфта (≈3×)**, byte-exact.
- 1M контекст на 16 ГиБ: INT8 KV + host-RAM KV стриминг QSA-слоёв + слайсированный индексер;
  2×V100 TP2 до 512K, prefill ≈1.0–1.2k tok/s.
- Что **не переносить**: их `src/models/qwen4_exp`-рантайм/Engine-core, Program/Graphs/Plans-владение,
  `runtime/engine/qwen4_exp_core` — всё это чужой каркас; берём только ops/ядра/форматы/конвертер.

---

## 2. Геометрия Qwen4-35B-A3B

| Параметр | Значение | Источник (file:line) |
|---|---|---|
| Архитектура HF | `Qwen4ExpForCausalLM` / `Qwen4MoeForCausalLM`, text `model_type`: `qwen4_exp_text`/`qwen4_moe_text`/`qwen4_moe` | `docs/qwen4-35b-a3b.md:40,88`; `tools/convert/qwen4_exp.py` |
| Слои | 40: 30 GatedDeltaNet + 10 QSA (распределение — `layer_types`) | `docs/qwen4-35b-a3b.md:47`; `config.h:121` |
| hidden | 2048 | `docs/qwen4-35b-a3b.md:47`; `config.h:108` |
| Vocab | 248 320 | `docs/qwen4-35b-a3b.md:53`; `config.h:109` |
| Attention (QSA) | 16 Q-heads × 256 (head_dim 256), 2 KV-heads; M-RoPE 11/11/10, rope base 1e7, 64/256 dims | `docs/qwen4-35b-a3b.md:49-51`; `config.h:124-129` |
| GDN | 16 key / 32 value heads × 128, conv kernel 4 | `docs/qwen4-35b-a3b.md:48,52`; `config.h:137-142` |
| GDN output gate | `output_gate_type` = "sigmoid" (release) или "silu" | `docs/qwen4-35b-a3b.md:94`; `config.h:135-137` (`gdn_gate_silu`) |
| MoE | 256 экспертов × 512, top-8, shared expert 512 | `docs/qwen4-35b-a3b.md:48`; `config.h:149-152` |
| Hyper-connection | `hc_count` 4, `hc_lowrank` 256, ширина stack 4×2048 = 8192 | `docs/qwen4-35b-a3b.md:47`; `config.h:157-158` |
| PLE (n-gram) | слой [2] (1-indexed), embedding 2048 = 16 ngram-heads × 128 (8 на порядок, ngram_size 3), ngram_vocab_size_base 10 000 000, таблица 160 003 584 строки | `docs/qwen4-35b-a3b.md:50-52`; `config.h:160-166,185-191` |
| Indexer (QSA) | 4 heads × 128, 1 key head, compress 4, budget 2048 (→ ≤2048 токенов на QSA-шаг) | `docs/qwen4-35b-a3b.md:51-52`; `config.h:130-133,192-194` |
| MTP | 1 слой: QSA-слой с indexer + MoE (в release — 256 экспертов), state = остаточный стек (4 потока) | `config.h:197-204`; `src/models/qwen4_exp/dflash2.h`; `docs/qwen4-35b-a3b.md:60-66` |
| DFlash2 drafter | 5 локальных causal-слоёв, H 2048, inter 6144, 16/2 heads × 128, target-блоки [19,23,27,31,35] (0-indexed), S 2048, theta 1e7, conv 2 tap g16, селектор top-16 rank 256 | `docs/maintainer/dflash.md:378-416`; `src/models/qwen4_exp/dflash2.h` |
| Vision | 27 блоков × 1152, patch 16 → 2048 | `docs/qwen4-35b-a3b.md:64-66` |
| Контекст | 1 048 576 (native), KV в INT8 | `docs/qwen4-35b-a3b.md:44,55-58` |
| Loop-адаптер | опциональный `loop`-компонент (passes, gate-таблицы) — у release отсутствует | `config.h:73-105,170-183` |

Валидация в конвертере (`tools/convert/qwen4_exp.py`, таблица приёмки `docs/qwen4-35b-a3b.md:88-98`):
MoE hidden 2048 обязан иметь hc_lowrank 256 / hc_count 4 / 16 Q×256 / 2 KV / GDN 16k/32v×128 conv4 /
indexer 4×128, 1 key head, compress 4, budget 2048 / `num_experts` 8–512 (release 256) top 8 /
intermediate 512 / shared 512 / `ple_layer_ids` пустые или ровно один GDN-слой (release — второй) /
16 ngram-heads × 128. GGUF-матрицы F32 хранятся как BF16 (роутеры, GDN-конволюции, 22 478 848
значений) — `docs/qwen4-35b-a3b.md:99-110`.

Принятые форматы: нативные `qwen3_8_flash_next` / `qwen3_8_flash_next_q8` (disk-resident + TP) и
Unsloth GGUF (UD-IQ1_S 10.10 ГиБ, UD-IQ4_XS 20.15, UD-Q4_K_M 23.11, Q8_0 36.67 ГиБ).

Чат-шаблон (`docs/qwen4-35b-a3b.md:60-78`): system-сообщение
`Reasoning effort is set to xhigh|high|low|off.`; закрытый ход `<think>R</think>C` (tool-вызовы
сразу после C), ответ начинается `<think>` (thinking off — промпт оканчивается `<think></think>`).

---

## 3. Состав `src/models/qwen4_exp/` (компоненты)

| Компонент | Файлы | Назначение | Контракт / ключевое |
|---|---|---|---|
| Конфиг | `config.h:1-224`, `config.cpp` | Геометрия + приёмка | `TextConfig` (`config.h:107-195`), `MtpConfig` (`:197-204`), `DFlash2Config = qwen3_5::DraftConfig` (`:206-208`), `parse_text_config` бросает `ArtifactError` с именем поля |
| Модель/веса | `model.h` (402 стр.), `model.cpp` (1805 стр.) | Биндинг тензоров, TP-сплиты | TP: GDN key-heads + QSA KV-heads + routed experts шاردятся, гипер-связь реплицируется (`default_tensor_split` пропорциональна скорости); `joint_piece()` склеивает `index_query`+`index_key` в один contiguous-реплик → один `linear_together`-запуск вместо двух GEMV + двух memcpy; TP-шардированный proposal head: `row_ends` по 128 строк + `split_shares` → прямой top-16 на шардованном vocab |
| Исполнитель | `executor.h` (26 КБ), `executor.cpp` (10248 стр.) | Графы, residency, KV | Декод/verify/драфт-цепи device/host-экспертов — CUDA Graph (граф на сегмент последовательных слоёв одного устройства, общий для seq); `max_logit_rows()` (ранее фикс 512); KV/indexer-резидентность подбираются под оставшуюся VRAM; device-модели, чей max_context KV не влазит, — стриминг sparse-attention KV из pinned host (`ops/kv_stream.h`); FP16-пул-ключи индексера когда FP32 давит VRAM или Volta ≥128K; после загрузки весов — сброс OS page cache артефакта (`fadvise`) до аллокации RAM ngram-таблицы |
| Эксперты: кэш | `expert_cache.h/.cpp` | Device-слот-кэш на pinned-host банках | Таблицы базовых указателей на device на проекцию; tier-свопы; decayed route-счёты; rounds: загрузка самых запрашиваемых миссов, выгрузка наименее; spread на side stream; routing profile prefill; `admit`/`admit_free`; `lend`/`reclaim`/`give_back` (loan широких вызовов) |
| Эксперты: миссы | `expert_misses.h` (203 стр.), `expert_misses.cu` (1682 стр.) | Обслуживание промахов | Ядро расщепляет (token,expert) на cached/missing; narrow (≤`kNarrowMissTokens`) — миссы в pinned host через doorbell без host-sync → **весь проход один CUDA graph**; host-поток (keep_alive spin → ms sleep) копирует мисс в staging (или `admit` в слот) copy engine'ом, или считает на CPU из RAM/файла (CPU-эксперт не ходит в шину, слот не занимает; векторные произведения CPU bit-for-bit); wide: ≤`kGgufMoeVectorPairs` — векторные, иначе matrix-ядро; миссы wide в раундах, половина staging перекрыта; CPU-доля ≤`kCpuMissTokens`; `route_bias()` — смещение роутера к кэшированным блокам |
| Эксперты: диск | `expert_stream.h/.cpp` | Disk-resident | Per-rank device-пул слотов, LRU/CLOCK, page-locked staging-кольцо (2 половины: одна заполняется, другая копируется), multi-read через OS page cache, `own_pool` для MTP-экспертов, `release_others` на последнем чанке prompt-span, `grow()` один раз, disk mirror нечётных stripes |
| Эксперты: гибрид | `hybrid_experts.h/.cpp` | Кэш+DMA+CPU | Program-владеемый кэш + bounded DMA + CPU-воркеры (`ops::moe_expert_cpu`), capturable CPU-supervisor exchange, авто-кэш ≈ половина свободной VRAM |
| Чтение | `read_pool.h/.cpp` | N-поточные batch-чтения | Индексированные чтения из файла |
| N-gram: хэш | `ngram_hash.h/.cpp` | Константы + row ids | См. раздел 4 |
| N-gram: таблица | `ngram_table.h/.cpp` (1150 стр.) | Читатель строк | См. раздел 4 |
| N-gram: компонент | `ngram_component.h/.cpp` | Артефакт-компонент `ngram` | Отдельный digest-именованный артефакт (`--ngram-table`) или внутри модели |
| N-gram: профиль | `ngram_profile.h/.cpp` | Hot-row профиль | `NFNGHOT1`: u64 rows, fingerprint, tokens, count, u32 row ids; RamHot residency держит лидирующие строки в RAM под бюджетом |
| N-gram: prefetch | `ngram_draft_prefetch.h/.cpp` | Prefetch строк драфта | На aux stream, capturable join |
| DFlash2 | `dflash2.h` (119 стр.), `dflash2.cpp` (25 КБ) | Drafter | См. раздел 7 |
| Engine-ядро | `src/runtime/engine/qwen4_exp_core.cpp` | Обвязка Engine | До 64 запросов, один batched decode-шаг между prompt-чанками; `--expert-residency host|disk`, `--expert-dma-share`, `--ngram-residency ram|disk`, `--spec mtp|dflash2` |

---

## 4. N-gram PLE: формат, хэш, кванты, prefetch

### 4.1. Хэш (`src/models/qwen4_exp/ngram_hash.cpp`)

- Спецификация: `NgramHashSpec {vocab_size, ngram_size, heads_per_ngram, ple_layer_index, vocab_base, divisible_by, seed}`.
- Мультипликаторы: на позицию `i` окна (newest first) — `m_i = 2*(splitmix64(seed + 10007*ple_layer_index + 0x9E3779B97F4A7C15*(i+1)) % half) + 1`, где `half = (INT64_MAX / vocab_size) / 2` (нечётные, < vocab).
- Rolling: `mixed = window[0]*m0 ^ window[1]*m1 ^ ...` по порядкам 2..`ngram_size` (каждый порядок — свой h-словарь).
- Head h берёт (global_head+1)-е **простое** ≥ `vocab_base + h*…`: перескок head-ов —
  `ple_layer_index*(ngram_size-1)*heads_per_ngram`; простые находятся детерминированным Miller-Rabin
  (первые 12 баз) — воспроизводимо без внешних библиотек.
- `row = mixed % head_vocab[head] + head_offset[head]`; `head_vocab` — простые, таблица выравнивается
  по `divisible_by` (rows — 160 003 584).
- `ngram_hash_fingerprint` — FNV-1a 64 по LE-u64 констант: чем профиль/таблица идентифицирует свой хэш.
- EOS: последовательность начинается после `order-1` EOS-токенов; EOS-предшественник «обрезает» всех
  более старых до EOS (`NgramContext`).
- Qwen4-35B-A3B: ngram_size=3, 8 heads/порядок → 16 heads, ширина головы 128.

### 4.2. Форматы строк (`include/ninfer/ops/ngram_rows.h`, `src/ops/ngram_rows.cu`)

`NgramRowFormat` — любой декодируемый формат при одинаковых (rows, width):

| Формат | Байт/32 значения | Структура |
|---|---|---|
| Bf16 | 2w | plain |
| Fp8E4M3RowScale | w+2 | row-scale |
| Iq4Nl | 18 | 4 бит/зв + scale/qs |
| Q8_0 | 34 | 32×i8 + 2B d (+2 служебных) |
| **Q5_1** | 24 | FP16 d, FP16 m, 4B qh, 16B qs; `value = d*(lo\|hi\|((qh>>i)&1)<<4)) + m` |

Ширина — кратна 32, ≤256; oracle — FP64-декод. **Q5_1** (tip `e227fb0a7`): `src/core/qtype.h`
`GGUF_Q5_1=36` ({32,24}); `tools/artifact/formats.py` `GgufFormat("gguf_q5_1", 7, 32, 24)`;
`tools/convert/gguf_blocks.py` — векторизованный `dequantize_q5_1`; 4 блока Q5_1 = 128 значений.
`ngram_rows.cu` (+31 в tip) — байты строки Q5_1 + dispatch-ядро.

Размеры таблицы Qwen4 (160 003 584 строки × 128): BF16 40.96 ГБ; IQ4_NL 72 Б/стр = 10.73 ГиБ;
**Q5_1 96 Б/стр ≈ 14 648 МиБ** (14.4 ГиБ); Q8_0 136 Б/стр = 20.27 ГиБ.

### 4.3. Резидентность и reader (`ngram_table.cpp`)

- По умолчанию **disk, построчно** из файла артефакта (маппинг; OS page cache решает, что живёт в RAM).
- Режимы чтения: Buffered / Direct / Mapped; depth 64; дедупликация batch-адресов (radix sort);
  RAM-бюджет; **RamHot** — hot-row профиль (`ngram_profile.h`, `NFNGHOT1`): держит в RAM лидирующие
  строки под бюджет (профиль строится корпорусом, `ninfer-ngram-profile`).
- Отложенный prefetch + latency-гистограмма.
- `load_resident()` (RAM-резидент): после полной загрузки в RAM — `posix_fadvise(fd,0,0,POSIX_FADV_DONTNEED)`,
  чтобы сбросить **дублирующую** копию в OS page cache.
- Лoader отвергает таблицу с другими хэш-константами/rows/width (сравнение с выведенными);
  любой формат строк из 4.2 допустим.
- Prefetch драфта (`ngram_draft_prefetch.*`): строки, адресованные токенами драфта/verify,
  читаются на aux stream (capturable join) — скрывает latency disk-таблицы в окне draft-раунда.

### 4.4. Внедрение PLE

PLE-вектор (2048) добавляется **до** блока 2 (1-indexed); `ngram_embed_rows` декодирует 16 строк
token-адресов в embedding. Для драфта: строки prefetch'ятся до раунда (4.3).

---

## 5. Пайплайн стриминга экспертов (подробно)

Три режима residency (`--expert-residency`): `device`, `host`, `disk` (+ `hybrid`).

**device** — вся банка на VRAM (256×3×2048×512 ≈ 3.2 ГБ в Q8_0; меньше в IQ4_XS).

**host** — банки в pinned host; device держит **пул слотов** (`ExpertCache`):
1. Ядро MoE (`moe_experts` / `expert_misses.cu`) за раунд собирает маршруты, расщепляет на
   cached (слот есть) / missing.
2. **Narrow-путь** (≤`kNarrowMissTokens` миссов): ядро пишет список миссов в pinned host через
   **doorbell** (event-синхронизация без host-sync) → весь проход (роутер + MoE + обслуживание)
   укладывается в **один CUDA Graph**.
3. Host-поток обслуживания: spin (keep_alive) → переход в ms-sleep; по doorbell копирует мисс в
   staging copy engine'ом (или `admit` — сразу в слот) либо **считает на CPU** из RAM/файла:
   CPU-эксперт не пересекает шину, не занимает слот; векторные произведения CPU совпадают с
   GPU bit-for-bit (поэтому byte-exact при смешании).
4. **Wide-путь**: миссы обслуживаются в раундах, половина staging перекрыта;
   ≤`kGgufMoeVectorPairs` пар (token,expert) — векторные ядра, иначе matrix; CPU-доля ограничена
   `kCpuMissTokens`.
5. `route_bias()`: роутер получает смещение в пользу блоков, уже в кэше (не меняет топ-8, но
   предпочитает кэшированных при равенстве).
6. `lend`/`reclaim`/`give_back`: широкие вызовы могут «взять в долг» чужие слоты; decayed
   route-счёты определяют, кого выгружать.

**disk** — `ExpertStream`: per-rank device-пул слотов (одна device-аллокация на устройство),
LRU/CLOCK-эвкция, page-locked staging-кольцо из двух половин (одна заполняется, вторая копируется),
чтения идут через OS page cache (multi-read); `own_pool` у MTP-экспертов (свой пул, не вытесняет
текстовых); `release_others` на последнем чанке prompt-span; `grow()` один раз.

**hybrid** (`HybridExperts`) — program-владеемый кэш + bounded DMA + CPU-воркеры
(`ops::moe_expert_cpu`), capturable CPU-supervisor exchange; размер авто-кэша ≈ половина
свободной VRAM.

**GGUF-MoE-операция** (`src/ops/moe_experts/moe_experts_gguf.cu`, +359 в tip):
- обобщение на формы: `moe_experts_gguf_workspace_bytes(tokens, scaled, hidden)`; `Shape g =
  hidden==0 ? kFlashNext : shape_of(hidden)` (вторая геометрия для dense Qwen4 2560 — `LatentMoe`);
  `pairs = tokens * g.top`.
- `shared_width_supported(w)` ∈ {640,512,384,320,256,128}; `shared_decodes()` — fused-ядра декода,
  если shared-ширина поддержана + gate/up фузятся + down-строки целыми блоками.
- `sum_words` группы = (pairs+tokens)×(width/32).
- `run_shared()` разорвана: `run_shared_up` (gate/up + middle-кванты) исполняется **на side stream
  поверх роутера** (зависит только от входа) через `moe_experts_gguf_decode_open_part(m, with_shared,
  banks, workspace, stream, side)`: `cudaEventRecord(side.fork, stream)` → shared gate/up «за»
  роутером; `run_shared_down` (`store_fixed`/`overwrite_fixed`) по prepared shared middles.
- `prepare()` получил `expert_begin/expert_end` — **TP-срез экспертов** (каждый ранг держит свой
  диапазон банки).

Эффект на 3090 (host vs device эксперты, 65 130 prompt, `docs/qwen4-35b-a3b.md:449`): −15..18%
декода, но позволяет 1M контекст (см. раздел 9).

---

## 6. V100 / sm_70: работа по коммитам

Аксиома `AGENTS.md`: «sm_70 (Tesla V100, только CUDA 12.x; собственные small-T, attention и
prompt-пути поверх эмулированных Ampere warp-примитивов)», «константа тюнинга из upstream —
гипотеза, пока не измерена на конкретной карте». Встроенный V100 device profile
(`a7efaf854`); пакет `cuda12.9` таргетит `70;75;80;86;89`.

### 6.1. Таймлайн (старое → новое)

| Коммит | Файлы | Что сделано |
|---|---|---|
| `a7efaf854` | profile | Встроенный V100 device profile (без внешнего json) |
| `2d69547a0` | kernels | Хранить BF16 за пределами диапазона FP16 (BF16-пары не теряют range) |
| `aefdcdee` | decode | Обмен partials декода low-latency словами (не плаваками) |
| `12aaf40cc` | TP | Tensor-ранги с position-split (разрез по позициям, не по слоям) |
| `b93b6c4f4` | TP | Делить **каждый** слой по TP-устройствам |
| `e26ebcdb7` | prompt | Выбрасывать prompt-piece'ы досрочно (память) |
| `5756e19fc` | TP | Доли Volta-рангов panel-layout проекций |
| `d1b6fc2e9` | build | Наборы arch на family путей; PTX под один arch |
| `8028165b4`/`481521a55`/`e9643c32f` | shapes | Туринговые 64 KiB-формы SMEM; `kv bf16p` на Volta |
| `a696ea225` | attention | Один far-field group Volta = один блок |
| `3dd396af3`/`687b60a01` | docs | V100-скоринг |
| `e933a55c4`/`00d1a8a60` | profiles | Device profiles |
| `0a88d2342` | 74 файла, +5836 | **feat: sm70 V100 build** — см. 6.2 |
| `68e65f132` | 4 | K-сплит по 2 warp; Q8 attention input без workspace |
| `ba98d6642` | 8 | **T2-integer-путь** (dp4a) ≤8 колонок для verify |
| `117a1afc0` | 8 | Decode-attention под CTAs, которые Volta держит; cuBLAS под graph capture; bound GGUF workspace |
| `67778bed6` | 6 | Один slab FP32-planes; широкие проекции по 8 192 колонки |
| `6428248fb` | 1 | 32 KV-dims за проход, combine по банкам |
| `c5f855ba3` | 1 | BF16 combine в своём layout |
| `a304be7c2` | 25, +383 | **FP16 TC MoE** (`ggml_bridge_sm70.cuh`) |
| `f4ef85e63` | 10 | Проекции слоя от одного входа — вместе |
| `20a1b58f0` | 4, +515 | Prompt sparse attention на TC |
| `fef7a8e52` | 1 | qsa_indexer: FP32 FMA-тайлы (Volta) / TF32 (A100) |
| `e227fb0a7` | 71, +6295 | **tip**: Q5_1, DFlash2-Qwen4, Volta WMMA индексер, SMEM Hyper-connection, sliding window, TP-детали — см. 6.3 |

### 6.2. `0a88d2342` — фундамент sm_70

- `src/ops/common/sm70_emulation.cuh` (144 стр.): заменяет отсутствующие на Volta примитивы
  (нет cp.async, ldmatrix, m16n8 `mma.sync`, integer TC) эквивалентами из shuffle/SMEM/FP32 FMA/dp4a;
  **воспроизводит PTX fragment layout** эмулируемой инструкции — register bookkeeping вызывающих
  не меняется:
  - `ldmatrix`/`ldmatrix_trans`: тред 8i+r называет строку r матрицы i; слова через
    `__shfl_sync` + `lds32` (row = lane/4, cols = 2(lane%4), 2(lane%4)+1);
  - `mma_m16n8k16_f16acc` (FP32-accumulate, один раунд), `mma_m16n8k8_f16` (FMA + shuffle, 4 j-passes),
    `mma_m16n8k32` i8→s32 через dp4a (k = 4j..4j+3 и 4j+16..4j+19, точное целочисленное накопление).
  - `NINFER_SM70_DEVICE` при `__CUDA_ARCH__ < 750`; зависит от `pre_sm80.cuh`.
  - Горячие prefill/attention-пути получают **собственные** маршруты (не эмуляцию).
- `src/ops/linear/sm70/` — семья путей линейных операций (введены в этом коммите):
  - **`sm70_small.cuh`** (725 стр.) — small-T FP16 TC-путь: warp владеет 32-строчным тайлом
    (`kSmallTileRows=32`), `mma.m8n8k4`, четыре 8×8×4 на quad-пару; B-фрагменты активации
    **зеркальные**; веса каждой строки lane декодирует **напрямую в A-фрагменты (без SMEM-веса)**;
    warp-ы берут K по очереди `kUnroll`, partials суммируются в SMEM; row-split-коды входят
    без масштаба (точные маленькие ints в FP16), масштаб группы — в конце группы;
    **порядок точек P8 = 0,4,1,5,2,6,3,7** — одна LOP3/PRMT переносит 16-битную пару в FP16-пару
    (1–2 инструкции на пару весов); активации хранятся в том же порядке
    (`convert_activation_p8` — prepared FP16-плоскость); `kSmallWarps=8`,
    `kSmallWideWarps=16`, `kSmallChunk=64`.
  - **`sm70_integer.h`** — integer small-T: T2-веса × int8-активации через **dp4a**
    (у Volta нет integer TC); для 1–2 колонок FP16-TC-путь тратит расширяющие HMMA-шаги, dp4a —
    4 ternary на инструкцию, ограничен потоком весов; **≤8 колонок** (`kIntegerMaxTokens=8`,
    верификация ≤7 драфтов) dp4a на 10–35% быстрее FP16-пути (`sm70_integer.cu`); активации
    квантуются один раз на вызов (FP16-rounded scale на (column, 64-группа), 16-значные блоки
    в 2-битном поле T2-codeword в порядке байт `integer_prepare`).
  - **`sm70_project.h`** — широкие проекции любого dense-формата через FP16-cuBLAS путь
    (`sm70_gemm`) с fused epilogue'ами Linear: `Destination` {BF16-плоскость, диапазон строк,
    store/accumulate residual, флаг `fp32` = частичная сумма TP-ранга}; `kMaxDestinations=4`;
    SwiGLU по паре [gate;up]; **`kWideColumns=8192`** — prompt-чанк за один проход (Vision-patch'и —
    в нескольких), ограничивает FP16-активации + FP32-плоскость произведений.
  - плюс `sm70_dequantize.cu/.h`, `sm70_epilogue.cuh`, `sm70_gemm.cu/.cuh/.h`.
- `gguf_linear.cpp` (+79), `linear.cpp` (+65) — выбор пути по device tier;
  `qsa_indexer` (+36), `prompt.cu` (+33), `prompt_i8_fast.cuh` (+5) — Volta-маршруты;
  `qwen3_5/storage_trades.cpp` (+74).

### 6.3. Tip `e227fb0a7` — детали по файлам

- **`src/ops/moe_experts/ggml_bridge_sm70.cuh`** (новая): MoE-матричное произведение на sm_70 —
  **FP16 tensor cores** (`mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32`, пик 2× dp4a) вместо
  dp4a. Активация — FP16-плоскость парных колонок в routing-порядке, каждая колонка
  power-of-2-масштабирована (max < 2^15), обратный коэффициент на произведениях → range BF16 +
  точность FP16 (`quantize_moe_matrix_activation`). CTA владеет 128 строками одного эксперта ×
  колонный тайл 16/32/64 пар (MoeRouting tile-списки); lane декодирует GGUF-слайсы своей строки
  (32 значения) сразу в A-фрагменты (без SMEM-веса); зеркальные B-фрагменты; активационный тайл
  в SMEM по 128 K-значений; `kWarps=4, kRows=128, kStep=128, kStride=272` (272 Б — выравнивание
  16-B store'ов и разнесение half-warp-колонок по банкам); `load_32b_a2()` — 32 Б с 2-byte-aligned
  адреса. **Q5_K fast path**: `kStep=128` = половина 256-значного блока (4 слайса) — dm+qh один
  раз на step, ql один раз на пару слайсов.
- **`ggml_bridge_vec.cuh`**: кооперативная загрузка слайсов Q5_K (warp-masked loads
  `0xFFu<<(threadIdx.x&24)`, per-thread qh-слово, свои `ql[u&1]`); `kVecStaticK2048` для Q8_0
  (у Qwen4 все Q8_0-матрицы K=2048 → сборка только KS=2048); decode 34-байтного Q8_0 блока —
  **5 выровненных 64-битных загрузок, валидные при каждом 2-byte phase** (никогда не пересекают
  8-byte границу аллокации), funnel-shift de-interleave со сдвигом 0/16/32.
- **`src/ops/linear/hyper_connection.cu`** (+1317): SMEM-tiled **Split-K Q8_0 down/inject GEMV**
  для `kLowrank==256` (hidden 2048, ширина 8192): `kDownQ8SmemSplits=8`; последний CTA группы из 8
  строк детерминированно редюсирует `split_partials` по atomic-счётчику `group_done`;
  coalesced SMEM-staged dp4a up+mix; крошечный per-warp staging (~2–4 КиБ/CTA против 34.8 КиБ) →
  высокая occupancy на Volta; precomputed `low_q`/`low_d` Q8_0 низкорангового входа; широкий путь
  — FP16 на Volta TC; `__CUDA_ARCH__<800` bf16-unpack варианты.
- **`src/ops/sparse_attention/qsa_indexer.cu`** (+531): `qsa_volta_wmma_score_kernel` — FP16 TC
  prompt-тайл 16 токенов (64 query-строк) × 64 блока на 256-тредный CTA, **`wmma m16n16k16`
  FP16→FP32: 125 TFLOPS против 15.7 FP32 FMA** (≈8×); **FP16-пул-ключи** (`PooledT=__half`,
  uint2-загрузки) — половина bandwidth ключей; маршруты `ScoreRoute {Scalar, Narrow, Wide, Tensor,
  VoltaWmma}` — VoltaWmma от `kVoltaMinTokens=16`, если fp16_pooled && tier Volta;
  **`kSelectSlice=64`** — выбор промпта слайсами по 64 query (ограничение workspace: 1M контекст —
  64 МиБ против 1 ГиБ для 1 024 query, без изменения точности); threading `token_offset`;
  multi-token persistent block-stride скорер c grid.x ≤ `kMaxScoreCtas` — декод 1..8 токенов не
  диспатчит десятки тысяч CTAs.
- **`src/ops/softmax_attention/sparse_attention.cu`** (+78): `kSplitTokens` 8→16; BF16→float2 на
  `<sm_800` через битовые сдвиги (`u<<16` / `u&0xFFFF0000`); uint4-векторизованные KV page-загрузки
  (`kVecsPerRow=kHeadDim/8=16`) c `__ldcg`; early exit Split && begin≥total.
- **`src/ops/common/candidate_topk.cu`** (+214): sorted-insert с развёрнутым bubble; средняя
  BF16-часть 16B-выровнена как uint4 strided `kBlock*8`; новый параметр **`row_offset`** →
  TP-шардированный vocab: прямой top-16 на ранге без полного logits-тензора.
- **`src/ops/ngram_rows/ngram_rows.cu`** (+31): Q5_1-байты строки + dispatch-ядро.
- **`src/ops/moe_experts/moe_experts_gguf.cu`** (+359): см. раздел 5 (формы, side-stream shared,
  TP-срез `expert_begin/end`).
- **`src/ops/softmax_attention/sliding_window/kernel.cuh`** (новый, 398 стр.): окно DFlash2
  по ring-lanes: `SlidingWindowAttentionPolicy<G>` — `slot = position & window_mask` (ring),
  `allow_context: key >= query - window_mask`, `context_index` → tile+d+`kContextQueryHeadDim×slot`;
  `sliding_window_attention_split_partial_kernel<G, Tokens, WarpsPerCta, KeyBlock, DirectOutput>`
  (PDL `pdl::enter_streaming()`, flash-split по lanes); **Volta-native**
  `sliding_window_attention_sm70_split_partial_kernel` (строка 99): «избегает pre-sm80 BF16 MMA /
  ldmatrix» — SIMT-точки через `swa_sm70_unpack_bf16x8` (uint4 → 8 float через
  `__uint_as_float(v.x << 16)`) + `swa_sm70_subwarp8_sum`, uint4-загрузки q/k/v; `launch.cu`:
  `volta = current_device_tier() == DeviceTier::Volta` выбирает sm70-ядро.
- **`src/ops/common/sm70_emulation.cuh`** (до 144 стр.) + `mma.cuh` (+52) +
  `rowsplit_a8_mma.cuh` (+15).
- **`src/runtime/engine/qwen4_exp_core.cpp`**: сброс OS page cache артефакта, когда веса
  device-resident (до аллокации RAM ngram-таблицы + host KV-пула — хосты 48–64 ГиБ); выбор
  KV/indexer-резидентности под остаток VRAM; авто-стриминг sparse-attention KV из pinned host
  у device-моделей, чей max_context KV не влазит (FP16-пул-ключи индексера когда FP32 давит VRAM
  или Volta ≥128K); `max_logit_rows()` (вместо фикс 512).
- **`src/models/qwen4_exp/model.cpp`**: `one_object(reader,a,b)` + на ранге ≠0 склейка
  `index_query`/`index_key` через `b.joint_piece(idx_parts, rank)` в один contiguous-реплик —
  «чтобы `ops::joins` фузил их в один `linear_together`-запуск вместо двух GEMV и двух
  `cudaMemcpy2DAsync` на QSA-слой»; `bind_proposal(..., tensor_split)` — TP-шардированный
  proposal head: `row_ends` каждые 128 строк, `out.head_rows = split_shares(...)`, per-rank
  `b.piece(..., row_piece(...))` (включает `head_topk_` прямой top-16 на шардованном vocab).
- **`tools/artifact/device_profiles.json`**: у V100 добавлен маршрут
  `"gguf_moe_up/q5_k": [[2, ""], [4, "cooperative"]]`.
- **`src/models/qwen4_exp/dflash2.cpp`** (tip): `project()` — Volta small-column путь;
  `materialize()` — fused rmsnorm+quantize в GGUF vector format при columns ≤8 &&
  `rmsnorm_quantize_supported` && uniform gguf_vector_input; `propose()` — `head_topk_`
  (шардированный прямой top-16) против `head_`→logits→`candidate_topk`; селектор берёт
  `hidden_q_ptr`; `workspace_bytes` `c_small = min(c, 8)`.
- **`src/models/qwen4_exp/ngram_table.cpp`**: `load_resident()` c `posix_fadvise(DONTNEED)`.
- **`src/core/qtype.h`**, **`tools/artifact/formats.py`**, **`tools/convert/gguf_blocks.py`**: Q5_1.
- Прочее: `launcher/argmax.cu` (+124), `launcher/rmsnorm.cu` (+51), `sigmoid_gate_mul`,
  `gguf_linear.cpp` (+18), `linear.cpp` (+39), `rmsnorm.cuh` (+16), `model.h` (+5),
  `executor.h` (+17), тесты.

### 6.4. Измерения V100 (`docs/qwen4-35b-a3b.md:609-639`, 2×V100, INT8 KV)

| Сценарий | effort | ctx | spec | prefill tok/s | decode tok/s | accepted | byte-exact |
|---|---|---:|---|---:|---:|---:|---|
| long_decode_aime26_01 | high | 1024 | none | 1.05k | **113.1** | — | baseline |
| long_decode_aime26_01 | high | 1024 | mtp (d=2, min_p=0.5) | 1.00k | 136.5 | 2.13 | — |
| long_decode_aime26_01 | high | 1024 | dflash2 (d=7, min_p=0.6) | 1.23k | **335.6** | 6.05 | 100% |
| long_decode_aime26_01 | high | 1024 | dflash2 (d=7, min_p=0.6, INT8 KV) | 1.22k | **330.3** | 6.03 | 100% |
| scenario_code_python | high | 512 | none | 997.1 | 114.4 | — | baseline |
| scenario_code_python | high | 512 | mtp (d=2, min_p=0.5) | 999.2 | 167.0 | 2.09 | — |
| scenario_code_python | high | 512 | dflash2 (d=7, min_p=0.6) | 995.9 | **192.1** | 2.80 | 100% |
| scenario_code_python | off | 256 | none | 993.7 | 113.9 | — | baseline |
| scenario_code_python | off | 256 | dflash2 (d=7, min_p=0.6) | 1.00k | **213.0** | 3.45 | 100% |
| text_code_review | high | 512 | dflash2 (d=7, min_p=0.6) | 752.4 | **198.7** | — | — |
| scenario_story_en_mystery | high | 512 | none | 1.05k | 114.7 | — | baseline |
| scenario_story_en_mystery | high | 512 | dflash2 (d=7, min_p=0.6) | 1.05k | **157.9** | 2.15 | 100% |

Sвободная VRAM с DFlash2 d=7: 530.1 МиБ (INT8 KV) / 426.1 МиБ (BF16 KV) на 16 ГиB-карте.
**2×V100 TP2 до 512K контекста** (KV 10.24 ГиБ в pinned host): prefill ≈1.0–1.23k tok/s.

---

## 7. DFlash2 drafter (Qwen4-35B-A3B)

Источник: `docs/maintainer/dflash.md:378-416` (полностью), `src/models/qwen4_exp/dflash2.h/.cpp`,
`docs/qwen4-35b-a3b.md:467-488`.

### 7.1. Модель (RadixArk, HF release)

- SGLang release: `RadixArk/Qwen4-35B-A3B-Dflash2`, BF16 safetensors, **790 МБ**.
- **5 локальных causal-слоёв** (всё — «local», без глобального внимания на контекст):
  H 2048, intermediate **6144**, 16 Q / 2 KV heads × 128.
- Кондиционируется на features **target-блоков [19,23,27,31,35]** (0-indexed — 5 из 10
  attention-блоков, один на «группу» GDN-блоков), окно **S = 2048** последних позиций.
- Feature = **`attention_read`**: блок l+1 читает 4 потока гипер-связи (PLE исключена) —
  победа в ablation на 3090 (UD-IQ4_XS, greedy, K=7): code no-thinking / AIME 2026 #1 thinking:
  attention_read **3.95 / 5.89** accepted против stream_mean 2.47 / 4.26, single stream 1.38–1.72,
  final-mixer read 2.57 / 4.85, mean l-1/l+1 2.29 / 3.65–4.35, own-block 1.91 / 3.06.
- Conv: dynamic grouped, **2 tap, group width 16**, per branch.
- Селектор кандидатов: предшественник/последователь codebook, **rank 256, top-16 greedy walk**.
- RoPE: 1D скалярный на контексте, theta 1e7.
- Прикрепление: `scripts/pods/attach_dflash2.py --safetensors ... --matrix-format q8_0`
  (BF16 слова сохраняются или Q8_0: −251 МБ в артефакте, 0.5 ГиБ весов вместо 0.8);
  пишет `target_feature=attention_read` для SGLang-release.
  (Альтернатива incoai: GGUF Q4_0 `nazeshinjite`, матрицы as-stored Q4_0, norms/conv BF16,
  codebooks Q4_0, обученный блок K=8.)

### 7.2. Механика (общая DFlash2-семья, `dflash.md`)

- Драфт: masked block из **K+1 колонок** (якорь + K масок) прогоняется по локальным слоям;
  внимание `allowed(p_q,p_k) = |p_k − p_q| < S`.
- Контекст K/V = проекции `c_t = plain_rmsnorm(W_feature s_t, context_norm)` **на каждый слой**
  драфтера, где `s_t` — concat tapped target-блоков-резидуалей; 1D RoPE на контексте.
- Выполнение: per-pass feature capture для последних S позиций; **commit** материализует
  контекст K/V в per-sequence **ring lane** (5 слоёв × (2B K + 2B V) × 8 heads × 128 × 2048 =
  **40 МиБ на последовательность**); одна последовательность — replay **CUDA Graph**
  (block-ширина + commit-вызовы); несколько — eager; TP: драфтер на head-устройстве.
- **Coupled acceptance** (как у MTP): каждый commit-токен — собственный draw target-модели →
  byte-exactность подтверждена (100% в таблицах 6.4).
- `--draft-tokens K` (K 1..15; RadixArk — d=7), `--draft-min-p P`: верификация идёт до первого
  драфта, чья selector-уверенность ≤ P (ранний стоп при неуверенности).

### 7.3. Ядра

- Sliding window по ring-lanes — см. 6.3 (`sliding_window/kernel.cuh`, Volta SIMT-путь).
- Small-column `project()` на Volta; fused rmsnorm+quantize ≤8 колонок; `head_topk_`
  (шардированный top-16) vs `candidate_topk` (row_offset).
- Окно DFlash2: драфтер видит последние 2 048 позиций; фикс `5d8f7cea9` — конец окна не раньше
  prompt-шага.

### 7.4. Результаты

- 3090 (`docs/qwen4-35b-a3b.md:484-495+`): AIME/code — «окупается на math и code без thinking,
  проигрывает на prose» (prose: 157.9 против baseline 114.7 — всё же быстрее, но с меньшим
  приростом, чем MTP на code).
- 2×V100: **335.6 / 330.3 tok/s** (AIME high) против 113.1 baseline = **≈3.0×**; code: 192.1/213.0
  против 114.4/113.9; story: 157.9 против 114.7.
- 1M контекст (раздел 9): DFlash2 — слабее MTP (1.82–2.22 accepted против 1.84–2.30), но держит
  102–124 tok/s.

---

## 8. Перформанс: техника → commit → эффект

| # | Техника | Commit | Файл | Эффект (измерено) |
|---|---|---|---|---|
| 1 | Сортировка logits роутера в lane, rounds из отсортированных lane-heads (циклы, не развёртка) | `b1501daee` (merge `09d8227db`) | `src/ops/moe_experts/moe_route.cu` | 3090: запуск роутера **7.8 µs против 11.9**; UD-IQ4_XS no-draft **169.9–170.1 против 165.8–166.3 tok/s**; auto-draft 251.8–252.5 (code) / 210.7–211.5 (prose) против 247.1–247.7 / 206.2–207.3; Flash-Next Coder IQ1_M host-эксперты 80.4/85.5 против 78.4/83.9. Полная развёртка хуже (9.2 µs, 168.0–168.7) — оставили цикл |
| 2 | Более узкий unrolling gate/up строк MoE-декода | `1c919bf67` | `src/ops/moe_experts/gguf/...` | RAM-таблица: +2.5% драфта (247.3–247.5 code / 207.1–207.2 prose) |
| 3 | Быстрые MTP-раунды | `745952897` | executor | MTP-раунды ускорены (часть эффекта 745952897 в строчках MTP таблиц) |
| 4 | Q5_1 для ngram-таблицы | `e227fb0a7` | `ngram_rows.h/.cu`, `qtype.h`, `formats.py`, `gguf_blocks.py` | Таблица 14.30 ГиБ = 15 360 344 064 B (14 648 МиБ; в исходном отчёте подписано «14.65 ГиБ» — E-03); disk-резидент на 16 ГиB |
| 5 | DFlash2 drafter Qwen4 + fused small-column | `3255f5b71`, `5d8f7cea9`, `e227fb0a7` | `dflash2.*`, `sliding_window/kernel.cuh` | 2×V100 AIME: **335.6 / 330.3 против 113.1 (≈3×)**, 6.03–6.05 accepted, 100% byte-exact |
| 6 | FP16-TC MoE (pair-колонки, power-of-2 scale) | `a304be7c2` | `ggml_bridge_sm70.cuh` | MoE-матрица на 2× dp4a-пика на V100 |
| 7 | Volta WMMA индексер QSA + FP16-пул-ключи | `e227fb0a7` | `qsa_indexer.cu` | **125 TFLOPS против 15.7 FP32** (≈8×) на prompt-индексере; половина bandwidth ключей; prompt-вклад 1M-контекста ограничен (см. 9) |
| 8 | kSelectSlice=64 | `e227fb0a7` | `qsa_indexer.cu` | 1M-контекст: workspace **64 МиБ против 1 ГиБ**, точность без изменений |
| 9 | SMEM Split-K hyper-connection (8-way, group_done atomic) | `e227fb0a7` | `hyper_connection.cu` | 2–4 КиБ staging/CTA против 34.8 КиБ → occupancy на Volta |
| 10 | Q5_K 4-slice-half fast path + Q8_0 34B 5×64bit 2-byte-phase | `e227fb0a7` | `ggml_bridge_vec.cuh` | Быстрый decode-путь GGUF-моE на Volta без SMEM-веса |
| 11 | TP: joint QSA-indexer + шардированный proposal head | `e227fb0a7` | `model.cpp`, `candidate_topk.cu` | 1 `linear_together` вместо 2 GEMV + 2 memcpy на QSA-слой; top-16 без полного logits |
| 12 | Side-stream shared expert «за» роутером | `e227fb0a7` | `moe_experts_gguf.cu` | Перекрытие shared gate/up с роутингом (1 событие) |
| 13 | Sброс page cache после device-загрузки | `e227fb0a7` | `qwen4_exp_core.cpp` | −копия артефакта в RAM (хосты 48–64 ГиБ) |
| 14 | INT8 KV | (опция) | kv_cache | −15% prompt, ≈0% decode; 66 560 ctx на 16 ГиB; 530.1 МиБ свободно с DFlash2 |
| 15 | WDDM: staged misses, spill-предупреждение | `18f8341e1` | expert_misses, serve | Стабильность на Windows/WDDM |
| 16 | Host-резидентные эксперты (1M на 3090) | (funktionalno) | expert_cache/misses | 3090 1M: decode 91.0, MTP 107.4 (+18%), DFlash2 102.5 (+13%) tok/s; prefill 2.90k |

Положительные и отрицательные находки: полная развёртка сортировки (9.2 µs) **хуже** циклической
(7.8 µs) — в отчёт включена как антипример; DFlash2 на 3090 от 3 965 prompt-токенов медленнее MTP
(2.18–2.55 accepted против 2.26–2.38).

---

## 9. 1M контекст: техника

Сочетание (не одна мера):

1. **Слайсированный выбор индексера**: `kSelectSlice=64` — prompt-выбор по 64 query-строкам,
   workspace 64 МиБ против 1 ГиБ (1 024 query); persistent block-stride скорер
   (`kMaxScoreCtas`) — декод 1..8 токенов не разворачивает гигантские гриды.
2. **FP16-пул-ключи** индексера: автоматически, когда FP32 давит VRAM или Volta ≥128K контекста;
   uint2-загрузки, половина bandwidth.
3. **Host-RAM стриминг KV sparse-attention слоёв** (`ops/kv_stream.h`, executor): paged KV QSA
   живёт в **pinned host**, device держит блоки N позиций (настраивается под VRAM); GDN —
   фиксированное состояние (не растёт), QSA attends ≤2 048 выбранных токенов → рост декода с
   контекстом даёт **только scan индексера** (6.9% на 66k → 39% на 1M на Blackwell).
4. **INT8 KV** (`--kv-dtype int8`): −15% prompt, 0% decode; 66 560 ctx BF16 / 66 560 INT8 на 16 ГиB.
5. **MTP-блок поверх prompt** стоит 3–11% prompt (от 3 965 токенов) — DFlash2 в пределах 3%.
6. **ngram-таблица disk-резидент** (построчно, page cache) — не занимает VRAM вовсе.
7. **TP2** (2×V100): KV 10.24 ГиБ в pinned host, prefill ≈1.0–1.23k tok/s до 512K;
   device-resident модель с max_context KV, не влезающим в VRAM, → авто-стриминг (п. 3).

Числа (RTX PRO 6000 Blackwell 96 ГиB, INT8 KV, `docs/qwen4-35b-a3b.md:407-437`): prompt
3.77k→9.62k tok/s (66,560→1,048,576); decode no-draft 288.7→177.4 (−39%); MTP 442.9→238.5
(2.09 accepted); DFlash2 500.5→255.4 (2.19). 3090 host-эксперты 1M: prefill 2.90k, decode 91.0,
MTP 107.4, DFlash2 102.5.

---

## 10. Карта переноса на нашу структуру (7dir: `src/targets`, `src/ops`, `tools/convert`)

У нас: `src/targets/qwen3_6/{impl,export}` (общий рантайм: Program/Graphs/Plans,
`text_context_impl`, `mtp_impl`, `speculative_target_impl`), ops в `src/ops/*` +
`include/ninfer/ops/*`, конвертеры `tools/convert/qwen3_*`. Ветка `qwen4` (6e454d33) — qwen4_exp
цели **ещё нет**; suishixingkong-порт (раздел 11) добавляет её на нашей же базе.

| Киную-файл / техника | Цель в нашей структуре | Сложность |
|---|---|---|
| `models/qwen4_exp/config.*` (TextConfig/MtpConfig/DFlash2Config, приёмка) | `src/targets/qwen4_exp/impl/config.h` (создать) | **direct** (suishixingkong уже делает) |
| `ngram_hash.*` (splitmix64-константы, Miller-Rabin, FNV) | `src/core/ngram_hash.{h,cpp}` | **direct** — хэш идентичен по построению; сверить константы байт-в-байт |
| `ngram_table/component` (reader, форматы) | `src/targets/qwen4_exp/impl/ngram/table.{h,cpp}` + `include/ninfer/ops/ngram_rows.h` / `src/ops/ngram_rows` | **direct** для 4 существующих форматов; **direct** для добавления Q5_1 (24 Б/32, {32,24}) |
| `ngram_profile.*` (NFNGHOT1, RamHot) | `src/core/` (новый) или `impl/ngram/` | **direct** (маленький, самодостаточный) |
| `ngram_draft_prefetch.*` (aux stream) | наш draft-путь в `qwen3_6/impl/runtime` (text_context_impl / speculative) | **adapt** (у нас нет ngram-таблицы; нужна точка входа в prefill/draft-план) |
| `expert_cache/misses/hybrid` (doorbell, CPU-share, loans) | расширение `src/core/expert_stream.{h,cpp}` (+ новый `expert_cache`, `expert_misses`) | **adapt** (крупное: наш expert_stream — disk-only; CPU-share требует `ops::sparse_moe` CPU-ядрa и supervisor exchange в нашем Program) |
| `read_pool` | `src/core/expert_read_pool` (уже есть в базе) | уже есть |
| `moe_experts_gguf` (формы, side-stream shared, TP-срез) | `src/ops/sparse_moe/{decode,prefill,small_t}` + runtime | **adapt** (наш sparse_moe — другие ядра; идея side-stream shared expert — переносимая) |
| `ggml_bridge_sm70.cuh` (FP16-TC MoE pair-колонки) | `src/ops/sparse_moe` (новый sm70-путь) | **adapt/idea** (наши sm70-ядра — CUTLASS-семья; power-of-2-scale приём + Q5_K fast path — идея) |
| `sm70_emulation.cuh` + `src/ops/linear/sm70/*` | наши `src/ops/linear/*` (cutlass_sm70) + `volta_fast_decode` feature | **idea-only** (разные kernel families; но P8-dot-order, mirrored-B, no-SMEM-веса, dp4a ≤8 cols, kWideColumns 8192 — применимы к нашим CUTLASS-пути как гипотезы) |
| `hyper_connection.cu` (SMEM Split-K 8-way, kLowrank 256) | наши GDN/HC ops (`linear_attention/gated_delta_net`, `residual_projection`) | **adapt** (идея Split-K + group_done atomic; ширина 8192 специфична hc_count=4×2048) |
| `qsa_indexer.cu` (Volta WMMA, FP16-пул-ключи, kSelectSlice=64) | наши `kv_retrieval` / sparse-attention-индексер | **adapt** (WMMA m16n16k16 — портится на sm_70; kSelectSlice — переносимая идея ограничения workspace; FP16-пул-ключи — direct idea) |
| `sparse_attention.cu` (uint4 `__ldcg`, kSplitTokens 16, BF16→float2 сдвиги) | наши `gqa_attention` / sparse ops | **direct** (мелкие приёмы) |
| `candidate_topk.cu` (row_offset, uint4 middle, sorted-insert) | `src/ops/proposal_argmax` (у нас есть `q4_sm70.cu`!) | **adapt** (row_offset для TP-шардов — прямая идея) |
| `sliding_window/kernel.cuh` (ring-lane, Volta SIMT) | новые ops для DFlash2 (у нас `dflash_conv`/`dflash_selector` уже есть; окна нет) | **adapt** (ядро переносится; ring-lane-контракт — свой) |
| `dflash2.*` (drafter: project/materialize/propose, ring 40 МиБ, min-p) | `src/targets/qwen4_exp` + расширение DFlash-планов qwen3_6 (`speculative_target_impl`) | **adapt** (у нас DFlash2 для 35b_a3b уже qualified в TP2 (6e454d33) — каркас есть; Qwen4-вариант — feature=attention_read, 5 слоёв, S=2048, K=7, селектор top-16 rank 256) |
| `qwen4_exp_core` (page-cache drop, KV sizing, FP16-ключи) | наш target runtime (load/bindings) | **idea** (fadvise-трюк — direct; sizing-логика — adapt) |
| `model.cpp` TP (joint indexer, sharded proposal head) | `src/targets/qwen4_exp/impl/load/bindings.cpp` (tensor_parallel уже есть) | **adapt** (joint_piece-идея — переносится на наш layout) |
| `device_profiles.json` V100 `gguf_moe_up/q5_k` schedule | наши device profiles | **direct** (если заведём такие profiles) |
| `tools/convert/qwen4_exp.py` (приёмка геометрии) + `attach_dflash2.py` | `tools/convert/qwen4_exp/` (у suishixingkong: convert/inventory/ngram/recipe) | **direct** (наш конвертер уже есть в suishixingkong-порте; attach_dflash2 — дописать) |
| `runtime/engine/qwen4_exp_core`, Program/Graphs/Plans-владение, `src/models/*` каркас | **НЕ переносить** | — (чужой рантайм; у нас `src/targets`-семья) |

---

## 11. Пересечения и пробелы с портом suishixingkong

`qwen4__suishixingkong__ninfer-v100xN.git` (ветка master, tip `c6d0df7b`, 2026-12-05) — порт
qwen4_exp **на нашей же архитектуре** (`src/targets/qwen3_6`-семья). 7 feat-коммитов
(`1367e647^..c6d0df7b`, 60 файлов, +6513):

1. `58a0bd29` — геометрия text-модели;
2. `1367e647` — регистрация таргета + чтение ngram-таблицы (`src/core/ngram_hash.{h,cpp}`,
   `src/targets/qwen4_exp/impl/ngram/table.{h,cpp}`, 4 формата: bf16/fp8_e4m3/iq4_nl/q8_0,
   reader из mapped-артефакта, сверка констант);
3. `e6f4544a` — 4-поточная гипер-связь в общем рантайме (`gated_rmsnorm`, GDN-рекуррент);
4. `966e3bbb` — sparse attention в 10 attention-слоях;
5. `37b9b7f9` — PLE + MoE по стриминговой expert-банке (`src/core/expert_stream.cpp` +17);
6. `2412ef52` — конвертер release (`tools/convert/qwen4_exp/{convert,inventory,ngram,recipe}.py`);
7. `067b839d` — GDN per-target gate + Vision tower;
8. `c6d0df7b` — MTP-блок на **собственном остаточном стеке** (MTP = QSA-слой c indexer + 256-банк +
   гипер-связью; state = стек 4 потоков, не hidden-строка; `target_state`/`draft_state`/`ar_state`).

**Уже есть (не портить заново):** геометрия, ngram-хэш (идентичный вывод), ngram-таблица (4
формата), диск-эксперты (page cache + staging ring, уже с `posix_fadvise` в `expert_stream.cpp`),
гипер-связь, GDN, QSA, PLE, MTP (более развитый, чем базовый), GDN-gate, Vision, TP
(`tensor_parallel` в variant), DFlash2-ops в базе (`dflash_conv`/`dflash_selector`),
`volta_fast_decode`/`volta_long_attention` feature (наша V100-работа; TP2 DFlash2 qualified в
нашей 6e454d33), CUTLASS sm70-семья в `src/ops/linear`.

**Пробелы против kinoyu (что брать у киную):**

| Пробел | Источник в kinoyu | Приоритет |
|---|---|---|
| **Q5_1** ngram-строки (14.30 ГиБ) | `e227fb0a7`: `ngram_rows.h/.cu`, `qtype.h`, `formats.py`, `gguf_blocks.py` | **1** (direct, маленький) |
| **ngram hot-row профиль + RamHot** (NFNGHOT1) | `ngram_profile.{h,cpp}` | **2** (direct) |
| **ngram draft/verify prefetch** (aux stream) | `ngram_draft_prefetch.{h,cpp}` | **2** (adapt — в наш draft-план) |
| **posix_fadvise DONTNEED** после RAM-загрузки ngram-таблицы | `ngram_table.cpp` | **3** (direct, 1 строка) |
| **Host-резидентные эксперты + doorbell миссы + CPU-share** (bit-for-bit) | `expert_cache`, `expert_misses`, `hybrid_experts` | **4** (крупный adapt; даёт 1M на 16 ГиB без host-KV-страданий) |
| **DFlash2 drafter для qwen4_exp** (feature attention_read, блоки [19,23,27,31,35], S 2048, K=7, ring 40 МиБ, min-p; `supports_dflash` сейчас false) | `dflash2.*`, `sliding_window/kernel.cuh`, `docs/maintainer/dflash.md:378-416` | **4** (adapt на наш DFlash-каркас) |
| **Volta WMMA QSA-индексер + FP16-пул-ключи + kSelectSlice=64** | `qsa_indexer.cu` | **5** (adapt; 1M-контекст) |
| **SMEM Split-K hyper-connection 8-way** | `hyper_connection.cu` | **5** (idea/adapt) |
| **FP16-TC MoE (pair-колонки) + Q5_K fast path + Q8_0 34B phase-decode** | `ggml_bridge_sm70.cuh`, `ggml_bridge_vec.cuh` | **6** (idea для наших sm70-спарс-мoe ядер) |
| **TP: joint QSA-indexer + шардированный proposal head** | `model.cpp`, `candidate_topk.cu` | **6** (adapt) |
| **Side-stream shared expert «за» роутером** | `moe_experts_gguf.cu` | **7** (idea) |
| **1M-стратегии**: host-KV-стриминг, INT8 KV, page-cache drop | `qwen4_exp_core`, `kv_stream.h` | **7** (idea) |

**Чего у kinoyu нет, а есть у нас/в suishixingkong:** DFlash2-ops (conv/selector) уже в базе
рантайма; MTP на собственном стеке (у kinoyu MTP — `MtpConfig` без гипер-связи/индексера в
`config.h:197-204`, стек — в executor); `volta_fast_decode`/`volta_long_attention` feature-флаги;
CUTLASS sm70-операции в `src/ops/linear`.

---

## Приложение A. Проверенные хэши коммитов (tip-ветка `qwen4-35b-a3b-v100`)

`e227fb0a7` (tip, 2026-12-07), `09d8227db` (merge #626), `b1501daee`, `cb5d167d2`, `e262d58cb`,
`5d8f7cea9`, `3255f5b71`, `1c919bf67`, `745952897`, `e0333dc41`, `18f8341e1`,
`0a88d2342`, `68e65f132`, `ba98d6642`, `117a1afc0`, `67778bed6`, `6428248fb`, `c5f855ba3`,
`a304be7c2` (2026-10-27), `f4ef85e63` (2026-11-11), `20a1b58f0` (2026-11-23), `fef7a8e52`,
`a7efaf854`, `2d69547a0`, `aefdcdee`, `12aaf40cc`, `b93b6c4f4`, `e26ebcdb7`, `5756e19fc`,
`d1b6fc2e9`, `8028165b4`, `481521a55`, `e9643c32f`, `a696ea225`, `3dd396af3`, `687b60a01`,
`e933a55c4`, `00d1a8a60`.
Невалидные хэши из исходного задания: `aaf3188w6` (w — не hex; ближайший `18f8341e1`),
`fef85e63` (правильно `fef7a8e52`); «narrower column unrolling» — `1c919bf67`, не `745952897`
(тот же PR #619, но отдельный коммит).

## Приложение B. Не прочитано / частично прочитано

- `docs/qwen4-35b-a3b.md` 100–325 и 393–429 — средние части (context-карточки 5090/4090/3090,
  детали MTP/DRAM) — ключевые числа сняты из концов и tip-таблиц.
- `sm70_small.cuh` 61–725, `sm70_integer.cu`, `sm70_gemm.*`, `sm70_dequantize.*`,
  `sm70_emulation.cuh` 101–144 — заголовки/контракты прочитаны, тела ядер не прочитаны.
- `executor.cpp` (10248 стр.) — выборочно; `expert_misses.cu` (1682 стр.) — выборочно;
  `model.h`, `ngram_hash.cpp` — выборочно.
- `docs/maintainer/qwen4-exp-model.md` — прочитан верх (authority order, статусы, квалификация).