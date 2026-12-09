# QSA (sparse attention) Qwen4-35B-A3B: интеграция в NInfer V100xN

**Статус:** дизайн и сверка с исходниками завершены (2026-12-08); код НЕ начат —
закрепляет задачи SPEC-qwen4 **T04/T09/T10/T17/T19** (Layer 1–3) и решения
ADOPT-DECISIONS **#5/#6/#15**. 2×V100-SXM2 16 ГБ, sm_70, CUDA 12.8, ветка `qwen4`.

## 1. Зачем этот deep-dive

- QSA — единственное полноценное attention Qwen4-35B-A3B (10 слоёв из 40); без него нет
  таргета. Гибрид 10 QSA / 30 GDN — причина отдельного таргета `qwen4_exp`.
- **ADOPT-DECISIONS #5** (`qsa_indexer`): **adopt SRC1 + adapt SRC2** — «Volta-ядро —
  обязательный перенос для sm_70; slice — обязательный для длинного ctx». Рационал:
  FP32-путь индексера — узкое место prefill длинных prompt'ов; SRC2 измерил ≈8×.
- **ADOPT-DECISIONS #6** (`sparse_attention` + `kv_stream`): **adopt SRC1** (+ мелкие
  приёмы SRC2 только при положительном замере); «схема residency — общая ценность обоих
  форков; в SRC1 уже на нашей базе».
- **ADOPT-DECISIONS #15** (1M-контекст): рецепт SRC2 — **экспериментальный профиль**;
  продуктовая capacity первого релиза = **262 144** (линия нашего 35B-A3B).
- Задачи SPEC: **T04** (oracles + golden 1×V100 — ops SRC1 никогда не запускались на
  устройстве), **T09** (TP2-индексер), **T10** (TP2-спарс-attention), **T17** (sm_70
  индексер: WMMA + kSelectSlice), **T19** (длинный контекст, experimental).
- Файл фиксирует: математику QSA, provenance (file:line по tip'ам форков), план TP2
  (T09/T10, вариант A/B по Q3), 1M-бюджет (T19) и риски — вход для орacles-задач.

## 2. Mатематика QSA (геометрия сверена с config.h SRC1 и релизным конфигом)

Стек: **40 слоёв = 10 QSA + 30 GDN**. Расписание — семейное `is_full_attention_layer`:
`(layer + 1) % 4 == 0` → 0-based {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}
(«каждый 4-й от 4-го»). **Q6**: арбитр — конфиг релизного чекпоинта (T03-конвертер).

| Параметр | Значение | Источник (SRC1 tip c6d0df7b) |
|---|---|---|
| QSA query heads | 16 × head_dim 256 | `src/targets/qwen4_exp/impl/config.h:46-48` |
| QSA KV heads | 2 × 256, **GQA 8:1** (16 q / 2 KV) | config.h:47, static_assert G==8 :159 |
| rotary | rotary_dim 64 (partial 0.25), theta 1e7, mrope [11,11,10] | config.h:49 |
| indexer query heads | **4 × 128** | config.h:53,55 |
| indexer key heads | **1 × 128** | config.h:54 |
| indexer width | 640 = 5×128 | `Variant::indexer_width` (text_context_impl.h:1168) |
| **compression** | **4** (1 пул-ключ / 4 токена) | config.h:56 |
| **budget** | **2048 токенов = 512 блока × 4** | config.h:57-61, static_assert ==512 :161 |
| блок выбора | 4 токена | config.h:58, static_assert :164 |
| нативный ctx | 1 048 576 | config (58a0bd29) |

Механика QSA-слоя (вызов за вызов; текст `text_context_impl.h:1111-1189`):

1. `indexer_projection` — из того же normed-входа, что и attention: 4 query-головы +
   1 key-голова (640), rope (на tip — plain-таблица, без YaRN-домена — см. §7, риск 5).
2. `qsa_indexer_append` — дописывает в lane-state: **pooled-ключи** (128-мер, FP32,
   1 ключ на 4-токенный блок) и **tail** — сырые ключи неполного блока ([128, 3]).
3. `qsa_indexer_select` — dot query по всем pooled-ключам + tail, **top-512 блоков**
   (radix select на устройстве) → `selected` I32 [512, T], `counts`.
4. `sparse_softmax_attention` — attention ТОЛЬКО по выбранным 4-токенным блокам +
   собственный tail-блок; GQA 16:2; KV — paged, 2 KV-головы × 256.

```mermaid
flowchart LR
  subgraph stack["Стек 40 слоёв: 10 QSA / 30 GDN — (layer+1)%4==0"]
    A0["GDN 0"] --> A1["GDN 1"] --> A2["GDN 2"] --> A3["QSA 3"] --> A4["GDN 4"] --> A5["GDN 5"] --> A6["GDN 6"] --> A7["QSA 7"] --> AD["… каждый 4-й …"] --> A39["QSA 39"]
  end
  subgraph qsa["QSA-слой (10 шт.)"]
    X["normed input"] --> IP["indexer_projection: 4 q + 1 k × 128 = 640"]
    IP --> RP["rope (plain table)"]
    RP --> AP["append: pooled-ключ / 4 токена + tail (3 сырых)"]
    AP --> SL["radix_select: top-512 блоков (бюджет 2048 ток.)"]
    AP --> KV["paged KV: 2 KV-heads × 256"]
    SL --> SA["sparse softmax attention по 512 блокам + tail (GQA 16:2)"]
    KV --> SA
  end
  A3 -.-> qsa
```

Состояние на QSA-слой: pooled-ключи растут с ctx (FP32-планы SRC1 — §3.2); tail —
фиксированный хвост. MTP-блок (c6d0df7b) — обычный QSA-слой: свой indexer + 256-банк + HC.

## 3. Реализация SRC1 (форк `qwen4__suishixingkong`, tip `c6d0df7b`, база `6e454d33`)

### 3.1. Три ops (file:line по tip)

| Op / часть | Коммит | Файл (tip c6d0df7b) |
|---|---|---|
| `qsa_indexer` (append + select) | 1028fde3 | `include/ninfer/ops/qsa_indexer.h:49` (QsaIndexerWeights), **:57** (`qsa_indexer_append`), **:67** (`qsa_indexer_select`) |
| device radix select | 1028fde3 | `src/ops/common/radix_select.cuh:31` (`radix_select_threshold` — до 4 проходов × 8 бит сверху), **:113** (`radix_select_compact` — эмит в порядке индексов) |
| `sparse_attention` | 9039bb49 | `include/ninfer/ops/sparse_attention.h:39` (`sparse_softmax_attention`) |
| `kv_stream` (residency) | 9039bb49 | `include/ninfer/ops/kv_stream.h:45` (KvStreamMap), **:63** (kv_stream_map), **:71** (resolve), **:76** (evict) |
| хранение KV-стрим слоёв | 9039bb49 | `src/core/paged_kv_storage.h:34,46-64` — **лишь BF16 / Int8Group64** плоскости |

Коммит 9039bb49 (дословно): «Ported from the upstream ninfer tree's ops/sparse_attention
and ops/kv_stream, restricted to BF16/INT8-G64 storages» — provenance = kinoyu-линия
(4 коммита с формулировкой «upstream ninfer tree»; grep «kinoyu» = 0).

### 3.2. Механика

- **Radix select** (1028fde3): выбор top-K на устройстве порогом по битам (до 4×8 бит),
  без полного sort; `emit`-callback строит список выбранных блоков.
- **KV-residency map** (9039bb49): весь paged KV QSA-слоёв — в **pinned host**, страницы
  по 64 токенов; на устройстве — пул страниц по 4 токена + residency map **на фиксированных
  адресах**; позиция = device I32-слово → CUDA-graph replay стабилен на любой позиции.
- **Провая в семейный рантайм** (изолировано `if constexpr`; одноместные варианты «выполняют
  ровно тот же код», e6f4544a): `text_context_impl.h:1111` (attn_layer) → sparse-ветка:
  **:1169** indexer_projection → **:1179** append → **:1185** select → **:1188**
  sparse_softmax_attention; `decoder_state.h:16` (DecoderStateSpec), **:32-37**
  (indexer_block/head_dim, mtp_indexer_*), **:46** (PagedKVCacheLayout), **:65-69**
  (регионы indexer_pooled/indexer_tail), **:124-125** (lane-виды). Спарс-attention на
  10 слоях включён в 966e3bbb.

### 3.3. VRAM-план (FP32-планы индексера, оценка SRC1)

| ctx | Планы индексера / ранк | Комментарий |
|---:|---:|---|
| 262 144 (продукт) | ≈ **320 MiB** | 1.28 КиБ/токен/ранк |
| 1 048 576 (experimental) | **1.28 GiB** | с head-split T09 → 0.5–1.28 GiB |

## 4. Техники SRC2 (форк `qwen4__kinoyu-ai`, tip `e227fb0a7`, 2026-12-07)

SRC2 — собственный рантайм (`src/models` + `src/runtime/engine`), НЕ портируется;
переносится **техника, не код** (adapt). Ключевые файлы: `src/ops/sparse_attention/
qsa_indexer.cu` (+531), `src/ops/softmax_attention/sparse_attention.cu` (+78),
`src/ops/common/candidate_topk.cu` (+214), `src/models/qwen4_exp/model.cpp`,
`src/runtime/engine/qwen4_exp_core.cpp`.

1. **Volta WMMA-скорер** — `qsa_volta_wmma_score_kernel`: FP16 TC, prompt-тайл
   16 токенов (64 query-строк) × 64 блоков на 256-тредный CTA, `wmma m16n16k16`
   FP16→FP32: **125 TFLOPS против 15.7 TFLOPS FP32 FMA (≈8×)** — измерено на 2×V100.
   Маршруты `ScoreRoute {Scalar, Narrow, Wide, Tensor, VoltaWmma}`: VoltaWmma от
   `kVoltaMinTokens=16`, если fp16_pooled && tier Volta. Multi-token persistent
   block-stride скорер (grid.x ≤ kMaxScoreCtas, threading `token_offset`) — декод
   1..8 токенов не диспатчит десятки тысяч CTAs. → **обязательный перенос** (#5, T17).
2. **FP16-пул-ключи** (`PooledT=__half`, uint2-загрузки) — половина bandwidth ключей;
   SRC2 включает «когда FP32 давит VRAM или Volta ≥128K». **Claim «lossless for select»
   в SRC2 НЕ гарантируется** (в тексте — только bandwidth/VRAM; «без изменения точности»
   сказано о слайсах, не о ключах). → у нас это implementation profile (изменение
   представимого входа): **проверить oracle'ом** — top-512 должен совпадать с
   FP32-наивным oracle на исходных (FP32) ключах (T17); при расхождениях — замер
   end-to-end перед приёмкой.
3. **`kSelectSlice=64`** — выбор промпта слайсами по 64 query: результат не зависит от
   числа строк (каждая query-строка считает независимые скоры), workspace на 1M ctx:
   **64 MiB против 1 GiB** для 1024 query. → **обязательный перенос** (#5, T17).
4. **TP2-идеи** (`model.cpp`): `joint_piece` склеивает `index_query`+`index_key` в один
   contiguous-реплик (ранг ≠ 0) → один `linear_together`-запуск вместо двух GEMV и двух
   `cudaMemcpy2DAsync` на QSA-слой; **sharded proposal head**: `row_ends` каждые 128
   строк + `split_shares` → прямой top-16 на шардованном vocab через `row_offset`
   `candidate_topk.cu` (без полного logits-тензора). Замер в G04, если эффект положителен.
5. **SIMT FlashDecoding** — sliding-window ядро DFlash2 (`sliding_window/kernel.cuh`,
   398 строк): ring-lanes `slot = position & window_mask`, Volta-native SIMT (никакого
   pre-sm80 BF16 MMA / ldmatrix; uint4 q/k/v; flash-split по lanes) — для T18, та же
   семья sm_70-приёмов (контекст — окно, не весь пaged KV).
6. **Мелкие приёмы** `sparse_attention.cu`: `kSplitTokens` 8→16, uint4-векторизованные
   KV page-загрузки `__ldcg` (`kVecsPerRow=16`), early exit — adopt только при
   положительном замере (#6).

## 5. TP2-план (SPEC T09/T10, G03; ADOPT-DECISIONS #17 — «наша работа»)

Ни один форк не дал готового TP2 для Qwen4: SRC1 одноустройственный по конструкции
(`plan_load` отклоняет tp/pp/device_count/max_concurrency ≠ 1; шов — `allreduce.h` +
MTP peer-wiring); SRC2 — чужой каркас.

**T09 — индексер на TP2:**
- пул pooled-ключей — **per-rank половина**: head_dim 128 → **64 ключа/ранк**
  (1 пул-ключ / 4 токена, key-голова делится по ранкам);
- query heads 4 → **2/ранк**;
- **глобальный** список выбранных блоков (512 × 4 токена = бюджет 2048): каждый ранг
  считает скоры по своей половине ключей, глобальный top-512 собирается через allreduce;
- идеи SRC2 (замер G04, только при положительном эффекте): joint `index_query`+`index_key`
  в один `linear_together`; sharded proposal (`row_offset` top-K без полных logits);
- проверка: **oracle indexer-TP2 — глобальный select совпадает с FP64-оракелем**.

**T10 — спарс-attention на TP2:**
- GQA 16:2 → **1 KV head/ранк** на QSA-слой (по 256 dim);
- **вариант A (базовый)** — P2P-gather выбранного KV с peer-ранга:
  2048 ток × 256 head_dim × 2 B = **1 MiB/слой** (декод; ×10 QSA-слоёв = 10 MiB за
  forward-pass); финальный attention-вывод — allreduce;
- **вариант B** (если Q3 = PCIe-P2P) — репликация KV (оба KV-heads на каждом ранге,
  2× память KV) + локальное attention, без gather;
- **Q3**: pre-гейт G03 — `nvidia-smi topo -m` → факт (NVLink m2 / PCIe P2P) в BLOCKED.md;
  он решает A/B и ожидаемый оверхед (NVLink на V100-SXM2 — 160 ГБ/с);
- allreduce-точки (T13): HC-миксер (T08), QSA-attention (T10), PLE (T11), MTP (T12),
  proposal-argmax (T09/T12); транспорт — наш TP2-транспорт 27b;
- проверка: oracle attention-TP2; **замер gather (nsys) → CHANGELOG**.

**Бюджет / ранк (оценки SRC1 §7.4):** dense ~1.7–2.0 GiB; Q2-банки 128 экспертов/ранк ×
884 736 B × 41 слой ≈ **4.33 GiB** (полный банк resident — стриминг не нужен);
индексер 0.5–1.28 GiB @1M; GDN-state ~30 MiB/ранк; KV @1M: 1 GiB/слой → 10 GiB device
или host-streamed. Итого ≈ **6.5–7.6 GiB/ранк** без device-KV; со stream-KV ≈ 4–5 GiB
device + 10 GiB host → **влезает в 16 ГБ**. Детали по всем компонентам —
`qwen4-memory-v100x2.md` (@262K INT8-KV ≈ 7.5–8.5 GiB/ранк).

## 6. 1M-профиль (T19 — experimental; продукт = 262 144)

- Продуктовая capacity первого релиза = **262 144** (квалификация по методике продукта:
  180K-линия 27B, INT8 KV, MTP); 1M — experimental, задокументировано, **не в продуктовом
  контракте** (ADOPT-DECISIONS #15).
- **INT8 KV** для QSA-слоёв: SRC2 — −15% prompt-времени, 0% decode; SRC1 `kv_stream`
  уже ограничен BF16/Int8Group64 — расширить/подтвердить.
- **Host-RAM KV-стриминг** QSA-слоёв: весь KV в pinned host (рецепт SRC2: **10.24 GiB**
  pinned, 10 слоёв × 1 GiB @1M); 2×V100 TP2 у SRC2 — до 512K, prefill ≈ 1.0–1.2k tok/s;
  device — пул 4-токенных страниц + residency map (kv_stream, фиксированные адреса →
  graph-stable).
- **Sliced indexer** (T17): `kSelectSlice=64` → workspace выбора на 1M ctx = **64 MiB**
  (против 1 GiB).
- **Page-cache drop**: `fadvise(DONTNEED)` артефакта после device-загрузки — до аллокации
  ngram-таблицы + host-KV-пула (SRC2 `qwen4_exp_core.cpp`; хосты 48–64 ГиБ).
- Бюджет @1M: индексер 1.28 GiB/ранк (FP32; вдвое меньше с FP16-ключами/head-split);
  KV 10 GiB (device или host); **host RAM ≥ 20 GiB** (risk #8 SRC1); workspace prefill
  chunk T=2048 ≈ 300 MiB.
- Проверка: квалификация 262 144 (KV-бюджет, INT8-G64); 1M-смоук (если Q2-чекпоинты
  позволяют) — лимиты в CHANGELOG/этом deep-dive.

## 7. Риски

1. **Per-layer расписание QSA (Q6).** SRC1 — семейное `is_full_attention_layer`
   ((layer+1)%4==0, `hybrid_topology.h:9-11`); static_assert проверяет ТОЛЬКО счёт 10/30
   (config.h:159-164). Точный список layer_types в отчёте SRC2 не зафиксирован — арбитр:
   конфиг чекпоинта (T03); конвертер SRC1 сверяет формы блоков и «лопнет» при неверном
   расписании. Тэпы DFlash2 [19,23,27,31,35] (T18) должны совпасть с фактическим.
2. **FP16-точность ключей (T17).** «Lossless for select» SRC2 не гарантирует (§4.2) —
   implementation profile; oracle FP32-наивный на исходных ключах; расхождение top-512
   → end-to-end замер (quality gate) до приёмки.
3. **Ноль device-тестов в SRC1.** Вся математика — compile-only; 7/7 новых ops без C++
   тестов (Python — только конвертер/инвентарь/ngram); никогда не запускались на
  устройстве → T04: независимый FP32/FP64-оракел на каждый FP-op (AGENTS.md) +
   golden-токены на 1×V100 ДО TP2.
4. **Workspace-фрагментация.** `selected` I32 [512, T] на каждый вызов (на 1M — слайсы
   T17); prefill chunk T=2048 → пик workspace ≈ 300 MiB; graph-стабильность — только
   через kv_stream-фиксированные адреса (residency map, I32-позиции).
5. **Rope индексера.** На tip — plain-таблица («no YaRN domain», text_context_impl.h:
   1172-1173); YaRN-расписание написано (1028fde3), но для indexer-ротации не видимо
   активировано — сверить с HF-референсом до oracle (risk #12 SRC1).
6. **Семейный рантайм (G01).** Диффы семейства трогают путь 27b/35b-a3b (e6f4544a/
   c6d0df7b/37b9b7f9) — C++-сьюты наших целей обязаны быть GREEN; изоляция `if constexpr`
   — проверяется регрессией, а не доверием.
7. **Cherry-pick-шум (T01).** 554eb556 (Bonsai/Windows, 48 файлов, вкл. общий artifact
   reader +179, storage_layouts +141, CMake) — исключается; конфликты — в сторону qwen4.

**Сверено с:** SRC1 `qwen4__suishixingkong__ninfer-v100xN.git` tip `c6d0df7b` (база
`6e454d33`; коммиты 1028fde3/9039bb49/966e3bbb/58a0bd29/e6f4544a; config.h,
hybrid_topology.h, text_context_impl.h, decoder_state.h, include/ninfer/ops/{qsa_indexer,
sparse_attention,kv_stream}.h, radix_select.cuh, paged_kv_storage.h — file:line по tip);
SRC2 `qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git` tip `e227fb0a7` (qsa_indexer.cu
+531, sparse_attention.cu +78, candidate_topk.cu +214, sliding_window/kernel.cuh, model.cpp,
qwen4_exp_core.cpp); `REFERENCE-FORK/SUISHIXINGKONG-QWEN4.md`, `REFERENCE-FORK/KINOYU-QWEN4.md`,
`REFERENCE-FORK/ADOPT-DECISIONS.md` (#5/#6/#15/#17, §2.3 Q6), `START/SPEC-qwen4.md`
(T03/T04/T09/T10/T13/T17/T19, G03), AGENTS.md (numeric/oracle-правила).