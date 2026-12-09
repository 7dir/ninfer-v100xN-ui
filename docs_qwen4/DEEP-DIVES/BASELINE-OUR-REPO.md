# BASELINE-OUR-REPO — текущее состояние форка NInfer V100xN

**Назначение:** базовый срез «что уже есть в нашем репозитории» для интеграции
**Qwen4-35B-A3B** (`Qwen4ExpForCausalLM`: MoE + QSA + PLE n-gram + hyper-connection
4-stream residual + GDN + MTP, «experts streamed from disk») через общий семейный
runtime. Читаемый анализ, без изменений кода (единственный написанный файл — этот).

**Снимок:** ветка `qwen4` == `master` == `6e454d33` (v0.3.1). C++/CUDA, 2× Tesla
V100-SXM2 16 GB (sm_70, CUDA 12.8). Путь — корень репозитория `DST`.
Дата среза: 2026-12-08.

---

## 1. Резюме

1. **Одна семья, два peer-варианта.** Ядро — identity-free семейный runtime
   `src/targets/qwen3_6` (общий для Qwen3.6-27B и Qwen3.6-35B-A3B): планирование
   `SequencePlan<Variant>`/`SequencePlanner<Variant>`, `RequestPlan<Variant>`,
   `Program<Variant>`, Text/Vision/speculative-расписания, state-транзакции,
   workspace-рецепты, CUDA Graph capture/replay. Цели `qwen3_6_27b` и
   `qwen3_6_35b_a3b` — приватные compile-time `Variant`-структуры этой семьи
   («peer compile-time Variants», AGENTS.md). **Qwen4 = третий peer-вариант
   `qwen4_exp`, а не вилка семьи и не delta-пакет** над 35B-A3B.
2. **Семейный runtime переиспользуется целиком** (без изменений): планировщик,
   Program, расписания (включая MTP/DFlash-механику и ReplaySSM), paged KV,
   workspace, Graph, frontend (6 общих ресурсов), ops GDN/GQA/norms/rope/linear.
3. **Всё новое для Qwen4 отсутствует в репо (проверено grep по `src/`,
   `include/`, `tools/`):** QSA-indexer, PLE n-gram proposer, hyper-connection
   4-stream residual. Моуроператор **есть**: closed-op `sparse_moe` (256 routed
   top-8 + 1 shared, exact-геометрия a3b: hidden 2048, inter 512, Q4+Q5 / Q4+Q6 /
   W8+W8). Переиспользуется, если MoE-геометрия Qwen4 совпадает; иначе — новый
   оператор.
4. **«Streaming experts from disk» в бейзлайне нет.** Ближайший механизм —
   режим `expert_storage` у 35B-A3B: routed expert bank (~23.9 GB) **разделён
   50/50 по строкам между двумя GPU через VMM** (`materialize_virtual_rows` →
   `VirtualDeviceMaterialization`), логический полный shape сохраняется; вычисление
   TP1 на GPU0, GPU1 — расширение памяти, не второй ранг. Это «experts off the
   compute GPU», но **не диск**. Host/MappedHost-размещения в binder есть как
   концепция, для экспертов не используются.
5. **VRAM-реальность (2×16 GB, expert_storage, TP1):** routed bank = 17.28 GiB
   в artifact-форматах → 8.64 GiB на карту; GPU0 ≈ 11.7–11.9 GiB весов
   (headroom ≈ 4.3 GiB), GPU1 ≈ 8.6 GiB (только хранилище). На одной 16 GB карте
   модель **не помещается** (только routed bank — 23.9 GB). Носимый контекст
   262144 при BF16 KV ≈ 7 GiB state — не влезает; при INT8 KV и C=1 ≈ 3.6–4 GiB —
   влезает впритирку. Т.е. capacity 262144 на V100X2 достижима только с
   квантованным KV, малым C и отключёнными опциональными пейлоадами (Vision).
6. **Артефакт закрытый.** Продуктовая форма — `.ninfer` (v2 native container,
   MAGIC `b"NINFER\x00\x02"`). v3 (QUASAR) — явная compat-ветка, **жёстко
   ограниченная двумя идентичностями**: `qwen3.8-27b` (`src/artifact/reader.cpp`
   L314) и `qwen3.6-35b-a3b` (L749). Новый Qwen4 = новый `model_id` +
   `weights_id` в v2-реестре (кодовое изменение) + новый конвертер-пакет;
   container сам по себе generic (JSON-директория объектов) и слоты под
   новые тензоры не требует.
7. **Ключевые ограничения AGENTS.md для интеграции:** `.ninfer`-only;
   peer-вариант без delta-пакетов; никаких копий family-алгоритмов (Program /
   schedule / workspace / graph) в таргете; нет runtime-выбора семьи; ровно
   3 execution-leaf-семьи на таргет; один независимый naive FP32/FP64 oracle
   на каждый FP-оп; тесты — только наблюдаемое поведение; коммиты — только по
   явному запросу пользователя.
8. **TP:** репозиторийный TP2/TP4 — путь **27B-таргетов** (dense). 35B-A3B
   **TP1-only** в обеих смыслах: `create_program` бросает исключение при
   `device_count != 1` («no tensor-parallel execution path»), все tp2-лифы a3b
   бросают исключения. Двухкарточный режим a3b — **только storage**, не TP.
   Если Qwen4 требует TP2 (в `docs_qwen4/README.md` основная конфигурация — TP2),
   эталон — TP2-лифы 27b, а не a3b.

---

## 2. Семейный runtime `qwen3_6`: как добавляется peer-вариант

### 2.1 Что владеет семья

`src/targets/qwen3_6/` — identity-free семейный runtime:

- **export-заголовки** (`export/ninfer/targets/qwen3_6/`, 12 шт.):
  `runtime.h`, `model_view.h`, `hybrid_topology.h`, `mtp_alignment.h`,
  `frontend.h`, `frontend_resources.h`, `prepared_prompt.h`, `decoder_state.h`,
  `round_state.h`, `startup_features.h`, `vision.h`, `vision_control.h`.
- **impl/**: `impl/runtime/` (29 файлов: `program{,_impl}.h`, `instance.h`,
  `instantiate.h`, `decode_impl.h`, `text_prefill_impl.h`, `graph_impl.h`,
  `mtp_impl.h`, `dflash_impl.h`, `dflash_context{,_impl}.h`,
  `speculative_target_impl.h`, `schedule.h`, `workspace_recipe.h`,
  `linear_state_slots.h`, `ram_kv_selection.h`, `prefix_identity.{h,cpp}`,
  `visual_scatter.{h,cpp}`, `yarn_rope.{h,cpp}`, `layouts{,_impl}.h`, ...),
  `impl/frontend/`, `impl/state/`, `impl/vision/`.

Владелец семьи (AGENTS.md): `SequencePlan<Variant>`/`SequencePlanner<Variant>`
(→ `SequencePlan`: capacity, kv_capacity, max_concurrency,
device_reservation_bytes, workspace_capacity_bytes,
request_transient_capacity_bytes), `RequestBasePlan<Variant>`/`RequestPlan<Variant>`,
`Program<Variant>` (pimpl `detail::*Impl<Variant>`), Text/Vision/speculative
расписания, state-транзакции, composition workspace, CUDA Graph capture/replay,
hybrid topology (`kHybridAttentionInterval = 4`, full-attention слой —
`(l+1)%4 == 0`), MTP alignment-окна.

### 2.2 Контракт Variant

Peer-вариант — приватная `detail::Variant`-структура внутри таргет-пакета, которая:

1. **фиксирует тип model-view**:
   `ModelView<FullProj, GdnProj, MainPostMixer, MtpAttnProj, MtpPostMixer,
   DFlashPayload, FullLayers, GdnLayers>` (`model_view.h`);
2. **декларирует ровно 3 execution-leaf-семьи** (attention projection,
   GDN projection/control, post-mixer) — сами leaf-опы живут в `src/ops`,
   таргет только владеет их payload-схемой;
3. **декларирует storage/workspace facts** (capacity-вычисления для
   `SequencePlanner`);
4. **фиксирует TP-контракт**: 27b — tp2/tp4-лифы; a3b — tp1-only (tp2-лифы
   бросают исключения), `pp != 1` отвергается.

Семья инстанциируется **явно** из таргета:
`qwen3_6::make_sequence_planner<detail::Variant>(device, options, weights_profile)`
и `create_program<detail::Variant>(model, peer_models, weights_profile, plan,
execution)`. Runtime-выбора семьи нет, таргет-зависимых веток внутри
family-планирования нет (жёсткое правило AGENTS.md).

### 2.3 Пошаговый чек-лист «добавить `qwen4_exp`»

1. **Пакет** `src/targets/qwen4_exp/`:
   - `export/ninfer/targets/qwen4_exp/package.h` — публичный `Package`;
   - `impl/config.h` — геометрия Qwen4 (скрытое состояние, слои, QSA, PLE,
     hyper-connection, GDN, MoE, MTP, DFlash, контекст);
   - `impl/variant.h/.cpp` — `detail::Variant`: alias `ModelView<...>`,
     payload-схемы 3 leaf-семей, workspace facts, TP-контракт;
   - `impl/load/bindings.h/.cpp` — `bind_artifact(binder, features, ...)`:
     точные имена/форматы/shapes/placement каждого объекта; опциональные
     пейлоады — `TensorPlacement::{Device, ValidateOnly, Host}` по фичам;
   - `impl/package.cpp` — `sampling_defaults`, `resolve_weights`
     (закрывшийся `weights_id`), `plan_load` (TP/PP/device-count правила),
     `construct_loaded_model`, `make_frontend`, `make_sequence_planner`,
     `create_program`.
2. **Семью не трогать** — заголовки `qwen3_6` include'ятся как есть.
3. **Registry** (`src/targets/registry.h/.cpp`): alias пакета `Qwen4Exp`;
   `LoadedQwen4Exp` (model + Frontend); `Qwen4ExpInstance` (loaded,
   `KvCapacityResolution`, `RequestMemory`, capacity, `unique_ptr<Program>`);
   **новый альтернатив в `ActiveTarget`-варианте**; новая ветка
   `if (identity.model_id == ...)` в `construct_target`
   (dispatch — `registry.cpp` L320–337).
4. **Artifact** (`src/artifact/`): новые `model_id`/`weights_id` в v2-реестре
   (`reader.cpp`); container generic — новые тензоры = новые объекты JSON-
   директории, новые слоты контейнера не нужны (кроме случая нового
   storage-layout, см. §5).
5. **Конвертер** `tools/convert/qwen4_exp/` на общей инфраструктуре
   `tools/convert/qwen3_6/common/` (см. §5).
6. **Новые ops** (§4) — контракты в `include/ninfer/ops/`, реализации в
   `src/ops/`, по одному независимому naive FP32/FP64 oracle на FP-оп.
7. **Документы** по образцу `docs/maintainer/qwen3.6-35b-a3b-{model,artifact}.md`;
   все артефакты встраивают **одни и те же 6 frontend-ресурсов**; prepared
   prompt не несёт метки конкретного таргета.

---

## 3. Текущий 35B-A3B: `qwen3.6-35b-a3b/groupwise-int`

### 3.1 Геометрия

| Параметр | Значение | Источник |
|---|---|---|
| hidden | 2048 | `config.h` |
| слои | 40: 10 full-attention (3,7,…,39) + 30 GDN | `hybrid_topology.h`, `config.h` |
| full-attention | 16Q / 2KV × 256 d, gate 4096, fused qkv+gate 9216 строк, rotary 64/256 (interleaved MRoPE, секции [11,11,10]; text-only ⇒ 1-D partial RoPE) | `config.h`, model doc §4 |
| GDN | 16QK / 32V × 128 d, depthwise causal conv-4 по qkv (8192), без RoPE, Q/K L2-norm (eps 1e-6) | `config.h`, model doc §5 |
| MoE | 256 routed (top-8) + 1 shared always-on, inter 512; routed gate_up `[262144,2048]`, down `[524288,512]` | `config.h`, `bindings.cpp` |
| vocab | 248320 строк (tokenizer 248077; draft head 131072) | `config.h`, `bindings.cpp` |
| MTP | 1 слой; max draft 5 | `config.h` |
| DFlash | 6 слоёв; taps {1,6,11,16,22,27,32,37}; feature rows 16384; inter 6144; 32Q/8KV × 128; SWA 4096 (слои 0–4) + full (слой 5); mask 248077; max draft 15 | `config.h` |
| контекст | `kNativeContext = 262144`; YaRN **нет** (`supports_yarn_rope = false`) | `config.h` |
| параметры | всего **35 951 822 704**, активных **2 946 429 568** (~3.0 B) | model doc |

**Расписание слоя** (model doc): `h = offset_rmsnorm(x, input_norm)` →
`x += mixer(h)` → `h = offset_rmsnorm(x, post_attention_norm)` →
`x += sparse_moe(h)`. Norms: input / post-attention / final — **offset**
(`(1+w)·x/√…`); внутренний output-norm GDN — **plain** (`w·x/…`); bias нет,
dropout 0. Full-attention: q/k — offset_rmsnorm + partial interleaved MRoPE,
`causal_gqa` scale 1/√256, gate применяется **после** агрегации значений
(`a·sigmoid(gate)`), persistent KV = normalized rotated K + projected V.
GDN (на токен): `g = -exp(A_log)·softplus(a+dt_bias)`, `α = exp(g)`,
`β = sigmoid(b)`; `S̄ = αS`, `u = β(v − S̄·k)`, `S = S̄ + u⊗k`,
`o = (S·q)/√128` (V-head j использует Q/K-head `j//2`).

### 3.2 Ops по типу слоя

| Слой | Ops (в порядке расписания) |
|---|---|
| Full-attention (×10) | `rmsnorm` (input, offset) → `attn_input_proj` (fused 9216) → `rmsnorm` (q/k, offset) → `rope` (partial interleaved MRoPE) → `gqa_attention` (persistent KV, causal, gate после агрегации) → `linear` (output 2048×4096) → `residual_add` → `rmsnorm` (post, offset) → `sparse_moe` → `residual_add` |
| GDN (×30) | `rmsnorm` (input, offset) → `gdn_input_proj` (fused qkvz 12288) → `causal_conv1d_silu` (conv-4 по qkv) → `l2norm` (q/k) → `gdn_gating` + `gdn_gating_proj` (a/b → α, β) → `gated_delta_net` (рекуррентное обновление + output) → `linear` (output) → `rmsnorm` (GDN, plain) → `residual_add` → `rmsnorm` (post, offset) → `sparse_moe` → `residual_add` |
| MTP (×1) | тот же набор, что full-attention, но все MoE-форматы W8; + `mtp_pack` / `mtp_round` |
| Proposal | `proposal_argmax` (draft head) + `sampling` |
| DFlash (×6) | `dflash_conv`, `dflash_selector`, `linear`, `gqa_attention` / `swa`, `l2norm`, `rope` |
| Vision (опц.) | `host_vision` / `vision_attention` / `vision_pos_embed`, merger |

### 3.3 Storage (закрытые registered-форматы)

| Роль | Формат | Shape |
|---|---|---|
| token embedding | W8G32_F16S (row-split-k128-v1) | `[248320,2048]` |
| output head | Q6G64_F16S | `[248320,2048]` |
| full-attn qkv+gate / output | W8G32_F16S | `[9216,2048]` / `[2048,4096]` |
| GDN qkvz / output | W8G32_F16S | `[12288,2048]` / `[2048,4096]` |
| GDN conv | BF16 (contiguous-le-v1) | `[4,8192]` |
| GDN a_b / a_log / dt_bias | BF16 / FP32 / FP32 | `[64,2048]` / `[32]` / `[32]` |
| MoE router + shared | BF16 `[257,2048]`; W8G32 `[1024,2048]` + `[2048,512]` | — |
| MoE routed gate_up | **Q4G64_F16S, все 40 слоёв** | `[262144,2048]` |
| MoE routed down | **Q5G64**, кроме слоёв **34/38/39 — Q6G64** | `[524288,512]` |
| MTP | W8G32 (всё) + BF16 norms; 15 объектов | — |
| DFlash | W8G32 + BF16; 51 объект; feature_proj `[2048,16384]`, per-layer qkv `[6144,2048]` / gate_up `[12288,2048]` / down `[2048,6144]` | — |
| draft head | Q4G64 + I32 token ids | `[131072,2048]` + `[131072]` |
| Vision | Q4/Q5/Q6/W8 + BF16 (27-слойный tower 1152, merger 4608→2048) | ~446.6 M params |

a3b — **только groupwise-int** (row-split-k128-v1 + contiguous-le-v1); NVFP4/FP8/
GGML — только 27B-идентичности. Fused-строки: full-attn 9216, GDN 12288,
A/B 64, router 257.

**Размещение по фичам** (`bindings.cpp` L173–228): MTP / draft head / DFlash /
Vision биндятся как `Device`, если фича включена в `startup_features`,
иначе — `ValidateOnly` (объект валидируется, но не резидентен). Vision может
жить на CPU (`VisionDevice::Cpu` → `Host`). Routed-эксперты — см. §3.4.

### 3.4 «Expert storage» — базовый механизм «experts off the compute GPU»

`qwen3_6_35b_a3b/impl/package.cpp::plan_load`:

```cpp
const bool expert_storage = binder.device_count() == 2 && options.tp == 1;
```

При `expert_storage` routed gate_up/down (а не другие тензоры) биндятся через
`require_tensor(..., RowSplitK128V1, shape)` +
`binder.materialize_virtual_rows(handle, {SliceRange{0, n/2}, SliceRange{n/2, n/2}})`.
Результат — `VirtualDeviceMaterialization` (`src/artifact/binder.h`):
**публичный вид объекта — оригинальный полный payload**, страницы каждой
половины лежат на разных GPU (VMM-маппинг на исходные offsets); логический
shape и ширина исполнения **не меняются** — это «intentionally separate from
TP sharding».

Следствия для понимания:

- **Это не TP и не диск.** Вычисление — TP1 на GPU0 (все leaf-опы читают
  полный routed-тензор по VMM-указателям, половина страниц физически на GPU1
  через P2P/NVLink). GPU1 — расширение памяти, не ранг.
- `create_program` bросает исключение при `device_count != 1`
  («no tensor-parallel execution path»); `pp != 1` отвергается; профиль
  `volta_fast_decode` отвергается («requires QUASAR SM70 TP2»).
- В binder есть концепции `TensorPlacement::{Device, PrimaryDevice, Host,
  MappedHost, ValidateOnly}` — host/mapped-размещение как **механизм существует
  в API**, но для экспертов a3b не используется.
- **Вывод для Qwen4:** «experts streamed from disk» — **чисто новая
  материализация** (host/disk-backed expert bank: read pool, кэш, prefetch по
  route-результату). Ближайшие точки расширения: `Host`/`MappedHost`
  placement в binder + новая логика paging, либо новый материал из SRC2
  (см. `REFERENCE-FORK/KINOYU-QWEN4.md`).

### 3.5 VRAM-бюджет (2×V100-SXM2 16 GB, expert_storage, TP1)

Размеры в artifact-форматах (row-split: Q4G64 = 0.53125 B/e, Q5G64 = 0.65625,
Q6G64 = 0.78125, W8G32 = 1.0078125; K pad до 128, scale FP16 на группу).

**Routed expert bank (весь):**

| Tensor | Формат | На слой | Всего (40 слоёв) |
|---|---|---|---|
| gate_up `[262144,2048]` | Q4G64 | 272 MiB | 10 880 MiB |
| down `[524288,512]` (×37) | Q5G64 | 168 MiB | 6 216 MiB |
| down (слои 34/38/39) | Q6G64 | 200 MiB | 600 MiB |
| **Итого routed** | | | **17 696 MiB = 17.28 GiB** |

→ **по 8.64 GiB на карту** (50/50 по строкам).

**Non-routed (GPU0):**

| Роль | MiB |
|---|---|
| embedding W8 | ~489 |
| output head Q6 | ~379 |
| full-attn ×10 (W8) | ~262 |
| GDN ×30 (W8+BF16) | ~975 |
| MoE non-routed ×40 (router BF16 + shared W8) | ~164 |
| MTP (W8, 15 объектов) | ~38 |
| DFlash (W8, 51 объект) | ~403 |
| draft head Q4 + ids | ~136 |
| Vision (mixed, оценка) | ~270 |
| **Итого non-routed** | **≈ 3 115 MiB ≈ 3.05 GiB** |

**Итог по картам (оценка, верифицировать по реальному артефакту):**

- **GPU0** (compute): 8.64 (routed half) + 3.05 (non-routed) ≈ **11.7–11.9 GiB**
  из 16 → headroom ≈ **4.3 GiB** на KV/state/scratch/Graph;
- **GPU1** (storage only): ≈ **8.6 GiB**.

**State при ctx = 262144** (model doc §16, C = max_concurrency):

| State | Размер |
|---|---|
| GQA K+V (10 слоёв × 512 MiB/262144) | **5.12 GiB BF16** (2.56 INT8) |
| MTP K+V | 0.5 GiB |
| DFlash full-ctx K+V | 1.0 GiB |
| DFlash local (2×5 слоёв × 4096 × 8 × 128 × 2) | 160 MiB × C |
| GDN recurrent FP32 (30×32×128×128) | 60 MiB × 2C |
| GDN conv history BF16 | 1.406 MiB × 2C |
| ReplaySSM (MTP/DFlash) | 30 слоёв × C × (draft_window+1) |
| continuation hidden `[2048,C]` | 8 KiB × C |
| Vision transient `[8192,V]`, V ≤ min(ctx, 32768) | до ~512 MiB |

**Выводы:**

1. Одна 16 GB карта модель **не тянет** (routed bank 23.9 GB > 16 GB).
2. Носимый контекст 262144: BF16 KV ≈ 7 GiB state — **не влезает** в headroom
   4.3 GiB; INT8 KV + C=1 + DFlash без full-ctx + Vision off ≈ 3.6–4 GiB —
   влезает впритирку. Т.е. на V100X2 35B-A3B живёт в режиме «квантованный KV,
   малый C», либо с урезанной capacity (~35–40K ctx при BF16 KV).
3. Это базовая граница для Qwen4: если QSA/PLE/hyper-connection укладываются
   в те же state-порядки, бюджет пересчитывается по той же схеме
   (см. `DEEP-DIVES/qwen4-memory-v100x2.md`, когда будет написан).

---

## 4. Инвентарь ops (`include/ninfer/ops/`, 42 контракта)

Реализации — `src/ops/` (каталоги: `attn_input_proj`, `common`, `gdn_gating_proj`,
`gdn_input_proj`, `host`, `kernel`, `launcher`, `linear`, `linear_add`,
`linear_attention`, `linear_pair`, `linear_swiglu`, `proposal_argmax`,
`sparse_moe`, `wrapper`; fp8/nvfp4 — sm86 stubs).

| Группа | Ops |
|---|---|
| Linear / вычисления | `linear`, `linear_add`, `linear_pair`, `linear_swiglu`, `add_bias`, `cast`, `scalar`, `silu_mul`, `sigmoid_mul`, `gelu`, `argmax` |
| Attention | `gqa_attention`, `bidirectional_gqa_attention`, `swa`, `kv_cache_append_prefix`, `kv_retrieval`, `rope`, `position`, `attn_input_proj` |
| GDN | `gated_delta_net`, `gdn_replay`, `gdn_gating`, `gdn_gating_proj`, `gdn_input_proj`, `causal_conv1d_silu`, `l2norm`, `dflash_conv` |
| Norms / residual | `rmsnorm`, `gated_rmsnorm`, `layer_norm`, `residual_add`, `residual_projection` |
| MoE | `sparse_moe` |
| Speculative | `mtp_pack`, `mtp_round`, `speculative_round`, `proposal_argmax`, `dflash_selector`, `prepare_masked_block`, `prepare_ragged_prefix` |
| State / comm / вывод | `allreduce`, `sampling`, `embedding`, `scatter` |
| Vision | `host_vision`, `vision_attention`, `vision_pos_embed` |

**Вердикт для Qwen4:**

| Оператор | Статус |
|---|---|
| GDN-стека, GQA, norms, rope, linear | **есть, переиспользовать** |
| `sparse_moe` (MoE-роутер) | **есть**: closed-op — 256 routed top-8 + 1 shared, exact-геометрия a3b (hidden 2048, inter 512; routed gate_up `[262144,2048]`, down `[524288,512]`; форматы Q4+Q5 / Q4+Q6 / W8+W8; expert-major row spans; без gather/repack). Переиспользуется **только при совпадении геометрии** MoE у Qwen4; иначе — новый оператор (контракт фиксирует shape). |
| **QSA-indexer** (sparse attention: scoring-проекция + top-k отбор ключей) | **НЕТ** в `src/ops`, `include/ninfer/ops`, `tools/` (grep-верифицировано). Только упоминание в `docs/v100-decode-survey.md` (внешний ref 1Cat-vLLM + P2-backlog). |
| **PLE n-gram proposer** (n-gram/suffix таблица для draft-генерации) | **НЕТ** (grep «ngram» — пусто в коде; P2-backlog «low-overhead ngram/suffix proposer» — в том же survey-доке). |
| **Hyper-connection 4-stream residual** (4-стримное residual-смешивание со своим состоянием) | **НЕТ** (grep «hyper» — пусто в коде). |

Правила вхождения (AGENTS.md + `docs/maintainer/op-development.md`): один
независимый naive FP32/FP64 oracle на каждый FP-оп (полная логическая формула
от публичных входов, decode кодов с точным scale; без копирования staging-
прецизий production-ядра); fused-ядро может выбирать естественную intermediate-
прецизию; квалификация — на реальных shape + performance evidence.

---

## 5. Конвертеры и artifact-tools

**`tools/artifact/`** (generic, model-agnostic):

- `container.py` (462): `MAGIC = b"NINFER\x00\x02"` (v2), legacy v1 magic,
  `ArtifactIdentity`, `TensorSpec`/`ResourceSpec`, `TensorObject`/
  `ResourceObject`, `plan_objects`, `encode_directory`/`parse_directory`,
  `Artifact.open/payload`, `ArtifactWriter` — **без модель-специфичных слотов**;
- `layouts.py` (875), `layout_metadata.py`, `numeric.py` (decode кодов/scales),
  `inspect.py`, `migrate_v1_to_v2.py`.

**`tools/convert/qwen3_6_35b_a3b/`** (таргет-частный):

- `convert.py` (632): `ConversionPreflight`, `validate_config`,
  `validate_dflash_config`, `preflight_inventory`, `load_resources`,
  `build_object_plan`, `encode_tensor_payload`, `build_conversion_report`,
  `convert`, `main`;
- `recipe.py` (563): `_moe_recipes`, `_build_text_recipes`,
  `_build_draft_head_recipes`, `_build_mtp_recipes`, `_build_dflash_recipes`;
- `inventory.py` (217): `_routed_down_format`, `_build_text_core_specs`,
  `_build_draft_head_specs`, `_build_mtp_specs`, `_build_dflash_specs`;
- `draft_head.py` (67). Общая инфраструктура: `tools/convert/qwen3_6/common/`.

**Registered storage layouts** (`docs/maintainer/storage-layouts.md`, закрытый
реестр):

| Layout | Форматы |
|---|---|
| `contiguous-le-v1` | BF16 / FP32 / I32, rank 0..16; LE-слова, без padding |
| `row-split-k128-v1` | **Q4G64_F16S / Q5G64_F16S / Q6G64_F16S / W8G32_F16S**, rank 2 `[N,K]`; K pad до 128; плоскости: base → pad 256B → high → pad 256B → scale FP16 (Q4G64: B=32,H=0; Q5: B=32,H=8; Q6: B=32,H=16; W8G32: b=8,G=32,B=32,H=0) |
| `blockscale-k16-m128x4-v1` | NVFP4 (только 27B) |
| `row-scale-v1` | FP8 row (только 27B) |
| `blockscale-m128-k128-v1` | FP8 block-128 (только 27B) |
| `ggml-k256-v1` | GGML_K (qwen3.8-27b) |
| `raw-bytes-v1` | ресурсы (6 frontend-объектов) |

**Для Qwen4:** новый конвертер-пакет `tools/convert/qwen4_exp/` (та же
анатомия: recipe/inventory/convert/draft_head на common-инфраструктуре).
Container-уровня изменение не требуется (новые объекты директории). Если у
Qwen4-экспертов появятся **новые числовые форматы** (например, two-bit bank из
SRC2, см. `REFERENCE-FORK/KINOYU-QWEN4.md`) — это новый layout identity в
закрытом реестре: изменения в `tools/artifact/layouts.py` + reader +
storage-layouts.md (кодовое изменение, не конфиг).

---

## 6. Registry и артефакт-идентичности

**Registered identities** (`docs/maintainer/artifact-container.md` §4, закрытый
реестр):

- `model_id`: `qwen3.6-27b`, `qwen3.6-35b-a3b`, `qwen3.8-27b`;
- (model, weights) пары: `qwen3.6-27b/{groupwise-int,nvfp4}`,
  `qwen3.8-27b/{groupwise-int,nvfp4,fp8,gguf-q4-k-m,quasar-nvfp4}`,
  `qwen3.6-35b-a3b/{groupwise-int}`;
- закрытые format/layout/resource identity; `weights_id` — ровно один
  target-owned storage-контракт.

**Container/reader** (`src/artifact/reader.cpp`): v2 native — основной путь
(MAGIC `NINFER\x00\x02`). v3 (QUASAR v3 container) — **explicit compat,
жёстко ограничен двумя идентичностями**: `qwen3.8-27b` (L314) и
`qwen3.6-35b-a3b` (L749) — сообщение об ошибке прямо называет ограничение.
→ Qwen4 идёт по v2 (или явное расширение v3-compat — отдельное решение).

**Target registry** (`src/targets/registry.h/.cpp`):

- alias пакета на каждый целевой Package;
- per-target `LoadedQwen3_6_*` (model + Frontend) и `*Instance` (loaded,
  `KvCapacityResolution`, `RequestMemory`, capacity, `unique_ptr<Program>`);
- `ActiveTarget = std::variant<unique_ptr<Qwen3_6_27BInstance>,
  unique_ptr<Qwen3_6_35BA3BInstance>>`;
- `ConstructedTarget {ActiveTarget; LoadSummary; ModelSamplingDefaults}`;
- `construct_target(const EngineOptions&, ExecutionContext&, image)` с
  dispatch по `identity.model_id` (L320–337): `qwen3.6-27b` → 27b target_key,
  `qwen3.8-27b` → `qwen3_8_target_key`, `qwen3.6-35b-a3b` → a3b target_key,
  иначе `throw "no registered target for this device"`;
- `validate_options`: расширение `.ninfer`, kv_capacity-режим,
  `max_concurrency ∈ [1,8]`, vision media bytes.

**Для Qwen4:** новый `model_id` + `weights_id` (reader + container docs) +
новый альтернатив в `ActiveTarget` + строка dispatch + таргет-пакет.
Runtime-переключения модели нет: один Engine = один резидентный
`Program` (hot unload/load — разрушение и реконструкция Engine, не смена
модели).

---

## 7. MTP / DFlash: семейное и target-specific

**Владеет семья** (`qwen3_6/impl/runtime/` + `mtp_alignment.h` + ops):

- `mtp_impl.h`, `speculative_target_impl.h` — verify-раунд (target проверяет
  drafts, accept/commit state);
- `dflash_impl.h`, `dflash_context{,_impl}.h` — DFlash-драфтинг (drafter читает
  feature taps из residual целевой сети);
- `schedule.h`: `MtpBatchContext`, `DFlashBatchContext`, `DFlashAppendContext`,
  `CandidateFoldStream`, `MtpGqaEnvelopes`, `DFlashEnvelopes`,
  `TargetVerifyFrameView`, `MtpBridgeInput`, `MtpBridgeMode{None,
  BeforeSuffix, AfterExactHit}`;
- `mtp_alignment.h`: `MtpAlignmentWindow{hidden_begin, position_begin,
  shifted_embedding_begin, columns, final_column_uses_generated_token}`,
  `plan_mtp_alignment_window`, `MtpVisualOverlap`, `shifted_visual_overlap`;
- `linear_state_slots.h` + op `gdn_replay` — **ReplaySSM** (GDN-состояние
  переиспользуется для verify-окна, Program-lifetime);
- state-транзакции, CUDA Graph capture speculative-раундов,
  `TextPhase{Prefill, Verify}`.

**Владеет таргет** (геометрия + веса):

| Параметр | a3b | 27b |
|---|---|---|
| MTP max draft | 5 | 7 (DFlash: 7) |
| DFlash | 6 слоёв; taps {1,6,11,16,22,27,32,37}; feature rows 16384; inter 6144; 32Q/8KV × 128; SWA 4096 (0–4) + full (5); mask 248077; **max draft 15** | **DFlash2**: 5 all-local слоёв, local_capacity 2048, taps [5,19,33,47,61], mask 248070, scale 0.08838834764831845, max draft 7; требует **companion DFlash2-пакет** (read-only `binder.has_tensor`-probe) |
| MTP-объекты | 15 (W8), в одном артефакте | 15 |
| DFlash-объекты | 51 (W8+BF16), в одном артефакте | опциональный пакет |
| optimized proposal | draft head Q4 `[131072,2048]` + I32 ids | draft head |

**Семантика:** MTP = 1 доп. слой, target-верификация; DFlash = drafter на
feature taps, **text-only, взаимно исключает Vision и MTP, nonresident при off**
(ValidateOnly). Оба механизма в a3b-артефакте одновременно (включаются
фичами).

**Для Qwen4:** вся механика (verify, taps, ReplaySSM, Graph, alignment)
переиспользуется; меняется только `DFlashConfig` + MTP-геометрия + binding
объектов (новый таргет-конфиг). DFlash2-перенос на V100 — отдельная тема
(`DEEP-DIVES/qwen4-dflash2-v100.md`).

---

## 8. Правила AGENTS.md (выжимка для интеграции)

- **Артефакт:** `.ninfer` — единственный продукт-артефакт (нет `.qus`,
  fallback-ов, второй product lane).
- **Семья/таргеты:** 27B и 35B-A3B — **peer compile-time Variants** одной
  identity-free семьи; семейный runtime владеет планированием, Program,
  расписаниями, state-транзакциями, workspace, CUDA Graph; таргет владеет
  identity, storage profile, binder, `LoadedModel`, config, model-view,
  ровно **тремя execution-leaf-семьями** (attention proj / GDN proj-control /
  post-mixer); leaf-опы — в `src/ops`. Нет delta-пакетов, нет runtime-выбора
  семьи, нет target-веток в family-планировании, **нет копий family-кода** в
  таргете.
- **Владение (кратко):** `src/core` — примитивы/арены/KV-контейнеры;
  `src/artifact` — generic framing/binding (без модель-семантики);
  `src/ops` — closed semantic ops (владение за математическим контрактом, не
  за первым caller'ом); `src/runtime` — Engine PIMPL; `src/serve`/CLI — только
  публичный Engine; `tools/convert|reference|parity/<target>` — target-частные.
- **Числа:** на каждый FP-оп — **один независимый naive FP32/FP64 oracle**
  (полная логическая формула, точный decode кодов/scale; без staging-
  прецизий production-ядра); fused-ядро свободно в intermediate-прецизии;
  квалификация — на реальных shape.
- **Тесты:** только наблюдаемое поведение (ядро/модель, framing/binding,
  внешние схемы, малая интеграция, GPU lifetime, воспроизведённые баги);
  не coverage-тесты, не тесты внутренних форм.
- **Совместимость:** backward-совместимость project-контрактов **не**
  поддерживается — замена удаляет старые пути.
- **Продукт:** один Engine = один резидентный модель; 1–8 активных запросов;
  bounded FIFO ingress, без preemption; V100X2 acceptance ≈ **45 committed
  decode tok/s @ ~85000 ctx** (профиль 27B); host CPU < ~85%; сборка —
  `build-v100/`; модель `Qwen3.8-27B-Q4_K_M.gguf` →
  `/Models/ninfer-V100X2/qwen3_8_27b_q4_k_m.ninfer`.
- **Коммиты:** только по явному запросу пользователя; Conventional Commits,
  lowercase-типы (`feat/fix/perf/bench/test/build/refactor/docs/chore`).
- **Фронтенд:** все артефакты встраивают одних и тех же 6 frontend-ресурсов;
  prepared prompt не несёт метки точного таргета.

---

## 9. Что уже есть / переиспользуется для Qwen4

| Компонент | Статус для Qwen4 |
|---|---|
| Семейный runtime (`SequencePlan/Planner`, `RequestPlan`, `Program<Variant>`, расписания, state, workspace, CUDA Graph, paged KV) | **as-is**, без изменений |
| Frontend (tokenizer/template, media, MRoPE-промты, 6 ресурсов), `PreparedPrompt`, startup features | **as-is** |
| Ops: linear-семья, `gqa_attention`/`swa`/`rope`, GDN-стека (включая `gdn_replay`), norms, `causal_conv1d_silu`, `l2norm`, sampling, allreduce | **as-is** |
| `sparse_moe` | **as-is при совпадении геометрии** (256/top-8/shared/inter 512/hidden 2048/Q4+Q5\|Q6/W8+W8); иначе новый op |
| MTP + DFlash механика (verify, taps, ReplaySSM, alignment, Graph) | **as-is** + новый target-конфиг (геометрия/веса/биндинг) |
| Artifact container/binder/layouts | **as-is** + новые `model_id`/`weights_id`; новый layout identity только при новых числовых форматах (two-bit experts?) |
| Конвертер-инфраструктура (`tools/convert/qwen3_6/common/`) | **as-is** + новый пакет `tools/convert/qwen4_exp/` |
| Registry-паттерн (Package alias / Loaded / Instance / `ActiveTarget` / dispatch) | **паттерн as-is**, новые записи |
| `src/targets/qwen4_exp/` (config, `detail::Variant`, bindings, package, model-view, 3 leaf payload) | **с нуля** |
| QSA-indexer (sparse attention scoring + top-k) | **с нуля** (новый op + контракт + oracle) |
| PLE n-gram proposer (таблица n-gram, prefetch) | **с нуля** (новый op/механизм + oracle; данные PLE — новый resource) |
| Hyper-connection 4-stream residual | **с нуля** (новый op/state + oracle) |
| Disk expert streaming (read pool, кэш, prefetch по route) | **с нуля**: расширение binder-материализации (`Host`/`MappedHost`) или новый механизм; ближайший предшественник — `expert_storage` (VMM 50/50, §3.4) |
| Qwen4 model/artifact docs + конвертер-рецепты + draft head | **с нуля** (по образцу 35B-A3B) |

**Ключевые ограничения при интеграции:**

1. **TP:** эталон a3b — TP1-only. Если Qwen4 по ТЗ идёт как TP2
   (`docs_qwen4/README.md`: «основная конфигурация TP2»), опорой служат
   TP2-лифы 27b (repo-level TP2 существует только там); двухкарточный a3b-режим
   (storage) — не TP и не образ для TP2-исполнения.
2. **Эксперты уже «не на вычислительном GPU»** (VMM на вторую карту) —
   disk streaming это обобщение того же требования (experts off the compute
   card), но с другим backing (диск/host, а не вторая VRAM) и с динамической
   подгрузкой вместо резидентной маппинга.
3. **VRAM:** 16 GB/карта; routed bank 35B-A3B занимает ~11.97 GiB на карту —
   у Qwen4 с disk-streaming резидентная часть может быть меньше, но state
   (KV/GDN/ReplaySSM) по-прежнему в headroom вычислительной карты; бюджет
   считать по схеме §3.5.
4. **Закрытые идентичности:** новая модель = кодовые изменения реестров
   (reader, layouts при новых форматах), а не конфиг.
5. **Один oracle на FP-оп**, family-код не копировать, коммиты — только по
   запросу.

---

*Конец среза. Числа VRAM/размеров тензоров — расчётные по registered-геометрии
форматов; перед проектными решениями пересверить по реальному Qwen4-артефакту
и `qwen4-memory-v100x2.md`.*