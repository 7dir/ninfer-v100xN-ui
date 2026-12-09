# qwen4-model.md — геометрия Qwen4-35B-A3B: что считать и где в family

> **Файл истины: «математика и параметры» (для oracle-задач T04 и config-сверок T03/Q6).**
> Решения — [../REFERENCE-FORK/ADOPT-DECISIONS.md](../REFERENCE-FORK/ADOPT-DECISIONS.md) ·
> задачи — [../START/SPEC-qwen4.md](../START/SPEC-qwen4.md) · память — [qwen4-memory-v100x2.md](qwen4-memory-v100x2.md).
> Статус: 2026-12-08 — геометрия подтверждена тремя источниками (наш baseline-документ, отчёты
> SRC1/SRC2, прямые чтения `$SRC1:src/targets/qwen4_exp/impl/config.h` и config.json релиза);
> оставшееся — per-layer расписание QSA (Q6).

## 1. Параметры (tabula)

| Группа | Параметр | Значение | Примечание |
|---|---|---|---|
| базовые | hidden | 2048 | |
| | layers | 40 = 10 QSA + 30 GDN | расписание: `is_full_attention_layer` — каждый 4-й от 4-го (1-idx 4,8,12,…,40) — **Q6** |
| | GQA | 16 query : 2 KV, head_dim 256 | 16:2 = 8×; KV-поток тонкий (TP2-срез 1 KV head/ранк) |
| | rotary_dim | 64 | из 256 |
| | vocab | 248320 | |
| | rope_theta | 1e7 | |
| | context | native 1 048 576 | релиз 262144 (D-06); 1M experimental |
| | scales (KV/act) | 0.0625 / 0.08838834764831845 | фиксированные (конвертер EXPECTED) |
| GDN (30 слоёв) | key heads | 16 × 128 | |
| | value heads | 32 × 128 | |
| | conv | k=4 | |
| | output gate | **sigmoid** (`gdn_gate_silu=false`) | жёсткое (D-08); SiLU-чекпоинты конвертер отклоняет |
| QSA indexer (10 слоёв) | query heads | 4 × 128 | |
| | key head | 1 × 128 | compression 4: 1 поул-ключ / 4 токена |
| | budget | 2048 токенов = 512 блоков (4-токенные) | tail = последние токены (размер — в config SRC1) |
| HC (hyper-connection) | streams | 4 × 2048 (стек 8192) | low-rank mixer 256; `hc_rows` 8192 |
| PLE | слой инъекции | `ple_layer = 1` (`ngram_layer_index = 0`) | embedding 2048 |
| | ngram order | 3 (trigram) | `heads_per_order = 8` |
| | heads | (order−1)×8 = 2 × 8 = 16 | ngram_width = 2048/16 = **128 значений/строку** |
| | conv | k=4, dilation 3 | |
| | hash spec | FNV-1a 64: vocab 248320, base 1e7, divisible 512, seed 1234 | таблица 160 003 584 строк × 128 |
| MoE | experts | 256, top-8 | + shared expert (width 512 = ширина routed) |
| | expert width | 512 | 3 проекции/эксперт (gate/up/down), интер 512 |
| | банк | 256 × 41 слоёв (40 + MTP) = 10 496 экспертов | **Q2G64_F16S**: 884 736 B/эксперт (0.28125 B/value) |
| MTP | слои | 1, на 4-потоковом стеке | state_rows = hc_rows (8192); max 5 draft |
| DFlash2 (опц., T18) | слои drafter'а | 5 локальных causal | H 2048, inter 6144, 16 Q / 2 KV × 128 |
| | feature | `attention_read` (4 HC-потока блока l+1) | тэпы целевых блоков [19,23,27,31,35] 0-idx (**Q6**); окно S=2048, K=7 (RadixArk) |
| | размер пакета | BF16 790 МБ / Q8_0 ~539 МБ | пакет RadixArk — отдельный артефакт (Q5) |
| Vision (биндится, T-не-текст) | tower | 27 блоков × 1152, patch 16 → 2048 | `supports_vision=false` (D-07) — только binding |

## 2. Поток резидуала (HC) — что именно считается в слое

```
h_in (стек 8192 = 4 потока × 2048)
  → mixer: low-rank 256 (W_down 8192→256, W_up 256→8192) — 4 потока перемешиваются
  → h (2048 = проекция стека на слой) → слой:
       QSA:   indexer(append поул + select 512) → sparse-attn(блочные KV + tail)
       GDN:   chunked linear attention (16k/32v × 128, conv k=4, sigmoid-гейт)
       PLE (только ple_layer=1): ngram-lookup (FNV-1a, 16 head, width 128)
                                 → conv k=4 d=3 → +2048 в residual
  → out (2048) → gated RMSNorm (sigmoid-гейт) → MoE:
       router: top-8/256 + shared-гейт (side-stream — T16)
       experts: Q2G64-срез (per-rank, T07)
  → h_out (стек 8192, 4 потока) → следующий слой
после 40: MTP-слой (на 4-потоковом стеке; state_rows=8192) → verify/accept (≤5)
```

Ораклы (T04) покрывают каждый узел: hyper_connection (FP32 mixer), ple_inject (FP32 + точный
хэш), ngram_rows (точный lookup), qsa_indexer (FP32 select), sparse_attention (FP32/FP64 softmax
по выбранным блокам — НЕ по всем), kv_stream (точность = битовая страница), moe_route (FP32
top-k + shared-гейт), moe_experts (точный Q2-декод: 2's complement [−2,1) × binary16 scale).

## 3. Где живёт в family (после L0)

| Вещь | Владелец | Почему |
|---|---|---|
| `Variant::qwen4_exp` (флаги HC/PLE/QSA/Q2) | `src/targets/qwen3_6/impl/variant.h` | compile-time peer — семейный контракт |
| HC/PLE/QSA-изоляция в семейных алгоритмах | `if constexpr (Variant::…)` | одноместные 27b/35b-a3b не получают HC-код (G01-регрессия) |
| 8 новых ops (см. ARCHITECTURE §2) | `src/ops/<op>/` | семантическая закрытость = владелец (AGENTS.md) |
| Q2G64 layout identity | `tools/artifact/storage_layouts` + C++-парность | новый layout код (не «Q4G64-на-вход») |
| identity `qwen4-35b-a3b/groupwise-int` | `.ninfer` v2 реестр (reader.cpp) + binder `qwen4_exp` | новые model_id/weights_id; RECIPE_ID `qwen4_exp-v1` |
| 3 семейства листьев (attention/GDN/post-mixer) | `src/targets/qwen4_exp/leaves.*` | алиас семейных типов, свои payload'ы |
| PLE-таблица / Q2-банк / DFlash2-пакет | данные артефакта (binder materialize) | не семейный контракт |

## 4. TP2-срез весов (для T06/T08–T12)

| Компонент | Срез | Комментарий |
|---|---|---|
| dense GEMM (embed/proj/norms) | row/column по 2048 | 27b-линия как образец |
| GQA 16:2 | 8 q / 1 KV head на ранк | KV-поток: 1×256/ранк на QSA-слой |
| QSA indexer | 2 q-head / 1 k-head (поул 128→64) на ранк; **глобальный** select | T09 |
| GDN 16k/32v | 8k / 16v на ранк | state 128×128/v-head × 16 × 4B ≈ 1 MiB/слой → ~30 MiB/ранк |
| HC | стек 4096/8192 на ранк; low-rank 256 — все потоки, **allreduce миксера** | T08 |
| PLE | 8 из 16 head на ранк; **host mmap общий** (160 003 584×128) | T11 |
| MoE-банк | **128/256 экспертов на ранк, резидентно** (4.33 GiB); глобальные индексы (T07) | shared expert — оба ранка (side-stream T16) |
| MTP | state 4096/8192 на ранк; verify — все ранки | T12 |
| DFlash2 (T18) | drafter rank-0 (selector + draft-attention); target-verify — все ранки | по образцу TP4-DFlash2 у нас (27b-линия) |

allreduce-точки (T13): HC-миксер, QSA-attention out, PLE-проекция, MTP-миксер, proposal argmax
(шардированный — T09). Транспорт — Q3 (NVLink vs PCIe-P2P vs UVA-staging).

## 5. Что НЕ в этой модели (проверка scope)

- Draft-головы в основном чекпоинте **нет** (SRC1: `DFlashConfig::supported=false`) — drafter =
  отдельный пакет RadixArk (D-05, Q5).
- Vision — биндится (артефакт не отклоняет), target text-only (D-07).
- Chunked GDN prefill — у SRC1 stock (без заявленных улучшений); не добавляем.
- PP, C>1 — вне контракта (single request; PP2 — только 27b-эксперимент).

## 6. Открытое (сверки)

- **Q6**: per-layer расписание QSA (каждый 4-й?) — конвертер T03 ловит несовпадение (EXPECTED_*);
  от расписания зависят тэпы DFlash2 (D-05) и бюджет KV (по 10 QSA-слоям).
- Tails QSA (размер tail-окна в budget 2048) — сверить с config SRC1 при T04 (oracle-формы).
- Vision-объекты в артефакте: счёт 32 760 объектов включает ли tower — сверить в T03 отчёте
  конвертера (`.conversion.json`).