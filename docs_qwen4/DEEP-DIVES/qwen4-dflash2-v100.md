# DFlash2-драфтер RadixArk для Qwen4-35B-A3B на 2×V100 (T18)

> Статус: план (2026-12-08). Решение: **adapt SRC2** — строка #13 [ADOPT-DECISIONS](../REFERENCE-FORK/ADOPT-DECISIONS.md)
> (`:41`); задача **T18** [SPEC](../START/SPEC-qwen4.md) (`:242-256`); гейт **G04** (`:273-276`).
>
> Главный вывод: противоречие «нет DFlash-головы в чекпоинте SRC1» vs «3× на 2×V100 у SRC2»
> разрешается: DFlash2 — не голова модели, а **отдельный релизный пакет RadixArk/Qwen4-35B-A3B-Dflash2**
> (SGLang release, 790 МБ BF16), прикрепляемый к артефакту конвертером — аналог companion
> DFlash2-пакета у Qwen3.8-27B (противоречие #1 `ADOPT-DECISIONS.md:55`; Q5 `BLOCKED.md:32-36`;
> `BASELINE-OUR-REPO.md:465`).

## 1. Зачем этот див

T18 — портировать DFlash2-драфтер для `qwen4_exp` из SRC2 (коммиты `3255f5b71`, `5d8f7cea9`,
`e227fb0a7`; `dflash.md:378-416`) (SPEC `:242-244`); до T18 единственный speculative-путь —
MTP(5) (SPEC `:253`). Противоречие, которое разрешает див:

| Сторона | Факт | Источник |
|---|---|---|
| SRC1 (suishixingkong, tip `c6d0df7b`) | «Qwen4-35B-A3B has no DFlash head»: `DFlashConfig::supported=false`; feature-флаги `dflash()/optimized_proposal()/volta_fast_decode` отвергаются в `bind_artifact` | `SUISHIXINGKONG-QWEN4.md:76` |
| SRC1, тот же tip | STALE-комментарий «The MTP block and DFlash head stay in the checkpoint and are bound by nothing» — на деле MTP связан и выполняется (`create_program` полностью связан), DFlash в чекпоинте артефакта **нет** | `SUISHIXINGKONG-QWEN4.md:44,78` |
| SRC2 (kinoyu, tip `e227fb0a7`) | DFlash2 измерен на 2×V100: **335.6 / 330.3 tok/s против 113.1 baseline ≈ 3×**, 100% byte-exact | `KINOYU-QWEN4.md:366-367,435` |

Разрешение: пакет — отдельный артефакт, а не часть весов модели (BLOCKED Q5: «пакет —
отдельный артефакт»). Значит, T18 = прикрепить пакет (attach-конвертер) + перенести механику
на наш `qwen3_6`-каркас; «3×» SRC2 воспроизводимо только при наличии пакета (Q5).

## 2. Архитектура RadixArk-драфтера

Пакет: `RadixArk/Qwen4-35B-A3B-Dflash2`, SGLang release, BF16 safetensors **790 МБ**;
`--matrix-format q8_0` → **−251 МБ** в артефакте (codebook'и селектора остаются BF16;
`KINOYU-QWEN4.md:389,401-403`; `dflash.md:413-416`).

Геометрия (`dflash.md:384-394`; `KINOYU-QWEN4.md:390-400`):

| Параметр | Значение |
|---|---|
| Hidden H | 2048 (hidden target'а) |
| Draft-слои | 5, **все local**, causal внутри блока |
| Intermediate | 6144 |
| Q / KV heads | 16 / 2 × 128 |
| Target-блоки (тэпы) | `[19,23,27,31,35]` (0-indexed) |
| Окно S | 2048 |
| Norm eps / RoPE theta | 1e-6 / 1e7 |
| Динамическая конволюция | 2 tap, group width 16 |
| Селектор кандидатов | предшественник/последователь codebook, rank 256, top-16 greedy walk |

**feature = `attention_read`**: блок l+1 читает **4 потока гипер-связи** (PLE исключена);
релиз не указывает, какое редукцию потоков использовало обучение, и SGLang (`c19e9c7d`) тэпы
для этой архитектуры не подключает — выбор опирается на ablation SRC2 (см. §3) (`dflash.md:399-400`).

**Тэпы vs QSA-расписание (Q6!)**: семейное расписание «каждый 4-й от 4-го» (1-idx 4,8,12,…,40 =
0-idx {3,7,11,15,19,23,27,31,35,39}) → `[19,23,27,31,35]` — 5 из 6 последних QSA-блоков, один на
«группу» из 4 GDN-блоков: **не противоречие** (CHANGELOG E-02), но сверка с фактическим чекпоинтом
— Q6 (`BLOCKED.md:37-41`); при ином расписании тэпы пересчитываются.

**Окно S=2048**: драфтер видит только последние 2 048 позиций; фикс `5d8f7cea9` — конец окна
не раньше prompt-шага (`KINOYU-QWEN4.md:427-428`).

**Ring-lane**: при commit контекст K/V материализуется в per-sequence ring lane:
5 слоёв × (2B K + 2B V) × 8 heads × 128 × 2048 = **40 МиБ на последовательность**
(`KINOYU-QWEN4.md:413-416`; формула SRC2 дословно — «8 heads», а не 2 KV-heads: кольцо хранит
контекст-проекции на 8 голов; сверить с фактическим пакетом при T18).

**K=7**: дефолт RadixArk; SRC2 мерял K 1..15 через `--draft-tokens` (`KINOYU-QWEN4.md:419-420`; SPEC `:247`).

**Coupled acceptance**: как у MTP — каждый commit-токен есть собственный draw target-модели
при любой температуре → **byte-exact** (100% в таблицах SRC2); `--draft-min-p P` — верификация
до первого драфта с selector-уверенностью (softmax 16 рёбер, температура 1) ≤ P (ранний стоп;
`dflash.md:368-372`; `KINOYU-QWEN4.md:417-420`).

**Выполнение**: proposal одной последовательности — replay CUDA Graph block-ширины, commit —
graph его run length (оба захвачены в warm-up); мультисеквенсный батч — eager; при TP драфтер
на head-устройстве (`dflash.md:373-376`). Наш план: drafter на rank 0 (`ARCHITECTURE-qwen4.md:118`).

```mermaid
flowchart LR
  T["Target Qwen4: 10 QSA-блоков<br/>тэпы l ∈ {19,23,27,31,35} (0-idx)<br/>сверка с расписанием = Q6"]
  T -->|"feature: attention_read — 4 HC-потока блока l+1 (PLE исключена),<br/>S=2048 последних позиций"| F
  F["5 локальных causal-слоёв драфтера<br/>H 2048, inter 6144, 16Q/2KV×128<br/>conv 2 tap; ring-lane KV 40 МиБ/seq"]
  F --> P["masked-блок K+1 (K=7): anchor + K mask<br/>предложение: selector top-16, rank 256"]
  P --> V["Target-verify, coupled acceptance:<br/>draft-токены == teacher-forced → byte-exact<br/>min-p: ранний стоп при confidence ≤ P"]
  V -->|committed| T
```

## 3. Почему 3× на 2×V100

Замеры SRC2 (2×V100, INT8 KV, `KINOYU-QWEN4.md:360-377`):

| Сценарий | effort | ctx | no-draft tok/s | MTP (d=2) | DFlash2 (d=7, min_p=0.6) |
|---|---|---:|---:|---:|---:|
| AIME-2026 #1 | high | 1024 | **113.1** | 136.5 (2.13 accepted) | **335.6** (6.05) / 330.3 INT8 (6.03), 100% byte-exact |
| code python | high | 512 | 114.4 | 167.0 (2.09) | **192.1** (2.80) |
| code python | off | 256 | 113.9 | — | **213.0** (3.45) |
| story en mystery | high | 512 | 114.7 | — | 157.9 (2.15) |

Свободная VRAM при d=7: **530.1 МиБ (INT8) / 426.1 МиБ (BF16 KV)** на 16 ГиB (`KINOYU-QWEN4.md:377`).
Ускорение — произведение двух факторов:

1. **Высокий accept-rate.** Ablation (3090, UD-IQ4_XS, greedy, K=7; `dflash.md:404-411`):

   | Feature в 5 тэпах | accepted: code no-thinking | accepted: AIME #1 thinking |
   |---|---:|---:|
   | **attention_read блока l+1** | **3.95** | **5.89** |
   | Mean четырёх потоков (stream_mean) | 2.47 | 4.26 |
   | Один поток (каждый из 4) | 1.38–1.72 | 1.46–2.86 |
   | Read финального миксера | 2.57 | 4.85 |
   | Mean блоков l−1 / l+1 | 2.29 / 2.54 | 3.65 / 4.35 |
   | Attention read собственного блока l | 1.91 | 3.06 |

2. **Дешёвый drafter**: 790 МБ (539 МБ Q8_0) весов, 5 малых local-слоёв с окном S=2048;
   coupled acceptance — принятые токены приходят собственным draw target'а (нет отказов),
   100% byte-exact → нулевая потеря качества.

Выбор K=7: при d=7 на AIME-high 6.05/6.03 accepted; SRC2 покрыл K 1..15 — 7 — дефолт RadixArk,
min_p=0.6 обрезает хвост неуверенных драфтов.

## 4. Наша инфраструктура: что есть, что добавляем

**Есть** в нашей базе (tip `6e454d33`, семейство `src/targets/qwen3_6`; `BASELINE-OUR-REPO.md:455-477`):

- verify/taps: `mtp_impl.h`, `speculative_target_impl.h` (verify-раунд, accept/commit),
  `dflash_impl.h`, `dflash_context{,_impl}.h` (драфтер читает feature taps из target-резидуала);
- `schedule.h`: `MtpBatchContext`, `DFlashBatchContext`, `DFlashAppendContext`, `CandidateFoldStream`,
  `MtpGqaEnvelopes`, `DFlashEnvelopes`, `TargetVerifyFrameView`, `MtpBridgeInput`,
  `MtpBridgeMode{None,BeforeSuffix,AfterExactHit}`;
- `mtp_alignment.h` (`MtpAlignmentWindow`, `plan_mtp_alignment_window`); `linear_state_slots.h`
  + op `gdn_replay` = **ReplaySSM** (GDN-состояние переиспользуется для verify-окна);
  CUDA Graph capture speculative-раундов, `TextPhase{Prefill, Verify}`;
- DFlash2 у 35b-a3b **TP2-квалифицирован** на `6e454d33` (`KINOYU-QWEN4.md:519`); прецедент
  companion-пакета — DFlash2-пакет 27B (read-only `binder.has_tensor`-probe) (`BASELINE-OUR-REPO.md:465`).

Геометрия DFlash по таргетам (наши `config.h` на `6e454d33`):

| Параметр | 35b-a3b (`config.h:71-97`) | 27b (`config.h:76-96`) | Qwen4 (план, T18) |
|---|---|---|---|
| Слои | 6 (local 5 + full 1) | 5, все local | 5, все local |
| Тэпы | {1,6,11,16,22,27,32,37} | [5,19,33,47,61] | [19,23,27,31,35] (Q6) |
| Feature | hidden (rows 16384) | hidden | **attention_read: 4 HC-потока блока l+1** (стек [8192, T] FP32) |
| Attention | SWA 4096 (0–4) + full (5) | window 2048 (local_capacity) | window S=2048 (ring-lane) |
| Q/KV | 32/8 × 128 | 32/8 × 128 | 16/2 × 128 |
| Mask | 248077 | 248070 | свой (из пакета) |
| Max draft | 15 | 7 | 7 |
| Объекты | 51 (W8+BF16) в главном артефакте | **companion-пакет** | **companion-пакет RadixArk** (Q5) |

**Добавляем (T18)**:

1. **Attach-конвертер** `tools/convert/qwen4_exp/attach_dflash2.py` — из SRC2 `scripts/pods/attach_dflash2.py`,
   класс **direct** (`KINOYU-QWEN4.md:523`): пакет в артефакт, как DFlash2-пакет у 27B.
2. **Ring-lane window-ядро** — порт Volta SIMT FlashDecoding: SRC2 `src/ops/softmax_attention/
   sliding_window/kernel.cuh` (398 строк) → новые ops в `src/ops` (`KINOYU-QWEN4.md:518`):
   Volta-native `sliding_window_attention_sm70_split_partial_kernel`, `swa_sm70_unpack_bf16x8`
   (uint4 → 8 float), `swa_sm70_subwarp8_sum`, uint4 q/k/v-загрузки; `launch.cu` выбирает sm70-ядро
   при `DeviceTier::Volta`.
3. **Feature-taps для 4-потокового стека**: у 27b/35b-a3b feature = hidden (concat тэпнутых
   резидуалов); у Qwen4 драфтер читает `attention_read` четырёх HC-потоков блока l+1.
4. **Coupled acceptance в verify**: draft-токены == teacher-forced target-токены (byte-exact) — переиспользуем verify-механику MTP.

## 5. План T18

Шаги (SPEC `:242-256`):

1. **Чекпоинт пакета** — Q5 (`BLOCKED.md:32-36`): доступен ли `RadixArk/Qwen4-35B-A3B-Dflash2` на стенде; блокирует T18, не блокирует G01–G04.
2. **Attach-конвертер** → наш `tools/convert/qwen4_exp`; пакет в артефакт (прецедент 27B); VRAM-опция: `--matrix-format q8_0` → −251 МБ.
3. **Oracle draft-математики**: независимый наивный FP32-оракель на FP-op (AGENTS.md; SPEC `:254`).
4. **Byte-exact coupled acceptance**: draft-токены == teacher-forced target-токены на фикс-префиксе (SPEC `:255`).
5. **Замер** accept-rate и tok/s: **MTP-only vs MTP+DFlash2** → CHANGELOG (референс SRC2: 113 → 330–336 tok/s; SPEC `:255-256`).

Связанность:

- До T18 единственный speculative-путь — **MTP(5)** (T12; SRC1 `c6d0df7b`; SPEC `:193-197,253`).
- T18 **не нужен для G02** (T04+T05, 1×V100 TP1 ~8K ctx; SPEC `:133-144`) и **G03** (TP2-смоук + parity с TP1-golden; SPEC `:202-207`).
- **G04**: после каждой T14–T20 — сборка `build-v100/` + oracle-тесты + замер «до/после»
  (1 request, 85K ctx, MTP5; нулевой/отрицательный эффект → `[~]` с причиной) (SPEC `:273-276`).
- **G05/T21**: MTP5 + опционально DFlash2 (K=7, если T18 принят); baseline-сравнение MTP-only vs
  MTP+DFlash2, 262K vs 85K ctx; референс SRC2 — порядок величины, **не** критерий приёмки (SPEC `:280-285`).
- VRAM-бюджет: пакет 790/539 МБ + ring-lane 40 МиБ/seq + KV драфтера; у SRC2 при d=7 свободная VRAM на 16 ГиB = 530.1 МиБ (INT8 KV).

## 6. MTP vs DFlash2: матрица и рекомендация

Данные SRC2:

| Сценарий | Железо | ctx | no-draft | MTP | DFlash2 |
|---|---|---:|---:|---:|---:|
| AIME-2026 #1 (high) | 2×V100 | 1024 | 113.1 | 136.5 (2.13) | **335.6 (6.05)** / 330.3 INT8 (6.03) tok/s |
| code python (high/off) | 2×V100 | 512/256 | 114.4 / 113.9 | 167.0 (2.09) | 192.1 (2.80) / 213.0 (3.45) tok/s |
| story (high) | 2×V100 | 512 | 114.7 | — | 157.9 (2.15) tok/s |
| code / AIME (greedy) | 3090 | ≥ 3 965 | — | 2.26–2.38 accepted | 2.18–2.55 accepted (проигрывает) |
| 1M (INT8 KV) | Blackwell 96 ГиB | 1 048 576 | 288.7 → 177.4 | 442.9 → 238.5 (2.09) | **500.5 → 255.4 (2.19)** tok/s |
| 1M (host-эксперты) | 3090 | 1 048 576 | 91.0 | 107.4 (1.84–2.30) | 102.5 (1.82–2.22) tok/s |

(`KINOYU-QWEN4.md:360-377,437-438,488-491,464-465`.) Замеры SRC2 на 2×V100 — при ctx 256–1024,
данные 1M — на Blackwell/3090; наши замеры появятся при T18: G04 — 85K ctx, G05 — 262K vs 85K
(SPEC `:274,285`). Цена MTP-блока поверх prompt: 3–11% (от 3 965 токенов), DFlash2 — ≤3% (`KINOYU-QWEN4.md:483`).

**Рекомендация (план)**: **MTP — всегда** (дефолтный speculative-путь до и после T18);
**DFlash2 — при ctx > ~32K и VRAM-запасе** (пакет + ring-lane 40 МиБ/seq + KV драфтера).
На 1M Blackwell DFlash2 чуть сильнее MTP (2.19 vs 2.09), на 3090-классе — слабее; на коротких
prompt'ах DFlash2 проигрывает. Финальное решение — по нашим замерам 85K/262K на 2×V100.

## 7. Риски

1. **Сверка тэпов (Q6)**: `[19,23,27,31,35]` = 5 из 6 последних QSA-блоков только при семейном
   расписании «каждый 4-й от 4-го»; сверка с чекпоинтом на T03 (конвертер лопнет по EXPECTED_*),
   при ином расписании тэпы пересчитываются (`BLOCKED.md:37-41`; CHANGELOG E-02).
2. **Чужой формат drafter'а**: 790 МБ BF16, RadixArk-геометрия (H 2048, 16Q/2KV, rank-256 codebook'и,
   conv 2 tap) — ни 27B (taps [5,19,33,47,61], mask 248070), ни 35b-a3b (6 слоёв, 8 тэпов, mask 248077);
   конвертер обязан сверить тензоры жёстко; Q8_0 — ggml reference rounding (отдельный точностной профиль)
   (`dflash.md:413-416`; `BASELINE-OUR-REPO.md:464-465`).
3. **CUDA Graph на seq vs наш graph-контракт**: SRC2 replay'ит graph block-ширины (proposal) и
   graph run length (commit) per sequence; наш контракт — capture speculative-раундов + `TextPhase`;
   чужой рантайм не переносится (`KINOYU-QWEN4.md:524`); маппинг seq-level graph'ов на наш graph frontier
   — основная адаптационная работа.
4. **Деградация на длинном контексте**: на 3090 DFlash2 < MTP от ~3 965 prompt-токенов (2.18–2.55
   vs 2.26–2.38 accepted) и при 1M (102.5 vs 107.4 tok/s); на 1M Blackwell — обратная картина
   (2.19 vs 2.09). Профиль по длине обязателен (замеры T18: 85K/262K).
5. **Byte-exactness coupled acceptance — главный oracle**: draft-токены == teacher-forced
   target-токены на фикс-префиксе (SPEC `:255`) + наивный FP32-оракель draft-математики (SPEC `:254`).
6. **Q5**: доступность пакета на стенде; пока нет — T18 заблокирован, MTP(5) — единственный speculative-путь (G02/G03 не затрагиваются).

Сверено с: SRC2 `qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git` (ветка `qwen4-35b-a3b-v100`, tip `e227fb0a7`)
`docs/maintainer/dflash.md:368-416`, DFlash2-коммиты `3255f5b71`/`5d8f7cea9`/`e227fb0a7`;
`KINOYU-QWEN4.md:360-377,382-438,464-465,469-491,505-524`; SRC1 `qwen4__suishixingkong__ninfer-v100xN.git`
(ветка `master`, tip `c6d0df7b`) через `SUISHIXINGKONG-QWEN4.md:16-20,44-48,76-78`;
`ADOPT-DECISIONS.md:29-41,55,58`; `BLOCKED.md:32-41` (Q5, Q6); `CHANGELOG-qwen4.md:22,32` (D-05, E-02);
`SPEC-qwen4.md:133-144,193-197,242-256,273-276,280-285`; `ARCHITECTURE-qwen4.md:15,30,118,218`;
`BASELINE-OUR-REPO.md:455-477`; наша база (ветка `qwen4`, tip `6e454d33`):
`src/targets/qwen3_6_35b_a3b/impl/config.h:71-97`, `src/targets/qwen3_6_27b/impl/config.h:76-96`.