# BLOCKED.md — реестр блокеров интеграции Qwen4-35B-A3B

> Формат: `Bxx [OPEN|IN-PROGRESS|DONE]` — симптом, корневая причина, решение, ссылка на задачу/гейт.
> Закрытые блокеры не удалять (append-only). Статус: 2026-12-08 (обновлено после анализа форков).

| ID | Статус | Симптом | Корневая причина | Решение | Задача/гейт |
|---|---|---|---|---|---|
| B00 | DONE | (блокеров кода нет) | — | — | — |

## Открытые вопросы (не блокеры — требуют проверки в ходе задач)

- [x] Q1. Геометрия Qwen4-35B-A3B (таблица из `$SRC1:src/targets/qwen4_exp/impl/config.h`) —
  **CLOSED 2026-12-08**: подтверждена тремя источниками (наш baseline-документ, отчёты SRC1/SRC2,
  прямые чтения config.h обоих форков): hidden 2048, 40 слоёв (10 QSA + 30 GDN), GQA 16:2×256,
  GDN 16k×32v×128 (sigmoid-гейт), MoE 256 top-8 + shared 512, QSA indexer 4q/1k×128 comp-4 budget
  2048, HC 4×2048/low-rank 256/hc_rows 8192, PLE (order 3, 16 head, width 128, FNV-1a spec
  vocab 248320/base 1e7/div 512/seed 1234), MTP-1, ctx 1 048 576, vocab 248320, rope_theta 1e7.
  Оставшаяся неопределённость — per-layer расписание QSA (→ Q6).
- [ ] Q2. Источник checkpoint для конвертера: какой именно released checkpoint (HF safetensors
  BF16? + ngram-таблица 160 003 584×128 отдельным файлом?) доступен локально/качается —
  **узкое место T03** (конвертер не запустить без него; EXPECTED_OBJECT_COUNT=32760, payload
  12 781 410 720 B сверятся автоматически). **OPEN** — до T03.
- [ ] Q3. NVLink-статус стенда: в заявке — «NVLink v2 / SlimSaS x8x8 PCIe v3 P2P» (двусмысленно).
  Проверить `nvidia-smi topo -m` **до G03** (пре-гейт): влияет на T10 (QSA-gather 1 МиБ/слой —
  NVLink дёшево, PCIe-P2P — замер) и на выбор транспорта (NVLink vs UVA-staging, как у WSL2).
  **OPEN** — не блокирует T01–T12, блокирует приёмку G03.
- [x] Q4. Держит ли family runtime `qwen3_6` расширение hyper-connection без изменения контрактов
  27B/35B-A3B — **CLOSED 2026-12-08**: SRC1 изолирует через `if constexpr (Variant::hyper_connected)`;
  реальные семейные диффы — 8 точек (list: ARCHITECTURE-qwen4.md §7: variant.h, post_mixer+model,
  GatedNormGate, DecoderStateSpec/PagedKVCacheLayout-регионы, paged_kv_storage лимиты, reader v2,
  storage_layouts); regression-покрытие = G01 (ctest 27b/35b-a3b + pytest qwen4_exp).
- [ ] Q5. **(NEW 2026-12-08)** Пакет **RadixArk/Qwen4-35B-A3B-Dflash2** (BF16 790 МБ; Q8_0 −251 МБ)
  на стенде: доступен ли/качается ли отдельный drafter-пакет (SGLang-релиз; у нас attach-конвертер
  `tools/convert/qwen4_exp/attach_dflash2.py` — T18). В самом чекпоинте модели draft-голов **нет**
  (SRC1: `DFlashConfig::supported=false`; противоречие #1 разрезано: пакет — отдельный артефакт).
  **OPEN** — блокирует T18, не блокирует G01–G04 (MTP достаточен).
- [ ] Q6. **(NEW 2026-12-08)** Per-layer расписание QSA: «каждый 4-й от 4-го» (family schedule
  `is_full_attention_layer`; 1-idx 4,8,12…40) — сверить с фактическим чекпоинтом на T03
  (конвертер сам лопнет при несовпадении block-форм, EXPECTED_*). Важно для T18: тэпы Drafter'а
  [19,23,27,31,35] 0-idx = 5 из 6 последних QSA-блоков при этом расписании; при другом расписании
  тэпы пересчитать. **OPEN** — до T03.