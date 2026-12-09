# CHANGELOG-qwen4.md — решения, коммиты, errata (ветка `qwen4`)

> **Файл истины: «что принято и почему» + «что закоммичено».** Решения о форках —
> [ADOPT-DECISIONS.md](../REFERENCE-FORK/ADOPT-DECISIONS.md) (здесь только ссылки).
> Коммиты — только по явному запросу пользователя (AGENTS.md); формат:
> `тип(qwen4): …` + строка в §1. Дата записи: 2026-12-08.

## 1. Коммиты (по мере появления)

| Дата | Коммит | Задача | Что | Проверка (гейт) |
|---|---|---|---|---|
| — | (пока нет; код не начат) | — | — | — |

## 2. Принятые решения (D-xx; детали + замер — в ADOPT-DECISIONS)

| ID | Дата | Решение | Источник | Задача | Статус |
|---|---|---|---|---|---|
| D-01 | 2026-12-08 | Каркас = **слияние SRC1** (13 коммитов, без `554eb556`); SRC2 = техники только (не мержится) | JOURNAL R1 | T01 | принято (план) |
| D-02 | 2026-12-08 | На каждую технику — один выбор (ADOPT-DECISIONS); двойных путей нет; принят adapt → старый путь удалён; нулевой эффект → `[~]` | RALPH-LOOP | все L3 | принято |
| D-03 | 2026-12-08 | TP2: Q2-банк **резидентен** 128/ранк (4.33 GiB/ранк); стриминг — только TP1 | ADOPT #10 | T07 | принято (план; проверка = VRAM-замер G03) |
| D-04 | 2026-12-08 | Формат таблицы ngram релиза — **Q5_1** (14.30 ГиБ = 15 360 344 064 B); BF16 (40.96 ГБ) — только oracle | ADOPT #9 | T14 | принято (план; oracle T04) |
| D-05 | 2026-12-08 | ДFlash2 = пакет **RadixArk/Qwen4-35B-A3B-Dflash2** (в модели draft-голов нет — противоречие #1); опционально после T18 | ADOPT #13 | T18 | принято (план; Q5) |
| D-06 | 2026-12-08 | Capacity первого релиза = **262144** (INT8-G64 KV, C=1); 1M = experimental профиль (рецепт SRC2) | ADOPT #15 | T19 | принято (план) |
| D-07 | 2026-12-08 | Vision: биндится в артефакт (27×1152-башня, patch 16→2048), **text-only target** (`supports_vision=false`) | ADOPT #14 | T03 | принято (план) |
| D-08 | 2026-12-08 | GDN output-gate = **sigmoid** (жёсткое, конвертер отклоняет SiLU-чекпоинты); `GatedNormGate`-default Silu не трогаем | ADOPT (противоречие #3) | T02/T03 | принято (план) |

## 3. Errata (ошибки в аналитических отчётах)

| ID | Где | Ошибка | Исправление |
|---|---|---|---|
| E-01 | KINOYU-QWEN4.md (первая ревизия) | невалидные hash: `aaf3188w6`, `fef85e63`, «уужее развёртывание» без hash | `aaf3188w6`→`18f8341e1`, `fef85e63`→`fef7a8e52`, narrower unrolling = `1c919bf67` (Приложение A) |
| E-02 | KINOYU-QWEN4.md (гипотеза) | «taps [19,23,27,31,35] противоречат семейному расписанию» | не противоречие: [19,23,27,31,35] 0-idx ⊂ {3,7,11,15,19,23,27,31,35,39} — 5 из 6 последних QSA-слоёв; точная сверка с чекпоинтом = Q6 |
| E-03 | SPEC-qwen4.md T14, ADOPT-DECISIONS #9, KINOYU-QWEN4.md 449/557, README, md-files-dev, qwen4-memory | «14.65 ГиБ» (Q5_1-таблица) — это 14 648 **MiB**, ошибочно подписанное GiB | 15 360 344 064 B (160 003 584 × 96) = 14 648.75 МиБ = **14.30 ГиB**; «2.8× меньше» = 2.67×; критерий приёма T14 перекалиброван на 15 360 344 064 B ± 1% (старый ±1% отклонял бы корректную таблицу) |
| E-04 | SUISHIXINGKONG-QWEN4.md (Приложение, строка tier-слоя) | пути `src/core/{device_tier.h,…,rope_yarn_schedule.cu}` | проверено `git ls-tree c6d0df7b`: `src/ops/common/{device_tier.h,pre_sm80.cuh,sm70_emulation.cuh,sm75_mma.cuh,radix_select.cuh}` + `src/ops/launcher/rope_yarn_schedule.cu`; строка исправлена |

## 4. Открытые вопросы (мост в BLOCKED.md)

| Q | Тема | Блокирует | Статус |
|---|---|---|---|
| Q1 | «NVLink v2 или SlimSaS PCIe P2P» (противоречие #5) | — | [CLOSED-2026-12-08] с оговоркой: топология = факт среды, не форка |
| Q2 | чекпоинт Qwen4 + ngram-таблица на стенде | T03 | [OPEN] |
| Q3 | `nvidia-smi topo -m` (NVLink vs PCIe-P2P) | G03 (и T10-сборку gather'а) | [OPEN] |
| Q4 | «насколько SRC1 отличается от upstream kinoyu» | — | [CLOSED-2026-12-08] 4 коммита-порта из того же upstream; см. SUISHIXINGKONG-QWEN4.md |
| Q5 | пакет DFlash2 RadixArk на стенде | T18 | [OPEN-NEW 2026-12-08] |
| Q6 | per-layer расписание QSA (каждый 4-й?) против чекпоинта | T03 (конвертер сам ловит) | [OPEN-NEW 2026-12-08] |

## 5. Provenance-таблица (компонент → hash; полная — ARCHITECTURE §9)

| Источник | Hash (коротко) | Что |
|---|---|---|
| $DST (наш tip) | `6e454d33` | база v0.3.1 (`master` = `qwen4`) |
| $SRC1 | `1028fde3` | PLE/HC/QSA-ops (каркас qwen4_exp) |
| $SRC1 | `9039bb49` | sparse attention + streamed KV |
| $SRC1 | `09eb5e17` | MoE router |
| $SRC1 | `bab91c00` | native experts + Q2G64 |
| $SRC1 | `2086db77` | disk expert streaming |
| $SRC1 | `58a0bd29` | текстовая геометрия |
| $SRC1 | `1367e647` | таргет-регистрация + ngram-таблица |
| $SRC1 | `e6f4544a` | HC в семейном рантайме |
| $SRC1 | `966e3bbb` | sparse attention в 10 слоях |
| $SRC1 | `37b9b7f9` | PLE-инъекция + MoE на стриминг-банке |
| $SRC1 | `2412ef52` | конвертер (qwen4_exp-v1) |
| $SRC1 | `067b839d` | GDN sigmoid + Vision |
| $SRC1 | `c6d0df7b` | MTP на HC-стеке (tip) |
| $SRC1 | `554eb556` | **SKIP** — Bonsai 2.5/Windows (48 файлов шума) |
| $SRC2 | `e227fb0a7` | Q5_1 ngram + DFlash2 (tip) |
| $SRC2 | `3255f5b71` | DFlash2 (часть 1) |
| $SRC2 | `5d8f7cea9` | DFlash2 (часть 2) + expert-резиденции |
| $SRC2 | `18f8341e1` | (ex `aaf3188w6`, E-01) |
| $SRC2 | `fef7a8e52` | (ex `fef85e63`, E-01) |
| $SRC2 | `1c919bf67` | narrower unrolling (+2.5%) |
| $SRC2 | `b1501daee` / `09d8227db` | router sort+loop (7.8 vs 11.9 µs) |
| $SRC2 | `a304be7c2` | FP16-TC MoE (idea/adapt T20) |
| $SRC2 | `ba98d6642` | dp4a (idea/adapt T20) |
| $SRC2 | `745952897` | MTP fast rounds |