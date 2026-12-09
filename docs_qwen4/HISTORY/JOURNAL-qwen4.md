# JOURNAL-qwen4.md — датированный журнал процесса

> Append-only. Новое сверху. Факты с доказательствами (коммиты, файлы), решения с обоснованием,
> промежуточные состояния. Сводка «что сейчас» — в CHANGELOG-qwen4.md и SPEC-qwen4.md.

---

## 2026-12-09 (00:00) — Deep-dives завершены; финальная сверка цифр

### Что сделано

1. **Все 4 deep-dives готовы** (subagents): `qwen4-expert-streaming.md`, `qwen4-sparse-attention.md`,
   `qwen4-ple-ngram.md`, `qwen4-dflash2-v100.md` — прочитаны и сверены lead'ом: формат project_example,
   таблицы без кода (кроме mermaid), provenance file:line по SRC1 `c6d0df7b` / SRC2 `e227fb0a7`,
   строка «Сверено с:» в конце каждого.
2. **Erratum E-03 (едина, важно для T14)**: «14.65 ГиB» Q5_1-таблицы = 14 648 **MiB**, ошибочно
   подписанное GiB. Верное: 15 360 344 064 B (160 003 584 × 96) = **14.30 ГиB**; «2.8×» = 2.67×.
   Перекалиброваны: SPEC T14 (критерий приёма = 15 360 344 064 B ± 1%), ADOPT #9, KINOYU 449/557,
   README, BLOCKS, ARCHITECTURE, memory, md-files-dev.
3. **VRAM-бюджет пересчитан и сверён** (qwen4-memory-v100x2.md): TP2/ранк @262K INT8-KV ≈ **7.5–8.5 GiB**
   (residents Q2-банк 4.33 + dense + QSA-KV + indexer-планы + GDN ~30 MiB + workspace); @1M ≈ 10.5–11.5 (INT8) /
   ~13 (BF16) GiB device-only; G03-гейт: ≤ 9.5 GiB/ранк (headroom ≥ 6.5 GiB).
4. **GDN-состояние подтверждено ~30 MiB/ранк**: S = Σ k vᵀ, 128×128 на v-head × 16 v-head/ранк × 4B × 30 слоёв
   ≈ 1 MiB/слой (промежуточное «исправление» до 0.5 MiB отменено — ранговая матрица, не вектор).
5. RALPH-LOOP: исправлена опечатка «ровно 3 закрытые семейства листьев» → «ровно три закрытых семейства листьев».

### Состояние

Документальный набор **полностью завершён**: START (SPEC/ARCHITECTURE/BLOCKS/RALPH-LOOP) + DEEP-DIVES ×4 +
REFERENCE-FORK + HISTORY. Код не начат (план). Вход в исполнение — G00 → T01 (cherry-pick 13 коммитов SRC1).
Открытые: Q2 (чекпоинт + ngram-таблица), Q3 (`nvidia-smi topo -m`), Q5 (пакет RadixArk DFlash2), Q6 (per-layer QSA).

---

## 2026-12-08 (вечер) — Документальный набор завершён: SPEC + план интеграции

### Что сделано

1. **Все три отчёта аналитиков прочитаны полностью** (SUISHIXINGKONG-QWEN4.md, KINOYU-QWEN4.md,
   BASELINE-OUR-REPO.md); errata E-01 (hash'ы kinoyu) и E-02 (тэпы — не противоречие) — в CHANGELOG §3.
2. **Матрица решений** `REFERENCE-FORK/ADOPT-DECISIONS.md`: 19 строк (adopt/adapt/skip, один выбор
   на технику) + 5 разрешённых противоречий (DFlash-головы: пакет RadixArk; GDN-гейт: sigmoid;
   expert residency: TP2-резидентный 4.33 GiB/ранк; 1M-ctx: experimental; NVLink: факт среды Q3).
3. **Центральный план** `START/SPEC-qwen4.md`: 22 задачи (T01–T22) + 6 гейтов (G00–G05) в 5 слоях
   (L0 слияние SRC1 → L1 golden 1×V100 → L2 TP2 → L3 техники SRC2 → L4 квалификация).
4. **Остальной набор** (формат = `project_example/`): `START/BLOCKS-qwen4.md` (L0–L4 + симптом→блок),
   `START/RALPH-LOOP.md` (промпт нового окна + жёсткие запреты, AGENTS.md),
   `START/ARCHITECTURE-qwen4.md` (дерево, mermaid family/TP2, §7 — 8 фактических семейных диффов,
   §9 provenance), `HISTORY/CHANGELOG-qwen4.md` (D-01…D-08, E-01/E-02, Q-мост, provenance-hash),
   `HISTORY/BLOCKED.md` обновлён (Q1 CLOSED, Q4 CLOSED, Q2/Q3 OPEN, **Q5 NEW** пакет DFlash2,
   **Q6 NEW** per-layer QSA-расписание).
5. **Deep-dives**: 4 запущены субагентами (expert-streaming, sparse-attention, ple-ngram,
   dflash2-v100); 2 пишу сам (qwen4-model, qwen4-memory-v100x2).
6. Сверка: cherry-pick-список $SRC1 проверен git'ом (13 qwen4-коммитов; `554eb556` = Bonsai — skip).

### Ключевые решения (D-xx, детали — CHANGELOG §2)

- D-01: SRC1 = слияние (13 коммитов), SRC2 = техники только.
- D-03: TP2-банк Q2 **резидентен** (4.33 GiB/ранк) — стриминг = TP1-only.
- D-04: ngram-таблица = Q5_1 (14.65 ГиБ); BF16 40.96 ГБ — oracle.
- D-05: DFlash2 = отдельный пакет RadixArk (в модели голов нет), опционально, после T18.
- D-06: релиз = 262144 ctx (INT8-G64, C=1); 1M = experimental.
- D-07: Vision биндится, text-only target. D-08: GDN sigmoid — жёсткое.

### Точка входа для реализации

G00 [HUMAN] (стенд: чекпоинт Q2 + ngram-таблица, `nvidia-smi topo -m` → Q3, CUDA 12.8) →
T01 cherry-pick. Код НЕ начат (R3). Запустить RALPH-LOOP.md после G00.

---

## 2026-12-08 — Запуск анализа и карта интеграции

### Контекст

Поставлена задача: два внешних форка по-своему добавили поддержку новой модели **Qwen4-35B-A3B**
(`Qwen4ExpForCausalLM`). Нужно проанализировать их изменения и составить план интеграции в наш
форк/ветку **без дублирования, с взаимным использованием лучших техник каждого**.

Стенд: 2× Tesla V100-SXM2 16 GB, sm_70, CUDA 12.8, заявка «NVLink v2 / SlimSaS x8x8 PCIe v3 P2P»
(см. BLOCKED.md Q3 — проверить `nvidia-smi topo`).

### Topology (проверено git'ом, 2026-12-08)

| Репозиторий | Ветка | Состояние |
|---|---|---|
| `7dir__ninfer-v100xN-ui.git` (наш) | `master` = `qwen4` = `6e454d33` (v0.3.1) | пустая ветка qwen4, работа предстоит |
| `qwen4__suishixingkong__ninfer-v100xN.git` (SRC1) | `master` | `6e454d33` + **14 коммитов**, 135 файлов, +17029/−357 — ПРЯМОЕ продолжение нашего кода |
| `qwen4__kinoyu-ai__ninfer-v100xN-Inkling-2-mini.git` (SRC2) | `qwen4-35b-a3b-v100` @ `e227fb0a7` | большое расхожденное дерево (`src/models/`), 132 коммита по `src/models/qwen4_exp`, PR-номера до #626 |

- SRC1 = mergeable continuation: `git merge`/`cherry-pick` механически возможен; первый коммит
  `554eb556` (Ternary Bonsai 2.5 27B + Windows builds) — не-qwen4, кандидат на исключение.
- SRC2 = merge невозможен (разные деревья: `src/models` vs `src/targets`, другой runtime);
  переносим только техники (V100 sm_70 TP2 DFlash2, n-gram UD-Q5_K_XL/Q5_1, MoE route perf, long context).
- У SRC1 в `src/targets/qwen4_exp/impl/config.h` есть ссылки на upstream — провенанс (откуда порт)
  разбирается аналитиком; влияет на атрибуцию в REFERENCE-FORK.

### Базовая геометрия нашего 35B-A3B (проверено: `src/targets/qwen3_6_35b_a3b/impl/config.h`)

hidden 2048; 40 слоёв = 10 full-attention (GQA 16:2, head_dim 256, rotary 64) + 30 GDN
(16 key × 128, 32 value × 128, conv k=4); MTP 1 слой; DFlash-драфтер 6 слоёв
(feature taps {1,6,11,16,22,27,32,37}, до 15 draft tokens); vocab 248320; native context 262144.
→ Qwen4-35B-A3B строится на похожем MoE-гибридном субстрате, но с новыми архитектурными
фичами (QSA sparse attention, PLE n-gram, 4-stream hyper-connection, streamed 2-bit experts,
MTP-блок, Vision) — детали в REFERENCE-FORK/* после анализа.

### Действия

1. Запущены 3 параллельных аналитика (subagents):
   - **analy-suishix** → `REFERENCE-FORK/SUISHIXINGKONG-QWEN4.md` (14 коммитов SRC1, геометрия,
     компоненты, готовность, VRAM-бюджет, провенанс);
   - **analy-kinoyu** → `REFERENCE-FORK/KINOYU-QWEN4.md` (qwen4_exp SRC2, n-gram, expert streaming,
     Volta/su_70-наработки, DFlash2, карта переноса, пересечения с SRC1);
   - **analy-baseline** → `DEEP-DIVES/BASELINE-OUR-REPO.md` (family runtime, 35B-A3B, ops,
     конвертеры, registry, правила AGENTS.md).
2. Подготовлена структура `docs_qwen4/` (этой папки): README, BLOCKED (Q1–Q4), этот журнал.
   SPEC/ARCHITECTURE/BLOCKS/RALPH-LOOP/ADOPT-DECISIONS/DEEP-DIVES — после получения отчётов.

### Решения (предварительные, уточняются по отчётам)

- **R1.** SRC1 берём как основной каркас (mergeable), SRC2 — донор техник; дублирующиеся решения
  (n-gram table, expert streaming, QSA) — один вариант, по лучшей технике; матрица — ADOPT-DECISIONS.md.
- **R2.** Временные планы интегрируются в активные доки при стабилизации (AGENTS.md); параллельных
  «v2/new-design» документов не создавать.
- **R3.** Ветка qwen4 остаётся пустой до готовности Layer-0 задач; коммиты — только по запросу пользователя.