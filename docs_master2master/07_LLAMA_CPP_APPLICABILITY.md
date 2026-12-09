# 07. Применимость наработок llama.cpp (docs_llama.cpp) к ninfer-v100xN

> **Позиция в наборе.** Документ отвечает на вопрос 4 задачи (см. `01_TASK.md`): какие
> техники из корпуса `docs_llama.cpp/` применимы к ninfer-v100xN, а какие уже реализованы
> или непереносимы. Документ дополняет, но **не дублирует** `docs/v100-decode-survey.md`
> (обзор 47+ внешних V100-проектов): survey отвечает «что существует снаружи», этот
> документ — «что конкретно взять из docs_llama.cpp и почему».
>
> **Происхождение.** Составлен по полным чтениям `docs_llama.cpp/` (см. `02_SOURCES.md`)
> и выборочным чтениям `src/` ninfer; ключевые утверждения о происхождении ядер
> перекрёстно сверены с исходниками ninfer:
> - `src/ops/launcher/gqa_attention_volta_splitd.cu` L1: «Split-D core adapted from
>   1Cat-vLLM sm70_v37/tail.cu» — подтверждено чтением файла;
> - `docs_llama.cpp/sm70/REFERENCE-FORK/README-sm70.md`: «ports a 1CatAI-verified Split-D
>   N32 D256 kernel into llama.cpp» — подтверждено чтением файла;
> - `docs_llama.cpp/sm70/DEEP-DIVES/sm70-decode-tc-port-plan.md` L66: TC-декод
>   перенесён с `gqa_attention_decode_i8_tc_volta.cuh` ninfer — направление потока
>   **ninfer → llama.cpp**.
>
> **Оговорка.** Числа llama.cpp-форка (IQ3_S, 32GB NVLink, q4_0 KV) не переносятся как
> целевые для QUASAR NVFP4 TP2 (16GB PCIe, INT8-G64 KV): в `docs/llama-comparison.md` L3
> зафиксировано отсутствие matched-измерения. Переносимы только топологии, методы и
> процессные практики.
>
> Далее следует полный текст отчёта.

---

# C. Применимость наработок llama.cpp (docs_llama.cpp) к ninfer-v100xN

> **Составители/источники.** Отчёт составлен по двум локальным корпусам:
> 1. `docs_llama.cpp/` — документация sm70-порта llama.cpp v1.1.0 в чекaute
>    `DEV_llama/7dir__llama.cpp_v1.1.0.git` (ветка `sm70-port`, копирование из форка
>    `fishlikeX/sm70-attn`, зеркало `7dir__sm70-attn_mirror.git` main@ae5af75c4).
>    Пути ниже — относительно корня этого чекaута.
> 2. `7dir__ninfer-v100xN-ui.git` (master2master) — `docs/` и выборочно `src/` (читаны в
>    рамках данного анализа: `src/ops/launcher/gqa_attention_volta_splitd.cu`,
>    `gqa_attention_volta_flash.cu`, `gqa_attention_qpn_volta.cu`, `allreduce.cu`,
>    `src/ops/wrapper/gqa_attention.cpp`, `src/ops/linear_attention/gated_delta_net/recurrent.cu`,
>    `docs/v100-implementation.md`, `docs/v100-decode-survey.md`, `docs/llama-comparison.md`,
>    `docs/performance-v100.md`, `AGENTS.md`).
>
> **Маркеры фактологии** (используются во всём отчёте, детализация в §5):
> **[ФАКТ]** — измерено/сверено и зафиксировано в доках; **[ПЛАН]** — описано как план/эскиз;
> **[ФОН]** — общий фоновый llama.cpp-контекст, не измеряемый в рамках sm70-порта;
> **[ВЫВОД]** — аналитический вывод автора отчёта из прочитанного (не заявлен в доках).
>
> **Критичные оговорки переносимости:**
> - Форк крутит `Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` (IQ3_S), основной контекст ninfer —
>   **QUASAR NVFP4** (NVFP4-родители + W8, INT8-G64 KV). Квант и модельные пути различны.
> - Форк-коробка: 2×V100-SXM2-**32GB**, **NVLink 2.0 ×6** (145.1/144.9 GB/s one-way,
>   `README-sm70.md` L435–445), TCC/Windows. Ninfer-локалка: 2×V100-SXM2-**16GB**,
>   **PCIe P2P, без NVLink** (`docs/v100-decode-survey.md` L3).
> - В ninfer-доках прямо зафиксировано: «No current matched QUASAR-versus-llama.cpp
>   measurement is available» (`docs/llama-comparison.md` L3). **Ни одно число форка не
>   переносится как скорость QUASAR**; переносимы только топологии, методы и процесс.
>
> **Ключевое структурное наблюдение [ФАКТ+ВЫВОД]:** Split-D prefill-ядро, задокументированное
> в `docs_llama.cpp` как «новый» компонент блока A, и Split-D-ядро ninfer имеют **общее
> происхождение — 1CatAI/1Cat-vLLM**: форк «ported a 1CatAI-verified Split-D N32 D256 kernel»
> (`docs_llama.cpp/sm70/REFERENCE-FORK/README-sm70.md` L25–30, L447–460), а в ninfer —
> «Split-D core adapted from 1Cat-vLLM sm70_v37/tail.cu»
> (`src/ops/launcher/gqa_attention_volta_splitd.cu` L1). Т.е. по ряду техник docs_llama.cpp не
> является источником новизны для ninfer — это параллельный потребитель того же 1Cat-исходника.
> Направление «llama.cpp → ninfer» реально только там, где форк добавил собственную работу
> (SplitKV3-merge, TC decode, P2P allreduce, mask-driven, step profiler, дисциплины).

---

## 1. Что описано в docs_llama.cpp (краткий перечень техник с указанием, что задокументировано, а что общий фон)

### 1.1 Задокументированный sm70-порт (ветка `sm70-port`, блоки A–H)

Перечень по `docs_llama.cpp/sm70/START/BLOCKS-sm70.md` (таблица блоков, L7–9),
`sm70/START/SPEC-sm70.md` (T/G-таблицы), `sm70/START/ARCHITECTURE-sm70.md`,
`sm70/HISTORY/CHANGELOG-sm70.md` (L22–92, коммиты P0–P3/T01–T20a),
`sm70/HISTORY/BLOCKED.md` (B01). Все компоненты гейтятся env-переменными, `off` = бит-в-бит
сток (A/B подтверждено, G02); `LLAMA_SM70_D256` — мастер-свитч
(`REFERENCE-FORK/README-sm70.md` L250).

- **Блок A — D256 attention.** `fattn-sm70-d256.cu` (prefill Split-D N32, D=256, из 1Cat,
  «upstream history squashed into 29c71bd» + фиксы форка; README L25–30, L447–460):
  - prefill Split-D + **SplitKV3** (длинные префиксы делятся по KV в 3 части по `gridDim.y`,
    merge-ядро суммирует тройки max/sum/numerator; +3.4% @174k; README L403–412);
  - **D256 TC decode** (`fattn-sm70-d256-decode.cu`): топология = **прямой перенос ninfer-ядра**
    (`DEEP-DIVES/sm70-decode-tc-port-plan.md` L66: `gqa_attention_decode_i8_tc_volta.cuh`),
    плюс HOOLIGAN-механизмы (GQA-пакет, device-side split bounds, V/K same-cycle; L67, L93–96);
    гейты: +20.5% (w=3, 174k), +30.0% (spec deep), w=1 −3.4%/−6% → маршрутизация w=1 обратно в
    stock (L11–29); **P3a register-prefetch −2.6% REVERTED** (L30–34);
  - **KV в-кernel direct loads**: q4_0 (−42% prefill @174k, opt-in «для VRAM») и q8_0
    (−9%: 792 vs 871 t/s, бит-идентично staged-зеркалу; L240, L252–254, L414–422);
  - f32 attention output end-to-end (без f16-стейджинга, README L35–36);
  - **адаптивные KV-split'ы декод**: `kv_len/920`, cap 48 (L256, L424–433); «deep-context
    decode is a latency problem, not a bandwidth one» (L424).
- **Блок B — skinny small-M GEMM + IQ repack.** `dequant-sm70.cuh`: side-buffer-репак
  {iq,q4k,q8} для cuBLAS skinny-режима; +8.7% decode @174k, +7% prefill; `SKINNY=2` = вторая
  копия весов → OOM на одиночной 32GB при `-c 229376` (perf-inventory L42–43); `IQ_SKINNY=1`
  = +4% prefill, decode без изменения, +3.8 GB/карта (README L262).
- **Блок C — GDN.** (i) chunked prefill (tilelang, +1.9–3.4%, env `GDN_CHUNK`, L267);
  (ii) **l2norm-prologue fusion**: bit-exact, default OFF, **нет измеримого прироста**
  («negative performance result», `DEEP-DIVES/sm70-gdn-prologue-fusion.md` L3–4, L62, L76).
  Ценность — выявленный бюджет раунда: host meta ~3.5–4.0 ms/forward, 55 subgraph computes;
  weight stream ~43% roofline (L81–83; README L462–473).
- **Блок D — one-shot P2P allreduce** (`allreduce-p2p.{cu,cuh}`): окно 176 MiB, 80 блоков,
  `__threadfence()` (не `_system()`), staging-трафик вдвое; фикс дал 739→1558–1612 t/s
  prefill @22k (perf-inventory L68), до фикса AR ~25% wall @22k, после — в шуме
  (README L380–399; deep-dive). NCCL в TP2 не используется из-за **B01**: системный
  NCCL 2.32.6+cuda13.5 **не содержит sm_70-ядер** (cuobjdump: только sm_75+; BLOCKED L45–49).
- **Блок E — `-kvu` + авто-MULTI_SEQ + KV_OCC probe** (G04⏳); **mask-driven** ветка
  (2026-11-01, harness 6/6+28/28, e2e 1GPU+TP2 PASS, `DEEP-DIVES/sm70-kvu-mask-driven.md`):
  тензор маски = единственный источник правды видимости; `MaskFromKV` аккумулятор (не
  assign, L39–47); `sm70_mask_row_bounds_kernel` (первые/последние видимые ячейки строки);
  `n_block_min/max` из row-bounds; `LLAMA_NEAR_TIE_EPS=0.25` — греedy-репродуктивность
  (без патча 38–41 токен-расхождение в 2/4 прогонов, с патчем 0/64; L342–350).
- **Блок F — спекуляция:** покрыто стоком v1.1.0 (13 типов: draft-simple/eagle3/mtp/dflash/
  dflash2/dspark/lilicorr, ngram-*; `10_speculative.md` L24–26); T18 SKIPPED (SPEC-sm70).
- **Блок G — верификация:** `verify/sm70_verify.cu` (23 кейса, CPU f32-референс, md5-пин
  источника ядра; standalone `nvcc -arch=sm_70`), `sm70_verify_maskmd.cu` (6), `kvu_gate.py`
  (e2e + «run-it-twice» control — измерение scheduling-drift-пола, против которого
  сравнивается logprob-диф; README L475–494), `sm70_dequant_parity.cu` (poisoned outputs).
- **Блок H — slot-ckpt CRC-32** (G10⏳, серверная фича, см. §4.3).

### 1.2 Глубинные разборы форка (DEEP-DIVES)

| Документ | Суть | Статус |
|---|---|---|
| `sm70-decode-tc-port-plan.md` (114) | TC decode: P1 = прямая трансляция ninfer-топологии, P2 = HOOLIGAN, гейты 1–6, P3a-откат | **[ФАКТ]**, P1+P2+P3 в проде (opt-in) |
| `sm70-attn-d256-prefill-limit.md` (174) | Предел ядра: 357.7 ms = 38.7% пика; MMA 133 + glue 225 ms без перекрытия; потолок 225 ms (61.5%) только FA3 ping-pong; kBlockN 32→64 заблокирован smem-пиц 68/swizzle | **[ФАКТ]** предел; ping-pong — **[ПЛАН]** (L153–170) |
| `sm70-gdn-prologue-fusion.md` (101) | Фьюжн 4 нормализаций × 48 слоёв: bit-exact, 0 прироста, 192 лаунчей < шума; бюджет: host 3.5–4.0 ms, weight stream 43% | **[ФАКТ]** (negative) |
| `sm70-perf-inventory.md` (96) | А/B-таблицы: prefill +10.7%→+36.2% (22k→174k), decode 46.9/36.5 @174k; OOM-факты SKINNY; 739→1558–1612 @22k (P2P-фикс) | **[ФАКТ]** |
| `sm70-kvu-mask-driven.md` (360) | Mask-driven: гейты 6/6+28/28, e2e PASS; NaN-артефакты старой версии; near-tie epsilon | **[ФАКТ]** |
| `sm70-determinism-findings.md` (211) | Нерепroducible первые токены: period-2 alternation по индексу запроса (process-global); свежие процессы — стабильны; правило A/B | **[ФАКТ]** (methodology) |

### 1.3 Обслуживание и история

- `HISTORY/CHANGELOG-sm70.md`: T01–T20a закрыты (L22–92), errata E1–E12 (L138–153),
  B01 решён нативным P2P-путём (T20a, коммит `6ee27a2`/форк `968e69a6d`, L43, L76).
- `HISTORY/BLOCKED.md`: B01 [DONE] — корневая причина TP2-краша (NCCL без sm_70).
- `HISTORY/JOURNAL-sm70.md` (1259, прочитан хвост): миграция на v1.1.1 — smoke PASS,
  формальные гейты G-M4..G-M6 **отложены HUMAN**; «глюки» новой Qwen4-модели =
  upstream-проблема чекпоинта, не порта.
- `migrate_to_v1.1.1/00_PLAN.md`: план file-swap-миграции (928 файлов + 12 sm70-хуков,
  этапы S1–S5; §5 «чего не делаем»: не git-merge, не чистим md5-пины, XQA/FP8/paged
  не переносим). Статус: **[ПЛАН]**, не завершён (JOURNAL-хвост).
- `sm70/ARCHIVE/qweN-todos_new_need_analyse.md`: **T27/T28 (Layer 10)** — параметризация
  verify-харнесов под новые модели (GQA-делители; за-hardcoded hkv=4, heads_q=24, gqa=6,
  D=256 в `verify/sm70_verify.cu:156`). **[ПЛАН]** (SPEC L37–40: «ПЛАН, не выполнены»).

### 1.4 Общий фон (не sm70-специфичное; **[ФОН]**)

- `05_ggml_cuda.md` (180, прочитан полностью): диспетч ggml-cuda
  (FWHT→cuBLAS→MMVF≤8→MMF→mmq_few≤24→MMVQ≤8→MMQ→FP8→cuBLAS; L64); src1 квантуется на лету
  в Q8_1 (L78); `volta_mma_available` = highest_compiled_arch==700 (L99–101, L139);
  cp.async / sparse-gather — не на Volta (L113); V100: нет native NVFP4, нет cp.async/PDL
  (L159–160).
- `07_kv_memory.md` (162, полностью): слоты/ячейки, `ggml_flash_attn_ext`; KV F16
  ~0.5 МБ/токен → 16k ctx ~8 ГБ, «квантуй KV (Q8_0)» (L129, L152).
- `06_llama_engine.md` (193): архитектура llama_model/llama_context/llama_memory/
  ggml_backend_sched (классы, build_graph, ubatch) — фон.
- `10_speculative.md` (673): фреймворк спекуляции, 13 типов (L24–26), NextN API
  (`include/llama.h:1182–1235`), dual ctx tgt/dft.
- `12_howto_tasks.md` (514): §5 **EAGLE-4** — факты (2026-12-03, L1, L8, L252–264),
  gap-анализ и фазы: **[ПЛАН]** (задача на будущее, не реализовано).
- `11_tools_server.md` (1066): сервер (слоты, continuous batching, очереди, tools/MCP) —
  прочитаны заголовки; TP/NCCL-детали не читались.
- `00_INDEX.md`, `13_sm70_integration.md`: навигация и интеграционная карта (прочитаны,
  средняя часть прорежена).

---

## 2. Таблица соответствий: техника | как в llama.cpp sm70 | что в ninfer сегодня (пути) | применимо? | почему | труд (S/M/L) | ожидаемый эффект | риск

Легенда verdict'ов: **НИ** = уже известно и реализовано в ninfer; **НН** = известно, но не
реализовано (причина в «почему»); **НН+** = новое в docs_llama.cpp, реально применимо;
**НИЕ** = неприменимо. Пути ninfer — от корня `7dir__ninfer-v100xN-ui.git`.

| # | Техника | Как в llama.cpp sm70 | Что в ninfer сегодня (пути) | Применимо? | Почему | Труд | Ожидаемый эффект | Риск |
|---|---|---|---|---|---|---|---|---|
| 1 | Split-D D256 prefill-ядро (блок A) | `fattn-sm70-d256.cu`, 1Cat-verified, +36.2% prefill @174k (`perf-inventory` L26) | `src/ops/launcher/gqa_attention_volta_splitd.cu` (L1: «Split-D core adapted from 1Cat-vLLM sm70_v37/tail.cu») + `gqa_attention_volta_flash.cu` (route `VoltaFlash`, L636–643 в `src/ops/wrapper/gqa_attention.cpp`) | **НИ** | Общий 1Cat-происхождение (форк README L25–30; ninfer-хедер). docs не дают нового ядра | — | — | — |
| 2 | SplitKV3 (KV-split префикса + merge) | 3-way split по `gridDim.y` для kv_len ≥ 2048, merge (max,sum,numer), +3.4% @174k; `row_max` init −1e30 (README L403–412, L251) | Нет KV-split в D256 prefill; есть per-Q-block bounds `n_kv = base+begin+tokens` (`gqa_attention_volta_flash.cu` L524–536) и long-attention-ретюнинг | **НН** | Сетка D256-ядра — по Q-блокам; по `prefill-limit` ядро ограничено MMA+glue (38.7%), а не occupancy → выгода <3.4% | M | 0–3% prefill (в deep-контексте) | Точность merge (FP32 rescale) — нужен FP64-оракл |
| 3 | f32 attention output end-to-end | Без f16-стейджинга, половинирование округления на слой (README L35–36) | `gqa_attention_volta_splitd.cu` L5: «FP32 result before the public BF16 output»; `out_f32`+convert (`volta_flash` L537–540); long profile — FP32 PV (`docs/v100-implementation.md`) | **НИ** | Та же идея уже в flash/QPN путях | — | — | — |
| 4 | KV direct loads q4_0/q8_0 (без f16-зеркала) | opt-in; q4 −42% prefill @174k (L240, L252), q8 −9% (792/871 t/s, L254); «worth only when memory-bound»; зеркало стоит 0.1 с/770 с, 0.94 GB/карта (L414–422) | Decode уже читает packed INT8 напрямую (`src/ops/kernel/gqa_attention_decode_i8*.cuh`); prefill — gather paged INT8→f16 contiguous per call (`volta_flash` L511–518) = зеркало; direct-чтения в Split-D prefill нет | **НН+** (условно) | Локалка 16GB — зеркало ест VRAM; но измеренный минус (−42%/−9%) — сильный негативный приор; INT8 (1 B) vs q4 (0.5 B): узкие загрузки могут быть хуже | M | −5…−40% prefill; экономия ~0.9 GB/карта @229k KV | Регресс скорости; только A/B-gate + capacity-check |
| 5 | D256 TC decode (verify-ширины, GQA-пакет) | Топология = **перенос ninfer** (`decode-tc-plan` L66); +20.5% (w=3/174k), +30.0% (spec deep), w=1→stock (L11–29); P3a register-prefetch −2.6% REVERTED (L30–34) | `src/ops/kernel/gqa_attention_decode_i8_tc_volta.cuh` (источник топологии!); QPN verify5-ядра (`gqa_attention_qpn_volta.cu` L20–35); long profile (retune, online softmax, FP32 PV) | **НИ** (обратное направление) | WP1 = «ninfer 拓扑直译»; новый для ninfer — только негативные измерения (96-CTA grid) и device-side split bounds | — (изучение: S) | Валидация текущего дизайна; отрицательное подтверждение по prefetch-вариациям | — |
| 6 | Адаптивные KV-split'ы декод (`kv_len/920`, cap 48) | README L256, L424–433 («latency problem, not a bandwidth one») | `gqa_attention_split_capacity` + 8-split cooperative reducer + long-attention ретюнинг (`docs/v100-implementation.md`, `gqa_attention.cpp` L654–665) | **НИ** | Тот же принцип: splits растут с kv_len, статическая сетка | — | — | — |
| 7 | Skinny small-M GEMM + IQ repack (блок B) | side-copy весов под cuBLAS skinny: +8.7% decode @174k, +7% prefill; SKINNY=2 OOM 32GB @c229k (perf-inv L42–43); IQ_SKINNY +4% prefill, decode no-op, +3.8GB/карта (L262) | QPN TC-кernels NVFP4/FP8/W8 (`src/ops/linear/{nvfp4,fp8,w8}/*volta_qpn_gemm.cuh`); `dnv2003/v100-skinny` трекется и «большие части» уже приняты (`v100-decode-survey.md` §4.1, source map L179–188) | **НИ** | Decode-GEMM ninfer — собственный QPN tensor-core путь, а не cuBLAS/MMQ-обход; форк-скинни — workaround cuBLAS-лимита | — | — | — |
| 8 | GDN chunked prefill (блок C) | tilelang-чанки, +1.9–3.4%, `GDN_CHUNK=1` (BLOCKS L11–17; README L267) | `src/ops/linear_attention/gated_delta_net/chunked/` (output.cuh и др.); Q/K-строки готовятся один раз в FP32 (`docs/v100-implementation.md`) | **НИ** | Channked GDN prefill уже есть | — | — | — |
| 9 | GDN l2norm-prologue fusion (блок C) | bit-exact, default OFF, **0 прироста**; 192 лаунчей/pass < шума; выявил бюджет host 3.5–4.0 ms + weight stream 43% (gdn-prologue L3–4, L62, L76, L81–83) | Fused normalize_qk в GDN-пути (`recurrent.cu` L56: «storage retains the fused route's normalized values», L262–277) | **НИ** (ценность = negative + бюджет) | ninfer уже фьюзит qk-нормализацию; measurement показывает: элиминирование лаунчей — не рычаг | S (изучение) | 0 (negative); смещение фокуса на host-оркестрацию/weight stream | — |
| 10 | One-shot P2P allreduce (блок D) | 176 MiB окно, 80 блоков, `__threadfence()`, staging/2; 739→1558–1612 @22k (perf-inv L68; README L264–265, L380–399); NCCL-free (B01, BLOCKED L45–49) | `src/ops/launcher/allreduce.cu` + `src/ops/kernel/allreduce.cuh` + `tp4_packet_row_norm.cuh`; 640 KiB dual-epoch packet-каналы, fused sum/RMSNorm handoff (180.410/180.566, `v100-decode-survey.md` L263); **128 AR × 10 KiB/round @batch 1** (`docs/performance-v100.md` L793–795) | **НН+** (на уровне дизайна) | Форк-рычаги (halve reduce points, direct peer-write reduce) ложатся на 128 точек ninfer; но режимы разные: форк — prefill-sized сообщения (bytes-bound), ninfer — 10 KiB (latency-bound) | M–L | Неопределённо: 0…несколько % decode, если bottleneck — latency/launch | P2P-корректность под Graph; только 500-итер microbench + end-to-end A/B |
| 11 | Step profiler (`LLAMA_SM70_STEP_PROF`) | per-round/per-subgraph wall-ledger, graphs-on safe (README L268); дал бюджет 3.5–4.0 ms host / 43% roofline (gdn-prologue L81–83) | Систематического per-op ledgера в доках нет; ad-hoc Nsight-профили, `src/core/decode_graph.cpp` | **НН+** (методология) | QUASAR TP2 = 198 tok/s — нужен per-op/per-collective разбор раунда (128 AR, drafter, attention) | S | 0 напрямую; позволяет выбрать верные оптимизации | Минимальный (ledgера по дизайну graph-safe) |
| 12 | Mask-driven KV + row-bounds + NEAR_TIE_EPS (блок E) | маска = единственная правда; `MaskFromKV` accumulate; `sm70_mask_row_bounds_kernel`; `LLAMA_NEAR_TIE_EPS=0.25` (kvu-mask L39–47, L342–350; README L241) | Per-row `valid_columns` + position-causal (QPN `Masked` template); flash-путь строит явную плотную маску (`volta_flash` L548: `volta_flash_build_mask_kernel`) | **НИ** (диффы: near-tie eps + «mask as single truth») | Видимость уже обрабатывается; epsilon-патч — инструмент репродуктивности greedy при near-tie (0/64 vs 38–41 diff) | S (eps) / M (рефакторинг) | Репroducibility near-tie greedy | Epsilon меняет вывод (default off) |
| 13 | Determinism-механика | period-2 alternation по индексу запроса; «fresh process, first request: stable»; правило: long-ctx A/B = первые запросы свежих процессов (determinism L31–34, L67) | Determinism-гейты: graph/eager match, byte-probes, 500-итер AR-microbench (`docs/v100-implementation.md` §Verification; `performance-v100.md`) | **НН+** (методология) | Для любых long-ctx A/B в ninfer: fresh-process-правило + drift-floor control (run-twice, как в `kvu_gate.py`) | S | 0 напрямую; исключает ложные A/B-сигналы | — |
| 14 | Env-gating дисциплина (по-компонентно, off = бит-в-бит сток) | `LLAMA_SM70_*` (мастер L250; ~18 переменных, L246–270) | `--volta-long-attention`, `--volta-fast-decode` — default-off, «may change output» (`docs/v100-implementation.md`) | **НИ** | Тот же паттерн | — | — | — |
| 15 | Harness-дисциплина (md5-пины, poisoned outputs, 3-way blame, drift floor) | 23/23+8/8, md5-пин ядра, `SM70_DUMP`/`SM70_DUMP_KV`, kvu_gate run-twice (README L475–494) | FP64-оракулы (сильнее CPU f32), graph/eager, logit-гейты (`docs/v100-implementation.md`; `performance-v100.md` L738–753) | **НИ** (дифф: md5-пины + dump/blame-утилиты) | Оракульная база ninfer уже сильнее; md5-пин — дешёвая добавка | S | Процессная устойчивость | — |
| 16 | B01: системный NCCL без sm_70 | ROOT CAUSE доказан: 2.32.6+cuda13.5, ELF только sm_75+ (BLOCKED L45–49); диаг-команда cuobjdump (L65) | NCCL не используется — нативный P2P-путь (UVA D2D + event pairs, `docs/v100-implementation.md`) | **НИ** (сходный вывод) | ninfer уже обходит NCCL; команда проверки — чек-лист на случай будущего NCCL-использования | S | 0 | — |
| 17 | TP2-железо: NVLink 2.0 ×6 = 145.1 GB/s one-way, 289.6 aggregate; TCC; `-fit off` | README L435–445 (измерения форк-коробки) | Локалка: PCIe P2P без NVLink (`v100-decode-survey.md` L3); удалёнка: NVLink TP4 | **НИЕ** (as-is) | Другой interconnect/коробка; для удалённой NVLink-коробки — референсные цифры | — | Референс | — |
| 18 | XQA decode (3490 строк) — **НЕ** портирован | «remaining gains were scheduling, not the kernel» (README L447–460) | — (XQA в ninfer нет) | **НИЕ** (урок) | Документированное «чего не делать»: крупное decode-ядро было избыточным после scheduling-фиксов | — | Избежание работ | — |
| 19 | Prefill-limit анализ + FA3 ping-pong | 38.7%→потолок 225 ms (61.5%) только ping-pong; GEMM-zeroed microbench (prefill-limit L19–67, L153–170) | Prefill QUASAR — weight-stream-bound (CUTLASS/QPN NVFP4); attention — меньшая доля; prefill 2258 t/s @22k TP2 (`performance-v100.md`) | **НН+** (аналитический метод) | Если D256-attention станет co-dominant в long-attention prefill — тот же потолок-анализ; ping-pong = high-risk **[ПЛАН]** | M | Потенциал 1.59× только для ядра (если оно bottleneck) | Высокий (переписывание ядра) |
| 20 | Spec: 13 типов, NextN, EAGLE-4 | `10_speculative.md` L24–26; EAGLE-4 = факты+фазы, **[ПЛАН]** (`12_howto_tasks.md` L252–264) | MTP4/DFlash2 в проде (draft window ≤7, workspace 5; `AGENTS.md`, `src/targets/qwen3_6/impl/runtime/{mtp,dflash}_impl.h`); EAGLE — в кандидатах A-ряда (`v100-decode-survey.md`) | **НИЕ** (as a port) | EAGLE-4 — модельная фича (конвертер, SWA in draft-ctx, low-rank head); у ninfer собственный draft-стек; оставить референсом | — (если EAGLE — L) | Неизвестно (потолок выше MTP4/DFlash2) | Высокий, model-dependent |
| 21 | `-kvu` unified pool / KV_OCC / MULTI_SEQ (блок E) | серверный уровень, G04⏳ | 1-request focus для QUASAR (`AGENTS.md`); 1–8 requests — экспериментально | **НИЕ** (ближайшее время) | ninfer — не multi-slot continuous-batching сервер для QUASAR | L | Мульти-запросная конкурентность (не цель QUASAR TP2) | — |
| 22 | Slot-ckpt CRC-32 sidecar (блок H) | серверная фича (G10⏳) | — | **НИЕ** | Серверная фича llama-server | — | — | — |
| 23 | Миграция на v1.1.1 (file-swap, 928 файлов + 12 хуков; G-M4..M6 отложены) | `migrate_to_v1.1.1/00_PLAN.md` (этапы S1–S5; §5 «чего не делаем»); JOURNAL-хвост: smoke PASS, гейты отложены HUMAN | Зависимости от llama.cpp нет (кроме 1Cat-derived Split-D) | **НИЕ** (только process-knowledge) | Относительно только при трекинге 1Cat-апстрима | — | — | — |
| 24 | Стоковые V100-факты ggml (нет NVFP4/cp.async/PDL; MMVQ≤8; volta_mma; KV 0.5 МБ/токен) | `05_ggml_cuda.md` L64–160, `07_kv_memory.md` L129–152 **[ФОН]** | Дизайн-решения ninfer совпадают (TC для D256, INT8 KV, собственные QPN) | **[ФОН]** | Корреляция дизайна, не техника | — | — | — |

---

## 3. Детальный разбор самых значимых техник

### 3.1. D256 TC decode attention — направление «ninfer → llama.cpp», новый вклад = негативные измерения

**Суть в форке.** TC decode-ядро для spec-verify ширин (`decode-tc-plan` L78: `cc==70 && D==256 &&
causal && neq1<256`, env `LLAMA_SM70_D256_DECODE`). П1 = **прямая трансляция топологии ninfer**:
mma.sync.m8n8k4, DimSplit по head-dim, Br=32/Bc=16, Q в smem, partial_acc/m/l в существующий
merge (L66, L84–91). П2 — HOOLIGAN-механизмы (L93–96): CTA = 1 KV head × GF query heads
(GQA-пакет, K/V читаются один раз на 6 строк), **device-side split bounds из seqlens**
(статическая Grid — CUDA-Graph-safe), V/K same-cycle issue. Итог: +20.5% (w=3, 174k), +30.0%
(spec deep, 18.50→24.04), w=1 честно зафиксирован как −3.4/−6% → **w=1 маршрутирован обратно в
stock** (L11–29). **P3a register-prefetch: −2.6%, REVERTED** — «ninfer PrefetchKv mode (next
tile bytes in registers) на 96-CTA grid не даёт: cross-CTA hiding насыщен, +16 регистров
(164→180)» (L30–34).

**Где аналог в ninfer.** `src/ops/kernel/gqa_attention_decode_i8_tc_volta.cuh` — сам источник
топологии (форк цитирует его 723 строки и вывод о 255-регистровой стене, L66, L110–111).
QUASAR-verify (5-query, 8-warp) **уже держит register-lookahead** в проде: «preloads the next
16-key tile's packed INT8 K/V and FP16 scales into registers while computing the current tile»
(`docs/v100-implementation.md` L28–31). Long profile читает K/V одновременно
(`v100-decode-survey.md` §4.2, HOOLIGAN-строка).

**Конкретное действие для ninfer.**
1. Ничего портить не нужно: направление потока — ninfer→llama.cpp.
2. **Внести в отрицательный реестр** (`docs/experiments.md`-подобную секцию): «register
   prefetch в TC-verify ядре с 96-CTA сеткой: −2.6%» — независимое подтверждение уже
   отклонённого ninfer-эксперимента (attention prefetch 188.754, `v100-decode-survey.md` §6).
   Важно: негатив **конкретен по ядру/сетке** (164→180 рег, 96 CTA), а не по технике —
   production-lookahead ninfer остаётся на месте.
3. Единственная новая ядровая идея — **device-side seqlens split bounds** (L96): проверить,
   вычисляется ли `splits` в QPN-verify на хосте per-request (`gqa_attention_split_capacity`,
   `gqa_attention.cpp` L654–665). Если да — device-side вывод границ делает статическую
   Grid безопасной при варьируемом kv_len (актуально только для не-фиксированных
   long-attention профилей). Приоритет: низкий (QUASAR TP2 работает на фиксированной capacity).
4. Проверить применимость HOOLIGAN-микробенч +16/+28% (V/K same-cycle): форк сам отмечает,
   что это single-CTA/SM latency-bound контекст, «не экстрполируется» (L33); local long-QPN
   уже читает K/V одновременно — повторять нечего, только зафиксировать.

### 3.2. Split-D prefill + SplitKV3 + prefill-limit (потолок 61.5%)

**Суть в форке.** Ядро — из 1Cat (общее с ninfer, §1.1). Собственная работа форка: (i) **SplitKV3**
— длинные префиксы (kv_len ≥ 2048) делятся на 3 части по `gridDim.y`, merge-ядро складывает
(max, sum, numerator) тройки; +3.4% @174k (357.7 vs 370.0 ms); краевой случай: `row_max` init
**−1e30, а не −inf** (иначе (−inf)−(−inf)=NaN в partial-цепочке), merge-guard нуля в
наименователе (README L403–412). (ii) **Prefill-limit анализ** (`prefill-limit` L19–67):
357.7 ms = 38.7% пика; GEMM-zeroed microbench показывает MMA 133 ms + glue 225 ms **без
перекрытия**; потолок 225 ms (61.5% пика) достижим только **FA3 ping-pong** (два KV-tiles in
flight, перекрытие glue одного warp другим; L153–170 **[ПЛАН]**, «highest risk»); kBlockN
32→64 заблокирован SmemLayoutK pitch-68/swizzle, upside ≤5%.

**Где аналог в ninfer.** `gqa_attention_volta_splitd.cu` + `gqa_attention_volta_flash.cu`:
D256 Split-D route `VoltaFlash` для dense-causal (`gqa_attention.cpp` L636–643), per-Q-block
bounds (L524–536), gather paged INT8→f16 (L511–518), явная маска (L548). KV-split'ов в
prefill-ядре нет; long-attention профиль ретюнит TP2-партиции (`v100-implementation.md`).

**Конкретное действие.**
1. **Не портить** ядро (общее происхождение, §1.1).
2. SplitKV3 — **не реализовано и, вероятно, не стоит**: по `prefill-limit` D256-ядро
   occupancy-неограниченно (MMA+glue bound), а prefill QUASAR — weight-stream-bound;
   ожидаемая выгода <3.4%. Вести только как кандидата, если long-attention prefill
   перепроверится по step profiler (§3.8).
3. **Перенести метод**: «GEMM-zeroed microbench» (нейтрализовать QK/PV, измерить glue) —
   дешёвая диагностика для любого собственного ядра; пригодится, если D256 attention станет
   co-dominant. FA3 ping-pong — high-risk **[ПЛАН]**, для ninfer-ядра — только после
   подтверждения bottleneck.
4. Зафиксировать краевой случай `row_max = −1e30` в проверках merge-точности любого
   KV-split-подобного кода (FP64-оракл, как требует `AGENTS.md`).

### 3.3. TP2 allreduce: one-shot P2P (форк) против 640 KiB packet-каналов (ninfer)

**Суть в форке.** `allreduce-p2p.{cu,cuh}`: one-shot P2P, окно `GGML_CUDA_P2P_AR_MAX_BYTES`
= 176 MiB, 80 блоков (≤1 на SM, больше — deadlock), `__threadfence()` (не `_system()` —
slice+flag лежат в peer device memory); фикс **halved staging-трафик** (commit `17cc119fc`);
эффект: prefill @22k 739→1558–1612 (perf-inv L68), AR с ~25% wall @22k до в-шуме; A/B
AR-skip (1591 vs 1558–1612) — в шуме, т.е. после фикса AR перестала быть рычагом
(README L380–399). Корневая причина обхода NCCL — B01 (BLOCKED L45–49). В TP2 форка —
130 reduce points per prefill pass, host-driven (README L435–445). Следующие рычаги (
**[ПЛАН], не измерены**): halve reduce points (bytes), direct peer-write-plus-reduce ядро,
one-graph dual-device capture «ninfer-style» (README L462–473).

**Где аналог в ninfer.** `src/ops/launcher/allreduce.cu` + `src/ops/kernel/allreduce.cuh` +
`tp4_packet_row_norm.cuh`: UVA D2D (graph-capturable) + две event pairs; **640 KiB на канал
(до 64 hidden rows), 80 KiB elsewhere**; dual-epoch BF16 packet push (173.803) + fused
sum/RMSNorm cross-layer handoff (180.410/180.566, `v100-decode-survey.md` L263); **128
hidden-width all-reduces per target forward round (64 layers × mixer/MLP), каждый 10 KiB
@batch 1** (`docs/performance-v100.md` L793–795); row-parallel NVFP4 публикует BF16-вклады
до fused sum/RMSNorm.

**Конкретное действие.**
1. **Сравнить режимы** (аналитика, не порт): форк-AR оптимизирован под **prefill-sized**
   сообщения (bytes-bound, NVLink 145 GB/s); ninfer-AR — 10 KiB × 128 (latency/launch-bound,
   PCIe). Форк-«one-shot 176 MiB» как конструкция в локалке **не переносится** (и нет
   NVLink).
2. **Изучить** два рычага, которые относятся к режиму ninfer: (a) **сокращение числа
   reduce points** (форк: 130/prefill-pass; ninfer: 128/round — можно ли объединить
   mixer+MLP reduce на слой, где topология позволяет), (b) **direct peer-write reduce**
   (одним ядром: write peer + local reduce, без отдельного staging-пasse).
3. Гейт: 500-итер microbench (дисциплина `performance-v100.md` L738–753) → end-to-end A/B
   на 85K QUASAR TP2; изменение арифметики/чисел требует FP32/FP64-оракла (`AGENTS.md`).
4. Внести B01-команду (`cuobjdump --list-elf | grep sm_70`) в чек-лист: любой будущий
   NCCL/сбор с system-NCCL на V100 сначала проверяется на наличие sm_70 (BLOCKED L65).

### 3.4. GDN: chunked prefill и prologue-fusion — оба реализованы, ценность в бюджете раунда

**Суть в форке.** (i) Chunked prefill (tilelang): +1.9–3.4% (BLOCKS; `GDN_CHUNK`, README
L267). (ii) **Prologue fusion**: элиминируются 4 ядра × 48 слоёв (q_rms→q_sc→k_rms→k_sc)
на decode pass — 192 лаунчей/pass; результат: **bit-exact, 0 измеримого прироста**
(gdn-prologue L3–4, L62: draft acceptance 15/21 идентично, 73.85 vs 73.50 t/s), «192
launches costs less than the measurement noise» (L76). Побочная ценность: P0 step profiler
выявил, что **бюджет раунда — не в ядрах**: meta host-оркестрация ~3.5–4.0 ms/forward
(55 subgraph computes/round), weight stream ~43% roofline (~10.4 ms GPU-busy/карта/round
против пола ~3.2 ms @900 GB/s) (L81–83; README L462–473). Следующие рычаги форка:
one-graph dual-device capture «ninfer-style», fused dequant TC GEMM (L462–473, **[ПЛАН]**).

**Где аналог в ninfer.** GDN chunked prefill: `src/ops/linear_attention/gated_delta_net/
chunked/`; Q/K-строки готовятся **один раз в FP32** (избегание повторной нормализации
между state-tiles) — `docs/v100-implementation.md` (GDN prefill-секция). Fused
normalize_qk: `recurrent.cu` L56 («storage retains the fused route's normalized values
without a BF16 rounding boundary»), флаги `normalize_qk` L262–277 — т.е. аналог пролога
**уже реализован** в ninfer-пути.

**Конкретное действие.**
1. Ядра GDN не трогать (оба компонента на месте).
2. **Перенести вывод**: если когда-либо в ninfer возникнет идея «элиминировать N
   мелких лаунчей» — сначала измерить шумо-пол: если элиминируемые лаунчи < ~0.1% раунда,
   это не рычаг (форк: 192 лаунча = noise).
3. Реальный фокус по данным форка — **host-оркестрация и weight stream**; для ninfer это
   аргумент за step profiler (§3.8) и за изучение weight-stream-затрат QUASAR (43%
   roofline у форка на IQ3_S — для NVFP4 QPN картина своя, нужно измерить, а не
   экстраполировать).

### 3.5. KV-хранение: f16-зеркало против direct-чтений (VRAM-рычаг на 16GB)

**Суть в форке.** D256-ядро работает с f16 K/V mirror (стейджинг стоит ~0.1 с из 770 s
prefill @229k; 0.94 GB/карта; README L414–422). In-kernel direct loads: **q4_0 — 42%
медленнее** prefill @174k (507 vs 358 ms, узкие u16-загрузки; L240, L252); **q8_0 — ~9%
медленнее** (792 vs 871 t/s), но **бит-идентично** staged f16 (top-3 logprobs до 9 знаков,
L254). Вердикт форка: оба — opt-in, «worth only when memory-bound»; зеркало не влезает —
берём direct. Decode-ядро берёт f16/q4_0 напрямую (q8_0 cache → stock path, L254).

**Где аналог в ninfer.** KV = **INT8-G64** (Hadamard-независимо от фактов `AGENTS.md`):
packed INT8 K/V + FP16 scales, paged. Decode-ядра **уже читают packed INT8 напрямую**
(co-unpack, `gqa_attention_decode_i8*.cuh`; `v100-decode-survey.md` L179–188). Prefill
Split-D — читает **f16**: `volta_flash_gather_kv_i8_kernel` собирает paged INT8 →
contiguous FP16 per call (`gqa_attention_volta_flash.cu` L511–518) — т.е. u ninfer
**зеркало существует только в prefill-пути** и создаётся per-layer (не постоянная
0.94 GB, а временный workspace).

**Конкретное действие.**
1. **Не делать direct-чтение INT8 в Split-D prefill ради скорости** — форк-данные (−42%/−9%)
   и природа INT8 (1 B на элемент) дают сильный негативный приор.
2. **Оценить как VRAM-рычаг**: локалка 16 GB vs форк 32 GB. Собрать измерение: сколько
   занимает prefill-workspace (k_gathered/v_gathered/mask/out_f32) на 85K/180K KV и
   конкурирует ли он с capacity. Если capacity упирается во workspace — direct-чтение
   (или streaming по чанкам, уменьшающий пик workspace) — легитимный кандидат; гейт:
   A/B скорость + capacity-sweep. До измерения — только **[ПЛАН]**.
3. Зафиксировать, что decode-сторона уже «direct» (зеркала нет) — этот вопрос для decode
   закрыт.

### 3.6. Small-M GEMM: skinny (форк) против QPN (ninfer) — одна семья, два исполнения

**Суть в форке.** Проблема: decode GEMM на skinny M (M=1..8) неэффективен в cuBLAS/MMQ
стока; решение — side-buffer репак весов в skinny-friendly формат (iq/q4k/q8) +
`SKINNY`/`IQ_SKINNY` env; +8.7% decode @174k, +7% prefill (BLOCKS); `SKINNY=2` (вторая
копия весов, +1.1 GB/карта) **OOM на одиночной 32GB @-c 229376**; `IQ_SKINNY=1` в одиночку
= 32,439/32,768 MiB, «zero headroom» (perf-inv L42–43; L262: +4% prefill, **decode без
изменений**, +3.8 GB/карта).

**Где аналог в ninfer.** Decode-GEMM — **QPN tensor-core kernels**
(`src/ops/linear/nvfp4/nvfp4_volta_qpn_gemm.cuh` и fp8/w8-аналоги; survey source map
L179–188); репак/предупаковка уже в потоке (prepacked TP2, K-major activation image —
`docs/v100-implementation.md`); внешний аналог `dnv2003/v100-skinny` (QPN2 quadpair, M=8
NVFP4 ~637 GB/s vs 441) трекется, «большие части» приняты (`v100-decode-survey.md` §4.1).

**Конкретное действие.**
1. Не переносить: ninfer-путь (собственные QPN-ядра) — та же задача решена на уровне
   «своё ядро», а не «обойти cuBLAS»; форк-скинни существует потому, что stock llama.cpp
   не мог написать QPN-ядра.
2. Взято из доков — **capacity-данные**: цена второй копии весов на 32GB (OOM) и
   «zero headroom» при 32.4/32.8 GB — ориентиры для планирования VRAM на локалке 16GB
   (каждый side-buffer в QUASAR-конфиге ещё дороже).

### 3.7. Mask-driven KV, near-tie epsilon и механика репродуктивности

**Суть в форке.** Унифицированный pool (`-kvu`) ломает position-видимость → тензор маски =
единственный источник правды: `MaskFromKV` **аккумулирует** (assign −INF наследовал бы
NaN — «poisons the row», kvu-mask L47, L170); `sm70_mask_row_bounds_kernel` (first/last
visible cell на строку) → `n_block_min/max` (не читать пустые блоки); v1: только staged
f16 (direct-оси fall back, SplitKV3 отключён). **Reproducibility-патч**: `LLAMA_NEAR_TIE_EPS=0.25`
(greedy-only, default off): без него 38–41 токен-расхождение в 2/4 runs, с ним 0/64
(L342–350). Determinism-разбор (211 строк): первый токен меняется от запроса к запросу в
одном процессе — **period-2 alternation по индексу запроса**, process-global (L31–32);
свежие процессы — стабильны (L34); правило: **long-ctx A/B = только первые запросы
свежих процессов** (L67).

**Где аналог в ninfer.** Per-row `valid_columns` (masked QPN template; `gqa_attention.cpp`
L620–660), position-causal; flash-путь строит **явную плотную маску**
(`volta_flash_build_mask_kernel`, `volta_flash.cu` L548) — т.е. «mask as truth» в
flash-путях уже так. Determinism-база ninfer: graph/eager consistency, byte-probes,
25-point argmax (`docs/v100-implementation.md` §Verification).

**Конкретное действие.**
1. **Методология (S, перенести сразу)**: для любых long-context A/B в ninfer ввести
   fresh-process-правило + **run-twice drift floor** (как в `kvu_gate.py`: замерить
   scheduling-drift-пол повторным прогоном того же бинаря и сравнивать logprob-диф
   против него, а не против нуля).
2. **Near-tie epsilon (S, опционально)**: если в A/B на 85K QUASAR наблюдается
   near-tie-расхождение при одинаковых логитах — рассмотреть epsilon-gate в greedy-verify
   (только как инструмент репродуктивности, default off; меняет вывод — гейт «изменяет
   поведение» по `AGENTS.md`).
3. Рефакторинг «маска — единственная правда» в non-flash путях — **M, не срочно**:
   текущая position+valid_columns-схема функционально эквивалентна; форк был вынужден
   рефакторингом multi-seq pool, у ninfer этой причины нет.

### 3.8. Процесный пакет: step profiler, env-gating, md5-пины, blame-dumps

**Суть в форке.** (i) `LLAMA_SM70_STEP_PROF` — per-round/per-subgraph wall-ledger,
graphs-on safe (README L268); именно он дал бюджет 3.5–4.0 ms host / 43% weight stream
(gdn-prologue L81–83). (ii) Env-gating: ~18 переменных, по одной на компонент, `off` =
бит-в-бит сток (L246–270) + таблица «What does not work (measured, don't retry blindly)»
(L231–244: WSL2+TP2, draft-dflash×tensor assert, `-sm layer` decode 0, `-ub 16384` OOM,
`SKINNY=2` 1-card OOM, q4-direct default, Q8+SKINNY=2 assert, fast-math бесполезен).
(iii) Harness: md5-пин источника ядра (изменения видны без репиновки только через re-pin,
`00_PLAN` §5.4), poisoned outputs (`sm70_dequant_parity.cu`), `SM70_DUMP`/`SM70_DUMP_KV`
— захват входов/выходов для offline-репро и **three-way blame** (ядро/стейджинг/merge),
drift floor в `kvu_gate.py` (L475–494). (iv) Дисциплина негативов: каждый отрицательный
результат архивируется с цифрами (P3a −2.6%, GDN-prologue 0, q4-direct −42%, `-sm layer`
decode 0).

**Где аналог в ninfer.** Env-gating: `--volta-long-attention`/`--volta-fast-decode`
default-off с явным «may change output» (`v100-implementation.md`) — тот же паттерн.
Harness: FP64-оракулы (сильнее CPU f32), graph/eager, 500-итер microbench, negative-регистр
в `v100-decode-survey.md` (§6: 6 decode-trials с сохранёнными/отклонёнными цифрами; §3.3:
1Cat-негативы). Чего нет системно: per-op wall-ledger в Graph-режиме; md5-пины
операторов; dump/blame-утилиты.

**Конкретное действие.**
1. **Step profiler (S, приоритет №1 по §4)**: добавить в `src/core/decode_graph.cpp`
   (или обёртку launch-слоя) per-op/per-collective wall-ledger с флагом default-off,
   graph-capturable; прогнать QUASAR TP2 85K и получить разбор раунда: 128 AR,
   drafter, attention, GDN. Это превращит текущие ad-hoc Nsight-профили в повторяемый
   инструмент и ответит, где реально бюджет 198→200.
2. **Negative-архив**: привести `docs/experiments.md`/survey-строки к формату форка
   («setup | result | don't retry blindly») — включая перенос новых негативов из
   docs_llama.cpp (P3a, GDN-prologue, q4-direct, `-sm layer`).
3. **md5-пины операторов**: дешёвая добавка к build-проверкам (защита от «ядро молча
   поменялось после rebase» — классический случай форка, errata E11, `CHANGELOG` L152).
4. Blame-dumps (`SM70_DUMP`-аналог): захват входов/выходов operator'а в `.nbinfer`-workspace
   для three-way-блема (ядро/стейджинг/merge) — M, по требованию.

---

## 4. Вывод: что реально стоит перенести/изучить, что уже оптимизировано, чего не стоит трогать (для QUASAR NVFP4 TP2)

### 4.1. Стоит перенести / изучить (приоритет, труд)

| Приоритет | Что | Тип | Труд | Обоснование (пути) |
|---|---|---|---|---|
| 1 | **Step profiler**: per-op/per-collective wall-ledger в Graph-режиме, default-off | НН+ (методология) | S | Форк на этом инструменте нашёл, что бюджет раунда — host-оркестрация 3.5–4.0 ms и weight stream 43% roofline (gdn-prologue L81–83; README L462–473). Для 198 tok/s QUASAR TP2 это единственный способ локализовать следующий рычаг без гадания |
| 2 | **Determinism-дисциплина A/B**: fresh-process-правило + run-twice drift floor | НН+ (методология) | S | Period-2 alternation и процесс-глобальная нестабильность (determinism L31–34, L67) — прямой риск ложных выводов в long-ctx A/B; `kvu_gate.py`-паттерн переносится 1:1 (README L475–494) |
| 3 | **Negative-архив**: перенос измеренных негативов форка в ninfer-реестр | НН+ (процесс) | S | P3a −2.6% (decode-tc L30), GDN-prologue 0 (gdn L76), q4-direct −42% (README L240), `-sm layer` decode 0 (README L237), w=1 TC −3.4/−6% (L11) — защита от повторов, включая уже отклонённые ninfer-эксперименты |
| 4 | **TP2 allreduce-рычаги**: halve reduce points, direct peer-write reduce | НН+ (дизайн) | M–L | Форк-рычаги (README L462–473 **[ПЛАН]**) против 128 AR × 10 KiB/round (performance-v100 L793–795); режимы разные (prefill-bytes vs decode-latency) — только microbench→A/B; изменение чисел → FP32/FP64-оракл |
| 5 | **Prefill workspace / direct-чтение INT8** — как VRAM-рычаг (не скорость) | НН+ (условно) | M | 16GB-локалка: prefill f16-gather workspace (volta_flash L511–518) конкурирует с capacity; форк-данные: direct = −42%/−9% (L240, L254), зеркало 0.94 GB/карта (L414–422). Кандидат только при capacity-упоре; гейт A/B+capacity-sweep |
| 6 | **Prefill-limit метод** (GEMM-zeroed microbench) | НН+ (аналитика) | M | Только если step profiler покажет D256-attention как co-dominant в long-attention prefill; FA3 ping-pong = high-risk **[ПЛАН]** (prefill-limit L153–170) |
| 7 | **Device-side seqlens split bounds** (CUDA-Graph-safe статическая Grid) | НН+ (мелочь) | S | Новая в форке (decode-tc L96); проверить host-side `splits` в QPN-verify; актуальность низкая при фиксированной capacity QUASAR |
| 8 | **B01-чек-лист**: `cuobjdump --list-elf | grep sm_70` перед любым NCCL | НН+ (процесс) | S | Доказанный root cause (BLOCKED L45–49, L65); ninfer уже без NCCL, чек-лист — страховка |

### 4.2. Уже оптимизировано в ninfer (не трогать, доки это подтверждают с двух сторон)

- **TC decode-топология D256** — ninfer-ядро является источником (WP1, decode-tc L66);
  fork подтвердил +20.5%/+30.0% именно этой топологией.
- **Register KV-lookahead (QUASAR MTP4 verifier, next 16-key tile в регистрах)** — в проде
  (`v100-implementation.md` L28–31); форк-откат P3a **не опровергает** технику (конкретен
  по 96-CTA grid и 164→180 рег, L30–34).
- **QPN small-M GEMM** (NVFP4/FP8/W8) — та же задача, что форк-skinny, решена своим ядром
  (survey L179–188, §4.1).
- **GDN chunked prefill + fused normalize_qk** — оба компонента на месте
  (`gated_delta_net/chunked/`, `recurrent.cu` L56, L262); форк-GDN-prologue = negative,
  который ninfer уже не повторяет.
- **f32 attention output / FP32 PV** — в flash-пути (splitd.cu L5; volta_flash out_f32)
  и long profile; аналог README L35–36.
- **Split-KV decode + адаптивные splits** — `gqa_attention_split_capacity`, 8-split
  cooperative reducer (аналог kv_len/920, README L256).
- **TP2-транспорт**: 640 KiB dual-epoch каналы + fused sum/RMSNorm handoff
  (173.803→180.410/180.566, survey L263), graph-capturable UVA D2D — прод, улучшен за
  2026-11-02; форк-однотайник 176 MiB сюда не переносится (другой interconnect и режим).
- **MTP4/DFlash2 spec-стек** + MTP argmax/remap tail fusion (197.318, сохранён) — прод.
- **Determinism-база**: graph/eager, FP64-оракулы, 500-итер microbench — не слабее
  форк-дисциплины (сильнее по оракулам).

### 4.3. Чего не стоит трогать / не стоит портить

1. **XQA decode (3490 строк)** — форк сознательно не портировал: «remaining gains were
   scheduling, not the kernel» (README L447–460). Порт в ninfer — чистая потеря.
2. **EAGLE-4 as drop-in** — модельная фича (конвертер, SWA in draft-ctx, low-rank head;
   `12_howto_tasks.md` L252–264 **[ПЛАН]**); у QUASAR собственный MTP4/DFlash2-стек;
   EAGLE остаётся в A-ряду survey как кандидат на изучение, не как перенос.
3. **`-kvu`/MULTI_SEQ/KV_OCC, slot-ckpt CRC** — серверные фичи multi-slot continuous
   batching; QUASAR TP2 = 1-request focus (`AGENTS.md`).
4. **Скоростные цифры форка** — не переносить как целевые: IQ3_S vs NVFP4, 32GB NVLink vs
   16GB PCIe, другой KV (q4_0 vs INT8-G64); в ninfer-доках прямо: «No current matched
   QUASAR-versus-llama.cpp measurement» (llama-comparison L3).
5. **Ядро Split-D** — общее 1Cat-происхождение (splitd.cu L1; README L25–30): «догонять»
   форк по этому ядру бессмысленно; дельта — только в обвязке (§3.2).
6. **Форк-«следующие рычаги» как обещания** — one-graph dual-device capture, fused
   dequant TC GEMM, AR byte-halving, direct peer-write (README L462–473) — всё
   **[ПЛАН]**, не измерено; использовать только как генератор гипотез.
7. **v1.1.1-миграция** (`migrate_to_v1.1.1/`, G-M4..M6 отложены) — процесс форка, к ninfer
   отношения не имеет (зависимости нет).

---

## 5. Честные ограничения: что в docs_llama.cpp описано как план/эскиз, а что как факт; что не верифицировано

### 5.1. **[ФАКТ]** (измерено/сверено, зафиксировано в доках)

- Гейты G01/G02/G08 PASS; T01–T20a закрыты (SPEC-sm70 L27–30, L228; CHANGELOG L22–92);
  B01 root cause доказан: системный NCCL 2.32.6+cuda13.5 без sm_70-ELF (BLOCKED L45–49);
  нативный P2P-путь T20a `6ee27a2`/`968e69a6d` (CHANGELOG L43, L76).
- TC decode: гейты 1–6, +20.5% (w=3, 174k), +30.0% (spec deep), w=1 −3.4/−6% → stock,
  P3a −2.6% REVERTED (decode-tc L3–34); q4-директ logit-гейт: direct vs staged
  max|dp|=0 (L9).
- Prefill: 357.7 ms / 48.4 TFLOP/s = 38.7% пика; GEMM-zeroed 225.1 ms (prefill-limit
  L19, L43, L50); А/B-таблицы +10.7%→+36.2% (22k→174k), decode 46.9/36.5 @174k,
  739→1558–1612 @22k (perf-inv L26, L35, L68).
- SplitKV3 +3.4% @174k (README L403–412); q4-direct −42% (L240, L252), q8-direct −9% и
  бит-идентичность staged (L254); зеркало 0.1 с/770 с, 0.94 GB/карта (L414–422).
- OOM: SKINNY=2 на одиночной 32GB @-c 229376; IQ_SKINNY=1 = 32,439/32,768 MiB (perf-inv
  L42–43); IQ_SKINNY: +4% prefill, decode no-op (README L262).
- GDN prologue: bit-exact 0/16384, 0 прироста, 15/21 draft acceptance идентично
  (gdn-prologue L3–4, L62); бюджет host 3.5–4.0 ms, 55 subgraph computes, weight stream
  43% roofline / 10.4 ms GPU-busy (L81–83).
- kvu-mask-driven: harness 6/6+28/28, e2e 1GPU+TP2 PASS (L9); near-tie eps: 38–41 diff →
  0/64 (L342–350).
- Determinism: period-2 alternation (L31), fresh-process stable (L34), A/B-правило (L67).
- TP2: NVLink 2.0 ×6 = 145.1/144.9 GB/s one-way, 289.6 aggregate (98% из 300) (README
  L435–445); 130 reduce points/prefill pass; DFlash-draft × TP = assert (L236).
- 1Cat-статус: prefill-ядра «съедены», **XQA не портирован**, TurboQuant/FP8-KV/paged
  converters — private, smem bank-padding уже в vendor-кernel (README L447–460).
- Qwen4-«глюки» = upstream-проблема чекпоинта, не порта (JOURNAL-хвост).
- Стоковые ggml-факты (05_ggml_cuda L64–160; 07_kv L129–152) — документированные факты
  кода v1.1.0 (в рамках данного анализа как вторичный источник — док, а не свежее
  измерение).

### 5.2. **[ПЛАН]** (описано как план/эскиз, НЕ измерено)

- **T27/T28 (Layer 10)** — параметризация verify-харнесов под новые модели;
  «ПЛАН, не выполнены» (SPEC L37–40; ARCHIVE/qweN-todos).
- **G03–G07, G09, G10** — HUMAN-гейты, отложены (SPEC L42).
- **G-M4..G-M6** (v1.1.1-миграция) — отложены HUMAN; smoke PASS неформальный (JOURNAL-хвост;
  00_PLAN L83–187: этапы S1–S5).
- **FA3 ping-pong + kBlockN 64** — «remaining 1.59×» пути, «highest risk» (prefill-limit
  L153–170); ядро не написано.
- **AR-рычаги**: halve reduce points (bytes), direct peer-write-plus-reduce, one-graph
  dual-device capture — README L462–473, «next levers», без измерений.
- **EAGLE-4** — факты+gap-анализ+фазы, задача на будущее (12_howto L252–264).
- **KV_OCC probe / MULTI_SEQ авто** (блок E) — G04⏳.
- Форк-прод-рецепт (README L85–95) — воспроизведённый конфиг, но сам он относится к
  IQ3_S/32GB/NVLink-коробке.

### 5.3. **[ФОН]** / не верифицируемо из этого набора доков

- Ходовые механизмы стока ggml-cuda (диспетч, пороги) — описаны в доках, не
  переизмерялись в рамках данного анализа.
- HOOLIGAN +16/+28% — цитата xormal-микробенча **single-CTA/SM latency-bound** контекста;
  сам форк помечает: «не экстрполируется» (decode-tc L33, L67).
- Статус 1Cat-vLLM-апстрима — как на момент вендоринга форка («exhausted», L447–460);
  более свежие изменения 1Cat не отслеживались в docs_llama.cpp.
- 1Cat-vLLM = общий апстрим Split-D — **зафиксировано с двух сторон** (README L25–30;
  splitd.cu L1), но **дифф двух конкретных ядр не делался** — это **[ВЫВОД]** автора
  отчёта (идентичность происхождения, а не идентичность кода).

### 5.4. Что не верифицировано автором отчёта (прямые чтения не проводились)

- **Исходники ядр форка** (`fattn-sm70-d256.cu`, `dequant-sm70.cuh`,
  `allreduce-p2p.{cu,cuh}` в $SRC-зеркале): анализ опирается на docs_llama.cpp, а не на
  код форка; числовые эффекты — из доков.
- **Внутренности QPN-verify-ядр ninfer** (`gqa_attention_decode_i8_qpn_verify*.cuh`):
  читаны launcher (`gqa_attention_qpn_volta.cu`), `v100-implementation.md`,
  `v100-decode-survey.md`; сами .cuh не открывались → детали KV-lookahead (L28–31) —
  по докам ninfer.
- В docs_llama.cpp не прочитаны полностью: `00_INDEX.md`/`13_sm70_integration.md`
  (средина), `10_speculative.md` (средина), `11_tools_server.md` (только заголовки),
  `01–04/08/09`, `PORTING-SM70.md`/`README-sm70-attn.md` (REFERENCE-FORK),
  `JOURNAL-sm70.md` (хвост), фикс-архивы README-sm70 L295–394.
- В ninfer не читались: `performance.md`, `tp4.md`, `docs/maintainer/*`
  (softmax-attention, linear-benchmark, paged-kv-cache и др.), `experiments.md`.
- Насколько `docs/v100-decode-survey.md` §4.4 (push/pull-влияние) и строки 1–38
  (ggml-org/llama.cpp, ikawrakow, fishlikeX-строки) совпадают с актуальным состоянием
  master2master — по предыдущим чтениям; точные формулировки строк для таблицы §2
  сверены по заголовкам и ключевым строкам (L3, L17, L211, L226, L263).

### 5.5. Итоговая рамка применимости

- **Доки форка ценны для ninfer как (а) независимое подтверждение** уже принятых решений
  (TC-топология, register-lookahead, QPN-семья, GDN-fusion, NCCL-обход), **(б) источник
  измеренных негативов** (P3a, GDN-prologue, q4-direct, w=1, XQA) и **(в) источник
  процессных практик** (step profiler, drift floor, md5-пины, negative-архив,
  fresh-process A/B).
- **Числа форка (36.2%, 46.9 t/s, 1558–1612, 3.5–4.0 ms, 43% roofline) не являются ни
  целью, ни ориентиром для QUASAR NVFP4 TP2**: другая модель-квант (IQ3_S), другая
  коробка (32GB NVLink vs 16GB PCIe), другой KV (q4_0 vs INT8-G64); в ninfer-доках
  зафиксировано отсутствие matched-сравнения (llama-comparison L3). Любое число,
  перенесённое из docs_llama.cpp в план QUASAR, должно пройти полный гейт
  (`AGENTS.md`): operator-сcrening → FP64/FP32-оракл → end-to-end A/B на 85K.
