# 98_NEW_WINDOW_PROMPT_S4 — промпт для нового окна (после S3 + G-M1/M2/M3)

> **98_NEW_WINDOW_PROMPT_S3.md — раздел S3 ВЫПОЛНЕН** (сборка ✅ 0 ошибок,
> S3-fix E28/E29), разделы S4/S5 наследуются этим файлом. **S4: G-M1/G-M2/G-M3 ✅**,
> но при **запуске сервера и загрузке модели (TP2) — ошибка** (лог:
> `$DST/log_run.txt`). Скопировать блок ниже в новое окно: дальше — **диагностика
> ошибки запуска (S4) → G-M4/G-M5/G-M6 → S5**. Не повторять выполненное.

```text
Ты продолжаешь проект «миграция sm70-порта с v1.1.0 на v1.1.1».
Рабочая директория: /home/user/src/00_LLM/A_prod/DEV_llama

ПРАВИЛО №1 (первейшее; пометка HUMAN от 2026-12-05 — агент дважды забывал
журнал/коммиты). После КАЖДОГО завершённого этапа/задачи ОБЯЗАТЕЛЬНО три вещи:
  (a) коммит кода на migrate-v1.1.1 с ясным именем (фикс — «migrate-v1.1.1:
      S4 — …», доки — «migrate-v1.1.1: docs — …»);
  (b) запись в docs_llama.cpp/sm70/HISTORY/JOURNAL-sm70.md (append в конец,
      формат шапки файла: «дата | задача | файлы | результат», 3–10 строк:
      что сделано, хэши коммитов, какие проверки прошли, что STOP);
  (c) коммит этих доков — в том же коммите, что и код, или отдельным; в итоге
      дерево ЧИСТОЕ (`git status --porcelain` → пусто).
Завершать ход (STOP/отчёт) с грязным деревом или незаписанным в журнале
этапом НЕЛЬЗЯ. Журнал — источник истины по процессу (чат-отчёт — не замена).
Основа правила: `13_sm70_integration.md` §11 шаг 7 «Фиксация: [x] в SPEC →
строки в JOURNAL → коммит» + шапка `JOURNAL-sm70.md`.

СОСТОЯНИЕ (проверь перед началом, НЕ повторять выполненное):
- $DST = /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_v1.1.0.git
  ветка migrate-v1.1.1 АКТИВНА; сверх sm70-v1.1.1 — 26 коммитов на момент
  записи этого промпта (состав важнее счёта): S1 `65e782961` (943 файла) +
  S2.1…S2.12 `2154662f5`…`a3eb16790` + S3-fix `319d93030` (E28) и `511cdda4d`
  (E29) + доки `93f6213f2`…`d089ae80f` (errata E23–E29, 99 §1/§3/§4, журнал)
  + `d3ce772dd` (HUMAN: артефакты verify/, clear_BUILD.sh).
  Точка сверки: git log --oneline sm70-v1.1.1..migrate-v1.1.1 — S1 = «tree swap
  (upstream v1.1.1 files only; sm70 files excluded)», S2.12 = «skinny/P2P/GDN-pro
  hooks», затем два S3-fix, затем только доки.
  sm70-v1.1.1 НЕ тронута (`a2f4e1b23`); тег pre-migrate-v1.1.1 = точка отката.
- Сборка $DST/build: **0 ошибок**; артефакты build/bin/{llama-server,llama-cli,
  llama-completion} + libggml*.so (1.2.0); llama-server → **1.1.1-dev**
  (build 112, commit 242ee72ee). Конфиг = HUMAN-скрипт `clear_BUILD.sh` (в корне
  $DST, закоммичен в d3ce772dd: rm -rf build, 70-real, -Wno-deprecated-gpu-targets,
  NCCL, GRAPHS, FA=ON, FA_QUANTS=all, OpenBLAS, Release, LLAMA_USE_PREBUILT_UI=ON,
  GGML_OPENMP=ON, -j12) + эталон-флаги /tmp/dst_build_flags.txt.
- S4 (99 §4): **G-M1 ✅** (run.sh 28/28 «PASS: 0 case(s) failing» + md5-пин ядра
  38ffd5fd… + maskmd 8/8), **G-M2 ✅** (ALL BIT-EXACT; бинарь пересобран из
  v1.1.1-дерева), **G-M3 ✅** (BIT-EXACT 0/16384). G-M4/G-M5/G-M6 — ВПЕРЕДИ.
  Все прогоны — `LD_LIBRARY_PATH=$DST/build/bin` (урок G06).
- $MIR = /home/user/src/00_LLM/A_prod/DEV_llama/7dir__llama.cpp_mirror.git
  ветка v1.1.1 @ 1579b0254 (тег v1.1.1), чистое дерево. НЕ master.
- Errata E13–E29 — 99 §6, все [ИСПР.]. Осознанные изменения этого окна → E30+.
- v1.1.1 standalone-include-набор (99 §4, проверен HUMAN):
  `nvcc -O2 -std=c++17 -arch=sm_70 -I . -I include -I ggml/include -I ggml/src
  -I ggml/src/ggml-cuda` (ggml.h в v1.1.1 переехал в ggml/include/).
  maskmd-бинарь: `nvcc -O2 -std=c++17 -arch=sm_70 -I ggml/src/ggml-cuda/sm70-vendor
  -I ggml/src/ggml-cuda verify/sm70_verify_maskmd.cu -o verify/sm70_verify_maskmd`.

ЗАДАЧА ОКНА — S4: ошибка запуска сервера (сообщение HUMAN): сборка собралась
(S3 ✅), G-M1…G-M3 ✅, НО при запуске сервера и загрузке модели (Qwen3.8-27B,
TP2 tensor-split, 2× V100-SXM2-16GB) — краш. Доказательство: **$DST/log_run.txt**
(неупорядоченный файл; лог HUMAN, запуск через
`START_sm70_mode_tensor_DEV_v111.sh` из
`~/src/00_LLM/A_prod/DEV_llama/DEV_DOCs__7dir__llama.cpp_v1.1.0.git` — чтение
этого каталога разрешено).

ФАКТЫ ИЗ ЛОГА (агентом сверены с кодом):
- Краш на этапе загрузки модели: `common_init_from_params` → `llama_context::decode`
  (тест-декод при инициализации) → `ggml_backend_sched_graph_compute_async` →
  `ggml_backend_meta_graph_compute` → **`ggml_backend_cuda_comm_allreduce_nccl` →
  `ncclGroupEnd()` → «CUDA error: unhandled cuda error» (current device: 1)**.
  ggml-cuda.cu:122 = сам обработчик ggml_cuda_error (GGML_ABORT → gdb-стек в логе).
- Точка падения: `ggml_backend_cuda_comm_allreduce_nccl` (HEAD ggml-cuda.cu:1422;
  вызов ncclGroupEnd по логу на L1455).
- Поток allreduce ОБА дерева: meta-бэкенд достаёт «ggml_backend_comm_allreduce_tensor»
  и вызывает (HEAD ggml-backend-meta.cpp:2729 / эталон sm70-v1.1.1:2596) →
  `ggml_backend_cuda_comm_allreduce_tensor` → `comm_ctx->try_allreduce(…)`
  (HEAD ggml-cuda.cu:1765/1776 / эталон 1760/1771). **H6 (P2P-попытка ДО
  try_allreduce) зашит именно в allreduce_tensor** (11_HOOKS §2.12a).
- В v1.1.0-порту TP2 работал через **P2P allreduce** (G08: 1239 t/s@22k, без
  NCCL-краша); **B01**: сток-NCCL на V100 без P2P падает — P2P-хук НЕ env-gated
  (существует как раз для этого). Краш в NCCL = P2P-перехват НЕ сработал.
- Новое в v1.1.1: **virtual devices** (`ggml_cuda_get_physical_device`,
  device_info.physical_device; HEAD ggml-cuda.cu:125-129) — P2P-инициализация
  (H5: `ggml_cuda_p2p_ar_init(ret->dev_ids.data(), ret->dev_ids.size())` в
  `ggml_backend_cuda_comm_init`) теперь может получать ВИРТУАЛЬНЫЕ id.
- try_allreduce выбирается в 4 местах (HEAD 1581 butterfly / 1587 internal /
  1613 nccl / 1731 nccl) — в v1.1.1 несколько init-веток, сверить, куда упала
  эта конфигурация.
- Вторичный warning ДО краша: «layer 3 is assigned to device Meta() but Flash
  Attention over K/V rows is assigned to device CPU (usually due to missing
  support) … set to disabled» — проверить отдельно (если FA disabled, влияет
  на G-M6-базу).

ГИПОТЕЗЫ (проверить по порядку; код — судья, не вердикт):
1. `p2p_ar == nullptr`: H5-якорь (конец `ggml_backend_cuda_comm_init` перед
   `return ret;`) не на реальном v1.1.1-init-путе этой конфигурации → P2P не
   инициализирован. Грeп всех v1.1.1-comm-init-путей и 4 точек try_allreduce.
2. Virtual device ids (new in v1.1.1) сломали P2P-инит/peer-проверку:
   `allreduce-p2p.cu` наш файл, неизменён с v1.1.0, не знает virtual→physical;
   проследить dev_ids: comm_init → ggml_cuda_p2p_ar_init → cudaDeviceCanAccessPeer
   / VMM-выделения.
3. P2P-попытка вернула false (условия ggml_cuda_p2p_ar_allreduce: размер/тип/
   выравнивание тензоров) → fallback на NCCL → B01-краш. Env-отладка окна
   GGML_CUDA_P2P_AR_* (31 вхождение в allreduce-p2p.cu).
4. Кадр allreduce_tensor отсутствует в стеке, т.к. функция могла быть
   инлайнена — это НЕ вердикт по H6; читать код, а не стек.

ЧТО ДЕЛАТЬ:
1) Сначала ПРОЧТИ (в $DST/docs_llama.cpp/migrate_to_v1.1.1/): readme.md →
   00_PLAN §3 (этапы S4/S5) → 99 §4 (гейты; G-M1/M2/M3 отмечены), §5 (откат),
   §6 (errata E13–E29). 11_HOOKS.md — для диагностики (§2.12a H5/H6 — CRITICAL).
2) Прочитай ВЕСЬ $DST/log_run.txt (включая args-дамп запуска — там конфиг:
   ctx 196608, n-gpu-layers 99, split tensor, --flash-attn on, --kv-unified,
   spec draft-mtp, cache q4_0, router mode → instance :40999).
3) Диагностика allreduce-пути: grep/diff HEAD vs sm70-v1.1.1 (ggml-cuda.cu
   comm-init/allreduce, ggml-backend-meta.cpp, allreduce-p2p.{cu,cuh}).
   Агент: только grep/ls/diff/patch/copy (D4 — сборку/прогон НЕ запускает).
4) Фикс: МИНИМАЛЬНЫЙ, на migrate-v1.1.1, отдельный коммит («migrate-v1.1.1:
   S4 — …»). Фикс не должен менять семантику sm70-хуков (env-gated, D256=0 =
   сток); осознанные изменения — записать в 99 §6 как errata E30+. После —
   HUMAN повторно запускает тот же скрипт; если лог чист → дальше S4:
   G-M4 → G-M5 → G-M6 (99 §4; G-M4 = свежая сток-сборка v1.1.1 из чистого
   $MIR, тот же конфиг что clear_BUILD.sh, отдельный build-каталог, можно в
   фоне; все прогоны LD_LIBRARY_PATH=$DST/build/bin).
5) S5 — после PASS G-M1…G-M6: ff-merge в sm70-v1.1.1, доки (CHANGELOG-sm70.md:
   раздел «Миграция v1.1.1» + errata E13–E3x; 00_INDEX/13_sm70_integration/
   ARCHITECTURE §8 «fusion.cu — дом fusion-хуков»; 99 §7), тег
   post-migrate-v1.1.1; push — ТОЛЬКО по явному решению HUMAN.
6) После каждого этапа — ПРАВИЛО №1: запись в JOURNAL-sm70.md + отметки в
   99_CHECKLIST_ROLLBACK.md (по мере прохождения) + коммит(ы) на
   migrate-v1.1.1, дерево чистое.

ПРАВИЛА:
- Агент: только grep/ls/diff/patch/copy + коммиты на migrate-v1.1.1. Сборка/прогон/
  сервер — ТОЛЬКО HUMAN (D4). Push — только по явному решению HUMAN.
- Файлы вне $DST не трогать (чтение — только в пределах DEV_llama; скрипт
  запуска в DEV_DOCs__7dir__llama.cpp_v1.1.0.git — читать можно).
- Все sm70-пути env-gated: LLAMA_SM70_D256=0 = сток v1.1.1 (функциональный откат).
  Исключение: P2P allreduce НЕ env-gated (нужен для TP2 на V100, B01).
- Откат: git checkout sm70-v1.1.1 && git branch -D migrate-v1.1.1 (99 §5).
- Отчёт после каждого этапа: что коммитнуто (хэши), что записано в журнал
  (ПРАВИЛО №1), какие проверки прошли, что STOP.
```
