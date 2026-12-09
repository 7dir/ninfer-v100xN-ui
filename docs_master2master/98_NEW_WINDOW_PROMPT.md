# 98 · ПРОМПТ ДЛЯ НОВОГО ОКНА

Копировать в новое окно при продолжении работы с `docs_master2master/`.

```text
Контекст: каталог /home/user/src/00_LLM/A_prod/DEV_ninfer.
Сравнение двух репозиториев NInfer (C++/CUDA, inference с нуля) и применимость
наследия llama.cpp (docs_llama.cpp) уже выполнены; результаты — в
7dir__ninfer-v100xN-ui.git/docs_master2master/ (читай 00_INDEX.md первым).

Собственность:
- Форк (продукт): 7dir__ninfer-v100xN-ui.git, ветка master2master (анализ на 0f5a0e26).
  Продукт: 2× Tesla V100-SXM2 16 GB, sm_70, NVLink v2, TP2; основная модель
  qwen3.8-27b/quasar-nvfp4 (v3-контейнер, MTP4, INT8 group-64 KV, CUDA Graphs,
  198.1 tok/s @85K). Есть также TP4 (4×V100 NVLink), PP2, RAM-KV, WSL2, GUI/TUI.
- Upstream: Neroued__ninfer.git, master (dc60e8e9). Последний раз форк синхронизировался
  ~2026-08-30; дельта, отсутствующая в форке: 869 коммитов (d9dbe1ce..dc60e8e9).
  ВНИМАНИЕ: хэши линейки, слитой форком в PR#15 (5820660d и соседи), отсутствуют в
  истории upstream (patched lineage) — сопоставлять только по подсистемам/датам.

Вердикты (итоговые, по 06_DECISIONS.md — все 4 вопроса 01_TASK.md отвечены):
- Upstream после 2026-08-30 — Blackwell-only: cmake `NinferPlatform.cmake` допускает
  только rtx5090 (sm_120a) / dgx_spark (sm_121a), FATAL_ERROR иначе; ноль
  volta/sm_70/v100/nvlink в дереве и во всех 869 коммитах дельты. Фундаментальных
  различий, полезных форку, НЕТ — сказано прямо (06 §1). Ядра V100 в upstream
  не появились: эталон QUASAR TP2 85K/MTP4 198.1 tok/s + 512/512 ID сохраняется как есть.
- Платформенные кандидаты для переноса (очередь 06 §3.1, по убыванию):
  1) constrained decoding (xgrammar GBNF/JSON/tool-calls; фасад src/text/grammar,
     интеграция `08902f73`) — model-agnostic, QUASAR-совместим, M–L/риск M, рекомендован первым;
  2) адаптивный speculative-контроллер (`58a54998` и др., src/models/common/speculative/
     ~1000 строк) — самокалибрующийся; заменяет/расширяет fork-эвристику
     `--mtp-adaptive` (program_impl.h:1206–1232); M–L/M; приёмка: ≥198.1 tok/s;
  3) k8v4 KV (`4ac73c47`: K FP8 G128 + V NVFP4 G16 + D256 Hadamard) — референсный путь
     на CUDA-ядрах (nvfp4_dequant_f16x8 + FP32 FMA) исполним на sm_70, −25% KV-буфер;
     L–XL/M; контракт kv_cache_format.h — as-is;
  4) host-backing offload (`fddba033`) — M/M, VRAM-выигрыш в 85K-сценариях;
  5) capacity planning + admission/reclaim (`049d5fb4`, `1fcc6dc5`) — OOM-защита,
     укладывается в контракт C≤8 без preemption;
  6) dashboard/observability (C09) — продуктовое решение владельца;
  7) DecodeGraphKernelPatch (`da2c3929`) — исследовательский, с пунктом 2.
- Отклонено (06 §3.3): Spark NVFP4/W4A4 MoE-ядра (137 H), 5090 TMA (57 R),
  src/distributed (fork-UVA лучше по малым: 10 KiB allreduce ≈ 16 µs),
  DecodeGraphSuite целиком, water-filling/prefill-packing/preemption (против
  контракта C≤8 FIFO), новые модели (qwen4/glm5next/inkling2 — у пользователя нет),
  targets/→models/ реорганизация.
- Модели: каталог эталонных NVLink-P2P = 8 идентичностей форка; upstream ничего
  не добавляет; QUASAR nvfp4 — эталон (198.105/198.097, 512/512).
- Наследие llama.cpp (07_LLAMA_CPP_APPLICABILITY.md): 10 техник уже в ninfer
  (TC-декод QPN — ninfer ИСТОЧНИК переноса в llama.cpp); применимые: step profiler
  + детерминизм-дисциплина (сразу), TP2 AR microbench [reduction-point / direct
  peer-write] (500 итераций → A/B); не трогать: SplitKV3, prefill-limit ceiling,
  kBlockN 64, -kvu/MULTI_SEQ/slot-ckpt. Числа никогда не переносятся.

Правила (AGENTS.md форка): деливераблы — документы и код только в форке; коммиты —
только по запросу; CPU хоста <85%; не менять лимиты мощности/частоты; не скачивать
веса; новые измерения только если пользователь попросил.

Закрытые вопросы серии (повторять не надо):
- x точный diff adaptive-MTP: fork = streak-эвристика; upstream = cost-model controller
  (05 §2 — сделано);
- x загрузка QUASAR v3 кодером upstream: связуемо, на sm_70 не исполняемо; форк читает
  v3 самостоятельно (05 §1.4 — сделано);
- x catch-up merge: git-merge невозможен (04 §0.3); форма — трансплантация 4–7
  подсистем, ≈2–3 месяца (06 §1, §3.1).

Что делать дальше (по выбору):
a) детальный план переноса constrained decoding (файлы upstream → файлы форка,
   границы контрактов src/serve/src/text, чек-листы, откат) — следующий приоритет;
b) детальный план k8v4 (ядра nvfp4_group16_codec/grouped_mma → sm_70-запуски,
   приёмка 512/512 + perplexity) — при ресурсе;
c) реализация любой из рекомендаций 06_DECISIONS.md (по запросу, с коммитом по правилу);
d) обновить 00_INDEX.md/JOURNAL.md после каждого шага.
```
