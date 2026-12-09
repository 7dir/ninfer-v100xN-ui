# Fork `suishixingkong` — детальный разбор интеграции Qwen4-35B-A3B в NInfer

Объект анализа: `/home/user/src/00_LLM/A_prod/DEV_ninfer/qwen4__suishixingkong__ninfer-v100xN.git`
База: `6e454d33` (== master/`qwen4` нашего 7dir-форка, v0.3.1). Диф: **14 коммитов**, tip `c6d0df7b`.
Автор всех 14: `yangj <yangju@mail.zeensi.com>`; все коммиты датированы 2026-12-05 (tip — сб, 5 дек 2026).
Целевое железо нашего проекта: 2× Tesla V100-SXM2 16GB (sm_70), CUDA 12.8, NVLink v2 / PCIe x8×8 P2P, TP2 (основной) / TP4 (эксперимент).

Анализ выполнен только чтением git-объектов (read-only), без изменения кода.

---

## 1. Резюме

Форк реализует в нашем дереве NInfer новый таргет `qwen4_exp` (model_id `qwen4-35b-a3b`) — гибрид Qwen3.6-35B-A3B с тремя структурными дельтами: **QSA sparse attention** в 10 слоях внимания, **4-потоковая hyper-connection** остаточная связь и **PLE** (hешированное n-gram-встраивание) перед вторым слоем, плюс 1 блок **MTP** (выполняется на tip), **Vision-башня** (биндится на tip) и 2-bit **Q2G64_F16S** формат банков экспертов.

Ключевые выводы:

1. **Цепочка доведена до «связанного, но никогда не запущенного» состояния.** Каждый следующий коммит добавляет один недостающий слой: ops → binding → hyper-connection в shared runtime → sparse attention в 10 слоях → PLE+MoE → конвейер конвертации → GDN sigmoid-гейт + Vision → MTP. Сообщения коммитов прямо говорят: «nothing here has run on a device — compile-checked only» (37b9b7f9), и ни один из последующих коммитов не содержит свидетельств device-run или golden-token проверки. **Ни одной корректности нет.**
2. **Таргет намеренно одноустройственный.** `plan_load` и `create_program` отвергают `tp != 1`, `pp != 1`, `device_count != 1`, `max_concurrency != 1` («qwen4_exp runs one device with tp = pp = 1»). Expert-streaming и hyper-connection спроектированы без ранковой бухгалтерии. Для нашей задачи (TP2 на 2×V100) **вся параллельная часть работы остаётся нам**: TP-поддержка в планере/креаторе, per-rank пулы экспертов, ранки hyper-connection/PLE/indexer, per-rank KV. В `variant.h` уже включён `allreduce.h` с комментарием «tp2 leaf signatures» — шов под TP оставлен, но не сделан.
3. **Оригинальность = «упстрим».** Строки «kinoyu» в репозитории **нет нигде** (git grep по всему tip: 0 совпадений). Но 4 коммита прямо говорят о порте из «upstream ninfer tree» (9039bb49 sparse attention/kv_stream, 09eb5e17 MoE router, bab91c00 native experts, 2086db77 expert streaming) — т.е. форк **дублирует работу апстримного NInfer по Qwen4** (это и есть «kinoyu-линия» в нашем контексте, под именем «upstream», а не под именем kinoyu). Геометрия модели взята «из опубликованного конфига релиза и заметок апстримного мейнтейнера», не измерена здесь; при этом конвертер сверяет её с реальным чекпоинтом (жёсткие EXPECTED_* константы).
4. **Shared runtime qwen3_6 изменён, но изолированно.** Все новые пути в общем рантайме стоят за `if constexpr (Variant::...)` с константами по умолчанию, равными значениям 35B-A3B; одноместные (one-stream) модели «выполняют ровно тот же код, что и до» (прямая формулировка e6f4544a). Реальные, но ограниченные риски: смена сигнатуры `post_mixer` (+`const void* model`), новый параметр `GatedNormGate` в `ops::gated_rmsnorm` (дефолт Silu сохранён), новые поля `PagedKVCacheLayout`/`DecoderStateSpec`/round_state (нулевые для плотных моделей). Regressions-поверхность для наших живых qwen3.6-27b / 35b-a3b — это их C++-тесты, которые в форке **не добавлялись и не менялись**.
5. **Тестирование хромое.** Добавлены 4 Python-теста конвертера (`test_inventory`, `test_ngram`, `test_recipe`, `__init__`) и расширен `tests/ops/test_gated_rmsnorm.cpp` (sigmoid-кейсы). **Ни одного C++ unit-теста нет ни для одного из 7 новых ops** (hyper_connection, ple_inject, qsa_indexer, sparse_attention, kv_stream, moe_route, moe_experts_native).
6. **VRAM:** полный артефакт 53.7 GB на диске (40.96 GB из них — ngram-таблица, mmap-ится и никогда не резидентна). Device-арена тензоров 12.78 GB, из которых 9.29 GB — Q2-банки экспертов (они в режиме expert-streaming **не материализуются** в VRAM; резидентные веса — 3.26 GB). На одиночной V100 16GB модель в целом влезает (text-only — с запасом, полный состав при длинном контексте — впритык за счёт indexer-плоскостей); для TP2 на 2×V100 расчёт в §8: ~6.5 GB/rank + KV — комфортно, **если сделана TP-транспортировка**.

Статус готовности к нашим целям: **не готов**. Форк — отличный «донор ops и схемы residency», но не «донор готового TP2-моделя».

---

## 2. Таблица коммитов (6e454d33 → c6d0df7b, порядок по возрасту)

| # | hash | дата | тема (кратко) | файлов | ключевые файлы | техники | статус |
|---|------|------|----------------|--------|----------------|---------|--------|
| 1 | `554eb556` | 12-05 | feat(sm70): Ternary Bonsai 2.5 27B + native Windows builds | 48 (+2466/−187) | `ggml_blocks.cu/.h`, hadamard op, artifact reader +179, storage_layouts +141, CMake (Windows/FFmpeg/OpenBLAS), `convert_bonsai.py` (574 строк) | sm_70-поддержка для другой модели; Windows-порт; **не Qwen4** | готово (для Bonsai); для нас — источник noise при cherry-pick, общие изменения (artifact reader, storage layouts) тащатся вместе |
| 2 | `1028fde3` | 12-05 | feat(qwen4): port PLE, hyper-connection and QSA indexer ops | 20 (+3852) | `ops/{hyper_connection,ngram_rows,ple_inject,qsa_indexer}.h` + cu, `device_tier.h`, `pre_sm80.cuh`, `sm70_emulation.cuh`, `sm75_mma.cuh`, `radix_select.cuh`, `rope_yarn_schedule.*` | 4-потоковый HC-mixer (rank-256 low-rank, silu/sigmoid гейты); FNV-1a 64 хэш n-gram с head-преобразованиями; indexer: append (пул ключей по 4 токена + tail) и select (radix select, budget 2048→512 блоков); tier-абстракция NINFER_TIER_*; cp.async→plain, redux.sync→shuffle, BF16/TF32 m16n8 через shuffle+FMA с фиксированным порядком суммирования (bit-identical между arch) | ops написаны и линкуются; binding/executor «not ported yet» (прямая формулировка) |
| 3 | `9039bb49` | 12-05 | feat(qwen4): port sparse attention and streamed KV residency map | 6 (+1525) | `ops/{sparse_attention,kv_stream}.{h,cu}`, `paged_kv_storage.h` | «Ported from the upstream ninfer tree's ops/sparse_attention and ops/kv_stream, restricted to BF16/INT8-G64 storages»; attention по выбранным 4-токенным блокам + собственный tail-блок; whole paged KV стримится в pinned host (64-токенные страницы), device — пул 4-токенных страниц с residency map по фиксированным адресам (стабильно для CUDA Graph); позиция вызова читается из device I32-слова → граф реплейся в любой позиции | портировано из апстрима; без Hadamard на query/decoded keys (append квантует строки in place, базис сохраняется) |
| 4 | `09eb5e17` | 12-05 | feat(qwen4): port the MoE router | 5 (+695) | `ops/moe_route.{h,cu}`, `route_order.cuh`, `core/expert_route_bias.h` | top-8 из 256 с bias shared-гейта; порядок маршрутизации стабилен для воспроизводимости; router BF16 [2048,256] (транспонирован из чекпоинта [256,2048]) + строка shared_gate | портировано из апстрима `ops/moe_route` |
| 5 | `bab91c00` | 12-05 | feat(qwen4): port native experts + two-bit expert bank format | 11 (+988/−1) | `ops/moe_experts.{h,cu}`, `NumericFormat` Q2G64_F16S, row-split `{64,16,0}` в storage_layouts, Python-энкодер | новый 2-bit формат: 16 кодовых байт + binary16 scale на 64 значения, two's complement в [−2,1), 4 кода/байт低位-first, 18 B/группа = 0.28125 B/value; тайлы m16n8k32/m16n8k16 для ≥16 токенов; «keeps this tree's vocabulary, not the upstream source's»; byte packing сверен с `q4/q5_rowsplit_storage.cuh`; общая с Qwen3.8-Flash-Next (операнды NativeExpertTable) | портировано; Q2 — новый для дерева |
| 6 | `2086db77` | 12-05 | feat(qwen4): port disk-resident expert streaming over native banks | 7 (+893) | `core/expert_stream.{h,cpp}`, `core/expert_location.h`, `core/expert_read_pool.{h,cpp}` | эксперты живут в файлах артефакта; device-пул слотов (1 слот = 1 эксперт = 3 Q2-проекции, 884,736 B); fill через OS page cache, 2 page-locked staging-половины, 8 read in flight; evict: empty → released → CLOCK; «One device: … no rank bookkeeping is carried»; единственное структурное отличие от апстрима — табличка `Weight` на (projection, expert), вместо голого void* GGUF-указателя | портировано; scope: «one V100 16 GiB target on purpose» |
| 7 | `58a0bd29` | 12-05 | feat(qwen4): pin the text geometry of Qwen4-35B-A3B | 1 (+113) | `src/targets/qwen4_exp/impl/config.h` | полная геометрия (см. §3): 40 слоёв, hidden 2048, QSA×10 / GDN×30, HC 4×2048 rank 256, PLE (160,003,584 строк таблицы), MoE 256/8/512, MTP 1 слой, native context 1,048,576; «Read from the release's published config and the upstream maintainer notes, not measured here» | готово (геометрия зафиксирована) |
| 8 | `1367e647` | 12-05 | feat(qwen4): register the target and read its n-gram table | 16 (+2203/−14) | `package.h/.cpp` (target), `registry`/`engine.cpp` (конструкт по model_id, `ExecutorQ4 = ConcurrentExecutor<Qwen4ExpInstance>`), `impl/load/bindings.{h,cpp}`, `impl/ngram/table.h` (+87), `src/core/ngram_hash.{h,cpp}` | регистрация в ActiveTarget; bind text+indexer; ngram/hash (константы) + ngram/table/bf16 как второй mmap артефакта, никогда не материализуется; FNV-1a 64; **на этом коммите `create_program` ещё отказывался** («not ready») | target зарегистрирован; исполнение отклонено |
| 9 | `e6f4544a` | 12-05 | feat(qwen4): four-stream hyper-connection residual in the shared runtime | 9 (+228/−39) | `qwen3_6/impl/runtime/text_context_impl.h`, `variant.h` (qwen3_6 + 27b + 35b_a3b), `layouts_impl.h`, `mtp_impl.h`, `round_state.{h,cpp}`, `decoder_state.{h,cpp}` | HC-стек FP32 [8192=4×2048, T] живёт весь pass; `hyper_expand` (embed → 4 потока), `hyper_read` (per-stream RMS-norm+gamma → silu(down·xn/4) → sigmoid(up·lo) гейт → микс → BF16; inject[c]=2·sigmoid(inject·xn/4)), `hyper_write` (stack[c,d] += y[d]·inject[c]); всё за `if constexpr (Variant::hyper_connected)`; новые Variant-константы со значениями 35B-A3B по умолчанию; **однопоточные модели выполняют ровно прежний код** (прямая формулировка) | готово; regression-риск изолирован (см. §5) |
| 10 | `966e3bbb` | 12-05 | feat(qwen4): sparse attention in the ten attention layers | 14 (+291/−32) | `text_context_impl.h` (attn_mix), `paged_kv_cache.{h,cpp}` (indexer_pooled/indexer_tail/lane_layer_view), `decoder_state.h`, `layouts_impl.h`, indexer-прокции в cache | состояние indexer **в cache**: per-lane pooled plane FP32 [128, capacity/4+1] + tail [128,3] на каждый attention-слой; BF16 indexer-прокции [640,2048] (query 4×128 + key 1×128); `Variant::has_final_norm` введён (у Qwen4 `false` — last op это final_mixer, нормирующий внутри read) | готово (wired in) |
| 11 | `37b9b7f9` | 12-05 | feat(qwen4): inject PLE and run the MoE over a streamed expert bank | 18 (+586/−68) | `text_context_impl.h` (ple_step в цикле слоёв, MoE через `ExpertStream::prepare`), `ple_inject` в runtime, `moe_experts_native` вызов с таблицей слотов | PLE на слое 1 (0-based): хэш 16 головок (8 bigram + 8 trigram) × 128 → staged строки из 40GB mmap-таблицы → causal conv (4 тапа, dilation 3) → RMSNorm → add в гипер-стек; MoE: `prepare(layer, routed_ids)` перед слоем, таблица Weight-операндов указывает в слоты; fix: выход блока BF16, не FP32; `post_mixer` получил неопределённый `const void* model` (для PLE-весов); **«nothing here has run on a device — compile-checked only»** | готово (compile-checked) |
| 12 | `2412ef52` | 12-05 | feat(qwen4): convert the release's text checkpoint into its artifact | 15 (+2164/−15) | `tools/convert/qwen4_exp/{convert,inventory,recipe,ngram}.py`, CMake (Python-тесты) | RECIPE_ID `qwen4_exp-v1`, ENCODER_PROFILE `MAXABS_F16_RECIP_RNE_V1`; 6 фронтенд-ресурсов (tokenizer-compat/); EXPECTED_OBJECT_COUNT 31,962 / EXPECTED_TENSOR_COUNT 31,954 (на этом коммите), payload 12,479,239,072 B; fix: row-split layout_metadata не описывал 2-bit → теперь читает все коды группы ниже четырёх бит (совпадает со storage_layouts `{64,16,0}`); known gap: GDN-гейт (SiLU в конвертере, sigmoid в модели) — закрыт в следующем коммите | готово (text+vision часть артефакта) |
| 13 | `067b839d` | 12-05 | feat(qwen4): gate the GDN output per target and carry the Vision tower | 23 (+292/−129) | `ops/gated_rmsnorm.{h,cu}` (enum `GatedNormGate {Silu, Sigmoid}`, дефолт Silu), `gdn_mix` (выбор гейта по `Variant`), конвертер (отказ на SiLU-чекпоинт: «a checkpoint that states SiLU is another model»), Vision binding (`bind_vision_backbone/merger_input/merger_norm/merger_fc2…`, материал. на GPU или host) | артефакт → 31,962 объекта / 31,954 тензоров / 12,479,239,072 B | готово (Vision bound; MTP всё ещё «in the checkpoint, bound by nothing») |
| 14 | `c6d0df7b` | 12-05 | feat(qwen4): run the MTP block on the model's own residual stack | 29 (+1060/−199) | `text_context_impl.h` (`mtp_forward_hyper/stem/tail/core`, `mtp_prefill_chunk`, `require_mtp_state`), `round_state.{h,cpp}`, `mtp_impl.h`, `speculative_target_impl.h`, `package.cpp` (`bind_expert_banks`, полный `create_program`), `bindings.cpp` (bind_mtp), конвертер (+798 MTP-тензоров) | MTP-блок = 1 QSA-блок собственного вида модели (`FullAttentionProjectionWeights*` + `mtp_.indexer` + `batch_mtp_kv_` layer 0) + hyper-стек BF16 [8192, T] (state) + собственный MoE-банк 256 экспертов (слой 41); stem: rmsnorm(embeddings)→fc_embedding + per-stream rmsnorm (один [8192] на все 4 потока)→fc_hidden; tail: attention_hc read → QSA → o_proj → post_attn_norm → mlp_hc (MoE через стрим) → final_mixer read (inject=nullptr) → `mtp_hidden`; `if constexpr (Variant::mtp_carries_stack)` разводит dense (stem+tail) и hyper пути; `create_program` **полностью связан** (refusal удалён): программа → KV/workspace → `bind_expert_banks` (bank_layers = 41 при MTP) → ExpertStream на free/2; «the draft block only when a run enables MTP, so one artifact serves text-only, multimodal and speculating runs; a disabled component's objects are validated and left in the file» | готово (compile-checked); артефакт → 32,760 объектов / 32,752 тензоров / 12,781,410,720 B, arena 12,781,426,176 B, 53.7 GB |

Сводка по «сделано/не сделано» на tip `c6d0df7b`:
- **Сделано**: все 7 новых ops (compile+link), sm_70 tier-слой, Q2G64 формат, регистрация таргета, чтение ngram-таблицы, hyper-connection в shared runtime, sparse attention в 10 слоях, PLE, MoE через стрим, converter (полный артефакт), GDN sigmoid-гейт, Vision bound, MTP executed (wired), `create_program` без отказов.
- **Не сделано**: device-проверка (никакой!), TP>1 / PP / max_concurrency>1 (отвергаются), DFlash-головы (её нет в артефакте и таргете, `supported=false`, feature-флаги отвергаются), C++ тесты новых ops, golden-token идентичность с HF/апстримом.

---

## 3. Геометрия модели (фиксация из `config.h`, commit 58a0bd29, полная на tip)

Семейство: Qwen4-35B-A3B = предок 35B-A3B hybrid (qwen3_6, тот же блок-расписание) + 3 дельты + MTP + Vision.

| Параметр | Значение |
|---|---|
| hidden_size | 2048 |
| num_hidden_layers | 40 |
| Расписание | QSA full-attention: слои {3,7,11,15,19,23,27,31,35,39} (каждый 4-й начиная с 4-го, 0-based); GDN (linear attention): остальные 30 |
| GDN | conv kernel 4 (conv state width 3), 16 key heads × 128 (key_dim 2048), 32 value heads × 128 (value_dim 4096), conv dim 8192; **гейт выхода — sigmoid** (`output_gate_type: "sigmoid"`, против SiLU в qwen3.6) |
| QSA (10 слоёв) | 16 query heads × head_dim 256, 2 KV heads × 256 (G=8), rotary_dim 64; **indexer**: 4 heads × 128 + 1 key head × 128 (indexer_width 640), сжатие 4 токена/блок, budget 2048 → 512 выбранных блоков, block 4 |
| Hyper-connection | 4 потока × 2048 (hc_rows 8192), low-rank 256: down [256,8192], up [8192,256], inject [4,8192], norm [8192] — все BF16 |
| PLE | слой-индекс 1 (чекпоинт `ple_layer_ids: [2]` one-indexed); embedding 2048; 16 hash-heads × 128 (8 bigram + 8 trigram, ngram_size 3); таблица 160,003,584 строк × 256 B (16 простых ≥ 10,000,000, округлено до 512, seed 1234); causal conv: 4 тапа, dilation 3 |
| NGRAM_SPEC (артефакт, `ngram/hash`) | vocab_size 248,320, ngram_size 3, heads_per_ngram 8, ple_layer_index 0 (собственный индекс хэша — НЕ индекс блока `ple_layer=1`), vocab_base 10,000,000, divisible_by 512, seed 1234 |
| MoE | 256 routed experts, top-8/token, ширина 512; router BF16 [2048,256] (транспозиция из [256,2048]) + строка shared_gate; shared expert того же размера (3 проекции × [512,2048]/[2048,512]); эксперты native Q2G64_F16S, 1 объект на (layer, projection, expert) |
| Q2G64_F16S | 16 кодовых байт + binary16 scale на 64 значения; two's complement, диапазон [−2,1); 4 кода/байт,低位-first; 18 B/группа = 0.28125 B/value; 294,912 B на проекцию [512×2048]; 884,736 B на эксперта (3 проекции); 226,492,416 B ≈ 216 MiB на слой (против ~407 MiB при Q4) |
| Embeddings / head | vocab 248,320, token_domain qwen3_6::kTokenDomain; head Q6 (в инвентаре) |
| MTP | 1 draft-блок: stem (fc_embedding [2048,2048], pre_fc_norm_embedding [2048]; fc_hidden [2048,8192], pre_fc_norm_hidden [8192] — один норм на все 4 потока) + QSA-внимание собственного вида (indexer, batch_mtp_kv layer 0) + 3 HC (attn_hc, mlp_hc, final_mixer) + полный MoE-банк 256 экспертов (Q2, слой 41); state — 4-потоковый стек BF16 [8192, T] (mtp_state_rows = hc_rows) |
| final head | **нет `text/final_norm`** (`has_final_norm=false`): вход head = read `text/final_mixer`, у которого **нет inject** (hyper_read получает nullptr) |
| Vision | башня + merger (merger_fc2 W8 [2048, 3×2048] + bias BF16 + norm); 333 тензора, 280,664,992 B ≈ 267.8 MiB; placement GPU или host (`VisionDevice::Cpu` → materialize_host_vision) |
| Rope | theta 1e7, partial 0.25, mrope_section [11,11,10], interleaved; indexer валирует той же plain-таблицей (YaRN-расписание `rope_yarn_schedule.cu` из 1028fde3 — для indexer rotation, в `attn_mix` на tip используется `RopeYarn{}` = plain) |
| Native context | 1,048,576 токенов |
| DFlash | **отсутствует** в модели/артефакте; `DFlashConfig::supported=false` (форма объявлена только потому, что shared runtime ссылается по имени); feature-флаги `dflash()/optimized_proposal()/volta_fast_decode` отвергаются в `bind_artifact` |

STALE-комментарии на tip (не править при порте, но знать): `config.h` у `VisionConfig` — «this target reads the text path only … `supports_vision` is false» (Vision реально биндится); шапка `package.h` — «Vision, MTP and DFlash are not part of it»; вводный абзац `docs/maintainer/qwen4-35b-a3b-artifact.md` — «The MTP block and DFlash head stay in the checkpoint and are bound by nothing» (MTP на tip связан и выполняется; DFlash в чекпоинте артефакта нет).

---

## 4. Компоненты (состояние на tip `c6d0df7b`)

### 4.1 Пакет `src/targets/qwen4_exp/` (новый)
- `impl/config.h` — геометрия (§3) + `VisionConfig` (наследует `qwen3_6::VisionBackboneConfig`) + `DFlashConfig` (supported=false).
- `impl/variant.h` — `Variant` поверх `qwen3_6/runtime.h`: `hyper_connected=true`, `output_projection_accumulates=false`, `hyper_streams=4`, `sparse_attention=true`, `indexer_width=640`, `indexer_block=4`, `indexer_block_limit=512`, `has_final_norm=false`, `mtp_carries_stack=true`, `mtp_state_rows=8192`, `mtp_indexer=true`, `ple_injection=true`; `MtpPostMixerWeights = NativeMoePayload`; **включает `allreduce.h`** с комментарием «tp2 leaf signatures» — шов под TP2, неиспользуемый.
- `export/ninfer/targets/qwen4_exp/package.h` — identity: model_id `qwen4-35b-a3b`, target_key `qwen4_exp`, weights_id `groupwise-int`.
- `impl/package.cpp` — `plan_load`: отвергает `pp != 1`, `max_concurrency != 1`, `tp != 1 || device_count != 1` («qwen4_exp runs one device with tp = pp = 1»). `make_sequence_planner = qwen3_6::make_sequence_planner<detail::Variant>`. **`bind_expert_banks` (новый на tip)**: `bank_layers = mtp ? 41 : 40`; на слой — таблица 3×256 routed `Weight` + 3 shared `Weight` (shared материализованы в host); один шаблонный Weight на проекцию, все эксперты отличаются только slot-offset; ExpertStream создаётся **после** `qwen3_6::create_program` (сначала программа: KV+workspace; эксперты забирают «остаток карты»: budget = free_bytes/2, grows=true). `create_program` = `qwen3_6::create_program` + `bind_expert_banks` — **без отказов** (на 1367e647 refusal был).
- `impl/load/bindings.{h,cpp}` — bind text (layers, attn, GDN, HC, PLE, router), indexer (640-ряды из [640,2048]: 0..511 query / 512..639 key + layernorm'ы), Vision, MTP (`bind_mtp`, `bind_expert_runs` для MTP-банка поверх слоя 40); `bind_artifact` отвергает `dflash()/optimized_proposal()/volta_fast_decode`: «qwen4_exp reads the text path, its Vision tower and its MTP block only».
- `impl/ngram/table.h` — второй mmap артефакта для `ngram/table/bf16`, проверка NGRAM_SPEC (loader отказывает таблице с чужими seed/константами).
- `CMakeLists.txt` — 4 impl-исходника в `ninfer_engine`; валидация arch осталась «70|86|89» (sm_70 поддерживается через tier-слой, см. 4.6).

### 4.2 Новые ops (`include/ninfer/ops/` + `.cu`) — контракты
- **hyper_connection.h**: `hyper_expand(x, stack, stream)`; `hyper_read(stack, W, eps, out, inject*, work, stream)` (inject может быть nullptr — final_mixer); `hyper_write(stack, y, inject, stream)`. Матрицы: down [256, 8192], up [8192, 256], inject [4, 8192], norm [8192] — BF16. Вычисления: per-stream RMS-norm+gamma → `silu(down·xn/4)` → гейт `sigmoid(up·lo)` → микс → BF16; `inject[c] = 2·sigmoid(inject[c]·xn/4)`; write: `stack[c,d] += y[d]·inject[c]`.
- **ple_inject.h / ngram_rows.h**: FNV-1a 64 fingerprint n-gram → 16 головок (multiplier, head_vocab-простое, head_offset) → строки таблицы [160,003,584 × 256 B]; staged rows (host→device) → causal conv (4 тапа, dilation 3, kernel [4, 8192…]) → RMSNorm → инъекция в hyper-стек; история conv живёт в cache (`ple_history`, FP32 [8192, 3] per lane).
- **qsa_indexer.h**: `qsa_indexer_append(projection, first_pos, weights, eps, yarn, pooled, tail, stream)` — пулит ключи по 4 токена в `pooled [128, blocks]` (FP32) + сырые ключи незавершённого блока в `tail [128, 3]`; `qsa_indexer_select(...)` — radix-select (device) top-512 блоков по score, budget 2048.
- **sparse_attention.h**: `sparse_softmax_attention(q, first_pos, selected[512,T], counts[T], lane_layer_view, scale, work, out, stream)` — attention по выбранным 4-токенным блокам + tail; **без Hadamard** на query/decoded keys.
- **kv_stream.h**: whole paged KV стрим-слоёв в pinned host (64-токенные страницы); device — пул 4-токенных страниц + residency map по **фиксированным адресам** (стабильность CUDA Graph); позиция вызова из device I32-слова.
- **moe_route.h / route_order.cuh / expert_route_bias.h**: top-8/256 router с shared-gate bias, стабильный порядок.
- **moe_experts.h (moe_experts_native)**: NativeExpertTable (Weight per expert), тайлы m16n8k32/m16n8k16 (≥16 токенов), Q2 decode; shared с Qwen3.8-Flash-Next.
- **gated_rmsnorm.h** (модификация общего): новый `enum class GatedNormGate : u8 { Silu, Sigmoid }`, параметр `gate = GatedNormGate::Silu` (дефолт qwen3.6 сохранён); ideal `x*inv*weight*gate(z)`, FP32→BF16→FP16. Конвертер Qwen4 **отказывается** от SiLU-чекпоинта.
- **paged_kv_storage.h** (модификация общего): плоскости KV только BF16 и Int8Group64 (head_dim 256, group 64, плоскости {I8,256,FP16,4}).

### 4.3 Expert streaming (`core/expert_stream.{h,cpp}`, `expert_location.h`, `expert_read_pool.{h,cpp}`)
- Эксперты остаются в файлах артефакта; `prepare(layer, ids, release_others)` перед слоем делает нужных experts резидентными: empty → released → CLOCK; чтение через page cache в 2 page-locked staging-половины, 8 read in flight; refresh блокирует вызов, который и читает, и писал.
- Слот = 1 эксперт (3 проекции, 884,736 B); пул общий на устройство (all experts одной ширины); `own_pool` для более широких экспертов (в Qwen4 не нужен).
- Таблица = `Weight` per (projection, expert), указывающий в слот → стрим-банк питает `moe_experts_native` без изменений.
- **СINGLE-DEVICE by design**: «the pools are laid out for the calling device and no rank bookkeeping is carried». НЕ портировано из апстрима: `expert_direct.h` (NVMe→BAR1), `expert_mirror.h`, `device_wait.h`.
- Статистика: `ExpertStreamStats {routes, hits, read_bytes, slots, read_seconds}`.

### 4.4 MTP (на tip выполняется)
- `mtp_forward_hyper` (путь Qwen4): state BF16 [8192, T] (строк-стек per token row-major) → `rmsnorm(embeddings, pre_fc_norm_embedding[2048])` → `linear fc_embedding` → per-stream (4×) `rmsnorm(stream, pre_fc_norm_hidden[8192])` (ОДИН норм на все 4 потока) → `linear fc_hidden[2048, 8192]` → `hyper_expand(token_projection, stream_projection, step_stack FP32)` → `attention_hc read` → QSA-внимание (indexer, `batch_mtp_kv_` layer 0) → `hyper_write` → `mlp_hc read` → MoE (стрим, свой банк) → `hyper_write` → `final_mixer read (inject=nullptr)` → `mtp_hidden`; state кастится FP32→BF16 в `state_out`.
- Dense-вариант: `mtp_forward_stem` (fc-пак) + `mtp_forward_tail`; `if constexpr (Variant::mtp_carries_stack)` выбирает.
- `mtp_prefill_chunk` копирует hidden/ah-колонки последнего чанка D2D; head-проекция финального чанка.
- Peer-wiring уже есть в общем TextContext: `mtp_peer_`, `mtp_weights_for(rank)` (rank 0 vs mtp_peer_[rank−1]), проверка `peer.execution->device_count == tp_.size()+1` и `mtp_enabled() == (peer.mtp_kv.valid() || peer.batch_mtp_kv != nullptr)` — **TP-путь для MTP заархитектурен в shared runtime**, хотя qwen4_exp TP отвергает.
- Доработка на tip: `bind_expert_banks` берёт `bank_layers = 41` при MTP (свой банк = слой 41).

### 4.5 Converter (`tools/convert/qwen4_exp/`)
- `python -m tools.convert.qwen4_exp.convert --model /models/Qwen4-35B-A3B --out out/qwen4_35b_a3b.ninfer`.
- RECIPE_ID `qwen4_exp-v1`, ENCODER_PROFILE `MAXABS_F16_RECIP_RNE_V1`; 6 фронтенд-ресурсов (tokenizer-compat/).
- `inventory.py`: FULL_ATTENTION_LAYERS = range(3,40,4); GDN — остальные; PLE_LAYER 1; `text/final_mixer/` **без inject**; MTP 798 тензоров (stem 6 + attention + 3 HC + полный MoE).
- `recipe.py`: все HF-источники (`model.language_model.layers.{n}.{self_attn,linear_attn,mlp,attn_hyper_connection,mlp_hyper_connection,ple,ple.ple_embedding.ngram_embedding}`; stem `model.language_model.mtp.`; HC: `hc_norm.weight`, `input_mix_weight_down.weight`, `input_mix_weight_up.weight`, `block_inject_weight.weight`; indexer: `self_attn.indexer.index_qk_proj.weight` [640,2048] слайсы 0..511/512..639 + q/k_layernorm; MTP-банк = `model.language_model.mtp.layers.0.`); `validate_recipe_coverage`: ровно один источник на объект, порядок инвентаря.
- `ngram.py`: независимое переопределение (golden ratio 0x9E3779B97F4A7C15; LE-запись u32 order, u32 heads_per_order, u64 rows, u64×3; record_bytes = 16 + 8·order + 16·heads).
- `convert.py` жёсткие проверки: `_TEXT_CONFIG` (35 ключей, `output_gate_type` == "sigmoid"), `_ROPE_CONFIG`, `_ARCHITECTURES` (ровно один из Qwen4Moe/Qwen4Exp × {ForConditionalGeneration, ForCausalLM}); EXPECTED_OBJECT_COUNT **32,760**, EXPECTED_TENSOR_COUNT **32,752** (text 31,621 + vision 333 + mtp 798), EXPECTED_TENSOR_BYTES **12,781,410,720**, EXPECTED_DEVICE_ARENA_BYTES **12,781,426,176**; FORMAT_COUNTS {BF16 886, FP32 60, Q2 31,611, Q4 54, Q5 54, Q6 2, W8 85}; LAYOUT_COUNTS {contiguous 946, row-split 31,806}.
- Артефакт: порядок — 6 ресурсов, `ngram/hash`, `ngram/table/bf16`, тензоры. «12,781,410,720 bytes of tensors in a 12,781,426,176-byte device arena; the whole artifact is 53.7 GB, of which the table is 41.0 GB and is read out of the artifact's mapping rather than materialized».

### 4.6 sm_70-порт (1028fde3, полезен независимо от Qwen4)
- `device_tier.h`: `NINFER_TIER_*` из `CMAKE_CUDA_ARCHITECTURES` (компилируется 70/86/89).
- `pre_sm80.cuh`: cp.async→plain stores, redux.sync→shuffle-tree, BF16/TF32 m16n8 через shuffles+FMA; **фиксированный порядок суммирования → bit-identical результаты между arch**.
- `sm70_emulation.cuh`, `sm75_mma.cuh`, `radix_select.cuh` (device radix select для indexer), `direct_weight.cuh`, `device_multiprocessors.h`.
- `rope_yarn_schedule.cu` — YaRN-расписание для indexer rotation.

### 4.7 Регистрация (1367e647)
- `construct_target` по model_id → `ActiveTarget` variant; `ExecutorQ4 = ConcurrentExecutor<Qwen4ExpInstance>` в `engine.cpp`; CMake root `+add_subdirectory(targets/qwen4_exp)`.

---

## 5. Изменения shared runtime qwen3_6 (общего кода) и риски

Диапазон: 68 файлов +9,391/−188 (вместе с ops); по самому shared-рантайму/ядру — 38 файлов. Полный список изменённых:
- **core**: `expert_location.h`, `expert_read_pool.{h,cpp}`, `expert_route_bias.h`, `expert_stream.{h,cpp}`, `file_read_error.h`, `ngram_hash.{h,cpp}`, `nvtx.h`, `paged_kv_cache.cpp`, `paged_kv_storage.h`, `tensor.h`.
- **runtime**: `engine/engine.cpp`.
- **qwen3_6 export**: `decoder_state.h` (+50: `indexer_block/head_dim`, `mtp_indexer_*`, `ple_history_rows/depth`; `PagedKVCacheLayout`: `indexer_pooled`, `indexer_tail`, `ple_history` regions; `lane_layer_view`, `indexer_pooled/tail`, `ple_history` accessors), `model_view.h` (+46), `round_state.h` (+18).
- **qwen3_6 impl/runtime**: `api_impl.h`, `layouts.h` (+3), `layouts_impl.h` (+109), `mtp_impl.h` (+33), `program.h` (+12), `program_impl.h` (+8), `schedule.h` (+7), `speculative_target_impl.h` (+7), `text_context.h` (+97), `text_context_impl.h` (+523/−), `text_prefill_impl.h` (+2).
- **qwen3_6 state**: `decoder_state.cpp` (+87), `round_state.cpp` (+22).
- **qwen3_6_27b**: `package.h`, `config.h`, `load/bindings.{h,cpp}`, `package.cpp`, `variant.{h,cpp}` (+7 — новые Variant-константы со старыми значениями).
- **qwen3_6_35b_a3b**: `config.h`, `variant.{h,cpp}` (+68: `rotated_head(WeightsProfile)→false` («No 35B-A3B profile stores rotated projections»), комментарии про dense-модели).

Механизм изоляции (и его пределы):
1. Все новые пути — `if constexpr (Variant::hyper_connected / sparse_attention / ple_injection / mtp_carries_stack / has_final_norm ...)`. Константы по умолчанию = значения 35B-A3B; одноместные модели «выполняют ровно тот же код, что и до» (прямая формулировка e6f4544a).
2. **Реальные диффы общего кода** (работают для всех целей):
   - `post_mixer` получил неопределённый `const void* model` (37b9b7f9) — сигнатура变了, все варианты (27b, 35b_a3b) обновлены;
   - `ops::gated_rmsnorm` + параметр `GatedNormGate` (дефолт Silu; в launch есть ветка на гейт);
   - новые поля `DecoderStateSpec`/`PagedKVCacheLayout` (нулевые → cache не резервирует регионы);
   - `round_state`: MTP-тензоры появляются только при `mtp_state_rows != 0 && != hidden` (однопоточные цели — прежняя раскладка);
   - `paged_kv_storage.h` ограничен BF16/Int8Group64 плоскостями (для стрим-слоёв);
   - `decoder_state.cpp` +87 (indexer/ple-регионы, lane views).
- Риски: **низкие, но не нулевые**. Для наших живых qwen3.6-27b и 35b-a3b регрессия проверяется их C++-тестами — в форке они не добавлялись и не менялись. Обязательное действие при порте: прогнать наши 27b/35b-a3b C++-сьюты до и после.
- `text_context_impl.h` на tip сохраняет бросок «DFlash feature sink is incomplete» (~строка 166) и маску graph-capture `complete_mask = layers.size()==32 ? ~0U : (1U<<n)-1` (~строка 209) — поведение общих целей не тронуто.

---

## 6. Провенанс

- **Автор**: все 14 коммитов — `yangj <yangju@mail.zeensi.com>`, 2026-12-05.
- **«kinoyu»**: `git grep -ci kinoyu c6d0df7b` → **0 совпадений** по всему дереву.
- **«upstream»**: четыре коммита прямо указывают на «upstream ninfer tree» как источник ops:
  - 9039bb49: «Ported from the upstream ninfer tree's ops/sparse_attention and ops/kv_stream, restricted to BF16/INT8-G64 storages»;
  - 09eb5e17: порт из апстрима `ops/moe_route`;
  - bab91c00: «keeps this tree's vocabulary, not the upstream source's» (операнды под нашу таблицу);
  - 2086db77: «one structural change: table entry, upstream held bare void* GGUF bank pointers»;
  - 1028fde3: порт ops PLE/HC/indexer (без явного слова upstream, но та же линия).
  → Форк **дублирует апстримную линию NInfer по Qwen4** (ops + схема residency). Это и есть «kinoyu-линия», о которой спрашивал lead, — под именем «upstream ninfer tree», а не под литеральной строкой «kinoyu».
- **Геометрия**: 58a0bd29 — «Read from the release's published config and the upstream maintainer notes, not measured here»; `config.h` ссылается на `docs/maintainer/qwen4-exp-model.md` и «Qwen4-35B-A3B guide» — **этого документа в форке нет** (в `docs/maintainer/` только `qwen4-35b-a3b-artifact.md`, который сам ссылается на апстримный `qwen4-exp-model.md`).
- **HF-референсы**: docstring ops ссылаются на reference-классы `Qwen4ExpTextGatedResidual`, `Qwen4ExpTextPLEEmbedding`; моE-операнды общие с семейством «Qwen3.8-Flash-Next».
- **NOTICE** (строки 35–60): «tp1 golden-token identity gate against upstream feaf4dd» и «That upstream TP2 revision preserved single-GPU (--tp 1) behaviour from feaf4dd» — это **наша** 7dir-линейность (geoffwatts/ninfer-v100 + tuxKOH/ninfer-V100X2), унаследованная из базы; к Qwen4-порту отношения не имеет.
- **Вывод по дублированию**: форк не «чистая» работа с нуля — ops-слой и expert-streaming взяты из апстримного NInfer (там уже была Qwen4-линия), переписаны под нашу «vocabulary» (NativeExpertTable, row-split Q2, tier-слой). Геометрия и конвертер — самостоятельны (жёсткие EXPECTED_* против реального чекпоинта).

---

## 7. Готовность к запуску и порядок достроения

### Состояние на tip
- **Собрано/связано**: да (compile-checked; `create_program` без отказов; конвейер конвертера готов; 4 Python-теста + 1 C++ тест ops).
- **Запущено на устройстве**: **нет нигде** — ни один коммит не содержит device-run/golden-token данных.
- **Отвергаемые режимы** (plan_load + bind_artifact + create_program): `tp != 1`, `pp != 1`, `device_count != 1`, `max_concurrency != 1`, `dflash()`, `optimized_proposal()`, `volta_fast_decode`.

### Порядок достроения до наших целей (TP2 на 2×V100)
1. **Склейка с нашим master**: применить 13 коммитов (все кроме `554eb556` Bonsai/Windows — он тащит 48 файлов чужой работы; если Windows-порт нужен отдельно — выделенный cherry-pick с review общих изменений artifact reader/storage_layouts). Конфликтов с нашим master быть не должно (форк = наш master + линейка), но `554eb556` пересекается с нашими общими файлами.
2. **Проверка общего рантайма**: прогнать C++-тесты qwen3.6-27b и 35b-a3b (наши живые цели) — регрессия по §5.
3. **Донор-проверка Qwen4 (1×V100)**: сконвертировать чекпоинт (`tools/convert/qwen4_exp`), поднять текст-только (mtp=false, vision=false) на 16GB, golden-token сверка с HF/апстримом. Без этого TP-портировать незачем — сначала доказываем математику.
4. **TP2-порт** (основная работа, форк её не делал):
   - `plan_load`/`create_program`: снять отказ `tp != 1`; ранки исполнения.
   - **Expert-пулы per rank**: `ExpertStream` single-device («no rank bookkeeping») → либо 2 независимых ExpertStream (по 128 экспертов/rank, свой mmap-файл/смещение), либо ранковая таблица. `bind_expert_banks` сейчас биндит только в `execution.primary()`.
   - **Hyper-connection через ранки**: 4-потоковый стек [8192, T] **не ранково-параллелен** (каждый ранк хранит полный стек; блоки пишут в стек через allreduce — `allreduce.h` уже включён в `variant.h` с «tp2 leaf signatures»).
   - **QSA per rank**: 16 Q-head → 8/rank, 2 KV → 1/rank; indexer 4 heads → 2/rank + общий key-head (репликация или allgather); indexer-плоскости per rank; allreduce attention-выхода (G=8 → G=4/rank).
   - **GDN per rank**: 16 key → 8, 32 value → 16; linear-state [n_v·d_k·d_v] делится по value-heads.
   - **PLE per rank**: хэш/staging — host-side, реплицируется (40GB mmap общий, без ранков).
   - **Embeddings/head per rank**: vocab 248,320 → 124,160/rank.
   - **MTP**: peer-wiring уже заархитектурен в TextContext (`mtp_peer_`, `mtp_weights_for(rank)`, проверка `device_count == tp+1`); осталось включить в qwen4_exp-план.
   - **CUDA Graph per rank** (indexer/strим-KV спроектированы под фиксированные адреса — friendly).
5. **Тесты**: C++ unit-тесты 7 новых ops (минимум: hyper_connection против numpy-референса, qsa_indexer select против brute-force, sparse_attention против dense-attention на выбранных блоках, moe_experts_native Q2 против BF16 с допустимой погрешностью, ple_inject против HF-референса, kv_stream roundtrip, moe_route order).
6. **Доработки конвертера**: (опционально) вынести EXPECTED_* в конфиг; добавить DFlash-поддержку в будущем (если модель появится).
7. **Очистка stale-комментариев** (config.h Vision, package.h шапка, artifact doc intro) — при склейке.

Оценка: шаги 1–3 — дни; шаг 4 (TP2) — основная масса (неделя-две с учётом debug на V100); шаги 5–6 — параллельно.

---

## 8. VRAM/диск-бюджет

### Диск
| Объект | Байты | Десятичный/бинарный |
|---|---|---|
| Полный артефакт `.ninfer` | ~53.7×10⁹ | 53.7 GB (38.2+12.8 GiB) |
| — `ngram/table/bf16` (160,003,584 строк × 256 B) | 40,960,917,504 | 41.0 GB = 38.2 GiB |
| — тензоры (payload) | 12,781,410,720 | 12.78 GB = 11.91 GiB |
| — 6 ресурсов + `ngram/hash` | ~0.3 MB | tokenizer-compat и пр. |
| Device-арена (planned) | 12,781,426,176 | 12.78 GB = 11.91 GiB |

Таблица mmap-ится вторым mapping артефакта и **никогда не резидентна** (строчки читаются в PLE-слое по запросу).

### Разбивка тензоров
| Состав | Payload | Q2-банки (эксперты) | Неекспертное (резидентное) |
|---|---|---|---|
| Полный (text+vision+MTP) | 12,781,410,720 B = 11.91 GiB | 41 × 226,492,416 = **9,286,189,056 B = 8.65 GiB** | **3,495,221,664 B ≈ 3.26 GiB** |
| Text-only (40 слоёв) | 12,198,574,080 B = 11.35 GiB | 40 × 226,492,416 = 9,059,696,640 B = 8.44 GiB | 3,138,877,440 B ≈ 2.93 GiB |
| +Vision (333 тензора) | Δ 280,664,992 B ≈ 267.8 MiB | — | Δ 267.8 MiB |
| +MTP (798 тензоров) | Δ 302,171,648 B ≈ 288.2 MiB | Δ 226,492,416 B = 216 MiB (банк слоя 41) | Δ 75,679,232 B ≈ 72.2 MiB |

В expert-streaming режиме Q2-банки **не занимают VRAM**: резидентные веса = 3.26 GiB (полный) / 2.93 GiB (text-only) + таблицы Weight (небольшие) + shared experts (уже в неекспертном).

### Одиночная V100-SXM2 16GB (режим форка, tp=1)
| Позиция VRAM | Оценка |
|---|---|
| Резидентные веса (полный состав) | 3.26 GiB |
| CUDA context + драйвер | ~0.4 GiB |
| GDN linear state per lane (30 слоёв: recurrent [32×128×128] FP32 ≈ 2 MiB/слой + conv [8192×3] BF16) | ~60–62 MiB |
| QSA indexer-плоскости per lane (device, FP32 [128, cap/4+1] + tail, 10 слоёв = **1.28 KiB/токен**) | 32K ctx: 40 MiB; 256K: 320 MiB; 1M: 1.28 GiB |
| PLE history per lane (FP32 [8192, 3]) | 96 KiB |
| MTP state (BF16 [8192, T]) | 16 KiB/токен |
| Device-пул стрим-KV (4-токенные страницы + residency map) | десятки MiB |
| Активационный workspace (пропорционален T чанка: hyper_stack FP32 [8192, T] = 32 KiB/токен + attention-проекты + GDN-проекты) | ~100–200 KiB/токен чанка |
| **Expert-слоты** (budget = free/2; слот = 884,736 B ≈ 864 KiB) | text-only, 32K ctx: free ≈ 11 GiB → пул ~5.5 GiB ≈ **~6,300 слотов ≈ 60%** всех 10,496 эксперто-инстансов (41×256); 1M ctx: пул ~3.5–4 GiB ≈ ~4,500 слотов ≈ 43% |

**Вывод**: text-only при ctx ≤ 64K — влезает с запасом (~2–3 GiB headroom); полный состав (vision+MTP) при ctx ≤ 32K — влезает; при 1M ctx — впритык (indexer 1.28 GiB), пул экспертов сокращается, стриминг чаще (latency-риск на одиночной карте). Host RAM: pinned-хранилище полного KV стрим-слоёв = 10 слоёв × 2 KV × 256 dim × 2 B × ctx = **2 GiB/слой на 1M ctx → 20 GiB host** (BF16; INT8-G64 ≈ 15 GiB) — это уже системная память.

### TP2 на 2×V100-SXM2 16GB (наша цель; требует п.4 из §7)
| Позиция (per rank) | Оценка |
|---|---|
| Dense-веса (attention/GDN/embs/head пополам + HC/PLE/нормы реплицируются) | ~1.7–2.0 GiB |
| Q2-банки: 128 экспертов/rank × 884,736 B × 41 слоёв | **4,643,094,528 B ≈ 4.33 GiB** (полный банк резидентен — стриминг не нужен; либо пул free/2 как в форке) |
| KV per rank (1 KV-head/слой QSA на 1M ctx) | 1 GiB/слой → 10 GiB device (или стрим в host как в форке: 10 GiB host) |
| Indexer-плоскости per rank (64 dim-равносильно: 128→64? нет — pooled [128, blocks] хранится на ранк целиком или половинится по head-разрезанию indexer: 0.5×) | 1M ctx: 0.5–1.28 GiB |
| GDN state per rank (16 value-heads/rank) | ~30–31 MiB |
| Workspace/активации (T-зависимо) | как в одиночном |

**Итого per rank ≈ 6.5–7.5 GiB (без полного device-KV; со стрим-KV — ~4–5 GiB device + 10 GiB host)** → **комфортно влезает в 16GB** с крупным headroom под workspace и стриминг. NVLink v2 (160 GB/s) закрывает allreduce-объёмы: HC-стек 8192×T×4B + attention-выходы — при T=64 это десятки MiB на pass, тривиально.

### Пиковые сценарии (упоминание)
- Prefill-чанк T=2048: workspace ≈ 2048 × ~150 KiB ≈ 300 MiB — укладывается в headroom.
- CUDA Graph capture (verify): пул 4-токенных страниц + residency map фиксированы — память постоянна, позиция — device-слово (replay-стабильно).

---

## 9. Риски

1. **Нет ни одной device-проверки** (главный риск). Вся математика (Q2-декод, radix select, indexer, sparse attention, HC, PLE) проверена только компиляцией. Ошибки могут быть где угодно; порядок: сначала golden-token на 1×V100 (текст), потом расширение.
2. **TP2 отсутствует полностью.** Single-device by design (expert-пулы, HC-стек, indexer-плоскости). Шов есть (allreduce.h, MTP peer-wiring), но работа — наша, объёмная (§7.4).
3. **Дублирование апстримной Qwen4-линии.** 4 comit'а — порты из «upstream ninfer tree». Если апстрим продолжит эту линию (улучшения, багфиксы, новые форматы) — наш форк будет расходиться; нужен процесс синхронизации (или осознанный fork-диф). В нашем 7dir-форке аналогичная ситуация уже есть (NOTICE: feaf4dd-линия).
4. **Regressions по общему рантайму** (e6f4544a, c6d0df7b, 966e3bbb трогают qwen3_6 pass): изолированы `if constexpr`, но сигнатура `post_mixer`, `GatedNormGate`, новые cache-регионы — общий код. Обязательный прогон наших 27b/35b-a3b C++-тестов.
5. **Отсутствие C++-тестов новых ops** (7 из 7). Python-тесты покрывают только конвертер/инвентарь/нгамы. До TP-порта нужно минимум smoke-тесты ops.
6. **Latency стриминга экспертов на одиночной карте**: pool ~43–60% резидентности; miss = чтение через page cache (NVMe). На 1×V100 prefill будет «плавным»; decode с top-8 × 40 слоёв — зависит от hit-rate. На TP2 (банк/rank резидентен) проблема снимается.
7. **Indexer-плоскости растут с контекстом** (1.28 KiB/токен/ранк): 1M ctx = 1.28 GiB/rank — планировать capacity осознанно (не «нативные» 1M по умолчанию).
8. **Host RAM 20 GiB** для полного 1M KV (стрим-режим) — требование к серверу.
9. **Stale-документация/комментарии** (4 места, §3) — риск неверного чтения состояния при порте.
10. **Геометрия «из опубликованного конфига»** (58a0bd29) — не измерена; защищена только жёсткими EXPECTED_* конвертера. Если релизный чекпоинт обновится — EXPECTED_* сломают конвертацию (это хорошо, защита).
11. **`554eb556`** (Bonsai/Windows) в линейке — cherry-pick-шум: 48 файлов, включая общие (artifact reader +179, storage_layouts +141, CMake). Для Qwen4-интеграции не нужен; при склейке отсечь.
12. **YaRN для indexer**: на tip `attn_mix` использует plain `RopeYarn{}` («This variant's rotary is the model's own (no YaRN domain)»), а YaRN-расписание (1028fde3) — написано, но для indexer rotation видимо не активируется. Сверить с HF-референсом (возможный источник расхождений при длинном контексте).
13. **Q2-точность**: 0.28 B/value — агрессивная квантизация (диапазон [−2,1) two's complement). Точности для 35B-A3B может не хватить для паритета; Q4-вариант банков (+~180 MiB/слой… нет: 407−216 = +191 MiB/слой × 41 ≈ +7.7 GiB арены) — запасной вариант, формат Q4 в дереве уже есть.

---

## Приложение: шпаргалка по ключевым файлам (tip `c6d0df7b`)

| Файл | Что внутри |
|---|---|
| `src/targets/qwen4_exp/impl/config.h` | Геометрия модели (hidden 2048, 40 слоёв, QSA×10/GDN×30, HC 4×2048/rank256, PLE 160,003,584 строк, MoE 256/8/512, MTP 1, ctx 1,048,576, gdn_gate_silu=false) |
| `src/targets/qwen4_exp/impl/variant.h` | Variant: hyper_connected/sparse_attention/mtp_carries_stack=true; has_final_norm=false; allreduce.h (tp2 seam) |
| `src/targets/qwen4_exp/impl/package.cpp` | plan_load (tp=pp=1, concurrency=1), make_sequence_planner, **bind_expert_banks** (bank_layers 40/41, ExpertStream free/2), create_program (без отказов) |
| `src/targets/qwen4_exp/impl/load/bindings.{h,cpp}` | bind text/indexer/Vision/MTP; отказ dflash/optimized_proposal/volta_fast_decode |
| `src/targets/qwen4_exp/impl/ngram/table.h` | mmap 40.96GB таблицы, проверка NGRAM_SPEC |
| `src/targets/qwen4_exp/export/ninfer/targets/qwen4_exp/package.h` | identity: qwen4-35b-a3b / qwen4_exp / groupwise-int |
| `src/targets/qwen3_6/impl/runtime/text_context_impl.h` | run_owned_layers (hyper_stack/ple_step/attn+mlp hc read-write), attn_mix (sparse branch: indexer_projection → append → select → sparse_softmax_attention), gdn_mix (GatedNormGate), mtp_forward_hyper/stem/tail/core, mtp_prefill_chunk, final_hidden (has_final_norm=false → copy), DFlash-throw, graph mask |
| `src/targets/qwen3_6/impl/runtime/linear_state_slots.h` | GDN-state слоты (2×concurrency, MTP candidate slot 2) |
| `src/targets/qwen3_6/export/ninfer/targets/qwen3_6/decoder_state.h` | DecoderStateSpec/PagedKVCacheLayout +indexer_block/head_dim, mtp_indexer_*, ple_history_*; lane_layer_view/indexer_pooled/indexer_tail/ple_history |
| `src/core/expert_stream.{h,cpp}`, `expert_location.h`, `expert_read_pool.{h,cpp}` | disk-resident expert streaming (single device), staging ring, CLOCK evict, Weight-таблицы в слоты |
| `src/core/ngram_hash.{h,cpp}` | NgramHashSpec/NgramHashConstants/FNV-1a 64, NgramContext (EOS) |
| `src/core/paged_kv_storage.h` | BF16/Int8Group64 плоскости (head_dim 256, group 64) |
| `include/ninfer/ops/{hyper_connection,ple_inject,ngram_rows,qsa_indexer,sparse_attention,kv_stream,moe_route,moe_experts,gated_rmsnorm}.h` | контракты ops (см. §4.2) |
| `src/ops/common/{device_tier.h,pre_sm80.cuh,sm70_emulation.cuh,sm75_mma.cuh,radix_select.cuh}`, `src/ops/launcher/rope_yarn_schedule.cu` | sm_70 tier-слой (bit-identical summation) |
| `tools/convert/qwen4_exp/{convert,inventory,recipe,ngram}.py` | конвертер (RECIPE_ID qwen4_exp-v1, EXPECTED_OBJECT_COUNT 32,760, payload 12,781,410,720 B) |
| `tests/targets/qwen4_exp/{test_inventory,test_ngram,test_recipe}.py`, `tests/ops/test_gated_rmsnorm.cpp` | тесты (только конвертер + gated_rmsnorm; C++ по новым ops — нет) |
| `docs/maintainer/qwen4-35b-a3b-artifact.md` | документация артефакта (единственный qwen4-документ; intro stale по MTP/DFlash) |