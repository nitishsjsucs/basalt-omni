# A - Anatomy of a model port in basalt (template: `gemma4`, target: `minicpmo` = Qwen3-8B decoder)

Read-only code study. All paths are relative to the repo root (`basalt-omni/`). Nothing was compiled or run (no GPU here);
every statement is from reading the source. Things I could not determine are collected in section 9.

Target geometry assumed (from the task): 36 layers, hidden 4096, 32 heads / 8 KV heads (group 4), head_dim 128,
SwiGLU MLP 12288, RMSNorm pre-norm, 1D RoPE on all pairs, vocab ~151k.

Contents
1. File inventory of the gemma4 port
2. The virtual interfaces a port implements
3. gemma4 dense forward (decode window, prompt chunk) and the Qwen3 delta
4. Weights: Geometry / tensor lookup / formats / LoadPlan
5. KV cache layout, `--kv`, writes/reads, eviction / re-basing
6. How image embedding rows enter the prompt read
7. Registration checklist (for a new id `minicpmo`)
8. Recommendation: copy gemma4 vs generalise the shared dense stack
9. Not determined / caveats

---------------------------------------------------------------------------------------------------------------------

## 1. Every file of the gemma4 port

Port directory total: 30 files, 6,280 lines (`src/models/gemma4/**` + `include/basalt/models/gemma4/kernels.hpp`).
"[MoE]" = only for the routed-expert 26B A4B; "[drafter]" = Google's assistant drafter; a plain Qwen3 port needs neither.

### Adapter
| File | Lines | Role |
| --- | ---: | --- |
| `src/models/gemma4/adapter.cpp` | 108 | `class Adapter : model::ModelAdapter`; arch name, validate/describe, `make_model()`, tokenizer spec, tool/reply form, pre-tokenizer, `gpu_modes {0,0,0}`, `max_slots 64`, `pooled_slots true`, `kv_formats {fp16, fp8}`, `finish_flags` (checks `--kv`, derives `--spec` from the pack's drafter), `token_names`; exports `basalt::models::gemma4::make_adapter()` (:106) |
| `src/models/gemma4/meta.hpp` | 42 | `kArch`, `validate_meta(GgufFile)`, `describe_meta(GgufFile)`: runtime-free so a CPU test can link it |

### Loader / plan
| File | Lines | Role |
| --- | ---: | --- |
| `src/models/gemma4/pack.hpp` | 81 | `Geometry`, `DrafterGeometry`, `TensorRef`, `ExpertLayer`, `Pack` (file + geometry + `std::map<std::string, TensorRef> tensors`), `open_pack()` |
| `src/models/gemma4/pack.cpp` | 156 | reads `meta.gguf_kv["gemma4.*"]` into `Geometry`, validates the attention layout, builds the tensor table, parses `experts.layout` [MoE] |
| `src/models/gemma4/model.hpp` | 218 | `Mat`, `LayerWeights`, `DrafterWeights`, `class Gemma4Model : model::LoadedModel`, sizing function declarations (`session_bytes`, `shared_bytes`, `pool_cells`, `attach_bytes`, `pool_fixed_bytes`, `kv_floor_shape`, `mlp_workspace`), `make_session` |
| `src/models/gemma4/model.cpp` | 772 | `plan()` (:305-540: open pack, allocate + queue every tensor in the `LoadPlan`, rotary tables, drafter, vision staging, context/KV-floor sizing, expert tier), `attach()` (:542-587: sessions, KV pool budget, floor), memory dry-run `plan_memory()` (:646-770), vision lender (:613-638) |
| `src/models/gemma4/experts.hpp` / `.cpp` | 64 / 347 | [MoE] `TierExperts`: expert placement tables and the doorbell hand-off to the CPU pool |

### Session (setup, shared scratch)
| File | Lines | Role |
| --- | ---: | --- |
| `src/models/gemma4/session_internal.hpp` | 235 | `struct Shared` (forward scratch all sessions share + `model::BatchShared` + `PromptPath`), `struct Drafts` [drafter], `class Session final : model::BatchSession` (every override declared here) |
| `src/models/gemma4/session.cpp` | 253 | `lay_shared`/`lay_own` (one allocation list used both to allocate and to count bytes), `attach_bytes`, `Shared::init`, `Session::init` (pool ranges, caches, buffers), `make_session` |

### Decode
| File | Lines | Role |
| --- | ---: | --- |
| `src/models/gemma4/session_forward.cpp` | 319 | `stage` (tokens/positions to card), `forward`/`launch_window` (graph per window shape), `kv_segs`, `attn_rows`, `product`, **`body()`** (:121-218, the layer walk + head), `dproduct`/`draft_chain` [drafter], `draw` (sampler) |
| `src/models/gemma4/session_decode.cpp` | 201 | `decode_window` (:7-39), the `BatchSession` hooks (`batch_reserve/stage/forward/take`, :41-86), `set_logit_bias`, `resample_row`, `row_logprobs`, `info_words`, `weight_map`, `set_low_memory`, `copy_logits`, `set_history`, `draft_begin/draft_end` [drafter] |

### Prompt / prefill
| File | Lines | Role |
| --- | ---: | --- |
| `src/models/gemma4/session_prompt.cpp` | 111 | `prefill_chunk` (:12-70: canonical 2,048 grid; >16 rows -> prompt path, else decode windows; `beside` reads), `encode_image` (:74-81), `prefill_embeddings` (:83-109) |
| `src/models/gemma4/prompt.hpp` | 105 | `class PromptPath`: chunk buffers shared by the model's sessions, `chunk()`, `picture()`, park/unpark, expert staging |
| `src/models/gemma4/prompt.cpp` | 363 | `layout` (one carved allocation, also the sizing), `begin/end` [MoE staging], `stage`, `chunk` (:236-241), `picture` (:243-247), **`layers()`** (:249-361, the chunk layer walk) |

### Caches / state
| File | Lines | Role |
| --- | ---: | --- |
| `src/models/gemma4/session_state.cpp` | 190 | ring checkpoints (`running_bytes/running_state/running_restored`), full-layer cells (`cells_bytes/save_cells/restore_cells`), KV pool (`kv_back/kv_trim/kv_pool_line/kv_by_card/kv_unmapped_by_card`), expert counters |
| (cache structs) | - | `SegKv`, `KvSegs`, `KvType`, `kv_elem` live in `include/basalt/models/gemma4/kernels.hpp:47-73`; pool layout in `model.cpp:49-118` |

### Vision glue
| File | Lines | Role |
| --- | ---: | --- |
| `src/models/gemma4/vision.hpp` / `.cpp` | 38 / 62 | `plan_image` (processor's resize rule), `encoder_input` (alpha over white, bicubic) |
| `src/models/gemma4/vision_encoder.hpp` / `.cpp` | 53 / 66 | `ImageEncoder`: wraps shared `vision::CudaEncoder` + `vision::EncoderRegion` + `vision::Mmproj` (projector `gemma4v`), staged in pinned RAM, device region lent by the prompt path |

### Kernels (library `gemma4_kernels`)
| File | Lines | Role |
| --- | ---: | --- |
| `include/basalt/models/gemma4/kernels.hpp` | 196 | public kernel API: `kRows 16`, `kBatchRows 64`, `window_rows`, `kMaxHeads 32`, `kMaxGroup 16`, `LayerShape`, `RopeTab`, `rope_tables`, `KvType`, `SegKv`, `KvSegs`, `Prep`/`attn_prep`, `Attn`/`attn_decode`, `derive_keys`, `AttnPrompt`/`attn_prompt`, glue (`embed_rows`, `add_norm`, `gelu_mul`, `gelu_pack`, `moe_inputs`, `FfnEnd`/`ffn_end`, `softcap`), MoE doorbell |
| `src/models/gemma4/kernels/attn.cu` | 259 | `prep_kernel<D>` (per-head RMS norm, rotary, cache write), `attn_merge_kernel`, `derive_keys_kernel<HD>`, `rope_tables`, entry points `attn_prep`, `attn_decode`, `derive_keys` |
| `src/models/gemma4/kernels/attn_mma.cu` | 456 | `attn_mma_kernel<HD,RG,NS,DEC,DIRECT>`: flash-style attention on fp16 tensor cores (m16n8k16) for both the prompt (`attn_prompt`) and the decode chunks (`attn_chunks`) |
| `src/models/gemma4/kernels/attn_split.cuh` | 44 | how a decode row's keys split into chunks (`Split`, `split_of`, `chunk_len`, `kMaxChunks 64`) |
| `src/models/gemma4/kernels/glue.cu` | 297 | embed, post-norm + residual, GELU, `ffn_end`, softcap, MoE ring/merge |

### Tests inside the port
| File | Lines | Role |
| --- | ---: | --- |
| `src/models/gemma4/kernels/kernels_parity.cpp` | 722 | GPU test `gemma4_kernels_parity`: every kernel vs a double reference, batch window bitwise equal to solo, prompt vs decode attention, split anywhere bitwise equal, picture span, microbench lines |
| `src/models/gemma4/kernels/kernels_parity_common.hpp` | 47 | shared helpers of the parity test |
| `src/models/gemma4/kernels/kernels_parity_experts.cpp` | 294 | [MoE] MXFP8 expert layer parity |
| `src/models/gemma4/vision_test.cpp` | 63 | CPU test `gemma4_vision_test` (image plan vs the processor's sizes) |
| `src/models/gemma4/vision_parity.cpp` | 118 | tool `gemma4_vision_parity` (not a ctest: needs the pack) |

### CMake
| Where | Role |
| --- | --- |
| `cmake/models.cmake:6` | `set(BASALT_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next)` |
| `cmake/model_libs.cmake:271-298` | `if(BASALT_MODEL_GEMMA4)`: `gemma4_kernels`, `model_gemma4`, and under `BUILD_TESTING` the three test targets |
| `cmake/model_libs.cmake:623-631` | composition root `models` links `model_${_m}` for each built model and defines `BASALT_MODEL_<UP>=1` |
| `cmake/tests_prefill_cpu.cmake:232` | `native_expert_parity --gemma4` [MoE] |

Note: the task said "the gemma4 parts of CMakeLists.txt (search BASALT_MODEL_GEMMA4)". In this tree the top-level
`CMakeLists.txt` holds no model code; it includes `cmake/models.cmake` (:122) and `cmake/model_libs.cmake` (:164).

### Outside the port directory (still part of "the port")
| File | Lines | Role |
| --- | ---: | --- |
| `tools/convert/checkpoint_gemma4.py` | 934 | checkpoint -> `.basalt` pack (tensor naming, FP8/NVFP4 rounding, tokenizer, meta, mmproj) |
| `tools/convert/test_checkpoint_gemma4.py` | 512 | converter tests |
| `tools/convert/convert.py:842-849` | dispatch on `config.json` `model_type` |
| `serve/models/gemma4.py` | 505 | chat dialect (template rendering, output parser, tool calls) |
| `serve/models/__init__.py:98-100` | `dialect_for("gemma4")` |
| `serve/tests/test_gemma4_dialect.py`, `serve/tests/fixtures/gemma4_chat_template.jinja` | 458 / 390 | dialect tests + template fixture |
| `docs/models/gemma4.md`, `docs/model-file/gemma4.md`, `docs/precision/gemma4.md` | 140 / 42 / 74 | guide, pack format, precision page |
| `data/bench/gemma4/{conv,struct,prose,prefill}.ids` | - | benchmark fixtures in gemma's token ids |
| `data/profiles/gemma4-30x128.prof` | 429 | [MoE] routing profile |
| `include/basalt/models/vram_reserve.hpp:44-47` | - | `kGemma4Reserve` (1024 MiB default `--vram-reserve-mib`) |

---------------------------------------------------------------------------------------------------------------------

## 2. The exact virtual interfaces

All in `include/basalt/model/adapter.hpp` unless stated. "PURE" = `= 0`.

### 2.1 `ModelAdapter` (adapter.hpp:574-670)

PURE (a port must write these):
```cpp
virtual const char* arch() const = 0;                                         // :578
virtual std::string validate(const GgufFile& meta) const = 0;                 // :580
virtual ModelDesc describe(const GgufFile& meta) const = 0;                   // :582
virtual TokenizerSpec tokenizer_spec() const = 0;                             // :592  {vocab_key, chat_format}
virtual int max_slots() const = 0;                                            // :609
virtual program::GpuModes gpu_modes() const = 0;                              // :633  {peer, split, tensor} max cards, 0 = not run
virtual TokenNames token_names() const = 0;                                   // :634  {eos[], turn, image_pad, video_pad, reply_role, system_role}
virtual PreTokenizer pretokenizer() const = 0;                                // :645  {name, split fn, ignore_merges, sentencepiece}
virtual program::grammar::ToolForm tool_form() const = 0;                     // :648
```
Effectively required (non-pure, but a session model must override):
```cpp
virtual std::unique_ptr<LoadedModel> make_model() const { return nullptr; }   // :584  null => "runs its own start" (start.cpp:17)
```
Optional (defaults in parentheses), with what gemma4 overrides marked `[g4]`:
```cpp
Result start(const LoadRequest& req, Started& out) const;                     // :587  NOT virtual: plan -> place_start -> attach (src/model/start.cpp:15-39)
virtual std::vector<std::string> shipped_profiles(const std::string&) const;  // :590  ({})            [g4, MoE only]
virtual std::vector<SideTableSpec> side_tables(const ModelDesc&) const;       // :591  ({})
virtual std::optional<int> run(CommonOptions&, std::vector<GpuCard>&) const;  // :594  (nullopt: shared server)
virtual KvFormats kv_formats() const;                                         // :600  ({} = no --kv) [g4: {{"fp16"},{"fp8"}}]
virtual int planned_spec(const program::CommonOptions& o) const;              // :602  (o.spec >= 2 ? o.spec : 0)
virtual const char* quality_flags() const;                                    // :604  ("")
virtual int quality_window() const;                                           // :606  (1)
virtual bool pooled_slots(const program::CommonOptions& o) const;             // :614  (false)         [g4: true]
virtual bool reads_beside(const program::CommonOptions& o) const;             // :622  (true)
virtual bool blas_own_workspaces() const;                                     // :629  (false)
virtual size_t kernel_stack_limit_bytes() const;                              // :631  (0)
virtual std::vector<PreTokenizer> pretokenizers() const;                      // :647
virtual ToolForm tool_form(const core::ModelFile&) const;                     // :650
virtual program::grammar::ReplyForm reply_form() const;                       // :652  (<think> block) [g4]
virtual ReplyForm reply_form(const core::ModelFile&) const;                   // :654
virtual std::unique_ptr<program::CommonOptions> make_options() const;         // :656
virtual bool apply_flag(const FlagRow&, const FlagValue&, FlagArgs&, CommonOptions&, int& code) const;   // :660 (false)
virtual std::optional<int> finish_flags(program::CommonOptions& o) const;     // :665  (nullopt)       [g4]
virtual void plan_memory(const MemoryAsk& ask, MemoryPlan& out) const;        // :669  (sets out.reason) [g4 -> gemma4::plan_memory]
```
Registration API: `void register_adapter(std::unique_ptr<ModelAdapter> a, const char* file_arch = nullptr);` (:676).

### 2.2 `LoadedModel` (adapter.hpp:528-547)
```cpp
virtual const ModelDesc& desc() const = 0;                                                         // :531 PURE
virtual int64_t context() const { return 0; }                                                      // :533 optional [g4]
virtual Result plan(const LoadRequest& req, core::LoadPlan& reads,
                    std::vector<std::unique_ptr<ModelSession>>& sessions) = 0;                     // :538 PURE
virtual Result attach(const LoadRequest& req, std::vector<std::unique_ptr<ModelSession>>& sessions) = 0;   // :541 PURE
virtual PeerHooks* peer() const { return nullptr; }                                                // :543 optional (multi-GPU peer)
virtual std::string gpu_report(int card) const;                                                    // :546 optional
```
Contract (adapter.hpp:526-541, docs/architecture/adding-a-model.md:120-133): `plan` decides and allocates everything and
queues every file range into `reads`, places no byte; the engine places the whole plan in one pass; `attach` runs once the
bytes have landed and makes the sessions (unless `plan` made them). The start must end with 1..`req.sessions` sessions
(start.cpp:33).

### 2.3 `ModelSession` (adapter.hpp:188-524)
PURE - only two:
```cpp
virtual Result decode_window(const DecodeRequest& r) = 0;     // :191
virtual Result prefill_chunk(const PrefillRequest& r) = 0;    // :192
```
Request structs: `DecodeRequest` (:130-148: `tokens, n_tokens, pos, next_token, row_tokens, logits, sampling, history,
history_len, drawn_drafts, tree_accepted`), `PrefillRequest` (:163-185: `tokens, n_tokens, pos, rows_after, progress,
live, stop, total_tokens, more, yield, chunk_rows, beside, between, others, next_tokens, next_n, images, n_images`),
`PrefillImageSpan` (:156-161), `ImageGrid` (:151-153), `Result{Status{Ok,NotImplemented,Error,Refused}, message}` (:86-92).

Everything else is optional with a working default. Grouped, with the gemma4 dense overrides marked `[g4]`
(declarations at `src/models/gemma4/session_internal.hpp:108-233`):

Prompt grid / scheduling
```cpp
virtual int prefill_window_rows() const { return 0; }          // :196  [g4: kChunk=2048 with the pool]  0 = reads stay exclusive
virtual int prefill_alone_rows() const;                        // :200
virtual int prefill_alone_min_rows() const { return 0; }       // :203
virtual int prefill_beside_rows() const { return 1; }          // :206  [g4: INT_MAX when experts are off the card]
virtual int64_t prefill_between_min_rows() const { return 0; } // :209
virtual bool prefill_yieldable() const { return false; }       // :211
virtual bool prefill_mixed_images() const { return false; }    // :213  true => prefill_chunk takes PrefillImageSpan blocks
virtual int prefill_mixed_chunk_rows() const { return 0; }     // :215
virtual void end_prompt() {}                                   // :299
virtual void admissions_follow(bool more);                     // :301
virtual int prompt_fold_window() const { return 1; }           // :328
virtual int64_t prompt_fold_turn_limit() const { return 0; }   // :330
```
Batching (the pool/batch hooks)
```cpp
virtual int batch_rows() const { return 0; }                   // :217  [g4: sh_->R]  0 = sessions do not batch
virtual int batch_capacity() const;                            // :220
virtual int round_rows(int slots) const;                       // :224
virtual int window_rows_class(int rows) const;                 // :231
virtual bool timed_windows() const { return true; }            // :234
virtual bool measured_rounds() const { return false; }         // :240
virtual bool full_draft_windows() const { return false; }      // :243
virtual std::pair<int,int> routed_experts() const;             // :245
virtual Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n);   // :249 default = windows in turn
// 2-card split pipeline (:257-279): split_pipeline_capable, decode_batch_stage0/1, set_split_pipeline_overlap ... (not gemma4)
virtual Result round_begin(int running);                       // :282
virtual Result decode_kept(ModelSession* const* sessions, const int* kept, int n);   // :290
virtual Result prepare() { return {}; }                        // :295
virtual void between_requests() {}                             // :297
```
`decode_batch` is normally not written by hand: derive from `model::BatchSession`
(`include/basalt/model/batch_driver.hpp:66`), whose `decode_batch` is `final` (:68) and write its hooks:
```cpp
virtual const char* batch_name() const = 0;                                                        // batch_driver.hpp:299 PURE
virtual int64_t batch_context() const = 0;                                                         // :301 PURE
virtual BatchShared& batch_shared() = 0;                                                           // :303 PURE
virtual cudaStream_t batch_stream() const = 0;                                                     // :305 PURE
virtual bool batch_reserve(const DecodeRequest& r, std::string& err) = 0;                          // :309 PURE
virtual bool batch_stage(const BatchView& v, GraphLru<core::CapturedGraph>::Key& key, std::string& err) = 0;   // :312 PURE
virtual bool batch_forward(const BatchView& v, std::string& err) = 0;                              // :318 PURE
virtual void batch_take(const BatchView& v, int i) = 0;                                            // :331 PURE
virtual const int32_t* batch_draw(const BatchView& v, int i, std::string& err) = 0;                // :334 PURE
virtual bool batch_captured() const { return true; }           // :322 optional
virtual bool batch_key_per_seg() const { return true; }        // :324 optional
virtual bool batch_key_sessions() const { return true; }       // :326 optional
virtual bool batch_ready() const { return true; }              // :328 optional
virtual bool batch_end(std::optional<cudaError_t> synced);     // :338 optional
```
gemma4's implementations: `session_internal.hpp:117-131`, `session_decode.cpp:41-86`.

Sampling on a window's head rows (forwarded to `core::HeadDraws`, `include/basalt/core/head_draws.hpp:30`)
```cpp
virtual Result set_logit_bias(const float* bias);                                                  // :303 [g4]
virtual bool slot_logit_bias() const { return false; }                                             // :308
virtual Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token);   // :312 [g4]
virtual Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out);           // :366 [g4]
virtual Result copy_logits(int row, float* out);                                                   // :368 [g4]
```
Drafting (all optional; default "no drafter")
```cpp
virtual int max_window() const { return 1; }                   // :314 [g4]
virtual int max_verify_window() const;                         // :317 [g4: kRows]
virtual int window_limit(int64_t pos) const;                   // :333
virtual int own_window(const float* chance, int n) const;      // :337
virtual bool copy_drafts() const { return false; }             // :342 [g4]
virtual Result draft_begin(int32_t anchor, int64_t pos, int n);                                    // :345 [g4]
virtual void set_draft_launch_hook(const std::function<void()>* hook);                             // :349
virtual Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count);   // :352
virtual Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need);     // :363 [g4]
```
State: checkpoints, conversation cache, KV pool
```cpp
virtual size_t running_bytes() const { return 0; }                                                 // :381 [g4]
virtual Result running_state(int64_t pos, bool save, core::RunningState& s);                       // :382 [g4]  default NotImplemented "keeps no checkpoint"
virtual Result running_restored(int64_t pos, const uint8_t* head);                                 // :385 [g4]
virtual size_t cells_bytes(int64_t positions) const;                                               // :389 [g4]
virtual Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions);               // :393 [g4]
virtual Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions);      // :410 [g4]
// optional refinements (:390-430): cells_capture_bytes, park_cells_bytes, park_prefault_sizes, save_park_cells,
//   reuses_restored_cells, save_reusing_cells, copies_cells, can_copy_cells_from, copy_cells_from, idle_copy_limit,
//   copy_idle_end, streams_cells, cells_source, restore_cells_read          (gemma4 implements none of these)
virtual Result set_history(const int32_t* tokens, int64_t n);                                      // :432 [g4]
virtual int64_t disk_min_tokens() const { return 8192; }                                           // :434
virtual Result kv_back(int64_t positions) { return {}; }                                           // :471 [g4]
virtual void kv_trim(int64_t positions) {}                                                         // :473 [g4]
virtual std::string kv_pool_line() const { return {}; }                                            // :475 [g4]
virtual uint64_t kv_room_wanted(int64_t positions);                                                // :480
virtual uint64_t prompt_room_wanted(int64_t tokens);                                               // :484
virtual void kv_room_take() {}                                                                     // :486
virtual int64_t kv_ceiling() { return -1; }                                                        // :489 (elastic KV, qwen4exp)
virtual bool kv_above_base() const;                                                                // :491
virtual int64_t trim_kv(int64_t keep);                                                             // :494
```
Reports / memory
```cpp
virtual Result set_low_memory(bool low, int64_t& expert_slots);                                    // :372 [g4]  default NotImplemented => model cannot sleep
virtual Result set_vram_reserve(int64_t mib, int64_t& expert_slots);                               // :375
virtual ExpertCounts expert_counts() const;                                                        // :441 [g4]
virtual std::vector<CardExperts> experts_by_card() const;                                          // :444 [g4]
virtual std::vector<CardKv> kv_by_card() const;                                                    // :450 [g4]
virtual std::vector<CardKv> kv_unmapped_by_card() const;                                           // :453 [g4]
virtual bool expert_map(int64_t&, std::vector<uint8_t>&, std::vector<uint32_t>&);                  // :456
virtual bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed);   // :462 [g4, dense packs]
virtual std::string info_words() const;                                                            // :467 [g4]
virtual bool window_cold() const; virtual bool window_parts(core::WindowParts&) const; virtual double window_capture_ms() const;   // :319-325
```
Images
```cpp
virtual Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid);   // :500 [g4]
virtual Result encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows);   // :507 (video)
virtual bool reads_patches() const { return false; }                                               // :511
virtual void images_begin(const std::vector<ImageKvHold>& holds);                                  // :515
virtual void images_done() {}                                                                      // :517 [g4]
virtual Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid grid);     // :520 [g4]
```

Minimum viable port = the 9 pure `ModelAdapter` methods + `make_model`, the 3 pure `LoadedModel` methods, and
`decode_window` + `prefill_chunk`. To serve through the shared server with slots, a model in practice also needs what
gemma4 has: `BatchSession` hooks + `batch_rows`, `kv_back/kv_trim` on `core::PooledKv`, `pooled_slots`, the head-row
calls, `save_cells/restore_cells` (+ `running_state`, trivially empty for a model with only full layers),
`set_low_memory`, `info_words`, `weight_map`, `kv_by_card`.

No reset hook exists: "there is no reset hook on `ModelSession`"; a forward-only state must restart when a read starts at
`pos == 0` (adding-a-model.md:14-21). A plain KV model has no such state.

---------------------------------------------------------------------------------------------------------------------

## 3. gemma4 dense forward, and the Qwen3 delta

Activations are fp32 rows `[rows][width]`; "a row's result never depends on how many rows share its call" is a hard rule
(kernels.hpp:6-8; CONTRIBUTING.md:28) and is what makes batch windows and drafting bit-identical.

### 3.1 Decode window: `Session::body()` - `src/models/gemma4/session_forward.cpp:121-218`
Window = up to `kRows = 16` rows per session, up to `kBatchRows = 64` in a batch window (kernels.hpp:19-20). Replayed from
a CUDA graph keyed by `(full_keys << 16) | (head << 8) | rows` (session_forward.cpp:50); a shape's first window runs
direct, the second is captured (:51-63).

| # | Step | gemma4 call (session_forward.cpp) | Kernel: shared (S) or gemma-only (G), declared at |
| --- | --- | --- | --- |
| 0 | PDL scope | `bk::PdlScope pdl(true, true)` :127 | S `include/basalt/kernels/pdl.hpp:37` |
| 1 | embedding gather x scale | `embed_rows(m_.embedding(), tok, rows, E, g_.embed_scale, x.x)` :128 | G `kernels.hpp:144` (`glue.cu:229`). Shared equivalent without scale: `kernels::iq_embed_rows(30, ...)` `include/basalt/kernels/iq_kernels.hpp:44` |
| 2 | pre-attention RMS norm -> bf16 activations | `wg::norm_pack(x.x, attn_norm, eps, E, rows, x.act, nullptr)` :129 (layer 0; later layers get it from `ffn_end`) | S `include/basalt/kernels/window_gemm.hpp:40` |
| 3 | q, k, v projections (one launch) | `wg::gemm(c, x.act, rows, x.ws)` with `c.fmt = Format::F8`, `c.n = 3` (2 when k_eq_v) :135-145 | S `window_gemm.hpp:93` (`Call` :73, `Matrix` :51) |
| 4 | per-head RMS norm of q (x q_norm), k (x k_norm), v (unweighted); rotary on q,k; write k,v to cache cell `pos % cap` | `attn_prep(p, rows)` :147-155 | G `kernels.hpp:77-93` (`attn.cu:75-119, 207-215`) |
| 5 | attention over cache, unscaled, softmax fp32, output straight to bf16 `x.act` | `attn_rows(a, qd, rows)` -> `attn_decode` in groups of 16 rows :156-162, :89-108 | G `kernels.hpp:99-113` (`attn_mma.cu:444-454` chunks, `attn.cu:124-153` merge) |
| 6 | output projection | `product(w.o, x.tmp, E, rows)` :163 (`wg::gemm`, Store) | S window_gemm |
| 7 | post-attention norm + residual: `x += rms(tmp) * post_attn` | `add_norm(...)` :165 | G `kernels.hpp:146` (`glue.cu:70-78`) |
| 8 | pre-MLP norm -> act | `wg::norm_pack(x.x, w.ffn_norm, ...)` :166 | S |
| 9 | gate + up products (one launch), format per matrix | `c.fmt = w.gate.fmt` (F8 or Nvfp4), `c.n = 2` :167-175 | S window_gemm |
| 10 | GELU(gate) * up -> bf16 act, zero padding to `n_ff_pad` | `gelu_pack(x.g, x.u, rows, g_.n_ff, F, F, x.act)` :176 | G `kernels.hpp:150` |
| 11 | down product | `product(w.down, x.mlp, E, rows)` :177 | S |
| 12 | `x = (x + rms(mlp) * post_ffw) * layer_scalar`, then the next layer's input norm fused (bf16 act) or the final norm (fp32 `xn`) | `ffn_end(fe, rows, E)` :178-202 | G `kernels.hpp:157-170` (`glue.cu:119-158`) |
| 13 | (drafter tap) copy `xn` | :204 | - |
| 14 | head: pack last `head` rows, tied-embedding FP8 rows with a scale per row | `wg::pack(...)` :206; `wg::gemm` with `c.m[0].row_scales = hm.scale` :207-216 | S `window_gemm.hpp:37, 60, 93` |
| 15 | logit softcap `cap * tanh(x / cap)` | `softcap(logits, head * V, g_.softcap)` :217 | G `kernels.hpp:194` |
| 16 | sampler | `Session::draw()` :288-317 -> `bk::sample_tokens(logits_, rows, V, hist, history_len, sp, pick_, st)` :311 | S `include/basalt/kernels/sampler.hpp:100` |
| 17 | redraw / logprobs / bias | `draws_.redraw`, `draws_.logprobs`, `draws_.set_bias` (session_decode.cpp:88-110) | S `include/basalt/core/head_draws.hpp:42-59`, `include/basalt/kernels/logprobs.hpp:35` |

The MLP GEMM per weight format in decode: one `wg::gemm` either way; `Mat::fmt` (model.hpp:33) is `wgemm::Format::F8`
(E4M3 codes + one fp32 scale per matrix) or `wgemm::Format::Nvfp4` (planes). NVFP4 needs a split-K workspace
(`mlp_workspace`, model.cpp:120-139 -> `wg::workspace_need`); F8 needs none.

### 3.2 Prompt read: `PromptPath::layers()` - `src/models/gemma4/prompt.cpp:249-361`
Chunks of up to `kChunk = 2048` rows on the absolute grid (session_prompt.cpp:27); a piece of <= 16 rows runs decode
windows instead (session_prompt.cpp:28, 44-60), "so a prompt's rows take the same arithmetic in one call or one call a
piece".

| # | Step | gemma4 call (prompt.cpp) | Kernel |
| --- | --- | --- | --- |
| 1 | embedding (or image rows copied in) | `embed_rows` :239 / `cudaMemcpyAsync(x_, emb, ...)` :245 | G / - |
| 2 | pre-attention norm, rounded to E4M3 per row (W8A8) | `fp8::rms_norm_quantize(x_, w.attn_norm, eps, rows, E, act_, nullptr)` :269 | S `include/basalt/prefill/fp8_gemm.hpp:21` |
| 3 | q,k,v in one segmented product | `fp8::gemm_segmented(qkv, s.one ? 2 : 3, E, act_, rows, Epilogue::Store)` :270-272 | S `fp8_gemm.hpp:46` |
| 4 | norm + rotary + cache write (same kernel as decode) | `attn_prep(p, rows)` :273-278 | G |
| 5 | (k_eq_v only) derive rotated fp16 keys | `derive_keys(...)` :282-288 | G |
| 6 | flash attention over the cache (fp16 tensor cores), `span` = picture rows attend both ways on window layers | `attn_prompt(a, rows)` :279-290 | G `kernels.hpp:128-139` (`attn_mma.cu:430-442`) |
| 7 | output projection | `fp8::quantize(q_, rows, qd, qd, act_)`; `fp8::gemm(w.o.w, E, qd, w.o.scale, act_, rows, tmp_, E, Store)` :291-292 | S `fp8_gemm.hpp:19, 33` |
| 8 | post-norm + residual | `add_norm` :293 | G |
| 9a | MLP, NVFP4 planes (W4A4): norm+quantize, gate, up, GELU, quantize, down | `fp4d::rms_norm_quantize` :296; `fp4d::product` x2 :297-298; `gelu_mul` :299; `fp4d::quantize` :300; `fp4d::product` :301 | S `include/basalt/prefill/fp4_dense.hpp:36, 44, 30`; G `gelu_mul` |
| 9b | MLP, FP8 (W8A8) | `fp8::rms_norm_quantize` :303; `fp8::gemm_segmented(gu, 2, ...)` :304-305; `gelu_mul` :306; `fp8::quantize` :307; `fp8::gemm(w.down...)` :308 | S / G |
| 10 | post-norm, residual, layer scalar | `ffn_end(fe, rows, E)` :310-358 | G |
| - | pacing when read beside decode windows: slices of 4 layers against the step budget | `model::beside_take(...)` :260-264 | S `include/basalt/model/beside.hpp:39` |

No head in the prompt path (prompt.hpp:43-44). The last prompt token is decoded by a decode window.

### 3.3 What is gemma-specific and Qwen3 does NOT need
| gemma4 feature | Where | Qwen3 |
| --- | --- | --- |
| Sliding-window layers interleaved with full layers; per-layer `LayerShape` with two head widths / KV-head counts | `pack.hpp:22-47` (`Geometry::shape(l)`, `swa`), ring caches `session.cpp:185-198`, ring checkpoints `session_state.cpp:7-61` | all layers full causal; one shape. (But see section 5: the ring machinery is exactly what a sliding-window stream needs.) |
| `k_eq_v` (`LayerShape::one`): one cache, K derived from V | `kernels.hpp:31`, `derive_keys` `attn.cu:155-197, 234-248`, non-DIRECT path in `attn_mma.cu:223-262`, `k16_/v16_` buffers `prompt.cpp:57-61` | not needed: delete |
| `layer_scalar` | `ffn_end` `glue.cu:142-147`; tensor `blk.N.layer_scalar` `model.cpp:404` | none |
| GELU(tanh) MLP | `gelu_pack/gelu_mul` `glue.cu:56-58, 97-115` | SiLU-gated (SwiGLU) |
| Post-sublayer norms (`post_attention_norm`, `post_ffw_norm`) | `add_norm` `glue.cu:70-78`, `ffn_end` | plain residual add |
| Unscaled attention | score = `x * kLog2e` only, `attn_mma.cu:350`; "attention is unscaled" `docs/models/gemma4.md:38` | scale `1/sqrt(head_dim)` |
| V RMS-normed without weights | `prep_kernel`: kind 2 has `w = nullptr` and is still normalised, `attn.cu:97, 104-106` | V is not normed in Qwen3 |
| "Proportional" partial rotary + two bases | `rot = partial_rotary * hd / 2` `pack.hpp:43`; two tables `model.cpp:362-373` | all pairs (`rot = hd/2`), one base |
| Embedding scale `sqrt(hidden)` | `embed_scale` `pack.cpp:58`, `embed_rows(..., scale)` | 1.0 |
| Logit softcap | `softcap` `session_forward.cpp:217`; `g.softcap <= 0` is refused `pack.cpp:82` | none |
| Tied head | converter emits `output.weight` from `embed_tokens` (`checkpoint_gemma4.py:119-122`) | tied or untied: the engine does not care, it only reads `output.weight` + `output.scale` |
| MLP inner width zero-padded to 128 (`n_ff_pad`) | `model.cpp:374-381` | 12288 is already a multiple of 256: no padding |
| Routed experts, expert tier, CPU doorbell | `experts.*`, `model.cpp:160-231`, `prompt.cpp:146-223, 312-357`, `session_forward.cpp:180-196` | none |
| Assistant drafter | `Drafts`, `draft_chain`, `draft_begin/end`, `DrafterWeights` | none (plain decode, `max_window() == 1`) |
| SentencePiece BPE pre-tokenizer | `adapter.cpp:21-24, 64-70` | Qwen BPE: shared `program::tokenizer::pretok_qwen35`, `qwen_tool_form()`, `qwen_token_names()` in `include/basalt/program/qwen_forms.hpp:13-39` |

### 3.4 What Qwen3 needs that gemma4 lacks (and where shared code already has it)
| Need | Status in tree |
| --- | --- |
| **head_dim 128** | gemma4 refuses it in three places: `pack.cpp:88` ("heads of 256 or 512"), `attn.cu:199-203`, `attn_mma.cu:421-426`. The kernels are templates: `prep_kernel<D>` with `D = hd / 32` (only 8 and 16 instantiated, `attn.cu:212-213`) and `attn_mma_kernel<HD, RG, NS = HD / 128, DEC, DIRECT>` (`attn_mma.cu:57-71`; instantiated `<256,8,1>` / `<512,4,4>` for prompts :439-440 and `<256,1,2>` / `<512,1,4>` for decode :451-452). `Cfg<128, RG, 1>` gives SW=128, KS=8, NT=16 and reads as generic, so new instantiations (`prep_kernel<4>`, `launch<128, 8, 1, false>`, `launch<128, 1, 1, true>`) look plausible - NOT compiled or tested by me. |
| **Scaled attention** | no scale parameter in gemma's kernels. Two options: (i) fold `1/sqrt(128)` into `attn_q_norm.weight` at convert/load time (q is `rms(q) * q_norm` then rotated; the score is linear in q, so this is exact up to one fp32 rounding of 128 weights and needs no kernel change); (ii) add a `float scale` to `Attn`/`AttnPrompt`/`MmaArgs` and multiply at `attn_mma.cu:350`. |
| **q/k norm semantics** | gemma's `attn_prep` already does per-head RMS norm with weights for q and k (`attn.cu:92-106`), the same shape as a per-head `q_norm`/`k_norm` RMSNorm. Needed change: a switch to NOT normalise V. |
| **Plain RoPE on all pairs** | gemma's convention already is rotate-half pairs `(i, i + hd/2)` with `f_i = base^(-2i/hd)` (`attn.cu:53-70, 217-230`); set `rot = hd / 2` and one base. No kernel change. |
| **SwiGLU, decode** | NVFP4 gate/up: `wg::Epilogue::SwiGLU` with `Call::act_out` leaves `h` as the next product's bf16 rows (`window_gemm.hpp:67, 79`); FP8 gate/up: `Epilogue::SwiGLU` is refused for FP8/BF16 (`src/kernels/cuda/window_gemm.cu:267`), so two Store products then `kernels::swiglu_bf16(g, u, h, rows, width, ld_gu)` (`include/basalt/kernels/dense_ops.hpp:33`) or `swiglu_scaled` (:30). The dense stack does exactly this in `src/dense/forward_ops.hpp:174-197`. |
| **SwiGLU, prompt** | NVFP4: `prefill::fp4_dense::swiglu(w_gate, w_up, s_gate, s_up, rows, K, act, gs, tokens, dst_bf16, ld, stream, amax)` + `quantize_amax` (`fp4_dense.hpp:58, 34`); FP8: `gemm_segmented` then `swiglu_scaled`, as `src/dense/forward_ops.hpp:688-703`. |
| **Plain residual** | decode: `wg::Epilogue::Add` (`window_gemm.hpp:65`, implemented `src/kernels/cuda/window_gemm.cuh:437` and `window_gemm_sliced.cuh:163`; used by `src/models/inkling2/dspark_hook.cpp:354, 370`) so the o and down products add straight into `x`. Prompt: `fp8::Epilogue::Add` (`fp8_gemm.hpp:27`), `fp4_dense::product(..., add = true)` (`fp4_dense.hpp:44`). Also `kernels::add_scaled` (`dense_ops.hpp:20`). |
| **Final norm** | `kernels::rms_norm_rows(x, w, n_tokens, n, eps, out, stream)` (`include/basalt/kernels/row_norm.hpp:11`, n a multiple of 4, at most 8192) or `wg::norm_pack(..., act, xn, ...)` (`window_gemm.hpp:40`). |
| **Embedding without scale** | `kernels::iq_embed_rows(30 /*BF16*/, table, row_bytes, tokens, n_tok, n_embd, out, stream)` (`iq_kernels.hpp:44`; n_embd a multiple of 256). |
| **`--kv fp8` safety** | gemma's fp8 cache is unit-scale E4M3 with no stored scale, justified by "keys are normed, so they fit" (`kernels.hpp:47`; `store_cell` `attn.cu:40-51`) and gemma's V is normed too. Qwen3's V is the raw v-projection: unit-scale E4M3 (range about 2^-9 .. 448) is not obviously safe. Start with fp16 only. |

Net: with those shared kernels, a Qwen3 decode/prompt layer needs **no model-specific glue kernel**; the only
model-level CUDA is the attention pair (prep + decode chunks/merge + prompt flash) taken from gemma4.

Qwen3-8B against gemma's other limits: `kMaxHeads = 32` (kernels.hpp:23): 32 heads is exactly at the limit; `kMaxGroup = 16`
and power-of-two group (pack.cpp:88-89): group 4 OK; `n_embd % 128` (pack.cpp:81): OK; NVFP4 MLP needs `n_ff % 256 == 0`
and `E % 256 == 0` (model.cpp:379): 12288 and 4096 OK; `nvfp4p::fits(rows, K)`: rows % 128, K % 64
(`include/basalt/kernels/nvfp4_planes.hpp:28`): OK; F8 window gemm: K a multiple of 128, 16-byte aligned W
(`window_gemm.hpp:91-92`): OK; no rows constraint on the F8 head was found (`window_gemm.cu:418-425`).

---------------------------------------------------------------------------------------------------------------------

## 4. How weights are described and loaded

### 4.1 Structs
`Geometry` (`src/models/gemma4/pack.hpp:22-48`):
```cpp
struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_ff = 0;
    int n_head = 0, n_kv_swa = 0, n_kv_full = 0, hd_swa = 0, hd_full = 0, window = 0;
    bool k_eq_v = false;
    float rms_eps = 1e-6f, rope_base = 1e6f, rope_base_swa = 1e4f, partial_rotary = 1.f, softcap = 0.f, embed_scale = 1.f;
    int n_expert = 0, n_used = 0, n_ff_exp = 0;   ///< 0 experts: a dense model
    int image_token = -1;
    int image_cells = 0;
    int64_t context_length = 0;
    std::vector<bool> swa;                        ///< per layer: a sliding-window layer
    DrafterGeometry drafter;
    bool moe() const; LayerShape shape(int l) const;
};
```
`Mat` and `LayerWeights` (`src/models/gemma4/model.hpp:29-47`):
```cpp
struct Mat { const uint8_t* w; const float* scale; int64_t rows = 0, K = 0; kernels::wgemm::Format fmt = Format::F8; };
struct LayerWeights {
    LayerShape sh; RopeTab rope;
    const float *attn_norm, *q_norm, *k_norm, *post_attn, *ffn_norm, *post_ffw, *scalar;
    Mat q, k, v, o, gate, up, down;
    /* MoE: post_ffw1, post_ffw2, pre_ffw2, router, blob_bytes, gu_type, d_type */
};
```
There is no separate "Weights" struct in gemma4: the model object holds `layers_`, `head_`, `output_norm_`, `embd_dev_`
(model.hpp:168-188). (The shared dense stack does have `dense::Geometry`/`dense::Weights`, see 8.)

`ModelDesc` (adapter.hpp:52-65) is what shared code sees: `arch, n_layers, n_embd, n_vocab, n_expert, ...,
context_length`. The embeddings-file check uses `desc().n_embd` (section 6).

### 4.2 Geometry source and tensor lookup
- Pack = `core::ModelFile` with a `meta` JSON section. `open_pack` (`pack.cpp:16-154`) requires `meta.arch == "gemma4"`
  (:19-23) and reads geometry from `meta.gguf_kv["gemma4.<key>"]` (:31-76): `block_count, embedding_length,
  feed_forward_length, attention.head_count, attention.head_count_kv[_full], attention.key_length[_full],
  attention.sliding_window, attention.k_eq_v, attention.sliding_window_pattern, attention.layer_norm_rms_epsilon,
  rope.freq_base[_swa], rope.partial_rotary_factor, final_logit_softcapping, embedding_scale, image_token_id,
  context_length`; `n_vocab` = count of `tokenizer.ggml.tokens` (:76). A missing key is an error naming it (:77-80).
- Tensor table: `meta.tensors` is an object name -> `{type_id, shape (GGUF order, innermost first), bytes, section
  (default "gguf"), offset}`; absolute offset = section offset + tensor offset (`pack.cpp:110-126`).
- Lookup by exact name: `const TensorRef* Pack::find(const std::string& n) const` (`pack.hpp:71-74`).
- Two loader helpers do all the work (`model.cpp`):
  - `float* Gemma4Model::small(name, floats, reads, file, err)` (:250-269): requires F32 of exactly `floats * 4`
    bytes, `cudaMalloc`s it, queues one `LoadItem`.
  - `bool Gemma4Model::mat(name, rows, K, reads, file, Mat& m, err, bool per_row = false, bool nvfp4 = false)`
    (:271-303): looks up `name + ".weight"`, requires type F8_E4M3 (44) of `rows * K` bytes or NVFP4_PLANES (45) of
    `nvfp4p::bytes(rows, K)`, 2-D shape with `shape[0] == K` (:277), allocates, queues, then loads `name + ".scale"`
    (1 float, or `rows` floats with `per_row`).
- Names (llama.cpp style), per layer `blk.<l>.` (`model.cpp:387-405`): `attn_q`, `attn_k`, `attn_v`, `attn_output`,
  `ffn_gate`, `ffn_up`, `ffn_down` (each `.weight` + `.scale`), `attn_norm.weight`, `attn_q_norm.weight`,
  `attn_k_norm.weight`, `post_attention_norm.weight`, `ffn_norm.weight`, `post_ffw_norm.weight`, `layer_scalar`. Global:
  `token_embd.weight` (:336), `output.weight` + `output.scale` (:350), `output_norm.weight` (:353).
- Converter side of the same names: `tools/convert/checkpoint_gemma4.py:116-152` (HF `self_attn.q_proj.weight` ->
  `blk.N.attn_q.weight`, `input_layernorm` -> `attn_norm`, `mlp.gate_proj` -> `ffn_gate`, ...). It imports
  `checkpoint_qwen35 as Q` for the shared FP8/NVFP4 rounding jobs (:45, :278-289).

### 4.3 Supported weight format per tensor role (gemma4 dense)
Type ids at `model.cpp:36-41`: F32 0, BF16 30, NVFP4 40, F8_E4M3 44, NVFP4_PLANES 45, MXFP8 46.

| Role | Format accepted | Where enforced |
| --- | --- | --- |
| Token embedding | BF16 only, `[n_vocab][n_embd]`; page-locked mapped host RAM, VRAM fallback | `model.cpp:335-349` (`core::alloc_mapped_or_vram`) |
| Head `output.weight` | F8_E4M3 rows + F32 scale **per row** | `model.cpp:350` (`mat(..., per_row = true)`), used at `session_forward.cpp:207-216` |
| Attention q/k/v/o | F8_E4M3 + one F32 scale per matrix. FP8 only: the decode call hard-codes `c.fmt = wg::Format::F8` (`session_forward.cpp:136`) and the prompt uses `fp8::` products | `model.cpp:393-395` |
| MLP gate/up/down | F8_E4M3 (inner width zero-padded to a multiple of 128) **or** NVFP4_PLANES (unpadded, widths multiples of 256). Decided once from the type of `blk.0.ffn_down.weight` | `model.cpp:351-352, 374-381, 396-398` |
| Norm weights, layer scalar | F32 | `model.cpp:401-405` |
| Rotary tables | computed on the host in double, uploaded | `model.cpp:360-373`, `attn.cu:217-230` |

For comparison, the shared dense stack's `dense::Linear` accepts Q8_0 (8), NVFP4_PLANES (45), F8_E4M3 (44); the head
alone may be F8 with row scales (`include/basalt/dense/model.hpp:41-51`, `src/models/qwen35/meta.hpp:15-30`).

Decode activation precision rule (CONTRIBUTING.md:34): "decode never runs 4-bit activations (W4A4)"; prefill may. gemma4
follows it: decode = bf16 activations on the window gemm; prompt = W8A8 (FP8) or W4A4 (NVFP4 MLP).

### 4.4 LoadPlan usage (`include/basalt/core/loader.hpp:50-114`)
```cpp
struct LoadItem { int file; uint64_t off, bytes; const uint8_t* from; int from_device; uint8_t* host; void* dev; int device;
                  Conv conv = Conv::Copy; uint64_t count = kOut; const char* part; };
class LoadPlan { int file(const std::string& path); int file_fd(int fd); void add(LoadItem item); void append(const LoadPlan&);
                 void after_reads(std::function<bool(std::string&)> step); ... };
```
gemma4's pattern (`model.cpp`): `fd_ = platform::open_fd_utf8(path)` (:327); `const int file = reads.file_fd(fd_)` (:329);
per tensor `cudaMalloc` (`device_buf`, :243-248) then
```cpp
core::LoadItem it; it.file = file; it.off = t->offset; it.bytes = t->bytes; it.dev = p; it.device = device_; reads.add(it);   // :261-267, :289-295
```
The embedding item sets `it.host` (mapped RAM) or `it.dev` via `alloc_mapped_or_vram` (:338-348). No `Conv` is used: the
pack stores device-ready bytes. One allocation per tensor matters because the dry run (`plan_memory`, :677-684) counts
`core::cuda_malloc_bytes(t.bytes)` per tensor "one allocation each", and adding-a-model.md:78-87 requires the plan and the
start to size memory through the same pure functions.

Sizing order in `plan()` (:485-540): weights first; then `one_conv = shared_bytes(...) + spare + kSessionOwn +
(session_bytes(...) - kSessionFixed)` must fit the free memory (:500-512, refusal text "lower --max-context or use --kv
fp8"); KV floor (`model::plan_kv_floor`, :513-517); expert tier last. `attach()` then makes sessions while
`pool_room() >= conv(ctx) + kSessionGraphs + kSessionOwn + floor_extra_` (:554-566), sets the pool budget
(`kv_pool_.pool.set_budget(budget)`, :573) and holds the floor (:574-581).

---------------------------------------------------------------------------------------------------------------------

## 5. KV cache: layout, formats, write/read, eviction, re-basing

### 5.1 `--kv` formats
`model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}}; }` (`adapter.cpp:78`); checked by
`model::check_kv(kv_formats(), o.kv, "basalt gemma4")` (:80). `kv_ = req.kv == "fp8" ? KvType::F8 : KvType::F16`
(`model.cpp:313`). `enum class KvType : int { F16 = 0, F8 = 1 };` (`kernels.hpp:48`). fp8 = unit-scale E4M3, no stored
scale (`store_cell`, `attn.cu:40-51`). The list is asserted by `tests/model/adapter_builtin_test.cpp:243`.

### 5.2 Layout
```cpp
struct SegKv {                    // include/basalt/models/gemma4/kernels.hpp:53-60
    void* k = nullptr; void* v = nullptr;
    int64_t cap = 0;              // position p lives in cell p % cap (ring); a full layer's cap is its context
    int64_t cs = 0, vcs = 0;      // bytes from one cell to the next (pooled, side by side); 0: [cap][n_kv][hd] alone
};
inline int64_t kv_elem(int64_t cs, int64_t cell, int n_kv, int h, int hd, int eb) {      // :66-68
    return cs ? cell * (cs / eb) + (int64_t) h * hd : (cell * n_kv + h) * hd; }
```
- One `SegKv` per layer per session (`caches_`, `session_internal.hpp:208`). Cell = `[n_kv][hd]` elements, K and V apart;
  cell bytes = `n_kv * hd * kv_elem_bytes(kv)` (`session_state.cpp:63-66`).
- Backed from the KV pool (`core::PooledKv`, `include/basalt/core/pooled_kv.hpp:65-117`), `Session::init`
  (`session.cpp:164-198`):
  - `pooled_.add_fixed(pool_fixed_bytes(...))` (:170): the session's logits `[kRows][n_vocab]` (+ drafter tap);
  - `pooled_.add_cells(full, m_.context(), full_at, err)` (:177): **all full layers' K and V side by side per
    position**, each at a 16-byte offset, stride `full_cs`;
  - `pooled_.add_cells(ring, ring_cap, ring_at, err)` (:178): the window layers' rings, `ring_cap = window + kChunk`
    (`model.cpp:74-75`).
  The address range of the whole context is reserved up front and mapped in allocation granules as the conversation
  grows (`core::ElasticArray`, `include/basalt/core/elastic_array.hpp:20-32`), so addresses and captured graphs stay valid.
- Derived number for the target (my arithmetic, not measured): Qwen3-8B fp16 cell = 8 x 128 x 2 B = 2,048 B per K or V,
  4,096 B per layer per position, x 36 layers = 147,456 B (144 KiB) per position: about 1.1 GiB at 8,192 positions,
  4.5 GiB at 32,768.

### 5.3 Writing a position
`attn_prep` -> `prep_kernel<D>` (`attn.cu:75-119`): one warp per (row, item), items = q heads, k heads, v heads;
`pos = p.pos[r]` (:84); cache of the row's segment `seg_kv(p.kv, r)` (:85); **`cell = pos % c.cap`** (:86); RMS norm
(:101-106), rotary for q and k (:107), `off = kv_elem(...) + lane * D` (:109), then `store_cell<D>(c.k | c.v,
p.kv_type, off, x)` (:114-118). Positions come from the device array staged in `Session::stage`
(`session_forward.cpp:20-34`), int32 per row. A write at an already written position simply overwrites the cell: that is
how a rewind works ("a later call starts at an earlier position, which drops those past it", adapter.hpp:135-136;
`hist_.resize(min(r.pos, hist_.size()))`, `session_decode.cpp:13`).

### 5.4 Reading
- Decode: `attn_decode` -> `attn_chunks` + merge (`attn.cu:250-257`). A row's keys are `[lo, pos]` with
  `lo = max(0, pos - window + 1)` for a window layer, 0 for a full layer (`split_of`, `attn_split.cuh:32-39`); they are
  split into at most 64 chunks by the row's own key count; each chunk is one block that streams 16-key tiles from the
  cache at `key % cache.cap` (`attn_mma.cu:200-221`), online softmax in fp32, then the chunks are merged
  (`attn.cu:124-153`). The launch grid is bounded by `a.max_keys` (window, or `full_keys_of(last)` = next power of two
  >= 1024, `session_forward.cpp:12-16, 159`), which is part of the graph key.
- Prompt: `attn_prompt` reads the same cache after `attn_prep` wrote the chunk's own keys.

### 5.5 Is there an API to DROP / evict a middle or oldest range, or to re-base positions?
**No.** What exists:

| API | What it does | Where |
| --- | --- | --- |
| `ModelSession::kv_back(int64_t positions)` | backs the first `positions` positions (prefix grow) | adapter.hpp:471; gemma4 `session_state.cpp:135-141` |
| `ModelSession::kv_trim(int64_t positions)` | "Gives the pool back the cells **past** `positions` (0: the conversation left the card)" - tail only | adapter.hpp:472-473; `session_state.cpp:144-154` |
| `ModelSession::trim_kv(int64_t keep)` | elastic KV (qwen4exp): trim down to at least `keep` positions - tail only | adapter.hpp:492-494 |
| `core::PooledKv::back(positions, ...)` / `trim(positions, ...)` | "The first `positions` positions of every cache backed" / "Every cache past `positions` given back" | `pooled_kv.hpp:81-85` |
| `core::ElasticArray::ensure(bytes, ...)` / `trim(bytes)` | "Backs at least the first `bytes` bytes" / "Gives back the whole allocations that lie past `bytes`" | `elastic_array.hpp:26-41` |
| rewind | a decode/prefill at an earlier `pos` overwrites from there | adapter.hpp:135-136 |
| `save_cells` / `restore_cells(kv, positions)` | prefix `[0, positions)` to and from host | adapter.hpp:386-410 |
| `kernels::compact_tree_kv(const KvCompactPlan&, int64_t pos0, TreePath path, void* stream)` | moves at most 32 accepted draft-tree cells `pos0 + path.idx[k] -> pos0 + k` inside one window (dense stack tree verify) - not a range eviction | `include/basalt/kernels/dense_ops.hpp:194-203` |

Every primitive is prefix-grow / tail-truncate. A repo-wide grep for context shift, rebase, drop/evict range,
position offset found nothing generic. The serving loop has no rollover either: the decode loop stops at the context
(`if (p + T > runtime_.o.max_context) break;`, `src/program/serve/decode_loop.hpp:68`), the session refuses
(`"gemma4: the window runs past the context"`, `session_decode.cpp:10`; `session_prompt.cpp:16`), a batch window refuses
(`batch_window.hpp:46-49`), and a prompt the pool cannot back ends with `ERR context_kv_room`
(`include/basalt/protocol.hpp:52-55`). Requests carry the whole token list and are prefix-matched against what a slot
holds (`src/program/serve/request_parse.cpp:207-245`, `request_restore.cpp:26-44`), so dropping the head of a
conversation changes every later position and, as the code stands, means reading the kept part again.

Two precedents that are relevant to a sliding-window stream:

1. **gemma4's ring layers are an implicit "evict oldest"**: `cell = pos % cap` (`attn.cu:86`, `attn_mma.cu:207, 219`),
   attention mask `(pos - window, pos]` (`attn_split.cuh:34`), ring capacity `window + kChunk` so a 2,048-row prompt chunk
   can write its keys before the window is read (`model.cpp:52`, `prompt.hpp:7-8`), pool range of `ring_cap` cells
   (`session.cpp:178`), checkpoint = the window's cells as two runs (`session_state.cpp:18-55`, refused when the session
   ran more than `kChunk` rows past the checkpoint, :20-21). If every layer of the new model is declared a "window"
   layer with a configurable window, KV memory is bounded and old positions fall out of attention with no new kernel.
   What that does not give:
   - positions stay absolute and still hit the engine's context checks listed above, `hist_` grows with every token
     (`session_decode.cpp:20`), and positions are int32 on the card;
   - the rotary `hi` table is sized by the context: `rope_hi_floats(hd, positions) = ((positions + 255) / 256) * hd`
     floats (`kernels.hpp:45`), built for `--max-context` (`model.cpp:361-366`). At hd 128 that is 2 MiB per million
     positions (my arithmetic), so a very large "virtual context" is cheap, but truly unbounded needs re-basing;
   - re-basing is not free: K is stored **already rotated** at its absolute position (`attn.cu:107` rotates before
     `store_cell`), so shifting positions by a constant means re-rotating every cached key (or storing K unrotated and
     rotating on read, which is what the `k_eq_v` path does at the cost of the DIRECT fp16 tile path,
     `attn_mma.cu:110, 223-262, 411`);
   - the mask is one contiguous range: keeping a pinned prefix (system prompt) plus a sliding recent window, i.e.
     dropping a **middle** range, is not expressible without a kernel change in `split_of` / the MMA key-range logic and a
     cache layout with a pinned region beside the ring.
2. **Decoupled rope position** in the shared dense stack: `int64_t rope_delta = 0; // rope position - cell index for the
   next text token` (`src/dense/internal.hpp:280`), saved in the checkpoint head (`src/dense/session_state.cpp:12, 59`),
   advanced by image grids (`src/dense/session_prompt.cpp:106`). It shows the engine tolerates cell index != rope
   position inside a model, but it is not a drop/shift API. (qwen4exp has a per-slot `set_rope_offset` for its drafter,
   `include/basalt/models/qwen4exp/decode/mtp.hpp:207-210`, model-specific.)

---------------------------------------------------------------------------------------------------------------------

## 6. How image embedding rows enter the prompt read

There are two layers: the shared engine (model-independent) and the model's `prefill_embeddings`.

### 6.1 Engine side: rows arrive as a file of precomputed embeddings
- Request `GENI ... <emb_path> <ids>`: `geni = runtime_.line.rfind("GENI ", 0) == 0`
  (`src/program/serve/request_parse.cpp:19`), path parsed at :200-205.
- `SessionRequest::prepare_image()` (`src/program/serve/session_request_read.cpp:38-103`): "Each run of pad tokens takes
  the next picture's rows from the request's embeddings file."
  - pad test: `id == runtime_.o.image_pad_id || (vpad >= 0 && id == vpad)` (:53) - only two pad ids exist (image, video);
    their defaults come from `TokenNames.image_pad` / `.video_pad` (`src/program/cli/startup.cpp:101-102`);
  - record header: 5 x int32 `{kEmbeddingsMagic, n_rows, nx, ny, width}` then `n_rows * width` float32 (:68-88);
    `constexpr int32_t kEmbeddingsMagic = 0x31455653;` (`src/program/serve/session_runtime.hpp:38`); `width` must equal
    `rt_.desc().n_embd` (:52, :69) else `"bad embeddings file"`;
  - the pad run length must equal `n_rows` exactly (:72-73) else `"the prompt and its images do not match"`; the prompt
    must end with text (:94);
  - alternative: an `SVM1\n` manifest of media-cache handles (:46-66; `docs/architecture/serving.md:73-88`).
  - each record becomes a `Block {at, rows, hash, n_rows, grid}` (`session_runtime.hpp:43-49`).
- The same record format is what the engine's own encoder writes: `ENC <image> <out>` -> `session().encode_image(...)`
  -> `write_record` (`src/program/serve/session_swap.cpp:220-224, 290-296`), bracketed by `images_begin(holds)` (:218)
  and `images_done()` (:313). So rows produced anywhere (in-engine encoder, the vision sidecar, or an external encoder)
  enter through the same file as long as their width is the model's `n_embd`.
- During the read (`SessionRequest::read_to`, `session_request_read.cpp:107-250`): at a block's position the engine calls
  `r = rt_.session().prefill_embeddings(b.rows->data(), b.n_rows, at, b.grid); at += b.n_rows;` (:235-238). If the
  session returns `prefill_mixed_images()` true, text and image blocks are instead coalesced into one
  `prefill_chunk` with `pr.images = spans.data(); pr.n_images = ...` (:167-232). gemma4 does not override it (false).
- The CLI path does the same: `sess.prefill_embeddings(images[i].rows.data(), images[i].n_rows, pos, images[i].grid)`
  (`src/program/generate/adapter.cpp:171`), rows from `sess->encode_image` (:237).

### 6.2 gemma4 side: where the rows replace token embeddings
- `model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid)`
  (`src/models/gemma4/session_prompt.cpp:83-109`): checks `n_rows <= kChunk` (:85) and the context (:86), `kv_back`
  (:87), `sh_->prompt.begin` (:91), then **`sh_->prompt.picture(rows, n_rows, pos, caches_, stream_)`** (:97); history
  gets `n_rows` copies of `g_.image_token` (:103).
- **The substitution itself**: `PromptPath::picture` (`src/models/gemma4/prompt.cpp:243-247`):
  ```cpp
  stage(nullptr, rows, pos0, st);                                                        // positions only, no tokens
  cudaMemcpyAsync(x_, emb, (size_t) rows * m_->geo().n_embd * sizeof(float), cudaMemcpyHostToDevice, st);
  layers(rows, pos0, true, caches, st);                                                  // span = true
  ```
  versus the text path `PromptPath::chunk` (:236-241): `embed_rows(m_->embedding(), io_, rows, g.n_embd,
  g.embed_scale, x_, st); layers(rows, pos0, false, caches, st);`. The rows are used "as they are (not scaled)"
  (`vision.hpp:6`). `span = true` only changes the window layers' mask (a picture attends to itself both ways,
  `attn_mma.cu:166-180`); full layers stay causal - a Qwen3 port passes `span = false` / drops the parameter.
- The encoder: `Session::encode_image` (`session_prompt.cpp:74-81`) -> `ImageEncoder::encode`
  (`vision_encoder.cpp:50-64`), which wraps shared `vision::CudaEncoder`; `grid` is left `{}` (:79). A model without an
  in-engine encoder keeps the default `encode_image` (NotImplemented "this model takes no images") and can still
  implement `prefill_embeddings`.
- Dense-stack equivalent for comparison: `src/dense/session_prompt.cpp:81-107` (uses the grid for M-RoPE positions).

---------------------------------------------------------------------------------------------------------------------

## 7. Registration checklist (what the tree actually has for gemma4 -> what `minicpmo` needs)

Build / registration
- [ ] `cmake/models.cmake:6`: add `minicpmo` to `BASALT_BUILTIN_MODELS`. This alone creates `BASALT_MODEL_MINICPMO`
      (:30-37), the `BASALT_BUILT_MODEL(minicpmo)` line in the generated `builtin_models.inc` (:41-45), the
      `-DBASALT_MODELS` choice, and the known/built names in the registry's error (:48-49).
- [ ] `src/models/builtin.cpp` needs no edit: it expands `builtin_models.inc` into a forward declaration and
      `model::register_adapter(arch::make_adapter())` (:10-20). The port must therefore define
      **`std::unique_ptr<model::ModelAdapter> basalt::models::minicpmo::make_adapter()`** (gemma4: `adapter.cpp:106`).
- [ ] `cmake/model_libs.cmake`: a new `if(BASALT_MODEL_MINICPMO)` block modelled on :271-298 with the library named
      exactly **`model_minicpmo`** (the composition root links `model_${_m}`, :627-631), its kernel library, include dirs
      (`${CMAKE_CURRENT_SOURCE_DIR}/src` PUBLIC, `${_gpu_include_directories}` PRIVATE), link line (gemma4's, :281-282:
      `model engine_session gemma4_kernels expert_tier tiers session_core kernels kernels_cpu window_gemm prefill_fp8
      prefill_fp4 prefill_mxfp8 core vision_cuda ${_gpu_runtime_target}`; a dense text port drops `expert_tier tiers
      kernels_cpu prefill_mxfp8` and `vision_cuda` if it has no in-engine encoder), and under `BUILD_TESTING` a
      `<arch>_kernels_parity` GPU test (`basalt_gpu_test`).
- [ ] `python3 tools/flags/gen.py` and commit its output: `include/basalt/model/flag_table.inc` carries a SHA of the
      model list and the configure stops otherwise (`cmake/flag_table.cmake:13-20`); `tools/flags/table.py:33-37` reads
      the list from `cmake/models.cmake`.

Flags (`data/flags.toml`)
- [ ] `kv.flag` `models = [...]` (line 64) + the `kv.doc` text/default (line 72), if the model takes `--kv`.
- [ ] `spec` (228), `suffix-draft` (225), `draft-log` (325): gemma4 is listed because of its drafter; leave `minicpmo` out
      unless it drafts. `max-running` (211) is an `except` list, so a new model takes it automatically.
- [ ] `tests/program/flag_table_test.py:35, 50` has gemma4 rows (optional to add for a new model).

Model registry
- [ ] `src/models/registry_table.cpp:18-31` (between `// registry:begin` and `// registry:end`), fields
      `{model name, general.architecture, gguf_kv key prefix, layers, width, routed experts (0 = key absent),
      community_kv, alt_arch}` (`include/basalt/program/model_registry.hpp:37-44`). gemma4's dense rows:
      `{"Gemma-4-31B", "gemma4", "gemma4", 60, 5376, 0, "", nullptr}`. For the target e.g.
      `{"MiniCPM-o-4.5", "minicpmo", "minicpmo", 36, 4096, 0, "", nullptr}`. The matcher reads
      `<prefix>.block_count`, `<prefix>.embedding_length`, `<prefix>.expert_count` from `meta.gguf_kv`
      (`src/program/model_registry.cpp:132-138`), so the pack must carry those keys and
      `general.architecture = "minicpmo"`. The line must satisfy the regex in `tools/test_model_registry.py:17`.
- [ ] `src/program/model_registry.cpp`: nothing for the quant (read from tensor types: F8_E4M3 -> "FP8",
      NVFP4_PLANES -> "NVFP4", :29-39, :101-114).
- [ ] `tests/program/model_registry_test.cpp:64-72`: one `Shape` per table entry, **in table order** (:76, :80).
- [ ] `tools/check_benchmarks.py:29-30` `MODELS` tuple (compared by `tools/test_model_registry.py:22-24`).
- [ ] `docs/models/models.json`: an entry with exactly the keys `id, name, type, maxContext, input, maxGpus,
      expertsInRam, pack, guide` (`tools/test_model_metadata.py:8, 17-30`); `type` "dense"; `input` may list `"audio"`;
      `guide` must be an existing file under `docs/models/`.

Tests that enumerate models
- [ ] `tests/model/adapter_builtin_test.cpp:89-93`: an `#ifdef BASALT_MODEL_MINICPMO expect("minicpmo", true); #else
      expect("minicpmo", false); #endif` block (the test asserts `adapter_names().size() == built`, :106).
- [ ] same file :235-245: a `kv_expect` row (`{"gemma4", {"fp16", "fp8"}, {}}`), and :306-309 the docs-name map if the
      `kv` docs row names the model.
- [ ] `tests/model/batch_rows_test.cpp:51-53` only if the port exposes a `window_rows` rule in a public header.
- [ ] `include/basalt/models/vram_reserve.hpp:44-47, 68-70` + `tests/models/vram_reserve_test.cpp:24` if the port uses a
      default `--vram-reserve-mib` (`program::resolve_vram_reserve(..., models::kGemma4Reserve.mib, 0)`, `model.cpp:490`).

Fixtures / data
- [ ] `data/bench/minicpmo/{conv,struct,prose,prefill}.ids` (one prompt of comma-separated ids per file,
      `tools/test_bench_fixtures.py`). Required here: the default fixtures in `data/bench/*.ids` hold ids up to 248,069,
      past a ~151k vocabulary, and `fixture_vocab_refusal` rejects them (`src/program/engine_session.cpp:320-325`); the
      bench picks `data/bench/<arch>` when that directory exists (`fixtures_for`, :312-318).
- [ ] `data/profiles/...`: not needed (routing profiles are MoE only; `shipped_profiles`, `adapter.cpp:35-38`).

Server / converter (outside `src/`)
- [ ] `serve/models/__init__.py:91-119` `dialect_for`: add the arch. If the chat format is ChatML-style Qwen, the
      existing branch at :113 (`serve/models/qwen.py`, 51 lines) can take it; a new `Dialect` subclass must also be
      added to `dialect_services()` in `serve/tests/test_reasoning_effort.py:126-134` (a test fails otherwise, :160-164).
- [ ] `tools/convert/convert.py:842-875`: dispatch on the checkpoint's `model_type` to a new
      `tools/convert/checkpoint_<arch>.py` (+ a test file); `tools/tokenizer.py:88-89` for the pre-tokenizer's Python twin.
- [ ] Docs: `docs/models/<name>.md` (required by models.json), `docs/model-file/<name>.md`, `docs/precision/<name>.md`,
      the columns in `docs/models/index.md:7-28`, `docs/building.md:98`, `docs/configuration/gpus.md:99`, `README.md`.

Rules that gate the above
- `tools/check_model_layering.sh`: shared code may not include `models/...` or `basalt/models/...` (rule 1); a model's
  files may include only `"models/<itself>/..."` (rule 2); `tools/check_model_layering.py` checks CMake targets and that
  shared code does not name a model. `include/basalt/model/adapter.hpp:4-5`: "models never include each other".
- CONTRIBUTING.md:28-29: every new or changed kernel needs a parity test (double-precision CPU reference, row
  independence checked) and a microbench line; :21 "Logic exists once. What two models need lives in shared code".

---------------------------------------------------------------------------------------------------------------------

## 8. Recommendation: (a) copy gemma4 and strip, or (b) generalise the shared dense stack?

### 8.1 Can the shared dense stack run an attention-only model?
Structurally yes for "no GDN layers", no for "plain Qwen3 attention":

- GDN is optional in the code. `enum class Mixer { Gdn, Attention };` per layer (`include/basalt/dense/model.hpp:39,
  111`); every GDN use is guarded: `if (m.n_gdn == 0 || n <= 0) return;` (`src/dense/forward.cpp:9`), the layer walk
  dispatches per layer (`forward.cpp:46-52`), sizing uses `g.gdn_layers() ? ... : 0` (`src/dense/model.cpp:121, 155,
  171, 404, 725`), state reset `if (m_.n_gdn && ...)` (`src/dense/session_decode.cpp:456-457`), checkpoints
  (`src/dense/session_state.cpp:19`). `Geometry::check()` only checks GDN geometry `if (gdn_layers() > 0)`
  (`model.cpp:75-78`). No shipped model has zero GDN layers, so that configuration is untested (the qwen35 adapter
  itself requires `ssm.*` and `full_attention_interval` keys, `src/models/qwen35/meta.hpp:57-60`).
- The attention mixer is hard-wired to Qwen3.5's **gated attention at head width 256**:
  - `if (head_dim != 256) return "attention heads must be 256 wide";` (`src/dense/model.cpp:69`);
  - the q projection yields `[query | gate]` per head (`dense/model.hpp:61`; `2 * AQ` rows, `model.cpp:115`) and the
    sigmoid gate is always applied: `kernels::attn_gate(b.ao, b.qfull, b.ag, T, g.n_head, s)`
    (`src/dense/forward_ops.hpp:245-258`, also :577-584, :611); `attn_gate` is "(hd = 256)" (`dense_ops.hpp:103-104`);
  - every call passes the constants `256, true` (hd, gated): `forward_ops.hpp:308, 597, 607`;
  - shared kernels: `constexpr int HD = 256;` and `kScaleLog2 = 0.0625f * 1.4426950408889634f; // 1/sqrt(256) * log2(e)`
    (`src/kernels/cuda/gqa_common.cuh:18-19`); `gqa_decode_attn`, `gqa_decode_attn_segs_dev`, `gqa_prompt_attn(_bf16)` are
    "head width 256" (`include/basalt/kernels/gqa_attn.hpp:1-5`); the batch-window prepare
    `attn_qk_prepare_segs_dev` and the prompt prepare `attn_qk_prepare_bf16` are documented "(gated, hd 256)"
    (`dense_ops.hpp:79, 99`);
  - the quantized KV formats assume 256-wide cells (int8 scales "one per 64 values", "256-point Hadamard transform",
    `gqa_attn.hpp:30-34, 163-164`).
  - Only two pieces already take 128 / ungated: `attn_qk_prepare(..., int hd = 256, bool gated = true, ...)` "hd 128 or
    256" (`dense_ops.hpp:74-78`) and the block drafter's `gqa_window_attn` "head width 128 or 256"
    (`gqa_attn.hpp:114-120`; `src/kernels/cuda/gqa_attn.cu:154, 175`), a small-T sliding-window kernel, not the main path.
- What a qwen35-style port looks like when the stack does fit: 3 source files, `src/models/qwen35/adapter.cpp` (103),
  `loaded.cpp` (839), `memory_plan.cpp` (182) plus `meta.hpp` (123), filling `dense::Geometry` / `dense::Weights` /
  `dense::Options` and calling `dense::make_model`, `dense::make_session`, `dense::size_kv_pool`
  (`dense/model.hpp:177-186`). `qwen35moe` is a second arch id registered from the same library
  (`adapter.cpp:99-103`, `cmake/model_libs.cmake:617-621`).

### 8.2 Recommendation: (a), a new `src/models/minicpmo` built from gemma4's skeleton, using shared kernels for everything except attention
Reasons from the code:

1. **Smaller surface, already almost model-free.** With `wg::gemm` (Store/Add/SwiGLU), `wg::norm_pack`,
   `kernels::swiglu_bf16/swiglu_scaled`, `prefill::fp8::*`, `prefill::fp4_dense::*`, `kernels::iq_embed_rows`,
   `kernels::rms_norm_rows`, `kernels::sample_tokens`, `core::HeadDraws`, `core::PooledKv`, `model::BatchSession`
   (section 3.4), the Qwen3 layer needs none of gemma's glue kernels. gemma4's dense path is ~6.3k lines of which
   roughly half is MoE / drafter / vision / k_eq_v that gets deleted (`experts.*` 411, `kernels_parity_experts.cpp` 294,
   vision 400, drafter code in `session*.cpp` / `model.cpp`, MoE branches in `prompt.cpp` / `model.cpp`). My estimate of
   what remains to write/adapt: ~2.5-3k lines C++/CUDA plus a converter and the registration edits. (Estimate only.)
2. **(b) touches a shipped model's hot path.** Generalising the dense stack means new head-width-128, ungated variants of
   the decode, batch-segment and prompt attention (`gqa_decode_mma.cuh` 649 lines, `gqa_prompt_f16.cuh` 168,
   `gqa_prompt_i8.cuh` 716, `dense_ops_attn_prep*.cuh` 349) and branches through `src/dense` (6,605 lines: window,
   batch, chunk, draft, split stages, sizing), while proving qwen35 / qwen35moe stay bitwise identical
   (CONTRIBUTING.md:20 "a change for one model leaves the others' output and speed as they were"; :31 greedy
   identity). Much larger blast radius for the same result.
3. **gemma4's cache design is the one the stream use case wants.** Its ring (`pos % cap`, window mask, pooled ring
   range, ring checkpoints) is a working "oldest positions fall out" mechanism inside the template itself (section
   5.5); the dense stack's main caches are contiguous full caches (only its block drafter has a window ring).
   (`data/flags.toml:72` says inkling2 also keeps sliding-window rings; I did not read that port.)
4. **Row-independence and batching already proven for this kernel family** (`gemma4_kernels_parity`: batch window
   bitwise equal to solo, prompt split anywhere bitwise equal), and the port inherits the `BatchSession` driver, KV pool
   and prompt-beside-decode pacing unchanged.

What (b) would buy and (a) does not: int8 / nvfp4 / k8v5 KV formats, the multi-GPU layer split and prompt split, tree
verify and the block drafter, a 32-row window with 128-row batch windows, video and M-RoPE. If any of those is a hard
requirement, the calculus changes.

Caveat on "copy": copying `attn.cu` / `attn_mma.cu` into a second model duplicates ~760 lines of kernel, against
CONTRIBUTING.md:21 ("Logic exists once"). The layering script would not catch a direct include of
`basalt/models/gemma4/kernels.hpp` from another model (rule 2 only matches `"models/`), but adapter.hpp:4-5 forbids it in
words. The clean form is: move gemma4's attention kernels to shared code (`src/kernels/cuda`, `include/basalt/kernels`)
with the head-128 instantiation, a V-norm switch and a scale, keep gemma4 bit-identical, and let both models use them.
For a private fork, a straight copy is the least work.

### 8.3 Top risks
1. **head_dim 128 in the tensor-core attention** (`attn_mma_kernel`): new template instantiations for prompt and decode,
   the tile/slice/row-group choices (`RG`, `NS`), shared-memory sizing and the `prep_kernel<4>` warp layout are untested;
   needs a new parity test and microbench (CONTRIBUTING.md:28-29). This is the one piece of real kernel work.
2. **Numerics that differ silently**: V must not be normalised (gemma normalises it, `attn.cu:104-106`); the attention
   scale must be applied exactly once; q/k norm weights must exist in the checkpoint (if the real checkpoint has no
   q_norm/k_norm, `attn_prep` needs a no-norm path too); embedding scale 1.0; no softcap; the pre-norm/residual order.
   All of these produce plausible-looking text when wrong: gate on a BF16 reference (`basalt-bench --quality`,
   docs/precision/quality-suite.md).
3. **`--kv fp8`** as gemma defines it (unit-scale E4M3) is not justified for un-normed V: ship fp16 first.
4. **Never-ending stream**: no engine-level context shift, eviction or re-base exists (section 5.5). The ring gives
   bounded memory, but the context checks in the session, batch window and decode loop, the int32 positions, the growing
   `hist_`, the context-sized rotary table, already-rotated cached keys, and the request model (whole token list,
   prefix-matched) all have to be addressed; a pinned system prompt plus a sliding window needs kernel work.
5. **Memory accounting parity**: the start and `--gpu-plan` must size memory through the same pure functions
   (adding-a-model.md:78-87); gemma4 does it with `lay_shared`/`lay_own`/`attach_bytes`/`PromptPath::bytes`. Stripping
   code without keeping both sides in step gives wrong refusals or OOM at attach.
6. **Row independence**: any new op in the layer (SwiGLU glue, residual add) must keep "a row's bits do not depend on
   the other rows", or `--diag-batch-check` and `tools/batch_identity.py` fail (docs/architecture/batching.md:154-172).
   `swiglu_*` and the `Add` epilogue are elementwise / per-row, so this should hold, but it must be run.
7. **Tokenizer / chat / multimodal tokens**: the engine recognises exactly two pad ids (image, video;
   `session_request_read.cpp:53`); an omni model with audio rows needs to map onto those or extend the engine. Token
   names, tool-call form and the dialect must match the real checkpoint (not verifiable from this repo).
8. **Build-time rule**: "no slow TU" (CONTRIBUTING.md:24): each extra template instantiation in `attn_mma.cu` adds nvcc
   time; a third head width may warrant its own `.cu`.

---------------------------------------------------------------------------------------------------------------------

## 9. Not determined / caveats

- Nothing was built or executed. In particular the claim that `Cfg<128, ...>` / `prep_kernel<4>` instantiate and are
  correct is from reading the templates only.
- The real MiniCPM-o 4.5 checkpoint is not in the repo. Unknown from here: its `config.json` `model_type`, tensor name
  prefix, exact vocab size, `tie_word_embeddings`, `rope_theta`, whether the attention has `q_norm`/`k_norm` weights
  (upstream Qwen3 does, to my knowledge - outside knowledge, verify against the checkpoint), special-token texts
  (image/audio pads), and the tool-call format (the shared `qwen_tool_form()` is the `<function=...>` form of the
  Qwen3.5 family, `qwen_forms.hpp:18-34`, which may not be what this model emits).
- Whether the existing Qwen dialect (`serve/models/qwen.py`) renders this model's template correctly: not checked.
- The server-side (Python) production of embeddings files for a model with no in-engine encoder (the vision sidecar
  protocol in `serve/`) was not traced; only the engine's consumption of the file was.
- I did not trace every serve-loop position/context check; the ones cited in 5.5 are the ones I found, there may be more.
- `wg::Epilogue::Add` in F8 format: the epilogue code is format-independent in `window_gemm.cuh:437` /
  `window_gemm_sliced.cuh:163` and inkling2 uses `Add`, but I did not confirm an existing F8 + Add caller.
- Performance: no estimate of decode/prefill speed for head width 128 was possible.
- Line/size estimates for the new port (2.5-3k lines) and the memory figures in 5.2 are my arithmetic, not measurements.
- `BASALT_BUILTIN_MODELS` lists `qwen35moe` but there is no `src/models/qwen35moe/`: it is an INTERFACE library over
  `model_qwen35` (`cmake/model_libs.cmake:617-621`) - confirmed, not a gap.
