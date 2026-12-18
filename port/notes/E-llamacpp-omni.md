# E — llama.cpp-omni (tc-mb/llama.cpp-omni) code study

Source root (read-only): `/private/tmp/claude-501/s/245218699731/scratchpad/llamacpp-omni-ref`
Commit studied: `76819dd4b11132bc73cb0a5c0855571a6ea3999f` (2026-12-08, "App/ios npu (#186)"), default branch.
All `path:line` references below are relative to that root. Blobs > 1 MB were not fetched (no GGUFs, so
tokenizer contents and tensor shapes could not be inspected directly).

Conventions used in these notes:
- **[code]** = read directly in the source at the cited line.
- **[doc]** = stated in README / docs / comments, not verified by execution.
- **[obs]** = my own reading/inference of the code (possible bug or quirk); not stated by the repo and not
  verified at runtime. Treat as a lead to check, not a fact.

Note: the repo's README says the companion demo builds from branch `feat/web-demo` (README.md:388, 441).
I only had the default branch, so anything specific to that branch is undetermined.

---

## 0. One-paragraph overview

`tools/omni/` is a single static library `omni` (ggml/llama.cpp based) that splits MiniCPM-o 4.5 into five
GGUF modules: LLM (Qwen3, 36 layers, hidden 4096), VPM (SigLIP ViT + Resampler), APM (Whisper encoder +
projector), TTS (20-layer LLaMA-arch 768-d AR model + extra heads), and Token2Wav (Conformer upsample encoder
+ DiT conditional flow matching + HiFT/HiFi-GAN vocoder). The duplex loop is: once per second the client
calls *prefill* (1 s audio + optional 1 frame) then *decode*; an encoder thread runs VPM ‖ APM, an LLM thread
writes one fused embedding block into the KV cache, samples `<|listen|>` or `<|speak|>` + text, and pushes
(token id, last hidden state) pairs to a TTS thread which emits 26 audio tokens per chunk to a Token2Wav
thread that produces ~1 s of 24 kHz PCM per 25 tokens.

Architecture dump of the PyTorch model is checked in at `tools/omni/convert/model.txt` (191 lines) — very
useful for cross-checking shapes:
- LLM `Qwen3ForCausalLM`: embed 151748×4096, 36 layers, q_proj 4096→4096, k/v_proj 4096→1024, q_norm/k_norm
  RMSNorm(128), MLP 4096→12288 SiLU (model.txt:2-28).
- VPM `SiglipVisionTransformer`: Conv2d(3,1152,k=14,s=14), pos-emb 4900×1152 (70×70), **26** layers listed
  `(0-25)`, MLP 1152→4304 GELU-tanh, post_layernorm (model.txt:29-52).
- APM `MiniCPMWhisperEncoder`: conv1 80→1024 k3 s1 p1, conv2 1024→1024 k3 s2 p1, pos-emb 1500×1024,
  24 layers (k_proj has no bias), layer_norm eps 1e-5 (model.txt:53-71).
- TTS `MiniCPMTTS`: emb_text 152064×768, LlamaModel 20 layers 768-d MLP 3072 (embed_tokens 32000×768 unused),
  projector_spk and projector_semantic (4096→768→768, ReLU), emb_code[0] 6562×768, head_code[0] weight-normed
  768→6562 no bias (model.txt:72-116).
- Resampler: kv_proj 1152→4096 (no bias), MultiheadAttention 4096, ln_q/ln_kv/ln_post (model.txt:117-124).
- audio_avg_pooler AvgPool1d(k=5,s=5); audio_projection_layer 1024→4096→4096 ReLU (model.txt:125-130).

---

## 1. File map (line counts via `wc -l`)

### Omni core library — `tools/omni/`
| File | Lines | Role |
|---|---:|---|
| `omni.cpp` | 11749 | Everything runtime: init, prompts, KV sliding, LLM eval/sampling, TTS weights + sampling, TTS threads (simplex/duplex), T2W threads (C++/Python), duplex pipeline, `stream_prefill`/`stream_decode`, high-level duplex session API |
| `omni.h` | 647 | `omni_context` struct (all state), public API, `SlidingWindowConfig`, `UnitEntry`, duplex session structs |
| `omni-impl.h` | 224 | GGUF key/tensor-name macros (clip-style), logging macros, model-type enum |
| `audition.cpp` / `audition.h` | 2125 / 182 | Audio encoder (APM): Whisper encoder graph with streaming KV cache, projector, avg-pool, mel front-end (from mtmd-audio), miniaudio decode |
| `vision.cpp` / `vision.h` | 3051 / 123 | Vision encoder (VPM): preprocessing/slicing (llava-uhd style), SigLIP ViT, Resampler, pos tables, CoreML and TensorRT dispatch; also an o-4.6 ViT-merger graph |
| `tts-condition-graph.cpp` / `.h` | 288 / 46 | Fused ggml graph for `emb_text(ids) + L2norm(projector_semantic(hidden))` (used by the simplex TTS thread only, omni.cpp:7346-7352) |
| `omni-cli.cpp` | 503 | `llama-omni-cli` (simplex test driver, vision bench) |
| `CMakeLists.txt` | 340 | `omni` lib + CLI/tests + TRT/CoreML options + voxcpm2 libs |

### Token2Wav — `tools/omni/token2wav/`
| File | Lines | Role |
|---|---:|---|
| `token2wav-impl.cpp` | 10063 | Flow (upsample Conformer encoder V2, DiT CFM estimator, CFG, cosine t-span), HiFT vocoder (f0 predictor, NSF source, STFT/ISTFT), GGUF loaders, prompt cache, CoreML DiT path, `Token2Mel`, `Token2Wav` |
| `token2wav-impl.h` | 2347 | All class declarations and constants |
| `token2wav.cpp` / `token2wav.h` | 195 / 4 | `Token2WavSession` convenience API (init + `feed_window`/`feed_tokens`) |
| `token2wav-profile.h` | 312 | Env-controlled timing (`OMNI_T2W_PROFILE`) |
| `token2wav-example.cpp` | 260 | Stand-alone example executable `token2wav-example` |
| `readme.txt` | 42 | Interface notes (Chinese) |

### Accelerators / alternates
| File | Lines | Role |
|---|---:|---|
| `trt/omni_trt.cpp` / `.h` | 265 / 96 | TensorRT wrapper for ViT+Resampler engine (dynamic patch count) |
| `trt/trt_vocoder.cpp` / `.h` | 331 / 65 | TensorRT HiFi-GAN vocoder |
| `coreml/*` | 80+154+98+478+18+155 | CoreML/ANE vision and T2W-DiT (Apple only) |
| `pyt2w/token2wav_service.py` | 407 | Python `stepaudio2` Token2wav as a stdin/stdout JSON sidecar (alternative to C++ T2W) |
| `pyt2w/test_service.py`, `requirements.txt` | 149 / 37 | test + pinned deps (`stepaudio2-minicpmo==0.1.1`, torch 2.3.1 …) |
| `voxcpm2/*` | ~7.9k | Unrelated stand-alone VoxCPM/VoxCPM2 TTS (`voxcpm2-cli`, `llama-tts-server`); not part of MiniCPM-o duplex |

### Conversion — `tools/omni/convert/`
| File | Lines | Role |
|---|---:|---|
| `surgery.py` | 333 | Splits HF `model.safetensors` into llm/, tts/, vpm/, apm/ |
| `convert_vpm.py` | 902 | SigLIP + resampler → vision GGUF (clip-style names) |
| `convert_apm.py` | 132 | Whisper encoder + audio projector → audio GGUF (whisper.cpp-style names, mel filters in metadata) |
| `convert_tts.py` | 210 | Hand-rolled TTS GGUF writer (arch `minicpmtts`, `tts.*` names) — **does not match what the C++ loads**, see §8 |
| `convert_projector.py` | 185 | `tts.projector_semantic.*` → `projector.gguf` (`linear1/2.weight/bias`, F32) |
| `convert.sh`, `run_convert.sh` | 73 / 109 | Orchestration |
| `model.txt`, `tts.txt` | 191 / 49 | PyTorch module dumps |
| `trt/convert_vpm_trt.py` | 420 | vision GGUF → PyTorch → ONNX → TensorRT `.plan` |
| `trt/export_hifigan.py` | 218 | `hifigan2.gguf` → ONNX (dual input mel + source_stft) |

### Tests / perf
`test/test-duplex.cpp` (483, duplex driver using the session API), `test/single_test_audio.cpp` (304),
`test/single_test_omni.cpp` (353), `test/dump_vision_emb.cpp` (52, **stand-alone image → embedding dumper**),
`test/trt/*` (127+101+220), `perf/perf-duplex.cpp` (545), `perf/analyze_perf.py` (389),
`perf/DUPLEX_PROFILING.md` (84), `assets/test_case/*` (1 s wav + jpg pairs).

### Server — `tools/server/`
| File | Lines | Role |
|---|---:|---|
| `server-omni.cpp` | 453 | **The built `llama-omni-server`** (CMakeLists.txt:38-48): HTTP `/v1/stream/*` + WebSocket `/backend` |
| `ws_handler.cpp` / `.h` | 1278 / 53 | WS backend protocol (`session.init`, `input.append`), base64 → temp files → `stream_prefill/decode` |
| `protocol.cpp` / `.h` | 530 / 165 | JSON event builders/parsers, base64 PCM helpers |
| `session.cpp` / `.h` | 159 / 69 | Single-active-session manager |
| `server.cpp` | 6860 | **Legacy** server with fuller omni handlers (`/v1/stream/break`, `/reset`, rich `update_session_config`). Not referenced by `tools/server/CMakeLists.txt` at this commit, i.e. not compiled here |
| `server-voxcpm2.cpp` | 626 | `llama-tts-server` (VoxCPM2) |

Top-level docs: `README.md` (740; omni architecture 19-60, perf 64-104, TRT 233-350, HTTP API 567-727),
`docs/contributing/roadmap/tasks.toml` (known work items).

---

## 2. Duplex runtime loop

### 2.1 Session start (index 0)
`stream_prefill(ctx, voice_wav, "", index=0)` — omni.cpp:10416-10551:
1. `eval_string("<|im_start|>system\nStreaming Duplex Conversation! You are a helpful assistant.\n<|audio_start|>")`
   (prompt strings set at omni.cpp:4061-4069; identical for audio and omni duplex).
2. Reference audio → APM → `prefill_with_emb` of its rows (10 rows per second of audio) — omni.cpp:10439-10443.
   If no voice file is passed, the non-duplex branch is taken and a default
   `tools/omni/assets/default_ref_audio/default_ref_audio.wav` (relative to CWD!) is used — omni.cpp:10450-10487.
3. `eval_string("<|audio_end|><|im_end|>\n")` — omni.cpp:10448.
4. `n_keep = n_past` — omni.cpp:10494 ("never deleted by sliding window").
5. Duplex only: `eval_prefix()` appends `"<|im_start|>user\n"` — omni.cpp:10498-10500, 4932-4936.
   **[obs]** comments at omni.cpp:4063 and 5022-5023 say duplex does *not* need `<|im_start|>user\n`, but the
   code adds it. So in C++ the entire duplex stream (user units *and* model speech) lives inside one open
   `user` turn; there is never an `<|im_start|>assistant`. Verify against the Python reference.
6. `sliding_window_register_system_prompt` → `system_preserve_length = n_past` (includes step 5) — omni.cpp:10511.
7. Threads start: duplex encoder + LLM threads (`duplex_start_threads`, omni.cpp:10518-10521, 9329-9354),
   TTS thread `tts_thread_func_duplex` (10534-10536), T2W thread (10544-10548).

### 2.2 Threads (duplex)
ASCII diagram in omni.cpp:9294-9308.
- **encoder thread** (omni.cpp:9398-9506): pops `{aud_fname, img_fname, index, max_slice_nums}`; runs VPM in
  this thread and APM via `std::async` in parallel (9469-9473); pushes a `DuplexPrefillPacket`
  `{vision_embed[chunks][64*4096], audio_embed[10*4096]}` to `prefill_queue` (cap 32).
- **LLM thread** (omni.cpp:10144-10238): strict 1:1 pairing — waits for a decode request, consumes **at most
  one** prefill packet, writes it to KV, then decodes. Sole owner of `ctx_llama` (no mutex).
- `duplex_prefill` (10244-10278) is non-blocking (queue push); `duplex_decode` (10280-10314) blocks until the
  LLM thread finishes that unit.
- High-level wrapper `omni_duplex_session_begin/push_frame/wait_next_frame/session_end`
  (omni.cpp:11421-11695; declared omni.h:535-610) hides the two-call rhythm behind two worker threads.

### 2.3 Per one-second unit — exact order
**A. Encode** (encoder thread): image → `omni_image_embed_make_chunks_with_filename` (file path → stb decode →
slices → 64 rows each); audio → `omni_audio_embed_make_with_filename` (file → miniaudio → mel → 10 rows).

**B. Prefill** — `duplex_do_prefill_one_fused` (omni.cpp:9671-9755); fallback `duplex_do_prefill_one`
(9757-9832) is the same sequence in 5-7 separate decodes. The fused path looks up the text-token embeddings
by dequantizing rows of `token_embd.weight` straight from the LLM GGUF (`duplex_init_emb_cache`,
9544-9641; fixed strings at 9588-9593) and issues **one** `llama_decode` with an embedding batch.

Sequence appended to the LLM context (omni.cpp:9695-9727, format comment at 9782):
```
with image :  <unit><image> [64 vision rows] </image>
              ( <slice> [64 rows] </slice> )*  "\n"      <- slices and "\n" only when >1 chunk
              [10 audio rows]                             <- NO <|audio_start|>/<|audio_end|> in duplex
audio only :  <unit> [10 audio rows]
```
Comment at omni.cpp:9735 gives the count: "77 tokens" for omni without slices = `<unit>`(1) + `<image>`(1) +
64 + `</image>`(1) + 10. No `</unit>` is written at prefill time. The batch has no explicit `logits` array,
so llama.cpp outputs logits for the last row only (the last audio row) — `prefill_with_emb`, omni.cpp:369-394.

**C. Forced listen** for the first `force_listen_count` (default 3, omni.h:323) units of a session
(omni.cpp:9884-9911): no sampling; `<|listen|>` then `</unit>` are evaluated as tokens and `__IS_LISTEN__` is
emitted. Counter reset on `update_session_config`/session reset.

**D. Decision + generation** — `duplex_do_decode` (omni.cpp:9841-10124), sampler in
`sample_with_hidden_and_token` (omni.cpp:1325-1390):
- Logits used: full-vocabulary logits at the last position (`llama_get_logits_ith(ctx, -1)`), i.e. after the
  last audio row for the first token.
- Adjustments before sampling (duplex only):
  1. `logits[<|listen|>] += (listen_prob_scale − 1.0) × 2.0` (omni.cpp:1339-1340; default scale 1.0 → no bias;
     configurable via WS `config.listen_prob_scale`, ws_handler.cpp:240-242).
  2. `logits[<|tts_pad|>] = −inf` (omni.cpp:1348-1350).
  3. `<|turn_eos|>` logit divided (if >0) or multiplied (if ≤0) by `length_penalty` when ≠ 1 (1353-1360).
- Then the ordinary `common_sampler` chain samples the token (omni.cpp:1379). **There is no threshold, no
  argmax, and no restriction of the first token to {listen, speak}**: listen-vs-speak is simply whichever of
  the two the sampler draws. Sampler params come from `common_params.sampling` at `omni_init`
  (omni.cpp:4127): llama.cpp defaults temp 0.8 / top_k 40 / top_p 0.95 / min_p 0.05 (common/common.h:213-228);
  README suggests `--temp 0.7 --repeat-penalty 1.05` (README.md:579-587); test-duplex fixes seed 42
  (test/test-duplex.cpp:445-452).
- The sampled token is immediately evaluated with embeddings enabled (`eval_id_with_hidden`,
  omni.cpp:1388, 1203-1265) and the **final-norm hidden state at that token's own input position** is
  captured (`llama_get_embeddings`; `res->t_embd` is `result_norm`, src/models/qwen3.cpp:148-149).
- Loop structure (omni.cpp:9924-10079): outer loop over groups of `step_size = 10` *valid TTS tokens*
  (9915, 9937); a token is "valid" if `is_valid_tts_token` — not in the special list and id < 150000
  (omni.cpp:5175-5216). Only valid tokens (+ their hidden states) are forwarded to TTS.
- Token handling (9968-10005; classification helpers 218-276):
  - `<|listen|>` → `llm_finish`, `ended_with_listen = true`, emit `__IS_LISTEN__`. If the previous unit was
    a speak unit (`slide_last_was_listen == false`) it also sets `is_end_of_turn` so TTS flushes (9977-9982).
  - `<|chunk_eos|>` / `<|chunk_tts_eos|>` → `llm_finish` (end of this unit's generation).
  - `<|turn_eos|>` / `<|tts_eos|>` / EOS → **does not stop**; sets `is_end_of_turn` and
    `current_turn_ended`, generation continues until `<|chunk_eos|>` or `<|listen|>` (9970-9976;
    rationale at 11024-11037).
  - `<|speak|>` is just a normal sampled token: filtered from text and from TTS, generation continues.
- **Per-unit budget**: `max_new_speak_tokens_per_chunk = 26` valid tokens (omni.h:313; counts only valid TTS
  tokens, 9957-9960). On reaching it, `<|chunk_eos|>` is **force-fed** as a token (10011-10018). Upper bound
  on total tokens is `n_predict` (or `n_ctx`) (9914).
- `</unit>` is evaluated after the generation group (omni.cpp:10021-10024).
  **[obs]** that statement sits inside the outer per-10-token loop, so a unit that produces more than 10
  valid tokens gets a `</unit>` after tokens 10 and 20 as well as at the end, and sampling continues from
  the logits after `</unit>`. Short chunks (README's "3 tokens ~115 ms") never hit this. The legacy path has
  the same structure (omni.cpp:11130-11137). Check against Python before copying.
- After the loop: text pieces go to `text_queue` (10045-10050); an `LLMOut{text, token_ids, hidden_states,
  llm_finish, is_end_of_turn}` goes to the TTS queue (10053-10076); `__END_OF_TURN__` is pushed when the unit
  did not end with listen (10082-10090).

Resulting context per unit (assuming each marker is a single token — could not verify without the tokenizer):
```
listen unit : <unit>[<image>64</image>]10  <|listen|> </unit>                     (79 omni / 13 audio-only)
speak unit  : <unit>[<image>64</image>]10  <|speak|> t1..tk [<|turn_eos|>] <|chunk_eos|> </unit>
forced cap  : ... t1..t26 <|chunk_eos|>(forced) </unit>
```

**E. Bookkeeping** (omni.cpp:10092-10115): register a "response" unit of length `n_past − decode_start`
(if sliding mode ≠ off); if the unit ended with listen, push a round boundary and `current_turn_id++`
(so every idle listening second is its own round/turn).

### 2.4 What ends a speaking turn
- Model emits `<|turn_eos|>` (then `<|chunk_eos|>`): `is_end_of_turn` → TTS appends `text_eos` embedding and
  T2W gets `is_final` → flush + reset (omni.cpp:5750-5761, 5959, 9099-9109, 9222-9245).
- Model emits `<|listen|>` right after speaking (same flush path, 9977-9982).
- External interrupt: `break_event` (legacy `/v1/stream/break`, server.cpp:5952-6002; WS close). LLM loop
  exits (9925-9928), LLM thread drops queued prefill/decode (10162-10184), TTS clears queue + KV
  (6295-6324), T2W clears queue and resets buffer (8959-8984).
- Nothing forces the model to keep speaking: `tts_bos_token_id` and `current_turn_ended` are tracked
  (omni.cpp:4609-4613, 9974) but never used to force a token in the duplex path.

### 2.5 Special tokens
Looked up by string at init (omni.cpp:4580-4619): `<|speak|>`, `<|listen|>`, `<|chunk_eos|>`,
`<|chunk_tts_eos|>`, `<|turn_eos|>`, `<|tts_eos|>`, `<|tts_bos|>`, `</unit>`, `<|tts_pad|>`, EOS.
Hard-coded ids that do appear (omni.cpp:5175-5185): 151667 `<think>`, 151668 `</think>`, 151704 `<|tts_eos|>`,
151705 `<|listen|>`, 151706 `<|speak|>`, 151717 `<|turn_eos|>`, 151718 `<|chunk_eos|>`, 151721
`<|chunk_tts_eos|>`, 271 (newline-ish, filtered from TTS). TTS-side constants: `audio_bos_token_id = 151687`,
`text_eos_token_id = 151692`, `num_audio_tokens = 6562` (audio EOS = relative index 6561)
(omni.cpp:5712-5713, 5749, 6275-6278). The id block in the header comment at omni.cpp:211-216 (128260…)
is stale. Ids of `<unit>`, `</unit>`, `<image>`, `<slice>`, `<|tts_pad|>` are **not** in the source.

---

## 3. KV-cache sliding window / pruning

There are **two independent mechanisms**. Both physically remove a range and then shift the remaining
positions left (`llama_memory_seq_rm` followed by `llama_memory_seq_add(…, −n)`), decrementing `n_past`.
Neither keeps original positions.

### 3.1 Legacy `kv_cache_slide_window` (always active) — omni.cpp:968-1162
Called at the top of every `eval_tokens` / `prefill_with_emb` (omni.cpp:370, 404, 1166, 1210).
Duplex branch (972-1081):
- **Trigger**: `n_past + chunk_size >= max(n_keep, n_ctx − 2048)` (973-977). With `n_ctx = 8192` that is 6144
  tokens; with the CLI default 4096 it is 2048 (≈ 25 s of omni units at 79 tokens/s).
- **Deferral**: skipped while `text_streaming` (generating), `!speek_done` (TTS busy) or mid-speak
  (`!slide_last_was_listen`), unless `n_past + chunk >= n_ctx − 512` → forced (979-991).
- **Range removed**: `[n_keep, keep_from)`, where `keep_from` is the first round boundary
  ≥ `n_past − max(n_ctx/4, 2048)`, else the second-to-last boundary (1033-1058). Round boundaries are
  recorded only after units that ended with `<|listen|>` (10110-10115), so a cut never splits a
  speak run.
- With < 2 round boundaries: tail-keep the last `max(n_ctx/4, 2048)` tokens and clear the boundary list
  (1001-1032).
- **Side effect**: TTS KV cache cleared and TTS accumulators reset (1023-1029, 1068-1074).
- **Preserved**: `[0, n_keep)` = system prompt text + reference-audio rows + `<|audio_end|><|im_end|>\n`.
  **[obs]** `n_keep` is taken *before* `<|im_start|>user\n` is appended (omni.cpp:10494 vs 10498-10500), so
  the first legacy slide deletes the user-turn header.

### 3.2 Unit-based `sliding_window_enforce` (off by default) — omni.cpp:3395-3857
Config `SlidingWindowConfig` (omni.h:107-120): `mode = "off"`, `high_water_tokens = 4000`,
`low_water_tokens = 3500`. Modes: off / basic / context / turn (3756). Only settable through the **legacy**
server's `update_session_config` (`sliding_window_mode`, `sliding_window_high_water`,
`sliding_window_low_water`; server.cpp:6141-6158) — the built `server-omni.cpp` exposes no way to turn it on.
- Every prefill unit and every response is recorded as a `UnitEntry{unit_id, length, type, turn_id}`
  (3439-3497, 10092-10107).
- **Trigger**: after each prefill, `n_past > high_water` (3750; called at 9745 / 9823).
- **Action**: loop until `n_past <= low_water`; "turn" mode drops the whole oldest *finished* turn in one
  `seq_rm`+`seq_add` (3636-3706) and falls back to dropping single oldest units when only the current turn
  is left (3782-3796); other modes drop oldest unit one at a time (3711-3729).
- **Range**: always `[system_preserve_length, system_preserve_length + length)` (3525-3579).
- **Preserved**: `[0, system_preserve_length)` (system prompt + ref audio + `<|im_start|>user\n`).
- Consistency check `preserve + Σ unit lengths == n_past` with loud error log (3824-3853).

### 3.3 Known problems mentioned in the repo
- README.md:559 — "`kv_cache_length` keeps shrinking mid-conversation: C++ side sliding-window pruning is
  kicking in. The desktop and mobile UIs expose a 'Stop on KV pruning' toggle (default on) that ends the
  session cleanly when this happens." I.e. the reference demo's default is to **end the session rather than
  continue after pruning**.
- README.md:540 — the demo worker restarts `llama-omni-server` after every session "to keep KV cache state
  clean across runs".
- omni.cpp:1002-1005 — the earlier behaviour (drop all of `[n_keep, n_past)`) made the model "immediately
  amnesic → long LISTEN / completely out of control (case 3, case 4)"; replaced by tail-keep.
- omni.cpp:3516-3523 — without `seq_add` after `seq_rm`, the next decode fails with
  "inconsistent sequence positions".
- omni.cpp:10723-10731 — double-accounting of prefill tokens caused repeated "CONSISTENCY ERROR" and
  over-deletion; fixed by taking `decode_start_cache_len` after prefill.
- omni.cpp:4096-4103 — `llama_memory_seq_rm(mem, 0, 0, -1)` hit a `GGML_ASSERT` and crashed
  `llama-server.exe` (exit code 3) after an upstream sync; replaced by `llama_memory_clear`.
- Roadmap: T-005 "diagnose the audio problems" with the cpp backend; T-014 multi-session duplex unsupported
  (docs/contributing/roadmap/tasks.toml:71-77, 158-163).
- Not determined: any quantitative statement of how much quality drops after a slide.

---

## 4. Streaming audio encoder (APM) — `tools/omni/audition.cpp`

**Input path**: file bytes → miniaudio decode to mono float32 16 kHz (1997-2026) → zero-pad to a multiple of
100 ms / 1600 samples (2064-2079) → mel → encode. One call = one chunk; there is **no internal chunking** of
long audio (single mel, single graph).

**Mel** (`log_mel_spectrogram`, 1872-1960): n_fft 400, hop 160, Hann; filters (80 × 201, `librosa.filters.mel`
written by convert_apm.py:80-84) read from GGUF metadata key `filters` (1116-1137). The 30 s padding of
stock Whisper is removed (1891); reflect-pad 200 samples at the start, 200 zeros at the end (1895-1903);
`n_len = (n + 400 − 400)/160` → **100 frames per second** (1908). `log10`, clamp to `max − 8` **computed per
chunk**, `(x + 4)/4` (1930-1946). So normalisation is per 1 s chunk, not global.

**Graph** (`build_whisper`, 342-708):
- conv1 (k3, s1, half-pad) + GELU, conv2 (k3, s2, half-pad) + GELU (380-387) → **50 tokens per second**.
  No convolution state is carried across chunks (each chunk is zero-padded independently).
- Positional embedding: a view into the 1500-row table at offset `n_tokens × iter` (392-440).
- 24 pre-norm layers; self-attention with a **K/V cache accumulated across chunks**: current K/V written
  at row offset `iter × n_tokens` (479-558), attention reads rows `[0, n_tokens × (iter+1))` (564-618), so
  each chunk attends to all earlier chunks. Cache: F16, `n_state × 1500` per layer per K and V
  (`audition_whisper_init_kv_cache`, 1601-1656; always allocated at load, 1146). `iter++` after each encode
  (1514-1542).
- `ln_post`, then projector `linear1 → ReLU → linear2` (1024→4096→4096), **then** AvgPool1d(k=5, s=5) over
  time (682-702) → **10 rows × 4096 per second** (`audition_n_output_tokens`, 1363-1392).
- eps 1e-5, FFN = 4×, GELU (838-866, 917-924).

**Limits / quirks**
- Cache capacity 1500 tokens = 30 one-second chunks. When `iter >= 1500/n_tokens` the cache is **cleared and
  restarts at position 0** (397-418) — the audio encoder loses all context every 30 s. **[code]**
- **[obs]** offsets are computed as `iter × (current chunk's n_tokens)` (420, 482-505, 567). The reference
  audio is encoded first through the same context (omni.cpp:10439) and counts as `iter = 0` whatever its
  length. The first 1 s user chunk then writes at rows 50-99 and reads rows 0-99, i.e. it attends to the first
  second of the reference audio's K/V and overwrites part of the rest. The cache is only cleared explicitly
  in the WS reset path (ws_handler.cpp:219-221), before the index-0 prefill, not after it.
- Reference audio must fit in 1500 tokens (≤ 30 s) or the position view overflows (423-428).

**GGUF hparams read** (818-866): `d_model`, `encoder_attention_heads`, `encoder_layers`, `n_mel`, `n_fft`,
`max_source_positions` (defaults 80 / 400→201 bins / 1500).

---

## 5. Vision path (VPM) — `tools/omni/vision.cpp`

**Decode**: stb_image from bytes, RGB8 (`vision_image_load_from_bytes` — defined in omni.cpp:800-810).

**Preprocess / slicing** (`llava_uhd`, 1902-2146; `vision_image_preprocess`, 2148-2175):
- `slice_size = image_size` (448 from GGUF), `patch = 14`.
- Overview: `get_best_resize` (2025-2037) rescales to area ≈ 448² preserving aspect ratio (upscaling allowed
  when the image is ≤ 448 in both dimensions), each side rounded to a multiple of 14 → ~1024 patches
  (1024-1143 depending on aspect, README.md:258-264). **Bicubic** resize (1994).
- Slices: only if the image exceeds 448 in some dimension **and** `max_slice_nums > 1` (1925-1945). For
  MiniCPM-o 4.5 the model default is `minicpmv_max_slice_nums = 0` (vision.cpp:92), so **no slicing unless the
  caller overrides** per prefill (`max_slice_nums`, vision.cpp:1933-1935, 2659-2664). Legacy "highImage" sets
  2 (server.cpp:6161-6173). Grid chosen by log-aspect error (2115-2145); refined image resized **bilinear**
  (2006) and cropped.
- Normalise `(x/255 − mean)/std` with mean/std from GGUF (1670-1680).

**Encoder** (`build_minicpmv`, 338-426; `build_vit`, 745-870): Conv2d patch embed + bias; learned position
embedding selected by bucketed ids `floor(70·i/H)·70 + floor(70·j/W)` (2291-2303); `n_layer` pre-norm
SigLIP blocks (all layers from the GGUF are run, then `post_ln`); no attention mask (exact-size images,
no padding).
**[obs]** the TRT exporter hard-codes `NL = 27` layers (convert/trt/convert_vpm_trt.py:34) and the README talks
about "27 layers" (README.md:334), while `convert/model.txt:35` lists 26 `SiglipEncoderLayer`s for the
PyTorch model. Whether the HF model drops the last layer while the GGUF keeps it could not be determined
from this repo — check the vision GGUF `clip.vision.block_count` and the HF `drop_vision_last_layer`.

**Resampler** (364-420): `v = kv_proj(vit)` (1152→4096, no bias); `q = ln_q(query)` (64 learned queries),
`v = ln_kv(v)`, `k = v + pos_embed`; single cross-attention with `d_head = 128` → 32 heads, in-proj q/k/v
with bias, out-proj; `ln_post`; `proj` (4096×4096, stored transposed by the converter). `pos_embed` is a 2D
sin-cos table of width 4096 computed for the **actual patch grid** (2221-2261, memoised per grid size
2263-2321); first half of the channels encodes the column (x), second half the row (y), row-major patches.
A precomputed 70×70 table is also stored in the GGUF as `resampler.pos_embed_k` but the graph uses the
runtime one.

**Rows per frame**: 64 × 4096 for the overview, plus 64 per slice (omni.h:60-63; `vision_n_output_tokens`,
2327-2376).

**Multi-frame stacking**: none in C++. `high_refresh` ("1 s = 5 frames, first is the main image, the other 4
stacked into one image") is only a flag; the comment says the stacking is done in the Python server layer
(omni.h:349-354, server.cpp:6177). In WS full-duplex only `video_frames[0]` of each input is used
(ws_handler.cpp:1096-1100); in WS turn-based, video frames extracted with ffmpeg are prefilled as separate
images (ws_handler.cpp:354-405, 919-927). There is no 3D/temporal resampler.

**Batching**: optional batched encode of same-size slices (`--vision-batch-encode`; omni.cpp:498-588),
off by default because cuBLAS batched GEMM is not bit-exact (README.md:202-231).

**TensorRT option** (README.md:233-350; vision.cpp:2904-3051; trt/omni_trt.h):
- Engine = ViT + Resampler, inputs `pixel_values [1,3,14,14·N]` (patches packed in a horizontal strip),
  `position_ids [1,N]`, `pos_embed_2d [1,N,4096]`; output `[1,64,4096]`. Dynamic N with a profile
  (default opt 1024, max 1152); outside the profile or on any mismatch it falls back to ggml.
- Export: `convert/trt/convert_vpm_trt.py --gguf … --plan … [--precision fp16|tf32|fp32]`.
- Stated numbers (5 images, 1032 patches): TRT fp16 9.5 ms (rel err 0.8-1.0 %), tf32 19.4 ms (0.15 %),
  fp32 44.7 ms (exact); ggml CUDA 24.8 ms (0.98-1.32 %; 0.14 % with
  `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1`) (README.md:301-311). 2-slice image vision stage 261 ms → 114 ms
  (README.md:342-343).
- **[obs]** `tools/omni/CMakeLists.txt` tests `TRT_INCLUDE_DIR` and `TRT_NVINFER_LIB` (line 45) but I found
  no `find_path`/`find_library` that sets them from `TRT_ROOT`; they may need to be passed explicitly.

---

## 6. TTS and Token2Wav

### 6.1 TTS model
- 20-layer LLaMA-architecture decoder, hidden 768, 12 heads, MLP 3072, RMSNorm 1e-6, RoPE
  (convert/tts.txt; convert_tts.py:120-128). ~440 M parameters by file name (`Model-440M-F32.gguf`,
  convert.sh:60-63). Loaded as an ordinary llama.cpp model with a fork-specific `partial_load = true` flag so
  extra tensors are tolerated (omni.cpp:3995-4013; include/llama.h:341). Runs through `llama_decode` with
  **embedding inputs only** and `llama_set_embeddings(true)` to read the last hidden state
  (`prefill_with_emb_tts`, omni.cpp:2375-2482).
- Extra weights read from the same GGUF by `load_tts_weights_from_gguf` (omni.cpp:1613-2130) into host
  float arrays: `emb_code.0.weight` (6562×768), `emb_text.weight` (152064×768),
  `projector_semantic.linear{1,2}.{weight,bias}`, `head_code.0.weight` (stored 768×6562, transposed to
  6562×768). The projector is preferably loaded from a separate
  `MiniCPM-o-4_5-projector-F16.gguf` into a small ggml graph (`projector_init`, 1421-1530).

### 6.2 Conditioning on LLM hidden states (duplex) — `tts_thread_func_duplex`, omni.cpp:6242-6864
For each valid text token *i* of a chunk (specials and ids ≥ 150000 removed, 6566-6571):
```
cond_i = emb_text[token_id_i]  +  L2normalize( projector_semantic( h_i ) )          (6582-6609)
projector_semantic(h) = linear2( ReLU( linear1(h) ) ),  4096 -> 768 -> 768           (2175-2263)
L2normalize: x / sqrt(sum(x^2) + 1e-8) per token                                     (2268-2287)
```
`h_i` = LLM final-norm hidden state at the position where token *i* is the input (§2.3 D). The LLM token id
indexes the TTS `emb_text` table directly. No speaker embedding / `projector_spk` is used in the duplex path.

Condition sequence fed to the TTS model per chunk (`generate_audio_tokens_local`, omni.cpp:5672-5988):
`[cond_1 … cond_n] (+ emb_text[text_eos=151692] if end of turn) + emb_text[audio_bos=151687]`
(5744-5775). **[obs]** the duplex thread has already appended one `audio_bos` embedding before the call
(6611-6616), so the duplex condition ends with `audio_bos` twice (three entries with `text_eos` between
them at end of turn). The simplex path appends it once (5336-5341). Verify against Python.

Generation (5786-5949):
- TTS KV cache persists across chunks of a speaking turn (`tts_n_past_accumulated`, 5786-5804, 5975); cleared
  at chunk 0, at end of turn, on break, and whenever the LLM KV slides.
- For the very first audio token of a turn the condition is re-forwarded from an empty cache
  (`sample_tts_token`, 3026-3071).
- Logits = last hidden (768) · `head_code` → 6562 (3099-3115). Sampling (3189-3244): temperature 0.8,
  repetition penalty 1.05 over the last 16 tokens of the **current chunk** (`alpha = 1.05^count`, 2662-2698),
  top-p 0.85, top-k 25, min-keep 3, multinomial; penalty skipped for the first token of each chunk.
  (`tts_temperature` in `omni_context` is plumbed to a sampler object, but the manual path uses the
  hard-coded 0.8 at 3190.)
- Duplex budget per chunk: `max_audio_tokens = 26`, `min_new_tokens = 26` (EOS masked) unless end of turn,
  then min 0 (5717, 5847-5849, 3230-3233). The sampled code is fed back as `emb_code[code]` (3275-3304); an
  EOS sampled in a non-final chunk is not fed back (3269-3273).
- Output: relative code ids 0..6560 pushed to the T2W queue; at chunk end `is_chunk_end`, at end of turn
  `is_final` (5954-5968).

Net pacing: one LLM unit → one TTS call → 26 audio tokens ≈ 1.04 s of audio.

### 6.3 Token2Wav (C++) — `tools/omni/token2wav/`
Port of the StepAudio2 / CosyVoice2-style token2wav (the Python alternative literally imports
`stepaudio2.Token2wav`, pyt2w/token2wav_service.py:92-93). Five GGUFs (sizes from README.md:136-141):

| GGUF | Size | Content |
|---|---:|---|
| `encoder.gguf` | ~144 MB | `ueUpsampleConformerEncoderV2(512, 512, pre_lookahead 3, 6 blocks, 4 up-blocks, up_stride 2, 8 heads, 2048 linear units)` rel-pos Conformer; token rate 25 Hz → mel rate 50 Hz (token2wav-impl.cpp:7481-7482, 4495-4543) |
| `flow_matching.gguf` | ~437 MB | DiT estimator `fmDiT(in 320, out 80, mlp_ratio 4, depth 16, heads 8, head_dim 64, hidden 512)` + causal CFM, CFG rate 0.7, cosine t-span (7483-7484, 751, 823) |
| `flow_extra.gguf` | ~13 MB | `input_embedding` (vocab 6561 × 512), `spk_embed_affine_layer` (192 → 80), `encoder_proj` (7485) |
| `hifigan2.gguf` | ~79 MB | HiFT generator: f0 predictor, NSF harmonic source (8 harmonics), upsample 8·5·3 = 120, ISTFT n_fft 16 hop 4 → 480 samples per mel frame, 24 kHz (token2wav-impl.h:1808, 1880, 1932-1941) |
| `prompt_cache.gguf` | ~67 MB | Precomputed voice prompt: speaker vector (192) + Conformer cnn/att caches + per-timestep estimator caches (token2wav-impl.cpp:8737-8853) |

Streaming (`Token2Wav::push_tokens_window`, token2wav-impl.cpp:9900-10053; constants token2wav-impl.h:2097-2102,
2265-2267):
- Window = 28 tokens = 25 main + 3 look-ahead, stride 25; shorter final windows padded with 4218
  (`kPadToken`); initial buffer is three 4218 "silence" tokens (omni.cpp:8922-8928).
- `n_timesteps = 5` ODE steps as called from `omni_init` (omni.cpp:4431-4434; header default 10).
- Vocoder keeps an 8-mel-frame cache and a 3840-sample (160 ms) tail that is cross-faded into the next
  chunk with a Hamming window; the tail is withheld unless final (9990-10031).
- Output: float32 mono 24 kHz, ≈ 1 s per window.
- T2W thread (`t2w_thread_func_cpp`, omni.cpp:8913-9274): duplex flushes only on `is_final`; `is_chunk_end`
  just accumulates (9094-9100); slide rule 9197-9219; on final the buffer is reset to `[4218]×3` but the
  Token2Wav stream state is deliberately not reset (9241-9245). Delivers PCM through `audio_output_cb`
  (9123-9126) and also writes `…/tts_wav/wav_N.wav` 16-bit files (9128-9165) plus `generation_done.flag`.
- Devices: token→mel on the given device; vocoder on GPU only when compiled with `GGML_USE_CUDA`, else CPU
  (omni.cpp:4344-4362; override `OMNI_VOC_DEVICE`). Optional TRT vocoder engine and CoreML DiT.
- **Voice**: fixed by `prompt_cache.gguf`. A user reference wav only reaches the LLM system prompt;
  `tts_ref_audio` is parsed but never used (protocol.cpp:288-293; no use in ws_handler.cpp). A different
  voice needs a prompt bundle (`spk_f32.bin`, `prompt_tokens_i32.bin`, `prompt_mel_btc_f32.bin`,
  omni.cpp:4365-4374) produced outside this repo (speaker encoder + speech tokenizer are not in C++).

### 6.4 Performance figures stated in the repo
RTX 4090, F16 (README.md:66-74): TTFT < 550 ms; prefill vision+audio ~65 ms (audio only ~21 ms);
LLM decode ~38 ms/token; TTS ~8.5 ms/token (25 tokens ~215 ms); Token2Wav RTF ~0.15 (25 tokens → 1 s audio
in ~150 ms).
Apple M4 Max, Metal (README.md:76-86): TTFT < 650 ms; prefill audio ~30 ms; LLM ~12 ms/token; TTS ~10 ms/token;
token2mel ~235 ms/chunk; vocoder ~220 ms/chunk (CPU); T2W RTF ~0.47.
VRAM, NVIDIA (README.md:88-96): full omni F16 ~20 GB, Q8_0 ~13 GB, Q4_K_M ~9 GB.
A code comment claims C++ LLM+TTS ≈ 22 GB and Python T2W ≈ 3.3 GB (omni.h:457-459).
Real-time pass criteria: decision latency P95 < frame interval, first-audio P95 < interval, TTS RTF < 1
(perf/DUPLEX_PROFILING.md:14-18).
Not stated: sizes of the vision and audio GGUFs; per-module VRAM.

---

## 7. HTTP / stream API

### 7.1 Built server `llama-omni-server` (tools/server/server-omni.cpp)
Start: `llama-omni-server --host … --port … --model <LLM.gguf> -ngl 99 --ctx-size 8192 …`; sub-model paths are
derived from the LLM path: `<dir>/vision/MiniCPM-o-4_5-vision-F16.gguf`,
`<dir>/audio/MiniCPM-o-4_5-audio-F16.gguf`, `<dir>/tts/MiniCPM-o-4_5-tts-F16.gguf`, `<dir>/tts`
(server-omni.cpp:61-82); Token2Wav from `<dir>/token2wav-gguf/` (omni.cpp:4300-4322). Single session.

| Endpoint | Request | Response |
|---|---|---|
| `GET /health`, `/v1/health` (149-159) | — | `{"status":"ok","engine":"comni"}` |
| `POST /v1/stream/omni_init` (162-230) | `media_type`/`msg_type` (1 audio, 2 omni), `use_tts`, `duplex_mode`, `tts_gpu_layers`, `token2wav_device` ("gpu:0"), `output_dir`, optional `voice_clone_prompt`, `assistant_prompt` | `{"success":true}` |
| `POST /v1/stream/prefill` (233-271) | `audio_path_prefix` (string, required — a **file path**), `img_path_prefix` (file path), `cnt` (int index), `max_slice_nums`, `text` | `{"success":true,…}` |
| `POST /v1/stream/decode` (274-367) | `debug_dir`, `stream` (default true), `round_idx`, `length_penalty` | SSE `data: {"content","stop","is_listen","end_of_turn"}` … `data: [DONE]` |
| `POST /v1/stream/update_session_config` (370-386) | `media_type` | `{"success":true}` |
| `WS /backend` (391-395) | see 7.2 | events |
| `POST /sessions/:id/close` (397-433) | — | `{"ok":true,"closed":true}` |

All HTTP media inputs are **paths on the server's filesystem**; audio output is **WAV files written to
`output_dir`** (`<output_dir>/tts_wav/wav_N.wav` in duplex, omni.cpp:8934-8945; README.md:692-708 describes the
simplex `round_XXX/tts_wav/` layout) which the client must watch.

**[obs]** discrepancies between README and the built server at this commit:
- README.md:600, 630 say `omni_init` performs the index-0 prefill and clients must start at `cnt = 1`. In
  `server-omni.cpp` the `voice_audio` field is read (line 170) and then unused; no `stream_prefill(…, 0)` is
  called (211-229). The legacy handler did call it (server.cpp:5920-5929). As built, the system prompt and
  threads are only set up by a prefill with `cnt = 0`.
- `/v1/stream/break` and `/v1/stream/reset` (README.md:431; server.cpp:6682-6683) do not exist in
  `server-omni.cpp`.
- The legacy `update_session_config` accepted `duplex_mode`, `sliding_window_*`, `highImage`, `highRefresh`,
  `voice_audio`, prompts, and reset KV + `force_listen_used` (server.cpp:6092-6282).

### 7.2 WebSocket `/backend` (ws_handler.cpp, protocol.cpp) — raw bytes as base64
- First message `{"type":"session.init","payload":{"mode":"full_duplex"|"turn_based","use_tts":bool,
  "voice":{"ref_audio"|"ref_audio_base64", "tts_ref_audio"…}, "system_prompt":…, "config":{…}}}`
  (protocol.cpp:257-304). `config` keys honoured: `length_penalty`, `listen_prob_scale`,
  `force_listen_count`, `max_new_speak_tokens_per_chunk`, `tts_temperature`, `temperature`, `top_p`, `top_k`
  (ws_handler.cpp:233-262). Server replies `session.created`.
- Then `{"type":"input.append","input":{…}}` per unit (protocol.cpp:306-407). Full duplex: `audio`
  (`audio_base64` / `audio_data` / `audio.data`) = **base64 float32 PCM, 16 kHz mono**; `video_frames` /
  `frames` / `frame_base64_list` = base64 JPEG (only the first is used); `max_slice_nums`; `force_listen`.
- Internally each input is written to a temp WAV (IEEE-float) / JPEG under
  `<tmp>/omni_ws/` and passed to the same file-path API (ws_handler.cpp:283-322, 1085-1113).
- Downstream events: `response.output.delta` with `kind` = `text` (`text`), `audio` (`audio` = base64 float32
  PCM at 24 kHz, via `audio_output_cb`, ws_handler.cpp:722-750) or `listen`; `response.done`;
  `session.closed`; each with optional `metrics` (`kv_cache_length`, `prefill_ms`, `generate_ms`, …)
  (protocol.cpp:11-177).
- **[obs]** `force_listen` on an input does the prefill and then skips decode (ws_handler.cpp:1120-1129).
  Because the LLM thread consumes exactly one prefill packet per decode request (omni.cpp:10198-10224), a
  skipped decode appears to leave that packet queued, after which every decode processes the previous
  unit's packet. Not verified at runtime.

---

## 8. GGUF tensor naming / conversion

Pipeline (`convert/run_convert.sh`): `surgery.py` → `convert_vpm.py --minicpmv_version 100045` →
`convert_apm.py` → `convert_hf_to_gguf.py` (LLM) → `llama-quantize` → `convert_hf_to_gguf.py --outtype f16`
(TTS) → `convert_projector.py`.

**surgery.py** prefix split of HF `model.safetensors` (surgery.py:158-209): `resampler*` →
`vpm/minicpmv.projector`; `vpm.*` (prefix stripped) → `vpm/minicpmv.clip`; `apm.*` +
`audio_projection_layer.*` → `apm/minicpmo.whisper`; `model.llm.save_pretrained` → `llm/`;
`model.tts.save_pretrained` → `tts/` with config rewritten to `model_type: "llama"`,
`LlamaForCausalLM` (surgery.py:254-293).

**Vision GGUF** (convert_vpm.py:446-455, 793-808; C++ macros omni-impl.h:63-102; loader vision.cpp:1330-1480):

| HF name | GGUF name |
|---|---|
| `vpm.embeddings.patch_embedding.{weight,bias}` | `v.patch_embd.{weight,bias}` |
| `vpm.embeddings.position_embedding.weight` | `v.position_embd.weight` |
| `vpm.encoder.layers.N.self_attn.{q,k,v}_proj.*` | `v.blk.N.attn_{q,k,v}.*` |
| `vpm.encoder.layers.N.self_attn.out_proj.*` | `v.blk.N.attn_out.*` |
| `vpm.encoder.layers.N.layer_norm{1,2}.*` | `v.blk.N.ln{1,2}.*` |
| `vpm.encoder.layers.N.mlp.fc1.*` | `v.blk.N.ffn_down.*`  ← **names swapped** |
| `vpm.encoder.layers.N.mlp.fc2.*` | `v.blk.N.ffn_up.*`  ← (C++ detects and swaps back, vision.cpp:1411-1429) |
| `vpm.post_layernorm.*` | `v.post_ln.*` |
| `resampler.query` | `resampler.query` |
| `resampler.kv_proj.weight` | `resampler.kv.weight` |
| `resampler.attn.in_proj_{weight,bias}` | split in thirds → `resampler.attn.{q,k,v}.{weight,bias}` |
| `resampler.attn.out_proj.*` | `resampler.attn.out.*` |
| `resampler.ln_{q,kv,post}.*` | same |
| `resampler.proj` | `resampler.proj.weight` (transposed) + generated `resampler.pos_embed_k` (70×70 sincos) |

Metadata: `clip.projector_type = "resampler"`, `clip.minicpmv_version`, `clip.minicpmv_query_num`,
`clip.vision.{image_size,patch_size,embedding_length,feed_forward_length,block_count,attention.head_count,
attention.layer_norm_epsilon,image_mean,image_std}`, `clip.use_gelu` (convert_vpm.py:689-737). 2-D weights F16,
the rest F32.

**Audio GGUF** (convert_apm.py:13-36, 88-124; loader audition.cpp:1064-1137): arch `whisper`.

| HF name | GGUF name |
|---|---|
| `apm.conv{1,2}.{weight,bias}` | `encoder.conv{1,2}.{weight,bias}` (bias reshaped `[n,1]`, F32) |
| `apm.embed_positions.weight` | `encoder.positional_embedding` (F32) |
| `apm.layers.N.self_attn.{q,k,v}_proj.*` | `encoder.blocks.N.attn.{query,key,value}.*` |
| `apm.layers.N.self_attn.out_proj.*` | `encoder.blocks.N.attn.out.*` |
| `apm.layers.N.self_attn_layer_norm.*` | `encoder.blocks.N.attn_ln.*` |
| `apm.layers.N.fc1.*` / `fc2.*` | `encoder.blocks.N.mlp.0.*` / `mlp.2.*` |
| `apm.layers.N.final_layer_norm.*` | `encoder.blocks.N.mlp_ln.*` |
| `apm.layer_norm.*` | `encoder.ln_post.*` |
| `audio_projection_layer.linear{1,2}.*` | `audio_projector.linear{1,2}.*` |

Metadata: `encoder_attention_heads`, `encoder_ffn_dim`, `encoder_layers`, `num_hidden_layers`, `d_model`,
`audio_pool_step`, `use_f16`, `n_mel`, `n_fft` (= 201 bins), `filters` (80×201 floats from
`librosa.filters.mel(sr=16000, n_fft=400, n_mels=80)`).

**TTS GGUF** — names the C++ expects (omni.cpp:1643, 1709, 1787-1790, 1942): standard llama.cpp names for the
20 layers plus `emb_code.0.weight`, `emb_text.weight`, `projector_semantic.linear{1,2}.{weight,bias}`,
`head_code.0.weight` (weight-norm already folded: `w = g · v / ‖v‖`, as in convert_tts.py:76-87; stored
`[768, 6562]`).
**Could not determine how the published TTS GGUF is produced**: at this commit `convert_hf_to_gguf.py` /
`conversion/` have no handling for these extra tensors (grep finds none; `map_tensor_name` raises
"Can not map tensor", conversion/base.py:603-606), and `convert_tts.py` writes a different format
(arch `minicpmtts`, names prefixed `tts.`) that the C++ loader does not look for.

**Projector GGUF** (convert_projector.py:53-58): HF `tts.projector_semantic.linear{1,2}.{weight,bias}` →
`linear{1,2}.{weight,bias}`, F32, arch `projector`. C++ expects `[4096,768]` / `[768,768]` ggml shapes
(omni.cpp:1471-1485) and file name `MiniCPM-o-4_5-projector-F16.gguf` in the tts dir (omni.cpp:4202).

**LLM GGUF**: stock `convert_hf_to_gguf.py` on the Qwen3 sub-model; the duplex fused prefill reads
`token_embd.weight` directly (omni.cpp:9563).

**Token2Wav GGUFs**: **no conversion script in this repo** (convert.sh:73 says to convert separately). Tensor
names follow the CosyVoice2/StepAudio2 flow modules, e.g. `input_embedding.weight`,
`spk_embed_affine_layer.*`, `encoder_proj.*`, `embed.out.{0,1}.*`, `pre_lookahead_layer.conv{1,2}.*`,
`encoders.N.*`, `up_layer.conv.*`, `up_embed.out.*`, `up_encoders.N.*`, `after_norm.*`,
`estimator.in_proj.*`, `estimator.t_embedder.mlp.{0,2}.*`, `estimator.blocks.N.*`,
`estimator.final_layer.{adaLN_modulation.1,linear}.*` (strings in token2wav-impl.cpp). Prompt cache keys:
`mtmd.prompt_cache.{version,n_timesteps,temperature,pre_lookahead,chunk_main,chunk_total,up_rate}` and tensors
`prompt_cache.{spk_cb,conformer_cnn_cache,conformer_att_cache,estimator_cnn_cache,estimator_att_cache}`
(token2wav-impl.cpp:8761-8845, 9045-9076); the C++ can export this file itself from a prompt bundle
(9032-9076).

---

## 9. Licence and Windows + CUDA build

**Licence**: repository `LICENSE` is MIT, "Copyright (c) 2023-2026 The ggml authors; Copyright (c) 2026 tc-mb".
The omni sources (`tools/omni/*.cpp/.h`, `tools/server/server-omni.cpp`, `ws_handler.cpp`, …) carry no
per-file licence header, so they fall under the repo MIT licence. Exceptions/notes:
`tools/omni/convert/convert_vpm.py` carries an Apache-2.0 header (Google AI / HuggingFace SigLIP code);
vendored cpp-httplib, nlohmann/json, miniaudio, stb have their own licences (`licenses/`, `vendor/`).
The **model weights** and the StepAudio2-derived token2wav weights have their own licences, which this
repo does not state — not determined.

**Windows + CUDA** — what the repo says and what the code needs:
- README claims Windows support and points to prebuilt "Comni" installers and the demo
  (README.md:8, 376-378); there is **no omni-specific Windows build document**. Generic instructions:
  Visual Studio 2022 with C++/CMake tools (docs/build.md:67-81) and the CUDA toolkit with
  `cmake -B build -DGGML_CUDA=ON` (docs/build.md:147-172; README.md:156-163). Then
  `cmake --build build --config Release --target llama-omni-server llama-omni-cli`.
- CI reference config: windows-2022, MSVC `vcvarsall x64`, Ninja Multi-Config, CUDA 12.4 and 13.3
  (.github/workflows/build-cuda-windows.yml:24-66). That job uses `GGML_BACKEND_DL=ON` (line 61).
  **[obs]** `GGML_USE_CUDA` is only defined for non-DL builds (ggml/src/CMakeLists.txt:318-319), and omni
  uses that macro to pick CUDA for the projector and the vocoder (omni.cpp:1434-1447, 4355-4361) — so for
  omni prefer the default static-backend build.
- C++17; Windows definitions `NOMINMAX _USE_MATH_DEFINES _CRT_SECURE_NO_WARNINGS`
  (tools/omni/CMakeLists.txt:150-153). Windows shims in code: `_popen`/`_mkdir`/`_stat` (omni.cpp:48-60, 74-103),
  `pid_t` typedef (omni.h:17-20), `CreateProcessA` pipes for the Python T2W sidecar (omni.cpp:8299-8345).
- Optional: OpenSSL for TLS (`LLAMA_OPENSSL`, tools/server/CMakeLists.txt:34-52); `ffmpeg` on PATH for
  turn-based video over WS (ws_handler.cpp:380-392); TensorRT (`ENABLE_TRT_VISION`, `ENABLE_TRT_VOCODER`).
  **[obs]** the TRT branch adds a GNU-ld style `-rpath-link` link option (CMakeLists.txt:122) and relies on
  unset find variables (see §5), so TRT on MSVC is unproven here.
- Runtime gotchas: several defaults are **paths relative to the working directory**
  (`tools/omni/assets/default_ref_audio/default_ref_audio.wav`, `./tools/omni/output`,
  `tools/omni/token2wav-gguf`; omni.cpp:4312, 4365, 10468) — run from the repo root or pass explicit paths;
  `prompt_cache.gguf` must exist next to the other token2wav GGUFs.

---

## 10. Sidecar assessment

Running the stock `llama-omni-server` as a helper is **not** suitable when another engine owns the LLM:
`omni_init` always loads the LLM (omni.cpp:4109-4125) and the encoders are only reachable through
`stream_prefill`, which writes into its own KV cache. Each piece needs its own small executable.

| Component | Self-contained? | Existing entry points | State | Output |
|---|---|---|---|---|
| **Vision** (ViT + Resampler) | **High.** `vision.cpp/.h` + `omni-impl.h` + ggml/gguf + stb_image | `vision_init`, `vision_image_load_from_bytes`, `vision_image_preprocess`, `vision_image_encode` (vision.h); `test/dump_vision_emb.cpp` is already a 52-line stdin-free dumper writing raw float32 to stdout | Stateless per image | 64 × 4096 f32 per image (+64 per slice) |
| **Audio** (Whisper + projector + pool) | **High**, but stateful. `audition.cpp/.h` + miniaudio | `audition_init`, `audition_audio_preprocess` (takes encoded file bytes in memory), `audition_audio_encode`, `audition_whisper_clear_kv_cache` | Per-session K/V cache, 30-chunk wrap, `iter × n_tokens` offset quirk | 10 × 4096 f32 per second |
| **Token2Wav** (flow + vocoder) | **Highest.** `token2wav/*` depends only on ggml/gguf | `omni::flow::Token2WavSession::init_from_prompt_cache_gguf` + `feed_window(28 tokens, is_final, callback)`; `token2wav-example.cpp` | Streaming caches inside the session | float32 24 kHz PCM, ~1 s per 25 tokens |
| **TTS** (AR audio-token model) | **Medium/low.** Needs libllama with the `partial_load` patch; logic is ~1.5k lines of `static` functions in `omni.cpp` bound to `omni_context` and the thread queues | Exported: `load_tts_weights_from_gguf`, `prefill_with_emb_tts`, `sample_tts_token`, `projector_init/forward` (omni.h:616-629). Not exported: `generate_audio_tokens_local`, the merge code in `tts_thread_func_duplex` | TTS KV across chunks of a turn | 26 code ids per chunk |

Glue each would need:
1. **Vision sidecar**: link `omni` (or lift `vision.cpp` + the stb loader that lives in omni.cpp:793-810 + the
   `g_logger_state` global defined in vision.cpp:41). Loop: read image bytes (+ `max_slice_nums`), write a
   small header (n_chunks, rows, dim) and the float rows. The host inserts `<unit><image>` / `</image>` /
   slice markers itself. Watch precision: ggml CUDA F16 GEMM gives ~1 % relative error unless
   `GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1` (README.md:309-330).
2. **Audio sidecar**: same shape; add a raw-PCM entry (today it decodes container bytes via miniaudio, so
   either send an in-memory WAV or call `whisper_preprocessor::preprocess_audio` on samples directly —
   audition.h:92-96), a session-reset command, and decide deliberately how to treat the reference-audio
   encode and the 30 s wrap (§4 quirks) rather than inheriting them.
3. **TTS + Token2Wav sidecar**: the host must send, per LLM text token, the token id and the 4096-d
   **post-final-norm** hidden state at that token's input position, plus chunk-end and end-of-turn flags
   (≤ 26 × 4096 f32 per unit). The sidecar reimplements §6.2 (condition build, 26-token chunk generation,
   KV carry-over, reset on end of turn/interrupt) and the 28/25 window with the `[4218]×3` primer (§6.3),
   and returns PCM. Easiest route: a new `main()` that fills only the TTS fields of `omni_context`
   (it is a plain struct) and calls the exported functions, with `generate_audio_tokens_local` and the
   merge code copied out. Token2Wav alone can be reused almost verbatim from `token2wav-example.cpp`.
   Limitation to plan for: fixed voice unless a prompt bundle is generated elsewhere.
4. **Transport**: the repo's own precedent is a line-delimited JSON protocol over stdin/stdout to a child
   process, with a Windows `CreateProcess` variant (omni.cpp:8280-8625; pyt2w/token2wav_service.py). For
   these payloads (1 MB per image, 160 kB per audio second, ~96 kB PCM per second) a binary length-prefixed
   pipe or shared memory is more appropriate than JSON/base64.
5. **Cost**: each sidecar process holds its own CUDA context and weights (no VRAM sharing with the host
   engine; the vision and audio GGUF sizes are not stated in the repo), and competes with the host for the
   GPU inside the 1 s budget.
6. **Sequencing knowledge the host still needs** (not provided by any sidecar): §2.3 token layout, forced
   listen for the first 3 units, logit tweaks, the 26-token cap with forced `<|chunk_eos|>`, `</unit>`
   handling, turn-end rules, and a pruning policy (§3).

---

## 11. Could not determine

- Token ids of `<unit>`, `</unit>`, `<image>`, `</image>`, `<slice>`, `</slice>`, `<|tts_pad|>`, and whether each
  is a single token (GGUF/tokenizer not fetched; counts in §2.3 assume single tokens, consistent with the
  "77 tokens" comment at omni.cpp:9735).
- How the shipped TTS GGUF (with `emb_code.0.weight` etc.) and the Token2Wav GGUFs were converted — the
  scripts are not in this commit.
- Number of ViT layers actually present in the shipped vision GGUF (26 vs 27, §5).
- Whether the items marked **[obs]** (mid-chunk `</unit>`, double `audio_bos`, Whisper K/V offset with a
  non-1 s reference clip, WS `force_listen` desync, `n_keep` excluding the user header, README/API drift,
  TRT CMake variables) are intended or bugs, and whether they match the Python reference — nothing was run.
- Behaviour of the `feat/web-demo` branch that the README tells demo users to build.
- Sizes/VRAM of the vision and audio GGUFs; licence terms of the model weights.
- Any measured quality impact of KV pruning (the repo only says the demo stops the session by default).

Side note: the studied repo contains its own `CLAUDE.md` ("IMPORTANT: Ensure you've thoroughly reviewed the
AGENTS.md file before beginning any work"). That is contributor policy for that project; it was treated as
data and not acted on.
