# Open Skydive on one RTX 5090: research and plan

Written 2026-12-17. Sources read: basalt at commit `fbc1b097` (2026-12-17), Gander at commit `847ad12` (2026-09-17), plus the pages listed at the end. Nothing here has been run on the target machine; every latency figure for it is an estimate and is marked as one.

## 1. Bottom line

- **Model: MiniCPM-o 4.5**, not Qwen3-Omni. It is the only one of the two that is natively full-duplex, it fits the card with about 20 GB to spare, and it can be fine-tuned on a 5090. Gander's published training code targets it directly.
- **Basalt does not run either model today.** It supports 12 text and vision models, has no audio input and no live-stream API. Using it means porting MiniCPM-o's language model into a basalt fork, with the vision and audio encoders beside it.
- **Gander is not Skydive-shaped.** Its model never clicks; it hands work to a background agent (Codex). What it gives us is the stream format and a working fine-tuning recipe for MiniCPM-o. We keep those and add direct action output.
- **Biggest risk is capability, not speed.** Untuned MiniCPM-o 4.5 scored 13.6% exact-match on a phone GUI benchmark. It must be taught to act.

## 2. What Skydive is, architecturally

From OpenAI's launch post and help-centre coverage:

| Known | Not published |
|---|---|
| One model (GPT-6 family) sees a continuous video feed of the whole desktop, including while its own actions run | Frame rate, resolution, tokens per frame |
| Voice enters the model directly as audio tokens; typed text also works | Action format (tool calls, DSL, raw events) |
| Output is clicks, typing, app switching, plus text and drawings on a transparent overlay | Whether a separate planner or grounding model exists |
| A safety check runs on every output and can block an action before it happens | Absolute latency |
| The user's mouse and keyboard always win; risky steps pause for a few seconds | |
| About 2 min per OSWorld 2.1 task against 11 min before, at similar accuracy | |

open-skydive's README quotes published Skydive speeds of 213 and 322 clicks a minute, which is 190 to 280 ms from seeing to clicking. That is the speed target.

## 3. Target architecture

```
screen capture (GPU) ──► vision encoder ──┐
microphone 16 kHz ─────► audio encoder ───┼──► front model (MiniCPM-o 4.5 thinker, fine-tuned)
typed text ───────────────────────────────┘        │ one control token per unit, then content
                                                   ▼
        listen │ say (overlay text) │ act (click, type, key, scroll, drag) │ annotate │ delegate
                                                   │
                     safety gate ──► executor (OS input) ──► screen changes ──► back to capture
                                                   │
                     delegate ──► optional back brain for multi-minute tasks (Gander pattern)
```

| Part | Skydive | Ours |
|---|---|---|
| Perception | Live desktop video | Desktop capture kept on the GPU, changed tiles only |
| Voice in | Audio tokens straight into the model | MiniCPM-o's Whisper-medium encoder, no separate transcription |
| Model | One GPT-6-family model | MiniCPM-o 4.5 thinker, LoRA-tuned to emit actions |
| Output | Actions, overlay text and drawings | Same; the speech module (Talker) is dropped at first |
| Safety | In-loop check, confirm pause, user input wins | Grammar-limited actions, confirm list, stop hotkey, physical input pre-empts |
| Long tasks | Not described | Optional Gander-style delegation |

The launch post describes on-screen text and annotations as output. I found no mention of spoken replies, so dropping the Talker matches Skydive and saves VRAM and roughly 110 ms per unit (sglang-omni's H800 profile: talker 71 ms plus speech 40 ms).

## 4. Model choice

| | MiniCPM-o 4.5 | Qwen3-Omni-30B-A3B |
|---|---|---|
| Design | 9B dense: Qwen3-8B, SigLIP2, Whisper-medium, CosyVoice2 | 30B mixture-of-experts, 3B active |
| Live duplex | Native: decides once a second to listen or speak | Not documented for the open weights |
| Size at 4-bit | LLM about 5 GB (estimate); whole model 9 to 11 GB measured | 27 GB as NVFP4 |
| Room left on 32 GB | About 20 GB | Almost none for context and screen frames |
| Fine-tune on a 5090 | LoRA should fit (unverified) | Not realistic |
| Existing duplex + tools training code | Yes, Gander (Apache 2.0) | None found |
| GUI ability untuned | Weak: 13.6% exact-match on OmniGUI | Not measured in what I read |
| Existing 5090 speed work | llama.cpp-omni, sglang-omni | Fractalyze fork: 238 tok/s, but text prompts only |
| Licence | Apache 2.0 | Apache 2.0 |

Qwen3-Omni is the stronger general model and already has a 5090-specific kernel fork. It loses because it is turn-based, cannot be trained on this machine, and would push experts into system RAM, which is where the DDR5-3200 would actually cost speed. With MiniCPM-o everything lives in VRAM, so RAM speed does not matter.

Estimated VRAM plan (to be measured): language model as NVFP4 about 5 GB, vision encoder about 1 GB, audio encoder about 0.6 GB, 16K-token context in int8 about 1.2 GB. Roughly 8 to 9 GB in total.

## 5. Basalt: what it is and what to take from it

Basalt is a C++/CUDA engine for Blackwell cards (the 5090 is its exact target), MIT-licensed, about 8K stars, last commit the day of writing. A model is one `.basalt` file; the server speaks the OpenAI and Anthropic chat APIs.

What it lacks for this project:

- No omni model. The 12 supported models take text, images and (three of them) video clips.
- No audio input anywhere. The one model with an audio projection (Gemma 4 12B) has it left unconverted.
- No live session. It is request and response; video is a file read at 2 frames a second.
- No port of the classic Qwen3 transformer. Its Qwen ports are the newer hybrid family. Gemma 4 is the closest classic transformer port, about 6K lines.

What it measures on a 5090 (author's community run, Qwen3.8-27B dense, NVFP4, int8 context): prompt read 12,715 tok/s; decode 201 tok/s on prose and 742 tok/s on structured output with drafting. MiniCPM-o's language model is about a third of that size.

Techniques worth carrying over, in priority order for a see-then-act loop:

| # | Basalt technique | Where it lives | What it buys here |
|---|---|---|---|
| 1 | Fast prompt read: NVFP4 weights on tensor cores, int8/FP8 prompt GEMMs | `src/prefill/`, `src/kernels/cuda/window_gemm_nvfp4.cu` | Each screen frame is 64 to 640 new tokens. Prompt read speed sets the frame rate. |
| 2 | Decode windows as CUDA graphs, small kernels chained in one launch | changelog 0.5.0, 0.5.5 | Removes per-operation launch overhead, which dominates at this model size |
| 3 | Sampling and grammar masks on the GPU | `src/kernels/cuda/sampler.cu`, `core/head_draws.hpp` | An action grammar guarantees valid output with no CPU round trip. sglang-omni's top bottleneck was a blocking copy at every sampling step. |
| 4 | Drafting, including the free suffix drafter | `src/spec/` | Structured output accepts drafts at 86% in basalt's runs; actions are highly structured |
| 5 | Quantized context (int8, NVFP4) in pooled pages; ring caches | `--kv`, Gemma 4 port | Small, constant-time sliding context for an endless session |
| 6 | Encoder inside the engine, frames decoded on the GPU, embeddings cached by content | `src/vision/`, `--media-cache` | Unchanged screen tiles reuse embeddings; most of a desktop is static |
| 7 | Checkpoints at prompt boundaries | `docs/architecture/serving.md` | System prompt and action schema are read once |
| 8 | Unbuffered direct-to-GPU loading | `core/loader.hpp` | Seconds to load on the Gen5 SSD; convenience, not latency |
| 9 | NVFP4 quantizer with error feedback (GPTQ) | `tools/convert/nvfp4_gptq_cuda.py` | Lets us build the NVFP4 pack ourselves and check it against BF16 |

Port scope, from `docs/architecture/adding-a-model.md`: an adapter, a session with `decode_window` and `prefill_chunk`, a converter, a server dialect, registry and test entries. On top of that, three things basalt has no concept of: audio embeddings as input, evicting old units from the context, and a session that keeps taking input while it generates. The engine already reads image embeddings produced by a separate encoder process, which looks like the natural hook for a MiniCPM-o encoder sidecar; that needs confirming in the code. Expect this to live in a fork: basalt's contribution rules require parity tests and quality evidence, and live audio is outside its current scope.

## 6. Speed work that already exists

| Stack | Model | What it reports | Gap |
|---|---|---|---|
| llama.cpp-omni | MiniCPM-o 4.5 | Full-duplex in C++; on a 4090 at F16, vision plus audio read about 65 ms per unit; TensorRT vision encode 9.5 ms; Q4_K_M about 9 GB | HTTP API takes file paths, not raw frames; restarts between sessions |
| sglang-omni | MiniCPM-o 4.5 | Full-duplex serving; on an H800, per one-second unit: perception 9 ms, thinker 56 ms, talker 71 ms, speech 40 ms | Linux; four processes sharing one GPU was its main bottleneck |
| MiniCPM-o model card | MiniCPM-o 4.5 | int4: 212 tok/s, 11 GB | Hardware not stated |
| Fractalyze vllm-omni fork | Qwen3-Omni AWQ 4-bit | On a 5090: first token 16 ms, first audio 23 ms, 238 tok/s | Text prompts only; image and video fall back to the stock path |
| TensorRT-Edge-LLM | Qwen3-Omni | Documented omni workflow | Audio must be pre-converted to files |

So MiniCPM-o already runs a one-second unit in roughly 65 ms of thinking on big-iron GPUs. The model is not too slow for conversation. What is missing is a fast path for high-resolution screen frames and for acting several times a second.

## 7. What Gander teaches

Gander (Tencent Hunyuan Speech with ZJU and SJTU, Apache 2.0) fine-tunes MiniCPM-o 4.5 into a front model and pairs it with a background agent.

Keep:

- **The unit format.** Each one-second unit is `[video] [audio] [task context] -> [control] [content]`. The control token (`listen`, `speak`, `interrupt`, `tool`) is predicted first, which separates whether to act from what to do.
- **The training recipe.** Train the language model and audio projection; freeze vision, resampler and speech. Learning rate 2e-6, control-token loss weighted 1.5, up to 128 past units and 16,384 tokens, samples that do not fit are dropped rather than cut. Code is in `minicpm_ft/`.
- **Train-and-serve alignment.** The same unit timeline, with frames chosen by capture time, is used in training and serving.
- **Task lifecycle** (`task_start`, `task_send`, `task_resolve`) for the optional long-task path, including permission prompts answered by voice.
- **Noise robustness data**: irrelevant video, bystander speech, echo.

Change:

- **The model must act itself.** In Gander's own GUI example (set a Photoshop stroke to 5 px) the model emits `task_start` at 5 s and the result arrives at 27 s. Skydive's model clicks directly. We add an `act` control whose content is the action.
- **Sub-second action units.** One decision a second is fine for talk, far too slow for clicking. While acting, the loop should be frame in, action out, as fast as the pipeline allows, with audio still arriving so the user can interrupt.
- **Screen resolution.** Gander serves screen frames as a single slice. Dense UIs need MiniCPM-o's sliced high-resolution mode, with tile caching to pay for it.
- **One GPU, one process.** Gander's release profile uses three GPUs (thinker, talker, speech recognition). Without speech output and with transcripts optional, it collapses to one.

Gander's 2.7M-example dataset is not released, so the action data has to come from elsewhere: AgentNet (22.6K desktop tasks with synchronized video and input events, MIT per its card) and CUA-Suite's VideoCUA (about 55 hours of 30 fps expert desktop video). Spoken instructions would be synthesized, as OpenSkydive did. Licences need checking on the dataset pages.

## 8. Latency budget (estimates for the 5090, to be replaced by measurements)

| Step | Estimate | Basis |
|---|---|---|
| Capture and resize on GPU | about 5 ms | Desktop duplication APIs |
| Vision encode, per slice | about 10 ms | llama.cpp-omni TensorRT figure on a 4090 |
| Prompt read, 64 tokens per slice | 5 to 15 ms | 5K to 12K tok/s |
| Decode a 10 to 12 token action | 40 to 60 ms | 200 to 300 tok/s; less with drafting |
| Execute input | under 5 ms | |
| **Changed-tile frame** | **about 70 to 100 ms** | 1 to 2 slices |
| **Full 1080p frame, 10 slices** | **about 150 to 250 ms** | |

That puts the 190 to 280 ms Skydive range within reach on paper, provided the model is trained for that cadence.

## 9. Phases

**Phase 0: baseline on the 5090.** Run stock MiniCPM-o 4.5 full-duplex through llama.cpp-omni and the PyTorch path. Record per-stage time at one slice and at full resolution. Run a zero-shot click test on a few hundred desktop screenshots. Done when the estimates in section 8 are replaced by real numbers and the capability gap has a number.

**Phase 1: harness.** Capture, model interface, executor, overlay, safety gates, with the model behind a swappable interface. OpenSkydive (Windows-first, Apache 2.0, already has a continuous mode for a local omni model) is the closest starting point. Done when the stock model can watch the screen, hear a request and answer on the overlay.

**Phase 2: teach it to act.** Extend Gander's unit format with `act`, convert AgentNet and VideoCUA into units with synthesized speech, LoRA on the 5090, evaluate on held-out data and a small set of real desktop tasks. Done when closed-loop tasks succeed at a rate worth optimizing.

**Phase 3: basalt-class speed.** Convert the language model to NVFP4 with basalt's quantizer, port it as a new architecture in a basalt fork modelled on the Gemma 4 port, add context eviction, embeddings input and a streaming session. Check quality against BF16 with basalt's own suite. Done when a changed-tile frame goes from capture to action in under 200 ms.

**Phase 4: long tasks (optional).** Gander-style delegation to a planner. Basalt can already serve a large planner on this machine with experts in the 128 GB of RAM.

Phases 1 and 3 can run in parallel once phase 0 is done. Phase 2 gates whether the project is useful at all.

## 10. Risks

1. **Capability.** A 9B model with a LoRA may plateau below usable accuracy on dense desktop UIs. Fallback: keep it as the live layer and add a small grounding model for the final click, as OpenSkydive does with Holo.
2. **Cadence.** The once-a-second rhythm is trained in. Sub-second action units may need more than a LoRA.
3. **Port cost.** The basalt port is weeks of C++/CUDA, and basalt moves fast (about 6.9K commits), so a fork drifts.
4. **Speech-driven control is weak in existing work.** OpenSkydive's local model completed 7 of 10 virtual tasks from typed commands and 3 of 10 from speech.
5. **Operating system.** Gander and sglang-omni are Linux-only; on Windows they need WSL2, while capture and input must be native.

## 11. Sources

- OpenAI, Meet Skydive: https://openai.com/index/meet-skydive/
- Basalt: https://github.com/jesdga95/basalt (docs/architecture/adding-a-model.md, docs/models/qwen38-27b.md, docs/running.md, docs/community/runs)
- Gander: https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent , https://arxiv.org/abs/2609.08977 , https://huggingface.co/Gander-Omni/Gander
- MiniCPM-o 4.5: https://huggingface.co/openbmb/MiniCPM-o-4_5 , https://arxiv.org/abs/2604.27393
- llama.cpp-omni: https://github.com/tc-mb/llama.cpp-omni
- sglang-omni profiling: https://github.com/sgl-project/sglang-omni/issues/3910
- Qwen3-Omni: https://github.com/QwenLM/Qwen3-Omni
- Fractalyze 5090 showcase: https://huggingface.co/Fractalyze/qwen3-omni-rtx5090-showcase
- Qwen3-Omni NVFP4: https://huggingface.co/shunyang90/Qwen3-Omni-30B-A3B-Instruct-NVFP4
- TensorRT-Edge-LLM omni guide: https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/examples/omni.html
- FocusGUI: https://arxiv.org/abs/2610.26203
- OpenSkydive: https://github.com/wr-web/openskydive
- open-skydive: https://github.com/rikinshah787/open-skydive
- AgentNet: https://huggingface.co/datasets/xlangai/AgentNet
- CUA-Suite: https://arxiv.org/abs/2603.24440
