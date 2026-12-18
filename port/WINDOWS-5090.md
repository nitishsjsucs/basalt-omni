# MiniCPM-o 4.5 in basalt: hand-off to the Windows RTX 5090 machine

Milestone M1 (text in, text out through basalt's normal serving path for arch `minicpmo`) as it stands on branch
`minicpmo-port`, and the steps that need the card. Written 2026-12-18 from a Linux cloud machine with no GPU.

Every item carries one of three marks:

- **[verified]** ran here and passed (Ubuntu 24.04, GCC 13.3, NVIDIA's CUDA 13.4.3 toolkit, no GPU).
- **[compiled]** compiles and links here with warnings as errors; has never run.
- **[needs the GPU]** can only be done on the card. Nothing in this state has run anywhere.

No C++/CUDA line of the port has executed on a GPU yet. The first GPU run is step 3 below.

## What was verified without a GPU

| What | Result | Mark |
| --- | --- | --- |
| Build, `-DBASALT_MODELS=minicpmo`, `-DWERROR=ON -DBUILD_TESTING=ON` | every step, no warning | [verified] |
| Build, `-DBASALT_MODELS="gemma4;minicpmo"`, same flags | every step, no warning; two compiler remarks, both in upstream's `gemma4/kernels/attn_mma.cu` | [verified] |
| `ctest -L cpu` | 130 of 132, and 131 of 133 with gemma4. The two failures are this machine's: `doctor_missing_model_line_test` (no NVIDIA driver; it also failed on the unmodified upstream baseline) and `platform_memory_test` (its memory-lock limit check, run as root in a container; upstream code the port does not touch) | [verified] |
| The model's CPU tests: `minicpmo_pack`, `minicpmo_adapter`, `minicpmo_vision_plan`, `minicpmo_wav`, `minicpmo_duplex`, `pretok_qwen2_test`, `tokenizer_test`, `model_registry_test`, `adapter_builtin_test`, `vram_reserve_test` | pass | [verified] |
| Server tests, `python -m pytest serve/tests` | 2,555 passed, 23 skipped, 0 failed (one timing test of upstream's failed once in four parallel runs and passes alone) | [verified] |
| Tools tests (the CI list) | pass (the one failure found, a missing `models.json` entry, is fixed). Once `bin/basalt` is built, 7 launcher tests start it and fail here on the missing NVIDIA driver; they pass or skip otherwise | [verified] |
| Converter tests, `python -m unittest discover -s tools/convert -p "test_*.py"` | 552 OK | [verified] |
| `tools/flags/gen.py --check`, `check_file_lines.py`, `check_model_layering.sh`, `check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh` | pass | [verified] |
| The converter on the real checkpoint (18.7 GB, every shard's SHA-256 checked) | FP8 pack 11,202,978,489 bytes in 68 s; `--mlp-nvfp4 --llm-only` 6,455,026,954 bytes in 351 s (4 cores) | [verified] |
| The engine's own reader on those packs (`open_pack`, `check_tensors`) | geometry as the contract states it; 652 of 652 tensors of the type, shape and size the loader reads | [verified] |
| The engine's memory dry run (`plan_memory`) on the FP8 pack, a 32 GiB card | weights 7.05 GiB, workspace 0.59 GiB, reserve 1.00 GiB, caches 5.65 GiB at the whole 40,960 context: fits | [verified] |
| The maths the tests hold the engine to, against Hugging Face transformers 4.51 `Qwen3ForCausalLM` | identical once the norms and rotary tables use float32 as transformers does; 5e-7 relative in float64 (`port/verify/qwen3_ref_check.py`) | [verified] |
| The real checkpoint and the real packs' weights on a CPU (`port/verify/pack_cpu_ref.py`) | the BF16 model answers the benchmark prompt sensibly; FP8 pack: mean KLD 0.0086, 30 of 32 top tokens the same; NVFP4-MLP pack: mean KLD 0.041, 30 of 32. 32 rows is a small sample | [verified] |
| Benchmark fixtures `data/bench/minicpmo/*.ids` against the real tokenizer | decode to the chat template's prompt, thinking off, and re-encode to the same ids | [verified] |
| M2, the slice plan and the position buckets (`minicpmo_vision_plan`, a ctest) | the checkpoint's processor over 1,076 sizes; torch's rule for sides of 1 to 128 patches | [verified] |
| M2, the vision tower and resampler on the CPU (`port/verify/vision_ref_check.py`) | against the checkpoint's own modules on the real weights: worst relative error 1.6e-5, resizes and slices included | [verified] |
| M2, the prompt a picture gets (`port/verify/image_prompt_check.py`) | the checkpoint processor's ids for one to three pictures | [verified] |
| M3, the audio modules on the CPU (`port/verify/audio_ref_check.py`) | against the checkpoint's own on the real weights: clips within 3e-6 relative; a 41.7 s WAV file (cut every 30 s) within 4e-6; a stream of 36 units within 1.6e-4, past the floor's switch, the buffer's slide and the encoder's reset | [verified] |
| M3, the WAV reader and resampler (`minicpmo_wav`, a ctest) and the prompt a sound clip gets (`port/verify/audio_prompt_check.py`) | every sample form; a tone kept to 1e-3 from 8 to 96 kHz; the checkpoint's ids for clips of 0.5 to 41.7 s | [verified] |
| M4, the duplex rules (`minicpmo_duplex`, a ctest) | against the checkpoint's own code: the sampler and a unit's write over 240 units, the window over 2,040 units (856 drops), a unit's feed order and decision point over 23 combinations of pictures, sound and text | [verified] |
| M4, the key rotation of a dropped range (`port/verify/rebase_check.py`) and the pack's duplex metadata | exact against freshly written keys; the real pack's 6,966 forbidden ids read by the engine's own reader | [verified] |
| M4, `GET /v1/duplex` (`serve/tests/test_duplex.py`, `port/verify/duplex_client.py`) | the WebSocket framing, the session's messages and a client's run against a scripted engine | [verified] |
| M4 on the card: the session (`minicpmo_duplex_session`), the runner (`minicpmo_duplex_run`), the engine's `LIVE` line | compile and link | [compiled] |
| Attention kernels at head width 128 (`minicpmo_kernels_parity`) | compiles and links | [compiled] |
| The whole model on a tiny pack against the checkpoint's maths (`minicpmo_model_ref`) | compiles and links | [compiled] |
| A Windows build (MSVC) | not tried: no Windows machine here | [needs the GPU machine] |

## 1. What the machine needs

- Windows 10 1903 or newer, x64; an NVIDIA driver of the R580 branch or newer.
- Visual Studio 2022 or newer with "Desktop development with C++" (MSVC 19.44 or newer), installed before CUDA.
- The CUDA 13 toolkit with its Visual Studio integration (13.4 is what compiled here; the project's floor is 13.0).
  `CUDA_PATH` must name it.
- CMake 3.30 or newer and Git. The build fetches uv itself and makes `.venv`.

## 2. Build

```bat
git clone -b minicpmo-port https://github.com/nitishsjsucs/basalt-omni
cd basalt-omni
cmake --workflow --preset release
```

That builds every model (long). This model alone, with its tests:

```bat
cmake --preset release -DBASALT_MODELS=minicpmo -DBUILD_TESTING=ON
cmake --build --preset release
```

**[needs the GPU machine]** The port has compiled only with GCC and nvcc on Linux. MSVC may refuse something GCC took;
send the first error and it gets fixed. Warnings are not errors on Windows.

## 3. Tests on the card

```bat
bin\basalt.exe doctor
ctest --test-dir build -C Release -L cpu -j 8 --output-on-failure
ctest --test-dir build -C Release -L gpu -R minicpmo --output-on-failure
```

**[needs the GPU]** The last line runs the three programs that decide whether the port is right:

- `minicpmo_kernels_parity`: the attention kernels against a reference in double (prepared queries, cached keys and values,
  decode attention with short and chunked key runs, a batch of two conversations bitwise equal to each alone, prompt
  attention split anywhere bitwise equal). It ends `all ok` and prints microbench lines; keep those.
- `minicpmo_model_ref`: the whole model through the adapter on a tiny pack, FP8 and NVFP4, against the checkpoint's maths,
  and far from each mistake that still gives plausible text. It ends `all ok`.
- `minicpmo_duplex_session`: a duplex session on a tiny pack against the same tokens and rows read by plain decode windows
  with the same ranges dropped, bit for bit, and each spoken token's kept state against a plain window's. It ends `all ok`.

If one fails, its `FAIL` lines name what: a failure of "the cached values: bitwise the projections' fp16" means values are
being normed; "not those of 'no attention scale'" or "'the scale twice'" the scale fold; "'adjacent rotary pairs'" or
"'rotary base 1e4'" the rotation; "'no final norm'" or "'the embedding as the head'" the head. Send the output.

## 4. Convert the checkpoint

```bat
uv tool run --from huggingface-hub hf download openbmb/MiniCPM-o-4_5 --local-dir MiniCPM-o-4_5
.venv\Scripts\python tools\convert\convert.py --checkpoint MiniCPM-o-4_5 --out models\MiniCPM-o-4.5.basalt
.venv\Scripts\python tools\convert\convert.py --checkpoint MiniCPM-o-4_5 --mlp-nvfp4 --out models\MiniCPM-o-4.5-NVFP4.basalt
```

**[verified]** on Linux with the real checkpoint (sizes in the table above; with every module the NVFP4 pack is 8.8 GB).
The download also brings `assets/token2wav` (1.2 GB, for speech out later). Start with the FP8 pack: it is closer to the
BF16 model and the card has the room.

## 5. First light

```bat
bin\basalt.exe --model models\MiniCPM-o-4.5.basalt --gpu-plan
bin\basalt.exe --model models\MiniCPM-o-4.5.basalt --tokens-file data\bench\minicpmo\conv.ids --max-new 32 --greedy
```

**[needs the GPU]** The second line reads the benchmark prompt ("Explain how a B-tree differs from an LSM tree...") and
writes 32 tokens greedily. The BF16 checkpoint, computed on a CPU, continues it with these ids
(`port/verify/cpu_ref_conv.json`):

```
95456,0,5692,748,264,2797,16148,315,279,11799,1948,425,2385,7858,323,90474,12408,11,3156,448,6439,10295,369,1817,382,44364,565,425,12,6533,271,14374
```

"Certainly! Here's a clear explanation of the differences between B-trees and LSM trees, along with worked examples for
each." then a rule and "## B-Tree". The pack's weights in exact arithmetic part from them at token 28 (FP8) and token 2
(NVFP4), so the engine should give the same opening and may part late; a first token that is not `Certainly`, or text that
is not about B-trees, is a bug. Then the server:

```bat
bin\basalt.exe serve models\MiniCPM-o-4.5.basalt --max-context 16384 --reasoning-effort none
curl -sS http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the word ready.\"}],\"max_tokens\":32}"
```

`--reasoning-effort none` makes the server's default the checkpoint's own (`chat()` thinks only when asked): see
[decisions](#decisions-and-known-gaps). Then the benchmark, whose numbers go into `docs/models/minicpmo.md`:

```bat
bin\basalt-bench.exe --model models\MiniCPM-o-4.5.basalt
```

## 5b. A picture (M2)

```bat
bin\basalt.exe serve models\MiniCPM-o-4.5.basalt --max-context 16384 --reasoning-effort none --vision dynamic
```

then a chat request with an `image_url` part (a `data:` URL or a local path). **[needs the GPU]** for the last step only:
the text model reading the rows. Everything before it is **[verified]** on a CPU against the checkpoint's own code: the
slice plan over 1,076 sizes, the position buckets, the tower and the resampler on the real weights (worst relative error
1.6e-5; `port/verify/vision_ref_check.py`), and the prompt's layout against the checkpoint's processor and tokenizer
(`port/verify/image_prompt_check.py`). The pack must be converted from this branch: it names the tokens around a picture's
rows (`minicpmo.vision.*`) and the tokens a duplex session never draws (`minicpmo.duplex.forbidden_tokens`). The encoder runs on the CPU for now, seconds a picture or slice (a full-HD screenshot is an
overview and eight slices): correct first, the card's encoder next ([design](designs/M2-vision.md)).

## 5c. A sound clip (M3)

The same server; a chat request with an `input_audio` part (`{"data": BASE64, "format": "wav"}`) or an `audio_url` part.
**[needs the GPU]** for the text model reading the rows; the WAV reader, the encoder and the prompt's ids are
**[verified]** on a CPU (the table above). The reply is written in the speech span, as the checkpoint answers audio.

## 5d. A duplex session (M4)

On the card alone first, then through the server:

```bat
build\Release\minicpmo_duplex_session_test.exe
python port\verify\duplex_run.py models\MiniCPM-o-4.5.basalt speech.wav build\Release\minicpmo_duplex_run.exe
bin\basalt.exe serve models\MiniCPM-o-4.5.basalt --max-context 16384 --vision dynamic
python port\verify\duplex_client.py speech.wav
```

**[needs the GPU]**, all four. The first holds a session on a tiny pack to the same reads by plain decode windows, bit
for bit. The second plays a 16 kHz WAV file to a session on the real pack, a unit a second, and prints what each unit
wrote and its time: the model should listen while the file speaks and answer after a question. The last two do the same
through `GET /v1/duplex` (`--mic` for the microphone, with the `sounddevice` package). **[verified]** on a CPU: the
unit's rules and sampler and the window against the checkpoint's own code, the audio rows, the WebSocket route against a
scripted engine. **[compiled]**: everything that touches the card, and the engine's `LIVE` line.

## 6. Quality against the BF16 model

`basalt-bench --quality` scores a pack against a stored BF16 reference ([quality suite](../docs/precision/quality-suite.md)).
The reference is built once with vLLM, which runs on Linux: use WSL2 on the same machine (the card is visible there).

```sh
# in WSL2, from the repository
python3 tools/quality_suite/minicpmo_llm.py MiniCPM-o-4_5 MiniCPM-o-4_5-llm      # the language model as a Qwen3 checkpoint
pip install vllm transformers pandas safetensors numpy
# the six datasets: the hf download lines of docs/precision/quality-suite.md, into data/
python3 tools/quality_suite/gen.py --model MiniCPM-o-4_5-llm --data data --out work --smoke     # two conversations a kind first
python3 tools/quality_suite/gen.py --model MiniCPM-o-4_5-llm --data data --out work
python3 tools/quality_suite/extract.py work/corpus.jsonl work/ref.safetensors --model MiniCPM-o-4_5-llm
python3 tools/quality_suite/slim_ref.py work/ref.safetensors work/ref_assistant.safetensors --roles 1
```

```bat
bin\basalt-bench.exe --model models\MiniCPM-o-4.5.basalt --quality work\ref_assistant.safetensors --smoke
bin\basalt-bench.exe --model models\MiniCPM-o-4.5.basalt --quality work\ref_assistant.safetensors
```

**[needs the GPU]** The exporter and the Qwen3 chat markup were checked on a CPU against the real tokenizer and template
(a conversation built turn by turn carries the template's markup; the assistant rows are exactly the generated tokens); the
vLLM runs were not. For scale, the tree's other FP8 dense model (Gemma 4 12B) scores mean KLD 0.0126 and top-1 97.3% on the
full set. A mean KLD many times that, or top-1 under 90%, points at the engine and not at the weights' rounding, which the
CPU run above bounds near 0.009 (FP8) and 0.04 (NVFP4) on its small sample. Report mean KLD, top-1 and the PPL ratio with
their error bars; they go into `docs/precision/minicpmo.md`.

## Decisions and known gaps

- **Thinking default.** The server follows the checkpoint's template, which thinks unless told not to; the checkpoint's own
  `chat()` passes thinking off by default. `--reasoning-effort none` (or `reasoning_effort: "none"` in a request) gives
  the checkpoint's default. Left as the template has it, as for every model in the tree; say if the default should flip.
- **Sampling defaults.** The pack carries `generation_config.json`'s (temperature 0.6, top-k 20, top-p 0.95); the
  checkpoint's `chat()` overrides them with 0.7, 100, 0.8 and a repetition penalty of 1.02.
- **Unicode.** The checkpoint's tokenizer composes text (NFC) before splitting. The server composes a rendered chat prompt;
  raw completions, a reply the request begins, the tokenize routes and the engine's own tokenizer do not, so decomposed
  characters there get other ids. Closing it means NFC in both tokenizers at once (they are checked against each other).
- **No `--kv`.** fp16 caches only: values are not normed, so a unit-scale FP8 cell has no fixed range.
- **No drafter**, so decode is one token a window. Speed work is M6.
- **Not measured:** speed, parallel slots (`--max-running`), sleep and wake, the NVFP4 pack's dry run (it asks the card for
  its SM count).
- **Images** run their encoder on the CPU for now (step 5b); the card's encoder and its parity program are the rest of M2.
- **Audio** clips are WAV only and their encoder runs on the CPU, which is fast enough to stay there (step 5c).

## Where each milestone stands

| | State |
| --- | --- |
| M1 text | done as far as a machine without a GPU can take it; steps 2 to 6 above are the rest |
| M2 vision in | the plan, the CPU encoder, the engine's image path and the server's dialect are in and checked on a CPU; pictures work with `--vision dynamic`, slowly. To do: the encoder on the card with a parity program against the CPU one ([design](designs/M2-vision.md)) |
| M3 audio in | the CPU encoder (clips and live units), the WAV reader, the engine's media hook and the server's audio part are in and checked on a CPU; sound clips work with `--vision dynamic`. Optional: the encoder on the card ([design](designs/M3-audio.md)) |
| M4 duplex | built end to end ([design](designs/M4-duplex.md)), text out. Checked on a CPU: the unit's rules and sampler (240 units) and the window (2,040 units) against the checkpoint's own code; the WebSocket route against a scripted engine. Compiled only: the session on the card (`minicpmo_duplex_session`), the range drop's key rotation (a parity case), the engine's `LIVE` line. Step 5d is its first run. Live video needs the vision encoder on the card |
| M5 speech out | designed ([design](designs/M5-M6.md)). In and compiled: the engine's side, each spoken token's final-norm state out of a duplex unit. To do: the talker (the audio-token model and token2wav in a sidecar) and its checks |
| M6 speed | designed ([design](designs/M5-M6.md)); it starts from measurements on the card |

## Reproducing the CPU checks

```sh
python3 port/verify/qwen3_ref_check.py                              # torch, transformers 4.51, numpy
python3 port/verify/pack_cpu_ref.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt --json out.json    # about 20 minutes, 15 GB RAM
python3 port/verify/vision_ref_check.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt build/minicpmo_vision_ref
python3 port/verify/audio_ref_check.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt build/minicpmo_audio_ref
python3 port/verify/image_prompt_check.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt                # tokenizers
python3 port/verify/audio_prompt_check.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt                # tokenizers, jinja2
```

The two `_ref` tools are built with `-DBUILD_TESTING=ON`; the checks also need Pillow.
