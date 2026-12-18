# Hand-off to the agent on the RTX 5090

Written 2026-12-18 against commit `ffd4a2ef` of branch `minicpmo-port`. Read this file to the end before you run anything.

You are taking over a port of OpenBMB's MiniCPM-o 4.5 into this fork of the basalt inference engine. It was built on
machines that have no NVIDIA GPU. **No C++/CUDA line of the port has run on a GPU, and nothing in it has been compiled
with MSVC.** You are the first agent with the card. Your work is three phases, in this order:

- **Phase A: prove what is built.** Build it on Windows, run it on the card, compare it with references that already
  exist. Ten steps, each with a pass condition.
- **Phase B: build what is missing.** The vision encoder on the card, speed, speech out, a few small gaps.
- **Phase C: the project the port serves.** An open equivalent of OpenAI's Skydive. Designed, not started; it waits for
  the user.

## Why this exists

The user wants an open-source system shaped like OpenAI's Skydive (launched 2026-12-14): one model that watches the screen
as live video, hears the user's voice as audio, and operates the computer, with the user able to interrupt by voice at
any moment. The model chosen for the live layer is MiniCPM-o 4.5, because it is natively full-duplex (it decides every
second whether to listen or speak), fits a 32 GB card with room to spare, and can be fine-tuned on one. The engine chosen
is basalt, because it is built for exactly this card. Basalt had no omni model, no audio input and no live session, so
this fork adds them. The full reasoning, the alternatives rejected and the target architecture are in
[port/open-skydive-plan.md](port/open-skydive-plan.md); read it when a design choice here looks arbitrary.

```
screen ──► vision encoder ──┐
mic ─────► audio encoder ───┼──► MiniCPM-o 4.5 on this fork (the live layer: hears, watches, reacts, acts)
typed text ─────────────────┘        │                        ▲
                                     ▼                        │ plan, corrections
                     listen · speak · act · delegate ──► a larger planner (Phase C, not built)
```

The user's words for the port: "create a custom version of basalt that will support minicpm-o completely, do whatever it
takes". Complete means text, pictures, sound, the full-duplex session and speech out.

## Ground rules

- **The repository's rules bind you.** [AGENTS.md](AGENTS.md) and [CONTRIBUTING.md](CONTRIBUTING.md) in full: design
  before code, reuse shared code, flag odd numbers, new commits only (no amend, no force-push).
- **Marks.** Every claim about the port carries one mark. Keep them honest: they are the whole value of this hand-off.
  - `[verified]`: ran and passed on a machine without a GPU, against the checkpoint's own code or weights.
  - `[compiled]`: compiles and links with GCC and nvcc on Linux; has never run.
  - `[card]`: ran and passed on the RTX 5090. Nothing carries this mark yet. Only you can give it.
  - `[unwritten]`: designed, no code.
- **Evidence makes a mark.** A step is `[card]` when its output is saved under `port/runs/` and its row in the ledger,
  [port/VERIFIED.md](port/VERIFIED.md), names that file. A run you watched and did not save is not evidence.
- **Phase A is a gate.** A step starts when the steps in its "Needs" column are green. A red step is your work until it
  is green or until you can name why it cannot be: then stop and report.
- **Fix at the cause.** A reference test that fails names a bug in the engine. Change the engine; leave the test, its
  tolerance and its reference alone unless you can show the reference is wrong, and then say so in the report.
- **Git.** The remote `origin` is the user's fork, `nitishsjsucs/basalt-omni`, public since 2026-12-18; the branch is
  `minicpmo-port`. Everything pushed is published: ask the user which git identity to commit with (its email becomes
  public), and write run records with paths relative to the repository, free of user names, machine names and tokens.
  Ask the user once whether you may push to `origin` in your session; until they say yes, commit locally. Upstream is
  `jesdga95/basalt`: this fork sends it nothing, neither pushes nor pull requests nor issues. No pack and no weight is
  published anywhere without the user's word.
- **Problems you find and do not fix** become one markdown file each under `.scratch/minicpmo-port/` (the user's issue
  convention), with one label on its first line: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human` or
  `wontfix`. Commit them.
- **Stay inside the port.** The user did not ask for changes to other models, for new tools or for upstream fixes. If
  shared code must change for Windows, make the smallest change and list it in your report.

## The machine

| | |
| --- | --- |
| GPU | Gigabyte RTX 5090 Windforce, 32 GB (Blackwell, sm_120) |
| RAM | 128 GB DDR5, four sticks, running at 3200 MHz |
| Disk | Crucial PCIe Gen5 NVMe, about 14 GB/s |
| OS | Windows (the version is not recorded here: write it into your first run record) |

RAM speed barely matters for this model: every weight sits on the card. RAM holds the token embedding (1.2 GB) and, until
Phase B, the vision and audio encoders.

Disk you will need, about 70 GB: the checkpoint 18.7 GB, its speech assets 1.2 GB, the FP8 pack 11.2 GB, the NVFP4 pack
8.8 GB, the build tree, and for step A9 a WSL2 distribution with vLLM and six small datasets.

## State at hand-off

| Milestone | What it is | State |
| --- | --- | --- |
| M1 text | the language model (a Qwen3 decoder, 36 layers) through basalt's normal serving path | built. `[verified]` everything a CPU can check; `[compiled]` everything that touches the card |
| M2 vision in | pictures, as the checkpoint's processor and vision modules feed them | slice plan, CPU encoder, engine path, server dialect: `[verified]`. The encoder on the card: `[unwritten]`. Pictures work, seconds per slice |
| M3 audio in | sound clips and live sound, 10 rows a second | CPU encoder (clips and live units), WAV reader, engine hook, server part: `[verified]`. WAV only |
| M4 duplex | the full-duplex session: one unit a second, listen or speak, sliding window | rules, sampler, window, WebSocket route: `[verified]`. The session on the card, the key rotation kernel, the engine's `LIVE` line: `[compiled]`. Text out only |
| M5 speech out | the talker: audio-token model and token2wav | engine side (each spoken token's hidden state) `[compiled]`. The talker: `[unwritten]` |
| M6 speed | drafting, card encoders, tile cache | `[unwritten]`. It starts from your measurements |
| Skydive layer | screen capture, actions, executor, overlay, planner | `[unwritten]`: Phase C |

Each `[verified]` row, with its numbers, who ran it and how to run it again, is in the ledger:
[port/VERIFIED.md](port/VERIFIED.md). The whole CPU side was run by one cloud agent; a second machine re-ran the build,
the CPU tests, the converter tests, the server tests, the tools tests and the lint scripts and got the same results
([port/runs/2026-12-18-recheck/README.md](port/runs/2026-12-18-recheck/README.md)). **The checks that need the real
18.7 GB checkpoint were run once, by the cloud agent alone.** Step A4 runs them a second time.

## Phase A: prove what is built

| Step | Proves | Needs |
| --- | --- | --- |
| A0 | the machine can build and run basalt | nothing |
| A1 | the port compiles with MSVC | A0 |
| A2 | the CPU tests pass on Windows | A1 |
| A3 | the kernels, the model and the duplex session are right on the card | A1 |
| A4 | the converter gives the same packs on Windows, and the checkpoint checks repeat | A1 |
| A5 | the real model gives the reference's tokens | A3, A4 |
| A6 | chat, pictures and sound clips work through the server | A5 |
| A7 | the duplex session runs in real time and outlives its window | A5 |
| A8 | speed, measured | A5 |
| A9 | quality against the BF16 model | A5 |
| A10 | the shared code the port touched did not break another model | A1 |

Save every step's output under `port/runs/<date>-<step>/` as `.txt` (the repository ignores `*.log`). See
[Reporting](#reporting).

### A0. The machine

```bat
winver
nvidia-smi
cmake --version
git --version
echo %CUDA_PATH%
```

Install what is missing: an NVIDIA driver of the R580 branch or newer; Visual Studio 2022 or newer with "Desktop
development with C++" (MSVC 19.44 or newer), installed before CUDA; the CUDA 13 toolkit with its Visual Studio integration
(13.4 is what the port compiled with on Linux; the project's floor is 13.0); CMake 3.30 or newer; Git. Sources:
[port/RESOURCES.md](port/RESOURCES.md#toolchain). Installing software is a change to the user's machine: ask before each
installer.

**Done when** `nvidia-smi` shows the RTX 5090 with 32 GB, and all five commands answer with versions at or above those
floors.

### A1. Build with MSVC

```bat
git clone -b minicpmo-port https://github.com/nitishsjsucs/basalt-omni
cd basalt-omni
cmake --preset release -DBASALT_MODELS=minicpmo -DBUILD_TESTING=ON
cmake --build --preset release
bin\basalt.exe doctor
```

The repository is public: cloning needs no sign-in, pushing does. The preset uses Visual Studio's generator and
needs no Developer prompt ([docs/platforms.md](docs/platforms.md#building-on-windows)). The build fetches uv and makes
`.venv` itself.

This is the port's first MSVC compile, so expect errors. A scan of the new C++ found none of the usual Windows breakers:
no POSIX headers, no `long` file offsets, files opened through `platform::open_file_utf8` in binary mode. What is left is
what only MSVC's front end reports. Fix each at its line, keep the fix valid for GCC (C++ the other models in the tree
already use is safe), and commit the fixes one topic a commit.

**Done when** the build ends with 0 errors, `bin\basalt.exe`, `bin\basalt-bench.exe` and `bin\basalt-vision.exe` exist,
`basalt doctor` reports no error, and the full MSVC error list you fixed is saved in the run record.

**If red and it is not a compile error** (the configure refuses the toolkit, the generator, the integration): the
configure prints one line naming what is missing. [docs/building.md](docs/building.md) explains each.

**A second route to the card, if MSVC costs more than an hour or two:** WSL2. The Linux build is the one that is proven
to compile, basalt supports WSL2 ([docs/platforms.md](docs/platforms.md#wsl2)), and the card is visible there. Build in
WSL2 (Ubuntu 24.04, GCC 13, the CUDA 13 toolkit, `cmake --preset release -DBASALT_MODELS=minicpmo -DBUILD_TESTING=ON`)
and run A3 there first. That separates "the logic is wrong on a GPU" from "MSVC refused something". The Windows build
remains owed: the user runs Windows.

### A2. CPU tests on Windows

```bat
ctest --test-dir build -C Release -L cpu -j 8 --output-on-failure
```

On Linux the count was 130 of 132 passing, and the two failures were the machine's (no NVIDIA driver; a memory-lock
limit inside a container). On this machine both of those causes are gone.

**Done when** every test passes, or each failure is shown to fail the same way on unmodified upstream
([how to get upstream](#git-history-and-upstream)). The port's own CPU tests must all pass: `minicpmo_pack`,
`minicpmo_adapter`, `minicpmo_vision_plan`, `minicpmo_wav`, `minicpmo_duplex`, `pretok_qwen2_test`, `tokenizer_test`,
`model_registry_test`, `adapter_builtin_test`, `vram_reserve_test`.

If tests cannot create their fixtures, point `TEMP` and `TMP` into the build tree.

### A3. The three programs that decide whether the port is right

```bat
ctest --test-dir build -C Release -L gpu -R minicpmo --output-on-failure
```

This is the first time any of this code runs. Three programs, each ending `all ok`:

| Program | Holds the engine to |
| --- | --- |
| `minicpmo_kernels_parity` | a reference in double for the attention kernels at head width 128: prepared queries, cached keys and values, decode attention with short and chunked key runs, a batch of two conversations bitwise equal to each alone, prompt attention split anywhere bitwise equal. It also prints microbench lines: keep them |
| `minicpmo_model_ref` | the checkpoint's maths, for the whole model through the adapter on a tiny pack, FP8 and NVFP4; and it must be far from each mistake that still gives plausible text |
| `minicpmo_duplex_session` | plain decode windows: a duplex session on a tiny pack must give the same tokens and rows, bit for bit, with the same ranges dropped; and each spoken token's kept state must equal a plain window's |

A test that exits 77 was skipped (no usable GPU): that is red here, not green.

**Done when** all three end `all ok` and their full output is saved.

**If red**, the `FAIL` lines name the cause:

| The FAIL line says | The bug is in |
| --- | --- |
| "the cached values: bitwise the projections' fp16" | values are being normed; they must be stored as projected |
| "not those of 'no attention scale'" or "'the scale twice'" | the 1 / sqrt(128) fold into the query norm's weights (`model.cpp`) |
| "'adjacent rotary pairs'" or "'rotary base 1e4'" | the rotation: pairs are dims i and i + 64, base 1,000,000 |
| "'no final norm'" or "'the embedding as the head'" | the head: the final norm, then the head's own rows (`output.weight`), which are not the embedding |

The kernels are in `src/models/minicpmo/kernels/`, their interface in `include/basalt/models/minicpmo/kernels.hpp`, the
layer loop in `src/models/minicpmo/session_forward.cpp`. The Gemma 4 port (`src/models/gemma4/`) is the skeleton this one
was built from and is known to run: diff against it when a kernel misbehaves. The architecture the kernels must compute is
in [docs/models/minicpmo.md](docs/models/minicpmo.md#architecture) and, tensor by tensor, in
[port/notes/CONTRACT.md](port/notes/CONTRACT.md).

### A4. Convert the checkpoint

```bat
uv tool run --from huggingface-hub hf download openbmb/MiniCPM-o-4_5 --revision fb09628e98b1f55d8d5b863e0eccfcdd11bff499 --local-dir MiniCPM-o-4_5
.venv\Scripts\python tools\convert\convert.py --checkpoint MiniCPM-o-4_5 --out models\MiniCPM-o-4.5.basalt
.venv\Scripts\python tools\convert\convert.py --checkpoint MiniCPM-o-4_5 --mlp-nvfp4 --out models\MiniCPM-o-4.5-NVFP4.basalt
```

The revision is the one Hugging Face served on 2026-12-18 (last changed 2026-11-09). If `uv` is not on `PATH`, install it
or use the copy the build downloaded into `build\`. The download also brings `assets/token2wav` (1.2 GB), which Phase B
needs for speech out. Packs made before commit `a79e1976` are refused by the duplex session: convert from this branch.

| Pack | Expected size | Measured on Linux |
| --- | --- | --- |
| FP8 (no flag) | 11,202,978,489 bytes | 68 s, 4 cores |
| `--mlp-nvfp4` | about 8.82 GB | not timed with every module |
| `--mlp-nvfp4 --llm-only` | 6,455,026,954 bytes | 351 s, 4 cores |

Then repeat the checks that only one machine has run: the block "These need the checkpoint" in
[port/VERIFIED.md](port/VERIFIED.md#running-the-cpu-checks-again). They need a Python environment of their own with
torch, transformers 4.51, safetensors, tokenizers, jinja2, numpy and Pillow (keep it out of `.venv`), and the two `_ref`
tools from the build. `pack_cpu_ref.py` takes about 20 minutes and 15 GB of RAM.

**Done when** both packs exist, the FP8 pack is exactly 11,202,978,489 bytes, each conversion's last lines are saved,
and each of the seven check scripts exits 0 with numbers that agree with its row in the ledger (FP8 mean KLD 0.0086,
vision worst relative error 1.6e-5, audio within 1.6e-4). A different byte count or a different number is odd: the
conversion and the checks are deterministic. Explain it before going on.

### A5. First light

```bat
bin\basalt.exe --model models\MiniCPM-o-4.5.basalt --gpu-plan
bin\basalt.exe --model models\MiniCPM-o-4.5.basalt --tokens-file data\bench\minicpmo\conv.ids --max-new 32 --greedy
```

The first line is the memory dry run. On a 32 GiB card the CPU-side plan gave: weights 7.05 GiB, workspace 0.59 GiB,
reserve 1.00 GiB, caches 5.65 GiB at the whole context of 40,960. It should say the model fits.

The second line reads the benchmark prompt ("Explain how a B-tree differs from an LSM tree...") and writes 32 tokens
greedily. The BF16 checkpoint, computed on a CPU, continues it with these ids ([port/verify/cpu_ref_conv.json](port/verify/cpu_ref_conv.json)):

```
95456,0,5692,748,264,2797,16148,315,279,11799,1948,425,2385,7858,323,90474,12408,11,3156,448,6439,10295,369,1817,382,44364,565,425,12,6533,271,14374
```

That is "Certainly! Here's a clear explanation of the differences between B-trees and LSM trees, along with worked
examples for each.", a rule, then "## B-Tree". The packs' weights, in exact arithmetic on a CPU, part from the BF16 ids at
token 28 (FP8) and at token 2 (NVFP4-MLP). The engine rounds activations too, so it may part a little earlier.

**Done when**, for the FP8 pack, the first token is `95456` ("Certainly"), at least the first 16 ids equal the
reference, and the text is about B-trees; and for the NVFP4 pack the text is a fluent answer about B-trees. Save both
outputs with the index of the first differing token.

**If red:** a wrong first token or text off the subject is an engine bug, not rounding. A3 was green, so look at what A3
does not cover: the real pack's load (`src/models/minicpmo/model.cpp`, `pack.cpp`), FP8 scales, the prompt-chunk path
against the decode-window path (a read of up to 16 tokens runs as decode windows, a longer one as prompt chunks:
[docs/precision/minicpmo.md](docs/precision/minicpmo.md)). `port/verify/pack_cpu_ref.py` computes the same continuation
from the pack's own weights on a CPU (about 20 minutes, 15 GB of RAM): it tells you whether the pack or the engine is
wrong.

### A6. Chat, a picture, a sound clip

```bat
bin\basalt.exe serve models\MiniCPM-o-4.5.basalt --max-context 16384 --reasoning-effort none --vision dynamic
curl -sS http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the word ready.\"}],\"max_tokens\":32}"
```

`--reasoning-effort none` gives the checkpoint's own default (its `chat()` thinks only when asked);
`--vision dynamic` stages the vision and audio modules. Then, through `/v1/chat/completions`:

| Request | Pass |
| --- | --- |
| the line above | the reply is "ready" |
| the same with `"stream": true` | chunks arrive, the same text |
| a question with `"reasoning_effort": "high"` | the reply carries the model's thinking, then an answer |
| a tool-calling request (one function, a question that needs it) | a `tool_calls` entry whose arguments parse as JSON; the follow-up with the tool's result gets a plain answer |
| an `image_url` part holding `MiniCPM-o-4_5\assets\highway.png` as a base64 `data:` URL, "What is in this picture?" | a description that matches the picture (look at it yourself) |
| an `image_url` part, the same way: a 1920 x 1080 screenshot with readable text, "What does the title bar say?" | the text read correctly. The picture costs 595 tokens (an overview and 4 x 2 slices) |
| an `input_audio` part (`{"data": BASE64, "format": "wav"}`): a WAV of someone asking a question | an answer to the spoken question |

Pictures run their encoder on the CPU for now: a 1080p screenshot is nine slices at seconds each. Slow is expected here;
wrong is not. Audio is WAV only; a question recorded with the Windows voice recorder and saved as WAV will do.

**Done when** all seven rows pass and each request and reply is saved. Record the wall time of the two picture
requests: it is the "before" number for B1.

### A7. The duplex session

```bat
python port\verify\duplex_run.py models\MiniCPM-o-4.5.basalt speech.wav PATH\TO\minicpmo_duplex_run.exe
python port\verify\duplex_run.py models\MiniCPM-o-4.5.basalt long.wav PATH\TO\minicpmo_duplex_run.exe --context 2048
bin\basalt.exe serve models\MiniCPM-o-4.5.basalt --max-context 16384 --vision dynamic
python port\verify\duplex_client.py speech.wav
python port\verify\duplex_client.py --mic
```

Find the runner with `where /r build minicpmo_duplex_run.exe`. Use `.venv\Scripts\python`; `--mic` needs the
`sounddevice` package. `speech.wav`: 16 kHz mono 16-bit, a spoken question followed by about ten seconds of silence, so
the model has units in which to answer. `long.wav`: any speech of three minutes or more.

Each printed unit shows whether the model listened or spoke, what it wrote, its time in ms, the session's length in
positions and how many were dropped. An audio-only listening unit costs 13 positions.

| Check | Pass |
| --- | --- |
| line 1: the model listens while the file speaks | units during the question say `listen` |
| line 1: it answers | after the question, units speak, the text answers the question, and a turn ends |
| line 1: real time | every unit's `ms` is under 1,000 (a unit is one second of sound). Report the median and the worst, for listening and for speaking units |
| line 2: the window | `--context 2048` lowers the window's two limits (the tool's first line prints them: "the window H down to L positions"). `dropped` becomes non-zero, the session goes on, and what the model writes after the drop is still sensible |
| lines 3 and 4: the server route | the same behaviour through `GET /v1/duplex` |
| line 5: the microphone | you (or the user) ask a question aloud and get an answer on screen |
| a 15-minute session through the server | card memory in `nvidia-smi` is flat after the first minute; no error; units still under 1,000 ms at the end |

**Done when** all seven rows pass with their output saved. The microphone row needs a person: if nobody is at the
machine, mark it "needs the user" and go on.

**If red:** the session on a tiny pack is A3's third program, so the rules and the bit-exactness are already proven. Look
at what only the real pack and real audio exercise: the CPU audio encoder's speed (a fraction of a second is expected),
the `LIVE` line (`src/models/minicpmo/session_live.cpp`, `src/program/serve/commands.cpp`), the server's route
(`serve/duplex.py`, `serve/models/minicpmo_duplex.py`). The design and the reasons are in
[port/designs/M4-duplex.md](port/designs/M4-duplex.md).

### A8. Speed

```bat
bin\basalt-bench.exe --model models\MiniCPM-o-4.5.basalt
bin\basalt-bench.exe --model models\MiniCPM-o-4.5-NVFP4.basalt
```

Run each three times, from the repository root, with nothing else on the card. Nothing has been measured, so there is
no expected value. One estimate, from memory traffic alone and no more than that: a decoded token reads every weight once
(7.05 GiB FP8, about 5.2 GB with the NVFP4 MLP), and the card moves about 1.8 TB a second, so one-token decode cannot
much exceed 230 tokens a second for FP8 or 340 for NVFP4. Basalt's own community run on this card for a model three times
the size (Qwen3.8-27B, NVFP4) reads prompts at 12,715 tokens a second. Decode far below 100 tokens a second, decode above
those ceilings, prompt reading slower than that 27B model, or runs that differ by more than a few percent are odd:
find the cause before you report the number.

**Done when** both packs have three runs each saved, the spread is stated, and the numbers are written into
[docs/models/minicpmo.md](docs/models/minicpmo.md) in place of its "Not measured" section.

### A9. Quality against the BF16 model

The reference is built once with vLLM, which runs on Linux: use WSL2 on the same machine.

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
bin\basalt-bench.exe --model models\MiniCPM-o-4.5-NVFP4.basalt --quality work\ref_assistant.safetensors
```

The exporter and the Qwen3 chat markup were checked on a CPU; the vLLM runs were not. For scale: the tree's other FP8
dense model (Gemma 4 12B) scores mean KLD 0.0126 and top-1 97.3% on the full set; this model's weights alone, on a CPU
sample of 32 rows, cost mean KLD 0.0086 (FP8) and 0.041 (NVFP4-MLP).

**Done when** both packs have mean KLD, top-1 agreement and the PPL ratio with their error bars, saved and written into
[docs/precision/minicpmo.md](docs/precision/minicpmo.md). No bar is set for this model yet; judge the numbers by the
scale above. FP8 near Gemma 4's figures is what a correct engine gives. A mean KLD several times the CPU figure (above
about 0.05 for FP8), or top-1 under 90%, points at the engine and not at the weights' rounding: treat it as red and go
back to A5's diagnosis.

### A10. The other models still work

The port changed shared code: the serve loop (a `LIVE` line), `include/basalt/model/adapter.hpp`, the tokenizer (a new
pre-tokenizer, one shared helper), the server (audio parts, the duplex route, image sources), the converter's dispatch.
The list is in [port/README.md](port/README.md#what-the-port-changed-outside-its-own-folders).

```bat
cmake --preset release -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build --preset release
ctest --test-dir build -C Release -L cpu -j 8 --output-on-failure
ctest --test-dir build -C Release -L gpu --output-on-failure
uv sync --locked --inexact --group test
.venv\Scripts\python -m pytest serve\tests -n auto --dist worksteal -q
```

**Done when** the all-models build has 0 errors and every failing test, if any, is shown to fail the same way on
unmodified upstream. GPU tests that need a pack you do not have skip with code 77: list them as skipped.

## Phase B: build what is missing

Start B only when Phase A is green or its remaining red steps are reported. Each item has a design note; read it first,
then the similar code it names. Order by what unblocks the goal.

### B1. The vision encoder on the card

Why first: a live screen is impossible while a slice costs seconds. Design:
[port/designs/M2-vision.md](port/designs/M2-vision.md), section "What remains: step 3". Write
`src/models/minicpmo/vision/encoder.cu` on the device kernels of `src/vision/vision_kernels.cuh`, driven as
`src/models/gemma4/vision_encoder.hpp` drives its own. What this model adds: the position table looked up by bucket, the
tanh GELU, the weights read from the pack's `omni/vision` section under their checkpoint names, and the resampler (one
cross-attention of 64 queries, 2D sine-cosine positions on the keys, 32 heads of 128). The CPU encoder
(`src/models/minicpmo/vision/reference.cpp`) is `[verified]` against the checkpoint's own modules to 1.6e-5: it is the
arithmetic your parity program compares against.

**Done when** a parity program registered as a GPU ctest compares every picture's 64 rows, and the tower's rows through
the reference's tap, with the CPU encoder over a sweep of sizes (one slice, a 1080p screen, a tall and a wide picture)
within a tolerance you state and justify from the tree's other encoder parity programs; A6's two picture rows pass with
the card's encoder; and the time per slice is measured. The estimate to beat is 10 ms a slice (llama.cpp-omni's TensorRT
figure on a 4090).

### B2. Speed

Design: [port/designs/M5-M6.md](port/designs/M5-M6.md), section M6. It starts from A8 and from a duplex unit's time
split by stage (vision, audio, read, write). Work in the order the measurements give. The candidates: the NVFP4 MLP
(already converts), cached screen tiles (an unchanged slice costs nothing), the audio encoder on the card
([port/designs/M3-audio.md](port/designs/M3-audio.md), step 4), a drafter (the tree's suffix drafter needs no model of its
own), a decode attention grid bounded by the row's keys.

**Done when** each change lands with its before and after numbers on this card and A3, A5 and A9 still green. The
project's target for the whole loop is under 200 ms from a changed screen tile to an action
([port/open-skydive-plan.md](port/open-skydive-plan.md), section 8, estimates).

### B3. Speech out

Design: [port/designs/M5-M6.md](port/designs/M5-M6.md), section M5. The engine side exists `[compiled]`:
`Session::keep_hidden` and `copy_hidden`, and a duplex session opened with `speech` writes each spoken token's
final-norm state beside the unit's file. To write: the talker, a sidecar process the server starts, which loads the
pack's `omni/tts` section and the checkpoint's `assets/token2wav` and turns a unit's (token id, hidden state) pairs into
24 kHz sound. The checkpoint's own speech code needs the `minicpmo-utils[all]` package
([port/notes/D-minicpmo-spec.md](port/notes/D-minicpmo-spec.md), section 7).

**Done when** the conditioning, the per-unit token budget and the vocoder's windows match the checkpoint's own code on
the real weights (the three checks the design lists), and a duplex session through the server answers a spoken question
aloud.

### B4. Small gaps

| Gap | What closes it |
| --- | --- |
| Unicode: the checkpoint's tokenizer composes text (NFC) first. The server composes a rendered chat prompt and the duplex system text; raw completions, a reply the request begins, the tokenize routes and the engine's own tokenizer do not | NFC in both tokenizers at once (`tools/tokenizer.py` and `src/program/tokenizer/`): they are checked against each other |
| Audio clips are WAV only | another decoder, if the user wants MP3 or Opus |
| The window's "context" mode (re-reading a summary of dropped text) | not built; the checkpoint has it. Phase C's pinned task note is the same idea |
| No `--kv`: caches are fp16 only | nothing needed: the duplex window holds 8,000 positions, 1.1 GiB |
| Not measured: parallel slots (`--max-running`), sleep and wake | `tools/batch_identity.py` and `tools/serve_soak.py` exist for these; run them when the user wants more than one conversation at a time |

## Phase C: the Skydive layer

Nothing here is built, and none of it starts without the user's word. It is listed so that Phase B choices serve it.

| Part | What is decided | Source |
| --- | --- | --- |
| Screen in | desktop capture kept on the GPU; only changed tiles re-encoded; MiniCPM-o's sliced high-resolution mode | plan, sections 3 and 7 |
| Actions out | a new control token, `act`, whose content is the action (click, type, key, scroll, drag), limited by a grammar | plan, section 7 |
| Teaching it to act | untuned MiniCPM-o 4.5 scores 13.6% exact-match on a phone GUI benchmark, so it must be fine-tuned: Gander's recipe (train the language model and the audio projection, freeze vision; learning rate 2e-6; control-token loss weight 1.5), on AgentNet and VideoCUA with synthesized speech | plan, sections 7 and 9 |
| Sub-second action units | one decision a second is too slow for clicking | plan, section 7 |
| Executor and safety | OS input; a confirm list; a stop hotkey; the user's own mouse and keyboard always win | plan, section 3 |
| Planner | a larger model behind the live layer holds the plan and long memory; the live layer keeps a short window plus a pinned task note and halts at once on a spoken "stop"; Gander's task protocol (`task_start`, `task_send`, `task_resolve`) links them | plan, sections 7 and 9; [open decisions](#open-decisions-the-users) |

Why the planner: the model's context is 40,960 positions, and a second of audio with one low-resolution frame costs 79, a
full 1080p frame about 600. The duplex window keeps 6,000 to 8,000 positions: roughly 75 to 100 seconds of low-resolution
history, about 10 seconds at full resolution. A 9B model inside that window cannot carry a long task alone.

## Reporting

One folder a run: `port/runs/<YYYY-MM-DD>-<step>/`, holding the commands as typed, their full output as `.txt`, and a
short `README.md`: what ran, pass or fail against this file's "Done when", every number with its unit and its spread, and
anything odd with its suspected cause. [port/runs/2026-12-18-recheck/README.md](port/runs/2026-12-18-recheck/README.md)
is an example.

After each step, update two places and only these: the step's row in [port/VERIFIED.md](port/VERIFIED.md) (mark, result,
the run folder), and, when a state changes, the table in [State at hand-off](#state-at-hand-off). Measured numbers also
replace the "not measured" text in `docs/models/minicpmo.md` and `docs/precision/minicpmo.md`.

When you stop, for any reason, tell the user in this order: the steps that are green; the first red step with its
output; what you changed in the code and why; what you need from them.

## Open decisions (the user's)

Raise these when the work reaches them. Until the user decides, act on the default.

| Decision | Default until decided | Recommendation given to the user |
| --- | --- | --- |
| Should thinking default to off for this model? The server follows the checkpoint's template (thinking on); the checkpoint's own `chat()` passes it off | pass `--reasoning-effort none` | off |
| May the agent push to `origin`? | commit locally | the user's call |
| Is the planner a core part or optional, and is it a local open model or a hosted one? | not started | core, pluggable, a local open model served by this engine by default |
| Is speech out (B3) wanted before the Skydive layer? Skydive answers on an overlay and does not speak | B3 after B1 and B2 | the user's call: "completely" includes it |
| Should a pack be published? | no | the user's call |

## Decisions already taken

- **Sampling defaults.** The pack carries `generation_config.json`'s (temperature 0.6, top-k 20, top-p 0.95); the
  checkpoint's `chat()` overrides them with 0.7, 100, 0.8 and a repetition penalty of 1.02. The duplex session uses the
  checkpoint's own duplex sampler (0.7, top-k 100, top-p 0.8, penalty 1.05 over the last 512 drawn).
- **The duplex window is on**, at 8,000 down to 6,000 positions. The checkpoint ships with it off; a session would
  otherwise end where the context does.
- **No drafter** yet: decode is one token a window.
- **A chat request closes an open duplex session** on the same server: the session takes the engine's solo session.
- **Audio conversations answer without thinking**, in the speech span, as the checkpoint's `chat()` does.
- **The server refuses audio parts for models that do not read audio** (a change to shared behaviour).
- **Own attention kernels, shared everything else.** Head width 128, values not normed, the scale folded into the query
  norm's weights: reasons in [port/notes/CONTRACT.md](port/notes/CONTRACT.md).

## Git history and upstream

The fork's history starts at one snapshot commit, `1258924a`: upstream basalt at `fbc1b097` (v0.8.0, 2026-12-17) plus the
port's first work. Upstream's own history is not in this repository. To compare with unmodified upstream, or to build it
for a baseline:

```bat
git clone https://github.com/jesdga95/basalt ..\basalt-upstream
git -C ..\basalt-upstream checkout fbc1b097
```

The repository carries upstream's GitHub Actions workflows. Its `ci` workflow is scheduled daily on the default branch
and can be started by hand; its `windows-2022` job compiles every model with MSVC and runs the CPU tests without a GPU.
It has not run on this fork yet. When it has, its Windows job is a second opinion on steps A1 and A2 that needs no card.

## Where to read, and when

| When you need | Read |
| --- | --- |
| what each folder of the port holds; the files changed outside it | [port/README.md](port/README.md) |
| every source, link, licence and version this work used | [port/RESOURCES.md](port/RESOURCES.md) |
| what was verified, with numbers, and how to run each check again | [port/VERIFIED.md](port/VERIFIED.md) |
| the pack's layout, tensor names, token ids: the contract between converter, engine and server | [port/notes/CONTRACT.md](port/notes/CONTRACT.md), [docs/model-file/minicpmo.md](docs/model-file/minicpmo.md) |
| how MiniCPM-o 4.5 computes anything (from its own code, line by line) | [port/notes/D-minicpmo-spec.md](port/notes/D-minicpmo-spec.md) |
| how a basalt model port is put together | [port/notes/A-port-anatomy.md](port/notes/A-port-anatomy.md), [docs/architecture/adding-a-model.md](docs/architecture/adding-a-model.md) |
| how basalt serves pictures and how the server talks to the engine | [port/notes/C-vision-serve.md](port/notes/C-vision-serve.md), [docs/architecture/serving.md](docs/architecture/serving.md) |
| how another C++ engine runs this model's duplex loop, speech included | [port/notes/E-llamacpp-omni.md](port/notes/E-llamacpp-omni.md) |
| what the model does as a user sees it: flags, limits, formats | [docs/models/minicpmo.md](docs/models/minicpmo.md) |
| where the engine rounds | [docs/precision/minicpmo.md](docs/precision/minicpmo.md) |
| why MiniCPM-o, why basalt, the target architecture, the phases | [port/open-skydive-plan.md](port/open-skydive-plan.md) |
