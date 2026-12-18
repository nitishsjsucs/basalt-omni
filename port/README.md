# port/: the working papers of the MiniCPM-o 4.5 port

Nothing in this folder is compiled or shipped. It holds why the port is built the way it is, what has been checked, and
the scripts that did the checking. The steps for the machine with the GPU are in [HANDOFF.md](../HANDOFF.md).

## What is here

| Path | What it is | Read it when |
| --- | --- | --- |
| [VERIFIED.md](VERIFIED.md) | the ledger: every claim, its result, its mark, who ran it, how to run it again | before trusting a claim; after every run, to record it |
| [RESOURCES.md](RESOURCES.md) | every source this work used: models, code, papers, datasets, tools, with links, licences and versions | you need a download, a licence or the origin of a number |
| [open-skydive-plan.md](open-skydive-plan.md) | the project plan: what Skydive is, why MiniCPM-o and basalt, the target architecture, the phases, the risks | a design choice looks arbitrary |
| [designs/M2-vision.md](designs/M2-vision.md) | vision in: the design, and what remains (the encoder on the card) | working on pictures |
| [designs/M3-audio.md](designs/M3-audio.md) | audio in: the design, the streaming details | working on sound |
| [designs/M4-duplex.md](designs/M4-duplex.md) | the full-duplex session: the loop, the window, the `LIVE` line, the WebSocket route | working on the live session |
| [designs/M5-M6.md](designs/M5-M6.md) | speech out and speed: designs, and what is built of each | starting the talker or speed work |
| [notes/CONTRACT.md](notes/CONTRACT.md) | the contract between converter, engine and server: architecture id, pack keys, tensor names and forms, token ids | anything about the pack's layout |
| [notes/A-port-anatomy.md](notes/A-port-anatomy.md) | how a basalt model port is put together, from the Gemma 4 port | changing the adapter, the session or the kernels |
| [notes/B-converter-pack.md](notes/B-converter-pack.md) | how basalt's converter and `.basalt` files work | changing the converter |
| [notes/C-vision-serve.md](notes/C-vision-serve.md) | how basalt serves pictures and how the Python server talks to the engine | changing the server or the media path |
| [notes/D-minicpmo-spec.md](notes/D-minicpmo-spec.md) | MiniCPM-o 4.5's inference, read from its own code line by line: every module, the duplex loop, speech | you need to know what the checkpoint computes |
| [notes/E-llamacpp-omni.md](notes/E-llamacpp-omni.md) | how llama.cpp-omni runs the same model in C++, speech included | looking for a second implementation to compare with |
| [verify/](verify/) | scripts that hold the port to the checkpoint on a CPU, and the two duplex clients | running a check again ([VERIFIED.md](VERIFIED.md#running-the-cpu-checks-again)) |
| [verify/cpu_ref_conv.json](verify/cpu_ref_conv.json) | the BF16 checkpoint's greedy continuation of the benchmark prompt, and where each pack's weights part from it | first light on the card |
| [fixtures/](fixtures/) | the generators of `tests/data/minicpmo/*.tsv`, which take their answers from the checkpoint's own code | a test's data must be made again |
| [devbox/](devbox/) | a container with NVIDIA's CUDA toolkit for compiling without a GPU (`build.sh "minicpmo"`) | checking that a change still compiles with GCC on a machine with no card |
| [baseline/](baseline/) | test results of unmodified upstream (`fbc1b097`) on the first development machine | a test fails and you need to know whether it failed before the port |
| [runs/](runs/) | one folder a run: commands, output, a short record | recording a run ([HANDOFF.md](../HANDOFF.md#reporting)) |

The notes under `notes/` were written while reading other repositories. Paths in them that start `/private/tmp/` name
folders on the machine they were written on; the same sources are linked in [RESOURCES.md](RESOURCES.md).

## Where the port lives in the tree

| Path | What |
| --- | --- |
| `src/models/minicpmo/` | the model: `adapter.cpp`, `pack.cpp` (the pack's reader), `model.cpp` (load, the scale fold), `memory_plan.cpp`, `session*.cpp` (prompt chunks, decode windows, state), `prompt.cpp` |
| `src/models/minicpmo/kernels/` | the attention kernels at head width 128 (`attn.cu`, `attn_mma.cu`), and their parity program |
| `include/basalt/models/minicpmo/kernels.hpp` | the kernels' interface |
| `src/models/minicpmo/vision/` | the slice plan (`plan.cpp`) and the CPU encoder (`reference.cpp`): tower and resampler |
| `src/models/minicpmo/audio/` | the WAV reader (`wav.cpp`) and the CPU encoder (`reference.cpp`): mel, Whisper encoder, projection, pooling, streaming state |
| `src/models/minicpmo/duplex.cpp`, `duplex_session.cpp`, `session_live.cpp` | the duplex rules and sampler; the session on the card; the engine's `LIVE` line |
| `src/models/minicpmo/duplex_tool.cpp` | `minicpmo_duplex_run`: a WAV file played to a session on a real pack |
| `src/program/tokenizer/pretok_qwen2.cpp` | the classic Qwen2 pre-tokenizer this model's tokenizer uses |
| `tools/convert/checkpoint_minicpmo.py` | the converter for this checkpoint (`convert.py --checkpoint`) |
| `tools/quality_suite/minicpmo_llm.py` | exports the language model as a Qwen3 checkpoint, for the BF16 reference |
| `serve/models/minicpmo.py` | the chat dialect: template, thinking, tool calls, pictures, sound clips |
| `serve/duplex.py`, `serve/models/minicpmo_duplex.py` | `GET /v1/duplex` and the words it speaks to the engine |
| `tests/models/minicpmo/`, `tests/data/minicpmo/` | the model's tests and their data |
| `data/bench/minicpmo/` | benchmark prompts as token ids |
| `docs/models/minicpmo.md`, `docs/precision/minicpmo.md`, `docs/model-file/minicpmo.md` | the user-facing guide, where it rounds, the pack's layout |

## What the port changed outside its own folders

Shared code, so a change here can affect every model. Step A10 of the hand-off checks them.

| File | Change |
| --- | --- |
| `include/basalt/model/adapter.hpp` | `ModelSession::live_command` (a conversation the model runs itself) |
| `src/program/serve/commands.cpp`, `session_runtime.hpp`, `session_swap.cpp`, `state.hpp` | the serve loop's `LIVE` line |
| `include/basalt/core/model_format.hpp`, `include/basalt/model/flag_table.inc`, `include/basalt/models/vram_reserve.hpp`, `include/basalt/program/qwen_forms.hpp`, `src/models/registry_table.cpp` | the new architecture's registrations: the pack's `omni/*` sections, one more model bit in every flag's mask, a 1 GiB reserve, the `qwen2` pre-tokenizer's declaration, the registry line |
| `src/program/tokenizer/pretok_glm4.cpp`, `pretok_letter_words.hpp` | a helper shared by two pre-tokenizers |
| `cmake/model_libs.cmake`, `cmake/models.cmake`, `cmake/programs.cmake` | the model's libraries, tests and tools |
| `serve/frontend.py`, `serve/handler.py`, `serve/service_prompt.py` | audio parts in a request (refused for models that read no audio), the duplex route |
| `serve/engine/image_source.py`, `serve/engine/process_control.py`, `serve/engine/vision.py` | a sound clip travels the media path; the `LIVE` line |
| `serve/models/__init__.py` | the dialect's registration |
| `tools/convert/convert.py`, `tools/tokenizer.py` | the converter's dispatch, the `qwen2` pre-tokenizer |
| `tools/quality_suite/common.py`, `gen.py` | a Qwen3 chat family for the quality suite |
| `tools/check_benchmarks.py`, `tools/check_model_layering.py` | the new model in the lint lists |
| `docs/` (`architecture/serving.md`, `building.md`, `model-file.md`, `models/index.md`, `models/models.json`, `precision/index.md`, `precision/quality-suite.md`, `configuration/gpus.md`, `basalt-file-changelog.md`) | the new model in the tables; the `LIVE` line |

The fork's first commit already holds upstream and the port's first work together, so this repository alone cannot show
the port's whole diff. Compare with a clone of upstream at `fbc1b097`
([HANDOFF.md](../HANDOFF.md#git-history-and-upstream)): 120 files outside `port/`, about 15,200 lines added.
