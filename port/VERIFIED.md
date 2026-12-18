# The ledger: what has been verified, where, and how to run it again

One row per claim about the MiniCPM-o 4.5 port. The steps to take on the card are in [HANDOFF.md](../HANDOFF.md); this
file records their results. Change a row only with evidence: a saved run under `port/runs/`.

Marks:

- `[verified]` ran and passed on a machine without a GPU, against the checkpoint's own code or weights.
- `[compiled]` compiles and links with GCC and nvcc on Linux, warnings as errors; has never run.
- `[card]` ran and passed on the RTX 5090.
- `[unwritten]` designed, no code.

Who ran what:

- **cloud**: a cloud agent on Ubuntu 24.04, GCC 13.3, NVIDIA's CUDA 13.4.3 toolkit, no GPU, 2026-12-18. It had the real
  checkpoint (18.7 GB, every shard's SHA-256 checked).
- **recheck**: a second machine the same day, at commit `ffd4a2ef`: a Linux arm64 container (the same toolkit image,
  [port/devbox](devbox/)) for the build and the Linux runs, and macOS for the Python suites. No checkpoint. Its record:
  [runs/2026-12-18-recheck/README.md](runs/2026-12-18-recheck/README.md).

**No C++/CUDA line of the port has run on a GPU, and nothing has been compiled with MSVC.**

## On the card

Filled in by the agent on the RTX 5090, one row per step of [HANDOFF.md](../HANDOFF.md).

| Step | Result | Mark | Run record |
| --- | --- | --- | --- |
| A0 the machine | not run | | |
| A1 MSVC build | not run | | |
| A2 CPU tests on Windows | not run | | |
| A3 `minicpmo_kernels_parity` | not run | `[compiled]` | |
| A3 `minicpmo_model_ref` | not run | `[compiled]` | |
| A3 `minicpmo_duplex_session` | not run | `[compiled]` | |
| A4 converter on Windows | not run | | |
| A5 first light, FP8 | not run | | |
| A5 first light, NVFP4-MLP | not run | | |
| A6 chat, picture, sound clip | not run | | |
| A7 duplex session | not run | `[compiled]` | |
| A8 speed | not run | | |
| A9 quality against BF16 | not run | | |
| A10 other models | not run | | |
| B1 vision encoder on the card | | `[unwritten]` | |
| B2 speed work | | `[unwritten]` | |
| B3 speech out (the talker) | | `[unwritten]` | |

## Without a GPU

### Build, tests, lint

| What | Result | Mark | Run by |
| --- | --- | --- | --- |
| Build, `-DBASALT_MODELS=minicpmo -DWERROR=ON -DBUILD_TESTING=ON` | every step, no warning | `[verified]` | cloud, recheck |
| Build, `-DBASALT_MODELS="gemma4;minicpmo"`, same flags | every step, no warning; two compiler remarks, both in upstream's `gemma4/kernels/attn_mma.cu` | `[verified]` | cloud |
| `ctest -L cpu` | cloud: 130 of 132, and 131 of 133 with gemma4; the two failures are `doctor_missing_model_line_test` (no NVIDIA driver) and `platform_memory_test` (a memory-lock limit, run as root in a container). recheck: 2 failures, `doctor_missing_model_line_test` and `platform_system_test`. All four also fail on unmodified upstream on those machines; none is the port's | `[verified]` | cloud, recheck |
| The port's CPU tests: `minicpmo_pack`, `minicpmo_adapter`, `minicpmo_vision_plan`, `minicpmo_wav`, `minicpmo_duplex`, `pretok_qwen2_test`, `tokenizer_test`, `model_registry_test`, `adapter_builtin_test`, `vram_reserve_test` | pass | `[verified]` | cloud, recheck |
| The three GPU tests are registered under the `gpu` label: `minicpmo_kernels_parity`, `minicpmo_model_ref`, `minicpmo_duplex_session` | listed by `ctest -N -L gpu` | `[compiled]` | cloud, recheck |
| Server tests, `python -m pytest serve/tests` | cloud: 2,555 passed, 23 skipped, 0 failed (one of upstream's timing tests failed once in four parallel runs and passes alone). recheck, Linux: 2,546 passed, 32 skipped, 0 failed | `[verified]` | cloud, recheck |
| Tools tests (the CI list) | pass. With `bin/basalt` built and no NVIDIA driver, 7 launcher tests start it and fail (recheck, Linux: 203 passed, 3 skipped, those 7 failed); without a built engine they skip (recheck, macOS: 184 passed, 29 skipped) | `[verified]` | cloud, recheck |
| Converter tests, `python -m unittest discover -s tools/convert -p "test_*.py"` | 552 OK, 8 skipped | `[verified]` | cloud, recheck |
| `tools/flags/gen.py --check`, `check_file_lines.py`, `check_model_layering.sh`, `check_cu_includes.sh`, `check_stderr_logging.sh`, `check_platform_boundary.sh` | pass (the three last need bash 4 or newer) | `[verified]` | cloud, recheck |
| A Windows build (MSVC) | not tried | | |

### The language model (M1)

| What | Result | Mark | Run by |
| --- | --- | --- | --- |
| The converter on the real checkpoint | FP8 pack 11,202,978,489 bytes in 68 s; `--mlp-nvfp4 --llm-only` 6,455,026,954 bytes in 351 s (4 cores) | `[verified]` | cloud |
| The engine's own reader on those packs (`open_pack`, `check_tensors`) | geometry as the contract states it; 652 of 652 tensors of the type, shape and size the loader reads | `[verified]` | cloud |
| The engine's memory dry run (`plan_memory`) on the FP8 pack, a 32 GiB card | weights 7.05 GiB, workspace 0.59 GiB, reserve 1.00 GiB, caches 5.65 GiB at the whole 40,960 context: fits | `[verified]` | cloud |
| The maths the tests hold the engine to, against Hugging Face transformers 4.51 `Qwen3ForCausalLM` (`port/verify/qwen3_ref_check.py`) | identical once the norms and rotary tables use float32 as transformers does; 5e-7 relative in float64 | `[verified]` | cloud |
| The real checkpoint and the real packs' weights on a CPU (`port/verify/pack_cpu_ref.py`) | the BF16 model answers the benchmark prompt sensibly; FP8 pack: mean KLD 0.0086, 30 of 32 top tokens the same; NVFP4-MLP pack: mean KLD 0.041, 30 of 32. 32 rows is a small sample | `[verified]` | cloud |
| Benchmark fixtures `data/bench/minicpmo/*.ids` against the real tokenizer | decode to the chat template's prompt, thinking off, and re-encode to the same ids | `[verified]` | cloud |
| The `qwen2` pre-tokenizer against Hugging Face `tokenizers` on the real `tokenizer.json` | 20 of 20 cases once the text is composed (NFC) first; 19 of 20 as given ([the gap](../HANDOFF.md#b4-small-gaps)) | `[verified]` | the recheck machine, 2026-12-17; the ctest `pretok_qwen2_test` by cloud, recheck |
| Attention kernels at head width 128 (`minicpmo_kernels_parity`) | compiles and links | `[compiled]` | cloud, recheck |
| The whole model on a tiny pack against the checkpoint's maths (`minicpmo_model_ref`) | compiles and links | `[compiled]` | cloud, recheck |

### Vision in (M2)

| What | Result | Mark | Run by |
| --- | --- | --- | --- |
| The slice plan and the position buckets (`minicpmo_vision_plan`, a ctest) | the checkpoint's processor over 1,076 sizes; torch's rule for sides of 1 to 128 patches | `[verified]` | cloud, recheck |
| The vision tower and resampler on the CPU (`port/verify/vision_ref_check.py`) | against the checkpoint's own modules on the real weights: worst relative error 1.6e-5, resizes and slices included | `[verified]` | cloud |
| The prompt a picture gets (`port/verify/image_prompt_check.py`) | the checkpoint processor's ids for one to three pictures | `[verified]` | cloud |
| The text model reading a picture's rows on the card | not run | | |
| The encoder on the card | | `[unwritten]` | |

### Audio in (M3)

| What | Result | Mark | Run by |
| --- | --- | --- | --- |
| The audio modules on the CPU (`port/verify/audio_ref_check.py`) | against the checkpoint's own on the real weights: clips within 3e-6 relative; a 41.7 s WAV file (cut every 30 s) within 4e-6; a stream of 36 units within 1.6e-4, past the floor's switch, the buffer's slide and the encoder's reset | `[verified]` | cloud |
| The WAV reader and resampler (`minicpmo_wav`, a ctest) | every sample form; a tone kept to 1e-3 from 8 to 96 kHz | `[verified]` | cloud, recheck |
| The prompt a sound clip gets (`port/verify/audio_prompt_check.py`) | the checkpoint's ids for clips of 0.5 to 41.7 s | `[verified]` | cloud |
| The text model reading a clip's rows on the card | not run | | |

### Duplex (M4) and speech out (M5)

| What | Result | Mark | Run by |
| --- | --- | --- | --- |
| The duplex rules (`minicpmo_duplex`, a ctest) | against the checkpoint's own code: the sampler and a unit's write over 240 units, the window over 2,040 units (856 drops), a unit's feed order and decision point over 23 combinations of pictures, sound and text | `[verified]` | cloud, recheck |
| The key rotation of a dropped range (`port/verify/rebase_check.py`) and the pack's duplex metadata | exact against freshly written keys; the real pack's 6,966 forbidden ids read by the engine's own reader | `[verified]` | cloud |
| `GET /v1/duplex` (`serve/tests/test_duplex.py`, `port/verify/duplex_client.py`) | the WebSocket framing, the session's messages and a client's run against a scripted engine | `[verified]` | cloud, recheck (the tests) |
| The session on the card (`minicpmo_duplex_session`), the runner (`minicpmo_duplex_run`), the engine's `LIVE` line | compile and link | `[compiled]` | cloud, recheck |
| Each spoken token's final-norm state out of a duplex unit (`keep_hidden`, `copy_hidden`) | compiles and links; held to a plain window's row by `minicpmo_duplex_session` | `[compiled]` | cloud, recheck |
| The talker | | `[unwritten]` | |

## Running the CPU checks again

The ctests, the Python suites and the lint scripts need no checkpoint:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=minicpmo -DBUILD_TESTING=ON -DWERROR=ON
cmake --build build
ctest --test-dir build -L cpu -j 8 --output-on-failure
uv sync --locked --inexact --group test
.venv/bin/python -m pytest serve/tests -n auto --dist worksteal -q
.venv/bin/python -m unittest discover -s tools/convert -p "test_*.py"
.venv/bin/python tools/flags/gen.py --check
.venv/bin/python tools/check_file_lines.py
bash tools/check_model_layering.sh && bash tools/check_cu_includes.sh && bash tools/check_stderr_logging.sh && bash tools/check_platform_boundary.sh
```

The tools tests are the long `pytest tools/test_*.py ...` line of `.github/workflows/ci.yml` ("Tool tests"). On a machine
with no NVIDIA toolkit, [port/devbox](devbox/) builds inside NVIDIA's CUDA container.

These need the checkpoint (`MiniCPM-o-4_5`) and a pack converted from it:

```sh
python3 port/verify/qwen3_ref_check.py                              # torch, transformers 4.51, numpy; no checkpoint
python3 port/verify/pack_cpu_ref.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt --json out.json    # about 20 minutes, 15 GB RAM
python3 port/verify/vision_ref_check.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt build/minicpmo_vision_ref
python3 port/verify/audio_ref_check.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt build/minicpmo_audio_ref
python3 port/verify/image_prompt_check.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt                # tokenizers
python3 port/verify/audio_prompt_check.py MiniCPM-o-4_5 models/MiniCPM-o-4.5.basalt                # tokenizers, jinja2
python3 port/verify/rebase_check.py MiniCPM-o-4_5                                              # torch
```

The two `_ref` tools are built with `-DBUILD_TESTING=ON`; the checks also need Pillow. The test data under
`tests/data/minicpmo/` was written by the generators in [port/fixtures](fixtures/) from the checkpoint's own code.
