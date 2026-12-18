# Resources: every source this work used

Where each model, codebase, paper, dataset and tool comes from, what version was read, its licence, and what was taken
from it. Links were read between 2026-12-17 and 2026-12-18. Check a licence on its own page before you redistribute
anything: this table records what the pages said then.

## The model

| What | Where | Version read | Licence | Used for |
| --- | --- | --- | --- | --- |
| MiniCPM-o 4.5 checkpoint | https://huggingface.co/openbmb/MiniCPM-o-4_5 | revision `fb09628e98b1f55d8d5b863e0eccfcdd11bff499` (last changed 2026-11-09) | Apache-2.0 | the weights (4 shards, 1,414 tensors, 18.74 GB BF16), the tokenizer, the chat template, and the model's own code, which is the reference for everything the port computes |
| The checkpoint's code, inside that repository | `modeling_minicpmo.py`, `modeling_navit_siglip.py`, `processing_minicpmo.py`, `utils.py`, `configuration_minicpmo.py` | same revision | Apache-2.0 | read line by line into [notes/D-minicpmo-spec.md](notes/D-minicpmo-spec.md); the test data in `tests/data/minicpmo/` is generated from it ([fixtures/](fixtures/)) |
| The checkpoint's speech assets | `assets/token2wav/` in that repository: `flow.pt` (623 MB), `hift.pt` (83 MB), `flow.yaml`, `campplus.onnx`, `speech_tokenizer_v2_25hz.onnx` | same revision | with the checkpoint | speech out (hand-off step B3). Not in the pack |
| The checkpoint's sample media | `assets/highway.png`, `assets/fossil.png`, `assets/*.wav` in that repository | same revision | with the checkpoint | test pictures and sounds for the hand-off's step A6 |
| MiniCPM-o 4.5 paper | https://arxiv.org/abs/2604.27393 | | | the architecture and the duplex design |
| `minicpmo-utils[all]` (pip), which holds `stepaudio2.Token2wav` | named by the checkpoint's `init_tts` | not read: it is outside the checkpoint's repository | check before use | the checkpoint's own token2wav, the reference for B3 |
| Hugging Face `transformers` 4.51.0 | https://github.com/huggingface/transformers | 4.51.0, the version the checkpoint pins | Apache-2.0 | `Qwen3ForCausalLM`, the reference of the language model's maths (`verify/qwen3_ref_check.py`) |
| Hugging Face `tokenizers` | https://github.com/huggingface/tokenizers | 1.0.0 | Apache-2.0 | ground truth for the `qwen2` pre-tokenizer (`fixtures/gen_tok_fixture.py`) |

Facts about the model that the port depends on are in [notes/CONTRACT.md](notes/CONTRACT.md) and
[../docs/models/minicpmo.md](../docs/models/minicpmo.md).

## The engine

| What | Where | Version read | Licence | Used for |
| --- | --- | --- | --- | --- |
| basalt (upstream) | https://github.com/jesdga95/basalt | commit `fbc1b097`, v0.8.0, 2026-12-17 | MIT | this fork's base. Its Gemma 4 port is the skeleton the MiniCPM-o port was built from |
| This fork | https://github.com/nitishsjsucs/basalt-omni (public since 2026-12-18) | branch `minicpmo-port` | MIT, as upstream | the port |
| basalt's guide to adding a model | [../docs/architecture/adding-a-model.md](../docs/architecture/adding-a-model.md) | in the tree | | the port's checklist |
| basalt's community run on an RTX 5090 | `docs/community/runs` in the tree (Qwen3.8-27B, NVFP4: prompt 12,715 tok/s, decode 201 to 742 tok/s) | in the tree | | the only measured speed of this engine on this card: a scale for step A8 |

## Other implementations of the same model

| What | Where | Version read | Licence | Used for |
| --- | --- | --- | --- | --- |
| llama.cpp-omni | https://github.com/tc-mb/llama.cpp-omni | commit `76819dd4b11132bc73cb0a5c0855571a6ea3999f`, 2026-12-08 | MIT (llama.cpp's); vendored parts carry their own | a C++ duplex loop for this model, speech included: [notes/E-llamacpp-omni.md](notes/E-llamacpp-omni.md). Its reported speeds on a 4090: vision plus audio read about 65 ms a unit, TensorRT vision encode 9.5 ms |
| sglang-omni profiling | https://github.com/sgl-project/sglang-omni/issues/3910 | the issue as read | | per-unit times on an H800: perception 9 ms, thinker 56 ms, talker 71 ms, speech 40 ms |

## The project the port serves

| What | Where | Version read | Licence | Used for |
| --- | --- | --- | --- | --- |
| OpenAI, "Meet Skydive" | https://openai.com/index/meet-skydive/ | the launch post, 2026-12-14 | | what Skydive is: the target |
| Gander (Tencent Hunyuan Speech, ZJU, SJTU) | https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent , paper https://arxiv.org/abs/2609.08977 , weights https://huggingface.co/Gander-Omni/Gander | commit `847ad12`, 2026-09-17 | Apache-2.0 | a fine-tune of MiniCPM-o 4.5 into a streaming front model with a background agent: the unit format, the training recipe (`minicpm_ft/`), the task protocol. Its dataset is not released |
| FocusGUI | https://arxiv.org/abs/2610.26203 | the paper | | untuned MiniCPM-o 4.5 scores 13.58% exact-match on OmniGUI, 41.54% with an adapter: the capability gap |
| OpenSkydive | https://github.com/wr-web/openskydive | the repository as read | read as Apache-2.0 for the code; its model (a Qwen2.5-Omni-3B LoRA) as non-commercial | a Windows-first harness with a continuous mode: a starting point for capture, executor and overlay |
| open-skydive | https://github.com/rikinshah787/open-skydive | the README | | quotes Skydive's published speeds: 213 and 322 clicks a minute |
| AgentNet | https://huggingface.co/datasets/xlangai/AgentNet | the dataset card | MIT per its card | 22.6K desktop tasks with video and input events: action training data |
| CUA-Suite (VideoCUA) | https://arxiv.org/abs/2603.24440 | the paper | check the dataset pages | about 55 hours of 30 fps expert desktop video |

## Models considered and set aside

| What | Where | Why set aside |
| --- | --- | --- |
| Qwen3-Omni-30B-A3B | https://github.com/QwenLM/Qwen3-Omni | turn-based in its open form, 27 GB as NVFP4 (no room for context and frames on 32 GB), not trainable on one card |
| Qwen3-Omni NVFP4 pack | https://huggingface.co/shunyang90/Qwen3-Omni-30B-A3B-Instruct-NVFP4 | as above |
| Fractalyze's vllm-omni fork for the RTX 5090 | https://huggingface.co/Fractalyze/qwen3-omni-rtx5090-showcase | 238 tok/s on a 5090, text prompts only |
| TensorRT-Edge-LLM omni guide | https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/examples/omni.html | audio must be converted to files first |

The comparison is in [open-skydive-plan.md](open-skydive-plan.md), section 4.

## Toolchain

| What | Where | Version | Needed for |
| --- | --- | --- | --- |
| NVIDIA driver | https://www.nvidia.com/drivers | R580 branch or newer | running anything |
| Visual Studio with "Desktop development with C++" | https://visualstudio.microsoft.com/downloads/ | 2022 or newer, MSVC 19.44 or newer; install before CUDA | the Windows build |
| CUDA toolkit with its Visual Studio integration | https://developer.nvidia.com/cuda-downloads | 13.0 or newer; the port compiled with 13.4.3 on Linux | the build, and cuBLAS at run time |
| CMake | https://cmake.org/download/ | 3.30 or newer | the presets |
| Git | https://git-scm.com/downloads | any recent | the clone |
| uv | https://docs.astral.sh/uv/getting-started/installation/ | the build fetches its own pinned copy when none is on `PATH` | the server's `.venv`, the `hf` download |
| WSL2 with Ubuntu 24.04 | https://learn.microsoft.com/windows/wsl/install ; NVIDIA's guide https://docs.nvidia.com/cuda/wsl-user-guide/index.html | | vLLM for the BF16 reference (step A9); a second route to the card with the Linux build ([../docs/platforms.md](../docs/platforms.md#wsl2)) |
| vLLM | https://github.com/vllm-project/vllm | 0.34.0 built upstream's published references | the BF16 reference of the quality suite, Linux only |
| The quality suite's six datasets | the `hf download` lines of [../docs/precision/quality-suite.md](../docs/precision/quality-suite.md#build-a-reference) | | step A9 |
| NVIDIA's CUDA container image | `nvidia/cuda:13.4.3-devel-ubuntu24.04` (Docker Hub) | 13.4.3 | [devbox/](devbox/): compiling without a GPU. Covered by the NVIDIA Deep Learning Container License |

## Numbers quoted in this repository, and where each came from

| Number | Source |
| --- | --- |
| 13 positions for an audio-only listening unit, 79 with one picture | the checkpoint's duplex code ([notes/D-minicpmo-spec.md](notes/D-minicpmo-spec.md), section 6): `<unit>`, 64 rows between `<image>` and `</image>`, 10 audio rows, one token, `</unit>` |
| 595 tokens for a 1920 x 1080 picture in chat | the checkpoint's slice plan: an overview and 4 x 2 slices at 66 tokens each, one line break ([../docs/models/minicpmo.md](../docs/models/minicpmo.md#images)) |
| the window, 8,000 down to 6,000 positions | the checkpoint's "basic" sliding window (`utils.py`), off by default there |
| context 40,960 | `max_position_embeddings` in the checkpoint's `config.json` |
| mean KLD 0.0086 (FP8) and 0.041 (NVFP4-MLP) | `verify/pack_cpu_ref.py` on the real weights, 32 rows, run once ([VERIFIED.md](VERIFIED.md)) |
| Gemma 4 12B FP8: mean KLD 0.0126, top-1 97.3% | upstream's precision page for that model, in the tree |
| 190 to 280 ms from seeing to clicking | open-skydive's README, quoting Skydive's 213 and 322 clicks a minute |
| every latency in [open-skydive-plan.md](open-skydive-plan.md), section 8 | estimates, marked as such there; none measured on this machine |
