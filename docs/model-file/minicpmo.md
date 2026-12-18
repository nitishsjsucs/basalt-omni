# MiniCPM-o 4.5 pack

From OpenBMB's BF16 checkpoint alone ([openbmb/MiniCPM-o-4_5](https://huggingface.co/openbmb/MiniCPM-o-4_5), Apache-2.0):
`config.json`, `model.safetensors.index.json` and its four shards (1414 tensors, 18.7 GB), the tokenizer files,
`generation_config.json` and the model card. [checkpoint_minicpmo.py](../../tools/convert/checkpoint_minicpmo.py) is what
`convert.py --checkpoint` runs on a checkpoint of model type `minicpmo`.

```sh
hf download openbmb/MiniCPM-o-4_5 --local-dir MiniCPM-o-4_5
python3 tools/convert/convert.py --checkpoint MiniCPM-o-4_5 --out MiniCPM-o-4.5.basalt
python3 tools/convert/convert.py --checkpoint MiniCPM-o-4_5 --mlp-nvfp4 --out MiniCPM-o-4.5-NVFP4.basalt
```

| flags | pack | `gguf` | the three `omni/*` |
|---|---|---|---|
| none | 11.20 GB | 8.81 GB | 2.37 GB |
| `--mlp-nvfp4` | 8.82 GB | 6.44 GB | 2.37 GB |
| `--llm-only` | 8.83 GB | 8.81 GB | none |
| `--mlp-nvfp4 --llm-only` | 6.46 GB | 6.44 GB | none |

- `--mlp-nvfp4`: the MLP's three projections per layer as `NVFP4_PLANES` instead of `F8_E4M3` (3.06 GB for 5.44 GB); the
  attention and the head stay FP8.
- `--llm-only`: no `omni/*` sections (`meta.omni` is empty): the language model, the tokenizer and `meta` alone.
- `--name NAME` (default `MiniCPM-o-4.5`, from the config's `version`), `--workers N` (default 16), `--force`.
- Before anything is written, every tensor's dtype and shape are read from the shards' headers and held against
  `config.json` and the index; a tensor the pack has no place for, a shard git-lfs left as a pointer and a non-finite
  value are refused by name. The conversion is streamed: about 2 GB of memory, whatever the model's size.

What the pack holds:

- `gguf`: the language model (`llm.*`, a 36-layer Qwen3 decoder) in llama.cpp-style names, the ones a
  [Gemma 4 pack](gemma4.md) gives its text tensors, shapes innermost first:

  | tensor | from `llm.` | form |
  |---|---|---|
  | `token_embd.weight` | `model.embed_tokens.weight` | BF16 as stored, `[4096, 151748]` |
  | `output.weight`, `output.scale` | `lm_head.weight` | `F8_E4M3` rows (type 44) with an FP32 scale per row (amax / 448) |
  | `output_norm.weight` | `model.norm.weight` | F32 |
  | `blk.N.attn_norm.weight`, `blk.N.ffn_norm.weight` | `input_layernorm`, `post_attention_layernorm` | F32 |
  | `blk.N.attn_q_norm.weight`, `blk.N.attn_k_norm.weight` | `self_attn.q_norm`, `self_attn.k_norm` | F32 `[128]`, as stored |
  | `blk.N.attn_q`, `attn_k`, `attn_v`, `attn_output` | `self_attn.q_proj`, `k_proj`, `v_proj`, `o_proj` | `F8_E4M3` with one FP32 scale per matrix (amax / 448, `<name>.scale`) |
  | `blk.N.ffn_gate`, `ffn_up`, `ffn_down` | `mlp.gate_proj`, `up_proj`, `down_proj` | the same, or `NVFP4_PLANES` (type 45) with the tensor scale amax / (6 x 448) as `<name>.scale` |

  The head is a tensor of its own: this model does not tie it to the embedding. Nothing is folded into the query and key
  norms; the engine applies the attention scale to its own copy. Nothing is padded: the widths are multiples of 256.
  The FP8 and NVFP4 rounding is the Gemma 4 converter's.
- `omni/vision`, `omni/audio`, `omni/tts`: the other modules, each section one safetensors file image (an 8-byte header
  length, the JSON header with `__metadata__` `{"format": "pt"}`, then the tensors' bytes with no gap), every tensor under
  its checkpoint name with its dtype, shape and bytes as stored, in the checkpoint's order:
  - `omni/vision` (450 tensors, 1.01 GB): the vision tower `vpm.*` and the `resampler.*`
  - `omni/audio` (371 tensors, 0.66 GB): the audio encoder `apm.*` and `audio_projection_layer.*`
  - `omni/tts` (194 tensors, 0.70 GB): the speech decoder `tts.*`

  They are not in `meta.tensors`; `meta.omni` gives each one's tensor count and section size. The waveform stage
  (`assets/token2wav`) is not packed.
- `tokenizer/*`: the checkpoint's byte-level BPE (151748 tokens, 151387 merges) and its chat template, for the `qwen2`
  pre-tokenizer: the one regex of the checkpoint's `tokenizer.json` (a word is a run of `\p{L}`, so a combining mark ends
  it; digits one at a time). An added token is a control token when the checkpoint marks it special or writes it
  `<|...|>`, user-defined otherwise (`<think>`, `<tool_call>`). The checkpoint's tokenizer composes the text to NFC
  first; the engine and `tools/tokenizer.py` split it as it arrives, as for every pack, so composed text gets the
  checkpoint's ids and text with decomposed characters gets others.
- `meta`: `arch` `minicpmo`, the geometry (`minicpmo.*`: layers, widths, head counts and width, the norm epsilon, the rotary
  base, the context length), `minicpmo.image_token_id` (`<unk>`, the placeholder each image or audio row replaces),
  `minicpmo.vision.*` (the ids of `<image>`, `</image>`, `<slice>`, `</slice>` and the line feed: what stands around a
  picture's rows in the prompt), `minicpmo.duplex.*` (the ids of `<unit>`, `</unit>`, `<|listen|>`, `<|speak|>`, `<|chunk_eos|>`, `<|turn_eos|>`,
  `<|chunk_tts_eos|>`, `<|tts_bos|>`, `<|tts_eos|>`, and `forbidden_tokens`: the ids the duplex session never draws,
  `<|tts_pad|>` and the tokenizer config's `bad_token_ids`, as ascending ranges in one string), the sampling defaults of `generation_config.json`, `omni`, the
  checkpoint's config (`hf_config`) and license.
