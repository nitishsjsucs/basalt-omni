# CONTRACT: the `minicpmo` pack, shared by the converter, the engine port and the server

This file is the single source of truth for names and formats. If something here is impossible or wrong, STOP and say so
in your report; do not silently diverge, because two other people are building against it.

Model: openbmb/MiniCPM-o-4_5 (Apache-2.0). Milestone M1 = the language model runs text in basalt. Later milestones
(vision, audio in, full duplex, speech out) reuse the same pack, so the pack carries every module from day one.

## Identity
- arch id (cmake id, `meta.arch`, `gguf_kv["general.architecture"]`, source dir name): `minicpmo`
- registry / models.json name: `MiniCPM-o-4.5`
- gguf_kv key prefix: `minicpmo.`

## gguf_kv (inside `meta`)
| key | value |
|---|---|
| `general.architecture` | `"minicpmo"` |
| `minicpmo.block_count` | 36 |
| `minicpmo.embedding_length` | 4096 |
| `minicpmo.feed_forward_length` | 12288 |
| `minicpmo.attention.head_count` | 32 |
| `minicpmo.attention.head_count_kv` | 8 |
| `minicpmo.attention.key_length` | 128 |
| `minicpmo.attention.layer_norm_rms_epsilon` | 1e-6 |
| `minicpmo.rope.freq_base` | 1000000.0 |
| `minicpmo.context_length` | 40960 |
| `minicpmo.image_token_id` | 128244 (`<unk>`: the placeholder every embedding row replaces; image AND audio rows) |
| `minicpmo.duplex.unit_start_token_id` / `unit_end_token_id` | 151683 / 151684 |
| `minicpmo.duplex.listen_token_id` / `speak_token_id` | 151705 / 151706 |
| `minicpmo.duplex.chunk_eos_token_id` / `turn_eos_token_id` / `chunk_tts_eos_token_id` | 151718 / 151717 / 151721 |
| `minicpmo.duplex.tts_bos_token_id` / `tts_eos_token_id` | 151703 / 151704 |
| tokenizer keys | as basalt's Qwen builder writes them, with `tokenizer.ggml.pre = "qwen2"` (see Tokenizer) |

All values come from the checkpoint's config.json / tokenizer files, never hard-coded in the converter where the
checkpoint states them; the table gives what the real checkpoint yields. `n_vocab` is the count of
`tokenizer.ggml.tokens` = 151748.

## Language-model tensors (section `gguf`, names llama.cpp style, exactly as Gemma 4 packs name theirs)
HF source prefix is `llm.` (`llm.model.layers.N...`, `llm.model.embed_tokens.weight`, `llm.model.norm.weight`,
`llm.lm_head.weight`). The checkpoint is BF16 throughout.

| pack tensor | from HF | format |
|---|---|---|
| `token_embd.weight` | `llm.model.embed_tokens.weight` [151748, 4096] | BF16 (type 30), as stored |
| `output.weight` + `output.scale` | `llm.lm_head.weight` [151748, 4096] (UNTIED: do not reuse the embedding) | F8_E4M3 rows (type 44) + F32 scale PER ROW [151748] |
| `output_norm.weight` | `llm.model.norm.weight` | F32 [4096] |
| `blk.N.attn_norm.weight` | `input_layernorm.weight` | F32 [4096] |
| `blk.N.ffn_norm.weight` | `post_attention_layernorm.weight` | F32 [4096] |
| `blk.N.attn_q_norm.weight` | `self_attn.q_norm.weight` | F32 [128], RAW (the converter folds nothing) |
| `blk.N.attn_k_norm.weight` | `self_attn.k_norm.weight` | F32 [128], RAW |
| `blk.N.attn_q.weight` + `.scale` | `self_attn.q_proj.weight` [4096, 4096] | F8_E4M3 + one F32 scale |
| `blk.N.attn_k.weight` + `.scale` | `self_attn.k_proj.weight` [1024, 4096] | F8_E4M3 + one F32 scale |
| `blk.N.attn_v.weight` + `.scale` | `self_attn.v_proj.weight` [1024, 4096] | F8_E4M3 + one F32 scale |
| `blk.N.attn_output.weight` + `.scale` | `self_attn.o_proj.weight` [4096, 4096] | F8_E4M3 + one F32 scale |
| `blk.N.ffn_gate.weight` + `.scale` | `mlp.gate_proj.weight` [12288, 4096] | F8_E4M3 + scale (default) or NVFP4_PLANES (type 45) with `--mlp-nvfp4` |
| `blk.N.ffn_up.weight` + `.scale` | `mlp.up_proj.weight` [12288, 4096] | same as gate |
| `blk.N.ffn_down.weight` + `.scale` | `mlp.down_proj.weight` [4096, 12288] | same as gate |

Shapes in `meta.tensors` follow Gemma 4's convention (GGUF order, innermost first). No padding: 12288 and 4096 are
multiples of 256. There is NO `post_attention_norm`, `post_ffw_norm`, `layer_scalar`, `layer_output_scale` in this model.
N = 0..35.

The engine (not the converter) folds the attention scale 1/sqrt(128) into its in-memory copy of `attn_q_norm`.

## The other modules (not read by the M1 engine; carried for the next milestones)
Three extra sections, each a complete **safetensors** file image (8-byte little-endian header length, JSON header,
tensor bytes), dtype and names exactly as in the checkpoint (BF16 stays BF16), HF names kept verbatim:
- `omni/vision`: every `vpm.*` and `resampler.*` tensor
- `omni/audio`: every `apm.*` and `audio_projection_layer.*` tensor
- `omni/tts`: every `tts.*` tensor
`meta.omni = {"vision": {"tensors": n, "bytes": b}, "audio": {...}, "tts": {...}}` records what was packed.
A converter flag `--llm-only` leaves the three sections out. These tensors do NOT go into `meta.tensors`.
The engine ignores sections it does not name. token2wav (assets/token2wav/*) is not packed.

## Tokenizer
- The checkpoint's `tokenizer.json` pre-tokenizer is the classic Qwen2/Qwen3 split, which is NOT basalt's `qwen35` split
  (qwen35 treats combining marks `\p{M}` as letters; this one does not):
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  followed by ByteLevel (add_prefix_space false, use_regex false). Normalizer: NFC. `ignore_merges` false.
- New pre-tokenizer name everywhere: `qwen2`.
  - Python: `tools/tokenizer.py` gains `qwen2` (owner: the converter author).
  - C++: a `qwen2` pre-tokenizer split function beside the existing `pretok_qwen35`, returned by the minicpmo adapter's
    `pretokenizer()` (owner: the engine author).
- Ground truth for both implementations (produced with Hugging Face `tokenizers` on the real file):
  `/private/tmp/claude-501/s/245218699731/scratchpad/fixtures/minicpmo_tokenizer_cases.json`
  (`{"cases": [{"text", "ids"}]}`, 20 cases incl. combining marks, CJK, emoji, special tokens). The real tokenizer.json
  (11 MB) is at `/private/tmp/claude-501/s/245218699731/scratchpad/minicpmo-ref/tokenizer.real.json`; the file named
  `tokenizer.json` beside it is only a git-LFS pointer. Copy what a test needs into the repo's test data as a SMALL
  fixture (the cases file is fine; do not commit the 11 MB file).
- Token names for the engine: eos `<|im_end|>` and `<|endoftext|>`, turn `<|im_start|>`, reply role `assistant`, system
  role `system`, image pad `<unk>` (id 128244). No video pad.

## Chat format
ChatML. The checkpoint's own chat template is in
`/private/tmp/claude-501/s/245218699731/scratchpad/minicpmo-ref/tokenizer_config.json` (`chat_template`); the
generation prompt ends `<|im_start|>assistant\n<think>\n\n</think>\n\n` (an empty think block). Follow the template, not
this summary, where they differ.

## Reference material (read-only)
- Notes: `/private/tmp/claude-501/s/245218699731/scratchpad/notes/` : `A-port-anatomy.md` (engine port map),
  `B-converter-pack.md` (pack format, converter), `C-vision-serve.md` (server, protocol), `D-minicpmo-spec.md` (the
  model, exact), `E-llamacpp-omni.md` (another C++ implementation).
- Model repo without weights: `/private/tmp/claude-501/s/245218699731/scratchpad/minicpmo-ref/`
- The fork: `/private/tmp/claude-501/s/245218699731/scratchpad/bo` (a symlink WITHOUT spaces to the repo; always use this
  path, because the real path contains a space and ten server tests fail only because of that space).

## Ground rules for everyone
- Branch `minicpmo-port` is checked out. Do NOT commit, push, amend or switch branches. Leave changes in the working tree.
- Stay inside the files you own (stated in your brief). If you need a change in someone else's file, write it in your
  report instead of making it.
- The repo's rules are in CONTRIBUTING.md and AGENTS.md at the repo root: read CONTRIBUTING.md before writing code
  (layering, file-length cap of 1000 lines, logging, tests every change needs). Treat them as project conventions.
- Report honestly: what was run and passed, what was run and failed, what could not be run here (anything needing a GPU).
