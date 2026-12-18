# D — MiniCPM-o 4.5 inference specification (from the HF repo, weights absent)

Source studied (read-only): `/private/tmp/claude-501/s/245218699731/scratchpad/minicpmo-ref`

Files read in full: `config.json`, `configuration_minicpmo.py` (260 lines), `modeling_minicpmo.py` (5094 lines, all of it),
`modeling_navit_siglip.py` (981), `processing_minicpmo.py` (1665), `utils.py` (2417), `tokenization_minicpmo_fast.py`,
`preprocessor_config.json`, `generation_config.json`, `added_tokens.json`, `special_tokens_map.json`,
`tokenizer_config.json` (parsed), `model.safetensors.index.json` (parsed), `assets/token2wav/flow.yaml`,
relevant README usage sections.

Abbreviations for line references: **M** = `modeling_minicpmo.py`, **U** = `utils.py`, **P** = `processing_minicpmo.py`,
**S** = `modeling_navit_siglip.py`, **C** = `configuration_minicpmo.py`.

Confidence legend used below:
- **[code]** read directly in this repo.
- **[json]** read from a JSON file in this repo.
- **[derived]** computed from the above (arithmetic shown).
- **[HF]** behaviour of the pinned external library (`transformers==4.51.0`, torch) that this repo calls but does not contain.
  These are from my knowledge of that library, NOT verified here. Treat them as "verify against the reference once".

Things that could not be checked at all: actual tensor shapes/dtypes inside the shards (the four `.safetensors` are
git-LFS pointers; the index JSON has names only), `tokenizer.json` (LFS pointer), and everything inside the external
`stepaudio2.Token2wav` / `minicpmo-utils` package.

---------------------------------------------------------------------------------------------------

## 1. Module inventory (from `model.safetensors.index.json`)

`metadata.total_size = 18,743,575,332` bytes; 1414 tensors; 4 shards. **[json]**

| prefix | tensors | layers (from names) | shard(s) |
|---|---|---|---|
| `llm.` | 399 | `llm.model.layers.0..35` = 36 | 1,2,3,4 |
| `vpm.` | 437 | `vpm.encoder.layers.0..26` = 27 | 4 |
| `apm.` | 367 | `apm.layers.0..23` = 24 | 1 |
| `tts.` | 194 | `tts.model.layers.0..19` = 20 | 4 |
| `resampler.` | 13 | single cross-attention | 4 |
| `audio_projection_layer.` | 4 | 2 linears | 1 |

Tensor-name families (layer index collapsed to `N`), with shapes **[derived]** from config:

**llm (Qwen3 decoder, no biases anywhere)**
- `llm.model.embed_tokens.weight` [151748, 4096]
- `llm.model.layers.N.input_layernorm.weight` [4096]
- `llm.model.layers.N.self_attn.q_proj.weight` [4096, 4096]
- `llm.model.layers.N.self_attn.k_proj.weight` [1024, 4096]
- `llm.model.layers.N.self_attn.v_proj.weight` [1024, 4096]
- `llm.model.layers.N.self_attn.o_proj.weight` [4096, 4096]
- `llm.model.layers.N.self_attn.q_norm.weight` [128]
- `llm.model.layers.N.self_attn.k_norm.weight` [128]
- `llm.model.layers.N.post_attention_layernorm.weight` [4096]
- `llm.model.layers.N.mlp.gate_proj.weight` [12288, 4096], `up_proj.weight` [12288, 4096], `down_proj.weight` [4096, 12288]
- `llm.model.norm.weight` [4096]
- `llm.lm_head.weight` [151748, 4096] (separate tensor: untied)
- count 1 + 36x11 + 1 + 1 = 399

**vpm (SigLIP NaViT)**
- `vpm.embeddings.patch_embedding.weight` [1152, 3, 14, 14], `.bias` [1152]
- `vpm.embeddings.position_embedding.weight` [4900, 1152]
- `vpm.encoder.layers.N.layer_norm1.{weight,bias}` [1152]
- `vpm.encoder.layers.N.self_attn.{q_proj,k_proj,v_proj,out_proj}.{weight,bias}` [1152,1152] / [1152]
- `vpm.encoder.layers.N.layer_norm2.{weight,bias}` [1152]
- `vpm.encoder.layers.N.mlp.fc1.{weight,bias}` [4304, 1152] / [4304]; `mlp.fc2.{weight,bias}` [1152, 4304] / [1152]
- `vpm.post_layernorm.{weight,bias}` [1152]
- count 3 + 27x16 + 2 = 437. No pooling head / no text tower in the checkpoint.

**apm (Whisper-medium encoder)**
- `apm.conv1.weight` [1024, 80, 3], `.bias`; `apm.conv2.weight` [1024, 1024, 3], `.bias`
- `apm.embed_positions.weight` [1500, 1024]
- `apm.layers.N.self_attn.q_proj.{weight,bias}`, `k_proj.weight` (**no k bias**), `v_proj.{weight,bias}`, `out_proj.{weight,bias}` [1024,1024]
- `apm.layers.N.self_attn_layer_norm.{weight,bias}`, `apm.layers.N.final_layer_norm.{weight,bias}` [1024]
- `apm.layers.N.fc1.{weight,bias}` [4096, 1024]; `fc2.{weight,bias}` [1024, 4096]
- `apm.layer_norm.{weight,bias}` [1024]
- count 5 + 24x15 + 2 = 367

**resampler**
- `resampler.query` [64, 4096]; `resampler.kv_proj.weight` [4096, 1152] (no bias)
- `resampler.attn.in_proj_weight` [12288, 4096] (rows 0..4095 = Wq, 4096..8191 = Wk, 8192..12287 = Wv), `attn.in_proj_bias` [12288]
- `resampler.attn.out_proj.{weight,bias}` [4096,4096]/[4096]
- `resampler.ln_q.{weight,bias}`, `ln_kv.{weight,bias}`, `ln_post.{weight,bias}` [4096]
- `resampler.proj` [4096, 4096] (applied as right-multiplication `x @ proj`, NOT a Linear weight — do not transpose)
- The 2D sin-cos position table is a non-persistent buffer (M3739) — not in the checkpoint, must be generated.

**audio_projection_layer**
- `linear1.{weight,bias}` [4096, 1024]/[4096]; `linear2.{weight,bias}` [4096, 4096]/[4096]

**tts (MiniCPMTTS)**
- `tts.emb_text.weight` [152064, 768]
- `tts.emb_code.0.weight` [6562, 768]
- `tts.head_code.0.parametrizations.weight.original0` [6562, 1] (g), `.original1` [6562, 768] (v) — weight-norm
- `tts.model.embed_tokens.weight` [32000, 768] (LlamaModel default vocab; **never used**, inputs are always embeddings)
- `tts.model.layers.N.{input_layernorm,post_attention_layernorm}.weight` [768]
- `tts.model.layers.N.self_attn.{q,k,v,o}_proj.weight` [768, 768]
- `tts.model.layers.N.mlp.{gate_proj,up_proj}.weight` [3072, 768], `down_proj.weight` [768, 3072]
- `tts.model.norm.weight` [768]
- `tts.projector_semantic.linear1.{weight,bias}` [768, 4096]/[768]; `linear2.{weight,bias}` [768, 768]/[768]
- `tts.projector_spk.linear1/linear2` same shapes (**unused at inference**: speaker embedding is always an empty tensor)
- count 1+1+2+1+20x9+1+4+4 = 194

**Shape cross-check [derived, verified by snippet]:** summing the element counts of every shape above gives
9,371,787,666 parameters (llm 8,189,195,264; vpm 417,792,240; apm 307,216,384; resampler 88,907,776;
audio_proj 20,979,712; tts 347,696,290). Times 2 bytes (bf16) = 18,743,575,332 = `metadata.total_size` **exactly**.
So the shape table is consistent with the checkpoint in aggregate (and the checkpoint is entirely 2-byte floats).

---------------------------------------------------------------------------------------------------

## 2. Language model

Class: `Qwen3ForCausalLM(config)` built from `MiniCPMOConfig(Qwen3Config)` (M117, C177). README says "Qwen3-8B".

| field | value | source |
|---|---|---|
| num_hidden_layers | 36 | config.json |
| hidden_size | 4096 | config.json |
| num_attention_heads | 32 | config.json |
| num_key_value_heads | 8 (GQA, each KV head shared by 4 Q heads) | config.json |
| head_dim | 128 | config.json |
| intermediate_size | 12288 (SwiGLU: `down(silu(gate(x)) * up(x))`) | config.json, hidden_act silu |
| vocab_size | 151748 (ids 0..151747; base BPE 0..151642 + added 151643..151747) | config.json, vocab.json |
| rope_theta | 1,000,000; rope_scaling null | config.json |
| rms_norm_eps | 1e-6 | config.json |
| tie_word_embeddings | false (separate `lm_head.weight`) | config.json + index |
| max_position_embeddings | 40960 | config.json |
| attention_bias | false (no q/k/v/o biases — confirmed by index: zero `.bias` tensors under `llm.`) | config.json + index |
| q/k norm | yes: `q_norm`, `k_norm` RMSNorm over head_dim=128 per layer (index has both) | index |
| torch_dtype | bfloat16 | config.json |
| bos/eos/pad | bos 151643, eos 151645 (`<|im_end|>`), pad `<|endoftext|>` 151643 | config.json, tokenizer_config |
| sliding_window / use_sliding_window / max_window_layers | null / false / 36 — unused | config.json |

Layer math **[HF: Qwen3]** — pre-norm decoder block:
`h += Attn(RMSNorm(h))`, `h += MLP(RMSNorm(h))`, final `norm`. Attention: `q = q_norm(q_proj(x).view(B,T,32,128))`,
`k = k_norm(k_proj(x).view(B,T,8,128))`, `v = v_proj(x).view(B,T,8,128)`; RoPE applied to q,k AFTER the norms; scale 1/sqrt(128);
causal. RoPE layout is the half-split form: `inv_freq_i = theta^(-2i/128)`, i=0..63; `ang = pos * inv_freq`;
`cos = cat(cos(ang), cos(ang))`, same for sin; `x' = x*cos + rotate_half(x)*sin`, `rotate_half(x) = cat(-x[64:], x[:64])`.
The repo's own cache-realign code reproduces exactly this layout (U960-1001 `get_rotary_cos_sin`, U375 `rotate_half`), which is good
evidence the layout is right. The KV cache stores **post-norm, post-RoPE keys** (that is why the sliding window can re-base keys by rotation).

`hidden_states[-1]` returned by the LLM is the output **after the final RMSNorm** **[HF]**; the repo relies on this:
`logits = lm_head(out.hidden_states[-1])[:, -1]` (U2102). This same post-norm vector is what conditions the TTS.

Embedding scale: none (`scale_emb` not in config; M498-501).

### Chat template (tokenizer_config.json `chat_template`) **[json]**
Qwen3 ChatML with thinking support plus one addition:
- system: `<|im_start|>system\n{content}<|im_end|>\n` only if `messages[0].role == 'system'`. **No default system prompt** is injected.
- user: `<|im_start|>user\n{content}<|im_end|>\n`
- assistant history: `<|im_start|>assistant\n{content}<|im_end|>\n` (`<think>` block re-inserted only after the last user query when reasoning content exists)
- generation prompt: `<|im_start|>assistant\n`, then if `enable_thinking is false`: `<think>\n\n</think>\n\n`,
  then if `use_tts_template is true`: `<|tts_bos|>`.
- tools branch: standard Qwen `<tools>` / `<tool_call>` text.
- Tokenizer: `MiniCPMOTokenizerFast(Qwen2TokenizerFast)`; `add_bos_token false` (no BOS is ever prepended); `model_max_length 131072`.

### System prompt conventions (`MiniCPMO.get_sys_prompt`, M287-369) **[code]**
System content is a list `[prefix_text, ref_audio(np 16 kHz), suffix_text]`; the audio becomes an `<|audio_start|>…<|audio_end|>` block.
- `mode="omni"`, en: prefix `Clone the voice in the provided audio prompt.`, suffix `As an assistant, you will speak using this voice style.`; without ref audio the system content is the empty string.
- `mode="audio_assistant"`, en: same prefix, suffix `Please assist users while maintaining this voice style. Please answer the user's questions seriously and in a high quality. Please chat with the user in a highly human-like and oral style. You are a helpful assistant developed by ModelBest: MiniCPM-Omni.`; without ref audio: `Use the <reserved_53> voice.` + suffix (`<reserved_53>` is NOT a token in vocab.json — it tokenizes as plain text).
- `mode="audio_roleplay"`: suffix `Try to role-play the character based on the audio prompt above.`
- `mode="voice_cloning"`: prefix only + audio.
- default: `You are a helpful assistant. You can accept audio and text input and output voice and text.`
- zh variants are in the same function.
- Duplex default system text: `Streaming Omni Conversation.` (M2700).
- Joining of content parts: `""` when `omni_mode or stream_input`, else `"\n"` (M1168-1171, M1864).

### `chat()` defaults (M1084-1289, `prepare_generation_config` M1043-1074) **[code]**
`do_sample=True` → `top_p 0.8, top_k 100, temperature 0.7, repetition_penalty 1.02`, **`num_beams 3`** unless `stream=True` (then 1);
`max_new_tokens 4096`, `max_inp_length 8192` (input ids truncated), terminators `<|im_end|>`, `<|endoftext|>`, `pad_token_id=0`.
`generation_config.json` (temperature 0.6, top_k 20, top_p 0.95) is overridden by these.
`use_tts_template` is forced True when any audio is in the messages (M1164).

---------------------------------------------------------------------------------------------------

## 3. Special tokens and ids **[json: added_tokens.json / tokenizer_config.json]**

Base vocab (`vocab.json`, 151,643 entries, ids 0..151642) contains `<unk>` = **128244**, `<s>` = 128245, `</s>` = 128247.
`<unk>` is `unk_token` and is the **placeholder id for every image/audio embedding row** before scatter.

| token | id | used by |
|---|---|---|
| `<|endoftext|>` | 151643 | pad / terminator |
| `<|im_start|>` | 151644 | ChatML |
| `<|im_end|>` | 151645 | eos / ChatML |
| `<think>` / `</think>` | 151667 / 151668 | empty think block (not "special") |
| `<image>` / `</image>` | 151669 / 151670 | image (overview) span |
| `<ref>` `</ref>` `<box>` `</box>` `<quad>` `</quad>` `<point>` `</point>` | 151671..151678 | grounding (unused in code) |
| `<slice>` / `</slice>` | 151679 / 151680 | HD slice span |
| `<image_id>` / `</image_id>` | 151681 / 151682 | image index prefix (chat only) |
| `<unit>` / `</unit>` | **151683 / 151684** | duplex one-second unit |
| `<answer>` `</answer>` `<focus>` `</focus>` `<line>` `</line>` `<perception>` `</perception>` `<source_image>` `</source_image>` `<image_save_to>` `</image_save_to>` | 151685..151696 | unused in code |
| `<|audio_start|>` / `<|audio|>` / `<|audio_end|>` | 151697 / 151698 / 151699 | audio span (`<|audio|>` unused) |
| `<|spk_bos|>` / `<|spk|>` / `<|spk_eos|>` | 151700 / 151701 / 151702 | only for `spk_bounds` bookkeeping (unused downstream) |
| `<|tts_bos|>` / `<|tts_eos|>` | **151703 / 151704** | spoken-answer span; `<|tts_eos|>` is a half-duplex terminator |
| `<|listen|>` / `<|speak|>` | **151705 / 151706** | duplex decision tokens |
| `<|interrupt|>` | 151707 | unused in code |
| `<|vad_start|>` / `<|vad_end|>` | 151708 / 151709 | unused in code |
| `<|emotion_start|>`/`_end|>`, `<|speed_start|>`/`_end|>`, `<|pitch_start|>`/`_end|>` | 151710..151715 | unused in code |
| `<|turn_bos|>` / `<|turn_eos|>` | 151716 / **151717** | `<|turn_eos|>` = duplex end-of-turn |
| `<|chunk_eos|>` / `<|chunk_bos|>` | **151718** / 151719 | `<|chunk_eos|>` = duplex chunk terminator |
| `<|chunk_tts_bos|>` / `<|chunk_tts_eos|>` | 151720 / **151721** | `<|chunk_tts_eos|>` = duplex chunk terminator |
| `<|tts_pad|>` | 151722 | always suppressed in duplex sampling |
| `<|timbre_7|>` … `<|timbre_31|>` | 151723..151747 | unused in code |
| Qwen leftovers `<|object_ref_*|>`, `<|box_*|>`, `<|quad_*|>`, `<|vision_*|>`, `<|image_pad|>`, `<|video_pad|>`, `<tool_call>`, `<|fim_*|>`… | 151646..151666 | unused |

Notes:
- `tokenizer_config.json` carries **`bad_token_ids`**: 6965 ids (min 7, max 151560, 6097 runs; includes raw-byte tokens 94..187,
  `(`=7, `)`=8, …). They are suppressed (logit = -inf) in **both** streaming paths (U81-83, M2581-2582). Load this list from the JSON.
- TTS-side ids that happen to reuse LLM numbers but index a different table (`tts.emb_text`): `audio_bos_token_id = 151687`,
  `text_eos_token_id = 151692` (config.json `tts_config`). They are NOT LLM tokens in this role.
- `_convert` strips any `<|listen|>` id from tokenized prompts (P1489-1493).
- `<|turn_bos|>`, `<|turn_eos|>` are in `special_tokens_map.json` and `added_tokens_decoder` but missing from `tokenizer_config.additional_special_tokens` (78 vs 80 entries). Harmless for id lookup.

---------------------------------------------------------------------------------------------------

## 4. Vision

### 4.1 SigLIP tower (`SiglipVisionTransformer`, S889-981) **[code + config.json]**
| field | value |
|---|---|
| layers | 27 (`drop_vision_last_layer: false` → all 27 used, M207) |
| width | 1152 |
| heads | 16 (head_dim 72) |
| MLP | 4304, `gelu_pytorch_tanh` (tanh-approx GELU) |
| LayerNorm eps | 1e-6 |
| patch | 14, Conv2d k=14 s=14 "valid", with bias |
| position table | learned, 70x70 = 4900 rows (`image_size 980 // 14`) |
| output | `post_layernorm(last layer)`; no pooling; shape [B, L, 1152] |

Block (S677-723): `h += attn(LN1(h))`; `h += fc2(act(fc1(LN2(h))))`. Attention (S372-445): q/k/v/out all with bias, scale `72^-0.5`
applied to the q·k product, softmax computed in fp32.

**Pixel layout fed to the conv** (P333-340 `reshape_by_patch`, M423-438): each image [3,H,W] is unfolded into patches in
row-major order and re-laid as a strip [3, 14, 14*L] where patch i occupies columns [14i, 14i+14). Batch is padded with zeros to the
longest strip: `pixel_values` = [B, 3, 14, 14*Lmax]. Equivalent to a per-patch linear on the (c, ky, kx)-flattened patch. `tgt_sizes[i] = (H/14, W/14)`.

**Variable-resolution position ids** (S324-369 `SiglipVisionEmbeddings.forward`):
```
boundaries = torch.arange(1/70, 1.0, 1/70)                  # 69 (or 70 with fp) edges k/70
frac_h = torch.arange(0, 1-1e-6, 1/nb_h)                    # i/nb_h, i = 0..nb_h-1   (nb_h = tgt_sizes[b][0])
frac_w = torch.arange(0, 1-1e-6, 1/nb_w)
bucket_h = torch.bucketize(frac_h, boundaries, right=True)  # = #edges <= value  ~ floor(70*i/nb_h)
bucket_w = torch.bucketize(frac_w, boundaries, right=True)
pos_id[r*nb_w + c] = bucket_h[r]*70 + bucket_w[c]
embeddings += position_embedding(pos_id)                    # nearest-bucket lookup, NO interpolation
```
Padded patch slots keep position id 0. Works for nb > 70 too (several patches share a bucket).
Fidelity warning: `1/nb_h` is a float32 tensor division and the comparison is float32 vs float32; where `i/nb` equals `k/70`
exactly (nb sharing factors with 70, e.g. 32: i=16 → 0.5) the result depends on rounding. Safest: dump the bucket table for
nb = 1..~110 from the reference once and embed it, instead of re-deriving `floor(70*i/nb)`.

**Padding attention mask** (M440-442, S949-960): `patch_attn_mask[b, :h*w] = True`; if any padding exists the tower gets an additive
[B,1,L,L] mask with dtype-min on padded **key** columns (`_prepare_4d_attention_mask`). An engine that runs each image at its own
length needs no mask and is equivalent. Vision batches are split at `vision_batch_size = 16` (M444-457).

### 4.2 Preprocessing / slicing (`MiniCPMVImageProcessor`, P125-405) **[code]**
Constants: `scale_resolution 448`, `patch_size 14`, `image_feature_size 64`, `norm_mean = norm_std = [0.5,0.5,0.5]`,
`max_slice_nums 9` in `preprocessor_config.json` (used by `chat()` when `max_slice_nums=None`); `config.slice_config.max_slice_nums = 1`;
both streaming modes default to **1** (M1921, M2782).

Pipeline per image: PIL RGB → slicing → `float32/255` → `(x-0.5)/0.5` → CHW → patch strip.

`get_sliced_grid(image_size=(W,H), max_slice_nums)` (P256-285):
```
ratio    = W*H / (448*448)
multiple = min(ceil(ratio), max_slice_nums)
if multiple <= 1: return None                      # no slicing
cands = [n for n in (multiple-1, multiple, multiple+1) if n != 1 and n <= max_slice_nums]
grids = all [m, n//m] with m | n, m = 1..n, for n in cands (in that order)      # grid = [cols, rows]
best  = argmin |log(W/H) - log(cols/rows)|   (first minimum wins, strict <)
```
`find_best_resize((w,h), 448, 14, allow_upscale)` (P152-160): if `w*h > 448*448` or allow_upscale: `r=w/h; h=int(448/sqrt(r)); w=int(h*r)`;
then each side → `max(round(side/14)*14, 14)` (**Python `round` = round-half-to-even**).

`slice_image` (P193-213):
- no grid: overview = bicubic resize to `find_best_resize(orig, allow_upscale=True)` (small images are upscaled to ~448^2 area).
- grid: overview = bicubic resize to `find_best_resize(orig)`; refine size (P162-176):
  `rw = ensure_divide(W, cols)`, `rh = ensure_divide(H, rows)`, cell = `find_best_resize((rw/cols, rh/rows), allow_upscale=True)`,
  `refine = (cell_w*cols, cell_h*rows)`; bicubic resize the original to `refine`, crop cells row-major (P178-191).
- order of images sent to the tower: **[overview, slice(0,0), slice(0,1), …]** (P249-253).
- Resize is `PIL.Image.resize(..., BICUBIC)` on uint8 (PIL's antialiased bicubic) — an exact port needs PIL-compatible resampling.

Placeholder text (P287-301, P215-232), chat/half-duplex paths:
`[<image_id>{idx}</image_id>]` + `<image>` + `<unk>`x64 + `</image>` + for each slice row: (`<slice>` + `<unk>`x64 + `</slice>`) x cols, rows joined by `"\n"`.
`use_image_id` default true in chat (preprocessor_config), **false** in half-duplex streaming (M1922). In duplex the wrappers are fed as
tokens directly with no `"\n"` between slice rows and no image id (M2956-2986).
`image_bound` = spans (start+1, end) between `<image>`/`<slice>` and `</image>`/`</slice>` (P1499-1514); embeddings are scattered there (M508-522).

### 4.3 Resampler (`Resampler`, M3694-3800; built at M215-222) **[code]**
`num_queries 64`, `embed_dim 4096`, `num_heads = 4096 // 128 = 32` (head_dim 128), `kv_dim 1152`, `max_size (70,70)`, LayerNorm eps 1e-6.
A single cross-attention; **no residual, no MLP, no self-attention**.

Forward, per image with `(h, w) = tgt_size`, `L = h*w` (M3757-3797):
```
x   = kv_proj(vision_out)                 # [L,1152] -> [L,4096], no bias
x   = ln_kv(x)
q   = ln_q(query)                         # [64,4096]
pos = pos_embed[:h, :w, :].reshape(L, 4096)        # row-major, cast to model dtype
out = MHA(query=q, key=x + pos, value=x, key_padding_mask)   # torch nn.MultiheadAttention, 32 heads, with biases
out = ln_post(out)
out = out @ proj                          # [64,4096]
```
MHA math: `Q = q Wq^T + bq`, `K = (x+pos) Wk^T + bk`, `V = x Wv^T + bv` (rows of `in_proj_weight` in q,k,v order), split into
32x128, `softmax(Q K^T / sqrt(128))`, concat, `out_proj` (with bias). **Position is added to keys only, not to values.**
`key_padding_mask[b, L_b:] = True` for batch padding (M3769-3775); not needed when running one image at a time.

2D sin-cos table (M3643-3691, numpy float32):
```
omega_k = 10000^(-k/1024), k = 0..1023                      # D/2 = 2048 dims per axis -> 1024 frequencies
pos_embed[r, c] = [ sin(c*omega) (1024), cos(c*omega) (1024), sin(r*omega) (1024), cos(r*omega) (1024) ]
```
Note the **column (w) coordinate comes first**: `np.meshgrid(grid_w, grid_h)` puts w in `grid[0]`, and the code calls that half
"emb_h" (M3656, M3667). Table is 70x70 and is regrown if an image has h or w > 70 (`_adjust_pos_cache`, M3741-3746).

**Video / temporal / "stack_frames": there is none in this repo.** No 3D resampler, no temporal position embedding, no
`batch_3d`-style code (grep for `stack_frames|temporal|3d` in the model/processor files finds nothing). `stack_frames` is an argument of
the external `minicpmo.utils.get_video_frame_audio_segments` (U2314-2343, README): it returns `video_frames` (1 per second),
1-second `audio_segments`, and optional `stacked_frames` which are ordinary composite **images** appended as extra frames
(README: `max_slice_nums=[2, 1]` for [frame, stacked frame]). To the model they are just more images → 64 tokens each.

Output: exactly **64 rows x 4096** per image/slice regardless of resolution.

---------------------------------------------------------------------------------------------------

## 5. Audio input

### 5.1 Mel front-end (`MiniCPMAAudioProcessor(WhisperFeatureExtractor)`, P567-707) **[code + HF defaults]**
`preprocessor_config.json` sets no audio fields, so WhisperFeatureExtractor defaults apply **[HF]**:
sample rate 16000, `n_fft 400`, `hop_length 160`, **80 mel bins**, `chunk_length 30 s` (480000 samples, 3000 frames),
mel filterbank slaney scale + slaney norm, 0–8000 Hz, 201 FFT bins, dither 0.
`_torch_extract_fbank_features` (P668-703):
```
window = hann(400) (periodic); stft = torch.stft(n_fft=400, hop=160, center=True, reflect pad)
power  = |stft[..., :-1]|^2                    # drop last frame  -> T = n_samples // 160
mel    = filters^T @ power;  log = log10(max(mel, 1e-10))
if dynamic_log_norm:  log = max(log, log.max() - 8.0)        # max over the whole (mel x time) of that item
else:                 log = max(log, -10.0)                   # effectively a no-op floor
out = (log + 4) / 4
```
`dynamic_log_norm` defaults True (range 8 dB) but is **mutable shared state** on the single feature extractor (see 5.3 and Open Questions).

Offline path (P435-507 `process_audio_batch`, P1456-1472): audio is cut into ≤30 s pieces; each is zero-padded to 30 s for the STFT, then
features are truncated to `ceil(n_samples/160)` frames (`attention_mask.sum`).

### 5.2 Whisper encoder (`MiniCPMWhisperEncoder`, M3884-4060; layer M3803-3880) **[code + config.json]**
whisper-medium encoder: **24 layers, d_model 1024, 16 heads (head_dim 64), FFN 4096, GELU**, `max_source_positions 1500`,
`num_mel_bins 80`. Conv stem: `gelu(conv1(k=3,s=1,p=1))`, `gelu(conv2(k=3,s=2,p=1))` → T' = floor((T-1)/2)+1 (50 Hz).
`h = conv_out + embed_positions[offset : offset+T']`. Pre-LN layers: `h += attn(LN(h))`, `h += fc2(gelu(fc1(LN(h))))`; final `layer_norm`.
Attention **[HF WhisperAttention]**: q scaled by `64^-0.5` before the product; q/v/out have bias, k has none; LayerNorm eps 1e-5 (torch default).
Layer used: `audio_encoder_layer = -1` → `hidden_states[-1]` = output **after** the final `layer_norm` (M133, M4045-4048).

### 5.3 Projection and pooling (M130-132, M618-624, M4063-4073) **[code]**
```
proj = linear2(relu(linear1(enc)))        # 1024 -> 4096 -> 4096, ReLU, both with bias; applied at 50 Hz
emb  = AvgPool1d(kernel=5, stride=5)(proj over time)     # floor(T'/5) rows; pooling is AFTER projection
```
Rates: 100 mel frames/s → 50 encoder frames/s → **10 embedding rows per second** (4096-d each).
Count formula (M404-412): `after_cnn = (T-1)//2 + 1`; `rows = (after_cnn - 5)//5 + 1`.

### 5.4 Offline (non-streaming) attention pattern (`get_audio_embedding`, M645-723)
`chat()`/`generate`/`forward` call it with `chunk_length = config.audio_chunk_length = 1.0` → `subsequent_chunk_mask(size, chunk_size=50,
num_left_chunks=-1)` (M371-402): encoder frame i may attend to frames `[0, (i//50 + 1)*50)` — full past, bidirectional inside its own
1-second chunk. This is exactly what the streaming cache computes, so offline and streaming agree (up to mel normalisation).
Exception: the **half-duplex system-prompt prefill** goes through `get_omni_embedding(..., stream_input=False)` with the default
`chunk_length=-1` → **full bidirectional attention** for the reference audio (M1939-1941, M725). Duplex `prepare` uses 1.0 (M2729).

### 5.5 Streaming encoding (`get_audio_embedding_streaming`, M528-643; encoder M3944-3989)
State: `self.audio_past_key_values` = per-layer self-attention K/V of all previous encoder frames (EncoderDecoderCache; 24 layers,
K and V each [1,16,T,64]).

Per call (batch 1 only):
1. `cache_len = cached frames`; `max_seq_len = (mel_frames-1)//2+1`. If `cache_len + max_seq_len >= 1500` → **cache is dropped
   (set to None)** and this chunk starts again at position 0 with no history (M565-572). No overlap/crossfade.
2. Conv stem on the new mel frames only; with `use_extra_context` drop `prefix_to_remove = (prefix_extra_frames+1)//2` leading and
   `suffix_to_remove = (suffix_extra_frames+1)//2` trailing conv outputs (M3944-3955).
3. Positional offset: `embed_pos[cache_len : cache_len + T']` (M3970-3985).
4. Layers run on the new frames only; each layer appends its K/V to the cache; new frames attend to **all cached frames + all new
   frames** (attention mask is all zeros, M592-596). Old frames are never recomputed → causal across chunks, bidirectional inside.
5. `audio_projection_layer` → `AvgPool1d(5)` → rows.

Streaming mel (`StreamingMelProcessorExact`, P710-1004; configured by `init_streaming_processor`, M160-174: `mode="exact"`,
`enable_sliding_window=True`, trigger 30 s, stride 10 s):
- Keeps the whole waveform in a buffer and **recomputes the mel over the whole buffer each call** (P783-801), then emits only the new
  "stable" frames (frame centre + 200 samples ≤ buffer length; P803-810).
- Emits global frames `[core_start - R, core_start + chunk_frames + R)` clipped at 0, where `chunk_frames = 100` and
  `R = cnn_redundancy_frames = (cnn_redundancy_ms*16)//160` (P874-890).
- Normalisation switch (P786-794): buffer < 5 s (80000 samples) → fixed floor (-10, i.e. no clipping); buffer ≥ 5 s → dynamic
  `max - 8` where the max is over **the entire current buffer** (including the not-yet-stable tail frames). An incremental C++ STFT
  therefore also needs a running max over the buffer window.
- Buffer sliding (P812-855): when the buffer reaches ≥ 480000 samples it drops the oldest 160000 (10 s), `base_T += 1000`. So the
  max-window oscillates between 20 and 30 s. First slide happens on the 30th chunk.
- First chunk size: `first_chunk_samples = floor(round(first_chunk_ms*16)/160)*160` → for 1035 ms: **16480 samples (1030 ms)**; later
  chunks 16000 samples (P743-749).

**Duplex numbers** (`CHUNK_MS 1000`, `FIRST_CHUNK_MS 1035`, `CNN_REDUNDANCY_MS 20` → R = 2; M2461-2463, M3044-3113) **[derived]**:
| | samples consumed | mel frames emitted | prefix/suffix extra | conv2 out | kept | rows |
|---|---|---|---|---|---|---|
| chunk 0 | 16480 (input left-padded with zeros up to 16560 if shorter; 80 samples stay buffered) | 102 (global 0..101) | 0 / 2 | 51 | 50 | 10 |
| chunk k≥1 | 16000 | 104 (global 100k-2 .. 100k+101) | 2 / 2 | 52 | 50 | 10 |

The 2-frame margins make the conv stem bit-equivalent to the offline stem at chunk borders (the trimmed outputs are the ones touched
by zero padding). Whisper cache grows 50 frames per unit; reset rule fires when `cache_len + 52 >= 1500`, i.e. at `cache_len = 1450`
→ **hard context reset whenever 29 chunks are cached**: audio units 30, 59, 88, … (1-indexed) start with an empty Whisper cache at
position 0.

**Half-duplex numbers** (`MiniCPMO` defaults `CNN_REDUNDANCY_MS = 0`, M149-152; first chunk left-padded to 16560 samples, M1910-1915):
100 mel frames per chunk, `use_extra_context` is NOT forwarded (`get_omni_embedding` calls the streaming function with defaults,
M736-737) → 50 frames → 10 rows; the conv stem sees zero padding at chunk borders (slightly different from offline).

### 5.6 Placeholder layout (`get_audio_placeholder`, P1025-1064; bounds P1516-1520; fill M725-803)
`n = ceil(samples/160)`; `n = (n-1)//2+1`; `rows = (n-5)//5+1`.
- un-chunked (`chat()` default, half-duplex prefill): `<|audio_start|>` + `<unk>` x rows + `<|audio_end|>` per audio item.
- `stream_input=True` in `chat()`: repeated blocks of `<|audio_start|>` + `<unk>`x10 + `<|audio_end|>` (last block shorter).
- A 1-second (16000-sample) segment → 12 tokens: start + 10 rows + end.
- `audio_bounds` = (index after `<|audio_start|>`, index of `<|audio_end|>`); embeddings overwrite the `<unk>` rows. With
  `config.stream_input = true` all audio rows of the sample are concatenated and poured into the bounds in order (M748-760).
- **Duplex does not use these wrappers for live audio**: the 10 rows are fed bare inside `<unit>` (see 6). Only the reference audio in
  the system prompt is wrapped in `<|audio_start|>…<|audio_end|>`.

---------------------------------------------------------------------------------------------------

## 6. Full-duplex mode (`MiniCPMODuplex`, M2438-3640; decoder `StreamDecoder`, U1187-2209)

`MiniCPMO.as_duplex()` (M2429-2435) → `MiniCPMODuplex.from_existing_model` (M2472-2624): wraps the same model, calls `init_tts`,
overwrites `model.CHUNK_MS/FIRST_CHUNK_MS/CNN_REDUNDANCY_MS/SAMPLE_RATE` (1000 / 1035 / **20** / 16000), builds a `StreamDecoder`
with `forbidden_token_ids = [<|tts_pad|> 151722] + bad_token_ids`; the decoder appends `<|chunk_eos|>` to that list itself (U1240).

Defaults (`_default_duplex_params`, M2446-2470): `generate_audio True`, `ls_mode "explicit"`, `max_new_speak_tokens_per_chunk 20`,
`text_repetition_penalty 1.05`, `temperature 0.7`, `top_k 100`, `top_p 0.8`, `text_repetition_window_size 512`,
`listen_prob_scale 1.0`, `force_listen_count 0`, `tts_temperature 0.8`, `tts_repetition_penalty 1.05`, `n_timesteps 10`,
`sliding_window_mode "off"`, `basic_window_high_tokens 8000`, `basic_window_low_tokens 6000`, `context_previous_max_tokens 500`,
`context_max_units 24`. (`streaming_generate` takes its sampling values from its own arguments, whose defaults are the same numbers, M3151-3163.)

### 6.1 LLM driver primitives
`feed(embeds[L,4096], return_logits)` (U2079-2103): one LLM forward of L new rows with
`position_ids = arange(cache_len, cache_len+L)` (position == index in the cache, always), `past_key_values = cache`, no attention mask;
returns `logits = lm_head(final_norm_hidden)[:, -1]` and the final-norm hidden states [1,L,4096]. Logits stay in the model dtype (bf16).

### 6.2 Session start (`prepare`, M2692-2774)
Fed one token per forward:
```
"<|im_start|>system\n" + prefix_system_prompt            # default "Streaming Omni Conversation."
[ "\n<|audio_start|>"  + <ref-audio rows> ]              # only if ref_audio given; offline whisper, chunk_length=1.0, fed in one forward
[ "<|audio_end|>" ] + "<|im_end|>"
```
There is **no `"\n"` after `<|im_end|>`** and no user/assistant role markers afterwards. The cache length after this is registered as
the protected system length (`register_system_prompt`, U1383). `prepare` also resets the mel processor and the token2wav caches
(`prompt_wav_path` → `set_stream_cache`), and sets the token2wav buffer to `[4218]*3` (silence tokens).

### 6.3 One-second unit — prefill (`streaming_prefill`, M2776-3148)
Mode = OMNI (frames+audio) / VISION / AUDIO / TEXT. Sequence fed:
```
<unit>                                                   # 151683, forced
for each frame:   <image> [64 rows] </image>             # 151669 … 151670, overview image
                  { <slice> [64 rows] </slice> } x (cols*rows)     # only if max_slice_nums > 1 produced a grid; row-major, no "\n"
[10 audio rows]                                          # bare, one forward; pending_logits taken at the LAST audio row
[text tokens]                                            # optional text_list, fed after audio
```
`pending_logits` = logits at the last fed position: last audio row (AUDIO/OMNI), last `</image>`/`</slice>` (VISION), last text token (TEXT).
In mixed mode with text, text is fed **after** the logits were captured (M3115-3138) — see Open Questions.
Audio bookkeeping: incoming samples are appended to `audio_buffer`; chunk 0 is left-zero-padded to 16560 samples, 16480 are consumed;
later chunks consume 16000 (M3047-3113). If not enough audio is buffered the function returns failure **after** `<unit>` (and images)
were already fed (M3059-3063).
Token cost per unit (prefill part): 1 + 66 per image/slice + 10 audio.

### 6.4 One-second unit — generate (`streaming_generate`, M3150-3405)
```
logits = pending_logits                                   # if None -> return "listen" silence without feeding anything
for j in 0 .. max_new_speak_tokens_per_chunk-1 (=19):
    if j == 19 and ls_mode == "explicit":                 # budget exhausted
        feed(<|chunk_eos|>); break                        # FORCED, 151718
    tok = <|listen|> if force_listen else decode(logits)  # SAMPLED (6.5)
    if tok == <|listen|> and not current_turn_ended:      # cannot listen mid-turn
        tok = <|tts_bos|>                                 # FORCED substitution, 151703
    is_listen = (tok == <|listen|>)
    if tok in {<|listen|> 151705, <|chunk_eos|> 151718, <|chunk_tts_eos|> 151721}:
        feed(tok)                                         # explicit mode: terminator is fed
        break
    current_turn_ended = False
    if tok != <|speak|>: res_ids.append(tok)
    logits, hidden = feed(tok)                            # hidden = final-norm state at tok's own position
    end_of_turn = (tok == <|turn_eos|> 151717);  if end_of_turn: current_turn_ended = True
    if j != 0: unit_tokens.append((tok, hidden))          # j == 0 token (normally <|speak|>) is NOT passed to TTS
feed(</unit>)                                             # FORCED, 151684
register_unit_end(...); enforce window (6.7)
if is_listen: return 1 s of silence (24000 zeros @ 24 kHz), no TTS call
else: TTS on unit_tokens (section 7.3)
```
Forced tokens: `<unit>`, image/slice wrappers, budget `<|chunk_eos|>`, `</unit>`, `<|listen|>` under `force_listen_count`,
`<|tts_bos|>` substitution. Everything else is sampled, including the first token (`<|speak|>`/`<|listen|>`), text,
`<|turn_eos|>`, `<|chunk_tts_eos|>`, `<|chunk_eos|>`.

Budgets: at most 19 sampled tokens per unit (j = 0..18), i.e. first token + **≤ 18 text tokens**, then the forced `<|chunk_eos|>`.
A listen unit with audio only costs 13 cache slots (`<unit>` + 10 + `<|listen|>` + `</unit>`); with one image 79.
Text returned for the unit = `decode(unit_tokens, skip_special_tokens=True)`; that is the only "text chunking" in duplex —
the model itself ends a chunk by emitting a chunk terminator, otherwise the budget does.
`end_of_turn` reflects only the **last non-terminator token** fed in the unit; the loop does not break on `<|turn_eos|>`.

### 6.5 Listen-vs-speak decision and sampling (`StreamDecoder.decode`, U2105-2209)
There is **no threshold and no explicit logit comparison** with default settings. The decision is simply the first sampled token.
Exact procedure for every sampled token:
```
logits = pending.clone()                                  # [1, 151748], bf16
# (a) chunk_eos pre-check on the RAW distribution, temperature 1, no filtering:
s = multinomial(softmax(logits[0]))        (greedy mode: argmax)
if s == <|chunk_eos|>: return <|chunk_eos|>               # not recorded in generated_tokens
# (b) main draw
logits[:, forbidden] = -inf                               # <|tts_pad|>, 6965 bad_token_ids, <|chunk_eos|>
for t in unique(generated_tokens[-512:]):                 # repetition penalty 1.05
    logits[0, t] /= 1.05                                  # PLAIN DIVISION regardless of sign (negative logits get MORE likely)
if listen_prob_scale != 1: logits[0, self.listen_id] *= listen_prob_scale      # default 1.0 -> skipped
if listen_top_k is not None and rank(self.listen_id) < listen_top_k: return self.listen_id   # default None -> skipped
logits = logits / 0.7
logits = top_k_top_p_filtering(logits, top_k=100, top_p=0.8)   # U1161-1184: keep >= k-th value; nucleus keeps first token crossing p
tok = multinomial(softmax(logits))
generated_tokens.append(tok)                              # special_token_ids = [] so EVERY sampled token incl. <|listen|>/<|speak|> is recorded
```
Consequences worth copying exactly:
- Two RNG draws per decoded token (pre-check + main), one if the pre-check hits.
- P(listen at j=0) = (1 - p_raw(chunk_eos)) * p_filtered(listen); `<|listen|>` and `<|speak|>` are themselves subject to the 1.05
  repetition division once they have appeared in the last 512 sampled tokens.
- `<|chunk_eos|>` can only come from the pre-check (it is masked in the main draw) or from the budget.
- Forced tokens are never added to `generated_tokens`.
- `self.listen_id` inside the decoder is `tokenizer.eos_token_id` = `<|im_end|>` 151645, **not** `<|listen|>` 151705 (U1191). With the
  default `listen_prob_scale=1.0`, `listen_top_k=None` those two knobs are inert; if enabled they act on `<|im_end|>`.

### 6.6 What a "speak" unit means
Any unit whose last sampled token is not `<|listen|>`. Typical shapes implied by the code:
`<unit>…<|speak|> t1 … tn <|chunk_eos|></unit>`, `…<|speak|> t1 … <|turn_eos|> <terminator></unit>`,
`…<|chunk_tts_eos|></unit>` (no new text → TTS continues on audio alone, condition = `[audio_bos]`).
Mid-turn the model cannot return to listening until it has emitted `<|turn_eos|>` (substitution rule above).

### 6.7 KV-cache sliding window (duplex)
Default **off** (cache grows without bound). Bookkeeping: `register_unit_start` records cache length before `<unit>`;
`register_unit_end` (after `</unit>`) stores `{unit_id, length, type, generated_tokens, generated_text, is_listen}` (U1338-1381).

**"basic" mode** (`enforce_window`, U1453-1494; `drop_tokens_from_cache`, U1046-1157) — runs after every unit:
- trigger: cache length > 8000; then drop the **oldest non-system units, whole units at a time**, until length ≤ 6000.
- kept: `[0, preserve)` = system prompt (incl. ref-audio rows), untouched. Dropped: `[preserve, preserve+len)`.
- suffix K tensors of every layer are **re-based**: `base = cos_old*k - sin_old*rot(k)`; `k' = cos_new*base + sin_new*rot(base)` with
  old positions `preserve+len …` and new positions `preserve …`, theta 1e6, head_dim 128 (U1004-1043). **V is not touched and nothing
  is recomputed** (remaining tokens keep hidden states that attended to the dropped ones).
- After the drop, positions are again == cache index, so new tokens continue from the compacted length (`feed`). `_position_offset`
  is incremented but never used for position ids.

**"context" mode** (`enforce_window_with_context`, U1917-1963; `_update_previous` U1797-1854; `_rebuild_cache_with_previous` U1565-1694):
- trigger: number of stored units > 24; drop oldest unit(s) until ≤ 24.
- the generated text tokens of each dropped non-listen unit (special tokens filtered) are appended to a "previous" buffer:
  `tokens("\n\nprevious: ") + content`, content capped at the latest 500 tokens.
- cache is rebuilt as `[prefix KV kept] + [fresh forward of previous-tokens + suffix-tokens, positions from prefix_len] +
  [remaining units' KV with keys RoPE-rotated to their new start]`. Suffix = `[<|audio_end|>]<|im_end|>`. If nothing textual was
  dropped and no previous exists, only the slice + key rotation is done.

### 6.8 How the other modes differ
| | text / offline `chat()` (M1084) | half-duplex streaming (M1819-2427) | full duplex |
|---|---|---|---|
| framing | full ChatML prompt rebuilt each call, HF `generate` | ChatML with persistent LLM KV cache; one open user turn fed in pieces | system block then `<unit>…</unit>` units, no roles |
| audio in | `<|audio_start|>`+rows+`<|audio_end|>`, offline whisper with 1 s chunk mask | same wrappers per 1 s piece, streaming whisper cache | bare 10 rows per unit, streaming whisper cache |
| when to answer | caller | caller (external VAD) calls `streaming_generate` | model decides every second |
| answer prefix | template: `<|im_start|>assistant\n<think>\n\n</think>\n\n[<|tts_bos|>]` | `bos_input` = `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|tts_bos|>` (M2044-2051) | sampled `<|speak|>` |
| stop | `<|im_end|>`, `<|endoftext|>` | `<|tts_eos|>`, `<|im_end|>`, `</s>`(128247) (M2069) | chunk terminators / `<|turn_eos|>` |
| sampling | T 0.7, top-p 0.8, top-k 100, rep 1.02, num_beams 3 (1 if stream) | T 0.7, top-p 0.8, top-k 100, rep 1.02 over last 128 generated + current chunk, length_penalty 1.0 (README suggests 1.1), max_new_tokens 256 | 6.5 |
| suppressed tokens | none | 23 punctuation tokens + bad_token_ids (U54-83) | `<|tts_pad|>` + bad_token_ids + `<|chunk_eos|>` |
| window | none | rounds dropped when cache > 8000 down to ≤ 6000, system kept, keys re-based (M1586-1605) | off by default |

Half-duplex suppressed punctuation (U54-80): `: ： ； # “ ” ‘ ’ @ * 【 】 「 」 ( ) （ ） [ ] & / $` passed through
`convert_tokens_to_ids`. Per vocab.json only `:`=25, `#`=2, `@`=31, `*`=9, `(`=7, `)`=8, `[`=58, `]`=60, `&`=5, `/`=14, `$`=3 are
single tokens; the other 12 are not in the vocab and resolve to the unk id 128244 **[HF]**, so `<unk>` is suppressed too.
Half-duplex sampling order per token (U176-254): fp32 logits → forbidden = -inf → repetition penalty (sign-aware) → length penalty on
terminators → `/T` → top-k → top-p → multinomial.

Half-duplex prompt pieces (M1870-1907): first system prefill → chat template text `<|im_start|>system\n…<|im_end|>\n`;
first piece of a user turn → `<|im_start|>user\n` + content; later pieces → content only; first piece of a user turn after a
generation → `<|tts_eos|><|im_end|>\n<|im_start|>user\n` + content (`llm_generate_completed` is never set True, so the
`<|tts_eos|>` form is always used). LLM text is produced in chunks of 10 tokens (first chunk generates 11, U118-305, M2225-2302); for
each token the TTS receives the hidden state of the position where that token is the **input**.

---------------------------------------------------------------------------------------------------

## 7. Speech output

### 7.1 TTS module (`MiniCPMTTS`, M4204-4966) **[code + config.json tts_config]**
- Backbone: `LlamaModel` — **20 layers, hidden 768, 12 heads, 12 KV heads (no GQA), head_dim 64, MLP 3072 (SwiGLU), max positions 4096**;
  LlamaConfig defaults **[HF]**: RoPE theta 10000, RMSNorm eps 1e-6, no biases. Output = final-norm hidden.
- `emb_text`: Embedding(152064, 768), indexed by **LLM token ids** (and by 151687 = audio BOS, 151692 = text EOS).
- `emb_code[0]`: Embedding(6562, 768) for audio tokens; `num_vq = 1`.
- `head_code[0]`: weight-normed Linear(768 → 6562, no bias): `W[i,:] = g[i] * v[i,:] / ||v[i,:]||`.
- `projector_semantic`: `Linear(4096→768)` → ReLU → `Linear(768→768)` (`projector_type "mlp"`, M4292-4301).
- `condition_type "hidden_text_merge"`, `normalize_projected_hidden true`, `attention_type "full_attention"`,
  `audio_tokenizer_type "s3tokenizer"` (switched to `"s3tokenizer_step_audio"` by `init_tts`, M255-267).
- Audio token vocabulary: ids 0..6560 = S3 speech tokens (matches `flow.yaml vocab_size: 6561`), **6561 = EOS** (`num_audio_tokens - 1`).
  Token rate 25 Hz. Silence token **4218** is used as a 3-token prefix for the vocoder buffer.

Conditioning per text token (M1308-1319, M2277-2283, M3508-3544):
```
cond_i = emb_text(token_i) + L2normalize( projector_semantic( llm_final_norm_hidden_at_position_of_token_i ) )
```
Speaker embedding is always an empty tensor (voice comes from the LLM hidden states + the token2wav prompt wav).

### 7.2 Sequence layouts
- Non-streaming (`_generate_speech_non_streaming`, M1291-1370; `generate`, M4304-4501):
  `[cond_1 … cond_n, emb_text(151692), emb_text(151687)]` then audio tokens autoregressively, positions 0,1,2,…;
  `min_new_token 50`, `max_new_token 2048`, stop at 6561.
- Half-duplex streaming (`TTSStreamingGenerator.generate_with_buffer`, U686-890): for each 10-token LLM chunk:
  `[cond x10] [+ emb_text(151692) if last chunk] [emb_text(151687)]`, then audio tokens until the TTS samples EOS 6561 (meaning "wait for
  more text") or 500; EOS is not fed back. Positions continue across chunks (`text_start_pos += cond_len + n_audio`), one KV cache for
  the whole turn (full attention). Tokens are released in groups of 25.
- Duplex (`generate_chunk`, M4713-4859, called at M3355-3366): per speak unit
  `[cond for the ≤18 unit tokens (incl. <|turn_eos|> when present)] [emb_text(151687)]`, then audio tokens. **No text-EOS embedding in
  duplex.** `position_ids` start at `tts_text_start_pos`; `tts_text_start_pos += cond_len + n_new`; KV cache kept across units of the
  turn; both reset at end of turn (M3371-3377).

### 7.3 Duplex per-unit audio budget (M3342-3366, M4756-4859)
`max_new_token = 26`, `min_new_tokens = 26` normally → EOS is masked for every step → the loop runs t = 0..25, feeds tokens 0..24 and
**returns exactly 25 tokens (1.00 s)**; the 26th sampled token is discarded and not in the KV cache.
At the first unit of a turn (`tts_text_start_pos == 0`) and at `end_of_turn`: `min_new_tokens = 0` → EOS allowed → 0..25 tokens.
At most 25 tokens are produced after `<|turn_eos|>` before the TTS state is reset.

### 7.4 TTS sampling
| path | temperature | repetition penalty | top-p / top-k | notes |
|---|---|---|---|---|
| duplex `generate_chunk` | 0.8 | 1.05, window = last 16 tokens of the **current call only** | **none** (warpers are built but not applied, M4733-4829) | plain multinomial over 6562 |
| half-duplex streaming | 0.8 | 1.05, last 16 tokens of the whole turn | top-p 0.85 then top-k 25, each min_keep 3 | `TTSSamplingParams`, U453-461 |
| non-streaming | 0.8 | 1.05, last 16 | top-p 0.85 then top-k 25 | EOS masked for first 50 steps |
Order: `logits / T` → repetition processor → warpers → EOS masking → softmax → multinomial. No processor/warper on the very first audio
token. Repetition processor (`CustomRepetitionPenaltyLogitsProcessorRepeat`, M4969-4991): `alpha = 1.05^count(token in window)`;
`score<0 ? score*alpha : score/alpha`.

### 7.5 token2wav (NOT in this repo)
`init_tts` (M255-267): `from stepaudio2 import Token2wav` (pip `minicpmo-utils[all]`), `Token2wav(model_dir, float16, n_timesteps=10)`.
Assets it loads (all git-LFS pointers here except the yaml): `assets/token2wav/flow.pt` (623 MB), `flow.yaml`, `hift.pt` (83 MB),
`campplus.onnx` (28 MB), `speech_tokenizer_v2_25hz.onnx` (496 MB).
`flow.yaml` **[file]**: `cosyvoice2.flow.flow.CausalMaskedDiffWithXvec` (input 512, mel 80, spk_embed 192, vocab 6561);
encoder `UpsampleConformerEncoderV2` (6 blocks + 4 up blocks, up_stride 2, 8 heads, 2048 FFN, rel-pos, `pre_lookahead_len 3`);
decoder `CausalConditionalCFM` (`inference_cfg_rate 0.7`) with `DiT` estimator (in 320, out 80, depth 16, 8 heads x 64, hidden 512, mlp 4.0).
HiFT vocoder hyper-parameters are not in the yaml (hard-coded in the external package). Output 24 kHz.
API surface used by this repo: `__call__(tokens, prompt_wav_path) -> wav bytes`; `set_stream_cache(prompt_wav) -> (flow_cache, hift_cache)`;
attributes `cache`, `stream_cache`, `hift_cache_dict`, `flow.pre_lookahead_len`; `stream(tokens, prompt_wav=…, last_chunk=…,
return_waveform=…)` → int16 LE PCM bytes (or float waveform).
Roles **[external knowledge, unverified]**: CAM++ = speaker x-vector from the prompt wav; speech tokenizer onnx = S3 tokens of the
prompt wav; flow = tokens → 80-bin mel with 10 Euler steps and CFG 0.7; HiFT = mel → 24 kHz wave (960 samples per token).

Chunking around token2wav:
- Duplex (`_generate_waveform_from_tokens`, M3546-3614): buffer starts as `[4218,4218,4218]` each turn; append new tokens; while
  `len >= 25 + 3`: `stream(buffer[:28])`, `buffer = buffer[25:]`. First unit of a turn uses a flush loop (`while len >= 8: n = min(28,len);
  stream(buffer[:n]); buffer = buffer[min(25, n-3):]`). At end of turn: `stream(buffer, last_chunk=True)`, clear, then reload the base
  flow/hift caches. PCM → float32/32768; if not last and shorter than 24000 samples, **left-pad with zeros to 1 s**.
- Half-duplex (M2349-2416): same 3-token silence prefix, `stream(buffer[:28], last_chunk=…, return_waveform=True)`, `buffer = buffer[25:]`,
  final flush with `last_chunk=True`.

### 7.6 Needed from elsewhere (not in the repo)
- weights: the four `.safetensors` shards; `tokenizer.json` (rebuildable from `vocab.json` + `merges.txt` + added tokens);
- all of token2wav: flow + HiFT + CAM++ + speech-tokenizer code and weights (`stepaudio2`/`cosyvoice2` in `minicpmo-utils`);
- `minicpmo.utils.get_video_frame_audio_segments` / `generate_duplex_video` (video I/O, stacked frames);
- library behaviour: Qwen3/Llama/Whisper layer math, WhisperFeatureExtractor mel filters, HF TopP/TopK warpers, PIL bicubic.

---------------------------------------------------------------------------------------------------

## 8. Shape facts for buffer sizing

Interfaces:
- image patch strip in: [3, 14, 14*L]; patch embeds [L, 1152]; **vision out [L, 1152] → resampler out [64, 4096]**.
  L = (H/14)*(W/14) of the resized image; ≈1024 for a square image (32x32), about ≤1064 for sane aspect ratios; not hard-bounded
  (very elongated images give more because each side is clamped to ≥14 px). Position table 4900 x 1152; sin-cos table 70x70x4096 (regrows).
- mel: [80, T]; duplex 102 (first) or 104 frames per unit; offline ≤ 3000.
- whisper: [T', 1024], T' ≤ 1500; streaming K/V per layer [1,16,≤1500,64] x2 x24 layers (49,152 values per cached frame).
- **audio enc [T', 1024] → projection [T', 4096] → pooled [T'/5, 4096]**: 10 rows per second; 300 rows per 30 s.
- LLM: embeddings and hidden **4096**; logits 151748; KV per layer K,V = [1, 8, T, 128] → 2 x 1024 values per token per layer,
  36 layers → 73,728 values/token (≈147 KB/token in 16-bit). 8000-token window ≈ 1.18 GB.
- per-unit LLM tokens (duplex): 1 (`<unit>`) + 66 per image/slice + 10 audio + ≤20 generated + 1 (`</unit>`); ≤ 98 with one image.
- TTS: **LLM hidden 4096 → projector_semantic → 768**; `emb_text` 152064 x 768; audio logits 6562; KV per layer [1,12,T,64] x2 x20
  (30,720 values/position); per duplex unit ≤ 19 condition rows + 25 audio rows = ≤ 44 positions; trained range 4096 positions.
- token2wav: 25 tokens/s, 28-token windows (25 + 3 lookahead), output 24 kHz (24000 samples per unit).
- sample rates: 16 kHz in, 24 kHz out.

---------------------------------------------------------------------------------------------------

## 9. Open questions / ambiguities / hazards

Behavioural questions the code alone cannot answer:
1. **What follows `<|turn_eos|>` in the trained format?** The loop keeps sampling after it (M3266-3273). If the next sample is
   `<|listen|>` (allowed, since the turn is now ended) `is_listen` becomes True, the whole unit is reported as "listen", the unit's text
   is never sent to TTS and the TTS state is **not** reset. Presumably the model emits a chunk terminator instead; unverified.
2. Exact trained roles of `<|chunk_tts_eos|>` vs `<|chunk_eos|>`, and of the unused `<|chunk_bos|>`, `<|chunk_tts_bos|>`, `<|turn_bos|>`,
   `<|interrupt|>`, `<|vad_*|>`, emotion/speed/pitch/timbre tokens. Only `<|chunk_eos|>`, `<|chunk_tts_eos|>`, `<|turn_eos|>` are referenced.
3. `<|listen|>` → `<|tts_bos|>` substitution mid-turn (M3238-3239): the substituted token is fed, counted as text (`res_ids`) and, if
   j ≥ 1, sent to TTS as a condition row. Intentional training format or a hack? Unknown.
4. `StreamDecoder.listen_id = tokenizer.eos_token_id` (`<|im_end|>`, U1191) while the wrapper uses `<|listen|>` 151705. Inert by default.
5. Mixed prefill with `text_list`: text is fed after the decision logits were captured, so the decision ignores the text (M3115-3138).
6. The session-schema docstring says `[audio_embed_50]` per unit (M3415) but the code yields 10 rows per second.

State leaks / bugs to avoid reproducing blindly:
7. `MiniCPMODuplex.prepare` does not clear `model.audio_past_key_values`; a second session on the same object continues the old
   Whisper cache until the 1500-frame reset.
8. The mel normalisation mode (`dynamic_log_norm`) lives on the shared feature extractor and is flipped by streaming (P786-794), so the
   offline mel of a reference audio depends on what ran before (fresh process: dynamic max-8 dB).
9. `as_duplex()` permanently sets `model.CNN_REDUNDANCY_MS = 20`; later half-duplex streaming then emits 102/104 mel frames without
   trimming (51/52 encoder frames, still 10 rows).
10. Duplex prefill returns failure after already feeding `<unit>` when audio is short; the following generate call feeds nothing
    (no `</unit>`), leaving a dangling unit. Check audio length before feeding.
11. Whisper streaming context is hard-reset every 29 cached chunks (5.5); TTS positions grow ≤44 per unit with no window → a continuous turn longer
    than ~93 s exceeds the 4096 trained positions.
12. Half-duplex window bookkeeping registers the assistant round with the length of the **re-tokenised decoded text**, not the number
    of cache slots actually added (`bos_input` tokens are not counted) (M1497-1518, M2322-2326), so dropped ranges can be misaligned.
13. Half-duplex: if `max_new_tokens` is hit, the last sampled token is never fed to the LLM cache or the TTS.
14. Dead / broken code: `_generate_mel_spec` (M922-1041) references undefined attributes; `_force_reindex_all_cache` (M1975) is not
    defined (only reached if `force_rope_reindex=True`); `get_window_stats` references `_system_prompt_template` (U2000);
    `get_audio_embedding_streaming` returns inside its loop (M639); `chunk_generate` would raise if the very first sampled token is a
    terminator (U284-291); comments at M5048-5056 contain mojibake.
15. `chat()` without `stream` uses `num_beams=3` together with `do_sample=True`, and the non-streaming TTS then takes
    `hidden_states[...][0]` (beam 0 at each step), which need not be the returned beam.

Numerical-fidelity hazards:
16. Duplex sampling runs on bf16 logits (softmax, penalty, temperature, multinomial); half-duplex converts to fp32 first.
17. Repetition penalty in duplex divides regardless of sign (U2169-2176); half-duplex uses the sign-aware HF rule (U211-215).
18. Vision position bucketing float ties (4.1); Python banker's rounding and PIL bicubic in resizing (4.2).
19. Streaming mel = whole-buffer recompute with a 20–30 s sliding max and a 5 s mode switch (5.5); reflect padding at buffer edges only
    influences the max.
20. Context-window mode with a reference audio inserts the "previous" text **before** `<|audio_end|>` (suffix = `<|audio_end|><|im_end|>`).

Unverifiable here:
21. Tensor shapes/dtypes are inferred (the aggregate byte count matches exactly, section 1), but not read from the shards.
22. All `[HF]` items (Qwen3 q/k-norm + RoPE order, final-norm `hidden_states[-1]`, Whisper attention/caching, mel filterbank,
    feature-extractor truncation, warper semantics) and all token2wav internals.
23. `torch.arange(1/70, 1.0, 1/70)` may yield 69 or 70 edges depending on fp rounding; harmless because inputs are < 1.
