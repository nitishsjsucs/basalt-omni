# MiniCPM-o 4.5

OpenBMB's MiniCPM-o 4.5 (Apache-2.0), an omni model: a Qwen3 language model of 8 billion parameters with a vision tower, an
audio encoder and a speech decoder around it. The engine runs the language model and, with `--vision dynamic`, the vision
and audio modules: text, pictures and sound clips in, text out, with the same command as any model, `basalt serve PACK`.
The pack carries the speech modules too; the engine does not read them yet. What it supports next to the others:
[models](index.md).

## Pack

Built from OpenBMB's BF16 checkpoint by `tools/convert/convert.py --checkpoint DIR [--mlp-nvfp4] [--llm-only]`
([model file](../model-file/minicpmo.md)). No pack is published.

| Pack | Size | Language model on the card |
| --- | --- | --- |
| FP8 | 11.2 GB (8.8 without the other modules) | 7.6 GB |
| `--mlp-nvfp4` | 8.8 GB (6.5 without) | 5.2 GB |

- Attention projections: FP8 E4M3 with one FP32 scale per matrix. MLP projections: the same, or NVFP4 planes with
  `--mlp-nvfp4`. Nothing is padded: the widths are multiples of 256.
- Output head: the checkpoint's own rows (it is not tied to the embedding), FP8 E4M3 with an FP32 scale per row.
- Token embedding BF16, kept in RAM (1.2 GB); norms F32.
- Vision tower and resampler, audio encoder and projection, speech decoder: as stored in the checkpoint, one safetensors
  image each in the `omni/vision`, `omni/audio` and `omni/tts` sections.

## Architecture

The `minicpmo` architecture (code in `src/models/minicpmo`): 36 layers of width 4,096, 32 query heads over 8 key heads of
128 values, an MLP of 12,288, a vocabulary of 151,748.

- **Layers:** pre-norm. The attention reads the RMS norm of the rows and adds its output to them; the MLP reads the RMS
  norm of the sum and adds its own.
- **Attention:** queries and keys are RMS-normed per head with the layer's weights and rotated at the row's position, every
  pair (dims i and i + 64, base 1,000,000). Values are the projection as it is, not normed. Scores are scaled by
  1 / sqrt(128): the loader folds that scale into its copy of the query norm's weights, so it is applied once and the
  kernels take none.
- **Feed-forward:** SwiGLU, `down(silu(gate(n)) * up(n))`.
- **Head:** the final norm, then the head's own rows. No logit cap.
- **Caches:** one cell per position and layer, the keys normed and rotated, the values as projected, fp16. The model takes
  no `--kv`: an unnormed value has no fixed range for a unit-scale FP8 cell.
- **Drafting:** none. Every token is one decode window.

## Prompt and decode

- **Prompt:** a read longer than a decode window runs in chunks of up to 2,048 rows: the projections W8A8 on the FP8
  tensor cores (activations rounded per row), an NVFP4 MLP W4A4 on the FP4 tensor cores, the attention flash style on the
  fp16 tensor cores; the two residual products add straight into the rows.
- **Decode:** the projections and the head read their weights once per window of up to 16 rows with bf16 activations; the
  attention splits each row's keys in chunks by its own position, each chunk on the fp16 tensor cores (the query as two
  fp16 terms), then merges them, so a row's result does not depend on the rows beside it. Precision:
  [MiniCPM-o 4.5](../precision/minicpmo.md).
- **Embedding rows:** a run of `<unk>` tokens (the checkpoint's placeholder for every image and audio row) takes its rows
  from the request's embeddings file ([serving](../architecture/serving.md)): rows an encoder outside the engine made,
  4,096 wide, read as a prompt chunk and causal like any other row.

## Memory

Every weight sits on one card; the embedding stays in RAM. The caches take 144 KiB a position (36 layers, keys and values
of 8 heads of 128 fp16 values): 1.1 GiB at the default context of 8,192, 5.6 GiB at the model's 40,960. Served on one
card, the slots back their caches from the KV pool ([continuous batching](../architecture/continuous.md)) and their batch
windows hold 16 rows a slot up to 64.

## Chat

The dialect (`serve/models/minicpmo.py`) renders the checkpoint's template: ChatML turns, no system turn unless the request
has one.

- **Thinking:** a `<think>` block the model opens itself. A request that names no effort renders the template's default,
  thinking on; reasoning effort `none` (or the server's `--reasoning-effort none`) ends the prompt with the empty block the
  checkpoint's own `chat()` uses by default.
- **Tools:** the Qwen3 form, `<tool_call>` around one JSON object, `{"name": NAME, "arguments": {...}}`; a result comes
  back as a user turn of `<tool_response>` blocks.
- **Text:** the checkpoint's tokenizer composes text (Unicode NFC) before it splits it. The server composes a rendered chat
  prompt; the engine's tokenizer and the raw completion and tokenize routes split text as it arrives, so decomposed
  characters there get other ids than the checkpoint's.

## Images

`--vision dynamic` ([vision](../running.md#vision---vision)). A picture is read as the checkpoint's processor reads it: an
overview resized to about 448 x 448 of area and, for a larger picture, up to 9 slices cut from a second resize (a 1920 x
1080 screen: a 602 x 336 overview and 4 x 2 slices of 420 x 476). Each goes through the SigLIP tower (27 layers on
14-pixel patches, a learned 70 x 70 position table looked up by bucket) and the resampler (64 queries, one
cross-attention) and gives 64 rows; in the prompt each 64 stand between their wrapper tokens, `<image>` or `<slice>`, a
row of slices a line, after the picture's `<image_id>`. The engine returns that whole block as rows, the wrappers' rows
the text model's own, so a picture takes 66 tokens, or 66 for the overview and each slice and one per line break: 595 for
that screen.

The vision modules run on the CPU for now, in fp32 with the pack's BF16 weights (1.0 GiB in RAM, no card memory): the
arithmetic the card's encoder will be held to. A picture or slice of 1,024 patches takes seconds, not milliseconds.

## Audio

`--vision dynamic` stages the audio modules too. A sound clip is an `input_audio` or `audio_url` part holding a WAV file:
integer PCM of 8 to 32 bits or float, any channel count (averaged) and any rate (resampled to 16 kHz, band-limited). It
goes through Whisper's mel front end and the Whisper-medium encoder (24 layers of width 1,024; a frame sees every earlier
frame and its own second), a projection to the text model's width and a mean over each 5 frames: 10 rows a second, a clip
longer than 30 s cut every 30 s as the checkpoint's processor cuts it. In the prompt the rows stand between
`<|audio_start|>` and `<|audio_end|>`, a line of the message. As the checkpoint's `chat()` does for a conversation that
holds audio, the reply opens in the speech span (`<|tts_bos|>` behind an empty thinking block, whatever the request's
thinking setting) and ends at `<|tts_eos|>`. Other formats (MP3, Opus) are refused: convert them to WAV first.

The audio modules run on the CPU, in fp32 with the pack's BF16 weights (0.6 GiB in RAM): a second of sound takes a
fraction of a second on a desktop CPU.

## Duplex session

`GET /v1/duplex` is a WebSocket on which the model runs the checkpoint's full-duplex conversation: every second it reads
what it heard (and saw), and either stays silent or writes the next piece of its answer. The client sends sound as
16-bit mono PCM at 16 kHz, and as it likes pictures (`{"type": "frame", "image": BASE64}`) and typed text; the server
answers one `unit` event a second with `listen`, `text` and `end_of_turn` ([the messages](../../serve/duplex.py)). It
needs `--vision dynamic`, and a pack converted from this branch (it names the tokens the session never draws).

A unit is `<unit>`, each picture as `<image>` 64 rows `</image>`, the second's 10 audio rows, typed text; then up to 19
drawn tokens (`<|listen|>` first for silence, else `<|speak|>` and text) and `</unit>`. The draws are the checkpoint's
own: one from the row's whole distribution that only asks whether the chunk ends, one at temperature 0.7 over the 100
likeliest tokens and their 0.8 nucleus, with a repetition penalty of 1.05 over the last 512 drawn. The conversation is
kept under 8,000 positions (or what `--max-context` holds): past that the oldest units leave, down to 6,000, the system
turn never; the kept cells' keys are turned to their new positions, nothing is read again. The checkpoint ships with
this window off; here it is on, since a session otherwise ends where the context does.

The session takes the engine's solo session while it is open: a chat request to the same server closes it. Text out
only for now; pictures go through the CPU encoder (seconds each), so live video waits for the encoder on the card.

## Not measured

Nothing here has run on a GPU: the kernels have a parity program (`minicpmo_kernels_parity`) and the whole model a
reference test on a tiny pack (`minicpmo_model_ref`), both compiled and waiting for a card. Speed, the contexts that fit a
card, parallel slots, sleep and wake, and the quality suite against the BF16 model are not measured. The vision modules
are checked on a CPU against the checkpoint's own (the slice plan, the position buckets, the tower and the resampler on the
real weights, the prompt's layout); a picture has not been read by the text model on a card.
