# M4 design: the full-duplex session

Written before the code. Goal: one long conversation in which, every second, the model takes what was seen and heard and
decides to listen or to speak, as the checkpoint's `MiniCPMODuplex` runs it (notes D, section 6), with a bounded context.

## The loop to reproduce

Session start: `<|im_start|>system\n` and the system text (and a reference voice's rows), `<|im_end|>`: the protected
prefix. Then, for each unit:

1. **Read.** `<unit>`, each frame as `<image>` 64 rows `</image>` (slices only if asked), the second's 10 audio rows, any
   typed text. The logits after the last row read decide.
2. **Write.** Up to 19 sampled tokens. The first is the decision: `<|listen|>` ends the unit silently; anything else is
   speech, normally `<|speak|>` then text. A terminator (`<|listen|>`, `<|chunk_eos|>`, `<|chunk_tts_eos|>`) is read back
   and ends the unit; at the budget `<|chunk_eos|>` is forced. Mid-turn a sampled `<|listen|>` becomes `<|tts_bos|>`;
   `<|turn_eos|>` ends the turn. Then `</unit>`.
3. **Sampling**, per token: a draw from the raw distribution that only asks "is it `<|chunk_eos|>`"; then, with
   `<|chunk_eos|>`, `<|tts_pad|>` and the tokenizer's 6,965 `bad_token_ids` forbidden, a repetition penalty of 1.05 by
   plain division over the last 512 sampled tokens, temperature 0.7, top-k 100, top-p 0.8.
4. **Window.** Past 8,000 tokens, whole units are dropped from the oldest (never the prefix) down to 6,000. The kept
   cells move down, and their keys, which are stored rotated, are turned back by the distance moved. Values are not
   touched and nothing is recomputed. (The checkpoint ships with this window off and names it "basic"; the port turns it
   on, since a session otherwise ends at the context's end, and lowers the two limits to what the context holds.)
5. **Which logits decide.** After the last audio row when the unit holds sound, else after the last picture's closing
   token, else after the last text token. Text read after sound does not move them: the checkpoint's behaviour, kept.

## What the engine lacks, and the decision for each

| Lacking | Decision |
| --- | --- |
| Reading rows and tokens into a conversation without generating, between generations | The session already has it: `prefill_embeddings`, `prefill_chunk` and `decode_window` extend a conversation at any position. What is missing is a way to ask from outside: the duplex driver below |
| The unit's rules (forced tokens, the substitution, the budget, two draws a token) | A model-owned driver, `src/models/minicpmo/duplex.{hpp,cpp}`: it holds the unit loop and calls the session. The sampler's two draws and its penalty are the checkpoint's own and differ from the engine's (a penalty that divides whatever the sign), so the driver samples on the host from the row's logits (`copy_logits`: 0.6 MB a token) with a seeded generator. Decode windows stay the engine's |
| Dropping a range of positions | A session call `drop_positions(first, count)`: for every layer the cells of `[first + count, n)` move to `first`, each key turned by `-count` positions in fp32 and rounded to fp16 again, in ascending order so the overlap is safe; the session's history drops the same tokens. One small kernel beside `attn_prep`, with a parity test: a conversation with a range dropped must equal, to fp16 rounding, the same cells written at their new positions |
| A way in from the server | Three lines on the engine's pipe, handled where `ENC` is: `DUPLEX OPEN <slot> <ids>` (the prefix), `DUPLEX UNIT <slot> <file>` (the unit's rows and tokens in a small binary file; the reply streams the unit's tokens and its end: listen, speak, end of turn), `DUPLEX CLOSE <slot>`. They hold the slot for the session; ordinary requests take the other slots |
| A realtime route | `GET /v1/duplex` upgraded to a WebSocket in the server (hand-rolled RFC 6455 framing on the existing `http.server`, no new dependency): binary frames of 16 kHz PCM and JPEG frames up, JSON events down (text, listen or speak, end of turn). The route pins a slot, runs the vision and audio encoders (the CPU references at first) and sends one `DUPLEX UNIT` a second |

**Why a driver inside the engine and not a loop in the server:** a unit is one read and up to twenty one-token
generations; as server requests each would pay the request path (parse, prefix match, restore) and the pipe, and the
checkpoint's sampler needs the whole row of logits twice a token.

**Why re-base and not a ring:** the checkpoint keeps positions equal to the index in the cache and re-rotates the keys it
keeps; a ring keeps positions growing, which the model never saw past its 40,960 trained positions, and cannot keep the
prefix.

## As built

- `duplex.{hpp,cpp}`: the sampler, the unit's write, the window's book (`DuplexWindow`), the pack's forbidden ids. No card.
- `duplex_session.{hpp,cpp}`: `DuplexSession` on one `Session`: `open(prefix, seed)`, `unit(media)` (frames and sound
  through the CPU encoders) and `unit_rows(rows)` (already encoded), the window applied after each unit and room made
  before one that would not fit. A unit that fails closes the session.
- `Session::decode_rows` (a decode window over embedding rows) and `Session::drop_positions` with `kv_rebase`.
- The pack carries `minicpmo.duplex.forbidden_tokens` (the tokenizer config's `bad_token_ids` and `<|tts_pad|>`).
- On the card (`minicpmo_duplex_session`, compiled only so far): a session against the same reads by plain decode
  windows with the same drops, the same bits; the rules on what a unit writes; a dropped tail against a shorter read.

## Checks without a GPU

- The driver's rules against the checkpoint's `StreamDecoder` on scripted logits: the same forced tokens, substitutions,
  terminators and budget; the sampler's two draws against a NumPy transcription with the same uniform numbers.
- The window's choice of units to drop against `enforce_window` on scripted unit lengths.
- The key rotation's maths against the checkpoint's `realign_rotary_suffix` in float64 (CPU), and the kernel on the card
  by its parity test.
- The WebSocket framing against a client library in the server tests.

## Not in M4

Speech out (M5: the driver already keeps each spoken token's final-norm state for it); the "context" window mode that
re-reads a summary of dropped text; sub-second units and a trained `act` token (the Skydive work proper, after the stock
model runs).
