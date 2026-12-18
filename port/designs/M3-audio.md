# M3 design: audio in

Written before the code. Goal: 16 kHz speech reaches MiniCPM-o's language model as the checkpoint feeds it: 10 rows of
4,096 a second, offline for a clip in a chat request and streamed a second at a time for the duplex session of M4.

## What the checkpoint does (notes D, section 5; `processing_minicpmo.py`, `modeling_minicpmo.py`)

1. **Mel.** Whisper's front end: 16 kHz, a 400-sample periodic Hann window, hop 160, 201 bins, 80 slaney mel bands to
   8 kHz, `log10(max(mel, 1e-10))`, a floor at the maximum less 8, `(x + 4) / 4`. 100 frames a second. The floor's maximum
   is over the item offline, over the whole 20 to 30 s buffer when streaming, and absent in the first 5 s of a stream.
2. **Encoder** (Whisper-medium's): two convolutions (the second of stride 2: 50 frames a second), a learned position per
   frame (1,500 of them), 24 pre-LayerNorm layers of width 1,024 (16 heads of 64, the query scaled by 64^-0.5, no key
   bias, MLP 4,096 with erf GELU, epsilon 1e-5), a final LayerNorm.
3. **Attention pattern.** Offline, a frame sees every earlier frame and its own second (a chunk mask of 50 frames).
   Streaming computes exactly that: each second's frames run once, over the cached keys and values of the frames before.
   The reference audio of a half-duplex system prompt alone sees both ways.
4. **Projection and pooling.** `linear2(relu(linear1(x)))` to 4,096 at 50 Hz, then the mean of each 5 frames: 10 rows a
   second.
5. **Streaming details.** A unit's mel carries two frames of margin on each side so the convolutions see real audio at
   chunk borders (the first chunk 1,035 ms with no left margin); the encoder's cache is dropped whole when 29 seconds are
   cached and the next chunk starts again at position 0.
6. **Prompt.** A clip is `<|audio_start|>` rows `<|audio_end|>`; a duplex unit's 10 rows stand bare inside `<unit>`.

## Decisions

**A model-owned encoder in `src/models/minicpmo/audio/`**, the shape of the vision modules: a slice of work at a time,
each checked on a CPU before the card. It reads the pack's `omni/audio` section as it is.

**The CPU reference first, and it serves until the card's encoder exists.** A second of audio is 50 frames through 24
layers of width 1,024: about 15 GFLOP, a fraction of a second on a desktop CPU, so the reference is usable as the live
path while it is the arithmetic the card's encoder is held to. (The vision reference is not: seconds a slice.)

**One state object per stream**: the waveform buffer and its running mel, the encoder's cached keys and values (24 layers,
at most 1,500 frames), the count of cached frames. Offline encoding is the same code with the whole clip as chunks of one
second, which is what the checkpoint's mask computes; a test holds the two equal.

**A clip in a chat request is its rows alone; the prompt writes the two wrapper tokens.** (Changed while building step 3:
the first plan put the wrappers' rows in the block, as a picture's are. A picture needs that because only the engine
knows its layout of slices; a clip's layout is one run of rows, so the dialect writes `<|audio_start|>`, one placeholder
and `<|audio_end|>`, the server expands the placeholder to the encoder's count, and the pack needs no new keys.)

**The engine takes audio through its media path.** `encode_image` is the session's "file to rows" hook: the bytes of a WAV
file (RIFF, PCM 16-bit or float, any rate, resampled to 16 kHz) go to the audio encoder, anything else to the vision one.
No new command, no change to the shared loop; the server learns one new kind of part (`input_audio`) that travels as an
image does. The stream of M4 does not use this hook: its units reach the encoder through the duplex driver.

**The mel is computed in fp32 with the reference's own filter bank** (slaney, generated at start in double, checked
against the feature extractor's table), a real FFT of 400 points zero-padded to 512 is NOT used: the bins must be the
201 of a 400-point transform, so the transform is a direct 400-point one.

## Order of work, and what each step can prove without a GPU

| Step | Code | Proof here |
| --- | --- | --- |
| 1 | `audio/mel.{hpp,cpp}`: the filter bank, the offline and the streaming mel | against `WhisperFeatureExtractor` and the checkpoint's `StreamingMelProcessorExact` on recorded and synthetic audio |
| 2 | `audio/reference.{hpp,cpp}`: the encoder with its cache, the projection, the pooling | against the checkpoint's `MiniCPMWhisperEncoder` and projector in PyTorch on the real weights: offline with the chunk mask, and streamed second by second |
| 3 | the session's hook, the WAV reader and resampler, the dialect's audio part | the WAV path against the checkpoint's modules on a 41.7 s file; the prompt's ids against the checkpoint's placeholder rule and template; server tests |
| 4 | `audio/encoder.cu`: the encoder on the card | compiles; a parity program against step 2 |

## Open points

- The floor's maximum when streaming is over a window that slides by 10 s once 30 s are buffered; the reference recomputes
  the whole buffer each second. The port keeps a running maximum over the same window, which must give the same floor:
  step 1 checks it across the slide.
- A stream that starts mid-word and the 29-second reset are the checkpoint's behaviour and are kept as they are.
