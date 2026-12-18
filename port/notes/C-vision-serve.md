# C — How images/video reach the LM in basalt, and where an omni model (MiniCPM-o 4.5) attaches

Read-only study of `basalt-omni` (HEAD `fbc1b097`). All paths are relative to the repo root. Nothing under the repo was
edited. Evidence is code reading plus one empirical run of `serve/tests` (section 7). No GPU was available, the engine was
not built or run.

Conventions: `file:line` refers to the line numbers in this checkout. "session engine" = the shared server over
`ModelSession` (`src/program/serve/session_*.cpp`), which is what a new model gets (docs/architecture/serving.md:22,
adding-a-model.md:10). `qwen4exp` has its own derived serving (`src/models/qwen4exp/serve/`), which I only skimmed.

---

## 0. One-paragraph map

Python (`serve/`) owns HTTP, templates, tokenisation, image *fetching* and format normalisation, and the prompt layout
(how many pad tokens per image). The C++ engine (`basalt --serve`) is one child process driven by a line protocol on
stdin/stdout. Image pixels become embedding rows either inside the engine (`ENC`/`ENCM`/`ENCV` commands, `--vision
dynamic`) or in a sidecar process `basalt-vision` (`--vision <gpu>|cpu`, engine flag `--vision-external`). In both cases the
rows travel as an **SVE1 file** on disk (`int32 {'SVE1', n_rows, nx, ny, n_embd}` + `float32[n_rows][n_embd]`), and the
request is `GENI <max_new> <file> <ids>` where each **run of pad tokens** in `<ids>` takes the next record of the file.
The engine never sees pixels in a GENI; it only sees rows. That is the attachment point for audio and for any externally
computed rows.

---

## 1. End-to-end trace of one image request

Example: `POST /v1/chat/completions` with `{"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}`,
`--vision dynamic`, session-engine model.

### 1.1 HTTP -> messages (Python)

| Step | Where | What |
|---|---|---|
| HTTP server | `serve/handler.py:854` `class Server(ThreadingHTTPServer)`; `serve/handler.py:575` `do_POST` | stdlib `http.server`, one thread per connection |
| route | `serve/handler.py:769-778` | `/v1/chat/completions` -> `self._openai(req)` inside `document_sources(self._image_access())` |
| source policy | `serve/handler.py:233-236` `_image_access` | local vs remote peer decides what URLs/paths may be read (docs/configuration/image-sources.md) |
| OpenAI body | `serve/handler_chat.py:33-83` `_openai` | validation, then `self.svc.prepare(messages, tools, kw, max_new, force=..., image_access=...)` (line 53) |
| messages | `serve/frontend.py:684-693` `openai_to_messages` -> `_parts_of(m["content"])` | |
| content parts | `serve/frontend.py:110-111` `IMAGE_PARTS = ("image_url","input_image","image")`, `VIDEO_PARTS = ("video_url","input_video","video")`; `serve/frontend.py:223-247` `_parts_of` | every API is normalised to items `{"type":"image","source":<data:/http/path>}`, `{"type":"video","source":..,"fps":..,"max_frames":..}`, `{"type":"text","text":..}`. **Unknown part types are silently dropped** (the loop at 235-246 has no else) |
| Anthropic | `serve/frontend.py:780-821` `anthropic_to_messages` (line 807 keeps text/image/video/document blocks) | |
| Responses | `serve/api/responses.py:95-113` | unknown kinds are a 400: `"content parts of type {kind!r} are not supported (text, images, videos and files are)"` (line 111) |

### 1.2 Prompt + embeddings (Python)

`serve/service_prompt.py`:

- `prepare` (222) -> `_prepare` (275): `media = media_of(messages)` (`frontend.py:256-259`: items of type image/video in
  prompt order). No media and a text-capable engine -> text path (`_prepare_text`, GENT). With media -> ids path.
- `_prompt_ids` (282-297):
  ```python
  results = self._encode_media(media, images, videos, image_access)          # 291
  spliced = [self.dialect.video_text(r.times, r.rows) for r in results if not isinstance(r, int)] if videos else None
  ids = self.encode_prompt(messages, tools, kwargs, spliced, force)          # 294
  if images: ids = self._expand_images(ids, [r for r in results if isinstance(r, int)])   # 296
  ```
- `_check_images` (256-263): vision must be on, no image in a system prompt, every image needs a source.
- `_encode_media` (431-486):
  - read *outside* the request FIFO: `self.vision.read(images, image_access)` (440) -> `serve/engine/vision.py:365`
    `Vision.read` -> `load_image(source, allowed)` (`serve/engine/image_source.py:573`; limits 32 MiB / 64 MP / 60 s) ->
    `Vision.normalize` (`vision.py:413`): JPEG/PNG/BMP/GIF pass through untouched, anything else is converted to PNG with
    Pillow (`_converted`, 425-460: EXIF transpose, alpha over white, pixel budget). **No resize, no slicing in Python.**
  - encode *under* the FIFO (`with self.fifo`, 464): `self.embeddings.path, results = self.vision.encode(datas)` (470).
- `Vision.encode` (`vision.py:462-474`) -> `_encode_pinned` -> returns `(path of combined file, [rows per image])`.
  - in-engine: `EngineVision._encode_pinned` (`vision.py:780-838`): cache by sha256 of the bytes; uncached images are written to
    `<workdir>/<key>-<tag>.img`, then one `ENC`/`ENCM` line for all of them:
    `self.engine.encode_images(jobs[, register=True])` (825) -> `serve/engine/process_control.py:423-428`
    `"ENCM " if register else "ENC "` + `"<img> <out> ..."`; replies read by `_encode` (449-486).
    Row count: `n = int(line.split()[1])` (827); file published with `os.replace(part, out)` (829); `media=<handle>` kept (831-833).
  - sidecar: `Vision._encode_one` (`vision.py:586-621`) -> `_enc` (623-644) writes `ENC <img> <out>\n` to the sidecar's stdin,
    reads `OK <n> <nx> <ny> <ms>`; `int(line.split()[1])` (621).
  - `_remember` (646-655) reads the `.sve` once, keeps sha256, LRU cache `VISION_CACHE_BYTES = 1 << 30` (26).
  - `_combine` (498-525) writes the request's file `req-<uuid>.sve`: either the concatenated SVE1 blobs, or
    `"SVM1\n" + "\n".join(handles) + "\n"` when every image has an engine media handle (508-509); returns a
    `MediaManifest` (191-209) whose `legacy_path()` rewrites the same file with full blobs for the retry.
- `encode_prompt` (150-165): render template -> tokenise. The template writes **one** pad per image (Qwen:
  `<|vision_start|><|image_pad|><|vision_end|>`, `serve/chat_template.jinja:18`; Gemma: `_Renderer.render` replaces `<|image|>`
  by `<|image><|image|><image|>`, `serve/models/gemma4.py:448`).
- `_expand_images` (299-317): each pad that follows `dialect.image_start` becomes `counts[k]` pads; a pad elsewhere is
  re-encoded as literal text; marker count must equal image count or `"the prompt and its images do not match"`.
- `_fit` (319-338): context room / max_new.

### 1.3 Server -> engine (pipes + files)

- `Service.run` picks up the file: `emb = getattr(self.embeddings, "path", None)` (`serve/service.py:133`) and passes it on every
  engine pass: `self.engine.generate(prompt, cap, pass_sampling, cancel, embeddings=emb, session=session, **more)` (236-238);
  unlinked at the end (577-578).
- Solo engine: `serve/engine/process_solo.py:44` `_generate_once`:
  ```python
  head = f"GENI {int(max_new)}{self.sampling_keys(sampling or {})} {embeddings}" if embeddings else f"GEN ..."   # 65-66
  payload = f"{head} {','.join(str(int(t)) for t in ids)}\n"                                                       # 67
  ```
  Media-cache miss retry: `generate` (17-42) catches `EngineError("media cache miss")` before any token and re-sends with
  `embeddings.legacy_path()`.
- Batch engine (`--batch`): `serve/engine/process_batch.py:19` `generate_batched` -> `_hold_prompt` (`process_slots.py:277-314`)
  sends `PROMPTI img <ids>` (284) -> `PROMPT <handle> <n>`; `_meet` (316-338) sends `PMATCH <handle>`; then
  `SGENI <slot> <left><keys> <emb> #<handle>[+ids]` (`process_batch.py:157`), `GENI ...` (160) or
  `BGENI <slot> <left><keys>[ more=1] <emb> #<handle>[+ids]` (322-323); `PFREE <handle>` at the end (41).
- Replies are routed by one reader thread per engine run: `serve/engine/process_run.py:91-163` `EngineRun.read_output`
  (INFO/CONV/XSLOT/TRACE/CACHE/PROMPT are side channels; `BT/BP/BDONE <slot>` go to per-slot queues; the rest to `lines`).

### 1.4 Engine: ENC (pixels -> rows), in-engine case

- stdin reader thread: `src/program/serve/protocol.cpp:312-487` queues lines into `in_lines`.
- dispatch: `src/program/serve/commands.cpp:266-269`
  ```cpp
  if (line.rfind("ENC ", 0) == 0 || line.rfind("ENCM ", 0) == 0 || line.rfind("ENCV ", 0) == 0) {   // the in-engine encoder, between requests and windows
      enc_command(line);
  ```
- `SessionRuntime::enc_command` (`src/program/serve/session_swap.cpp:201-319`):
  `session().images_begin(holds)` (218) -> per image `session().encode_image(bytes, n, rows, rows_n, grid)` (291) ->
  `write_record` (220-224) writes `int32 hdr[5] = {kEmbeddingsMagic, n, grid.nx, grid.ny, width}` + rows ->
  with `ENCM` the rows are also kept: `media_cache.put(block)` (299-308) -> reply
  `ENC OK <rows> <nx> <ny> <ms>[ media=<handle>]` (309-310) or one `ENC ERR <msg>` (316) -> `session().images_done()` (313).
- Model hook: `ModelSession::encode_image` (`include/basalt/model/adapter.hpp:500`); e.g. Gemma 4:
  `src/models/gemma4/session_prompt.cpp:74-81` -> `ImageEncoder::encode` (`src/models/gemma4/vision_encoder.cpp:50-64`):
  `vision::decode_image` (stb, `src/vision/preprocess.cpp:24`) -> `plan_image` (`src/models/gemma4/vision.cpp:9`) ->
  `encoder_input` (resize, alpha) -> `CudaEncoder::encode_padded` (`src/vision/encoder_cuda.cu:939`) -> rows `[cells][n_embd]`.
- Sidecar case instead: `tools/vision/vision.cpp:196-264` (`ENC <image> <out>` -> `decode_image`, `fit_size`, `to_canvas`,
  `normalize_planar`, `patchify`, `encode`, writes the same 5-int header at 256-258, replies `OK <n> <nx> <ny> <ms>` at 262).
  Note the sidecar opens the projector with the default name only: `mp.open(file.range("vision/mmproj"), err)`
  (`tools/vision/vision.cpp:146`, default `"qwen3vl_merger"` from `include/basalt/vision/mmproj.hpp:44`).

### 1.5 Engine: GENI (rows -> prompt read)

- `Runtime::dispatch` rewrites `SGENI`/`BGENI` to `GENI` (`commands.cpp:351-383`) and calls `run_request()` (388) ->
  `SessionRuntime::run_request` (`session_request.cpp:299`) -> `Request::execute` (`src/program/serve/request.cpp:6-32`):
  `parse -> prepare_prompt -> restore -> read_prompt -> decode -> complete`.
- `Request::parse` (`request_parse.cpp:11`): `geni = line starts with "GENI "` (19); sampling keys (75-141); embeddings path is
  everything up to the last space (200-205); ids are `id,id,...`, `@<seq>` (GENT text) or `#<handle>[+ids]` (207-239);
  refuses GENI without `--vision`/`--vision-external` (303).
- `Request::prepare_prompt` (`request_image.cpp:31-55`) -> `SessionRequest::prepare_image`
  (`src/program/serve/session_request_read.cpp:38-101`):
  ```cpp
  manifest = fread(magic,1,5,ef)==5 && memcmp(magic,"SVM1\n",5)==0;                         // 48
  const auto is_pad = [&](int64_t id){ return id == o.image_pad_id || (vpad >= 0 && id == vpad); };   // 53
  for (i = 0; i < n;) { if (!is_pad(ids[i])) { ++i; continue; }
      // SVM1: read a handle line, media_cache.get(handle, b) or "media cache miss"          // 58-66
      // SVE1: fread hdr[5]; hdr[0]==magic, hdr[4]==model n_embd else "bad embeddings file"  // 68-69
      run = length of the run of this pad id (capped at hdr[1]);
      if (hdr[1] != run || next token is the same pad) bad = "the prompt and its images do not match";   // 71-73
      b.at = i; b.n_rows = hdr[1]; if (nx*ny == n_rows) b.grid = {nx, ny};                   // 74-80
      b.hash = fnv1a({n,nx,ny}) then fnv1a(all row bytes);                                   // 83-85
      runtime_.req_imgs.push_back({i, b.hash}); blocks_.push_back(b); i += run; }            // 88-90
  if (is_pad(ids[n-1])) bad = "the prompt must end with text";                               // 94
  ```
  So: one record per pad run, in prompt order; the run length must equal the record's row count exactly; two media items
  must be separated by a non-pad token; the prompt must end on a non-pad token. A record whose `nx*ny != n` is placed "as
  a sequence" (`ImageGrid{0,0}`, adapter.hpp:150-153).
- `Request::restore` (`request_restore.cpp:84-551`): prefix reuse (section 4.4), prints `RESUME <reused> <prompt> <cap>` (546).
- `Request::read_prompt` (`request_prefill.cpp:7-111`): parts `{root_at, media_prefix_at, media_at, turn_at, n-1}` (97); the
  media boundaries are computed at 78-89 (checkpoint right after the last picture and one before it); prints `REUSED <n>` (107).
- `SessionRequest::read_to` (`session_request_read.cpp:105+`): text through `session().prefill_chunk(pr)`; a picture through
  `session().prefill_embeddings(b.rows->data(), b.n_rows, at, b.grid)` (235-238); models with `prefill_mixed_images()` get text and
  pictures in one `PrefillRequest` with `PrefillImageSpan`s (181-234; struct at adapter.hpp:156-161, 183-184).
- Model hook: `ModelSession::prefill_embeddings` (adapter.hpp:520), e.g. `src/models/gemma4/session_prompt.cpp:83-109`
  (`sh_->prompt.picture(rows, n_rows, pos, caches_, stream_)`; history filled with `image_token`).
- decode: `T <id>` per token (`src/program/serve/decode_loop.hpp:283`), then `DONE ...` (`request_finish.cpp:112-117`).

### 1.6 Video (brief)

- Parts: `serve/frontend.py:188-220` (`_video_source`, `_video_item`); refusals `service_prompt.py:196-220`; only dialects with
  `video_pad` (`serve/models/__init__.py:33`; Qwen: `serve/models/qwen.py:28-29`).
- Bytes are read whole (`Vision.read_video`, `vision.py:351`), written to `<key>-<tag>.vid`; `_encode_video` (527-552) ->
  `_encv` (sidecar 554-575; in-engine `EngineVision._encv` 763-765 -> `process_control.py:430-433`) sends
  `ENCV <video> <out> fps=F max_frames=N max_tokens=N`.
- Engine: `session_swap.cpp:225-259`: `vision::parse_encv` (`src/vision/video.cpp:153`) -> `read_video` (FFmpeg loaded at run
  time, `include/basalt/vision/ffmpeg_api.hpp`; **video stream only**: `av_find_best_stream(fmt, ff::kMediaTypeVideo, ...)`,
  `video.cpp:131,250`; docs/running.md:423 "Audio and rotation metadata are not read") -> `patchify_video` (two-frame groups,
  `[n][1536]` rows) -> `session().encode_patches(part, w, h, rows)` per group (249; only models with `reads_patches()`, 232) ->
  **one SVE1 record per group** in one file -> `ENC OK <groups> <nx> <ny> <ms> <t0,t1,...>` (255-257).
- Python: `video_rows(line)` (`vision.py:185-188`) -> `VideoRows(groups, rows, times)` -> `dialect.video_text(times, rows)`
  (`qwen.py:45-48`: `"<{t:.1f} seconds><|vision_start|>{video_pad * rows}<|vision_end|>"` per group) ->
  `_splice_videos` (`service_prompt.py:167-187`) replaces the template's `video_marker` **before** tokenisation.
- Engine GENI then sees several `<|video_pad|>` runs (`o.video_pad_id`), each taking one record. Videos never use SVM1
  handles (docs/architecture/serving.md:86-88; `_combine` needs a handle for every blob).

The video path is the existing precedent for "one media item -> several records with text between their pad runs", which is
exactly what image slices and a chunked audio/video stream need.

---

## 2. The vision encoder: what it supports

### 2.1 How the tower is described (clip GGUF)

`src/vision/mmproj.cpp:110-283` `Mmproj::open(range, err, projector)`. The projector file is the pack's `vision/mmproj` section
(GGUF v3, read in place).

- Strings read: `general.architecture` must be `"clip"`; `clip.projector_type` **or** `clip.vision.projector_type` must equal
  the name the caller passes (174-175, 181-182). All other string KVs are skipped; only numbers and short number arrays are kept
  (48-96).
- Numbers (199-212): `clip.vision.image_size`, `.patch_size`, `.embedding_length`, `.feed_forward_length`, `.block_count`,
  `.attention.head_count`, `.spatial_merge_size` (else `clip.vision.projector.scale_factor`, else 2),
  `.image_min_pixels` (optional), `.projection_dim`, `.attention.layer_norm_epsilon` (default 1e-6),
  `.rope.freq_base` (optional); arrays `clip.vision.image_mean`, `clip.vision.image_std` (222-231, required);
  `general.alignment`.
- Tensor types accepted: F32 (0), F16 (1), BF16 (30) only (268-269). `Hparams` struct: `include/basalt/vision/mmproj.hpp:26-32`.

### 2.2 Projector-type strings and where they are switched on

There is **no central dispatch table**. Each model passes its name to `Mmproj::open`, and the shared encoder then picks a tower
variant by *tensor presence* plus one name check.

| Projector string | Passed at | Tower variant in the shared encoder |
|---|---|---|
| `qwen3vl_merger` (default arg) | `include/basalt/vision/mmproj.hpp:44`; `src/models/qwen4exp/load/vision.cpp:157`; `tools/vision/vision.cpp:146`; dense/qwen35 `src/dense/model.cpp:655` (default arg) | default: 2 temporal patch taps, 48x48 learned table + 2D RoPE, post-LN, 2x2 merge MLP |
| `hy_v4_flash` | `src/models/hy4flash/vision.hpp:32`, `vision_encoder.cpp:22` | `hy4`: SigLIP2-derived |
| `gemma4v` | `src/models/gemma4/vision.hpp:19`, `vision_encoder.cpp:19` | `pool` (has `mm.input_projection.weight`) |
| `inkling2v` | `src/models/inkling2/vision.hpp:18`, `vision_encoder.cpp:25` | `cls` (has `v.class_embd`) |
| `deepseek41v` | `src/models/deepseek41/model.cpp:488` | **not** the shared encoder: own `src/models/deepseek41/vision/encoder.cu` (416 lines; 14-px patches, RMSNorm, SwiGLU, 2D RoPE, 3x3 merge; header `include/basalt/models/deepseek41/vision.hpp`) |
| `glm5v` | only in the converter (`tools/convert/arch/glm5next.py:68`); no engine use found | - |
| `class_token_test`, `pooled_test` | `tests/vision/cls_encoder_parity.cpp:120`, `pool_encoder_parity.cpp:120` | test fixtures |

Dispatch sites inside the shared encoder:

- `src/vision/encoder_cuda.cu:257-281` (`Impl::stage`):
  ```cpp
  cls  = m.find("v.class_embd") != nullptr;                  // 259
  pool = m.find("mm.input_projection.weight") != nullptr;    // 260
  ...
  if (h.embd != E || h.heads != H || h.ffn != F || h.patch != patch || h.merge != K || h.layers < 1) { e = "unexpected projector hyper-parameters"; ...}   // 275
  if (cls) return stage_cls(m, pinned, e);
  if (pool) return stage_pool(m, pinned, e);
  hy4 = m.projector() == "hy_v4_flash";                      // 281
  ```
  and `CudaEncoder::encode` -> `run` (697), `encode_padded` -> `run_pool` / `run_cls` (939-946).
- `src/vision/encoder_cpu.cpp:120` (hparam check), `:125` (`hy4_ = mp.projector() == "hy_v4_flash"`), `:388-390` (`init_cls`).
  The CPU encoder has default, hy4 and cls; I found no pooled-tower CPU path.

**The geometry is hard-coded, not read from the file.** `encoder_cuda.cu:73` `constexpr int H = 16; // heads, every tower`;
`:100` `int E = 1152, F = 4304, D = 72, DP = 80, PV = 768;`; cls overrides to `E = 1024; F = 4096; D = 64; DP = 64; patch = 20`
(267). `src/vision/vision_kernels.cu:10` `constexpr int E = 1152, H = 16, D = 72, DP = 80;`. `launch_layernorm` only has widths
1152 and 1024 (`vision_kernels.cu:575-580`); `launch_attention` only head widths 72 (padded 80) and 64 (585-590). A file with any
other width/heads/MLP/patch is refused at line 275. So "adding a tower" means either matching one of these geometries exactly
or adding a variant.

Tensor names per variant (encoder_cuda.cu): default 344-397 (`v.patch_embd.weight`, `.weight.1`, `v.patch_embd.bias`,
`v.position_embd.weight`, `v.post_ln.*`, `mm.0.*`, `mm.2.*`, `v.blk.N.{ln1,ln2,attn_qkv,attn_out,ffn_up,ffn_down}.*`); hy4 uses
`v.image_newline`, `mm.pre_norm.weight`, separate `attn_q/attn_k/attn_v`; cls 465-497 (`v.class_embd`,
`v.class_position_embd.weight`, `v.pre_ln.*`, `ls1/ls2`, `mm.1.weight`, `mm.2.weight`); pool 563-583
(`mm.input_projection.weight`, `v.std_bias`, `v.std_scale`, `attn_post_norm`, `ffn_post_norm`, `attn_q_norm`, `attn_k_norm`,
`ffn_gate`).

### 2.3 Position-embedding kinds

| Variant | Positions | Code |
|---|---|---|
| default (Qwen3-VL) | learned 48x48 table (2304 rows), bilinear **align-corners** resample to the grid, **plus** 2D RoPE (36 pairs: 18 rows / 18 columns, base 10000) | `vision_kernels.cu:18-29` `axis_taps`, `38-51` `embed_finish_k`, `53-68` `rope_table_k`; `launch_qkv_epilogue` |
| hy4 (SigLIP2-derived) | learned `edge x edge` table (edge from the tensor shape, `encoder_cuda.cu:283-289`), bilinear `align_corners=false` with torch's scale factor `(size + 0.1) / edge`; **no rotation** | `vision_kernels.cu:265-290` `interp_taps`, `embed_finish_interp_k`; `launch_qkv_plain` |
| cls | class token + its own position; learned `edge x edge` table resampled bilinearly (align_corners false, clamped); **axial 2D RoPE** on interleaved pairs (32 pairs) | `launch_embed_cls`, `launch_rope_axial`, `launch_qkv_axial` (vision_kernels.cuh:65-77) |
| pool | separate learned column and row tables (`x[t] += col[px] + row[py]`), 2D RoPE with `theta` from `clip.vision.rope.freq_base`, q/k RMS-normed per head | `launch_pool_embed`, `launch_rope_pool`, `launch_qkv_normed` (vision_kernels.cuh:90-100) |
| LM side | Qwen: 3-D M-RoPE `(t,h,w)` per pad run from the record's grid (`src/vision/mrope_positions.cpp:8-41`); hy4flash has its own `RopeTrack` (`src/models/hy4flash/vision.hpp:55-97`); others place rows as a 1-D sequence | |

There is **no fixed sin-cos position embedding** anywhere and no bucketised (NaViT `bucketize`) lookup.

### 2.4 Variable / non-square resolution, attention masks

- Variable and non-square: **yes**. Default/hy4: any canvas that is a multiple of 32 px per side within the token budget
  (`fit_size`, `src/vision/preprocess.cpp:66-107`, Qwen "smart_resize" arithmetic; `Geometry{patch=16, merge=2, min_tokens=64,
  max_tokens=4096}`, `include/basalt/vision/preprocess.hpp:21-26`); `run` only needs an even patch grid that fits `nmax`
  (`encoder_cuda.cu:703-708`). cls: the picture at its own size, padded to whole 40-px cells (`run_cls` 776-791). pool: whole
  `k x k` cells with `gx,gy <= tables` (`run_pool` 855-861). Work buffers are sized once for `max_tokens` (`arena_bytes`, 588).
- Per-image patch-attention masks: **no**. `launch_attention(q, k, v, out, n, q_begin, q_end, head_dim, scale_log2, s)`
  (`vision_kernels.cuh:26-29`) is full attention of a query range over all `n` keys with no mask argument. The encoder
  processes **one picture at a time at its exact grid**, so no padding mask is needed; the cls tower's padded pixels are real
  inputs ("a pixel past it is -1 before normalising", vision_kernels.cuh:61-62), not masked ones. A NaViT tower that is run
  one slice per call needs no mask either; batching padded slices would.

### 2.5 What a perceiver-style resampler projector needs

Target (as stated in the task): 64 learned queries, one cross-attention layer, 2D sin-cos position embedding added to the
keys, LayerNorms, final projection. Nothing like it exists; grep for `resampler`, `minicpm`, `whisper`, `sincos` finds nothing
relevant in `src/`, `include/`, `serve/`.

Closest existing code, piece by piece:

| Needed | Closest existing | Gap |
|---|---|---|
| SigLIP2-style tower, learned table resampled per grid, no RoPE, q/k/v as three tensors | the `hy4` branch: `encoder_cuda.cu:282-306, 344-397` (stage) and `run` 735-757; CPU `encoder_cpu.cpp:125-204` | only if the tower is 1152 wide / 16 heads / MLP 4304 / **patch 16** (line 275). `run` hard-codes `/16` and 768-value patch rows (703, 710-712). Patch 14 (SigLIP so400m/14) needs its own stage/run pair, like `stage_cls`/`run_cls` which carry `patch` and `PV` |
| post-LayerNorm of the tower | `launch_layernorm(x, postw, postb, act, n, E, eps)` (758) | fine for 1152 |
| key/value projection `E -> D` (D = LM width) | `gemm_bf16` / `gemm_f32` (216-227) are generic in M, N, K | none |
| LayerNorm on D-wide rows (ln_kv, ln_q, ln_post) | `layernorm_k<W, InPlace>` template (`vision_kernels.cu:71-72`) | `launch_layernorm` only dispatches 1152 / 1024 (575-580): add the D instantiation or a runtime-width kernel |
| 2D sin-cos table added to keys | none; structurally like `embed_finish_k` (adds a per-position vector to each row) | new small kernel, or precompute the table on the host at `stage` time and index `[py][px]` |
| cross-attention, 64 queries x n keys, heads of 128 | `attention_k<HD, HDP>` flash kernel (`vision_kernels.cu:129-150`) | it assumes Q, K, V share `n` (`Qh = Q + h * n * HDP`, 140-142) and is instantiated only for 72/80 and 64/64. For 64 queries a plain kernel (or cuBLAS per head + softmax) is enough; simplest is a new `cross_attention_k` |
| learned query rows | same as `v.class_embd` / `v.image_newline` handling (a learned row copied into the weight image, `o_cls`, `o_newline`) | none |
| output projection + copy out | `gemm_*` + `launch_bias_copy` (generic cols) | none |
| CPU reference + parity test | `tests/vision/hy4_encoder_parity.cpp`, `cls_encoder_parity.cpp`, `pool_encoder_parity.cpp` write a synthetic GGUF and compare CPU vs CUDA taps (`TapFn`, encoder_cpu.hpp:17-19) | new reference path in `encoder_cpu.cpp` and a parity test (GPU needed) |
| hparams for the resampler (n_queries, heads, max grid) | hy4/cls derive `edge` from a tensor's shape (283-289, 406-412) | derive from shapes, or add fields to `Hparams` (`mmproj.cpp:199-212`) |
| dispatch | by tensor presence (259-260) or name (281) | add e.g. `resampler = m.find("resampler.query") != nullptr` and a new projector string passed by the model |
| model wrapper | `src/models/gemma4/vision_encoder.{hpp,cpp}` (66 lines), `src/models/hy4flash/vision.{hpp,cpp}` (plan), `vision_encoder.cpp` | new `src/models/<arch>/vision*.cpp`: the slice plan + `ImageEncoder` + `Session::encode_image` |
| converter | `tools/convert/pack_vision.py` (`rewrite_projector_types`), `tools/convert/arch/*.py` (`projector_type`), `tools/convert/checkpoint_gemma4.py:781` writes a clip GGUF | new arch file |
| sidecar | `tools/vision/vision.cpp` handles only `qwen3vl_merger` + `encode(patches, canvas)` | use in-engine (`in_engine_vision = True` in the dialect, as gemma4/hy4/inkling2 do) or extend the sidecar |

Alternative with a precedent: DeepSeek keeps its **whole encoder in the model folder** (`src/models/deepseek41/vision/encoder.cu`,
`VisionEncoder::init(mp, blas, err)` / `encode(rows, plan, out, err)`), reusing only `Mmproj` and `preprocess`. For a tower whose
geometry differs from the three hard-coded ones plus a new projector, a model-owned encoder is less invasive to the shared
`encoder_cuda.cu` (already 961 lines; the repo has a file-length check, `tools/check_file_lines.py`).

Not determinable from this repo: MiniCPM-o 4.5's actual tower geometry (patch size, width, layers), its position-embedding
scheme, the resampler width/heads, and its GGUF tensor names. From memory (unverified here) llama.cpp names MiniCPM-V resampler
tensors `resampler.query`, `resampler.pos_embed_k`, `resampler.kv.weight`, `resampler.attn.{q,k,v,out}.*`,
`resampler.ln_{q,kv,post}.*`, `resampler.proj.weight`.

---

## 3. Slicing / resizing / normalisation, and how row counts reach the prompt builder

### 3.1 Where pixel work happens

All in C++. Python only fetches and re-encodes containers.

| Step | Code |
|---|---|
| fetch + limits | Python `serve/engine/image_source.py:573` `load_image` |
| container normalisation (non JPEG/PNG/BMP/GIF -> PNG, EXIF upright, alpha -> white, 64 MP cap) | Python `serve/engine/vision.py:413-460` |
| decode (stb_image; JPEG/PNG/BMP/GIF first frame; pixel guard) | `src/vision/preprocess.cpp:24-64` `decode_image` |
| size plan | shared `fit_size` (`preprocess.cpp:66-107`); per model: `src/models/gemma4/vision.cpp:9-42` `plan_image`; `src/models/hy4flash/vision.cpp:8-23`; `src/models/deepseek41/vision/plan.cpp:31+`; inkling2 `src/models/inkling2/vision.cpp` |
| resize (Pillow-compatible bicubic, AVX2 twin in `preprocess_avx2.cpp`) | `preprocess.cpp:260-309` `resize_bicubic`, `to_canvas`, `resize_bicubic_to` |
| normalise | host: `normalize_planar` `(v - 127.5) / 127.5` (311-316); CLIP-style double normalisation for the cls tower `patchify_padded` (340-370) / on device `launch_patch_rows` with `PixelNorm`; pool tower on device `bf16(2 (v / 255 - 0.5))` (`vision_kernels.cuh:87-89`). `clip.vision.image_mean/std` are parsed but the default/hy4 path ignores them (fixed 0.5/0.5) |
| patchify (merge order: each 2x2 group's patches consecutive) | `preprocess.cpp:318-333` `patchify`; video `patchify_video` (`include/basalt/vision/video.hpp:45-48`) |
| video sampling/canvas | `src/vision/video.cpp` (`sample_indices`, `fit_video`, `group_times`) |

**Slicing does not exist.** grep for slice/tile/crop/anyres in `src/vision`, `src/models/*/vision*`, `serve/` finds only an FFmpeg
cropping call. Every model today turns one picture into exactly one block of rows from one resized canvas.

### 3.2 How the number of rows is communicated

1. The encoder decides: `Session::encode_image(..., rows, n_rows, grid)`; `enc_command` writes `n_rows` into the SVE1 header and
   the reply `ENC OK <n> <nx> <ny> <ms>` (`session_swap.cpp:220-224, 309-310`; sidecar `tools/vision/vision.cpp:253-262`).
2. Python reads the count from the reply (`vision.py:621` sidecar, `:827` in-engine), stores it with the cache entry
   (`self.cache[key] = (out, n, len(blob), digest)`, 650) and returns `[n, ...]` from `encode` (467).
3. `_prompt_ids` hands the counts to `_expand_images` (`service_prompt.py:296, 299-317`), which turns the template's single pad
   into `n` pads.
4. The engine re-checks: run length must equal the record's `n` (`session_request_read.cpp:71-73`), `n_embd` must equal the
   model's (`:52, 68-69`).
5. Video: `ENC OK <groups> <nx> <ny> <ms> <times>` -> rows per group = `nx*ny` -> `dialect.video_text(times, rows)`.
6. `/v1/messages/count_tokens` runs the same encode to count (`count_media_tokens`, `service_prompt.py:265-273`; docs/api.md:14-16).

Consequences for slices (1 overview + k slices x 64 rows, with `<slice>` / newline tokens between them):

- `ENC OK` carries **one** count per image and `_expand_images` expands **one** pad run per image. Two ways to fit slices:
  - (a) no protocol change: `encode_image` returns one block that already contains the separator rows (the LM's own embedding
    rows for the separator tokens copied in by the session), as hy4flash does with its `v.image_newline` rows
    (`launch_bias_copy_lines`, vision_kernels.cuh:48-50) and DeepSeek with START/NEWLINE/END rows
    (`include/basalt/models/deepseek41/vision.hpp:4-6`). Prompt = one run of `n_total` pads.
  - (b) video-style: one record per slice, reply lists the slice grid, and a new dialect hook (analogous to `video_text`,
    `serve/models/__init__.py:81-84`) writes the per-slice text + pad runs, spliced like `_splice_videos`.

---

## 4. The server <-> engine text protocol

Authoritative summaries: the module docstring `serve/engine/process.py:1-55` and the sidecar header `tools/vision/vision.cpp:8-19`.
Parsers: engine `src/program/serve/protocol.cpp:312-487` (stdin thread), `src/program/serve/commands.cpp:164-391` (`Runtime::dispatch`),
`src/program/serve/request_parse.cpp:11-306` (GEN/GENI line), `src/program/serve/prompt_handles.cpp:51-97`. Client:
`serve/engine/process.py`, `process_solo.py`, `process_batch.py`, `process_control.py`, `process_slots.py`, `process_run.py`,
`process_lines.py`. Writer: `include/basalt/protocol.hpp` (whole lines, one write each). A second, minimal client exists in C++:
`src/program/engine_session.cpp:106-247` (the bench).

### 4.1 Commands (server -> engine)

| Command | Fields | Handled at | Notes |
|---|---|---|---|
| `GEN <max_new> [k=v ...] <ids>` | ids = `id,id,...` \| `@<seq>` \| `#<handle>[+id,id,...]` | `request_parse.cpp:19-25, 207-239` | `max_new >= 1` required (240) |
| `GENI <max_new> [k=v ...] <file> <ids>` | file = SVE1 records or `SVM1` manifest; path may contain spaces (last space splits, 200-205) | same; needs `--vision`/`--vision-external` (303) | |
| `GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...] [cut=c,...] [sp=0]` + `\n` + nbytes UTF-8 | `protocol.cpp:364-437` (`take_text`) | tokenised on the reader thread, rewritten to `GEN ... @<seq>`; text only |
| `SGEN/SGENI <slot> <max_new> ...`, `SGENT` | a solo GEN on that slot's own state | `commands.cpp:351-363` | needs `INFO solo_any_slot=1` |
| `BGEN/BGENI <slot> <max_new> ... [more=1]`, `BGENT` | batch admission: read as `GEN 1`, then the slot continues in batch windows | `commands.cpp:364-383` | |
| `PROMPT <nbytes> [plain=] [cut=]` + text | hold a prompt by handle (tokenised by the engine) | `protocol.cpp:422-428, 456-469` | answered at once, even mid-request |
| `PROMPTI [img] <ids>` | hold ids by handle; `img` marks media | `protocol.cpp:452-455`, `prompt_handles.cpp:51-71` | |
| `PMATCH <handle>` / `PFREE <handle>` | what each idle slot holds of the prompt / drop it | `commands.cpp:337-340`, `prompt_handles.cpp:73-97` | |
| `STOP` | set `stop_req` (not queued) | `protocol.cpp:440` | honoured between prompt chunks and decode windows (`decode_loop.hpp:351`); READY says `stop` |
| `BSTOP <slot>` | that slot ends at its next window | `commands.cpp:260-264`; `slot_window.cpp:284` | |
| `BYIELD <slot>` | a long prompt read gives way and parks in the slot | read inside `read_to` (`session_request_read.cpp:136-163`); stray one ignored (`commands.cpp:265`) | |
| `ENC <img> <out> [<img> <out> ...]` | in-engine image encode | `commands.cpp:266`, `session_swap.cpp:260-311` | paths quoted `"..."` with `\\`, `\"` when they hold spaces (`process_control.py:20`, `vision.py:47-56`) |
| `ENCM ...` | same + keep rows, reply adds `media=<handle>` | `session_swap.cpp:203, 299-310` | advertised by `INFO media_cache=1` |
| `ENCV <video> <out> [fps=F] [max_frames=N] [max_tokens=N]` | video -> one record per group | `session_swap.cpp:225-259` | |
| `VRAM [mib]` | resize expert cache | `commands.cpp:270-282` | |
| `SLEEP` / `WAKE` | give VRAM back / take it again | `commands.cpp:298-330` | |
| `CACHE CLEAR` | empty conversation cache | `commands.cpp:283-286` | |
| `TRACE` | flight-recorder dump | `protocol.cpp:441-451`, `commands.cpp:287-293` | any time |
| `STATS` | start XSLOT/XMAP console lines | `commands.cpp:331-336` | |
| `QUIT` | shutdown | `commands.cpp:384` | |

`k=v` request keys (`request_parse.cpp:87-138`; emitted by `ProcessEngine.sampling_keys`, `serve/engine/process.py:706-794`):
`temperature top_p top_k min_p penalty_last_n penalty_repeat penalty_freq penalty_present seed think_temp think_close
think_close_seq tfs typ top_a xtc_p xtc_t dyna_lo dyna_hi dyna_exp sm_f sm_c relax logit_bias grammar gprompt reply cvec
script_filter logprobs clip ppl ppl_t ppl_score ppl_force score score_top`. Unknown keys are skipped (139). Relevant here:
`reply=N` ("the ids past the first N are the reply this request continues", 56, 97) and `gprompt=N`.

### 4.2 Replies (engine -> server)

| Line | Fields | Emitted | Parsed |
|---|---|---|---|
| `INFO k=v ...` | facts, any time; e.g. `logit_bias= context= spec= mtp_max= lookup= batch_slots= slot_cache= slot0_solo= solo_any_slot= continuous= slot_bias= engine=` (`session_engine.cpp:122-135`), `quant= gpus= ... prefill_yield_media=1 media_cache=1` (113-114), `eos_ids=`, `text_prompt=1`, `commit=`, `lossy=` (`protocol.cpp:518-545`), `running= preempted= preemptions=` (`session_swap.cpp:104`), `elastic_kv_ceiling=`, `cards=` | | `process_lines.py:36-42`, `process_run.py:101-106` |
| `VIDEO on ...|off <why>` | before READY | `session_engine.cpp:112`, `tools/vision/vision.cpp:192` | `process.py:400`, `vision.py:308-310` |
| `READY <ctx> stop` | | `session_engine.cpp:116` | `process.py:401-411` |
| `PT <n> <max_new>` | text request tokenised | `request_image.cpp:50` | `process_solo.py:136-141` |
| `RESUME <reused> <prompt> <cap>` | where the read starts | `request_restore.cpp:546` | `process.py:233` `_note_resume` |
| `PP <read> <total> <ms> <tok/s>`, `PL ...` | prompt progress | `session_request.cpp:295` | `process_solo.py:142-158` |
| `REUSED <n>` | prompt read done | `request_prefill.cpp:107` | listed in `PROTOCOL_LINES` (`process_lines.py:96`), not acted on |
| `P <id> <lp> [<id>:<lp> ...]` then `T <id>` | logprobs line, token | `decode_loop.hpp:283` | `process_solo.py:127-135` |
| `YIELDED <slot> <n>` | read gave way | `request_finish.cpp:111` | `process_control.py:601-604` |
| `DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <drafts_acc> <drafts_off> <reused> <hits> <lookups> <ram_blobs> <file_blobs> <file_mb> <prompt_read> <offloaded> <windows> <read_ms>` | finish in `stop length cancel error` | `request_finish.cpp:84-117` | `process.py:665-693` `_parse_done` |
| `ERR <message>` | request refused/failed; coded forms `ERR context_overflow prompt=N max_new=M context=C[ slot=S]: ...`, `ERR context_no_room ...`, `ERR context_kv_room ...` (`include/basalt/protocol.hpp:34-57`); `ERR media cache miss`; `ERR the prompt and its images do not match`; ... | | `process_lines.py:155` `request_err` |
| `BADM <slot> <0\|1\|2>` | admission done: 0 finished, 1 continues (token sent), 2 continues (no token yet) | `request_finish.cpp:213` | `process_control.py:595-600` |
| `BWAIT <slot>` | no KV room now | `session_request_read.cpp:27, 328` | `process_control.py:592-594` |
| `BT <slot> <id> [<id> ...]`, `BP <slot> ...` | slot tokens / logprobs | `slot_window.cpp:264-282` | per-slot queues (`process_run.py:141-150`) |
| `BDONE <slot> <n> <finish> <ms> <drafts_acc> <drafts_off> <windows> <hits> <lookups> <offloaded> <files>` | finish also `room` | `slot_window.cpp:465-467` | `process_slots.py:95-121` |
| `PROMPT <handle> <n>` / `PROMPT ERR <why>` | | `prompt_handles.cpp:62-69`, `protocol.cpp:425, 462` | `process_slots.py:296-314` |
| `PMATCH <handle> <match>:<held>[:turn] ...` | one entry per slot | `prompt_handles.cpp:91-95` | `process_slots.py:316-338` |
| `ENC OK <rows> <nx> <ny> <ms>[ media=<h>]` / `ENC OK <groups> <nx> <ny> <ms> <t,...>` / `ENC ERR <msg>` | | `session_swap.cpp:255-257, 309-310, 316` | `process_control.py:476-479` |
| `VRAM k=v ...`, `CACHE conversations= ram_mib= disk_conversations= disk_mib=` / `CACHE ERR`, `TRACE path=` / `TRACE ERR` | | `runtime.cpp:289` | `process_control.py:311-419` |
| `CONV parked= bytes= evictions= refused= [...] [restored= restored_ms=] [disk_*]` | conversation cache figures, any time | `include/basalt/protocol.hpp:70-118` | `process_lines.py:16-28` |
| `XSLOT`, `XMAP`, `XGAP` | console figures after `STATS` | `console_stats.hpp`, `decode_gaps.hpp` | `serve/engine/console.py:25` |
| fatal prefixes `ERR verify: timed out at layer ...` | engine is unusable | | `process_run.py:13, 126-133` |

Sidecar `basalt-vision` protocol (stdin/stdout of its own process): `VIDEO ...`, `READY <n_embd>`, then `ENC <img> <out>` ->
`OK <n> <nx> <ny> <ms>` | `ERR <msg>`; `ENCV ...` -> `OK <groups> <nx> <ny> <ms> <times>`; `QUIT`
(`tools/vision/vision.cpp:12-19, 192-264`).

Wire formats on disk:

- **SVE1**: `int32 {0x31455653, n_rows, nx, ny, n_embd}` + `float32[n_rows][n_embd]`, row `i` at `(x = i % nx, y = i / nx)`;
  several records concatenated in prompt order (`tools/vision/vision.cpp:17-19`; `session_runtime.hpp:38` `kEmbeddingsMagic`;
  writer `session_swap.cpp:220-224`; reader `session_request_read.cpp:68-87`).
- **SVM1**: ASCII `"SVM1\n"` then one media handle per line, one per pad run (`session_request_read.cpp:45-66`; writer
  `vision.py:509`; docs/architecture/serving.md:73-88). Handles are `<4 random ints>-<serial>` (`media_cache.hpp:29-37`), LRU of
  256 MiB (`media_cache.hpp:24`); a request holds shared ownership of its blocks.

### 4.3 Cancellation and checkpoints

- Hard cancel: `STOP` (solo) / `BSTOP <slot>` (batch). Client: `process_solo.py:90-101, 173-183`, `process_control.py:526-531`.
  Soft stop (`stop_soon`): STOP is sent but the tokens of windows under way still arrive, and the generator ends at DONE:
  "the engine holds exactly the prompt and every token yielded but the last, so a next request that extends them reads only
  its new tokens" (`process_solo.py:19-22`). Engine side: `consumed` = prompt + committed tokens (`decode_loop.hpp:33-34, 266`);
  `runtime_.live.swap(consumed)` on completion (`request_finish.cpp:55`).
- Checkpoints are **not a protocol command**; the engine takes them itself while reading a prompt: root (end of the system
  prompt), turn boundary, right after the last media block and one media block earlier (`request_prefill.cpp:47-89`,
  docs/architecture/serving.md:36-42), plus `--prompt-cache-every`. Flags: `--prompt-cache N` (checkpoints kept, "~118 MB of RAM
  each" for the GDN models, `data/flags.toml:164`), `--prompt-cache-root`, `--conversation-cache-*` (RAM/disk parking of whole
  conversations). The only cache command is `CACHE CLEAR`. A checkpoint is "the model's ordinary running-state save/restore,
  while positional KV cells below it remain unchanged" (serving.md:38-39); for a plain attention LM the running state is small.

### 4.4 Can a prompt that is only embedding rows + a few tokens be appended to the conversation in the same slot?

**Yes, but only by re-sending the whole prompt; there is no delta/append command.**

Mechanism (`request_restore.cpp`):

```cpp
bool Request::starts_with(pre, pre_imgs) {                       // 10-15
    const int64_t L = pre.size();
    if (L < 1 || L > n - 1) return false;                         // the last token is always the first window
    if (!conversation_ids_equal(pre.data(), pre.size(), ids32.data())) return false;
    return runtime_.imgs_below(runtime_.req_imgs, L) == pre_imgs; // same media keys (start position + content hash)
}
...
if (runtime_.live_ok && starts_with(runtime_.live, runtime_.live_imgs)) { resume = live.size(); from_live = true; }   // 175
```

- If the slot's live conversation (ids **and** media keys `{start, fnv1a hash}`, `include/basalt/core/conversation_cache.hpp:256-260`)
  is a strict prefix of the new prompt, `resume = live.size()` and `from_live = true`: **no checkpoint mount, no restore**
  (the mount at 501-521 runs only when `resume > 0 && !from_live`). The read then covers only `[resume, n-1)`: the new rows go
  through `prefill_embeddings`, the new tokens through `prefill_chunk`, then decode starts.
- If the live state is gone (another request used the slot, the conversation was parked, a restart), the order of fallbacks is:
  a checkpoint of the chain (176-180, needs `checkpoint_mount`), another idle slot's copy (193-207, 379-442), a conversation
  parked in RAM (208-222) or on disk (214-216, 285+), else a full re-read from token 0 (522-525).
- Constraints that shape a streaming use: `max_new >= 1` (every request samples at least one token; with `max_new = 1` the
  sampled token is *not* committed, so `GENI 1` is effectively "prefill only"); the prompt must end with a non-pad token
  (`session_request_read.cpp:94`); a pad run must be exactly one record.
- What it costs per extension, in today's code:
  1. Transport: the full id list as decimal text (`GENI` line, or `PROMPTI img` + `PMATCH` + `BGENI`/`SGENI` in batch mode).
  2. `prepare_image` walks **all** pad runs from token 0 and, for SVE1 files, **reads and FNV-hashes every row of every record
     again** (68-87). With an SVM1 manifest it is one handle lookup per record (a linear list scan, `media_cache.hpp:43-51`).
     Python likewise rewrites the whole combined file per request (`vision.py:505-512`).
  3. Prefix compare over all ids + media keys (cheap).
  4. Read of the new part only; checkpoints at the media/turn boundaries of the new part.
  5. At least one decode window.
- Handles exist only for rows the engine encoded itself via `ENCM`; there is **no command to register externally computed rows**
  as a media handle. The 256 MiB LRU evicts old handles; a miss is `ERR media cache miss` and the server retries once with full
  bytes (`process_solo.py:26-42`; serving.md:82-86).
- A model that is generating cannot take new rows mid-generation. The cycle is stop -> extend -> resume. The server already
  does exactly this for one case: `Service.run`'s pass loop stops the engine softly at a thinking budget / answer-now and
  re-issues the request with `prompt = prompt + seg + extra` and `reply=N` (`serve/service.py:209-213, 494, 545-548`), with the
  same embeddings file on every pass (236).

Order of magnitude for a duplex stream (my arithmetic, assuming ~64 vision rows + ~25 audio rows per second and a 4096-wide
LM, none of which is established by this repo): about 89 rows x 4096 x 4 B = 1.46 MB of rows per second. After 3 minutes the
re-read/re-hash per tick is ~260 MB and the 256 MiB media LRU is full. So the "works today" path is fine for a prototype and
quadratic for a real session.

---

## 5. Long-lived bidirectional sessions: what exists

Nothing bidirectional exists.

- HTTP stack: stdlib `ThreadingHTTPServer` + `BaseHTTPRequestHandler` (`serve/handler.py:854-898`). Dependencies are numpy, jinja2,
  markupsafe, regex, pyyaml, tqdm, pillow, pypdf, psutil (`pyproject.toml:7-17`): no websocket/ASGI library.
- `websocket` / `Upgrade`: no occurrence in `serve/`, `src/`, `include/`.
- `/v1/realtime` and `/v1/audio` are explicitly "not implemented" families -> 501 (`serve/handler.py:47-52`, `_unsupported`
  `serve/handler_pages.py:178-183`), and a test pins that: `serve/tests/test_openai_surface.py:127-128, 143`.
- SSE is server -> client only: `_sse()` (`serve/handler_pages.py:127-136`) used by the streaming replies of
  `/v1/chat/completions` (`handler_chat.py:63-83`), `/v1/responses`, `/v1/messages`, and the console's `/api/state/stream`,
  `/api/logs/stream` (`serve/handler.py:100-106`). The request body is read once.
- The only "steer a running request" side channel: `POST /v1/answer_now` by request id or session
  (`serve/handler.py:715-723`, `serve/live.py:14-96` `LiveRequest.answer_now` event, read in `Service.run`). It is the closest
  existing pattern to "client input arrives while a reply streams".
- Session affinity exists: session id from headers or body `session_id` (`serve/handler.py:167-182`, docs/running.md:73-76),
  `x-session-conversations: 1` pins a session to one slot (`pick_slot`, `serve/engine/process_slots.py:345-397`).
- Engine side: the stdin reader thread accepts lines at any time (STOP, TRACE, PROMPT/PROMPTI are handled immediately;
  ENC*/PMATCH/BSTOP between batch windows), so the pipe protocol itself is already asynchronous enough for a duplex driver.

---

## 6. Every place that enumerates input kinds (for a new `audio` modality)

Already audio-aware (no change needed or trivial):

- `tools/test_model_metadata.py:26` `set(m["input"]) <= {"text", "image", "video", "audio"}`.
- `docs/architecture/adding-a-model.md:39` lists `input` values `text, image, video, audio`.
- `serve/models/qwen4_encoding.py:35` `AUDIO_START, AUDIO_END, AUDIO_PAD`, and `:611-614` renders an `audio`/`audio_url` part as
  `<|audio_start|><|audio_pad|><|audio_end|>` (template only; nothing downstream feeds rows for it).
- `serve/models/gemma4.py:37` `OWN_TOKENS` contains `<|audio>`, `<|audio|>`, `<audio|>` (kept literal in message text only).

Must change:

| Area | Location | Today |
|---|---|---|
| model list | `docs/models/models.json:3-14` (`"input": [...]`), `docs/models/index.md`; `src/models/registry_table.cpp` (one entry per model, checked by `tools/test_model_metadata.py:16-19`) | text/image/video |
| content-part names | `serve/frontend.py:110-112` `IMAGE_PARTS`, `VIDEO_PARTS`, `VIDEO_OPTIONS` | no audio tuple |
| part detection | `serve/frontend.py:170-172` `_has_image` (image+video only; otherwise content collapses to text via `_text_of`, 95-107) | an `input_audio` part is dropped silently |
| part -> item | `serve/frontend.py:175-220` `_image_source`, `_video_source`, `_video_item`; `223-247` `_parts_of` | |
| media lists | `serve/frontend.py:250-259` `images_of`, `media_of` (`item.get("type") in ("image", "video")`) | |
| literal scanning | `serve/frontend.py:440-443` `_is_source` (`in ("image", "video")`), `:487` (`x.get("type") == "image"`), `:266-267` `VISION_TAGS` | |
| Anthropic blocks | `serve/frontend.py:807` | text / image / video / document |
| Responses parts | `serve/api/responses.py:95-112` (+ import of `IMAGE_PARTS, VIDEO_PARTS` at 34); error text at 111 | 400 on unknown kinds |
| documents | `serve/api/documents.py:49, 157-162, 288` (page images become `image_url` items) | |
| OpenAPI schema | `serve/api/openapi.py:26-52` (`TextPart`, `ImagePart`, `ContentPart` with `video_url`) | `serve/tests/test_openapi.py:53, 71, 149` hold it to the server |
| prompt builder | `serve/service_prompt.py:282-297` `_prompt_ids` (images/videos split by `item["type"]`), `196-220` `_check_videos`, `256-263` `_check_images`, `431-486` `_encode_media` (`item["type"] == "image"` at 443, 472), `189-194` `video_on` | |
| encoder client | `serve/engine/vision.py:476-496` `encode_media` (`kind == "image"` else video), `185-188` `video_rows`, limits 24-31 | |
| source kinds | `serve/engine/image_source.py:60-73` `Kind`, `IMAGE`, `VIDEO` | |
| dialect interface | `serve/models/__init__.py:31-36` (`image_pad`, `image_start`, `video_pad`, `video_marker`, `video_max_tokens`, `in_engine_vision`), `:81-84` `video_text` | |
| dialect selection | `serve/models/__init__.py:91-119` `dialect_for` (new arch needs a branch) | |
| per-dialect encoders | `serve/models/deepseek41_encoding.py:294-316, 578` (image only), `serve/chat_template.jinja:1-29` | |
| advertised modalities | `serve/service_core.py:214-216` (`input_modalities`), `serve/handler_pages.py:15, 46, 54-56` (`/props` `modalities`, `capabilities`), `serve/server.py:537` (`"video"` card flag), `serve/service_status.py:353`, `serve/web/topbar.js:205` | |
| unimplemented families | `serve/handler.py:47-52` (`/v1/audio`, `/v1/realtime`) | 501 |
| engine pad ids | `include/basalt/program/options.hpp:162-163` (`image_pad_id`, `video_pad_id`), `src/program/cli/startup.cpp:101-102`, `include/basalt/model/adapter.hpp:557-561` `TokenNames{image_pad, video_pad}`, `data/flags.toml:437-439` | no audio pad |
| engine pad tests | `session_request_read.cpp:51-53` `is_pad`, `request_prefill.cpp:81`, `request_finish.cpp:205` (`media_end_boundary(..., image_pad_id, video_pad_id)`), `src/vision/mrope_positions.cpp:17` | |
| engine encode hooks | `include/basalt/model/adapter.hpp:498-523` (`encode_image`, `encode_patches`, `reads_patches`, `images_begin/done`, `prefill_embeddings`), `ImageGrid` 150-153 | no audio hook; `prefill_embeddings` itself is modality-agnostic |
| docs | `docs/running.md:386-434`, `docs/configuration/image-sources.md`, `docs/api.md` | |

Tests that pin the current enumeration (would need new cases or edits):
`serve/tests/test_video.py` (71-101 request shapes of all three APIs, 159-189 refusals, 212-255 count, 257 engine start line),
`serve/tests/test_tool_result_images.py`, `serve/tests/test_inkling2_vision.py`, `serve/tests/test_live_usage.py:406-407, 415`
(`input_modalities == ["text","image"]`, `/props` modalities), `serve/tests/test_answer_now.py:264, 274` (props keys, `video`
capability), `serve/tests/test_openai_surface.py:127-128, 143, 158` (501 for `/v1/audio`, `/v1/realtime`),
`serve/tests/test_openapi.py`, `serve/tests/test_request_shapes.py:192, 337-398` (ENC shapes),
`serve/tests/test_reasoning_effort.py:126, 160` (`dialect_services()`: "a test fails for a dialect missing there",
adding-a-model.md:28-30), `serve/tests/test_image_scan.py`, `serve/tests/test_vision_cache.py`, `tools/test_model_metadata.py`,
`tools/test_model_registry.py`.

---

## 7. Serve tests on a Mac with no GPU

All of `serve/tests` is GPU-free by design: CI runs it in the `lint` job on `ubuntu-24.04` with no GPU
(`.github/workflows/ci.yml:92-126`: `uv sync --locked --inexact --group test`, then
`python -m pytest serve/tests -n auto --dist worksteal -q`). Tests use `MockEngine` (`serve/engine/mock.py:21`), stand-in
encoders (`serve/tests/test_inkling2_vision.py:21-37`, `test_video.py:29 FakeVision`), fake engine scripts
(`serve/tests/test_fatal_recovery.py:41-46`) and `ProcessEngine` over fake pipes.

Dependencies (`pyproject.toml`): `requires-python >= 3.12`; runtime deps numpy 2.5.3, jinja2 3.1.6, markupsafe 3.0.3,
regex 2026.9.10, pyyaml 6.0.3, tqdm 4.70.1, pillow 12.3.0, pypdf 7.0.1, psutil 7.2.2; group `test`: safetensors 0.8.0,
pytest 9.1.1, pytest-xdist 3.9.0. `[tool.uv] package = false`.

Commands (docs/building.md:123 and CI):

```
uv sync --locked --group test                      # makes .venv at the repo root (uv fetches CPython >= 3.12 if needed)
.venv/bin/python -m pytest serve/tests -q          # add: -n auto --dist worksteal
```

What I actually ran. A `.venv` (CPython 3.13.15, uv 0.12.17, the test group installed) and a `.pytest_cache` were already present
at the repo root when I got to this step; I did not create them and did not run `uv sync` (they appeared after my first
directory listing, presumably from another process). I ran pytest against that venv with no writes into the repo
(`PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`, `--basetemp` and `TMPDIR` in the scratchpad; `git status` stayed clean).
Machine: macOS (Darwin 25.5, Apple Silicon), system `python3` is 3.9.6 (too old; use the venv).

- Direct path (the checkout lives under `.../Application Support/...`): **2452 passed, 27 skipped, 10 failed** in 89 s (`-n 6`).
- Same tree through a symlink whose path has no space: **2461 passed, 27 skipped, 1 failed** in 99 s.
- All 10 failures come from the space in the checkout path, not from macOS or the missing GPU:
  9 fake-engine tests (`serve/tests/test_fatal_recovery.py` x8, `test_metrics.py::EngineStderr::test_without_a_log_file...`) write
  a script with the shebang `#!<sys.executable>` (`test_fatal_recovery.py:46`), which cannot be executed when the interpreter
  path contains a space; they pass through the no-space symlink. `test_config.py::ConfigFile::test_version` splits an error
  message on whitespace (`test_config.py:310-311`) and still fails through the symlink because the config code resolves the
  real path. I expect it to pass in a checkout whose real path has no space; I did not verify that.
- 27 skips: Windows-only integrity labels (`test_vision_dir_label.py`, 9); Linux-only (`/proc`, `O_PATH`,
  `PR_SET_PDEATHSIG`: `test_image_fetch.py` x3, `test_lifeline.py` x2); "no built bin/basalt" (`test_startup.py:411`,
  `test_config.py:786`); pack/tokenizer/template not on the machine (`test_hy4flash_dialect.py` x2, `test_detok.py` x2,
  `test_qwen4_dialect.py` x4 needing `BASALT_QWEN4_TEMPLATE`); `openai` package missing (`test_image_sources.py:306`);
  "only 127.0.0.1 is configured here" (2).

Not runnable on a Mac: anything native. The root project is `project(basalt VERSION 0.8.0 LANGUAGES C CXX CUDA)`
(`CMakeLists.txt:13`), `tools/vision` requires `CUDAToolkit` (`tools/vision/CMakeLists.txt:35`), and
`cmake/tests_prefill_cpu.cmake:381` says "macOS is not a platform". So the C++ host tests (`vision_preprocess_test`,
`vision_resize_test`, `vision_gemm_cpu_test`, `video_test`, `gemma4_vision_test`, ... `cmake/programs.cmake:141-163`,
`cmake/model_libs.cmake:260-292`) and the GPU parity tests need a Linux/Windows box with the CUDA toolkit. Not run by me:
`node serve/tests/test_web_logs.cjs`, the `tools/` pytest files and the converter/migration unittests (ci.yml:119-126).

---

## 8. Assessment: least invasive way to feed externally computed rows into a running conversation

### 8.1 What already works without touching the engine core

The engine's GENI path is already "rows from somewhere else": `--vision-external` sets `o.vision = true` without the in-engine
encoder (`src/program/cli/arguments.cpp:209-210`, `include/basalt/program/options.hpp:167-173`), and the Python `Vision` class
(`serve/engine/vision.py:212`) is a client for a separate encoder process that writes SVE1 files. `prefill_embeddings` does not
know what the rows mean. So, for a model whose `ModelSession` implements `prefill_embeddings` (required anyway):

1. An external encoder (Whisper-style audio encoder + projector, or the vision tower + resampler) writes SVE1 records with
   `n_embd` = LM width and `nx = ny = 0` (sequence placement).
2. The server lays out one run of exactly `n_rows` pad tokens per record (`dialect.image_pad`), with a non-pad token between
   runs and at the end, and concatenates the records in prompt order.
3. `GENI`/`SGENI`/`BGENI` with the full ids; pin the session to a slot (`x-session-conversations: 1` path, `pin_session`).
4. Each tick of a duplex session: soft-stop the running generation (`stop_soon` -> STOP -> DONE), append the new records and
   ids, send again. The engine prefix-matches the live conversation (`from_live`, no checkpoint mount) and reads only the new rows.

This needs no new engine command and reuses the pass loop that already exists in `Service.run`. Its cost is O(session length)
per tick (section 4.4), and audio would be riding on the image pad token.

### 8.2 Concrete engine changes, smallest first

1. **A pad id for audio (optional, small).** Add `audio_pad` to `TokenNames` (adapter.hpp:557-566) and `audio_pad_id` to
   `CommonOptions` (options.hpp:162-163, startup.cpp:101-102), and include it in the three `is_pad` sites
   (`session_request_read.cpp:53`, `request_prefill.cpp:81`, `request_finish.cpp:205`). Not needed if the model's template uses
   one placeholder token for both image and audio rows (I believe MiniCPM-o does, with `<unk>`; unverified here).
2. **Register external rows as media handles (small, removes the O(session) re-hash).** A command such as
   `EMBM <sve file>` handled next to `ENC` (`commands.cpp:266`) that reads each record of the file, builds a `Block` exactly as
   `prepare_image` does (`session_request_read.cpp:74-87`) and answers `ENC OK <rows> <nx> <ny> <ms> media=<handle>` per record
   via `media_cache.put` (as `session_swap.cpp:299-310`). Later requests then send `SVM1` manifests. Also needed: a budget
   larger than the fixed 256 MiB (`media_cache.hpp:24`) or pinning of handles that belong to a live session, because an evicted
   handle costs a full legacy retry. Python side: `MediaManifest` and the retry already exist.
3. **A true append request (medium, makes a tick O(delta)).** e.g. `XGENI <slot> <max_new> [k=v] <file-of-new-records> <new ids>`:
   in `Request::parse` build `ids = slot's live ids + new ids` (same shape as the `#<handle>+ids` branch,
   `request_parse.cpp:221-235`); in `prepare_image` start the pad scan at `live.size()` and set
   `req_imgs = live_imgs + new keys`; everything after that (restore -> `from_live`, read of the tail) is unchanged
   (`read_to` already skips blocks before `at`, `session_request_read.cpp:114-115`). It must fail cleanly when the slot no longer
   holds the conversation (a coded ERR like `media cache miss`) so the server falls back to a full GENI. This also removes the
   per-tick id-list resend. It touches the shared request path, which the docs treat as a frozen contract checked against a
   frozen engine (serving.md:27-29), so it is the change to plan most carefully.
4. **Model adapter work (unavoidable):** the new arch under `src/models/<arch>/` with `prefill_embeddings`, its `TokenNames`, and,
   if the vision tower runs in the engine, `encode_image` + the resampler (section 2.5). An audio encoder inside the engine
   would need a new hook (`encode_audio`) and command; running it as a sidecar avoids that and avoids stalling decode windows
   (an in-engine `ENC` pauses decoding slots: `process_control.py:424-426`).

### 8.3 Concrete server changes

1. **Audio encoder client** modelled on `Vision` (`serve/engine/vision.py:212-731`): spawn, READY handshake, `ENC`-style line per
   chunk, SVE1 output, content-hash cache. The existing `basalt-vision` sidecar cannot be reused as is (only `qwen3vl_merger`,
   images/video only).
2. **Modality plumbing** per section 6: `AUDIO_PARTS` + `_audio_source` in `frontend.py`, `media_of`, `_check_audio`,
   `_encode_media` third kind, `Kind AUDIO` in `image_source.py`, dialect fields (`audio_pad`, `audio_marker`,
   `audio_text(rows)` by analogy with `video_text`), `input_modalities`/`/props`, OpenAPI schema, docs, tests.
3. **Session transport.** There is no bidirectional endpoint. Options: (a) add WebSocket framing by hand on top of
   `BaseHTTPRequestHandler` or add a dependency (both `pyproject.toml` and `uv.lock` pin everything); (b) no new dependency:
   an SSE stream down plus POSTs up keyed by a session id, following the `/v1/answer_now` + `LiveRequests` pattern
   (`serve/live.py`). `/v1/realtime` is currently a pinned 501 (`test_openai_surface.py:143`), and every new route must be in the
   OpenAPI document (`serve/tests/test_openapi.py:53`; docs/api.md:25-26).
4. **A duplex driver** in the service: owns one slot for the session, loops over {new chunk arrived, token arrived}; on a chunk:
   soft stop, extend prompt + embeddings, resume. This is the generalisation of the existing pass loop
   (`serve/service.py:209-548`: `stop_soon`, `prompt = prompt + seg + extra`, `reply=N`). The request FIFO / control-line locks
   (`self.fifo`, `_take_control`, `process_slots.py:183`) currently assume request-shaped work; a session that holds a slot for
   minutes interacts with admission (`AdmissionQueue`, `serve/engine/slots.py`) and with idle parking
   (`commands.cpp:216-246`), which I did not analyse.

### 8.4 Recommendation in one line

Prototype with 8.1 (zero engine-protocol change: sidecar encoders writing SVE1, full GENI each tick, pinned slot), then add
8.2 step 2 (handles for external rows) or step 3 (append request) once the per-tick cost is measured; keep the audio encoder
out of the engine process.

---

## 9. Could not determine / caveats

- MiniCPM-o 4.5 specifics (tower geometry and patch size, position-embedding scheme, resampler width/heads/tensor names, the
  placeholder tokens for image/audio rows, audio row rate, slice separators). Nothing about it is in the repo; statements about
  it are assumptions and marked as such.
- Runtime behaviour: nothing was built or run natively (no CUDA, macOS unsupported). All engine statements are from reading.
- `qwen4exp`'s own serving path (`src/models/qwen4exp/serve/`, `engine.hpp:665 enc_command`, `vision.cpp`) was only skimmed; the
  trace above is the shared session engine. The GENI file format and pad-run rule are the same by its own comment
  (`src/models/qwen4exp/serve/verify.cpp:325-329`).
- `src/prefill/**` was not read beyond confirming it has no embedding-specific entry points; rows enter through the model's
  `prefill_embeddings` / `PrefillImageSpan`, not through shared prefill code.
- Whether `--vision-external` is accepted for every session-engine model: the flag table shows no per-model restriction
  (`include/basalt/model/flag_table.inc:154`), not checked per adapter. The Python launcher forces in-engine vision for dialects
  with `in_engine_vision` (`serve/engine/modelfile.py:117-124`).
- The cost of a checkpoint for a new model depends on what its adapter lists in `running_state`; not measurable here.
- Interaction of a minutes-long pinned slot with admission, preemption (`INFO preempted=`), parking and the stall watchdog
  (`--stall-seconds`, `protocol.cpp:546-572`) was not analysed.
- `test_config.py::ConfigFile::test_version` passing on a space-free real path is expected but unverified.
- The `.venv` / `.pytest_cache` at the repo root were not created by me.
