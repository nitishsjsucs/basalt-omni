# M2 design: vision in

Written before the code. Goal: a picture in a chat request reaches MiniCPM-o's language model as the checkpoint's own
processor and vision modules would feed it, through basalt's existing image path (`--vision dynamic`, `ENC`, `GENI`), with
no change to the shared serving protocol.

## What the checkpoint does (notes D, section 4; `processing_minicpmo.py`, `modeling_navit_siglip.py`, the Resampler)

1. **Slice plan.** From the picture's size and `max_slice_nums` (9 in chat, 1 in duplex): an overview resized to about
   448 x 448 of area on a 14-pixel grid, and for a large picture a grid of `cols x rows` slices cut from a second resize.
   Python `round` (half to even) and `int()` truncation are part of the rule.
2. **Pixels.** PIL bicubic resize on 8-bit RGB, `(v / 255 - 0.5) / 0.5`, 14 x 14 patches in raster order.
3. **Tower** (SigLIP, NaViT): a linear patch embedding with bias (588 -> 1,152), a learned 70 x 70 position table looked up
   by bucket (no interpolation), 27 pre-LayerNorm layers (16 heads of 72, scores scaled by 72^-0.5, MLP 4,304 with tanh
   GELU, biases everywhere, epsilon 1e-6), a final LayerNorm. Each picture or slice runs alone at its own grid: no mask.
4. **Resampler**: one cross-attention of 64 learned queries over the tower's rows. Keys are `ln_kv(kv_proj(x))` plus a 2D
   sin-cos position (keys only, the column coordinate in the first half), values the same without the position, 32 heads
   of 128, then `ln_post` and a right-multiplication by `proj`. 64 rows of 4,096 per picture or slice, whatever its size.
5. **Prompt.** `<image_id>N</image_id>` (chat), `<image>` 64 rows `</image>`, then per slice row
   `<slice>` 64 rows `</slice>` for each column, the slice rows joined by a newline.

## Decisions

**A model-owned encoder in `src/models/minicpmo/vision/`**, as DeepSeek keeps its own (`src/models/deepseek41/vision`).
The shared encoder's geometry is hard-coded for 16-pixel patches, has no bucketed position lookup and no resampler, and
`encoder_cuda.cu` sits at the file-length cap. The tower's width, heads and MLP are the shared ones, but a variant inside
the shared file would touch four shipped models' encoder for one model's sake.

**It reads the pack's `omni/vision` section as it is**: a safetensors image, BF16, the checkpoint's names. No clip GGUF,
no converter change. The 2D sin-cos table and the position buckets are computed at load.

**One block of rows per picture, wrappers included.** `encode_image` returns
`E(<image>) [64] E(</image>) { E(<slice>) [64] E(</slice>) ... E("\n") between slice rows }`, where `E(t)` is the language
model's own embedding row of token `t`. An embedding row that is a token's own row gives the token's result (the model's
reference test checks exactly this, bitwise), so the block is one run of `66 (1 + cols rows) + rows - 1` placeholders and
the server's one-count-per-image protocol stands (`ENC OK <n>`, `_expand_images`). hy4flash and DeepSeek already put
their separator rows into the block this way. The image id is text the dialect writes before the run.

**The bucket table is computed as torch computes it**, in float32: `bucketize(arange(0, 1 - 1e-6, 1 / n), arange(1 / 70,
1, 1 / 70), right=True)`. The exact ties (a patch edge on a bucket edge) depend on float32 rounding, so the C++ repeats the
float32 operations and a CPU test holds it to a table torch wrote for every grid size 1 to 128.

**The weights stay on the card** (1.0 GB BF16), loaded at start with `--vision dynamic`. The lending region the other
towers use exists to give a full card back its room; here the card has about 17 GiB to spare with the whole context.
The dry run counts them (`CardMemory::vision`).

**Precision on the card**, as DeepSeek's encoder: BF16 weights as stored, bf16 inputs to the products (cuBLAS), an fp32
residual stream, fp32 scores and softmax.

**`max_slice_nums` is 9**, the checkpoint's chat default; the duplex session of M4 asks for 1.

## Order of work, and what each step can prove without a GPU

| Step | Code | Proof here |
| --- | --- | --- |
| 1 | `vision/plan.{hpp,cpp}`: the slice plan and the block's layout | CPU test against sizes the checkpoint's own processor gives for a sweep of pictures |
| 2 | `vision/reference.{hpp,cpp}`: the tower and the resampler in plain C++ (fp32), reading `omni/vision` | against the checkpoint's own modules in PyTorch on the real weights, on a CPU |
| 3 | `vision/encoder.cu`: the same on the card | compiles; a parity program against step 2 for the card to run |
| 4 | `Session::encode_image`, the adapter's `--vision`, the memory plan | compiles; the CPU tests of the plan |
| 5 | the dialect: image parts, the image id, capabilities; `models.json` gains `image` | server tests |

Step 2 is also the reference the GPU parity program compares against, so the card's first run of the encoder is checked
against arithmetic that was itself checked against the checkpoint.

## What remains: step 3

Steps 1, 2, 4 and 5 are built and checked; pictures work on the CPU reference. The card's encoder is not written. Where
it starts: the engine already has the device kernels of a tower of this shape (`src/vision/vision_kernels.cuh`: layer
norm, the q, k, v split for 16 heads of 72 without rotation, full attention, bias and GELU epilogues, and
`vision::CudaEncoder` around them with weights lent room on the model's card, as `src/models/gemma4/vision_encoder.hpp`
drives it). What this model adds to them: the position table looked up by bucket (`position_buckets`, not resampled),
the tanh GELU, reading the weights from `omni/vision` under their checkpoint names, and the resampler (one
cross-attention of 64 queries over the tower's rows with the 2D sine-cosine positions on the keys, 32 heads of 128). Its
parity program compares every picture's 64 rows, and the tower's rows through the reference's tap, with
`VisionReference` on the same picture. It is best written with the card in reach.

## Not in M2

Cached screen tiles and a faster encoder (M6); video (the checkpoint has no temporal module: frames are pictures);
the duplex wrappers without image ids or newlines (M4, same encoder, another block layout).
