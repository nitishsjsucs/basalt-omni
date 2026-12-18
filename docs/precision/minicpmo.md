# MiniCPM-o 4.5 precision

Where MiniCPM-o 4.5's language model rounds. Method: the [quality suite](quality-suite.md). Guide:
[MiniCPM-o 4.5](../models/minicpmo.md).

## Summary

- **Against the BF16 model: not measured.** No pack has run on a GPU yet, and the quality suite has no reference for this
  model ([below](#against-the-reference)).
- **Batch windows are built not to change output:** a row's arithmetic does not depend on the rows beside it. The model's
  reference test checks it bitwise; it has not run.
- **No drafting:** every token is plain decoding.

## Weights

| Tensors | Stored as | From the BF16 checkpoint |
| --- | --- | --- |
| Attention projections | FP8 E4M3, an FP32 scale per matrix | rounded once |
| MLP projections | FP8 E4M3, an FP32 scale per matrix | rounded once |
| MLP projections with `--mlp-nvfp4` | NVFP4 planes (E2M1, an E4M3 scale per 16 values, an FP32 scale per matrix) | rounded once |
| Output head (its own rows, not the embedding) | FP8 E4M3 rows, an FP32 scale per row | rounded once |
| Token embedding | BF16, in page-locked RAM | as stored |
| Norms | F32 | as stored; the loader multiplies its copy of each query norm by 1 / sqrt(128), the attention scale |

## Where each stage rounds

| Stage | Format | Arithmetic |
| --- | --- | --- |
| Projections, MLP, head | FP8 E4M3 weights | decode: bf16 activations, fp32 sums; prompt chunks: activations rounded to E4M3 per row (scale amax / 448) on the FP8 tensor cores, fp32 accumulation |
| MLP with `--mlp-nvfp4` | NVFP4 planes | decode: bf16 activations, fp32 sums, the SwiGLU product rounded to bf16; prompt chunks: activations rounded to FP4 per row (an E4M3 scale per 16 values, an FP32 scale per row) on the FP4 block-scaled tensor cores, the SwiGLU product rounded to BF16, then to FP4 |
| Attention | fp16 caches | keys normed and rotated in fp32, then rounded to fp16; values rounded to fp16 as projected. fp16 tensor cores with fp32 scores, softmax and sums; decode: the query as two fp16 terms (fp32-precise scores), probabilities fp16; prompt chunks: queries and probabilities fp16 |
| Norms, residual | F32 | fp32 |

Prompt chunks round differently from decoded rows; a read of up to 16 tokens runs as decode windows and rounds as decoded
rows. Embedding rows from outside the engine are read as prompt chunks.

## Against the reference

Not measured. Two things stand before a number:

- **A run on a card.** `minicpmo_kernels_parity` (the attention kernels against a reference in double) and
  `minicpmo_model_ref` (the whole model on a tiny pack against the checkpoint's maths in double, and far from the mistakes
  that still give plausible text: values normed, the scale missing or applied twice, another rotary layout or base, no
  final norm, the embedding as the head) are compiled and have not run.
- **A BF16 reference.** The quality suite builds one with vLLM from a checkpoint it can load as a text model. The language
  model's tensors (`llm.*`) are a Qwen3 decoder; exported as a checkpoint of their own they give the reference this model's
  packs are scored against ([quality suite](quality-suite.md#build-a-reference)).
