"""A minicpmo pack (OpenBMB's MiniCPM-o 4.5: a Qwen3 decoder with a vision tower and resampler, an audio encoder and a
speech decoder beside it) straight from the official BF16 checkpoint, for tools/convert/convert.py.

  gguf                the language model (`llm.*`) in llama.cpp-style names, the ones a gemma4 pack gives its text
                        tensors: the attention and MLP projections F8_E4M3 (type 44) with one FP32 scale per matrix
                        (amax / 448, `<name>.scale`); with --mlp-nvfp4 the MLP's three projections NVFP4_PLANES (type
                        45: per matrix the tensor scale amax / (6 x 448), per 16 values the UE4M3 scale of least
                        squared error, the scales in 128-row tiles) with the tensor scale as `<name>.scale`; the token
                        embedding BF16 as stored; the output head (`llm.lm_head.weight`, a tensor of its own: this model
                        does not tie it to the embedding) F8_E4M3 rows with an FP32 scale per row (`output.scale`); the
                        norms F32 (exact), the query and key norms as stored (nothing is folded into them)
  omni/vision         every `vpm.*` and `resampler.*` tensor as one safetensors file image (the 8-byte header length,
                        the JSON header, the tensors' bytes): names, dtypes, shapes and bytes as the checkpoint has them
  omni/audio          every `apm.*` and `audio_projection_layer.*` tensor, likewise
  omni/tts            every `tts.*` tensor, likewise (the waveform stage, assets/token2wav, is not packed)
                        --llm-only leaves the three out
  tokenizer/*, meta   the vocabulary and merges for the engine's BPE with the `qwen2` pre-tokenizer, the chat template,
                        the geometry and the token ids of the image placeholder and the duplex protocol, from
                        config.json and the tokenizer files; `meta.omni` counts what each omni section holds

Every tensor's dtype and shape are read from the shards' headers and held against config.json and
model.safetensors.index.json before anything is written. Everything is streamed. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import struct
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import checkpoint_gemma4 as G
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "minicpmo"
MODEL = "llm.model."
HEAD = "llm.lm_head.weight"
# omni section -> the checkpoint prefixes whose tensors it holds
OMNI = {"vision": ("vpm.", "resampler."), "audio": ("apm.", "audio_projection_layer."), "tts": ("tts.",)}
# gguf_kv key after `minicpmo.duplex.` -> the token whose id it is
DUPLEX = {"unit_start_token_id": "<unit>", "unit_end_token_id": "</unit>", "listen_token_id": "<|listen|>",
          "speak_token_id": "<|speak|>", "chunk_eos_token_id": "<|chunk_eos|>", "turn_eos_token_id": "<|turn_eos|>",
          "chunk_tts_eos_token_id": "<|chunk_tts_eos|>", "tts_bos_token_id": "<|tts_bos|>",
          "tts_eos_token_id": "<|tts_eos|>"}
TTS_PAD = "<|tts_pad|>"
# gguf_kv key after `minicpmo.vision.` -> the token whose id it is: what stands around a picture's rows in the prompt
# (processing_minicpmo.py), and the line feed between two rows of slices as the byte alphabet spells it
VISION = {"image_start_token_id": "<image>", "image_end_token_id": "</image>", "slice_start_token_id": "<slice>",
          "slice_end_token_id": "</slice>", "newline_token_id": "\u010a"}
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4, "U32": 4, "F32": 4,
               "I64": 8, "U64": 8, "F64": 8}
STORED_CHUNK = 64 << 20       # bytes of a tensor copied as stored at once
LFS = b"version https://git-lfs"


# ------------------------------------------------------------------ the checkpoint
def _whole_file(p: pathlib.Path) -> None:
    """A file git-lfs left as a pointer has nothing to convert."""
    with p.open("rb") as f:
        if f.read(len(LFS)) == LFS:
            raise S.ConvertError(f"{p.name} is a git-lfs pointer, not the file: download the checkpoint's files")


def open_checkpoint(d) -> C.Checkpoint:
    """The checkpoint's shards, each tensor where model.safetensors.index.json says it is."""
    d = pathlib.Path(d)
    for p in sorted(d.glob("*.safetensors")):
        _whole_file(p)
    index = d / "model.safetensors.index.json"
    single = not index.is_file() and (d / "model.safetensors").is_file()
    ck = C.Checkpoint(d, single=single)
    if single:
        return ck
    if not index.is_file():
        raise S.ConvertError(f"{index} not found: it says which shard holds each tensor")
    idx = json.loads(index.read_text(encoding="utf-8"))
    where = idx.get("weight_map", {})
    absent = sorted(set(where.values()) - {p.name for p in ck.shards})
    if absent:
        raise S.ConvertError(f"{index.name} names {', '.join(absent[:4])}, which {d} does not hold")
    wrong = [k for k, f in where.items() if k not in ck.t or ck.t[k][0].name != f]
    if wrong:
        raise S.ConvertError(f"{index.name}: {where[wrong[0]]} does not hold {wrong[0]}"
                             + (f" (and {len(wrong) - 1} more)" if len(wrong) > 1 else ""))
    extra = [k for k in ck.order if k not in where]
    if extra:
        raise S.ConvertError(f"{index.name} does not list {', '.join(extra[:4])}")
    total = idx.get("metadata", {}).get("total_size")
    have = sum(ck.t[k][4] for k in ck.order)
    if total is not None and int(total) != have:
        raise S.ConvertError(f"{index.name}: total_size {total}, the shards hold {have} bytes of tensors")
    return ck


# ------------------------------------------------------------------ the language model
class Plan(G.Plan):
    """The pack's `gguf` tensors. The rounding, the scales and the streamed codes are checkpoint_gemma4's."""

    def __init__(self, ck: C.Checkpoint, mlp_nvfp4: bool = False):
        c = ck.config
        self.ck, self.dr, self.mlp_nvfp4 = ck, None, mlp_nvfp4
        if c.get("model_type") != ARCH:
            raise S.ConvertError(f"config.json: model_type {c.get('model_type')}, expected {ARCH}")
        for k, want in (("attention_bias", False), ("tie_word_embeddings", False), ("hidden_act", "silu"),
                        ("rope_scaling", None), ("use_sliding_window", False)):
            if c.get(k, want) != want:
                raise S.ConvertError(f"config.json: {k} = {c.get(k)!r}; the engine runs {want!r}")
        try:
            self.n_layers = int(c["num_hidden_layers"])
            self.h = h = int(c["hidden_size"])
            self.n_vocab = int(c["vocab_size"])
            self.ff = ff = int(c["intermediate_size"])
            nq, nkv = int(c["num_attention_heads"]), int(c["num_key_value_heads"])
            self.hd = hd = int(c.get("head_dim") or h // nq)
        except (KeyError, TypeError, ValueError) as e:
            raise S.ConvertError(f"config.json: no usable {e}") from None
        if h % G.PAD or ff % G.PAD:
            raise S.ConvertError(f"config.json: hidden_size {h} and intermediate_size {ff} must be multiples of {G.PAD}")
        if nkv < 1 or nq % nkv:
            raise S.ConvertError(f"config.json: {nq} attention heads do not share {nkv} key heads evenly")
        if mlp_nvfp4 and (h % G.FP4_K or ff % G.FP4_K):
            raise S.ConvertError(f"--mlp-nvfp4: hidden_size {h} and intermediate_size {ff} must be multiples of {G.FP4_K}")
        self.tensors: dict[str, G.Tensor] = {}
        self._f32("token_embd.weight", MODEL + "embed_tokens.weight", [h, self.n_vocab], form="BF16")
        self._f8("output.weight", HEAD, [h, self.n_vocab], per_row=True)
        self._f32("output_norm.weight", MODEL + "norm.weight", [h])
        mlp = self._fp4 if mlp_nvfp4 else self._f8
        for l in range(self.n_layers):
            L, b = f"{MODEL}layers.{l}.", f"blk.{l}."
            self._f32(b + "attn_norm.weight", L + "input_layernorm.weight", [h])
            self._f8(b + "attn_q.weight", L + "self_attn.q_proj.weight", [h, nq * hd])
            self._f8(b + "attn_k.weight", L + "self_attn.k_proj.weight", [h, nkv * hd])
            self._f8(b + "attn_v.weight", L + "self_attn.v_proj.weight", [h, nkv * hd])
            self._f8(b + "attn_output.weight", L + "self_attn.o_proj.weight", [nq * hd, h])
            self._f32(b + "attn_q_norm.weight", L + "self_attn.q_norm.weight", [hd])
            self._f32(b + "attn_k_norm.weight", L + "self_attn.k_norm.weight", [hd])
            self._f32(b + "ffn_norm.weight", L + "post_attention_layernorm.weight", [h])
            mlp(b + "ffn_gate.weight", L + "mlp.gate_proj.weight", [h, ff])
            mlp(b + "ffn_up.weight", L + "mlp.up_proj.weight", [h, ff])
            mlp(b + "ffn_down.weight", L + "mlp.down_proj.weight", [ff, h])
        used = {t.src for t in self.tensors.values()}
        homes = tuple(p for ps in OMNI.values() for p in ps)
        left = [k for k in ck.t if k not in used and not k.startswith(homes)]
        if left:
            raise S.ConvertError("checkpoint tensors with no pack counterpart: " + ", ".join(left[:8]))

    def _src(self, ck, src, ne, dtypes=("BF16",)):
        """A language-model tensor's shape, which must be the one config.json gives it (`ne`, innermost first), BF16."""
        if src not in ck.t:
            raise S.ConvertError(f"the checkpoint has no {src}")
        _, _, dt, shape, n = ck.t[src]
        want = list(reversed(ne))
        if dt != "BF16" or shape != want or n != 2 * int(np.prod(want)):
            raise S.ConvertError(f"{src} is {dt} {shape} in {n} bytes; config.json gives BF16 {want}")
        return shape

    def stored(self, name):
        """A BF16 tensor's bytes as the checkpoint stores them, a block at a time."""
        p, off, _, _, left = self.ck.t[self.tensors[name].src]
        with open(p, "rb") as f:
            f.seek(off)
            while left:
                b = f.read(min(STORED_CHUNK, left))
                if not b:
                    raise S.ConvertError(f"{p.name}: short read in {name}")
                u = np.frombuffer(b, "<u2")
                if np.count_nonzero((u & 0x7F80) == 0x7F80):
                    raise S.ConvertError(f"{name} has a non-finite value")
                left -= len(b)
                yield b

    def parts(self, pool) -> list[Stream]:
        """Each tensor as a part of the `gguf` section, made when the writer reaches it: nothing is held but a block."""
        def later(name):
            yield self.float_bytes(name)

        out = []
        for n, t in self.tensors.items():
            if t.form in ("F8_E4M3", "NVFP4_PLANES"):
                out.append(Stream(t.expected_bytes(), self.chunks(n, pool)))
            else:
                out.append(Stream(t.expected_bytes(), self.stored(n) if t.form == "BF16" else later(n)))
        return out


# ------------------------------------------------------------------ the other modules
class Omni:
    """One `omni/<name>` section: the tensors under `prefixes`, in the checkpoint's order, as a safetensors file image."""

    def __init__(self, ck: C.Checkpoint, name: str, prefixes: tuple):
        self.section = "omni/" + name
        self.names = [k for k in ck.order if k.startswith(prefixes)]
        if not self.names:
            raise S.ConvertError(f"the checkpoint has no {' or '.join(p + '*' for p in prefixes)} tensors for "
                                 f"{self.section} (--llm-only packs the language model alone)")
        head, at, self.src = {"__metadata__": {"format": "pt"}}, 0, []
        for k in self.names:
            p, off, dt, shape, n = ck.t[k]
            if dt not in DTYPE_BYTES or n != DTYPE_BYTES[dt] * int(np.prod(shape)):
                raise S.ConvertError(f"{k} is {dt} {shape} in {n} bytes")
            head[k] = {"dtype": dt, "shape": shape, "data_offsets": [at, at + n]}
            self.src.append((str(p), off, n))
            at += n
        hb = json.dumps(head, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        hb += b" " * (-len(hb) % 8)       # the tensors start at a multiple of 8, as the library writes them
        self.header = struct.pack("<Q", len(hb)) + hb
        self.bytes = len(self.header) + at

    def record(self) -> dict:
        return {"tensors": len(self.names), "bytes": self.bytes}


# ------------------------------------------------------------------ tokenizer and metadata
def tokenizer_kv(ck) -> dict:
    """The checkpoint's byte-level BPE as GGUF metadata for the `qwen2` tokenizer: tokenizer.json must be what that
    tokenizer runs (the one split, then bytes; plain merges by rank). Its NFC normalizer is not run: the engine splits
    the text as it arrives, so composed text gets the checkpoint's ids and decomposed text does not."""
    import tokenizer as T
    path = ck.dir / "tokenizer.json"
    for p in (path, ck.dir / "tokenizer_config.json"):
        if not p.is_file():
            raise S.ConvertError(f"{p} not found")
    _whole_file(path)
    tj = json.loads(path.read_text(encoding="utf-8"))
    if (tj.get("normalizer") or {"type": "NFC"}).get("type") != "NFC":
        raise S.ConvertError("tokenizer.json: a normalizer other than NFC, which changes text the engine leaves as it is")
    model = tj.get("model", {})
    odd = [k for k in ("ignore_merges", "byte_fallback", "dropout", "continuing_subword_prefix", "end_of_word_suffix")
           if model.get(k)]
    if odd:
        raise S.ConvertError(f"tokenizer.json: a BPE model with {', '.join(odd)}")
    steps = (tj.get("pre_tokenizer") or {}).get("pretokenizers", [])
    kinds = [p.get("type") for p in steps]
    if kinds != ["Split", "ByteLevel"] or steps[0].get("behavior") != "Isolated" or steps[0].get("invert") \
            or steps[1].get("add_prefix_space") or steps[1].get("use_regex"):
        raise S.ConvertError("tokenizer.json: the pre-tokenizer is not the qwen2 split, isolated, then plain bytes")
    return C.tokenizer_kv(ck, pre_name="qwen2", split=T.QWEN2_PATTERN)


def forbidden_tokens(tcfg: dict, ids: dict) -> str:
    """The tokens the duplex session never draws, as MiniCPMODuplex gathers them: <|tts_pad|> and the tokenizer
    config's bad_token_ids. Written as ascending ranges, "first-last" or one id, a space between: the engine's meta
    reader keeps a string whole and an array's first items only."""
    if TTS_PAD not in ids:
        raise S.ConvertError(f"the vocabulary has no {TTS_PAD} ({ARCH}.duplex.forbidden_tokens)")
    bad = tcfg.get("bad_token_ids") or []
    if not isinstance(bad, list) or not all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < len(ids) for t in bad):
        raise S.ConvertError("tokenizer_config.json: bad_token_ids is not a list of token ids")
    out, run = [], None
    for t in sorted({ids[TTS_PAD], *bad}):
        if run and t == run[1] + 1:
            run[1] = t
        else:
            run = [t, t]
            out.append(run)
    return " ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def model_kv(ck, name: str | None) -> dict:
    """The GGUF metadata the engine reads: the geometry from config.json, the token ids from the tokenizer files."""
    c, d, A = ck.config, ck.dir, ARCH + "."
    for k in ("num_hidden_layers", "max_position_embeddings", "hidden_size", "vocab_size", "intermediate_size",
              "num_attention_heads", "num_key_value_heads", "rms_norm_eps", "rope_theta"):
        if c.get(k) is None:
            raise S.ConvertError(f"config.json: no {k}")
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    tok = tokenizer_kv(ck)
    ids = {t: i for i, t in enumerate(tok["tokenizer.ggml.tokens"])}
    tcfg = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))
    unk = tcfg.get("unk_token")
    unk = unk.get("content") if isinstance(unk, dict) else unk
    if unk not in ids:
        raise S.ConvertError(f"tokenizer_config.json: unk_token {unk!r} (the placeholder of image and audio rows) is not "
                             "in the vocabulary")
    kv = {"general.architecture": ARCH, "general.type": "model"}
    if "top_k" in gen:
        kv["general.sampling.top_k"] = int(gen["top_k"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if name:
        kv["general.name"] = name
    if "license" in card:
        kv["general.license"] = card["license"]
    nq = int(c["num_attention_heads"])
    kv.update({
        A + "block_count": int(c["num_hidden_layers"]),
        A + "context_length": int(c["max_position_embeddings"]),
        A + "embedding_length": int(c["hidden_size"]),
        A + "vocab_size": int(c["vocab_size"]),
        A + "feed_forward_length": int(c["intermediate_size"]),
        A + "attention.head_count": nq,
        A + "attention.head_count_kv": int(c["num_key_value_heads"]),
        A + "attention.key_length": int(c.get("head_dim") or int(c["hidden_size"]) // nq),
        A + "attention.layer_norm_rms_epsilon": C.f32(c["rms_norm_eps"]),
        A + "rope.freq_base": C.f32(c["rope_theta"]),
        A + "image_token_id": ids[unk],
    })
    for key, text in DUPLEX.items():
        if text not in ids:
            raise S.ConvertError(f"the vocabulary has no {text} ({A}duplex.{key})")
        kv[A + "duplex." + key] = ids[text]
    for key, text in VISION.items():
        if text not in ids:
            raise S.ConvertError(f"the vocabulary has no {text!r} ({A}vision.{key})")
        kv[A + "vision." + key] = ids[text]
    kv[A + "duplex.forbidden_tokens"] = forbidden_tokens(tcfg, ids)
    kv.update({"general.file_type": 40, "general.quantization_version": 2})
    kv.update(tok)
    return kv


# ------------------------------------------------------------------ the pack
def build(a, Job, fingerprint, die) -> None:
    import tokenizer as T
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = open_checkpoint(a.checkpoint)
        plan = Plan(ck, a.mlp_nvfp4)
        omni = [] if a.llm_only else [Omni(ck, n, p) for n, p in OMNI.items()]
        name = a.name or "MiniCPM-o" + (f"-{ck.config['version']}" if ck.config.get("version") else "")
        kv = model_kv(ck, name)
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            T.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            offs = w.add_parts("gguf", plan.parts(pool), TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            for o in omni:
                t = time.time()
                w.add_parts(o.section, [o.header, *o.src], 1)
                if w.entries[-1][2] != o.bytes:
                    raise S.ConvertError(f"{o.section}: wrote {w.entries[-1][2]} bytes, its header covers {o.bytes}")
                job._report(o.section, o.bytes, time.time() - t)
            tens = {n: {"type": t_.form, "type_id": t_.type_id, "shape": [int(x) for x in t_.ne],
                        "bytes": t_.expected_bytes(), "offset": off} for (n, t_), off in zip(plan.tensors.items(), offs)}
            lic = kv.get("general.license", "")
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": G.LICENSE.get(lic, lic)},
                "hf_config": ck.config,
                "omni": {o.section.split("/")[1]: o.record() for o in omni},
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "projections": "F8_E4M3 to nearest (ties to even) with one FP32 scale per matrix, amax / 448",
                    **({"mlp": "NVFP4_PLANES rounded once from BF16: per matrix amax / (6 x 448), per 16 values the UE4M3 "
                               "scale of least squared error among half to four times amax / 6, E2M1 to nearest"}
                       if plan.mlp_nvfp4 else {}),
                    "head": "llm.lm_head.weight as F8_E4M3 rows with an FP32 scale per row, amax / 448",
                    "norms": "F32 of the BF16 values; attn_q_norm and attn_k_norm as stored, nothing folded in",
                    "omni": "safetensors images of the checkpoint's other tensors, bytes as stored"},
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
