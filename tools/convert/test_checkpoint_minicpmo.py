"""Tests for checkpoint_minicpmo.py (convert.py --checkpoint DIR on a minicpmo checkpoint) on a tiny synthetic MiniCPM-o
checkpoint: the real tensor names in two BF16 shards with their index, a two-layer language model whose head is not
its embedding, a few tensors of each other module, and a tokenizer.json of the real one's structure. The pack is
built three times (FP8, --mlp-nvfp4, --llm-only) and read back with tools/model_file.py.

    python3 tools/convert/test_checkpoint_minicpmo.py
    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_minicpmo.py'
    BASALT_MINICPMO_DIR=<checkpoint dir> ...    # also the real config.json and tokenizer files (no weights needed)"""
import json
import multiprocessing
import os
import struct
import subprocess
import sys
import tempfile
import types
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_gemma4 as G  # noqa: E402
import checkpoint_minicpmo as M  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex, ue4m3, write_safetensors  # noqa: E402

H, FF, LAYERS = 256, 512, 2            # NVFP4 planes take K in 256s and rows in 128s
NQ, NKV, HD = 4, 2, 64
QWEN2_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+"
               r"|\s+(?!\S)|\s+")
TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
BYTE_LEVEL = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}


def byte_alphabet():
    """GPT-2's spelling of each byte (tools/tokenizer.py's, written out again so the fixture does not lean on it)."""
    plain = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    rest = [b for b in range(256) if b not in plain]
    return {**{b: chr(b) for b in plain}, **{b: chr(256 + i) for i, b in enumerate(rest)}}


SPELL = byte_alphabet()
spell = lambda text: "".join(SPELL[b] for b in text.encode("utf-8"))  # noqa: E731
# the merges, in rank order, and the vocabulary they build after the 256 bytes; <unk> ends the base vocabulary
MERGES = [("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o"), (spell(" "), "w"), ("o", "r"), (spell(" w"), "or"),
          ("l", "d"), (spell(" wor"), "ld"), (spell("\u00e9")[0], spell("\u00e9")[1])]
BASE = [SPELL[b] for b in range(256)] + [a + b for a, b in MERGES] + ["<unk>"]
ADDED = [("<unk>", True), ("<|endoftext|>", True), ("<|im_start|>", True), ("<|im_end|>", True), ("<think>", False),
         ("</think>", False), ("<image>", True), ("</image>", True), ("<unit>", True), ("</unit>", True),
         ("<|listen|>", True), ("<|speak|>", True), ("<|chunk_eos|>", True), ("<|turn_eos|>", True),
         ("<|chunk_tts_eos|>", True), ("<|tts_bos|>", True), ("<|tts_eos|>", True), ("<slice>", True), ("</slice>", True),
         ("<|tts_pad|>", True)]
TOKENS = BASE + [t for t, _ in ADDED[1:]]
VOCAB = len(TOKENS)                    # 286: like the real 151748, not a multiple of 128
BAD = [7, 8, 94, 95, 96, 200]          # the tokenizer config's bad_token_ids
ID = {t: i for i, t in enumerate(TOKENS)}

CONFIG = {
    "architectures": ["MiniCPMO"], "version": "4.5", "model_type": "minicpmo", "attention_bias": False,
    "bos_token_id": ID["<|endoftext|>"], "eos_token_id": ID["<|im_end|>"], "head_dim": HD, "hidden_act": "silu",
    "hidden_size": H, "intermediate_size": FF, "max_position_embeddings": 40960, "num_attention_heads": NQ,
    "num_hidden_layers": LAYERS, "num_key_value_heads": NKV, "rms_norm_eps": 1e-06, "rope_scaling": None,
    "rope_theta": 1000000, "sliding_window": None, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
    "use_sliding_window": False, "vocab_size": VOCAB, "query_num": 4,
    "vision_config": {"model_type": "siglip_vision_model", "hidden_size": 8, "num_hidden_layers": 1},
    "audio_config": {"model_type": "whisper", "d_model": 8, "encoder_layers": 1},
    "tts_config": {"model_type": "minicpmtts", "hidden_size": 8, "num_hidden_layers": 1},
}


def e4m3(c: int) -> float:
    e, m = (c >> 3) & 15, c & 7
    return (-1 if c & 0x80 else 1) * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


E4M3 = np.array([e4m3(c) for c in range(256)], np.float64)
E4M3_FINITE = np.sort(np.array([e4m3(c) for c in range(256) if c & 0x7F != 0x7F], np.float64))
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float64)
UE4M3 = np.array([ue4m3(c) for c in range(127)], np.float64)      # the scale codes, ascending


def to_nearest(table: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The distance from each y to the value of `table` (sorted) nearest to it."""
    i = np.searchsorted(table, y).clip(1, len(table) - 1)
    return np.minimum(np.abs(y - table[i - 1]), np.abs(y - table[i]))


def llm_shapes() -> dict:
    out = {"llm.model.embed_tokens.weight": (VOCAB, H)}
    for l in range(LAYERS):
        L = f"llm.model.layers.{l}."
        out.update({
            L + "input_layernorm.weight": (H,), L + "self_attn.q_proj.weight": (NQ * HD, H),
            L + "self_attn.k_proj.weight": (NKV * HD, H), L + "self_attn.v_proj.weight": (NKV * HD, H),
            L + "self_attn.o_proj.weight": (H, NQ * HD), L + "self_attn.q_norm.weight": (HD,),
            L + "self_attn.k_norm.weight": (HD,), L + "post_attention_layernorm.weight": (H,),
            L + "mlp.gate_proj.weight": (FF, H), L + "mlp.up_proj.weight": (FF, H), L + "mlp.down_proj.weight": (H, FF)})
    out.update({"llm.model.norm.weight": (H,), "llm.lm_head.weight": (VOCAB, H)})
    return out


# a few tensors of each other module, under the checkpoint's own names (ranks 1 to 4, with and without biases)
OMNI_SHAPES = {
    "vpm.embeddings.patch_embedding.weight": (8, 3, 14, 14), "vpm.embeddings.patch_embedding.bias": (8,),
    "vpm.embeddings.position_embedding.weight": (16, 8), "vpm.encoder.layers.0.layer_norm1.weight": (8,),
    "vpm.encoder.layers.0.self_attn.q_proj.weight": (8, 8), "vpm.encoder.layers.0.self_attn.q_proj.bias": (8,),
    "vpm.encoder.layers.0.mlp.fc1.weight": (12, 8), "vpm.post_layernorm.weight": (8,),
    "resampler.query": (4, 16), "resampler.proj": (16, 16), "resampler.kv_proj.weight": (16, 8),
    "resampler.attn.in_proj_weight": (48, 16), "resampler.attn.in_proj_bias": (48,), "resampler.ln_q.weight": (16,),
    "apm.conv1.weight": (8, 4, 3), "apm.conv1.bias": (8,), "apm.embed_positions.weight": (10, 8),
    "apm.layers.0.self_attn.k_proj.weight": (8, 8), "apm.layers.0.fc1.weight": (16, 8), "apm.layer_norm.bias": (8,),
    "audio_projection_layer.linear1.weight": (16, 8), "audio_projection_layer.linear1.bias": (16,),
    "tts.emb_text.weight": (20, 8), "tts.emb_code.0.weight": (12, 8),
    "tts.head_code.0.parametrizations.weight.original0": (12, 1),
    "tts.head_code.0.parametrizations.weight.original1": (12, 8), "tts.model.layers.0.self_attn.q_proj.weight": (8, 8),
    "tts.model.norm.weight": (8,), "tts.projector_semantic.linear1.bias": (8,),
}
F32_SOURCE = "apm.embed_positions.weight"     # one tensor that is not BF16: an omni section keeps a dtype as it is


class Fixture:
    """Writes the checkpoint and keeps what it holds: `v` the BF16 values, `raw` every tensor's (dtype, shape, bytes)."""

    def __init__(self, d: Path, config: dict | None = None, shapes: dict | None = None, edit=None):
        rng = np.random.default_rng(11)
        self.v, self.raw = {}, {}
        for name, shape in {**llm_shapes(), **OMNI_SHAPES, **(shapes or {})}.items():
            if name == F32_SOURCE:
                x = rng.standard_normal(shape).astype("<f4")
                self.raw[name] = ("F32", shape, x.tobytes())
                continue
            # a spread of magnitudes with exact zeros: the scales have work to do and the subnormal codes appear
            x = rng.standard_normal(shape) * np.exp(rng.uniform(-6, 1, shape)) * (rng.random(shape) > 0.02)
            u = (x.astype(np.float32).view(np.uint32) + 0x8000) & 0xFFFF0000
            self.v[name] = u.view(np.float32)
            self.raw[name] = ("BF16", shape, (u >> 16).astype("<u2").tobytes())
        if edit:
            edit(self.raw)
        # as the real shards: the audio tensors and the first of the language model, then everything else
        first = lambda k: k.startswith(("apm.", "audio_projection_layer.", "llm.model.embed", "llm.model.layers.0."))  # noqa: E731
        self.files = {"model-00001-of-00002.safetensors": {k: t for k, t in self.raw.items() if first(k)},
                      "model-00002-of-00002.safetensors": {k: t for k, t in self.raw.items() if not first(k)}}
        for f, tens in self.files.items():
            write_safetensors(d / f, tens)
        (d / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": sum(len(t[2]) for t in self.raw.values())},
            "weight_map": {k: f for f, tens in self.files.items() for k in tens}}))
        self.config = dict(CONFIG, **(config or {}))
        (d / "config.json").write_text(json.dumps(self.config))
        (d / "generation_config.json").write_text(json.dumps({"do_sample": True, "temperature": 0.6, "top_k": 20, "top_p": 0.95}))
        (d / "README.md").write_text("---\nlicense: apache-2.0\npipeline_tag: any-to-any\n---\n# card\n")
        self.tokenizer = {
            "version": "1.0", "truncation": None, "padding": None,
            "added_tokens": [{"id": ID[t], "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                              "normalized": False, "special": sp} for t, sp in ADDED],
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": QWEN2_SPLIT}, "behavior": "Isolated", "invert": False}, BYTE_LEVEL]},
            "post_processor": BYTE_LEVEL, "decoder": BYTE_LEVEL,
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                      "vocab": {t: i for i, t in enumerate(BASE)}, "merges": [list(m) for m in MERGES]}}
        (d / "tokenizer.json").write_text(json.dumps(self.tokenizer), encoding="utf-8")
        (d / "tokenizer_config.json").write_text(json.dumps(
            {"add_bos_token": False, "bos_token": "<|im_start|>", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
             "unk_token": "<unk>", "tokenizer_class": "MiniCPMOTokenizerFast", "chat_template": TEMPLATE,
             "bad_token_ids": BAD}))


class Pack:
    """A converted pack: its sections, meta, and the `gguf` section's tensors by name."""

    def __init__(self, path: Path):
        self.mf = ModelFile(str(path))
        self.names = self.mf.names()
        self.meta = json.loads(self.mf.read("meta"))
        self.gguf = self.mf.read("gguf")
        self.t = self.meta["tensors"]

    def raw(self, name: str) -> bytes:
        t = self.t[name]
        return self.gguf[t["offset"]:t["offset"] + t["bytes"]]

    def f32(self, name: str) -> np.ndarray:
        return np.frombuffer(self.raw(name), "<f4").reshape(list(reversed(self.t[name]["shape"])))

    def codes(self, name: str) -> np.ndarray:
        return np.frombuffer(self.raw(name), np.uint8).reshape(list(reversed(self.t[name]["shape"])))


def convert(ck: Path, out: Path, *flags) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ck), "--out", str(out),
                           "--workers", "2", *flags], capture_output=True, text=True)


def read_image(blob: bytes) -> dict:
    """A safetensors file image -> name -> (dtype, shape, bytes); the tensors must tile the data with no gap."""
    n = struct.unpack("<Q", blob[:8])[0]
    head = json.loads(blob[8:8 + n])
    head.pop("__metadata__", None)
    out, at = {}, 0
    for k, v in sorted(head.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        a, b = v["data_offsets"]
        assert a == at and b >= a, f"{k}: a gap or an overlap at {a}"
        out[k] = (v["dtype"], tuple(v["shape"]), blob[8 + n + a:8 + n + b])
        at = b
    assert 8 + n + at == len(blob), "bytes after the last tensor"
    return out


@needs_regex
class MiniCpmoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        (t / "ck").mkdir()
        cls.fx = Fixture(t / "ck")
        cls.packs, cls.logs = {}, {}
        for key, flags in (("fp8", ()), ("fp4", ("--mlp-nvfp4",)), ("llm", ("--llm-only",))):
            r = convert(t / "ck", t / f"{key}.basalt", *flags)
            if r.returncode:
                raise RuntimeError(r.stdout + r.stderr)
            cls.packs[key], cls.logs[key] = Pack(t / f"{key}.basalt"), r.stdout

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.fx, self.p = type(self).fx, type(self).packs["fp8"]

    def src(self, pack_name: str) -> np.ndarray:
        """The checkpoint values a pack tensor was made from."""
        if pack_name.startswith("blk."):
            _, l, leaf = pack_name.split(".", 2)
            leaf = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q": "self_attn.q_proj",
                    "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
                    "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "ffn_gate": "mlp.gate_proj",
                    "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}[leaf.rsplit(".", 1)[0]]
            return self.fx.v[f"llm.model.layers.{l}.{leaf}.weight"]
        return self.fx.v[{"token_embd.weight": "llm.model.embed_tokens.weight", "output.weight": "llm.lm_head.weight",
                          "output_norm.weight": "llm.model.norm.weight"}[pack_name]]

    # ---- sections and metadata
    def test_sections(self):
        tok = ["tokenizer/chat_template.jinja", "tokenizer/merges.txt", "tokenizer/token_type.json",
               "tokenizer/tokenizer.json", "tokenizer/vocab.json"]
        omni = ["omni/vision", "omni/audio", "omni/tts"]
        for key in ("fp8", "fp4"):
            self.assertEqual(self.packs[key].names, tok + ["gguf"] + omni + ["meta"])
        self.assertEqual(self.packs["llm"].names, tok + ["gguf", "meta"])
        for p in self.packs.values():
            for n in p.names:
                self.assertTrue(p.mf.verify(n), n)
        self.assertIn("writing sections:", self.logs["fp8"])
        for n in ["gguf"] + omni:
            self.assertIn(f"  {n} ", self.logs["fp8"])          # one progress line per section
        self.assertRegex(self.logs["fp8"], r"done: 10 sections, ")

    def test_meta(self):
        m = self.p.meta
        self.assertEqual((m["format"], m["version"], m["arch"], m["name"]), ("basalt", 2, "minicpmo", "MiniCPM-o-4.5"))
        self.assertEqual(m["license"], {"name": "Apache License 2.0"})
        self.assertEqual(m["hf_config"], self.fx.config)
        self.assertEqual([s["path"] for s in m["sources"]], sorted(self.fx.files))
        self.assertNotIn("mlp", m["checkpoint"])
        self.assertIn("NVFP4_PLANES", self.packs["fp4"].meta["checkpoint"]["mlp"])

    def test_gguf_kv_is_the_contracts(self):
        kv = self.p.meta["gguf_kv"]
        want = {
            "general.architecture": "minicpmo", "minicpmo.block_count": LAYERS, "minicpmo.embedding_length": H,
            "minicpmo.feed_forward_length": FF, "minicpmo.attention.head_count": NQ,
            "minicpmo.attention.head_count_kv": NKV, "minicpmo.attention.key_length": HD,
            "minicpmo.attention.layer_norm_rms_epsilon": float(np.float32(1e-6)), "minicpmo.rope.freq_base": 1000000.0,
            "minicpmo.context_length": 40960, "minicpmo.image_token_id": ID["<unk>"],
            "minicpmo.duplex.unit_start_token_id": ID["<unit>"], "minicpmo.duplex.unit_end_token_id": ID["</unit>"],
            "minicpmo.duplex.listen_token_id": ID["<|listen|>"], "minicpmo.duplex.speak_token_id": ID["<|speak|>"],
            "minicpmo.duplex.chunk_eos_token_id": ID["<|chunk_eos|>"],
            "minicpmo.duplex.turn_eos_token_id": ID["<|turn_eos|>"],
            "minicpmo.duplex.chunk_tts_eos_token_id": ID["<|chunk_tts_eos|>"],
            "minicpmo.duplex.tts_bos_token_id": ID["<|tts_bos|>"], "minicpmo.duplex.tts_eos_token_id": ID["<|tts_eos|>"],
            "minicpmo.vision.image_start_token_id": ID["<image>"], "minicpmo.vision.image_end_token_id": ID["</image>"],
            "minicpmo.vision.slice_start_token_id": ID["<slice>"], "minicpmo.vision.slice_end_token_id": ID["</slice>"],
            "minicpmo.vision.newline_token_id": 10,       # the line feed's byte token
            "minicpmo.duplex.forbidden_tokens": f"7-8 94-96 200 {ID['<|tts_pad|>']}",      # ascending ranges
            "general.name": "MiniCPM-o-4.5", "general.license": "apache-2.0", "general.sampling.top_k": 20,
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.tokens": TOKENS,
            "tokenizer.ggml.merges": [f"{a} {b}" for a, b in MERGES], "tokenizer.ggml.eos_token_id": ID["<|im_end|>"],
            "tokenizer.ggml.padding_token_id": ID["<|endoftext|>"], "tokenizer.ggml.bos_token_id": ID["<|im_start|>"],
            "tokenizer.ggml.add_bos_token": False, "tokenizer.chat_template": TEMPLATE,
        }
        for k, v in want.items():
            self.assertEqual(kv.get(k), v, k)
            self.assertIs(type(kv[k]), type(v), k)             # a float stays a float, an id an int
        self.assertEqual({k for k in kv if k.startswith("minicpmo.")} - set(want), {"minicpmo.vocab_size"})
        types_ = kv["tokenizer.ggml.token_type"]
        self.assertEqual(len(types_), VOCAB)
        self.assertEqual({TOKENS[i]: t for i, t in enumerate(types_) if t != 1},
                         {t: (3 if sp else 4) for t, sp in ADDED})   # <think> is user-defined, the rest control

    # ---- the language model's tensors
    def expected(self, mlp: str) -> dict:
        want = {"token_embd.weight": ("BF16", 30, [H, VOCAB]), "output.weight": ("F8_E4M3", 44, [H, VOCAB]),
                "output.scale": ("F32", 0, [VOCAB]), "output_norm.weight": ("F32", 0, [H])}
        for l in range(LAYERS):
            b = f"blk.{l}."
            want.update({b + "attn_norm.weight": ("F32", 0, [H]), b + "ffn_norm.weight": ("F32", 0, [H]),
                         b + "attn_q_norm.weight": ("F32", 0, [HD]), b + "attn_k_norm.weight": ("F32", 0, [HD])})
            for n, shape in (("attn_q", [H, NQ * HD]), ("attn_k", [H, NKV * HD]), ("attn_v", [H, NKV * HD]),
                             ("attn_output", [NQ * HD, H])):
                want.update({f"{b}{n}.weight": ("F8_E4M3", 44, shape), f"{b}{n}.scale": ("F32", 0, [1])})
            for n, shape in (("ffn_gate", [H, FF]), ("ffn_up", [H, FF]), ("ffn_down", [FF, H])):
                want.update({f"{b}{n}.weight": (mlp, {"F8_E4M3": 44, "NVFP4_PLANES": 45}[mlp], shape),
                             f"{b}{n}.scale": ("F32", 0, [1])})
        return want

    def test_every_contract_tensor_and_no_other(self):
        for key, mlp in (("fp8", "F8_E4M3"), ("fp4", "NVFP4_PLANES"), ("llm", "F8_E4M3")):
            p, want = self.packs[key], self.expected(mlp)
            self.assertEqual(sorted(p.t), sorted(want))
            end = 0
            for n, (ty, tid, shape) in want.items():
                t, vals = p.t[n], int(np.prod(shape))
                self.assertEqual((t["type"], t["type_id"], t["shape"]), (ty, tid, shape), n)
                self.assertEqual(t["bytes"], {0: 4 * vals, 30: 2 * vals, 44: vals, 45: vals // 64 * 36}[tid], n)
                self.assertEqual(t["offset"] % 4096, 0, n)
            for t in sorted(p.t.values(), key=lambda t: t["offset"]):   # the tensors do not overlap
                self.assertGreaterEqual(t["offset"], end)
                end = t["offset"] + t["bytes"]
            self.assertEqual(end, len(p.gguf))
        self.assertEqual(self.packs["llm"].gguf, self.p.gguf)           # --llm-only changes no language-model byte

    def test_floats_are_exact_and_the_qk_norms_raw(self):
        self.assertEqual(self.p.raw("token_embd.weight"), self.fx.raw["llm.model.embed_tokens.weight"][2])
        for n, t in self.p.t.items():
            if t["type"] == "F32" and not n.endswith(".scale"):
                np.testing.assert_array_equal(self.p.f32(n), self.src(n), n)
        # the engine folds 1 / sqrt(head width) into its own copy: the pack's is the checkpoint's
        for l in range(LAYERS):
            for n in ("q", "k"):
                x = self.fx.v[f"llm.model.layers.{l}.self_attn.{n}_norm.weight"]
                np.testing.assert_array_equal(self.p.f32(f"blk.{l}.attn_{n}_norm.weight"), x)
                self.assertGreater(float(np.abs(x - x / np.sqrt(HD)).max()), 0.1)

    def check_f8(self, p: Pack, name: str, scale: np.ndarray):
        """E4M3 codes x `scale` (per matrix or per row): each code the E4M3 value nearest its value / scale, no NaN, no -0."""
        x, codes = self.src(name).astype(np.float64), p.codes(name)
        self.assertEqual(codes.shape, x.shape, name)
        self.assertFalse(((codes & 0x7F) == 0x7F).any() or (codes == 0x80).any(), name)
        y = x / scale.astype(np.float64)
        err = np.abs(E4M3[codes] - y)
        self.assertTrue((err <= to_nearest(E4M3_FINITE, y) * (1 + 1e-12)).all(), name)
        self.assertLessEqual(float(np.abs(y).max()), 448.0 * (1 + 1e-6), name)          # the largest value is the top code
        self.assertTrue((err <= np.maximum(np.abs(y) / 16, 2.0 ** -10) * (1 + 1e-12)).all(), name)   # half a step
        return E4M3[codes] * scale.astype(np.float64)

    def test_projections_decode_to_the_source(self):
        n_f8 = 0
        for n, t in self.p.t.items():
            if t["type_id"] != 44 or n == "output.weight":
                continue
            s = self.p.f32(n[:-len(".weight")] + ".scale")
            self.assertEqual(s.shape, (1,))
            self.assertEqual(s[0], np.float32(np.abs(self.src(n)).max()) / np.float32(448), n)
            self.check_f8(self.p, n, s)
            n_f8 += 1
        self.assertEqual(n_f8, 7 * LAYERS)

    def test_head_is_lm_head_not_the_embedding(self):
        head, emb = self.fx.v["llm.lm_head.weight"], self.fx.v["llm.model.embed_tokens.weight"]
        s = self.p.f32("output.scale")
        np.testing.assert_array_equal(s, np.abs(head).max(1).astype(np.float32) / np.float32(448))   # one per row
        self.assertFalse(np.array_equal(s, np.abs(emb).max(1).astype(np.float32) / np.float32(448)))
        got = self.check_f8(self.p, "output.weight", s[:, None])
        self.assertLess(float(np.abs(got - head).max()), 0.07 * float(np.abs(head).max()))
        self.assertGreater(float(np.abs(got - emb).max()), 0.5 * float(np.abs(emb).max()))

    def test_mlp_nvfp4_planes_decode_to_the_source(self):
        p = self.packs["fp4"]
        for n, t in p.t.items():
            if t["type_id"] == 44:                       # the attention and the head are the FP8 pack's, byte for byte
                self.assertEqual(p.raw(n), self.p.raw(n), n)
        for l in range(LAYERS):
            for leaf in ("ffn_gate", "ffn_up", "ffn_down"):
                n = f"blk.{l}.{leaf}.weight"
                x = self.src(n)
                rows, K = x.shape
                gs = p.f32(n[:-len(".weight")] + ".scale")
                self.assertEqual(gs[0], np.float32(np.abs(x).max()) / np.float32(6 * 448), n)
                blob = np.frombuffer(p.raw(n), np.uint8)
                packed, tiles = blob[:rows * K // 2].reshape(rows, K // 2), blob[rows * K // 2:]
                code = np.empty((rows, K), np.uint8)
                code[:, 0::2], code[:, 1::2] = packed & 15, packed >> 4
                r, g = np.meshgrid(np.arange(rows), np.arange(K // 16), indexing="ij")   # nvfp4_planes.hpp's tile index
                sc = tiles[((r // 128) * (K // 64) + g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4]
                self.assertFalse((sc > 126).any(), n)
                got, live = self.e2m1(code, UE4M3[sc] * float(gs[0]), x)
                # each code is the E2M1 value nearest its value / scale (the converter divides in float32)
                y = np.divide(x, live, out=np.zeros_like(got), where=live > 0)
                near = to_nearest(np.unique(E2M1), np.clip(y, -6, 6)) + np.maximum(np.abs(y) - 6, 0)
                self.assertTrue((np.abs(E2M1[code] - y) <= near + 1e-5 * (1 + np.abs(y)))[live > 0].all(), n)
                self.assertFalse((code == 8).any(), n)                                    # no -0
                # and each group's scale does no worse than rounding at the UE4M3 scale nearest amax / 6
                amax = np.abs(x).reshape(rows, K // 16, 16).max(-1) / (6 * float(gs[0]))
                plain = UE4M3[np.abs(UE4M3[None, None, :] - amax[..., None]).argmin(-1)] * float(gs[0])
                step = plain.repeat(16, axis=1)
                yp = np.divide(x, step, out=np.zeros_like(got), where=step > 0)
                ref = E2M1[np.abs(E2M1[None, None, :] - np.clip(yp, -6, 6)[..., None]).argmin(-1)] * step
                sse = lambda v: ((v - x) ** 2).reshape(rows, K // 16, 16).sum(-1)       # noqa: E731
                self.assertTrue((sse(got) <= sse(ref) * (1 + 1e-4) + 1e-12).all(), n)
                c, s = Q.fp4q_rows(x, np.float32(gs[0]))                                  # the shared rounding
                self.assertEqual(p.raw(n), c.tobytes() + Q.nvfp4_scale_tiles(s).tobytes(), n)

    @staticmethod
    def e2m1(code, group_scale, x):
        """E2M1 codes [rows, K] x their groups' scales [rows, K / 16] -> (values, each value's scale)."""
        step = np.asarray(group_scale, np.float64).repeat(16, axis=1)
        return E2M1[code] * step, step

    # ---- the other modules
    def test_omni_sections_are_safetensors_images_of_the_source(self):
        try:
            from safetensors import deserialize
        except ImportError:
            deserialize = None
        prefixes = {"vision": ("vpm.", "resampler."), "audio": ("apm.", "audio_projection_layer."), "tts": ("tts.",)}
        seen = set()
        for name, pre in prefixes.items():
            blob = self.p.mf.read("omni/" + name)
            got = read_image(blob)
            want = {k: v for k, v in self.fx.raw.items() if k.startswith(pre)}
            self.assertEqual(set(got), set(want))
            for k, (dt, shape, raw) in want.items():
                self.assertEqual(got[k], (dt, tuple(shape), raw), k)        # the name, dtype, shape and bytes as stored
            self.assertEqual(self.p.meta["omni"][name], {"tensors": len(want), "bytes": len(blob)})
            self.assertEqual(blob, self.packs["fp4"].mf.read("omni/" + name))
            self.assertEqual((8 + struct.unpack("<Q", blob[:8])[0]) % 8, 0)
            if deserialize is not None:                                     # the library reads the image too
                lib = {k: (v["dtype"], tuple(v["shape"]), bytes(v["data"])) for k, v in deserialize(blob)}
                self.assertEqual(lib, got)
            seen |= set(got)
        self.assertEqual(read_image(self.p.mf.read("omni/audio"))[F32_SOURCE][0], "F32")   # a dtype stays what it was
        self.assertEqual(seen, set(OMNI_SHAPES))
        self.assertFalse(seen & set(self.p.t))                              # none of them is a `gguf` tensor
        self.assertEqual(list(self.p.meta["omni"]), ["vision", "audio", "tts"])

    def test_llm_only_leaves_them_out(self):
        p = self.packs["llm"]
        self.assertFalse([n for n in p.names if n.startswith("omni/")])
        self.assertEqual(p.meta["omni"], {})
        self.assertEqual(p.meta["gguf_kv"], self.p.meta["gguf_kv"])
        self.assertRegex(self.logs["llm"], r"done: 7 sections, ")

    # ---- the tokenizer
    def test_tokenizer_sections(self):
        import tokenizer as T
        sec = {n.split("/")[1]: self.p.mf.read(n) for n in self.p.names if n.startswith("tokenizer/")}
        text = sec["tokenizer.json"].decode("utf-8")
        self.assertIn('"pre": "qwen2"', text)                               # the spelling the engine searches for
        cfg = json.loads(text)
        self.assertEqual((cfg["vocab_size"], cfg["n_merges"]), (VOCAB, len(MERGES)))
        self.assertEqual(cfg["pre_patterns"], [QWEN2_SPLIT])
        self.assertEqual(sec["chat_template.jinja"].decode("utf-8"), TEMPLATE)
        vocab = json.loads(sec["vocab.json"])
        self.assertEqual(vocab, ID)
        tk = T.Tokenizer(TOKENS, sec["merges.txt"].decode("utf-8").split("\n"), json.loads(sec["token_type.json"]),
                         pre=cfg["pre"])
        self.assertEqual(tk.encode("hello world<|im_end|><unk><think>", parse_special=True),
                         [ID["hello"], ID[spell(" world")], ID["<|im_end|>"], ID["<unk>"], ID["<think>"]])
        self.assertEqual(tk.encode("\u00e9 e\u0301"),                       # the text as it arrives: nothing is composed
                         [ID[spell("\u00e9")]] + [ID[SPELL[b]] for b in " e\u0301".encode("utf-8")])


class Refusals(unittest.TestCase):
    """What the converter refuses before it writes anything, each with a message that names the cause."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        G._AMAX.clear()
        G._ROW_AMAX.clear()

    def refused(self, pattern: str, **fixture):
        Fixture(self.d, **fixture)
        with self.assertRaisesRegex(S.ConvertError, pattern):
            M.Plan(M.open_checkpoint(self.d))

    def test_the_fixture_itself_is_accepted(self):
        Fixture(self.d)
        plan = M.Plan(M.open_checkpoint(self.d))
        self.assertEqual(len(plan.tensors), 4 + LAYERS * 18)

    def test_shape_not_the_configs(self):
        self.refused(r"llm\.model\.layers\.1\.self_attn\.k_proj\.weight is BF16 \[64, 256\].*config\.json gives BF16 \[128, 256\]",
                     shapes={"llm.model.layers.1.self_attn.k_proj.weight": (64, H)})
        self.refused(r"llm\.model\.embed_tokens\.weight is BF16 \[286, 256\].*gives BF16 \[287, 256\]",
                     config={"vocab_size": VOCAB + 1})

    def test_dtype_not_bf16(self):
        def f32(raw):
            k = "llm.model.layers.0.mlp.up_proj.weight"
            raw[k] = ("F32", raw[k][1], bytes(4 * FF * H))
        self.refused(r"mlp\.up_proj\.weight is F32 \[512, 256\]", edit=f32)

    def test_missing_extra_and_unknown_tensors(self):
        self.refused(r"the checkpoint has no llm\.model\.layers\.1\.self_attn\.q_norm\.weight",
                     edit=lambda raw: raw.pop("llm.model.layers.1.self_attn.q_norm.weight"))
        self.refused(r"no pack counterpart: llm\.model\.layers\.0\.self_attn\.q_proj\.bias",
                     shapes={"llm.model.layers.0.self_attn.q_proj.bias": (H,)})
        self.refused(r"no pack counterpart: other\.weight", shapes={"other.weight": (4,)})

    def test_config_the_engine_does_not_run(self):
        self.refused(r"tie_word_embeddings = True", config={"tie_word_embeddings": True})
        self.refused(r"model_type gemma4, expected minicpmo", config={"model_type": "gemma4"})
        self.refused(r"multiples of 128", config={"intermediate_size": 500})

    def test_index_must_agree_with_the_shards(self):
        Fixture(self.d)
        index = self.d / "model.safetensors.index.json"
        idx = json.loads(index.read_text())
        for change, pattern in (
                (lambda i: i["weight_map"].update({"llm.model.norm.weight": "model-00001-of-00002.safetensors"}),
                 r"model-00001-of-00002\.safetensors does not hold llm\.model\.norm\.weight"),
                (lambda i: i["weight_map"].pop("tts.emb_text.weight"), r"does not list tts\.emb_text\.weight"),
                (lambda i: i["weight_map"].update({"x": "model-00003-of-00003.safetensors"}), r"names model-00003-of-00003"),
                (lambda i: i["metadata"].update({"total_size": 1}), r"total_size 1, the shards hold \d+ bytes")):
            changed = json.loads(json.dumps(idx))
            change(changed)
            index.write_text(json.dumps(changed))
            with self.assertRaisesRegex(S.ConvertError, pattern):
                M.open_checkpoint(self.d)

    def test_lfs_pointer_and_missing_omni_module(self):
        fx = Fixture(self.d, edit=lambda raw: [raw.pop(k) for k in list(raw) if k.startswith("tts.")])
        with self.assertRaisesRegex(S.ConvertError, r"no tts\.\* tensors for omni/tts \(--llm-only"):
            M.Omni(M.open_checkpoint(self.d), "tts", M.OMNI["tts"])
        (self.d / sorted(fx.files)[1]).write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
        with self.assertRaisesRegex(S.ConvertError, r"model-00002-of-00002\.safetensors is a git-lfs pointer"):
            M.open_checkpoint(self.d)

    def test_non_finite_values(self):
        def poison(raw):
            for k in ("llm.model.embed_tokens.weight", "llm.model.layers.0.self_attn.v_proj.weight"):
                b = bytearray(raw[k][2])
                b[10:12] = struct.pack("<H", 0x7FC0)       # a BF16 NaN
                raw[k] = (raw[k][0], raw[k][1], bytes(b))
        Fixture(self.d, edit=poison)
        plan = M.Plan(M.open_checkpoint(self.d))
        with self.assertRaisesRegex(S.ConvertError, "token_embd.weight has a non-finite value"):
            b"".join(plan.stored("token_embd.weight"))
        self.assertEqual(G._job(("f8", *self._f8_job(plan, "blk.0.attn_v.weight"))), "a non-finite value")

    @staticmethod
    def _f8_job(plan, name):
        p, off, _, (rows, cols), _ = plan.ck.t[plan.tensors[name].src]
        return str(p), off, cols, cols, 0, rows, rows, 1.0

    @needs_regex
    def test_tokenizer_json_must_be_the_qwen2_tokenizer(self):
        fx = Fixture(self.d)
        ck = types.SimpleNamespace(dir=self.d, config=fx.config, text=fx.config)
        self.assertEqual(M.tokenizer_kv(ck)["tokenizer.ggml.pre"], "qwen2")
        for change, pattern in (
                (lambda t: t.update({"normalizer": {"type": "NFKC"}}), "a normalizer other than NFC"),
                (lambda t: t["model"].update({"ignore_merges": True}), "ignore_merges"),
                (lambda t: t["pre_tokenizer"]["pretokenizers"][1].update({"add_prefix_space": True}), "not the qwen2 split"),
                (lambda t: t["pre_tokenizer"]["pretokenizers"][0]["pattern"].update(
                    {"Regex": QWEN2_SPLIT.replace(r"\p{L}+", r"[\p{L}\p{M}]+")}), "not the qwen2 split")):
            tj = json.loads(json.dumps(fx.tokenizer))
            change(tj)
            (self.d / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
            with self.assertRaisesRegex(S.ConvertError, pattern):
                M.tokenizer_kv(ck)
        (self.d / "tokenizer.json").write_text("version https://git-lfs.github.com/spec/v1\n")
        with self.assertRaisesRegex(S.ConvertError, "tokenizer.json is a git-lfs pointer"):
            M.tokenizer_kv(ck)
        (self.d / "tokenizer.json").write_text(json.dumps(fx.tokenizer), encoding="utf-8")
        with self.assertRaisesRegex(S.ConvertError, "config.json: no rope_theta"):
            M.model_kv(types.SimpleNamespace(dir=self.d, config={k: v for k, v in fx.config.items() if k != "rope_theta"}),
                       "a name")
        (self.d / "tokenizer_config.json").unlink()
        with self.assertRaisesRegex(S.ConvertError, "tokenizer_config.json not found"):
            M.tokenizer_kv(ck)


class Streaming(unittest.TestCase):
    """A tensor of more rows than one job takes, or more bytes than one block: the pieces join to what one pass gives."""

    def test_head_in_several_jobs_and_embedding_in_several_blocks(self):
        rows = 2 * G.ROWS_PER_JOB + 37
        G._AMAX.clear()
        G._ROW_AMAX.clear()
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(Path(d), config={"vocab_size": rows},
                         shapes={"llm.model.embed_tokens.weight": (rows, H), "llm.lm_head.weight": (rows, H)})
            plan = M.Plan(M.open_checkpoint(d))
            with multiprocessing.Pool(2) as pool:
                jobs = list(plan.chunks("output.weight", pool))
            head = fx.v["llm.lm_head.weight"].astype(np.float64)
            scale = np.frombuffer(plan.float_bytes("output.scale"), "<f4").astype(np.float64)
            self.assertEqual([len(j) for j in jobs], [G.ROWS_PER_JOB * H, G.ROWS_PER_JOB * H, 37 * H])
            self.assertEqual(b"".join(jobs), Q.e4m3_round(head / scale[:, None]).tobytes())
            with mock.patch.object(M, "STORED_CHUNK", 4096):
                blocks = list(plan.stored("token_embd.weight"))
            self.assertEqual(len(blocks), -(-rows * H * 2 // 4096))
            self.assertEqual(b"".join(blocks), fx.raw["llm.model.embed_tokens.weight"][2])


class CommandLine(unittest.TestCase):
    def test_flags_that_do_not_go_with_this_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "ck").mkdir()
            Fixture(d / "ck")
            for flags, message in ((("--head", "fp8"), "a minicpmo --checkpoint takes only"),
                                   (("--drafter", str(d / "ck")), "a minicpmo --checkpoint takes only")):
                r = convert(d / "ck", d / "x.basalt", *flags)
                self.assertEqual(r.returncode, 2)
                self.assertIn(message, r.stderr)
            (d / "ck" / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
            r = convert(d / "ck", d / "x.basalt", "--llm-only")
            self.assertEqual(r.returncode, 2)
            self.assertIn("--llm-only goes with a minicpmo --checkpoint", r.stderr)
            self.assertFalse(list(d.glob("*.basalt")) + list(d.glob(".*.partial")))


@needs_regex
@unittest.skipUnless(os.environ.get("BASALT_MINICPMO_DIR"),
                     "needs BASALT_MINICPMO_DIR (MiniCPM-o 4.5's config.json and tokenizer files; no weights)")
class RealCheckpointFiles(unittest.TestCase):
    """The metadata the converter makes from the real config.json and tokenizer files: the values the engine and the
    server are written against, and Hugging Face's ids for the cases file (its texts composed to NFC, which the
    checkpoint's tokenizer does first and the engine's does not)."""

    def test_metadata_and_ids(self):
        import tokenizer as T
        d = Path(os.environ["BASALT_MINICPMO_DIR"])
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        kv = M.model_kv(types.SimpleNamespace(dir=d, config=config, text=config), "MiniCPM-o-4.5")
        want = {"general.architecture": "minicpmo", "minicpmo.block_count": 36, "minicpmo.embedding_length": 4096,
                "minicpmo.feed_forward_length": 12288, "minicpmo.attention.head_count": 32,
                "minicpmo.attention.head_count_kv": 8, "minicpmo.attention.key_length": 128,
                "minicpmo.attention.layer_norm_rms_epsilon": float(np.float32(1e-6)),
                "minicpmo.rope.freq_base": 1000000.0, "minicpmo.context_length": 40960,
                "minicpmo.image_token_id": 128244, "minicpmo.duplex.unit_start_token_id": 151683,
                "minicpmo.duplex.unit_end_token_id": 151684, "minicpmo.duplex.listen_token_id": 151705,
                "minicpmo.duplex.speak_token_id": 151706, "minicpmo.duplex.chunk_eos_token_id": 151718,
                "minicpmo.duplex.turn_eos_token_id": 151717, "minicpmo.duplex.chunk_tts_eos_token_id": 151721,
                "minicpmo.duplex.tts_bos_token_id": 151703, "minicpmo.duplex.tts_eos_token_id": 151704,
                "minicpmo.vision.image_start_token_id": 151669, "minicpmo.vision.image_end_token_id": 151670,
                "minicpmo.vision.slice_start_token_id": 151679, "minicpmo.vision.slice_end_token_id": 151680,
                "minicpmo.vision.newline_token_id": 198,
                "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.eos_token_id": 151645, "general.license": "apache-2.0"}
        self.assertEqual({k: kv.get(k) for k in want}, want)
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), 151748)
        # the duplex session's forbidden tokens: <|tts_pad|> and the config's 6,965 bad_token_ids, as ranges
        spans = [tuple(map(int, r.split("-"))) for r in kv["minicpmo.duplex.forbidden_tokens"].split()]
        ids = [t for r in spans for t in range(r[0], r[-1] + 1)]
        bad = json.loads((d / "tokenizer_config.json").read_text(encoding="utf-8"))["bad_token_ids"]
        self.assertEqual(ids, sorted(set(bad) | {kv["tokenizer.ggml.tokens"].index("<|tts_pad|>")}))
        self.assertEqual(len(ids), 6966)
        tk = T.Tokenizer.from_metadata(kv)
        for name in ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<unk>"):     # the engine's token names: one id each
            self.assertEqual(len(tk.encode(name, parse_special=True)), 1, name)
        cases = json.loads((HERE / "testdata" / "minicpmo_tokenizer_cases.json").read_text(encoding="utf-8"))["cases"]
        for c in cases:
            self.assertEqual(tk.encode(unicodedata.normalize("NFC", c["text"]), parse_special=True), c["ids"], c["text"][:30])


if __name__ == "__main__":
    unittest.main()
