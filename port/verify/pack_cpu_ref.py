"""The language model of a real MiniCPM-o 4.5 checkpoint and of packs converted from it, on a CPU, in the checkpoint's
maths (fp32, no GPU, a layer's weights read as they are needed):

    pack_cpu_ref.py CHECKPOINT_DIR PACK.basalt [PACK.basalt ...] [--prompt data/bench/minicpmo/conv.ids] [--new 32] [--json OUT]

The BF16 checkpoint writes a greedy continuation of the prompt; then each pack's weights (its FP8 codes and scales, its
NVFP4 planes, decoded to the values they stand for) are run over the same tokens, and their next-token distributions are
held against the checkpoint's. What it checks: the converter and the pack on the real weights, end to end (the names, the
shapes, the scales, the head that is not the embedding), and what the weights' rounding alone costs. The engine's own
arithmetic (bf16 activations, fp16 caches, FP8 prompt chunks) is not in it.
Needs torch, safetensors, numpy and tokenizers; run it from the repository root."""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from model_file import ModelFile  # noqa: E402


def e4m3(c):
    e, m = (c >> 3) & 15, c & 7
    return (-1 if c & 0x80 else 1) * (m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))


E4M3 = torch.tensor([e4m3(c) if c & 0x7F != 0x7F else 0.0 for c in range(256)], dtype=torch.float32)
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
UE4M3 = torch.tensor([abs(e4m3(c)) for c in range(128)], dtype=torch.float32)
LEAVES = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
          "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
PACKED = {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output", "gate": "ffn_gate", "up": "ffn_up", "down": "ffn_down"}


class Checkpoint:
    """The BF16 checkpoint's llm.* tensors, read from its shards."""
    name = "the BF16 checkpoint"

    def __init__(self, d):
        index = json.load(open(Path(d, "model.safetensors.index.json")))["weight_map"]
        self.files = {s: safe_open(str(Path(d, s)), framework="pt") for s in sorted(set(index.values()))}
        self.index = index
        self.cfg = json.load(open(Path(d, "config.json")))

    def t(self, name):
        return self.files[self.index["llm." + name]].get_tensor("llm." + name).float()

    def matrix(self, l, leaf):
        return self.t(f"model.layers.{l}.{LEAVES[leaf]}.weight")

    def norm(self, l, which):
        return self.t(f"model.layers.{l}." + {"attn": "input_layernorm", "ffn": "post_attention_layernorm", "q": "self_attn.q_norm",
                                              "k": "self_attn.k_norm"}[which] + ".weight")

    def embedding(self, ids):
        return self.t("model.embed_tokens.weight")[ids]

    def final_norm(self):
        return self.t("model.norm.weight")

    def head(self):
        return self.t("lm_head.weight")


class PackWeights:
    """A pack's gguf tensors decoded to the values the engine's products multiply."""

    def __init__(self, path):
        self.name = Path(path).name
        self.mf = ModelFile(str(path))
        self.meta = json.loads(self.mf.read("meta"))
        self.t_ = self.meta["tensors"]
        self.file, self.base, _ = self.mf.at("gguf")
        self.f = open(self.file, "rb")

    def raw(self, name):
        t = self.t_[name]
        self.f.seek(self.base + t["offset"])
        return self.f.read(t["bytes"])

    def f32(self, name):
        return torch.frombuffer(bytearray(self.raw(name)), dtype=torch.float32)

    def matrix_named(self, name, per_row=False):
        t = self.t_[name + ".weight"]
        K, rows = t["shape"]
        scale = self.f32(name + ".scale")
        blob = torch.frombuffer(bytearray(self.raw(name + ".weight")), dtype=torch.uint8)
        if t["type_id"] == 44:      # F8_E4M3: a code's value times the matrix's (or its row's) scale
            w = E4M3[blob.long()].view(rows, K)
            return w * (scale.view(rows, 1) if per_row else scale)
        assert t["type_id"] == 45   # NVFP4 planes: E2M1 nibbles, a UE4M3 scale per 16 values in tiles, the tensor's scale
        packed, tiles = blob[: rows * K // 2].view(rows, K // 2), blob[rows * K // 2:]
        code = torch.empty(rows, K, dtype=torch.uint8)
        code[:, 0::2], code[:, 1::2] = packed & 15, packed >> 4
        r, g = torch.meshgrid(torch.arange(rows), torch.arange(K // 16), indexing="ij")
        sc = tiles[((r // 128) * (K // 64) + g // 4) * 512 + (r % 32) * 16 + ((r % 128) // 32) * 4 + g % 4]
        return E2M1[code.long()] * (UE4M3[sc.long()] * scale).repeat_interleave(16, dim=1)

    def matrix(self, l, leaf):
        return self.matrix_named(f"blk.{l}.{PACKED[leaf]}")

    def norm(self, l, which):
        return self.f32(f"blk.{l}." + {"attn": "attn_norm", "ffn": "ffn_norm", "q": "attn_q_norm", "k": "attn_k_norm"}[which] + ".weight")

    def embedding(self, ids):
        t = self.t_["token_embd.weight"]
        E = t["shape"][0]
        rows = []
        for i in ids:
            self.f.seek(self.base + t["offset"] + int(i) * E * 2)
            rows.append(torch.frombuffer(bytearray(self.f.read(E * 2)), dtype=torch.bfloat16).float())
        return torch.stack(rows)

    def final_norm(self):
        return self.f32("output_norm.weight")

    def head(self):
        return self.matrix_named("output", per_row=True)


def rms_norm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


class Model:
    """The Qwen3 decoder over a weight source, with caches: forward(new token ids) -> the new rows' logits."""

    def __init__(self, w, cfg):
        self.w, self.c = w, cfg
        self.L, self.nh, self.nkv, self.hd = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
        self.eps = cfg["rms_norm_eps"]
        self.K = [None] * self.L
        self.V = [None] * self.L
        self.n = 0
        self.inv = torch.tensor([cfg["rope_theta"] ** (-2.0 * i / self.hd) for i in range(self.hd // 2)], dtype=torch.float64)

    def rotate(self, x, pos):       # [n][heads][hd] at positions pos
        ang = pos.double()[:, None] * self.inv[None, :]
        c, s = ang.cos().float()[:, None, :], ang.sin().float()[:, None, :]
        a, b = x[..., : self.hd // 2], x[..., self.hd // 2:]
        return torch.cat([a * c - b * s, b * c + a * s], -1)

    @torch.no_grad()
    def forward(self, ids, want_rows):
        n, w = len(ids), self.w
        pos = torch.arange(self.n, self.n + n)
        x = w.embedding(ids)
        mask = torch.full((n, self.n + n), float("-inf")).triu(self.n + 1)   # row i sees keys 0 .. self.n + i
        for l in range(self.L):
            h = rms_norm(x, w.norm(l, "attn"), self.eps)
            q = rms_norm((h @ w.matrix(l, "q").T).view(n, self.nh, self.hd), w.norm(l, "q"), self.eps)
            k = rms_norm((h @ w.matrix(l, "k").T).view(n, self.nkv, self.hd), w.norm(l, "k"), self.eps)
            v = (h @ w.matrix(l, "v").T).view(n, self.nkv, self.hd)
            q, k = self.rotate(q, pos), self.rotate(k, pos)
            self.K[l] = k if self.K[l] is None else torch.cat([self.K[l], k])
            self.V[l] = v if self.V[l] is None else torch.cat([self.V[l], v])
            G = self.nh // self.nkv
            K = self.K[l].repeat_interleave(G, dim=1)                        # [keys][nh][hd]
            V = self.V[l].repeat_interleave(G, dim=1)
            s = torch.einsum("nhd,khd->hnk", q, K) / math.sqrt(self.hd) + mask[None]
            att = torch.einsum("hnk,khd->nhd", torch.softmax(s, -1), V).reshape(n, self.nh * self.hd)
            x = x + att @ w.matrix(l, "o").T
            h = rms_norm(x, w.norm(l, "ffn"), self.eps)
            x = x + (torch.nn.functional.silu(h @ w.matrix(l, "gate").T) * (h @ w.matrix(l, "up").T)) @ w.matrix(l, "down").T
        self.n += n
        return rms_norm(x[-want_rows:], w.final_norm(), self.eps) @ w.head().T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("packs", nargs="*")
    ap.add_argument("--prompt", default="data/bench/minicpmo/conv.ids", help="a file of comma-separated token ids")
    ap.add_argument("--new", type=int, default=32, help="tokens the checkpoint writes")
    ap.add_argument("--json", help="write the prompt, the continuation and the scores here")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    prompt = [int(x) for x in Path(a.prompt).read_text().split(",")]
    ck = Checkpoint(a.checkpoint)
    ref = Model(ck, ck.cfg)
    t0 = time.time()
    logits, out, rows = ref.forward(prompt, 1), [], []
    for _ in range(a.new):
        rows.append(torch.log_softmax(logits[-1].double(), -1))
        out.append(int(rows[-1].argmax()))
        if out[-1] in (151645, 151643):
            break
        logits = ref.forward(out[-1:], 1)
        print(f"  token {len(out)}: {out[-1]} ({time.time() - t0:.0f} s)", flush=True)
    result = {"prompt_ids": prompt, "continuation_ids": out, "packs": {}}
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(Path(a.checkpoint, "tokenizer.json")))
        result["prompt"], result["continuation"] = tk.decode(prompt, skip_special_tokens=False), tk.decode(out, skip_special_tokens=False)
        print("prompt:      ", repr(result["prompt"]))
        print("continuation:", repr(result["continuation"]))
    except ImportError:
        print("continuation ids:", out)
    refp = torch.stack(rows)
    for path in a.packs:
        pw = PackWeights(path)
        test = Model(pw, ck.cfg).forward(prompt + out[:-1], len(out))
        lp = torch.log_softmax(test.double(), -1)
        kld = (refp.exp() * (refp - lp)).sum(-1)
        same = (lp.argmax(-1) == refp.argmax(-1)).float().mean().item()
        first = next((i for i in range(len(out)) if int(lp[i].argmax()) != out[i]), None)
        result["packs"][pw.name] = {"rows": len(out), "mean_kld": kld.mean().item(), "max_kld": kld.max().item(), "same_top": same,
                                    "first_other_token": first}
        print(f"{pw.name}: {len(out)} rows, mean KLD {kld.mean().item():.5f}, max {kld.max().item():.5f}, same top token {100 * same:.1f}%"
              + ("" if first is None else f", the first other token at row {first}"))
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
