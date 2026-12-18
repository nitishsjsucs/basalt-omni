"""MiniCPM-o 4.5's language model as a Qwen3 text checkpoint of its own, for building a BF16 reference:
  minicpmo_llm.py CHECKPOINT_DIR OUT_DIR
vLLM and transformers load OUT_DIR as Qwen3ForCausalLM: the checkpoint's `llm.*` tensors under their own names, their bytes
as stored, shard for shard, with the tokenizer, the chat template and the generation settings. The vision, audio and speech
modules are left out. The copy is streamed; it needs the 16.4 GB the language model takes on disk."""
import argparse, json, os, shutil, struct

PREFIX = "llm."
# what Qwen3Config reads, taken from the checkpoint's config as it stands
CONFIG_KEYS = ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
               "head_dim", "hidden_act", "max_position_embeddings", "initializer_range", "rms_norm_eps", "use_cache",
               "tie_word_embeddings", "rope_theta", "rope_scaling", "attention_bias", "use_sliding_window", "sliding_window",
               "max_window_layers", "attention_dropout", "bos_token_id", "eos_token_id", "torch_dtype", "transformers_version")
TOKENIZER_FILES = ("tokenizer.json", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json")
CHUNK = 64 << 20


def read_header(path):
    """A safetensors file's header (name -> {dtype, shape, data_offsets}) and where its tensor bytes start."""
    with open(path, "rb") as f:
        head = f.read(8)
        if head.startswith(b"version "):
            raise SystemExit(f"{path}: a git-lfs pointer, not the shard itself (fetch the weights: hf download)")
        n = struct.unpack("<Q", head)[0]
        if not 2 <= n <= 100 << 20: raise SystemExit(f"{path}: not a safetensors file")
        return json.loads(f.read(n)), 8 + n


def export(src, dst):
    cfg = json.load(open(os.path.join(src, "config.json")))
    if cfg.get("model_type") != "minicpmo":
        raise SystemExit(f"{src}: model_type {cfg.get('model_type')!r}, not a MiniCPM-o checkpoint")
    index = json.load(open(os.path.join(src, "model.safetensors.index.json")))["weight_map"]
    names = sorted(n for n in index if n.startswith(PREFIX))
    if not names: raise SystemExit(f"{src}: no {PREFIX}* tensors in model.safetensors.index.json")
    os.makedirs(dst, exist_ok=True)
    shards = sorted({index[n] for n in names})
    weight_map, total = {}, 0
    for i, shard in enumerate(shards):
        header, base = read_header(os.path.join(src, shard))
        mine = sorted((n for n in names if index[n] == shard), key=lambda n: header[n]["data_offsets"][0])
        out_name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        out_header, at = {"__metadata__": {"format": "pt"}}, 0
        for n in mine:
            a, b = header[n]["data_offsets"]
            out_header[n[len(PREFIX):]] = {"dtype": header[n]["dtype"], "shape": header[n]["shape"], "data_offsets": [at, at + b - a]}
            at += b - a
            weight_map[n[len(PREFIX):]] = out_name
        raw = json.dumps(out_header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        with open(os.path.join(src, shard), "rb") as fin, open(os.path.join(dst, out_name), "wb") as fout:
            fout.write(struct.pack("<Q", len(raw)) + raw)
            for n in mine:
                a, b = header[n]["data_offsets"]
                fin.seek(base + a)
                left = b - a
                while left:
                    buf = fin.read(min(CHUNK, left))
                    if not buf: raise SystemExit(f"{shard}: ends inside {n}")
                    fout.write(buf)
                    left -= len(buf)
        total += at
        print(f"{out_name}: {len(mine)} tensors, {at / 1e9:.2f} GB", flush=True)
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))},
              open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=2)
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    if missing: raise SystemExit(f"{src}: config.json lacks {', '.join(missing)}")
    out_cfg = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", **{k: cfg[k] for k in CONFIG_KEYS}}
    json.dump(out_cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    # the tokenizer is Qwen2's with added tokens: the checkpoint's own class only adds accessors for them
    tk = json.load(open(os.path.join(src, "tokenizer_config.json")))
    tk.pop("auto_map", None)
    tk["tokenizer_class"] = "Qwen2TokenizerFast"
    json.dump(tk, open(os.path.join(dst, "tokenizer_config.json"), "w"), indent=2, ensure_ascii=False)
    with open(os.path.join(src, "tokenizer.json"), "rb") as f:
        if f.read(8) == b"version ":
            raise SystemExit(f"{src}/tokenizer.json: a git-lfs pointer, not the tokenizer itself (fetch it: hf download)")
    for name in TOKENIZER_FILES + ("generation_config.json",):
        if os.path.isfile(os.path.join(src, name)): shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
    return len(weight_map), total


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="the MiniCPM-o 4.5 checkpoint directory (openbmb/MiniCPM-o-4_5)")
    ap.add_argument("out", help="the directory to write the Qwen3 text checkpoint into")
    a = ap.parse_args()
    if not os.path.isdir(a.checkpoint): ap.error(f"{a.checkpoint}: not a directory")
    n, total = export(a.checkpoint, a.out)
    print(f"done: {n} tensors, {total / 1e9:.2f} GB -> {a.out}")
