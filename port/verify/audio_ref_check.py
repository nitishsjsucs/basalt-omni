"""The CPU reference of the audio modules (minicpmo_audio_ref, from a real pack) against the checkpoint's own in PyTorch
(float32, the real weights), offline as chat() reads a clip:

    audio_ref_check.py CHECKPOINT_DIR PACK.basalt path/to/minicpmo_audio_ref

The checkpoint's classes are taken from its files as they stand: MiniCPMAAudioProcessor (processing_minicpmo.py, Whisper's
feature extractor with the dynamic floor), MiniCPMWhisperEncoder, its layer and MultiModalProjector (modeling_minicpmo.py),
with the attention mask get_audio_embedding builds for one-second chunks. Needs torch, transformers 4.51, safetensors,
numpy."""
import ast, json, math, subprocess, sys, tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import transformers
from safetensors import safe_open
from torch import nn
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.activations import ACT2FN
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.models.whisper.modeling_whisper import WhisperEncoder

ckpt, pack, tool = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cfg = json.load(open(ckpt / "config.json"))


def extract(path, names, ns):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in body} == set(names), ({n.name for n in body}, names)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns


common = {"torch": torch, "nn": nn, "np": np, "math": math, "Optional": Optional, "Union": Union, "List": List, "Tuple": Tuple,
          "Dict": Dict, "ACT2FN": ACT2FN, "WhisperConfig": WhisperConfig, "WhisperEncoder": WhisperEncoder,
          "WhisperFeatureExtractor": WhisperFeatureExtractor, "EncoderDecoderCache": EncoderDecoderCache, "DynamicCache": DynamicCache,
          "BaseModelOutputWithPast": BaseModelOutputWithPast, "transformers": transformers, "F": torch.nn.functional}
M = extract(ckpt / "modeling_minicpmo.py", {"MiniCPMWhisperEncoderLayer", "MiniCPMWhisperEncoder", "MultiModalProjector"}, dict(common))
P = extract(ckpt / "processing_minicpmo.py", {"MiniCPMAAudioProcessor"}, dict(common))

index = json.load(open(ckpt / "model.safetensors.index.json"))["weight_map"]
files = {}


def weights(prefix):
    out = {}
    for name, shard in index.items():
        if name.startswith(prefix):
            f = files.setdefault(shard, safe_open(str(ckpt / shard), framework="pt"))
            out[name[len(prefix):]] = f.get_tensor(name).float()
    return out


acfg = WhisperConfig(**cfg["audio_config"])
apm = M["MiniCPMWhisperEncoder"](acfg)
print("encoder:", apm.load_state_dict(weights("apm."), strict=True))
proj = M["MultiModalProjector"](in_dim=acfg.d_model, out_dim=cfg["hidden_size"])
print("projection:", proj.load_state_dict(weights("audio_projection_layer."), strict=True))
apm.eval(), proj.eval()
fe = P["MiniCPMAAudioProcessor"]()
pool = nn.AvgPool1d(cfg["audio_pool_step"], stride=cfg["audio_pool_step"])


def chunk_mask(size, chunk):   # MiniCPMO.subsequent_chunk_mask with every left chunk
    ret = torch.zeros(size, size, dtype=torch.bool)
    for i in range(size):
        ret[i, 0:min((i // chunk + 1) * chunk, size)] = True
    return ret


@torch.no_grad()
def theirs(pcm):
    a = fe(pcm, sampling_rate=16000, return_tensors="pt", padding="max_length", return_attention_mask=True)
    n = int(a["attention_mask"].sum(dim=1)[0])
    mel = a["input_features"][:, :, :n]
    size = (n - 1) // 2 + 1
    mask = torch.zeros(1, 1, size, size)
    mask[:, :, ~chunk_mask(size, int(cfg["audio_chunk_length"] * 50))] = float("-inf")
    hid = apm(mel, output_hidden_states=True, attention_mask=mask).hidden_states[-1]
    rows = pool(proj(hid).transpose(1, 2)).transpose(1, 2)[0]
    return mel[0].numpy(), rows.numpy()


def sound(seconds, seed):
    """Something with speech's shape: voiced harmonics whose pitch moves, bursts of noise, pauses."""
    rng = np.random.default_rng(seed)
    n = int(seconds * 16000)
    t = np.arange(n) / 16000
    f0 = 120 + 40 * np.sin(2 * np.pi * 0.7 * t) + 20 * np.sin(2 * np.pi * 2.3 * t)
    phase = 2 * np.pi * np.cumsum(f0) / 16000
    voiced = sum(np.sin(k * phase) / k for k in range(1, 12))
    env = np.clip(np.sin(2 * np.pi * 1.6 * t), 0, 1) ** 2
    x = 0.2 * voiced * env + 0.05 * rng.standard_normal(n) * (1 - env) * (np.sin(2 * np.pi * 0.4 * t) > 0)
    return x.astype(np.float32)


ok = True
tmp = tempfile.TemporaryDirectory()
for seconds, seed in ((1.0, 1), (3.21, 2), (12.34, 3)):
    pcm = sound(seconds, seed)
    want_mel, want = theirs(pcm)
    raw, out, melp = Path(tmp.name, "pcm.f32"), Path(tmp.name, "rows.f32"), Path(tmp.name, "mel.f32")
    pcm.tofile(raw)
    r = subprocess.run([tool, pack, str(raw), str(out), "--mel", str(melp)], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout, r.stderr)
        sys.exit(1)
    got_mel = np.fromfile(melp, np.float32).reshape(want_mel.shape)
    got = np.fromfile(out, np.float32).reshape(want.shape)
    rel = float(np.linalg.norm(got - want) / np.linalg.norm(want))
    cos = float(min((got[i] * want[i]).sum() / (np.linalg.norm(got[i]) * np.linalg.norm(want[i])) for i in range(len(want))))
    print(f"{seconds} s: {r.stdout.strip()}")
    print(f"   mel {want_mel.shape}: largest difference {float(np.abs(got_mel - want_mel).max()):.2e}; rows {want.shape}: relative error "
          f"{rel:.2e}, least cosine {cos:.6f}")
    ok = ok and rel < 2e-2 and cos > 0.9995 and float(np.abs(got_mel - want_mel).max()) < 2e-2
print("ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
