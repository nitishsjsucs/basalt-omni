"""The CPU reference of the audio modules (minicpmo_audio_ref, from a real pack) against the checkpoint's own in PyTorch
(float32, the real weights): offline as chat() reads a clip, and streamed a unit at a time as the duplex session reads
a microphone (StreamingMelProcessorExact and get_audio_embedding_streaming, 36 units: past the floor's switch at 5 s, the
buffer's slide at 30 s and the encoder's reset):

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

# ---- a WAV file longer than 30 s, as a chat request's clip: the processor cuts it every 30 s, each piece a clip of its own
import wave

long_pcm = (sound(41.7, 4) * 20000).round().clip(-32768, 32767).astype(np.int16)
wav_path, out = Path(tmp.name, "long.wav"), Path(tmp.name, "long.f32")
with wave.open(str(wav_path), "wb") as w:
    w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
    w.writeframes(long_pcm.tobytes())
as_read = long_pcm.astype(np.float32) / 32768.0
want = np.concatenate([theirs(as_read[i:i + 480000])[1] for i in range(0, len(as_read), 480000)])
r = subprocess.run([tool, pack, str(wav_path), str(out)], capture_output=True, text=True)
if r.returncode:
    print(r.stdout, r.stderr)
    sys.exit(1)
got = np.fromfile(out, np.float32).reshape(-1, want.shape[1])
n_formula = ((math.ceil(len(as_read) / 160) - 1) // 2 + 1 - 5) // 5 + 1      # get_audio_placeholder's count for the whole clip
rel = float(np.linalg.norm(got - want) / np.linalg.norm(want)) if got.shape == want.shape else float("inf")
print(f"41.7 s WAV: {r.stdout.strip()}")
print(f"   rows {got.shape} (the checkpoint's {want.shape}, its placeholder count {n_formula}): relative error {rel:.2e}")
ok = ok and rel < 2e-2 and len(got) == n_formula

# ---- streamed: the checkpoint's streaming mel and its encoder with the cache, as MiniCPMODuplex drives them
import logging
import types

SM = extract(ckpt / "processing_minicpmo.py", {"StreamingMelProcessorExact"}, dict(common, MiniCPMAAudioProcessor=P["MiniCPMAAudioProcessor"]))
tree = ast.parse((ckpt / "modeling_minicpmo.py").read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniCPMO")
cls.bases = []
cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in {"get_audio_embedding_streaming", "_get_feat_extract_output_lengths"}]
ns = dict(common, logger=logging.getLogger("checkpoint"))
exec(compile(ast.Module(body=[cls], type_ignores=[]), "modeling_minicpmo.py", "exec"), ns)
model = ns["MiniCPMO"]()
model.apm, model.audio_projection_layer, model.audio_avg_pooler = apm, proj, pool
model.config = types.SimpleNamespace(audio_pool_step=cfg["audio_pool_step"])
model.audio_past_key_values, model.audio_encoder_layer = None, -1
mel_stream = SM["StreamingMelProcessorExact"](P["MiniCPMAAudioProcessor"](), chunk_ms=1000, first_chunk_ms=1035, sample_rate=16000,
                                              cnn_redundancy_ms=20, enable_sliding_window=True, slide_trigger_seconds=30.0,
                                              slide_stride_seconds=10.0)
units = 36
pcm = sound(units + 1, 9)
want, at = [], 0
with torch.no_grad():
    for k in range(units):
        n = mel_stream.get_chunk_size()
        mel, _ = mel_stream.process(pcm[at:at + n])
        at += n
        data = {"audio_features": mel, "audio_feature_lens": [torch.tensor([mel.shape[-1]])]}
        out = model.get_audio_embedding_streaming(data, use_extra_context=True, prefix_extra_frames=0 if k == 0 else 2, suffix_extra_frames=2)
        want.append(out[0][0].numpy())
want = np.stack(want)
raw, outp = Path(tmp.name, "stream.f32"), Path(tmp.name, "stream_rows.f32")
pcm[:at].tofile(raw)
r = subprocess.run([tool, pack, str(raw), str(outp), "--stream"], capture_output=True, text=True)
if r.returncode:
    print(r.stdout, r.stderr)
    sys.exit(1)
got = np.fromfile(outp, np.float32).reshape(want.shape)
per = [float(np.linalg.norm(got[k] - want[k]) / np.linalg.norm(want[k])) for k in range(units)]
print(f"streamed: {r.stdout.strip()}")
print(f"   {units} units of {want.shape[1]} rows: worst relative error {max(per):.2e} (unit {int(np.argmax(per))}); units 0, 4, 5, 28, 29, 30: "
      + ", ".join(f"{per[k]:.1e}" for k in (0, 4, 5, 28, 29, 30)))
ok = ok and max(per) < 2e-2
print("ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
