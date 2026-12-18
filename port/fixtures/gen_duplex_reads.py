"""tests/data/minicpmo/duplex_reads.tsv: what a duplex unit feeds the language model, in order, and which feed's logits
the unit decides on.

    gen_duplex_reads.py CHECKPOINT_DIR > tests/data/minicpmo/duplex_reads.tsv

MiniCPMODuplex.streaming_prefill is taken from the checkpoint's modeling_minicpmo.py as it stands and run against stand-ins
that only record: a decoder whose feed notes what it was given and whether its logits were asked for, encoders that
return rows of the right count, a slicer that cuts a frame into the pictures the case names. A case: the unit's pictures
(0 an overview, 1 a slice of the frame before it), whether it has sound, its count of text tokens; then the feeds:
t<ID> a token, p a picture's 64 rows, a the sound's rows, x the text; a * marks the feed whose logits are kept."""
import ast, itertools, sys, time, types
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import torch

IDS = dict(unit=80, image=70, image_end=71, slice=72, slice_end=73)
D = 4

tree = ast.parse(Path(sys.argv[1], "modeling_minicpmo.py").read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniCPMODuplex")
fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "streaming_prefill")
fn.decorator_list = []
ns = {"torch": torch, "np": np, "time": time, "Optional": Optional, "Union": Union, "List": List}
exec(compile(ast.Module(body=[fn], type_ignores=[]), "modeling_minicpmo.py", "exec"), ns)


class Decoder:
    def __init__(self):
        self.feeds = []

    def register_unit_start(self):
        pass

    def embed_token(self, t):
        if isinstance(t, torch.Tensor):
            return t.float().unsqueeze(-1).repeat(1, D)
        return torch.full((D,), float(t))

    def feed(self, embeds, return_logits=False):
        if embeds.dim() == 1:
            what = f"t{int(embeds[0])}"
        elif float(embeds[0, 0]) == -1.0:
            what = "p"
        elif float(embeds[0, 0]) == -2.0:
            what = "a"
        else:
            what = "x"
        self.feeds.append(what + ("*" if return_logits else ""))
        return ("logits", None) if return_logits else None


class Moves(dict):
    def to(self, _):
        return self


def run(pictures, sound, n_text):
    frames, at = [], 0
    while at < len(pictures):                      # an overview and the slices after it are one frame
        n = 1
        while at + n < len(pictures) and pictures[at + n] == 1:
            n += 1
        frames.append(types.SimpleNamespace(size=(1, 1), pictures=n))
        at += n
    dec = Decoder()
    feat = types.SimpleNamespace(audio_features=torch.zeros(1, 80, 103))
    feat.to = lambda _: feat
    me = types.SimpleNamespace(
        decoder=dec, device=None, pending_logits=None, is_session_stop_set=lambda: False, is_break_set=lambda: False, _current_unit_prefill_tokens=[], prefill_schema_tokens=[], current_mode=None,
        unit_token_id=IDS["unit"], image_start_token_id=IDS["image"], image_end_token_id=IDS["image_end"],
        slice_start_token_id=IDS["slice"], slice_end_token_id=IDS["slice_end"],
        audio_buffer=np.array([], dtype=np.float32), audio_chunk_idx=0, FIRST_CHUNK_MS=1035, CHUNK_MS=1000, SAMPLE_RATE=16000,
        tokenizer=types.SimpleNamespace(encode=lambda text, add_special_tokens=False: list(range(1, len(text) + 1))),
        processor=types.SimpleNamespace(
            process_image=lambda frame_list, max_slice_nums=1: Moves(),
            image_processor=types.SimpleNamespace(
                get_sliced_grid=lambda size, max_slices, nerver_split=False: None if frame_of[size] == 1 else [frame_of[size] - 1, 1]),
            get_streaming_chunk_size=lambda: 16480,
            process_audio_streaming=lambda chunk, reset=False, return_batch_feature=True: feat,
            _streaming_mel_processor=types.SimpleNamespace(get_config=lambda: {"effective_first_chunk_ms": 1035})),
        model=types.SimpleNamespace(
            get_vision_embedding=lambda processed: [torch.full((len(pictures), 64, D), -1.0)],
            get_audio_embedding_streaming=lambda *a, **k: [[torch.full((10, D), -2.0)]]))
    frame_of = {}
    for i, f in enumerate(frames):                 # the slicer reads a frame by its size: a size per frame
        f.size = (i + 1, 1)
        frame_of[f.size] = f.pictures
    result = ns["streaming_prefill"](me, audio_waveform=np.zeros(16480, dtype=np.float32) if sound else None,
                                     frame_list=frames or None, text_list=["x" * n_text] if n_text else None, max_slice_nums=9)
    assert result["success"], result
    return dec.feeds


print("# What a duplex unit feeds, in order (MiniCPMODuplex.streaming_prefill of modeling_minicpmo.py), written by")
print("# port/fixtures/gen_duplex_reads.py. ids: " + " ".join(f"{k}={v}" for k, v in IDS.items()))
print("# A case: the pictures (0 overview, 1 slice; - none), sound, text tokens; then the feeds, * where the logits are kept.")
for pictures, sound, n_text in itertools.product(([], [0], [0, 0], [0, 1, 1], [0, 1, 0, 1, 1], [0, 0, 1]), (0, 1), (0, 3)):
    if not pictures and not sound and not n_text:
        continue
    feeds = run(pictures, sound, n_text)
    print("\t".join(["case", "".join(map(str, pictures)) or "-", str(sound), str(n_text)] + feeds))
