"""MiniCPM-o's duplex session as the server speaks it to the engine: the words of the LIVE line
(src/models/minicpmo/session_live.cpp) and the file a unit travels in.

The session's system turn is the checkpoint's (MiniCPMODuplex.prepare): `<|im_start|>system\\n`, the text ("Streaming
Omni Conversation." unless the client gives one), `<|im_end|>`. A unit's written tokens are shown as the checkpoint
shows them: decoded with the control tokens left out."""
from __future__ import annotations

import struct
import unicodedata

SYSTEM = "Streaming Omni Conversation."
MAGIC = 0x31585044                       # "DPX1"


def _fields(reply: str) -> dict:
    return dict(w.split("=", 1) for w in reply.split() if "=" in w)


def _ids(text: str) -> list[int]:
    return [] if text in ("", "-") else [int(t) for t in text.split(",")]


def _special_ids(tok) -> set:
    special = getattr(tok, "special_tokens", None)
    if isinstance(special, dict):
        return set(special.values())
    return {256 + k for k in range(len(getattr(tok, "SPECIALS", ())))}     # the tests' byte tokenizer


class Duplex:
    def open(self, tok, system, seed: int) -> str:
        if system is not None and not isinstance(system, str):
            raise ValueError("system is the session's instruction, a string")
        text = unicodedata.normalize("NFC", system or SYSTEM)           # the model's tokenizer reads composed text
        ids = (tok.encode("<|im_start|>system\n", parse_special=True) + tok.encode(text, parse_special=False)
               + tok.encode("<|im_end|>", parse_special=True))
        return f"OPEN {seed} " + " ".join(map(str, ids))

    def opened(self, reply: str) -> dict:
        f = _fields(reply)
        return {"samples": int(f["samples"]), "length": int(f["length"])}

    def unit_file(self, tok, pcm, frames: list, text: str, max_slices: int) -> bytes:
        """The unit as the engine reads it: int32 magic, samples, frames, text ids, slices; the sound (fp32), the ids,
        then each frame's byte count and bytes. Little-endian."""
        ids = tok.encode(unicodedata.normalize("NFC", text), parse_special=False) if text else []
        out = [struct.pack("<5i", MAGIC, len(pcm), len(frames), len(ids), max_slices),
               struct.pack(f"<{len(pcm)}f", *pcm), struct.pack(f"<{len(ids)}i", *ids)]
        for frame in frames:
            out += [struct.pack("<i", len(frame)), frame]
        return b"".join(out)

    def unit_words(self, path) -> str:
        return f"UNIT {path}"

    def unit(self, tok, reply: str) -> dict:
        head, f = reply.split(" ", 1)[0], _fields(reply)
        special = _special_ids(tok)
        return {"listen": head == "listen", "end_of_turn": f.get("end") == "1",
                "text": tok.decode([t for t in _ids(f.get("text", "-")) if t not in special]),
                "ms": int(f.get("ms", 0)), "length": int(f["length"]), "dropped": int(f.get("dropped", 0)),
                "samples": int(f["samples"])}

    def close(self) -> str:
        return "CLOSE"
