"""A realtime session over a WebSocket: GET /v1/duplex.

The client streams sound and, as it likes, pictures and typed text; the server cuts the sound into the units the model
reads (about a second each) and sends what the model wrote for each. The session itself is the model's, run in the
engine by its LIVE line (docs/architecture/serving.md); the model's dialect says how its words read (`Dialect.duplex`).

Client to server:
    binary                                   sound: signed 16-bit little-endian PCM, mono, 16 kHz, in pieces of any size
    {"type": "session.open", "system": TEXT, "seed": N, "max_slices": N}     optional, before any sound
    {"type": "frame", "image": BASE64}       a picture (PNG, JPEG) for the next unit
    {"type": "text", "text": TEXT}           typed text for the next unit
    {"type": "session.close"}
Server to client:
    {"type": "session.opened", "unit_samples": N}
    {"type": "unit", "index": N, "listen": BOOL, "end_of_turn": BOOL, "text": TEXT, "ms": N, "length": N, "dropped": N}
    {"type": "error", "message": TEXT}       then the socket closes

The engine's solo session is the live session's while it is open: an ordinary request to the same model closes it, and
the next unit then ends this socket with an error.

The framing is RFC 6455's, written here on the handler's own streams: text and binary messages, fragments joined, pings
answered, no extensions."""
from __future__ import annotations

import array
import base64
import hashlib
import json
import struct
import tempfile
import threading
from pathlib import Path

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MESSAGE_BYTES = 16 << 20                 # one message from a client, fragments joined
BUFFERED_SECONDS = 30                    # sound waiting to be read: more means the client outruns the model
FRAMES_A_UNIT = 4                        # pictures a unit reads at most: the latest ones
TEXT, BINARY, CLOSE, PING, PONG = 0x1, 0x2, 0x8, 0x9, 0xA
RATE = 16000


def accept_key(key: str) -> str:
    """Sec-WebSocket-Accept for a client's Sec-WebSocket-Key."""
    return base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")


class Closed(Exception):
    """The peer closed the socket, or broke the protocol."""


class Socket:
    """One side of an upgraded connection. `recv` gives ("text", str) or ("binary", bytes), None once the peer closed."""

    def __init__(self, rfile, wfile, masked: bool = False):
        self.rfile, self.wfile, self.masked = rfile, wfile, masked     # masked: this side masks (a client, in the tests)
        self.wlock = threading.Lock()
        self.open = True

    def _read(self, n: int) -> bytes:
        data = self.rfile.read(n) if n else b""
        if len(data) != n:
            raise Closed("the connection ended inside a frame")
        return data

    def _frame(self) -> tuple[bool, int, bytes]:
        b0, b1 = self._read(2)
        if b0 & 0x70:
            raise Closed("an extension bit this server did not agree to")
        n = b1 & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._read(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._read(8))[0]
        if n > MESSAGE_BYTES:
            raise Closed("a frame larger than this server reads")
        mask = self._read(4) if b1 & 0x80 else None
        if mask is None and not self.masked:
            raise Closed("a client's frame must be masked")
        data = self._read(n)
        if mask:
            key = mask * (n // 4 + 1)
            data = (int.from_bytes(data, "big") ^ int.from_bytes(key[:n], "big")).to_bytes(n, "big") if n else b""
        return bool(b0 & 0x80), b0 & 0x0F, data

    def recv(self):
        kind, parts, size = None, [], 0
        while True:
            try:
                fin, op, data = self._frame()
            except (Closed, OSError, ValueError):
                self.open = False
                return None
            if op == CLOSE:
                self.close(1000)
                return None
            if op == PING:
                self._send(PONG, data)
                continue
            if op == PONG:
                continue
            if op in (TEXT, BINARY):
                if kind is not None:
                    return self._broken("a new message inside a fragmented one")
                kind = op
            elif op != 0 or kind is None:
                return self._broken("a frame of an unknown kind")
            parts.append(data)
            size += len(data)
            if size > MESSAGE_BYTES:
                return self._broken("a message larger than this server reads", 1009)
            if fin:
                whole = b"".join(parts)
                if kind == BINARY:
                    return "binary", whole
                try:
                    return "text", whole.decode("utf-8")
                except UnicodeDecodeError:
                    return self._broken("text that is not UTF-8", 1007)

    def _broken(self, why: str, code: int = 1002):
        self.close(code, why)
        return None

    def _send(self, op: int, data: bytes) -> None:
        n = len(data)
        head = bytes([0x80 | op])
        mask_bit = 0x80 if self.masked else 0
        if n < 126:
            head += bytes([mask_bit | n])
        elif n < 65536:
            head += bytes([mask_bit | 126]) + struct.pack(">H", n)
        else:
            head += bytes([mask_bit | 127]) + struct.pack(">Q", n)
        if self.masked:
            key = b"\x11\x22\x33\x44"
            head += key
            data = bytes(b ^ key[i % 4] for i, b in enumerate(data))
        with self.wlock:
            if not self.open:
                return
            try:
                self.wfile.write(head + data)
                self.wfile.flush()
            except OSError:
                self.open = False

    def send_text(self, text: str) -> None:
        self._send(TEXT, text.encode("utf-8"))

    def send_binary(self, data: bytes) -> None:
        self._send(BINARY, data)

    def send_json(self, obj) -> None:
        self.send_text(json.dumps(obj, ensure_ascii=False))

    def close(self, code: int = 1000, reason: str = "") -> None:
        if self.open:
            self._send(CLOSE, struct.pack(">H", code) + reason.encode("utf-8")[:120])
            self.open = False


def upgrade(handler) -> Socket | None:
    """Answer a WebSocket handshake on an http.server handler; None (with a 400 or 426 sent) when the request is not one."""
    h = handler.headers
    key = h.get("Sec-WebSocket-Key", "")
    if "websocket" not in h.get("Upgrade", "").lower() or "upgrade" not in h.get("Connection", "").lower():
        handler._json(426, {"error": {"message": "this route is a WebSocket: connect with an Upgrade request"}}, {"Upgrade": "websocket"})
        return None
    if h.get("Sec-WebSocket-Version") != "13" or len(key) != 24:
        handler._json(400, {"error": {"message": "a WebSocket handshake of version 13"}}, {"Sec-WebSocket-Version": "13"})
        return None
    handler.protocol_version = "HTTP/1.1"               # the handshake's answer is HTTP/1.1 by definition
    handler.send_response(101, "Switching Protocols")
    handler.send_header("Upgrade", "websocket")
    handler.send_header("Connection", "Upgrade")
    handler.send_header("Sec-WebSocket-Accept", accept_key(key))
    handler.end_headers()
    handler.close_connection = True                     # the connection is the socket's from here
    return Socket(handler.rfile, handler.wfile)


class Session:
    """One socket's session: the sound waiting to be read, the next unit's pictures and text, the units run so far."""

    def __init__(self, svc, ws: Socket):
        self.svc, self.ws, self.words = svc, ws, svc.dialect.duplex
        self.pcm = array.array("f")
        self.frames: list[bytes] = []
        self.text: list[str] = []
        self.opened, self.unit_samples, self.index, self.max_slices = False, 0, 0, 1
        self.dir = None

    def _engine(self, words: str) -> str:
        with self.svc.fifo:                             # the engine does one thing at a time, as for an encode
            self.svc.ensure_loaded()
            return self.svc.engine.live(words)

    def open(self, options: dict) -> None:
        if self.opened:
            raise ValueError("the session is open already")
        seed = options.get("seed", 0)
        slices = options.get("max_slices", 1)
        if not isinstance(seed, int) or isinstance(seed, bool) or not isinstance(slices, int) or not 1 <= slices <= 9:
            raise ValueError("seed is an integer and max_slices 1 to 9")
        self.max_slices = slices
        reply = self.words.opened(self._engine(self.words.open(self.svc.tok, options.get("system"), seed)))
        self.opened, self.unit_samples = True, reply["samples"]
        self.dir = tempfile.TemporaryDirectory(prefix="basalt-duplex-")
        self.ws.send_json({"type": "session.opened", "unit_samples": self.unit_samples})

    def sound(self, data: bytes) -> None:
        if len(data) % 2:
            raise ValueError("sound is 16-bit samples: an even count of bytes")
        samples = array.array("h")
        samples.frombytes(data)
        if struct.pack("=H", 1) != struct.pack("<H", 1):
            samples.byteswap()
        self.pcm.extend(s / 32768.0 for s in samples)
        if len(self.pcm) > BUFFERED_SECONDS * RATE:
            raise ValueError(f"more than {BUFFERED_SECONDS} s of sound is waiting: send it no faster than it is read")

    def run_units(self) -> None:
        while self.opened and self.unit_samples and len(self.pcm) >= self.unit_samples:
            pcm, self.pcm = self.pcm[:self.unit_samples], self.pcm[self.unit_samples:]
            frames, self.frames = self.frames[-FRAMES_A_UNIT:], []
            text, self.text = "".join(self.text), []
            path = Path(self.dir.name) / "unit.bin"
            path.write_bytes(self.words.unit_file(self.svc.tok, pcm, frames, text, self.max_slices))
            unit = self.words.unit(self.svc.tok, self._engine(self.words.unit_words(path)))
            self.unit_samples = unit.pop("samples")
            self.ws.send_json({"type": "unit", "index": self.index, **unit})
            self.index += 1

    def close(self) -> None:
        if self.opened:
            self.opened = False
            try:
                self._engine(self.words.close())
            except Exception:                           # noqa: BLE001 - the engine may be gone; the socket ends either way
                pass
        if self.dir is not None:
            self.dir.cleanup()


def serve_duplex(handler, svc) -> None:
    """The route: the handshake, then the session until either side ends it."""
    ws = upgrade(handler)
    if ws is None:
        return
    handler.connection.settimeout(None)                 # a session is as long as its sound
    session = None
    try:
        if getattr(svc.dialect, "duplex", None) is None:
            raise ValueError("this model runs no duplex session")
        session = Session(svc, ws)
        while True:
            message = ws.recv()
            if message is None:
                return
            kind, data = message
            if kind == "binary":
                if not session.opened:
                    session.open({})
                session.sound(data)
            else:
                try:
                    event = json.loads(data)
                except ValueError:
                    event = None
                if not isinstance(event, dict):
                    raise ValueError("a text message is a JSON object with a type")
                what = event.get("type")
                if what == "session.open":
                    session.open(event)
                elif what == "session.close":
                    return
                elif what == "frame":
                    try:
                        session.frames.append(base64.b64decode(event.get("image") or "", validate=True))
                    except (ValueError, TypeError):
                        raise ValueError("a frame's image is base64") from None
                elif what == "text":
                    if not isinstance(event.get("text"), str):
                        raise ValueError("a text event holds its text")
                    session.text.append(event["text"])
                else:
                    raise ValueError("the message types are session.open, frame, text and session.close")
            session.run_units()
    except Exception as e:                              # noqa: BLE001 - the client hears why, then the socket closes
        print(f"[server] error: duplex session: {e}", flush=True)
        ws.send_json({"type": "error", "message": str(e)})
    finally:
        if session is not None:
            session.close()
        ws.close()
