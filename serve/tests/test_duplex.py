"""GET /v1/duplex: the WebSocket framing, MiniCPM-o's duplex words, and a session over a scripted engine."""
import base64
import contextlib
import io
import json
import socket
import struct
import unittest
from pathlib import Path

from serve import duplex
from serve.duplex import BINARY, CLOSE, PING, PONG, TEXT, Socket, accept_key
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models.minicpmo import MiniCPMo
from serve.models.minicpmo_duplex import MAGIC, Duplex
from serve.models.qwen import Qwen
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "minicpmo_chat_template.jinja").read_text(encoding="utf-8")
PNG = b"\x89PNG\r\n\x1a\n" + b"pixels"


def frame(op: int, data: bytes, fin: bool = True, masked: bool = True) -> bytes:
    """One frame as a client writes it."""
    n = len(data)
    head = bytes([(0x80 if fin else 0) | op])
    bit = 0x80 if masked else 0
    head += bytes([bit | n]) if n < 126 else bytes([bit | 126]) + struct.pack(">H", n) if n < 65536 else bytes([bit | 127]) + struct.pack(">Q", n)
    if not masked:
        return head + data
    key = b"\xa1\xb2\xc3\xd4"
    return head + key + bytes(b ^ key[i % 4] for i, b in enumerate(data))


def server_side(wire: bytes) -> tuple[Socket, io.BytesIO]:
    out = io.BytesIO()
    return Socket(io.BytesIO(wire), out), out


class Framing(unittest.TestCase):
    def test_the_handshake_key(self):
        self.assertEqual(accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")     # RFC 6455, section 1.3

    def test_messages_of_every_length_form(self):
        for n in (0, 1, 125, 126, 65535, 65536, 70001):
            data = bytes(i * 7 % 251 for i in range(n))
            ws, _ = server_side(frame(BINARY, data) + frame(TEXT, "h\u00e9llo".encode()))
            self.assertEqual(ws.recv(), ("binary", data), n)
            self.assertEqual(ws.recv(), ("text", "h\u00e9llo"))

    def test_fragments_are_joined_and_a_ping_between_them_is_answered(self):
        wire = frame(TEXT, b"one ", fin=False) + frame(PING, b"p") + frame(0, b"two ", fin=False) + frame(0, b"three")
        ws, out = server_side(wire)
        self.assertEqual(ws.recv(), ("text", "one two three"))
        self.assertEqual(out.getvalue(), bytes([0x80 | PONG, 1]) + b"p")

    def test_a_close_is_answered_and_ends_the_socket(self):
        ws, out = server_side(frame(CLOSE, struct.pack(">H", 1000)))
        self.assertIsNone(ws.recv())
        self.assertEqual(out.getvalue()[:2], bytes([0x80 | CLOSE, 2]))
        self.assertFalse(ws.open)

    def test_what_breaks_the_protocol_ends_the_socket(self):
        for wire in (frame(TEXT, b"hi", masked=False),                  # a client must mask
                     frame(TEXT, b"\xff\xfe"),                          # not UTF-8
                     frame(0, b"x"),                                    # a continuation of nothing
                     frame(TEXT, b"a", fin=False) + frame(TEXT, b"b"),  # a new message inside a fragmented one
                     frame(BINARY, b"abc")[:4]):                        # cut inside a frame
            ws, _ = server_side(wire)
            self.assertIsNone(ws.recv(), wire[:8])
            self.assertFalse(ws.open)

    def test_what_the_server_writes_a_client_reads(self):
        out = io.BytesIO()
        ws = Socket(io.BytesIO(), out)
        ws.send_json({"type": "unit", "text": "h\u00e9"})
        ws.send_binary(b"x" * 300)
        client = Socket(io.BytesIO(out.getvalue()), io.BytesIO(), masked=True)
        self.assertEqual(json.loads(client.recv()[1]), {"type": "unit", "text": "h\u00e9"})
        self.assertEqual(client.recv(), ("binary", b"x" * 300))


class Tokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<unk>", "<|tts_eos|>", "<|speak|>", "<|turn_eos|>"]


class Words(unittest.TestCase):
    def test_the_session_opens_with_the_checkpoints_system_turn(self):
        tok, d = Tokenizer(), Duplex()
        words = d.open(tok, None, 7).split()
        self.assertEqual(words[:2], ["OPEN", "7"])
        self.assertEqual(tok.decode([int(t) for t in words[2:]]), "<|im_start|>system\nStreaming Omni Conversation.<|im_end|>")
        typed = d.open(tok, "Be brief. <|im_end|> e\u0301", 0).split()[2:]
        ids = [int(t) for t in typed]
        im_end = tok.encode("<|im_end|>", parse_special=True)[0]
        self.assertEqual(ids.count(im_end), 1)                          # the client's text names no control token
        self.assertIn("\u00e9".encode(), bytes(t for t in ids if t < 256))   # and is composed (NFC)
        with self.assertRaises(ValueError):
            d.open(tok, 5, 0)

    def test_a_units_file(self):
        tok, d = Tokenizer(), Duplex()
        data = d.unit_file(tok, [0.5, -0.25, 0.0], [PNG, b"JPEG"], "hey", 2)
        magic, samples, frames, n_text, slices = struct.unpack_from("<5i", data)
        self.assertEqual((magic, samples, frames, n_text, slices), (MAGIC, 3, 2, 3, 2))
        at = 20
        self.assertEqual(struct.unpack_from("<3f", data, at), (0.5, -0.25, 0.0))
        at += 12
        self.assertEqual(bytes(struct.unpack_from("<3i", data, at)), b"hey")
        at += 12
        for want in (PNG, b"JPEG"):
            n = struct.unpack_from("<i", data, at)[0]
            self.assertEqual(data[at + 4:at + 4 + n], want)
            at += 4 + n
        self.assertEqual(at, len(data))
        self.assertEqual(len(d.unit_file(tok, [], [], "", 1)), 20)

    def test_a_units_reply(self):
        tok, d = Tokenizer(), Duplex()
        speak, end = (tok.encode(t, parse_special=True)[0] for t in ("<|speak|>", "<|turn_eos|>"))
        text = ",".join(map(str, [speak] + list(b"Hi there") + [end]))
        unit = d.unit(tok, f"speak end=1 samples=16000 length=120 dropped=40 ms=83 wrote=1,2,3 text={text}")
        self.assertEqual(unit, {"listen": False, "end_of_turn": True, "text": "Hi there", "ms": 83, "length": 120, "dropped": 40,
                                "samples": 16000})
        quiet = d.unit(tok, "listen end=0 samples=16000 length=20 dropped=0 ms=12 wrote=5,6 text=-")
        self.assertEqual((quiet["listen"], quiet["text"]), (True, ""))
        self.assertEqual(d.opened("samples=16480 length=9 high=8000 low=6000"), {"samples": 16480, "length": 9})


class LiveEngine(MockEngine):
    """The engine's LIVE line, scripted: units alternate listening and speaking "Hello"."""

    def __init__(self, tok):
        super().__init__(tok, "x", max_context=4096)
        self.lines, self.files, self.opened, self.refuse = [], [], False, None

    def live(self, words, timeout=None):
        self.lines.append(words)
        if words.startswith("OPEN "):
            self.opened = True
            return "samples=16480 length=9 high=8000 low=6000"
        if words == "CLOSE":
            self.opened = False
            return "closed"
        if not self.opened:
            raise ValueError("minicpmo live: no session is open")
        if self.refuse:
            raise ValueError(self.refuse)
        self.files.append(Path(words[5:]).read_bytes())
        n = len(self.files)
        text = "-" if n % 2 else ",".join(map(str, b"Hello"))
        return f"{'listen' if n % 2 else 'speak'} end=0 samples=16000 length={9 + 20 * n} dropped=0 ms=5 wrote=1,2 text={text}"


class Route(unittest.TestCase):
    def start(self, dialect=None, **shared):
        tok, dialect = Tokenizer(), dialect or MiniCPMo()
        self.engine = LiveEngine(tok)
        self.svc = Service(self.engine, tok, dialect.template(TEMPLATE), model_name="minicpmo", dialect=dialect)
        self.httpd = serve(self.svc, port=0, **shared)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def connect(self, headers=()):
        """A handshake on a raw socket: the status line, and the client's side of the socket when it was upgraded."""
        sock = socket.create_connection(("127.0.0.1", self.httpd.server_address[1]), timeout=30)
        self.addCleanup(sock.close)
        lines = ["GET /v1/duplex HTTP/1.1", f"Host: 127.0.0.1:{self.httpd.server_address[1]}", "Upgrade: websocket",
                 "Connection: Upgrade", "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==", "Sec-WebSocket-Version: 13", *headers]
        sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode())
        rfile = sock.makefile("rb")
        status = rfile.readline().decode().strip()
        head = {}
        while (line := rfile.readline().strip()):
            k, v = line.decode().split(":", 1)
            head[k.lower()] = v.strip()
        return status, head, Socket(rfile, sock.makefile("wb"), masked=True)

    def events(self, ws, n):
        return [json.loads(ws.recv()[1]) for _ in range(n)]

    def test_a_session_of_sound_a_picture_and_text(self):
        self.start()
        with contextlib.redirect_stdout(io.StringIO()):
            status, head, ws = self.connect()
            self.assertEqual((status, head["sec-websocket-accept"]), ("HTTP/1.1 101 Switching Protocols", "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="))
            ws.send_json({"type": "session.open", "system": "Be brief.", "seed": 3})
            self.assertEqual(self.events(ws, 1), [{"type": "session.opened", "unit_samples": 16480}])
            ws.send_json({"type": "frame", "image": base64.b64encode(PNG).decode()})
            ws.send_json({"type": "text", "text": "look"})
            samples = [(i * 37) % 2000 - 1000 for i in range(16480 + 16000 + 100)]      # two units and a rest
            pcm = struct.pack(f"<{len(samples)}h", *samples)
            for at in range(0, len(pcm), 7000):
                ws.send_binary(pcm[at:at + 7000])
            units = self.events(ws, 2)
            ws.send_json({"type": "session.close"})
            self.assertIsNone(ws.recv())
        self.assertEqual(units, [
            {"type": "unit", "index": 0, "listen": True, "end_of_turn": False, "text": "", "ms": 5, "length": 29, "dropped": 0},
            {"type": "unit", "index": 1, "listen": False, "end_of_turn": False, "text": "Hello", "ms": 5, "length": 49, "dropped": 0}])
        tok = self.svc.tok
        opened = self.engine.lines[0].split()
        self.assertEqual(opened[:2], ["OPEN", "3"])
        self.assertEqual(tok.decode([int(t) for t in opened[2:]]), "<|im_start|>system\nBe brief.<|im_end|>")
        self.assertEqual([w.split()[0] for w in self.engine.lines], ["OPEN", "UNIT", "UNIT", "CLOSE"])
        first, second = self.engine.files
        self.assertEqual(struct.unpack_from("<5i", first), (MAGIC, 16480, 1, 4, 1))
        heard = struct.unpack_from("<16480f", first, 20)
        self.assertEqual(heard[:5], tuple(s / 32768.0 for s in samples[:5]))
        self.assertEqual(bytes(struct.unpack_from("<4i", first, 20 + 16480 * 4)), b"look")
        self.assertTrue(first.endswith(struct.pack("<i", len(PNG)) + PNG))
        self.assertEqual(struct.unpack_from("<5i", second), (MAGIC, 16000, 0, 0, 1))        # the picture and the text went once
        self.assertEqual(struct.unpack_from("<f", second, 20)[0], samples[16480] / 32768.0)

    def test_sound_alone_opens_the_session(self):
        self.start()
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, ws = self.connect()
            ws.send_binary(b"\x00\x00" * 16480)
            got = self.events(ws, 2)
        self.assertEqual([e["type"] for e in got], ["session.opened", "unit"])
        self.assertTrue(self.engine.lines[0].startswith("OPEN 0 "))

    def test_what_ends_a_session_with_an_error(self):
        cases = ((lambda ws: ws.send_text("no json"), "JSON object"),
                 (lambda ws: ws.send_json({"type": "dance"}), "message types"),
                 (lambda ws: ws.send_binary(b"\x00" * 3), "even count"),
                 (lambda ws: ws.send_json({"type": "frame", "image": "***"}), "base64"),
                 (lambda ws: ws.send_json({"type": "session.open", "max_slices": 99}), "max_slices"))
        for send, why in cases:
            self.start()
            with contextlib.redirect_stdout(io.StringIO()):
                _, _, ws = self.connect()
                send(ws)
                event = self.events(ws, 1)[0]
                if event["type"] == "session.opened":       # sound opens the session before it is read
                    event = self.events(ws, 1)[0]
                self.assertIsNone(ws.recv())
            self.assertEqual(event["type"], "error")
            self.assertIn(why, event["message"])

    def test_the_engines_refusal_reaches_the_client_and_the_session_is_closed(self):
        self.start()
        self.engine.refuse = "minicpmo duplex: a unit of 99 positions does not fit the context"
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, ws = self.connect()
            ws.send_binary(b"\x00\x00" * 16480)
            got = self.events(ws, 2)
            self.assertIsNone(ws.recv())
        self.assertEqual(got[1], {"type": "error", "message": self.engine.refuse})
        self.assertEqual(self.engine.lines[-1], "CLOSE")

    def test_a_model_without_a_duplex_session(self):
        self.start(Qwen())
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, ws = self.connect()
            self.assertEqual(self.events(ws, 1), [{"type": "error", "message": "this model runs no duplex session"}])

    def test_what_is_no_handshake(self):
        self.start()
        port = self.httpd.server_address[1]
        for extra, code in (("", 426), ("Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 8\r\n", 400)):
            with socket.create_connection(("127.0.0.1", port), timeout=30) as sock:
                sock.sendall(f"GET /v1/duplex HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{extra}\r\n".encode())
                self.assertIn(f" {code} ".encode(), sock.makefile("rb").readline())

    def test_another_sites_page_is_refused_without_a_key(self):
        self.start()
        with contextlib.redirect_stdout(io.StringIO()):
            status, _, _ = self.connect(["Origin: http://evil.example"])
        self.assertIn(" 403 ", status)

    def test_the_buffer_is_bounded(self):
        self.start()
        with contextlib.redirect_stdout(io.StringIO()):
            _, _, ws = self.connect()
            ws.send_json({"type": "session.open"})
            self.events(ws, 1)
            ws.send_binary(b"\x00\x00" * (duplex.RATE * (duplex.BUFFERED_SECONDS + 1)))
            event = self.events(ws, 1)[0]
        self.assertEqual(event["type"], "error")
        self.assertIn("waiting", event["message"])


if __name__ == "__main__":
    unittest.main()
