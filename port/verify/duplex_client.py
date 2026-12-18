"""A client of GET /v1/duplex: a WAV file (or the microphone) streamed to a running server at the pace of real time,
the model's units printed as they come.

    duplex_client.py [--url ws://127.0.0.1:8080/v1/duplex] [--system TEXT] [--frame PICTURE] [--key API_KEY] SOUND.wav
    duplex_client.py --mic            (needs the sounddevice package)

SOUND.wav must be 16-bit PCM; it is mixed to mono and resampled to 16 kHz by picking samples (use a 16 kHz file for a
clean test). --frame sends that picture with every second. Run it from the repository root: the framing is the
server's own module."""
import argparse, array, base64, json, socket, sys, threading, time, wave
from urllib.parse import urlsplit

sys.path.insert(0, ".")
from serve.duplex import Socket  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("sound", nargs="?")
ap.add_argument("--url", default="ws://127.0.0.1:8080/v1/duplex")
ap.add_argument("--system")
ap.add_argument("--frame")
ap.add_argument("--key")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mic", action="store_true")
args = ap.parse_args()
if not args.mic and not args.sound:
    ap.error("a WAV file, or --mic")

u = urlsplit(args.url)
sock = socket.create_connection((u.hostname, u.port or 80))
head = [f"GET {u.path or '/'} HTTP/1.1", f"Host: {u.netloc}", "Upgrade: websocket", "Connection: Upgrade",
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==", "Sec-WebSocket-Version: 13"]
if args.key:
    head.append(f"Authorization: Bearer {args.key}")
sock.sendall(("\r\n".join(head) + "\r\n\r\n").encode())
rfile = sock.makefile("rb")
status = rfile.readline().decode().strip()
while rfile.readline().strip():
    pass
if " 101 " not in status:
    sys.exit(f"the server refused the socket: {status}")
ws = Socket(rfile, sock.makefile("wb"), masked=True)


def listen():
    while (m := ws.recv()) is not None:
        e = json.loads(m[1])
        if e["type"] == "unit":
            said = "listens" if e["listen"] else "speaks: " + repr(e["text"]) + (" (end of turn)" if e["end_of_turn"] else "")
            print(f"unit {e['index']:4d}  {e['ms']:5d} ms  {e['length']:6d} positions  {said}", flush=True)
        else:
            print(e, flush=True)


threading.Thread(target=listen, daemon=True).start()
ws.send_json({"type": "session.open", "seed": args.seed, **({"system": args.system} if args.system else {})})
frame = base64.b64encode(open(args.frame, "rb").read()).decode() if args.frame else None


def send(second: bytes):
    if frame:
        ws.send_json({"type": "frame", "image": frame})
    ws.send_binary(second)


if args.mic:
    import sounddevice as sd
    with sd.RawInputStream(samplerate=16000, channels=1, dtype="int16", blocksize=16000) as mic:
        print("listening to the microphone; Ctrl-C ends the session", flush=True)
        try:
            while True:
                send(bytes(mic.read(16000)[0]))
        except KeyboardInterrupt:
            pass
else:
    with wave.open(args.sound, "rb") as w:
        if w.getsampwidth() != 2:
            sys.exit("the WAV file must be 16-bit PCM")
        rate, ch = w.getframerate(), w.getnchannels()
        raw = array.array("h", w.readframes(w.getnframes()))
    mono = [sum(raw[i:i + ch]) // ch for i in range(0, len(raw), ch)]
    pcm = array.array("h", (mono[int(j * rate / 16000)] for j in range(int(len(mono) * 16000 / rate))))
    if sys.byteorder == "big":
        pcm.byteswap()
    start = time.monotonic()
    for k, at in enumerate(range(0, len(pcm), 16000)):
        time.sleep(max(0.0, start + k - time.monotonic()))
        send(pcm[at:at + 16000].tobytes())
    time.sleep(3.0)                                     # the last units' answers
ws.send_json({"type": "session.close"})
time.sleep(0.5)
