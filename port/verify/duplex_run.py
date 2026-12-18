"""A sound file played to a duplex session on the card (needs the GPU), with the text read back:

    duplex_run.py PACK.basalt SOUND.wav path/to/minicpmo_duplex_run [--system TEXT] [tool options: --frame FILE ...]

Writes the session's system turn as the checkpoint's MiniCPMODuplex.prepare does (<|im_start|>system\\n TEXT <|im_end|>,
"Streaming Omni Conversation." by default), runs the tool, and prints each unit with the ids it wrote as text. Run it
from the repository root."""
import json, subprocess, sys

sys.path.insert(0, "tools")
import tokenizer as T  # noqa: E402
from model_file import ModelFile  # noqa: E402

pack, sound, tool, rest = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
system = "Streaming Omni Conversation."
if "--system" in rest:
    i = rest.index("--system")
    system = rest[i + 1]
    del rest[i:i + 2]
tk = T.Tokenizer.from_metadata(json.loads(ModelFile(pack).read("meta"))["gguf_kv"])
prefix = tk.encode("<|im_start|>system\n" + system + "<|im_end|>", parse_special=True)
proc = subprocess.Popen([tool, pack, sound, ",".join(map(str, prefix))] + rest, stdout=subprocess.PIPE, text=True)
for line in proc.stdout:
    line = line.rstrip("\n")
    words = dict(w.split("=", 1) for w in line.split() if "=" in w)
    if line.startswith("unit ") and words.get("text", "-") != "-":
        line += "  | " + repr(tk.decode([int(t) for t in words["text"].split(",")]))
    print(line, flush=True)
sys.exit(proc.wait())
