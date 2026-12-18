"""The prompt the server lays for a sound clip against the checkpoint's own (no GPU):

    audio_prompt_check.py CHECKPOINT_DIR PACK.basalt

The checkpoint's chat() joins a message's parts as lines, writes a clip as <|audio_start|>, one <unk> per row
(get_audio_placeholder, not chunked) and <|audio_end|>, and renders its template with use_tts_template and thinking off.
The server writes one placeholder between the two tokens and expands it to the rows the engine's encoder returns, so the
two prompts must be the same ids when the encoder returns the checkpoint's count. Needs tokenizers and jinja2; run it from
the repository root."""
import ast, json, math, sys
from pathlib import Path

sys.path.insert(0, "tools")
sys.path.insert(0, ".")
import tokenizer as T  # noqa: E402
from jinja2.sandbox import ImmutableSandboxedEnvironment  # noqa: E402
from model_file import ModelFile  # noqa: E402
from serve.models.minicpmo import MiniCPMo  # noqa: E402
from tokenizers import Tokenizer as HF  # noqa: E402

ck = Path(sys.argv[1])
tree = ast.parse((ck / "processing_minicpmo.py").read_text(encoding="utf-8"))
proc = next(n for n in tree.body if isinstance(n, ast.ClassDef) and any(
    isinstance(f, ast.FunctionDef) and f.name == "get_audio_placeholder" for f in n.body))
proc.bases = []
proc.body = [n for n in proc.body if isinstance(n, ast.FunctionDef) and n.name == "get_audio_placeholder"]
ns = {"math": math}
exec(compile(ast.Module(body=[proc], type_ignores=[]), "processing_minicpmo.py", "exec"), ns)
P = ns[proc.name]()
P.pool_step = 5
P.audio_processor = type("A", (), {"hop_length": 160})()
P.tokenizer = type("K", (), {"audio_start": "<|audio_start|>", "audio_end": "<|audio_end|>"})()
template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
    json.load(open(ck / "tokenizer_config.json", encoding="utf-8"))["chat_template"])
hf = HF.from_file(str(ck / "tokenizer.json"))
kv = json.loads(ModelFile(sys.argv[2]).read("meta"))["gguf_kv"]
tk = T.Tokenizer.from_metadata(kv)
d = MiniCPMo()
tpl = d.template(kv["tokenizer.chat_template"])
pad, start = tk.encode(d.image_pad, parse_special=True)[0], tk.encode(d.audio_start, parse_special=True)[0]
ok = True
for seconds in ([1.0], [3.21], [41.7], [0.5, 12.34]):
    lens = [int(s * 16000) for s in seconds]
    # the checkpoint: every clip's placeholder a line of the message, then the question
    ref_user = "\n".join([P.get_audio_placeholder(n, chunk_input=False) for n in lens] + ["What was said?"])
    ref = hf.encode(template.render(messages=[{"role": "user", "content": ref_user}], add_generation_prompt=True, use_tts_template=True,
                                    enable_thinking=False), add_special_tokens=False).ids
    # the server: the dialect's rendering, each placeholder after <|audio_start|> expanded to the encoder's rows
    # AudioReference::encode_sound: a clip cut every 30 s, each piece a row per 5 encoder frames
    rows = [sum(((math.ceil(min(480000, n - at) / 160) - 1) // 2 + 1) // 5 for at in range(0, n, 480000)) for n in lens]
    parts = [{"type": "audio", "source": "x"} for _ in lens] + [{"type": "text", "text": "What was said?"}]
    ids = tk.encode(tpl.render([{"role": "user", "content": parts}]), parse_special=True)
    ours, k = [], 0
    for j, t in enumerate(ids):
        if t == pad and ids[j - 1] == start:
            ours += [pad] * rows[k]
            k += 1
        else:
            ours.append(t)
    same = ref == ours and k == len(lens)
    ok = ok and same
    print(f"{seconds} s: {len(ref)} tokens, rows {rows}: {'the same ids' if same else 'DIFFERENT'}")
print("ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
