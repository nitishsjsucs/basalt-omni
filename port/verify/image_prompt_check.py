"""The prompt the server lays for a picture against the checkpoint's own (no GPU):

    image_prompt_check.py CHECKPOINT_DIR PACK.basalt

The checkpoint's processor writes a picture as <image_id>N</image_id><image> 64 x <unk> </image> and its slices, a slice
row a line. The server writes the id and one placeholder, expanded to the rows of the block the engine's encoder returns
(src/models/minicpmo/vision/plan.hpp), which holds the wrapper tokens' own embedding rows at their places. So the two
prompts must be the same ids once the checkpoint's wrappers, and the line feed between two slice rows, stand as
placeholders. Needs tokenizers; run it from the repository root."""
import ast, json, math, sys
from pathlib import Path

sys.path.insert(0, "tools")
sys.path.insert(0, ".")
import tokenizer as T  # noqa: E402
from model_file import ModelFile  # noqa: E402
from serve.models.minicpmo import MiniCPMo  # noqa: E402
from tokenizers import Tokenizer as HF  # noqa: E402

ck = Path(sys.argv[1])
tree = ast.parse((ck / "processing_minicpmo.py").read_text(encoding="utf-8"))
proc = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniCPMVImageProcessor")
proc.bases = []
proc.body = [n for n in proc.body if isinstance(n, ast.FunctionDef) and n.name in
             {"get_sliced_grid", "get_grid_placeholder", "get_image_id_placeholder", "get_slice_image_placeholder"}]
ns = {"math": math}
exec(compile(ast.Module(body=[proc], type_ignores=[]), "processing_minicpmo.py", "exec"), ns)
P = ns["MiniCPMVImageProcessor"]()
P.scale_resolution, P.patch_size, P.max_slice_nums, P.use_image_id, P.image_feature_size, P.slice_mode = 448, 14, 9, True, 64, True
P.im_start_token, P.im_end_token, P.slice_start_token, P.slice_end_token = "<image>", "</image>", "<slice>", "</slice>"
P.unk_token, P.im_id_start, P.im_id_end = "<unk>", "<image_id>", "</image_id>"
hf = HF.from_file(str(ck / "tokenizer.json"))
kv = json.loads(ModelFile(sys.argv[2]).read("meta"))["gguf_kv"]
tk = T.Tokenizer.from_metadata(kv)
d = MiniCPMo()
tpl = d.template(kv["tokenizer.chat_template"])
pad, start = tk.encode(d.image_pad, parse_special=True)[0], tk.encode(d.image_start, parse_special=True)[0]
V = {k: kv[f"minicpmo.vision.{k}_token_id"] for k in ("image_start", "image_end", "slice_start", "slice_end", "newline")}
ok = True
for sizes in ([(1920, 1080)], [(300, 200)], [(448, 448), (2560, 1440)], [(1000, 3000), (640, 480), (3840, 2160)]):
    # the checkpoint: chat() joins a message's parts as lines; the processor replaces each picture's tag
    ref_user = "\n".join([P.get_slice_image_placeholder(s, i) for i, s in enumerate(sizes)] + ["What is on these?"])
    ref = hf.encode("<|im_start|>user\n" + ref_user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False).ids
    masked = [pad if t in (V["image_start"], V["image_end"], V["slice_start"], V["slice_end"]) or
              (t == V["newline"] and ref[i - 1] == V["slice_end"] and ref[i + 1] == V["slice_start"]) else t for i, t in enumerate(ref)]
    # the server: the dialect's rendering, each placeholder after an image id expanded to its block's rows
    blocks = []
    for w, h in sizes:
        grid = P.get_sliced_grid((w, h), 9)
        cols, rows = grid if grid else (0, 0)
        blocks.append((1 + cols * rows) * 66 + (rows - 1 if rows > 1 else 0))        # ImagePlan::block_rows
    parts = [{"type": "image", "source": "x"} for _ in sizes] + [{"type": "text", "text": "What is on these?"}]
    ids = tk.encode(tpl.render([{"role": "user", "content": parts}], enable_thinking=False), parse_special=True)
    ours, k = [], 0
    for j, t in enumerate(ids):
        if t == pad and ids[j - 1] == start:
            ours += [pad] * blocks[k]
            k += 1
        else:
            ours.append(t)
    same = masked == ours and k == len(sizes)
    ok = ok and same
    print(f"{sizes}: {len(ref)} tokens, blocks {blocks}: {'the same ids' if same else 'DIFFERENT'}")
print("ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
