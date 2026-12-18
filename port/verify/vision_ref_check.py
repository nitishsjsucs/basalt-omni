"""The CPU reference of the vision modules (minicpmo_vision_ref, from a real pack) against the checkpoint's own modules in
PyTorch (float32, the real weights), picture by picture:

    vision_ref_check.py CHECKPOINT_DIR PACK.basalt path/to/minicpmo_vision_ref [IMAGE ...]

The checkpoint's classes are taken from its files as they stand: SiglipVisionTransformer (modeling_navit_siglip.py), the
Resampler and its sin-cos table (modeling_minicpmo.py), the processor's slicing and patch layout (processing_minicpmo.py).
Without an IMAGE it draws two: one already at the size it is read at (no resize in either path), one screen-sized (the
resizes and the slices too). Needs torch, transformers 4.51, safetensors, numpy and Pillow."""
import ast, importlib.util, json, math, subprocess, sys, tempfile
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors import safe_open
from torch import nn

ckpt, pack, tool = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
cfg = json.load(open(ckpt / "config.json"))


def extract(path, names, ns):
    """The classes and functions `names` of a file of the checkpoint, compiled as they stand into `ns`."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    body = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in body} == set(names), names
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), ns)
    return ns


spec = importlib.util.spec_from_file_location("navit", ckpt / "modeling_navit_siglip.py")
navit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(navit)
rs = extract(ckpt / "modeling_minicpmo.py", {"Resampler", "get_2d_sincos_pos_embed", "get_2d_sincos_pos_embed_from_grid",
                                             "get_1d_sincos_pos_embed_from_grid_new"},
             {"torch": torch, "nn": nn, "np": np, "partial": partial, "math": math, "trunc_normal_": nn.init.trunc_normal_,
              "is_deepspeed_zero3_enabled": lambda: False})
tree = ast.parse((ckpt / "processing_minicpmo.py").read_text(encoding="utf-8"))
proc = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniCPMVImageProcessor")
proc.bases = []
proc.body = [n for n in proc.body if isinstance(n, ast.FunctionDef) and n.name in
             {"ensure_divide", "find_best_resize", "get_refine_size", "split_to_patches", "slice_image", "get_sliced_grid", "reshape_by_patch"}]
pns = {"math": math, "Image": Image, "torch": torch, "np": np}
exec(compile(ast.Module(body=[proc], type_ignores=[]), "processing_minicpmo.py", "exec"), pns)
P = pns["MiniCPMVImageProcessor"]()
P.scale_resolution, P.patch_size = 448, 14

index = json.load(open(ckpt / "model.safetensors.index.json"))["weight_map"]
files = {}


def weights(prefix):
    out = {}
    for name, shard in index.items():
        if name.startswith(prefix):
            f = files.setdefault(shard, safe_open(str(ckpt / shard), framework="pt"))
            out[name[len(prefix):]] = f.get_tensor(name).float()
    return out


vcfg = navit.SiglipVisionConfig(**cfg["vision_config"])
vpm = navit.SiglipVisionTransformer(vcfg)
print("tower:", vpm.load_state_dict(weights("vpm."), strict=True))
resampler = rs["Resampler"](num_queries=cfg["query_num"], embed_dim=cfg["hidden_size"], num_heads=cfg["hidden_size"] // 128,
                            kv_dim=vcfg.hidden_size, adaptive=True)
print("resampler:", resampler.load_state_dict(weights("resampler."), strict=True))
vpm.eval(), resampler.eval()


@torch.no_grad()
def theirs(img, max_slices):
    """The checkpoint's path for one picture: its slices, their patches, the tower and the resampler one picture at a time."""
    source, patches, grid = P.slice_image(img, max_slices, 448, 14)
    pictures = [source] + [p for row in patches for p in row]
    rows, tower = [], None
    for pic in pictures:
        x = (np.asarray(pic, dtype=np.float32) / 255.0 - 0.5) / 0.5
        strip = torch.from_numpy(P.reshape_by_patch(np.ascontiguousarray(x.transpose(2, 0, 1))))[None]
        gh, gw = pic.size[1] // 14, pic.size[0] // 14
        tgt = torch.tensor([[gh, gw]], dtype=torch.int32)
        hid = vpm(strip, patch_attention_mask=torch.ones(1, 1, gh * gw, dtype=torch.bool), tgt_sizes=tgt).last_hidden_state
        tower = hid[0].numpy() if tower is None else tower
        rows.append(resampler(hid, tgt)[0].numpy())
    return np.stack(rows), tower, grid, [p.size for p in pictures]


def draw(w, h, seed):
    """A picture with what a screen holds: flat panels, edges, small text, a gradient."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 255 // max(w - 1, 1)), (yy * 255 // max(h - 1, 1)), ((xx + yy) % 256)], -1).astype(np.uint8)
    im = Image.fromarray(base)
    d = ImageDraw.Draw(im)
    for _ in range(24):
        x0, y0 = int(rng.integers(0, w)), int(rng.integers(0, h))
        x1, y1 = min(w, x0 + int(rng.integers(8, max(9, w // 3)))), min(h, y0 + int(rng.integers(8, max(9, h // 3))))
        d.rectangle([x0, y0, x1, y1], fill=tuple(int(c) for c in rng.integers(0, 256, 3)), outline=(0, 0, 0))
        d.text((x0 + 3, y0 + 3), f"File Edit View {x0}", fill=(255, 255, 255))
    return im


cases = [(Path(p), 9) for p in sys.argv[4:]]
tmp = tempfile.TemporaryDirectory()
if not cases:
    for name, (w, h), mx in (("exact_448", (448, 448), 1), ("screen_1280x720", (1280, 720), 9), ("small_300x200", (300, 200), 9)):
        path = Path(tmp.name, name + ".png")
        draw(w, h, len(name)).save(path)
        cases.append((path, mx))
ok = True
for path, mx in cases:
    img = Image.open(path).convert("RGB")
    want, want_tower, grid, sizes = theirs(img, mx)
    out, tw = Path(tmp.name, "rows.f32"), Path(tmp.name, "tower.f32")
    r = subprocess.run([tool, pack, str(path), str(out), "--max-slices", str(mx), "--tower", str(tw)], capture_output=True, text=True)
    if r.returncode:
        print(r.stdout, r.stderr)
        sys.exit(1)
    got = np.fromfile(out, np.float32).reshape(want.shape)
    got_tower = np.fromfile(tw, np.float32).reshape(want_tower.shape)

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    worst = max(rel(got[i], want[i]) for i in range(len(want)))
    cos = min(float((got[i] * want[i]).sum() / (np.linalg.norm(got[i]) * np.linalg.norm(want[i]))) for i in range(len(want)))
    print(f"{path.name}: {img.size[0]} x {img.size[1]}, grid {grid}, pictures {sizes}")
    print("   " + r.stdout.strip().replace("\n", "\n   "))
    print(f"   the overview's tower rows: relative error {rel(got_tower, want_tower):.2e}; the rows of {len(want)} pictures: worst relative "
          f"error {worst:.2e}, least cosine {cos:.6f}, largest difference {float(np.abs(got - want).max()):.3e} of values up to {float(np.abs(want).max()):.2f}")
    ok = ok and worst < 2e-2 and cos > 0.9995
print("ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
