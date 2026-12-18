"""tests/data/minicpmo/image_plans.tsv: the slice plans the checkpoint's own image processor gives.

    gen_image_plans.py CHECKPOINT_DIR > tests/data/minicpmo/image_plans.tsv

The processor's sizing methods are taken from the checkpoint's processing_minicpmo.py as they stand (its source, not a
transcription) and run over a sweep of picture sizes for max_slice_nums 9 (chat) and 1 (duplex)."""
import ast, math, random, sys
from pathlib import Path

src = Path(sys.argv[1], "processing_minicpmo.py").read_text(encoding="utf-8")
cls = next(n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name == "MiniCPMVImageProcessor")
keep = {"ensure_divide", "find_best_resize", "get_refine_size", "get_sliced_grid"}
cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in keep]
cls.bases = []
ns = {"math": math}
exec(compile(ast.Module(body=[cls], type_ignores=[]), "processing_minicpmo.py", "exec"), ns)
P = ns["MiniCPMVImageProcessor"]()
P.scale_resolution, P.patch_size = 448, 14

sizes = [(1920, 1080), (2560, 1440), (3840, 2160), (1280, 720), (1366, 768), (1024, 768), (800, 600), (640, 480), (448, 448),
         (449, 448), (447, 448), (224, 224), (14, 14), (1, 1), (7, 7), (21, 21), (3000, 100), (100, 3000), (5000, 37), (37, 5000),
         (1080, 1920), (1440, 2560), (2160, 3840), (336, 336), (980, 980), (1344, 1344), (1343, 1345), (896, 448), (448, 896),
         (633, 317), (316, 634), (1200, 1200), (2000, 2000), (4000, 3000), (6000, 4000), (8192, 8192), (15, 9999), (9999, 15)]
rng = random.Random(45)
sizes += [(rng.randint(1, 4200), rng.randint(1, 4200)) for _ in range(420)]
sizes += [(rng.randint(400, 500), rng.randint(400, 500)) for _ in range(80)]   # around the one-slice boundary
print("# The slice plans of MiniCPM-o 4.5's image processor (processing_minicpmo.py of openbmb/MiniCPM-o-4_5), written by")
print("# port/fixtures/gen_image_plans.py: width height max_slice_nums, the overview's size, the grid (0 0: no slices),")
print("# the size the picture is resized to before it is cut.")
print("# w\th\tmax\tow\toh\tcols\trows\trw\trh")
for w, h in sizes:
    for mx in (9, 1):
        grid = P.get_sliced_grid((w, h), mx)
        if grid is None:
            ow, oh = P.find_best_resize((w, h), 448, 14, allow_upscale=True)
            print(f"{w}\t{h}\t{mx}\t{ow}\t{oh}\t0\t0\t0\t0")
        else:
            ow, oh = P.find_best_resize((w, h), 448, 14)
            rw, rh = P.get_refine_size((w, h), grid, 448, 14, allow_upscale=True)
            print(f"{w}\t{h}\t{mx}\t{ow}\t{oh}\t{grid[0]}\t{grid[1]}\t{rw}\t{rh}")
