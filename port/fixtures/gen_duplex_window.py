"""tests/data/minicpmo/duplex_window.tsv: what the checkpoint's "basic" sliding window drops, unit by unit.

    gen_duplex_window.py CHECKPOINT_DIR > tests/data/minicpmo/duplex_window.tsv

StreamDecoder's unit bookkeeping and enforce_window are taken from the checkpoint's utils.py as they stand; the cache is
a length that register_unit_end reads and _drop_tokens_from_cache shortens. A case: the two limits, the prefix, then for
each unit its length and the session's length once the window was enforced."""
import ast, logging, random, sys
from pathlib import Path
from typing import Any, Dict, List, Optional

tree = ast.parse(Path(sys.argv[1], "utils.py").read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StreamDecoder")
keep = {"register_unit_start", "register_unit_end", "register_system_prompt", "_drop_unit", "_drop_next_unit", "enforce_window"}
cls.bases = []
cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in keep]
assert {n.name for n in cls.body} == keep
ns = {"Optional": Optional, "List": List, "Dict": Dict, "Any": Any, "logger": logging.getLogger("checkpoint")}
exec(compile(ast.Module(body=[cls], type_ignores=[]), "utils.py", "exec"), ns)


class Decoder(ns["StreamDecoder"]):
    def __init__(self, high, low):
        self.length = 0
        self._unit_history, self._next_unit_id, self._pending_unit_id, self._pending_unit_start_cache_len = [], 0, None, 0
        self._system_preserve_length, self._window_enabled = 0, True
        self._window_config = type("C", (), {"basic_window_high_tokens": high, "basic_window_low_tokens": low})()
        self._sliding_event_count = self._total_dropped_tokens = self._total_dropped_units = self._position_offset = 0

    def get_cache_length(self):
        return self.length

    def _drop_tokens_from_cache(self, length):
        self.length -= length
        return True


rng = random.Random(20261218)
print("# The duplex session's window as the checkpoint runs it (StreamDecoder.enforce_window of utils.py, the \"basic\" mode),")
print("# written by port/fixtures/gen_duplex_window.py. A case: high, low, the prefix, then per unit length:length-after.")
shapes = [(8000, 6000, (16, 700)), (8000, 6000, (70, 90)), (400, 300, (5, 120)), (100, 100, (1, 60)), (64, 10, (30, 90)), (50, 0, (1, 40))]
for high, low, (a, b) in shapes:
    for _ in range(4):
        d = Decoder(high, low)
        d.length = rng.randint(0, max(1, low // 3)) if rng.random() < 0.8 else rng.randint(low, high + 50)   # some prefixes past the limits
        d.register_system_prompt()
        prefix, out = d.length, []
        for _ in range(rng.randint(40, 120)):
            n = rng.randint(a, b)
            d.register_unit_start()
            d.length += n
            d.register_unit_end("omni")
            d.enforce_window()
            out.append(f"{n}:{d.length}")
        print("\t".join(["case", str(high), str(low), str(prefix)] + out))
