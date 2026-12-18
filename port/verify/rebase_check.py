"""The key rotation of a dropped range (kv_rebase in src/models/minicpmo/kernels/attn.cu) against the checkpoint's own
realign_rotary_suffix (utils.py, taken as it stands), in float64 on a CPU:

    rebase_check.py CHECKPOINT_DIR

A key cached at position p and moved to p - d must be the key the layer would have written at p - d. The kernel turns
each pair (x_i, x_{i+64}) by the angle d * theta^(-2i/128): x_i c + x_{i+64} s and x_{i+64} c - x_i s. That rule is exact
against the keys written afresh; the checkpoint's own function builds its angles in float32, so it agrees with both only
to that precision. Needs torch."""
import ast, sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

tree = ast.parse(Path(sys.argv[1], "utils.py").read_text(encoding="utf-8"))
names = {"realign_rotary_suffix", "get_rotary_cos_sin", "rotate_half", "apply_rotary_pos_emb", "_get_inv_freq", "get_inv_freq"}
body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
ns = {"torch": torch, "Optional": Optional, "Dict": Dict, "Tuple": Tuple}
exec(compile(ast.Module(body=body, type_ignores=[]), "utils.py", "exec"), ns)

torch.manual_seed(0)
hd, theta, first, count, n = 128, 1e6, 37, 2100, 300
inv = theta ** (-2.0 * torch.arange(hd // 2, dtype=torch.float64) / hd)


def rotate(x, pos):   # the layer's rotation at `pos`: pairs (i, i + 64)
    ang = pos.double()[:, None] * inv[None, :]
    c, s = ang.cos(), ang.sin()
    a, b = x[..., : hd // 2], x[..., hd // 2:]
    return torch.cat([a * c - b * s, b * c + a * s], -1)


raw = torch.randn(n, hd, dtype=torch.float64)                         # the normed keys before rotation
old = torch.arange(first + count, first + count + n)
new = old - count
cached = rotate(raw, old)
# the checkpoint: keys [batch, heads, positions, hd]
theirs = ns["realign_rotary_suffix"](cached[None, None], old, new, rope_theta=theta)[0, 0]
# the kernel's rule: every pair turned by -count positions
ang = float(count) * inv
c, s = ang.cos(), ang.sin()
a, b = cached[..., : hd // 2], cached[..., hd // 2:]
ours = torch.cat([a * c + b * s, b * c - a * s], -1)
fresh = rotate(raw, new)
e1 = float((ours - theirs).abs().max())
e2 = float((ours - fresh).abs().max())
e3 = float((theirs - fresh).abs().max())
print(f"the kernel's rule against the keys written afresh at the new positions: {e2:.2e}; the checkpoint's realign_rotary_suffix "
      f"against the same: {e3:.2e} (its float32 angles); the two rules apart: {e1:.2e}")
ok = e2 < 1e-9 and e1 < 2e-3 and e3 < 2e-3
print("ok" if ok else "FAILED")
sys.exit(0 if ok else 1)
