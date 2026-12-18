"""tests/data/minicpmo/duplex_cases.tsv: what the checkpoint's duplex rules write, unit by unit.

    gen_duplex_cases.py CHECKPOINT_DIR > tests/data/minicpmo/duplex_cases.tsv

StreamDecoder.decode and top_k_top_p_filtering are taken from the checkpoint's utils.py as they stand; the unit's loop is
MiniCPMODuplex.streaming_generate's (modeling_minicpmo.py), its token rules line for line with the speech and the
bookkeeping left out. The rows of logits come from a formula both sides compute (a 96-token vocabulary, a hash of the
session's seed, the row and the token, and a few boosts that steer a unit towards each rule); a draw walks the
distribution in token order at a uniform number, in place of torch.multinomial's own generator."""
import ast, random, sys
from pathlib import Path

import torch
import torch.nn.functional as F

N = 96
IDS = dict(unit_open=80, unit_close=81, listen=82, speak=83, chunk_eos=84, turn_eos=85, chunk_tts_eos=86, tts_bos=87)
TTS_PAD, BAD = 88, [3, 7, 11]
BUDGET = 20

tree = ast.parse(Path(sys.argv[1], "utils.py").read_text(encoding="utf-8"))
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "top_k_top_p_filtering")
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "StreamDecoder")
cls.bases = []
cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "decode"]
ns = {"torch": torch, "F": F, "Literal": __import__("typing").Literal}
exec(compile(ast.Module(body=[fn, cls], type_ignores=[]), "utils.py", "exec"), ns)


def row_logits(seed, row, boosts):
    out = []
    for t in range(N):
        h = (seed * 2654435761 + row * 40503 + t * 2246822519) & 0xFFFFFFFF
        h ^= h >> 15
        h = (h * 2246822519) & 0xFFFFFFFF
        h ^= h >> 13
        out.append((h % 2001 - 1000) / 125.0)
    for r, t, v in boosts:
        if r == row:
            out[t] += v
    return torch.tensor([out], dtype=torch.float32)


class Session:
    """One session of units against the checkpoint's rules."""

    def __init__(self, seed, boosts, rng):
        self.seed, self.boosts, self.rng = seed, boosts, rng
        self.dec = ns["StreamDecoder"]()
        d = self.dec
        d.chunk_eos_id, d.listen_id = IDS["chunk_eos"], 2          # the decoder's own listen_id is the tokenizer's eos: inert
        d.forbidden_token_ids = [TTS_PAD] + BAD + [IDS["chunk_eos"]]
        d.generated_tokens, d.generated_special_tokens, d.special_token_ids, d.context = [], [], [], ""
        d.tokenizer = type("T", (), {"decode": staticmethod(lambda ids: "")})()
        self.rows, self.uniform, self.turn_ended = 0, [], True

    def multinomial(self, probs, num_samples=1):
        p = probs.double().flatten()
        c = torch.cumsum(p, 0)
        total = float(c[-1])
        while True:   # a number that does not sit on an edge of the distribution, so fp32 and double agree on the token
            u = self.rng.random()
            i = int(torch.searchsorted(c, torch.tensor(u * total, dtype=torch.float64), right=True))
            lo = float(c[i - 1]) if i > 0 else 0.0
            if i < len(p) and min(u * total - lo, float(c[i]) - u * total) > 1e-6 * total:
                break
        self.uniform.append(u)
        return torch.tensor([i]).reshape(probs.shape[:-1] + (1,)) if probs.dim() > 1 else torch.tensor([i])

    def next_row(self):
        self.rows += 1
        return row_logits(self.seed, self.rows - 1, self.boosts)

    def unit(self):
        read, text, spoken = [], [], []
        logits = self.next_row()            # the logits after the unit's last input row
        is_listen = end_of_turn = False
        for j in range(BUDGET):
            if j == BUDGET - 1:
                read.append(IDS["chunk_eos"])
                break
            before = len(self.uniform)
            torch.multinomial = self.multinomial
            last = int(self.dec.decode(logits=logits, mode="sampling", temperature=0.7, top_k=100, top_p=0.8, listen_top_k=None,
                                       listen_prob_scale=1.0, text_repetition_penalty=1.05, text_repetition_window_size=512))
            if len(self.uniform) - before == 1:   # the first draw took <|chunk_eos|>: the second number is not used
                self.uniform.append(0.5)
            if last == IDS["listen"] and not self.turn_ended:
                last = IDS["tts_bos"]
            is_listen = last == IDS["listen"]
            if last in (IDS["listen"], IDS["chunk_eos"], IDS["chunk_tts_eos"]):
                read.append(last)
                break
            self.turn_ended = False
            if last != IDS["speak"]:
                text.append(last)
            read.append(last)
            logits = self.next_row()
            end_of_turn = last == IDS["turn_eos"]
            if end_of_turn:
                self.turn_ended = True
            if j != 0:
                spoken.append(last)
        read.append(IDS["unit_close"])
        return read, text, spoken, is_listen, end_of_turn


print("# The duplex session's rules as the checkpoint runs them (StreamDecoder.decode of utils.py, the unit's loop of")
print("# MiniCPMODuplex.streaming_generate), written by port/fixtures/gen_duplex_cases.py. A session: its seed, the boosts")
print("# (row token value) added to the formula's logits, then each unit: the uniform numbers its draws took, the tokens it")
print("# read back, its text, its spoken tokens, listen, end of turn.")
print("ids\t" + "\t".join(f"{k}={v}" for k, v in IDS.items()) + f"\ttts_pad={TTS_PAD}\tbad={','.join(map(str, BAD))}\tvocab={N}\tbudget={BUDGET}")
rng = random.Random(2026)
kinds = set()
for s in range(40):
    seed = rng.randrange(1, 1 << 30)
    boosts = []
    for row in range(160):   # steer some rows towards a rule; most rows speak plain text
        r = rng.random()
        if r < 0.10: boosts.append((row, IDS["listen"], 14.0))
        elif r < 0.18: boosts.append((row, IDS["speak"], 14.0))
        elif r < 0.24: boosts.append((row, IDS["chunk_eos"], 12.0))
        elif r < 0.30: boosts.append((row, IDS["chunk_tts_eos"], 14.0))
        elif r < 0.36: boosts.append((row, IDS["turn_eos"], 14.0))
        elif r < 0.40: boosts.append((row, BAD[0], 30.0))
    if s % 5 == 0:
        boosts = [b for b in boosts if b[1] not in (IDS["listen"], IDS["chunk_eos"], IDS["chunk_tts_eos"])]   # long units: the budget
    sess = Session(seed, boosts, rng)
    units = []
    for _ in range(6):
        before = len(sess.uniform)
        read, text, spoken, listen, eot = sess.unit()
        units.append((sess.uniform[before:], read, text, spoken, listen, eot))
        kinds.add("listen" if listen else "budget" if len(read) == BUDGET + 1 else "eot" if eot else "speak")
        kinds.update(k for k, v in (("tts_bos", IDS["tts_bos"] in read), ("chunk_tts_eos", IDS["chunk_tts_eos"] in read)) if v)
    used = [b for b in boosts if b[0] < sess.rows]
    print(f"session\t{seed}\t" + " ".join(f"{r}:{t}:{v:g}" for r, t, v in used))
    for u, read, text, spoken, listen, eot in units:
        f = lambda xs: ",".join(map(str, xs))
        print("unit\t" + " ".join(repr(x) for x in u) + f"\t{f(read)}\t{f(text)}\t{f(spoken)}\t{int(listen)}\t{int(eot)}")
print("# covered: " + ", ".join(sorted(kinds)), file=sys.stderr)
