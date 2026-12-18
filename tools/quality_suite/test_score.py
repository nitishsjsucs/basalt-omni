"""Tests for tools/quality_suite: the scorer's KLD, top-1 and PPL on a toy reference with known values, the Basalt rows
reader, the role masks (Gemma 4, Qwen4, Qwen3), the smoke slice and MiniCPM-o's language model written as a checkpoint of
its own. CPU only; vLLM is not needed."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import minicpmo_llm  # noqa: E402
import score  # noqa: E402

# Two conversations: BOS plus assistant tokens (roles 0 1 1 1 and 0 1 1). Rows exist where the next token has a role.
TOKENS = np.array([2, 10, 11, 12, 2, 10, 13], dtype=np.int32)
ROLES = np.array([0, 1, 1, 1, 0, 1, 1], dtype=np.uint8)
CONV_OFF = np.array([0, 4, 7], dtype=np.int64)
ROWS = [0, 1, 2, 4, 5]          # global positions of the rows (distribution over token i+1)
REF_P = (0.6, 0.3)              # stored probabilities of ids 10 and 11; leftover 0.1
REF_ID = (10, 11)


def write_reference(path):
    n = len(TOKENS)
    row_off = np.zeros(n + 1, dtype=np.int64)
    for i in range(n):
        row_off[i + 1] = row_off[i] + (2 if i in ROWS else 0)
    topk_ids = np.array(REF_ID * len(ROWS), dtype=np.int32)
    topk_lp = np.log(np.array(REF_P * len(ROWS))).astype(np.float32)
    leftover = np.zeros(n, dtype=np.float32)
    leftover[ROWS] = 0.1
    save_file(dict(tokens=TOKENS, roles=ROLES, conv_off=CONV_OFF, row_off=row_off, topk_ids=topk_ids, topk_lp=topk_lp,
                   leftover=leftover), str(path))


def write_test_bin(path, test_p, test_left, top1):
    """llama_project's output: per row k float log-probs, the leftover, the argmax (int32)."""
    out = bytearray()
    for p, left, t in zip(test_p, test_left, top1):
        out += np.log(np.array(p, dtype=np.float64)).astype(np.float32).tobytes()
        out += np.float32(left).tobytes() + np.int32(t).tobytes()
    Path(path).write_bytes(bytes(out))


def kld(p, left_p, q, left_q):
    p, q = np.array(p), np.array(q)
    return float((p * np.log(p / q)).sum() + left_p * np.log(left_p / left_q))


class ScorerTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.ref = Path(self.dir.name) / "ref.safetensors"
        write_reference(self.ref)

    def tearDown(self):
        self.dir.cleanup()

    def stats(self, d, boot=50):
        pr = score.per_row(d)
        out, info = score.summarize(d, pr, d["role"] == 1, boot)
        return pr, out, info

    def test_basalt_refuses_a_later_target_mismatch_for_text_and_binary(self):
        for binary in (0, 16):
            with self.subTest(binary=binary):
                path = Path(self.dir.name) / "conv.out"
                if binary:
                    lp = np.zeros(binary, dtype=np.float32).tobytes()
                    path.write_bytes(b"".join(np.int64(i).tobytes() + np.int32(t).tobytes() + lp
                                              for i, t in enumerate((10, 99, 12))))
                else:
                    path.write_text("0 10 0 0 10:-1\n1 99 0 0 10:-1\n2 12 0 0 10:-1\n")
                with self.assertRaisesRegex(ValueError, r"conversation 0.*position 1 has target 99, expected 11"):
                    score.load_basalt(self.ref, [path], binary=binary, sel=[0])

    def test_basalt_refuses_incomplete_binary_and_duplicate_positions(self):
        path = Path(self.dir.name) / "conv.out"
        path.write_bytes(b"partial")
        with self.assertRaisesRegex(ValueError, "incomplete binary record"):
            score.load_basalt(self.ref, [path], binary=16, sel=[0])
        path.write_text("0 10 0 0 10:-1\n0 10 0 0 10:-1\n")
        with self.assertRaisesRegex(ValueError, "duplicate position 0"):
            score.load_basalt(self.ref, [path], sel=[0])

    def test_basalt_detects_target_indices(self):
        path = Path(self.dir.name) / "conv.out"
        path.write_text("1 10 0 0 10:-1\n2 11 0 0 10:-1\n3 12 0 0 10:-1\n")
        data = score.load_basalt(self.ref, [path], sel=[0])
        self.assertEqual(data["rows"].tolist(), [0, 1, 2])

    def test_basalt_requires_an_explicit_position_when_both_match(self):
        ref = load_file(str(self.ref))
        ref["tokens"][:4] = 10
        save_file(ref, str(self.ref))
        path = Path(self.dir.name) / "conv.out"
        path.write_text("".join(f"{i} 10 0 0 10:-1 11:-2\n" for i in range(4)))
        with self.assertRaisesRegex(ValueError, "ambiguous positions"):
            score.load_basalt(self.ref, [path], sel=[0])
        for position in ("source", "target"):
            with self.subTest(position=position):
                data = score.load_basalt(self.ref, [path], sel=[0], position=position)
                self.assertEqual(data["rows"].tolist(), [0, 1, 2])

    def test_identical_model_has_zero_kld_and_full_top1(self):
        test = Path(self.dir.name) / "same.bin"
        write_test_bin(test, [REF_P] * 5, [0.1] * 5, [10] * 5)
        pr, out, info = self.stats(score.load(str(self.ref), str(test)))
        self.assertEqual(info["n_rows"], 5)
        self.assertEqual(info["n_convs"], 2)
        self.assertAlmostEqual(out["KLD"][0], 0.0, places=6)
        self.assertAlmostEqual(out["top1"][0], 1.0)
        self.assertAlmostEqual(out["ppl_ratio"][0], 1.0, places=6)

    def test_known_kld_top1_and_ppl_ratio(self):
        q = [(0.5, 0.3)] * 3 + [(0.6, 0.25)] * 2   # leftovers 0.2 and 0.15
        left = [0.2] * 3 + [0.15] * 2
        top1 = [10, 10, 11, 10, 10]                 # reference top is id 10: 4 of 5 agree
        test = Path(self.dir.name) / "q.bin"
        write_test_bin(test, q, left, top1)
        pr, out, info = self.stats(score.load(str(self.ref), str(test)))
        want = [kld(REF_P, 0.1, a, b) for a, b in zip(q, left)]
        np.testing.assert_allclose(pr["kld"], want, rtol=1e-5)
        self.assertAlmostEqual(out["KLD"][0], float(np.mean(want)), places=6)
        self.assertAlmostEqual(out["top1"][0], 0.8)
        # targets are 10, 11, 12, 10, 13: rows 0 and 3 (id 10) and row 1 (id 11) are inside the stored ids
        self.assertEqual(list(pr["has"]), [True, True, False, True, False])
        want_ln = (np.log(0.6 / 0.5) + np.log(0.3 / 0.3) + np.log(0.6 / 0.6)) / 3
        self.assertAlmostEqual(out["ln_ppl_ratio"][0], float(want_ln), places=6)
        self.assertAlmostEqual(out["ppl_ratio"][0], float(np.exp(want_ln)), places=6)
        self.assertAlmostEqual(pr["dp"][0], 0.5 - 0.6, places=6)

    def test_paired_difference_is_exact(self):
        a, b = Path(self.dir.name) / "a.bin", Path(self.dir.name) / "b.bin"
        write_test_bin(a, [(0.5, 0.3)] * 5, [0.2] * 5, [10] * 5)
        write_test_bin(b, [(0.55, 0.3)] * 5, [0.15] * 5, [10, 10, 10, 11, 11])
        dA, dB = score.load(str(self.ref), str(a)), score.load(str(self.ref), str(b))
        mask = dA["role"] == 1
        res = score.paired(dA, score.per_row(dA), dB, score.per_row(dB), mask, 50)
        self.assertAlmostEqual(res["KLD"]["diff"], res["KLD"]["A"] - res["KLD"]["B"], places=9)
        self.assertAlmostEqual(res["top1"]["A"], 1.0)
        self.assertAlmostEqual(res["top1"]["B"], 0.6)

    def test_paired_mode_reads_both_builds_as_basalt_rows(self):
        def write(name, q):   # per row ((id, p), (id, p)), the likeliest first; one file per conversation
            files = []
            for c, rows in enumerate([[0, 1, 2], [3, 4]]):
                f = Path(self.dir.name) / f"{name}_{c}.txt"
                f.write_text("".join(f"{ROWS[r] - int(CONV_OFF[c])} {int(TOKENS[ROWS[r] + 1])} 0.0 0.0 "
                                     + " ".join(f"{i}:{np.log(p):.9f}" for i, p in q[r]) + "\n" for r in rows))
                files.append(str(f))
            return files
        a = write("a", [((10, 0.5), (11, 0.3))] * 5)
        b = write("b", [((10, 0.55), (11, 0.3))] * 3 + [((11, 0.5), (10, 0.35))] * 2)   # B's top is id 11 in conversation 1
        ka, kb0, kb1 = kld(REF_P, 0.1, (0.5, 0.3), 0.2), kld(REF_P, 0.1, (0.55, 0.3), 0.15), kld(REF_P, 0.1, (0.35, 0.5), 0.15)
        out = Path(self.dir.name) / "out.json"
        for extra, n, kb, top1_b in (([], 2, (3 * kb0 + 2 * kb1) / 5, 0.6), (["--smoke"], 1, kb0, 1.0)):   # smoke: conversation 0
            with self.subTest(extra=extra):
                r = subprocess.run([sys.executable, str(Path(score.__file__)), str(self.ref), "--basalt", *a[:n], "--basalt2", *b[:n],
                                    "--boot", "50", "--json", str(out), *extra], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                res = json.loads(out.read_text())["paired"]
                self.assertAlmostEqual(res["KLD"]["A"], ka, places=6)
                self.assertAlmostEqual(res["KLD"]["B"], kb, places=6)
                self.assertAlmostEqual(res["KLD"]["diff"], ka - kb, places=6)
                self.assertAlmostEqual(res["top1"]["A"], 1.0)
                self.assertAlmostEqual(res["top1"]["B"], top1_b)

    def test_basalt_target_below_test_topk(self):
        path = Path(self.dir.name) / "conv_0.txt"
        lines = [f"{i} {target} {np.log(prob):.9f} 0 99:{np.log(0.4):.9f} 11:{np.log(0.35):.9f}"
                 for i, (target, prob) in enumerate([(10, 0.01), (11, 0.35), (12, 0.01)])]
        path.write_text("\n".join(lines) + "\n")
        d = score.load_basalt(str(self.ref), [path], sel=[0])
        pr = score.per_row(d)
        self.assertAlmostEqual(pr["kld"][0], kld(REF_P, 0.1, (0.01, 0.35), 0.64), places=6)
        self.assertAlmostEqual(pr["nllq"][0], -np.log(0.01), places=6)
        np.testing.assert_allclose(np.exp(d["tlp"][::2]), [0.01, 0.35, 0.35], rtol=1e-6)
        self.assertEqual(d["ttop1"].tolist(), [99] * 3)
        self.assertEqual(pr["has"].tolist(), [True, True, False])

    def test_basalt_rows_match_the_binary_path(self):
        q = [(0.5, 0.3)] * 3 + [(0.6, 0.25)] * 2
        left = [0.2] * 3 + [0.15] * 2
        test = Path(self.dir.name) / "q.bin"
        write_test_bin(test, q, left, [10] * 5)
        want = score.per_row(score.load(str(self.ref), str(test)))["kld"]
        files = []
        for c, rows in enumerate([[0, 1, 2], [3, 4]]):
            f = Path(self.dir.name) / f"conv_{c}.txt"
            lines = []
            for r in rows:
                pos = ROWS[r] - int(CONV_OFF[c])
                target = int(TOKENS[ROWS[r] + 1])
                lp = np.log(np.array(q[r]))
                # pos target lp_target lse id:lp ... (the likeliest first)
                lines.append(f"{pos} {target} 0.0 0.0 10:{lp[0]:.9f} 11:{lp[1]:.9f} 99:-9.0")
            f.write_text("\n".join(lines) + "\n")
            files.append(str(f))
        d = score.load_basalt(str(self.ref), files)
        got = score.per_row(d)
        # a Basalt row's leftover is 1 - sum p over the reference ids, so it equals the test's leftover above
        np.testing.assert_allclose(got["kld"], want, rtol=1e-5)
        self.assertEqual(list(d["ttop1"]), [10] * 5)

    def named(self, d, convs):
        """basalt_score.py's files for `convs` in d: conv_N.txt, the reference's own probabilities on every row."""
        d.mkdir(exist_ok=True)
        files = []
        for c in convs:
            f = d / f"conv_{c:04d}.txt"
            f.write_text("".join(f"{r - int(CONV_OFF[c])} {int(TOKENS[r + 1])} 0.0 0.0 10:{np.log(0.6):.9f} 11:{np.log(0.3):.9f}\n"
                                 for r in ROWS if CONV_OFF[c] <= r < CONV_OFF[c + 1]))
            files.append(str(f))
        return files

    def test_named_files_select_their_conversations_in_any_order(self):
        # basalt_score.py skipped conversation 0 (too long): conv_0001.txt alone scores conversation 1
        one = self.named(Path(self.dir.name) / "a", [1])
        self.assertEqual(score.load_basalt(str(self.ref), one)["rows"].tolist(), [4, 5])
        both = self.named(Path(self.dir.name) / "b", [1, 0])
        d = score.load_basalt(str(self.ref), both)
        self.assertEqual(d["rows"].tolist(), ROWS)
        self.assertAlmostEqual(self.stats(d)[1]["KLD"][0], 0.0, places=6)

    def test_named_files_must_cover_the_selection(self):
        one = self.named(Path(self.dir.name) / "a", [1])
        with self.assertRaisesRegex(ValueError, r"missing \[0\], not selected \[1\]"):
            score.load_basalt(str(self.ref), one, sel=[0])
        twice = one + [str(Path(self.dir.name) / "conv_1.txt")]
        Path(twice[1]).write_text(Path(one[0]).read_text())
        with self.assertRaisesRegex(ValueError, "conversation 1 has more than one file"):
            score.load_basalt(str(self.ref), twice)

    def test_paired_runs_of_different_conversations_are_refused(self):
        a, b = self.named(Path(self.dir.name) / "a", [0, 1]), self.named(Path(self.dir.name) / "b", [1])
        r = subprocess.run([sys.executable, str(Path(score.__file__)), str(self.ref), "--basalt", *a, "--basalt2", *b, "--boot", "50"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("A and B cover different conversations (2 and 1)", r.stderr)
        r = subprocess.run([sys.executable, str(Path(score.__file__)), str(self.ref), "--basalt", *b, "--basalt2", *b, "--boot", "50"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("rows=2 conversations=1", r.stdout)
        self.assertIn("note: scoring the 1 of 2 conversations the files name", r.stderr)

    def test_smoke_paired_reads_test2_on_the_slice(self):
        # the smoke slice of the toy reference is conversation 0 (rows 0, 1, 2); both files cover only those rows
        a, b, out = Path(self.dir.name) / "a.bin", Path(self.dir.name) / "b.bin", Path(self.dir.name) / "out.json"
        write_test_bin(a, [(0.5, 0.3)] * 3, [0.2] * 3, [10] * 3)
        write_test_bin(b, [(0.55, 0.3)] * 3, [0.15] * 3, [10, 10, 11])
        r = subprocess.run([sys.executable, str(Path(score.__file__)), str(self.ref), str(a), "--test2", str(b), "--smoke",
                            "--boot", "50", "--json", str(out)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        res = json.loads(out.read_text())
        self.assertEqual(res["single"]["info"]["n_rows"], 3)
        self.assertAlmostEqual(res["paired"]["top1"]["A"], 1.0)
        self.assertAlmostEqual(res["paired"]["top1"]["B"], 2 / 3)


class RolesTest(unittest.TestCase):
    S = {"<|turn>": 1, "<turn|>": 2, "<|channel>": 3, "<channel|>": 4, "<|tool_response>": 5, "<tool_response|>": 6, "<bos>": 7}
    MODEL = 50

    def test_assistant_span_and_tool_response(self):
        S = self.S
        # bos, user turn, model turn with the empty thought header, text, tool stop token, injected response, text, end of turn
        ids = [S["<bos>"], S["<|turn>"], 40, 41, 42, S["<turn|>"], 43, S["<|turn>"], self.MODEL, 43, S["<|channel>"], 44, S["<channel|>"],
               60, 61, S["<|tool_response>"], 70, 71, S["<tool_response|>"], 62, S["<turn|>"]]
        roles = common.token_roles(ids, S, self.MODEL).tolist()
        self.assertEqual(roles[0], 0)
        self.assertTrue(all(r == 2 for r in roles[1:13]))   # user turn, template and the empty thought header
        self.assertEqual(roles[13:16], [1, 1, 1])             # text and the generated tool-response stop token
        self.assertEqual(roles[16:19], [2, 2, 2])             # the injected response
        self.assertEqual(roles[19:], [1, 1])                  # text and the end of turn

    def test_qwen4_assistant_spans_tool_call_and_tool_turn(self):
        Q = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4, "<tool_call>": 5, "<|endoftext|>": 6}
        A, NL, TC_CLOSE = 50, 9, 8
        # system and user turns, assistant turn with the prefilled empty think block, text, a tool call and its <|im_end|>,
        # the tool turn, a second assistant turn
        ids = [1, 40, NL, 41, 2, NL, 1, 42, NL, 43, 2, NL, 1, A, NL, 3, 4, 60, Q["<tool_call>"], 61, TC_CLOSE, 2, NL,
               1, 44, NL, 70, NL, 2, NL, 1, A, NL, 3, 4, 62, 2, NL]
        roles = common.qwen4_roles(ids, Q, A).tolist()
        self.assertTrue(all(r == 2 for r in roles[:17]))       # system, user, the assistant header and the empty think block
        self.assertEqual(roles[17:22], [1] * 5)                # text, the tool call and the <|im_end|> that hands over
        self.assertTrue(all(r == 2 for r in roles[22:35]))     # newline, the tool turn, the next header and think block
        self.assertEqual(roles[35:37], [1, 1])                 # text and the end of turn
        self.assertEqual(roles[37], 2)                         # the newline after <|im_end|>

    def test_qwen3_blank_line_after_the_think_block_is_the_templates(self):
        Q = {"<|im_start|>": 1, "<|im_end|>": 2, "<think>": 3, "</think>": 4, "<tool_call>": 5, "<|endoftext|>": 6}
        A, NL, NL2 = 50, 9, 10
        # a user turn, the assistant header with "<think>\n\n</think>\n\n", then the reply, which itself starts with a blank line
        ids = [1, 42, NL, 43, 2, NL, 1, A, NL, 3, NL2, 4, NL2, NL2, 60, 2, NL]
        self.assertEqual(common.qwen4_roles(ids, Q, A, [NL2]).tolist(), [2] * 13 + [1, 1, 1] + [2])
        self.assertEqual(common.qwen4_roles(ids, Q, A).tolist(), [2] * 12 + [1, 1, 1, 1] + [2])

    def test_qwen3_turns_after_a_reply_come_from_the_template(self):
        def render(messages):   # the turns of a Qwen3 template, thinking off
            out = ""
            for i, m in enumerate(messages):
                if m["role"] == "tool":
                    out += ("<|im_start|>user" if messages[i - 1]["role"] != "tool" else "") + "\n<tool_response>\n" + m["content"] + "\n</tool_response>"
                    out += "<|im_end|>\n" if i + 1 == len(messages) or messages[i + 1]["role"] != "tool" else ""
                else:
                    out += "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n"
            return out + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        head = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        self.assertEqual(common.chatml_next_turn_text(render, "user", "And then?"), "\n<|im_start|>user\nAnd then?<|im_end|>\n" + head)
        self.assertEqual(common.chatml_next_turn_text(render, "tool", '{"t": 21}'),
                         '\n<|im_start|>user\n<tool_response>\n{"t": 21}\n</tool_response><|im_end|>\n' + head)
        with self.assertRaises(SystemExit):
            common.chatml_next_turn_text(lambda m: "no turn end", "user", "x")

    def test_qwen3_is_a_family_and_a_whole_minicpmo_checkpoint_is_sent_to_its_exporter(self):
        with tempfile.TemporaryDirectory() as d:
            for mt, want in (("qwen3", "qwen3"), ("qwen4", "qwen4"), ("gemma4_text", "gemma4")):
                Path(d, "config.json").write_text(json.dumps({"model_type": mt}))
                self.assertEqual(common.chat_family(d), want)
            Path(d, "config.json").write_text(json.dumps({"model_type": "minicpmo"}))
            with self.assertRaises(SystemExit) as e:
                common.chat_family(d)
            self.assertIn("minicpmo_llm.py", str(e.exception))

    def test_smoke_slice(self):
        off = np.cumsum([0] + [100] * 41 + [6000])             # 42 conversations, the last one long
        self.assertEqual(common.smoke_convs(off), [0, 20, 40])
        self.assertEqual(common.smoke_convs(off, stride=20, max_len=50), [])


class MiniCPMoLlmTest(unittest.TestCase):
    """minicpmo_llm.py: the llm.* tensors of a MiniCPM-o checkpoint as a Qwen3 text checkpoint."""
    CONFIG = {"model_type": "minicpmo", "architectures": ["MiniCPMO"], "vocab_size": 11, "hidden_size": 4, "intermediate_size": 8,
              "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 2, "hidden_act": "silu",
              "max_position_embeddings": 64, "initializer_range": 0.02, "rms_norm_eps": 1e-6, "use_cache": True,
              "tie_word_embeddings": False, "rope_theta": 1000000, "rope_scaling": None, "attention_bias": False,
              "use_sliding_window": False, "sliding_window": None, "max_window_layers": 1, "attention_dropout": 0.0,
              "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "bfloat16", "transformers_version": "4.51.0",
              "vision_config": {"hidden_size": 3}, "auto_map": {"AutoModel": "modeling_minicpmo.MiniCPMO"}}

    def checkpoint(self, d):
        rng = np.random.default_rng(3)
        t = lambda *shape: rng.standard_normal(shape).astype(np.float16)
        shards = {"model-00001-of-00002.safetensors": {"apm.conv1.weight": t(3, 2), "llm.model.embed_tokens.weight": t(11, 4),
                                                       "llm.model.layers.0.self_attn.q_norm.weight": t(2)},
                  "model-00002-of-00002.safetensors": {"llm.lm_head.weight": t(11, 4), "vpm.embeddings.position_embedding.weight": t(5, 3),
                                                       "llm.model.norm.weight": t(4), "tts.emb_text.weight": t(6, 2)}}
        index = {}
        for name, tensors in shards.items():
            save_file(tensors, str(Path(d, name)))
            index.update({k: name for k in tensors})
        Path(d, "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}))
        Path(d, "config.json").write_text(json.dumps(self.CONFIG))
        Path(d, "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "MiniCPMOTokenizerFast", "chat_template": "T",
                                                                 "auto_map": {"AutoTokenizer": ["x", "y"]}, "eos_token": "<|im_end|>"}))
        for name in minicpmo_llm.TOKENIZER_FILES + ("generation_config.json",):
            Path(d, name).write_text(json.dumps({"file": name}))
        return shards

    def test_the_language_model_alone_under_its_own_names(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            shards = self.checkpoint(src)
            n, total = minicpmo_llm.export(src, dst)
            want = {k[4:]: v for tensors in shards.values() for k, v in tensors.items() if k.startswith("llm.")}
            self.assertEqual((n, total), (len(want), sum(v.nbytes for v in want.values())))
            self.assertEqual(len(want), 4)
            index = json.loads(Path(dst, "model.safetensors.index.json").read_text())
            self.assertEqual(sorted(index["weight_map"]), sorted(want))
            self.assertEqual(index["metadata"]["total_size"], total)
            got = {}
            for name in sorted(set(index["weight_map"].values())):
                part = load_file(str(Path(dst, name)))
                self.assertTrue(all(index["weight_map"][k] == name for k in part))
                got.update(part)
            self.assertEqual(sorted(got), sorted(want))
            for k, v in want.items():
                self.assertEqual(got[k].dtype, v.dtype)
                self.assertEqual(got[k].tobytes(), v.tobytes(), k)
            cfg = json.loads(Path(dst, "config.json").read_text())
            self.assertEqual((cfg["model_type"], cfg["architectures"]), ("qwen3", ["Qwen3ForCausalLM"]))
            self.assertEqual({k: cfg[k] for k in minicpmo_llm.CONFIG_KEYS}, {k: self.CONFIG[k] for k in minicpmo_llm.CONFIG_KEYS})
            self.assertFalse({"vision_config", "auto_map"} & set(cfg))
            tk = json.loads(Path(dst, "tokenizer_config.json").read_text())
            self.assertEqual((tk["tokenizer_class"], tk["chat_template"], tk["eos_token"]), ("Qwen2TokenizerFast", "T", "<|im_end|>"))
            self.assertNotIn("auto_map", tk)
            for name in minicpmo_llm.TOKENIZER_FILES + ("generation_config.json",):
                self.assertEqual(Path(dst, name).read_text(), Path(src, name).read_text())
            self.assertEqual(common.chat_family(dst), "qwen3")

    def test_pointers_and_other_checkpoints_are_refused(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            self.checkpoint(src)
            Path(src, "model-00002-of-00002.safetensors").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
            with self.assertRaises(SystemExit) as e:
                minicpmo_llm.export(src, dst)
            self.assertIn("git-lfs pointer", str(e.exception))
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            self.checkpoint(src)
            Path(src, "config.json").write_text(json.dumps(dict(self.CONFIG, model_type="qwen3")))
            with self.assertRaises(SystemExit):
                minicpmo_llm.export(src, dst)


if __name__ == "__main__":
    unittest.main()
