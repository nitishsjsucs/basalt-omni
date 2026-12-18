"""Shared helpers for quality suite v2: the chat family of a checkpoint, token roles from its chat markup (Gemma 4, Qwen4,
Qwen3), reference-file IO."""
import json, os
import numpy as np

# role codes per token: 0 = BOS/none, 1 = assistant (generated, scored headline), 2 = user/system/template/tool-response
ROLE_ASSISTANT, ROLE_OTHER = 1, 2


def special_ids(tok):
    n = ["<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|tool_response>", "<tool_response|>", "<bos>"]
    return {k: tok.convert_tokens_to_ids(k) for k in n}


def token_roles(ids, S, model_id):
    """Role per token. Assistant span: after "<|turn> model \\n" (and an optional "<|channel>...<channel|>"
    empty-thought header) up to and including "<turn|>". Tool-response blocks inside an assistant turn are
    role 2 (they are fed by the harness, not generated). Everything else (except BOS) is role 2."""
    roles = np.full(len(ids), ROLE_OTHER, dtype=np.uint8)
    i, n = 0, len(ids)
    while i < n:
        if ids[i] == S["<bos>"]:
            roles[i] = 0
        if ids[i] == S["<|turn>"] and i + 1 < n and ids[i + 1] == model_id:
            j = i + 2
            if j < n and ids[j] != S["<|channel>"]:
                j += 1  # the newline after the role name
            elif j < n:
                pass
            # newline token follows "model"; then optional empty thought header
            j = i + 3 if (i + 2 < n) else n
            if j < n and ids[j] == S["<|channel>"]:
                while j < n and ids[j] != S["<channel|>"]:
                    j += 1
                j += 1
            in_tool = False
            while j < n:
                t = ids[j]
                if t == S["<|tool_response>"] and not in_tool:
                    roles[j] = ROLE_ASSISTANT  # generated stop token that triggers the tool
                    in_tool = True
                    j += 1
                    continue
                if in_tool:
                    roles[j] = ROLE_OTHER
                    if t == S["<tool_response|>"]:
                        in_tool = False
                    j += 1
                    continue
                roles[j] = ROLE_ASSISTANT
                j += 1
                if t == S["<turn|>"]:
                    break
            i = j
            continue
        i += 1
    return roles


def chat_family(model_dir):
    """The chat markup a checkpoint uses, from its config.json model_type: "gemma4", "qwen4" or "qwen3" (a Qwen3 text
    checkpoint: MiniCPM-o 4.5's language model as minicpmo_llm.py writes it)."""
    mt = json.load(open(os.path.join(model_dir, "config.json"))).get("model_type", "")
    for fam in ("gemma4", "qwen4", "qwen3"):
        if mt.startswith(fam): return fam
    if mt == "minicpmo":
        raise SystemExit(f"{model_dir}: a MiniCPM-o checkpoint; a reference is built from its language model alone: "
                         f"write that with tools/quality_suite/minicpmo_llm.py and pass its directory")
    raise SystemExit(f"{model_dir}: model_type {mt!r} has no chat markup in tools/quality_suite (Gemma 4, Qwen4 and Qwen3 do)")


def qwen4_special_ids(tok):
    n = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "<|endoftext|>"]
    return {k: tok.convert_tokens_to_ids(k) for k in n}


def qwen4_roles(ids, S, assistant_id, lead=()):
    """Role per token for Qwen4's chat encoding, and for Qwen3's ChatML. Assistant span: after "<|im_start|> assistant \n"
    and the prefilled think block ("<think></think>" with thinking off; `lead`: the ids the template writes after it, Qwen3's
    blank line) up to and including "<|im_end|>"; a tool call ("<tool_call>" ... "</tool_call>") is generated text and the
    "<|im_end|>" after it is the stop that hands over to the tool. Tool results are a turn of their own
    ("<|im_start|>tool", or for Qwen3 a user turn of "<tool_response>" blocks), role 2 like the system and user turns and
    the newline after each "<|im_end|>"."""
    roles = np.full(len(ids), ROLE_OTHER, dtype=np.uint8)
    i, n = 0, len(ids)
    while i < n:
        if ids[i] == S["<|im_start|>"] and i + 1 < n and ids[i + 1] == assistant_id:
            j = i + 3  # role name and newline
            if j < n and ids[j] == S["<think>"]:
                while j < n and ids[j] != S["</think>"]:
                    j += 1
                j += 1
                if lead and list(ids[j:j + len(lead)]) == list(lead):
                    j += len(lead)
            while j < n:
                roles[j] = ROLE_ASSISTANT
                j += 1
                if ids[j - 1] == S["<|im_end|>"]:
                    break
            i = j
            continue
        i += 1
    return roles


def chatml_next_turn_text(render, role, content):
    """What follows a Qwen3 assistant turn's "<|im_end|>": the newline, a user turn (role "user") or a tool result (role
    "tool", which the template writes as a user turn of "<tool_response>"), and the next assistant header with its empty
    think block. Read off the checkpoint's own template: `render(messages)` renders it with the generation prompt,
    thinking off."""
    reply = "\x01reply\x01"
    full = render([{"role": "user", "content": "q"}, {"role": "assistant", "content": reply}, {"role": role, "content": content}])
    end = reply + "<|im_end|>"
    if full.count(end) != 1: raise SystemExit("the chat template does not end an assistant turn with <|im_end|>")
    return full[full.index(end) + len(end):]


def chat_roles(family, tok):
    """roles(ids) for a checkpoint's chat family (token_roles for Gemma 4, qwen4_roles for Qwen4 and Qwen3)."""
    if family == "qwen4":
        S, aid = qwen4_special_ids(tok), tok.tokenize_segment("assistant")[0]
        return lambda ids: qwen4_roles(ids, S, aid)
    if family == "qwen3":   # the generation prompt ends "<think>\n\n</think>\n\n": the blank line is the template's
        S, aid = qwen4_special_ids(tok), tok.encode("assistant", add_special_tokens=False)[0]
        lead = tok.encode("\n\n", add_special_tokens=False)
        return lambda ids: qwen4_roles(ids, S, aid, lead)
    S, model_id = special_ids(tok), tok.encode("model", add_special_tokens=False)[0]
    return lambda ids: token_roles(ids, S, model_id)


def smoke_convs(conv_off, stride=20, max_len=5000):
    """--smoke: a fixed deterministic slice of the corpus, every `stride`-th conversation shorter than max_len tokens
    (the corpus is ordered chat, code, reasoning, multilingual, tools, long, so this mixes the kinds)."""
    n = len(conv_off) - 1
    return [c for c in range(n) if c % stride == 0 and conv_off[c + 1] - conv_off[c] < max_len]
