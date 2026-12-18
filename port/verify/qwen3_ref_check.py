"""The reference maths of tests/models/minicpmo/model_ref_test.cpp (ported line by line to NumPy, float64) against
Hugging Face transformers' Qwen3ForCausalLM on a tiny random model with head width 128, in float64."""
import math
import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

torch.manual_seed(0)
cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=192, num_hidden_layers=3, num_attention_heads=4,
                  num_key_value_heads=2, head_dim=128, rms_norm_eps=1e-6, rope_theta=1e6, max_position_embeddings=512,
                  tie_word_embeddings=False, attention_bias=False, hidden_act="silu")
m = Qwen3ForCausalLM(cfg).double().eval()
with torch.no_grad():   # weights away from the initial ones, the norms away from 1
    for n, p in m.named_parameters():
        if "norm" in n:
            p.copy_(1.0 + 0.3 * torch.randn_like(p))
        else:
            p.copy_(0.2 * torch.randn_like(p))
sd = {k: v.numpy() for k, v in m.state_dict().items()}
T = 40
tok = torch.randint(0, cfg.vocab_size, (1, T))
with torch.no_grad():
    out = m(tok, output_hidden_states=True)
hf_logits = out.logits[0].numpy()
hf_last_hidden = out.hidden_states[-1][0].numpy()


F32 = False   # transformers' RMS norm reads its input in float32, whatever the model's dtype


def rms_norm(x, w, eps):
    if F32:
        h = torch.from_numpy(np.ascontiguousarray(x)).to(torch.float32)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
        return np.asarray(w) * h.to(torch.float64).numpy()
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def ref(maths):
    E, hd, nh, nkv = cfg.hidden_size, cfg.head_dim, cfg.num_attention_heads, cfg.num_key_value_heads
    G, eps = nh // nkv, cfg.rms_norm_eps
    div = maths.get("score_div", math.sqrt(hd))
    x = sd["model.embed_tokens.weight"][tok[0].numpy()].copy()
    pos = np.arange(T)
    if maths.get("float32_tables"):   # transformers builds the angles and their cos and sin in float32
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.int64).to(dtype=torch.float) / hd))
        ang = torch.arange(T).float()[:, None] * inv[None, :]
        c, s = ang.cos().double().numpy(), ang.sin().double().numpy()
    else:
        f = cfg.rope_theta ** (-2.0 * np.arange(hd // 2) / hd)
        ang = pos[:, None] * f[None, :]
        c, s = np.cos(ang), np.sin(ang)

    def head_rows(v, w, norm, rotate):   # [T][heads][hd]
        y = rms_norm(v, w, eps) if norm else v
        if not rotate:
            return y
        a, b = y[..., : hd // 2], y[..., hd // 2:]
        return np.concatenate([a * c[:, None, :] - b * s[:, None, :], b * c[:, None, :] + a * s[:, None, :]], -1)

    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}."
        n = rms_norm(x, sd[p + "input_layernorm.weight"], eps)
        q = (n @ sd[p + "self_attn.q_proj.weight"].T).reshape(T, nh, hd)
        k = (n @ sd[p + "self_attn.k_proj.weight"].T).reshape(T, nkv, hd)
        v = (n @ sd[p + "self_attn.v_proj.weight"].T).reshape(T, nkv, hd)
        q = head_rows(q, sd[p + "self_attn.q_norm.weight"], True, True)
        k = head_rows(k, sd[p + "self_attn.k_norm.weight"], True, True)
        if maths.get("v_normed"):
            v = head_rows(v, 1.0, True, False)
        att = np.zeros((T, nh, hd))
        for t in range(T):
            for hq in range(nh):
                h = hq // G
                sc = (k[: t + 1, h] @ q[t, hq]) / div
                pr = np.exp(sc - sc.max())
                att[t, hq] = (pr / pr.sum()) @ v[: t + 1, h]
        x = x + att.reshape(T, nh * hd) @ sd[p + "self_attn.o_proj.weight"].T
        n = rms_norm(x, sd[p + "post_attention_layernorm.weight"], eps)
        g = n @ sd[p + "mlp.gate_proj.weight"].T
        u = n @ sd[p + "mlp.up_proj.weight"].T
        x = x + (g / (1.0 + np.exp(-g)) * u) @ sd[p + "mlp.down_proj.weight"].T
    xn = rms_norm(x, sd["model.norm.weight"], eps)
    return xn, xn @ sd["lm_head.weight"].T


xn, logits = ref({})
err = np.abs(logits - hf_logits).max() / np.abs(hf_logits).max()
errh = np.abs(xn - hf_last_hidden).max() / np.abs(hf_last_hidden).max()
print(f"the reference's maths against transformers {__import__('transformers').__version__} Qwen3ForCausalLM (float64):")
print(f"  logits, max relative error            {err:.3e}")
print(f"  hidden_states[-1] is the final norm   {errh:.3e}")
for name, mk in (("v normed", {"v_normed": True}), ("no attention scale", {"score_div": 1.0}), ("the scale twice", {"score_div": float(cfg.head_dim)})):
    _, wrong = ref(mk)
    print(f"  a mistake ('{name}') is far:           {np.abs(wrong - hf_logits).max() / np.abs(hf_logits).max():.3e}")
F32 = True
xn32, logits32 = ref({"float32_tables": True})
err32 = np.abs(logits32 - hf_logits).max() / np.abs(hf_logits).max()
print(f"  with the norms and the rotary tables in float32, as transformers computes them: {err32:.3e}")
assert err < 1e-5 and errh < 1e-5 and err32 < 1e-12
print("ok")
