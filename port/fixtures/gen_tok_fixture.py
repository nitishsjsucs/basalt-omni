# Ground truth for the MiniCPM-o 4.5 tokenizer, from Hugging Face `tokenizers` on the model's own tokenizer.json.
import json, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1]).compile()
texts = [
    "Hello, world!",
    "I'm sure it's fine; they'll've DON'T we'RE",
    "The year 2026 and 1234567890, 3.14159 and 1,000,000.",
    "  leading spaces\tand\ttabs  \n\n\nthree newlines   \n trailing  ",
    "line1\r\nline2\rline3\n",
    "中文分词测试，包含标点。日本語のテキストも。한국어 텍스트",
    "café naïve é̂ combining marks Z͑ͫ̓",          # combining marks: where the qwen2 and qwen35 splits differ
    "สวัสดี नमस्ते السلام",  # Thai, Devanagari, Arabic (marks inside words)
    "emoji 🙂🚀 and symbols ©®™ ±×÷ → ≤≥ ∑∫",
    "def f(x):\n    return x**2  # comment\n\nprint(f(3))",
    "{\"name\": \"task_start\", \"arguments\": {\"x\": 512, \"y\": 384}}",
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<unit><image><unk></image><|listen|></unit><unit><|speak|>ok<|chunk_eos|></unit><|turn_eos|><|tts_bos|><|tts_eos|>",
    "click 512 384; type \"hello\"; key ctrl+s; scroll -3",
    "ÀÉÎÕÜ àéîõü ß ø Ð þ Ł ł İ ı ǅ ǆ",
    "a b c​d﻿e",          # no-break space, em space, zero-width space, BOM
    "",
    " ",
    "\n",
    "x" * 70,
]
out = []
for t in texts:
    e = tok.encode(t, add_special_tokens=False)
    out.append({"text": t, "ids": [int(i) for i in e.ids]})
json.dump({"source": "openbmb/MiniCPM-o-4_5 tokenizer.json sha256 6d55eb34389b8c87403763cc1d80447d91c85c7cd39cd5e3c0dc2d49edad989d", "cases": out}, open(sys.argv[2], "w"), ensure_ascii=True, indent=1)
print(len(out), "cases;", sum(len(c["ids"]) for c in out), "ids")
