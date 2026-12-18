// src/program/tokenizer/pretok_qwen2.cpp - the qwen2 pre-tokenizer: the text split into the pieces BPE merges.
//
// The split of the Qwen2 and Qwen3 vocabularies' tokenizer.json (llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN2):
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// done by hand in pretok_letter_words.hpp, the split it shares with glm4: one digit a piece, the contractions under
// Unicode case folding. Against qwen35 a word run is \p{L} alone, so a combining mark ends a word and joins the
// punctuation run after it. The text is split as it arrives: the checkpoint's NFC normalizer is not applied here.
#include "basalt/program/qwen_forms.hpp"
#include "pretok_letter_words.hpp"

namespace basalt::program::tokenizer {

void pretok_qwen2(const char* text, size_t size, std::vector<size_t>& ends) { split_letter_words<1, true>(text, size, ends); }

}  // namespace basalt::program::tokenizer
