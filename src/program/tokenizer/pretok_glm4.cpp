// src/program/tokenizer/pretok_glm4.cpp - the glm4 pre-tokenizer: the text split into the pieces BPE merges.
//
// The splitting rules are those of llama.cpp's LLAMA_VOCAB_PRE_TYPE_CHATGLM4 (src/llama-vocab.cpp, MIT licence; see
// THIRD_PARTY_LICENSES), which tools/tokenizer.py ships as one GLM4_PATTERNS expression. It is
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}
//   | ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// and is done by hand in pretok_letter_words.hpp, the split it shares with qwen2: number runs of up to three digits, the
// contractions spelled with explicit case classes.
//
// Against qwen35 there are three differences, and each one changes real text. A word run is \p{L} alone, so a combining
// mark starts a piece of its own ("e" + U+0301 is "e" then the mark); a number run takes at most three digits, so a long
// run of them is several pieces; and the punctuation class is [^\s\p{L}\p{N}], which holds marks that the qwen35 class
// leaves out. The contractions are spelled with explicit case classes rather than (?i:...).
#include "basalt/program/glm_forms.hpp"
#include "pretok_letter_words.hpp"

namespace basalt::program::tokenizer {

void pretok_glm4(const char* text, size_t size, std::vector<size_t>& ends) { split_letter_words<3, false>(text, size, ends); }

}  // namespace basalt::program::tokenizer
