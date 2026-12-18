// src/program/tokenizer/pretok_letter_words.hpp - the split the glm4 and qwen2 pre-tokenizers share: the expression
//   <contraction>|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,D}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// done by hand, without backtracking, scanning the UTF-8 bytes in a single pass and returning each piece's end byte
// offset. A word run is \p{L} alone, so a combining mark starts a piece of its own, and the punctuation class
// [^\s\p{L}\p{N}] holds the marks. The two differ in the digits a number run takes (D) and in how the contraction
// is spelled: with explicit case classes ('[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]), or as
// (?i:'s|'t|'re|'ve|'m|'ll|'d), whose case folding is Unicode's: U+017F (long s) folds to s, the one character beside
// the ASCII letters that folds to a letter of the list.
#pragma once

#include "unicode_flags.hpp"

namespace basalt::program::tokenizer {

/// kDigits: the most digits of a number run. kFold: the contraction matches under Unicode case folding.
template <int kDigits, bool kFold>
inline void split_letter_words(const char* text, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size == 0) return;
    if (ends.capacity() < size / 4 + 16) ends.reserve(size / 4 + 16);
    const uint8_t* s = (const uint8_t*) text;
    const uint16_t* table = cpt_flag_table();
    // The classes of the expression: a word run is letters only, and everything that is neither whitespace, letter nor
    // number (marks included) is punctuation.
    constexpr uint16_t kNotPunct = kWhitespace | kLetter | kNumber;

    size_t prev_end = 0;
    auto add = [&](size_t end) {
        if (end > prev_end) ends.push_back(end);
        prev_end = end;
    };

    for (size_t pos = 0; pos < size;) {
        const DecodedCp cur = peek_cp(s, size, table, pos);

        // the contraction
        if (cur.cp == '\'' && cur.next < size) {
            const uint32_t c1 = ascii_lower(s[cur.next]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos = cur.next + 1;
                add(pos);
                continue;
            }
            if (kFold && cur.next + 1 < size && s[cur.next] == 0xC5 && s[cur.next + 1] == 0xBF) {   // U+017F
                pos = cur.next + 2;
                add(pos);
                continue;
            }
            if (cur.next + 1 < size) {
                const uint32_t c2 = ascii_lower(s[cur.next + 1]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos = cur.next + 2;
                    add(pos);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if (!(cur.cp == '\r' || cur.cp == '\n' || (cur.fl & kNumber))) {
            size_t run = 0;
            if (cur.fl & kLetter) {
                run = cur.next;
            } else {
                size_t nxt_end = 0;
                if (peek_flags(s, size, table, cur.next, nxt_end) & kLetter) run = nxt_end;
            }
            if (run != 0) {
                pos = run;
                while (pos < size) {
                    size_t next = 0;
                    if (!(peek_flags(s, size, table, pos, next) & kLetter)) break;
                    pos = next;
                }
                add(pos);
                continue;
            }
        }

        // \p{N}{1,kDigits}
        if (cur.fl & kNumber) {
            pos = cur.next;
            for (int run = 1; run < kDigits && pos < size; ++run) {
                size_t next = 0;
                if (!(peek_flags(s, size, table, pos, next) & kNumber)) break;
                pos = next;
            }
            add(pos);
            continue;
        }

        // ?[^\s\p{L}\p{N}]+[\r\n]*
        size_t probe_next = cur.next;
        const uint16_t probe_fl = (cur.cp == ' ') ? peek_flags(s, size, table, cur.next, probe_next) : cur.fl;
        if (!(probe_fl & kNotPunct)) {
            pos = probe_next;
            if (probe_fl) {
                while (pos < size) {
                    size_t next = 0;
                    if (peek_flags(s, size, table, pos, next) & kNotPunct) break;
                    pos = next;
                }
                while (pos < size && (s[pos] == '\r' || s[pos] == '\n')) ++pos;
            }
            add(pos);
            continue;
        }

        size_t ws_pos = pos;
        size_t prev_ws_pos = pos;
        size_t last_end_rn = 0;
        size_t num_ws = 0;
        while (ws_pos < size) {
            const DecodedCp w = (ws_pos == pos) ? cur : peek_cp(s, size, table, ws_pos);
            if (!(w.fl & kWhitespace)) break;
            prev_ws_pos = ws_pos;
            ws_pos = w.next;
            if (w.cp == '\r' || w.cp == '\n') last_end_rn = ws_pos;
            ++num_ws;
        }

        // \s*[\r\n]+
        if (last_end_rn > 0) {
            pos = last_end_rn;
            add(pos);
            continue;
        }

        // \s+(?!\S)
        if (num_ws > 1 && ws_pos < size) {
            pos = prev_ws_pos;
            add(pos);
            continue;
        }

        // \s+
        if (num_ws > 0) {
            pos = ws_pos;
            add(pos);
            continue;
        }

        pos = cur.next;
        add(pos);
    }
}

}  // namespace basalt::program::tokenizer
