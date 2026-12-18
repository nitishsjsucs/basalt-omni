// tests/program/pretok_qwen2_test.cpp - the qwen2 pre-tokenizer against the tokenizer it stands for (CPU only).
//   pretok_qwen2_test <tests/data/minicpmo/qwen2_cases.tsv>
// The file holds what Hugging Face `tokenizers` makes of MiniCPM-o 4.5's tokenizer.json: the pieces of plain runs of
// text, and the ids of 20 texts with the part of the vocabulary and merge list their pieces can reach. The split is
// checked on its own, then through the engine's tokenizer down to the ids. The texts are composed (NFC) as the file's
// normalizer leaves them: the engine splits the text as it arrives.
#include "basalt/program/glm_forms.hpp"
#include "basalt/program/json_scan.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/tokenizer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <vector>

using basalt::program::Tokenizer;
using namespace basalt::program::tokenizer;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
}

using Split = void (*)(const char*, size_t, std::vector<size_t>&);
std::vector<std::string> pieces(Split split, const std::string& s) {
    std::vector<size_t> ends;
    split(s.data(), s.size(), ends);
    std::vector<std::string> out;
    size_t from = 0;
    for (const size_t e : ends) {
        out.push_back(s.substr(from, e - from));
        from = e;
    }
    return out;
}

// a line's fields, split at tabs
std::vector<std::string_view> fields(std::string_view line) {
    std::vector<std::string_view> out;
    for (size_t at = 0;;) {
        const size_t tab = line.find('\t', at);
        out.push_back(line.substr(at, tab == std::string_view::npos ? tab : tab - at));
        if (tab == std::string_view::npos) break;
        at = tab + 1;
    }
    return out;
}

// a field that is one JSON string
bool text_of(std::string_view field, std::string& out) {
    basalt::program::json::Scan sc{field};
    return sc.str(out) && sc.i == field.size();
}

void fixed_cases() {
    using V = std::vector<std::string>;
    // where the split leaves qwen35's: a combining mark is no letter, so it ends the word and joins the punctuation
    check(pieces(pretok_qwen2, "Z\xcd\x91 x") == V{"Z", "\xcd\x91", " x"}, "a mark ends a word");
    check(pieces(pretok_qwen35, "Z\xcd\x91 x") == V{"Z\xcd\x91", " x"}, "qwen35 keeps the mark in the word");
    check(pieces(pretok_qwen2, "e\xcc\x81!\n") == V{"e", "\xcc\x81!\n"}, "a mark joins the punctuation after it");
    // and glm4's: one digit a piece, the contraction under Unicode case folding
    check(pieces(pretok_qwen2, "2026 a1") == V{"2", "0", "2", "6", " a", "1"}, "one digit a piece");
    check(pieces(pretok_glm4, "2026 a1") == V{"202", "6", " a", "1"}, "glm4 takes three");
    check(pieces(pretok_qwen2, "it'\xc5\xbf" "x") == V{"it", "'\xc5\xbf", "x"}, "the long s folds to s");
    check(pieces(pretok_glm4, "it'\xc5\xbf" "x") == V{"it", "'\xc5\xbfx"}, "glm4 spells the cases out");
    check(pieces(pretok_qwen2, "'s'T'rE'Ve'm'LL'D'x") == V{"'s", "'T", "'rE", "'Ve", "'m", "'LL", "'D", "'x"}, "the contractions");
    check(pieces(pretok_qwen2, "").empty() && pieces(pretok_qwen2, "\xff\xfe" "ab") == V{"\xff\xfe", "ab"}, "empty and stray bytes");
}

}  // namespace

int main(int argc, char** argv) {
    fixed_cases();
    if (argc < 2) {
        std::fprintf(stderr, "usage: pretok_qwen2_test <qwen2_cases.tsv>\n");
        return 1;
    }
    std::ifstream f(argv[1], std::ios::binary);
    const std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    check(!all.empty(), std::string("the cases file is read: ") + argv[1]);

    std::string vocab = "{", merges;
    std::map<int64_t, int> added;   // id -> token type (3 control, 4 user-defined)
    int64_t max_id = -1;
    struct Ids {
        std::string text;
        std::vector<int32_t> ids;
    };
    std::vector<Ids> texts;
    int n_split = 0;
    for (size_t at = 0; at < all.size();) {
        size_t nl = all.find('\n', at);
        if (nl == std::string::npos) nl = all.size();
        const std::string_view line(all.data() + at, nl - at);
        at = nl + 1;
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string_view> fs = fields(line);
        const std::string_view kind = fs[0];
        if (kind == "split" && fs.size() >= 2) {
            std::string run;
            std::vector<std::string> want(fs.size() - 2);
            bool ok = text_of(fs[1], run);
            for (size_t i = 2; i < fs.size(); ++i) ok = ok && text_of(fs[i], want[i - 2]);
            check(ok, "a split line reads");
            const std::vector<std::string> got = pieces(pretok_qwen2, run);
            if (got != want) {
                std::fprintf(stderr, "FAIL split '%s':", run.c_str());
                for (const std::string& p : got) std::fprintf(stderr, " [%s]", p.c_str());
                std::fprintf(stderr, " want");
                for (const std::string& p : want) std::fprintf(stderr, " [%s]", p.c_str());
                std::fprintf(stderr, "\n");
                ++failures;
            }
            ++n_split;
        } else if (kind == "ids" && fs.size() == 3) {
            Ids c;
            check(text_of(fs[1], c.text), "an ids line reads");
            const std::string list(fs[2]);
            for (const char* p = list.c_str(); *p;) {
                char* e = nullptr;
                c.ids.push_back((int32_t) std::strtol(p, &e, 10));
                p = *e == ',' ? e + 1 : e;
                if (e == p && *p) break;
            }
            texts.push_back(std::move(c));
        } else if ((kind == "added" && fs.size() == 4) || (kind == "vocab" && fs.size() == 3)) {
            const int64_t id = std::strtoll(std::string(fs[1]).c_str(), nullptr, 10);
            if (kind == "added") added[id] = fs[2] == "1" ? 3 : 4;
            max_id = std::max(max_id, id);
            vocab += (vocab.size() > 1 ? "," : "") + std::string(fs.back()) + ":" + std::to_string(id);
        } else if (kind == "merge" && fs.size() == 3) {
            std::string a, b;
            check(text_of(fs[1], a) && text_of(fs[2], b), "a merge line reads");
            merges += a + " " + b + "\n";
        } else {
            check(false, "an unknown line: " + std::string(line.substr(0, 40)));
        }
    }
    vocab += "}";
    std::string types = "[";
    for (int64_t id = 0; id <= max_id; ++id) {
        const auto it = added.find(id);
        types += (id ? "," : "") + std::to_string(it == added.end() ? 1 : it->second);
    }
    types += "]";
    check(n_split >= 20 && texts.size() == 20, "the file holds the runs and the 20 texts");

    Tokenizer t;
    std::string err;
    t.set_pretokenize(pretok_qwen2);
    check(t.load(vocab, merges, types, err), "the vocabulary loads: " + err);
    for (const Ids& c : texts) {
        std::vector<int32_t> got;
        const bool ok = t.encode(c.text, true, {}, {}, got, err);
        if (!ok || got != c.ids) {
            size_t d = 0;
            while (d < got.size() && d < c.ids.size() && got[d] == c.ids[d]) ++d;
            std::fprintf(stderr, "FAIL ids '%.40s': %zu ids, want %zu, first difference at %zu%s%s\n", c.text.c_str(), got.size(),
                         c.ids.size(), d, ok ? "" : ", error: ", ok ? "" : err.c_str());
            ++failures;
        }
    }
    if (failures) return 1;
    std::printf("pretok_qwen2_test: %d runs split and %zu texts tokenized as the reference\n", n_split, texts.size());
    return 0;
}
