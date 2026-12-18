// tests/models/minicpmo/duplex_test.cpp - the duplex session's rules against the checkpoint's own (CPU only).
//   minicpmo_duplex_test <tests/data/minicpmo/duplex_cases.tsv> <tests/data/minicpmo/duplex_window.tsv>
//                        <tests/data/minicpmo/duplex_reads.tsv>
// The file holds what StreamDecoder.decode and the unit's loop of MiniCPMODuplex.streaming_generate write for 40 sessions of
// six units, over rows of logits a formula gives (a hash of the session's seed, the row and the token, and boosts that
// steer a unit towards each rule), each draw at a recorded uniform number. The driver must read back the same tokens.
// The second file holds what StreamDecoder.enforce_window leaves of sessions of scripted unit lengths, the third what
// MiniCPMODuplex.streaming_prefill feeds for a unit, in order, and which feed's logits it keeps.
#include "models/minicpmo/duplex.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt::models::minicpmo;

namespace {

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream f(s);
    while (std::getline(f, cur, sep)) out.push_back(cur);
    if (!s.empty() && s.back() == sep) out.emplace_back();
    return out;
}
std::vector<int> ints(const std::string& s) {
    std::vector<int> out;
    for (const std::string& p : split(s, ',')) out.push_back(std::atoi(p.c_str()));
    return out;
}

// The session's rows of logits, in the order they are asked for.
struct Rows final : DuplexFeed {
    uint32_t seed = 0;
    int n = 0, next = 0;
    std::map<int, std::vector<std::pair<int, float>>> boosts;
    std::vector<float> row;
    std::vector<int> read;
    const float* take() {
        row.resize((size_t) n);
        for (int t = 0; t < n; ++t) {
            uint32_t h = seed * 2654435761u + (uint32_t) next * 40503u + (uint32_t) t * 2246822519u;
            h ^= h >> 15;
            h *= 2246822519u;
            h ^= h >> 13;
            row[(size_t) t] = (float) (((double) (h % 2001u) - 1000.0) / 125.0);
        }
        for (const auto& [t, v] : boosts[next]) row[(size_t) t] += v;
        ++next;
        return row.data();
    }
    bool feed(int token, bool want_logits, const float*& logits, std::string&) override {
        read.push_back(token);
        if (want_logits) logits = take();
        return true;
    }
};

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: minicpmo_duplex_test duplex_cases.tsv duplex_window.tsv duplex_reads.tsv\n");
        return 2;
    }
    std::ifstream in(argv[1]);
    int failures = 0, units = 0, sessions = 0, listens = 0, budgets = 0, turns = 0, swaps = 0;
    DuplexIds ids;
    int n = 0, budget = 0, tts_pad = -1;
    std::vector<int> bad;
    Rows rows;
    std::vector<DuplexDriver> driver;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string> f = split(line, '\t');
        if (f[0] == "ids") {
            std::map<std::string, std::string> kv;
            for (size_t i = 1; i < f.size(); ++i) kv[f[i].substr(0, f[i].find('='))] = f[i].substr(f[i].find('=') + 1);
            ids = {std::atoi(kv["unit_open"].c_str()), std::atoi(kv["unit_close"].c_str()), std::atoi(kv["listen"].c_str()),
                   std::atoi(kv["speak"].c_str()), std::atoi(kv["chunk_eos"].c_str()), std::atoi(kv["turn_eos"].c_str()),
                   std::atoi(kv["chunk_tts_eos"].c_str()), std::atoi(kv["tts_bos"].c_str())};
            n = std::atoi(kv["vocab"].c_str()), budget = std::atoi(kv["budget"].c_str()), tts_pad = std::atoi(kv["tts_pad"].c_str());
            bad = ints(kv["bad"]);
        } else if (f[0] == "session") {
            ++sessions;
            rows = Rows{};
            rows.seed = (uint32_t) std::strtoul(f[1].c_str(), nullptr, 10), rows.n = n;
            if (f.size() > 2)
                for (const std::string& b : split(f[2], ' ')) {
                    const std::vector<std::string> p = split(b, ':');
                    if (p.size() == 3) rows.boosts[std::atoi(p[0].c_str())].emplace_back(std::atoi(p[1].c_str()), (float) std::atof(p[2].c_str()));
                }
            std::vector<int> forbidden{tts_pad};
            forbidden.insert(forbidden.end(), bad.begin(), bad.end());
            DuplexSettings s;
            s.budget = budget;
            driver.clear();
            driver.emplace_back(ids, DuplexSampler(ids.chunk_eos, forbidden, s), n);
        } else if (f[0] == "unit" && f.size() >= 7 && !driver.empty()) {
            ++units;
            std::vector<double> uniform;
            for (const std::string& u : split(f[1], ' '))
                if (!u.empty()) uniform.push_back(std::strtod(u.c_str(), nullptr));
            const std::vector<int> want_read = ints(f[2]), want_text = ints(f[3]), want_spoken = ints(f[4]);
            const bool was_open = !driver[0].turn_ended();
            DuplexUnit out;
            std::string err;
            size_t used = 0;
            const bool ok = driver[0].write_unit(rows.take(), rows, uniform, used, out, err);
            if (!ok || out.read != want_read || out.text != want_text || out.spoken != want_spoken || out.listen != (f[5] == "1") ||
                out.end_of_turn != (f[6] == "1") || used != uniform.size()) {
                std::printf("FAIL: session %d, unit %d: %s (%zu tokens read for %zu, %zu numbers used of %zu)\n", sessions, units,
                            ok ? "another unit than the checkpoint's" : err.c_str(), out.read.size(), want_read.size(), used, uniform.size());
                ++failures;
                driver.clear();   // the session's later units follow from this one
                continue;
            }
            listens += out.listen, budgets += (int) out.read.size() == budget + 1, turns += out.end_of_turn;
            for (const int t : out.read) swaps += was_open && t == ids.tts_bos;
        }
    }
    {   // the second draw's distribution on a row written out: the forbidden ids gone, the top-k cut and the nucleus kept
        DuplexSettings s;
        s.top_k = 3, s.top_p = 0.8f, s.temperature = 1.f, s.repetition = 1.f;
        const DuplexSampler sm(5, {4}, s);
        const float row[6] = {2.f, 1.f, 0.f, -1.f, 9.f, 9.f};   // 4 and 5 are forbidden: of {0, 1, 2}, 0 and 1 pass 0.8 together
        const auto p = sm.filtered(row, 6);
        if (p.size() != 2 || p[0].first != 0 || p[1].first != 1 || p[0].second < 0.73 || p[0].second > 0.74) {
            std::printf("FAIL: the filtered distribution of a written row\n");
            ++failures;
        }
    }
    // the window: after every unit the session is as long as the checkpoint's, and what went is one range after the prefix
    int window_cases = 0, window_units = 0, drops = 0;
    std::ifstream win(argv[2]);
    for (std::string line; std::getline(win, line);) {
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string> f = split(line, '\t');
        if (f.size() < 5 || f[0] != "case") continue;
        const int64_t prefix = std::atoll(f[3].c_str());
        DuplexWindow w(std::atoll(f[1].c_str()), std::atoll(f[2].c_str()));
        w.open(prefix);
        ++window_cases;
        int64_t before = prefix;
        for (size_t i = 4; i < f.size(); ++i) {
            const int64_t len = std::atoll(f[i].c_str()), after = std::atoll(f[i].substr(f[i].find(':') + 1).c_str());
            const std::pair<int64_t, int64_t> gone = w.unit(len);
            ++window_units, drops += gone.second > 0;
            if (w.length() != after || gone.first != prefix || before + len - gone.second != after) {
                std::printf("FAIL: window case %d, unit %zu: %lld positions left, the checkpoint keeps %lld\n", window_cases, i - 3,
                            (long long) w.length(), (long long) after);
                ++failures;
                break;
            }
            before = after;
        }
    }
    if (window_cases != 24 || !drops) {
        std::printf("FAIL: %d window cases read (24), %d drops\n", window_cases, drops);
        ++failures;
    }
    // a unit's reads: the checkpoint's order, and the one read whose logits the unit keeps
    int read_cases = 0;
    std::ifstream reads(argv[3]);
    for (std::string line; std::getline(reads, line);) {
        if (line.empty() || line[0] == '#') continue;
        const std::vector<std::string> f = split(line, '\t');
        if (f.size() < 5 || f[0] != "case") continue;
        ++read_cases;
        std::vector<bool> slices;
        if (f[1] != "-")
            for (const char c : f[1]) slices.push_back(c == '1');
        const int image_ids[4] = {70, 71, 72, 73};
        std::string got;
        for (const DuplexRead& r : duplex_reads(80, image_ids, slices, f[2] == "1", f[3] != "0")) {
            got += got.empty() ? "" : "\t";
            got += r.kind == DuplexRead::Kind::Token ? "t" + std::to_string(r.token) : r.kind == DuplexRead::Kind::Picture ? "p"
                   : r.kind == DuplexRead::Kind::Audio ? "a" : "x";
            if (r.decide) got += "*";
        }
        std::string want;
        for (size_t i = 4; i < f.size(); ++i) want += (i > 4 ? "\t" : "") + f[i];
        if (got != want) {
            std::printf("FAIL: a unit of pictures %s, sound %s, text %s reads '%s', the checkpoint '%s'\n", f[1].c_str(), f[2].c_str(),
                        f[3].c_str(), got.c_str(), want.c_str());
            ++failures;
        }
    }
    if (read_cases != 23) {
        std::printf("FAIL: %d read cases (23)\n", read_cases);
        ++failures;
    }
    {   // room for a unit before it is read: the oldest units go until it fits, and no further
        DuplexWindow w(1000, 800);
        w.open(10);
        for (const int64_t n : {30, 40, 50}) w.unit(n);                       // 130 positions
        const std::pair<int64_t, int64_t> fits = w.room(70, 200), tight = w.room(71, 200), none = w.room(500, 200);
        if (fits != std::pair<int64_t, int64_t>{10, 0} || tight != std::pair<int64_t, int64_t>{10, 30} || w.length() != 10 ||
            none != std::pair<int64_t, int64_t>{10, 90} || w.units() != 0) {
            std::printf("FAIL: the room made for a unit\n");
            ++failures;
        }
    }
    {   // the pack's forbidden tokens: ascending ranges
        std::vector<int> got;
        const bool ok = parse_token_ranges("7-8 94-96 200 284", 285, got);
        if (!ok || got != std::vector<int>{7, 8, 94, 95, 96, 200, 284} || !parse_token_ranges("", 10, got) || !got.empty()) {
            std::printf("FAIL: the forbidden tokens' ranges\n");
            ++failures;
        }
        for (const char* bad_text : {"7-", "9-8", "3 3", "5 2", "285", "1,2", " 1", "1  2", "-3", "4-x"})
            if (parse_token_ranges(bad_text, 285, got)) {
                std::printf("FAIL: \"%s\" is no list of ranges\n", bad_text);
                ++failures;
            }
    }
    if (sessions != 40 || units != 240 || !listens || !budgets || !turns || !swaps) {
        std::printf("FAIL: %d sessions and %d units read (40 and 240), %d listens, %d budgets, %d ends of turn, %d substitutions: each rule must occur\n",
                    sessions, units, listens, budgets, turns, swaps);
        ++failures;
    }
    std::printf("%d units of %d sessions (%d listen, %d at the budget, %d end a turn); %d units of %d window cases (%d drops); "
                "%d units' reads: %s\n",
                units, sessions, listens, budgets, turns, window_units, window_cases, drops, read_cases, failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
