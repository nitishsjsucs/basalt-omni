// tests/models/minicpmo/duplex_session_test.cpp - a duplex session on the card, on a tiny pack made here (needs a GPU;
// exits 77 without one).
//
// A session's units must leave the conversation exactly as the same tokens and rows leave it when they are read by plain
// decode windows of other sizes, with the same ranges dropped at the same points: the same bits. What a unit writes must
// obey the rules (it closes with </unit>, holds no forbidden token and at most the budget), the same seed must give the
// same session, the conversation must stay under the window's high limit, and a range dropped at a conversation's end
// must leave it as the conversation read that far. (The key rotation of a range dropped in the middle is the kernel
// parity program's; what it leaves cannot be compared with a fresh conversation, whose cells never saw the dropped part.)
#include "tiny_pack.hpp"

#include "basalt/model/adapter.hpp"
#include "models/minicpmo/adapter.hpp"
#include "models/minicpmo/duplex_session.hpp"
#include "models/minicpmo/session_internal.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace basalt;
using models::minicpmo::DuplexRows;
using models::minicpmo::DuplexSession;
using models::minicpmo::DuplexUnit;
using models::minicpmo::DuplexWindow;
using models::minicpmo::Session;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}
[[noreturn]] void die(const char* what, const std::string& why) {
    std::printf("FAIL %s: %s\n", what, why.c_str());
    std::exit(1);
}

// One read of a conversation: tokens, or embedding rows [n][E].
struct Op {
    std::vector<int32_t> tokens;
    std::vector<float> rows;
};

// A unit's input, and the reads it makes in the session's order.
struct Unit {
    std::vector<std::vector<float>> pictures;   // [64][E] each
    std::vector<bool> slice;
    std::vector<float> audio;                   // [10][E], or empty
    std::vector<int32_t> text;
    std::vector<Op> ops;                        // the unit as read, its written tokens last
    int64_t positions = 0;
};

const int kUnitOpen = 20, kUnitClose = 21, kBudget = 20;
const int kImage[4] = {10, 11, 12, 13};   // <image>, </image>, <slice>, </slice>

Unit make_unit(int kind, int E, std::mt19937& rng) {
    std::normal_distribution<float> d(0.f, 1.f);
    std::uniform_int_distribution<int> word(100, 4000);
    Unit u;
    const auto rows = [&](int n) {
        std::vector<float> r((size_t) n * E);
        for (float& v : r) v = d(rng);
        return r;
    };
    if (kind == 2 || kind == 3) u.pictures.push_back(rows(64)), u.slice.push_back(false);
    if (kind == 3) u.pictures.push_back(rows(64)), u.slice.push_back(true);
    if (kind == 1 || kind == 2) u.audio = rows(10);
    if (kind == 0 || kind == 3) u.text = {word(rng), word(rng), word(rng)};
    return u;
}

// The unit through the session; its reads are recorded for the replay.
DuplexUnit run_unit(DuplexSession& ds, Unit& u, int E) {
    DuplexRows in;
    for (size_t i = 0; i < u.pictures.size(); ++i) in.pictures.push_back({u.pictures[i].data(), (bool) u.slice[i]});
    in.audio = u.audio.empty() ? nullptr : u.audio.data();
    in.audio_rows = (int) (u.audio.size() / (size_t) E);
    in.text = u.text.data(), in.n_text = (int) u.text.size();
    const int64_t before = ds.length() + 0;
    const int64_t dropped = ds.dropped();
    DuplexUnit out;
    if (const model::Result e = ds.unit_rows(in, out); !e.ok()) die("unit", e.message);
    u.ops.clear();
    u.ops.push_back({{kUnitOpen}, {}});
    for (size_t i = 0; i < u.pictures.size(); ++i) {
        u.ops.push_back({{kImage[u.slice[i] ? 2 : 0]}, {}});
        u.ops.push_back({{}, u.pictures[i]});
        u.ops.push_back({{kImage[u.slice[i] ? 3 : 1]}, {}});
    }
    if (!u.audio.empty()) u.ops.push_back({{}, u.audio});
    if (!u.text.empty()) u.ops.push_back({u.text, {}});
    u.ops.push_back({std::vector<int32_t>(out.read.begin(), out.read.end()), {}});
    u.positions = ds.length() - before + (ds.dropped() - dropped);
    return out;
}

// The ops read by plain windows: tokens a call, rows seven at a time (the session reads them sixteen at a time).
void replay(Session& s, const std::vector<Op>& ops, int E) {
    for (const Op& op : ops) {
        if (!op.tokens.empty()) {
            model::DecodeRequest r;
            r.tokens = op.tokens.data(), r.n_tokens = (int) op.tokens.size(), r.pos = s.length();
            if (const model::Result e = s.decode_window(r); !e.ok()) die("replay tokens", e.message);
        }
        const int n = (int) (op.rows.size() / (size_t) E);
        for (int t0 = 0; t0 < n; t0 += 7)
            if (const model::Result e = s.decode_rows(op.rows.data() + (size_t) t0 * E, std::min(7, n - t0), s.length(), nullptr); !e.ok())
                die("replay rows", e.message);
    }
}

std::vector<float> step(Session& s, int32_t tok, int V) {
    std::vector<float> out((size_t) V);
    model::DecodeRequest r;
    r.tokens = &tok, r.n_tokens = 1, r.pos = s.length(), r.logits = out.data();
    if (const model::Result e = s.decode_window(r); !e.ok()) die("step", e.message);
    return out;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0; }

void start_over(Session& s, const std::vector<int32_t>& prefix) {
    model::DecodeRequest r;
    r.tokens = prefix.data(), r.n_tokens = (int) prefix.size(), r.pos = 0;
    if (const model::Result e = s.decode_window(r); !e.ok()) die("prefix", e.message);
}

void run(bool nvfp4) {
    const std::string tag = nvfp4 ? "NVFP4 MLP" : "FP8 MLP";
    minicpmo_tiny::Geo g;
    g.mlp_nvfp4 = nvfp4;
    const minicpmo_tiny::Pack pack = minicpmo_tiny::make_pack(g, nvfp4 ? 5 : 4, nullptr);
    const minicpmo_tiny::TempFile file(nvfp4 ? "minicpmo_duplex_nvfp4.basalt" : "minicpmo_duplex_fp8.basalt");
    if (!pack.write(file.path)) die("pack", "cannot write " + file.path);
    const std::unique_ptr<model::ModelAdapter> a = models::minicpmo::make_adapter();
    model::LoadRequest req;
    req.paths = {file.path};
    req.max_context = 2048;
    req.sessions = 2;
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) die("start", e.message);
    Session* live = started.sessions.size() > 1 ? dynamic_cast<Session*>(started.sessions[0].get()) : nullptr;
    Session* plain = live ? dynamic_cast<Session*>(started.sessions[1].get()) : nullptr;
    if (!live || !plain) die("start", "two sessions of the model's own");
    const int V = g.n_vocab, E = g.n_embd;
    const std::vector<int32_t> prefix = {151, 152, 153, 154, 155, 156};
    const std::vector<int> forbidden = {30, 31, 32, 33, 40, 24};   // the pack's list, and <|chunk_eos|> as a draw
    std::mt19937 rng(nvfp4 ? 99u : 17u);

    // ---- no drop: eight units, then the same reads by plain windows
    DuplexSession ds(*live);
    check(!ds.is_open(), tag + ": a session is closed until it is opened");
    if (const model::Result e = ds.open(prefix.data(), (int) prefix.size(), 2026); !e.ok()) die("open", e.message);
    check(ds.limits().high == 2048 - 98 && ds.limits().low == (2048 - 98) * 3 / 4, tag + ": the window's limits fit the context");
    std::vector<Unit> units;
    std::vector<std::vector<int>> wrote;
    bool rules = true;
    int listens = 0;
    for (int i = 0; i < 8; ++i) {
        units.push_back(make_unit(i % 4, E, rng));
        const DuplexUnit out = run_unit(ds, units.back(), E);
        wrote.push_back(out.read);
        listens += out.listen;
        rules = rules && !out.read.empty() && out.read.back() == kUnitClose && (int) out.read.size() <= kBudget + 1;
        for (size_t k = 0; k + 1 < out.read.size(); ++k)
            for (const int f : forbidden) rules = rules && (out.read[k] != f || (f == 24 && k + 2 == out.read.size()));
    }
    check(rules, tag + ": every unit closes with </unit>, within the budget, and draws no forbidden token");
    check(ds.dropped() == 0, tag + ": eight units stay under the window");
    start_over(*plain, prefix);
    for (const Unit& u : units) replay(*plain, u.ops, E);
    check(plain->length() == ds.length(), tag + ": the session is as long as its reads");
    check(same(step(*plain, 777, V), step(*live, 777, V)), tag + ": the session's units leave the bits plain windows leave");

    // ---- the same seed and the same input: the same units
    if (const model::Result e = ds.open(prefix.data(), (int) prefix.size(), 2026); !e.ok()) die("open again", e.message);
    bool again = true;
    for (int i = 0; i < 8; ++i) again = again && run_unit(ds, units[(size_t) i], E).read == wrote[(size_t) i];
    check(again, tag + ": the same seed writes the same units");
    if (const model::Result e = ds.open(prefix.data(), (int) prefix.size(), 7); !e.ok()) die("open a third time", e.message);
    bool other = false;
    for (int i = 0; i < 8; ++i) other = other || run_unit(ds, units[(size_t) i], E).read != wrote[(size_t) i];

    // ---- the spoken tokens' states: the same units, and each state the final-norm row a plain window gives at the
    // token's own position
    ds.keep_speech_states(true);
    if (const model::Result e = ds.open(prefix.data(), (int) prefix.size(), 2026); !e.ok()) die("open with states", e.message);
    start_over(*plain, prefix);
    if (const model::Result e = plain->keep_hidden(true); !e.ok()) die("keep_hidden", e.message);
    bool same_units = true, sized = true, states = true;
    int spoken = 0;
    for (int i = 0; i < 8; ++i) {
        Unit& u = units[(size_t) i];
        const DuplexUnit out = run_unit(ds, u, E);
        same_units = same_units && out.read == wrote[(size_t) i];
        sized = sized && out.hidden.size() == out.spoken.size() * (size_t) E;
        spoken += (int) out.spoken.size();
        replay(*plain, std::vector<Op>(u.ops.begin(), u.ops.end() - 1), E);     // the unit's read
        for (size_t k = 0; k < out.read.size(); ++k) {                             // its written tokens, one a window
            std::vector<float> row((size_t) E);
            step(*plain, out.read[k], V);
            if (const model::Result e = plain->copy_hidden(0, row.data()); !e.ok()) die("copy_hidden", e.message);
            if (k >= 1 && k <= out.spoken.size() && sized)
                states = states && std::memcmp(row.data(), out.hidden.data() + (k - 1) * (size_t) E, (size_t) E * 4) == 0;
        }
    }
    check(same_units, tag + ": keeping the states changes no unit");
    check(sized && states, tag + ": every spoken token's state is its position's final-norm row (" + std::to_string(spoken) + " tokens)");
    plain->keep_hidden(false);
    ds.keep_speech_states(false);

    // ---- the window: low limits, the same drops made on the plain session at the same points
    DuplexSession::Limits limits;
    limits.high = 400, limits.low = 250;
    if (const model::Result e = ds.open(prefix.data(), (int) prefix.size(), 31, models::minicpmo::DuplexSettings{}, limits); !e.ok()) die("open low", e.message);
    start_over(*plain, prefix);
    DuplexWindow mirror(limits.high, limits.low);
    mirror.open((int64_t) prefix.size());
    bool under = true, booked = true;
    int drops = 0;
    for (int i = 0; i < 30; ++i) {
        Unit u = make_unit((i * 3 + 1) % 4, E, rng);
        run_unit(ds, u, E);
        replay(*plain, u.ops, E);
        const std::pair<int64_t, int64_t> gone = mirror.unit(u.positions);
        if (gone.second > 0) {
            ++drops;
            if (const model::Result e = plain->drop_positions(gone.first, gone.second); !e.ok()) die("drop", e.message);
        }
        under = under && ds.length() <= limits.high;
        booked = booked && ds.length() == mirror.length() && plain->length() == ds.length();
    }
    check(drops >= 2 && ds.dropped() > 0, tag + ": the window dropped units (" + std::to_string(drops) + " times)");
    check(under, tag + ": the conversation stays under the high limit");
    check(booked, tag + ": the session, the window's book and the plain session agree on the length");
    check(same(step(*plain, 778, V), step(*live, 778, V)), tag + ": with the same ranges dropped, the same bits");

    // ---- a range dropped at the end is the conversation read that far
    std::vector<int32_t> tail(60);
    for (int32_t& t : tail) t = 200 + (int32_t) (rng() % 3000);
    start_over(*live, prefix);
    replay(*live, {{tail, {}}}, E);
    if (const model::Result e = live->drop_positions((int64_t) prefix.size() + 20, 40); !e.ok()) die("drop the end", e.message);
    start_over(*plain, prefix);
    replay(*plain, {{std::vector<int32_t>(tail.begin(), tail.begin() + 20), {}}}, E);
    check(live->length() == plain->length() && same(step(*live, 779, V), step(*plain, 779, V)),
          tag + ": a range dropped at the end leaves the conversation read that far, the same bits");
    // not checks: a tiny model's rows of logits can be peaked enough to leave a draw no choice
    std::printf("     %s: %d of 8 units listened; another seed wrote %s units\n", tag.c_str(), listens, other ? "other" : "the same");
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    run(false);
    run(true);
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    return failures ? 1 : 0;
}
