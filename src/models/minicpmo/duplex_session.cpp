// src/models/minicpmo/duplex_session.cpp - see duplex_session.hpp.
#include "models/minicpmo/duplex_session.hpp"

#include "models/minicpmo/session_internal.hpp"

namespace basalt::models::minicpmo {

namespace {

model::Result error(const std::string& what) { return {model::Status::Error, "minicpmo duplex: " + what}; }

// The session's read of a written token, for the unit's rules (duplex.hpp).
struct SessionFeed final : DuplexFeed {
    Session& s;
    std::vector<float>& logits;
    std::vector<float>* states;     // when given: the final-norm row of every token read for its logits, in order
    SessionFeed(Session& session, std::vector<float>& buf, std::vector<float>* kept) : s(session), logits(buf), states(kept) {}
    bool feed(int token, bool want_logits, const float*& out, std::string& err) override {
        const int32_t t = token;
        model::DecodeRequest r;
        r.tokens = &t, r.n_tokens = 1, r.pos = s.length(), r.logits = want_logits ? logits.data() : nullptr;
        model::Result e = s.decode_window(r);
        if (e.ok() && want_logits && states) {
            const size_t E = (size_t) s.model().geo().n_embd, at = states->size();
            states->resize(at + E);
            e = s.copy_hidden(0, states->data() + at);
        }
        if (!e.ok()) {
            err = e.message;
            return false;
        }
        if (want_logits) out = logits.data();
        return true;
    }
};

}  // namespace

DuplexSession::DuplexSession(Session& s) : s_(s) {}

int64_t DuplexSession::length() const { return s_.length(); }

model::Result DuplexSession::fail(model::Result r) {
    driver_.reset();   // the conversation and the window's book may differ now: the session starts over
    s_.keep_hidden(false);
    return r;
}

// splitmix64, the top 53 bits: a number in [0, 1)
double DuplexSession::uniform() {
    uint64_t z = (rng_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (double) ((z ^ (z >> 31)) >> 11) * 0x1.0p-53;
}

model::Result DuplexSession::tokens(const int32_t* ids, int n, float* logits) {
    model::DecodeRequest r;
    r.tokens = ids, r.n_tokens = n, r.pos = s_.length(), r.logits = logits;
    return s_.decode_window(r);
}

model::Result DuplexSession::rows(const float* rows, int n, float* logits) {
    const int E = s_.model().geo().n_embd;
    for (int t0 = 0; t0 < n; t0 += kRows) {
        const int part = std::min(kRows, n - t0);
        if (const model::Result e = s_.decode_rows(rows + (size_t) t0 * E, part, s_.length(), t0 + part == n ? logits : nullptr); !e.ok()) return e;
    }
    return {};
}

model::Result DuplexSession::drop(std::pair<int64_t, int64_t> range) {
    if (range.second < 1) return {};
    dropped_ += range.second;
    return s_.drop_positions(range.first, range.second);
}

model::Result DuplexSession::open(const int32_t* prefix, int n, uint64_t seed, DuplexSettings settings, Limits limits) {
    driver_.reset();
    const MiniCpmModel& m = s_.model();
    const Pack& pack = m.pack();
    if (!pack.duplex.all()) return error("this pack does not name the session's tokens (minicpmo.duplex.*): convert it again");
    if (n < 1) return error("a session opens with its system turn");
    // a unit of one frame and a second of sound must fit above the high limit
    const int64_t spare = 1 + (kImageRows + 2) + kAudioChunk / kAudioPool + settings.budget + 1;
    limits.high = std::min(limits.high, m.context() - spare);
    limits.low = std::min(limits.low, limits.high * 3 / 4);
    if (limits.high <= n || limits.low < 0) return error("the context is too short for a session with this prefix: raise --max-context");
    model::DecodeRequest r;
    r.tokens = prefix, r.n_tokens = n, r.pos = 0;
    if (const model::Result e = s_.decode_window(r); !e.ok()) return e;
    if (const model::Result e = s_.keep_hidden(speech_); !e.ok()) return e;
    limits_ = limits, settings_ = settings, rng_ = seed, dropped_ = 0;
    window_ = DuplexWindow(limits.high, limits.low);
    window_.open(n);
    audio_ = AudioStream{};
    pending_.assign((size_t) m.geo().n_vocab, 0.f);
    step_.assign((size_t) m.geo().n_vocab, 0.f);
    driver_.emplace(pack.duplex, DuplexSampler(pack.duplex.chunk_eos, pack.duplex_forbidden, settings), m.geo().n_vocab);
    return {};
}

model::Result DuplexSession::unit_rows(const DuplexRows& in, DuplexUnit& out) {
    if (!driver_) return error("no session is open");
    const MiniCpmModel& m = s_.model();
    const Geometry& g = m.geo();
    const DuplexIds& ids = m.pack().duplex;
    const bool frames = !in.pictures.empty(), sound = in.audio_rows > 0, text = in.n_text > 0;
    if (!frames && !sound && !text) return error("a unit with nothing to read");
    if (frames && !g.names_image_tokens()) return error("this pack does not name the tokens around a picture's rows: convert it again");
    const int64_t need = 1 + (int64_t) in.pictures.size() * (kImageRows + 2) + in.audio_rows + in.n_text + settings_.budget + 1;
    if (const model::Result e = drop(window_.room(need, m.context())); !e.ok()) return fail(e);
    if (window_.length() + need > m.context())
        return fail({model::Status::Refused, "minicpmo duplex: a unit of " + std::to_string(need) + " positions does not fit the context"});
    const int64_t start = s_.length();
    // the read, in the checkpoint's order; one read's logits are the unit's
    const int image_ids[4] = {g.image_open, g.image_close, g.slice_open, g.slice_close};
    std::vector<bool> slices;
    for (const DuplexPicture& p : in.pictures) slices.push_back(p.slice);
    for (const DuplexRead& r : duplex_reads(ids.unit_open, image_ids, slices, sound, text)) {
        float* const logits = r.decide ? pending_.data() : nullptr;
        const int32_t token = r.token;
        model::Result e;
        switch (r.kind) {
        case DuplexRead::Kind::Token: e = tokens(&token, 1, logits); break;
        case DuplexRead::Kind::Picture: e = rows(in.pictures[(size_t) r.index].rows, kImageRows, logits); break;
        case DuplexRead::Kind::Audio: e = rows(in.audio, in.audio_rows, logits); break;
        case DuplexRead::Kind::Text: e = tokens(in.text, in.n_text, logits); break;
        }
        if (!e.ok()) return fail(e);
    }
    // the write
    std::vector<double> draws((size_t) settings_.budget * 2);
    for (double& u : draws) u = uniform();
    std::vector<float> states;
    SessionFeed feed(s_, step_, speech_ ? &states : nullptr);
    size_t used = 0;
    std::string err;
    out = DuplexUnit{};
    if (!driver_->write_unit(pending_.data(), feed, draws, used, out, err)) return fail(error(err));
    if (speech_) {   // the spoken tokens are the last of those read for their logits (the unit's first token is not one)
        const size_t keep = out.spoken.size() * (size_t) g.n_embd;
        if (states.size() < keep) return fail(error("fewer kept states than spoken tokens"));
        out.hidden.assign(states.end() - (ptrdiff_t) keep, states.end());
    }
    // the window
    if (const model::Result e = drop(window_.unit(s_.length() - start)); !e.ok()) return fail(e);
    if (window_.length() != s_.length()) return fail(error("the window's book is not the conversation's length"));
    return {};
}

model::Result DuplexSession::unit(const DuplexMedia& in, DuplexUnit& out) {
    if (!driver_) return error("no session is open");
    const MiniCpmModel& m = s_.model();
    std::vector<std::vector<float>> pictures;
    DuplexRows r;
    std::string err;
    for (const auto& [data, bytes] : in.frames) {
        std::vector<std::vector<float>> cut;
        if (!m.encode_pictures(data, bytes, in.max_slices, cut, err)) return fail(error("a frame: " + err));
        for (size_t i = 0; i < cut.size(); ++i) {
            pictures.push_back(std::move(cut[i]));
            r.pictures.push_back({nullptr, i > 0});
        }
    }
    for (size_t i = 0; i < pictures.size(); ++i) r.pictures[i].rows = pictures[i].data();
    std::vector<float> sound;
    if (in.pcm) {
        const AudioReference* audio = m.audio();
        if (!audio) return fail(error("started without --vision: no audio modules"));
        if (!audio->unit(audio_, in.pcm, sound, err)) return fail(error("the sound: " + err));
        r.audio = sound.data();
        r.audio_rows = (int) (sound.size() / (size_t) m.geo().n_embd);
    }
    r.text = in.text, r.n_text = in.n_text;
    return unit_rows(r, out);
}

}  // namespace basalt::models::minicpmo
