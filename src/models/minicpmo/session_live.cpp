// src/models/minicpmo/session_live.cpp - the engine's LIVE line for this model: a duplex session (duplex_session.hpp) on
// the session, by three words.
//   OPEN <seed> [speech] <id> <id> ...   the session starts over with the system turn's ids; with `speech` every unit also
//                               writes its spoken tokens' final-norm states (the speech model's conditioning) to
//                               <file>.states: int32 count, width; then per token an int32 id and fp32[width]
//                               -> samples=<the next unit's> length=<positions> high=<n> low=<n>
//   UNIT <file>                 one unit; the file (little-endian): int32 magic "DPX1", samples, frames, text ids, slices a
//                               frame at most; then the sound (fp32 mono at 16 kHz, 0 or the asked count of samples), the
//                               text's ids (int32), and per frame an int32 byte count and a picture file's bytes
//                               -> listen|speak end=<0|1> samples=<the next unit's> length=<positions> dropped=<positions>
//                                  ms=<the unit's time> spoken=<tokens with a state> wrote=<ids|-> text=<ids|->
//   CLOSE                       -> closed
#include "models/minicpmo/session_internal.hpp"

#include "basalt/platform/file.hpp"

#include <chrono>
#include <cstdlib>
#include <sstream>

namespace basalt::models::minicpmo {

namespace {

constexpr int32_t kUnitMagic = 0x31585044;   // "DPX1"
constexpr int32_t kMostFrames = 16, kMostText = 4096, kMostFrameBytes = 64 << 20;

model::Result error(const std::string& what) { return {model::Status::Error, "minicpmo live: " + what}; }

std::string joined(const std::vector<int>& ids) {
    std::string s;
    for (const int t : ids) s += (s.empty() ? "" : ",") + std::to_string(t);
    return s.empty() ? "-" : s;
}

// A unit's file, read whole.
struct UnitFile {
    std::vector<float> pcm;
    std::vector<int32_t> text;
    std::vector<std::vector<uint8_t>> frames;
    int max_slices = 1;

    bool read(const std::string& path, std::string& err) {
        std::FILE* f = platform::open_file_utf8(path, "rb");
        if (!f) {
            err = "cannot read the unit's file " + path;
            return false;
        }
        const auto take = [&](void* dst, size_t bytes) { return bytes == 0 || std::fread(dst, 1, bytes, f) == bytes; };
        int32_t head[5] = {};
        bool ok = take(head, sizeof head) && head[0] == kUnitMagic && head[1] >= 0 && head[1] <= 4 * kAudioRate && head[2] >= 0 &&
                  head[2] <= kMostFrames && head[3] >= 0 && head[3] <= kMostText && head[4] >= 1;
        if (ok) {
            pcm.resize((size_t) head[1]);
            text.resize((size_t) head[3]);
            max_slices = head[4];
            ok = take(pcm.data(), pcm.size() * 4) && take(text.data(), text.size() * 4);
        }
        for (int i = 0; ok && i < head[2]; ++i) {
            int32_t bytes = 0;
            ok = take(&bytes, 4) && bytes > 0 && bytes <= kMostFrameBytes;
            if (!ok) break;
            frames.emplace_back((size_t) bytes);
            ok = take(frames.back().data(), (size_t) bytes);
        }
        std::fclose(f);
        if (!ok) err = "the unit's file is not a unit";
        return ok;
    }
};

}  // namespace

model::Result Session::live_command(const std::string& words, std::string& reply, bool& open) {
    std::istringstream in(words);
    std::string word;
    in >> word;
    open = live_ && live_->is_open();
    if (word == "OPEN") {
        uint64_t seed = 0;
        std::vector<int32_t> prefix;
        if (!(in >> seed)) return error("OPEN <seed> [speech] <ids>");
        bool speech = false;
        if (in >> std::ws; in.peek() == 's') {
            in >> word;
            if (word != "speech") return error("OPEN <seed> [speech] <ids>");
            speech = true;
        }
        for (int64_t t = 0; in >> t;) {
            if (t < 0 || t >= g_.n_vocab) return error("OPEN: an id outside the vocabulary");
            prefix.push_back((int32_t) t);
        }
        if (!live_) live_ = std::make_unique<DuplexSession>(*this);
        live_->keep_speech_states(speech);
        const model::Result r = live_->open(prefix.data(), (int) prefix.size(), seed);
        open = live_->is_open();
        if (!r.ok()) return r;
        reply = "samples=" + std::to_string(live_->unit_samples()) + " length=" + std::to_string(live_->length()) +
                " high=" + std::to_string(live_->limits().high) + " low=" + std::to_string(live_->limits().low);
        return {};
    }
    if (word == "CLOSE") {
        live_.reset();
        open = false;
        reply = "closed";
        return {};
    }
    if (word != "UNIT") return error("the words are OPEN, UNIT and CLOSE");
    if (!open) return error("no session is open");
    std::string path;
    std::getline(in >> std::ws, path);
    UnitFile unit;
    std::string err;
    if (!unit.read(path, err)) return error(err);
    if (!unit.pcm.empty() && (int) unit.pcm.size() != live_->unit_samples())
        return error("the unit's sound is " + std::to_string(unit.pcm.size()) + " samples, the session takes " +
                     std::to_string(live_->unit_samples()));
    DuplexMedia media;
    media.pcm = unit.pcm.empty() ? nullptr : unit.pcm.data();
    for (const std::vector<uint8_t>& f : unit.frames) media.frames.push_back({f.data(), f.size()});
    media.max_slices = unit.max_slices;
    media.text = unit.text.data(), media.n_text = (int) unit.text.size();
    DuplexUnit out;
    const auto t0 = std::chrono::steady_clock::now();
    const model::Result r = live_->unit(media, out);
    open = live_->is_open();
    if (!r.ok()) return r;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (live_->keeps_speech_states()) {
        std::FILE* f = platform::open_file_utf8(path + ".states", "wb");
        const int32_t head[2] = {(int32_t) out.spoken.size(), g_.n_embd};
        bool ok = f && std::fwrite(head, sizeof head, 1, f) == 1;
        for (size_t i = 0; ok && i < out.spoken.size(); ++i) {
            const int32_t id = out.spoken[i];
            ok = std::fwrite(&id, 4, 1, f) == 1 &&
                 std::fwrite(out.hidden.data() + i * (size_t) g_.n_embd, 4, (size_t) g_.n_embd, f) == (size_t) g_.n_embd;
        }
        if (f) std::fclose(f);
        if (!ok) return error("cannot write the unit's states beside its file");
    }
    reply = std::string(out.listen ? "listen" : "speak") + " end=" + (out.end_of_turn ? "1" : "0") + " samples=" +
            std::to_string(live_->unit_samples()) + " length=" + std::to_string(live_->length()) + " dropped=" +
            std::to_string(live_->dropped()) + " ms=" + std::to_string((int) ms) + " spoken=" + std::to_string(out.spoken.size()) +
            " wrote=" + joined(out.read) + " text=" + joined(out.text);
    return {};
}

}  // namespace basalt::models::minicpmo
