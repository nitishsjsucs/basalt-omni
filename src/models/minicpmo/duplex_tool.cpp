// src/models/minicpmo/duplex_tool.cpp - minicpmo_duplex_run: a sound file played to a duplex session a unit at a time, on
// the card, from a real pack (not a ctest: it needs the pack and a GPU).
//   minicpmo_duplex_run PACK.basalt SOUND.wav PREFIX_IDS [--frame FILE]... [--slices N] [--seed N] [--context N] [--units N]
// PREFIX_IDS is the session's system turn as token ids, comma-separated (<|im_start|>system\n ... <|im_end|>). Each
// --frame is a picture one unit reads with its second of sound, in order; the units after the last frame hear only. One
// line a unit goes to standard output: whether the model listened or spoke, the ids it wrote, the time the unit took.
// port/verify/duplex_run.py writes the prefix's ids and reads the written ids back as text.
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "models/minicpmo/adapter.hpp"
#include "models/minicpmo/audio/wav.hpp"
#include "models/minicpmo/duplex_session.hpp"
#include "models/minicpmo/session_internal.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::minicpmo;

namespace {

const char* kTag = "basalt minicpmo duplex";

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream in(path, std::ios::binary);
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return (bool) in || in.eof();
}

std::string joined(const std::vector<int>& ids) {
    std::string s;
    for (const int t : ids) s += (s.empty() ? "" : ",") + std::to_string(t);
    return s.empty() ? "-" : s;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        log::raw("usage: minicpmo_duplex_run PACK.basalt SOUND.wav PREFIX_IDS [--frame FILE]... [--slices N] [--seed N] [--context N] [--units N]\n");
        return 2;
    }
    std::vector<std::string> frames;
    int slices = 1, units = 1 << 30;
    uint64_t seed = 1;
    int64_t context = 8192;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--frame")) frames.push_back(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--slices")) slices = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seed")) seed = std::strtoull(argv[i + 1], nullptr, 10);
        else if (!std::strcmp(argv[i], "--context")) context = std::atoll(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--units")) units = std::atoi(argv[i + 1]);
    }
    std::vector<int32_t> prefix;
    for (const char* p = argv[3]; *p;) {
        char* end = nullptr;
        prefix.push_back((int32_t) std::strtol(p, &end, 10));
        if (end == p) {
            log::error(kTag, "PREFIX_IDS is token ids with commas between");
            return 2;
        }
        p = *end == ',' ? end + 1 : end;
    }
    std::vector<uint8_t> bytes;
    std::vector<float> pcm;
    std::string err;
    if (!read_file(argv[2], bytes) || !read_wav(bytes.data(), bytes.size(), pcm, err)) {
        log::error(kTag, "%s: %s", argv[2], err.empty() ? "cannot read it" : err.c_str());
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> adapter = make_adapter();
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.max_context = context;
    req.sessions = 1;
    req.vision = true;
    model::Started started;
    if (const model::Result e = adapter->start(req, started); !e.ok()) {
        log::error(kTag, "%s: %s", argv[1], e.message.c_str());
        return 1;
    }
    Session* session = started.sessions.empty() ? nullptr : dynamic_cast<Session*>(started.sessions[0].get());
    if (!session) {
        log::error(kTag, "the start made no session");
        return 1;
    }
    DuplexSession duplex(*session);
    if (const model::Result e = duplex.open(prefix.data(), (int) prefix.size(), seed); !e.ok()) {
        log::error(kTag, "%s", e.message.c_str());
        return 1;
    }
    std::printf("session: a prefix of %zu tokens, the window %lld down to %lld positions, %.1f s of sound\n", prefix.size(),
                (long long) duplex.limits().high, (long long) duplex.limits().low, (double) pcm.size() / kAudioRate);
    size_t at = 0;
    double total_ms = 0.0;
    int n = 0, spoke = 0;
    for (; n < units && at + (size_t) duplex.unit_samples() <= pcm.size(); ++n) {
        DuplexMedia in;
        in.pcm = pcm.data() + at;
        in.max_slices = slices;
        at += (size_t) duplex.unit_samples();
        std::vector<uint8_t> frame;
        if ((size_t) n < frames.size()) {
            if (!read_file(frames[(size_t) n], frame) || frame.empty()) {
                log::error(kTag, "%s: cannot read it", frames[(size_t) n].c_str());
                return 1;
            }
            in.frames.push_back({frame.data(), frame.size()});
        }
        DuplexUnit out;
        const auto t0 = std::chrono::steady_clock::now();
        if (const model::Result e = duplex.unit(in, out); !e.ok()) {
            log::error(kTag, "unit %d: %s", n, e.message.c_str());
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        total_ms += ms;
        spoke += !out.listen;
        std::printf("unit %d %s%s wrote=%s text=%s ms=%.0f length=%lld dropped=%lld\n", n, out.listen ? "listen" : "speak",
                    out.end_of_turn ? " end" : "", joined(out.read).c_str(), joined(out.text).c_str(), ms, (long long) duplex.length(),
                    (long long) duplex.dropped());
        std::fflush(stdout);
    }
    std::printf("%d units, %d spoken, %.0f ms a unit\n", n, spoke, n ? total_ms / n : 0.0);
    return 0;
}
