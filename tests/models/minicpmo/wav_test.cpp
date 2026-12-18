// tests/models/minicpmo/wav_test.cpp - a WAV file as the audio encoder takes it (CPU only): every sample form the reader
// takes, channels averaged, chunks it does not read skipped, and the resampler held to a sine's own values.
#include "models/minicpmo/audio/wav.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::models::minicpmo;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

void put(std::vector<uint8_t>& out, const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) out.push_back(b[i]);
}
void put32(std::vector<uint8_t>& out, uint32_t v) { put(out, &v, 4); }
void put16(std::vector<uint8_t>& out, uint16_t v) { put(out, &v, 2); }

// A WAV file of `frames` (each `channels` values in [-1, 1]) in the given form. `extensible`: the format chunk's long form,
// and a chunk of odd size ahead of the sound.
std::vector<uint8_t> wav(int tag, int bits, int channels, int rate, const std::vector<double>& values, bool extensible = false) {
    std::vector<uint8_t> body;
    for (const double v : values) {
        if (tag == 3 && bits == 32) {
            const float x = (float) v;
            put(body, &x, 4);
        } else if (tag == 3) {
            put(body, &v, 8);
        } else if (bits == 8) {
            body.push_back((uint8_t) std::lround(v * 127.0 + 128.0));
        } else if (bits == 16) {
            put16(body, (uint16_t) (int16_t) std::lround(v * 32767.0));
        } else if (bits == 24) {
            const int32_t x = (int32_t) std::lround(v * 8388607.0);
            put(body, &x, 3);
        } else {
            put32(body, (uint32_t) (int32_t) std::llround(v * 2147483647.0));
        }
    }
    std::vector<uint8_t> out;
    put(out, "RIFF", 4);
    put32(out, 0);
    put(out, "WAVE", 4);
    put(out, "fmt ", 4);
    put32(out, extensible ? 40 : 16);
    put16(out, (uint16_t) (extensible ? 0xFFFE : tag));
    put16(out, (uint16_t) channels);
    put32(out, (uint32_t) rate);
    put32(out, (uint32_t) (rate * channels * bits / 8));
    put16(out, (uint16_t) (channels * bits / 8));
    put16(out, (uint16_t) bits);
    if (extensible) {
        put16(out, 22);
        put16(out, (uint16_t) bits);
        put32(out, 0);
        put16(out, (uint16_t) tag);
        const uint8_t guid[14] = {0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71};
        put(out, guid, sizeof guid);
        put(out, "LIST", 4);
        put32(out, 5);
        put(out, "abcde\0", 6);        // five bytes and the pad to an even offset
    }
    put(out, "data", 4);
    put32(out, (uint32_t) body.size());
    put(out, body.data(), body.size());
    const uint32_t riff = (uint32_t) out.size() - 8;
    std::memcpy(out.data() + 4, &riff, 4);
    return out;
}

double worst(const std::vector<float>& got, const std::vector<double>& want) {
    if (got.size() != want.size()) return 1e9;
    double w = 0.0;
    for (size_t i = 0; i < got.size(); ++i) w = std::max(w, std::fabs(got[i] - want[i]));
    return w;
}

// A sine of `hz` at `from` Hz, a second of it, resampled to 16 kHz: its largest difference from the sine's own values
// away from the two ends, and the largest value there.
void tone(int from, double hz, double& diff, double& peak, size_t& n_out) {
    const double pi = 3.14159265358979323846;
    std::vector<float> in((size_t) from);
    for (int i = 0; i < from; ++i) in[(size_t) i] = (float) std::sin(2.0 * pi * hz * i / from);
    const std::vector<float> out = resample(in, from, 16000);
    n_out = out.size();
    diff = peak = 0.0;
    for (size_t j = 400; j + 400 < out.size(); ++j) {
        diff = std::max(diff, std::fabs(out[j] - std::sin(2.0 * pi * hz * (double) j / 16000.0)));
        peak = std::max(peak, (double) std::fabs(out[j]));
    }
}

}  // namespace

int main() {
    const std::vector<double> ramp = {0.0, 0.25, -0.25, 0.5, -0.5, 0.999, -0.999, 0.125};
    std::vector<float> pcm;
    std::string err;
    const struct { int tag, bits; double tol; const char* name; } forms[] = {
        {1, 8, 1.0 / 64, "8-bit"}, {1, 16, 1e-4, "16-bit"}, {1, 24, 1e-6, "24-bit"}, {1, 32, 1e-7, "32-bit"},
        {3, 32, 1e-7, "float"},    {3, 64, 1e-7, "double"}};
    for (const auto& f : forms) {
        const std::vector<uint8_t> file = wav(f.tag, f.bits, 1, 16000, ramp);
        check(is_wav(file.data(), file.size()) && read_wav(file.data(), file.size(), pcm, err) && worst(pcm, ramp) <= f.tol,
              std::string(f.name) + " samples read as their values (" + err + ")");
    }
    {   // two channels are their mean; the long format chunk and a chunk that is not sound are read past
        const std::vector<double> lr = {0.5, -0.25, 0.1, 0.3, -0.8, -0.2};
        const std::vector<uint8_t> file = wav(1, 16, 2, 16000, lr, true);
        check(read_wav(file.data(), file.size(), pcm, err) && worst(pcm, {0.125, 0.2, -0.5}) <= 1e-4, "two channels are averaged (" + err + ")");
    }
    {   // a sound file whose size was never written (a stream saved as it came)
        std::vector<uint8_t> file = wav(1, 16, 1, 16000, ramp);
        const uint32_t unset = 0xFFFFFFFFu;
        std::memcpy(file.data() + file.size() - ramp.size() * 2 - 4, &unset, 4);
        check(read_wav(file.data(), file.size(), pcm, err) && worst(pcm, ramp) <= 1e-4, "an unset size reads to the file's end");
    }
    {   // what is refused
        const std::vector<uint8_t> adpcm = wav(2, 16, 1, 16000, ramp), none = wav(1, 16, 1, 16000, {});
        const uint8_t png[12] = {0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 0};
        check(!is_wav(png, sizeof png) && !read_wav(png, sizeof png, pcm, err), "a picture is not a sound");
        check(!read_wav(adpcm.data(), adpcm.size(), pcm, err), "a compressed form is refused");
        check(!read_wav(none.data(), none.size(), pcm, err), "a file with no sound is refused");
        check(!read_wav(adpcm.data(), 30, pcm, err), "a file cut inside its format is refused");
    }
    // the resampler: a tone under the new rate's half keeps its values, one above it is gone
    for (const int from : {48000, 44100, 22050, 8000, 96000}) {
        double diff = 0.0, peak = 0.0;
        size_t n = 0;
        tone(from, 440.0, diff, peak, n);
        check(n == 16000 && diff < 1e-3, "440 Hz from " + std::to_string(from) + " Hz keeps its values: worst " + std::to_string(diff));
    }
    {
        double diff = 0.0, peak = 0.0;
        size_t n = 0;
        tone(48000, 6000.0, diff, peak, n);
        check(diff < 5e-3, "6 kHz from 48 kHz keeps its values: worst " + std::to_string(diff));
        tone(48000, 12000.0, diff, peak, n);
        check(peak < 1e-3, "12 kHz from 48 kHz is filtered out: largest " + std::to_string(peak));
    }
    {   // a rate that shares little with 16 kHz, and the length's rule
        std::vector<float> in(11025, 0.5f);
        const std::vector<float> out = resample(in, 11025, 16000);
        check(out.size() == 16000 && std::fabs(out[8000] - 0.5f) < 1e-6f, "a constant stays the constant, at ceil(n * to / from) samples");
        check(resample(in, 16000, 16000) == in, "the encoder's own rate is passed through");
    }
    {   // a 44.1 kHz stereo file end to end
        std::vector<double> v;
        const double pi = 3.14159265358979323846;
        for (int i = 0; i < 44100; ++i) {
            const double s = 0.5 * std::sin(2.0 * pi * 1000.0 * i / 44100.0);
            v.push_back(s), v.push_back(s);
        }
        const std::vector<uint8_t> file = wav(1, 16, 2, 44100, v);
        double w = 0.0;
        const bool ok = read_wav(file.data(), file.size(), pcm, err);
        for (size_t j = 400; ok && j + 400 < pcm.size(); ++j) w = std::max(w, std::fabs(pcm[j] - 0.5 * std::sin(2.0 * pi * 1000.0 * (double) j / 16000.0)));
        check(ok && pcm.size() == 16000 && w < 2e-3, "a 44.1 kHz stereo file is a second at 16 kHz: worst " + std::to_string(w));
    }
    if (failures) {
        std::printf("FAILED: %d\n", failures);
        return 1;
    }
    std::printf("ok: the sample forms, the channels, the chunks, the refusals and the resampler\n");
    return 0;
}
