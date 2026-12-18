// src/models/minicpmo/audio/wav.cpp - see wav.hpp.
#include "models/minicpmo/audio/wav.hpp"

#include "models/minicpmo/audio/reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace basalt::models::minicpmo {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kZeros = 16;            // the sinc's zero crossings a side
constexpr double kRolloff = 0.95, kBeta = 8.6;

uint32_t le32(const uint8_t* p) { return (uint32_t) p[0] | (uint32_t) p[1] << 8 | (uint32_t) p[2] << 16 | (uint32_t) p[3] << 24; }
uint16_t le16(const uint8_t* p) { return (uint16_t) (p[0] | p[1] << 8); }

// The modified Bessel function of the first kind, order 0, by its series.
double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    for (int k = 1; k < 64; ++k) {
        term *= (x / (2.0 * k)) * (x / (2.0 * k));
        sum += term;
        if (term < 1e-17 * sum) break;
    }
    return sum;
}

}  // namespace

bool is_wav(const uint8_t* data, size_t bytes) {
    return bytes >= 12 && !std::memcmp(data, "RIFF", 4) && !std::memcmp(data + 8, "WAVE", 4);
}

std::vector<float> resample(const std::vector<float>& in, int from, int to) {
    if (from == to || in.empty() || from < 1 || to < 1) return in;
    const int64_t g = std::gcd((int64_t) from, (int64_t) to);
    const int64_t L = to / g, M = from / g;          // output j stands at input position j * M / L
    const double r = kRolloff * std::min(1.0, (double) to / (double) from);
    const int W = (int) std::ceil(kZeros / r);        // taps a side
    const int taps = 2 * W;
    const double i0 = bessel_i0(kBeta);
    std::vector<float> table((size_t) L * taps);
    for (int64_t ph = 0; ph < L; ++ph) {
        const double frac = (double) ph / (double) L;
        double sum = 0.0;
        std::vector<double> h((size_t) taps);
        for (int k = 0; k < taps; ++k) {
            const double d = (double) (k - W + 1) - frac;       // the tap's input sample less the output's position
            const double u = d / W;
            const double x = kPi * r * d;
            const double win = std::fabs(u) < 1.0 ? bessel_i0(kBeta * std::sqrt(1.0 - u * u)) / i0 : 0.0;
            h[(size_t) k] = (std::fabs(x) < 1e-12 ? 1.0 : std::sin(x) / x) * win;
            sum += h[(size_t) k];
        }
        for (int k = 0; k < taps; ++k) table[(size_t) ph * taps + k] = (float) (h[(size_t) k] / sum);
    }
    const int64_t n = (int64_t) in.size();
    const int64_t out_n = (n * L + M - 1) / M;
    std::vector<float> out((size_t) out_n);
    for (int64_t j = 0; j < out_n; ++j) {
        const int64_t at = j * M / L, ph = j * M % L;
        const float* h = table.data() + (size_t) ph * taps;
        const int64_t first = at - W + 1;
        const int k0 = (int) std::max<int64_t>(0, -first), k1 = (int) std::min<int64_t>(taps, n - first);
        double acc = 0.0;
        for (int k = k0; k < k1; ++k) acc += (double) h[k] * in[(size_t) (first + k)];
        out[(size_t) j] = (float) acc;
    }
    return out;
}

bool read_wav(const uint8_t* data, size_t bytes, std::vector<float>& pcm, std::string& err) {
    if (!is_wav(data, bytes)) {
        err = "not a WAV file";
        return false;
    }
    int tag = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    const uint8_t* body = nullptr;
    size_t body_bytes = 0;
    for (size_t at = 12; at + 8 <= bytes && !body;) {
        const uint32_t size = le32(data + at + 4);
        const uint8_t* chunk = data + at + 8;
        const size_t left = bytes - at - 8;
        if (!std::memcmp(data + at, "fmt ", 4)) {
            if (size < 16 || left < size) break;
            tag = le16(chunk), channels = le16(chunk + 2), rate = le32(chunk + 4), bits = le16(chunk + 14);
            if (tag == 0xFFFE && size >= 40) tag = le16(chunk + 24);     // the extensible form: the sub-format's first field
        } else if (!std::memcmp(data + at, "data", 4)) {
            body = chunk;
            body_bytes = std::min<size_t>(left, size == 0 || size == 0xFFFFFFFFu ? left : size);   // a streamed file's size is unset
        }
        at += 8 + (size_t) size + (size & 1);
    }
    const bool integer = tag == 1 && (bits == 8 || bits == 16 || bits == 24 || bits == 32);
    const bool real = tag == 3 && (bits == 32 || bits == 64);
    if (!body || channels < 1 || channels > 64 || rate < 1000 || rate > 768000 || !(integer || real)) {
        err = "a WAV file of integer PCM (8, 16, 24 or 32 bits) or float (32 or 64 bits) at 1 to 768 kHz";
        return false;
    }
    const size_t width = (size_t) bits / 8, frames = body_bytes / (width * (size_t) channels);
    if (frames == 0) {
        err = "the WAV file holds no sound";
        return false;
    }
    std::vector<float> mono(frames);
    for (size_t f = 0; f < frames; ++f) {
        double sum = 0.0;
        for (int c = 0; c < channels; ++c) {
            const uint8_t* p = body + (f * (size_t) channels + (size_t) c) * width;
            double v = 0.0;
            if (real && bits == 32) {
                float x;
                std::memcpy(&x, p, 4);
                v = x;
            } else if (real) {
                std::memcpy(&v, p, 8);
            } else if (bits == 8) {
                v = ((int) p[0] - 128) / 128.0;
            } else if (bits == 16) {
                v = (int16_t) le16(p) / 32768.0;
            } else if (bits == 24) {
                v = ((int32_t) ((uint32_t) p[0] << 8 | (uint32_t) p[1] << 16 | (uint32_t) p[2] << 24) >> 8) / 8388608.0;
            } else {
                v = (int32_t) le32(p) / 2147483648.0;
            }
            sum += std::isfinite(v) ? v : 0.0;
        }
        mono[f] = (float) (sum / channels);
    }
    pcm = resample(mono, (int) rate, kAudioRate);
    return true;
}

}  // namespace basalt::models::minicpmo
