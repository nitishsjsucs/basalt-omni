// src/models/minicpmo/audio/reference.cpp - see reference.hpp.
#include "models/minicpmo/audio/reference.hpp"

#include "cpu_pool.hpp"
#include "gemm_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace basalt::models::minicpmo {
namespace {

constexpr int kBins = kMelFft / 2 + 1;
constexpr double kPi = 3.14159265358979323846;

// The slaney mel scale and its filter bank [kBins][kMelBands], as transformers' mel_filter_bank builds Whisper's
// (0 to 8,000 Hz, slaney norm), in double.
double hz_to_mel(double f) { return f >= 1000.0 ? 15.0 + std::log(f / 1000.0) * (27.0 / std::log(6.4)) : 3.0 * f / 200.0; }
double mel_to_hz(double m) { return m >= 15.0 ? 1000.0 * std::exp(std::log(6.4) / 27.0 * (m - 15.0)) : 200.0 * m / 3.0; }

std::vector<float> mel_filters() {
    std::vector<double> edge((size_t) kMelBands + 2);
    const double lo = hz_to_mel(0.0), hi = hz_to_mel(kAudioRate / 2.0);
    for (int i = 0; i < kMelBands + 2; ++i) edge[(size_t) i] = mel_to_hz(lo + (hi - lo) * i / (kMelBands + 1));
    std::vector<float> out((size_t) kBins * kMelBands);
    for (int f = 0; f < kBins; ++f) {
        const double hz = (kAudioRate / 2.0) * f / (kBins - 1);
        for (int m = 0; m < kMelBands; ++m) {
            const double down = (hz - edge[(size_t) m]) / (edge[(size_t) m + 1] - edge[(size_t) m]);
            const double up = (edge[(size_t) m + 2] - hz) / (edge[(size_t) m + 2] - edge[(size_t) m + 1]);
            out[(size_t) f * kMelBands + m] = (float) (std::max(0.0, std::min(down, up)) * 2.0 / (edge[(size_t) m + 2] - edge[(size_t) m]));
        }
    }
    return out;
}

void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int cols, float eps) {
    for (int t = 0; t < n; ++t) {
        const float* r = x + (size_t) t * cols;
        double mean = 0, var = 0;
        for (int i = 0; i < cols; ++i) mean += r[i];
        mean /= cols;
        for (int i = 0; i < cols; ++i) var += (r[i] - mean) * (r[i] - mean);
        const float inv = (float) (1.0 / std::sqrt(var / cols + (double) eps)), m = (float) mean;
        float* o = y + (size_t) t * cols;
        for (int i = 0; i < cols; ++i) o[i] = (r[i] - m) * inv * w[i] + b[i];
    }
}

float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752440f)); }

}  // namespace

std::vector<float> mel_frames(const float* pcm, int n, int total, int frames, bool dynamic) {
    // the buffer the transform sees: the samples, zeros up to `total`, and half a window reflected at each end
    const int half = kMelFft / 2;
    std::vector<float> x((size_t) total + 2 * half, 0.f);
    std::copy_n(pcm, n, x.begin() + half);
    for (int i = 0; i < half; ++i) {
        x[(size_t) (half - 1 - i)] = x[(size_t) (half + 1 + i)];
        x[(size_t) (half + total + i)] = x[(size_t) (half + total - 2 - i)];
    }
    std::vector<float> win((size_t) kMelFft), co((size_t) kBins * kMelFft), si((size_t) kBins * kMelFft);
    for (int i = 0; i < kMelFft; ++i) win[(size_t) i] = (float) (0.5 - 0.5 * std::cos(2.0 * kPi * i / kMelFft));
    for (int f = 0; f < kBins; ++f)
        for (int i = 0; i < kMelFft; ++i) {
            const double a = 2.0 * kPi * (double) ((int64_t) f * i % kMelFft) / kMelFft;
            co[(size_t) f * kMelFft + i] = (float) std::cos(a), si[(size_t) f * kMelFft + i] = (float) std::sin(a);
        }
    const std::vector<float> filt = mel_filters();
    // the frames a sample of sound reaches, which the floor's maximum is over: the rest of the buffer is silence, the least
    // a frame can be
    const int reach = std::min(total / kMelHop, (n + half - 1) / kMelHop + 1);
    std::vector<float> out((size_t) kMelBands * frames), w((size_t) kMelFft), power((size_t) kBins);
    float top = -INFINITY;
    for (int t = 0; t < std::max(frames, reach); ++t) {
        const float* s = x.data() + (size_t) t * kMelHop;   // the window centred on sample t * hop
        for (int i = 0; i < kMelFft; ++i) w[(size_t) i] = s[i] * win[(size_t) i];
        for (int f = 0; f < kBins; ++f) {
            float re = 0, im = 0;
            const float *c = co.data() + (size_t) f * kMelFft, *d = si.data() + (size_t) f * kMelFft;
            for (int i = 0; i < kMelFft; ++i) re += w[(size_t) i] * c[i], im -= w[(size_t) i] * d[i];
            power[(size_t) f] = re * re + im * im;
        }
        for (int m = 0; m < kMelBands; ++m) {
            float e = 0;
            for (int f = 0; f < kBins; ++f) e += filt[(size_t) f * kMelBands + m] * power[(size_t) f];
            const float v = std::log10(std::max(e, 1e-10f));
            if (t < frames) out[(size_t) m * frames + t] = v;
            top = std::max(top, v);
        }
    }
    const float floor = dynamic ? top - 8.0f : -10.0f;
    for (float& v : out) v = (std::max(v, floor) + 4.0f) / 4.0f;
    return out;
}

// A clip is zero-padded to 30 s before the transform and floored by its largest value.
std::vector<float> mel_clip(const float* pcm, int n, int& frames) {
    frames = (n + kMelHop - 1) / kMelHop;
    return mel_frames(pcm, n, std::max(n, 30 * kAudioRate), frames, true);
}

bool AudioReference::init(const OmniSection& s, int n_embd, int threads, std::string& err) {
    const int E = kAudioWidth, F = kAudioMlp, D = n_embd;
    n_embd_ = n_embd;
    threads_ = threads > 0 ? threads : (int) std::max(1u, std::thread::hardware_concurrency());
    err.clear();
    const auto w = [&](const std::string& name, std::initializer_list<int64_t> shape) -> const uint16_t* {
        const OmniSection::Tensor* t = err.empty() ? s.find(name, shape, err) : nullptr;
        return t ? t->data : nullptr;
    };
    const auto f = [&](const std::string& name, int64_t n, std::vector<float>& out) {
        if (err.empty()) s.floats(name, {n}, out, err);
    };
    // a convolution [out][in][3] is already a product's matrix [out][in * 3]: column (channel, tap)
    if (const uint16_t* c1 = w("apm.conv1.weight", {E, kMelBands, 3})) conv1_.assign(c1, c1 + (size_t) E * kMelBands * 3);
    if (const uint16_t* c2 = w("apm.conv2.weight", {E, E, 3})) conv2_.assign(c2, c2 + (size_t) E * E * 3);
    f("apm.conv1.bias", E, bc1_), f("apm.conv2.bias", E, bc2_);
    pos_ = w("apm.embed_positions.weight", {kAudioPositions, E});
    layers_.assign((size_t) kAudioLayers, Layer{});
    for (int l = 0; l < kAudioLayers; ++l) {
        Layer& y = layers_[(size_t) l];
        const std::string b = "apm.layers." + std::to_string(l) + ".";
        f(b + "self_attn_layer_norm.weight", E, y.ln1w), f(b + "self_attn_layer_norm.bias", E, y.ln1b);
        f(b + "final_layer_norm.weight", E, y.ln2w), f(b + "final_layer_norm.bias", E, y.ln2b);
        y.wq = w(b + "self_attn.q_proj.weight", {E, E}), f(b + "self_attn.q_proj.bias", E, y.bq);
        y.wk = w(b + "self_attn.k_proj.weight", {E, E});
        y.wv = w(b + "self_attn.v_proj.weight", {E, E}), f(b + "self_attn.v_proj.bias", E, y.bv);
        y.wo = w(b + "self_attn.out_proj.weight", {E, E}), f(b + "self_attn.out_proj.bias", E, y.bo);
        y.w1 = w(b + "fc1.weight", {F, E}), f(b + "fc1.bias", F, y.b1);
        y.w2 = w(b + "fc2.weight", {E, F}), f(b + "fc2.bias", E, y.b2);
    }
    f("apm.layer_norm.weight", E, lnw_), f("apm.layer_norm.bias", E, lnb_);
    wp1_ = w("audio_projection_layer.linear1.weight", {D, E}), f("audio_projection_layer.linear1.bias", D, bp1_);
    wp2_ = w("audio_projection_layer.linear2.weight", {D, D}), f("audio_projection_layer.linear2.bias", D, bp2_);
    return err.empty();
}

std::vector<float> AudioReference::stem(const float* mel, int frames) const {
    const int E = kAudioWidth, T2 = (frames - 1) / 2 + 1;
    // conv1 (stride 1, padding 1): row t holds the three taps of every band around frame t
    std::vector<float> x1((size_t) frames * kMelBands * 3, 0.f), h1((size_t) frames * E);
    for (int t = 0; t < frames; ++t)
        for (int c = 0; c < kMelBands; ++c)
            for (int k = 0; k < 3; ++k) {
                const int u = t - 1 + k;
                if (u >= 0 && u < frames) x1[((size_t) t * kMelBands + c) * 3 + k] = mel[(size_t) c * frames + u];
            }
    vision::gemm_bf16w(x1.data(), conv1_.data(), h1.data(), frames, E, kMelBands * 3, threads_, false);
    for (size_t i = 0; i < h1.size(); ++i) h1[i] = gelu(h1[i] + bc1_[i % (size_t) E]);
    // conv2 (stride 2, padding 1)
    std::vector<float> x2((size_t) T2 * E * 3, 0.f), h2((size_t) T2 * E);
    for (int t = 0; t < T2; ++t)
        for (int k = 0; k < 3; ++k) {
            const int u = 2 * t - 1 + k;
            if (u < 0 || u >= frames) continue;
            for (int c = 0; c < E; ++c) x2[((size_t) t * E + c) * 3 + k] = h1[(size_t) u * E + c];
        }
    vision::gemm_bf16w(x2.data(), conv2_.data(), h2.data(), T2, E, E * 3, threads_, false);
    for (size_t i = 0; i < h2.size(); ++i) h2[i] = gelu(h2[i] + bc2_[i % (size_t) E]);
    return h2;
}

bool AudioReference::append(AudioState& st, const float* frames, int n, std::vector<float>& rows, std::string& err) const {
    const int E = kAudioWidth, F = kAudioMlp, D = n_embd_, hd = E / kAudioHeads, th = threads_;
    if (n < 1 || st.frames + n > kAudioPositions) {
        err = "the audio encoder has positions for 30 s";
        return false;
    }
    if (st.K.empty()) st.K.assign((size_t) kAudioLayers, {}), st.V.assign((size_t) kAudioLayers, {});
    const auto gemm = [&](const float* X, const uint16_t* W, float* Y, int M, int N, int K) { vision::gemm_bf16w(X, W, Y, M, N, K, th, false); };
    std::vector<float> x((size_t) n * E), h((size_t) n * E), q((size_t) n * E), a((size_t) n * E), g((size_t) n * F);
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < E; ++i) x[(size_t) t * E + i] = frames[(size_t) t * E + i] + bf16_to_f32(pos_[(size_t) (st.frames + t) * E + i]);
    const int keys = st.frames + n;
    const float scale = 1.0f / std::sqrt((float) hd);
    for (int l = 0; l < kAudioLayers; ++l) {
        const Layer& y = layers_[(size_t) l];
        std::vector<float>&K = st.K[(size_t) l], &V = st.V[(size_t) l];
        K.resize((size_t) keys * E), V.resize((size_t) keys * E);
        layer_norm(x.data(), y.ln1w.data(), y.ln1b.data(), h.data(), n, E, 1e-5f);
        gemm(h.data(), y.wq, q.data(), n, E, E);
        gemm(h.data(), y.wk, K.data() + (size_t) st.frames * E, n, E, E);
        gemm(h.data(), y.wv, V.data() + (size_t) st.frames * E, n, E, E);
        for (int t = 0; t < n; ++t)
            for (int i = 0; i < E; ++i) {
                q[(size_t) t * E + i] = (q[(size_t) t * E + i] + y.bq[(size_t) i]) * scale;
                V[(size_t) (st.frames + t) * E + i] += y.bv[(size_t) i];
            }
        vision::vision_parallel_for(n * kAudioHeads, th, [&](int lo, int hi) {   // every new frame over every key
            std::vector<float> p((size_t) keys);
            for (int u = lo; u < hi; ++u) {
                const int t = u / kAudioHeads, hh = u % kAudioHeads;
                const float* qr = q.data() + (size_t) t * E + (size_t) hh * hd;
                float mx = -INFINITY;
                for (int k = 0; k < keys; ++k) {
                    const float* kr = K.data() + (size_t) k * E + (size_t) hh * hd;
                    float s = 0;
                    for (int i = 0; i < hd; ++i) s += qr[i] * kr[i];
                    mx = std::max(mx, p[(size_t) k] = s);
                }
                double sum = 0;
                for (int k = 0; k < keys; ++k) sum += (p[(size_t) k] = std::exp(p[(size_t) k] - mx));
                float* o = a.data() + (size_t) t * E + (size_t) hh * hd;
                std::fill(o, o + hd, 0.f);
                for (int k = 0; k < keys; ++k) {
                    const float wgt = (float) (p[(size_t) k] / sum);
                    const float* vr = V.data() + (size_t) k * E + (size_t) hh * hd;
                    for (int i = 0; i < hd; ++i) o[i] += wgt * vr[i];
                }
            }
        });
        gemm(a.data(), y.wo, h.data(), n, E, E);
        for (size_t i = 0; i < x.size(); ++i) x[i] += h[i] + y.bo[i % (size_t) E];
        layer_norm(x.data(), y.ln2w.data(), y.ln2b.data(), h.data(), n, E, 1e-5f);
        gemm(h.data(), y.w1, g.data(), n, F, E);
        for (size_t i = 0; i < g.size(); ++i) g[i] = gelu(g[i] + y.b1[i % (size_t) F]);
        gemm(g.data(), y.w2, h.data(), n, E, F);
        for (size_t i = 0; i < x.size(); ++i) x[i] += h[i] + y.b2[i % (size_t) E];
    }
    st.frames = keys;
    layer_norm(x.data(), lnw_.data(), lnb_.data(), h.data(), n, E, 1e-5f);
    // the projection at every frame, then the mean of each kAudioPool frames
    std::vector<float> p1((size_t) n * D), p2((size_t) n * D);
    gemm(h.data(), wp1_, p1.data(), n, D, E);
    for (size_t i = 0; i < p1.size(); ++i) p1[i] = std::max(0.f, p1[i] + bp1_[i % (size_t) D]);
    gemm(p1.data(), wp2_, p2.data(), n, D, D);
    const int out = n / kAudioPool;
    rows.assign((size_t) out * D, 0.f);
    for (int r = 0; r < out; ++r)
        for (int j = 0; j < kAudioPool; ++j)
            for (int i = 0; i < D; ++i) rows[(size_t) r * D + i] += (p2[(size_t) (r * kAudioPool + j) * D + i] + bp2_[(size_t) i]) / (float) kAudioPool;
    return true;
}

bool AudioReference::unit(AudioStream& st, const float* pcm, std::vector<float>& rows, std::string& err) const {
    const int n = st.unit_samples();
    st.pcm.insert(st.pcm.end(), pcm, pcm + n);
    // the buffer slides by 10 s once it holds 30 s
    if ((int) st.pcm.size() >= 30 * kAudioRate) {
        st.pcm.erase(st.pcm.begin(), st.pcm.begin() + 10 * kAudioRate);
        st.base_frame += 10 * kAudioRate / kMelHop;
    }
    // the whole buffer's mel, as the checkpoint recomputes it: no floor in a stream's first 5 s, then the buffer's largest
    // value less 8; a frame is given out once its window holds no sample still to come
    const int len = (int) st.pcm.size(), full = len / kMelHop;
    const int64_t stable = st.base_frame + std::min(full, (len - kMelFft / 2) / kMelHop + 1);
    const int64_t core0 = st.emitted, core1 = core0 + kUnitSamples / kMelHop;
    if (stable < core1 + kUnitMargin) {
        err = "an audio unit that is not a unit's samples";
        return false;
    }
    const std::vector<float> all = mel_frames(st.pcm.data(), len, len, full, len >= 5 * kAudioRate);
    const int lead = core0 > 0 ? kUnitMargin : 0;
    const int from = (int) (core0 - lead - st.base_frame), m = (int) (core1 + kUnitMargin - (core0 - lead));
    if (from < 0 || from + m > full) {
        err = "an audio unit past the buffer";
        return false;
    }
    std::vector<float> mel((size_t) kMelBands * m);
    for (int c = 0; c < kMelBands; ++c) std::copy_n(all.data() + (size_t) c * full + from, (size_t) m, mel.data() + (size_t) c * m);
    st.emitted = core1;
    ++st.units;
    // the encoder: its state starts over when the unit's frames, margins included, would reach its last position
    if (st.enc.frames + (m - 1) / 2 + 1 >= kAudioPositions) st.enc = AudioState{};
    const std::vector<float> f = stem(mel.data(), m);
    const int drop_front = lead > 0 ? (lead + 1) / 2 : 0, drop_back = (kUnitMargin + 1) / 2;
    const int kept = (int) (f.size() / kAudioWidth) - drop_front - drop_back;
    return append(st.enc, f.data() + (size_t) drop_front * kAudioWidth, kept, rows, err);
}

bool AudioReference::encode_clip(const float* pcm, int n, std::vector<float>& rows, int& n_rows, std::string& err) const {
    if (n < 1 || n > 30 * kAudioRate) {
        err = "an audio clip of 1 sample to 30 s at 16 kHz";
        return false;
    }
    int frames = 0;
    const std::vector<float> mel = mel_clip(pcm, n, frames);
    const std::vector<float> f = stem(mel.data(), frames);
    const int T2 = (int) (f.size() / kAudioWidth);
    AudioState st;
    rows.clear();
    for (int t0 = 0; t0 < T2; t0 += kAudioChunk) {
        std::vector<float> part;
        if (!append(st, f.data() + (size_t) t0 * kAudioWidth, std::min(kAudioChunk, T2 - t0), part, err)) return false;
        rows.insert(rows.end(), part.begin(), part.end());
    }
    n_rows = (int) (rows.size() / (size_t) n_embd_);
    return true;
}

bool AudioReference::encode_sound(const float* pcm, int64_t n, std::vector<float>& rows, int& n_rows, std::string& err) const {
    const int64_t piece = (int64_t) 30 * kAudioRate;
    rows.clear();
    for (int64_t at = 0; at < n; at += piece) {
        std::vector<float> part;
        int got = 0;
        if (!encode_clip(pcm + at, (int) std::min(piece, n - at), part, got, err)) return false;
        rows.insert(rows.end(), part.begin(), part.end());
    }
    n_rows = (int) (rows.size() / (size_t) n_embd_);
    if (n_rows < 1) {
        err = "the sound is too short: under a tenth of a second";
        return false;
    }
    return true;
}

}  // namespace basalt::models::minicpmo
