// src/models/minicpmo/audio/reference.hpp - MiniCPM-o's audio input on the CPU, in the checkpoint's maths: Whisper's mel
// front end, the Whisper-medium encoder with the cache that makes it streamable, the projection to the text model's width
// and the pooling to 10 rows a second. fp32 activations, the weights BF16 as the pack's omni/audio section holds them.
// It is the reference the card's encoder is checked against, itself checked against the checkpoint's modules.
#pragma once

#include "models/minicpmo/omni_section.hpp"

#include <string>
#include <vector>

namespace basalt::models::minicpmo {

constexpr int kAudioRate = 16000;        ///< samples a second
constexpr int kMelBands = 80, kMelFft = 400, kMelHop = 160;
constexpr int kAudioWidth = 1024, kAudioHeads = 16, kAudioMlp = 4096, kAudioLayers = 24;
constexpr int kAudioPositions = 1500;    ///< frames the encoder has positions for: 30 s
constexpr int kAudioChunk = 50;          ///< encoder frames a second: a frame sees its own second and every earlier one
constexpr int kAudioPool = 5;            ///< encoder frames averaged into one row: 10 rows a second

/// The mel of a clip of `n` samples (at most 30 s) as the checkpoint's feature extractor gives it: [kMelBands][frames],
/// frames = ceil(n / kMelHop). The clip is zero-padded to 30 s before the transform (reflected at the buffer's two ends),
/// and the floor is the largest value less 8.
std::vector<float> mel_clip(const float* pcm, int n, int& frames);

/// The mel of the first `frames` frames of a buffer of `total` samples whose first `n` are `pcm` and the rest zeros, half a
/// window reflected at the buffer's two ends: [kMelBands][frames]. `dynamic`: floored at the largest value less 8.
std::vector<float> mel_frames(const float* pcm, int n, int total, int frames, bool dynamic);

/// One stream's encoder state: every layer's keys and values of the frames read so far.
struct AudioState {
    std::vector<std::vector<float>> K, V;    ///< [layer][frames][kAudioWidth]
    int frames = 0;
};

constexpr int kUnitSamples = kAudioRate;                 ///< a duplex unit's samples: one second
constexpr int kFirstUnitSamples = 16480;                 ///< the first unit's: 1,035 ms on the hop grid
constexpr int kUnitMargin = 2;                           ///< mel frames of real sound a unit carries on each side

/// A live stream as the checkpoint's duplex session reads it, a unit at a time: the waveform kept for the mel (it slides by
/// 10 s once it holds 30), the mel frames given out so far, the encoder's state.
struct AudioStream {
    std::vector<float> pcm;
    int64_t base_frame = 0;      ///< the stream's mel frame at the buffer's first sample
    int64_t emitted = 0;         ///< mel frames given out (the units' own, margins aside)
    int units = 0;
    AudioState enc;
    /// The samples the next unit takes.
    int unit_samples() const { return units == 0 ? kFirstUnitSamples : kUnitSamples; }
};

class AudioReference {
public:
    /// The section's tensors against the modules' shapes; `n_embd` is the text model's width. threads <= 0: all cores.
    bool init(const OmniSection& s, int n_embd, int threads, std::string& err);
    /// The two convolutions over a mel [kMelBands][frames]: [(frames - 1) / 2 + 1][kAudioWidth], positions not yet added.
    std::vector<float> stem(const float* mel, int frames) const;
    /// `n` frames (the stem's, in order) appended to a stream: they take the positions after the cached frames, see every
    /// cached frame and each other, and leave their keys and values in the state. rows: [n / kAudioPool][n_embd].
    bool append(AudioState& st, const float* frames, int n, std::vector<float>& rows, std::string& err) const;
    /// The stream's next unit, `pcm` its unit_samples() samples: the unit's mel with its margins, the stem with the margins'
    /// frames dropped, a second of frames appended. rows: [10][n_embd]. The encoder's state starts over when it could not
    /// hold the unit (29 seconds are cached), as the checkpoint's does.
    bool unit(AudioStream& st, const float* pcm, std::vector<float>& rows, std::string& err) const;
    /// A whole clip: its mel through the stem, then a second at a time. rows: [(frames' / kAudioPool)][n_embd].
    bool encode_clip(const float* pcm, int n, std::vector<float>& rows, int& n_rows, std::string& err) const;
    /// A sound of any length as the checkpoint's processor reads one in a chat request: cut every 30 s, each piece a clip
    /// of its own, the pieces' rows in order.
    bool encode_sound(const float* pcm, int64_t n, std::vector<float>& rows, int& n_rows, std::string& err) const;
    int n_embd() const { return n_embd_; }

private:
    struct Layer {
        std::vector<float> ln1w, ln1b, ln2w, ln2b, bq, bv, bo, b1, b2;
        const uint16_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *w1 = nullptr, *w2 = nullptr;
    };
    int n_embd_ = 0, threads_ = 1;
    std::vector<uint16_t> conv1_, conv2_;    ///< [1024][80 * 3] and [1024][1024 * 3]: (channel, tap) as a product's columns
    std::vector<float> bc1_, bc2_, lnw_, lnb_, bp1_, bp2_;
    const uint16_t *pos_ = nullptr, *wp1_ = nullptr, *wp2_ = nullptr;
    std::vector<Layer> layers_;
};

}  // namespace basalt::models::minicpmo
