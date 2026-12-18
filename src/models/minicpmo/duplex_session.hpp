// src/models/minicpmo/duplex_session.hpp - a full-duplex conversation on one session of the model, as the checkpoint's
// MiniCPMODuplex runs it: a protected prefix (the system turn), then a unit a second. A unit reads <unit>, each frame as
// <image> 64 rows </image> (its slices as <slice> 64 rows </slice>), the second's audio rows and any typed text, writes
// what the rules of duplex.hpp draw from the logits after the read, and closes with </unit>; then the window of
// duplex.hpp drops the oldest units when the conversation is long.
//
// The logits a unit decides on are the checkpoint's: after the last audio row when the unit holds sound, else after the
// last picture's closing token, else after the last text token. Text read after sound does not move them.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/minicpmo/audio/reference.hpp"
#include "models/minicpmo/duplex.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::minicpmo {

class MiniCpmModel;
class Session;

/// One picture of a unit, encoded: [64][n_embd]. `slice`: one of a frame's slices, else a frame's overview.
struct DuplexPicture {
    const float* rows = nullptr;
    bool slice = false;
};

/// What a unit reads, encoded.
struct DuplexRows {
    std::vector<DuplexPicture> pictures;   ///< in order: each frame's overview, then its slices
    const float* audio = nullptr;          ///< [audio_rows][n_embd]
    int audio_rows = 0;
    const int32_t* text = nullptr;
    int n_text = 0;
};

/// What a unit reads, as it arrives.
struct DuplexMedia {
    const float* pcm = nullptr;            ///< the unit's sound, unit_samples() samples at 16 kHz; null: none
    std::vector<std::pair<const uint8_t*, size_t>> frames;   ///< picture files, in order
    int max_slices = 1;                    ///< a frame's slices at most (1: its overview alone, the checkpoint's default)
    const int32_t* text = nullptr;
    int n_text = 0;
};

class DuplexSession {
public:
    /// The window's limits (the checkpoint's "basic" mode; it ships with the window off). Lowered at open() to what the
    /// context holds.
    struct Limits {
        int64_t high = 8000, low = 6000;
    };
    explicit DuplexSession(Session& s);
    /// The conversation starts over with `prefix`, which the window never drops. `seed`: the sampler's.
    model::Result open(const int32_t* prefix, int n, uint64_t seed, DuplexSettings settings, Limits limits);
    model::Result open(const int32_t* prefix, int n, uint64_t seed) { return open(prefix, n, seed, DuplexSettings{}, Limits{}); }
    /// Each unit also gives its spoken tokens' final-norm states (DuplexUnit::hidden): the speech model's conditioning.
    /// Set before open().
    void keep_speech_states(bool on) { speech_ = on; }
    bool keeps_speech_states() const { return speech_; }
    bool is_open() const { return driver_.has_value(); }
    /// The samples the next unit's sound must hold: 16,480 for the stream's first unit, then 16,000.
    int unit_samples() const { return audio_.unit_samples(); }
    /// A unit from what arrived: the frames through the vision modules, the sound through the audio modules (--vision).
    model::Result unit(const DuplexMedia& in, DuplexUnit& out);
    /// A unit from rows already encoded. A unit that fails leaves the session closed.
    model::Result unit_rows(const DuplexRows& in, DuplexUnit& out);
    int64_t length() const;
    /// Positions the window dropped since open().
    int64_t dropped() const { return dropped_; }
    Limits limits() const { return limits_; }

private:
    model::Result fail(model::Result r);
    model::Result tokens(const int32_t* ids, int n, float* logits);
    model::Result rows(const float* rows, int n, float* logits);
    model::Result drop(std::pair<int64_t, int64_t> range);
    double uniform();

    Session& s_;
    std::optional<DuplexDriver> driver_;
    DuplexWindow window_{8000, 6000};
    Limits limits_;
    DuplexSettings settings_;
    AudioStream audio_;
    uint64_t rng_ = 0;
    int64_t dropped_ = 0;
    bool speech_ = false;
    std::vector<float> pending_, step_;    ///< the logits a unit decides on, and a written token's [n_vocab]
};

}  // namespace basalt::models::minicpmo
