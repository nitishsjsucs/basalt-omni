// src/models/minicpmo/audio/wav.hpp - a sound file as the audio encoder takes it: mono fp32 at 16 kHz. A RIFF WAVE file
// of integer PCM (8, 16, 24 or 32 bits) or IEEE float (32 or 64 bits), any channel count (averaged) and any rate
// (resampled, band-limited).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::minicpmo {

/// Whether the bytes open as a RIFF WAVE file.
bool is_wav(const uint8_t* data, size_t bytes);

/// The file's sound, mono at 16 kHz in [-1, 1]. False with `err` for a file that is not one of the forms above or holds
/// no sound.
bool read_wav(const uint8_t* data, size_t bytes, std::vector<float>& pcm, std::string& err);

/// `in` at `from` Hz as ceil(n * to / from) samples at `to` Hz: a Kaiser-windowed sinc of 16 zero crossings a side, its
/// cutoff at 0.95 of the lower rate's half, a table of taps per output phase, unit gain at 0 Hz. Sound outside the input
/// is silence.
std::vector<float> resample(const std::vector<float>& in, int from, int to);

}  // namespace basalt::models::minicpmo
