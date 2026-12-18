// src/models/minicpmo/audio_glue.cpp - [vision] the model's audio input: the audio modules staged with --vision, and a
// sound file turned into its rows, 10 a second (audio/reference.hpp).
#include "models/minicpmo/model.hpp"

#include "basalt/log.hpp"
#include "models/minicpmo/audio/wav.hpp"

namespace basalt::models::minicpmo {

// The audio modules run on the CPU, in the reference's arithmetic: they take no card memory.
bool MiniCpmModel::stage_audio(std::string& err) {
    if (!audio_section_.open(pack_.file.range("omni/audio"), err) || !audio_.init(audio_section_, pack_.geo.n_embd, 0, err)) return false;
    audio_on_ = true;
    basalt::log::info("basalt minicpmo", "audio: the encoder on the CPU (%.2f GiB in RAM), %d rows a second",
                      (double) audio_section_.bytes() / (double) (1ull << 30), kAudioChunk / kAudioPool);
    return true;
}

bool MiniCpmModel::encode_sound(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err) const {
    if (!audio_on_) {
        err = "started without --vision";
        return false;
    }
    std::vector<float> pcm;
    if (!read_wav(data, bytes, pcm, err)) return false;
    const int64_t per_row = kAudioRate * kAudioPool / kAudioChunk;       // samples a row
    if ((int64_t) pcm.size() / per_row > context()) {
        err = "the sound is longer than the context holds (" + std::to_string(context() / (kAudioChunk / kAudioPool)) + " s)";
        return false;
    }
    return audio_.encode_sound(pcm.data(), (int64_t) pcm.size(), rows, n_rows, err);
}

}  // namespace basalt::models::minicpmo
