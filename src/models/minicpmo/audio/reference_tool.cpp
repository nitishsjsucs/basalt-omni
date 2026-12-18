// src/models/minicpmo/audio/reference_tool.cpp - minicpmo_audio_ref: a clip through the CPU reference of the audio
// modules, from a real pack (not a ctest: it needs the pack).
//   minicpmo_audio_ref PACK.basalt PCM.f32 OUT [--mel FILE]
// PCM.f32 is raw fp32 mono at 16 kHz, at most 30 s. OUT gets the rows as raw fp32 [rows][width]; --mel FILE the mel
// [80][frames]. port/verify/audio_ref_check.py holds both against the checkpoint's own modules.
#include "basalt/core/model_file.hpp"
#include "models/minicpmo/audio/reference.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::minicpmo;

namespace {
bool write_floats(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(v.data()), (std::streamsize) (v.size() * sizeof(float)));
    return (bool) f;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: minicpmo_audio_ref PACK.basalt PCM.f32 OUT [--mel FILE]\n");
        return 2;
    }
    const std::string mel_path = argc > 5 && !std::strcmp(argv[4], "--mel") ? argv[5] : "";
    std::string err;
    core::ModelFile file;
    OmniSection section;
    if (!file.open(argv[1], err) || !section.open(file.range("omni/audio"), err)) {
        std::fprintf(stderr, "%s: %s\n", argv[1], err.c_str());
        return 1;
    }
    const OmniSection::Tensor* proj = section.tensor("audio_projection_layer.linear2.weight");
    AudioReference ref;
    if (!proj || proj->shape.size() != 2 || !ref.init(section, (int) proj->shape[0], 0, err)) {
        std::fprintf(stderr, "%s: %s\n", argv[1], err.empty() ? "omni/audio has no projection" : err.c_str());
        return 1;
    }
    std::ifstream in(argv[2], std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<float> pcm(raw.size() / 4);
    std::memcpy(pcm.data(), raw.data(), pcm.size() * 4);
    std::vector<float> rows;
    int n_rows = 0, frames = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!ref.encode_clip(pcm.data(), (int) pcm.size(), rows, n_rows, err)) {
        std::fprintf(stderr, "%s: %s\n", argv[2], err.c_str());
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%.2f s of audio: %d rows of %d in %.0f ms on the CPU\n", (double) pcm.size() / kAudioRate, n_rows, ref.n_embd(), ms);
    if (!write_floats(argv[3], rows) || (!mel_path.empty() && !write_floats(mel_path, mel_clip(pcm.data(), (int) pcm.size(), frames)))) {
        std::fprintf(stderr, "cannot write the output\n");
        return 1;
    }
    return 0;
}
