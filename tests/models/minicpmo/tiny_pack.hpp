// tests/models/minicpmo/tiny_pack.hpp - a tiny MiniCPM-o pack made in the test: the language model's tensors as the
// converter names and types them (BF16 embedding, FP8 E4M3 projections with a scale per matrix, the MLP's the same or
// NVFP4 planes, an FP8 head with a scale per row, F32 norms) with random values, written as a .basalt file, and the same
// weights as the values those bytes stand for, for a reference. Header-only; no GPU.
#pragma once

#include "basalt/core/model_format.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace minicpmo_tiny {

struct Geo {
    int n_layers = 2, n_embd = 256, n_ff = 512, n_head = 4, n_kv = 2, head_dim = 128;
    int n_vocab = 4100;            // like the checkpoint's, not a multiple of the head product's 16-row tiles
    int64_t context = 4096;
    double eps = 1e-6, rope_base = 1e6;
    int image_token = 7;
    bool mlp_nvfp4 = false;
    int q_dim() const { return n_head * head_dim; }
    int kv_dim() const { return n_kv * head_dim; }
};

// ---- the codes of the pack's formats, as values
inline float e4m3_value(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const float v = e == 0 ? std::ldexp((float) m / 8.f, -6) : std::ldexp(1.f + (float) m / 8.f, e - 7);
    return c & 0x80 ? -v : v;
}
/// The finite E4M3 code nearest to x (the codes' values grow with the code).
inline uint8_t e4m3_code(float x) {
    const float a = std::fabs(x);
    int lo = 0, hi = 0x7E;   // 0x7F is not a number
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (e4m3_value((uint8_t) mid) <= a) lo = mid;
        else hi = mid - 1;
    }
    if (lo < 0x7E && e4m3_value((uint8_t) (lo + 1)) - a < a - e4m3_value((uint8_t) lo)) ++lo;
    return (uint8_t) (lo | (x < 0 ? 0x80 : 0));
}
inline constexpr float kE2m1[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
inline uint8_t e2m1_code(float x) {
    const float a = std::fabs(x);
    int best = 0;
    for (int c = 1; c < 8; ++c)
        if (std::fabs(kE2m1[c] - a) < std::fabs(kE2m1[best] - a)) best = c;
    return (uint8_t) (best | (x < 0 ? 8 : 0));
}

struct Tensor {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   // GGUF order, innermost first
    std::vector<uint8_t> bytes;
};

/// One decoder layer's weights as values: matrices [rows][K] row-major.
struct LayerValues {
    std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;
    std::vector<float> q, k, v, o, gate, up, down;
};
struct Values {
    Geo g;
    std::vector<float> embd, head, out_norm;   // [V][E], [V][E], [E]
    std::vector<LayerValues> layers;
};

/// A pack to write: meta.arch, gguf_kv (key -> its JSON value text) and the tensors of the `gguf` section. A test
/// changes any of them before it writes, to see a pack refused.
struct Pack {
    std::string arch = "minicpmo";
    std::map<std::string, std::string> kv;
    std::vector<Tensor> tensors;

    Tensor* find(const std::string& name) {
        for (Tensor& t : tensors)
            if (t.name == name) return &t;
        return nullptr;
    }
    void erase(const std::string& name) {
        tensors.erase(std::remove_if(tensors.begin(), tensors.end(), [&](const Tensor& t) { return t.name == name; }), tensors.end());
    }

    bool write(const std::string& path) const {
        using namespace basalt::core;
        // the gguf section: every tensor at a multiple of kTensorAlign
        std::vector<uint8_t> gguf;
        std::string tj = "{";
        for (const Tensor& t : tensors) {
            const size_t off = (gguf.size() + kTensorAlign - 1) / kTensorAlign * kTensorAlign;
            gguf.resize(off + t.bytes.size());
            std::memcpy(gguf.data() + off, t.bytes.data(), t.bytes.size());
            std::string shape;
            for (const uint64_t d : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
            const char* type = t.type == 44 ? "F8_E4M3" : t.type == 45 ? "NVFP4_PLANES" : t.type == 30 ? "BF16" : "F32";
            tj += (tj.size() > 1 ? "," : "") + std::string("\"") + t.name + "\":{\"type\":\"" + type + "\",\"type_id\":" +
                  std::to_string(t.type) + ",\"shape\":[" + shape + "],\"bytes\":" + std::to_string(t.bytes.size()) + ",\"offset\":" +
                  std::to_string(off) + "}";
        }
        tj += "}";
        std::string kj = "{";
        for (const auto& [k, v] : kv) kj += (kj.size() > 1 ? "," : "") + std::string("\"") + k + "\":" + v;
        kj += "}";
        const std::string meta = "{\"arch\":\"" + arch + "\",\"gguf_kv\":" + kj + ",\"tensors\":" + tj + "}";

        struct Sec {
            const char* name;
            const uint8_t* data;
            uint64_t bytes, off;
        };
        Sec secs[2] = {{"meta", (const uint8_t*) meta.data(), meta.size(), 0}, {"gguf", gguf.data(), gguf.size(), 0}};
        uint64_t cur = kSectionAlign;
        for (Sec& s : secs) {
            s.off = cur;
            cur += std::max<uint64_t>(1, (s.bytes + kSectionAlign - 1) / kSectionAlign) * kSectionAlign;
        }
        std::vector<uint8_t> hdr((size_t) kHeaderBytes, 0);
        FileHeader fh{};
        std::memcpy(fh.magic, kModelMagic, sizeof(kModelMagic));
        fh.version = kModelVersion;
        fh.n_sections = 2;
        fh.file_bytes = cur;
        std::memcpy(hdr.data(), &fh, sizeof(fh));
        for (size_t i = 0; i < 2; ++i) {
            SectionEntry se{};
            std::memcpy(se.name, secs[i].name, std::strlen(secs[i].name));
            se.offset = secs[i].off;
            se.bytes = secs[i].bytes;
            std::memcpy(hdr.data() + sizeof(FileHeader) + i * sizeof(SectionEntry), &se, sizeof(se));
        }
        std::FILE* f = basalt::platform::open_file_utf8(path, "wb");
        if (!f) return false;
        bool ok = std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
        for (const Sec& s : secs)
            ok = ok && basalt::platform::fseek64(f, (int64_t) s.off, SEEK_SET) == 0 && (s.bytes == 0 || std::fwrite(s.data, 1, s.bytes, f) == s.bytes);
        const uint8_t zero = 0;
        ok = ok && basalt::platform::fseek64(f, (int64_t) (cur - 1), SEEK_SET) == 0 && std::fwrite(&zero, 1, 1, f) == 1;
        return std::fclose(f) == 0 && ok;
    }
};

/// A file under the temp directory, removed with the object.
struct TempFile {
    std::string path;
    explicit TempFile(const char* name) : path((std::filesystem::path(basalt::platform::temp_dir()) / name).string()) {}
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

namespace detail {

inline std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// A matrix [rows][K] of standard deviation `sigma / sqrt(K)` (a unit-RMS input gives outputs of RMS about sigma) as FP8
// E4M3 codes with one scale (or a scale per row) and as the values the codes stand for.
inline void fp8_matrix(Pack& p, const std::string& name, int rows, int K, double sigma, bool per_row, std::mt19937& rng, std::vector<float>& values) {
    std::normal_distribution<float> d(0.f, (float) (sigma / std::sqrt((double) K)));
    values.resize((size_t) rows * K);
    for (float& x : values) x = d(rng);
    std::vector<uint8_t> codes(values.size());
    std::vector<float> scales(per_row ? (size_t) rows : 1);
    for (size_t s = 0; s < scales.size(); ++s) {
        const size_t r0 = per_row ? s * K : 0, r1 = per_row ? r0 + K : values.size();
        float amax = 0;
        for (size_t i = r0; i < r1; ++i) amax = std::max(amax, std::fabs(values[i]));
        const float scale = scales[s] = amax / 448.f;
        for (size_t i = r0; i < r1; ++i) {
            codes[i] = e4m3_code(values[i] / scale);
            values[i] = e4m3_value(codes[i]) * scale;
        }
    }
    p.tensors.push_back({name + ".weight", 44, {(uint64_t) K, (uint64_t) rows}, std::move(codes)});
    p.tensors.push_back({name + ".scale", 0, {(uint64_t) scales.size()}, f32_bytes(scales)});
}

// The same matrix as NVFP4 planes (kernels/nvfp4_planes.hpp): E2M1 codes, a UE4M3 scale per 16 values of a row, one FP32
// scale for the matrix.
inline void nvfp4_matrix(Pack& p, const std::string& name, int rows, int K, double sigma, std::mt19937& rng, std::vector<float>& values) {
    namespace nv = basalt::kernels::nvfp4p;
    std::normal_distribution<float> d(0.f, (float) (sigma / std::sqrt((double) K)));
    values.resize((size_t) rows * K);
    float amax = 0;
    for (float& x : values) amax = std::max(amax, std::fabs(x = d(rng)));
    const float gs = amax / (6.f * 448.f);
    std::vector<uint8_t> planes(nv::bytes(rows, K), 0);
    uint8_t* scale_plane = planes.data() + nv::scale_offset(rows, K);
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < K / 16; ++g) {
            float* v = values.data() + (size_t) r * K + (size_t) g * 16;
            float gmax = 0;
            for (int i = 0; i < 16; ++i) gmax = std::max(gmax, std::fabs(v[i]));
            const uint8_t sc = e4m3_code(gmax / (6.f * gs));
            const float step = e4m3_value(sc) * gs;
            scale_plane[nv::scale_index(r, g, K)] = sc;
            for (int i = 0; i < 16; ++i) {
                const int k = g * 16 + i;
                const uint8_t c = step > 0 ? e2m1_code(v[i] / step) : 0;
                planes[(size_t) r * (K / 2) + k / 2] |= (uint8_t) (c << (k & 1 ? 4 : 0));
                v[i] = (c & 8 ? -kE2m1[c & 7] : kE2m1[c & 7]) * step;
            }
        }
    p.tensors.push_back({name + ".weight", 45, {(uint64_t) K, (uint64_t) rows}, std::move(planes)});
    p.tensors.push_back({name + ".scale", 0, {1}, f32_bytes({gs})});
}

// Norm weights around 1.
inline void norm(Pack& p, const std::string& name, int n, double mean, std::mt19937& rng, std::vector<float>& values) {
    std::normal_distribution<float> d((float) mean, 0.15f);
    values.resize((size_t) n);
    for (float& x : values) x = d(rng);
    p.tensors.push_back({name, 0, {(uint64_t) n}, f32_bytes(values)});
}

}  // namespace detail

/// The pack of geometry `g` with weights drawn from `seed`, and in `values` (when given) what its bytes stand for. The
/// scales are picked so that every sublayer moves the rows about as much as they hold: the values projection's outputs
/// have an RMS near 3, the q and k norm weights sit near 1.5.
inline Pack make_pack(const Geo& g, uint32_t seed = 1, Values* values = nullptr) {
    std::mt19937 rng(seed);
    Pack p;
    Values local;
    Values& v = values ? *values : local;
    v.g = g;
    const auto num = [](double x) {
        char b[40];
        std::snprintf(b, sizeof b, "%.9g", x);
        return std::string(b);
    };
    p.kv = {{"general.architecture", "\"minicpmo\""},
            {"minicpmo.block_count", std::to_string(g.n_layers)},
            {"minicpmo.embedding_length", std::to_string(g.n_embd)},
            {"minicpmo.feed_forward_length", std::to_string(g.n_ff)},
            {"minicpmo.attention.head_count", std::to_string(g.n_head)},
            {"minicpmo.attention.head_count_kv", std::to_string(g.n_kv)},
            {"minicpmo.attention.key_length", std::to_string(g.head_dim)},
            {"minicpmo.attention.layer_norm_rms_epsilon", num(g.eps)},
            {"minicpmo.rope.freq_base", num(g.rope_base)},
            {"minicpmo.context_length", std::to_string(g.context)},
            {"minicpmo.image_token_id", std::to_string(g.image_token)},
            // the duplex session's tokens: <unit> 20, </unit> 21, listen 22, speak 23, chunk_eos 24, turn_eos 25,
            // chunk_tts_eos 26, tts_bos 27; never drawn: 30 to 33 and 40
            {"minicpmo.duplex.unit_start_token_id", "20"}, {"minicpmo.duplex.unit_end_token_id", "21"},
            {"minicpmo.duplex.listen_token_id", "22"}, {"minicpmo.duplex.speak_token_id", "23"},
            {"minicpmo.duplex.chunk_eos_token_id", "24"}, {"minicpmo.duplex.turn_eos_token_id", "25"},
            {"minicpmo.duplex.chunk_tts_eos_token_id", "26"}, {"minicpmo.duplex.tts_bos_token_id", "27"},
            {"minicpmo.duplex.forbidden_tokens", "\"30-33 40\""},
            // the tokens around a picture's rows: <image> 10, </image> 11, <slice> 12, </slice> 13, the line feed 14
            {"minicpmo.vision.image_start_token_id", "10"}, {"minicpmo.vision.image_end_token_id", "11"},
            {"minicpmo.vision.slice_start_token_id", "12"}, {"minicpmo.vision.slice_end_token_id", "13"},
            {"minicpmo.vision.newline_token_id", "14"},
            {"tokenizer.ggml.pre", "\"qwen2\""}};
    {
        std::string tokens = "[";
        for (int i = 0; i < g.n_vocab; ++i) tokens += (i ? ",\"t" : "\"t") + std::to_string(i) + "\"";
        p.kv["tokenizer.ggml.tokens"] = tokens + "]";
    }
    const int E = g.n_embd, V = g.n_vocab, F = g.n_ff, qd = g.q_dim(), kd = g.kv_dim();
    {   // the token embedding: BF16 rows
        std::normal_distribution<float> d(0.f, 1.f);
        v.embd.resize((size_t) V * E);
        std::vector<uint8_t> b(v.embd.size() * 2);
        for (size_t i = 0; i < v.embd.size(); ++i) {
            const uint16_t h = basalt::kernels::bf16_from_f32(d(rng));
            v.embd[i] = basalt::kernels::f32_from_bf16(h);
            std::memcpy(b.data() + 2 * i, &h, 2);
        }
        p.tensors.push_back({"token_embd.weight", 30, {(uint64_t) E, (uint64_t) V}, std::move(b)});
    }
    detail::fp8_matrix(p, "output", V, E, 4.0, true, rng, v.head);
    detail::norm(p, "output_norm.weight", E, 1.0, rng, v.out_norm);
    v.layers.assign((size_t) g.n_layers, LayerValues{});
    for (int l = 0; l < g.n_layers; ++l) {
        LayerValues& w = v.layers[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        detail::norm(p, b + "attn_norm.weight", E, 1.0, rng, w.attn_norm);
        detail::norm(p, b + "ffn_norm.weight", E, 1.0, rng, w.ffn_norm);
        detail::norm(p, b + "attn_q_norm.weight", g.head_dim, 1.5, rng, w.q_norm);
        detail::norm(p, b + "attn_k_norm.weight", g.head_dim, 1.5, rng, w.k_norm);
        detail::fp8_matrix(p, b + "attn_q", qd, E, 1.0, false, rng, w.q);
        detail::fp8_matrix(p, b + "attn_k", kd, E, 1.0, false, rng, w.k);
        detail::fp8_matrix(p, b + "attn_v", kd, E, 3.0, false, rng, w.v);
        detail::fp8_matrix(p, b + "attn_output", E, qd, 0.5, false, rng, w.o);
        if (g.mlp_nvfp4) {
            detail::nvfp4_matrix(p, b + "ffn_gate", F, E, 1.5, rng, w.gate);
            detail::nvfp4_matrix(p, b + "ffn_up", F, E, 1.5, rng, w.up);
            detail::nvfp4_matrix(p, b + "ffn_down", E, F, 1.0, rng, w.down);
        } else {
            detail::fp8_matrix(p, b + "ffn_gate", F, E, 1.5, false, rng, w.gate);
            detail::fp8_matrix(p, b + "ffn_up", F, E, 1.5, false, rng, w.up);
            detail::fp8_matrix(p, b + "ffn_down", E, F, 1.0, false, rng, w.down);
        }
    }
    return p;
}

}  // namespace minicpmo_tiny
