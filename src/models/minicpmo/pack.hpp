// src/models/minicpmo/pack.hpp - the MiniCPM-o .basalt pack as the loader sees it: the language model's geometry from the
// meta's gguf_kv and its tensor table (tools/convert/checkpoint_minicpmo.py writes them). The pack's other sections
// (omni/vision, omni/audio, omni/tts) are not read here.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/minicpmo/kernels.hpp"
#include "models/minicpmo/duplex.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::minicpmo {

/// The language model: a pre-norm decoder of `n_layers` layers, each causal attention (q and k normed per head, every pair
/// rotated) and a SwiGLU MLP, a final norm and an untied head.
struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_ff = 0;
    int n_head = 0, n_kv = 0, head_dim = 0;
    float rms_eps = 1e-6f, rope_base = 1e6f;
    int image_token = -1;          ///< the placeholder id an embedding row from outside replaces
    /// The tokens around a picture's rows (<image>, </image>, <slice>, </slice>) and the line feed between rows of slices;
    /// -1 in a pack that does not name them (it reads no pictures).
    int image_open = -1, image_close = -1, slice_open = -1, slice_close = -1, newline = -1;
    bool names_image_tokens() const { return image_open >= 0 && image_close >= 0 && slice_open >= 0 && slice_close >= 0 && newline >= 0; }
    int64_t context_length = 0;

    LayerShape shape() const { return {n_head, n_kv}; }
    int64_t q_dim() const { return (int64_t) n_head * head_dim; }
    int64_t kv_dim() const { return (int64_t) n_kv * head_dim; }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

// The pack's tensor types (ggml type ids).
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeF8 = 44;            ///< F8_E4M3 codes, a scale beside them
constexpr int kTypeNvfp4Planes = 45;   ///< NVFP4 planes (kernels/nvfp4_planes.hpp)

struct Pack {
    core::ModelFile file;
    Geometry geo;
    /// The duplex session's tokens and the ids it never draws (minicpmo.duplex.*); not all() in a pack without them.
    DuplexIds duplex;
    std::vector<int> duplex_forbidden;
    std::map<std::string, TensorRef> tensors;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    /// The MLP's projections are NVFP4 planes (else FP8): the type of the first layer's down projection.
    bool mlp_nvfp4() const {
        const TensorRef* t = find("blk.0.ffn_down.weight");
        return t && t->type == kTypeNvfp4Planes;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a MiniCPM-o pack, is malformed or has a layout this
/// engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

/// The table against what the loader reads, before a byte is placed: the BF16 embedding, the head's own FP8 rows with a
/// scale per row (the model's head is not its embedding), the final norm, and per layer the four norms and the seven
/// projections (the attention's FP8, the MLP's three FP8 or three NVFP4 planes), each of the type, shape and size its
/// product takes. Empty when it holds them all (`read`, when given, then lists them: what a start places, one allocation
/// each); else the first tensor that is missing or is not what is read.
std::string check_tensors(const Pack& p, std::vector<const TensorRef*>* read = nullptr);

}  // namespace basalt::models::minicpmo
