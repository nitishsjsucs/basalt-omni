// src/models/minicpmo/vision/reference.hpp - MiniCPM-o's vision modules on the CPU, in the checkpoint's maths: the SigLIP
// tower (a linear patch embedding, a learned 70 x 70 position table looked up by bucket, 27 pre-LayerNorm layers, a final
// LayerNorm) and the resampler (64 learned queries, one cross-attention over the tower's rows with a 2D sin-cos position
// on the keys, a LayerNorm, a projection). fp32 activations, the weights BF16 as the pack's omni/vision section holds
// them. It is the reference the card's encoder is checked against, itself checked against the checkpoint's modules.
#pragma once

#include "basalt/vision/preprocess.hpp"
#include "models/minicpmo/omni_section.hpp"
#include "models/minicpmo/vision/plan.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::models::minicpmo {

constexpr int kVisionWidth = 1152, kVisionHeads = 16, kVisionHeadDim = 72, kVisionMlp = 4304, kVisionLayers = 27;
constexpr int kVisionTable = 70;         ///< the position table's side: its buckets across a picture
constexpr int kPatchValues = 3 * kPatch * kPatch;
constexpr int kResamplerHeads = 32;

/// The position table's bucket of each of `n` patches along one side, as the checkpoint computes it (in float32:
/// bucketize(arange(0, 1 - 1e-6, 1 / n), arange(1 / 70, 1, 1 / 70), right = true)).
std::vector<int> position_buckets(int n);

/// The pictures the tower runs for `plan`: the overview, then the slices in raster order (Pillow-style bicubic resizes of
/// `src`, the slices cut from the second one).
std::vector<vision::Image> plan_pictures(const vision::Image& src, const ImagePlan& plan);

/// A picture's patches [gh * gw][kPatchValues] in raster order, each (channel, row, column), (v / 255 - 0.5) / 0.5.
std::vector<float> patch_rows(const vision::Image& img);

/// Receives named intermediate rows: "embed", "layer.N", "tower" (after the final norm), "out".
using VisionTap = std::function<void(const std::string& name, const float* data, size_t n)>;

class VisionReference {
public:
    /// The section's tensors against the modules' shapes; `n_embd` is the text model's width. threads <= 0: all cores.
    bool init(const OmniSection& s, int n_embd, int threads, std::string& err);
    /// One picture or slice at the size it is read at (each side a multiple of kPatch): rows [kImageRows][n_embd].
    bool encode(const vision::Image& img, std::vector<float>& rows, std::string& err, const VisionTap& tap = {}) const;
    int n_embd() const { return n_embd_; }

private:
    struct Layer {
        std::vector<float> ln1w, ln1b, ln2w, ln2b, bq, bk, bv, bo, b1, b2;
        const uint16_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *w1 = nullptr, *w2 = nullptr;
    };
    int n_embd_ = 0, threads_ = 1;
    const uint16_t *wpatch_ = nullptr, *pos_ = nullptr;
    std::vector<float> bpatch_, postw_, postb_;
    std::vector<Layer> layers_;
    // the resampler
    const uint16_t *kv_ = nullptr, *in_w_ = nullptr, *out_w_ = nullptr;
    std::vector<float> query_, in_b_, out_b_, lnqw_, lnqb_, lnkw_, lnkb_, lnpw_, lnpb_;
    std::vector<uint16_t> proj_t_;   ///< proj transposed: the last step is a right-multiplication
};

/// The 2D sin-cos position of the patch at column `x`, row `y` for a width of `n_embd` ([n_embd]): the column's sines and
/// cosines in the first half, the row's in the second, frequencies 10000^(-k / (n_embd / 4)).
void sincos_position(int x, int y, int n_embd, float* out);

}  // namespace basalt::models::minicpmo
