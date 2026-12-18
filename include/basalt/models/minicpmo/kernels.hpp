// include/basalt/models/minicpmo/kernels.hpp - the MiniCPM-o language model's own kernels: the attention of a Qwen3
// decoder layer. Per row and head, the query and key projections are RMS-normed with the layer's q and k weights and
// rotated at the row's position (every pair, dims i and i + 64), the value projection is stored as it is; then causal
// attention over the conversation's cells, scores q . k, softmax in fp32.
//
// The attention scale 1 / sqrt(head width) is not in the kernels: the score is linear in q, so the loader folds it into
// its copy of the q norm's weights (fold_attn_scale) and it is applied exactly once.
//
// All activations are fp32 rows ([rows][width], row-major) and every pointer is device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them. `stream` may be
// null (the call then synchronises). Everything else of a layer runs on the shared kernels.
#pragma once

#include "basalt/model/batch_rows.hpp"
#include "basalt/kernels/window_segs.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::models::minicpmo {

constexpr int kRows = 16;          ///< rows of a decode window (one conversation's): the products' columns
constexpr int kBatchRows = 64;     ///< the widest batch window
/// Rows of the batch windows of `sessions` sessions (model::batch_window_rows): up to kBatchRows.
constexpr int window_rows(int sessions) { return model::batch_window_rows(sessions, kRows, kBatchRows); }
constexpr int kHeadDim = 128;      ///< the head width the kernels are built for
constexpr int kMaxHeads = 32;      ///< query heads a layer may have
constexpr int kMaxGroup = 16;      ///< query heads per key/value head (a power of two)

/// The attention's shape as the kernels see it: query heads and key/value heads of kHeadDim values each.
struct LayerShape {
    int n_head = 0, n_kv = 0;
};
/// Whether the kernels run the shape.
constexpr bool shape_runs(const LayerShape& s) {
    return s.n_kv >= 1 && s.n_head >= s.n_kv && s.n_head % s.n_kv == 0 && s.n_head <= kMaxHeads &&
           s.n_head / s.n_kv <= kMaxGroup && (s.n_head / s.n_kv & (s.n_head / s.n_kv - 1)) == 0;
}

/// The attention scale folded into a layer's q norm weights ([kHeadDim], host): once, when the weights are loaded.
inline void fold_attn_scale(float* q_norm) {
    const float scale = (float) (1.0 / std::sqrt((double) kHeadDim));
    for (int i = 0; i < kHeadDim; ++i) q_norm[i] *= scale;
}

/// The rotary angles as two tables of (cos, sin) float pairs, [256][kHeadDim / 2] for the position's low 8 bits and
/// [positions / 256][kHeadDim / 2] for the rest: the angle of position p and pair i is (p & ~255) f_i + (p & 255) f_i,
/// so its cos and sin are one product of the two entries.
struct RopeTab {
    const float* lo = nullptr;
    const float* hi = nullptr;
};
/// The tables of `positions` positions for base `base` (f_i = base^(-2i / kHeadDim), computed in double): host arrays
/// to upload, lo then hi.
void rope_tables(double base, int64_t positions, float* lo, float* hi);
inline size_t rope_lo_floats() { return (size_t) 256 * kHeadDim; }
inline size_t rope_hi_floats(int64_t positions) { return (size_t) ((positions + 255) / 256) * kHeadDim; }

/// One conversation's caches of a layer, fp16: keys normed and rotated, values as projected; position p in cell p.
struct SegKv {
    void* k = nullptr;
    void* v = nullptr;
    /// Bytes from one cell to the next in `k` and in `v`: a conversation's caches in one range, a position's cells side by
    /// side (core::PooledKv::add_cells). 0: [cell][n_kv][kHeadDim] alone.
    int64_t cs = 0;
};
/// Head `h`'s first element in cell `cell` of a cache of n_kv heads, cells `cs` bytes apart (0: end to end).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t kv_elem(int64_t cs, int64_t cell, int n_kv, int h) {
    return cs ? cell * (cs / 2) + (int64_t) h * kHeadDim : (cell * n_kv + h) * kHeadDim;
}
/// The caches of the rows of one call: segment i's rows (at.row0[i]..) take c[i]'s; at.n = 0: every row takes c[0].
struct KvSegs {
    basalt::kernels::WindowSegs at;
    SegKv c[basalt::kernels::kWindowSegsMax];
};

/// The attention's preparation: per row and head, q and k normed by their weights and rotated at the row's position, v as
/// it is; k and v written to the row's cache cell.
struct Prep {
    const float* q = nullptr;            ///< projection outputs: row r's heads at q + r * ldq (likewise k, v)
    const float* k = nullptr;
    const float* v = nullptr;
    int64_t ldq = 0, ldk = 0, ldv = 0;
    const int32_t* pos = nullptr;        ///< each row's position [rows]
    const float* q_norm = nullptr;       ///< [kHeadDim], the attention scale folded in (fold_attn_scale)
    const float* k_norm = nullptr;       ///< [kHeadDim]
    RopeTab rope;
    float eps = 1e-6f;
    LayerShape sh;
    float* q_out = nullptr;              ///< out: [rows][n_head][kHeadDim]
    KvSegs kv;
};
void attn_prep(const Prep& p, int rows, void* stream);

/// Positions [first, first + count) of a conversation dropped: the cells of [first + count, first + count + n) move down
/// to [first, first + n). A key is stored rotated at its position, so each moved key is turned back by `count` positions
/// (in fp32, rounded to fp16 again); a value moves as it is. Nothing else changes: the kept cells keep what they attended
/// to, as the checkpoint's sliding window leaves them. count >= 1 and first + count + n within the tables' positions.
void kv_rebase(const SegKv& kv, const LayerShape& sh, RopeTab rope, int64_t first, int64_t count, int64_t n, void* stream);

/// Attention of each row over its conversation's cells [0, pos]. The keys are split in chunks by the row's own key count
/// (so a row's bits do not depend on the other rows), each chunk a block, the chunks merged by a second kernel.
struct Attn {
    const float* q = nullptr;            ///< [rows][n_head][kHeadDim], prepared
    const int32_t* pos = nullptr;
    LayerShape sh;
    KvSegs kv;
    float* scratch = nullptr;            ///< attn_scratch_floats
    float* out = nullptr;                ///< [rows][n_head][kHeadDim]
    void* act = nullptr;                 ///< set: the output as the next product's bf16 rows (window_gemm.hpp) in place of out
};
size_t attn_scratch_floats(int rows, int n_head);
void attn_decode(const Attn& a, int rows, void* stream);

/// The prompt attention: `rows` consecutive positions pos0.. of one conversation, each over the keys attn_decode gives it,
/// read from the cache (the rows' own keys written by attn_prep first), flash style on the fp16 tensor cores (q, k, v and
/// the probabilities rounded to fp16; fp32 products and softmax). The key tiles sit on a fixed grid of positions, so a
/// row's result does not depend on the call's other rows.
struct AttnPrompt {
    const float* q = nullptr;            ///< [rows][n_head][kHeadDim], prepared
    int64_t pos0 = 0;
    LayerShape sh;
    SegKv kv;
    float* out = nullptr;                ///< [rows][n_head][kHeadDim]
};
void attn_prompt(const AttnPrompt& a, int rows, void* stream);

}  // namespace basalt::models::minicpmo
