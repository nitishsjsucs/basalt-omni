// src/models/minicpmo/prompt.hpp - the prompt path of the MiniCPM-o language model: a read of more rows than a decode window
// runs in chunks of up to kChunk rows, each one forward over chunk-wide row buffers. The projections are W8A8 products on
// the FP8 tensor cores (prefill/fp8_gemm.hpp), an NVFP4 MLP W4A4 on the FP4 tensor cores (prefill/fp4_dense.hpp), the
// attention flash style over the caches (attn_prompt); the two residual products add straight into the rows. A chunk
// leaves the caches as decode windows of the same tokens would. Embedding rows from outside take the place of the token
// embeddings and are read the same way.
#pragma once

#include "basalt/models/minicpmo/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::minicpmo {

class MiniCpmModel;
struct Geometry;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const MiniCpmModel& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g` whose MLP is NVFP4 or FP8.
    static uint64_t bytes(const Geometry& g, bool mlp_nvfp4);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight.
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// Embedding rows from outside: `rows` (at most kChunk) rows (host [rows][n_embd]) at positions pos0.., read as chunk()
    /// reads tokens but the rows as they are.
    void embeddings(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st);

private:
    // positions pos0.. (and the tokens, when given) to the card
    void stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st);
    // the layers over the chunk's rows in x_, the positions staged
    void layers(int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced);
    struct Carve;
    void layout(Carve& c, const Geometry& g, bool mlp_nvfp4);

    const MiniCpmModel* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float* x_ = nullptr;                                                      // the rows [C][E]
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qp_ = nullptr;        // [C][q width] / [C][kv width]
    float *g_ = nullptr, *u_ = nullptr;                                       // an FP8 MLP's gate and up [C][n_ff]
    void* act_ = nullptr;                                                     // FP8 activations
    void* a4_ = nullptr;                                                      // an NVFP4 MLP's FP4 activations
    float *gs_ = nullptr, *hmax_ = nullptr;                                   // their token scales, and H's largest values [C]
    uint16_t* h16_ = nullptr;                                                 // an NVFP4 MLP's H as BF16 [C][n_ff]
    cudaEvent_t pace_[2] = {};         // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
};

}  // namespace basalt::models::minicpmo
