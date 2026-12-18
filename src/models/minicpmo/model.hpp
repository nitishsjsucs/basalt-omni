// src/models/minicpmo/model.hpp - a loaded MiniCPM-o pack's language model: every weight on the main card (the attention's
// projections FP8 E4M3 with a scale per matrix, the MLP's the same or NVFP4 planes as the pack has them, the head FP8 rows
// with a scale per row), the token embedding in mapped host memory.
#pragma once

#include "basalt/core/pooled_kv.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/minicpmo/kernels.hpp"
#include "models/minicpmo/audio/reference.hpp"    // [vision]
#include "models/minicpmo/pack.hpp"
#include "models/minicpmo/vision/reference.hpp"   // [vision]

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::minicpmo {

constexpr int64_t kDefaultContext = 8192;
/// Rows of a prompt chunk (prompt.hpp).
constexpr int kChunk = 2048;

/// A projection [rows][K]: FP8 E4M3 codes, or NVFP4 planes (kernels/nvfp4_planes.hpp), and its device FP32 scale (per
/// matrix, or per row for the head).
struct Mat {
    const uint8_t* w = nullptr;
    const float* scale = nullptr;
    int64_t rows = 0, K = 0;
    basalt::kernels::wgemm::Format fmt = basalt::kernels::wgemm::Format::F8;
};

/// One decoder layer: x += o(attention(q, k, v of norm(x))); x += down(silu(gate(n)) * up(n)), n = norm(x).
struct LayerWeights {
    const float *attn_norm = nullptr, *ffn_norm = nullptr;
    const float* q_norm = nullptr;        ///< [head_dim], the attention scale folded in at load (fold_attn_scale)
    const float* k_norm = nullptr;        ///< [head_dim]
    Mat q, k, v, o;                       ///< FP8
    Mat gate, up, down;                   ///< the three FP8, or the three NVFP4
};

class PromptPath;

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class MiniCpmModel final : public model::LoadedModel {
public:
    MiniCpmModel();
    ~MiniCpmModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const uint16_t* embedding() const { return embd_dev_; }   ///< BF16 [n_vocab][n_embd], mapped host memory or VRAM fallback
    const Mat& head() const { return head_; }                 ///< rows n_vocab, a scale per row
    const float* output_norm() const { return output_norm_; }
    RopeTab rope() const { return rope_; }
    bool mlp_nvfp4() const { return mlp_nvfp4_; }             ///< the MLP's projections are NVFP4 planes (else FP8)
    int device() const { return device_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    /// What the sessions share (session_internal.hpp's Shared): made by the first, gone with the last.
    std::weak_ptr<void>& shared() { return shared_; }
    /// Each layer's projection bytes on the card (the server's weight map).
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< the card's projection and head bytes (the load log's figure)
    uint64_t embedding_bytes() const { return (uint64_t) pack_.geo.n_vocab * pack_.geo.n_embd * 2; }   ///< the BF16 token embedding
    bool embedding_in_ram() const { return embd_host_ != nullptr; }
    /// The rows of a batch window (model::batch_window_rows): the sessions' windows of kRows each, at most kBatchRows.
    int window_rows() const { return minicpmo::window_rows(sessions()); }
    /// Every session backs its caches from this pool (model/adapter.hpp kv_back): its cells as its conversation grows, its
    /// logits while it holds one.
    core::SharedKvPool& kv_pool() { return kv_pool_; }
    cudaStream_t clear_stream() const { return clear_stream_; }   ///< new pool pages are cleared here (the greatest priority)
    /// What a running session takes from the pool at least (set by each session made).
    void set_least(uint64_t bytes) { least_ = bytes; }
    /// The caches' bytes of one position.
    uint64_t position_bytes() const;
    /// [vision] With --vision: a picture file's block of rows [n_rows][n_embd] (vision/plan.hpp: the overview and the
    /// slices, 64 rows each between their wrapper tokens' own rows). False with `err` without --vision or for a file that is
    /// no picture.
    bool encode_picture(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err) const;
    /// [vision] The pictures a file's plan cuts at `max_slices`, the overview first, each [64][n_embd]; `plan` when given
    /// gets the plan. A duplex unit's frame is read this way, the wrapper tokens its own to write (duplex_session.hpp).
    bool encode_pictures(const uint8_t* data, size_t bytes, int max_slices, std::vector<std::vector<float>>& pictures, std::string& err,
                         ImagePlan* plan = nullptr) const;
    /// [vision] With --vision: a WAV file's rows [n_rows][n_embd], 10 a second (audio/reference.hpp). The prompt writes
    /// <|audio_start|> and <|audio_end|> around their placeholders itself. False with `err` without --vision, for a file
    /// that is no WAV, or for a sound whose rows the context could not hold.
    bool encode_sound(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, std::string& err) const;
    /// [vision] The audio modules for a live stream (the duplex session's units); null without --vision.
    const AudioReference* audio() const { return audio_on_ ? &audio_ : nullptr; }

private:
    int64_t kv_floor_ = 0;   // --kv-pool: the tokens held from start (core::kKvFloorFull: every slot at the whole context)
    core::SharedKvPool kv_pool_;
    cudaStream_t clear_stream_ = nullptr;
    uint64_t least_ = 0, pool_spare_ = 0, floor_extra_ = 0;   // floor_extra_: the held floor beyond one conversation
    core::KvFloorShape floor_shape_;   // the floor the start holds (kv_floor_shape)
    uint64_t pool_room() const;   ///< the device memory the pool may take now
    void* place(const std::string& name, core::LoadPlan& reads, int file, std::string& err);
    /// A projection (FP8, or with `nvfp4` NVFP4 planes) and its scale onto the card; its bytes added to weight_bytes_.
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err, bool nvfp4);
    void* device_buf(uint64_t bytes);
    /// Once the weights have landed: the attention scale into every layer's q norm weights.
    bool fold_scale(std::string& err);
    /// [vision] The pack's omni/vision section into the CPU reference, and the wrapper tokens' embedding rows (vision_glue.cpp).
    bool stage_vision(std::string& err);
    static constexpr int kWrapRows = 5;      ///< <image>, </image>, <slice>, </slice>, the line feed
    OmniSection vision_section_;
    VisionReference vision_;
    std::vector<float> wrap_rows_;           ///< [kWrapRows][n_embd]
    bool vision_on_ = false;
    /// [vision] The pack's omni/audio section into the CPU reference (audio_glue.cpp).
    bool stage_audio(std::string& err);
    OmniSection audio_section_;
    AudioReference audio_;
    bool audio_on_ = false;

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    std::vector<float*> q_norms_;            ///< each layer's q norm weights on the card (LayerWeights::q_norm)
    std::vector<void*> dev_;                 ///< every device allocation, freed with the model
    uint16_t* embd_host_ = nullptr;          ///< pinned, mapped
    uint16_t* embd_dev_ = nullptr;
    Mat head_;
    float* output_norm_ = nullptr;
    RopeTab rope_;
    bool mlp_nvfp4_ = false;
    uint64_t weight_bytes_ = 0;              ///< the card's projection and head bytes
    std::vector<uint64_t> layer_bytes_;      ///< each layer's projection bytes (the server's weight map)
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
    std::weak_ptr<void> shared_;
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(MiniCpmModel& model, std::string& err);

/// What each session needs beside its caches (its graphs and staging), and with the KV pool what it keeps beside the pool
/// (the sampling buffers).
constexpr uint64_t kSessionFixed = 96ull << 20;
constexpr uint64_t kSessionOwn = 16ull << 20;
/// The device bytes a running slot's window graphs take, counted in the pool beside its pages.
constexpr uint64_t kSessionGraphs = 48ull << 20;
/// The device bytes a session takes for `context` positions: its caches, its logits and graphs.
uint64_t session_bytes(const Geometry& g, int64_t context);
/// The device bytes every session shares once on the card: the forward's scratch and the prompt path's (one allocation
/// each, as the first session makes them) and the room the kernels' workspaces and graphs take beside them.
uint64_t shared_bytes(const Geometry& g, bool mlp_nvfp4, int sessions);
/// A session's per-position caches as it lays them side by side (core::PooledKv::add_cells), each one's bytes a position:
/// every layer's K, then its V.
std::vector<uint64_t> pool_cells(const Geometry& g);
/// The device bytes the start's attach allocates for `sessions` slots beside the pool, one allocation each as they are made:
/// the forward's scratch and the prompt path's buffers the first session makes, and every session's own buffers (the picks,
/// the logprobs' rows). The attach-time KV check's input in --gpu-plan.
uint64_t attach_bytes(const Geometry& g, bool mlp_nvfp4, int sessions);
/// A session's fixed region of the pool (its logits), mapped while it holds a conversation.
uint64_t pool_fixed_bytes(const Geometry& g);
/// The KV floor (--kv-pool full|N, core::KvFloorShape) from the pack and the flags alone, the one the start holds and
/// --gpu-plan lays out: a conversation maps a session's fixed region and its cells as far as it reaches, in whole granules
/// of `gran`.
core::KvFloorShape kv_floor_shape(const Geometry& g, int64_t context, int sessions, uint64_t gran);
/// The split-K workspace of the decode window's NVFP4 MLP products (floats of partial sums, tickets); 0 for FP8.
void mlp_workspace(const Geometry& g, bool mlp_nvfp4, size_t& partial, size_t& tickets);
/// The rotary tables' device bytes for `context` positions, one allocation each (lo, hi).
uint64_t rope_bytes(int64_t context);

}  // namespace basalt::models::minicpmo
