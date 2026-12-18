// src/models/minicpmo/session_internal.hpp - one conversation of the MiniCPM-o language model: its caches (a cell per
// position for every layer) and the forward of a decode window, replayed from a CUDA graph per window shape.
//
// A row's result does not depend on the other rows of its call: the products take a fixed reduction order per row, the
// attention splits a row's keys by its own key count and the element-wise steps run per value. The positions and tokens
// are read on the card. A batch window (docs/architecture/batching.md) is the same forward over several sessions' rows,
// each segment's attention reading and writing its own session's caches.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/minicpmo/kernels.hpp"
#include "basalt/program/expert_spill.hpp"
#include "models/minicpmo/duplex_session.hpp"
#include "models/minicpmo/model.hpp"
#include "models/minicpmo/prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::minicpmo {

namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;

constexpr int kStage = 4;   // pinned staging slots for a call's tokens and positions

// The forward scratch every session of the model shares (one call at a time: each call syncs its stream before it
// returns, and a batch window syncs every session's stream before it starts) for R rows, and the batch windows' graphs.
// The main one holds a batch window's rows and the prompt path; `side` a decode window's, for a slot's short prompt chunk
// read beside the batch windows (on the reading thread). One session runs no batch window and reads nothing beside one:
// it has neither `side` nor the batch logits.
struct Shared {
    int R = kRows;
    float* x = nullptr;                                         // the rows [R][E]
    float *q = nullptr, *qp = nullptr;                          // [R][q width]
    float *k = nullptr, *v = nullptr;                           // [R][kv width]
    float *g = nullptr, *u = nullptr;                           // an FP8 MLP's gate and up [R][n_ff]
    void *act = nullptr, *act_h = nullptr;                      // wgemm activations: a product's input, and the MLP's H
    wg::Workspace ws;                                           // the NVFP4 MLP products' split-K sums (FP8 products take none)
    float* attn_scr = nullptr;
    float* blog = nullptr;                                      // a batch's logits [R][V]
    int32_t* io = nullptr;                                      // tokens [R], positions [R]
    model::BatchShared batch;
    PromptPath prompt;
    std::unique_ptr<Shared> side;
    std::vector<void*> bufs;
    // session.cpp
    ~Shared();
    bool init(const MiniCpmModel& m, int rows, bool main, std::string& err);
};

class Session final : public model::BatchSession {
public:
    explicit Session(MiniCpmModel& m) : m_(m), g_(m.geo()) {}
    // session.cpp
    ~Session() override;
    bool init(std::string& err);
    // session_decode.cpp
    model::Result decode_window(const model::DecodeRequest& r) override;

    int batch_rows() const override { return sh_->R; }

protected:
    // the hooks of the shared driver (model/batch_driver.hpp)
    const char* batch_name() const override { return "minicpmo"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string&) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        return draw(v.reqs[i], 0, v.head[i], err, v.stream);
    }

public:
    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override;
    // session_decode.cpp
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    std::string info_words() const override;
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    model::Result set_low_memory(bool, int64_t&) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    /// A teacher-forced window scores up to a decode window's rows; the model drafts nothing (max_window() stays 1).
    int max_verify_window() const override { return kRows; }

    // ---- conversations: every layer's cells by position (save_cells / restore_cells). Nothing of a conversation moves
    // forward only, so its running state is empty: a checkpoint at `pos` is the cells below it.
    // session_state.cpp
    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;
    size_t cell_bytes() const { return (size_t) g_.kv_dim() * 2; }   // one layer's K or V of a position (fp16)
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result kv_back(int64_t positions) override;
    /// The duplex session's window (duplex.hpp): positions [first, first + count) leave the conversation, the cells after
    /// them move down with their keys turned back by `count` positions (kv_rebase), and the next read goes on at the
    /// conversation's new length. Refused past what the session has read.
    model::Result drop_positions(int64_t first, int64_t count);
    /// Up to kRows embedding rows (host [n][n_embd]) read at pos.. as a decode window reads tokens, the rows standing in for
    /// the tokens' embeddings: the same arithmetic as decode_window, so rows that are tokens' own give the tokens' bits.
    /// `logits` (host [n_vocab], or null) gets the last row's. The duplex unit's audio rows are read this way: the logits
    /// after the last one are its decision (duplex.hpp).
    model::Result decode_rows(const float* rows, int n, int64_t pos, float* logits);
    MiniCpmModel& model() { return m_; }
    /// While on, a window's own head rows keep their final-norm rows (what the head reads) for copy_hidden: the speech
    /// model's conditioning for a spoken token is the state at the token's own position. Off by default: the windows
    /// then run as they always did.
    model::Result keep_hidden(bool on);
    /// The final-norm row [n_embd] of head row `row` of the last window.
    model::Result copy_hidden(int row, float* out);
    // session_live.cpp: the engine's LIVE line, a duplex session on this session (duplex_session.hpp)
    model::Result live_command(const std::string& words, std::string& reply, bool& open) override;
    int64_t length() const { return (int64_t) hist_.size(); }
    void kv_trim(int64_t positions) override;
    std::string kv_pool_line() const override;
    int prefill_window_rows() const override { return kChunk; }
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;

private:
    static model::Result stale() {
        return {model::Status::Error, "minicpmo: a failed read left the conversation's state unknown: start it over or restore a checkpoint"};
    }
    // session_forward.cpp
    void* alloc(size_t bytes, bool& ok);
    void stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions);
    bool forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const float* embedded = nullptr);
    bool check(std::string& err);
    KvSegs kv_segs(int l) const;
    void attn_rows(const Attn& a, int64_t qd, int rows);
    void body(int rows, int head, float* logits, bool embedded = false);
    core::HeadRows head_rows() const { return {logits_, stream_, d_hist_, history_len_}; }
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st);

    MiniCpmModel& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    std::vector<SegKv> caches_;              // [layer]
    core::PooledKv pooled_;                  // the layers' cells and the logits, backed from the model's KV pool
    std::shared_ptr<Shared> sh_;
    Shared* x_ = nullptr;                    // the scratch this session's forward runs on: sh_'s, or its side one
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: head rows, rows
    std::set<uint64_t> direct_;                        // the shapes whose first window has run
    const model::BatchView* view_ = nullptr;
    float* logits_ = nullptr;
    float* lp_ = nullptr;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> hist_;
    bool stale_ = false;
    core::HeadDraws draws_;                  // the request's bias and the requests on the last window's head rows
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    int head_rows_ = 0;
    std::unique_ptr<DuplexSession> live_;    // the LIVE line's duplex session, once one was opened
    float* hidden_ = nullptr;                // [kRows][n_embd] fp32, once keep_hidden asked for it
    bool keep_hidden_ = false;
};

}  // namespace basalt::models::minicpmo
