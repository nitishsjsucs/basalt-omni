// src/models/minicpmo/session_state.cpp - a MiniCPM-o session's state out of the forward: its checkpoints (empty: the
// cells are all a conversation holds), the layers' cells to and from host memory, and the KV pool's growth and trim.
#include "models/minicpmo/session_internal.hpp"

namespace basalt::models::minicpmo {

namespace {
constexpr int kCellFormat = 3;   // fp16 cells, as the conversation store names them
}

// Every layer is full causal attention over cells written at their own positions: nothing moves forward only, so a
// checkpoint at `pos` has no bytes (running_bytes stays 0) and the cells below `pos` are the conversation there.
model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "minicpmo: a checkpoint past the session's position"};
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    stale_ = false;
    return {};
}

size_t Session::cells_bytes(int64_t positions) const { return (size_t) g_.n_layers * 2 * (size_t) positions * cell_bytes(); }

// A layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run, K then V.
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "minicpmo: positions past the context"};
    cudaStreamSynchronize(stream_);
    kv.clear();
    const size_t row = cell_bytes(), run = (size_t) positions * row;
    for (int l = 0; l < g_.n_layers; ++l) {
        const SegKv& c = caches_[(size_t) l];
        core::ConversationKv k;
        k.format = kCellFormat;
        k.page_size = 1;
        k.cells = positions;
        k.heads = g_.n_kv;
        k.head_dim = g_.head_dim;
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, c.cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        k.v.resize_for_overwrite(run);
        if (!down(c.k, k.k) || !down(c.v, k.v)) return {model::Status::Error, "minicpmo: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "minicpmo: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    cudaStreamSynchronize(stream_);
    const size_t row = cell_bytes(), run = (size_t) positions * row;
    if (kv.size() != (size_t) g_.n_layers) return {model::Status::Error, "minicpmo: a parked conversation has other caches"};
    for (int l = 0; l < g_.n_layers; ++l) {
        const SegKv& c = caches_[(size_t) l];
        const core::ConversationKv& from = kv[(size_t) l];
        if (from.format != kCellFormat || from.cells != positions || from.heads != g_.n_kv || from.head_dim != g_.head_dim ||
            from.k.size() < run || from.v.size() < run)
            return {model::Status::Error, "minicpmo: a parked conversation has other caches"};
        const auto up = [&](void* dev, const core::ConversationBuffer& buf) {
            return buf.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, c.cs, false);
            });
        };
        if (!up(c.k, from.k) || !up(c.v, from.v)) return {model::Status::Error, "minicpmo: writing a cache back failed"};
    }
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    bool refused = false;
    std::string err;
    if (pooled_.back(std::min<int64_t>(positions, m_.context()), m_.kv_pool(), m_.clear_stream(), refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "minicpmo: " + err};
}

model::Result Session::drop_positions(int64_t first, int64_t count) {
    if (stale_) return stale();
    const int64_t len = (int64_t) hist_.size();
    if (first < 0 || count < 1 || first + count > len) return {model::Status::Error, "minicpmo: a range to drop past the conversation"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "minicpmo: the session stream failed"};
    try {
        for (int l = 0; l < g_.n_layers; ++l) kv_rebase(caches_[(size_t) l], g_.shape(), m_.rope(), first, count, len - first - count, stream_);
    } catch (const std::exception& e) {
        stale_ = true;
        return {model::Status::Error, std::string("minicpmo: ") + e.what()};
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        stale_ = true;
        return {model::Status::Error, "minicpmo: dropping a range failed"};
    }
    hist_.erase(hist_.begin() + first, hist_.begin() + first + count);
    kv_trim(len - count);   // the cells past the new length go back to the pool
    head_rows_ = 0;
    return {};
}

// a slot that holds nothing gives back its logits and window graphs (their memory is counted in the pool's)
void Session::kv_trim(int64_t positions) {
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        graphs_.clear();
        direct_.clear();
    }
    pooled_.trim(positions, m_.kv_pool());
}

std::string Session::kv_pool_line() const {
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) m_.kv_pool().pool.free() / 1048576.0, (double) m_.kv_pool().pool.budget() / 1048576.0,
                  (long long) pooled_.backed(), (double) pooled_.backing() / 1048576.0);
    return line;
}

std::vector<Session::CardKv> Session::kv_by_card() const { return {{m_.device(), pooled_.backing()}}; }

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

}  // namespace basalt::models::minicpmo
