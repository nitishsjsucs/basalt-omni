// src/models/minicpmo/session_decode.cpp - a MiniCPM-o session's decode windows (its own and a batch's) and the sampling
// calls on a window's rows.
#include "models/minicpmo/session_internal.hpp"

namespace basalt::models::minicpmo {

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "minicpmo: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "minicpmo: the window runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    std::string err;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "minicpmo: " + err};
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, err, stream_);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "minicpmo: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "minicpmo: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "minicpmo: the window failed"};
    return {};
}

model::Result Session::decode_rows(const float* rows, int n, int64_t pos, float* logits) {
    if (n < 1 || n > kRows) return {model::Status::Error, "minicpmo: a window of embedding rows holds 1 to 16"};
    if (stale_ && pos > 0) return stale();
    if (pos + n > m_.context()) return {model::Status::Refused, "minicpmo: the window runs past the context"};
    if (model::Result b = kv_back(pos + n); !b.ok()) return b;
    std::string err;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const std::vector<int32_t> pads((size_t) n, g_.image_token);   // the history's ids for these rows; the window gathers none
    const int head = logits ? 1 : 0;
    if (!forward(pads.data(), n, pos, head, err, rows)) return {model::Status::Error, "minicpmo: " + err};
    hist_.insert(hist_.end(), pads.begin(), pads.end());
    head_rows_ = head;
    if (logits && core::device_copy(logits, logits_, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "minicpmo: copying the logits failed"};
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "minicpmo: the window failed"};
    return {};
}

bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_) {
        err = stale().message;
        return false;
    }
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) {
        err = b.message;
        return false;
    }
    return true;
}

// the forward's launches depend on the rows alone: the key is the driver's composition
bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string&) {
    stage(v.w.tokens.data(), v.w.rows, 0, v.w.positions.data());
    return true;
}

bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    view_ = &v;
    try {
        body(v.w.rows, v.w.rows, sh_->blog);
    } catch (const std::exception& e) {
        view_ = nullptr;
        err = e.what();
        return false;
    }
    view_ = nullptr;
    return true;
}

void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    const int h = v.head[i];
    const int64_t V = g_.n_vocab;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    head_rows_ = h;
    if (h == 0) return;
    cudaMemcpyAsync(logits_, sh_->blog + (size_t) (sg.row0 + sg.rows - h) * V, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "minicpmo: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "minicpmo: the row is not in the last window"};
    int32_t t = 0;
    if (!draws_.redraw(head_rows(), row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e))
        return {model::Status::Error, "minicpmo: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "minicpmo: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    if (draws_.logprobs(head_rows(), row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "minicpmo: the log probabilities failed"};
    return {};
}

// the KV format and where the weights are: on the card, the embedding in RAM (as the dense stack reports a dense model)
std::string Session::info_words() const {
    return "kv=fp16 gpu_weight_bytes=" + std::to_string(m_.weight_bytes() + (m_.embedding_in_ram() ? 0 : m_.embedding_bytes())) +
           " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.embedding_in_ram() ? m_.embedding_bytes() : 0) + " " +
           program::spill_words({});
}

// The weights as the server's map: each layer's projection bytes, all on the one card.
bool Session::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, std::vector<uint8_t>(bytes.size(), (uint8_t) core::ExpertHome::Vram), homes, routed);
    return true;
}

// SLEEP / WAKE: every weight stays on the card, so the session has nothing to lend: ok, no slots, SLEEP goes on to the
// driver.
model::Result Session::set_low_memory(bool, int64_t&) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "minicpmo: the session stream failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "minicpmo: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "minicpmo: copying the logits failed"};
    return {};
}

model::Result Session::keep_hidden(bool on) {
    if (on && !hidden_) {
        bool ok = true;
        hidden_ = static_cast<float*>(alloc((size_t) kRows * g_.n_embd * sizeof(float), ok));
        if (!ok) {
            cudaGetLastError();
            hidden_ = nullptr;
            return {model::Status::Error, "minicpmo: out of device memory for the kept hidden rows"};
        }
    }
    keep_hidden_ = on;
    return {};
}

model::Result Session::copy_hidden(int row, float* out) {
    if (!keep_hidden_ || row < 0 || row >= head_rows_) return {model::Status::Error, "minicpmo: no kept hidden row for that row"};
    if (core::device_copy(out, hidden_ + (size_t) row * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "minicpmo: copying the hidden row failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

}  // namespace basalt::models::minicpmo
