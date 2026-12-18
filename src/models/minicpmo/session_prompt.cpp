// src/models/minicpmo/session_prompt.cpp - a MiniCPM-o session's prompt: the chunks of the canonical grid, and embedding
// rows from outside.
#include "models/minicpmo/session_internal.hpp"

#include "models/minicpmo/audio/wav.hpp"

namespace basalt::models::minicpmo {

// A prompt read in pieces of the canonical grid (each ends at the next multiple of kChunk of the absolute position): a
// piece of more rows than a decode window runs the prompt path, a shorter one decode windows, so a prompt's rows take
// the same arithmetic in one call or one call a piece. A piece read beside batch windows (r.beside, on a worker thread)
// runs on the prompt path's stream, paced, or (a decode window's rows) on the side scratch launched direct: it shares
// no scratch, stream or graph with the windows.
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    std::optional<core::OnDevice> on;
    if (r.beside) on.emplace(m_.device());
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "minicpmo: the prompt runs past the context"};
    if (model::Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    std::string err;
    const cudaStream_t ps = r.beside ? sh_->prompt.beside_stream() : stream_;
    if (r.beside) cudaStreamSynchronize(stream_);   // after the session's own work
    int windows = 0;
    for (int t0 = 0; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int n = (int) std::min<int64_t>(r.n_tokens - t0, (at / kChunk + 1) * kChunk - at);
        if (n > kRows) {   // the prompt path
            try {
                sh_->prompt.chunk(r.tokens + t0, n, at, caches_, ps, r.beside);
            } catch (const std::exception& e) {
                return {model::Status::Error, std::string("minicpmo: the prompt: ") + e.what()};
            }
            if (!check(err)) return {model::Status::Error, "minicpmo: " + err};
            if (cudaStreamSynchronize(ps) != cudaSuccess) return {model::Status::Error, "minicpmo: the prompt failed"};
            head_rows_ = 0;   // no logits for these rows
        } else if (r.beside) {   // the side scratch, launched direct (a graph holds the scratch it was captured on)
            if (!sh_->side) return {model::Status::Error, "minicpmo: a chunk beside the windows of a start without them"};
            x_ = sh_->side.get();
            stage(r.tokens + t0, n, at, nullptr);
            try {
                body(n, 0, logits_);
            } catch (const std::exception& e) {
                x_ = sh_.get();
                return {model::Status::Error, std::string("minicpmo: the prompt: ") + e.what()};
            }
            x_ = sh_.get();
            if (!check(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "minicpmo: the prompt failed"};
            head_rows_ = 0;
        } else {
            if (!forward(r.tokens + t0, n, at, 0, err)) return {model::Status::Error, "minicpmo: " + err};
            head_rows_ = 0;
            ++windows;
        }
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        if (r.progress && (n > kRows || windows % 64 == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "minicpmo: the prompt failed"};
    stale_ = false;
    return {};
}

// [vision] A media file's rows, what the request's run of placeholders stands for: a picture's block (vision/plan.hpp), or
// the rows of a sound (a WAV file; audio/reference.hpp). The rows are placed as a sequence, so the grid stays empty.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) {
    std::string err;
    const bool ok = is_wav(data, bytes) ? m_.encode_sound(data, bytes, rows, n_rows, err) : m_.encode_picture(data, bytes, rows, n_rows, err);
    if (!ok) return {model::Status::Error, "minicpmo: " + err};
    grid = {};
    return {};
}

// Rows an encoder outside the engine made stand in for the embeddings of their placeholder tokens: read as prompt chunks,
// causal like any other row. The history takes the placeholder's id for each.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "minicpmo: no embedding rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "minicpmo: the prompt runs past the context"};
    if (model::Result b = kv_back(pos + n_rows); !b.ok()) return b;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    stale_ = true;   // until the rows are in
    std::string err;
    for (int t0 = 0; t0 < n_rows; t0 += kChunk) {
        const int n = std::min(kChunk, n_rows - t0);
        try {
            sh_->prompt.embeddings(rows + (size_t) t0 * g_.n_embd, n, pos + t0, caches_, stream_);
        } catch (const std::exception& e) {
            return {model::Status::Error, std::string("minicpmo: the embedding rows: ") + e.what()};
        }
        if (!check(err)) return {model::Status::Error, "minicpmo: " + err};
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "minicpmo: the embedding rows failed"};
    }
    hist_.insert(hist_.end(), (size_t) n_rows, g_.image_token);
    head_rows_ = 0;   // no logits for these rows
    stale_ = false;
    return {};
}

}  // namespace basalt::models::minicpmo
