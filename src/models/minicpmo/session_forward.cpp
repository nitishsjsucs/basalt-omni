// src/models/minicpmo/session_forward.cpp - a MiniCPM-o session's forward: a call's staging, the window's graph, the layers'
// body and the draw.
#include "models/minicpmo/session_internal.hpp"

#include "basalt/core/device_take.hpp"

namespace basalt::models::minicpmo {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

// A call's tokens and positions to the card (pos0.., or every row's own in `positions`).
void Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(x_->io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

// One window of this session: a shape's first window runs direct, its second is captured, the rest replay the graph. The
// attention's launch grid does not depend on the position, so a shape is its rows and its head rows.
// `embedded` (host [rows][n_embd]): the rows' embeddings themselves, in place of the tokens' gather; such a window has
// graphs of its own.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const float* embedded) {
    stage(tokens, rows, pos0, nullptr);
    if (embedded) cudaMemcpyAsync(x_->x, embedded, (size_t) rows * g_.n_embd * sizeof(float), cudaMemcpyHostToDevice, stream_);
    const bool emb = embedded != nullptr;
    const uint64_t key = ((uint64_t) keep_hidden_ << 17) | ((uint64_t) emb << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    try {
        auto it = graphs_.find(key);
        if (it != graphs_.end()) return it->second.launch(stream_, err) && check(err);
        if (direct_.insert(key).second) {
            body(rows, head, logits_, emb);
            return check(err);
        }
        core::CapturedGraph gr;
        if (!gr.begin(stream_, err)) return false;
        body(rows, head, logits_, emb);
        if (!gr.end(stream_, err)) return false;
        if (!gr.launch(stream_, err)) return false;
        graphs_.emplace(key, std::move(gr));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return check(err);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The caches of layer l for the rows of the call: the batch window's segments, or this session's own.
KvSegs Session::kv_segs(int l) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) l];
    return s;
}

// The attention of `rows` rows in groups of up to kRows (its split scratch holds kRows rows), each group's segments
// those of its rows: a row's arithmetic does not depend on the rows beside it.
void Session::attn_rows(const Attn& a, int64_t qd, int rows) {
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int n = std::min(kRows, rows - r0);
        Attn g = a;
        g.q = a.q + (size_t) r0 * qd;
        g.pos = a.pos + r0;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * qd;
        if (a.kv.at.n > 0) {   // the segments that hold rows r0 .. r0 + n - 1, their first rows from r0
            g.kv.at.n = 0;
            for (int k = 0; k < a.kv.at.n; ++k) {
                const int b = std::max(a.kv.at.row0[k], r0), e = std::min(a.kv.at.row0[k + 1], r0 + n);
                if (b >= e) continue;
                g.kv.c[g.kv.at.n] = a.kv.c[k];
                g.kv.at.row0[g.kv.at.n++] = b - r0;
            }
            g.kv.at.row0[g.kv.at.n] = n;
        }
        attn_decode(g, n, stream_);
    }
}

// The layers and the head over `rows` rows (tokens and positions staged). A layer is x += o(attention(norm(x))), then
// x += down(silu(gate(n)) * up(n)) with n = norm(x): the two residual products add straight into the rows. The head reads
// the last `head` rows through the final norm into `logits` ([head][V]).
void Session::body(int rows, int head, float* logits, bool embedded) {
    Shared& x = *x_;
    const int E = g_.n_embd;
    const int64_t F = g_.n_ff, qd = g_.q_dim(), kd = g_.kv_dim();
    const int32_t* tok = x.io;
    const int32_t* pos = x.io + x.R;
    bk::PdlScope pdl(true, true);
    if (!embedded) bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, tok, rows, E, x.x, stream_);   // else the rows are staged
    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l);
        // the attention
        wg::norm_pack(x.x, w.attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        {
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = E;
            c.m[0] = {w.q.w, w.q.rows, w.q.scale, x.q, qd};
            c.m[1] = {w.k.w, w.k.rows, w.k.scale, x.k, kd};
            c.m[2] = {w.v.w, w.v.rows, w.v.scale, x.v, kd};
            c.n = 3;
            wg::gemm(c, x.act, rows, x.ws, stream_);
        }
        Prep p;
        p.q = x.q, p.k = x.k, p.v = x.v, p.ldq = qd, p.ldk = kd, p.ldv = kd;
        p.pos = pos;
        p.q_norm = w.q_norm, p.k_norm = w.k_norm, p.rope = m_.rope(), p.eps = g_.rms_eps;
        p.sh = g_.shape();
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        attn_prep(p, rows, stream_);
        Attn a;
        a.q = x.qp, a.pos = pos, a.sh = p.sh;
        a.kv = p.kv;
        a.scratch = x.attn_scr;
        a.act = x.act;
        attn_rows(a, qd, rows);
        {
            wg::Call c;
            c.fmt = wg::Format::F8;
            c.K = qd;
            c.m[0] = {w.o.w, w.o.rows, w.o.scale, x.x, E};
            c.epi = wg::Epilogue::Add;
            wg::gemm(c, x.act, rows, x.ws, stream_);
        }
        // the MLP: H = silu(gate n) * (up n) as the down product's bf16 rows
        wg::norm_pack(x.x, w.ffn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        {
            wg::Call c;
            c.fmt = w.gate.fmt;
            c.K = E;
            c.n = 2;
            if (m_.mlp_nvfp4()) {   // the pair's own epilogue
                c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, F};
                c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, F};
                c.epi = wg::Epilogue::SwiGLU;
                c.act_out = x.act_h;
                wg::gemm(c, x.act, rows, x.ws, stream_);
            } else {
                c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, x.g, F};
                c.m[1] = {w.up.w, w.up.rows, w.up.scale, x.u, F};
                wg::gemm(c, x.act, rows, x.ws, stream_);
                bk::swiglu_bf16(x.g, x.u, x.act_h, rows, F, F, stream_);
            }
        }
        {
            wg::Call c;
            c.fmt = w.down.fmt;
            c.K = F;
            c.m[0] = {w.down.w, w.down.rows, w.down.scale, x.x, E};
            c.epi = wg::Epilogue::Add;
            wg::gemm(c, x.act_h, rows, x.ws, stream_);
        }
    }
    if (head <= 0) return;
    // the final norm of the head's rows, then the head: the checkpoint's own rows, FP8 with a scale per row
    float* const kept = keep_hidden_ && !view_ ? hidden_ : nullptr;   // a session's own window; a batch window keeps none
    wg::norm_pack(x.x + (size_t) (rows - head) * E, m_.output_norm(), g_.rms_eps, E, head, x.act, kept, stream_);
    const Mat& hm = m_.head();
    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K = hm.K;
    c.m[0] = {hm.w, hm.rows, nullptr, logits, (int64_t) g_.n_vocab};
    c.m[0].row_scales = hm.scale;
    c.n = 1;
    wg::gemm(c, x.act, head, x.ws, stream_);
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    sampling_ = sp;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::minicpmo
