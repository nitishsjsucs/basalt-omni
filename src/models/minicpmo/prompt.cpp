// src/models/minicpmo/prompt.cpp - the prompt path of a MiniCPM-o session (prompt.hpp).
#include "models/minicpmo/prompt.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "models/minicpmo/model.hpp"

#include <algorithm>

namespace basalt::models::minicpmo {

namespace bk = basalt::kernels;
namespace fp8 = basalt::prefill::fp8;
namespace fp4d = basalt::prefill::fp4_dense;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool mlp_nvfp4) {
    const size_t C = kChunk, E = (size_t) g.n_embd, F = (size_t) g.n_ff, qd = (size_t) g.q_dim(), kd = (size_t) g.kv_dim();
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E);
    q_ = c.take<float>(C * qd), qp_ = c.take<float>(C * qd), k_ = c.take<float>(C * kd), v_ = c.take<float>(C * kd);
    act_ = c.take<uint8_t>(fp8::act_bytes((int64_t) C, (int64_t) std::max({E, qd, mlp_nvfp4 ? (size_t) 0 : F})));
    if (mlp_nvfp4) {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, F)));
        gs_ = c.take<float>(C), hmax_ = c.take<float>(C);
        h16_ = c.take<uint16_t>(C * F);
    } else {
        g_ = c.take<float>(C * F), u_ = c.take<float>(C * F);
    }
}

uint64_t PromptPath::bytes(const Geometry& g, bool mlp_nvfp4) {
    PromptPath p;
    Carve c;
    p.layout(c, g, mlp_nvfp4);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    if (io_h_) cudaFreeHost(io_h_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MiniCpmModel& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    Carve c;
    layout(c, m.geo(), m.mlp_nvfp4());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m.geo(), m.mlp_nvfp4());
    return true;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        if (tokens) io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    if (tokens) cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced) {
    const Geometry& g = m_->geo();
    stage(tokens, rows, pos0, st);
    bk::iq_embed_rows(kTypeBF16, m_->embedding(), (size_t) g.n_embd * 2, io_, rows, g.n_embd, x_, st);
    layers(rows, pos0, caches, st, paced);
}

void PromptPath::embeddings(const float* emb, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st) {
    stage(nullptr, rows, pos0, st);
    cudaMemcpyAsync(x_, emb, (size_t) rows * m_->geo().n_embd * sizeof(float), cudaMemcpyHostToDevice, st);
    layers(rows, pos0, caches, st, false);
}

// Each layer: x += o(attention(norm(x))), then x += down(silu(gate(n)) * up(n)) with n = norm(x). The final norm and the
// head are a decode window's: the read's last token goes through one.
void PromptPath::layers(int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced) {
    const MiniCpmModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t F = g.n_ff, qd = g.q_dim(), kd = g.kv_dim();
    const float eps = g.rms_eps;
    const int32_t* pos = io_ + kChunk;
    constexpr int kSlice = 4;   // layers a paced slice launches
    for (int l = 0; l < g.n_layers; ++l) {
        if (paced && l % kSlice == 0) {   // the slice's share of the step budget: its rows times its part of the layers
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);   // the slice before the last has run
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        // attention
        fp8::rms_norm_quantize(x_, w.attn_norm, eps, rows, E, act_, nullptr, st);
        const fp8::Segment qkv[3] = {{w.q.w, w.q.rows, w.q.scale, q_, qd}, {w.k.w, w.k.rows, w.k.scale, k_, kd},
                                     {w.v.w, w.v.rows, w.v.scale, v_, kd}};
        fp8::gemm_segmented(qkv, 3, E, act_, rows, fp8::Epilogue::Store, st);
        Prep p;
        p.q = q_, p.k = k_, p.v = v_, p.ldq = qd, p.ldk = kd, p.ldv = kd, p.pos = pos;
        p.q_norm = w.q_norm, p.k_norm = w.k_norm, p.rope = m.rope(), p.eps = eps, p.sh = g.shape();
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.sh = g.shape(), a.kv = caches[(size_t) l];
        a.out = q_;   // the projections are spent
        attn_prompt(a, rows, st);
        fp8::quantize(q_, rows, qd, qd, act_, st);
        fp8::gemm(w.o.w, E, qd, w.o.scale, act_, rows, x_, E, fp8::Epilogue::Add, st);
        // the MLP
        if (m.mlp_nvfp4()) {
            fp4d::rms_norm_quantize(x_, w.ffn_norm, eps, rows, E, a4_, gs_, nullptr, st);
            fp4d::swiglu(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, h16_, F, st, hmax_);
            fp4d::quantize_amax(h16_, hmax_, rows, F, F, a4_, gs_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4_, gs_, rows, x_, E, true, st);
        } else {
            fp8::rms_norm_quantize(x_, w.ffn_norm, eps, rows, E, act_, nullptr, st);
            const fp8::Segment gu[2] = {{w.gate.w, w.gate.rows, w.gate.scale, g_, F}, {w.up.w, w.up.rows, w.up.scale, u_, F}};
            fp8::gemm_segmented(gu, 2, E, act_, rows, fp8::Epilogue::Store, st);
            bk::swiglu_scaled(g_, u_, nullptr, nullptr, g_, rows, F, F, st);
            fp8::quantize(g_, rows, F, F, act_, st);
            fp8::gemm(w.down.w, E, F, w.down.scale, act_, rows, x_, E, fp8::Epilogue::Add, st);
        }
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == g.n_layers)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::minicpmo
