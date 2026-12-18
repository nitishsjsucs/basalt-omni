// src/models/minicpmo/session.cpp - a MiniCPM-o session's setup: the forward scratch its sessions share, the session's own
// buffers, and make_session.
#include "models/minicpmo/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::minicpmo {

Shared::~Shared() {
    for (void* p : bufs) cudaFree(p);
}

namespace {

// The forward's scratch of `R` rows, one allocation each through `a` (bytes -> pointer, null once one failed): what
// Shared::init allocates and what the sizing counts. `blog`: the batch windows' logits.
template <class A>
void lay_shared(Shared& s, const Geometry& g, bool mlp_nvfp4, int64_t R, bool blog, A&& a) {
    const int64_t E = g.n_embd, F = g.n_ff, qd = g.q_dim(), kd = g.kv_dim();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E);
    s.q = f(R * qd), s.qp = f(R * qd), s.k = f(R * kd), s.v = f(R * kd);
    if (!mlp_nvfp4) s.g = f(R * F), s.u = f(R * F);   // an NVFP4 pair leaves H as the next product's rows itself
    s.act = a(wg::act_bytes(std::max(E, qd)));
    s.act_h = a(wg::act_bytes(F));
    s.attn_scr = f((int64_t) attn_scratch_floats(kRows, g.n_head));   // (attn_rows' groups)
    s.blog = blog ? f(R * g.n_vocab) : nullptr;   // a batch window's logits (the side scratch reads prompts: no head)
    s.io = (int32_t*) a(2 * R * 4);
    mlp_workspace(g, mlp_nvfp4, s.ws.partial_floats, s.ws.tickets_n);
    if (s.ws.tickets_n) {
        s.ws.partial = f((int64_t) s.ws.partial_floats);
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
}

// A session's own buffers beside the pool, one allocation each through `a`: the picks and the logprobs' rows. What
// Session::init allocates and what the sizing counts.
template <class A>
void lay_own(int32_t*& pick, float*& lp, const Geometry& g, A&& a) {
    pick = (int32_t*) a(4 * 32);
    lp = (float*) a((bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (size_t) kRows * bk::kLogprobStride) * 4);
}

// The device bytes of what the first session makes for `sessions` slots: the forward's scratch (the batch windows' and,
// with them, the side one) and the prompt path's buffers, one allocation each.
uint64_t shared_allocations(const Geometry& g, bool mlp_nvfp4, int sessions) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {   // Shared::init's least
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 256));
        return mark;
    };
    Shared s;
    lay_shared(s, g, mlp_nvfp4, window_rows(sessions), sessions > 1, count);
    if (sessions > 1) lay_shared(s, g, mlp_nvfp4, kRows, false, count);   // the side scratch
    return sum + core::cuda_malloc_bytes(PromptPath::bytes(g, mlp_nvfp4));
}

}  // namespace

uint64_t shared_bytes(const Geometry& g, bool mlp_nvfp4, int sessions) {
    return shared_allocations(g, mlp_nvfp4, sessions) + (256ull << 20);   // and the kernels' workspaces and graphs beside them
}

uint64_t attach_bytes(const Geometry& g, bool mlp_nvfp4, int sessions) {
    uint64_t sum = shared_allocations(g, mlp_nvfp4, sessions);
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {   // core::device_take's least
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    int32_t* pick = nullptr;
    float* lp = nullptr;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(pick, lp, g, count);
    return sum;
}

bool Shared::init(const MiniCpmModel& m, int rows, bool main, std::string& err) {
    R = rows;
    bool ok = true;
    auto a = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    lay_shared(*this, m.geo(), m.mlp_nvfp4(), R, main && m.sessions() > 1, a);
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err)) return false;
    if (m.sessions() > 1) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, false, err)) return false;
    }
    return true;
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    graphs_.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    bool ok = true;
    // the caches come from the KV pool as the conversation grows: every layer's cells side by side in one range of the
    // context, mapped as far as the conversation reaches; the logits are a fixed region, mapped while the session holds a
    // conversation
    uint8_t* fixed = (uint8_t*) pooled_.add_fixed(pool_fixed_bytes(g_), err);
    if (!fixed) return false;
    std::vector<void*> at;
    const int64_t cs = pooled_.add_cells(pool_cells(g_), m_.context(), at, err);
    if (cs == 0) return false;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    for (int l = 0; l < g_.n_layers; ++l) caches_[(size_t) l] = {at[(size_t) 2 * l], at[(size_t) 2 * l + 1], cs};
    logits_ = (float*) fixed;
    {   // what a running slot takes from the pool at least, its window graphs counted in it
        pooled_.set_unmapped(kSessionGraphs);
        m_.set_least(pooled_.least_backing());
    }
    lay_own(pick_, lp_, g_, [&](size_t bytes) { return alloc(bytes, ok); });
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * 32) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    return true;
}

std::unique_ptr<model::ModelSession> make_session(MiniCpmModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::minicpmo
