// src/models/minicpmo/model.cpp - loads a MiniCPM-o pack's language model: its weights to the main card, the embedding to
// mapped host memory, the context and the KV pool sized from what they leave.
#include "models/minicpmo/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace basalt::models::minicpmo {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;

uint64_t cell_bytes(const Geometry& g) { return (uint64_t) g.kv_dim() * 2; }   // one layer's K or V of a position, fp16

}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context) {
    return (uint64_t) g.n_layers * 2 * cell_bytes(g) * (uint64_t) context + kSessionFixed + (uint64_t) kRows * (uint64_t) g.n_vocab * 4;
}

std::vector<uint64_t> pool_cells(const Geometry& g) { return std::vector<uint64_t>((size_t) g.n_layers * 2, cell_bytes(g)); }

uint64_t pool_fixed_bytes(const Geometry& g) { return (uint64_t) kRows * g.n_vocab * 4 + 1024; }

core::KvFloorShape kv_floor_shape(const Geometry& g, int64_t context, int sessions, uint64_t gran) {
    uint64_t stride = 0;   // add_cells: each cache at a 16-byte offset
    for (const uint64_t c : pool_cells(g)) stride += (c + 15) & ~(uint64_t) 15;
    const uint64_t fixed = pool_fixed_bytes(g);
    core::KvFloorShape s;
    s.plan.slots = std::max(sessions, 1);
    s.plan.context = context;
    s.plan.conv = [=](int64_t p) { return core::kv_pages(fixed, gran) + core::kv_pages((uint64_t) std::min(p, context) * stride, gran); };
    return s;
}

void mlp_workspace(const Geometry& g, bool mlp_nvfp4, size_t& partial, size_t& tickets) {
    namespace wg = basalt::kernels::wgemm;
    partial = tickets = 0;
    if (!mlp_nvfp4) return;
    wg::Call gu;   // the gate and up products as one SwiGLU call, then the down product into the residual
    gu.fmt = wg::Format::Nvfp4;
    gu.K = g.n_embd;
    gu.m[0].rows = gu.m[1].rows = g.n_ff;
    gu.n = 2;
    gu.epi = wg::Epilogue::SwiGLU;
    wg::Call dn;
    dn.fmt = wg::Format::Nvfp4;
    dn.K = g.n_ff;
    dn.m[0].rows = g.n_embd;
    dn.epi = wg::Epilogue::Add;
    for (const wg::Call* c : {&gu, &dn}) {
        size_t p = 0, t = 0;
        wg::workspace_need(*c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    }
}

uint64_t rope_bytes(int64_t context) {
    return core::cuda_malloc_bytes((uint64_t) rope_lo_floats() * 4) + core::cuda_malloc_bytes((uint64_t) rope_hi_floats(context) * 4);
}

MiniCpmModel::MiniCpmModel() = default;

MiniCpmModel::~MiniCpmModel() {
    if (clear_stream_) cudaStreamDestroy(clear_stream_);
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* MiniCpmModel::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back(p);
    return p;
}

// A tensor of the table (check_tensors has seen its type and size) onto the card, its bytes queued.
void* MiniCpmModel::place(const std::string& name, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    void* p = t ? device_buf(t->bytes) : nullptr;
    if (!p) {
        err = t ? "out of device memory loading " + name : name + " is missing";
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return p;
}

bool MiniCpmModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err,
                       bool nvfp4) {
    m.w = static_cast<const uint8_t*>(place(name + ".weight", reads, file, err));
    if (!m.w) return false;
    m.rows = rows;
    m.K = K;
    m.fmt = nvfp4 ? basalt::kernels::wgemm::Format::Nvfp4 : basalt::kernels::wgemm::Format::F8;
    weight_bytes_ += pack_.find(name + ".weight")->bytes;
    m.scale = static_cast<const float*>(place(name + ".scale", reads, file, err));
    return m.scale != nullptr;
}

model::Result MiniCpmModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                 std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "minicpmo: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "minicpmo: " + err};
    if (err = check_tensors(pack_); !err.empty()) return {model::Status::Error, "minicpmo: " + path + ": " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    desc_.arch = "minicpmo";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.context_length = g.context_length;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "minicpmo: " + e}; };
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || want > g.context_length)
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);
    const int64_t E = g.n_embd, V = g.n_vocab, F = g.n_ff;
    const auto F32 = [&](const std::string& name) { return static_cast<float*>(place(name, reads, file, err)); };

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (or in VRAM when host pinning fails,
    // e.g. under WSL2's ~1 GiB pinned budget)
    {
        const TensorRef* t = pack_.find("token_embd.weight");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt minicpmo", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    // the head is the checkpoint's own (untied): output.weight, a scale per row
    if (!mat("output", V, E, reads, file, head_, err, false)) return fail(err);
    if (!(output_norm_ = F32("output_norm.weight"))) return fail(err);
    mlp_nvfp4_ = pack_.mlp_nvfp4();
    {   // the rotary tables, for the longest context the start takes
        std::vector<float> lo(rope_lo_floats()), hi(rope_hi_floats(want));
        rope_tables((double) g.rope_base, want, lo.data(), hi.data());
        float* dl = (float*) device_buf(lo.size() * 4);
        float* dh = (float*) device_buf(hi.size() * 4);
        if (!dl || !dh || core::device_copy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(dh, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory for the rotary tables");
        rope_ = {dl, dh};
    }

    layers_.assign((size_t) g.n_layers, LayerWeights{});
    q_norms_.assign((size_t) g.n_layers, nullptr);
    layer_bytes_.clear();
    const int64_t qd = g.q_dim(), kd = g.kv_dim();
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        const uint64_t before = weight_bytes_;
        if (!mat(b + "attn_q", qd, E, reads, file, w.q, err, false) || !mat(b + "attn_k", kd, E, reads, file, w.k, err, false) ||
            !mat(b + "attn_v", kd, E, reads, file, w.v, err, false) || !mat(b + "attn_output", E, qd, reads, file, w.o, err, false) ||
            !mat(b + "ffn_gate", F, E, reads, file, w.gate, err, mlp_nvfp4_) || !mat(b + "ffn_up", F, E, reads, file, w.up, err, mlp_nvfp4_) ||
            !mat(b + "ffn_down", E, F, reads, file, w.down, err, mlp_nvfp4_))
            return fail(err);
        layer_bytes_.push_back(weight_bytes_ - before);
        if (!(w.attn_norm = F32(b + "attn_norm.weight")) || !(q_norms_[(size_t) l] = F32(b + "attn_q_norm.weight")) ||
            !(w.k_norm = F32(b + "attn_k_norm.weight")) || !(w.ffn_norm = F32(b + "ffn_norm.weight")))
            return fail(err);
        w.q_norm = q_norms_[(size_t) l];
    }

    // [vision] the vision modules, on the CPU: no card memory to size around
    if (req.vision && !stage_vision(err)) return fail("vision: " + err);
    if (req.vision && !stage_audio(err)) return fail("audio: " + err);

    // the context: what the weights leave, less the card's spare
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMinicpmoReserve.mib, 0);
    program::log_vram_reserve("basalt minicpmo", reserve);
    const uint64_t spare = (uint64_t) reserve.mib * kMiB;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    // a session costs nothing idle: the pool holds one conversation of the whole context, and with --kv-pool full|N the
    // floor held beside it; the slots past the first are made in attach while the card has room
    pool_spare_ = spare;
    const uint64_t one_conv = shared_bytes(g, mlp_nvfp4_, (int) n_sess) + spare + kSessionOwn + (session_bytes(g, want) - kSessionFixed);
    // --kv-pool full|N: the floor's pages past the first conversation's, which `one_conv` counts; a floor past what the card
    // has left for it is refused with the count that fits (model::plan_kv_floor, as --gpu-plan lays it out)
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (req.kv_floor != 0 && gran == 0) return fail("--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management");
    kv_floor_ = req.kv_floor;
    floor_shape_ = kv_floor_shape(g, want, (int) n_sess, gran);
    if (one_conv > free_b)
        return {model::Status::Error, core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(one_conv >> 20) +
                                                            " MiB, " + std::to_string(free_b >> 20) + " MiB available; lower --max-context")};
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(req.kv_floor, {{floor_shape_, free_b - one_conv, UINT64_MAX, 0, floor_shape_.plan.conv(want)}}, laid);
        !e.empty())
        return {model::Status::Error, e};
    floor_extra_ = laid[0].extra;
    ctx_ = want;
    basalt::log::info("basalt minicpmo", "weights: projections and head %.2f GiB (%s), embedding %.2f GiB in %s; context %lld x %llu "
                      "sessions, fp16 KV",
                      (double) weight_bytes_ / (double) kGiB, mlp_nvfp4_ ? "FP8, the MLP NVFP4" : "FP8",
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_, (unsigned long long) n_sess);
    return {};
}

// The attention's scale, 1 / sqrt(head width), goes into the q norm's weights here, once: q is rms(q) times these weights,
// then rotated, and the score q . k is linear in q, so the kernels apply no scale of their own. The pack keeps the
// checkpoint's weights as they are.
bool MiniCpmModel::fold_scale(std::string& err) {
    std::vector<float> w((size_t) pack_.geo.head_dim);
    for (float* q : q_norms_) {
        if (core::device_copy(w.data(), q, w.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "reading a q norm back failed";
            return false;
        }
        fold_attn_scale(w.data());
        if (core::device_copy(q, w.data(), w.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "writing a q norm failed";
            return false;
        }
    }
    q_norms_.clear();   // folded: nothing folds them again
    return true;
}

model::Result MiniCpmModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    {
        std::string err;
        if (!fold_scale(err)) return {model::Status::Error, "minicpmo: " + err};
    }
    {
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_stream_, cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "minicpmo: cannot create a stream"};
    }
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        // a slot costs only its own small buffers idle: slots past the first are made while the pool keeps one conversation
        // of the whole context (running slots share it; a long conversation preempts the newest)
        if (i > 0 && pool_room() < floor_shape_.plan.conv(ctx_) + kSessionGraphs + kSessionOwn + floor_extra_) {
            basalt::log::info("basalt minicpmo", "%d slots of %d: the next would leave the KV pool short of one conversation of the "
                              "whole context", i, req.sessions);
            break;
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "minicpmo: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    {
        const uint64_t budget = pool_room();
        const core::KvFloorPlan one{1, ctx_, [&](int64_t p) { return floor_shape_.plan.conv(p) + kSessionGraphs; }};
        if (std::string e = core::kv_pool_context_refusal("", one, budget); !e.empty()) return {model::Status::Error, e};
        kv_pool_.pool.set_budget(budget);
        if (kv_floor_ != 0) {   // --kv-pool full|N: the floor's pages are held now
            std::string e;
            if (!core::hold_kv_floor(kv_pool_, kv_floor_, floor_shape_, budget, e, true) ||
                !core::check_kv_floors({{&kv_pool_, (uint64_t) floor_shape_.plan.slots * kSessionGraphs}}, e))
                return {model::Status::Error, e};
        }
        basalt::log::info("basalt minicpmo", "KV pool: %.2f GiB for the running slots' logits (%.0f MiB each at least) and cells, "
                          "%lld positions in all (%.1f KiB each)", (double) budget / (double) kGiB, (double) least_ / (double) kMiB,
                          (long long) (budget / std::max<uint64_t>(position_bytes(), 1)), (double) position_bytes() / 1024.0);
    }
    return {};
}

uint64_t MiniCpmModel::position_bytes() const { return (uint64_t) pack_.geo.n_layers * 2 * cell_bytes(pack_.geo); }

uint64_t MiniCpmModel::pool_room() const {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    return free_b > pool_spare_ ? free_b - pool_spare_ : 0;
}

}  // namespace basalt::models::minicpmo
