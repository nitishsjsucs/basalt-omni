// src/models/minicpmo/memory_plan.cpp - the dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor
// table, its context check against what they leave, and attach()'s check of the KV pool's budget, each through the
// function the start sizes it by.
#include "models/minicpmo/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"

#include <algorithm>

namespace basalt::models::minicpmo {

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (ask.cards.size() != 1) {
        p.reason = "minicpmo: the dry run covers one card";
        return;
    }
    struct Read {
        Pack pack;
        std::vector<const TensorRef*> tensors;   // what the start places
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) {
        r.ok = open_pack(req.paths.front(), r.pack, r.err) && (r.err = check_tensors(r.pack, &r.tensors)).empty();
    });
    if (!read.ok) {
        p.reason = "minicpmo: " + read.err;
        return;
    }
    const Pack& pack = read.pack;
    const Geometry& g = pack.geo;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const bool mlp_nvfp4 = pack.mlp_nvfp4();
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    // every tensor the start reads (check_tensors) goes to the card one allocation each, the embedding to mapped host
    // memory; then the rotary tables
    for (const TensorRef* t : read.tensors) {
        if (t->name == "token_embd.weight") p.host.pinned += t->bytes;
        else c.weights += core::cuda_malloc_bytes(t->bytes);
    }
    c.weights += rope_bytes(want);
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMinicpmoReserve.mib, 0);
    c.reserve = (uint64_t) reserve.mib << 20;
    const int n_sess = std::max(req.sessions, 1);
    const uint64_t shared = shared_bytes(g, mlp_nvfp4, n_sess);
    const uint64_t conv = kSessionOwn + (session_bytes(g, want) - kSessionFixed);
    uint64_t need = shared + c.reserve + conv;
    c.workspace = shared;
    c.kv_full = conv;
    c.kv_per_token = (uint64_t) g.n_layers * 2 * (uint64_t) g.kv_dim() * 2;
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    const core::KvFloorShape shape = kv_floor_shape(g, want, n_sess, core::vmm::supported() ? core::vmm::granularity() : 0);
    if (want < 1024 || want > g.context_length) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "minicpmo: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB, " +
                std::to_string(free_b >> 20) + " MiB available; lower --max-context";
    } else {
        // the start's KV floor (--kv-pool full|N): what it holds and its refusal, the start's own call
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)}}, laid);
        need += laid[0].extra;
        c.kv = laid[0].bytes;
        c.kv_full = std::max(c.kv_full, c.kv);
    }
    // the attach-time check (MiniCpmModel::attach): the sessions placed, the pool's budget is what the card has left above
    // the spare; one conversation of the whole context beside its graphs, then the floor beside every running slot's graphs
    if (p.why.empty()) {
        const uint64_t placed = attach_bytes(g, mlp_nvfp4, n_sess) + c.reserve;
        const uint64_t budget = free_b > placed ? free_b - placed : 0;
        const core::KvFloorPlan one{1, want, [&](int64_t q) { return shape.plan.conv(q) + kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, budget);
        if (p.why.empty() && req.kv_floor != 0) {
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{shape, budget, budget, (uint64_t) shape.plan.slots * kSessionGraphs, 0}}, laid);
        }
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
}

}  // namespace basalt::models::minicpmo
