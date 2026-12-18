// src/models/minicpmo/pack.cpp - reads the MiniCPM-o pack's meta section.
#include "models/minicpmo/pack.hpp"

#include "basalt/kernels/nvfp4_planes.hpp"

namespace basalt::models::minicpmo {

using core::Json;

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "minicpmo") {
        err = path + ": not a minicpmo pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto num = [&](const std::string& s) {
        const Json* j = kv->get("minicpmo." + s);
        if ((!j || !j->is_number()) && missing.empty()) missing = "minicpmo." + s;
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.head_dim = (int) num("attention.key_length");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.rope_base = (float) num("rope.freq_base");
    g.context_length = (int64_t) num("context_length");
    g.image_token = (int) num("image_token_id");
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    const auto token = [&](const char* key) {   // an id of the vocabulary, or -1
        const Json* j = kv->get(std::string("minicpmo.vision.") + key);
        return j && j->is_number() && j->num() >= 0 && j->num() < g.n_vocab ? (int) j->num() : -1;
    };
    g.image_open = token("image_start_token_id"), g.image_close = token("image_end_token_id");
    g.slice_open = token("slice_start_token_id"), g.slice_close = token("slice_end_token_id");
    g.newline = token("newline_token_id");
    const auto duplex = [&](const char* key) {
        const Json* j = kv->get(std::string("minicpmo.duplex.") + key);
        return j && j->is_number() && j->num() >= 0 && j->num() < g.n_vocab ? (int) j->num() : -1;
    };
    DuplexIds& d = p.duplex;
    d.unit_open = duplex("unit_start_token_id"), d.unit_close = duplex("unit_end_token_id");
    d.listen = duplex("listen_token_id"), d.speak = duplex("speak_token_id");
    d.chunk_eos = duplex("chunk_eos_token_id"), d.turn_eos = duplex("turn_eos_token_id");
    d.chunk_tts_eos = duplex("chunk_tts_eos_token_id"), d.tts_bos = duplex("tts_bos_token_id");
    if (const Json* j = kv->get("minicpmo.duplex.forbidden_tokens"); !j || !j->is_string() || !parse_token_ranges(j->s, g.n_vocab, p.duplex_forbidden))
        d = DuplexIds{};   // a pack without the list runs no duplex session: its sampler would not be the checkpoint's
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    // the widths the products and the embedding gather take: multiples of 256
    if (g.n_layers <= 0 || g.n_vocab <= 0 || g.n_embd <= 0 || g.n_embd % 256 || g.n_ff <= 0 || g.n_ff % 256 ||
        g.context_length <= 0 || !(g.rms_eps > 0.f) || !(g.rope_base > 1.f) || g.image_token < 0 || g.image_token >= g.n_vocab) {
        err = path + ": meta.gguf_kv's minicpmo geometry is incomplete";
        return false;
    }
    if (g.head_dim != kHeadDim || !shape_runs(g.shape())) {
        err = path + ": a MiniCPM-o attention layout this engine does not run (heads of " + std::to_string(kHeadDim) +
              ", at most " + std::to_string(kMaxHeads) + " query heads, a power of two up to " + std::to_string(kMaxGroup) +
              " per key head)";
        return false;
    }

    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        const Json* off = t.get("offset");
        if (!sec || !off) {
            err = path + ": tensor " + name + (sec ? " has no offset" : " names a missing section " + section);
            return false;
        }
        r.offset = sec->offset + off->u64();
        if (r.offset + r.bytes > sec->offset + sec->bytes) {
            err = path + ": tensor " + name + " runs past its section " + section;
            return false;
        }
        p.tensors.emplace(name, std::move(r));
    }
    return true;
}

std::string check_tensors(const Pack& p, std::vector<const TensorRef*>* read) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const Geometry& g = p.geo;
    const uint64_t E = (uint64_t) g.n_embd, V = (uint64_t) g.n_vocab, F = (uint64_t) g.n_ff, qd = (uint64_t) g.q_dim(), kd = (uint64_t) g.kv_dim();
    std::string err;
    // a tensor of `type` and `bytes` whose shape (innermost first) is [d0] or [d0][d1]
    const auto is = [&](const std::string& name, int type, uint64_t bytes, uint64_t d0, uint64_t d1, const std::string& what) {
        if (!err.empty()) return;
        const TensorRef* t = p.find(name);
        if (!t) {
            err = name + " is missing";
        } else if (t->type != type || t->bytes != bytes || t->shape.size() != (d1 ? 2u : 1u) || t->shape[0] != d0 || (d1 && t->shape[1] != d1)) {
            err = name + " is not " + what;
        } else if (read) {
            read->push_back(t);
        }
    };
    const auto f32 = [&](const std::string& name, uint64_t n) { is(name, kTypeF32, n * 4, n, 0, "F32 [" + std::to_string(n) + "]"); };
    // a projection [rows][K] and its scale: one for the matrix, or one a row
    const auto matrix = [&](const std::string& name, uint64_t rows, uint64_t K, bool nvfp4, bool per_row) {
        const std::string dims = " [" + std::to_string(rows) + "][" + std::to_string(K) + "]";
        if (nvfp4 && err.empty() && !nvfp4p::fits((int64_t) rows, (int64_t) K)) err = name + ".weight" + dims + " does not fit NVFP4 planes";
        if (nvfp4) is(name + ".weight", kTypeNvfp4Planes, nvfp4p::bytes((int64_t) rows, (int64_t) K), K, rows, "NVFP4_PLANES" + dims);
        else is(name + ".weight", kTypeF8, rows * K, K, rows, "F8_E4M3" + dims);
        f32(name + ".scale", per_row ? rows : 1);
    };
    is("token_embd.weight", kTypeBF16, V * E * 2, E, V, "BF16 [" + std::to_string(V) + "][" + std::to_string(E) + "]");
    matrix("output", V, E, false, true);
    f32("output_norm.weight", E);
    const bool nvfp4 = p.mlp_nvfp4();
    for (int l = 0; l < g.n_layers && err.empty(); ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        f32(b + "attn_norm.weight", E);
        f32(b + "ffn_norm.weight", E);
        f32(b + "attn_q_norm.weight", (uint64_t) g.head_dim);
        f32(b + "attn_k_norm.weight", (uint64_t) g.head_dim);
        matrix(b + "attn_q", qd, E, false, false);
        matrix(b + "attn_k", kd, E, false, false);
        matrix(b + "attn_v", kd, E, false, false);
        matrix(b + "attn_output", E, qd, false, false);
        matrix(b + "ffn_gate", F, E, nvfp4, false);
        matrix(b + "ffn_up", F, E, nvfp4, false);
        matrix(b + "ffn_down", E, F, nvfp4, false);
    }
    return err;
}

}  // namespace basalt::models::minicpmo
