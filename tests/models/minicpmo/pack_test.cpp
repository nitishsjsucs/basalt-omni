// tests/models/minicpmo/pack_test.cpp - the MiniCPM-o pack reader against tiny packs made here (CPU only): the geometry
// and the tensor table a good pack gives, the refusals of a pack that is not one, lacks a key or has a layout the
// engine does not run, what the adapter's metadata checks say of the same file, and the sizes the start and its dry
// run share.
#include "tiny_pack.hpp"

#include "basalt/core/kv_floor.hpp"
#include "basalt/core/model_file.hpp"
#include "models/minicpmo/meta.hpp"
#include "models/minicpmo/model.hpp"
#include "models/minicpmo/pack.hpp"
#include "models/minicpmo/prompt.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::minicpmo;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++g_failures;
}

// `pack` written and opened: the refusal holds `needle`.
void refused(const minicpmo_tiny::Pack& pack, const char* needle, const char* what) {
    const minicpmo_tiny::TempFile f("minicpmo_pack_test_refused.basalt");
    Pack p;
    std::string err;
    const bool wrote = pack.write(f.path), ok = wrote && open_pack(f.path, p, err);
    if (!wrote || ok || err.find(needle) == std::string::npos) {
        std::printf("FAIL: %s (wrote %d, opened %d, error '%s', expected '%s')\n", what, (int) wrote, (int) ok, err.c_str(), needle);
        ++g_failures;
    }
}

// `pack` opens, and its tensor table is refused with exactly `want`.
void table_refused(const minicpmo_tiny::Pack& pack, const char* want, const char* what) {
    const minicpmo_tiny::TempFile f("minicpmo_pack_test_table.basalt");
    Pack p;
    std::string err;
    const bool opened = pack.write(f.path) && open_pack(f.path, p, err);
    const std::string got = opened ? check_tensors(p) : err;
    if (!opened || got != want) {
        std::printf("FAIL: %s (opened %d, '%s', expected '%s')\n", what, (int) opened, got.c_str(), want);
        ++g_failures;
    }
}

}  // namespace

int main() {
    const minicpmo_tiny::Geo geo;
    const minicpmo_tiny::Pack good = minicpmo_tiny::make_pack(geo);
    const minicpmo_tiny::TempFile file("minicpmo_pack_test.basalt");
    check(good.write(file.path), "the tiny pack is written");
    {
        Pack p;
        std::string err;
        const bool ok = open_pack(file.path, p, err);
        check(ok, "a good pack opens: " + err);
        if (!ok) return 1;
        const Geometry& g = p.geo;
        check(g.n_layers == 2 && g.n_embd == 256 && g.n_ff == 512 && g.n_vocab == 4100, "layers, widths and the vocabulary");
        check(g.n_head == 4 && g.n_kv == 2 && g.head_dim == 128 && g.q_dim() == 512 && g.kv_dim() == 256, "the attention's heads");
        check(g.rms_eps == 1e-6f && g.rope_base == 1e6f && g.context_length == 4096 && g.image_token == 7, "eps, rotary base, context, placeholder");
        check(p.tensors.size() == good.tensors.size() && p.tensors.size() == (size_t) (4 + 2 * 18), "every tensor is in the table");
        check(p.duplex.all() && p.duplex.unit_open == 20 && p.duplex.unit_close == 21 && p.duplex.listen == 22 && p.duplex.speak == 23 &&
                  p.duplex.chunk_eos == 24 && p.duplex.turn_eos == 25 && p.duplex.chunk_tts_eos == 26 && p.duplex.tts_bos == 27 &&
                  p.duplex_forbidden == std::vector<int>{30, 31, 32, 33, 40},
              "the duplex session's tokens and the ids it never draws");
        const TensorRef* q = p.find("blk.1.attn_q.weight");
        const basalt::core::ModelFile::Section* sec = p.file.find("gguf");
        check(q && sec && q->type == kTypeF8 && q->bytes == 512u * 256 && q->shape.size() == 2 && q->shape[0] == 256 && q->shape[1] == 512,
              "a projection's type, bytes and shape (innermost first)");
        check(q && sec && q->offset >= sec->offset && (q->offset - sec->offset) % 4096 == 0 && q->offset + q->bytes <= sec->offset + sec->bytes,
              "its offset is the file's, inside the section");
        const TensorRef* e = p.find("token_embd.weight");
        check(e && e->type == kTypeBF16 && e->bytes == 4100u * 256 * 2, "the BF16 embedding");
        const TensorRef* hs = p.find("output.scale");
        check(hs && hs->type == kTypeF32 && hs->bytes == 4100u * 4, "the head's scale per row");
        check(p.find("blk.0.attn_q_norm.weight") && p.find("blk.0.attn_q_norm.weight")->bytes == 128 * 4, "the q norm over a head");
        check(!p.mlp_nvfp4() && p.find("blk.0.post_attention_norm.weight") == nullptr, "an FP8 MLP, no post-sublayer norm");
        std::vector<const TensorRef*> read;
        check(check_tensors(p, &read).empty() && read.size() == p.tensors.size(), "the table holds what the loader reads, and nothing else");

        // the adapter's checks of the same file's metadata
        check(p.file.register_gguf_view(err), "the pack serves its metadata: " + err);
        const basalt::GgufFile gguf(file.path);
        check(validate_meta(gguf).empty(), "validate accepts it: " + validate_meta(gguf));
        const basalt::model::ModelDesc d = describe_meta(gguf);
        check(d.arch == "minicpmo" && d.n_layers == 2 && d.n_embd == 256 && d.n_vocab == 4100 && d.context_length == 4096 && d.n_expert == 0,
              "describe reads the geometry");
    }
    {   // an NVFP4 MLP is read from the tensors' type
        minicpmo_tiny::Geo n = geo;
        n.mlp_nvfp4 = true;
        const minicpmo_tiny::Pack pack = minicpmo_tiny::make_pack(n);
        const minicpmo_tiny::TempFile f("minicpmo_pack_test_nvfp4.basalt");
        Pack p;
        std::string err;
        check(pack.write(f.path) && open_pack(f.path, p, err), "an NVFP4 pack opens: " + err);
        const TensorRef* d = p.find("blk.0.ffn_down.weight");
        check(p.mlp_nvfp4() && d && d->type == kTypeNvfp4Planes && d->bytes == 256u * 512 / 64 * 36, "its MLP is NVFP4 planes");
        check(check_tensors(p).empty(), "and its table is what the loader reads: " + check_tensors(p));
        // the MLP is one format: a pack whose first down projection is NVFP4 and another matrix FP8 is refused
        minicpmo_tiny::Pack mixed = pack;
        minicpmo_tiny::Pack fp8 = minicpmo_tiny::make_pack(geo);
        *mixed.find("blk.1.ffn_up.weight") = *fp8.find("blk.1.ffn_up.weight");
        table_refused(mixed, "blk.1.ffn_up.weight is not NVFP4_PLANES [512][256]", "an MLP of two formats");
    }

    // ---- a table that is not what the loader reads
    {
        minicpmo_tiny::Pack p = good;
        p.erase("blk.1.attn_k_norm.weight");
        table_refused(p, "blk.1.attn_k_norm.weight is missing", "a layer without its k norm");
        p = good;
        p.erase("output.weight");   // a converter that left the head to the embedding: the model's head is its own
        table_refused(p, "output.weight is missing", "a pack without the head's own rows");
        p = good;
        p.find("output.scale")->bytes.resize(4);
        p.find("output.scale")->shape = {1};
        table_refused(p, "output.scale is not F32 [4100]", "a head with one scale, not one a row");
        p = good;
        p.find("blk.0.attn_v.weight")->type = 45;
        table_refused(p, "blk.0.attn_v.weight is not F8_E4M3 [256][256]", "an attention projection that is not FP8");
        p = good;
        p.find("blk.0.attn_q.weight")->shape = {512, 256};
        table_refused(p, "blk.0.attn_q.weight is not F8_E4M3 [512][256]", "a projection stored the other way round");
        p = good;
        p.find("blk.0.attn_q_norm.weight")->bytes.resize(256 * 4);
        p.find("blk.0.attn_q_norm.weight")->shape = {256};
        table_refused(p, "blk.0.attn_q_norm.weight is not F32 [128]", "a q norm that is not over one head");
        p = good;
        p.find("token_embd.weight")->type = 0;
        table_refused(p, "token_embd.weight is not BF16 [4100][256]", "an embedding that is not BF16");
        p = good;
        p.find("blk.1.ffn_down.weight")->bytes.resize(100);
        table_refused(p, "blk.1.ffn_down.weight is not F8_E4M3 [256][512]", "a projection of another size");
    }

    // ---- refusals
    {
        minicpmo_tiny::Pack p = good;
        p.arch = "gemma4";
        refused(p, "not a minicpmo pack", "another architecture's pack");
    }
    for (const char* key : {"minicpmo.block_count", "minicpmo.attention.key_length", "minicpmo.rope.freq_base",
                            "minicpmo.attention.layer_norm_rms_epsilon", "minicpmo.context_length", "minicpmo.image_token_id"}) {
        minicpmo_tiny::Pack p = good;
        p.kv.erase(key);
        refused(p, (std::string("meta.gguf_kv lacks ") + key).c_str(), key);
    }
    {
        minicpmo_tiny::Pack p = good;
        p.kv["minicpmo.attention.key_length"] = "256";
        refused(p, "attention layout this engine does not run (heads of 128", "another head width");
        p = good;
        p.kv["minicpmo.attention.head_count"] = "6";   // three query heads to a key head
        refused(p, "attention layout this engine does not run", "a group that is not a power of two");
        p = good;
        p.kv["minicpmo.attention.head_count"] = "64";
        refused(p, "at most 32 query heads", "more query heads than the kernels take");
        p = good;
        p.kv["minicpmo.attention.head_count_kv"] = "0";
        refused(p, "attention layout this engine does not run", "no key heads");
    }
    {
        minicpmo_tiny::Pack p = good;
        p.kv["minicpmo.embedding_length"] = "200";
        refused(p, "geometry is incomplete", "a width the products do not take");
        p = good;
        p.kv["minicpmo.feed_forward_length"] = "384";
        refused(p, "geometry is incomplete", "an MLP width the products do not take");
        p = good;
        p.kv["minicpmo.image_token_id"] = "4100";
        refused(p, "geometry is incomplete", "a placeholder outside the vocabulary");
        p = good;
        p.kv.erase("tokenizer.ggml.tokens");
        refused(p, "geometry is incomplete", "no vocabulary");
        for (const char* forbidden : {"", "\"30-33 4100\"", "\"33-30\""}) {   // a pack that opens, and runs no duplex session
            p = good;
            if (*forbidden) p.kv["minicpmo.duplex.forbidden_tokens"] = forbidden;
            else p.kv.erase("minicpmo.duplex.forbidden_tokens");
            const minicpmo_tiny::TempFile f("minicpmo_pack_test_noduplex.basalt");
            Pack q;
            std::string e;
            check(p.write(f.path) && open_pack(f.path, q, e) && !q.duplex.all(), "without its list of forbidden tokens a pack names no duplex session");
        }
    }
    {   // a file whose metadata the adapter refuses
        minicpmo_tiny::Pack p = good;
        p.kv["general.architecture"] = "\"qwen35\"";
        const minicpmo_tiny::TempFile f("minicpmo_pack_test_arch.basalt");
        basalt::core::ModelFile mf;
        std::string err;
        check(p.write(f.path) && mf.open(f.path, err) && mf.load_meta(err) && mf.register_gguf_view(err), "a pack of another architecture is written");
        check(validate_meta(basalt::GgufFile(f.path)) == "architecture is 'qwen35', this adapter requires 'minicpmo'", "validate names both architectures");
    }
    {
        minicpmo_tiny::Pack p = good;
        p.kv["minicpmo.attention.head_count_kv"] = "0";
        const minicpmo_tiny::TempFile f("minicpmo_pack_test_zero.basalt");
        basalt::core::ModelFile mf;
        std::string err;
        check(p.write(f.path) && mf.open(f.path, err) && mf.load_meta(err) && mf.register_gguf_view(err), "a pack with a zero key is written");
        check(validate_meta(basalt::GgufFile(f.path)) == "missing or zero minicpmo.attention.head_count_kv", "validate names the zero key");
    }

    // ---- the sizes the start and its dry run share, at the checkpoint's geometry
    {
        Geometry g;
        g.n_layers = 36, g.n_embd = 4096, g.n_vocab = 151748, g.n_ff = 12288, g.n_head = 32, g.n_kv = 8, g.head_dim = 128;
        g.context_length = 40960;
        const uint64_t cell = 8 * 128 * 2, position = 36 * 2 * cell;   // fp16: 2,048 bytes a layer's K or V, 144 KiB a position
        check(pool_cells(g) == std::vector<uint64_t>(72, cell), "a position's cells: K and V of every layer");
        check(pool_fixed_bytes(g) == 16ull * 151748 * 4 + 1024, "a session's fixed region: a window's logits");
        check(session_bytes(g, 8192) == position * 8192 + kSessionFixed + 16ull * 151748 * 4, "a session's bytes at a context");
        const uint64_t gran = 2ull << 20;
        const basalt::core::KvFloorShape s = kv_floor_shape(g, 8192, 4, gran);
        check(s.plan.slots == 4 && s.plan.context == 8192 && s.after == 0, "the floor's slots and context");
        check(s.plan.conv(8192) == basalt::core::kv_pages(pool_fixed_bytes(g), gran) + basalt::core::kv_pages(8192 * position, gran) &&
                  s.plan.conv(100000) == s.plan.conv(8192) && s.plan.conv(1) == basalt::core::kv_pages(pool_fixed_bytes(g), gran) + gran,
              "a conversation's pages: its logits and its cells, whole granules, no further than the context");
        // FP8 MLP: the sizing asks the card nothing
        const uint64_t one = attach_bytes(g, false, 1), four = attach_bytes(g, false, 4);
        check(one > PromptPath::bytes(g, false) && four > one + 3 * 64ull * 151748 * 4 / 4, "the slots' buffers: the prompt path, then the batch windows'");
        check(shared_bytes(g, false, 1) > PromptPath::bytes(g, false) + (256ull << 20) && shared_bytes(g, false, 4) > shared_bytes(g, false, 1),
              "what the sessions share covers the prompt path and grows with batch windows");
        check(shared_bytes(g, false, 4) - (256ull << 20) <= four, "the dry run's attach check counts what the context check counted, and each slot's own");
        check(PromptPath::bytes(g, true) < PromptPath::bytes(g, false), "an NVFP4 MLP's chunk keeps H as BF16");
        size_t partial = 1, tickets = 1;
        mlp_workspace(g, false, partial, tickets);
        check(partial == 0 && tickets == 0, "FP8 products take no workspace");
        check(rope_bytes(8192) >= (256 + 32) * 128 * 4, "the rotary tables' bytes");
    }

    if (g_failures) {
        std::printf("PACK: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("PACK: ok\n");
    return 0;
}
