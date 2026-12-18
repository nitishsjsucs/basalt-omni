// tests/models/minicpmo/adapter_test.cpp - what the minicpmo adapter answers, through the engine's own paths (CPU only).
//
// The answers a model gives about text are read by the start rather than by the load, so a wrong one changes behaviour
// silently: the pre-tokenizer decides how a prompt is split, the token names become the defaults of --eos-ids,
// --turn-token and --image-pad-id, the tool form is the grammar that holds a call at inference and the reply form says
// where the guard lets the model think. The registry's line is read from a pack's metadata the same way.
#include "tiny_pack.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/grammar/grammar.hpp"
#include "basalt/program/grammar/schema.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/model_registry.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/minicpmo/adapter.hpp"
#include "models/minicpmo/meta.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what);
    ++g_failures;
}

// The grammar of two tools under the adapter's form: a call as the checkpoint's template writes it passes, one in
// another model's form or with a marker missing does not.
void test_tool_grammar(const model::ModelAdapter& a) {
    namespace gr = program::grammar;
    const gr::ToolForm saved = gr::tool_form();
    gr::set_tool_form(a.tool_form());
    const char* tools =
        R"([{"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"},)"
        R"("num_results":{"type":"integer"}},"required":["query"]}}},{"name":"now","parameters":{"type":"object","properties":{}}}])";
    std::string err;
    const auto g = gr::Grammar::parse(gr::tool_call_gbnf(tools, gr::ToolGrammarOptions{}, err), err);
    check((bool) g, "the tool grammar builds from tool_form()");
    const auto takes = [&](const char* text) {
        if (!g) return false;
        gr::GrammarState s(g);
        return s.accept(text) && s.accepting();
    };
    // the template: '<tool_call>\n{"name": "' NAME '", "arguments": ' ARGUMENTS '}\n</tool_call>', the arguments as tojson writes them
    check(takes("<tool_call>\n{\"name\": \"search\", \"arguments\": {\"query\": \"x\", \"num_results\": 3}}\n</tool_call>"),
          "a call as the template writes it passes");
    check(takes("<tool_call>\n{\"name\": \"search\", \"arguments\": {\"num_results\": 3, \"query\": \"x\"}}\n</tool_call>"),
          "its arguments in another order pass (the template does not sort them)");
    check(takes("<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>"), "a call without arguments passes");
    check(!takes("<tool_call>\n{\"name\": \"search\", \"arguments\": {\"num_results\": 3}}\n</tool_call>"), "a call without its required argument is refused");
    check(!takes("<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"query\": \"x\"}}\n</tool_call>"), "a tool that was not offered is refused");
    check(!takes("<tool_call>\n<function=search>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>"),
          "the Qwen3.5 family's <function=...> form is not this model's");
    check(!takes("<tool_call>\n{\"name\": \"search\", \"arguments\": {\"query\": \"x\"}}"), "a call left open is not complete");
    gr::set_tool_form(saved);
}

}  // namespace

int main() {
    std::unique_ptr<model::ModelAdapter> made = models::minicpmo::make_adapter();
    check(made != nullptr, "make_adapter() returns an adapter");
    if (!made) return 1;
    check(std::strcmp(made->arch(), "minicpmo") == 0 && std::strcmp(models::minicpmo::kArch, "minicpmo") == 0, "the architecture id");
    model::register_adapter(std::move(made));
    const model::ModelAdapter* found = model::find_adapter("minicpmo");
    check(found != nullptr, "the registry finds it by its id");
    if (!found) return 1;
    const model::ModelAdapter& a = *found;

    // text: the classic Qwen split under the name the pack's tokenizer.json carries, merges applied
    const model::ModelAdapter::PreTokenizer pre = a.pretokenizer();
    check(std::strcmp(pre.name, "qwen2") == 0 && pre.split == &program::tokenizer::pretok_qwen2, "the pre-tokenizer is the qwen2 split");
    check(!pre.ignore_merges && !pre.sentencepiece && a.pretokenizers().size() == 1, "merges apply; one pre-tokenizer");
    const model::TokenNames n = a.token_names();
    check(n.eos.size() == 2 && n.eos[0] == "<|im_end|>" && n.eos[1] == "<|endoftext|>", "the end tokens");
    check(n.turn == "<|im_start|>" && n.reply_role == "assistant" && n.system_role == "system", "the turn token and its roles");
    check(n.image_pad == "<unk>" && n.video_pad.empty(), "embedding rows stand at <unk>; no video pad");
    check(a.tokenizer_spec().vocab_key == "tokenizer.ggml.tokens", "the vocabulary's key");

    // the forms
    const program::grammar::ToolForm tf = a.tool_form();
    check(tf.call_open == "<tool_call>\n" && tf.call_close == "\n</tool_call>" && tf.fn_open == "{\"name\": \"" &&
              tf.fn_mid == "\", \"arguments\": " && tf.fn_close == "}" && tf.json_args && !tf.sorted_args && !tf.calls_share_block &&
              tf.trigger == "<tool_call>",
          "the tool form is the template's JSON call");
    const program::grammar::ReplyForm rf = a.reply_form();
    check(rf.think_open == "<think>" && rf.think_close == "</think>" && rf.header.empty() && rf.answer_open.empty() && rf.reply_opens_think,
          "thinking is a <think> block the model opens itself");
    test_tool_grammar(a);

    // serving: one card, slots on the KV pool, no drafter, fp16 caches only (no --kv, no --spec)
    const program::GpuModes m = a.gpu_modes();
    check(m.peer == 0 && m.split == 0 && m.tensor == 0, "one card");
    const auto o = a.make_options();
    check(a.max_slots() == 64 && a.pooled_slots(*o) && a.planned_spec(*o) == 0, "64 pooled slots, plain decode");
    check(a.kv_formats().empty() && model::kv_formats_json(a.kv_formats()).empty(), "no --kv");
    check(model::find_flag("--kv", "minicpmo") == nullptr && model::find_flag("--spec", "minicpmo") == nullptr &&
              model::find_flag("--max-running", "minicpmo") != nullptr,
          "the flag table: no --kv or --spec, --max-running as every pooled model");
    check(!a.finish_flags(*o), "no flag conflicts");

    // the registry's line, read from a pack's metadata: the release's shape and its quant
    models::register_model_table();
    {
        minicpmo_tiny::Geo g;
        g.n_layers = 1;
        minicpmo_tiny::Pack p = minicpmo_tiny::make_pack(g);
        p.kv["minicpmo.block_count"] = "36";
        p.kv["minicpmo.embedding_length"] = "4096";
        const minicpmo_tiny::TempFile f("minicpmo_adapter_test.basalt");
        core::ModelFile mf;
        std::string err;
        check(p.write(f.path) && mf.open(f.path, err) && mf.load_meta(err), "a pack with the release's shape is written");
        const program::PackIdentity id = program::identify_pack(mf);
        check(id.known && id.model == "MiniCPM-o-4.5" && id.quant == "FP8" && id.community_kv.empty(), "the registry names it MiniCPM-o-4.5, FP8");
        check(mf.register_gguf_view(err) && a.validate(GgufFile(f.path)).empty() && a.describe(GgufFile(f.path)).n_layers == 36,
              "the adapter validates and describes the same file");
        std::string why;
        const model::ModelAdapter* by_file = model::adapter_for(GgufFile(f.path), why);
        check(by_file == &a, "the file's architecture leads to this adapter");
    }
    {
        minicpmo_tiny::Geo g;
        g.n_layers = 1;
        const minicpmo_tiny::Pack p = minicpmo_tiny::make_pack(g);
        const minicpmo_tiny::TempFile f("minicpmo_adapter_test_tiny.basalt");
        core::ModelFile mf;
        std::string err;
        check(p.write(f.path) && mf.open(f.path, err) && mf.load_meta(err) && !program::identify_pack(mf).known, "another shape is Unknown");
    }

    if (g_failures) {
        std::printf("ADAPTER: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ADAPTER: ok\n");
    return 0;
}
