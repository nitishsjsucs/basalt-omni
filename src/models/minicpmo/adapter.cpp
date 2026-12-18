// MiniCPM-o 4.5 adapter: registers the architecture, validates and describes the file from its `minicpmo.*` metadata, and
// loads the pack's language model (a Qwen3 decoder) into a MiniCpmModel. The pack's other modules are not the engine's.
#include "models/minicpmo/adapter.hpp"

#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/minicpmo/meta.hpp"
#include "models/minicpmo/model.hpp"

namespace basalt::models::minicpmo {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<MiniCpmModel>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { minicpmo::plan_memory(ask, out); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "minicpmo"}; }
    // The checkpoint's template states a call as one JSON object in its own block (the Qwen3 form, not the
    // <function=...> form of the Qwen3.5 family): <tool_call>\n{"name": "NAME", "arguments": {...}}\n</tool_call>, the
    // arguments in the order the caller gave them.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_call>\n";
        f.call_close = "\n</tool_call>";
        f.fn_open = "{\"name\": \"";
        f.fn_mid = "\", \"arguments\": ";
        f.fn_close = "}";
        f.json_args = true;
        f.trigger = "<tool_call>";
        return f;
    }
    // A reply's thinking is a <think> ... </think> block before the answer. The template's generation prompt opens none
    // (it ends at the assistant header, or with an empty block when thinking is off): the model writes <think> itself.
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.reply_opens_think = true;
        return f;
    }
    // the classic split of the Qwen2 and Qwen3 vocabularies; the checkpoint's tokenizer.json does not ignore merges
    PreTokenizer pretokenizer() const override { return {"qwen2", program::tokenizer::pretok_qwen2}; }
    // one card holds every weight
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    // the slots back their caches from the KV pool and pack into batch windows of kBatchRows rows
    int max_slots() const override { return kMaxSlots; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }

    // <|im_end|> ends a reply (<|endoftext|> the text), <|im_start|> opens a turn, assistant the model's own; runs of <unk>
    // hold the rows an encoder outside the engine made (the checkpoint's placeholder for every such row). No video pad.
    model::TokenNames token_names() const override {
        return {{"<|im_end|>", "<|endoftext|>"}, "<|im_start|>", "<unk>", "", "assistant", "system"};
    }

private:
    static constexpr int kMaxSlots = 64;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::minicpmo
