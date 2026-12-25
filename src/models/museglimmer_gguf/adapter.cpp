// src/models/museglimmer_gguf/adapter.cpp - the Ada-only adapter for GGUF-quantized Muse Glimmer packs
// (general.architecture "muse-glimmer"). Kept in its own model directory so upstream Basalt changes stay separate.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"
#include "models/museglimmer_gguf/model.hpp"
#include "pretok_cased.hpp"

namespace basalt::models::museglimmer_gguf {
namespace {

void pretok_muse_glimmer(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

const MetaValue* key(const GgufFile& g, const char* suffix) {
    return g.get(std::string("muse-glimmer.") + suffix);
}

uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = key(g, suffix);
    return v ? v->u : 0;
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "museglimmer_gguf"; }
    std::string validate(const GgufFile& g) const override {
        const MetaValue* a = g.get("general.architecture");
        if (!a || a->s != "muse-glimmer") return "architecture is not 'muse-glimmer'";
        for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                              "attention.head_count_kv", "attention.key_length", "attention.sliding_window",
                              "attention.sliding_window_pattern", "attention.layer_norm_rms_epsilon", "rope.freq_base",
                              "logit_scale", "final_logit_softcapping", "context_length"})
            if (!key(g, k)) return std::string("missing muse-glimmer.") + k;
        if (!g.get("tokenizer.ggml.tokens")) return "missing tokenizer.ggml.tokens";
        return {};
    }
    model::ModelDesc describe(const GgufFile& g) const override {
        model::ModelDesc d;
        d.arch = "museglimmer_gguf";   // the Basalt model id (the server dialect is looked up from the file's architecture)
        d.n_layers = (int64_t) key_u(g, "block_count");
        d.n_embd = (int64_t) key_u(g, "embedding_length");
        d.context_length = (int64_t) key_u(g, "context_length");
        if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
        return d;
    }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<MuseGgufModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "museglimmer"}; }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>\n";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = "\">";
        f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.trigger = "<atem:function_calls>";
        f.call_join = "<|eom|><|start|>assistant to=";
        f.call_join_end = "<|message|>";
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"llama4", pretok_muse_glimmer, true}; }
    std::vector<PreTokenizer> pretokenizers() const override {
        return {{"llama4", pretok_muse_glimmer, true}, {"museglimmer", pretok_muse_glimmer, true}};
    }
    program::GpuModes gpu_modes() const override { return {}; }
    int max_slots() const override { return 1; }
    bool pooled_slots(const program::CommonOptions&) const override { return false; }
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}, {"int8"}, {"nvfp4"}}; }
    int planned_spec(const program::CommonOptions&) const override { return 0; }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt muse-glimmer")) return code;
        if (o.spec_given && (o.spec < 0 || o.spec > 16)) {
            basalt::log::error("basalt muse-glimmer", "--spec %d: 0 (off) to 16", o.spec);
            return 2;
        }
        if (o.spec_given && o.spec >= 2) {
            basalt::log::warn("basalt muse-glimmer", "--spec %d off: this pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
    model::TokenNames token_names() const override {
        return {{"<|eot|>", "<|end_of_text|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant", "system"};
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // The pack keeps its GGUF's `general.architecture` (muse-glimmer) in its gguf_kv, which is what the registry looks
    // an adapter up by; the same adapter is found by it and still reports museglimmer_gguf (the flag table's key).
    if (model::find_adapter("muse-glimmer") == nullptr) model::register_adapter(std::make_unique<Adapter>(), "muse-glimmer");
    return std::make_unique<Adapter>();
}

}  // namespace basalt::models::museglimmer_gguf
