// src/models/museglimmer_gguf/pack.cpp - reads a GGUF-quantized Muse Glimmer pack's meta section.
#include "models/museglimmer_gguf/pack.hpp"

#include "basalt/model/pack_json.hpp"

namespace basalt::models::museglimmer_gguf {
namespace {

using core::Json;
using namespace basalt::model::pack_json;

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    const Json* ga = kv->get("general.architecture");
    if (!ga || !ga->is_string() || ga->s != "muse-glimmer") {
        err = path + ": not a muse-glimmer GGUF pack";
        return false;
    }
    const Json* top_arch = meta.get("arch");
    if (top_arch && (!top_arch->is_string() || (top_arch->s != "museglimmer" && top_arch->s != "muse-glimmer"))) {
        err = path + ": meta.arch is not muse-glimmer";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("muse-glimmer." + s);
        if (!j && missing.empty()) missing = "muse-glimmer." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    g.n_layers = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.n_ff = (int) num("feed_forward_length");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.hd = (int) num("attention.key_length");
    g.window = (int) num("attention.sliding_window");
    g.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    g.post_eps = 1e-8f;
    g.rope_base = (float) num("rope.freq_base");
    g.out_mult = (float) num("logit_scale");
    g.softcap = (float) num("final_logit_softcapping");
    g.context_length = (int64_t) num("context_length");
    if (const Json* t = kv->get("tokenizer.ggml.tokens")) g.n_vocab = (int) t->count;
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    {
        const Json* const j = k("attention.sliding_window_pattern");
        if (!j || !j->is_array() || j->count != j->items.size()) {
            err = path + ": meta.gguf_kv lacks muse-glimmer.attention.sliding_window_pattern";
            return false;
        }
        g.swa = bools(j);
    }
    if (g.n_layers <= 0 || (int) g.swa.size() != g.n_layers || g.n_vocab <= 0 || g.n_embd % 256 || g.n_ff % 256 ||
        g.window <= 0 || g.softcap <= 0.f || g.rms_eps <= 0.f || g.post_eps <= 0.f || g.rope_base <= 0.f || g.out_mult <= 0.f ||
        g.context_length < 1024) {
        err = path + ": meta.gguf_kv's muse-glimmer geometry is incomplete";
        return false;
    }
    if (g.hd != kHeadDim || g.n_kv < 1 || g.n_head % g.n_kv || g.n_head > kMaxHeads ||
        g.n_head / g.n_kv > kMaxGroup || (g.n_head / g.n_kv & (g.n_head / g.n_kv - 1)) ||
        (g.n_head * g.hd) % 256) {
        err = path + ": a Muse Glimmer attention layout this engine does not run";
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
        if (!sec) {
            err = path + ": tensor " + name + " names a missing section " + section;
            return false;
        }
        if (!t.get("offset")) {
            err = path + ": tensor " + name + " has no offset";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }
    return true;
}

}  // namespace basalt::models::museglimmer_gguf
