// src/models/museglimmer_gguf/model.cpp - loads a GGUF-quantized Muse Glimmer pack and makes its sessions.
#include "models/museglimmer_gguf/model.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace basalt::models::museglimmer_gguf {
namespace {

KvType kv_type_of(const std::string& kv) {
    return kv == "fp8"     ? KvType::F8
           : kv == "int8"  ? KvType::I8
           : kv == "nvfp4" ? KvType::N4
                           : KvType::F16;
}

}  // namespace

MuseGgufModel::MuseGgufModel() = default;

MuseGgufModel::~MuseGgufModel() {
    for (const auto& [d, p] : dev_) {
        const core::OnDevice on(d);
        cudaFree(p);
    }
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* MuseGgufModel::device_buf(uint64_t bytes) {
    const core::OnDevice on(device_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back({device_, p});
    return p;
}

bool MuseGgufModel::read_vec(const std::string& name, int64_t n, std::vector<float>& out, std::string& err) const {
    const TensorRef* t = pack_.find(name);
    if (!t || t->bytes != (uint64_t) n * (t->type == 0 ? 4u : 2u) || (t->type != 0 && t->type != 30)) {
        err = name + (t ? " is not F32 or BF16 of the expected length" : " is missing");
        return false;
    }
    std::vector<uint8_t> raw((size_t) t->bytes);
    if (!platform::pread_all(fd_, raw.data(), raw.size(), t->offset)) {
        err = "cannot read " + name;
        return false;
    }
    out.resize((size_t) n);
    if (t->type == 0) {
        std::memcpy(out.data(), raw.data(), (size_t) n * 4);
    } else {
        const uint16_t* b = reinterpret_cast<const uint16_t*>(raw.data());
        for (int64_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t) b[(size_t) i] << 16;
            std::memcpy(&out[(size_t) i], &u, 4);
        }
    }
    return true;
}

float* MuseGgufModel::norm(const std::string& name, std::string& err) {
    const int64_t E = pack_.geo.n_embd;
    std::vector<float> f;
    if (!read_vec(name, E, f, err)) return nullptr;
    float* p = (float*) device_buf((uint64_t) E * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

bool MuseGgufModel::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                        std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    const size_t want_bytes = t ? kernels::iq_row_bytes(t->type, K) * (size_t) rows : 0;
    if (!t || t->shape.size() != 2 || (int64_t) t->shape[0] != K || (int64_t) t->shape[1] != rows || want_bytes == 0 ||
        t->bytes != want_bytes) {
        err = name + ".weight" + (t ? " has an unsupported type or shape" : " is missing");
        return false;
    }
    if (!prefill::mmq::supported(t->type) || !prefill::mmq::fits(t->type, rows)) {
        err = name + ".weight: MMQ has no tile for type " + std::to_string(t->type) + " with " + std::to_string(rows) + " rows";
        return false;
    }
    if (t->offset % 16 != 0) {
        err = name + ".weight: offset is not 16-byte aligned";
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m.w = static_cast<const uint8_t*>(p);
    m.type = t->type;
    m.rows = rows;
    m.K = K;
    weight_bytes_ += t->bytes;
    mmq_shapes_.push_back({t->type, rows});
    return true;
}

model::Result MuseGgufModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "muse-glimmer: no model path"};
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return {model::Status::Error, "muse-glimmer: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    const core::OnDevice on(device_);
    kv_ = kv_type_of(req.kv);
    const Geometry& g = pack_.geo;
    if (req.vision) return {model::Status::Error, "muse-glimmer: this pack has no image encoder"};
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return {model::Status::Error, "muse-glimmer: --max-context " + std::to_string(want) + " is outside 1,024 .. " +
                                          std::to_string(g.context_length)};
    ctx_ = want;
    fd_ = platform::open_fd_utf8(req.paths.front());
    if (fd_ < 0) return {model::Status::Error, "muse-glimmer: cannot open " + req.paths.front()};
    const int file = reads.file_fd(fd_);
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "muse-glimmer: " + e}; };

    const int64_t E = g.n_embd, F = g.n_ff, V = g.n_vocab;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    // the token embedding: rows in mapped page-locked host RAM, gathered by the card (in VRAM when pinning fails)
    {
        const TensorRef* t = pack_.find("token_embd.weight");
        const size_t want_bytes = t ? kernels::iq_row_bytes(t->type, E) * (size_t) V : 0;
        if (!t || t->shape.size() != 2 || (int64_t) t->shape[0] != E || (int64_t) t->shape[1] != V ||
            !kernels::embed_type_supported(t->type) || want_bytes == 0 || t->bytes != want_bytes) {
            return fail("token_embd.weight" + std::string(t ? " has an unsupported type or shape" : " is missing"));
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt muse-glimmer", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = embd.host;
        embedding_bytes_ = t->bytes;
        embd_.w = static_cast<const uint8_t*>(embd.dev);
        embd_.type = t->type;
        embd_.rows = V;
        embd_.K = E;
        reads.add(it);
    }
    if (!mat("output", V, E, reads, file, head_, err)) return fail(err);
    if (!(output_norm_ = norm("output_norm.weight", err))) return fail(err);
    std::vector<float> ones((size_t) E, 1.0f);
    ones_embd_ = (float*) device_buf((uint64_t) E * 4);
    if (!ones_embd_ || core::device_copy(ones_embd_, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("out of device memory for the embedding norm");
    {
        std::vector<float> lo(rope_lo_floats(g.hd)), hi(rope_hi_floats(g.hd, want));
        rope_tables(g.hd, g.hd / 2, g.rope_base, want, lo.data(), hi.data());
        rope_lo_ = (float*) device_buf(lo.size() * 4);
        rope_hi_ = (float*) device_buf(hi.size() * 4);
        if (!rope_lo_ || !rope_hi_ || core::device_copy(rope_lo_, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(rope_hi_, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory for the rotary tables");
    }
    layers_.assign((size_t) g.n_layers, LayerWeights{});
    q_scale_ = 0.f;
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sh = g.shape(l);
        w.rope = g.swa[(size_t) l] ? RopeTab{rope_lo_, rope_hi_} : RopeTab{};
        const uint64_t before = weight_bytes_;
        if (!mat(b + "attn_q", qd, E, reads, file, w.q, err) ||
            !mat(b + "attn_gate", qd, E, reads, file, w.attn_gate, err) ||
            !mat(b + "attn_k", kd, E, reads, file, w.k, err) ||
            !mat(b + "attn_v", kd, E, reads, file, w.v, err) ||
            !mat(b + "attn_output", E, qd, reads, file, w.o, err) ||
            !mat(b + "ffn_gate", F, E, reads, file, w.gate, err) ||
            !mat(b + "ffn_up", F, E, reads, file, w.up, err) ||
            !mat(b + "ffn_down", E, F, reads, file, w.down, err))
            return fail(err);
        layer_bytes_.push_back(weight_bytes_ - before);
        if (!(w.attn_norm = norm(b + "attn_norm.weight", err)) || !(w.post_attn = norm(b + "post_attention_norm.weight", err)) ||
            !(w.ffn_norm = norm(b + "ffn_norm.weight", err)) || !(w.post_ffw = norm(b + "post_ffw_norm.weight", err)))
            return fail(err);
        std::vector<float> qn, kn;
        if (!read_vec(b + "attn_q_norm.weight", g.hd, qn, err) || !read_vec(b + "attn_k_norm.weight", g.hd, kn, err))
            return fail(err);
        if (!(qn[0] > 0.f)) return fail(b + "attn_q_norm.weight is not positive");
        for (int i = 0; i < g.hd; ++i) {
            if (qn[(size_t) i] != qn[0]) return fail(b + "attn_q_norm.weight is not a constant q scale");
            if (kn[(size_t) i] != 1.0f) return fail(b + "attn_k_norm.weight is not the identity");
        }
        if (q_scale_ == 0.f) q_scale_ = qn[0];
        else if (q_scale_ != qn[0]) return fail("layers disagree on the qk scale");
    }
    desc_.arch = "museglimmer_gguf";   // the Basalt model id (the server dialect is looked up from the file's architecture)
    desc_.n_layers = g.n_layers;
    desc_.n_embd = E;
    desc_.n_vocab = V;
    desc_.context_length = g.context_length;
    basalt::log::info("basalt muse-glimmer", "weights: %.2f GiB on the card, embedding %.2f GiB in %s; context %lld x %llu sessions, %s KV",
                      (double) gpu_weight_bytes() / (double) (1ull << 30), (double) embedding_bytes_ / (double) (1ull << 30),
                      embd_host_ ? "RAM" : "VRAM", (long long) ctx_, (unsigned long long) std::max(req.sessions, 1), kv_name(kv_));
    return {};
}

model::Result MuseGgufModel::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const core::OnDevice on(device_);
    if (!prefill::mmq::built()) return {model::Status::Error, "muse-glimmer: this build has no MMQ path"};
    std::vector<std::pair<int, int64_t>> done;
    for (const auto& [t, rows] : mmq_shapes_) {
        if (std::find(done.begin(), done.end(), std::make_pair(t, rows)) != done.end()) continue;
        done.push_back({t, rows});
        prefill::mmq::load(t, rows, false);
    }
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "muse-glimmer: " + err};
        sessions.push_back(std::move(s));
    }
    return {};
}

}  // namespace basalt::models::museglimmer_gguf
