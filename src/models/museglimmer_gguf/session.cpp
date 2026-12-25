// src/models/museglimmer_gguf/session.cpp - one conversation of the GGUF-quantized Muse Glimmer path.
#include "models/museglimmer_gguf/session.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/program/expert_spill.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::models::museglimmer_gguf {

MuseGgufSession::MuseGgufSession(MuseGgufModel& m) : m_(m), g_(m.geo()) {}

MuseGgufSession::~MuseGgufSession() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (d_hist_) cudaFree(d_hist_);
    for (void* p : pinned_) cudaFreeHost(p);
    for (void* p : bufs_) cudaFree(p);
    if (stream_) cudaStreamDestroy(stream_);
}

void* MuseGgufSession::alloc_bytes(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    bufs_.push_back(p);
    return p;
}

bool MuseGgufSession::init(std::string& err) {
    const core::OnDevice on(m_.device());
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    bool ok = true;
    E_ = g_.n_embd;
    F_ = g_.n_ff;
    V_ = g_.n_vocab;
    qd_ = (int64_t) g_.n_head * g_.hd;
    kd_ = (int64_t) g_.n_kv * g_.hd;
    const int R = max_rows_;
    x_ = alloc<float>((size_t) R * E_, ok);
    y_ = alloc<float>((size_t) R * E_, ok);
    act_e_ = alloc<float>((size_t) R * E_, ok);
    q_ = alloc<float>((size_t) R * qd_, ok);
    qp_ = alloc<float>((size_t) R * qd_, ok);
    gate_q_ = alloc<float>((size_t) R * qd_, ok);
    k_ = alloc<float>((size_t) R * kd_, ok);
    v_ = alloc<float>((size_t) R * kd_, ok);
    act_q_ = alloc<float>((size_t) R * qd_, ok);
    gate_f_ = alloc<float>((size_t) R * F_, ok);
    up_f_ = alloc<float>((size_t) R * F_, ok);
    act_f_ = alloc<float>((size_t) R * F_, ok);
    attn_b16_ = alloc<uint16_t>((size_t) R * qd_, ok);
    logits_ = alloc<float>((size_t) R * V_, ok);
    attn_scr_ = alloc<float>((int64_t) attn_scratch_floats(kRows, g_.n_head, g_.hd), ok);
    tokens_dev_ = alloc<int32_t>((size_t) R, ok);
    positions_ = alloc<int32_t>((size_t) R, ok);
    pick_ = alloc<int32_t>(32, ok);
    lp_ = alloc<float>((int64_t) kernels::row_logprobs_scratch_floats(kRows, (int) V_) +
                           (int64_t) kRows * kernels::kLogprobStride,
                       ok);
    if (ok && cudaMallocHost((void**) &pick_h_, 32 * sizeof(int32_t)) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    products_ = std::make_unique<ProductRunner>(R, (int) std::max({E_, F_, qd_}));
    if (ok && !products_->init(stream_, err)) ok = false;
    draws_.init((int) V_, [this](size_t bytes) {
        bool took = true;
        void* p = alloc_bytes(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    const int64_t ring = ((int64_t) g_.window + R + 15) / 16 * 16;
    caches_.resize((size_t) g_.n_layers);
    for (int l = 0; l < g_.n_layers && ok; ++l) {
        const int64_t cap = g_.swa[(size_t) l] ? ring : m_.context();
        const int64_t cb = kv_cell_bytes(m_.layer_kv_type(l), g_.n_kv, g_.hd);
        void* k = alloc_bytes((size_t) (cap * cb), ok);
        void* v = alloc_bytes((size_t) (cap * cb), ok);
        caches_[(size_t) l] = {k, v, cap, 0, 0};
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session's buffers";
        return false;
    }
    return true;
}

void MuseGgufSession::forward_block(const int32_t* tokens_dev, int64_t pos0, int rows, bool head) {
    int32_t pos[64];
    if (rows > max_rows_) rows = max_rows_;
    for (int i = 0; i < rows; ++i) pos[i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(positions_, pos, (size_t) rows * 4, cudaMemcpyHostToDevice, stream_);

    const Mat& em = m_.embedding();
    kernels::iq_embed_rows(em.type, em.w, kernels::iq_row_bytes(em.type, E_), tokens_dev, rows, E_, y_, stream_);
    kernels::rms_norm_rows(y_, m_.ones_embd(), x_, rows, E_, g_.rms_eps, stream_);

    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l);
        kernels::rms_norm_rows(x_, w.attn_norm, act_e_, rows, E_, g_.rms_eps, stream_);
        products_->product(w.q, act_e_, E_, rows, q_, qd_, stream_);
        products_->product(w.attn_gate, act_e_, E_, rows, gate_q_, qd_, stream_);
        products_->product(w.k, act_e_, E_, rows, k_, kd_, stream_);
        products_->product(w.v, act_e_, E_, rows, v_, kd_, stream_);

        Prep p;
        p.q = q_, p.k = k_, p.v = v_, p.ldq = qd_, p.ldk = kd_, p.ldv = kd_, p.pos = positions_;
        p.q_scale = m_.q_scale() / std::sqrt((float) g_.hd);
        p.rope = w.rope;
        p.eps = g_.rms_eps;
        p.sh = w.sh;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches_[(size_t) l];
        attn_prep(p, rows, stream_);

        Attn a;
        a.q = qp_, a.pos = positions_, a.gate = gate_q_, a.ld_gate = qd_, a.sh = w.sh;
        a.kv_type = m_.layer_kv_type(l);
        a.kv.c[0] = caches_[(size_t) l];
        a.max_keys = w.sh.window > 0 ? w.sh.window : pos0 + rows;
        a.scratch = attn_scr_;
        for (int r0 = 0; r0 < rows; r0 += kRows) {
            const int n = std::min(kRows, rows - r0);
            Attn g = a;
            g.q = a.q + (size_t) r0 * qd_;
            g.pos = a.pos + r0;
            g.gate = a.gate + (size_t) r0 * qd_;
            g.act = attn_b16_ + (size_t) r0 * qd_;
            attn_decode(g, n, stream_);
        }
        kernels::to_f32(attn_b16_, act_q_, (int64_t) rows * qd_, stream_);

        products_->product(w.o, act_q_, qd_, rows, y_, E_, stream_);
        add_norm(x_, y_, w.post_attn, g_.post_eps, rows, (int) E_, stream_);

        kernels::rms_norm_rows(x_, w.ffn_norm, act_e_, rows, E_, g_.rms_eps, stream_);
        products_->product(w.gate, act_e_, E_, rows, gate_f_, F_, stream_);
        products_->product(w.up, act_e_, E_, rows, up_f_, F_, stream_);
        kernels::swiglu_scaled(gate_f_, up_f_, nullptr, nullptr, act_f_, rows, F_, F_, stream_);
        products_->product(w.down, act_f_, F_, rows, y_, E_, stream_);
        add_norm(x_, y_, w.post_ffw, g_.post_eps, rows, (int) E_, stream_);
    }

    if (!head) return;
    kernels::rms_norm_rows(x_, m_.output_norm(), act_e_, rows, E_, g_.rms_eps, stream_);
    products_->product(m_.head(), act_e_, E_, rows, logits_, V_, stream_);
    softcap_rows(logits_, V_, rows, V_, g_.out_mult, g_.softcap, logits_, stream_);
    head_rows_ = rows;
}

model::Result MuseGgufSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "muse-glimmer: an empty window"};
    if (r.pos < 0 || r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "muse-glimmer: the window runs past the context"};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += max_rows_) {
        const int n = std::min(max_rows_, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want_rows = r.row_tokens != nullptr;
        const bool want_last = last && (r.next_token || r.logits);
        cudaMemcpyAsync(tokens_dev_, r.tokens + t0, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
        forward_block(tokens_dev_, r.pos + t0, n, want_rows || want_last);
        if (want_rows || want_last) {
            kernels::SamplerParams sp = r.sampling ? *r.sampling : kernels::SamplerParams{};
            if (!r.sampling) {
                sp.greedy = true;
                sp.temperature = 0.f;
            }
            sampling_ = sp;
            history_len_ = r.history_len;
            if (r.history && r.history_len > 0) {
                const size_t need = (size_t) n * (size_t) r.history_len;
                if (d_hist_len_ < need) {
                    if (d_hist_) cudaFree(d_hist_);
                    if (cudaMalloc(&d_hist_, need * 4) != cudaSuccess) {
                        cudaGetLastError();
                        return {model::Status::Error, "muse-glimmer: out of device memory for the sampling history"};
                    }
                    d_hist_len_ = need;
                }
                cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * r.history_len, need * 4, cudaMemcpyHostToDevice, stream_);
            }
            auto sample_one = [&](int i) -> int32_t {
                kernels::SamplerParams q = sp;
                q.counter = sp.counter + (uint64_t) (t0 + i);
                q.logit_bias = draws_.bias();
                const int hide = (r.history && r.history_len > 0) ? r.history_len : 0;
                kernels::sample_tokens(logits_ + (size_t) i * V_, 1, (int) V_, hide ? d_hist_ + (size_t) i * hide : nullptr, hide, q,
                                       pick_, stream_);
                cudaMemcpyAsync(pick_h_, pick_, 4, cudaMemcpyDeviceToHost, stream_);
                cudaStreamSynchronize(stream_);
                return pick_h_[0];
            };
            if (want_rows)
                for (int i = 0; i < n; ++i) r.row_tokens[t0 + i] = sample_one(i);
            if (want_last) {
                const int32_t p = r.row_tokens ? r.row_tokens[t0 + n - 1] : sample_one(n - 1);
                if (r.next_token) *r.next_token = p;
                if (r.logits) {
                    cudaMemcpyAsync(r.logits, logits_ + (size_t) (n - 1) * V_, (size_t) V_ * 4, cudaMemcpyDeviceToHost, stream_);
                    cudaStreamSynchronize(stream_);
                }
            }
        }
        for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "muse-glimmer: the window failed"};
    return {};
}

model::Result MuseGgufSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens < 0) return {model::Status::Error, "muse-glimmer: an empty prompt"};
    if (r.n_images > 0) return {model::Status::Error, "muse-glimmer: this pack takes no images"};
    if (r.pos < 0 || r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "muse-glimmer: the prompt runs past the context"};
    for (int t0 = 0; t0 < r.n_tokens; t0 += max_rows_) {
        const int n = std::min(max_rows_, r.n_tokens - t0);
        cudaMemcpyAsync(tokens_dev_, r.tokens + t0, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
        forward_block(tokens_dev_, r.pos + t0, n, false);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "muse-glimmer: the prompt chunk failed"};
        if (r.progress) r.progress(t0 + n);
        if (r.stop && r.stop()) break;
    }
    return {};
}

model::Result MuseGgufSession::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "muse-glimmer: " + e};
    return {};
}

model::Result MuseGgufSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "muse-glimmer: the row is not in the last window"};
    std::string e;
    int32_t t = 0;
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_, nullptr};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e))
        return {model::Status::Error, "muse-glimmer: " + e};
    token = t;
    return {};
}

model::Result MuseGgufSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "muse-glimmer: the session keeps the last window's logits only"};
    float* d_out = lp_ + kernels::row_logprobs_scratch_floats(max_rows_, (int) V_);
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_, nullptr};
    if (draws_.logprobs(h, row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "muse-glimmer: the log probabilities failed"};
    return {};
}

model::Result MuseGgufSession::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "muse-glimmer: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * V_, (size_t) V_ * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "muse-glimmer: copying the logits failed"};
    return {};
}

model::Result MuseGgufSession::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

model::Result MuseGgufSession::set_low_memory(bool, int64_t&) {
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "muse-glimmer: the session stream failed"};
    return {};
}

std::string MuseGgufSession::info_words() const {
    return std::string("kv=") + kv_name(m_.kv_type()) + " gpu_weight_bytes=" + std::to_string(m_.gpu_weight_bytes()) +
           " host_weight_bytes=0 host_embedding_bytes=" + std::to_string(m_.host_embedding_bytes()) + " " + program::spill_words({});
}

bool MuseGgufSession::weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    const std::vector<uint64_t>& bytes = m_.layer_bytes();
    if (bytes.empty()) return false;
    total = 0;
    for (const uint64_t b : bytes) total += (int64_t) b;
    core::weight_map_build(bytes, std::vector<uint8_t>(bytes.size(), (uint8_t) core::ExpertHome::Vram), homes, routed);
    return true;
}

std::unique_ptr<model::ModelSession> make_session(MuseGgufModel& model, std::string& err) {
    auto s = std::make_unique<MuseGgufSession>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::museglimmer_gguf
