// src/models/museglimmer_gguf/session.hpp - one conversation of the GGUF-quantized Muse Glimmer path.
#pragma once

#include "models/museglimmer_gguf/model.hpp"
#include "models/museglimmer_gguf/products.hpp"

#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer_gguf {

class MuseGgufSession final : public model::ModelSession {
public:
    explicit MuseGgufSession(MuseGgufModel& m);
    ~MuseGgufSession() override;
    bool init(std::string& err);

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result prepare() override { return {}; }
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    std::string info_words() const override;
    bool weight_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;

private:
    friend class MuseGgufModel;
    template <class T> T* alloc(size_t n, bool& ok) {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs_.push_back(p);
        return static_cast<T*>(p);
    }
    void* alloc_bytes(size_t bytes, bool& ok);
    void forward_block(const int32_t* tokens_dev, int64_t pos0, int rows, bool head);

    MuseGgufModel& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<void*> bufs_;
    std::vector<void*> pinned_;
    std::vector<SegKv> caches_;

    int max_rows_ = 64;
    int64_t E_ = 0, F_ = 0, V_ = 0, qd_ = 0, kd_ = 0;
    float *x_ = nullptr, *y_ = nullptr, *act_e_ = nullptr;
    float *q_ = nullptr, *qp_ = nullptr, *gate_q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *act_q_ = nullptr;
    float *gate_f_ = nullptr, *up_f_ = nullptr, *act_f_ = nullptr;
    uint16_t* attn_b16_ = nullptr;
    float* logits_ = nullptr;
    float* attn_scr_ = nullptr;
    int32_t *tokens_dev_ = nullptr, *positions_ = nullptr;
    std::unique_ptr<ProductRunner> products_;

    float* lp_ = nullptr;
    int32_t *pick_ = nullptr, *pick_h_ = nullptr;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    std::vector<int32_t> hist_;
    core::HeadDraws draws_;
    kernels::SamplerParams sampling_;
    int head_rows_ = 0;
};

}  // namespace basalt::models::museglimmer_gguf
