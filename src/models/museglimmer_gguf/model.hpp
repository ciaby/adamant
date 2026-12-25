// src/models/museglimmer_gguf/model.hpp - the Ada-only loader for GGUF-quantized Muse Glimmer packs (architecture
// "muse-glimmer"). The model owns the raw GGUF projections and head on the card and the token embedding in mapped host
// memory; sessions keep their own caches and scratch.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/museglimmer_gguf/kernels.hpp"
#include "models/museglimmer_gguf/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer_gguf {

constexpr int64_t kDefaultContext = 8192;

struct LayerWeights {
    LayerShape sh;
    RopeTab rope;
    const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    Mat q, attn_gate, k, v, o, gate, up, down;
};

class MuseGgufSession;

class MuseGgufModel final : public model::LoadedModel {
public:
    MuseGgufModel();
    ~MuseGgufModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Geometry& geo() const { return pack_.geo; }
    const LayerWeights& layer(int l) const { return layers_[(size_t) l]; }
    const Mat& embedding() const { return embd_; }   ///< w is the device alias of mapped host memory, or VRAM on fallback
    const Mat& head() const { return head_; }
    const float* output_norm() const { return output_norm_; }
    const float* ones_embd() const { return ones_embd_; }
    RopeTab rope(int l) const {
        return pack_.geo.swa[(size_t) l] ? RopeTab{rope_lo_, rope_hi_} : RopeTab{};
    }
    float q_scale() const { return q_scale_; }
    int device() const { return device_; }
    const model::LoadRequest& flags() const { return flags_; }
    int sessions() const { return flags_.sessions > 0 ? flags_.sessions : 1; }
    KvType kv_type() const { return kv_; }
    KvType layer_kv_type(int l) const {
        return layer_kv(kv_, pack_.geo.swa[(size_t) l]);
    }
    uint64_t weight_bytes() const { return weight_bytes_; }   ///< the card's projection and head bytes
    uint64_t embedding_bytes() const { return embedding_bytes_; }
    bool embedding_in_ram() const { return embd_host_ != nullptr; }
    uint64_t gpu_weight_bytes() const { return weight_bytes_ + (embd_host_ ? 0 : embedding_bytes_); }
    uint64_t host_embedding_bytes() const { return embd_host_ ? embedding_bytes_ : 0; }
    const std::vector<uint64_t>& layer_bytes() const { return layer_bytes_; }
    std::string layer_name(int l) const;

private:
    friend class MuseGgufSession;
    float* norm(const std::string& name, std::string& err);
    bool mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err);
    bool read_vec(const std::string& name, int64_t n, std::vector<float>& out, std::string& err) const;
    void* device_buf(uint64_t bytes);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    Mat embd_, head_;
    void* embd_host_ = nullptr;   ///< mapped page-locked token embedding, null when it fell back to VRAM
    float* output_norm_ = nullptr;
    float* ones_embd_ = nullptr;
    float *rope_lo_ = nullptr, *rope_hi_ = nullptr;
    float q_scale_ = 1.0f;
    uint64_t weight_bytes_ = 0, embedding_bytes_ = 0;
    std::vector<uint64_t> layer_bytes_;
    KvType kv_ = KvType::F16;
    std::vector<std::pair<int, void*>> dev_;
    std::vector<std::pair<int, int64_t>> mmq_shapes_;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
};

std::unique_ptr<model::ModelSession> make_session(MuseGgufModel& model, std::string& err);

}  // namespace basalt::models::museglimmer_gguf
