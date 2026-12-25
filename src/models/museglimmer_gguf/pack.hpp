// src/models/museglimmer_gguf/pack.hpp - the GGUF-quantized Muse Glimmer pack as the Ada-only loader sees it.
#pragma once

#include "basalt/core/model_file.hpp"
#include "models/museglimmer_gguf/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::museglimmer_gguf {

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0, n_ff = 0;
    int n_head = 0, n_kv = 0, hd = 0, window = 0;
    float rms_eps = 1e-5f, post_eps = 1e-8f, q_scale = 1.f, rope_base = 5e5f, out_mult = 1.f, softcap = 0.f;
    int64_t context_length = 0;
    std::vector<bool> swa;

    LayerShape shape(int l) const {
        LayerShape s;
        const bool w = swa[(size_t) l];
        s.n_head = n_head;
        s.n_kv = n_kv;
        s.hd = hd;
        s.rot = w ? hd / 2 : 0;
        s.window = w ? window : 0;
        return s;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;   // GGUF order, innermost first
    uint64_t offset = 0;           // absolute file offset
    uint64_t bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// A quantized matrix in GGUF blocks on the card: type is the ggml type id, rows x K values.
struct Mat {
    const uint8_t* w = nullptr;
    int type = -1;
    int64_t rows = 0, K = 0;
};

/// Opens a GGUF-quantized Muse Glimmer pack. False with `err` when it is not one or is malformed.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::museglimmer_gguf
