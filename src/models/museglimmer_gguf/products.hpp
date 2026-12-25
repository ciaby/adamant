// src/models/museglimmer_gguf/products.hpp - GGUF-quantized dense products through MMQ, for the Ada-only Muse Glimmer path.
#pragma once

#include "models/museglimmer_gguf/pack.hpp"

#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <memory>
#include <string>

namespace basalt::models::museglimmer_gguf {

class ProductRunner {
public:
    ProductRunner(int max_rows, int max_cols);
    ~ProductRunner();
    ProductRunner(const ProductRunner&) = delete;
    ProductRunner& operator=(const ProductRunner&) = delete;

    bool init(cudaStream_t stream, std::string& err);
    /// y[r][row] = W[row] . x[r] for r < rows, using q8_1 activations and MMQ tiles.
    void product(const Mat& w, const float* x, int64_t ld_x, int rows, float* y, int64_t ld_y, cudaStream_t stream);

private:
    int max_rows_ = 0, max_cols_ = 0;
    void* xq_ = nullptr;
    int32_t* bounds_ = nullptr;
    int32_t* iota_ = nullptr;
    std::unique_ptr<prefill::mmq::Context> ctx_;
};

}  // namespace basalt::models::museglimmer_gguf
