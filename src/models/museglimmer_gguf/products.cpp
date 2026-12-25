// src/models/museglimmer_gguf/products.cpp - GGUF-quantized dense products through MMQ.
#include "models/museglimmer_gguf/products.hpp"

#include <cuda_runtime.h>

namespace basalt::models::museglimmer_gguf {

ProductRunner::ProductRunner(int max_rows, int max_cols) : max_rows_(max_rows), max_cols_(max_cols) {}

ProductRunner::~ProductRunner() {
    if (xq_) cudaFree(xq_);
    if (bounds_) cudaFree(bounds_);
    if (iota_) cudaFree(iota_);
}

bool ProductRunner::init(cudaStream_t stream, std::string& err) {
    if (max_rows_ <= 0 || max_cols_ <= 0) {
        err = "bad product scratch shape";
        return false;
    }
    if (cudaMalloc(&xq_, prefill::mmq::q8_bytes(max_rows_, max_cols_)) != cudaSuccess ||
        cudaMalloc(&bounds_, 2 * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&iota_, (size_t) max_rows_ * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for the product scratch";
        return false;
    }
    ctx_ = std::make_unique<prefill::mmq::Context>();
    prefill::mmq::iota(iota_, max_rows_, stream);
    return true;
}

void ProductRunner::product(const Mat& w, const float* x, int64_t ld_x, int rows, float* y, int64_t ld_y, cudaStream_t stream) {
    if (rows <= 0) return;
    const int32_t bounds[2] = {0, rows};
    cudaMemcpyAsync(bounds_, bounds, sizeof bounds, cudaMemcpyHostToDevice, stream);
    prefill::mmq::quantize(x, nullptr, xq_, w.type, w.K, ld_x, rows, stream);
    prefill::mmq::Product p;
    p.w = w.w;
    p.type = w.type;
    p.w_rows = w.rows;
    p.w_cols = w.K;
    p.expert_bytes = prefill::mmq::matrix_bytes(w.type, w.rows, w.K);
    p.n = 1;
    p.xq = xq_;
    p.bounds = bounds_;
    p.ids = iota_;
    p.total_rows = rows;
    p.max_rows = rows;
    p.opt_rows = rows;
    p.dst = y;
    p.ld_dst = ld_y;
    ctx_->run(p, stream);
}

}  // namespace basalt::models::museglimmer_gguf
