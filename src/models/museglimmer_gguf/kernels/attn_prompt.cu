// src/models/museglimmer_gguf/kernels/attn_prompt_ada.cu - Ada's prompt attention: a direct fp32 reference-style kernel over
// the cache rows. The prompt path's chunks use attn_decode per 16-row group instead; this entry keeps the public
// attn_prompt API and its parity test working without TMA.
#include "models/museglimmer_gguf/kernels.hpp"
#include "kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer_gguf {
namespace {

constexpr int HD = kHeadDim;

__device__ __forceinline__ float cache_value(const SegKv& c, KvType t, int n_kv, int h, int d, int64_t key, bool isv) {
    const uint8_t* base = static_cast<const uint8_t*>(isv ? c.v : c.k);
    const int64_t cs = isv ? c.vcs : c.cs;
    const int64_t cell = key % c.cap;
    if (t == KvType::F16) {
        const __half* p = reinterpret_cast<const __half*>(base) + kv_elem(cs, cell, n_kv, h, HD, 2);
        return __half2float(p[d]);
    }
    if (t == KvType::F8) {
        const uint8_t* p = base + kv_elem(cs, cell, n_kv, h, HD, 1);
        return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) p[d], __NV_E4M3)));
    }
    if (t == KvType::I8) {
        const uint8_t* codes = base + kv_elem(cs, cell, n_kv, h, HD, 1);
        const uint8_t* scales = base + kv_elem(cs, cell, n_kv, 0, HD, 1) + (int64_t) n_kv * HD + h * (HD / kKvGroup) * 2;
        const __half sc = *reinterpret_cast<const __half*>(scales + (d / kKvGroup) * 2);
        return (float) (int8_t) codes[d] * __half2float(sc);
    }
    // NVFP4: a head's 64 code bytes, then its 8 scale bytes after all heads' codes
    const uint8_t* codes = base + kv_elem(cs, cell, n_kv, h, HD / 2, 1);
    const uint8_t* scales = base + kv_elem(cs, cell, n_kv, 0, HD / 2, 1) + (int64_t) n_kv * (HD / 2) +
                            h * (HD / kKvGroup4) + d / kKvGroup4;
    const uint32_t byte = codes[d / 2];
    const uint32_t code = (d & 1) ? byte >> 4 : byte & 15u;
    return kv4_value(code) * kv4_scale_value(*scales);
}

__device__ __forceinline__ float block_sum(float v, float* warps) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) warps[w] = v;
    __syncthreads();
    const float s = warps[0] + warps[1] + warps[2] + warps[3];
    __syncthreads();
    return s;
}

__global__ void __launch_bounds__(128) attn_prompt_ada_kernel(AttnPrompt a, int rows) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int n_kv = a.sh.n_kv, hd = a.sh.hd, W = a.sh.window;
    if (r >= rows || d >= hd) return;
    __shared__ float warps[4];
    const int64_t p = a.pos0 + r;
    const int64_t lo = W > 0 ? (p - W + 1 > 0 ? p - W + 1 : 0) : 0;
    const size_t qat = ((size_t) r * a.sh.n_head + h) * hd;
    const float q = a.q[qat + d];
    float o = 0.f, m = -INFINITY, l = 0.f;
    for (int64_t key = lo; key <= p; ++key) {
        const float kv = cache_value(a.kv, a.kv_type, n_kv, h / (a.sh.n_head / n_kv), d, key, false);
        const float s = block_sum(q * kv, warps);
        const float mn = fmaxf(m, s);
        const float alpha = (m == -INFINITY) ? 0.f : expf(m - mn);
        const float prob = expf(s - mn);
        l = l * alpha + prob;
        o = o * alpha + prob * cache_value(a.kv, a.kv_type, n_kv, h / (a.sh.n_head / n_kv), d, key, true);
        m = mn;
    }
    const float gate = a.gate[(size_t) r * a.ld_gate + (size_t) h * hd + d];
    const float sig = 1.0f / (1.0f + expf(-gate));
    a.out[qat + d] = (l > 0.f ? o / l : 0.f) * sig;
}

}  // namespace

void attn_prompt(const AttnPrompt& a, int rows, void* stream) {
    if (rows <= 0) return;
    if (a.sh.hd != HD || a.sh.n_kv < 1 || a.sh.n_head % a.sh.n_kv || a.sh.n_head > kMaxHeads ||
        a.sh.n_head / a.sh.n_kv > kMaxGroup)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    attn_prompt_ada_kernel<<<dim3((unsigned) rows, (unsigned) a.sh.n_head), 128, 0, (cudaStream_t) stream>>>(a, rows);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer_gguf
