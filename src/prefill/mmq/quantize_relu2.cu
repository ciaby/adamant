// SPDX-License-Identifier: MIT
// IEEE-tanh fused squared ReLU + block_q8_1_mmq quantization (compiled without -use_fast_math so the activation matches
// standalone relu2 bit-for-bit, while using __fdividef for the q8_1 scale to match quantize_mmq_q8_1 bit-for-bit).
#include "quantize.cuh"
#include "basalt/kernels/q8_1_finite.hpp"
#include <cstdint>
#include <type_traits>

namespace {

static __device__ __forceinline__ signed char mmq_q8_clamp_exact(const float v) {
    const float r = roundf(v);
    return (signed char) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : isnan(r) ? 0.0f : r);
}

static __device__ __forceinline__ float relu2_exact(const float x, const float cap) {
    const float v = fmaxf(cap * tanhf(x / cap), 0.0f);
    return v * v;
}

template <mmq_q8_1_ds_layout ds_layout>
static __global__ void relu2_quantize_mmq_q8_1(
        const float * __restrict__ x, void * __restrict__ vy,
        const int64_t ne00, const int64_t ld, const int64_t ne0, const int64_t ne1, const float cap) {

    constexpr int vals_per_scale = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum   = ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;

    const int64_t i0 = ((int64_t)blockDim.x * blockIdx.y + threadIdx.x) * 4;
    if (i0 >= ne0) return;

    const int64_t r = blockIdx.x;
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i0 < ne00) {
        const float4 v = ((const float4 *) (x + r * ld))[i0 / 4];
        xi.x = relu2_exact(v.x, cap);
        xi.y = relu2_exact(v.y, cap);
        xi.z = relu2_exact(v.z, cap);
        xi.w = relu2_exact(v.w, cap);
    }

    float amax = fabsf(xi.x);
    amax = fmaxf(amax, fabsf(xi.y));
    amax = fmaxf(amax, fabsf(xi.z));
    amax = fmaxf(amax, fabsf(xi.w));

#pragma unroll
    for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, offset, WARP_SIZE));
    }

    float d = 0.0f;
    char4 q = make_char4(0, 0, 0, 0);
    if (amax > 0.0f) {
        float d_inv = __fdividef(127.0f, amax);
        d = __fdividef(1.0f, d_inv);
        if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
            if (d > basalt::kernels::kHalfMax) {
                d = basalt::kernels::kHalfMax;
                d_inv = __fdividef(1.0f, d);
            }
        }
        q.x = mmq_q8_clamp_exact(xi.x * d_inv);
        q.y = mmq_q8_clamp_exact(xi.y * d_inv);
        q.z = mmq_q8_clamp_exact(xi.z * d_inv);
        q.w = mmq_q8_clamp_exact(xi.w * d_inv);
    }

    float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int isum = (int) q.x + (int) q.y + (int) q.z + (int) q.w;
#pragma unroll
        for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1) {
            isum += __shfl_xor_sync(0xFFFFFFFF, isum, offset, WARP_SIZE);
        }
        sum = d * (float) isum;
    }

    block_q8_1_mmq * y = (block_q8_1_mmq *) vy;
    const int64_t k_block = i0 / QK8_1_MMQ;
    const int64_t iqs     = i0 % QK8_1_MMQ;
    const int64_t ib      = k_block * ne1 + r;

    char4 * yqs4 = (char4 *) y[ib].qs;
    yqs4[iqs / 4] = q;

    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
        if (iqs % 16 == 0 && iqs < 96) {
            y[ib].d2s6[2 + iqs / 16] = __float2half(basalt::kernels::q8_1_finite(sum));
            if (iqs % 64 == 0) {
                y[ib].d2s6[iqs / 64] = __float2half(basalt::kernels::q8_1_finite(d));
            }
        }
    } else if (iqs % 32 == 0) {
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
            y[ib].ds4[iqs / 32] = basalt::kernels::q8_1_ds(d, sum);
        } else {
            y[ib].d4[iqs / 32]  = d;
        }
    }
}

}  // namespace

void relu2_quantize_mmq_q8_1_cuda(
        const float * x, void * vy, const ggml_type type_x,
        const int64_t ne00, const int64_t ld, const int64_t ne0, const int64_t rows, const float cap, cudaStream_t stream) {
    if (rows <= 0 || ne00 <= 0) return;
    GGML_ASSERT(ne00 % 4 == 0);
    GGML_ASSERT(ld % 4 == 0);
    GGML_ASSERT(ne0 % QK8_1_MMQ == 0);
    const int64_t block_num_y = (ne0 + 4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4 * CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks((unsigned) rows, (unsigned) block_num_y, 1);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    auto launch = [&](auto layout_tag) {
        constexpr mmq_q8_1_ds_layout L = decltype(layout_tag)::value;
        relu2_quantize_mmq_q8_1<L><<<num_blocks, block_size, 0, stream>>>(x, vy, ne00, ld, ne0, rows, cap);
    };
    switch (mmq_get_q8_1_ds_layout(type_x)) {
        case MMQ_Q8_1_DS_LAYOUT_D4:   launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D4>{}); break;
        case MMQ_Q8_1_DS_LAYOUT_DS4:  launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_DS4>{}); break;
        case MMQ_Q8_1_DS_LAYOUT_D2S6: launch(std::integral_constant<mmq_q8_1_ds_layout, MMQ_Q8_1_DS_LAYOUT_D2S6>{}); break;
    }
}
