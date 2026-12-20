// The squared soft-clamped ReLU and MMQ q8_1 rounding as the non-fast-math kernels compute them, usable from
// --use_fast_math translation units (the MMQ instances): the libdevice tanhf sequence spelled with rounded
// intrinsics and the exact ex2/rcp approximations it uses, so every translation unit produces the same bits.
#pragma once

#include <cstdint>

namespace basalt::prefill::relu2_detail {

__device__ __forceinline__ float tanh_ieee(float x) {
    const float ax = fabsf(x);
    const float t = __fmul_rn(ax, __int_as_float(0x4038AA3B));   // 2 log2(e)
    float p;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p) : "f"(t));
    const float e = __fadd_rn(p, 1.0f);
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(e));
    const float ep = __fmaf_rn(r, -2.0f, 1.0f);
    const float sel = (ax >= __int_as_float(0x41102CB4)) ? 1.0f : ep;
    const float se = copysignf(sel, x);
    const float x2 = __fmul_rn(x, x);
    float q = __fmaf_rn(__int_as_float(0x3C80F082), x2, __int_as_float(0xBD563CAE));
    q = __fmaf_rn(q, x2, __int_as_float(0x3E085941));
    q = __fmaf_rn(q, x2, __int_as_float(0xBEAAA9ED));
    q = __fmaf_rn(q, x2, 0.0f);
    const float pol = __fmaf_rn(q, x, x);
    return (ax >= __int_as_float(0x3F19999A)) ? se : pol;
}

__device__ __forceinline__ float relu2_exact(float x, float cap) {
    const float th = tanh_ieee(__fdiv_rn(x, cap));
    const float v = __fmul_rn(cap, th);
    const float r = (v > 0.0f) ? v : 0.0f;
    return __fmul_rn(r, r);
}

__device__ __forceinline__ signed char q8_clamp_exact(float v) {
    const float r = roundf(v);
    return (signed char) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : isnan(r) ? 0.0f : r);
}

}  // namespace basalt::prefill::relu2_detail
