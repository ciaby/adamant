// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 for a kernel's mma operands.  Device
// code only (no kernel): include from a .cu.
//
// Every E4M3 and E2M1 value is exact in bf16.  The direct cvts `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2`
// (one instruction each) need PTX ISA 9.2, CUDA 13.2 and compute capability 12.0: the ptxas of CUDA 13.0 and 13.1
// rejects them, and so does every earlier capability.  There the E4M3 codes go to f16x2 (`cvt.rn.f16x2.e4m3x2`,
// exact on 8.9+) and each half widens through f32 to bf16, which gives the same bits, NaNs included; below 8.9 the
// f16 cvt does not exist and the codes decode through integers, the same bits.  The E2M1 cvts have no route below
// compute capability 12.0; there the codes decode through a 16-entry table of exact bf16 bits.
// tests/kernels/narrow_bf16_parity.cu compares the routes on every input.
#pragma once

#include <cuda_runtime.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

namespace basalt::kernels {

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    unsigned h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
    unsigned f;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return f16x2_bf16x2(f);
}

/// one E4M3 byte as bf16 bits, decoded through integers: exact on every compute capability.  NaN takes the bits the
/// f16 route gives (0x7FFF, the sign dropped): the ISA leaves a converted NaN's bits unspecified, and one set of
/// bits on every card keeps the routes interchangeable.
__device__ __forceinline__ unsigned e4m3_bf16(unsigned b) {
    const unsigned s = (b >> 7) & 1u, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 15u && m == 7u) return 0x7FFFu;                 // NaN: 0x7f and 0xff are the only two
    if (e == 0u) {                                           // m * 2^-9, normalised
        if (m == 0u) return s << 15;                         // +-0
        const unsigned f = (m >= 4u) ? 2u : ((m >= 2u) ? 1u : 0u);   // the top set bit of m
        return (s << 15) | ((118u + f) << 7) | ((m - (1u << f)) << (7 - f));
    }
    return (s << 15) | ((120u + e) << 7) | (m << 4);         // (1 + m/8) * 2^(e-7)
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2, decoded through integers
__device__ __forceinline__ unsigned e4m3x2_bf16x2_scalar(unsigned x) {
    const unsigned v = x & 0xFFFFu;
    return (e4m3_bf16(v >> 8) << 16) | e4m3_bf16(v & 0xFFu);
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
    unsigned f[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_CVT_BF16X2_NARROW && __CUDA_ARCH__ >= 1200
    unsigned h;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#elif __CUDA_ARCH__ >= 890
    return e4m3x2_bf16x2_via_f16(x);
#else
    return e4m3x2_bf16x2_scalar(x);    // the f16 cvt needs 8.9; the integer decode gives the same bits
#endif
}

/// one E2M1 code as exact bf16 bits: sign bit 3, magnitude code 0..7 (0, .5, 1, 1.5, 2, 3, 4, 6)
__device__ __forceinline__ unsigned e2m1_bf16(unsigned code) {
    static const unsigned short mag[8] = {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0};
    return (unsigned) mag[code & 7u] | ((code & 8u) << 12);
}

/// two E2M1 codes (the low nibble the lower half) as bf16x2, decoded through the exact table
__device__ __forceinline__ unsigned e2m1x2_bf16x2_scalar(unsigned x) {
    return (e2m1_bf16((x >> 4) & 15u) << 16) | e2m1_bf16(x & 15u);
}

/// bf16x2 multiply rounded once, below the compute capability whose instruction does it (the halves multiply in f32)
__device__ __forceinline__ unsigned bf16x2_mul_rn(unsigned a, unsigned b) {
#if __CUDA_ARCH__ >= 900
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
#else
    const float ah = __int_as_float((int) (a & 0xffff0000u));
    const float al = __int_as_float((int) (a << 16));
    const float bh = __int_as_float((int) (b & 0xffff0000u));
    const float bl = __int_as_float((int) (b << 16));
    unsigned d;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(ah * bh), "f"(al * bl));
    return d;
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if BASALT_CVT_BF16X2_NARROW && __CUDA_ARCH__ >= 1200
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    unsigned t[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned byte = (w >> (8 * i)) & 0xffu;
        t[i] = e2m1x2_bf16x2_scalar(byte);
        h[i] = bf16x2_mul_rn(t[i], sc);
    }
#endif
}

}  // namespace basalt::kernels
