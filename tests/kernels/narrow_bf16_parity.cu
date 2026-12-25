// tests/kernels/narrow_bf16_parity.cu - the FP8 E4M3 and FP4 E2M1 conversions to bf16x2 (basalt/kernels/narrow_bf16.cuh)
// against the other routes and the host's values: every pair of E4M3 bytes, and every E2M1 byte at every UE4M3 scale byte
// in each byte of the word, bit for bit, NaNs included (their bits against the other routes; the host only says NaN).
// The dispatcher picks a route per card: the direct cvt (CUDA 13.2+ and compute capability 12.0), the f16 route (8.9+),
// the integer decode (earlier).  Each card compares the routes it can run -- 12.0+ checks the direct cvt against the f16
// route and the integer decode, 8.9 the f16 route against the integer decode, earlier cards the integer decode against
// the host.  E2M1's cvts exist on 12.0 alone; below it the codes decode through the exact table, compared against the
// host here on 8.9+.  Exit 77 without a GPU.
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/narrow_bf16.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace bk = basalt::kernels;

namespace {

constexpr int kN = 1 << 16;

// i: two E4M3 bytes; the dispatcher's route and the integer decode always, the f16 route on 8.9+
__global__ void e4m3(unsigned* got, unsigned* scalar, unsigned* alt) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    got[i] = bk::e4m3x2_bf16x2(i);
    scalar[i] = bk::e4m3x2_bf16x2_scalar(i);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    alt[i] = bk::e4m3x2_bf16x2_via_f16(i);
#endif
}

// the word for i: byte k is the low byte of i plus 37 k, so every byte position sees all 256 values; the high byte of i
// is the UE4M3 scale
__host__ __device__ unsigned e2m1_word(unsigned i) {
    unsigned w = 0;
    for (int k = 0; k < 4; ++k) w |= ((i + 37u * k) & 0xffu) << (8 * k);
    return w;
}

__global__ void e2m1(unsigned* got, unsigned* alt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned s = i >> 8;
    const unsigned sc = bk::e4m3x2_bf16x2(s | (s << 8));
    const unsigned w = e2m1_word(i);
    unsigned h[4];
    bk::e2m1x8_bf16x2_scaled(w, sc, h);
    for (int k = 0; k < 4; ++k) {
        const unsigned byte = (w >> (8 * k)) & 0xffu;
        got[4 * i + k] = h[k];
        alt[4 * i + k] = bk::bf16x2_mul_rn(bk::e2m1x2_bf16x2_scalar(byte), sc);
    }
#endif
}


__global__ void kv4_decode(unsigned* got) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint4 v = bk::kv4_decode8(e2m1_word(i), i >> 8);
    got[4 * i + 0] = v.x;
    got[4 * i + 1] = v.y;
    got[4 * i + 2] = v.z;
    got[4 * i + 3] = v.w;
}

float e4m3f(unsigned b) {
    __nv_fp8_e4m3 v;
    const uint8_t u = (uint8_t) b;
    std::memcpy(&v, &u, 1);
    return (float) v;
}
float e2m1f(unsigned n) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (n & 8) ? -mag[n & 7] : mag[n & 7];
}
bool bf16_nan(unsigned h) { return (h & 0x7f80u) == 0x7f80u && (h & 0x7fu); }
// the bf16 bits of v, which bf16 holds exactly
unsigned bf16_of(float v) {
    unsigned u;
    std::memcpy(&u, &v, 4);
    return u >> 16;
}

int fails = 0;
// one half: every route's bits equal, and the host's value (a NaN only as a NaN)
void check(const char* what, unsigned in, int half, unsigned got, unsigned scalar, unsigned alt, float want) {
    const unsigned g = (got >> (16 * half)) & 0xffffu, s = (scalar >> (16 * half)) & 0xffffu,
                   a = (alt >> (16 * half)) & 0xffffu;
    const bool ok = g == s && g == a && (want != want ? bf16_nan(g) : g == bf16_of(want));
    if (!ok && fails++ < 8)
        std::printf("FAIL %s input 0x%x half %d: dispatcher 0x%04x, integer 0x%04x, f16 0x%04x, host 0x%04x\n", what, in,
                    half, g, s, a, bf16_of(want));
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) != cudaSuccess)
        return 77;
    const int cc = major * 10 + minor;
    unsigned *got, *scalar, *alt;
    if (cudaMalloc(&got, 4 * kN * sizeof(unsigned)) != cudaSuccess ||
        cudaMalloc(&scalar, 4 * kN * sizeof(unsigned)) != cudaSuccess ||
        cudaMalloc(&alt, 4 * kN * sizeof(unsigned)) != cudaSuccess)
        return 77;
    std::vector<unsigned> g(4 * kN), s(4 * kN), a(4 * kN);

    e4m3<<<kN / 256, 256>>>(got, scalar, alt);
    if (cudaMemcpy(g.data(), got, kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(s.data(), scalar, kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: e4m3 kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    // below 8.9 the f16 route does not exist: the card never writes alt, and the comparison passes it the dispatcher's
    const bool f16_route = cc >= 89;
    if (f16_route && cudaMemcpy(a.data(), alt, kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: e4m3 kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    for (unsigned i = 0; i < kN; ++i)
        for (int half = 0; half < 2; ++half)
            check("e4m3x2", i, half, g[i], s[i], f16_route ? a[i] : g[i], e4m3f(i >> (8 * half)));
    std::printf("e4m3x2: NaN 0x7f -> 0x%04x, 0xff -> 0x%04x\n", g[0x7f] & 0xffffu, g[0xff] & 0xffffu);

    if (cc >= 89) {
        e2m1<<<kN / 256, 256>>>(got, alt);
        if (cudaMemcpy(g.data(), got, 4 * kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(a.data(), alt, 4 * kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::printf("FAIL: e2m1 kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
            return 1;
        }
        for (unsigned i = 0; i < kN; ++i) {
            const float sc = e4m3f(i >> 8);
            const unsigned w = e2m1_word(i);
            for (int k = 0; k < 4; ++k)
                for (int half = 0; half < 2; ++half)
                    check("e2m1x8 scaled", i, half, g[4 * i + k], g[4 * i + k], a[4 * i + k],
                          e2m1f(w >> (8 * k + 4 * half)) * sc);
        }
    } else {
        std::printf("e2m1x8: skipped, the table decode is compute capability 8.9's (this is %d.%d)\n", major, minor);
    }

    kv4_decode<<<kN / 256, 256>>>(got);
    if (cudaMemcpy(g.data(), got, 4 * kN * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: kv4_decode kernel: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    for (unsigned i = 0; i < kN; ++i) {
        const float sc = e4m3f(i >> 8);
        const unsigned w = e2m1_word(i);
        for (int k = 0; k < 4; ++k)
            for (int half = 0; half < 2; ++half) {
                const unsigned gh = (g[4 * i + k] >> (16 * half)) & 0xffffu;
                const float want = e2m1f(w >> (8 * k + 4 * half)) * sc;
                const bool ok = want != want ? ((gh & 0x7c00u) == 0x7c00u && (gh & 0x03ffu) != 0)
                                             : gh == __half_as_ushort(__float2half_rn(want));
                if (!ok && fails++ < 8)
                    std::printf("FAIL kv4_decode8 input 0x%x k %d half %d: got 0x%04x, host 0x%04x\n", i, k, half, gh,
                                (unsigned) __half_as_ushort(__float2half_rn(want)));
            }
    }

    std::printf("%s (cc %d.%d, %s; kv4_decode %s): %d failures\n", fails ? "FAIL" : "OK", major, minor,
                BASALT_CVT_BF16X2_NARROW && cc >= 120 ? "the direct cvt against the f16 and integer routes"
                : cc >= 89                            ? "the f16 route against the integer route"
                                                      : "the integer route against the host",
                BASALT_CVT_BF16X2_NARROW ? "the direct cvt against the f16 route" : "the f16 route on both sides",
                fails);
    return fails ? 1 : 0;
}