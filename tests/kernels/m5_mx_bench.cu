// tests/kernels/m5_mx_bench.cu - Mistral 5 Nano's dense MXFP8 products (native_mxfp8_mmvq): each shape over enough
// distinct copies to stay L2-cold, replayed as one graph; the time a call, the weights' GB/s and an FNV hash of the
// outputs (the bits two builds must share). --cols N runs the shapes at N activation columns -- the prompt path's
// widths -- adding the sliced quantize's own line and the product's TFLOP/s; there the copies share one output buffer
// and the hash covers its first 1 Mi floats. Each shape's weights and inputs are seeded on their own, so a shape's
// hash is comparable across widths and across builds.
//
//     build/m5_mx_bench [iters] [n_out n_in ...] [--cols N]   (default: the decode's shapes, one column)
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace K = basalt::kernels;

// The card's read bandwidth: a grid-stride sum of 16-byte loads (the floor the GEMVs are held to)
__global__ void read_kernel(const uint4* __restrict__ p, size_t n, unsigned* __restrict__ out) {
    unsigned a = 0;
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = __ldcs(p + i);
        a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x12345678u) *out = a;
}

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int iters = argc > 1 ? std::atoi(argv[1]) : 20;
    int cols = 1;
    std::vector<std::pair<int, int>> shapes;
    for (int i = 2; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cols") == 0 && i + 1 < argc) {
            cols = std::atoi(argv[++i]);
            continue;
        }
        if (i + 1 < argc) {
            shapes.push_back({std::atoi(argv[i]), std::atoi(argv[i + 1])});
            ++i;
        }
    }
    if (shapes.empty())   // gdp in, the 3072-row outs (K 4096, 3072, 12288), shared up, dense up, qkv, idx_q
        shapes = {{18432, 3072}, {3072, 4096}, {3072, 3072}, {3072, 12288}, {4096, 3072}, {12288, 3072}, {4608, 3072},
                  {512, 3072}};
    {
        const size_t bytes = (size_t) 1 << 30;
        uint4* p = nullptr;
        unsigned* o = nullptr;
        CK(cudaMalloc(&p, bytes));
        CK(cudaMalloc(&o, 4));
        CK(cudaMemset(p, 1, bytes));
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        for (int per : {4, 8}) {
            read_kernel<<<sms * per, 256>>>(p, bytes / 16, o);
            cudaEventRecord(a);
            for (int i = 0; i < 10; ++i) read_kernel<<<sms * per, 256>>>(p, bytes / 16, o);
            cudaEventRecord(b);
            CK(cudaEventSynchronize(b));
            float ms = 0.f;
            cudaEventElapsedTime(&ms, a, b);
            std::printf("read bandwidth (%d blocks an SM): %.1f GB/s\n", per, 10.0 * bytes / (ms * 1e-3) / 1e9);
        }
        cudaFree(p);
        cudaFree(o);
    }
    for (size_t si = 0; si < shapes.size(); ++si) {
        const auto [n_out, n_in] = shapes[si];
        std::mt19937 rng(7 + (uint32_t) si);   // per shape: a shape's weights do not depend on the widths run before it
        const size_t wb = (size_t) n_out * (n_in / 128) * 132;
        const int copies = (int) std::max<size_t>(2, (400u << 20) / wb);
        std::vector<uint8_t> hw(wb);
        uint8_t* dw = nullptr;
        CK(cudaMalloc(&dw, wb * copies));
        for (int c = 0; c < copies; ++c) {
            for (size_t i = 0; i < wb; ++i)   // 4 UE8M0 scales near 2^0, then E4M3 codes without NaN
                hw[i] = i % 132 < 4 ? (uint8_t) (118 + rng() % 12) : (uint8_t) (rng() & 0xF6);
            CK(cudaMemcpy(dw + wb * c, hw.data(), wb, cudaMemcpyHostToDevice));
        }
        std::vector<float> hx((size_t) cols * n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (float& v : hx) v = nd(rng);
        float *dx = nullptr, *dy = nullptr;
        void* dq = nullptr;
        CK(cudaMalloc(&dx, (size_t) cols * n_in * 4));
        CK(cudaMalloc(&dq, (size_t) cols * K::native_q8_1_bytes(n_in, 1)));
        const size_t dy_step = cols > 1 ? 0 : (size_t) n_out;   // prompt widths share one output: the weights stay distinct
        CK(cudaMalloc(&dy, ((size_t) cols * n_out + dy_step * (copies - 1)) * 4));
        CK(cudaMemcpy(dx, hx.data(), (size_t) cols * n_in * 4, cudaMemcpyHostToDevice));
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        // The quantizer takes 320 columns at most: the engine's sliced loop, over the same strides.
        const size_t qcol = K::native_q8_1_bytes(n_in, 1);
        const auto quant_all = [&] {
            if (cols <= 320) {
                K::native_quantize_q8_1(dx, dq, n_in, cols, s);
                return;
            }
            for (int c0 = 0; c0 < cols; c0 += 320)
                K::native_quantize_q8_1(dx + (size_t) c0 * n_in, (uint8_t*) dq + (size_t) c0 * qcol, n_in, std::min(cols - c0, 320), s);
        };
        quant_all();
        CK(cudaStreamSynchronize(s));
        if (cols > 1) {
            const int qreps = 5;
            cudaEvent_t qa, qb;
            cudaEventCreate(&qa);
            cudaEventCreate(&qb);
            cudaEventRecord(qa, s);
            for (int i = 0; i < qreps; ++i) quant_all();
            cudaEventRecord(qb, s);
            CK(cudaEventSynchronize(qb));
            float qms = 0.f;
            cudaEventElapsedTime(&qms, qa, qb);
            const double qus = qms * 1e3 / qreps;
            std::printf("quantize [%5d x %5d] %8.2f us  %7.1f GB/s  (%d launches)\n", cols, n_in, qus,
                        (double) cols * n_in * (4.0 + 36.0 / 32.0) / qus / 1e3, (cols + 319) / 320);
            cudaEventDestroy(qa);
            cudaEventDestroy(qb);
        }
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
        for (int c = 0; c < copies; ++c) K::native_mxfp8_mmvq(dw + wb * c, dq, dy + dy_step * c, n_in, n_out, cols, s);
        CK(cudaStreamEndCapture(s, &g));
        cudaGraphExec_t ge;
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaEventRecord(a, s);
        for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, s);
        cudaEventRecord(b, s);
        CK(cudaEventSynchronize(b));
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        const double us = ms * 1e3 / ((double) iters * copies);
        const size_t hcap = cols > 1 ? std::min((size_t) cols * n_out, (size_t) 1 << 20) : (size_t) n_out * copies;
        std::vector<uint32_t> hy(hcap);
        CK(cudaMemcpy(hy.data(), dy, hcap * 4, cudaMemcpyDeviceToHost));
        uint64_t hash = 1469598103934665603ull;
        for (uint32_t v : hy) hash = (hash ^ v) * 1099511628211ull;
        if (cols > 1)
            std::printf("[%6d x %5d x %5d] %8.2f us a call  %7.1f GB/s  %6.2f TFLOP/s  (%d copies)  fnv %016llx\n", n_out, n_in, cols,
                        us, wb / us / 1e3, 2.0 * n_out * n_in * cols / us / 1e6, copies, (unsigned long long) hash);
        else
            std::printf("[%6d x %5d] %8.2f us a call  %7.1f GB/s  (%d copies)  fnv %016llx\n", n_out, n_in, us, wb / us / 1e3, copies,
                        (unsigned long long) hash);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        cudaStreamDestroy(s);
        cudaFree(dw); cudaFree(dx); cudaFree(dq); cudaFree(dy);
    }
    return 0;
}
