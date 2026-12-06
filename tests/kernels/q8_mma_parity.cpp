// tests/kernels/q8_mma_parity.cpp - the Q8 x BF16 window product (q8_mma.cu) against the host's double sum: the DFlash 2
// drafter's shapes at the token counts of every path each table takes, the partial-tile rows that take the tensor-core
// tiles at any T, and three segments in one launch.  The sliced tiles keep the codes exact in bf16 and apply each group's
// scale to its f32 partial, so they match the reference to its accumulation; the tensor-core tiles widen code x scale to
// bf16 first, so the reference sits within that rounding of the weights there, as the Q8 window product's does.  Exit 77
// without a GPU.
#include "basalt/kernels/q8_mma.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace qm = basalt::kernels::q8mma;

namespace {

std::mt19937 rng(11);
int fails = 0;

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        ++fails;
    }
}

uint16_t bf16_of(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// One matrix's bytes: the int8 codes [rows][K], then the fp16 group scales [rows][K / 32] -- the layout dflash2's gemm
// names, the scales' pointer the codes' end.
struct Plane {
    std::vector<uint8_t> bytes;
    int64_t rows = 0, K = 0;
    const uint8_t* codes() const { return bytes.data(); }
    const uint8_t* scales() const { return bytes.data() + (size_t) rows * K; }
};

Plane make_plane(int64_t rows, int64_t K) {
    Plane p{{}, rows, K};
    p.bytes.resize((size_t) rows * K + (size_t) rows * (K / 32) * 2);
    for (size_t i = 0; i < (size_t) rows * K; ++i) p.bytes[i] = (uint8_t) (int8_t) (rng() % 255 - 127);
    std::normal_distribution<float> nd;
    for (size_t i = (size_t) rows * K; i < p.bytes.size(); i += 2) {
        const uint16_t d = __half_as_ushort(__float2half(0.01f * (1.0f + 0.5f * nd(rng))));
        p.bytes[i] = (uint8_t) d;
        p.bytes[i + 1] = (uint8_t) (d >> 8);
    }
    return p;
}

struct Case {
    qm::Table table;
    int64_t K;
    std::vector<int64_t> rows;   // one to kMaxSegs segments
    int T;
    const char* name;
};

// the case list: each table's sliced and tensor-core paths at DFlash 2's widths (K 2048 for q/kv/conv and the gate/up
// pair, 4096 and 6144 for o and down, 10240 for the taps' fc), the token counts the tables take, and the 250-row
// matrix whose partial tile takes the tensor-core tiles at any T
const Case kCases[] = {
    {qm::Table::Split, 2048, {2048, 256, 512}, 1, "split qkv T=1"},
    {qm::Table::Split, 2048, {2048, 256, 512}, 4, "split qkv T=4"},
    {qm::Table::Split, 2048, {2048, 256, 512}, 8, "split qkv T=8"},
    {qm::Table::Split, 2048, {2048, 256, 512}, 16, "split qkv T=16"},
    {qm::Table::Split, 2048, {2048, 256, 512}, 32, "split qkv T=32"},
    {qm::Table::Split, 2048, {6144}, 97, "split 6144 T=97"},
    {qm::Table::Split, 2048, {6144}, 200, "split 6144 T=200"},
    {qm::Table::Split, 2048, {250}, 8, "split 250 T=8 (partial tiles)"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 4, "swiglu 6144x2 T=4"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 8, "swiglu 6144x2 T=8"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 16, "swiglu 6144x2 T=16"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 24, "swiglu 6144x2 T=24"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 32, "swiglu 6144x2 T=32"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 49, "swiglu 6144x2 T=49"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 81, "swiglu 6144x2 T=81"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 129, "swiglu 6144x2 T=129"},
    {qm::Table::Projection, 6144, {2048}, 8, "proj down 2048x6144 T=8"},
    {qm::Table::Projection, 6144, {2048}, 24, "proj down 2048x6144 T=24"},
    {qm::Table::Projection, 6144, {2048}, 40, "proj down 2048x6144 T=40"},
    {qm::Table::Projection, 6144, {2048}, 48, "proj down 2048x6144 T=48"},
    {qm::Table::Projection, 4096, {2048}, 8, "proj o 2048x4096 T=8"},
    {qm::Table::Projection, 4096, {2048}, 12, "proj o 2048x4096 T=12"},
    {qm::Table::Projection, 4096, {2048}, 32, "proj o 2048x4096 T=32"},
    {qm::Table::Projection, 4096, {2048}, 48, "proj o 2048x4096 T=48"},
    {qm::Table::Projection, 6144, {2048}, 89, "proj down 2048x6144 T=89"},
    {qm::Table::Projection, 6144, {2048}, 100, "proj down 2048x6144 T=100"},
    {qm::Table::Fc, 10240, {2048}, 4, "fc 2048x10240 T=4"},
    {qm::Table::Fc, 10240, {2048}, 8, "fc 2048x10240 T=8"},
    {qm::Table::Fc, 10240, {2048}, 16, "fc 2048x10240 T=16"},
    {qm::Table::Fc, 10240, {2048}, 32, "fc 2048x10240 T=32"},
    {qm::Table::Fc, 10240, {2048}, 48, "fc 2048x10240 T=48"},
    {qm::Table::Fc, 10240, {2048}, 49, "fc 2048x10240 T=49"},
    {qm::Table::Fc, 10240, {2048}, 257, "fc 2048x10240 T=257"},
};

const Case kBench[] = {
    {qm::Table::Split, 2048, {6144}, 8, "split 6144"},
    {qm::Table::Split, 2048, {6144}, 32, "split 6144"},
    {qm::Table::Split, 2048, {6144}, 128, "split 6144"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 8, "swiglu 6144x2"},
    {qm::Table::SwiGLU, 2048, {6144, 6144}, 64, "swiglu 6144x2"},
    {qm::Table::Projection, 6144, {2048}, 8, "proj down 2048x6144"},
    {qm::Table::Projection, 6144, {2048}, 48, "proj down 2048x6144"},
    {qm::Table::Projection, 6144, {2048}, 100, "proj down 2048x6144"},
    {qm::Table::Fc, 10240, {2048}, 8, "fc 2048x10240"},
    {qm::Table::Fc, 10240, {2048}, 48, "fc 2048x10240"},
    {qm::Table::Fc, 10240, {2048}, 256, "fc 2048x10240"},
};

// the case's planes, activations and outputs on the device; the caller frees
struct Runs {
    std::vector<uint8_t*> plane;
    uint16_t* x = nullptr;
    std::vector<float*> y;
    std::vector<qm::Seg> segs;
};

Runs upload(const Case& c, const std::vector<Plane>& planes, const std::vector<uint16_t>& x, bool nan_y) {
    Runs r;
    r.segs.resize(c.rows.size());
    for (size_t i = 0; i < c.rows.size(); ++i) {
        void* p = nullptr;
        cudaMalloc(&p, planes[i].bytes.size());
        cudaMemcpy(p, planes[i].bytes.data(), planes[i].bytes.size(), cudaMemcpyHostToDevice);
        r.plane.push_back((uint8_t*) p);
        r.segs[i] = {(const uint8_t*) p, (const uint8_t*) p + (size_t) c.rows[i] * c.K, (int) c.rows[i], nullptr, c.rows[i]};
        float* y = nullptr;
        cudaMalloc(&y, (size_t) c.T * c.rows[i] * 4);
        if (nan_y) cudaMemset(y, 0x7f, (size_t) c.T * c.rows[i] * 4);   // NaN: an unwritten row reads as one
        r.y.push_back(y);
        r.segs[i].y = y;
    }
    cudaMalloc(&r.x, (size_t) c.T * c.K * 2);
    cudaMemcpy(r.x, x.data(), (size_t) c.T * c.K * 2, cudaMemcpyHostToDevice);
    return r;
}

void free_runs(Runs& r) {
    for (auto p : r.plane) cudaFree(p);
    for (auto y : r.y) cudaFree(y);
    cudaFree(r.x);
}

void parity(const Case& c) {
    if (!qm::takes(c.table, c.K, c.T)) {
        std::printf("%-40s takes() refuses it -- case list drift  FAIL\n", c.name);
        ++fails;
        return;
    }
    std::vector<Plane> planes;
    for (auto rows : c.rows) planes.push_back(make_plane(rows, c.K));
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<uint16_t> x((size_t) c.T * c.K);
    for (auto& v : x) v = bf16_of(nd(rng));
    Runs r = upload(c, planes, x, true);
    qm::run(c.table, r.segs.data(), (int) r.segs.size(), c.K, r.x, c.T, nullptr);
    ck(c.name);
    std::vector<int> ts;   // the tokens checked: a step through the window and its last
    for (int t = 0; t < c.T; t += std::max(1, c.T / 16)) ts.push_back(t);
    if (ts.empty() || ts.back() != c.T - 1) ts.push_back(c.T - 1);
    bool finite = true;
    double worst = 0;
    for (size_t s = 0; s < planes.size(); ++s) {
        const Plane& p = planes[s];
        std::vector<float> y((size_t) c.T * c.rows[s]);
        for (int t : ts) {
            cudaMemcpy(y.data() + (size_t) t * c.rows[s], r.y[s] + (size_t) t * c.rows[s],
                       (size_t) c.rows[s] * 4, cudaMemcpyDeviceToHost);
            for (int64_t row = 0; row < c.rows[s]; row += 7) {
                double sum = 0, sa = 0;
                for (int64_t k = 0; k < c.K; ++k) {
                    uint16_t sb;
                    std::memcpy(&sb, p.scales() + ((size_t) row * (c.K / 32) + k / 32) * 2, 2);
                    const double w = (double) (int8_t) p.codes()[(size_t) row * c.K + k] *
                                     (double) __half2float(__ushort_as_half(sb));
                    sum += w * bf16f(x[(size_t) t * c.K + k]);
                    sa += std::fabs(w * bf16f(x[(size_t) t * c.K + k]));
                }
                const double got = y[(size_t) t * c.rows[s] + row];
                finite = finite && std::isfinite(got);
                worst = std::max(worst, std::fabs(got - sum) / std::max(sa, 1e-30));
            }
        }
    }
    const bool ok = worst < 1e-2 && finite;   // the tensor-core tiles round each weight to bf16 (code x fp16 scale); NaN would mean an unwritten row
    std::printf("%-40s vs double (bf16 weights): %.3g%s\n", c.name, worst, ok ? "" : "  FAIL");
    if (!ok) ++fails;
    free_runs(r);
}

void bench(const Case& c) {
    std::vector<Plane> planes;
    for (auto rows : c.rows) planes.push_back(make_plane(rows, c.K));
    std::vector<uint16_t> x((size_t) c.T * c.K, bf16_of(0.5f));
    Runs r = upload(c, planes, x, false);
    size_t per = 0;
    double flops = 0;
    for (auto rows : c.rows) {
        per += (size_t) rows * c.K + (size_t) rows * (c.K / 32) * 2;
        flops += 2.0 * c.T * rows * c.K;
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int i = 0; i < 3; ++i) qm::run(c.table, r.segs.data(), (int) r.segs.size(), c.K, r.x, c.T, nullptr);
    const int n = 30;
    cudaEventRecord(e0);
    for (int i = 0; i < n; ++i) qm::run(c.table, r.segs.data(), (int) r.segs.size(), c.K, r.x, c.T, nullptr);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1000.0 * ms / n;
    char nm[80];
    std::snprintf(nm, sizeof nm, "%s T=%d", c.name, c.T);
    std::printf("%-24s %6.1f MB  %7.1f us (%6.0f GB/s, %5.1f TFLOPS)\n", nm, per / 1e6, us, per / us / 1e3, flops / us / 1e6);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    free_runs(r);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        for (const Case& c : kBench) bench(c);
        return 0;
    }
    for (const Case& c : kCases) parity(c);
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
