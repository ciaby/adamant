// tests/models/museglimmer_gguf/rope_parity.cpp - attn_prep's interleaved (ggml NORM) RoPE, the weightless q/k norms and
// the fp16 k/v cache writes against a CPU reference. Needs a GPU; exits 77 without one.
#include "models/museglimmer_gguf/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace basalt::models::museglimmer_gguf;

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    fails += !ok;
}

float table_pair_cos(const float* tab, int H, int pos, int k, bool hi) {
    const float* row = hi ? tab + (size_t) (pos >> 8) * H * 2 : tab + (size_t) (pos & 255) * H * 2;
    return row[2 * k];
}
float table_pair_sin(const float* tab, int H, int pos, int k, bool hi) {
    const float* row = hi ? tab + (size_t) (pos >> 8) * H * 2 : tab + (size_t) (pos & 255) * H * 2;
    return row[2 * k + 1];
}

void case_run(int pos, int rot) {
    constexpr int HD = kHeadDim, H = HD / 2;
    constexpr int KV = 1;
    const float eps = 1e-5f, q_scale = 3.87f / std::sqrt((float) HD);
    std::vector<float> q(HD), k(HD), v(HD);
    for (int i = 0; i < HD; ++i) {
        q[(size_t) i] = std::sin(i * 0.37f) + 0.25f * std::cos(i * 0.11f);
        k[(size_t) i] = std::cos(i * 0.23f) - 0.1f * std::sin(i * 0.71f);
        v[(size_t) i] = 0.05f * (float) (i - 64);
    }
    std::vector<float> lo((size_t) 256 * HD), hi((size_t) ((pos + 255) / 256) * HD);
    rope_tables(HD, rot, 500000.0, pos + 1, lo.data(), hi.data());

    float *dq, *dk, *dv, *dout, *dlo, *dhi;
    int32_t* dpos;
    void *cache_k, *cache_v;
    const uint64_t cell = (uint64_t) kv_cell_bytes(KvType::F16, KV, HD);
    const int64_t cap = 512;
    cudaMalloc(&dq, HD * 4), cudaMalloc(&dk, HD * 4), cudaMalloc(&dv, HD * 4);
    cudaMalloc(&dout, HD * 4), cudaMalloc(&dpos, 4);
    cudaMalloc(&dlo, lo.size() * 4), cudaMalloc(&dhi, hi.size() * 4);
    cudaMalloc(&cache_k, (size_t) (cap * cell)), cudaMalloc(&cache_v, (size_t) (cap * cell));
    cudaMemcpy(dq, q.data(), HD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, k.data(), HD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, v.data(), HD * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dpos, &pos, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dlo, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dhi, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(cache_k, 0, (size_t) (cap * cell));
    cudaMemset(cache_v, 0, (size_t) (cap * cell));

    Prep p;
    p.q = dq, p.k = dk, p.v = dv, p.ldq = p.ldk = p.ldv = HD;
    p.pos = dpos, p.q_scale = q_scale, p.rope = {dlo, dhi}, p.eps = eps;
    p.sh.n_head = 1, p.sh.n_kv = KV, p.sh.hd = HD, p.sh.rot = rot, p.sh.window = 0;
    p.kv_type = KvType::F16;
    p.q_out = dout;
    p.kv.c[0] = {cache_k, cache_v, cap, 0, 0};
    attn_prep(p, 1, nullptr);
    cudaDeviceSynchronize();

    std::vector<float> got_q(HD);
    std::vector<__half> got_k(HD), got_v(HD);
    cudaMemcpy(got_q.data(), dout, HD * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_k.data(), (const __half*) cache_k + (size_t) pos * KV * HD, HD * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_v.data(), (const __half*) cache_v + (size_t) pos * KV * HD, HD * 2, cudaMemcpyDeviceToHost);

    auto norm = [&](const std::vector<float>& x) {
        double ss = 0;
        for (float f : x) ss += (double) f * f;
        return (float) (1.0 / std::sqrt(ss / HD + eps));
    };
    const float iq = norm(q) * q_scale, ik = norm(k);
    auto rot_pair = [&](float x0, float x1, int pair, float& y0, float& y1) {
        float c = 1.f, s = 0.f;
        if (pair < rot) {
            const float ac = table_pair_cos(hi.data(), H, pos, pair, true), as = table_pair_sin(hi.data(), H, pos, pair, true);
            const float bc = table_pair_cos(lo.data(), H, pos, pair, false), bs = table_pair_sin(lo.data(), H, pos, pair, false);
            c = ac * bc - as * bs;
            s = as * bc + ac * bs;
        }
        y0 = x0 * c - x1 * s;
        y1 = x1 * c + x0 * s;
    };
    float max_q = 0, max_k = 0, max_v = 0;
    for (int pair = 0; pair < H; ++pair) {
        const int i = 2 * pair, j = i + 1;
        float eq0, eq1, ek0, ek1;
        rot_pair(q[(size_t) i] * iq, q[(size_t) j] * iq, pair, eq0, eq1);
        rot_pair(k[(size_t) i] * ik, k[(size_t) j] * ik, pair, ek0, ek1);
        max_q = std::fmax(max_q, std::fmax(std::fabs(got_q[(size_t) i] - eq0), std::fabs(got_q[(size_t) j] - eq1)));
        max_k = std::fmax(max_k, std::fmax(std::fabs(__half2float(got_k[(size_t) i]) - __half2float(__float2half_rn(ek0))),
                                           std::fabs(__half2float(got_k[(size_t) j]) - __half2float(__float2half_rn(ek1)))));
        max_v = std::fmax(max_v, std::fmax(std::fabs(__half2float(got_v[(size_t) i]) - __half2float(__float2half_rn(v[(size_t) i]))),
                                           std::fabs(__half2float(got_v[(size_t) j]) - __half2float(__float2half_rn(v[(size_t) j])))));
    }
    std::printf("pos %d rot %d: q max err %.3g, k max err %.3g, v max err %.3g\n", pos, rot, max_q, max_k, max_v);
    check(max_q < 2e-5f, "q is normed, scaled and rotated in the interleaved (ggml NORM) layout");
    check(max_k < 2e-4f, "k is normed and rotated in the interleaved (ggml NORM) layout");
    check(max_v == 0.f, "v is written to the fp16 cache as projected");

    cudaFree(dq), cudaFree(dk), cudaFree(dv), cudaFree(dout), cudaFree(dpos), cudaFree(dlo), cudaFree(dhi);
    cudaFree(cache_k), cudaFree(cache_v);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    case_run(5, kHeadDim / 2);
    case_run(300, kHeadDim / 2);
    case_run(300, 0);
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails ? 1 : 0;
}
