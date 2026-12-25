// tests/models/museglimmer_gguf/smoke_test.cpp - a tiny GGUF-quantized Muse Glimmer pack through the Ada-only path:
// prompt chunks crossing the internal block, ring wrap, and a decode window for each KV format. Needs a pack argument and
// a GPU; exits 77 without either.
#include "models/museglimmer_gguf/adapter.hpp"
#include "models/museglimmer_gguf/model.hpp"

#include "basalt/model/adapter.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer_gguf;

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_GGUF_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int ndev = 0;
    if (pack.empty() || cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("skip: no GGUF-quantized Muse Glimmer pack or no GPU\n");
        return 77;
    }
    int fails = 0;
    for (const char* kv : {"fp16", "fp8", "int8", "nvfp4"}) {
        const auto a = mg::make_adapter();
        model::LoadRequest req;
        req.paths = {pack};
        req.max_context = 1024;
        req.sessions = 1;
        req.kv = kv;
        model::Started started;
        const model::Result st = a->start(req, started);
        if (!st.ok()) {
            std::printf("FAIL start %s: %s\n", kv, st.message.c_str());
            ++fails;
            continue;
        }
        if (const auto* m = dynamic_cast<const mg::MuseGgufModel*>(started.model.get())) {
            const uint64_t emb = m->embedding_bytes();
            const bool accounting = emb > 0 && m->gpu_weight_bytes() + m->host_embedding_bytes() == m->weight_bytes() + emb &&
                                    (m->embedding_in_ram() ? m->host_embedding_bytes() == emb : m->host_embedding_bytes() == 0);
            if (!accounting) {
                std::printf("FAIL embedding accounting %s\n", kv);
                ++fails;
            }
            if (std::string(kv) == "fp16")
                std::printf("  embedding: %.2f MiB in %s\n", (double) emb / (1024.0 * 1024.0),
                            m->embedding_in_ram() ? "mapped host RAM" : "VRAM fallback");
        }
        model::ModelSession& s = *started.sessions.front();
        if (const model::Result e = s.prepare(); !e.ok()) {
            std::printf("FAIL prepare %s: %s\n", kv, e.message.c_str());
            ++fails;
            continue;
        }
        std::vector<int32_t> text(100);
        for (size_t i = 0; i < text.size(); ++i) text[i] = (int32_t) (1 + i % 60);
        model::PrefillRequest pr;
        pr.tokens = text.data();
        pr.n_tokens = (int) text.size();
        pr.pos = 0;
        const model::Result pe = s.prefill_chunk(pr);
        if (!pe.ok()) {
            std::printf("FAIL prefill %s: %s\n", kv, pe.message.c_str());
            ++fails;
            continue;
        }
        int32_t tok = 3, next = -1;
        std::vector<float> logits(started.model->desc().n_vocab);
        model::DecodeRequest dr;
        dr.tokens = &tok;
        dr.n_tokens = 1;
        dr.pos = (int64_t) text.size();
        dr.next_token = &next;
        dr.logits = logits.data();
        const model::Result de = s.decode_window(dr);
        if (!de.ok()) {
            std::printf("FAIL decode %s: %s\n", kv, de.message.c_str());
            ++fails;
            continue;
        }
        bool finite = true;
        for (float v : logits) finite &= std::isfinite(v);
        const bool ok = finite && next >= 0 && next < (int) logits.size();
        std::printf("%s %s: next %d, logits finite %s\n", ok ? "ok  " : "FAIL", kv, next, finite ? "yes" : "no");
        if (!ok) ++fails;
    }
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails ? 1 : 0;
}
