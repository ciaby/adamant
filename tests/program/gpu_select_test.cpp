// tests/program/gpu_select_test.cpp - the gpu, gpu-mode and gpu-share settings over fake card tables: the parse, the
// choice on Ada and Ampere cards, the refusals and the modes.
#include "basalt/program/gpu_select.hpp"

#include "basalt/cuda_target.hpp"
#include "basalt/platform/process.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace basalt::program;

static int g_fail = 0;
#define CHECK(c)                                                                                      \
    do {                                                                                              \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; }              \
    } while (0)
#define CHECK_STR(got, want)                                                                          \
    do {                                                                                              \
        const std::string g_ = (got);                                                                 \
        if (g_ != (want)) {                                                                           \
            std::printf("FAIL %s:%d: got \"%s\" want \"%s\"\n", __FILE__, __LINE__, g_.c_str(), (want)); \
            ++g_fail;                                                                                 \
        }                                                                                             \
    } while (0)

static constexpr uint64_t G = 1ull << 30;

static GpuCard card(int smi, const char* name, int major, int minor, double gbps, uint64_t gib) {
    GpuCard c;
    c.token = std::to_string(smi);
    c.smi = smi;
    c.name = name;
    c.cc_major = major;
    c.cc_minor = minor;
    c.mem_gbps = gbps;
    c.vram = gib * G;
    return c;
}

static GpuChoice pick(const std::string& text, const std::vector<GpuCard>& v, const std::string& mode = "",
                      const std::string& share = "", bool known = true) {
    GpuSpec s;
    std::string err;
    GpuChoice c;
    if (!parse_gpu_spec(text, s, err)) {
        c.error = err;
        return c;
    }
    GpuMode m = GpuMode::One;
    if (!mode.empty() && !parse_gpu_mode(mode, m, err)) {
        c.error = err;
        return c;
    }
    return choose_gpus(s, m, share, v, known);
}

static std::string cards(const GpuChoice& c) {
    std::string s;
    for (int i : c.cards) s += (s.empty() ? "" : ",") + std::to_string(i);
    return s;
}

int main() {
    // The capability gate shared with the runtime.
#if BASALT_CUDA_CC == 120
    static_assert(basalt::cuda_target::supports(12, 0) == (BASALT_CUDA_CC == 120));
    static_assert(!basalt::cuda_target::supports(8, 9));
    static_assert(!basalt::cuda_target::supports(8, 6));
#else
    static_assert(basalt::cuda_target::supports(8, 9));
    static_assert(basalt::cuda_target::supports(8, 6));
    static_assert(basalt::cuda_target::supports(12, 0) == (BASALT_CUDA_CC == 120));
#endif

    // --plan-reclaim-mib: CARD:MIB pairs by --gpu number, in bytes; the card each names, else 0
    {
        std::vector<GpuReclaim> r;
        std::string err;
        CHECK(parse_plan_reclaim("", r, err) && r.empty());
        CHECK(parse_plan_reclaim(" 0:21504, 1:3100 ", r, err) && r.size() == 2);
        CHECK(reclaim_of(r, 0) == 21504ull << 20 && reclaim_of(r, 1) == 3100ull << 20 && reclaim_of(r, 2) == 0);
        CHECK(!parse_plan_reclaim("0:1,0:2", r, err));
        CHECK_STR(err, "plan-reclaim-mib 0:1,0:2: GPU 0 is listed twice");
        for (const char* bad : {"0", "0:", ":5", "0:-1", "a:1", "0:1,", "0:1x"}) {
            CHECK(!parse_plan_reclaim(bad, r, err));
            CHECK(err.find("expected CARD:MIB pairs like 0:21504,1:3100") != std::string::npos);
        }
    }

    // Parsing.
    {
        GpuSpec s;
        std::string err;
        CHECK(parse_gpu_spec("", s, err) && s.kind == GpuSpec::Kind::Unset);
        CHECK(parse_gpu_spec("auto", s, err) && s.kind == GpuSpec::Kind::Auto);
        CHECK(parse_gpu_spec("all", s, err) && s.kind == GpuSpec::Kind::All);
        CHECK(parse_gpu_spec(" 1 , 0 ", s, err) && s.kind == GpuSpec::Kind::List && s.list.size() == 2 &&
              s.list[0] == 1 && s.list[1] == 0);
        CHECK(!parse_gpu_spec("0,0", s, err));
        CHECK_STR(err, "gpu 0,0: GPU 0 is listed twice");
        CHECK(!parse_gpu_spec("x", s, err));
        CHECK(!parse_gpu_spec("-1", s, err));
        GpuMode m = GpuMode::One;
        CHECK(parse_gpu_mode("", m, err) && m == GpuMode::One);
        CHECK(parse_gpu_mode("peer", m, err) && m == GpuMode::Peer);
        CHECK(parse_gpu_mode("split", m, err) && m == GpuMode::Split);
        CHECK(parse_gpu_mode("tensor", m, err) && m == GpuMode::Tensor);
        CHECK(!parse_gpu_mode("bogus", m, err));
    }

    // Main and peer cards are the build's target capabilities.
    CHECK(gpu_main_supported(card(0, "ada", 8, 9, 0, 0)));
    CHECK(gpu_main_supported(card(0, "ampere", 8, 6, 0, 0)));
    CHECK(gpu_main_supported(card(0, "unknown", 0, 0, 0, 0)));
    CHECK(!gpu_main_supported(card(0, "blackwell", 12, 0, 0, 0)));
    CHECK(gpu_peer_supported(card(0, "ampere", 8, 6, 0, 0)));

    // Two Ada cards: unset takes the first and names the other; a list keeps the user's order; auto sorts by bandwidth.
    {
        const std::vector<GpuCard> v = {card(0, "small", 8, 9, 504, 12), card(1, "fast", 8, 9, 1008, 24)};
        GpuChoice c = pick("", v);
        CHECK_STR(cards(c), "0");
        CHECK_STR(c.warning, "GPU 1 (fast) unused; to use more cards set gpu (0,1 or all) and gpu-mode");
        CHECK(c.mode == GpuMode::One && c.shares.empty() && c.error.empty());

        c = pick("0,1", v, "peer");
        CHECK_STR(cards(c), "0,1");
        CHECK(c.warning.empty() && c.error.empty() && c.mode == GpuMode::Peer);

        CHECK_STR(cards(pick("1,0", v, "split")), "1,0");
        CHECK_STR(cards(pick("1", v)), "1");
        CHECK_STR(cards(pick("auto", v, "split")), "1,0");   // auto picks both, so it needs a mode
        CHECK_STR(pick("auto", v).error,
                  "gpu auto names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(cards(pick("all", v, "tensor")), "0,1");
        CHECK_STR(pick("2", v).error, "gpu 2: 2 GPUs are visible (0-1)");
        CHECK_STR(pick("0,1", v).error,
                  "gpu 0,1 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");

        CHECK_STR(pick("0", v, "peer").error, "gpu-mode peer: gpu names one card (gpu \"0\"); a mode needs two or more");
        CHECK_STR(pick("0,2", v, "peer").error, "gpu 2: 2 GPUs are visible (0-1)");
        CHECK_STR(pick("0,0", v).error, "gpu 0,0: GPU 0 is listed twice");
        // shares: normalized, in the order of gpu
        c = pick("0,1", v, "peer", "3,1");
        CHECK(c.error.empty() && c.shares.size() == 2 && c.shares[0] == 0.75 && c.shares[1] == 0.25);
        for (const char* ratio : {"6,2", "0.3,0.1", "3e0,1E+0", "+3,1", "3e-300,1e-300"})
            CHECK(pick("0,1", v, "peer", ratio).shares == c.shares);
        // 64 prompt layers put the first cut exactly at 45.5. Rounding the inputs separately lost one layer.
        for (const char* ratio : {"91,37", "9.1,3.7", "910e-2,37e-1"}) {
            const auto shares = pick("0,1", v, "peer", ratio).shares;
            CHECK(shares.size() == 2 && shares[0] * 64 == 45.5 && shares[1] * 64 == 18.5);
        }
        CHECK(pick("0,1", v, "split", "1e308,1e308").shares == pick("0,1", v, "split", "1,1").shares);
        c = pick("1,0", v, "split", " 1 , 1 ");
        CHECK(c.error.empty() && c.shares.size() == 2 && c.shares[0] == 0.5);
        c = pick("all", v, "tensor", "2.5,7.5");
        CHECK(c.error.empty() && c.shares.size() == 2 && c.shares[0] == 0.25);
        CHECK_STR(gpu_plan_json(v, pick("1,0", v, "peer", "3,1")),
                  "{\"devices\":\"1,0\",\"cards\":[{\"visible\":1,\"token\":\"1\",\"smi\":1,\"name\":\"fast\"},"
                  "{\"visible\":0,\"token\":\"0\",\"smi\":0,\"name\":\"small\"}],\"mode\":\"peer\",\"shares\":[0.75,0.25],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":2}");
        CHECK_STR(gpu_plan_json(v, pick("0,1", v, "split")),
                  "{\"devices\":\"0,1\",\"cards\":[{\"visible\":0,\"token\":\"0\",\"smi\":0,\"name\":\"small\"},"
                  "{\"visible\":1,\"token\":\"1\",\"smi\":1,\"name\":\"fast\"}],\"mode\":\"split\",\"shares\":[],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":2}");
        CHECK_STR(gpu_plan_json(v, pick("0,1", v, "tensor", "1,1")),
                  "{\"devices\":\"0,1\",\"cards\":[{\"visible\":0,\"token\":\"0\",\"smi\":0,\"name\":\"small\"},"
                  "{\"visible\":1,\"token\":\"1\",\"smi\":1,\"name\":\"fast\"}],\"mode\":\"tensor\",\"shares\":[0.5,0.5],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":2}");
        CHECK_STR(gpu_plan_json(v, pick("0", v)),
                  "{\"devices\":\"0\",\"cards\":[{\"visible\":0,\"token\":\"0\",\"smi\":0,\"name\":\"small\"}],\"mode\":\"\","
                  "\"shares\":[],\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":2}");
        CHECK_STR(gpu_plan_json({}, GpuChoice{}, "qwen4exp", "", 0, 8, 8192, "Qwen3.8-Flash-Next", "--route-tail-skip"),
                  "{\"arch\":\"qwen4exp\",\"model\":\"Qwen3.8-Flash-Next\",\"community_kv\":\"\",\"quality_flags\":\"\",\"quality_window\":\"0\","
                  "\"lossy\":\"--route-tail-skip\",\"spec\":8,\"max_context\":8192,\"devices\":\"\",\"cards\":[],\"mode\":\"\",\"shares\":[],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":0}");
        CHECK_STR(gpu_plan_json({}, GpuChoice{}, "qwen35", "", 0, 0, 0, "Qwen3.8-27B", "", "",
                                "{\"supported\":[\"fp16\",\"k8v5\"],\"default\":\"fp16\",\"experimental\":[\"k8v5\"]}"),
                  "{\"arch\":\"qwen35\",\"model\":\"Qwen3.8-27B\",\"community_kv\":\"\",\"quality_flags\":\"\",\"quality_window\":\"0\","
                  "\"lossy\":\"\",\"kv\":{\"supported\":[\"fp16\",\"k8v5\"],\"default\":\"fp16\",\"experimental\":[\"k8v5\"]},"
                  "\"spec\":0,\"max_context\":0,\"devices\":\"\",\"cards\":[],\"mode\":\"\",\"shares\":[],"
                  "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":0}");
        // every error text of the setting rules
        CHECK_STR(pick("0,1", v).error, "gpu 0,1 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(pick("1,0", v).error, "gpu 1,0 names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(pick("all", v).error, "gpu all names 2 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(pick("0,1", v, "auto").error, "gpu-mode \"auto\": expected peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(pick("0", v, "peer").error, "gpu-mode peer: gpu names one card (gpu \"0\"); a mode needs two or more");
        CHECK_STR(pick("", v, "split").error, "gpu-mode split: gpu names one card (gpu \"0\"); a mode needs two or more");
        CHECK_STR(pick("1", v, "tensor").error, "gpu-mode tensor: gpu names one card (gpu \"1\"); a mode needs two or more");
        CHECK_STR(pick("0", v, "peer", "1").error, "gpu-mode peer: gpu names one card (gpu \"0\"); a mode needs two or more");
        CHECK_STR(pick("0", v, "", "1").error, "gpu-share: gpu names one card (gpu \"0\"); shares need two or more");
        CHECK_STR(pick("", v, "", "3,1").error, "gpu-share: gpu names one card (gpu \"0\"); shares need two or more");
        CHECK_STR(pick("0,1", v, "peer", "3").error, "gpu-share \"3\": expected one positive number per card of gpu (2 cards), like 3,1");
        CHECK_STR(pick("0,1", v, "peer", "3,1,1").error, "gpu-share \"3,1,1\": expected one positive number per card of gpu (2 cards), like 3,1");
        for (const char* bad : {"0,1", "-1,2", "a,b", "3,", ",1", "nan,1", "inf,1", "1 2", "1e,2", "1e999,2",
                                "1e-999,1", "1e-308,1e308", "0x1,2", "++1,2"}) {
            char b[160];
            std::snprintf(b, sizeof b, "gpu-share \"%s\": expected one positive number per card of gpu (2 cards), like 3,1", bad);
            CHECK_STR(pick("0,1", v, "split", bad).error, b);
        }
        CHECK_STR(pick("all", v, "peer", "1,1,1").error, "gpu-share \"1,1,1\": expected one positive number per card of gpu (2 cards), like 3,1");
        CHECK(pick("0,1", v, "peer", "3,1").cards.size() == 2);
        CHECK(pick("0,1", v, "peer", "3,1").error.empty());
        CHECK(pick("0,2", v, "peer", "3").cards.empty());   // the card number is checked first
    }

    // An Ampere card works as the main card and as a peer.
    {
        const std::vector<GpuCard> v = {card(0, "ampere", 8, 6, 936, 24), card(1, "ada", 8, 9, 1008, 16)};
        CHECK_STR(cards(pick("0", v)), "0");
        CHECK_STR(cards(pick("0,1", v, "peer")), "0,1");
        CHECK_STR(cards(pick("auto", v, "peer")), "1,0");
    }

    // Cards this build cannot run: refused by name, skipped by auto, and a hidden first card is an error.
    {
        const std::vector<GpuCard> v = {card(0, "middle", 8, 9, 672, 16), card(1, "newer", 12, 0, 1792, 32),
                                        card(2, "fast", 8, 9, 1008, 24)};
        CHECK_STR(pick("1", v).error, "gpu 1: GPU 1 (newer) is sm_120; the main card must be sm_89 or sm_86");
        GpuChoice c = pick("auto", v, "split");
        CHECK_STR(cards(c), "2,0");
        CHECK(c.notes.size() == 1);
        if (c.notes.size() == 1) CHECK_STR(c.notes[0], "gpu auto: GPU 1 (newer) skipped, not sm_89 or sm_86");
        CHECK_STR(pick("all", v).error,
                  "gpu all names 3 cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md");
        CHECK_STR(pick("all", v, "peer").error,
                  "gpu-mode peer: GPU 1 (newer) is sm_120; peer runs on sm_89 or sm_86 cards");
    }

    // gpu-share normalizes to one.
    {
        const std::vector<GpuCard> v = {card(0, "a", 8, 9, 1008, 24), card(1, "b", 8, 9, 504, 12)};
        GpuChoice c = pick("0,1", v, "split", "3,1");
        CHECK(c.error.empty() && c.shares.size() == 2 && std::abs(c.shares[0] - 0.75) < 1e-9);
        CHECK_STR(pick("0,1", v, "split", "1").error,
                  "gpu-share \"1\": expected one positive number per card of gpu (2 cards), like 3,1");
        CHECK_STR(pick("0", v, "", "3,1").error, "gpu-share: gpu names one card (gpu \"0\"); shares need two or more");
    }

    // gpu_plan_json: the quality and kv fields, with no cards.
    CHECK_STR(gpu_plan_json({}, GpuChoice{}, "qwen4exp", "", 0, 8, 8192, "Qwen3.8-Flash-Next", "--route-tail-skip"),
              "{\"arch\":\"qwen4exp\",\"model\":\"Qwen3.8-Flash-Next\",\"community_kv\":\"\",\"quality_flags\":\"\",\"quality_window\":\"0\","
              "\"lossy\":\"--route-tail-skip\",\"spec\":8,\"max_context\":8192,\"devices\":\"\",\"cards\":[],\"mode\":\"\",\"shares\":[],"
              "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":0}");
    CHECK_STR(gpu_plan_json({}, GpuChoice{}, "qwen35", "", 0, 0, 0, "Qwen3.8-27B", "", "",
                            "{\"supported\":[\"fp16\",\"k8v5\"],\"default\":\"fp16\",\"experimental\":[\"k8v5\"]}"),
              "{\"arch\":\"qwen35\",\"model\":\"Qwen3.8-27B\",\"community_kv\":\"\",\"quality_flags\":\"\",\"quality_window\":\"0\","
              "\"lossy\":\"\",\"kv\":{\"supported\":[\"fp16\",\"k8v5\"],\"default\":\"fp16\",\"experimental\":[\"k8v5\"]},"
              "\"spec\":0,\"max_context\":0,\"devices\":\"\",\"cards\":[],\"mode\":\"\",\"shares\":[],"
              "\"notes\":[],\"warning\":\"\",\"error\":\"\",\"visible_count\":0}");

    // A model's modes: peer on two Ada cards only when the peer kernels are built for it.
    {
        const std::vector<GpuCard> v = {card(0, "a", 8, 9, 1008, 24), card(1, "b", 8, 9, 504, 12)};
        const GpuChoice c = pick("0,1", v, "peer");
        GpuModes none{0, 0, 0, false};
        GpuModes peer{2, 0, 0, false};
        GpuModes peer_ada{2, 0, 0, true};
        CHECK_STR(check_gpu_modes(c, "Qwen3.8-Flash-Next", none, v),
                  "gpu-mode peer: Qwen3.8-Flash-Next does not run it; it runs on one card");
        CHECK_STR(check_gpu_modes(c, "Qwen3.8-Flash-Next", peer, v),
                  "gpu-mode peer: GPU 1 (b) is sm_89; Qwen3.8-Flash-Next runs peer on sm_89 or sm_86 cards");
        CHECK_STR(check_gpu_modes(c, "Qwen3.8-Flash-Next", peer_ada, v), "");
        GpuModes one{1, 0, 0, false};
        CHECK_STR(check_gpu_modes(pick("0,1", v, "split"), "Qwen3.8-Flash-Next", one, v),
                  "gpu-mode split: Qwen3.8-Flash-Next does not run it; it runs peer");
        const GpuModes gemma{0, 0, 0};
        CHECK_STR(check_gpu_modes(pick("0,1", v, "split"), "Gemma-4-31B", gemma),
                  "gpu-mode split: Gemma-4-31B does not run it; it runs on one card");
        CHECK_STR(check_gpu_modes(pick("0,1", v, "peer"), "Gemma-4-31B", gemma),
                  "gpu-mode peer: Gemma-4-31B does not run it; it runs on one card");
        CHECK_STR(check_gpu_modes(pick("0,1", v, "tensor"), "Gemma-4-31B", gemma),
                  "gpu-mode tensor: Gemma-4-31B does not run it; it runs on one card");
    }

    // No card list: numbers pass as given, all and auto cannot run.
    {
        const std::vector<GpuCard> none;
        CHECK_STR(cards(pick("", none, "", "", false)), "0");
        CHECK(pick("", none, "", "", false).warning.empty());
        CHECK(!pick("all", none, "", "", false).error.empty());
        CHECK(!pick("auto", none, "", "", false).error.empty());
        CHECK_STR(pick("", none, "", "", true).error, "gpu: no GPU is visible");
    }

    // CUDA_VISIBLE_DEVICES narrows the list and keeps its tokens; apply_gpus puts the choice first.
    {
        basalt::platform::set_env("CUDA_VISIBLE_DEVICES", "1,0");
        bool known = false;
        const std::vector<GpuCard> v = visible_gpus(known);
        CHECK(known && v.size() == 2);
        if (v.size() == 2) {
            CHECK_STR(v[0].token, "1");
            CHECK_STR(v[1].token, "0");
            apply_gpus(v, pick("1", v).cards);
            const char* now = std::getenv("CUDA_VISIBLE_DEVICES");
            CHECK_STR(now ? now : "", "0");
            const char* order = std::getenv("CUDA_DEVICE_ORDER");
            CHECK_STR(order ? order : "", "PCI_BUS_ID");
        }
        basalt::platform::set_env("CUDA_VISIBLE_DEVICES", "-1");
        CHECK(visible_gpus(known).empty() && known);
    }

    if (g_fail == 0) std::printf("gpu_select_test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
