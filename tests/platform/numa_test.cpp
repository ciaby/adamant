// tests/platform/numa_test.cpp - the NUMA seam against a fake sysfs tree, the split's refusal matrix, the sizing
// arithmetic, and the page seams on the real machine (the kernel's own answers, which no tree injects).
#include "basalt/platform/numa.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::platform;

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("numa %-64s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("numa_test_" + std::to_string(process_id()));
    fs::remove_all(dir);
    auto put = [&](const std::string& rel, const std::string& text) {
        fs::create_directories((dir / rel).parent_path());
        std::ofstream(dir / rel) << text;
    };
    const std::string root = (dir / "sys").string();

    {   // a two-node machine plus a memory-only node: node0 holds 0-13 and 28-41, node1 14-27 and 42-55, node2 none
        put("sys/node/node0/cpulist", "0-13,28-41\n");
        put("sys/node/node1/cpulist", "14-27,42-55\n");
        put("sys/node/node2/cpulist", "\n");
        put("sys/node/node0/meminfo", "Node 0 MemTotal: 65536000 kB\nNode 0 MemFree:       5242880 kB\n");
        put("sys/node/node1/meminfo", "Node 1 MemFree:       8388608 kB\n");
        check(numa_node_count(root) == 2, "the memory-only node does not count");
        check(numa_node_count(dir.string() + "/missing") == 0, "a missing tree reads as no nodes");
        check(numa_node_mem_free(0, root) == 5242880LL * 1024, "MemFree reads in bytes");
        check(numa_node_mem_free(2, root) == -1, "a node without a meminfo reads as unknown");
        check(numa_node_mem_free(-1, root) == -1, "a negative node reads as unknown");
    }
    {   // a cpu's node entry: a `nodeM` folder under the cpu's own sysfs folder
        fs::create_directories(dir / "sys/cpu/cpu3/node0");
        fs::create_directories(dir / "sys/cpu/cpu30/node1");
        fs::create_directories(dir / "sys/cpu/cpu31/node");   // no digits: not a node entry
        fs::create_directories(dir / "sys/cpu/cpu7");         // no entry at all
        check(cpu_numa_node(3, root) == 0, "a cpu's node entry names its node");
        check(cpu_numa_node(30, root) == 1, "the node id is the entry's digits");
        check(cpu_numa_node(31, root) == -1, "an entry without digits is not a node");
        check(cpu_numa_node(7, root) == -1, "a cpu without a node entry reads as unknown");
        check(cpu_numa_node(-1, root) == -1, "a negative cpu reads as unknown");
        check(cpu_numa_node(3, dir.string() + "/missing") == -1, "a missing tree names no node");
    }
    check(numa_split_usable()
#if defined(_WIN32)
              == false
#else
              == true
#endif
              ,
          "the seam says where the split runs");

    {   // the plan: two balanced slices over the two nodes
        const NumASplitPlan p = plan_numa_split({0, 1, 0, 1}, true, false);
        check(p.runs && p.refusal.empty(), "two balanced slices run");
        check(p.nodes[0] == 0 && p.nodes[1] == 1, "slice 0 is the smaller node");
        check(p.slice_of == std::vector<int>({0, 1, 0, 1}), "each worker takes its node's slice");
        const NumASplitPlan rev = plan_numa_split({1, 0}, true, false);
        check(rev.runs && rev.slice_of == std::vector<int>({1, 0}), "the slice order follows the node ids, not the workers");
    }
    {   // the refusal matrix, in the order the decision checks
        check(!plan_numa_split({-1, 0}, true, false).runs &&
                  plan_numa_split({-1, 0}, true, false).refusal == "the OS does not name the node of a worker",
              "an unnamed node refuses");
        check(!plan_numa_split({0}, true, false).runs &&
                  plan_numa_split({0}, true, false).refusal == "the pool has fewer than two workers",
              "one worker refuses");
        check(!plan_numa_split({0}, false, false).runs && plan_numa_split({0}, false, false).refusal ==
                  "the workers are not pinned, a slice would float",
              "pinning is checked before the worker count");
        check(!plan_numa_split({0, 0, 0}, true, false).runs &&
                  plan_numa_split({0, 0, 0}, true, false).refusal ==
                      "the workers span 1 memory nodes, the split needs exactly two",
              "one node refuses");
        check(!plan_numa_split({0, 1, 2}, true, false).runs &&
                  plan_numa_split({0, 1, 2}, true, false).refusal ==
                      "the workers span 3 memory nodes, the split needs exactly two",
              "three nodes refuse");
        check(!plan_numa_split({0, 1}, false, false).runs &&
                  plan_numa_split({0, 1}, false, false).refusal == "the workers are not pinned, a slice would float",
              "unpinned workers refuse");
        std::vector<int> w;
        w.insert(w.end(), 5, 0);
        w.insert(w.end(), 12, 1);
        check(!plan_numa_split(w, true, false).runs && plan_numa_split(w, true, false).refusal ==
                  "the slices are unbalanced (5 and 12 workers)",
              "a slice under half the other's refuses");
        w.insert(w.end(), 1, 0);   // 6 and 12: min * 2 == max, balanced enough
        check(plan_numa_split(w, true, false).runs, "exactly half the other's workers runs");
        check(!plan_numa_split({0, 1}, true, true).runs && plan_numa_split({0, 1}, true, true).refusal ==
                  "the tier moves experts between its slots",
              "a promoting tier refuses");
        check(!plan_numa_split({0, 1}, false, true).runs &&
                  plan_numa_split({0, 1}, false, true).refusal == "the workers are not pinned, a slice would float",
              "the first reason met wins");
    }
    {   // the sizing arithmetic: the smallest node times the node count, bounded by the global figure
        const long long GiB = 1LL << 30;
        check(numa_split_mem_target({5 * GiB, 8 * GiB}, 20 * GiB) == 10 * GiB, "the smallest node times two");
        check(numa_split_mem_target({5 * GiB, 8 * GiB}, 4 * GiB) == 4 * GiB, "the global figure bounds it");
        check(numa_split_mem_target({-1, 8 * GiB}, 20 * GiB) == 16 * GiB, "an unnamed node still counts in the product");
        check(numa_split_mem_target({-1, -1}, 20 * GiB) == 20 * GiB, "no node says: the global figure stands");
        check(numa_split_mem_target({5 * GiB, 8 * GiB}, -1) == 10 * GiB, "an unknown global bounds nothing");
    }
    {   // the page seams: the base page size, and a resident page's node - the kernel's own answers
        const int page = page_bytes();
        check(page > 0 && (page & (page - 1)) == 0, "the base page size is a power of two");
#if !defined(_WIN32)
        std::string blob((size_t) page * 2, '\0');
        blob[0] = 1;
        const void* pages[1] = {blob.data()};
        int node_of = -9;
        page_numa_nodes(pages, 1, &node_of);
        check(node_of >= 0, "a touched page names its node");
#endif
    }

    fs::remove_all(dir);
    if (failures == 0) std::printf("numa_test: ok\n");
    return failures == 0 ? 0 : 1;
}
