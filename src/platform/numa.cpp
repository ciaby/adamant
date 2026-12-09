// src/platform/numa.cpp - which memory node a processor sits on, and what a node holds free.
#include "basalt/platform/numa.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <dirent.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace basalt::platform {
namespace {

std::string sys_root(const std::string& sysfs_root) {
    return sysfs_root.empty() ? std::string("/sys/devices/system") : sysfs_root;
}

#if !defined(_WIN32)
/// The node id a `node<digits>` entry names, or -1 when the name carries no digits after "node".
int node_id_of(const char* name) {
    if (std::strncmp(name, "node", 4) != 0) return -1;
    const char* p = name + 4;
    if (!*p) return -1;
    int v = 0;
    for (; *p; ++p) {
        if (*p < '0' || *p > '9') return -1;
        v = v * 10 + (*p - '0');
    }
    return v;
}
#endif

}  // namespace

int numa_node_count(const std::string& sysfs_root) {
#if defined(_WIN32)
    unsigned char highest = 0;
    if (!GetNumaHighestNodeNumber(&highest)) return 0;
    return (int) highest + 1;
#else
    int n = 0;
    const std::string dir = sys_root(sysfs_root) + "/node";
    DIR* d = opendir(dir.c_str());
    if (!d) return 0;
    while (dirent* e = readdir(d)) {
        if (node_id_of(e->d_name) < 0) continue;
        // A memory-only node names no CPU, so its cpulist holds no digit.
        std::FILE* f = std::fopen((dir + "/" + e->d_name + "/cpulist").c_str(), "r");
        if (!f) continue;
        int c = 0;
        while ((c = std::fgetc(f)) != EOF && (c < '0' || c > '9')) {}
        std::fclose(f);
        if (c >= '0' && c <= '9') ++n;
    }
    closedir(d);
    return n;
#endif
}

int cpu_numa_node(int cpu, const std::string& sysfs_root) {
    if (cpu < 0) return -1;
#if defined(_WIN32)
    // The RelationNumaNode walk across the groups: GetNumaNodeProcessorMaskEx misreports on one Windows build.
    DWORD len = 0;
    if (!GetLogicalProcessorInformationEx(RelationNumaNode, nullptr, &len) || len == 0) return -1;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationNumaNode, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len))
        return -1;
    const int group = cpu / 64, bit = cpu % 64;
    for (const char* p = buf.data(), *end = buf.data() + len; p < end;) {
        const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
        if (e->Relationship == RelationNumaNode) {
            for (WORD g = 0; g < e->NumaNode.GroupCount; ++g) {
                const GROUP_AFFINITY& ga = e->NumaNode.GroupMask[g];
                if ((int) ga.Group == group && (ga.Mask & (KAFFINITY(1) << bit))) return (int) e->NumaNode.NodeNumber;
            }
        }
        p += e->Size;
    }
    return -1;
#else
    // The cpu's own sysfs folder holds a `nodeM` entry naming its node.
    DIR* d = opendir((sys_root(sysfs_root) + "/cpu/cpu" + std::to_string(cpu)).c_str());
    if (!d) return -1;
    int node = -1;
    while (dirent* e = readdir(d)) {
        const int id = node_id_of(e->d_name);
        if (id >= 0 && (node < 0 || id < node)) node = id;
    }
    closedir(d);
    return node;
#endif
}

long long numa_node_mem_free(int node, const std::string& sysfs_root) {
#if defined(_WIN32)
    (void) sysfs_root;
    return -1;   // the seam does not answer per-node free memory on Windows, and the split stays off there
#else
    if (node < 0) return -1;
    const std::string path = sys_root(sysfs_root) + "/node/node" + std::to_string(node) + "/meminfo";
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return -1;
    char line[256];
    long long kb = -1;
    while (std::fgets(line, sizeof line, f)) {
        // the node's own meminfo prefixes every line with its node ("Node 0 MemFree: ...")
        const char* k = std::strstr(line, "MemFree:");
        if (!k) continue;
        const char* p = k + 8;
        while (*p == ' ') ++p;
        long long v = 0;
        bool any = false;
        while (*p >= '0' && *p <= '9') {
            v = v * 10 + (*p - '0');
            ++p;
            any = true;
        }
        if (any) kb = v;
        break;
    }
    std::fclose(f);
    return kb < 0 ? -1 : kb * 1024;
#endif
}

bool numa_split_usable() {
#if defined(_WIN32)
    return false;   // Linux-tested only until someone measures the split there
#else
    return true;
#endif
}

NumASplitPlan plan_numa_split(const std::vector<int>& worker_nodes, bool pinning, bool tier_promotes) {
    NumASplitPlan plan;
    // Pinning first: it is what makes the node map exist at all (an unpinned pool names no cores to read).
    if (!pinning) {
        plan.refusal = "the workers are not pinned, a slice would float";
        return plan;
    }
    if (worker_nodes.size() < 2) {
        plan.refusal = "the pool has fewer than two workers";
        return plan;
    }
    for (int n : worker_nodes)
        if (n < 0) {
            plan.refusal = "the OS does not name the node of a worker";
            return plan;
        }
    std::vector<int> nodes;
    for (int n : worker_nodes)
        if (std::find(nodes.begin(), nodes.end(), n) == nodes.end()) nodes.push_back(n);
    std::sort(nodes.begin(), nodes.end());
    if (nodes.size() != 2) {
        plan.refusal =
            "the workers span " + std::to_string(nodes.size()) + " memory nodes, the split needs exactly two";
        return plan;
    }
    int c[2] = {0, 0};
    for (int n : worker_nodes) c[n == nodes[0] ? 0 : 1] += 1;
    if ((std::min)(c[0], c[1]) * 2 < (std::max)(c[0], c[1])) {
        plan.refusal =
            "the slices are unbalanced (" + std::to_string(c[0]) + " and " + std::to_string(c[1]) + " workers)";
        return plan;
    }
    if (tier_promotes) {
        plan.refusal = "the tier moves experts between its slots";
        return plan;
    }
    plan.runs = true;
    plan.nodes[0] = nodes[0];
    plan.nodes[1] = nodes[1];
    plan.slice_of.resize(worker_nodes.size());
    for (size_t i = 0; i < worker_nodes.size(); ++i) plan.slice_of[i] = worker_nodes[i] == nodes[0] ? 0 : 1;
    return plan;
}

long long numa_split_mem_target(const std::vector<long long>& node_free, long long global_free) {
    long long lo = -1;
    int known = 0;
    for (long long f : node_free) {
        if (f < 0) continue;
        ++known;
        if (lo < 0 || f < lo) lo = f;
    }
    if (known == 0) return global_free;
    const long long even = lo * (long long) node_free.size();
    if (global_free < 0) return even;
    return (std::min)(even, global_free);
}

int page_bytes() {
#if defined(_WIN32)
    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    return (int) si.dwPageSize;
#else
    return (int) sysconf(_SC_PAGESIZE);
#endif
}

void page_numa_nodes(const void* const* pages, size_t count, int* node_of) {
#if defined(_WIN32)
    for (size_t i = 0; i < count; ++i) node_of[i] = -1;
#else
    // one query for the whole sample: with no target nodes, the node ids come back in the status array
    std::vector<int> status(count, -1);
    if (count > 0) syscall(SYS_move_pages, 0, count, const_cast<void**>(pages), nullptr, status.data(), 0);
    for (size_t i = 0; i < count; ++i) node_of[i] = status[i] >= 0 ? status[i] : -1;
#endif
}

}  // namespace basalt::platform
