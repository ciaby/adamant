// include/basalt/platform/numa.hpp - which memory node each processor sits on, and what a node holds free.
//
// A processor is named by one int, as everywhere in the platform layer: its OS number on Linux, `group * 64 +
// index` on Windows. `sysfs_root` points the reads at a made-up tree ("" the real /sys/devices/system), the
// cgroup quota's injection pattern. The decisions built on these answers are pure functions here too, so a test
// feeds them a made-up machine and asserts the plan and the refusal text without one.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace basalt::platform {

/// `--numa-split` as the operator leaves it: Auto (the default) plans the pool's workers into one slice per memory
/// node when the pool is built and stays off, without a line, when the machine or the model does not allow it; On
/// forces the plan and says why it cannot run; Off never plans.
enum class NumASplit { Off, Auto, On };

/// The memory nodes that have at least one processor: a node whose cpulist holds no digit is a memory-only node
/// (CXL and friends) and does not count. 0 when the OS does not say.
int numa_node_count(const std::string& sysfs_root = "");

/// The memory node of the logical processor `cpu`, or -1 when the OS does not say.
int cpu_numa_node(int cpu, const std::string& sysfs_root = "");

/// The `MemFree` of one memory node in bytes, or -1 when the OS does not say.
long long numa_node_mem_free(int node, const std::string& sysfs_root = "");

/// Whether the split runs at all: it is Linux-tested only, so this answers false on Windows until someone
/// measures it there.
bool numa_split_usable();

/// The split's plan, pure. `worker_nodes[i]` is the memory node of worker i's processor (-1: the OS does not
/// say), `pinning` says the workers pin themselves to their cores, `tier_promotes` says the tier moves experts
/// between its slots. The split runs only when the workers pin, span exactly two nodes with neither slice under
/// half the other's workers, and the tier keeps its slots. `refusal` names the first reason it does not run: no
/// pinning, fewer than two workers, an unnamed node, a span other than two nodes, unbalanced slices, a tier that
/// promotes. Pinning is checked first: it is what makes the node map exist at all.
struct NumASplitPlan {
    bool runs = false;
    std::string refusal;          ///< why the split does not run (empty when it does)
    int nodes[2] = {-1, -1};      ///< the two nodes' ids, slice 0 the smaller
    std::vector<int> slice_of;    ///< per worker: its slice, 0 or 1 (empty unless it runs)
};
NumASplitPlan plan_numa_split(const std::vector<int>& worker_nodes, bool pinning, bool tier_promotes);

/// The RAM target when the split sizes the tier per node, pure: the smallest node's free times the node count,
/// bounded by the global free - an even spread finds what every node holds, and the figure only lowers it. Entries
/// below 0 (the OS does not say) do not lower the smallest; when no node says, the global figure stands.
long long numa_split_mem_target(const std::vector<long long>& node_free, long long global_free);

/// The OS's base page size in bytes.
int page_bytes();

/// For each page, the memory node it resides on, or -1 when the OS does not say. Linux: one `move_pages` query -
/// the node ids come back in the status array; Windows: -1 for every page, the split is not measured there.
/// `pages` may name any address inside its page.
void page_numa_nodes(const void* const* pages, size_t count, int* node_of);

}  // namespace basalt::platform
