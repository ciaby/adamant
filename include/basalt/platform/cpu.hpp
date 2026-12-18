// include/basalt/platform/cpu.hpp - which processors there are, and putting a thread on one.
//
// A processor is named by one int: its OS number on Linux, `group * 64 + index` on Windows, where a machine with more
// than 64 logical processors has several processor groups.
#pragma once

#include <string>
#include <thread>
#include <vector>

namespace basalt::platform {

/// How worker threads are allocated across physical and logical processors.
enum class CpuAffinity {
    Auto,      ///< Hybrid: prioritize physical P-cores, then SMT, then E-cores (defaults to P-core count)
    PCores,    ///< Restrict workers strictly to Performance cores and their SMT siblings
    All,       ///< The default: one worker per physical core in the OS's order, without hybrid distinction
};

/// Where the engine's threads that are not the pool's go (`--aux-cpus`): Off leaves them where the OS places them
/// (the default), Auto takes what `derive_aux_cpus` derives, List takes the operator's CPUs.
enum class AuxCpus { Off, Auto, List };

struct CpuTopology {
    bool is_hybrid = false;
    int p_cores = 0;                ///< Physical performance cores
    int p_threads = 0;              ///< Total logical threads on performance cores
    int e_cores = 0;                ///< Efficient cores
    std::vector<int> worker_cores;  ///< Ordered CPU IDs, one per physical core unless the affinity adds siblings
    int host_core = -1;             ///< Logical core reserved for host thread
    /// The logical processors of each physical core this process may run on, in first-seen order: one entry per
    /// core. A core whose identity the OS does not name is not listed, so a machine without topology reads as
    /// no groups at all. Aux placement derives from these: a core's siblings, and cores no worker sits on.
    std::vector<std::vector<int>> core_groups;
};

/// The processors this process may run on, one per physical core (SMT siblings share a core's load/store bandwidth),
/// ordered for `affinity`. `skip_first` takes the first one out of `worker_cores` and names it `host_core`.
CpuTopology detect_cpu_topology(bool skip_first, CpuAffinity affinity = CpuAffinity::All);

/// What the machine's processor is called and how many physical cores it has, for a benchmark row. `name` is the
/// vendor string as the OS gives it (empty when it gives none); `physical_cores` counts every core the OS lists,
/// whether or not this process may run on it (0 when unknown).
struct CpuInfo {
    std::string name;
    int physical_cores = 0;
};
CpuInfo cpu_info();

/// An Arm processor's name from /proc/cpuinfo text, which has no "model name" there: each core type's count and name from
/// its implementer and part ids, the most numerous first ("10x Cortex-X925 + 10x Cortex-A725"). A part this table does
/// not know is named by its ids ("Arm 0x41:0xd99"). Empty when the text lists no Arm parts.
std::string arm_cpu_name(const std::string& cpuinfo);

/// The logical processors that share each last-level (L3) cache, one group per cache in the OS's order: an AMD CCD, or an
/// Intel die. On Linux, `respect_affinity` restricts the groups to processors allowed for the calling thread.
/// Empty when the OS does not provide the requested information.
std::vector<std::vector<int>> cpu_l3_groups(bool respect_affinity = false);

/// Pins `th` to the listed logical processors. False on failure or where the OS does not expose per-set pinning.
bool pin_thread_to_cpus(std::thread& th, const std::vector<int>& cpus);

/// Parses "24,26,30-31" into a sorted, deduplicated CPU list. False on an empty name, a malformed token, a
/// negative CPU, or one past the largest the kernel lists (2^20).
bool parse_cpu_list(const std::string& text, std::vector<int>& cpus);

/// The logical processors this process may run on, sorted. Linux answers with the process's own affinity mask;
/// Windows with the OS's processor set, as the topology reads it (a self-imposed process mask is not modelled
/// there). Empty when the OS does not say.
std::vector<int> allowed_cpus();

/// The CPUs the engine's other threads go to, pure: the host core's SMT siblings first, then every CPU of a
/// physical core that no worker and not the host sits on, each list sorted. A CPU whose core the OS does not
/// name is never taken — it might be a worker's sibling. Empty when nothing is spare, which leaves the feature
/// off: `core_groups` is the topology's per-core lists, `host_cpu` the host's core, `worker_cpus` the pool's.
std::vector<int> derive_aux_cpus(const std::vector<std::vector<int>>& core_groups, int host_cpu,
                                 const std::vector<int>& worker_cpus);

/// Pins the calling thread to one logical processor. False on failure or where the OS does not expose it.
bool pin_current_thread(int cpu);

/// Marks the calling thread's id so `place_other_threads` never moves it (pool workers and the host mark
/// themselves). Idempotent; a no-op where the OS has no thread ids to mark.
void mark_thread_owned();

/// How many threads are marked owned right now — the registry's own count, which dead marks inflate until a
/// sweep or a mark prunes them.
size_t owned_thread_count();

/// Moves every thread of the process that is not owned to `cpus`. A thread whose whole current mask is a
/// single CPU of `worker_cpus` is left alone: somebody pinned it to a worker on purpose. False when nothing
/// moved, or where the OS does not expose the process's threads.
bool place_other_threads(const std::vector<int>& cpus, const std::vector<int>& worker_cpus);

/// Puts every thread `place_other_threads` moved back on the mask it had before the first move.
void restore_placed_threads();

/// Remembers where the engine's other threads go: the CPUs `sweep_aux_threads` and `place_current_thread` place
/// on, and the workers' CPUs the sweep leaves alone. Empty (the default) leaves both no-ops. One placement at a
/// time; a second call replaces the first.
void set_aux_placement(const std::vector<int>& cpus, const std::vector<int>& worker_cpus);

/// The remembered sweep: every thread of the process that is not owned moves to the aux CPUs. False when nothing
/// is configured, or where the OS does not expose the process's threads.
bool sweep_aux_threads();

/// Pins the calling thread to the next CPU of the aux set, round-robin: what an engine-created thread runs as its
/// first statement. False when nothing is configured or the OS refuses.
bool place_current_thread();

/// Reduce the calling thread's CPU scheduling priority for optional background work.
bool lower_thread_priority();

/// The logical processor the calling thread is running on, or -1 when unknown.
int current_cpu();

/// Arm64: whether the CPU, as the OS reports it, has the Armv8.2 dot product (sdot / udot), which every NEON kernel
/// of the engine uses. False on x86-64.
bool cpu_has_arm_dotprod();
/// Arm64: whether it also has the int8 matrix multiply extension (I8MM: smmla, usdot). False on x86-64.
bool cpu_has_arm_i8mm();

}  // namespace basalt::platform
