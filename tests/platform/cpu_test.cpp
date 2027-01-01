// tests/platform/cpu_test.cpp - platform::detect_cpu_topology and the thread placement calls. CPU only. Where the OS
// refuses a placement (a restricted container) the placement cases are skipped with a line saying so.
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <atomic>
#include "basalt/platform/clock.hpp"
#include <cstdio>
#include <future>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#endif

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("cpu %-62s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}
}  // namespace

int main() {
    using namespace basalt::platform;
    {   // an Arm /proc/cpuinfo has no model name: the core types by implementer and part, the most numerous first
        std::string gb10;
        for (int c = 0; c < 20; ++c)
            gb10 += "processor\t: " + std::to_string(c) + "\nCPU implementer\t: 0x41\nCPU part\t: " +
                    (c < 10 ? "0xd87" : "0xd85") + "\n\n";
        check(arm_cpu_name(gb10) == "10x Cortex-A725 + 10x Cortex-X925", "an Arm cpuinfo names its core types");
        check(arm_cpu_name("processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd99\n") == "1x Arm 0x41:0xd99",
              "an unknown Arm part is named by its ids");
        check(arm_cpu_name("processor\t: 0\nmodel name\t: AMD Ryzen 9 9950X\n").empty(), "an x86 cpuinfo gives no Arm name");
    }
    {   // one owner per physical core, from fixtures rather than this machine's sysfs: a (package, core) pair can
        // repeat across cores, so a core is what the OS says its sibling CPUs are, and the pair only stands in alone
        const auto id = [](int cpu, long pkg, long core, std::vector<int> sibs) {
            detail::CpuIdentity i;
            i.cpu = cpu;
            i.pkg = pkg;
            i.core = core;
            i.siblings = std::move(sibs);
            return i;
        };
        check(detail::core_owners({id(0, 0, 0, {0, 4}), id(1, 0, 1, {1, 5}), id(4, 0, 0, {0, 4}), id(5, 0, 1, {1, 5})}) ==
                  std::vector<int>({0, 1}),
              "SMT siblings give one owner and one worker each");
        check(detail::core_owners({id(0, 0, 0, {0, 1}), id(1, 0, 0, {0, 1}), id(2, 0, 0, {2, 3}), id(3, 0, 0, {2, 3})}) ==
                  std::vector<int>({0, 2}),
              "cores numbered with one pair per cluster are still counted apart");
        check(detail::core_owners({id(0, 0, 0, {0}), id(1, 0, 0, {1}), id(2, 0, 0, {2}), id(3, 0, 0, {3})}) ==
                  std::vector<int>({0, 1, 2, 3}),
              "a pair shared by cores that each name only themselves keeps all four");
        check(detail::core_owners({id(0, 0, 0, {}), id(1, 0, 1, {}), id(4, 0, 0, {})}) == std::vector<int>({0, 1}),
              "with no sibling list anywhere the pair still groups a core");
        check(detail::core_owners({id(2, 0, 0, {2, 3}), id(3, 0, 0, {2, 3}), id(4, 0, 2, {}), id(5, 0, 2, {})}) ==
                  std::vector<int>({2, 4}),
              "a pair-matched core is not taken by a sibling group of the same number");
        check(detail::core_owners({id(6, 0, 6, {}), id(7, 0, 6, {6, 7})}) == std::vector<int>({6}),
              "a CPU whose own list is missing joins the sibling group that names it");
    }
    {   // the core classes from fixtures: the capacities as published, and the kernel's lists where it gives them
        const auto fast = [](std::vector<long> caps, const std::vector<char>& core, const std::vector<char>& atom, std::vector<int> cpus = {}) {
            std::vector<int> out;
            for (size_t i = 0; cpus.size() < caps.size(); ++i) cpus.push_back((int) i);
            const detail::CoreClasses c = detail::core_classes(cpus, caps, core, atom);
            for (size_t i = 0; c.hybrid && i < caps.size(); ++i)
                if (caps[i] > c.split) out.push_back(cpus[i]);
            return out;
        };
        const std::vector<int> two{0, 1}, none;
        check(fast({1024, 1024, 774, 774, 312}, {1, 1}, {0, 0, 1, 1}) == two,
              "efficient cores beside low-power ones are no performance cores");
        std::vector<long> caps{1024, 774, 312};
        check(detail::core_classes({0, 1, 2}, caps, {1}, {0, 1}).listed && caps.back() == detail::CoreClasses::kLowPower,
              "and the CPU in neither list is the low-power one");
        // CPUs 0-1 performance, 2-3 efficient, 4-5 low-power, and an affinity mask that leaves one class out
        const std::vector<char> core{1, 1}, atom{0, 0, 1, 1};
        check(fast({1024, 1024, 312, 312}, core, atom, {0, 1, 4, 5}) == two, "low-power cores alone beside the performance cores are the slow class");
        check(fast({774, 774, 312, 312}, core, atom, {2, 3, 4, 5}) == std::vector<int>({2, 3}), "and so they are beside the efficient cores alone");
        check(fast({312, 312}, core, atom, {4, 5}) == none, "low-power cores alone are one class");
        check(fast({1024, 1024, 1024, 1024}, {1, 1}, {0, 0, 1, 1}) == two, "the lists split capacities that are all the same");
        check(fast({-1, -1, -1, -1}, {1, 1}, {0, 0, 1, 1}) == two, "and stand in where none are published");
        check(fast({1024, 1009, 512, 512}, {}, {}) == two, "without the lists the capacities split at their midpoint");
        check(fast({1024, 1009, 1024, 1009}, {}, {}) == none, "and capacities within 10% are one class");
    }
    const CpuTopology all = detect_cpu_topology(false, CpuAffinity::All);
    check(!all.worker_cores.empty(), "at least one worker core is found");
    check(all.host_core == -1, "without skip_first no core is reserved");
    check(all.p_cores >= 1, "at least one performance core is counted");
    bool unique = true;
    for (size_t i = 0; i < all.worker_cores.size(); ++i)
        for (size_t j = i + 1; j < all.worker_cores.size(); ++j) unique &= all.worker_cores[i] != all.worker_cores[j];
    check(unique, "no core is listed twice");

    const CpuTopology skip = detect_cpu_topology(true, CpuAffinity::All);
    if (all.worker_cores.size() > 1) {
        check(skip.host_core == all.worker_cores.front(), "skip_first reserves the first core for the host");
        check(skip.worker_cores.size() + 1 == all.worker_cores.size(), "and takes it out of the workers");
    }
    for (CpuAffinity a : {CpuAffinity::Auto, CpuAffinity::PCores}) {
        const CpuTopology t = detect_cpu_topology(false, a);
        check(!t.worker_cores.empty(), "a hybrid-aware ordering still finds cores");
    }
    {   // allowed_cpus
        const std::vector<int> allowed = allowed_cpus();
        bool sorted_unique = !allowed.empty();
        for (size_t i = 1; i < allowed.size(); ++i) sorted_unique &= allowed[i - 1] < allowed[i];
        check(sorted_unique, "the allowed CPUs come sorted and deduplicated");
        const int here = current_cpu();
        check(here < 0 || std::find(allowed.begin(), allowed.end(), here) != allowed.end(),
              "the processor this thread runs on is one it may run on");
        bool covers = true;
        for (int c : all.worker_cores) covers &= std::find(allowed.begin(), allowed.end(), c) != allowed.end();
        check(covers, "every worker core is one the process may run on");
    }
    {   // parse_cpu_list
        std::vector<int> cpus;
        check(parse_cpu_list("24,26,30-31", cpus) && (cpus == std::vector<int>{24, 26, 30, 31}),
              "a list parses to a sorted deduplicated set");
        check(parse_cpu_list("0-3", cpus) && (cpus == std::vector<int>{0, 1, 2, 3}), "a range fills in");
        check(parse_cpu_list("5,5", cpus) && (cpus == std::vector<int>{5}), "duplicates collapse");
        check(!parse_cpu_list("", cpus), "an empty name is refused");
        check(!parse_cpu_list("a", cpus), "a non-number is refused");
        check(!parse_cpu_list("31-30", cpus), "a reversed range is refused");
        check(!parse_cpu_list("-1", cpus), "a negative CPU is refused");
        check(!parse_cpu_list("24,", cpus), "a trailing comma is refused");
        check(!parse_cpu_list("24,,26", cpus), "an empty token is refused");
        check(!parse_cpu_list("1048576", cpus), "a CPU past the kernel's list is refused");
    }
    {   // derive_aux_cpus on made-up machines
        const std::vector<std::vector<int>> g{{0, 28}, {1, 29}, {2, 30}};
        check(derive_aux_cpus(g, 0, {1, 2}) == std::vector<int>({28}), "the host's siblings come first");
        const std::vector<std::vector<int>> g2{{0, 28}, {1, 29}, {2, 30}, {3, 31}};
        check(derive_aux_cpus(g2, 0, {1, 2}) == std::vector<int>({28, 3, 31}),
              "a whole spare core comes after the siblings");
        check(derive_aux_cpus(g2, 0, {1, 2, 3}) == std::vector<int>({28}), "with no spare core, only the siblings");
        check(derive_aux_cpus({{0, 28}, {1, 29}}, 0, {28}) == std::vector<int>({1, 29}),
              "a sibling a worker sits on is left, the spare core is taken");
        check(derive_aux_cpus({{0, 28}, {1, 29}, {2, 30}}, 0, {28, 1, 2}).empty(), "every core taken leaves nothing");
        check(derive_aux_cpus({{0}, {1}}, 0, {1}).empty(), "nothing spare gives nothing");
        check(derive_aux_cpus({}, 5, {}).empty(), "an unnamed topology gives nothing");
        check(derive_aux_cpus({{5, 3, 4}}, -1, {}) == std::vector<int>({3, 4, 5}),
              "spare cores are sorted and the host's absence changes nothing");
    }
    {   // the real machine's groups and what derives from them
        if (all.core_groups.empty()) {
            std::printf("cpu the OS names no core identity here: the group and aux cases are skipped\n");
        } else {
            bool disjoint = true, covered = true;
            for (size_t i = 0; i < all.core_groups.size(); ++i)
                for (size_t j = i + 1; j < all.core_groups.size(); ++j)
                    for (int c : all.core_groups[i])
                        for (int d : all.core_groups[j]) disjoint &= c != d;
            for (int c : all.worker_cores) {
                bool in = false;
                for (const auto& g : all.core_groups) in |= std::find(g.begin(), g.end(), c) != g.end();
                covered &= in;
            }
            check(disjoint, "no CPU sits in two core groups");
            check(covered, "every worker core is in a group");
            const std::vector<int> aux = derive_aux_cpus(all.core_groups, skip.host_core, skip.worker_cores);
            bool clean = true;
            for (int c : aux) {
                clean &= std::find(skip.worker_cores.begin(), skip.worker_cores.end(), c) == skip.worker_cores.end();
                clean &= c != skip.host_core;
                clean &= std::count(aux.begin(), aux.end(), c) == 1;
            }
            check(clean, "derived aux CPUs are none a worker's, not the host's, each listed once");
        }
    }

#if defined(_WIN32)
    PROCESSOR_NUMBER target{};
    GetCurrentProcessorNumberEx(&target);
    const int cpu = target.Group * 64 + target.Number;
    std::promise<void> start;
    auto ready = start.get_future();
    int observed = -1;
    std::thread worker([&] {
        ready.wait();
        observed = current_cpu();
    });
    check(!pin_thread_to_cpus(worker, {}), "Windows rejects an empty processor set");
    check(!pin_thread_to_cpus(worker, {cpu, cpu + 64}), "Windows rejects a set spanning processor groups");
    check(pin_thread_to_cpus(worker, {cpu}), "Windows pins a worker to the requested logical processor");
    GROUP_AFFINITY actual{};
    check(GetThreadGroupAffinity(worker.native_handle(), &actual) &&
              actual.Group == target.Group && actual.Mask == (KAFFINITY(1) << target.Number),
          "Windows reports the requested worker affinity");
    start.set_value();
    worker.join();
    check(observed == cpu, "the pinned worker runs on the requested logical processor");
    check(pin_current_thread(cpu), "Windows pins the calling thread to one logical processor");
    mark_thread_owned();
    check(!place_other_threads({cpu}, {}), "Windows places no threads: there is no thread enumeration there");
    restore_placed_threads();
#endif

#if defined(__linux__)
    {
        const auto host_groups = cpu_l3_groups();
        const auto target = std::find_if(all.worker_cores.begin(), all.worker_cores.end(), [&](int cpu) {
            return std::any_of(host_groups.begin(), host_groups.end(), [cpu](const auto& group) {
                return std::binary_search(group.begin(), group.end(), cpu);
            });
        });
        if (target != all.worker_cores.end()) {
            std::promise<void> start;
            auto ready = start.get_future();
            std::vector<std::vector<int>> scoped, unscoped;
            std::thread worker([&] {
                ready.wait();
                scoped = cpu_l3_groups(true);
                unscoped = cpu_l3_groups();
            });
            const bool pinned = pin_thread_to_cpus(worker, {*target});
            start.set_value();
            worker.join();
            if (pinned) {
                check(scoped == std::vector<std::vector<int>>{{*target}}, "L3 worker groups respect inherited CPU affinity");
                check(unscoped == host_groups, "unrestricted L3 reporting still sees the host topology");
            } else {
                std::puts("cpu the OS refused worker pinning: the L3 affinity cases are skipped");
            }
        } else {
            std::puts("cpu no available CPU belongs to an L3 group: the L3 affinity cases are skipped");
        }
    }

    if (all.is_hybrid) {
        check(all.p_cores > 0 && all.e_cores + all.low_power_cores > 0, "a hybrid processor has cores of both classes");
        check(all.p_cores + all.e_cores + all.low_power_cores == (int) all.worker_cores.size(),
              "and the classes add up to its cores");
    }
    // An x86 kernel names a hybrid processor's classes in its hybrid PMUs' CPU lists, whatever cpu_capacity it
    // publishes: where this process may run on CPUs of both lists, the topology must say hybrid.
    {
        const auto listed = [](const char* path, const std::vector<int>& cpus) {
            std::FILE* f = std::fopen(path, "r");
            if (!f) return -1;
            int lo = 0, hi = 0, n = 0;
            for (;;) {
                const int got = std::fscanf(f, "%d-%d", &lo, &hi);
                if (got < 1) break;
                if (got == 1) hi = lo;
                for (int c : cpus) n += c >= lo && c <= hi;
                if (std::fgetc(f) != ',') break;
            }
            std::fclose(f);
            return n;
        };
        const int n_core = listed("/sys/devices/cpu_core/cpus", all.worker_cores);
        const int n_atom = listed("/sys/devices/cpu_atom/cpus", all.worker_cores);
        const int n_low = (std::max)(0, listed("/sys/devices/cpu_lowpower/cpus", all.worker_cores));
        if (n_core > 0 && n_atom > 0) {
            check(all.is_hybrid, "the kernel's hybrid CPU lists make the topology hybrid");
            check(all.p_cores == n_core, "the performance cores are the cpu_core list's");
            check(all.e_cores == n_atom, "the efficient cores are the cpu_atom list's");
            check(all.low_power_cores == n_low, "the low-power cores are the cpu_lowpower list's");
        } else {
            std::printf("cpu the kernel lists no hybrid classes here: the hybrid cases are skipped\n");
        }
    }
    // Live placement. Every thread wears a single-CPU mask, so each outcome is observable: a moved thread
    // runs on the target and nowhere else, an owned thread and one pinned to a worker's CPU stay where they
    // were. Restore is observable the same way: the moved thread comes back to its pinned CPU.
    {
        int target = -1;
        for (const auto& g : skip.core_groups)
            for (int c : g)
                if (c != skip.host_core &&
                    std::find(skip.worker_cores.begin(), skip.worker_cores.end(), c) == skip.worker_cores.end()) {
                    target = c;
                    break;
                }
        if (target < 0 || skip.worker_cores.empty() || skip.host_core < 0) {
            std::printf("cpu no spare CPU to place threads on: the placement cases are skipped\n");
        } else {
            const int worker_cpu = skip.worker_cores.front();
            struct Watcher {
                std::atomic<int> cpu{-1};
                std::atomic<bool> ready{false}, stop{false};
            };
            const auto spin = [](Watcher* w) {
                while (!w->stop.load(std::memory_order_relaxed)) {
                    w->cpu.store(current_cpu(), std::memory_order_release);
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
            };
            const auto wait_ready = [](Watcher* w) {
                while (!w->ready.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            };
            Watcher moved_w, guard_w, owned_w;
            std::thread moved_th, guard_th, owned_th;
            const auto refused = [](Watcher* w) {
                w->cpu.store(-2);
                w->ready.store(true, std::memory_order_release);
            };
            moved_th = std::thread([&] {
                if (!pin_current_thread(skip.host_core)) return refused(&moved_w);
                moved_w.ready.store(true, std::memory_order_release);
                spin(&moved_w);
            });
            guard_th = std::thread([&] {
                if (!pin_current_thread(worker_cpu)) return refused(&guard_w);
                guard_w.ready.store(true, std::memory_order_release);
                spin(&guard_w);
            });
            owned_th = std::thread([&] {
                if (!pin_current_thread(skip.host_core)) return refused(&owned_w);
                mark_thread_owned();
                owned_w.ready.store(true, std::memory_order_release);
                spin(&owned_w);
            });
            wait_ready(&moved_w);
            wait_ready(&guard_w);
            wait_ready(&owned_w);
            if (moved_w.cpu.load() == -2 || guard_w.cpu.load() == -2 || owned_w.cpu.load() == -2) {
                std::printf("cpu the OS refused a placement: the placement cases are skipped\n");
            } else {
                mark_thread_owned();   // the main thread stays where it is
                const bool placed = place_other_threads({target}, {worker_cpu});
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                check(placed, "the sweep moved at least one thread");
                check(moved_w.cpu.load() == target, "a thread nobody owns moves to the aux set");
                check(guard_w.cpu.load() == worker_cpu, "a thread pinned to a worker's CPU is left alone");
                check(owned_w.cpu.load() == skip.host_core, "an owned thread is left alone");
                restore_placed_threads();
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                check(moved_w.cpu.load() == skip.host_core, "restore puts the moved thread back on its original mask");
            }
            moved_w.stop.store(true, std::memory_order_relaxed);
            guard_w.stop.store(true, std::memory_order_relaxed);
            owned_w.stop.store(true, std::memory_order_relaxed);
            moved_th.join();
            guard_th.join();
            owned_th.join();
            if (target >= 0 && moved_w.cpu.load() != -2) {
                // the remembered placement: self-placement pins the caller, the sweep re-runs on a fresh thread,
                // an empty set is a no-op
                Watcher again_w;
                std::thread again_th([&] {
                    if (!pin_current_thread(skip.host_core)) return refused(&again_w);
                    again_w.ready.store(true, std::memory_order_release);
                    spin(&again_w);
                });
                wait_ready(&again_w);
                set_aux_placement({target}, {worker_cpu});
                check(place_current_thread(), "self-placement pins the calling thread");
                check(current_cpu() == target, "the caller runs on the aux CPU");
                check(sweep_aux_threads(), "the remembered sweep moves the threads again");
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                check(again_w.cpu.load() == target, "the fresh thread lands on the aux CPU");
                restore_placed_threads();
                again_w.stop.store(true, std::memory_order_relaxed);
                again_th.join();
                set_aux_placement({}, {});
                check(!place_current_thread() && !sweep_aux_threads(), "an empty placement leaves both no-ops");
                {   // a mark that outlives its thread is dropped once its tid leaves the listing — the kernel
                    // can lag a joined thread's release, so the drop is polled for, and a listed tid cannot be
                    // reused, so keeping the mark until then shields nobody by mistake
                    const size_t marks = owned_thread_count();
                    std::thread dead([] { mark_thread_owned(); });
                    dead.join();
                    bool dropped = false;
                    for (int i = 0; i < 100 && !dropped; ++i) {
                        place_other_threads({target}, {worker_cpu});
                        dropped = owned_thread_count() == marks;
                        if (!dropped) std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    }
                    check(dropped, "a placement drops the mark of a thread that died");
                }
            }
        }
    }
#endif

    return failures ? 1 : 0;
}
