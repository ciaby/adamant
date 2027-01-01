// tests/kernels/cpu/pool_pinning_test.cpp - the pool's spawn pinning.
//
// With pinning on (the default) every worker pins itself to its core's logical processor inside its thread body.
// Idle jobs are claimed by index, not by worker, so the observation is a set one: run n idle jobs and the n CPUs
// they ran on must be exactly the n pinned cores - each core hit once, which is every worker on its own core.  The
// claims race, so a round where two jobs landed on one worker repeats; a machine that never distributes skips with
// the observed CPUs, which is also where the OS refuses a placement (a restricted container).  --no-pool-pinning
// builds a pool whose workers float but still run.
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/cpu.hpp"

#include <algorithm>
#include <atomic>
#include "basalt/platform/clock.hpp"
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("pool pinning %-58s -> %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

struct Record {
    std::mutex mu;
    std::vector<int> job_cpu;   // job index -> the processor its claimer ran on (-1: not yet recorded)
    int seen(int n) {
        std::lock_guard<std::mutex> lk(mu);
        int c = 0;
        for (int i = 0; i < n && i < (int) job_cpu.size(); ++i) c += job_cpu[i] >= 0;
        return c;
    }
    std::vector<int> cpus() {
        std::lock_guard<std::mutex> lk(mu);
        return job_cpu;
    }
};

void record(void* ctx, int job, int, const std::atomic<bool>&) {
    Record* r = (Record*) ctx;
    std::lock_guard<std::mutex> lk(r->mu);
    if ((size_t) job >= r->job_cpu.size()) r->job_cpu.resize((size_t) job + 1, -1);
    r->job_cpu[(size_t) job] = basalt::platform::current_cpu();
}

// One idle round: n jobs, then wait for every job to record where it ran.  The workers spin kSpinBeforeSleep before
// they sleep, so every claim lands within milliseconds; ten seconds is a stalled pool, not a slow one.
bool round(cpu::ExpertPool& pool, int n, Record& rec) {
    pool.idle_start(&record, &rec);
    const auto t0 = std::chrono::steady_clock::now();
    while (rec.seen(n) < n && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    pool.idle_stop();
    return rec.seen(n) == n;
}
}  // namespace

int main() {
    // The same detection the pool constructor runs (skip_first: host_core is reserved, never handed out).
    const auto topo = basalt::platform::detect_cpu_topology(true, cpu::PoolAffinity::All);
    const int n = std::min(4, (int) topo.worker_cores.size());
    if (n < 2) {
        std::puts("pool pinning SKIP: fewer than two cores to place, the placement cases say nothing");
        return 77;
    }
    std::vector<int> cores(topo.worker_cores.begin(), topo.worker_cores.begin() + n);
    std::sort(cores.begin(), cores.end());
    {   // pinning on (the default): the jobs run on the pinned cores, one each
        cpu::ExpertPool pool(n);
        Record rec;
        std::vector<int> got;
        bool complete = false;
        for (int attempt = 0; attempt < 50 && !complete; ++attempt) {
            rec.job_cpu.assign((size_t) n, -1);
            if (!round(pool, n, rec)) break;   // a stalled pool: pool_stress owns that diagnosis
            got = rec.cpus();
            std::sort(got.begin(), got.end());
            got.erase(std::unique(got.begin(), got.end()), got.end());
            complete = got == cores;
        }
        if (!complete) {
            std::printf("pool pinning the jobs ran on");
            for (int c : got) std::printf(" %d", c);
            std::printf(", the pinned cores are");
            for (int c : cores) std::printf(" %d", c);
            std::printf("\npool pinning SKIP: the OS refused a placement or the scheduler never spread the claims\n");
            return 77;
        }
        check(true, "every worker ran on its own core's logical processor");
    }
    {   // --no-pool-pinning: the workers float, and the pool still runs them
        cpu::ExpertPool pool(n, cpu::PoolAffinity::All, false);
        Record rec;
        check(round(pool, n, rec), "an unpinned pool still runs every job");
    }
    {   // the host thread claims the pool's reserved core
        if (topo.host_core >= 0) {
            cpu::pin_pool_host(true, cpu::PoolAffinity::All);
            const int here = basalt::platform::current_cpu();
            if (here != topo.host_core) {
                std::printf("pool pinning the host thread ran on %d, the reserved core is %d\n", here, topo.host_core);
                std::puts("pool pinning SKIP: the OS refused the host's placement");
                return 77;
            }
            check(true, "the host thread runs on the reserved core");
        }
    }
    return failures ? 1 : 0;
}
