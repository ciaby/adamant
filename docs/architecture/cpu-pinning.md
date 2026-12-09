# CPU pinning

[简体中文](../zh/architecture/cpu-pinning.md) — the NUMA side is [numa](numa.md).

Every CPU expert pool worker owns one logical processor, the host thread owns the pool's reserved core, and every other
thread the engine can place runs on a small set that shares no core with a worker. The kernel keeps spinning workers
from stealing each other's cycles and keeps driver and copy threads off the cores the pool waits on. Upstream Strata
measured the cost of leaving them loose on a 16-worker box: the host thread was preempted 5x as often and the
per-layer wait for the host's flag ran 60-155 us instead of 8. Basalt stopped pinning in 0.1.0 without recording a
reason; the seam survived (`platform::pin_thread_to_cpus`, Linux and Windows bodies) and only hy4flash's L3 grouping
still calls it. This design puts pinning back, with the guards Strata's measurements earned.

## The seams

`include/basalt/platform/cpu.hpp` gains two functions beside `pin_thread_to_cpus`:

- `pin_current_thread(int cpu)` — pins the calling thread to one logical processor. Linux: `sched_setaffinity` on self
  through the sized-mask helpers already in `src/platform/affinity_linux.hpp`. Windows: `SetThreadGroupAffinity` on
  self, false when the cpu names no group or the OS refuses.
- `place_other_threads(cpus, worker_cpus)` — moves every thread of the process that is not marked owned to `cpus`.
  Linux: walk `/proc/self/task`, skip the owned tids and dead tids, `pthread_setaffinity_np` the rest. Windows:
  no thread enumeration exists there, so the body places nothing and returns false; engine-created threads pin
  themselves and driver threads keep the OS mask.

Ownership is a small registry in the seam: a tid marks itself owned (pool workers, the host thread), the sweeper never
moves an owned tid, and a thread whose current mask is a single CPU that belongs to a worker is left alone — somebody
pinned it there on purpose. `restore()` puts every moved thread back on the mask it had before the first move.

## The pool

Workers pin themselves at spawn, inside the thread body, before the first park: worker `i` takes
`topo_.worker_cores[i]` (the constructor already detects the topology with `skip_first`, so `host_core` is reserved and
never handed out). A refused pin logs one warn line and the worker runs unpinned — the behavior of
`split_by_groups` today. `set_active_workers` leaves threads as created, so a pin survives it; an inactive worker keeps
its core and claims nothing.

The host thread pins itself to `topo_.host_core` once, at engine start-up, after the pool is built: the pool's
affinity resolution names the reserved core, and the thread that goes on to run the loop claims it. The reservation
is a fiction unless the host is actually put there: the host drains jobs itself between batches, and a host that
floats lands on a worker's core and preempts it.

Ordering at start-up, and it matters:

1. `--aux-cpus` is configured: the set is resolved and remembered before the start spawns anything, so the threads
   that place themselves land on it from their first statement;
2. the pool is built; its workers pin at spawn;
3. the host thread pins to `host_core`, and the sweep runs again — it catches what the start spawned beside the
   pool, the CUDA driver's threads above all.

The grouped mode (`split_by_groups`, hy4flash's L3 groups) re-pins the workers after `wait_parked` and wins over the
spawn pin; the two never fight over the same thread twice in one batch. A shared pool (a split card's second tier) is
one pool: its workers are pinned once.

## Aux CPUs

`--aux-cpus off|auto|LIST`, default `off`.

- `auto` takes the SMT siblings of the host's core first, then every CPU of a physical core that no worker and not the
  host sits on. It never takes a CPU sharing a core with a worker — that would steal the worker's cycles.
- `LIST` (for example `24,26,30-31`) is taken as given, minus the host's and the workers' CPUs, restricted to the CPUs
  the process may run on. A list the process may not use is a parse error.

A set below 2 CPUs — nothing spare, or a lone sibling — is not placed on: one CPU would serialize every thread placed
on it. The feature does nothing and says so in one line.

Threads the engine creates place themselves as their first statement, split by the weight of the work:

- the tier copy threads and the conversation copy call `place_current_thread` — pin to the next CPU of the set,
  round-robin;
- the loader's fill threads and the prefill helpers do heavy work beside the pool (weight processing, quantize and
  pool drive): they mark themselves owned and float, never swept — crammed onto a small set they serialize the very
  work the pool waits for.

The sweep catches what nobody marks — the CUDA driver's threads above all — at start-up and, for the server, at every
request, so a thread the driver spawns mid-run still ends up on the aux set.

## Interactions

- **Containers and cpusets**: `detect_cpu_topology` already derives `worker_cores` from the process's own affinity
  mask, so a restricted process pins only within what it may run on. A cgroup CPU quota still bounds the worker count
  as today; the quota and the mask are read alike.
- **Hybrid CPUs**: the ordering (P-cores, then siblings, then E-cores per `--pool-affinity`) is what it is today;
  pinning follows that order, so `auto` on a hybrid box pins the fast cores first.
- **Windows**: worker and host pinning work through `SetThreadGroupAffinity`; a cpu over 64 in group terms names its
  group. The sweep has no Windows body, so driver threads float there — recorded, not hidden.
- **Diagnostics**: the pool's dump file gains each worker's pinned core next to its state; no engine stderr line the
  server parses changes.

## Flags plumbing

`--aux-cpus` and the pinning switch follow the existing chain: `options.hpp` fields, parsing and validation in
`src/program/cli/arguments.cpp` (the two-if chain, error through `log::error` + return 2), the help entry, the
`LoadRequest` fields in `include/basalt/model/adapter.hpp`, the per-model copy into `ExpertTierSpec`, and the pool
constructor. `--list-flags`, `tools/test_bench_flags.py` and the server's flag cross-check pick a new flag up
automatically. The startup decision lines are plain log lines; the `auto flags:` line the server parses keeps its
shape.

## Tests and the gate

- Pure decisions on synthetic topologies (the `cgroup_cpu_quota(self, root)` injection pattern): aux derivation —
  siblings of the host core first, whole spare cores after, nothing shared with a worker, empty when nothing is spare;
  list parsing and restriction.
- Real machine, skip where the OS refuses (the `pool_affinity_test` pattern): after construction, every worker's
  `current_cpu()` is its pinned core; the host is on `host_core`; `restore()` brings the masks back.
- Pool parity: `pool_native_test`'s bitwise comparison against the serial reference runs with pinning on — placement
  changes no arithmetic, so the outputs must be byte-identical.
- A/B on the dual-socket dev box (labeled with the GPU power limit): decode tokens/s and the per-layer pool wait with
  pinning off / on and aux off / auto. The numbers gate the default; greedy identity is the quality check, since no
  kernel or reduction order changes.

Measured on the dev box (4070 Super @ 220 W), 512-token rounds, three per config: pinning on 146.9/157.6/154.5 tok/s,
off 151.3/160.4/129.6 — a tie inside the spread, so pinning stays default on, on the mechanism measurements above.
The spread is the finding: a re-run of the on configuration (`--aux-cpus auto`, floored to off — one spare CPU on
this box) decoded 117.7/129.2/122.4, and the pinned-memory registration swung 8-24 s between identical starts. No
stall or refused-pin line in any run; the cause of the swing is not pinned down. Removing the swing is
[numa](numa.md)'s job.
