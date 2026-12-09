# NUMA placement

[简体中文](../zh/architecture/numa.md) — the thread-pinning side is [cpu-pinning](cpu-pinning.md).

On a machine with two or more memory nodes the engine places its threads and its RAM-tier memory deliberately
instead of letting first touch decide. Two mechanisms, in order of confidence:

- **card-node restriction** — at start-up the process confines itself to the node the graphics card sits on, before
  any thread and allocation exists. Default on two-node machines, behind guards, opt-out with `--numa-card off`.
  Upstream Strata measured this: decode with CPU experts on a two-socket host read 1.11-1.18 of the two-node default
  over three rounds (their RTX 5090 host — an upstream number, not ours).
- **NUMA split** — `--numa-split on`, default off. The pool's workers divide into one slice per node, each slice
  computes a row range of every expert, and the tier's memory is placed per slice so a slice reads its own node.
  Opt-in because Strata's own benches record it winning on one two-socket box and losing on another.

The kernel's automatic NUMA balancing is not tuned here (no `MPOL_LOCAL`, no `numa_balancing` seam). That is a
deliberate exclusion: the tier's pages are driver-registered or locked once they land, which makes them unmigratable
and invisible to the balancing scanner, and pinned readers keep their access local, so the residual risk is confined
to the load window before registration.

## Detection

New seams in `src/platform/`, each with a Linux and a Windows body and an injectable root for tests (the
`cgroup_cpu_quota(self, root)` pattern):

- `numa_node_count(root)` — Linux: the `node<digits>` entries under `/sys/devices/system/node` whose `cpulist` holds
  a digit; memory-only nodes (CXL and friends) do not count. Windows: `GetNumaHighestNodeNumber` + 1.
- `cpu_numa_node(cpu)` — Linux: the `nodeM` folder under the cpu's sysfs entry. Windows:
  `GetLogicalProcessorInformationEx(RelationNumaNode)` across groups, the cpu named `group * 64 + index` as
  everywhere else. (Strata records `GetNumaNodeProcessorMaskEx` misreporting on one Windows build; the
  `RelationNumaNode` walk is the body.)
- the card's node — the CUDA host-NUMA id the engine already reads for the host-VMM path
  (`CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`, `src/core/vmm.cpp`), cross-checked on Linux against the card's sysfs
  `numa_node`.

The decisions themselves are pure functions of these answers — no threads, no globals — so a test feeds them a
made-up machine (fake sysfs tree, mock core lists) and asserts the plan and the refusal text.

## Card-node restriction

At start-up, before the pool, the host thread and the helper threads exist, the engine confines the process to the
card's node. It runs only when every condition holds; otherwise nothing changes and the startup line says which one
failed:

- Linux;
- two or more nodes with CPUs, and the process's CPUs span more than one node — a `taskset`, `numactl` or cpuset
  restriction is kept, never widened;
- every card the run uses reports the same known node;
- that node has free memory for the pinned host buffers the engine allocates once threads sit there (the K/V host
  copy and the staging buffers, counted at the full context even when part stays in VRAM);
- no hand placement was asked for (`--aux-cpus` with a list, or `--numa-split on`);
- the CPU is not hybrid;
- the pool keeps its worker count on that node alone: with `--pool-workers N`, the node has N + 1 physical cores; a
  cgroup quota bounds the count alike and is kept.

The restriction is `sched_setaffinity` on the calling thread's process mask at start-up. Everything downstream follows
from it: `detect_cpu_topology` reads the process's own mask, so the pool sizes on the node's cores; the loader's fill
threads first-touch the tier on that node; the workers read locally. One-node machines read the node folder and
nothing else, and behave exactly as before — first-token logits included.

## NUMA split

`--numa-split on`, decided once when the pool is built, before any worker starts, never revised. It suppresses the
card-node restriction (the two want opposite masks). The decision refuses, with its reason, when:

- fewer than two threads, or the threads span other than exactly two nodes;
- the pool's threads are not pinned (a slice is meaningless on a floating thread);
- the slices are unbalanced — a slice with under half the other's threads would be the straggler of every batch
  (`min * 2 >= max`);
- the tier moves experts between its slots: Adamant's LRU promotion copies an expert's bytes through RAM, and the
  split needs fixed slots (Strata refuses its exchange-rotate for the same reason). v1 refuses the split when the
  model's tier promotes; keeping promotion inside one slice is a later decision.

### Work division

Rows are partitioned, experts are not: every slice computes every expert, a different row range of it. Slice `k` of
`n` slices takes rows `[per * k / n, per * (k + 1) / n)` of each expert's gate/up and down work, where `per` is the
batch's task count for the slice. Task geometry stays the pool's today: quarter-size tail parts so early finishers
pick up short work, the gate/up-then-quantize-then-down dependency per expert through the existing `fused_` counters —
both slices' parts are in the one batch, so the per-expert ready flag works across slices unchanged.

Each slice gets its own claim head: an `alignas(64)` block with the pool's existing packed `epoch << 32 | njobs << 16
| index` word and the same epoch-tagged CAS (the grouped mode's `ghead_`/`claim_from` is the working pattern). A batch
stores every slice head with its epoch and leaves the shared head alone; a worker claims its own slice first, then the
shared head — the epoch tag makes the wrong family's claim fail, so no worker reads the mode. Park and done are
counted per slice and summed for `wait_parked` and `wait_done`; the diagnostics dump and both stall messages carry the
per-slice counters, and the pool-phases line gains each slice's elapsed time.

The grouped L3 mode and the split do not run together: grouped mode re-pins the workers per L3 group, which is a
different partition of the same threads.

### Memory placement

Linux, and only when the split runs. The tier's spans are allocated without huge pages when placement is on: a 2 MiB
huge page belongs wholly to the node of whoever faults it, and the slices' byte ranges share pages, so huge pages put
several slices on one toucher's node. TODO: 2 MiB-aligned role padding — pad each expert's role offsets so no huge
page straddles a slice — would keep huge pages under the split; it changes the span geometry, the v8 compact path
included, and is only taken after it is measured. The pages are then placed by first touch, not `mbind` — binding ~100k ranges
would split the arena into more VMAs than `vm.max_map_count` allows, and Strata's measurement is that first touch
follows the touching thread at run granularity:

1. one helper thread per slice, each pinned to its slice's first core, faults in its slice's page ranges (a byte per
   4 KiB page) before the loader writes;
2. the loader's fill threads copy the pack bytes into the already-resident pages — a copy into a resident page never
   migrates it;
3. the ordinary registration (`cudaHostRegister`, or the lock fallback) then pins the pages where they are, which
   freezes the placement: registered and locked pages are unmigratable, and the balancing scanner skips them.

After registration the engine samples pages per slice with a `move_pages` query and logs each node's share; under
95% on the intended node it logs that the split runs with remote reads, with the cause it could see (the paced loop
stopped early, the registration refused, a toucher's pin failed).

### Sizing

With the split on, the free-RAM figure the tier is sized against is per-node: the smallest node's `MemFree` (from
`/sys/devices/system/node/nodeN/meminfo`) times the node count, bounded by the global figure — what an even spread
would find. It only lowers the number; it never refuses and never caps.

### Windows

The host-VMM allocation path already places host memory on the current adapter's host NUMA node
(`CU_MEM_LOCATION_TYPE_HOST_NUMA`), so allocation is node-aware there today. The detection seam has a Windows body
(`RelationNumaNode`), but the split and the restriction are Linux-tested only; on Windows the split stays off until
someone measures it there.

## Ordering

1. card-node restriction (when it runs) — before any thread exists;
2. the pool is built; the split decision happens in its constructor;
3. the host thread pins ([cpu-pinning](cpu-pinning.md));
4. aux CPUs configure and sweep;
5. tier memory placement reads the pool's live split plan — the pool is built before the tier, as today.

## Flags plumbing

`--numa-card auto|off` (default `auto`) and `--numa-split off|on` (default `off`) follow the same chain as
`--aux-cpus` (see [cpu-pinning](cpu-pinning.md)): options fields, parser and validation, help, `LoadRequest`,
`ExpertTierSpec`, pool constructor. The decision lines are plain log lines — one line with the inputs and the
decision when the restriction runs, one for the split's plan or its refusal — and the `auto flags:` line the server
parses keeps its shape.

## Tests and the gate

- Pure decisions on fake trees: node counting (memory-only nodes skipped), the restriction's condition matrix with
  each refusal text, the split's refusal matrix (one node, three nodes, unbalanced, unpinned, promotion active), and
  the sizing arithmetic.
- Pool parity under the split: `pool_native_test`'s bitwise comparison against the serial reference, with the split's
  test mode (slice `j % 2`, no memory placement) — same rows, same math, byte-identical outputs.
- A made-up two-node machine through the injected sysfs root: the split runs, the off switch wins, a one-node
  machine's worker count and cores are unchanged with the split code present.
- Real machine, single node: every log line and every output identical to the split code being absent.
- A/B on the dual-socket dev box (labeled with the GPU power limit): decode tokens/s and the per-layer pool time for
  restriction off / on and split off / on. The numbers gate the defaults; greedy identity is the quality check, since
  no kernel or reduction order changes — if numerics move at all, the paired PPL/KLD run decides.
