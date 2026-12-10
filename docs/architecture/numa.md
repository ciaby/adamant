# NUMA placement

[简体中文](../zh/architecture/numa.md) — the thread-pinning side is [cpu-pinning](cpu-pinning.md).

On a machine with two or more memory nodes the engine places the tier's memory deliberately against its readers
instead of letting first touch decide. One mechanism:

- **NUMA split** — `--numa-split auto`, the default. The pool's workers divide into one slice per node, each slice
  computes a row range of every expert, and the tier's memory is placed per slice so a slice reads its own node.
  Every core stays active: the split divides the workers over the nodes they already sit on, it confines nothing.
  Auto splits when the machine and the model allow it — pinned workers spanning exactly two nodes with balanced
  slices, and a tier that keeps its slots — and stays off without a line when they do not.  `on` forces the plan
  and says why it cannot run; `off` never plans.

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

The decisions themselves are pure functions of these answers — no threads, no globals — so a test feeds them a
made-up machine (fake sysfs tree, mock core lists) and asserts the plan and the refusal text.

## NUMA split

Decided once when the pool is built, before any worker starts, never revised.  The refusal is logged when the
operator forced the flag (`--numa-split on`); auto stays silent.  The decision refuses when:

- the pool's threads are not pinned (a slice is meaningless on a floating thread) — checked first: pinning is
  what makes the node map exist at all;
- fewer than two threads, the OS naming no worker's node, or the threads span other than exactly two nodes;
- the slices are unbalanced — a slice with under half the other's threads would be the straggler of every batch
  (`min * 2 >= max`);
- the tier moves experts between its slots: Adamant's LRU promotion copies an expert's bytes through RAM, and the
  split needs fixed slots (Strata refuses its exchange-rotate for the same reason). v1 refuses the split when the
  model's tier promotes; keeping promotion inside one slice is a later decision.

### Work division

Rows are partitioned, experts are not: every slice computes every expert, a different row range of it. Slice `k` of
`n` slices takes rows `[rows * k / n, rows * (k + 1) / n)` of each expert's gate/up and down work, and the slice's
task count scales with the slice's workers. Task geometry stays the pool's today: quarter-size tail parts so early finishers
pick up short work, the gate/up-then-quantize-then-down dependency per expert through the existing `fused_` counters —
both slices' parts are in the one batch, so the per-expert ready flag works across slices unchanged.

Each slice gets its own claim head: an `alignas(64)` block with the pool's existing packed `epoch << 32 | njobs << 16
| index` word and the same epoch-tagged CAS (the grouped mode's `ghead_`/`claim_from` is the working pattern). A slice
batch stores every slice head with its epoch and gives the shared head the epoch with no tasks — only the slices'
claims answer during it, and an idle batch still claims through the shared head. A slice's workers claim their own
slice alone: a slice never steals another's, so its reads stay on its node. Park and done are counted per slice and
summed for `wait_parked` and `wait_done`; the diagnostics dump and both stall messages carry the per-slice counters.

The grouped L3 mode and the split do not run together: grouped mode re-pins the workers per L3 group, which is a
different partition of the same threads.

### Memory placement

Linux, and only when the split runs. The tier's spans are allocated without huge pages when placement is on: a 2 MiB
huge page belongs wholly to the node of whoever faults it, and the split's row ranges interleave inside every blob —
the row midpoint and each role region's size are slice boundaries the model's geometry fixes — so a huge page always
holds bytes of both slices and lands on the node that faulted it first, leaving the other slice reading it remotely.
This is geometry, not mechanism: on the dual-socket dev box transparent huge pages realize fully and fault roughly
twice as fast as base pages, and `cuMemHostRegister` does not split them. Making the pages slice-pure would mean
rearranging the arena into per-slice partial blobs, but the GPU cache fill, the prefill gather, the loan, the peer
and the RAM homes all copy a whole blob's contiguous bytes and would read the wrong layout; the only slice-pure
layout that keeps them working assigns whole experts to slices, trading the row split's guaranteed balance for
per-expert variance. Huge pages stay off under the split — upstream converges: Strata advises `MADV_NOHUGEPAGE` on
its NUMA arena for the same reason. The pages are then placed by first touch, not `mbind` —
binding ~100k ranges would split the arena into more VMAs than `vm.max_map_count` allows, and Strata's measurement
is that first touch follows the touching thread at run granularity:

1. one helper thread per slice, each pinned to its slice's first core, faults in its slice's page ranges before the
   loader writes — a byte per 4 KiB page, and the byte is written, not read: a read fault on a fresh anonymous page
   maps the shared zero page and allocates no page;
2. the loader's fill threads copy the pack bytes into the already-resident pages — a copy into a resident page never
   migrates it;
3. the ordinary registration (`cudaHostRegister`, or the lock fallback) then pins the pages where they are, which
   freezes the placement: registered and locked pages are unmigratable, and the balancing scanner skips them.

After registration the engine samples pages per slice with a `move_pages` query and logs each node's share; under
95% on the intended node it logs that the split runs with remote reads, with the cause it could see (a faulting
thread was not pinned, the layout did not name the blobs).

### Sizing

With the split on, the free-RAM figure the tier is sized against is per-node: the smallest node's `MemFree` (from
`/sys/devices/system/node/nodeN/meminfo`) times the node count, bounded by the global figure — what an even spread
would find. It only lowers the number; it never refuses and never caps.

### Windows

The host-VMM allocation path already places host memory on the current adapter's host NUMA node
(`CU_MEM_LOCATION_TYPE_HOST_NUMA`), so allocation is node-aware there today. The detection seam has a Windows body
(`RelationNumaNode`), but the split is Linux-tested only; on Windows it stays off until someone measures it there,
and the engine says so when the flag is on.

## Ordering

1. `--aux-cpus` is configured — the set is resolved and remembered before the start spawns anything
   ([cpu-pinning](cpu-pinning.md));
2. the pool is built; the split decision happens in its constructor;
3. the host thread pins, then the sweep runs again ([cpu-pinning](cpu-pinning.md));
4. tier memory placement reads the pool's live split plan — the pool is built before the tier, as today.

## Flags plumbing

`--numa-split off|auto|on` (default `auto`) follows the same chain as `--aux-cpus` (see [cpu-pinning](cpu-pinning.md)):
options fields, parser and validation, help, `LoadRequest`, `ExpertTierSpec`, pool constructor. The decision line is
a plain log line — one for the split's plan, and a refusal's one only when the flag was forced (`on`) — and the
`auto flags:` line the server parses keeps its shape.

## Tests and the gate

- Pure decisions on fake trees: node counting (memory-only nodes skipped), the split's refusal matrix (one node,
  three nodes, unbalanced, unpinned, promotion active), and the sizing arithmetic.
- Pool parity under the split: `pool_native_test`'s bitwise comparison against the serial reference, with the split's
  test mode (slice `j % 2`, no memory placement) — same rows, same math, byte-identical outputs.
- A made-up two-node machine through the injected sysfs root: the split runs, the off switch wins, a one-node
  machine's worker count and cores are unchanged with the split code present.
- Real machine, single node: every log line and every output identical to the split code being absent.
- A/B on the dual-socket dev box (labeled with the GPU power limit): decode tokens/s and the per-layer pool time for
  split off / on. The numbers gate the default; greedy identity is the quality check, since no kernel or reduction
  order changes — if numerics move at all, the paired PPL/KLD run decides.
