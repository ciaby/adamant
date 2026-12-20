# Ada optimization review log

Follow-up work picked from the read-only codebase review. Same card and protocol as
[ada-optimizations](ada-optimizations.md): one RTX 4070 SUPER 12 GB at an enforced 220 W limit, CUDA 13.4, single
card; Qwen4-35B-A3B IQ3_S pack with DFlash 2 and the saved profile unless noted.

## Item 1: Qwen4 decode CPU-expert misses (pool dispatch)

The production decode window (device-planned MoE tail, tags mode) waits in `dm_combine4_kernel` for the host's
CPU-pool word on layers whose routed entries include CPU experts. `--wait-stats` is not the production path: it
turns tags off (a separate wait kernel per layer) and ran conv 152.8 t/s against 192-196 t/s without it, so its
per-layer wait figures are not used here. Temporary host and GPU probes (reverted after the measurement):

- Host pool dispatch on layers with CPU jobs took ~146 us on average at T 3.2 (plan ~20, activation quantize ~5,
  run ~120). The GPU's own pre-combine work is ~70-80 us at T 3 and ~160 us at T 8, so the GPU stalls ~60 us on
  each of the ~20 such layers a T-3 window has.
- Per job count, the old pool batch had a flat ~130 us floor: 1 job 131 us, 2 jobs 136, 3-4 156, 5+ 255. With
  `kTasksPerThreadAvx2 = 8` a one-expert batch is split into ~350 tasks whose claim and completion atomics cost
  more than the load balance they buy.

Change: `ExpertPool::split_multi_batch` (`src/kernels/cpu/pool.cpp`) scales the AVX2 tasks per thread with the
batch size, `2 + (nb - 1) / 2` capped at `kTasksPerThreadAvx2` (2 at 1-2 jobs, 3 at 3-4, ..., 8 from 13). The
AVX-512 and EXL3 constants are unchanged. No arithmetic moves: a task only cuts rows.

Measurements (same seed, the temporary probes on both arms):

| Probe | Before | After |
| --- | ---: | ---: |
| pool call, layers with jobs (T 3.21) | 146.3 us | 107.0 us |
| 1 job / 2 jobs / 5+ jobs | 131 / 136 / 255 us | 76 / 112 / 261 us |
| pool call, layers with jobs (struct blocks, T 7.7-7.9) | 132-136 us | 94-102 us |
| GPU combine wait (T 3.21 block) | 1.351 ms/window | 1.087 ms/window |
| GPU combine wait (T 3.52 block) | 0.558 ms/window | 0.336 ms/window |
| GPU combine wait (T 6.29 block) | 0.823 ms/window | 0.717 ms/window |
| `basalt-bench -t conv,struct,prose --seed 1` | conv 192.4, struct 421.2 t/s | conv 195.2, struct 422.0 t/s |

The final clean run reads conv 195.8, struct 421.8, prose 167.6 t/s. Host scheduling swung whole runs by up to
20% (the same build read 144 and 196 t/s on conv at different times), so the pool and GPU-wait numbers are the
clean comparison.

Quality: no numerics change. `pool_native_test` passes (603 runs over 9 formats, and again with `--slices`:
every output row bitwise equal to the serial reference, 0 mismatches). `tools/greedy_identity.py` against the
pre-change binary on the three fixtures (300 tokens) prints `GREEDY IDENTICAL`.

## Item 2: Mistral 5 prompt expert MMQ (mul_mat_q)

The Step 2 profile's 35.1 s of `mul_mat_q` (71% of pp65536's 49.7 s GPU kernel time; 1624 calls = up + down over
29 layers at 28 chunks, 21.6 ms a call) is not tile-width bound. At a 2048-row chunk the 20,480 pairs divide over
512 experts (~40 rows each), so every expert takes one J=128 tile (I=128): 65,536 issued columns for 20,480 real
rows, a 3.2x padding. The kernel still issues ~19 TFLOP/s, above the 16.8 TFLOP/s microbench: the cost is the
MXFP4 tile load (each tile dequantizes its I x K weight blocks), not the MMA.

A temporary `opt_rows` hook on `-p 4096,16384` (engine t/s) with smaller J: J=128 800 / 864; J=96 781 / 842 (-2.5%);
J=64 743 / 802 (-7%); J=48 596 / 641 (-26%). A smaller J multiplies tiles (weight reloads) faster than it cuts MMA.

Chunk width is the other axis: the build forms passes of 13 chunks of 2048 rows (26,624 rows), staging a layer's
experts once per pass. A 4096-row chunk (80 rows an expert, half the tiles) misses the fit by 194 MiB at 64K after
all 5.33 GiB of copies are lent (need 6066 MiB, 5872 available). Lowering the temporary margin to 48 MiB made 4096
fit, but left no room for extra chunks in a pass (pass of 1): every chunk then staged all 512 experts again and the
run took 66.4 s (902 t/s) against 47.6 s (1246 t/s) at 2048 rows in a 13-chunk pass. Staging per pass, not chunk
width alone, sets the trade.

The workable fix is fusing the expert product across 2-3 chunks of a pass (80-120 rows in one J=128 tile: 2-3x
fewer tiles and weight loads). For 2 chunks it needs about 0.6 GB more scratch (hf/hq/xq_g/ex_rows plus a per-chunk
xa and latent), competing with the ~0.9 GB pass spare, so the pass shrinks from 13 to about 5 chunks. Not done:
the pass loop in mistral5's prompt path needs per-chunk routing/latent state and the buffer work first.
