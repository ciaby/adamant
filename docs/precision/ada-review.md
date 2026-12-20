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

## Item 3: DeepSeek41 on Ada, first profile

The model runs on one 12 GB Ada card untouched by the optimization steps: `DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XS`
with the saved profile (40 layers x 384 experts, `--kv fp8`, `--max-context 8192` for the bench fixtures). Load 43 s
(144.3 GiB placed: 138.8 GiB RAM expert tier, 5.46 GiB dense on the card, 4.69 GiB VRAM copies = 13 of 384 experts
a layer); `-p 4096` read 3878 tokens in 10.0 s (386 t/s engine).

The engine's prefill profile line for that read: attention 740 ms, FFN 7469 ms (81%), Engram 926 ms, other 1073 ms;
layers 1.. 8986 ms (9216 ms a pass). The FFN streams the experts that live in the RAM tier over the Gen3 x16 link
(11.5 GB/s probed) and/or the 43-worker CPU pool; decode stats for the run: 1.1% VRAM hit, 21.7% bus copy, 77.5% CPU
pool (34.8 GB of pool batches in 897 ms, 38.8 GB/s).

That is the hardware limit for this pack on a 12 GB card (a 248 GB pack with 97% of its experts off-card): prompt
throughput is bounded by the link and the host memory, not by a kernel. Remaining levers if DeepSeek41 is pursued:
overlapping the expert streaming with the prompt compute, the CPU pool's AVX2 kernels on the 77.5% decode share,
the Engram pass (926 ms), and the chunk fit.

**Pairing tried and reverted (measured).** Fusing the product across two chunks of a pass was implemented and built:
chunk pairs share one `expert_products` call (`body_pair` in session_forward.cpp, pair scratch in PromptPath, the pass
loop pairing MoE blocks). The pair buffers double ExpertBufs (`hf`, `hq`, `xq_g` and the sort scratch) and add
`pair_xrows`/`pair_xa`/`pair_ids`/`pair_rw`, about 0.7-0.8 GiB at 2048 rows. That ate the pass spare: at pp65536 the
pass fell from 13 chunks to 2 (pp16384's chunks halved from 3840 to 1920), so the run became staging bound: pp4096
802 t/s, pp16384 444 t/s, pp65536 917 t/s against the 805/865/1246 t/s baseline. The buffers must fit beside the
13-chunk pass (the pass spare at 2048 rows is ~0.9 GiB); pairing only pays if the pair's FP32 H does not double, for
example by fusing the up product's relu2 + q8_1 epilogue so `hf` (335 MiB at 2048 rows) goes away.

Decode (same pack/profile, `-t struct --spec 0`, max-context sized to the fixture): 17.8 tok/s over 6461 tokens.
Tier stats: 42.9% VRAM, 15.5% bus copy, 41.6% CPU pool; the pool ran 6.27 TB of batches in 179 s (35 GB/s) - about
1 GB of CPU-computed expert blobs a token at the 138.8 GiB RAM tier's ~9 MB an expert. Decode on 12 GB is bound by
the CPU pool's 43 AVX2 workers and the PCIe copies, the prompt by the expert streaming; any Ada kernel work would
only move the compute share (~10% of the time). A drafter (the pack ships one) and the pool's AVX2 kernels are the
levers, not the prompt products.

## Upstream merge (Basalt main 5da016234)

Merged `origin/main` (203 upstream commits, 328 files) into the fork (`36fe3a98e`). 19 conflicts: 15 mechanical
(delete/modify CI and the old dense_ops split file kept deleted; docs/flags regenerated with `tools/flags/gen.py`
from the merged `data/flags.toml`; cmake test lists combined; `ops.cu` keeps the 32-lane cp16 producer with
upstream's `ld` rename; `streams.cu` keeps the below-sm_90 fallback beside upstream's `step_kernel<3072>`;
`kv_stream.cu` passes `n_q` to the merged `resolve_kernel`; `runtime.cpp` keeps the aux sweep beside upstream's
`bad_alloc` guard; `mistral5.cmake` links `mmq` and `prefill_mxfp8`). Three needed the Ada re-attach:
- `mistral5/prompt.hpp` + `prompt.cpp`: upstream's prompt has no below-12.0 path (0 `mmq`/`BASALT_CUDA_CC`); our
  sm_89 MXFP8 prompt products (`native_mxfp8_prompt_mmvq`/`_relu2_`), the below-12.0 MMQ expert product (moe_mmq +
  `relu2_quantize`), the q8_1 latent quantize inside `experts()`, the MMQ context setup and the below-12.0 buffer
  sizes were re-applied onto upstream's `PromptBuffers`/loan layout and shared `act_` input buffer;
  `kernels_parity.cpp` keeps our `test_mxfp8_prompt`/`test_relu2_quantize` beside upstream's new test headers;
  `bench_mma_peak.cu` guards its block-scaled MMA asm to sm_100+.

Results (220 W, single card): Mistral 5 `-p 4096,16384,65536`: 844 / 866 / 1247 t/s (was 806 / 865 / 1246);
Qwen4 IQ3_S `-t conv,struct,prose --seed 1`: 197 / 436 / 168 t/s (was 196 / 422 / 168). `mistral5_kernels_parity`
passes (incl. `mxfp8 prompt max_rel=5.662e-04`, fused relu2+q8 bench 184 -> 40 us). At 64K the chunk fit is still
188 MiB short of 4096 rows on 12 GB (borrowed-loan buffers now counted: 13-chunk pass of 2048 rows unchanged), so
the Item 2 tile-width lever still needs another ~340 MiB with the pass, e.g. the remaining upstream prompt
sharing/`eb_.xq_h` layout or a smaller `scores` scratch.

## Qwen4 fixed per-window cost (review item 2)

The Step-4 decode trace (267 windows, 4.5 s GPU) puts `hc_fused` at 590 ms/21,627 calls, the `dense_tc` family at
588 ms, `gdn_commit_lazy` at 281 ms/10,420 calls, `bf16_f32_mmvf` at 270 ms, the routing trio at 220 ms, and the
`dm_combine4` waits at 488 ms. A window replay (T=8) shows each layer is ~250 us serial: hc reads ~40 us, GDN qkv/z
pair ~31 us, recurrence ~13 us, out projection ~16 us, router pair + route + dm_route ~16 us, routed gate/up +
SwiGLU + down ~44 us, and a combine wait of ~80-120 us while the host pool computes the layer's CPU experts.

- `gdn_commit_lazy` is not pure commit work: on the side stream it commits the next layer's accepted rows and then
  prefetches that layer's weights into L2 until the combine's CPU wait ends (the trace shows it starting with the
  combine and finishing with it; 2-3 us when `stop` is null). Folding it into the recurrence/norm kernels would
  serialize that work after the wait and lose the weight prefetch, so it is left alone.
- The two-rows-a-warp `gu2` kernel was extended to 2048-wide rows (KC=64) for the A3B pack and measured: kernel
  parity passed bitwise (84 calls per shape, all six grid formats), but on the card `native_gu2_kernel` averaged
  52.1 us against `native_gu_multi_kernel`'s 44.0 us (same 1092 calls, same 64-token trace) and the paired bench did
  not improve; reverted.
- Shared-expert launches (`25897902f`): the FFN read now writes the mixed rows' q8_1 blocks when the shared expert's
  gate comes from the router pair; the projections read them directly and the combine applies the raw gate (same
  sigmoid expression and IEEE multiply as `sigmoid_scale_rows_kernel`). A 64-token serve trace drops
  `native_quantize_q8_1_kernel` 1142 -> 22 calls, `sigmoid_scale_rows_kernel` 1120 -> 0, and
  `native_mmvq_multi_kernel` 15.36 -> 13.21 ms; paired bench conv 198-199 vs 198-199 t/s, struct 434-435 vs
  435-436, prose 170 vs 171-172 (noise). `dec_moe_parity --a3b` and `--iq3s-a3b` pass bitwise; greedy identity
  against the pre-change binary: `GREEDY IDENTICAL` (300 tokens).

## Review item 3: cuBLAS FP16 attribution

The trace's 511 + 360 cuBLAS FP16 kernels (206 ms) are prompt-only: in the 64-token conv serve trace all 746 cuBLAS
launches happen before the decode loop, none during verify windows. They are the Ada prompt path's dense
projections (`prefill/gemm.cu`: Q6_K/Q8_0 dense weights dequantized to FP16 and multiplied by cuBLAS), not DFlash 2
or an FP16 expert path (the pack's experts run MMQ). No decode change is needed; a prompt-speed change would be a
separate native kernel for these dense prompt products.

## Review item 15: AVX2 CPU i-quant pool

The pool's AVX2 build hard-disabled the gathered 64-value IQ3_S/IQ3_XXS/IQ2_S decode (`gather_here()` returned
false without VNNI), while `iq_avx2_test --bench` on the host (Xeon E5-2696 v4, AVX2 only) measured gathered rows
at 3.25 vs 1.79 GB/s for IQ3_S at nt=1 and 2.70 vs 2.08 at nt=2. `gather_here()` now uses the same CPUID
core-type gate as the VNNI build in both builds (commit `83daccd08`): Intel performance cores gather, other
vendors/hybrid E-cores keep the half-at-a-time path. Every output bit is unchanged.

Measurements: `iq_avx2_test` 1406 base/vnni/gathered comparisons 0 failures; `pool_native_test` 603 runs over 9
formats 0 mismatches (also `--slices`). `pool_native_test --bench` one-layer 15 experts x 2 tokens: IQ3_S/IQ4_NL
1105 -> 937 us (31.6 -> 37.3 GB/s), IQ3_S/Q2_0 1156 -> 976 us, 96 experts x 8 tokens IQ3_S/IQ4_NL 16446 -> 13934
us; IQ2_S 931 -> 864 us. In the 64-token conv serve trace, non-outlier `dm_combine4_kernel` calls (1106) dropped
from 82.9 to 71.8 us average (91.7 -> 79.3 ms total). `tools/greedy_identity.py` against the pre-change binary:
`GREEDY IDENTICAL` (300 tokens, 3 requests). Paired `basalt-bench -t conv,struct,prose --seed 1` (clean A/B pair):
198 -> 199 t/s conv, 436 -> 435 struct, 169 -> 171 prose; host noise still dominates whole-run swings.

## Review item 14 dropped

Qwen3.8-Flash-Next on Ada (review item 14) is dropped at the maintainer's request and will not be pursued.

## Review item 6: startup expert fill

Startup timestamps on the Qwen4 IQ3_S pack (serve to READY, 13-15 s): planning/profile load 3.8-4.3 s;
`fault_complement_slices` 2.5-2.6 s (2.87M page faults, one thread per NUMA slice; the calling thread is pinned
to the host core, so only that CPU was available); the Loader pass 3.9-7.7 s (9.44 GiB of card copies at
1.7-4.6 s depending on host load, the rest RAM reads); verify-window capture 0.4 s; prompt warm-up 2 s. The
complement and Loader phases dominate and are slightly noisy on this shared host.

Change (`loader: fault the NUMA complement pages on all the slice's workers`): `ExpertPool::slice_cpus` exposes
each slice's worker CPUs and the fault loop uses up to 8 per slice, keeping each thread pinned to its node.
Faulting drops from 2.5-2.6 s to 1.1 s; the page sample still reports 100% on both nodes.

## Review item 4: draft acceptance / spec budget

A matched spec-budget sweep on the Qwen4 IQ3_S pack (DFlash2, seed 1, same host) gives tg conv/struct/prose:
spec 8 173/412/172, spec 6 199/435/171, spec 4 205/372/173 t/s (the first spec-8 run was in a noisier host
interval; earlier clean spec-8 runs read 198/435/170). Spec 4 costs struct 14% (its acceptance is ~95%, so it
benefits from the wider window) while moving conv at most ~3%; spec 6 matches the clean spec-8 result. The default
window of 8 is kept; no code change.

## Review item 10: Mistral 5 per-request fixed cost

The old ~1.9 s fixed-cost figure was from the 0.9.0 profile. In the current merged build's serve logs, pp4096
(3737 tokens) reads in 5.187 s against 4.64 s at the 806 t/s engine rate (~0.55 s over), pp16384 (14856 tokens)
reads in 17.69 s against 17.21 s at 863 t/s (~0.48 s over), and the middle-depth request's 32 generated tokens
take 0.827 s at 38.7 tok/s. The per-request overhead is now ~0.5 s plus the short decode; it is not a 1.9 s
fixed block to optimize separately.

## Review item 12: Mistral 5 decode profile

A 32-token struct request on the MXFP4 Mistral 5 pack (spec 4, max-context 8192) generated 66.1 tok/s (484 ms)
after a 97-token prompt read (852 ms); the decode cache hit rate was 67.0%. Decode kernel totals: `moe_merge_kernel`
812 calls / 518.7 ms (spin-waiting for the CPU/peer rows), `mx_mmvq_kernel` 4583 / 250.7 ms, staged gate/up and
down 828 calls each / 42 ms, `bf16_f32_mmvf_*` 31.6 ms, `step_rows_kernel` 14.9 ms. The tier served 53.2% of
lookups from the CPU pool, whose batches read 37.45 GB in 687.6 ms (54.5 GB/s). Decode time is therefore dominated
by the off-card expert tier's CPU/RAM bandwidth and the merge wait, not by a single GPU kernel; the CPU pool is
already at the host memory bandwidth ceiling for this pack, so no further decode kernel change is justified here.

## Remaining-item notes

- **Item 5 (Q6_K head remainder)**: the head already has the two-stage Q6_K proxy (`q6k_vhead_parity`; 2.45-3.77x
  vs native MMVQ at 2-8 columns) and exact rescoring; the remaining trace share is ~2.4% with tile-width variation
  already 2.45-3.77x. Left as is rather than risk a near-tie change for little time.
- **Item 11 (`sdsa_attend` sm_89)**: the Step-2 pp65536 profile's `attend_rows_kernel` totals 540 ms of the 48-49 s
  pass (~1.1%, 1216 calls averaging 444 us), not the old 4% estimate; the BF16 MMA pipelined path is already
  in use on sm_89. No change.
- **Item 16 (serve per-request overhead)**: low priority; not addressed.

## Review items 8/9: Mistral prompt MMQ grid bound and chunk fit

The prompt expert product passed `max_rows = max_pairs = rows * top_k` to MMQ, so its grid carried
ceil(max_pairs/128) column tiles per expert instead of ceil(rows/128): with 2048-row chunks, 160 tiles per expert
versus the at most 16 rows/experts need, i.e. 10x excess empty blocks (each returns after the bounds check). Each
token routes to distinct experts, so an expert's row count is at most `rows`; `up.max_rows = rows` is a safe bound.
Tile selection is unchanged (J=128 at both 2048 and 4096 rows) and every real tile is identical; `greedy_identity.py`
against the pre-change binary on the three Mistral 5 fixtures (144 tokens, spec 0) prints `GREEDY IDENTICAL`.

Mistral 5 prompt (`-p 4096,16384,65536`, 220 W, same host): engine 844/866/1247 -> **861/874/2300 t/s**; wall
768/851/2253 t/s on the same run. The 4096-row chunk fit is unchanged (still 188-194 MiB short on 12 GB), so the
remaining item 8/9 work is the FP32 H buffer / chunk fit.

## Review items 8/9: compact grid for the Mistral up product

The up product has no destination id map (`ids = nullptr`, rows are written at sorted pair indices), so the
compact whole-tile per-expert grid was not selected for it: at 2048-row chunks its dense grid launched
`ceil(2048/128) * 32 * 512 = 262144` blocks per layer against `32 * (20480/128 + 512) = 21504` compact slots.
`mmq::Product::compact` opts into the compact grid; both expert products now use it. `prefill_mmq_tiles_test`
checks the compact grid with and without an id map against the dense grid on all 20 formats (all pass), and
`greedy_identity.py` against the pre-change binary prints `GREEDY IDENTICAL` (144 tokens, spec 0).

Mistral 5 prompt (`-p 4096,16384,65536`, 220 W): engine 861/874/2300 -> **860/870/2490 t/s**; wall 767/848/2436 t/s.

## Review items 8/9: fused up-product epilogue, FP32 H removed, pass capacity

The sm_89/sm_86 prompt expert up product wrote FP32 H [max_pairs][4096] (320 MiB at 2048-row chunks,
640 MiB at 4096) and then ran `relu2_quantize` over it. The MXFP4 MMQ writeback now has an optional
epilogue that applies the squared ReLU to the register sums and writes the D4 `block_q8_1_mmq` rows
(codes and scales) directly, the same bits as relu2 + quantize. The exact libdevice tanh sequence
is spelled once in `src/prefill/mmq/relu2_exact.cuh` with rounded intrinsics and the exact ex2/rcp
approximations, so the `--use_fast_math` MMQ instance and the non-fast `relu2_quantize` match; the
fused epilogue is only instantiated for the MXFP4 J=128 tile (the prompt path always selects it).

Parity: `prefill_mmq_tiles_test` compares the epilogue with FP32 product + `relu2_quantize` bit for
bit at 256x512, 6000x4096 (prompt shape) and 6000x512 with 512 experts (all PASS; all 20 formats'
tiles also PASS). With the HF allocation kept as a diagnostic (`hfdummy`) the new binary's greedy
output is bit-identical to the pre-epilogue binary on 600-, 3700- and 9000-token prompts (the last
with passes of 2x4608 vs single-chunk passes), confirming the epilogue and pass sizing preserve
bits. Removing H changes the prompt's loan footprint, so the tier lends fewer strategies/slots and
restores a different resident expert set; decode placement can then round differently (the existing
tier behaviour, not prompt arithmetic). `--expert-cache N --diag-tier-frozen` pins placement enough
for short-prompt comparisons.

The prompt pass count was computed from free VRAM minus unshared buffer estimates, missing the room
sharing frees inside the loan; after the hf removal it collapsed to 1 chunk/pass (6.5x more expert
staging copies, 919 t/s at pp65536). It now sizes from `bufs_.left` after `alloc_all` (or free room
above the floor in the protect case), giving passes of 4x3840 at pp16384 and 6x4096 at pp65536.
Removing hf also lets the 12 GiB card fit 4096-row chunks at pp65536 (previously 2048).

Mistral 5 prompt (`-p 4096,16384,65536`, 220 W, run alone): engine **875/2963/2890 t/s**; wall
799/2804/2832 t/s. The chunk-width change feeds more rows to cuBLAS dense prompt projections, whose
kernel choice depends on rows, so their last bits can change against 2048-row chunks; expert
products are row-wise bit-exact.

## Merge follow-ups: MXFP8 decode grids and tight-tier prompt staging

Two issues found after the upstream merge:

- **Gibberish Mistral 5 decode.** The fork's `mx_mmvq_kernel` indexes rows from `blockIdx.y` and column tiles from
  `blockIdx.x`; the merge kept upstream's new 3072-output branches with `grid8 = dim3(n_out / 8, y_tiles)`, which is
  transposed for this kernel. Decode projections with `T <= 4` (mlp/shared down 3072x12288 and 3072x4096) wrote rows
  of another tile, giving repeated comma tokens. Both `grid8` launches are now `(y_tiles, n_out / 8)`. Server chat
  returns the pre-merge answer ("Hello! How can I help you today?"); fresh-built `mmvq_mx_parity`,
  `mmvf_multi_parity`, `native_expert_parity --gateless`, `mistral5_kernels_parity`, `mistral5_sdsa_parity`,
  `bf16_gemv_parity` and `prefill_mmq_tiles_test` pass. `mmvq_mx_parity`'s upstream frozen hashes follow Blackwell
  tensor-core accumulation order and are now checked only under `BASALT_CUDA_CC >= 120` (accuracy and T-column
  bitwise checks still run on Ada).

- **"no room for prompt buffers and staging" under a large context.** With `--max-context 262144` on the Mistral 5
  pack the VRAM tier is 4.15 GiB (1334 slots); the scratch loan was 2.18 GB and free VRAM 2.48 GB while the staging
  allocation is 3.27 GB (two layers x 489 off-card experts). A single allocation cannot use both regions, so `alloc_all`
  failed and the read fell back to windows. `PromptPath::begin` now checks whether staging fits either the loan or
  free VRAM; otherwise it restores the tier, switches to a non-scratch lend (the tier shrinks and returns pages to the
  driver, buffers allocate from free VRAM) and retries. Prompt pass capacity also counts free VRAM above the floor
  beside the remaining loan, so pp65536 now runs passes of 8 chunks of 4096 rows.

With those fixes the user's config (9165-token prompt) reads through the prompt path without the warning (1852 tok/s)
and gives coherent output. Mistral 5 prompt (`-p 4096,16384,65536`, 220 W, run alone): engine
**892/2978/3058 t/s**, wall 814/2819/2991 t/s.
