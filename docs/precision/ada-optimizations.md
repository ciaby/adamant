# Ada speed optimization log

A running record of the Ada (sm_89) speed work: each change, its measurements, and its quality tradeoff.
Every number is from one RTX 4070 SUPER 12 GB at an enforced 220 W limit, CUDA 13.4, single card, unless
noted. Exchange rates are development A/B measurements, not headline benchmarks. Follow-up work from the
optimization review is in [ada-review](ada-review.md).

## Measurement protocol

- Baseline source: merge commit `0b3772db7`; baseline engine copied from that build for paired runs.
- Mistral 5 prompt: `data/bench/mistral5`, MXFP4 pack, `--expert-profile data/profiles/mistral5-72x512.prof`,
  `basalt-bench -p 4096,16384,65536`, one cold run per depth.
- Kernel A/B: `mistral5_kernels_parity` / `mistral5_sdsa_parity` (their checked outputs and bench lines) and
  `m5_mx_bench` for the MXFP8 product.
- Quality: parity tests and fixed-input hashes; the Qwen4-35B-A3B BF16 quality smoke reference at
  `/opt/basalt/quality/work/ref_smoke_assistant.safetensors` is used where a change can move decode numerics.
  No local BF16 reference exists for Mistral 5; its quality evidence is kernel parity plus measured top-k/text
  agreement and the precision table.

## Baseline (before optimization)

### Mistral 5 prompt, end to end

| Depth | Engine tok/s | Wall tok/s |
| ---: | ---: | ---: |
| 4096 | 725 | 648 |
| 16384 | 817 | 792 |
| 65536 | 473 | 472 |

Model load 13 s (52.0 GiB pack).

### Mistral 5 kernel baselines (`mistral5_kernels_parity`)

| Kernel / shape | Baseline |
| --- | ---: |
| `idx_scores` 2048 rows x 16384 keys | 5591 us |
| `idx_topk` 2048 rows x 16384 keys | 630 us |
| `sdsa_attend` 2048 rows x 2048 keys x 16 heads | 8040 us |
| `gdp_scan_prompt` 2048 rows x 24 heads | 3818 us |
| `relu2_q8_1` 4096 values | 2.5 us |
| decode 1 row x 131072 keys: idx_scores / idx_topk / attend | 619 / 45 / 11 us |
| decode 16 rows x 131072 keys: idx_scores / idx_topk / attend | 642 / 72 / 50 us |

### Mistral 5 MXFP8 dense product (`m5_mx_bench 20`)

At 4096 columns: 14.11 TFLOP/s (`18432x3072`), 16.17 (`3072x4096`), 16.28 (`3072x3072`), 17.29
(`3072x12288`), 17.26 (`4096x3072`), 18.88 (`12288x3072`), 16.24 (`4608x3072`), 19.68 (`512x3072`).
The quantizer runs 13 slices for 3072/4096 columns: 159-210 us per call.

## Step 1: Ada FP8 tensor cores

### 1a. Mistral 5 indexer scores

Change: `src/models/mistral5/kernels/sdsa.cu` now runs a BF16 tensor-core indexer on sm_89 (wide prompt
kernel and 4-row decode kernel, with the scalar path kept for sm_86). E4M3 query/key values are exact
in BF16 and the products exact in FP32, so this is the scalar path's arithmetic in the tensor core's
accumulation order.

First attempt, rejected: the plain `mma.sync...e4m3` instruction runs on sm_89 and was much faster
(`idx_scores` 5591 -> 896 us, decode 1 row 619 -> 24 us), but its accumulation loses precision:
`mistral5_sdsa_parity` failed with fp64 max_rel 1.6e-4 (threshold 1e-4/1e-5) and `max_abs=7.1e-4` on
the small-value parity check. BF16 MMA passes both suites.

| Measurement | Baseline | BF16 MMA | Change |
| --- | ---: | ---: | ---: |
| `idx_scores` 2048 x 16384 | 5591 us | 1084 us | 5.16x |
| decode 1 row x 131072: idx_scores | 619 us | 76 us | 8.14x |
| decode 6 rows x 131072: idx_scores | 620 us | 149 us | 4.16x |
| decode 16 rows x 131072: idx_scores | 642 us | 125 us | 5.14x |
| Mistral 5 pp4096 | 725 t/s | 731 t/s | +0.8% |
| Mistral 5 pp16384 | 817 t/s | 804 t/s | -1.6% |
| Mistral 5 pp65536 | 473 t/s | 801 t/s | +69% |

Quality: `mistral5_sdsa_parity` and `mistral5_kernels_parity` pass. FP64 score parity is
`max_abs=2.06e-7`, `max_rel=1.79e-5`; cached IDXHASH/TOPKHASH lines change because sums use the
tensor core tree instead of serial FP32 order (near-tied top-k can move, as documented in
`ada.md`). No local BF16 Mistral 5 quality reference exists; the parity suites and the precision
page's stated rounding remain the quality evidence.

### 1b. Mistral 5 MXFP8 prompt projections

Change: on sm_89 the prompt path's dense MXFP8 products (`PromptPath::mx8` and `mlp`) now use
`native_mxfp8_prompt_mmvq` / `native_mxfp8_prompt_relu2_mmvq` in `src/kernels/cuda/native_mmvq_mx.cu`:
activations are quantized to MXFP8 planes with `prefill::mxfp8::quantize_tokens`, a 32-token x 128-row
CTA stages 128-K blocks and runs plain `mma.sync...e4m3` per 32-value block, scaling each partial by its two
UE8M0 block scales and accumulating in FP32. The squared ReLU is fused into the up product's epilogue and
writes H's MXFP8 planes, removing the FP32 H pass and `relu2_q8_1` from the dense MLP. The q8_1 fallback stays
for sm_86 and decode windows; its launch grid order was also swapped to reuse weights across token tiles
(bitwise-identical FNV hashes: `m5_mx_bench` 4096 columns, 14.11 -> 19.86 TFLOP/s on `18432x3072`,
16.17 -> 19.72 on `3072x4096`).

| Measurement | Baseline | Step 1a | Step 1b |
| --- | ---: | ---: | ---: |
| Mistral 5 pp4096 | 725 t/s | 731 t/s | 794 t/s |
| Mistral 5 pp16384 | 817 t/s | 804 t/s | 856 t/s |
| Mistral 5 pp65536 | 473 t/s | 801 t/s | 1062 t/s |

At 65536 that is +124% against the pre-optimization baseline and +33% from 1a to 1b.

Quality: new `mistral5_kernels_parity` section `test_mxfp8_prompt` checks the plain product against an FP64
reference (`max_rel=5.66e-4` of the terms' magnitude summed, the plain e4m3 MMA's reduced-precision block
accumulation) and relu2 decoded values within E4M3's quantization step (`max_rel=3.59e-2`). `tools/greedy_identity.py`
against the pre-optimization binary over the three Mistral 5 fixtures (144 greedy tokens, spec 0) prints
`GREEDY IDENTICAL`. Numerics still move: MXFP8 activations replace q8_1 activations in the prompt path, so it is
closer to the reference format but not bitwise the old Ada fallback; no local BF16 Mistral 5 quality reference is
available for KLD.

### 1c. Qwen4exp FP8 hyper-connection rows on sm_89

Change: an `hc_fp8` pack (the 2048-wide shape's E4M3 down and up matrices, one BF16 scale a row, their only form)
now loads and runs on sm_89; previously the loader refused it below compute capability 12.0. `hc_fp8_mix.cu` keeps
its TMA/programmatic path on sm_120 and uses a cp.async `down_small` schedule on sm_89 (the same 16x16 tiles and k32
MMA order; plain launches because sm_89 has no programmatic launch). `mma_fp8_e4m3` in
`include/basalt/kernels/fp8_tma/common.cuh` selects the plain `mma.sync...e4m3` on sm_89 (the block-scaled form stays
on sm_120). The prompt path's `fp8_a8_gemm_f32` uses the cp.async FP8 GEMM tiers on sm_89 (`Thin`, `Mid`, `Narrow`,
`Bulk`), and `gr_up_mix_f8` runs its existing plain-E4M3 kernel; `hc_read_f8` is unchanged. The load and dispatch
gates are `BASALT_CUDA_CC >= 89`; an `hc_fp8` pack is still refused at load on sm_86 (including a runtime check in a
mixed `86;89` build). The parity tests build on sm_89.

Micro (RTX 4070 SUPER 12 GB, 220 W, CUDA 13.4, single card; the `hc_fp8_mix_ref_parity` bench runs its launches
plain on sm_89):

| Measurement | sm_89 |
| --- | ---: |
| `hc_fp8_mix_ref_parity --bench --reps 11`, T=1 stream read block hot/cold | 11.1 / 16.0 us |
| T=1 stream read parts hot/cold | 12.4 / 17.4 us |
| encoded route T=3..8 block hot/cold | 8.0-8.9 / 15.5-16.2 us |
| encoded route T=3..8 parts hot/cold | 9.1-10.0 / 16.5-17.2 us |
| stream route kernels T=1, down / up hot | 8.45 / 2.67 us |
| `fp8_a8_gemm_f32` T=200 / 300 / 1024 / 4096 / 16743, rows 256, k 8192 | 48.6 / 55.2 / 58.8 / 167.9 / 619.6 us (17 / 23 / 73 / 102 / 113 TFLOP/s) |
| `gr_up_mix_f8` T=8192, 2048 wide, rank 256 | 634.6 us, 423 GB/s (int8 `gr_up_mix_q` 648.1 us, 414 GB/s) |

End to end on the converted `hc_fp8` pack (UD-Q4_K_XL plus `--hc-fp8` from the BF16 checkpoint, then `--one-copy`),
which the previous Ada build refused at load: `basalt-bench -p 4096 -t conv,struct,prose --seed 1`, one cold run,
default spec 8, 220 W: pp4096 3123 t/s engine (3081 wall, 1342 ms); decode conv 16.38 ms/window, 61.1 passes/s,
mean_t 3.37; struct 23.37 ms/window, 42.8 passes/s, mean_t 7.80; prose 18.36 ms/window, 54.5 passes/s, mean_t 2.63.
Draft acceptance moves with the generated text, so these are the format's first running numbers, not a paired
speed comparison; the same pack's hc8 form ran pp4096 3305 t/s in one unpaired run.

Quality: `hc_fp8_mix_ref_parity` passes with worst mixed max 0.00433 of max |mixed| (limit 3e-2), rms 0.00376
(limit 1e-2), R_out max 9.12e-8 (limit 2e-6), inject 5.72e-7 (limit 1e-5); stream vs encoded route, dependent vs
plain launches, graph chains, in-place and q8_1 rows are bitwise equal; `hc_fp8_mix_parity` reports 0 window/token
mismatches (including T=81..256 vs T=1). `fp8_a8_gemm_test` passes against the CPU double product under a plain-E4M3
accumulation bound of `1e-3` of the summed product magnitudes (worst 0.675 of the bound), with the same bits at
every call length, the zero token, and 100 copy-traffic repeats; `prefill_hc_up_mix_q_test` measures `gr_up_mix_f8`
within 0.088 of the same bound (max abs 0.004). The numerical tradeoff is the plain E4M3 MMA's reduced-precision
accumulation before the FP32 row scales, which the sm_120 block-scaled MMA does not have. On the BF16 smoke reference
(10 conversations, 4861 rows, max-context 5120) the `hc_fp8` pack reads KLD 0.0382 ± 0.0122, top-1 95.82 ± 1.10%,
PPL ratio 1.0167 ± 0.0064; the same pack's hc8 form reads 0.0402 ± 0.0126, top-1 95.52 ± 1.06%, PPL ratio
1.0218 ± 0.0095 (separate runs, not paired). The full BF16 reference run with max-context 5120 scores 410 of the 417 conversations
(199,277 assistant rows): KLD mean 0.0503 ± 0.0027 (median 0.000241, p99 0.846, max 16.07), top-1 94.79 ± 0.22%,
PPL ratio 1.0205 ± 0.0013.

## Step 2: Mistral 5 prompt path beyond products

Three changes to the Mistral 5 prompt slice at 2048-row chunks. None changes arithmetic: the stage copies move the same
bytes, the fused activation rounds to the same q8_1 bytes, and the compact MMQ grid schedules the same tiles.

2a. `gdp_scan_prompt` producer. The ring's producer warp now has all 32 lanes copy its q, k, record and v pieces with
`cp.async` (one 16-byte piece per lane for q and each k; the record and v pieces on the low lanes) and all 32 lanes arrive
on the stage's `full` mbarrier (initialized with count 32). Before, one lane issued every copy for a row. The consumer
warps' reads and arithmetic are unchanged. `mistral5_kernels_parity` still passes (gdp_scan_prompt vs FP64 output
1.55e-7, state 7.62e-7); its 2048 rows x 24 heads bench falls 3824 -> 1218 us (3.14x). memcheck on the kernel reports 0
errors; racecheck reports the same `cp.async`/mbarrier hazards against the old single-lane producer and the new warp
(racecheck does not follow the mbarrier-tracked copies).

2b. Fused squared ReLU + MMQ q8_1 quantization (`relu2_quantize` in `src/prefill/mmq/quantize_relu2.cu`, compiled without
`--use_fast_math`; the quantizer uses `__fdividef` as `quantize_mmq_q8_1` does under fast math). `expert_products` below
12.0 replaces the `relu2` pass over FP32 H followed by `mmq::quantize` with one read of H that computes both. H no
longer makes the extra write and read pass (the up product still writes FP32 H for the down product's input). The new
parity check in `mistral5_kernels_parity` compares the output bytes against `relu2` then `mmq::quantize` for MXFP4 (D4),
Q4_K (DS4) and Q2_K (D2S6), including zero/cap/out-of-range values: bitwise equal. At 2048 x 4096 the bench drops 185 ->
40 us (L2-resident); on the full pp65536 profile the separate relu2 (1247 ms) + quantize (806 ms) kernels become one
752 ms kernel (2.7x).

2c. Compact MMQ grid for per-expert pointer products with more than 32 experts. The compact whole-tile grid in
`src/prefill/mmq/mmq.cuh` was restricted to `nchannels_y <= 32` because it located an expert with one warp ballot; it
now binary-searches the sorted expert bounds for every expert count. The launch grid for a whole-tile per-expert product
becomes `nty` x (`total_rows / J + n_expert`) instead of `ntx * nty * n_expert` tiles over `max_rows`. For the pp65536
up/down products (20480 pairs, J 128, 512 experts, weight tiles 32 and 6) that is 32 x 672 = 21,504 and 6 x 672 = 4,032
blocks in place of 2,621,440 and 491,520. `prefill_mmq_tiles_test` now also runs compact against the full grid for every
configured format and requires bitwise equal output; it passes, as does `prefill_mmq_mxfp4_test --no-bench`.
A rejected attempt set `opt_rows` to the average rows per expert (40), which selected the J=40 tile: one run dropped to
800 t/s because every expert past the tile width reloads its weight rows; the default J=128 tile was kept.

Profile delta (nsys, same pack and command, one pp65536 run each; GPU kernel totals):

| Kernel | Before | After | Change |
| --- | ---: | ---: | ---: |
| `gdp_scan_prompt_kernel` (928 calls) | 3214 ms | 1035 ms | 3.1x |
| `relu2` (812) + `quantize_mmq_q8_1` (812) | 2053 ms | 752 ms fused | 2.7x |
| `mul_mat_q` (1624) | 40,342 ms | 35,148 ms | -12.9% |
| all GPU kernels | 58.25 s | 49.66 s | -14.8% |

End to end (`basalt-bench --fixtures data/bench/mistral5 -p 4096,16384,65536`, same pack/profile, engine tok/s):

| Measurement | Baseline (Step 1b/1c) | Step 2 | Change |
| --- | ---: | ---: | ---: |
| Mistral 5 pp4096 | 794 t/s | 806 t/s | +1.5% |
| Mistral 5 pp16384 | 856 t/s | 863 t/s | +0.8% |
| Mistral 5 pp65536 | 1062 t/s | 1246 t/s | +17.3% |

At 65536 the wall rate moves 1051 -> 1229 tok/s. Quality: no arithmetic changed. `mistral5_kernels_parity` and
`prefill_mmq_tiles_test` pass, `prefill_mmq_mxfp4_test --no-bench` passes, and `tools/greedy_identity.py` against the
pre-Step-2 binary on the three Mistral 5 fixtures (144 greedy tokens, spec 0) prints `GREEDY IDENTICAL`. There is no
local BF16 Mistral 5 quality reference; the Ada path's rounding is unchanged from Step 1b.

## Step 3: Qwen4exp Ada decode path

The deployed Qwen4-35B-A3B IQ3_S pack failed to load after upstream began accepting BF16 (GGUF type 30) in the
native MMVQ capability check: `NativeDense` tried to override the pack's exact `blk.*.attn_k/v.weight` matrices, whose
canonical dense rows are BF16 and already resident. `NativeDense` now leaves BF16 GGUF matrices to those canonical
rows (`served_type` excludes type 30); `native_dense_ple_key_test` adds a BF16 source K projection with a BF16
canonical row and checks it stays resident while quantized tensors still go native.

The 2048-wide Qwen4 output head is Q6_K, but the wide-head kernels only accepted `n_in` 2560 (and 5120 for the
two-stage verify head), so the head fell back to the generic Q6_K MMVQ path. `q6k_head.cu` now instantiates the exact
(bitwise-equal to `native_mmvq` type 14) wide head for `n_in` 2048 as well as 2560, and `q6k_vhead.cu` accepts 8 Q6_K
blocks per row as well as 10 and 20. The two-stage head's quad-to-warp mapping is generalized (4 warps x 4 quads for
BPR 8, 4 x 5 for BPR 10, 8 x 5 for BPR 20), with the same disjoint-chunk thresholds, width-invariant columns and
exact rescoring of rows at or above each column's threshold. `NativeHead` now plans, uploads and packs the 2-bit copy
for the 2048-wide head too (151.6 MiB on IQ3_S); the verify window's Q6_K head uses `q6k_vhead`, and exact fallback
calls use `q6k_head_mmvq`.

Micro (`q6k_head_parity` / `q6k_vhead_parity`, RTX 4070 SUPER 12 GB, 220 W):
the exact head is bitwise equal to `native_mmvq` at 248320 rows x 2048 for 1..8 columns; at the head's shape its
full-weight read is equal/slower at 2-4 columns and faster at 5-8 (`ncols 7`: 1439 -> 967 us, 1.49x; `ncols 8`:
1613 -> 993 us, 1.62x). The two-stage head at 248320 x 2048 (cold 256 MiB flush, synthetic rows scaled to a head's
logit spread):

| Columns | `native_mmvq` | `q6k_vhead` | Speedup |
| ---: | ---: | ---: | ---: |
| 2 | 963 us | 392 us | 2.45x |
| 3 | 969 us | 397 us | 2.44x |
| 4 | 1000 us | 405 us | 2.47x |
| 5 | 1135 us | 414 us | 2.74x |
| 6 | 1312 us | 421 us | 3.12x |
| 7 | 1467 us | 430 us | 3.41x |
| 8 | 1639 us | 435 us | 3.77x |

`q6k_vhead_parity` now checks `n_in 2048` too (`q6k_vhead_2048_parity`, 1..64 columns, spread/flat, width invariance and
`col_from`), and `q6k_head_2048_parity` checks the exact head bitwise. In the decode node trace (three 256-token
requests, same pack/config) the verify head's old Q6_K MMVQ calls totaled about 266 ms per trace (the fixed 7-column
DFlash 2 drafter head, 240 calls at 1.36 ms, remains on the generic path in this step); the new `q6k_vscore` 2-bit
pass totaled 89.8 ms (265 calls) and exact rescoring 21.0 ms. Per verify window that is roughly 1.04 -> 0.42 ms of
head time. The 151.6 MiB proxy reduces the automatic expert cache on the 12 GiB IQ3_S config from 6844 to 6720 slots
(8.12 -> 7.97 GiB; 124 slots), with hit rates nearly unchanged (97.20% vs 97.20% conv, 99.14% vs 99.03% struct,
98.09% vs 97.73% prose). Paired end-to-end A/B runs on this shared host were noisy because CPU-pool misses wait on
host scheduling; at matched window widths the verify window fell by about 0.2-0.5 ms, with T=8 the clearest case.

Quality: numerics change for rows below the two-stage head's exact-rescore threshold (the top rows and argmax are
still exact; lower logits are approximated by the 2-bit fit, as on the 2560-wide head). On the BF16 smoke reference
(10 conversations, 4861 rows, max-context 5120, `basalt-bench --quality ref_smoke_assistant.safetensors`) the same
IQ3_S pack reads KLD 0.0963 +/- 0.0289, top-1 93.33 +/- 1.68%, PPL ratio 1.0813 +/- 0.0303 with the new head
(0.0974 +/- 0.0289, 93.27 +/- 1.70%, 1.0848 +/- 0.0309 on a final rerun), against 0.0982 +/- 0.0299, 93.07 +/- 1.75%,
1.0827 +/- 0.0289 for the paired pre-change binary (separate runs, same host).
The exact `q6k_head` path is bitwise equal to `native_mmvq`; `q6k_vhead_parity` and `q6k_head_parity` pass on sm_89.

## Step 4: Drafting and serving tuning

DFlash 2's Q6_K drafter head used the generic `native_mmvq` on its fixed 7-column read (343 ms in the 3-request decode
node trace). It now reads the target head's shared 2-bit proxy through `q6k_vhead` whenever the proxy and its 256 KiB
scratch fit (`bind_bytes` plans the scratch; `head_logits` checks `q6k_vhead_supported` for the run's rows), and falls
back to the exact `q6k_head_mmvq` (bitwise equal to `native_mmvq`, 1.49x at 7 columns) when the proxy is absent.
The draft head's top-k rows and argmax remain exact rescored rows; lower rows keep the proxy's approximate logits.

Micro and trace: in the same three-256-token-request node trace the fixed 7-column native Q6_K calls (252 calls,
343.2 ms, 1361.7 us each) become `q6k_vscore_kernel<8,7>` (259 calls, 88.2 ms, 340.5 us each) plus exact rescoring;
total rescoring for target and drafter is 521 calls / 38.4 ms (73.6 us each), against 265 calls / 21.0 ms for the
target alone in the previous trace. The drafter head drops from about 1.36 ms to about 0.42 ms per draft, about
0.94 ms per window.

Direct engine `--serve --decode-timing`, three 256-token requests, same IQ3_S config and restored profile
(previous binary = Step 3 without the drafter head change):

| Fixture | Windows | ms/window | Draft ms/window | Draft wait ms/window |
| --- | ---: | --- | --- | --- |
| conv | 114 | 14.17 -> 13.59 (-4.1%) | 2.35 -> 1.42 | 2.154 -> 1.228 |
| struct | 37 | 20.01 -> 19.02 (-4.9%) | 2.22 -> 1.35 | 2.034 -> 1.162 |
| prose | 116 | 13.69 -> 12.93 (-5.6%) | 2.35 -> 1.43 | 2.185 -> 1.262 |

The generated outputs' hit/size statistics were identical between the two runs (conv 121754/128320, struct
78067/88000, prose 115621/120320 lookups/hits; same token counts). `basalt-bench --config basalt_config.iq3s.json -t
conv,struct,prose --seed 1` kept acceptance and token counts unchanged (64.17% / 96.03% / 59.33%; 1113 / 7630 / 919
tokens); one run read conv 153.5 t/s (15.90 ms/window), struct 393.0 t/s (19.28 ms/window), prose 130.4 t/s
(14.74 ms/window), against Step 3's 156.1 / 382.6 / 129.3 t/s in a different host-load interval. Host scheduling made
absolute wall rates fluctuate several percent; the deterministic draft-wait and node-trace deltas above are the
clean comparison. Quality: the target's BF16 smoke result is unchanged (drafting is off in the quality harness);
draft head top-k ids and logprobs stay exact at the rescored rows, and acceptance/token counts on the benchmark
fixture did not change.
