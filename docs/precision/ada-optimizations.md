# Ada speed optimization log

A running record of the Ada (sm_89) speed work: each change, its measurements, and its quality tradeoff.
Every number is from one RTX 4070 SUPER 12 GB at an enforced 220 W limit, CUDA 13.4, single card, unless
noted. Exchange rates are development A/B measurements, not headline benchmarks.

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

Pending.

## Step 3: Qwen4exp Ada decode path

Pending.

## Step 4: Drafting and serving tuning

Pending.
