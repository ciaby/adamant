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

### 1c. Qwen4exp FP8 hyper-connection read

Pending.

## Step 2: Mistral 5 prompt path beyond products

Pending.

## Step 3: Qwen4exp Ada decode path

Pending.

## Step 4: Drafting and serving tuning

Pending.
