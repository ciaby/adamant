# Ada execution and validation

Adamant's Ada implementation is in early development. The Linux sm_89 Release build
passes with CUDA 13.0.88, GCC 14.3.1, and warnings as errors. Runtime validation
is incomplete; compilation does not establish numerical correctness. Upstream
measurements in [qwen38-flash-next.md](qwen38-flash-next.md) and the pages beside it are not Adamant results.

## Ampere (sm_86)

`include/basalt/cuda_target.hpp` accepts compute capability 8.6 alongside 8.9;
`CMAKE_CUDA_ARCHITECTURES` takes `86`, `89` or `86;89` (default `89`), anything else is a
configure error. `gpu "auto"` selects every visible Ada or Ampere card; an explicit card of
another capability stops the start. No kernel runs FP8 or FP4 tensor instructions on 8.6 (NVFP4 runs
as integer MMQ), so no weight pack or KV format is excluded on 8.6 by design — except MXFP8
expert packs, which every build below compute capability 12.0 refuses at load, and Qwen4 `hc_fp8`
packs, which every build below compute capability 8.9 refuses at load (see the table below).

Ampere is not yet validated. The sm_86 and mixed `86;89` builds compile (the whole tree,
warnings as errors); still open on Ampere hardware:

- Kernel parity tests against the current and CPU reference kernels.
- Decode-path PPL/KLD against the BF16 reference (`basalt-bench --quality`).
- Memcheck of the `cp.async` copy paths.
- Fast paths gated on SM count and their fallback on smaller cards.
- Performance and default tuning for 8 GB-class cards.

## Execution changes

| Operation | Adamant implementation | Numerical consequence requiring validation |
|---|---|---|
| MMQ prompt experts | Existing integer MMA tiles, without programmatic dependent launch; all configured formats retained. Per-expert pointer products use a compact whole-tile grid at every expert count (binary search over the sorted bounds on the device). | No arithmetic or tile changes: the compact grid runs the same tiles and K order; `prefill_mmq_tiles_test` compares compact and full grids bitwise for all formats. Cross-device equality is not assumed. |
| NVFP4 prompt experts | Integer MMQ at all prompt sizes, not native FP4 tensor instructions | Activations use MMQ's q8_1 rounding instead of E2M1/UE4M3 rounding for long prompts. This changes numerics relative to upstream's native FP4 path. Weight bytes remain in the same format. |
| Dense tensor-core projections and QSA middle | Local async-copy staging and supported integer MMA instructions | Must compare scale application and reduction order to the reference and test token-width invariance. |
| Qwen4exp QSA block selection | Complete four-cell blocks within the 2,048-cell budget plus every visible cell of the unfinished block; the same selector on Ada and Blackwell | Changes which cells a query attends compared with the prior fixed-width selector. Upstream's paired quality suite over 417 conversations measured KLD +0.00003485 ± 0.00005618 and top-1 -0.005841 ± 0.008464 pp against the fixed-width selector ([qwen4-35b-a3b-prefill](qwen4-35b-a3b-prefill.md)); no Ada-specific full quality run. |
| Fused hyper-connection read | Cooperative async copies replace tensor-map transfers; hc8 storage and the unfused implementation remain | Copy/layout equivalence and unchanged arithmetic are design intentions, not measured bitwise identity. Selecting this read instead of the unfused read can change numerics. |
| Qwen4exp FP8 hyper-connection rows (`hc_fp8`) | The 2048-wide E4M3 down and up matrices load on sm_89 (and sm_120): `hc_fp8_mix` uses cp.async `down_small` and plain E4M3 MMA on sm_89, TMA/PDL and the block-scaled MMA on sm_120; the prompt down product uses the cp.async W8A8 tiers and the up product the plain E4M3 kernel; sm_86 refuses an `hc_fp8` pack at load | The plain E4M3 MMA on sm_89 accumulates 32 products in reduced precision before the FP32 row scales (bound 1e-3 of summed terms; measured within 0.09-0.68 of it in `prefill_hc_up_mix_q_test` and `fp8_a8_gemm_test`); `hc_fp8_mix_ref_parity` measures mixed max 0.00433 / rms 0.00376 and bitwise route and width invariance. Not bitwise equal to the sm_120 block-scaled path; the BF16 reference on a converted UD-Q4_K_XL `hc_fp8` pack gives KLD 0.0503 ± 0.0027, top-1 94.79 ± 0.22%, PPL ratio 1.0205 ± 0.0013 over 199,277 assistant rows; the smoke slice gives 0.0382 ± 0.0122 against the hc8 form's 0.0402 ± 0.0126 (95.52 ± 1.06%, 1.0218 ± 0.0095). See [ada-optimizations](ada-optimizations.md). |
| Fused GDN recurrence and norm | Four column groups in one block, with local shared-memory exchange instead of distributed shared memory | Each rank's arithmetic and the order of norm partials are intended to match the reference. Requires output/state parity and synchronization validation. The separate recurrence/norm path remains. |
| Persistent GDN middle | Not part of the Ada implementation; projections, recurrence, and norm execute as separate kernels | Path selection and reduction order can differ from the upstream persistent path. Evaluate quality rather than assuming identity. |
| Staged GPU expert rows | Cooperative async copies and block barriers replace bulk-copy completion barriers | Weight bytes and row-dot arithmetic are intended to remain unchanged. Validate stage reuse, tail work items, and peer execution. |
| Grouped expert launches | Ordered stream launches replace dependent launches | The existing fused SwiGLU/q8_1 arithmetic remains; validate ordering and exact output. |
| Scalar CPU quantizers and activation parity references | Host compilation disables multiply-add contraction | Q8_K rounds its product to fp32 before integer rounding, matching explicit-rounding SIMD and GPU kernels. This can change scalar quantization compared with a compiler-contracted build; validate exact ties and tiny activations. |
| Weight prefetch | Per-cache-line prefetch replaces bulk prefetch | No model arithmetic changes intended. Profile independently; no speed claim is made. |
| Native GR RMSNorm weight prefetch | Loads gamma values before the original input reduction for supported row widths, then uses them in the output pass; the input accumulation loop is unchanged | `native_gr_norm_parity` matches the previous kernel bitwise and compares against a double-precision CPU reference. Development A/B at 450 W: 2560 columns, baseline→prefetch 2.769→2.493 µs; 4096 columns, 2.615→2.683 µs. Results vary by width; no end-to-end speed claim. Technique follows NInfer Apache-2.0 commit `9954867a`; no source was copied. |
| Native MMQ expert gather and output map | One grouped gather handles each native expert group after waits on its staged slots; identity row destinations are derived from expert bounds instead of a per-run iota buffer | Weight bytes and MMQ arithmetic are unchanged. Grouped/per-expert parity passed; IQ4_XS focused memcheck and racecheck reported zero errors and hazards. A deployed-pack memcheck completed a 511-token prefill and reached verify capture, then timed out without a sanitizer summary; it is incomplete. |
| Shared expert gate/up MMVQ pair | One launch handles two same-format Q8_0 or Q6_K projections over the same Q8_1 inputs; each output uses the existing exact-layout MMVQ row and reduction code | CPU reference and focused GPU parity pass; final-binary deployed-pack greedy check passed 900 tokens across 3 requests. Pair eligibility is restricted to 2–8 columns, exact multi-column mode, and a shared stream; other calls keep the prior launches. One matched development A/B at 450 W used the deployed IQ4_XS pack, profile `c31d790a…`, 7,461 resident slots, CPU share 0.60, PCIe share 0.55, context 262144, int8 KV, spec 4, chunk 32768, seed 1: 4096-token prefill 2777.34→2775.68 ms; decode conversion 152.396→153.537 ms, struct 232.277→234.923 ms, prose 152.182→152.530 ms; struct verify window 17.197→17.003 ms and verify 14.096→13.905 ms (58.15→58.81 tokens/s). This is one development pair with mixed small changes; it does not establish a general speedup. Full-model memcheck is incomplete. BF16 quality comparison is pending because a usable BF16 reference run was unavailable. |
| Decode expert miss path | Device-planned windows (solo decode) send every miss to the CPU pool; the probed PCIe share gates host-planned windows and layer-split stages, where below the all-bus threshold each window prices the bus against the pool's measured per-expert cost | Placement changes which experts the pool computes; CPU and GPU accumulation differ, so numerics can move with it. The all-bus threshold needs a ~36 GB/s link: a Gen3 x16 host (probe 10.3-11.7 GB/s) does no PCIe fetches in solo decode. |
| GDN gating projection | Below sm_90 one block per tile adds the eight K slices in rank order into its own shared partials, then applies the gates to the tile's rows; sm_90+ keeps the GP_S-rank cluster with rank-ordered remote reads | Both forms add the fp32 slice partials in rank order and the per-slice MMA sequence is unchanged, so identity is intended. `dense_ops_parity` passes on sm_89 against the separate row-dot + gate path and a double-precision CPU reference. |
| GDN decode recurrence | The batch window path runs the split forms — `dec_gdn_gates` then `dec_gdn_rec_seg_split` — on every target. Below sm_90 `dec_gdn_rec` runs `dec_gdn_rec_split` + `dec_gdn_rec_norm`, and `dec_gdn_rec_seg` runs the segments with the gates computed inside each block, then the norm; `a.o` (the raw output, laid out as y) is required there. sm_90+ keeps the fused cluster forms | The dispatches run the batch window's split kernels and norm, bitwise-pinned to the cluster forms; no new arithmetic. `dec_gdn_parity`, `gdn_head_split_parity` and `gdn_seg_split_parity` no longer skip below sm_90 and check every form on sm_89. The 32-row wide-dense window is sm_90's: below it the recurrence kernels take 16 rows, a Qwen4 solo verify window past 16 rows runs the unfused `gdn_step_norm_multi` chain, the dense stack caps its window at 16, and `dec_gdn_parity`'s 32-row section skips. |
| Dense int8-row projections | Below sm_90 the wide int8-row kernels do not run, so `dense_tc`'s column tiles route every int8-row tile whose shape `dense_sk` takes to `dense_sk` | One float order at every window width: a row's bits no longer depend on the window, which the mma tiles' order does not promise on sm_89 (it differs from `dense_sk`'s there, so wide windows' columns diverged from narrow ones). `dense_tc_parity` passes bitwise on sm_89; shapes `dense_sk` does not take keep the mma tiles at every width. |
| Mid-chain fused window | `mid_chain_init` refuses devices below compute capability 9.0; `mid_chain_supported` is false there and the engine runs the unfused kernels | The kernel's tensor maps and TMA pipeline are sm_90's; the state's tensor-map build failed on Ada before the refusal existed. No arithmetic the fork's unfused path does not already run. `mid_chain_parity` and the hold tests skip below sm_90. |
| NVFP4 and MXFP8 grouped decode experts | The streaming kernels are sm_90+ tensor-core code; below that `native_expert_grouped` keeps the per-tile integer kernels for these formats | The per-tile kernels are the existing integer path for these formats, the same design as the NVFP4 prompt row above. `native_grouped_parity` reports zero failures on sm_89. |
| Verifier tile selection | `tile_type` asks the device before it tiles: the tile kernels' bodies compile at compute capability 9.0 and above and trap below, so below that every window falls through to `native_expert_grouped` | No arithmetic moves on any card that could tile before — 9.0+ keeps the tiles, and below that the grouped kernels are the production path for these formats (the row above). It replaces a runtime abort an all-resident NVFP4 pack would hit at sm_86/89; exercising the switch needs a card that holds every expert, so the fall-through rests on code reading and the parity suite's no-regression, not a run. |
| MXFP8 expert packs | Refused at load: below compute capability 12.0 a pack whose gate/up or down rows are MXFP8 aborts the start with a load error | Upstream's MXFP8 prompt product is FP8 block-scaled tensor-core code (Blackwell's) with no portable fallback, so the pack never loads on Ada. The decode MXFP8 tile kernels are portable, but no pack reaches them. |
| NVFP4 dense prompt product | `prefill/fp4_dense`'s entries refuse below compute capability 12.0. Muse Glimmer's Ada prompt path is A16: each NVFP4 matrix is widened to bf16 in a reusable scratch and multiplied against bf16 activations through cuBLAS (FP32 accumulation), SwiGLU writes bf16, and each 16-row attention group runs the decode attention; a split copies the previous card's next-layer bf16 normed input (`act_rows`) across the cut | The prompt's activations are not rounded to NVFP4, so results differ from the Blackwell W4A4 prompt path; the widened-weight scratch peaks at the widest matrix (about 254 MiB at the release's geometry), and prompt splitting on Ada transfers bf16 rows rather than NVFP4 planes. A synthetic mini-pack smoke test passed decode and bitwise prompt-split identity (both split cards emulated on one device); the full-pack BF16 quality gate has not been run on Ada. |
| Q8_0 native dense prompt product | Below 12.0 the Q8_0 dense weights dequantize to FP16 and multiply through cuBLAS — the path Adamant ran before the merge | The int8 tensor-core product and its TMA pipeline are Blackwell's; the dequant path is the pre-merge numerics, so the baseline above is unaffected. `prefill/q8`'s segmented product refuses if ever reached. |
| Qwen4exp dense prompt products | cuBLAS BF16/FP16 products pin one split-K-1 algorithm per shape at `PIN_T` for width independence; `PinnedWidth` caches the per-device/width `cublasLtMatmulAlgoCheck` state and workspace, and a width the probe did not cover that `cublasLtMatmul` rejects at run time falls back to `cublasGemmEx` (warning once per shape) | A fallback width can differ in last bits from pinned widths (upstream #132); `prefill_native_bf16_test` and `prefill_width_test` pass on sm_89. |
| NVFP4 KV prompt attention | Below 12.0 the v3 warp kernel is not dispatched and the prompt attention falls to the decode attention path, which reads NVFP4 KV natively | The warp kernel decodes the E2M1 code bytes with `cvt.rn.f16x2.e2m1x2`, Blackwell's; the decode path's portable integer decode reads the same packed KV, so NVFP4 KV packs still serve prompts on Ada through a different kernel. |
| Muse Glimmer NVFP4 decode windows | On sm_89 `window_gemm` runs the wide NVFP4 tiles without tensor maps: `cp.async` stages the planes and a 16-entry table decodes E2M1 to exact bf16, then the same bf16 MMA and accumulation order run. The SwiGLU pair uses 64-row blocks below 12.0 to fit shared memory | No arithmetic change from the Blackwell decode path: values are exact and the tiles/sums are the same; `window_gemm_parity` runs all its NVFP4 sections on sm_89, passes width and row invariance against the double reference and the BF16-rounded drafter checks. |
| Muse Glimmer prompt attention | On sm_89 the TMA flash kernel is not built; each 16-row prompt group runs the decode attention over the cache the chunk just wrote. A direct fp32 kernel keeps the public `attn_prompt` API and `museglimmer_attn_parity` passing | The output is the decode attention's fp32 softmax over fp16 cache tiles; its arithmetic is not the TMA flash kernel's tile order, so prompt rows can differ from the Blackwell path. `museglimmer_attn_parity` passes against the double reference on sm_89 (max abs errors 0.00125-0.00343). |
| Muse Glimmer vision products | `ffn_up` widens NVFP4 codes to bf16 and runs cuBLAS; the MXFP8 attention and `ffn_down` products call the sm_89 plain-E4M3 prompt GEMM (`native_mxfp8_prompt_mmvq`) with per-32 UE8M0 scales applied in FP32 | The E4M3 MMA accumulates each 32-value block in reduced precision before the FP32 scale-add, so vision rows are not bitwise equal to the block-scaled Blackwell path. The float32 vision reference and video-pool checks have not been run on a full pack on Ada. |
| Muse Glimmer pack formats below sm_120 | STQ `PAIR1` and MXFP8 packs are refused at load (and in the dry-run memory plan); the STQ prompt kernels keep an FP16 fallback so their parity tests run below 12.0, and the Blackwell-only block-scaled MXFP8 prompt target is not built | A refused pack never reaches the Ada inference path. The FP16 STQ fallback runs the same rounded weights through the portable prompt products; it is not the Blackwell block-scaled MXFP8 path. |
| GGUF-quantized Muse Glimmer 1.5 (architecture `muse-glimmer`) | A separate Ada-only model directory (`src/models/museglimmer_gguf`) keeps raw GGUF weight blocks for the projections and head on the card, keeps the token embedding in mapped page-locked host RAM (falling back to VRAM when pinning fails) and runs every dense product through MMQ with q8_1 activations; it reuses the Muse attention/glue kernels copied into its own target (its attention rotates GGUF's interleaved NORM Q/K pairs, dims 2i and 2i+1, rather than the release's half-split pairs) and does not touch the upstream NVFP4-plane Muse model. It uses the GGUF metadata and conversion conventions: centered layer norms, explicit q/k norm weights (`logit_scale` as output multiplier, post-sublayer epsilon 1e-8), text only, one card and one slot. `--kv fp16/fp8/int8/nvfp4` are accepted | Weights are not re-quantized or widened at load, so results follow the GGUF's quantization. The token embedding is the same stored bytes read by the same gather kernel from mapped host memory, so its arithmetic is unchanged. Products and attention use the shared MMQ and decode-attention kernels (token-width effects of the MMQ tile order may differ from llama.cpp). On the 12 GB test card, IQ2_XS puts 7.71 GiB on the card with its 2.50 GiB embedding in host RAM, and starts at `--max-context 262144` with `--kv fp8` or `--kv nvfp4`; IQ3_XXS puts 9.24 GiB on the card with the same embedding in host RAM and starts at `--max-context 262144` with `--kv fp8`. Both generated tokens in the local check; the BF16 quality gate has not been run. A synthetic mini-pack smoke test passed prompt chunks, ring wrap and decode for all four KV formats; the GGUF RoPE parity test covers the interleaved layout. |
| Muse Glimmer fit | The standard release pack is 17.98 GiB; a single 12 GB Ada card cannot hold it. Single-card validation needs a 24 GB Ada card, or split over two cards, or the upstream RAM-streaming branch | No full-pack run was possible on the 12 GB test GPU here. The synthetic mini-pack run covers the Ada decode and A16 prompt code paths and bitwise prompt-split identity, not quality or speed. |
| NVFP4 E2M1 conversion below 12.0 | `fp4_cvt.cuh`'s `e2m1x8_f16x2` decodes E2M1 nibbles in integer arithmetic to exact FP16 pairs, `e4m3x4_f16x2` has an sm_86 software fallback, and the NVFP4 K/V row decoders in `kv_fp4.cuh` keep their exact fp16 software decode; Deepseek41 attention and the conversion users compile on Ada and Ampere | Same values as the 12.0 `cvt.rn.f16x2.e2m1x2` and 8.9 `cvt.rn.f16x2.e4m3x2` instructions; no arithmetic change; `ds41_attn_out_parity` passes on sm_89. |
| Mistral 5 indexer scores | On sm_89 `idx_scores` runs a BF16 tensor-core kernel (the same E4M3 codes as exact BF16 operands, the same epilogue, FP32 accumulation); sm_86 keeps the fp32 scalar kernel; sm_120 keeps the block-scaled MMA | E4M3 codes are exact in BF16 and their products exact in fp32, so a score differs from the scalar/block-scaled paths only in the order of the sums; a near-tied top-k choice can flip. `mistral5_sdsa_parity` and `mistral5_kernels_parity` check the scores against FP64 references (`max_rel=1.79e-5` on sm_89) and the top-k against the kernel's own scores; the plain e4m3 MMA was rejected for its reduced-precision accumulation (`max_rel=1.6e-4`). See [ada-optimizations](ada-optimizations.md). |
| Mistral 5 wide residual and scan ring | Below sm_90 `stream_step` runs a block a row instead of a cluster, and `gdp_scan_prompt`'s TMA bulk copies become `cp.async` copies waited on by `test_wait` polling and a `cp.async.mbarrier.arrive`; the producer warp's 32 lanes copy the row's pieces and arrive on the stage mbarrier (count 32). | No arithmetic changes: the same values in the same sum order, so identity is intended. `mistral5_kernels_parity` covers both forms' outputs; memcheck of `gdp_scan_prompt` reports 0 errors, while racecheck reports the same `cp.async`/mbarrier hazards on the old single-lane and new warp producer (mbarrier-tracked copies are not followed). |
| Mistral 5 dense prompt products | On sm_89 the dense MXFP8 prompt products use MXFP8 activation planes and a 32-token x 128-row CTA on the plain `mma.sync...e4m3` with explicit per-32 UE8M0 scaling accumulated in FP32; the squared ReLU is fused into the up product's epilogue and H goes to MXFP8 planes. Decode windows (rows <= 16) and sm_86 keep the q8_1 `native_mxfp8_mmvq` fallback (with its MLP H in FP32) | On sm_89 activations round to MXFP8 per-32 planes instead of the 12.0 path's block-scaled operands, and each 32-value block's MMA partial uses the plain e4m3 instruction's reduced-precision accumulation before the FP32 scale-add (`max_rel=5.66e-4` of summed terms against FP64 in `test_mxfp8_prompt`; relu2 decoded values within E4M3 quantization `3.59e-2`). The result is not bitwise equal to the 12.0 block-scaled path or the q8_1 fallback; serving checks and greedy text are tracked in [ada-optimizations](ada-optimizations.md). |
| Qwen4exp Q6_K heads (2048-wide) | `q6k_vhead` accepts 8 Q6_K blocks per row (`n_in` 2048) as well as 10/20, and `q6k_head_mmvq` instantiates the exact wide-head kernel for 2048 and 2560; `NativeHead` packs the 2-bit proxy for the 2048-wide head on the verify window, and DFlash 2's drafter head reads the same proxy (with exact `q6k_head_mmvq` fallback) | Rows below the two-stage head's threshold keep the 2-bit proxy's approximate logits; the top rows and argmax are exact (`q6k_vhead_parity` checks spread/flat, width invariance and `col_from`; `q6k_head_parity` checks the exact path bitwise at 2048). On the IQ3_S pack the BF16 smoke reference reads KLD 0.0963 ± 0.0289, top-1 93.33 ± 1.68%, PPL ratio 1.0813 ± 0.0303 (final rerun 0.0974 ± 0.0289, 93.27 ± 1.70%, 1.0848 ± 0.0309) against 0.0982 ± 0.0299, 93.07 ± 1.75%, 1.0827 ± 0.0289 before the head change. The 151.6 MiB proxy costs 124 expert cache slots on 12 GiB. Draft-head top-k ids and rescored probabilities stay exact; benchmark acceptance and token counts were unchanged after wiring DFlash 2. See [ada-optimizations](ada-optimizations.md). |
| Mistral 5 routed prompt experts | Below 12.0 the experts run as two MMQ MXFP4 products (`prefill/moe_mmq.hpp`) over `moe_sort`'s bounds, the blobs read in place as row-major blocks (both matrix dimensions are multiples of 256, so nothing is read past a matrix; the column-major `sparse_down` permutation is not enabled below 12.0): the up product's fused squared ReLU + q8_1 epilogue writes the down product's q8_1 rows straight from the MXFP4 product (J=128 whole tiles, opt forced to 128), then the down product scatters through `moe_sort`'s destinations. The prompt path's BF16/MXFP8 conversion planes use a separate buffer below 12.0, since the update lies inside `w.proj`'s product range. | The W4A8 product's MXFP8 activation planes and fused relu²-to-MXFP8 epilogue become q8_1 activations and a fused q8_1 epilogue, so expert outputs are not bitwise equal to the 12.0 path's; the weight bytes are read as packed. The fused epilogue writes the bits of a J=128 whole-tile FP32 product followed by `relu2_quantize`; `relu2_quantize` is bitwise equal to `relu2` then `quantize` (MXFP4 D4, Q4_K DS4, Q2_K D2S6), so it changes no Ada bits; the fused epilogue's test reference uses the same whole-tile K order because stream-k can split K. The separate conversion buffer and row-major W_down keep the prompt path's conversion scratch from overwriting the input projection and keep MMQ reading the layout the tier stores. The down product's q8_1 rows and two layers' staging of the experts off the card price the fit's need together, so a small card reads in narrower chunks — 1920-2048 rows on 12 GB (the profile below). `prefill_mmq_mxfp4_test` covers the product, `prefill_mmq_tiles_test` the epilogue; `generate_prompt_test` the path end to end. |

### 0.3.1 paths

- **Mixed gate/up layers** (`experts.layout` v7: UD-IQ1_S layer 18 is IQ2_S gate with IQ2_XXS up). Each half is decoded in its
  own format by the same row code; the decode glue and the persistent peer kernel have mixed builds, the MMQ prompt slot is
  padded to whole blocks of both types, and the CPU tier runs each half through its type's row kernel. Intended bitwise-equal
  to the uniform kernels; `mixed_gu_parity` passes bitwise on sm_89.
- **Peer prompt share** (`prefill::PeerShare`). The second card computes its experts' prompt rows from staged group buffers
  with the same MMQ formats and the same q8_1 activations the main card writes, then returns the rows. Intended bitwise-equal
  to the main card's rows; upstream's `peer_share_parity` checks the gathered bytes. `peer_share_parity` and
  `peer_experts_parity` need two GPUs and skip on one; not measured on Ada. The FP4 streamed-chunk fallback is not
  carried, so chunks at or above `stream_all_min()` stay on the primary.
- **Glue-path formats** (Q5_K/Q6_K gate/up rows, IQ4_XS gate/up rows, (IQ3_S|IQ4_XS)/Q8_0 pairs). Same row dots and
  accumulation order, fused launches only; `dec_moe_parity --kq` and `native_grouped_parity --glue` pass bitwise on sm_89.
- **Batch K/V streaming** (`kv_stream`'s segment resolve, `--kv-resident` with `--batch`). Same rows through a segment
  cursor; `kv_stream_parity` passes on sm_89.

On the deployed IQ4_XS pack, 64 greedy tokens (prose ids, int8 KV, expert cache 700, swaps 0, one RTX 4090 at 450 W) are
identical between the pre-merge build and this one.

## Prompt memory and peer execution

Integer MMQ sizes intermediate buffers for all routed rows. Large NVFP4 prompt
chunks can therefore require substantially more scratch memory than the native
FP4 implementation; automatic fitting may select a smaller chunk. Validate actual
allocation sizes and long prompts rather than extrapolating from short fixtures.
Only routed-only prompt chunks are shared with the peer; chunks at or above
`stream_all_min()` stay on the primary. Both peer-exclusive streaming and ordinary
peer placement require separate coverage on a second card.

Prompt splitting retains its existing NVFP4 pack-eligibility check using weight
metadata, independently of the removed execution API. Its inherited cost model
and chunk thresholds have not been calibrated for integer MMQ on Ada; neither
split correctness nor its performance benefit has been established.

## Mistral 5 prompt profile (sm_89)

The portable prompt path's first profile: one RTX 4070 SUPER 12 GB at a 220 W power
limit, single card, the Mistral 5 Nano MXFP4 pack (52.0 GiB: 4.28 GiB dense on the
card, 59 of 512 experts per layer resident, the rest streamed from RAM; the tier
carries 29 layers of expert copies). One run per depth; the 4096-token point is the
first prompt after load. Engine `e7cb319e6`, `sync/basalt-0.9.0`.

- **Micro** (`m5_mx_bench`, L2-cold weight copies behind a 478-479 GB/s read probe):
  the dense products reach 10-20 TFLOP/s at prompt widths, and the widest shape is flat
  from 512 to 16384 columns (13.7, 14.1, 14.0 TFLOP/s), so chunk width past ~512 rows
  buys little product throughput. Mid-sized shapes dip ~18% from 512 to 4096 columns and
  hold there ({3072,3072}: 19.7 → 16.2); the {512,3072} indexer-query shape drops to
  10.1 at 16384 columns against 19.7 at 4096, cause not pinned (not DRAM traffic at
  face value). The sliced quantizer costs 0.4-3.4% of a product's time (397-445 GB/s at
  16384 columns, 547-779 at 512 where the inputs stay L2-resident). The widest shape's
  output hash is identical at all three widths — same weights and input prefix, so
  per-column bitwise invariance across a 32× width range. The expert-class product
  (`prefill_mmq_mxfp4_test` bench mode, its own fixed geometry) runs 16.8 TFLOP/s, the
  same class as the dense rates.
- **Fit** (the engine log): every depth settles at 1920-2048-row chunks. The fit prices
  the buffers plus two layers' staging of the experts off the card — 2 × ~511 × 3.34 MB
  ≈ 3.2 GiB once the tier lends — and pp4096 was 194 MiB short at 4096 rows, pp16384
  131 MiB short at 3840.
- **End to end** (`basalt-bench -p 4096,16384,65536`, the serve's lines): 384.5, 417.1
  and 471.2 tok/s (the bench's own table reads 408/424/473 engine-side; the gap is
  per-request overhead it excludes). The marginal rate between the 4K and 64K points is
  2.09 ms/token (478 tok/s); the depth progression is per-request fixed-cost
  amortization (~1.9 s from the endpoint fit; the middle point runs 2.7 s over it and
  also decoded 32 tokens at 37 tok/s). What the ~1.9 s is, and the middle point's
  excess, are unattributed — warm second runs at each depth would separate them.
- **The floor**: at the 64K depth, every bench shape on all 29 expert-carrying layers
  would be 628 TFLOP dense plus 217 TFLOP of expert MMQ, ~50 s at the micro's measured
  rates — at most ~40% of the 125.9 s run, and the bound is generous (the 8-shape set
  is the union across block kinds). The rest of the run is the portable attention,
  indexer, norm, sort and staging paths.
- **Tier summary** (the 64K run): 45.9% of lookups hit VRAM, 54.1% the CPU pool,
  25.3 GB over the bus in 471 ms (53.7 GB/s, at most 0.4% of the run) — at face value
  staging traffic is not the prompt's bottleneck; what the lookups cover of the prompt
  path's expert reads this run alone cannot say.

## Quality against BF16 (sm_89)

The first end-to-end quality measurement of the Ada port, on the merged build (`main` at
`ed0a70750`): the deployed IQ3_S pack against a locally built BF16 reference, through
`basalt-bench --quality`.

- **Pack:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt` — native GGUF expert blocks, no `dense_i8`.
- **Reference:** the BF16 `Qwen/Qwen4-35B-A3B` checkpoint (index sha256 `0e83dee4…e947`) in vLLM
  `0.35.0rc1.dev443+g4fb7750de`, teacher-forced over the [quality suite](quality-suite.md)'s 417
  conversations; the slimmed assistant-row file holds 203,374 rows (sha256 `978340ca…faf99`). The
  file's metadata holds the generation and extraction settings (bf16, 96 GB CPU offload, triton MoE
  backend, top-256 cut at 1e-6).
- **Run:** `basalt-bench --model <pack> --quality <ref> --quality-max-context 34000`; the engine took
  its defaults for everything else — expert cache 0 slots (no VRAM tier; experts stream from host
  memory), fp16 KV, no resident experts, default prefill, `--prompt-cache 0`, teacher-forced with no
  drafting. One RTX 4070 Super at an enforced 220 W limit, PCIe Gen3 x16 host (link probe 10.3-11.7
  GB/s), Xeon E5-2680 v4 (AVX-2 expert kernels); 1490 s for the suite.
- **Results** (assistant rows, conversation-bootstrap bars):

| KLD mean | median | p99 | max | top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.121488 ± 0.005907 | 0.000804 | 1.919553 | 20.789546 | 91.67 ± 0.31% | 1.103119 ± 0.005278 |

  Mean dp -3.62 ± 0.16%, RMS dp 15.14 ± 0.33%; PPL 1.2956 ± 0.0126 against the reference's
  1.1745 ± 0.0063. 4,820,452 reference ids fell outside the engine's top-256 rows and were bounded
  by the row minimum, per the method.
- **Status:** a baseline, not a gate comparison — no previous build was scored against this
  reference, so no paired "same or better" number exists yet; later changes pair against this run
  ([paired mode](quality-suite.md)). The distribution is heavily right-tailed (median 0.0008, p99
  1.92, max 20.8): most rows are near-identical, a few cascade.

### The UD-Q4_K_XL `hc_fp8` pack

The converted pack (`Qwen4-35B-A3B-UD-Q4_K_XL.basalt` plus `--hc-fp8` from the local BF16 checkpoint, then
`--one-copy`) was scored with the same reference (`ref_assistant.safetensors`) and defaults; max-context 5120:
`basalt-bench --model <pack> --quality ref_assistant.safetensors --quality-max-context 5120`, one RTX 4070 Super at
220 W, Xeon E5-2680 v4. The run took 1205 s.

- **Results:** 410 of the 417 conversations (7 skipped above max-context), 199,277 assistant rows.

| KLD mean | median | p99 | max | top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.050337 ± 0.002747 | 0.000241 | 0.846277 | 16.074366 | 94.79 ± 0.22% | 1.020535 ± 0.001348 |

  Mean dp -1.50 ± 0.08%, RMS dp 10.04 ± 0.25%; PPL 1.1990 ± 0.0078 against the reference's 1.1748 ± 0.0065.
  2,989,776 reference ids fell outside the engine's top-256 rows and were bounded by the row minimum. On the
  10-conversation smoke reference (4861 rows) the same pack scored KLD 0.0382 ± 0.0122, top-1 95.82 ± 1.10%, PPL
  ratio 1.0167 ± 0.0064, against the same pack's hc8 form 0.0402 ± 0.0126, 95.52 ± 1.06%, 1.0218 ± 0.0095
  (separate runs, not paired). The pack's own quantization dominates the distance; this run is not a paired A/B
  against a previous Ada build because the pack was refused at load before.

The merged v0.11.0 build was scored on the same pack and reference with
`basalt-bench --model /opt/basalt/models/Qwen4-35B-A3B-UD-Q4_K_XL-hcfp8-onecopy.basalt --quality /opt/basalt/quality/work/ref_assistant.safetensors --quality-max-context 5120 --power-label 220`,
one RTX 4070 SUPER 12 GiB at 220 W and engine defaults. Over 410 conversations and 199,277 assistant rows it gives KLD mean
0.050246 ± 0.002717 (median 0.000240, p99 0.852611, max 15.854834), top-1 94.81 ± 0.22% and PPL ratio 1.020764 ± 0.001347.
The 10-conversation smoke reference (4,861 rows) gives KLD 0.039225 ± 0.012408, top-1 95.95 ± 1.04% and PPL ratio
1.020779 ± 0.010562; both match the earlier build within the conversation-bootstrap error bars.

### The Unbound Q4_K_M pack

The per-tensor mixed `Qwen4-35B-A3B-Unbound` Q4_K_M GGUF, packed with the converter at
`b1547016b`: its expert-type promotion moves layers 0-9's gate and their Q4_K downs to Q6_K
and layer 39's gate to Q8_0 — precision-increasing versus the stored bytes, every other
tensor bit-identical — with DFlash2 attached. The engine is the source at `d2d354617`; the
scored binary's stamp reads `a28c466362-dirty`, taken when it was built before those commits
captured the tree, and no engine source changed after them.

- **Run:** the command and reference of the baseline above; the engine took its defaults for
  everything else. One RTX 4070 Super at an enforced 220 W limit, PCIe Gen3 x16 host, Xeon
  E5-2680 v4 (AVX-2 expert kernels); 1690 s for the suite.
- **Results** (assistant rows, conversation-bootstrap bars):

| KLD mean | median | p99 | max | top-1 | PPL ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.136857 ± 0.005341 | 0.001531 | 1.947692 | 12.288059 | 91.86 ± 0.30% | 1.075819 ± 0.004555 |

  Mean dp -1.84 ± 0.15%, RMS dp 15.26 ± 0.29%; PPL 1.2635 ± 0.0113 against the reference's
  1.1745 ± 0.0063. 5,237,753 reference ids fell outside the engine's top-256 rows.
- **Status:** a pack-versus-pack comparison against the same reference, not a paired A/B of
  the promotion — the pack before it never loaded. Against the IQ3_S baseline: better PPL, dp
  and top-1, a better tail (max 12.3 versus 20.8), a ~2σ worse KLD mean (0.1369 versus
  0.1215) — mean KLD is dominated by a few cascading rows, and these are different
  quantizations of the same base.

## Required evidence

The [contribution requirements](../../CONTRIBUTING.md) apply, in particular the
parity test every new or changed kernel needs. Existing kernel and prompt-path
parity tests must pass against the current reference kernels and independent CPU
references, including non-finite output rejection, model geometry, window widths,
and token positions.

Memory, race, initialization, and synchronization checks are required for changed
copy and synchronization paths. Resource and graph-capture behavior must be
verified on the target GPU, not inferred from a successful host test.

The completed port requires decode-path PPL/KLD and top-1 agreement against the
BF16 reference ([method](quality.md#the-bf16-reference)), plus prefill/long-context and
MTP on/off checks. Report the exact
model and fixture identities, pinned expert placement, reference provenance,
configuration, and enforced GPU power limit with results. Do not treat the
short quality fixture as coverage of every prompt path.

The gate is not complete. Kernel parity and memory, race, initialization and
synchronization checks pass on sm_89, and the end-to-end quality result against the BF16
reference is established above — the first full-suite measurement, with no paired pre-merge
baseline against this reference yet. MTP on/off checks and performance claims remain open.

For Muse Glimmer 1.5, the Ada kernels, A16 prompt path, GGUF-quantized path and synthetic
mini-pack smoke are covered as listed above, but full-pack BF16 quality (KLD/PPL/top-1), long
prompt quality and real two-card split execution on a second GPU remain open. The GGUF path's
IQ2_XS and IQ3_XXS real-pack checks covered load and short generation on one 12 GB card, not
BF16 or llama.cpp parity.
