# Two cards

[简体中文](../../zh/models/glm-5-3-flash/two-cards.md)

Part of [GLM-5.3-Flash](../glm-5-3-flash.md).

`--gpu 0,1 --gpu-mode peer` deals a second card a block of layers' expert homes, in the shared tier the other
mixture-of-experts models use ([several GPUs](../../configuration/gpus.md)). The start adds `peer GPU 1: 2205
experts` - the peer's CUDA ordinal, which is 1 inside the narrowed view however `nvidia-smi` numbers that card and
whatever order the two were given in - and reads `expert homes of 288 per layer: main card A, second card B, RAM C,
file D`; `TIER final` gains a `B% second card` term between VRAM and bus copy.

The peer computes its experts with the card's own grouped kernels, over a `q8_1` copy of the same block activations
the card quantizes on the device, so its rows are card rows rather than pool rows: the difference between the two
paths is card-versus-pool, not one card versus another. Its share of a block goes out before the lookup, so the
peer works while the main card's launches and the pool's rows are in flight, and its rows land in the same pinned
block the pool writes into: `cudaDeviceCanAccessPeer` is 0 between consumer cards (checked on a GeForce RTX 4070 Ti
SUPER and a 5080, both ways), so every row a peer computes comes home over the host. In a prompt chunk the peer takes
its own experts and, priced against its link, a share of the RAM ones, through the prompt share the other expert
models use (`prefill::PeerShare`); its rows join the main card's before the weighted sum.

An sm_89 (Ada) card is accepted as the peer of a `-DPEER_ADA=ON` build ([an older peer
card](../../configuration/gpus.md#an-older-peer-card)); the tier's kernels this path uses are among those it
compiles for sm_89. The drafter's tier stays on the main card whatever the cards: a draft is one row, and its block
would compete with 45 model layers for the peer's slots.

Peer speed, measured against the RTX 5080 alone with a GeForce RTX 4070 Ti SUPER as its peer - IQ1_S pack,
`--max-context 4096 --max-new 128 --diag-tier-frozen`, one 6-token prompt: 128 tokens in **8,288 ms** against
**7,369 ms** with the peer, 15.4 against **17.4 tok/s (+12.5%)**, and those five prompt rows in 323 against 295 ms.
The peer took `peer GPU 1: 2205 experts`: 49 of the 288 a layer across layers 0-44, 12.9 GiB of its 16 GiB at the
default `--peer-reserve-mib 600`. `TIER final` read `10.4% VRAM, 0.0% second card, 89.6% CPU` on one card and
`10.6% VRAM, 15.5% second card, 73.8% CPU` with it - the 6,977 lookups the peer took are the ones the pool gave up,
and the pool is the bottleneck path, so the move pays almost as much as it costs: two thirds of the ideal gain. The
shortfall is the per-block handshake - the activation copy into pinned memory and the `arm`/`raise`/`run_fetched`/
`finish` launches that go with it - and not the host's wait for the writers: the block's sum now queues behind a word
the host raises once those rows land (`core::JoinWord`), which is all that wait could be hidden behind while the pass
runs one stream and one block per window.

Pin the tier when a number has to read across runs; the arms never agree pick for pick, because a peer takes homes
the main card or RAM would otherwise have had:

```
bin/basalt --model GLM5.3-Flash-UD-IQ1_S.basalt --gpu 0              --diag-tier-frozen ...
bin/basalt --model GLM5.3-Flash-UD-IQ1_S.basalt --gpu 0,1 --gpu-mode peer --diag-tier-frozen ...
```

Both arms name the main card first. Where the Blackwell card is not ordinal 0, its ordinal goes first: `--gpu 1`
alone and `--gpu 1,0 --gpu-mode peer` reach the same two arms on such a machine.

`--diag-tier-vram` is the other pin, but it caps the main card's slots only: it leaves the deal of the peer's homes
alone, so use `--diag-tier-frozen` across a peer comparison. It is also a different regime, because frozen switches
off the promotions - and with them the peer's scratch slots, where it computes experts it does not hold. On live
promotions the peer does far more than the frozen run's 15.5%: over the 20 chunks of the [perplexity
gate](../glm-5-3-flash.md#parity), with the main card capped at 8 copies a layer, `TIER final` read
`2691066 lookups: 20.9% VRAM, 0.0% second card, 12.2% bus copy, 66.9% CPU` on one card against
`2691027: 8.2% VRAM, 51.6% second card, 8.1% bus copy, 32.1% CPU` with it. Wall time 586.5 s against **422.4 s**:
the 256-token prompts 8,325 against 5,259 ms a chunk, the scored decode 20,999 against 15,858. Perplexity did not
move ([Parity](../glm-5-3-flash.md#parity)), which is what makes the offload worth having; whether the cap flatters
the peer is measured below.

**Nothing pinned, which is what a user runs, the peer is worth about the gate's 28% and far more than the frozen
run's 12.5%.** `bin/basalt-bench -t conv,prose --seed 7` over two 1,200-token fixtures, one process per measurement,
arms alternated one card, peer, peer, one card, both at the engine's defaults (`--max-context 8192`, no tier flag):

| fixture | one card | peer | | ms a window |
| --- | ---: | ---: | ---: | ---: |
| tg conv | 15.22 (15.20, 15.25) | **20.11** (20.07, 20.15) | +32.1% | 65.7 → 49.7 |
| tg prose | 16.78 (16.67, 16.90) | **23.16** (22.85, 23.47) | +38.0% | 59.6 → 43.2 |

`TIER final` reads `46.9% VRAM, 0.0% second card, 18.1% bus copy, 35.0% CPU` on one card against
`24.9% VRAM, 48.3% second card, 10.0% bus copy, 16.8% CPU` with it, the peer taking `peer GPU 1: 2430 experts` -
54 of the 288 a layer over layers 0-44 - and the RAM tier down from 78.0 to 63.4 GiB. tok/s and passes a second are
the same figure in these rows: `--spec` is 0 for this arch ([Drafting](../glm-5-3-flash.md#drafting)), so a window
is one row.

The pinned arm, `--diag-tier-vram 8`, reads the same way: conv 12.53 against **16.72** and prose 13.21 against
**19.74**, +33.5% and +49.4%, two processes of one arm 0.3% apart with byte-identical `TIER final` lines. So the cap is
not what makes the peer look good; prose reads larger only because the cap costs the one-card run 18-21%.