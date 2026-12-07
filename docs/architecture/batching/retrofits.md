# Retrofits

[简体中文](../../zh/architecture/batching/retrofits.md)

How each model sits on the [batched decoding](index.md) driver: its state, the kernels that read it, its cap and what its
sessions share.

### Inkling 2 Mini

- **State:** per visit (48 layer applications, the loop's core three times) a `VisitCache`: K/V (a window ring on sliding
  layers, a cell per position on full ones) and four convolution rings (key and value inputs, attention output, experts'
  sum), all indexed by position. The block-attention mixes, loop controllers and messages live inside one forward: no state.
  The DSpark drafter's context is per session.
- **Kernels that read state:** the attention's preparation (key and value convolutions, cache and ring writes), the attention
  itself, `post_attn` (the attention output's convolution), `moe_finish` (the experts' sum's convolution), and `mix_norm`'s
  L2 read-ahead of older cells. Each takes a segment table (`Segments` in its args: per segment its first row and its caches);
  without one (n = 0) the call is one conversation's.
- **The fused small-window attention** (1 to 3 rows, one cluster kernel) stays solo-only; a batch takes the prepare, split
  and combine kernels, which give the same bits.
- **Cap:** 320 rows (`kBatchRows`; 16 a slot below 20 slots) and 64 slots, the segments one window holds (`kWindowSegsMax`).
- **On the driver:** `batch_stage` stages every row's token and position, `batch_forward` runs the visits with each
  segment's caches, then the head over every row into the shared batch logits, and commits each session's drafter context
  from its rows of the shared tap; `batch_take` copies a segment's head rows into its session's logits; `batch_draw` samples
  with the session's own sampler into its pinned picks. With experts on the CPU, `batch_stage` takes the CPU experts'
  admission and `batch_end` gives it up at the driver's sync, withholding a window the CPU experts' abort interrupted.
- **Shared:** the forward's row buffers and expert scratch, the prompt path (its chunk buffers) and the drafter's tap.

### Hy4-flash

- **State:** MLA latent rows per sparse layer and the indexer's pooled keys (one per 4 positions), sliding-window rings, the
  indexer's rows of the last positions, the Engram history (the conversation's own tokens), the DFly2 drafter's tap, the
  sampler and the logits. Hyper-connections are stateless.
- **Kernels:** they already take a position per row (`mla_query`, the row spans of `mla_attend`); only a cache's base is per
  conversation. The batch runs each segment's cache write, attention and indexer (ring rows, pooled keys, selection) as one
  launch of its rows over its own state; every other launch takes every row. The Engram's lookups read each row's own
  history on the host.
- **On the driver:** `batch_captured` is false: the host waits for the router's ids and places each layer's experts between
  three graphs a layer. The graphs hold no session state (the per-segment launches run between them), so they are the card's,
  keyed by a row bucket. `batch_ready` is false for a session holding a picture's rotary table.
- **Cap:** 64 rows (8 a slot below 8 slots); a window wider than a session's own (8) asks the tier once for all its rows. With frozen tiers every row's
  pick and logits equal its solo window's.
- **Checks:** both with the tier frozen and its size pinned (`--diag-tier-frozen --expert-cache N`): each running slot costs
  VRAM, so an unpinned tier holds fewer experts at more slots; a frozen tier never gives its slots to growing caches (a slot
  the card cannot back waits for room). The serve check runs on one card: with a second card a
  prompt's experts split between the cards by measured rates, so two engine starts can differ (in turn as well); together
  equals alone on two cards too.
- **Experts:** one tier shared by every session. Most decode time goes to experts on the bus and in RAM, so the MoE caveat
  ([identity](identity.md#the-moe-caveat)) decides whether more rows pay.

### DeepSeek-V4.1-Flash

- **State:** the window ring, the compressed KV rows and index keys of the kv-source layers, and the compressor's partial-group
  state (`st_kv`, `st_sc`): order-dependent, so a segment's rows update its own state in order, like a recurrence. Engram as
  Hy4.
- **Kernels:** the compressor and the indexer take segments the way GDN does (`dec_gdn_rec_seg`: each segment from its own
  state); the window and compressed attention take per-segment caches.
- **On the driver:** the session derives `BatchSession`, `batch_rows` 8 a slot (a decode window's `kMaxT`) up to 64 (`kMaxRows`), `batch_captured` false
  (the host places experts layer by layer, so the forward runs directly every window). Per segment: the attention through
  that session's own ops (caches, ring, compressor state: the same call as its solo window of that many rows), the Engram
  reads and projection, the DSpark feature rows. Every row: the mixes, norms, router, shared and routed experts and the
  head. `draft_batch` runs each session's DSpark block in turn (one shared drafter) and holds its drafts for `draft_end`.
- **Experts:** mostly in RAM and in the file on most machines. Batching is slower than the windows in turn when most
  experts are in RAM (the [MoE caveat](identity.md#the-moe-caveat)): a batch's rows reach a wider union of RAM experts, and past 8 slots the 64-row cap
  trims each slot's drafts. That is a limit of the hardware, accepted for one batching path. One slot runs its solo window, the
  same code, so it is unchanged.

### Qwen3.8-Flash-Next

- **State:** per slot a session state carved like the solo session's (on one card slot 0 is the solo session): the GDN
  recurrences and convolution histories, the QSA layers' INT8 K/V (elastic: cells backed out of the expert cache's tail on
  demand) with the indexer's tails and pooled rows, and the PLE history. The drafter's K/V is the drafter's store of the
  slot.
- **Kernels:** the verifier's batch window (`Verifier::run_slot_segs`) runs segments of several slots over their own
  states, one graph per row count; a segment's rows are its slot's window.
- **On the driver:** a slot is a `QfnSlotSession` (`serve/slot_session.cpp`), `batch_captured` false (the host serves each
  layer's CPU experts). `batch_forward` runs the window on the verifier, which draws every row with its slot's sampling, and
  `batch_draw` hands back the picks. A window's kept rows are committed at `decode_kept`, beside the drafts when drafts
  follow. `draft_batch` runs the draft chain of each slot that goes on, stopped by its own length rule (`own_window`, so the
  windows take max-min fair shares); when the window holds as many rows as slots, the slots likeliest to use drafts make
  them and the others only advance their draft K/V. Between rounds the runtime backs each slot's next cells (a slot whose
  cells wait for a prompt read beside it sits the round out, `slot_ready`) and steps the adaptive tier. The runtime's own
  serving (prompt split, peer tier, conversation cache, the solo loop) stays its own.
- **Cap:** 8 rows a slot (`kVerifySegMaxT`), up to 64 where the host plans a window's experts (`kVerifyHostMaxT`) and 256 with
  every expert resident (`kVerifyMaxT`). `--max-running 1` with `--kv int8` is one slot (the batch identity
  tool's reference).
- **Checks:** `--diag-batch-check` runs in the serving engine, where the slots exist; a slot reads the check's prompt
  through its own windows.
- **Row invariance:** a window's CPU experts take a kernel by the window's row count, so a row's bits can depend on the
  other rows when its experts are in RAM. Solo windows against the same windows batched agree bitwise (the batch check);
  a slot decoding beside others can part from its tokens alone.
- **Gate:** no slot count slower than Flash-Next's own rounds, measured with int8 KV, a pinned expert cache and adapting
  tiers, on the bench fixtures in turn (A/B order alternated). Results are on the benchmark pages.
