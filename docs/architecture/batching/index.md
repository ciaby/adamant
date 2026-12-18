# Batched decoding

[简体中文](../../zh/architecture/batching/index.md)

How several conversations share one pass through the weights, for engine contributors. A model that follows this page gets
batched slots from the shared engine; the rest of it is the model's state and its stateful kernels.

The topic's other pages: [the KV pool](kv-pool.md), [adding batching to a model](adding.md), [retrofits](retrofits.md) and
[identity, cost and tests](identity.md).

## The idea

Every model already runs windows of 2 to 8 rows for speculative verify: the anchor and its drafts go through the weights in
one pass. The products, the experts, the head, the norms and the mixes are row-agnostic: a row's result does not depend on
the other rows of its call. A batch is the same window with rows from several conversations. Only what a row reads of its
own conversation differs:

- attention reads its conversation's K/V at its own positions;
- per-conversation state (recurrent state, short convolutions' rings, window rings, compressor state) is read and written per
  conversation;
- each conversation accepts or rejects its own drafts and keeps its own bookkeeping.

## The interface

The interface is `include/basalt/model/adapter.hpp`; the shared serve rounds (`src/program/serve/batch_round.cpp`) drive it,
from the shared engine (`session_engine.cpp`) and from a model's own serving runtime alike. Every model batches through it:
one batching path, no model-specific batching mode.

- **Sessions are slots.** A model makes one `ModelSession` per slot (`LoadRequest::sessions`). A session owns its
  conversation's state: caches, rings, recurrent state, the drafter's context, its sampler and its last logits.
- **`int batch_rows()`** is the rows one batched pass holds in all, 0 for a model that does not batch;
  **`round_rows(slots)`** the rows a round of that many slots shares among drafts (batch_rows() by default): with one
  row a slot no slot drafts, and a one-row segment's recurrent state is written in place (no state commit).
- **`decode_batch(sessions, reqs, n)`** runs the windows `reqs[i]` of the distinct sessions `sessions[i]` as one pass. Each
  session ends exactly as after its own `decode_window(reqs[i])`: its picks, its last logits, its drafter's context.
- **`decode_kept(sessions, kept, n)`**, after the accept and before any drafts: the rows each window keeps. A model that
  settles a window's state at once (a verifier that rolls the rejected rows back) commits here; by default the next
  window's position says it.
- **`draft_batch(peers, anchors, pos, n, count)`** starts the drafts of several sessions in one pass where the drafter can
  (the default runs them in turn).

### The row-tagged window

A batch window is a list of segments. Segment i is one session's window: rows `row0[i] .. row0[i + 1] - 1`, tagged with that
session and positions `pos0[i]`, `pos0[i] + 1`, ... A drafted window is a segment of several rows; a batch of plain decodes
is segments of one row each. Rows of a segment always sit at consecutive positions of one conversation, which is what the
short convolutions and recurrences need: a row's convolution reads the rows before it in its own segment, then its
conversation's ring. Arbitrary per-row tags would buy nothing (a conversation's rows are always a run) and cost every
convolution a search.

Positions and tokens are staged on the card per row, so a captured graph replays at any positions. The segment table
(which rows belong to which session, and each session's cache addresses) is fixed per composition: the sessions and their
row counts. A model captures one graph per composition and keeps the most recently used ones: 16 a slot of the start, up to 128 (`BatchShared::graph_cap`), which is what a start that charges for the graphs sets aside.

### Scheduling slots x draft rows

The shared engine schedules; a model only states its cap and its most slots (`ModelAdapter::max_slots`, the segments of one
window): a start asking for more slots (`--max-running`) is refused, naming the model and the limit. A start's windows hold
`model::batch_window_rows(slots, a slot's window, cap)` rows, the cap only at enough slots to fill it, so the buffers a window's
rows take are paid for the slots the start runs. Each round, every busy slot drafts its next window. With no more
slots than rows one pass serves every slot (`batch_confident_shares`, after ingine-batch): each slot verifies its leading drafts
while the joint of their calibrated chances stays above half the busy share of the slots, at least 2 and at most 4; past the cap
the least likely drafts beyond each slot's first 2 come off first. A lone slot takes the policy's window (`batch_shares`). A
drafter that sets its own windows' length (`own_window`: a stop rule in its chain) states no chances to weigh: each window
takes the rows it would take alone, shared max-min fairly when they do not fit (`batch_fair_shares`: the windows wanting
least served in full, the others splitting what is left), and the policy only weighs a lookup proposal against its drafts.
With more slots than rows each may take the cap and the windows are packed first fit into passes of at most `cap` rows
(`batch_groups`). A lone window runs as `decode_window`, the solo path. The engine keeps one draft policy for solo windows and
one for batch windows, whose rounds cost differently. A runtime may hold a slot out of a round (`slot_ready`, Flash-Next's
elastic KV beside a prompt read); it keeps its place.

A short text part before a prompt's last token (`Request::kWindowReadMax`, a model with `prompt_fold_window` above 1) is
read as decode windows of forced rows. A batch admission leaves it to its slot (`BSlot::pend`), so many prompts share
one pass over the weights. A solo request reads the same windows itself (`read_windows`). When another slot is running
or another admission is waiting for a separate slot, a fresh short text prompt can share both parts of its read.
Its first stop must be the turn checkpoint within `prompt_fold_turn_limit`. A window ends exactly at that checkpoint
and the slot saves it before reading the reply header. Groups containing these prefix windows split at the model's
preferred width for one slot (`round_rows(1)`) so the forced rows keep the same expert plan. With all experts
resident the full batch still fits.

## Shared code and what a model provides

Shared code never names a model (`tools/check_model_layering.sh`).

| Piece | Where |
| --- | --- |
| The session interface: `batch_rows`, `decode_batch`, `decode_kept`, `draft_batch`, `own_window` | `model/adapter.hpp` |
| Rounds, row shares by the drafts' chances, groups, per-slot accept and output, for every runtime | `src/program/serve/batch_round.cpp`, `batch_plan.hpp` |
| Slot admission and the slots' conversations | `src/program/serve/request_finish.cpp`, `request_restore.cpp` |
| The driver: `decode_batch` for any model (checks, segments, head rows, graph per composition, stream order, one sync, picks) | `model/batch_driver.hpp` (`BatchSession`) |
| A batch window's segments (rows, per-row positions and tokens) and the graph cache keyed by composition | `model/batch_window.hpp` |
| The device form of the segment table and a row's segment lookup, for any model's kernels | `kernels/window_segs.hpp` |
| Segment-aware shared kernels: attention (`gqa_decode_attn_segs`), GDN recurrence (`dec_gdn_rec_seg`) | `kernels/gqa_attn.hpp`, `kernels/gdn_window.hpp` |
| The conformance check: each session's windows alone from a fresh start against the same windows in company, bitwise | `model/batch_check.hpp`, `--diag-batch-check` |
| Serve identity and throughput across slot counts against one slot | `tools/batch_identity.py` |

### Per-slot state and shared scratch

A session holds only its conversation: caches, rings, recurrent state, the drafter's context, its sampler and its last
logits. Everything one forward call needs and drops when it ends (row buffers, activations, expert staging, attention and
product workspaces, the prompt path's chunk buffers, a drafter's tap) is the model's shared scratch, allocated once for every
session. That is safe because the engine runs one call at a time: each session call syncs its stream before it returns, and
the driver syncs every session's stream before a batch runs on the leader's. A model sizes its memory as per-session state
times the slots plus the shared scratch once, so more slots cost only their caches.

## Models on the driver

Every model batches through the shared driver and the shared rounds: no separate batching path.

- **Qwen3.8-27B and Qwen3.6-35B-A3B** (the dense stack, `src/dense`) are on the driver. A window holds up to 128 rows
  (`kBatch`, two of the window gemm's 64-row groups); a decode window's routed experts run on tensor cores whatever its rows
  (W4A16, FP32 chains, `moe_tile.cu`); its kernels read device-resident segment tables (GDN's `BatchTable` through
  `dec_gdn_rec_seg_split`, attention's `AttnBatchMeta` and per-layer `AttnSegKv` through `attn_qk_prepare_segs_dev` and
  `gqa_decode_attn_segs_dev`), which carry each segment's cache and recurrent-state addresses beside its rows. `batch_reserve`
  settles a session (the last window's GDN commit on its side stream; the driver readies every session before it waits on any,
  so the commits run side by side) and prepares its draw; `batch_stage` packs the rows' tokens, rope positions (each session's
  offset), segment table and per-layer KV addresses (`stage_batch`); `batch_forward` is the layer walk and the head over every
  row into `WindowScratch` (`batch_body`, keyed by launch shape alone via `batch_key_per_seg` and `batch_key_sessions` false);
  `batch_take` copies each segment's logits, MTP hidden and block-drafter rows into its session and updates bookkeeping;
  `batch_draw` runs its sampler. The window scratch is the model's, shared by every session. A layer split runs its two cards'
  graphs itself (`batch_captured` false: `forward_batch` keeps each card's shape-keyed graphs in its model's `BatchShared`).
  The block drafter's batched pass (`draft_batch`) stays the model's.
- **Gemma 4** (`src/models/gemma4`) is on the driver. A window holds 16 rows a slot (`kRows`) up to 64 (`kBatchRows`); a pack with
  experts keeps 16 without the KV pool or with experts off the card; the attention runs a window's rows in groups of 16 (its split scratch), each group with its rows'
  segments (`KvSegs`).
- **Qwen3.8-Flash-Next** (`src/models/qwen4exp`) keeps its own serving runtime (prompt split, elastic KV arena, peer
  expert tier, conversation cache); its slots batch through the shared rounds and driver (see [retrofits](retrofits.md)).

How each model sits on the driver is in [retrofits](retrofits.md): its state, the kernels that read it, its cap and what its
sessions share.
