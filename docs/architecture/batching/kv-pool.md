# The KV pool

[简体中文](../../zh/architecture/batching/kv-pool.md)

How the sessions' per-position cells are backed on the [batched decoding](index.md) pages' terms.

Every slot reaches the whole `--max-context`; there is no per-slot share. A model may back its sessions' per-position cells
from one pool per card (`core::KvPool`): each cache reserves the address range of the whole context (`core::ElasticArray`,
one allocation granule a step) and maps it as the conversation grows, so addresses, kernels and captured graphs are those of
a contiguous cache and a row's bits do not change. The model sizes the pool at start from what its weights, the sessions' own
buffers (rings, small state), the shared scratch and the spare leave: at least one session at the whole context or every
session at its first granule, whichever is more, spilling experts only below that. The session hooks are `ModelSession::kv_back` (Refused, nothing
changed, when the pool is short), `kv_trim` and `kv_pool_line`; a model without a pool keeps the defaults and sizes every
session at the whole context.

The session runtime (`session_engine.cpp`) backs a request's prompt and first window before it reads (`admit_room`) and every
active slot's next window before each round (`next_batch_window`). A short pool parks idle conversations first, the longest
idle first, into the RAM tier (`ConversationCache::put_slot`) or only on disk, else they are dropped; then a batch admission
answers `BWAIT <slot>` and the server asks again after the next `BDONE`, no admission runs while a slot waits, and a slot
that cannot grow sits out (`slot_ready`). A request the pool cannot back with nothing running that could give room back
ends with `ERR context_kv_room` and the pool's own reason (`protocol.hpp`), which the server answers as it answers a prompt
over the context: a 400. When every running slot waits, the newest ends with finish `room` and keeps its
conversation, which the next round parks. Cached KV also gives way to experts: before a session backs cells, while
`kv_room_wanted` says experts that gave their room to caches (expert copies, an expert tier's slots) want it, or the grow
would send some back, idle conversations park the same way and `kv_room_take` puts the experts back on the card; a request's
start also gives the pool the cells past its prompt and first window. Nothing parks between backs: an idle conversation
stays in VRAM until a back asks for its room, as vLLM's cached blocks go only when a new block needs them.

With `--kv-pool off` (the server's `--no-kv-pool`) the model sizes the pool as every session at the whole context and each
session backs all of it when it starts and never trims it: dedicated, fixed per-slot KV, the same cells and bits as a model
without a pool, and `kv_back` never refuses. It takes `--max-running` 2 or more (the engine refuses it with one slot,
whose pool already grows with its conversation and lends the rest of the card to expert copies).
