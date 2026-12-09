# Adding batching to a model

[简体中文](../../zh/architecture/batching/adding.md)

The steps a model takes to sit on the [batched decoding](index.md) driver.

1. Split the session's allocations: per-slot state in the session, the forward scratch in one object the sessions share.
2. Make each stateful kernel take a `kernels::WindowSegs` beside each segment's state: attention over that segment's cache,
   convolutions that stop at the segment's first row, recurrences from the segment's own state. Prove each with a kernel
   parity test: several conversations in one call bitwise equal to each alone.
3. Derive the session from `model::BatchSession` and write its hooks: `batch_rows` (the widest row-invariant window),
   `batch_name`, `batch_context`, `batch_shared`, `batch_stream`, `batch_reserve` (room for positions), `batch_stage` (rows'
   tokens and positions to the card, the launch bounds into the graph key), `batch_forward` (the layers over the segments and
   the head; false with an error when the window fails), `batch_take` (a segment's logits rows into its session, its
   history) and `batch_draw` (its draws, queued). A model whose forward only launches is captured by the driver, a graph per
   composition. A model whose host steers its forward between launches (Hy4 places its experts between per-layer graphs)
   returns false from `batch_captured`: the driver runs its forward directly every window and the model replays its own
   graphs of the stretches between. A session whose state the batch path does not cover yet returns false from
   `batch_ready`, and the batch's windows run in turn. `batch_end` (optional) runs once on every exit after `batch_stage`,
   with the status of the stream's sync after every draw (none on an earlier exit); false withholds the window's results.
4. Run the checks: `basalt --model FILE --max-running 4 --tokens-file PROMPT --diag-batch-check` (every row of every composition
   bitwise its alone run from a fresh start, and a control pass that repeats the company pass), then `tools/batch_identity.py ENGINE --model FILE --slots 1,2,4,8` (every slot's tokens, alone
   and together, equal to a one-slot engine's).
