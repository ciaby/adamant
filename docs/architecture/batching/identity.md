# Identity, cost and tests

[简体中文](../../zh/architecture/batching/identity.md)

What batching costs and what it guarantees on the [batched decoding](index.md) pages: the MoE caveat, the lossless
identity, and the tests that hold it.

## The MoE caveat

Rows from different conversations route independently. With k of E experts a row, R independent rows touch about
`E (1 - (1 - k / E)^R)` distinct experts a layer: for Inkling (8 of 128) 8 at one row, 15.5 at 2, 29 at 4, 51 at 8. Draft rows of
one conversation overlap more than rows of different conversations, so 4 slots x 1 row reads more experts than 1 slot x 4
rows.

- **Experts on the card:** a window's cost is mostly fixed (launches, dense weights, attention); the union grows the expert
  reads only. Inkling's decode is far from the card's bandwidth at one row, so a batch is close to free.
- **Experts in RAM (Hy4, DeepSeek):** a RAM expert costs a bus copy or a CPU product per distinct expert touched, and the CPU
  cost grows with its rows. The union grows those directly, so a batch costs close to linear in its slots where most routed
  pairs land in RAM. Such a model still batches every round, through the same path: a batch's wider union
  raises the CPU lookups and tier drops, so it can run slower than its windows in turn did (see
  [DeepSeek-V4.1-Flash](retrofits.md#deepseek-v41-flash)).

## Lossless identity

- **Row invariance** is the contract every kernel in a window keeps: a row's bits do not depend on how many rows share its
  call, where it sits among them, or which conversations the others belong to. Products take a fixed reduction order per row
  whatever the column count; experts compute per (row, expert) entry; attention splits a row's keys by its own key count,
  never by the launch's bound; convolutions read only their own segment.
- **Scope:** batch identity holds when every routed expert of a token is computed on one side: all on the GPU (Qwen4-35B-A3B
  resident, any fully resident pack) or all on the CPU. A routed expert's bits depend on the kernel that computes it, and the
  GPU's and the CPU's differ in activation rounding and summation order. With experts split between VRAM and RAM (an expert
  cache, the CPU pool, the PCIe share of a wide window) a token's bits can depend on where its experts ran, which follows the
  cache's contents and history: outputs can then differ in the last bits between two runs and between a request alone and
  the same request batched. The kernels' row invariance above still holds on each side.
- **A request alone in its slot** runs the solo path: one busy slot is a group of one, which runs `decode_window`, the same
  code as one slot. Its tokens are bitwise those of one slot.
- **Concurrent requests** each give the tokens they give alone, greedy: their rows' logits are bitwise the same, and verify
  keeps exactly the greedy tokens, whatever drafts a smaller row share left in the window.
- **Sampling:** each session draws with its own sampler, counter and history, so a seeded request draws the same alone or
  beside others.
- **No new defaults:** KV formats (fp8, 4-bit) stay opt-in; batching changes no flag's default.

## Tests and bench

- **Kernel parity:** each segment-aware kernel against the same segments run one call each, bitwise
  (`<model>_kernels_parity`).
- **Batch check** (`--diag-batch-check`, `model/batch_check.hpp`): through the session interface only, windows of 1 to 3
  rows of each session alone from a fresh start (the prompt read again from position 0, twice: a session that does not repeat
  itself alone is reported, since its bits depend on its history), then the same windows with every session started fresh and
  batched in order, in reverse order and in pairs; every row's pick and each window's logits bitwise the alone run's. A
  window is compared only with one that followed the same windows: a session's state moves with each window it runs, so a
  solo window and a batch window run one after the other on the same state are not comparable.
  The control pass reruns the company pass from a fresh start and must match it bitwise: it shows a late commit.
- **CLI identity:** greedy tokens of the branch against main, plain and drafted (`--spec 1` and default), short and 16K
  prompts: one slot is unchanged.
- **Serve identity** (`tools/batch_identity.py`): each prompt first in a one-slot engine, then in an engine
  of N slots (`--max-running N`) alone in slot 0 and all together, one per slot; every slot's tokens must equal the one-slot run's, greedy,
  at 2, 4 and 8 slots; `--prompt-tokens N` cuts the prompts short, so they take the windowed read.
- **Throughput:** the same tool's aggregate tokens per second (every slot's tokens over the wall time from the first slot's
  start to the last one's end) at 1, 2, 4 and 8 slots, drafting on and with `--spec 1`, main against the branch, the bench
  fixtures (conv, struct, prose). Label every result with its cards and power limits. Main's numbers are the in-turn
  windows. Results live on the benchmark pages, not here.
- **CTest:** `model_layering` and the CPU tests without a GPU.
