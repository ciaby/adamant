# Changelog

[简体中文](../zh/changelog/index.md)

Releases, newest first. Entries up to 0.7.2 are Basalt's; Adamant starts its own history from the Ada port. Versions are 0.x: a minor release adds a model or another large change; a patch release brings fixes and smaller features, and can rename or remove a flag (a removed or renamed flag breaks a config, as Basalt keeps no shims, so each entry's Upgrading section lists them). Each release is an annotated tag `vX.Y.Z` with a GitHub Release carrying its entry; there are no prebuilt binaries, build from source ([building](../building.md)) or pack a built tree ([platforms](../platforms.md#release-archives)).

| Release | Date | Summary |
| --- | --- | --- |
| [0.7.3](0.7.3.md) | TODO | Conversations parked in RAM hold their memory against the OS (`--conversation-cache-mib`, page-locked while parked), so a conversation switch stops costing a major-fault storm. |
| [0.7.2](0.7.2.md) | 2026-12-08 | The 8-bit Qwen4-35B-A3B pack (MXFP8 experts, Q8_0 projections; KLD 0.0390 against 0.0711 for the NVFP4 pack); Qwen4-35B-A3B decodes up to 30% faster at long context (800K 237 to 329 tok/s on a card that lends expert slots to it); a lone request with experts in RAM decodes faster (#1248); conversations go to disk without stopping the other slots; a layer split gets an elastic KV; more K/V formats batch; DeepSeek-V4.1-Flash STQ packs, the DMTP drafter, Windows on Arm64; breaking: `--max-running` defaults to 1 on every model. |
| [0.7.1](0.7.1.md) | 2026-12-06 | Fixes for 0.7.0: long prompts no longer lose their tail on the first Qwen4-35B-A3B pack, Inkling 2 Mini no longer answers "!!!!" with experts in RAM, a 64-request burst no longer ends the engine, memory at start as in 0.6.2; Qwen4-35B-A3B decodes one request faster than before 0.7.0, serves 64 requests faster with the same tokens alone and batched, and its published pack has a better n-gram table. |
| [0.7.0](0.7.0.md) | 2026-12-05 | Qwen4-35B-A3B joins with a calibrated NVFP4 pack; continuous batching on the shared engine for six more models; `basalt serve` answers in a fraction of a second; `--batch`, `--slots` and `parallel` are gone; a UBTree drafter for the 27B; EXL3 experts on Flash-Next. |
| [0.6.2](0.6.2.md) | 2026-12-02 | One fix: DeepSeek-V4.1-Flash no longer answers text that was never sent (Engram staging race, #1134). |
| [0.6.1](0.6.1.md) | 2026-12-01 | Qwen3.6-35B-A3B and GLM-5.3-Flash join; `--gpu-mode split` with a 2-stage pipeline for DeepSeek, ERNIE and Hy4-flash; three or more cards on the 27B; raw text completions and the KoboldCpp API. |
| [0.6.0](0.6.0.md) | 2026-11-28 | Gemma 4 and ERNIE-5.5-Flash join; Inkling 2 Mini serves 64 requests at once; the quality suite (`basalt-bench --quality`); Arm64 and the DGX Spark; `-DBASALT_MODELS` is required. |
| [0.5.7](0.5.7.md) | 2026-11-23 | Three settings replace the multi-GPU pricing (`gpu`, `gpu-mode`, `gpu-share`); `gpu: auto` is gone; one shared multi-GPU layer for every model. |
| [0.5.6](0.5.6.md) | 2026-11-23 | Inkling 2 Mini runs on small cards and two-card splits and reads prompts 21-25% faster; parallel slots decode together on every model; the Hy4-flash Engram epsilon fix. |
| [0.5.5](0.5.5.md) | 2026-11-21 | Inkling 2 Mini joins: a looped mixture of experts on one card, with a DSpark drafter. |
| [0.5.0](0.5.0.md) | 2026-11-19 | Hy4-flash joins: a million-token mixture of experts with Engram tables and MLA attention; per-layer peer copies; bounded lend. |
| [0.4.1](0.4.1.md) | 2026-11-16 | The 27B gets a second card (prompt line, layer split) and a context past 262,144; `--kv-resident`; the Flash-Next RAM plan leaves 2 GiB. |
| [0.4.0](0.4.0.md) | 2026-11-14 | Qwen3.8-27B joins: the first dense model, NVFP4 on FP4 tensor cores, exact speculative sampling; the shared dense stack. |
| [0.3.3](0.3.3.md) | 2026-11-12 | `POST /v1/answer_now`, logprobs, document and video input, session affinity; faster Flash-Next long-prompt reads; DeepSeek decode changes. |
| [0.3.2](0.3.2.md) | 2026-11-08 | A faster clean build, `tools/package_release.py` for Linux and Windows x64 archives, an install that finds its files beside `bin/`, a RAM tier that keeps the file cache its floor, Q6_K short-row and AVX-512 exact-row kernels. |
| [0.3.1](0.3.1.md) | 2026-11-08 | Experts on the SSD are said in the log, the console and the stats page; drafting in every slot; a shared peer-card prompt path; faster decode kernels; new packs; one RAM reserve and guard for every model (`--ram-reserve-mib`); default context 8,192. |
| [0.3.0](0.3.0.md) | 2026-11-05 | A model adapter registry, a router that swaps between configured entries, and the config file's v2 shape. |
| [0.2.1](0.2.1.md) | 2026-11-03 | Image sources follow where a request comes from, quality measured against a BF16 reference, an NVFP4 pack with Q8_0 dense projections. |
| [0.2.0](0.2.0.md) | 2026-11-01 | `.basalt` format version 2, about 13% faster cold decode, opt-in lossy routing flags, a thinking-loop safeguard. |
| [0.1.0](0.1.0.md) | 2026-10-29 | First tagged release: the engine as it stands, and the changes since 2026-10-15. |
