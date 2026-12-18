# 批处理解码

[English](../../../architecture/batching/index.md)

多个会话如何共享一次过权重的趟，面向引擎贡献者。遵循本页的模型从共享引擎得到批处理的槽位；其余的是模型的状态和它有状态的
kernel。

这个主题的其余页面：[KV 池](kv-pool.md)、[给模型加上批处理](adding.md)、[适配改造](retrofits.md)与
[一致性、代价与测试](identity.md)。

## 思路

每个模型都已经为投机校验运行 2 到 8 行的窗口：anchor 与它的草稿在一趟里过权重。乘积、专家、head、norm 和 mix 与行无关：一行的
结果不取决于它这次调用的其他行。一个批就是同样的窗口，行来自多个会话。只有行从它自己的会话读什么不同：

- attention 在它自己的位置读取它会话的 K/V；
- 按会话的状态（循环状态、短卷积的环形缓冲、窗口环形缓冲、压缩器状态）按会话读取和写入；
- 每个会话接受或拒绝它自己的草稿，并保留它自己的记账。

## 接口

接口是 `include/basalt/model/adapter.hpp`；共享的 serve 轮（`src/program/serve/batch_round.cpp`）驱动它，无论来自共享引擎
（`session_engine.cpp`）还是模型自己的 serving 运行时。每个模型都经它批处理：一条批处理路径，没有模型特有的批处理模式。

- **session 就是槽位。**模型每个槽位做一个 `ModelSession`（`LoadRequest::sessions`）。一个 session 拥有它会话的状态：缓存、
  环形缓冲、循环状态、drafter 的上下文、它的 sampler 和它最后的 logits。
- **`int batch_rows()`** 是一次批处理趟总共持有的行数，不批处理的模型为 0；**`round_rows(slots)`** 是这么多槽位的一轮在草稿
  之间分享行（默认 `batch_rows()`）：每槽位一行时没有槽位起草，且一行分段的循环状态就地写入（没有状态提交）。
- **`decode_batch(sessions, reqs, n)`** 把不同 session `sessions[i]` 的窗口 `reqs[i]` 作为一趟运行。每个 session 的结束与它
  自己的 `decode_window(reqs[i])` 之后完全一样：它的挑选、它最后的 logits、它 drafter 的上下文。
- **`decode_kept(sessions, kept, n)`**，在接受之后、任何草稿之前：每个窗口保留的行。立即结清一个窗口状态的模型（把被拒绝的
  行回滚的校验器）在这里提交；默认由下一个窗口的位置说明。
- **`draft_batch(peers, anchors, pos, n, count)`** 在 drafter 可以的地方，在一趟里开始多个 session 的草稿（默认逐个运行）。

### 带行标签的窗口

一个批处理窗口是段的列表。段 i 是一个 session 的窗口：行 `row0[i] .. row0[i + 1] - 1`，用那个 session 和位置 `pos0[i]`、
`pos0[i] + 1`、……标记。带草稿的窗口是几行的一个段；普通 decode 的批是每段一行的段。一个段的行总是位于一个会话的连续位置，
这正是短卷积和递推需要的：一行的卷积读取它自己段中它前面的行，然后它会话的环形缓冲。任意的按行标签买不到什么（一个会话的行
总是连续的一段），却让每个卷积付出一次搜索。

位置与 token 按行暂存到卡上，所以捕获的 graph 可以在任何位置重放。段表（哪些行属于哪个 session，以及每个 session 的缓存
地址）按组合固定：session 与它们的行数。模型每个组合捕获一个 graph，并保留最近使用的几个：开始时每槽位 16 个，至多 128
（`BatchShared::graph_cap`），这就是为 graph 计费的开始所预留的量。

### 槽位 x 草稿行的调度

共享引擎调度；模型只声明它的上限和最多的槽位（`ModelAdapter::max_slots`，一个窗口的段）：要更多槽位的启动（`--max-running`）
被拒绝，并点名模型与上限。开始的窗口持有 `model::batch_window_rows(slots, 一个槽位的窗口, cap)` 行，cap 只在足以填满它的
槽位数处生效，所以窗口行占的缓冲是为开始运行的槽位付的。每一轮，每个繁忙槽位为它的下一个窗口起草。槽位不多于行时，一趟服务
每个槽位（`batch_confident_shares`，仿 ingine-batch）：每个槽位校验它领先的草稿，只要它们校准后概率的联合保持在槽位繁忙
份额的一半以上，至少 2 至多 4；超过上限后，每个槽位前 2 个之外最不可能的草稿最先被去掉。单独的槽位取策略的窗口
（`batch_shares`）。自定窗口长度的 drafter（`own_window`：它链条里的一个停止规则）不给出可供权衡的概率：每个窗口取它单独
会取的行，放不下时按 max-min 公平分享（`batch_fair_shares`：需求最小的窗口被完整服务，其余的分割剩下的），策略只把一个
lookup 提案与它的草稿权衡。槽位多于行时，每个可取上限，窗口按首次适配打包进至多 `cap` 行的趟（`batch_groups`）。单独的窗口
作为 `decode_window` 运行，即单独路径。引擎为单独窗口保留一个草稿策略，为批处理窗口保留另一个，它们的轮代价不同。运行时
可以让一个槽位缺席一轮（`slot_ready`，Flash-Next 在与提示词读取并行时的弹性 KV）；它保持它的位置。

提示词最后一个 token 之前的一小段文本（`Request::kWindowReadMax`，`prompt_fold_window` 大于 1 的模型）作为强制行数的 decode
窗口读取。一次批接纳把它留给它的槽位（`BSlot::pend`），许多提示词共享一次过权重的趟。单独的请求自己读取同样的窗口
（`read_windows`）。当另一个槽位正在运行，或另一个接纳在等一个单独的槽位时，一个新的小段文本提示词可以共享它读取的两部分：
它的第一站必须是 `prompt_fold_turn_limit` 内的轮 checkpoint。窗口恰好在那个 checkpoint 结束，槽位在读取回复头之前保存它。
含有这些前缀窗口的组按模型为单个槽位偏好的宽度（`round_rows(1)`）分割，让强制行保持同一个专家计划。全部专家常驻时，
完整的批仍然放得下。

## 共享代码与模型提供什么

共享代码绝不点名模型（`tools/check_model_layering.sh`）。

| 部分 | 位置 |
| --- | --- |
| session 接口：`batch_rows`、`decode_batch`、`decode_kept`、`draft_batch`、`own_window` | `model/adapter.hpp` |
| 轮、按草稿概率的行份额、组、每槽位的接受与输出，为每个运行时 | `src/program/serve/batch_round.cpp`、`batch_plan.hpp` |
| 槽位接纳与槽位的会话 | `src/program/serve/request_finish.cpp`、`request_restore.cpp` |
| 驱动：任何模型的 `decode_batch`（检查、段、head 行、每组合一个 graph、stream 顺序、一次同步、挑选） | `model/batch_driver.hpp`（`BatchSession`） |
| 批处理窗口的段（行、按行的位置与 token）和按组合键控的 graph 缓存 | `model/batch_window.hpp` |
| 段表的设备形式与一行的段查找，为任何模型的 kernel | `kernels/window_segs.hpp` |
| 感知段的共享 kernel：attention（`gqa_decode_attn_segs`）、GDN 递推（`dec_gdn_rec_seg`） | `kernels/gqa_attn.hpp`、`kernels/gdn_window.hpp` |
| 一致性检查：每个 session 的窗口单独从全新开始运行，对同样的窗口在一起运行，逐位 | `model/batch_check.hpp`、`--diag-batch-check` |
| 对照单槽位的跨槽位数 serve 一致性与吞吐量 | `tools/batch_identity.py` |

### 每槽位状态与共享暂存

一个 session 只持有它的会话：缓存、环形缓冲、循环状态、drafter 的上下文、它的 sampler 和它最后的 logits。一次前向调用需要
并在结束时丢掉的一切（行缓冲、激活、专家暂存、attention 与乘积工作区、提示词路径的 chunk 缓冲、drafter 的 tap）是模型的
共享暂存，为每个 session 分配一次。这是安全的，因为引擎一次运行一个调用：每个 session 调用在返回前同步它的 stream，驱动在
批于 leader 的 stream 上运行之前同步每个 session 的 stream。模型把它的内存定为每 session 状态乘以槽位数，再加一份共享暂存，
所以更多槽位只花它们的缓存。

## 驱动上的模型

每个模型都经共享驱动和共享轮批处理：没有单独的批处理路径。

- **Qwen3.8-27B 与 Qwen3.6-35B-A3B**（稠密栈，`src/dense`）在驱动上。一个窗口至多 128 行（`kBatch`，窗口 gemm 的两个
  64 行组）；decode 窗口的路由专家无论多少行都在 tensor core 上运行（W4A16、FP32 链、`moe_tile.cu`）；它的 kernel 读取
  驻留设备的段表（GDN 的 `BatchTable` 经 `dec_gdn_rec_seg_split`，attention 的 `AttnBatchMeta` 与每层 `AttnSegKv` 经
  `attn_qk_prepare_segs_dev` 和 `gqa_decode_attn_segs_dev`），它们在每段的行旁携带该段的缓存与循环状态地址。`batch_reserve`
  结清一个 session（最后一个窗口的 GDN 提交在它的侧 stream 上；驱动在等待任何 session 之前先备好每个 session，所以提交
  并排运行）并准备它的抽取；`batch_stage` 打包行的 token、rope 位置（每个 session 的偏移）、段表和每层 KV 地址
  （`stage_batch`）；`batch_forward` 是层遍历，与对每一行写入 `WindowScratch` 的 head（`batch_body`，仅按启动形状键控，经
  `batch_key_per_seg` 和 `batch_key_sessions` false）；`batch_take` 把每个段的 logits、MTP hidden 和块 drafter 行复制进它的
  session 并更新记账；`batch_draw` 运行它的 sampler。窗口暂存是模型的，为每个 session 共享。层拆分自己运行它两张卡的 graph
  （`batch_captured` false：`forward_batch` 把每张卡按形状键控的 graph 留在它模型的 `BatchShared` 里）。块 drafter 的批处理
  趟（`draft_batch`）仍是模型的。
- **Gemma 4**（`src/models/gemma4`）在驱动上。一个窗口持有每槽位 16 行（`kRows`）至多 64（`kBatchRows`）；带专家的 pack
  在没有 KV 池或专家不在卡上时保持 16；attention 以 16 行为一组运行一个窗口的行（它的拆分暂存），每组带它行的段
  （`KvSegs`）。
- **Qwen3.8-Flash-Next**（`src/models/qwen4exp`）保留它自己的 serving 运行时（提示词切分、弹性 KV arena、对等专家层、会话
  缓存）；它的槽位经共享轮与驱动批处理（见[适配改造](retrofits.md)）。

每个模型如何坐在驱动上在[适配改造](retrofits.md)里：它的状态、读取它的 kernel、它的上限和它的各 session 共享什么。
