# 批处理解码

[English](../../architecture/batching.md)

多个会话如何共享一次过权重的趟，面向引擎贡献者。遵循本页的模型从共享引擎得到批处理的槽位；其余的是模型的状态和它有状态的
kernel。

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
地址）按组合固定：session 与它们的行数。模型每个组合捕获一个 graph，并保留最近使用的几个。

### 槽位 x 草稿行的调度

共享引擎调度；模型只声明它的上限和最多的槽位（`ModelAdapter::max_slots`，一个窗口的段）：要更多槽位的启动（`--max-running`）
被拒绝，并点名模型与上限。每一轮，每个繁忙槽位为它的下一个窗口起草。槽位不多于行时，一趟服务每个槽位（`batch_confident_shares`，
仿 ingine-batch）：每个槽位校验它领先的草稿，只要它们校准后概率的联合保持在槽位繁忙份额的一半以上，至少 2 至多 4；超过上限后，
每个槽位前 2 个之外最不可能的草稿最先被去掉。单独的槽位取策略的窗口（`batch_shares`）。自定窗口长度的 drafter（`own_window`：
它链条里的一个停止规则）不给出可供权衡的概率：每个窗口取它单独会取的行，放不下时按 max-min 公平分享（`batch_fair_shares`：
需求最小的窗口被完整服务，其余的分割剩下的），策略只把一个 lookup 提案与它的草稿权衡。槽位多于行时，每个可取上限，窗口按首次
适配打包进至多 `cap` 行的趟（`batch_groups`）。单独的窗口作为 `decode_window` 运行，即单独路径。引擎为单独窗口保留一个草稿
策略，为批处理窗口保留另一个，它们的轮代价不同。运行时可以让一个槽位缺席一轮（`slot_ready`，Flash-Next 在与提示词读取并行时
的弹性 KV）；它保持它的位置。

提示词最后一个 token 之前的一小段文本（`Request::kWindowReadMax`，`prompt_fold_window` 大于 1 的模型）作为强制行数的 decode
窗口读取：一次批接纳把它留给它的槽位（`BSlot::pend`），该槽位的窗口在其他槽位的轮次旁边运行（许多提示词共享一次过权重的趟），
并在最后一个之后取轮 checkpoint；单独的请求自己读取同样的窗口（`read_windows`），所以它的 cell 与回复相同。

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
| 一致性检查：单独窗口对同样的窗口批处理，逐位 | `model/batch_check.hpp`、`--diag-batch-check` |
| 对照单槽位的跨槽位数 serve 一致性与吞吐量 | `tools/batch_identity.py` |

### 每槽位状态与共享暂存

一个 session 只持有它的会话：缓存、环形缓冲、循环状态、drafter 的上下文、它的 sampler 和它最后的 logits。一次前向调用需要
并在结束时丢掉的一切（行缓冲、激活、专家暂存、attention 与乘积工作区、提示词路径的 chunk 缓冲、drafter 的 tap）是模型的
共享暂存，为每个 session 分配一次。这是安全的，因为引擎一次运行一个调用：每个 session 调用在返回前同步它的 stream，驱动在
批于 leader 的 stream 上运行之前同步每个 session 的 stream。模型把它的内存定为每 session 状态乘以槽位数，再加一份共享暂存，
所以更多槽位只花它们的缓存。

### KV 池

每个槽位都达到整个 `--max-context`；没有按槽位的份额。模型可以从每卡一个池支撑它各 session 的按位置 cell（`core::KvPool`）：
每个缓存保留整个上下文的地址范围（`core::ElasticArray`，每步一个分配粒度），并随会话增长映射它，所以地址、kernel 和捕获的
graph 都是一个连续缓存的，一行的位不改变。模型在启动时，从它的权重、session 自己的缓冲（环形缓冲、小状态）、共享暂存与
剩余量都让出之后剩下的量确定池的大小：至少一个 session 占整个上下文，或每个 session 占它的第一个粒度，取两者中更多的，
只有在这之下才让专家溢出。session 钩子是 `ModelSession::kv_back`（池不够时拒绝，什么都不变）、`kv_trim` 和 `kv_pool_line`；
没有池的模型保留默认值，并把每个 session 定为整个上下文。

session 运行时（`session_engine.cpp`）在请求读取前支撑它的提示词和第一个窗口（`admit_room`），并在每一轮前支撑每个活跃槽位
的下一个窗口（`next_batch_window`）。池短时，空闲会话先被停放——最久空闲的先停——进入 RAM 层（`ConversationCache::put_slot`）
或只放磁盘，否则被丢弃；然后一次批接纳应答 `BWAIT <slot>`，服务器在下一个 `BDONE` 后再问，一个槽位等待时没有接纳运行，
无法增长的槽位缺席（`slot_ready`）。当每个运行中的槽位都在等待时，最新的以 finish `room` 结束并保留它的会话，下一轮把它
停放。已缓存的 KV 也给专家让路：在 session 支撑 cell 之前，当 `kv_room_wanted` 说把空间让给缓存的专家（专家副本、专家层
的槽位）想要它时，或者增长会把一些送回去时，空闲会话以同样方式停放，`kv_room_take` 把专家放回卡上；一个请求的启动也把超出
它提示词和第一个窗口的 cell 给池。支撑之间什么都不停放：一个 idle 会话留在 VRAM 里，直到一次支撑要它的空间，就像 vLLM 的
缓存块只在新块需要时才让出。

用 `--kv-pool off`（服务器的 `--no-kv-pool`）时，模型把池定为每个 session 整个上下文，每个 session 启动时支撑全部并且从不
裁剪它：专用的、按槽位固定的 KV，与没有池的模型相同的 cell 和位，且 `kv_back` 从不拒绝。它接受 `--max-running` 2 或更多
（引擎在单槽位时拒绝它，其池已随会话增长，并把卡的其余部分借给专家副本）。

### 给模型加上批处理

1. 拆分 session 的分配：每槽位状态在 session 里，前向暂存在一个 session 共享的对象里。
2. 让每个有状态的 kernel 在每个段的状态旁接收一个 `kernels::WindowSegs`：对该段缓存的 attention、在该段第一行停下的卷积、
   从该段自己状态出发的递推。每个都用 kernel 一致性测试证明：一次调用里的多个会话与该会话单独运行逐位相等。
3. 从 `model::BatchSession` 派生 session 并写它的钩子：`batch_rows`（最宽的行不变窗口）、`batch_name`、`batch_context`、
   `batch_shared`、`batch_stream`、`batch_reserve`（位置的余量）、`batch_stage`（行的 token 与位置到卡上，启动边界进 graph
   key）、`batch_forward`（段上的层与 head；窗口失败时带错误返回 false）、`batch_take`（一个段的 logits 行进它的 session、
   它的历史）和 `batch_draw`（它的抽取，排队）。前向只是启动的模型由驱动捕获，每组合一个 graph。主机在启动之间引导前向的
   模型（Hy4 把它的专家放在每层 graph 之间）从 `batch_captured` 返回 false：驱动每个窗口直接运行它的前向，模型重放它自己的、
   用于那些区间的 graph。批处理路径尚未覆盖其状态的 session 从 `batch_ready` 返回 false，批的窗口逐个运行。`batch_end`
   （可选）在每次退出时于 `batch_stage` 之后运行一次，带每次抽取后 stream 同步的状态（更早的退出没有）；false 扣住窗口的结果。
4. 运行检查：`basalt --model FILE --max-running 4 --tokens-file PROMPT --diag-batch-check`（每个组合的每一行与它的单独窗口
   逐位），然后 `tools/batch_identity.py ENGINE --model FILE --slots 1,2,4,8`（每个槽位的 token，单独与一起，等于单槽位
   引擎的）。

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
- **Gemma 4**（`src/models/gemma4`）在驱动上。稠密 pack 的窗口至多 64 行（`kBatchRows`），带专家的 pack 16 行（`kRows`）；
  attention 以 16 行为一组运行一个窗口的行（它的拆分暂存），每组带它行的段（`KvSegs`）。
- **Qwen3.8-Flash-Next**（`src/models/qwen4exp`）保留它自己的 serving 运行时（提示词切分、弹性 KV arena、对等专家层、会话
  缓存）；它的槽位经共享轮与驱动批处理（见适配改造）。

## 适配改造

每个模型如何坐在驱动上：它的状态、读取它的 kernel、它的上限和它的各 session 共享什么。

### Inkling 2 Mini

- **状态：**每次 visit（48 次层应用，循环的核心三次）一个 `VisitCache`：K/V（滑层上是窗口环形缓冲，全注意力层上每位置一个
  cell）和四个卷积环形缓冲（key 与 value 输入、attention 输出、专家的和），全部按位置索引。块 attention 的 mix、循环控制器
  和消息住在一次前向之内：没有状态。DSpark drafter 的上下文按 session。
- **读取状态的 kernel：**attention 的准备（key 与 value 卷积、缓存与环形缓冲写入）、attention 本身、`post_attn`（attention
  输出的卷积）、`moe_finish`（专家的和的卷积），以及 `mix_norm` 对更旧 cell 的 L2 预读。每个接收一个段表（它参数里的
  `Segments`：每段它的第一行和它的缓存）；没有段表（n = 0）时该调用是一个会话的。
- **融合的小窗口 attention**（1 到 3 行，一个 cluster kernel）仍只用于单独运行；批处理取准备、拆分与合并 kernel，它们给出
  相同的位。
- **上限：**128 行（`kBatchRows`）与 64 槽位，一个窗口持有的段（`kWindowSegsMax`）。
- **在驱动上：**`batch_stage` 暂存每一行的 token 与位置，`batch_forward` 用每个段的缓存运行各 visit，然后 head 对每一行写入
  共享的批 logits，并从它在共享 tap 的行提交每个 session 的 drafter 上下文；`batch_take` 把一个段的 head 行复制进它 session
  的 logits；`batch_draw` 用 session 自己的 sampler 采样进它 pinned 的挑选。专家在 CPU 上时，`batch_stage` 取 CPU 专家的
  接纳，`batch_end` 在驱动同步时放弃它，扣住被 CPU 专家中止打断的窗口。
- **共享：**前向的行缓冲与专家暂存、提示词路径（它的 chunk 缓冲）和 drafter 的 tap。

### Hy4-flash

- **状态：**每个稀疏层的 MLA latent 行与 indexer 的池化键（每 4 个位置一个）、滑窗环形缓冲、indexer 对最后位置的行、Engram
  历史（会话自己的 token）、DFly2 drafter 的 tap、sampler 与 logits。超连接无状态。
- **kernel：**它们已经按行接收一个位置（`mla_query`、`mla_attend` 的行跨度）；只有缓存的基址按会话。批处理把每个段的缓存
  写入、attention 与 indexer（环形缓冲行、池化键、选择）作为它自己的行在它自己状态上的一次启动运行；其他每次启动取每一行。
  Engram 的查找在主机上读取每行自己的历史。
- **在驱动上：**`batch_captured` 为 false：主机等待 router 的 id，并把每层的专家放在该层三个 graph 之间。graph 不持有
  session 状态（按段的启动在它们之间运行），所以它们是卡的，按行桶键控。持有图片旋转表的 session 的 `batch_ready` 为 false。
- **上限：**64 行；比 session 自己的（8）更宽的窗口向专家层一次性索取它所有的行。层冻结时，每一行的挑选与 logits 等于它
  单独窗口的。
- **检查：**两者都在层冻结且大小钉住时（`--diag-tier-frozen --expert-cache N`）：每个运行中的槽位花 VRAM，所以未钉住的层在
  更多槽位时持有更少的专家；冻结的层从不把它的槽位给增长的缓存（卡无法支撑的槽位等待空间）。serve 检查在一张卡上运行：
  有第二张卡时，一个提示词的专家按实测速率在卡之间拆分，所以两次引擎启动可能不同（逐个时也一样）；两张卡上一起也等于单独。
- **专家：**一个为每个 session 共享的层。多数 decode 时间花在总线与 RAM 里的专家上，所以下面的 MoE 注意事项决定更多行是否
  划算。

### DeepSeek-V4.1-Flash

- **状态：**窗口环形缓冲、kv-source 层的压缩 KV 行与索引键，以及压缩器的部分组状态（`st_kv`、`st_sc`）：依赖顺序，所以一个
  段的行按顺序更新它自己的状态，像一个递推。Engram 同 Hy4。
- **kernel：**压缩器与 indexer 像 GDN 一样接收段（`dec_gdn_rec_seg`：每个段从它自己的状态）；窗口与压缩 attention 接收按段
  的缓存。
- **在驱动上：**session 派生 `BatchSession`，`batch_rows` 8（decode 窗口的 `kMaxT`），`batch_captured` false（主机逐层放置
  专家，所以前向每个窗口直接运行）。每段：经该 session 自己 op 的 attention（缓存、环形缓冲、压缩器状态：与它那么多行的
  单独窗口相同的调用）、Engram 读取与投影、DSpark 特征行。每一行：mix、norm、router、共享与路由专家以及 head。`draft_batch`
  逐个运行每个 session 的 DSpark 块（一个共享 drafter），并为 `draft_end` 保留它的草稿。
- **专家：**多数机器上主要在 RAM 和文件里。多数专家在 RAM 时，批处理比逐个运行窗口更慢（下面的 MoE 注意事项）：一个批的行
  触及更广的 RAM 专家并集，且 8 行上限裁剪每个槽位的草稿。这是硬件的局限，为一条批处理路径而接受。单槽位运行它的单独窗口，
  同样的代码，所以不变。

### Qwen3.8-Flash-Next

- **状态：**每个槽位一个像单独 session 那样划出的 session 状态（单卡上槽位 0 就是单独 session）：GDN 递推与卷积历史、QSA 层
  的 INT8 K/V（弹性：按需从专家缓存尾部支撑出的 cell）与 indexer 的尾部和池化行，以及 PLE 历史。drafter 的 K/V 是 drafter
  对该槽位的存储。
- **kernel：**校验器的批处理窗口（`Verifier::run_slot_segs`）在多个槽位它们自己的状态上运行段，每行数一个 graph；一个段的行
  是它槽位的窗口。
- **在驱动上：**一个槽位是一个 `QfnSlotSession`（`serve/slot_session.cpp`），`batch_captured` false（主机服务每层的 CPU
  专家）。`batch_forward` 在校验器上运行窗口，校验器用它槽位的采样抽取每一行，`batch_draw` 交回挑选。一个窗口保留的行在
  `decode_kept` 提交，草稿跟随时在草稿旁。`draft_batch` 运行每个继续的槽位的草稿链，由它自己的长度规则停止（`own_window`，
  所以窗口取 max-min 公平份额）；当窗口的行数与槽位数一样多时，最可能用草稿的槽位制作草稿，其余的只推进它们的草稿 K/V。
  轮与轮之间，运行时支撑每个槽位的下一批 cell（cell 在等待旁边提示词读取的槽位缺席本轮，`slot_ready`）并步进自适应层。
  运行时自己的 serving（提示词切分、对等层、会话缓存、单独循环）仍是它自己的。
- **上限：**8 行，校验器的窗口（`kVerifyMaxT`）。`--max-running 1` 配 `--kv int8` 是一个槽位（批一致性工具的参考）。
- **检查：**`--diag-batch-check` 在 serving 引擎里运行，槽位在那里存在；一个槽位经它自己的窗口读取检查的提示词。
- **行不变性：**一个窗口的 CPU 专家按窗口的行数取 kernel，所以它的专家在 RAM 时，一行的位可能取决于其他行。单独窗口对同样
  的窗口批处理逐位一致（批检查）；在其他槽位旁解码的槽位可能只有它的 token 分叉。
- **门槛：**没有任何槽位数慢于 Flash-Next 自己的轮，用 int8 KV、钉住的专家缓存和自适应层测量，在 bench fixture 上逐个
  （A/B 顺序交替）。结果在基准页上。

## MoE 注意事项

来自不同会话的行独立路由。每行 E 个专家中的 k 个时，R 个独立的行每层触及约 `E (1 - (1 - k / E)^R)` 个不同的专家：Inkling
（128 中的 8）一行 8 个、2 行 15.5、4 行 29、8 行 51。一个会话的草稿行比不同会话的行重叠更多，所以 4 槽位 x 1 行读的专家
多于 1 槽位 x 4 行。

- **在卡上的专家：**一个窗口的代价大多固定（启动、稠密权重、attention）；并集只增长专家读取。Inkling 的 decode 在一行时
  离卡的带宽很远，所以一个批接近免费。
- **RAM 里的专家（Hy4、DeepSeek）：**每触及一个不同的 RAM 专家花一次总线复制或一次 CPU 乘积，且 CPU 代价随它的行增长。
  并集直接增长这些，所以在多数路由对落在 RAM 时，一个批的代价接近随它的槽位线性。这样的模型仍在每一轮批处理，经同一条
  路径：一个批更广的并集提高 CPU 查找与层丢弃，所以它可能比逐个运行窗口时更慢（见 DeepSeek-V4.1-Flash）。

## 无损一致性

- **行不变性**是每个窗口里的 kernel 遵守的契约：一行的位不取决于多少行分享它的调用、它坐在它们中间的哪里，或者其他行属于
  哪些会话。乘积无论列数都按行取固定的归约顺序；专家按（行，专家）条目计算；attention 按一行自己的 key 数拆分它的 key，
  绝不按启动的界；卷积只读它们自己的段。
- **独自在它槽位里的请求**运行单独路径：一个繁忙槽位是一个只有一个的组，它运行 `decode_window`，与单槽位相同的代码。它的
  token 逐位等于单槽位的。
- **并发请求**各自给出它们单独时给出的 token，贪心：它们的行的 logits 逐位相同，校验恰好保留贪心 token，无论更小的行份额
  在窗口里留下了什么草稿。
- **采样：**每个 session 用它们自己的 sampler、计数器与历史抽取，所以带 seed 的请求单独或在与他人一起时抽出相同的。
- **没有新的默认值：**KV 格式（fp8、4-bit）仍是自愿开启；批处理不改变任何标志的默认值。

## 测试与 bench

- **kernel 一致性：**每个感知段的 kernel 对同样的段各运行一次调用，逐位（`<model>_kernels_parity`）。
- **批检查**（`--diag-batch-check`、`model/batch_check.hpp`）：只经 session 接口，多个 session 的 1 到 3 行窗口先单独运行，
  然后按顺序、逆序和成对批处理；每一行的挑选与每个窗口最后的 logits 逐位等于单独窗口的。
- **CLI 一致性：**分支对 main 的贪心 token，普通与带草稿（`--spec 1` 与默认），短与 16K 提示词：单槽位不变。
- **serve 一致性**（`tools/batch_identity.py`）：每个提示词先在单槽位引擎，然后在 N 槽位引擎（`--max-running N`）里，槽位 0
  单独与全部一起、每槽位一个；每个槽位的 token 必须等于单槽位运行的，贪心，在 2、4 和 8 槽位；`--prompt-tokens N` 把提示词
  截短，所以它们走窗口读取。
- **吞吐量：**同一工具的聚合每秒 token（每个槽位的 token 除以从第一个槽位开始到最后一个结束的墙钟时间），在 1、2、4 和
  8 槽位，drafting 开与 `--spec 1`，main 对分支，bench fixture（conv、struct、prose）。每个结果都标注它的卡与功耗限制。
  main 的数字是逐个运行的窗口。结果在基准页上，不在这里。
- **CTest：**`model_layering` 与不用 GPU 的 CPU 测试。