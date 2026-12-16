# 连续批处理

[English](../../architecture/continuous.md)

模型的请求如何在没有固定槽位的情况下共享显卡，面向引擎贡献者：请求在 KV 池有空间时被接纳，提示词在运行中请求的窗口旁边读取，
池短时抢占最新的请求而不是结束一个。它建立在[批处理解码](batching/index.md)之上：轮、驱动和带行标签的窗口都是那里的。

## 模型有哪些改变

- **槽位是状态槽位。**session 从池支撑它们的 cell 的模型（`ModelSession::kv_back`）拥有的槽位只花它们的循环状态和小缓冲。
  这样的引擎说 `continuous=1` 并在槽位里运行每个请求，单独的请求也一样（它的窗口是单独窗口），所以没有请求在单独 session
  与槽位之间移动。
- **空闲的槽位不花什么。**session 自己的设备缓冲（稠密栈的循环状态、Gemma 4 的窗口环形缓冲与 logits）是池的一块固定区域
  （`core::PooledKv::add_fixed`），随它第一个位置映射、随它最后一个位置交还；它的窗口 graph 跟着它们，并在此期间计入池的
  预算（`PooledKv::set_unmapped`）。只活到一次窗口提交的行（稠密栈的 GDN 行）坐在整个模型的窗口暂存里。
- **一个范围内的 cell。**稠密栈把一个 session 的按位置缓存并排放在一个范围里（`PooledKv::add_cells`）：每个 KV kernel 接收
  cell 步长（`kernels::KvInt8::cs`、`kv_cells.cuh`），范围每够一个粒度的位置映射一个分配粒度，而不是每个缓存一个粒度。
  一个运行中的槽位花它的区域加一个粒度。
- **没有槽位数。**槽位来自它池的模型从 `ModelAdapter::pool_slots` 返回它最多的槽位，不接受槽位数。引擎造至多这么多槽位，
  `--max-running` 封顶（vLLM 的 `max_num_seqs`），单卡多卡一样，同时池仍放得下一整个上下文的会话：单流上下文从不为槽位
  缩小。超出槽位或超出池的请求排队。槽位自己的内存在它第一次持有位置时来自池，绝不在启动时，所以启动的放置（专家层、
  RAM 下限）就是单槽位的放置。在窗口旁边读取的模型的多个槽位在启动时加载每个 kernel（读取线程上的懒加载可能等待一个
  窗口 kernel）；在窗口之间或单独读取的模型说明这一点（`ModelAdapter::reads_beside`）并保留懒加载。
- **按页接纳。**池支撑一个请求的整个提示词和第一个窗口时接纳它（`admit_room`，vLLM 的整提示词检查）；否则它等待（`BWAIT`），
  提示词读取在运行中的槽位旁边找不到空间的请求也一样（被拒绝的 chunk：它的提示词工作区）。服务器的行是先到先服务
  （vLLM 的 FCFS）：一个请求等待空间后只有最旧的再问，没有请求为槽位越过更旧的请求。空闲会话先为它离开 VRAM，去 RAM
  或磁盘。
- **换出抢占。**池无法支撑一个运行中槽位的下一个窗口时，最新的运行中槽位被抢占：它的 cell（`save_cells`）与它的运行状态
  （`running_state`）去 RAM，它的页交还。比池无法支撑的每个运行中会话都长的请求抢占最新的运行中槽位；更短的等待一个
  槽位结束。被抢占的槽位在池支撑它们后最先恢复最旧的（`restore_cells`、状态写回与 `running_restored`），一个等待时没有
  接纳运行。被换出槽位的 token 是它未被抢占时给出的那些：cell 与状态原样回来，什么都不重读。
- **计数。**每一轮后引擎说 `INFO running=N preempted=N preemptions=N preempted_slots=...`；服务器在 `/v1/status` 显示运行、
  排队与被抢占，并在 `/slots` 标出一个被抢占的槽位。

## 与 vLLM 的不同之处

调度器遵循 vLLM 的 v1 调度器（FCFS、整提示词接纳、运行中请求优先的 2048 token 步、最新优先抢占且被抢占的请求先于新请求
恢复），有三个例外：

- **逐位批不变性。**一个请求的 token 单独、批处理、带草稿与否都相同：行类别（见下）、规范提示词网格和行不变 kernel。
  vLLM 依赖批形状的 kernel 不提供这种保证。
- **单流完整上下文。**池总是放得下一整个 `--max-context` 的会话；槽位只在它旁边造，它们的内存给池否则放不下的请求让路
  （抢占），绝不反向。
- **越前让行。**长的提示词读取在它的下一个 chunk 边界给一个短得多的等待请求让路（`BYIELD`），所以一个客户端的下一个短轮
  不必等待另一个客户端的整个读取；vLLM 的运行中部分 prefill 拿走整个剩余预算。服务器与共享引擎对每个模型都这样做。

换出抢占替代 vLLM 的重算：token 相同，什么都不重读。

## RAM 中的专家

专家溢出到 RAM 的模型，路由专家在卡持有它的副本时在卡上计算，否则在 CPU 上计算，两者的舍入不同。Inkling 2 就是这样的
模型：批处理窗口的行对每个专家都在与它们自己的窗口在同一放置下相同的地方计算，所以只要请求的 decode 路由到的每个专家在
两次运行中都有它的卡副本，它的 token 单独与批处理就相同。不变性到此为止。副本给 KV cell 让路：会话缓存的增长把最低排名
的副本送回 RAM，所以在长到足以逐出某个请求所路由到的副本的会话旁边，那些行在 CPU 上运行，而它们单独时在卡上运行，它的
token 可能不同（`tests/program/copy_eviction_test.py` 展示了它）。控制台的 decode 命中率说明请求处于哪种情况：100 % 是
没有 CPU 查找。

放置只在窗口之间改变：`InklingModel::placement_mu` 在副本的每次移动和缓存的每次增长或裁剪之间保持，并在每个窗口从它的
接纳到它的收尾同步之间保持。在窗口旁边读取的提示词 chunk 在安置它自己的缓存时持有它，然后在不持有它时读取，并从 RAM 暂存
它的 RAM 专家，绝不从某个窗口的增长可能在此期间移动的副本；它绝不加宽它的 chunk（更宽的 chunk 从副本拿它的内存）。
槽位的窗口环形缓冲与卷积环形缓冲是池的一块固定区域，随它第一个位置映射，所以一个服务的 pack 造 64 个槽位，空闲的一个只花
它的计数器；单独会话的放置就是单槽位的放置。

DeepSeek-V4.1-Flash 把多数专家留在 RAM 和文件里，它的层随窗口运行而自适应：窗口的 CPU 专家按窗口的行取 kernel，而一个批
的行触及与单槽位不同的专家，所以它的请求单独与批处理不同，在这个调度器之前与之后都一样（用 `--diag-tier-frozen` 也一样）。
它保留这个行为：它的压缩缓存来自每卡一个 `core::SharedKvPool`（一层的 `core::PooledKv` 计数行），大小由权重与第一个
session 留下的量确定；层为一段会话的缓存保留空间，并随缓存增长把它的副本让给缓存。一个窗口使用的东西一份卡上住一次
（窗口一次运行一个）；槽位只保留它会话的环形缓冲、压缩器状态、logits 与 drafter 行，它那张卡池的一块固定区域，随它第一个
位置映射，所以空闲的槽位什么都不花，启动的放置就是单槽位的放置。一次一个 session 保留一段短读取的提示词工作区，即层为
其规划空间的那一组。它的提示词路径与窗口共享层、CPU 池和第二张卡的份额，所以槽位的读取在 serving 线程上取规范网格，
窗口在它的 chunk 之间运行（`PrefillRequest::between`）：这样的 chunk 在它结束时交还层，所以窗口在整个层上运行，下一个
chunk 按读取规划的方式打开提示词路径。

Qwen3.8-Flash-Next 把它的专家留在卡的层和 RAM 里，窗口未命中的专家去 CPU，或作为一次过总线的副本去卡。至多 12 行的窗口
在设备上规划它们（设备尾部），更宽的在主机上，其中承载最多行的未命中专家过总线（它们的权重一次，为它们所有的行在卡上
计算），直到总线的时间在剩余部分上会超过 CPU 的。所以只要每个路由专家都在卡上，且窗口不超过设备尾部，请求的 token 单独
与批处理就相同；专家一旦溢出，一行的专家可能在宽窗口里在卡上运行、单独时在 CPU 上运行，输出可能不同，与 DeepSeek 一样。
`--diag-batch-check` 是完全驻留设置或带 `--diag-fixed-experts`（不依赖窗口的放置）时的逐位关卡，不适用于溢出的配置。

## 模型在钩子后面保留什么

调度器对每个模型是一个；模型只通过下面的钩子声明它的 kernel 与内存允许什么。这些是模型今天声明的限制，以及原因：

| 模型 | 它声明什么 | 为什么 |
| --- | --- | --- |
| DeepSeek-V4.1-Flash | 窗口之间的提示词 chunk（`prefill_beside_rows` 超出它的网格） | 提示词路径拿走窗口使用的专家层的副本、CPU 池和第二张卡的份额；chunk 在它结束时交还它们 |
| DeepSeek-V4.1-Flash | 64 行的窗口，槽位的至多 8（`batch_rows`）；轮由测量定价（`measured_rounds`、`routed_experts`） | 投影在每一行上运行，每个槽位的环形缓冲、压缩器、indexer 与稀疏 attention 在它自己的行上运行（`kMaxT`）；宽窗口的代价是它未命中专家的字节，所以 `DraftCost` 在一个不拆分的批处理窗口里为每个草稿行定价 |
| Gemma 4 26B A4B，专家不在卡上 | 16 行的窗口，窗口之间的提示词 chunk | 主机对一个窗口专家对的交接持有 16 行（`kMoePairs`）；chunk 的暂存收缩层（`PromptPath::begin`） |
| 带对等卡的 Qwen3.8-27B | 单独读取（`prefill_window_rows` 0） | 提示词切分把整个提示词作为两张卡上的流水线读取（两个 chunk 在飞行中）；一次调用一个网格 chunk 会让第二张卡空闲 |
| Qwen3.8-27B 层拆分 | 无池：`--max-running N` 个槽位，每个带整个上下文 | 每张卡的 session 持有它自己那些层的 cell；池是一张卡的 |
| 两张卡上的 Inkling 2 Mini | 单独读取 | 对等卡下，一个 chunk 的行在窗口自己的行旁边越到第二张卡；拆分把它的 chunk 作为流水线读取 |
| Hy4-flash | 64 行的窗口（`batch_rows`）；单独读取（`reads_beside` false、`prefill_window_rows` 0） | 比 session 自己的（8）行数多的窗口在卡的宽缓冲上运行，它的乘积以 8 列的 tile（每一行逐位等于它单独时）且它的专家向层一次性为它所有的行索取（`start_cpu_rows`、`fetch_rows`）；提示词路径出借窗口使用的专家层与 CPU 池 |
| Hy4-flash | 批处理窗口的 graph 按行桶键控（8 的倍数） | 它各层的 graph 是卡的，为每个槽位共享；超出一个窗口自己行数的行运行 graph 的按行 kernel，绝不被读取 |
| Qwen3.8-Flash-Next | 64 行的窗口（`batch_rows`）；超过 12 行的窗口在主机上规划它的专家 | 设备规划的 MoE 尾部（`dec_moe`）持有 12 行（`kDmCap` 个条目，一个线程一个条目）；8 列的 kernel（`hc_fused`、`dense_tc`、各 head）以 8 的 tile 运行更宽的窗口，每一行逐位等于它单独时 |
| Qwen3.8-Flash-Next、Qwen4-35B-A3B | 其他槽位 decode 时，窗口之间 8192 行的提示词 chunk（`prefill_beside_rows` 超出它的网格）；两个 chunk 或更少的读取保持一个部分（`prefill_between_min_rows`）；层拆分、对等卡或槽位轮流时单独读取 | 提示词路径出借专家缓存的尾部与窗口使用的 CPU 池，所以一个 chunk 在它结束时交还借走的槽位；16K 的读取使槽位停顿的时长与切分读取的最长停顿差不多；对等卡的提示词切分把整个部分作为两张卡上的流水线读取，而为窗口在 chunk 之间切分的网格切割会一次重启一个 chunk |
| Qwen4-35B-A3B | 64 行的窗口，同 Flash-Next | 它的超连接读取（`hc8`，在 2048 宽度）以 8 行的 tile 运行更宽的窗口，每一行逐位等于它单独时 |
| Qwen3.8-Flash-Next、Qwen4-35B-A3B，`--kv` q4_0、k8v4 或流式 nvfp4 | 每个槽位运行校验器的单独窗口，槽位轮流（`batch_rows` 0，无 `init_slots`） | 批处理窗口的分段 attention 读取未旋转的 INT8、K8V5（驻留或流式）、驻留的 FP16 或驻留的 NVFP4 K/V；q4_0 与 k8v4 还没有这样的 kernel，流式 NVFP4 没有分段 stream resolve，所以它们的轮是每槽位一个窗口，而不是一轮一个窗口 |
| Qwen3.8-Flash-Next，`--kv-resident`、`--vram-elastic` 或弹性基覆盖的上下文 | 无池：`--max-running N` 个槽位，每个持有它的整个上下文（或它的常驻 K/V 预算） | 弹性 KV 从共享池映射 cell；常驻预算是按槽位固定的 K/V 窗口 |

`--diag-batch-check` 的混合步检查（一轮旁边的读取）只在窗口旁边读取的模型上运行。单独的槽位对每个模型取单独循环的查找
规则（长匹配取窗口、可靠匹配后没有 drafter 趟）：`batch_round.cpp` 的 `lone_round`。

## 行类别

一步持有两类行，每一类无论它旁边的行是什么都保持一种算术：

- **提示词行**运行提示词 chunk 的路径（模型的 prefill kernel），按**规范网格**分块：chunk 在绝对位置的模型 chunk
  （`prefill_window_rows`）的下一个倍数处结束，或在读取的末尾结束。提示词的 chunk 单独、在其他请求旁边、在让行或恢复的
  读取之后都相同。
- **decode 行**运行窗口路径（`decode_window`、`decode_batch`）：行不变的乘积、按段的 attention 与递推。

kernel 绝不按行数选择它的算术，如果那样会改变一行的位：稠密栈的路由专家对提示词行运行分组 FP4 乘积、对 decode 行运行
W4A16 tensor-core 乘积，无论多少。Gemma 4 一次调用按网格的片段读取提示词，或一次调用一个片段：decode 窗口行数的片段
（16）运行 decode 窗口，更长的运行提示词路径。

## 在 decode 窗口旁边读取

一次批接纳在 worker 线程上一个网格 chunk 一个网格 chunk 地读取它的提示词，同时 serving 线程运行其他槽位的轮。模型的
`prefill_chunk` 让自己的卡成为当前卡（`PrefillRequest::beside` 说窗口在它旁边运行），不与 decode 窗口共享暂存、stream 或
session。步策略是 vLLM 的 chunked prefill：每轮 `rows` 行后，chunk 可以读取 `model::step_tokens(rows)` = 2048 减去这些行
的提示词 token 等值的它的层（`model/beside.hpp`），然后下一轮运行。服务器询问时，读取在 chunk 边界给一个短得多的等待请求
让路（`BYIELD`）：它的槽位保留已读的部分，同一个请求从那里继续。chunk 以最高的 stream 优先级运行，窗口以最低的；chunk 在
一轮的草稿运行时按住它的下一批层（`beside_yield`），所以短的启动绝不在它的长块后面排队。无论引擎队列里读取后面等着什么，
轮都继续（下一个请求的命令无论如何在读取完成后被取走）。模型用 `model::beside_take` 在它的层切片之间花预算；Gemma 4 在
窗口旁边的短片段在它们自己的侧暂存上运行。不能在窗口旁边读取的模型从 `prefill_window_rows` 返回 0，它的读取保持独占。
短于模型 `prefill_beside_rows` 的 chunk（它作为 decode 窗口读取的，在窗口自己的暂存上）在 serving 线程上于轮之间读取，
返回多于它网格行数的模型的每个 chunk 也一样（`PrefillRequest::between` 说窗口在它的 chunk 之间运行）。
这些窗口也无论读取后面等着什么都继续。读取短于 `prefill_between_min_rows`（默认 0）时，模型把
运行中槽位旁边的读取保持完整，一次读取决定一次。

一行的代价在窗口行数上不平滑的模型，它的轮由测得的东西塑形（`measured_rounds`、`batch_plan.hpp`）；其他每个模型保留一个组
到它的行限，并在每一轮起草。当模型还报告它路由到的专家（`routed_experts`）时，`DraftCost` 拟合 `t(R) = a + b R + c U(R)`
（`U(R)` 是 `R` 行之间预期不重复的专家数），加上 drafter 趟的时间，按接受概率从高到低在各槽位间挑选草稿行，只要每毫秒的
预期 token 还在上升就继续挑，运行一个不拆分的批处理窗口（取代 `GroupPolicy` 与 `SpecPolicy`）。宽窗口的代价是它未命中
专家的字节的 DeepSeek-V4.1-Flash 用这条路径；Flash-Next 每一轮都起草（`full_draft_windows`），稠密或常驻模型保留默认值。
对于没有 `routed_experts` 的 `measured_rounds` 模型，`GroupPolicy` 按每个行数类别测得的每毫秒行数，把一轮的窗口切成一个到
四个近等大的组，`SpecPolicy` 按每个运行中槽位类别测得的每毫秒 token 开关草稿。池只在预留之上有它状态的 VRAM 和几个窗口
graph 的空间时接纳一个槽位，所以超出内存所能接纳的请求等待（BWAIT）而不是失败。

每一轮运行每个就绪的槽位（vLLM 的调度器）：每个活跃的槽位在任何槽位得到草稿行之前先得到一行，没有槽位等待另一个的轮次。

## 模型提供哪些钩子

| 钩子 | 它做什么 |
| --- | --- |
| `kv_back(positions)`、`kv_trim(positions)`、`kv_pool_line()`、`kv_bytes()` | session 的 cell 来自模型的池；`core::PooledKv`（`add_cells`：每个按位置缓存在一个范围里，kernel 读取相隔 `KvInt8::cs` 的 cell；`add_fixed`：状态）与 `core::SharedKvPool` 做工作 |
| `save_cells(kv, positions)`、`restore_cells(kv, positions)` | 换出抢占、会话缓存 |
| `running_state(pos, save, rs)`、`running_restored(pos, head)` | 循环状态的检查点 |
| `prefill_window_rows()`、`prefill_beside_rows()`、带 `r.beside` 的 `prefill_chunk(r)` | 规范网格、在窗口旁边读取的最短 chunk，以及在窗口旁边的读取 |
| `batch_rows()`、`round_rows(slots)`、`ModelAdapter::max_slots()` | 批处理窗口持有的行、这么多槽位的一轮填充的草稿行、最多的槽位 |
| `measured_rounds()`、`routed_experts()` | `measured_rounds()` 为 true 且 `routed_experts()` 非零时，`DraftCost` 按测得的窗口时间在一个不拆分的批处理窗口里给草稿行定价；没有 `routed_experts()` 时，`GroupPolicy` 与 `SpecPolicy` 塑形组与整轮起草 |
| `BatchSession` 钩子（`batch_stage`、`batch_forward`、……） | decode 行，如[批处理解码](batching/index.md)中 |
| `round_begin(slots)` | 一轮的窗口之前模型的工作（自适应层跟随槽位路由什么）；模型的轮是逐个窗口时也运行（`batch_rows` 0） |
| `slot_logit_bias()` | 每个槽位自己的 `logit_bias` 适用于它的窗口时为 true（槽位轮流的 Flash-Next） |
| `draft_batch(peers, anchors, pos, n, count)` | 在 drafter 可以的地方，一趟里每个槽位的草稿 |

## 移植一个模型

1. 从 `core::PooledKv` 支撑按位置的缓存（每个缓存一个覆盖整个上下文的 `add`），并在它上实现 `kv_back` 与 `kv_trim`；
   启动时从权重、槽位自己的状态与暂存留下的量确定池的大小。
2. 让 `prefill_chunk` 在任何线程上读取：它自己的暂存、stream 与乘积上下文；入口处 `core::OnDevice`。
3. 在规范网格上切提示词 chunk，并按类别而不是数量选择提示词行的算术。
4. 为旁边的读取定步：在层切片之间，等待 `beside_credit` 与 `beside_yield`（`model/beside.hpp`）。
5. 跨 session 批处理 drafter 的步骤（`draft_batch`）。
6. 运行 `--diag-batch-check`（它也运行混合步检查：一轮旁边的提示词读取，每个窗口逐位等于它的单独运行），以及在 decode
   中途到达的提示词下的 serve 一致性。