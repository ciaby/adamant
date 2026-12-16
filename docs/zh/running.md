# 运行服务器

[English](../running.md)

设置：[配置](configuration/index.md)。诊断标志：`bin/basalt --help`。多个模型：[模型与路由](configuration/models.md)。

## 启动

页面立刻就绪，模型在它后面加载。顶栏在一行里显示模型名和它的状态（加载时 `· Ready`、`· 42%`、`· Offline`）；在选择器里选一个模型就是加载它，
它在那里的那一行有电源图标用来加载或卸载它、睡眠图标用来休眠或唤醒它；被拒绝的加载或卸载在顶栏显示它的错误。`/health` 与 `/metrics` 显示加载：
`load.percent` 与 `load.gib`，gib 是已放好的 GiB，对模型加载的全部字节（一张卡、第二张卡、RAM、用 `ple-io ram` 留在 RAM 里的
n-gram 表）是一个数字。用 [`--health-loading 503`](configuration/index.md) 时，加载期间 `/health` 带着 `progress`、`message` 与
`Retry-After` 回答 503，给前面把任何 200 都当作就绪的代理。启动时加载失败会结束服务器。加载期间请求会等待，失败则得到 503。
引擎从可执行文件自身的位置找到安装根目录，因此 `data/` 必须在 `bin/` 旁边（或传入 `--expert-profile`）。

## 并发请求

多槽位的模型一次运行一个请求，除非 `--max-running N`（配置 `"max-running"`）要求更多，至多它的槽位数上限（64）：
vLLM 的 `max_num_seqs`。`--max-running 1` 与不写它相同。它从它的 KV 池造这 N 个槽位，条件是池还放得下整个
`--max-context` 的一段会话，单卡多卡一样；池放得下某个请求的提示词时就接纳它；更多请求按到达顺序等待。启动为它
得到的 N 付费：批处理窗口与槽位共享的缓冲按 N 个槽位的行数定尺寸，所以 8 个槽位比 64 个保留得少，一个槽位保留得
最少（启动日志的专家缓存或 KV pool 一行按省下的量变大）。一个长的 agent 会话可以占住池的大部分，短请求在它旁边
运行；单独的请求像单槽位时那样用得到整个上下文；启动日志的 `KV pool` 一行给出池的大小和它持有的位置数。池不够用
时，空闲会话先移入会话缓存（空闲最久的先移），然后新请求等待运行中的请求结束，无法增长的运行槽位会被抢占（它的
cell 移入 RAM，之后原样回来）。`--kv-pool`（配置 `"kv-pool"`）设定从启动起持有池的多少。`on`（默认）随会话
增长与收缩池。`--kv-pool N`（token 数：`300000`、`300k` 或 `1M`；k 是 x1000，M 是 x1000000）在启动时分配 N 个
token 的 KV 并持有到退出，是一个下限：高于 N 时池像 `on` 一样增长与收缩，永不低于 N。`--kv-pool full` 持有池
可能需要的全部，`--max-running` x `--max-context`，启动时全部分配且从不修剪：槽位不等空间也不停放，代价是
N 倍的 KV，且进程的 VRAM 保持平坦。无论 N 是什么，`--max-context` 仍然封顶每个会话。下限放不下的启动会被
拒绝，并给出数字与放得下的最大 N（用那个 N 启动就能运行）。从启动起持有的下限是专家层拿不到的 VRAM：小的
下限放得进专家层留给提示词与缓存的空间，不改变其他东西；更大的下限让专家层变小（启动日志说明小了多少）。
Qwen4 与 Qwen3.8-Flash-Next 在启动结束时持有下限，即专家缓存放好之后：放得进缓存旁边空余 VRAM 的下限不改变
其他东西，更大的取走缓存最后的槽位，就像它代表的那些会话一样（启动日志说明有多少），放不下的在那里被拒绝。

当每个路由专家都在一侧计算时——全在 GPU 上（Qwen4-35B-A3B 驻留）或全在 CPU 上——一个请求的 token 单独与批量相同
（贪心）。专家 split 在 VRAM 与 RAM 之间（专家缓存、CPU 池、PCIe share）时，一个 token 的位可能取决于它的专家在哪里
运行，这又取决于缓存的历史，所以输出在不同运行之间、单独与批量之间可能差在最后几位
（[批处理](architecture/batching/identity.md#无损一致性)）。

GLM 和 ERNIE 运行一个槽位，不接受任何槽位标志。每个槽位都能达到整个 `--max-context`；比它长的请求以 400
拒绝，并指出长度。

每个槽位保留三个 checkpoint（系统提示词末尾、最后两轮），因此共用长系统提示词的请求只读一次；同一槽位里跟着客户端
side request 之后的轮次（对下一条消息的猜测，连同目前的聊天一起发出）从它之前的轮次恢复。单槽位且没有会话缓存
（`--conversation-cache-mib 0`，默认）时，另一个前缀的请求把它挤掉的会话移入 RAM，一次一个，条件是空闲 RAM 保持在
`--conversation-cache-min-free-mib`（默认 2560）与 `--ram-reserve-mib` 中较大者之上。该会话的下一轮从它恢复。

两个会话层都没启用时，Qwen4 可以把旧停放的完整 host K/V 分配喂给它的替换者，并在 decode 或空闲时间准备缺失的分配。
备用存储受活跃 image 的需要与停放的空闲 RAM 下限约束。没有活跃 image 的空闲会丢掉备用存储；RAM 守卫也可以在不丢
会话的情况下释放它。引擎在提示词读取与停放之前通知 worker 停止，不等待。停放接纳把 worker 在途的段算进去。

启用 RAM 会话缓存时，接着最新一轮继续不会把同一个会话再次停放。挤掉时 RAM 缓存可以复用一个覆盖被移出 token、图像
与 checkpoint 的 image。它成为最新的停放；恢复它用的是较早一次 capture 的运行状态，不必与被移出状态逐位相同。

引擎为每个提示词分词，并与每个槽位持有的内容比对。客户端原样发回的回复接着该槽位自己的 token 继续，即使模型
写出它们的分片与分词器切分同样的字节的方式不同（图像除外）。

### 会话亲和

多个槽位时，指明会话的请求发到该会话的会话所在的槽位，于是下一轮接着那里已有的 K/V。会话是这些头里最先设置的
一个，然后是请求体的 `session_id`：`x-llm-flow-id`、`x-claude-code-session-id`、`x-session-id`、`x-session-affinity`、
`x-grok-conv-id`、`x-grok-session-id`。一个都没有的请求按最长共享前缀、再按最近最少使用选槽位。一个会话可以
占多个槽位：客户端可以为一个会话和它的并行子代理发同一个会话 id（Claude Code 的 `x-claude-code-session-id`，
OpenCode 的 `X-Session-Id` 和 `x-session-affinity`，它们指明父会话），每个会话保持它的 K/V 所在的槽位。不接着
该会话自己任何槽位的请求先取无主的槽位；所有槽位都有主时，该会话自己最近最少使用的槽位先于别的会话的。

### 与解码槽位并行的提示词

16,384 个 token 以内的提示词一次读完，槽位等待几秒。更长的提示词在自己的线程上与它们并行读取，槽位继续解码。期间到达的
短请求排在当前块的末尾先执行。
当卡有空闲内存放读取用的缓冲时，读取把它们放在专家缓存之外，解码槽位的专家留在原处，因此读取不改变它们的回复。
没有这块地方的卡上，读取借用缓存的最后几个槽位，与它并行解码的回复于是可能因接近的平局而不同。

## 控制台日志

每行都以 `[server]` 开头，值是 `key=value`。启动时打印一份图例、每个模型一行，以及 `ready`、`loaded`、`kv`、`slots`。
读取提示词时，槽位打印 `pp=<已读>/<总数>` 和速率。请求生成时每 2 秒出现一行 `live`。
`kv` 一行给出每张卡 backing 的会话状态（KV 缓存与递推状态）。槽位从开始就持有整个上下文的模型打印它的大小与 token。
KV 随会话增长的模型打印 `elastic`：

```
[server] kv       0.1/10.6GiB cuda0 elastic slots=16 ceiling=936960
```

- `0.1/10.6GiB`：现在 backing 的量，对照上限：卡为所有槽位一起 backing 的最大量，超过它的请求被拒绝。引擎在一切
  加载完之后给出它，来自卡真正能给的东西：保留量之上的空闲 VRAM，加上从专家缓存取到其下限的量。它绝不是各槽位
  整个上下文的加总。
- `ceiling`：所有槽位在那上限上一起持有的 token 数，`/v1/status` 把它作为 `context.elastic_kv_ceiling` 给出，并在
  其他分配取用或释放 VRAM 时保持最新。槽位的首个会话也 backing 该槽位自己的状态，所以分布在多个槽位上的会话比
  一个长会话持有的 token 略少。
- DeepSeek 的一行给出一个完整会话的缓存。

每个请求以一行 `done` 结束：

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<提示词 token>/<缓存>c`：速率只统计新读的 token。
- `acc`：被接受的 draft 除以提供的 draft。`dl`：每个窗口的 token 数，来自引擎自己对整个过程（单独与批处理运行
  以及每一遍）的窗口计数。多个槽位时，一个窗口以固定的行数服务每个忙碌的槽位，所以槽位越满 `dl` 越接近 1.0。
  请求没有 draft 时两者都不出现。
- `end`：`stop`、`length`、`cancelled`、`disconnect` 或 `error`。
- `hit`：专家缓存命中率。`pcie`：路由专家中经 PCIe 读取的比例。引擎没有为该请求送出值时两者都省略。

### 请求计时字段

API 的 `timings` 对象和对应的 `done` 行值是请求级的墙钟总量，不是单个窗口的 CUDA 计时。`prompt_ms` 覆盖提示词
读取；`decode_ms` 覆盖提示词准备之后的解码，包括主机时间以及属于该请求的解码窗口或引擎遍之间的空隙。在单独与
批处理执行之间移动的请求把适用的部分累加起来，所以这些字段要与其他请求级的测量比较。需要按窗口或按 kernel 的
速率时，用引擎日志或 `basalt-bench` 的窗口指标。

引擎自己的 `basalt ...` 行写入 `~/.cache/basalt/<id>/engine.log`，每个模型文件一个目录（`<id>` 是从文件中取出的 16 位
十六进制数）；启动时 `[server] engine log: PATH` 指出它。达到 10 MiB 的日志在下次启动时移到 `engine.log.1`。
每行以服务器收到它的本地时间 `MM-DD HH:MM:SS` 开头。RAM 接纳关闭时，引擎以 warn 级别说一次，给出空闲 RAM、
它需要的量和关闭的是哪一层，打开时再说一次并给出拒绝次数；统计页面和 `/metrics`
（`basalt_conversation_parking_refused_total`）给出自启动以来的次数。引擎因故障或未处理异常死亡时写一行
`basalt crash: error: ...`（故障、它所在的阶段），服务器的警告连同退出状态引用它。该目录也存放会话缓存。不会
从模型文件解包任何内容：服务器从文件 section 读取分词器，引擎与 `basalt-vision` 就地读取其中的 vision projector。

## 统计页面

服务器地址提供一个页面。它的数字作为一份合并快照经 `/api/state/stream` 到达：每秒一次，并在观察到的请求、队列或
模型状态变化时（每 100 毫秒检查一次）；一个共享的发布者为所有客户服务，没有按客户排队的快照，重连的客户端收到
它最新的快照。这是一份合并的视图，不是横跨所有引擎与路由状态的事务；`/metrics`、`/slots` 和 `/api/logs` 仍是
面向外部客户的 JSON 端点。每个 SSE 端点最多允许八个并发客户端。Logs 标签从 `/api/logs/stream` 接收实时控制台行，
从它最后的游标重连，并报告服务器重启或有行从有界缓冲中丢失。两个日志端点在配置了 API key 时都要求它；页面把它
放在 Authorization 头里发送。页面顶部始终显示：

- 解码与预填充：带 60 秒图表的实时速率；空闲时，是最后一个请求的解码和最后一个至少新读 512 个 token 的提示词读取
  （命中缓存的追问没有有意义的读取速率）。解码数字的提示框给出最佳解码和会话缓存；预填充数字的给出最后一个提示词、
  它的前缀缓存命中和最佳预填充（服务器还没有时列出最快的读取）。
- 专家：最后一个请求的专家查找在哪里被服务（VRAM、对等卡、CPU 与 RAM、SSD），以图例形式，以及从每层均匀取样的
  640 个专家的地图（`experts_map`）：它的颜色是专家现在住在哪里，它的亮度是解码最近多久查找过它，琥珀色的边是
  最近一秒里离开 GPU 的查找。稠密模型按字节显示它的权重。SSD 上的专家把标题变为琥珀色。
- 没有模型加载时，一片缓慢的 basalt 柱林自行流动（每秒 8 帧，标签页隐藏时暂停，减弱动态时一帧静止画面）。

它下面有四个标签（按键 `1` 到 `4`，`L` 为日志，或地址里的 `#tab=req|slots|hw|logs`）：

- Requests：队列、最近的请求、每个请求的 token 数、最后一个请求、服务器启动以来最好的、会话缓存
  （`conversation`：`parked`、`bytes`、`evictions`、`refused`、`restored`、`restored_ms`）和总量（`totals`）。
- Slots：每个槽位一张卡，显示它当前的请求，空闲槽位显示它上一个的、它的上下文和它的 drafting；超过四个槽位时
  为紧凑的行。没有模型加载时卡片保留，为空。
- Hardware：每张卡的负载、功耗、温度、VRAM 和 PCIe 流量，以及 CPU、RAM、磁盘读取、VRAM 中的专家、驱动和运行时间。
- Logs：控制台行，全部或只有警告。引擎的长缓存行显示为短的（`cache: restored 187k tokens in 912 ms`）；日志和
  `/api/logs` 保留原始行。页脚始终显示最新的一行以及请求与 token 总量。

引擎自己的数字，服务器在引擎就绪后用 `STATS` 索取：

- `/metrics` `experts_map`：`total` 个专家，以及每个被取样者的 `tier`（0 VRAM、1 对等卡、2 RAM、3 文件）、
  `routed`（每秒解码查找次数，什么都不运行时为 0）和 `recent`（它的查找次数，每秒按 0.85 衰减）。
- `/slots` 每槽位：运行中请求的 `started`（epoch 秒）、`path`（端点）和 `prompt_ms`（读取时间）；它的当前或上一个
  请求的 `accept_pos`（按 draft 位置的被接受 draft 除以提供的）和 `accept_hist`（每个解码窗口的 token 数，60 秒内
  每秒一个样本）；带路由专家的模型还有 `hit`：它那些窗口的查找分为 `vram`、`peer`（总线复制或另一张卡）和 `cpu`，
  外加每秒的 `lookups_s`、`peer_s` 和 `ram_s`。多个槽位共享的批处理窗口为其中每一个计数它的查找；槽位经
  `gpu-mode split` 各阶段运行的模型不按槽位计数。
- `/metrics` `history.gpus[]`：每张卡的序列 `util`、`power`、`temp`、`mem_used`、`pcie_rx_mb` 与 `pcie_tx_mb`，
  60 个样本、每个 1 秒。
- `/metrics` `engine`：`commit`（构建的）和 `expert_slots`，每张卡现在持有的专家数（休眠时更少）。
- `/metrics` `hardware`：每张卡的 `sm_clock` 和 `mem_clock`（MHz）、`throttle`（压住时钟的原因，没有时为空）、
  `expert_slots` 和 `h2d_gbps`（主机到设备的链路，按启动时的测量；Flash-Next 测量它，其他模型不提供）；
  `cpu_ccd`（共享 L3 缓存的每组核心的负载）、`ram_parts`（仅 Linux：`experts` 引擎持有在 RAM 中的专家权重、
  `page_cache`、`other`，其中 `experts` 与 `other` 加总为 `ram_used`；单独的 `page_cache` 读数可能包含操作系统
  算作可用的内存）和 `disk_hist`（读取速率最近 60 秒）。
- Flash-Next 对等卡的 `hardware.gpus[].peer_slots` 在上一个请求边界报告已分配、已映射、在途和借出的专家槽位。
  被逐出的专家仍可能处于映射中，补充也可能在自己的映射发布前就拥有一个槽位。`unaccounted` 从分配量中减去已映射
  与传输中槽位的并集以及借出的槽位。累计的 `skipped_refills` 计数主卡到对等卡重新分配期间的覆盖拒绝，随引擎重置。
- **Prometheus：** `Accept` 要求 `text/plain` 或 `application/openmetrics-text` 时，或带 `?format=prometheus` 时，
  `GET /metrics` 返回 Prometheus 文本 exposition 格式（`text/plain; version=0.0.4`）（否则为 JSON，统计页面不变）。
  每个指标都以 `basalt_*` 命名（请求、token、延迟直方图、draft 接受的整体与按位置、按层的专家查找、会话缓存、
  引擎状态、GPU/VRAM 部分和 RAM 部分）；为别的引擎的命名做的仪表盘可以用 Prometheus 的 relabeling。

恰好一个请求运行时，顶部的词读作 `Thinking`、`Answering` 或 `Tool call`（`live.phase`）。会话缓存的数字来自引擎的
`conversation cache:` 行，在引擎卸载、休眠或重启时清空；停放时不打印行的模型（DeepSeek）在第一次恢复后显示它们，
没有逐出。

## 磁盘上的会话：`--conversation-cache-disk-mib`

`0` 表示关闭。给定预算后，至少 8,192 个 token 的会话在离开 RAM、离开会话或退出时写入模型缓存目录下的 `conversations`。
只存系统提示词和最后三轮的状态。文件与创建时的模型和设置绑定，并按哈希校验；坏文件会被删除。目录受预算限制
（最久未用的先删），并且每次写入总是给卷留下 4 GiB 空闲。重启后，以已存会话开头的提示词会把它读回来。
进入休眠的模型先写出它的会话。

会话在去磁盘的路上整个待在 RAM 里，从它离开卡的副本起直到它的文件写完，读回时再一次。
`--conversation-cache-disk-queue-mib`（默认 4096，Qwen4-35B-A3B 配 int8 KV 约 35 万个 token）是一次能同时在去
磁盘路上的会话占用的最多 RAM；比它大的不存。更长的上下文就调高它（Qwen4-35B-A3B 配 int8 KV 的一百万 token 约
12 GiB），或调低它让那块 RAM 空闲。它是一个上限、不是预留：只有当 `conversation-cache-min-free-mib` 之上还空着
那么多 RAM 时才复制会话，文件写完后 RAM 交还。比整个预算还大的会话也不存。当队列或预算（它点名设置）、RAM 或
卷挡住一个会话不上磁盘时，日志会说明。

Qwen3.8-Flash-Next 把空闲 RAM 放不下整个 image 的会话从会话里每次几 MiB 地写入磁盘层，并把空闲 RAM 整体放不下的
会话的 K/V 从文件直接送进会话：两者都不需要整个会话的 RAM，只需要写缓冲或运行状态的（layer split 像以前一样复制
整个 image）。这样的写不在 writer 的队列里持有 image，所以队列的上限不适用于它；预算适用。批处理槽位在为请求做的
这种写的碎片之间解码（它的停放，或让出 VRAM 给它的地方的空闲会话），除非它有一层在他们窗口写入的地方被读取（不带
批处理起草的服务器的草稿层 K/V）；每个槽位为专为某槽位窗口或请求之间做的那次等待，也为写在之前腾出的地方等待。
image 放得进 RAM 的会话被 capture，由磁盘层的 writer 线程写出。当连写缓冲或运行状态都在 RAM 守卫的下限之上不空闲
时，先腾地方：为下一次停放留着的 K/V 被丢掉，排队的 image 被写出，停在 RAM 里的会话离开它，停得最久的先走，直到
有地方。这些里面一步至多为磁盘写一个；其余的只在磁盘层已经持有它们时才离开。仍然找不到地方的一步被拒绝。

## 睡眠：`--idle-sleep`

在没有请求达到给定秒数后，引擎释放它的 VRAM（驱动把 GPU 状态移到主机内存）。进程和它在 RAM 里的专家副本保留
（稠密模型没有可以先交回的缓存：驱动移走它全部的 GPU 状态，两张卡上就是两张卡的）。下一个请求几秒内唤醒它。
仅 Linux。当 GPU 状态放不进空闲 RAM（还要留 8 GiB）时，服务器保持清醒。`--idle-unload` 改为结束进程。

多个模型时，[`--model-cache-mib`](configuration/models.md#在-ram-中停放模型) 以同样的方式把路由换出去的模型留在 RAM 里休眠，
于是它的下一轮唤醒它而不是加载它。

### 外部 GPU 所有权：`POST /sleep` 和 `POST /wake`

发送一个空的 JSON 对象（`{}`），带 `Content-Type: application/json` 和配置的 API key。这些控制使用与 `/load`
相同的同源/受信任来源检查。`/sleep` 经与空闲睡眠相同的 Linux 驱动挂起路径给当前模型做 checkpoint，并停止它的
vision sidecar。`200 {"status": "asleep"}` 确认两者都已释放它们的 VRAM。它的进程、RAM 和会话保留。重复的
sleep/wake 调用是幂等的。

被拒绝的控制保留它的状态与码（`409 busy`、`501 unsupported`、`503 no ram` 或 `503 not loaded`）并加上一个
`reason`。`no ram` 还返回 `ram_free_mib`（空闲 host RAM）、`state_mib`（要留住的 GPU 状态）与 `keep_mib`（要留作
空闲的 RAM）。`/wake` 只在路由器忙碌时给原因；`not loaded` 没有。

显式睡眠之后，推理、自动模型换入和 `/load` 在 `/wake` 成功之前返回 `503`。仅空闲睡眠仍会在下一个请求时唤醒。
外部 GPU 所有者必须等到 sleep 的 `200` 再接手卡，并在唤醒之前释放卡。`/wake` 在回复 `200 {"status": "awake"}`
之前恢复模型、它的专家缓存和它的 sidecar。进程已结束时可以重新加载；唤醒失败时保留外部所有权占位。配置了多个
模型时，占位覆盖路由器，唤醒回到被显式睡眠的那个模型。

`409 {"status": "busy"}` 表示有请求或状态转换在进行；等它结束后重试。`501` 表示不支持挂起；`503` 表示 RAM
不足、模型未加载或引擎操作失败。它们都不确认释放。丢失的 HTTP 响应让所有权不确定：在使用卡之前重试同一个控制。
`/v1/status` 报告 `external_sleep`，并在占位期间禁用 `auto_load`。卸载、空闲卸载和关机丢弃被外部挂起的进程而
不恢复它的 GPU 状态；卸载之后只有显式的唤醒允许再加载它。这些路由不运行任何外部命令。

## 借出 VRAM：`POST /v1/vram`

带 `--vram-elastic` 时，带 `{"reserve_mib": N}` 的 `POST /v1/vram` 调整专家缓存以留出 N MiB 空闲（`null`：
启动时的保留量）。调整需要请求之间的空隙。空闲时它立即生效并应答 `200` 和新数字。有请求运行时它被排队，应答
`202 {"status": "pending"}`：它在运行中的请求结束后生效，期间到达的请求为它等待，所以稳定的流量挡不住它。
后到的 POST 取代排队的（`"replaced": true`）。不合法的请求体是 `400`。模型睡眠时，保留量被保留并在唤醒时生效
（`200 {"status": "asleep"}`），与模型未加载时一样。`GET /v1/status` 显示 `vram.pending`（排队的保留量，或
`null`）、`vram.applied` 和 `vram.error`（引擎拒绝了排队的）。

## 飞行记录器：`POST /v1/trace`

带 `--trace-ring` 时，引擎把最近几秒的 trace 事件留在 RAM 里。`POST /v1/trace` 带一个 JSON 体（`{}`；和其他控制
路由一样需要 `Content-Type: application/json`，否则 `415`）请求一次转储，应答 `200 {"path": FILE}`：这个 JSON
文件在 [ui.perfetto.dev](https://ui.perfetto.dev) 打开。

```bash
curl -X POST -H 'Content-Type: application/json' -d '{}' http://127.0.0.1:8080/v1/trace
```

转储在请求解码期间也能进行，不需要请求之间有空隙。拒绝应答 `409` 并给出原因（没有 `--trace-ring` 时记录器
是关的，或一次转储还在写），引擎问不到时 `503`，它没有及时应答时 `504`。`basalt serve --debug` 为每个模型打开
记录器；`--trace-dir` 指明转储写到哪里，`--trace-gap-ms` 让一段长的解码间隙自己转储一次
（[诊断](configuration/diagnostics.md)）。

## 内存下限

Basalt 会拒绝让机器没有内存可用的设置，并且绝不会缩小你要求的量：

- `--vram-reserve-mib` 低于 256 时在 Windows 和 WSL2 上被提高到 256（Linux 上 128），启动日志会说明：空闲 VRAM 更少会让驱动把 GPU 内存换页。
- `--ram-reserve-mib`（默认 2048）是留给系统其余部分的空闲 RAM。引擎先分配自己的 host 缓冲，或者在之后页锁定时占住它们的
  RAM；专家层随后取得空闲 RAM 减去保留量、再减去驱动对其 pin 住页面的跟踪（启动日志里的 `RAM floor ...`）。
  Flash-Next 的复制与补充还在保留量之外留 2 GiB，给它们读完空闲 RAM 之后引擎要拿的主机内存（CUDA graphs、第一个
  请求）用，所以空闲 RAM 停在守卫之上而不是其上。当一部分专家仍留在文件里时，专家层还会给读取这些专家所经过的
  操作系统文件缓存留一个下限：一个提示词 chunk 的文件读取量，加上这些专家中两层的份额，至少 4 GiB，且绝不超过
  这些专家缺的 RAM。在很小的保留量旁边闲置的程序可能被换出。
- 服务期间 RAM 守卫守住保留量：低于它时，把会话停放到磁盘或丢弃。请求最多等 30 秒让 RAM 回来；若整个等待期间
  一直偏低，其后的请求不再等待，直到它回到保留量以上。只有在 RAM 危急时（空闲低于 1 GiB、保留量较小时取其一半、
  或内存压力下低于保留量）运行中的请求才会以错误停止。`--ram-reserve-mib 0` 关闭守卫。
- SSD 上的专家给出一条警告，所有模型相同：`N experts on SSD (X GiB) · free X GiB RAM`。控制台重复它，统计页面把它的
  Experts 块变为琥珀色。
- 磁盘层保持比保留量高 1 GiB 的下限。
- 会让空闲低于该下限的 `--resident-budget-gib` 会被拒绝，并给出最大的安全值。
- 自动的 RAM 复制在专家旁边给自适应换入换出留出空位，所以它们不需要自己的设置。显式的 `--resident-budget-gib`
  若落在这些空位自身的尺寸之内，就把最冷的专家让给它们：无处可去的被逐出专家干脆不被逐出，层也不移动任何东西。

## 视觉：`--vision`

`--vision off | dynamic | cpu | <GPU 编号>`（配置：`server` 中的 `"vision"`）。编码器是 Basalt 自己的，所有模式给出的嵌入
逐位相同。所有模式都就地读取模型文件 `vision/mmproj` section 中的 projector。文本仍可能因模式而不同：sidecar 的 VRAM
开销会缩小专家缓存，而哪些专家在 GPU 或 CPU 上运行会改变 logits 的最后几位，所以贪心答案可能在某些 token 后分叉
（`dynamic` 以不同的缓存大小也是如此）。

| 模式 | 编码器运行在 | VRAM 开销 |
| --- | --- | --- |
| `off` | 不运行 | 无 |
| GPU 编号 | 那张卡上的 sidecar `bin/basalt-vision` | 约 2.2 GiB 的专家缓存 |
| `dynamic` | 引擎内，主 GPU 上 | 静息时不占（0.85 GiB pinned RAM） |
| `cpu` | CPU 上的 sidecar | 无 |

`--vision-exe PATH`（配置：模型条目中的 `"vision-exe"`）指明 GPU 编号或 `cpu` 模式的 sidecar 可执行文件；默认是
引擎二进制旁边的 `basalt-vision`（带引擎的后缀，Windows 上 `.exe`）。

`dynamic` 为每张图借用缓存的最后几个槽位，之后再填回，所以之后缓存完全一致。在 layer split（`gpu-mode split`）上
它借出主卡的槽位，后面的卡保留自己的缓存；图片的行于是走 split 提示词路径。Hy4-flash 只用 `dynamic` 读图像：
它主卡的专家槽位为请求的图片让回去，并像读完提示词之后那样重新填满。Gemma 4
只用 `dynamic` 读图像，用的是它在缓存之外保留的空闲地方。请求可以命名哪些图像：
[图像来源](configuration/image-sources.md)。图像不能放在系统提示词里。

## 视频

图像输入开启时，Qwen4-35B-A3B、Qwen3.8-Flash-Next 和 Qwen3.8-27B 能读视频（DeepSeek、Hy4-flash、Inkling 2 Mini、ERNIE-5.5-Flash
和 Gemma 4 不能）。用户消息命名视频的方式与命名图像相同，来自同样的
[来源](configuration/image-sources.md)：

| API | 部分 |
| --- | --- |
| OpenAI chat | `{"type": "video_url", "video_url": {"url": "..."}}`；llama.cpp 的 `{"type": "input_video", "input_video": {"url": "..."}}` |
| Responses | `{"type": "input_video", "video_url": "..."}` |
| Anthropic | `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`，或 `url` 来源 |

帧按模型自己的处理器的方式采样：每秒 2 帧，4 到 768 帧，均匀分布。一个部分可以设 `fps`（至多 60）和
`max_frames`（4 到 768）。所有帧缩放到一个尺寸，使整段视频放得进 `video-max-tokens`（默认为模型自己的视频预算，
Qwen4-35B-A3B 为 12,288 个图像 token，其余 8192），每对帧作为一张图读取、时间写进提示词。音频与旋转元数据不读取：
手机的竖屏片段会横着到。

解码使用机器上的 FFmpeg 6、7、8 或 9（[平台](platforms.md)）。启动时服务器打印 `video  on, FFmpeg 8 (...)`，
或 `video  off` 加原因，之后视频以那个原因被拒绝。视频可以大到 1 GiB。

Qwen3.8-Flash-Next 的帧在编码器的 GPU 上用 NVDEC 解码（H.264、HEVC、AV1、VP9 以及 FFmpeg 的 NVDEC 支持的更老
编码）；NVDEC 拒绝的流在 CPU 上解码，像素相同。Qwen3.8-27B 的帧总在 CPU 上解码。带 `dynamic` 时，没有回复运行
的话专家缓存为 NVDEC 的解码借出内存；有回复在运行时视频在 CPU 上解码，回复继续直到帧被编码。同一个视频、在同一个
聊天或新聊天里的另一个问题，从已经读过的视频开始。