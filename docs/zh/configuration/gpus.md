# GPU

[English](../../configuration/gpus.md)

它们在服务器（模型条目里的 `"gpu"`、`"gpu-mode"` 与 `"gpu-share"`，或 `--gpu`、`--gpu-mode`、
`--gpu-share`）、在 `basalt` 本身与 `basalt-bench` 中含义相同。服务器还支持 `gpu-mode pool`。

| 设置 | 取值 | 默认 |
| --- | --- | --- |
| `gpu` | 一个编号（`0`）、一个列表（`0,1`、`1,0,2`）、`auto` 或 `all` | 仅 GPU 0；`gpu` 未设置时，启动时一条警告指出其他可见的卡 |
| `gpu-mode` | `peer`、`split`、`pool`（仅服务器）；`tensor` 可以解析，但每个模型都拒绝它 | 无；`gpu` 列出两张或更多卡时必需，只列一张时是错误 |
| `gpu-share` | 每张卡一个正数，按 `gpu` 的顺序（`3,1`） | 按模式（[份额](#份额)）；只列一张卡时是错误 |

卡的编号与 `nvidia-smi` 的编号一致。设置 `CUDA_VISIBLE_DEVICES` 时，编号在它的列表内计数
（`CUDA_VISIBLE_DEVICES=1,0` 使 `gpu 0` 成为 `nvidia-smi` 称为 1 的那张卡），它的编号也按
`nvidia-smi` 读。列出的第一张卡是主卡。编号超出可见的卡、同一张卡列了两次、或者某张卡既不是
Ada（sm_89）也不是 Ampere（sm_86），都会以错误停止启动。`auto` 使用每一块可见的 Ada 或 Ampere
卡，其他卡被跳过并用一行指出，并把内存带宽最高（然后 VRAM 最多）的那张作为主卡；`all` 按顺序
使用每一块可见的卡，GPU 0 在前。服务器拒绝 `gpu: auto` 与没有 `gpu-mode` 的 `gpu` 列表，报错
信息中给出有效的形式。
- **闲置的卡：** `gpu` 未设置且可见更多卡时，每个模型在启动时警告一次（`GPU 1 (RTX 5060 Ti) unused; to use
  more cards set gpu (0,1 or all) and gpu-mode`），CLI、服务器与 bench 都是如此。这是警告，不是错误。
  点名一张卡（`gpu 0`）是选择，不打印任何东西。

```
gpus: peer; RTX 5090 (nvidia-smi 0) main, share 0.80; RTX 5060 Ti (nvidia-smi 1) peer, share 0.20 (bandwidth)
```

启动在加载前打印这一行，加载后打印每张卡的部分。`--gpu-plan` 把选择打印为 JSON，带模式与份额，
并在不加载模型的情况下检查模型的模式。

## 模式

- **peer：**主卡运行每一层并解码；其他卡帮忙。它们做什么取决于模型：持有并计算混合专家的专家、
  读长提示词的最后几层，或两者。
- **split：**层按顺序在卡之间划分；每张卡持有它那些层的权重以及它们的 KV 缓存与递推状态，一个
  窗口或提示词 chunk 从一张卡跨到下一张。切口跟随份额。
- **tensor：**每一层都跨卡拆分。名字保留；没有模型运行它。

| 模型 | peer | split | tensor |
| --- | --- | --- | --- |
| [Qwen3.8-Flash-Next](../models/qwen38-flash-next.md#内存) | 至多 4 卡：专家与提示词层 | 至多 8 卡 | 拒绝 |
| [DeepSeek-V4.1-Flash](../models/deepseek41.md#卡) | 至多 5 卡：专家、每卡一个层块 | 2 卡 | 拒绝 |
| [Hy4-flash](../models/hy4-flash.md#卡) | 至多 4 卡：专家、每卡一个层块 | 2 卡：切口以上的层，其余连 head | 拒绝 |
| [Qwen3.8-27B](../models/qwen38-27b.md#卡) | 2 卡：长提示词的最后几层 | 至多 8 卡 | 拒绝 |
| [Inkling 2 Mini](../models/inkling2.md#两张卡) | 2 卡：从主卡溢出的专家 | 2 卡 | 拒绝 |
| [ERNIE-5.5-Flash](../models/ernie55.md#卡) | 至多 4 卡：专家、每卡一个层块 | 2 卡 | 拒绝 |
| [GLM-5.3-Flash](../models/glm-5-3-flash/two-cards.md) | 2 卡：专家、按 peer 的空间定大小的层块；sm_89 peer 配 `-DPEER_ADA=ON` | 拒绝 | 拒绝 |

模型拒绝的模式是一个点名它能运行的模式的错误，例如 `gpu-mode split: DeepSeek-V4.1-Flash does not run it; it runs
peer`。多于一个模式接受的最大卡数会被拒绝，并给出它能接受的最大数。一次运行一个模式。

## 请求池化

用 `basalt serve --gpu 0,1 --gpu-mode pool`，服务器为每张选定的卡运行一个单 GPU 引擎。配置文件里
在模型条目中设 `"gpu": "0,1", "gpu-mode": "pool"`。`gpu: all` 使用每一块可见的卡。每张卡需要放得下
它自己的模型与 KV 缓存的空间。`parallel` 与 `max-running` 等槽位上限按每个副本生效。pool 模式没有
`gpu-share` 设置。

客户端对所有请求使用同一个模型别名。没有亲和性时，服务器把每个请求发给未完成请求最少的副本。会话
ID 让对话留在上一次服务它的副本上。没有会话 ID 时，服务器偏好最近看到的提示词前缀最长的副本。当
被偏好的副本的未完成请求比最闲的副本多至少两个时，两种偏好都让位。每个响应都在一块 GPU 上生成，
所以更高的吞吐来自并发请求。`/metrics` 报告聚合生成速率与每个副本的 GPU 与状态。路由器切换到另一个
已配置的模型时，它等待每个副本上的请求全部结束。

## 份额

份额被归一化为总和 1，并在运行期间保持固定。份额划分什么取决于模式：

| 模式、部分 | 份额划分什么 | 没有 `gpu-share` 时的默认 |
| --- | --- | --- |
| split | 每张卡的字节：它那些层的权重，加它们在上下文与槽位下的 KV 与状态，以及卡持有的与它的层无关的东西；切口是最接近份额的层边界。没有 `gpu-share` 时，装不下的部分把层移到有空间的卡上。有 `gpu-share` 时，装不下的部分被拒绝 | 启动时的空闲 VRAM |
| peer、专家 | 主卡不持有的专家，按最热优先分发给 peer；主卡最先装满 | peer 的空闲 VRAM |
| peer、提示词层 | 长提示词一个 chunk 的层：主卡读第一部分，每张卡按份额读下一部分 | 内存带宽 |
| peer、主卡的热份额 | 只在给出 `gpu-share` 时：Flash-Next 按份额在最热的专家上于主卡与 peer 之间交错 | 关：主卡保留最热的 |

仍装不进它卡的部分被拒绝，带它的数字（它需要什么、空闲的是什么）；调低那张卡的 `gpu-share`、
`max-context` 或 `max-running`。已经装得下的 split 切口保持为每个字节的份额。没有 `gpu-share` 时，
装不下的切口先把层移到有空间的卡上，然后再拒绝。会什么都没有的 peer（主卡持有每一个专家，或它的
空间没了）也被拒绝，带 `use gpu 0`。

## Peer 模式

- **专家（Flash-Next、DeepSeek、Hy4-flash、Inkling、ERNIE-5.5、GLM-5.3-Flash）。**每个 peer 持有主卡不
  持有的专家，在每个 decode 窗口计算它们的行，并像主卡的缓存一样跟随会话。这些行就是主卡 kernel 的
  行，所以专家坐在哪里不改变它们。Flash-Next 与 Inkling 一个一个分发专家，最热优先；DeepSeek、
  Hy4-flash、ERNIE-5.5 与 GLM-5.3-Flash 给每个 peer 一块连续的层，按它的空间定大小——对单个 GLM peer
  来说那就是整个模型，按它的 VRAM 付得起的数量持有每一层的专家（`expert homes of 288 per layer: main card 0,
  second card 49, RAM 239`）。
- **提示词行。**peer 还计算它的专家在每个提示词 chunk 中的份额：与主卡一样快时是任意 chunk，更慢的卡
  上是 2,559 行以内的 chunk（更慢的卡让更长的块付出比它替主卡链路省下的专家更多的代价）。会话不读
  提示词阶段的模型没有份额可拿，它的 peer 只计算专家行——GLM-5.3-Flash 就是那个模型，它根本不要任何
  提示词暂存缓冲。Inkling 用共享的 `peer_take` 价格为每层的承担定价。加载时，一个估计的行分布决定
  peer prefill arena 持有主机副本的层（加载时填充）；提示词时，一个 chunk 的承担由该 chunk 真实的路由行
  算出，第二张卡计算该层行的那一份；主卡运行其余（层被持有时从溢出 arena，否则从它自己的副本）。arena
  只为第二张卡的主机链路是两条中更慢的、且 arena 的未来明显更快的层取得；拒绝的层像没有它时一样跨到
  第二张卡。第二张卡的提示词 lane 与它的锁页行缓冲在第一个需要非零份额的读取的第一层打开一次，并在
  其后的每一次读取中保持打开，直到提示词路径拆除；份额全为零的读取从不打开它们。如果某个 arena 未覆盖
  的层无法打开 lane，整个提示词读取失败（一条带原因的 `basalt::log::warn` 行是操作者的线索）——大提示词
  可能因一张没有空间的卡而失败，而不是跑得更慢。
- **提示词层（Flash-Next、Qwen3.8-27B）。**当没有其他会话在解码时，长的新增提示词部分作为卡之上的流水线
  读取：主卡读一个 chunk 的最前几层并交出去，peer 在前面的卡读下一个 chunk 时读接下来的层，主卡整读最后
  一个 chunk。decode 从不使用阶段。
  - Flash-Next 的切口来自层 2 到最后的份额。两张卡且没有 `gpu-share` 时，份额的切口是阶段读取的最多层：
    每次长读取后，当阶段是流水线的长板时切口向主卡移动（一行 `prompt split:` 会说明），所以比它的内存
    带宽所暗示的更慢的卡不会拖住读取。给出的 `gpu-share` 被原样保留。短于一个 chunk 的部分、4,096 个
    token 以下的 chunk、短到在更慢 peer 上只走路由的 chunk，以及其他槽位解码时到达的提示词，都留在主卡。
  - peer 的权重、提示词状态与缓冲在读取期间放入它那层的最后几个槽位，所以在提示词之外 decode 不变。
  - 加载的控制向量被复制到每一张阶段卡。
- **按操作的拆分（Flash-Next）。**内存快于主卡的 peer 拿走每个 GDN mixer 与 head 的一份
  （[两块卡上的 GDN 拆分](../precision/qwen38-flash-next.md#两卡之间的-gdn-切分)）。
- **调优：**`peer-reserve-mib`（默认 600）是 peer 在它的专家与提示词缓冲之外留空的 VRAM；
  `peer-exclusive` 在 RAM 紧张时让 peer 的专家不进 RAM；`gpu 0` 让一切留在主卡。

peer 做什么与不做什么：

- **Qwen3.8-27B：**长 prefill 比单卡读得快；decode 留在主卡。
- **Inkling 2 Mini：**只有专家溢出到主卡弹性副本覆盖之外时 peer 才帮忙。默认设置下一张卡最快，主卡持有
  每一个专家时 peer 被拒绝（[Inkling](../models/inkling2.md#两张卡)）。
- **GLM-5.3-Flash：**在困惑度门槛的真实文本上，一块 GeForce RTX 4070 Ti SUPER peer 拿走了主层级 51.6% 的
  专家查找，并把门槛跑快 28%（422.4 对 586.5 s），困惑度在该层级自身两次运行之间的带内——5.5328 对
  5.5217，而同一批行的两次单卡运行在 92.55% 的挑选上一致。没有任何固定，这正是用户运行的：`basalt-bench`
  在交替臂的两个 1,200-token fixture 上读出 `conv` 上 15.2 对 **20.1** tok/s、`prose` 上 16.8 对 **23.2**
  （+32% 与 +38%），peer 从主机的路径上拿走 48% 的查找。层级冻结（peer 只计算它持有的专家）时，一次
  decode 运行快 12.5%——冻结臂把 peer 低估 3 倍（[GLM-5.3-Flash](../models/glm-5-3-flash/two-cards.md)）。
- **舍入：**peer 的提示词读取与单卡的不同只在求和顺序的舍入，与专家求和的任何重排相同。
  `--diag-main-card-bits` 让 Flash-Next 的其他卡计算主卡的位，这时提示词阶段逐位
  （[诊断](diagnostics.md)）。

## Split 模式

每张卡依次运行一块层，窗口交接给下一张卡一次。切口在启动时、放置任何权重之前按份额做出；每张卡只持有
自己那些层的稠密权重，它剩下的 VRAM 给那个模型的专家或缓存。

- **Flash-Next：**没有卡持有的专家从所有阶段共享的一份 pinned RAM 副本读取，每张卡的自适应换入换出留在
  它自己的层内。两张卡、一个服务器加 drafter、一次一个会话时，split 让相邻窗口重叠：第一张卡以"K 被
  整体接受"的猜测开始窗口 K+1，而第二张卡仍在校验 K；猜测失败就把第一张卡的状态放回去并重跑该窗口，
  所以两种情况的文本相同（每个请求打印 `pipelined windows: N launched, M held`）。
- **Hy4-flash：**两张卡把层（稠密权重、KV 缓存、每卡一个专家层）划在一池共享的 CPU 专家之上，多个槽位
  时也一样。在两块等大小等速度的较小卡上（比如两块 16 GB Blackwell 卡），split 提高每层的专家 VRAM
  驻留并可能在 decode 上赢过 `peer`；在强不对称的组合上（比如 32 GB 主卡配 16 GB 第二卡）或一张卡已
  持有大部分专家时，`peer`（或单卡）保持更快，因为更慢的卡给 split 定速
  （[Hy4-flash](../models/hy4-flash.md#卡)）。
- **Qwen3.8-27B：**输出逐位只属于主卡（[27B](../models/qwen38-27b.md#卡)）。
- **Inkling 2 Mini：**split 在它卡上持有它那些层的每一个专家；在一张卡持有或复制回它的专家的上下文里，
  它比单卡慢（[Inkling](../models/inkling2.md#两张卡)）。
- split 每次跨越花费一个窗口的固定部分：把它用于装不下一张卡的模型或上下文（或 Hy4-flash 在两块对称的
  16 GB 卡上），一张卡大得多或快得多的场合用 peer。

## 两张 16 GB 卡

两张 16 GB 的卡（比如两块 RTX 5080）上 `gpu "0,1"` 配 `gpu-mode "peer"`：每张卡用它的 VRAM 剩下的空间
持有专家。引擎给第二张卡定容时，为它的提示词缓冲留出空间（约 200 MiB，算出来的）再多留
`peer-reserve-mib`（默认 600 MiB，至少 128）。如果启动打印 `prefill peer: the peer's buffers do not fit`，
就调高 `peer-reserve-mib`（可能有显示器或其他程序在用那张卡），它的专家按相同数量缩小。`peer GPU 1: N
experts` 说明它持有多少。Hy4-flash 在两块等大的 16 GB Blackwell 卡上，`gpu-mode "split"` 是另一种选择，
它把层的稠密/KV 占用与专家层都拆在两张卡上。

## 较旧的 peer 卡

一种更旧的架构可以为 peer 的 kernel 构建：sm_89（Ada），配一块 sm_120 主卡，用 `-DPEER_ADA=ON` 构建标志
（默认关闭以压低构建时间）。没有它，或任何更旧的 pre-Blackwell 卡，都会在启动时被拒绝。这样的 peer
做什么：

- 它用标准 CUDA kernel（Q8_1/Q2_0、NVFP4 与 GGUF i-quant 行，dp4a 算术）持有专家并计算它们的行，decode
  窗口与提示词的专家块里都一样。它的行经主机到达主卡：没有消费级卡能读另一张卡的显存，层级把它们散入
  主卡已经在读的 pinned 块。暂存提示词的模型让 peer 也读它的专家在一个提示词 chunk 中的份额，按更慢卡
  的规则（2,559 行以内的 chunk）；不声明提示词 chunk 的模型不给它的 peer 暂存缓冲。
- 它不运行主卡的工作：稠密权重、KV 缓存、drafter、TMA 与 FP4 tensor-core 专家 kernel 留在 Blackwell 卡
  上。Flash-Next 与 Hy4-flash 的 NVFP4 专家经整数 NVFP4 行（`mmq_nvfp4` 的每 16 缩放点积）在 peer 上
  运行；其他模型的 NVFP4 专家只在主卡。从 1,024 行起 Flash-Next 的主卡经 FP4 tensor core 读它的 NVFP4
  专家，所以在它旁边 peer 的份额更早绑定一个 chunk：Flash-Next 的 peer 接受至多 767 行的 NVFP4 chunk
  （RTX 5090 配 RTX 4080 peer：512 行时 x1.36；2,559 行时该份额在 1,000 行是 x0.85、2,048 行是 x0.69）。
- Flash-Next 的两阶段验证头给 peer 它那份词表（`q80p_vhead`），像在 sm_120 peer 上一样。
- Flash-Next、GLM-5.3-Flash、DeepSeek 与 Hy4-flash 接受 sm_89 peer（DeepSeek 与 Hy4-flash 也把它们的提示词
  份额激活暂存在那里）；27B 与 Inkling 拒绝这块卡（`gpu-mode peer: GPU 1 (RTX 4060 Ti) is sm_89;
  Qwen3.8-27B runs peer on sm_120 cards`）。split 与 tensor 需要 sm_120 卡（`gpu-mode split: GPU 1 (RTX 4060 Ti)
  is sm_89; split and tensor run on sm_120 cards`）。

三张及以上卡属于社区测试范围：这里的路径在两张卡上验证过。来自三张或四张卡的机器的报告很受欢迎
（[社区](../community.md)）。
