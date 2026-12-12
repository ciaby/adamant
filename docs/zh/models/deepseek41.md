# DeepSeek-V4.1-Flash

[English](../../models/deepseek41.md)

用与任何模型相同的命令运行：`basalt serve PACK`。它支持什么：[模型](index.md)。舍入与质量：[精度](../precision/deepseek41.md)。

## Pack

位于 [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) 上的 pack，由 Unsloth 的 GGUF 构建：
`DeepSeek-V4.1-Flash-1017-UD-IQ1_M`（约 260 GB）与 `-UD-IQ2_XXS`（约 285 GB，更接近 BF16，专家溢出到磁盘时更慢）。
它的布局与 DSpark section：[模型文件](../model-file/deepseek.md#deepseek-pack)。

Unsloth 的 `-UD-Q2_K_XL`（约 343 GB，MXFP4 与 IQ3_S down 专家，Q5_K Engram 表）没有发布的 pack；它从 GGUF 转换，
最接近 BF16（[精度](../precision/deepseek41.md#对照-bf16-参考)）：

```sh
python3 tools/convert/convert.py --gguf DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL-00001-of-00007.gguf --dspark DRAFTER.gguf \
    --out DeepSeek-V4.1-Flash-1017-UD-Q2_K_XL.basalt
```

NVFP4 pack `DeepSeek-V4.1-Flash-1017-NVFP4`（约 428 GB）由 NVIDIA 的 NVFP4 检查点构建：NVFP4 路由专家，
FP8 投影作为 Q8_0，MXFP4 Engram 表（UD 套的 Engram 可以是 IQ4_NL、Q5_K、Q6_K、MXFP4 或 MXFP8；
[做法](../model-file/deepseek.md#deepseek-nvfp4-pack)）。它面向 RAM 装得下它大部分专家的机器（约 320 GB 或更多）；更少时，
大部分专家从 SSD 读取，decode 很慢（专家 172.8 GiB 在 SSD 上、RAM 121 GiB、400 W + 180 W 时 2.8 tok/s）。

### 社区 STQ pack

STQ-Trellis（`PAIR1`、`experts.layout` v8）pack 把每个路由专家单独量化在 1.50 到 4.00 bpw 之间，同时保留 Q8_0 主干、
Q6_K 输出头、Q5_K Engram 表（从磁盘读取）、Q8_0 DSpark drafter 与视觉 projector。发布在
[Hugging Face](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt)
（[精度](../precision/deepseek41.md#各阶段的舍入)）：

| pack | 路由专家平均 bpw | 磁盘 | 加载（RAM + VRAM） | 系统 RAM |
|---|---:|---:|---:|---|
| `DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt` | 1.75 | 254.1 GiB | 121.0 GiB | 128 到 192 GB |
| `DeepSeek-V4.1-Flash-1017-STQ-FullLoopCoda.basalt` | 2.14 | 278.7 GiB | 145.6 GiB | 192 GB |

在一张 GPU 或两张 GPU 的 `split` 模式上运行（`--gpu-mode peer` 目前在加载前被拒绝；peer 支持随后跟进）：

```sh
bin/basalt serve DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt
bin/basalt serve DeepSeek-V4.1-Flash-1017-STQ-1.75bpw-Q8Trunk.basalt --gpu 0,1 --gpu-mode split
```

## 内存

- **启动：** 专家按路由顺序分发，每次启动加载一次，一张卡与两张卡的方式相同。peer 卡（[卡](#卡)）持有别处
  都没有的专家。RAM 装不下其余专家时，主卡也持有路由最多的那些（home，定大到足以在完整上下文的提示词期间
  留住）；然后是 RAM，路由多的在前；其余由 CPU 从 pack 读取。RAM 全部装下时，主卡的槽位改为复制 RAM 层的
  head。无论哪种，主卡都用副本填满其余内存，直到一个短提示词所需为止。启动行
  `expert homes of 384 per layer: ...` 给出划分。
- **RAM：** 检查点块（`--prompt-cache` 加每槽位 1 个，每个约 3 MB）在启动时以页锁定方式分配，另有一个同样
  大小的备用 VRAM 缓冲，都在 RAM 层定大小之前。提示词路径的主机缓冲也在启动时、RAM 层之前分配：文件读取的
  页锁定环（仅当专家可以留在文件里时，至多 240 个专家）、短读取的暂存、peer 卡的提示词行，以及一个 chunk 的
  Engram 读取。一张图解码后的像素与 patch 行是普通内存，在请求的图片被读取时增长，读完后释放（最大的一张图
  占几百 MiB）；`--vision dynamic` 静息时不为图片持有任何东西，所以 RAM 层、home 与副本的规划与
  `--vision off` 完全相同。层随后在驱动对其页锁定页的跟踪之外留出 `--ram-reserve-mib`
  （`RAM floor X GiB of N GiB free`）。N 不够时会把每层 N 个专家放进文件里，并给出一条点名要释放的 RAM 的警告。
- **Engram 表：** 默认从 pack 按行读取（`--ple-io direct`），所以它自身不占 RAM；`--ple-io ram`
  在专家层定大小之前预留它的 RAM，然后把表顺序暂存进 2 MiB 对齐的匿名内存（经 `MADV_HUGEPAGE` 的
  hugetlb / 透明巨页，在支持处不带缓冲读取），专家加载后把它锁定在 RAM 里，匿名分配失败时回退到只读文件映射。
- **槽位跟随路由：** 一直未命中的专家取最久未用的槽位，两张卡上都是如此。
- **学到的放置：** `--expert-profile-save FILE`（服务运行时）在退出时与每 `--expert-profile-save-every` 分钟
  （默认 10，`0`：只在退出时）把这次运行学到的放置写入 `FILE`；之后的启动只要 `FILE` 存在就据它放置，格式与
  `data/profiles` 相同——其他模型的文件会因形状不符被拒，此时启动改用引擎自带的 profile 并给出警告。排名先列
  层当前放在 VRAM 里的专家，其次按层为选择被替换专家而计的查找计数（每个提示词重新开始，每 256 个 token 减半），
  最后按启动所依据的 profile 里的顺序。放置决定每个专家由 GPU 还是 CPU 计算，两者的舍入不同，所以学到的放置
  不会给出与启动所依据的 profile 相同的 token。
- **留在文件里的专家：** 专家留在文件里时，RAM 层也是它的缓存。路由到文件专家的 decode 步把它整块读进该层
  最久未用的锁定专家的位置，绕过 OS 文件缓存，同时 CPU 计算已在 RAM 里的专家；随后 CPU 计算读进来的那些。
  CPU 持续计算的锁定专家占一个 VRAM 槽位。`TIER final: N experts read into the RAM tier` 在退出时统计这些读取。
- **上下文：** `--max-context` 从 1,024 到 pack 的 1,048,576，默认 8,192。缓存随位置增长（短聊天映射
  几 MiB，1M 上下文约 0.97 GiB）进入层留下的空闲内存。超过最大值、或缓存需要超过一半空闲内存的值会被拒绝；
  四分之一或以上给出一条警告。
- **VRAM：** 层在启动时定一次大小，服务期间不再变化：提示词在这个总量内借槽位，并原数归还。`--expert-cache`
  是按所有层的总数（除以层数）：精确兑现，否则启动被拒绝并给出一行（装得下的量、空闲 VRAM、保留量）；
  `auto` 取装得下的量。`--vram-reserve-mib` 或 `POST /v1/vram` 设定保持空闲的量，并从当时的空闲内存再规划
  一次大小。缓存、提示词与图像先取层的副本（home 不动），并把它们的 chunk 减半以装进保留量之上。
  `--vision dynamic` 静息时不占卡上内存：请求的图片从 home 旁边层的副本借编码器的权重与工作缓冲（副本装不下时
  动用全部副本），图片读取后层收回并重新填满。pack 带 projector 时，无论视觉开关，home 旁边都留出 1.5 GiB
  空闲，所以两种情况的规划相同。
- **缓存精度：** `--kv fp8`（默认）按模型的参考方式舍入后存储缓存，每个位置 920 字节；`--kv fp16` 保留未舍入的
  值，每个位置 3,200 字节（1M 上下文约 3.2 GiB）。[精度](../precision/deepseek41.md#各阶段的舍入)
- **拒绝的标志：** `--rope-*`、`--yarn-*`（YaRN 是模型的一部分）。

## 卡

`gpu` 命名卡，`gpu-mode` 决定它们做什么（[GPU](../configuration/gpus.md)）；`"gpu": "0,1", "gpu-mode": "peer"`，
或 `"gpu": "all"`。模型在至多五张卡上运行 `peer`（主卡加四个 peer），两张卡上运行 `split`；`tensor` 被拒绝，
并列出它运行的模式。

- **Peer：** 主卡之后的每张卡持有一段连续层的第二卡专家，各段按每张卡的空闲内存（或由 `gpu-share`）定大小，
  使每层保持相同数量的 peer 槽位。将一无所持有的 peer 会被拒绝。peer 在每个 decode 窗口计算它的专家，并分担
  每个提示词 chunk 的份额。sm_89 的 peer 在 `-DPEER_ADA=ON` 构建中可用（[较旧的 peer 卡](../configuration/gpus.md#较旧的-peer-卡)）。
  最适合强烈不对称的组合（如大主卡配较小/较慢的 peer）或三到五张卡。
- **Split：** 两卡层拆分：第一张卡运行嵌入、视觉与层 `0..cut-1`，第二张运行层 `cut..39` 以及输出头与采样；
  每张卡在一个共享 CPU 专家池上运行自己的专家层，DSpark drafter 动态放在内存更均衡的那张卡上（目标特征跨切点
  异步流式传输）。切点由缓存所属层边界上的实时空闲 VRAM 自动选出。最适合两张对称的较小卡（如两张 16 GB 卡），
  此时拆分稠密权重与 KV 缓存提高两张卡每层的 VRAM 驻留；强烈不对称的组合中 `peer` 更快，因为较慢的卡为其层
  定步调。
- **质量：** 与单卡相比，peer 在 CPU 对 GPU 的专家舍入上不同（在参考自己的选择上 KLD 0.01，BF16 KLD 关卡
  0.2805 对 0.2794）；层级冻结时文本相同。

## 长提示词

- chunk 为 16,384 个 token，为装进内存逐次减半至 256。
- 超过 2,048 个 token 的读取交回主卡在短提示词工作区之外持有的副本；从 4,096 个 token 起，没有 home 的主卡
  交回它的全部槽位。之后相同数量的槽位重新打开、为空，并按路由顺序重新填充；如果卡已装不下它们，那是错误，
  而不是更小的层。
- 有 peer 卡时，chunk 的每一层分割它的专家：持有该层的卡计算自己的专家和一部分 RAM 专家（经它自己的 PCIe
  链路读取），主卡计算其余；份额由每张卡的链路与 SM 时钟定价。每张 peer 卡的提示词缓冲先从它自己的内存划出，
  然后才给它的槽位定大小。
- 在 `--gpu A,B --gpu-mode split` 下，至少 128 个 token 的提示词自动打开临时的 split 模式 `PeerShare` 助手，
  借用空闲的伙伴 GPU（`2048` 行 / 3 缓冲，空闲 VRAM 紧张时回退到 `1024` 行 / 2 缓冲或关闭），并在提示词结束时
  关闭，使 decode 保有全部 VRAM。不需要额外标志。prefill 收益随主机 DRAM 与 PCIe 带宽伸缩：多通道工作站上最大
  （四通道或八通道 DDR5、双 x16 PCIe 链路与充裕的 VRAM 余地），双通道桌面系统或 x8+x8 拆分拓扑上较小——那里
  主机 RAM 或共享 PCIe root 带宽限制并发的专家流式传输。
- 短提示词与不足 48 个 token 的 chunk 尾部经由批处理 decode 窗口在热的 VRAM 专家层旁边运行，不借出它
  （`lends=0`），避免短的多轮或 agentic 追问上的层逐出与重填开销。
- `--no-prompt-skip` 让每一行穿过每一层。没有它时，距读取末端超过 2,668 个位置的行在第 20 层停下（数学相同；
  舍入不同；[精度](../precision/deepseek41.md#提示词跳过)）。
- 以保留的 token（或检查点）开始的下一轮只读新的尾部。`done` 行中的 `pp=N/Mc` 显示保留了多少 token。

## Drafting

pack 带 DSpark drafter 时开启。一次 block 过程至多起草 5 个 token，并给出每个的接受机会。在无 seed 的随机采样下
（`temperature > 0`、`top_k <= 64`），drafter 从它自己的提议分布随机抽取草稿，并用对目标 logits 的无损拒绝采样
校验，在采样的散文与对话上提高接受率而不改变输出分布；带 seed 与贪心运行使用确定性的 argmax 起草。每个窗口取
划得来的草稿：在 1 到 6 行的窗口中，取每毫秒期望 token 最多的那个，由这些机会（按该机会的草稿被接受的频率
校准）与本机为每种窗口大小测出的轮次时间得出（`include/basalt/spec/draft_policy.hpp`）。block 至多比上一个窗口
多用一个 token 起草，且至少 2 个。`--spec N` 给窗口封顶（默认 6：最后接受的 token 加整个 block；至多 8）。
`--spec 0` 关闭它。每个 drafter 阶段保留它路由最多的 32 个专家（`--draft-experts`，默认 32；64、96、128 或 0
为全部），按 `data/profiles/deepseek41-dspark-3x128.prof` 排名，自带更少路由专家的 pack 用同一个文件。启动行：

```
basalt deepseek41: drafter on GPU 0: 2.41 GiB, 32 of 128 experts per stage, windows of at most 6 tokens (--spec 0: off)
```

### 代价

在 UD-IQ1_M pack 上测得，400 W + 180 W，RAM 121 GiB，`--pool-workers 8`：

- 每阶段 32 个专家时 drafter 占主卡 2.41 GiB，全部 128 个时占 7.47 GiB（这让每层 28 到 29 个专家留在文件里）。
  一个 block 耗时 1.4 ms。
- 贪心，800 个 token，冷启动，tok/s（每窗口 token 数）：

| | 代码 | 对话 | 散文 |
|---|---|---|---|
| 纯解码 | 62.2 | 64.7 | 65.2 |
| `--spec 3`，32 个专家 | 82.6 (2.64) | 78.1 (2.26) | 69.6 (1.96) |
| `--spec 3`，全部 128 个 | 56.4 (2.69) | | 51.8 (1.89) |

- 长对话（125 到 141K token，思考与工具，temperature 1，首轮之后的轮次）：纯解码 62.15 tok/s，`--spec 3` 带
  32 个专家 63.15。
- **哪里划得来：** 代码与结构化输出。temperature 1 的长散文上大致持平。

## 并行槽位

槽位经由共享批处理驱动共享一个 decode 流（[批处理](../architecture/batching/index.md)），与所有模型一样：一轮把忙碌
槽位的窗口作为一个至多 64 行的批运行，每个槽位的窗口至多 8 行。注意力的投影（窗口 latent、query 路径、分组输出）
对每一行运行一次，每个槽位的环、压缩器、indexer 与稀疏注意力在它自己的会话上；批的路由专家是一次查找，每个不同
的专家在路由到它的行上计算一次。有损路由标志对批的行的路由与对单个窗口相同。每个槽位像单流一样起草，从 drafter
在它自己会话上的窗口行，引擎只在测得每毫秒更多 token 的轮次保留草稿（`measured_rounds`）：宽窗口的代价是它未命中
专家的字节，所以槽位多起来后草稿很少划得来。槽位共享一个 drafter。

一次运行一个请求，除非 `--max-running N` 要求至多 64 个槽位，一张卡或两张卡都一样。空闲槽位不花什么：它的环、
压缩器状态、logits 与 drafter 行是卡的 KV pool 中的一段，随它的第一个位置映射，压缩缓存随会话增长从同一个池出来；
专家层按一个完整上下文的会话定大小，与单槽位时一样。槽位的提示词以规范网格的 4,096 token chunk 读取，其他槽位的
窗口在它们之间（[连续批处理](../architecture/continuous.md#ram-中的专家)）。专家在 RAM 里时，批的行触及的专家与单槽位窗口不同，
所以一个请求的 token 单独与按批不一定相同。

## 有损标志

默认关闭。`--route-prior` 与 `--route-tail-skip` 改变输出，各自在启动警告中点名。它们在每个 MoE 模型上做什么：
[质量](../precision/quality.md#有损路由标志)；在这里代价与收益：[精度](../precision/deepseek41.md#有损路由标志)。没有它们时，输出仍取决于
哪些专家驻留，所以不同的 RAM 层大小可能改变文本（[精度](../precision/deepseek41.md#专家与放置)）。

## 限制

- **双卡空闲睡眠**（peer 模式）只在 GPU 状态装进空闲 RAM 且还剩 8 GiB 时发生。在 RAM 121 GiB 上，两张卡持有
  38 GiB GPU 状态对 21 GiB 空闲，所以模型保持清醒。单卡 1.9 s 入睡。
- **未测量：** 磁盘层恢复的漂移，以及更大机器上的第二卡睡眠。