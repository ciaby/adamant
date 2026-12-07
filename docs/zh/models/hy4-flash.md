# Hy4-flash

[English](../../models/hy4-flash.md)

腾讯的 Hy4-flash（`tencent/Hy4-flash`）。用与任何模型相同的命令运行：`basalt serve PACK`。它支持什么：
[模型](index.md)。舍入与质量：[精度](../precision/hy4-flash.md)。

## Pack

pack 是 `Hy4-flash-NVFP4.basalt`（158.7 GB），由腾讯的 BF16 检查点（Tencent Hy License 1.0）构建，带视觉
projector 与 DFly2 drafter：

- 路由专家：NVFP4，从 BF16 一次性舍入（83.6 GB）。
- 注意力、latent、共享专家、稠密 FFN、Engram 与 indexer 投影以及 token 嵌入：BF16 值的 Q8_0。
- 输出头：文件里为 BF16；引擎加载时把它舍入到 Q8_0。norm、超连接、router 与偏置：按存储的 F32。
- Engram 表：E4M3 码，每值一个字节，从 BF16 一次性舍入（63.4 GB）。它留在文件里并按行读取。
- 视觉 projector（BF16，1.0 GB）与 drafter（文件里为 BF16，1.7 GB），整体。

从 [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) 下载
（`hf download jesdga/Hy4-flash-Basalt Hy4-flash-NVFP4.basalt --local-dir models`），或自己构建同一个文件：
[模型文件](../model-file/hy4-flash.md#hy4-flash-nvfp4-pack)。由 AngelSlim 的 Q4_K_M GGUF 转换的测试 pack 也可以
（[模型文件](../model-file/hy4-flash.md#hy4-flash-test-pack)）。

### 社区混合 pack

直接由腾讯的 BF16 检查点构建的三个确定性、未校准的混合 pack 把最敏感的 25 个 MoE 层（`L01..08`、`L17..33`）
保持在比 16 个较不敏感的层（`L09..16`、`L34..41`）更高的精度。三者都保持相同的 Q8_0 稠密权重、E4M3 Engram 表
（文件里 59.0 GiB，不在加载的 RAM 里）、BF16 head、视觉 projector 与 DFly2 drafter。精度数字：
[精度](../precision/hy4-flash.md#混合-k-quant-packs)。

| Pack | 敏感 25L / 其他 16L | 磁盘 | 加载的 RAM（+ 约 7.2 GiB GPU） | 系统 RAM |
|---|---|---:|---:|---|
| [25L-Q6_K / 16L-NVFP4](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q6_K-NVFP4-Basalt) | Q6_K / NVFP4 | 169.6 GiB | 100.0 GiB（共 107.2） | 192 GB（128 GB 紧张） |
| [25L-Q5_K / 16L-Q4_K-Q5_K](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q5_K-Q4_K-Basalt) | Q5_K / Q4_K gate+up、Q5_K down | 159.7 GiB | 91.0 GiB（共 98.2） | 128 到 192 GB |
| 官方 [Hy4-flash-NVFP4](https://huggingface.co/jesdga/Hy4-flash-Basalt) | NVFP4 / NVFP4 | 147.8 GiB | 77.8 GiB（共 85.4） | 128 GB（96 GB 紧张） |
| [25L-Q4_K / 16L-Q3_K](https://huggingface.co/florian862-art/Hy4-flash-Hybrid-Q4_K-Q3_K-Basalt) | Q4_K / Q3_K | 139.7 GiB | 71.0 GiB（共 78.2） | 96 GB（SSD 溢出或双 GPU `--peer-exclusive` 时 64 GB） |

## 架构

`hy4flash` 架构（代码在 `src/models/hy4flash`）：四条恒等超连接流上的 42 层。

- **注意力：** 一个共享 latent 上的 MLA。一个位置的缓存行是 576 个值（归一化的 512 值 latent 与 64 个加了 rope
  的值）；注意力有一个可学习的 sink 与一个 sigmoid 输出门。12 个稀疏层（0、1、5、9、……、41；32 头）保留每个
  位置的行，一个 indexer 为每行挑选它注意的 2,048 个位置：它每 4 个位置池化一个 key，保留最好的 511 组加上当前
  组。至多 2,048 个位置时它全部保留。30 个滑动窗口层（64 头）注意最近的 512 个位置。
- **MoE：** 第 0 层是稠密 FFN；第 1 到 41 层有 512 个路由专家（top 16）与一个共享专家。路由专家在一个 1,536 宽
  的 latent 里运行：层把它的输入投影到那里，专家的求和再投影回去，所以一个专家的三个矩阵是 1,536 x 1,536。
- **Engram：** 第 1、11、21 与 31 层加上一个哈希 n-gram 表的行，每 token 每层 16 行、每行 96 个值。

## 内存

- **专家：** 共享专家层，按 DeepSeek 的方式放置（[内存](deepseek41.md#内存)）：主卡持有路由最多的专家的副本，
  每张 peer 卡持有它自己的专家，系统 RAM 持有其余（路由专家共 77.8 GiB），由 CPU 在那里计算。启动行
  `expert homes of 512 per layer: ...` 给出划分。启动按随附的路由 profile
  `data/profiles/hy4flash-42x512.prof` 放置专家，所以启动后的第一个请求发现路由最多的那些驻留。早层路由得更广，
  得到主卡副本的更多（第 0 到 3 层约是均值的 1.4 倍，最安静的 0.73），总量相同。
- **RAM 之外的专家：** RAM 装不下每个专家时（启动警告 `N experts on SSD`），路由最少的留在 pack 里。decode 把
  token 路由到的那些读进 RAM 层并由 CPU 在那里计算；提示词 chunk 经两个 16 blob 的页锁定缓冲把它的文件专家直接
  读到卡上，一个缓冲填充时另一个的复制在运行。长提示词每个 chunk 重读它们，所以它比每个专家都在 RAM 里时读得慢。
- **副本按使用让位：** 赢得一个主卡槽位的专家取最久未查找其专家的那个槽位（每次查找都计，至多 15；计数每 256 个
  token 减半并随每个提示词重新开始），同级中最久未用的。每隔几个 token 复现的专家在一系列只来一次的专家中保住
  它的副本，较早话题的专家不会守住卡度过下一个话题。DeepSeek 的槽位只按时间让位。
- **卡：** 主卡持有稠密权重（带 Q8_0 head 共 6.76 GiB）、缓存与 drafter（0.87 GiB）；其他卡是 peer
  （[卡](#卡)）。
- **等待：** 当一个 decode 层的专家求和在等 CPU 的与 peer 的行时，主卡的内存在它自己的专家完成后就闲置。它随后
  把下一层的注意力门与输出乘积（最后一层之后是 head）读进它的 L2，至多 56 MB，行到位时停止；这些乘积随后读 L2
  而不是内存。
- **Engram 表：** 默认从 pack 按行读取（`--ple-io direct`），所以它自身不占 RAM；`--ple-io ram`
  在专家层定大小之前预留它的 RAM，然后把表顺序暂存进 2 MiB 对齐的匿名内存（经 `MADV_HUGEPAGE` 的
  hugetlb / 透明巨页，在支持处不带缓冲读取），专家加载后把它锁定在 RAM 里，匿名分配失败时回退到只读文件映射。
- **上下文：** `--max-context` 从 1,024 到 1,048,576，默认 8,192。12 个稀疏层保留每个位置的一行；窗口层的环
  不增长。
- **缓存精度：** `--kv fp16`（默认）以 fp16 保留行；`--kv fp8` 存 vLLM 的 656 字节 FP8 行
  （[精度](../precision/hy4-flash.md#注意力缓存)）。带池化的 indexer 键时，一个位置占：

  | | 每位置 | 128K | 256K | 1M |
  | --- | ---: | ---: | ---: | ---: |
  | `--kv fp16` | 14.6 KB | 1.8 GiB | 3.6 GiB | 14.3 GiB |
  | `--kv fp8` | 8.6 KB | 1.1 GiB | 2.1 GiB | 8.4 GiB |

- **KV pool：** 每个会话的缓存以及它槽位的环与 logits 随增长从每张卡的 KV pool 获得后端
  （[连续批处理](../architecture/continuous.md)）。池为一个完整 `--max-context` 的会话保留空间；专家层在缓存
  增长时给它们让出副本，空闲会话离开 VRAM 后收回空间。池无法为它的位置提供后端的提示词会被拒绝。
- **VRAM：** `--vram-reserve-mib` 与 `POST /v1/vram` 设定保持空闲的量，与 DeepSeek 相同。

## 卡

`gpu` 命名卡，`gpu-mode` 决定它们做什么（[GPU](../configuration/gpus.md)）：多卡机器上
`"gpu": "all", "gpu-mode": "peer"`。模型在至多四张卡上运行 `peer`（主卡加三个 peer），两张卡上运行 `split`；
`tensor` 被拒绝，并列出它运行的模式。

- **Peer：** 与 DeepSeek 相同的共享专家层：每个 peer 持有一段层的专家，按它的空闲内存（或由 `gpu-share`）定
  大小，在每个 decode 窗口计算它们并承担每个提示词 chunk 的份额。将一无所持有的 peer 会被拒绝。sm_89 的 peer
  在 `-DPEER_ADA=ON` 构建中可用（[较旧的 peer 卡](../configuration/gpus.md)）。最适合不对称的组合（如 32 GB
  主卡配 16 GB peer）或三到四张卡。
- **Split：** 两卡层拆分：第一张卡运行嵌入、视觉与层 `0..cut-1`，第二张运行层 `cut..41` 以及输出头、采样与
  DFly2 drafter；每张卡在一个共享 CPU 专家池上运行自己的专家层与它自己的 KV pool，槽位在两张卡上工作。自动切点
  按每个路由层在两张卡剩余专家 VRAM 中的份额加权，使两张卡的专家命中率均衡；起草时切点越过第 25 层会被拒绝
  （drafter 在第二张卡上读目标层 25..41）。最适合两张对称的较小 Blackwell 卡（如两张 16 GB 卡），此时拆分稠密
  权重、缓存与专家槽位把每层 VRAM 驻留提到 `peer` 之上；单张 32 GB 卡或强烈不对称的双 GPU 配置上，单 GPU 或
  `peer` 仍更快。

## 长提示词

- chunk 至多 16,384 个 token，为装进内存减半。chunk 内注意力以 2,048 行为步运行；窗口层的环与 indexer 的最近
  位置行以 256 行为一批取一个步的行，所以一个槽位的环保持小。
- 1,024 个 token 或以上的提示词只借它的缓冲与专家环所需的层槽位；环在一层计算时把下一层的专家复制到卡上。它
  留下的槽位保住它们的专家，下一轮找到它们。更短的提示词保住卡的槽位并把它的缓冲放在它们旁边；CPU 承担 8 行或
  更少的 RAM 专家。
- 有 peer 时，每个 chunk 的专家分在卡之间：peer 计算它自己的专家，以及它的链路定价较低的 RAM 专家。
- indexer 为每一行给每个池化 key 打分，所以它的代价随上下文增长。在 1,015,207 个 token、`--kv fp8` 下提示词在
  486 s 内读完（2,090 tok/s，两张卡都在默认功率上限），50% 处的一根针被找到。253,410 token 提示词的 10%、50%
  与 90% 处的针在任一缓存格式下都被找到。

## Drafting

pack 带 DFly2 drafter 时开启。一次 block 过程至多起草 5 个 token 并给出每个的接受机会，draft 策略按每毫秒期望
token 挑选窗口，与 DeepSeek 相同（`include/basalt/spec/draft_policy.hpp`）。head 一次运行一个草稿，每个草稿的机会
在它穿过词表行的过程之前，并在第一个没有窗口能容纳的草稿处停止。`--spec N` 给窗口封顶（默认 6：最后接受的 token
加整个 block）；`--spec 0` 关闭它。

drafter 是五个稠密 MLA 层，读目标层 25、29、33、37 与 41：每层注意该目标层的 indexer 选出的位置，在那层的缓存
里，所以它的代价不随上下文增长。它自己不保留缓存，目标校验每个草稿：输出是纯解码的
（[精度](../precision/hy4-flash.md#起草)）。它的投影在加载时舍入，注意力的门与输出以及 MLP 到 Q4_0，其余到 Q8_0。
它的草稿经每一行的 2-bit 副本（116 MB）从目标自己的 Q8_0 head 挑选：靠近副本最佳值的行被精确打分，如目标给它们
打分那样。它与任一 `--kv` 都工作。启动行：

```
basalt hy4flash: drafter: 5 layers reading target layers 25..41, 0.66 GiB on the GPU (Q8_0 and Q4_0 projections)
```

## 并行槽位

槽位来自 KV pool，至多 64 个（[连续批处理](../architecture/continuous.md)）；`--max-running N`（服务器的
`max-running`）给它们封顶。空闲槽位不持有什么：它的环、logits 与 drafter 随它的第一个位置生成，随它的最后一个
位置消失。忙碌的槽位在至多 64 行的批窗口里一起 decode，一个窗口的专家为它的所有行向层询问一次，所以一个专家的
权重为路由到它的每一行只读一次。提示词单独读取，其他槽位在它的 chunk 之间等待（它的 chunk 借出专家层与 CPU
池）。专家在 RAM 里时，一行的专家在批里可以在卡上运行、单独时在 CPU 上，所以一个请求的 token 单独与按批不保证
相同（与 DeepSeek 一样）。

## 图像

仅 `--vision dynamic`（[视觉](../running.md#视觉--vision)）。编码器（SigLIP2 派生的 ViT 与它的 projector，
928 MiB）在页锁定 RAM 里暂存一次；请求的图片在编码期间从专家层借主卡上的空间，层随后收回。一张图被缩放
（Pillow 的 bicubic，如 transformers 的处理器）到 4 到 4,096 个合并 token；长比宽高超过 200 倍以上的被拒绝。
它的行取三轴旋转位置，图片位置的 Engram 行被掩码。

## 聊天、思考与工具

- **模板：** pack 自己的 Jinja 模板。它的特殊 token 带后缀（腾讯发布里是 `:opensource`，AngelSlim 的是另一个），
  服务器从模板读取，所以停止 token、思考标签、工具标签与图像 token 跟随 pack。消息内部的 token 文本保持为文本。
- **思考：** `reasoning_effort` `none` 渲染 `no_think`（空的 `<think></think>`）；`low`、`medium` 与 `high` 渲染
  `high`；`max` 渲染 `max`；数字被拒绝。`chat_template_kwargs.preserve_reasoning` 是模板的
  `preserved_thinking`。思考预算用 `</think>` 收束思考。
- **工具：** 模型写
  `<tool_calls><tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call></tool_calls>`。每个值
  由请求的 schema 按该参数读取（允许字符串处为文本，其余为 JSON）；支持每轮多个调用。
- **采样：** pack 的默认值是 temperature 0.9、top_p 1.0、无 top_k；请求的字段优先。

## 有损标志

默认关闭。`--route-prior` 与 `--route-tail-skip` 改变输出，各自在启动警告中点名。它们在每个 MoE 模型上做什么：
[质量](../precision/quality.md)；在这里代价与收益：[精度](../precision/hy4-flash.md#有损路由标志)。没有它们时，输出仍取决于
哪些专家驻留，所以不同的层大小可能改变文本（[精度](../precision/hy4-flash.md#专家与放置)）。

## 限制

- 无视频。
- `split` 用两张卡；三张或四张卡用 `peer`。
- 非常长的提示词之后，主卡持有的专家槽位更少，因为缓存占了它们的空间：`--kv fp8` 下 1,015,207 个 token 之后每层
  129 个中的 75 个，对 253,410 之后的 114 到 122。decode 随后在 CPU 上计算更多专家。

## 速度

serve `bench.sh`（服务器第二轮），RTX 5090 400 W 加 RTX 5060 Ti 180 W，发布的 pack：

| | 结果 |
| --- | --- |
| Decode：对话、struct、散文 | 92.2、171.5、83.8 tok/s |
| 提示词读取 | 3,454 tok/s |