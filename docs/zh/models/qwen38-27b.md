# Qwen3.8-27B

[English](../../models/qwen38-27b.md)

一个稠密模型。用与任何模型相同的命令运行：`basalt serve PACK`。它支持什么：[模型](index.md)。舍入与质量：
[精度](../precision/qwen38-27b.md)。

## Pack

一个文件，来自 QUASAR 的量化感知 NVFP4 检查点
（[QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)，
Apache-2.0），带 DFlash 2 块 drafter
（[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)）：

- GDN、注意力与 MLP 投影：QUASAR 的 NVFP4 码与缩放，连同它们的 tensor 缩放逐位移动。
- GDN a 与 b 投影（各 48 行）：QUASAR 的 NVFP4 值一次性舍入到 BF16。
- 输出头：QUASAR 的 BF16 head 作为 FP8 行（E4M3 码，每行一个 FP32 缩放），由转换器一次性舍入。
- MTP 层与块 drafter：BF16 投影作为 Q8_0；加载时块 drafter 的投影舍入到 NVFP4（仅草稿：目标模型校验每个草稿）。
  视觉：按存储的 BF16 塔。
- BF16 token 嵌入留在页锁定 RAM（2.4 GiB）；其余都在主卡上（带块 drafter 16.0 GiB，不带 drafter 14.0 GiB）。

从 [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) 下载
（`hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models`），或自己构建同一个
文件：[模型文件](../model-file/qwen38-27b.md)。NVIDIA 的 NVFP4 检查点用同样的命令转换；各自对 BF16 的比较：
[精度](../precision/qwen38-27b.md)。

## 架构

`qwen35` 架构（Qwen3.5、3.6 与 3.8 稠密）：64 层，3 个门控 delta-net 层对 1 个门控注意力层，每者一个稠密
SwiGLU FFN，图像用交错的 M-RoPE。它运行在 Basalt 的共享稠密栈上（`src/dense`），该栈从 pack 读取每一个宽度；
GDN 与注意力 kernel 与 Flash-Next 共享。

## 内存

- **上下文：** `--max-context`，默认 8,192，至多模型的 262,144；超过它用 `--rope-scaling yarn --rope-scale F`
  （至多 262,144 x F；[配置](../configuration/index.md#上下文与-kv-缓存)），它同时也改变短提示词的输出，所以
  262,144 以下让它关着（[精度](../precision/qwen38-27b.md)）。KV 缓存在启动时为每个槽位分配：`--kv fp16`
  （默认）在 16 个注意力层上每位置占 64 KiB，`--kv int8` 33 KiB（int8 码，每 64 个值一个 fp16 缩放），
  `--kv nvfp4` 18 KiB（E2M1 码，每 16 个值一个 E4M3 缩放，key 经 Hadamard 变换），实验性的 `--kv k8v5`
  29 KiB（Q8_0 K 与 Q5_1 V，两者都经 Hadamard 变换；[精度](../precision/qwen38-27b.md)）。32 GB 卡上 fp16 一个
  槽位持有约 190K 个位置，int8 持有完整的 262,144。`--kv nvfp4` 为提示词 chunk 读取的层的每位置加一个 int8
  副本（`--max-context` 每位置 2 KiB）；它与 `--kv k8v5` 在单卡上运行（任一 `gpu-mode` 的第二张卡被拒绝并给出
  原因），且不与 `--kv-resident` 同用。启动拒绝装不下的上下文并点名空闲内存。
- **K/V 流式传输：** `--kv-resident N`（默认 0，关闭）把每个注意力层的前 N 个位置留在卡上、其余在页锁定 RAM，
  所以缓存装不进卡的上下文或槽位仍能启动。注意力为每个 token 读取每个位置，所以每个 decode 的 token 经总线读取
  N 之后的所有位置：RAM 里每个位置都让 decode 变慢。提示词 chunk 在它之前的层运行时，把每层在 RAM 里的位置复制
  到卡上一次（一份层的 VRAM，为这次运行保留），所以提示词读取保持接近。输出与每个位置都在卡上时逐位相同。
  `--kv-resident` 低于上下文时第二张卡不读提示词（[下文](#peer第二张卡上的长提示词)）。一张 RTX 5090 400 W
  在 PCIe 5.0 x8 链路上（主机到卡实测 28.8 GB/s），`--kv int8`，一个 250,038 token 的提示词（重复文本，draft
  得好），decode 64 到 256 个 token：

  | RAM 中的位置 | 提示词读取 | Decode，`--spec 0` | Decode，起草 |
  | --- | --- | --- | --- |
  | 无（`--kv-resident 0`） | 4,345 tok/s | 45.4 tok/s | 79.0 tok/s |
  | 32K | 4,251 tok/s | 14.6 tok/s | |
  | 64K | 4,212 tok/s | 8.6 tok/s | 15.7 tok/s |
  | 128K | 4,183 tok/s | 4.7 tok/s | 8.4 tok/s |
  | 200K | 4,171 tok/s | 3.1 tok/s | |

  RAM 里每个位置让一个 token 花 33 KiB 总线读取（`--kv fp16`：64 KiB；120K 提示词的 60K 个位置 decode 在
  6.3 tok/s 对 59.9）。decode 以链路 28.8 中约 24 GB/s 读取它们，所以链路设定速度。每个位置都在卡上时，decode
  注意力在前一块计算时取缓存的每个 chunk。Decode（默认起草，一本书的摘要，RTX 5090 400 W，交错的运行）：
  `--kv int8` 在 131K 时 108 到 122 tok/s、250K 时 70 到 86，`--kv fp16` 在 131K 时 107 到 116；`--spec 0`
  在 250K 时 44 到 51。token 相同。
- **槽位：** 单卡或带 peer 服务时，至多 64 个请求无需设置同时运行：槽位的 cell 与循环状态在它持有会话时来自
  KV pool，旁边是一个完整上下文的会话（[运行](../running.md#并发请求)；`--max-running` 封顶）。带 `split` 时
  每个槽位在每张卡上持有完整上下文的 cell：`--max-running N` 设定槽位。
- **卡：** 默认一张卡；第二张 Blackwell 卡是 `gpu-mode peer`（它读长提示词）或 `split`（它持有后面的层）。
  `split` 也在三到八张卡上运行（[卡](#卡)）。

## Drafting

发布的 DFlash 2 pack 的 drafter 默认开启；`--spec N` 给窗口封顶（默认 16，至多 16），`--spec 0` 关闭它。块
drafter 运行它的 8 行 block，在草稿全部被取的窗口之后运行更宽的 block（至多到窗口），并提供 block 的每个草稿；
draft 策略读取每个草稿的置信度来挑选窗口。没有它时 MTP 层每步起草一个 token。`--suffix-draft N`（默认 3，
`0` = 关闭）也从上下文中较早的至少 N 个 token 的重复填充窗口，draft 策略预期它划得来的地方。输出恰好是纯解码
的：一行的算术不依赖窗口的行，无论起草与否、单独还是按批。不带 `seed` 的采样请求抽取块 drafter 的草稿并按投机
采样保留它们：它的 token 恰好遵循模型的分布，并且保留的草稿多于 drafter 最佳猜测所能给的
（[精度](../precision/qwen38-27b.md)）。

可选的 [UBTree drafter](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree) 用同样的 `--drafter` 选项转换
（[转换](../model-file/qwen38-27b.md#ubtree-drafter)）。它训练过的 block 有 16 个位置与每深度 64 个候选。selector 默认构建
16 个校验节点的树；`--spec` 给那个预算封顶，至多 32。由一条链组成的树使用普通的因果校验器；分支使用祖先掩码的
注意力与循环状态更新。采样请求使用因果链；不带 seed 的窄列表使用拒绝采样。draft 主干跨槽位按批；待决的树逐个
校验。树的算术可能改变舍入与贪心输出（[精度](../precision/qwen38-27b.md)）。

一张 RTX 5090 475 W，int8 KV，默认窗口，ABBA 后接 BAAB（每个 pack 四次冷引擎运行，标准 fixture 顺序），平均
tok/s 与样本标准差：

| Fixture | DFlash 2 | UBTree |
| --- | ---: | ---: |
| 对话 | 299 ± 22 | 311 ± 7 |
| 结构化 | 809 ± 7 | 810 ± 11 |
| 散文 | 216 ± 3 | 226 ± 9 |

结构化吞吐量在观测到的散布之内打平。一个小型推理抽查，`HuggingFaceH4/MATH-500` 测试题的前四道（版本 `6e4ed1a2`），
思考开启，贪心，在 EOS 停止，上限 8,192，给出 ABBA 运行中合并 decode 吞吐量 475 对 433 tok/s。两个 pack 都给出
预期的四个最终答案；生成的长度不同。这个抽查不是完整的 MATH-500 评估。

## 卡

`gpu` 命名卡，`gpu-mode` 决定它们做什么（[GPU](../configuration/gpus.md)）：`"gpu": "0,1", "gpu-mode": "peer"`
或 `"gpu": "0,1,2", "gpu-mode": "split"`。Peer 在两张卡上运行，拒绝第三张。Split 在三到八张卡上运行。模型拒绝
`tensor`。`gpu` 未设且多张卡可见时，模型在 GPU 0 上运行，启动警告一次。

| 模式 | 第二张卡做什么 | 何时使用 |
| --- | --- | --- |
| `peer` | 像流水线一样在主卡旁边读长提示词的最后几层；decode 留在主卡 | 模型、上下文与槽位装得进主卡 |
| `split` | 持有后面的层与它们的 KV 缓存和循环状态，在每个窗口与提示词 chunk 中运行它们 | 它们装不进主卡 |

两者给出与单卡相同的 token（贪心，在 65,536 上下文对对话、struct、散文与一个 16,672 token 提示词检查过）。
`--kv nvfp4` 拒绝任一模式的第二张卡，`--kv-resident` 低于上下文拒绝 `peer`。

## Peer：第二张卡上的长提示词

带 `gpu-mode peer` 时第二张卡持有最后的层（切点来自份额，默认为卡的内存带宽）与它们注意力层的 KV 缓存。长于
两个 chunk（8,192 个 token）的提示词部分作为流水线读取：主卡读一个 chunk 的前几层，经页锁定 RAM 交出它的行，
第二张卡在读取该 chunk 剩余层的同时主卡读下一个，每个 chunk 的 KV cell 在它完成时回来。第二张卡的循环状态回来
后，主卡整块读取最后的一两个 chunk，所以 decoding、会话缓存与后续请求找到的 session 是一个只在主卡上读取的读取
留下的：输出逐位相同（第二张卡用主卡的 kernel 运行相同的行）。日志行以 `prompt split:` 开头。Decoding 从不使用
第二张卡。64K prefill 比单卡快读 17%（7,410 对 6,336 tok/s，RTX 5090 400 W 配 RTX 5060 Ti 180 W，ABBA）；decode
不变。提示词读取是计算受限的，所以算力低于其内存带宽所暗示的卡读到的层比带宽默认给它的少：RTX 5090 配 RTX
5060 Ti 上，`"gpu-share": "3,1"`（5060 Ti 读层 48 到 63）读 16K 与 64K 提示词比默认份额（层 51 到 63）快几个
百分点。

启动行命名它（`gpus: peer; RTX 5090 (nvidia-smi 0) main, share ...; RTX 5060 Ti (nvidia-smi 1) peer, share ...`），
然后 `prompt split: CUDA1 reads layers 51-63 of prompts over 8192 tokens; N GiB of page-locked hand-off buffers`。
第二张卡持有它的层、它们注意力层的 cell 与一个 chunk 的暂存：6 到 9 GiB，`int8` 下 262,144 个位置时 8.7 GiB。
将一无所读的 peer 被拒绝并给出原因，而不是闲置：8,192 或更小的上下文没有第二张卡会读的提示词（提高
`--max-context`），`--kv-resident` 低于上下文把部分缓存留在 RAM，或卡没有它那些层的空间。

这一行与主卡读取所做的一切都兼容：KV pool 的槽位（一个槽位的读取运行时其他槽位等待：这一行跨卡读取整个提示词，
而不是规范网格的 chunk 在窗口旁边）、图片与视频（图片的行经主卡；前后文本跨卡读取）、会话缓存与它的检查点、
思考预算。被取消的请求在任一卡上两个 chunk 之内被应对（16K 读取中 0.9 s、40K 读取中 1.4 s，对单卡的 0.5 与
0.8 s），下一个请求找到的状态与单卡上取消后它会找到的一样。

## Split：装不进一张卡时的后续层

带 `gpu-mode split` 时层按份额切分（默认为卡的空闲 VRAM）：主卡保留层 0 到 N-1 与 head、drafter 和图像编码器，
每张后面的卡持有下一段层与它们为每个槽位的 KV 缓存和循环状态。两张卡上启动行命名各部分，然后
`layer split: layers 0-N-1 (... GiB) on CUDA0, N-63 (... GiB) on CUDA1`。三张或更多卡（至多八张）各持有一段；
残差从一张卡交给下一张，提示词的 chunk 作为流水线在它们之间运行。

- **切点** 按卡的空闲 VRAM 划分每一个字节：每层的权重、cell 与状态，以及无论它的层如何一张卡都持有的东西（主卡
  上的 head 与 drafter）。装得下的切点是两张卡已经使用的那个。装不下时，层移到有空间的卡上。`gpu-share` 与
  `--diag-gpu-cut` 保持给定的样子，不被移动。仍装不下的部分连同它的数字被拒绝（降低那张卡的 `gpu-share`、
  `--max-context` 或 `--max-running`）。什么都不定价：装得进一张卡的模型只在你要求时才切分。
- **检查点** 不记录每张卡持有哪些层。切点移动之后恢复一个会按旧切点的大小读取每张卡的 GDN 状态与 drafter 环，
  所以那些字节被交换。
- **Decode：** 每张卡把它在每个窗口的层作为它自己的 CUDA graph 运行；残差经两个图都用 kernel 读写页锁定 RAM
  穿过，主卡读回块 drafter 在后面层的行。第二张卡上的每个产品都按主卡的方式规划，所以输出在任何窗口宽度、多个
  槽位、检查点与停驻会话下都逐位是主卡单独的。
- **提示词：** chunk 作为流水线运行，第二张卡读一个 chunk 的后几层时主卡读下一个 chunk 的前几层。带 MTP drafter
  （pack 中没有块 drafter）时提示词逐 chunk 运行。
- **`--kv-resident`** 在两张卡上都适用：每张把它的注意力层的前 N 个位置留在 VRAM。

RTX 5090（400 W）配 RTX 5060 Ti（180 W）、无 GPU 到 GPU 访问的 PCIe x8、对话、冷、各三次运行下，split 每窗口的
代价：5060 Ti 运行的每层约 0.37 ms。每窗口 ms，`--spec 0` / 起草（`--spec 16`）：

| 5060 Ti 上的层 | `--spec 0` | `--spec 16` |
| --- | ---: | ---: |
| 无（单卡） | 11.2 | 14.4 |
| 8（切点 56） | 13.9 | 17.4 |
| 16（切点 48） | 17.2 | 20.6 |
| 20（切点 44） | 18.8 | 22.4 |

## 图像与视频

`--vision dynamic`：编码器的权重在页锁定 RAM 中等待，为每个请求的图片上卡。视频的工作方式与 Flash-Next 相同
（[视频](../running.md#视频)）；帧在 CPU 上解码。

## 限制

- `--kv-resident` 把 MTP drafter 自己的缓存留在卡上（块 drafter 的是一个短窗口）。
- 窗口合起来装得下 16 行的槽位（纯解码中的每个槽位、两个 8 行起草窗口的槽位）每轮共享一次穿过权重的一遍，它们的
  块 drafter 一遍运行两个 block；装不下的窗口取它自己的一遍。提示词读取按槽位运行。
- **空闲睡眠**（`--idle-sleep`）没有可以先交回的缓存：驱动移动全部 GPU 状态，两张卡上是两张卡的（peer 或
  split），移到 RAM（单卡：下去 3.8 s、回来 1.7 s；split：7.7 s 与 3.6 s）。下一个贪心回复与睡眠前相同。
- 第二张卡要么读长提示词（`peer`）要么运行后面的层（`split`），从不两者；无第二卡起草。

## 速度

RTX 5090 400 W 上的 `basalt-bench`，除说明外 `--kv fp16`，带块 drafter 的 pack，冷启动首次运行（除最后三行外
单卡）：

| | 结果 |
| --- | --- |
| 提示词读取，4k / 16k / 32k / 64k token | 12,735 / 10,850 / 8,751 / 6,201 tok/s |
| Decode，纯（`--spec 0`，对话） | 90 tok/s |
| Decode，起草（对话、struct、散文） | 262、776、194 tok/s |
| Decode，2 / 4 槽位，每个槽位同一聊天，所有槽位一起 | 408 / 566 tok/s |
| 提示词读取，8k / 16k / 32k / 64k，单卡，然后带 RTX 5060 Ti（180 W）作提示词拆分的舞台 | 12,072 / 10,716 / 8,654 / 6,137，然后 13,606 / 12,699 / 10,518 / 7,570 tok/s（+13% / +19% / +22% / +23%） |
| 同样的带 `--kv int8` | 12,822 / 12,070 / 10,644 / 8,637，然后 14,610 / 14,828 / 13,214 / 10,991 tok/s（+14% / +23% / +24% / +27%） |
| 提示词读取，4k / 16k / 32k / 64k，`--kv int8`，split 在 RTX 5090 与 RTX 5060 Ti 之间于层 56、然后 48（[split](#split装不进一张卡时的后续层)） | 12,272 / 13,245 / 11,883 / 9,682，然后 9,824 / 13,238 / 12,557 / 10,558 tok/s（4k 提示词是一个 chunk：没有重叠） |