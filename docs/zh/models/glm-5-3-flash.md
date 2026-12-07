# GLM-5.3-Flash

[English](../../models/glm-5-3-flash.md)

架构 id `glm5next`，文件架构 `glm5-next`。一个 `.basalt` 文件：45 个模型块与作为最后一个的 pack 的
next-n drafter，KDA（线性注意力）块之间夹着 sparse-MLA 块，每层 288 个路由专家加一个共享专家，以及四条流上的
mHC 超连接。它支持什么：[模型](index.md)。

## Pack

没有发布的 pack。pack 由 Unsloth 的 GGUF 转换：

```sh
python3 tools/convert/convert.py --gguf GLM-5.3-Flash-UD-IQ1_S-00001-of-0000N.gguf --out GLM5.3-Flash-UD-IQ1_S.basalt
```

（第一个之后的分片按名字找到，架构从 GGUF 读出，next-n 块作为最后一个块保留）。本页数字来自的量化是
UD-IQ1_S——整个文件 93,332,244,714 字节——与 UD-IQ2_XXS。给测试用的极小可运行 pack——28 MiB、四个 hidden
256 的块、路由专家 IQ2_XXS 配 IQ3_XXS down：

```sh
python3 tools/convert/glm5next_tiny_pack.py
```

pack 保留源 GGUF 的 `general.architecture`，`glm5-next`，而那是 `basalt-bench` 查找模型自己的 fixture 所用的
名字：它们在 `data/bench/glm5-next` 里，不在构建 id 下。

几何：hidden 4,096；vocab 154,880；每层 288 个专家，8 个路由加一个 2,048 宽的共享；indexer 每层 32 个 128 的
cell，池为 4，top-2,048；mHC 4 条流，20 步 Sinkhorn；SwiGLU clamp 10；前三块稠密。稠密部分是 1,282 个 tensor
与 5.88 GiB（加载行的 6,021 MiB），留在卡上；路由专家共 78.0 GiB（每个约 6 MiB），住在 RAM 里，卡默认持有
每层 288 个中 26 个的副本（7.04 GiB）。

## Drafting

本模型不抬高 `--spec`：它停在 0，所以 pack 的 next-n 块（`blk.45`）只在被要求时起草，如 `--spec 5`。它读取
模型自己的 indexer cell 与它自己的 latent，它的专家有自己的层；算不了它们的卡在加载时警告，并把每个 token 当作
完整前向运行，而不是让启动失败。模型运行一个槽位：没有批窗口，KDA 状态与 conv 窗口属于一个序列，所以它不接受
槽位标志（`--max-running`）。

路由专家住在 CPU RAM 里时起草不划算。UD-IQ3_XXS pack、`--gpu-mode peer` 与 `--max-context 32768` 下，
`--spec 2` 在 `conv` / `prose` fixture 上给出 31.7 / 35.6 tok/s，对不时的 35.5 / 40.7，草稿接受率 84-87%：
起草窗口的第二行路由到别的专家，于是窗口读取的驻留 RAM 专家约为纯 token 的两倍，而共享的只有稠密部分与逐层
握手。被拒绝的草稿把 KDA 状态与 conv 窗口带回窗口第一行离开它们的位置，但两行窗口的算术仍可能与单行步不同，
所以起草输出对纯解码不是 token 精确的。

## 会话

停驻的会话（`--conversation-cache-mib`、`--conversation-cache-disk-mib`）与提示词缓存检查点把 KDA 循环状态、
conv 窗口与 indexer 的待决窗口作为运行状态保留，把 MLA latent、drafter 的 latent 与 indexer 的入池键按位置保留。
读回的会话与从未离开卡的会话完全一样继续：层级冻结时，停到 RAM 之后与不停的贪心选择相同。磁盘层从 2,048 个
token 起保留会话。

## 内存与专家层

层是模型自己的，不是一个变体：RAM 装得下全部时专家 home 在 RAM，主卡用其余空闲内存填副本
（`expert homes of 288 per layer: main card 0, ... RAM 288`、`VRAM expert tier 7.04 GiB, 26 of 288 experts
per layer`）。于是一个 decode 窗口的路由专家分在卡的分组 kernel 与 CPU 池之间，
`TIER final: N lookups: A% VRAM, B% bus copy, C% CPU` 一行说明它怎么走的。`ModelSession::expert_counts()` 也在
请求结束时报告每请求的 VRAM、peer/PCIe 与 CPU 路由专家计数。

提示词 chunk（超过八个 token 的窗口）不走层的查找：它的对按专家分组，每个专家在卡上暂存一次并经 MMQ 乘积
（`prompt_moe.hpp`）在它的所有行上相乘，所以无论层怎么放置，每个提示词行都是卡行。1,024 个 token 或以上的
提示词经两个层槽位的环读取它的专家，这一层相乘时下一层的被复制；环与一个 8,192 token chunk 的空间从层的副本
借出，提示词结束时收回（`VRAM expert tier lends ...`，然后 `takes back ...`）。窗口一次读 64 行的稀疏注意力，
KDA 递推每次启动 256 个 token，每行的算术与它自己一次启动相同。

**两条路径不是相同的数字，层在它们之间的选择也不是输入的函数。** 卡乘的是在设备上量化的 `q8_1` 激活；池乘的是
`kernels::cpu::native_quant_act` 在主机上生成的激活。两者各偏离 float 参考几 `1e-3`，方向各异
（[`tests/kernels/native_expert_parity.cpp`](../../../tests/kernels/native_expert_parity.cpp)），模型的自身通过
测试在 logits 上测出后果：**首个 token 0.4%，两个位置后 2.5%**，对照把卡限在 `--diag-tier-vram n_used` 让池
计算其余的情况（[`tests/models/glm5next/forward_test.cpp`](../../../tests/models/glm5next/forward_test.cpp)）。
专家走哪条路径取决于哪个专家持有卡的槽位之一，而层在过程中交换槽位，所以贪心运行不可复现：同一条 128 token
命令的两次运行在第 6 个选择分叉，`TIER final` 一次读 26.9%/14.7%/58.4%，另一次读 33.6%/14.7%/51.7%。

数字需要跨运行读取时把它固定住：

- `--diag-tier-vram 8`（pack 的 `n_used`，也是层强制执行的下限：更少会被拒绝）恰好留下一个 token 的槽位，于是
  没留给时钟决定的东西。测得确定性，128 个选择 128 个相同，且 71.8% 的查找仍到 CPU：上限去掉的是松量，不是池。
- `--diag-tier-frozen` 启动后不交换任何东西（`9.3% VRAM, 0.0% bus copy, 90.7% CPU; promoted 0`）。同样测得
  确定性。

每个分层模型都如此；GLM 只是显示得更清楚，因为它的专家量化得如此厉害。

同一进程内，固定只固定*起始*放置——层在过程中持续自适应——所以不足以比较一次运行内的两个请求。开着上限时
测得：同一进程内一个 512 token chunk 的两次 prefill 在 255 个计分行的 162 行上相差超过 0.01 nats（最差 1.23），
而它们的均值一致到 0.01 nats；总体稳定，单个行不稳定。两个独立进程带任一固定都逐个选择一致，这就是本页每个
数字都带其中之一引用的原因。

## 两张卡

`--gpu 0,1 --gpu-mode peer` 发给第二张卡一段层的专家 home，在其他 mixture-of-experts 模型用的共享层中
（[多张 GPU](../configuration/gpus.md)）。启动加上 `peer GPU 1: 2205 experts`——peer 的 CUDA 序号，在收窄视图里
是 1，无论 `nvidia-smi` 怎么编号那张卡、无论两张卡以什么顺序给出——并读
`expert homes of 288 per layer: main card A, second card B, RAM C, file D`；`TIER final` 在 VRAM 与 bus copy
之间多一项 `B% second card`。

peer 用卡自己的分组 kernel 计算它的专家，用的是卡在设备上量化的同一块激活的 `q8_1` 副本，所以它的行是卡行而非
池行：上面两条路径的差别是卡对池，不是一张卡对另一张。它的一份在查找之前发出，于是主卡的启动与池的行在途时
peer 在工作，它的行落进池写入的同一个页锁定块：消费级卡之间 `cudaDeviceCanAccessPeer` 为 0（在 GeForce RTX
4070 Ti SUPER 与 5080 上、两个方向都查过），所以 peer 计算的每一行都经主机回家。提示词 chunk 中 peer 承担它
自己的专家，并按它的链路定价承担一部分 RAM 专家，经其他专家模型用的提示词共享（`prefill::PeerShare`）；它的行
在加权和之前加入主卡的行。

sm_89（Ada）卡可作为 `-DPEER_ADA=ON` 构建的 peer（[较旧的 peer 卡](../configuration/gpus.md)）；这条路径用的
层 kernel 在它为 sm_89 编译的那些之中。无论什么卡，drafter 的层留在主卡上：一个草稿是一行，它的 block 会与
45 个模型层争 peer 的槽位。

peer 速度，对照单张 RTX 5080 加一张 GeForce RTX 4070 Ti SUPER 作 peer 测得——IQ1_S pack，
`--max-context 4096 --max-new 128 --diag-tier-frozen`，一个 6 token 提示词：128 个 token **8,288 ms** 对带
peer 的 **7,369 ms**，15.4 对 **17.4 tok/s (+12.5%)**，那五段提示词行 323 对 295 ms。peer 拿了
`peer GPU 1: 2205 experts`：跨层 0-44 每层 288 个中的 49 个，它 16 GiB 中的 12.9 GiB，在默认
`--peer-reserve-mib 600` 下。`TIER final` 单卡读 `10.4% VRAM, 0.0% second card, 89.6% CPU`，带 peer 读
`10.6% VRAM, 15.5% second card, 73.8% CPU`——peer 拿走的 6,977 次查找正是池放弃的那些，而池是瓶颈路径，所以
这个移动赚的几乎与花的一样多：理想收益的三分之二。不足的是逐块握手——激活复制进页锁定内存，以及随之的
`arm`/`raise`/`run_fetched`/`finish` 启动——而不是主机等待写者：块的求和现在排在一个词后面，主机在这些行落地后
抬起它（`core::JoinWord`），在这一遍按每窗口一个 stream 一个 block 运行时，这个等待只能藏在这个词后面。

数字需要跨运行读取时固定层；两个组从不逐个选择一致，因为 peer 拿走主卡或 RAM 本来会有的 home：

```
bin/basalt --model GLM5.3-Flash-UD-IQ1_S.basalt --gpu 0              --diag-tier-frozen ...
bin/basalt --model GLM5.3-Flash-UD-IQ1_S.basalt --gpu 0,1 --gpu-mode peer --diag-tier-frozen ...
```

两个组都把主卡放在前面。Blackwell 卡不是序号 0 时，它的序号放前面：这种机器上 `--gpu 1` 单独与
`--gpu 1,0 --gpu-mode peer` 到达同样的两组。

`--diag-tier-vram` 是另一种固定，但它只限主卡的槽位：它不管 peer home 的分发，所以跨 peer 比较时用
`--diag-tier-frozen`。它也是另一种状态，因为 frozen 关掉提升——连同 peer 的暂存槽位，peer 在那里计算它不持有的
专家。开启提升时 peer 做的远超 frozen 运行的 15.5%：在[困惑度关卡](#一致性)的 20 个 chunk 上，主卡限在每层 8 个
副本，`TIER final` 单卡读 `2691066 lookups: 20.9% VRAM, 0.0% second card, 12.2% bus copy, 66.9% CPU`，带 peer
读 `2691027: 8.2% VRAM, 51.6% second card, 8.1% bus copy, 32.1% CPU`。墙钟时间 586.5 s 对 **422.4 s**：256
token 提示词每 chunk 8,325 对 5,259 ms，计分 decode 20,999 对 15,858。困惑度没有动（一致性），这正是让卸载值得
的原因；上限是否美化了 peer 在下文测量。

**什么都不固定——这才是用户运行的——peer 值约关卡的 28%，远多于 frozen 运行的 12.5%。**
`bin/basalt-bench -t conv,prose --seed 7` 在两个 1,200 token fixture 上，每次测量一个进程，组交替为一卡、peer、
peer、一卡，两者都用引擎默认值（`--max-context 8192`，无层标志）：

| fixture | 单卡 | peer | | 每窗口 ms |
| --- | ---: | ---: | ---: | ---: |
| tg conv | 15.22 (15.20, 15.25) | **20.11** (20.07, 20.15) | +32.1% | 65.7 → 49.7 |
| tg prose | 16.78 (16.67, 16.90) | **23.16** (22.85, 23.47) | +38.0% | 59.6 → 43.2 |

`TIER final` 单卡读 `46.9% VRAM, 0.0% second card, 18.1% bus copy, 35.0% CPU`，带 peer 读
`24.9% VRAM, 48.3% second card, 10.0% bus copy, 16.8% CPU`，peer 拿了 `peer GPU 1: 2430 experts`——跨层 0-44
每层 288 个中的 54 个——RAM 层从 78.0 降到 63.4 GiB。这些行里 tok/s 与每秒通过数相同：本架构 `--spec` 为 0
（Drafting），所以一个窗口是一行。

固定的组，`--diag-tier-vram 8`，读法相同：conv 12.53 对 **16.72**，prose 13.21 对 **19.74**，+33.5% 与
+49.4%，一个组的两个进程相差 0.3%，`TIER final` 行逐字节相同。所以上限不是让 peer 好看的原因；prose 读数更大
只是因为上限让单卡运行花掉 18-21%。

## 一致性

- 对照原始检查点，逐 tensor：全部 46 个块的每个 F32 tensor（norm、conv 抽头、偏置、`A_log`、`dt_bias`、router
  与 indexer 权重、mHC 基与缩放）相对 rms 0.0000%，没有一个未映射——检查点的 tensor 经 HTTP 读取，每个对照 pack
  存储的行。`tools/convert/verify_pack.py` 报告 IQ2_XXS 的 1412 个 tensor 中 1412 个与源 GGUF 相等。路由专家之外，
  pack 与它来自的 GGUF 逐字节相同。
- 损失由路由专家承担：对照检查点的 FP8 权重乘以 `weight_scale_inv`，IQ1_S pack 的 gate/up 行相差 48.8% 相对 rms
  （相关 0.891），IQ2_XXS pack 相差 34.5%（0.943）；共享专家，IQ3_XXS down，18.8%（0.983）。
- 每个 kernel 对照模型自身几何上的双精度 CPU 参考，在
  [`tests/models/glm5next/kernels/`](../../../tests/models/glm5next/kernels)：KDA 递推及其前端与输出 norm、key
  池化、indexer 的分数与选择、sparse-MLA 读取、cell 展开。引擎对照检查点自身在极小 pack 上的前向，按参考自己
  喂的 id 做 teacher-forcing：prefill 行的 logits 余弦 0.9998，top-5 相同，所以 KDA、indexer、MoE、mHC 与 head
  跨一个窗口都是对的（[`tests/models/glm5next/forward_test.cpp`](../../../tests/models/glm5next/forward_test.cpp)）。
- 引擎对 **llama.cpp，用相同的 IQ1_S 字节**——两个引擎、一套权重，所以这测的是 Basalt 的 decode 路径，不是
  量化。`tools/ppl_gate.py`，wikitext-2 的 20 个 chunk，每个 255 个计分行，层固定（`--diag-tier-vram 8`），
  drafter 不在计分行上：

  | | PPL | KLD 均值（中位数、p99） | top-1 对基础 |
  | --- | --- | --- | --- |
  | llama.cpp 自己的行（基础文件） | 5.5144 ± 0.1813 | - | - |
  | Basalt，IQ1_S pack | **5.5217 ± 0.1821** | 0.0447 (0.0179, 0.378) | 91.84% |
  | Basalt，IQ1_S pack，RTX 4070 Ti SUPER 上的 peer | 5.5328 ± 0.1827 | 0.0464 (0.0198, 0.3688) | 91.57% |

  困惑度与 llama.cpp 相差 0.13%，每 chunk 在 ×0.94 到 ×1.04 之间且无趋势：decode 路径复现了另一个引擎在同一
  权重上的分布。91.84% 是两个引擎之间的一致，不是准确度——llama.cpp 自己的 top-1 对这些行的语料 token 是
  60.06%。pack 离原始模型多远是对照 BF16 基础的另一次测量：[相对 BF16 参考](#相对-bf16-参考)。

  peer 行是关卡对专家*在哪里*计算的对照：第二张卡拿了主层 2.69M 次查找的 51.6%（[两张卡](#两张卡)），而困惑度
  留在层自身的噪声之内。这些行的两次单卡运行——一个新进程、相同参数——在 chunk 0 的选择上 92.55% 一致，平均每行
  相差 0.137 nats；peer 组对单卡组 94.90% 一致，相差 0.110。peer 计算的行是 q8_1 激活上的分组卡 kernel，池的是
  fp32 CPU 算术，所以每行的小差异是预期结果；接错专家的行或没有 SwiGLU clamp 就求和的行才会让困惑度动上几倍，
  而它没有。用以下命令复现：
  `python3 tools/ppl_gate.py --model GLM5.3-Flash-UD-IQ1_S.basalt --base <llama.cpp's .kld> --out <dir> --architecture other --chunks 20`
  再加上引擎自己的标志，关卡把它们交给引擎：上面这次运行用 `--gpu 0 --vram-reserve-mib 512 --diag-tier-vram 8`。
  即使一张卡够用也要命名卡：关卡看到两张卡时会自己把模型放到 `--gpu 0,1 --gpu-mode peer` 上。上面的行给第一个
  Basalt 组单独的主卡，给 peer 组把那张卡放在前面并用 `--gpu-mode peer`，两者都带 `--vram-reserve-mib 512`。

## 相对 BF16 参考

参考是 BF16 的模型：unsloth 的 BF16 GGUF（14 个分片，597.6 GiB），由 `llama-perplexity` 在 wikitext-2 的 100 个
chunk 上打分，`glm5-bf16-base.kld`（[Hugging Face](https://huggingface.co/yomgui1/GLM-5.3-Flash-Basalt)，sha256
`374d93d6e2719f2de50cfb0076d2c040f9039f1ad6fb0e029cf8bc073f98de48`）。它的困惑度是 3.2276，在关卡计分的 25,500 行
上是 3.2260：`tools/ppl_gate.py --base-stats` 自己读取该文件，这就是引擎自己的基础列复现的数字。

| Pack | PPL | KLD 均值 | KLD 中位数 | KLD p99 | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UD-IQ1_S（100 个 chunk，基础 3.2260） | 6.3141 ± 0.0958 | 0.75052 | 0.26630 | 6.0599 | 69.35% |
| UD-IQ3_XXS（20 个 chunk，基础 2.2714，peer，`--diag-tier-frozen`） | 2.9342 ± 0.0821 | 0.34626 | 0.05611 | 3.9366 | 83.10% |
| Q4_K_M（20 个 chunk，基础 2.2714） | 2.3693 ± 0.0609 | 0.08056 | 0.00806 | 1.1767 | 92.75% |
| NVFP4（`nvidia/GLM-5.3-Flash-NVFP4`，20 个 chunk，基础 2.2714） | 2.4069 ± 0.0618 | 0.10742 | 0.01206 | 1.4997 | 91.49% |

NVFP4 pack（170.1 GiB，159.5 GiB 路由专家）可以从 `nvidia/GLM-5.3-Flash-NVFP4` 对照任何现有 `glm5next`
基础 pack 构建：

```sh
python3 tools/convert/convert.py --sections-from BASE.basalt --checkpoint NVFP4_DIR --out GLM-5.3-Flash-NVFP4.basalt
```

T 1，100 个 chunk，层固定（`--diag-tier-vram 8`：卡上一个 token 的槽位，每层 288 个专家中的 8 个占 2.17 GiB，
整个 78.0 GiB 池在 RAM），RTX 5080 `--gpu 0 --vram-reserve-mib 512` 上 18.5 tokens/s，`TIER final` 读 20.5%
VRAM、12.1% bus copy 与 67.4% CPU。它是[关卡](../precision/quality.md)中任何 pack 的最大差距：每行对基础 0.671
nats，而已发布的 pack 在 0.003（Inkling 2 Mini 的 NVFP4）、0.020（Flash-Next 的 Q8_0）、0.209（Hy4-flash）与
0.278（DeepSeek-V4.1-Flash）。IQ1_S 是那张表上最激进的量化，这个数字与上面的张量审计一致：同一 pack 专家的
gate/up 行在相关 0.891 下离 FP8 源 48.8% 相对 rms。

差距是量化，不是请求之间携带的状态，这些行把两种特征分开。对基础的超额 nll 在计分窗口内是平的：位置 256-287
为 +0.639，288-319 为 +0.724，480-511 为 +0.668。携带的状态在第一个计分行最差并衰减，而它没有出现。逐 chunk 的
KL 对照基础自身的置信度运行，而不是对照 chunk 序号，对基础的 nll r = -0.72：chunk 43 上 ×1.15，基础自身在 nll
1.765 处；chunk 8 上 ×4.93，基础在 0.617 处。KL 加权基础的高概率区域，所以有损专家层恰好在基础确定的地方显示得
最大。

用以下命令复现：
`python3 tools/ppl_gate.py --model GLM5.3-Flash-UD-IQ1_S.basalt --base glm5-bf16-base.kld --out <dir> --architecture other --chunks 100`
再加上引擎自己的标志，`--gpu 0 --vram-reserve-mib 512 --diag-tier-vram 8`。在前 20 个 chunk 上这些同样的行给出
PPL 5.5217，即 pack 对上面 llama.cpp IQ1_S 基础的困惑度：pack 自身的 nll 不依赖它对着哪个基础读取，所以两次运行
复现到最后一位。

## 速度

`basalt-bench` 在 `GLM5.3-Flash-UD-IQ3_XXS.basalt` 上，RTX 5090 400 W 加 RTX 5060 Ti 180 W 作 `--gpu-mode
peer`，`--max-context 32768 -p 16384 -t conv,prose --seed 7`，一次运行，decode fixture 上路由专家 52.6% 主卡、
24.6% 第二卡、8.5% bus copy、14.3% CPU：

| 测试 | t/s |
| --- | ---: |
| pp16384 | 1275 |
| tg conv | 35.2 |
| tg prose | 40.2 |

`GLM-5.3-Flash-NVFP4.basalt` 在单张 RTX 5090 475 W 上，`-t conv,struct,prose -r 1 --seed 7`，仅 decode（它在上面
提示词路径上的提示词速度这里没有测量）：

| 测试 | t/s | 每窗口 ms |
| --- | ---: | ---: |
| tg conv | 16.6 | 60.2 |
| tg struct | 16.8 | 59.5 |
| tg prose | 19.0 | 52.6 |

decode 受住在 RAM 里的专家限制，不受卡限制。NVFP4 pack 上一个 token 是 58.1 ms 墙钟时间，其中 17.9 ms 是
kernel，其余大部分是主机排在专家复制后面等待：一个 token 经持续 18.6 GB/s 的总线提升 1.53 GiB，所以折叠等待
不会缩短一次传输，而把合并复制限在 4 MB 让放置偏向 CPU 并每 token 花掉 0.7 ms，所以一个 12.58 MB 的专家走
一次传输。会动的是主机内存：那个 pack 每 token 2.96 GB（CPU 池读取 1.36 GB，经链路 1.6 GB），约 51 GB/s；
IQ3_XXS pack 带 peer 时每 token 约 700 MB 驻留 RAM 专家，无论哪条路径计算它们，对 CPU 88 W 上限下约 55 GB/s 的
主机读取。这个共同的天花板就是为什么重新切分池与总线是平的（三分之二给池慢 9%），为什么只在读取它的查找处落地
一次提升、在求和的间隙之前开始提升、或每 token 认领上限 256 都测得更慢。只要复制恰好落地就跳过等待更快，但它的
放置、因而它采样的 token，逐运行移动。

CPU 池的份额是层的第二条链路，不是泄漏：`bus_count` 把卡的一半未命中交给链路、一半交给池，每 token 认领上限
拒绝的复制也落到池。NVFP4 pack 上它每 token 的 108 个专家在启动选出的 15 个 worker 下约是 3.4 ms 墙钟；4 个
worker 每 token 花 9.3 ms，23 个没有助益。

把 RMS norm 与它背后的 q8_1 量化融合是精确的，仍不值得：barrier 与 norm 内对行的重读比它们去掉的分开量化启动每
token 多花 0.9 ms。`row_norm_parity` 保留设备 LayerNorm 与主机循环逐位相同的检查。

一层对一个输入的投影共享一次 q8_1 量化，它的每个读取者都在任何把自身输入量化进同一块的产品之前运行；中间一个
产品会把另一个激活的块递给下一个读取者。

## 未测量

`gpu-mode split`；空闲睡眠与唤醒；`--kv` 的替代项；图片；prompt skip。带 `K` 的 `--logprobs` 被拒绝：session 为
困惑度关卡读取窗口的行（`copy_logits`），但不实现 `row_logprobs`，所以请求 `K` 的得到
"this model keeps no logits"。