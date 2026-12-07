# 两张卡

[English](../../../models/glm-5-3-flash/two-cards.md)

本页是 [GLM-5.3-Flash](../glm-5-3-flash.md) 的一部分。

`--gpu 0,1 --gpu-mode peer` 发给第二张卡一段层的专家 home，在其他 mixture-of-experts 模型用的共享层中
（[多张 GPU](../../configuration/gpus.md)）。启动加上 `peer GPU 1: 2205 experts`——peer 的 CUDA 序号，在收窄视图里
是 1，无论 `nvidia-smi` 怎么编号那张卡、无论两张卡以什么顺序给出——并读
`expert homes of 288 per layer: main card A, second card B, RAM C, file D`；`TIER final` 在 VRAM 与 bus copy
之间多一项 `B% second card`。

peer 用卡自己的分组 kernel 计算它的专家，用的是卡在设备上量化的同一块激活的 `q8_1` 副本，所以它的行是卡行而非
池行：两条路径的差别是卡对池，不是一张卡对另一张。它的一份在查找之前发出，于是主卡的启动与池的行在途时
peer 在工作，它的行落进池写入的同一个页锁定块：消费级卡之间 `cudaDeviceCanAccessPeer` 为 0（在 GeForce RTX
4070 Ti SUPER 与 5080 上、两个方向都查过），所以 peer 计算的每一行都经主机回家。提示词 chunk 中 peer 承担它
自己的专家，并按它的链路定价承担一部分 RAM 专家，经其他专家模型用的提示词共享（`prefill::PeerShare`）；它的行
在加权和之前加入主卡的行。

sm_89（Ada）卡可作为 `-DPEER_ADA=ON` 构建的 peer（[较旧的 peer 卡](../../configuration/gpus.md)）；这条路径用的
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
专家。开启提升时 peer 做的远超 frozen 运行的 15.5%：在
[困惑度关卡](../glm-5-3-flash.md#一致性)的 20 个 chunk 上，主卡限在每层 8 个
副本，`TIER final` 单卡读 `2691066 lookups: 20.9% VRAM, 0.0% second card, 12.2% bus copy, 66.9% CPU`，带 peer
读 `2691027: 8.2% VRAM, 51.6% second card, 8.1% bus copy, 32.1% CPU`。墙钟时间 586.5 s 对 **422.4 s**：256
token 提示词每 chunk 8,325 对 5,259 ms，计分 decode 20,999 对 15,858。困惑度没有动
（[一致性](../glm-5-3-flash.md#一致性)），这正是让卸载值得的原因；上限是否美化了 peer 在下文测量。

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
（[Drafting](../glm-5-3-flash.md#drafting)），所以一个窗口是一行。

固定的组，`--diag-tier-vram 8`，读法相同：conv 12.53 对 **16.72**，prose 13.21 对 **19.74**，+33.5% 与
+49.4%，一个组的两个进程相差 0.3%，`TIER final` 行逐字节相同。所以上限不是让 peer 好看的原因；prose 读数更大
只是因为上限让单卡运行花掉 18-21%。