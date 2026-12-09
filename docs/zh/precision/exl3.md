# EXL3 packs

[English](../../precision/exl3.md)

用 `convert.py --exl3` 构建的 pack 以 EXL3 形式运行路由专家。导引：[Flash-Next](../models/qwen38-flash-next.md)、[Qwen4-35B-A3B](../models/qwen4-35b-a3b.md)。
转换：[Flash-Next EXL3 pack](../model-file/qwen38-flash-next.md#flash-next-exl3-pack)、[Qwen4-35B-A3B EXL3 pack](../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack)。下面的测量是 Flash-Next 的。
方法：[wikitext KLD](quality.md)；[质量套件](quality-suite.md)尚无 Flash-Next 参考。

测试环境：RTX 5080 16 GB（PCIe 4.0 x16）396 W，Ryzen 9 5900X，62 GB 系统 RAM，一张卡，默认标志。每个数字都注明其 pack。

EXL3 层与其他原生格式一样在主卡上运行 device-planned decode 尾部。单流窗口没有 PCIe 份额，
所以卡不持有的专家在 CPU 上运行；批处理窗口与路由标志（`--route-tail-skip`、`--route-prior`）适用。
EXL3 pack 没有暂存份额，也没有 CPU 预热。

## 路由专家

每个 blob 保留检查点的三个 mul1 trellis 与六个 fp16 `suh` / `svh` 向量。转换器按输出重排 tile
并保留它们的字。一个矩阵表示 `W = diag(suh) H inner H diag(svh)`，其中 `H` 是归一化的
128 宽 Hadamard 变换，`inner` 含 fp16 mul1 码本值。

转换器与 kernel 支持 1 到 8 的整数 K 与 1.5、2.5、3.5 的半整数 K。K 度量每权重的 trellis
比特数。gate 与 up 共享一个 K。down 可以用不同的 K。每一对都适用于层中的每个专家。
[文件布局](../model-file/qwen38-flash-next.md#flash-next-exl3-pack)

Basalt 拒绝 Arm64 构建上的 EXL3 专家，也拒绝第二块 GPU 处于 peer 或 split 模式时的 EXL3 专家。

| 路径 | 权重 | 激活与累加 |
|---|---|---|
| GPU decode | 精确的 fp16 码本值 | 每专家每矩阵一个 fp32 变换。每 128 个输入一个 2 的幂缩放因子与两个 fp16 值（`hi + lo`）。fp32 的 tensor-core MMA，`hi` 与 `lo` 各自求和。 |
| CPU | 码本的仿射形式，舍入到 fp16 之前 | 每专家每矩阵一个 fp32 变换。int16 激活，每 128 个输入一个缩放因子。每块精确的 int32 求和，在 fp32 中合并。 |
| prompt | 原始基下的 `W`，以 fp32 计算并一次舍入到 fp16 | fp16 GEMM。 |

两条 decode 路径都把 `amax < 2^-100` 的 128 输入变换块当作零。

## 其他张量

| 张量 | pack 格式 |
|---|---|
| 稠密投影、共享专家 | 以 double 重建 `W`。源 EXL3 K > 6 时用 Q8_0。K ≤ 6 时，由整 256 值块组成的行用 Q6_K，其余用 Q8_0。`--dense-q8-0` 为所有这些投影强制 Q8_0。 |
| 输出头、token 嵌入 | Q8_0。 |
| indexer q/k 投影、router、超连接矩阵、GDN alpha/beta、PLE key/value 投影 | BF16。 |
| norm、GDN 状态张量、卷积权重 | F32 或 F16。 |
| n-gram 表 | 检查点带 `ngram_embedding.safetensors` 时：它的 EXL3 行与 head 偏置，按存储（[下面](#n-gram-表)）。否则，或带 `--ngram-from-base` 时：基础 pack 的。 |
| tokenizer、drafter、vision | 从基础 pack 复制。 |

## N-gram 表

检查点的 `ngram_embedding.safetensors` 以 EXL3 ring 行保存这张表：一个 fp16 缩放因子与 160 步
K 比特（K = 1 到 8，`2 + 20K` 字节），类型 `180 + K`，以及每个哈希头一个 160 个 fp16 偏置的
向量，共 16 个头（`per_layer_token_embd.head_bias`）。转换器在对照基础 pack 检查文件的字节范围、
行数与哈希常数之后逐字节复制这些行；表的末尾可能是超出最后一个 head 词表的填充行，它们取
最后一个 head 的偏置，且没有哈希到达它们。`meta.exl3.n_gram_table` 记录 pack 有哪张表，转换时会打印它。行宽度不同的表被拒绝；`--ngram-from-base` 改取基础 pack 的。

CPU 把一个行解码为 fp32：该步状态处的 mul1 码本值，乘缩放因子，加该头的偏置。
行的读取与其他任何表类型一样。

## 实测

下面的 EXL3 pack 以 NVFP4-DQ8 pack 为基础转换。除 n-gram 表的 EXL3R_8 一行外，它们都用它的
Q8_0 n-gram 表，而不是检查点的。

### N-gram 表的行

带基础 pack Q8_0 表的 3.68 bpw pack（Qwen3.8-FN-EXL3-3.68）对带检查点 EXL3R_8 表的同一个 pack
（Qwen3.8-FN-EXL3-3.68-ng8）。质量是 [wikitext KLD](quality.md) 门槛，100 个 chunk，`--t 3`，
两者用相同的专家放置（`pcie_frac` 0.55）。速度是 RTX 5080 上 396 W 功率上限下的
`basalt-bench -t conv,struct,prose -p 16384 --seed 1`，一个构建一个会话，两轮交替（第一轮 / 第二轮）。

| 表 | 表大小（B） | KLD 均值 | Top-1 一致率 | PPL | 16K 提示词（tok/s） | conv（tok/s） | struct（tok/s） | prose（tok/s） |
|---|---:|---:|---:|---:|---:|---:|---:|
| 基础 pack 的 Q8_0 | 54,400,261,120 | 0.06300 | 91.99% | 3.3182 | 2,971 / 2,977 | 69 / 70 | 106 / 108 | 75 / 74 |
| 检查点的 EXL3R_8 | 51,840,248,832 | 0.06090 | 92.06% | 3.3091 | 2,948 / 2,951 | 73 / 72 | 108 / 108 | 73 / 73 |

在相同行上配对，检查点的表把 KLD 均值降低 0.0021（95% 区间 0.0010 到 0.0033，按 chunk 的
bootstrap）；top-1 一致率在 +0.07 点之内相同（-0.17 到 +0.32）。引擎把一个行解码到 fp32，
而 ExLlamaV3 把它舍入到 fp16，至多差半个 fp16 步。`exl3_ngram_parity`（在 K = 1 到 8 上与其
参考逐位相同，并与 `tools/convert/exl3.py` 的校验和相同）：通过。

### 对照 BF16 的质量

[wikitext KLD](quality.md) 门槛，100 个 chunk，`--t 3`。BF16 PPL 3.2733。

| Pack | KLD 均值 | KLD 中位数 | KLD p99 | Top-1 一致率 | PPL |
|---|---:|---:|---:|---:|---:|
| EXL3 3.18 bpw | 0.09678 | 0.02094 | 1.1101 | 90.00% | 3.3464 |
| EXL3 3.68 bpw | 0.06239 | 0.01338 | 0.7550 | 91.95% | 3.3154 |
| NVFP4-DQ8 | 0.05580 | 0.01207 | 0.6404 | 92.15% | 3.2886 |

### 速度

`basalt-bench -t conv,struct,prose --seed 1` 与 `-p 16384`，396 W 功率上限，所以每个 pack 都
像为用户那样放置它的专家层。EXL3 各行用 `--kv int8`，它们的 16K 提示词与 decode 数字来自
分开的命令。每次运行都是新引擎；两轮交替（第一轮 / 第二轮）。

下面的 EXL3 各行早于提示词反量化器的四专家 launch，后者在 475 W 的 RTX 5090 上把 16K 提示词
从默认 chunk 的 4,830 提到 5,108 tok/s、带 `--prefill 8192` 的从 4,058 提到 4,403，decode 保持
原样。所以它们的提示词列偏低约 5%。

| Pack | 16K 提示词（tok/s） | conv（tok/s） | struct（tok/s） | prose（tok/s） | SSD 上的专家 |
|---|---:|---:|---:|---:|---:|
| EXL3 3.18 bpw | 3,017 / 3,131 | 104 / 104 | 171 / 172 | 107 / 109 | 无 |
| EXL3 3.68 bpw | 2,952 / 3,104 | 87 / 88 | 136 / 136 | 92 / 92 | 无 |
| UD-IQ4_XS | 887 / 916 | 74 / 74 | 107 / 107 | 77 / 78 | 0.7 GiB |
| NVFP4-DQ8 | 1,103 / 1,203 | 52 / 51 | 74 / 72 | 49 / 47 | 13 GiB |

开始时约有 57 GiB 空闲 RAM，两个 EXL3 pack 都把 GPU 不持有的每个专家放进 RAM。3.68 bpw pack
正好在极限上：再少一点，RAM 预算就放不下自适应层的交换位（启动日志会说明），VRAM 命中率从
约 80% 跌到 20-55%，decode 下降约三分之一。

路由标志在 EXL3 pack 上可用，两者都有损。在 3.18 bpw 上，conv / struct / prose：
`--route-tail-skip 9` 为 118 / 191 / 118 tok/s；`--route-prior 0.5` 为 136 / 392 / 138 tok/s；
不带它们为 108 / 172 / 109 tok/s（各一次运行，质量未测量）。

### decode 时间花在哪里

bench 驱动的 serve 引擎上的 `--decode-timing`（conv 与 prose，`--seed 1`，475 W 的 RTX 5090），
每 token ms，由逐窗口行除以它的 token 数得出：`pool` 是主机对一层的专家池调用（非驻留专家的
CPU 解码），`wait` 是主机等待 GPU 到达下一层，`draft` 是 MTP 窗口。窗口的每一 ms 都是其中之一：
主机在专家池与等待 GPU 之间交替。

| Pack | fixture | ms/token | pool | wait | draft | tokens/window |
|---|---|---:|---:|---:|---:|---:|
| EXL3 3.68 | conv | 5.00 | 2.58 | 1.91 | 0.23 | 2.48 token / 3.23 行 |
| NVFP4-DQ8 | conv | 4.68 | 2.45 | 1.62 | 0.21 | 2.82 token / 3.46 行 |
| EXL3 3.68 | prose | 4.90 | 2.16 | 2.21 | 0.24 | 2.21 token / 2.94 行 |
| NVFP4-DQ8 | prose | 4.09 | 1.55 | 1.96 | 0.24 | 2.25 token / 2.87 行 |

专家池至少占每一行的一半，而 EXL3 就输在这里。放大它的是两件事：一层必须有多少专家在 CPU 上
解码，以及一个的代价。

| Pack | 缓存 | 每槽位字节 | 每层窗口未命中（conv / prose） | 每次未命中的池（conv / prose） |
|---|---:|---:|---:|---:|
| EXL3 3.68 | 10,575 个槽位，21.84 GiB | 2.21 MB | 1.95 / 1.36 | 68 / 73 µs |
| NVFP4-DQ8 | 8,743 个槽位，22.51 GiB | 2.64 MB | 2.97 / 1.57 | 48 / 46 µs |

EXL3 的 blob *更小*、未命中 *更少*，却仍然每次未命中付 1.5 到 1.6 倍：blob 是 32 GB/s，
对 NVFP4 的 55 GB/s，因为一个 trellis 专家要花约 550 µs 的一个核心（见 [CPU kernel 耗时](#cpu-kernel-耗时)；
专家服务单个 token 时为 331 µs，见下），而 i-quant 的一个只是移位加乘，且这类 CPU 也没有
AVX-512 可以加宽。所以专家池受限于 trellis 解码的计算，而不是内存，且每层 1-2 个专家时它只
达到 15-worker 理想值（550 µs / 15）的约一半。

那就是全部的差距：`--adapt-swaps`（它用驻留换不到别的东西）在 EXL3 conv 上端到端地移动它。
命中率 83.3%（每层窗口 4.38 次未命中，池 11.71 ms/窗口）给出 161 tok/s；默认的 96 个交换、
92.7% 与 6.41 ms，给出 200；256 个交换、93.1% 与 6.02 ms，给出 208。每买回一次未命中约值
每 token 0.4 ms。

`gdn_commit_lazy` 不是一项独立的代价。它在 MoE 块旁边的第二条 stream 上运行，一旦它的提交项
被认领，它的 L2 预取循环就打开 combine 的 `cseen` 标记（combine 等待 CPU 池时是
`ring | 0x80000000`，对等卡的行是 `ring | 0x40000000`），并在它们清除时结束，所以它的 launch
时间量的是池的等待：同一 kernel、同一二进制、同一数量的一次 launch 上，64 µs 对 NVFP4 的 35。
修复必须让 CPU 解码更便宜或更罕见；重排 GPU 一侧的任何东西都移动不了它。

#### 池的等待能被隐藏吗？

不能，对单个序列。EXL3 conv 上的 `--wait-stats`，200 个窗口：每窗口 48 层，等待 kernel 在
68.8% 的层上等待，等待时每层 123.15 µs（其中 122.67 是池），每窗口 5.911 ms，而 CUDA0 的工作
在门铃之后 52.05 µs 完成。所以等待暴露在 GPU 前面，而不是排在它后面。

一层无法打破的链是 `attention + hc + router` -> 池的行 -> combine -> 下一层。
`start_split_multi_native` 只能换来与不读这些行的 GPU 工作的重叠，而命中路径是唯一这样的
工作；`HitPhase::Launch` 已经把它放在池前面，就是上面的 52 µs。去掉等待会把 conv 从每 token
5.03 降到 2.46 ms（约 400 tok/s），而 GPU 上没有东西可以放在它旁边；把门铃移到一个设备字只是
移动等待。

#### 一次未命中的代价，逐条指令

conv bench 下整个引擎上的 `perf`（`--seed 1`，475 W），所以份额也覆盖 prefill 与加载，说的是
池的周期花在哪里，而不是一个窗口花什么：trellis 行 kernel 是池工作的 85%（`rows_nt1` 占进程
花掉的每个周期的 25.7%，`rows_nt<2>` 5.5%，`rows_nt<3>` 1.4%），`prep_avx2` 1.1%，以 `memmove`
搬运的激活与输出行 3.2%，`wait_ready` 9.1%，worker 自身的认领与停放时间 38.5%。其余都在噪声
之下：专家 down 输入的量化与逐专家的分派各 0.5%。

这台机器（Core Ultra 9 285K，无 AVX-512）上的 `exl3_cpu_parity --bench`，3.5 bpw，单线程，
单个专家：

| tokens | 每专家 µs | 权重 GB/s | 每 token 边际 µs |
|---:|---:|---:|---:|
| 1 | 330.7 | 6.56 | 331 |
| 2 | 393.1 | 5.52 | 62 |
| 3 | 448.0 | 4.84 | 55 |
| 4 | 500.9 | 4.33 | 53 |

第一个 token 花 331 µs，之后每个只花 53 到 62，所以**单 token 未命中的 83% 是逐专家的 trellis
状态解码**——这一部分不取决于专家服务多少 token：276 µs 共享，每 token 55 µs。一个 decode
窗口有 2.5 个 token、每层 1.95 次未命中，所以池做的大部分是共享部分。

那个共享部分没法靠改 kernel 变便宜。bench 上的 `perf stat`：42.3 G 个周期里 196.6 G 条指令，
**每周期 4.64 条指令**，L1 加载未命中占加载的 0.011%，这些指令上有 1.2 M 次 LLC 未命中。这个
kernel 受限于发射，没有内存停顿可去，所以更宽的 gather、用对齐窗口取代 `boff` 偏移窗口、一遍
扫过 tile 而不是八遍、或者避免一次 copy，都买不到什么：它们都不是周期花去的地方。发射受限的
trellis 解码只能靠每权重发射更少的指令来削减，而两条路都关着——直接喂 madd 的布局是另一个
pack，同样的专家位必须解码到同样的值，所以字节不能变；AVX-512 能把每 16 权重的指令减半，但
这类 CPU 上没有。剩下的是每 16 权重每组 2 次窗口加载、一对 `palignr`/`pshufb` 与 4 个
`mullo`/`maddubs`/`madd` 三元组，每 tile 8 组。这就是格式本身，不是浪费。

所以未命中留了下来：每层窗口 645 µs 的核心时间（1.95 个专家，每个 330.7）变成 123 µs 的墙钟
时间，5.2 倍加速，而单个专家的完美切分是 22 µs。其余的差距是池的调度，[上面的小节](#池的等待能被隐藏吗)
表明没有任何排序能隐藏它。

#### 反量化器在 GEMM 旁边运行

提示词路径在每个路由专家的 GEMM 之前把它的 trellis 转成 fp16（每个专家 13 MB 的 gate/up 与
3.3 MB 的 down）。那个变换过去坐在计算 stream 上、位于上一个专家的 GEMM 与它自己的 GEMM 之间，
所以全都没有被隐藏。反量化环现在两批深（`DQ = 8`），反量化器在它自己的 stream 上运行：一批的
槽位在前面一批还在读环的另一半时制作，计算 stream 在槽位的第一个 GEMM 之前等它的 `dq_done`
事件，反量化器在再次写槽位之前等它的 `dq_free` 事件（在槽位最后一个 GEMM 之后记录）——所以
没有 launch 在槽位写入之前读它，或写入仍在被读的槽位。

`--prefill 16384`，EXL3 3.68，交错 A/B，六对，`--seed 1`：带重叠是
**6,379 6,383 6,384 6,408 6,414 6,411**，对串行是 **6,223 6,213 6,231 6,253 6,242 6,246**
——+2.6%，且每一对都分开：最慢的重叠运行快过最快的串行运行。decode 未动，正如 prefill 改动
本应留下的：每 conv 窗口 68.4 对 66.5 ms，prose 65.9 对 64.2，struct 100.0 对 98.8。提示词
处理仍比 i-quant pack 慢约三分之一（同一会话里 9,367 与 9,471），所以重叠收窄的是 EXL3 自身的
提示词时间，而不是格式差距。

### device-planned 尾部的质量

EXL3 3.18 bpw，[wikitext KLD](quality.md) 门槛，100 个 chunk，`--t 3`。device-planned 尾部把
host-planned 路径经 PCIe 读取的专家移到 CPU，所以 GPU 与 CPU kernel 舍入不同的专家。与那条
路径在相同放置下配对：device-planned 尾部的 KLD 均值 0.09752、top-1 一致率 89.87%、PPL
3.3501。配对差异（device-planned 减 host-planned）是 KLD +0.0003（95% 区间 -0.0006 到
+0.0014）与 top-1 +0.12 点（-0.09 到 +0.33）。

### kernel 一致性

decode 一致性使用 Flash-Next 的专家几何与双精度参考。聚合相对误差是
`sum(abs(got - ref)) / sum(abs(ref))`。

| 路径 | 覆盖 | 通过条件 |
|---|---|---|
| GPU decode | 全部 11 个 K 值与 7 个混合 gate/down 对 | 聚合相对误差 < 1e-4 且元素相对误差 < 1e-3。在其通过的各种宽度与位置上逐位相同。 |
| GPU 提示词反量化 | EXL3 权重重建到 fp16 | 在双精度权重的 0.52 ulp 之内。 |
| CPU decode | 全部 11 个 K 值，标量与 AVX2 | 聚合相对误差 < 1e-3 且每行误差 < 1e-2。AVX2 与标量逐位相同，且跨批处理位置相同。 |

没有 AVX-512 kernel：AVX-512 CPU 运行 AVX2 的那个。

### CPU kernel 耗时

单个专家（该 K 下的 gate、up 与 down），4 个 token，单线程，Ryzen 9 5900X 上的 AVX2，5 次运行的
中位数（`exl3_cpu_parity --bench`）。

| K | 每专家耗时（µs） |
|---:|---:|
| 3.0 | 538.0 |
| 3.5 | 547.5 |
| 4.0 | 551.8 |