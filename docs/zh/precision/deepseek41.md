# DeepSeek-V4.1-Flash 精度

[English](../../precision/deepseek41.md)

DeepSeek 在哪里舍入、它的输出如何比较。导引：[DeepSeek](../models/deepseek41.md)。
方法：[质量套件](quality-suite.md)（首选）。本页的 KLD、PPL 与 top-1 数字用 [wikitext KLD](quality.md) 测量。

测试环境：400 W 的 RTX 5090 配 180 W 的 RTX 5060 Ti，121 GiB RAM。几何：隐藏维 5120，40 层，
384 个路由专家（top-6）加一个共享专家，128-token 窗口，两级 top-512 indexer，两层上的 Engram 表。

## 摘要

- **放置决定舍入。** 一个 GPU 专家与一个 CPU 专家相差约一层路由输出的 1%，所以不同的 RAM
  层大小可能改变文本。固定内存预算下的固定提示词精确重复。
- **起草不改变输出。** 放置固定时，验证窗口的每一行都逐位等于朴素 decode 的行。
- **对照 BF16：** 发布的 pack 得 KLD 0.2779、top-1 83.88%（[表](#对照-bf16-参考)）。

## 各阶段的舍入

| 阶段 | 格式 | 算术 |
|---|---|---|
| 路由专家（UD-IQ1_M） | IQ1_S、IQ2_XXS 或 IQ2_XS gate/up；IQ1_S、IQ2_XXS、IQ2_S 或 IQ2_XS down | q8_1 激活（GPU）、Q8_K（CPU）；fp32 缩放因子 |
| 路由专家（UD-Q2_K_XL） | IQ2_XXS、IQ2_XS、IQ2_S 或 IQ3_XXS gate/up；IQ2_XXS、IQ3_XXS、IQ3_S 或 MXFP4 down | q8_1 激活（GPU）、Q8_K（CPU；MXFP4：Q8_0）；fp32 缩放因子 |
| 路由专家（STQ PAIR1，布局 v8） | 16x16 Hadamard-128 旋转的 PAIR1 trellis tile（类型 192..212，1.50 到 4.00 bpw） | fp32 激活，fp16x2 码本解码与 fp32 累加（GPU）；带符号 15 位（`q15`）Hadamard-128 旋转激活、纯整数成对解码（在 scalar、AVX2、AVX2-VNNI 与 AVX-512 上逐位一致）、fp16 反量化与 fp16 GEMM（prompt）；截断的 SwiGLU 在 fp32 中 |
| 注意力与共享专家投影 | Q6_K、Q5_K 或 Q8_0 | q8_1（decode）；fp16 块缩放 int8 mma（prompt） |
| Engram 表 | IQ4_NL、Q5_K、Q6_K、MXFP4 或 MXFP8，每行 256 个值 | 在主机上反量化到 fp32 |
| 压缩器与 indexer 投影 | BF16 | fp32 激活与累加 |
| norm、router、超连接 | F32 | fp32 |
| 窗口行（最新的 128 个潜变量） | E4M3，每 32 值一个 2 的幂缩放因子（`--kv fp16`：fp16） | 解码到 fp16；fp16 tensor-core MMA 按每 32 维 / 16 键 tile 刷入 fp32，fp32 softmax 与合并（相对 fp32 约 3e-4 相对 RMS） |
| 压缩行 | E2M1，每 16 值一个 E4M3 缩放因子（`--kv fp16`：fp16） | 解码到 fp16；fp16 tensor-core MMA 按每 32 维 / 16 键 tile 刷入 fp32，fp32 softmax 与合并（相对 fp32 约 3e-4 相对 RMS） |
| indexer 键与 query | E2M1，每 32 值一个 2 的幂缩放因子（`--kv fp16`：fp16 键、fp32 query） | fp32 分数 |
| 输出头 | Q6_K | fp32 logits |

NVFP4 pack 在四行上不同：路由专家 NVFP4（E2M1 码，每 16 值一个 E4M3 缩放因子，每矩阵一个 FP32 缩放因子；
GPU 上 q8_1 激活，CPU 上 Q8_0），注意力与共享专家投影为 NVIDIA FP8 值的 Q8_0，Engram
表 MXFP4（E2M1 码，每 32 值一个 2 的幂缩放因子），输出头 Q8_0。它没有对照 BF16 打分。

阶段之间的所有激活都是 fp32。decode kernel 的输出不取决于多少 token 共享它的 launch（逐位）。

默认的 `--kv fp8` 下，注意力缓存按模型的参考方式舍入（`act_quant`、`fp4_act_quant`；代码来自 Project Maya，
经由 Strata）并保留码与缩放因子：每个位置 920 字节，而不是 fp16 的 3,200。码乘以其缩放因子精确等于
舍入后的值，所以缓存持有的就是舍入值的 fp16 副本会持有的，除了低于 fp16 范围的值。
logits 与把这些舍入值保留在 fp16 缓存中的构建逐位相等（贪心、固定放置、两张卡与一张卡、
200 个 token 的散文与结构化输出、一个 16,384-token 提示词）。`--kv fp16` 保留未舍入的值。

## 专家与放置

- **层级舍入不同。** 一个 GPU 专家与 CPU 上的同一专家相差约一层路由输出的 1%（q8_1 与 Q8_K
  舍入激活的方式不同）。所以哪些专家驻留可能改变一个 token。
- **可重复。** 放置只在 token 边界移动并跟随路由。固定内存预算下的固定提示词精确重复。
  不同的 RAM 层大小可能改变文本。
- **截断的 SwiGLU**（路由与共享）：gate 设上限，up 截断到 ±limit，`silu(gate) * up` 在 fp32 中。
- **STQ `v8` GPU 模式：** 单 GPU 与多 GPU `--gpu-mode split` 支持；`--gpu-mode peer` 被拒绝，因为 peer kernel
  取 `q8_1` 激活与逐层统一的步长。

## 提示词路径

提示词 chunk 跑 MMQ 乘积（q8_1、int8 mma、fp32 累加）。相对 decode 它们改变数值：

| 部分 | 改动 |
|---|---|
| 提示词 chunk 中的路由专家 | 不同的 int8 归约顺序 |
| 共享专家 | 每层约 1e-3 |
| 注意力投影 | 每层约 2e-3 相对 RMS |
| 压缩行 | 与 decode 相同的打包行（随机输入上逐位）；选中的 id 相同 |
| 稀疏注意力 | 解码行上的 fp16 tensor core（fp16 中精确），相对 fp32 为 2.1e-4 相对 RMS；逐位不依赖 token 数 |
| router logits | chunk >= 256 token 时用 `f32_rows_dot` 分块 FP32 kernel（对 double 参考 1.6e-5 最大绝对误差；10-chunk KLD 0.25891 对 0.26042，PPL 1.8583 对 1.8688）；相对 llama.cpp 批处理路径为 3.5e-4 相对 RMS |

有第二张卡时，每层的专家在两张卡之间切分，都走 MMQ。同一次 launch 中一个专家在任一张卡上给出
同样的位，但 MMQ 的 stream-k 切分取决于多少专家共享一次 launch，所以在 launch 之间移动专家会移动
任一张卡上的舍入。最后一个提示词行的 KL，两张卡，400 W + 180 W，RAM 层固定：

| 提示词 | 跨卡切分对主卡 launch | 主卡 launch 减半对整体 |
|---|---:|---:|
| 600 token | 2.9e-2 | 7.4e-3 |
| 2,500 token | 4.6e-3 | 1.8e-2 |
| 15,400 token | 9.4e-3 | 1.4e-2 |

减半 launch 的更小缓冲还把每层四个专家移入主卡归属的槽位。两种方式的贪心文本都在 3 到 24
个 token 后分叉。固定放置下的固定提示词精确重复。

对照 BF16（100 个 chunk，相同放置：归属主卡 34、第二卡 45、RAM 305），切分把分数移动在
噪声之内：

| 提示词专家 | PPL | KLD 均值 | Top-1 |
|---|---:|---:|---:|
| 仅主卡 | 3.0337 | 0.27693 | 83.93% |
| 跨卡切分 | 3.0378 | 0.27709 | 83.88% |

按 chunk 配对，KLD 差异为 +0.00016（95% CI -0.00113 到 +0.00145），top-1 -0.05 点（-0.24 到 +0.14）。

### 提示词跳过

第 20 层之后，一行只读它自己的 127 位置窗口与第 20 层的压缩行。因此距读取末尾超过 2,668 个
位置（20 × 127 + 128）的行在第 20 层的压缩器停下。`--no-prompt-skip` 运行每一行。

- 数学相同：8K 读取在层输出、最后一个提示词 token 与 60 个生成 token 上与完整读取逐位一致。
- 在真实读取中舍入会移动。最后一个提示词行对完整读取：8K、32K 与 64K 下 KL 2.4e-6、1.7e-4
  与 7.7e-5。完整读取上另一个 chunk 尺寸把同一行移动 KL 3.2e-5、8.4e-4 与 1.2e-3。
- 状态只在读取末尾保存或恢复。

## 验证窗口

`--spec` 一次运行至多 8 行（默认 6）。放置固定时（`--diag-tier-frozen --diag-tier-ram 304`），2、3、5
与 8 行的窗口中，每一行的 logits 都逐位等于朴素 decode 的，drafter 也一样。温度 1 的采样文本与
朴素 decode 一致。层级移动时，行的舍入如同任何放置下一样：强制走纯文本时，800 个 token 中
15 到 25 个散文挑选与 1 到 6 个 code 挑选不同。

提升落在哪里决定 CPU 之后计算哪些专家，所以它也移动舍入。只当它替换的那个专家的未使用查找
次数比主卡最老的专家多 1,280 次（而不是只要更久）时，才把提升的专家送到第二张卡，其得分在
对照 BF16 的噪声之内（100 个 chunk，归属主卡 35、第二卡 45、RAM 304）：any-longer 规则
KLD 0.27971，余量规则 0.27944，按 chunk 配对 -0.00027（95% CI -0.00199 到 +0.00144），
top-1 83.89% 与 83.77%（-0.12 点，-0.32 到 +0.07）。

## 对照 llama.cpp

Basalt 的 kernel 是同一张图自己的移植。相同权重上的逐层张量，相对 RMS：router logits 1e-7（decode），
超连接链 1e-7（decode）到 5e-5（prompt），`attn_out` 4e-3 到 1.1e-2（llama.cpp 自身的提示词噪声同量级）。
6,250-token 提示词上 top-512 选择重合 0.998。贪心解码在三个 fixture 中的两个上复现 llama.cpp 的前 16 个 token。

## 对照 BF16 参考

参考：[质量](quality.md#bf16-参考基准)。各 25,500 行；发布的 pack 在两张卡上（400 W + 180 W），
UD-Q2_K_XL 在一张卡上：

| Pack | PPL | KLD 均值 | KLD 中位数 | KLD p99 | Top-1 |
|---|---:|---:|---:|---:|---:|
| UD-IQ1_M（发布的 pack） | 3.0456 | 0.2779 | 0.0566 | 2.86 | 83.88% |
| UD-IQ2_XXS（发布，fp16 缓存） | 3.1074 | 0.2408 | 0.0408 | 2.53 | 85.15% |
| GSQ-RCO IQ2_XXS（测试，未发布） | 3.6353 | 0.4311 | 0.0894 | 4.39 | 79.97% |
| UD-Q2_K_XL（已转换，未发布） | 2.7356 | 0.1501 | 0.0201 | 1.76 | 88.42% |
| [STQ-1.75bpw-Q8Trunk](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt)（1.750 bpw，活跃 121.0 GiB） | 2.8691 | 0.2153 | 0.0304 | 2.59 | 86.23% |
| [STQ-FullLoopCoda](https://huggingface.co/florian862-art/DeepSeek-V4.1-Flash-1017-STQ-Basalt)（平均 2.139 bpw，活跃 145.6 GiB） | 2.7332 | 0.1518 | 0.0202 | 1.79 | 88.56% |

UD-Q2_K_XL 一行是一张 300 W 的 RTX PRO 6000 Blackwell Max-Q 配 121 GiB RAM（归属主卡 153、RAM 159、文件 72）。
STQ 两行是两张 300 W 的 RTX 5070 Ti 16 GB 卡配 183 GiB RAM（`--gpu-mode split --kv fp8`，0% 溢出）。

缓存舍入没有可测量的代价：同一运行加 `--kv fp16` 得 PPL 3.0387、KLD 0.2777、top-1 83.97%。

把 Engram 投影作为一个 MMQ GEMM、indexer 分数在 tensor core 上，改变的是提示词的舍入而不是它的
质量（有无这两项的相同行：PPL 3.0520 与 3.0492，KLD 0.2800 与 0.2791，top-1 83.81% 与 83.87%）。

FP16 tensor core 上的 decode 稀疏 MQA（`--kv fp8` 与 `--kv fp16`）同样在标量 FP32 kernel 之上保持
质量（`ppl_t=4`、固定放置下 40 个 chunk / 10,200 行：PPL 3.1531 对 3.1546，KLD 0.25867 对
0.25980，top-1 84.42% 对 84.47%）。

把 STQ CPU 激活直接量化到 `q15`（在 scalar、AVX2、AVX2-VNNI 与 AVX-512 上逐位一致）并在 prefill 中
批处理驻留的小型 STQ 专家，同样保持在之前 Q8_0 CPU 路径的噪声之内（STQ-1.75bpw-Q8Trunk 上 100 个
chunk / 25,500 行，一张 300 W 的 RTX 5070 Ti，`--expert-cache 520 --reproducible`，27% CPU 挑选：
PPL 2.8699 对 2.8682，KLD 0.21620 对 0.21561，按 chunk 配对 +0.00060，95% CI -0.00054 到
+0.00174；top-1 86.21% 对 86.22%，-0.01 点，95% CI -0.17 到 +0.15）。

提示词跳过不能用这种方式打分（512-token chunk）。在 64K 提示词上，其后的 200 个 token 与
`--no-prompt-skip` 十分接近（两次运行之间 KL 均值 6.2e-4）。

## 有损路由标志

这些标志做什么：[质量](quality.md)。这里 k 为 6，所以 `--route-tail-skip` 取 R 1 到 5（不带值 5），
`--route-prior` 把 LAMBDA 加到 `sqrt(softplus(logit)) + bias` 上，其值约为 0.5 到 3（不带值 0.1）。

两张卡（400 W + 180 W），默认放置（每层 384 个专家中的 RAM 层 308）。速度：
`basalt-bench -t conv,struct,prose --seed 1`，各一次冷运行（关跑两次，在其余之前与之后）；
每窗口 ms 是步时间，起草运气不会移动它。
CPU 与总线挑选：运行的 `TIER final` 行。质量：对照 BF16 基准的 100 个 chunk 门槛。

| 标志 | CPU / 总线挑选 | conv tok/s，ms/w | struct tok/s，ms/w | prose tok/s，ms/w | PPL | KLD | 相同 top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 关 | 5.0% / 2.6% | 93.7, 20.80 | 245.5, 23.32 | 97.7, 17.10 | 3.0482 | 0.2803 | 83.84% |
| `--route-prior 0.1` | 2.8% / 1.1% | 112.2, 17.67 | 274.8, 21.24 | 111.9, 15.33 | 3.0446 | 0.2824 | 83.87% |
| `--route-tail-skip 5` | 4.0% / 1.9% | 110.6, 19.04 | 260.9, 22.67 | 108.5, 15.64 | 3.0457 | 0.2799 | 83.86% |
| `--route-tail-skip 3` | 2.5% / 0.8% | 132.5, 16.09 | 283.6, 20.80 | 133.5, 14.09 | 3.0421 | 0.2865 | 83.70% |
| 两者（0.1，5） | 2.7% / 1.1% | 128.3, 18.33 | 274.1, 21.22 | 112.8, 14.77 | 3.0446 | 0.2808 | 83.99% |

两张卡上只有 7.6% 的挑选未命中两块 GPU，所以每个标志可比单卡时赢得更少、代价也更少：
`--route-prior 0.1` 把 conv 窗口削减 15%，代价 +0.002 KLD；`--route-tail-skip 5`（丢弃 31% 的
未命中）削减 8%，在门槛噪声之内；`--route-tail-skip 3`（丢弃 77%）削减 23%，代价 +0.006。
约 0.002 以下的 KLD 步是放置噪声：路由跟随层级，层级跟随运行的历史。

单卡上的 `--route-prior`：32 GB 卡上的 UD-IQ1_M 配 123 GiB RAM 层，475 W，对照 BF16 基准
（那里 2.7314 PPL）的 100 个 chunk，`--seed 1`，每行两次运行：

| `--route-prior` | VRAM 中的挑选 | PPL | KLD | 相同 top-1 | tg conv | tg struct | tg prose |
|---|---:|---:|---:|---:|---:|---:|---:|
| 关 | 69.8-70.9% | 3.0507 | 0.2800 | 83.77% | 66 | 108 | 70 |
| 0.1 | 81.0-81.2% | 3.0595 | 0.2847 | 83.68% | 82 | 216 | 83 |
| 0.25 | 86.3% | 3.1515 | 0.3082 | 83.24% | 93 | 284 | 96 |
| 0.5 | 91.2% | 3.4108 | 0.3787 | 81.03% | 125 | 307 | 121 |

0.1 增加 0.0047 KLD（该 pack 自身误差的 1.7%），换来 conv 上四分之一的速度提升与 struct 上翻倍；
0.25 用六倍的误差换几乎没有更多的提升。prefill 不动：批处理提示词路径不接受标志。收益随窗口的
宽度增长，因为五行窗口为它计算的每个专家向 CPU 要五行。20-chunk 快速检查把低提升夸大约一半
（它的文本更容易：那里基准 PPL 2.2717，对全部 100 个的 2.7314）。

复现（基准是 [basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases)）：

```sh
basalt-bench --model DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --gpu 0,1 --kld 100 --kld-base dsv41-bf16-base.kld -- --route-prior 0.1
basalt-bench --model DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --gpu 0,1 -t conv,struct,prose --seed 1 -- --route-prior 0.1
```