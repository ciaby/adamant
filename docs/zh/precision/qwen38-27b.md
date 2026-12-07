# Qwen3.8-27B 精度

[English](../../precision/qwen38-27b.md)

稠密堆栈用什么计算、在哪里舍入、以及对照 BF16 模型的代价。
方法：[质量套件](quality-suite.md)（首选）。本页的 KLD、PPL 与 top-1 数字用 [wikitext KLD](quality.md) 测量。

## 权重

发布的 pack，来自 QUASAR 的量化感知检查点（[模型文件](../model-file/qwen38-27b.md)）：

| 张量 | 存储为 | 来自 QUASAR 的检查点 |
| --- | --- | --- |
| MLP gate、up、down；GDN qkv、z、out；attention q、k、v、o | NVFP4_PLANES（E2M1、每 16 值一个 UE4M3、每矩阵一个 FP32） | 逐位（FP32 缩放因子是 1 / weight_global_scale，舍入一次） |
| 输出头 | F8_E4M3 行（E4M3 码、每行一个 FP32：amax / 448） | 它的 BF16 值舍入到最接近、一次 |
| GDN a、b | BF16 | 它的 NVFP4 值舍入到最接近、一次（相对 2^-9 之内） |
| GDN conv；norm | BF16、F32 | 按存储（norm 带折入的偏移，精确） |
| token 嵌入 | BF16，在页锁定 RAM 中 | 按存储 |
| MTP 层、block drafter | 从 BF16 的 Q8_0；block drafter 的投影在加载时舍入到 NVFP4（它的 conv 保持 Q8_0） | 只起草：不能改变输出 |

从 NVIDIA 的检查点转换的 pack 把它的 MLP 与输出头存为 NVFP4_PLANES、GDN 与 attention 投影存为
F8_E4M3（E4M3 码、每矩阵一个 FP32），两者逐位；其余如上。

## 各阶段的舍入

- **乘积：** NVFP4 矩阵：decode 窗口中每个 E2M1 码乘它的 UE4M3 组缩放因子被精确转换为 bf16，
  并在 bf16 tensor core 上乘窗口的 bf16 行、fp32 累加；提示词 chunk 在每个 chunk 上经 W4A4 运行
  它们：每行舍入到 FP4（E2M1、每 16 值一个 UE4M3 缩放因子、对照每行一个 FP32 缩放因子
  amax / (6 x 448)）并在 FP4 tensor core 上乘、fp32 累加，GDN 与 attention 乘积写 BF16 行供下一
  步。NVFP4 矩阵的 FP32 缩放因子施加到它的 fp32 输出。FP8 行 head 只在 decode 窗口运行（提示词
  chunk 给不出 logits；它的末个 token 作为 decode 窗口运行）：码精确转换为 bf16、乘窗口的 bf16
  行、fp32 累加、每个输出行乘它所在行的 FP32 缩放因子。F8_E4M3 投影（NVIDIA 的 pack）：提示词
  chunk 中激活每行舍入到 E4M3 一次（缩放因子 amax / 448）并在 FP8 tensor core 上乘（W8A8，如
  NVIDIA 的检查点所指定；它的静态 input_scale 没有被使用）；decode 窗口中如 head，矩阵的 FP32
  缩放因子在最后。
- **线性 decode 窗口：** 一行的乘积按矩阵形状固定的 K 切片求和并按顺序相加，而注意力只按位置
  切分一行的 cell，所以一个 token 的算术在起草窗口与朴素解码中相同：带起草的贪心输出逐位等于
  朴素贪心，单独或挨着其他槽位。经提示词路径读取的 token 与解码的舍入不同，所以这在每个请求以
  相同方式读取相同提示词时成立。思考预算在其末个 token 停止引擎、答案继续引擎自己的状态，所以
  那里也成立。服务器切掉一个思考循环时，引擎越过切点写出的 token 经提示词路径再读一次，那个回
  复的末位在运行之间可能不同。
- **GDN：** fp32 状态与 conv 历史。Decode 窗口把被接受的行回放进状态；提示词 chunk 运行分块
  delta 规则、q/k 为 BF16、状态为 fp32（与 Flash-Next 共享）。提示词的 a/b 投影（BF16 权重）把
  归一化行作为两个 bf16 项在 tensor core 上取（约 fp32 的精度），门控在同一 kernel 中施加。
- **注意力：** K 与 V 存为 fp16，或经 `--kv int8` 存为 int8 码与每 64 值一个 fp16 缩放因子
  （amax / 127，码对照存储的缩放因子舍入到最接近）；经 `--kv-resident` 时 RAM 中的位置从它们
  所在处读取、相同字节相同顺序（每个位置都在卡上时逐位的输出）。经 `--kv nvfp4` 时每 16 值取
  一个 E4M3 缩放因子（amax / 6）与对照它舍入到最接近的 E2M1 码；K、以及每个对照它读取的 query，
  先经归一化的 256 点 Hadamard 变换旋转（正交归一，所以点乘在舍入前不变），V 按原样存储。
  Decode 经 fp32 点乘与 softmax 读取它们（int8：码 x 缩放因子在 fp32 中；nvfp4：码 x 缩放因子
  在 fp32 中精确、随后 fp16），每次 64 个 cell、按固定顺序折入。nvfp4 缓存上的提示词 chunk 先
  把该层的位置按 int8 缓存的规则舍入到 int8、存进一个全模型单副本，并按下面读取它。
  提示词 chunk、fp16 缓存：QK^T 经 tensor core 上的 fp16 q 与 k、fp32 累加；P V 经 fp16 p 与
  v、每个 32 cell 的 tile 在 fp16 中求和并加到 fp32 输出。int8 缓存：q 每 64 值舍入到 int8
  （amax / 127）、每个 64 值组的整数和乘两个缩放因子在 fp32 中；P V 经 8 bit（Infernix 的
  prompt-pv8）：每个 64 值 V 组中每个概率乘它 cell 的 fp16 缩放因子、对照 64 cell tile 中该行的
  最大乘积舍入到 u8（255 = 那个最大值）、乘存储的 V 码经 int8 tensor core、精确 int32 和、缩放
  回 fp32 输出；长提示词切分 cell 并在 fp32 中合并切分。Softmax 在 fp32 中。对照串行 decode
  测量（提示词路径对同一提示词逐 token、int8 KV、自然文本、NVIDIA 的 pack）：16,023 token 时
  KL 0.059、64,023 时 0.016、相同的 next token（各一行、两条路径都是 BF16 激活）。下面门槛的
  int8-KV 行读这条路径。
  带实验性的 `--kv k8v5` 时两侧都经归一化 Hadamard 变换旋转并存为 Q8_0 K 块（每 32 值一个 fp16
  缩放因子）与 Q5_1 V 块（每 32 值一个 fp16 缩放因子与最小值）；每个 query 经相同方式旋转、注意
  力输出在 softmax 之后、gate 之前旋转回去一次。Decode 直接读块（fp32 点乘与 softmax）、提示词
  chunk 把解码的块作为 fp16 tile 暂存给 tensor core。不配合 `--kv-resident`、且只单卡。
- **残差与 norm：** 提示词 chunk 把残差流保持为 BF16（每次相加在 fp32 中、舍入一次）并在 kernel
  之间传递 BF16 激活（qkv、z、conv 输出、q/k/v、给 GDN a/b 的归一化行）；norm 与 softmax 在
  fp32 中。Decode 窗口按相同规则把残差保持为 BF16（每次相加在 fp32 中、舍入一次、在窗口 gemm
  的 epilogue 中），乘积读的是产生它们的 kernel 写出的 BF16 行。

## 对照 BF16 的质量

参考：[质量](quality.md#bf16-参考基准)。100 个 chunk、25,500 行、一块 400 W 的 RTX 5090。

| Pack | PPL | KLD 均值 | KLD 中位数 | KLD p99 | Top-1 |
|---|---:|---:|---:|---:|---:|
| QUASAR、每个投影 NVFP4、head FP8 行（发布的 pack）、`--kv fp16` | 6.8388 | 0.0262 | 0.0119 | 0.252 | 92.82% |
| 相同、`--kv int8` | 6.8260 | 0.0259 | 0.0118 | 0.252 | 92.89% |
| 相同、`--kv nvfp4` | 6.8600 | 0.0283 | 0.0134 | 0.267 | 92.69% |
| 相同、`--kv k8v5` | 6.8333 | 0.0259 | 0.0120 | 0.252 | 92.90% |
| head 舍入到 NVFP4 的 QUASAR（`--head nvfp4`）、`--kv fp16` | 6.8622 | 0.0312 | 0.0168 | 0.265 | 91.83% |
| 相同、`--kv int8` | 6.8498 | 0.0308 | 0.0168 | 0.267 | 91.87% |
| NVIDIA 的检查点：NVFP4 MLP 与 head、F8_E4M3 GDN 与 attention、`--kv fp16` | 6.7843 | 0.0239 | 0.0128 | 0.209 | 92.52% |
| 相同、`--kv int8` | 6.7814 | 0.0240 | 0.0129 | 0.203 | 92.56% |
| 参考（一次转换器实验、FP32 提示词行）：head Q8_0 的 QUASAR、接近它的 BF16 值、`--kv fp16` | 6.8335 | 0.0256 | 0.0111 | 0.257 | 93.13% |

head 承载 QUASAR 差距的大部分：把它的 BF16 head 舍入到 NVFP4 对照 Q8_0 head 花费 KLD 0.0058，
而 FP8 行（每行一个 FP32 缩放因子）以卡上多 0.55 GB 拿回其中大部分。对照 NVIDIA 的 pack、
QUASAR 的 top-1 更高、中位数更低，NVIDIA 的均值与 p99 更低。NVIDIA 的 GDN 与 attention 投影保
持 8 bit、QUASAR 的取 4；QUASAR 的权重在卡上少占 2.4 GiB、decode 更快
（[导引](../models/qwen38-27b.md#速度)）。

基础在相同行上得 6.7411。每个 chunk 的前一半作为一个 257 行提示词读取、被打分的行随后对照它解
码，所以每个被打分行的缓存与循环状态都是提示词路径写的、NVFP4 矩阵经 W4A4、任何 chunk 长度
（检查点与 Infernix 都如此）。Decode 从不使用它。

`--kv k8v5` 在这些行上对照 int8 与 fp16 缓存都无损：在 100 个 chunk 上配对、dKLD 对照 int8
+0.00008 [-0.00041, +0.00058]、对照 fp16 -0.00041 [-0.00102, +0.00016]、top-1 +0.01 与 +0.06
点（区间包含 0）。它的 p99.9 比两者都低（0.67 对 0.69 与 0.74）、而一行的最大值更高（6.08 对
3.96 与 6.67）。同一格式的两次运行、以及 T 3 窗口对 T 1（5,100 行中 5,100 行），逐行相同。
16,384 token 时 prefill 为 11,256 tok/s、对照 int8 的 14,126 与 fp16 的 12,246；struct decode
为 789 tok/s、对照 811 与 830。

## 两张卡

`gpu-mode peer` 与 `gpu-mode split` 给出单卡的 token、贪心、65,536 上下文、在 conversation、
struct、prose 与一个 16,672-token 提示词上（`tools/gpu_identity.py` 对照 `--gpu 0`）：第二张卡
在主卡的相同行上运行主卡的 kernel。

## 超过 262,144 的上下文

`--rope-scaling yarn --rope-scale F` 经 YaRN 旋转每个 query 与 key，如 transformers 的 Qwen3.5
rotary 与 llama.cpp 的 `rope_multi` 对交错 M-RoPE 所做：32 个旋转对中每个保持它训练的频率（对 0
到 14 默认值、训练的 262,144 上 beta 32 与 1）、取它的 1/F（对 22 到 31）或之间的混合、随它旋
转的位置 (t, h, w) 而定，而 cos 与 sin 缩放 0.1 ln F + 1。频率在双精度中一次算出；提示词 chunk
与 decode 窗口经相同的表旋转。每个位置都经缩放方式旋转、短的也如此，那里花费一点（门槛、20 个
chunk、`--kv int8`；llama.cpp 的 YaRN 对 unsloth 的 Q4_K_M、相同文本、作为尺度）：

| | PPL | KLD 均值 | Top-1 | llama.cpp PPL |
| --- | ---: | ---: | ---: | ---: |
| 关 | 7.0321 | 0.0257 | 93.14% | 6.9154 |
| `--rope-scaling yarn --rope-scale 2` | 7.0708 | 0.0274 | 92.73% | 6.9339 |

越过训练长度后、藏在一个 380,541-token 提示词的 10%、50% 与 90% 处的口令（合成填充、
`--max-context 400000 --kv int8`、YaRN x2）在每个深度都被找到、以及在 500,573 token 的 25% 与
75% 处（`--max-context 524288 --kv-resident 200000`）。

## 带草稿的采样

给出不带 `seed` 的采样请求（温度高于 0、`top_k` 1 到 64）经投机采样起草。block drafter 从它自
己的分布 q 抽取每个草稿、即它的选择器分数在请求温度下对它的 16 个候选的 softmax、在它自己的一个
Philox 流上。窗口以概率 min(1, p(d) / q(d)) 保留草稿 d、p 是采样器链之后目标行的分布，并在第一
个不保留的草稿处从 max(p - q, 0)（重归一化）抽取 token；草稿全被保留的窗口从 p 抽取它的末个
token。每个 token 于是精确具有 p 的分布。`sampler_drawn_parity` 在引擎运行的每个采样器实现上检
查它：每例 180,000 次抽取给出离 p 0.001 到 0.003 的全变差距离（采样噪声）、并按 min(p, q) 之和
的频率保留草稿。

发出哪些 token 取决于草稿、也取决于草稿策略从测量的往返时间挑选的窗口。带 `seed` 的请求经
DFlash 2 改保持朴素规则（drafter 的最佳候选、在行自己的抽取是草稿处保留）、所以它的回复在任何
窗口都相同。贪心请求、`top_k` 0 或高于 64、lookup 草稿与 MTP drafter 也保持朴素规则、它也是精
确的。

## UBTree 验证

UBTree 使用相同的目标权重。它的分支验证器经祖先贡献计算循环状态、这相对线性窗口重排浮点运算。
贪心输出因此可能与朴素解码不同。至少八分之七的节点在一条路径上的提案保留这条路径、并使用普通
的因果验证。采样请求使用因果链、保持按 token 位置索引的随机抽取。不带 seed 的窄列表使用上面描
述的拒绝采样器、64 个选择器候选。

在 100 个固定 wikitext chunk 上（25,500 个被打分行、int8 KV）、经祖先 kernel 运行的 T=3 教师强
制窗口、对照相同行经线性验证：

| 验证器 | 平均 KLD | Top-1 | PPL / BF16 PPL |
| --- | ---: | ---: | ---: |
| 线性 | 0.025851 | 92.890% | 1.012593 |
| 祖先 | 0.025724 | 92.863% | 1.012512 |

配对差异、带 10,000 个整 chunk bootstrap 样本的 95% 区间：KLD -0.000126
[-0.000336, +0.000013]、top-1 -0.027 个百分点 [-0.102, +0.047]、PPL 比率 0.999919
[0.999686, 1.000151]。这些行上没有检测到显著的质量变化。参考是
`qwen38-27b-bf16-base.kld`、SHA-256
`9ffb3bd9ca44bd10b7fbf1f52b6691aad929778704299f084e65fdd19e482f30`。诊断运行向
`basalt-bench --kld 100 --kld-t 3 --kld-base BASE -- --kv int8 --spec 5` 加 `--diag-tree-verify`。

这些教师强制窗口是链；分支循环也在 16 与 32 节点上对照双精度 CPU 参考检查、27B 几何下最大相对
误差 2.52e-6。这是 wikitext 检查、不是完整的聊天质量套件。

## 与 Hugging Face 的一致率

四个短提示词（5、15、21 与 60 token；最后一个是聊天模板的问题）、每个位置的 logits 经 decode
路径、对照 Hugging Face transformers 自己的 Qwen3.5 模块在 CPU 上经 fp32 运行、NVIDIA 的 pack
的 NVFP4 与 FP8 权重已反量化（`basalt --diag-serial-prompt --diag-logits`）：

| 提示词 | 位置 | Top-1 一致率 | 平均 KL | 最大 KL |
| --- | --- | --- | --- | --- |
| 0 | 5 | 5 中 5 | 0.0001 | 0.0001 |
| 1 | 15 | 15 中 15 | < 0.0001 | 0.0001 |
| 2 | 21 | 21 中 21 | < 0.0001 | 0.0002 |
| 3（chat） | 60 | 59 中 60 | 0.0010 | 0.013 |

提示词路径的末位置在全部四个上 top-1 相同、纯文本上 KL 至多 0.001、聊天提示词上 0.11、那里的
提示词 MLP 经 FP4 读它的行。作为尺度、BF16 模型对照 NVFP4 权重的相同参考运行：101 个中 91 个
top-1、纯文本上平均 KL 0.01、聊天提示词上 0.18：检查点的量化、不是引擎。