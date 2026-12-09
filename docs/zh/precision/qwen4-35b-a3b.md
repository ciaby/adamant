# Qwen4-35B-A3B 精度

[English](../../precision/qwen4-35b-a3b.md)

Qwen4-35B-A3B 的 `qwen4exp` pack 对照 BF16 模型的代价。每个阶段在哪里舍入是 Flash-Next 的
（[计算细节](qwen38-flash-next.md#各阶段的舍入)）按本模型的宽度；方法是
[质量套件](quality-suite.md)。

- **起草：** 开任一 drafter 的贪心输出与朴素解码逐位相同。带 pack 草稿词表的 DFlash 2 drafter
  只提出列出的与上下文行的 token：它们的分数是全 head 的，所以只有草稿改变、验证保留的从不改
  变。请求从另一个槽位的 checkpoint 开始时，DFlash 2 留出不曾被复制的草稿历史；只提交自己尾部的
  prompt chunk 把这个下限移过缺口。单槽位服务为 checkpoint 恢复与会话恢复保留通常的 draft 窗口。
- **MTP 提示词 K/V：** 需要至少 64 个 drafter cell 的 prompt chunk 在按提示词工作区定尺寸的批处理 pass 里计算它们的
  K/V；更小的 chunk 走 drafter 自己的 decode pass。MMQ 构建出来且放得下的地方，批处理 pass 的输入分支与 K/V 投影经
  MMQ 用 drafter 的 Q8_0 矩阵，而 drafter 自己的 decode 用 mmvq，所以这些 cell 接近 decode 的、不是逐位相等。
  attention 的 hyper-connection 读取经 drafter 自己的 FP8 读取用 pack 的 E4M3 `hc_fp8` 行，这给每个 token 在任何窗口
  宽度下相同的位；带 BF16 hc 矩阵的 pack 走它的 BF16 读取。只有草稿依赖这些 cell：目标验证每个草稿，所以输出不变。
- **批处理：** 每个槽位的 token 逐位等于它单独时的 token（`tools/batch_identity.py`，2、8、16 与
  64 槽位）。

## 各阶段的舍入

| 阶段 | 格式 |
| --- | --- |
| 路由专家 | NVFP4（E2M1 码、每 16 值一个 UE4M3 缩放因子、每矩阵一个 FP32 缩放因子）：从 BF16，对照每个专家输入的统计舍入（`--expert-stats`：加权缩放因子与 GPTQ 误差反馈，发布的 pack），否则每 16 值取最小平方误差的缩放因子；NVFP4 检查点则用检查点自己的码与缩放因子 |
| 路由专家、MXFP8 pack（`--experts-mxfp8`） | MXFP8（E4M3 码、每 32 值一个 UE8M0 缩放因子），从 BF16 一次舍入，缩放因子把每块的最大幅值带进 448 之内：对照 BF16 每矩阵 2.66% 的相对 RMS（Q8_0 0.56%、发布的 NVFP4 9.2%）；最小平方误差的缩放因子搜索给出相同的码。decode 用 bf16 激活读取它们，提示词路径用 MXFP8 激活 |
| 稠密投影（attention、GDN、QSA、共享专家）、indexer q 与 k | int8 行、每行一个 FP32 缩放因子（amax / 127），各层 attention、GDN 与共享专家投影的唯一副本（`--dense-i8 only`）；不带它构建的 pack 持有 Q6_K 或 Q8_0。提示词路径在 int8 tensor cores 上运行 Q8_0，它的 16-bit 激活每 32 值舍入（amax / 127），Q6_K 作为 FP16 乘积 |
| Router、GDN alpha/beta、indexer、PLE key/value | 按存储的 BF16 |
| 超连接 down 与 up 矩阵 | E4M3 行、每行一个 BF16 缩放因子（`hc_fp8`），从 BF16 舍入一次，它们的唯一副本；提示词路径每个 token 把它的激活舍入到 E4M3（amax / 448） |
| n-gram 表（PLE） | IQ4_NL（`--ple-q iq4_nl`）：每 32 值一个带符号 fp16 缩放因子，按 x² 加权的 16 个候选里最小平方最好的一个，所以正峰可以取码本的 -127 端；否则 Q8_0 |
| 输出头 | int8 行、每行一个 FP32 缩放因子（amax / 127），从 BF16 舍入一次（`head_i8`），它的唯一副本 |
| token 嵌入 | Q8_0 |
| MTP drafter | Q8_0 与 BF16 稠密；Q2_0 专家 |
| DFlash 2 drafter | fc、q、k、v、o、gate、up、down Q8_0；卷积的 kernel 投影与选择器 BF16（只起草：目标验证每个草稿） |
| KV 缓存 | fp16（默认）、int8 或 nvfp4（经 FWHT-256 旋转，然后 E2M1 码、每 16 值一个 E4M3 缩放因子；[KV 缓存](#kv-缓存)）；`q4_0`、`k8v4` 与 `k8v5` 被接受但在本模型上未测量 |

## 对照 BF16 的质量

### 专家舍入

参考是 vLLM 中的 BF16 模型、经[质量套件](quality-suite.md)的对话教师强制（这里是 chat 与
multilingual 集加 20 个 code 对话、139,711 个 assistant 行）：每个 assistant 行上它的 top-K log
概率。pack 在 RTX 5090 上经 decode 路径打分、`--ple-io ram`。它们只在路由专家的舍入方式与
n-gram 表的格式上不同；它们的稠密投影是 Q6_K 或 Q8_0，而发布的 pack 持有 int8 行。

| 专家 | n-gram 表 | KLD 均值 | Top-1 | chat KLD | multi KLD | code KLD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Model Optimizer 的规则（缩放 amax / 6） | Q8_0 | 0.1191 | 90.87% | 0.1230 | 0.1488 | 0.0197 |
| 最小平方缩放因子 | Q8_0 | 0.1037 | 91.43% | 0.1074 | 0.1288 | 0.0178 |
| 加权缩放因子 | Q8_0 | 0.1016 | 91.56% | 0.1055 | 0.1255 | 0.0171 |
| 加权缩放因子 | IQ4_NL | 0.1029 | 91.56% | 0.1064 | 0.1281 | 0.0176 |
| 误差反馈（gate 与 up：该层的输入相关，down：专家自己的） | IQ4_NL | 0.0966 | 91.86% | 0.0980 | 0.1256 | 0.0157 |

对照第一行配对，误差反馈把 KLD 降低 0.0225 ± 0.0013、把 top-1 提高 0.99 ± 0.08 点。最后一行
是发布的 pack 的专家舍入与表格式。标定对话来自 smoltalk（chat）、aya_dataset（它的非英语行）
与 self-oss-instruct-sc2（code），都不是质量套件的来源。

### 发布的 pack、每个类型

发布的 pack 经整个质量套件（417 个对话、205,459 个 assistant 行）、相同参考、`--kv int8`、
`--ple-io ram`：

| 类型 | 行 | KLD 均值 | Top-1 | PPL 比率 |
| --- | ---: | ---: | ---: | ---: |
| chat | 92,124 | 0.0970 ± 0.0055 | 91.44 ± 0.36% | 1.0661 |
| multilingual | 33,823 | 0.1273 ± 0.0089 | 91.18 ± 0.47% | 1.0834 |
| code | 59,558 | 0.0144 ± 0.0008 | 97.63 ± 0.11% | 1.0087 |
| reasoning | 10,732 | 0.0188 ± 0.0016 | 97.76 ± 0.18% | 1.0090 |
| tools | 5,211 | 0.0525 ± 0.0039 | 96.60 ± 0.27% | 1.0235 |
| long | 4,011 | 0.0590 ± 0.0027 | 94.54 ± 0.19% | 1.0404 |
| 全部 | 205,459 | 0.0721 ± 0.0037 | 93.71 ± 0.25% | 1.0473 |

### 同一把尺上的 8-bit packs

Unsloth 为它这个模型的 UD-Q8_K_XL GGUF 引用 KLD 0.0171，作为它自己的评估集对照它自己的参考的均值。同一个文件经
llama.cpp 在质量套件上打分（每个对话的提示词与 assistant 轮次按 2,048 的 ubatch 读取，`--kv f16`，专家与 n-gram 表在
主机内存，RTX 5060 Ti）落在 8-bit Basalt pack 所在的地方，所以与引用数字的差别是方法、不是权重。Basalt pack 如上表
（`--kv int8`、`--ple-io ram`、RTX 5090）：

| Pack | 路由专家 | 稠密投影 | 超连接 | 输出头 | KLD 均值 | Top-1 |
| --- | --- | --- | --- | --- | ---: | ---: |
| Unsloth UD-Q8_K_XL（llama.cpp） | Q8_0 | BF16 | BF16 up、Q8_0 down | Q8_0 | 0.0330 ± 0.0019 | 95.78 ± 0.17% |
| Basalt Q8_0 稠密 | Q8_0 | Q8_0 | int8、每 32 值一个 fp16 缩放因子 | int8 行 | 0.0345 ± 0.0018 | 95.69 ± 0.17% |
| Basalt int8 行稠密 | Q8_0 | int8 行 | E4M3 行 | int8 行 | 0.0401 ± 0.0021 | 95.27% |
| Basalt MXFP8 专家、Q8_0 稠密 | MXFP8 | Q8_0 | int8、每 32 值一个 fp16 缩放因子 | int8 行 | 0.0390 ± 0.0020 | 95.37 ± 0.19% |

最后一行是 `convert.py --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8` 构建的 8-bit pack
（docs/model-file/qwen4-35b-a3b.md）；对照它上面的 Q8_0 专家 pack 在相同行上配对，MXFP8 专家付出 KLD +0.0046 ± 0.0004
（chat +0.0065、multilingual +0.0069、tools +0.0087 ± 0.0036、code +0.0009），换来比 Q8_0 专家 pack 快约 16% 的提示词
读取（32,768 token 时 21.3K 对 18.4K tokens/s，RTX 5090）。

在相同行上配对，单是稠密投影的 int8 行对 Q8_0 块付出 KLD +0.0035 ± 0.0004；输出头作为 int8 行对 Q8_0 +0.0001 ±
0.0002；E4M3 超连接对 int8 块约 +0.002。套件给 chat 与 multilingual 轮次很大的权重（它们的 KLD 是 code 的四到八倍），
这是到另一个文本混合上取的数字之间距离的大部分。

### Ada 上的 IQ3_S pack

部署的 IQ3_S pack（原生 GGUF 专家块、无 `dense_i8`）在合并后的 Ada 构建（`ed0a70750`）上，
对照本地构建的 BF16 参考（vLLM nightly；417 个对话、203,374 个 assistant 行）经
`basalt-bench --quality` 打分，一张 RTX 4070 Super、施加 220 W 上限，引擎默认值（expert cache
0 槽位、fp16 KV、`--prompt-cache 0`）：KLD 均值 0.1215 ± 0.0059（中位数 0.0008、p99 1.92、
最大 20.8）、top-1 91.67 ± 0.31%、PPL 比率 1.1031 ± 0.0053。这是与上表不同的一次参考运行 ——
只在本行内比较。完整出处与配置见 [Ada 的执行与验证](ada.md)。

### 激活

Decode 窗口给路由专家 16-bit 激活。把它们也量化到 FP4（W4A4、每层标定的缩放因子）把整个套件
的 KLD 从 0.0718 抬到 0.1074、把 top-1 从 93.62% 降到 92.08%，大多在 chat 与 multilingual 上，
所以 decode 保持 A16。1,024 token 及以上的提示词读取把专家作为 FP4 乘积运行，在短的类型上
没有可测量的代价；在长对话的提示词读取上它是 KLD 0.0611、对照 16-bit 激活的 0.0537，而
提示词读取速度约为两倍。

### KV 缓存

相同 pack 上 `--kv int8` 对照 `--kv fp16`、在 chat（每第三个对话）与 multilingual 集上配对：
KLD 在 chat 上 +0.0016 ± 0.0012、在 multilingual 上 +0.0006 ± 0.0015，top-1 +0.05 ± 0.11 与
+0.08 ± 0.11 点。multilingual 对照 BF16 的差距来自 NVFP4 权重、不是缓存。

`--kv nvfp4` 对照 `--kv int8`，在一个从发布的 pack 格式之前的 RadixArk NVFP4 检查点转换的 pack 上（Q6_K 与 Q8_0 稠密
投影），对照质量套件在 [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2) 里的
`qwen4-35b-a3b/` 参考（410 个对话、至多 5,120 个 token，201,448 个 assistant 行），经 decode 路径、每个对话的提示词由
提示词路径读取，RTX PRO 4500 Blackwell 施加 200 W，全部专家在 VRAM：

| `--kv` | KLD 均值 | KLD 中位数 | KLD p99 | Top-1 | PPL 比率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| int8 | 0.0773 ± 0.0039 | 0.00045 | 1.265 | 93.24 ± 0.26% | 1.0531 ± 0.0029 |
| nvfp4 | 0.0836 ± 0.0043 | 0.00051 | 1.354 | 93.02 ± 0.27% | 1.0593 ± 0.0032 |

在相同行上配对，nvfp4 对照 int8 付出 KLD +0.0063 ± 0.0005 与 top-1 -0.23 ± 0.04 点：它半尺寸缓存的代价。nvfp4 因此
是选择加入的。

### transformers 中写出的对话

经 28 个写出的对话教师强制（chat、code 与 reasoning 轮次、思考关闭、经 Qwen 的编码器渲染），
参考是 transformers 中的 BF16 模型、`--kv fp16`、单独 RTX 5090。这些 pack 持有 Model Optimizer
的规则专家与 Q8_0 n-gram 表。

| Pack | 对话、行 | KLD 均值 | KLD 中位数 | KLD p99 | Top-1 | PPL 比率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 从 Qwen 的 BF16 检查点 | 28, 12,383 | 0.0230 ± 0.0028 | 0.0033 | 0.260 | 95.19 ± 0.29% | 1.0015 |
| 从 RadixArk 的 NVFP4 检查点（标定的专家缩放因子） | 28, 12,383 | 0.0196 ± 0.0022 | 0.0027 | 0.223 | 95.69 ± 0.28% | 1.0009 |

Qwen 的 FP8 检查点（[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)）
转换成的 pack 在误差棒之内与 BF16 路线打分相同：它的专家从块 FP8 反量化、舍入到 NVFP4 一次，
所以它们也带着 FP8 发布的舍入。在一次参考运行上对照 BF16 路线的 pack 测量（相同的 28 个写出
对话、12,975 个被打分行的）：KLD 0.0235 ± 0.0022 对 0.0235 ± 0.0029，top-1 95.13 ± 0.39% 对
95.36 ± 0.28%。

这些对话是经教师强制读取的写出文本、不是模型自己的贪心轮次，所以它们的 KLD 比上面的 vLLM 集
低，而那些集的 chat 与 multilingual 轮次权重很大；在一个表内比较行、不跨表比较、也不与另一个
模型的页比较。

## EXL3 packs

[EXL3 pack](../model-file/qwen4-35b-a3b.md#qwen4-35b-a3b-exl3-pack) 在 RTX 5080 16 GB 上 6.08 bpw（功率上限 396 W），
按 BASE。KLD 是 [wikitext KLD](quality.md#wikitext-kld)，100 个 chunk，对照 Unsloth 的 Q8_0 GGUF，它自己的 n-gram 表是
GGUF 路线的；EXL3 舍入在两者中相同，所以差别是 n-gram 表。± 是跨 chunk 的 95% 区间。

| BASE | Pack | n-gram 表 | KLD，不开起草 / DFlash 2 | 相同 top-1，不开起草 / DFlash 2 |
|---|---|---|---|---|
| 发布的 pack | 39.0 GiB | IQ4_NL，10.7 GiB | 0.0360 ± 0.0023 / 0.0357 ± 0.0021 | 92.30% / 92.17% |
| 从 GGUF 的 Q8_0 pack | 48.6 GiB | Q8_0，20.3 GiB | 0.0321 ± 0.0021 / 0.0314 ± 0.0018 | 92.50% / 92.84% |

在相同 chunk 上配对，不开起草时 IQ4_NL 表增加 0.0040 ± 0.0013 的 KLD。不开起草的 decode 相同：短提示词 180 与
179 tok/s，126K token 之后 162 与 162。带 DFlash 2 时 Q8_0 表的草稿被接受得更频繁（70% 对 66%）：短提示词 252 对
242 tok/s；126K token 之后两者是 205-209 tok/s，在运行间噪声之内。decode 是温度 0 的 800 个 token，每个 pack 在一个
构建上按 ABBA 顺序跑两次，相同的专家放置。