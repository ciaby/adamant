# Qwen4-35B-A3B 精度

[English](../../precision/qwen4-35b-a3b.md)

Qwen4-35B-A3B 的 `qwen4exp` pack 对照 BF16 模型的代价。每个阶段在哪里舍入是 Flash-Next 的
（[计算细节](qwen38-flash-next.md#各阶段的舍入)）按本模型的宽度；方法是
[质量套件](quality-suite.md)。

- **起草：** 开任一 drafter 的贪心输出与朴素解码逐位相同。带 pack 草稿词表的 DFlash 2 drafter
  只提出列出的与上下文行的 token：它们的分数是全 head 的，所以只有草稿改变、验证保留的从不改
  变。
- **批处理：** 每个槽位的 token 逐位等于它单独时的 token（`tools/batch_identity.py`，2、8、16 与
  64 槽位）。

## 各阶段的舍入

| 阶段 | 格式 |
| --- | --- |
| 路由专家 | NVFP4（E2M1 码、每 16 值一个 UE4M3 缩放因子、每矩阵一个 FP32 缩放因子）：从 BF16，对照每个专家输入的统计舍入（`--expert-stats`：加权缩放因子与 GPTQ 误差反馈，发布的 pack），否则每 16 值取最小平方误差的缩放因子；NVFP4 检查点则用检查点自己的码与缩放因子 |
| 稠密投影（attention、GDN、QSA、共享专家）、indexer q 与 k | int8 行、每行一个 FP32 缩放因子（amax / 127），各层 attention、GDN 与共享专家投影的唯一副本（`--dense-i8 only`）；不带它构建的 pack 持有 Q6_K 或 Q8_0 |
| Router、GDN alpha/beta、indexer、PLE key/value | 按存储的 BF16 |
| 超连接 down 与 up 矩阵 | E4M3 行、每行一个 BF16 缩放因子（`hc_fp8`），从 BF16 舍入一次，它们的唯一副本；提示词路径每个 token 把它的激活舍入到 E4M3（amax / 448） |
| n-gram 表（PLE） | IQ4_NL（`--ple-q iq4_nl`），否则 Q8_0 |
| 输出头 | int8 行、每行一个 FP32 缩放因子（amax / 127），从 BF16 舍入一次（`head_i8`），它的唯一副本 |
| token 嵌入 | Q8_0 |
| MTP drafter | Q8_0 与 BF16 稠密；Q2_0 专家 |
| DFlash 2 drafter | fc、q、k、v、o、gate、up、down Q8_0；卷积的 kernel 投影与选择器 BF16（只起草：目标验证每个草稿） |
| KV 缓存 | fp16（默认）或 int8 |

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