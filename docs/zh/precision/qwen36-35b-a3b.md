# Qwen3.6-35B-A3B 精度

[English](../../precision/qwen36-35b-a3b.md)

`qwen35moe` pack 对照 BF16 模型的代价。每个阶段存储什么、在哪里舍入，在
[计算细节](qwen35moe.md)里；方法是[质量套件](quality-suite.md)。

- **KV 缓存：** `--kv fp16`（默认）、`--kv int8`、`--kv nvfp4` 与实验性的 `--kv k8v5`；舍入与
  [Qwen3.8-27B](qwen38-27b.md#各阶段的舍入) 中的相同。`k8v5` 把 K 存为 Q8_0 块、V 存为 Q5_1 块，
  两者都经归一化 Hadamard 变换旋转，并在注意力之后把输出旋转回去；单卡、且不配合
  `--kv-resident`。
- **起草：** 开 `--spec` 的贪心输出与朴素解码逐位相同。

## 对照 BF16 的质量

方法：[质量套件](quality-suite.md)。参考是 vLLM 中的 BF16 模型，为套件的 417 个对话写出它自己的
贪心 assistant 轮次（思考关闭、Qwen 的聊天模板），然后取它在这些流上的 top-K log 概率。pack 经
decode 路径打分，带上每个对话、包括长的（`--quality-max-context 34000`），单独一块 RTX 5090。

| Pack | 对话、行 | KLD 均值 | KLD 中位数 | KLD p99 | Top-1 | PPL 比率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 专家、Q8_0 注意力、FP8 head | 417, 190,794 | 0.0119 ± 0.0004 | 0.0002 | 0.146 | 96.85 ± 0.09% | 1.0113 |

参考与它的语料在 [jesdga/basalt-quality-v2](https://huggingface.co/datasets/jesdga/basalt-quality-v2)
（`qwen36-35b-a3b/`）。

## Wikitext KLD

100 个 512 token 的 chunk，25,500 行，一块 475 W 的 RTX 5090，`--spec 5`，单 token 验证窗口：

| KV 缓存 | KLD 均值 | KLD p99.9 | Top-1 | PPL |
| --- | ---: | ---: | ---: | ---: |
| fp16 | 0.01289 | 0.405 | 94.73% | 6.7335 |
| int8 | 0.01284 | 0.350 | 94.73% | 6.7336 |
| k8v5 | 0.01320 | 0.344 | 94.76% | 6.7332 |
| nvfp4 | 0.01630 | 0.476 | 93.99% | 6.7538 |

在 100 个 chunk 上配对、95% chunk-bootstrap 区间：k8v5 对 int8 dKLD +0.00036 [+0.00016,
+0.00055]、top-1 +0.02 [-0.13, +0.18] 点（可测量的小代价）；对 fp16 +0.00030 [+0.00014,
+0.00048] 与 +0.02 点；对 nvfp4 -0.00310 [-0.00347, -0.00275] 与 +0.77 [+0.54, +1.00] 点（更
好）。同一格式的两次运行逐行相同，T 3 窗口对 T 1 也相同（5,100 行中 5,100 行逐位相等）。
16,384 token 时 prefill 为 22,217 tok/s，对 int8 的 28,599 与 fp16 的 24,815；struct decode 为
1,129 tok/s，对 1,181 与 1,182。