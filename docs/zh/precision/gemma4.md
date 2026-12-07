# Gemma 4 精度

[English](../../precision/gemma4.md)

Gemma 4 在哪里舍入、它的输出如何比较。方法：[质量套件](quality-suite.md)。导引：
[Gemma 4](../models/gemma4.md)。

## 摘要

- **对照 BF16 模型：** 在质量套件的完整集上，12B（FP8）得平均 KLD 0.0126、top-1 97.34%，
  26B A4B（NVFP4 专家）0.0293 与 96.25%，31B（NVFP4 MLP）0.0319 与 96.34%（[下面](#对照参考)）。
- **RAM 里的专家不花费质量：** 16 GB 卡上的 26B A4B，五分之一的专家在 CPU 上，得分与放得下
  全部专家的 32 GB 卡相同。
- **贪心 token（26B A4B）：** 在四个提示词上，贪心 token 跟随 HF transformers 在 CPU 上的 BF16
  模型直到近平局：两个跑到参考的末尾，一个在 40 个 token 中的第 18 个分叉，一个在第 3 个 token
  分叉，那里 HF 最好的两个 token 打平。这个模型不用 wikitext KLD：指令模型在原文上经 BOS 之后
  是病态的（两个 BF16 实现在那里相差约 0.37 KLD）。
- **稠密模型，相同提示词：** 12B（FP8）匹配 134 个参考 token 中的 101 个（两个跑到末尾；分叉处
  在 HF 中相差 0.25 与 0.38 nat）。31B（MLP NVFP4）匹配 135 个中的 95 个：三个跑到末尾，第四个
  在它的第一个 token 分叉，那里 HF 最好的两个相差 1.25；HF 自身带上 pack 的 NVFP4 MLP 权重后
  把它们缩到相差 0.13，所以移动那个挑选的是权重的舍入，而不是引擎的算术。
- **起草不改变输出。** 贪心起草解码给出朴素解码的 token。
- **批处理窗口不改变输出。** 一行的算术不取决于它旁边的行。

## 权重

| 张量 | 存储为 | 来自 BF16 检查点 |
| --- | --- | --- |
| 路由专家 | NVFP4（E2M1，每 16 值一个 E4M3 缩放因子，每矩阵一个 FP32 缩放因子） | 舍入一次；router 的逐专家缩放因子折入 down 缩放因子 |
| `--experts-mxfp8` 层的路由专家 | MXFP8（E4M3，每 32 值一个 2 的幂缩放因子），down 行零填充到整 128 值块 | 舍入一次，router 的逐专家缩放因子先折入 down 权重 |
| 注意力与 MLP 投影 | FP8 E4M3，每矩阵一个 FP32 缩放因子 | 舍入一次；MLP 的内宽零填充到 128 的倍数 |
| 带 `--mlp-nvfp4` 的 MLP 投影（31B） | NVFP4 平面（E2M1，每 16 值一个 E4M3 缩放因子，每矩阵一个 FP32 缩放因子） | 舍入一次，与专家一样 |
| 输出头（绑定嵌入） | FP8 E4M3 行，每行一个 FP32 缩放因子 | 舍入一次 |
| token 嵌入 | BF16，在页锁定 RAM 中 | 按存储 |
| router | F32，它的输入缩放因子已折入 | 按存储 |
| norm、层标量 | F32 | 按存储 |
| assistant drafter 的投影与 head | FP8 E4M3，同上 | 只起草：不能改变输出 |

## 各阶段的舍入

| 阶段 | 格式 | 算术 |
| --- | --- | --- |
| 投影、MLP、head | FP8 E4M3 权重 | decode：bf16 激活、fp32 求和；提示词 chunk：激活按行舍入到 E4M3（缩放 amax / 448），在 FP8 tensor core 上，fp32 累加 |
| 带 `--mlp-nvfp4` 的 MLP | NVFP4 平面 | decode：bf16 激活、fp32 求和；提示词 chunk：激活按行舍入到 FP4（一项，每 16 值一个 E4M3 缩放因子，每行一个 FP32 缩放因子），在 FP4 块缩放 tensor core 上，fp32 累加 |
| 路由专家 | NVFP4 | decode：q8_1 激活、fp32 求和、带尾部缩放的 GELU 门控在 fp32 中；提示词 chunk：每个激活行两个 FP4 项，在 FP4 块缩放 tensor core 上，GELU 门控在 fp32 中，H 舍入为两个 FP4 项 |
| 路由专家 | MXFP8 | decode：q8_1 激活、fp32 求和、GELU 门控在 fp32 中；提示词 chunk：激活按 32 值舍入到 E4M3（一个 2 的幂缩放因子），在 MXFP8 块缩放 tensor core 上，GELU 门控在 fp32 中，H 舍入到 fp16，再舍入到每 32 值 E4M3 |
| RAM 中的路由专家 | NVFP4、MXFP8 | 在 CPU 上：Q8_0 激活、fp32 求和、GELU 门控在 fp32 中；相对卡的 q8_1 路径在约 1e-7 之内（`native_expert_parity --gemma4`） |
| router | F32 | fp32 logits，top 8 上的 softmax |
| 注意力 | fp16 或 E4M3 缓存 | fp16 tensor core，fp32 分数、softmax 与求和；decode：query 作为两个 fp16 项（fp32 精度的分数）、概率 fp16；提示词 chunk：query 与概率 fp16；一整层的键由它的存储值在 fp32 中旋转，再舍入到 fp16 |
| norm、残差、软截断 | F32 | fp32 |

提示词 chunk 的舍入与解码行不同；至多 16 个 token 的读取按 decode 窗口运行，并按解码行舍入。

## 注意力缓存

- **`--kv fp16`（默认）：** 键与值为 fp16；键即其值的整层只存储一次归一化后的值。
- **`--kv fp8`：** E4M3 码与单位缩放（键与值已归一化，所以无需缩放因子就放得下）。

## 对照参考

`basalt-bench --quality` 对照每个模型的 vLLM BF16 参考（[质量套件](quality-suite.md)）：完整集、
assistant 行、会话 bootstrap 误差棒、一张 400 W 的 RTX 5090、关闭 drafting，对话第一个被打分
行之前的提示词按提示词 chunk 读取，其余按 16 行的验证窗口读取。长于 5,120 token 的对话
（417 中的 7 个）在默认 `--quality-max-context` 下被跳过。

| Pack | 对话、行 | KLD 均值 | Top-1 | PPL 比率 |
| --- | --- | ---: | ---: | ---: |
| 12B，FP8 | 410, 208,899 | 0.0126 ± 0.0006 | 97.34 ± 0.08% | 1.0138 |
| 26B A4B，NVFP4 专家，FP8 注意力与 MLP | 410, 216,477 | 0.0293 ± 0.0015 | 96.25 ± 0.12% | 1.0284 |
| 31B，NVFP4 MLP，FP8 注意力 | 410, 203,794 | 0.0319 ± 0.0014 | 96.34 ± 0.11% | 1.0338 |

作为尺度，Unsloth 的 26B A4B UD-Q4_K_M GGUF（llama.cpp）在全部 417 个对话（220,423 行）上得
0.0146 ± 0.0008 与 97.40 ± 0.08%：它包含那 7 个长的，所以不是同一个行集。

26B A4B 的 smoke 切片（21 个对话，11,864 行）：放得下全部专家的 RTX 5090 上 0.0236 ± 0.0045
与 96.92%；单独的 RTX 5060 Ti、每层 128 个专家中的 24 个在 CPU 的 RAM 上，0.0235 ± 0.0044 与
96.90%。