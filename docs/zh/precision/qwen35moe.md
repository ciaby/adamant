# Qwen3.6-35B-A3B 精度

[English](../../precision/qwen35moe.md)

`qwen35moe` 模型用什么计算、在哪里舍入、以及离 BF16 模型有多远。方法：
[质量如何度量](quality-suite.md)；数字在[模型页](qwen36-35b-a3b.md#对照-bf16-的质量)上。

## 权重

| 张量 | 存储为 |
| --- | --- |
| 路由专家（每层 256 个、用 8 个） | NVFP4 blob：gate、up 与 down 每 64 值存 36 字节（四个 UE4M3 缩放因子、32 个码字节），随后是 16 字节的 FP32 尾部 {s_gate, s_up, s_down, 0} |
| 注意力、GDN 与共享专家矩阵 | Q8_0 |
| Router、共享专家 gate | BF16 |
| 输出头 | F8_E4M3 行、每行一个 FP32 缩放因子 |
| token 嵌入、norm | BF16、FP32 |
| MTP 层 | 基础模型的（只起草：不能改变输出） |

## 专家在哪里舍入

- **Decode 窗口、以及少于 64 行的提示词：** 每个 token 的归一化行舍入到 FP16。每个（token、
  专家）对在 FP16 tensor core 上运行它的 gate/up 与 down 乘积、fp32 累加：每个 NVFP4 权重精确
  解码到 FP16（码乘它的 UE4M3 缩放因子），SwiGLU 输出舍入到 FP16 供 down 乘积，而求和是沿 K
  的四条固定顺序的 FP32 链，所以一对的位不取决于多少对共享这次调用。
- **64 行及以上的提示词 chunk：** 专家在 FP4 块缩放 tensor core 上运行，从 blob 原位读取。
  - 一个 token 的行分两步舍入到 FP4：行本身，然后那一步留下的误差。两个项共享一个 token 的一
    个 FP32 缩放因子（E2M1 码、每 16 值一个 UE4M3 缩放因子）。那是约 8 bit，乘积在两个项上运行。
  - gate/up 乘积以 blob 的尾部缩放因子结束于 SwiGLU，`silu(g s_gate) (u s_up) s_down`，写为 FP16。
  - 这些行以相同方式舍入到两个 FP4 项供 down 乘积，它写 FP16 行。
  - 该层把 8 个路由行按 router 的概率加权相加，并把共享专家乘它的 sigmoid gate 加到 BF16 残差
    上。求和在 FP32 中、舍入到 BF16 一次。
- 一个 token 的输出行不取决于 chunk 中的其他 token：相同 token 下，4,096 的批与 2,048 的批给出
  相同的位。

## 实测误差

第一层的真实专家、按 chunk 中一样路由的随机 token，对照双精度参考（blob 反量化、以双精度相
加）。路由输出的相对 RMS（`qwen35_moe_parity_test`）：

| 路径 | 对照双精度参考 | 对照 decode 路径 |
| --- | --- | --- |
| FP16 激活、tensor core（decode） | 0.035% | |
| FP4、两项（提示词 chunk） | 1.5% | 1.5% |

FP4 路径每个乘积比 decode 路径更噪。质量套件的对话按每层 64 行及以上的提示词读取，所以它的
分数包括它。

舍入到一个而不是两个 FP4 项没有采用：在这里不更快、而且损失质量。