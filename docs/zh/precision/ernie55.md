# ERNIE-5.5-Flash 精度

[English](../../precision/ernie55.md)

ERNIE-5.5-Flash 在哪里舍入、它的输出如何比较。导引：[ERNIE-5.5-Flash](../models/ernie55.md)。
方法：[质量套件](quality-suite.md)。

## 摘要

- **pack 来源与 BF16 参考：** `.basalt` pack 转换自百度官方的 `baidu/ERNIE-5.5-Flash-Preview` 发布
  （原生 `MXFP4` 路由专家 + 128×128 分块 `FP8` 稠密投影）。百度还发布了
  `baidu/ERNIE-5.5-Flash-Preview-BF16`（约 560 GB），所以在放得下约 560 GB BF16 检查点的机器上，
  真正的 BF16 质量套件参考是可能的。
- **路由专家逐位就是发布的位。** 全部 42 个 MoE 层 × 512 个专家（top-10 路由 + 1 个共享）原样保留
  发布的 MXFP4 E2M1 码与 UE8M0 缩放因子（`GGML_TYPE_MXFP4 = 39`，每 32 值 17 字节）。
- **CPU 与 GPU MXFP4 一致性：** 多行 AVX2 / AVX-VNNI（`vpdpbusd`）CPU MXFP4 kernel 与标量
  `ggml_vec_dot_mxfp4_q8_0` 在 `nt = 1..8` 上逐位相同（`memcmp == 0`）
  （包括 SiTU-GLU 4.0 / 25.0），由 `native_expert_parity --mxfp4` 验证。
- **HCA Q-RMSNorm：** 每个 HCA 层（37/43）与每个 DSpark 层（3/3）在交错 RoPE 之前施加无权重逐头
  Q RMSNorm（`head_dim = 512`、`eps = 1e-6`），与上游 `vllm` 一致。
- **KV 缓存（`--kv fp8` 对 `--kv fp16`）：** 16 GB RTX 5070 Ti 上 `65,536` 上下文时，`fp8` 省
  `0.26 GiB` VRAM（GPU 0 上 +42 个专家槽位）；`262,144` 上下文时，`fp8` 给 VRAM 专家层留
  `3.40 GiB`（每层 13/512 个专家），而 `fp16` 超过 16 GB GPU 0 VRAM。
- **有损路由标志：** `--route-tail-skip 9` 把 decode 吞吐提升 `+7%` 到 `+16%`（丢弃全部路由
  项的 `3.2%`），`--route-tail-skip 8` 提升 `+18%` 到 `+27%`（丢弃 `7.1%`），`--route-prior 0.05`
  提升 `+11%` 到 `+32%`。

## 权重

每次转换舍入都是确定性的，在 [`checkpoint_ernie55.py`](../../../tools/convert/checkpoint_ernie55.py)
与 [`dspark_ernie55_attach.py`](../../../tools/convert/dspark_ernie55_attach.py) 中运行一次
（[模型文件](../model-file/ernie55.md)）：

| 张量 | 存储为 | 来自发布 |
| --- | --- | --- |
| 路由专家（第 1 到 42 层，每层 512） | MXFP4（`type 39`：每 32 值 1 个 UE8M0 缩放因子 + 16 个分半 E2M1 字节） | 逐位 |
| 稠密投影（HCA、MLA-DSA、稠密 MLP 第 0 层、共享专家、潜空间 down/up） | Q8_0 | 128×128 分块 FP8 反量化到 F32，由 ggml 的参考 Q8_0 舍入一次舍入 |
| `token_embd.weight`、`output.weight` | BF16（`token_embd` mmap 在 RAM 中） | 按存储（`output.weight` 加载时在 GPU 上舍入到 Q8_0） |
| HCA 压缩器（`kv`、`gate`）与 MLA-DSA indexer（`wk`、`weights_proj`、`flash_gate`） | BF16 | 按存储 |
| norm、mHC 混合器/偏置/缩放、折叠的 VHA PostMix（`I + V @ U^T`）、注意力 sink、压缩器 APE、分裂特征 router、router 偏置与缩放、multimax head 参数 | F32 | 按存储（或 BF16 扩到 F32；router 加载时在 GPU 上打包为 BF16） |
| DSpark drafter（`model.mtp.*`） | MXFP4 专家 + Q8_0 投影 + BF16 `markov_w1` + F32 norm/mHC/router | 只起草：不能改变已验证的输出 |

## 各阶段的舍入

| 阶段 | 格式 | 算术 |
| --- | --- | --- |
| 路由专家（decode，GPU 0 与对等 GPU） | MXFP4（`type 39`） | `q8_1` 激活（`native_mmvq` / `iq_kernels`）、F32 累加、SiTU-GLU 软截断 4.0 / 25.0 |
| 路由专家（decode，CPU 上的 RAM） | MXFP4（`type 39`） | 经 AVX2 / AVX-VNNI `vpdpbusd` 的 `q8_0` 激活（`mxfp4_avx2*`，逐位 `ggml_vec_dot_mxfp4_q8_0`）、F32 求和、SiTU-GLU 4.0 / 25.0 |
| 路由专家（提示词 chunk，`R` 至多 `8192`） | MXFP4（`type 39`） | 经 GPU 0 上的 Tensor-Core MMQ（`prefill::mmq::Context`）与 50/50 双 GPU `PeerShare` 的 `q8_1` 激活、F32 累加 |
| Q8_0 稠密投影与输出头 | Q8_0 | decode：`q8_1` MMVQ（PDL 融合）；prompt：Q8_0 MMQ / cuBLAS、F32 logits |
| router | GPU 上的 BF16 权重（文件中 F32） | F32 logits + 偏置，双调 top-10 选择（平局取更小的专家 id，经一致性检查） |
| mHC 残差、norm、VHA PostMix | F32 | F32 |
| HCA 注意力（37 层） | `--kv fp8`（默认）或 `--kv fp16` | F32 QK 分数（无权重逐头 Q-RMSNorm + 交错 RoPE）、softmax 与加权和；128-token 块经学习的压缩器压缩 |
| MLA-DSA 注意力与 Lightning Indexer（6 层） | `--kv fp8`（默认：FP8 潜空间 + MXFP4 indexer K）或 `--kv fp16` | 提示词 indexer：64 头 BF16 Tensor-Core 打分 + 确定性 warp-ballot 256 桶 FP32 基数 top-K；MLA 注意力：FP16 批处理 `W_UK` / `W_UV` + F32 softmax/累加 |

## 注意力缓存

- **`--kv fp8`（默认）：**
  - HCA 压缩 KV（37 层，每 128 token 一项）：448 个 E4M3 nope 值 + 7× F32 组缩放因子（每 64 值）+
    64 个 BF16 RoPE 值 = 每个压缩行 604 字节，填充到 608 字节（37 层共约 `185 B / pos`）。
  - MLA-DSA 潜空间 KV（6 层）：512 个 E4M3 值 + 4× F32 缩放因子 + 64 个 BF16 RoPE 通道（656 字节）
    加 128 维 MXFP4 indexer K（68 字节）= 6 层共 `4,344 B / pos`。
  - 合计：约 `4.5 KB / pos`（262,144 上下文时约 `1.13 GiB`）。
- **`--kv fp16`：**
  - 未舍入的 FP16 HCA 压缩行（37 层共 `296 B / pos`）与 FP16 MLA-DSA 潜空间 + indexer K
    （6 层共 `8,448 B / pos`）。
  - 合计：约 `8.7 KB / pos`（262,144 上下文时约 `2.18 GiB`）。

### 实测 VRAM 与配对输出（`--kv fp8` 对 `--kv fp16`）

在 2× RTX 5070 Ti 上实测（各 16 GB，`--gpu 0,1 --gpu-mode peer --ram-reserve-mib 24576 --pool-workers 20 --peer-reserve-mib 350`）：

| 上下文 | `--kv` | GPU 0 VRAM 专家层 | 主卡副本 | 备注 |
| --- | --- | ---: | ---: | --- |
| `65,536` | `fp16`（`--spec 0`） | `4.71 GiB` | 每层 `18 / 512`（`756` 个槽位） | `8.50 GiB` 稠密 |
| `65,536` | `fp8`（`--spec 0`） | `4.97 GiB` | 每层 `19 / 512`（`798` 个槽位） | 对 `fp16` 为 `+0.26 GiB`（`+42` 个槽位） |
| `65,536` | `fp8`（`--spec 8`） | `4.18 GiB` | 每层 `16 / 512`（`672` 个槽位） | 含 GPU 0 上 `0.60 GiB` DSpark |
| `262,144` | `fp8`（`--spec 8`） | `3.40 GiB` | 每层 `13 / 512`（`546` 个槽位） | 放进 16 GB GPU 0（262K 的 `fp16` 超过 16 GB GPU 0） |

配对贪心输出（`--max-context 65536 --expert-cache 672 --spec 0`，每 fixture `256` 个 token，
`temperature=0`）：

| fixture | 首 token 相同 | 相同前缀 | token 0 处 `\|dlogp\|` | 平均 `\|dlogp\|`（前缀） | 最大 `\|dlogp\|`（前缀） |
| --- | --- | ---: | ---: | ---: | ---: |
| `struct` | 是 | `256 / 256` | `0.000000` | `0.000000` | `0.000010` |
| `prose` | 是 | `58 / 256` | `0.048457` | `0.011537` | `0.437116` |
| `conv` | 是 | `17 / 256` | `0.009635` | `0.003593` | `0.046308` |

## 起草

DSpark（默认 `--spec 8`，每窗口至多 7 个投机 token）提出候选 token，由主模型的
decode 窗口路径验证。在相同初始专家预算下（`--expert-cache 672`、`--kv fp8`、`--max-context 65536`），
贪心 `struct` 在 `--spec 0` 与 `--spec 8` 之间匹配 `256 / 256`（`mean |dlogp| = 0.000000`，
`max = 0.000009`）。在开启动态层级提升与每窗口 GPU-1 对等 RAM 取回的多次运行中，GPU `q8_1` MMVQ
与 CPU `q8_0` AVX-VNNI 路径累加略不相同（专家在 GPU 与 CPU 之间移动时约 `1e-3` 到 `1e-2` 的
log 概率漂移），这可能在开放式 fixture 上翻转近平局 token（`conv`：`17 / 256` 前缀，
`mean |dlogp| = 0.003445`）。

## 有损路由标志

ERNIE-5.5 接上两个需显式开启的 decode 路由标志（[质量](quality.md)），默认关闭，在提示词与
DSpark 起草期间不活动：

- `--route-tail-skip [R]`：跳过排名 R 或更低的未缓存 RAM 专家（top-10 中 `R` 取 `1..9`；
  不带值 = `9`）。
- `--route-prior [LAMBDA]`：在 top-10 选择期间给 GPU 驻留专家加 +LAMBDA 的偏向，同时保留
  router 自身的权重（不带值 = `0.05`）。

在 2× RTX 5070 Ti 上用 `basalt-bench -t conv,struct,prose` 实测（`300 W`，
`--gpu 0,1 --gpu-mode peer --kv fp8 --ram-reserve-mib 24576 --pool-workers 20 --peer-reserve-mib 350`）：

| 设置 | `tg conv` | `tg struct` | `tg prose` | CPU 查找 | 丢弃的路由项 |
| --- | ---: | ---: | ---: | ---: | --- |
| 无损（默认） | `37 t/s`（`69.0%`、`1.51`） | `88 t/s`（`99.4%`、`6.20`） | `45 t/s`（`62.8%`、`1.50`） | `29–42%` | `0%` |
| `--route-tail-skip 9` | `43 t/s`（`+16%`） | `97 t/s`（`+10%`） | `48 t/s`（`+7%`） | `26.6%` | 未缓存的 `14.6%`（全部的 `3.2%`） |
| `--route-tail-skip 8` | `47 t/s`（`+27%`） | `104 t/s`（`+18%`） | `53 t/s`（`+18%`） | `23.7%` | 未缓存的 `30.6%`（全部的 `7.1%`） |
| `--route-prior 0.05` | `49 t/s`（`+32%`） | `110 t/s`（`+25%`） | `50 t/s`（`+11%`） | `20.6%` | 无（偏向 GPU 持有的专家） |

## prefill 对 decode 与缓存提示词恢复

对提示词 chunk（`> 8` 行），ERNIE-5.5 用批处理 Tensor-Core 路径（BF16 分块 Lightning Indexer、
FP16 预吸收 MLA 与加宽 F32 SGEMM router）而不是 decode 窗口路径（`<= 8` 行：`fast128` indexer、
吸收的 `Q8_0` MLA、BF16 GEMV router）。kernel 级一致性在 `ernie55_kernels_parity` 中直接检查：

- 提示词 SGEMM router 对 decode BF16 GEMV router：相对 L2 误差 `8.1e-8`。
- FP16 预吸收 MLA 对 decode `dsa_mla_attention`：相对 L2 误差 `3.2e-4`（`--kv fp8` 与
  `--kv fp16` 都是）。
- BF16 分块 Lightning Indexer 对 `fast128`（64 头，MXFP4）：相对 L2 误差 `4.2e-4`。

端到端缓存提示词恢复对完整重算（`tests/program/prompt_cache_resume_drift_test.py`，
2,765-token 共享前缀，同时超过 128-token HCA 压缩比与 2,048 + 128 的 MLA-DSA top-K 阈值，
5 个后缀覆盖 `<= 8`-token 的 decode 恢复与 `> 8`-token 的 prefill 恢复，贪心 `temperature=0`，
`--spec 0`）：

| `--kv` | 复用前缀 | 首 token 匹配 | 匹配的贪心前缀 | 平均 `\|dlogp\|`（token 0） | 最大 `\|dlogp\|`（token 0） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `fp8`（默认） | `2,765` | `5 / 5` | `73 / 80`（4/5 完整 `16/16`） | `0.132` | `0.386` |
| `fp16` | `2,765` | `4 / 5` | `50 / 80` | `0.238` | `0.746` |

由于 ERNIE-5.5 在 42 个 MoE 层的 512 个专家上路由 top-10，批处理 prefill 与恢复 decode 之间
小的浮点差异偶尔会在近平局 token 上翻转一个边界专家，同时保持很高的首 token 一致率。

## 参考与验证

- **kernel 与 CPU 一致性（`-DWERROR=ON`）：**
  - `ernie55_kernels_parity`：**65/65 通过**（HCA Q-RMSNorm、GQA HCA、并行 `hca_compress`、
    64 头 fast128 与 BF16 Tensor-Core Lightning Indexer、确定性基数 top-K、MLA-DSA 与
    FP8/FP16 预吸收 MLA、提示词 SGEMM 对 decode BF16 router、mHC、SiTU-GLU、PDL 融合 decode
    kernel、双调 router）。
  - `ernie55_dspark_parity`：**5/5 通过**。
  - `ernie55_pack_test` 与 `ernie55_pretok_test`：**0 个失败**（严格必需键校验、硬编码 kernel
    维度检查、共享 `cache_layout.hpp` 步幅、精确 BF16 router 检查、真实 pack 打开）。
  - `native_expert_parity --mxfp4`：**0 个失败**（`nt = 1..8` 上逐位 `memcmp == 0`，AVX2 与
    AVX-VNNI）。
  - `prompt_cache_resume_drift_test.py`：**通过**（短后缀与长后缀上的缓存恢复对完整重算）。
  - `conversation_store_test` 与 `conversation_cache_test`：**通过**（混合 HCA `ratio=128` +
    DSA 多块往返；15,307 项检查）。
- **BF16 质量套件参考：**
  - 未打分：它需要在一台放得下的机器上对 `baidu/ERNIE-5.5-Flash-Preview-BF16`（约 560 GB）跑一次。