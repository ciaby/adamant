# 校准的 NVFP4 packs

[English](../../precision/calibrated-nvfp4.md)

BF16 或 FP8 检查点的路由专家由转换器舍入到 NVFP4。默认每 16 个值取最小平方误差的 UE4M3 缩放因子，从 amax / 6 的一半到四倍中选取。这不需要数据，且是确定性的。校准的 pack 对照这些专家将要看到的输入的统计来舍入同样的专家。格式、字节布局与 decode 速度都不变。只有码与缩放因子变。

## 改了什么

- **加权缩放因子。** 每一列的误差按该列输入的均方计入。这些是路由到该专家的 token，加上一层的均值折算成 16 个 token 的量，这样一个很少被路由的专家会依靠它所在的层。
- **误差反馈（GPTQ）。** 各列按顺序舍入。每一列的误差经输入二阶矩 H 的逆 Cholesky 因子移动尚未舍入的列（以 0.01 乘其平均对角线阻尼，按 128 列一块）。一组的 UE4M3 缩放因子在轮到该组时选取，取自较早各列的误差移动之后的值（加权搜索，以 H 的对角线为权重）。
  - gate 与 up：H 是该层的路由输入相关，按每个专家自身的均方缩放。
  - down：H 是每个专家自身在其路由 token 上的 h hᵀ 之和，其中 h = silu(x W_gate) * (x W_up)。层的均值作为先验加入。

`checkpoint.nvfp4_quantize` 是共享规则（`checkpoint_qwen35.fp4q_rows` 与 `fp4q_gptq`）。`nvfp4_gptq_cuda` 是同一规则在 GPU 上的 torch 实现。

## 构建一个

1. 用 `tools/convert/qwen4_expert_stats.py` 收集统计。
   - 它在 vLLM 中运行模型，跑校准对话，并钩住每个路由 MoE 块。路由就是 router 的 top-k。
   - 对话来自三个集合：[smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)（chat）、[aya_dataset](https://huggingface.co/datasets/CohereForAI/aya_dataset)（其非英语行）与 [self-oss-instruct-sc2](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k)（code）。它们都不是质量套件的来源。
   - 它按层写出：输入的平方（`x2`、`h2`）、路由的 token（`n`）、层的相关（`cx`、`ch`）与每个专家自身的 down 二阶矩（`hh`）。

   ```
   python3 tools/convert/qwen4_expert_stats.py --model CHECKPOINT_DIR --data DATA_DIR --out stats.npz
   ```

2. 带着统计转换：

   ```
   python3 tools/convert/convert.py --checkpoint CHECKPOINT_DIR --out MODEL.basalt --expert-stats stats.npz --expert-device cuda
   ```

   - 统计文件决定规则。只有 `x2`、`h2` 与 `n` 的文件给出加权缩放因子。还持有 `cx` 与 `ch` 的文件给出误差反馈，`hh` 给 down 矩阵它们自己的 H。
   - `--expert-device cuda` 在 GPU 上一次舍入一层，`--expert-batch` 一次舍入多个专家（默认 32，这对 Qwen4-35B-A3B 放得进 32 GB 卡）。它需要带 CUDA 的 torch。
   - 没有 `--expert-device cuda` 时，同一规则在 CPU worker 上运行。那条路径带误差反馈时慢得多，因为列循环对每个矩阵都在 Python 中运行。
   - 两条路径施加同一规则，但浮点求和以不同的顺序运行。于是末位可能移动两个缩放因子误差之间的近平局，以及经 H 逆的误差反馈。所以有些字节不同：在 Qwen4-35B-A3B 的一层上，99.993% 的字节相等。

pack 在 `meta.checkpoint.experts.repack` 中记录它构建时用的规则。

## Qwen4-35B-A3B

[质量套件](quality-suite.md)子集（chat、multilingual 与 20 个 code 对话，139,711 行）。各 pack 只在专家的舍入与 n-gram 表的格式上不同。参考是 vLLM BF16 模型。`unsloth UD-Q4_K_XL` 是在相同行上打分的 GGUF。它的专家平均每权重约 5.3 比特（按层 Q4_K 到 Q6_K），对照 NVFP4 的 4.5。

| 专家 | n-gram 表 | KLD 均值 | Top-1 | chat KLD | multi KLD | code KLD |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Model Optimizer 的规则（缩放 amax / 6） | Q8_0 | 0.1191 | 90.87% | 0.1230 | 0.1488 | 0.0197 |
| 最小平方缩放因子 | Q8_0 | 0.1037 | 91.43% | 0.1074 | 0.1288 | 0.0178 |
| 加权缩放因子 | Q8_0 | 0.1016 | 91.56% | 0.1055 | 0.1255 | 0.0171 |
| 加权缩放因子 | IQ4_NL | 0.1029 | 91.56% | 0.1064 | 0.1281 | 0.0176 |
| 误差反馈（gate/up 层 H，down 自身 H） | IQ4_NL | 0.0966 | 91.86% | 0.0980 | 0.1256 | 0.0157 |
| unsloth UD-Q4_K_XL | IQ4_NL | 0.0675 | 93.30% | 0.0683 | 0.0881 | 0.0108 |

对照第一行配对，误差反馈把 KLD 降低 0.0225 ± 0.0013，把 top-1 提高 0.99 ± 0.08 点。