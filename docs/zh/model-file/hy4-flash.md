# Hy4-flash packs

[English](../../model-file/hy4-flash.md)

## Hy4-flash NVFP4 pack

NVFP4 pack（`Hy4-flash-NVFP4.basalt`）来自腾讯的 BF16 checkpoint（[tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash)，148 个分片，Tencent Hy License 1.0），经由三个输入：checkpoint 由 llama.cpp 的 `convert_hf_to_gguf.py --outtype bf16` 转换成的 BF16 GGUF（llama.cpp 0a054d0b0，其中已有 `hy_v4_flash`）、作为 llama.cpp `mmproj-Hy4-flash-BF16.gguf` 的 vision projector，以及 DFly2 drafter——checkpoint 的 `model.dfly_layers.*` tensor（它的最后一个分片 `model-00148-of-00148.safetensors`，或带这 87 个 tensor 的侧文件）。

```sh
python3 tools/convert/convert.py --gguf Hy4-flash-BF16.gguf --nvfp4 --hf-dir tencent-Hy4-flash \
    --mmproj mmproj-Hy4-flash-BF16.gguf --dfly tencent-Hy4-flash/model-00148-of-00148.safetensors \
    --out Hy4-flash-NVFP4.basalt --name "Hy4-flash NVFP4"
python3 tools/convert/convert.py --verify Hy4-flash-NVFP4.basalt --gguf Hy4-flash-BF16.gguf
```

- 路由专家（第 1 到 41 层）NVFP4（类型 40）：blob `[gate | up | down]` 与一个 FP32 尾部 `{s_gate, s_up, s_down, 0}`；每个矩阵的 tensor 缩放为 amax / (6 x 448)，每 16 个值在 amax / 6 的一半到四倍中取平方误差最小的 UE4M3 缩放（27B pack 的舍入）。
- BF16 投影（注意力、潜空间、共享专家、稠密 FFN、Engram key/value、indexer、嵌入）按 ggml 的参考舍入为 Q8_0；`--dense-q6k` 把整 256 值行的投影做成 Q6_K。头保持 BF16（引擎加载时把它舍入到 Q8_0）；norm、hc、router 与偏置按存储为 F32。
- Engram 表：E4M3 码（类型 43），取最近、平局取偶，无缩放；精确分数与 RMS 误差写入 `meta.quantized_from.engram`。
- tokenizer 与聊天模板是 GGUF 的，除非与 `--hf-dir` 的相同，否则拒绝。`vision/mmproj` 与 `dfly` 整份保存侧文件；`--hf-dir` 还提供 `LICENSE` 与 `config.json`。
- 每种舍入都是确定性的，只运行一次，由 worker 进程分片进行。`--verify` 对照 BF16 GGUF 重做每种舍入并比较字节；耗时与构建相同。每个 tensor 怎样舍入：[精度](../precision/hy4-flash.md)。

## Hy4-flash test pack

来自 [AngelSlim/Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF) 的 Q4_K_M（`general.architecture` `hy_v4_flash`），加上模型的 Hugging Face 目录（[tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash)：仅 `LICENSE` 与 `config.json`）。不做任何重新量化：每个 tensor 保留它的 GGUF 字节与名字。

```sh
python3 tools/convert/convert.py --gguf Hy4-flash-Q4_K_M-00001-of-00002.gguf --hf-dir tencent-Hy4-flash \
    --out Hy4-flash-Q4_K_M-test.basalt --name "Hy4-flash Q4_K_M (test pack)"
python3 tools/convert/convert.py --verify Hy4-flash-Q4_K_M-test.basalt --gguf Hy4-flash-Q4_K_M-00001-of-00002.gguf
```

- `dense`、`dense.index`、`gguf`：与 DeepSeek pack 相同（`gguf` 持有每个非专家 tensor，所以浮点 tensor 也在 `dense` 中）。三维 tensor（`attn_k_b`、`attn_v_b`）在 `meta.tensors` 中保留它们的 GGUF 形状；它们的 dense-index 行是 `(ne0, 其余的乘积)`。投影（注意力、潜空间、共享专家、第 0 层的 FFN、Engram key/value、indexer）与 token 嵌入为 Q8_0，头为 BF16，norm、超连接、router 与偏置为 F32。
- `experts`、`experts.layout`：每个 MoE 层按层 id 一行，1 到 41（第 0 层是稠密的，没有行）。gate 与 up 为 Q4_K，down 为 Q6_K（19 层）或 Q4_K（22 层），所以一层的 blob 是两种大小之一。
- `engram`：表，96 x 660,006,416 个 `F8_E4M3_RAW`（llama.cpp 的类型 43：每个值一个 E4M3 码，无缩放），按 2 MiB 对齐。
- `mtp/dense`、`mtp/dense.index`、`mtp/experts`、`mtp/experts.layout`：GGUF 的 next-n 块（最后一个块），按存储为 BF16，布局与主 section 相同（`meta.mtp.dense_shapes` 有三维形状）。官方 checkpoint 没有这样的层，所以引擎可能忽略这些 section。
- `meta`：`arch` `hy4flash`、`geometry`、`engram`、`rope`（`config.json` 的 MRoPE section）、`hf_config`（整个 `config.json`：视觉塔与 DFly2 设置）、`license`。`vision` 与 `dfly2` 在这些 section 附加之前为 null。
- `--verify` 把 pack 读回：每个 section 的 SHA-256，每个源 tensor 在 index、layout 或 `meta.tensors` 所指之处找到，带着它的类型、形状、大小与 SHA-256。