# Qwen3.6-35B-A3B

[English](../../models/qwen36-35b-a3b.md)

建在 Qwen3.5/3.6 混合栈上的 mixture-of-experts 模型（`qwen35moe`）。在一张 Blackwell GPU 上用与任何模型相同的
命令运行：`basalt serve PACK`。它支持什么：[模型](index.md)。舍入与质量：[精度](../precision/qwen36-35b-a3b.md)。

## Pack

一个 `.basalt` 文件（21.1 GiB），由官方 BF16 检查点转换
（[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)，Apache-2.0），路由专家在 GPU 上舍入到
4-bit NVFP4，带 MTP drafter：

- 下载：[Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt)
  （`hf download jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt --local-dir models`）。
- 从 BF16 检查点构建：[模型文件](../model-file/qwen36-35b-a3b.md)。

## 架构

`qwen35moe` 架构：40 层（30 门控 delta-net、10 门控注意力），hidden 2,048，32 个 value 头，每层 256 个路由专家
（top-8 激活）加一个共享专家。它与 `qwen35` 共享 GDN、注意力、tokenizer、chat 方言与视觉栈，并为 decode 与
prefill 增加常驻 GPU 的 NVFP4 路由专家 FFN kernel。

## 内存与卡

- **仅单卡：** 全部权重与路由专家驻留在主 Blackwell GPU 上（21.1 GiB）；多 GPU（`peer` 与 `split`）被拒绝。
- **上下文：** `--max-context`，默认 8,192，至多 262,144（超过它用 `--rope-scaling yarn --rope-scale F`）。
  支持 `--kv fp16`（默认）、`--kv int8`、`--kv nvfp4` 与实验性的 `--kv k8v5`（10 个注意力层上每位置 9.1 KiB，
  对 int8 的 10.3；单卡，不与 `--kv-resident` 同用）。
- **槽位：** 至多 64 个请求无需设置同时运行，每个槽位的 cell 与循环状态在它持有会话时来自 KV pool
  （[运行](../running.md#并发请求)；`--max-running` 封顶）。

## Drafting

pack 的 MTP drafter 默认开启（`--spec` 默认 8；`--spec 0` 关闭）。draft 步作为 CUDA graph 运行，draft head 对
缩减后的候选词表打分。输出与纯解码逐位相同。

## 速度

RTX 5090 400 W 上 `basalt-bench --seed 1 -r 2`，`--kv int8`，pack 的 MTP drafter 取默认：

| 测试 | tok/s | 草稿接受 | 每草稿 token |
| --- | ---: | ---: | ---: |
| 提示词读取，16K token | 25,517 | | |
| Decode，对话 | 544 | 68.3% | 2.14 |
| Decode，结构化输出 | 1,005 | 98.3% | 6.41 |
| Decode，散文 | 503 | 62.3% | 1.94 |