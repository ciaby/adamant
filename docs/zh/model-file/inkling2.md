# Inkling 2 Mini pack

[English](../../model-file/inkling2.md)

这些 pack（`Inkling-2-Mini-NVFP4-DQ8.basalt` 与 `Inkling-2-Mini-NVFP4-MX8.basalt`）仅来自 Thinking Machines Lab 的官方发布（[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)，Apache-2.0）：两个 safetensors 文件（`model` 与 DSpark drafter `mtp`）、`config.json`、`hf_quant_config.json`、tokenizer 文件与聊天模板。没有其他输入。模型类型 `inkling2_loop` 的检查点上，`convert.py --checkpoint` 运行的是 [checkpoint_inkling2.py](../../../tools/convert/checkpoint_inkling2.py)；`--drafter` 与 `--head` 不适用（drafter 在发布里）。

```sh
hf download thinkingmachines/Inkling-2-Mini --local-dir Inkling-2-Mini
python3 tools/convert/convert.py --checkpoint Inkling-2-Mini --out Inkling-2-Mini-NVFP4-MX8.basalt --name "Inkling 2 Mini"
```

- `experts` 与 `experts.layout`：24 层每层的路由专家，每层 128 个，每个专家一个 blob，按 `[gate | up | down]` 顺序（checkpoint 的 `w13` 行交替 gate 与 up；它们被分开）。`experts.layout` 是文本文件，头行之后每层一行 `layer gu_type d_type offset blob_bytes`。
  - 第 0 到 19 层（发布的 NVFP4）：NVFP4（类型 40）blob。E2M1 码与每 16 个值的 E4M3 缩放逐位搬移，半字节重组为 64 值块；blob 以 FP32 尾部 `{s_gate, s_up, s_down, 0}` 结束，其中 `s = amax / outer_scale_denominator` 取专家各矩阵的（gate 与 up 共享一个 `s`，来自 `w13`）。
  - 第 20 到 23 层（发布的 MXFP8），MX8 pack：MXFP8（类型 46）blob，无尾部：128 值块，四个 UE8M0 缩放后跟 128 个 E4M3 码（132 字节），发布自带的位。
  - DQ8 pack 中的同样各层：Q8_0 blob，无尾部（每 32 个值 34 字节）。每个值是它的 E4M3 码乘 2^(UE8M0 - 127)，按 ggml 的参考 Q8_0 舍入；一个 Q8_0 块就是一个 MXFP8 块。舍入误差：[精度](../precision/inkling2.md)。`convert.py` 写出 MX8 形式；两者都能加载。
  - 引擎一次读专家的一行 256 个值，所以它给每层的专家分配时在最后一个 blob 之后多留 `mmq::read_past_bytes` 个额外的置零字节；文件里没有这些字节。
- `gguf`：其余每个文本 tensor，用 llama.cpp 风格的名字。注意力投影（q、k、v、相对偏置、gate、sink、output）与 k、v 短卷积的权重投影为 Q8_0（ggml 对 BF16 值的参考舍入）；token 嵌入与输出头按存储为 BF16，真实词表（201,024 中的 200,058）之外的填充行被丢弃，引擎加载时把头舍入到 Q8_0；循环控制器按存储为 BF16；norm、块残差与消息查询、router 及其偏置、短卷积抽头、相对偏置表与 clip 缩放为 F32（精确）。drafter 的 tensor 以 `dspark.*` 在其中，按存储为 BF16 与 F32。
- `vision/mmproj`：视觉塔，作为 llama.cpp 的 clip GGUF（projector `inkling2v`），按存储为 BF16 与 F32。
- `tokenizer/*` 与 `meta`：发布的 tokenizer 文件与聊天模板、它的几何（24 层、前奏、核心与尾声范围、循环的遍数、专家）与许可证；pre-tokenizer 是 checkpoint 的 o200k 切分。
- 每种舍入都是确定性的，只运行一次，由 worker 进程分片进行。每个 tensor 怎样舍入、在质量上付出什么：[精度](../precision/inkling2.md)。