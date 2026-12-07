# Flash-Next packs

[English](../../model-file/qwen38-flash-next.md)

## Flash-Next NVFP4 pack

官方文件是 NVIDIA 的检查点（[nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)，修订 `fc694b54`），稠密投影为 Q6_K。转换器直接读取 safetensors：专家逐位搬移，稠密 tensor 从 BF16 量化一次。

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54 --local-dir nvidia

# 6-bit dense (the official file)
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia \
    --out Qwen3.8-FN-NVIDIA-NVFP4.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"

# 8-bit dense variant
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia --dense-q8-0 \
    --out Qwen3.8-FN-NVIDIA-NVFP4-Q8.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"
```

`--mtp-dense FILE`（官方 NVFP4、UD-IQ1_M、UD-IQ2_XS 或 UD-IQ3_XXS pack 的 `mtp/dense` 字节）会换入一个调校过的 drafter 层；转换器把它记录在 `meta.mtp.dense` 中。基础词表必须是 NVIDIA 的。

## Flash-Next QAD pack

NVFP4 pack 的另一种选择，来自 NVIDIA 的量化感知蒸馏导出（[nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD)）：PPL 更低，离 BF16 更远，并不更快（[实测](../precision/qwen38-flash-next.md)）。路由专家保留它们的 NVFP4 码与缩放；MXFP8 投影与 NVFP4 共享专家成为 Q6_K（行不是整块的地方为 Q8_0），indexer 与 GDN a/b 行为 BF16，FP8 n-gram 分片为 Q8_0。drafter 与视觉塔来自基础 pack。

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4-QAD --local-dir qad
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-NVFP4.basalt --checkpoint qad \
    --out Qwen3.8-FN-NVFP4-QAD.basalt --name "Qwen3.8-Flash-Next NVFP4-QAD"
```

## Flash-Next FP4-Local pack

`--checkpoint` 也读取 Model Optimizer 的 FP4-Local 布局，如 [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)：分片位于 `tensors/`，路由专家的缩放是 CSF 流对（`weight_scale.nvfp4_csf_fixed`、`weight_scale.nvfp4_csf_exceptions`），投影是 MXFP8，norm 权重为 F32，n-gram 表为 NVFP4。

- **专家：**每个 CSF 对逐位解码为 UE4M3 缩放；码与缩放随后按 NVFP4 pack 的方式搬移。
- **投影：**MXFP8 值（E4M3 码，每 32 个一个 E8M0 缩放）精确地扩到 f32，然后成为 Q6_K（行不是整块的地方为 Q8_0），或引擎读 BF16 之处为 BF16，与 QAD pack 相同。
- **n-gram 表：**E2M1 码 × UE4M3 块缩放 × `weight_scale_2`，存为 Q8_0（一次舍入）。
- **drafter 与 vision：**从基础 pack 复制。

```sh
hf download nvidia/Qwen3.8-Flash-Next-FP4-Local --revision b9ce18a6 --local-dir fp4-local
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-NVFP4.basalt --checkpoint fp4-local \
    --out Qwen3.8-FN-FP4-Local.basalt --name "Qwen3.8-Flash-Next FP4-Local"
```

## Flash-Next EXL3 pack

来自 ExLlamaV3 检查点（Hugging Face 上的 [Qwen3.8-Flash-Next-exl3](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3)）。路由专家保留它们的 trellis 词与 fp16 `suh` / `svh` 向量；其余每个 tensor 以双精度重建并只存一次（[精度](../precision/exl3.md)）。tokenizer、drafter 与 vision 来自基础 pack，它必须是同一模型的；n-gram 表亦然，除非检查点带有 `ngram_embedding.safetensors`。

```sh
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-NVFP4-DQ8.basalt --exl3 DIR --out Qwen3.8-FN-EXL3.basalt
```

tokenizer section，连同聊天模板，是基础 pack 的。同一模型的调校过的模板用 `--chat-template FILE` 放入：它写为 `tokenizer/chat_template.jinja`，在 `tokenizer.chat_template` 中重复一遍，它的摘要记录在 pack 的元数据中。tokenizer 与词表仍是基础的。

`experts.layout` v5 的类型是 `160 + 2K`（K = 1 到 8，1.5、2.5、3.5）；blob 是 gate、up 与 down 的 trellis，随后是它们的六个 fp16 向量。

`DIR` 中有 `ngram_embedding.safetensors` 时，`per_layer_token_embd.weight` 的类型是 `180 + K`（K = 1 到 8）：160 个值的行，每个 `2 + 20K` 字节（一个 fp16 缩放与 160 个 K bit 的步长），`per_layer_token_embd.head_bias`（F16，160 x 16）持有头的偏置。`--ngram-from-base` 改为保留基础 pack 的表；`meta.exl3.n_gram_table` 说明是哪一个。