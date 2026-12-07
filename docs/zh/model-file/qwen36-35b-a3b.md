# Qwen3.6-35B-A3B pack

[English](../../model-file/qwen36-35b-a3b.md)

`Qwen3.6-35B-A3B-NVFP4.basalt`（21.1 GiB）直接由官方 BF16 safetensors 检查点（[Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)，修订 `345d467b`）构建：

```sh
hf download Qwen/Qwen3.6-35B-A3B --revision 345d467b --local-dir qwen36
python3 tools/convert/convert.py --checkpoint qwen36 --out Qwen3.6-35B-A3B-NVFP4.basalt --name "Qwen3.6-35B-A3B NVFP4"
```

`convert.py` 检测到 `model_type == "qwen3_5_moe"` 后运行 `tools/convert/checkpoint_qwen35moe.py`，它在 GPU 上把每层 256 个路由专家舍入到 4-bit NVFP4，并把稠密投影、MTP drafter、tokenizer、聊天模板与视觉塔打包进一个 v2 `.basalt` 文件。