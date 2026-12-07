# DeepSeek packs

[English](../../model-file/deepseek.md)

## DeepSeek pack

- `dense`：F32 与 BF16 tensor。`gguf`：量化的非专家 tensor。`experts`：每层的路由专家。
- `engram`：仅 Engram 表（144 字节的 IQ4_NL 行、176 字节的 Q5_K 行、210 字节的 Q6_K 行，NVFP4 pack 中为 136 字节的 MXFP4 行，或 264 字节的 MXFP8 行：类型 43，每 32 个值一个 E8M0 缩放后跟 32 个 E4M3 码），按 2 MiB 对齐。
- `vision/mmproj`：只在用 `--mmproj` 构建时才有；引擎与 `basalt-vision --model FILE.basalt` 都就地读取它。
- `dspark/gguf`：DeepSeek 的 DSpark drafter。把它附加到现有 pack 上，无需复制权重：

```sh
python3 tools/convert/convert.py --dspark DRAFTER.gguf --into PACK.basalt --undo-dir DIR
```

`--roll-back --into PACK.basalt --undo-dir DIR` 撤销它。

## DeepSeek NVFP4 pack

来自 NVIDIA 的检查点（[nvidia/DeepSeek-V4.1-Flash-1017-NVFP4](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4)），带上一个 DeepSeek pack 的 tokenizer、元数据、vision projector 与 DSpark drafter（`--sections-from`）。路由专家逐位搬移；FP8 投影（32 x 32 块缩放）成为它们精确值的 Q8_0，基础 pack 读 BF16 之处为 BF16；MXFP4 Engram 行被保留；每个 tensor 都对基础 pack 检查。`--stream-shards` 让分片在它运行时到达（由另一个进程按文件顺序下载），每个用完即删，于是磁盘上只放着输出和一两片分片。需要路由专家的分片，以及持有其他 tensor 与 Engram 表的分片；drafter 与 vision 的分片不需要。

```sh
python3 tools/convert/convert.py --sections-from DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt --checkpoint nvidia-ds \
    --stream-shards --out DeepSeek-V4.1-Flash-1017-NVFP4.basalt --name "DeepSeek-V4.1-Flash-1017 NVFP4"
```