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

## DeepSeek native pack

仅从 DeepSeek 的发布（[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)，
或 `-1017`），用 `--checkpoint`。每个 tensor 都精确持有发布的值：

| 发布 | Pack |
|---|---|
| 路由专家：MXFP4（I8 E2M1 对，每 32 个一个 E8M0 缩放） | `experts`：ggml MXFP4（类型 39），逐位；layout v5 |
| FP8 投影：E4M3，每 32 x 32 块一个 UE8M0 缩放 | `gguf`：MXFP8（类型 46），码按存储的样子，每块的缩放在它的 32 行上各放一份；引擎读 BF16 之处为 BF16（indexer 的 `attn_q_b`） |
| embedding、输出头、其他 BF16 | `gguf`：按存储的 BF16；引擎读 F32 之处为 F32（加宽的）（norm、router、超连接权重） |
| Engram 表：E4M3，每 32 个一个 E8M0 缩放 | `engram`：类型 43 的 264 字节行（每 32 个值先是缩放，然后是码）；gate 是其 query 与 key 权重之积，F32 |
| DSpark drafter `mtp.*` | `dspark/gguf`：一个 `dflash` GGUF，tensor 与 llama.cpp 的 drafter 相同；投影 MXFP8，专家 MXFP4，Markov 表 BF16 |
| `vision.*`、`aligner.*`、`image_*` | `vision/mmproj`：一个 `deepseek41v` clip GGUF，BF16 矩阵与 F32 向量（融合的 `mlp.w1` 分成 gate 与 up） |

元数据、tokenizer 与 Engram 哈希常量（素数、层乘数、压缩 token 映射）来自 `config.json`、`tokenizer.json`、
`tokenizer_config.json` 与 `chat_template.jinja`，按 llama.cpp 转换器的算法计算。引擎在 tensor core 上运行
MXFP8 投影：decode 用 `native_mmvq`（每 32 个值的块是对 Q8_1 激活的精确 f16 MMA），prompt 用 FP8 块缩放
GEMM（`mxf8f6f4`，MXFP8 激活）；BF16 输出头用 `native_mmvq` 的 BF16 行（bf16 MMA），BF16 embedding 行
按存储的样子读取。

`--stream-shards` 让分片在它运行时到达（由另一个进程按文件顺序下载），每个用完即删，于是磁盘上只放着输出
和一两片分片：全部 48 个分片都会被读取，两个 Engram 分片最后。对 1214，pack 约 476 GiB：专家 268.9、
Engram 188.8、`gguf` 9.5、`dspark/gguf` 7.4、`vision/mmproj` 0.9。

```sh
python3 tools/convert/convert.py --checkpoint DeepSeek-V4.1-Flash-1214 --stream-shards \
    --out DeepSeek-V4.1-Flash-1214.basalt --name DeepSeek-V4.1-Flash-1214
```
