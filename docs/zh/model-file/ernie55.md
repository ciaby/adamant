# ERNIE-5.5-Flash pack

[English](../../model-file/ernie55.md)

这个 pack（`ERNIE-5.5-Flash-Preview-MXFP4.basalt`）直接由百度官方的 Hugging Face 发布（[baidu/ERNIE-5.5-Flash-Preview](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)，Apache-2.0 预览权重）构建：safetensors 分片、`config.json`、`generation_config.json`、tokenizer 文件，以及自带的 `model.mtp.*` DSpark drafter tensor。模型类型 `ernie5_5_moe` 的检查点上，`convert.py --checkpoint` 运行的是 [checkpoint_ernie55.py](../../../tools/convert/checkpoint_ernie55.py)；[dspark_ernie55_attach.py](../../../tools/convert/dspark_ernie55_attach.py) 随后追加 `dspark` section，无需重新转换主权重。

```sh
hf download baidu/ERNIE-5.5-Flash-Preview --local-dir ERNIE-5.5-Flash-Preview
python3 tools/convert/convert.py --checkpoint ERNIE-5.5-Flash-Preview --out ERNIE-5.5-Flash-Preview-MXFP4.basalt --workers 16
python3 tools/convert/dspark_ernie55_attach.py --checkpoint ERNIE-5.5-Flash-Preview --into ERNIE-5.5-Flash-Preview-MXFP4.basalt --workers 16
```

- `experts` 与 `experts.layout`：42 个 MoE 层（第 1 到 42 层）的路由专家，每层 512 个，每个专家一个 MXFP4（类型 39）blob，按 `[w1 (gate) | w3 (up) | w2 (down)]` 顺序，由发布中成对的 E2M1 半字节与 UE8M0 块缩放逐位打包而成（每 32 个值 17 字节）。`experts.layout` 每个 MoE 层带一行 `layer 39 39 offset blob_bytes`。
- `gguf`：其余每个语言模型 tensor，用 Basalt 的 `ernie55` 名字。128×128 分块 FP8 投影反量化到 F32 并一次舍入到 Q8_0（ggml 的参考舍入）；`token_embd.weight`、`output.weight`、压缩器投影与 indexer 的 `wk` / `weights_proj` / `flash_gate` 保留为 BF16；norm、mHC 混合器（转置为 `[out, in]`）/ 偏置 / 堆叠的 `[pre, post, res]` 缩放、折叠的 VHA PostMix（`I + V @ U^T`）、注意力 sink、压缩器 APE、分裂特征 router（`[w0; w1]`）、router 偏置与逐专家缩放，以及 lm_head multimax 参数为 F32。可选的 FlashIndexer tensor（`flashindexer/flashindexer.safetensors`）存在时自动包含。
- `dspark`：3 阶段 SWA-mHC DSpark drafter（`model.mtp.*`）：64 字节对齐的 dense、注意力、mHC、Markov（`markov_w1` 转置 BF16、`markov_w2` Q8_0）与置信度头 tensor，随后在 4096 字节边界上是按 `[w1 | w3 | w2]` 顺序排列的连续 MXFP4 路由专家 blob，索引在 `meta["dspark"]` 中。追加不碰更早的每个 section，`--roll-back` 逐位恢复 pack。
- `tokenizer/*` 与 `meta`：发布的 BPE 词表、合并、token 类型、元数据与许可证。
- 每个 tensor 怎样舍入、在质量上付出什么：[精度](../precision/ernie55.md)。