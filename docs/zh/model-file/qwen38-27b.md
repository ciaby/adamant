# Qwen3.8-27B pack

[English](../../model-file/qwen38-27b.md)

发布的 pack 仅来自 QUASAR 的量化感知 NVFP4 检查点（[QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)，修订 `4a22293a`，Apache-2.0，每个投影都是 compressed-tensors 形式的 NVFP4），没有基础 pack：tokenizer、元数据、MTP 层与视觉塔来自检查点自带的文件。`--drafter` 加上 DFlash 2 块 drafter（[z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)，修订 `50307d4c`）。

```sh
hf download QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 --revision 4a22293a --local-dir quasar
hf download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c --local-dir dflash2
python3 tools/convert/convert.py --checkpoint quasar --drafter dflash2 --out Qwen3.8-27B-QUASAR-NVFP4.basalt --name "Qwen3.8-27B QUASAR NVFP4"
```

- `gguf`：每个 tensor 都用 llama.cpp 的 `qwen35` 名字。GDN、注意力与 MLP 投影逐位搬移为 `NVFP4_PLANES`（类型 45，见下），`1 / weight_global_scale` 以 FP32（舍入一次）作为 `<name>.scale`。GDN 的 a 与 b 投影（检查点中为 NVFP4，48 行）成为它们值的 BF16，一次舍入到最近。MTP 层与 drafter 的 BF16 投影为 Q8_0；token 嵌入按存储为 BF16；norm 为 F32，偏移已折叠进去（精确）；GDN 值 head 按 GGUF 顺序（qkv 与 z 的行、out 投影的列，整体搬移）。
- BF16 输出头成为 `F8_E4M3` 行（类型 44：每个值一个字节，Basalt 自己的类型 id），每行的 FP32 缩放（它的 amax / 448）在 `output.scale`（F32 [rows]）中，每个值是最近的 E4M3 码。`--head nvfp4` 改为把它舍入到 `NVFP4_PLANES`（tensor 缩放 amax / (6 x 448)，每 16 个值在 amax / 6 的一半到四倍中取平方误差最小的 UE4M3 缩放），更小的头，更多的误差（[精度](../precision/qwen38-27b.md)）。
- `vision/mmproj`：BF16 塔写成 llama.cpp 的 clip GGUF（`qwen3vl_merger`）；旁边是 `vision/text_vocab`。
- drafter 的特征投影按每个目标层一个块存储（`dflash.fc.N`），所以引擎在每层结束时投影该层的行。引擎拒绝 MLP 与头是 ggml 块（类型 40）NVFP4 的 27B pack，并要求重新转换。

NVIDIA 的检查点（[nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4)，修订 `482ca0f3`）用同样的命令转换：

```sh
hf download nvidia/Qwen3.8-27B-NVFP4 --revision 482ca0f3 --local-dir nvidia
python3 tools/convert/convert.py --checkpoint nvidia --drafter dflash2 --out Qwen3.8-27B-NVFP4.basalt --name "Qwen3.8-27B NVFP4"
```

- 它的 MLP 与输出头是 NVFP4，逐位搬移为 `NVFP4_PLANES`，每个矩阵的 FP32 `weight_scale_2` 作为 `<name>.scale`；它的 GDN 与注意力投影是 FP8，保留它们的 E4M3 码为 `F8_E4M3`，每个矩阵的 FP32 `weight_scale` 作为 `<name>.scale`。其余与上面相同。

## UBTree drafter

`--drafter` 也接受 [inclusionAI/Qwen3.8-27B-UBTree](https://huggingface.co/inclusionAI/Qwen3.8-27B-UBTree)：

```sh
hf download inclusionAI/Qwen3.8-27B-UBTree --local-dir ubtree
python3 tools/convert/convert.py --checkpoint quasar --drafter ubtree --out Qwen3.8-27B-QUASAR-NVFP4-UBTree.basalt --name "Qwen3.8-27B QUASAR NVFP4 UBTree"
```

转换器在有界的 chunk 中对照目标的 BF16 嵌入评估前驱与后继 token MLP，把每个线性输出与 SiLU 舍入到 BF16。它们的因子表与共享隐藏投影保持 BF16；指数化后的逐深度一元与修正缩放保持 F32。骨干遵循块 drafter 的 Q8 打包。pack 保留每个深度的全部 64 个候选与全注意力上下文；运行时把它的上下文缓冲区限制到 `--max-context`。训练好的草稿块有 16 个位置，与验证树的节点预算无关。

## `NVFP4_PLANES`（tensor 类型 45）

`rows` x `K` 的 NVFP4 矩阵（rows 是 128 的倍数，K 是 64）作为一个 tensor 中的两个平面，每 64 个值 36 字节，与 ggml 的 NVFP4 块相同，即稠密积用 TMA 读取的布局（NInfer 与 Infernix 的 `block_scale_k16_m128x4`）：

- **码**，从 tensor 开始起 `rows * K / 2` 字节：行主序，一行的字节 `b` 在低半字节持有值 `2b`、在高半字节持有 `2b + 1`（E2M1，按 NVIDIA 检查点的存储方式）。
- **缩放**，紧跟码之后的 `rows * K / 16` 个 UE4M3 字节，每 16 个值一个：128 行 x 4 组的 512 字节 tile，行块主序，因此行 `r` 与组 `g`（`= k / 16`）的缩放位于 `((r / 128) * (K / 64) + g / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + g % 4`。
- 矩阵的 FP32 缩放是单独的 F32 [1] tensor `<name>.scale`；一个值是 `e2m1 * ue4m3 * scale`。

[nvfp4_planes.hpp](../../../include/basalt/kernels/nvfp4_planes.hpp) 是引擎中这份布局的副本。