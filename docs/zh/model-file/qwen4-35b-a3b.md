# Qwen4-35B-A3B pack

[English](../../model-file/qwen4-35b-a3b.md)

`Qwen4-35B-A3B-NVFP4.basalt` 由 Qwen 的官方 BF16 检查点（[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)）与 RadixArk 的 DFlash 2 块 drafter（[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)）构建。五个步骤，每一步读取前一步写下的内容：

```sh
hf download Qwen/Qwen4-35B-A3B --local-dir Qwen4-35B-A3B
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir Qwen4-35B-A3B-Dflash2

# 1. statistics of the inputs each routed expert sees (vLLM over calibration conversations)
python3 tools/convert/qwen4_expert_stats.py --model Qwen4-35B-A3B --data DATA_DIR --out stats.npz

# 2. the pack: calibrated NVFP4 experts, an IQ4_NL n-gram table, the vision tower, the MTP drafter and its draft vocabulary
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --out BASE.basalt \
    --expert-stats stats.npz --expert-device cuda --ple-q iq4_nl

# 3. the dense projections as int8 rows, the only copy of them
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --dense-i8 only --splice BASE.basalt --out I8.basalt

# 4. the output head's int8 rows, the hyper-connections' FP8 rows and the DFlash 2 drafter; every other section is copied
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --splice I8.basalt --head-i8 --hc-fp8 \
    --drafter Qwen4-35B-A3B-Dflash2 --out HEAD.basalt

# 5. every tensor in one form: the copies the int8 and FP8 sections replace leave the other sections
python3 tools/convert/convert.py --one-copy --splice HEAD.basalt --out Qwen4-35B-A3B-NVFP4.basalt
```

没有 `--expert-stats` 时，专家在没有校准数据的情况下舍入（每 16 个值取平方误差最小的 UE4M3 缩放）；`--expert-device cpu`（默认）在 CPU worker 上运行同样的规则，带误差反馈，慢得多。pack 把这条规则记录在 `meta.checkpoint.experts.repack` 中。

## Sections

- `experts`、`experts.layout`：每层 256 个路由专家，NVFP4 blob 以 FP32 尾部 `{s_gate, s_up, s_down, 0}` 结束。码来自 BF16 权重对照统计文件的误差反馈（GPTQ）舍入。
- `dense_i8`：各层（注意力、GDN、QSA、共享专家）的每个稠密投影，indexer 的 q 与 k，作为 int8 码 `[out][in]`，随后每行一个 FP32 缩放（amax / 127）。它是各层注意力、GDN 与共享专家投影的唯一副本；提示词与 decode 路径读取它。
- `gguf`：n-gram 表为 IQ4_NL，token 嵌入为 Q8_0，用 llama.cpp 风格的名字。
- `hc_fp8`：超连接的 down 与 up 矩阵（以及草稿层的）作为 E4M3 码，每行一个 BF16 缩放，从 BF16 一次舍入，是它们的唯一副本；提示词与 decode 路径读取它。
- `head_i8`：输出头作为 int8 行，每行一个 FP32 缩放（amax / 127），从 BF16 的 `lm_head` 一次舍入，是它的唯一副本。
- `dense`、`dense.index`：decode 路径从一个 pool 读取的小 tensor（router、卷积与 norm），是它们的唯一副本。
- `mtp/dense`、`mtp/experts`、`mtp/draft_vocab`：模型的 MTP 层（Q8_0 与 BF16 稠密、Q2_0 专家）与它的草稿词表。
- `dflash2`：RadixArk 的 drafter，它的 fc、注意力与 MLP 投影为 Q8_0，卷积的 kernel 投影与候选选择器为 BF16。
- `vision/mmproj`、`vision/text_vocab`、`tokenizer/*`、`meta`：视觉塔、tokenizer 与聊天协议、检查点的几何与 Apache License 2.0。

没有 `hc_fp8`、`head_i8` 或 `dense_i8` 的 pack 也能运行：引擎按 pack 持有的形式读取每个 tensor（超连接用 `hc8` int8 副本，头用 GGUF 的 `output.weight`，稠密投影用 GGUF 的 Q6_K 或 Q8_0 tensor），在加载时选定一次，绝不按窗口大小选。

每个阶段怎样舍入、在质量上付出什么：[精度](../precision/qwen4-35b-a3b.md)。