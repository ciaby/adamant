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
`--expert-device cuda` 需要转换器的环境里有带 CUDA 的 PyTorch；`requirements.txt` 只覆盖 CPU 路径。

`--splice PACK --ple-q iq4_nl --checkpoint Qwen4-35B-A3B --out NEW.basalt` 用转换器当前的规则对一个从同一检查点构建的
pack 的 n-gram 表再次舍入：表留在 `gguf` 里的位置，`meta` 记录新规则，其他每个 section 逐字节复制。`--ple-q q8_0`
同样方式构建带 Q8_0 行的表的 pack（大约大 10 GB，`--ple-io ram` 时 20.3 GiB 的 RAM）；`gguf` 的其他 tensor 保持它们的
字节，跟着更大的表移动。

`--splice PACK --experts-mxfp8 0-39 --checkpoint Qwen4-35B-A3B --out NEW.basalt` 把列出的层的路由专家从检查点的 BF16
权重到 MXFP8 一次舍入（type 46：每 32 值一个把最大幅值带进 448 之内的 UE8M0 缩放，E4M3 码取最近；gate、up 与 down
一样，没有尾部；一个专家 3,244,032 字节，全部 40 层 33.2 GB）。其他层保留 PACK 的专家，其他每个 section 逐字节复制；
Q8_0 n-gram 表是另一次 `--ple-q q8_0` splice。decode 在每个窗口的 tensor-core tile 上运行 MXFP8 层（W8A16、bf16
激活），提示词路径在 FP8 block-scaled tensor cores 上；这样的 pack 在一张 GPU 上运行（peer 卡或 layer split 在启动时
被拒绝）。

`--splice PACK --mtp --checkpoint DIR --out NEW.basalt` 从 DIR 的 `mtp.*` tensor 对一个 `--one-copy` pack 的草稿层再次
转换，用于只改变 MTP 权重的检查点修订：`mtp/dense`、`mtp/experts` 与 `hc_fp8` 里的草稿层矩阵按五个步骤写它们的方式
写出，`meta.sources` 跟着 DIR 的分片，其他每个 section 逐字节复制。DIR 只需要 `config.json` 和持有 `mtp.*` tensor 的
分片；它们的形状必须是 pack 的。对新转换，`meta.mtp.source_sha256` 对源 tensor 的字节与名字取哈希，格式与取回的 MTP
manifest 相同。较旧的检查点构建记录的是 tensor 布局的摘要。

## 8-bit pack

对于 VRAM 够的卡（96 GB 的卡放得下每个专家），一条命令直接从 BF16 检查点与 DFlash 2 drafter 构建 8-bit pack（仅 CPU；
路由专家占去大部分时间）：

```sh
python3 tools/convert/convert.py --checkpoint Qwen4-35B-A3B --experts-mxfp8 0-39 --dense-q8-0 --ple-q q8_0 --head-i8 \
    --drafter Qwen4-35B-A3B-Dflash2 --out Qwen4-35B-A3B-MXFP8.basalt
```

| 部分 | 形式 |
| --- | --- |
| 路由专家 | MXFP8（type 46），每层，从 BF16 一次舍入（如上 `--splice --experts-mxfp8`） |
| 注意力、GDN 与共享专家投影 | `gguf` 里的 Q8_0 块（`--dense-q8-0`），提示词路径在 int8 tensor cores 上，每 32 值的激活舍入 |
| 超连接 | `hc8`：int8 码、每 32 值一个 fp16 缩放，从 BF16 矩阵 |
| 输出头 | `head_i8`（`--head-i8`），在 Q8_0 `output.weight` 旁边 |
| n-gram 表 | Q8_0（`--ple-q q8_0`） |
| drafter | 检查点 `mtp.*` tensor 的 MTP 层、作为 `dflash2` 的 DFlash 2（`--drafter`） |

只改变 MTP 权重的检查点修订从一个链接着基础分片并持有新分片的目录构建。这个 pack 像每个 MXFP8 pack 一样在一张 GPU
上运行；它的专家是 33.2 GB，卡放不下的部分经 PCIe 流送。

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

## 从 GGUF 构建 IQ3_S

同一个模型的 GGUF 量化：ISTA-DASLab 的 GSQ-RCO IQ3_S
（[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)）与 RadixArk 的
DFlash 2 drafter（[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)）。下载把模型
命名为两个分片，但第二个文件其实是 `ngram/` 下的 BF16 n-gram 表：它顶替分片的文件名，转换器就会在旁边找到它。约
120 GB 的空闲磁盘放得下源文件和 pack：

```sh
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
    Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    mmproj-Qwen4-35B-A3B-BF16.gguf ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
    --local-dir Qwen4-35B-A3B-GSQ-RCO-GGUF
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir Qwen4-35B-A3B-Dflash2
ln -s ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
    Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf

# 1. the pack: IQ3_S experts as the GGUF stores them, the BF16 n-gram table, the vision tower;
#    --compat-bf16 lifts this GGUF's Q8_0 hyper-connections to BF16
python3 tools/convert/convert.py \
    --gguf Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --mmproj Qwen4-35B-A3B-GSQ-RCO-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
    --compat-bf16 \
    --out Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt

# 2. DFlash 2 joins as the dflash2 section; --undo-dir holds what --roll-back restores
python3 tools/convert/convert.py --drafter Qwen4-35B-A3B-Dflash2 \
    --into Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt \
    --undo-dir Qwen4-35B-A3B-GSQ-RCO-IQ3_S.drafter-undo
```

`--verify` 对照源 GGUF 读回 pack，不写任何内容：
`python3 tools/convert/convert.py --verify Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt --gguf Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`。

路由专家保持 GGUF 存储的 IQ3_S 形式，n-gram 表保持发布时的 BF16，它是文件的大部分，像 NVFP4 pack 的表一样从 SSD
读取（`--ple-io ram` 把它锁进 RAM）。投影与头保持 GSQ-RCO 配方给每个 tensor 的量化（头是 Q6_K），范数是 BF16 或
F32；超连接是 int8（`hc8`）。GGUF 把这些投影存为 Q8_0，因此构建传 `--compat-bf16`：它先以 round-to-nearest-even
把它们提升到 BF16，并在 `meta.conversions` 中记录每次提升。没有 `mtp/` section：GGUF 路线丢掉 llama.cpp 的 next-n 块，所以 drafter 是 DFlash 2，
单卡上的默认。`--draft-vocab data/draft-vocab/qwen4-mtp.txt` 给它一个 draft 词表，它的 head 就对这个列表里的行打分，
而不是整个 248,320 行的 head。转换器用 GGUF 自己的名字给 pack 取名（`Qwen4 35B A3B GSQ-RCO`）；传 `--name` 记录别的名字。

## Qwen4-35B-A3B EXL3 pack

从一个 ExLlamaV3 检查点（[Qwen4-35B-A3B-exl3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)，每个码率一个分支），
像 [Flash-Next EXL3 pack](qwen38-flash-next.md#flash-next-exl3-pack) 那样；tokenizer、聊天协议、drafter、vision 与 n-gram
表来自 BASE。BASE 要么是发布的 pack（不需要其他下载），要么是从 GGUF 转换的 Q8_0 pack
（[Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)），它给出 Q8_0 n-gram 表：

```sh
hf download turboderp/Qwen4-35B-A3B-exl3 --revision 6.08bpw_h6_ng8 --local-dir exl3-608 --exclude "cal_trace.*"

# BASE: the published pack
python3 tools/convert/convert.py --sections-from Qwen4-35B-A3B-NVFP4.basalt --exl3 exl3-608 --ngram-from-base \
    --out Qwen4-35B-A3B-EXL3-6.08.basalt

# or BASE: a Q8_0 pack from the GGUF, with the published pack's DFlash 2 drafter and vision
hf download unsloth/Qwen4-35B-A3B-GGUF --include "Q8_0/*" --local-dir gguf
python3 tools/convert/convert.py --gguf gguf/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --compat-bf16 \
    --sections-from Qwen4-35B-A3B-NVFP4.basalt --name "Qwen4-35B-A3B Q8_0" --out Qwen4-35B-A3B-Q8_0.basalt
python3 tools/convert/convert.py --sections-from Qwen4-35B-A3B-Q8_0.basalt --exl3 exl3-608 --ngram-from-base \
    --out Qwen4-35B-A3B-EXL3-6.08.basalt
```

发布的 pack 作 BASE 给出它的 IQ4_NL n-gram 表（10.7 GiB，39.0 GiB 的 pack），GGUF 给出它的 Q8_0 表（20.3 GiB，
48.6 GiB）；KLD 0.0360 对 0.0321，不开起草时 decode 速度相同
（[精度](../precision/qwen4-35b-a3b.md#exl3-packs)）。

- 检查点的 `ngram_embedding.safetensors` 的行是 128 个值（`n_embd` 2048 / 16）；引擎的 EXL3 n-gram 行
  （`180 + K`）是 160，所以 `--ngram-from-base` 保留 BASE 的表。
- 下载时把 `cal_trace.safetensors`（标定输入 id）留在外面：转换器拒绝不是模型文件的非分片文件。
- 发布的 pack 把 248077 及以上未用的 id 命名为 `<|reserved_token_n|>`，并把每个 `tiktoken.model` 条目的每种拆分都列为
  merge（500,709）；检查点的 `merges.txt` 每个条目只有一处拆分（247,587）。`--exl3` 把两者都当作检查点的 tokenizer
  接受。GGUF 把那些 id 命名为 `[PADn]`，没有 `bos_token_id`，`--sections-from` 与 `--exl3` 都接受（两边都不加 BOS）。
- drafter 是 BASE 的 `dflash2`，带 `mtp/draft_vocab`。`hc_fp8`、`dense_i8` 与 `head_i8` 是发布的 pack 对它自己的权重的
  舍入，不被复制。发布的 pack 是 `--one-copy`，所以没有 `hc_fp8` 它的 MTP 层无法运行：它连同一条说明被留外（`--exl3`，
  或 GGUF 路线里的 `--sections-from`），pack 只用 DFlash 2 起草，于是 layer split 没有 drafter 也能运行
  （[起草](../models/qwen4-35b-a3b.md#drafting)）。