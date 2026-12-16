# Qwen4-35B-A3B

[English](../../models/qwen4-35b-a3b.md)

Qwen 的第一个 Qwen4 发布，在 Qwen4-Exp 架构上（`qwen4exp`，[Flash-Next](qwen38-flash-next.md) 运行的那个），
用它自己的宽度。在一张 GPU 上用与任何模型相同的命令运行：`basalt serve PACK`。它支持什么：
[模型](index.md)。舍入与质量：[精度](../precision/qwen4-35b-a3b.md)。

## Pack

一个 `.basalt` 文件，由官方 BF16 检查点
（[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)）与 RadixArk 的 DFlash 2 drafter 构建：

- 下载：[Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)
  （`hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models`）。
- 构建它：[模型文件](../model-file/qwen4-35b-a3b.md)。
- GGUF：ISTA-DASLab 的 GSQ-RCO IQ3_S
  （[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)）加 RadixArk 的
  DFlash 2 drafter：[从 GGUF 构建 IQ3_S](../model-file/qwen4-35b-a3b.md#从-gguf-构建-iq3_s)。这个 pack 在 Ada 卡上运行：
  `qwen4exp` 是 Ada（sm_89）构建携带的两个模型 id 之一。

路由专家是 NVFP4，按每个专家看到的输入的统计舍入（带误差反馈的加权缩放）；稠密投影是 int8 行，每行一个 FP32
缩放，decode 窗口的输出头是同样方式的 int8 副本；超连接作为 FP8 行读取（E4M3，每行一个 BF16 缩放）；n-gram 表
是 IQ4_NL，它是文件的大部分，从 SSD 读取（或 `--ple-io ram` 从 RAM）；视觉塔、带它的 draft 词表的 MTP drafter
与 DFlash 2 drafter 都在里面。每个阶段及其质量代价：[精度](../precision/qwen4-35b-a3b.md)。

其他来源用 `convert.py --checkpoint` 转换：RadixArk 的 NVFP4 检查点
（[RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)，校准的专家缩放）保留它的
专家码与缩放，Qwen 的 FP8 检查点（[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)，块
FP8 专家）被反量化并一次性舍入到 NVFP4。

## 架构

40 层（30 门控 delta-net、10 个带 indexer 的 QSA 稀疏注意力），hidden 2,048，16 个注意力头（2 个 256 的 KV
头），rank 256 的 4 条超连接流，第二层上的逐层 n-gram 嵌入（PLE），每层 256 个路由专家（top-8）加一个共享专家。
部分旋转（每个头的四分之一）带交错的 M-RoPE，原生上下文 1,048,576。pack 的形状是引擎的 `kA3b`：它的 kernel 按
形状构建，与 Flash-Next 的一样。

## 聊天

pack 命名它的 chat 协议（`tokenizer.chat_protocol = qwen4`），服务器用 Qwen 自己的编码器渲染会话
（`encoding_qwen4.py`，在 `serve/models/qwen4_encoding.py`）而不是兼容性 Jinja 模板：tool schema、在自己角色里的
tool 结果，以及系统轮中的推理力度（`xhigh`、`high`、`low`、`off`）。生成在 `<|im_end|>` 与 `<|endoftext|>` 上
停止。采样默认值是检查点的 `generation_config.json`（temperature 1.0、top-p 0.95、top-k 20）；请求的字段优先。

## 图像与视频

图像需要 `--vision dynamic`（`basalt serve` 启动时视觉关闭）：编码器为它读取的图像的大小借专家缓存槽位，所以
图像之间它不占 VRAM。图像至多 16,384 个合并 token（处理器的 `longest_edge`，16,777,216 像素），至少 64 个。
视频默认在它的所有帧上至多 12,288 个合并 token（视频处理器自己的预算），按每秒 2 帧采样；`--video-max-tokens`
设定另一个预算，至多 262,144。Qwen 的长视频设置（`longest_edge` 469,762,048，约 224k 视频 token）是
`--video-max-tokens 229376` 加一个容纳它的上下文。

## 内存与卡

- **单卡：** 32 GB 卡上每个专家都驻留，n-gram 表的行按需从 SSD 读取（`--ple-io ram` 改为把表锁定在 RAM，它读
  它的行更快并占用 RAM）。
- **16 GB 卡：** 装不下的专家留在共享专家层的 RAM 里，自适应交换放置会话要用的那些。单张 RTX 5060 Ti
  （`"gpu": "1"`）上起草、图像、视频、工具与并行槽位都运行。随附的 profile
  （`data/profiles/qwen4exp-40x256.prof`）是在那张卡上学习的。
- **上下文：** `--max-context`，默认 8,192，至多 1,048,576。`--kv` 默认 `fp16`；`int8`（推荐）或 `nvfp4`。
- **槽位：** 至多 64 个请求无需设置同时运行，每个槽位的 cell 与循环状态来自 KV pool
  （[运行](../running.md#并发请求)；`--max-running` 封顶）。

## Drafting

默认开启（`--spec` 默认 8；`--spec 0` 关闭）：单卡上用 pack 的 DFlash 2 块 drafter（如果有，见下），否则以及
多卡上用它的 MTP drafter。贪心输出在起草开或关时逐位相同。转换器给 drafter 一个 draft 词表
（`data/draft-vocab/qwen4-mtp.txt`，`mtp/draft_vocab` section）：它的 draft 步从那些行的副本给那些 token 的 head
行、加上列表缺的会话自己的 token 打分，而不是整个 248,320 行的 head。不带它转换的 pack 在整个 head 上起草且更
慢，head 是 int8 行的 pack 也一样（`head_i8`，发布的 pack）：那个 head 没有第二份副本。

RadixArk 的 DFlash 2 块 drafter
（[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)，发布时 0.8 GB BF16，
pack 中按舍入后存储）作为它的 `dflash2` section 加入 pack，随后是单卡上的默认 drafter（`--drafter mtp` 改取
MTP；多卡时 MTP 是默认，`--drafter dflash2` 要求块 drafter，它不做层拆分地运行）：

```sh
python3 tools/convert/convert.py --drafter Qwen4-35B-A3B-Dflash2 --into Qwen4-35B-A3B.basalt --undo-dir UNDO
```

它读五个目标层，每个作为下一层的 block 输入（超连接读取的混合行），在一遍中起草 7 个 token 的因果 block，它的
selector 在目标 head 的 top 16 候选中挑选路径。带 pack 的 draft 词表时它的 head 给列表的基础 token 与 1,024 个
上下文行（列表缺的、会话用过的 token：每个草稿的 anchor、提示词最近的 768 个）打分，而不是每一行。它在结构化
输出上比 MTP 快得多（几乎每个草稿都被保留，每窗口超过 7 个 token），在散文上略慢。它在单卡上运行（无层拆分）。

## 速度

decode 窗口以 16-bit 激活运行路由专家；1,024 个 token 或以上的提示词读取把它们作为 FP4 乘积运行。

RTX 5090 400 W，`--kv int8`，`--ple-io ram`，`--max-context 262144`，一次一个请求（`bench.sh`，两次运行中的
第二次）。Decode，tok/s：

| 测试 | Drafter 关（`--spec 0`） | MTP（`--drafter mtp`） | DFlash 2（单卡上的默认） |
| --- | ---: | ---: | ---: |
| 对话 | 313 | 392 | 445 |
| 结构化输出 | 313 | 529 | 1,080 |
| 散文 | 313 | 346 | 369 |

提示词读取，tok/s（经服务器的一个请求，两次中的第二次）：

| 提示词 | tok/s |
| --- | ---: |
| 16K token | 32,715 |
| 32K token | 31,173 |

各 4096 token 的并发结构化输出请求（DFlash 2，`--max-context 16384`），全部运行期间的合计 tok/s：

| 请求数 | 1 | 4 | 8 | 32 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 1,059 | 2,398 | 3,386 | 5,581 |