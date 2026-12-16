# `.basalt` 模型文件

[English](../model-file.md)

一个模型就是一个文件。它装着引擎、服务器与 vision sidecar 要加载的一切：权重、tokenizer 与聊天模板、MTP 或 DSpark drafter、8-bit 超连接副本、vision projector，以及带默认采样设置的 GGUF 元数据。它不带任何属于引擎策略的东西：没有 flag（那些来自 `--config` 或命令行），也没有专家 profile（那是引擎自己的）。

- **布局：** 一个 64 KiB 的头部（magic `BASALTMF`、版本 3、至多 511 个带偏移、大小与 SHA-256 的命名 section），其后是按 2 MiB 对齐的各 section；放不进一个文件的 pack 以[部件](#分部件的-pack)送来。权威描述：[model_format.hpp](../../include/basalt/core/model_format.hpp)。
- **版本：** 现在写出的每个 pack 都是版本 3，一个文件或以部件存放；引擎也读版本 2 的 pack（一个文件）。版本 1 的文件可用
  [tools/migrations/basalt_v1_to_v2.py](../../tools/migrations/README.md) 转换，无需重新下载。改了什么：
  [文件格式变更日志](basalt-file-changelog.md)。

## 分部件的 pack

Hugging Face 接受至多 500 GB 的文件，所以更大的 pack 以部件送来：`NAME-01.basalt`、`NAME-02.basalt`，如此下去。放得进一个文件的 pack 仍是普通的 `NAME.basalt`；引擎把它读作只有一个部件的 pack。

- **运行部件 1。** `--model` 只接受 `--model NAME-01.basalt`；引擎在同一文件夹里把结尾的 `-01` 换成 `-02`、`-03`、……找到其余部件，别的都不找。把别的部件交给 `--model` 会以 `NAME-02.basalt: not part 1` 失败。下载或移动时把部件放在一起、保持这些名字。
- **部件里有什么。** section 从不被切开，所以每个部件装着完整的 section。部件 1 装着头部与索引：每个 section 所在的部件与它在那个部件文件里的偏移，以及之后每个部件的大小与 pack 的 id。其他每个部件都有自己短的头部（它的编号、pack 的 id 与它自己的 section），所以引擎能分清别的 pack 的文件与本 pack 的部件。缺少的部件以 `NAME-02.basalt: missing` 失败，别的 pack 的部件以 `NAME-02.basalt: not this pack` 失败，短了的以 `NAME-02.basalt: truncated` 失败。布局在 [model_format.hpp](../../include/basalt/core/model_format.hpp) 里。
- **转换。** `tools/convert/convert.py --max-part-gb N`（默认 480，以 10^9 字节计）把大于 N 的 pack 在 section 边界处切成部件，按 section 顺序填满每个部件。大于 N 的单个 section 是错误，并点名它。
- **重新切分已有 pack** 而无需重新转换；每个 section 逐字节到达，并按它的哈希校验：

```sh
python3 tools/resplit.py PACK-01.basalt --out DIR --max-part-gb 480     # new files in DIR; a large limit joins the parts
python3 tools/resplit.py PACK.basalt --in-place --max-part-gb 480       # cut one file where it lies, no second copy
```

  `--in-place` 把后面的部件从文件尾部逐块移出，缩短文件前先把每块从磁盘读回；中断后再运行一次即可继续。
- **工具。** `verify_pack.py`、`tools/model_file.py` 与服务器经由部件 1 读取部件 pack 并只计一次，大小是各部件合在一起。往 pack 里添加 section 的工具（`--into`）或把 pack 当作输入的工具（`--sections-from`、`--splice`）读单个文件：先用 `resplit.py` 把部件接起来。

## 从 GGUF 构建 pack

```sh
python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \
    [--mtp-source DIR [--mtp-dense FILE]] [--draft-vocab FILE] [--compat-bf16] [--name NAME]
```

`--help` 说明每个输入。`--compat-bf16` 用于转换以其他类型存储 BF16 投影的 GGUF。这样构建、又没有官方调校 drafter 的 pack 会比官方文件慢。

若某专家层无法按原样被引擎运行——CPU 路径要求每层单一激活格式，GPU 专家核要求每层单一 gate/up 类型，Q6_K
快速核只把该类型与 Q6_K 或 Q8_0 的 down 配对，而逐张量量化可能在一层内混用所有这些——转换器会把各角色提升到
引擎可运行的类型：激活格式族提升到 Q8_0，GPU 核的单一类型提升到 Q6_K 或 Q8_0，down 在配对需要时随 gate/up
一起提升。提升先反量化，再按 ggml 的参考舍入重新量化，记录在 `meta.conversions.experts`。无法提升的混合
（NVFP4、Q2_0、MXFP）会被拒绝；浮点专家保持原样存储。

从分片下载中截出的单个文件会保留那次下载的 `split.count` 与 `split.tensors.count`，它们描述的是来源模型而非这个文件。当它声明的每个 tensor 都落在文件之内时，它按完整模型打开；否则以被截断为由拒绝；分片模型的各个分片仍会按这些键校验。

## Packs

- `dense`：F32 与 BF16 tensor。`gguf`：量化的非专家 tensor。`experts`：每层的路由专家。
- `engram`：仅 Engram 表（144 字节的 IQ4_NL 行），按 2 MiB 对齐。
- `vision/mmproj`：只在用 `--mmproj` 构建时才有；引擎与 `basalt-vision --model FILE.basalt` 都就地读取它。

## DeepSeek pack

Sections、DSpark drafter 与它的附加方式：[DeepSeek packs](model-file/deepseek.md#deepseek-pack)。

## DeepSeek native pack

从 DeepSeek 的发布构建：[DeepSeek packs](model-file/deepseek.md#deepseek-native-pack)。

## Flash-Next NVFP4 pack

官方文件是 NVIDIA 的 checkpoint（[nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)，修订 `fc694b54`），稠密投影为 Q6_K。转换器直接读取 safetensors：专家逐位搬移，稠密 tensor 从 BF16 量化一次。

```sh
hf download nvidia/Qwen3.8-Flash-Next-NVFP4 --revision fc694b54 --local-dir nvidia

# 6-bit dense (the official file)
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia \
    --out Qwen3.8-FN-NVIDIA-NVFP4.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"

# 8-bit dense variant
python3 tools/convert/convert.py --sections-from Qwen3.8-FN-UD-Q4_K_XL.basalt --checkpoint nvidia --dense-q8-0 \
    --out Qwen3.8-FN-NVIDIA-NVFP4-Q8.basalt --name "Qwen3.8-Flash-Next NVIDIA-NVFP4"
```

`--mtp-dense FILE`（官方 NVFP4、UD-IQ1_M、UD-IQ2_XS 或 UD-IQ3_XXS pack 的 `mtp/dense` 字节）会换入一个调校过的 drafter 层；转换器把它记录在 `meta.mtp.dense` 中。输出约 122 GiB（8-bit 变体为 123 GiB）。基础词表必须是 NVIDIA 的。

## Qwen4-35B-A3B pack

Sections、调校过的专家与 int8 稠密副本：[Qwen4-35B-A3B pack](model-file/qwen4-35b-a3b.md)。发布的 pack：[Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)；运行方式：[指南](models/qwen4-35b-a3b.md)。从 ISTA-DASLab 的 IQ3_S
GGUF 构建（含 drafter）：[从 GGUF 构建 IQ3_S](model-file/qwen4-35b-a3b.md#从-gguf-构建-iq3_s)。
