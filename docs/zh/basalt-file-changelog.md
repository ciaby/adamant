# `.basalt` 文件格式变更日志

[English](../basalt-file-changelog.md)

版本号是文件头部 magic 之后的那个 `u32`。引擎读取版本 2 与 3；
[模型文件](model-file.md)页面描述的是当前版本。

## 版本 3

当前版本，为每个 pack 写出，一个文件或以部件存放。它的 section 与版本 2 相同。

- **部件：** 一个 pack 可以以 `NAME-01.basalt`、`NAME-02.basalt`、……的文件送来；头部保留字节持有文件的
  部件编号、后续部件的数量与 pack 的 id，section 条目点名持有它的部件，部件 1 的索引列出后续部件的
  大小。这些字段为零即单文件 pack。版本 2 的 pack 总是单文件；版本 2 之下的部件被拒绝。只读版本 2 的
  引擎把任何版本 3 的 pack 当作更新的格式拒绝。见[分部件的 pack](model-file.md#分部件的-pack)。

## 版本 2

仍被读取（单文件的 pack）。引擎拒绝版本 1 文件，并指明
[tools/migrations/basalt_v1_to_v2.py](../../tools/migrations/README.md)，它能把版本 1 文件写成版本 2 文件，无需下载、无需重新量化。

- **包含：** `meta`、`tokenizer/*`、`dense`、`dense.index`、`experts`、`experts.layout`、`gguf`、`mtp/*`、`hc8`、
  `dspark/gguf`、`vision/*`。
- **新增 `hc8`，现为必需：** decode 读取的 hyper-connection 矩阵的 int8 副本，那些位引擎过去每次启动都要自己计算。
  启动时按原样读取它们，省去读取 BF16 矩阵再量化的步骤（约半秒）。
- **移除 `profile`：** 专家 profile 决定哪些专家初始驻留 VRAM。它是可以独立于权重改进的放置策略，
  因此移到了引擎里（`data/profiles`），更好的 profile 不再需要新文件。
- **`experts.layout` v7，版本号不变：** 某一层的 gate 与 up 行类型不同（Unsloth 的 UD-IQ1_S：其中一层 gate 是 IQ2_S、
  up 是 IQ2_XXS）时，会在 `# experts v7` 头部下把 up 的类型作为第六列给出。转换器只为这样的模型写 v7；其他 pack
  仍是 v5（GGUF）或 v6（NVFP4）。早于 v7 的引擎会拒绝 v7 pack 并要求更新。
- **EXL3 专家类型，版本号不变：** `experts.layout` v5 的类型 `160 + 2K`
  （K = 1 到 8、1.5、2.5、3.5；[模型文件](model-file/qwen38-flash-next.md#flash-next-exl3-pack)）。早于它们的引擎
  以"没有对应 kernel 的专家格式"拒绝这样的 pack。
- **`experts.layout` v8 与 STQ PAIR1 专家类型（`192 + (n - 24) / 2`），版本号不变：** `# experts v8` 逐专家存储
  `(gu_type, d_type, offset, blob_bytes)` 记录，所以混合码率的 pack 在文件与 RAM 层里把每个专家紧凑打包，
  不必向最宽的专家对齐填充。STQ PAIR1 trellis 专家使用类型 id `192..212`（`24..64` 内偶数 `n` 的
  `192 + (n - 24) / 2`，`1.50` 到 `4.00` bpw、步长 `0.125` bpw），布局是与 EXL3 相同的 Hadamard-128 旋转
  16 x 16 tile，码本是无 LUT 的位算术（`tools/convert/stq_pack.py`）。早于 v8 / PAIR1 的引擎拒绝这样的 pack。
- **EXL3 n-gram 行类型，版本号不变：** 类型 `180 + K`（K = 1 到 8，每 160 值行 `2 + 20K` 字节）的
  `per_layer_token_embd.weight`，旁边是 `per_layer_token_embd.head_bias`（F16，160 x 16）
  （[模型文件](model-file/qwen38-flash-next.md#flash-next-exl3-pack)）。早于它们的引擎按类型拒绝该表。
- **Tensor 类型 45，`NVFP4_PLANES`，版本号不变：** 作为 code 平面的 NVFP4 与 128 x 4 tile 的 UE4M3 缩放（TMA
  布局；[模型文件](model-file/qwen38-27b.md)），FP32 缩放是单独的 `<name>.scale`。Qwen3.8-27B pack 的 MLP 与头
  使用它；引擎拒绝该 pack 更旧的 ggml-block 形式。
- **Tensor 类型 44，`F8_E4M3`，版本号不变：** 每个值一个 E4M3 码，矩阵的 FP32 缩放作为单独的
  `<name>.scale` 张量（F32 [1]），如 NVIDIA 的 FP8 检查点存储它们的方式。Qwen3.8-27B pack 的投影使用它。
  早于它的引擎按名字拒绝这样的张量（"dense kernel 读取 ..."）。
- **Engram 行类型，版本号不变：** `engram` section 持有 IQ4_NL、Q5_K、Q6_K、MXFP4 或 MXFP8 的行
  （类型 43：一个 E8M0 缩放，随后每 32 值 32 个 E4M3 码，如 Unsloth 的独立表存储它们的方式），
  几何在 `meta.engram`（`type_id`、`row_values`、`row_bytes`）。早于这个更宽集合的引擎拒绝
  未知的 `type_id`。
- **新增 `dspark/gguf`，可选，版本号不变：** DeepSeek pack 的 DSpark drafter。引擎忽略它不点名的 section，
  所以早于它的引擎以普通方式运行这样的 pack，而没有它的 pack 在任何引擎上都普通运行。
- **新增 `dmtp`，可选，版本号不变：** qwen4exp pack 的 DMTP drafter（hyper-connection 之上的 DFlash2 草稿，
  带 MTP T1 残差），与它的张量表一起整体存放在 `meta.dmtp`
  （[tools/convert/dmtp_attach.py](../../tools/convert/dmtp_attach.py)）。它位于 `dflash2` section 旁边，需要
  pack 的 `mtp/*` section 与点名一个已有发布草稿的模型（Qwen4-35B-A3B）的 `gguf_kv.general.name`；引擎忽略它
  不点名的 section，所以早于它的引擎以普通方式运行这样的 pack，而没有它的 pack 在任何引擎上都普通运行。
- **精简 `meta`：** 不再有 `sampling`（服务器读取 GGUF 元数据的 `general.sampling.*` 键）、不再有 `profile` 或
  `hc8` 记录，也没有转换器版本号——那些是每次替换某个 section 都会变化的溯源信息。

## 版本 1

- **包含：** `meta`（带 `sampling`、`profile` 和 `hc8` 记录以及转换器的 git revision）、
  `tokenizer/*`、`dense`、`dense.index`、`experts`、`experts.layout`、`gguf`、`mtp/*`、`profile`、可选的 `hc8`、
  `vision/*`。
- 第一个单文件格式：引擎、服务器和 vision sidecar 加载的所有内容都在其中。没有 `hc8` 时，
  引擎每次启动都要量化 hyper-connection 矩阵。
