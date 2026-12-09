# Qwen3.8-Flash-Next

[English](../../models/qwen38-flash-next.md)

用与任何模型相同的命令运行：`basalt serve PACK`。它支持什么：[模型](index.md)。舍入与质量：
[精度](../precision/qwen38-flash-next.md)。

## Pack

[Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) 上的 pack，名字都是 `Qwen3.8-FN-` 加后缀：

- `NVFP4-DQ6_K`（默认）与 `NVFP4-DQ8`：NVIDIA 的 NVFP4 专家。`D` 是稠密投影的格式：Q6_K，DQ8 则是 Q8_0。
  DQ8 比 DQ6_K 慢，KLD 更低（[精度](../precision/qwen38-flash-next.md#6-bit-稠密投影)）。
- `UD-IQ1_S`、`UD-IQ1_M`、`UD-IQ2_XS`、`UD-IQ3_XXS`、`UD-IQ4_XS`、`UD-Q4_K_XL`、`UD-Q5_K_XL`、`UD-Q6_K_XL` 和 `Q8_0`：Unsloth 的 GGUF 类型。
- Unsloth 的 `UD-IQ1_S` GGUF 按原样转换（70.4 GB）。其中一层的 gate 行是 IQ2_S、up 行是 IQ2_XXS；每一层都与其他
  UD pack 跑相同的快速 kernel。

EXL3 pack 由 ExLlamaV3 的 EXL3 量化在本地转换，不发布：[模型文件](../model-file/qwen38-flash-next.md#flash-next-exl3-pack)、
[精度](../precision/exl3.md)。

大小以卡上为准。布局以及如何自己构建 pack：[模型文件](../model-file.md)。

## 内存

- **上下文：** `--max-context`，默认 8,192。KV 缓存随它增长。`--kv fp16`（默认）、`int8`（VRAM 减半）、`q4_0`、
  `k8v4` 与实验性的 `k8v5`（每个 cell 928 字节，`int8` 是 1,056、`k8v4` 是 816）用精度换 VRAM
  （[精度](../precision/qwen38-flash-next.md#实测成本)）。
- **专家：** 主卡的缓存持有被路由最多的那部分，其余在系统 RAM，自适应层随会话变化搬动它们
  （[自适应层](../configuration/adaptive.md)）。
- **RAM：** 在 RAM 副本之前，一个会话的 checkpoint 块（`--prompt-cache` 加一个供保存）被分配（页锁定，所以
  checkpoint 以链路速度保存与恢复，且保存与第一个 decode 窗口并行运行）；其余槽位的块在加载之后，从副本留在
  保留量之上的 RAM 来。页锁定提示词缓冲的 RAM 被留出：最大块上的 PLE 行、拆分的交接，以及 peer 提示词层的
  权重、交接与 staging。每个缓冲创建时就占住它留出的 RAM；没有占用的部分在补充之前先还回去。副本之后在驱动
  的页跟踪之外留出 `--ram-reserve-mib`（专家留在 SSD 时打印 `RAM floor X GiB of N GiB free`）。启动的遍次先
  填满主卡；副本随遍次读入而取它的 RAM，读完后即页锁定。
- **卡：** `gpu` 命名卡、`gpu-mode` 决定它们做什么（[GPU](../configuration/gpus.md)）；一张卡是默认，`gpu`
  未设且可见多张卡时启动警告。
  - `peer`（最多四张）：主卡运行每一层；每个 peer 持有主卡没有的专家，在每个 decode 窗口计算它们的行、在
    每个提示词块计算它们的份额，并读取长提示词的一部分层。比主卡快的 peer 还取每个 GDN mixer 与 head 的
    一份。peer 运行的 BF16 KLD 为 0.06174，单卡为 0.06221，top-1 91.84% 对 91.80%
    （[wikitext KLD](../precision/quality.md#wikitext-kld)）。
  - `split`（最多八张）：层按 `gpu-share`（默认为空闲 VRAM）切分，每张卡持有它那些层的稠密权重、缓存与专家；
    两张卡上窗口重叠（[GPU](../configuration/gpus.md#split-模式)）。`--adapt-every` 大于 0 的拆分上，服务器
    每 N 个窗口跑一次自适应轮，每张卡的缓存换入它使用最多的专家。拆分弹性 KV 与它的换动只在 Qwen4-35B-A3B
    上量过。Flash-Next 跑相同的代码，没有量过。
  - `tensor` 被拒绝。
- **弹性 KV：** `--max-context` 超过 32,768 时（且未使用 `--kv-resident` 或 `--vram-elastic`），每个会话在
  启动时为它的前 32,768 个 cell 提供后端。请求需要更多 cell 时从专家缓存借，不需要时还回。层拆分时每张卡
  为它自己那些层的 cell 这样做。拆分弹性 KV 只在 Qwen4-35B-A3B 上量过，Flash-Next 跑相同的代码，没有量过。
  空闲会话的 KV 在 15 秒后移到 RAM。启动行 `elastic KV: ...` 给出具体数字，
  `elastic KV: about N cells fit in the S sessions ...` 给出上限：专家缓存触及提示词块所需的槽位之前，所有
  会话能持有的 cell 数，超过它请求被拒绝。cell 来自保留量之上的空闲 VRAM（有槽位时，还来自窗口图的空间
  之上），再来自专家缓存的尾部。服务器的 `kv` 行以 GiB 与 token 陈述同一个上限
  （[控制台日志](../running.md#控制台日志)），`/v1/status` 以 `context.elastic_kv_ceiling`
  给出它当前的值（没有弹性 KV 时为 null），所以客户端可以先压缩会话。

## 长提示词

- `--prefill auto` 在上限之下以最少的等大块读取长提示词。在 VRAM 装得下每个专家的一张卡上，上限是 16,384 个
  token：更长块的专家缓存借贷经 PCIe 重填的代价多于它省下的。专家从 RAM 流送，或卡跑在 `gpu-mode peer` 或
  层拆分时，它是 65,536（小于 1.5 MiB 的专家为 16,384），因为每个块都再次流送专家。专家缓存能借给一个块的
  量可以降低它。CPU 计算流送的提示词专家的 0.6（`--prefill-cpu-share`）。
- 64 个 token 以内的新增部分走 decode 窗口（`--short-read`）。
- 卡跑 `gpu-mode peer` 时，长提示词作为它们之上的流水线读取（[GPU](../configuration/gpus.md#peer-模式)）。
- 与解码槽位并行的提示词：[运行](../running.md#与解码槽位并行的提示词)。

## Drafting

pack 带 MTP drafter 时开启。`--spec N` 设置窗口（默认 8：最后接受的 token 加最多 7 个 draft）。`--spec 0`
关闭。`--suffix-draft`（默认 3）也用上下文里更早的一处重复填充窗口。输出与纯解码完全一致
（[精度](../precision/qwen38-flash-next.md#起草不改变输出)）。结构化输出 draft 得最好，散文最差。

## 并行槽位

槽位来自弹性 KV：一次运行一个请求，除非 `--max-running N` 要求至多 64 个
（[运行](../running.md#并发请求)），批窗口按 N 个槽位定大小，所以更多槽位留下更小的专家缓存。KV 不是弹性的
启动（`--kv-resident`、`--vram-elastic`、弹性基数已覆盖的上下文）给它的每个 N 槽位完整的上下文。卡装不下
一个会话之外一个完整上下文的槽位的层拆分，运行一个没有槽位的会话。每种 `--kv` 格式都服务它们的槽位：
`fp16`（常驻）、`int8`、`k8v5`（常驻或流送）与常驻 `nvfp4` 在共享窗口里运行槽位的行；`q4_0` 与 `k8v4`
没有共享窗口的注意力 kernel，流送的 `nvfp4` 没有段流解析，所以它们的槽位在单流窗口上轮流（总共比单流速度
低约一成，不是多流的收益）。一个槽位为它的会话持有的 KV cell 背书（它的运行状态，再加上同样多的 cell，
来自专家缓存），空闲会话的 KV 在槽位需要空间时移入 RAM，槽位共享一套单流窗口图。多槽位的轮次只在这样
量出更多 token/秒的轮次上起草（continuous batching 的 `SpecPolicy`）。

## 图像与视频

`--vision dynamic`、一个 GPU 编号或 `cpu`（[视觉](../running.md#视觉--vision)）。图像开启且机器上有 FFmpeg 时
视频可用；帧在 GPU 上用 NVDEC 解码（[视频](../running.md#视频)）。

## 聊天、思考与工具

- **模板与调用：** checkpoint 的模板（`serve/chat_template.jinja` 形状），带
  `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>` 调用，每轮多个也行。
  后面没有 `<function=` 的 `<tool_call>` 是文本，在答案里如此，在思考里也如此。
- **思考里的调用：** 模型可以在它自己的 `</think>` 之前写调用。那里的调用结束思考并且是调用，
  像 Qwen 自己的解析器那样取它：在行的开头、在代码之外。思考里在句子中提到的标签、一行里没有名字跟在
  后面的标签，或代码围栏或行内代码里的标签保持为思考文本，所以读或引用调用标记的一轮保留它的思考。
- **引用里的标记：** 写关于回合结束标记的一轮（“解析器提取 `<|im_end|>`”）在它上面结束答案。答案恰好
  停在模型打开的引用里面的位置时，标记保持为文本，回复继续，所以答案不会在半句话中间被切断。闭合一个
  引用的引号——如包在引号里的答案末尾的那个——不打开任何东西，所以它后面的标记结束回合。
- **重放的思考：** 较早轮次的思考带着它的标签作为文本回到提示词里，所以写在那里的调用绝不会成为标记。

## 有损标志

默认关闭。`--relaxed-drafting`、`--route-prior` 和 `--route-tail-skip` 各自改变输出，并各自在启动时的一条
警告里被点名。它们做什么、代价是什么：[精度](../precision/qwen38-flash-next.md#宽松起草)；两个路由标志在
每个 MoE 模型上工作相同（[质量](../precision/quality.md#有损路由标志)）。

## 限制

- **双卡空闲睡眠**可能让第二张卡的专家丢失直到重启（在 8,192 上下文、不开弹性 KV 时出现过，64K 或 262,144 时没有）。
