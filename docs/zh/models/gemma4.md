# Gemma 4

[English](../../models/gemma4.md)

谷歌的 Gemma 4（Apache-2.0）指令模型：26B A4B（路由专家）、31B 与 12B（稠密）。一个 adapter 运行每个尺寸；
每个都用与任何模型相同的命令运行：`basalt serve PACK`。它支持什么：[模型](index.md)。

## Pack

由谷歌的 BF16 检查点、以及起草用的它的 assistant drafter，经
`tools/convert/convert.py --checkpoint DIR [--drafter DIR] [--experts-mxfp8 LAYERS] [--mlp-nvfp4]` 构建
（[模型文件](../model-file/gemma4.md)）：

| 模型 | 检查点、drafter | 层数（窗口、完整） | 宽度、MLP | Pack |
| --- | --- | --- | --- | --- |
| 26B A4B | `google/gemma-4-26B-A4B-it`、`-assistant` | 30（25、5） | 2,816、2,112 + 128 个 704 的专家，top 8 | 带视觉 17.2 GiB（不带 16.0） |
| 31B | `google/gemma-4-31B-it`、`-assistant` | 60（50、10） | 5,376、21,504 | 带 `--mlp-nvfp4` 24.3 GiB，含视觉 |
| 12B | `google/gemma-4-12B-it`、`-assistant` | 48（40、8） | 3,840、15,360 | 13.4 GiB，仅文本 |

- 路由专家：NVFP4 从 BF16 一次性舍入，router 的每专家缩放折进每个专家的 down 缩放。`--experts-mxfp8` 点名的
  层改放 MXFP8（E4M3，每 32 个值一个 2 的幂缩放，每专家缩放折进 down 权重）：约为 NVFP4 层字节数的两倍，
  更接近 BF16 模型。
- 注意力与 MLP 投影：FP8 E4M3，每矩阵一个 FP32 缩放；MLP 的内部宽度补零到 128 的倍数。带 `--mlp-nvfp4` 时
  MLP 的三个投影是 NVFP4 平面（与专家一起一次性舍入）：FP8 的 31B（29 GiB 投影）在它的缓存之外装不进
  32 GB 卡。
- 输出头（绑定的嵌入）：FP8 E4M3 行，每行一个 FP32 缩放。token 嵌入 BF16，留在 RAM。
- Router F32，输入缩放已折入；norm 与层标量 F32。
- assistant drafter 的投影与 head 以同样方式 FP8。
- 视觉塔及其到文本模型宽度的投影：按存储的 BF16 与 F32（`vision/mmproj`，1.1 GiB）。12B（Gemma 4 Unified）
  没有塔，而是直接进文本模型的 patch 嵌入器，还有一个音频投影：都不转换，所以它的 pack 只读文本。

## 架构

`gemma4` 架构（代码在 `src/models/gemma4`）：

- **层：** 滑动窗口层（窗口 1,024，每个旋转对都转）与完整注意力层交错（部分“比例”旋转：前四分之一的对转，
  其余直通）。query 与 key 每头带权重做 RMS 归一化，value 不带；注意力不缩放。
- **缓存：** 滑动窗口层保留它窗口的环与一个提示词 chunk 的行（chunk 把它的 key 直接写进它们的 cell；检查点在
  会话还没读过它之后的 chunk 时持有），从不保留整个上下文。完整层每个位置保留一个 cell。key 即 value 的完整层
  （`attention_k_eq_v`）每个位置只存一次，即归一化后的投影：V 是那个 cell，K 在注意力读取时由它乘以 key norm
  的权重旋转而来。`--kv fp8` 把两者存为单位缩放的 E4M3。
- **前馈：** 每层一个稠密 GELU MLP；有专家的层上它与路由专家并排运行（softmax router，top-k 重新归一化），
  每部分后归一化，然后求和归一化进残差并乘以该层的标量。
- **Head：** 最终 norm、绑定的嵌入、logit softcap。
- **Drafter：** 谷歌的 assistant 模型：anchor 的嵌入加在模型最后的归一化状态旁边，投影到它的宽度，穿过它的各层
  ——这些层的 query 在 anchor 的位置读取模型最后一个滑动层与最后一个完整层的缓存；它的 head 挑选草稿，它的状态
  进入下一步。`--spec` 给窗口封顶（默认：drafter 自己的草稿数加 anchor）。
- **视觉：** 27 层 ViT，作用于 16 x 16 patch（列与行位置表，注意力与门控 MLP 周围的 RMS norm，query 与 key
  每头带 2D 旋转位置做 RMS 归一化）；每 3 x 3 patch 的一个 cell 池化为一行，标准化并投影到文本模型的宽度。
  一张图的行代替它的 `<|image|>` token，按一个提示词 chunk 读取：窗口层让它们互相双向注意，完整层保持它们的
  因果性。

## 提示词与 decode

- **提示词：** 长于一个 decode 窗口的读取以最多 2,048 行的 chunk 运行：投影与 MLP 作为 FP8 tensor core 上的
  W8A8 乘积（激活按行舍入；NVFP4 MLP 为 FP4 tensor core 上的 W4A4），chunk 上的 router 用 fp32，专家在 FP4
  tensor core 上（每个激活两个 FP4 项，约 8 bit），MXFP8 层的在 MXFP8 块缩放 tensor core 上（激活每 32 个值
  舍入到 E4M3），GELU 在两个乘积之间，注意力为 fp16 tensor core 上的 flash 风格。完整层的 key 在一个 chunk
  进入注意力就地读取的 fp16 缓冲时，从它的 value 旋转一次。
- **Decode：** 投影与 head 在每个至多 16 行的窗口每窗一次读取它们的 FP8（或 MLP 的 NVFP4）权重；专家按专家
  分组运行；注意力把每行的 key 按它自己的位置分块，每块在 fp16 tensor core 上（query 作为两个 fp16 项，于是
  分数保持它的 fp32 精度），随后合并，所以一行的结果不依赖它旁边的行（批窗口与起草给出纯解码的 token）。
  精度：[Gemma 4](../precision/gemma4.md)。

## 内存

投影与 head 在主卡上；嵌入留在 RAM。26B A4B 的路由专家由共享专家层放置：卡在缓存之外持有的每个都是那里的
home（32 GB 卡上全部都在），其余的——按随附 profile（`data/profiles/gemma4-30x128.prof`）路由最少的在前——
是页锁定 RAM 里的 home。

- **Decode：** 卡从一张槽位表计算它的专家；行路由到 RAM 专家的层经映射内存把这些行交给主机，CPU 池计算它们的
  同时卡计算它自己的，卡在层结束前取回它们的行。会话持续路由到的 RAM 专家以 home 旁边余地里副本的形式回到
  卡上。每个专家都在卡上时，窗口完全没有任何交接。
- **提示词：** 一个 chunk 读取卡上的每个专家：每层的 RAM 专家被复制到卡上的暂存（两层的缓冲，一个在另一个被
  读取时填充），home 旁副本让出的空间供提示词使用。

滑动层的环是固定大小；完整层的 cell 随 `--max-context` 增长，直到模型的 262,144。单卡服务时，每个 pack 从
KV pool 为它槽位的缓存提供后端（[连续批处理](../architecture/continuous.md)）：池为一个完整上下文的会话保留
空间，26B A4B 的专家层取剩下的，且每个专家都在卡上时它的批窗口持有 64 行（部分专家在 RAM 时为 16 行，它们的
提示词 chunk 在窗口之间读取）。至多 64 个槽位无需设置同时运行（`--max-running` 封顶）。带 `--no-kv-pool` 时
`--max-running N` 个槽位（26B A4B 至多 16 个）各取自己的缓存。权重之外装得下的（一个槽位、drafter 已加载、
26B A4B 与 31B 开视觉，按引擎启动时的规划）：

| 模型 | 卡 | 卡上权重 | fp16 缓存 | `--kv fp8` |
| --- | --- | --- | --- | --- |
| 26B A4B | 32 GB | 14.6 GiB，全部专家 | 262,144（余 11.9 GiB 空闲） | 262,144（余 12.9 GiB 空闲） |
| 26B A4B | 16 GB | 2.6 GiB 与装得下的专家 | 262,144，每层 128 个专家中 71 个在卡上（8,192 时 104 个） | 262,144，128 中 83 个（8,192 时 108 个） |
| 31B | 32 GB | 20.6 GiB | 约 123,600 | 约 238,200 |
| 12B | 32 GB | 11.5 GiB | 262,144（余 15.2 GiB 空闲） | 262,144（余 16.4 GiB 空闲） |
| 12B | 16 GB | 11.5 GiB | 约 73,700 | 约 192,500 |

31B 的权重装不进 16 GB 卡。

`--vision dynamic` 的图像编码器在缓存之外不占卡上内存：它 kernel 的几 MiB 从卡的富余里出，视觉开或关给出
相同的上下文。

## 聊天

方言（`serve/models/gemma4.py`）渲染检查点的模板：思考默认开启（系统轮中的 `<|think|>`，回复的
`<|channel>thought ... <channel|>`），推理力度 `none` 时关闭。工具调用为
`<|tool_call>call:NAME{key:value,...}<tool_call|>`，字符串值在 `<|"|>` 标记之间；解析器把它们变成 JSON 参数。

## 图像

`--vision dynamic`（[视觉](../running.md#视觉--vision)）。图片被缩放（保持宽高比，bicubic）到 280 个 cell 内
整 48 x 48 cell 的最大尺寸，放大或缩小，如检查点的处理器所做；每个 cell 一个 token，所以一张图至多 280 个
token。透明像素叠在白色上。编码器的权重暂存在页锁定 RAM（1.1 GiB），静息时不占卡上内存：塔的 27 层经一段区域
（0.35 GiB）的两个槽位流式通过，请求的图片从提示词路径的缓冲借用它（图片读取期间它闲置：它在持有图片的 chunk
之前被读取），图片读完后缓冲回来。RTX 5090 上带一张新图的请求在 70 到 120 ms 内给出首 token（区域的复制、
编码器与提示词）。

## 速度

RTX 5090 400 W，`--kv fp8`，起草开启，单槽位，26B A4B 与 31B 开视觉，三个聊天请求两次运行中的第二次（思考
关闭：temperature 0.6 的解释、0 的 JSON 列表与 0.6 的随笔）与一个 16K token 提示词：

| 模型 | 上下文 | 解释 | JSON | 随笔 | 提示词读取，16K |
| --- | --- | ---: | ---: | ---: | ---: |
| 26B A4B | 262,144 | 438 tok/s | 705 | 380 | 21,882 tok/s |
| 31B | 229,376 | 165 tok/s | 263 | 125 | 5,526 tok/s |
| 12B | 262,144 | 259 tok/s | 485 | 223 | 10,922 tok/s |

单张 RTX 5060 Ti 180 W 配 Ryzen 9 9950X（`basalt-bench`，fp16 缓存，按 fixture 定大小的上下文）：每层 128 个
专家中 24 个在 RAM 的 26B A4B 以 144、218 与 128 tok/s decode 三个 fixture，以 6,061 tok/s 读取 16K 提示词；
12B 为 76、143 与 62 tok/s 与 3,376 tok/s。

## 质量

`basalt-bench --model PACK --quality REF.safetensors` 对照模型的 BF16 参考运行
[质量套件](../precision/quality-suite.md)；结果：[精度](../precision/gemma4.md#对照参考)。