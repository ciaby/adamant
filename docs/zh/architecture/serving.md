# 持久服务

[English](../../architecture/serving.md)

`Runtime`（`state.hpp`）持有每个模型共享的东西：输入、会话链、槽位。`Request`（`request.hpp`）按顺序运行一个请求的各个阶段。
模型通过它们的虚调用作答，这些虚调用按请求、按命令或按批处理窗口运行；`Request::decode_loop`（`decode_loop.hpp`）每个模型只
实例化一次，所以一个窗口不付间接调用的代价。`Flow::next` 回到命令分派；`Flow::error` 结束服务；`Flow::quit` 运行关停。

| 关注点 | 实现 |
| --- | --- |
| 生命周期与关停 | `runtime.cpp` |
| 命令分派与调度 | `commands.cpp` |
| 输入成帧、分词与看门狗 | `protocol.cpp` |
| 请求顺序 | `request.cpp` |
| 请求键、token id 与语法 | `request_parse.cpp` |
| 提示词上限 | `request_image.cpp` |
| 哪个来源持有提示词的开头，以及模型自己对同样字节的分片 | `request_restore.cpp`、`prefix_anchor.hpp` |
| 按句柄持有的提示词，以及每个槽位持有它们的哪部分 | `prompt_handles.cpp` |
| 采样设置、轮与根部分 | `request_prefill.cpp` |
| 窗口的顺序 | `decode_loop.hpp`、`reply_rows.hpp` |
| 批处理槽位的轮：窗口、共享行、组、接受、草稿 | `batch_round.cpp`、`batch_plan.hpp` |
| 完成、槽位接纳与报告 | `request_finish.cpp` |
| 只提供 session 的模型 | `session_engine.cpp` |
| 服务器发出 `STATS`（XSLOT、XMAP、INFO cards=）后控制台的数字 | `console_stats.hpp`、`commands.cpp` |

有自己的服务的模型在自己的文件夹里从这两个类派生；见 `src/models/qwen4exp/serve/`。

协议文本与错误路径是与 Python 服务器和 benchmark 客户端共享的契约。结构性改动保留这些契约，并对照一个固定专家放置的冻结引擎
检查，包括批处理槽位、取消和会话恢复。

带多个媒体块的提示词也在最后一个块之前立即做 checkpoint，与它之后已有的 checkpoint 并存。改变那个块可以从更早的边界恢复；
只改变其后的问题可以从更晚的边界恢复。图像键同时包含内容与 token 位置。checkpoint 使用模型普通的运行状态保存/恢复，
而它之下的位置 KV cell 保持不变。
批处理槽位可以在轮转中保留这一个额外的媒体边界。它共享现有的 checkpoint 池与数量上限；两者都不增长。池的压力可以把它
逐出，恢复随后使用一个更短的有效前缀。纯文本的槽位保留不变。图像块绝不因任何边界而被切断。

`ModelSession::prefill_yieldable()` 让一个 adapter 选择加入协作式提示词读取。`PrefillRequest::yield` 在另一个 chunk 排队之前
请求返回。adapter 只在所有排队的工作、运行状态和草稿上下文都已落地、共享的提示词工作区都已交还之后，才填它已提交的 token 数。
取消的 `stop` 回调不提供这个保证。恢复的部分保持它原来的 chunk 划分。

启用提示词缓存时，session 驱动把一个单独的读取停放在它自己的槽位里。一个投影后的图像块在 yield 之前运行到完成，包括在它边界处
结束的一个 checkpoint。停放的前缀携带已提交行的图像键，chunk 划分只在所有图像键和 token ID 都匹配时才复用。
批处理槽位保留最后一个媒体块末尾的 checkpoint，与根和最近轮次末端并列，这样改变的文字后缀可以复用投影后的行。
这个锚点共享普通的 checkpoint 池，可能在压力下被逐出。纯文本请求保持它们现有的 checkpoint 策略。
`INFO prefill_yield_media=1` 允许 Python 调度器为带嵌入的提示词请求一次 yield。恢复的图像接纳在第一轮去了图像编码器时可以再次
yield。在停放的读取继续之前，新接纳的、只有零个或一个输出 token 的槽位获得至多十六个 token 的一轮，这样成帧 token 也能穿过
服务器的流解析器。一个停放的划分属于那个确切的提示词；改变的后缀可以复用它有效的前缀，但不继承这个划分。额外的一轮至多运行
六十四个批处理轮，应用活跃槽位的前置停止，并给待定的控制命令它们的位置。当槽位等待 KV 空间时它是尽力而为。只有单 GPU 的
Inkling 读取选择加入；其他 adapter 保持它们现有的提示词调度。

## 恢复的会话缓冲

Qwen4 传出的会话 capture 可以保留被物理恢复到同一会话里的宿主 K/V 缓冲。capture 复用第一个被改写的 token 之前的完整页
与索引行，并复制移动的尾部与草稿。保留的缓冲计入会话 RAM 预算，capture 的接纳包含它们的分配峰值。保留的 capture 在
扩展一个已加载的尾部时，每个缓冲至多预留 256 KiB 的备用载荷。其他 capture 路径保存全新的缓冲。磁盘快照保持同样的
格式。成功恢复之后，加载的图像变得可复用，以恢复的 token 范围作为它初始的未改动前缀。

### 图像嵌入句柄

服务器的可选诊断 `--media-cache` 与 `--vision dynamic` 一起复用不可变的图像嵌入。`INFO media_cache=1` 通告 `ENCM`，
它写出与 `ENC` 相同的已验证 SVE 输出，并在每个回复上加上不透明的 `media=<handle>`。`GENI` 也接受 `SVM1` 文件：
第一行是 `SVM1`，随后按提示词顺序每个图像一个句柄。引擎在 LRU 中至多保留 256 MiB。活跃请求共享这些行的所有权，
独立于该预算。

缺失的句柄在提示词求值之前返回 `ERR media cache miss`。服务器从编码器发布时已验证的不可变字节重试一次，然后丢弃
受影响的句柄，让后续请求直接使用那些字节。接上另一个引擎也会丢弃句柄。已验证的 Python 字节共享现有的图像缓存预算
与逐出生命周期。没有该能力的引擎、sidecar 视觉与视频保留 SVE 协议。图像/视频混合请求对每条记录都用 SVE。现有的
KV checkpoint 策略适用。