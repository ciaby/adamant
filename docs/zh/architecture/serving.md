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

`ModelSession::prefill_yieldable()` 让一个 adapter 选择加入协作式提示词读取。`PrefillRequest::yield` 在另一个 chunk 排队之前
请求返回。adapter 只在所有排队的工作、运行状态和草稿上下文都已落地、共享的提示词工作区都已交还之后，才填它已提交的 token 数。
取消的 `stop` 回调不提供这个保证。恢复的部分保持它原来的 chunk 划分。

启用提示词缓存时，session 驱动把一个单独的读取停放在它自己的槽位里。一个投影后的图像块在 yield 之前运行到完成，包括在它边界处
结束的一个 checkpoint。停放的前缀携带已提交行的图像键，chunk 划分只在所有图像键和 token ID 都匹配时才复用。
`INFO prefill_yield_media=1` 允许 Python 调度器为带嵌入的提示词请求一次 yield。恢复的图像接纳在第一轮去了图像编码器时可以再次
yield。在停放的读取继续之前，新接纳的、只有零个或一个输出 token 的槽位获得至多十六个 token 的一轮，这样成帧 token 也能穿过
服务器的流解析器。一个停放的划分属于那个确切的提示词；改变的后缀可以复用它有效的前缀，但不继承这个划分。额外的一轮至多运行
六十四个批处理轮，应用活跃槽位的前置停止，并给待定的控制命令它们的位置。当槽位等待 KV 空间时它是尽力而为。只有单 GPU 的
Inkling 读取选择加入；其他 adapter 保持它们现有的提示词调度。