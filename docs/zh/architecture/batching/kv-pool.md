# KV 池

[English](../../../architecture/batching/kv-pool.md)

[批处理解码](index.md)各页的口径下，各 session 的按位置 cell 如何被支撑。

每个槽位都达到整个 `--max-context`；没有按槽位的份额。模型可以从每卡一个池支撑它各 session 的按位置 cell（`core::KvPool`）：
每个缓存保留整个上下文的地址范围（`core::ElasticArray`，每步一个分配粒度），并随会话增长映射它，所以地址、kernel 和捕获的
graph 都是一个连续缓存的，一行的位不改变。模型在启动时，从它的权重、session 自己的缓冲（环形缓冲、小状态）、共享暂存与
剩余量都让出之后剩下的量确定池的大小：至少一个 session 占整个上下文，或每个 session 占它的第一个粒度，取两者中更多的，
只有在这之下才让专家溢出。session 钩子是 `ModelSession::kv_back`（池不够时拒绝，什么都不变）、`kv_trim` 和 `kv_pool_line`；
没有池的模型保留默认值，并把每个 session 定为整个上下文。

session 运行时（`session_engine.cpp`）在请求读取前支撑它的提示词和第一个窗口（`admit_room`），并在每一轮前支撑每个活跃槽位
的下一个窗口（`next_batch_window`）。池短时，空闲会话先被停放——最久空闲的先停——进入 RAM 层（`ConversationCache::put_slot`）
或只放磁盘，否则被丢弃；然后一次批接纳应答 `BWAIT <slot>`，服务器在下一个 `BDONE` 后再问，一个槽位等待时没有接纳运行，
无法增长的槽位缺席（`slot_ready`）。池无法支撑、又没有正在运行的会话能交还空间的一个请求，以 `ERR context_kv_room` 与池
自己的理由（`protocol.hpp`）结束；服务器对它如同对超出上下文的提示词一样作答：一个 400。当每个运行中的槽位都在等待时，
最新的以 finish `room` 结束并保留它的会话，下一轮把它
停放。已缓存的 KV 也给专家让路：在 session 支撑 cell 之前，当 `kv_room_wanted` 说把空间让给缓存的专家（专家副本、专家层
的槽位）想要它时，或者增长会把一些送回去时，空闲会话以同样方式停放，`kv_room_take` 把专家放回卡上；一个请求的启动也把超出
它提示词和第一个窗口的 cell 给池。支撑之间什么都不停放：一个 idle 会话留在 VRAM 里，直到一次支撑要它的空间，就像 vLLM 的
缓存块只在新块需要时才让出。

用 `--kv-pool off`（服务器的 `--no-kv-pool`）时，模型把池定为每个 session 整个上下文，每个 session 启动时支撑全部并且从不
裁剪它：专用的、按槽位固定的 KV，与没有池的模型相同的 cell 和位，且 `kv_back` 从不拒绝。它接受 `--max-running` 2 或更多
（引擎在单槽位时拒绝它，其池已随会话增长，并把卡的其余部分借给专家副本）。
