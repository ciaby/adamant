# 给模型加上批处理

[English](../../../architecture/batching/adding.md)

一个模型坐到[批处理解码](index.md)驱动上要走的步骤。

1. 拆分 session 的分配：每槽位状态在 session 里，前向暂存在一个 session 共享的对象里。
2. 让每个有状态的 kernel 在每个段的状态旁接收一个 `kernels::WindowSegs`：对该段缓存的 attention、在该段第一行停下的卷积、
   从该段自己状态出发的递推。每个都用 kernel 一致性测试证明：一次调用里的多个会话与该会话单独运行逐位相等。
3. 从 `model::BatchSession` 派生 session 并写它的钩子：`batch_rows`（最宽的行不变窗口）、`batch_name`、`batch_context`、
   `batch_shared`、`batch_stream`、`batch_reserve`（位置的余量）、`batch_stage`（行的 token 与位置到卡上，启动边界进 graph
   key）、`batch_forward`（段上的层与 head；窗口失败时带错误返回 false）、`batch_take`（一个段的 logits 行进它的 session、
   它的历史）和 `batch_draw`（它的抽取，排队）。前向只是启动的模型由驱动捕获，每组合一个 graph。主机在启动之间引导前向的
   模型（Hy4 把它的专家放在每层 graph 之间）从 `batch_captured` 返回 false：驱动每个窗口直接运行它的前向，模型重放它自己的、
   用于那些区间的 graph。批处理路径尚未覆盖其状态的 session 从 `batch_ready` 返回 false，批的窗口逐个运行。`batch_end`
   （可选）在每次退出时于 `batch_stage` 之后运行一次，带每次抽取后 stream 同步的状态（更早的退出没有）；false 扣住窗口的结果。
4. 运行检查：`basalt --model FILE --max-running 4 --tokens-file PROMPT --diag-batch-check`（每个组合的每一行与它从全新开始
   的单独运行逐位，并有重复同场轮的对照轮），然后 `tools/batch_identity.py ENGINE --model FILE --slots 1,2,4,8`（每个槽位的 token，单独与一起，
   等于单槽位引擎的）。
