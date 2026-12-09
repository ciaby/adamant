# 采样与思考

[English](../../configuration/sampling.md)

请求自己的采样字段优先。请求没有给出的字段取同名服务器选项，然后取模型文件的 `sampling` 默认值，最后取引擎的。
贪婪请求（`temperature` 为 0）不从这些默认值接受任何惩罚，只用它自己的。`/props` 报告当前生效的值。超出范围的
取值会得到 400，并指出是哪个字段。

| 字段 | 类型、取值 | 作用 |
| --- | --- | --- |
| `temperature` | 数字 >= 0 | `0` 是贪婪。贪婪请求在其他任何设置下都保持精确。 |
| `top_p` | (0, 1] | 保留累积概率达到该值的最小集合。`1` 关闭。 |
| `top_k` | 整数 >= 0 | 保留最可能的 K 个 token。`0` 或 `-1` 关闭。 |
| `min_p` | [0, 1] | 丢掉概率低于最高 token 概率乘以 `min_p` 的 token。 |
| `repetition_penalty` | > 0 | 对窗口内 token 的乘性惩罚。`1` 关闭。 |
| `presence_penalty`、`frequency_penalty` | 数字 | 定额惩罚与按次数计数的惩罚。`0` 关闭。 |
| `penalty_last_n` | 0..4096 | 惩罚的窗口（默认 64）。 |
| `seed` | 整数 | 在 Qwen3.8-27B 上固定抽样，得到可复现的采样回复；在 Flash-Next 上，同一段会话历史里相同的带 seed 请求逐次重复（相同的请求以相同的顺序、一次一个；见[自适应层](adaptive.md)）。不带 seed 时，`top_k` 在 1 到 64 之间、且模型带块 drafter（Qwen3.8-27B）的请求按投机采样抽出并保留 draft（[精度](../../precision/qwen38-27b.md#sampling-with-drafts)）：分布相同、保留的 draft 更多，但文本于是取决于 draft 策略选中的窗口。 |
| `relaxed_drafting` | [0, 1] 或 `false` | 该请求的宽松 drafting 阈值。`false` 或 `0` 强制精确采样。 |
| `tfs` | [0, 1] | 无尾采样（koboldcpp 的 `sample_tail_free`）：在其归一化二阶导数质量越过 `tfs` 处截断列表。`0` 或 `1` 关闭。需要 `top_k` 1..64。 |
| `typical` | [0, 1] | 局部典型采样：保留移位得分之和达到 `typical` 质量的最小 token 集合。`0` 或 `1` 关闭。需要 `top_k` 1..64。 |
| `top_a` | [0, 1] | 保留 p >= `top_a` * p_max² 的 token。`0` 关闭。需要 `top_k` 1..64。 |
| `xtc_probability`、`xtc_threshold` | [0, 1]、[0, 0.5] | XTC（llama.cpp 的）：以 `xtc_probability` 的概率丢掉大于等于 `xtc_threshold` 的顶部 token、保留尾部——出自它自己的随机流的防重复截断，所以开关它不改变选择。需要 `top_k` 1..64。 |
| `dynatemp_min`、`dynatemp_max`、`dynatemp_exponent` | 数字 >= 0 | koboldcpp 的动态温度：温度变为 `min + (max - min) * (存留列表的归一化熵)^exponent`。min = max（默认）时关闭。需要 `top_k` 1..64。 |
| `smoothing_factor`、`smoothing_curve` | >= 0、数字 | koboldcpp 的平滑：除法后的 logits 变形为 `-(k*sf*(l-h)²) + (s*sf*(l-h)³) + h`，h 为它们的最大值，k = (3-curve)/2，s = (curve-1)/2。`smoothing_factor` 为 0 关闭（默认）；curve 1 是线性-三次默认形状。需要 `top_k` 1..64。 |
| `mirostat` | 0 | 不支持：mirostat 的状态跨越整个回复，投机解码窗口无法跟随。带 `mirostat` > 0 的请求得到 400。 |
| `samplers_order` | 列表 | 只接受默认的 `rep_pen, top_k, top_a, tfs, typical, top_p, temp`（引擎的链是固定的）；其他值得到 400。 |

同时会读取：`max_tokens` / `max_completion_tokens`（`0` 或 `-1` 表示用到上下文剩余部分）、`stop`、`logit_bias`、
`reasoning_effort`、`enable_thinking`、`reasoning_budget_tokens`（`0` 表示不限思考预算）。Anthropic 的
`thinking.budget_tokens` 是同一个预算。

llama.cpp 客户端同样可用：`POST /tokenize`（`content`、`parse_special`）与 `/detokenize`（`tokens`）使用模型的
分词器；`/props` 为模型报告 `chat_template_caps`（工具调用、并行调用、思考力度、system 角色、保留思考）；
`chat_template_kwargs.preserve_reasoning` 把前面轮次的思考保留在提示词里；`reasoning_budget` 在 chat 端点上读取：
`0` 关闭思考，`-1` 在最高力度下不设上限，N > 0 是它所指明力度下 N 个 token 的预算（low 至多 2048，medium 至多
8192，其余为 high；DeepSeek 把 medium 渲染为 high、75 of 100；Hy4-flash 把 low 和 medium 都渲染为 high）。
字段不一致时，任一处的关闭优先，然后是 `chat_template_kwargs.reasoning_effort`，再是 `reasoning_effort`，
再是 `reasoning_budget` 隐含的力度，最后才是条目的 `reasoning-effort`（未设置：模板的默认值）。token 上限方面，
`reasoning_budget_tokens` 优先于 `thinking_budget_tokens`，然后是 `reasoning_budget`，再是 `thinking.budget_tokens`。

## 提示词进度

带 `return_progress: true`（llama.cpp 的字段）的流式 Chat Completions 请求，在读取提示词期间发出的 chunk 上得到
`prompt_progress`：`{total, cache, processed, time_ms}`。`total` 是提示词的 token 数，`cache` 是取自会话缓存的
数量，`processed` 是迄今已读的数量（含缓存），`time_ms` 是读取花掉的毫秒数。总进度为 `processed / total`，
计时进度为 `(processed - cache) / (total - cache)`。与 llama.cpp 一样，这样的 chunk 的 delta 为
`{"role": "assistant", "content": null}`；最后一个的 `processed` 等于 `total`。没有该字段、或它为 `false` 时，
流不变；不是布尔值的取值会得到 400。

## Logprobs

请求可以要求每个生成 token 的对数概率，以及它所在位置上最可能的 token。引擎在 GPU 上从该行的完整 head logits
计算它们：token 在模型自身分布下的概率的自然对数，在温度、惩罚、`logit_bias`、top-k/top-p 与任何语法掩码之前。
带与不带它们，回复的 token 相同，解码速度保持在几个百分点以内。

- **Chat Completions：** `logprobs: true` 与 `top_logprobs`（0 到 20）。`choices[0].logprobs.content` 对每个回答
  token 有一个条目 `{token, logprob, bytes, top_logprobs: [{token, logprob, bytes}]}`，最可能的在前。流式：每个
  chunk 携带它那些 token 的条目。
- **思考与工具调用：** Basalt 增加 `logprobs.reasoning_content`（思考的 token）与 `logprobs.tool_calls`
  （`[{index, content}]`，每个调用的 token 按模型写出的样子、含标记）：调用中最不可能的那个 token 就是模型
  猜测的地方。
- **Responses：** `include: ["message.output_text.logprobs"]` 带 `top_logprobs` 填充 `output_text.logprobs` 与每个
  `response.output_text.delta`；Basalt 为 reasoning 与 call 条目（以及 `response.reasoning_text.delta` 和
  `response.function_call_arguments.delta`）增加 `logprobs`。
- **Anthropic Messages**（Basalt 的扩展；API 没有这个字段）：同样的 `logprobs` 与 `top_logprobs`。每个
  `content_block_delta` 携带 `logprobs`，即它那些 token 的条目；消息本身、或 `message_delta`，携带上面那个
  `logprobs` 对象。
- **用途：** `response_format` 设为字段是 `enum` 的 schema 时，取值第一个 token 处的 `top_logprobs` 给出每个
  标签的概率（分类器）；在 agent 里，最不可能 token 远低于其替代项的工具调用，就是模型拿不准的那个。
- 服务器自己写的 token（思考预算的收束）没有 logprobs。

## 思考

- **预算：** `answer-room` 为答案保留输出 token：思考被限制在上限减去预留量、再减去服务器在到达上限时写的收束句，
  于是答案保得住整个预留量。上限太小、放不下预留量之外的收束句时，思考以光收束结束。更小的预算（请求的，其次
  条目的 `reasoning-budget-tokens`）仍然优先。预留的空间不保证答案完整。
  - `auto`（默认）：预留量为 `min(max(512, cap // 4), cap // 2)`。8,192 token 的上限为答案留 2,048 个；
    700 token 的上限留 350 个。小于 32 token 的上限原样保留。
  - 整数 `N`：在任何上限下都是固定预留量，比 `auto` 的大或小都行，思考被限制在 `cap - N` 再减去收束句。
    `0` 不预留。`N` 达到或超过上限时思考只剩一个 token。
  - 配置文件里取值是 `"auto"` 或整数，写作 `100` 或 `"100"`；命令行上是 `--answer-room auto` 或
    `--answer-room 100`。负数、`true`、`false` 或任何其他文本在启动时被拒绝。
  例子：`"answer-room": "auto"`、`"answer-room": 2048`（大上限时想得更长）、`"answer-room": 0`（不预留）。
  - 请求显式给出的预算为 0 或更小，在任何模式下都退出。

## 立即作答

客户端可以在回复的思考进行时结束它：`POST /v1/answer_now` 收束思考，回复在同一个响应里继续作答。引擎会完成
进行中的解码窗口，所以可能先来几个思考 token；收束随后跟上，与预算的收束一样，引擎只读这个收束，无论思考
有多长。它在 `/v1/chat/completions`、`/v1/messages` 和 `/v1/responses` 上都可用，流式与否都行，多槽位也行。
没人请求的请求原样运行。

- **指明请求：** 每个 chat 响应都带 `X-Request-Id`，即该响应自己的 id（`chatcmpl-...`、`msg_...`、`resp_...`，
  也是流式 chunk 的 `id`）。发送 `{"request_id": "<id>"}`。随请求发送 `x-client-request-id` 的客户端可以在
  任何回复到达之前改用那个值。或者指明会话：`{"session_id": "<id>"}`，或调用时带上该请求的
  [会话头](../running.md#会话亲和)，它选中该会话最新一个运行中的请求。
- **回复：** `200 {"object": "answer_now", "request_id": "...", "state": "thinking"}`。仍在 `queued` 或正在读
  `prompt` 的请求也接受它，并在它的第一个 token 处收束思考。
- **拒绝：** `409`，带 `error.code` `not_thinking` 与 `error.state` `answering` 或 `finished`，或指明思考已关闭
  的消息；`404` `unknown_request` 或 `unknown_session`；没有请求 id 也没有会话时 `400` `no_target`。

```sh
curl -s localhost:8080/v1/answer_now -H 'Content-Type: application/json' -d '{"request_id": "chatcmpl-..."}'
```

该调用像所有 `/v1` 路由一样接受 API key。其他来源的页面通过 `--cors-origin` 读取 `X-Request-Id`。

### 识别 Basalt

`/props`（llama.cpp 的路由，对其客户端不变）多带一个键 `basalt`：`{"version": "...", "capabilities":
["answer_now", "logprobs", "documents"]}`。在那里发现 `basalt` 的客户端面对的就是 Basalt；
`"answer_now" in basalt.capabilities` 说明上面的端点可用，`"logprobs"` 说明三个 API 都会返回 logprobs，且
带思考与工具调用的 token（[logprobs](#logprobs)），`"documents"` 说明消息可以携带 PDF 与文本文档
（[文档](../../configuration/documents.md)），`"video"`（仅在视频开启时）说明这个模型接受视频部分
（图像输入开启、模型能读视频、找到了 FFmpeg：[视频](../running.md#视频)）。

## 可选的采样器与原始语法

`tfs`、`typical`、`top_a`、`xtc_*`、`dynatemp_*` 和 `smoothing_factor` 在服务器没有以 `--more-samplers on`
启动时都是关闭的：没有它，任何 API 上打开其中某个的请求会得到 400 并指出该标志。不改变任何东西的取值
（`tfs` 1、`top_a` 0、`smoothing_factor` 0、`dynatemp_min` = `dynatemp_max`……）怎样都通过。

带 `--gbnf-grammar on` 时，任何生成 API 上的请求都可以把自己的文本限定到一个语法：`grammar` 是 GBNF
（llama.cpp 的语法），`grammar_schema` 是 JSON schema。它取代请求的 response format 所要求的东西，并且一个
请求不能同时带工具和语法。没有该标志时这样的请求得到 400。chat API 上工具调用与 `response_format` 的语法
来自 `--grammar`。

`POST /v1/completions` 与 KoboldCpp API（`POST /api/v1/generate`、`POST /api/extra/generate/stream`）把提示词
作为纯文本续写：没有 chat 模板、没有思考、没有工具解析，所以那里的语法从第一个生成的 token 起就生效。

## 思考循环

- **单 token 循环：** 当同一个 token 在思考中连续重复 256 次时，服务器收束思考并让模型作答
  （`thinking-loop-tokens`，`0` 关闭）。只监视思考部分。`finish_reason` 保持如实。
- **重复的代码块草稿：** `thinking-max-codeblocks`（默认 `0`，关闭；例如 `6` 到 `8`）在思考完成这么多个
  围栏代码块（` ``` `）时收束思考，止住失控的草稿重写循环。解析器一旦离开思考状态，计数器就重置。

## 模型文件中的默认值

模型 GGUF 元数据里的 `general.sampling.temp`、`top_p`、`top_k`、`min_p`、`penalty_repeat` 和 `penalty_last_n` 是对应字段的
默认值。取值不合法会让启动停止。生效的默认值会打印在模型那一行（`temp=1.0 top_p=0.95 ...`）。