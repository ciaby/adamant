# 配置参考

[English](../../configuration/index.md)

全部设置：服务器选项、引擎标志和采样字段。对速度与精度的影响见[运行](../running.md)和[精度](../precision/index.md)。

- [设置如何给出](#设置如何给出) · [自动设置](#自动设置) · [服务器](#服务器) · [模型与 GPU](#模型与-gpu)
- [上下文与 KV](#上下文与-kv-缓存) · [专家缓存](#专家缓存与内存) · [提示词](#提示词处理) · [drafting](#drafting)
- [槽位](#并行槽位) · [会话缓存](#会话缓存) · [视觉](#视觉) · [控制向量](#控制向量)
- 页面：[模型与路由](models.md)、[采样](sampling.md)、[自适应层](adaptive.md)、[示例](examples.md)、[诊断](diagnostics.md)（诊断与测量标志、`basalt-bench`、`basalt-plan`、环境变量）
- `basalt-probe`：[probe](../probe.md)

## 设置如何给出

```sh
bin/basalt serve --config basalt_config.json [options]
bin/basalt serve MODEL.basalt [--python PY] [options]
```

- **服务器选项**（Python 服务器）：模型、地址、端口、槽位、视觉、日志。命令行上写作 `--name value`。
- **引擎标志**（`bin/basalt --help`）：上下文、KV、专家缓存、prefill、speculation。像任何标志一样给出；服务器按顺序传递，并询问引擎接受哪些。

配置文件是一个 JSON 对象。`models` 列出模型；`engine` 对所有接受它的模型生效；`server` 是共享的：

```json
{ "version": 2, "models": [{ "model": "model.basalt", "kv": "int8" }],
  "engine": { "resident-experts": true }, "server": { "port": 8080 } }
```

- 设置写在配置文件的哪里：`server` 指 `server` 块，`entry` 指一个模型条目或顶层 `engine`，`engine`（引擎标志）同样这两处，
  `model entry` 只指模型条目。
- 下表的 **Flash-Next** 命名 `qwen4exp` 引擎，它也运行 Qwen4-35B-A3B：Flash-Next 的行对两者都适用，除非它命名了一个值。
- 键名是去掉短横线的标志名。开关写 `true`。可重复的选项（`allowed-host`、`cors-origin`、`image-url-host`、`image-dir`）取一个列表。
  `model` 路径相对于配置文件。
- 标注"仅 Flash-Next"的行写在其他模型的条目或命令行上会让启动停止；写在顶层 `engine` 里时对该模型略过，并给出一条启动行
  （[启动时的检查](models.md#启动时的检查)）。
- 优先级：命令行、配置文件、默认值；`--model` 与 `--alias` 不与 `--config` 同用（条目自己命名模型）。块写错或名字未知会让启动停止。
  `api-key` 不能写进文件。
- 默认值是不需要了解机器的最快设置。会改变输出或内存的键（8,192 上下文、fp16 KV）留给你自己设置。

## 自动设置

未给出时，引擎自动选择 `peer-exclusive`、`resident`（`resident-budget-gib`）、`pool-affinity` 和 `pool-workers`。给出的值总是优先。
它会打印一行 `[server] auto`，其中的 `ram-experts` 就是 `resident` 的值（放在 RAM 里的专家，不是整个模型）：

| 设置 | 规则 |
| --- | --- |
| `peer-exclusive` | 仅 Flash-Next。只在有 peer 卡、完整专家集装不进空闲 RAM 而去掉 peer 那份装得下时开启 |
| `resident` | 仅 Flash-Next。安全下限之上的空闲 RAM，上限是 GPU 不持有的专家 |
| `pool-affinity` | `auto` |
| `pool-workers` | 物理核心数减主机线程；混合 CPU 上 P 核减一再加 E 核的一半 |

## 服务器

命令行 `--name`；"位置"列说明哪个配置块接受它。

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `model` | 模型条目 | 路径 | 必填 | `.basalt` 文件：权重、分词器、chat 模板、drafter、vision projector 和默认采样。 |
| `alias` | 模型条目 | 字符串 | 文件中的名字 | API 报告的模型名。 |
| `chat-template` | 服务器 | 路径 | 无 | 用这个 Jinja 文件渲染提示词，代替模型自己的 chat 模板。 |
| `host` | 服务器 | 地址 | `127.0.0.1` | 监听地址。`0.0.0.0` 对外服务；绝不要不带 `api-key` 这样用。 |
| `port` | 服务器 | 整数 | `8080` | TCP 端口。 |
| `api-key` | 命令行 | 字符串 | 无 | 要求 `/v1/*` 带这个 key（`Authorization: Bearer` 或 `x-api-key`）。仅命令行。 |
| `api-key-file` | 命令行 | 路径 | 无 | 从这个文件的第一行读那个 key，使它不出现在进程列表里。不与 `api-key` 同用。仅命令行。 |
| `allowed-host` | 服务器 | 字符串，可重复 | 无 | 也回应这个 `Host` 名；`"*"` 关闭该检查。 |
| `cors-origin` | 服务器 | 字符串，可重复 | 无 | 允许来自这个来源的网页调用 `/v1/*`。 |
| `fit-max-tokens` | 条目 | 开关 | 关闭 | 把 `max_tokens` 压到剩余上下文内，而不是回 400。 |
| `open` | 服务器 | 开关 | 关闭 | 就绪后打开网页。 |
| `lazy` | 服务器 | 开关 | 关闭 | 以未加载状态启动；第一个请求时加载。丢掉 sidecar 编码器。 |
| `idle-unload` | 条目 | 秒 | 关闭 | 空闲这么久后卸载。为其他程序释放 VRAM。 |
| `idle-sleep` | 条目 | 秒 | 关闭 | 空闲这么久后睡眠：VRAM 释放、RAM 保留，几秒内唤醒。仅 Linux。[运行](../running.md#睡眠--idle-sleep) |
| `model-cache-mib` | 服务器 | MiB | 关闭 | 把路由换出去的模型停在 RAM 里，所有停放的模型合计不超过这个 MiB 数（最近最少使用的先移出），换回来是 RAM 拷贝而不是从 SSD 加载。需要多个模型，仅 Linux。[模型](models.md#在-ram-中停放模型) |
| `min-free-vram-mib` | 条目 | 整数 | 关闭 | 只有空闲 VRAM 有这个量才加载未加载的模型；否则 503。 |
| `grammar` | 条目 | 开关（`--no-grammar`） | 开启 | 在引擎内把工具调用和 JSON 格式（`json_object`、`json_schema`）约束到它们的 schema。没有它，其他 JSON 格式以 400 拒绝。 |
| `script-filter` | engine | `off`、`auto`、`ban-cjk` | off | 在 `--serve` 中抑制跨语言脚本泄漏（CJK、韩文、假名、西里尔、泰文、阿拉伯、希伯来、天城文），不触碰未命中的热路径（命中会付出一次掩码重画）：`auto` 对系统/最后一个用户轮次中缺席的脚本施加 `-10` 的 logit 惩罚并自适应解锁；`ban-cjk` 即使对中文/韩文提示词也硬禁（`-inf`）CJK/韩文。可按请求用 `script_filter` 覆盖。 |
| `max-payload-mib` | 服务器 | MiB | `256` | 服务器读取的最大请求体；更大的得到 413。 |
| `debug` | 服务器 | 开关 | 关闭 | 每个请求一行日志，加原始模型文本。 |
| `request-lines` | 服务器 | 开关 | 关闭 | 在 stdout 回显逐请求摘要。 |
| `gbnf-grammar` | 服务器 | `on`、`off` | off | `on`：任何生成 API 上的请求可以用它自己的 `grammar`（GBNF）或 `grammar_schema`（JSON schema）约束它的文本；off：这样的请求得到 400。工具与响应格式的语法无论哪种都是 `grammar` 的。[采样](sampling.md#可选的采样器与原始语法) |
| `more-samplers` | 服务器 | `on`、`off` | off | `on`：请求可以设置 `tfs`、`typical`、`top_a`、`xtc_*`、`dynatemp_*` 和 `smoothing_*`（它们需要 `top_k` 1 到 64）；off：这样的请求得到 400。[采样](sampling.md#可选的采样器与原始语法) |
| `session-headers` | 服务器 | 逗号分隔的 header 名 | 无 | 为请求的会话 id 最先读取的 HTTP header，在内置列表（`x-opencode-session-id`、`x-session-id`、`x-claude-code-session-id` 等）之前；请求体的 `session_id` 最后。该 id 挑选保留会话的槽位。 |
| `force-call-on-reopen` | 服务器 | 开关 | 关闭 | 对以块思考的模型：提供了工具、而它在说任何话或调用工具之前打开第二个思考块时，关闭该块并强制一次调用，如同 `tool_choice` `required`。关闭：由模型决定。 |
| `temperature`、`top-p`、`top-k`、`min-p`、`presence-penalty`、`frequency-penalty`、`repetition-penalty`、`penalty-last-n`、`seed` | 条目 | 数字（`top-k`、`penalty-last-n`、`seed`：整数） | 模型文件的 `sampling`，否则引擎的 | 请求未给出该字段时的默认值。见[采样](sampling.md)。 |
| `tfs`、`typical`、`top-a`、`xtc-threshold`、`xtc-probability`、`dynatemp-min`、`dynatemp-max`、`dynatemp-exponent`、`smoothing-factor`、`smoothing-curve` | 服务器 | 数字 | 模型文件的 `sampling`，否则关闭 | 请求未给出该字段时的默认值；要打开某个采样器需要 `more-samplers` `on`。范围：[采样](sampling.md)。 |
| `reasoning-effort` | 条目 | `none`、`low`、`medium`、`high`、`xhigh` 或 `max` | 未设置（模板的默认） | 请求未命名力度、思考开关或预算时的推理力度。见[采样](sampling.md)。 |
| `reasoning-budget-tokens` | 条目 | 整数 | `0` | 请求未命名时的思考预算。请求自己的值优先。 |
| `thinking-loop-tokens` | 条目 | 整数 | `256` | 同一个 token 连续重复这么多次时结束思考；`0` 关闭。 |
| `thinking-max-codeblocks` | 条目 | 整数 | `0` | 思考完成这么多个围栏代码块（` ``` `）后结束思考；`0` 关闭（例如 `6` 到 `8`）。 |
| `answer-room` | 条目 | `auto` 或整数 | `auto` | 为收束思考与答案保留的输出 token：`auto`，或一个固定数（`0`：不保留）。见[采样](sampling.md#思考)。 |
| `config` | 命令行 | 路径 | 无 | 配置文件。仅命令行。 |
| `totals-file` | 服务器 | 路径、`none` 或 `off` | 配置旁的 `<config>.totals.json`；多个模型时 `<config>.totals.<model>.json`（模型名小写，只留字母、数字与点） | 跨重启保留请求与 token 计数的文件。`none` 或 `off`：不保留。没有配置文件也没有 `totals-file` 时，计数同样不保留。 |
| `totals-reset` | 命令行 | 开关 | 关闭 | 从零开始总计：当前文件移到 `.prev.json`。 |
| `cost-in`、`cost-out` | 服务器 | 每百万 token 的美元数，至少 0 | `0` | 一百万输入与输出 token 的价格，用于总计里的美元数字。 |
| `cost-cache-write`、`cost-cache-hit` | 服务器 | 每百万 token 的美元数，至少 0 | `cost-in` | 一百万新写入（written）与被重用（缓存命中）输入 token 的价格。命令行给出的价格优先于总计文件里保存的；服务器运行时 `POST /api/pricing` 改变它们。 |
| `mock-engine` | 服务器 | 开关 | 关闭 | 用脚本化引擎代替模型运行，供客户端与测试用；不需要 `model`。 |
| `script` | 服务器 | 字符串，可重复 | 一句简短问候 | mock 引擎的回答，依次给出；最后一个重复。 |
| `tokenizer` | 服务器 | 目录 | `pack/full/tokenizer` | mock 引擎的分词器（缺席时用字节分词器）。 |

## 模型与 GPU

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `gpu` | 条目、`basalt`、`basalt-bench`、`basalt-probe` | `"0"`、`"0,1"`、`"auto"`、`"all"` | 仅 GPU 0 | 卡，按 `nvidia-smi` 编号。第一张是主卡；`auto` 取每一张可见的 Ada（sm_89）或 Ampere（sm_86）卡并把最快的一张作为主卡，`all` 按顺序取每一张可见的卡。未设置且可见多张卡时：启动时一条警告。[GPU](gpus.md) |
| `gpu-mode` | 条目、`basalt`、`basalt-bench`、`basalt-probe` | `"peer"`、`"split"`、`"tensor"`、`"pool"`（仅服务器） | 无 | 卡一起做什么。`gpu` 命名两张或更多卡时必需；只有一张时是错误。[GPU](gpus.md#模式) |
| `gpu-share` | 条目、`basalt`、`basalt-bench`、`basalt-probe` | `"3,1"` | 按模式 | 相对份额，按 `gpu` 的顺序每张卡一个正数。[GPU](gpus.md#份额) |
| `peer-reserve-mib` | engine | MiB | 600 | 第二张卡在其专家与提示词缓冲之外保留的 VRAM。启动说 peer 的缓冲装不下时调高它。[GPU](gpus.md#两张-16-gb-卡) |

## 上下文与 KV 缓存

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `max-context` | engine | token | 8192 | 最长上下文。每个槽位都达到它。KV 缓存随它增长。 |
| `kv` | engine | Flash-Next 与 Qwen4-35B-A3B：`fp16`、`int8`、`q4_0`、`nvfp4`、`k8v4`、`k8v5`（实验性）；DeepSeek：`fp8`、`fp16`；Qwen3.8-27B：`fp16`、`int8`、`nvfp4`、`k8v5`（实验性）；Qwen3.6-35B-A3B：`fp16`、`int8`、`nvfp4`、`k8v5`（实验性）；Hy4-flash：`fp16`、`fp8`、`f32`；Inkling 2 Mini：`fp16`、`fp8`、`int8`、`nvfp4`；ERNIE-5.5-Flash：`fp8`、`fp16`；Gemma 4：`fp16`、`fp8` | Flash-Next `fp16`、Qwen4-35B-A3B `fp16`、DeepSeek `fp8`、Qwen3.8-27B `fp16`、Qwen3.6-35B-A3B `fp16`、Hy4-flash `fp16`、Inkling 2 Mini `fp16`、ERNIE-5.5-Flash `fp8`、Gemma 4 `fp16` | KV 存储。Qwen3.8-27B：单卡上 `int8` 每个位置约占 `fp16` 内存的一半，`nvfp4` 约四分之一，且不与 `kv-resident` 同用（[指南](../models/qwen38-27b.md#内存)）。Flash-Next 与 Qwen4-35B-A3B：`int8` 让 VRAM 减半（推荐用于 Qwen4-35B-A3B；`fp16`、`int8` 与 `nvfp4` 是量过的值，[指南](../models/qwen4-35b-a3b.md#内存与卡)）；`nvfp4` 是旋转后的 4-bit（E2M1 码，每 16 个值一个 E4M3 缩放），约为 `int8` 内存的一半，并在常驻或流式时共享窗口；`q4_0` 是 Hadamard 旋转后的 4-bit K/V，`int8` 内存的一半，精度略低；`k8v4` 让 K 用 int8、V 用 4-bit（每个 cell 816 字节，`int8` 是 1,056）；`k8v5` 旋转两侧并把 K 打包为 Q8_0、V 打包为 Q5_1（Flash-Next 每个 cell 928 字节，为 fp16 的 45.3%；Qwen3.8-27B 每个位置 29 KiB，`int8` 是 33；Qwen3.6-35B-A3B 9.1 KiB，对 10.3）；`k8v4` 不与 `kv-resident` 同跑，且 `k8v5` 把每个 cell 都留在一张卡上。DeepSeek：`fp8` 按模型的参考方式舍入（FP8 窗口行、FP4 压缩行和索引键，每个位置 920 字节）；`fp16` 保留未舍入的值（每个位置 3,200 字节）。Hy4-flash：`fp8` 把稀疏层的潜行存为 FP8，`f32` 用 fp32 保留它们（`fp16` 内存的两倍）。Inkling 2 Mini：`fp8` 让全注意力缓存减半（E4M3，单位缩放），`int8` 存带符号 8-bit 码、每 64 通道一个 fp16 缩放（每个位置 18 KiB），`nvfp4` 在 8 个全注意力 visit 上存 E2M1 码、每 16 通道一个 E4M3 缩放（每个位置 10 KiB；固定的滑窗环保持 FP8；[指南](../models/inkling2.md#内存)）。ERNIE-5.5-Flash：`fp8` 存压缩的 HCA 行（128:1）、FP8 MLA-DSA 潜行和 MXFP4 索引键（每个位置约 4.5 KB，`fp16` 约 8.7 KB；[指南](../models/ernie55.md#内存)）。Gemma 4：`fp8` 把注意力缓存存为单位缩放的 E4M3（[指南](../models/gemma4.md)）。模型拒绝其他模型的取值，并点名接受的取值；`/v1/models` 按模型把它们列为 `kv`（[模型](models.md#requests-and-turns)）。 |
| `kv-resident` | engine | cell（Flash-Next 与 Qwen4-35B-A3B：至少 20,480）或 `0` | 0 | Qwen3.8-Flash-Next、Qwen4-35B-A3B 与 Qwen3.8-27B。在 VRAM 中保留 N 个 cell 的 KV，其余放在 pinned RAM。Flash-Next 与 Qwen4-35B-A3B：每个槽位都以这种方式流送自己的 K/V。Qwen3.8-27B：每个注意力层把前 N 个位置留在卡上，每个解码 token 经总线读取其余部分，于是解码随每个 token 变慢（[指南](../models/qwen38-27b.md#内存)）；输出不变。 |
| `rope-scaling` | engine | `none`、`linear`、`yarn` | 模型的，否则 `none` | Flash-Next 与 Qwen3.8-27B。超出训练长度扩展上下文（Qwen3.8-27B：`--max-context` 最高到 262,144 x `rope-scale`）。运行期间固定，且它改变每个位置的旋转，短提示词也一样（[精度](../../precision/qwen38-27b.md#context-past-262144)）。 |
| `rope-scale` | engine | 数字 | 模型的，否则 1 | Flash-Next 与 Qwen3.8-27B。`linear` 与 `yarn` 的倍数。 |
| `rope-freq-base`、`rope-freq-scale` | engine | 数字 | 0（模型自己的） | Flash-Next 与 Qwen3.8-27B。原始 RoPE 值。除非了解含义，保持 0。 |
| `yarn-orig-ctx`、`yarn-ext-factor`、`yarn-attn-factor`、`yarn-beta-fast`、`yarn-beta-slow` | engine | 数字 | 0（模型的 262144）、auto、1、32、1 | Flash-Next 与 Qwen3.8-27B。与 llama.cpp 一样的 YaRN 参数。 |

## 专家缓存与内存

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `vram-reserve-mib` | engine | MiB | 未设置：每个模型自己的富余（Flash-Next 700，槽位太少的卡上降到 300；Gemma 4 与 Inkling-2-Mini 1 GiB；Hy4-flash 单卡 1536、拆分时每卡 512） | 主卡上为图、scratch 与 head 保留的空闲 VRAM。Flash-Next 与 Qwen4-35B-A3B 把专家缓存之后加载的东西（窗口的缓冲与图、最初几个请求分配的）计在它旁边，于是引擎就绪后与请求之间都有那么多空闲，只有请求的 scratch 从中支出。给出的值对所有模型相同并被保留，0 也不例外。唯一的例外是模型需要的下限（Linux 上 128 MiB、Windows 与 WSL2 上 256，驱动在其下分页；GLM 晚期加载的余量可以设得更高）：更小的值被提升到它，启动日志的 `VRAM reserve` 行会说明。Inkling-2-Mini 按请求的保留量给溢出与 session 定大小，并拒绝满足不了的加载。 |
| `resident-experts` | engine | 开关 | 有 profile 时开启 | 仅 Flash-Next。把 GPU 不持有的专家放进页锁定 RAM。RAM 不足时退回文件映射。 |
| `resident-budget-gib` | engine | GiB | auto | 最多 N GiB 的专家放进 RAM，最热的优先。 |
| `mmap-experts` | engine | 开关 | 关闭 | 仅 Flash-Next。用文件映射代替 RAM 副本。重启后的前几轮在页 fault 入时跑得更慢，基准测试时丢掉它们。 |
| `shared-expert-arena` | engine | 文件路径 | 关闭 | 仅 Flash-Next。多个进程共用一份常驻 arena 文件（放在 `/dev/shm`）。 |
| `expert-profile` | engine | 文件 | `data/profiles/<arch>-<layers>x<experts>.prof` | 哪些专家起步就放在 VRAM。 |
| `expert-profile-save` | engine | 文件 | 关闭 | Flash-Next 与 DeepSeek。退出时与定期保存学到的放置；启动时据此放置。Flash-Next 需要自适应层；DeepSeek 按其层自身的路由计数排名（[指南](../models/deepseek41.md#内存)）。 |
| `expert-profile-save-every` | engine | 分钟 | 10（`0` = 只在退出时） | Flash-Next 与 DeepSeek。保存周期。 |
| `resident-cpu-experts` | engine | 开关 | 关闭（`resident-experts` 隐含） | 仅 Flash-Next。配合 `mmap-experts`：把常驻 RAM 的专家放在普通 RAM 里。 |
| `vram-elastic` | engine | 开关 | 关闭 | 仅 Flash-Next。把专家缓存分成段，让 `POST /v1/vram` 能在请求之间出借 VRAM（[请求运行时排队](../running.md#借出-vram-post-v1vram)）。 |
| `vram-segment-mib` | engine | MiB，至少 64 | 512 | 仅 Flash-Next。`vram-elastic` 的段大小。 |
| `ple-io` | engine | `direct`、`ram` | `direct` | Qwen4-35B-A3B、DeepSeek 与 Hy4-flash（带 n-gram 表的模型）。`direct`：行以 4 KiB 读取从 SSD 读入，所以表自身不占 RAM；`ram`：整个表在启动时锁进 RAM（在系统给出透明大页处用透明大页），读它的行更快并占用 RAM。旋转磁盘需要 `ram`。在 Linux 上锁由 GPU 驱动持有，所以进程的锁定内存上限（`ulimit -l`、systemd `LimitMEMLOCK`）不会限制它。 |
| `ple-row-cache` | engine | 行数 | 1048576（`0` = 关闭） | Qwen4-35B-A3B。已取回 n-gram 行的有界缓存，每行 90 字节。 |
| `ple-inflight` | engine | 整数，至少 1 | 256 | Qwen4-35B-A3B。`ple-io direct` 下 n-gram 表未完成的 SSD 读取数。 |
| `expert-cache` | engine | `auto` 或数量 | `auto` | 保留在 VRAM 中的专家块。`auto` 取权重、session 与保留量之后装得下的部分。数量被精确遵守，否则启动被拒绝并给出一行消息（装得下的量、空闲 VRAM、保留量）；它从不被裁剪。 |
| `no-pool-pinning` | engine | 开关 | 关 | CPU 池的工作线程与宿主线程默认固定到各自的核心的；开启时它们随 OS 放置浮动，如同没有固定之时。[CPU 固定](../zh/architecture/cpu-pinning.md) |
| `aux-cpus` | engine | `off`、`auto` 或 CPU 列表 | `off` | 引擎的其余线程（驱动、拷贝、loader）运行之处：`auto` 取宿主核心的 SMT 兄弟线程与整个空闲核心，不与工作线程共享；形如 `24,26,30-31` 的列表照单接收，减去池的 CPU。[CPU 固定](../zh/architecture/cpu-pinning.md) |
| `ram-reserve-mib` | engine | MiB | 2048 | 留给系统其余部分的空闲 RAM。专家层取引擎自身主机缓冲之上多于它的部分，服务的 RAM 守卫守住它。`0` 不保留任何东西并关闭守卫。[内存下限](../running.md#内存下限) |
| `adapt-every` | engine | 窗口数 | 服务器上 1，`gpu-mode split` 时 4（`0` = 关闭） | 仅 Flash-Next。每 N 个窗口做一次自适应轮。[自适应层](adaptive.md) |
| `adapt-swaps` | engine | 整数 | 96（`0` = 关闭） | 仅 Flash-Next。一轮最多换入主 GPU 的专家数。[自适应层](adaptive.md) |
| `peer-adapt-swaps` | engine | 整数 | `adapt-swaps` | 仅 Flash-Next。一轮最多换入 peer 卡的专家数。 |
| `adapt-decay` | engine | 数字 | 0.85（`gpu-mode split` 时 0.7） | 仅 Flash-Next。每轮之后施加给路由计数的系数。[自适应层](adaptive.md) |

## 提示词处理

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `prefill` | engine | `auto`、`auto:N`（N = 8192、16384 或 32768），或 token 数 | `auto` | 仅 Flash-Next。提示词块大小。 |
| `prefill-cpu-share` | engine | 0 到 1 | 0.6 | 仅 Flash-Next。流式提示词专家中由 CPU 计算的比例。固定值，所以输出逐次运行一致。 |
| `short-read` | engine | token | 64（`0` 关闭） | 仅 Flash-Next。至多 N 个 token 的新增部分走 decode 窗口读取。 |
| `no-peer-prefill` | engine | 开关 | 关闭 | 仅 Flash-Next。peer 卡不计算任何提示词行；提示词留在主卡。 |
| `read-beside` | engine | 开关 | 关闭 | 配合 `batch`：短到可以独占 GPU 的提示词读取（16,384 token 以下）与解码槽位同时进行，而不是挡住它们，因此新提示词读取期间槽位仍持续出 token。没有槽位在解码时走独占路径，所以单流的行为与以前完全一致。与槽位并行时，该读取只出借 RAM 支持的缓存槽位（有 RAM 副本时没有别的上限），并且因为与窗口共享 GPU 仍比独占读取慢；这样读取内部的会话 checkpoint 仍会暂停窗口。 |
| `read-decode-share` | engine | 数字 0..1 | 0.5 | 配合 `batch`：与槽位窗口交错读取的提示词块中，窗口在下一块之前获得该块时间的比例。`0` 让这样的读取整块运行（窗口随后等待它）。 |
| `read-live-chunk` | engine | 整数 token，256 的倍数 | 1024 | 配合 `batch`：槽位解码时提示词读取每次取的块，因此长提示词每次只挡住窗口一小块。受运行自身的块上限限制。 |

## Drafting

除非开启 `relaxed-drafting`，输出与纯解码完全一致。

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `spec` | engine | 整数 | 8（MTP）、6（DeepSeek DSpark / Hy4 DFly2）、16（Qwen3.8-27B）、8（Inkling 2 Mini / ERNIE-5.5 DSpark），否则 0 | 至多 N 个 token 的校验窗口（Qwen3.8-27B：至多 16）。`0` 或 `1` 关闭。 |
| `drafter` | engine | `dflash2`、`mtp` | 单卡 `dflash2`，多卡 `mtp` | 同时带 MTP 与 DFlash 2 块 drafter 的 pack（Qwen4-35B-A3B）：由哪个起草。`dflash2` 不能与层拆分同跑。 |
| `draft-vocab` | engine | 文件或 `none` | 自带的 `data/draft-vocab/inkling2-dflash2.txt` | 仅 Inkling 2 Mini。DFlash 2 drafter 打分的 token 列表；`none` 对整个词表打分。 |
| `draft-experts` | engine | 32、64、96、128 或 0 | 32 | 仅 DeepSeek。每个 drafter 阶段保留的专家数（`0` = 全部 128 个）。 |
| `suffix-draft` | engine | token | 3（`0` = 只用 drafter） | Flash-Next 与 Qwen3.8-27B。提示词查找：用至少 N 个 token 的更早重复填充窗口。它的索引按 `max-context` 占用主机 RAM：262,144 token 时每槽位 64 MiB。 |
| `mtp-max-t` | engine | 整数 | 0（= `spec`） | 仅 Flash-Next。限制 MTP 自身的窗口。 |
| `mtp-window` | engine | cell | 32768（`0` = 全部） | Qwen3.8-Flash-Next 与 Qwen4-35B-A3B。MTP drafter 只看最后 N 个 cell。 |
| `relaxed-drafting` | engine（`[P]`） | `true` 或 0 到 1 | 关闭 | 仅 Flash-Next。**改变输出。** 采样时保留模型给出概率不低于 P 的 draft。贪婪、`logit_bias`、JSON 与工具调用保持精确。[精度](../precision/qwen38-flash-next.md#宽松起草) |
| `route-tail-skip` | engine（`[R]`） | `true` 或 1 到 9 | 关闭 | 仅 Flash-Next。**改变输出。** 若专家在每个窗口条目中排名 R 或更后且没有 GPU 持有它，就跳过。需要设备端 MoE 尾部。[精度](../precision/qwen38-flash-next.md#有损路由标志) |
| `route-prior` | engine（`[LAMBDA]`） | `true` 或 0 到 16 | 关闭 | 仅 Flash-Next。**改变输出。** 给持有专家的 router logits 加上 LAMBDA。需要设备端 MoE 尾部。[精度](../precision/qwen38-flash-next.md#有损路由标志) |

## 并行槽位

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `max-running` | 条目 | 1..64 | 1 | 同时运行的最多请求数，即 vLLM 的 `max_num_seqs`。给出 1 与不设置相同，对所有模型如此。批窗口与槽位的共享缓冲在启动时按它定大小，所以更多槽位保留更多内存。槽位来自模型的 KV pool，与一个完整 `max-context` 的会话一起做成，在一张或多张卡上：装不下它们全部的卡得到更少的槽位（启动日志说明有多少），绝不会得到更小的上下文。GLM 与 ERNIE 运行一个槽位并拒绝它。 |
| `kv-pool` | 条目 | 开关 | 开启 | 带 KV pool 的模型随会话增长从一个 pool 为每个槽位的 cell 提供后端；关闭（`--no-kv-pool`）：`max-running` 个槽位各自持有整个 `max-context` 的自己那份 KV，启动时固定（引擎的 `--kv-pool off`）。关闭要求 `max-running` 为 2 或更多（单个槽位的 pool 已随会话增长）；DeepSeek 拒绝它。 |

## 停滞的请求

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `stall-seconds` | engine | 秒 | 60（`0` = 从不） | 服务中请求的心跳（一个 token、一个提示词块、一个校验窗口）停止这么久时结束引擎，于是服务器重启它，而不是让卡住的 kernel 占着 GPU。提示词层从 SSD 读取专家的 pack 上调高它：这样的层可能比一个 decode 步更长，默认值下它会在读取中途被结束（#1076）。 |

## 会话缓存

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `prompt-cache` | engine | 整数 | 6 | 一个会话保留的 checkpoint 数，Flash-Next 上每个约占 118 MB RAM。`0` 表示每次都从头读提示词。 |
| `checkpoint-pool-mib` | engine | MiB | 4096 | 所有槽位的 checkpoint 共用的页锁定 RAM，从启动起保留（绝不超过槽位能持有的量）。池的上限由加载留下的主机 RAM 决定；Flash-Next 在其 RAM 副本之前保留一个会话的 checkpoint，所以槽位绝不从专家取走 RAM。超出之后，最近最少使用的 checkpoint 离开。请求的池低于两个 checkpoint 时启动停止；RAM 上限使其低于两个时，带警告关闭，启动在没有池的情况下继续。 |
| `prompt-cache-every` | engine | token | 16384（`0` 关闭） | 仅 Flash-Next。每新读 N 个 token 也做 checkpoint（只占 RAM）。 |
| `prompt-cache-root` | engine | token | 2048（`0` = 从不） | 系统提示词至少这么长时，在它的末尾做 checkpoint。 |
| `turn-token` | engine | token id | 248045 | 开启一个聊天轮次的 token；checkpoint 落在最后一个它的位置。 |
| `tail-role-token` | engine | token id | -1（关闭） | 以此 token 开头的尾随短轮把 checkpoint 留在它之前。 |
| `conversation-cache-mib` | engine | MiB | 0（关闭） | 停放会话的 RAM 预算，不计空闲槽位自己的（见下）。 |
| `conversation-cache-prefault-mib` | engine | MiB | 0（关闭） | 可选的、为 Qwen4 会话停放的宿主缓冲后台准备。开启时就绪与在途缓冲共用 RAM 缓存预算。 |
| `conversation-cache-slots` | engine | 整数 | 4 | 最多停放的会话数，不计空闲槽位自己的。 |
| `conversation-cache-min-free-mib` | engine | MiB | 2560 | 停放时保住的物理 RAM。 |
| `conversation-cache-min-tokens` | engine | token | 0 | 只停放至少这么多个 token 的会话。 |
| `conversation-cache-eviction` | engine | `lru` 或 `value` | `lru` | 有压力时哪个停放会话最先离开 RAM 缓存：最旧的，或重用时每保住 MiB 节省提示词读取最少的。 |
| `conversation-cache-disk-mib` | engine | MiB | 0（关闭） | 停放会话的磁盘预算。[运行](../running.md#磁盘上的会话--conversation-cache-disk-mib) |
| `conversation-cache-disk-queue-mib` | engine | MiB | 4096 | 正在前往磁盘的会话同时占用的最多 RAM；大于它的会话不存储。[运行](../running.md#磁盘上的会话--conversation-cache-disk-mib) |
| `conversation-cache-disk-min-tokens` | engine | token | 模型的下限（多数为 8192） | 只在磁盘上存储至少这么多个 token 的会话；RAM 停放不变。 |
| `conversation-cache-dir` | engine | 目录 | 模型缓存目录 | 磁盘层用另一个目录。 |

每个空闲批处理槽位在 `conversation-cache-mib` 预算之外于 RAM 中保留自己的会话，每槽位一张图像（RAM 足够时至多 `conversation-cache-slots` 张图像），所以给缓存定大小的宿主需要预算加上那些图像。总共，停放的 RAM 保持在 `conversation-cache-mib` 加上 `conversation-cache-mib` 与每个批处理槽位一张图像（`max-running` × 最大图像）中较大者之下：图像小时是预算的两倍，图像大时是预算加上那些图像。`/metrics` 的 `conversation` 对象在 `parked` 与 `bytes` 中把两者一起计数。

## 视觉

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `vision` | 条目 | `off`、`dynamic`、`cpu`、GPU 编号 | `off` | 图像输入。给 GPU 编号会在那张卡上跑 sidecar（它专家缓存的一份）。`cpu` 很慢。需要带 vision projector 的模型。每张图 32 MiB、64 百万像素。[运行](../running.md#视觉--vision) |
| `vision-exe` | 条目 | 路径 | 无 | GPU 编号或 `cpu` `vision` 的 sidecar 编码器可执行文件。默认：引擎二进制旁的 `basalt-vision`（带引擎的后缀，Windows 上是 `.exe`）。 |
| `image-url-host` | 服务器 | `HOST` 或 `HOST:PORT`，可重复 | 无 | 允许其他机器使用该主机上的 `http(s)` 图像 URL。[图像来源](image-sources.md) |
| `image-dir` | 服务器 | 目录，可重复 | 无 | 允许其他机器使用该目录下的图像文件。[图像来源](image-sources.md) |
| `image-remote-only` | 服务器 | 开关 | 关闭 | 把本机的请求也当作远程请求。[图像来源](image-sources.md) |
| `video-max-tokens` | 条目 | 64 到 262144 | 模型自己的视频预算，否则 8192 | 一个视频在全部帧上占用的最多图像 token。视频需要 `vision` 与机器上的 FFmpeg 6、7、8 或 9。[运行](../running.md#视频) |

诊断标志：[诊断](diagnostics.md)。

## 控制向量

加到残差流上的 GGUF 控制向量。服务器的 `sampling.experimental_speed_projection` 为它的请求切换它：
`false` 让它们按原样模型逐位运行。一个引擎有一个开关，每个运行中的槽位共用。拆分或 peer 的提示词阶段在每张卡上
保留它：每个阶段把它应用到它读取的被引导层。

| 设置 | 位置 | 类型、取值 | 默认值 | 作用 |
| --- | --- | --- | --- | --- |
| `control-vector` | engine | 文件 | 关闭 | 仅 Flash-Next。尺度为 1 的向量。 |
| `control-vector-scaled` | engine | `FILE:SCALE[,...]` | 关闭 | 仅 Flash-Next。带尺度的向量。 |
| `control-vector-layer-range` | engine | `A B` | 1 到最后一层 | 仅 Flash-Next。生效的层，含两端。 |
| `cvec-mode` | engine | `add`、`project` | `add` | 仅 Flash-Next。`add`：h += s v。`project`：h -= s (h.v) v。 |
| `cvec-dir` | engine | `per-layer`、`single:L` | `per-layer` | 仅 Flash-Next。每层用自己的方向，或处处用第 L 层的方向。 |
