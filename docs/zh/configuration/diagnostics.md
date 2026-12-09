# 诊断与测量标志

[English](../../configuration/diagnostics.md)

用于测量、调试和测试引擎的标志。全部默认关闭，都不是设置项。
所属程序：**CLI** = `bin/basalt` 一次性模式（`--tokens IDS`），**serve** = `--serve`，**bench** = `basalt-bench`。

## 一次性生成

| 标志 | 所属程序 | 默认值 | 作用 |
|---|---|---|---|
| `--tokens`、`--tokens-file` | CLI | 必填 | 以 token id 给出的提示词。 |
| `--max-new` | CLI | 16 | 生成的 token 数。 |
| `--greedy` | CLI | 开启 | Argmax 解码。 |
| `--seed` | CLI | | 在该种子下以 `--top-k` 20、`--top-p` 0.95、`--temperature` 1.0 采样。相同的种子在每个模型上给出相同的文本；`--temperature 0` 保持贪婪。 |
| `--stop-eos` | CLI | 关闭 | 遇到轮次结束 token 时停止。 |
| `--eos-ids` | engine | pack 自带的 | 轮次结束的 token。 |
| `--image FILE`、`--image-at N`、`--image-pad-id ID` | CLI、serve | | 一次性提示词的图像：它的嵌入块放在索引 N 的提示词 token 之前（每个 `--image` 需要一个 `--image-at`；它们递增并留在提示词内）。`--image-pad-id` 是代表图像行的提示词 token（`--serve`；pack 自带的）。 |
| `--vision-external` | serve | 关闭 | 服务器接受嵌入来自 `basalt-vision --model FILE` 的图像（服务器的 `vision` 给 GPU 编号时启动它）。 |
| `--list-flags` | engine | | 打印这个构建接受的标志并退出，不触碰 GPU；服务器为检查配置而询问它们。 |
| `--gpu-plan` | engine | | 以 JSON 打印 `--gpu`、`--gpu-mode` 与 `--gpu-share` 的选择并退出。 |

## 计时与 profile

| 标志 | 所属程序 | 作用 |
|---|---|---|
| `--stats` | CLI | 每 token 的墙钟时间、主机阶段与池的分解。 |
| `--no-pool` | CLI | 跳过 CPU 专家池：纯 GPU 下限。 |
| `--no-capture` | CLI | 直接运行各层，不用图。需要 `--no-pool`。 |
| `--stage-timing` | CLI | 按 kernel 数给各阶段占比。需要 `--no-capture`。 |
| `--graph-only` | CLI | 只给每层的 `pre` 图计时。 |
| `--gpu-only-full` | CLI | 重放每个图与 head，不用池：每 token 的 GPU 下限。不与 `gpu-mode split` 同用。 |
| `--gpu-stages` | CLI | 给每层的三个图计时，打印后退出。不与 `gpu-mode split` 同用。 |
| `--profile` | serve | 每请求的 GPU 阶段时间。不用于 A/B 计时。 |
| `--wait-stats` | serve | decode 循环中的主机等待时间。 |
| `--gap-warnings[=N\|all]` | serve | 每个 N 毫秒（默认 50）或更长的 decode 间隔一行警告，点名其原因；`all` 去掉每槽位上限；每小时最多 1000 行，之后一行封顶行。`basalt serve --debug` 开启它。 |
| `--trace-ring[=S]` | serve | 飞行记录器：在 RAM 中保留最近 S 秒的 trace 事件（默认 10，最多 60），由 `POST /v1/trace` 转储为 JSON 文件；转储在 [ui.perfetto.dev](https://ui.perfetto.dev) 中打开。`basalt serve --debug` 开启它。 |
| `--trace-dir DIR` | serve | trace 转储的去向（默认 `basalt-traces`）。 |
| `--trace-gap-ms MS` | serve | MS 毫秒或更长的 decode 间隔也自行转储飞行记录器，每分钟最多一次。 |
| `--decode-timing` | serve | Qwen4：decode 窗口、主机阶段与自适应换动字节。 |
| `--draft-log FILE` | serve | 每个校验窗口一行（宽度、接受数、时间）。 |
| `--reproducible` | serve | 否则跟随测量时间的决定使用固定代价：draft 策略按其大小的先验形状为窗口定价，批处理轮次取它们的固定规则，自适应层在固定轮次取每一步（等待它的副本），提示词拆分保留它的第一刀，专家拆分用驱动报告的链路速率（代次与宽度，不探测）与池的先验代价规划。贪心请求从同一起点一次一个地重放时重复它们的文本与专家放置；并发请求只在同一窗口被接纳时重复。弹性 KV 从启动 checkpoint 保留之后的空闲 VRAM 规划它的专家缓存切分（舍入到 32 MiB）。若该查询失败，它用实时空闲空间；否则只有比计划低超过 256 MiB 的实时空闲空间才覆盖它。两种回退都给出警告。它改变计算专家的路径（GPU 或 CPU），不改变任一者的算术。`qwen4exp` pack（Flash-Next、Qwen4-MoE）有全部这些；其他模型有 draft 策略与批处理轮次。供基准测试用。配置：`engine` 下的 `"reproducible": true`。 |

在 Qwen4 请求 decode 循环上，`--decode-timing` 打印 `basalt decode timing` 与 `basalt decode host`。
前者总结 verify、commit/emit 与 drafting；后者在循环的计时标记处拆出主机阶段。没有 `--profile` 时
`profile read` 与 `draft prof read` 标记做不了什么。自适应 copy-worker 时间与循环重叠。Swap MiB 计数
计入送往运行层的设备的专家副本（包括来自 peer 的提升）与回到 RAM 的逐出，不是 peer 缓存的补充。
批处理槽位报告使用槽位活动期间的共享 verify 计时与引擎的自适应总计。这些可能包含其他槽位的工作，
不得跨槽位求和。

## 转储与投机测试

| 标志 | 所属程序 | 作用 |
|---|---|---|
| `--dump-residual`、`--dump-mixed`、`--dump-final-r` | CLI | 把残差或 head 输入写成 f32，用于二分。 |
| `--dump-routing` | CLI | 每层每位置的路由专家 id 与权重。 |
| `--spec-oracle FILE` | CLI | pack 没有 drafter 时配合 `--spec N`：从预期的续写起草。校验精确性测试。 |
| `--prefill-until P` | CLI | 把前 P 个提示词位置成批；其余以 teacher-forced 运行。 |
| `--spec-corrupt N` | CLI | 把每第 N 个 draft 换成错误的 token，用于测试拒绝。 |
| `--diag-batch-check` | CLI | 有 N 个 session（2 个或以上：`--max-running N`）与一个提示词时：每个 session 的窗口从全新开始单独运行，对比同样窗口从全新开始结伴运行，逐位一致。然后控制 pass 再跑一次结伴 pass 并必须与之匹配（[批处理解码](../architecture/batching/index.md)）。 |
| `--diag-gpu-check` | CLI | 配合 `--tokens-file`、`--max-new N` 与两块或更多卡：提示词与 N 个贪心步，每步的 logits 被记录（`--diag-gpu-trace FILE`）或与参考运行对比（`--diag-gpu-ref FILE`，它喂参考的选择让每一步看到相同的上下文）：逐位步、贪心一致性、KLD（平均与最差步）、top-1（[多块 GPU](../architecture/multi-gpu.md)）。 |
| `--diag-gpu-cut L` | CLI、serve | 配合 `gpu-mode split`：第二块卡的第一层，代替份额做出的切点。所有模型一个标志。 |
| `--diag-gpu-same` | serve | Flash-Next 配合 `gpu-mode split` 与 `--diag-gpu-cut L`：切分的两个阶段都在 GPU 0 上，作为切分的参考。 |
| `--diag-main-card-bits` | CLI、serve | Flash-Next：peer 的阶段运行主卡的 cuBLAS 算法并按它的 SM 数规划，于是切分与主卡逐位一致（并配合 `--diag-gpu-same`）。正常运行的每张卡用自己的算法，没有代价，并保持 BF16 KLD 水平；这个标志花费一点 prefill 速度。 |
| `--diag-fixed-experts` | CLI、serve | Flash-Next：提示词的专家全部在 GPU 上运行，窗口的校验器在 VRAM 中看不到专家，于是 CPU 池计算每个窗口行；同一批专家的两种放置（一个切分与它的 `--diag-gpu-same` 参考）随后计算相同的行。 |
| `--diag-dump DIR` | CLI | DeepSeek 与 Inkling 2 Mini：把 drafter 的块转储写入 DIR（Inkling 2 Mini：`dspark.bin`，筛选的选择对比精确 head 的）。 |
| `--diag-logits FILE` | CLI | 写出每个解码行的 logits（f32）：提示词的最后一个 token，配合 `--diag-serial-prompt` 时每个提示词 token；窗口多于一行时，不起草。 |
| `--diag-serial-prompt` | CLI | 让提示词每步一个 token 地走 decode 路径。 |
| `--diag-rows N` | CLI | Hy4-flash 与 ERNIE-5.5-Flash：以恰好 N 行的窗口读取提示词。 |
| `--diag-tree-verify` | CLI | Qwen3.8-27B：也把每个普通校验窗口作为链形树窗口运行并对比两者。 |
| `--diag-teacher` | CLI | DeepSeek 配合 `--spec-oracle`：teacher-force 文件的 id 并计数不同的选择。 |
| `--diag-tier-frozen` | CLI、serve | 专家层：无总线获取、无提升，于是加载后哪些专家在卡上运行不再改变。复现或二分一次运行的可复现性旋钮，不是装下更多或更快的办法。所有模型一个标志。 |
| `--diag-drafter-gpu DEV` | CLI、serve | DeepSeek：drafter 运行的卡。 |
| `--force-zero-doorbell` | serve | 装不下每个专家的卡上的调度测试。输出按设计就是错的。 |

## 专家与 n-gram 表

逐层 n-gram（PLE）表留在磁盘上，它的行按需读取。除非 `--ple-gguf` 指向另一个携带它的 GGUF，否则从模型文件
读取；两个文件都可以只携带该表，也可以与其他 tensor 混在一起。行是 `IQ4_NL`、`Q5_0`、`Q8_0` 或 `BF16`
之一：各 90 B、110 B、170 B 或 320 B。

| 标志 | 所属程序 | 默认值 | 作用 |
|---|---|---|---|
| `--ple-gguf` | engine | 模型文件 | 从这个 GGUF 而不是模型文件读取该表。 |
| `--ple-delay-us U` | engine | 0 | 故障注入：每次 n-gram 行读取不会早于 U 微秒完成。表的读取设置（`ple-io`、`ple-row-cache`、`ple-inflight`）在[配置](index.md#专家缓存与内存)中。 |
| `--diag-tier-ram N`、`--diag-tier-vram N` | CLI、serve | 关闭 | 每层在 RAM tier 保留 N 个专家，并在 VRAM tier 至多保留 N 个，不论装不装得下。用于复现与二分放置。 |

## 质量套件、KLD 门槛与 bench

| 标志或键 | 所属程序 | 默认值 | 作用 |
|---|---|---|---|
| `--quality FILE` | bench | | 对着存储的 BF16 `.safetensors` 参考运行质量套件。[质量套件](../precision/quality-suite.md) |
| `--smoke` | bench | | 质量套件：确定性冒烟切片（每第 20 个、短于 5,000 token 的会话）。 |
| `--quality-top K` | bench | 256 | 质量套件：每行写出 top K 个 id（`score_top=K`，1..256）。 |
| `--quality-role R` | bench | `assistant` | 质量套件：打分的行（`assistant`、`other` 或 `all`）。 |
| `--quality-max-context N` | bench | 5120 | 质量套件：给引擎的 `--max-context N`（在 `--` 之后给出时覆盖），并跳过更长的会话。 |
| `--quality-boot B` | bench | 2000 | 质量套件：会话级 bootstrap 重采样（固定 seed 0）。 |
| `--kld [N]` | bench | 20 个 chunk | 通过 decode 运行 wikitext PPL/KLD/top-1 门槛。[wikitext KLD](../precision/quality.md#wikitext-kld) |
| `--kld-base FILE` | bench | | `--kld` 的 llama.cpp KL 散度基准。 |
| `--kld-t N` | bench | 3 | `--kld` 中每个校验窗口的 token 数。 |
| `--ppl-base`、`--ppl-out` | serve | | `ppl=` 请求（wikitext KLD）的基准文件，以及 `ppl=` 与 `score=` 请求写行的位置。 |
| `ppl=K`、`ppl_t=T` | 请求键 | | wikitext KLD 门槛：给第 K 个 chunk 打分；窗口宽度 T。 |
| `score=N`、`score_top=K` | 请求键 | | teacher-force 请求自己的 id，并把位置 N 到 `--ppl-out` 的行连同它们最可能的 K 个 id 写出（0：整行）。 |

请求键写在引擎 stdin 协议的 `GEN` 行上，位于 token id 之前。

| bench 标志 | 默认值 | 作用 |
|---|---|---|
| `-t conv,struct,prose[,grammar]` | `conv,struct,prose` | decode fixture，按该顺序运行。`grammar` 是可选的：在多字段 JSON-object schema 下运行 `conv.ids`，除非被覆盖否则传 `--grammar on`。 |
| `-p DEPTHS` | 没有 `-t` 或 `-p` 时 `-p 16384` | prefill 深度，例如 `32k`。 |
| `-r N` | 1 | 重复次数；大于 1 时表格显示均值与偏差。 |
| `--seed N` | | 给每个 decode 请求设种子。 |
| `--set "FLAG VALUE"` | | 替换或添加引擎参数（可重复）。 |
| `--engine PATH`、`--fixtures DIR` | bench 旁的 `basalt`、`data/bench` | 二进制与 fixture。 |
| `-o md` 或 `json` | md | 输出格式。 |
| `--power-label W` | 从 GPU 读取 | 要打印的功耗限制。 |
| `--logs DIR`、`--no-windows`、`--print-command` | | 日志、窗口统计、命令打印。 |
| `--hardware` | | 测量 CPU、RAM 与每块 GPU 的链路，然后退出。 |
| `--community`、`--submitter NAME`、`--community-file PATH` | | 社区预设及它那一行，行里命名模型（[社区实测](../community.md)）。 |

`basalt-device` 是构建目录里的辅助程序，接受 `--list-devices`（运行时看到的每块 GPU 与本构建是否在其上运行）、`--link-rates`
（每块 GPU 一行 `pcie_h2d BUS_ID GB_PER_S`，`--hardware` 读取它）与 `--selftest`；不带标志时它打印主 GPU 与内存计划。

## 实验键（`--exp`）

`--exp NAME=VALUE[,...]` 设置实验开关。它们不承诺稳定性，并随其实验一起消失。

- `concur9_logit_hash=1`：打印每个被接受行的 head logits 哈希到 stderr。
- `spec_log=1`：配合 `--draft-log`：同时写下每行的目标分布。
- `host_ev=1`：打印每个窗口的 verify、commit 与 draft 的 GPU 时间，以及空闲间隔。

## `basalt-plan`

`bin/basalt-plan`（用 `qwen4exp` 模型构建）打印专家层如何定大小：固定代价之后 VRAM 装得的槽位。它不启动引擎。

| 选项 | 默认值 | 作用 |
| --- | --- | --- |
| `--max-context N` | 引擎的 | 要计划的上下文。 |
| `--vram BYTES` | 空闲 VRAM | 要在其中计划的 VRAM。 |
| `--dense B`、`--embd B`、`--workspace B` | 模型的 | 稠密权重、嵌入与 workspace 的字节数。 |
| `--state B` | 几何自身的循环状态与卷积历史 | 不可逐出状态的字节数。 |
| `--pool B` | 固定代价之后的预算 | 直接设置专家预算。 |

## 环境变量

| 变量 | 作用 |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | 收窄引擎看到的卡；`gpu` 编号在其列表内计数（[GPU](gpus.md)）。 |
| `CUBLAS_WORKSPACE_CONFIG` | 未设置时，提供自己 cuBLAS workspace 的适配器（当前为 `qwen4exp`）为默认池设置 `:16:8`。显式值优先；其他适配器不改它。 |
| `NO_COLOR` | 关闭服务器控制台的彩色错误与警告行。 |
| `BASALT_I8_RASTER` | int8 提示词 GEMM 的 raster 组（按 token tile）：`0` 为 token 最快，N 为一组那么多 tile。未设置：L2 小于 64 MB 时 token 最快，以上 4 tile。 |
| `BASALT_QSA_UNION_CAP` | Qwen4-35B-A3B 与 Flash-Next 提示词读取：稀疏注意力 union kernel 的块上限，直到其极限为 1。供扫描用；对一个上限输出是确定性的。 |
| `BASALT_QSA_DUMP` | 路径：把每个提示词块的稀疏注意力选择追加到这个文件，用于与另一实现对比。 |
| `BASALT_EXP_DRAFT_COST` | `1`：批处理轮次在 draft 代价模型中给它们的 draft 行定价。实验开关。 |

构建时变量（`BASALT_MODELS` 与其他 CMake 选项）在[building](../building.md)中。
