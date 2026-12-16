# 模型与路由

[English](../../configuration/models.md)

多个模型共用一个服务器。请求的 `model` 字段选其中一个，同一时间只加载一个。换模型会结束一个引擎进程并启动下一个，或[停放](#在-ram-中停放模型)它。

```json
{
  "version": 2,
  "engine": { "conversation-cache-disk-mib": 32768, "idle-sleep": 300, "vram-reserve-mib": 500 },
  "models": [
    { "alias": "Flash-Next", "model": "flash-next.basalt", "gpu": "all", "gpu-mode": "peer", "kv": "int8", "max-context": 262144, "max-running": 4,
      "vision": "dynamic" },
    { "alias": "DeepSeek", "model": "deepseek.basalt", "gpu": "all", "gpu-mode": "peer", "max-context": 1048576, "vision": "dynamic" }
  ],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
```

- `models`：每个条目有一个 `model`（相对于该文件）和一个可选的 `alias`，即 API 报告的名字。
- `engine`：对所有接受它的模型生效。条目自己的值优先。
- `server`：整个服务器共享：`host`、`port`、`allowed-host`、`cors-origin`、`image-url-host`、`image-dir`、
  `image-remote-only`、`lazy`、`open`、`debug`、`request-lines`。
- 条目接受引擎标志以及这些服务器选项：`gpu`、`vision`、`max-running`、`kv-pool`、`idle-sleep`、
  `idle-unload`、`min-free-vram-mib`、`fit-max-tokens`、`grammar`、`video-max-tokens`、推理相关设置和采样默认值。
- `version` 是 `2`。旧形状的文件（没有 `models`）会被拒绝。
- 命令行对每个模型都优先。

## 启动时的检查

每个条目在加载任何东西之前都会按引擎自己的规则检查：

| | 模型条目或命令行 | 顶层 `engine` |
|---|---|---|
| 模型没有的标志 | 停止启动 | 对该模型略过；启动行会说明 |
| 模型拒绝的取值（`max-context` 超过它自己的上限） | 停止启动 | 停止启动 |
| 未知名字 | 停止启动 | 停止启动 |

`kv` 取每个模型自己的取值（DeepSeek 为 `fp8` 或 `fp16`）；其他取值会停止启动，并点名该模型接受的取值。两个相同的 alias，或两个条目共用同一个缓存
目录，也会停止启动。

仅凭设置就能判断的（格式错误的文件、缺失的模型文件、被占用的端口）最先检查，一有就立即退出。然后服务器开始监听，
需要询问引擎的检查在后台进行，所有模型同时。在某个模型检查完之前，`/v1/models` 按配置列出它，状态为 `starting`；
`/v1/status` 带一个 `startup` 对象（`state`、`total`、`checked`、`failed`），页面显示已检查的模型数。发给尚未检查完
的模型的请求会等它，最多一分钟，然后得到带 `Retry-After` 的 503。检查失败的模型被排除在外：日志点名它，并以
`failed` 加原因列出，发给它的请求得到带该原因的 503，其余模型照常服务。只有没有任何模型通过时，服务器才以状态 2
退出。上表说明哪些检查会阻止一个模型。

## 请求与轮次

请求的 `model` 是 alias 或文件的文件名，在任何 API 上都一样。其他名字都是 404。`/v1/models` 显示 `loaded`、
`loading`、`unloaded` 或 `failed`。

客户端会等待换模型，不会因此得到 503。等待期间流式响应每 10 秒发一条 keep-alive 注释。

- 没有任何请求在等待时，对已加载模型的请求立刻运行。一旦有另一个模型的请求在等待，后来的请求就排在它后面。
- 队首决定下一个模型；它的换模型在运行中的请求结束后开始。该模型在那一刻一次取走为它排队的全部请求，作为一个批次。
- 加载失败时用 503 命名该模型回应它的批次，队列继续。一次加载会尝试两次。只有一个模型时，启动加载失败会结束服务器。

## 换模型保留什么

| | 换模型之后 |
|---|---|
| 磁盘上的会话 | 保留在各模型自己的目录 |
| RAM 和槽位中的会话 | `conversation-cache-disk-mib` 开启时在退出时写盘；否则丢失 |
| 睡眠中的引擎 | 下一个发给它的请求把它唤醒 |
| `POST /v1/vram` | 属于整台机器；对每个能调整自身专家层的模型生效 |
| 指标 | 每个模型各自（`GET /metrics?model=NAME`） |

`POST /v1/load` 带 `{"model": NAME}` 会抢在请求之前换模型。`/health` 和 `/metrics` 显示换模型的进度。控制台打印
`[server] swap: Flash-Next -> Flash-Next-Q8, 2 waiting`。

## 在 RAM 中停放模型

`model-cache-mib`（server 段或命令行，默认关闭）把路由换出去的模型留在 RAM 里。它的引擎像 `idle-sleep` 那样睡眠：
VRAM 释放，进程、它在 RAM 里的专家副本和会话保留，驱动把其余的 GPU 状态留在 RAM。下一轮请求唤醒它：RAM 到
VRAM 的拷贝，代替从 SSD 加载，状态与之前相同。换模型为被停放的模型（驱动把它的 GPU 状态拷到 RAM）和被唤醒的
模型（拷回来）付代价，所以停放对加载慢的模型（比如有许多专家要读的）收益最大，对快盘几秒就能加载的模型收益
很小。预算计算的是每个停放模型在 RAM 里持有的量（它的进程和驱动移走的 GPU 状态），不是它文件的大小。

- 换模型停放它离开的模型，当它的状态放得下：在预算之内，状态持有后仍有 8 GiB 空闲 RAM（与 `idle-sleep` 相同），
  且高于下限——下限是任何模型最高的 `ram-reserve-mib` 加 1 GiB。否则该模型像没有这个设置一样被结束，控制台
  说明原因（`not parked: ...`）。
- 超出预算的停放模型按最近最少使用先结束。单个就超过预算的模型永远不会被停放。
- 有模型停放期间，服务器每 2 秒检查一次可用 RAM；低于下限时结束最近最少使用的那个（`unparked ...`）。引擎
  自己的 RAM 守卫此后不必对停放的模型出手。
- 结束停放的模型会丢弃它只在 RAM 里持有的会话；磁盘上的（`conversation-cache-disk-mib`）保留。随服务器一起
  停止的停放模型像引擎退出时那样写出它的磁盘会话。
- 停放的 RAM 对已加载的模型不是免费的：引擎按加载时空闲的量决定它们的 RAM 层大小。
- 它需要两个或更多模型。Windows（以及任何驱动不能挂起进程的机器）在启动时拒绝这个设置（`idle-sleep` 在那里
  只是警告）。启动时打印 `parking`；开启时 `/v1/models` 为每个模型显示 `parked_mib`。
