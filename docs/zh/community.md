# 社区实测

[English](../community.md)

由用户提交的 benchmark 运行，全部用同一预设采集以便各行可比，存放在 `docs/community/runs/<model>/<id>.json`，每次运行一个文件，共用 `docs/community/preset.json` 预设。树里现有的行是 Basalt 的 Blackwell 运行，随 fork 一并继承；Adamant 还没有自己的公开发布页面。

## 添加你的运行

1. 停掉所有正在运行的 Basalt 服务器（GPU 必须空闲），然后运行 `basalt-bench --community --model PACK`。它会启动自己的引擎（三次，每次测量一个），在每次启动期间通过 stderr 显示加载进度，把它的行写进 `docs/community/runs/` 下它自己的文件并打印出来。它使用每一块可见的 Ada GPU：第二块卡成为对等卡，`CUDA_VISIBLE_DEVICES=0` 则得到单卡行。
2. `--submitter NAME` 是必填项：你想显示的名字（不含空格的一个名字，最多 40 个字符；不做核实）。`notes`（最多 200 个字符）是可选的，需手动添加。
3. 检查 `docs/community/runs/` 下的新文件，提交它并开一个 pull request。文件名就是这次运行的 id（见下）：如果你已有同一设置的运行，bench 会覆写那个文件、保留它的 `notes` 并说明；检查 notes 是否仍然适用。`--community-dir DIR` 写到另一个社区文件夹（持有 `runs/` 的那个）下。如果 bench 无法写入文件，它会打印这一行并说明保存到哪里。

这一行记录 `engine_version`（Basalt 可执行文件的版本，例如 `0.7.0`，连同 commit 哈希）、`model`（`Qwen3.8-Flash-Next`、`Qwen3.8-27B`、`Qwen3.6-35B-A3B`、`Qwen4-35B-A3B`、`DeepSeek-V4.1-Flash`、`Hy4-flash`、`Inkling-2-Mini`、`ERNIE-5.5-Flash`、`Gemma-4-26B-A4B`、`Gemma-4-31B` 或 `Gemma-4-12B`，即模型的 adapter 为 pack 的架构报告的名字，而不是文件名）、`quant`，即引擎读到的 pack 权重格式——混合专家块类型的 UD pack 按它们名字里的 UD 标签记录，例如 `IQ2_XS`——和 `kv`，即这次运行使用的 KV 缓存格式：预设给 Flash-Next、27B 与 Qwen4-35B-A3B 传入 `--kv int8`，给 DeepSeek 与 ERNIE-5.5-Flash 传入 `--kv fp8`，两者都不接受的模型运行它自己的格式（Hy4-flash、Inkling 2 Mini 与 Gemma 4 运行它们的默认 `fp16`）。不同模型的行之间不可比。

你需要足够的空闲 RAM，保证没有任何专家从 SSD 读取；bench 会检查这一点，否则拒绝打印结果行。27B 没有专家：bench 改为在它的任何权重位于宿主 RAM 时拒绝打印结果行；它的 token embedding——引擎按设计把它放在 page-locked RAM 里——与 `--vision dynamic` 编码器（在 RAM 里等待、按请求加载）不算在内。

可选字段，由 `--community` 在引擎启动前采集（单独打印这些项请用 `basalt-bench --hardware`）：

- `cpu`：处理器及其物理核心数，例如 "AMD Ryzen 9 9950X, 16 cores"。
- `ram_gbps`：宿主 RAM 读取速度，GB/s，每个物理核心一个线程流式读取一个 2 GiB 缓冲区，多轮取最佳。
- 每块 GPU 的 `pcie`：驱动报告的链路，例如 "5.0 x16"：最大世代（当前世代在空闲时会降档）和当前宽度（最大宽度取决于卡而不是插槽，因此两个卡共享一个插槽时读作 x8）。
- 每块 GPU 的 `h2d_gbps`：pinned 内存的 host-to-device 拷贝速度，GB/s，多次 256 MiB 拷贝取最佳。

可选字段，由 `--community` 从同样三次 decode 请求采集（较早的行没有它们；`decode_tps` 保持它的含义，所以新旧行可比）：

- `decode_conv_tps`、`decode_struct_tps`、`decode_prose_tps`：那个 fixture 生成的 token 除以它的 decode 时间。`decode_tps` 仍是三个 fixture 的 token 之和除以它们 decode 时间之和（按 token 加权，不是这三者的平均）。
- `accept_conv_pct`、`accept_struct_pct`、`accept_prose_pct`：模型接受的草稿 token 除以它提出的草稿 token，以百分比计；以及 `draft_len_conv`、`draft_len_struct`、`draft_len_prose`：每个 decode 窗口提出的草稿 token 的平均数。模型没有 drafting 的 fixture 两者都留空。
- `engine_args`：预设传给引擎的参数，不含模型路径（最多 300 个字符）。

bench 按统一格式写这个文件。手动修改后，运行 `python3 tools/check_benchmarks.py --fix docs/community`；它会按统一格式重写这些文件并校验该文件夹。不带 `--fix` 的同一个检查器就是关卡：任何其他格式都会导致失败，所以在开 pull request 之前运行它。

一个设置一个运行：检查器拒绝两个行具有相同 submitter（ASCII 字母不分大小写比较）、model、quant、每块 GPU（名字、VRAM、功耗限制，按此顺序）、CPU、RAM 大小与系统的文件。两行中有一行缺少的字段算作匹配，所以字段出现之前的行仍然匹配。KV 格式不比较。要改动一次运行，改动它的文件（`--community` 自己会覆写它）；不要再加一个。

文件的位置说明它是哪次运行。文件夹是模型名字的 ASCII 小写（`qwen3.8-flash-next`），文件名是这次运行的 id，即把上面的设置按精确值计算 SHA-256 的前 12 个十六进制位：小写的 submitter、model、quant、CPU、RAM 大小、系统，以及每块 GPU 的名字、VRAM 与功耗限制。被哈希的文本是紧凑 JSON 数组 `[submitter, model, quant, cpu, ram_gib, os, [[gpu name, vram_gib, power_w], ...]]`，数字取整数，缺少的 CPU 为 `""`；`tools/check_benchmarks.py` 里的 `row_id` 把它写出来，`basalt-bench` 计算同样的 id。同一个 submitter 与同一设置总是给出同一个文件，所以新的运行覆写你自己的，而文件名里不持有用户名。检查器拒绝文件名或文件夹与其内容不匹配的文件。
