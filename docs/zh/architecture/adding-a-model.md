# 新增模型

[English](../../architecture/adding-a-model.md)

一个模型位于 `src/models/<arch>/` 和 `include/basalt/models/<arch>/`。共享代码绝不提它的名字
（`tools/check_model_layering.sh` 会检查这一点）。

## 模型要写什么

- 一个 adapter（`include/basalt/model/adapter.hpp`）：校验文件、描述文件、生成它的 `LoadedModel`、命名它的 token、
  pre-tokenizer 和 tool-call 形式。它由 `basalt::models::<arch>::make_adapter()` 提供，位于库 `model_<arch>`。
- 一个 `ModelSession`，带 `decode_window`、`prefill_chunk` 和它支持的状态调用。
  会话能从检查点恢复的模型要在 `running_state` 中列出它的运行状态（设备区域，顺序固定，外加一个主机端 head），
  并在 `running_restored` 中接收该 head；共享引擎通过页锁定块（`core/checkpoint_transfer.hpp`）复制它，
  自身绝不读取模型的内存。
  当一次读取从 `pos == 0` 开始时，缓存中只向前推进的状态（循环状态、卷积历史）必须重置：引擎每个槽位跨会话保留一个 session，
  而不保留检查点的模型得不到其他“会话开始”的信号（`ModelSession` 上没有 reset 钩子，而能把停驻会话带回来的两个调用——
  `running_state` 和 `save_cells`——正是这类模型会拒绝的；serve 把拒绝恢复当作丢弃恢复并从开头读取提示词的信号，
  `serve/session_engine.cpp` 中的 `restore_image`，所以 `pos == 0` 确实是新会话到达的位置）。跳过它不会损坏一个会话，
  只会损坏该槽位之后的每个会话，所以它表现为困惑度数字而不是崩溃（`glm5next`：从 `prefill_chunk` 和 `decode_window`
  都调用 `GlmCaches::reset`；`deepseek41` 在同一位置裁剪它的 op）。
  并非每个只向前推进的缓冲区都需要它，只有那些读取先于写入的才需要，因此要逐个判断：一个窗口到达的每个位置都会写入的缓存
  不可能提供过期行；按绝对位置键控、且每个窗口都会重写的交接也不会（`glm5next` 的 MLA latent 和 indexer pool，
  以及 drafter 在 `mtp_prev_*` 中保留的尾部，`mtp_keep_row` 按位置选择它，`mtp_rows` 在每个 drafting 窗口重写它）。
- `serve/models/` 里的一个方言：提示词渲染、输出解析、停止文本。

注册它只需要一个词：在 `BASALT_BUILTIN_MODELS`（`cmake/models.cmake`）中写上 id，它就会加入 `-DBASALT_MODELS`
（[构建](../building.md#building-only-some-models)）和 `src/models/builtin.cpp` 中的注册。模型在 `CMakeLists.txt` 中的一切
（它的库、kernel、测试和工具）都位于 `if(BASALT_MODEL_<ARCH>)` 下，因此不构建该模型的构建不会编译它的任何部分。

随后路由只需要一条配置条目。服务器里没有任何地方点名某个模型。

它在 [models.json](../../models/models.json) 中的条目声明它支持什么，名称是它注册表条目的名字（见下）：
`type`（`moe` 或 `dense`）、`maxContext`（训练长度）、`input`（`text`、`image`、`video`、`audio`）、`maxGpus`
（任何 `gpu-mode` 最多使用的卡数）、`expertsInRam`、`pack`（Hugging Face URL，或 `null`）以及 `guide`。

## 模型注册表

`src/models/registry_table.cpp` 是每一个受支持模型的唯一列表，`src/program/model_registry.cpp` 拿 pack 与它比对
并读出它的量化。pack 的显示名在任何地方都不被读取。表放在 `src/models/` 下，因为共享代码不得点名模型；它只是
数据，不管构建有没有它都列出每一个模型，所以单模型的构建读别的模型的 pack 也一样。新模型需要：

- 表中一行：社区各行所用的模型名、它的架构（`general.architecture`，以及转换后的 pack 保留源文件写法时的第二种
  拼写）、它 `gguf_kv` 的键前缀，以及形状指纹（层数、宽度与路由专家数，没有则为 `0`），都取自 release，由它的
  adapter 与 loader 核对。同一架构的两个模型以形状区分。不匹配任何一行的 pack 是 "Unknown"：什么都不猜。
- 模型不接受 int8 时社区各行传入的 KV 格式，写在同一行（如果有）。
- 量化什么都不写。它从 pack 的 tensor 格式读出：`experts.layout` 中路由专家 gate/up 类型里字节最多的那个，
  否则是量化稠密类型里字节最多的那个。新 tensor 类型只有当它的 ggml 名字与格式的通常写法不同时才需要在
  `format_label` 里有标签。
- `tests/program/model_registry_test.cpp` 中的一条测试条目（形状，以及任何新量化规则的一个用例）。
- `tools/check_benchmarks.py` 的 `MODELS` 里与 [models.json](../../models/models.json) 里的名字；两者任一与表
  不同，`tools/test_model_registry.py` 与 `tools/test_model_metadata.py` 就会失败。

用 `model_registry_test PACK` 核对一个真实的 pack，它打印读出的模型与量化。

## Fixture、标志与加载

- benchmark 的 token id 放在 `data/bench/<arch>`。质量用 [quality suite](../../precision/quality-suite.md) 对照 BF16 参考测量
  （`basalt-bench --quality REF.safetensors`；`--kld --kld-base FILE` 运行 wikitext KLD 关卡）。
- 标志：`parse_flag` 与 `finish_flags`。模型没有的标志就是正常的未知参数报错。token id 标志默认取 pack 的 token。
- 启动（`ModelAdapter::start`）分三步。模型的 `plan` 决定并分配一切，顺序取决于其大小计算依赖（先是权重，然后是从剩余内存
  确定大小的东西：缓存、层、peer 的提示词阶段），并把它读取的文件范围排进一个 `LoadPlan`（`basalt/core/loader.hpp`），
  其中包含由计划自身放置的字节副本（第二个 home、某个阶段的镜像）作为内存来源；此时尚未放置任何东西。启动过程把计划的字节
  宣布为唯一总量，在线程池上以一次无缓冲的过程放置它们（先绑定到显卡的范围，主卡随后其他卡，每段都通过小的页锁定暂存区流式传输；
  然后绑定到 RAM 的范围；那一个进度条会注明阶段和它自己的部分：`loading model weights: cuda0 3.1/12.5`、……、`ram`；
  每个目的地的份额由计划累加，结果行按它拆分总量：`loaded 76.8GiB 30.1s  cuda0=12.5GiB ram=64.3GiB`），然后调用模型的
  `attach`：需要字节已落地的部分（打包形式、检查、对 peer 显卡计时）以及 session（当其后没有任何东西按大小分配时）。
  如果缓存或层根据它们留下的内存确定自身大小，模型会在 `plan` 中创建 session。`core/ram_load` 分配并锁定 RAM 层：
  `plan` 分配它，过程在读入时给它页面，读取落地后（在 `attach` 中，或作为计划的一步 `LoadPlan::after_reads`，当过程从它复制时）
  锁定它，因此启动过程在字节到达前不占用 RAM；在此锁定之前确定大小的层会让该锁在其卡上映射的 VRAM 保持空闲
  （`pin_mapping_bytes`）；peer 的提示词阶段使用共享的 `core::PromptStage` 及其启动行（`basalt/core/prompt_stage.hpp`）。
- 对话：`save_cells` 与 `restore_cells` 给 RAM 层和磁盘层所需的东西。
- 多 GPU：`ModelAdapter::gpu_modes()` 声明每种 `gpu-mode` 最多使用几张卡（0：不运行；共享代码会在加载前拒绝它，
  并列出模型支持的模式）。模式是一个 hook 类，加载后的模型从它派生，就像批处理一样：`model::PeerHooks`
  （peer 持有什么、它的空间、模型如何处理共享分配）和 `model::SplitHooks`（每层需要什么、每张卡有什么；共享驱动按份额切割）。
  模型在其 `LoadRequest` 中接收 `GpuCards`，并写入启动行中每张卡的部分；它绝不为模式定价或选择切割。模型可以在
  给它的模式内为第二张卡的提示词份额定价——共享的 `peer_take` 价格，不是一个标志；布局门决定哪些层根本合格。
  专家散布在每一层的模型没有连续的 peer 块。用 `--diag-gpu-check` 和
  `tools/gpu_identity.py` 对单卡检查它（[多 GPU](../../architecture/multi-gpu.md)）。
- 一次穿过权重时的多个槽位：从 `model::BatchSession` 派生 session，写它的 hook 并运行批处理检查，见
  [批处理解码](../../architecture/batching.md#adding-batching-to-a-model)；然后从 KV pool 支撑缓存，并从 `ModelAdapter::pool_slots`
  返回槽位，见 [连续批处理](../../architecture/continuous.md#porting-a-model)。
- 有自己快路径的模型从 `serve::Runtime` 和 `serve::Request` 派生；见 `src/models/qwen4exp/`。
- 由 GDN 和门控注意力层组成的 dense 模型（Qwen3.5 系列）只需要把它的 pack 读入 `dense::Geometry` 和 `dense::Weights`
  （`include/basalt/dense/model.hpp`）：共享 dense 栈运行各层、drafter（MTP 层或 DFlash 2 block drafter）、图像和视频，
  并把 session 交给 session 引擎。见 `src/models/qwen35/`。
- Qwen 聊天模型使用共享的 pre-tokenizer、tool 形式和 token 名称（`basalt/program/qwen_forms.hpp`）以及共享 Qwen 方言
  （`serve/models/qwen.py`）。
- kernel：共享 kernel 留在 `src/kernels/`。每个新 kernel 都要有一致性测试和一条 microbench 行。
