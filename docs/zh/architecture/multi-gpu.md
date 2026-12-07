# 多张 GPU

[English](../../architecture/multi-gpu.md)

一次运行如何使用多于一张卡，面向引擎贡献者。用户挑选卡与模式；共享代码放置工作并报告它；每个模型每种模式填一个小契约。
引擎从不在模式上定价或挑选，卡也绝不会在用户没有点名它时闲置。批处理以同样的方式构建（见[批处理解码](batching/index.md)）。
面向用户的一面是 [configuration/gpus.md](../configuration/gpus.md)。

## 设置

`gpu` 说哪些卡，`gpu-mode` 说它们一起做什么，`gpu-share` 说按什么比例。同样的三个名字也被 `basalt`、`basalt-bench` 和
`basalt-probe` 的标志（`--gpu`、`--gpu-mode`、`--gpu-share`）以及服务器配置的条目选项（`serve/config.py`
`MODEL_OPTIONS`）使用，所以配置里的每个模型设置它自己的。

| 设置 | 取值 | 默认 | 含义 |
| --- | --- | --- | --- |
| `gpu` | `0`、`0,1`、`1,0,2`、……、`all` | 仅 GPU 0，外加一条点名其他可见卡的警告 | 这些卡，按 `nvidia-smi` 的编号编号。列出的第一张是主卡。`all` 是按顺序的每一张可见卡，所以 GPU 0 是主卡。 |
| `gpu-mode` | `peer`、`split`、`tensor` | 无 | `gpu` 列出两张或更多卡时必需；只列一张时是错误。 |
| `gpu-share` | 正数，每张卡一个，如 `3,1` | 见[份额](#份额) | 按 `gpu` 顺序的相对份额；只列一张时是错误。 |

- **peer：**主卡运行每一层，其他卡帮忙：混合专家模型里的专家与提示词阶段，稠密模型里的提示词阶段。
- **split：**层按顺序在卡之间划分；每层的 KV 与状态留在它的卡上；切口跟随份额。
- **tensor：**每一层都跨卡拆分。保留：名字能被解析，`GpuModes::tensor` 存在，但没有模型运行它，也还没有它的钩子契约。

一次运行一个模式：带第三张卡上 peer 的 split 不存在。peer 模式内部，模型保留它们按操作的拆分（Flash-Next 的 head 与 GDN
拆分，跟随卡的带宽）和重叠的拆分期窗口；那些是模式的机制，不是共享层的一部分。

### 解析与拒绝

解析在 `program/gpu_select.cpp`，在任何 CUDA 调用之前。服务器用 `--gpu-plan` 向引擎要同样的检查（一行 JSON，带卡、模式与
份额；它带模型，所以模型的模式也被检查），所以配置错误在任何加载之前停下启动。`choose_gpus` 检查卡，`check_gpu_modes`
检查模型的 `gpu_modes()`；共享的分发与切割（`model/multi_gpu.cpp`）拒绝需要份额的东西。文本，按打印的样子（`gpu` 是照写的
设置，模型是它的注册表名）：

```
gpu "auto": expected a card number like 0, a list like 0,1 (the first is the main card), or all
gpu 0,1: GPU 0 is listed twice
gpu-mode "auto": expected peer, split or tensor
gpu-mode peer: gpu names one card (gpu "0"); a mode needs two or more
gpu-share: gpu names one card (gpu "0"); shares need two or more
gpu-mode split: Hy4-flash does not run it; it runs peer
gpu-mode tensor: Qwen3.8-27B does not run it (not built); it runs peer or split
gpu-mode peer: Hy4-flash takes at most 4 cards (the main card and 3 peers); gpu names 5
gpu-mode peer: GPU 1 (RTX 5060 Ti) would hold nothing: ...; use gpu 0
gpu-mode split: GPU 1 (RTX 5060 Ti) would hold nothing: its share ...
gpu 1,0: GPU 1 (RTX 4060 Ti) is sm_89; the main card must be sm_120
```

- 主卡必须是 sm_120。split 与 tensor 需要每张卡都是 sm_120。peer 也接受 `-DPEER_ADA=ON` 构建里的 sm_89 卡，且只对
  `GpuModes::peer_ada` 为 true 的模型（它的 peer kernel 属于那个构建为 sm_89 编译的那些）。
- `--vision` sidecar 也可以是更旧的卡，在编码器为它编译的构建里：像 peer 一样，它不运行任何模型层，所以主卡与每张 split
  和 tensor 卡保持 sm_120。
- 仍装不进它卡的部分被拒绝，带它的数字（它需要什么、空闲的是什么）和要调低的设置（`gpu-share`、`max-context` 或
  `max-running`）。已经装得下的 split 切口是每个字节的份额。没有 `gpu-share` 时，装不下的切口先把层移到有空间的卡上。
  会什么都没有的 peer 被拒绝，带 `use gpu 0`。
- `gpu` 没有点名的可见卡不是错误：`gpu` 未设置时每个模型在启动时警告一次，在 CLI、服务器和 bench 里：
  `GPU 1 (RTX 5060 Ti) unused; to use more cards set gpu (0,1 or all) and gpu-mode`。
- 配置里 `gpu` 与 `gpu-share` 可以是数字、列表或字符串；服务器转送 `--gpu-mode` 与 `--gpu-share`，旁边是一个收窄到选定卡
  的 `--gpu`（`CUDA_VISIBLE_DEVICES` 在任何 CUDA 调用之前被设为它们，所以引擎内部主卡是 CUDA 设备 0）。

### 启动行

加载前一行、加载后一行，每个模型相同：

```
gpus: peer; <name> (nvidia-smi 0) main, share <s0>; <name> (nvidia-smi 1) peer, share <s1> (bandwidth)
gpus: <name> dense, KV, <n> experts (<size>); <name> <n> experts (<size>), prompt layers <a>-<b>
```

标签说明份额来自哪里（`gpu-share`、`free VRAM`、`bandwidth`，或一无所知时的 `equal`）；peer 显示提示词阶段的份额，split
显示层的。第二行里每张卡的部分是模型的 `gpu_report(card)`；共享层打印它。单卡打印 `gpus: <name> (nvidia-smi 0)`。

## 份额

份额被归一化为总和 1，并在运行期间保持固定。`shares_for(cards, ShareUse)` 带着它们的来源返回它们。给出的 `gpu-share`
用于每种用途；否则默认取决于被划分的是什么：

| 模式、部分 | 份额划分什么 | 没有 `gpu-share` 时的默认 |
| --- | --- | --- |
| split | 每张卡的字节：它那些层的权重，加它们在上下文与槽位下的 KV 与状态，以及卡持有的与它的层无关的东西；切口是最接近份额的层边界。没有 `gpu-share` 时，装不下的部分把层移到有空间的卡上。有 `gpu-share` 时，装不下的部分被拒绝 | 启动时的空闲 VRAM |
| peer、专家 | 主卡之外的专家，按最热优先按份额分发给 peer；主卡总是最先装满 | peer 的空闲 VRAM |
| peer、提示词阶段 | 长提示词一个 chunk 的层：主卡读第一部分，每张阶段卡按份额读下一部分 | 内存带宽（慢卡不得拿走一个 chunk 层的大部分）；两张卡时切口随后按长读取显示的情况向主卡移动（`model::StageTuner`） |
| peer、主卡的热份额 | 只在给出 `gpu-share` 时（Flash-Next）：最热的专家按份额在主卡与 peer 之间交错 | 关：主卡保留最热的 |
| tensor | 每张卡的 head（保留） | 相等 |

## 共享层

| 部分 | 位置 |
| --- | --- |
| 解析 `gpu`、`gpu-mode`、`gpu-share`；`GpuMode`、`GpuModes` 与它们的拒绝；卡表；`CUDA_VISIBLE_DEVICES` 收窄；`--gpu-plan` JSON | `include/basalt/program/gpu_select.hpp`、`src/program/gpu_select.cpp` |
| `GpuCards`（主卡在前的卡、模式、份额、诊断切口）、`shares_for`、`split_cut`、`deal_experts`、`stage_cuts`、启动行 | `include/basalt/model/multi_gpu.hpp`、`src/model/multi_gpu.cpp` |
| peer 的驱动 | `include/basalt/model/peer_hooks.hpp` |
| split 的驱动 | `include/basalt/model/split_hooks.hpp`、`src/model/split_hooks.cpp` |
| 传输：每一对的 peer 访问、设备到设备或主机暂存的拷贝、链路探测 | `include/basalt/core/card_link.hpp` |
| 提示词阶段与 peer 专家存储 | `core/prompt_stage.hpp`、`core/peer_experts.hpp`、`core/expert_tier.cpp` |
| 一致性检查 | `include/basalt/model/gpu_check.hpp`、`--diag-gpu-check`、`tools/gpu_identity.py` |

流程对每个模型相同：解析并收窄卡；检查 `gpu_modes()`（不支持的模式，或多于模式接受的卡数，在加载前和 `--gpu-plan` 里被
拒绝）；模型声明它能划分什么，共享层分发或切割它（装得下的 split 切口被保留；没有 `gpu-share` 时，装不下的把层移到有空间
的卡上，仍装不下的部分带它的数字被拒绝）；模型的 `*_open` 放置它的部分；两条启动行打印。

### 模型声明什么

```cpp
// ModelAdapter (model/adapter.hpp): the most cards each mode takes, 0 = the model does not run it
virtual program::GpuModes gpu_modes() const = 0;   // {peer, split, tensor, peer_ada}
// LoadedModel: the hooks of each mode a model runs; null for a mode it does not
virtual PeerHooks* peer() const { return nullptr; }
// the card's part of the start line after the load; by default the peer hooks' report
virtual std::string gpu_report(int card) const;
```

运行 split 的模型派生 `SplitHooks` 并在它的加载期间自己调用 `split_open`；`gpu_modes()` 是让共享层拒绝模型没有的模式的东西，
所以每个模型都声明它，包括只运行单卡的模型（全零）。

### Peer

`PeerHooks`（`model/peer_hooks.hpp`）是模型所写钩子之上的驱动。`peer_open` 在每个 peer 上运行 `peer_card`，读取每个
`peer_room`，取 `peer_spec`，用 `deal_peers` 分发它（它拒绝会什么都没有的 peer），并用结果调用 `peer_place`；
`peer_report(card)` 是该卡在启动行里的部分。

| 钩子 | 契约 |
| --- | --- |
| `peer_card(card, device, err)` | 打开 peer 自己的缓冲，无论分发到什么（提示词份额的暂存、环形缓冲）。 |
| `peer_room(card)` | 每个 peer 打开后留给分发的字节。 |
| `peer_spec()` | 划分什么（`PeerSpec`）：`deal` 是 `None`、`Blocks` 或 `Experts`；`unit` 是每层的字节（`Blocks`）或按最热优先的每专家字节（`Experts`）；`block_most`；`reserve`（分发之外留空的）；`main_holds_all`；以及提示词阶段的 `stage_layers`/`stage_lo`（0：无）。 |
| `peer_place(placement, err)` | 接收 `PeerPlacement`：每张卡的层范围与专家数（blocks）、每个专家的拥有者与每张卡持有的数量和字节（experts）、阶段切口。 |
| `peer_main()` | 主卡在启动行里的部分。 |

`Blocks` 给每个 peer 一块连续的层，并在它每一层给同样数量的专家，按它的空间定大小（`core::policy::split_by_bytes`），
给出 `gpu-share` 时封顶在它的份额。`Experts` 一个一个分发，最热优先，每个给按它份额拥有最少的已打开 peer，peer 在第一个
不再装得下的专家处关闭（`deal_experts`）。阶段由 `stage_cuts` 在 `[stage_lo, stage_layers)` 上按带宽（或给出的）份额切割。
`peer_drop_stages()` 在阶段的缓冲结果表明装不下时清空它们。

### Split

`SplitHooks`（`model/split_hooks.hpp`）：`split_open` 用 `split_cut` 在模型的 `split_spec` 上切割层。切口是每个字节的份额。
没有 `gpu-share` 时，装不下的切口把层移到有空间的卡上；会什么都没有的卡，或它的部分仍装不下的卡，被拒绝。然后它调用
`split_place`。

| 钩子 | 契约 |
| --- | --- |
| `split_spec(cards)` | `SplitSpec`：每层它的权重加它在上下文与槽位下的 KV 与状态；每张卡持有的与它的层无关的东西（head、drafter、暂存）；每张卡在预留之外拥有的字节。 |
| `split_place(cut, devices, err)` | 卡 `i` 在 `devices[i]` 上运行层 `[cut.first[i], cut.first[i+1])`。 |
| `split_part(card)` | 该卡除了它的层之外在启动行里的部分；空：没有更多可说。 |

`split_report(card)` 把 `layers a-b` 前缀到模型的部分。切口是累计字节最接近每张卡字节的份额（含固定的）的层边界。没有
`gpu-share` 时，该切口装不下就把层移到有空间的卡上。`gpu-share` 与 `--diag-gpu-cut` 保持给出的样子，装不下的部分被拒绝。
保存的检查点不记录层放置。切口移动后恢复一个会按旧大小读取每张卡的 GDN 状态与 drafter 环形缓冲，所以那些字节被换掉。

### Tensor（保留）

没有模型运行 tensor，也不存在钩子类。预期的形状与其他相同：共享层解析 `tensor`，检查 `GpuModes::tensor`，模型侧的钩子
声明它为什么不能运行（或打开它）。

## 哪个模型运行什么

每种模式最多的卡数，来自每个 adapter 的 `gpu_modes()`。模型还带它的原因拒绝一个模式。

| 模型 | peer | split | tensor |
| --- | --- | --- | --- |
| Qwen3.8-Flash-Next | 4 卡：专家一个一个分发，以及提示词阶段 | 8 卡 | 拒绝 |
| DeepSeek-V4.1-Flash | 5 卡：专家按层块 | 2 卡 | 拒绝 |
| Hy4-flash | 4 卡：专家按层块 | 2 卡 | 拒绝 |
| ERNIE-5.5-Flash | 4 卡：专家按层块 | 2 卡 | 拒绝 |
| Qwen3.8-27B | 2 卡：一个提示词阶段；decode 留在主卡 | 8 卡 | 拒绝 |
| Inkling 2 Mini | 2 卡：从主卡溢出的专家，持有在 peer 上 | 2 卡 | 拒绝 |
| Gemma 4（仅单卡） | 拒绝 | 拒绝 | 拒绝 |
| GLM-5.3-Flash | 2 卡：专家按层块，在每个专家块里计算；无提示词份额 | 拒绝 | 拒绝 |

`peer_ada` 为 Flash-Next 与 GLM-5.3-Flash 设置。块分发模型（DeepSeek、Hy4、ERNIE、GLM）共享 `core::ExpertTier`，它就是
它们的 `PeerHooks`。Flash-Next 的 peer 是 `TierPeers`，split 是 `LayerSplit`（`src/models/qwen4exp/load`）；27B 的 `Loaded`
与 Inkling 的 `InklingModel` 派生两个钩子。

扩展时值得知道的模型特有 peer 行为：

- **Flash-Next** 在层 2..n 上取它的提示词阶段切口，且只在没有其他槽位解码时把一个部分拆成阶段；peer 取一个提示词 chunk
  至多 `kPeerSlowRows` 的仅路由行。`--diag-main-card-bits` 让另一张卡上的阶段计算主卡的位（kernel 规划里的它的 cuBLAS
  算法与主卡的 SM 数），所以 peer 或 split 可以对照单卡逐位比较。
- **27B** peer：提示词阶段在模型最后的层内读取（`stage_lo`）；会什么都没有的 peer（`--kv-resident`、上下文里没有足够长
  的提示词、没有它那些层的空间）被拒绝。split 把每层的 cell 与状态留在它的卡上。
- **Inkling** peer：溢出的专家只住在 peer 的 VRAM 上，主机副本只给 peer prefill arena 持有的那些层；`core::PeerExperts`
  在 decode 中与 CPU 池一起计算那些对，提示词层里有 peer 上一个对的行转到第二条 lane，它的部分和回来。

## 一致性

`model/gpu_check.hpp` 只经 session 接口把一个模式对照一个参考检查，所以它不点名模型，分两次运行，因为一个模式与它的参考
是两次加载。`basalt --tokens-file P --max-new N --diag-gpu-check --diag-gpu-trace T` 在一次 prefill 调用里读取提示词（长的
走模型的 chunk 与任何提示词阶段），然后 N 个贪心步，并把每一步的 logits 与挑选写入 T。同一命令在参考上加 `--diag-gpu-ref T`
喂入 T 的挑选（两个文本上无步）并比较：逐位步、贪心一致性、KLD（平均、最差）、top-1；只有逐位时退出 0。

- `tools/gpu_identity.py` 对每个 fixture 提示词经 serving 引擎比较贪心 token（`--ref-engine`：另一个构建）；`--logits`
  还逐位比较每个被接受行的 logits（Flash-Next）。它是 Flash-Next 的 serving 引擎提供的唯一检查。
- `--diag-gpu-same` 配 `gpu-mode split` 与 `--diag-gpu-cut L` 把一个 split 的每个部分都放到主卡上：模型装不进单卡时 split
  的逐位参考。
- `--diag-fixed-experts`（Flash-Next）固定专家放置以便运行一致：提示词的专家都在 GPU 上运行，窗口的校验器在 VRAM 里看不到
  任何专家。没有它时，一次 decode 的未命中专家在一次运行里在 CPU 池上、在另一次里在卡上运行。
- `--diag-tier-frozen`（块分发模型）为比较冻结 peer 的专家层。

| 模式、部分 | 参考 | 门槛 |
| --- | --- | --- |
| peer、提示词阶段（27B；Flash-Next 在 `--diag-main-card-bits` 下） | 同样的 chunk，每层都在主卡上，同样放置 | 逐位：KLD 0，top-1 100%，贪心相同 |
| peer、提示词阶段，Flash-Next 常规运行 | 单卡 | KLD 与 top-1 相同或更好 |
| peer、专家 | 每专家：它的行在主卡上 | 逐位行（每种专家格式一个 kernel 一致性测试） |
| peer、专家、整模型 | 同一模式且层冻结；单卡不是逐位的，它的溢出在 CPU 上运行 | 贪心相同；对照 BF16 基线的 decode 路径 KLD 与 top-1 相同或更好 |
| peer、Inkling | 单卡（CPU 专家） | KLD 与 top-1 相同或更好；peer 的行对同样的专家等于主卡的；每个溢出的专家都复制回来：逐位 |
| split | 模型在检查的上下文装得下的单卡；否则同一 split 的每部分都在一块 GPU 上（`--diag-gpu-same`） | 逐位：KLD 0，贪心相同 |
| tensor（保留） | 单卡 | KLD 与 top-1 相同或更好；部分和以不同的舍入相遇时不是逐位的 |

KLD 是经 decode 路径的 [wikitext KLD](../precision/quality.md)；首选的质量检查是
[quality suite](../../precision/quality-suite.md)。peer 的专家和对单卡的可以重排，这表现为舍入级的 KLD，不是 bug。

## 给模型添加一个模式

1. 声明 `gpu_modes()`（每种模式最多的卡数，没有的模式为 0；`peer_ada` 仅当 peer kernel 为 sm_89 构建时）。
2. 派生该模式的钩子并写上面的契约；卡计算什么留在模型里，分发、切割、份额、拒绝和启动行留给共享层。如果另一个模型已经
   分发同样的东西，复用它的驱动输入（`Blocks` 或 `Experts`）而不是新的分发。
3. 模型有 split 或对 peer 有额外的话时，覆写 `gpu_report`。
4. 用 `--diag-gpu-check` 对照上表里它的参考检查它，并用 `tools/gpu_identity.py` 经服务器检查。