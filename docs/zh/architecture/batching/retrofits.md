# 适配改造

[English](../../../architecture/batching/retrofits.md)

每个模型如何坐在[批处理解码](index.md)驱动上：它的状态、读取它的 kernel、它的上限和它的各 session 共享什么。

### Inkling 2 Mini

- **状态：**每次 visit（48 次层应用，循环的核心三次）一个 `VisitCache`：K/V（滑层上是窗口环形缓冲，全注意力层上每位置一个
  cell）和四个卷积环形缓冲（key 与 value 输入、attention 输出、专家的和），全部按位置索引。块 attention 的 mix、循环控制器
  和消息住在一次前向之内：没有状态。DSpark drafter 的上下文按 session。
- **读取状态的 kernel：**attention 的准备（key 与 value 卷积、缓存与环形缓冲写入）、attention 本身、`post_attn`（attention
  输出的卷积）、`moe_finish`（专家的和的卷积），以及 `mix_norm` 对更旧 cell 的 L2 预读。每个接收一个段表（它参数里的
  `Segments`：每段它的第一行和它的缓存）；没有段表（n = 0）时该调用是一个会话的。
- **融合的小窗口 attention**（1 到 3 行，一个 cluster kernel）仍只用于单独运行；批处理取准备、拆分与合并 kernel，它们给出
  相同的位。
- **上限：**320 行（`kBatchRows`；20 槽位以下每槽位 16）与 64 槽位，一个窗口持有的段（`kWindowSegsMax`）。
- **在驱动上：**`batch_stage` 暂存每一行的 token 与位置，`batch_forward` 用每个段的缓存运行各 visit，然后 head 对每一行写入
  共享的批 logits，并从它在共享 tap 的行提交每个 session 的 drafter 上下文；`batch_take` 把一个段的 head 行复制进它 session
  的 logits；`batch_draw` 用 session 自己的 sampler 采样进它 pinned 的挑选。专家在 CPU 上时，`batch_stage` 取 CPU 专家的
  接纳，`batch_end` 在驱动同步时放弃它，扣住被 CPU 专家中止打断的窗口。
- **共享：**前向的行缓冲与专家暂存、提示词路径（它的 chunk 缓冲）和 drafter 的 tap。

### Hy4-flash

- **状态：**每个稀疏层的 MLA latent 行与 indexer 的池化键（每 4 个位置一个）、滑窗环形缓冲、indexer 对最后位置的行、Engram
  历史（会话自己的 token）、DFly2 drafter 的 tap、sampler 与 logits。超连接无状态。
- **kernel：**它们已经按行接收一个位置（`mla_query`、`mla_attend` 的行跨度）；只有缓存的基址按会话。批处理把每个段的缓存
  写入、attention 与 indexer（环形缓冲行、池化键、选择）作为它自己的行在它自己状态上的一次启动运行；其他每次启动取每一行。
  Engram 的查找在主机上读取每行自己的历史。
- **在驱动上：**`batch_captured` 为 false：主机等待 router 的 id，并把每层的专家放在该层三个 graph 之间。graph 不持有
  session 状态（按段的启动在它们之间运行），所以它们是卡的，按行桶键控。持有图片旋转表的 session 的 `batch_ready` 为 false。
- **上限：**64 行（8 槽位以下每槽位 8）；比 session 自己的（8）更宽的窗口向专家层一次性索取它所有的行。层冻结时，每一行的
  挑选与 logits 等于它单独窗口的。
- **检查：**两者都在层冻结且大小钉住时（`--diag-tier-frozen --expert-cache N`）：每个运行中的槽位花 VRAM，所以未钉住的层在
  更多槽位时持有更少的专家；冻结的层从不把它的槽位给增长的缓存（卡无法支撑的槽位等待空间）。serve 检查在一张卡上运行：
  有第二张卡时，一个提示词的专家按实测速率在卡之间拆分，所以两次引擎启动可能不同（逐个时也一样）；两张卡上一起也等于单独。
- **专家：**一个为每个 session 共享的层。多数 decode 时间花在总线与 RAM 里的专家上，所以 [MoE 注意事项](identity.md#moe-注意事项)
  决定更多行是否划算。

### DeepSeek-V4.1-Flash

- **状态：**窗口环形缓冲、kv-source 层的压缩 KV 行与索引键，以及压缩器的部分组状态（`st_kv`、`st_sc`）：依赖顺序，所以一个
  段的行按顺序更新它自己的状态，像一个递推。Engram 同 Hy4。
- **kernel：**压缩器与 indexer 像 GDN 一样接收段（`dec_gdn_rec_seg`：每个段从它自己的状态）；窗口与压缩 attention 接收按段
  的缓存。
- **在驱动上：**session 派生 `BatchSession`，`batch_rows` 每槽位 8（decode 窗口的 `kMaxT`）至多 64（`kMaxRows`），
  `batch_captured` false（主机逐层放置专家，所以前向每个窗口直接运行）。每段：经该 session 自己 op 的 attention（缓存、
  环形缓冲、压缩器状态：与它那么多行的单独窗口相同的调用）、Engram 读取与投影、DSpark 特征行。每一行：mix、norm、router、
  共享与路由专家以及 head。`draft_batch` 逐个运行每个 session 的 DSpark 块（一个共享 drafter），并为 `draft_end` 保留它的草稿。
- **专家：**多数机器上主要在 RAM 和文件里。多数专家在 RAM 时，批处理比逐个运行窗口更慢（[MoE 注意事项](identity.md#moe-注意事项)）：
  一个批的行触及更广的 RAM 专家并集，且 8 槽位以上 64 行的上限裁剪每个槽位的草稿。这是硬件的局限，为一条批处理路径而接受。
  单槽位运行它的单独窗口，同样的代码，所以不变。

### Qwen3.8-Flash-Next

- **状态：**每个槽位一个像单独 session 那样划出的 session 状态（单卡上槽位 0 就是单独 session）：GDN 递推与卷积历史、QSA 层
  的 INT8 K/V（弹性：按需从专家缓存尾部支撑出的 cell）与 indexer 的尾部和池化行，以及 PLE 历史。drafter 的 K/V 是 drafter
  对该槽位的存储。
- **kernel：**校验器的批处理窗口（`Verifier::run_slot_segs`）在多个槽位它们自己的状态上运行段，每行数一个 graph；一个段的行
  是它槽位的窗口。
- **在驱动上：**一个槽位是一个 `QfnSlotSession`（`serve/slot_session.cpp`），`batch_captured` false（主机服务每层的 CPU
  专家）。`batch_forward` 在校验器上运行窗口，校验器用它槽位的采样抽取每一行，`batch_draw` 交回挑选。一个窗口保留的行在
  `decode_kept` 提交，草稿跟随时在草稿旁。`draft_batch` 运行每个继续的槽位的草稿链，由它自己的长度规则停止（`own_window`，
  所以窗口取 max-min 公平份额）；当窗口的行数与槽位数一样多时，最可能用草稿的槽位制作草稿，其余的只推进它们的草稿 K/V。
  轮与轮之间，运行时支撑每个槽位的下一批 cell（cell 在等待旁边提示词读取的槽位缺席本轮，`slot_ready`）并步进自适应层。
  运行时自己的 serving（提示词切分、对等层、会话缓存、单独循环）仍是它自己的。
- **上限：**每槽位 8 行（`kVerifySegMaxT`），主机规划一个窗口的专家处至多 64（`kVerifyHostMaxT`），每个专家都常驻时 256
  （`kVerifyMaxT`）。`--max-running 1` 配 `--kv int8` 是一个槽位（批一致性工具的参考）。
- **检查：**`--diag-batch-check` 在 serving 引擎里运行，槽位在那里存在；一个槽位经它自己的窗口读取检查的提示词。
- **行不变性：**一个窗口的 CPU 专家按窗口的行数取 kernel，所以它的专家在 RAM 时，一行的位可能取决于其他行。单独窗口对同样
  的窗口批处理逐位一致（批检查）；在其他槽位旁解码的槽位可能只有它的 token 分叉。
- **门槛：**没有任何槽位数慢于 Flash-Next 自己的轮，用 int8 KV、钉住的专家缓存和自适应层测量，在 bench fixture 上逐个
  （A/B 顺序交替）。结果在基准页上。
