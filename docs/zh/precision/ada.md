# Ada 的执行与验证

[English](../../precision/ada.md)

Adamant 的 Ada 实现尚处于开发早期。Linux sm_89 Release 构建已在 CUDA 13.0.88、GCC 14.3.1
和警告视为错误的条件下编译通过。运行时验证尚不完备；能编译并不能确立数值正确性。
[qwen38-flash-next.md](qwen38-flash-next.md) 及与其并列的页面中的上游测量结果不是 Adamant 的结果。

## Ampere（sm_86）

`include/basalt/cuda_target.hpp` 在 8.9 之外接受 compute capability 8.6；`CMAKE_CUDA_ARCHITECTURES`
接受 `86`、`89` 或 `86;89`（默认 `89`），其他值为配置错误。`gpu "auto"` 选择每一块可见的 Ada 或
Ampere 卡；显式指定的其他能力的卡会终止启动。任何 kernel 都不使用 FP8 或 FP4 tensor 指令
（NVFP4 走整数 MMQ），因此按设计没有任何 weight pack 或 KV 格式在 8.6 上被排除 —— MXFP8
专家 pack 除外：compute capability 低于 12.0 的每个构建都会在加载时拒绝它（见下表）。

Ampere 尚未经过验证。sm_86 与混合 `86;89` 构建可以编译（整棵树，警告视为错误）；
Ampere 硬件上仍未完成的有：

- 对照当前与 CPU 参考 kernel 的一致性测试。
- 针对 BF16 参考的 decode 路径 PPL/KLD（`basalt-bench --quality`）。
- `cp.async` copy 路径的 memcheck。
- 依 SM 数量设门槛的快速路径及其在更小卡上的回退。
- 8 GB 级卡的性能与默认调优。

## 执行改动

| 操作 | Adamant 实现 | 需要验证的数值后果 |
|---|---|---|
| MMQ prompt 专家 | 现有整数 MMA tile，不使用 programmatic dependent launch；保留全部已配置格式 | 不打算改动算术或 tile 选择。不假定跨设备相等。 |
| NVFP4 prompt 专家 | 所有 prompt 尺寸都走整数 MMQ，而非原生 FP4 tensor 指令 | 长 prompt 下激活改用 MMQ 的 q8_1 舍入，而不是 E2M1/UE4M3 舍入。这使数值相对上游的原生 FP4 路径发生变化。权重字节保持同一格式。 |
| 稠密 tensor-core 投影与 QSA 中段 | 本地异步 copy 搬运与受支持的整数 MMA 指令 | 必须对照参考实现比较缩放因子的施加与归约顺序，并测试 token 宽度不变性。 |
| 融合的超连接读取 | 用协作式异步 copy 取代 tensor-map 传输；hc8 存储与未融合实现保留 | copy/布局等价与算术不变只是设计意图，而非实测的逐位一致。选择这一读取而非未融合读取可能改变数值。 |
| 融合的 GDN 递推与归一化 | 一个 block 处理四组列，以本地共享内存交换代替分布式共享内存 | 每个 rank 的算术与 norm 部分和的顺序都设计为与参考一致。需要输出/状态一致性与同步性验证。独立的递推/归一化路径保留。 |
| 持久化 GDN 中段 | 不属于 Ada 实现；投影、递推和归一化作为独立 kernel 执行 | 路径选择与归约顺序可能与上游持久化路径不同。请评估质量，不要假定结果相同。 |
| 分阶段搬运的 GPU 专家行 | 用协作式异步 copy 与 block 屏障取代批量 copy 的完成屏障 | 权重字节与行点积算术设计为保持不变。请验证 stage 复用、尾部工作项与对等执行。 |
| 分组专家启动 | 用有序 stream 启动取代依赖启动 | 现有融合的 SwiGLU/q8_1 算术保留；请验证顺序与精确输出。 |
| 标量 CPU 量化器与激活一致性参考 | 主机编译禁用乘加收缩 | Q8_K 在整数舍入前先把乘积舍入到 fp32，与显式舍入的 SIMD 及 GPU kernel 一致。这会使标量量化相对依赖编译器收缩的构建发生变化；请验证精确的平局与极小激活。 |
| 权重预取 | 按缓存行预取取代批量预取 | 不打算改变模型算术。请独立剖析；不作任何速度主张。 |
| 原生 GR RMSNorm 权重预取 | 在支持的行宽下，先于原始输入归约加载 gamma 值，随后在输出遍使用；输入累加循环不变 | `native_gr_norm_parity` 与旧 kernel 逐位一致，并与双精度 CPU 参考比较。450 W 下的开发 A/B：2560 列，基线→预取 2.769→2.493 µs；4096 列，2.615→2.683 µs。结果随宽度变化；不作端到端速度主张。技术做法参考 NInfer Apache-2.0 提交 `9954867a`；未复制任何源码。 |
| 原生 MMQ 专家 gather 与输出 map | 每个原生专家组在其暂存槽位就绪后，由一次分组 gather 处理；identity 行的目标由专家边界推出，而不再依赖每次运行生成的 iota 缓冲 | 权重字节与 MMQ 算术不变。分组/单专家一致性测试通过；IQ4_XS 定向 memcheck 与 racecheck 报告零错误与零危险。一次针对部署包的 memcheck 完成了 511 token 的 prefill 并到达 verify capture，之后超时、未给出 sanitizer 摘要；该项未完成。 |
| 共享专家 gate/up MMVQ 成对启动 | 一次启动用相同的 Q8_1 输入处理两个同格式的 Q8_0 或 Q6_K 投影；每个输出使用现有精确布局的 MMVQ 行与归约代码 | CPU 参考与定向 GPU 一致性测试通过；最终二进制的部署包贪心检查在 3 个请求中共 900 token 通过。成对资格限制在 2–8 列、精确多列模式与共享 stream；其余调用仍走原启动方式。一次匹配的 450 W 开发 A/B 使用部署的 IQ4_XS pack，profile `c31d790a…`，7,461 个常驻槽位，CPU share 0.60，PCIe share 0.55，上下文 262144，int8 KV，spec 4，chunk 32768，seed 1：4096-token prefill 2777.34→2775.68 ms；decode 换算 152.396→153.537 ms，struct 232.277→234.923 ms，prose 152.182→152.530 ms；struct 验证窗口 17.197→17.003 ms，verify 14.096→13.905 ms（58.15→58.81 tokens/s）。这是一次包含若干小幅改动的开发配对；不能据此得出普遍加速。全模型 memcheck 未完成。因没有可用的 BF16 参考运行，BF16 质量对比尚未进行。 |
| decode 的专家未命中路径 | 设备规划的窗口（solo decode）把每个未命中送给 CPU 池；探测出的 PCIe 份额只约束 host 规划的窗口与层切分阶段，在那里低于全总线阈值时每个窗口按池的实测单专家成本对照链路速率给总线定价 | 放置改变哪些专家由池计算；CPU 与 GPU 的累加不同，数值可能随之一动。全总线阈值需要约 36 GB/s 的链路：Gen3 x16 主机（探测 10.3-11.7 GB/s）在 solo decode 中不做任何 PCIe 取数。 |
| GDN 门控投影 | sm_90 以下每个 tile 一个 block，按 rank 顺序把八个 K 切片累加进自己的共享部分和，再对 tile 的行施加门控；sm_90+ 保留 GP_S-rank 的 cluster 与按 rank 顺序的远程读取 | 两种形式都按 rank 顺序累加 fp32 切片部分和，且每切片的 MMA 序列不变，因此设计上逐位一致。`dense_ops_parity` 在 sm_89 上对照分离的 row-dot + gate 路径与双精度 CPU 参考通过。 |
| GDN decode 递推 | 批量窗口路径在所有目标上运行 split 形式——`dec_gdn_gates` 然后 `dec_gdn_rec_seg_split`。sm_90 以下 `dec_gdn_rec` 运行 `dec_gdn_rec_split` + `dec_gdn_rec_norm`，`dec_gdn_rec_seg` 让各分段在 block 内计算门控、随后归一化；此处必须提供 `a.o`（原始输出，按 y 的布局）。sm_90+ 保留融合的 cluster 形式 | 分派运行的是批量窗口的 split kernel 与 norm，与 cluster 形式的逐位一致性已由现有测试锁定；没有新的算术。`dec_gdn_parity`、`gdn_head_split_parity` 与 `gdn_seg_split_parity` 不再在 sm_90 以下跳过，会在 sm_89 上检查每一种形式。32 行的宽稠密窗口属于 sm_90；在其之下 kernel 按 16 行处理，`dec_gdn_parity` 的 32 行部分会跳过。 |
| 稠密 int8 行投影 | sm_90 以下不运行宽的 int8 行 kernel，因此 `dense_tc` 的列 tile 把 `dense_sk` 能接受的形状的每个 int8 行 tile 都路由到 `dense_sk` | 每个窗口宽度只有一种浮点顺序：一行的位不再依赖窗口——sm_89 上 mma tile 的顺序并不保证这一点（它与 `dense_sk` 的顺序不同，宽窗口的列因此与窄窗口分叉）。`dense_tc_parity` 在 sm_89 上逐位通过；`dense_sk` 不接受的形状在所有宽度下保留 mma tile。 |
| 中链融合窗口 | `mid_chain_init` 拒绝 compute capability 低于 9.0 的设备；那里 `mid_chain_supported` 为假，引擎运行未融合 kernel | 该 kernel 的 tensor map 与 TMA 流水线属于 sm_90；在此拒绝存在之前，Ada 上状态的 tensor-map 构建失败。没有引入 Adamant 未融合路径之外的算术。`mid_chain_parity` 与 hold 测试在 sm_90 以下跳过。 |
| NVFP4 与 MXFP8 分组 decode 专家 | 流式 kernel 是 sm_90+ 的 tensor-core 代码；在其之下 `native_expert_grouped` 对这些格式保留逐 tile 的整数 kernel | 逐 tile kernel 就是这些格式现有的整数路径，与上文 NVFP4 prompt 行同一设计。`native_grouped_parity` 在 sm_89 上报告零失败。 |
| MXFP8 专家 pack | 在加载时拒绝：compute capability 低于 12.0 时，gate/up 或 down 行为 MXFP8 的 pack 会以加载错误终止启动 | 上游的 MXFP8 prompt 产物是 FP8 block-scaled tensor-core 代码（Blackwell 的），没有可移植回退，因此该 pack 在 Ada 上永远不会加载。MXFP8 decode tile kernel 是可移植的，但没有 pack 能到达它们。 |
| NVFP4 稠密 prompt 产物 | `prefill/fp4_dense` 的入口在 compute capability 低于 12.0 时拒绝 | NVFP4 稠密产物没有可移植形式。引擎在 12.0 以下不会分派这些 kernel，因此该拒绝从引擎不可达。 |
| Q8_0 原生稠密 prompt 产物 | 12.0 以下 Q8_0 稠密权重反量化为 FP16 并经 cuBLAS 相乘 —— 即合并前 Adamant 运行的路径 | int8 tensor-core 产物及其 TMA 流水线属于 Blackwell；反量化路径就是合并前的数值，因此上述基线不受影响。`prefill/q8` 的分段产物若被到达会拒绝。 |
| NVFP4 KV 的 prompt attention | 12.0 以下不分派 v3 warp kernel，prompt attention 落到 decode attention 路径，后者原生读取 NVFP4 KV | warp kernel 用 `cvt.rn.f16x2.e2m1x2` 解码 E2M1 代码字节，那是 Blackwell 的指令；decode 路径的可移植整数解码读取同一份打包 KV，因此 NVFP4 KV pack 在 Ada 上仍能经另一 kernel 服务 prompt。 |

### 0.3.1 路径

- **混合 gate/up 层**（`experts.layout` v7：UD-IQ1_S 第 18 层是 IQ2_S gate 配 IQ2_XXS up）。每一半都由同一行代码按其
  自身格式解码；decode glue 与持久化对等 kernel 有混合构建，MMQ prompt 槽位按两种类型的整块补齐，CPU 层让每一半走
  其类型的行 kernel。设计为与统一 kernel 逐位一致；`mixed_gu_parity` 在 sm_89 上逐位通过。
- **对等 prompt 共享**（`prefill::PeerShare`）。第二张卡用与主卡相同的 MMQ 格式和相同的 q8_1 激活，从暂存的分组
  buffer 计算其专家的 prompt 行，再把行送回。设计为与主卡的行逐位一致；上游 `peer_share_parity` 检查 gather 的字节。
  `peer_share_parity` 与 `peer_experts_parity` 需要两张 GPU，单卡上跳过；未在 Ada 上测量。不携带 FP4 流式 chunk 回退，
  因此达到或超过 `stream_all_min()` 的 chunk 仍留在主卡。
- **glue 路径格式**（Q5_K/Q6_K gate/up 行、IQ4_XS gate/up 行、(IQ3_S|IQ4_XS)/Q8_0 对）。行点积与累加顺序相同，只融合
  启动；`dec_moe_parity --kq` 与 `native_grouped_parity --glue` 在 sm_89 上逐位通过。
- **批量 K/V 流式**（`kv_stream` 的分段 resolve，`--kv-resident` 配 `--batch`）。相同的行经分段游标读取；
  `kv_stream_parity` 在 sm_89 上通过。

在部署的 IQ4_XS pack 上，64 个贪心 token（prose ids、int8 KV、expert cache 700、swaps 0、单张 450 W 的 RTX 4090）在
合并前的构建与本构建之间逐位相同。

## prompt 显存与对等执行

整数 MMQ 会为所有路由行设置中间 buffer 的大小。因此，与原生 FP4 实现相比，大的 NVFP4
prompt chunk 可能需要多得多的暂存内存；自动拟合可能因此选择更小的 chunk。请用真实分配尺寸
和长 prompt 来验证，而不是从短样例外推。只有仅路由的 prompt chunk 会与对等卡共享；达到或超过
`stream_all_min()` 的 chunk 留在主卡上。对等独占流式与常规对等放置都需要在第二张卡上分别覆盖。

prompt 切分保留了它基于权重元数据、独立于已移除的执行 API 的 NVFP4 pack 资格检查。其继承
的成本模型与 chunk 阈值没有针对 Ada 上的整数 MMQ 标定过；切分的正确性与性能收益都尚未
确立。

## 对照 BF16 的质量（sm_89）

Ada 移植的第一个端到端质量测量，在合并后的构建（`main` 的 `ed0a70750`）上：部署的 IQ3_S pack
对照本地构建的 BF16 参考，经 `basalt-bench --quality`。

- **Pack：** `Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt` —— 原生 GGUF 专家块、无 `dense_i8`。
- **参考：** BF16 的 `Qwen/Qwen4-35B-A3B` 检查点（index sha256 `0e83dee4…e947`）在 vLLM
  `0.35.0rc1.dev443+g4fb7750de` 中，经[质量套件](quality-suite.md)的 417 个对话教师强制；
  瘦身后的 assistant 行文件持有 203,374 行（sha256 `978340ca…faf99`）。文件的元数据持有生成与
  抽取设置（bf16、96 GB CPU offload、triton MoE 后端、1e-6 处 top-256 截断）。
- **运行：** `basalt-bench --model <pack> --quality <ref> --quality-max-context 34000`；引擎其余
  全部取默认值 —— expert cache 0 槽位（无 VRAM 层；专家从主机内存流式读取）、fp16 KV、无常驻
  专家、默认 prefill、`--prompt-cache 0`、教师强制、不起草。一张 RTX 4070 Super、施加 220 W
  上限、PCIe Gen3 x16 主机（链路探测 10.3-11.7 GB/s）、Xeon E5-2680 v4（AVX-2 专家 kernel）；
  套件耗时 1490 s。
- **结果**（assistant 行、按对话 bootstrap 的误差棒）：

| KLD 均值 | 中位数 | p99 | 最大 | top-1 | PPL 比率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.121488 ± 0.005907 | 0.000804 | 1.919553 | 20.789546 | 91.67 ± 0.31% | 1.103119 ± 0.005278 |

  mean dp -3.62 ± 0.16%、RMS dp 15.14 ± 0.33%；PPL 1.2956 ± 0.0126，对照参考的 1.1745 ±
  0.0063。4,820,452 个参考 id 落在引擎 top-256 行之外、按行最小值界定（方法如此）。
- **状态：** 这是一个基线、不是门槛对比 —— 没有此前的构建对本参考被打分过，所以还不存在
  配对的"相同或更好"数字；后续改动对照本次运行配对（[配对模式](quality-suite.md)）。分布重度
  右尾（中位数 0.0008、p99 1.92、最大 20.8）：多数行近乎相同，少数行级联分叉。

### Unbound Q4_K_M pack

逐张量混合的 `Qwen4-35B-A3B-Unbound` Q4_K_M GGUF，用 `b1547016b` 的转换器打包：其专家类型
提升把第 0-9 层的 gate 与它们的 Q4_K down 移到 Q6_K、第 39 层的 gate 移到 Q8_0 —— 相对存储
字节是精度递增的，其余每个张量逐位相同 —— 并附上 DFlash2。引擎为 `d2d354617` 的源码；被打分
二进制的 stamp 读作 `a28c466362-dirty`，是它在那些提交捕获工作树之前构建时取的，此后引擎源码
再无改动。

- **运行：** 与上述基线相同的命令与参考；引擎其余全部取默认值。一张 RTX 4070 Super、施加
  220 W 上限、PCIe Gen3 x16 主机、Xeon E5-2680 v4（AVX-2 专家 kernel）；套件耗时 1690 s。
- **结果**（assistant 行、按对话 bootstrap 的误差棒）：

| KLD 均值 | 中位数 | p99 | 最大 | top-1 | PPL 比率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.136857 ± 0.005341 | 0.001531 | 1.947692 | 12.288059 | 91.86 ± 0.30% | 1.075819 ± 0.004555 |

  mean dp -1.84 ± 0.15%、RMS dp 15.26 ± 0.29%；PPL 1.2635 ± 0.0113，对照参考的 1.1745 ±
  0.0063。5,237,753 个参考 id 落在引擎 top-256 行之外。
- **状态：** 这是同一参考下的 pack 对 pack 比较、不是提升的配对 A/B —— 提升前的 pack 从未
  加载过。对照 IQ3_S 基线：PPL、dp 与 top-1 更好，尾部更好（最大 12.3 对 20.8），KLD 均值
  约 2σ 更差（0.1369 对 0.1215）—— KLD 均值由少数级联分叉的行主导，而两者是同一基座的不同
  量化。

## 所需证据

[贡献要求](../../../CONTRIBUTING.zh-CN.md)适用，尤其是每个新增或改动的 kernel 都需要的一致性
测试。现有 kernel 与 prompt 路径的一致性测试必须对照当前参考 kernel 和独立 CPU 参考通过，
包括非有限输出拒绝、模型几何、窗口宽度和 token 位置。

改动的 copy 与同步路径必须做内存、竞争、初始化和同步检查。资源与图捕获行为必须在目标 GPU
上验证，而不是由一次通过的主机测试推断。

移植完成要求针对 BF16 参考做 decode 路径的 PPL/KLD 与 top-1 一致率
（[方法](quality.md#bf16-参考基准)），外加 prefill/长上下文以及 MTP 开/关检查。报告结果时
请给出确切的模型与样例标识、固定的专家放置、参考的出处、配置，以及施加的 GPU 功率上限。
不要把短时质量样例当作对所有 prompt 路径的覆盖。

门槛尚未完成。kernel 一致性与内存、竞争、初始化、同步检查已在 sm_89 上通过，对照 BF16 参考
的端到端质量结果已在上文确立 —— 第一次全套件测量，尚没有对照本参考的配对合并前基线。
MTP 开/关检查与性能主张仍未完成。目前已取得的发展测量连同其功率上限与配置列在
[对比报告](../benchmarks/strata-comparison.md)。
