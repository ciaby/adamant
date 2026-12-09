# NUMA 放置

[English](../../architecture/numa.md) — 线程固定一侧见 [cpu-pinning](cpu-pinning.md)。

在有两个或更多内存节点的机器上，引擎有意放置它的线程与 RAM 层内存，而不是让首次触碰决定。两个机制，
按把握排列：

- **显卡节点限制**——启动时进程把自己限制在显卡所在的节点，在任何线程与分配存在之前。两节点机器上默认
  开启，带守卫，`--numa-card off` 退出。上游 Strata 测过它：双路主机上带 CPU 专家的 decode，三轮读数为
  双节点默认的 1.11-1.18（他们的 RTX 5090 主机；上游的数字，不是我们的）。
- **NUMA 拆分**——`--numa-split on`，默认 off。池的工作线程分成每节点一个切片，每个切片计算每个专家的
  一个行范围，RAM 层的内存按切片放置，于是切片读它自己的节点。选择性开启，因为 Strata 自己的 bench 记录
  它在一张双路机器上获胜、在另一张上失利。

内核的自动 NUMA 均衡在这里不调优（没有 `MPOL_LOCAL`、没有 `numa_balancing` 接缝）。这是有意的排除：
RAM 层的页一旦落地就被驱动注册或锁定，这使它们不可迁移、对均衡扫描器不可见，而固定的读取者保持它们的
访问本地，所以残余风险局限于注册前的加载窗口。

## 检测

`src/platform/` 里的新接缝，各有 Linux 与 Windows 实现和供测试的注入根（`cgroup_cpu_quota(self, root)`
模式）：

- `numa_node_count(root)`——Linux：`/sys/devices/system/node` 下 `cpulist` 含数字的 `node<digits>` 条目；
  仅有内存的节点（CXL 之类）不计入。Windows：`GetNumaHighestNodeNumber` + 1。
- `cpu_numa_node(cpu)`——Linux：cpu 的 sysfs 条目下的 `nodeM` 文件夹。Windows：跨组
  `GetLogicalProcessorInformationEx(RelationNumaNode)`，cpu 按其他地方的同样方式命名为 `group * 64 + index`。
  （Strata 记录 `GetNumaNodeProcessorMaskEx` 在某个 Windows 构建上误报；`RelationNumaNode` 遍历是实现。）
- 显卡的节点——引擎为 host-VMM 路径已经读取的 CUDA host-NUMA id（`CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID`、
  `src/core/vmm.cpp`），在 Linux 上与显卡的 sysfs `numa_node` 交叉核对。

决定本身是这些答案的纯函数——无线程、无全局——所以测试喂给它们一台虚构机器（伪造的 sysfs 树、mock 核心
列表），断言计划与拒绝文本。

## 显卡节点限制

启动时，在池、宿主线程与助手线程之前，引擎把进程限制到显卡的节点。只有每个条件都成立时它才运行；
否则什么都不变，启动行说明哪一个失败了：

- Linux；
- 两个或更多带 CPU 的节点，且进程的 CPU 跨多于一个节点——`taskset`、`numactl` 或 cpuset 限制被保留，
  绝不放宽；
- 运行使用的每张卡报告同一个已知节点；
- 该节点有足够空闲内存容纳引擎在线程落座后分配的钉住宿主缓冲（K/V 宿主拷贝与暂存缓冲，按完整上下文计，
  即使一部分留在 VRAM）；
- 没有要求手动放置（带列表的 `--aux-cpus`，或 `--numa-split on`）；
- CPU 不是混合架构；
- 池仅凭该节点保持它的工作线程数：`--pool-workers N` 时，该节点有 N + 1 个物理核心；cgroup 配额同样
  约束计数并被保留。

限制是启动时对调用线程的进程掩码 `sched_setaffinity`。下游一切由此而来：`detect_cpu_topology` 读进程
自身的掩码，所以池按该节点的核心定大小；loader 的填充线程在该节点上首次触碰 RAM 层；工作线程本地读取。
单节点机器只读节点文件夹，其他什么都不读，行为与之前完全一致——包括首 token logits。

## NUMA 拆分

`--numa-split on`，在池构建时决定一次、任何工作线程启动之前，从不修订。它抑制显卡节点限制（两者想要
相反的掩码）。决定在以下情况连同原因拒绝：

- 少于两个线程，或线程跨的节点不是恰好两个；
- 池的线程未固定（切片在浮动的线程上没有意义）；
- 切片不均衡——线程数不足对方一半的切片会成为每个批次的掉队者（`min * 2 >= max`）；
- RAM 层在它的槽位之间移动专家：Adamant 的 LRU 提升把专家的字节经 RAM 拷贝，而拆分需要固定槽位
  （Strata 出于同样的原因拒绝它的 exchange-rotate）。模型的 RAM 层有提升时 v1 拒绝拆分；把提升保持在
  一个切片内是之后的决定。

### 工作划分

行被划分，专家不是：每个切片计算每个专家，取它的不同行范围。`n` 个切片中的第 `k` 个取每个专家的
gate/up 与 down 工作的行 `[per * k / n, per * (k + 1) / n)`，其中 `per` 是该批次对该切片的任务数。
任务几何保持池今天的样：四分之一尺寸的尾巴部分让先完成者领取短工作，每专家的 gate/up、量化、down
依赖经现有的 `fused_` 计数器——两个切片的部分都在同一个批次里，所以每专家就绪标志跨切片不变地工作。

每个切片得到它自己的认领头：一个 `alignas(64)` 块，带池现有的打包
`epoch << 32 | njobs << 16 | index` 字与同样的带 epoch 标记的 CAS（分组模式的 `ghead_`/`claim_from`
是现成可用的模式）。一个批次连同它的 epoch 存储每个切片头，并不碰共享头；工作线程先认领自己的切片，再认领
共享头——epoch 标记使错误一族的认领失败，所以工作线程不读取模式。停放与 done 按切片计数，并为
`wait_parked` 与 `wait_done` 求和；诊断 dump 与两条停顿消息都带按切片的计数器，pool-phases 行新增
每个切片的耗时。

分组 L3 模式与拆分不同时运行：分组模式按 L3 组重新固定工作线程，那是同一批线程的另一种划分。

### 内存放置

Linux，且仅在拆分运行时。开启放置时 RAM 层的 span 不带大页分配：2 MiB 大页整体属于令它缺页的节点，
而各切片的字节范围共享页，所以大页会把多个切片放到同一个触碰者的节点上。TODO：2 MiB 对齐的角色填充——把每个
专家的各角色偏移垫齐，使没有大页横跨切片——可让拆分保留大页；它改变 span 几何，包括 v8 紧凑路径，只在测量
之后才采纳。页随后由首次触碰放置，
而非 `mbind`：绑定约 10 万个范围会把 arena 切成多于 `vm.max_map_count` 允许的 VMA，而 Strata 的测量是
首次触碰按运行粒度跟随触碰它的线程：

1. 每个切片一个助手线程，各自固定到它切片的第一个核心，在 loader 写入之前为它切片的页范围缺页
   （每 4 KiB 页一字节）；
2. loader 的填充线程把 pack 字节拷进已常驻的页——拷进常驻页的拷贝从不迁移它；
3. 常规注册（`cudaHostRegister`，或锁定回退）随后把页钉在它们所在处，这冻结了放置：注册并锁定的页
   不可迁移，均衡扫描器跳过它们。

注册后引擎用 `move_pages` 查询按切片采样页，并记录每个节点的份额；在目标节点上低于 95% 时，它记录
拆分带着远程读取运行，附上它能看到的成因（paced 循环提前停止、注册被拒绝、某个触碰者的固定失败）。

### 定大小

拆分开启时，RAM 层定大小所依据的空闲 RAM 数字按节点取：最小节点的 `MemFree`（来自
`/sys/devices/system/node/nodeN/meminfo`）乘以节点数，以全局数字为上界——均匀散布会找到的那个。
它只调低这个数字；从不拒绝，也从不封顶。

### Windows

host-VMM 分配路径已经把宿主内存放在当前适配器的 host NUMA 节点上（`CU_MEM_LOCATION_TYPE_HOST_NUMA`），
所以那里的分配今天是节点感知的。检测接缝有 Windows 实现（`RelationNumaNode`），但拆分与限制只在
Linux 上测过；在 Windows 上拆分保持关闭，直到有人在那里测量它。

## 顺序

1. 显卡节点限制（它运行时）——在任何线程存在之前；
2. 池被构建；拆分决定发生在它的构造器里；
3. 宿主线程固定（[cpu-pinning](cpu-pinning.md)）；
4. 辅助 CPU 配置并扫描；
5. RAM 层内存放置读取池的实时拆分计划——池在 RAM 层之前构建，如今天一样。

## 标志接线

`--numa-card auto|off`（默认 `auto`）与 `--numa-split off|on`（默认 `off`）跟随与 `--aux-cpus` 相同的
链条（见 [cpu-pinning](cpu-pinning.md)）：options 字段、解析器与校验、帮助、`LoadRequest`、
`ExpertTierSpec`、池构造器。决定行是普通日志行——限制运行时一行带输入与决定，一行带拆分的计划或它的
拒绝——服务器解析的 `auto flags:` 行保持它的形状。

## 测试与门槛

- 虚构机器上的纯决定：节点计数（仅有内存的节点跳过）、限制的条件矩阵带每条拒绝文本、拆分的拒绝矩阵
  （一个节点、三个节点、不均衡、未固定、提升活跃）、定大小算术。
- 拆分下的池 parity 测试：`pool_native_test` 对串行参考的逐位比较，带拆分的测试模式（切片 `j % 2`、
  无内存放置）——相同的行、相同的算术、逐字节相同的输出。
- 经注入的 sysfs 根的一台虚构双节点机器：拆分运行，off 开关获胜，带拆分代码存在时单节点机器的工作线程数
  与核心不变。
- 真实机器、单节点：每一日志行与每个输出都与拆分代码不存在时相同。
- 双路开发机上的 A/B（标注 GPU 功耗上限）：限制 off / on 与拆分 off / on 下的 decode tokens/s 与每层池
  时间。这些数字为默认值把关；贪心一致性是质量检查，因为 kernel 与归约顺序都不变——如果数值有任何移动，
  配对的 PPL/KLD 运行决定。