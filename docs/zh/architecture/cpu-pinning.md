# CPU 固定

[English](../../architecture/cpu-pinning.md) — NUMA 一侧见 [numa](numa.md)。

每个 CPU 专家池工作线程拥有一个逻辑处理器，宿主线程拥有池保留的核心，引擎能放置的其余每个线程都运行在
一个不与任何工作线程共享核心的小集合上。内核让自旋的工作线程不互相偷占周期，让驱动与拷贝线程离开池
等待的核心。上游 Strata 在 16 个工作线程的机器上测过放任它们的代价：宿主线程被抢占的频率高 5x，
每层等待宿主标志的运行耗时 60-155 us 而不是 8。Basalt 在 0.1.0 停止了固定，没有记录原因；接缝保留了下来
（`platform::pin_thread_to_cpus`，Linux 与 Windows 两份实现），只有 hy4flash 的 L3 分组还在调用它。
这个设计把固定放回来，带上 Strata 的测量挣得的守卫。

## 接缝

`include/basalt/platform/cpu.hpp` 在 `pin_thread_to_cpus` 旁新增两个函数：

- `pin_current_thread(int cpu)`——把调用线程固定到一个逻辑处理器。Linux：经 `src/platform/affinity_linux.hpp`
  里已有的尺寸掩码助手对自身 `sched_setaffinity`。Windows：对自身 `SetThreadGroupAffinity`，cpu 不指名任何组
  或 OS 拒绝时为 false。
- `place_other_threads(cpus, worker_cpus)`——把进程中未标记有主的每个线程移到 `cpus`。Linux：遍历
  `/proc/self/task`，跳过有主的 tid 与已死的 tid，对其余 `pthread_setaffinity_np`。Windows：那里没有线程枚举，
  所以该实现不放置任何线程并返回 false；引擎创建的线程自行固定，驱动线程保持 OS 掩码。

所有权是接缝里的小登记簿：一个 tid 标记自己有主（池工作线程、宿主线程），扫描器从不移动有主的 tid，
当前掩码是某个属于工作线程的单一 CPU 的线程被放过——有人有意把它固定在那里。`restore()` 把每个被移动过的
线程放回第一次移动前的掩码。

## 池

工作线程在创建时、线程体内、第一次停放之前固定自己：工作线程 `i` 取 `topo_.worker_cores[i]`（构造器已用
`skip_first` 检测拓扑，所以 `host_core` 被保留、从不分配出去）。被拒绝的固定记一条 warn 行，工作线程不带
固定运行——即今天 `split_by_groups` 的行为。`set_active_workers` 保持线程如创建时，所以固定在其中存活；
非活跃工作线程保留它的核心，不认领任何东西。

宿主线程在引擎启动时、池构建之后，一次性把自己固定到 `topo_.host_core`：池的亲和解析指名保留的核心，
接着运行循环的那条线程认领它。除非宿主真的被放到那里，这个保留只是虚构：宿主自己在批次之间排空任务，
浮动的宿主会落到某个工作线程的核心上并抢占它。

启动时的顺序，这很重要：

1. 配置 `--aux-cpus`：集合在启动生成任何东西之前被解析并记下，所以自行固定的线程从第一条语句起就落在其上；
2. 池被构建；它的工作线程在创建时固定；
3. 宿主线程固定到 `host_core`，扫描再跑一次——它抓住启动时随池生成的东西，尤其是 CUDA 驱动的线程。

分组模式（`split_by_groups`，hy4flash 的 L3 组）在 `wait_parked` 之后重新固定工作线程，并胜过创建时的固定；
两者在一个批次里从不在同一条线程上争斗两次。共享池（拆分卡的第二层级）是一个池：它的工作线程只固定一次。

## 辅助 CPU

`--aux-cpus off|auto|LIST`，默认 `off`。

- `auto` 先取宿主核心的 SMT 兄弟线程，然后取没有任何工作线程、宿主也不在其上的物理核心的每一个 CPU。
  它从不取与某个工作线程共享核心的 CPU——那会偷走工作线程的周期。
- `LIST`（例如 `24,26,30-31`）照单接收，减去宿主与工作线程的 CPU，并限制在进程可运行的 CPU 内。
  进程不可使用的列表是解析错误。

少于 2 个 CPU 的集合——没有空闲，或只有一个兄弟线程——不被放置：单个 CPU 会把放到其上的每个线程串行化。
该功能什么都不做，并用一行说明。

引擎创建的线程在第一条语句里自行放置，按工作的分量划分：

- RAM 层拷贝线程与对话拷贝调用 `place_current_thread`——固定到集合的下一个 CPU，轮转；
- loader 的填充线程与 prefill 助手在池旁做重活（权重处理、量化、驱动池）：它们标记自己有主并浮动，
  从不被扫描——塞进小集合会把池正等待的工作串行化。

扫描在启动时、以及（对服务器）每个请求时抓住没人标记的东西——尤其是 CUDA 驱动的线程——于是驱动在运行
中途生成的线程最终也落在辅助集合上。

## 交互

- **容器与 cpuset**：`detect_cpu_topology` 已从进程自身的亲和掩码推导 `worker_cores`，所以受限进程只在
  它可运行的范围内固定。cgroup CPU 配额仍像今天一样约束工作线程数；配额与掩码同样被读取。
- **混合 CPU**：顺序（P 核、然后兄弟线程、然后 E 核，按 `--pool-affinity`）就是今天的样子；固定跟随该顺序，
  所以 `auto` 在混合机器上先固定快核心。
- **Windows**：工作线程与宿主的固定经 `SetThreadGroupAffinity` 工作；组术语里超过 64 的 cpu 指名它的组。
  扫描没有 Windows 实现，所以驱动线程在那里浮动——如实记录，不隐瞒。
- **诊断**：池的 dump 文件在每个工作线程的状态旁新增它固定的核心；服务器解析的引擎 stderr 行没有变化。

## 标志接线

`--aux-cpus` 与固定开关跟随既有链条：`options.hpp` 字段、`src/program/cli/arguments.cpp` 里的解析与校验
（two-if 链，错误经 `log::error` + 返回 2）、帮助条目、`include/basalt/model/adapter.hpp` 里的 `LoadRequest`
字段、每模型复制进 `ExpertTierSpec`、池构造器。`--list-flags`、`tools/test_bench_flags.py` 与服务器的标志
交叉检查自动接住新标志。启动决定行是普通日志行；服务器解析的 `auto flags:` 行保持它的形状。

## 测试与门槛

- 合成拓扑上的纯决定（`cgroup_cpu_quota(self, root)` 注入模式）：aux 推导——先宿主核心的兄弟线程，
  之后整个空闲核心，不与工作线程共享，没有空闲时为空；列表解析与限制。
- 真实机器，OS 拒绝处跳过（`pool_affinity_test` 模式）：构造后，每个工作线程的 `current_cpu()` 是它固定的
  核心；宿主在 `host_core` 上；`restore()` 把掩码带回。
- 池 parity 测试：`pool_native_test` 对串行参考的逐位比较在固定开启时运行——放置不改变任何算术，
  所以输出必须逐字节相同。
- 双路开发机上的 A/B（标注 GPU 功耗上限）：固定 off / on 与 aux off / auto 下的 decode tokens/s 与每层池等待。
  这些数字为默认值把关；贪心一致性是质量检查，因为 kernel 与归约顺序都不变。

在开发机上实测（4070 Super @ 220 W），每配置三轮 512 token：固定 on 为 146.9/157.6/154.5 tok/s，
off 为 151.3/160.4/129.6——在散布之内打平，因此固定保持默认开启，依据是上文的机制测量。散布本身就是
发现：on 配置的一次重跑（`--aux-cpus auto`，触发下限——此机器只有一个空闲 CPU）读出
117.7/129.2/122.4，而钉住内存的注册在相同启动之间摆动 8-24 s。任何一次运行都没有停顿或拒绝固定
的行；摆动的成因没有查明。消除这一摆动是 [numa](numa.md) 的工作。