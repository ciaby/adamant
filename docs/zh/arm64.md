# Arm64 与集成 Blackwell GPU

[English](../arm64.md)

Basalt 为带 compute capability 12.1 的集成 Blackwell GPU 的 Arm64 构建：Linux 上是 DGX Spark 的 GB10 及基于它构建的机器；
Windows on Arm 上是 RTX Spark 笔记本的 N1X。一个构建对应一种 CPU 架构和一个 compute capability。x86-64 配 12.0 是默认，
在[平台](platforms.md)中说明。

## 构建

每个 release 都带一个 `linux-arm64` 与一个 `windows-arm64` 归档，都为 12.1 构建（[发布归档](platforms.md#发布归档)）；从源码构建：

Linux 需要 CUDA 13、GCC 13+、CMake 3.24+ 和 Ninja，与 x86 上一样。

```sh
export CUDACXX=/usr/local/cuda/bin/nvcc
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -LE avx512 -j 8 --output-on-failure
```

`-DBASALT_MODELS="inkling2;qwen4exp"` 只构建点名的模型，首次构建快得多；`all` 构建每个模型。

`CUDACXX` 指向工具包自己的 `nvcc`：发行版 CUDA 软件包的 `nvcc` 可能在系统 glibc 的 `math-vector.h` 中一个 SVE 声明上停下。
CMake 从机器认出 Arm64 并在那里把架构默认为 121，所以 `-DCMAKE_CUDA_ARCHITECTURES=121` 只是把它说出来。在 Arm64 主机上
`-DCMAKE_CUDA_ARCHITECTURES=120` 为独立卡构建。一个二进制只持有一种能力的代码，并在启动时拒绝另一种能力的卡。

需要 GPU 的测试在机器上按 x86 上的同样方式运行。x86 kernel 的 AVX 测试与 bench 不在 Arm64 上构建。

### Windows on Arm

需要 CUDA 13.4 或更新（CUDA 对 Windows on Arm 的支持从 13.4 开始，它的 `windows-arm64` 软件包从 13.4.1 开始；
13.5 与 MSVC 19.52 已测试），以及带 Arm64 编译器的 MSVC 工具链。从一个 Arm64 developer 命令提示符出发，或在
`vcvarsarm64.bat` 之后，照[在 Windows 上构建](platforms.md#在-windows-上构建)：

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=121 -DBASALT_MODELS=all -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -LE avx512 -j 8 --output-on-failure
```

在 Windows 上正是命令提示符选择架构：x64 提示符构建出 x86-64 二进制，它随后在启动时拒绝这个 GPU。NEON kernel 在 MSVC 下
与在 GCC 下是同样的源码，CMake 自己找到工具包的 `lib/arm64` import 库。用 Arm64 的 Python 服务。

## Arm64 构建改变了什么

- **CPU kernel 是 NEON。**pack 用到的每种格式的点积与激活量化器都由 llama.cpp 的 Arm 代码生成
  （`tools/port/extract_ggml_neon.py`），NVFP4、MXFP8 和 Q2_0 行是 Basalt 自己的，视觉编码器的 CPU 乘积按 AVX2 文件的顺序
  折叠它的 lane。它们需要 Armv8.2 点积：GCC 与 Clang 传入 `-march=armv8.2-a+dotprod`，MSVC 没有这样的开关，所以它的
  关卡是分派已经在查询的运行时段检测（`cpu_has_arm_dotprod`）。
- **没有源码没有要求的融合乘加。**构建设置 `-ffp-contract=off`，所以标量参考按它在 x86 上的方式舍入；kernel 要求它们想要的
  FMA。MSVC 自身不做任何收缩，不需要开关。
- **内存序。**x86 保持加载与存储按序；Arm64 不。平台层（`compiler.hpp`）有 `store_fence`、`load_fence`、`prefetch` 和
  `cpu_relax`（`isb`）；轮询 GPU 或其他线程写入的一个字的主机线程，在读取该字覆盖的内容之前先取一个 load fence，而发布的一方
  先取一个 store fence。
- **同步拷贝。**在集成 GPU 上，来自可分页内存的 `cudaMemcpy` 可能在字节到达设备之前就返回，所以引擎的每个同步拷贝都经过
  `core/device_copy.hpp`，它在之后同步默认 stream。

## 内存

CPU 与 GPU 共享一个内存池。GB10 的驱动把系统的空闲内存（MemFree）报告为 GPU 的空闲内存，所以页缓存算作已用：在一次大下载或
文件读取之后不久，它可能报告系统可用量中的一小部分。它的分配按需把页缓存拿回来，所以在 NVML 不给这张卡大小时，规划器把
集成 GPU 的空闲内存读作主机的可用 RAM（`core/gpu_mem_info.hpp`），至多是池的总量：Linux 上是 `MemAvailable`，Windows 上是
`GlobalMemoryStatusEx`，它把文件缓存排除在它所称的可用量之外，因此给出的是 OS 计算的余地，而不是分配能经逐出赢回的余地。
NVML 确实报告大小时，每个数字至多是 NVML 的，主机的数字只是被记录。启动时 Basalt 为每张集成卡记录一行，把驱动自己的数字
放在主机的数字旁边：

```
basalt: gpu 0 is integrated: cudaMemGetInfo <free> MiB free of <total> MiB; host RAM <avail> MiB available of <total> MiB; --vram-reserve-mib <n>
```

规划器从可用量确定权重与缓存的大小，并把预留保持在它之外。RAM 层持有的任何东西都出自同一个池，所以 `--vram-reserve-mib` 与
`--ram-reserve-mib` 合起来就是留给系统其余部分的空间。预留没有集成 GPU 的默认值：把它设为操作系统和机器上其他任何东西需要的量
（几 GiB）。

在 Windows 下，GPU 有它自己的内存：在 NVIDIA 控制面板中设定大小的 carve-out（专用划分），Windows 看不到它；更大的 carve-out 在
GPU 上持有更多专家，留给 Windows 更少的 RAM。`cudaMemGetInfo` 把一个 Windows RAM 的共享段加进 carve-out，并不计入虚拟内存 API
映射的内容（弹性 KV、分段专家缓存），所以规划器把每个数字读作至多 NVML 的，NVML 只计 carve-out。这个 GPU 没有 DXGI non-local
预算：主机注册取驱动授予的量，与 Linux 上一样。

## 基准

NVML 对集成 GPU 读出得很少：Linux 上只有它的名字，没有内存大小、功耗限制或 PCIe 链路。`basalt-bench --hardware` 把这样的卡
显示为 `integrated`，Arm CPU 按它的核心类型从 `/proc/cpuinfo` 命名（`10x Cortex-A725 + 10x Cortex-X925`）；Windows 则从注册表
命名它（`NVIDIA RTX Spark N1X, 20 cores`）。一个 `--community` 行把机器的内存记录为 GPU 的，并从 `--power-label W` 取它的功耗，
集成 GPU 上该标志是必需的（SoC 的限制是系统的，不是 GPU 的），在独立卡旁边则拒绝它。

## 质量

GPU kernel 是独立卡的，为 12.1 编译，给出与那张卡上相同的输出。NEON 专家 kernel 的求和顺序与 AVX-512 的不同，所以 CPU 专家
与 x86 构建不是位相同的。

## 限制

- Windows on Arm 没有发布归档，其质量未测量。`basalt-bench --community` 在那里不写行：NVML 给出 N1X 的内存大小，所以 bench
  把它当作独立卡——它的功耗限制 NVML 读不到——而 `--hardware` 显示的是一张不挂在任何链路上的卡被它虚构出的链路
  （`PCIe 1.0 x1`），而不是 `integrated` 一词。
- Windows on Arm：显示器关闭时（Modern Standby）驱动把 GPU 的内存移到 RAM 和页面文件，正在运行的引擎会停滞。Basalt 服务期间
  保持显示器开启。
- GPU kernel 是独立卡的那些，为 12.1 编译；没有任何东西为集成 GPU 的内存调优。
- NEON kernel 的输出与 x86 kernel 不是位相同的：专家在 CPU 上运行时，贪心 token 可能与同一个 pack 的 x86 构建不同。
- 没有 NEON EXL3 kernel：EXL3 pack 在 Arm64 上被拒绝。
- 没有 NEON MXFP4 点积：带 MXFP4 专家的 pack（DeepSeek UD-Q2_K_XL）在 Arm64 上需要它们在 GPU 上。