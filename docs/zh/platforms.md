# 平台

[English](../platforms.md)

Adamant 原生运行于 Linux x64 与 Windows x64，硬件为 NVIDIA Ada Lovelace（sm_89）与 Ampere（sm_86）。Linux 是 engine 测试与跑
基准的平台。GPU 测试与质量门槛在带卡的机器上运行。sm_86 构建可以编译；Ampere 上的一致性、质量与性能仍待测量。

## 系统要求

| | Linux | Windows |
| --- | --- | --- |
| 操作系统 | x86-64，AVX2（有 AVX-512 时也会使用） | Windows 10 1903+ x64 |
| 编译器、构建 | GCC 13+、CMake 3.30+、Ninja | MSVC 19.44+（VS 2022 或更新）、CMake 3.30+、Ninja |
| CUDA、Python | 13、3.12+ | 13、3.12+ |
| GPU | NVIDIA Ada Lovelace（sm_89）或 Ampere（sm_86）；可选第二张 GPU 作为对等专家层（`gpu 0,1`） | NVIDIA Ada Lovelace（sm_89）或 Ampere（sm_86）；可选第二张 GPU 作为对等专家层（`gpu 0,1`） |

## 发布归档

`tools/package_release.py` 把已构建的目录树打包成 `basalt-vX.Y.Z-linux-x64.tar.gz` 或 `basalt-vX.Y.Z-windows-x64.zip`：
`bin/`（`basalt`、`basalt-bench`、`basalt-vision`）、`serve/`、`tools/`（服务器导入的部分）、`data/`、`docs/`、
`pyproject.toml` 与 `uv.lock`，以及许可证。归档里不含 CUDA 库，也不含 Python 环境。需要：

- R580 分支或更新的 NVIDIA 驱动。归档用 CUDA 13.0.2 构建，其 Linux 最低版本是 580.95.05；NVIDIA 自 13.0 起不再给出
  Windows 最低版本，所以在 Windows 上请用较新的驱动。
  Linux 上 615.71.09 之前的 615 构建让每个回复无休止地循环：若输出循环或看起来乱码，先更新驱动再做其他事。
- cuBLAS 13（`libcublas.so.13` 与 `libcublasLt.so.13`；Windows 上为 `cublas64_13.dll` 与 `cublasLt64_13.dll`），来自
  CUDA 13 工具包或其 cuBLAS 包，放在系统找得到的地方：Linux 上加载器的路径（`ldconfig` 或 `LD_LIBRARY_PATH`；
  源码构建还会查看它所用工具包的文件夹），Windows 上 `PATH` 里的目录。CUDA 运行时已链接进各个程序。没有 cuBLAS
  程序仍能启动；`bin/basalt doctor` 与 `bin/basalt serve` 会说明它缺失以及怎么安装。
- Linux 归档需要 glibc 2.38 与提供 `GLIBCXX_3.4.32`（GCC 13 的）的 libstdc++。两者都构建于
  Ubuntu 24.04，所以不会在 Ubuntu 22.04（glibc 2.35）上启动，并以
  `version 'GLIBC_2.38' not found` 与 `version 'GLIBCXX_3.4.32' not found` 失败。在这样的主机上从源码构建，或使用
  容器镜像；没有更旧基线的归档。Ubuntu 22.04 上的源码构建需要 GCC 13+ 与 CMake 3.24+，该发行版不携带
  （它是 GCC 11.4 与 CMake 3.22），所以必须先抬高工具链。
- 归档顶层目录 `.venv` 中的服务器 Python 环境，`bin/basalt serve` 在它存在时会使用它。
  [uv](https://docs.astral.sh/uv/getting-started/installation/) 按 `uv.lock` 固定的版本创建它，
  并在机器上没有 Python 3.12+ 时安装一个：

```sh
cd basalt-vX.Y.Z-linux-x64                   # tar xzf the archive first; on Windows unzip it
uv sync
bin/basalt doctor                            # 驱动、GPU、cuBLAS 与 Python 包，每个问题一行
```

之后从模型下载那一步起按 README 走：`bin/basalt serve --config basalt_config.json`。`bin/basalt-bench` 启动它旁边的
`basalt`，并读取归档的 `data/bench`。

## 容器镜像

`Dockerfile` 在 CUDA 13 基础上把 engine、服务器与服务器的 venv 构建进一个镜像：发布归档的目录树，
venv 与 FFmpeg 运行时库已装好。构建它不需要 GPU。

```sh
docker build -t basalt .
docker run --rm --runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all \
    -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models" -p 8080:8080 basalt
```

`/data` 存放 `basalt_config.json`（v2；`tools/migrations/config_v1_to_v2.py` 转换更旧的文件），并把服务器按模型的
文件夹收在 `HOME` 指向的 `~/.cache/basalt` 下：它的引擎日志，以及会话磁盘层开启时的该层。pack 在其所在处被读取，
所以 pack 放在 `/models` 上，配置按挂载路径点名它们（`/models/<pack>.basalt`）；配置中的路径相对于配置文件。入口点是
`basalt serve --config /data/basalt_config.json --host 0.0.0.0`，镜像名之后的参数跟随它（`--api-key KEY`）。
服务的端口是 `server.port`（8080），映射的主机端口必须与它一致；`--gpu` 点名容器可见的卡。

基准与质量数字描述原生运行，不是容器。

## 平台代码

与操作系统相关的代码只存在于平台层之后：[平台代码](architecture/platform-code.md)。

## 视频用 FFmpeg

视频输入在运行时加载 FFmpeg 的共享库（release 6、7、8 或 9 的 libavformat、libavcodec、libavutil 与 libswscale；
发布归档不包含它们）。Linux：发行版的运行时包（Ubuntu 26.04 上的 `libavformat62` 及其同伴，24.04 上的
`libavformat60`），由系统加载器找到。Windows：共享的 FFmpeg 构建（8 用 `avformat-62.dll`、9 用 `avformat-63.dll`，
其余的来自 gyan.dev 或 BtbN），放在 `basalt.exe` 旁边或 `PATH` 目录中；当前目录永远不被搜索。没有它们时视频关闭，
服务器说明原因。GPU 解码需要带 NVDEC 的 FFmpeg 构建（发行版包与 gyan.dev、BtbN 构建都有）；没有它时
帧在 CPU 上解码。

## WSL2

Linux 归档在 WSL2 下运行于 Windows 驱动的 CUDA 库（`/usr/lib/wsl/lib`，它转发到 `/usr/lib/wsl/drivers/` 下的
驱动存储）。

- 发行版内的 Linux NVIDIA 驱动包（Ubuntu 的 `libnvidia-compute-*`，CUDA 元包或无人值守升级可能拉入它）
  把自己的 `libnvidia-ptxjitcompiler.so.1` 放进 `/usr/lib/x86_64-linux-gnu`。`/usr/lib/wsl/lib` 里没有，
  于是 Windows 驱动的 `libcuda` 加载那一份，其版本与驱动不匹配，engine 在 `cudaGetDeviceCount` 内以 `SIGSEGV`
  启动即死（栈中是 `__cuda_CallJitEntryPoint`）。移除该包（NVIDIA 的 WSL 指南说不要在 WSL 内安装
  Linux 驱动），或把持有匹配库的驱动存储文件夹放到库路径最前：

```sh
export LD_LIBRARY_PATH="$(dirname "$(ls /usr/lib/wsl/drivers/nv_dispi.inf_amd64_*/libnvidia-ptxjitcompiler.so.1 | head -1)"):$LD_LIBRARY_PATH"
```

- WSL2 把每块盘都报告为旋转盘（`lsblk -d -o NAME,ROTA` 对 SSD 也显示 1），所以无论盘是什么，
  那里都会出现 n-gram 表在旋转盘上的启动警告。

## Windows 限制

- 便携的主机注册保持在可见适配器的 DXGI 非本地配额之内，留出驱动余量。
  整专家切片保留自己的设备别名；未注册的尾部锁定在工作集中。
  Qwen 与 DeepSeek 的驻留 RAM 层在支持时共享 CUDA host VMM，以普通注册为回退。
  分配支撑的 pin 在 SLEEP/WAKE 之间留在 RAM 中；专家缓存仍可交还它们的 VRAM。
- 驱动把每次 GPU 分配与全部页锁定 RAM 都计入提交额度（RAM 加页面文件），所以专家在 RAM 的模型
  需要的提交可能多于它用的 RAM。钉不住内存的加载会说明当时有多少提交额度空闲；
  接近于零时，更大的页面文件能让它加载。
- 大页需要"锁定内存页"特权（Administrators）。没有该特权时 engine 使用 4 KiB 页，并在启动时说明。
- 没有共享 arena 文件，也没有 cgroup 限制。`--ple-io direct` 经由文件缓存读取。
- `basalt serve` 把 Python 服务器作为子进程运行。
- 连接了显示器的 GPU 可能触发驱动的超时恢复（TDR）。请调高
  `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` 下的 `TdrDelay`。
- 同时驱动桌面的卡，其 VRAM 会在不同次启动间移动，所以贪心输出可能因运行而异。请固定
  `expert-cache` 并调高 `vram-reserve-mib` 以获得可复现的输出。
- Windows 上没有测量质量，也没有面向它的官方基准数字。请把 Windows 问题报为打了 `windows` 标签的 issue。

## 在 Windows 上构建

在任何 shell 中运行，需要 Visual Studio 2022 或更新版本（其"使用 C++ 的桌面开发"工作负载），以及之后安装的
CUDA 工具包：

```bat
cmake --workflow --preset release
```

该预设使用最新的 Visual Studio 与 `CUDA_PATH` 命名的 CUDA 工具包（工具集的 `cuda=`），所以不需要 Developer
提示符；工具包缺少其 Visual Studio 集成时，配置会停下一行说明。Ninja 构建从所构建架构的 Developer 命令提示符
运行（或先调用 `vcvarsall.bat x64`）：

```bat
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build -L cpu -j 8 --output-on-failure
```

用同一个控制台代码页与编译器语言运行配置和构建。若之前的构建打印过 `/showIncludes` 行，而
`ninja -C build -t deps` 对 C++ 对象显示零依赖，请重新配置并运行一次
`cmake --build build --clean-first`，替换那些对象及其缺失的头文件记录。

无论生成器是什么，可执行文件都落在 `bin/`（Visual Studio 生成器否则会把它们放进 `bin/Release`，远离 `data/`）。

`-DBASALT_MODELS` 在这里与在处处一样只构建部分模型（[构建](building.md#只构建部分模型)）。

若测试创建 fixture 失败，把 `TEMP` 与 `TMP` 指向构建目录树内。CUDA 13.2+ 的头文件需要 `/Zc:preprocessor`；CMakeLists
会把它传给 nvcc 的主机编译器。

## 两个构建下的数值

CPU 专家 kernel 在 Windows 上由 MSVC 编译，在 Linux 上由 GCC 编译。同一个 commit 下，`expert_parity` 与 `pool_test`
在两个平台上都是 0 失败，pool 输出与串行运行逐位一致。

贪心 token 在两个构建之间可能有差异。一个构建逐次运行与自身一致，所以差异来自主机编译器的 CPU 专家代码。
Windows 构建的质量尚未运行（[质量](precision/quality-suite.md)）。
