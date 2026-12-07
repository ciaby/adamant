# 平台代码

[English](../../architecture/platform-code.md)

与操作系统相关的代码只存在于 `src/platform/` 和 `include/basalt/platform/`，以及 CMake 的 `if(WIN32)` 块中。其他任何地方都不得出现
`_WIN32`、`_MSC_VER`、`__linux__`、`<windows.h>`、`<sys/mman.h>`、`<unistd.h>` 或裸 OS 调用（mmap、madvise、pread、
pthread/affinity、fork/exec/pipe、dlopen、读 /proc 或 /sys）。`tools/check_platform_boundary.sh` 会强制执行这一点。每个接缝都有
Linux 与 Windows 两份实现，Linux 实现就是你本来会写的那段代码，并且 `tests/platform/` 中有一个两边都运行的测试。路径一律 UTF-8，
并经过平台的文件调用。