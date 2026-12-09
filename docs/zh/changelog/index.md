# 变更日志

[English](../../changelog/index.md)

发布记录,最新在前。0.7.2 及之前的条目属于 Basalt;Adamant 从 Ada 移植起开始自己的历史。版本号是 0.x:小版本发布新增一个模型或其他重大变化;补丁发布带来修复与较小的特性,也可能改名或移除某个标志(被移除或改名的标志会让配置失效,因为 Basalt 不保留任何兼容垫片,所以每个条目的 Upgrading 一节会列出它们)。每个发布对应一个附注标签 `vX.Y.Z`,并带有收录该条目的 GitHub Release;不提供预构建的二进制文件,请从源码构建([构建](../building.md)),或打包已构建的目录树([平台](../platforms.md#发布归档))。

| 版本 | 日期 | 概要 |
| --- | --- | --- |
| [0.7.2](0.7.2.md) | 2026-12-08 | 8-bit Qwen4-35B-A3B pack（MXFP8 专家、Q8_0 投影；KLD 0.0390 对 NVFP4 pack 的 0.0711）；专家位于 RAM 时单独请求解码更快（#1248）；会话转入磁盘而不停下其他槽位；层拆分得到弹性 KV；更多 K/V 格式支持批处理；DeepSeek-V4.1-Flash STQ pack、DMTP drafter、Arm64 上的 Windows；破坏性改动：`--max-running` 在每个模型上默认 1。 |
| [0.7.1](0.7.1.md) | 2026-12-06 | 0.7.0 的修复：长 prompt 不再在首个 Qwen4-35B-A3B pack 上丢掉尾部，Inkling 2 Mini 在专家位于 RAM 时不再回答"!!!!"，64 请求突发不再终结引擎，启动内存与 0.6.2 相同；Qwen4-35B-A3B 单请求解码比 0.7.0 之前更快，64 请求在服务相同 token（单独与批量）时更快，其发布的 pack 有更好的 n-gram 表。 |
| [0.7.0](0.7.0.md) | 2026-12-05 | Qwen4-35B-A3B 加入，带校准 NVFP4 pack；共享引擎上的连续批处理再覆盖六个模型；`basalt serve` 在几分之一秒内作答；`--batch`、`--slots` 与 `parallel` 移除；27B 的 UBTree drafter；Flash-Next 上的 EXL3 专家。 |
| [0.6.2](0.6.2.md) | 2026-12-02 | 一个修复：DeepSeek-V4.1-Flash 不再回答从未发送的文本（Engram 暂存竞态，#1134）。 |
| [0.6.1](0.6.1.md) | 2026-12-01 | Qwen3.6-35B-A3B 与 GLM-5.3-Flash 加入；DeepSeek、ERNIE 与 Hy4-flash 得到 `--gpu-mode split` 与两级流水线；27B 支持三张或更多卡；原始文本 completions 与 KoboldCpp API。 |
| [0.6.0](0.6.0.md) | 2026-11-28 | Gemma 4 与 ERNIE-5.5-Flash 加入；Inkling 2 Mini 在一张卡上同时服务 64 个请求；质量套件（`basalt-bench --quality`）；Arm64 与 DGX Spark；`-DBASALT_MODELS` 成为必需。 |
| [0.5.7](0.5.7.md) | 2026-11-23 | 三个设置取代多卡定价（`gpu`、`gpu-mode`、`gpu-share`）；`gpu: auto` 移除；所有模型共用一层多卡代码。 |
| [0.5.6](0.5.6.md) | 2026-11-23 | Inkling 2 Mini 在小卡与两张卡切分上运行，提示词读取快 21-25%；并行槽位在每个模型上一起 decode；Hy4-flash 的 Engram epsilon 修复。 |
| [0.5.5](0.5.5.md) | 2026-11-21 | Inkling 2 Mini 加入：一张卡上的循环混合专家，带 DSpark drafter。 |
| [0.5.0](0.5.0.md) | 2026-11-19 | Hy4-flash 加入：百万 token 上下文的混合专家，带 Engram 表与 MLA 注意力；每层副本；有界借出。 |
| [0.4.1](0.4.1.md) | 2026-11-16 | 27B 得到第二张卡（提示词线、层切分）与超过 262,144 的上下文；`--kv-resident`；Flash-Next 的 RAM 计划留 2 GiB。 |
| [0.4.0](0.4.0.md) | 2026-11-14 | Qwen3.8-27B 加入：第一个稠密模型，FP4 tensor core 上的 NVFP4，精确的投机采样；共享稠密栈。 |
| [0.3.3](0.3.3.md) | 2026-11-12 | `POST /v1/answer_now`、logprobs、文档与视频输入、会话亲和；Flash-Next 长提示词读取更快；DeepSeek decode 改动。 |
| [0.3.2](0.3.2.md) | 2026-11-08 | 更快的干净构建，`tools/package_release.py` 打包 Linux 与 Windows x64 归档，安装目录能在 `bin/` 旁边找到自己的文件，RAM 层给文件缓存保留下限，Q6_K 短行与 AVX-512 精确行 kernel。 |
| [0.3.1](0.3.1.md) | 2026-11-08 | SSD 上的专家在日志、控制台和统计页面都会说明；每个并行槽位都会 drafting；对等卡共用一条提示词路径；更快的 decode kernel；新增 pack；所有模型共用一份 RAM 保留量与守卫（`--ram-reserve-mib`）；默认上下文 8,192。 |
| [0.3.0](0.3.0.md) | 2026-11-05 | 模型 adapter 注册表、在配置条目之间切换的路由，以及配置文件 v2 形状。 |
| [0.2.1](0.2.1.md) | 2026-11-03 | 图像来源随请求来源而定;质量以 BF16 参考衡量;新增采用 Q8_0 稠密投影的 NVFP4 pack。 |
| [0.2.0](0.2.0.md) | 2026-11-01 | `.basalt` 格式版本 2,冷启动 decode 提速约 13%,可选的有损路由标志,思考循环保护。 |
| [0.1.0](0.1.0.md) | 2026-10-29 | 首个带标签的发布:引擎现状,以及 2026-10-15 以来的变更。 |
