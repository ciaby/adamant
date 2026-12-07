# 精度

[English](../../precision/index.md)

**Adamant：** 本移植的执行路径及其验证状态见 [Ada 的执行与验证](ada.md)，其中也列出 Ampere（sm_86）上未完成的工作。Adamant 自己的测量结果在
[README](../../../README.zh-CN.md#ada-上的实测)。下面的页面描述的是 Blackwell 上的上游 Basalt；其中的测量环境与数字
不是 Adamant 的结果。

每个模型一页，说明它以什么精度计算、每种舍入要付出多少代价。方法是共用的。

- [Qwen3.8-Flash-Next](qwen38-flash-next.md)：各阶段、prefill、实测成本、起草与有损标志。
- [Flash-Next EXL3 packs](exl3.md)：专家格式、kernel 一致性与实测的质量和速度。
- [K8V5 KV](k8v5.md)：旋转 Q8_0 K 加 Q5_1 V 格式，在单张 RTX 5090 上测量。
- [DeepSeek-V4.1-Flash](deepseek41.md)：各阶段、提示词路径、校验窗口、相对其 BF16 参考的质量与有损路由标志。
- [校准的 NVFP4 packs](calibrated-nvfp4.md)：路由专家按其输入的统计舍入（加权缩放、GPTQ 误差反馈，在 GPU 上），如何构建一个，以及它给 Qwen4-35B-A3B 带来什么。
- [Qwen3.8-27B](qwen38-27b.md)：稠密栈的舍入与相对其 BF16 参考的质量。
- [Qwen3.6-35B-A3B](qwen36-35b-a3b.md)：NVFP4 路由专家、KV 缓存舍入与相对其 BF16 参考的质量。
- [Qwen3.6-35B-A3B，计算细节](qwen35moe.md)：decode 与提示词块中专家的舍入，以及长提示词质量。
- [Hy4-flash](hy4-flash.md)：权重、各阶段、注意力缓存、起草、相对其 BF16 参考的质量与有损路由标志。
- [Inkling 2 Mini](inkling2.md)：权重、各阶段、注意力缓存与相对其参考的质量（该发布把专家反量化到 BF16，不是真正的 BF16 模型）。
- [Gemma 4](gemma4.md)：权重、各阶段、注意力缓存、相对其 BF16 参考的质量（含 CPU 专家）。
- [ERNIE-5.5-Flash](ernie55.md)：权重、各阶段、HCA/MLA-DSA 注意力缓存、起草与有损路由标志。
- [GLM-5.3-Flash](../models/glm-5-3-flash.md)：它以什么精度计算、每种舍入的代价，在其指南中而非单独一页——相对 BF16 基准的质量、引擎对读取相同 IQ1_S 字节的 llama.cpp 的测量，以及两者旁边的 pack 张量审计（[一致性](../models/glm-5-3-flash.md#一致性)、[相对 BF16 参考](../models/glm-5-3-flash.md#相对-bf16-参考)）。
- [质量如何测量](quality.md)：套件简介、有损路由标志、贪心一致性与 wikitext KLD（其 BF16 基准与复现命令）。
- [质量套件](quality-suite.md)：质量度量。聊天对话上存储的 BF16 参考，按 KLD、top-1 与 PPL 比率打分，带对话 bootstrap 误差条、配对 A/B 与一个 smoke 切片。
