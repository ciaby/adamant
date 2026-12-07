# Adamant

[English](README.md)

Adamant 是 [Basalt](https://github.com/jesdga95/basalt) 的分支；Basalt 是 **Qwen3.8-Flash-Next** 混合专家模型的本地推理引擎，其本身基于 Strata。Adamant 面向 NVIDIA Ada Lovelace（RTX 40 系列，sm_89）与 Ampere（RTX 30 系列，sm_86）GPU；Ampere 移植可构建，但尚未经过验证。

> **状态：早期开发阶段。** Ada 移植可以构建，并在一块 RTX 4090 上通过其 Linux 测试套件，但数值质量和整体性能仍是未关闭的关口——见 [Ada 平台的执行与验证](docs/zh/precision/ada.md)。下面的性能数字是在一块卡上的开发性测试，不是维护者的官方基准数字。可能出现故障；标志、默认值和 pack 布局仍可能变化。保留 Linux 和 Windows 平台支持是一项移植要求。

放不进 VRAM 的专家驻留在系统 RAM 中，并且可以可选地使用第二块 GPU 作为对等专家层。
一台工作站就能运行大型 MoE 模型，对外提供 OpenAI 和 Anthropic 兼容的 API。

<p align="center"><img src="docs/img/frontend.gif" alt="回复流式输出中的网页 UI" width="720"></p>

**需要帮助：** 有多余算力可以借出来做测试？见[贡献指南](CONTRIBUTING.zh-CN.md#其他贡献方式)。

## 环境要求

- 支持 AVX2 的 Linux x86-64（存在 AVX-512 时会使用它），或 Windows 10 1903+ x64（[平台](docs/zh/platforms.md)）。
- 一块带 CUDA 13 的 NVIDIA Ada Lovelace（compute capability 8.9）或 Ampere（8.6）GPU。Ampere 尚未经过验证：sm_86 构建可以编译，但 Ampere 上的一致性、质量与性能仍待测量。
- CMake 3.24 或更新版本、GCC 13 或更新版本（Linux）、Python 3.12 或更新版本，以及足够的系统 RAM，用来存放放不进 VRAM 的专家。

## 快速开始

```sh
git clone <adamant remote> && cd adamant
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build -j                  # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
                                        # Windows: add -G Ninja to the first line, from an x64 VS 2022 prompt ([platforms](docs/zh/platforms.md#在-windows-上构建))
                                        # -DBASALT_MODELS is required: all, or the ids of the models you want ([building](docs/zh/building.md))
pip install -r requirements.txt
```

构建默认面向 sm_89；`-DCMAKE_CUDA_ARCHITECTURES` 接受 `86`、`89` 或 `86;89`，其他值会被拒绝。`-DBASALT_MODELS=all` 在这些卡上构建 Flash-Next 与 DeepSeek-V4.1：其余上游模型需要 Blackwell 构建（`-DBASALT_BLACKWELL=ON -DCMAKE_CUDA_ARCHITECTURES=120`）。下面结果所使用的工具链和测试调用方式记录在 [Ada 平台的执行与验证](docs/zh/precision/ada.md) 中，该页同时列出 Ampere 上仍未完成的工作。

`qwen4exp` 是 Qwen4-35B-A3B 运行的架构，Flash-Next 也运行它。它的 pack 来自 ISTA-DASLab 的 GSQ-RCO IQ3_S GGUF 与
RadixArk 的 DFlash 2 drafter；源文件和 pack 约需 120 GB 磁盘。步骤与 pack 内容：
[从 GGUF 构建 IQ3_S](docs/zh/model-file/qwen4-35b-a3b.md#从-gguf-构建-iq3_s)：

```sh
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
    Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    mmproj-Qwen4-35B-A3B-BF16.gguf ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
    --local-dir Qwen4-35B-A3B-GSQ-RCO-GGUF
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir Qwen4-35B-A3B-Dflash2
# the download names the model as two shards; the second file is the n-gram table and stands in for its name:
ln -s ngram/Qwen4-35B-A3B-ngram-BF16.gguf \
    Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf
mkdir -p models

# the pack: IQ3_S experts as the GGUF stores them, the BF16 n-gram table, the vision tower
python3 tools/convert/convert.py \
    --gguf Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --mmproj Qwen4-35B-A3B-GSQ-RCO-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
    --out models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt

# DFlash 2 joins as the dflash2 section; --undo-dir holds what --roll-back restores
python3 tools/convert/convert.py --drafter Qwen4-35B-A3B-Dflash2 \
    --into models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt \
    --undo-dir models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.drafter-undo
```

二进制和文件格式的名称保持为 `basalt` 和 `.basalt`：这些 pack 仍然是 Basalt 读取的同一批文件，一个改名的分支会破坏所有现有模型。Adamant 是项目名，不是新格式。

把你的设置写进 `basalt_config.json`：`models` 列表列出多个 pack，每一项自己的 `gpu` 和 `kv` 优先于顶层的 `engine` 块（[模型与路由](docs/zh/configuration/models.md)）：

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt", "gpu": "0", "kv": "int8" }],
  "engine": { "expert-cache": "auto", "prefill": "auto", "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

服务器默认监听 127.0.0.1。每一项设置：[配置](docs/zh/configuration/index.md)。更多示例：
[示例配置](docs/zh/configuration/examples.md)。

## Ada 上的实测

开发性测试，不是维护者的官方基准：一块功耗限制设为 **450 W** 的 RTX 4090，用 `tools/convert` 转换的 GSQ-RCO IQ3_S pack，int8 KV，expert cache auto——全部专家驻留在 17.4 GiB VRAM 和 29.4 GiB 页锁定 RAM 中，均不读自 SSD。

一项跨三个 fixture、两种提示词长度的 Adamant 对 Strata 实测开发对比记录在[对比报告](docs/zh/benchmarks/strata-comparison.md)中。

`basalt-bench` fixtures，MTP drafter 关 → 开：conv 115 → 190、struct 116 → 372、prose 116 → 169 tok/s（draft 接受率 69%、94%、60%）。这一差距来自不同内容的 drafting 接受率，而不是引擎速度。没有启用任何降低精度的选项（`--route-tail-skip`、`--route-prior`、`--relaxed-drafting` 均为关闭）。

## 模型

| | Qwen3.8-Flash-Next |
|---|---|
| Packs | 默认 `Qwen3.8-FN-NVFP4-DQ6_K`，[Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) |
| Context | 默认 8,192；`--max-context` 可设置 |
| Drafting | pack 内置的 MTP drafter，开启；`--spec` 默认 8 |
| Images | 支持 |
| 指南 | [指南](docs/zh/models/qwen38-flash-next.md) |
| 精度 | [精度](docs/zh/precision/qwen38-flash-next.md) |

Flash-Next 读取文档（PDF、文本），其 drafter 默认开启。

## 视频

Flash-Next 支持视频：在聊天消息中像图像一样指定视频，并需要 `--vision` 和机器上的 FFmpeg。它使用 NVDEC 在 GPU 上解码帧。请求如何指定视频及其限制：[视频](docs/zh/running.md#视频)。

在 Ada 上，NVFP4 pack 经由整数 MMQ 路径运行，而不是原生 FP4 张量指令，因此其数值与 Blackwell 上的运行不同；IQ3_S、Q4_K 和 Q5_K 格式使用相同的 kernel。`Qwen3.8-FN-GSQ-RCO-IQ3_S` 是上述测量所用的量化，也是 24 GB 显卡的推荐起点。可以从 GGUF 在本地构建 pack，包括 drafter（[模型文件](docs/zh/model-file.md)、[Ada 上的精度](docs/zh/precision/ada.md)）。

## 文档

- **运行：**[运行](docs/zh/running.md)、[配置](docs/zh/configuration/index.md)、[模型与路由](docs/zh/configuration/models.md)、
  [采样](docs/zh/configuration/sampling.md)、[图像来源](docs/zh/configuration/image-sources.md)、
  [诊断](docs/zh/configuration/diagnostics.md)、[basalt-probe](docs/zh/probe.md)、[平台](docs/zh/platforms.md)。
- **模型：**[模型](docs/zh/models/index.md)、[Flash-Next](docs/zh/models/qwen38-flash-next.md)、
  [`.basalt` 文件](docs/zh/model-file.md)、[文件格式变更](docs/zh/basalt-file-changelog.md)。
- **质量：**[精度](docs/zh/precision/index.md)、[方法](docs/zh/precision/quality.md)。
- **构建与开发：**[构建与测试](docs/zh/building.md)、[新增模型](docs/zh/architecture/adding-a-model.md)、[社区实测](docs/zh/community.md)、
  [更新日志](docs/zh/changelog/index.md)、[贡献指南](CONTRIBUTING.zh-CN.md)。

## 致谢

- [Basalt](https://github.com/jesdga95/basalt)：Adamant 从中 fork 出来的项目（MIT）。
- [Strata](https://github.com/Niko1221/Strata)：Basalt 从中 fork 出来的项目（MIT）。
- [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)：模型本身。pack 依据 [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE) 发布，而非 Basalt 的 MIT 许可证。
- [unsloth](https://huggingface.co/unsloth)：pack 构建所基于的 UD 和 Q8_0 GGUF。
- IST Austria DAS Lab：GSQ-RCO 量化；请引用 [GSQ](https://arxiv.org/abs/2604.18556) 和 [RCO](https://arxiv.org/abs/2605.00649)。
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)：NVFP4 专家。
- [ggml 和 llama.cpp](https://github.com/ggml-org/llama.cpp)：被提取到 `src/` 中的量化格式与 kernel（MIT，见 [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)）。

## 许可证

MIT，见 [LICENSE](LICENSE)。
