# ERNIE-5.5-Flash

[English](../../models/ernie55.md)

百度的 **ERNIE-5.5-Flash-Preview**（[Hugging Face](https://huggingface.co/baidu/ERNIE-5.5-Flash-Preview)，
Apache-2.0 预览权重）。用与任何模型相同的命令运行：`basalt serve PACK`。它支持什么：
[模型](index.md)。舍入与质量：[精度](../precision/ernie55.md)。

预览发布只有文本（没有视觉编码器）。

## Pack

现成的 pack `ERNIE-5.5-Flash-Preview-MXFP4.basalt`（附上 DSpark 后 `155.27 GiB` / `166.72 GB`，SHA-256
`7af8cd7a90ce86c269c4fbe5a24f0b5f40266d5f72d054ba9999a7edda088728`）可在
[Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) 获取：

```sh
hf download florian862-art/ERNIE-5.5-Flash-Preview-Basalt ERNIE-5.5-Flash-Preview-MXFP4.basalt --local-dir models
```

或直接从百度的官方 Hugging Face 检查点（`baidu/ERNIE-5.5-Flash-Preview`）构建，它包含主权重与随附的
`model.mtp.*` DSpark drafter tensor（section 布局细节：[模型文件](../model-file/ernie55.md)）：

```sh
hf download baidu/ERNIE-5.5-Flash-Preview --local-dir ./ERNIE-5.5-Flash-Preview
python3 tools/convert/convert.py \
  --checkpoint ./ERNIE-5.5-Flash-Preview \
  --out models/ERNIE-5.5-Flash-Preview-MXFP4.basalt \
  --workers 16
python3 tools/convert/dspark_ernie55_attach.py \
  --checkpoint ./ERNIE-5.5-Flash-Preview \
  --into models/ERNIE-5.5-Flash-Preview-MXFP4.basalt \
  --workers 16
```

- 路由专家（42 个 MoE 层 × 512 个专家，`133.88 GiB`）：逐位打包为 ggml `MXFP4`（`type 39`）。
- 稠密投影（`gguf`，`11.08 GiB`）：128×128 分块 FP8 投影一次性舍入到 `Q8_0`；`token_embd`、`output` 头、
  压缩器投影与 indexer 的 `wk` / `weights_proj` / `flash_gate` 为 `BF16`；norm、mHC 混合器、sink 与 router
  为 `F32`。
- 随附的 DSpark drafter（`dspark`，`10.28 GiB`）：约 15 s 附上，无需重新转换主模型（`--undo-dir DIR` 为
  `--roll-back` 保留回滚状态）。

## 架构

`ernie55` 架构（代码在 `src/models/ernie55/`）：43 层（1 稠密 + 42 Latent MoE），mHC 4 流
Sinkhorn-Knopp 残差，混合注意力：

- **注意力：** 37 层 HCA（RoPE 前有无权重的每头 Q-RMSNorm、128:1 压缩 KV 缓存、VHA PostMix 与注意力 sink）
  与 6 层稀疏 MLA-DSA（带 64 头 Lightning Indexer 与 256 桶确定性 radix top-K）。
- **MoE：** 每个 MoE 层 512 个路由专家，top-10 激活加共享专家，latent down/up 投影，SiTU-GLU softcap
  `4.0 / 25.0`。
- **DSpark：** 3 阶段 SWA-mHC 投机 drafter，接目标层 `[40, 41, 42]`，每个校验窗口至多提议 7 个 token。
- **聊天、推理与工具：** `serve/models/ernie55.py` 实现百度的提示词模板、带 `reasoning_effort`（`none`、`low`、
  `medium`、`high`、`max`）的 `<ernie:think>` 推理，以及并行的 `<ernie:tool_call>` XML 工具调用。

## 内存

- **加载占用：** 共约 `152.6 GiB`（约 `9.1 GiB` GPU 0 稠密/KV/DSpark + 其余专家分布在 GPU 0、peer GPU 与
  页锁定系统 RAM）。16–32 GB 显卡建议 192 GB 系统 RAM（`--ram-reserve-mib` 为系统与 serve 守卫预留主机 RAM）。
- **上下文（`--max-context`）：** `1,024` 到 `1,048,576`（默认 `8,192`，原生 YaRN）。
- **每位置 KV 缓存（`--kv`）：**
  - `fp8`（默认）：约 `4.5 KB / token`（128:1 压缩 HCA + FP8 MLA-DSA + MXFP4 indexer 键）——`262,144`
    上下文时约 `1.13 GiB`。
  - `fp16`：约 `8.7 KB / token`。
- **会话缓存：** 完整混合 HCA（`disk_row_cells = 128` 入池）+ DSA（`k` / `v`）的 `save_cells` /
  `restore_cells` 支持（35K token 的 FP8 对话在磁盘/RAM 上约 `169 MB`）；DSpark 滑动环在恢复时干净地重置/回卷。
- **随附 profile：** `data/profiles/ernie55-43x512.prof`（180 个请求的 decode 路由 profile）在启动时把最热的
  专家放到 GPU 上。
- **Prefill 暂存：** 临时的 `R = 8192` 别名 `PromptBufs` 经 `lend()` / `reclaim()` 从 `ExpertTier` 借出，
  在每个提示词之后保住热的 decode VRAM 专家。

## 卡

`gpu` 命名 1 到 4 张卡（[GPU](../configuration/gpus.md)）：

- **单卡（`"gpu": "0"`）：** 稠密权重、KV 缓存与最热的路由专家在 GPU 0 上；其余专家住在页锁定 RAM 里，在
  CPU 池上运行（多行 AVX2 / AVX-VNNI `vpdpbusd` MXFP4 kernel），与 GPU 0 并行。
- **Peer（`"gpu": "0,1", "gpu-mode": "peer"`）：** 至多 4 张卡（主卡 + 3 个 peer）。每个 peer 持有一段连续
  MoE 层的专家，在 decode 期间计算它驻留的专家，并经 PCIe 承担按多 token 优先的 RAM 专家份额，且经 `PeerShare`
  五五分担提示词 MoE 工作（带跨层 `PeerShare::prepare()` 预读）。最适合强烈不对称的组合（如大主卡配较小/较慢的
  peer）或 3 到 4 张卡。
- **Split（`"gpu": "0,1", "gpu-mode": "split"`）：** 两卡层拆分。卡 0 运行嵌入与层 `0..cut-1`，卡 1 运行层
  `cut..42` 以及输出头、采样与 DSpark drafter（起草时 `cut <= 40`）；每张卡在一个共享 CPU 专家池上运行自己的
  专家层与 `DecodeMoe` 图，4 流 mHC 状态经 P2P 跨切点（非 P2P 时经页锁定暂存）。自动切点由实时空闲 VRAM 略为
  抬高早期 MoE 层的权重，以拉平两张卡的命中率。最适合两张对称的较小卡（如两张 16 GB 卡），此时拆分稠密权重与
  KV 缓存在两张卡上以深的动态 LRU 层取代主卡的小 LRU；强烈不对称的组合中 `peer` 仍更快。
- **`tensor`：** 拒绝。

两张 16 GB Blackwell 卡与 192 GB RAM 的 `basalt_config.json` 示例：

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/ERNIE-5.5-Flash-Preview-MXFP4.basalt",
      "alias": "ernie-5.5-flash-preview-mxfp4",
      "gpu": "0,1",
      "gpu-mode": "peer",
      "max-context": 262144,
      "kv": "fp8",
      "spec": 8,
      "ram-reserve-mib": 24576
    }
  ],
  "engine": {
    "pool-workers": 20,
    "peer-reserve-mib": 350,
    "conversation-cache-disk-mib": 16384
  },
  "server": {
    "host": "127.0.0.1",
    "port": 8080
  }
}
```

## 标志

模型运行一个槽位，不接受槽位标志（`--max-running`）。

- `--kv fp8|fp16` — KV 缓存格式（`fp8` 默认）。
- `--spec N` — 校验窗口大小（存在 `dspark` section 时默认 `8`，`0` 关闭）。
- `--draft-experts N` — DSpark 每阶段 GPU 0 专家缓存槽位数（默认 `0`：仅 CPU，带 L3 分组预热，为主模型专家在
  GPU 0 上释放约 321 MiB VRAM）。
- `--route-tail-skip [R]` / `--route-prior [LAMBDA]` — 可选的有损 decode 路由标志（默认关闭；单独的
  `--route-prior` 用 `0.05`；见[精度](../precision/ernie55.md#有损路由标志)）。
- `--diag-rows N` / `--draft-log PATH` — 诊断 chunk 上限与 drafter 接受日志。

## 基准测试

- **硬件：** 2× NVIDIA RTX 5070 Ti（各 16 GB，SM 12.0），Intel Core Ultra 7 270K Plus（AVX2 + AVX-VNNI），
  192 GB DDR5-6200
- **占用：** `152.6 GiB` 在 `37.9–46 s` 内加载（`GPU 0: 9.1 GiB`、`GPU 1: 14.6 GiB`、`RAM: 128.9 GiB`，
  `--gpu 0,1 --gpu-mode peer --kv fp8`）

### `basalt-bench`（`--kv fp8`、`power limit 300 W`、`--gpu 0,1 --gpu-mode peer`）

| 测试 | 吞吐量 | 接受 % | 草稿长度 |
|---|---:|---:|---:|
| `pp16384` | **751 t/s** | — | — |
| `pp65536` | **621 t/s** | — | — |
| `tg conv` | **36.9–40.5 t/s** | 69.0–72.4% | 1.51–1.71 |
| `tg struct` | **87.6–88.8 t/s** | 99.4–99.5% | 6.20–6.60 |
| `tg prose` | **45.3–46.4 t/s** | 62.8–65.7% | 1.50–1.60 |

### 长上下文服务（`--gpu 0,1 --gpu-mode peer --kv fp8`）

| 工作负载 | 吞吐量 | 详情 |
|---|---:|---|
| **Prefill `0–8K`（`R=8192`）** | **836–844 t/s** | `pp=7,554` 用时 `9.0 s`、`pp=8,192` 用时 `10 s` |
| **Prefill `16K`（16,608 tok）** | **751 t/s** | `basalt-bench pp16384`（`749 t/s` 墙钟） |
| **Prefill `64K`（66,363 tok）** | **621 t/s** | `basalt-bench pp65536`（BF16 Tensor-Core Lightning Indexer） |
| **Prefill `131K`（131,072 tok）** | **489 t/s** | `278 s`（`ctx=262144`） |
| **Prefill `170K`（170,328 tok）** | **433 t/s** | `393.3 s`、`tg=27.7 t/s`、`acc=82%`、`dl=2.1`（`ctx=262144`） |
| **持续 decode（`7.5K` ctx，1,305 tok）** | **46.4 t/s** | `acc=74%`、`dl=2.7`、`hit=28.8%`、`pcie=44.8%` |
| **decode @ `16K / 24K` ctx** | **40.9 / 42.0 t/s** | `ctx=65536` |
| **DSpark 草稿延迟** | **4.27 ms** | `conv --spec 3` |
| **CPU MXFP4 kernel（单线程，2-tok down）** | **700 µs (8.95 GB/s)** | **8.3×** 对 ggml（`5805 µs`），逐位 `memcmp == 0` |