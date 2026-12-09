# 质量如何测量

[English](../../precision/quality.md)

Basalt 在同一段文本上把模型对照一个全精度参考打分，走的是生成 token 的 decode 路径。
[Qwen3.8-Flash-Next](qwen38-flash-next.md) 就是这样打分的。

## 质量套件

质量用[质量套件](quality-suite.md)度量：在 BF16 模型自己写出的聊天对话上存储的 BF16 top-K log 概率，
经引擎的教师强制 serve 路径打分（GGUF 则经 llama.cpp）。它报告带百分位数的平均 KLD、top-1 一致率、
top token 概率的变化与 PPL 比率，每项带对话 bootstrap 误差棒，并以配对模式在同一批行上比较两个构建。

- **文本：**wikitext-2，512-token chunk。每个 chunk 的前 256 个 token 做 prefill。
- **打分的行：**第 256 到 510 行，经 decode 路径、按 `--quality-t`（默认 3）的验证窗口进行。窗口的 token
  就是参考文本，所以不使用草稿的输出。
- **参考：**llama.cpp 的 KL 散度基准文件（`--kl-divergence-base`）。
- **KLD** 是在全词表上计算的 KL(base || test)，取自 fp32 log-softmax，以 double 求和。基准 log 概率为 -16
  或更低的项被跳过，会略微低估。
- **报告：**PPL、平均 KLD（表中另外给出中位数与 p99）以及 top-1 一致率。
- **长度：**快速检查用 20 个 chunk。改动了数值就需要 100 个。
- **覆盖：**256-token 的 prefill 半段走 MMQ prompt 路径。门槛既不到达长 chunk 的 prompt 路径，也不到达
  跨卡切分的 prompt；两者单独测量（[Flash-Next prefill](qwen38-flash-next.md#prefill)）。
- **确定性：**层级固定时，同一构建的两次运行逐行一致（见[贪心一致性](#贪心一致性)）。

## 有损路由标志

每个混合专家模型上都有两个需显式开启的标志，用精度换更少的、没有 GPU 持有的专家。每给出一个，启动的
唯一一条有损警告都会点名它，`--serve` 报告它（`INFO lossy=`），`basalt-bench` 把运行标记为 LOSSY，
`--community` 拒绝它。

| 模型 | 基准 | 基准 PPL |
| --- | --- | --- |
| Qwen3.8-Flash-Next | unsloth 的 BF16 GGUF 经 `llama-perplexity`（llama.cpp 提交 436f6f89e），100 个 512 chunk，`-b 8192 -ub 8192` | 3.2749（在被打分的行上是 3.2733） |

官方 Flash-Next pack 对照这个基准的分数列在其
[Hugging Face 页面](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt#quality) 上。该门槛是 100 个
chunk、T 3、int8 KV、专家常驻、层级固定。

量化过的基准不是参考。llama.cpp 自己的 Q8_0 GGUF 会带上它自己的舍入，所以每个 pack 对照 Q8_0 基准都比
对照 BF16 高 0.003 到 0.010 KLD（见 [Flash-Next](qwen38-flash-next.md#摘要)）。

数值改动：与上一构建并列报告 PPL、平均 KLD 与 top-1。逐位中性的改动：展示贪心一致性。

## 贪心一致性

先固定放置，否则在 CPU 池与 GPU 之间移动的专家会舍入不同：`--adapt-swaps 0 --peer-adapt-swaps 0`、固定的
`--expert-cache N`，以及固定的对等层级。在 Flash-Next 上，这一固定的设置还会在下一个 decode 窗口之前交还提示词的
专家缓存借额。

强制窗口一致性（同样的窗口宽度必须给出同样的行）：

```sh
python3 tools/ppl_gate.py --model PACK.basalt --architecture qwen4exp --engine-bin bin/basalt --base flashnext-bf16-base.kld \
    --chunks 20 --t {1|3|7} --out DIR --expert-cache N --kv int8 --resident-experts --peer-exclusive --prefill auto
python3 tools/ppl_gate.py --diff DIR1/rows.tsv DIR7/rows.tsv
```

MTP 开与关，逐 token：每种配置一个引擎会话，通过 `--serve`：

```sh
bin/basalt --serve --model MODEL.basalt {--spec 0 | --spec 7} --expert-cache N --prefill auto --kv int8 \
    --vram-reserve-mib 700 --resident-experts --peer-exclusive --gpu 0,1 --gpu-mode peer --max-context 8192 \
    --adapt-swaps 0 --peer-adapt-swaps 0 --exp concur9_logit_hash=1
```

`READY` 之后，stdin 上的 `GEN 256 temperature=0 ID,ID,...` 返回 `T ID` 行，并以 `DONE` 结束；`QUIT` 结束会话。
stderr 上的 `LH` 行是哈希行。按位置比较，并按位置匹配行。

批处理槽位与单独请求，同一个构建：每个 fixture 提示词单独跑一次、在每个槽位里单独跑一次，再把全部提示词以轮转的
提示词到槽位顺序放在一起跑，与单独运行的结果逐 token 比较（关闭 drafting）：

```sh
python3 tools/greedy_identity.py --slots bin/basalt --model PACK.basalt -- --expert-cache N --kv int8
```

一行的位不取决于它在哪个槽位、它在窗口里的位置或窗口的宽度，也不取决于单独还是批处理。可能不同的是提示词的读取：
单独请求经解码窗口读取至多 `--short-read` 个 token 的一部分，槽位则把它按批处理读取，两者是不同的计算
（[prefill](qwen38-flash-next.md#prefill)）。所以这项检查带着 `--short-read 0` 运行。

## wikitext KLD

模型精度页上的 KLD 与 PPL 数字来自 wikitext KLD：wikitext-2 对照 llama.cpp 的 KL 散度基准。
[质量套件](quality-suite.md)是度量模型质量的首选方法，wikitext KLD 仍适用于快速检查与复现那些数字。

### 门槛

`basalt-bench --kld --kld-base FILE` 运行门槛。`tools/ppl_gate.py` 对照构建好的引擎离线运行它
（[命令](#复现参考基准)）。

- **文本：**wikitext-2，512-token chunk。每个 chunk 的前 256 个 token 做 prefill。
- **打分的行：**第 256 到 510 行，经 decode 路径、按 `--kld-t`（默认 3）的验证窗口进行。窗口的 token
  就是参考文本，所以不使用草稿的输出。
- **参考：**llama.cpp 的 KL 散度基准文件（`--kl-divergence-base`）。
- **KLD** 是在全词表上计算的 KL(base || test)，取自 fp32 log-softmax，以 double 求和。基准 log 概率为 -16
  或更低的项被跳过，会略微低估。
- **报告：**PPL、平均 KLD（表中另外给出中位数与 p99）以及 top-1 一致率。
- **长度：**快速检查用 20 个 chunk。改动了数值就需要 100 个。
- **覆盖：**256-token 的 prefill 半段走每个模型在该长度的 prompt 路径：Flash-Next 走 MMQ，它的 FP4 prompt
  路径（从 1,024-token chunk 起使用）与跨卡切分的 prompt 门槛不到达；两者单独测量
  （[Flash-Next prefill](qwen38-flash-next.md#prefill)）。Inkling 2 Mini 的半段走它的 FP4 专家。
- **确定性：**层级固定时，同一构建的两次运行逐行一致（见[贪心一致性](#贪心一致性)）。

### BF16 参考基准

每个分数都对照原始模型的 BF16：

| 模型 | 基准 | 基准 PPL |
| --- | --- | --- |
| Qwen3.8-Flash-Next | unsloth 的 BF16 GGUF 经 `llama-perplexity`（llama.cpp 提交 436f6f89e），100 个 512 chunk，`-b 8192 -ub 8192` | 3.2749（在被打分的行上是 3.2733） |
| DeepSeek-V4.1-Flash | 用 `convert_hf_to_gguf --outtype bf16` 制作的 BF16 GGUF（llama.cpp 330f0189），wikitext-2，100 个 512 chunk | 2.7394（来自存储的行是 2.7314） |
| Qwen3.8-27B | unsloth 的 BF16 GGUF 经 `llama-perplexity`（llama.cpp 5676dfbe），wikitext-2，100 个 512 chunk，`-b 8192 -ub 8192` | 6.7437（在被打分的行上是 6.7411） |
| Hy4-flash | 腾讯的 BF16 checkpoint 转换成的 BF16 GGUF（llama.cpp 0a054d0b0），经 `llama-perplexity`，llama.cpp 移植版的 Engram gate norm epsilon 设为 FP32 的值并 `add_bos_token=true`，wikitext-2，100 个 512 chunk；`hy4flash-bf16-base.kld` | 18.416（在 25,500 个被打分的行上） |
| Inkling 2 Mini | 官方发布版，专家反量化到 BF16（不存在 BF16 checkpoint；发布版带的是 NVFP4 与 MXFP8 专家）：由 `convert_hf_to_gguf --outtype bf16` 得到的 BF16 GGUF（llama.cpp 29b52d398），经 `llama-perplexity`，wikitext-2，100 个 512 chunk，`-b 8192 -ub 8192`；`inkling2-bf16-base.kld`。不与其他模型真正的 BF16 基准可比 | 7.0714 |
| GLM-5.3-Flash | unsloth 的 BF16 GGUF（14 个分片，597.6 GiB）经 `llama-perplexity`，wikitext-2，100 个 512 chunk，`-c 512 -b 2048 -ub 2048 -ngl 2 --n-cpu-moe 99`：597.6 GiB 的权重既放不进 16 GB 的卡也放不进 128 GB 的主机 RAM，于是以 3.2 tok/s 从 NVMe 换页，运行耗时 4 h 31 m；`glm5-bf16-base.kld`（[yomgui1/GLM-5.3-Flash-Basalt](https://huggingface.co/yomgui1/GLM-5.3-Flash-Basalt)），sha256 `374d93d6e2719f2de50cfb0076d2c040f9039f1ad6fb0e029cf8bc073f98de48` | 3.2276（在被打分的行上是 3.2260） |
| ERNIE-5.5-Flash | 百度发布官方 BF16 checkpoint（`baidu/ERNIE-5.5-Flash-Preview-BF16`，约 560 GB）；wikitext-2 100-chunk 的 BF16 KLD 基准需要放得下该 checkpoint 的机器 | 无 |

官方 Flash-Next pack 对照 Flash-Next 基准的分数列在其
[Hugging Face 页面](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt#quality) 上。该门槛是 100 个
chunk、T 3、int8 KV、专家常驻、层级固定，在一张 400 W 的 RTX 5090 与一张 180 W 的 RTX 5060 Ti 上。

这些基准以 [basalt-kld-bases](https://huggingface.co/datasets/jesdga/basalt-kld-bases) 数据集发布在
Hugging Face 上，带校验和：把一个传给 `basalt-bench --kld --kld-base FILE`，即可给一个构建或自转换的
pack 打分。

量化过的基准不是参考。llama.cpp 自己的 Q8_0 GGUF 会带上它自己的舍入，所以每个 pack 对照 Q8_0 基准都比
对照 BF16 高 0.003 到 0.010 KLD（见 [Flash-Next](qwen38-flash-next.md#摘要)）。

### 复现参考基准

Flash-Next 基准（模型放不进 RAM 与 VRAM，所以专家从磁盘流式读取）：

```sh
llama-perplexity -m Qwen3.8-Flash-Next-BF16-00001-of-00008.gguf -f wikitext-2-raw/wiki.test.raw \
    --kl-divergence-base flashnext-bf16-base.kld -c 512 -b 8192 -ub 8192 --chunks 100 -ngl 99 --n-cpu-moe 99 -t 16
```

对照它给 pack 打分：用同一条命令再加上 `-m PACK.gguf --kl-divergence`。
