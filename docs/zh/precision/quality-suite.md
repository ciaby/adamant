# 质量套件

[English](../../precision/quality-suite.md)

质量套件是 Basalt 度量模型的权重、kernel 与选项的质量的方式：对照存储的 BF16 参考的平均 KLD、
top-1 一致率与 PPL 比率，在聊天对话上，经提供请求的同一条 decode 路径。它的脚本在
`tools/quality_suite/`。一些模型页上的 KLD 数字来自 [wikitext KLD](quality.md)。

## 它是什么

- **语料：** 来自许可证宽松的公开数据集的 417 个对话、416,134 个 token。提示词是固定的（来源、
  id、种子与 token 上限在 `gen.py` 中），所以每个模型都在相同的提示词上打分。只有写 assistant
  轮次的模型会变。
- **assistant 轮次：** BF16 模型自己经 vLLM 贪心写出。对话是模型自己会产生的文本，这正是分数要
  描述的情形。
- **参考：** 对完成对话的一次 vLLM `prompt_logprobs` 遍历，为每个被打分的位置存储最可能的 token
  及其 fp32 log 概率，以及所有其他 token 的剩余概率。
- **测试：** 被测模型在相同的 token 流上运行（教师强制），它在存储 id 处的 log 概率与参考的相比
  较。

| 类型 | 对话 | 来源 |
| --- | --- | --- |
| chat | 150 | `HuggingFaceH4/ultrachat_200k`（MIT），带第二个用户轮次的一半 |
| code | 80 | `ise-uiuc/Magicoder-OSS-Instruct-75K`（MIT） |
| reasoning | 60 | `openai/gsm8k`（MIT），"Think step by step." |
| multilingual | 70 | `OpenAssistant/oasst1`（Apache-2.0），20 种语言的非英语根提示词 |
| tools | 50 | `glaiveai/glaive-function-calling-v2`（Apache-2.0），按检查点的工具格式渲染 |
| long | 7 | `abisee/cnn_dailymail` 3.0.0（Apache-2.0），8K 到 31K token：多篇文章与一个问题 |

token id 是精确的。提示词 id 来自聊天模板（思考关闭，所以空的思考头是提示词的一部分），生成的
id 按 vLLM 产生的样子追加；什么都不重新分词。assistant 轮次上限为 500 到 900 个新 token，所以
有些在没有轮次结束 token 的情况下结束。工具对话保留模型的工具调用，并在模型继续之前追加数据集
预置的工具响应。

## 设计

- **只用 assistant 行。** 每个 token 都有一个角色：assistant（生成的，包括轮次结束 token 与
  工具调用停止 token）、other（系统、用户、模板标记、注入的工具响应）或 BOS。头条数字使用
  assistant 行。其他行的表现像 wikitext（模型没有写的文本）；它们被存储但被标记，不用于门槛。
- **诚实的误差棒。** 对话内的行是相关的，所以逐 token 的标准误差小得多。打分器对整条对话做
  bootstrap；它的误差棒是朴素误差棒的数倍。
- **配对 A/B 模式。** 在相同行上打分的两个 pack 逐行比较，差值的配对误差棒比两个非配对的更紧。
- **截断偏差。** 文件按降序存储每行的 token，直到累积概率达到 1 - 1e-6（至多 256 个 token），
  其余作为 KLD 两侧的一个剩余桶。这个截断丢掉一点概率质量，使 KLD 偏低。平坦文本有高熵行触及
  256 上限，所以那里的偏差大；assistant 文本是尖的，偏差只是误差棒的一小部分。这就是套件为
  什么给 assistant 行打分并保留一个[偏差检查](#偏差检查)。

## 它报告什么

`score.py` 在选定的行上打印，每项带一个会话 bootstrap 误差棒：

- 参考到测试的平均 KLD，及它的中位数、p90、p95、p99、p99.9 与最大值；
- top-1 一致率（"same top"），以及参考 top token 的概率的平均与 RMS 变化；
- 测试的 PPL、参考的 PPL、它们比率的 ln 与比率本身，在下一个 token 位于存储 id 之中的行上。

测试模型的输入是它在存储 id 处的 log 概率、它的剩余（1 减去那些 id 处概率之和）与它的 argmax；
这就是带剩余桶的 KLD 所需的全部。

## 参考文件

一个 safetensors 文件：`tokens`（int32）、`roles`（uint8）、`conv_off`（对话偏移）、`row_off`
（行偏移）、`topk_ids`（int32）、`topk_lp`（fp32，每行降序）与 `leftover`（fp32）。行 i 是给定
token 0 到 i 时 token i+1 上的分布，且当 token i+1 的角色大于 0 时存在。元数据持有 vLLM 版本、
生成与提取设置（dtype、CPU 卸载、上下文长度、logprobs 模式、截断）、模型路径、检查点索引的
SHA-256，以及对话 id 与来源。

`slim_ref.py --roles 1` 只保留 assistant 行（约为完整文件的五分之一）；1e-5 的截断再把它减半，
在这个语料上没有可测量的偏差。打分器两者都接受。

## 构建参考

一块 NVIDIA GPU 与 BF16 检查点。vLLM 是唯一的参考引擎，它不是 Basalt 的依赖：只为了构建参考
才安装它。放不进卡的模型带 CPU 卸载运行；设置记录在文件的元数据中。

脚本不下载任何东西，仓库也不携带数据。来源是 MIT 或 Apache-2.0 下的公开数据集（上表）；用 hf
CLI 把它们获取到一个目录，按 `gen.py` 读取的布局：

```sh
D=data
hf download HuggingFaceH4/ultrachat_200k --repo-type dataset --include "data/test_sft*" --local-dir $D/ultrachat
hf download ise-uiuc/Magicoder-OSS-Instruct-75K --repo-type dataset --include "data-oss_instruct-decontaminated.jsonl" --local-dir $D/magicoder
hf download openai/gsm8k --repo-type dataset --include "main/test*" --local-dir $D/gsm8k
hf download OpenAssistant/oasst1 --repo-type dataset --include "data/train*" --local-dir $D/oasst1
hf download glaiveai/glaive-function-calling-v2 --repo-type dataset --include "glaive-function-calling-v2.json" --local-dir $D/glaive
hf download abisee/cnn_dailymail --repo-type dataset --include "3.0.0/validation*" --local-dir $D/cnn
```

```sh
pip install vllm transformers pandas safetensors numpy      # vLLM 0.34.0 built the published references
python3 tools/quality_suite/gen.py --model CHECKPOINT_DIR --data $D --out WORK [--offload-gb N] [--max-model-len 34000] [--max-seqs 320]
python3 tools/quality_suite/extract.py WORK/corpus.jsonl WORK/ref.safetensors --model CHECKPOINT_DIR [--offload-gb N]
python3 tools/quality_suite/slim_ref.py WORK/ref.safetensors WORK/ref_assistant.safetensors --roles 1
```

`--offload-gb` 是 vLLM 的 `cpu_offload_gb`，`--max-seqs` 是它的 `max_num_seqs`。混合专家模型需要
一个避开 fused-MoE JIT 的 vLLM MoE 后端（它可以启动许多编译器进程并填满 RAM）：
`--moe-backend triton`。稠密模型不需要。生成受 KV 缓存限制，有卸载时还受 PCIe 限制；提取只有
prefill，每 token 运行更快。`extract.py --model-name` 与 `--model-sha` 设置记录在元数据中的名称
与检查点哈希。

语料构建器与角色掩码读取检查点所属家族的聊天标记，从它的 `config.json` `model_type` 挑选：
Gemma 4（轮次、思考通道与工具响应 token，及其工具调用格式，来自聊天模板）与 Qwen4（检查点自带
的编码器 `encoding_qwen4.py`，思考力度关闭：空的 `<think></think>` 是提示词的一部分，工具调用以
`<|im_end|>` 结束它的轮次，预置响应是一个 `tool` 轮次）。另一个模型家族需要先在 `common.py` 与
`gen.py` 中有它自己的标记，然后才能有参考。Qwen4 检查点需要带 Qwen4 支持的 vLLM（vLLM PR
#71659 或更新），用 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 运行（它的引擎进程将被 fork 时 CUDA 已经
初始化）。

## 给 Basalt pack 打分

直接通过 `basalt-bench` 运行质量套件：

```sh
basalt-bench --model PACK.basalt --quality ref.safetensors [--smoke] [--quality-top 256] [--quality-role assistant] [--quality-max-context 5120] [--quality-boot 2000]
```

单独使用时，`--quality` 只运行质量套件；带 `-p` 或 `-t` 时它在它们之后运行。
`--quality-max-context`（默认 5,120）为引擎设置 `--max-context`（除非在 `--` 之后覆盖），并跳过
长于它的对话；调高它以覆盖长的。加 `-o json` 得到 `"quality"` 键下的机器可读输出。

在内部，引擎自己给每个对话打分：`--ppl-out FILE` 命名行文件，`--serve` 上的
`GEN 1 score=N score_top=K IDS` 对整条流教师强制（id 0 到 N 是提示词，之后每一行都带着它最可能
的 K 个 id 写出，K 在 0..256；0 写出整行，二进制）。离线打分或配对 A/B 比较时，`basalt_score.py`
与 `score.py` 驱动同一协议并保存逐对话的行文件：

```sh
python3 tools/quality_suite/basalt_score.py --pack PACK.basalt --ref ref.safetensors --out DIR [--smoke]
python3 tools/quality_suite/score.py ref.safetensors --basalt DIR/conv_*.txt [--smoke]
```

打分器把每个被打分行的目标 token 对照参考检查。如果重复 token 使位置约定有歧义，传
`--basalt-position source` 取目标之前的位置，或 `--basalt-position target` 取目标的位置。

哪些模型：会话返回 head logits（`copy_logits`）的任何模型，树中每个模型都如此。请求经共享服务
循环与 wikitext 门槛（`ppl=K`）相同的教师强制路径，所以模型不需要插入它自己的任何东西。流被逐
token 强制，不起草。带词表之外 token 的流、流之外的被打分位置、超过 256 的 `score_top` 或请求
中的图像，以 `ERR` 行拒绝。

## 给 GGUF 打分

`tools/quality_suite/llama_project.cpp` 链接到一个 llama.cpp 构建，把一个 GGUF 投影到参考的 token
流上。它不是 Basalt 构建的一部分。把 llama.cpp 构建为带 CUDA 的共享库，然后，从 checkout
`$LLAMA` 与它的构建目录 `$LLAMA/build`：

```sh
g++ -O2 -std=c++17 tools/quality_suite/llama_project.cpp -o llama_project -I$LLAMA/include -I$LLAMA/ggml/include \
    -L$LLAMA/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$LLAMA/build/bin
```

使用支持模型架构的 llama.cpp 提交；投影的好坏只取决于那个移植。

```sh
python3 tools/quality_suite/make_req.py ref.safetensors req.bin [--smoke]
llama_project project MODEL.gguf req.bin test.bin 99 2048
python3 tools/quality_suite/score.py ref.safetensors test.bin [--role assistant|other|all] [--boot 2000] [--json out.json]
```

`project` 为每个被请求的行写出每个存储 id 的 log 概率、剩余与全词表上的 argmax。

## 配对 A/B

```sh
python3 tools/quality_suite/score.py ref.safetensors a.bin --test2 b.bin
python3 tools/quality_suite/score.py ref.safetensors --basalt A/conv_*.txt --basalt2 B/conv_*.txt [--smoke]
```

`--basalt2` 像 `--basalt` 取第一个的 `basalt_score.py` 行文件那样取第二个构建的；A 的任一形式与
B 的任一形式配对。报告同一位置上的 A、B 与 A 减 B，带配对与非配对误差棒。小于配对误差棒的
差异是噪声。

## 偏差检查

`llama_project check A.gguf B.gguf req.bin out.bin` 在一个引擎里对相同的行运行两个模型，并计算
它们在全词表上的 KLD 与带存储截断的 KLD（上限 64、256、1024 与 4096）。截断偏差就是这个差距；
在参考发布之前，它必须是会话 bootstrap 误差棒的一小部分。`analysis.py` 从存储的文件重复这个
检查，并在更小的子样本上测量误差棒。

## smoke 切片

`--smoke`（在 `basalt-bench --quality`、`score.py`、`make_req.py` 与 `basalt_score.py` 中）选择
每第 20 个短于 5,000 token 的对话：21 个对话、14,226 个 token、11,864 个 assistant 行，chat、
code、reasoning、multilingual 与工具对话的混合。测试输入必须恰好覆盖那些对话。它是对改动的快速
检查，不是门槛。`gen.py --smoke` 写出每种类型两个对话（没有长的）的语料，以试一试设置与速度。

## 门槛

数值改动由[贡献要求](../../../CONTRIBUTING.zh-CN.md)中的标准判定：完整集的 assistant 行 KLD 与
top-1 与上一个构建的相同或更好，在误差棒之内（使用配对模式）。报告 KLD、top-1 与 PPL 比率连同
它们的误差棒、参考文件的模型与校验和，以及命令。