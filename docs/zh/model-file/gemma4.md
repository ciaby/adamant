# Gemma 4 pack

[English](../../model-file/gemma4.md)

仅来自 Google 的 BF16 checkpoint（[google/gemma-4-26b-a4b-it](https://huggingface.co/google/gemma-4-26b-a4b-it)、[google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) 或 [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it)），`--drafter` 点名时带上它的 assistant drafter（同名加 `-assistant`）。模型类型 `gemma4` 或 `gemma4_unified`（12B）的检查点上，`convert.py --checkpoint` 运行的是 [checkpoint_gemma4.py](../../../tools/convert/checkpoint_gemma4.py)。31B 需要 `--mlp-nvfp4` 才能装进一张 32 GB 的卡。

```sh
hf download google/gemma-4-26b-a4b-it --local-dir gemma4
hf download google/gemma-4-26B-A4B-it-assistant --local-dir gemma4-assistant
python3 tools/convert/convert.py --checkpoint gemma4 --drafter gemma4-assistant --out Gemma-4-26B-A4B-it.basalt --name "Gemma 4 26B A4B"
hf download google/gemma-4-31B-it --local-dir gemma4-31b
hf download google/gemma-4-31B-it-assistant --local-dir gemma4-31b-assistant
python3 tools/convert/convert.py --checkpoint gemma4-31b --drafter gemma4-31b-assistant --mlp-nvfp4 --out Gemma-4-31B-it.basalt --name "Gemma 4 31B"
```

- `experts`、`experts.layout`：每层的路由专家，每个专家一个 NVFP4（类型 40）blob `[gate | up | down]`（gate 是 `gate_up_proj` 的前一半），每个矩阵的 tensor 缩放为 amax / (6 x 448)，每 16 个值取 amax / 6 的一半到四倍中平方误差最小的 UE4M3 缩放，随后是 FP32 尾部 `{s_gate, s_up, s_down x per_expert_scale, 0}`。`--experts-mxfp8 LAYERS` 点名的层（如 `0,5,10-12`）改放 MXFP8（类型 46）blob，无尾部：128 个值的块，四个 UE8M0 缩放后跟 128 个 E4M3 码，每 32 个值取把最大幅值带进 448 之内的最小 2 的幂，码取最近；down 行用零列补齐到整的 128 值块；per_expert_scale 在舍入前折叠进 down 权重。`meta` 记录这些层（`checkpoint.experts_mxfp8`）。
- `gguf`：注意力与 MLP 投影为 `F8_E4M3`（类型 44），每个矩阵一个 FP32 缩放（amax / 448，`<name>.scale`），MLP 的内部宽度零填充到 128 的倍数；`token_embd.weight` 按存储为 BF16；`output.weight` 是绑定的嵌入，作为 `F8_E4M3` 行，每行一个 `output.scale`；`ffn_gate_inp.weight` 是 router 的 F32，折叠进它的输入缩放与 1 / sqrt(hidden)；norm 与 `layer_scalar` 为 F32。drafter 的 tensor 作为 `assistant.*`，舍入方式相同。带 `--mlp-nvfp4` 时，MLP 的 `ffn_gate`、`ffn_up` 与 `ffn_down` 是 `NVFP4_PLANES`（类型 45，不填充：宽度必须是 256 的倍数），按专家的舍入方式舍入，tensor 缩放为 `<name>.scale`。
- `vision/mmproj`：视觉塔，作为 llama.cpp 的 clip GGUF（projector `gemma4v`）：patch 嵌入作为 F32 卷积、列与行位置表、norm 与标准化 F32、乘积与嵌入投影（`mm.input_projection.weight`）按存储为 BF16。12B 的 patch 嵌入器与音频投影不转换（转换器会说明）：它的 pack 没有 `vision/mmproj`。
- `tokenizer/*`：checkpoint 的 SentencePiece 风格 BPE，作为引擎的表：一个 token 的字节就是它的文本把 U+2581 当作空格，用 GPT-2 的字节字母表拼写；字节回退 token 保留它们的 `<0xNN>` 文本与类型 6。引擎从字符开始一个 piece（词表缺的字符用回退字节），并按秩合并，与 checkpoint 的 tokenizer 相同。
- `meta`：`arch` `gemma4`、几何（`gemma4.*`：层模式、两种 head 宽度与 key/value head 数、窗口、两种旋转基与部分因子、`k_eq_v`、按 BF16 舍入 sqrt(hidden) 的嵌入缩放、softcap、专家、`gemma4.assistant.*`）、checkpoint 的配置与许可证。