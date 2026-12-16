# Adamant

[简体中文](README.zh-CN.md)

Adamant is a fork of
[Basalt](https://github.com/jesdga95/basalt), the local inference engine for the
**Qwen3.8-Flash-Next** mixture-of-experts model, itself based on Strata. It targets NVIDIA Ada
Lovelace (RTX 40-series, sm_89) and Ampere (RTX 30-series, sm_86) GPUs; the Ampere port builds
but is not yet validated.

> **Status: early development.** The Ada port builds and passes its Linux test
> suite on an RTX 4070 Super, but numerical quality and headline performance
> are still open gates — see [Ada execution and validation](docs/precision/ada.md).
> Expect breakage; flags, defaults and the pack layout can still change. Linux
> and Windows platform support is retained as a port requirement.

Experts that do not fit in VRAM live in system RAM, and optionally on a second GPU used as a peer expert tier.
A large MoE model runs on one workstation, behind an OpenAI- and Anthropic-compatible API.

<p align="center"><img src="docs/img/frontend.webp" alt="The web UI while a reply streams" width="720"></p>

**Help wanted:** have some spare compute to lend for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

## Requirements

- Linux x86-64 with AVX2 (AVX-512 is used when present), or Windows 10 1903+ x64 ([platforms](docs/platforms.md)).
- An NVIDIA Ada Lovelace (compute capability 8.9) or Ampere (8.6) GPU with CUDA 13. Ampere is not
  yet validated: the sm_86 build compiles, but parity, quality and performance on Ampere are still
  to be measured.
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): the engine loads cuBLAS at run time.
- To build: CMake 3.30 or newer and Ninja, GCC 13 or newer (Linux), Python 3.12 or newer, and enough system RAM for the experts that do not fit in VRAM.

## Quick start

```sh
git clone <adamant remote> && cd adamant
cmake --workflow --preset release       # bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
                                        # Windows: from any shell, no Developer prompt ([platforms](docs/platforms.md#building-on-windows))
bin/basalt doctor                       # names each missing piece in one line with its fix
```

The build targets sm_89 by default; `-DCMAKE_CUDA_ARCHITECTURES` accepts `86`, `89` or `86;89`,
and anything else is refused. `-DBASALT_MODELS` defaults to `all`, which on these cards is Flash-Next and
DeepSeek-V4.1: the other upstream models need a Blackwell build (`-DBASALT_BLACKWELL=ON -DCMAKE_CUDA_ARCHITECTURES=120`).
The build makes the server's Python environment (`.venv`, from `pyproject.toml` and `uv.lock`) and `basalt serve` runs
with it. The toolchain and test invocations are in
[Ada execution and validation](docs/precision/ada.md), which also lists what is still open on Ampere.

`qwen4exp` is the architecture Qwen4-35B-A3B runs, the one Flash-Next runs too. Its pack comes from
ISTA-DASLab's GSQ-RCO IQ3_S GGUF with RadixArk's DFlash 2 drafter; the sources and the pack need about 120 GB of
disk. The steps and what the pack holds: [IQ3_S from GGUF](docs/model-file/qwen4-35b-a3b.md#iq3_s-from-gguf):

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

# the pack: IQ3_S experts as the GGUF stores them, the BF16 n-gram table, the vision tower;
# --compat-bf16 lifts this GGUF's Q8_0 hyper-connections to BF16
python3 tools/convert/convert.py \
    --gguf Qwen4-35B-A3B-GSQ-RCO-GGUF/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    --mmproj Qwen4-35B-A3B-GSQ-RCO-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf \
    --compat-bf16 \
    --out models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt

# DFlash 2 joins as the dflash2 section; --undo-dir holds what --roll-back restores
python3 tools/convert/convert.py --drafter Qwen4-35B-A3B-Dflash2 \
    --into models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt \
    --undo-dir models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.drafter-undo
```

The binary and file-format names stay `basalt` and `.basalt`: the packs are the
same files Basalt reads, so a fork that renamed them would break every existing
model. Adamant is the project name, not a new format.

Put your settings in `basalt_config.json`: the `models` list names the packs, and each entry's own `gpu` and `kv` win over the
top-level `engine` block ([models and the router](docs/configuration/models.md)):

```json
{
  "version": 2,
  "models": [{ "alias": "qwen4", "model": "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt", "gpu": "0", "kv": "int8" }],
  "engine": { "expert-cache": "auto", "prefill": "auto", "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- [Basalt](https://github.com/jesdga95/basalt): the project Adamant forks (MIT).
- [Strata](https://github.com/Niko1221/Strata): the project Basalt forks (MIT).
- [Infernix](https://github.com/Wallawalla47/Infernix) (Ian Ranson and contributors, Apache-2.0) and
  [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0): kernels adapted from them,
  listed in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next): the model. The packs are under the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE), not Basalt's MIT license.
- [unsloth](https://huggingface.co/unsloth): the UD and Q8_0 GGUFs the packs are built from.
- IST Austria DAS Lab: the GSQ-RCO quants; please cite [GSQ](https://arxiv.org/abs/2604.18556) and [RCO](https://arxiv.org/abs/2605.00649).
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4): the NVFP4 experts.
- [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp): quantization formats and kernels extracted into `src/` (MIT, see [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES)).

## License

MIT, see [LICENSE](LICENSE).
