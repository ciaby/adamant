# Adamant

Adamant is a fork of [Basalt](https://github.com/jesdga95/basalt), the local inference engine for large language
models, itself based on Strata. It targets NVIDIA Ada Lovelace (RTX 40-series, sm_89) and Ampere (RTX 30-series,
sm_86) GPUs; the Ampere port builds but is not yet validated. On Ada it builds the `qwen4exp`, `deepseek41`,
`mistral5`, `museglimmer` and `museglimmer_gguf` models - **Qwen3.8-Flash-Next**, **Qwen4-35B-A3B**,
**DeepSeek-V4.1-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5** (including GGUF-quantized `muse-glimmer` packs) -
while the other upstream models (**Qwen3.8-27B**, **Qwen3.6-35B-A3B**, **Hy4.1-flash**, **Hy4-flash**, **Inkling 2 Mini**,
**ERNIE-5.5-Flash**, **Gemma 4** and **GLM-5.3-Flash**) need a Blackwell build. Ampere builds the first three Ada
models but not Muse Glimmer, whose vision product uses Ada's E4M3 tensor cores. Experts that do not fit in VRAM live
in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

> **Status: early development.** The Ada port builds and passes its Linux test
> suite on an RTX 4070 Super, but numerical quality and headline performance
> are still open gates - see [Ada execution and validation](docs/precision/ada.md).
> Expect breakage; flags, defaults and the pack layout can still change. Linux
> and Windows platform support is retained as a port requirement.

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** have some spare compute to lend for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Installing a release for the first time? Follow the [step-by-step installation guide](docs/install.md).

## Requirements

- Linux x86-64 with AVX2 (AVX-512 is used when present), or Windows 10 1903+ x64, with an NVIDIA Ada Lovelace
  (compute capability 8.9) or Ampere (8.6) GPU ([platforms](docs/platforms.md)). The sm_86 build compiles; parity,
  quality and performance on Ampere are still to be measured.
- The other upstream models require a Blackwell GPU (sm_120) build: `-DBASALT_BLACKWELL=ON -DCMAKE_CUDA_ARCHITECTURES=120` ([platforms](docs/platforms.md) and [GPUs](docs/configuration/gpus.md)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): the engine loads cuBLAS at run time. Source builds need the CUDA 13 toolkit, CMake 3.30+ for presets or 3.24+ for [manual configuration](docs/building.md), and GCC 13+ on Linux or MSVC 19.44+ on Windows. The presets use Ninja on Linux and Visual Studio 2022+ with the C++ workload on Windows.
- Check [memory sizing](docs/metrics.md) and [GPU placement](docs/configuration/gpus.md) before downloading a pack. With `-DPEER_ADA=ON` or `-DPEER_AMPERE=ON`, [supported older cards](docs/configuration/gpus.md#an-older-peer-card) can handle experts for selected models.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on
  Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

Choose a [release](#prebuilt-release), [Docker](#docker) or a [source build](#build-from-source), then [load Qwen4](#load-qwen4).
This README follows `main`. For example, Hy4.1-flash support arrived after [v0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0).
Check the README at your release tag for the features in that archive.

### Prebuilt release

Download the [latest archive](https://github.com/jesdga95/basalt/releases/latest) for your OS and CPU (Linux or Windows, x64 or Arm64).
Extract it and install [uv](https://docs.astral.sh/uv/getting-started/installation/). Substitute your extracted folder name below.
Run `uv sync` in the folder containing `pyproject.toml`, `uv.lock` and `serve/`.

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12-3.14 if the machine has none
```

Continue with [the native installation check](#check-a-native-installation).

### Docker

Install Docker and the NVIDIA container runtime on the host. From a clean checkout, build the image before adding local
configuration or secrets. It includes the Python environment, cuBLAS and FFmpeg runtime libraries.

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
docker build -t basalt .
mkdir -p appdata/basalt models
```

To build just the Qwen4 and Flash-Next adapter, add `--build-arg BASALT_MODELS=qwen4exp` before the final dot.
See [architecture IDs](docs/building.md#building-only-some-models) for other choices. Skip ahead to [load Qwen4](#load-qwen4).

### Build from source

The release preset creates `.venv` and fetches uv if needed.

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # default models: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

See [building](docs/building.md#building-only-some-models) to select architectures or opt into the deprecated Qwen3.6-35B-A3B with `-DBASALT_MODELS=qwen35moe`.

The build targets sm_89 by default; `-DCMAKE_CUDA_ARCHITECTURES` accepts `86`, `89` or `86;89`, and anything else is
refused. `-DBASALT_MODELS` defaults to `all`, which on these cards is the Ada models (`qwen4exp`, `deepseek41`,
`mistral5`, `museglimmer`, `museglimmer_gguf`): the other upstream models need a Blackwell build
(`-DBASALT_BLACKWELL=ON -DCMAKE_CUDA_ARCHITECTURES=120`).
The toolchain and test invocations are in [Ada execution and validation](docs/precision/ada.md), which also lists
what is still open on Ampere.

The Windows archive needs the CUDA 13 cuBLAS DLLs at run time: download a CUDA 13 `libcublas` zip from NVIDIA's redist folder
(`https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/`)
and copy `bin\x64\cublas64_13.dll` and `bin\x64\cublasLt64_13.dll` beside `basalt.exe` (or put
that folder on `PATH`), or install the CUDA 13 toolkit; `doctor` names the cuBLAS DLL it could not load.

### Check a native installation

Run `bin/basalt doctor` (PowerShell `.\bin\basalt.exe doctor`) after installing a release or building from source.
It checks the driver, GPU, cuBLAS and Python packages and warns if FFmpeg is missing. See the
[installation guide](docs/install.md) and [cuBLAS setup](docs/platforms.md#release-archives) for missing libraries.

### Load Qwen4

On Adamant's Ada builds, `qwen4exp` is the architecture Qwen4-35B-A3B runs, the one Flash-Next runs too. Its pack comes from
ISTA-DASLab's GSQ-RCO IQ3_S GGUF with RadixArk's DFlash 2 drafter; the sources and the pack need about 120 GB of
disk. The steps and what the pack holds: [IQ3_S from GGUF](docs/model-file/qwen4-35b-a3b.md#iq3_s-from-gguf):
For a Blackwell build, the upstream example uses one Blackwell card and the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md).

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
top-level `engine` block ([models and the router](docs/configuration/models.md)).
For a native install, save this as `basalt_config.json` in the Basalt/Adamant folder. Relative paths start at the config file's directory.
For Docker, save it as `appdata/basalt/basalt_config.json` and change `model` to `/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt`.

```json
{
  "version": 2,
  "models": [{ "alias": "qwen4", "model": "models/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.basalt", "gpu": "0", "kv": "int8" }],
  "engine": { "expert-cache": "auto", "prefill": "auto", "resident-experts": true },
  "server": { "port": 8080 }
}
```

### Start the server

For **native installs**, [check the configuration](docs/configuration/config-check.md) before starting. In PowerShell use `.\bin\basalt.exe` in both commands.

```sh
bin/basalt config check basalt_config.json
bin/basalt serve --config basalt_config.json
```

For **Docker**, make sure UID 1000 can write to `appdata/basalt` (mounted at `/data`) and read the pack under `models/`.
Run these commands from the checkout. See [container permissions](docs/platforms.md#container-image) and [hardened deployment](docs/platforms.md#hardened-deployment).

```sh
docker run --rm -v "$PWD/appdata/basalt:/data" -v "$PWD/models:/models:ro" \
  --entrypoint basalt basalt config check /data/basalt_config.json

docker run --rm --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$PWD/appdata/basalt:/data" \
  -v "$PWD/models:/models:ro" \
  -p 127.0.0.1:8080:8080 \
  basalt
```

### Try a chat

The server can answer requests at <http://127.0.0.1:8080/health> while weights are loading. Wait for `"loaded": true`,
then open the [web console](docs/console.md) at <http://127.0.0.1:8080> or use a second terminal.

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

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [1214](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1214-Basalt), [1017](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B (deprecated, opt-in)](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4.1-flash](docs/models/hy41-flash.md) | 1M | DFly2.1 | yes | [NVFP4](https://huggingface.co/jesdga/Hy4.1-flash-Basalt), [standard Q6_K/Q5_K conversion](docs/models/hy41-flash.md#convert-from-bf16), or [community STQ](docs/models/hy41-flash.md#community-stq-packs) | [precision](docs/precision/hy41-flash.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs), [STQ](docs/models/hy4-flash.md#community-stq-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) ([STQ](docs/models/ernie55.md#community-stq-packs)) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis packs use Hadamard-rotated trellis coding with mixed-bitrate allocation (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints (measured weights, sizes, and BF16 KLD comparisons in [precision](docs/precision/index.md)): per-expert (`v8`) for [DeepSeek-V4.1-Flash](docs/precision/deepseek41.md#1214-stq-packs) (`1214` 1.75 to 3.25 bpw and `1017`; single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`) and [Qwen4-35B-A3B](docs/precision/qwen4-35b-a3b.md#stq-packs) (`v3` 2.00 to 4.00 bpw for 6 to 24 GB single GPUs), dense per-projection (`PAIR1`) for [Muse Glimmer 1.5](docs/precision/museglimmer.md#stq-packs) (2.00 to 3.50 bpw MLP / 2.50 to 4.00 bpw attention for 12 to 24 GB single GPUs and multi-GPU `--gpu-mode split`), and Hy4.1-flash/ERNIE-5.5-Flash STQ packs (compare pack sizes and quality against BF16 in [precision](docs/precision/index.md)).

On Adamant's Ada and Ampere builds, `qwen4exp` also takes `--kv q4_0` (4-bit K/V after a Hadamard rotation, half of `int8`'s memory; [precision](docs/precision/qwen38-flash-next.md#where-each-stage-rounds)), and the IQ3_S GGUF pack above runs on an Ada card. Muse Glimmer 1.5 also serves text-only GGUF-quantized `muse-glimmer` packs on Ada ([model file](docs/model-file/museglimmer.md#gguf-quantized-pack-ada-only)). The fork's options - `--ple-gguf`, `--chat-template`, `--gpu auto`, `--read-beside`, `--read-decode-share`, `--read-live-chunk`, `--no-pool-pinning`, `--aux-cpus` and `--numa-split` - are in [configuration](docs/configuration/index.md) and [GPUs](docs/configuration/gpus.md), with the CPU pinning design in [CPU pinning](docs/architecture/cpu-pinning.md) and [NUMA placement](docs/architecture/numa.md).

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, Muse Glimmer 1.5 and the opt-in Qwen3.6-35B-A3B support video.
Enable `--vision` (`--vision dynamic` for Muse Glimmer) and install the FFmpeg runtime libraries for native installs.
See [video requests and limits](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Setup:** [web console](docs/console.md), [GPU configuration](docs/configuration/gpus.md), [configuration validation](docs/configuration/config-check.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4.1-flash](docs/models/hy41-flash.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [GLM-5.3-Flash](docs/models/glm-5-3-flash.md), [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [Ada execution and validation](docs/precision/ada.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [CPU pinning](docs/architecture/cpu-pinning.md), [NUMA placement](docs/architecture/numa.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Basalt](https://github.com/jesdga95/basalt): the project Adamant forks (MIT); [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4.1-flash and Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.
  The [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) packs are under the [Qwen Community License 1.0](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/LICENSE), not MIT. IST Austria DAS Lab made the GSQ-RCO quants; cite [GSQ](https://arxiv.org/abs/2604.18556) and [RCO](https://arxiv.org/abs/2605.00649).
- **Salty:** the animated Salty in the chat is [Cobble](https://github.com/DumiFlex/pixel-mascots), drawn by [DumiFlex](https://github.com/DumiFlex) (MIT).

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
left a [tip](https://github.com/sponsors/jesdga95).

## License

MIT, see [LICENSE](LICENSE).
