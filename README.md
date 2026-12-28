<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" width="300" alt="scallama">
  </picture><br>
  Scala 3 inference for GGUF models on NVIDIA GPUs
</h1>

**An LLM inference engine in Scala 3, down to the GPU.** scallama runs GGUF models on NVIDIA cards and serves
them to clients such as Claude Code and Codex. There is no other inference engine underneath and no native
library to build: the engine is Scala, its GPU kernels are CUDA.

Language models wrote the code, the tests and these pages, directed by [Kai](https://github.com/ksteverding):
mostly Anthropic's Claude, with parts by OpenAI's Codex, Google's Gemini and DeepSeek. The first commit is
from 10 November 2026.

## What it can do

- **Kernel selection by measurement.** At load, scallama times its kernel variants on your card with the model's
  own weights and saves the fastest. [Tuning](docs/tuning.md)
- **Mixture-of-experts models larger than VRAM.** The most used experts stay on the GPU, the rest in host memory;
  unused KV cache memory holds more of them. gpt-oss:120b (65 GB) decodes at 67 to 86 tokens/s on a
  24 GB RTX 4090 once warm. [Larger than the card](docs/models.md#models-larger-than-the-gpu-mixture-of-experts)
- **APIs for coding agents.** OpenAI Chat Completions, Completions and Responses, and Anthropic Messages, with tool
  calls. On most tool-calling models, strict calls use constrained decoding against the JSON schema. [Server](docs/server.md)
- **Continuous batching** of up to 32 requests, with shared prompt prefixes. On an RTX 4090, qwen3.8:27b
  gives 52 tokens/s for one request and 181 for four.
- **Speculative decoding** with a draft model, Gemma 4's assistant models, a model's own prediction layer (MTP) or
  prompt lookup.
- **Reproducible output.** With `--stable-batching` and a fixed seed, a dense model gives the same text alone and in
  a batch on the same card, at some cost in speed. [Stable batching](docs/server-reference.md#stable-batching)
- **KV cache parking.** A conversation that loses its slot can wait in host memory, so its next turn does not read
  the whole prompt again. [Parked conversations](docs/server-reference.md#parked-conversations)
- **Logit lens.** `scallama lens` shows what each layer would predict as the next token. [Usage](docs/usage.md)
- **Recent models.** Qwen4, Qwen3.8, Gemma 4, Mistral 3, Muse Glimmer 1.5, Inkling 2 Mini, Nemotron 3.5 Lightning,
  LFM2.5, GPT-OSS and many older ones; embedding models; image, audio and video input and speech output where
  the model has them. [Models](docs/models.md)
- **One 26 MB download.** Kernels are compiled for your card at startup (NVRTC). More than 40 card types have run it,
  from a 4 GB GTX 1650 to the RTX 5090, A100 and DGX Spark; newer versions were tested on a few of
  them. [Tested cards](docs/tested.md)

**Verification:** GPU operations are tested against a simple CPU backend, and many models were compared with a
reference implementation. [Testing](docs/testing.md) · [model validation](docs/model-validation.md)

**Limits:** Linux and NVIDIA only (the CPU backend is slow), one GPU, no LoRA adapters.
[Limitations](docs/limitations.md)

## Quick start

```sh
git clone https://github.com/ksteverding/scallama
cd scallama && ./install.sh
scallama pull qwen3.5:4b                            # fetch a model
scallama run qwen3.5:4b "Why is the sky blue?"      # one answer
scallama run qwen3.5:4b                             # a conversation (/help lists its commands)
scallama serve --model qwen3.5:4b                   # OpenAI-compatible, on 127.0.0.1:8080
```

You need Linux (x86-64 or Arm64), Java 22 or newer (25 recommended), an NVIDIA driver for
CUDA 12 or newer and a CUDA toolkit from 11.8 to 13. Building from a clone also needs [sbt](https://www.scala-sbt.org/download/);
a [release archive](https://github.com/ksteverding/scallama/releases) does not.
`scallama pull` takes Ollama names and Hugging Face GGUF repositories (`hf.co/OWNER/REPO`);
models already in a local Ollama store, and GGUF files by path, work too. Without a GPU,
`--backend cpu` runs slowly. [Installing](docs/install.md)

## Performance

Decode speed in tokens/s on a warm card, for one request and for four at once, with answers of 400 tokens.
Measured on 22 December 2026 with version 0.1.0:

| Model | Card | One request | Four, in total |
|---|---|---:|---:|
| qwen4:35b-a3b | RTX 4090 | 143 | 322 |
| qwen3-coder:30b | RTX 4090 | 274 | 673 |
| qwen3.8:27b | RTX 4090 | 52 | 181 |
| gpt-oss:20b | RTX 4090 | 207 | 538 |
| gemma4:12b | RTX 4090 | 168 | 448 |
| qwen3.5:latest (9B) | RTX 4090 | 149 | 529 |
| granite4.2:8b | RTX 4090 | 147 | 536 |
| gemma4:e4b | RTX 4090 | 254 | 655 |
| qwen3.5:4b | RTX 4090 | 251 | 838 |
| qwen3.5:4b | RTX A4000 | 100 | 304 |
| gemma4:12b | RTX A4000 | 59 | 151 |

Both Gemma 4 models use speculative decoding with their assistant models. qwen3.8:27b is shown without its
MTP layer; with it, the default, one request gets [90 to 122](docs/server-reference.md#prediction-layer).

**One model on 38 cards:** llama3.2:1b, small enough to fit on all of them, with one and with four requests.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-dark.svg">
  <img src="docs/images/cards-light.svg" alt="Bar chart: llama3.2:1b on 38 cards, from 80 tokens a second on a Quadro P2000 to 818 on an RTX 5090 with one request">
</picture>

Method and more figures: [tested cards](docs/tested.md) and [models](docs/models.md).

## How it is built

```
Main / OpenAiServer          CLI and HTTP front ends
        │
     Engine                  one model, one worker thread
   ╱        ╲
PromptEncoder  Scheduler     template, tokens and media   ·   slots, passes, prefix caches
        │
   Transformer               the model, written once against Backend
        │
     Backend                 abstract buffers, weights, cache and compute operations
    ╱       ╲
CpuBackend   CudaBackend     the readable specification   ·   kernels, driver, NVRTC, cuBLAS
```

- **One model definition, two backends.** The slow, simple CPU backend is the
  specification that GPU operations are tested against.
- **Weights mostly stay quantized** on the GPU; kernels are compiled at start with NVRTC.
- **Routes are timed.** Which kernel computes a product is timed on the model's own matrices at load.
- **Idiomatic Scala is the aim, not yet the state.** A test suite checks some of the
  [style rules](docs/style.md); parts of the code still read like Java.
- **Other languages stay outside the engine.** The start script and the installer are
  shell. The measuring tools in `tools/` are mostly Python and shell, and a release archive
  leaves them out. One test builds a stand-in for the GPU driver from C.

[docs/design.md](docs/design.md) goes through the packages and decisions.

## Documentation

| | |
|---|---|
| [Install](docs/install.md) · [details](docs/install-reference.md) | Getting it running, with libraries, paths and error messages |
| [Usage](docs/usage.md) | The command line |
| [Server](docs/server.md) | Start the server and connect Claude Code, Codex and other programs |
| [Server reference](docs/server-reference.md) | Every route, field, limit and error of the HTTP API |
| [Models](docs/models.md) · [tested cards](docs/tested.md) | What runs, on what, how fast |
| [Tuning](docs/tuning.md) | What the engine measures and chooses |
| [Limitations](docs/limitations.md) | Known limits |
| [Release notes](docs/release-notes.md) | What this version runs on, and what it needs |
| [Contributing](docs/CONTRIBUTING.md) · [design](docs/design.md) · [style](docs/style.md) · [testing](docs/testing.md) · [rules](docs/rules.md) | For contributors |
| [Model validation](docs/model-validation.md) | Model checks against reference implementations |

## Good to know

- **No human has read all of the code.** The agents wrote the tests as well as the code. Answers can be wrong: models
  make things up, and the engine can have errors of its own.
- **Not for production.** It has not been audited for security. The server has no authentication and no
  encryption; it listens on `127.0.0.1` unless told otherwise.
- **It works the GPU hard.** Cards can run at their power limit and sit at 90 °C and above under sustained load.
  Watch the temperature during long runs.

## Built on open source

The model formats and much of the maths come from the open-source world, above all
[llama.cpp and ggml](https://github.com/ggml-org/llama.cpp). Large parts of scallama were written with their source
as the reference and follow it closely, some functions step by step. The language
models that wrote scallama learned what they know from other people. [NOTICE](NOTICE) names the sources we know of.
Behind them are many experts whose names we don't know, and without their work this would not have been possible.
Thank you.

If something of yours is missing or credited wrongly, please
[open an issue](https://github.com/ksteverding/scallama/issues).

## Contributing

Share your [experience or benchmark results](https://github.com/ksteverding/scallama/issues/new?template=experience_report.md),
[report a bug](https://github.com/ksteverding/scallama/issues/new?template=bug_report.md) or
[suggest a feature](https://github.com/ksteverding/scallama/issues/new?template=feature_request.md).

Read the [contribution guide](docs/CONTRIBUTING.md) to see how to
[add a model](docs/CONTRIBUTING.md#add-a-model) and
[add a feature](docs/CONTRIBUTING.md#add-a-feature).
The [`dev` branch](https://github.com/ksteverding/scallama/tree/dev) holds the work between
versions; a pull request is based on it.

Please follow the [code of conduct](docs/CODE_OF_CONDUCT.md) and
[report security issues privately](docs/SECURITY.md).

## License

Apache License 2.0, see `LICENSE`: provided as is, without warranty (sections 7 and 8).

scallama is an independent project. Product names are trademarks of their owners. Model
weights are distributed separately under their own licenses; `scallama pull` names a
model's license where it is given, and keeping to it is the user's part.
