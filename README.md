<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" width="300" alt="scallama">
  </picture><br>
  Scala 3 inference for GGUF models on NVIDIA GPUs
</h1>

scallama is an LLM inference engine written in Scala 3. It loads GGUF models, runs them on
an NVIDIA GPU, and serves them over an OpenAI-compatible HTTP API. In the engine, everything
but the GPU kernels is Scala. The GPU is reached through the JDK's foreign function API, with
no native code to build.

**Written by language models.** LLM coding agents wrote the code, tests and documents: mostly
Anthropic's Claude, with parts by OpenAI's Codex, Google's Gemini and DeepSeek, and small parts by
a few others. A human owner directed them, set the goals and read the results; no human has read all of the code. It is an
experiment in how far such agents get, not a product. Read [Good to know](#good-to-know) before
you leave it running.

**Built on other people's work.** The file format, the quantized formats and how most of these
models are computed come from [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp). The
agents read that source and followed it closely, in places function by function; without it this
project would not exist. The
models, their prompt formats and most of the methods are other people's too.
[NOTICE](NOTICE) lists what came from where.

## What it does

- **Runs recent GGUF models.** Qwen4 35B, Qwen3.8 27B, Qwen3.5, Qwen3-Coder, Gemma 4, GPT-OSS,
  Granite 4.2, LFM3 and Phi 4, and the older Llama, Mistral, Gemma and Qwen ones; embedding and
  decision models too. Images, sound and video in questions, and spoken answers, where the model
  can. The server speaks OpenAI's chat, completions and Responses protocols and Anthropic's Messages,
  so Claude Code and Codex work with it, with streaming, reasoning, tool calls, JSON by schema and
  log probabilities. [Which models](docs/models.md)
- **Picks its kernels by timing them.** When a model loads, the engine times several ways to
  compute the same thing on the model's own weights and keeps the choices for the next start.
  Short timings are noisy: two first starts can choose differently and differ in speed.
  [Tuning](docs/tuning.md)
- **Models larger than the card.** gpt-oss:120b (65 GB) answers at 67 to 86 tokens/s
  on a 24 GB RTX 4090 once the engine knows which experts it needs, and at 32 to 61 while
  it learns that at the first load. Dense models split between card and processor, and
  draft models and built-in assistants can speed up large ones.
  [Larger than the card](docs/models.md#models-larger-than-the-gpu-mixture-of-experts)
- **Nothing native to build.** The release archive is about 26 MB, and the kernels are
  compiled on your machine, for your card, at first start. More than 40 card types, from a
  GTX 1650 (4 GB) to the RTX 5090, A100 and GB10 (DGX Spark, Arm64), ran it at some point, most
  of them a release candidate of 0.1.0. Later versions were tested on a few cards each.
  [Tested cards](docs/tested.md)
- **Reuses what it has read.** Requests with the same beginning read it once.
  A conversation that loses its slot can wait in host memory and come back from there
  instead of being read again. Where the card is short, many models can use an 8-bit key/value cache.
  [Key/value cache](docs/server.md#keyvalue-cache)
- **Several requests at once.** Up to 32 requests are decoded together.
  On an RTX 4090 qwen3.8:27b gives 52 tokens/s for one request and 181 for four; on a 6 GB
  GTX 1660 a small model, llama3.2:1b, gives 116 and 428. [The server](docs/server.md)
- **Tested, by its own authors.** There are more than 5,000 tests, written by the same agents
  as the code. They compare GPU operations with a plain processor version. About 1,900 of them
  need a GPU or a model file and are skipped without. Many models were also compared with a
  reference implementation, some more thoroughly than others, and some not at all.
  [Testing](docs/testing.md) · [model validation](docs/model-validation.md)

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

Generation speed in tokens a second, for one request and for four at once, on a warm card. Each
request is a chat answer of 400 tokens. Measured on 22 December 2026 with the code of 0.1.0, on two
machines of our own; not measured again since:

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

The two Gemma 4 models draft with the assistant that comes with them. The row of qwen3.8:27b is
without the prediction layer that its file brings: with it, which is the default, one request
gets [90 to 122](docs/server.md#prediction-layer). gpt-oss:120b, a 65 GB
model, answered at 67 to 86 tokens/s on the same 24 GB RTX 4090 (21 December 2026), its experts in
host memory.

**The same model on 38 rented cards**, with one and with four requests. It is llama3.2:1b, an
older and very small model, because it fits on every one of them:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-dark.svg">
  <img src="docs/images/cards-light.svg" alt="Bar chart: llama3.2:1b on 38 cards, from 80 tokens a second on a Quadro P2000 to 818 on an RTX 5090 with one request">
</picture>

How these were measured, and figures for more models and cards, are in
[docs/tested.md](docs/tested.md) and [docs/models.md](docs/models.md). The chart's values
live in `tools/measure/charts.py` in the source tree, which draws it.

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
| [Server](docs/server.md) | The HTTP API |
| [Models](docs/models.md) · [tested cards](docs/tested.md) | What runs, on what, how fast |
| [Tuning](docs/tuning.md) | What the engine measures and chooses |
| [Limitations](docs/limitations.md) | Known limits |
| [Release notes](docs/release-notes.md) | What this version runs on, and what it needs |
| [Contributing](docs/CONTRIBUTING.md) · [design](docs/design.md) · [style](docs/style.md) · [testing](docs/testing.md) · [rules](docs/rules.md) | For contributors |
| [Model validation](docs/model-validation.md) | Model checks against reference implementations |

## Good to know

- **It works the GPU hard.** Cards can run at their power limit and sit at 90 °C and above
  under sustained load. Watch the temperature during long runs.
- **Not for production.** It was tested on the cards in [docs/tested.md](docs/tested.md) and
  the models in [docs/models.md](docs/models.md), and has not been audited for security. The server has
  no authentication and no encryption; it listens on `127.0.0.1` unless told otherwise.
- **Answers can be wrong.** Models make things up, and an engine written by models can add
  errors of its own. See [docs/limitations.md](docs/limitations.md).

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

## License and credits

Apache License 2.0, see `LICENSE`: provided as is, without warranty (sections 7 and 8).

[llama.cpp and ggml](https://github.com/ggml-org/llama.cpp) defined the file format, the
quantization schemes and many of the model conventions used here, and were the reference
throughout. Some ideas for running large models on small cards were learned from other open
projects, among them qwen4_fast, Strata and Extensa. `NOTICE` credits them, the model authors,
papers and libraries this work builds on. Thank you all. If something of yours is missing or
credited wrongly, please [open an issue](https://github.com/ksteverding/scallama/issues).

scallama is an independent project. Product names are trademarks of their owners. Model
weights are distributed separately under their own licenses; `scallama pull` names a
model's license where it is given, and keeping to it is the user's part.
