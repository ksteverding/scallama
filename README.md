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
Anthropic's Claude, with parts by OpenAI's Codex, Google's Gemini and DeepSeek. A human owner
directed them, set the goals and read the results. It is an experiment in how far such agents
get, not a product. Read [Good to know](#good-to-know) before you leave it running.

## Highlights

- **Tunes itself to your card.** When a model loads, the engine times its kernels on the
  model's own weights, measures the card and watches whether the power limit holds it
  back. It keeps what it learned for the next start, and no flag is needed for speed.
  [Tuning](docs/tuning.md)
- **Models far larger than the card.** gpt-oss:120b (65 GB) answers at 67 to 86 tokens/s
  on a 24 GB RTX 4090 once the engine knows which experts it needs, and at 32 to 61 while
  it learns that at the first load. Dense models split between card and processor, and
  draft models and built-in assistants speed up large ones.
  [Larger than the card](docs/models.md#models-larger-than-the-gpu-mixture-of-experts)
- **One build for every card.** Nothing native to build: the release archive is 22 MB of
  JVM code, and the kernels are compiled on your machine, for your card, at first start.
  Tested on more than 40 card types, from a GTX 1650 (4 GB) and Pascal-era Quadros to the
  RTX 5090, A100 and GB10 (DGX Spark, Arm64), with one API and the same model behaviour on
  all of them. [Tested cards](docs/tested.md)
- **Memory that looks after itself.** Requests with the same beginning share their cache.
  A conversation that loses its slot is parked in host memory and comes back from there
  instead of being read again. An 8-bit key/value cache is chosen when the card is short.
  [Key/value cache](docs/server.md#keyvalue-cache)
- **Many requests at once, also on small cards.** Up to 32 requests are decoded together.
  llama3.2:1b gives 116 tokens/s for one request and 428 for four on a 6 GB GTX 1660, and
  818 and 2,847 on an RTX 5090. [The server](docs/server.md)
- **Many models, one API.** Qwen 3, 3.5 and 4, GPT-OSS, Llama 3, Mistral, Gemma 2, 3 and 4,
  Granite, Phi, LFM, embedding and decision models; images, sound and video in questions,
  and spoken answers. The server is OpenAI-compatible, with streaming, reasoning, tool
  calls, JSON by schema and log probabilities. [Which models](docs/models.md)
- **Checked in the open.** More than 3,400 tests. Every GPU operation is tested against a
  plain processor version, model answers against reference implementations, and release
  candidates on rented cards. [Testing](docs/testing.md) ·
  [model validation](docs/model-validation.md)

## Quick start

```sh
git clone https://github.com/ksteverding/scallama
cd scallama && ./install.sh
scallama pull llama3.2:1b                           # fetch a model
scallama run llama3.2:1b "Why is the sky blue?"     # one answer
scallama run llama3.2:1b                            # a conversation (/help lists its commands)
scallama serve --model llama3.2:1b                  # OpenAI-compatible, on 127.0.0.1:8080
```

You need Linux (x86-64 or Arm64), Java 22 or newer (25 recommended), an NVIDIA driver and
CUDA 12 or 13. Building from a clone also needs [sbt](https://www.scala-sbt.org/download/);
a [release archive](https://github.com/ksteverding/scallama/releases) does not.
`scallama pull` takes Ollama names and Hugging Face GGUF repositories (`hf.co/OWNER/REPO`);
models already in a local Ollama store, and GGUF files by path, work too. Without a GPU,
`--backend cpu` runs slowly. [Installing](docs/install.md)

## Performance

Generation speed in tokens a second, for one request on a warm card. Each row is one model on
one card:

| Model | Card | Tokens/s | Note |
|---|---|---:|---|
| llama3.2:1b | RTX 5090 | 818 | the fastest of the 38 rented cards in the chart below |
| llama3.2:1b | Quadro P2000 | 80 | the slowest of them |
| gpt-oss:20b | RTX 4090 | about 190 | |
| gpt-oss:20b | RTX A4000 | 73 | |
| qwen4:35b-a3b | RTX 4090 | about 150 | Q4_K_M, a mixture of experts |
| gpt-oss:120b | RTX 4090 | 67 to 86 | a 65 GB model on a 24 GB card, its experts in host memory; 32 to 61 at the first load, while the engine learns which experts the model uses |
| llama3.3:70b | RTX 4090 | about 2.4 | a 42 GB model on a 24 GB card, its layers in host memory; about 4 with llama3.2:1b as a draft |

llama3.2:1b on 38 rented cards, with one and with four requests:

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
  specification; every GPU operation is tested against it.
- **Weights mostly stay quantized** on the GPU; kernels are compiled at start with NVRTC.
- **Measured, not assumed.** The fastest route is timed on the model's own matrices at load.
- **Scala as Scala.** Opaque types, enums, case classes, `Option` and `Either`; a test
  suite holds the sources to the [style rules](docs/style.md).
- **Other languages stay outside the engine.** The start script and the installer are
  shell. The measuring tools in `tools/` are mostly Python and shell, and a release archive
  leaves them out. One test builds a stand-in for the GPU driver from C.

[docs/design.md](docs/design.md) goes through the packages and decisions.

## Documentation

| | |
|---|---|
| [Install](docs/install.md) · [details](docs/install-reference.md) | Getting it running, and every library, path and error message |
| [Usage](docs/usage.md) | The command line |
| [Server](docs/server.md) | The HTTP API |
| [Models](docs/models.md) · [tested cards](docs/tested.md) | What runs, on what, how fast |
| [Tuning](docs/tuning.md) | What the engine measures and chooses |
| [Limitations](docs/limitations.md) | Known limits |
| [Release notes](docs/release-notes.md) | What this version runs on, and what it needs |
| [Contributing](docs/CONTRIBUTING.md) · [design](docs/design.md) · [style](docs/style.md) · [testing](docs/testing.md) · [rules](docs/rules.md) | For contributors |
| [Model validation](docs/model-validation.md) | Model checks against reference implementations |

## Good to know

- **It works the GPU hard.** Cards run at their power limit and can sit at 90 °C and above
  under sustained load. Watch the temperature during long runs.
- **Not for production.** It was tested only on the cards and models in
  [docs/tested.md](docs/tested.md) and has not been audited for security. The server has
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

The file formats, quantization schemes and model conventions implemented here were defined
by [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp), which served as the
reference throughout. `NOTICE` credits the model authors, papers and libraries this work
builds on.

scallama is an independent project. Product names are trademarks of their owners. Model
weights are distributed separately under their own licenses; `scallama pull` names a
model's license where it is given, and keeping to it is the user's part.
