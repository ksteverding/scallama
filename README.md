<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
    <img src="docs/images/logo-light.svg" width="300" alt="scallama">
  </picture><br>
  Scala 3 inference for GGUF models on NVIDIA GPUs
</h1>

scallama is an LLM inference engine written in Scala 3. It loads GGUF models, runs them on
an NVIDIA GPU, and serves them over an OpenAI-compatible HTTP API. Everything but the GPU
kernels is Scala. The GPU is reached through the JDK's foreign function API, with no native
code to build.

**Written by language models.** LLM coding agents (mostly Anthropic's Claude, partly OpenAI's
Codex) wrote the code, tests and documents, directed by a human owner who set the goals and
read the results. It is an experiment in how far such agents get, not a product. Read
[Good to know](#good-to-know) before you leave it running.

## Highlights

- **Many model families.** Qwen 3, 3.5 and 4, GPT-OSS, Llama 3, Mistral, Gemma 2, 3 and 4,
  Granite, Phi, LFM, embedding models (BERT, Nomic, Qwen3-Embedding, EmbeddingGemma) and
  decision models. [Which models](docs/models.md)
- **From 4 GB cards to DGX Spark.** Tested on 37 card types, from a GTX 1650 (4 GB) and
  Pascal-era Quadros to the RTX 5090, A100 and GB10 (DGX Spark, Arm64). One API and the
  same model behaviour on all of them. [Tested cards](docs/tested.md)
- **An OpenAI-compatible server.** Chat and completions with streaming, reasoning, tool
  calls, JSON by schema and log probabilities; embeddings; up to 32 requests decoded
  together. [The server](docs/server.md)
- **Beyond text.** Images, sound and video in questions, and spoken answers, with the
  models made for them.
- **Models larger than the card.** Dense and mixture-of-experts models spill into host
  memory; an 8-bit key/value cache, shared prompt prefixes and parked conversations stretch
  memory further.
- **The engine chooses.** It measures the GPU it runs on and picks its kernels itself.
  Draft models and built-in assistants speed up larger models. [Tuning](docs/tuning.md)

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

Generation speed for one request on a warm card:

| Model | Card | Tokens/s |
|---|---|---:|
| llama3.2:1b | Quadro P2000 → RTX 5090 | 77 → 799 |
| gpt-oss:20b | RTX 4090 / RTX A4000 | about 190 / 73 |
| qwen4:35b-a3b (Q4_K_M, mixture of experts) | RTX 4090 | about 150 |
| gpt-oss:120b (65 GB, experts in host memory) | RTX 4090 (24 GB) | 42–53 at first load, up to 86 after a restart with saved expert history |
| llama3.3:70b (42 GB, layers in host memory) | RTX 4090 (24 GB) | 2.4 alone, about 4 with a llama3.2:1b draft |

llama3.2:1b on 37 rented cards, with one and with four requests:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/cards-dark.svg">
  <img src="docs/images/cards-light.svg" alt="Bar chart: llama3.2:1b on 37 cards, from 77 tokens a second on a Quadro P2000 to 799 on an RTX 5090 with one request">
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
| [Design](docs/design.md) · [style](docs/style.md) · [testing](docs/testing.md) · [rules](docs/rules.md) | For contributors |
| [Model validation](docs/model-validation.md) | Model checks against reference implementations |

## Good to know

- **It works the GPU hard.** Cards run at their power limit and can sit at 90 °C and above
  under sustained load. Watch the temperature during long runs.
- **Not for production.** It was tested only on the cards and models in
  [docs/tested.md](docs/tested.md) and has not been audited for security. The server has
  no authentication and no encryption; it listens on `127.0.0.1` unless told otherwise.
- **Answers can be wrong.** Models make things up, and an engine written by models can add
  errors of its own. See [docs/limitations.md](docs/limitations.md).

## License and credits

Apache License 2.0, see `LICENSE`: provided as is, without warranty (sections 7 and 8).

The file formats, quantization schemes and model conventions implemented here were defined
by [llama.cpp and ggml](https://github.com/ggml-org/llama.cpp), which served as the
reference throughout. `NOTICE` credits the model authors, papers and libraries this work
builds on.

scallama is an independent project. Product names are trademarks of their owners. Model
weights are distributed separately under their own licenses; `scallama pull` names a
model's license where it is given, and keeping to it is the user's part.
