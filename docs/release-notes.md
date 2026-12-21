# Release notes

## 0.1.0

The first public version. What scallama is, and what to know before you leave it running, is in
the [README](../README.md).

### What runs

- **Families:** Qwen 2.5, 3, 3.5, 3-VL and 4; GPT-OSS; Llama 3 and models in its format (Mistral,
  SmolLM2); Gemma 2, 3 and 4; Granite; Phi 3 and 4; LFM3; embedding models (BERT, Nomic,
  Qwen3-Embedding, EmbeddingGemma 2); decision models. The models that were checked, and how,
  are in [models.md](models.md#which-models-work).
- **Runs, not on the tested list:** gpt-oss:120b, gemma2:27b, gemma4:26b, phi3:medium and
  Flint 1.1. They load with a warning that tool calls, reasoning or the chat format may not
  behave as expected.
- **Opt-in:** Qwen4's prediction layer, which proposes the next token for the model to check
  (`--assistant auto`, one request at a time, the whole model on the card;
  [server.md](server.md#qwen4-prediction)).
- **Refused:** Inkling 2, in a sentence that says it has no engine pass yet; every
  family not named above, in one sentence that names the families the engine runs; the first
  `embeddinggemma:300m`; and a file whose vocabulary splits text in a way the engine does not
  know ([limitations.md](limitations.md#model-families-and-chat-formats)).

### Cards, drivers and toolkits

- Linux on x86-64 or Arm64, with an NVIDIA card from Maxwell (compute capability 5.0) to
  Blackwell and GB10 (DGX Spark). Without a card, `--backend cpu` runs slowly.
- NVIDIA driver 525.60.13 or newer (the CUDA 12 driver interface).
- CUDA toolkit 12 or 13: the engine compiles its kernels at start with the toolkit's NVRTC.
  (11.8 also ran, on an RTX 4090.) Maxwell, Pascal and Volta need 12.x; Blackwell's own code needs 12.8 or newer. The table is
  in [install-reference.md](install-reference.md).
- The cards that ran each release candidate, with their results and speeds, are in
  [tested.md](tested.md).

### Java and building

- Java 22 or newer; Java 25 is recommended, since it also keeps a start-up cache.
- An unpacked release needs no build tools. Building from the source needs [sbt](https://www.scala-sbt.org/download/);
  `install.sh` does both ([install.md](install.md)).
- A release builds without `-Werror`, so a newer JDK or Scala that adds a warning does not stop
  the build.

### The first start on a card

- **Kernels:** the first start compiles the GPU kernels for the card and says so (7 to 67 s on
  the machines tested); later starts take a few seconds ([tested cards](tested.md#the-cards)).
- **Measurements:** the first load of a model times the ways to compute its products and
  attention on the model's own matrices, and keeps the choices. A new driver, toolkit or
  version of the engine may measure again. `scallama tune` measures more, once, for a model
  that will serve many requests together ([tuning.md](tuning.md)).
- Compiled kernels and measurements live in `~/.cache/scallama` (or `$XDG_CACHE_HOME/scallama`,
  or `SCALLAMA_CACHE_DIR`). The directory is safe to delete; the next start measures again.

### Known limits

The full list, with what to do, is in [limitations.md](limitations.md). The main ones:

- The server has no sign-in and no encryption; it listens on `127.0.0.1` unless told otherwise.
- The same prompt can give a different answer when it is decoded together with other requests.
- A mixture-of-experts model split between card and processor does not repeat a greedy answer
  exactly.
- A model larger than the card reads long prompts slowly.
- Some models cannot call tools, and JSON schemas support only some rules.
- One model runs on one machine; several machines are planned.
- The code was written by language models and has not been audited for security.
