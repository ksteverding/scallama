# Installing scallama

Four steps from nothing to a first answer. Linux only (x86-64, or Arm64 as on DGX Spark).
The details behind each step are in [install-reference.md](install-reference.md).

## 1. Check what you need

| You need | Check with | If it is missing |
|---|---|---|
| An NVIDIA GPU and driver for CUDA 12 or newer | `nvidia-smi` | Install the NVIDIA driver for your distribution |
| The CUDA toolkit 11.8 to 13 | `ls /usr/local/cuda/include/cuda_fp16.h` (or `/usr/include`) | [NVIDIA's download](https://developer.nvidia.com/cuda-downloads). Take one at least as new as your card. Maxwell, Pascal and Volta cards (GTX 900 and 10 series, TITAN V) need 12.x; older ones do not run |
| Java 22 or newer (25 recommended) | `java -version` | Any JDK or JRE, for example [Temurin](https://adoptium.net) |

Java needs no administrator rights: unpack a JRE into your home directory and name it in
`JAVA_HOME` (on Arm64, write `aarch64` for `x64`):

```sh
mkdir -p ~/opt/java
curl -L https://api.adoptium.net/v3/binary/latest/25/ga/linux/x64/jre/hotspot/normal/eclipse | tar -xz -C ~/opt/java --strip-components=1
echo 'export JAVA_HOME="$HOME/opt/java"' >> ~/.profile
export JAVA_HOME="$HOME/opt/java"
```

If the toolkit is not in `/usr/local/cuda`, set `export CUDA_HOME=/path/to/cuda`.
With several GPUs, `--gpu N` picks one ([device order](install-reference.md#which-cuda)).

No GPU? Add `--backend cpu` to model commands. It is slow and keeps weights in the Java
heap (6 GB by default; `SCALLAMA_HEAP=12g scallama …` sets the limit). `tune` needs CUDA;
`pull`, `list` and `inspect` need no GPU at all.

On DGX Spark, GB10 and other cards that share the host's memory, see
[shared CPU and GPU memory](install-reference.md#shared-cpu-and-gpu-memory).

## 2. Get scallama

From a clone (needs [sbt](https://www.scala-sbt.org/download/) and a JDK; the first build
takes a few minutes):

```sh
git clone https://github.com/ksteverding/scallama
cd scallama && ./install.sh
```

From a release archive of the [releases page](https://github.com/ksteverding/scallama/releases) (no sbt needed):

```sh
tar -xzf scallama-0.3.6.tar.gz
scallama-0.3.6/install.sh
```

The installer needs no administrator rights. It links `scallama` into `~/.local/bin` and
checks Java, `nvidia-smi`, the CUDA header and the `PATH`. If it says the bin directory is
missing from your `PATH`:

```sh
export PATH="$HOME/.local/bin:$PATH"
```

Without the installer, run `bin/scallama` in a clone (it builds on first use; pass
`--rebuild` first after a code change) or in an unpacked archive.

## 3. Get a model

```sh
scallama pull qwen3.5:4b       # 3.3 GB
```

`scallama pull` takes Ollama's names and Hugging Face GGUF repositories (`hf.co/OWNER/REPO`).
Other ways:

- **With Ollama installed:** `ollama pull qwen3.5:4b`, then use the same name. scallama
  reads the Ollama model store directly, even with the daemon stopped.
- **A GGUF file** by its path: `--model ./some-model.gguf`.

[models.md](models.md) lists what runs. Start with a small one: `qwen3.5:0.8b` (1.3 GB) where
the card has 4 GB or less.

## 4. Run it

```sh
scallama run qwen3.5:4b "Why is the sky blue?"      # one answer
scallama run qwen3.5:4b                             # a conversation (/help, /clear, /bye)
scallama serve --model qwen3.5:4b                   # OpenAI-compatible server on 127.0.0.1:8080
scallama bench --model qwen3.5:4b                   # what was chosen for this GPU, and how fast
scallama help                                       # the essentials; help all has everything
```

The first start on a GPU compiles kernels and takes longer; it says so:

```
Preparing scallama for this GPU so future sessions start faster
  kernels   3 of 3 in 37 s
```

That took between 7 s and 67 s on the machines tested: it depends on the host's processor and
on the toolkit. The step comes again where something new is needed: the first start of
another model, the first `serve`, the first measurements (`trials … measured`).
Later starts take a few seconds: 3 to 10 s to a short answer, by the size of the model, and
15 s at best on the slowest of four hosts tested ([tested cards](tested.md#the-cards)). Cards under load run hot;
see [Good to know](../README.md#good-to-know).

## If something fails

| You see | Do this |
|---|---|
| `no java found` or `is Java 21; scallama needs 22 or newer` | Install Java 25, or set `JAVA_HOME` ([step 1](#1-check-what-you-need)) |
| `could not load any of: libcuda.so.1 …` | Install the NVIDIA driver, or use `--backend cpu` |
| `scallama needs CUDA 12 driver APIs` | Install [driver 525.60.13 or newer](https://docs.nvidia.com/cuda/archive/12.0.0/cuda-toolkit-release-notes/index.html#cuda-driver), or use `--backend cpu` |
| `cuInit failed: CUDA_ERROR_NO_DEVICE` | Check `nvidia-smi`; in a container, pass the GPU in |
| `could not load any of: libnvrtc.so …` | Install the toolkit, or set `CUDA_HOME` |
| `could not open source file "cuda_fp16.h"` | Set `CUDA_HOME` to the directory with `include/cuda_fp16.h` |
| `no CUDA compiler (NVRTC) fits this card and driver: …` | Every toolkit found is too new for the card or the driver: install 12.x and point `CUDA_HOME` at it |
| `The model does not fit this GPU: …` | Use the `--context` the message names, if it names one, or a smaller model |
| `out of GPU memory` | Smaller model or `--context`; stop other GPU programs (`ollama stop MODEL`) |
| `is neither a file nor a model in a local store` | `scallama pull` it, or check the path |

A note that the compiler "has no target for compute capability …" and that kernels "are
compiled for sm_…, which the driver translates" is not an error:
the toolkit is older than the card. One at least as new as the card makes the first start faster.
Every message is in [the details](install-reference.md#when-it-fails).

## Remove it

```sh
~/.local/share/scallama/0.3.6/install.sh --uninstall
```

Pass `--uninstall` as the only argument. This removes the command, the installed files and
the default cache (`${XDG_CACHE_HOME:-~/.cache}/scallama`). It leaves a cache named by `SCALLAMA_CACHE_DIR`, the model stores,
an unpacked archive and, where `HOME` is not your account's own home, the compiled kernels
([where it keeps files](install-reference.md#where-it-keeps-files)). Set `PREFIX` to select another installation.
