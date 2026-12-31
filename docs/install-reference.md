# Installing scallama: the details

The short path is [install.md](install.md). This page covers which libraries load and from
where, which toolkits and cards ran, where files are kept, and the common error messages.

## What is needed

| | Needed | Notes |
|---|---|---|
| Operating system | Linux, x86-64 or Arm64 | Arm64 ran on NVIDIA DGX Spark and an ASUS GX10 (GB10, CUDA 13.0). Windows and macOS are not supported: the engine loads CUDA by its Linux library names, and `bin/scallama` is a bash script |
| Java | 22 or newer; 25 recommended | A JRE is enough for an archive. Below 25 the JVM's ahead-of-time cache is left out, so starts are about 0.3 s slower |
| GPU | An NVIDIA GPU and its driver | Drivers 535 to 620 ran ([tested cards](tested.md)). Without a GPU, the CPU backend runs (below) |
| CUDA | NVRTC with its builtins library and the header `cuda_fp16.h`; cuBLAS where present | NVRTC 11.8 to 13.5 ran. The driver must support CUDA 12 or newer |
| Memory | The weights in GPU memory, and a Java heap of 6 GB by default | `SCALLAMA_HEAP=3g` (for example) sets the heap limit. A dense split starts the command again with the heap it needs when host RAM allows. Models larger than the card spill to host memory ([models.md](models.md)) |
| Optional | `ffmpeg` and `ffprobe` 6.0 or newer | For video and for sound that is not WAV. An older build is named at start, and video and compressed sound are refused. `SCALLAMA_FFMPEG_DIR` names their directory if they are not on the `PATH`. Only self-contained containers are read (MP4/MOV, Matroska/WebM, AVI, MPEG-TS, WAV, MP3, FLAC, Ogg, AAC, AIFF) |

A processor without fused multiply-add (Intel before Haswell, AMD before Piledriver) runs at
full speed, but its results can differ from other machines in the last digits.

### Which CUDA

The engine compiles its kernels at start with NVRTC, CUDA's compiler library. It needs no
`nvcc` and no `libcudart`.

`--gpu N` selects a visible CUDA device by ordinal (default 0, which CUDA gives to the
fastest). Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` to count as `nvidia-smi` does;
`CUDA_VISIBLE_DEVICES` hides or reorders devices. The first line of
`serve` and `chat` names the device, and so do the figures after an answer.

**What it loads:**

- the driver, `libcuda.so.1` (part of the NVIDIA driver, not the toolkit);
- NVRTC: `libnvrtc.so`, `.so.13`, `.so.12` or `.so.11.2`, with its matching `libnvrtc-builtins.so`;
- cuBLAS: `libcublas.so`, `.so.13`, `.so.12` or `.so.11`, with `libcublasLt.so`. Without it the
  engine warns `cuBLAS unavailable, large batches will be slower` and goes on;
- NVML (`libnvidia-ml.so.1`, part of the driver) for power limit and temperature, where present.

**Where it looks:** `lib64` then `lib` in `$CUDA_HOME`, `$CUDA_PATH`, `/usr/local/cuda` and
`/opt/cuda`, then the system loader (`LD_LIBRARY_PATH`, `ldconfig`). Among the compilers
found, it takes the first whose targets reach the card and whose CUDA major version the
driver supports, preferring one that knows the card itself (`cuda/CompilerChoice.scala`).
cuBLAS is looked for first beside the chosen compiler. Headers are looked for in the
compiler's toolkit, the same roots, then `/usr/include` and `/usr/include/cuda`. Keep headers
with their compiler: NVRTC 11.8 fails with CUDA 13.5 headers.

**The full toolkit is not needed.** The kernels include one CUDA header, `<cuda_fp16.h>`.
With CUDA 13.1, these were enough beside the driver's own libraries: `libnvrtc.so.13`, `libnvrtc-builtins.so.13.1`,
`libcublas.so.13`, `libcublasLt.so.13` and `cuda_fp16.h` with `cuda_fp16.hpp` in an `include`
directory under `CUDA_HOME`. With 12.x, NVRTC also needs CCCL's headers
(`nv/target`): install the toolkit's headers whole.

**Take a toolkit at least as new as the card**, not necessarily the newest. With a toolkit
that knows the card, the first start compiles the card's own code and keeps it (9.4 s on an
RTX A4000). An older toolkit works too: the engine compiles for the newest target it has
below the card, and the driver translates that code on first use. New toolkits drop old
cards, so check the release notes first.

| Cards | Compute capability | Toolkits | Ran here |
|---|---|---|---|
| Kepler | 3.5, 3.7 | Removed in CUDA 12.0 | No: [Kepler drivers end at R470](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html), and the engine needs CUDA 12 driver APIs (525.60.13 or newer) |
| Maxwell, Pascal, Volta | 5.x, 6.x, 7.0, 7.2 | Removed in CUDA 13.0 ([release notes](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)): use 12.x | GTX TITAN X, Tesla P100, Quadro P2000, TITAN V with 12.x. With CUDA 13 the engine refuses such a card and says why |
| Turing, Ampere | 7.5, 8.0, 8.6 | | 12.4 to 13.1 |
| Ada, Hopper | 8.9, 9.0 | From CUDA 11.8 | RTX 4090 with 11.8 to 13.5 |
| Blackwell | 10.0, 12.0 | From CUDA 12.8 ([release notes](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)) | RTX 5060: own code with 12.8, `sm_90` code with 12.4 |
| GB10 (DGX Spark) | 12.1 | | 13.0 |

### Shared CPU and GPU memory

On an integrated device such as DGX Spark, the card's free memory is what the host has
available (Linux `MemAvailable`, including file cache, within the process's memory limits),
less a sixteenth of total memory and the uncommitted Java heap, kept for the host. GPU
allocations and pinned buffers must leave that reserve. A smaller `SCALLAMA_HEAP` shrinks the
reserve. See [NVIDIA's notes](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html).

### The CPU backend

`--backend cpu` runs on the processor with nothing of CUDA. It is the engine's readable
specification, not a fast path: llama3.2:1b makes a few tokens/s where an RTX A4000
makes about 220. Most dense models have their weights as 32-bit numbers in the Java heap; experts
stay as the file stores them. Raise `SCALLAMA_HEAP` for larger models or contexts. The heap grows with `--context`: llama3.2:1b needs about 6g at
its default context, 8g at 16K and 16g at 128K. `pull`, `list` and `inspect` need no GPU. For repeated CPU embeddings, run `serve --backend cpu` with a
JDK that has [the vector module](tuning.md).

## Install from the archive

The archive holds `bin/scallama`, the jars (`lib/`), `install.sh`, `LICENSE`, `NOTICE`, the
README and `docs/`. It holds no native code and needs neither sbt nor the sources. The
[releases page](https://github.com/ksteverding/scallama/releases) offers it; `sbt dist` builds it from a checkout.

```sh
tar -xzf scallama-0.5.0.tar.gz
scallama-0.5.0/bin/scallama version      # scallama 0.5.0
```

`bin/scallama` runs from anywhere, or from a link on the `PATH`; it finds its jars through
the link. It takes Java from `$JAVA_HOME`, else the `PATH`. A JVM started with the vector
module prints the JDK's incubator warning; that is expected.

## Build from source

Use JDK 25 (22 or newer) and any recent [sbt](https://www.scala-sbt.org/download/) launcher.
In a clone:

```sh
bin/scallama --rebuild version     # build the jar and run it
sbt dist                           # write target/scallama-0.5.0.tar.gz
```

`bin/scallama` builds on first use; pass `--rebuild` as the first argument after a change.
The version is set in `build.sbt`. A build in a git checkout adds its commit
(`scallama 0.5.0 (commit …)`), with `+changes` for a modified tree; a build from a source
archive names the version alone.

## Getting a model

`--model M` takes either:

- **a GGUF file** by path. Tensor types read: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
  Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, MXFP4,
  NVFP4, Q1_0 and Q2_0 (`gguf/Gguf.scala`). F8_E4M3 is read only for a token table with its
  F32 scale. An image model whose file has no image encoder also
  needs its projector (`--projector F`); a tuned Qwen4 file without its n-gram table needs
  `--ngram-table F`. Of a split GGUF give the first part
  (`…-00001-of-00003.gguf`); the others have to lie beside it under their own names.
- **the name of a model in a local Ollama store**, such as `llama3.2:1b`, as `scallama pull`
  or `ollama pull` left it (`hf.co/OWNER/REPO:TAG` for Hugging Face). Stores are searched in
  this order: `$OLLAMA_MODELS`, `/var/lib/ollama`, `/usr/share/ollama/.ollama/models`,
  `~/.ollama/models`. The first manifest found for a name wins.

`scallama pull` writes to the first writable store in that order (usually the user's) and
says if an earlier store shadows the name. Downloads are checked against their SHA-256
digests, resume from a `.part` file where the registry allows, and reuse blobs from other
stores by hard or symbolic link. Concurrent pulls into one store are safe. A chat-template
layer over 1 MiB is refused before it is downloaded.

For a split GGUF, `scallama pull hf.co/OWNER/REPO:Q4_K_M` reads the
[Hub file list](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api#huggingface_hub.HfApi.model_info).
It looks for one set of numbered files such as `Q4_K_M/model-Q4_K_M-00001-of-00003.gguf`.
All must have a size and a SHA-256 digest. The pull checks space for the remaining bytes,
downloads one file at a time from the same
[revision](https://huggingface.co/docs/huggingface_hub/en/guides/download),
and checks the part count in the first file before fetching the rest. Repeat the same
command after an interruption. A changed file has a different digest and starts afresh.
An image or sound encoder in the repository (`mmproj-….gguf`) comes along, as with a model
in one file: the one of the same quantization, else Q8_0, F16, BF16 or F32 in this order.
A separate draft file is not fetched. Download it and name it with `--draft`.

Split models go under `scallama/` inside the selected store. Its `blobs/` holds each file
by digest and numbered links to the parts. Its `manifests/` gets the name only after every
digest and the assembled GGUF have been checked. A failed update leaves the previous
model available. Older files may remain on disk. In each store an existing registry
manifest takes precedence. If it already has that name, choose another store with
`OLLAMA_MODELS` for the split model. For a split model that another program stored as
several unnamed layers, give the path to the first numbered file instead.

## Where it keeps files

| What | Where | Notes |
|---|---|---|
| Compiled kernels, measurements, the JVM's cache | `$XDG_CACHE_HOME/scallama`, by default `~/.cache/scallama` | `SCALLAMA_CACHE_DIR=DIR` names another; `SCALLAMA_CACHE_DIR=` (empty) keeps nothing. Safe to delete at any time. Where `HOME` is not your account's own home, the compiled kernels still go to the account's, and `--uninstall` leaves them |
| The driver's translated kernels | `~/.nv/ComputeCache` | Shared with every CUDA program; `CUDA_CACHE_PATH` moves it |

`SCALLAMA_AOT=0` leaves out only the JVM's cache. With neither `XDG_CACHE_HOME` nor `HOME`
set, set one of them or `SCALLAMA_CACHE_DIR`. The installer's `PREFIX` defaults to
`$HOME/.local`; without `HOME` it has to be given. Models go to the chosen store; `--speak` and `--read-out` write the files
named.

To remove scallama, see [install.md](install.md#remove-it); delete a clone or unpacked
archive and the cache directory by hand.

## When it fails

| Message | Meaning | What to do |
|---|---|---|
| `install.sh: no scallama_3-VERSION.jar in …/lib: this release is damaged…` | The unpacked release is incomplete | Unpack it again; nothing was changed |
| `no java found; …` or `… is Java 21; scallama needs 22 or newer` | No Java, or too old | Install Java 25, or set `JAVA_HOME` |
| `could not load any of: libcuda.so.1, libcuda.so …` | No NVIDIA driver library | Install the driver, or use `--backend cpu` |
| `scallama needs CUDA 12 driver APIs` | The driver is too old | Install driver 525.60.13 or newer, or use `--backend cpu` |
| `cuInit failed: CUDA_ERROR_NO_DEVICE (100)` | The driver sees no GPU | Check `nvidia-smi`; pass the GPU into the container |
| `could not load any of: libnvrtc.so, …` | No usable NVRTC | Install the toolkit; set `CUDA_HOME` or add its `lib64` to `LD_LIBRARY_PATH` |
| `compiling attention.cu failed: … could not open source file "cuda_fp16.h"` | NVRTC found, header not | Set `CUDA_HOME` to the directory with `include/cuda_fp16.h` |
| `cuBLAS unavailable, large batches will be slower` | A warning | Install cuBLAS matching NVRTC for long prompts and many requests |
| `The CUDA compiler (NVRTC 12.4) has no target for compute capability 12.0: the kernels are compiled for sm_90…` | A note: the toolkit is older than the card | A newer toolkit starts faster the first time |
| `no CUDA compiler (NVRTC) fits this card and driver: …` | Every toolkit is too new for the card or the driver | Install a 12.x toolkit beside it, or point `CUDA_HOME` at one |
| `The model does not fit this GPU: with a context of N it needs at least … A context of M or less may fit…` | Checked before loading | The `--context` it names, a smaller `--parallel`, `--kv-cache q8`, a smaller model; stop other GPU programs |
| `out of GPU memory: needed … MB, … MB free…` | Model, context or requests do not fit (a conversation ends only the turn) | As above; `ollama stop M` unloads an Ollama model |
| `'M' is neither a file nor a model in a local store: scallama pull M fetches it` | No such model | `scallama pull M`, check the name, or set `OLLAMA_MODELS` |
| `the Java heap is full (it is 6g). Start again with a larger one…` | `--backend cpu` with too small a heap | `SCALLAMA_HEAP=12g` (the message suggests a size), or a smaller `--context` |
| `The JVM heap limit is … Relaunch bin/scallama with SCALLAMA_HEAP=…` | A dense split needs more heap than the JVM has | Leave `SCALLAMA_HEAP` unset so the launcher starts again with the heap host RAM allows, set `SCALLAMA_HEAP` to a larger value, or reduce `--context` or `--parallel` |
| `the host has no memory for this outside the Java heap…` | Native host memory ran out | Close other programs, or a smaller `--context` |
| `cannot listen on 127.0.0.1 port 8080: Address already in use…` | The port is taken (checked before loading) | Stop the other program, or `--port N` (0 for any free port) |
| `cannot listen on … : Cannot assign requested address…` | Not this machine's address | A local `--host` |
| `cannot listen on … : Permission denied…` | A port below 1024, which the system keeps for itself | A `--port` of 1024 or more |
| `there is no address for 'HOST'…` | The host name does not resolve | Check `--host` |
| `no permission to read or write PATH…` | A model, media, request or output file is not accessible | Fix permissions, or run as the owner |
| `None of the model stores can be written: PATH (REASON)…` | `pull` found no writable store | Free space, or set `OLLAMA_MODELS` to a folder of yours |
| `no such file: PATH` | The file of an option such as `--model`, `--projector`, `--image`, `--audio`, `--video`, `--request` or `--ngram-table` is missing | Check the path |
