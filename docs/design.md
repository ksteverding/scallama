# Design

Architecture, package boundaries and core decisions of scallama. Per-device choices and
overrides are in [tuning.md](tuning.md); coding rules in [style.md](style.md).

```
Main / OpenAiServer          CLI and HTTP front ends; RequestParser reads requests into values
        │
     Engine ────────────── TextEncoder   one model, one worker thread · separate Engine for embeddings
   ╱        ╲
PromptEncoder  Scheduler     template, tokens and media   ·   slots, passes, prefix caches
        │
 Tokenizer · ChatTemplate · Sampler · image and audio encoders
        │
   Transformer               the model, written once against Backend
        │
     Backend                 abstract Buf / Weight / KvCache / Experts and ~15 operations
    ╱       ╲
CpuBackend   CudaBackend ── Kernels, DeviceMemory, ExpertCache ── Driver, Nvrtc, Cublas ── kernels/*.cu
```

## Packages

Import boundaries enforced by `RulesSuite`:

| Package | Contents |
|---|---|
| (root) | `Engine`, `PromptEncoder`, `Scheduler`, `Bench`, request/result ADTs, inline loop helpers, LRU cache |
| `gguf` | Memory-mapped GGUF v2/v3 parser with typed metadata access and `Dequant` reference decoders |
| `tokenizer` | BPE, SentencePiece, WordPiece and unigram tokenizers, streaming UTF-8, response readers, family `templates` |
| `model` | `Transformer` (forward pass and sessions), architectures and config, typed `Input`, speculative decoding, local store lookup |
| `backend` | `Backend` trait and `CpuBackend` reference specification |
| `cpu` | Multi-threaded packed expert and dense CPU kernels (Float32 and Q8 integer dots) |
| `cuda` | Typed `DevPtr` FFM bindings (Driver, NVRTC, cuBLAS), slab and scratch memory, kernel table, expert and KV caches, calibration, `CudaBackend` |
| `vision` | Image decoding and resizing, shared vision transformer, projectors |
| `audio` | WAV I/O, resampling, spectrograms, audio encoders, LFM3 vocoder |
| `video` | FFmpeg/FFprobe frame extraction and token layout |
| `decision` | Classification and scoring heads over hidden states |
| `pull` | Ollama's registry and Hugging Face GGUF download client |
| `sampling` | Temperature, top-k, top-p, grammar-constrained JSON and tool sampling |
| `server` | OpenAI-compatible HTTP server on `com.sun.net.httpserver.HttpServer` with virtual threads |

## Core design decisions

- **One model definition, two backends.** `Backend` abstracts `Buf`, `Weight`, `KvCache` and
  `Experts` by type members, so `Transformer` does not know where data lives. `CpuBackend` is
  the readable specification; every GPU kernel is tested against it (`BackendSuite`).
- **Functional edges, mutable core.** Requests, results, config and metadata are immutable
  ADTs (`Option`/`Either`/`Rejection`, no `null` or casts). Forward passes reuse scratch and
  KV buffers on the single engine worker thread.
- **Families by data, not branches.** Llama, Qwen2/3/3.5/4, Mistral, Granite, Gemma 2/3/4,
  Phi, LFM2/3, GPT-OSS and Flint share `Transformer`; metadata switches GQA, sliding windows,
  soft caps, borrowed KV, recurrent layers and expert routing.
- **Phi.** Phi 3 and 4 files store queries, keys and values as one tensor and the
  feed-forward gate and up halves as another; `FusedRows` reads them under the usual names
  without copying. The 128K files carry two sets of rotary factors (LongRoPE). Prompts are
  checked against Microsoft's tokenizers and templates (`PhiReferenceSuite`).
- **Quantized weights in VRAM.** Tensors upload from the mapped GGUF and dequantize on the
  fly. Weights up to 32 MiB share 128 MiB slabs (`WeightSlabs`) to avoid the driver's 2 MiB
  rounding per tensor.
- **Fit check before compiling.** `DeviceNeeds` and `Fits` lower-bound weights, scratch and
  initial KV, and fail fast with the largest context that fits.
- **Growing contexts and automatic Q8 KV.** A sequence's KV starts at 4,096 positions
  (`SessionCache.First`) and doubles up to the slot context, staging through host memory
  when old and new do not fit together (`CacheStorage`). With `--kv-cache auto`, 8-bit KV
  is chosen when FP16 would leave fewer than 8,192 positions a slot (`KvWanted.NativeFloor`)
  and the head widths have fast kernels (`Q8FastHeads`); `--exact`, `--stable-batching` and
  a named draft keep FP16.
- **Shared-prefix paged KV (`--prefix-sharing`).** Multi-slot text models share immutable
  64-token KV pages across slots (`KvPages`, `KvSlabs`, `PagePool`).
- **Adaptive multiplication routes.** Single-token decode uses warp-per-row integer dot
  products (DP4A at SM 6.1 and up); larger batches use integer tensor-core tiles (SM 8.0 and
  up) or FP16 cuBLAS with a cache of decoded weights (`DecodedWeights`). Load-time
  calibration (`Calibration`, `RowSharing`, `AttentionPlan`) picks routes per shape and gives
  its memory back (except on a dense split, whose budget counts it), so that a first start
  places a model as later starts do;
  `PowerLimit` and `Adaptive` react to throttling at run time.
- **CUDA graph replay.** Steady decode steps are captured and replayed as CUDA graphs
  (`Foresight`). Only top logits and sampled tokens come back per step.
- **Speculative decoding.** `--draft` models and Gemma 4 assistants draft bursts of adaptive
  length (`DraftLength`); prompt lookup proposes repeated n-grams from the request's own text.
- **Constrained output and sampled markers.** JSON schemas and strict tool calls constrain
  sampling (`ConstrainedSampler`). Where a format's call marker is a
  token of the vocabulary, its parser opens a call only on that token as sampled, so the
  marker spelled in plain text does not trigger a call. Llama 3 has no marker and writes its
  calls as plain JSON; a marker that is not one token is found in the text.
- **Stable batching and exact mode.** `--stable-batching` fixes block geometry so greedy
  output does not drift with batch width. `--exact` fixes reduction order and skips
  calibration and FP16 conversion. Attention scores are FP32, with an FP64 retry on overflow.
- **One worker thread, bounded HTTP ingress.** Each `Engine` owns one OS thread that keeps
  its CUDA context; the server uses virtual threads with admission permits, queue deadlines
  and response-memory reservations.

## Pages that come back

Causal attention-only models can continue past their cache by paging (`--at-context-end page`,
and the way `go-on` continues). Going on is the default for one request; `serve`, `bench` and
`tune` default to `stop` ([usage](usage.md)). A full cache splits into the pinned start of the prompt, a per-layer pool of
64-row pages (`KvPool`) and the ordered recent rows. A page that leaves the pool is copied
once to pinned host memory (`KvOut`, at most a quarter of host RAM across slots) and never
changes. Every page has a fingerprint of mean keys that the GPU scores against the queries;
the scores, decayed at each choice, rank the pages (`PageWorth`). Before attention, the out
pages worth most swap back into the slots of pool pages worth least: a prompt pass swaps
before it attends, decode swaps asynchronously between steps on a side stream. Past the
model's trained length, expired pages are dropped and the prompt start's keys are rotated
forward (`Backend.turnKv`). `--at-context-end forget` drops old rows with no pool.

## Parked conversations

When a server has more conversations than slots, a conversation whose slot is taken parks its
KV pages in pinned host memory (`ParkedStore`, `CudaKvParking`) and copies them back on its
next turn instead of reading its history again. Pages are written once, keyed by their tokens
and what came before. The store uses up to half of host memory above a reserve of one eighth;
the page used longest ago makes room. Pinned memory cannot be swapped, so a page is taken only
while the host keeps its reserve free.

Only a conversation that has come back is parked, since getting pinned memory and copying a
page takes longer than reading a short prompt again on a fast card. The store remembers where
every prompt ended (the key of its last whole page, `ParkedStore.arrived`) and, once a later
prompt goes on from there, the page it went on with. A history counts as a conversation that
came back when it holds both, as the next turn of a chat does. When a second prompt goes on
from the same page with a different page, the page is a beginning that prompts share, a system
prompt before short questions, and counts no longer; only the first prompt that went on from
it was taken for a conversation. So a prompt that is asked once is not copied and takes no host
memory, nor is the same prompt asked again, and the first time a conversation returns after
its slot was taken it is read again.

The rule is a guess from whole pages, and it errs both ways. A prompt that ends a page or more
inside a longer beginning which later prompts share makes those prompts count as conversations
until one of them leaves the beginning on the very next page: their histories are parked as
every history was before the rule. And a conversation is found one request late where its
first prompt has less than a page and so ends on no page, where it begins with a short question
after a system prompt that other prompts went on from, or where the last whole page of a
prompt ends in closing tokens that the next turn does not repeat.

And it is parked only where a copy pays. Whether it does depends on the host, the card and the
model: a page of a model with a wide cache is tens of megabytes, a host may pin memory slowly,
and a fast card reads 64 tokens again in a few milliseconds. So the engine times its own work
(`Parking.Times`): what a page takes to get its pinned memory from the host, to be copied out
of a cache and to be copied back (`Parking.Timed`, around these steps of the backend alone),
and what a pass takes for a page in which a sequence read a page of its prompt or more. Each
is the least of the step's last four runs (`Parking.Runs`): a run that something else held
up, the first one above all, says nothing about the step. A conversation that came back is parked when a page copied out
now and brought back three times (`Parking.Returns`, a stated default) takes no longer than
reading it three times (`Parking.pays`). How often a conversation returns nobody knows: where
every turn loses its slot, the pages of conversations of six turns came back 2.4 times each
and those of twelve turns 5.4 times. The memory counts only where the next page takes it from the host,
and not where the store has memory to use again. Until a page was copied out, parking pays:
the first conversation parked says what a page costs here; and until a page came back, coming
back counts for nothing (the copy out does not say what it takes). Where it does not pay, one page
more is parked all the same, at most every ten seconds (`Parking.MeasuredSeconds`), when a
conversation that came back loses its slot: that measures the copy out again, and the memory
where the store takes it from the host; the copy back is measured when such a page returns, and
reading by every pass in which a sequence reads a page of its prompt or more. So a verdict
against parking is measured again. A verdict for it is not while its conversations come back
from the store and no prompt is read by the page: the reading time stays what the last such
passes said, and the server parks as one that does not weigh. On the slowest host
measured such a page took about 30 ms (22.5 ms of them its memory, for a page of 33.5 MB). These
pages stay parked, so the store of a server where parking does not pay fills slowly all the
same; a store that is full writes into the memory it has, and then only the copies are weighed.
What is parked already comes back whatever the times say later. The reading time is that of
whole passes by all their rows, those of the sequences that generate beside the prompt among
them, and with what a pass waits for (a park that makes room for it): a pass of few rows makes
a page look slower than a page more in a long pass is, which leans to parking.
`SCALLAMA_PARKED_RETURNS` names another number of returns for a comparison; with a large one
a conversation that came back is parked wherever a page comes back faster than it is read.

## Bidirectional text encoders

`bert` and `nomic-bert` run through `TextEncoder` on their own worker thread, packing up to
`--parallel` requests a pass without padding. At SM 8.0 and up, common head widths use
tensor-core attention (`EncoderAttention`); older cards and `--exact` use FP32. The decoder
can reclaim idle encoder scratch under memory pressure, and a failed card falls back to the
processor. `gemma-embedding2` uses the decoder's projections with windowed and global layers
(`WholeText`).

## Experts beyond the card

When all of a mixture-of-experts model's experts fit beside the initial KV and a 1.5 GiB
scratch reserve, they load into VRAM and routing runs on the GPU. Otherwise expert layers
share partial pools (`ExpertPools`) of fixed size, plus a staging slot for misses, all
allocated at load. For eligible batches the GPU selects experts and the host checks them
against the current placement ([tuning](tuning.md#batches-with-a-partial-expert-pool)).

- **Admission and split.** At load, `ExpertTrial` times CPU worker teams and
  `ExpertPromotions` measures upload bandwidth. A missed expert enters a resident slot when
  its expected future uses pay for the upload (`ExpertHeat.admit`); other misses run on the
  processor or are staged on the GPU, whichever costs less (`ExpertSplit`).
- **Background promotion.** Decode passes that used processor experts grant up to 5% of their
  time to upload hot experts on a copy stream. Expert heat and CPU trial results persist
  between runs. `--exact` streams every miss to the GPU in router order.

### Memory after expert placement

A partial pool has fixed device addresses once the model is ready; serving changes only slot
contents and routing tables. The engine also reserves, at load, a workspace for KV growth,
sequence state and scratch, and binds it once before readiness. It leaves up to 128 MiB
for the driver, and 64 MiB more each time the driver refuses the block, up to 512 MiB: a
headless card granted a block that left 8 MiB free, a card that also drove a desktop
refused every block that left less than about 256 MiB. Ranges in it are reused only after
their release is synchronized. Strict checks reject any fresh device allocation while
serving; a small allowance (6 MiB with cuBLAS) covers code that cuBLAS and module function
lookups load on first use.

When a sequence grows, the engine first tries to fit old and new KV planes in the
reservation; failing that, it parks the written rows in host memory, frees the old planes and
retries. In normal serving it may then ask the driver for memory and warn once; strict checks
forbid that.

## Dense layers beyond the card

An oversized dense model puts a leading run of layers on the processor and the rest plus the
output projection on CUDA, with KV on each side and shared positions
([tuning](tuning.md#dense-layer-placement)). Host attention walks 64-position blocks in a
fixed reduction tree, so batching never changes sums. Prompt passes run streamed layers'
attention on the GPU over copied host KV. Host KV allocations check JVM heap, `MemAvailable`
and cgroup headroom first.

## The processor's vector module

`jdk.incubator.vector` speeds up CPU products and attention while keeping the scalar
summation order. It disables JDK 25's ahead-of-time cache, so the launcher enables it only for
repeated CPU work ([tuning](tuning.md#cpu-vectors-and-the-jvm-start-up-cache)). Embedded
callers add `--add-modules=jdk.incubator.vector`; `VectorModule.demand` says so when a
placement needs it.

## Embedding the engine

A JVM program can run `Engine` directly with an `EngineOptions` value (`Requests.scala`);
the command line only fills it in. Fields that change behaviour include `stableBatching`,
`kvCacheType`, `prefixSharing`, `parkedBytes` (0, the default, keeps no parked store; `None`
lets the engine size it as `serve` does), `assistantModel`, `draftLength` and
`draftMinConfidence`. This API is pre-release and may still change.

## GPT-OSS

GPT-OSS alternates 128-token windowed layers with global ones, uses YaRN, per-head attention
sinks, BF16 dense weights and MXFP4 experts (32 four-bit values and a scale in 17 bytes).
CPU and CUDA read MXFP4 directly. Chat templates emit typed pieces (`PromptEncoder`), so only
template pieces produce control tokens and user text stays literal.

### Reading a Harmony response

A marker is structural only when the model sampled that special token (`SampledText` spans
carried through streaming and results); text that spells a marker is content. A frame opens
with sampled `<|start|>` + `assistant`, `<|channel|>`, optional `<|constrain|>json` and
`<|message|>`; a recipient `to=functions.NAME` is checked against the offered functions.

| Input at end of body | Open function | Analysis / commentary / final | Following frame |
|---|---|---|---|
| Delivered special `call` | Emit call if args valid, else `CallEnd(false)` | End field | Resume at sampled start + assistant header |
| Delivered special `end` | `CallEnd(false)` | End field | Resume at sampled start + assistant header |
| Delivered special `return` / `endoftext` | `CallEnd(false)` | End field | Ignore remainder |
| Ordinary spelling of marker | Append to arguments/code | Emit verbatim | Stay in current field |
| Consumed `call` stop | Emit call if args valid, else `CallEnd(false)` | Finish field | Response over |
| Other stop / stop string / limit / cancel | `CallEnd(false)` | Finish delivered text | Response over |

### Stream ownership

Each HTTP stream has one preallocated bounded ring (`OutputHandover`) between the engine
worker and the exchange's virtual thread. The worker publishes text with `SampledText` spans,
log probabilities or audio blocks; the exchange thread parses, formats JSON/SSE and writes.
Reservations are held until the writer closes and the worker retires, with a shared 250 ms
grace period for timeouts and cleanup.
